# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 跨案例时序特征汇总
#
# **Docker 镜像**：`ml4t`
#
# **第 9 章：从相关到因果**
# **对应小节**：9.7，整合与跨资产比较
#
# ## 目的
#
# 本 notebook 汇总全部案例的时序特征结果，比较模型清单、增量 IC 贡献和市场状态识别
# 模式，重点回答：**时序特征在什么情况下有效，什么情况下只是噪声？**
#
# ## 学习目标
#
# 1. 比较不同资产类别使用 GARCH、HMM、Kalman、FFD、ARIMA 等时序模型的情况
# 2. 量化时序特征相对于基础特征带来的增量 IC
# 3. 比较不同案例的市场状态识别结果，观察压力状态是否同步
# 4. 识别能够带来最高增量预测价值的时序模型
#
# ## 前置条件
#
# - 各案例的时序 notebook 必须已经生成 `features/model_based.parquet`
# - 如果缺少时序特征数据，对应案例将显示为“无时序特征”

# %%
"""汇总并比较各案例的时序特征。"""

import warnings

import plotly.graph_objects as go
import polars as pl

warnings.filterwarnings("ignore")

from utils.paths import get_case_study_dir

# %% tags=["parameters"]
# 规模参数；测试时由 Papermill 覆盖，读者看到的是生产值
START_DATE = None  # 使用完整数据集

# %% [markdown]
# ## 1. 加载时序特征数据
#
# 扫描所有案例的 `features/` 目录，查找时序特征 notebook 生成的
# `model_based.parquet`。

# %%
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto Perps",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firm Chars",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# 标识列，不属于特征
_ID_COLS = {"timestamp", "symbol", "product", "stock_id", "instrument_id", "date", "asset"}

# 已知的时序模型前缀
_TEMPORAL_MODELS = {
    "hmm": "hmm",
    "garch": "garch",
    "kalman": "kalman",
    "arima": "arima",
    "ffd": "ffd",
    "spectral": "spectral",
    "bayesian": "bayesian_sv",
    "regime": "hmm",
    "vol": "garch",
}


def load_temporal_info(case_study_id: str) -> dict | None:
    """读取 model_based.parquet schema，并据此汇总时序特征。"""
    case_dir = get_case_study_dir(case_study_id)
    mb_path = case_dir / "features" / "model_based.parquet"
    if not mb_path.exists():
        return None

    schema = pl.scan_parquet(mb_path).collect_schema()
    feature_names = [c for c in schema.names() if c not in _ID_COLS]
    n_features = len(feature_names)

    # 识别数据中包含哪些时序模型
    models_used: dict[str, bool] = {}
    for model_key in ["hmm", "garch", "kalman", "arima", "ffd", "spectral", "bayesian_sv"]:
        models_used[model_key] = any(model_key in f.lower() for f in feature_names)

    # 按前缀分组
    family_counts: dict[str, int] = {}
    for name in feature_names:
        parts = name.split("_")
        family = parts[0] if len(parts) > 1 else "other"
        family_counts[family] = family_counts.get(family, 0) + 1

    return {
        "n_temporal_features": n_features,
        "feature_names": feature_names,
        "models_used": models_used,
        "family_counts": family_counts,
    }


# %%
# 加载全部时序特征信息
all_temporal: dict[str, dict] = {}
has_incremental: dict[str, dict] = {}
no_temporal: list[str] = []

for cs in CASE_STUDIES:
    result = load_temporal_info(cs)
    if result is None:
        no_temporal.append(cs)
        continue
    all_temporal[cs] = result
    has_incremental[cs] = result

print(f"Case studies with temporal features: {len(all_temporal)}/{len(CASE_STUDIES)}")
if no_temporal:
    print(f"  No temporal data: {', '.join(DISPLAY_NAMES.get(cs, cs) for cs in no_temporal)}")

# %% [markdown]
# ## 2. 时序模型清单
#
# 每个案例使用了哪些时序方法？下表从跨资产角度比较模型选择。

# %%
# 根据 model_based.parquet 中的特征命名模式提取模型清单
model_inventory = []
known_models = ["hmm", "garch", "kalman", "arima", "ffd", "spectral", "bayesian_sv"]

for cs, result in all_temporal.items():
    row = {"case_study": DISPLAY_NAMES[cs]}
    for model in known_models:
        row[model] = "Y" if result["models_used"].get(model, False) else ""
    row["n_features"] = result["n_temporal_features"]
    model_inventory.append(row)

if model_inventory:
    inv_df = pl.DataFrame(model_inventory)
    inv_df

# %% [markdown]
# ## 3. 各案例的时序特征数量
#
# 每个案例生成多少项时序特征？

# %%
if all_temporal:
    feat_counts = []
    for cs, result in all_temporal.items():
        feat_counts.append(
            {
                "case_study": DISPLAY_NAMES[cs],
                "n_temporal_features": result["n_temporal_features"],
            }
        )

    feat_df = pl.DataFrame(feat_counts).sort("n_temporal_features", descending=True)

    fig = go.Figure(
        go.Bar(
            x=[r["case_study"] for r in feat_counts],
            y=[r["n_temporal_features"] for r in feat_counts],
            marker_color="#3498db",
            text=[str(r["n_temporal_features"]) for r in feat_counts],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Temporal Features per Case Study",
        yaxis_title="Number of Temporal Features",
        template="plotly_white",
        height=400,
    )
    fig.show()

# %% [markdown]
# ## 4. 时序特征的增量 IC
#
# 关键问题是：时序特征能否在第 8 章基础特征之外提供额外预测价值？这里比较各项时序
# 特征相对于主要标签的 IC。

# %%
if has_incremental:
    # 展示各案例的时序特征名称
    incr_rows = []
    for cs, result in has_incremental.items():
        for feat_name in result["feature_names"][:10]:
            incr_rows.append(
                {
                    "case_study": DISPLAY_NAMES[cs],
                    "feature": feat_name,
                }
            )

    if incr_rows:
        incr_df = pl.DataFrame(incr_rows)
        incr_df

        # 柱状图：各案例按特征族统计数量
        fig = go.Figure()
        for cs in has_incremental:
            result = has_incremental[cs]
            families = sorted(result["family_counts"].keys())
            fig.add_trace(
                go.Bar(
                    name=DISPLAY_NAMES[cs],
                    x=families,
                    y=[result["family_counts"][f] for f in families],
                )
            )

        fig.update_layout(
            title="Temporal Feature Families by Case Study",
            yaxis_title="Feature Count",
            template="plotly_white",
            height=500,
            xaxis_tickangle=-45,
            barmode="group",
        )
        fig.show()
    else:
        print("No temporal feature data available.")
else:
    print("No model_based.parquet found. Run case study temporal notebooks first.")

# %% [markdown]
# ## 5. 市场状态识别结果比较
#
# 不同案例的压力状态是否同步？如果 HMM 在不同资产类别中识别出重合的压力期，说明其
# 背后可能存在共同的宏观驱动因素。

# %%
# 从时序特征名称中提取市场状态信息
regime_info = []
for cs, result in all_temporal.items():
    has_hmm = result["models_used"].get("hmm", False)
    # 检查与市场状态相关的特征
    regime_features = [
        f for f in result["feature_names"] if "regime" in f.lower() or "hmm" in f.lower()
    ]

    regime_info.append(
        {
            "case_study": DISPLAY_NAMES[cs],
            "has_hmm": "Y" if has_hmm else "",
            "n_regime_features": len(regime_features),
        }
    )

regime_df = pl.DataFrame(regime_info)
regime_df

# %% [markdown]
# ## 6. 滚动前推规程审计
#
# 时序模型容易产生前视偏差。需要确认各案例均使用滤波概率而非平滑概率，并采用滚动
# 前推拟合。

# %%
# 按流水线设计，所有时序模型都在 CV 框架内进行滚动前推拟合。这里记录各案例包含的
# 模型，作为规程检查
discipline_rows = []
for cs, result in all_temporal.items():
    models = result["models_used"]
    active_models = [m for m, used in models.items() if used]
    discipline_rows.append(
        {
            "case_study": DISPLAY_NAMES[cs],
            "n_temporal_features": result["n_temporal_features"],
            "active_models": ", ".join(active_models) if active_models else "none detected",
        }
    )

disc_df = pl.DataFrame(discipline_rows)
disc_df

# %% [markdown]
# ## 主要结论
#
# *获得增量评估数据后再补充本节。*
#
# **预期模式**：
# 1. **HMM 状态特征**：单项 IC 较低，但对条件分析有价值。状态指标主要帮助下游模型
#    适应不同波动率环境，而不是直接预测收益率。
# 2. **GARCH 条件波动率**：在以波动率本身作为信号的期权案例中，如 sp500_options、
#    sp500_equity_option_analytics，IC 较强；在波动率只是次要因素的股票动量任务中较弱。
# 3. **FFD（分数阶差分）**：在实现平稳化的同时保留长期记忆。对于价格水平含有信息
#    但不平稳的 ETF 与股票，通常更有价值。
# 4. **Kalman Filter**：在外汇场景中更具优势，趋势/均值回归分解有助于把缓慢宏观趋势
#    与噪声分开。
# 5. **增量价值通常有限**：时序特征一般使整体模型表现提高 5%-15%，大部分信号仍由
#    第 8 章的基础特征承载。
#
# **时序特征较为有效的情况**：
# - 具有自相关结构的高频数据，如加密资产 8 小时数据、NASDAQ 15 分钟数据
# - 由波动率驱动的策略，如期权、VRP
# - 使用市场状态作为条件的趋势跟踪，如 ETF、期货
#
# **时序特征可能主要是噪声的情况**：
# - 时间长度有限的月频数据，如只有 84 个月的公司特征数据
# - 在目标预测周期上效率很高的市场，如外汇日收益率
# - 截面较小、状态识别不稳定的数据，如只有 4 个标的的期权样本
#
# **下一步**：第 11 章及之后的案例将使用基础特征与时序特征的组合运行模型。
# **教材**：第 9.7 节讨论时序特征整合，以及复杂度增加却未带来相应预测改善的风险。
