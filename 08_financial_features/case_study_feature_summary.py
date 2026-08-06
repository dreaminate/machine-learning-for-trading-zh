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
# # 跨案例特征评估摘要
#
# **第 8 章：特征工程**
# **对应正文**：第 8.6 节 - 组合特征并控制搜索
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 是跨案例清单和展示层：汇总 9 个资产类别中各案例的工程特征，
# 以及 registry 中每个案例的最佳 IC。主要展示：
# - **特征数量与家族**：各案例特征空间规模
# - **各案例最佳 IC**（来自模型 registry）：不同资产类别中最强特征家族的预测力
# - **跨资产形态**：哪些特征家族可以泛化，哪些只适用于特定资产
#
# HAC 调整显著性与 BH-FDR 保留数量由各案例上游的 `13_model_analysis.py` 计算；
# 本 notebook 只读取并展示结果，不重复计算。
#
# ## 学习目标
#
# 1. 比较不同资产类别的特征预测力
# 2. 查看各案例的最佳 registry IC 与特征空间规模
# 3. 识别可泛化特征家族与资产特有家族
# 4. 理解 universe 规模（breadth）与 IC 幅度的关系
#
# ## 前置条件
#
# - 案例特征 notebooks 必须已经生成 `data/features/financial.parquet`
# - 某些案例缺少特征数据时，显示为“no features”

# %%
"""跨案例特征评估摘要。"""

import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display

warnings.filterwarnings("ignore")

from utils.paths import get_case_study_dir

# %% tags=["parameters"]
# 规模参数；Papermill 在测试时覆盖，读者看到生产值
START_DATE = None  # 使用完整数据集

# %% [markdown]
# ## 1. 加载特征数据
#
# 扫描全部案例 `data/features/` 目录，查找特征工程 notebooks 生成的
# `financial.parquet`。通过 schema introspection 统计特征并进行跨案例比较。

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

# 标识字段，不属于特征
_ID_COLS = {"timestamp", "symbol", "product", "stock_id", "instrument_id", "date", "asset"}


def load_feature_info(case_study_id: str) -> dict | None:
    """通过检查 financial.parquet schema 加载特征摘要。"""
    case_dir = get_case_study_dir(case_study_id)
    # 案例将特征物化到 `<case_dir>/features/`
    # 命名约定文档写作 data/features/，但当前案例布局直接写入 features/
    features_path = case_dir / "features" / "financial.parquet"
    if not features_path.exists():
        return None

    schema = pl.scan_parquet(features_path).collect_schema()
    feature_names = [c for c in schema.names() if c not in _ID_COLS]
    n_features = len(feature_names)

    # 按前缀将特征归入家族，例如 `mom_`、`vol_`、`carry_`
    family_counts: dict[str, int] = {}
    for name in feature_names:
        parts = name.split("_")
        family = parts[0] if len(parts) > 1 else "other"
        family_counts[family] = family_counts.get(family, 0) + 1

    return {
        "n_features": n_features,
        "feature_names": feature_names,
        "family_counts": family_counts,
    }


# %%
# 加载全部特征信息
all_results: dict[str, dict] = {}
evaluated: dict[str, dict] = {}
awaiting: list[str] = []

for cs in CASE_STUDIES:
    result = load_feature_info(cs)
    if result is None:
        awaiting.append(cs)
        continue
    all_results[cs] = result
    evaluated[cs] = result

print(f"Case studies with features: {len(evaluated)}/{len(CASE_STUDIES)}")
if evaluated:
    print(f"  Available: {', '.join(DISPLAY_NAMES[cs] for cs in evaluated)}")
if awaiting:
    print(f"  No features: {', '.join(DISPLAY_NAMES.get(cs, cs) for cs in awaiting)}")

# %% [markdown]
# ## 2. 特征数量比较
#
# 各案例构建了多少特征和特征家族？多重检验保留数量由各案例上游
# `13_model_analysis.py` 生成；这里仅统计特征空间。

# %%
if evaluated:
    summary_rows = []
    for cs, result in evaluated.items():
        summary_rows.append(
            {
                "case_study": DISPLAY_NAMES[cs],
                "n_features": result["n_features"],
                "n_families": len(result["family_counts"]),
                "top_families": ", ".join(
                    f"{k}({v})"
                    for k, v in sorted(result["family_counts"].items(), key=lambda x: -x[1])[:5]
                ),
            }
        )

    summary_df = pl.DataFrame(summary_rows)
    display(summary_df)
else:
    print("No feature data available yet. Run case study feature notebooks first.")

# %% [markdown]
# ## 3. 特征数量比较
#
# 不同案例的特征集规模有何差异？特征越多，信号空间越丰富，
# 但多重检验负担也越大。

# %%
if evaluated:
    cs_names = [DISPLAY_NAMES[cs] for cs in evaluated]
    n_features = [evaluated[cs]["n_features"] for cs in evaluated]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cs_names,
            y=n_features,
            marker_color="#3498db",
            text=[str(n) for n in n_features],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Number of Financial Features by Case Study",
        yaxis_title="Number of Features",
        template="plotly_white",
        height=450,
    )
    fig.show()
else:
    print("No feature data available.")

# %% [markdown]
# ## 4. 特征家族分布
#
# 哪些特征家族跨资产类别使用？热力图展示每个案例各家族的特征数量，
# 区分跨资产形态，例如动量几乎处处使用，与资产特有特征，
# 例如 carry 只用于 futures/FX。

# %%
if evaluated:
    # 汇总全部案例中的特征家族名称
    all_families: set[str] = set()
    for cs in evaluated:
        all_families.update(evaluated[cs]["family_counts"].keys())

    all_families_sorted = sorted(all_families)

    if all_families_sorted:
        heatmap_data = []
        for family in all_families_sorted:
            row = []
            for cs in evaluated:
                count = evaluated[cs]["family_counts"].get(family, 0)
                row.append(count if count > 0 else float("nan"))
            heatmap_data.append(row)

        fig = go.Figure(
            data=go.Heatmap(
                z=heatmap_data,
                x=[DISPLAY_NAMES[cs] for cs in evaluated],
                y=all_families_sorted,
                colorscale="Blues",
                text=[
                    [f"{int(v)}" if not np.isnan(v) else "" for v in row] for row in heatmap_data
                ],
                texttemplate="%{text}",
                textfont={"size": 9},
            )
        )
        fig.update_layout(
            title="Feature Family Count by Case Study",
            template="plotly_white",
            height=max(400, len(all_families_sorted) * 30 + 100),
            width=max(600, len(evaluated) * 100 + 200),
        )
        fig.show()
    else:
        print("No family-level data available.")
else:
    print("No feature data available.")

# %% [markdown]
# ## 5. 各案例代表性特征
#
# 按 schema 顺序抽取各案例最前面的若干特征名，展示工程输入。
# 这是清单视图，不是 IC 排名；逐特征 IC 由各案例评估 notebook 计算。

# %%
if evaluated:
    top_features_all = []
    for cs in evaluated:
        # 展示每个案例最前面的 5 个特征名
        for feat_name in evaluated[cs]["feature_names"][:5]:
            top_features_all.append(
                {
                    "case_study": DISPLAY_NAMES[cs],
                    "feature": feat_name,
                }
            )

    if top_features_all:
        top_df = pl.DataFrame(top_features_all)
        display(top_df)
else:
    print("No feature data available.")

# %% [markdown]
# ## 6. 相关结构摘要
#
# 比较各案例的特征冗余：有多少特征对相关性高于 0.7？
# 高冗余会浪费模型容量。

# %%
if evaluated:
    corr_data = []
    for cs in evaluated:
        corr_data.append(
            {
                "case_study": DISPLAY_NAMES[cs],
                "n_features": evaluated[cs]["n_features"],
                "n_families": len(evaluated[cs]["family_counts"]),
            }
        )

    corr_df = pl.DataFrame(corr_data)
    display(corr_df)
    print("\nNote: For full correlation analysis, run the per-case-study evaluation notebooks.")
else:
    print("No feature data available.")

# %% [markdown]
# ## 7. Breadth 与 IC：Fundamental Law 视角
#
# 主动管理 Fundamental Law 指出：
#
# $$IR \approx IC \times \sqrt{BR}$$
#
# 其中 $BR$ 为独立下注次数，大致对应 universe 规模。
# 如果 IC = 0.01 且有 3,000 只股票，IR = 0.55；
# 如果 IC = 0.03 但只有 20 个交易对，IR = 0.13。Breadth 影响很大。

# %%
from case_studies.utils.analytics import DATASET_META, load_best_ic_per_family

if evaluated:
    # 从 registry 加载各家族最佳 IC，并与 universe 元数据合并
    best_ic_df = load_best_ic_per_family()

    if not best_ic_df.is_empty():
        # 获取各案例跨全部家族的最佳 IC
        best_per_cs = (
            best_ic_df.sort("ic_mean", descending=True, nulls_last=True)
            .group_by("case_study")
            .first()
            .select("case_study", "ic_mean")
        )

        breadth_data = []
        for row in best_per_cs.iter_rows(named=True):
            cs = row["case_study"]
            meta = DATASET_META.get(cs, {})
            n_entities = meta.get("entities", 0)
            ic = abs(row["ic_mean"]) if row["ic_mean"] is not None else 0.0
            if n_entities == 0 or ic == 0.0:
                continue
            ir_estimate = ic * np.sqrt(n_entities)
            breadth_data.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "universe_size": n_entities,
                    "best_abs_ic": round(ic, 4),
                    "estimated_ir": round(ir_estimate, 2),
                }
            )

        if breadth_data:
            breadth_df = pl.DataFrame(breadth_data).sort("estimated_ir", descending=True)
            display(breadth_df)
        else:
            print("No IC data available from registry.")
    else:
        print("No model IC data in registry yet.")
else:
    print("No feature data available.")

# %%
# 展示 breadth 与 IC
if evaluated and "breadth_data" in dir() and breadth_data:
    fig = go.Figure()
    for brow in breadth_data:
        fig.add_trace(
            go.Scatter(
                x=[brow["universe_size"]],
                y=[brow["best_abs_ic"]],
                mode="markers+text",
                text=[brow["case_study"]],
                textposition="top center",
                marker=dict(size=brow["estimated_ir"] * 20 + 5),
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Universe Size vs Best Model IC (bubble size = estimated IR)",
        xaxis_title="Universe Size (number of instruments)",
        yaxis_title="Best Model |IC|",
        xaxis_type="log",
        template="plotly_white",
        height=450,
    )
    fig.show()

# %% [markdown]
# ## 上述图表说明什么
#
# 本 notebook 汇总各案例 `data/features/financial.parquet` 与模型 registry
# 中现有内容。实质性结论，包括哪些特征家族对哪些标签和期限有预测信息、
# 多少特征通过 HAC + BH-FDR、breadth 如何与 IC 幅度相互作用，
# 均由各案例的 `13_model_analysis.py` 评估 notebook 生成。
# 本摘要只是跨案例清单与展示层，不自行计算 IC 或执行多重检验校正。
#
# **下一步**：阅读 `09_model_based_features/case_study_temporal_summary`，
# 查看时间与模型特征的配套视图。
# **正文**：第 8.6 节讨论组合特征和控制搜索空间，以避免数据挖掘偏差。
