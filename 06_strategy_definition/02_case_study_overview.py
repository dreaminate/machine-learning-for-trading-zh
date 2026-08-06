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
# # 案例研究总览：跨策略汇总
#
# **ML4T 第三版 - 第 6 章：策略定义**
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 汇总全书使用的 9 个案例研究，并对照以下信息：
#
# - **数据覆盖范围**：资产类别、universe 与样本时期
# - **Trading setup 约束**：成本模型、持有期限与可行性分析
# - **评估协议**：Walk-forward 配置与留出策略
# - **预测覆盖范围**：训练期、验证期与留出期对应的自然年度
#
# **对应正文**：第 6 章第 6.3 节和第 6.5 节
#
# **前置条件**：每个案例研究都必须提供 `config/setup.yaml`，
# 用于定义 trading setup、universe、评估协议与成本模型。

# %%
"""第 6 章案例研究总览与跨策略汇总。"""

import warnings
from typing import Any

import matplotlib.pyplot as plt
import polars as pl
import yaml
from matplotlib.patches import Patch

from utils.paths import REPO_ROOT

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数
MAX_SYMBOLS = 0  # 0 表示全部标的

# %%
CASE_STUDIES_DIR = REPO_ROOT / "case_studies"

# %% [markdown]
# ## 加载结果
#
# 每个案例研究的 `config/setup.yaml` 都定义了 trading setup、universe、
# 评估协议和成本模型。下文加载全部可用配置，并据此构建对比表。

# %%
# 展示名称与章节路径属于全书结构元数据，不是单次运行结果
DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto Perps Funding",
    "nasdaq100_microstructure": "NASDAQ-100 Microstructure",
    "sp500_equity_option_analytics": "S&P 500 Equity+Options",
    "us_firm_characteristics": "US Firm Characteristics",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities Panel",
}

CHAPTER_TRACKS = {
    "etfs": "Ch6 to Ch21",
    "crypto_perps_funding": "Ch6 to Ch12",
    "nasdaq100_microstructure": "Ch6 to Ch12",
    "sp500_equity_option_analytics": "Ch6 to Ch21",
    "us_firm_characteristics": "Ch6 to Ch14",
    "fx_pairs": "Ch6 to Ch17",
    "cme_futures": "Ch6 to Ch17",
    "sp500_options": "Ch6 to Ch21",
    "us_equities_panel": "Ch6 to Ch14",
}


# %%
def _normalize_setup_yaml(case_id: str, cfg: dict) -> dict:
    """将 setup.yaml 结构转换为本 notebook 使用的 summary/diagnostics 格式。"""
    universe = cfg.get("universe", {})
    decision = cfg.get("decision", {})
    costs = cfg.get("costs", {})
    ev = cfg.get("evaluation", {})
    mapping = cfg.get("mapping", {})

    n_assets = universe.get("n_assets", 0) or universe.get("n_products", 0)
    if not n_assets:
        n_assets = len(universe.get("assets", universe.get("symbols", [])))

    # 各案例使用的决策频率字段不同：`cadence`、`entry_cadence`
    # （sp500_options）或 `bar_frequency`（microstructure）。
    cadence = (
        decision.get("cadence")
        or decision.get("entry_cadence")
        or decision.get("bar_frequency")
        or ""
    )
    freq_map = {
        "monthly_month_end": "Daily",
        "8_hour_funding_aligned": "8-hourly",
        "daily_close": "Daily",
        "daily_ny_close": "Daily",
        "weekly_friday_close": "Weekly",
        "weekly_friday": "Weekly",
        "15_minute": "15-min",
        "15_min": "15-min",
    }
    data_freq = freq_map.get(cadence, cadence)

    holdout_start = ev.get("holdout_start", "")
    holdout_end = ev.get("holdout_end", "")

    return {
        "summary": {
            "asset_class": _infer_asset_class(case_id),
            "universe_size": n_assets,
            "data_frequency": data_freq,
            "decision_cadence": cadence.replace("_", " "),
            "cost_model": costs.get("class", ""),
        },
        "diagnostics": {
            "train_size": ev.get("train_size", "N/A"),
            "test_size": ev.get("val_size", "N/A"),
            "n_splits": ev.get("n_splits", 0),
            "holdout_start": holdout_start,
            "holdout_end": holdout_end,
        },
        "techniques": {
            "setup_type": mapping.get("class", ""),
            "position_mapping": mapping.get("entry_logic", ""),
        },
    }


# %% [markdown]
# ### 推断资产类别


# %%
def _infer_asset_class(case_id: str) -> str:
    """根据案例研究 ID 推断资产类别。"""
    mapping = {
        "etfs": "Multi-Asset",
        "crypto_perps_funding": "Crypto",
        "nasdaq100_microstructure": "Equities",
        "sp500_equity_option_analytics": "Equities+Options",
        "us_firm_characteristics": "Equities",
        "fx_pairs": "FX",
        "cme_futures": "Futures",
        "sp500_options": "Options",
        "us_equities_panel": "Equities",
    }
    return mapping.get(case_id, "Unknown")


# %% [markdown]
# ### 加载全部案例研究配置


# %%
def load_setup_results() -> dict[str, dict]:
    """加载全部案例研究的 config/setup.yaml。"""
    results = {}
    for case_dir in sorted(CASE_STUDIES_DIR.iterdir()):
        if case_dir.name.startswith("_") or not case_dir.is_dir():
            continue
        setup_path = case_dir / "config" / "setup.yaml"
        if not setup_path.exists():
            continue
        cfg = yaml.safe_load(setup_path.read_text())
        results[case_dir.name] = _normalize_setup_yaml(case_dir.name, cfg)
    return results


# %%
all_results = load_setup_results()
print(f"Loaded results for {len(all_results)}/{len(DISPLAY_NAMES)} case studies")

if len(all_results) < len(DISPLAY_NAMES):
    missing = set(DISPLAY_NAMES) - set(all_results)
    print(f"Missing: {', '.join(sorted(missing))}")

# %% [markdown]
# ## 辅助函数：窗口期限换算


# %%
def _window_to_years(value: Any) -> float | None:
    """把窗口期限换算为年。

    支持以数值表示的交易日，也支持 6M、2Q、10D、26W、1Y 等字符串。
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) / 252.0
    if isinstance(value, str):
        s = value.strip().upper()
        if s.startswith("P"):  # 部分配置使用 ISO 8601 期限前缀
            s = s[1:]
        try:
            if s.endswith("Y"):
                return float(s[:-1])
            if s.endswith("Q"):
                return float(s[:-1]) * 0.25
            if s.endswith("M"):
                return float(s[:-1]) / 12.0
            if s.endswith("W"):
                return float(s[:-1]) / 52.0
            if s.endswith("D"):
                return float(s[:-1]) / 252.0
        except ValueError:
            return None
    return None


# %% [markdown]
# ---
#
# ## 1. 案例研究清单
#
# 全书使用 9 个案例研究，覆盖不同资产类别、数据频率与时间期限，
# 以说明同一套 ML4T 工作流如何适配不同交易场景。

# %%
overview_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    overview_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Asset Class": s.get("asset_class", ""),
            "Universe": s.get("universe_size", 0),
            "Data Freq": s.get("data_frequency", ""),
            "Decision": s.get("decision_cadence", ""),
            "Cost Model": s.get("cost_model", ""),
        }
    )

overview_df = pl.DataFrame(overview_rows)
overview_df

# %% [markdown]
# **需要关注**：
# - Universe 规模差异很大：Crypto 为 19 个标的、FX 为 20 个，ETF 为 100 个，
#   S&P 500 Equity+Options 为 633 个；该差异会影响横截面信号构建
# - 数据频率从 NASDAQ-100 的 15 分钟 bar 到 CME Futures 和 S&P 500 的周频不等
# - 成本模型分为 Material（7 个案例）和 Dominant（2 个案例）；
#   当成本处于主导地位时，只有足够强的信号才具备交易可行性

# %% [markdown]
# ### 资产类别分布

# %%
asset_counts: dict[str, int] = {}
for r in all_results.values():
    ac = r.get("summary", {}).get("asset_class", "Unknown")
    asset_counts[ac] = asset_counts.get(ac, 0) + 1

asset_df = pl.DataFrame(
    [
        {"Asset Class": ac, "Count": count}
        for ac, count in sorted(asset_counts.items(), key=lambda x: -x[1])
    ]
)
asset_df

# %% [markdown]
# **需要关注**：
# - 股票类案例最多（3 个纯股票案例和 1 个混合案例），反映其在 ML4T 中的重要性
# - Equities+Options 是混合案例：交易股票，但使用从期权数据提取的特征
# - Crypto、FX、Futures、Options 与 Multi-Asset 各有一个专门案例，
#   用于说明各自特有的交易机制

# %% [markdown]
# ---
#
# ## 2. 评估协议汇总
#
# 每个案例研究都定义了一套 walk-forward 评估协议，关键参数包括：
# - **训练窗口**：拟合模型时使用多长的历史数据
# - **测试窗口**：单个验证 fold 的期限
# - **留出期**：封存并仅用于最终确认的数据区间

# %%
protocol_rows = []
for case_id, r in all_results.items():
    d = r.get("diagnostics", {})
    ho_s = d.get("holdout_start", "?")
    ho_e = d.get("holdout_end", "?")
    protocol_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Train": d.get("train_size", "N/A"),
            "Test": d.get("test_size", "N/A"),
            "Folds": d.get("n_splits", 0),
            "Holdout": f"{ho_s}-{ho_e}",
        }
    )

protocol_df = pl.DataFrame(protocol_rows)
protocol_df

# %% [markdown]
# **需要关注**：
# - 训练窗口从 microstructure 案例的 6 个月到 firm characteristics 案例的 10 年不等，
#   同时反映数据可得性和对平稳性的假设
# - Fold 数量从 2 个（历史较短的 crypto、microstructure、options）到 16 个（US equities）不等
# - 所有案例都封存留出期；这是不可放宽的研究纪律

# %% [markdown]
# ---
#
# ## 3. 成本模型与持有期限可行性
#
# 交易成本会约束可行的持有期限。本节汇总各 setup notebook 中的成本-期限分析。
#
# ### 成本模型分类
#
# | 类别 | 含义 | 研究判断 |
# |-------|-------------|-------------|
# | **Dominant** | 成本是一阶因素，较弱的 edge 与买卖价差处于同一量级 | 必须有很强的可预测性；成本主导策略可行性 |
# | **Material** | 成本影响盈利，但不会直接排除交易 | 持有期限取决于信号衰减速度与成本门槛的权衡 |
#
# 在成本处于 **Dominant** 状态的 NASDAQ-100 microstructure 和 S&P 500 options
# 案例中，信号必须足够强，才可能覆盖交易摩擦。

# %%
cost_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    cost_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Cost Class": s.get("cost_model", ""),
            "Decision Cadence": s.get("decision_cadence", ""),
        }
    )

cost_df = pl.DataFrame(cost_rows)
cost_df

# %% [markdown]
# **需要关注**：
# - 主要货币对的点差最小（每条腿 1-3 bps，交叉盘 3-8 bps），因此可采用日频期限；
#   详见 `case_studies/fx_pairs/config/setup.yaml`
# - 期权价差相对于权利金较高（2%-5%），成本因而成为约束性条件
# - 持有期限应与成本水平匹配：成本越高，通常越需要更长的持有期

# %% [markdown]
# ---
#
# ## 4. 各案例研究的预测覆盖范围
#
# 下图按自然年度展示 9 个案例研究的数据区间，并区分训练期、验证期与留出期。

# %% [markdown]
# ### 计算覆盖范围


# %%
def compute_coverage(results: dict[str, dict]) -> list[dict]:
    """根据结果 JSON 数据计算预测覆盖区间。"""
    coverage_data = []

    for case_id, r in results.items():
        d = r.get("diagnostics", {})

        holdout_start = d.get("holdout_start")
        holdout_end = d.get("holdout_end")
        try:
            holdout_start_year = int(str(holdout_start)[:4]) if holdout_start else None
            holdout_end_year = int(str(holdout_end)[:4]) if holdout_end else None
        except (ValueError, TypeError):
            continue

        if holdout_start_year is None or holdout_end_year is None:
            continue

        n_splits = d.get("n_splits", 5)
        test_size = d.get("test_size", "1Y")

        test_years = _window_to_years(test_size)
        if test_years is None:
            test_years = 1.0

        val_span = n_splits * test_years
        val_start_year = holdout_start_year - val_span

        # 训练期起点比验证期起点提前一个训练窗口
        train_size = d.get("train_size", "1Y")
        train_years = _window_to_years(train_size)
        if train_years is None:
            train_years = 1.0
        data_start_year = val_start_year - train_years

        coverage_data.append(
            {
                "id": case_id,
                "name": DISPLAY_NAMES.get(case_id, case_id),
                "data_start": data_start_year,
                "val_start": val_start_year,
                "holdout_start": holdout_start_year,
                "holdout_end": holdout_end_year,
            }
        )

    coverage_data.sort(key=lambda x: (x["data_start"], x["name"]))
    return coverage_data


# %%
case_studies_coverage = compute_coverage(all_results)

# %% [markdown]
# ### 覆盖范围图


# %%
def plot_coverage(coverage_data):
    """用水平堆叠条形图绘制预测覆盖区间。"""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bar_height = 0.65

    for i, cs in enumerate(coverage_data):
        y = len(coverage_data) - 1 - i

        ax.barh(
            y,
            cs["val_start"] - cs["data_start"],
            left=cs["data_start"],
            height=bar_height,
            color="0.3",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_start"] - cs["val_start"],
            left=cs["val_start"],
            height=bar_height,
            color="0.55",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_end"] - cs["holdout_start"] + 1,
            left=cs["holdout_start"],
            height=bar_height,
            color="0.8",
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_yticks(range(len(coverage_data)))
    ax.set_yticklabels([cs["name"] for cs in reversed(coverage_data)])
    ax.set_ylim(-0.7, len(coverage_data) - 0.3)

    min_year = min(cs["data_start"] for cs in coverage_data) - 2
    max_year = max(cs["holdout_end"] for cs in coverage_data) + 2
    ax.set_xlim(min_year, max_year)
    ax.set_xlabel("Year")
    ax.tick_params(left=False)

    legend_elements = [
        Patch(facecolor="0.3", label="Training"),
        Patch(facecolor="0.55", label="Validation"),
        Patch(facecolor="0.8", label="Holdout (sealed)"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        fancybox=False,
        edgecolor="gray",
    )
    ax.set_title("Prediction Coverage Across Case Studies")
    fig.show()


# %%
if case_studies_coverage:
    plot_coverage(case_studies_coverage)
else:
    print("No coverage data available. Run setup notebooks first.")

# %% [markdown]
# ### 覆盖范围统计（计算结果）

# %%
if case_studies_coverage:
    earliest_start = min(cs["data_start"] for cs in case_studies_coverage)
    latest_end = max(cs["holdout_end"] for cs in case_studies_coverage)
    max_span = latest_end - earliest_start

    longest_val = max(cs["holdout_start"] - cs["val_start"] for cs in case_studies_coverage)
    shortest_val = min(cs["holdout_start"] - cs["val_start"] for cs in case_studies_coverage)

    holdout_lengths = [cs["holdout_end"] - cs["holdout_start"] + 1 for cs in case_studies_coverage]
    max_holdout = max(holdout_lengths)
    min_holdout = min(holdout_lengths)

    recent_datasets = [cs["name"] for cs in case_studies_coverage if cs["data_start"] >= 2020]
    long_datasets = [cs["name"] for cs in case_studies_coverage if cs["data_start"] <= 1995]

    print(f"Coverage spans {int(earliest_start)} to {int(latest_end)} ({int(max_span)} years)")
    print(f"Validation periods: {shortest_val:.0f} to {longest_val:.0f} years")
    print(f"Holdout periods: {min_holdout} to {max_holdout} years")
    print(f"Recent datasets (2020+): {', '.join(recent_datasets) if recent_datasets else 'None'}")
    print(
        f"Long-history datasets (pre-1995): {', '.join(long_datasets) if long_datasets else 'None'}"
    )

# %% [markdown]
# **结果解读**（根据运行结果计算）：
#
# 上述统计反映各案例实际的数据区间，主要结论如下：
# - **历史最长的数据集**（US Equities、Firm Characteristics）支持更深的验证，
#   但也可能包含影响平稳性的 regime 变化
# - **较新的数据集**（Crypto、Microstructure）限制了 walk-forward 深度，
#   但更能反映当前市场状态
# - **留出期长度不同**源于数据可得性：期权数据截至 2021 年，
#   因而只能保留 1 年，而其他案例通常保留 2 年

# %% [markdown]
# ---
#
# ## 5. 快速查阅表
#
# 下表集中列出关键信息，便于研究全书任一案例时快速查阅。

# %%
reference_rows = []
for case_id, r in all_results.items():
    s = r.get("summary", {})
    d = r.get("diagnostics", {})

    ho_s = d.get("holdout_start", "?")
    ho_e = d.get("holdout_end", "?")

    reference_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Asset": s.get("asset_class", ""),
            "N": s.get("universe_size", 0),
            "Freq": s.get("data_frequency", ""),
            "Cost": s.get("cost_model", "")[:3],
            "Train": d.get("train_size", "N/A"),
            "Folds": d.get("n_splits", 0),
            "Holdout": f"{ho_s}-{ho_e}",
            "Track": CHAPTER_TRACKS.get(case_id, ""),
        }
    )

reference_df = pl.DataFrame(reference_rows)
reference_df

# %% [markdown]
# **需要关注**：
# - Track 列列出各案例出现的章节，便于读者沿全书追踪特定数据集
# - 成本占主导的案例（NASDAQ-100、Options）覆盖章节较少，
#   主要承担专项方法的教学作用
# - 成本为 Material 的案例会延续到后续章节（第 14、17、21 章）

# %% [markdown]
# ### 字段说明
#
# | 字段 | 含义 |
# |--------|-------------|
# | **N** | Universe 规模（可交易资产数量） |
# | **Freq** | 原始数据频率 |
# | **Cost** | 成本模型类别（Dom=Dominant，Mat=Material） |
# | **Train** | 训练窗口长度 |
# | **Folds** | Walk-forward 验证 folds 数量 |
# | **Holdout** | 封存留出期对应的年度 |
# | **Track** | 该案例在全书中的章节路径 |

# %% [markdown]
# ---
#
# ## 6. Setup 方法汇总
#
# 各案例研究把信号映射为持仓的方法如下：

# %%
technique_rows = []
for case_id, r in all_results.items():
    t = r.get("techniques", {})
    technique_rows.append(
        {
            "Case Study": DISPLAY_NAMES.get(case_id, case_id),
            "Setup Type": t.get("setup_type", ""),
            "Position Mapping": t.get("position_mapping", ""),
        }
    )

technique_df = pl.DataFrame(technique_rows)
technique_df

# %% [markdown]
# ---
#
# ## 要点
#
# 1. **有意覆盖多类市场**：9 个案例横跨 equities、crypto、FX、futures、
#    options 与 multi-asset ETF，用于检验 ML4T 工作流的适用范围。
#
# 2. **成本模型会改变可行边界**：成本处于 dominant 还是 material 状态，
#    会决定可行的持有期限。Microstructure 与 options 策略面对主导性成本，
#    因而要求信号具备更高强度。
#
# 3. **评估协议并不统一**：训练窗口从 microstructure 的 6 个月到
#    firm characteristics 的 10 年不等，具体取决于数据可得性与平稳性假设。
#
# 4. **严格管理留出期**：所有案例都保留封存的留出期，研发决策不得使用。
#    这是获得可信表现估计的必要条件。
#
# 5. **历史覆盖深度不同**：Crypto 数据始于 2020 年以后，而 US equities
#    可追溯至 1990 年；历史长度会影响 walk-forward 估计的可靠性。
#
# **下一步**：各案例的 setup notebook（`case_studies/*/01_feasibility_analysis.py`）
# 给出了详细 trading setup 与评估协议。
