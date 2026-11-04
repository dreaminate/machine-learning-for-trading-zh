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
# <a id="case-study-overview-cross-strategy-summary"></a>
#
# # 案例研究概览：跨策略汇总
#
# **ML4T Third Edition——第 6 章：策略研究框架**
#
# **Docker 镜像**：`ml4t`
#
# 本 Notebook 汇总展示了本书中使用的全部 9 个案例研究，并整合了读者需要了解的关键信息：
#
# - **涵盖哪些数据集**：资产类别、资产池和时间范围
# - **交易方案约束**：成本模型、期限和可行性分析
# - **评估方案**：滚动前推配置和留出策略
# - **预测覆盖范围**：训练集、验证集和留出集覆盖的日历年份
#
# **书中对应内容**：第 6 章第 6.3 节和第 6.5 节
#
# **前置条件**：每个案例研究都必须包含 `config/setup.yaml`，用于定义交易方案、资产池、评估方案和成本模型。

# %%
"""第 6 章案例研究概览：跨策略汇总。"""

from typing import Any

import matplotlib.pyplot as plt
import polars as pl
import yaml
from matplotlib.patches import Patch

from utils.paths import REPO_ROOT
from utils.style import COLORS, show_with_alt

# ML4T 角色配色与 02_cv_foundations 中的交叉验证示意图一致：训练集使用石板色主序列，验证集使用琥珀色高亮，
# 留出集使用柔和的中性色。
TRAIN_C, VAL_C, HOLDOUT_C = COLORS["slate"], COLORS["amber"], COLORS["silver_muted"]

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 = 全部

# %%
CASE_STUDIES_DIR = REPO_ROOT / "case_studies"

# %% [markdown]
# <a id="load-results"></a>
#
# ## 加载结果
#
# 每个案例研究的 `config/setup.yaml` 都定义了交易方案、资产池、评估方案和成本模型。我们加载所有可用配置，
# 并据此构建对比表。

# %%
# 显示名称和章节轨迹——属于图书结构元数据，而非逐次运行的数据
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
def _fmt_window(value: Any) -> Any:
    """规范化用于显示的评估窗口字符串。

    个别配置（fx_pairs）使用 ``P5Y``/``P1Y`` 这样的 ISO-8601 时长表示法；去掉开头的 ``P``，
    让速查表中的格式与其他地方使用的 ``8Y``/``6M`` 保持一致（显示为 ``5Y``/``1Y``）。
    """
    if isinstance(value, str) and len(value) > 1 and value[0] in ("P", "p"):
        return value[1:]
    return value


def _normalize_setup_yaml(case_id: str, cfg: dict) -> dict:
    """将 setup.yaml 结构转换为 Notebook 所需的汇总和诊断格式。"""
    universe = cfg.get("universe", {})
    decision = cfg.get("decision", {})
    costs = cfg.get("costs", {})
    ev = cfg.get("evaluation", {})
    mapping = cfg.get("mapping", {})

    n_assets = universe.get("n_assets", 0) or universe.get("n_products", 0)
    if not n_assets:
        n_assets = len(universe.get("assets", universe.get("symbols", [])))

    # 决策频率——不同案例研究使用的键不同：`cadence`、`entry_cadence`（sp500_options）或
    # `bar_frequency`（微观结构）。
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
            "cost_model": costs.get("class", "").title(),
        },
        # 声明的成本区块保持原样：下文讨论依赖其中的价差估计值；如果在正文中引用这些数字，配置发生变化时，
        # Notebook 运行结果就无法自动更新页面上的数字。
        "costs": costs,
        "diagnostics": {
            "train_size": _fmt_window(ev.get("train_size", "N/A")),
            "test_size": _fmt_window(ev.get("val_size", "N/A")),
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
# <a id="infer-asset-class"></a>
#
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
# <a id="load-all-case-study-configs"></a>
#
# ### 加载所有案例研究配置


# %%
def load_setup_results() -> dict[str, dict]:
    """加载所有案例研究中的 config/setup.yaml。"""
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
# <a id="helper-window-conversion"></a>
#
# ## 辅助函数：窗口换算


# %%
def _window_to_years(value: Any) -> float | None:
    """将窗口规格换算为年数。

    支持以交易日表示的数值，或 6M、2Q、10D、26W、1Y 等字符串。
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) / 252.0
    if isinstance(value, str):
        s = value.strip().upper()
        if s.startswith("P"):  # 部分配置使用的 ISO 8601 时长前缀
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
# <a id="1-case-study-inventory"></a>
#
# ## 1. 案例研究清单
#
# 本书使用了 9 个案例研究，涵盖不同的资产类别、频率和时间期限。这种多样性展示了同一套 ML4T 工作流如何
# 适应不同的交易场景。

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
# **观察要点**：
# - 资产池规模差异很大：从 19 个（加密货币）和 20 个（外汇），到数百个（ETF 100 个、NASDAQ-100 为 114 个、
#   标普 500 期权账簿约 600–630 个），再到数千只股票的面板数据（美国公司特征约 2,500 个、美国股票面板
#   3,199 个）。如此大的范围会改变横截面信号的构造方式。
# - 数据频率从 15 分钟 Bar（NASDAQ-100）到周频（CME 期货、标普 500）不等。
# - 成本模型分为“显著”（7 个案例研究）和“主导”（2 个案例研究）两类；成本占主导时，需要非常强的信号。

# %% [markdown]
# <a id="asset-class-distribution"></a>
#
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
# **观察要点**：
# - 股票类案例占多数（3 个纯股票案例和 1 个混合案例），体现了股票在 ML4T 中的重要性。
# - “Equities+Options”是一个混合案例：使用期权衍生特征交易股票。
# - 其他每种非股票资产类别（加密货币、外汇、期货、期权、多资产）都有一个专门案例，展示其独特机制。

# %% [markdown]
# ---
#
# <a id="2-evaluation-protocol-summary"></a>
#
# ## 2. 评估方案汇总
#
# 每个案例研究都定义了滚动前推评估方案。关键参数包括：
# - **训练窗口**：拟合模型时使用多少历史数据。
# - **测试窗口**：验证折的持续时间。
# - **留出期**：为最终确认而单独保留的数据。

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
# **观察要点**：
# - 训练窗口从 6 个月（微观结构）到 10 年（公司特征）不等，反映了数据可用性和对平稳性的假设。
# - 折数从 2 折（历史较短的加密货币、微观结构和期权案例）到 16 折（美国股票案例）不等。
# - 每个案例研究都单独保留了留出集；这一纪律不能妥协。

# %% [markdown]
# ---
#
# <a id="3-cost-model-and-horizon-feasibility"></a>
#
# ## 3. 成本模型与期限可行性
#
# 交易成本会限制可行的持有期限。本节汇总各方案 Notebook 中的成本与期限分析。
#
# <a id="cost-model-classes"></a>
#
# ### 成本模型类别
#
# | 类别 | 描述 | 影响 |
# |-------|-------------|-------------|
# | **主导** | 成本是一阶因素；微小优势接近价差 | 需要非常强的可预测性；成本主导策略可行性 |
# | **显著** | 成本会影响盈利能力，但不至于排除交易可能 | 期限选择取决于信号衰减与成本门槛之间的关系 |
#
# 成本**占主导**的案例（NASDAQ-100 微观结构、标普 500 期权）需要异常强的信号才能抵消摩擦成本。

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
# 仅凭成本类别并不能知道具体摩擦成本是多少。每个 `setup.yaml` 都会按相应市场的报价单位声明成本构成：每条腿
# 的基点数、跳动点数，或期权权利金的百分比。打印两种极端情形中声明的成本区块，是唯一能进行比较、又不会让
# 正文中的数字随着配置变化而过时的方式。


# %%
def print_costs(block: dict, indent: int = 2) -> None:
    """逐行打印声明的成本区块，并通过缩进表示嵌套层级。"""
    for key, value in block.items():
        if isinstance(value, dict):
            print(f"{' ' * indent}{key}:")
            print_costs(value, indent + 2)
        else:
            print(f"{' ' * indent}{key}: {value}")


for case_id in ("fx_pairs", "sp500_options"):
    print(f"{DISPLAY_NAMES[case_id]} - costs declared in config/setup.yaml:")
    print_costs(all_results[case_id]["costs"])
    print()

# %% [markdown]
# **观察要点**：
# - 这 9 个案例中，外汇的报价点差最紧：每条腿只有个位数基点，主要货币对比交叉盘更紧；这使其能够每日
#   决策。
# - 期权点差是相对于期权权利金报价，而非相对于名义本金；从上方打印的比例看，成本是限制策略可行性的关键因素。
# - 持有期限的选择应与成本相匹配：成本越高，越倾向于采用更长的持有期。

# %% [markdown]
# ---
#
# <a id="4-prediction-coverage-across-case-studies"></a>
#
# ## 4. 各案例研究的预测覆盖范围
#
# 该图展示了全部 9 个案例研究按日历年划分的数据跨度，并标出训练期、验证期和留出期。

# %% [markdown]
# <a id="compute-coverage"></a>
#
# ### 计算覆盖范围


# %%
def compute_coverage(results: dict[str, dict]) -> list[dict]:
    """根据结果 JSON 数据计算预测覆盖时间跨度。"""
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

        # 训练集的起点比验证集提前一个训练窗口长度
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
# <a id="coverage-figure"></a>
#
# ### 覆盖范围图


# %%
def plot_coverage(coverage_data):
    """用水平堆叠条形图绘制预测覆盖时间跨度。"""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bar_height = 0.65

    for i, cs in enumerate(coverage_data):
        y = len(coverage_data) - 1 - i

        ax.barh(
            y,
            cs["val_start"] - cs["data_start"],
            left=cs["data_start"],
            height=bar_height,
            color=TRAIN_C,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_start"] - cs["val_start"],
            left=cs["val_start"],
            height=bar_height,
            color=VAL_C,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.barh(
            y,
            cs["holdout_end"] - cs["holdout_start"] + 1,
            left=cs["holdout_start"],
            height=bar_height,
            color=HOLDOUT_C,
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
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
        Patch(facecolor=HOLDOUT_C, label="Holdout (set aside)"),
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
    show_with_alt(
        fig,
        "One horizontal bar per case study on a shared year axis, each bar split into "
        "a slate training span, an amber validation span and a pale holdout span in "
        "that order. Both edges are ragged: the bars begin anywhere from 1990 to 2020 "
        "and end anywhere from 2017 to 2026, with four of them reaching the same right "
        "edge while the shortest, NASDAQ-100 microstructure, is a sliver beside them.",
    )


# %%
if case_studies_coverage:
    plot_coverage(case_studies_coverage)
else:
    print("No coverage data available. Run setup notebooks first.")

# %% [markdown]
# <a id="coverage-statistics-computed"></a>
#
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
# **解读**（根据各方案重建）：
#
# 上述时间跨度是根据各滚动前推方案（留出期、折数以及训练/测试窗口）推算出来的，并非原始数据可用日期。主要
# 观察如下：
# - **历史跨度最长的数据**（美国股票、公司特征）提供了较长的验证历史，但其中可能包含会影响平稳性的市场状态变化。
# - **较新的数据集**（加密货币、微观结构）限制了滚动前推验证的历史深度，但能反映当前市场状况。
# - **留出期的差异**反映了数据可用性：期权数据截至 2021 年，因此其留出期只有 1 年，而其他案例研究为 2 年。

# %% [markdown]
# ---
#
# <a id="5-quick-reference-table"></a>
#
# ## 5. 速查表
#
# 此表整合了关键信息，便于读者学习本书中任一案例研究时快速查阅。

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
# **观察要点**：
# - “章节轨迹”列显示每个案例研究出现在哪些章节，读者可以据此追踪特定数据集在全书中的使用。
# - 成本占主导的案例研究（NASDAQ-100、期权）章节轨迹较短，体现了其专业化的教学用途。
# - 成本具有实质影响的案例研究会延伸至后续章节（第 14、17、21 章）。

# %% [markdown]
# <a id="column-descriptions"></a>
#
# ### 列说明
#
# | 列 | 说明 |
# |--------|-------------|
# | **N** | 资产池规模（可交易资产数量） |
# | **Freq** | 原生数据频率 |
# | **Cost** | 成本模型类别（Dom=主导，Mat=实质性） |
# | **Train** | 训练窗口大小 |
# | **Folds** | 滚动前推验证折数 |
# | **Holdout** | 留出期的年份跨度 |
# | **Track** | 案例研究出现的章节序列 |

# %% [markdown]
# ---
#
# <a id="6-setup-techniques-summary"></a>
#
# ## 6. 交易方案技术汇总
#
# 各案例研究如何将信号映射为持仓：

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
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **有意涵盖多样场景**：9 个案例研究涵盖股票、加密货币、外汇、期货、期权和多资产 ETF，展示了 ML4T
#    工作流的适应性。
#
# 2. **成本模型很重要**：成本类型（主导或实质性）决定了可行的持有期限。微观结构和期权策略面临成本占主导的
#    情形，因此需要异常强的信号。
#
# 3. **验证方案存在差异**：训练窗口从 6 个月（微观结构）到 10 年（公司特征）不等，反映了数据可用性和
#    平稳性假设。
#
# 4. **遵守留出集纪律**：每个案例研究都预留了一个留出期，专门保留，不用于开发决策。要诚实地估计性能，这一
#    纪律必不可少。
#
# 5. **覆盖范围各异**：历史数据跨度从较近的时期（加密货币始于 2020 年之后）到数十年（美国股票始于 1990 年）
#    不等，这会影响滚动前推估计的可靠性。
#
# **下一步**：各案例研究的方案 Notebook（`case_studies/*/01_feasibility_analysis.py`）中包含相应的详细交易方案
# 和评估流程。
