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
# <a id="friction-survival-where-the-edge-dies"></a>
#
# # 交易摩擦下的生存：优势何时消失
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本按**失效模式**横向分析各案例研究：毛到净 Sharpe 的衰减、盈亏平衡成本阈值、调仓频率带来的脆弱性，以及成本模型是否贴近现实。
# 第 18 章建立了成本分类和各资产类别对应的实现方法；本笔记本直接从各案例研究的注册表读取第 18 章生成的成本扫描回测，
# 考察哪些策略能在真实交易摩擦下存续。
#
# **学习目标**：
# - 用统一尺度量化各策略对每腿交易摩擦的敏感性
# - 按调仓频率识别盈亏平衡成本阈值
# - 识别通用基点成本扫描何时不适用（单名期权、日内股票）
#
# **教材对应内容**：第 20 章第 20.6 节（交易现实性）
#
# **前置要求**：先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。每个案例研究的注册表都必须包含第 18 章的 `cost_sensitivity` 阶段回测。

# %%
"""第 20 章交易摩擦下的生存——基于注册表的跨案例成本扫描分析。"""

import json

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import Markdown, display
from matplotlib.patches import Patch

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    SHORT_NAMES,
    load_carrier_cost_curves,
)
from utils.paths import get_chapter_dir
from utils.style import show_with_alt

pl.Config.set_tbl_rows(20)

# %% tags=["parameters"]
# 0 = 全部案例
MAX_CASE_STUDIES = 0

# %%
CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS

# %% [markdown]
# <a id="load-cost-sweep-results-from-registry"></a>
#
# ## 从注册表加载成本扫描结果
#
# 第 18 章的回测在信号和配置方法固定的情况下，按成本网格改变佣金和滑点。我们读取各案例研究的**发布配置**——即信号、配置和风险覆盖阶段共同确定的配置——
# 因此这里衡量的盈亏平衡点，代表本章实际部署策略在成本下的存续能力，而不是某个碰巧在零成本时表现最佳的配置器。
#
# 某个案例研究即使有成本敏感性回测，也可能不会在此处绘出曲线，因为扫描必须沿用主干自己的训练谱系，*并且*运行主干自己的策略。
# 加载器会报告各案例未通过哪项检查，并在加载结果下方打印，因此图表中的缺失可以据实解读，而不必猜测原因。

# %%
loaded = load_carrier_cost_curves(CS_LIST)
costs_df = loaded.curves
_exclusions = loaded.exclusion_lines()

if costs_df.is_empty():
    # 将原因写入拒绝信息，而不是等报错后再补充。所有案例都被排除时尤其需要这些原因——没有注册表的干净克隆就会遇到这种情况；
    # 而且加载器已经逐项确定了排除原因。
    msg = "No Ch18 cost-sensitivity backtests found for any deployed carrier"
    raise RuntimeError("\n".join([msg, *_exclusions]) if _exclusions else msg)

n_cs = costs_df["case_study"].n_unique()
print(f"Loaded {len(costs_df)} carrier cost-sweep entries across {n_cs} case studies")
for _line in _exclusions:
    print(_line)
costs_df.head(5)

# %% [markdown]
# 每腿假定成本和调仓频率都来自各案例研究的 `setup.yaml`，并从 `01_aggregate_synthesis` 写入的第 20 章产物中读回，
# 而不是在本笔记本中手工填写。
#
# `setup.yaml` 记录了具体频率，例如 `monthly_month_end` 或 `daily_ny_close`。图表按频率名称的首个词进行分组；无法识别的值归为未指定，
# 不会套用默认值。每种频率对应的换手倍数表示，假定该频率下的组合相对于日频组合会多频繁地换手。这是一个假设，并非从回测中测得的换手率。
#
# <a id="gross-to-net-sharpe-degradation"></a>
#
# ## 毛 Sharpe 到净 Sharpe 的衰减
#
# 对每个案例研究，我们比较零成本（毛）Sharpe 与该案例实际假定成本下的 Sharpe；成本值由 `setup.yaml` 经 `overview.parquet` 传入。
# 假定成本通常不恰好落在网格点上，因此净 Sharpe 会在夹住该成本的两个网格点之间线性插值，并同时报告这两个端点。
#

# %%
gross_df = costs_df.filter(pl.col("cost_bps") == 0)
net_df = costs_df.filter(pl.col("cost_bps") > 0)

# 每个案例研究只保留一个配置器（即所选配置对应的配置器）；此处完成筛选。
best_alloc = (
    gross_df.sort("sharpe", descending=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", "allocator")
)

# %%
_overview = pl.read_parquet(get_chapter_dir(20) / "output" / "overview.parquet")
ASSUMED_COST_BPS = dict(_overview.select("cs_id", "cost_bps").iter_rows())
_synthesis = json.loads((get_chapter_dir(20) / "output" / "all_synthesis.json").read_text())
CADENCE_BY_CS = {
    cs: (data["meta"].get("cadence") or "unspecified") for cs, data in _synthesis.items()
}

CADENCE_PERIODS = ("15min", "hourly", "8_hour", "daily", "weekly", "monthly")
TURNOVER_MULTIPLIER = {
    "15min": 26.0,
    "hourly": 6.5,
    "8_hour": 3.0,
    "daily": 1.0,
    "weekly": 1.0 / 5,
    "monthly": 1.0 / 21,
}


def _cadence_period(cadence: str) -> str:
    for period in CADENCE_PERIODS:
        if cadence.startswith(period):
            return period
    return "unspecified"


def _sharpe_at(curve: pl.DataFrame, cost_bps: float) -> tuple[float, float, float]:
    """在 `cost_bps` 下的 Sharpe，按扫描网格线性插值。

    返回插值后的 Sharpe，以及夹住该成本值的两个网格成本点。若成本超出网格范围，就钳制到最近的端点；此时返回的两端相同。
    """
    grid = curve["cost_bps"].to_list()
    vals = curve["sharpe"].to_list()
    if cost_bps <= grid[0]:
        return vals[0], grid[0], grid[0]
    if cost_bps >= grid[-1]:
        return vals[-1], grid[-1], grid[-1]
    for lo, hi, v_lo, v_hi in zip(grid, grid[1:], vals, vals[1:], strict=False):
        if lo <= cost_bps <= hi:
            w = 0.0 if hi == lo else (cost_bps - lo) / (hi - lo)
            return v_lo + w * (v_hi - v_lo), lo, hi
    return vals[-1], grid[-1], grid[-1]


def _breakeven(curve: pl.DataFrame) -> tuple[float, bool]:
    """Sharpe 穿过零点时对应的成本，以及是否观测到了这次穿越。

    在最后一个正值网格点和第一个负值网格点之间插值。若曲线在网格最高点仍为正，则该盈亏平衡点属于删失值：
    它位于网格上限之上，网格上限本身并非盈亏平衡点。
    """
    grid = curve["cost_bps"].to_list()
    vals = curve["sharpe"].to_list()
    for lo, hi, v_lo, v_hi in zip(grid, grid[1:], vals, vals[1:], strict=False):
        if v_lo > 0 >= v_hi:
            w = v_lo / (v_lo - v_hi)
            return lo + w * (hi - lo), True
    return (grid[-1], False) if vals[-1] > 0 else (0.0, True)


summary_rows = []
for row in best_alloc.iter_rows(named=True):
    cs = row["case_study"]
    alloc = row["allocator"]
    curve = costs_df.filter((pl.col("case_study") == cs) & (pl.col("allocator") == alloc)).sort(
        "cost_bps"
    )
    if curve.height < 2 or curve["cost_bps"].min() > 0:
        continue

    gross_sharpe = curve["sharpe"][0]
    assumed_cost = ASSUMED_COST_BPS.get(cs)
    if assumed_cost is None:
        msg = f"No cost_bps for {cs} in overview.parquet; re-run 01_aggregate_synthesis"
        raise RuntimeError(msg)
    net_sharpe, bracket_lo, bracket_hi = _sharpe_at(curve, assumed_cost)
    breakeven_bps, breakeven_observed = _breakeven(curve)

    summary_rows.append(
        {
            "case_study": cs,
            "display_name": SHORT_NAMES.get(cs, cs),
            "cadence": CADENCE_BY_CS.get(cs, "unspecified"),
            "cadence_period": _cadence_period(CADENCE_BY_CS.get(cs, "unspecified")),
            "allocator": alloc,
            "gross_sharpe": round(gross_sharpe, 3),
            "net_sharpe": round(net_sharpe, 3),
            "sharpe_drag": round(gross_sharpe - net_sharpe, 3),
            "drag_pct": round(100 * (gross_sharpe - net_sharpe) / gross_sharpe, 1)
            if gross_sharpe != 0
            else 0.0,
            "assumed_cost_bps": assumed_cost,
            "grid_bracket": f"{bracket_lo:g}-{bracket_hi:g}",
            "breakeven_bps": round(breakeven_bps, 1),
            "breakeven_observed": breakeven_observed,
            "survives": net_sharpe > 0,
        }
    )

# %%
summary = pl.DataFrame(summary_rows).sort("drag_pct", descending=True)
print("=== Gross-to-Net Sharpe Degradation ===")
summary.select(
    "display_name",
    "cadence",
    "gross_sharpe",
    "assumed_cost_bps",
    "grid_bracket",
    "net_sharpe",
    "sharpe_drag",
    "drag_pct",
    "breakeven_bps",
    "breakeven_observed",
    "survives",
)

# %% tags=["results"]
_dead = summary.filter(~pl.col("survives"))
_censored = summary.filter(~pl.col("breakeven_observed"))
display(
    Markdown(
        f"{summary.height} case studies have a carrier cost sweep. "
        + (
            f"**{', '.join(_dead['display_name'].to_list())}** "
            f"{'has' if _dead.height == 1 else 'have'} a negative Sharpe at the "
            "cost the case study assumes, so the strategy does not survive its "
            "own cost model. "
            if _dead.height
            else "All of them keep a positive Sharpe at the cost they assume. "
        )
        + f"Cost consumes between {summary['drag_pct'].min():.1f} and "
        f"{summary['drag_pct'].max():.1f} percent of gross Sharpe.\n\n"
        + (
            f"For {', '.join(_censored['display_name'].to_list())} the Sharpe is "
            f"still positive at the top of the swept grid, so the breakeven "
            "column is a lower bound rather than a measurement: it is at least "
            "that, and the grid does not say how much more."
            if _censored.height
            else "Every breakeven was observed inside the swept grid."
        )
    )
)

# %% [markdown]
# <a id="cost-drag-visualization"></a>
#
# ## 成本拖累可视化
#
# 水平柱状图展示各案例研究的 Sharpe 拖累（毛值减去净值），并按拖累程度排序。高频策略通常受影响更大，
# 因为其换手成本累积得更快。

# %%
fig, ax = plt.subplots(figsize=(10, 6))

colors = [
    "#d62728" if drag > 50 else "#ff7f0e" if drag > 20 else "#2ca02c"
    for drag in summary["drag_pct"]
]

bars = ax.barh(
    range(len(summary)),
    summary["drag_pct"].to_list(),
    color=colors,
    edgecolor="none",
    height=0.6,
)
ax.set_yticks(range(len(summary)))
ax.set_yticklabels(summary["display_name"].to_list())
ax.set_xlabel("Sharpe Drag (%)")
ax.set_title("Cost Impact: Gross-to-Net Sharpe Degradation")
ax.invert_yaxis()

for bar, row in zip(bars, summary.iter_rows(named=True), strict=False):
    ax.annotate(
        f"BE: {'' if row['breakeven_observed'] else '>'}{row['breakeven_bps']:g} bps",
        xy=(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2),
        va="center",
        fontsize=9,
        color="gray",
    )
# 增加右侧留白，避免最宽的柱（FX）上的盈亏平衡标注被裁切。
ax.set_xlim(right=max(summary["drag_pct"]) * 1.28)

show_with_alt(
    fig,
    "Horizontal bars giving the percentage of gross Sharpe consumed by each case "
    "study's assumed cost, ordered by severity, each annotated with the cost at "
    "which that strategy breaks even.",
)

# %% [markdown]
# <a id="breakeven-cost-thresholds-by-frequency"></a>
#
# ## 按频率划分的盈亏平衡成本阈值
#
# 盈亏平衡成本是部署配置仍能取得正 Sharpe 时可承受的最高每腿成本（单位：基点）。这是信号在转为亏损前所能支持的成本预算。

# %%
freq_order = list(CADENCE_PERIODS)
freq_colors = {
    "15min": "#d62728",
    "hourly": "#e8833a",
    "8_hour": "#ff7f0e",
    "daily": "#1f77b4",
    "weekly": "#5aa469",
    "monthly": "#2ca02c",
}

fig, ax = plt.subplots(figsize=(10, 5))

for i, row in enumerate(summary.sort("breakeven_bps").iter_rows(named=True)):
    color = freq_colors.get(row["cadence_period"], "gray")
    ax.barh(i, row["breakeven_bps"], color=color, height=0.6, edgecolor="none")

ax.set_yticks(range(len(summary)))
sorted_names = summary.sort("breakeven_bps")["display_name"].to_list()
ax.set_yticklabels(sorted_names)
ax.set_xlabel("Breakeven Cost (bps per leg)")
ax.set_title("Breakeven Cost Thresholds — Higher Is More Robust")

legend_handles = [Patch(facecolor=freq_colors[f], label=f) for f in freq_order if f in freq_colors]
ax.legend(handles=legend_handles, loc="lower right", title="Cadence")

show_with_alt(
    fig,
    "Horizontal bars of the breakeven per-leg cost for each case study, ordered "
    "from lowest to highest and coloured by rebalance cadence.",
)

# %% [markdown]
# <a id="cost-drag-curves"></a>
#
# ## 成本拖累曲线
#
# 对每个案例研究，绘制 Sharpe 随每腿成本变化的曲线。这可以显示“成本悬崖”——策略从盈利转为亏损的临界点。

# %%
best_alloc_map = dict(
    zip(best_alloc["case_study"].to_list(), best_alloc["allocator"].to_list(), strict=False)
)

fig, ax = plt.subplots(figsize=(12, 7))

for cs_id in CS_LIST:
    alloc = best_alloc_map.get(cs_id)
    if alloc is None:
        continue

    cs_data = costs_df.filter(
        (pl.col("case_study") == cs_id) & (pl.col("allocator") == alloc)
    ).sort("cost_bps")

    if cs_data.is_empty():
        continue

    ax.plot(
        cs_data["cost_bps"].to_list(),
        cs_data["sharpe"].to_list(),
        marker="o",
        markersize=4,
        label=SHORT_NAMES.get(cs_id, cs_id),
    )

ax.axhline(y=0, color="black", linestyle="--", alpha=0.3, linewidth=0.8)
ax.set_xlabel("Per-Leg Cost (bps)")
ax.set_ylabel("Sharpe Ratio")
ax.set_title("Cost sensitivity: Sharpe against per-leg cost")
ax.legend(loc="upper right", fontsize=9, ncol=2)

# 标出每个案例研究的假定成本，使读者能在关键成本点读取曲线，而不必只看完整网格。
for cs_id in best_alloc_map:
    _c = ASSUMED_COST_BPS.get(cs_id)
    if _c is not None:
        ax.axvline(_c, color="gray", alpha=0.25, linewidth=0.8, linestyle=":")

show_with_alt(
    fig,
    "Line chart of Sharpe against per-leg cost in basis points, one line per "
    "case study over the swept grid, with a reference line at zero Sharpe and "
    "faint vertical lines marking each case study's assumed cost.",
)

# %% [markdown]
# <a id="cost-survival-classification"></a>
#
# ## 成本存续分类
#
# 按成本韧性对各案例研究分类：用盈亏平衡成本除以其假定支付的每腿成本。比值越高，加入现实摩擦后余量越大。比值低于 1，
# 表示盈亏平衡成本低于假定成本，因此策略在自身的成本假设下已经亏损；这与利润微薄但仍为正的情况分开归类。
#
# 假定成本已列在 `summary` 中，取自各案例研究自己的 setup，而不是在此重复声明；因此本表与上方衰减表对案例成本假设的取值不会不一致。

# %%
survival = summary.with_columns(
    cost_margin_bps=(pl.col("breakeven_bps") - pl.col("assumed_cost_bps")),
    cost_margin_ratio=(pl.col("breakeven_bps") / pl.col("assumed_cost_bps").clip(lower_bound=1)),
).with_columns(
    resilience=pl.when(pl.col("cost_margin_ratio") < 1)
    .then(pl.lit("does not survive"))
    .when(pl.col("cost_margin_ratio") >= 10)
    .then(pl.lit("very robust"))
    .when(pl.col("cost_margin_ratio") >= 3)
    .then(pl.lit("robust"))
    .when(pl.col("cost_margin_ratio") >= 1.5)
    .then(pl.lit("marginal"))
    .otherwise(pl.lit("fragile")),
)

print("=== Cost Survival Classification ===")
survival.select(
    "display_name",
    "cadence",
    "assumed_cost_bps",
    "net_sharpe",
    "breakeven_bps",
    "breakeven_observed",
    "cost_margin_ratio",
    "resilience",
)

# %% tags=["results"]
_res = survival.group_by("resilience").agg(cs=pl.col("display_name")).sort("resilience")
display(
    Markdown(
        "; ".join(
            f"**{r['resilience']}**: {', '.join(sorted(r['cs']))}"
            for r in _res.iter_rows(named=True)
        )
        + ". A ratio is only as good as the breakeven behind it, and where the "
        "sweep never crossed zero the breakeven is the grid ceiling rather than "
        "a crossing, so the ratio for those is a lower bound too."
    )
)

# %% [markdown]
# <a id="sp-500-options-spread-realism-caveat"></a>
#
# ## S&P 500 期权：价差现实性说明
#
# S&P 500 期权案例研究通过可执行标签回测进行验证，跨式组合的入场和退出按实际买卖报价定价，
# 而不是按假定的基点成本计算。该案例没有所选配置的成本扫描，因此未出现在上方任何表格中。
#
# 此处说明的是它的成本问题结构，而非具体数值；数值见该案例自身的评估和 §18.8。单名期权的主要执行成本是期权金上的买卖价差，
# 而不是与名义金额成比例的佣金，因此成本随报价宽度变化，而非随交易金额变化。为此，该案例的评估将一个预测拆分为三种标签：
# 按中间价定价且不对冲、按中间价定价并进行 delta 对冲、按交易台实际可得报价定价。这样可以分离信号贡献和执行贡献；
# 因而同时按信号和价差排序，是一种不同于仅按信号排序的策略，而不是对后者的细化。
#
# 通用基点成本扫描也会以同样的原因误表征这一案例：它将成本建模为与名义金额成比例。这里要说明的是，策略设计必须同时优化信号质量和执行成本，
# 因为对这一工具而言，信号必须先覆盖价差成本。

# %% [markdown]
# <a id="cadencefrequencycost-regime"></a>
#
# ## 调仓频率与成本机制
#
# 相同的 IC 会因调仓频率不同而转化为截然不同的可交易性。15 分钟策略每天累积的换手约为日频策略的 25 倍、月频策略的 500 倍，
# 因而形成不同的成本机制：

# %%
if not summary.is_empty():
    regime = summary.with_columns(
        turnover_mult=pl.col("cadence_period").replace_strict(
            TURNOVER_MULTIPLIER,
            default=1.0,
            return_dtype=pl.Float64,
        ),
    )

# %%
if not summary.is_empty():
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # 横轴为换手倍数（范围 0.05–26 倍），纵轴为盈亏平衡成本。两轴使用对数刻度，使高频簇（NQ100/Crypto）和月频簇
    # 清楚分开，而不会堆叠在同一个常数横坐标上，形成退化的列。
    assumed_floor = max(float(summary["assumed_cost_bps"].min()), 0.5)

    # 月频所选配置的横坐标相同（换手约为 0.05），纵坐标也各自成对：ETFs 和 US Firms 为 50，CME 和 SP500 Eq+Opt 为 30。
    # 将标签纵向错开，使叠在一起的两组标记仍清晰可读。
    label_offsets = {
        "NQ100": (10, 4),
        "Crypto": (10, 4),
        "FX": (10, 4),
        "US Equities": (10, 4),
        "ETFs": (10, 16),
        "US Firms": (10, 2),
        "SP500 Eq+Opt": (10, -2),
        "CME Futures": (10, -16),
        "SP500 Options": (10, 4),
    }

    for row in regime.iter_rows(named=True):
        color = freq_colors.get(row["cadence_period"], "gray")
        size = max(60, min(360, row["turnover_mult"] ** 0.5 * 120))
        ax.scatter(
            row["turnover_mult"],
            max(row["breakeven_bps"], 0.5),
            s=size,
            c=color,
            edgecolors="white",
            linewidth=1.2,
            zorder=5,
        )
        dx, dy = label_offsets.get(row["display_name"], (8, 8))
        ax.annotate(
            row["display_name"],
            (row["turnover_mult"], max(row["breakeven_bps"], 0.5)),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            zorder=6,
        )

    ax.axhline(
        assumed_floor,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
        zorder=3,
        label=f"Survival floor ({assumed_floor:.0f} bps assumed cost)",
    )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0.03, 60)
    ax.set_ylim(-0.5, 600)

    ax.set_xlabel("Turnover multiplier vs daily (log)")
    ax.set_ylabel("Breakeven cost — bps per leg (symlog)")
    ax.set_title("Cost Regimes: Higher-Frequency Strategies Face Steeper Cliffs")

    legend_handles = [
        Patch(facecolor=freq_colors[f], label=f) for f in freq_order if f in freq_colors
    ]
    ax.legend(
        handles=legend_handles + [ax.get_lines()[0]],
        loc="upper right",
        title="Cadence",
        framealpha=0.9,
    )

    show_with_alt(
        fig,
        "Log-log scatter of breakeven cost against assumed relative turnover, one "
        "marker per case study coloured by cadence, with a horizontal line at the "
        "lowest assumed cost in the panel.",
    )

# %% [markdown]
#
# %% tags=["results"]
_reg = regime.sort("turnover_mult", descending=True)
display(
    Markdown(
        "Marker x-position is assumed per-day turnover relative to a daily "
        "strategy, y is the cost at which net Sharpe crosses zero. The turnover "
        "multipliers are an assumption written into this notebook, not a "
        "measurement from the backtests: they say how often a book of a given "
        "cadence is expected to turn over, and the chart uses them to place the "
        "case studies rather than to test them.\n\n"
        + "; ".join(
            f"**{r['display_name']}** ({r['cadence']}), breakeven "
            f"{'' if r['breakeven_observed'] else 'at least '}"
            f"{r['breakeven_bps']:g} bps against an assumed "
            f"{r['assumed_cost_bps']:g}"
            for r in _reg.iter_rows(named=True)
        )
        + ".\n\nThe cadences present here span a narrow part of the range the "
        "chart is drawn for. The high-frequency corner is empty: NASDAQ-100's "
        "cost sweep ran a different strategy from its carrier, and the other "
        "sub-daily case studies have no cost sweep. Nothing here tests whether "
        "turnover or signal strength sets the breakeven, because the case "
        "studies that would separate them are the ones missing."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **只有在策略假定的成本下进行扫描，结果才有参考价值。** 毛 Sharpe 和网格上限处的 Sharpe 都很容易读出，但都不是决定策略能否交易的数值。
#   假定成本取自案例研究自己的 setup，上方表格报告的是该成本下的净 Sharpe。
# - **盈亏平衡成本必须与假定成本比较，而不能只并列报告。** 两者的比值表示成本余量；比值低于 1，表示策略在自身成本假设下已经亏损。
#   上方的计算分类指出了哪些案例属于何种情况。
# - **高于扫描网格上限的盈亏平衡点，并非已经观测到的盈亏平衡点。** 若曲线在上限处仍为正，准确的说法是交叉点在上限之上；
#   表格会标记这些行，而不会把网格上限当成实测结果打印出来。
# - **基点网格无法模拟所有成本结构。** 若主要成本是较大的买卖价差，而非按比例收费，基点扫描就会低估成本；应使用可执行报价进行回测。
#   上方的 S&P 500 期权部分就是这一情形的案例。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 只有主干配置自身有成本扫描的案例研究才会出现。笔记本顶部会打印加载数量，并为每个缺失案例单独打印一行，
#   因此可以直接从运行结果看出哪个检查将其排除，而不必手动重建原因。某案例即使有成本敏感性回测，也可能缺席，
#   因为扫描必须沿用已部署主干自己的训练谱系，并运行主干自己的策略。共有三个案例缺席，且各自未通过不同的检查：ETFs 的主干谱系完全没有成本扫描；
#   S&P 500 Options 在其主干谱系上有 8 行成本结果，但这些结果全部是 `equal_weight_top_k` + `score_weighted` 系列，而不是主干本身。
#   NASDAQ-100 在其主干谱系上有 24 行，全部为 `equal_weight_top_k`：
#   - 这是其第一轮排序所用的方法，而主干本身采用 `slot_persistent_signal_exit` 策略。
#   这三项缺失都源于实际扫描的内容，而非本章处理方式：主干没有自己的成本扫描，就没有成本曲线可画。
# - 扫描对每笔交易都应用相同的、按比例收取的每腿成本。现实成本会随规模、交易工具和组合状态变化；上方价差现实性说明检验的正是这一假设，
#   而不是将其视为理所当然。
# - 假定成本下的净 Sharpe 在网格点之间插值；表格列出了两侧网格点，便于核查插值。
# - 用于在频率图中定位案例研究的换手倍数，是关于各频率交易频繁程度的假设，并非从回测中测得的换手率。
# - 此处的所有 Sharpe 都是基于验证折的数值，且配置是在验证集上选出的，因此成本余量也继承了这种选择影响。
#
# **下一步**：[`07_regime_risk`](07_regime_risk.ipynb) 将考察市场状态稳健性和风险覆盖。
