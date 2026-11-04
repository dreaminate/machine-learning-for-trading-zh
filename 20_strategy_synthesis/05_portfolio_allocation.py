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
# <a id="portfolio-allocation-across-the-case-studies"></a>
#
# # 各案例研究的投资组合配置
#
# **Docker 镜像**：`ml4t`
#
# 上一本笔记本追踪了从信号到策略的过程。这里单独考察配置器这一层：将相同的预测分别交给等权、逆波动率、MVO、风险平价和得分加权配置器，
# 比较得到的 Sharpe 差距，从而了解在信号固定后，配置器还有多大空间可以增加或减少价值。
#
# 只有具备可固定信号的案例研究才能参与比较，也就是说，它必须有已解析的主干预测及其配置阶段回测。符合条件的案例数量取决于当前注册表，
# 并非固定值，因此本笔记本会在下方报告数量，而不在此写死。
#
# **学习目标**：
# - 比较不同资产类别和频率下的配置器表现
# - 判断配置何时会放大信号，以及何时信号弱到不足以产生影响
# - 考察各案例研究中最佳与最差配置器之间的差距
#
# **教材对应内容**：第 20 章第 20.5 节（各案例研究的投资组合配置）
#
# **前置要求**：先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。每个案例研究的注册表都必须包含第 17 章配置阶段的回测。

# %%
"""第 20 章投资组合配置——固定主干的配置器比较，涵盖 8 个案例研究。

表 20.6 和图 20.14 的含义是：每个案例研究都固定其验证集 Sharpe 最高的信号主干，然后只在配置阶段比较配置器，
这样最高与最低 Sharpe 的差距衡量的就是配置器本身的贡献（风险覆盖是下游层，在 §20.7 中讨论）。这与图注 "rank-1 signal held fixed" 以及
``case_studies.utils.strategy_analysis.build_all_synthesis``.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import Markdown, display

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    SHORT_NAMES,
    extract_allocator,
    is_unallocated,
    load_chapter_backtests,
)
from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
# 0 = 全部案例
MAX_CASE_STUDIES = 0

# %%
CS_LIST = CASE_STUDY_IDS[:MAX_CASE_STUDIES] if MAX_CASE_STUDIES else CASE_STUDY_IDS


def extract_top_k(spec_json: str) -> int:
    """从回测规格中提取 top_k。"""
    spec = json.loads(spec_json)
    return spec.get("allocation", {}).get("top_k", 0) or spec.get("signal", {}).get("top_k", 0)


# %% [markdown]
# <a id="load-allocation-results-from-registry"></a>
#
# ## 从注册表加载配置结果
#
# 第 17 章的回测在信号固定的情况下比较不同配置方法（等权、逆波动率、MVO、风险平价、得分加权、HRP）。我们加载 `stage: "allocation"` 的运行结果，
# 并将每个案例研究限制在主干 prediction_hash 上，使比较表示“在验证集 Sharpe 最高的信号配置下，各配置器的最佳表现”。
#
# 某个案例研究若未出现在配置文件中，属于错误：`01_aggregate_synthesis` 会为它遍历的每个案例研究写入一行，因此缺少键意味着文件已过期。
# 但案例研究存在而主干值为 *null* 是另一种情况：它的注册表中没有可用于解析主干的回测。此时会点名并排除该案例。
# 下方的检查过去只核对键是否存在，因此 null 也会通过，之后却在筛选时静默消失；这正是该检查要避免的结果。
#
# 下文用于设置气泡大小的资产池规模来自 `overview.parquet`，而不是在本笔记本中手工填写的字典。那份字典的九个条目全都与已发布产物不一致：
# etfs 为 64，而非 100；sp500_options 为 480，而非 627；us_equities_panel 为 311，而非 3199。

# %% [markdown]
# 每个案例研究的主干 prediction_hash 都从 `01_aggregate_synthesis` 写入的综合选择结果中读取。`backtest_comparison.parquet` 是第 20 章的规范产物，
# 其中每个案例研究记录一个主干预测哈希。

# %%
_spine_df = pl.read_parquet(get_chapter_dir(20) / "output" / "backtest_comparison.parquet").select(
    "case_study_id", "spine_prediction_hash"
)
SPINE_BY_CS = dict(
    zip(
        _spine_df["case_study_id"].to_list(),
        _spine_df["spine_prediction_hash"].to_list(),
        strict=False,
    )
)

_missing_spine = [cs for cs in CS_LIST if cs not in SPINE_BY_CS]
if _missing_spine:
    msg = (
        f"No spine_prediction_hash in backtest_comparison.parquet for: "
        f"{_missing_spine}. Re-run 01_aggregate_synthesis to refresh the spine hashes."
    )
    raise RuntimeError(msg)

NO_SPINE = sorted(cs for cs in CS_LIST if SPINE_BY_CS.get(cs) is None)
if NO_SPINE:
    print(f"No resolved spine, excluded from the allocator comparison: {NO_SPINE}")

# %% [markdown]
# 本节单独考察配置器层：信号固定，只改变配置方法。这里只加载配置阶段，不包含其后的阶段。移动止损或其他第 19 章的风险覆盖都属于后续层；
# 若将其 Sharpe 纳入此处，就会把覆盖规则所做的工作归功于配置器，这并非本节声称要进行的度量。出于同样原因，表 20.6 中“在调仓和 top-K 变体间取最大值”
# 仅针对配置阶段的变体。

# %%
combined_raw = load_chapter_backtests(
    "ch17",
    case_studies=CS_LIST,
    metrics=[
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
        "cagr",
        "volatility",
        "num_trades",
        "win_rate",
    ],
)

if combined_raw.is_empty():
    msg = "No allocation-stage backtest results found across case studies"
    raise RuntimeError(msg)

# 将每个案例研究固定到其主干 prediction_hash。
spine_filter = pl.struct(["case_study", "prediction_hash"]).map_elements(
    lambda row: row["prediction_hash"] == SPINE_BY_CS.get(row["case_study"]),
    return_dtype=pl.Boolean,
)
combined = combined_raw.filter(spine_filter)

# 从 spec_json 中提取配置方法和 top_k
comparison = (
    combined.with_columns(
        allocator=pl.col("spec_json").map_elements(extract_allocator, return_dtype=pl.Utf8),
        top_k=pl.col("spec_json").map_elements(extract_top_k, return_dtype=pl.Int64),
    )
    .filter(
        pl.col("allocator").is_in(
            [
                "equal_weight",
                "inverse_vol",
                "score_weighted",
                "mvo_ledoit_wolf",
                "risk_parity",
                "hrp",
                "conformal_weighted",
            ]
        )
    )
    .select(
        "case_study",
        pl.col("case_study").replace(SHORT_NAMES).alias("display_name"),
        "label",
        "allocator",
        "top_k",
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
        "cagr",
        "volatility",
        "num_trades",
    )
)

# 将结果压缩为每个（case_study、allocator）一行——保留 Sharpe 最高的配置（调仓 / top_k / 覆盖规则）。表 20.6 中的条目表示在主干配置下
# “该配置器的最佳表现”。
#
# 没有 Sharpe 的回测会被丢弃，而不是参与排序。它并非表现更差，而是尚未测量；polars 在 `descending=True` 时会默认将 null 排在最前，
# 因此 `keep="first"` 会把没有数值的行交给下方所有表格。每次排序再指定 `nulls_last=True`，是为了对本筛选未覆盖的列再次表达同一规则。
comparison = comparison.filter(pl.col("sharpe").is_not_null())
comparison = comparison.sort("sharpe", descending=True, nulls_last=True).unique(
    subset=["case_study", "allocator"], keep="first"
)

n_cs = comparison["case_study"].n_unique()
print(
    f"Allocators × case studies (spine-pinned): {len(comparison)} rows across {n_cs} case studies"
)
comparison.head(10)

# %% [markdown]
# <a id="highest-sharpe-allocator-by-case-study"></a>
#
# ## 各案例研究中 Sharpe 最高的配置器
#
# 每个数据集的哪种配置方法取得了最高 Sharpe？

# %%
best_per_cs = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select(
        "display_name",
        "label",
        "allocator",
        "top_k",
        "sharpe",
        "sortino",
        "total_return",
        "max_drawdown",
    )
    .sort("sharpe", descending=True, nulls_last=True)
)
print("Best allocator per case study (sorted by Sharpe):\n")
best_per_cs

# %% [markdown]
# <a id="sharpe-by-allocator-bar-chart"></a>
#
# ## 按配置器比较 Sharpe（柱状图）
#
# 直接比较各案例研究中每种配置器所取得的最佳 Sharpe。

# %%
best_data = best_per_cs.to_pandas()

fig, ax = plt.subplots(figsize=(10, 5))
colors_map = {}
color_cycle = plt.cm.Set2.colors
for i, alloc in enumerate(best_data["allocator"].unique()):
    colors_map[alloc] = color_cycle[i % len(color_cycle)]

bars = ax.barh(
    best_data["display_name"],
    best_data["sharpe"],
    color=[colors_map.get(a, "steelblue") for a in best_data["allocator"]],
)
ax.set_xlabel("Sharpe Ratio")
ax.set_title("Best Allocator Sharpe by Case Study")
ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)

for bar, alloc in zip(bars, best_data["allocator"], strict=False):
    x_pos = bar.get_width()
    ax.text(
        x_pos + 0.05 if x_pos >= 0 else x_pos - 0.05,
        bar.get_y() + bar.get_height() / 2,
        alloc.replace("_", " "),
        va="center",
        ha="left" if x_pos >= 0 else "right",
        fontsize=8,
    )

show_with_alt(
    fig,
    "Bar chart of the highest Sharpe reached by any allocator in each case "
    "study, ordered by that Sharpe, with a reference line at zero.",
)

# %% [markdown]
# **图表解读**：每个案例研究对应一条水平柱，其长度表示该案例中最佳配置器的 Sharpe，标签和颜色标明配置器名称。柱条按 Sharpe 排序，
# 并以零值为参考线。由于每条柱已经是多个配置器中的最大值，这张图只能比较案例研究，不能说明单个案例中配置器选择带来了多大价值；
# 下方热图列出每个案例研究的所有配置器，可用于比较它们的差异。

# %% [markdown]
# <a id="equal-weight-baseline-vs-best-allocator"></a>
#
# ## 等权基线与最佳配置器
#
# 配置器选择比最简单的基线提升了多少？
#
# 基线从**信号**阶段读取，而不是来自 `equal_weight` 配置器。`equal_weight` 从各案例研究的配置器菜单中移除，原因是等权本身就是基线；
# 若再把它列为一种备选，就会把基线作为竞争者重新运行（见 `reference/CASE_STUDY_PIPELINE.md` 第 4 节）。截至 2026-09-18，九个注册表中
# `equal_weight` 在 `stage='allocation'` 下都没有记录，因此本节过去使用的筛选匹配不到任何内容，所有案例研究的 `ew_sharpe`、`sharpe_diff` 和
# `pct_improvement` 都是 null——这一节完全没有报告数值。不进行任何配置的情况记录在前一个阶段，且使用同一个主干预测；`is_unallocated` 会选出这类结果。

# %%
_signal_spine = load_chapter_backtests("ch16", case_studies=CS_LIST, metrics=["sharpe"]).filter(
    spine_filter
)
ew_sharpes = (
    _signal_spine.filter(
        pl.col("sharpe").is_not_null()
        & pl.col("spec_json").map_elements(is_unallocated, return_dtype=pl.Boolean)
    )
    .group_by("case_study")
    .agg(ew_sharpe=pl.col("sharpe").max())
)

best_sharpes = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", best_sharpe=pl.col("sharpe"), best_allocator=pl.col("allocator"))
)

improvement = (
    best_sharpes.join(ew_sharpes, on="case_study", how="left")
    .with_columns(
        display_name=pl.col("case_study").replace(SHORT_NAMES),
        sharpe_diff=pl.col("best_sharpe") - pl.col("ew_sharpe"),
    )
    .with_columns(
        # 没有等权运行可供比较时，结果应为 null，而不是零。零表示“配置器没有带来变化”，这是一种测量结果；
        # 基线缺失则表示没有测量。
        pct_improvement=pl.when(pl.col("ew_sharpe").abs() > 0.001)
        .then((pl.col("sharpe_diff") / pl.col("ew_sharpe").abs()) * 100)
        .otherwise(None),
    )
    .sort("sharpe_diff", descending=True)
)
print("Sharpe improvement from equal-weight to best allocator:\n")
improvement.select(
    "display_name", "ew_sharpe", "best_sharpe", "best_allocator", "sharpe_diff", "pct_improvement"
)

# %% tags=["results"]
_with_ew = improvement.filter(pl.col("ew_sharpe").is_not_null())
_without = improvement.filter(pl.col("ew_sharpe").is_null())
display(
    Markdown(
        f"{_with_ew.height} of {improvement.height} case studies in this "
        "comparison carry a signal-stage equal-weight baseline on the spine "
        "prediction, so only those can be measured against it"
        + (
            f". The rest ({', '.join(_without['display_name'].to_list())}) have "
            "a highest-Sharpe allocator but nothing to compare it with, and are "
            "left blank rather than credited with a zero improvement"
            if _without.height
            else ""
        )
        + "."
        + (
            (
                " In every one of them the highest-Sharpe allocator is equal "
                "weight itself, so no alternative improved on the baseline."
                if (_with_ew["sharpe_diff"].abs() < 1e-9).all()
                else f" Where the comparison can be made, the change ranges from "
                f"{_with_ew['sharpe_diff'].min():+.3f} to "
                f"{_with_ew['sharpe_diff'].max():+.3f} Sharpe."
            )
            if _with_ew.height
            else ""
        )
    )
)

# %% [markdown]
# <a id="allocator-performance-heatmap"></a>
#
# ## 配置器表现热图
#
# 展示各案例研究中出现了哪些配置器，以及它们的相对表现。

# %%
# 找出最常见的配置器
alloc_counts = comparison.group_by("allocator").agg(n=pl.len()).sort("n", descending=True)
common_allocators = alloc_counts.head(5)["allocator"].to_list()

heatmap_data = (
    comparison.filter(pl.col("allocator").is_in(common_allocators))
    .group_by("display_name", "allocator")
    .agg(sharpe=pl.col("sharpe").max())
    .pivot(on="allocator", index="display_name", values="sharpe")
)

cs_names = heatmap_data["display_name"].to_list()
alloc_cols = [c for c in heatmap_data.columns if c != "display_name"]
data_matrix = heatmap_data.select(alloc_cols).to_numpy()
mask = np.isnan(data_matrix)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(
    np.where(mask, 0, data_matrix),
    cmap="RdYlGn",
    aspect="auto",
    vmin=-1,
    vmax=1,
)

for i in range(len(cs_names)):
    for j in range(len(alloc_cols)):
        val = data_matrix[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)
        else:
            ax.text(j, i, "N/A", ha="center", va="center", color="gray", fontsize=8)

ax.set_xticks(range(len(alloc_cols)))
ax.set_xticklabels([a.replace("_", " ").title() for a in alloc_cols], rotation=30, ha="right")
ax.set_yticks(range(len(cs_names)))
ax.set_yticklabels(cs_names)
ax.set_title("Allocator Sharpe Ratios Across Case Studies")
fig.colorbar(im, ax=ax, label="Sharpe Ratio", shrink=0.8)
show_with_alt(
    fig,
    "Heatmap with one row per case study and one column per allocator, each cell "
    "annotated with that pair's Sharpe and coloured red through green over the "
    "range minus one to one, with untested pairs marked N/A.",
)

# %% [markdown]
# **热图解读**：每行对应一个案例研究，每列对应一种配置器，颜色表示 Sharpe。单元格缺失（N/A）意味着该数据集没有测试这种配置器——
# 例如只做多或禁止卖空等策略约束会排除某些方法——这与 Sharpe 接近零的单元格不同。横向查看一行，可了解配置器选择对该案例的影响；
# 纵向查看一列，则可判断某种配置器在不同市场中的表现是否一致。

# %% [markdown]
# <a id="signal-strength-vs-allocation-impact"></a>
#
# ## 信号强度与配置影响
#
# 底层信号越强，配置器选择的影响就越大吗？我们比较各案例研究中最佳与最差配置器 Sharpe 之间的差距。

# %%
spread_df = (
    comparison.group_by("case_study")
    .agg(
        display_name=pl.col("display_name").first(),
        best_sharpe=pl.col("sharpe").max(),
        worst_sharpe=pl.col("sharpe").min(),
        n_allocators=pl.col("allocator").n_unique(),
    )
    .with_columns(spread=pl.col("best_sharpe") - pl.col("worst_sharpe"))
    .sort("spread", descending=True)
)
print("Allocator Sharpe spread (best - worst) per case study:\n")
spread_df.select("display_name", "best_sharpe", "worst_sharpe", "spread", "n_allocators")

# %% [markdown]
# **解读**：最高值与最低值之差，是概括配置器敏感性的最直接指标。差距大，表示投资组合构建对该数据集的结果至关重要；
# 差距小，则表示上游信号质量的影响超过了方法选择。

# %% [markdown]
# <a id="summary-statistics"></a>
#
# ## 汇总统计

# %%
positive = spread_df.filter(pl.col("best_sharpe") > 0).height
total = spread_df.height

print(f"""
=== Cross-Dataset Allocation Summary ===
Case studies loaded:    {n_cs}
Total allocator combos: {len(comparison)}

--- Signal Quality ---""")

for row in spread_df.iter_rows(named=True):
    cs = row["display_name"]
    best = row["best_sharpe"]
    spread = row["spread"]
    print(f"  {cs:20s}  Best SR: {best:+.2f}  Spread: {spread:.3f}")

print("\n--- Key Findings ---")
print(f"- Positive best Sharpe in {positive}/{total} case studies")
if spread_df.height > 0:
    widest = spread_df.row(0, named=True)
    tightest = spread_df.sort("spread").row(0, named=True)
    print(
        f"- Largest allocation sensitivity: {widest['display_name']} (spread={widest['spread']:.3f})"
    )
    print(
        f"- Smallest allocation sensitivity: {tightest['display_name']} "
        f"(spread={tightest['spread']:.3f})"
    )
print("- No single allocator has the highest Sharpe in every case study")

# %% [markdown]
# <a id="uplift-breadth-is-allocation-improvement-broad-or-narrow"></a>
#
# ## 提升广度：配置带来的改善是普遍还是局部？
#
# 实务中需要知道：配置带来的改善是由一个幸运组合驱动，还是大多数配置器都优于基线？局部提升（只有一种配置器带来改善）
# 不如广泛提升（大多数配置器都有改善）可靠。

# %%
breadth_rows = []
_EW_BY_CS = dict(zip(ew_sharpes["case_study"], ew_sharpes["ew_sharpe"], strict=True))
for cs_id in comparison["case_study"].unique().sort().to_list():
    # 出于同样的原因，基线从 `ew_sharpes`（信号阶段）读取：没有案例研究将 `equal_weight` 作为配置器运行，
    # 因此从 `comparison` 中读取会跳过所有案例，导致广度表为空。
    ew_sr = _EW_BY_CS.get(cs_id)
    if ew_sr is None:
        continue
    non_ew = comparison.filter(pl.col("case_study") == cs_id)
    if non_ew.is_empty():
        continue
    n_better = non_ew.filter(pl.col("sharpe") > ew_sr).height
    n_total = non_ew.height
    breadth_rows.append(
        {
            "case_study": cs_id,
            "display_name": SHORT_NAMES.get(cs_id, cs_id),
            "ew_sharpe": round(ew_sr, 3),
            "n_allocators_tested": n_total,
            "n_beat_ew": n_better,
            "pct_beat_ew": round(100 * n_better / n_total, 0) if n_total > 0 else 0,
            # 过去 "narrow" 会把零改善的情况也纳入其中，导致“一两个配置器胜过基线”和“没有配置器胜过基线”被标成同一类。
            "breadth": "none"
            if n_better == 0
            else "broad"
            if n_better / max(n_total, 1) > 0.5
            else "moderate"
            if n_better / max(n_total, 1) > 0.25
            else "narrow",
        }
    )

breadth = (
    pl.DataFrame(breadth_rows).sort("pct_beat_ew", descending=True)
    if breadth_rows
    else pl.DataFrame()
)

# %%
if not breadth.is_empty():
    print("=== Allocation Uplift Breadth ===")
    print(
        breadth.select(
            "display_name",
            "ew_sharpe",
            "n_beat_ew",
            "n_allocators_tested",
            "pct_beat_ew",
            "breadth",
        )
    )

    for _label in ("broad", "moderate", "narrow", "none"):
        _n = breadth.filter(pl.col("breadth") == _label).height
        if _n:
            print(f"\n{_label} uplift: {_n}/{breadth.height}")
    _n_compared = comparison["case_study"].n_unique()
    if breadth.height < _n_compared:
        _dropped = sorted(set(comparison["case_study"].unique()) - set(breadth["case_study"]))
        print(
            f"\nExcluded for having no equal-weight run to compare against "
            f"({len(_dropped)} of {_n_compared}): "
            + ", ".join(SHORT_NAMES.get(c, c) for c in _dropped)
        )
else:
    print("No case study has both an equal-weight run and an alternative to compare it with.")

# %% [markdown]
# **解读**："Broad" 表示大多数非等权配置器都优于等权基线，因此提升不依赖具体选择了哪一个。"Narrow" 表示只有一两个配置器超过基线，
# 因而改善取决于配置器选择。"None" 表示没有任何备选方法胜过等权，这是另一种结果，不能归为局部提升。这一点对第 20 章很重要：
# 广泛提升更可信，可能是真实改善；局部提升则可能来自选择偏差。

# %% [markdown]
# <a id="when-does-allocation-optimization-help"></a>
#
# ## 何时配置优化有帮助？
#
# 前几节报告了各数据集上的配置提升。这里我们提出一个结构性问题：**什么因素能预测优化是否有帮助？**我们假设有两个因素：
#
# - **信号强度**（等权基线 Sharpe）：信号强时，大多数配置器都会获得正收益，优化能增加的价值就不多。
# - **资产池规模**：在宽泛的资产池中，配置决定持仓集中度；在较窄的资产池中，top-$k$ 选择占主导。
#
# 只要有足够多的案例研究同时具备配置提升和主干预测上的信号阶段等权基线，下方散点图就会据此检验这一假设。
# 不满足条件时，单元格会列出符合条件的案例，而不是绘制散点图。

# %% [markdown]
# 接下来分析“何时 MVO 有帮助”这一问题的结构性特征。用于衡量提升的等权基线，是主干预测在信号阶段的结果——也就是上方比较使用的
# 同一个 `ew_sharpes`——因此该提升反映的是在案例研究所报告的配置上进行配置，相较于完全不做配置所带来的变化。若改为在所有预测中
# 选取最佳基线，提升就会混入模型或标签变化的影响；下方的 `best_alloc` 固定在主干上，两者之差才是配置器的贡献。

# %%
UNIVERSE_SIZES = dict(
    pl.read_parquet(get_chapter_dir(20) / "output" / "overview.parquet")
    .select("cs_id", "universe")
    .iter_rows()
)

# %%
# %%
# 来自第 17 章的各案例最佳配置器 Sharpe
best_alloc = (
    comparison.sort("sharpe", descending=True, nulls_last=True)
    .unique(subset=["case_study"], keep="first")
    .select("case_study", best_sharpe=pl.col("sharpe"))
)

mvo_data = best_alloc.join(ew_sharpes, on="case_study", how="inner").with_columns(
    display_name=pl.col("case_study").replace(SHORT_NAMES),
    uplift=pl.col("best_sharpe") - pl.col("ew_sharpe"),
)

mvo_rows = []
for row in mvo_data.iter_rows(named=True):
    mvo_rows.append(
        {
            "case_study": row["case_study"],
            "display_name": row["display_name"],
            "ew_sharpe": float(row["ew_sharpe"]),
            "best_sharpe": float(row["best_sharpe"]),
            "uplift": float(row["uplift"]),
            "universe_size": UNIVERSE_SIZES.get(row["case_study"], 0),
        }
    )

# 显式声明 schema，使空结果也保留这些列：直接构造 `pl.DataFrame([])` 时没有列，下面的单元格就会因找不到 `ew_sharpe` 而抛出
# ColumnNotFoundError，而不是报告没有案例符合条件。
mvo_df = pl.DataFrame(
    mvo_rows,
    schema={
        "case_study": pl.Utf8,
        "display_name": pl.Utf8,
        "ew_sharpe": pl.Float64,
        "best_sharpe": pl.Float64,
        "uplift": pl.Float64,
        "universe_size": pl.Int64,
    },
)

# %%
# 散点图：信号强度与配置提升
if mvo_df.height >= 3:
    fig, ax = plt.subplots(figsize=(10, 7))

    ew_vals = mvo_df["ew_sharpe"].to_list()
    uplift_vals = mvo_df["uplift"].to_list()
    sizes = [max(30, n / 8) for n in mvo_df["universe_size"].to_list()]
    names = mvo_df["display_name"].to_list()

    # 按提升是否为正着色
    colors = ["#2ecc71" if u > 0 else "#e74c3c" for u in uplift_vals]

    ax.scatter(ew_vals, uplift_vals, s=sizes, c=colors, alpha=0.7, edgecolors="white", zorder=5)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")

    for name, x, y in zip(names, ew_vals, uplift_vals, strict=False):
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
            color="#475569",
        )

    ax.set_xlabel("Signal Strength (EW Baseline Sharpe)")
    ax.set_ylabel("Allocation Uplift (Best Allocator − EW Sharpe)")
    ax.set_title("When Does Allocation Optimization Help?")

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.text(
        xlim[1] * 0.95,
        ylim[1] * 0.9,
        "Strong signal\n+ optimization helps",
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#0f7c3a",
        bbox={"facecolor": "white", "edgecolor": "#0f7c3a", "alpha": 0.85, "pad": 3},
    )
    ax.text(
        xlim[0] + (xlim[1] - xlim[0]) * 0.05,
        ylim[0] + (ylim[1] - ylim[0]) * 0.05,
        "Weak signal\n+ optimization hurts",
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#a32222",
        bbox={"facecolor": "white", "edgecolor": "#a32222", "alpha": 0.85, "pad": 3},
    )

    from matplotlib.lines import Line2D

    size_legend = [
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=5, label="N ≈ 20"),
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=10, label="N ≈ 300"),
        Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=15, label="N ≈ 2000+"),
    ]
    ax.legend(
        handles=size_legend,
        title="Universe Size",
        loc="lower right",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
    )

    show_with_alt(
        fig,
        "Scatter of allocation uplift against the equal-weight baseline Sharpe, "
        "one bubble per case study sized by universe size and labelled by name, "
        "with quadrant annotations naming the four possible regimes.",
    )
else:
    print(
        f"The uplift-against-baseline scatter needs at least three case studies with both an "
        f"allocation uplift and a signal-stage equal-weight baseline on the spine prediction; "
        f"{mvo_df.height} qualified "
        f"({', '.join(mvo_df['display_name'].to_list()) or 'none'}). That is an absent "
        f"measurement rather than a negative result."
    )


# %% [markdown]
#
# %%
def uplift_interpretation(mvo_df: pl.DataFrame) -> str:
    """根据数据框中的结果解读散点图，而非预先断言结论。

    早期版本声称所有点都落在同一区域、没有弱信号案例进入比较，并把图称作等待重建的模板。这描述的是错误的等权筛选器留下的唯一一个点；
    即使后来有八个案例，该单元格仍继续打印这一结论。因此，下文每句话都以实际生成它的数据框为依据，`MAX_CASE_STUDIES` 也使这些边界情况
    能够被实际检验，而不只是设想：

    * 最大值分别来自改善和受损的子集，因此同一观测不会既是最大收益，也是最大损失；
    * 提升恰为零的观测不属于任一子集，因此会被单独计数并点名，而不会并入其中一类；只有子集覆盖整个数据框时才使用“全部”一词；
    * 结尾结论要求正负两种情况同时存在。若两个子集的基线互不重叠，就会报告高低方向，因为下文的机制预测了一个方向——排序较弱时配置会造成损害——
      反向结果则会与之矛盾。
    """
    if not mvo_df.height:
        return "None qualified, so there is no range to report and the plane is empty."

    helped = mvo_df.filter(pl.col("uplift") > 0)
    hurt = mvo_df.filter(pl.col("uplift") < 0)
    unchanged = mvo_df.height - helped.height - hurt.height
    quadrants = {(row["ew_sharpe"] > 0, row["uplift"] > 0) for row in mvo_df.iter_rows(named=True)}

    tally = f"Allocation helps in {helped.height} of them and hurts in {hurt.height}"
    tally += f", and changes nothing in {unchanged}." if unchanged else "."
    lines = [
        f"Their baselines run from {mvo_df['ew_sharpe'].min():+.2f} to "
        f"{mvo_df['ew_sharpe'].max():+.2f} Sharpe and their uplifts from "
        f"{mvo_df['uplift'].min():+.2f} to {mvo_df['uplift'].max():+.2f}, "
        f"occupying {len(quadrants)} of the four quadrants.",
        tally,
    ]
    if helped.height:
        best = helped.sort("uplift", descending=True).row(0, named=True)
        lines.append(
            f"The largest gain is {best['display_name']} at {best['uplift']:+.2f} on a "
            f"{best['ew_sharpe']:+.2f} baseline."
        )
    if hurt.height:
        worst = hurt.sort("uplift").row(0, named=True)
        lines.append(
            f"The largest loss is {worst['display_name']} at {worst['uplift']:+.2f} on a "
            f"{worst['ew_sharpe']:+.2f} baseline."
        )

    if helped.height and hurt.height:
        if (
            helped["ew_sharpe"].min() <= hurt["ew_sharpe"].max()
            and hurt["ew_sharpe"].min() <= helped["ew_sharpe"].max()
        ):
            lines.append(
                "The two groups' baselines overlap, so baseline strength does not separate "
                "them and the sign of the uplift is not decided by it alone - which is what "
                "the hypothesis below would need."
            )
        elif hurt["ew_sharpe"].max() < helped["ew_sharpe"].min():
            lines.append(
                "Every case study allocation hurts has a weaker baseline than every one it "
                "helps, which is the direction the mechanism below predicts - a weak ranking "
                "is the one an allocator can only redistribute noise across; whether that is "
                "the mechanism or the small number of points is not decidable from these."
            )
        else:
            lines.append(
                "Every case study allocation hurts has a stronger baseline than every one it "
                "helps, which is the opposite of what the mechanism below predicts; these "
                "points are too few to weigh against it, but they do not support it."
            )
    else:
        if helped.height == mvo_df.height:
            seen = "helps in every case study here"
        elif hurt.height == mvo_df.height:
            seen = "hurts in every case study here"
        elif unchanged == mvo_df.height:
            seen = "changes nothing in any case study here"
        elif helped.height:
            seen = "never hurts here"
        else:
            seen = "never helps here"
        lines.append(
            f"Allocation {seen}, so these points cannot say whether the sign of the uplift "
            "depends on the strength of the baseline."
        )
    return f"{lines[0]}\n\n" + " ".join(lines[1:])


# %% tags=["results"]
display(
    Markdown(
        f"The scatter carries {mvo_df.height} case studies: only those with both "
        "a signal-stage equal-weight baseline and Ch17 allocation backtests on the spine "
        f"prediction qualify. {uplift_interpretation(mvo_df)}"
    )
)

# %% [markdown]
# 这张图试图检验的机制是：配置器只能在信号已排序的标的间重新分配资金；若排序所含信息很少，配置器重新分配的就是噪声，
# 而自由参数更多的方法也有更多方式拟合这些噪声。上方散点图提供了相关证据；`uplift_interpretation` 会根据数据点说明哪些结论可以得出、
# 哪些不能，而不是预先断言任何一方。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 各案例研究中获胜的配置器及其相对于等权基线的提升幅度，都是这份注册表所呈现的结果，下面会据此计算。早期版本曾将这些结果手工写在本节，
# 还为六个根本没有配置阶段回测的案例研究指定了领先配置器。

# %% tags=["results"]
_wins = best_sharpes.group_by("best_allocator").len().sort("len", descending=True)
_spread_now = spread_df.sort("spread", descending=True)
_wide, _tight = _spread_now.row(0, named=True), _spread_now.row(-1, named=True)
display(
    Markdown(
        "**Which allocator posts the highest Sharpe**: "
        + ", ".join(f"{r['best_allocator']} ({r['len']})" for r in _wins.iter_rows(named=True))
        + f", across {best_sharpes.height} case studies. "
        + (
            "No allocator wins everywhere."
            if _wins.height > 1
            else "One allocator wins in all of them, which at this sample size is "
            "not evidence that it generally does."
        )
        + f"\n\n**Allocator sensitivity** (highest minus lowest Sharpe within a "
        f"case study) runs from {_tight['spread']:.3f} ({_tight['display_name']}, "
        f"{_tight['n_allocators']} allocators) to {_wide['spread']:.3f} "
        f"({_wide['display_name']}, {_wide['n_allocators']} allocators). Where the "
        "spread is small, the choice of allocator is not what determines the "
        "result; where it is large, it is a decision that has to be made on "
        "validation data and carries the selection risk that implies."
    )
)

# %% [markdown]
# 不依赖于当前注册表的结论：
#
# - **配置不能凭空制造信号。** 所有配置器读取相同的排序；若排序没有信息，基于它重新分配资金只会改变结果的方差，而不会改变期望。
# - **配置器之间的差距本身就是有用指标。** 若某案例研究中所有配置器的结果都差不多，选择时就可以依据回测 Sharpe 以外的因素，
#   例如换手率、容量和可解释性。若差距很大，则该选择是根据验证集结果作出的，应按此对待。
# - **等权是值得超越的基线**，因为它没有可拟合的参数，也就没有过拟合空间。若某配置器无法超过等权，就等于白白承担了估计风险。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 只有已解析出主干预测的案例研究会参与比较，数量在笔记本顶部打印；其余案例仍在重建中。
# - 这里所有 Sharpe 都在验证折上衡量。配置器也是根据这些数值选出的，因此配置器之间的差距会高估其样本外价值；高估幅度未在本笔记本中估计。
# - 每个配置器都以其在不同调仓和 top-k 变体中的最高 Sharpe 表示，因此比较的是多个最大值，而每个最大值又会受到其背后变体数量的影响。
#
# **下一步**：[`06_cost_survival`](06_cost_survival.ipynb) 将用成本调整后的表现来评估相同的配置器选择。
