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
# <a id="translation-to-strategy-the-central-conversion-story"></a>
#
# # 从信号到策略：核心转化叙事
#
# **Docker 镜像**：`ml4t`
#
# IC 与 Sharpe 之间的差距是第 16–20 章的核心叙事。第 16 章通过单独案例引入这一概念；本笔记本展示**涵盖全部九个案例研究及留出集的完整图景**。
# 本笔记本还讨论入场方式、调仓频率、持有期限及选择性带来的影响——也就是 IC 如何转化为 Sharpe 的过程（配置器选择留到 §05 讨论）。
#
# 这是少数同时出现在第 16 章（引入）和第 20 章（包含留出集的完整图景）中的分析之一。核心观点是：**IC 只有经过实际实现，才能转化为 Sharpe。**
#
# **学习目标**：
# - 查看九个案例研究中 IC 到 Sharpe 的完整转化情况
# - 比较验证集与留出集 Sharpe（这种转化能否持续？）
# - 理解哪些实现因素会影响这种转化
#
# **教材对应内容**：第 20 章第 20.4 节（从信号到策略）
#
# **前置要求**：先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。

# %%
"""第 20 章从信号到策略——结合留出集考察 IC 与 Sharpe 之间的差距。"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据

# %%
variant_df = pl.read_parquet(OUTPUT_DIR / "variant_analysis.parquet")
bt_df = pl.read_parquet(OUTPUT_DIR / "backtest_comparison.parquet")
ic_df = pl.read_parquet(OUTPUT_DIR / "ic_comparison.parquet")
holdout_df = pl.read_parquet(OUTPUT_DIR / "holdout_results.parquet")
mq_df = pl.read_parquet(OUTPUT_DIR / "measurement_quality.parquet")
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

print(f"Variants: {len(variant_df)} across {variant_df['case_study'].n_unique()} case studies")
print(f"Holdout configurations: {holdout_df.height}")

# %% [markdown]
# <a id="ic-vs-sharpe-what-the-holdout-shows"></a>
#
# ## IC 与 Sharpe：留出集揭示了什么
#
# 第 16 章展示了验证集数据中的 IC 到 Sharpe 转化情况。本笔记本补充了留出集结果，但比较时必须谨慎。
#
# 该图的早期版本把验证集 IC 和留出集 IC 放在同一坐标轴上。两者并非同一种度量。产物中可用的验证集数值，是整个超参数扫描中的最大 IC；
# 留出集数值则是所选单个预测的 IC。由数十次抽样得到的最大值必然高于典型抽样值，因此无论是否发生衰减，图中每个箭头都指向左侧。
# 这张图人为制造了它原本试图衡量的衰减。
#
# 因此改为两个面板，各自比较同类度量。左图完全基于留出集衡量 IC 到 Sharpe 的转化，并使用注册表中存储的两项指标区间。
# 右图比较同一所选配置的验证集 Sharpe 与留出集 Sharpe，只有在这里才可以讨论是否衰减。

# %%
selected = holdout_df.join(
    mq_df.select("cs_id", "rank1_val_sharpe"), on="cs_id", how="left"
).with_columns(label_name=pl.col("cs_id").replace_strict(DISPLAY_NAMES, default=pl.col("cs_id")))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
colors = plt.cm.tab10(np.linspace(0, 1, max(selected.height, 1)))

ax = axes[0]
for i, row in enumerate(selected.iter_rows(named=True)):
    ax.errorbar(
        row["holdout_ic"],
        row["holdout_sharpe"],
        xerr=[
            [row["holdout_ic"] - row["holdout_ic_ci_lo"]],
            [row["holdout_ic_ci_hi"] - row["holdout_ic"]],
        ]
        if row["holdout_ic_ci_lo"] is not None
        else None,
        yerr=[
            [row["holdout_sharpe"] - row["holdout_sharpe_ci_lo"]],
            [row["holdout_sharpe_ci_hi"] - row["holdout_sharpe"]],
        ]
        if row["holdout_sharpe_ci_lo"] is not None
        else None,
        fmt="D",
        color=colors[i],
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=0.6,
        elinewidth=1,
        capsize=3,
        alpha=0.9,
        label=row["label_name"],
    )
ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
ax.set_xlabel("Holdout IC (95% interval)")
ax.set_ylabel("Holdout Sharpe (95% interval)")
ax.set_title("Translation measured on the holdout")
ax.legend(fontsize=7, loc="best")

ax = axes[1]
_paired = selected.filter(
    pl.col("rank1_val_sharpe").is_not_null() & pl.col("holdout_sharpe").is_not_null()
)
for i, row in enumerate(_paired.iter_rows(named=True)):
    ax.annotate(
        "",
        xy=(1, row["holdout_sharpe"]),
        xytext=(0, row["rank1_val_sharpe"]),
        arrowprops={"arrowstyle": "->", "color": colors[i], "lw": 1.6, "alpha": 0.85},
    )
    ax.text(
        1.03,
        row["holdout_sharpe"],
        row["label_name"],
        fontsize=8,
        va="center",
        color=colors[i],
    )
ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
ax.set_xlim(-0.15, 1.75)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Validation", "Holdout"])
ax.set_ylabel("Sharpe of the selected configuration")
ax.set_title("The same configuration, before and after the holdout")

show_with_alt(
    fig,
    "Left: holdout IC against holdout Sharpe for each selected configuration, "
    "with 95 percent intervals on both axes; the intervals are wide enough that "
    "most points are not separated from zero. Right: arrows from each case "
    "study's validation Sharpe to its holdout Sharpe for the same configuration.",
)

# %% tags=["results"]
_up = _paired.filter(pl.col("holdout_sharpe") > pl.col("rank1_val_sharpe")).height
_ic_pos = selected.filter(pl.col("holdout_ic_ci_lo") > 0).height
_sh_pos = selected.filter(pl.col("holdout_sharpe_ci_lo") > 0).height
display(
    Markdown(
        f"{selected.height} case studies reached the holdout. Of those, "
        f"{_ic_pos} {'has' if _ic_pos == 1 else 'have'} a holdout IC whose 95 "
        f"percent interval lies entirely above zero, and {_sh_pos} "
        f"{'has' if _sh_pos == 1 else 'have'} a holdout Sharpe whose interval "
        "does. "
        f"Of the {_paired.height} with a validation Sharpe to compare against, "
        f"{_up} came out higher on the holdout than on validation and "
        f"{_paired.height - _up} came out lower.\n\n"
        "Sharpe moving in both directions is what selection noise looks like. "
        "The intervals are the reason to be careful here: a configuration can move a "
        "long way between the two splits without that movement being "
        "distinguishable from the width of either estimate."
    )
)

# %% [markdown]
# <a id="where-the-ic-leading-and-sharpe-leading-families-diverge"></a>
#
# ## IC 领先与 Sharpe 领先的模型家族为何不同
#
# 平均 IC 最高的模型家族，不一定也是回测 Sharpe 最高的家族。IC 衡量预测的排序；Sharpe 衡量依据该排序构建的投资组合，
# 在入场机制、仓位规模、调仓频率和成本共同作用后实际取得的收益。下方比较考察两者有多常一致。
#
# 只有两项指标都存在时，才能进行比较。四个案例研究登记了预测，却没有回测，因此有 IC 领先家族，却没有 Sharpe 领先家族。
# 图中仍展示这些案例，但不将其计入一致性统计；它们不会被记为不一致——早期版本把 IC 领先家族与空字符串比较，
# 因而据此记录了四行 "No"。

# %%
_ic_leaders = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .select("case_study", ic_leader="family", ic_lead_value="ic_mean")
)
_sharpe_leaders = pl.DataFrame(
    [
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "sharpe_leader": (
                data["pipeline_summary"].get("backtest", {}).get("best_source", "") or ""
            ).split("/")[0]
            or None,
            "val_sharpe": data["pipeline_summary"].get("backtest", {}).get("ml_sharpe"),
        }
        for cs, data in synthesis.items()
    ]
)
leader_df = (
    _ic_leaders.join(_sharpe_leaders, on="case_study", how="full", coalesce=True)
    .join(
        holdout_df.select("case_study", "holdout_sharpe"),
        on="case_study",
        how="left",
    )
    .with_columns(
        agree=pl.when(pl.col("sharpe_leader").is_null())
        .then(pl.lit("no backtest"))
        .when(pl.col("ic_leader") == pl.col("sharpe_leader"))
        .then(pl.lit("yes"))
        .otherwise(pl.lit("no"))
    )
    .sort("ic_lead_value", descending=True, nulls_last=True)
)
leader_df

# %% tags=["results"]
_comparable = leader_df.filter(pl.col("agree") != "no backtest")
_agreed = _comparable.filter(pl.col("agree") == "yes")
display(
    Markdown(
        f"Of {leader_df.height} case studies, {_comparable.height} have both an "
        f"IC leader and a Sharpe leader. They name the same family in "
        f"{_agreed.height} of those"
        + (f" ({', '.join(_agreed['case_study'].to_list())})" if _agreed.height else "")
        + f" and different families in {_comparable.height - _agreed.height}. "
        f"The remaining {leader_df.height - _comparable.height} have no "
        "registered backtests and cannot answer the question either way."
    )
)

# %% [markdown]
# 可比较的案例研究只有这么多，因此这个计数本身不能得出定论。但它确实表明，两者并非天然一致：模型生成的排序与基于该排序构建的投资组合所获收益，
# 中间隔着实现过程中的所有环节。这正是流程要运行回测阶段、而不是依据 IC 选完就停止的原因，也说明只报告 IC 的模型比较仍未回答应该交易什么。

# %% [markdown]
# <a id="cadence"></a>
#
# ## 调仓频率
#
# 调仓频率决定信号需要克服多大的摩擦。15 分钟策略的组合换手频率比日频策略高几个数量级，日频又比月频高很多倍；
# 因此，即使每期优势相同，持仓时间不同也会导致净表现大不相同。
#
# 这就是背后的作用机制。下方数字是否证明了这一点，是另一个问题；答案是否定的：面板中的每种调仓频率都由不同的案例研究构成，
# 因此频率差异与案例差异完全混杂。这张表只是在描述实际运行过的内容。

# %%
cadence_stats = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("cadence")
    .agg(
        n_variants=pl.len(),
        n_case_studies=pl.col("case_study").n_unique(),
        median_sharpe=pl.col("sharpe").median().round(3),
        mean_sharpe=pl.col("sharpe").mean().round(3),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100).round(1),
    )
    .sort("median_sharpe", descending=True)
)

# %% [markdown]
# <a id="signal-sharpe-by-rebalancing-cadence"></a>
#
# ### 不同调仓频率下的信号 Sharpe

# %%
cadence_stats

# %% tags=["results"]
_backtested = variant_df.filter(pl.col("sharpe").is_not_null())
_by_cad = (
    _backtested.group_by("cadence")
    .agg(n_cs=pl.col("case_study").n_unique(), cs=pl.col("case_study").unique())
    .sort("n_cs", descending=True)
)
_no_bt = sorted(set(variant_df["cadence"].unique()) - set(_backtested["cadence"].unique()))
display(
    Markdown(
        "Cadences with backtested variants: "
        + "; ".join(
            f"**{r['cadence']}** ({r['n_cs']} case "
            f"{'study' if r['n_cs'] == 1 else 'studies'}: {', '.join(sorted(r['cs']))})"
            for r in _by_cad.iter_rows(named=True)
        )
        + ". "
        + (
            f"No variant at {', '.join(_no_bt)} cadence has a registered "
            "backtest, so the higher-frequency end of the comparison is absent "
            "rather than weak. "
            if _no_bt
            else ""
        )
        + "Any cadence represented by a single case study cannot be separated "
        "from that case study, and the median Sharpe attributed to it is that "
        "case study's median."
    )
)

# %% [markdown]
# <a id="signal-sharpe-distribution-per-case-study"></a>
#
# ## 各案例研究的信号 Sharpe 分布
#
# 每个案例研究的最高 Sharpe 并不能说明扫描中其他配置的表现。若从大样本中选出最大值，该配置按定义就来自样本的上尾；
# 它在上尾中有多极端，取决于尝试的配置数量和结果的离散程度。下方箱线图展示了这些最大值所来自的分布。
#
# 这正是 Deflated Sharpe Ratio（DSR）要处理的多重检验问题：根据产生最大值的试验次数对最大值进行折减。本笔记本不计算 DSR，
# 而是展示计算 DSR 所依据的分布。图中只包含已登记回测的案例研究。

# %%
cadence_colors = {
    "15min": "#d62728",
    "8h": "#ff7f0e",
    "daily": "#1f77b4",
    "monthly": "#2ca02c",
}

cs_order = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study")
    .agg(best=pl.col("sharpe").max())
    .sort("best", descending=True)["case_study"]
    .to_list()
)

cs_sharpes = []
cs_labels = []
cs_colors_list = []
for cs_name in cs_order:
    sub = variant_df.filter((pl.col("case_study") == cs_name) & pl.col("sharpe").is_not_null())
    if sub.is_empty():
        continue
    cs_sharpes.append(sub["sharpe"].to_numpy())
    cs_labels.append(cs_name)
    cs_colors_list.append(cadence_colors.get(sub["cadence"][0], "gray"))

fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot(
    cs_sharpes,
    tick_labels=cs_labels,
    vert=True,
    patch_artist=True,
    medianprops={"color": "black", "linewidth": 1.5},
    flierprops={"markersize": 3, "alpha": 0.3},
)
for patch, color in zip(bp["boxes"], cs_colors_list, strict=False):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.3)
ax.set_ylabel("Signal-stage Sharpe")
ax.set_title("Distribution of signal-stage backtests per case study")
ax.tick_params(axis="x", rotation=30)

cs_medians = np.array([np.median(s) for s in cs_sharpes]) if cs_sharpes else np.array([0.0])
all_sharpes = np.concatenate(cs_sharpes) if cs_sharpes else np.array([0.0])
y_lo = float(min(cs_medians.min() - 1.5, np.quantile(all_sharpes, 0.10) - 0.2))
y_hi = float(max(cs_medians.max() + 1.5, np.quantile(all_sharpes, 0.90) + 0.2))
ax.set_ylim(max(y_lo, -5.0), min(y_hi, 4.0))

for i, (label, sharpes) in enumerate(zip(cs_labels, cs_sharpes, strict=False), start=1):
    median = float(np.median(sharpes))
    if median < ax.get_ylim()[0]:
        ax.annotate(
            f"median {median:.1f}",
            xy=(i, ax.get_ylim()[0]),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#a32222",
            arrowprops={"arrowstyle": "->", "color": "#a32222", "lw": 0.6},
        )

used_cadences = list(dict.fromkeys(cs_colors_list))
color_to_cadence = {v: k for k, v in cadence_colors.items()}
handles = [
    Patch(facecolor=c, alpha=0.6, label=color_to_cadence[c])
    for c in used_cadences
    if c in color_to_cadence
]
if handles:
    ax.legend(handles=handles, loc="upper right", fontsize=8, title="Cadence")
show_with_alt(
    fig,
    "Box plots of signal-stage Sharpe, one box per case study with a registered "
    "backtest, ordered by best Sharpe and coloured by rebalancing cadence, with "
    "a reference line at zero.",
)

# %% tags=["results"]
_spread = (
    _backtested.group_by("case_study")
    .agg(
        n=pl.len(),
        lo=pl.col("sharpe").min(),
        med=pl.col("sharpe").median(),
        hi=pl.col("sharpe").max(),
    )
    .with_columns(width=pl.col("hi") - pl.col("lo"), gap=pl.col("hi") - pl.col("med"))
    .sort("width", descending=True)
)
_wide, _narrow = _spread.row(0, named=True), _spread.row(-1, named=True)
_between = _spread["med"].max() - _spread["med"].min()
_missing = sorted(set(variant_df["case_study"].unique()) - set(_spread["case_study"]))
display(
    Markdown(
        f"{_spread.height} of {variant_df['case_study'].n_unique()} case studies "
        "have backtested variants"
        + (f"; {', '.join(_missing)} have none" if _missing else "")
        + f". Widest spread: **{_wide['case_study']}**, {_wide['lo']:+.2f} to "
        f"{_wide['hi']:+.2f} over {_wide['n']} configurations. Narrowest: "
        f"**{_narrow['case_study']}**, {_narrow['lo']:+.2f} to "
        f"{_narrow['hi']:+.2f} over {_narrow['n']}.\n\n"
        f"The medians span {_between:.2f} Sharpe across case studies, while the "
        f"widest single case study spans {_wide['width']:.2f} on its own. Choosing "
        "a configuration inside one case study is a larger decision than choosing "
        "between these case studies, and it is a decision made on validation data."
    )
)

# %% [markdown]
# <a id="variant-analysis-positive-sharpe-rate"></a>
#
# ## 模型变体分析：Sharpe 为正的比例
#
# 已回测的变体中，有多大比例的信号阶段 Sharpe 为正？
#
# 分母是实际进行过回测的变体数量，而不是登记的变体总数。若以所有登记变体为分母，四个完全没有回测过任何变体的案例研究就会被报告为正值比例为零，
# 从而把“测得比例为零”和“没有测量”这两种情况用同一张柱状图、同一种颜色画成一样。

# %%
variant_stats = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study")
    .agg(
        n_backtested=pl.len(),
        n_positive=(pl.col("sharpe") > 0).sum(),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100).round(1),
        best_sharpe=pl.col("sharpe").max(),
    )
    .join(
        variant_df.group_by("case_study").agg(n_registered=pl.len()),
        on="case_study",
        how="right",
    )
    .sort("pct_positive", descending=True, nulls_last=True)
)

# %% [markdown]
# <a id="positive-sharpe-rate-by-case-study"></a>
#
# ### 各案例研究 Sharpe 为正的比例

# %%
variant_stats

# %%
_plotted = variant_stats.filter(pl.col("pct_positive").is_not_null()).sort(
    "pct_positive", descending=True
)
_unmeasured = variant_stats.filter(pl.col("pct_positive").is_null())

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(_plotted["case_study"].to_list(), _plotted["pct_positive"].to_list())
ax.set_xlabel("% of backtested variants with positive signal-stage Sharpe")
ax.set_title("Share of backtested variants with positive Sharpe")
ax.set_xlim(0, 110)
ax.invert_yaxis()
for i, row in enumerate(_plotted.iter_rows(named=True)):
    ax.text(
        row["pct_positive"] + 1,
        i,
        f"{row['pct_positive']:.0f}% ({row['n_positive']}/{row['n_backtested']})",
        va="center",
        fontsize=9,
    )
if _unmeasured.height:
    ax.set_xlabel(
        ax.get_xlabel()
        + "\nnot shown, no backtested variants: "
        + ", ".join(_unmeasured["case_study"].to_list())
    )
show_with_alt(
    fig,
    "Horizontal bars giving, for each case study with backtested variants, the "
    "percentage whose signal-stage Sharpe is positive, annotated with the count "
    "over the number backtested. Case studies with no backtested variants are "
    "named under the axis rather than drawn as zero.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **IC 本身不能直接映射为 Sharpe。** 两者之间隔着实际实现：入场机制、仓位规模、调仓频率和成本。只报告 IC 的模型比较，
#   并未回答应该交易什么。
# - **IC 领先家族与 Sharpe 领先家族不一定相同**，在这份注册表中也经常不同。上方给出了计算结果；样本数很少，
#   这个结果只能描述这些案例研究，不能据此建立一般规则。
# - **所选配置的 Sharpe 是样本中的最大值。** 箱线图展示了产生这些最大值的分布；在单个案例研究中，配置间的差距
#   大于各案例研究中位数之间的差距。Deflated Sharpe Ratio 用于根据最大值背后的试验次数折减该最大值。
# - **没有测量不等于测量结果为零。** 四个案例研究登记了预测，却没有回测。它们被排除在比例统计之外并单独列出，
#   而不是与实际测量后表现不佳的案例一起被画成 0%。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 九个案例研究中只有五个有留出集结果，因此这里的每个计数都基于少数案例，无法支持一般性结论。
# - 调仓频率与案例研究相混杂：面板中每种频率对应不同的市场，二者无法分离。
# - 验证集 Sharpe 是所选配置自己的验证集数值，也正是用于选择它的数值。与留出集比较时，选择乐观偏差和实际发生的衰减
#   会同时体现，无法在此处分开。
# - 留出集区间直接取自注册表中的现存值；本笔记本不会重新计算，因此沿用其使用的自助法。
#
# **下一步**：[`05_portfolio_allocation`](05_portfolio_allocation.ipynb) 比较各案例研究的配置器选择；随后由
# [`06_cost_survival`](06_cost_survival.ipynb) 分析哪些策略能够经受现实成本。
