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
# <a id="us-firm-characteristics-feasibility-analysis"></a>
#
# # 美股公司特征：可行性分析
#
# 构建交易策略之前，值得先确认数据是否足以支持策略。本笔记本只做这一件事：不拟合模型，也不作预测。
#
# 待检验的策略写在`config/setup.yaml`中。策略每月根据各家公司已知的信息对数千家美国公司排序，买入排名靠前的公司、卖出排名靠后的公司。该文件规定哪些公司符合条件、持仓多久调整一次、每笔交易假定成本是多少，以及如何将历史数据划分为策略设计期和测试期。本笔记本会将每项假设与数据核对，并报告结果。
#
# 数据来自Chen、Pelger和Zhu（2020）发布的面板：每家公司有46项指标，每家公司每月一行。A节会介绍这些指标，以及这套数据为何不同寻常。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 核验数据集的编码是否符合文档说明，而不是只相信文档。
# - 根据成员在股票池中的存续时间描述股票池，并说明这会影响哪些统计量的计算。
# - 统计策略每次再平衡时的横截面规模，并与组合多空两侧需要填满的持仓数比较。
# - 从一张图中读出月度变动幅度超过交易成本的比例。
# - 衡量公司在排名中的位置能保持多久：在每家公司内部计算相关性，而不是把整个面板堆成一个序列。
# - 核验历史滚动前推划分是否适合现有样本，并确保测试期没有被读取。
#
# <a id="book-reference"></a>
#
# ## 本书参考
#
# 第6章第6.2至6.6节。本笔记本通过`load_firm_characteristics`和`config/setup.yaml`读取已发布的面板，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 前置要求
#
# 除下文各节定义的内容外，没有其他前置要求。若读者尚未接触过横截面排序或滚动前推评估中的样本划分，这两个概念都会在首次使用时说明。

# %%
"""美股公司特征案例研究：可行性分析。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from matplotlib.ticker import PercentFormatter

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.artifact_specs import resolve_label_horizon
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
START_DATE = "1990-01-01"
END_DATE = "2016-12-31"
ACF_LAGS = 12

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略所依赖的所有假设都在`config/setup.yaml`中声明，本笔记本直接读取这些值而不重复定义，因此两处不会不一致。这里有四组重要设置，每组都决定了下文要检验的一项内容。
#
# **历史数据如何划分。**样本从1990年持续到2016年底。最后一年是*留出期*：设计策略时不查看这段历史，因此最终在该时期评估时，结果不会只是对已在同一数据上调好的选择进行复演。本笔记本中的所有计算都使用更早的部分，也就是开发期；`holdout_start`标记两者的分界。
#
# **策略交易什么。**数据发布版包含什么，策略就使用什么。`universe.inclusion_rule`记录的是数据提供方采用的规则，而不是本案例研究自行设定的规则：只有某家公司当月的46项指标全部可用，该公司当月才会进入面板。这里无法进行流动性筛选，因为发布数据中没有价格、成交量或股份数量可供筛选。`setup.yaml`确实规定了需要填满的持仓数：排序两侧各最多持有50家公司，因此每次月度再平衡时至少要有100家公司。
#
# **交易成本如何假定。**这里使用一个区间，而不是单个数值：`costs.per_leg_cost_bps_range`给出单边交易成本的低、高估计，成本按交易金额的一定比例计算。将区间两端都乘以2，得到一次往返交易的成本区间。B.3节会画出整个区间，而不是一条线，因为单个数值会假装具有本数据版本无法支持的精度。
#
# **预测什么。**预测下一个月的收益。这里还声明了同一结果的两个变体：一个对极端收益进行截尾，另一个将收益转换为涨跌标签。三个标签都衡量一个月的结果，因此训练集和验证集之间共用一个间隔。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = str(SETUP["labels"]["buffer"])
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
LEG_BPS = SETUP["costs"]["per_leg_cost_bps_range"]
ROUND_TRIP_BPS = (2 * LEG_BPS[0], 2 * LEG_BPS[1])
COST_LO, COST_HI = ROUND_TRIP_BPS[0] / 1e4, ROUND_TRIP_BPS[1] / 1e4
TRACKED = {"BEME": "book-to-market", "PROF": "profitability", "r12_2": "momentum"}

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(
    f"Universe: whatever the release contains, under its rule "
    f"'{SETUP['universe']['inclusion_rule']}' - a firm-month is present only when every measure is"
)
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so at least "
    f"{BREADTH_FLOOR} firms must be present in a month for the book to be filled"
)
print(
    f"Assumed cost: {LEG_BPS[0]} to {LEG_BPS[1]} basis points of the money traded per leg, so "
    f"{ROUND_TRIP_BPS[0]} to {ROUND_TRIP_BPS[1]} bps for a round trip"
)
print(
    f"Forecast horizon: {PRIMARY_LABEL}, the return over the coming month, with variants "
    f"{' and '.join(SETUP['labels']['variants'])} resolving at the same horizon"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-a-firm-characteristic-is"></a>
#
# ### 公司特征是什么
#
# **特征**是可测量的公司属性，可能有助于解释其股票后续表现：相对于所持资产的价值，股票价格有多便宜；公司盈利能力如何；近期投入了多少；股票此前涨跌多少、波动多大、交易是否容易。每家公司每月都会根据财务报表和历史价格计算这些特征。该数据版本包含46项特征。
#
# 基于这些特征的策略依赖的是相对比较，而非绝对估值。这里没有任何内容声称能够确定一家公司的价值。这些指标支持的是排序：给定两家公司，哪一家更像过去通常会在下个月表现较好的公司。因此策略进行排序，而不是预测股价。
#
# <a id="what-makes-this-release-unusual"></a>
#
# ### 这套数据为何不同寻常
#
# 有三个特点，每一个都会影响本笔记本能检查什么。
#
# 数据经过**匿名化**。公司只有标识符而没有名称，而且标识符只在数据的某个发布区块内稳定，并不贯穿整个数据版本。因此，无法查询某家公司、将其与申报文件匹配，或在整个历史期间可靠地追踪它。
#
# 数据**不含价格**。每一列要么是公司特征，要么是当月已实现收益。数据中没有报价、成交量或股份数量，因此交易成本只能设定假设值，不能直接测量；也无法根据流动性筛选股票池。
#
# 这些特征是**排名，而非原始数值**。例如，数据提供方不发布公司的账面市值比，而是每月按该比率对所有公司排序，并公布各公司在排序中的位置，再将其缩放到以零为中心的固定区间：排名最低的公司位于区间一端，最高的位于另一端，中间公司的值为零。因此，按构造，每项特征每个月都具有相同分布，它们提供的信息仅是相对位置。B.1节会核验数据是否确实采用这种编码，而不是直接相信说明。
#
# <a id="why-sorting-firms-against-each-other-is-a-strategy"></a>
#
# ### 为什么对公司进行相互排序也构成策略
#
# 该策略不预测整体市场走势。它每月根据模型从特征中读取的分数对公司排序，买入排名靠前者，卖出排名靠后者。卖出组合并不持有的股票意味着要借入这些股票，并向出借方支付费用；多头一侧没有这项成本。
#
# 同时持有排序两端，才能检验排序本身。如果组合只买入排名靠前的股票，其涨跌会同时受到市场走势和排序影响，无法单独分离排序的贡献。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略执行的日期上，横截面规模是否足够？**持仓每月调整，每个月都必须能填满组合的多空两侧。
# 2. **典型月度涨跌幅是否大于捕捉它所需的成本？**这里的成本是设定值而非实测值，因此要对照一个区间，而不是单个数值来回答。
# 3. **历史数据是否足以支持可信的评估？**样本应足够长，能多次划分训练期和验证期，同时完全保留留出期不用于筛选。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看股票池
#
# 加载器按每家公司每月返回一行，已实现的月收益保存在`ret`中。留出期只在这里划分一次，因此下文所有计算都只使用允许用于设计决策的数据。
#
# 在进行任何计算前会检查三项属性。前两项是常规检查：确保下文使用的三项特征都存在，并确保没有数据行延伸到留出期。第三项核验A节所述的编码方式——46项指标的值是否都落在排名应处的区间内。这项检查旨在抓出一种值得防范的错误：把原始水平值当成排名，或把排名当成原始水平值，数值在整个流程中仍可能看起来合理；但账面市值比或利润率在第一行就会远远超出排名区间。

# %%
window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date(), closed="both"
)
panel = load_firm_characteristics(split="all").filter(window)
research = panel.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()).sort(
    ["symbol", "timestamp"]
)
CHARACTERISTICS = [c for c in research.columns if c not in ("symbol", "timestamp", "ret", "split")]

# %%
values = research.select(CHARACTERISTICS)
lowest = float(values.min().to_numpy().min())
highest = float(values.max().to_numpy().max())
assert not set(TRACKED) - set(research.columns), "a characteristic is absent from the release"
assert research["timestamp"].max() < np.datetime64(HOLDOUT_START), "the frame reaches the holdout"
assert lowest >= -0.5 and highest <= 0.5, "a characteristic falls outside the interval of a rank"
print(
    f"{research['symbol'].n_unique():,} firms, {len(research):,} firm-months, "
    f"{research['timestamp'].n_unique():,} month-ends from {research['timestamp'].min()} to "
    f"{research['timestamp'].max()}\n"
    f"{len(CHARACTERISTICS)} characteristics, every value between {lowest:.2f} and {highest:.2f}"
)

# %% [markdown]
# 一万个匿名标识符只是计数，并不能描述股票池。读者在信任根据该面板计算的任何结果前，需要知道公司在面板中能保留多久，因为下文有两项内容取决于此。公司内部计算的统计量（B.4节）需要该公司有足够的历史记录。此外，如果股票池成员更替很快，策略就会不断买入和卖出不同公司，而B.3节的交易成本正是对这些交易收取的。
#
# 该表按公司出现的月份数分组。`share_unbroken`表示每组中月份连续、中间没有缺口的公司比例。缺口会影响相关性计算：如果下一行相隔两年，那么比较本月排名与“一个月后”排名就不再是比较相邻月份。
#
# 阅读该表时，应关注数据行的分布，而不是公司数量的分布。大多数公司的存续时间较短，但面板中的大部分数据行仍由存续较久的公司贡献。

# %%
months = research.select("timestamp").unique().sort("timestamp").with_row_index("month")
indexed = research.join(months, on="timestamp")
tenure_band = (
    pl.when(pl.col("months_present") < 24)
    .then(pl.lit("1. under 2 years"))
    .when(pl.col("months_present") < 60)
    .then(pl.lit("2. 2 to 5 years"))
    .when(pl.col("months_present") < 120)
    .then(pl.lit("3. 5 to 10 years"))
    .otherwise(pl.lit("4. 10 years or more"))
)
by_firm = indexed.group_by("symbol").agg(
    pl.len().alias("months_present"),
    (pl.col("month").max() - pl.col("month").min() + 1).alias("span"),
)
by_firm = by_firm.with_columns((pl.col("months_present") == pl.col("span")).alias("unbroken"))
tenure = (
    by_firm.with_columns(tenure_band.alias("tenure"))
    .group_by("tenure")
    .agg(
        pl.len().alias("firms"),
        pl.col("months_present").sum().alias("firm_months"),
        pl.col("unbroken").mean().round(3).alias("share_unbroken"),
    )
    .with_columns(
        (100 * pl.col("firm_months") / pl.col("firm_months").sum()).round(1).alias("pct_of_rows")
    )
    .sort("tenure")
)
with pl.Config(tbl_rows=tenure.height, tbl_cols=tenure.width):
    display(tenure)

# %% [markdown]
# <a id="b2-how-many-firms-are-available-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时有多少家公司可用
#
# 一个组合若要买入50家公司、卖出另外50家，则再平衡月份必须有100家公司可用。因此，决定策略能否构建的是每月可用的公司数，而不是整个样本期内的公司总数：对全历史求平均会掩盖横截面过于稀薄、无法填满任一侧持仓的时段。

# %%
breadth = research.group_by("timestamp").agg(pl.len().alias("n_firms")).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(
    breadth["timestamp"],
    breadth["n_firms"],
    color=COLORS["blue"],
    linewidth=1.2,
    label="firms in the cross-section",
)
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="positions to fill across both sides",
)
ax.set_ylim(0, None)
ax.set_ylabel("Firms at the month-end")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "The cross-section never comes near the number of positions to fill",
    subtitle="Firms with every measure available, counted at each month-end",
)
show_with_alt(
    fig,
    "Firms carrying every characteristic at each month-end, against the number of positions the long-short book has to fill on both sides.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 一次往返交易的成本，以及涨跌幅的价值
#
# 数据发布版不含报价，因此无法据此测量每家公司的交易成本。`setup.yaml::costs`改为声明单边成本区间，以**基点**计价——1个基点等于1%的百分之一——相对于交易金额计算。这里将区间两端都乘以2，得到往返交易成本的上下界，并同时画出两端；若把真实区间压成中点，就会显得比这套数据实际支持的更精确。
#
# 多空排序策略赚取的不是市场收益，而是买入公司与卖出公司之间的收益差。因此，与成本比较的量不是市场涨跌幅，而是一个月内公司彼此之间的收益差距。**十分位距**是一种衡量方式：逐月计算第90百分位公司的收益减去第10百分位公司的收益。如果这个差距接近往返成本，支付交易成本后就没有收益可捕获。

# %%
returns = research.select("timestamp", "ret").drop_nulls("ret")
dispersion = (
    returns.group_by("timestamp")
    .agg((pl.col("ret").quantile(0.9) - pl.col("ret").quantile(0.1)).alias("interdecile"))
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(
    dispersion["timestamp"],
    dispersion["interdecile"],
    color=COLORS["blue"],
    lw=1.2,
    label="90th minus 10th percentile of firm returns",
)
ax.axhspan(COST_LO, COST_HI, color=COLORS["copper"], alpha=0.35, label="assumed round trip")
ax.set_yscale("log")
ax.set_ylim(COST_LO / 2, None)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
ax.set_ylabel("Spread across firms in one month (log scale)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "The spread a long-short sorts within never approaches the round trip",
    subtitle="Monthly spread between the firms at the 90th and 10th percentiles",
)
show_with_alt(
    fig,
    "Monthly spread between the firms at the 90th and 10th percentiles of return, on a log scale, against the band of assumed round-trip cost.",
)

# %% [markdown]
# 该序列有两个特点会影响后续决策，值得单独说明。市场承压时，收益差会明显扩大，因此横截面排序的机会恰好在风险最高时最大。自21世纪初以来，收益差总体走低：样本中机会在缩小，而不是成本在上升。
#
# 下图直接检验成本问题。这是一条**超越曲线**，应从右侧读取：在横轴上选定一个涨跌幅，曲线给出至少达到该幅度的公司—月份观测占比。曲线与成本区间相交处，表示涨跌幅超过相应往返成本的观测比例。
#
# 这张图不是策略收益分布，而是不考虑方向的价格变动幅度分布：图中的数值都没有正负方向，也没有判断持仓会处于涨跌的哪一侧。排序能否选中正确的一侧，是第7章及之后要回答的问题；这里仅检验涨跌幅是否大到值得尝试。

# %%
magnitude, fraction = exceedance_curve(returns["ret"].abs().to_numpy())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(magnitude * 1e4, fraction, color=COLORS["blue"], lw=1.6, label="all firm-months")
ax.axvspan(*ROUND_TRIP_BPS, color=COLORS["copper"], alpha=0.35, label="assumed round trip")
ax.set_xscale("log")
ax.set_xlim(1, 3e4)
ax.set_xlabel("Absolute monthly return (bps, log scale)")
ax.set_ylabel("Fraction of firm-months at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Almost every monthly move is larger than the round trip it has to clear",
    subtitle="Absolute firm returns over the development period",
)
show_with_alt(
    fig,
    "Exceedance curve of absolute monthly firm returns: the fraction of firm-months moving at least a given size, against the assumed round-trip cost band.",
)

# %% [markdown]
# <a id="b4-how-long-a-firm-keeps-its-place-in-the-ranking"></a>
#
# ### B.4 公司在排名中的位置能保持多久
#
# 只有当某项特征在一个月末表达的信息到下个月仍然有用时，每月再平衡才值得付出相应的交易成本。由于每项特征表示的是排序位置，而非原始水平值，这个问题可以精确表述为：公司在该排序中的位置变化有多快？
#
# 这里使用**自相关**进行测量：比较公司某月的排名与若干月后的排名。将相关系数按滞后月数绘图，就能看到公司能在多长时间内保持原有位置；不同指标的结果差异很大，因此将三项指标画在一起。账面市值比和盈利能力来自一年中会重述数次的财务报表。动量是过去一段时间的收益，每月滚动计算时都会移除最早月份、加入新月份，因此即使公司本身没有变化，它的动量排名也可能变化。
#
# 自相关先在每家公司内部计算，再对公司取平均。把数千家公司的记录拼接成一个长序列再计算相关性，也会得到一个数值，但这个数值是错的：每家公司历史结束、下一家公司开始的边界处，相关的是两家互不相干的公司。月份中间存在缺口的公司会被剔除，因为缺口会让某月后的下一行看起来像紧接的下个月；历史长度不足以估计最长滞后期的公司也会被剔除。置信带表示：如果公司的排名完全不包含自身历史信息，相关系数仍可能达到多大。

# %%
unbroken = by_firm.filter(pl.col("unbroken")).select("symbol")
tracked = indexed.join(unbroken, on="symbol").sort(["symbol", "timestamp"])
acfs = {
    name: panel_acf(tracked, entity_col="symbol", value_col=name, max_lags=ACF_LAGS, min_obs=48)
    for name in TRACKED
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
for (name, label), color in zip(TRACKED.items(), palette, strict=True):
    acf = acfs[name]
    ax.plot(acf["lag"], acf["acf"], color=color, lw=1.6, marker="o", ms=3, label=label)
band = float(acfs[next(iter(TRACKED))]["band"][0])
ax.axhspan(
    -band, band, color=COLORS["neutral"], alpha=0.2, label="range expected from no information"
)
ax.set_xlabel("Months between the two ranks")
ax.set_ylabel("Correlation of a firm's rank with its own past")
ax.legend(frameon=False, fontsize=8, ncol=2)
add_message_title(
    ax,
    "Momentum ranks decay inside a year; the accounting ranks do not",
    subtitle="Averaged within each firm, over firms with an unbroken monthly history",
)
show_with_alt(
    fig,
    "Autocorrelation of a firm's cross-sectional rank with its own past, by months of lag, for book-to-market, profitability and momentum, against the band expected from no information.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 涨跌幅与成本的比较
#
# 两个数值概括了B.3节的图。第一个是月度绝对涨跌幅的中位数除以假定往返成本的中点，表示典型涨跌幅是典型成本的多少倍。第二个是涨跌幅超过成本区间上界的比例，是对同一问题更保守的衡量。
#
# 两者都不能说明策略能够盈利。下跌和上涨会被同等计数，而且无论价格涨跌，往返交易的两个单边成本都要支付。它们能排除的是一种立即失败的情况：典型涨跌幅小于捕获该涨跌幅的交易成本。

# %%
absolute = returns.select(pl.col("ret").abs().alias("move"))
median_move_bps = float(absolute["move"].median()) * 1e4
clears_cost = float((absolute["move"] > ROUND_TRIP_BPS[1] / 1e4).mean())
print(
    f"Median absolute monthly move {median_move_bps:.0f} bps against a round trip of "
    f"{ROUND_TRIP_BPS[0]} to {ROUND_TRIP_BPS[1]} bps, "
    f"{median_move_bps / np.mean(ROUND_TRIP_BPS):.0f}x the middle of that range\n"
    f"Share of moves larger than the upper end of the range {clears_cost:.3f}"
)

# %% [markdown] tags=["results"]
# 月度绝对涨跌幅中位数为706 bps，假定往返成本区间为10至40 bps；中位数是该区间中点的28倍，且0.961的公司—月份观测涨跌幅超过区间上界。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述各节提供了证据。本节将这些证据与`setup.yaml`中记录的选择对应起来，并说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 再平衡频率
#
# `setup.yaml::decision.cadence`规定在月末收盘时对公司排序，并于下一交易日开盘时交易。数据按月发布，因此没有更高频率的方案可供比较——数据本身就限定了策略可能达到的最高频率。B.4节表明，更快的频率也没有太大价值：会计类排名在相邻月份之间几乎不变，因此更频繁地再平衡，主要是在为排序噪声交易，而不是响应排序结果的变化。
#
# 数据提供方在每年6月底更新年度会计变量，并在每个月末更新次月使用的月度变量；但数据没有公布申报日期，因此本笔记本无法核验每个数值何时变得可知。这是数据发布版的局限，而非策略选择。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪种结果会迫使我们重新设计
#
# 如果没有任何结果能够叫停方案，可行性研究就失去了意义。本笔记本可能得出的叫停理由是成本过高：若典型月度涨跌幅小于捕获它所需的往返成本，排序策略支付的交易成本就会高于试图捕捉的涨跌幅。B.5节给出这项测量，第18章会基于回测实际下达的交易重复评估，而不再只比较原始涨跌幅。
#
# 其余问题都属于策略表现，而非数据属性；每项都会在相应证据所在处衡量。第7章检验排序与后续收益是否存在关联。第16章检验扣除空头侧借券费后，每单位风险的收益是否值得运行。如果收益集中在最难交易的公司上，策略就无法按规模实际取得这些收益。该数据发布版没有提供公司股票的美元交易流动性指标，因此无法回答这个问题。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何利用排序结果
#
# `setup.yaml::mapping.class`根据模型得分给公司排序，并同时持有排名两端的公司。A节解释了原因：如果组合只买入排名靠前的公司，其表现受市场走势影响的程度会与受排序影响的程度相当。
#
# 每家公司在其所在一侧都平均分配资金。风险优化权重会把公司间联动关系的估计纳入结果，因此无法再单独识别排序本身的贡献。`setup.yaml`不采用这类权重还有第二个原因：它们需要逐家公司的收益历史，而标识符只在单个数据发布区块内稳定，无法可靠提供这样的历史。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估有多少样本可用
#
# 七十五万行看起来是个大样本，但每月调整一次持仓的策略不能把每一行都当作一个独立机会。它实际拥有的时间样本是月末数。某个月横截面更宽，能提高对该月情况判断的精度，却不能多提供一个月份。

# %%
print(
    f"Month-ends {research['timestamp'].n_unique():,} | firms {research['symbol'].n_unique():,} | "
    f"firm-months {len(research):,}\n"
    f"Firms per month-end: {breadth['n_firms'].median():,.0f} at the median, "
    f"{breadth['n_firms'].min():,} at the fewest, {breadth['n_firms'].max():,} at the widest"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 数据折
#
# 模型先在一段历史数据上拟合，再在其后的时间段评估；随后两段一起向前移动，重复这一过程。每组“拟合—评估”区间称为一个**折**；这种方法称为**滚动前推**，因为每次划分都沿时间向前。
#
# 两项设置决定区间边界，回答的问题不同。训练窗口与其后验证窗口之间的间隔称为**清除期**，其长度由`labels.buffer`在`setup.yaml`中设定；这里是一个月，适用于三个标签。另一个设置`labels.horizons`表示标签结果在其时间戳之后多久才会确定，这决定了保留期开始前需要从最后一个验证窗口中让出多少数据。在这套数据中，两者长度不同。每行将一个月末观察到的特征与下个月实现的收益配对，并以该收益实现的月份为时间戳；因此结果在行所带的时间戳上已经实现，标签期限为零，也无需让出任何月份。尽管如此，清除期仍保留一个月，这是保守选择，并非数据强制要求。
# [`02_labels`](02_labels.ipynb)会直接从数据测量这种时间对齐，而不是依赖假设。
#
# 切分器接收完整样本，包括留出期，并根据`evaluation.holdout_start`自行应用留出边界；后续阶段也使用同一边界。它只接收月末日期，不接收收益，因此留出期中的任何信息都不会进入上文数值的计算。
#
# `generate_cv_splits`按时间顺序为折编号，因此折0最早，最大编号是留出期之前的最后一折。图中按从早到晚的顺序绘制各折并标注编号，所以日期向后时编号也递增；后续各阶段打印的编号相同。下方两项断言检查图中难以看清的内容：折数是否与`setup.yaml`声明的一致，以及验证窗口是否都避开留出期。随后，图直接使用切分器返回的边界，不重新计算，因此图示和折区间不会不一致。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
print(
    f"{len(splits)} folds | training {SETUP['evaluation']['train_size']} and validation "
    f"{SETUP['evaluation']['val_size']} each, purged by labels.buffer {LABEL_BUFFER}, "
    f"outcome horizon {OUTCOME_HORIZON}\n"
    f"Validation runs {min(split['val_start'] for split in splits).date()} to "
    f"{last_val.date()}, and the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Month-end")
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; one month separates each pair",
)
show_with_alt(
    fig,
    "Walk-forward fold boundaries as generate_cv_splits returned them: ten training windows each followed by its validation window, and the held-back period after the last of them.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本交付什么
#
# 不交付任何内容。股票池由数据发布版决定，因此没有供后续笔记本筛选的资格表：该面板本身只包含能够参与排序的数据。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置说明了什么
#
# 每项设置占一行：列出其证据，以及读者使用自己的数据时应在什么条件下作出不同选择。
#
# | 设置 | 证据 | 何时应作不同选择 |
# |---|---|---|
# | `universe.inclusion_rule` | B.1公司的存续时间，B.2每月末的公司数 | 可用公司数少于排序两侧所需的持仓数 |
# | `decision.cadence` | B.3涨跌幅与成本，B.4排名保持时间 | 涨跌幅不再覆盖往返成本，或排名指标在一次再平衡间隔内彻底改变 |
# | `costs.per_leg_cost_bps_range` | B.3，以及数据中没有报价这一事实 | 能够测得单家公司交易成本，或组合开始交易成本区间未覆盖的公司 |
# | `mapping.class` | B.2每月末的公司数与多空两侧需求 | 任一侧无法填满，或无法借到股票 |
# | `evaluation.n_splits` | D.1可用月末数，D.2折边界 | 留出期之前容纳不下这些数据折 |

# %%
print(
    f"universe.inclusion_rule {SETUP['universe']['inclusion_rule']} | mapping.class "
    f"{SETUP['mapping']['class']} | decision.cadence {SETUP['decision']['cadence']}\n"
    f"firms per month-end {breadth['n_firms'].min():,} to {breadth['n_firms'].max():,}, below the "
    f"{BREADTH_FLOOR} positions to fill on "
    f"{breadth.filter(pl.col('n_firms') < BREADTH_FLOOR).height} of {len(breadth)} month-ends | "
    f"costs.per_leg_cost_bps_range {LEG_BPS} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, validation "
    f"{min(split['val_start'] for split in splits).date()} to {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 每个月末的横截面包含2,032至2,826家公司，远多于排序两侧合计需要填满的100个持仓；312个月末中没有一次低于该数量。共生成10个数据折，验证窗口覆盖2006-11-30至2015-12-31，留出期从最后一个验证窗口之后的年份开始。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **先核验数据集的编码方式，再据此进行计算。**把排名当作水平值或把水平值当作排名，都会产生看似合理的数值；加载时的一项断言可以拦截这种错误。
# 2. **根据成员在股票池中的存续时间描述股票池。**典型成员拥有多少历史数据，决定哪些统计量能够计算；面板中的大部分数据行往往也并非来自数量最多的那类公司。
# 3. **在策略实际交易的日期统计股票池规模**，并与组合多空两侧需要填满的持仓数比较。对整个样本求平均会掩盖横截面稀薄的时段。
# 4. **用策略真正赚取的量来衡量机会。**多空排序策略赚取的是买入公司与卖出公司之间的收益差，因此需要超过交易成本的是这个收益差，而非市场涨跌幅。
# 5. **说明成本是设定值而非实测值**，并展示已声明的区间；不要将其压成一个中点，假装数据支持更高精度。
# 6. **在每个实体内部计算面板自相关，再取平均**；剔除历史月份存在缺口的实体。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 标识符只在单个数据发布区块内稳定，因此无法确信某家公司能跨越完整历史被持续追踪；也无法根据这套数据审计提供方如何处理停止交易的公司。
# - 数据在最后一年的12月结束，因此留出期只有一年，是本书所有案例研究中最短的；短到某个异常年份就可能主导结论。
# - 每家公司、每个月都使用同一个假定成本区间。排序可能选中规模最小、交易最不活跃的公司；这些股票的真实往返成本远高于声明区间，而该数据发布版没有衡量具体股票的交易难易程度。
# - 2001年小数报价制度实施前的价差远大于之后；`setup.yaml::costs.era_note`记录了这一点，但没有将其应用到成本模型中。
#
# **下一步**：在该开发期数据上，按声明的月度期限构建标签。
