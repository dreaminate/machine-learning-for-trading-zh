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
# <a id="us-equities-panel-feasibility-analysis"></a>
#
# # 美国股票面板：可行性分析
#
# 构建交易策略之前，值得先问一问数据是否足以支撑策略。本笔记本只回答这个问题：不拟合模型，也不做预测。
#
# 本笔记本检查的策略见 `config/setup.yaml`。该策略交易美国整体股票市场，每天对获准持有的股票排序，买入排名最高的十分之一，卖出排名最低的十分之一。该文件规定持仓多久调整一次、假设交易成本是多少，以及如何把历史数据划分为策略设计期和测试期。本笔记本会逐项用数据检验这些假设，并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 只用某个日期之前已有的信息，判断策略当日获准持有哪些股票，并统计每个交易日有多少只股票符合条件
# - 区分复权价与市场实际成交报价，并各取所用：用复权序列计算收益，用实际成交的价格和成交量构建筛选条件
# - 比较两种交易收费方式——按成交金额的一定比例收费，以及按每股收取固定美分——判断哪种方式适用于价格跨度如此大的股票
# - 从一张图中读出价格变动幅度超过交易成本的比例
# - 衡量某只股票一天的收益有多少延续到下一天；在每只股票内部计算相关性，而不是把数千只股票拼成一条序列后计算
# - 检查历史数据是否足以支持走步式划分，并确认测试期未被读取
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
#
# 第 6 章第 6.2—6.6 节。本笔记本读取美国股票日频面板和 `config/setup.yaml`，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 先修要求
#
# 除下文首次出现时解释的概念外，无其他要求。若读者尚未构建时点可得的股票池，也未为走步式评估划分样本，这两项都会在首次使用处说明。

# %%
"""美国股票面板案例研究——可行性分析。"""

import warnings
from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from data import load_us_equities
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"
END_DATE = "2018-03-31"  # 档案中的最后一个交易日
MIN_PRICE = 5.0
MIN_ADV_USD = 1_000_000
ADV_WINDOW = 21

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的全部假设都写在 `config/setup.yaml` 中，本笔记本直接读取这些值而不重复声明，因此二者不会发生不一致。这里有四组重要设置，每一组都决定了下文要检验的一项内容。
#
# **历史数据如何划分。** 档案覆盖 1990 年至 2018 年第一季度末。最后两年零三个月是*留出期*：设计策略时不查看这段历史，这样最终在这段数据上评估时，结果才不会只是对同一数据上已调过的选择进行复演。本笔记本的所有计算都使用更早的一段，即开发期；`holdout_start` 就是两段的分界。
#
# **策略交易哪些股票。** 档案中的股票不会全部参与交易；决定股票范围的规则不在 `setup.yaml` 中，而是由上方参数单元声明的三个阈值决定：最低价格、最低日成交额，以及成交额的平均交易日数。B.2 节会解释并应用这三项阈值。`setup.yaml` 确定的是需要填满多少个持仓：排序最多在多头和空头两侧各持有 50 个仓位，因此策略交易的每个日期至少要有 100 只股票通过筛选。
#
# **交易成本如何设定。** 往返交易成本按成交金额的一定比例收取。`setup.yaml` 将单边成本写成一个区间，而不是单一数值；实际使用的是区间中点乘以往返两边的成本。另有一种收费方式作为对照，即每股固定收取若干美分；B.3 节会比较这两种方式。
#
# **预测目标。** 预测下一个交易日的收益，并提供预测未来 5 日和 21 日收益的变体。1 日预测周期是主要周期，它同时决定持仓调整频率，以及训练数据和验证数据之间必须留出的间隔宽度。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
VARIANT_BUFFERS = SETUP["labels"]["variant_buffers"]
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(name.rsplit("_", 1)[-1].removesuffix("d")) for name in LABELS)
PRIMARY_HORIZON = int(PRIMARY_LABEL.rsplit("_", 1)[-1].removesuffix("d"))
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
PER_LEG_RANGE = SETUP["costs"]["per_leg_cost_bps_range"]
COST_BPS = 2 * sum(PER_LEG_RANGE) / len(PER_LEG_RANGE)
HALF_SPREADS = [c for c in SETUP["backtest"]["sweep"]["cost_grid_half_spread_usd"] if c > 0]
HALF_SPREAD_USD = HALF_SPREADS[len(HALF_SPREADS) // 2]
PER_SHARE = SETUP["costs"]["per_share"]
CALENDAR = SETUP["evaluation"]["calendar"]

print(f"Archive: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {SETUP['universe']['n_assets']:,} stocks in the archive, screened down each day")
print(
    f"  A stock qualifies on a date when it printed above ${MIN_PRICE:.0f} and traded more than "
    f"${MIN_ADV_USD / 1e6:.0f}M a day on average over the previous {ADV_WINDOW} sessions"
)
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so at least "
    f"{BREADTH_FLOOR} must qualify on a date for the book to be filled"
)
print(
    f"Assumed cost: {PER_LEG_RANGE[0]} to {PER_LEG_RANGE[1]} basis points of the money traded per "
    f"leg, so {COST_BPS:.0f} bps for a round trip at the midpoint of that band"
)
print(
    f"  Compared against a per-share charge of ${HALF_SPREAD_USD} of spread plus ${PER_SHARE} of "
    f"commission per share, per leg"
)
print(
    f"Forecast horizons: {', '.join(f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS)} "
    f"ahead; the {PRIMARY_HORIZON}-day horizon is the primary one and sets how often positions "
    f"change. Trading calendar: {CALENDAR}"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-the-archive-holds"></a>
#
# ### 档案包含什么
#
# 每只股票在每个交易日占一行，覆盖所有交易延续到 2018 年第一季度的美国普通股，也包括期间因被收购、私有化或经营失败而停止交易的股票。保留这些股票，才能让按历史日期构建的股票池等同于当时真实存在的股票池。如果档案只包含存续至今的股票，策略就会在一份当时无人能够列出的名单上接受测试。
#
# 每行包含两种价格。**实际报价**是交易所当天报出的价格。**复权价**则是将同一价格序列向历史方向调整后的结果，使拆股或分红不会表现为价格变动：二比一拆股会让价格隔夜减半，但不会让任何人变穷；未复权收益却会把它记录为下跌一半。因此，复权序列的变化可以作为收益，实际报价序列的变化则不可以。
#
# 下文会将这两种价格用于不同用途；互换使用会造成悄无声息的错误。收益取自复权序列。B.2 节的筛选则使用实际报价，因为某只股票在 1997 年某日是否值 5 美元以上，是关于当日的事实，而该日的复权价是根据此后发生的一切计算出来的数值。
#
# <a id="why-sorting-stocks-against-each-other-is-a-strategy"></a>
#
# ### 为什么相对排序本身就是一种策略
#
# 该策略不判断整个市场的涨跌方向。它每天根据某种近期表现指标对获准持有的股票排序，将排序后的名单等分为十组，即**十分位组**，买入最靠前的一组并卖出最靠后的一组。卖出组合并不持有的股票，意味着要借入股票后再卖出，并向出借方支付费用；多头一侧没有这项成本，`setup.yaml::costs` 对其作了假设。
#
# 该策略押注的是这种排序能够延续：今天排名靠前的股票，明天高于平均水平的可能性是否超过一半。第 7 章及之后的内容会检验这一点。本笔记本要问的是，数据是否足以支持这种尝试。
#
# 这种策略需要足够宽的股票范围。将 50 只股票分成十分位组，每组只剩 5 只，结果就会变成关于这 5 家公司的故事，而不是关于排序本身的结论。因此，同时有很多股票符合条件，比其中任何一只是否值得持有更重要。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易日上的可交易股票范围够宽吗？** 持仓每天都会调整，因此排序两端的仓位都必须能在每个交易日填满。
# 2. **典型价格变动带来的价值是否超过捕捉它的成本？** 每次往返交易都要支付两边的成本，而两种收费方式对低价股的成本差异很大。
# 3. **历史数据是否足以支持诚实评估？** 数据必须足以多次划分训练期和验证期，同时完全不触碰留出期。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看股票池
#
# 加载器会返回整个档案中每只股票每个交易日的一行记录；下文所有计算仅使用开发期。首先检查一项属性：面板中的股票数不超过 `setup.yaml` 声明的数量。

# %%
panel = load_us_equities(start_date=START_DATE, end_date=END_DATE)
research = panel.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()).sort(
    ["symbol", "timestamp"]
)

n_declared = SETUP["universe"]["n_assets"]
assert panel["symbol"].n_unique() <= n_declared, "the panel holds more stocks than setup.yaml"
print(
    f"{panel['symbol'].n_unique():,} stocks against {n_declared:,} declared | development period "
    f"{research['symbol'].n_unique():,} stocks, {len(research):,} daily bars, "
    f"{research['timestamp'].n_unique():,} dates, to {research['timestamp'].max()}"
)

# %% [markdown]
# 三千个股票代码只是一个名单，不能说明股票池的特征。对下文最重要的是这些股票之间的价格差距，因为 B.2 节的筛选和 B.3 节的成本比较都取决于这一点。该表按每只股票在开发期内的实际报价中位数对股票池分组，并显示各价位股票在典型交易日的成交金额。
#
# *成交额*是成交股数乘以价格，因此衡量的是资金而非股数，也是筛选条件中流动性部分使用的指标。查看表格可以了解差距大小：最低价组的成交额仅为最高价组的一小部分，所以按每股美分报价的费用对两组的影响截然不同。B.3 节会将这一观察结果绘制成图表。

# %%
price_band = (
    pl.when(pl.col("median_close_usd") < MIN_PRICE)
    .then(pl.lit(f"1. under ${MIN_PRICE:.0f}"))
    .when(pl.col("median_close_usd") < 20)
    .then(pl.lit(f"2. ${MIN_PRICE:.0f} to $20"))
    .when(pl.col("median_close_usd") < 100)
    .then(pl.lit("3. $20 to $100"))
    .otherwise(pl.lit("4. $100 and above"))
)
by_stock = research.group_by("symbol").agg(
    pl.col("close").median().alias("median_close_usd"),
    (pl.col("close") * pl.col("volume")).median().alias("turnover_usd"),
    pl.len().alias("bars"),
)
bands = (
    by_stock.with_columns(price_band.alias("price_band"))
    .group_by("price_band")
    .agg(
        pl.len().alias("stocks"),
        pl.col("median_close_usd").median().round(2).alias("median_close_usd"),
        (pl.col("turnover_usd").median() / 1e6).round(2).alias("median_turnover_musd"),
        pl.col("bars").sum().alias("daily_bars"),
    )
    .with_columns((100 * pl.col("daily_bars") / pl.col("daily_bars").sum()).round(1).alias("pct"))
    .sort("price_band")
)
with pl.Config(tbl_rows=bands.height, tbl_cols=bands.width):
    display(bands)

# %% [markdown]
# <a id="b2-how-many-stocks-the-strategy-is-allowed-to-hold-when-it-trades"></a>
#
# ### B.2 策略交易时获准持有多少只股票
#
# 档案中的股票并非在其出现的每个日期都可以买入。两项阈值决定股票是否符合条件，而且都只读取其适用日期之前已经存在的信息。按这种方式构建的规则称为**时点规则**；这正是回测与事后演练的区别。
#
# 第一项阈值是最低价格。价格只有几美元或更低的股票，其最小价格变动占自身价格的比例很大；策略持有的是 100 个仓位，而非押注单只股票，因此纳入这类股票只会引入噪声。基于 A 节所述原因，这一最低价使用实际报价判断。
#
# 第二项是最低成交额。组合计划建立的仓位必须相对于当天的成交额足够小，否则买入行为本身就会推高价格，使买方承受不利影响。成交额按近期交易日窗口求平均，而不取单日数值，因为某个异常交易日不足以证明股票能够承接一个仓位。只有窗口内各行对应连续交易日时，这个平均值才是真正的窗口平均值。因此，股票在停牌后恢复交易时，不能凭停牌前的成交额通过筛选：交易日已编号，只有其覆盖的窗口没有中断时才符合条件。这也意味着，档案至少积累这么多个交易日后，筛选才有结果。
#
# 重要的是策略每次交易时的股票数量，而不是整个样本期的总数。对所有日期求平均会掩盖一个问题：决定结果的那些日期上，组合能否填满仓位。

# %% [markdown]
# 先说明一点：档案中包含交易所未开市日期上的零散报价，而非交易日就不是策略可以采取行动的日期。`get_sessions` 会将每个时间戳映射到结算该时间戳的交易日；映射结果与原日期相同，说明交易所当天开市。按时间顺序为这些日期编号即可得到交易日计数器，从而让“向前数 21 个交易日”确实按交易日而非行数计数。

# %%
dates = research.select("timestamp").unique().sort("timestamp")
mapped = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
calendar = dates.filter(mapped == pl.col("timestamp")).with_row_index("session")

# 这个筛选回答了一个方向的问题：档案中哪些日期交易所没有开市。另一个方向的问题是，
# 交易所开市了但档案没有报价记录的交易日；这种情况没有行可供检查，因此会悄然通过。
# 该档案上游版本恰好缺少一个交易日：`2017-11-08`。这是 1962 至 2018 年间 14,156 个
# NYSE 交易日中唯一缺失的一天。代码将其明确列出，因此再缺少一天就会报错，而不会被一并忽略。
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]
_declared = assert_sessions_complete(
    calendar["timestamp"].to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="01_feasibility_analysis session index",
)
print(
    f"{calendar.height:,} {CALENDAR} sessions, every one the exchange held between "
    f"{calendar['timestamp'].min()} and {calendar['timestamp'].max()} except {_declared}"
)

# %% [markdown]
# 筛选本身。`covered` 标记其过去窗口连续无缺的行；`eligible` 标记在此基础上还通过两项阈值的行；`breadth` 统计筛选可以作出判断的每个日期上符合条件的股票数。

# %%
dollar_volume = (pl.col("close") * pl.col("volume")).rolling_mean(ADV_WINDOW)
covered = pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1
qualifies = pl.col("covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv") > MIN_ADV_USD)
screened = (
    research.join(calendar, on="timestamp")
    .sort(["symbol", "timestamp"])
    .with_columns(
        dollar_volume.over("symbol").alias("adv"), covered.over("symbol").alias("covered")
    )
    .with_columns(qualifies.alias("eligible"))
)
breadth = (
    screened.filter("covered")
    .group_by("timestamp")
    .agg(pl.col("eligible").sum().alias("n_eligible"))
    .sort("timestamp")
)
tradable = screened.filter("eligible")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(
    breadth["timestamp"],
    breadth["n_eligible"],
    color=COLORS["blue"],
    linewidth=0.8,
    label="stocks passing the screen",
)
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="positions to fill across both sides",
)
ax.set_ylabel("Stocks passing the screen")
ax.set_ylim(0, None)
ax.legend(frameon=False, fontsize=8, loc="upper left")
add_message_title(
    ax,
    "Far more stocks qualify than the strategy has positions to fill",
    subtitle="Stocks clearing the price and turnover thresholds, counted on each date",
)
show_with_alt(
    fig,
    "A single line traces how many stocks pass the screen on each date across the sample. "
    "It rises steadily over the period, dips sharply in the 2008 crisis, recovers to its "
    "highest level, and falls back over the last two years. A dashed horizontal line near "
    "the bottom of the panel marks the number of positions the strategy fills, and the "
    "line stays far above it throughout.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返交易成本与价格变动的价值
#
# `setup.yaml::costs.model` 按成交金额的一定比例计算往返交易成本，同时保留按每股收费的方式作为对照：半个买卖价差加佣金，二者均按每股若干美分报价。这是两种性质不同的假设，而不是同一种假设的不同费率。按成交金额比例收费，在价格为 5 美元和 500 美元的股票上成本相同；按每股固定美分收费时，前者承担的成本是后者的 100 倍。B.1 节已经表明，该股票池的价格跨度正是如此。
#
# 该图将每股收费换算为与比例收费相同的单位——**基点**，即百分之一百分点——方法是用每股成本除以各股票自身的价格中位数，并将结果与已声明的比例往返成本比较。曲线跨越多个数量级，因此纵轴采用对数刻度；这本身就是一项发现：一个以美分报价的统一数值无法描述这个股票池。

# %%
per_share_leg = HALF_SPREAD_USD + PER_SHARE
cost = (
    tradable.group_by("symbol")
    .agg(pl.col("close").median().alias("price"))
    .drop_nulls("price")
    .with_columns((2 * per_share_leg / pl.col("price") * 1e4).alias("per_share_bps"))
    .sort("per_share_bps")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(range(len(cost)), cost["per_share_bps"], color=COLORS["blue"], lw=1.6, label="per share")
ax.axhline(
    COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared proportional round trip"
)
ax.set_yscale("log")
ax.set_xlabel("Stocks, ordered from the highest median printed price to the lowest")
ax.set_ylabel("Round-trip cost (bps, log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
add_message_title(
    ax,
    "The per-share charge costs low-priced stocks orders of magnitude more",
    subtitle="The configured per-share spread and commission over each stock's median price",
)
show_with_alt(
    fig,
    "Round-trip cost in basis points on a logarithmic axis, against stocks ordered from "
    "the highest median printed price to the lowest. The curve climbs almost vertically "
    "out of the bottom left, flattens across most of the middle of the range, then turns "
    "up again and rises steeply at the right-hand end. A dashed horizontal line marks the "
    "declared proportional round trip; the curve crosses it about two thirds of the way "
    "along and finishes an order of magnitude above it.",
)

# %% [markdown]
# 因此，正式使用的成本模型采用按成交金额比例收费。一个统一比例对每只股票都会有一定误差，但误差有界；统一的每股成本则会让低价股的成本偏差达到多个数量级，而宽泛的筛选条件纳入的股票中，低价股最多。
#
# 有了统一的成本线，就可以把各候选周期的价格变动放到同一坐标轴上比较。下图是**超越曲线**，应从横轴右侧读起：对于横轴上的每个变动幅度，曲线表示至少达到该幅度的变动所占比例。曲线与成本线相交处的纵坐标，就是超过交易成本的价格变动比例。
#
# 该图只统计筛选条件允许交易的股票-日期观测，而非面板中的所有行。策略在某天不允许持有的股票，其价格变动就不是当日的交易机会；把它计入会夸大价格变动覆盖自身成本的频率。
#
# 这张图展示的是忽略方向后的价格变动幅度分布，不是策略能够获得的收益：这里没有带符号的收益，没有等待一天再入场，也没有判断仓位会处于价格变动的哪一侧。策略能否选对方向，要由第 7 章及之后的内容回答。这里仅检验价格变动是否足够大，值得进一步尝试。

# %% [markdown]
# 计算未来收益时必须按交易日而非行数计数。某只股票的行对应它实际交易的日期，因此停牌一周后恢复交易的两行之间相隔五个交易日；向前读取五行，得到的价格变动覆盖的日历时间会长于标签所描述的周期。上方构建的交易日计数器用于判断哪些行对之间确实相隔指定的预测周期。

# %%
ahead = {h: pl.col("session").shift(-h) - pl.col("session") == h for h in HORIZONS}
returns = screened.with_columns(
    pl.when(ahead[h].over("symbol"))
    .then((pl.col("adj_close").shift(-h) / pl.col("adj_close") - 1).over("symbol"))
    .alias(f"h{h}")
    for h in HORIZONS
)
moves = returns.filter("eligible")

styles = ((COLORS["blue"], "-"), (COLORS["amber"], "-"), (COLORS["neutral"], "-."))
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, (color, ls) in zip(HORIZONS, styles, strict=True):
    magnitude, fraction = exceedance_curve(moves[f"h{h}"].abs().drop_nulls().to_numpy() * 1e4)
    ax.plot(magnitude, fraction, color=color, ls=ls, lw=1.6, label=f"{h}-day move")
ax.axvline(COST_BPS, color=COLORS["slate"], ls=":", lw=1.8, label="round-trip cost")
ax.set_xscale("log")
ax.set_xlim(1, 2e4)
ax.set_xlabel("Absolute move (bps, log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Most moves at every horizon are larger than the cost of trading them",
    subtitle="Absolute returns from the adjusted price, against the configured round trip",
)
show_with_alt(
    fig,
    "Three curves show the fraction of absolute moves at least as large as the value on a "
    "logarithmic basis-point axis, one for each of the one-day, five-day and twenty-one-day "
    "horizons. Each falls from one to zero, and the longer the horizon the further right "
    "the curve sits. A dotted vertical line marks the round-trip cost, and all three curves "
    "are still close to the top of the panel where it stands.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-days-return-carries-into-the-next"></a>
#
# ### B.4 一天的收益有多少延续到下一天
#
# 只有当股票近期表现能提供下一交易日的信息时，每天调整持仓所带来的交易才有意义。最简单的检验方式是看一只股票自身的收益能否预测其下一期收益。
#
# 衡量指标是**自相关**：某只股票某日收益与若干日后自身收益之间的相关性。将自相关对相隔天数作图，可以看到序列的过去能解释多少自身变化，以及这种关系衰减得有多快。
#
# 自相关先在每只股票内部计算，再对股票求平均。把数千只股票拼成一条长序列后计算相关性也会得到一个数值，但这个数值是错的：每当一只股票的历史结束、另一只股票的历史开始时，它就把两家无关公司的数据相关起来。一只股票至少有一年的交易日历史后才参与曲线计算，因为用少量观测值估计的相关性大多是噪声。阴影区域显示结果在股票之间的差异；零值附近的带状区域表示如果股票收益完全不包含自身历史信息，相关性可能处于多大范围。

# %%
acf = panel_acf(
    returns,
    entity_col="symbol",
    value_col=f"h{PRIMARY_HORIZON}",
    max_lags=max(HORIZONS),
    min_obs=252,
).filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=0,
    label="range expected from no information",
)
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across stocks",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=2, label="average")
ax.set_xlabel("Days between the two returns")
ax.set_ylabel("Autocorrelation of the daily return")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
add_message_title(
    ax,
    "Only the one-day lag clears the band, and it points down",
    subtitle="Averaged within each stock, over the range expected from no information",
)
show_with_alt(
    fig,
    "Bars give the average autocorrelation of the daily return at each lag from one to "
    "twenty-one days. A shaded horizontal band spans the range expected from no "
    "information, and a second, wider shaded region traces the tenth to ninetieth "
    "percentile across stocks. Only the bar at lag one reaches below the no-information "
    "band, and it points downwards; every other bar is short and sits inside it.",
)

# %%
beyond_one = acf.filter(pl.col("lag") > 1)["acf"].abs().max()
print(
    f"Lag one average {acf['acf'][0]:+.4f} against a band of {acf['band'][0]:.4f}, over a "
    f"per-stock 10th-90th spread of {acf['acf_p90'][0] - acf['acf_p10'][0]:.4f}\n"
    f"Largest absolute average beyond lag one {beyond_one:.4f}, measured on "
    f"{acf['n_entities'][0]:,} stocks"
)

# %% [markdown]
# 滞后一天是唯一一个平均值越出该带状范围的周期，方向向下：某日的价格变动在次日部分回吐的倾向较弱。与股票之间的差异相比，这一效应很小，不能单独据此构建组合。所有更长的滞后期都处于带状范围内。因此，无论排序最终依据什么，都必须来自横截面——即某只股票在同一天相对于其他股票的表现——而不是该股票自身的上一期收益。
#
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 两个数值概括了 B.3 节图表所展示的内容。第一个数值是一个调仓周期内绝对价格变动的中位数除以已声明的往返成本，用来表示典型变动是典型成本的多少倍。第二个数值是超过该往返成本的价格变动所占比例，也就是超越曲线与成本线相交处的纵坐标。
#
# 这两个数值都不表示策略能够获利。它们对上涨和下跌一视同仁地计数，而且无论价格朝哪个方向变动，往返交易的两边成本都必须支付。它们排除的是一种策略设计会立即失败的情形：典型价格变动小于捕捉该变动所需的成本。

# %%
move_bps = moves[f"h{PRIMARY_HORIZON}"].abs().drop_nulls() * 1e4
per_share = cost["per_share_bps"]
print(
    f"Declared proportional round trip {COST_BPS:.0f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-day move {move_bps.median():.0f} bps, "
    f"{move_bps.median() / COST_BPS:.1f}x that round trip, share larger than it "
    f"{(move_bps > COST_BPS).mean():.3f}\n"
    f"Per-share round trip over the same universe {per_share.min():.2f} to {per_share.max():.0f} "
    f"bps, median {per_share.median():.1f} bps"
)

# %% [markdown] tags=["results"]
# 单日绝对价格变动的中位数为 116 个基点，已声明的往返成本为 25 个基点，二者之比为 4.6；单日价格变动中有 0.867 大于该成本。若改为按每股收费，同一往返交易成本在符合条件的股票中，最高价股票为 0.01 个基点，最低价股票为 112 个基点，中位数为 23.8 个基点。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述各节提供了证据。本节将这些证据与 `setup.yaml` 中记录的选择联系起来，并说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 调仓频率
#
# `setup.yaml::decision.cadence` 规定在收盘时对股票排序，并在下一交易日开盘时交易。B.3 节支持这样的交易频率：单日价格变动是往返成本的数倍，因此成本不会迫使策略降低交易频率。B.4 节则解释了为什么还要对 5 日和 21 日收益进行标记。股票自身上一期收益几乎无法解释下一期收益，因此没有一种快速衰减的倾向需要靠每日调仓捕捉；较长的持有期可能比每日调仓更适合排序最终采用的信号。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么情况会让该设计退回重审
#
# `setup.yaml::kill_conditions` 声明了四个阈值；每个阈值都在其证据所在的位置衡量，而不是在本节衡量。其中两个用于判断排序是否有效：它与后续收益是否存在横截面关系；计入空头一侧的借券费后，策略的单位风险收益是否仍高于设定下限。另外两个用于判断策略在可交易范围内是否有效：单位风险收益相对于交易成本是否足够高；结果是否集中在股票池中流动性最低的五分之一。如果集中于这部分股票，就意味着策略获得的回报来自它实际上无法按目标规模建立的仓位。
#
# 本笔记本能够给出的其中一项结果是成本检验：如果典型价格变动小于捕捉它所需的往返成本，设计就无法通过成本检验。B.5 节给出了这项衡量；第 18 章会改用回测实际执行的交易重复检验，而不是只看原始价格变动。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何使用排序结果
#
# `setup.yaml::mapping.class` 将符合条件的股票分成十分位组，同时持有排名最高组和排名最低组，分别做多和做空。持有排序两端才能使用完整排序结果：排序底部包含的信息与顶部一样多，而只做多会丢弃排序结果所包含的一半信息。
#
# 同一组内每只股票分配相同金额。若采用风险优化权重，就会把对股票共同变动关系的估计纳入结果，因而无法再将排序本身的贡献与该估计区分开。第 17 章会在排序保持不变的条件下比较这些替代方案。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 走步式评估结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估可用的样本量
#
# 这个规模的面板看起来样本量很大，但每天调整持仓的策略不能把每一行都当作一次独立机会。它真正消耗的是决策日期。同一日期更宽的横截面可以提高对该日信息的估计精度，却不能增加一个决策日期。

# %%
eligible_per_date = breadth["n_eligible"]
print(
    f"Sessions {len(calendar):,} of {len(dates):,} dates in the archive, of which the screen can "
    f"decide on {len(breadth):,}\n"
    f"Eligible stocks per date: {eligible_per_date.mean():.0f} on average, "
    f"{eligible_per_date.min():,} at the fewest, {eligible_per_date.max():,} at the widest, "
    f"below the {BREADTH_FLOOR} positions to fill on {(eligible_per_date < BREADTH_FLOOR).sum()} "
    f"of them"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 折
#
# 模型先在一段历史数据上拟合，再在紧随其后的数据段上评估；随后两段向前移动并重复这一过程。每个“拟合后评估”的组合称为一个**折**；这种评估方式称为**走步式评估**，因为数据划分始终沿时间前进。
#
# 一个细节决定评估是否诚实。预测的收益落在未来一个交易日，因此训练区间最后一天的行所对应的标签使用了区间结束之后的价格。如果紧接训练期的下一天就开始验证，模型评分会部分依赖它已经看过的数据。解决方法是在两者之间留出至少与预测周期等长的间隔，这个间隔称为**剔除期**。其宽度取自 `labels.buffer`（在 `setup.yaml` 中）。两个较长周期变体会在 `labels.variant_buffers` 中各自声明更宽的间隔；每个生成折的阶段都会根据即将训练的标签确定间隔，因此下方时间线展示的是主要标签的设计，而不是三个标签共用的一套设计。
#
# 划分器接收整个档案，包括留出期，并根据 `evaluation.holdout_start` 自行应用留出期边界；后续每个阶段也都这样处理。传给它的只有日期，没有价格，因此留出期中的任何价格都不会进入上方计算的数值。
#
# 每个折都保留划分器分配的编号，后续各阶段也会打印该编号，并以同一编号作为表格键。因此，在整个案例研究中，该编号就是折的名称；如果在此处按行的位置重新标记，图中的“Fold 0”就会与案例研究其他部分报告的折不同。
#
# 图中沿纵轴从上到下按时间由早到晚排列各行，因此无论编号如何变化，视线向下移动时表示时间向前推进；每行都标有自身编号。样本哪一端对应较小的编号由划分器的规则决定，并非本笔记本的选择。因此，下方代码会根据边界读取这一对应关系，而不在此写死方向；如果规则改变，直接写明方向的句子会悄然变得错误，而案例研究其余部分用编号进行关联。
#
# 两条断言检查图表在当前比例下无法显示的内容：折数是否等于 `setup.yaml` 声明的数量，以及验证窗口是否都没有进入留出期。随后，图表直接绘制划分器返回的边界，而不重新计算边界，因此图示与折划分不会彼此不一致。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert str(last_val.date()) < HOLDOUT_START, "a fold reaches into the holdout"
# 根据边界读取编号方向，而不对其作断言：比较训练窗口最早开始的折与验证窗口最晚结束的折。
_by_date = sorted(splits, key=lambda split: split["train_start"])
_earliest_fold, _latest_fold = _by_date[0]["fold"], _by_date[-1]["fold"]
_direction = (
    "ascend with time" if _earliest_fold < _latest_fold else "descend as the folds move forward"
)
print(
    f"{len(splits)} folds | training {SETUP['evaluation']['train_size']} and validation "
    f"{SETUP['evaluation']['val_size']} each, purged by labels.buffer {LABEL_BUFFER}; the variants "
    f"declare {', '.join(f'{k} at {v}' for k, v in VARIANT_BUFFERS.items())}\n"
    f"Fold ids {_direction}: the earliest window is fold {_earliest_fold} and the last one before "
    f"the holdout is fold {_latest_fold}\n"
    f"Last validation ends {last_val.date()}, the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Date")
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle=f"Boundaries as generate_cv_splits returned them; the {LABEL_BUFFER} purge is one "
    "session and too narrow to see",
)
show_with_alt(
    fig,
    "One horizontal row per walk-forward fold, drawn earliest-first down the axis so the top row "
    f"is the earliest window and the bottom row the last one before the holdout: fold "
    f"{_earliest_fold} at the top and fold {_latest_fold} at the bottom. Each row is a long dark "
    "training bar followed immediately by a short lighter validation bar. Reading downward, both "
    "bars shift later in time, so the folds roll forward across the sample. A shaded holdout "
    "block stands at the right-hand edge, and no fold's validation bar reaches it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本笔记本向后续传递的内容
#
# 无。B.2 节的筛选是作用于面板的规则，而不是一张表；因此，每个后续笔记本都会对自己处理的行应用该规则，而不会从这里读取名单。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置的说明
#
# 每项设置占一行，列出其依据，以及读者在使用自己的数据时应改用其他设置的条件。
#
# | 设置 | 证据 | 在以下情况下应另作选择 |
# |---|---|---|
# | `universe.n_assets` | B.1 档案与声明数量的对比；B.2 每个日期通过筛选的股票数 | 符合条件的股票少于排序两端填满仓位所需的数量 |
# | `costs.model` | B.3 将每股收费换算为相同单位，并在整个股票池中作图比较 | 有了按股票和时期区分的报价可替代该假设，或股票价格不再跨越多个数量级 |
# | `decision.cadence`、`labels.primary` | B.3 价格变动幅度与成本的对比；B.4 一日收益的延续程度；B.5 二者之比 | 价格变动不再覆盖往返成本，或较长预测周期带来的收益超过其节省的交易成本 |
# | `evaluation.n_splits` | D.1 可用决策日期；D.2 折边界 | 留出期之前已无法容纳这些折 |

# %%
print(
    f"universe.n_assets {SETUP['universe']['n_assets']:,}, eligible per decision date "
    f"{eligible_per_date.min():,} to {eligible_per_date.max():,} against {BREADTH_FLOOR} positions "
    f"to fill\n"
    f"costs.model {SETUP['costs']['model']}, round trip {COST_BPS:.0f} bps | decision.cadence "
    f"{SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 通过筛选的股票数最少为 290 只，最多为 2,693 只；排序两端合计需要填满 100 个仓位，而筛选能够作出判断的日期中没有一天低于这一数量。根据声明的设计生成了 16 个折，最后一个验证窗口于 2015-12-30 结束，留出期未被触碰。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **根据适用日期之前已有的信息，判断策略当时获准持有哪些股票。** 若一次性对整个样本应用筛选，就会纳入后来证明能够保持流动性的股票；在这个股票池上回测，衡量的便是一种当时无人能够作出的选择。
# 2. **用复权序列计算收益，用实际报价构建筛选。** 未复权收益会把二比一拆股记录为价格下跌一半；历史日期的复权价则是根据此后发生的一切计算出来的数值。
# 3. **按交易日而非行数计数。** 某只股票的行对应它实际交易的日期，因此只有在股票每个交易日都交易的情况下，向前数固定行数才等同于向前数固定交易日；停牌、中止交易或上市较晚都会打破这种对应关系。
# 4. **采用按每股收费的假设前，先根据价格分布检查它。** 固定美分数额占每只股票价格的比例都不同；对于价格跨度达到两个数量级的股票池，低价端的成本偏差也会高出同样的倍数。
# 5. **在每个实体内部计算面板自相关，再求平均。** 把多个实体拼成一条序列，测量到的是它们连接处的关系。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 档案截至 2018 年第一季度，因此留出期是当前可用的最近一段历史，之后没有数据可供对照。
# - 对所有股票和日期都使用同一个比例成本假设。2001 年实施十进制报价之前的价差远宽于之后的价差；`setup.yaml::costs.era_dependent` 记录了这一变化，但本笔记本未应用该设置。
# - 空头一侧的借券费按固定年费率假设；实际费率既不会在股票间保持不变，也不会随时间稳定——最受青睐的卖空标的恰恰会对应更高的借券费。
# - 价格和成交额阈值是固定美元金额，没有按通胀调整，因此样本初期的筛选条件比末期更严格。
#
# **后续**：基于该开发期构建已声明预测周期的标签。
