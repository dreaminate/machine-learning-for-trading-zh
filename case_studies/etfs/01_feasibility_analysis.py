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
# <a id="etfs-feasibility-analysis"></a>
#
# # ETF：可行性分析
#
# 构建交易策略之前，值得先问一问数据是否能够支持该策略。本 Notebook 只回答这个问题，不做其他工作：不拟合模型，也不生成预测。
#
# 待检查策略定义在 `config/setup.yaml` 中。它交易交易所交易基金，每月对基金排序并持有排名最高的基金。该文件说明了策略交易哪些基金、哪些基金的流动性足以持有、多久调整一次持仓、交易成本假设，以及如何将历史数据划分为模型拟合期和测试期。本 Notebook 会根据数据逐项检查这些假设并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 仅使用某日期之前已存在的信息，判断策略当日可以持有哪些基金，并统计每个调仓日可选的基金数量。
# - 将以每股美分报价的佣金换算为可在不同价格基金之间比较的成本。
# - 从一张图中读出价格变动超过交易成本的比例。
# - 衡量某只基金一个月的收益有多少会延续到下个月；在每只基金内部计算相关性，而不是将一百只基金拼成一个序列后计算。
# - 检查历史数据的滚动前推切分是否适用于当前样本，并确保测试期未被读取。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 6 章第 6.2–6.6 节。本 Notebook 读取基金日价格和 `config/setup.yaml`，并写入供后续两个 Notebook 筛选使用的资格表。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文定义的内容外，没有其他前置条件。未交易过基金或未为滚动前推评估划分样本的读者，可在这些概念首次出现处查看解释。

# %%
"""ETF 案例研究——可行性分析。"""

import re

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs, load_etfs_unadjusted
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
START_DATE = "2006-01-01"
END_DATE = "2025-12-31"
ADV_THRESHOLD = 10e6
MIN_SESSIONS_PER_YEAR = 200

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略的所有假设都声明在 `config/setup.yaml` 中，本 Notebook 会读取这些值而不重复填写，因此两处不会出现不一致。这里有四组重要设置，下面的章节会逐项检查它们。
#
# **历史数据如何划分。** 样本从 2006 年延续到 2025 年底。最后两年是*留出集*：设计策略期间不查看这段历史，因此最终在其上评估时，结果不会只是对已在同一数据上调优的选择进行排练。本 Notebook 的所有计算都使用此前部分，即开发期。`holdout_start` 指定两者之间的边界。
#
# **策略交易什么。** `setup.yaml` 列出 100 只基金。它们并非在所有时段都可交易：只有前一年交易量足够的基金才会被纳入某一年，B.2 节会解释并应用这一规则。策略只持有排名靠前的基金，最多 20 只，因此每个调仓日必须至少有 20 只基金通过资格筛选。这个下限来自策略之后要搜索的投资组合规模网格，而非另一项独立假设。
#
# **交易成本假设。** 有两项费用，均按每股金额报价：经纪商佣金，以及买方愿付价格与卖方愿收价格之间价差的一半。B.3 节会将它们换算为可在不同基金之间比较的成本。
#
# **预测目标。** 策略预测未来 21 个交易时段（约一个月）的收益，另一个变体预测未来 5 个交易时段。21 个交易时段是主要周期，既决定再平衡频率，也决定训练数据和验证数据之间必须留出的间隔。
#
# 策略依赖的一项数值无法从 `setup.yaml` 以机器可读方式获取：基金必须达到的美元成交额下限只以文字形式写在 `universe.eligibility_note` 中。因此，它在上方的参数单元中设置；其作用见 B.2 节。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
DECLARED_ASSETS = set(SETUP["universe"]["assets"])
BREADTH_FLOOR = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
PER_SHARE = SETUP["costs"]["per_share"]
HALF_SPREADS = SETUP["costs"]["asset_spreads"]
DEFAULT_HALF_SPREAD = SETUP["costs"]["default_half_spread_usd"]
LABELS = [PRIMARY_LABEL, *SETUP["labels"]["variants"]]
HORIZONS = sorted(int(re.search(r"(\d+)d$", n).group(1)) for n in LABELS)
PRIMARY_HORIZON = int(re.search(r"(\d+)d$", PRIMARY_LABEL).group(1))

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {len(DECLARED_ASSETS)} funds declared")
print(
    f"  Up to {BREADTH_FLOOR} held at once, so at least {BREADTH_FLOOR} must be admitted on a "
    f"rebalancing date to fill the book"
)
print(
    f"  Admitted to a year after averaging ${ADV_THRESHOLD / 1e6:.0f}M of daily turnover in the "
    f"year before"
)
print(
    f"Assumed cost: ${PER_SHARE} per share in commission, plus a half-spread of "
    f"${min(HALF_SPREADS.values())} to ${DEFAULT_HALF_SPREAD} per share by liquidity tier"
)
print(
    f"Forecast horizons: {' and '.join(f'{h} sessions' for h in HORIZONS)} ahead; "
    f"{PRIMARY_HORIZON} sessions is the primary horizon and sets the rebalancing frequency"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-an-exchange-traded-fund-is"></a>
#
# ### 什么是交易所交易基金
#
# 交易所交易基金持有一个投资组合——例如某个指数的股票、一篮子债券，或存放于金库中的黄金——并发行在交易所像普通股票一样交易的自身份额。买入一份基金份额，就拥有基金所持资产的一部分；持有人可以在交易时段内按交易所报价买卖，而不必向基金经理申购或赎回。这使类似本案例的投资组合变得可行：日本股票、投资级信用债和黄金敞口都可通过同一种金融工具，在同一账户中，以相同订单类型买卖。
#
# 本策略交易的一百只基金涵盖了投资者可通过这类方式持有的大部分资产：广泛的股票指数及其行业、单个国家、政府债券和公司债券、货币、商品，以及高股息或低波动等规则化组合。
#
# <a id="why-ranking-funds-is-a-strategy-at-all"></a>
#
# ### 为什么基金排序本身就是一种策略
#
# 该策略不对任何单一市场作方向判断。它每月按某种近期表现指标对获准持有的基金排序，买入排名靠前的基金，并卖出已跌出范围的基金。它押注的是这种排序具有延续性：本月排名靠前的基金，下个月更有可能高于平均水平。此假设是否成立由第 7 章及后续章节检验；本 Notebook 要问的是，数据是否足以支持尝试这一策略。
#
# 这种策略更需要广度，而非深度。若只能从 5 只基金中选择 20 只，就无从选择；因此，许多基金同时有报价，比任何一只基金单独报价是否理想更重要。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本 Notebook 要回答的三个问题
#
# 1. **策略交易时是否存在可用标的范围？** 持仓每月变化一次，因此每个调仓日都必须有足够多可交易的基金来构建组合。
# 2. **典型价格变动是否足以覆盖捕捉它的成本？** 每次完整买卖都会支付佣金，并两次跨越买卖价差；对于 20 美元的基金和 500 美元的基金，同样费用占价格的比例不同。
# 3. **历史数据是否足以进行诚实评估？** 数据应足够丰富，能多次划分训练期和验证期，同时保持留出集未被触及。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 标的范围和成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看标的范围
#
# 加载器每只基金、每个交易时段返回一行。其 `close` 是*复权价格*：基金拆股或分配收益时，会按比例重算此前全部历史价格，以免这些变化表现为价格波动。因此，复权序列的差值代表收益，而非公司行动造成的假象，这也是使用它来衡量价格变动的原因。
#
# 它不能用于计算美元金额。重缩放会在比率中抵消，但不会在价格中抵消，因此早期复权收盘价不是任何人实际支付的价格。因此还要加载第二条序列，保存实际成交价和成交股数。**收益使用复权序列，美元金额使用实际交易序列**；下文的每个数值都会注明使用了哪条序列。
#
# 样本末端两条序列相同，向历史回溯时则会因两个不同原因逐渐分离；下方第一个交易时段会同时展示这两种原因。基金派发的每次分配都会降低其复权价格，因此大多数基金的复权收盘价低于实际交易收盘价。拆股也会重缩放价格，但方向不固定：之后进行 1 拆 4 的基金，其 2006 年复权收盘价约为实际成交价的四分之一；之后进行反向拆股的基金，其复权价则会高出实际成交价数倍。
#
# 在进行任何计算前检查三项属性：不包含声明列表以外的基金；收盘价均大于零，因为下方的比率计算都会以收盘价为分母；每条复权价格都必须有对应的实际成交价格，否则该基金会在筛选中被静默丢弃。

# %%
traded = load_etfs_unadjusted(start_date=START_DATE, end_date=END_DATE).select(
    [
        "symbol",
        "timestamp",
        pl.col("close").alias("traded_close"),
        pl.col("volume").alias("traded_volume"),
    ]
)
prices = (
    load_etfs(start_date=START_DATE, end_date=END_DATE)
    .select(["symbol", "timestamp", "close", "volume"])
    .join(traded, ["symbol", "timestamp"], how="left")
    .sort(["symbol", "timestamp"])
)
research = prices.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date())

undeclared = sorted(set(prices["symbol"].unique().to_list()) - DECLARED_ASSETS)
assert not undeclared, f"loaded but absent from setup.yaml::universe.assets: {undeclared}"
assert prices["close"].min() > 0, "a non-positive close is not a denominator"
untraded = prices.filter(pl.col("traded_close").is_null())
assert untraded.is_empty(), (
    f"{len(untraded):,} adjusted closes have no traded price, so any dollar screen would "
    f"silently skip them: {sorted(untraded['symbol'].unique().to_list())[:5]}"
)
print(
    f"{research['symbol'].n_unique()} funds, {len(research):,} daily closes, "
    f"{research['timestamp'].min()} to {research['timestamp'].max()}"
)

_first = research.filter(pl.col("timestamp") == pl.col("timestamp").min())
_gaps = _first.with_columns(traded_over_adjusted=pl.col("traded_close") / pl.col("close")).sort(
    "traded_over_adjusted", descending=True
)
print(
    f"On the first session, {_first['timestamp'][0]}, {len(_gaps)} funds were quoting. The traded "
    f"close is above the adjusted one for "
    f"{(_gaps['traded_over_adjusted'] > 1).sum()} of them, median "
    f"{_gaps['traded_over_adjusted'].median():.2f}x, and the two extremes are the funds that later "
    f"split:"
)
display(
    pl.concat([_gaps.head(2), _gaps.tail(2)]).select(
        "symbol",
        adjusted=pl.col("close").round(2),
        traded=pl.col("traded_close").round(2),
        traded_over_adjusted=pl.col("traded_over_adjusted").round(2),
    )
)

# %% [markdown]
# 一百个代码只是列表，而非分类说明。成本模型按交易活跃度对它们分组，因为这决定了买入价与卖出价之间的价差可能有多大。`setup.yaml::costs.asset_spreads` 指定两个层级，其余基金采用默认值：
#
# - 跟踪最大指数的 7 只基金采用**半美分**：S&P 500、Nasdaq 100、Dow、Russell 2000、美国全市场、美国以外发达市场和新兴市场。
# - 持有 S&P 500 各行业的 11 只基金各采用**一美分**。
# - 其余基金采用**两美分**：国家、债券、货币、商品、行业和规则化筛选基金。
#
# 这一分配来自行业知识而非数据，因为日线不包含买价和卖价。下表用于检查这一分配是否合理。*成交额*是成交股数乘以价格，因此衡量的是交易金额而非交易股数，也是 B.2 节资格规则使用的指标。若层级设置合理，成交额应随假设价差扩大而下降；实际确实如此，每个层级大约相差五倍。

# %%
half_spread = pl.col("symbol").replace_strict(
    HALF_SPREADS, default=DEFAULT_HALF_SPREAD, return_dtype=pl.Float64
)
arrivals = research.group_by("symbol").agg(pl.col("timestamp").min().alias("arrived"))
tiers = (
    research.with_columns(
        half_spread_usd=half_spread,
        turnover=pl.col("traded_close") * pl.col("traded_volume"),
    )
    .join(arrivals, "symbol")
    .group_by("half_spread_usd")
    .agg(
        pl.col("symbol").n_unique().alias("funds"),
        pl.col("close").median().round(2).alias("median_close_usd"),
        (pl.col("turnover").median() / 1e6).round().cast(pl.Int64).alias("median_turnover_musd"),
        pl.col("arrived").max().alias("last_arrival"),
    )
    .sort("half_spread_usd")
)
with pl.Config(tbl_rows=tiers.height, tbl_cols=tiers.width):
    display(tiers)

# %% [markdown]
# <a id="b2-how-many-funds-the-strategy-is-allowed-to-hold-when-it-rebalances"></a>
#
# ### B.2 再平衡时策略允许持有多少只基金
#
# 并非每只基金都能在每个日期持有。无论某基金今天交易多活跃，若它在 2009 年交易量很低，当年就无法大量买入。因此，只有基金在*上一年*的日均成交额超过声明下限，策略才会将它纳入该年。根据前一年确定成员资格，才能使规则可用于实时决策：每年首个交易日时，规则读取的信息都已发生。
#
# 该规则旨在防范另一种错误：根据整个样本期的成交额选择基金，会恰好纳入后来证明一直具有流动性的基金，策略也就会在一个使用当时不可能掌握的信息构建的标的范围上接受测试。只读取此前信息的规则称为*时点规则*；它体现了真实回测与事后排练之间的区别。
#
# 该规则有两处细节值得说明。若某只基金只在一年中的部分时间有报价，就没有完整年度的成交额数据可用于资格判定，因此必须先满足最低交易日数，平均值才有意义。其次，成交额使用实际成交价乘以成交股数，而非复权价格：基金分配收益会重缩放复权序列的早期历史价格，因此依据复权价格设置美元下限，会将规则应用到从未实际成交过的价格上，而且在累计分配收益最多的早期年份影响最大。

# %%
eligibility = (
    prices.with_columns(
        turnover=pl.col("traded_close") * pl.col("traded_volume"),
        year=pl.col("timestamp").dt.year(),
    )
    .group_by(["symbol", "year"])
    .agg(pl.col("turnover").mean().alias("avg_turnover"), pl.len().alias("n_days"))
    .filter((pl.col("n_days") >= MIN_SESSIONS_PER_YEAR) & (pl.col("avg_turnover") >= ADV_THRESHOLD))
    .select("symbol", (pl.col("year") + 1).alias("eligible_year"))
    .unique()
    .sort(["symbol", "eligible_year"])
)

# %% [markdown]
# 对整个样本只统计一次总数，会掩盖此类策略必须回答的问题：*需要从基金中作选择时，是否有足够多的基金通过资格筛选*。策略在每月最后一个交易时段再平衡，因此应在这些日期统计，并与最大投资组合需要填满的 20 个持仓作比较。

# %%
month_end = research.filter(
    pl.col("timestamp") == pl.col("timestamp").max().over(pl.col("timestamp").dt.truncate("1mo"))
)
eligible = eligibility.rename({"eligible_year": "year"}).with_columns(eligible=pl.lit(True))
breadth = (
    month_end.with_columns(year=pl.col("timestamp").dt.year())
    # left join 会保留没有任何基金通过资格筛选的日期；inner join 则会将其丢弃。
    .join(eligible, ["symbol", "year"], how="left")
    .group_by("timestamp")
    .agg(pl.col("eligible").fill_null(False).sum().alias("n_eligible"))
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n_eligible"], color=COLORS["blue"], linewidth=1.2)
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="most positions ever held at once"
)
ax.set_ylim(0, len(DECLARED_ASSETS) + 5)
ax.set_ylabel("Funds eligible on the decision date")
ax.legend(frameon=False, fontsize=8, loc="lower right")
add_message_title(
    ax,
    "From the second year on, more funds are eligible than the strategy can hold",
    subtitle="Funds clearing the prior year's dollar-volume floor, counted at each month-end",
)
show_with_alt(
    fig,
    "A step line rising from zero at the start of 2006 to about 96 funds by 2018 and flat "
    "afterwards, against a dashed horizontal line at 20 marking the largest book the strategy "
    "ever holds. The line crosses 20 during 2007 and stays well above it for the rest of the "
    "sample.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 一次完整买卖的成本，以及价格变动的价值
#
# 买入并在之后卖出同一只基金会产生两项费用，且每项费用都要支付两次。
#
# 第一项是经纪商**佣金**，按每股美分报价；第二项是**价差**：任何时刻都存在一个卖方愿意出售的价格，以及略高一些的买方愿意买入的价格；需要立即成交的交易就要跨越这段差距。按照惯例，一次完整买卖的买入和卖出两侧各收取一半价差，因此 `setup.yaml` 将其记为*半价差*。两项费用都按每股美元计价，且都与股票本身的价格无关——所以同样的两美分，对交易价格为 20 美元的基金而言，比对 500 美元的基金负担更重。
#
# 因此，在与收益比较前必须先换算成本。将成本表示为价格的比例后，同一数值对每只基金才有相同含义。下方使用的单位是**基点**，即百分之一百分点，是表示如此小数值的常用单位。
#
# 关于价差有一项限制：日线记录的是实际成交情况，而非报价，因此其中没有买价和卖价，无法直接据此测量半价差。价差按 B.1 所述的层级指定；`17_costs` 会在更严苛的假设下重新运行策略，以检查结果对该假设有多敏感。

# %%
cost = (
    research.group_by("symbol")
    .agg(pl.col("traded_close").median().alias("price"))
    .with_columns((2 * (half_spread + PER_SHARE) / pl.col("price") * 1e4).alias("cost_bps"))
    .sort("cost_bps")
)
COST_BPS = float(cost["cost_bps"].median())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(cost["symbol"], cost["cost_bps"], color=COLORS["blue"], width=0.7)
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
ax.set_ylabel("Round-trip cost (bps)")
ax.set_xlabel("Funds, sorted by round-trip cost")
ax.set_xticks([])  # 一百个代码无法清晰阅读；这里关注的是曲线分布。
ax.legend(frameon=False, fontsize=8)
add_message_title(
    ax,
    "Round-trip cost spans an order of magnitude across the same universe",
    subtitle="Each fund's two half-spreads and two commissions over its median traded close, sorted",
)
show_with_alt(
    fig,
    "One bar per fund, sorted left to right, rising from under 1 basis point to about 35. A "
    "dashed line marks the universe median near 6 basis points; most funds sit between 2 and "
    "12, and a short tail at the right runs above 20.",
)

# %% [markdown]
# 由于这些成本相差一个数量级，在原始收益图上为所有基金画一条统一成本线，无法代表任何一只具体基金：足以覆盖大型指数基金成本的价格变动，未必能覆盖低流动性基金的成本。因此，每次价格变动都除以该基金按开仓价格计算的成本。在这一尺度上，无论单只基金的成本是多少，盈亏平衡点对所有基金都是 1。
#
# 下图是**超越曲线**，应从右侧读取：对于横轴上的每个倍数，曲线给出至少达到该幅度的价格变动比例。曲线与 1 处直线的交点，就是价格变动大于交易成本的比例。
#
# 曲线只覆盖资格规则允许交易的基金—年份组合，而非面板中的每一行。若策略当年不允许持有某基金，该基金的价格变动就不是策略错过的机会；将其计入会高估价格变动超过成本的频率。
#
# 需要明确这张图并非什么。它展示的是开发期内所有获准基金、所有交易时段的价格变动幅度分布，不考虑方向。它不是策略收益：这里没有正负方向，不等待一天后才入场，也不限制在再平衡日期。策略能否判断应押注哪些价格变动，由第 7 章及后续章节回答；这里仅判断价格变动是否足够大，值得尝试。

# %%
tradable = research.with_columns(year=pl.col("timestamp").dt.year()).join(
    eligibility.rename({"eligible_year": "year"}), ["symbol", "year"], how="semi"
)
returns = tradable.with_columns(
    cost_bps=2 * (half_spread + PER_SHARE) / pl.col("traded_close") * 1e4
).with_columns(
    (pl.col("close").pct_change(h).abs() * 1e4 / pl.col("cost_bps").shift(h))
    .over("symbol")
    .alias(f"h{h}")
    for h in HORIZONS
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["amber"], COLORS["blue"]), strict=True):
    multiple, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="break-even on the round trip")
ax.set_xscale("log")
ax.set_xlim(0.02, 2_000)
ax.set_xlabel("Absolute move as a multiple of the fund's own round trip (log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(ax, "Almost every move at either horizon exceeds the cost of taking it")
show_with_alt(
    fig,
    "Two falling curves on a logarithmic horizontal axis giving the fraction of moves at least "
    "a given multiple of the fund's own round-trip cost. Both start near 1.0 and are still "
    "close to it at the dashed break-even line at one times cost, the 21-session curve sitting "
    "above the 5-session one throughout, and both reach zero beyond a hundred times cost.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-months-return-carries-into-the-next"></a>
#
# ### B.4 一个月的收益有多少延续到下个月
#
# 在某月末开仓并于下一个月末平仓，获得的就是该基金在这一期间的收益。在构建预测该收益的模型前，值得先问一问：基金自身近期历史能解释其中多少变化。如果上月上涨的基金往往下月继续上涨，那么最简单的排序方法——买入上月领先者——本身就已经构成策略，而再平衡安排必须足够及时，才能在这种倾向消退前采取行动。
#
# 这里测量的是**自相关**：一只基金某个月的收益与若干个月后收益之间的相关性。将其绘制为相对于滞后月份数的曲线，就能看到序列中有多少变化可由自身历史解释，以及这种关系消退得有多快。
#
# 自相关先在每只基金内部计算，再跨基金取平均。将一百只基金拼成一个长序列后计算相关性，也会得到一个数值，但该数值是错误的：每当一只基金的历史结束、下一只基金开始时，计算就会把黄金与巴西股票的收益相关起来。阴影区域显示不同基金之间结果的变化范围；零值附近的带状区域显示，如果某只基金的收益完全不包含自身历史信息，可能观察到多大的相关性。

# %%
monthly = month_end.with_columns(monthly_return=pl.col("close").pct_change().over("symbol"))
# 序列与自身的相关性按构造恒为 1，这根柱形会压扁其他所有柱形。
acf = panel_acf(monthly, entity_col="symbol", value_col="monthly_return", max_lags=12).filter(
    pl.col("lag") > 0
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.18,
    zorder=0,
    label="range expected from no information",
)
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across funds",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6)
ax.set_xlabel("Months between the two returns")
ax.set_ylabel("Correlation of a fund's return with its own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
add_message_title(
    ax,
    "A fund's own past return accounts for almost none of its next one",
    subtitle="Averaged within each fund",
)
show_with_alt(
    fig,
    "Bars for lags of one to twelve months, alternating in sign and all between -0.05 and "
    "+0.05, drawn against a shaded band marking what no information would produce. Every bar "
    "is small enough to sit inside that band, and the 10th-to-90th-percentile spread across "
    "funds is several times wider than the average bar at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 两个数值概括 B.3 所绘内容。第一个数值是一个再平衡区间内绝对价格变动的中位数除以往返成本中位数，表示典型价格变动比典型成本大多少。第二个数值是价格变动超过其对应基金成本的比例，也就是超越曲线与盈亏平衡线的交点。
#
# 两者都不能说明策略能否盈利。向下变动和向上变动会被等同计数，而且这里不会判断持仓应处于变动的哪一侧。它们排除的是一种会使设计立即失败的情况：典型价格变动小于捕捉该变动所需的成本。

# %%
moves = returns.select(
    move_bps=1e4 * pl.col("close").pct_change(PRIMARY_HORIZON).abs().over("symbol"),
    clears=pl.col(f"h{PRIMARY_HORIZON}") > 1,
)
print(
    f"Round trip {cost['cost_bps'].min():.2f} to {cost['cost_bps'].max():.2f} bps across funds, "
    f"median {COST_BPS:.2f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-session move {moves['move_bps'].median():.1f} bps, "
    f"{moves['move_bps'].median() / COST_BPS:.0f}x the median round trip\n"
    f"Share of moves larger than their own fund's round trip {moves['clears'].mean():.3f}"
)

# %% [markdown] tags=["results"]
# 按各基金实际交易收盘价的中位数计算，往返成本为 0.86 至 35.23 bps，整个标的范围的中位数为 6.29 bps。21 个交易时段的绝对变动中位数为 288.3 bps，是该成本中位数的 46 倍；价格变动超过其对应基金往返成本的比例为 0.973。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述章节提供证据。本节将这些证据与 `setup.yaml` 中记录的选择相结合，并说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 再平衡频率
#
# `setup.yaml` 在月底收盘时对基金排序，并于下一个交易日开盘时交易。B.3 节支持这一交易频率：一个再平衡区间内的价格变动远大于对应基金的往返成本，因此成本不会迫使策略降低调仓频率。B.4 节从另一个方向提供支持，排除了必须更快交易的理由。基金自身过去的收益几乎无法解释其下一期收益，因此不存在某种迅速消退、月频策略会错过的倾向。最终用于排序的信息必须来自基金上期收益以外的因素，第 7 章及后续章节将构建这些因素。
#
# 这一间隔还带来一个结果：预测目标是未来 21 个交易时段的收益，约等于一个月的交易时段数，因此每个持仓的持有期大致等于其标签测量的周期，而且大部分持仓会在下一次持仓开始前结束。5 个交易时段的变体保留在 `labels.variants` 中，以便同时测量较短持有期。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会否决这一设计
#
# 如果没有任何结果能够否决某项设计，可行性研究就没有意义。以下三种结果都能否决设计，并且各自会在证据所在处进行测量，而非在此处。
#
# 本 Notebook 可以发现的一种情况是成本不合算：若典型价格变动小于捕捉它所需的往返成本，排序策略为交易付出的费用就会超过它试图捕捉的价格变动，再好的模型也无法解决这一问题。B.5 节对此进行测量；第 18 章会针对回测实际执行的交易重复该测量，而非只看原始价格变动。
#
# 另外两种结果属于策略表现，而非数据属性。第 7 章会检验这种排序在任何回看窗口下，是否与后续收益存在关联。第 16 章会检验简单等权持有所有合格基金，是否能以单位风险获得更高收益、并在最差情况下损失更少；若结果如此，排序就不足以抵偿它造成的交易。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# `setup.yaml` 会买入排名靠前的基金，不持有排名靠后的基金。做空基金需要借入份额再卖出；许多基金的份额借贷成本很高，甚至无法借入，因此做空一侧衡量的将不只是排名质量，还会混入借券成本。
#
# 每只持有的基金获得相同资金权重。按风险优化的权重会将基金间联动关系的估计纳入结果，使排名本身的作用无法与该估计分离。第 17 章会在排名固定的条件下比较不同配置方法。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估拥有多少决策机会
#
# 日频价格面板看起来很大，但每月调整一次持仓的策略不能将每一行都视为独立机会。它真正消耗的是决策日期。从这一角度看，三个数字能够描述样本：其中有多少交易时段、多少个交易日是策略实际决策日，以及在典型决策日可以从多少只基金中选择。

# %%
print(
    f"Sessions {research['timestamp'].n_unique():,} | decision dates {len(breadth):,} "
    f"| eligible funds per decision date {breadth['n_eligible'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 折
#
# 模型在一段历史数据上拟合，并在紧随其后的数据段上评估；随后整体向前移动并重复该过程。每组“拟合—评估”称为一个**折**，这种评估方式称为**滚动前推**，因为数据切分始终沿时间向前推进。
#
# 一个细节决定评估是否诚实。预测目标是未来 21 个交易时段的收益，因此训练块末尾附近的训练行，其标签会使用训练块结束之后的价格。若紧接训练期之后立即开始验证，模型评分就会使用它已经部分见过的数据。解决方法是在两者之间留出至少与预测周期同宽的间隔，这个间隔称为**清洗期**。其宽度来自 `setup.yaml` 中的 `labels.buffer`；5 个交易时段的变体声明了更短的间隔，而主标签的间隔也覆盖了它。
#
# 下方三个断言验证了图形无法确认的内容。训练块按年计，而清洗期为 21 个交易时段，图中难以看清；只有按交易时段时间线计数，才能确认清洗期与预测周期等宽。另外两个断言检查折数是否与 `setup.yaml` 的声明一致，以及验证窗口是否侵入留出集。图形随后直接绘制切分器返回的边界，而不重新计算，因此图示与实际折不会不一致。
#
# `generate_cv_splits` 按时间顺序为折编号，因此折 0 最早，编号最高的折是留出集之前的最后一折。图形按时间从早到晚绘制，并为每个折标注其编号，因此标签随日期递增；后续各阶段打印的也是这些编号。
#
# 传给切分器的是包含留出集在内的完整样本，切分器根据 `evaluation.holdout_start` 自行应用留出边界，后续各阶段也采用同一方式。若先裁剪数据，大多数折的首个训练日期都会移动若干交易时段，图中就会显示流水线实际上从未使用的训练窗口。

# %%
splits = generate_cv_splits(
    prices.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
sessions = prices.select("timestamp").unique().sort("timestamp")["timestamp"].to_numpy()
purge_gaps = {
    int(
        (
            (sessions > np.datetime64(s["train_end"])) & (sessions < np.datetime64(s["val_start"]))
        ).sum()
    )
    for s in splits
}
last_val = max(s["val_end"] for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {PRIMARY_HORIZON}, "a purge gap is not the primary label horizon"

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
purge_note = f"Training, the {PRIMARY_HORIZON}-session purge gap, validation, and the holdout"
add_message_title(
    ax, "Each fold trains, pauses, then validates, and none reaches the holdout", purge_note
)
show_with_alt(
    fig,
    "Eight horizontal bars, one per fold, each made of a long dark training block, a thin pale "
    "purge gap and a short amber validation block. Each fold sits one year earlier than the "
    "one below it, and the shaded holdout column on the right is reached by none of them.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本 Notebook 输出的内容
#
# 输出一张表：通过流动性规则的基金—年份组合。`02_labels` 和 `03_financial_features` 会与该表连接，因此基金只会在获准纳入的年份贡献数据行。该表涵盖留出年份和开发期，因为策略最终在留出集评估时必须知道当时允许持有哪些基金。这不会增加设计过程看到的信息：某年的成员资格完全由上一年决定，而且上方的诊断均未读取留出年份。

# %%
eligibility.write_csv(CASE_DIR / "eligibility.csv")
print(f"Written: eligibility.csv, {len(eligibility):,} fund-year pairs")

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置的说明
#
# 每项设置各占一行：列出其依据，以及读者使用自己的数据时应考虑采用不同设置的条件。
#
# | 设置 | 证据 | 应考虑采用不同设置的情况 |
# |---|---|---|
# | `universe.eligibility_rule` | B.2，各决策日通过筛选的基金数量 | 通过筛选的基金少于策略需要填满的持仓数量 |
# | `decision.cadence` | B.3，价格变动幅度与成本；B.4，一个月收益的延续程度 | 价格变动不再覆盖往返成本，或预测收益周期晚于下一决策日期才结束 |
# | `costs.asset_spreads` | B.3，根据声明的佣金和半价差计算的逐基金成本 | 有可用的报价价差，且与分配的层级不符 |
# | `evaluation.n_splits` | D.1，决策日期；D.2，折边界 | 折无法再适配开发期 |
#
# 广度图提出了一个无法单独回答的问题。如果可选基金数量在样本中段低于持仓填充所需数量，策略就会在普通决策日无法填满组合，这一点很重要。如果低于下限的情况仅发生在样本开头、尚无基金具备可用于准入判定的完整上一年数据之前，则影响小得多，因为评估可以从之后开始。因此，下方按年统计低于下限的日期数，并直接从序列中读取广度不再跌破下限的首个日期，而不是从图上估读。

# %%
thin = breadth.filter(pl.col("n_eligible") < BREADTH_FLOOR).sort("timestamp")
by_year = thin.group_by(pl.col("timestamp").dt.year().alias("year")).len().sort("year")
cleared = breadth.filter(pl.col("timestamp") > thin["timestamp"].max())["timestamp"].min()

print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, eligible per decision date "
    f"{breadth['n_eligible'].min()} to {breadth['n_eligible'].max()}\n"
    f"below the floor of {BREADTH_FLOOR} on {thin.height} of {len(breadth)} decision dates ("
    + ", ".join(f"{n} in {y}" for y, n in zip(by_year["year"], by_year["len"], strict=True))
    + f"), and never again from {cleared}\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, "
    f"last validation ends {last_val.date()}, holdout untouched\n"
    f"labels.buffer {LABEL_BUFFER}, purge gap {min(purge_gaps)} sessions against the "
    f"{PRIMARY_HORIZON}-session primary horizon"
)

# %% [markdown] tags=["results"]
# 每个决策日通过资格筛选的基金数量为 0 至 96 只，声明范围为 100 只。在 216 个决策日中，有 12 日的合格基金少于最大组合需填满的 20 个持仓；这些日期全部位于 2006 年，也就是样本第一年，当时还没有上一年数据可用于基金准入判定。从 2007-01-31 起，合格基金数不再低于 20 只。共生成 8 个折，最后一个验证窗口于 2023-11-29 结束；每个训练块与其后验证窗口之间的间隔均为 21 个交易时段，与主标签周期完全一致。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **根据决策日期之前已存在的信息，确定策略当时允许持有哪些基金。** 对整个样本一次性应用流动性筛选，会纳入后来证明一直保持流动性的基金；基于该范围运行的回测测量的就是当时无人能够作出的选择。
# 2. **在策略实际决策的日期统计可用标的，而非对整个样本求平均。** 对所有交易时段求平均，会掩盖决定结果的那些日期是否有足够基金填满组合。
# 3. **比较收益前，先将每股成本换算为价格的比例**，并用每项金融工具自身的成本除以价格变动。对 20 美元的基金而言，一美分价差成本较高；对 500 美元的基金而言则可忽略。因此，在原始收益图上画一条统一成本线，无法回答任何特定基金的问题。
# 4. **只在策略获准交易的标的范围内衡量机会。** 某只基金若在某年未通过流动性规则，当年就不可交易；将其价格变动计入会高估价格变动覆盖自身成本的频率。
# 5. **在每个实体内部计算面板自相关，再取平均。** 将各实体拼为一个序列，会测量它们之间的拼接边界。
#
# <a id="known-limitations"></a>
#
# ### 已知限制
#
# - 这 100 只基金是在已知它们目前仍在交易的情况下选出的。时点规则能消除该列表内部的偏差，但无法消除列表本身的偏差。
# - 实际交易价格取自 Yahoo。Yahoo 会按拆股调整价格，但不会按分配收益调整，因此构建序列时会将拆股影响乘回去。基金拆股历史因此属于输入数据；若 Yahoo 未记录某次拆股，该基金的每股成本就会计算错误。
# - 半价差按流动性层级指定，而非直接测量，因为日线不包含买价和卖价。美元成交额下限是固定金额，不会随通胀调整。
# - 资格每年判定一次，而持仓每月变化一次，因此某只基金即使在 3 月流动性下降，也会继续保留资格直到次年 1 月。
#
# **下一步**：在此开发期基础上，构建所声明预测周期的标签。
