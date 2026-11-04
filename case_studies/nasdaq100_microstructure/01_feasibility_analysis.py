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
# <a id="nasdaq-100-microstructure-feasibility-analysis"></a>
#
# # NASDAQ-100 微观结构：可行性分析
#
# 构建交易策略之前，值得先问一问数据是否足以支撑策略。本笔记本只做这件事：不拟合模型，也不作预测。
#
# 本笔记本检查的策略在 `config/setup.yaml` 中定义。它交易 NASDAQ-100 指数成分股，每十五分钟对它们排序，
# 并持有排序两端的股票，直到下一次排序。该文件声明了交易哪些股票、哪些股票成本足够低而值得持有、调仓频率、
# 每笔交易的成本，以及如何将历史数据划分为策略设计期和测试期。本笔记本会逐项用数据检查这些假设，并报告结果。
#
# 此处的难点在于成本。在十五分钟期限上，价格变动与捕捉该变动的成本处于同一数量级，因此成本数值若偏差一倍，
# 结论就会改变。这就是本笔记本花更多篇幅测量成本，而不是做其他事情的原因。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 将报价中的买卖价差换算为每个 symbol 的往返成本，并理解为什么单一平均成本不能描述横截面的两端
# - 计算策略每次调仓时允许持有多少个标的，并与投资组合网格要求的数量比较
# - 当不同 symbol 的成本不同时，按发生价格变动的 symbol 成本对该变动缩放，再比较价格变动与成本
# - 判断最近一次价格变动是否能说明下一次变动；在每个 symbol 内计算相关性，而不是把多个 symbol 堆叠成一个序列
# - 检查滚动前推切分是否适合现有样本，并确认测试期未被读取
#
# <a id="book-reference"></a>
#
# ## 书籍对应内容
#
# 第 6 章第 6.2–6.6 节。本笔记本读取 AlgoSeek 分钟 bar 和 `config/setup.yaml`，并写出逐 symbol 成本画像，
# 供后续回测计算成本。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文各节定义的内容外，没有其他前置条件。未接触过报价数据或滚动前推评估样本切分的读者，可在这些概念首次出现处查看解释。

# %%
"""NASDAQ-100 微观结构案例研究——可行性分析。"""

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from data import load_nasdaq100_bars
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
START_DATE = "2020-01-01"
MAX_SYMBOLS = 0  # 0 表示加载已声明的股票池；正值表示取一个确定性子集。

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略所依赖的所有设置都在 `config/setup.yaml` 中声明，本笔记本直接读取而不重复定义，因此两处不会出现不一致。
# 此处有四组关键设置，下文各节会逐一检验。
#
# **历史数据如何划分。** 样本覆盖 2020 年初至 2021 年末。最后六个月是*留出期*：设计策略时不查看这段历史，
# 这样最终在该时期评估时，结果才不是对同一数据上已调优选择的复演。下方的 `load_bars` 会让每个数据框都在
# `holdout_start` 前停止，因此本笔记本中的测量都无法看到留出期。
#
# **策略交易哪些股票。** `setup.yaml` 列出指数成分股，并在 `universe.cost_feasible` 下再列出一个较小集合：
# 即在该调仓频率下成本足够低的股票子集，并分别针对验证期和留出期冻结。第二个列表是本案例研究的资格规则；
# B.2 和 B.5 节都基于该集合绘图，而不是完整成分名单。策略会持有排序两端的股票，每侧最多 20 个，因此每次
# 调仓时至少要有 40 个符合资格的股票在报价。
#
# 成分名单遵循一条规则：**只有在 `holdout_start` 之前至少出现一个交易时段的 symbol 才进入 universe。**
# 归档数据中包含更多股票；有些股票首次报价就在留出期内。只在留出期出现的股票无法用于拟合，也没有本笔记本写出的
# 留出前流动性画像中的价差，因此若在留出回测中交易，就会面对从未测量过的成本。B.1 节会双向核对声明名单和归档数据；
# 若交付数据增删了股票，笔记本会停止，而不是悄悄改变下文所有横截面统计量。
#
# **策略何时可以操作。** `decision.bar_frequency` 将决策安排在每根十五分钟 bar 收盘时，`execution_delay` 则让
# 由此产生的交易在下一根 bar 执行。若对某根 bar 评分并在同一根 bar 收盘时交易，策略就会使用已经看过的价格成交；
# 因此执行延迟必须明确声明，不能依赖默认假设。
#
# **假设一笔交易的成本是多少。** 两项费用：每股佣金，以及最高买价与最低卖价之间报价差的一半；往返交易的两边都要支付。
# 两项费用均以美元计，因此 B.3 节会将它们换算为基点，这是与价格变动比较的唯一可用形式。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
DECLARED_SYMBOLS = set(SETUP["universe"]["symbols"])
BREADTH_FLOOR = 2 * max(max(grid) for grid in SETUP["backtest"]["sweep"]["top_k_grid"].values())
PER_SHARE_USD = float(SETUP["costs"]["per_share"])
FRICTION_FLOOR_BPS = float(SETUP["costs"]["friction_floor_bps"])
COST_FEASIBLE = SETUP["universe"]["cost_feasible"]["validation"]
CADENCE = f"{SETUP['decision']['bar_frequency'].split('_')[0]}m"
LABEL_BUFFER = SETUP["labels"]["buffer"]
# 此处标注的是结果期限，而不是 purge buffer。两者相差一根 bar，因为标签读取的是所命名期限之后一根 bar 的报价；
# 若误读为 buffer，图轴上就会以 5、15、60 为标签，却分别显示 6、16、61 分钟。
HORIZONS = sorted({int(h.rstrip("min")) for h in SETUP["labels"]["horizons"].values()})
WINDOW = {
    "start_date": START_DATE,
    "end_date": HOLDOUT_START,
    "max_symbols": MAX_SYMBOLS,
    "symbols": sorted(DECLARED_SYMBOLS),
}

print(f"Sample: {START_DATE} to {HOLDOUT_END}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {len(DECLARED_SYMBOLS)} index constituents declared")
print(
    f"  {len(COST_FEASIBLE)} of them are frozen as cheap enough to trade in validation, and up to "
    f"{BREADTH_FLOOR // 2} are held per side, so at least {BREADTH_FLOOR} must be quoting at a "
    f"decision bar to fill both legs"
)
print(f"Decision bars: every {CADENCE}, with the trade placed in the following bar")
print(
    f"Assumed cost: ${PER_SHARE_USD} per share in commission, plus half the quoted spread on each "
    f"side, against a declared friction floor of {FRICTION_FLOOR_BPS:.0f} bps"
)
print(
    f"Forecast horizons: {', '.join(f'{h} minutes' for h in HORIZONS)} ahead; "
    f"{PRIMARY_LABEL.rsplit('_', 1)[1]} is the primary label and its {LABEL_BUFFER} buffer sets "
    f"the gap that separates training from validation"
)


# %%
def load_bars(frequency: str = "1m") -> pl.DataFrame:
    """开发窗口内有报价的 bar，并附加买卖报价的中点。"""
    return (
        load_nasdaq100_bars(frequency=frequency, include_quotes=True, **WINDOW)
        .filter(
            pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_datetime(),
            pl.col("bid_close") > 0,
            pl.col("ask_close") >= pl.col("bid_close"),
        )
        .select(
            "timestamp",
            "symbol",
            "close",
            session=pl.col("timestamp").dt.date(),
            mid=(pl.col("bid_close") + pl.col("ask_close")) / 2,
            half_spread_usd=(pl.col("ask_close") - pl.col("bid_close")) / 2,
        )
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概述
#
# <a id="what-the-data-is-and-the-two-prices-in-it"></a>
#
# ### 数据是什么，以及其中的两种价格
#
# 任意时刻，上市股票都有两个价格，而不是一个。*bid* 是市场参与者公开给出的最高买价；*offer*（也称 ask）是
# 市场参与者愿意卖出的最低价。二者合称 *quote*（报价）；美国交易所的报价汇总数据源称为 NBBO，即 national best
# bid and offer（全国最佳买卖报价）。立即买入要支付 offer，立即卖出则只能按 bid 收款，因此二者之间的差额——
# *spread*（价差）——就是立即反向交易的成本，其中一半归属于单边交易。
#
# 两者的*中点价*是市场中最接近单一价格的量。这里使用中点价很重要，因为最新成交价并非单一价格：一笔成交在 bid，
# 下一笔在 offer，看起来像价格变动，实际却不是；因此成交价序列会呈现中点价没有的锯齿形。下文所有收益都按中点价
# 计算，所有成本都从报价中得出。
#
# <a id="why-ranking-names-every-fifteen-minutes-is-a-strategy-at-all"></a>
#
# ### 为什么每十五分钟对股票排序也构成一种策略
#
# 该策略不押注市场方向。每十五分钟，它会按某种近期表现指标对允许持有的股票排序，买入排序靠前的股票、卖出靠后的股票，
# 并在下一次排序时平仓。多空两端同时持有，可以抵消整个市场的共同变动；因此押注的是排序，而不是涨跌方向。
#
# 难点在于期限上的数值关系。十五分钟内，典型的 NASDAQ-100 股票会变动几十个基点，而一次往返交易会花费几个基点。
# 两者相差不大，因此策略是否可行取决于交易哪些股票；B.3 节会对此进行测量。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本笔记本要回答的三个问题
#
# 1. **策略交易时，候选范围是否充足？** 持仓每十五分钟变化一次，因此每根 bar 都必须有足够的合格股票在报价，才能填满多空两侧。
# 2. **典型价格变动是否大于捕捉它的成本？** 这里按 symbol 测量成本，而不是直接假设，因为一美分价差对于 $25 的股票和 $500 的股票，代表的成本截然不同。
# 3. **历史数据是否足以进行诚实评估？** 需要能将数据多次划分为训练期和验证期，并且留出期保持未查看状态。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 候选范围与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看候选范围
#
# 加载器为每个 symbol 的每分钟返回一行，包含成交收盘价，以及该分钟结束时的 bid 和 offer 报价。计算任何指标前会检查两项：
# 声明名单是否与规则允许的股票集合完全一致；以及报价是否均未倒挂且大于零，因为交叉报价的中点不是有效价格。
#
# 第一项检查会双向进行。若声明名单中的股票从未在归档数据中报价，面板就会比下文各节假定的列数少一列；若归档数据中有股票
# 在留出期前报价，却*未被声明*，它就会悄然进入每个横截面、每个排序和流动性画像，尽管策略从未选择过它。只检查第一个方向，
# 曾导致包含 123 个 symbol 的交付数据被按 114 个 symbol 的名单读取。

# %%
eligible = (
    set(
        load_nasdaq100_bars(start_date=START_DATE, end_date=HOLDOUT_START, lazy=True)
        .filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_datetime())
        .select("symbol")
        .unique()
        .collect()["symbol"]
    )
    if not MAX_SYMBOLS
    else DECLARED_SYMBOLS
)
assert eligible == DECLARED_SYMBOLS, (
    f"declared but never quoted before {HOLDOUT_START}: {sorted(DECLARED_SYMBOLS - eligible)}; "
    f"quoted before {HOLDOUT_START} but not declared: {sorted(eligible - DECLARED_SYMBOLS)}"
)

minute_bars = load_bars()
print(
    f"{minute_bars['symbol'].n_unique()} symbols, {len(minute_bars):,} quoted minutes, "
    f"{minute_bars['timestamp'].min()} to {minute_bars['timestamp'].max()}"
)

# %% [markdown]
# 一百多个 ticker 只是名单，不是特征描述。对该策略而言，区分它们的是价格水平，因为价差以美分报价：同样是一美分的差额，
# 对 $25 的股票相当于 4 个基点，对 $200 的股票则相当于半个基点。下表按价格区间对候选范围分组，并分别展示每组报价的典型美分宽度、
# 折算后的基点数，以及有多少股票进入冻结的合格名单。
#
# 应将两个价差列对照阅读。以美分计的价差会随股价上升而明显变宽，这是固定最小变动价位和高价股票绝对报价更宽所致。以基点计的价差——
# 唯一可直接与收益比较的指标——并不会简单下降来抵消这一影响：它在价格区间中部最低，在两端较高。因此，价格水平会影响股票的交易成本，
# 但并不能完全解释它；这就是 B.3 节逐 symbol 测量成本，而不是按价格缩放平均成本的原因。

# %%
PRICE_BANDS = [50.0, 100.0, 250.0]
band_label = (
    pl.when(pl.col("mean_price") < PRICE_BANDS[0])
    .then(pl.lit(f"1  under ${PRICE_BANDS[0]:.0f}"))
    .when(pl.col("mean_price") < PRICE_BANDS[1])
    .then(pl.lit(f"2  ${PRICE_BANDS[0]:.0f} to ${PRICE_BANDS[1]:.0f}"))
    .when(pl.col("mean_price") < PRICE_BANDS[2])
    .then(pl.lit(f"3  ${PRICE_BANDS[1]:.0f} to ${PRICE_BANDS[2]:.0f}"))
    .otherwise(pl.lit(f"4  over ${PRICE_BANDS[2]:.0f}"))
)
by_symbol = minute_bars.group_by("symbol").agg(
    mean_price=pl.col("close").mean(),
    median_half_spread_usd=pl.col("half_spread_usd").median(),
    median_half_spread_bps=(pl.col("half_spread_usd") / pl.col("mid") * 1e4).median(),
)
bands = (
    by_symbol.with_columns(band_label.alias("price_band"))
    .group_by("price_band")
    .agg(
        symbols=pl.len(),
        eligible=pl.col("symbol").is_in(COST_FEASIBLE).sum(),
        median_price_usd=pl.col("mean_price").median().round(0),
        median_half_spread_cents=(pl.col("median_half_spread_usd") * 100).median().round(2),
        median_half_spread_bps=pl.col("median_half_spread_bps").median().round(2),
    )
    .sort("price_band")
)
with pl.Config(tbl_rows=bands.height, tbl_cols=bands.width, tbl_width_chars=200):
    display(bands)

# %% [markdown]
# <a id="b2-how-many-names-the-strategy-is-allowed-to-hold-when-it-rebalances"></a>
#
# ### B.2 策略调仓时允许持有多少只股票
#
# 对整个样本只计数一次，会掩盖这类策略必须回答的问题：*在需要决策的那个时刻*，有多少股票可供选择。图中展示两个计数：
# 声明的候选范围，以及 `universe.cost_feasible` 为验证期冻结的合格子集。后者才是约束，因为策略只能持有这些股票。
# 参考线表示 `backtest.sweep.top_k_grid` 中最大值的要求：多空两侧各 20 个持仓，因此同一时刻至少要有 40 只合格股票报价。
#
# 若合格股票数量降到该线以下，策略就无法构建其声明的组合。图后的输出会列出这些日期，供读者检查这是市场真实变薄，还是 bar 切分方式造成的假象。

# %%
decision_bars = load_bars(CADENCE)
breadth = (
    decision_bars.group_by("timestamp")
    .agg(declared=pl.len(), screened=pl.col("symbol").is_in(COST_FEASIBLE).sum())
    .sort("timestamp")
)
thin = breadth.filter(pl.col("screened") < BREADTH_FLOOR)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ts = breadth["timestamp"]
ax.plot(ts, breadth["declared"], color=COLORS["neutral"], lw=0.6, label="declared universe")
ax.plot(ts, breadth["screened"], color=COLORS["blue"], lw=0.6, label="eligible to hold")
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="names the largest book needs"
)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
ax.set_ylabel("Symbols quoting at the decision bar")
ax.legend(frameon=False, fontsize=8, loc="center left")
add_message_title(
    ax,
    "The eligible book clears the floor, with a quarter of its names to spare",
    subtitle="Symbols quoting per decision bar, declared universe against the frozen eligible list",
)
show_with_alt(
    fig,
    "Two lines across the sample: the count of declared names quoting at each decision bar, and the count from the frozen eligible list, against a horizontal line at the forty names the largest book has to fill.",
)
_thin_dates = thin["timestamp"].dt.date().unique().sort().to_list()
print(
    f"Declared {breadth['declared'].min()} to {breadth['declared'].max()} per bar, cost-feasible "
    f"{breadth['screened'].min()} to {breadth['screened'].max()}; under the floor of "
    f"{BREADTH_FLOOR} on {len(thin)} of {len(breadth):,} bars"
    + (", all on " + ", ".join(str(d) for d in _thin_dates) if _thin_dates else "")
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-symbol-by-symbol"></a>
#
# ### B.3 逐 symbol 计算往返交易成本
#
# `setup.yaml::costs` 收取每股佣金，并在交易的每一侧收取报价价差的一半。两项成本均以美元计，必须除以价格后才能与收益比较；
# B.1 节的表格展示了这一换算，本节则将其应用于每个 symbol，得到单个成本值。*往返交易*指先买入再卖出，因此两项费用都要支付两次；
# 最终结果以交易价格的基点数表示。
#
# 图中为每个 symbol 绘制一根柱，并按成本从低到高排列，以展示分布形状，而非只给出汇总值。图上有两条参考线：整个候选范围的中位数，
# 以及 `costs.friction_floor_bps`（`setup.yaml` 声明的乐观成本水平）。深色柱对应 `universe.cost_feasible` 中冻结的合格名单。
# 该名单按相同成本指标选择，但使用的是验证期开始前结束的窗口，因此深色柱应位于较低成本一端，却不一定恰好是最左边的 50 根。
#
# 与 B.2 和 B.5 节不同，此处绘制完整候选范围，因为该图要展示资格规则在哪个位置截断名单；这需要同时看到被排除的股票。

# %%
spread_bps = pl.col("half_spread_usd") / pl.col("mid") * 1e4
rt_cost = 2 * pl.col("median_half_spread_bps") + 2e4 * PER_SHARE_USD / pl.col("mean_price")
liquidity_profile = (
    minute_bars.group_by("symbol")
    .agg(
        median_half_spread_usd=pl.col("half_spread_usd").median(),
        median_half_spread_bps=spread_bps.median(),
        mean_price=pl.col("close").mean(),
    )
    .with_columns(rt_cost_bps_median=rt_cost)
    .sort("rt_cost_bps_median")
    .with_row_index("cost_rank", offset=1)
)
cost = liquidity_profile["rt_cost_bps_median"]
UNIVERSE_COST_BPS = float(cost.median())

tone = (COLORS["blue"], COLORS["silver_muted"])
bars = np.where(liquidity_profile["symbol"].is_in(COST_FEASIBLE), *tone)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(liquidity_profile["cost_rank"], cost, color=bars, width=1.0)
ax.axhline(UNIVERSE_COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
ax.axhline(
    FRICTION_FLOOR_BPS, color=COLORS["amber"], ls=":", lw=1.5, label="declared friction floor"
)
ax.set_xlim(0, len(liquidity_profile) + 1)
ax.set_xlabel("Symbols, ordered by measured round-trip cost")
ax.set_ylabel("Round-trip cost (bps)")
ax.legend(frameon=False, fontsize=8)
add_message_title(
    ax,
    "One cost level fits neither end of this universe",
    subtitle="Round trip per symbol; the names eligible to hold are the dark bars",
)
show_with_alt(
    fig,
    "One bar per symbol, ordered from the tightest round-trip cost to the widest, with the eligible names drawn dark and horizontal lines at the universe median and at the declared friction floor.",
)

# %% [markdown]
# <a id="b4-whether-the-last-move-says-anything-about-the-next"></a>
#
# ### B.4 最近一次变动能否说明下一次变动
#
# 每十五分钟调仓一次，只有在某个决策 bar 上观察到的信息对下一根 bar 仍有解释力时，才值得为此交易。最简单的检查是判断最近一次变动本身是否具有持续性；
# 回答这一问题的统计量是*自相关*：一个序列与其自身向后平移固定 bar 数后的序列之间的相关性，平移的 bar 数称为滞后阶。
#
# 两项计算选择会改变结果。首先，在每个 symbol 内计算后再取平均；若将所有 symbol 堆叠成一个序列再算相关性，测到的多数是一个 symbol 的历史结束、
# 下一个 symbol 的历史开始之处。其次，只在一个交易时段内计算，且最多计算四个滞后阶：更远的滞后多数会把一个交易日末尾与下个交易日开头配对，
# 这中间相隔十七小时，而滞后阶数并不知道这一间隔。
#
# 阴影带表示不同 symbol 之间的差异程度，横向带状区域表示在当前样本量下与零无法区分的相关系数范围。

# %%
decision_returns = decision_bars.with_columns(
    ret=pl.col("mid").pct_change().over(["symbol", "session"])
).drop_nulls("ret")
acf = panel_acf(decision_returns, entity_col="symbol", value_col="ret", max_lags=4)[1:]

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
    label="10th to 90th percentile across symbols",
)
ax.bar(acf["lag"], acf["acf"], color=COLORS["blue"], width=0.4)
ax.set_xticks(acf["lag"])
ax.set_xlabel("Decision bars between the two returns")
ax.set_ylabel("Correlation with the symbol's own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
add_message_title(
    ax,
    "Nothing in the return itself carries to the next decision bar",
    subtitle="Mean within-symbol autocorrelation, interdecile range across symbols shaded",
)
show_with_alt(
    fig,
    "Autocorrelation of a symbol's return with its own past, one bar per lag in decision bars, with the interdecile range across symbols shaded behind the mean.",
)

# %% [markdown]
# 这是有用的否定性结果，而不是令人气馁的结果。它排除了最简单的信号——买入刚刚上涨的股票——并说明此处任何有预测力的信息都必须来自收益率汇总时丢弃的字段，
# 这正是第 8 章订单流和报价特征所利用的内容。

# %% [markdown]
# <a id="b5-move-scale-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 本节最后一个问题是：价格变动中有多大比例超过了捕捉这些变动的成本。该候选范围内的成本相差超过 20 倍，因此若在原始收益图上画一条统一成本线，
# 就无法具体回答任何一个 symbol 的情况。这里将每次变动除以其所属 symbol 的往返成本，使所有 symbol 的盈亏平衡值都为 1，并能比较不同期限。
#
# 图中绘制的是*超越曲线*：在横轴的每个倍数位置，显示幅度至少达到该倍数的价格变动比例。从横轴数值为 1 的位置向上读，
# 就能得到足以覆盖各自成本的价格变动比例。这里的变动没有方向，因此测量的是价格走了多远，而不是策略能捕捉其中多少；后者属于预测问题，将在第 7 章开始讨论。
#
# 这里使用的是合格名单，即验证期策略获准持有的 `universe.cost_feasible` 中的 symbol。策略不能持有的股票，其价格变动就不是机会；将其计入会夸大价格变动覆盖成本的频率。

# %%
moves = (
    minute_bars.filter(pl.col("symbol").is_in(COST_FEASIBLE))
    .with_columns(
        (pl.col("mid").pct_change(h).over(["symbol", "session"]).abs() * 1e4).alias(f"h{h}")
        for h in HORIZONS
    )
    .join(liquidity_profile.select("symbol", "rt_cost_bps_median"), on="symbol")
    .with_columns((pl.col(f"h{h}") / pl.col("rt_cost_bps_median")).alias(f"m{h}") for h in HORIZONS)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"], COLORS["copper"]), strict=True):
    multiple, fraction = exceedance_curve(moves[f"m{h}"].drop_nulls().to_numpy())
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-minute move")
ax.axvline(1, color=COLORS["neutral"], ls="--", lw=1.5, label="break-even on the round trip")
ax.set_xscale("log")
ax.set_xlim(0.01, 100)
ax.set_xlabel("Absolute move as a multiple of the symbol's round-trip cost (log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Most moves are larger than the round trip that captures them",
    subtitle="Exceedance of absolute midpoint moves scaled by each symbol's own measured cost",
)
show_with_alt(
    fig,
    "Three curves, one per forecast horizon, giving the fraction of absolute midpoint moves at least as large as each multiple of the symbol's own round-trip cost, on a logarithmic axis with break-even marked at one.",
)

# %%
print(
    f"Round-trip cost across the {len(liquidity_profile)} declared symbols: {cost.min():.2f} to "
    f"{cost.max():.2f} bps, median {UNIVERSE_COST_BPS:.2f}"
)
print(f"Moves below are over the {moves['symbol'].n_unique()} names eligible to hold in validation")
for h in HORIZONS:
    med, share = moves.select(pl.col(f"h{h}").median(), (pl.col(f"m{h}") > 1).mean()).row(0)
    print(f"  {h:>2}-minute move: median {med:.1f} bps, clears its own round trip {share:.3f}")

# %% [markdown] tags=["results"]
# 115 个已声明股票的实测往返成本从报价最紧股票的 1.16 bps 到价差最大的 28.17 bps，中位数为 6.16 bps；相差超过 20 倍，因此不能只用一个成本水平。
# 在策略允许持有的 50 只股票中，中点价绝对变动的中位数在 5 分钟、15 分钟和 60 分钟期限下分别为 9.1、15.8 和 30.6 bps；
# 超过各自 symbol 往返成本的价格变动比例分别为 0.757、0.856 和 0.926。在实际交易频率下，典型价格变动不到往返成本的三倍，
# 而策略只能保留其中方向预测正确的部分。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# <a id="c1-cadence"></a>
#
# ### C.1 调仓频率
#
# `setup.yaml::decision.bar_frequency` 在每根十五分钟 bar 上调仓，`execution_delay` 则将交易安排在下一根 bar。
# B.5 从两方面评估这一设定：期限越短，价格变动覆盖往返成本的比例越低；期限越长，同一段样本中可作出的决策越少。
# 若用某根 bar 的收盘价给该 bar 评分并在其收盘时交易，就会以信号本身使用的价格成交，因此执行延迟必须在此明确声明。
#
# <a id="c2-kill-conditions"></a>
#
# ### C.2 终止条件
#
# 有三项条件会让策略推倒重来，而不是继续推进。此处先列出条件，并在有相应证据的章节检验，而不是在本笔记本检验：
# 第一，所有特征在各折上与未来收益的相关性都无法与零区分，由第 8 章测量；第二，预期毛优势低于 B.3 节测得的往返成本，
# 由第 17 章计入成本；第三，信号在一根 bar 的执行延迟内衰减，由第 7 章检验。提前写明这些条件，才能依据阈值而不是失望的结果作出放弃决定。
#
# <a id="c3-mapping-class"></a>
#
# ### C.3 映射类别
#
# `setup.yaml::mapping.class` 在每个决策 bar 上对 symbol 排序，并同时持有排序两端的股票。两点使这种做法在此可行：
# 这些股票规模大、交易活跃，因此做空借券成本与买入成本大致相当；同时持有多空两端可以抵消整个市场的共同变动，
# 而基于横截面构建的分数本来也无法声称能预测市场整体方向。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-effective-sample-size"></a>
#
# ### D.1 有效样本量
#
# 这样的面板看起来极其庞大，有数百万行，但这个数字具有误导性。评估真正消耗的是决策 bar 数，因为在同一时刻观察到的一百个 symbol
# 共享该时刻的市场变动：共同部分只算一个观测，而不是一百个。因此，下方的数量才是横截面测量的合理分母，并且比数据行数小三个数量级。

# %%
print(
    f"Decision bars {len(breadth):,} over {decision_bars['session'].n_unique():,} sessions "
    f"| symbols per decision bar {breadth['declared'].mean():.0f}"
)

# %% [markdown]
# <a id="d2-fold-demonstration"></a>
#
# ### D.2 折划分示例
#
# 滚动前推切分会将开发期划分为连续区块：先用*训练窗口*拟合模型，再用*验证窗口*评分；随后将这对窗口向前滑动，形成下一折。
# 两者之间留有*清除间隔*，该区间会从训练和验证两侧都剔除。由于标签描述未来，这一间隔不可少：在训练期最后一根 bar 上计算的目标会在十五分钟后实现；
# 若没有间隔，该结果就会落入验证期，评分也就部分基于模型曾拟合过的数据。
#
# `generate_cv_splits` 根据 `setup.yaml::evaluation` 中的窗口宽度和标签缓冲区确定这些边界；图中直接绘制函数返回的边界，
# 而不是重新计算，因此图示与各折不会不一致。折按时间顺序编号，fold 0 最早，编号最大的折紧邻留出期。下方图表与输出都会使用该编号，
# 因此折向前推进时编号递增；后续阶段也会打印相同编号。
#
# 切分器接收包括留出期在内的完整样本，并自行根据 `evaluation.holdout_start` 应用留出边界；后续阶段也都这样做：
# `02_labels` 在完整日期范围内生成标签，`05_evaluation` 再从该数据框推导各折。若传给切分器的数据框在留出期前截断，
# 两折的首个训练 bar 会向后移动四个交易时段，图中就会显示一段流程实际从未用于训练的窗口。这是本笔记本唯一读取留出期时间戳的位置；
# 不会加载该期间的价格、报价或收益。
#
# 图中绘制的间隔是主标签的缓冲区 `labels.buffer`。已声明的最长变体 `fwd_ret_60m` 向前计算一小时，
# 并在 `labels.variant_buffers` 中设置了更宽的缓冲区；针对该变体构造的折会清除四根 bar，而不是一根。
#
# 其中一折的边界恰好落在交易时段末尾，下方检查会对此作相应处理。本案例研究的标签不会跨交易时段边界：`02_labels` 以
# symbol-session 为每个窗口建立键，因此一天的最后几根 bar 都没有标签。若训练期在某交易时段最后一根 bar 结束，就没有需要清除的内容，
# 也没有前向窗口会造成泄漏。断言检查的是关键性质——带标签的训练 bar 不会在第一个验证 bar 当日或之后才实现——而不是机械检查清除了固定数量的 bar。

# %%
full_timeline = (
    load_nasdaq100_bars(
        frequency=CADENCE,
        include_quotes=False,
        start_date=START_DATE,
        end_date=HOLDOUT_END,
        max_symbols=MAX_SYMBOLS,
        symbols=sorted(DECLARED_SYMBOLS),
    )
    .select("timestamp")
    .unique()
    .sort("timestamp")
)
splits = generate_cv_splits(
    full_timeline,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(s["val_end"] for s in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
grid = full_timeline["timestamp"].to_numpy()
session_ends = set(
    full_timeline.group_by(pl.col("timestamp").dt.date().alias("session"))
    .agg(pl.col("timestamp").max())["timestamp"]
    .to_list()
)
print(f"{len(splits)} folds over {len(full_timeline):,} decision bars")
for split in sorted(splits, key=lambda s: s["train_start"]):
    train_end, val_start = split["train_end"], split["val_start"]
    purged = int(((grid > np.datetime64(train_end)) & (grid < np.datetime64(val_start))).sum())
    unlabelled = train_end in session_ends
    assert purged >= 1 or unlabelled, (
        f"training ends {train_end} mid-session with no bar purged before {val_start}"
    )
    why = "training ends on a session's last bar, which carries no label" if unlabelled else ""
    print(
        f"  Fold {split['fold']} | train {split['train_start']} to {train_end} | validate "
        f"{val_start} to {split['val_end']} | {purged} bar purged{'; ' + why if why else ''}"
    )

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-bar purge is too narrow to see",
)
show_with_alt(
    fig,
    "Each fold drawn as a training span followed by a validation span, rolling forward through the sample and stopping before the holdout period begins.",
)

# %% [markdown]
# <a id="e-derived-artifacts"></a>
#
# ## E. 派生工件
#
# 本笔记本写出一个文件，供后续两个步骤读取。`setup.yaml::costs.asset_spreads_source` 指定
# `liquidity_profile.parquet`；成本模型会从中按 symbol 关联 `median_half_spread_usd`，使回测按每只股票的实测价差收费，
# 而不是使用平均值。`_build_cost_feasible_universe.py` 也会按同一列排序，以冻结 B.2 和 B.5 节使用的合格名单。

# %%
profile_path = CASE_DIR / "liquidity_profile.parquet"
liquidity_profile.write_parquet(profile_path)
print(f"Written: {profile_path.name} ({len(liquidity_profile)} symbols)")

# %% [markdown]
# <a id="f-findings-vs-setupyaml"></a>
#
# ## F. 对照 `setup.yaml` 的结论
#
# 下表将每项已声明设置与本笔记本中的依据相对应，并给出读者在自己的数据上应何时调整该设置。
#
# | 参数 | 证据 | 调整条件 |
# |---|---|---|
# | `universe.symbols` | B.2 每个决策 bar 的股票数 | 股票数少于扫描要求的任一侧持仓数 |
# | `universe.cost_feasible` | B.3 成本排序及合格名单的截断位置 | 合格股票不再位于成本排序较低端 |
# | `costs.model` | B.3 逐 symbol 实测半价差 | 单一成本水平已能适用于整个横截面，或数据供应商不再提供报价 |
# | `decision.bar_frequency` | B.4 持续性、B.5 各期限的成本覆盖率 | 更长期限覆盖成本的频率足以弥补减少的决策次数 |
# | `evaluation.n_splits` | D.1 决策 bar 数量、D.2 折边界 | 开发窗口已无法容纳这些折 |

# %%
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, screened breadth "
    f"{breadth['screened'].min()} to {breadth['screened'].max()} | costs.model "
    f"{SETUP['costs']['model']}, measured round trip median "
    f"{UNIVERSE_COST_BPS:.2f} bps against a declared floor of {FRICTION_FLOOR_BPS:.0f} bps\n"
    f"decision.bar_frequency {SETUP['decision']['bar_frequency']} | labels.primary "
    f"{PRIMARY_LABEL} | evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated "
    f"{len(splits)}, last validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 声明候选范围在每个决策 bar 上有 101 至 103 个 symbol，合格组合有 46 至 50 个；因此，在全部 9,778 个决策 bar 上，
# 都能满足最大配置要求的 40 个持仓。实测往返成本中位数为 6.16 bps，高于 `setup.yaml` 声明的 5 bps 摩擦下限；
# 因此该下限代表本候选范围成本的乐观端，而非典型情况。对 13,094 个决策 bar 生成了两折，训练数据从 2020-01-02 开始，
# 最后一折验证于 2021-06-30 结束，留出期未触及。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **有报价时，应按 symbol 测量成本。** 价差以美分计，因此按一个平均价格折算整个候选范围会误述排序两端；在日内期限上，这种误差与被测量的对象本身同量级。
# 2. **比较期限前，先用每个 symbol 自身的成本缩放价格变动。** 这样所有 symbol 的盈亏平衡点都为 1，一条曲线即可横向比较整个横截面。
# 3. **使用中点价收益，而不是成交收盘价。** 成交价会在 bid 和 offer 之间交替，因此会额外产生一段由成交方向造成的假变动。
# 4. **在单个实体内部、单个交易时段内计算面板自相关。** 跨实体合并会测到各自历史序列的连接处；跨交易时段则会测到滞后阶数没有考虑的隔夜间隔。
# 5. **统计决策 bar，而不是数据行。** 在同一时刻观察到的宽面板包含一个共同观测，而不是每个 symbol 各贡献一个。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 成本包含报价价差和单根 bar 可承接规模下的佣金，不包含市场冲击——即订单本身导致价格向不利方向移动的部分；市场冲击将在成本阶段处理。
# - 只有当中间每根 bar 都有报价时，按 bar 数计算的期限才等于其对应的实际时钟时间。若报价中断，实际实现的期限会长于标签所示。
# - 合格名单在验证期开始前的窗口上冻结，因此可用于实时交易；但这也意味着策略持有的是基于略显陈旧的流动性数据选出的名单。
#
# **下一步：** 使用同一窗口内的中点价，构造已声明期限的标签。
