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
# <a id="fx-pairs-feasibility-analysis"></a>
#
# # 外汇货币对：可行性分析
#
# 构建交易策略前，值得先问数据本身是否足以支持策略。本 notebook 只做这件事，不训练模型，也不作预测。
#
# 要检查的策略描述在 `config/setup.yaml` 中。它交易 20 个货币对，每天排序一次，买入排名靠前的货币对，卖出排名靠后的货币对。该文件声明交易哪些货币对、一天中的哪个时点作决策、假设交易成本是多少，以及如何将历史数据划分为策略设计期和测试期。本 notebook 会用数据逐项检查这些假设并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
#
# - 将永不收市的价格数据流划分为交易日，并选出每天那个在日终决策时点实际可以成交的 bar
# - 统计策略每次调整仓位时，有多少种金融工具正在报价，并将该数量与需要填充的仓位数比较
# - 当多个金融工具暴露于相同因素时，区分投资范围内的工具数量与它们承载的独立投注数
# - 从图中读取价格变动幅度超过交易成本的比例
# - 测量一天的收益有多少延续到下一天；在每个金融工具内部计算相关性，而非将整个投资范围堆叠为一个序列后统一计算
# - 检查滚动前推历史划分是否符合现有样本，并确保测试期间未被查看
#
# <a id="book-reference"></a>
#
# ## 书中参考
#
# 第 6 章第 6.2–6.6 节。本 notebook 读取 OANDA 的四小时即期 bar 和 `config/setup.yaml`，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文各节所定义的内容外，无其他前置要求。没有外汇交易经验，或不了解如何为滚动前推评估划分样本的读者，都能在这些概念首次出现处找到说明。

# %%
"""外汇货币对案例研究——可行性分析。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
START_DATE = "2011-01-01"
END_DATE = "2025-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略依赖的所有假设都在 `config/setup.yaml` 中声明；本 notebook 直接读取这些值而不重复填写，因此二者不会发生不一致。此处有四组重要设置，下文将分别检查它们所决定的内容。
#
# **历史数据如何划分**。样本从 2011 年延伸至 2025 年末。最后两年是*留出集*：设计策略期间不会查看这段历史，这样最终在此评估策略时，结果就不是对已在同一数据上调优过的选择再演练一次。本 notebook 的所有计算都使用较早的部分，即开发期；划分边界由 `holdout_start` 指定。
#
# **策略交易哪些对象。**`setup.yaml` 声明了 20 个货币对。策略会对每个货币对建立仓位——最多买入 10 个、卖出 10 个——因此每次再平衡时这 20 个货币对都必须在报价。这个最低数量 20 来自策略之后将搜索的仓位数量网格，而非另一项独立假设。
#
# **假设每笔交易的成本**。成本以*价差*区间表示，即买入和卖出某个货币对的价格之差；以美元报价的货币对使用一个区间，其余货币对使用更宽的区间。B.3 节将说明二者为何不同，并把区间转换为可与收益比较的成本。
#
# **预测什么**。预测下一个交易日的收益，另有五日和二十一日预测期的变体。以一日预测期为主，它既决定仓位变动频率，也决定训练数据与验证数据之间必须保留多大的间隔。
#
# 此处声明了两个日历，分别回答不同问题。`decision.session_calendar` 指定交易场所的日度换日时点，用于确定每根四小时 bar 属于哪个交易日；本 notebook 据此选出每天最后一根 bar。`evaluation.calendar` 则供滚动前推划分器统计训练和验证窗口。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
DECLARED_PAIRS = sorted(SETUP["universe"]["symbols"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
HORIZONS = sorted(int(n.split("_")[-1][:-1]) for n in [PRIMARY_LABEL, *SETUP["labels"]["variants"]])
PRIMARY_HORIZON = int(PRIMARY_LABEL.split("_")[-1][:-1])
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
SPREAD_BPS = SETUP["costs"]["spread_bps"]
SESSION_CALENDAR = SETUP["decision"]["session_calendar"]
PERIODS_PER_YEAR = SETUP["evaluation"]["periods_per_year"]

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {len(DECLARED_PAIRS)} currency pairs declared")
print(
    f"  Up to {BREADTH_FLOOR // 2} bought and {BREADTH_FLOOR // 2} sold at once, so all "
    f"{BREADTH_FLOOR} must be quoting on a rebalancing date to fill the book"
)
print(
    f"Assumed cost: a spread of {SPREAD_BPS['major_pairs'][0]} to {SPREAD_BPS['major_pairs'][-1]} "
    f"basis points on pairs quoted against the US dollar, and "
    f"{SPREAD_BPS['cross_pairs'][0]} to {SPREAD_BPS['cross_pairs'][-1]} on the rest, charged once "
    f"on the way in and once on the way out"
)
print(
    f"Forecast horizons: {', '.join(f'{h} day' if h == 1 else f'{h} days' for h in HORIZONS)} "
    f"ahead; the {PRIMARY_HORIZON}-day horizon is the primary one and sets how often positions "
    f"change"
)
print(
    f"Calendars: {SESSION_CALENDAR} decides which day a bar belongs to, "
    f"{SETUP['evaluation']['calendar']} counts the walk-forward windows"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 基本概念
#
# <a id="what-a-currency-pair-is"></a>
#
# ### 什么是货币对
#
# 货币对表示一种货币以另一种货币计价的价格。`EUR_USD` 表示 1 欧元可兑换多少美元；前者是**基准货币**，后者是**报价货币**，价格表示每单位基准货币对应的报价货币数量。买入该货币对意味着买入欧元并支付美元，因此每个仓位同时做多一种货币、做空另一种货币。外汇交易不像股票交易那样有现金端，这带来一个与下文有关的结果：做空货币对与反向买入是同一操作，成本也相同，无需借入任何资产。
#
# 以美元作为一侧货币的货币对称为**美元货币对**，此处共有 7 个。不含美元的货币对——例如 `EUR_JPY`、`AUD_NZD`——称为**交叉盘**。交叉盘通过组合两个美元货币对进行报价，因此银行为 `EUR_JPY` 报价时，实际上要支持两种价格，并据此收费。B.3 节会将这一成本差异量化。
#
# <a id="why-sorting-currency-pairs-is-a-strategy"></a>
#
# ### 为什么货币对排序可以构成一种策略
#
# 策略不押注任何一种单独货币的涨跌。它每天根据近期价格信息对 20 个货币对排序；`setup.yaml::mapping.entry_logic` 声明的信号包括**动量**，即货币对在滚动窗口内的变动幅度，以及**套息**，即两种货币之间的利率差，持仓过夜时可能获得或支付该利差。策略买入排名靠前的货币对，卖出排名靠后的货币对。它押注的是排序具有持续性：今天排名靠前的货币对，明天高于平均水平的可能性更大。该假设是否成立，要从第 7 章开始检验；本 notebook 只考察数据是否足以支持这种尝试。
#
# 这种策略需要足够多、且走势有一定独立性的金融工具。若对 20 个完全同涨同跌的货币对排序，本质上只是一项投注伪装成 20 项；B.2 节会测量当前投资范围更接近哪种情况。
#
# <a id="the-market-has-no-closing-bell"></a>
#
# ### 外汇市场没有收盘铃
#
# 现货货币从纽约时间周日晚上连续交易到周五晚上。市场没有交易所，也没有收盘集合竞价，因此“每日收盘”是一个约定，而非客观发生的事件：必须人为选择一个时点。`setup.yaml::decision.snapshot` 选择纽约时间下午 5 点，即银行间市场视为新起息日开始的换日时点。`decision.session_calendar` 中声明的日历实现了这一换日规则，因此下午 5 点之后产生的四小时 bar 属于下一个交易日，而非其时间戳日期所示的交易日。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本 notebook 要回答的三个问题
#
# 1. **策略交易时，整个投资范围是否都有报价**？仓位每天变化一次，而且每天都必须填满组合的多空两侧。
# 2. **典型价格变动是否大于捕捉它的成本**？每次往返交易都要跨越两次价差，而且不同货币对的价差宽度不同。
# 3. **历史数据是否足以支持公正评估**？样本要足够长，才能多次划分训练期和验证期，同时留出集保持未读状态。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 投资范围与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看投资范围
#
# 加载器返回四小时 bar。通过两个步骤，可以将它们转换为策略决策所用的日频序列。
#
# 首先，日历依据上文所述的纽约时间下午 5 点换日规则，将每根 bar 分配到某个交易日。其次，每个交易日的**决策 bar**是整个投资范围内最后出现的四小时价格时间戳。必须先在整个投资范围内取最大时间戳，而不能逐个货币对确定，这样才能让面板对应同一时点：若某货币对在该时间戳没有 bar，当日就不包含该货币对，而不会用它自己的过时价格向前填充。这也是 B.2 节统计的对象。
#
# 还有一项需要检查。每日截止时点作出的决策只能使用已经产生的价格，因此选中的 bar 应是该日预定时点前的最后一根。如果整个投资范围都缺少当天最后一根 bar，上述规则就会悄悄将快照提前几个小时，而看起来没有任何问题。日历声明了每个交易日的收盘时点，因此需要检查所选 bar 是否在收盘前一个四小时 bar 的范围内。在开始计算前，还要检查另外两项：数据中的货币对集合必须与 `setup.yaml` 中声明的集合完全一致，且需双向核对——若数据中有某个货币对但配置中没有，B.3 的成本连接会将其丢弃，却不会改变行数；此外，收盘价不得小于或等于零，因为下方每个比率都会以其为分母。

# %%
bars = load_fx_pairs(start_date=START_DATE, end_date=END_DATE)
calendar = TradingCalendar(SESSION_CALENDAR)
sessions = calendar.get_sessions(pd.DatetimeIndex(bars["timestamp"].to_pandas()))
bars = bars.with_columns(pl.Series("session", sessions.values).cast(pl.Date)).drop_nulls("session")

research = bars.filter(pl.col("session") < pl.lit(HOLDOUT_START).str.to_date())
decision_bar = research.group_by("session").agg(pl.col("timestamp").max().alias("timestamp"))
daily = research.join(decision_bar, on=["session", "timestamp"]).sort(["symbol", "session"])
returns = daily.with_columns(pl.col("close").pct_change().over("symbol").alias("ret"))

# %% [markdown]
# 日历时间表给出每个交易日声明的收盘时点；下方三项检查会同时针对该时点和刚构建的面板进行。相减前，间隔两端都会转换为自 Unix 纪元以来的秒数，因此无论 bar 时间戳是否带有时区，比较都有效。

# %%
schedule = calendar.calendar.schedule(pd.Timestamp(START_DATE), pd.Timestamp(HOLDOUT_START))
declared_close = pl.DataFrame(
    {
        "session": pd.Series(schedule.index.date),
        "close_at": schedule["market_close"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(),
    }
).with_columns(pl.col("session").cast(pl.Date))
to_close = (pl.col("close_at").dt.epoch("s") - pl.col("timestamp").dt.epoch("s")) // 60
lag_minutes = decision_bar.join(declared_close, "session", how="left").select(to_close).to_series()

loaded = set(daily["symbol"].unique().to_list())
assert loaded == set(DECLARED_PAIRS), (
    f"data and setup.yaml disagree: {loaded ^ set(DECLARED_PAIRS)}"
)
assert daily["close"].min() > 0, "a non-positive close is not a denominator"
assert lag_minutes.max() <= 240, "a decision bar sits more than one bar before the declared close"
print(
    f"{daily['symbol'].n_unique()} pairs, {len(daily):,} daily closes, "
    f"{daily['session'].min()} to {daily['session'].max()}\n"
    f"widest gap from a decision bar to the {SESSION_CALENDAR} close: {lag_minutes.max()} minutes, "
    f"the width of one bar"
)

# %% [markdown]
# 20 个交易代码需要逐个列出，而非只作概括。市场对它们的分组方式与成本模型一致，都是看美元是否为两种货币之一，因此下表也按此排序。每个货币对旁显示典型日变动幅度（以**基点**计；一个基点是 0.01%，通常用于表示如此小的数值），以及年化波动率，即日收益标准差按年度缩放后的数值，便于按熟悉的尺度比较不同货币对。
#
# 在从这个面板计算任何指标前，有两点值得注意。样本期的每个交易日每个货币对都有价格，因此没有货币对会进入或离开投资范围，也无需设置准入规则。其次，货币对并非可以互换：表中最大日变动幅度超过最小值的两倍。这首先说明，对所有 20 个货币对使用同一条成本线，将无法具体回答任何一个货币对的问题。

# %%
universe = (
    returns.group_by("symbol")
    .agg(
        pl.len().alias("days"),
        (pl.col("ret").abs().median() * 1e4).round(1).alias("median_move_bps"),
        (pl.col("ret").std() * np.sqrt(PERIODS_PER_YEAR) * 100).round(1).alias("annual_vol_pct"),
    )
    .with_columns(
        pl.col("symbol").str.split("_").list.first().alias("base"),
        pl.col("symbol").str.split("_").list.last().alias("quote"),
        pl.when(pl.col("symbol").str.contains("USD"))
        .then(pl.lit("dollar pair"))
        .otherwise(pl.lit("cross"))
        .alias("quoted_as"),
    )
    .select("quoted_as", "symbol", "base", "quote", "days", "median_move_bps", "annual_vol_pct")
    .sort(["quoted_as", "symbol"], descending=[True, False])
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width):
    display(universe)

# %% [markdown]
# <a id="b2-how-many-pairs-are-quoting-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时有多少个货币对在报价
#
# 买入 10 个货币对、卖出另外 10 个的组合，需要再平衡日期有 20 个货币对同时报价。下方实线统计每个决策 bar 上的报价数量。每个点表示至少一个货币对缺少报价的四小时 bar——这是另一种设计会采用的交易频率；图中只绘制报价不足的时点，因为大多数四小时 bar 上整个投资范围都有报价。正因这些点存在，才需要日频快照：若某些货币对在某个时间戳没有报价，该时点就无法支持整个投资范围的决策；日频规则则选取它们都有报价的那个时点。

# %%
snap = daily.group_by("session").agg(pl.col("symbol").n_unique().alias("n")).sort("session")
grid = research.group_by("timestamp").agg(pl.col("symbol").n_unique().alias("n")).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
gaps = grid.filter(pl.col("n") < BREADTH_FLOOR)
floor = dict(color=COLORS["copper"], lw=5, alpha=0.35, zorder=1)
ax.axhline(BREADTH_FLOOR, label="positions to fill on both sides", **floor)
ax.plot(snap["session"], snap["n"], color=COLORS["blue"], lw=1.4, label="decision bar", zorder=3)
ax.plot(
    gaps["timestamp"],
    gaps["n"],
    ".",
    ms=3,
    color=COLORS["neutral"],
    label="four-hour bar missing pairs",
)
ax.set_ylim(0, len(DECLARED_PAIRS) + 2)
ax.set_ylabel("Pairs quoting")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
add_message_title(
    ax,
    "Every pair quotes at the decision bar; the four-hour grid drops some",
    subtitle="Pairs with a price at each daily snapshot, and at each four-hour bar that falls short",
)
show_with_alt(
    fig,
    "Count of pairs quoting, plotted against time from 2011 to 2024. A solid band sits at "
    "the full universe for the whole history, because every daily decision bar carries "
    "every pair. Below it, scattered points mark four-hour bars that carry fewer - dense "
    "through 2011 to 2013 and again around 2019 and 2020, and rare in between.",
)

# %% [markdown]
# 20 个货币对不等于 20 个投注。它们只涉及 8 种货币，因此每种货币会同时出现在多个货币对中，下表统计了这种重复情况。欧元若相对其他货币普遍变动，所有含欧元的货币对都会随之变化；同时持有这些货币对，就相当于重复持有同一货币敞口。

# %%
legs = (
    pl.concat([universe.select(currency="base"), universe.select(currency="quote")])
    .group_by("currency")
    .agg(pl.len().alias("appears_in_pairs"))
    .sort(["appears_in_pairs", "currency"], descending=[True, False])
)
display(legs)

# %% [markdown]
# 下图将这种重叠汇总为一个数值。20 个货币对的日收益彼此相关；相关矩阵的特征值显示方差如何分布在独立方向上：少数特征值较大，意味着大部分变动来自几个共同主题；若 20 个特征值相等，则意味着序列彼此无关。**参与率** $(\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$ 用一个数概括这种分布。若货币对之间相互独立，参与率等于货币对数量；若它们的变动完全一致，参与率则为 1。因此，它表示该横截面实际包含多少个独立投注。

# %%
wide = returns.select("symbol", "session", "ret").pivot(index="session", on="symbol", values="ret")
spectrum = np.corrcoef(wide.drop("session").drop_nulls().to_numpy(), rowvar=False)
eigenvalues = np.sort(np.linalg.eigvalsh(spectrum))[::-1]
share = eigenvalues / eigenvalues.sum()
participation = float(eigenvalues.sum() ** 2 / (eigenvalues**2).sum())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
pc = np.arange(1, len(share) + 1)
ax.bar(pc, share * 100, color=COLORS["blue"], width=0.7, label="per component")
ax.plot(pc, np.cumsum(share) * 100, "o-", color=COLORS["amber"], lw=1.4, ms=3, label="cumulative")
ax.axvline(participation, color=COLORS["copper"], ls="--", lw=1.5, label="independent bets")
ax.set_xlabel("Principal component of the daily return correlation matrix")
ax.set_ylabel("Variance explained (%)")
ax.set_xticks(pc)
ax.legend(frameon=False, fontsize=8, loc="center right")
add_message_title(
    ax,
    "Shared currencies leave far fewer bets than there are pairs",
    subtitle="Variance explained by each component, with the participation ratio marked",
)
show_with_alt(
    fig,
    "Bars of the variance each principal component of the daily return correlation matrix "
    "explains, falling from about thirty percent for the first to near zero by the "
    "eighth, with a cumulative curve rising over them and flattening at one hundred "
    "percent. A dashed vertical rule marks the participation ratio at just over five, "
    "well short of the twenty pairs the matrix is built from.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返交易的成本，以及价格变动的价值
#
# 买入货币对后再卖出，会两次跨越买卖价差：买入时支付较高价格，卖出时只能按较低价格收回。`setup.yaml::costs` 将价差声明为基点区间，而非单一数值；美元货币对使用一个区间，交叉盘使用更宽的区间，原因见 A 节——交叉盘由两组美元报价组合而成，银行对两组报价都会收费。此处按每个区间的上限计费，这是较保守的假设。
#
# 这些数据没有买价和卖价，只有实际成交价，因此无法据此测量价差。回测按已声明的假设收费；`16_costs` 会用更高的成本重新运行策略，以检验结论对该假设有多敏感。由于配置只声明了两个成本水平——美元货币对一个、交叉盘一个——该投资范围的成本是两个数值，而非一条曲线，因此以数字打印而不绘图。

# %%
cost = universe.select(
    "symbol",
    pl.when(pl.col("quoted_as") == "dollar pair")
    .then(2 * SPREAD_BPS["major_pairs"][-1])
    .otherwise(2 * SPREAD_BPS["cross_pairs"][-1])
    .alias("cost_bps"),
).sort(["cost_bps", "symbol"])
COST_BPS = float(cost["cost_bps"].median())
by_class = cost.group_by("cost_bps").len().sort("cost_bps").rows()
print(
    "Assumed round trip: "
    + " | ".join(f"{n} pairs at {bps} bps" for bps, n in by_class)
    + f" | universe median {COST_BPS:.0f} bps"
)

# %% [markdown]
# 投资范围内各货币对的成本不同，因此若在原始收益上画一条统一成本线，就无法具体回答任何一个货币对的问题：足以覆盖 `EUR_USD` 成本的变动，未必能覆盖 `GBP_JPY` 的成本。因此，每个价格变动都除以对应货币对的成本，使不论实际成本是多少，盈亏平衡点都统一为 1，并可将各预测期放在同一坐标轴上。
#
# 下图是**超越曲线**，应从右向左读取：对于横轴上的每个倍数，曲线给出至少达到该幅度的价格变动比例。曲线与 1 相交的位置，表示价格变动超过交易成本的比例。它覆盖开发期的每个货币对和每一天，也就是此处的整个面板，因为 B.1 节已确认所有 20 个货币对在整个期间都有报价，无需准入筛选。
#
# 还要明确这张图不表示什么。它展示价格变动幅度的分布，不区分涨跌方向；它不是策略收益，因为这里不区分正负、不等待一个 bar 后入场，也不限制在仓位变动时点。策略能否选对方向，是第 7 章及后续章节要回答的问题；此处只判断价格变动是否大到值得尝试。

# %%
moves = (
    daily.with_columns(
        pl.col("close").pct_change(h).abs().over("symbol").alias(f"h{h}") for h in HORIZONS
    )
    .join(cost, "symbol")
    .with_columns(pl.col(f"h{h}") * 1e4 / pl.col("cost_bps") for h in HORIZONS)
)
spacing = pl.col("timestamp").diff().over("symbol") == pl.duration(hours=4)
intraday = (
    research.sort(["symbol", "timestamp"])
    .with_columns(pl.col("close").pct_change().abs().over("symbol").alias("bar"))
    .filter(spacing)
    .join(cost, "symbol")
    .with_columns(pl.col("bar") * 1e4 / pl.col("cost_bps"))
)
curves = [("four-hour bar", intraday["bar"])]
curves += [(f"{h}-day move", moves[f"h{h}"]) for h in HORIZONS]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
styles = [
    (COLORS["neutral"], "--"),
    (COLORS["blue"], "-"),
    (COLORS["amber"], "-"),
    (COLORS["copper"], "-"),
]
for (label, series), (color, style) in zip(curves, styles, strict=True):
    magnitude, fraction = exceedance_curve(series.drop_nulls().to_numpy())
    ax.plot(magnitude, fraction, color=color, ls=style, lw=1.6, label=label)
ax.axvline(1, color=COLORS["slate"], ls=":", lw=1.8, label="break-even on the round trip")
ax.set(xscale="log", xlim=(0.01, 200))
ax.set_xlabel("Absolute move as a multiple of the pair's own round trip (log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Each longer horizon puts more of the move clear of the round trip",
    subtitle="Absolute returns scaled by each pair's own assumed cost, development period",
)
show_with_alt(
    fig,
    "Four curves on a logarithmic horizontal axis, each giving the fraction of absolute "
    "moves at least as large as a given multiple of the pair's own round-trip cost. All "
    "four fall away to the right, and they are ordered by horizon throughout: the "
    "four-hour bar is lowest and the twenty-one-day move highest. At the break-even "
    "multiple of one, marked by a dotted rule, the four-hour curve has already dropped "
    "below half while the longer horizons are still near the top of the axis.",
)

# %% [markdown]
# <a id="b4-how-much-of-one-days-return-carries-into-the-next"></a>
#
# ### B.4 一天的收益有多少延续到下一天
#
# 仓位在某个日频快照时点开仓、下一个快照时点平仓，获得的是该区间内对应货币对的收益。在构建预测该收益的模型前，值得先问该货币对的近期历史已经解释了其中多少。如果昨天上涨的货币对通常会继续上涨，那么最简单的排序方法——买入昨天涨幅最大的货币对——本身就已经是一种策略；日频调仓必须快到能在这一趋势消退前采取行动。
#
# 这里测量的是**自相关**：某个货币对一天的收益与若干天后该货币对收益之间的相关性。将其按滞后天数绘制，就能看出该序列自身历史可以解释多少收益，以及这种影响消退得有多快。
#
# 自相关先在每个货币对内部计算，再对所有货币对取平均。若将 20 个货币对堆叠成一个长序列再计算相关性，也会得到一个数值，但它是错误的：每当一个货币对的历史结束、下一个货币对的历史开始时，计算过程就会把欧元兑美元与澳元兑新西兰元相关起来。阴影区表示结果在不同货币对之间的变化范围；零线周围的带状区域则表示，若某个货币对的收益与自身历史完全无关，相关系数可能达到的范围。
#
# 此处评估的是原始收益序列，而非基于多日数据构造的特征。第 7 章会将候选信号与其后续收益进行比较，第 8 章则构建信号要读取的特征。

# %%
acf = panel_acf(returns, entity_col="symbol", value_col="ret", max_lags=max(HORIZONS))
acf = acf.filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
band, spread = dict(alpha=0.3, zorder=1), dict(alpha=0.15, zorder=2)
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    label="range expected from no information",
    **band,
)
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    label="10th to 90th percentile across pairs",
    **spread,
)
ax.bar(
    acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=3, label="average across pairs"
)
ax.set(xlim=(0.4, max(HORIZONS) + 0.6), ylim=(-0.06, 0.06))
ax.set_xticks(range(1, max(HORIZONS) + 1, 2))
ax.set_xlabel("Days between the two returns")
ax.set_ylabel("Autocorrelation of the daily return")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
add_message_title(
    ax,
    "A pair's own past return accounts for almost none of its next one",
    subtitle="Averaged within each pair",
)
show_with_alt(
    fig,
    "Bars of the average within-pair autocorrelation of daily returns at lags one to "
    "twenty-one. Every bar is small and they alternate in sign with no run of one "
    "direction, and all of them sit inside the shaded band the chart marks as the range "
    "expected from no information. A wider shaded band behind them gives the tenth to "
    "ninetieth percentile across pairs, and it too straddles zero at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 用两个数概括 B.3 的图。第一个是一个再平衡区间内绝对价格变动的中位数除以往返成本中位数，表示典型变动幅度比典型成本大多少。第二个是价格变动超过各自货币对成本的比例，也就是超越曲线与盈亏平衡线的交点。旁边也报告四小时 bar 的相同比例，因为 C.1 节要比较这两者。
#
# 这两个数都不能说明策略能否盈利。它们对待下跌和上涨的方式完全相同，也没有判断策略仓位会处于哪一侧。它们能够排除的只是最直接的失败情形：典型变动幅度小于捕捉该变动所需的成本。

# %%
primary = f"h{PRIMARY_HORIZON}"
cleared = moves.drop_nulls(primary)
median_move_bps = float((cleared[primary] * cleared["cost_bps"]).median())
clears_cost = float((cleared[primary] > 1).mean())
clears_intraday = float((intraday["bar"].drop_nulls() > 1).mean())
print(
    f"Round trip {cost['cost_bps'].min()} to {cost['cost_bps'].max()} bps across pairs, median "
    f"{COST_BPS:.0f} bps\n"
    f"Median absolute {PRIMARY_HORIZON}-day move {median_move_bps:.1f} bps, "
    f"{median_move_bps / COST_BPS:.1f}x the median round trip\n"
    f"Share of moves larger than their own pair's round trip {clears_cost:.3f} at one day, "
    f"{clears_intraday:.3f} at the four-hour bar"
)

# %% [markdown] tags=["results"]
# 假设往返成本为：7 个美元货币对 6 bps，13 个交叉盘 16 bps，中位数为 16 bps。日绝对变动中位数为 31.3 bps，是该成本中位数的 2.0 倍；一日变动中有 0.776 超过其货币对各自承担的成本。四小时 bar 的该比例降至 0.461。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上文各节给出证据。本节将这些证据与 `setup.yaml` 中记录的选择对应起来，并说明每项选择的依据。
#
# <a id="c1-how-often-to-rebalance"></a>
#
# ### C.1 再平衡频率
#
# `setup.yaml::decision.cadence` 在日频快照上对货币对排序，并在下一根 bar 开盘时交易。与更快的方案相比，B.3 节支持采用这一频率：四小时价格变动超过往返成本的比例约为一半，而一日变动超过成本的比例高得多；因此，更短的间隔会为更小的变动支付相同成本。B.2 节从另一面支持这一选择：四小时网格会漏掉日频快照中仍有报价的货币对；若在部分投资范围未产生报价的 bar 上排序，实际排名的就只是有报价的子集。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么情况会推翻此设计
#
# 可行性研究只有在存在某些结果会阻止继续推进时才有用。有三种结果可能会推翻此设计；每一种都应在其证据所在处测量，而非在此处测量。
#
# 本 notebook 能发现的一种情况是成本问题：若典型价格变动小于捕捉它所需的往返成本，按该排序交易所付出的成本就会超过试图捕捉的变动幅度。B.5 节给出了这一测量；第 18 章则会依据回测实际执行的交易重新测量，而非依据原始价格变动。
#
# 另外两种是策略表现，而非数据属性。第 7 章会检验这种排序与之后各预测期的收益是否存在任何关系。若排序结果完全来自对美元整体做多或做空，那么这并非横截面策略，而是借 20 个货币代码包装对单一货币的方向性押注；`12_model_analysis` 会测量模型所读取的信息中有多少来自这一单一暴露。
#
# <a id="c3-what-the-strategy-does-with-the-ordering"></a>
#
# ### C.3 策略如何使用排序结果
#
# `setup.yaml::mapping.class` 同时持有多空两侧：买入排序靠前的货币对，卖出排序靠后的货币对。A 节解释了为何这种做法在外汇中成本较低、在股票中则成本较高——货币对本身就是相对价格，因此卖出的一侧无需借券，成本与买入侧相同。同时持有多空两侧，也意味着对排序覆盖的每个货币对都建立仓位，从而使用 B.2 节测得的全部横截面宽度。
#
# 每个仓位获得等额资金。若按风险优化权重，就会将货币对共同变动情况的估计纳入结果，无法再把排序本身的贡献与该估计区分开。第 17 章会在固定排序的情况下比较其他权重配置方案。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估有多少样本可用
#
# 四小时 bar 面板看起来很大，但每天只调整一次仓位的策略，不能把每一行都当作独立机会。策略实际消耗的是决策日期。日历给出开发期内的交易日数量；将它与实际观测的日期数以及完整面板应包含的货币对/交易日数量进行比较，就能判断是否有数据缺失。

# %%
expected = calendar.trading_days_between(pd.Timestamp(START_DATE), pd.Timestamp(HOLDOUT_START))
print(
    f"Calendar trading days {expected:,} | observed {daily['session'].n_unique():,} "
    f"| pair-days {len(daily):,} of {expected * len(DECLARED_PAIRS):,}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 交叉验证折
#
# 模型在一段历史上拟合，再在随后的一段历史上评估；然后窗口向前推进，重复这一过程。每个“拟合后评估”的组合称为一个**折**；这种评估方式称为**滚动前推**，因为数据划分始终沿时间前进方向进行。
#
# 有一项细节决定评估是否可靠。预测的是一天后的收益，因此训练区间最后一天的训练行，其标签会使用区间结束之后的价格。若紧接着的第二天就开始验证，模型评分时所用数据的一部分已经在训练标签中出现过。解决办法是在训练与验证之间留出至少一个预测期宽度的间隔，这称为**清除**。间隔宽度取自 `setup.yaml` 中的 `labels.buffer`。两个较长预测期变体会在 `labels.variant_buffers` 中分别声明更宽的间隔——`fwd_ret_5d` 为 5 天，`fwd_ret_21d` 为 21 天——所有生成折的阶段都会针对当前训练标签解析对应间隔。因此，下方时间轴展示的是主标签的设计，并非三个标签共用的设计。
#
# 划分器接收整个样本，包括留出集，并依据 `evaluation.holdout_start` 自行应用留出边界；后续所有阶段也采用相同方式。它只接收交易日，不接收价格，因此留出集内容不会进入上方任何计算结果。
#
# `generate_cv_splits` 按时间顺序为折编号，因此 fold 0 最早，编号最大的折是留出集之前的最后一折。图中按时间从早到晚绘制，并用相应编号标注，所以编号随日期递增；后续阶段也会打印相同编号。下方三个断言检查图本身无法证明的内容：相对于以年计的训练区间，一天的清除间隔太窄，无法在图上看清，只有从时间轴计数才能确认其符合标签预测期。另外两个断言会核对折数是否与 `setup.yaml` 一致，以及验证窗口是否都在留出集开始前结束。随后，图会直接绘制划分器返回的边界，而非重新计算，从而确保图与实际折划分一致。

# %%
timeline = bars.select(pl.col("session").alias("timestamp")).unique().sort("timestamp")
splits = generate_cv_splits(
    timeline,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)

grid = timeline["timestamp"].to_numpy()
purge_gaps = {
    int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
    for s in splits
}
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {PRIMARY_HORIZON}, "a purge gap is not the primary label horizon"
print(
    f"{len(splits)} folds | purge gap {min(purge_gaps)} trading day at every boundary, from "
    f"labels.buffer {LABEL_BUFFER} against the {PRIMARY_HORIZON}-day primary horizon | last "
    f"validation ends {pd.Timestamp(last_val).date()}, the holdout opens {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Trading day")
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-day purge is too narrow to see",
)
show_with_alt(
    fig,
    "One horizontal bar per walk-forward fold, each a long training stretch running "
    "straight into a shorter validation stretch. The bars step up and to the right from "
    "fold seven at the bottom of the history to fold zero at the top, so the lowest fold "
    "number is the most recent window. A shaded region on the right marks the holdout, "
    "and no bar reaches into it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本 notebook 向下游交付什么
#
# 不交付任何内容。投资范围固定在 `setup.yaml::universe.symbols` 中声明，本 notebook 和之后需要该列表的阶段都会从此处读取。B.1 节已确认所有已声明货币对在样本期的每个交易日都有报价，因此后续 notebook 无需按准入表进行筛选。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置说明了什么
#
# 每项设置一行：列出其依据，以及使用自有数据的读者在什么条件下应作出不同选择。
#
# | 设置 | 证据 | 何时应作不同选择 |
# |---|---|---|
# | `universe.symbols` | B.2：每个决策日期有报价的货币对数量及其承载的独立投注数 | 某个货币对在日频快照时停止报价，或独立投注数进一步减少 |
# | `decision.cadence` | B.2：快照时点的报价覆盖情况；B.3：价格变动幅度与成本的比较 | 更短间隔下，覆盖整个投资范围的网格开始出现足以覆盖往返成本的价格变动 |
# | `costs.spread_bps` | B.3：对两组货币对分别按其声明区间的上限计费 | 根据报价估计出的价差超出声明区间 |
# | `evaluation.n_splits` | D.1：可用交易日；D.2：折边界 | 这些折不再适合开发期长度 |

# %%
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, pairs quoting per decision date "
    f"{snap['n'].min()} to {snap['n'].max()}, short of {BREADTH_FLOOR} on "
    f"{snap.filter(pl.col('n') < BREADTH_FLOOR).height} of {len(snap)} dates, independent bets "
    f"{participation:.1f}\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL} | "
    f"costs.spread_bps per crossing, dollar pairs {SPREAD_BPS['major_pairs']}, crosses "
    f"{SPREAD_BPS['cross_pairs']}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {pd.Timestamp(last_val).date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 20 个货币对在全部 3,355 个决策日均有报价，因此始终可以填满组合；但相关谱显示独立投注数为 5.3，约为名义数量的四分之一。共生成 8 个折，最后一个验证窗口于 2023-12-28 结束。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在策略作出决策的时点统计投资范围，并使用同一时点的价格**。若回退到每个工具自身的最后一根 bar，就会用过时价格填补缺失值，面板也就不再代表同一个时点。
# 2. **统计独立投注数，而非工具数量**。当投资范围中的多个成员暴露于相同因素时，相关谱的参与率才代表组合实际获得的横截面宽度，且可能远小于工具数量。
# 3. **比较不同预测期前，先按每个工具自身的成本缩放价格变动**。这样同一坐标轴就能同时回答所有工具中有多少变动超过其交易成本。
# 4. **先在每个工具内部计算面板自相关，再取平均**。把工具堆叠成一个序列，会测量它们拼接处的关系。
# 5. **依据日历而非仅依据数据推导决策时点**。若数据不完整，直接取最后观测到的 bar 会悄悄移动快照；将其与声明的收盘时点核对，才能将问题识别为错误，而非误当成有效数字。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 价差是一个假设，而非实测值：这些数据记录的是实际成交价格，而非报价；因此，若某货币对的实际价差超出声明范围，此处无法发现。
# - 本案例研究的任何阶段都没有为隔夜持仓支付或收取的掉期点定价，因此此处报告的所有成本仅为跨越买卖价差的成本，不包含持仓成本。若利率差对持仓不利，某货币对承担的成本会高于此处计入的任何成本。
# - 这 20 个货币对是依据它们当前的流动性选出的，本 notebook 内没有任何规则能消除这一名单本身的偏差。
#
# **下一步**：基于此开发期数据构建已声明预测期的标签。
