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
# <a id="sp-500-equity--option-analytics-feasibility-analysis"></a>
#
# # 标普 500 股票与期权分析：可行性分析
#
# 在构建交易策略前，值得先问数据是否足以支持它。本 notebook 只做这件事：不拟合任何模型，也不作预测。
#
# 要检查的策略见 `config/setup.yaml`。它每周按一个从上市期权读取的数值对标普 500 成分股排序，并买入排名靠前的股票。策略持有股票，从不持有期权：期权市场提供判断，股票市场才是建仓的地方。该文件说明策略可以持有哪些股票、每周哪一天作出决策、假设交易成本是多少，以及如何将历史划分为策略设计期和测试期。本 notebook 会逐项用数据检查这些假设并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
#
# - 从期权曲面汇总中读取隐含波动率，并在用该列计算任何内容前，查明数据集如何记录计算失败
# - 用策略成本模型敏感的属性描述数百只股票构成的投资范围，而非只统计成员数量
# - 说明股票期权报价数为何按月周期波动，原因来自到期日历，而非策略本身
# - 说明按股报价与按百分比报价的收费为何代表对摩擦成本的不同假设，而非同一收费的两种单位
# - 测量仓位实际开仓价与平仓价之间的价格变动，并从一张图中读出变动超过交易成本的比例
# - 测量一个横跨股票的排序到下一决策日还保留多少：计算两个排序之间的相关性，而非单只股票历史内部的相关性
# - 检查滚动前推划分是否符合现有历史长度，并确保测试期未被查看
#
# <a id="book-reference"></a>
#
# ## 书中参考
#
# 第 6 章第 6.2–6.6 节。本 notebook 读取每日隐含波动率曲面汇总、每日股票价格和 `config/setup.yaml`，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文各节所定义的内容外，无其他前置要求。没有期权交易经验的读者可以在这些概念首次使用处找到期权合约、期权价格和隐含波动率的说明。

# %%
"""标普 500 股票与期权分析——可行性分析。"""

import datetime as dt

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.feasibility import (
    cross_sectional_persistence,
    exceedance_curve,
    fold_timeline,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略依赖的所有假设都在 `config/setup.yaml` 中声明；本 notebook 读取这些值而不重复填写，因此两处不会发生不一致。此处有四组重要设置，下文各节会分别检验它们所决定的内容。
#
# **历史数据如何划分**。样本从 2017 年初延续至 2021 年末。最后一年是*留出集*：设计策略时不会查看这段历史，因此最终在此评估策略时，结果不是对已在同一数据上调优过的选择再演练一次。本 notebook 的所有计算都使用较早的部分，即开发期；划分边界由 `evaluation.holdout_start` 指定。
#
# **策略按什么排序，以及持有什么**。排序依据期权曲面汇总中的一列，即 A 节定义的 30 日平值隐含波动率；`features.surface` 记录了该数值取自哪些合约。只有在某个日期存在该数值的股票才能参与排序，而并非每个日期都有。从排序结果中，策略持有排名靠前的股票，最多持有 `backtest.sweep.top_k_grid` 只；因此该数量是投资范围在决策日必须超过的下限，B.2 节会按此核算。
#
# **假设每笔交易的成本**。`costs.model` 声明了百分比成本模式：以基点计收一次往返费用，对每只股票都相同，无论其每股价格是多少。一个基点为 0.01%。搜索同时保留按股计费模式，其中费用为佣金加以美分报价的半价差，换算出的费用百分比随股价而变。B.3 节会测量这两种模式在该投资范围内相差多大。
#
# **预测什么，以及如何评估**。`labels.primary` 指定策略试图用来给股票排序的前向股票收益；`labels.horizons` 列出设计所考虑的所有持有期。由于一个决策日开仓的仓位到下一个决策日仍未平仓，滚动前推划分必须在训练与验证之间留出由 `labels.buffer` 指定的间隔，D 节会读取该值。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
BUFFER_SESSIONS = int(LABEL_BUFFER.rstrip("D"))
HORIZONS = sorted({int(h.rstrip("D")) for h in SETUP["labels"]["horizons"].values()})
PRIMARY_HORIZON = int(SETUP["labels"]["horizons"][PRIMARY_LABEL].rstrip("D"))
BREADTH_FLOOR = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
COST_BPS = SETUP["costs"]["round_trip_cost_bps"]
PER_SHARE = SETUP["costs"]["per_share"]
HALF_SPREADS = SETUP["backtest"]["sweep"]["cost_grid_half_spread_usd"]
ATM_IV = "iv_30_atm"
# 下方各条序列都在单个证券内部计算，与 02_labels 和 03_financial_features 一致。
SECURITY = "sec_id"
DTE_LOW, DTE_HIGH = SETUP["features"]["surface"]["dte_buckets"]["30d"]
IV_LAG = int(SETUP["decision"]["iv_feature_lag"].split("_")[0])
IV_STALE = SETUP["features"]["windows"]["iv_forward_fill"]
CALENDAR = TradingCalendar(SETUP["evaluation"]["calendar"])
SESSIONS = CALENDAR.trading_days_between(START_DATE, HOLDOUT_START)
# 持续性按决策日期而非交易时段衡量，因此排序与策略下一次作出的决策相比较。两个月的决策日期足以看出其趋于平坦。
PERSISTENCE_WEEKS = 8

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(
    f"Ranked on: {ATM_IV}, the at-the-money implied volatility of contracts maturing in "
    f"{DTE_LOW} to {DTE_HIGH} days, read {IV_LAG} session late and carried at most {IV_STALE}"
)
print(
    f"Universe: {SETUP['universe']['n_assets']} constituents under "
    f"{SETUP['universe']['eligibility_rule']}, of which the strategy holds up to {BREADTH_FLOOR}"
)
print(
    f"Assumed cost: {SETUP['costs']['model']} regime, {COST_BPS} bps a round trip, against a "
    f"per-share companion of {PER_SHARE} commission plus a half-spread from "
    f"{min(HALF_SPREADS)} to {max(HALF_SPREADS)} dollars"
)
print(
    f"Prediction: {PRIMARY_LABEL}, over horizons of {HORIZONS} sessions, decided at the "
    f"{SETUP['decision']['snapshot']} snapshot and executed at the "
    f"{SETUP['decision']['execution_delay']}"
)
print(
    f"Walk-forward: {SETUP['evaluation']['n_splits']} folds on the "
    f"{SETUP['evaluation']['calendar']} calendar, with {BUFFER_SESSIONS} sessions of separation "
    f"between training and validation"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 概览
#
# <a id="what-the-option-market-is-being-asked"></a>
#
# ### 期权市场提供的是什么信息
#
# 期权是以股票为标的的合约。**看涨期权（call）**赋予持有人在固定日期——**到期日**——之前按固定价格买入股票的权利；该固定价格称为**行权价**。**看跌期权（put）**则赋予持有人在相同条件下卖出股票的权利。持有人为这项权利支付的金额称为**权利金**。行权价最接近当前股价的合约称为**平值期权**。
#
# 合约价值最主要取决于市场预期股票在到期前会波动多大。因此，成交权利金隐含了一个价格变动幅度，按统计学中常见的方式报价：收益率的年化标准差。这个数值就是**隐含波动率**。它不是交易所发布的价格，而是通过求解得到：找出能使定价模型给出与该合约实际成交权利金相符结果的波动率。对于成交很少或买卖报价交叉的合约，求解可能失败；数据供应商会记录失败，而不是删掉该行。B.1 节会处理这种情况。
#
# <a id="the-one-number-this-strategy-reads"></a>
#
# ### 策略读取的一个数值
#
# 任一时点，一只股票都有数百份上市合约，行权价和到期日各不相同；因此，若策略每天需要每只股票对应一个数值，就必须明确选取哪一项。`features.surface` 的规定是：选出在声明的日数范围内到期的合约，分别取最接近平值的看涨期权和看跌期权，并对二者的隐含波动率取平均。`materialize_options.py` 会为整个市场统一计算一次，并写出本 notebook 加载的每日曲面汇总。因此，只有当某只股票在该到期窗口内存在上市合约时，它在该日期才有数值；这取决于期权上市日历，而非股票本身。B.2 节讨论其对投资范围的影响。
#
# <a id="what-the-strategy-does-with-it"></a>
#
# ### 策略如何使用这个数值
#
# 策略按该数值对股票排序，以等权方式买入排名靠前的股票，并持有至下一次每周决策。策略从不持有期权。以下内容都受两项后果影响：所有成本都是普通股票交易成本，按股价收取，而非按权利金收取的期权成本；也无需对冲，因为股票仓位对股价的敞口就是该仓位本身，而非其附带效应。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本 notebook 要回答的三个问题
#
# 1. **策略执行时，投资范围是否存在**？每周作出一次决策，而且只有期权市场提供了数值的股票才能参与排序；因此，在每个决策日都必须有足够多的股票带有该数值，才能填满组合。
# 2. **股价的典型变动是否大于交易成本**？声明的百分比成本对每只股票一视同仁；按股收费则不会如此，而该投资范围的股价从几美元到一千多美元不等。
# 3. **历史数据是否足以支持公正评估**？历史必须足以多次划分训练期和验证期，同时留出集保持未查看；训练期开仓的仓位也不能在验证期内才实现结果，因此二者之间还须留有足够宽的间隔。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 投资范围与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看投资范围
#
# 加载两个文件：期权曲面汇总，每只股票每个交易时段一行；以及每日股票价格。
#
# 隐含波动率的一项属性决定了它应如何使用。A 节所述求解未收敛时，数据供应商会用负数记录失败，而不是留空；跨期限计算差值或比率时也会继承这个负数。负的年化标准差不是有意义的量，而且比缺失值更糟：删除缺失值的操作会保留它；排序时，它会因求解失败而将该股票排在最末，而不是因为期权便宜。`load_sp500_options_surface` 会把这些占位值及由其派生的所有曲面指标都转为缺失值，使本 notebook 和后续各阶段看到同一数据。下方会报告没有数值的“股票-交易时段”数量；断言则检验加载器要保证的不变量。
#
# 另一项断言检查汇总中每只股票每个交易时段至多一行，因为重复行会使该股票在面板所有均值计算中的权重翻倍。
#
# 下方所有序列都在**证券**层面计算，使用的是 `sec_id`，而非股票代码。公司合并或分拆后，股票代码可能重新分配；即使证券本身不变，代码也可能更改。因此，若窗口按股票代码界定，要么会把已终止公司的隐含波动率带入其继任公司，要么会在代码更名时将仍存续公司的历史截成两段。`02_labels` 和 `03_financial_features` 都因此按 `sec_id` 界定每个窗口；本 notebook 会测量它们将据此构建的数据。下方打印的两个计数展示了这一区分的影响：股票代码数，以及其背后证券的数量。

# %%
surface = load_sp500_options_surface(start_date=START_DATE, end_date=END_DATE)
bars = load_sp500_daily_bars(start_date=START_DATE, end_date=END_DATE)
development = pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date()
quotes = bars.filter(development).select(
    "timestamp", "symbol", "sec_id", "open", "close", "adj_factor"
)
summary = surface.filter(development)

assert not summary.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock carries more than one surface row on a session"
)
assert summary.select((pl.col(ATM_IV).drop_nulls() > 0).all()).item(), (
    "an implied volatility that is present is not positive"
)

solved = summary.select("timestamp", "symbol", ATM_IV).drop_nulls(ATM_IV)
panel = solved.join(quotes, ["timestamp", "symbol"]).sort([SECURITY, "timestamp"])
print(
    f"{panel['symbol'].n_unique()} tickers standing for {panel[SECURITY].n_unique()} securities, "
    f"{len(panel):,} stock-sessions over "
    f"{panel['timestamp'].n_unique():,} sessions, {panel['timestamp'].min()} to "
    f"{panel['timestamp'].max()}\n"
    f"{summary[ATM_IV].null_count():,} of {len(summary):,} surface rows carry no implied "
    f"volatility, whether unquoted or unsolved"
)

# %% [markdown]
# 六百个股票代码只是一份清单，并不能描述投资范围。此处按股价分组，因为 B.3 节讨论的是：以美分/股报价的费用与按交易额百分比报价的费用，会对这一投资范围产生不同排序；造成差异的正是股价。下表按每股 50、100 和 250 美元划分投资范围，并报告各组的特征。
#
# 有三点值得从中读出。整个投资范围的股价跨度接近三个数量级，因此固定的每股费用在价格区间两端代表截然不同的假设。隐含波动率并不随股价排序：股价最低和最高的两组波动率都最大，因此基于股价的成本模型不会暗中按股票的波动幅度筛选。并且，没有任何一组在该时期超过约一半的交易时段有报价；B.2 节会讨论这种上市周期。

# %%
PRICE_CUTS = [50, 100, 250]
band = pl.col("price")
label = pl.when(band < PRICE_CUTS[0]).then(pl.lit(f"under {PRICE_CUTS[0]}"))
for low, high in zip(PRICE_CUTS, PRICE_CUTS[1:], strict=False):
    label = label.when(band < high).then(pl.lit(f"{low} to {high}"))
label = label.otherwise(pl.lit(f"{PRICE_CUTS[-1]} and over"))

n_sessions = quotes["timestamp"].n_unique()
by_security = panel.group_by(SECURITY).agg(
    pl.col("close").median().alias("price"),
    (pl.col(ATM_IV) * 100).median().alias("implied_vol"),
    pl.len().alias("stock_sessions"),
)
groups = (
    by_security.with_columns(label.alias("share_price"))
    .group_by("share_price")
    .agg(
        pl.len().alias("stocks"),
        pl.col("price").median().round(0).alias("median_price"),
        pl.col("implied_vol").median().round(1).alias("median_implied_vol_pct"),
        (pl.col("stock_sessions").median() / n_sessions * 100).round(0).alias("pct_of_sessions"),
        pl.col("stock_sessions").sum().alias("stock_sessions"),
    )
    .sort("median_price")
)
with pl.Config(tbl_rows=groups.height, tbl_cols=groups.width):
    display(groups)
print(
    f"Share price across the universe {by_security['price'].min():.2f} to "
    f"{by_security['price'].max():.2f}, over {n_sessions:,} sessions"
)

# %% [markdown]
# <a id="b2-how-many-stocks-can-be-ranked-when-the-strategy-decides"></a>
#
# ### B.2 策略决策时有多少只股票可参与排序
#
# `setup.yaml::decision.cadence` 规定每周最后一个收盘时点作出决策，因此必须在该时点检查投资范围。按设计假设的延迟计算股票在该日期是否可用：曲面汇总描述的是其标注日期的收盘情况，要到下一个交易时段才会读取；`03_financial_features` 还会在短暂缺口内向前填充数值。因此下方计数会先应用该滞后和容忍间隔。二者都以交易时段计数，而汇总会跳过某只股票没有曲面点的时段，所以要先将面板对齐到交易日历，再应用这两项设置。若按行数计算滞后，一个月前的数值也会被当成仅滞后一个交易时段。
#
# 可用股票数会波动，原因是期权上市日历，而非股票本身。所有可交易期权的美国股票都有**月度**到期日，每月一个，落在第三周的第三个星期五；若当天是市场假日，则提前至前一个交易时段。流动性较高的股票通常还会在其他星期五设置**周度**到期日。只有某只股票存在到期日落在期限窗口内的合约时，它才会进入该时段的汇总。因此，月度到期日在窗口内的时段，整个投资范围都符合条件；其余时段只有有周度合约的股票符合条件。图中据此区分决策日期；它考察的是数值标注所在的时段，而非决策日期，因为二者相差一个交易时段，结论也不同。
#
# 期限窗口宽 11 个日历日，而月度到期日每月出现一次，因此同一时间至多只有一个月度到期日落在窗口内；断言会检验这一点。

# %%
sessions = bars["timestamp"].unique().sort().to_list()
last_session = max(s for s in sessions if s < dt.date.fromisoformat(HOLDOUT_START))


def _monthly_expirations(first: dt.date, last: dt.date) -> set[dt.date]:
    """第三周到期日；若遇市场假日，则提前到前一个交易时段。"""
    trading = set(sessions)
    dates, day = set(), first
    while day <= last:
        if day.weekday() == 4 and 15 <= day.day <= 21:
            expiry = day
            while expiry not in trading and expiry <= last_session:
                expiry -= dt.timedelta(days=1)
            dates.add(expiry)
        day += dt.timedelta(days=1)
    return dates


monthlies = _monthly_expirations(
    dt.date.fromisoformat(START_DATE), last_session + dt.timedelta(days=DTE_HIGH)
)
in_window = {
    day
    for day in sessions
    if any(day + dt.timedelta(days=k) in monthlies for k in range(DTE_LOW, DTE_HIGH + 1))
}
# 决策时读取的数值标注于 IV_LAG 个交易时段之前，因此上市情况应按该标注时段判断，而非按决策日期；标记也会随数值一并向前填充。
listings = (
    pl.DataFrame({"timestamp": sessions})
    .sort("timestamp")
    .with_columns(pl.col("timestamp").is_in(in_window).shift(IV_LAG).alias("monthly_in_window"))
    .drop_nulls("monthly_in_window")
)
assert len({(d.year, d.month) for d in monthlies}) == len(monthlies), (
    "two monthly expirations fall in the same month"
)


# %% [markdown]
# 只有在某只股票存在期权曲面点时，汇总才会为其保留一行，因此它不是完整网格：股票的记录可能跳过整周。`iv_feature_lag` 和 `iv_forward_fill` 都以交易时段声明，因此要先将面板放到交易时段网格上，再应用任一设置。若直接按现有行移位，就会把一个可能已过期一个月的数值当成只滞后一个交易时段；五个交易时段的容忍间隔也会被用在五行上，而这些行可能跨越远多于五个交易时段。
#
# 网格由股票 bar 中每个**证券**实际交易的时段构成；`03_financial_features::on_session_grid` 也会将曲面重索引到这一网格。这样构建可避免滞后和前向填充值跨越股票代码易主：二者均在 `sec_id` 内应用，因此已终止证券的最后一个隐含波动率报价不会被带到后来使用该代码的公司。

# %%
grid = quotes.select("timestamp", "symbol", SECURITY).join(
    summary.select("timestamp", "symbol", ATM_IV), on=["timestamp", "symbol"], how="left"
)
rankable = (
    grid.sort([SECURITY, "timestamp"])
    .with_columns(pl.col(ATM_IV).shift(IV_LAG).forward_fill(limit=IV_STALE).over(SECURITY))
    .drop_nulls(ATM_IV)
)
decisions = rankable.group_by(pl.col("timestamp").dt.truncate("1w")).agg(
    pl.col("timestamp").max().alias("decision_date")
)
entries = rankable.join(decisions, left_on="timestamp", right_on="decision_date").join(
    listings, on="timestamp"
)
# 月度到期日是否落在期限窗口内是日期属性，而非股票属性；因此，两组是两类决策日期，而非同一计数的两个部分。
breadth = (
    entries.group_by("timestamp")
    .agg(
        pl.col(SECURITY).n_unique().alias("n_stocks"),
        pl.col("monthly_in_window").first(),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n_stocks"], color=COLORS["silver_muted"], lw=0.6, zorder=1)
for monthly, color, name in (
    (False, COLORS["blue"], "only weekly expirations in the window"),
    (True, COLORS["amber"], "a monthly expiration in the window"),
):
    group = breadth.filter(pl.col("monthly_in_window") == monthly)
    ax.scatter(group["timestamp"], group["n_stocks"], s=9, color=color, label=name, zorder=2)
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="stocks the book has to fill"
)
ax.set_ylim(0, SETUP["universe"]["n_assets"])
ax.set_ylabel("Stocks that can be ranked")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
add_message_title(
    ax,
    "The universe doubles on the dates a monthly expiration is in reach",
    subtitle="Stocks with a lagged implied volatility and a share price, at each weekly decision",
)
show_with_alt(
    fig,
    "Scatter of the number of stocks that can be ranked at each weekly decision date from 2017 "
    "to the end of 2020, on an axis running to the declared universe of 633. The points fall "
    "into two separate bands with nothing between them. Dates with a monthly expiration inside "
    "the maturity window sit in a flat band just above five hundred stocks for the whole sample. "
    "Dates carrying only weekly expirations sit in a lower band that starts near 210 in 2017, "
    "steps up to about 260 early in 2018 and drifts back to about 250 by the end of 2020. A thin "
    "grey line joins the points in date order and runs vertically between the two bands wherever "
    "consecutive decision dates fall on opposite sides of the monthly cycle. The dashed rule "
    "marking the twenty positions the book has to fill lies along the bottom of the chart, far "
    "below every point in either band.",
)

# %% [markdown]
# 可用广度从未接近下限，因此它不是限制该策略的因素。数量波动改变的是*哪些*股票能参与排序。在可用范围较窄的日期，横截面约为整个投资范围的一半，消失的也是流动性较低的一半；因此，跨决策日期取平均的统计量实际上是在对两个不同的投资范围取平均。向前填充的容忍间隔无法弥合这一缺口，因为狭窄区间的持续时间更长。
#
# <a id="b3-what-a-trade-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 每笔交易的成本，以及价格变动的价值
#
# `setup.yaml::costs.model` 声明了百分比成本模式：按基点收取一次往返费用，对所有股票一视同仁。搜索同时保留按股计费模式，费用为佣金加以美分报价的半价差，因此换算出的费用百分比取决于股价；同样一美分占低价股价格的比例远高于其占高价股价格的比例。
#
# 下方曲线以百分比模式的单位展示按股收费模式的成本，每只股票对应一个点，并按股价排序。色带覆盖声明的半价差网格，从只收佣金的最低档到最高档。水平线表示百分比模式对同一股票收取的费用。这里使用名义报价，而非拆股和分红调整后的价格：佣金按股票实际成交时的价格收取。

# %%
prices = (
    quotes.join(panel.select(SECURITY).unique(), on=SECURITY)
    .with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("close") * pl.col("adj_factor")).alias("adjusted"),
    )
    .sort([SECURITY, "timestamp"])
)
cost = (
    prices.group_by(SECURITY)
    .agg(pl.col("close").median().alias("price"))
    .with_columns(
        (2 * (min(HALF_SPREADS) + PER_SHARE) / pl.col("price") * 1e4).alias("cheapest"),
        (2 * (max(HALF_SPREADS) + PER_SHARE) / pl.col("price") * 1e4).alias("dearest"),
    )
    .sort("price", descending=True)
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
rank = np.arange(len(cost))
ax.fill_between(rank, cost["cheapest"], cost["dearest"], color=COLORS["blue"], alpha=0.25)
ax.plot(rank, cost["cheapest"], color=COLORS["blue"], lw=1.2, label="commission only")
ax.plot(rank, cost["dearest"], color=COLORS["amber"], lw=1.2, label="widest declared half-spread")
ax.axhline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared percentage cost")
ax.set_yscale("log")
ax.set_xlabel("Stocks, ordered from the highest share price to the lowest")
ax.set_ylabel("Round-trip cost (bps of the share price, log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
add_message_title(
    ax,
    "A per-share charge costs low-priced stocks orders of magnitude more",
    subtitle="Declared commission and half-spread over each stock's median quoted price",
)
show_with_alt(
    fig,
    "Two rising curves on a logarithmic vertical axis, one stock per horizontal position, "
    "ordered from the highest share price on the left to the lowest on the right, with the band "
    "between them shaded. The lower curve is the commission-only cost: it starts near four "
    "hundredths of a basis point, climbs steeply over the first few stocks, then rises gently "
    "across the middle of the universe and turns up sharply among the last twenty or so, ending "
    "around thirty. The upper curve is the widest declared half-spread and has the same shape "
    "about a factor of thirty higher, starting near one basis point and ending just above six "
    "hundred. The dashed horizontal rule at the declared thirteen basis points is crossed by the "
    "upper curve about a sixth of the way along and by the lower curve only among the last few "
    "stocks, so the shaded band straddles the rule across most of the universe.",
)

# %% [markdown]
# 色带与水平线相交，而非始终位于其一侧，因此在股价跨度如此大的投资范围内，没有一个以美分表示的固定数值能复现百分比模式。这就是为何以百分比模式为主、将按股模式作为对照：二者代表对摩擦成本的不同假设，第 18 章会同时扫描两种模式，而不在此作选择。
#
# 与该成本相对照的是策略持仓期间经历的价格变动。它按仓位实际开仓和平仓的两个价格衡量，这两个价格由 `decision` 声明，也是 `02_labels` 构建所有标签所依据的价格：决策后的下一个交易时段以复权开盘价买入，$h$ 个交易时段后以复权收盘价卖出。决策日收盘比策略能触及的第一个价格早一个交易时段，因此若从决策日收盘计算变动，会把读取数据到实际行动之间的隔夜跳空计入；当时仓位尚未开仓。
#
# 计入的价格变动受三项条件约束。价格已按拆股和分红调整，因此公司行动不会作为价格变动计入。每个窗口都限定在同一个证券身份内，因此股票代码在两家公司间易主也不会造成串接。此外，窗口必须按照市场自身的交易时段网格完整计算，而非按证券行数计算，因为某只股票若停牌两周，前后两行之间就跨越了缺口；此时 $h$ 行并不等于 $h$ 个交易时段。窗口仅在策略能够对其排序的“股票-交易时段”样本上计算，因为问题针对的就是这一总体：策略当天无法持有的股票，其变动不是策略错失的机会。开发期最后几个交易时段不计算窗口，因为这些窗口会在留出集内才结束。
#
# 图中是**超越曲线**，应从右向左读：横轴上的每个变动幅度对应的纵轴值，表示幅度至少达到该值的价格变动比例。曲线与成本线的交点就是变动幅度大于交易成本的比例。但它完全忽略方向，因此展示的是股价变动距离的分布，而非策略会获得的收益。排序能否选中上涨的股票，是第 7 章及后续内容要回答的问题。

# %%
# 交易时段网格采用市场日历，因此 `h` 计数的是交易时段，而不是剩余行数。
grid_sessions = pl.DataFrame({"timestamp": sessions}).sort("timestamp").with_row_index("session")
held = prices.join(grid_sessions, on="timestamp").sort([SECURITY, "session"])
entry = pl.col("adj_open").shift(-1).over(SECURITY)
returns = (
    held.with_columns(
        *[
            pl.when(
                (pl.col("session").shift(-h).over(SECURITY) - pl.col("session") == h) & (entry > 0)
            )
            .then((pl.col("adjusted").shift(-h).over(SECURITY) / entry - 1).abs() * 1e4)
            .alias(f"h{h}")
            for h in HORIZONS
        ]
    )
    .join(rankable.select("timestamp", SECURITY), ["timestamp", SECURITY])
    .sort([SECURITY, "session"])
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    magnitude, fraction = exceedance_curve(returns[f"h{h}"].drop_nulls().to_numpy())
    ax.plot(magnitude, fraction, color=color, lw=1.6, label=f"{h}-session move")
ax.axvline(COST_BPS, color=COLORS["copper"], ls="--", lw=1.5, label="declared round trip")
ax.set_xscale("log")
ax.set_xlim(1, 20_000)
ax.set_xlabel("Absolute move (bps, log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Moves at both horizons clear the declared round trip almost always",
    subtitle="Exceedance of absolute returns on the sessions that can be ranked",
)
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic horizontal axis of absolute move size in basis "
    "points, the axis running from one to twenty thousand. Each gives the fraction of moves at "
    "least as large as the magnitude beneath it, so both start flat at one on the left, fall "
    "away through the hundreds, and reach zero a little past a thousand. The ten-session curve "
    "lies above the five-session one throughout, meaning larger moves at every magnitude. The "
    "dashed vertical rule at the declared thirteen basis point round trip sits far to the left "
    "of where either curve begins to fall, so both are still close to one where they cross it.",
)

# %% [markdown]
# <a id="b4-how-much-of-the-ranking-is-left-at-the-next-decision"></a>
#
# ### B.4 到下一次决策时，排序还保留多少
#
# 每周重新排序所引发的交易只有在数据于某个决策日给出的信息到下一个决策日仍有意义时才值得。`mapping.entry_logic` 作用于股票在横截面中的*位置*，而非其隐含波动率水平；二者并非一回事：所有股票的波动率可以同时上升，而它们之间的排序仍保持不变。因此需要衡量的是排序。
#
# 该测量先在某个决策日建立排序，再在若干个决策日后重新建立排序，并对两个日期都出现的股票计算这两个排序间的相关性。将结果按间隔周数绘图，就能看到排序保留了多少，以及其余部分被替换的速度。
#
# 采用这种算法而非计算每只股票自身历史与自身的相关性，原因见 B.2 节。单只股票内部的相关性要求该股票报价连续；而这里在可用范围较窄的日期，汇总中缺少超过三分之二的股票。因此，前一种算法只会回答始终有报价的少数股票的情况，并丢弃受上市周期实际影响的其他股票。比较两个排序则使用两个日期都出现的股票，不会永久排除任何成员。阴影区域表示不同日期对之间结果的变化幅度；零线附近的带状区域表示对于这么多只股票，两个互不相关的排序可能产生多大的相关性。

# %%
persistence = cross_sectional_persistence(
    entries,
    time_col="timestamp",
    entity_col=SECURITY,
    value_col=ATM_IV,
    max_lags=PERSISTENCE_WEEKS,
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.axhspan(
    -persistence["band"][0],
    persistence["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=1,
    label="range expected from unrelated orderings",
)
ax.fill_between(
    persistence["lag"],
    persistence["rho_p10"],
    persistence["rho_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    zorder=2,
    label="10th to 90th percentile across pairs of dates",
)
ax.plot(
    persistence["lag"],
    persistence["rho"],
    color=COLORS["blue"],
    lw=1.6,
    marker="o",
    ms=4,
    zorder=3,
    label="average across pairs of dates",
)
ax.set_ylim(0, 1.02)
ax.set_xticks(persistence["lag"].to_list())
ax.set_xlabel("Decision dates between the two rankings")
ax.set_ylabel("Correlation between the two orderings")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
add_message_title(
    ax,
    "Most of the ranking is still there a week later",
    subtitle="Correlation of the implied volatility ordering between decision dates",
)
show_with_alt(
    fig,
    "Line with markers showing the correlation between two implied volatility orderings against "
    "the number of decision dates separating them, from one to eight, on a vertical axis from "
    "zero to one. It starts a little above nine tenths at one week, falls fastest over the first "
    "four weeks, and then flattens near three quarters for the rest of the axis. A shaded band "
    "gives the tenth to ninetieth percentile across pairs of dates; it is barely visible at one "
    "week and widens with the lag, spanning roughly 0.68 to 0.83 by eight. A second shaded band "
    "along the bottom of the axis, reaching about 0.11, is the range expected between unrelated "
    "orderings of this many stocks, and the curve stays far above it at every lag.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 三个数值概括了 B.3 和 B.4 两节图表所示的内容。第一个数值是主要预测期内绝对变动的中位数，以声明的往返成本为单位，表示典型变动是典型成本的多少倍。第二个是变动幅度大于该往返成本的比例，即超越曲线与成本线交点处的比例。第三个是排序到下一个决策日仍保留的程度。
#
# 这些数值都不能说明策略会盈利。股价上涨或下跌，变动幅度都会以相同方式计数；多头仓位会受益于前者、受损于后者。它们能排除的是设计一开始就无法成立的情形：典型价格变动小于建仓成本。

# %%
primary = f"h{PRIMARY_HORIZON}"
median_move, above_cost = (
    returns.drop_nulls(primary)
    .select(pl.col(primary).median(), (pl.col(primary) > COST_BPS).mean().alias("share"))
    .row(0)
)
one_week = persistence.filter(pl.col("lag") == 1)["rho"][0]
print(
    f"Median {PRIMARY_HORIZON}-session move {median_move:.0f} bps, {median_move / COST_BPS:.0f}x "
    f"the declared {COST_BPS} bps round trip, and {above_cost:.3f} of moves are larger than it\n"
    f"Priced per share instead, the same round trip runs from {cost['cheapest'].min():.2f} bps on "
    f"the most expensive stock to {cost['dearest'].max():.0f} bps on the cheapest\n"
    f"The ranking correlates {one_week:.2f} with itself one decision date later, "
    f"{persistence['rho'][-1]:.2f} after {PERSISTENCE_WEEKS}"
)

# %% [markdown] tags=["results"]
# 五个交易时段绝对变动的中位数为 209 个基点，是声明的 13 个基点往返成本的 16 倍；变动幅度超过该成本的比例为 0.965。若改按股收费，同一往返成本在股价最高的股票上为 0.04 个基点，在最便宜的股票上为 619 个基点。隐含波动率排序在一个决策日后与自身的相关性为 0.92，八个决策日后为 0.75。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述各节提供证据。本节将这些证据与 `setup.yaml` 中记录的选择对应起来，并说明每项选择的依据。
#
# <a id="c1-when-to-decide-and-when-to-trade"></a>
#
# ### C.1 决策时点与交易时点
#
# `setup.yaml::decision.snapshot` 在星期五收盘时读取数据，`decision.execution_delay` 则将成交安排在下一个星期一开盘。与此处相邻的卖出期权案例不同，本策略交易股票；股票有开盘集合竞价，因此星期五收盘时作出的决策能触及的第一个价格是星期一开盘价，而非另一个收盘价。`decision.iv_feature_lag` 是同一逻辑的另一部分：曲面汇总描述的是其标注日期的收盘数据，且不会提前发布，因此排序使用前一个交易时段的数值，不能读取决策时尚不存在的数据。
#
# B.4 节的结果支持每周而非每日行动。一周后大部分排序仍然保留，因此每日再平衡会为几乎没变的横截面再次支付价差；但数周内也有足够多的排序发生变化，所以每月再平衡就会依据过时排序行动。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 什么结果会让我们退回修改设计
#
# 可行性研究只有在某种结果足以叫停方案时才有用。这里有三种这样的结果；每一种都在证据能够支持的位置测量，而不是都放在本节测量。
#
# 本 notebook 能够得到的一种叫停结果是成本不成立：如果股价的典型变动不大于一次往返交易成本，那么任何排序都无法弥补这一点。B.5 节给出了这项测量；第 18 章会针对回测实际下单的交易重复测量，并同时扫描两种成本模式，而非预先假定其中一种。
#
# 另外两种属于策略结果，而非数据属性；在当前阶段，两者都无法确定。第 7 章会检验该排序与之后收益之间是否存在任何关系。
#
# 本案例特有的问题是：期权市场的判断是否比免费的股价历史包含更多价值？后续各阶段无法回答这个问题。从第 11 章开始，每个模型都同时使用期权特征列和价格特征列拟合；因此这些阶段报告的是，在模型同时获得两类特征时各列贡献多少，而不是同一个模型只使用价格特征列会得到什么结果。要区分二者，需要另外拟合一个剔除期权特征列的模型，但本案例没有任何 notebook 做这项比较；[`13_model_analysis`](13_model_analysis.ipynb) 比较本案例的模型族，也在自身的重要性排序处记录了同一限制。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排序
#
# `setup.yaml::mapping.class` 以等权方式做多排序靠前的股票。只做多可以避免在以信号为研究对象的示例中引入借券和券源摩擦；等权则避免在正在检验的优化之外再叠加第二层优化。第 17 章会在这一基线上比较不同的仓位配置方法。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 评估可用的样本量
#
# “股票-交易时段”面板看起来很大，但每周决策一次的策略不能把每一行都当成独立机会。策略实际使用的是决策日期；B.4 节说明，即使这些日期的价值也低于其数量所暗示的程度：相邻两周对同一批股票的排序几乎相同，因此并非独立抽样。

# %%
print(
    f"Trading sessions {SESSIONS} | decision dates {len(breadth):,} | stocks per decision date "
    f"{breadth['n_stocks'].min()} to {breadth['n_stocks'].max()}, median "
    f"{breadth['n_stocks'].median():.0f}\n"
    f"Below the {BREADTH_FLOOR} the book needs on "
    f"{breadth.filter(pl.col('n_stocks') < BREADTH_FLOOR).height} of {len(breadth)} decision dates"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 交叉验证折
#
# 模型在一段历史数据上拟合，并在其后的另一段数据上评估；随后两段窗口向前推进，重复这一过程。每个“拟合后评估”的组合称为一个**折**；这种评估方式称为**滚动前推**，因为数据划分始终沿时间前进。
#
# 有一项细节决定评估是否公正。训练区块末尾附近开仓的仓位，会用该区块结束之后的价格标注；因此，若紧接训练期的时段开始验证，模型评分所用的结果就有一部分已在训练期间被看到。解决方法是在二者之间留出至少等于结果实现所需时间的间隔，这称为**清除（purging）**。间隔宽度由 `labels.buffer` 指定，`generate_cv_splits` 按 `evaluation.calendar` 指定的交易日历，以交易时段计数。
#
# 分割器接收的是该面板包含的交易时段：至少有一只股票在这些日期同时存在已求解的隐含波动率和股价。后续各阶段也基于这一时间轴构造折，因为它们读取的标签文件是在相同日期写入的；由于前向收益需要使用之后的交易时段，标签文件会比样本末尾早一个预测期停止。分割器按时间顺序为折编号，因此折 0 较早，折 1 结束于留出集边界。图按时间从早到晚绘制，并以相同编号标注，因此编号随日期递增；后续各阶段打印的编号也都相同。图直接绘制分割器返回的边界，而不重新计算。
#
# 相对于以年计的训练区块，清除间隔很窄，因此只有沿交易时段时间轴计数，才能确认它的宽度是否符合缓冲区声明。三项断言分别检查间隔、折数，以及没有验证窗口延伸到留出集。

# %%
splits = generate_cv_splits(
    panel.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=SETUP["labels"]["horizons"][PRIMARY_LABEL],
    date_col="timestamp",
)

grid = np.sort(panel["timestamp"].unique().to_numpy())
purge_gaps = {
    int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
    for s in splits
}
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
assert purge_gaps == {BUFFER_SESSIONS}, "a purge gap is not the declared label buffer"
print(
    f"{len(splits)} folds | purge gap {min(purge_gaps)} sessions at every boundary, from "
    f"labels.buffer {LABEL_BUFFER} | last validation ends {last_val.date()}, before the holdout "
    f"opens on {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Session")
add_message_title(
    ax,
    "Both folds roll forward and end before the holdout opens",
    subtitle="Boundaries as generate_cv_splits returned them; the purge gap separates each pair",
)
show_with_alt(
    fig,
    "Timeline with one row per walk-forward fold, drawn earliest first and labelled with the "
    "fold number the splitter assigned, so the labels count down. Each row carries a two-year "
    "training bar followed by a one-year validation bar. Fold 1 trains from the start of 2017 "
    "to the end of 2018 and validates through 2019; fold 0 trains from the start of 2018 to the "
    "end of 2019 and validates through 2020, each shifted one year later than the row above it. "
    "The ten sessions of purging between each pair are too narrow to separate the bars at this "
    "scale. A shaded holdout region covers 2021 and neither fold's bars reach it.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本 notebook 向后续阶段交接什么
#
# 无。正如 B.2 节所示，成员资格由期权上市情况本身决定，因此没有供后续阶段筛选的资格表；`03_financial_features` 会在相同窗口内调用同一对加载器，重新构建相同的投资范围。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 证据对各项设置的说明
#
# 每项设置各占一行：列出其依据，以及读者使用自己的数据时应在什么条件下作出不同选择。
#
# | 设置 | 依据 | 应在何种情况下作不同选择 |
# |---|---|---|
# | `universe.n_assets` | B.2：每个决策日可参与排序的股票数 | 决策日可用股票数接近组合必须填满的持仓数 |
# | `decision.cadence` | B.3：价格变动分布；B.4：排序能维持多久 | 排序在一周内就被替换，或价格变动不再超过往返成本 |
# | `costs.model` | B.3：按股费用带与固定百分比费用线的比较 | 出现逐股实测价差；此时按股模式就应成为主要口径，而非对照 |
# | `evaluation.n_splits` | D.1：决策日期；D.2：折边界 | 折数已不足以在留出集之前容纳开发期 |

# %%
thin = breadth.filter(pl.col("n_stocks") < BREADTH_FLOOR)
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, {panel[SECURITY].n_unique()} securities "
    f"quoted a solved implied volatility, {breadth['n_stocks'].min()} to "
    f"{breadth['n_stocks'].max()} of them per decision date, below the {BREADTH_FLOOR} the book "
    f"needs on {thin.height} of {len(breadth)} dates\n"
    f"decision.cadence {SETUP['decision']['cadence']} | decision.execution_delay "
    f"{SETUP['decision']['execution_delay']} | labels.primary {PRIMARY_LABEL} | labels.buffer "
    f"{LABEL_BUFFER}\n"
    f"costs.model {SETUP['costs']['model']} at {COST_BPS} bps; the same round trip charged per "
    f"share spans {cost['cheapest'].min():.2f} to {cost['dearest'].max():.0f} bps across the "
    f"universe\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 开发期内，599 个证券共使用 609 个股票代码，且都有已求解的隐含波动率；每个决策日可参与排序的证券数在 213 至 503 之间，而声明的投资范围为 633 个，20 个持仓从未接近无法填满。声明的 13 个基点往返成本，若改为按股收费，相当于 0.04 至 619 个基点。生成了两个折，最后一个验证期于 2020-12-23 结束，每个边界都清除 10 个交易时段。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **占位符不是测量值**。若供应商用哨兵值表示某项计算失败，排序会照样使用它，因为它是一个数值，而且删除缺失值也不会将它去掉；在用一列计算任何内容前，应先查明文件如何记录失败，并在加载器中统一处理，使所有读取方看到同一种表示。
# 2. **在策略行动的日期统计投资范围**。若成员资格由上市日历而非流动性规则决定，股票数会因策略无法控制的原因周期性变化；对所有交易时段取平均会掩盖这种变化。
# 3. **按实际收费单位表达成本**。按股收费与按交易额百分比收费代表不同的摩擦成本假设；面对股价跨度达三个数量级的投资范围，两者给出的排序会截然不同。
# 4. **衡量策略实际作用对象的持续性**。对排序策略而言，要衡量的是实体间的排序，而非单只股票内部的水平；比较两个排序可以保留进出投资范围的实体，而单只实体的历史相关性做不到这一点。
# 5. **按拆股和分红调整价格，并始终限定在同一证券身份内**，以免公司行动作为价格变动进入收益分布。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 开发期为四年。由于排序缓慢衰减，独立观测数少于决策日期数量所暗示的程度。
# - 此处成本采用声明的佣金和半价差。市场冲击需要结合仓位规模表达，将在成本阶段纳入。
# - B.3 节的价格变动没有方向，且未作条件筛选。这里没有说明排序是否能选出上涨的股票；第 7 章及后续内容会衡量这一点。
# - 隐含波动率取自到期日落在期限窗口内的合约，而非固定期限；因此，到期日变化时，衡量序列也会随之变化，而不仅反映其要测量的波动率。
#
# **下一步**：基于该开发期数据，按已声明的预测期构建标签。
