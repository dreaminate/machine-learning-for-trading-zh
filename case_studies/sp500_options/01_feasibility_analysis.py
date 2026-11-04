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
# <a id="sp-500-options-feasibility-analysis"></a>
#
# # 标普 500 期权：可行性分析
#
# 在构建交易策略之前，值得先问数据是否足以支撑它。
# 本 notebook 就检验这一点，不做其他事情：既不拟合模型，也不作预测。
#
# 待检验的策略在 `config/setup.yaml` 中描述。它每周会在数百只标普 500 成分股上卖出一组期权；每个收盘时点对冲该头寸的股价敞口，并持有至约一个月后期权到期。该文件说明交易哪些股票、每周哪天采取行动、假设的交易成本是多少，以及如何将历史划分为策略设计期和测试期。本 notebook 会逐项将这些假设与数据核对，并报告发现。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
#
# - 将相同执行价、到期日的看涨期权与看跌期权配成一个头寸，并从每份合约每个交易日收盘时只有一条报价的期权链中读取其价格
# - 用头寸收益所依据的单位（期权权利金的一部分）表示交易成本，并理解为什么以股价为基准衡量同一成本会以不同方式排列股票池
# - 统计策略每次交易时有多少股票在目标到期期限上有期权可用，并与组合需要填满的持仓数比较
# - 从一张图中读出价格变动幅度超过其交易成本的比例
# - 衡量隐含波动率与已实现波动率之间的差距能持续多久；在每只股票内部计算相关性，而不是把数百只股票首尾拼成一个序列后计算
# - 检查 walk-forward 划分是否能容纳可用历史、同时不读取测试期，并考虑到持仓结果要到其期权到期时才可知
#
# <a id="book-reference"></a>
#
# ## 书中参考
#
# 第 6 章，第 6.2–6.6 节。本 notebook 读取每日跨式组合面板、构造它的期权链、每日股价、每日隐含波动率摘要和 `config/setup.yaml`，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文各节中的定义外，没有其他前置要求。未交易过期权的读者，可在这些概念首次出现处查看对期权、权利金、隐含波动率和对冲的解释。

# %%
"""标普 500 期权案例研究：可行性分析。"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.sp500_options._straddle_moves import straddle_premium_moves
from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import (
    load_sp500_daily_bars,
    load_sp500_options_straddles,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
)
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略所依据的所有内容都在 `config/setup.yaml` 中声明；本 notebook 读取这些值而不重复定义，因此两者不会出现不一致。此处有四组重要设置，每组都决定下文检验的一项内容。
#
# **历史如何划分。** 样本从 2017 年初延伸至 2021 年底。最后一年是*留出期*：设计策略时不查看这段历史，以便最终在此评估时，结果不是基于同一数据调整过的选择的复演。本 notebook 中的所有计算都使用更早的部分，即开发期；`holdout_start` 标记分界点。
#
# **策略交易什么。** 不是固定的股票代码列表。任何标普 500 成分股只要在 `features.target_dte` 指定的到期期限上、于 A 节所述的期权组合有报价，就能在其报价日进入可用股票池。策略只在其中成本最低的五分之一内进行排名并交易——`backtest.sweep.htm_cost_cascade.liquid_quantile`——并持有排名靠前的股票，最多 `top_k` 只。因此，要填满组合，交易日上必须有 `top_k` 五倍数量的股票报价；B.2 节统计这一数量。
#
# **假设的交易成本。** 报价之间的价差，即头寸可以卖出的价格与买回价格之间的差额；在 `costs.components.option_spread` 中以权利金占比表示，而非采用股票成本模型的单位。由于头寸持有至期权到期，不会被买回，因此只跨过这道价差一次而不是两次；`htm_cost_cascade.cost_fractions` 扫描交易者实际承担这一次跨价差成本的比例。B.3 节衡量该价差，B.5 节将其与价格变动比较。
#
# **预测对象。** 头寸从开仓日到期权到期日之间获得的收益，即 `labels.primary` 命名的变量。
# 头寸每周开立，因此前一笔尚未结束时就会开始新一笔；
# 下方设置同时给出每周步长和设计假设的持有期。`labels.buffer` 是 walk-forward 划分必须留下的间隔，以处理到期权到期才可知的结果；D 节会读取它。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = SETUP["labels"]["buffer"]
BUFFER_DAYS = int(LABEL_BUFFER.rstrip("D"))
# 缓冲期的计数单位。`ret_to_expiry` 在其自身合约到期时才确定结果；这是日历时间，并由 `setup.yaml` 在 `labels.buffer_unit` 中声明。其他案例研究的标签都按交易时段网格计数，因此采用 `sessions` 默认值。仅凭期限长度无法判断单位，所以下方不作推断。
BUFFER_UNIT = resolve_label_buffer_unit(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
BUFFER_NOUN = "sessions" if BUFFER_UNIT == "sessions" else "calendar days"
CASCADE = SETUP["backtest"]["sweep"]["htm_cost_cascade"]
TOP_K = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BREADTH_FLOOR = int(np.ceil(TOP_K / CASCADE["liquid_quantile"]))
# 最便宜一档假设交易者承担报价半价差的该比例；持有至到期只跨越一条腿而非两条，因此这一档成本就是往返价差一半的该比例。
ENTRY_COST_SHARE = min(CASCADE["cost_fractions"]) / 2
TARGET_DTE = SETUP["features"]["target_dte"]
VRP_WINDOW = SETUP["features"]["windows"]["vrp_reference"]
HORIZONS = sorted(
    {SETUP["labels"]["rebalance_step"][PRIMARY_LABEL], SETUP["decision"]["holding_period_days"]}
)
SESSIONS = TradingCalendar(SETUP["evaluation"]["calendar"]).trading_days_between(
    START_DATE, HOLDOUT_START
)

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: every S&P 500 constituent quoting a {TARGET_DTE}-day option combination that day")
print(
    f"  Ranked inside the cheapest {CASCADE['liquid_quantile']:.0%} of a date, {TOP_K} positions "
    f"held, so at least {BREADTH_FLOOR} must be quoting for that book to be filled"
)
print(
    f"Assumed cost: {SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][0]} "
    f"to {SETUP['costs']['components']['option_spread']['estimate_pct_of_premium'][-1]} percent of "
    f"the premium per crossing, of which the cascade charges "
    f"{', '.join(f'{f:.0%}' for f in CASCADE['cost_fractions'])} in turn"
)
print(
    f"Prediction: {PRIMARY_LABEL}, the return from entry to expiration; positions opened every "
    f"{SETUP['labels']['rebalance_step'][PRIMARY_LABEL]} sessions and assumed held for "
    f"{SETUP['decision']['holding_period_days']}"
)
print(
    f"Walk-forward: {SETUP['evaluation']['n_splits']} folds on the {SETUP['evaluation']['calendar']}"
    f" calendar, with {BUFFER_DAYS} {BUFFER_NOUN} of separation for an outcome known at expiration"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 背景介绍
#
# <a id="what-a-straddle-is"></a>
#
# ### 什么是跨式组合
#
# 期权是一份关于股票的合约。**看涨期权**（call）赋予持有人在固定日期、即**到期日**（expiration）之前，以固定价格、即**执行价**（strike）买入股票的权利；**看跌期权**（put）则赋予以相同条件卖出股票的权利。持有人为此权利支付的金额称为**权利金**（premium）。**跨式组合**（straddle）由同一只股票、相同执行价和到期日的一份看涨期权与一份看跌期权构成，并作为一个头寸处理：其价格为两份权利金之和。**平值**（at the money）表示执行价最接近当前股价；此时跨式组合对方向的判断最少。
#
# 买入平值跨式组合的一方，若股票到期时大幅偏离执行价（无论向上还是向下）即可获利；若到期时接近执行价，则损失权利金。卖出跨式组合则站在相反一侧：起初收取权利金，并按股票变动幅度赔付相应金额。本策略会同时在数百只股票上卖出跨式组合。
#
# <a id="what-the-seller-is-paid-for"></a>
#
# ### 卖方获得报酬的依据
#
# 跨式组合的价值取决于市场预期股票到期前会有多大幅度的波动，因此其交易价格隐含了一个变动幅度，并按统计学惯用方式表示——收益的年化标准差。这个数值就是**隐含波动率**。股票随后实际发生的变动，用其日收益按同样方式衡量，就是**已实现波动率**。在股票市场中，前者平均而言一直高于后者；两者之差称为**方差风险溢价**。若跨式组合卖方正确判断了这一差值，就能保留两者之差；按各股票自身差值的大小排序，就形成横截面策略。
#
# 两件事会阻隔波动率差距转化为收益。第一是方向。股价偏离执行价时，跨式组合不再是对称的押注，而会开始表现得像股票头寸；**delta** 衡量股价每变动 1 美元时头寸价值的变化。持有相应数量的股票头寸可将其抵消，这称为 **delta 对冲**；`setup.yaml::hedging_protocol` 在每个收盘时点执行该对冲。对冲后留下的是波动率差距，而非股价方向。第二是成本，B.3 节讨论这一点。
#
# <a id="why-the-premium-is-the-denominator"></a>
#
# ### 为什么以权利金为分母
#
# 股票头寸的收益以股价为基准衡量，交易它的成本相当于几十或几百美元中的几美分。卖出跨式组合的收益则来自权利金，而权利金只占股价的几个百分点；买卖价差也按同一权利金报价。因此，同样几美分的费用对跨式组合来说远比对股票头寸沉重。基于这个原因，本 notebook 中的所有成本都表示为权利金的一部分；B.1 节并列展示两种单位，使后续分析依赖该度量之前就能看出差异。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本 notebook 要回答的三个问题
#
# 1. **策略交易时股票池是否存在？** 头寸每周开立；只有当上市期权到期日在期限窗口内时，股票才符合条件，因此这些交易日上必须有足够多的股票符合条件，才能填满组合。
# 2. **权利金的典型变动是否值得其交易成本？** 卖出跨式组合会跨越买卖价差；持有至期权到期决定该价差被跨越一次还是两次。
# 3. **历史数据是否足以诚实评估？** 需要足以多次划分训练期和验证期，并保持留出期未被触及，还要留出空间处理直到期权到期才可知的结果。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 股票池与成本可行性
#
# <a id="b1-load-the-data-and-look-at-the-universe"></a>
#
# ### B.1 加载数据并查看股票池
#
# 加载器返回跨式组合面板：每行对应一只股票在某个交易日上的记录，此时有一个上市到期日落入目标期限窗口；行中包含共同执行价和到期日上最接近平值的看涨和看跌期权、二者合计价格，以及合并买价与合并卖价之间的价差。
#
# 在任何计算前会检查四项属性。两条腿具有相同执行价和到期日，因此构成跨式组合而非两个不相关的合约。组合价格大于零，因为下文的每个比率都以它为分母。面板中每只股票每个交易日最多有一个跨式组合，因为第二个组合会使该股票在面板各项平均值中的权重翻倍。合并价格和合并价差各自都等于两条腿相应数值之和；B.3 节的每项成本数值都基于这项计算。
#
# 最后一项并不能推出第一项：即使两条腿配错，求和仍然是求和；只有执行价和到期日检查能区分真正的跨式组合与恰好被加在一起的一份看涨期权和一份看跌期权。

# %%
straddles = load_sp500_options_straddles(start_date=START_DATE, end_date=END_DATE)
research = straddles.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).str.to_date())
legs = research.select(
    (pl.col("instr_mid") - pl.col("call_mid") - pl.col("put_mid")).abs().max().alias("mid"),
    (
        pl.col("instr_spread")
        - (pl.col("call_ask") - pl.col("call_bid"))
        - (pl.col("put_ask") - pl.col("put_bid"))
    )
    .abs()
    .max()
    .alias("spread"),
)

# 用 `ne_missing` 而非 `!=`。在 Polars 中与 null 比较会得到 null，而 `filter` 会丢弃结果为 null 的谓词；因此，若跨式组合缺少执行价或到期日，它会因为 `!=` 的比较结果为 null 而通过检查，并非因为两条腿已正确配对。`ne_missing` 将任一侧的 null 视为差异，这正是断言要确认不存在的不匹配情况。
unpaired = research.filter(
    pl.col("put_strike").ne_missing(pl.col("strike"))
    | pl.col("put_expiration").ne_missing(pl.col("expiration"))
)
assert len(unpaired) == 0, "a straddle's legs do not share a strike and an expiration"
assert research["instr_mid"].min() > 0, "a straddle mid is not a usable denominator"
assert not research.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock carries more than one straddle on a session"
)
assert legs["mid"][0] < 1e-9 and legs["spread"][0] < 1e-9, (
    "a straddle price or spread is not the sum of its two legs"
)

timeline = research.select("timestamp").unique().sort("timestamp").with_row_index("s")
print(
    f"{research['symbol'].n_unique()} stocks, {len(research):,} straddle-days over "
    f"{len(timeline):,} sessions, {timeline['timestamp'][0]} to {timeline['timestamp'][-1]}\n"
    f"maturity at entry {research['instr_dte'].min()} to {research['instr_dte'].max()} calendar "
    f"days, against the {TARGET_DTE} days features.target_dte asks for"
)

# %% [markdown]
# 六百个股票代码只是名单，不足以描述股票池。期权市场会按股票的预期变动幅度对其分组，因为权利金正是为这一预期变动定价；因此下表按每只股票自身隐含波动率中位数将股票池分成四个数量相等的组，并报告其跨式组合成本。
#
# 两列用不同单位表达同一内容，二者的差异正是本案例研究关注的原因。以权利金占比表示的往返成本，反映头寸为获取收益而要放弃多少；以股价**基点**表示的往返成本——一个基点是百分之一的百分之一——则是股票成本模型会收取的尺度。沿第一列往下看，四组几乎无法区分；沿第二列看，波动率最高组的成本接近最平静组的两倍。权利金会随波动率增长，价差也同步扩大，因此以股价为基准报价的成本模型会按股票波动率而非交易成本高低来排列股票池。

# %%
by_symbol = research.group_by("symbol").agg(
    pl.col("iv_atm").median().alias("implied_vol"),
    (pl.col("instr_pct_of_S") * 100).median().alias("premium_pct_of_share"),
    (pl.col("instr_rel_spread") * 100).median().alias("round_trip_pct_of_premium"),
    (pl.col("instr_spread") / pl.col("underlying_price") * 1e4).median().alias("round_trip_bps"),
    pl.len().alias("straddle_days"),
)
groups = (
    by_symbol.with_columns(
        ((pl.col("implied_vol").rank("ordinal") - 1) * 4 // pl.len()).alias("group")
    )
    .group_by("group")
    .agg(
        pl.len().alias("stocks"),
        (pl.col("implied_vol") * 100).min().round(0).alias("implied_vol_from_pct"),
        (pl.col("implied_vol") * 100).max().round(0).alias("implied_vol_to_pct"),
        pl.col("premium_pct_of_share").median().round(1),
        pl.col("round_trip_pct_of_premium").median().round(1),
        pl.col("round_trip_bps").median().round(0),
        pl.col("straddle_days").sum(),
    )
    .sort("group")
    .drop("group")
)
with pl.Config(tbl_rows=groups.height, tbl_cols=groups.width):
    display(groups)

# %% [markdown]
# <a id="b2-how-many-stocks-carry-a-straddle-when-the-strategy-trades"></a>
#
# ### B.2 策略交易时有多少股票提供跨式组合
#
# `setup.yaml::decision.entry_cadence` 将开仓时间设为每周最后一个交易时段，因此必须在该时点观察股票池。股票只有在该日有一个上市到期日落入目标期限窗口时才符合条件；符合条件的股票每周都会变化，原因在期权上市安排，而非策略本身。
#
# 所有有期权上市的美国股票都有**月度**到期日，每月第三周一次——第三个星期五；若该日为市场假日，则为此前一个交易时段。流动性较好的股票还会在其他大多数星期五增加**每周**到期日。因此，当某周的到期窗口包含月度到期日时，整个股票池都符合条件；其他周只有挂牌了每周到期日的股票符合条件。图中据此拆分股票数量，并将组合所需的股票数画在同图上。该下限为持仓数的五倍，因为排名只在当日最便宜的五分之一股票中进行，而非在所有有报价的股票中进行。
#
# 断言表达划分所依据的假设：每月第三周只有一个到期日，因此落入该窗口的到期日就是月度到期日，其他所有到期日则为每周到期日。

# %%
decisions = research.group_by(pl.col("timestamp").dt.truncate("1w")).agg(
    pl.col("timestamp").max().alias("decision_date")
)
monthly = ((pl.col("expiration").dt.day() - 1) // 7 + 1) == 3
entries = research.join(decisions, left_on="timestamp", right_on="decision_date").with_columns(
    monthly.alias("monthly_expiry")
)
third_week = research.filter(monthly).select("expiration").unique()
assert third_week.height == third_week.select(pl.col("expiration").dt.truncate("1mo")).n_unique(), (
    "more than one expiration falls in the third week of a month"
)
breadth = (
    entries.group_by("timestamp")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.col("symbol").filter(pl.col("monthly_expiry")).n_unique().alias("n_monthly"),
        pl.col("symbol").filter(~pl.col("monthly_expiry")).n_unique().alias("n_weekly"),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.stackplot(
    breadth["timestamp"],
    breadth["n_weekly"],
    breadth["n_monthly"],
    colors=[COLORS["blue"], COLORS["amber"]],
    labels=["expiration listed weekly", "expiration listed monthly"],
)
ax.axhline(
    BREADTH_FLOOR,
    color=COLORS["copper"],
    ls="--",
    lw=1.5,
    label="straddles the cheapest fifth needs to fill the book",
)
ax.set_ylim(0, None)
ax.set_ylabel("Stocks quoting a straddle")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
add_message_title(
    ax,
    "The universe swells whenever a monthly expiration falls in the window",
    subtitle="Stocks with a target-maturity straddle at each weekly decision date, by listing",
)
show_with_alt(
    fig,
    "Stacked area chart of the count of stocks quoting a straddle at each weekly decision "
    "date from 2017 to 2021, split into weekly-listed and monthly-listed expirations. The "
    "weekly-listed base sits between roughly 150 and 250 names throughout, and the monthly "
    "band spikes to between 400 and 470 in the weeks a monthly expiration falls inside the "
    "target-maturity window, giving the series a regular sawtooth. A dashed line at 100 marks "
    "the straddles the cheapest fifth needs to fill the book; the total falls below it on 4 of "
    "the 209 decision dates, all of them consecutive weeks in the March-April 2020 trough, "
    "which reads as a single notch in the series.",
)

# %% [markdown]
# <a id="b3-what-a-round-trip-costs-and-what-a-move-is-worth"></a>
#
# ### B.3 往返成本与价格变动的价值
#
# 卖出跨式组合意味着卖出两条腿，均按买价成交，而报价中间价高于买价。之后买回头寸则需按两条腿的卖价成交。开仓并平仓的交易因此会损失合并买价与合并卖价之间的全部价差；将该价差除以合并中间价，就得到股票尚未变动前头寸要放弃的权利金比例。这是 `costs.components.option_spread` 的假设，也是下方曲线所衡量的内容；每只股票对应一个点，并按成本排序。
#
# 测量只使用 B.2 节统计的决策日期，而非所有交易日，因为头寸放弃的成本取决于开仓时附近的报价。这些日期是形成排名的周五；成交本身在下一交易日，即下周一收盘时执行，原因见 C.1 节。这项成本和 B.4 节的变动都取自同一周五报价，因此 B.5 节可以比较它们；但两者都不是任何特定成交的价格。标记最便宜五分之一的横线是策略交易范围的阈值；图中对整个开发期绘制该线，而策略在每个日期分别应用该阈值，第二张图展示的就是这种做法。
#
# `costs.components.option_spread` 以权利金百分比范围说明一次跨价差假设成本；往返成本的一半就是一次跨价差。下方断言将该范围与最便宜的五分之一比较，也就是策略实际交易的部分。其余股票相对该范围的位置也会用数字表示，并在 F 节报告。

# %%
cost = (
    entries.group_by("symbol")
    .agg(
        pl.col("instr_rel_spread").median().alias("round_trip"),
        (pl.col("instr_spread") / pl.col("underlying_price") * 1e4).median().alias("spread_bps"),
    )
    .sort("round_trip")
)
COST_SHARE = float(cost["round_trip"].median())
LIQUID_CUT = float(cost["round_trip"].quantile(CASCADE["liquid_quantile"]))
ASSUMED_PCT = SETUP["costs"]["components"]["option_spread"]["estimate_pct_of_premium"]
assert min(ASSUMED_PCT) <= LIQUID_CUT * 50 <= max(ASSUMED_PCT), (
    "the cheapest fifth crosses at a cost outside costs.components.option_spread"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(range(len(cost)), cost["round_trip"] * 100, color=COLORS["blue"], lw=1.6)
ax.axhline(COST_SHARE * 100, color=COLORS["copper"], ls="--", lw=1.5, label="universe median")
ax.axhline(
    LIQUID_CUT * 100, color=COLORS["amber"], ls=":", lw=1.8, label="cheapest fifth of stocks"
)
ax.set_xlabel("Stocks, ordered by their own round-trip cost")
ax.set_ylabel("Round trip (% of straddle premium)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
add_message_title(
    ax,
    "Where a stock sits in this ordering decides what its move has to clear",
    subtitle="Median gap between the combined bid and ask over the combined mid, per stock",
)
show_with_alt(
    fig,
    "Line chart of each of about 600 stocks' median round-trip cost, as a percentage of the "
    "straddle premium, with the stocks sorted along the horizontal axis by that cost. The "
    "curve rises from under 4 percent at the cheapest names, passes 10 percent around the "
    "200th stock, and steepens after the 500th to reach nearly 27 percent at the most "
    "expensive. A dashed line marks the universe median near 12 percent and a dotted line the "
    "cheapest-fifth threshold near 9 percent, so the ordering is shallow across the middle of "
    "the universe and steep only at its expensive tail.",
)

# %% [markdown]
# 五年内只测一次成本，会掩盖它是否每周相同。下图在每个决策日重新计算成本：包括当天有报价股票的中位数，以及当天最便宜五分之一股票所处的成本阈值；这正是策略实际应用的规则。
#
# 有两种模式值得分开看。周与周之间的锯齿状变化，是 B.2 节所述到期日上市周期以不同数量出现的表现：在月度到期日落入窗口的周，中位数涵盖的股票数约为其他周的两倍，而且只在这些周出现的股票并非同一批。较慢的变化来自价差本身；其最大波动出现在 B.2 节股票数量降至最低的那些周——也就是可选择股票最少、开仓成本恰好变得更贵的时候。

# %%
by_date = (
    entries.group_by("timestamp")
    .agg(
        pl.col("instr_rel_spread").median().alias("median_round_trip"),
        pl.col("instr_rel_spread").quantile(CASCADE["liquid_quantile"]).alias("liquid_cut"),
    )
    .sort("timestamp")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(
    by_date["timestamp"],
    by_date["median_round_trip"] * 100,
    color=COLORS["blue"],
    lw=1.2,
    label="median stock that day",
)
ax.plot(
    by_date["timestamp"],
    by_date["liquid_cut"] * 100,
    color=COLORS["amber"],
    lw=1.2,
    label="cheapest fifth that day",
)
ax.set_ylim(0, None)
ax.set_ylabel("Round trip (% of straddle premium)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, fontsize=8, loc="upper left")
add_message_title(
    ax,
    "Spreads widen and the universe thins in the same weeks",
    subtitle="Cost of crossing, recomputed across the stocks quoting at each decision date",
)
show_with_alt(
    fig,
    "Two lines tracking the round trip as a percentage of straddle premium at each weekly "
    "decision date from 2017 to 2021: the median stock that day, and the cheapest fifth that "
    "day. The cheapest-fifth line runs three to five points below the median line throughout "
    "and the two move together. The median runs mostly between 9 and 16 percent and the "
    "cheapest fifth between 4 and 11. Both jump sharply in March 2020, the median peaking "
    "above 22 percent, and both settle after it at a level higher than they held before.",
)

# %% [markdown]
# 与该成本相对的是权利金本身的变动。对面板在决策日选出的每个跨式组合，都会沿其自身执行价和到期日向前追踪，而不是沿面板追踪；因为面板每个交易日都会重新选择最接近平值的合约，若对面板直接做差分，测到的会是合约切换而非价格变化。偏移量按期权链有报价的交易时段计数，因此某天没有双边报价时，不会得到数值，也不会错配到别的时点。`straddle_premium_moves` 实现了这三种构造方式。
#
# 随后用同一入场日会跨越的往返价差除以每次变动，因此无论股票自身价差如何，盈亏平衡点都为 1。两个期限分别是开仓的每周步长和设计假设的持有期；两者都在合约存续期内，而合约会在入场后约四周内到期。
#
# 该图是**超越曲线**，需从右尾方向读取：横轴上每个倍数对应曲线给出的、至少达到该幅度的变动比例。图中画出两条成本线。第一条是完整往返价差，即买回头寸所支付的成本。第二条是本策略实际支付的成本：持有至到期意味着不会买回头寸，因此只跨越一条腿而非两条；`htm_cost_cascade.cost_fractions` 中最便宜的一档假设交易者甚至只承担这一次跨价差成本的一部分。两条线之间的距离就是本设计全部成本论证的核心。
#
# 需要明确该图不表示什么：它展示权利金变动幅度的分布，不考虑方向。它不是策略收益，因为这里的变动都没有正负号；只有变动幅度较小时，卖方才能保留权利金。排名能否选出变动最小的跨式组合，是第 7 章及后续章节要回答的问题。

# %%
KEYS = ["symbol", "strike", "expiration", "timestamp"]
moves = straddle_premium_moves(
    load_sp500_options_straddles_raw(start_date=START_DATE, end_date=HOLDOUT_START, lazy=True),
    entries,
    horizons=HORIZONS,
).join(entries.select(*KEYS, "instr_rel_spread"), on=KEYS)
moves = moves.with_columns(
    (pl.col(f"h{h}") / pl.col("instr_rel_spread")).alias(f"h{h}") for h in HORIZONS
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    multiple, fraction = exceedance_curve(moves[f"h{h}"].drop_nulls().to_numpy())
    ax.plot(multiple, fraction, color=color, lw=1.6, label=f"{h}-session move")
ax.axvline(1, color=COLORS["copper"], ls="--", lw=1.5, label="both legs crossed")
ax.axvline(ENTRY_COST_SHARE, color=COLORS["copper"], ls=":", lw=1.8, label="one leg, cheapest rung")
ax.set_xscale("log")
ax.set_xlim(0.03, 100)
ax.set_xlabel("Absolute premium move as a multiple of the entry's own round trip (log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Which cost line the position pays decides whether its move clears it",
    subtitle="Exceedance of absolute premium moves at entry, over the spread that entry crosses",
)
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic horizontal axis, giving the fraction of absolute "
    "premium moves at least as large as a given multiple of the entry's own round trip, for "
    "the 5-session and the 10-session move. Both start near 1.0 at the left and fall to "
    "almost zero beyond ten times the round trip, with the 10-session curve above the "
    "5-session curve everywhere. A dashed vertical line at one times the round trip marks "
    "both legs crossed, where the 5-session curve reads about 0.5 and the 10-session about "
    "0.7; a dotted vertical line near one tenth marks the one-leg cheapest rung, where the "
    "5-session curve still reads 0.948 and the 10-session sits just above it.",
)

# %% [markdown]
# <a id="b4-how-long-the-volatility-premium-lasts"></a>
#
# ### B.4 波动率溢价能持续多久
#
# 只有当某个决策日的数据对下一个决策日仍有信息时，每周重新排名所引发的交易才值得。被排名的量是 A 节所述的差距：每只股票的平值隐含波动率减去其刚刚实现的波动率；后者按 `features.windows.vrp_reference` 声明的窗口内每日对数收益标准差计算，并进行年化。收益在每个稳定证券身份内部计算，因此股票代码在不同公司之间转手时不会被错误地当成一笔收益；隐含波动率来自每日曲面摘要，该摘要记录每个交易日成熟期限桶内最接近平值的合约。
#
# 该测量是**自相关**：一只股票在某个交易日的差距，与其若干个交易时段后的差距之间的相关性。将其按时滞绘出，可以看出该序列有多少部分可由自身过去解释，以及这种相关性衰减得多快。
#
# 计算时先在每只股票内部求自相关，再取平均。把数百只股票堆叠成一个长序列再计算也会得到一个数，但这个数是错的：在一只股票历史结束、另一只开始的边界处，它会把两家无关公司的数据相关起来。此外，时滞是行偏移而非日期差，因此只有在首末观测之间每个交易时段都有报价的股票才能提供一个时滞；下方筛选保留至少覆盖半个开发期的股票。阴影区域表示结果在不同股票之间的差异，而零附近的带状区域表示若差距对自身过去完全不含信息，相关系数可能达到的范围。

# %%
bars = load_sp500_daily_bars(start_date=START_DATE, end_date=HOLDOUT_START)
rolling = pl.col("clean_log_return").rolling_std(VRP_WINDOW, min_samples=VRP_WINDOW)
realized = (
    reconcile_underlying_log_returns(bars)
    .select(
        "timestamp",
        "symbol",
        (
            rolling.over(["symbol", "sec_id"]) * np.sqrt(SETUP["evaluation"]["periods_per_year"])
        ).alias("realized_vol"),
    )
    .drop_nulls()
)
surface = load_sp500_options_surface(start_date=START_DATE, end_date=HOLDOUT_START)
span = pl.col("s").max().over("symbol") - pl.col("s").min().over("symbol") + 1
premium = (
    surface.select("timestamp", "symbol", "iv_30_atm")
    .drop_nulls()
    .join(realized, on=["timestamp", "symbol"], how="inner")
    .join(timeline, on="timestamp")
    .with_columns((pl.col("iv_30_atm") - pl.col("realized_vol")).alias("vol_gap"))
    .filter((pl.len().over("symbol") == span) & (pl.len().over("symbol") >= SESSIONS // 2))
    .sort(["symbol", "timestamp"])
)
acf = panel_acf(
    premium,
    entity_col="symbol",
    value_col="vol_gap",
    max_lags=max(HORIZONS) * 2,
    min_obs=SESSIONS // 2,
).filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.3,
    zorder=1,
    label="range expected from no information",
)
ax.fill_between(
    acf["lag"],
    acf["acf_p10"],
    acf["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    zorder=2,
    label="10th to 90th percentile across stocks",
)
ax.bar(
    acf["lag"], acf["acf"], color=COLORS["blue"], width=0.6, zorder=3, label="average across stocks"
)
ax.set_xticks(range(1, acf["lag"].max() + 1, 2))
ax.set_xlabel("Sessions between the two observations")
ax.set_ylabel("Correlation with its own past")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
add_message_title(
    ax,
    "A week on, the volatility gap still resembles what it was",
    subtitle="Mean within-stock autocorrelation of implied less realized volatility",
)
show_with_alt(
    fig,
    "Bar chart of the mean within-stock autocorrelation of implied less realized volatility "
    "against the number of sessions between the two observations, from 1 to 20, with a shaded "
    "band showing the 10th to 90th percentile across stocks and a horizontal band showing the "
    "range expected from no information. The bars decay almost linearly, from about 0.92 at "
    "one session to 0.74 at five, 0.47 at ten and 0.01 at twenty. They stay clear of the "
    "no-information band, which spans roughly plus or minus 0.065, out to session 18, so the "
    "gap a week later still resembles the gap observed at entry.",
)

# %% [markdown]
# <a id="b5-move-size-against-cost"></a>
#
# ### B.5 价格变动幅度与成本的比较
#
# 三个数值概括了 B.3 和 B.4 节的图示。第一个数值是一个每周步长内变动幅度的中位数，除以同一决策时段报价的往返成本，表示典型变动幅度是典型成本的多少倍。第二组数值是超过两条成本线的变动占比，即超越曲线与两条成本线的交点。第三个数值表示一周后仍保留多少波动率差距。
#
# 这些数值都不能说明策略能赚到钱。无论权利金上涨还是下跌，变动幅度都按同样方式计数；跨式组合卖方会因其中一种方向受损、因另一种方向获利。它们能排除的是设计一开始就不可行的情况：典型变动幅度小于建仓成本。

# %%
short = moves[f"h{HORIZONS[0]}"].drop_nulls()
print(
    f"Round trip {cost['round_trip'].min():.3f} to {cost['round_trip'].max():.3f} of premium, "
    f"median {COST_SHARE:.4f}; the same charge on the share price is "
    f"{cost['spread_bps'].median():.1f} bps\n"
    f"Median {HORIZONS[0]}-session move {short.median():.2f}x the round trip; larger than both legs "
    f"on {(short > 1).mean():.3f} of entries, larger than one leg at the cheapest rung on "
    f"{(short > ENTRY_COST_SHARE).mean():.3f}\n"
    f"Volatility gap averages {premium['vol_gap'].mean():.4f} across "
    f"{premium['symbol'].n_unique()} stocks, is positive on {(premium['vol_gap'] > 0).mean():.3f} "
    f"of sessions, and correlates {acf.filter(pl.col('lag') == HORIZONS[0])['acf'][0]:.3f} with "
    f"itself a week later"
)

# %% [markdown] tags=["results"]
# 按中位数股票计，跨越两条腿的成本为跨式组合权利金的 0.1184，相当于股价的 70.1 bps。中位数入场的五个交易时段变动幅度与其往返成本相当，为 1.00x；超过该成本的入场占比为 0.497。若按成本阶梯最便宜档的一条腿计算，超过该单腿成本的入场占比为 0.948。172 只股票的波动率差距平均为 -0.0008 个波动率点，0.596 的交易时段上为正，且一周后的自相关为 0.735。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# 上述各节给出了证据。本节将这些证据与 `setup.yaml` 中记录的选择联系起来，并说明每项选择的依据。
#
# <a id="c1-how-often-to-trade-and-at-what-price"></a>
#
# ### C.1 交易频率与成交价格
#
# `setup.yaml::decision.entry_cadence` 在周五收盘时对股票排名，`decision.execution_delay` 则将相应交易的价格设为下一交易日收盘价。该惯例由数据决定，而非人为选择：此期权链对每份合约每天只记录一条收盘报价，没有开盘价、最高价或最低价，因此成交只能按收盘价执行；周五收盘后作出的决策最早能到达的下一个时点是周一收盘。随后，`hedge_cadence` 会在到期前每个收盘时点重新对冲头寸的方向。
#
# B.4 节支持每周行动：在单只股票内部，一周后的波动率差距仍与当前相似，因此相邻决策之间的排名并非由噪声重新生成。不同的问题是，股票之间的*相对排序*是否同样稳定；第 7 章会对此进行测量。B.2 节则从另一侧约束交易频率，因为可供排名的股票集合随到期日历轮换，而非由策略控制。
#
# <a id="c2-what-would-send-this-design-back"></a>
#
# ### C.2 哪些结果会使这一设计被退回
#
# 只有在某些结果会让研究停止时，可行性研究才有价值。有三种结果会如此；每项都会在证据所在之处测量，而不是在此处测量。
#
# 本 notebook 可能得出的其中一种结果是成本不合格：若权利金的典型变动小于建仓所放弃的金额，再好的排名也无法弥补。B.5 节进行这项测量；第 18 章会针对回测实际执行的交易重复测量，并扫描整个成本阶梯，而非假设其中某一档。
#
# 另外两种结果来自策略，而非数据本身。第 7 章检验排名与随后收益之间是否存在任何关系。第 19 章提出卖出期权特有的问题：股票走得越远，空头跨式组合的损失越大，且没有上限；一连串大幅变动造成的损失可能超过周围收取的全部权利金。风险叠加项会在那里将这种损失与组合收取的权利金进行比较。
#
# <a id="c3-what-the-strategy-does-with-the-ranking"></a>
#
# ### C.3 策略如何使用排名
#
# `setup.yaml::mapping.class` 卖出排名靠前的跨式组合，其余不持仓。B.3 节解释了为什么排名只在每个日期成本最低的五分之一股票中运行，而不是覆盖所有报价股票：价差占高价差股票权利金的比例足够大，以至于交易这些股票实际上是在交易价差，而不是波动率差距。随后，`sizing` 按每个头寸对隐含波动率变化的敏感度调整其规模，使高股价股票不会在一个旨在获得波动率敞口的组合中占据主导。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. Walk-forward 结构
#
# <a id="d1-how-much-an-evaluation-has-to-spend"></a>
#
# ### D.1 一次评估需要多少历史数据
#
# 跨式组合—交易日面板看起来很大，但每周开仓的策略不能把每一行都当成独立机会。它实际消耗的是决策日期。
#
# 这里有一个股票交易案例研究中没有对应物的量。在开发期最后一个决策日卖出的跨式组合，不会在当天结算：要等到期权到期（即 `labels.buffer` 之后）结果才可确定。因此，本 notebook 得出结论的最晚日期，不是留出期前的最后一天，而是其结果能在留出期前确定的最后一天；D.2 节的图必须在此处停止，而不能画到留出边界。
#
# `labels.buffer` 为 `35D`，但仅凭期限字符串无法判断它表示 35 个交易时段还是 35 个日历日。这里采用日历日：期权在某个日期到期，期间交易所休市并不会推迟到期日。`labels.buffer_unit` 声明了单位，下方的结果封存点按其声明计算，而不是靠假设。若改按交易时段计数，封存点将落在 2020-11-10，并舍弃 11 个决策日；这些决策的结果其实都能在留出期开启前确定。

# %%
if BUFFER_UNIT == "sessions":
    outcome_seal = timeline["timestamp"][-(BUFFER_DAYS + 1)]
else:
    # `utils.cv_splits` 同样应用这条规则：在 `t` 作出的决策，其结果落在 `t + buffer`；因此，最后可用的决策日是严格早于“边界日期减去缓冲期”的最后一个交易时段。
    # 这里将规则明确写出，而不直接采用切分器的结果，这样 D.2 节对两者一致性的检查才是真正的检查，而非重述。
    seal_cutoff = pl.lit(HOLDOUT_START).str.to_date() - pl.duration(days=BUFFER_DAYS)
    outcome_seal = timeline.filter(pl.col("timestamp") < seal_cutoff)["timestamp"][-1]
print(
    f"Trading sessions {SESSIONS} | decision dates {len(decisions):,} | stocks per decision date "
    f"{breadth['n_symbols'].min()} to {breadth['n_symbols'].max()}, median "
    f"{breadth['n_symbols'].median():.0f}\n"
    f"Below the {BREADTH_FLOOR} the book needs on "
    f"{breadth.filter(pl.col('n_symbols') < BREADTH_FLOOR).height} of {len(breadth)} decision "
    f"dates | last date whose outcome resolves before the holdout {outcome_seal}"
)

# %% [markdown]
# <a id="d2-the-folds"></a>
#
# ### D.2 折
#
# 模型先在一段历史上拟合，再在其后的历史区间评估；随后这对区间向前滚动并重复此过程。每个拟合—评估组合称为一个**折**；这种评估方式称为 **walk-forward**，因为切分始终沿时间向前推进。
#
# 决定评估是否诚实的一个细节是：训练区块末尾附近开仓的头寸，其标签价格来自区块结束之后；因此，如果在训练结束后的第一个交易时段立即验证，模型就会在部分已见过的数据上被评分。解决办法是在两者之间留出间隔，至少与结果到达所需时间一样长；这个间隔称为**清洗（purging）**。间隔宽度来自 `labels.buffer`；`labels.buffer_unit` 指定 `generate_cv_splits` 应按 `evaluation.calendar` 所指日历上的交易时段数还是日历日计数。本案例研究声明使用日历日，因为结果在期权到期日确定，而不是经过固定数量的交易日后确定。
#
# 切分器接收该面板在开发期内有报价的交易时段；所有后续阶段都基于这条相同的时间线构造折，因为只有在上市到期日落入期限窗口时才存在决策日期，且只有结果在留出期之前落地时才存在标签。切分器在尾端也应用同样的缓冲，这就是最后一个验证交易时段与 D.1 节识别的日期一致、而非整个开发期最后一个时段的原因。
#
# `generate_cv_splits` 按时间顺序为折编号，因此折 0 最早，编号最高的折是留出期前的最后一折。图按从早到晚绘制，并为每折标注该编号，因此编号会随着日期递增；后续阶段打印的编号也相同。
#
# 下方四项检查验证了图无法证明的内容：与以年计的训练区块相比，这个间隔很窄，因此只有沿交易时段时间线计数才能确认其宽度达到缓冲要求；只有将最后验证日期与 D.1 节比较，才能确认最后一个被评估头寸的结果不会落入留出期。另两项检查折数是否等于 `setup.yaml` 声明的数量，以及是否有验证窗口延伸到留出期。图中随后直接绘制切分器返回的边界，而不重新计算，因此图形与折划分不会不一致。

# %%
splits = generate_cv_splits(
    research.select("timestamp").unique(),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
    buffer_unit=BUFFER_UNIT,
)

grid = timeline["timestamp"].to_numpy()
if BUFFER_UNIT == "sessions":
    # 两个边界之间的交易时段数：即切分器按时间线计出的数量。
    purge_gaps = {
        int(((grid > np.datetime64(s["train_end"])) & (grid < np.datetime64(s["val_start"]))).sum())
        for s in splits
    }
else:
    # 单位是日历日，因此间隔并非按交易时段计数；若断言交易时段数，遇到假日也会失败，而非仅在存在缺陷时失败。
    # 必须满足的是：缓冲期从训练区块最后一天开始计算完毕后，验证区块在第一个交易时段开启。
    purge_gaps = {
        int(
            (np.datetime64(s["val_start"]) - np.datetime64(s["train_end"])) / np.timedelta64(1, "D")
        )
        for s in splits
    }
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
assert last_val < np.datetime64(HOLDOUT_START), "a fold reaches into the holdout"
if BUFFER_UNIT == "sessions":
    assert purge_gaps == {BUFFER_DAYS}, "a purge gap is not the declared label buffer"
else:
    assert min(purge_gaps) >= BUFFER_DAYS, "a purge gap is narrower than the declared label buffer"
    for split in splits:
        opens = np.datetime64(split["val_start"])
        earliest = np.datetime64(split["train_end"]) + np.timedelta64(BUFFER_DAYS, "D")
        sessions_skipped = int(((grid > earliest) & (grid < opens)).sum())
        assert sessions_skipped == 0, "a validation block opens later than the buffer requires"
assert last_val == np.datetime64(outcome_seal), (
    "the last validation outcome resolves after the seal"
)
gap_phrase = (
    f"purge gap {min(purge_gaps)} sessions at every boundary"
    if BUFFER_UNIT == "sessions"
    else f"purge gap at least {BUFFER_DAYS} calendar days at every boundary, "
    f"{min(purge_gaps)} at the narrowest"
)
print(
    f"{len(splits)} folds | {gap_phrase}, from labels.buffer {LABEL_BUFFER} counted as "
    f"{BUFFER_NOUN} | last validation ends {last_val.date()}, the last date whose outcome "
    f"resolves before the holdout opens on {HOLDOUT_START}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
ax.set_xlabel("Session")
add_message_title(
    ax,
    "Folds roll forward and stop where the last outcome still resolves",
    subtitle="Boundaries as generate_cv_splits returned them; the purge gap separates each pair",
)
show_with_alt(
    fig,
    "Horizontal timeline with one row per cross-validation fold, fold 1 on the upper row and "
    "fold 0 on the lower, each drawn as a training span, a narrow purge gap and a validation "
    "span, with the holdout drawn as a separate pale band running from 2021 to 2022. Fold 1 is "
    "the earlier pass, training from early 2017 to late 2018 and validating through 2019 into "
    "the first days of 2020; fold 0 trains from early 2018 to late 2019 and validates through "
    "2020 to November. Each training span is separated from its own validation span by the "
    "purge gap, and neither validation span reaches the holdout.",
)

# %% [markdown]
# <a id="e-what-this-notebook-hands-on"></a>
#
# ## E. 本 notebook 交付什么
#
# 无。资格由期权上市本身决定——某只股票只有在某个日期有到期日落入期限窗口时才可用——因此后续阶段没有资格表可以筛选。最便宜五分之一规则按每个日期当天报价的价差应用；B.3 节的第二张图展示了这一规则，成本阶段也会在该阶段重新计算。

# %% [markdown]
# <a id="f-what-the-evidence-says-about-each-setting"></a>
#
# ## F. 每项设置的证据
#
# 每项设置占一行：列出其依据的证据，以及读者基于自己的数据应在什么条件下作出不同选择。
#
# | 设置 | 证据 | 在以下情况下应另作选择 |
# |---|---|---|
# | `universe.underlying` | B.2，每个决策日有跨式组合报价的股票数 | 在并非市场失序的日期，符合报价的股票数低于填满组合所需的最便宜五分之一股票数时 |
# | `decision.entry_cadence` | B.2，到期日上市周期；B.4，波动率差距的持续时间 | 差距在一周内衰减，或覆盖变化不再随到期日历轮换时 |
# | `costs.components.option_spread` | B.3，最便宜五分之一和中位数股票的一半往返成本 | 交易股票实际承担的跨价差成本超出已声明范围（无论高于还是低于）时 |
# | `backtest.sweep.htm_cost_cascade` | B.1，两种单位下的成本；B.3，每只股票和不同时间的成本 | 价差足够窄，以至于买回头寸不再决定价格变动能否覆盖成本时 |
# | `evaluation.n_splits` | D.1，决策日期和结果封存点；D.2，折的边界 | 结果仍能在留出期前确定的最晚日期之前，开发期已不足以容纳这些折时 |

# %%
thin = breadth.filter(pl.col("n_symbols") < BREADTH_FLOOR).sort("timestamp")
print(
    f"universe.underlying {SETUP['universe']['underlying']}, {research['symbol'].n_unique()} stocks"
    f" quoted, {len(cost)} of them on a decision date, cheapest fifth of those at or under "
    f"{LIQUID_CUT:.4f} of premium\n"
    f"decision.entry_cadence {SETUP['decision']['entry_cadence']} | "
    f"decision.execution_delay {SETUP['decision']['execution_delay']} | "
    f"labels.primary {PRIMARY_LABEL} | labels.buffer {LABEL_BUFFER} ({BUFFER_UNIT})\n"
    f"costs.components.option_spread {ASSUMED_PCT[0]} to {ASSUMED_PCT[-1]} percent of premium per "
    f"crossing; measured {LIQUID_CUT * 50:.2f} at the cheapest fifth, {COST_SHARE * 50:.2f} at the "
    f"median stock, {cost['round_trip'].max() * 50:.2f} at the widest\n"
    f"htm_cost_cascade top_k {CASCADE['top_k']} of the cheapest {CASCADE['liquid_quantile']:.0%}, "
    f"cost_fractions {CASCADE['cost_fractions']}, below the floor on {thin.height} of "
    f"{len(breadth)} dates ({thin['timestamp'].min()} to {thin['timestamp'].max()})\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 开发期内有 605 只股票提供报价，其中 599 只至少出现在一个决策日；最便宜五分之一的跨价差成本不超过权利金的 0.0887。每个决策日有 77 至 469 只股票提供跨式组合报价；在 209 个决策日中，有 4 天股票数低于从最便宜五分之一中构建 top-20 组合所需的 100 只，日期都在 2020-03-06 至 2020-04-09 之间。最便宜五分之一中一次跨价差成本占权利金 4.44%，处于配置假设的 2% 至 5% 范围内；中位数股票则为 5.92%，高于该范围。生成了两个折，最后一个验证期截至 2020-11-10；这也是结果能在留出期开启前确定的最晚日期。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **用头寸收益对应的单位表示成本。** 空头期权头寸赚取权利金，价差也按权利金报价；因此，以股票为对象建立的成本模型会按股票波动率而非交易成本高低排列股票池。
# 2. **按策略实际跨越的价差收费。** 持有至到期的头寸不会被买回，因此只支付一条腿的价差；平仓头寸则支付两条腿。对于相同的变动分布，两条成本线相差一个数量级。
# 3. **在策略采取行动的日期统计股票池。** 如果成分由上市日历而非流动性规则决定，股票数量会因策略无法控制的原因周期性变化；对所有交易日取平均会掩盖这种变化。
# 4. **沿衍生品自身合约追踪。** 面板每个交易日都会重新选择最接近平值的合约，因此它不是一个连续序列；对它做差分测到的是合约切换，而非价格变动。期限应按合约有报价的交易时段数计算，而非按行数计算。
# 5. **在每个实体内部计算面板自相关，再取平均。** 将多个实体堆叠成一个序列，测到的是实体之间的拼接处。
# 6. **若结果在决策之后才可知，最后可用日期早于边界。** 只有期权到期时才能确定结果，因此 walk-forward 划分必须在留出期之前留出一个标签期限；最新折验证到的就是这个日期。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 此处成本仅为报价的期权价差。佣金、delta 对冲所需的股票交易，以及头寸占用的保证金，都需要有一个名义金额作为计量基准；这些内容会在成本阶段纳入。
# - B.3 节的变动是未对冲的标记价值。每个收盘时点重新对冲方向，会扣除卖方本可获得的一部分收益；对冲后的结果则在标签中构建。
# - B.4 节的隐含波动率取自期限桶中最接近平值的合约，而非固定期限；因此，到期日变化时，这个序列也会随其意图衡量的权利金一起变化。
# - 股票池缩小与价差扩大出现在同一批周，而这些周正是空头波动率头寸暴露最大的时期。两张图都无法区分某只股票停止报价，还是报价不再满足面板质量条件。
#
# **下一步**：基于本开发期，构建声明期限上的标签。
