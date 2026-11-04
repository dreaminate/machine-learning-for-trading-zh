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
# <a id="crypto-perpetuals-funding-feasibility-analysis"></a>
#
# # 加密货币永续合约资金费率：可行性分析
#
# 构建交易策略之前，先要判断数据是否足以支撑它。本 notebook 只做这一件事：不拟合模型，也不进行预测。
#
# 本 notebook 检查的策略定义在 `config/setup.yaml` 中。它交易 Binance 永续合约，每八小时按做多各合约的当前成本排序，买入排序一端并卖出另一端。该文件声明交易哪些合约、何时可以调整仓位、假设交易成本是多少，以及如何划分策略设计期和测试期。本 notebook 会用数据逐项检查这些假设并报告结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
#
# - 在策略允许交易的时点，统计各实体起始日期不同的面板成员数量，并与策略计划持有的仓位数比较
# - 从一张图中读出，价格变动中有多大比例超过了捕捉这些变动所需支付的费用
# - 衡量某个合约指标能持续描述同一合约多久；相关性在每个合约内部计算，而不是把各合约堆叠成一个序列后计算
# - 将这种持续性换算为样本中的独立观测数；该数小于样本包含的行数
# - 检查历史数据的滚动前推切分是否适合可用样本，并确保测试期未被读取
#
# <a id="book-reference"></a>
#
# ## 书中参考
#
# 第 6 章第 6.2–6.6 节。本 notebook 读取 Binance 永续合约 bar 和 `config/setup.yaml`，不写入任何内容。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 除下文各节中的定义外无其他前置条件。未交易过永续合约或未为滚动前推评估划分样本的读者，可以在这两个概念首次出现处阅读解释。

# %%
"""加密货币永续合约资金费率案例研究——可行性分析。"""

import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import display

from case_studies.utils.feasibility import exceedance_curve, fold_timeline, panel_acf
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.cv_splits import generate_cv_splits, normalize_label_buffer
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 策略所依赖的所有假设都声明在 `config/setup.yaml` 中，本 notebook 直接读取这些值而不重复声明，因此两处不会出现不一致。这里有四组重要设置，下文各节会逐项检验它们所决定的内容。
#
# **历史数据如何划分。**样本从 2020 年延续到 2025 年底。最后两年是*留出期*：设计策略时不查看这段历史，以便最终在留出期评估时，结果不是对同一数据上已调好的选择进行重演。本 notebook 的所有计算都使用更早的部分，即开发期。`holdout_start` 指定了这条分界线。
#
# **策略交易什么。**`setup.yaml` 列出 19 个合约。它们并非从样本一开始就全部存在：永续合约在交易所上市后才开始有数据，此前没有历史，因此面板是*非平衡的*，其宽度应当测量，而非假定。策略持有排名两端的合约，每侧最多 10 个，因此每次再平衡时至少要有 20 个合约正在报价。这个最低数量来自策略稍后要搜索的组合规模网格，而非另行作出的假设。
#
# **策略何时可以行动。**`decision.cadence` 将每次决策安排在交易所每八小时一次的资金费率结算时点，即每天三次。这是信息可用的时间安排，不是需要调优的参数：策略排序所依据的新观测值，只有在资金费率周期结算时才会出现。
#
# **假设交易成本是多少。**交易所采用固定手续费，以基点报价，并按往返交易的买卖两侧分别收取，共有两个费率档位。与买卖价差不同，这项费用由交易所公布，并非从数据中测得；第 B.3 节会将它与产生费用的价格变动进行比较。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
HOLDOUT_END = str(SETUP["evaluation"]["holdout_end"])
HOLDOUT_TS = pl.lit(HOLDOUT_START).str.to_datetime().dt.replace_time_zone("UTC")
PRIMARY_LABEL, LABEL_BUFFER = SETUP["labels"]["primary"], SETUP["labels"]["buffer"]
# `labels.buffer` 是 "8H"；pandas 已弃用大写 "H"，改用 "h"，因此用配置字符串构造 Timedelta 会在下方每张图中产生 FutureWarning。
# 144 次已登记训练运行都会将配置字符串纳入哈希，因此保留原字符串不变，只在此处进行转换。`normalize_label_buffer` 会识别时间单位，而非简单调用 `.lower()`："21D" 保持为 "21D"，"3M" 转为 "90D"，"30T" 转为 "30min"。
LABEL_BUFFER_DELTA = pd.Timedelta(normalize_label_buffer(LABEL_BUFFER))
DECLARED = set(SETUP["universe"]["symbols"])
BREADTH_FLOOR = 2 * max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
BAR_HOURS = int(SETUP["decision"]["cadence"].split("_")[0])
HORIZONS = sorted(
    int(re.search(r"(\d+)h$", name).group(1))
    for name in (PRIMARY_LABEL, *SETUP["labels"]["variants"])
    if name.startswith("fwd_ret")
)
MAKER_RT, TAKER_RT = (2 * SETUP["costs"]["fee_schedule"][k] for k in ("maker_bps", "taker_bps"))
MAJORS = set(SETUP["features"]["majors"])
PREMIUM = "premium_index_close"
AVAILABLE = pl.col("timestamp") + pl.duration(hours=BAR_HOURS)  # bar 在收盘时才视为已知
ACF_LAGS = 21 * 24 // BAR_HOURS  # 三周内的结算次数，即第 B.4 节绘制的区间

print(f"Sample: {START_DATE} to {END_DATE}")
print(f"  Development period, used everywhere below:  {START_DATE} to {HOLDOUT_START}")
print(f"  Holdout, not read by this notebook:         {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Universe: {len(DECLARED)} perpetual contracts declared")
print(
    f"  Up to {BREADTH_FLOOR // 2} held per side, so at least {BREADTH_FLOOR} must be quoting at a "
    f"settlement to fill both legs"
)
print(
    f"Decision times: every {BAR_HOURS} hours on the funding schedule, "
    f"{24 // BAR_HOURS} a day, execution at the settlement itself"
)
print(
    f"Assumed cost: {MAKER_RT} bps round trip at the maker tier, {TAKER_RT} bps at the taker tier"
)
print(
    f"Forecast horizons: {' and '.join(f'{h} hours' for h in HORIZONS)} ahead; {HORIZONS[0]} hours "
    f"is the primary horizon and sets the gap that separates training from validation"
)

# %% [markdown]
# <a id="a-orientation"></a>
#
# ## A. 背景说明
#
# <a id="what-a-perpetual-future-is"></a>
#
# ### 什么是永续期货
#
# 普通期货合约有到期日，随着到期日临近，其价格会向所跟踪标的的价格靠拢，因为到期当天两者必须一致。*永续期货*没有到期日，因此不会因到期而自行收敛；交易所通过另一种机制提供这种牵引。每八小时，交易所将合约价格与多个交易所现货市场构成的*指数价格*比较，并由价格相对较贵一侧的持仓方向另一侧支付费用。该支付称为*资金费率*，结算时点称为*资金费率时间戳*，用于计算支付金额的连续指标称为*溢价指数*。
#
# 溢价指数既可为正，也可为负。合约价格高于所跟踪的指数时，溢价指数为正，这通常发生在杠杆买方大量涌入时；合约价格低于指数时，溢价指数为负。资金费率是在合约双方之间转移的支付，并非交易所收取的费用，因此它不是交易成本：拥挤一侧为持仓特权向另一侧支付费用。
#
# <a id="why-ranking-contracts-is-a-strategy-at-all"></a>
#
# ### 为什么对合约排序本身就能构成一种策略
#
# 该策略并不赚取这笔资金转移。它把溢价视为市场拥挤程度的信号——若多头为继续持仓支付高额费用，说明大量借入资金正在押注该合约——并据此押注后续价格变化，而非资金费率支付本身。策略每八小时按溢价为可交易合约排序，买入排序一端、卖出另一端，并持有到下次结算。排序是否包含信息，要从第 7 章开始讨论；本 notebook 要检验的是数据是否足以支撑这一尝试。
#
# 这种策略需要的是横截面宽度，而非单个合约的数据深度。如果只有六个合约，却要从中选出十个，选择就无从谈起；因此，比起某个合约的报价质量，更重要的是同一时点有足够多的合约在报价。
#
# <a id="the-three-questions-this-notebook-asks"></a>
#
# ### 本 notebook 要回答的三个问题
#
# 1. **策略交易时，投资范围中的合约是否足够？**每次结算都会调整仓位，因此这些时点都必须有足够多的合约报价，才能同时填满多空两侧的组合。
# 2. **典型价格变动是否大于捕捉它所需支付的费用？**每次往返交易都要向交易所支付两次手续费，而且每个合约的手续费占价格比例相同。
# 3. **是否有足够的独立历史数据进行可靠评估？**需要有足够数据多次划分训练期和验证期，同时保持留出集不被触碰；如果相邻读数彼此相似，行数就不等于独立观测数。

# %% [markdown]
# <a id="b-universe-and-cost-feasibility"></a>
#
# ## B. 合约范围与成本可行性
#
# <a id="b1-load-and-verify-the-declared-universe"></a>
#
# ### B.1 加载并核对声明的合约范围
#
# 加载器将原始小时 bar 聚合到资金费率网格，因此每行对应一个合约在一次结算时点的数据，并以该 bar 的开盘时间作为标签。此处只将这个时间戳转换到可用时间轴一次，封存边界、各折和预测期都读取它。面板是非平衡的。

# %%
bars = load_crypto_perps(
    frequency=f"{BAR_HOURS}h", start_date=START_DATE, end_date=END_DATE, max_symbols=MAX_SYMBOLS
)
bars = bars.with_columns(AVAILABLE).sort(["symbol", "timestamp"])
research = bars.filter(pl.col("timestamp") < HOLDOUT_TS)

loaded = set(research["symbol"].unique().to_list())
assert not loaded - DECLARED, f"in the data, undeclared in setup.yaml: {sorted(loaded - DECLARED)}"
print(
    f"{len(loaded)} of {len(DECLARED)} declared contracts, {len(research):,} funding bars, "
    f"{research['timestamp'].min().date()} to {research['timestamp'].max().date()}"
)

# %% [markdown]
# 19 个交易代码需要逐个列出，而不是仅作概括。下表按成本模型已有的分组方式列出它们。`costs.fee_schedule` 设置两个费率档位，`features.majors` 列出适用较低档的五个合约；其余合约支付 taker 费率。该分配依据各合约的成交量大小，而非由本 notebook 测得；turnover 列用于核对此分配。
#
# 每个合约由三列描述。*首次结算*是开发窗口内最早的资金费率 bar；对大多数合约而言，这一天是交易所上市日期，而非样本起始日。*结算覆盖比例*是从该日期至开发窗口结束期间，存在 bar 的八小时时段占比；低于 1 表示合约历史有缺口，第 B.3 节需要处理的正是这些缺口。*中位数溢价*是策略排序指标的中位数，以合约所跟踪指数的基点表示，既显示典型正负方向，也显示各合约之间的差异程度。

# %%
LAST_SETTLEMENT = research["timestamp"].max()
slots_since_listing = (
    (pl.lit(LAST_SETTLEMENT) - pl.col("listed")).dt.total_hours() // BAR_HOURS
) + 1
roster = (
    research.with_columns(turnover=pl.col("close") * pl.col("volume"))
    .group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("listed"),
        pl.len().alias("settlements"),
        pl.col(PREMIUM).median().mul(1e4).alias("median_premium"),
        pl.col("turnover").median().alias("median_turnover"),
    )
    .with_columns(
        pl.when(pl.col("symbol").is_in(MAJORS))
        .then(pl.lit("maker"))
        .otherwise(pl.lit("taker"))
        .alias("fee_tier"),
        (pl.col("settlements") / slots_since_listing).alias("settled_share"),
    )
    .select(
        "fee_tier",
        "symbol",
        pl.col("listed").dt.date().alias("first_settlement"),
        "settlements",
        pl.col("settled_share").round(3),
        pl.col("median_premium").round(1).alias("median_premium_bps"),
        (pl.col("median_turnover") / 1e6).round(1).alias("median_turnover_musd"),
    )
    .sort(["fee_tier", "first_settlement", "symbol"])
)
with pl.Config(tbl_rows=roster.height, tbl_cols=roster.width, tbl_width_chars=200):
    display(roster)

# %% [markdown]
# <a id="b2-breadth-at-every-funding-timestamp"></a>
#
# ### B.2 每个资金费率结算时点的横截面宽度
#
# 对整个样本只统计一次，会掩盖此类策略必须回答的问题：*在需要从合约中作出选择的那个时点*，究竟有多少合约正在报价。参考线对应 `backtest.sweep.top_k_grid` 中最大的规模：每侧持有 10 个仓位，因此需要 20 个合约同时报价。若横截面宽度低于该线，策略就无法填满声明的组合，只能减少持有标的，或移除该网格项。

# %%
breadth = research.group_by("timestamp").agg(n=pl.col("symbol").n_unique()).sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(breadth["timestamp"], breadth["n"], color=COLORS["blue"], lw=1.0)
ax.axhline(
    BREADTH_FLOOR, color=COLORS["copper"], ls="--", lw=1.5, label="contracts the largest book needs"
)
ax.set_ylim(0, BREADTH_FLOOR + 2)
ax.set_yticks(range(0, BREADTH_FLOOR + 3, 5))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylabel("Contracts quoting at the funding timestamp")
ax.legend(frameon=False, fontsize=8, loc="lower right")
add_message_title(
    ax,
    "The universe never fills the largest book the strategy may hold",
    subtitle="Perpetuals with a settled funding bar at each timestamp, against the 20 a top-10 book needs",
)
show_with_alt(
    fig,
    "Step line of the number of perpetuals quoting at each funding timestamp, rising from 2 at "
    "the start of 2020 to 7 by the spring, then to 16 by the end of that year. It holds at 16 "
    "through 2021 and 2022, apart from two narrow drops to 12 in early 2022, and steps up again "
    "to 19 during 2023. A dashed line at 20, the contracts a top-10 book needs on both sides, "
    "runs above the series for the whole window and is never reached.",
)

# %% [markdown]
# <a id="b3-what-a-move-is-worth-against-the-fee"></a>
#
# ### B.3 价格变动相对于手续费的大小
#
# `setup.yaml::costs.fee_schedule` 按两档对每笔交易收取固定费用，而非为每个合约设置价差，因此此处的成本是交易所公布的费率，不是从数据中测得的值。这里要回答的问题是：对于标签采用的每个预测期，有多大比例的价格变动超过了该费用。
#
# 下图是*超越曲线*：对于横轴上的每个价格变动幅度，它都显示至少达到该幅度的变动占比。从往返费用处向上读取，即可得到足以覆盖自身成本的价格变动比例。这里的变动幅度不带正负号，因此衡量的是价格移动了多少，而非策略能够捕捉其中多少；后者属于预测问题，将从第 7 章开始讨论。
#
# 构造方法中有两点需要注意。本案例研究没有声明资格筛选规则——`setup.yaml` 中的合约清单是固定的——因此总体包含面板中的每次结算，而非经过筛选的子集。只有当价格变动终点恰好位于一个预测期之后时，才将其纳入统计。B.1 节的表格显示某些合约历史有缺口，因此终点按时间戳匹配，而非按行位置匹配；这样三天的缺口就不会混入八小时变动的分布。

# %%
moves = bars
for h in HORIZONS:
    endpoint = pl.col("timestamp") + pl.duration(hours=h)
    ahead = pl.col("close").shift(-h // BAR_HOURS).over("symbol")
    on_grid = pl.col("timestamp").shift(-h // BAR_HOURS).over("symbol") == endpoint
    known = endpoint < HOLDOUT_TS
    moves = moves.with_columns(
        pl.when(on_grid & known).then((ahead / pl.col("close") - 1).abs() * 1e4).alias(f"h{h}")
    )

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for h, color in zip(HORIZONS, (COLORS["blue"], COLORS["amber"]), strict=True):
    magnitude, fraction = exceedance_curve(moves[f"h{h}"].drop_nulls().to_numpy())
    ax.plot(magnitude, fraction, color=color, lw=1.6, label=f"{h}-hour move")
ax.axvline(MAKER_RT, color=COLORS["neutral"], ls=":", lw=1.5, label="maker round trip")
ax.axvline(TAKER_RT, color=COLORS["copper"], ls="--", lw=1.5, label="taker round trip")
ax.set_xscale("log")
ax.set_xlim(left=1)
ax.set_xlabel("Absolute move (bps, log scale)")
ax.set_ylabel("Fraction of moves at least this large")
ax.legend(frameon=False, fontsize=8, loc="lower left")
add_message_title(
    ax,
    "Moves at both horizons clear the round trip that captures them",
    subtitle="Exceedance of absolute perpetual returns against the declared maker and taker round trips",
)
show_with_alt(
    fig,
    "Two exceedance curves on a logarithmic move axis running from 1 bp to beyond 10,000 bps. "
    "Both sit at essentially 1.0 out to about 10 bps, fall away through the hundreds, and reach "
    "zero by roughly 2,000 bps. The 24-hour curve lies above the 8-hour one at every size, so a "
    "longer horizon carries more mass at every threshold. A dotted line at the 4 bp maker round "
    "trip and a dashed line at the 8 bp taker round trip both fall inside the flat left-hand "
    "stretch, where almost every move is larger than the fee charged to capture it.",
)

# %% [markdown]
# <a id="b4-how-long-the-premium-describes-the-contract"></a>
#
# ### B.4 溢价对合约的描述能持续多久
#
# 只有当某次结算时溢价所表达的信息，到下一次结算时仍能描述同一合约，才值得每八小时进行一次排序并据此交易。用于回答这一问题的统计量是*自相关*：某个序列与其向后平移固定步数后的自身之间的相关性，这个步数称为滞后阶数。滞后 1 阶用于判断当前持有成本较高的合约，在上一次结算时是否也较高；滞后 21 阶则用于判断它一周前是否较高。
#
# 两项计算选择会影响结果。自相关先在*每个合约内部*计算，再取平均；若把所有合约堆叠成一个序列后计算相关性，测到的大多会是某个合约历史结束与下一个合约历史开始的接缝。计算还只使用每个合约最长的连续结算区间，因为辅助函数按行计算滞后：历史有缺口时，第 1 行和第 2 行并非相隔八小时。阴影带显示合约之间的差异，水平带则表示在当前样本量下与零无法区分的相关性范围。

# %%
gap = pl.col("timestamp").diff().over("symbol").ne(pl.duration(hours=BAR_HOURS)).fill_null(True)
unbroken = (
    research.with_columns(gap.cum_sum().over("symbol").alias("run"))
    .with_columns(pl.len().over("symbol", "run").alias("run_len"))
    .filter(pl.col("run_len") == pl.col("run_len").max().over("symbol"))
)
# 序列与自身的相关性按定义为 1；若画出该柱，其他所有柱都会显得更矮
acf = panel_acf(unbroken, entity_col="symbol", value_col=PREMIUM, max_lags=ACF_LAGS)
drawn = acf.filter(pl.col("lag") > 0)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.axhspan(
    -acf["band"][0],
    acf["band"][0],
    color=COLORS["copper"],
    alpha=0.35,
    zorder=0,
    label="range expected from no information",
)
ax.fill_between(
    drawn["lag"],
    drawn["acf_p10"],
    drawn["acf_p90"],
    color=COLORS["blue"],
    alpha=0.15,
    label="10th to 90th percentile across contracts",
)
ax.bar(drawn["lag"], drawn["acf"], color=COLORS["blue"], width=0.7)
ax.set_xlabel("Settlements between the two readings")
ax.set_ylabel("Correlation with the contract's own past")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
add_message_title(
    ax,
    "Premium persistence outlasts every horizon the labels declare",
    subtitle="Mean within-contract autocorrelation, shaded 10th-90th percentile across contracts",
)
show_with_alt(
    fig,
    "Bars of the mean within-contract autocorrelation of the premium index against lag, from one "
    "settlement to sixty-three. The first bar is about 0.48, the next few fall to about 0.40, and "
    "the decay is slow from there to roughly 0.22 at the longest lag drawn. A shaded band for the "
    "10th to 90th percentile across contracts runs from about 0.68 down to about 0.42 at its "
    "upper edge and is wide throughout. A narrow strip around zero marks the range expected from "
    "no information, and every bar sits far above it, so persistence outlasts both the 8-hour and "
    "the 24-hour label horizon.",
)

# %% [markdown]
# 横截面组合还要求同一时点的合约之间存在差异，因此先在结算时点计算分位数，再汇总为日中位数：若先汇总，各合约的水平差异会被并入阴影带。

# %%
BANDS = (("lo", 0.1), ("mid", 0.5), ("hi", 0.9))
spread = (
    research.group_by("timestamp")
    .agg(pl.col(PREMIUM).quantile(q).mul(1e4).alias(name) for name, q in BANDS)
    .group_by(pl.col("timestamp").dt.truncate("1d").alias("day"))
    .agg(pl.col(name).median() for name, _ in BANDS)
    .sort("day")
    .drop_nulls()
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.fill_between(
    spread["day"],
    spread["lo"],
    spread["hi"],
    color=COLORS["blue"],
    alpha=0.25,
    label="10th to 90th percentile of contracts",
)
ax.plot(spread["day"], spread["mid"], color=COLORS["blue"], lw=0.8, label="median contract")
zero_line(ax)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylabel("Premium index (bps of the tracked index)")
add_message_title(
    ax,
    "The premium moves as a common level more than contracts disperse",
    subtitle="Cross-sectional quantiles at each funding timestamp, shown at their daily median",
)
show_with_alt(
    fig,
    "The 10th to 90th percentile of the premium index across contracts at each funding timestamp, "
    "shaded, with the median contract drawn through it, both thinned to a daily median. Through "
    "2020 and 2021 the median swings between roughly minus 20 and plus 40 basis points and the "
    "band moves with it rather than around it. From 2022 the whole picture narrows to within a "
    "few basis points of zero, apart from isolated spikes to about minus 35, and turns positive "
    "again through late 2023. The band is narrow relative to how far the median travels, which is "
    "the level a long-short book cancels.",
)

# %% [markdown]
# <a id="b5-move-scale-against-cost"></a>
#
# ### B.5 变动幅度与成本的比较
#
# 该比率以主预测期的绝对变动中位数除以 taker 往返费用；非主要合约适用这一费率档位。它不说明这种变动是否可预测。

# %%
primary = moves[f"h{HORIZONS[0]}"].drop_nulls()
print(
    f"Round trip {MAKER_RT} bps at maker and {TAKER_RT} bps at taker | median {HORIZONS[0]}-hour "
    f"move {primary.median():.0f} bps, ratio {primary.median() / TAKER_RT:.0f}x, share above the "
    f"taker round trip {(primary > TAKER_RT).mean():.3f}"
)

# %% [markdown] tags=["results"]
# maker 往返费用为 4 bps，taker 往返费用为 8 bps。8 小时绝对变动的中位数为 138 bps，是 taker 往返费用的 17 倍；有 0.963 的变动幅度超过该费用。分子是不带方向的绝对幅度，因此它只界定预测可能利用的空间，并不说明预测是否存在。

# %% [markdown]
# <a id="c-design-decisions"></a>
#
# ## C. 设计决策
#
# <a id="c1-cadence"></a>
#
# ### C.1 决策频率
#
# `setup.yaml::decision.cadence` 将再平衡安排在资金费率网格上，并在资金费率时间戳执行。这是信息可用的时间安排，而不是要搜索的超参数：只有周期结算时才会产生新的溢价观测，因此在两次结算之间作出决策，只会重复读取同一溢价并为它支付两次成本。B.4 的结果支持至少持有一个周期。
#
# <a id="c2-kill-conditions"></a>
#
# ### C.2 停止条件
#
# 有四项可证伪的检查点会促使重新设计策略，并在相应证据所在处检验：第 16 章检查手续费是否抹去了总收益；第 7 章通过信息系数检查溢价是否能预测到下一个资金费率时间戳；检查交易所是否更改资金费率公式、上限或结算间隔，以致训练分布描述的产品已不复存在；第 17 章检查等权横截面组合是否具有更高的 Sharpe。
#
# <a id="c3-mapping-class"></a>
#
# ### C.3 映射类别
#
# `setup.yaml::mapping.class` 按溢价为合约排序，并持有多空两侧；永续合约允许从任一方向持仓，而这样做会抵消 B.4 显示占溢价主要部分的共同水平。仓位采用等权或风险平价：第 16 章固定为等权，第 17 章会搜索其余方案。

# %% [markdown]
# <a id="d-walk-forward-structure"></a>
#
# ## D. 滚动前推结构
#
# <a id="d1-effective-sample-size"></a>
#
# ### D.1 有效样本量
#
# 评估消耗的是独立观测，而不是数据行数。将 B.4 平均曲线的初始正序列求和，可得积分自相关时间，即一个独立溢价观测相当于多少个资金费率周期——这里针对的是单个合约自身的溢价序列，而非投资组合跨合约作出的决策。本例的序列始终为正，因此下方的数量是上限。

# %%
curve = acf["acf"].to_numpy()
pairs = curve[1::2][: len(curve[2::2])] + curve[2::2]
turns = np.flatnonzero(pairs <= 0)
tau = 1 + 2 * pairs[: turns[0] if turns.size else len(pairs)].sum()
raw_periods = SETUP["evaluation"]["periods_per_year"] * 24 // BAR_HOURS
print(
    f"Funding timestamps {len(breadth):,} | contracts per timestamp {breadth['n'].mean():.1f} | "
    f"integrated autocorrelation {tau:.0f} funding periods, so at most {raw_periods / tau:.0f} "
    f"independent premium observations per contract a year against {raw_periods:,} settlements"
)

# %% [markdown]
# <a id="d2-fold-demonstration"></a>
#
# ### D.2 交叉验证折示例
#
# 滚动前推切分会把开发期分成连续区块：先是模型拟合所用的*训练*窗口，然后是计算模型得分的*验证*窗口；这两者作为一组向前滑动，形成下一折。二者之间有一个*清除间隔*，该区间的数据不会用于训练或验证。设置间隔是因为标签描述未来：训练期最后时点计算出的目标值，要到数小时后才确定；如果没有这段间隔，其确定时点就会落入验证期，模型得分便部分基于模型已经拟合过的数据。
#
# `generate_cv_splits` 根据 `setup.yaml::evaluation` 中的窗口宽度和标签缓冲区确定这些边界；图中直接绘制其返回的边界，而非重新计算，因此图示与实际交叉验证折不会不一致。
#
# 切分器接收完整样本，包括留出集，并依据 `evaluation.holdout_start` 自行应用留出边界；后续各阶段也采用同样做法。若先裁剪数据，大多数折的首个训练结算时点都会偏移，图中展示的训练窗口就不再是流水线实际使用的窗口。切分器按时间顺序为折编号，因此第 0 折最早，编号最高的一折结束于留出集边界。图中从最早一折开始绘制，并标注相应编号，因此编号随日期递增；后续各阶段打印的编号也相同。
#
# 图中绘制的是主标签 `labels.buffer` 对应的缓冲区。预测期最长的已声明变体 `fwd_ret_24h` 要到三个结算时点后才确定，并在 `labels.variant_buffers` 中配置了更宽的缓冲区；图中显示的是主标签的间隔，而针对该变体构建的折会使用相应增宽的间隔。

# %%
splits = generate_cv_splits(
    bars.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    date_col="timestamp",
)
last_val = max(split["val_end"] for split in splits)
assert len(splits) == SETUP["evaluation"]["n_splits"], "fold count differs from setup.yaml"
holdout_opens = pd.Timestamp(HOLDOUT_START, tz="UTC")
assert last_val + LABEL_BUFFER_DELTA < holdout_opens, "a fold's last label reaches the holdout"
BUFFER_SLOTS = int(LABEL_BUFFER_DELTA / pd.Timedelta(hours=BAR_HOURS))
purged = {
    int((s["val_start"] - s["train_end"]) / pd.Timedelta(hours=BAR_HOURS)) - 1 for s in splits
}
assert purged == {BUFFER_SLOTS}, (
    f"{sorted(purged)} settlements purged, not the {BUFFER_SLOTS} the {LABEL_BUFFER} buffer needs"
)
widths = {
    ((s["train_end"] - s["train_start"]).days, (s["val_end"] - s["val_start"]).days) for s in splits
}
assert len(widths) == 1, f"folds differ in width: {sorted(widths)}"
train_days, val_days = widths.pop()
print(
    f"{len(splits)} folds | training {train_days} days and validating {val_days} days each | "
    f"{purged.pop()} settlement purged between them, matching the {LABEL_BUFFER} label buffer"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fold_timeline(ax, splits, holdout=(HOLDOUT_START, HOLDOUT_END))
add_message_title(
    ax,
    "Folds roll forward and stop short of the holdout",
    subtitle="Boundaries as generate_cv_splits returned them; the one-settlement purge is too narrow to see",
)
show_with_alt(
    fig,
    "Two horizontal fold bars against a date axis. Fold 1 trains from the start of 2020 to the "
    "end of 2021 and validates through 2022; fold 0 trains from the start of 2021 to the end of "
    "2022 and validates through 2023, so the pair slides forward by one year and the later fold "
    "carries the higher position on the axis while holding the lower number. A shaded holdout "
    "block covers 2024 and 2025 and neither validation window reaches it. The one-settlement "
    "purge gap between each training and validation window is present in the legend and too "
    "narrow to resolve at this scale.",
)

# %% [markdown]
# <a id="e-derived-artifacts"></a>
#
# ## E. 派生产物
#
# 本 notebook 不写入任何内容。`setup.yaml::universe.symbols` 固定了合约清单，且加载器不会为合约上市前的时段生成数据行，因此后续 notebook 无需再通过资格表筛选；面板本身已经只包含可能交易的合约。

# %% [markdown]
# <a id="f-findings-vs-setupyaml"></a>
#
# ## F. 发现与 `setup.yaml` 对照
#
# 下表将每项声明的设置与本 notebook 中的依据对应起来，并说明读者在使用自己的数据时，应在何种条件下修改该设置。
#
# | 参数 | 依据 | 调整条件 |
# |---|---|---|
# | `universe.symbols`, `backtest.sweep.top_k_grid` | B.2 的横截面宽度与双侧各持有 10 个合约所需数量的比较 | 横截面宽度低于组合所需数量；本例中，每个结算时点的宽度都低于 top-10 配置所需数量 |
# | `decision.cadence` | B.3 的超越曲线、B.4 的持续性 | 价格变动不再覆盖往返费用，或溢价在一个资金费率周期内衰减 |
# | `costs.fee_schedule` | B.3 中声明的两档往返费用 | 交易所调整费率档位，或某合约被划入另一档 |
# | `evaluation.n_splits` | D.1 的独立观测数、D.2 的切分边界 | 交叉验证折不再适配开发窗口 |

# %%
print(
    f"universe.n_assets {SETUP['universe']['n_assets']}, breadth {breadth['n'].min()} to "
    f"{breadth['n'].max()}, under the floor of {BREADTH_FLOOR} on "
    f"{breadth.filter(pl.col('n') < BREADTH_FLOOR).height:,} of {len(breadth):,} timestamps\n"
    f"decision.cadence {SETUP['decision']['cadence']} | labels.primary {PRIMARY_LABEL}\n"
    f"evaluation.n_splits {SETUP['evaluation']['n_splits']}, generated {len(splits)}, last "
    f"validation ends {last_val.date()}, holdout untouched"
)

# %% [markdown] tags=["results"]
# 声明的投资范围包含 19 个合约。资金费率结算时点的横截面宽度为 2 至 19；在全部 4,382 个时点上，它都低于最大组合所需的 20 个，因此开发窗口内的 top-10 网格项无法在任何时点填满多空两侧。共生成两折，最后一折的验证期于 2023-12-31 结束。积分自相关时间为 37 个资金费率周期，因此每个合约每年最多有 30 个独立溢价观测，而原始结算次数为 1,095。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在策略允许交易的时点统计面板宽度。**合约从各自的上市日期开始进入面板，因此宽度有历史变化；策略所需的组合规模必须在每个交易时点都能被当时的合约数容纳，而非只看平均值。
# 2. **在每个实体内部、连续区间上计算面板自相关。**将合约堆叠会测到它们历史相接的位置；按行计算滞后则会跨越数据缺口。
# 3. **在相信样本量之前，先把持续性换算为观测数量。**如果初始正序列超出了图中绘制的滞后阶数，应将该数量视为上限。
# 4. **将共同水平与横截面离散程度分开。**多空两侧会抵消排序读数中的共同水平；本例中，共同水平占了更大的部分。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 合约清单是固定的，且是在已知哪些永续合约仍持续上市的情况下选出的，因此存在选择偏差和退市偏差；最早几折的横截面也窄得多。
# - 成本只包含交易所公布的手续费；滑点和入场价差需要名义交易额，应在成本阶段加入。资金费率本身不计入成本：策略持有的是价格变动，而非赚取资金转移，因此标签和已登记回测衡量的是扣除手续费后的价格变动，溢价则作为特征使用。第 13 章会在登记表之外，加入官方结算数据并再次重放所选配置，以单独展示这笔资金转移的价值。
#
# **下一步**：在此开发窗口上，按已声明的预测期构建标签。
