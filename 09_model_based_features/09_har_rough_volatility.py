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
# <a id="har-and-rough-volatility"></a>
#
# # HAR 与粗糙波动率
#
# **第 9 章 | 第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# 前一 Notebook 中的 GARCH 模型只有一种记忆方式：通过单一衰减率控制冲击持续时间。本 Notebook 讨论该
# 模型无法表示的两个方面。**异质自回归模型（HAR）**认为，日频、周频和月频交易者各有不同，因此用三个
# 期限共同取代单一衰减率。**粗糙度**关注另一个问题：不是波动率会记住多久，而是波动率路径有多锯齿；
# 真实市场的路径比过去三十年标准模型所假定的更为粗糙。
#
# 这两个方面都需要先测量波动率；本 Notebook 前三分之一的内容将介绍如何正确进行测量。
#
# **学习目标**
#
# - 从交易时段内的数据计算波动率，并用它检验仅使用日线数据的估计量实际测量的内容。
# - 拟合一个涵盖三个期限的波动率模型，并将其系数解读为哪些期限驱动了当前水平。
# - 针对该模型自变量之间的重叠，校正其标准误。
# - 估计序列随时间变化的粗糙程度，并分别应用于收益和波动率，理解二者反映的是不同特征。
#
# **书中对应内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **前置条件**
#
# 先阅读 `08_garch_volatility`，了解条件波动率和持久性的含义。第 8 章介绍了本 Notebook 要检验的
# 区间估计量。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""HAR 与粗糙波动率：多期限波动率和 Hurst 指数。"""

import warnings

import exchange_calendars as xcals
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from arch import arch_model
from IPython.display import display
from ml4t.engineer.features.regime import hurst_exponent
from ml4t.engineer.features.volatility import (
    garman_klass_volatility,
    parkinson_volatility,
    realized_volatility,
    rogers_satchell_volatility,
    yang_zhang_volatility,
)
from pandas.errors import PerformanceWarning
from scipy import stats

from data import load_etfs, load_nasdaq100_bars
from utils.style import COLORS, FIGSIZE, show_with_alt

# 构造交易所时段索引时会逐项应用日期偏移量，因此 pandas 会重复报告二十次速度较慢的警告。该提示仅
# 针对日历索引的构建效率。
warnings.filterwarnings(
    "ignore", category=PerformanceWarning, module="exchange_calendars.exchange_calendar"
)

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
INTRADAY_SYMBOL = "AAPL"
DAILY_SYMBOL = "SPY"
MINIMUM_BARS_PER_SESSION = 360  # 完整交易时段约有 390 根一分钟 bar
EXCHANGE = "XNYS"  # 用于判定哪些日期属于交易时段的交易所日历
SESSIONS_PER_YEAR = 252
ROLLING_WINDOW = 20  # 下方各滚动均值的交易时段数：约一个月

# %% [markdown]
# <a id="part-1-what-volatility-is-being-measured"></a>
#
# # 第一部分：这里测量的“波动率”指什么
#
# 本 Notebook 的所有模型均基于“已实现波动率”这一序列，而这个名称可能指几种不同量。最严格的定义
# 来自交易时段内的数据：计算一个交易时段中每分钟收益的平方和。该总和用于估计该时段方差，bar 频率越高，
# 估计误差越小。
#
# $$RV_t = \sum_{i=1}^{M} r_{t,i}^2$$
#
# 它测量的仅是**交易时段**。这一点须先明确，因为日频估计量的目标是整日。本节将在同时具备日内和日频
# 数据的标的上说明二者的关系，并指出过程中发现的两个数据陷阱。

# %%
minute_bars = (
    load_nasdaq100_bars(symbols=[INTRADAY_SYMBOL], include_microstructure=True, lazy=True)
    .filter((pl.col("time") >= "09:30") & (pl.col("time") < "16:00"))
    .select(["date", "time", "first_trade_price", "last_trade_price"])
    .collect()
    .sort(["date", "time"])
)

print(
    f"{INTRADAY_SYMBOL} minute bars: {minute_bars.height:,} rows over "
    f"{minute_bars['date'].n_unique()} sessions, "
    f"{minute_bars['date'].min()} to {minute_bars['date'].max()}"
)

# %% [markdown]
# 上方单元格中有两个选择值得明确说明。收益基于每分钟的**最后成交价**计算，而非该分钟的成交量加权
# 均价。成交量加权均价是整分钟的平均值，因此由此得到的序列比实际价格更平滑，基于它计算的平方收益也会
# 低估方差。在本样本中，两者差异不小。
#
# 此外，bar 仅覆盖 09:30 至 16:00，因此下方求和测量的是交易时段内方差。一个交易时段收盘至下一个时段
# 开盘之间的变化是另一个量，需单独测量。
#
# 下方单元格中有三个关键细节。交易时段的开盘价和收盘价取自原始加载的 bar，而非经过筛选、只保留有
# 前序收盘价的分钟数据。若从这类筛选后数据中读取开盘价，实际拿到的是第二分钟价格，隔夜收益就会把开盘
# 分钟的变动一并包含进去。出于同样原因，方差和中也要包含开盘分钟自身的开盘至收盘收益；否则，求和所
# 覆盖的分钟数会比用于比较的交易时段收益少一分钟。
#
# 只有当两行对应交易所日历上的连续交易时段时，二者之间的收益才是隔夜收益。bar 数量无法确认这一点，
# 两个日期相隔的日历天数也无法确认：若周二的数据缺失，周一至周三虽相隔三天，间隔中仍包含整个周二的
# 交易时段。应使用交易所日历独立判断哪些日期为交易时段，并要求每对日期在日历上相隔一个交易时段；这样
# 既能正确处理节假日周末，也能排除缺失的工作日。缩减测试夹具中包含不连续的数据块，未经检查的间隔可能
# 长达数周。

# %%
boundaries = (
    minute_bars.group_by("date")
    .agg(
        session_open=pl.col("first_trade_price").first(),
        session_close=pl.col("last_trade_price").last(),
        bars=pl.len(),
    )
    .sort("date")
)

variances = (
    minute_bars.with_columns(
        # 每个交易时段的第一根 bar 没有前序收盘价。若将其删除，方差和会漏掉开盘分钟，而汇总的开盘至
        # 收盘收益却包含该分钟。因此方差和中应包含开盘分钟自身的开盘至收盘收益。
        minute_return=pl.when(pl.col("last_trade_price").log().diff().over("date").is_null())
        .then((pl.col("last_trade_price") / pl.col("first_trade_price")).log())
        .otherwise(pl.col("last_trade_price").log().diff().over("date"))
    )
    .group_by("date")
    .agg(minute_variance=pl.col("minute_return").pow(2).sum())
)

exchange_sessions = xcals.get_calendar(EXCHANGE).sessions_in_range(
    minute_bars["date"].min(), minute_bars["date"].max()
)
session_numbers = pl.DataFrame(
    {
        "date": pl.Series("date", exchange_sessions).cast(pl.Date),
        "session_number": np.arange(len(exchange_sessions), dtype=np.int64),
    }
)

intraday = (
    boundaries.join(variances, on="date", how="left")
    .join(session_numbers, on="date", how="inner")
    .sort("date")
    .with_columns(
        previous_close=pl.col("session_close").shift(1),
        previous_bars=pl.col("bars").shift(1),
        sessions_apart=pl.col("session_number") - pl.col("session_number").shift(1),
        days_apart=(pl.col("date") - pl.col("date").shift(1)).dt.total_days(),
    )
    .with_columns(
        session_return=(pl.col("session_close") / pl.col("session_open")).log(),
        overnight_return=(pl.col("session_open") / pl.col("previous_close")).log(),
        close_to_close_return=(pl.col("session_close") / pl.col("previous_close")).log(),
    )
    .filter(
        (pl.col("bars") >= MINIMUM_BARS_PER_SESSION)
        & (pl.col("previous_bars") >= MINIMUM_BARS_PER_SESSION)
        & (pl.col("sessions_apart") == 1)
    )
    .drop_nulls()
)

print(f"Sessions kept: {intraday.height:,} of {boundaries.height}")
print(f"Exchange sessions in the sample period: {len(exchange_sessions):,}")
print(f"Longest calendar gap among the kept pairs: {intraday['days_apart'].max()} days")

# %% [markdown]
# <a id="the-first-trap-these-prices-are-not-adjusted"></a>
#
# ## 第一个陷阱：价格未经复权
#
# 若基于原始成交价格计算收盘至收盘收益，每次公司行动都会被当作价格变动。下方检查收益异常大的交易时段；
# 对该标的和时间段来说，只检测到一个。

# %%
IMPLAUSIBLE_RETURN = 0.25  # 单个交易时段的对数收益超过此值时，视为公司行动

implausible = intraday.filter(pl.col("close_to_close_return").abs() > IMPLAUSIBLE_RETURN)
print(f"Sessions with a return beyond {IMPLAUSIBLE_RETURN:.0%}: {implausible.height}")
for row in implausible.iter_rows(named=True):
    print(f"  {row['date']}: {row['close_to_close_return']:+.3f} in logs")

clean = intraday.filter(pl.col("close_to_close_return").abs() <= IMPLAUSIBLE_RETURN)

# %% [markdown]
# 只检测到一个交易时段，对应的是 1 拆 4 的股票拆分。由于拆分发生在交易时段之间，该时段内每分钟收益
# 都是真实价格变动，因此日内方差不受影响；受污染的是跨越此边界计算的指标。应记住这种非对称性：同一
# 份原始数据可能适用于某个统计量，却不适用于另一个，具体取决于统计量是否跨交易时段边界。

# %% [markdown]
# <a id="the-second-trap-a-session-is-not-a-day"></a>
#
# ## 第二个陷阱：交易时段不等于自然日
#
# 收盘至收盘收益严格等于隔夜变动加上随后交易时段的变动，因为二者都以对数收益表示。因此下方恒等式
# 的每一项都精确成立，不涉及近似：
#
# $$\mathbb{E}[r_{cc}^2] = \mathbb{E}[r_{on}^2] + \mathbb{E}[r_{oc}^2]
#   + 2\,\mathbb{E}[r_{on} r_{oc}]$$
#
# 其中 $r_{oc}$ 是该交易时段的**汇总**开盘至收盘收益。它与基于分钟 bar 计算的已实现方差不是同一个
# 量：已实现方差是分钟收益的平方和，而汇总收益的平方则是这些收益之和的平方，因此二者相差所有分钟之间
# 的交叉乘积。下方将二者分别报告，因为它们回答不同问题；混为一谈会让分解看起来精确，实则并非如此。

# %%
annualize = np.sqrt(SESSIONS_PER_YEAR)

overnight_variance = float((clean["overnight_return"] ** 2).mean())
session_aggregate_variance = float((clean["session_return"] ** 2).mean())
cross_product = float((clean["overnight_return"] * clean["session_return"]).mean())
close_to_close_variance = float((clean["close_to_close_return"] ** 2).mean())
realized_variance = float(clean["minute_variance"].mean())

display(
    pd.DataFrame(
        [
            {"term": "overnight, squared", "value": overnight_variance},
            {"term": "session open to close, squared", "value": session_aggregate_variance},
            {"term": "twice their cross-product", "value": 2 * cross_product},
            {
                "term": "the three added",
                "value": overnight_variance + session_aggregate_variance + 2 * cross_product,
            },
            {"term": "close to close, squared", "value": close_to_close_variance},
        ]
    )
)
print(
    f"Share of the daily square that happens overnight: {overnight_variance / close_to_close_variance:.1%}"
)
print(f"Session variance minute by minute: {np.sqrt(realized_variance) * annualize:.4f} annualized")
print(
    "Session variance from the aggregate open-to-close return: "
    f"{np.sqrt(session_aggregate_variance) * annualize:.4f} annualized"
)
print(f"Ratio of the two: {realized_variance / session_aggregate_variance:.3f}")

# %% [markdown]
# 恒等式精确到最后一位，这一点本就应当如此；它的价值在于展示各项的大小。对于每天开市六个半小时的
# 标的，隔夜收益平方占日收益平方的很大比例；交叉项则远小于前两项，因此两个组成部分之间的相关性较低。
#
# 最后的比率回答另一个问题：分钟收益平方和与汇总开盘至收盘收益的平方，都是对同一交易时段方差的估计，
# 但结果并不相同。逐分钟求和会捕捉到收盘前反转的变动，汇总收益则不会。这两种计算都没有错，模型应
# 使用哪一种，取决于其目标是否承担时段内反转风险。持仓跨越整个交易时段的策略会经历汇总结果；在时段
# 内交易的策略则会经历逐分钟波动总和。
#
# 无论采用哪一种，对比日内测量与日频估计时都必须考虑隔夜项；隔夜持仓策略承担的风险是任何日内测量
# 都无法观察到的。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

sessions = clean["date"].to_list()
ax = axes[0]
ax.plot(
    sessions,
    clean["minute_variance"].sqrt() * annualize,
    linewidth=0.7,
    color=COLORS["blue"],
    label="Trading session",
)
ax.plot(
    sessions,
    clean["overnight_return"].abs() * annualize,
    linewidth=0.5,
    alpha=0.7,
    color=COLORS["amber"],
    label="Overnight",
)
ax.set_ylabel("Annualized volatility")
ax.set_title("Two components of the same day")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(
    sessions,
    (clean["minute_variance"].sqrt() * annualize).rolling_mean(ROLLING_WINDOW),
    linewidth=1,
    color=COLORS["blue"],
    label="Trading session",
)
ax.plot(
    sessions,
    (clean["overnight_return"].abs() * annualize).rolling_mean(ROLLING_WINDOW),
    linewidth=1,
    color=COLORS["amber"],
    label="Overnight",
)
ax.set_ylabel("Annualized volatility")
ax.set_xlabel("Session")
ax.set_title(f"The same two, averaged over {ROLLING_WINDOW} sessions")
ax.legend(fontsize=7)

fig.suptitle("The market is shut for most of the day, and it moves then too")
show_with_alt(
    fig,
    "Two stacked panels sharing a time axis over two years. The top draws the session "
    "volatility measured from minute bars against the absolute overnight move, both noisy "
    "day to day, with the session series generally the larger and both spiking in March "
    "2020. The bottom draws the same two averaged over twenty sessions, where the session "
    "series stays above the overnight one throughout and the two move together.",
)

# %% [markdown]
# <a id="which-daily-estimator-to-use"></a>
#
# ## 应使用哪种日频估计量
#
# 若按准确度为估计量排序，需要有一个用相同方法测得的目标。由于上节所述原因，此处没有这样的目标：
# 日内测量覆盖交易时段，而各日频估计量测量的却是其他对象。
#
# 下方衡量的是各估计量相对于自身后向均值的**离散程度**，逐时段计算，数据来自 ETF 面板的复权日线。
# 需要明确，这并非估计量的抽样误差：底层波动率在二十个交易时段内确实会变化，因此数值包含真实变动；
# 分母中的后向均值也含有估计量自身的噪声。另外，四种估计量覆盖的区间并不相同，因为收盘至收盘估计量
# 跨越了交易时段边界，其余三种则没有。
#
# 该指标展示的是若模型读取这些特征列，它们各自会有多大波动。这是特征列本身的性质，而不是估计量准确度；
# 可据此判断使用前是否需要先做平滑处理。


# %%
def range_volatility(frame: pl.DataFrame) -> pl.DataFrame:
    """计算逐时段的 Garman-Klass 波动率，并进行年化，同时计算收盘至收盘收益。"""
    return frame.with_columns(
        log_return=pl.col("close").log().diff(),
        volatility=(
            (
                0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
                - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
            ).clip(lower_bound=0)
            * SESSIONS_PER_YEAR
        ).sqrt(),
    ).drop_nulls()


spy = (
    load_etfs(symbols=[DAILY_SYMBOL])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .select(["timestamp", "open", "high", "low", "close"])
)

per_session = spy.with_columns(
    close_to_close=(pl.col("close").log().diff().pow(2) * SESSIONS_PER_YEAR).sqrt(),
    parkinson=(
        (pl.col("high") / pl.col("low")).log().pow(2) / (4 * np.log(2)) * SESSIONS_PER_YEAR
    ).sqrt(),
    garman_klass=(
        (
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
        ).clip(lower_bound=0)
        * SESSIONS_PER_YEAR
    ).sqrt(),
    rogers_satchell=(
        (
            (pl.col("high") / pl.col("close")).log() * (pl.col("high") / pl.col("open")).log()
            + (pl.col("low") / pl.col("close")).log() * (pl.col("low") / pl.col("open")).log()
        ).clip(lower_bound=0)
        * SESSIONS_PER_YEAR
    ).sqrt(),
).drop_nulls()

ESTIMATORS = ["close_to_close", "parkinson", "garman_klass", "rogers_satchell"]

efficiency = pd.DataFrame(
    [
        {
            "estimator": name,
            "mean, annualized": per_session[name].mean(),
            "dispersion around its trailing average": float(
                (per_session[name] / per_session[name].rolling_mean(ROLLING_WINDOW))
                .drop_nulls()
                .std()
            ),
            "sessions estimated at zero": int((per_session[name] < 1e-6).sum()),
        }
        for name in ESTIMATORS
    ]
).sort_values("dispersion around its trailing average")
display(efficiency)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
smooth = per_session.select(
    [pl.col("timestamp")]
    + [pl.col(name).rolling_mean(ROLLING_WINDOW).alias(name) for name in ESTIMATORS]
).drop_nulls()
for name, color in zip(
    ESTIMATORS, [COLORS["recede"], COLORS["amber"], COLORS["blue"], COLORS["copper"]]
):
    ax.plot(smooth["timestamp"], smooth[name], linewidth=0.8, alpha=0.9, color=color, label=name)
ax.set_ylabel("Annualized volatility")
ax.set_xlabel("Session")
ax.set_title(f"Four estimators of the same thing, averaged over {ROLLING_WINDOW} sessions")
ax.legend(fontsize=7)
show_with_alt(
    fig,
    "Four volatility estimators for the same symbol, each averaged over twenty sessions and "
    "drawn over the whole sample. All four rise and fall together at the same dates and are "
    "sit almost on top of one another, with the close-to-close series the noisiest and "
    "reaching the highest peaks and the three range-based ones tighter and a little "
    "below it there.",
)

# %% [markdown]
# 收盘至收盘收益列在两项指标上都与其他估计量不同：它相对于自身均值的离散程度最大，也是唯一有相当数量
# 的交易时段估计为零的指标。若一个时段收盘价等于开盘价，无论期间发生过什么变化，收盘至收盘收益都是零。
# 使用最高价和最低价可以消除这一缺陷；第 8 章推导了各公式的效率，而非通过实测确定效率。
#
# 均值列按水平大小排列各估计量，但这一排序并不能说明哪个更准确。每个公式都对过程做了不同假设，覆盖
# 一天中的不同区间，而且本 Notebook 没有可供验证的基准值。应将其数值视为各估计量自身的尺度；将多种
# 估计量合并为一个特征前，必须先重新缩放。

# %% [markdown]
# <a id="the-librarys-versions-and-the-one-that-sees-the-gap"></a>
#
# ## 程序库中的估计方法及纳入隔夜跳空的方法
#
# `ml4t.engineer.features.volatility` 以 Polars 表达式的形式提供五种估计方法。它们按窗口而不是逐时段
# 计算，并在开平方前先对方差取平均；上方单元则先开平方，因此即使公式相同，结果也不会完全一致。二者
# 差异来自“均值的平方根”与“平方根的均值”不同；与不同估计量之间的差异相比，这一差异较小。
#
# 执行本节的一个原因，是考察第五种估计量：**Yang-Zhang** 将隔夜部分加入日内部分，因此是五种估计量中
# 唯一针对 Part 1 所分解的全天范围进行估计的方法。基于这一原因，它的数值应高于其他方法。

# %%
library = (
    per_session.with_columns(log_return=pl.col("close").log().diff())
    .with_columns(
        library_close=realized_volatility("log_return", period=ROLLING_WINDOW),
        library_parkinson=parkinson_volatility("high", "low", period=ROLLING_WINDOW),
        library_garman_klass=garman_klass_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
        library_rogers_satchell=rogers_satchell_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
        library_yang_zhang=yang_zhang_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
    )
    .drop_nulls()
)

display(
    pd.DataFrame(
        [
            {
                "expression": name.removeprefix("library_"),
                "mean, annualized": library[name].mean(),
                "sees the overnight gap": name.endswith(("close", "yang_zhang")),
            }
            for name in library.columns
            if name.startswith("library_")
        ]
    )
)

# %% [markdown]
# Yang-Zhang 与收盘至收盘估计量都会跨越交易时段边界，
# 也是仅有的两种以自然日而非交易时段为目标的估计量。其他三种纯日内估计量
# 测量范围较小，因此不应在数值水平上与前两种直接比较。这与 Part 1 的分解结论一致，也是特征集不应
# 混用这些估计量的原因。

# %% [markdown]
# <a id="part-2-three-horizons-instead-of-one"></a>
#
# # 第二部分：三个期限而非单一期限
#
# **异质自回归模型**（Corsi，2009）根据三个时间尺度的今日波动率平均值预测明日波动率：昨日值、过去
# 一周均值和过去一月均值。
#
# $$RV_{t+1} = c + \beta_d\,RV^{(d)}_t + \beta_w\,RV^{(w)}_t + \beta_m\,RV^{(m)}_t + \varepsilon_{t+1}$$
#
# 这种模型形式的依据来自经济机制，而非统计原理。不同交易频率的交易者关注不同期限的波动率，并据此
# 行动，因此市场波动是多种响应的叠加，而不是单一衰减过程。该模型是线性回归，比 GARCH 更容易拟合，
# 也更易解读：每个系数表示一个期限所占的权重。
#
# 根据 Part 1 得出的理由，自变量使用基于价格区间的估计量构造；同时每项自变量都会滞后一段时间，确保
# 回归右侧的所有信息不晚于其所预测的交易时段。

# %%
HORIZONS = {"daily": 1, "weekly": 5, "monthly": 22}

spy = (
    load_etfs(symbols=[DAILY_SYMBOL])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .select(["timestamp", "open", "high", "low", "close"])
)


def range_volatility(frame: pl.DataFrame) -> pl.DataFrame:
    """计算逐时段 Garman-Klass 波动率并进行年化，同时计算收盘至收盘收益。"""
    return frame.with_columns(
        log_return=pl.col("close").log().diff(),
        volatility=(
            (
                0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
                - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
            ).clip(lower_bound=0)
            * SESSIONS_PER_YEAR
        ).sqrt(),
    ).drop_nulls()


def har_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """将三个滞后均值和下一时段波动率合并为一张表。"""
    return (
        frame.with_columns(
            [
                pl.col("volatility").shift(1).rolling_mean(length).alias(name)
                for name, length in HORIZONS.items()
            ]
        )
        .rename({"volatility": "target"})
        .drop_nulls()
    )


spy_volatility = range_volatility(spy)
har = har_frame(spy_volatility)
print(f"{DAILY_SYMBOL}: {spy_volatility.height:,} sessions, {har.height:,} usable for the model")
display(har.select(["timestamp", *HORIZONS, "target"]).tail(3))

# %% [markdown]
# <a id="fitting-it-and-correcting-the-standard-errors"></a>
#
# ## 拟合模型并校正标准误
#
# 回归采用普通最小二乘法。教科书中的标准误假定残差同方差且无序列相关，但在波动率序列上，这两个假设
# 均不可靠：波动率几乎按定义就具有异方差；若动态设定错误，残差中也会留下自相关。
#
# 需要区分重叠自变量的影响及其不意味着的内容。周度和月度自变量是滚动均值，因此相邻行共享大部分输入；
# 这会使不同观测行的*自变量*相关，而普通最小二乘可处理这一点。但它本身并不会使*残差*产生相关性：
# 若模型设定正确，此类模型仍可有独立创新。因此，重叠是需要核验的理由，并非问题必然存在的证明。
#
# 下方对相同系数计算四种标准误。之所以是四种而非两种，是因为要单独检验一种假设放宽的影响，就需固定
# 其他估计设置。教科书标准误假定残差同方差且无序列相关；`HC3` 通过杠杆值调整放宽第一项假设。最后
# 两种均为 **Newey-West** 估计量：一种使用零阶滞后窗口，另一种使用模型中最长期限作为窗口，以覆盖
# 自变量重叠可能引入的依赖关系。这两种方法仅滞后窗口不同，因此其比率反映了滞后协方差项的贡献；`HC3`
# 与教科书标准误的对比，则单独衡量异方差的影响。

# %%
NEWEY_WEST_LAGS = max(HORIZONS.values())


def fit_har(frame: pl.DataFrame):
    """使用覆盖最长重叠期限的 Newey-West 标准误拟合 OLS。"""
    design = sm.add_constant(frame.select(list(HORIZONS)).to_pandas())
    return sm.OLS(frame["target"].to_numpy(), design).fit(
        cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS}
    )


design = sm.add_constant(har.select(list(HORIZONS)).to_pandas())
target = har["target"].to_numpy()

har_fit = fit_har(har)
plain_fit = sm.OLS(target, design).fit()
leverage_fit = sm.OLS(target, design).fit(cov_type="HC3")
zero_lag_fit = sm.OLS(target, design).fit(cov_type="HAC", cov_kwds={"maxlags": 0})

display(
    pd.DataFrame(
        {
            "coefficient": har_fit.params,
            "standard error, textbook": plain_fit.bse,
            "standard error, HC3": leverage_fit.bse,
            "standard error, Newey-West at zero lags": zero_lag_fit.bse,
            f"standard error, Newey-West at {NEWEY_WEST_LAGS} lags": har_fit.bse,
            "ratio, HC3 to textbook": leverage_fit.bse / plain_fit.bse,
            "ratio, the two Newey-West columns": har_fit.bse / zero_lag_fit.bse,
        }
    )
)
print(f"R-squared: {har_fit.rsquared:.4f}")

# %% [markdown]
# 系数本身没有变化；变化的是拟合结果报告的置信程度，而两个比率列则说明了这种变化来自何处。
#
# 第一个比率单独衡量异方差的影响。第二个比率在其他设置不变时衡量滞后窗口的影响。该比率接近 1，表示
# 滞后协方差项对零阶滞后版本影响不大；这是对估计量的说明，而非对残差的说明，因为 Newey-West 在窗口
# 内累加的是自变量与残差乘积的协方差，而非残差本身的协方差。即使残差存在序列相关，只要这些乘积彼此
# 近似不相关，也会得到相同比率。
#
# 系数本身是拟合 HAR 而不是 GARCH 的理由。每个系数都是模型赋予一个期限的权重，其相对大小表示当前
# 水平由哪个期限驱动，这一信息可以用于决策。GARCH 用一个衰减率回答相同的预测问题，却不提供这种分解。
#
# 解读系数时需注意两点。首先，系数不受正值约束；某个期限上的系数为负，通常表示它与另一期限共线，
# 而非该期限的波动率预测下一时段波动率更低。其次，对于持久性强的序列，三项系数之和接近 1，因此
# 一项增加通常对应另一项减少；应将三项系数放在一起解读。

# %% [markdown]
# <a id="against-garch-out-of-sample"></a>
#
# ## 在样本外与 GARCH 比较
#
# 两个模型都在相同训练数据块上拟合，并在相同测试数据块上进行一步预测。首先需要说明，它们预测的并非
# 完全相同的量：HAR 的目标是其构造所依据的区间波动率，而 GARCH 的目标是收盘至收盘收益的方差。因此，
# 二者数值水平的差异与预测质量无关，下方误差度量也包含这一差异。

# %%
TRAIN_FRACTION = 0.7

split = int(har.height * TRAIN_FRACTION)
train, test = har.head(split), har.tail(har.height - split)

har_out_of_sample = fit_har(train).predict(sm.add_constant(test.select(list(HORIZONS)).to_pandas()))

returns_percent = pd.Series(
    spy_volatility["log_return"].to_numpy() * 100,
    index=pd.DatetimeIndex(spy_volatility["timestamp"].to_list()),
)
split_timestamp = pd.Timestamp(test["timestamp"][0])
garch_fit = arch_model(returns_percent, mean="Constant", vol="GARCH", p=1, q=1).fit(
    disp="off", last_obs=split_timestamp
)
origin = returns_percent.index[returns_percent.index.get_loc(split_timestamp) - 1]
garch_out_of_sample = (
    np.sqrt(garch_fit.forecast(horizon=1, start=origin, reindex=False).variance["h.1"].to_numpy())
    * np.sqrt(SESSIONS_PER_YEAR)
    / 100
)[: test.height]

actual = test["target"].to_numpy()
display(
    pd.DataFrame(
        [
            {
                "model": name,
                "root mean squared error": float(np.sqrt(np.mean((forecast - actual) ** 2))),
                "mean absolute error": float(np.mean(np.abs(forecast - actual))),
                "mean forecast": float(np.mean(forecast)),
                "correlation with the target": float(np.corrcoef(forecast, actual)[0, 1]),
            }
            for name, forecast in [
                ("HAR", har_out_of_sample.to_numpy()),
                ("GARCH", garch_out_of_sample),
            ]
        ]
        + [{"model": "the target itself", "mean forecast": float(np.mean(actual))}]
    )
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

test_sessions = test["timestamp"].to_list()
ax = axes[0]
ax.plot(test_sessions, actual, linewidth=0.5, alpha=0.6, color=COLORS["neutral"], label="Target")
ax.plot(test_sessions, har_out_of_sample, linewidth=0.9, color=COLORS["blue"], label="HAR")
ax.plot(test_sessions, garch_out_of_sample, linewidth=0.9, color=COLORS["amber"], label="GARCH")
ax.set_ylabel("Annualized volatility")
ax.set_title("One-step-ahead forecasts, parameters fitted before the block")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(test_sessions, har_out_of_sample - actual, linewidth=0.5, color=COLORS["blue"], label="HAR")
ax.plot(
    test_sessions, garch_out_of_sample - actual, linewidth=0.5, color=COLORS["amber"], label="GARCH"
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Forecast minus target")
ax.set_xlabel("Session")
ax.set_title("Errors, on the same scale")
ax.legend(fontsize=7)

fig.suptitle("Two models of the same thing, forecasting two slightly different things")
show_with_alt(
    fig,
    "Two stacked panels over the test block. The top draws the target volatility against "
    "the HAR and GARCH forecasts: both track its large movements, the HAR line sitting "
    "closer to the target and the GARCH line at a visibly higher level throughout. The "
    "bottom draws each forecast minus the target, with the GARCH errors offset above zero "
    "and both widening at the same dates.",
)

# %% [markdown]
# 应先查看平均预测值列，再看误差列。两个模型的数值水平不同，是因为它们估计的量不同；若预测值和目标值
# 的测量方式不同，直接计算平方误差会将这种差异也算作模型误差。相关系数不受数值水平差异影响，因此可
# 用于比较二者。
#
# 因此，这项比较能够得出的结论有限。它表明，基于三个滞后均值的线性回归，在跟踪已实现波动率方面与拟合
# 后的 GARCH 大致相当，但计算过程简单得多；这也是 HAR 成为已实现波动率研究标准基线的原因。

# %% [markdown]
# <a id="the-coefficients-as-features"></a>
#
# ## 将系数作为特征
#
# 在滚动窗口上重拟合，可将三个权重转为三列缓慢变化的特征；权重变化反映当前波动率由哪个期限驱动。
# 由于系数是估计而非直接观测得到的，窗口需要较长；重拟合间隔设为一个月，因为若每日重新拟合，三列
# 特征的变化大多会是估计噪声。

# %%
REFIT_WINDOW = 504  # 每次拟合读取的交易时段数：约两年
REFIT_STEP = 22  # 两次拟合之间的交易时段数：约一个月

rolling_rows = []
for start in range(0, har.height - REFIT_WINDOW, REFIT_STEP):
    window = har.slice(start, REFIT_WINDOW)
    fit = fit_har(window)
    rolling_rows.append(
        {
            "timestamp": window["timestamp"][-1],
            **{name: fit.params[name] for name in HORIZONS},
            "r_squared": fit.rsquared,
        }
    )

rolling_har = pd.DataFrame(rolling_rows).set_index("timestamp")
print(f"Refits: {len(rolling_har)}, each on {REFIT_WINDOW} sessions")

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
for name, color in zip(HORIZONS, [COLORS["blue"], COLORS["amber"], COLORS["copper"]]):
    ax.plot(rolling_har.index, rolling_har[name], linewidth=1, color=color, label=name)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Coefficient")
ax.set_title("Which horizon carries the weight, and when")
ax.legend(fontsize=7)

ax = axes[1]
ax.fill_between(rolling_har.index, 0, rolling_har["r_squared"], alpha=0.3, color=COLORS["blue"])
ax.plot(rolling_har.index, rolling_har["r_squared"], linewidth=1, color=COLORS["blue"])
ax.set_ylabel("R-squared")
ax.set_xlabel("Session the window ends")
ax.set_title("How much of the variation the fit explains")

fig.suptitle(f"Refitted every {REFIT_STEP} sessions, each fit reading {REFIT_WINDOW}")
show_with_alt(
    fig,
    "Two stacked panels over the refit dates. The top draws the three HAR coefficients, "
    "which move substantially and cross each other repeatedly; the weekly one is the "
    "largest over much of the sample, the daily one overtakes it in places, and the monthly "
    "one dips below zero in a few windows. The bottom draws the fit's R-squared, which "
    "rises and falls between about a sixth and three quarters across the sample.",
)

# %% [markdown]
# <a id="the-shape-of-the-term-structure"></a>
#
# ## 期限结构的形态
#
# 短期限波动率与长期波动率之比，能用一个数说明当前波动率高于还是低于长期水平。比值高于 1，表示近期
# 比过去一个月更波动；低于 1 则表示波动较小。该比率实际有界，每年含义相同，适合作为条件特征，原因与
# `08_garch_volatility` 对排名特征的说明相同。下图对其进行一个月平滑，因为未平滑的日比率会被分子中的
# 某个单日数据主导，达到平均值的数倍。

# %%
term_structure = (
    spy_volatility.with_columns(
        short=pl.col("volatility").rolling_mean(HORIZONS["daily"]),
        long=pl.col("volatility").rolling_mean(HORIZONS["monthly"]),
    )
    .with_columns(ratio=pl.col("short") / pl.col("long"))
    .drop_nulls()
)

frame = term_structure.select(["timestamp", "ratio"]).to_pandas().set_index("timestamp")
smoothed = frame["ratio"].rolling(HORIZONS["monthly"]).mean()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(frame.index, frame["ratio"], linewidth=0.4, alpha=0.4, color=COLORS["recede"])
ax.plot(frame.index, smoothed, linewidth=1, color=COLORS["blue"])
ax.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
ax.fill_between(
    frame.index, 1.0, smoothed, where=smoothed > 1.0, alpha=0.25, color=COLORS["copper"]
)
ax.fill_between(frame.index, 1.0, smoothed, where=smoothed <= 1.0, alpha=0.25, color=COLORS["blue"])
ax.set_ylabel("Short horizon over long")
ax.set_xlabel("Session")
ax.set_title("Volatility above its own month, and below it")
show_with_alt(
    fig,
    "The ratio of a one-session volatility to a twenty-two-session average, drawn faintly "
    "day by day with a smoothed line over it and a dashed reference at one. The smoothed "
    "line oscillates around the reference, shaded on one side when above and the other "
    "when below, with the largest excursions above during the sharpest sell-offs.",
)

# %% [markdown]
# <a id="part-3-how-jagged-is-the-path"></a>
#
# # 第三部分：路径有多粗糙
#
# **Hurst 指数** $H$ 描述序列变动幅度随测量区间长度的缩放关系。对随机游走而言，路径距离随区间长度
# 的平方根增长，即 $H = 1/2$。若高于 1/2，序列具有持续性：变动更可能沿同一方向延续，因此路径比随机
# 游走走得更远。若低于 1/2，则序列具有反持续性或**粗糙性**：变动容易反转，路径更锯齿、总行程更短。
#
# 估计前需区分两种应用。对**收益**计算时，$H$ 表示价格是趋势还是回复；在流动性较高的市场中，结果
# 通常接近 1/2，因为其他结果将意味着可交易的模式。对**对数波动率**计算时，它表示波动率路径的粗糙度。
# Gatheral、Jaisson 和 Rosenbaum（2018）发现，他们测量的所有资产都接近 1/10，远低于标准波动率模型
# 数十年来所假设的 1/2。

# %% [markdown]
# <a id="two-ways-to-estimate-it"></a>
#
# ## 两种估计方法
#
# **重标极差法**是最初的方法。将序列切分为长度为 $s$ 的窗口；在每个窗口内，计算观测相对窗口均值的
# 累积偏差，测量其极差，再除以窗口标准差。对多个窗口取平均，并在不同窗口长度上重复该步骤；平均值
# 与窗口长度在对数坐标下的斜率即为 $H$。
#
# **去趋势波动分析**执行类似计算，但不受趋势影响。它先对序列积分，再从每个窗口中去除拟合直线而非
# 仅减去均值，随后测量剩余部分。其结果对窗口长度的斜率仍是同一指数；当序列存在漂移时，该漂移会被
# 重标极差法计入估计，但不会改变此处的指数。
#
# 两种方法都在对数坐标下拟合直线，因此除指数外还需报告 $R^2$，用来检验方法所假设的缩放关系是否成立。
# 若数据点并不接近直线，从中读取的指数就不能视为有效估计。

# %%
MINIMUM_WINDOW = 10
WINDOW_GROWTH = 1.5


def window_sizes(n: int, minimum: int, maximum: int | None = None) -> list[int]:
    """以几何间距生成窗口长度，使对数坐标轴分布均匀。"""
    maximum = maximum if maximum is not None else n // 4
    sizes, size = [], minimum
    while size <= maximum:
        sizes.append(size)
        size = int(size * WINDOW_GROWTH)
    return sorted(set(sizes))


def rescaled_range(series: np.ndarray, minimum: int = 20, maximum: int | None = None):
    """通过重标极差法计算 Hurst 指数，并返回用于拟合直线的数据点。"""
    log_sizes, log_statistic = [], []
    for size in window_sizes(len(series), minimum, maximum):
        values = []
        for index in range(len(series) // size):
            window = series[index * size : (index + 1) * size]
            spread = window.std(ddof=1)
            if spread > 0:
                deviations = np.cumsum(window - window.mean())
                values.append((deviations.max() - deviations.min()) / spread)
        if values:
            log_sizes.append(np.log(size))
            log_statistic.append(np.log(np.mean(values)))
    fit = stats.linregress(log_sizes, log_statistic)
    return np.array(log_sizes), np.array(log_statistic), fit.slope, fit.rvalue**2


def detrended_fluctuation(
    series: np.ndarray, minimum: int = MINIMUM_WINDOW, maximum: int | None = None, order: int = 1
):
    """通过去趋势波动分析计算 Hurst 指数，并返回拟合数据点。"""
    profile = np.cumsum(series - series.mean())
    log_sizes, log_fluctuation = [], []
    for size in window_sizes(len(series), minimum, maximum):
        steps = np.arange(size)
        fluctuations = []
        for index in range(len(series) // size):
            segment = profile[index * size : (index + 1) * size]
            trend = np.polyval(np.polyfit(steps, segment, order), steps)
            fluctuations.append(np.sqrt(np.mean((segment - trend) ** 2)))
        if fluctuations:
            log_sizes.append(np.log(size))
            log_fluctuation.append(np.log(np.mean(fluctuations)))
    fit = stats.linregress(log_sizes, log_fluctuation)
    return np.array(log_sizes), np.array(log_fluctuation), fit.slope, fit.rvalue**2


# %% [markdown]
# <a id="the-two-series-and-what-each-one-says"></a>
#
# ## 两条序列及其各自的含义
#
# 收益直接输入。波动率则以**对数增量**的形式输入，这是粗糙波动率研究所关注的量：该研究挑战的模型
# 假设这些增量表现为随机游走，而研究结果表明事实并非如此。

# %%
returns_series = spy_volatility["log_return"].to_numpy()
log_volatility = np.log(spy_volatility["volatility"].to_numpy().clip(min=1e-10))
log_volatility_increments = np.diff(log_volatility)

estimates = []
for name, series in [
    ("returns", returns_series),
    ("log-volatility increments", log_volatility_increments),
]:
    rs_sizes, rs_values, rs_exponent, rs_fit = rescaled_range(series)
    dfa_sizes, dfa_values, dfa_exponent, dfa_fit = detrended_fluctuation(series)
    estimates.append(
        {
            "series": name,
            "H, rescaled range": rs_exponent,
            "R-squared, rescaled range": rs_fit,
            "H, detrended fluctuation": dfa_exponent,
            "R-squared, detrended fluctuation": dfa_fit,
            "_points": (rs_sizes, rs_values, dfa_sizes, dfa_values),
        }
    )

display(pd.DataFrame(estimates).drop(columns="_points"))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

for row, estimate in enumerate(estimates):
    rs_sizes, rs_values, dfa_sizes, dfa_values = estimate["_points"]
    for column, (sizes, values, exponent, label) in enumerate(
        [
            (rs_sizes, rs_values, estimate["H, rescaled range"], "Rescaled range"),
            (dfa_sizes, dfa_values, estimate["H, detrended fluctuation"], "Detrended fluctuation"),
        ]
    ):
        ax = axes[row, column]
        ax.scatter(sizes, values, s=14, color=COLORS["blue"], zorder=3)
        ax.plot(
            sizes,
            exponent * sizes + (values[0] - exponent * sizes[0]),
            linestyle="--",
            linewidth=1,
            color=COLORS["negative"],
        )
        ax.set_title(f"{label}, {estimate['series']}")
        ax.set_xlabel("Log window size")
        ax.set_ylabel("Log statistic")

fig.suptitle("The exponent is a slope, so the points have to be on a line")
show_with_alt(
    fig,
    "A two by two grid of log-log scatter plots with a dashed fitted line through each. "
    "The top row is for returns and the bottom for log-volatility increments; the left "
    "column is the rescaled range and the right the detrended fluctuation. The returns "
    "points lie close to their lines with a clear positive slope; the log-volatility "
    "points lie on much flatter lines.",
)

# %%
for estimate in estimates:
    print(
        f"{estimate['series']}: "
        f"rescaled range {estimate['H, rescaled range']:.3f}, "
        f"detrended fluctuation {estimate['H, detrended fluctuation']:.3f}, "
        f"against 0.5 for a random walk"
    )

# %% [markdown]
# 将两行结果分别与 1/2 和彼此对照。无论使用哪种估计方法，两条序列的结果都明显不同；这种差异的方向
# 就是研究发现：收益的缩放关系接近随机游走，而对数波动率增量的指数则远低于随机游走，意味着波动率
# 方向反转的频率比随机游走高得多。
#
# 这就是“粗糙”的含义，也有实际影响。多数标准波动率模型假定对数波动率服从随机游走，因此它们假定的
# 路径比数据实际展示的更平滑。波动率飙升后，这些模型回落较慢，因为模型预期当前水平会持续；但实际上，
# 下一次增量更可能反转上一次增量。
#
# 两种方法的结果不会完全一致，而且 H 并非物理常数。它们都基于少数数据点估计斜率，这些点是对重叠结构
# 的平均值，估计结果也会随所选窗口范围变化。解读指数时应同时查看对应的 $R^2$；两种方法相差几个百分点，
# 应视为噪声而非研究发现。

# %% [markdown]
# <a id="roughness-over-time"></a>
#
# ## 随时间变化的粗糙度
#
# 在滚动窗口上估计后，该指数就可以成为一列特征。对收益而言，它缓慢反映市场处于趋势还是回复状态；
# 对数波动率而言，它表示当前波动率状态有多么突发。

# %%
HURST_WINDOW = 252
HURST_STEP = 10  # 两次估计间隔的交易时段数；每个估计会对多个子窗口拟合

rolling_rows = []
for end in range(HURST_WINDOW, len(returns_series), HURST_STEP):
    _, _, returns_exponent, _ = detrended_fluctuation(
        returns_series[end - HURST_WINDOW : end], maximum=HURST_WINDOW // 4
    )
    # 增量序列比收益序列短一项，因此窗口结束索引提前一位，以覆盖相同的交易时段。
    _, _, volatility_exponent, _ = detrended_fluctuation(
        log_volatility_increments[max(0, end - HURST_WINDOW - 1) : end - 1],
        maximum=HURST_WINDOW // 4,
    )
    rolling_rows.append(
        {
            "timestamp": spy_volatility["timestamp"][end],
            "returns": returns_exponent,
            "log-volatility": volatility_exponent,
        }
    )

rolling_hurst = pd.DataFrame(rolling_rows).set_index("timestamp")
print(f"Rolling estimates: {len(rolling_hurst)}, each fitted on {HURST_WINDOW} sessions")
print(
    "Median exponent: "
    f"returns {rolling_hurst['returns'].median():.3f}, "
    f"log-volatility {rolling_hurst['log-volatility'].median():.3f}"
)
print(
    "Share of windows above one half: "
    f"returns {(rolling_hurst['returns'] > 0.5).mean():.1%}, "
    f"log-volatility {(rolling_hurst['log-volatility'] > 0.5).mean():.1%}"
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

for ax, column, color, title in [
    (axes[0], "returns", COLORS["blue"], "Returns: trending above the line, reverting below"),
    (axes[1], "log-volatility", COLORS["copper"], "Log-volatility: rough throughout"),
]:
    ax.plot(rolling_hurst.index, rolling_hurst[column], linewidth=0.9, color=color)
    ax.axhline(0.5, color=COLORS["negative"], linestyle="--", linewidth=0.7)
    ax.annotate(
        "A random walk",
        xy=(0.995, 0.5),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color=COLORS["negative"],
    )
    ax.set_ylabel("Exponent")
    ax.set_title(title)
axes[1].set_xlabel("Session the window ends")

fig.suptitle(f"The exponent on a {HURST_WINDOW}-session moving window")
show_with_alt(
    fig,
    "Two stacked panels, each drawing a rolling Hurst exponent against a dashed reference "
    "at one half. The top, for returns, oscillates around the reference and crosses it "
    "repeatedly. The bottom, for log-volatility increments, stays well below the reference "
    "throughout the sample without approaching it.",
)

# %% [markdown]
# 上方面板对应一个可用特征，下方面板则揭示市场事实。收益指数在 1/2 两侧都有分布，因此以该指数构造的
# 特征列可以区分不同时期；对数波动率指数始终远离 1/2，因此相应列几乎不能区分任何时期，其数值反映的
# 是资产类别特征，而非当前时点状态。
#
# 这是粗糙波动率研究的实际启示。该发现很重要，因为它表明标准模型假设有误；而出于同一原因，该指数
# 不是好的特征：模型在所有时期都会以同一方向出错。

# %% [markdown]
# <a id="the-library-expression-and-what-it-measures"></a>
#
# ## 程序库表达式及其测量对象
#
# `hurst_exponent` 以 Polars 表达式计算滚动估计，并接收**价格**列。这是第三种序列，与上方两种均不同：
# 它计算的是价格水平的重标极差，而非收益或波动率的重标极差。三者回答不同问题，因此结果无需一致。

# %%
library_hurst = spy.with_columns(hurst=hurst_exponent("close", period=HURST_WINDOW))
library_values = library_hurst["hurst"].drop_nulls()

display(
    pd.DataFrame(
        [
            {
                "series": "close price, library expression",
                "median": library_values.median(),
                "share above one half": float((library_values > 0.5).mean()),
            },
            {
                "series": "returns, detrended fluctuation",
                "median": rolling_hurst["returns"].median(),
                "share above one half": float((rolling_hurst["returns"] > 0.5).mean()),
            },
        ]
    )
)

# %% [markdown]
# 两种结果的差异来自输入序列，而非实现方式。若目标是价格的滚动指数，且逐个面板手动计算成本过高，
# 可使用该表达式；若要描述收益或波动率序列（本章大部分内容皆如此），则使用手动实现。

# %% [markdown]
# <a id="part-4-across-the-panel"></a>
#
# # 第四部分：面板整体分析
#
# 上方所有数值都来自单个标的。对 ETF 面板中的标的拟合相同的三个量，可判断哪些结果属于单个标的特征，
# 哪些结果反映资产类别的整体特征。

# %%
MINIMUM_PANEL_SESSIONS = 600

panel_source = (
    load_etfs()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort(["symbol", "timestamp"])
)


def panel_row(symbol: str) -> dict | None:
    """计算单个标的的 HAR 系数和两个指数；历史数据过短时返回 None。"""
    frame = panel_source.filter(pl.col("symbol") == symbol).select(
        ["timestamp", "open", "high", "low", "close"]
    )
    if frame.height < MINIMUM_PANEL_SESSIONS:
        return None

    volatility = range_volatility(frame)
    model_frame = har_frame(volatility)
    if model_frame.height < MINIMUM_PANEL_SESSIONS // 2:
        return None

    fit = fit_har(model_frame)
    increments = np.diff(np.log(volatility["volatility"].to_numpy().clip(min=1e-10)))
    _, _, returns_exponent, _ = detrended_fluctuation(volatility["log_return"].to_numpy())
    _, _, volatility_exponent, _ = detrended_fluctuation(increments)

    return {
        "symbol": symbol,
        **{name: fit.params[name] for name in HORIZONS},
        "r_squared": fit.rsquared,
        "H returns": returns_exponent,
        "H log-volatility": volatility_exponent,
    }


panel = pd.DataFrame(
    [row for symbol in panel_source["symbol"].unique().sort() if (row := panel_row(symbol))]
)
print(f"Symbols fitted: {len(panel)} of {panel_source['symbol'].n_unique()}")
display(panel.describe().loc[["mean", "std", "min", "max"]].round(4))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

ax = axes[0, 0]
for name, color in zip(HORIZONS, [COLORS["blue"], COLORS["amber"], COLORS["copper"]]):
    ax.hist(panel[name], bins=25, alpha=0.6, color=color, label=name)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
ax.set_xlabel("Coefficient")
ax.set_ylabel("Symbols")
ax.set_title("The three HAR weights across the panel")
ax.legend(fontsize=7)

ax = axes[0, 1]
ax.hist(panel["r_squared"], bins=25, color=COLORS["blue"])
ax.set_xlabel("R-squared")
ax.set_ylabel("Symbols")
ax.set_title("How much of volatility the model explains")

for ax, column, reference, title in [
    (axes[1, 0], "H returns", 0.5, "Exponent on returns"),
    (axes[1, 1], "H log-volatility", 0.5, "Exponent on log-volatility"),
]:
    ax.hist(panel[column], bins=25, color=COLORS["copper"])
    ax.axvline(reference, color=COLORS["negative"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Exponent")
    ax.set_ylabel("Symbols")
    ax.set_title(title)

fig.suptitle("What varies across symbols, and what does not")
show_with_alt(
    fig,
    "A two by two grid of histograms across the ETF panel. Top left overlays the three HAR "
    "coefficients, which occupy different and partly overlapping ranges. Top right is the "
    "R-squared, concentrated over a moderate range. Bottom left is the exponent on returns, "
    "clustered near the dashed reference at one half. Bottom right is the exponent on "
    "log-volatility, clustered far below that reference with no overlap between the two.",
)

# %%
print(
    "Exponent on returns: "
    f"median {panel['H returns'].median():.3f}, "
    f"{(panel['H returns'] > 0.5).sum()} of {len(panel)} symbols above one half"
)
print(
    "Exponent on log-volatility: "
    f"median {panel['H log-volatility'].median():.3f}, "
    f"{(panel['H log-volatility'] > 0.5).sum()} of {len(panel)} symbols above one half"
)
print(
    "HAR coefficient with the largest median: "
    + max(HORIZONS, key=lambda name: panel[name].median())
)

# %% [markdown]
# 下方两个面板回答了这次面板拟合要检验的问题。收益指数聚集在 1/2 附近，且标的分布在该值两侧，这
# 符合流动性市场的表现。所有标的的对数波动率指数都远低于 1/2，两种分布完全没有重叠，说明粗糙波动率
# 的研究发现适用于一百个资产，而非单个资产。
#
# 解读水平值前，应先将此处的收益结果与前两节滚动窗口上的结果对比。此处对每个标的的整个历史估计一次
# 指数，而前两节每次使用 252 个交易时段，两者中位数不同。指数是通过平均值拟合的斜率，估计结果会随
# 拟合所用的窗口长度范围而变化，因此两项数值回答的问题略有不同，并非对市场的判断互相矛盾。两者一致
# 的结论是：收益指数接近 1/2，而波动率指数不是。
#
# HAR 系数在标的之间的变化比两个指数都大，因此有必要逐标的保留这些系数，而不是只拟合一次。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 含义 | 是否因果 |
# |---|---|---|
# | `daily`, `weekly`, `monthly` | 三个期限上区间波动率的滞后均值 | 是 |
# | HAR 系数 | 每个期限所占的权重，在滚动窗口上重新拟合 | 是，在过去窗口上重新拟合 |
# | 期限结构比率 | 短期限与长期限之比 | 是 |
# | 收益指数 | 滚动窗口中价格的趋势或回复程度 | 是 |
# | 对数波动率指数 | 波动率路径的粗糙程度 | 是 |
#
# 此处未列出分钟 bar 计算的已实现波动率，因为只有两只标的、两年数据具备该指标；Part 1 的目的是确定
# 哪一种日频估计量可以作为它的替代值。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **有可比测量值时，应据此检验估计量。** 收盘至收盘收益平方会遗漏交易时段内先变动又反转的情况，
#    区间估计量则能捕捉；将它们与分钟 bar 测得的波动率比较，可了解各估计量的偏差大小和方向。
# 2. **HAR 的优势在于采用线性回归。** 三个滞后均值对已实现波动率的跟踪能力与拟合后的 GARCH 大致相当；
#    与 GARCH 不同的是，HAR 的每个系数都可解读为一个期限的权重。
# 3. **自变量重叠是增大标准误的理由，而非残差必然相关的证明。** 即便自变量是滚动均值，若模型设定正确，
#    创新项仍可能相互独立。若要了解放宽某个假设的影响，就只改变该假设：将相同 Newey-West 估计量的
#    滞后数从零改为模型最长期限，只在窗口长度上存在差异；使用两种不同协方差估计量进行对比无法做到这一点。
# 4. **目标测量方法不同的两个模型，不能按误差直接排序。** 应并列报告各预测值均值和目标值均值，并参考
#    不受数值水平差异影响的相关系数。
# 5. **粗糙性是市场特征，但不是好的特征列。** 面板中所有标的的对数波动率指数都远低于 1/2，这既说明
#    标准模型的假设有误，也意味着该特征列几乎无法区分标的。收益指数会在 1/2 两侧变化，更值得保留。
#
# **已知局限。** Part 1 根据日内数据的可用性选择一个标的和两年样本来比较估计量，二者未必具有代表性。
# HAR 与 GARCH 的比较只在一个日期进行一次切分。每个 Hurst 指数均通过少数平均点拟合斜率，并受窗口
# 范围选择影响，因此不同方法间几个百分点的差异不含有效信息。面板 ETF 的持仓范围也高度重叠，因此
# 一百行数据所含独立观测远少于一百个。
#
# **前一篇**：阅读 `08_garch_volatility`，了解单一期限的波动率模型。
# **下一篇**：阅读 `10_uncertainty_features`，了解将模型自身的不确定性而非估计值作为特征的方法。
