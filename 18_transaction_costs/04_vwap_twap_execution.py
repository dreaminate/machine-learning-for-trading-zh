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
# <a id="vwap-and-twap-execution-algorithms"></a>
#
# # VWAP 与 TWAP 执行算法
#
# **Docker 镜像**：`ml4t`
#
# 无法一次性发送的大额订单会被拆分成多个**子订单**，并在整个交易时段内逐步执行。决定每个时间区间发送多少的规则称为执行**计划**；其他执行方式通常会与以下两种计划进行比较：
#
# - **TWAP**（时间加权平均价格）：每个区间发送相同股数，不需要任何预测。
# - **VWAP**（成交量加权平均价格）：按市场预期在各区间的成交量比例发送股票，需要预测当天的成交量分布。
#
# 两者也都是**基准**：交易台执行表现按其平均成交价与当日实际成交量加权平均价的接近程度评分。本 notebook 构建这两种计划，使用真实分钟线估计 VWAP 所需的成交量预测，在未用于估计该预测的真实 NASDAQ-100 交易时段上运行两种计划，并比较它们对基准的跟踪程度。
#
# **学习目标**
# - 根据订单规模和交易时段生成 TWAP 计划，并根据成交量预测生成 VWAP 计划
# - 在一个时间窗口的分钟线上估计日内成交量分布，再应用于另一个窗口，以检验预测而非拟合效果
# - 在真实交易时段模拟计划的执行成本，并根据各区间实际可用成交量计收价格冲击
# - 根据多个交易时段的基准滑点分布比较两种计划，而非只看单日结果，并区分计划的偏差和离散程度
#
# **书中对应内容：**第18章第18.5节
#
# **前置条件：**阅读 [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) 了解价格冲击假设，阅读 [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb) 了解从控制
# 算法过渡到显式成本-风险优化。

# %% [markdown]
# <a id="why-twap-and-vwap"></a>
#
# ## TWAP 与 VWAP 的作用
#
# 两者都用于解决上一 notebook 所测量的问题：订单占某一区间成交量的比例越高，价格冲击越大，因此将同一订单分散到整个交易时段执行，比一次性发送成本更低。两种计划都不试图预测价格走势。执行开始前便固定计划，因此它可以审计——交易台能够据此接受评估——也可作为其他执行方式的评价基准。
#
# 两者的区别在于各自采用的假设：
#
# | 计划 | 假设 | 失效情形 |
# |---|---|---|
# | TWAP | 各时间区间同样适合交易 | 日内流动性变化，等量切片在清淡时段会占更高的成交量比例 |
# | VWAP | 当日成交量分布与近期平均形态相似 | 当日出现特殊情况，如新闻、指数事件或意外停牌 |

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
"""VWAP 与 TWAP 执行：在真实 NASDAQ-100 交易时段上的算法实现与评估。"""

from datetime import date, datetime, time, timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
EXEC_SYMBOL = "AAPL"
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
PROFILE_END_DATE = "2021-11-15"
INTERVAL_MINUTES = 15
ORDER_SHARES = 100_000
IMPACT_BPS = 5.0
SEED = 42

# %%
set_global_seeds(SEED)

SESSION_OPEN_HOUR, SESSION_OPEN_MINUTE = 9, 30
SESSION_CLOSE_HOUR = 16

# %% [markdown]
# 各项设置的作用：
#
# - `EXEC_SYMBOL` 是两种计划交易的股票。选取一个高流动性品种可使成交量分布和逐时段比较更易阅读；代码接受一个品种列表。
# - `TAQ_START_DATE` 和 `TAQ_END_DATE` 界定读取分钟线的日期范围，`PROFILE_END_DATE` 则用于划分数据。该日期及之前的交易时段用于估计成交量分布，之后的交易时段用于运行两种计划。划分依据是固定日历日期，而非样本比例，因此增加数据不会悄悄改变结果所依赖的估计窗口。
# - `INTERVAL_MINUTES` 表示发送子订单的频率。15分钟会将09:30–16:00的交易时段划分为26个区间。更细的网格能更准确地跟踪成交量分布，但会发送更多更小的订单；较粗的网格更易监控，但与分布形态的匹配度较低。
# - `ORDER_SHARES` 是母订单规模；它只通过与可用成交量的比例影响成本，而价格冲击模型正是据此计费。
# - `IMPACT_BPS` 用于缩放模拟中的平方根价格冲击：它表示订单切片等于整个区间成交量时的基点成本。这是预先设定的数值，并非根据执行记录校准所得；它会以相同方向影响两种计划的成本。

# %% [markdown]
# <a id="part-1-twap-algorithm"></a>
#
# ## Part 1：TWAP 算法
#
# **TWAP** 将订单均匀分配到各时间区间：
#
# $$\text{Trade Size}_t = \frac{\text{Total Order}}{\text{Number of Intervals}}$$
#
# 该计划只需要订单规模和区间数量，因此不像预测那样可能预测错误。它的不足是：占当日成交量2%的区间与占8%的区间会收到相同股数；根据平方根模型，前者的每股冲击成本是后者的两倍。


# %%
def build_time_grid(
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
) -> list[datetime]:
    """创建 TWAP 和 VWAP 共用的执行时钟。

    每个返回的时间戳都是*决策时点*，
    即安排切片执行的时刻，而非已结束时间区间的边界。
    切片成交量归入从该决策时点开始的区间。
    """
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    if end_time <= start_time:
        raise ValueError("end_time must be later than start_time")
    current = start_time
    times = []
    while current < end_time:
        times.append(current)
        current += timedelta(minutes=interval_minutes)
    return times


# %% [markdown]
# <a id="build-the-twap-share-schedule"></a>
#
# ### 构建 TWAP 股数计划


# %%
def build_twap_schedule(
    total_shares: int,
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
) -> pl.DataFrame:
    """将股数均匀分配到所有可用执行区间。"""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    times = build_time_grid(start_time, end_time, interval_minutes)
    n_intervals = len(times)
    shares_per_interval = total_shares // n_intervals
    remainder = total_shares % n_intervals

    schedule = []
    cumulative = 0
    for i, ts in enumerate(times):
        shares = shares_per_interval + (1 if i < remainder else 0)
        cumulative += shares
        schedule.append(
            {
                "timestamp": ts,
                "shares": shares,
                "cumulative": cumulative,
                "pct_complete": cumulative / total_shares,
            }
        )

    return pl.DataFrame(schedule)


# %% [markdown]
# <a id="target-lookup-helper"></a>
#
# ### 目标值查找辅助函数


# %%
def latest_cumulative_target(schedule: pl.DataFrame, current_time: datetime) -> int:
    """返回计划中最近一个累计目标。"""
    mask = schedule["timestamp"].to_numpy() <= current_time
    if not mask.any():
        return 0
    latest_index = int(np.flatnonzero(mask)[-1])
    return int(schedule["cumulative"].item(latest_index))


# %% [markdown]
# <a id="twap-summary-helper"></a>
#
# ### TWAP 汇总辅助函数


# %%
def summarize_twap(algo) -> dict:
    """生成简洁的 TWAP 计划摘要。"""
    return {
        "algorithm": "TWAP",
        "total_shares": algo.total_shares,
        "n_intervals": len(algo.schedule),
        "interval_minutes": algo.interval_minutes,
        "shares_per_interval": algo.total_shares // len(algo.schedule),
    }


# %% [markdown]
# <a id="twap-class-definition"></a>
#
# ### TWAP 类定义


# %%
class TWAPAlgorithm:
    """时间加权平均价格（TWAP）执行算法。"""

    def __init__(
        self, total_shares: int, start_time: datetime, end_time: datetime, interval_minutes: int = 5
    ):
        self.total_shares = total_shares
        self.start_time = start_time
        self.end_time = end_time
        self.interval_minutes = interval_minutes
        self.schedule = build_twap_schedule(
            total_shares=self.total_shares,
            start_time=self.start_time,
            end_time=self.end_time,
            interval_minutes=self.interval_minutes,
        )

    def get_target_at_time(self, current_time: datetime) -> int:
        return latest_cumulative_target(self.schedule, current_time)

    def summary(self) -> dict:
        return summarize_twap(self)


# %% [markdown]
# <a id="the-session-clock"></a>
#
# ### 交易时段时钟
#
# 下方所有计划和图表都使用相同的09:30–16:00时间网格。辅助函数会为指定交易时段构建网格，因此展示单日执行情况的坐标轴会标出该日日期，而非占位符。


# %%
def session_grid(day: date) -> tuple[datetime, datetime]:
    """返回指定日期常规交易时段的开盘和收盘时间。"""
    return (
        datetime.combine(day, time(SESSION_OPEN_HOUR, SESSION_OPEN_MINUTE)),
        datetime.combine(day, time(SESSION_CLOSE_HOUR, 0)),
    )


# %%
start, end = session_grid(date.fromisoformat(TAQ_START_DATE))

twap = TWAPAlgorithm(
    total_shares=100_000,
    start_time=start,
    end_time=end,
    interval_minutes=15,
)

print("TWAP Schedule Summary:")
for k, v in twap.summary().items():
    print(f"  {k}: {v}")

if twap.schedule["shares"].sum() != twap.total_shares:
    raise ValueError("The TWAP schedule must allocate exactly the parent order")

# %% [markdown]
# **汇总解读**：整个计划由四个数值描述，它们都不是从市场数据估计得到的。TWAP 的特点正是没有需要估计、也可能估计错误的部分。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Shares sent per interval", "Order completed"],
    vertical_spacing=0.12,
)
times = twap.schedule["timestamp"].to_list()

_ = fig.add_bar(
    x=times,
    y=twap.schedule["shares"].to_list(),
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=times,
    y=twap.schedule["pct_complete"].to_list(),
    mode="lines",
    line=dict(color=COLORS["amber"], width=2),
    row=2,
    col=1,
)
fig.update_yaxes(title_text=f"Shares per {twap.interval_minutes}-minute interval", row=1, col=1)
fig.update_yaxes(title_text="Order completed", tickformat=".0%", range=[0, 1], row=2, col=1)
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
fig.update_layout(
    title="TWAP sends the same number of shares every interval",
    height=520,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Upper panel: bars of equal height across every interval of the session. Lower panel: the "
    "resulting completion curve, a straight line from zero to fully filled.",
)

# %% [markdown]
# **发现**：上方面板中的等高柱会在下方面板形成直线。该计划在交易时段开始前就已完全确定，不使用任何市场输入，因此不会受到成交量预测错误的影响；但这也意味着它在日内清淡时段和繁忙时段以相同速率交易。

# %% [markdown]
# <a id="part-2-vwap-algorithm"></a>
#
# ## Part 2：VWAP 算法
#
# **VWAP** 与市场成交量分布相匹配：
#
# $$\text{Trade Size}_t = \text{Total Order} \times \frac{\text{Expected Volume}_t}{\text{Total Expected Volume}}$$
#
# 按预期成交量比例发送股数，可以让参与率在一天内大致保持恒定；平方根模型表明，在固定时间范围内执行固定规模订单时，这样可使总价格冲击最小。由于 VWAP 基准本身就是成交量加权平均价，该计划在构造上也会跟踪这一基准。
#
# 代价在于，该计划的效果取决于预测质量。此外，成交量分布具有可预测性，其他参与者可能预判大额 VWAP 订单并抢先交易；因此，计划的可预测性既是控制手段，也是一项风险。

# %% [markdown]
# <a id="intraday-volume-patterns-from-real-minute-bars"></a>
#
# ### 根据真实分钟线观察日内成交量模式
#
# 美国股票市场的成交量通常呈稳定的**U形**：开盘时高，午间较低，临近收盘又上升。我们不预设这一形状，而是直接从 AlgoSeek NASDAQ-100 分钟线测量，并将该分布用作 VWAP 成交量预测。数据限定在常规交易时段（09:30–16:00），再将分钟线汇总到执行网格。


# %%
def load_intraday_panel(
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    """按品种、交易时段和执行网格区间汇总分钟线。"""
    session_start = SESSION_OPEN_HOUR * 60 + SESSION_OPEN_MINUTE
    session_end = SESSION_CLOSE_HOUR * 60
    panel = (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .filter(pl.col("symbol").is_in(symbols))
        .select("timestamp", "symbol", "volume", "last_trade_price")
        .filter(pl.col("last_trade_price").is_not_null() & (pl.col("volume") > 0))
        .with_columns(
            session_date=pl.col("timestamp").dt.date(),
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(
            bucket=((pl.col("minute_of_day") - session_start) // interval_minutes).cast(pl.Int32)
        )
        .group_by("symbol", "session_date", "bucket")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
        )
        .sort("symbol", "session_date", "bucket")
        .collect()
    )
    return panel


# %%
N_BUCKETS = (
    SESSION_CLOSE_HOUR * 60 - (SESSION_OPEN_HOUR * 60 + SESSION_OPEN_MINUTE)
) // INTERVAL_MINUTES
panel = load_intraday_panel([EXEC_SYMBOL], TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)
print(
    f"Loaded {panel.height:,} interval rows for {panel['symbol'].n_unique()} symbols "
    f"across {panel['session_date'].n_unique()} sessions ({N_BUCKETS} intervals per session)"
)


# %% [markdown]
# <a id="extract-per-day-price-and-volume-paths"></a>
#
# ### 提取每日价格与成交量路径
#
# 只保留覆盖全部区间的交易时段，使每天都能得到长度为 `N_BUCKETS`、且彼此对齐的价格和成交量数组。


# %%
def day_paths(panel: pl.DataFrame, symbol: str, n_buckets: int) -> dict:
    """返回完整交易时段对应的 {session_date: (price_path, volume_path)}。"""
    sym = panel.filter(pl.col("symbol") == symbol).sort("session_date", "bucket")
    out = {}
    for d in sym["session_date"].unique().to_list():
        g = sym.filter(pl.col("session_date") == d)
        if g.height == n_buckets:
            out[d] = (g["price"].to_numpy(), g["volume"].to_numpy())
    return out


# %% [markdown]
# <a id="split-the-sessions-before-estimating-anything"></a>
#
# ### 开始估计前先划分交易时段
#
# 按设置中声明的日历日期划分交易时段：该日及之前的数据用于估计成交量分布，之后的数据用于运行两种计划。按日期而非样本比例切分，意味着以后增加数据只会延长测试窗口，而不会悄悄移动已报告结果所依据的估计窗口。

# %%
profile_symbol = EXEC_SYMBOL
paths_by_day = day_paths(panel, profile_symbol, N_BUCKETS)
all_days = sorted(paths_by_day)
profile_end_date = datetime.fromisoformat(PROFILE_END_DATE).date()
estimation_days = [day for day in all_days if day <= profile_end_date]
execution_days = [day for day in all_days if day > profile_end_date]
if not estimation_days or not execution_days:
    raise ValueError("The fixed profile boundary must leave estimation and execution sessions")

volume_matrix = np.vstack([paths_by_day[d][1] / paths_by_day[d][1].sum() for d in estimation_days])
base_curve = volume_matrix.mean(axis=0)
base_curve = base_curve / base_curve.sum()
print(
    f"{profile_symbol}: {len(estimation_days)} estimation sessions, "
    f"{len(execution_days)} execution sessions"
)

# %%
# 将测得的平均分布与每日实际实现值进行对比。
fig = go.Figure()
profile_start, profile_end = session_grid(estimation_days[0])
bucket_times = build_time_grid(profile_start, profile_end, INTERVAL_MINUTES)
for d in estimation_days:
    daily = paths_by_day[d][1] / paths_by_day[d][1].sum()
    _ = fig.add_scatter(
        x=bucket_times,
        y=daily * 100,
        mode="lines",
        line=dict(width=1, color=COLORS["silver"]),
        opacity=0.4,
        showlegend=False,
    )
_ = fig.add_scatter(
    x=bucket_times,
    y=base_curve * 100,
    mode="lines",
    name="Mean Volume %",
    line=dict(color=COLORS["blue"], width=3),
)
fig.update_layout(
    title=f"{profile_symbol} volume concentrates around the open and close",
    xaxis_title="Execution time (ET)",
    yaxis_title=f"Share of daily volume per {INTERVAL_MINUTES}-minute interval (%)",
    height=450,
)
fig.update_xaxes(tickformat="%H:%M")
show_plotly_with_alt(
    fig,
    "One faint line per estimation session showing that day's share of volume by interval, with "
    "the average across them drawn heavy on top. The average traces a U: highest at the open, "
    "falling to a midday floor, rising into the close. The individual days scatter widely around "
    "it, most so at the open.",
)

# %%
open_slice = base_curve[: max(1, N_BUCKETS // 6)]
midday_slice = base_curve[N_BUCKETS // 3 : 2 * N_BUCKETS // 3]
close_slice = base_curve[-max(1, N_BUCKETS // 6) :]
even_share = 1 / N_BUCKETS
for label, part in (
    ("Opening hour", open_slice),
    ("Midday", midday_slice),
    ("Closing hour", close_slice),
):
    print(
        f"{label:<13} {len(part):>2} intervals, {part.sum():>5.1%} of the day's volume, "
        f"{part.mean() / even_share:>4.1f}x an evenly traded interval"
    )

# %% [markdown]
# **发现**：实测分布显示成交量集中在开盘和收盘、午间较少，这是经验数据呈现的 U 形，而非预先假设的形状。每日浅色曲线围绕均值的离散程度，反映 VWAP 交易台真正面对的逐日预测不确定性；它比任何平滑参数曲线所暗示的都更大，这也正是实际 VWAP 跟踪并不完美的原因。


# %% [markdown]
# <a id="volume-curve-alignment-helper"></a>
#
# ### 成交量曲线对齐辅助函数
#
# 将输入成交量曲线重采样到执行网格，使 VWAP
# 计划能够使用任意粒度的预测数据。


# %%
def normalize_volume_curve(volume_curve: np.ndarray, n_intervals: int) -> np.ndarray:
    """将任意输入曲线匹配到目标执行网格。"""
    curve = np.asarray(volume_curve, dtype=float)
    if curve.ndim != 1 or curve.size == 0:
        raise ValueError("volume_curve must be a non-empty one-dimensional array")
    if not np.isfinite(curve).all() or (curve < 0).any() or curve.sum() <= 0:
        raise ValueError("volume_curve must contain finite nonnegative values with positive sum")
    curve = curve / curve.sum()
    if len(curve) == n_intervals:
        return curve

    aligned_curve = np.interp(
        np.linspace(0, 1, n_intervals),
        np.linspace(0, 1, len(curve)),
        curve,
    )
    return aligned_curve / aligned_curve.sum()


# %% [markdown]
# <a id="convert-a-volume-curve-into-an-execution-schedule"></a>
#
# ### 将成交量曲线转换为执行计划


# %%
def build_vwap_schedule(
    total_shares: int,
    start_time: datetime,
    end_time: datetime,
    interval_minutes: int,
    volume_curve: np.ndarray,
) -> pl.DataFrame:
    """根据预期日内成交量分布按比例分配股数。"""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    times = build_time_grid(start_time, end_time, interval_minutes)
    n_intervals = len(times)
    weights = normalize_volume_curve(volume_curve, n_intervals)
    shares_float = total_shares * weights
    shares_int = np.floor(shares_float).astype(int)

    remainder = total_shares - shares_int.sum()
    if remainder > 0:
        fractions = shares_float - shares_int
        top_idx = np.argsort(fractions)[-int(remainder) :]
        shares_int[top_idx] += 1

    cumulative = np.cumsum(shares_int)
    return pl.DataFrame(
        {
            "timestamp": times,
            "shares": shares_int,
            "volume_weight": weights,
            "cumulative": cumulative,
            "pct_complete": cumulative / total_shares,
        }
    )


# %% [markdown]
# <a id="vwap-summary-helper"></a>
#
# ### VWAP 汇总辅助函数


# %%
def summarize_vwap(algo) -> dict:
    """生成简洁的 VWAP 计划摘要。"""
    return {
        "algorithm": "VWAP",
        "total_shares": algo.total_shares,
        "n_intervals": len(algo.schedule),
        "interval_minutes": algo.interval_minutes,
        "max_shares_interval": algo.schedule["shares"].max(),
        "min_shares_interval": algo.schedule["shares"].min(),
    }


# %% [markdown]
# <a id="vwap-class-definition"></a>
#
# ### VWAP 类定义


# %%
class VWAPAlgorithm:
    """成交量加权平均价格（VWAP）执行算法。"""

    def __init__(
        self,
        total_shares: int,
        start_time: datetime,
        end_time: datetime,
        volume_curve: np.ndarray | None = None,
        interval_minutes: int = 5,
    ):
        self.total_shares = total_shares
        self.start_time = start_time
        self.end_time = end_time
        self.interval_minutes = interval_minutes
        if volume_curve is None:
            raise ValueError("VWAP requires a measured volume_curve (the empirical profile).")
        self.schedule = build_vwap_schedule(
            total_shares=self.total_shares,
            start_time=self.start_time,
            end_time=self.end_time,
            interval_minutes=self.interval_minutes,
            volume_curve=volume_curve,
        )
        self.volume_curve = self.schedule["volume_weight"].to_numpy()

    def get_target_at_time(self, current_time: datetime) -> int:
        return latest_cumulative_target(self.schedule, current_time)

    def summary(self) -> dict:
        return summarize_vwap(self)


# %%
# 由实测日内成交量分布驱动的 VWAP 计划示例。
vwap = VWAPAlgorithm(
    total_shares=ORDER_SHARES,
    start_time=start,
    end_time=end,
    volume_curve=base_curve,
    interval_minutes=15,
)

print("VWAP Schedule Summary:")
for k, v in vwap.summary().items():
    print(f"  {k}: {v}")

if vwap.schedule["shares"].sum() != vwap.total_shares:
    raise ValueError("The VWAP schedule must allocate exactly the parent order")

# %% [markdown]
# **汇总解读**：最大区间与最小区间之间的差异，是 U 形分布换算为股数后的结果。每个股数都来自预测，因此计划也会继承预测中的错误。

# %%
# 比较 TWAP 与 VWAP 计划。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Shares per Interval", "Cumulative Execution"],
    vertical_spacing=0.1,
)

# TWAP 提供中性基准。
twap_times = twap.schedule["timestamp"].to_list()
_ = fig.add_bar(
    x=twap_times,
    y=twap.schedule["shares"].to_list(),
    name="TWAP",
    marker_color=COLORS["neutral"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=twap_times,
    y=twap.schedule["pct_complete"].to_list(),
    mode="lines",
    name="TWAP Cumulative",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    row=2,
    col=1,
)

# %% [markdown]
# <a id="add-vwap-schedule-overlay"></a>
#
# #### 叠加 VWAP 计划

# %%
# VWAP 是重点考察的计划。
vwap_times = vwap.schedule["timestamp"].to_list()
_ = fig.add_bar(
    x=vwap_times,
    y=vwap.schedule["shares"].to_list(),
    name="VWAP",
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)
_ = fig.add_scatter(
    x=vwap_times,
    y=vwap.schedule["pct_complete"].to_list(),
    mode="lines",
    name="VWAP Cumulative",
    line=dict(color=COLORS["blue"], width=2),
    row=2,
    col=1,
)

fig.update_yaxes(tickformat=".0%", row=2, col=1)
fig.update_yaxes(title_text=f"Shares per {INTERVAL_MINUTES}-minute interval", row=1, col=1)
fig.update_yaxes(title_text="Order completed", row=2, col=1)
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
fig.update_layout(
    title=f"VWAP shifts {profile_symbol} shares toward the liquid open and close",
    height=600,
    barmode="group",
)
show_plotly_with_alt(
    fig,
    "Upper panel: paired bars per interval, TWAP flat and VWAP taller at the open and close and "
    "shorter through midday. Lower panel: their completion curves, TWAP a straight line and VWAP "
    "steeper at both ends and flatter in the middle.",
)

# %% [markdown]
# **发现**：VWAP 在午间低谷时段减少成交股数，将风险转移到开盘和收盘时段。与 TWAP 相比，它承担了预测风险，以期在市场流动性较弱时降低预期交易影响。

# %% [markdown]
# <a id="part-3-executing-against-a-real-trading-day"></a>
#
# ## Part 3：在真实交易日上执行
#
# 现在将 TWAP 和 VWAP 计划应用于一个真实的 NASDAQ-100 交易时段，使用真实的区间价格和成交量，并将实际执行价格与当日市场 VWAP 比较。


# %%
def shares_from_profile(profile: np.ndarray, total_shares: int) -> np.ndarray:
    """按分布比例将整数股数分配到各区间。"""
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    weights = normalize_volume_curve(profile, len(profile))
    raw = total_shares * weights
    shares = np.floor(raw).astype(int)
    remainder = total_shares - int(shares.sum())
    if remainder > 0:
        top_idx = np.argsort(raw - shares)[-remainder:]
        shares[top_idx] += 1
    return shares


# %% [markdown]
# <a id="execute-a-schedule-against-real-interval-prices-and-volumes"></a>
#
# ### 使用真实区间价格与成交量执行计划
#
# 平方根模型使用区间的**实际市场成交量**作为参与率分母：同一切片在成交量较大的区间执行，价格冲击低于午间低谷时段。这正是 VWAP 旨在利用的参与率优势。


# %%
def execute_day(
    shares: np.ndarray,
    price_path: np.ndarray,
    volume_path: np.ndarray,
    impact_bps: float,
) -> tuple[float, np.ndarray]:
    """返回某个股数计划对应的 (实际成交 VWAP, 各区间执行价格)。"""
    if not (len(shares) == len(price_path) == len(volume_path)):
        raise ValueError("shares, price_path, and volume_path must have equal length")
    if shares.sum() <= 0 or (shares < 0).any():
        raise ValueError("shares must be nonnegative with a positive total")
    if not np.isfinite(price_path).all() or not np.isfinite(volume_path).all():
        raise ValueError("price and volume paths must be finite")
    if (price_path <= 0).any() or (volume_path < 0).any():
        raise ValueError("prices must be positive and volumes nonnegative")
    interval_volume = np.maximum(volume_path.astype(float), 1.0)
    participation = np.maximum(shares, 0) / interval_volume
    impact_fraction = impact_bps / 10_000 * np.sqrt(participation)
    exec_price = price_path * (1 + impact_fraction)
    realized_vwap = float((exec_price * shares).sum() / shares.sum())
    return realized_vwap, exec_price


# %% [markdown]
# <a id="market-vwap-benchmark"></a>
#
# ### 市场 VWAP 基准
#
# 基准按各区间成交量占市场实际成交总量的比例，对观测价格加权。它只在预先确定的计划执行后用于评估。


# %%
def market_vwap_of(price_path: np.ndarray, volume_path: np.ndarray) -> float:
    """整个交易时段内实际成交价格的成交量加权平均值。"""
    if len(price_path) != len(volume_path) or len(price_path) == 0:
        raise ValueError("price_path and volume_path must have equal positive length")
    if not np.isfinite(price_path).all() or not np.isfinite(volume_path).all():
        raise ValueError("price and volume paths must be finite")
    if (price_path <= 0).any() or (volume_path < 0).any() or volume_path.sum() <= 0:
        raise ValueError("prices must be positive and volumes nonnegative with positive total")
    return float((price_path * volume_path).sum() / volume_path.sum())


# %%
# 在执行网格上构建两种计划，并在一个真实交易日上运行。
twap_shares = shares_from_profile(np.ones(N_BUCKETS), ORDER_SHARES)
vwap_shares = shares_from_profile(base_curve, ORDER_SHARES)

demo_day = execution_days[0]
demo_price, demo_volume = paths_by_day[demo_day]
demo_start, demo_end = session_grid(demo_day)
demo_times = build_time_grid(demo_start, demo_end, INTERVAL_MINUTES)

market_vwap = market_vwap_of(demo_price, demo_volume)
twap_realized, twap_exec_price = execute_day(twap_shares, demo_price, demo_volume, IMPACT_BPS)
vwap_realized, vwap_exec_price = execute_day(vwap_shares, demo_price, demo_volume, IMPACT_BPS)

twap_vs_benchmark = (twap_realized / market_vwap - 1) * 10000
vwap_vs_benchmark = (vwap_realized / market_vwap - 1) * 10000

print(f"Session: {demo_day} ({profile_symbol})")
print("=" * 50)
print(f"Market VWAP:    ${market_vwap:.4f}")
print(f"TWAP Realized:  ${twap_realized:.4f} ({twap_vs_benchmark:+.1f} bps vs VWAP)")
print(f"VWAP Realized:  ${vwap_realized:.4f} ({vwap_vs_benchmark:+.1f} bps vs VWAP)")

# %% [markdown]
# **比较解读**：两种计划在同一天交易了相同股数，因此它们之间的差距完全来自交易时点。差值符号表示各计划最终处于当日均值的哪一侧，差值大小表示偏离程度；但单个交易日的结果可能只是偶然更接近基准，因此第4部分会在所有交易日上运行计划。

# %%
# 将执行结果与真实交易时段进行对照展示。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price Path & Executions", "Cumulative Fill"],
    vertical_spacing=0.1,
)

_ = fig.add_scatter(
    x=demo_times,
    y=demo_price,
    mode="lines",
    name="Market Price",
    line=dict(color=COLORS["neutral"], width=1),
    row=1,
    col=1,
)

# %% [markdown]
# <a id="realized-benchmark-comparison"></a>
#
# #### 实际执行与基准比较

# %%
for name, value, color, dash in (
    ("Market VWAP", market_vwap, COLORS["amber"], "dash"),
    (f"TWAP realized ({twap_vs_benchmark:+.1f} bps)", twap_realized, COLORS["neutral"], "dot"),
    (f"VWAP realized ({vwap_vs_benchmark:+.1f} bps)", vwap_realized, COLORS["blue"], "dash"),
):
    fig.add_scatter(
        x=[demo_times[0], demo_times[-1]],
        y=[value, value],
        mode="lines",
        name=name,
        line=dict(color=color, width=2, dash=dash),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="cumulative-fill-comparison"></a>
#
# #### 累计成交进度比较


# %%
_ = fig.add_scatter(
    x=demo_times,
    y=np.cumsum(twap_shares) / ORDER_SHARES,
    mode="lines",
    name="TWAP Fill",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    row=2,
    col=1,
)
_ = fig.add_scatter(
    x=demo_times,
    y=np.cumsum(vwap_shares) / ORDER_SHARES,
    mode="lines",
    name="VWAP Fill",
    line=dict(color=COLORS["blue"], width=2),
    row=2,
    col=1,
)
fig.update_xaxes(title_text="Execution time (ET)", tickformat="%H:%M", row=2, col=1)
fig.update_yaxes(title_text="Execution price (USD)", tickprefix="$", row=1, col=1)
fig.update_yaxes(title_text="Order completed", tickformat=".0%", row=2, col=1)
fig.update_layout(
    title=f"Both schedules against one held-out session, {demo_day}",
    height=600,
)
show_plotly_with_alt(
    fig,
    "Upper panel: the session's price path with three horizontal lines marking the market VWAP "
    "and each schedule's realized average price. Lower panel: cumulative fill against time, with "
    "the VWAP curve steeper at the open and close and flatter through midday than the straight "
    "TWAP line.",
)

# %% [markdown]
# **图表解读**：下方面板展示各计划选择在哪些时段承担敞口。VWAP 在开盘和收盘时段完成更大比例的订单，因此日中持仓较少，更多成交发生在基准本身形成的时段。

# %% [markdown]
# <a id="part-4-cross-session-distribution"></a>
#
# ## Part 4：跨交易时段分布
#
# 单个交易时段的结果可能偶然有利于任一计划。我们在每个留出的执行时段上运行两种计划，并比较相对于当日市场 VWAP 的滑点*分布*。VWAP 使用的成交量分布是在更早的窗口中估计的，因此这是对预测的样本外检验。


# %%
def run_across_days(
    days: list,
    paths: dict,
    twap_shares: np.ndarray,
    vwap_shares: np.ndarray,
    impact_bps: float,
) -> pl.DataFrame:
    """在每个真实交易时段执行两种计划，并收集相对于 VWAP 的滑点。"""
    rows = []
    for d in days:
        price_path, volume_path = paths[d]
        mkt = market_vwap_of(price_path, volume_path)
        twap_realized, _ = execute_day(twap_shares, price_path, volume_path, impact_bps)
        vwap_realized, _ = execute_day(vwap_shares, price_path, volume_path, impact_bps)
        rows.append(
            {
                "session_date": d,
                "twap_vs_market_bps": (twap_realized / mkt - 1) * 10000,
                "vwap_vs_market_bps": (vwap_realized / mkt - 1) * 10000,
            }
        )
    return pl.DataFrame(rows)


# %%
session_results = run_across_days(
    execution_days,
    paths_by_day,
    twap_shares,
    vwap_shares,
    IMPACT_BPS,
)

# %% [markdown]
# 四项指标回答不同问题，结果可能并不一致。有符号均值表示计划是否系统性地高于或低于基准成交；标准差、平均绝对误差和最差单日结果则衡量偏离幅度，而不考虑方向。若计划在两个方向上都经常大幅偏离，其中位偏差仍可能接近零。

# %% [markdown]
# <a id="benchmark-tracking-metrics"></a>
#
# ### 基准跟踪指标
#
# 某个计划可能具有有利的有符号偏差，却仍大幅偏离基准。
# 因此，我们将偏差与基于距离的跟踪误差分开报告。


# %%
def summarize_tracking(results: pl.DataFrame) -> pl.DataFrame:
    """汇总各计划相对于市场 VWAP 的有符号偏差和偏离幅度。"""
    rows = []
    for algorithm in ("TWAP", "VWAP"):
        values = results[f"{algorithm.lower()}_vs_market_bps"].to_numpy()
        rows.append(
            {
                "algorithm": algorithm,
                "mean_bias_bps": values.mean(),
                "tracking_std_bps": values.std(ddof=1),
                "mae_bps": np.abs(values).mean(),
                "rmse_bps": np.sqrt(np.mean(values**2)),
                "worst_abs_bps": np.abs(values).max(),
            }
        )
    return pl.DataFrame(rows)


# %%
tracking_summary = summarize_tracking(session_results)
print(f"Held-out tracking summary: {session_results.height} {profile_symbol} sessions")
tracking_summary

# %%
# 可视化结果。
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=["TWAP", "VWAP"],
)

all_slippage = np.concatenate(
    [
        session_results["twap_vs_market_bps"].to_numpy(),
        session_results["vwap_vs_market_bps"].to_numpy(),
    ]
)
hist_start = float(np.floor(all_slippage.min() / 5) * 5)
hist_end = float(np.ceil(all_slippage.max() / 5) * 5)
bin_size = max(5.0, (hist_end - hist_start) / 12)

_ = fig.add_histogram(
    x=session_results["twap_vs_market_bps"].to_list(),
    xbins=dict(start=hist_start, end=hist_end, size=bin_size),
    name="TWAP",
    marker_color=COLORS["neutral"],
    row=1,
    col=1,
)

_ = fig.add_histogram(
    x=session_results["vwap_vs_market_bps"].to_list(),
    xbins=dict(start=hist_start, end=hist_end, size=bin_size),
    name="VWAP",
    marker_color=COLORS["blue"],
    row=1,
    col=2,
)

# %% [markdown]
# <a id="shared-benchmark-and-bias-markers"></a>
#
# #### 共用基准与偏差标记

# %%
# 零表示精确跟踪基准；彩色虚线表示有符号偏差。
twap_mean = session_results["twap_vs_market_bps"].mean()
vwap_mean = session_results["vwap_vs_market_bps"].mean()
for column in (1, 2):
    fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=column)

fig.add_vline(x=twap_mean, line_dash="dash", line_color=COLORS["slate"], row=1, col=1)
fig.add_vline(x=vwap_mean, line_dash="dash", line_color=COLORS["blue"], row=1, col=2)

fig.update_xaxes(title_text="Slippage vs market VWAP (bps)", range=[hist_start, hist_end])
fig.update_yaxes(title_text="Held-out sessions", row=1, col=1)
fig.update_layout(
    title="Held-out benchmark slippage, one session per observation",
    height=400,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Two histograms of slippage against market VWAP on a shared axis, TWAP on the left and VWAP "
    "on the right. Both centre near zero; the VWAP distribution is visibly narrower and its tails "
    "reach less far in both directions.",
)

# %% [markdown]
# **直方图解读**：两个面板共用坐标轴，因此分布宽度可直接比较。点线表示精确跟踪基准，虚线表示各计划自身的均值。两种分布的区别在宽度，而非中心位置；分布更窄意味着执行价格更可预测，而不是成本更低。

# %% [markdown]
# <a id="part-5-choosing-between-them-and-what-comes-after"></a>
#
# ## Part 5：如何选择，以及后续方法
#
# 选择取决于一个问题：成交量预测是否足够可靠、值得使用？流动性充足且日内模式稳定的股票适合使用 VWAP；成交稀少的品种、发生预定事件的日期，或成交量形态随新闻变化的市场则未必适合。在这些情况下，TWAP 不依赖这些条件的特性反而成为优势，而非局限。
#
# 以下三种方法分别放宽一个假设：
#
# - **自适应 VWAP** 会随交易时段推进重新估计当日剩余时间的成交量形态，而非在开盘前就固定预测。`08_ml_dynamic_execution` 实现了该方法。
# - **成交量百分比**不采用固定计划，而是始终按实际成交量的固定比例交易。这样可以精确控制参与率，却无法确定完成时间；交易清淡时订单可能无法完成。
# - **实施差额**改变的是基准，而非执行计划。它以做出决策时的价格评价执行，而非以当日均价评价；因此缓慢交易会成为风险，而非优点：订单执行期间价格向不利方向变动，在该基准下属于成本，在当前基准下则不可见。
#   `05_almgren_chriss_optimal_execution` 正是针对这一取舍进行优化。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **应按可用流动性比例分散订单，而非按时间均匀分配。**
#    价格冲击按 $\sqrt{\text{shares}/\text{interval volume}}$ 缩放，因此同一切片在清淡时段执行时的每股成本高于繁忙时段。匹配成交量分布可使该比例在整个交易时段内大致保持恒定。
#
# 2. **在一个窗口估计成交量预测，再用另一个窗口检验。** 在同一批日期上拟合并评估的分布看起来总会很好。按固定日历日期划分，才能让本 notebook 的比较成为预测能力的证据，而非对拟合结果的描述。
#
# 3. **应根据结果分布评价计划，而不是只看一个交易时段。** 单日结果可能偶然偏向任一计划。应报告跨时段的离散程度，并将偏差与离散程度分开解读：某计划的平均值可能接近基准，但在两个方向上都大幅偏离。
#
# 4. **更紧密地跟踪基准分布不代表价格更优。** 两种计划都以当日自身成交量加权均价为基准，因此跟踪紧密只表示稳定地接近平均价。若基准设为决策时价格，缓慢交易本身就会带来风险。
#
# 5. **可预测性让执行计划可审计，也让它可能被利用。** 交易台能够按 VWAP 计划接受评估，正是因为计划可预测；其他参与者也可能因此预判大额订单。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个品种、一个季度和一种订单规模。流动性较差的品种，其成交量分布会更嘈杂，同一订单对应的参与率也会更高。
# - 价格冲击系数是设定值而非校准结果，并且对两种计划的作用相同，因此它会改变比较的成本水平，而不会改变相对方向。
# - 价格冲击按各区间的实际成交量计算，其中也包含假设订单自身的股数。若真实订单规模如此之大，它也会改变用作计算基准的成交量。
# - 模拟假设每个切片都按该区间的成交量加权价格成交。真实成交发生在单笔成交价上，且切片订单可能无法完全成交。
# - 成交量分布只是估计窗口内的单一平均形态，没有针对星期、指数事件或到期日作调整。
#
# **下一步**：`05_almgren_chriss_optimal_execution` 将推导在成本与时机风险之间进行优化的计划，而非跟踪基准；`08_ml_dynamic_execution` 会在交易时段内逐步重新估计预测。
