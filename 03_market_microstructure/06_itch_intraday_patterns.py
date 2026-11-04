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
# <a id="intraday-patterns-volume-and-volatility-dynamics"></a>
#
# # 日内模式：成交量与波动率动态
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用 ITCH 成交数据，量化高、中、低流动性 NASDAQ 股票的日内成交量 U 形模式，并
# 生成 §3.1 与 §3.3 引用的 30 分钟频率比较图。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 将逐笔成交重采样为 30 分钟成交量 bar，识别开收盘高峰和午间低谷；
# - 比较不同流动性层级股票（TSLA、中等流动性和低流动性）的日内模式，并量化开盘相对午间的成交量比率；
# - 将 U 形模式用于第 8 章的特征工程，包括日内时段特征和成交量标准化信号。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.1 的日内订单流讨论，以及 §3.3 典型事实部分的日内 U 形模式。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 标准补全成交 Parquet 位于
#   `03_market_microstructure/output/nasdaq_itch/trading_activity/trades.parquet`，配套的
#   `trade_summary.parquet` 用于选择流动性层级标的；两者均由 `05_itch_trading_activity` 生成。
#
# ---

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境准备

# %%
"""根据 NASDAQ ITCH 数据分析成交量与价格的日内动态。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir, require_chapter_inputs
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `MIN_TRADES_LOW` 是低流动性层级的最低成交笔数。若某只股票全天只有少数几笔成交，它的面板可能只有两个点，无法呈现
# 日内形态；该阈值会选出仍有足够数据展示形态的最低活跃度股票。
#
# `PATTERN_TICKERS` 表示计算整体 U 形模式时纳入的最活跃股票数量。若只平均少数股票，单只股票的交易日就可能决定整体
# 形态；若对所有股票取平均，数千只几乎没有成交的股票又会淹没这种形态。
#
# `PATTERN_FREQ` 设置整体模式统计所用的 bar 宽度。30 分钟可将交易时段分为 13 个 bar，足以区分开盘、收盘和日间时段，
# 同时每个 bar 也能包含足够的成交量。

# %% tags=["parameters"]
MIN_TRADES_LOW = 500
PATTERN_TICKERS = 20
PATTERN_FREQ = "30m"

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
TRADING_ACTIVITY_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"

print(f"Input directory (messages): {display_path(MESSAGE_DIR)}")
print(f"Input directory (trade summary): {display_path(TRADING_ACTIVITY_DIR)}")

# %% [markdown]
# <a id="2-load-trade-data"></a>
#
# ## 2. 加载成交数据
#
# 加载 `05_itch_trading_activity` 的输出：
# - `trade_summary.parquet`：按股票聚合的统计量，用于选择标的；
# - `trades.parquet`：用于分析的标准逐笔成交表。
#
# `trades.parquet` 是 `05_itch_trading_activity` 将每条 `E` 和 `C` 成交归属到股票后生成的表，因此本 Notebook 读取它
# 后，两个 Notebook 对成交的定义保持一致。

# %%
# 加载 Notebook 05 生成的成交汇总和标准成交表。
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

        # 若用常见股票代码替代数据集中实际交易的股票，Notebook 可能完成运行却没有可绘制的数据；因此这里会停止运行并
        # 明确报告缺失内容。
require_chapter_inputs(
    {
        MESSAGE_DIR: "01_itch_parser",
        TRADE_SUMMARY_PATH: "05_itch_trading_activity",
        TRADES_PATH: "05_itch_trading_activity",
    }
)

# 加载成交汇总以选择股票。
trade_summary = pl.read_parquet(TRADE_SUMMARY_PATH)
# 显式按成交金额排序，确保选取结果正确。
trade_summary = trade_summary.sort("total_value", descending=True)
trade_col = next(
    (c for c in ("trade_count", "n_trades", "total_trades") if c in trade_summary.columns),
    None,
)
if trade_col is None:
# 数据中没有成交笔数列时，改为选取成交金额排名前一半的股票。
    active_summary = trade_summary.head(len(trade_summary) // 2)
else:
    active_summary = trade_summary.filter(pl.col(trade_col) >= MIN_TRADES_LOW)
num_syms = len(active_summary)
high_sym = active_summary["ticker"][0]  # highest value, still traded
mid_sym = active_summary["ticker"][num_syms // 2]  # middle of active band
low_sym = active_summary["ticker"][-1]  # lowest value above min-activity floor
print(f"Loaded trade summary: {len(trade_summary)} tickers; {num_syms} above min-activity floor")

# 加载标准成交表（成交数据的唯一来源）。
all_trades = pl.read_parquet(TRADES_PATH)
print(f"Loaded canonical trades: {len(all_trades):,} trades")
if "msg_type" in all_trades.columns:
    msg_breakdown = all_trades.group_by("msg_type").len().sort("msg_type")
    print("  Message type breakdown:")
    for row in msg_breakdown.iter_rows():
        print(f"    {row[0]}: {row[1]:>12,}")

print("\nSelected tickers for analysis:")
print(f"  High liquidity:   {high_sym}")
print(f"  Medium liquidity: {mid_sym}")
print(f"  Low liquidity:    {low_sym}")


# %% [markdown]
# <a id="3-intraday-volume-and-price-by-liquidity-tier"></a>
#
# ## 3. 不同流动性层级的日内成交量与价格
#
# 我们分别选取一只高、中、低流动性股票，将逐笔成交重采样为日内 bar，并并列查看成交量和价格图。对于流动性较低的
# 股票，会扩大 bar 的时间宽度，使稀疏的成交仍能形成可读的形态。


# %%
def intraday_resample(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> pl.DataFrame:
    """
    筛选单只股票的成交，并重采样为日内 bar。

    参数：
        trades_df：Notebook 05 的标准成交 DataFrame（`trades.parquet`）。
        ticker：目标股票代码。
        freq：bar 频率，例如 `"5m"`、`"15m"`、`"30m"`。

    返回：
        包含 `timestamp`、`shares`、`value`、`price`、`vwap`、`trade_count` 的
        DataFrame。
    """
    if trades_df is None or len(trades_df) == 0:
        return pl.DataFrame()

    # 筛选目标股票。
    df = trades_df.filter(pl.col("ticker") == ticker)
    if len(df) == 0:
        return pl.DataFrame()

    # 检查必要列；缺少成交金额时现场计算。
    required = ["timestamp", "shares", "price"]
    if not all(c in df.columns for c in required):
        return pl.DataFrame()

    if "value" not in df.columns:
        df = df.with_columns((pl.col("shares") * pl.col("price")).alias("value"))

    df = df.select(["timestamp", "shares", "price", "value"]).sort("timestamp")

    # 使用 `group_by_dynamic` 重采样为 bar。
    bars = df.group_by_dynamic("timestamp", every=freq).agg(
        [
            pl.col("shares").sum().alias("shares"),
            pl.col("value").sum().alias("value"),
            pl.col("price").last().alias("price"),
            pl.len().alias("trade_count"),
        ]
    )

    # 计算 VWAP。
    bars = bars.with_columns(
        pl.when(pl.col("shares") > 0)
        .then(pl.col("value") / pl.col("shares"))
        .otherwise(None)
        .alias("vwap")
    )

    bars = bars.drop_nulls(subset=["price"])
    return bars


# %% [markdown]
# <a id="plot-intraday-bars"></a>
#
# ### 绘制日内 Bar
# 对指定股票的成交重采样，并并列显示成交量与价格模式。


# %%
def plot_intraday_bars(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> None:
    """重采样指定股票的成交，并绘制成交量与价格模式。"""
    bars = intraday_resample(trades_df, ticker, freq)
    if len(bars) == 0:
        print(f"No trade data found for {ticker}.")
        return

    # 转为 pandas，供 matplotlib 使用。
    bars_pd = bars.to_pandas()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"{ticker}: intraday trading in {freq} bars", fontsize=14)

    ax1 = axes[0]
    ax1.bar(
        bars_pd["timestamp"],
        bars_pd["shares"],
        alpha=0.7,
        color=COLORS["blue"],
        label="Shares traded",
    )
    ax1.set_ylabel("Shares traded")
    ax1.legend(loc="upper left")

    ax1_2 = ax1.twinx()
    ax1_2.plot(bars_pd["timestamp"], bars_pd["trade_count"], color=COLORS["amber"], label="Trades")
    ax1_2.set_ylabel("Number of trades")
    ax1_2.legend(loc="upper right")

    ax2 = axes[1]
    ax2.plot(
        bars_pd["timestamp"], bars_pd["price"], label="Last trade price", color=COLORS["slate"]
    )
    ax2.plot(
        bars_pd["timestamp"],
        bars_pd["vwap"],
        label="Volume-weighted average price",
        color=COLORS["copper"],
        linestyle="--",
    )
    ax2.set_ylabel("Price ($)")
    ax2.set_xlabel("Time (US/Eastern)")
    ax2.legend()

    show_with_alt(
        fig,
        f"Two stacked panels for {ticker} sharing a clock-time axis over one session. The upper panel is a bar chart of shares traded in each {freq} bar, with a line on a second vertical axis giving the number of trades in the same bar. The lower panel plots two price lines, the last trade price and the volume-weighted average price of the bar, the second dashed.",
    )


# %%
print(f"High-Volume Ticker: {high_sym}")
plot_intraday_bars(all_trades, high_sym, freq="5m")

# %%
print(f"Medium-Volume Ticker: {mid_sym}")
plot_intraday_bars(all_trades, mid_sym, freq="5m")

# %%
print(f"Low-Volume Ticker: {low_sym}")
plot_intraday_bars(all_trades, low_sym, freq="15m")  # Longer bars for sparse data


# %% [markdown]
# <a id="4-the-intraday-u-shape"></a>
#
# ## 4. 日内 U 形模式
#
# 对成交最活跃的前 20 只股票取平均，可见典型的 U 形模式：成交集中在开盘和收盘，午间则较为稀疏。
# - **开盘较高**：进行价格发现并吸收隔夜信息；
# - **午间较低**：机构活动减少，出现“午间低谷”；
# - **收盘较高**：组合再平衡、指数套利和收盘市价单（MOC）增多。
#
# 这一规律会影响第 8 章的特征构造：日内时段特征会直接对其编码。


# %%
def compute_intraday_pattern(
    trades_df: pl.DataFrame, tickers: list[str], freq: str = "30m"
) -> pl.DataFrame:
    """
    计算多只股票的平均日内模式。

    参数：
        trades_df：Notebook 05 的标准成交 DataFrame。
        tickers：目标股票代码列表。
        freq：bar 频率，例如 `"30m"`。

    返回：
        包含 `time_slot`、`vol_pct`、`trade_count`、`ticker` 的 DataFrame。
    """
    all_patterns = []

    for ticker in tickers:
        bars = intraday_resample(trades_df, ticker, freq)
        if len(bars) == 0:
            continue

        # 提取小时并计算相对指标。
        bars = bars.with_columns(
            pl.col("timestamp").dt.hour().alias("hour"),
            pl.col("timestamp").dt.minute().alias("minute"),
        )

        # 计算日内时段，例如 09:30 表示为 9.5。
        bars = bars.with_columns((pl.col("hour") + pl.col("minute") / 60).alias("time_slot"))

# 每只股票的 bar 都表示为其自身日成交量的占比，因此超大市值股票和中等市值股票对平均形态的贡献相同，而不会按规模
# 加权。
        total_vol = bars["shares"].sum()
        if total_vol > 0:
            bars = bars.with_columns(
                (pl.col("shares") / total_vol).alias("vol_pct"),
                pl.lit(ticker).alias("ticker"),
            )
            all_patterns.append(bars.select(["time_slot", "vol_pct", "trade_count", "ticker"]))

    if not all_patterns:
        return pl.DataFrame()

    return pl.concat(all_patterns)


# %%
top_tickers = trade_summary.head(PATTERN_TICKERS)["ticker"].to_list()
pattern_df = compute_intraday_pattern(all_trades, top_tickers, freq=PATTERN_FREQ)
assert not pattern_df.is_empty(), (
    f"None of the {len(top_tickers)} most active tickers produced intraday bars; the "
    f"trade table is empty or carries no usable timestamps."
)

hourly_pattern = (
    pattern_df.group_by("time_slot")
    .agg(
        pl.col("vol_pct").mean().alias("avg_vol_pct"),
        pl.col("vol_pct").std().alias("std_vol_pct"),
        pl.col("trade_count").mean().alias("avg_trades"),
    )
    .sort("time_slot")
# 这里只分析常规交易时段：盘前和盘后属于参与者不同的另一类市场，将其混入会使要测量的形态变平。
    .filter((pl.col("time_slot") >= 9.5) & (pl.col("time_slot") <= 16))
)

# %%
times = hourly_pattern["time_slot"].to_numpy()
vol_pct = hourly_pattern["avg_vol_pct"].to_numpy() * 100
vol_std = hourly_pattern["std_vol_pct"].to_numpy() * 100
trades = hourly_pattern["avg_trades"].to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].fill_between(
    times,
    vol_pct - vol_std,
    vol_pct + vol_std,
    alpha=0.3,
    color=COLORS["blue"],
    label="±1 standard deviation across tickers",
)
axes[0].plot(times, vol_pct, color=COLORS["blue"], linewidth=2, marker="o", label="Mean")
axes[0].set_xlabel("Time of day (US/Eastern, hours)")
axes[0].set_ylabel("Share of the ticker's daily volume (%)")
axes[0].set_title("Volume by time of day, averaged over the most active tickers")
axes[0].axhline(
    100 / len(times),
    color=COLORS["negative"],
    linestyle="--",
    label="Even across the session",
)
axes[0].legend()
axes[0].set_xlim(9.5, 16)

axes[1].bar(times, trades, width=0.4, alpha=0.7, color=COLORS["blue"])
axes[1].set_xlabel("Time of day (US/Eastern, hours)")
axes[1].set_ylabel(f"Mean trades per {PATTERN_FREQ} bar")
axes[1].set_title("Number of trades by time of day, the same tickers")
axes[1].set_xlim(9.5, 16)

show_with_alt(
    fig,
    "Two panels side by side, both against time of day from the 09:30 open to the 16:00 close. The left plots the mean share of a ticker's daily volume falling in each bar as a line with circular markers, inside a shaded band of one standard deviation across tickers, with a dashed horizontal line marking the level an even split across the session would give. The right is a bar chart of the mean number of trades in each bar over the same hours.",
)

# 按时钟时间为 bar 命名，而非按位置命名：bar 数量取决于 PATTERN_FREQ，因此处于中间位置的索引并不对应固定时刻。


def slot_label(slot: float) -> str:
    """将 12.5 这样的十进制小时数转换为时钟时间。"""
    hour, minute = divmod(round(slot * 60), 60)
    return f"{hour:02d}:{minute:02d}"


midday = int(np.argmin(np.abs(times - 12.5)))
print(f"Share of daily volume by {PATTERN_FREQ} bar, averaged over the selected tickers:")
print(f"  Opening bar   ({slot_label(times[0])}): {vol_pct[0]:.1f}%")
print(f"  Midday bar    ({slot_label(times[midday])}): {vol_pct[midday]:.1f}%")
print(f"  Closing bar   ({slot_label(times[-1])}): {vol_pct[-1]:.1f}%")
print(
    f"  Opening and closing bars against the midday bar: "
    f"{(vol_pct[0] + vol_pct[-1]) / (2 * vol_pct[midday]):.1f}x"
)


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **成交量在整个交易时段内分布不均。** 开盘和收盘 bar 的成交量是午间 bar 的数倍；上图绘出了成交量均匀分布时的
#    基准线，并打印两端超过午间的倍数。按 bar 计算的波动率、价差或平均成交规模等统计量，会因 bar 所处时段不同而
#    基于差异很大的样本量。
# 2. **先对每只股票分别归一化，再平均形态。** 将每个 bar 表示为该股票全天成交量的占比，平均结果才会反映共同形态，
#    而不会被成交量最大的股票主导。
# 3. **按时钟读取 bar，而不是看序号。** bar 数量取决于所选频率，因此 15 分钟频率下的“中间 bar”和 30 分钟频率下
#    的“中间 bar”对应一天中的不同时刻；针对一种频率编写的标签不适用于另一种频率。
# 4. **日内时段本身就是特征。** 第 8 章会直接对其编码，而这里展示的正是该特征所编码的形态。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所和一个交易时段。U 形模式是已有充分记录的规律，但单个场所的一天数据只能展示这种形态，不能
#   据此证明它普遍成立。
# - 每个流动性层级的面板只展示一只按成交金额选出的股票。它们展示不同活跃度下的形态，但不能检验该形态是否随流动性
#   系统变化；后者需要分析完整截面。
# - 只包含常规交易时段。盘前和盘后 bar 会被剔除，而不显示在图中。
#
# **下一节**：`07_itch_stylized_facts`，分析买卖价反弹和流动性。
#
# ---
#
# <a id="reference"></a>
#
# ## 参考资料
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
