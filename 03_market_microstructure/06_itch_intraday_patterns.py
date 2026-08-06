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
# # 日内模式：成交量与价格动态
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 使用 ITCH 成交数据，量化高、中、低流动性 NASDAQ 股票的日内成交量 U 形模式，并
# 生成 §3.1 与 §3.3 引用的 30 分钟频率比较图。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 将逐笔成交重采样为 30 分钟成交量 bar，识别开收盘高峰和午间低谷；
# - 比较不同流动性层级股票的日内模式，并量化开盘相对午间的成交量比率；
# - 将 U 形模式用于第 8 章的特征工程，包括日内时段特征和成交量标准化信号。
#
# ## 对应章节
#
# §3.1 的日内订单流讨论，以及 §3.3 典型事实部分的日内 U 形模式。
#
# ## 前置条件
#
# - 标准补全成交 Parquet：
#   `output/ch03/nasdaq_itch/trading_activity/trades.parquet`，以及配套的
#   `trade_summary.parquet`；后者用于选择流动性层级标的，两者均由
#   `05_itch_trading_activity` 生成。
#
# ---

# %% [markdown]
# ## 环境准备

# %%
"""根据 NASDAQ ITCH 数据分析成交量与价格的日内动态。"""

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

from utils.paths import get_output_dir

sns.set_style("whitegrid")


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。
MAX_SYMBOLS = 0  # 0 表示全部标的。

# %%
# 统一输出目录结构；所有 ITCH 相关结果放在同一个章节目录下。
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：Notebook 01 解析的消息。
MESSAGE_DIR = NASDAQ_ITCH_OUTPUT / "messages"

# 输入：Notebook 05（trading_activity_overview）生成的成交汇总。
TRADING_ACTIVITY_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"

print(f"Input directory (messages): {MESSAGE_DIR}")
print(f"Input directory (trade summary): {TRADING_ACTIVITY_DIR}")

if not MESSAGE_DIR.exists():
    print(f"\nWARNING: Message directory not found: {MESSAGE_DIR}")
    print("   Run 01_itch_parser first.")

# %% [markdown]
# ## 加载成交数据
#
# 加载 `05_itch_trading_activity` 的输出：
# - `trade_summary.parquet`：按股票聚合的统计量，用于选择标的；
# - `trades.parquet`：用于分析的标准逐笔成交表。
#
# 使用标准成交文件可确保纳入补全后的 E/C 数据，即已加入股票归属的成交记录。

# %%
# 加载 Notebook 05 生成的成交汇总和标准成交表。
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

# 加载成交汇总，用于选择股票。
if TRADE_SUMMARY_PATH.exists():
    trade_summary = pl.read_parquet(TRADE_SUMMARY_PATH)
    # 显式按成交金额排序，保证选择结果正确。
    trade_summary = trade_summary.sort("total_value", descending=True)
    # 低流动性层级仍设置最低成交笔数，避免比较图退化。仅有一笔成交的股票会使价格和
    # 成交量坐标轴塌缩，无法观察日内形态。
    MIN_TRADES_LOW = 500
    trade_col = next(
        (c for c in ("trade_count", "n_trades", "total_trades") if c in trade_summary.columns),
        None,
    )
    if trade_col is None:
        # 缺少成交笔数列时，回退为按 `total_value` 选择前一半股票。
        active_summary = trade_summary.head(len(trade_summary) // 2)
    else:
        active_summary = trade_summary.filter(pl.col(trade_col) >= MIN_TRADES_LOW)
    num_syms = len(active_summary)
    high_sym = active_summary["ticker"][0]  # 成交金额最高。
    mid_sym = active_summary["ticker"][num_syms // 2]  # 活跃区间中部。
    low_sym = active_summary["ticker"][-1]  # 满足最低活跃度条件的最低成交金额股票。
    print(
        f"Loaded trade summary: {len(trade_summary)} tickers; {num_syms} above min-activity floor"
    )
else:
    # 汇总文件不存在时，使用常见股票作为备用。
    high_sym, mid_sym, low_sym = "AAPL", "INTC", "UGA"
    print(f"Trade summary not found at {TRADE_SUMMARY_PATH}")
    print("Using fallback symbols (run 05_itch_trading_activity first for best results)")

# 加载标准成交表，作为成交提取的唯一标准来源。
if TRADES_PATH.exists():
    all_trades = pl.read_parquet(TRADES_PATH)
    data_available = True
    print(f"Loaded canonical trades: {len(all_trades):,} trades")
    if "msg_type" in all_trades.columns:
        msg_breakdown = all_trades.group_by("msg_type").len().sort("msg_type")
        print("  Message type breakdown:")
        for row in msg_breakdown.iter_rows():
            print(f"    {row[0]}: {row[1]:>12,}")
else:
    all_trades = None
    data_available = MESSAGE_DIR.exists()
    print(f"Canonical trades not found at {TRADES_PATH}")
    print("Run 05_itch_trading_activity first to generate trades.parquet")

print("\nSelected tickers for analysis:")
print(f"  High liquidity:   {high_sym}")
print(f"  Medium liquidity: {mid_sym}")
print(f"  Low liquidity:    {low_sym}")


# %% [markdown]
# ### 5.1 日内成交量与价格分析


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
    fig.suptitle(f"{ticker} - Intraday Patterns ({freq} bars)", fontsize=14)

    # 成交量与成交笔数。
    ax1 = axes[0]
    ax1.bar(bars_pd["timestamp"], bars_pd["shares"], alpha=0.7, label="Volume (Shares)")
    ax1.set_ylabel("Shares Traded")
    ax1.legend(loc="upper left")

    ax1_2 = ax1.twinx()
    ax1_2.plot(bars_pd["timestamp"], bars_pd["trade_count"], color="tab:orange", label="Trades")
    ax1_2.set_ylabel("Trade Count")
    ax1_2.legend(loc="upper right")

    # 价格与 VWAP。
    ax2 = axes[1]
    ax2.plot(bars_pd["timestamp"], bars_pd["price"], label="Last Price", color="tab:green")
    ax2.plot(bars_pd["timestamp"], bars_pd["vwap"], label="VWAP", color="tab:red", linestyle="--")
    ax2.set_ylabel("Price ($)")
    ax2.set_xlabel("Time")
    ax2.legend()

    plt.tight_layout()
    plt.show()


# %%
if data_available and all_trades is not None:
    print(f"High-Volume Ticker: {high_sym}")
    plot_intraday_bars(all_trades, high_sym, freq="5m")

# %%
if data_available and all_trades is not None:
    print(f"Medium-Volume Ticker: {mid_sym}")
    plot_intraday_bars(all_trades, mid_sym, freq="5m")

# %%
if data_available and all_trades is not None:
    print(f"Low-Volume Ticker: {low_sym}")
    plot_intraday_bars(all_trades, low_sym, freq="15m")  # 稀疏数据使用更长的 bar。


# ## 7. LOB 典型事实：实证模式
#
# 本节展示订单流数据中的主要经验规律，它们构成第 8 章微观结构特征的依据。这些
# “典型事实”在不同市场和时间区间中反复出现。

# %% [markdown]
# ### 7.1 日内 U 形模式
#
# 交易活动在日内通常呈 U 形：
# - **开盘较高**：价格发现并吸收隔夜信息；
# - **午间较低**：机构活动减少，出现午间低谷；
# - **收盘前较高**：组合再平衡、指数套利与 MOC 订单集中执行。
#
# 该模式会影响特征构造，日内时段特征用于控制这些规律。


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

        # 按总成交量标准化，以便比较不同股票。多日数据以全部交易日总量为分母，得到平均
        # 日内模式；单日数据则以当日总量为分母。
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
if data_available and all_trades is not None:
    # 选择流动性最高的 20 只股票分析日内模式。
    if TRADE_SUMMARY_PATH.exists():
        top_tickers = trade_summary.head(20)["ticker"].to_list()
    else:
        # 汇总文件不存在时，使用常见高流动性股票。
        top_tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "AMD"]

    pattern_df = compute_intraday_pattern(all_trades, top_tickers, freq="30m")

    if len(pattern_df) > 0:
        # 跨股票聚合。
        hourly_pattern = (
            pattern_df.group_by("time_slot")
            .agg(
                [
                    pl.col("vol_pct").mean().alias("avg_vol_pct"),
                    pl.col("vol_pct").std().alias("std_vol_pct"),
                    pl.col("trade_count").mean().alias("avg_trades"),
                ]
            )
            .sort("time_slot")
        )

        # 只保留常规交易时段 09:30–16:00。
        hourly_pattern = hourly_pattern.filter(
            (pl.col("time_slot") >= 9.5) & (pl.col("time_slot") <= 16)
        )

# %%
if data_available and all_trades is not None:
    # 绘制 U 形模式。
    times = hourly_pattern["time_slot"].to_numpy()
    vol_pct = hourly_pattern["avg_vol_pct"].to_numpy() * 100
    vol_std = hourly_pattern["std_vol_pct"].to_numpy() * 100
    trades = hourly_pattern["avg_trades"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 成交量 U 形模式。
    axes[0].fill_between(times, vol_pct - vol_std, vol_pct + vol_std, alpha=0.3)
    axes[0].plot(times, vol_pct, "b-", linewidth=2, marker="o")
    axes[0].set_xlabel("Time of Day")
    axes[0].set_ylabel("Share of Daily Volume (%)")
    axes[0].set_title("Intraday Volume Pattern (U-Shape)")
    axes[0].axhline(100 / len(times), color="red", linestyle="--", label="Uniform distribution")
    axes[0].legend()
    axes[0].set_xlim(9.5, 16)

    # 成交笔数模式。
    axes[1].bar(times, trades, width=0.4, alpha=0.7)
    axes[1].set_xlabel("Time of Day")
    axes[1].set_ylabel("Average Trade Count (per 30min)")
    axes[1].set_title("Intraday Trade Frequency")
    axes[1].set_xlim(9.5, 16)

    plt.tight_layout()
    plt.show()

    # 输出统计量。
    print("Intraday Volume Distribution:")
    print(f"  First 30min (9:30-10:00): {vol_pct[0]:.1f}% of daily volume")
    print(f"  Midday (12:00-12:30):     {vol_pct[len(vol_pct) // 2]:.1f}% of daily volume")
    print(f"  Last 30min (15:30-16:00): {vol_pct[-1]:.1f}% of daily volume")
    print(
        f"  Open/Close ratio to midday: {(vol_pct[0] + vol_pct[-1]) / (2 * vol_pct[len(vol_pct) // 2]):.1f}x"
    )


# %% [markdown]
# ## 核心要点
#
# 1. **日内 U 形**：在本样本最活跃的 20 只 NASDAQ 股票中，成交量与成交频率在
#    开盘和收盘前达到高点。
# 2. **结论边界**：模式根据前 20 只股票计算，并分别展示一只高、中、低流动性股票；
#    本 Notebook 不检验 U 形随流动性变化的系统规律。
# 3. **机器学习含义**：使用日内时段特征控制这类周期性变化。
#
# **下一节**：`07_itch_stylized_facts` 分析 bid–ask bounce 与流动性。
#
# ---
#
# ## 参考资料
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
