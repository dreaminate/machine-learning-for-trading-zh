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
# # 市场微观结构典型事实：买卖价跳动（Bid–Ask Bounce）与流动性
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 使用 NASDAQ ITCH 成交数据验证 §3.3 中的两个典型事实：第一，bid–ask bounce 表现为
# 逐笔收益率的一阶负自相关；第二，不同股票构成明显的流动性谱，为第 19 章的价格冲击
# 模型提供依据。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 计算逐笔成交收益率的 lag-1 自相关，并解释典型股票为何呈负值；
# - 比较高、中、低流动性股票的成交量、成交金额、平均成交规模和日内波动率；
# - 判断何时应使用中间价收益率替代成交价收益率，以降低微观结构噪声。
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中关于 bid–ask bounce 的典型事实部分。
#
# ## 前置条件
#
# - `output/ch03/nasdaq_itch/trading_activity/trades.parquet` 中的标准补全成交
#   Parquet，以及配套的 `trade_summary.parquet`；后者用于选择股票和构建流动性谱，
#   两者均由 `05_itch_trading_activity` 生成；
# - 订单到达分析还需要标准路径
#   `data/equities/market/microstructure/nasdaq_itch/messages/` 中已解析的 ITCH
#   A/F/X Parquet，由 `01_itch_parser` 生成。
#
# ---

# %% [markdown]
# ## 环境准备

# %%
"""分析 bid–ask bounce、订单流动态与流动性谱等市场微观结构典型事实。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
import seaborn as sns
from IPython.display import display  # noqa: F401

from utils.paths import get_output_dir

sns.set_style("whitegrid")


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。
MAX_SYMBOLS = 0  # 0 表示全部标的。

# %%
# 统一输出目录结构；所有 ITCH 相关结果放在同一个章节目录下。
from data.equities.loader import load_nasdaq_itch

NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：已解析消息位于标准加载路径，而不是 `output/` 下。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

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
# 使用标准成交文件可确保纳入 Notebook 05 补全股票归属后的 E/C 数据。

# %%
# 加载 Notebook 05 生成的成交汇总和标准成交表。
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

# 加载成交汇总，用于选择股票。
if TRADE_SUMMARY_PATH.exists():
    trade_summary = pl.read_parquet(TRADE_SUMMARY_PATH)
    # 显式按成交金额排序，保证选择结果正确。
    trade_summary = trade_summary.sort("total_value", descending=True)
    num_syms = len(trade_summary)
    high_sym = trade_summary["ticker"][0]  # 成交金额最高。
    mid_sym = trade_summary["ticker"][num_syms // 2]  # 排名中部。
    low_sym = trade_summary["ticker"][-1]  # 成交金额最低。
    print(f"Loaded trade summary: {num_syms} tickers")
else:
    # 汇总文件不存在时，使用常见股票作为备用。
    high_sym, mid_sym, low_sym = "AAPL", "INTC", "UGA"
    trade_summary = None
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
# ### 日内重采样
# 将逐笔成交重采样为固定频率 bar，用于日内模式分析。


# %%
def intraday_resample(trades_df: pl.DataFrame, ticker: str, freq: str = "5m") -> pl.DataFrame:
    """
    筛选单只股票的成交，并重采样为日内 bar。

    参数：
        trades_df：Notebook 05 的标准成交 DataFrame（`trades.parquet`）。
        ticker：目标股票代码。
        freq：bar 频率，例如 `"5m"`、`"15m"`、`"30m"`、`"1s"`。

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
# ## 6. 订单到达与撤单
#
# 分析 **Add** 与 **Cancel** 消息，以了解：
# - 提交订单与撤单的相对数量；
# - 典型订单规模；
# - 撤单率，这是关键的市场微观结构指标。


# %%
def load_add_cancel_for_ticker(base_dir: Path, ticker: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    加载单只股票的 A（Add）、F（Add with MPID）和 X（Cancel）消息。

    对 X 消息优先使用 Notebook 01 生成、包含 `stock` 列的补全文件。原始 X 消息只有
    `stock_locate`。

    返回 `(adds_df, cancels_df)` 元组。
    """
    add_msgs = []
    for mt in ["A", "F"]:
        folder = base_dir / mt
        if not folder.is_dir():
            continue

        try:
            dset = ds.dataset(folder.as_posix(), format="parquet")

            # 尝试按 `ticker` 或 `stock` 筛选。
            try:
                subset = dset.to_table(filter=pc.equal(pc.field("ticker"), ticker))
            except Exception:
                try:
                    subset = dset.to_table(filter=pc.equal(pc.field("stock"), ticker))
                except Exception:
                    continue

            if subset.num_rows > 0:
                add_msgs.append(pl.from_arrow(subset))
        except Exception:
            pass

    add_df = pl.concat(add_msgs, how="diagonal_relaxed") if add_msgs else pl.DataFrame()

    # 加载撤单；优先使用含 `stock` 列的补全 X 文件。
    cancel_df = pl.DataFrame()
    enriched_x = base_dir / "enriched" / "X.parquet"
    x_folder = base_dir / "X"

    if enriched_x.exists():
        # 使用 Notebook 01 补全、含 `stock` 列的 X 文件。
        try:
            df = pl.read_parquet(enriched_x)
            cancel_df = df.filter(pl.col("stock") == ticker)
        except Exception:
            pass
    elif x_folder.is_dir():
        # 回退到原始 X 文件。原始 X 缺少股票代码列，因此按 `ticker`/`stock` 筛选通常
        # 会得到空结果。
        try:
            dset = ds.dataset(x_folder.as_posix(), format="parquet")
            try:
                sub_x = dset.to_table(filter=pc.equal(pc.field("ticker"), ticker))
            except Exception:
                try:
                    sub_x = dset.to_table(filter=pc.equal(pc.field("stock"), ticker))
                except Exception:
                    sub_x = None

            if sub_x and sub_x.num_rows > 0:
                cancel_df = pl.from_arrow(sub_x)
        except Exception:
            pass

    return add_df, cancel_df


# %% [markdown]
# ### 分析单只股票的订单流
# 计算指定股票的订单提交、撤单和规模统计。


# %%
def analyze_order_flow_for_ticker(base_dir: Path, ticker: str) -> tuple[dict, pl.DataFrame]:
    """
    分析指定股票的订单流模式。

    返回结果字典与标准化 Add Order DataFrame 组成的元组。
    """
    add_df, cancel_df = load_add_cancel_for_ticker(base_dir, ticker)

    if len(add_df) == 0:
        print(f"{ticker}: No 'Add Order' messages found.")
        return {}, pl.DataFrame()

    # 判断撤单代理指标能否计算。原始 X 消息缺少 `stock` 列，只有通过 Notebook 05
    # 生成的补全 X 文件才能将撤单归属到股票。若该文件不存在，`cancel_df` 会为空，
    # 代理指标机械地变成 0；这并不表示“没有撤单”。汇总输出会明确提示该情况。
    cancel_data_available = (base_dir / "enriched" / "X.parquet").exists()

    results = {"ticker": ticker, "cancel_data_available": cancel_data_available}

    # 使用 Polars 向量化操作统一列；先转为字符串以兼容 bytes/string 混用。
    if "buy_sell_indicator" in add_df.columns:
        add_df = add_df.with_columns(pl.col("buy_sell_indicator").cast(pl.Utf8).alias("_side_str"))
        add_df = add_df.with_columns(
            pl.when(pl.col("_side_str") == "B")
            .then(1)
            .when(pl.col("_side_str") == "S")
            .then(-1)
            .otherwise(0)
            .alias("side")
        ).drop("_side_str")

    if "shares" in add_df.columns:
        add_df = add_df.with_columns(pl.col("shares").cast(pl.Float64))

    # 计算撤单数量代理指标。
    if len(cancel_df) > 0 and "cancelled_shares" in cancel_df.columns:
        total_canceled = cancel_df.select(pl.col("cancelled_shares").sum()).item()
    elif len(cancel_df) > 0 and "canceled_shares" in cancel_df.columns:
        total_canceled = cancel_df.select(pl.col("canceled_shares").sum()).item()
    else:
        total_canceled = 0

    total_shares = add_df.select(pl.col("shares").sum()).item() if "shares" in add_df.columns else 0
    # 撤单代理指标 = 撤单股数 / 提交股数。由于 Replace（U）和同一订单可能多次部分撤单，
    # 该值可能超过 1，因此不能解释为概率。
    cancel_rate_proxy = total_canceled / total_shares if total_shares > 0 else 0

    results["total_orders"] = len(add_df)
    results["total_shares_submitted"] = total_shares
    results["total_shares_canceled"] = total_canceled
    results["cancel_rate_proxy"] = cancel_rate_proxy

    return results, add_df


# %% [markdown]
# ### 输出订单流汇总
# 显示订单数、撤单率与订单规模分布。


# %%
def print_order_flow_summary(results: dict, add_df: pl.DataFrame) -> None:
    """输出订单流汇总统计量。"""
    if not results:
        return

    # 订单规模分布
    if "shares" in add_df.columns:
        size_stats = add_df.select(
            [
                pl.col("shares").mean().alias("mean"),
                pl.col("shares").median().alias("median"),
            ]
        ).row(0)
        results["avg_order_size"] = size_stats[0]
        results["median_order_size"] = size_stats[1]

    ticker = results["ticker"]
    print(f"\n{'=' * 50}")
    print(f"Order Flow Analysis: {ticker}")
    print(f"{'=' * 50}")
    print(f"Total Orders:       {results['total_orders']:>12,}")
    print(f"Shares Submitted:   {results['total_shares_submitted']:>12,.0f}")
    if results.get("cancel_data_available", True):
        print(f"Shares Canceled:    {results['total_shares_canceled']:>12,.0f}")
        print(f"Cancel Rate (proxy):{results['cancel_rate_proxy']:>12.1%}")
        if results["cancel_rate_proxy"] > 1.0:
            print("  (>100% can occur due to replaces or multiple partial cancels)")
    else:
        # Cancel proxy 依赖 notebook 01 生成的 enriched X 文件。若该文件缺失，原始 X
        # Parquet 不含 ``stock`` 列，筛选后的 cancel_df 为空，total_canceled 会机械地等于 0。
        # 明确输出该状态，避免读者把零值误认为微观结构结论。
        print(f"Shares Canceled:    {'N/A':>12}")
        print(f"Cancel Rate (proxy):{'N/A':>12}")
        print(
            "  (enriched/X.parquet not found — re-run notebook 01 to enable the cancel-rate proxy)"
        )

    if "avg_order_size" in results:
        print("\nOrder Size Statistics:")
        print(f"  Mean:   {results['avg_order_size']:>10,.0f} shares")
        print(f"  Median: {results['median_order_size']:>10,.0f} shares")


# %% [markdown]
# ### 绘制订单流
# 显示每小时订单到达量，并输出指定股票最常见的订单规模。


# %%
def plot_order_flow(add_df: pl.DataFrame, ticker: str) -> None:
    """绘制每小时订单到达量，并输出最常见的订单规模。"""
    if len(add_df) == 0:
        return

    # 按时间绘制订单到达量。
    if "timestamp" in add_df.columns:
        add_with_ts = add_df.filter(pl.col("timestamp").is_not_null())
        if len(add_with_ts) > 0:
            arrivals = (
                add_with_ts.sort("timestamp")
                .group_by_dynamic("timestamp", every="1h")
                .agg(pl.len().alias("count"))
            )

            arrivals_pd = arrivals.to_pandas()
            # 横轴使用真实美国东部时间（HH:MM），而不是 0..N 位置索引。ITCH 时间戳
            # 表示交易所本地时间午夜以来的纳秒数，可直接通过 `strftime` 渲染。
            hour_labels = [ts.strftime("%H:%M") for ts in arrivals_pd["timestamp"]]
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(len(arrivals_pd)), arrivals_pd["count"], color="steelblue")
            ax.set_xticks(range(len(arrivals_pd)))
            ax.set_xticklabels(hour_labels, rotation=45, ha="right")
            ax.set_title(f"{ticker} - Order Arrivals by Hour")
            ax.set_xlabel("Hour of session (ET)")
            ax.set_ylabel("Number of Orders")
            plt.tight_layout()
            plt.show()

    # 最常见的订单规模。
    if "shares" in add_df.columns:
        size_counts = (
            add_df.group_by("shares")
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
            .head(10)
        )
        print("\nTop 10 Order Sizes:")
        for row in size_counts.iter_rows():
            print(f"  {row[0]:>8,.0f} shares: {row[1]:>6,} orders")


# %%
if MESSAGE_DIR.exists() and data_available:
    flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, high_sym)
    print_order_flow_summary(flow_results, flow_add_df)
    plot_order_flow(flow_add_df, high_sym)

# %%
if MESSAGE_DIR.exists() and data_available:
    flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, mid_sym)
    print_order_flow_summary(flow_results, flow_add_df)
    plot_order_flow(flow_add_df, mid_sym)

# %% [markdown]
#

# %% [markdown]
# ### 7.2 买卖价跳动（Bid–Ask Bounce）
#
# 成交价在买价与卖价之间来回跳动，使逐笔收益率呈现**负自相关**。因此：
# - 中间价收益率通常优于成交价收益率；
# - 逐笔层面的简单“动量”信号容易失效；
# - Roll（1984）价差估计量能够成立。
#
# **对第 8 章的含义**：微观结构特征应优先使用中间价而不是成交价计算收益率。


# %%
def compute_tick_autocorrelation(trades_df: pl.DataFrame, ticker: str, max_lags: int = 20) -> dict:
    """
    计算逐笔层面收益率的自相关，用于检验 bid–ask bounce。

    本节以 1 秒 bar 近似逐笔数据。严格的逐笔分析应使用每笔成交价，但对高流动性股票，
    1 秒频率仍可观察到 bounce 效应。

    参数：
        trades_df：Notebook 05 的标准成交 DataFrame。
        ticker：目标股票代码。
        max_lags：计算的最大滞后阶数。

    返回：
        包含自相关结果的字典。
    """
    # 使用 1 秒 bar 近似逐笔数据；真实逐笔数据的噪声更高。
    bars = intraday_resample(trades_df, ticker, freq="1s")
    if len(bars) < 100:
        return {}

    # 以基点计算收益率。1 bp = 0.01% = 0.0001；`pct_change()` 返回小数，因此乘以
    # 10000 换算为基点。
    bars = bars.with_columns(
        (pl.col("price").pct_change() * 10000).alias("return_bps"),
    ).drop_nulls()

    returns = bars["return_bps"].to_numpy()

    # 计算各滞后阶数的自相关。
    n = len(returns)
    mean_r = np.mean(returns)
    var_r = np.var(returns)

    autocorrs = []
    for lag in range(1, max_lags + 1):
        if n - lag < 10:
            break
        cov = np.mean((returns[lag:] - mean_r) * (returns[:-lag] - mean_r))
        autocorrs.append(cov / var_r if var_r > 0 else 0)

    return {
        "ticker": ticker,
        "autocorrs": autocorrs,
        "n_obs": n,
        "lag1_autocorr": autocorrs[0] if autocorrs else 0,
    }


# %%
if data_available and all_trades is not None:
    # 计算高流动性股票的自相关。
    bounce_result = compute_tick_autocorrelation(all_trades, high_sym, max_lags=10)

    if bounce_result and bounce_result["autocorrs"]:
        lags = list(range(1, len(bounce_result["autocorrs"]) + 1))
        autocorrs = bounce_result["autocorrs"]

        fig, ax = plt.subplots(figsize=(10, 5))

        colors = ["red" if ac < 0 else "blue" for ac in autocorrs]
        ax.bar(lags, autocorrs, color=colors, alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axhline(-0.1, color="gray", linestyle="--", alpha=0.5)
        ax.axhline(0.1, color="gray", linestyle="--", alpha=0.5)

        ax.set_xlabel("Lag (seconds)")
        ax.set_ylabel("Autocorrelation")
        ax.set_title(
            f"Bid-Ask Bounce: Return Autocorrelation for {high_sym}\n"
            f"(Negative lag-1 = bounce between bid and ask)"
        )
        ax.set_xticks(lags)

        # 添加 lag-1 标注。
        ax.annotate(
            f"Lag-1: {autocorrs[0]:.3f}",
            xy=(1, autocorrs[0]),
            xytext=(3, autocorrs[0] - 0.1),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=12,
            color="red",
        )

        plt.tight_layout()
        plt.show()

        print(f"\nBid-Ask Bounce Analysis for {high_sym}:")
        print(f"  Lag-1 autocorrelation: {autocorrs[0]:.4f}")
        print("  (Negative value confirms bounce between bid and ask)")
        print("\n  Implication: Use mid-price returns, not trade-price returns!")


# %% [markdown]
# ### 7.3 流动性谱：从蓝筹股到小盘股
#
# 最重要的微观结构结论之一是：不同股票的**流动性差异极大**。一笔 1000 股订单对 AAPL
# 的冲击接近于零，却可能使低流动性股票移动 50 个以上基点。
#
# 该比较为第 19 章的价格冲击分析作准备。


# %%
def compare_liquidity_metrics(trades_df: pl.DataFrame, tickers: list[str]) -> pl.DataFrame:
    """
    比较不同股票的主要流动性指标。

    参数：
        trades_df：Notebook 05 的标准成交 DataFrame。
        tickers：待比较的股票代码列表。

    返回：
        每只股票一行的流动性指标 DataFrame。
    """
    results = []

    for ticker in tickers:
        bars = intraday_resample(trades_df, ticker, freq="1m")
        if len(bars) < 10:
            continue

        # 计算指标。
        total_volume = bars["shares"].sum()
        total_value = bars["value"].sum()
        avg_trade_size = (
            total_volume / bars["trade_count"].sum() if bars["trade_count"].sum() > 0 else 0
        )

        # 以 1 分钟收益率标准差衡量波动率，并在第 1/99 百分位进行 winsorize，避免低
        # 流动性股票中的单笔错误价格主导估计；原始 ITCH 成交偶尔含异常价格。
        returns_bps = (
            bars.with_columns((pl.col("price").pct_change() * 10000).alias("return_bps"))[
                "return_bps"
            ]
            .drop_nulls()
            .to_numpy()
        )
        if len(returns_bps) >= 5:
            lo, hi = np.percentile(returns_bps, [1, 99])
            volatility = float(np.std(np.clip(returns_bps, lo, hi)))
        else:
            volatility = float("nan")

        # 价格区间定义为第 5–95 百分位之差相对于 bar 价格中位数的比例。直接使用最大值
        # 减最小值，同样容易受单笔异常价格污染。
        prices = bars["price"].to_numpy()
        price_range = (
            (np.percentile(prices, 95) - np.percentile(prices, 5)) / np.median(prices) * 100
        )

        results.append(
            {
                "ticker": ticker,
                "total_volume": total_volume,
                "total_value": total_value,
                "avg_trade_size": avg_trade_size,
                "volatility_bps": volatility,
                "price_range_pct": price_range,
                "n_trades": bars["trade_count"].sum(),
            }
        )

    return pl.DataFrame(results)


# %%
if data_available and all_trades is not None:
    # 从*可交易*股票池选择覆盖流动性谱的标的，即活跃度足以形成日内 bar 的股票。ITCH
    # 长尾中有数千只股票只有少量成交，无法稳定重采样为 1 分钟 bar，最终仍会被剔除。
    MIN_TRADES = 500  # 保证各层级可形成足够多的 1 分钟 bar。
    if trade_summary is not None:
        tradeable = trade_summary.filter(pl.col("trade_count") >= MIN_TRADES)
        n_pool = len(tradeable)
        if n_pool >= 5:
            # `tradeable` 已按 `total_value` 降序排列，等距选择各层级。
            tier_idx = [0, n_pool // 4, n_pool // 2, 3 * n_pool // 4, n_pool - 1]
            spectrum_tickers = [tradeable["ticker"][i] for i in tier_idx]
        elif n_pool > 0:
            spectrum_tickers = tradeable["ticker"].to_list()
        else:
            spectrum_tickers = trade_summary["ticker"].to_list()
    else:
        # 备用方案：选择流动性层级不同的常见股票。
        spectrum_tickers = ["AAPL", "MSFT", "INTC", "AMD", "UGA"]

    liquidity_comparison = compare_liquidity_metrics(all_trades, spectrum_tickers)

    kept = liquidity_comparison["ticker"].to_list() if len(liquidity_comparison) else []
    dropped = [t for t in spectrum_tickers if t not in kept]
    if dropped:
        print(f"Note: dropped {', '.join(dropped)} (too few one-minute bars to compare).\n")

    if len(liquidity_comparison) > 0:
        # 按成交量排序。
        liquidity_comparison = liquidity_comparison.sort("total_volume", descending=True)

        print("=" * 80)
        print("LIQUIDITY SPECTRUM: From Blue Chips to Small Caps")
        print("=" * 80)
        print(
            f"{'Ticker':<8} {'Volume':>12} {'Value ($M)':>12} {'Avg Trade':>10} {'Volatility':>12} {'Price Range':>12}"
        )
        print("-" * 80)

        for row in liquidity_comparison.iter_rows(named=True):
            print(
                f"{row['ticker']:<8} {row['total_volume']:>12,.0f} {row['total_value'] / 1e6:>12.1f} "
                f"{row['avg_trade_size']:>10.0f} {row['volatility_bps']:>11.1f}bp {row['price_range_pct']:>11.2f}%"
            )

# %%
# 流动性谱可视化。
if data_available and all_trades is not None and len(liquidity_comparison) > 0:
    tickers = liquidity_comparison["ticker"].to_list()
    volumes = liquidity_comparison["total_volume"].to_numpy()
    volatilities = liquidity_comparison["volatility_bps"].to_numpy()
    trade_sizes = liquidity_comparison["avg_trade_size"].to_numpy()
    price_ranges = liquidity_comparison["price_range_pct"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(tickers, volumes, color="steelblue", alpha=0.7)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Total Volume (shares, log scale)")
    axes[0, 0].set_title("Daily Volume by Liquidity Tier")
    axes[0, 0].tick_params(axis="x", rotation=45)

    axes[0, 1].bar(tickers, volatilities, color="indianred", alpha=0.7)
    axes[0, 1].set_ylabel("1-minute Return Volatility (bps)")
    axes[0, 1].set_title("1-Minute Return Volatility by Tier")
    axes[0, 1].tick_params(axis="x", rotation=45)

    axes[1, 0].bar(tickers, trade_sizes, color="green", alpha=0.7)
    axes[1, 0].set_ylabel("Average Trade Size (shares)")
    axes[1, 0].set_title("Trade Size by Liquidity Tier")
    axes[1, 0].tick_params(axis="x", rotation=45)

    axes[1, 1].bar(tickers, price_ranges, color="orange", alpha=0.7)
    axes[1, 1].set_ylabel("Daily Price Range (%)")
    axes[1, 1].set_title("Price Range (Impact Proxy)")
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.suptitle("The Liquidity Spectrum: How Microstructure Varies Across Stocks", fontsize=14)
    plt.tight_layout()
    plt.show()

# %%
# 流动性比率汇总。
if data_available and all_trades is not None and len(liquidity_comparison) >= 2:
    share_ratio = volumes[0] / volumes[-1] if volumes[-1] > 0 else float("inf")
    values = liquidity_comparison["total_value"].to_numpy()
    value_ratio = values[0] / values[-1] if values[-1] > 0 else float("inf")

    print("Key Insight:")
    print(f"  Share-volume ratio (most vs least active): {share_ratio:,.0f}x")
    print(f"  Dollar-value ratio (most vs least active):  {value_ratio:,.0f}x")
    print("\n  → Turnover spans orders of magnitude across the spectrum, but 1-minute")
    print("    return volatility does not track liquidity monotonically — it is driven")
    print("    by name-specific factors and spikes only at the micro-cap extreme.")
    print("  → Execution-cost magnitudes motivate the price impact analysis in Chapter 19.")

# %% [markdown]
#
# ## 8. 核心要点
#
# ### 市场微观结构结论
#
# 1. **成交量集中**：少量股票贡献了大部分交易活动。前 50 只股票约占总成交金额的
#    46%，见 `05_itch_trading_activity`。
#
# 2. **日内 U 形**：成交量与交易活动在开盘和收盘前较高、午间较低，会影响最优执行时机。
#
# 3. **Bid–Ask Bounce**：成交价在买卖价之间跳动，使逐笔收益率呈负自相关。机器学习
#    特征应优先使用中间价收益率。
#
# 4. **流动性谱**：本样本各层级换手规模相差多个数量级，最高与最低活跃股票的成交金额
#    可相差数千倍。日内收益率波动并不随流动性单调变化：最活跃股票可能高于中间层级，
#    只有微盘股极端值明显突出。波动率还受股票自身因素影响，不能只由流动性解释。
#    本节不估计各层级的执行成本，价格冲击建模见第 19 章。
#
# 5. **订单撤回与更新**：现代市场的 Delete、部分 Cancel 和 Replace 事件很频繁，
#    反映做市商持续调整报价。准确的互斥结果口径见 `04_itch_order_lifecycle_analysis`。
#
# ### 与后续章节的联系
#
# | 典型事实 | 第 8 章应用 | 第 19 章应用 |
# |----------|-------------|-------------|
# | **日内 U 形** | 日内时段特征 | 执行时机 |
# | **Bid–ask bounce** | 中间价收益率目标 | 交易成本模型 |
# | **流动性谱** | 流动性特征 | 价格冲击估计 |
# | **订单流不平衡** | OFI 特征 | 无 |
#
# ### 后续内容
#
# - **`04_itch_order_lifecycle_analysis`**：区分订单终止、成交与样本结束时仍在簿状态。
# - **`02_itch_lob_reconstruction`**：根据消息事件构建 LOB。
# - **`16_itch_information_bars`**：将逐笔数据转换为机器学习可用的 bar。
#
# ---
#
# **参考文献**：
# - Harris, L. (2003). *Trading and Exchanges: Market Microstructure for Practitioners*.
# - Roll, R. (1984). "A Simple Implicit Measure of the Effective Bid-Ask Spread."
# - Cont, R., Kukanov, A., & Stoikov, S. (2014). "The Price Impact of Order Book Events."
#
# ---
#
# ## 参考资料
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
