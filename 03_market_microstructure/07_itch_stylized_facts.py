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
# <a id="microstructure-stylized-facts-bid-ask-bounce-and-liquidity"></a>
#
# # 市场微观结构典型事实：买卖价跳动（Bid–Ask Bounce）与流动性
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用 NASDAQ ITCH 成交数据验证 §3.3 中的两个典型事实：第一，bid–ask bounce 表现为
# 逐笔收益率的一阶负自相关；第二，不同股票构成明显的流动性谱，为第 19 章的价格冲击
# 模型提供依据。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 计算逐笔成交收益率的 lag-1 自相关，并解释典型股票为何呈负值；
# - 比较高、中、低流动性股票的成交量、成交金额、平均成交规模和日内波动率；
# - 判断何时应使用中间价收益率替代成交价收益率，以降低微观结构噪声。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中关于 bid–ask bounce 的典型事实部分。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 标准补全成交 Parquet 位于
#   `03_market_microstructure/output/nasdaq_itch/trading_activity/trades.parquet`，配套的
#   `trade_summary.parquet` 用于选择股票和流动性谱分析；两者均由 `05_itch_trading_activity` 生成。
# - 订单到达面板需要已解析的 ITCH `A`/`F`/`X` 消息 Parquet，位于标准路径
#   `data/equities/market/microstructure/nasdaq_itch/messages/`（由 `01_itch_parser` 生成）。
#
# ---

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境准备

# %%
"""分析 bid–ask bounce、订单流动态与流动性谱等市场微观结构典型事实。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from IPython.display import display  # noqa: F401

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir, require_chapter_inputs
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `MIN_TRADES` 是股票进入最后一节所比较的三个流动性层级所需达到的最低成交笔数。该参数在此声明，并会在绘制流动性
# 层级时进一步说明。

# %% tags=["parameters"]
MIN_TRADES = 500

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：已解析消息位于标准加载路径，而不是 `output/` 下。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输入：Notebook 05（trading_activity_overview）生成的成交汇总。
TRADING_ACTIVITY_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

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
# 使用标准成交文件可确保包含已补全的 E/C 数据（即由 `05_itch_trading_activity` 归属到股票的成交）。

# %%
# 加载 Notebook 05 生成的成交汇总和标准成交表。
TRADE_SUMMARY_PATH = TRADING_ACTIVITY_DIR / "trade_summary.parquet"
TRADES_PATH = TRADING_ACTIVITY_DIR / "trades.parquet"

        # 若用常见股票代码替代数据集中实际交易的股票，Notebook 可能完成运行却让大多数面板为空；因此这里会停止运行并
        # 明确报告缺少什么。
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
num_syms = len(trade_summary)
high_sym = trade_summary["ticker"][0]  # highest value
mid_sym = trade_summary["ticker"][num_syms // 2]  # middle
low_sym = trade_summary["ticker"][-1]  # lowest value
print(f"Loaded trade summary: {num_syms} tickers")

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
# <a id="intraday-resampling"></a>
#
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
# <a id="3-order-arrivals-and-order-sizes"></a>
#
# ## 3. 订单到达与订单规模
#
# 使用 **Add** 消息（`A`/`F`）描述交易时段内的订单到达情况和提交订单规模分布，并将 **partial-cancel** 消息（`X`）
# 移除的成交量表示为提交成交量的占比。该占比较小是由消息定义决定的，并非数据发现：`X` 只减少订单数量，而大多数订单
# 会通过 `D` 删除消息整笔离开订单簿。
# `04_itch_order_lifecycle_analysis` 会衡量这些事件各自出现的频率；本 Notebook 只报告部分撤单占比，不重新计算该频率。


# %%
def load_add_cancel_for_ticker(base_dir: Path, ticker: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    加载单只股票的 A（Add）、F（Add with MPID）和 X（Cancel）消息。

    Raw X messages carry only a numeric stock_locate, so the enriched files that
    05_itch_trading_activity writes are preferred where they exist: they carry the
    ticker already joined on.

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
    enriched_x = ENRICHED_DIR / "X.parquet"
    x_folder = base_dir / "X"

    if enriched_x.exists():
# 补全后的 X 文件包含股票代码；原始文件只包含 stock_locate。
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
# <a id="analyze-order-flow-for-a-ticker"></a>
#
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

# 原始 X 消息没有股票代码，因此只能根据补全后的文件计算部分撤单占比。若没有该文件，筛选结果将为空；此时占比为零
# 是因为缺少数据，而非没有撤单，打印信息会说明具体原因。
    cancel_data_available = (ENRICHED_DIR / "X.parquet").exists()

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
# 部分撤单（X）股数占提交股数的比例。这**不是**总撤单率：整笔订单删除使用 D/Delete 消息，由
# `04_itch_order_lifecycle_analysis` 统计。此处只报告 X 消息的规模。
    cancel_rate_proxy = total_canceled / total_shares if total_shares > 0 else 0

    results["total_orders"] = len(add_df)
    results["total_shares_submitted"] = total_shares
    results["total_shares_canceled"] = total_canceled
    results["cancel_rate_proxy"] = cancel_rate_proxy

    return results, add_df


# %% [markdown]
# <a id="print-order-flow-summary"></a>
#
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
        print(f"Partial-cancel (X) shares:{results['total_shares_canceled']:>12,.0f}")
        print(f"  as % of submitted:      {results['cancel_rate_proxy']:>10.1%}")
        print(
            "  X messages reduce an order; a D removes what is left of one. See "
            "04_itch_order_lifecycle_analysis for how often each happens."
        )
    else:
        print(f"Partial-cancel (X) shares:{'not available':>14}")
        print(
            "  enriched/X.parquet is absent, so cancels cannot be attributed to a "
            "ticker. Run 05_itch_trading_activity to build it."
        )

    if "avg_order_size" in results:
        print("\nOrder Size Statistics:")
        print(f"  Mean:   {results['avg_order_size']:>10,.0f} shares")
        print(f"  Median: {results['median_order_size']:>10,.0f} shares")


# %% [markdown]
# <a id="plot-order-flow"></a>
#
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
            ax.bar(range(len(arrivals_pd)), arrivals_pd["count"], color=COLORS["blue"])
            ax.set_xticks(range(len(arrivals_pd)))
            ax.set_xticklabels(hour_labels, rotation=45, ha="right")
            ax.set_title(f"{ticker}: orders submitted per hour")
            ax.set_xlabel("Hour of session (US/Eastern)")
            ax.set_ylabel("Orders submitted")
            show_with_alt(
                fig,
                f"A bar chart for {ticker} with one bar per hour of the trading session, labelled with clock times along the horizontal axis and counting the add messages submitted in that hour on the vertical axis.",
            )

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
flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, high_sym)
print_order_flow_summary(flow_results, flow_add_df)
plot_order_flow(flow_add_df, high_sym)

# %%
flow_results, flow_add_df = analyze_order_flow_for_ticker(MESSAGE_DIR, mid_sym)
print_order_flow_summary(flow_results, flow_add_df)
plot_order_flow(flow_add_df, mid_sym)

# %% [markdown]
# <a id="4-the-bid-ask-bounce"></a>
#
# ## 4. 买卖价反弹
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
    ax.set_title(f"{high_sym}: autocorrelation of trade-price returns by lag")
    ax.set_xticks(lags)

    # 添加标注。
    ax.annotate(
        f"Lag-1: {autocorrs[0]:.3f}",
        xy=(1, autocorrs[0]),
        xytext=(3, autocorrs[0] - 0.1),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=12,
        color="red",
    )

    show_with_alt(
        fig,
        f"A bar chart of the autocorrelation of {high_sym}'s trade-price returns against lag, with a horizontal line at zero and an arrow annotating the value at lag one. The lag-one bar is the one the surrounding text is about.",
    )

    print(f"Trade-price return autocorrelation for {high_sym}:")
    print(f"  Lag 1: {autocorrs[0]:.4f}")
    print(
        "  A negative value at lag 1 is what the bounce between bid and ask produces; a "
        "return series built on mid prices does not carry it."
    )


# %% [markdown]
# <a id="5-the-liquidity-spectrum-from-blue-chips-to-small-caps"></a>
#
# ## 5. 流动性谱：从蓝筹股到小盘股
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


# %% [markdown]
# 比较对象来自活跃度足以形成一分钟 bar 的股票。交易时段的长尾包含数千只股票，每只只有少数几笔成交；若一只股票
# 只有两笔成交，就没有可供比较的日内形态，其波动率估计只反映两个时点，而不能代表该股票。
#
# 在超过 `MIN_TRADES` 下限的股票中，按成交金额排名并从五个等距位置各选一只：最高位、三个四分位位置和最低位。五只
# 股票既能覆盖整体范围，也能在柱形图中清晰呈现；按排名位置而非固定名称选取，可使比较依据数据，而不是预先写定的名单。
# 若超过下限的股票少于五只，就比较所有达标股票；若没有股票达标，则不绘制流动性谱。这通常表示解析数据被截断。若此时
# 扩大选择范围、纳入交易时段内的所有股票，就会回答与本节原问题不同的问题。

# %%
tradeable = trade_summary.filter(pl.col("trade_count") >= MIN_TRADES)
n_pool = len(tradeable)
if n_pool >= 5:
# `tradeable` 已按成交金额降序排列；从中选取五个等距排名位置。
    tier_idx = [0, n_pool // 4, n_pool // 2, 3 * n_pool // 4, n_pool - 1]
    spectrum_tickers = [tradeable["ticker"][i] for i in tier_idx]
elif n_pool > 0:
    spectrum_tickers = tradeable["ticker"].to_list()
else:
    spectrum_tickers = []
    print(
        f"No ticker reached {MIN_TRADES:,} trades in this sample, so there is no "
        f"liquidity spectrum to compare.\n"
    )

liquidity_comparison = (
    compare_liquidity_metrics(all_trades, spectrum_tickers) if spectrum_tickers else pl.DataFrame()
)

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
# 绘制流动性谱。
if len(liquidity_comparison) > 0:
    tickers = liquidity_comparison["ticker"].to_list()
    volumes = liquidity_comparison["total_volume"].to_numpy()
    volatilities = liquidity_comparison["volatility_bps"].to_numpy()
    trade_sizes = liquidity_comparison["avg_trade_size"].to_numpy()
    price_ranges = liquidity_comparison["price_range_pct"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(tickers, volumes, color=COLORS["blue"], alpha=0.7)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Shares traded (log scale)")
    axes[0, 0].set_title("Shares traded over the session")
    axes[0, 0].tick_params(axis="x", rotation=45)

    axes[0, 1].bar(tickers, volatilities, color=COLORS["negative"], alpha=0.7)
    axes[0, 1].set_ylabel("Standard deviation of 1-minute returns (bps)")
    axes[0, 1].set_title("Volatility of one-minute returns")
    axes[0, 1].tick_params(axis="x", rotation=45)

    axes[1, 0].bar(tickers, trade_sizes, color=COLORS["positive"], alpha=0.7)
    axes[1, 0].set_ylabel("Mean trade size (shares)")
    axes[1, 0].set_title("Mean size of a trade")
    axes[1, 0].tick_params(axis="x", rotation=45)

    axes[1, 1].bar(tickers, price_ranges, color=COLORS["amber"], alpha=0.7)
    axes[1, 1].set_ylabel("5th-to-95th percentile spread of prices, over the median (%)")
    axes[1, 1].set_title("How far the price ranged over the session")
    axes[1, 1].tick_params(axis="x", rotation=45)

    fig.suptitle("Four measures of trading, for one ticker from each liquidity tier", fontsize=14)
    show_with_alt(
        fig,
        "Four bar charts in a two-by-two grid, each with one bar per ticker and the same tickers along every horizontal axis. Clockwise from the top left: shares traded over the session on a logarithmic vertical axis, the standard deviation of one-minute returns in basis points, the fifth-to-ninety-fifth percentile spread of prices as a percentage of the median, and the mean size of a trade in shares. Only the first uses a logarithmic scale.",
    )

# %%
# 汇总流动性比率。
if len(liquidity_comparison) >= 2:
    share_ratio = volumes[0] / volumes[-1] if volumes[-1] > 0 else float("inf")
    values = liquidity_comparison["total_value"].to_numpy()
    value_ratio = values[0] / values[-1] if values[-1] > 0 else float("inf")

    print("Most active against least active, among the tickers compared above:")
    print(f"  Ratio of shares traded:      {share_ratio:,.0f}x")
    print(f"  Ratio of dollars traded:     {value_ratio:,.0f}x")
    print(
        "\nCompare those two ratios against the volatility panel above. Turnover and "
        "volatility are separate axes: a name can be thinly traded and quiet, or thinly "
        "traded and violent, and the panel says which of these are which."
    )

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点
#
# <a id="market-microstructure-insights"></a>
#
# ### 市场微观结构结论
#
# 1. **成交价收益率会机械地产生负自相关。** 相邻成交会交替击中买价和卖价，因此即使基础价值没有变化，成交价序列也会
#    在价差之间来回跳动。基于成交价收益率拟合的模型会先学到这种跳动；中间价收益率则没有这一现象，因此本书其余部分
#    使用中间价收益率。
# 2. **换手和波动率是两个不同维度。** 四面板图对同一批股票并列展示这两项指标，正是为了说明它们不能互相替代；流动性
#    层级不等同于波动率层级。
# 3. **成交量使用对数尺度，收益率使用线性尺度。** 股票截面上的成交股数跨越多个数量级，而一分钟收益率不会，因此
#    两者不能共用同一个坐标尺度。
# 4. **`X` 和 `D` 移除股数的方式不同。** `X` 减少订单数量，`D` 则移除订单的剩余部分。仅用 `X` 统计撤销量会漏掉
#    离开订单簿的很大一部分股数；完整统计见 `04_itch_order_lifecycle_analysis`。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所、一个交易时段，以及按活跃度排序后选出的五只股票。这些结果用于展示其他研究已确认的规律，而
#   不是证明规律本身。
# - 价格区间面板展示的是相对于中位数的百分位区间，而非最高价减最低价；它描述价格所在范围，而不是极值相距多远。
# - 自相关基于单只股票的成交序列计算，因此不能说明该效应如何随价差或最小报价单位变化。
# - 本 Notebook 不估计执行成本。价格区间面板显示的是价格范围，不是价格冲击估计；第 19 章会建模价格冲击。
#
# <a id="bridge-to-later-chapters"></a>
#
# ### 与后续章节的联系
#
# | 典型事实 | 第 8 章的应用 | 第 19 章的应用 |
# |----------|--------------|---------------|
# | **日内 U 形模式** | 日内时段特征 | 执行时机 |
# | **买卖价反弹** | 中间价收益率目标 | 交易成本模型 |
# | **流动性谱** | 流动性特征 | 价格冲击估计 |
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **`04_itch_order_lifecycle_analysis`**：订单撤回频率和撤回速度。
# - **`02_itch_lob_reconstruction`**：根据消息事件重建 LOB。
# - **`16_itch_information_bars`**：将 tick 转换为适用于机器学习的 bar。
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
# <a id="reference"></a>
#
# ## 参考资料
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
