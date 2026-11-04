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
# <a id="nasdaq-100-minute-bars---exploratory-data-analysis"></a>
#
# # NASDAQ-100 分钟 bar：探索性分析
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 对 AlgoSeek TAQ 分钟 bar 数据集进行全面探索。与简单 OHLCV 数据不同，
# TAQ bar 包含 61 个预计算字段，覆盖每个交易分钟的完整微观结构：报价动态、成交执行、
# 主动方行为和流动性状态。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# - 使用 canonical loader 加载并验证 TAQ 分钟 bar；
# - 理解 schema 中报价派生列与成交派生列的区别；
# - 解释空值模式：没有成交的 bar 属于正常情况，不是错误；
# - 分析 trade bucket 字段以衡量主动方行为；
# - 解释 pressure 与 tick direction 指标；
# - 区分交易所成交量与场外 FINRA 活动；
# - 将价差动态与流动性状态联系起来。
#
# <a id="dataset-overview"></a>
#
# ## 数据集概览
#
# | 属性 | 取值 |
# |-----------|-------|
# | **来源** | AlgoSeek TAQ Minute Bars |
# | **覆盖范围** | NASDAQ-100 成分股 |
# | **期间** | 2020–2021 |
# | **频率** | 1 分钟 bar，连续覆盖美东时间 04:00–20:00 |
# | **字段** | 61 个预计算微观结构字段 |
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# 第 §3.2 节“现代市场数据 feed 的结构”中关于 AlgoSeek minute bar 的说明：61 个
# 预计算微观结构字段，作为第 7 章特征工程的输入。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - AlgoSeek TAQ 分钟 bar 位于
#   `data/equities/nasdaq100/minute_bars/year=YYYY/month=MM.parquet`，采用 Hive 分区，
#   通过 `load_nasdaq100_bars` 加载；
# - 配套内容：`11_algoseek_taq_eda` 探索这些 bar 所汇总的底层逐笔数据流。

# %%
"""NASDAQ-100 分钟 bar EDA：探索 AlgoSeek TAQ 分钟 bar 的微观结构字段。"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_nasdaq100_bars
from utils.data_quality import check_ohlc_invariants, describe_coverage, null_rate, per_asset_stats
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
# 始终限制标的数量，避免加载完整 NASDAQ-100 数据时内存不足。
MAX_SYMBOLS = 10
END_DATE = "2020-12-31"

# %%
# 从预设的大市值标的列表中选取前 N 个。
_ALL_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "GOOG", "AVGO", "COST"]
SAMPLE_TICKERS = _ALL_TICKERS[:MAX_SYMBOLS]

print(f"Tickers: {len(SAMPLE_TICKERS)}")

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查数据
#
# NASDAQ-100 分钟 bar 使用 Hive 分区 Parquet：
# `equities/nasdaq100/minute_bars/year={YYYY}/month={MM}.parquet`。

# %% [markdown]
# 这里仅加载少数标的一年的数据。完整数据集包含约 100 只股票、两年分钟频率数据和 61 个字段，行数达数千万，普通
# 笔记本难以容纳。本 Notebook 关注的是数据模式及各字段的分布形态，两者都无需载入完整面板。

# %%
df = load_nasdaq100_bars(
    symbols=SAMPLE_TICKERS,
    start_date="2020-01-01",
    end_date=END_DATE,
    include_microstructure=True,
)

print("=== NASDAQ-100 Minute Bars ===")
print(f"Shape: {df.shape}")
print(f"Symbols: {df['symbol'].n_unique()}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %% [markdown]
# <a id="schema-overview"></a>
#
# ### Schema 概览
#
# TAQ 分钟 bar 包含 61 个字段，并按照其衡量的底层市场机制分为不同字段族。

# %%
# 完整 schema
print("\n=== Schema (All 61 Columns) ===")
for i, (col, dtype) in enumerate(df.schema.items()):
    print(f"  {i + 1:2d}. {col}: {dtype}")

# %% [markdown]
# <a id="column-families"></a>
#
# ### 字段族
#
# 61 个字段可根据衡量对象分为 7 类：
#
# | 字段族 | 代表字段 | 含义 |
# |--------|---------|-------------------|
# | **标识字段** | date、symbol、time、timestamp | 行键 |
# | **Quote OHLC** | `open/high/low/close_bid/ask_price/size/time` | NBBO 动态 |
# | **Trade OHLC** | `first/high/low/last_trade_price/size/time` | 实际成交 |
# | **Spread** | min_spread、max_spread | bar 内买卖价差区间 |
# | **Volume** | volume、finra_volume、total_trades | 场内与场外成交活动 |
# | **Trade Buckets** | trade_at_bid/mid/ask、trade_at_cross | 主动方方向 |
# | **Pressure** | trade_to_mid_vol_weight、uptick/downtick_volume | 方向强度 |

# %%
# 字段族：Quote OHLC
COLUMN_FAMILIES = {
    "Identifiers": ["date", "symbol", "time", "timestamp", "year", "month"],
    "Quote OHLC (Prices)": [
        "open_bid_price",
        "open_ask_price",
        "high_bid_price",
        "high_ask_price",
        "low_bid_price",
        "low_ask_price",
        "close_bid_price",
        "close_ask_price",
    ],
    "Quote OHLC (Sizes)": [
        "open_bid_size",
        "open_ask_size",
        "high_bid_size",
        "high_ask_size",
        "low_bid_size",
        "low_ask_size",
        "close_bid_size",
        "close_ask_size",
    ],
    "Quote OHLC (Times)": [
        "open_bar_time",
        "high_bid_time",
        "high_ask_time",
        "low_bid_time",
        "low_ask_time",
        "close_bar_time",
    ],
}

# %%
# Trade OHLC、价差和成交量字段族。
COLUMN_FAMILIES.update(
    {
        "Trade OHLC": [
            "first_trade_price",
            "first_trade_size",
            "first_trade_time",
            "high_trade_price",
            "high_trade_size",
            "high_trade_time",
            "low_trade_price",
            "low_trade_size",
            "low_trade_time",
            "last_trade_price",
            "last_trade_size",
            "last_trade_time",
        ],
        "Spread": ["min_spread", "max_spread"],
        "Volume": ["volume", "finra_volume", "total_trades", "cancel_size"],
    }
)

# %%
# 成交流、tick direction 和 pressure 字段族。
COLUMN_FAMILIES.update(
    {
        "Trade Buckets": [
            "trade_at_bid",
            "trade_at_bid_mid",
            "trade_at_mid",
            "trade_at_mid_ask",
            "trade_at_ask",
            "trade_at_cross",
        ],
        "Tick Direction": [
            "uptick_volume",
            "downtick_volume",
            "repeat_uptick_volume",
            "repeat_downtick_volume",
            "unknown_tick_volume",
        ],
        "Pressure & VWAP": [
            "vwap",
            "finra_vwap",
            "trade_to_mid_vol_weight",
            "trade_to_mid_vol_weight_rel",
            "time_weight_bid",
            "time_weight_ask",
        ],
        "Quote Count": ["nbbo_quote_count"],
    }
)

# %%
print("\n=== Column Families ===")
for family, cols in COLUMN_FAMILIES.items():
    available = [c for c in cols if c in df.columns]
    print(f"  {family}: {len(available)}/{len(cols)} columns")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 覆盖范围
#
# TAQ 分钟 bar 是**连续的**：美东时间 04:00–20:00 的每分钟都有一行，即使没有成交。
# 这与逐笔数据不同，后者只在事件发生时产生记录。

# %%
# 汇总整体覆盖范围。
cov = describe_coverage(df, time_col="timestamp", asset_col="symbol")
print("=== Coverage ===")
print(f"  Total rows: {cov['rows']:,}")
print(f"  Symbols: {cov['assets']}")
print(f"  Time range: {cov['time_min']} to {cov['time_max']}")
print(f"  Unique timestamps: {cov['unique_times']:,}")

# %%
# 按标的汇总覆盖和成交量统计。
symbol_stats = per_asset_stats(
    df,
    time_col="timestamp",
    asset_col="symbol",
    price_col="last_trade_price",
    volume_col="volume",
)

print("\nPer-Symbol Statistics:")
print(symbol_stats)

# %% [markdown]
# 这些 bar 覆盖延长交易时段，而不只是常规交易时段：均为美东时间，盘前从 04:00 开始，常规交易为 09:30 至 16:00，
# 盘后延续至 20:00。三个时段的市场特征差异很大，因此跨时段计算的统计量会混合三种状态；首先应查看 bar 在三者间的
# 分布。

# %%
df_hours = df.with_columns(pl.col("timestamp").dt.hour().alias("hour"))

hours_dist = (
    df_hours.group_by("hour")
    .agg(pl.len().alias("bars"), pl.col("volume").sum().alias("total_volume"))
    .sort("hour")
)

print("\n=== Bars by Hour (Sample) ===")
print(hours_dist.filter(pl.col("hour").is_in([4, 9, 10, 12, 15, 16, 19])))

# %% [markdown]
# <a id="3-null-patterns-semantic-not-errors"></a>
#
# ## 3. 空值模式：具有业务含义，并非错误
#
# 报价字段和成交字段具有不同的空值语义：
#
# | 字段类型 | 何时为空 | 含义 |
# |-------------|-----------|---------|
# | **Quote 字段** | 很少 | 没有报价活动，非常罕见 |
# | **Trade 字段** | 较常见 | 当分钟没有对应成交 |
#
# Trade 字段为空**不代表数据缺失**，而是正确表示“这一分钟没有交易活动”。
# 这种情况在延长交易时段和流动性较低的股票中很常见。

# %%
# 分字段族检查空值率。
quote_cols = ["open_bid_price", "close_ask_price", "min_spread", "max_spread"]
trade_cols = ["first_trade_price", "last_trade_price", "vwap", "trade_to_mid_vol_weight"]

print("=== Null Rates: Quote Fields (Should Be ~0%) ===")
quote_nulls = null_rate(df, [c for c in quote_cols if c in df.columns])
for row in quote_nulls.iter_rows(named=True):
    print(f"  {row['column']}: {row['null_pct']:.2f}%")

print("\n=== Null Rates: Trade Fields (Expected ~20% with extended hours) ===")
trade_nulls = null_rate(df, [c for c in trade_cols if c in df.columns])
for row in trade_nulls.iter_rows(named=True):
    print(f"  {row['column']}: {row['null_pct']:.1f}%")

print("\nNote: Trade field nulls indicate bars with no trades (normal, not errors)")

# %%
# 按交易 session 统计空值率
df_sessions = df.with_columns(
    pl.when(pl.col("timestamp").dt.hour() < 9)
    .then(pl.lit("Pre-market"))
    .when(
        (pl.col("timestamp").dt.hour() >= 9)
        & ((pl.col("timestamp").dt.hour() > 9) | (pl.col("timestamp").dt.minute() >= 30))
        & (pl.col("timestamp").dt.hour() < 16)
    )
    .then(pl.lit("Regular"))
    .otherwise(pl.lit("Post-market"))
    .alias("session")
)

session_order = ["Pre-market", "Regular", "Post-market"]
session_nulls = (
    df_sessions.group_by("session")
    .agg(
        pl.len().alias("bars"),
        pl.col("last_trade_price").is_null().mean().alias("null_rate"),
    )
    .with_columns(pl.col("session").cast(pl.Enum(session_order)))
    .sort("session")
)

# %% [markdown]
# 无成交 bar 的占比可以作为时段特征：延长交易时段的大多数 bar 为空，而常规交易时段的 bar 几乎都有成交。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
sessions = session_nulls["session"].to_list()
null_pct = (session_nulls["null_rate"] * 100).to_numpy()
bars = ax.bar(sessions, null_pct, color=COLORS["slate"])
bars[null_pct.argmax()].set_color(COLORS["amber"])
for x, v in zip(sessions, null_pct):
    ax.text(x, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=COLORS["neutral"])
ax.set_ylabel("Bars with no trade (%)")
ax.set_xlabel("Trading session")
ax.set_ylim(0, 100)
add_message_title(
    ax,
    "Share of minute bars with no trade, by trading session",
    subtitle="Share of minute bars with a null last trade price, by session",
)
show_with_alt(
    fig,
    "A bar chart with one bar per trading session - pre-market, regular hours and post-market - giving the percentage of minute bars in that session with no trade price, each bar labelled with its value and the largest highlighted.",
)

# %% [markdown]
# <a id="4-data-quality-ohlc-invariants"></a>
#
# ## 4. 数据质量：OHLC 不变量
#
# 有成交的 bar 应满足：High ≥ Low、High ≥ Open/Close、Low ≤ Open/Close。

# %%
# 检查成交价 OHLC 不变量。
invariants = check_ohlc_invariants(
    df,
    open_col="first_trade_price",
    high_col="high_trade_price",
    low_col="low_trade_price",
    close_col="last_trade_price",
    volume_col="volume",
)

print("=== OHLC Invariants (Trade Prices) ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# <a id="5-quote-ohlc-nbbo-dynamics"></a>
#
# ## 5. Quote OHLC：NBBO 状态
#
# Quote 字段记录 bar 内关键时点的 National Best Bid and Offer（NBBO）：
#
# | 字段模式 | 含义 |
# |--------------|---------|
# | `open_bid/ask_price` | bar 开始时的 NBBO；若无更新则以前值延续 |
# | `high_bid/ask_price` | bar 内最高 bid/ask |
# | `low_bid/ask_price` | bar 内最低 bid/ask |
# | `close_bid/ask_price` | bar 结束时的 NBBO |
#
# Quote 字段**不会为空**，因为 NBBO 始终有定义；没有更新时会沿用上一值。

# %%
# 汇总开盘报价和报价规模。
quote_stats = df.select(
    [
        pl.col("open_bid_price").mean().alias("avg_bid"),
        pl.col("open_ask_price").mean().alias("avg_ask"),
        (pl.col("open_ask_price") - pl.col("open_bid_price")).mean().alias("avg_spread"),
        pl.col("open_bid_size").mean().alias("avg_bid_size"),
        pl.col("open_ask_size").mean().alias("avg_ask_size"),
    ]
)

print("=== Quote Statistics ===")
print(quote_stats)

# %%
# 计算中间价和以基点计量的价差
df = df.with_columns(
    ((pl.col("open_bid_price") + pl.col("open_ask_price")) / 2).alias("mid_price"),
)
df = df.with_columns(
    pl.when(pl.col("mid_price") > 0)
    .then((pl.col("open_ask_price") - pl.col("open_bid_price")) / pl.col("mid_price") * 10_000)
    .otherwise(None)
    .alias("spread_bps"),
)

# %% [markdown]
# 价差分布呈厚尾，因此 ECDF 比直方图更易读：大多数 bar 的价差只有几个基点，长尾则来自流动性较低的延长交易时段。

# %%
spread = df.select(pl.col("spread_bps").drop_nulls().drop_nans()).to_series().to_numpy()
p99 = np.quantile(spread, 0.99)
spread_sorted = np.sort(spread)
ecdf = np.arange(1, len(spread_sorted) + 1) / len(spread_sorted)
median = float(np.median(spread))

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(spread_sorted, ecdf, color=COLORS["blue"], linewidth=1.5)
ax.axvline(median, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax.text(median, 0.05, f"median {median:.1f} bps", color=COLORS["neutral"], fontsize=9)
ax.set_xlim(0, p99)
ax.set_xlabel("Quoted spread (bps)")
ax.set_ylabel("Cumulative share of bars")
add_message_title(
    ax,
    "Distribution of the quoted spread across minute bars",
    subtitle="Empirical CDF of quoted spread; x-axis clipped at the 99th percentile",
)
show_with_alt(
    fig,
    "A cumulative distribution curve of the quoted spread in basis points, rising from zero to one, with the horizontal axis clipped at the ninety-ninth percentile so the bulk of the distribution is legible.",
)

# %% [markdown]
# <a id="6-trade-ohlc-actual-executions"></a>
#
# ## 6. Trade OHLC：实际成交
#
# Trade 字段来自实际成交，可能与同一 bar 的报价路径不同：
#
# | 字段 | 含义 |
# |-------|---------|
# | `first_trade_price/size/time` | 当分钟首笔成交 |
# | `high_trade_price/size/time` | 当分钟最高价成交及其规模、时间 |
# | `low_trade_price/size/time` | 当分钟最低价成交及其规模、时间 |
# | `last_trade_price/size/time` | 当分钟末笔成交 |
#
# 当 bar 内没有成交时，Trade 字段为空；延长交易时段中这一情况较常见。

# %%
# 只在有成交的 bar 上汇总成交字段。
trade_stats = df.filter(pl.col("last_trade_price").is_not_null()).select(
    [
        pl.col("first_trade_price").mean().alias("avg_open"),
        pl.col("high_trade_price").mean().alias("avg_high"),
        pl.col("low_trade_price").mean().alias("avg_low"),
        pl.col("last_trade_price").mean().alias("avg_close"),
        pl.col("first_trade_size").mean().alias("avg_first_size"),
        pl.col("last_trade_size").mean().alias("avg_last_size"),
    ]
)

print("=== Trade Statistics (Bars With Trades) ===")
print(trade_stats)

# %%
# 比较成交价与中间价
df = df.with_columns(
    pl.when(pl.col("last_trade_price").is_not_null() & (pl.col("mid_price") > 0))
    .then((pl.col("last_trade_price") - pl.col("mid_price")) / pl.col("mid_price") * 10_000)
    .otherwise(None)
    .alias("last_trade_vs_mid_bps"),
)

print("\n=== Last Trade vs Midpoint (bps) ===")
print(
    df.filter(pl.col("last_trade_vs_mid_bps").is_not_null()).select(
        pl.col("last_trade_vs_mid_bps").quantile(0.01).alias("p1"),
        pl.col("last_trade_vs_mid_bps").quantile(0.25).alias("q25"),
        pl.col("last_trade_vs_mid_bps").median().alias("median"),
        pl.col("last_trade_vs_mid_bps").quantile(0.75).alias("q75"),
        pl.col("last_trade_vs_mid_bps").quantile(0.99).alias("p99"),
    )
)

# %% [markdown]
# <a id="7-trade-buckets-aggressor-direction"></a>
#
# ## 7. Trade Bucket：主动方方向
#
# AlgoSeek 根据每笔成交价相对成交时点 NBBO 的位置汇总成交量：
#
# | Bucket | 成交位置 | 信号 |
# |--------|----------|------|
# | `trade_at_bid` | 最优买价或更低 | **卖方主动**，击穿 bid |
# | `trade_at_bid_mid` | bid 与 mid 之间 | 卖方获得价格改善 |
# | `trade_at_mid` | 中间价 | 中性或撮合成交 |
# | `trade_at_mid_ask` | mid 与 ask 之间 | 买方获得价格改善 |
# | `trade_at_ask` | 最优卖价或更高 | **买方主动**，抬高 offer |
# | `trade_at_cross` | crossed/locked 市场 | 异常，计算不平衡时排除 |
#
# <a id="why-this-matters"></a>
#
# ### 这一点为何重要
#
# **主动方**是为了立即成交而跨越价差的一方。跟踪主动方资金流可以揭示**知情与非知情
# 订单流模式**：
#
# - **较高的 trade_at_ask**：买方更主动，形成看涨压力；
# - **较高的 trade_at_bid**：卖方更主动，形成看跌压力。
#
# > **价格改善**：卖方在 bid 与 mid 之间成交时，获得的价格高于 bid；买方在 mid 与 ask
# > 之间成交时，支付的价格低于 ask。这通常表示场外撮合或隐藏流动性。
#
# `trade_at_cross` 对应 bid ≥ ask 的 locked/crossed 市场。由于主动方方向不明确，
# 计算不平衡时排除这类成交。

# %%
# 汇总各 trade bucket 的成交量。
bucket_cols = [
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
]
available_buckets = [c for c in bucket_cols if c in df.columns]

if available_buckets:
    bucket_stats = df.select([pl.col(c).sum().alias(c) for c in available_buckets])
    total = sum(bucket_stats.row(0))
    bucket_pct = {c: 100 * bucket_stats[c][0] / total for c in available_buckets}

# %% [markdown]
# 将成交桶按主动卖出（成交在 bid）到主动买入（成交在 ask）的顺序绘图，可查看成交量如何分布在价差两侧。中间价附近
# 的分布近似对称是基准状态；持续偏向 ask 或 bid 才是可交易信号。

# %%
order = ["trade_at_bid", "trade_at_bid_mid", "trade_at_mid", "trade_at_mid_ask", "trade_at_ask"]
order = [c for c in order if c in bucket_pct]
labels = [c.replace("trade_at_", "").replace("_", "-") for c in order]
values = [bucket_pct[c] for c in order]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [
    COLORS["negative"],
    COLORS["copper"],
    COLORS["neutral"],
    COLORS["amber"],
    COLORS["positive"],
]
ax.barh(labels, values, color=colors[: len(order)])
for y, v in enumerate(values):
    ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=9, color=COLORS["neutral"])
ax.set_xlabel("Share of classified trade volume (%)")
ax.set_ylabel("Execution location vs NBBO")
ax.invert_yaxis()
add_message_title(
    ax,
    "Traded volume by where the trade printed relative to the quote",
    subtitle="Aggressor buckets ordered seller-aggressive (bid) to buyer-aggressive (ask)",
)
show_with_alt(
    fig,
    "A horizontal bar chart of traded volume by execution location relative to the prevailing quote, ordered from seller-aggressive at the bid through the midpoint to buyer-aggressive at the ask.",
)

# %% [markdown]
# <a id="order-flow-imbalance"></a>
#
# ### 订单流不平衡
#
# 将主动买入和主动卖出成交桶汇总为一个带符号比率，得到订单流不平衡：
#
# $$\text{OFI} = \frac{V_\text{buy} - V_\text{sell}}{V_\text{buy} + V_\text{sell}}$$
#
# 其中，$V_\text{buy}$ 是在中间价或更高价格成交的成交量，$V_\text{sell}$ 是在中间价或更低价格成交的成交量。OFI
# 的范围是 $-1$（全部为主动卖出）至 $+1$（全部为主动买入）。

# %%
# 计算 Order Flow Imbalance（OFI）
if all(
    c in df.columns
    for c in ["trade_at_bid", "trade_at_bid_mid", "trade_at_ask", "trade_at_mid_ask"]
):
    df = df.with_columns(
        (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")).alias("buy_aggressor"),
        (pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")).alias("sell_aggressor"),
    )
    df = df.with_columns(
        pl.when((pl.col("buy_aggressor") + pl.col("sell_aggressor")) > 0)
        .then(
            (pl.col("buy_aggressor") - pl.col("sell_aggressor"))
            / (pl.col("buy_aggressor") + pl.col("sell_aggressor"))
        )
        .otherwise(0.0)
        .alias("order_flow_imbalance"),
    )

    print("=== Order Flow Imbalance (OFI) ===")
    print(
        df.select(
            pl.col("order_flow_imbalance").mean().alias("mean"),
            pl.col("order_flow_imbalance").std().alias("std"),
            pl.col("order_flow_imbalance").quantile(0.25).alias("q25"),
            pl.col("order_flow_imbalance").quantile(0.75).alias("q75"),
        )
    )

# %% [markdown]
# <a id="two-readings-of-the-same-number"></a>
#
# ### 对同一数值的两种解读
#
# 持续的单边订单流有两种方向相反的经典解释，而上方分布正是这两种解释共同依赖的依据。
#
# **动量**解释认为，持续的主动方不平衡代表知情交易者正在执行订单，因此在订单执行过程中，价格会沿订单流方向继续变化。
#
# **反转**解释则认为，同样的不平衡反映了流动性需求；需求停止后，为达成成交而付出的价格让步会反转，因此极端订单流
# 预示价格会朝相反方向变动。
#
# 两种解释的区别不在于不平衡的正负，而在于其预测周期和极端程度；选择哪种解释属于实证问题，本 Notebook 无法定论。
# 若需要设定阈值，应依据实际观测分布——例如该标的自身不平衡值的某个分位数——而不是使用整齐的整数，因为相同数值
# 对成交活跃和成交稀疏的股票含义不同。

# %% [markdown]
# <a id="8-tick-direction-trade-level-momentum"></a>
#
# ## 8. Tick 方向：逐笔成交动量
#
# Tick 方向跟踪每笔成交相对于上一笔成交的价格变化：
#
# | 字段 | 含义 |
# |-------|---------|
# | `uptick_volume` | 成交价高于上一笔成交价的成交量 |
# | `downtick_volume` | 成交价低于上一笔成交价的成交量 |
# | `repeat_uptick_volume` | 价格不变且最近一次非零变动向上的成交量 |
# | `repeat_downtick_volume` | 价格不变且最近一次非零变动向下的成交量 |
# | `unknown_tick_volume` | 当日首笔成交，缺少此前参照 |
#
# <a id="why-this-matters-1"></a>
#
# ### 这一点为何重要
#
# Tick 方向记录每笔成交价相对于前一笔成交价的位置，因此衡量的是价格变化序列，而不是哪一方主动跨越价差。
#
# 下方计算的比率会将平价成交计入前一次价格变动方向：价格上涨后在同一价格成交的数量仍计为 uptick。这是常见口径，
# 需要注意它并不代表价格上涨时成交的股数占比。比如一个 bar 中价格上涨时成交 1 股、随后平价成交 100 股、下跌时成交
# 10 股，该比率仍会远高于一半，尽管下跌时换手的成交量大于上涨时。
#
# 这与订单流不平衡是不同的指标，后者按主动方统计股数。两者通常一致，但并非必然：大额买单逐档向上扫单会产生 uptick；
# 若大额买单全部在一个静止价位成交，则不会产生 uptick。两者出现分歧时，往往正是值得关注的情形。

# %%
tick_cols = ["uptick_volume", "downtick_volume", "repeat_uptick_volume", "repeat_downtick_volume"]
if all(c in df.columns for c in tick_cols):
    df = df.with_columns(
        (
            pl.col("uptick_volume")
            + pl.col("repeat_uptick_volume")
            - pl.col("downtick_volume")
            - pl.col("repeat_downtick_volume")
        ).alias("net_uptick_volume"),
    )
    df = df.with_columns(
        pl.when(
            (
                pl.col("uptick_volume")
                + pl.col("downtick_volume")
                + pl.col("repeat_uptick_volume")
                + pl.col("repeat_downtick_volume")
            )
            > 0
        )
        .then(
            (pl.col("uptick_volume") + pl.col("repeat_uptick_volume"))
            / (
                pl.col("uptick_volume")
                + pl.col("downtick_volume")
                + pl.col("repeat_uptick_volume")
                + pl.col("repeat_downtick_volume")
            )
        )
        .otherwise(0.5)
        .alias("uptick_ratio"),
    )

    print("=== Tick Direction Statistics ===")
    print(
        df.select(
            pl.col("uptick_ratio").mean().alias("avg_uptick_ratio"),
            pl.col("uptick_ratio").std().alias("std_uptick_ratio"),
            pl.col("net_uptick_volume").mean().alias("avg_net_uptick"),
        )
    )

# %% [markdown]
# <a id="9-pressure-indicators-directional-intensity"></a>
#
# ## 9. Pressure 指标：方向强度
#
# Pressure 字段衡量成交价偏离中间价的程度：
#
# | 字段 | 公式 | 范围 |
# |------|------|------|
# | `trade_to_mid_vol_weight` | Σ(trade_price - mid) × volume / Σ volume | 美元 |
# | `trade_to_mid_vol_weight_rel` | 同上，再按 spread 归一化 | 无量纲 |
#
# <a id="why-this-matters-2"></a>
#
# ### 这一点为何重要
#
# - **正 pressure**：成交价高于中间价，表示买入压力；
# - **负 pressure**：成交价低于中间价，表示卖出压力。
#
# **相对 pressure** 用价差归一化，因此可以跨股票比较：在 2 美分价差中偏离中间价 1 美分属于主动成交，而在 20 美分价差
# 中偏离 1 美分则并不显著。分子中的距离最多为半个价差；在该尺度下，中间价为 0，ask 为 0.5，bid 为 -0.5。数值
# 0.25 表示平均成交价位于中间价到 ask 的一半位置。
#
# OFI 按 bucket 统计股数，而 pressure 衡量价格冲击的**幅度**，即交易者将价格推离公允价值的激进程度。

# %%
pressure_cols = ["trade_to_mid_vol_weight", "trade_to_mid_vol_weight_rel"]
if all(c in df.columns for c in pressure_cols):
    print("=== Pressure Indicator Statistics ===")
    print(
        df.filter(pl.col("trade_to_mid_vol_weight_rel").is_not_null()).select(
            pl.col("trade_to_mid_vol_weight").mean().alias("avg_absolute"),
            pl.col("trade_to_mid_vol_weight_rel").mean().alias("avg_relative"),
            pl.col("trade_to_mid_vol_weight_rel").std().alias("std_relative"),
            pl.col("trade_to_mid_vol_weight_rel").quantile(0.10).alias("q10"),
            pl.col("trade_to_mid_vol_weight_rel").quantile(0.90).alias("q90"),
        )
    )

# %% [markdown]
# <a id="10-volume-exchange-vs-off-exchange-finra"></a>
#
# ## 10. 成交量：公开交易所与 FINRA/TRF
#
# 数据分别记录公开交易所成交量和向 FINRA/TRF 报告的场外成交量：
#
# | 字段 | 来源 | 说明 |
# |-------|--------|-------------|
# | `volume` | 公开交易所 | NYSE、NASDAQ、Cboe 等 |
# | `finra_volume` | 场外报告 | dark pool、broker-dealer internalization、OTC 等 |
# | `total_trades` | 全部 | bar 内成交笔数 |
#
# **总成交量 = volume + finra_volume**
#
# > **数据契约**：FINRA Trade Reporting Facility（TRF）收集场外成交报告，包括
# > dark pool、internalizer 和 OTC。这些成交进入 consolidated tape，但不在公开交易所成交。
#
# <a id="why-this-matters-3"></a>
#
# ### 这一点为何重要
#
# 报告设施成交占比表示 bar 中没有在公开交易所打印的成交量。两种差异很大的订单流都会计入其中，单看该占比无法区分：
# 一种是机构为避免展示规模而路由至暗池的订单，另一种是由批发商内部化处理的散户订单。两者都会提高该占比，但原因相反。
#
# 该序列适合用于发现变化：若某个 bar 的场外成交占比明显偏离近期水平，说明路由方式发生了变化；即使无法判断是哪种
# 订单流导致，也值得将其作为条件变量。仅凭占比水平就贴上“机构”或“散户”标签，超出了该数值本身能够支持的结论。

# %%
if "finra_volume" in df.columns:
    df = df.with_columns(
        (pl.col("volume") + pl.col("finra_volume")).alias("total_volume"),
    )
    df = df.with_columns(
        pl.when(pl.col("total_volume") > 0)
        .then(pl.col("finra_volume") / pl.col("total_volume"))
        .otherwise(0.0)
        .alias("finra_share"),
    )

    print("=== Volume Statistics ===")
    print(
        df.select(
            pl.col("volume").sum().alias("exchange_volume"),
            pl.col("finra_volume").sum().alias("finra_volume"),
            pl.col("total_volume").sum().alias("total_volume"),
            (pl.col("finra_volume").sum() / pl.col("total_volume").sum()).alias("finra_share"),
        )
    )
    # FINRA 成交占比的日内形态见第 14 节。

# %% [markdown]
# <a id="11-spread-liquidity-conditions"></a>
#
# ## 11. Spread：流动性状态
#
# Spread 字段记录 bar 内 NBBO 价差范围：
#
# | 字段 | 含义 | 说明 |
# |-------|---------|------|
# | `min_spread` | bar 内最小价差 | **0 表示 locked/crossed 市场** |
# | `max_spread` | bar 内最大价差 | 扩大表示市场压力 |
#
# **min_spread = 0 是异常指标**，不是“免费流动性”。它表示 bid ≥ ask 的 locked 或
# crossed 市场，反映市场压力。

# %%
if "min_spread" in df.columns:
    # 价差统计量
    print("=== Spread Statistics ===")
    print(
        df.select(
            pl.col("min_spread").mean().alias("avg_min_spread"),
            pl.col("max_spread").mean().alias("avg_max_spread"),
            (pl.col("min_spread") == 0).mean().alias("locked_market_rate"),
        )
    )
    # 日内价差曲线见第 14 节。

# %% [markdown]
# <a id="12-vwap-and-time-weighted-prices"></a>
#
# ## 12. VWAP 与时间加权报价
#
# | 字段 | 含义 |
# |-------|---------|
# | `vwap` | 公开交易所成交的成交量加权均价 |
# | `finra_vwap` | FINRA/TRF 报告成交的 VWAP |
# | `time_weight_bid` | bar 内 NBBO bid 的时间加权均价 |
# | `time_weight_ask` | bar 内 NBBO ask 的时间加权均价 |

# %%
vwap_cols = ["vwap", "finra_vwap", "time_weight_bid", "time_weight_ask"]
available_vwap = [c for c in vwap_cols if c in df.columns]

if available_vwap:
    print("=== VWAP and Time-Weighted Prices ===")
    for col in available_vwap:
        non_null = df.filter(pl.col(col).is_not_null())
        if len(non_null) > 0:
            avg = non_null[col].mean()
            null_pct = 100 * (len(df) - len(non_null)) / len(df)
            if avg is not None:
                print(f"  {col}: avg=${avg:.2f}, {null_pct:.1f}% null")
            else:
                print(f"  {col}: no valid values, {null_pct:.1f}% null")
        else:
            print(f"  {col}: all null")
else:
    print("=== VWAP columns not present in this dataset ===")

# %% [markdown]
# <a id="13-visualizations-single-day-deep-dive"></a>
#
# ## 13. 可视化：单日深入分析

# %%
# 选择成交量最高的 symbol 和交易日
vol_col = "total_volume" if "total_volume" in df.columns else "volume"

top_symbol = (
    df.group_by("symbol")
    .agg(pl.col(vol_col).sum().alias("tv"))
    .sort("tv", descending=True)
    .select("symbol")
    .row(0)[0]
)

top_day = (
    df.filter(pl.col("symbol") == top_symbol)
    .with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    .group_by("timestamp")
    .agg(pl.col(vol_col).sum().alias("day_vol"))
    .sort("day_vol", descending=True)
    .select("timestamp")
    .row(0)[0]
)

df_day = (
    df.filter(pl.col("symbol") == top_symbol)
    .filter(pl.col("timestamp").dt.date() == pl.lit(top_day))
    .sort("timestamp")
)

print(f"=== Deep Dive: {top_symbol} on {top_day} ({df_day.height:,} bars) ===")

# %%
# 多面板微观结构仪表板：每种机制一行，共用时间轴。
fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(FIGSIZE["single"][0], 9), sharex=True)

ts = df_day["timestamp"].to_numpy()

# 面板 1：价格与中间价。
if "last_trade_price" in df_day.columns:
    axes[0].plot(
        ts,
        df_day["last_trade_price"].to_numpy(),
        color=COLORS["blue"],
        linewidth=1,
        label="Last trade",
    )
if "mid_price" in df_day.columns:
    axes[0].plot(
        ts,
        df_day["mid_price"].to_numpy(),
        color=COLORS["neutral"],
        alpha=0.8,
        linewidth=1,
        linestyle="--",
        label="Midpoint",
    )
axes[0].set_ylabel("Price ($)")
axes[0].legend(loc="upper left")
add_message_title(
    axes[0],
    f"A single session in five microstructure views: {top_symbol} on {top_day}",
    subtitle="Price, spread, volume, order-flow imbalance, and tick direction share one clock",
)

# 面板 2：价差
if "spread_bps" in df_day.columns:
    axes[1].fill_between(ts, df_day["spread_bps"].to_numpy(), color=COLORS["amber"], alpha=0.6)
    axes[1].set_ylabel("Spread (bps)")

# 面板 3：成交量（交易所内与场外）。
if "volume" in df_day.columns and "finra_volume" in df_day.columns:
    axes[2].bar(
        ts, df_day["volume"].to_numpy(), width=0.0005, label="Exchange", color=COLORS["blue"]
    )
    axes[2].bar(
        ts,
        df_day["finra_volume"].to_numpy(),
        width=0.0005,
        bottom=df_day["volume"].to_numpy(),
        label="Off-exchange (FINRA)",
        color=COLORS["copper"],
        alpha=0.9,
    )
    axes[2].set_ylabel("Volume (shares, log)")
    axes[2].set_yscale("log")
    axes[2].legend(loc="upper right")

# 面板 4：OFI（买方占优时为绿色，卖方占优时为红色）。
if "order_flow_imbalance" in df_day.columns:
    ofi = df_day["order_flow_imbalance"].to_numpy()
    bar_colors = [COLORS["positive"] if x > 0 else COLORS["negative"] for x in ofi]
    axes[3].bar(ts, ofi, width=0.0005, color=bar_colors, alpha=0.8)
    axes[3].set_ylabel("OFI (-1 to +1)")
    axes[3].axhline(y=0, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    axes[3].set_ylim(-1, 1)

# 面板 5：Uptick ratio
if "uptick_ratio" in df_day.columns:
    axes[4].plot(ts, df_day["uptick_ratio"].to_numpy(), color=COLORS["blue"], alpha=0.9)
    axes[4].set_ylabel("Uptick ratio")
    axes[4].axhline(y=0.5, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    axes[4].set_ylim(0, 1)
    axes[4].set_xlabel("Time (ET)")

# 单个交易时段：共用 x 轴每 2 小时标注一次 HH:MM（sharex 会将刻度传递到所有面板）。
axes[4].xaxis.set_major_locator(mdates.HourLocator(interval=2))
axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

show_with_alt(
    fig,
    "Five stacked panels sharing a clock-time axis over one trading day for one symbol: the traded price, the quoted spread in basis points, traded volume per minute, the order-flow imbalance drawn as bars green above zero and red below, and the uptick ratio with a reference line at one half.",
)

# %% [markdown]
# <a id="14-intraday-patterns"></a>
#
# ## 14. 日内模式
#
# 关键微观结构指标在一个交易日内呈现不同的模式。

# %%
# 计算 RTH 09:30–16:00 的小时均值
df_rth_hours = (
    df.filter((pl.col("timestamp").dt.hour() >= 10) & (pl.col("timestamp").dt.hour() < 16))
    .with_columns(pl.col("timestamp").dt.hour().alias("hour"))
    .group_by("hour")
    .agg(
        pl.col("spread_bps").mean().alias("avg_spread"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("finra_share").mean().alias("avg_finra_share")
        if "finra_share" in df.columns
        else pl.lit(0).alias("avg_finra_share"),
        pl.col("order_flow_imbalance").std().alias("ofi_volatility")
        if "order_flow_imbalance" in df.columns
        else pl.lit(0).alias("ofi_volatility"),
    )
    .sort("hour")
)

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

hours = df_rth_hours["hour"].to_numpy()

# 价差模式。
axes[0, 0].plot(hours, df_rth_hours["avg_spread"].to_numpy(), marker="o", color=COLORS["amber"])
axes[0, 0].set_xlabel("Hour (ET)")
axes[0, 0].set_ylabel("Spread (bps)")
axes[0, 0].set_title("Average quoted spread", loc="left", color=COLORS["blue"])

# 成交量模式。
axes[0, 1].bar(hours, df_rth_hours["total_volume"].to_numpy() / 1e9, color=COLORS["blue"])
axes[0, 1].set_xlabel("Hour (ET)")
axes[0, 1].set_ylabel("Exchange volume (billion shares)")
axes[0, 1].set_title("Traded volume", loc="left", color=COLORS["blue"])

# FINRA 占比模式
if "finra_share" in df.columns:
    axes[1, 0].plot(
        hours, df_rth_hours["avg_finra_share"].to_numpy() * 100, marker="o", color=COLORS["copper"]
    )
    axes[1, 0].set_xlabel("Hour (ET)")
    axes[1, 0].set_ylabel("Off-exchange share (%)")
    axes[1, 0].set_title("Off-exchange (FINRA) share", loc="left", color=COLORS["blue"])

# OFI 波动模式
if "order_flow_imbalance" in df.columns:
    axes[1, 1].plot(
        hours, df_rth_hours["ofi_volatility"].to_numpy(), marker="o", color=COLORS["positive"]
    )
    axes[1, 1].set_xlabel("Hour (ET)")
    axes[1, 1].set_ylabel("OFI standard deviation")
    axes[1, 1].set_title("Order-flow imbalance volatility", loc="left", color=COLORS["blue"])

fig.suptitle(
    "Four minute-bar measures by hour of the trading session",
    x=0.01,
    ha="left",
    fontsize=13,
    color=COLORS["blue"],
    fontweight="semibold",
)
show_with_alt(
    fig,
    "Four panels in a two-by-two grid, each plotting one measure against hour of the regular trading session with a marker per hour: the average quoted spread, traded volume, the share of volume printed off-exchange, and the standard deviation of order-flow imbalance.",
)

# %% [markdown]
# <a id="15-trading-mechanism-menu-connecting-fields-to-strategies"></a>
#
# ## 15. 交易机制菜单：将字段与策略联系起来
#
# TAQ 分钟 bar 中的微观结构字段对应特定交易机制：
#
# <a id="what-each-family-of-fields-is-evidence-about"></a>
#
# ### 各类字段分别能提供什么证据
#
# 该数据集的价值在于，它预先计算了同一分钟的多个独立视角。下面说明每种视角能够支持什么结论、又不能支持什么。
#
# **主动方方向**（`trade_at_bid`、`trade_at_ask` 及据此计算的不平衡）表示哪一方主动跨越了价差。这可用于判断谁在
# 需求流动性，也是动量和反转两种解释共同使用的输入，因此单凭它无法区分两者。
#
# **Tick 方向**（`uptick_volume`、`downtick_volume`）表示相邻成交之间的价格变化方向。它大多数时候与主动方方向一致；
# 当大额订单在单一价位成交、而非逐档扫过订单簿时，两者会出现分歧，因此这种分歧比单独观察任一序列更有信息量。
#
# **Pressure** 表示平均成交价偏离中间价的幅度。`trade_to_mid_vol_weight` 以美元表示这一距离；
# `trade_to_mid_vol_weight_rel` 则用价差对其归一化，适合跨股票比较。方向和强度回答的是不同问题，而这个指标测量的是强度。
#
# **价差和报价数量**（`spread_bps`、`min_spread`、`nbbo_quote_count`）描述市场状态，而非订单流。价差扩大且报价数
# 下降，说明做市商正在后撤；`min_spread` 为零表示锁定或交叉市场，解读该 bar 的其他信息前应先注意这一数据状态。
#
# **场外成交占比**（`finra_volume`）表示 bar 中有多少成交没有在公开交易场所打印出来；这是路由信息，而非方向信息。
#
# 这些字段本身都不是策略。要将其转化为策略，还需要本 Notebook 未执行的两项工作：将信号滞后于其要预测的收益，进行
# 前瞻检验；并将策略收益与实际交易成本进行比较。第 7 章及后续章节会进行这两项工作。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# <a id="dataset-structure"></a>
#
# ### 数据结构
#
# 1. **61 个字段**分为 7 类：标识字段、Quote OHLC、Trade OHLC、spread、volume、
#    trade bucket 和 pressure 指标；
# 2. **连续 bar**：美东时间 04:00–20:00 每分钟都有一行，即使没有成交；
# 3. **空值语义**：Trade 字段为空表示没有成交，属于正常情况；Quote 字段不会为空。
#
# <a id="quote-vs-trade-fields"></a>
#
# ### Quote 与 Trade 字段
#
# | 维度 | Quote 字段 | Trade 字段 |
# |--------|--------------|--------------|
# | 来源 | NBBO 状态及更新 | 实际成交 |
# | 何时为空 | 不会，为空时以前值延续 | bar 内没有成交 |
# | 示例 | open_bid_price、close_ask_price | first_trade_price、vwap |
#
# <a id="taq-field-families-and-trading-mechanisms"></a>
#
# ### TAQ 字段族与交易机制
#
# | 字段族 | 关键字段 | 交易机制 |
# |--------|------------|-------------------|
# | **Trade Buckets** | trade_at_bid/ask | 主动方方向 → OFI |
# | **Tick Direction** | uptick/downtick_volume | 逐笔成交动量 |
# | **Pressure** | trade_to_mid_vol_weight | 方向强度 |
# | **FINRA** | finra_volume | 机构活动 |
# | **Spread** | min/max_spread | 流动性状态 |
#
# <a id="key-microstructure-insights"></a>
#
# ### 关键微观结构结论
#
# 1. **主动方不平衡有界且有方向性**，取值范围从完全由卖方主动到完全由买方主动。持续不平衡有两种标准解释，方向相反；
#    本 Notebook 不会在两者之间作出选择。
# 2. **大量成交量从未经过公开交易场所。** 场外成交序列会显示其占比，但它混合了机构订单与被内部化处理的散户订单，
#    因此其绝对水平不如变化趋势容易解释。
# 3. **价差在交易时段内有特定形态**，上图展示了这一点；按 bar 计算的统计量会因 bar 所处时段不同而基于差异很大的市场状态。
# 4. **最小价差为零表示锁定或交叉市场**，应将其识别为一种状态，而不是纳入平均值。
#
# <a id="why-algoseek-taq-is-valuable"></a>
#
# ### AlgoSeek TAQ 的价值
#
# - **由逐笔数据预先计算**：节省大量处理时间；
# - **语义丰富**：在 OHLCV 之外提供主动方、pressure 和 FINRA 字段；
# - **适用于机器学习**：字段可以直接作为特征，也可以作为特征构造的基础。
#
# <a id="chapter-3-vs-chapter-8-scope"></a>
#
# ### 第 3 章与第 8 章的范围
#
# | 本 Notebook（第 3 章） | 第 8 章 Notebook |
# |---------------------|---------------------|
# | 理解字段含义 | 构造预测性 alpha factor |
# | 数据质量与语义 | Kyle's Lambda、Amihud、VPIN |
# | 解释交易机制 | 特征选择与正交化 |
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **第 3 章 `11_algoseek_taq_eda`**：探索 TAQ 逐笔数据
# - **第 8 章 `08_financial_features/02_microstructure_features`**：构建 alpha 因子（Kyle's Lambda、VPIN）
# - **第 9 章**：评估特征的预测能力
# - **第 12 章**：使用微观结构特征构建机器学习模型
