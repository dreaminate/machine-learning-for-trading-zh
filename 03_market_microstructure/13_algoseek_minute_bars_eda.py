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
# # NASDAQ-100 分钟 bar：探索性分析
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 对 AlgoSeek TAQ 分钟 bar 数据集进行全面探索。与简单 OHLCV 数据不同，
# TAQ bar 包含 61 个预计算字段，覆盖每个交易分钟的完整微观结构：报价动态、成交执行、
# 主动方行为和流动性状态。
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
# ## 对应章节
#
# 第 §3.2 节“现代市场数据 feed 的结构”中关于 AlgoSeek minute bar 的说明：61 个
# 预计算微观结构字段，作为第 7 章特征工程的输入。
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

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import polars as pl

from data import load_nasdaq100_bars
from utils.data_quality import check_ohlc_invariants, describe_coverage, null_rate, per_asset_stats

# Polars 显示配置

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
# ## 1. 加载并检查数据
#
# NASDAQ-100 分钟 bar 使用 Hive 分区 Parquet：
# `equities/nasdaq100/minute_bars/year={YYYY}/month={MM}.parquet`。

# %%
# 加载全部微观结构字段，并将日期限制在 2020 年以控制内存占用。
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
# ### Schema 概览
#
# TAQ 分钟 bar 包含 61 个字段，并按照其衡量的底层市场机制分为不同字段族。

# %%
# 完整 schema
print("\n=== Schema (All 61 Columns) ===")
for i, (col, dtype) in enumerate(df.schema.items()):
    print(f"  {i + 1:2d}. {col}: {dtype}")

# %% [markdown]
# ### 字段族
#
# 61 个字段可根据衡量对象分为 7 类：
#
# | 字段族 | 代表字段 | 含义 |
# |--------|---------|-------------------|
# | **标识字段** | date、symbol、time、timestamp | 行键 |
# | **Quote OHLC** | open/high/low/close bid/ask price、size、time | NBBO 动态 |
# | **Trade OHLC** | first/high/low/last trade price、size、time | 实际成交 |
# | **Spread** | min_spread、max_spread | bar 内买卖价差区间 |
# | **Volume** | volume、finra_volume、total_trades | 场内与场外成交活动 |
# | **Trade Buckets** | trade_at_bid/mid/ask、trade_at_cross | 主动方方向 |
# | **Pressure** | trade_to_mid_vol_weight、uptick/downtick_volume | 方向强度 |

# %%
# 字段族：Quote OHLC
COLUMN_FAMILIES = {
    "Identifiers": ["timestamp", "symbol", "time", "timestamp", "year", "month"],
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

# %%
# 按小时统计 bar 数量与成交量。数据覆盖盘前 04:00–09:30、RTH 09:30–16:00
# 和盘后 16:00–20:00。
df_hours = df.with_columns(pl.col("timestamp").dt.hour().alias("hour"))

hours_dist = (
    df_hours.group_by("hour")
    .agg(pl.len().alias("bars"), pl.col("volume").sum().alias("total_volume"))
    .sort("hour")
)

print("\n=== Bars by Hour (Sample) ===")
print(hours_dist.filter(pl.col("hour").is_in([4, 9, 10, 12, 15, 16, 19])))

# %% [markdown]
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

session_nulls = (
    df_sessions.group_by("session")
    .agg(
        pl.len().alias("bars"),
        pl.col("last_trade_price").is_null().mean().alias("null_rate"),
    )
    .sort("session")
)

print("\n=== Trade Null Rates by Session ===")
for row in session_nulls.iter_rows(named=True):
    print(f"  {row['session']}: {row['null_rate'] * 100:.1f}% null ({row['bars']:,} bars)")

# %% [markdown]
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

print("\n=== Spread Distribution (bps) ===")
print(
    df.select(
        pl.col("spread_bps").min().alias("min"),
        pl.col("spread_bps").quantile(0.25).alias("q25"),
        pl.col("spread_bps").median().alias("median"),
        pl.col("spread_bps").quantile(0.75).alias("q75"),
        pl.col("spread_bps").max().alias("max"),
    )
)

# %% [markdown]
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

    print("=== Trade Bucket Volume Distribution ===")
    total = sum(bucket_stats.row(0))
    for col in available_buckets:
        vol = bucket_stats[col][0]
        pct = 100 * vol / total if total > 0 else 0
        print(f"  {col}: {vol:,} shares ({pct:.1f}%)")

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

    print("\n=== Order Flow Imbalance (OFI) ===")
    print("OFI = (buy_aggressor - sell_aggressor) / (buy_aggressor + sell_aggressor)")
    print("Range: -1 (all sellers) to +1 (all buyers)\n")
    print(
        df.select(
            pl.col("order_flow_imbalance").mean().alias("mean"),
            pl.col("order_flow_imbalance").std().alias("std"),
            pl.col("order_flow_imbalance").quantile(0.25).alias("q25"),
            pl.col("order_flow_imbalance").quantile(0.75).alias("q75"),
        )
    )

# %% [markdown]
# ### 交易假设：OFI 动量与反转
#
# **动量假设**：持续的主动方不平衡可以预测短期价格方向。
#
# | 信号 | 条件 | 预期结果 |
# |------|------|----------|
# | 强买入压力 | OFI 连续多个 bar > 0.3 | 价格上涨 |
# | 强卖出压力 | OFI 连续多个 bar < -0.3 | 价格下跌 |
#
# **反转假设**：极端 OFI 会引起短期均值回归。
#
# | 信号 | 条件 | 预期结果 |
# |------|------|----------|
# | 极端买入 | OFI > 0.7，买盘耗尽 | 可能向下反转 |
# | 极端卖出 | OFI < -0.7，恐慌抛售 | 可能向上反转 |
#
# 这些假设构成后续章节所开发的**订单流反转策略**的基础。

# %% [markdown]
# ## 8. Tick Direction：逐笔成交价方向
#
# Tick direction 比较每笔成交价与上一笔成交价：
#
# | 字段 | 含义 |
# |-------|---------|
# | `uptick_volume` | 成交价高于上一笔成交价的成交量 |
# | `downtick_volume` | 成交价低于上一笔成交价的成交量 |
# | `repeat_uptick_volume` | 价格不变且最近一次非零变动向上的成交量 |
# | `repeat_downtick_volume` | 价格不变且最近一次非零变动向下的成交量 |
# | `unknown_tick_volume` | 当日首笔成交，缺少此前参照 |
#
# ### 这一点为何重要
#
# Tick direction 在逐笔成交层面刻画**价格动量**。与简单收益率不同，它反映价格逐笔变化的
# 实际方向。uptick ratio 持续高于 0.5 表示买入动量，低于 0.5 表示卖出动量。
#
# 这与 OFI 不同：tick direction 衡量**连续价格变化**，OFI 衡量**主动方方向**。
# 两者都很有用，但捕捉订单流的不同侧面。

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
# ## 9. Pressure 指标：方向强度
#
# Pressure 字段衡量成交价偏离中间价的程度：
#
# | 字段 | 公式 | 范围 |
# |------|------|------|
# | `trade_to_mid_vol_weight` | Σ(trade_price - mid) × volume / Σ volume | 美元 |
# | `trade_to_mid_vol_weight_rel` | 同上，再按 spread 归一化 | 无量纲 |
#
# ### 这一点为何重要
#
# - **正 pressure**：成交价高于中间价，表示买入压力；
# - **负 pressure**：成交价低于中间价，表示卖出压力。
#
# **相对值**按价差归一化，因此可在价格水平和流动性不同的股票之间比较。相对 pressure
# 为 0.5 表示成交价平均位于中间价与 ask 的中点，符合持续买入的情形。
#
# OFI 按 bucket 统计股份数，而 pressure 衡量价格冲击的**幅度**，即交易者将价格推离
# fair value 的激进程度。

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
# ### 这一点为何重要
#
# - **FINRA 占比较高（>40%）**：机构活动、寻求匿名性的大额交易；
# - **FINRA 占比较低（<20%）**：零售主导、较小规模的交易；
# - **FINRA 成交量激增**：可能表示寻求降低市场冲击的大宗交易。
#
# 该指标可以用于交易策略的 **regime 筛选**：某些信号在机构或零售主导的 regime 中
# 表现更好。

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

    # 按小时统计 FINRA 占比，观察日内模式
    df_rth = df.filter((pl.col("timestamp").dt.hour() >= 10) & (pl.col("timestamp").dt.hour() < 16))

    hourly_finra = (
        df_rth.with_columns(pl.col("timestamp").dt.hour().alias("hour"))
        .group_by("hour")
        .agg(pl.col("finra_share").mean().alias("avg_finra_share"))
        .sort("hour")
    )

    print("\n=== FINRA Share by Hour (RTH) ===")
    for row in hourly_finra.iter_rows(named=True):
        print(f"  {row['hour']:02d}:00: {row['avg_finra_share'] * 100:.1f}%")

# %% [markdown]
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

    # 按小时统计价差
    hourly_spread = (
        df_rth.with_columns(pl.col("timestamp").dt.hour().alias("hour"))
        .group_by("hour")
        .agg(
            pl.col("spread_bps").mean().alias("avg_spread_bps"),
            (pl.col("min_spread") == 0).mean().alias("locked_rate"),
        )
        .sort("hour")
    )

    print("\n=== Spread by Hour (RTH) ===")
    for row in hourly_spread.iter_rows(named=True):
        print(
            f"  {row['hour']:02d}:00: {row['avg_spread_bps']:.1f} bps, "
            f"{row['locked_rate'] * 100:.2f}% locked"
        )

# %% [markdown]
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
# 多面板微观结构 dashboard
fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(14, 12), sharex=True)

ts = df_day["timestamp"].to_numpy()

# 面板 1：价格
if "last_trade_price" in df_day.columns:
    axes[0].plot(ts, df_day["last_trade_price"].to_numpy(), label="Last Trade", linewidth=1)
if "mid_price" in df_day.columns:
    axes[0].plot(ts, df_day["mid_price"].to_numpy(), label="Midpoint", alpha=0.7, linestyle="--")
axes[0].set_ylabel("Price ($)")
axes[0].legend(loc="upper left")
axes[0].set_title(f"{top_symbol} - {top_day} - Microstructure Dashboard")

# 面板 2：价差
if "spread_bps" in df_day.columns:
    axes[1].fill_between(ts, df_day["spread_bps"].to_numpy(), color="orange", alpha=0.5)
    axes[1].set_ylabel("Spread (bps)")

# 面板 3：成交量
if "volume" in df_day.columns and "finra_volume" in df_day.columns:
    axes[2].bar(ts, df_day["volume"].to_numpy(), width=0.0005, label="Exchange", color="steelblue")
    axes[2].bar(
        ts,
        df_day["finra_volume"].to_numpy(),
        width=0.0005,
        bottom=df_day["volume"].to_numpy(),
        label="FINRA",
        color="purple",
        alpha=0.7,
    )
    axes[2].set_ylabel("Volume")
    axes[2].set_yscale("log")
    axes[2].legend(loc="upper right")

# 面板 4：OFI
if "order_flow_imbalance" in df_day.columns:
    ofi = df_day["order_flow_imbalance"].to_numpy()
    colors = ["green" if x > 0 else "red" for x in ofi]
    axes[3].bar(ts, ofi, width=0.0005, color=colors, alpha=0.7)
    axes[3].set_ylabel("OFI")
    axes[3].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    axes[3].set_ylim(-1, 1)

# 面板 5：Uptick ratio
if "uptick_ratio" in df_day.columns:
    axes[4].plot(ts, df_day["uptick_ratio"].to_numpy(), color="green", alpha=0.7)
    axes[4].set_ylabel("Uptick Ratio")
    axes[4].axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    axes[4].set_ylim(0, 1)
    axes[4].set_xlabel("Time (ET)")

plt.tight_layout()
plt.show()

# 清理大型数组，释放内存
del ts, fig, axes
import gc

gc.collect()

# %% [markdown]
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
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

hours = df_rth_hours["hour"].to_numpy()

# 价差模式
axes[0, 0].plot(hours, df_rth_hours["avg_spread"].to_numpy(), marker="o", color="orange")
axes[0, 0].set_xlabel("Hour (ET)")
axes[0, 0].set_ylabel("Spread (bps)")
axes[0, 0].set_title("Average Spread by Hour")
axes[0, 0].grid(True, alpha=0.3)

# 成交量模式
axes[0, 1].bar(hours, df_rth_hours["total_volume"].to_numpy() / 1e9, color="steelblue")
axes[0, 1].set_xlabel("Hour (ET)")
axes[0, 1].set_ylabel("Volume (Billions)")
axes[0, 1].set_title("Total Volume by Hour")
axes[0, 1].grid(True, alpha=0.3)

# FINRA 占比模式
if "finra_share" in df.columns:
    axes[1, 0].plot(
        hours, df_rth_hours["avg_finra_share"].to_numpy() * 100, marker="o", color="purple"
    )
    axes[1, 0].set_xlabel("Hour (ET)")
    axes[1, 0].set_ylabel("FINRA Share (%)")
    axes[1, 0].set_title("Off-Exchange Activity by Hour")
    axes[1, 0].grid(True, alpha=0.3)

# OFI 波动模式
if "order_flow_imbalance" in df.columns:
    axes[1, 1].plot(hours, df_rth_hours["ofi_volatility"].to_numpy(), marker="o", color="green")
    axes[1, 1].set_xlabel("Hour (ET)")
    axes[1, 1].set_ylabel("OFI Std Dev")
    axes[1, 1].set_title("Order Flow Imbalance Volatility by Hour")
    axes[1, 1].grid(True, alpha=0.3)

plt.suptitle("Intraday Microstructure Patterns", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 15. 交易机制菜单：将字段与策略联系起来
#
# TAQ 分钟 bar 中的微观结构字段对应特定交易机制：
#
# ### 日内动量 / 趋势持续
#
# **特征**：`order_flow_imbalance`、`uptick_ratio`、`trade_to_mid_vol_weight`
#
# | 信号 | 条件 | 策略 |
# |------|------|------|
# | OFI 连续 5 个以上 bar > 0.3 | 持续买入 | 跟随动量 |
# | Uptick ratio > 0.6 | 价格上行 | 保持多头仓位 |
# | 正 pressure 持续 | 主动买入 | 预期价格延续 |
#
# ### 流动性冲击 / 价差扩大
#
# **特征**：`spread_bps`、`nbbo_quote_count`、`min_spread`
#
# | 信号 | 条件 | 策略 |
# |------|------|------|
# | Spread > 滚动均值的 2 倍 | 流动性撤出 | 减小仓位规模 |
# | min_spread = 0 | Locked/crossed 市场 | 快速市场，暂停交易 |
# | Quote count 下降 | 做市商退出 | 提高执行紧迫度 |
#
# ### 隐藏流动性 / 机构 regime
#
# **特征**：`finra_share`、`finra_volume`
#
# | 信号 | 条件 | 策略 |
# |------|------|------|
# | FINRA share > 40% | 机构活动 | 可能出现更大波动 |
# | FINRA 较前几个 bar 激增 | 大宗交易 | 观察价格是否延续 |
# | FINRA share < 20% | 零售主导 | 均值回归可能有效 |
#
# ### 均值回归 / 买卖盘耗尽
#
# **特征**：`order_flow_imbalance` 的极端值
#
# | 信号 | 条件 | 策略 |
# |------|------|------|
# | OFI > 0.7 | 极端买入，买盘耗尽 | 反向操作 |
# | OFI < -0.7 | 极端卖出，恐慌抛售 | 逢低买入 |
#
# > 这些机制构成第 7–12 章所开发的**订单流反转策略**的基础。后续章节会将这些原始字段
# > 转换为预测性 alpha factor。

# %% [markdown]
# ## 核心要点
#
# ### 数据结构
#
# 1. **61 个字段**分为 7 类：标识字段、Quote OHLC、Trade OHLC、spread、volume、
#    trade bucket 和 pressure 指标；
# 2. **连续 bar**：美东时间 04:00–20:00 每分钟都有一行，即使没有成交；
# 3. **空值语义**：Trade 字段为空表示没有成交，属于正常情况；Quote 字段不会为空。
#
# ### Quote 与 Trade 字段
#
# | 维度 | Quote 字段 | Trade 字段 |
# |--------|--------------|--------------|
# | 来源 | NBBO 状态及更新 | 实际成交 |
# | 何时为空 | 不会，为空时以前值延续 | bar 内没有成交 |
# | 示例 | open_bid_price、close_ask_price | first_trade_price、vwap |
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
# ### 关键微观结构结论
#
# 1. **Order Flow Imbalance（OFI）**：衡量主动方方向，取值范围为 -1 至 +1；
#    - 持续 OFI 可以预测短期动量；
#    - 极端 OFI（>0.7 或 <-0.7）表示可能发生反转。
# 2. **FINRA 占比**：约 45% 的成交量来自场外，反映机构活动；
# 3. **价差动态**：开盘和收盘时较宽，午间最窄；
# 4. **Locked 市场**：`min_spread=0` 表示市场压力，罕见但重要。
#
# ### AlgoSeek TAQ 的价值
#
# - **由逐笔数据预先计算**：节省大量处理时间；
# - **语义丰富**：在 OHLCV 之外提供主动方、pressure 和 FINRA 字段；
# - **适用于机器学习**：字段可以直接作为特征，也可以作为特征构造的基础。
#
# ### 第 3 章与第 8 章的范围
#
# | 本 Notebook（第 3 章） | 第 8 章 Notebook |
# |---------------------|---------------------|
# | 理解字段含义 | 构造预测性 alpha factor |
# | 数据质量与语义 | Kyle's Lambda、Amihud、VPIN |
# | 解释交易机制 | 特征选择与正交化 |
#
# ### 后续内容
#
# - **第 3 章 `11_algoseek_taq_eda`**：探索 TAQ 逐笔数据；
# - **第 8 章 `microstructure_features.py`**：构造 Kyle's Lambda、VPIN 等 alpha factor；
# - **第 9 章**：评估特征预测能力；
# - **第 12 章**：使用微观结构特征构建机器学习模型。
