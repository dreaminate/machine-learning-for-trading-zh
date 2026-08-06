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
# # Databento MBO：订单流预测能力
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 检验 NVDA 的 1 分钟订单流不平衡是否包含下一分钟收益率信息，并比较基于 bar 参考价格
# 的 markout 与基于决策时买卖报价的可执行 markout，观察 §3.3 所强调的统计信号与实际
# 交易 P&L 之间的差距。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 使用 `08_databento_lob_reconstruction` 写出的 LOB 重建 Parquet 构建分钟级 OFI；
# - 衡量 1、5、10、30 分钟多个周期的预测能力，识别短样本中微小且噪声较大的相关性；
# - 区分参考价格 markout 与可执行 markout，并解释价差和排队动态为何会主导短周期 P&L。
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中“LOB 典型事实：预测模式”部分对可交易性的说明。
#
# ## 前置条件
#
# - 以下目录中存在 Databento XNAS-ITCH MBO Parquet：
#   `data/equities/market/microstructure/market_by_order/NVDA/`，样本为 2024 年
#   11 月的 10 个交易日。
#
# ## 数据源
#
# Databento 提供 **Market-by-Order（MBO）** 数据：
# - 覆盖每次订单新增、撤单、修改与成交；
# - 同时提供交易所时间和接收时间，精度为纳秒；
# - 已按标的拆分，无需 ITCH `stock_locate` 映射。
#
# ---

# %% [markdown]
# ## 环境准备

# %%
"""使用 Databento MBO 逐笔数据分析 OFI 信号的预测能力。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from tqdm.auto import tqdm

from data import load_mbo_data
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 表示全部标的。
SEED = 42

# %%
set_global_seeds(SEED)
sns.set_style("whitegrid")

# ML4T Blue Period 配色。
COLORS = {
    "blue": "#1E3A5F",
    "accent": "#4A90A4",
    "warm": "#8B4513",
    "neutral": "#5D5D5D",
}

# %%
OUTPUT_DIR = get_output_dir(3, "databento")

SYMBOL = "NVDA"

# 从规范 loader 获取文件路径
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DIR = data_files[0].parent if data_files else None

# 生产环境使用全部文件；测试环境限制文件数
MAX_FILES = None
MAX_ROWS = None

if SYMBOL_DIR and SYMBOL_DIR.exists():
    data_files = sorted(SYMBOL_DIR.glob("*.parquet"))
    if MAX_FILES:
        data_files = data_files[:MAX_FILES]
    print(f"Symbol: {SYMBOL}")
    print(f"Data files: {len(data_files)} days")
    if data_files:
        dates = [f.stem.split("-")[-1].split(".")[0] for f in data_files]
        print(f"Date range: {dates[0]} to {dates[-1]}")
else:
    print(f"DataBento data not found at {SYMBOL_DIR}")
    data_files = []

# %% [markdown]
# ## 1. 理解 MBO 数据
#
# Market-by-Order 数据记录订单簿的每次变化：
#
# | 动作 | 含义 | 订单流含义 |
# |------|------|------------|
# | **Add（A）** | 提交新限价订单 | 被动流动性供给 |
# | **Cancel（C）** | 撤回订单 | 流动性撤回 |
# | **Fill（F）** | 订单成交 | 主动需求或供给 |
# | **Trade（T）** | 成交报告 | 价格发现 |
#
# **side** 字段表示订单位于买盘还是卖盘。结合 action 与 side 可刻画订单流动态。

# %%
ACTION_MAP = {"A": "Add", "C": "Cancel", "F": "Fill", "M": "Modify", "R": "Clear", "T": "Trade"}
SIDE_MAP = {"A": "Ask", "B": "Bid", "N": "None"}


def load_databento_day(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    """加载单个交易日的 Databento MBO 数据。"""
    df = pl.read_parquet(file_path)
    if max_rows and len(df) > max_rows:
        df = df.head(max_rows)

    # 必要时处理定点价格。
    if "price" in df.columns and df["price"].max() > 1_000_000:
        df = df.with_columns((pl.col("price") / 1e9).alias("price"))

    return df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))


# %%
sample_df = None
multi_day = None

if data_files:
    sample_df = load_databento_day(data_files[0], max_rows=MAX_ROWS)
    date_str = data_files[0].stem.split("-")[-1].split(".")[0]

    print(f"=== {SYMBOL} on {date_str} ===")
    print(f"Total messages: {len(sample_df):,}")

    # 消息构成。
    print("\nMessage composition:")
    action_counts = sample_df.group_by("action").len().sort("len", descending=True)
    total = len(sample_df)
    for row in action_counts.iter_rows():
        pct = 100 * row[1] / total
        print(f"  {ACTION_MAP.get(row[0], row[0]):8s} {row[1]:>12,} ({pct:5.1f}%)")

# %% [markdown]
# **这说明了什么**：Add 与 Cancel 各占约 48%，Trade 只占约 2%。报价变化与成交消息约为
# 40:1，这是高流动性股票的典型特征；订单簿会围绕每笔成交持续重塑。

# %% [markdown]
# ## 2. Book Pressure：衡量订单流方向
#
# 基本假设是：买方相对卖方更主动时，价格更可能上升。下面通过订单净流量构造指标：
#
# **订单簿压力（Book Pressure）** = Σ（方向 × 权重 × 数量 × 衰减）
#
# 其中：
# - **sign**：买盘为 +1，卖盘为 −1；
# - **weight**：Add 为 +1，Cancel 为 −1，Fill 为 +0.5；
# - **decay**：`exp(-λ × distance_from_mid)`，靠近价差的订单权重更高。
#
# 由此得到一个动量指标：正压力表示买入意愿，负压力表示卖出意愿。


# %%
def compute_book_pressure(
    df: pl.DataFrame,
    decay_lambda: float = 0.01,
    ema_halflife: int = 100,
) -> pl.DataFrame:
    """根据 MBO 消息计算 Book Pressure，并使用 EMA 平滑。"""
    book_actions = df.filter(pl.col("action").is_in(["A", "C", "F"]))
    if len(book_actions) == 0:
        return df.with_columns(pl.lit(0.0).alias("book_pressure"))

    # 根据近期成交计算 rolling 参考价格，避免前视。
    trades = df.filter(pl.col("action") == "T").select(["timestamp", "price"])

    if len(trades) > 0:
        rolling_mid = trades.with_columns(
            pl.col("price").rolling_mean(window_size=100, min_periods=1).alias("mid_price")
        ).select(["timestamp", "mid_price"])

        df = df.sort("timestamp").join_asof(
            rolling_mid.sort("timestamp"), on="timestamp", strategy="backward"
        )
        df = df.with_columns(pl.col("mid_price").fill_null(rolling_mid["mid_price"][0]))
    else:
        df = df.with_columns(pl.lit(book_actions["price"].median()).alias("mid_price"))

    # 计算压力指标的各组成部分。
    result = (
        df.with_columns(
            [
                pl.when(pl.col("side") == "B")
                .then(1.0)
                .when(pl.col("side") == "A")
                .then(-1.0)
                .otherwise(0.0)
                .alias("side_sign"),
                pl.when(pl.col("action") == "A")
                .then(1.0)
                .when(pl.col("action") == "C")
                .then(-1.0)
                .when(pl.col("action") == "F")
                .then(0.5)
                .otherwise(0.0)
                .alias("action_weight"),
                (pl.col("price") - pl.col("mid_price")).abs().alias("dist_from_mid"),
            ]
        )
        .with_columns((-decay_lambda * pl.col("dist_from_mid")).exp().alias("decay_weight"))
        .with_columns(
            (
                pl.col("side_sign")
                * pl.col("action_weight")
                * pl.col("size")
                * pl.col("decay_weight")
            ).alias("raw_pressure")
        )
        .with_columns(
            pl.col("raw_pressure").ewm_mean(half_life=ema_halflife).alias("book_pressure")
        )
    )

    return result.select(
        ["timestamp", "action", "side", "price", "size", "order_id", "book_pressure"]
    )


# %%
# 在单个 cell 中完整构建价格与 Book Pressure 两个面板，保证 Papermill 输出均有内容。
# 若拆成不同 cell，渲染后的 `.ipynb` 第二个面板会为空。
pressure_df = None
if sample_df is not None and len(sample_df) > 0:
    # 使用 10:00–11:00 的一小时数据，该时段通常流动性较好。
    sample_hour = sample_df.filter(
        (pl.col("timestamp").dt.hour() >= 10) & (pl.col("timestamp").dt.hour() < 11)
    )

    if len(sample_hour) > 1000:
        pressure_df = compute_book_pressure(sample_hour)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # 上图：成交价。
        trades = pressure_df.filter(pl.col("action") == "T").to_pandas()
        if len(trades) > 0:
            axes[0].plot(
                trades["timestamp"],
                trades["price"],
                ".",
                markersize=1,
                alpha=0.5,
                color=COLORS["blue"],
            )
            axes[0].set_ylabel("Trade Price ($)")
            axes[0].set_title(f"Book Pressure vs Price - {SYMBOL} ({date_str})")

        # 下图：Book Pressure；为便于观察，对极端值进行截尾。
        pressure_pd = pressure_df.to_pandas()
        pressure_clipped = pressure_pd["book_pressure"].clip(
            lower=pressure_pd["book_pressure"].quantile(0.01),
            upper=pressure_pd["book_pressure"].quantile(0.99),
        )
        axes[1].plot(
            pressure_pd["timestamp"], pressure_clipped, linewidth=0.5, color=COLORS["accent"]
        )
        axes[1].axhline(0, color="black", linestyle="--", linewidth=0.5)
        axes[1].set_ylabel("Book Pressure (clipped at 1%/99%)")
        axes[1].set_xlabel("Time (ET)")
        axes[1].fill_between(
            pressure_pd["timestamp"],
            pressure_clipped,
            0,
            where=pressure_clipped > 0,
            alpha=0.3,
            color="green",
            label="Buy pressure",
        )
        axes[1].fill_between(
            pressure_pd["timestamp"],
            pressure_clipped,
            0,
            where=pressure_clipped < 0,
            alpha=0.3,
            color="red",
            label="Sell pressure",
        )
        axes[1].legend(loc="upper right")

        plt.tight_layout()
        plt.show()

        # 汇总统计。
        print("=== Book Pressure Statistics ===")
        print(f"Mean:     {pressure_pd['book_pressure'].mean():>10.2f}")
        print(f"Std:      {pressure_pd['book_pressure'].std():>10.2f}")
        print(f"Skewness: {pressure_pd['book_pressure'].skew():>10.2f}")

# %% [markdown]
# **图表揭示的现象**：
#
# Book Pressure 围绕零值波动，偶尔出现通常先于价格变化的持续走势。可以看到：
#
# - **绿色区间**（正压力）通常出现在价格上行之前
# - **红色区间**（负压力）通常出现在价格下跌之前
# - 信号噪声很大，单个尖峰不可靠，但趋势具有信息
#
# 这是基本结论：订单流包含短期价格方向信息，但信噪比较低。

# %% [markdown]
# ## 3. 构建含微观结构特征的分钟 Bar
#
# 逐笔数据噪声较高。本节聚合为分钟 bar，同时保留与预测问题相关的微观结构信息。


# %%
def reconstruct_bbo_bars(df: pl.DataFrame, bar_freq: str = "1m") -> pl.DataFrame:
    """根据 MBO 消息流重建最优买卖报价，并按 bar 生成快照。

    反映*可交易* P&L 的 markout 必须使用市价化订单实际会成交的报价，即决策时的最优
    买卖价，而不是成交价 proxy。这里回放订单流，按买卖两侧和价位维护 top-of-book，
    再取得每个 bar 内最后一组报价。

    Add（A）加入挂单量，Cancel（C）移除挂单，Fill（F）减少数量，Modify（M）修改
    订单价格，Clear（R）清空订单簿。以 `order_id` 为 key，确保 Cancel、Fill 与
    Modify 更新订单实际所在的价位。
    """
    orders: dict[int, tuple[str, float, int]] = {}  # order_id →（方向、价格、数量）
    bids: dict[float, int] = {}  # 价格 → 买盘挂单量
    asks: dict[float, int] = {}  # 价格 → 卖盘挂单量
    # 增量维护 inside quote，避免每条消息都扫描完整订单簿。对数千万条 MBO 消息逐条
    # 重算 `max(bids)`/`min(asks)` 是多日处理的瓶颈；这里只在当前最优价位清空时执行
    # O(levels) 扫描。
    best_bid: float | None = None
    best_ask: float | None = None

    def _book(side: str) -> dict[float, int]:
        return bids if side == "B" else asks

    def _add(side: str, price: float, size: int) -> None:
        nonlocal best_bid, best_ask
        book = _book(side)
        book[price] = book.get(price, 0) + size
        if side == "B":
            if best_bid is None or price > best_bid:
                best_bid = price
        elif best_ask is None or price < best_ask:
            best_ask = price

    def _reduce(side: str, price: float, size: int) -> None:
        nonlocal best_bid, best_ask
        book = _book(side)
        if price in book:
            book[price] -= size
            if book[price] <= 0:
                del book[price]
                # 仅当 inside level 清空时，重新扫描对应一侧。
                if side == "B" and price == best_bid:
                    best_bid = max(bids) if bids else None
                elif side == "A" and price == best_ask:
                    best_ask = min(asks) if asks else None

    ts_out: list = []
    bid_out: list[float | None] = []
    ask_out: list[float | None] = []

    for ts, action, side, price, size, oid in (
        df.sort("timestamp")
        .select(["timestamp", "action", "side", "price", "size", "order_id"])
        .iter_rows()
    ):
        if action == "A" and side in ("B", "A"):
            orders[oid] = (side, price, size)
            _add(side, price, size)
        elif action == "C":
            if oid in orders:
                s, p, sz = orders.pop(oid)
                _reduce(s, p, sz)
            elif side in ("B", "A"):
                _reduce(side, price, size)
        elif action == "F":
            if oid in orders:
                s, p, sz = orders[oid]
                _reduce(s, p, size)
                if sz - size > 0:
                    orders[oid] = (s, p, sz - size)
                else:
                    orders.pop(oid, None)
            elif side in ("B", "A"):
                _reduce(side, price, size)
        elif action == "M":
            if oid in orders:
                s, p, sz = orders.pop(oid)
                _reduce(s, p, sz)
            if side in ("B", "A"):
                orders[oid] = (side, price, size)
                _add(side, price, size)
        elif action == "R":
            orders.clear()
            bids.clear()
            asks.clear()
            best_bid = best_ask = None
        # Trade（T）不改变订单簿，配对的 Fill（F）负责更新状态。

        ts_out.append(ts)
        bid_out.append(best_bid)
        ask_out.append(best_ask)

    bbo = pl.DataFrame(
        {"timestamp": ts_out, "best_bid": bid_out, "best_ask": ask_out},
        schema={"timestamp": pl.Datetime("ns"), "best_bid": pl.Float64, "best_ask": pl.Float64},
    )
    # 取得每个 bar 收盘时有效的报价，即 bar 内最后一次更新。
    return bbo.group_by_dynamic("timestamp", every=bar_freq, period=bar_freq).agg(
        pl.col("best_bid").last(), pl.col("best_ask").last()
    )


# %%
def process_day_to_bars(
    file_path: Path, bar_freq: str = "1m", max_rows: int | None = None
) -> pl.DataFrame:
    """将单日数据处理为含 OHLCV 与订单流指标的分钟 bar。"""
    df = load_databento_day(file_path, max_rows=max_rows)

    # 根据完整消息流重建 top-of-book，使开盘前挂单能够延续到交易时段；随后将 bar
    # 限定在常规交易时段。
    bbo_bars = reconstruct_bbo_bars(df, bar_freq=bar_freq)

    # 常规交易时段；UTC 13:30–21:00 作为覆盖 EST/EDT 的近似区间。
    df = df.filter(
        (
            (pl.col("timestamp").dt.hour() > 13)
            | ((pl.col("timestamp").dt.hour() == 13) & (pl.col("timestamp").dt.minute() >= 30))
        )
        & (pl.col("timestamp").dt.hour() < 21)
    )

    if len(df) == 0:
        return pl.DataFrame()

    trades = df.filter(pl.col("action") == "T")
    if len(trades) == 0:
        return pl.DataFrame()

    # 聚合为 bar。
    bars = trades.group_by_dynamic("timestamp", every=bar_freq, period=bar_freq).agg(
        [
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("size").sum().alias("volume"),
            pl.len().alias("trade_count"),
            (pl.when(pl.col("side") == "B").then(pl.col("size")).otherwise(0))
            .sum()
            .alias("buy_volume"),
            (pl.when(pl.col("side") == "A").then(pl.col("size")).otherwise(0))
            .sum()
            .alias("sell_volume"),
            (pl.col("price") * pl.col("size")).sum().alias("notional"),
        ]
    )

    # 派生特征。
    bars = bars.with_columns(
        [
            ((pl.col("high") + pl.col("low")) / 2).alias("mid_price"),
            (pl.col("close") / pl.col("open") - 1).alias("return"),
            pl.when(pl.col("buy_volume") + pl.col("sell_volume") > 0)
            .then(
                (pl.col("buy_volume") - pl.col("sell_volume"))
                / (pl.col("buy_volume") + pl.col("sell_volume"))
            )
            .otherwise(0.0)
            .alias("ofi"),
            (pl.col("notional") / pl.col("volume")).alias("vwap"),
        ]
    )

    # 加入每个 bar 收盘时有效的重建报价。`mid_quote` 是真实的 `(bid + ask) / 2`；上方
    # 根据成交 bar 高低价计算的 `mid_price` 只是 proxy。保留两者，可区分参考价格响应
    # 与真实订单承担价差后的可执行 markout。
    bars = bars.join(bbo_bars, on="timestamp", how="left")
    bars = bars.with_columns(((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid_quote"))

    return bars


# %%
if data_files:
    all_bars = []
    n_days = MAX_FILES or len(data_files)
    for file in tqdm(data_files[:n_days], desc="Processing days"):
        bars = process_day_to_bars(file, max_rows=MAX_ROWS)
        if len(bars) > 0:
            all_bars.append(bars)

    if all_bars:
        multi_day = pl.concat(all_bars).sort("timestamp")
        print("\n=== Multi-Day Dataset ===")
        print(f"Minute bars: {len(multi_day):,}")
        print(f"Trading days: {multi_day['timestamp'].dt.date().n_unique()}")
        print(
            f"Date range: {multi_day['timestamp'].min().date()} to {multi_day['timestamp'].max().date()}"
        )

# %% [markdown]
# ## 4. 核心问题：OFI 能否预测收益率
#
# 订单流不平衡（OFI）衡量每分钟买卖主动成交量的相对强弱：
#
# **OFI =（主动买入量 − 主动卖出量）/ 总成交量**
#
# 指标范围为 −1（全部主动卖出）至 +1（全部主动买入）。如果市场有效，OFI 应当能够预测
# 短期收益率：主动买方推动价格上涨，主动卖方推动价格下跌。
#
# 但这种关系有多强，又能持续多久？


# %%
# 从信号时点到最早可成交时点的 bar 数。只在一处定义，避免 markout 调用与下游绘图
# cell 中的 `h == LATENCY_BARS` 判断发生偏差。
LATENCY_BARS = 1


def compute_markouts(
    bars: pl.DataFrame, horizons: list | None = None, latency_bars: int = LATENCY_BARS
) -> pl.DataFrame:
    """在每个交易时段内计算多个预测周期的前向收益率。"""
    if horizons is None:
        horizons = [1, 5, 10, 30]

    result = bars.clone().with_columns(pl.col("timestamp").dt.date().alias("session_date"))

    for h in horizons:
        # 标准 markout：从当前时点到未来 h 分钟的价格变化。
        result = result.with_columns(
            (pl.col("mid_price").shift(-h).over("session_date") / pl.col("mid_price") - 1).alias(
                f"markout_{h}"
            )
        )

        # 时延调整：假设延迟 1 个 bar 执行。
        p1 = pl.col("mid_price").shift(-latency_bars).over("session_date")
        p2 = pl.col("mid_price").shift(-h).over("session_date")
        result = result.with_columns((p2 / p1 - 1).alias(f"markout_{h}_adj"))

        # 可执行 markout：做多在决策时按卖价成交，并在 h 个 bar 后按买价退出，这是
        # 市价化订单实现的往返收益。它与 midpoint markout 的差异正是订单簿收取的价差。
        ask_now = pl.col("best_ask")
        bid_future = pl.col("best_bid").shift(-h).over("session_date")
        result = result.with_columns((bid_future / ask_now - 1).alias(f"markout_{h}_exec"))

    return result


# %%
if multi_day is not None and len(multi_day) > 0:
    multi_day = compute_markouts(multi_day, horizons=[1, 5, 10, 30], latency_bars=LATENCY_BARS)

    # 在交易时段内构造滞后 OFI。
    multi_day = multi_day.with_columns(
        [
            pl.col("ofi").shift(1).over("session_date").alias("ofi_lag1"),
            pl.col("ofi")
            .rolling_mean(window_size=5)
            .shift(1)
            .over("session_date")
            .alias("ofi_ma5"),
        ]
    )

    # 相关性分析。
    pdf = multi_day.drop_nulls(
        ["ofi", "ofi_lag1", "markout_1", "markout_5", "markout_10"]
    ).to_pandas()

    print("=== OFI Predictive Power ===")
    print("Correlation of OFI(t-1) with future returns:\n")
    print(f"{'Horizon':<12} {'Correlation':>12} {'Interpretation':<30}")
    print("-" * 55)

    interpretations = {
        1: "Very short-term momentum",
        5: "Short-term persistence",
        10: "Medium-term (weak)",
        30: "Longer-term (negligible)",
    }

    for h in [1, 5, 10, 30]:
        if f"markout_{h}" in pdf.columns:
            corr = pdf["ofi_lag1"].corr(pdf[f"markout_{h}"])
            interp = interpretations.get(h, "")
            print(f"{h:>3} min      {corr:>12.4f}   {interp}")

# %% [markdown]
# OFI(t−1) 与前向 markout 的 Pearson 相关系数在 1–5 分钟周期约为 0.002–0.004，
# 30 分钟周期约为 0.02。这些相关性基于上方输出的**分钟 bar** 面板，样本只有数千行，
# 并非底层逐笔消息。在该样本量下，$1/\sqrt{n}$ 的量级约为 $10^{-2}$：1–5 分钟
# 估计落在零值一个标准误以内，属于抽样噪声；30 分钟点估计约高于零值 1–2 个标准误，
# 证据仍然有限。除统计可检出性外，更严格的问题是信号幅度能否覆盖交易成本，下一组
# 图直接检验这一点。

# %%
# 原始散点图与分位数组柱状图放在同一个 cell，确保两面板写入同一 `.ipynb` 输出。
# 拆分 cell 时，Papermill 自动显示会使右侧面板为空。
if multi_day is not None and len(multi_day) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 对散点图抽样，避免点数过多。
    sample = pdf.sample(min(10000, len(pdf)), random_state=42)

    # 左图：OFI 与 5 分钟收益率散点及趋势线。
    axes[0].scatter(
        sample["ofi_lag1"],
        sample["markout_5"] * 10000,
        alpha=0.1,
        s=2,
        color=COLORS["blue"],
    )
    axes[0].set_xlabel("OFI (t-1)")
    axes[0].set_ylabel("5-Minute Return (bps)")
    axes[0].set_title("OFI vs 5-Minute Forward Returns")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.5)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=0.5)

    z = np.polyfit(sample["ofi_lag1"].dropna(), sample["markout_5"].dropna() * 10000, 1)
    p = np.poly1d(z)
    x_line = np.linspace(-1, 1, 100)
    axes[0].plot(
        x_line, p(x_line), color=COLORS["warm"], linewidth=2, label=f"Trend (slope={z[0]:.2f})"
    )
    axes[0].legend()

    # 右图：按 OFI 十分位分组分析。
    pdf["ofi_bin"] = pd.qcut(pdf["ofi_lag1"], q=10, labels=False, duplicates="drop")
    binned = pdf.groupby("ofi_bin")["markout_5"].mean() * 10000

    colors = [COLORS["warm"] if v < 0 else COLORS["accent"] for v in binned.values]
    axes[1].bar(range(len(binned)), binned.values, color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("OFI Decile (1=Most Selling, 10=Most Buying)")
    axes[1].set_ylabel("Mean 5-Min Return (bps)")
    axes[1].set_title("Mean 5-Min Return by OFI Decile (Within Noise)")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.5)

    spread = binned.iloc[-1] - binned.iloc[0]
    axes[1].annotate(
        f"Spread: {spread:.1f} bps",
        xy=(8.5, binned.iloc[-1]),
        fontsize=10,
        ha="center",
    )

    plt.suptitle(f"OFI Predictive Power - {SYMBOL} ({len(pdf):,} observations)", fontsize=12)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **分组结果没有显示可用的方向性结构**：
#
# - 各十分位均值正负交替，绝对值最大的组位于中间而不是两端，不存在单调关系或清晰的
#   尾部信号；
# - 最低组（卖出最强）均值为正，最高组（买入最强）均值为负，与动量解释相反；
# - 最高组减最低组约为 −0.7 bp，略为负值；与上方接近零的相关系数一样，仍处于零值
#   附近的抽样噪声范围。
#
# 当前样本中的十分位差既处于噪声范围，也与高流动性美国股票常见的往返执行成本处于
# 相近量级。成本前没有稳定优势，成本后更无法据此建立结论。下一组图显式加入执行摩擦，
# 说明轻微正相关为何不必然转化为可交易 P&L。

# %% [markdown]
# ## 5. 从价格响应到可交易 P&L：三类 Markout
#
# 上述相关性是按 midpoint 衡量的*价格响应*信号。交易台实际保留的收益更小，因为从信号
# 到成交之间存在两类摩擦。每个预测周期分别计算三种 markout：
#
# - **Midpoint（p₂ − p₀）**：从信号时点到未来 *h* 根 bar 的报价中点原始价格响应。这是
#   OFI 相关性所基于的数值，也是对 edge 最宽松的解读；
# - **时延调整（p₂ − p₁）**：延迟一根 bar 执行后的同类 midpoint 收益。它与 midpoint
#   markout 的差异，就是订单传输期间衰减的 alpha；
# - **可执行（bid/ask）**：做多在决策时支付**卖价**，并在未来 *h* 个 bar 后按**买价**
#   退出。它与 midpoint markout 的差异就是订单簿收取的价差；§3.3 指出，这项摩擦会在
#   亚分钟周期把统计信号变成负交易 P&L。
#
# 同时观察三者可以看出 edge 的去向：时延会削弱 edge，价差则可能将其完全抹去。

# %%
# 比较不同周期的参考价格与可执行 markout 分布，并汇总参考价格、时延调整和可执行
# 三类结果。
if multi_day is not None and len(multi_day) > 0:
    summary_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for i, h in enumerate([1, 5, 10, 30]):
        ax = axes[i // 2, i % 2]
        mid_col, adj_col, exec_col = f"markout_{h}", f"markout_{h}_adj", f"markout_{h}_exec"
        pdf_clean = multi_day.drop_nulls([mid_col, exec_col]).to_pandas()

        def _clip_bps(series):
            return series.clip(lower=series.quantile(0.01), upper=series.quantile(0.99)) * 10000

        ax.hist(
            _clip_bps(pdf_clean[mid_col]),
            bins=50,
            alpha=0.5,
            label="Midpoint (p₂-p₀)",
            color=COLORS["blue"],
            density=True,
        )
        ax.hist(
            _clip_bps(pdf_clean[exec_col]),
            bins=50,
            alpha=0.5,
            label="Executable (bid/ask)",
            color=COLORS["warm"],
            density=True,
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=0.5)
        ax.set_xlabel("Markout (bps)")
        ax.set_ylabel("Density")
        ax.set_title(f"{h}-Minute Horizon")
        ax.legend()

        mid_mean = pdf_clean[mid_col].mean() * 10000
        exec_mean = pdf_clean[exec_col].mean() * 10000
        ax.annotate(
            f"mean: {mid_mean:+.1f} vs {exec_mean:+.1f} bps\nspread cost: {mid_mean - exec_mean:.1f} bps",
            xy=(0.95, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=9,
        )

        # 当 `h == LATENCY_BARS` 时，根据定义 p₂ = p₁，时延调整 markout 恒为零；
        # 因此只在更长周期报告其均值。
        adj_mean = (
            multi_day.drop_nulls([adj_col])[adj_col].mean() * 10000 if h > LATENCY_BARS else None
        )
        summary_rows.append((h, mid_mean, adj_mean, exec_mean))

    plt.suptitle(f"Midpoint vs Executable Markouts by Horizon - {SYMBOL}", fontsize=12)
    plt.tight_layout()
    plt.show()

    print("=== Mean markout by type (bps) ===")
    print(f"{'Horizon':<10}{'Midpoint':>12}{'Latency-adj':>14}{'Executable':>14}")
    print("-" * 50)
    for h, mid_mean, adj_mean, exec_mean in summary_rows:
        adj_str = f"{adj_mean:>14.1f}" if adj_mean is not None else f"{'≡ 0':>14}"
        print(f"{h:>3} min   {mid_mean:>12.1f}{adj_str}{exec_mean:>14.1f}")

# %% [markdown]
# **Markout 分析要点**：
#
# 1. **Midpoint markout 是较宽松口径**：它把完整价格响应计入信号，不考虑执行延迟和
#    价差。
#
# 2. **时延会削弱信号**：一个 bar 的延迟（p₂ − p₁）会移除第一分钟已发生的价格变化；
#    短周期影响最大，至 30 分钟时相对总价格变化通常减弱。
#
# 3. **价差可能覆盖信号**：按卖价买入、按买价退出，会使可执行 markout 相对 midpoint
#    markout 左移约一个价差。在亚分钟周期，该差异通常超过信号本身；因此 midpoint
#    相关性为正，是产生可交易 P&L 的必要条件，但不是充分条件。

# %% [markdown]
# ## 6. 保存结果
#
# 导出处理后的分钟 bar，供下游分析使用。

# %%
if multi_day is not None and len(multi_day) > 0:
    output_file = OUTPUT_DIR / f"{SYMBOL}_minute_bars.parquet"
    multi_day.write_parquet(output_file)
    print(f"Saved: {output_file}")
    print(f"Shape: {multi_day.shape}")

# %% [markdown]
# ## 要点
#
# ### 1. OFI 与前向收益率相关性
#
# OFI 与前向收益率的相关系数从 1 分钟周期约 0.002 上升到 30 分钟周期约 0.02。
# 符号与主动买入后收益偏正的假设一致，但相对于同期收益率离散程度，单个观测的信号
# 幅度很小。
#
# ### 2. 周期依赖
#
# 1–5 分钟相关系数约为 0.002–0.004，30 分钟约为 0.02。本 Notebook 只报告各周期
# 的无条件相关性，不把周期差异分解为永久与暂时成分。
#
# ### 3. 时延影响
#
# 标准 markout 与时延调整 markout 的差异表明，执行速度是关键。无法在 1 分钟内采取
# 行动的交易者，会损失相当一部分可用 alpha。
#
# ### 4. 实际 Alpha 证据有限
#
# 当前样本中，OFI 最高 decile 减最低 decile 的差值约为 −0.7 bps，处于噪声范围，
# 也与往返交易成本处于同一量级。各 decile 均值正负交替，尾部没有稳定结构，与接近零的
# 相关系数一致。这里没有独立 edge：OFI 更适合用作**过滤条件**，避免逆强订单流交易，
# 而不是主要 alpha 来源；任何方向性用途都需要比本 horizon 更强、计入成本的证据。
#
# ### DataBento 与 ITCH：适用场景
#
# | 维度 | ITCH（免费） | DataBento（约 $10/symbol/月） |
# |------|----------------|----------------------|
# | 格式 | 二进制，覆盖全部 NASDAQ 股票 | Parquet，按标的提供 |
# | 预处理工作量 | 较大 | 较小 |
# | 多交易所覆盖 | 否 | 是 |
# | 更适合 | 学习、回测 | 生产、研究 |
#
# ---
#
# **下一步**：第 8 章基于这些微观结构结果，为机器学习模型构造特征与 alpha 因子。
