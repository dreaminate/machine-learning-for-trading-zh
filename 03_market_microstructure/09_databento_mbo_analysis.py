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
# <a id="databento-mbo-order-flow-predictability"></a>
#
# # Databento MBO：订单流预测能力
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 检验 NVDA 的 1 分钟订单流不平衡是否包含下一分钟收益率信息，并比较基于 bar 参考价格
# 的 markout 与基于决策时买卖报价的可执行 markout，观察 §3.3 所强调的统计信号与实际
# 交易 P&L 之间的差距。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 使用 `08_databento_lob_reconstruction` 写出的 LOB 重建 Parquet 构建分钟级 OFI；
# - 衡量 1、5、10、30 分钟多个周期的预测能力，识别短样本中微小且噪声较大的相关性；
# - 区分参考价格 markout 与可执行 markout，并解释价差和排队动态为何会主导短周期 P&L。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中“LOB 典型事实：预测模式”部分对可交易性的说明。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 以下目录中存在 Databento XNAS-ITCH MBO Parquet：
#   `data/equities/market/microstructure/market_by_order/NVDA/`，样本为 2024 年
#   11 月的 10 个交易日。
#
# <a id="data-source"></a>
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
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""使用 Databento MBO 逐笔数据分析 OFI 信号的预测能力。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from tqdm.auto import tqdm

from data import load_mbo_data
from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42

# %%
set_global_seeds(SEED)

# 在仓库调色板基础上增加两种颜色：浅蓝用于同一坐标轴上的第二条序列，棕色则确保灰度显示时也能与两种蓝色区分。
COLORS = {**COLORS, "accent": "#4A90A4", "warm": "#8B4513"}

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
    print(f"DataBento data not found at {display_path(SYMBOL_DIR)}")
    data_files = []

# %% [markdown]
# <a id="1-understanding-mbo-data"></a>
#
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
# **side** 字段表示订单位于买盘还是卖盘。结合动作类型和 side 可刻画订单流动态。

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
# 新增和撤单消息占据了表中绝大多数记录，成交消息只占很小一部分。关键就在于二者的比例：在连续成交之间，流动性较好
# 的股票订单簿会多次重新报价，因此 MBO feed 中的大部分内容是订单簿自身的调整，而非资产易手。这既使 MBO 数据量很大，
# 也使其富有信息——仅含成交的 feed 看不到这些调整。

# %% [markdown]
# <a id="2-book-pressure-measuring-order-flow-momentum"></a>
#
# ## 2. 盘口压力：衡量订单流方向
#
# 盘口压力会将一个时间窗口内的每条消息汇总为一个带符号的数值，并按消息应有的权重计入：
#
# $$P = \sum_i s_i \, w_i \, q_i \, e^{-\lambda d_i}$$
#
# 其中 $q_i$ 表示该消息变动的数量：
#
# - $s_i$ 表示买卖方向：买盘为正，卖盘为负；
# - $w_i$ 表示动作类型。新增订单会增加簿上数量，因此记为正；撤单会移除数量，因此记为负；成交按一半权重计入，因为
#   它既移除了簿上数量，也表明有人希望成交，这两种影响方向相反；
# - $d_i$ 表示消息价格与中间价的距离，$\lambda$ 控制距离影响衰减的速度。距离最优报价 5 美分的订单可以在无人注意
#   时被撤销；最优档订单则可能被下一笔成交击中。
#
# 正值表示买盘相对于卖盘有所扩大，并且更重视距离近、影响较大的订单。该指标能否预示下一次价格变动，是本 Notebook
# 接下来要用数据检验的问题，而不是预设结论。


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
            pl.col("price").rolling_mean(window_size=100, min_samples=1).alias("mid_price")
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
pressure_df = None
if sample_df is not None and len(sample_df) > 0:
    # 取上午中段一个流动性较好的小时（America/New_York 时间 10:00-11:00）。存储的时间戳为无时区的 UTC，因此筛选前
    # 必须转换；若直接筛选 UTC 时间 10:00-11:00，实际对应 ET 时间 05:00-06:00，即流动性稀疏的盘前时段。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    sample_hour = sample_df.filter((_et.dt.hour() >= 10) & (_et.dt.hour() < 11))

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
        axes[1].set_xlabel("Time (UTC)")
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

        show_with_alt(
            fig,
            "Two stacked panels sharing a time axis over one hour of trading. The upper plots individual trade prices as small points. The lower plots book pressure as a line about a zero line, with the area above it shaded for buy pressure and the area below shaded in red for sell pressure.",
        )

        # 汇总统计。
        print("=== Book Pressure Statistics ===")
        print(f"Mean:     {pressure_pd['book_pressure'].mean():>10.2f}")
        print(f"Std:      {pressure_pd['book_pressure'].std():>10.2f}")
        print(f"Skewness: {pressure_pd['book_pressure'].skew():>10.2f}")

# %% [markdown]
# **图表揭示的现象**：
#
# 按消息粒度绘制后，压力信号密集地围绕零上下波动：绿色（净买入）和红色（净卖出）几乎连续交替，只偶尔持续偏向一侧。
# 直觉上，正压力可能先于价格上涨，负压力可能先于价格下跌；但图中的信噪比显然较低，原始序列没有呈现稳定的“买入区/
# 卖出区”结构。
#
# 因此，Notebook 后续不再凭视觉判断逐笔压力，而是将数据聚合为分钟 bar，并直接计算订单流不平衡与未来收益率的关系。
# 这些表面上可见的信息是否真实存在，应由下方的相关性和 markout 分析检验，而不能仅凭图表判断。

# %% [markdown]
# <a id="3-building-minute-bars-with-microstructure-features"></a>
#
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
    orders: dict[int, tuple[str, float, int]] = {}  # order_id -> (side, price, size)
    bids: dict[float, int] = {}  # price -> resting size
    asks: dict[float, int] = {}  # price -> resting size
    # 最优报价增量更新；只有当前最优价位被清空时，才会执行全量扫描。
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

    # 常规交易时段按交易所本地时钟定义，因此筛选前要先转换时区；固定的 UTC 时间窗口在一年中的一半时间会偏差一小时。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    df = df.filter(
        ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
        & (_et.dt.hour() < 16)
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
    # 转换为有符号 dtype：``size`` 是无符号数，如果保持无符号，下面计算 OFI 的 buy_volume - sell_volume 在净卖出的
#     bar 上会下溢为很大的正数。Polars 会静默地按无符号类型回绕。
            (pl.when(pl.col("side") == "B").then(pl.col("size")).otherwise(0))
            .sum()
            .cast(pl.Int64)
            .alias("buy_volume"),
            (pl.when(pl.col("side") == "A").then(pl.col("size")).otherwise(0))
            .sum()
            .cast(pl.Int64)
            .alias("sell_volume"),
            (pl.col("price") * pl.col("size")).sum().alias("notional"),
        ]
    )

    # 派生特征。
    bars = bars.with_columns(
        [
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
# <a id="4-the-key-question-does-ofi-predict-returns"></a>
#
# ## 4. 核心问题：OFI 能否预测收益率
#
# 订单流不平衡（OFI）衡量每分钟买卖主动成交量的相对强弱：
#
# **OFI = (Buy Volume - Sell Volume) / Total Volume**
#
# 指标范围为 −1（全部主动卖出）至 +1（全部主动买入）。如果市场有效，OFI 应当能够预测
# 短期收益率：主动买方推动价格上涨，主动卖方推动价格下跌。
#
# 但这种关系有多强，又能持续多久？


# %% [markdown]
# 在 bar 收盘时计算出的信号，无法在该 bar 内执行。`LATENCY_BARS` 表示信号产生到执行之间间隔的 bar 数；这里统一定义，
# 供 markout 计算和下方绘图单元共同使用，避免同一假设出现两份并最终不一致。

# %%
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
            (pl.col("mid_quote").shift(-h).over("session_date") / pl.col("mid_quote") - 1).alias(
                f"markout_{h}"
            )
        )

    # 按延迟调整：假设执行延迟 1 个 bar。
        p1 = pl.col("mid_quote").shift(-latency_bars).over("session_date")
        p2 = pl.col("mid_quote").shift(-h).over("session_date")
        result = result.with_columns((p2 / p1 - 1).alias(f"markout_{h}_adj"))

    # 可执行 markout：做多者在决策时按卖价买入，并在 h 个 bar 后按买价退出，即可成交订单实际完成的往返交易。它与
#     中间价 markout 的差值等于入场支付的半个价差加上退出支付的半个价差。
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

    # 此处只选择预测变量：若在此删除 markout 缺失值，每个预测周期都会被截断到最长周期的样本范围，导致下方按周期执行
#     的 dropna() 无数据可选。
    pdf = multi_day.drop_nulls(["ofi", "ofi_lag1"]).to_pandas()

    print("Correlation of OFI(t-1) with the return over the following window\n")
    print(
        "The standard error is roughly 1/sqrt(n) for independent draws and larger here, "
        "because the forward windows overlap. Each horizon has its own n: a longer "
        "window loses more bars at the end of each session.\n"
    )
    print(f"{'Horizon':<10}{'Bars':>10}{'Correlation':>14}{'In naive SEs':>15}")
    print("-" * 49)

    for h in [1, 5, 10, 30]:
        col = f"markout_{h}"
        if col not in pdf.columns:
            continue
        pair = pdf[["ofi_lag1", col]].dropna()
        if len(pair) < 2:
            continue
        corr = pair["ofi_lag1"].corr(pair[col])
        naive_se = 1 / np.sqrt(len(pair))
        print(f"{h:>3} min   {len(pair):>10,}{corr:>14.4f}{corr / naive_se:>15.1f}")

# %% [markdown]
# 解读该表时，应关注最后一列，而不是中间的相关系数。无论数据如何，Pearson 相关系数总会给出一个数值；关键问题是，
# 在当前观测数量下，它是否显著不同于噪声所能产生的结果。
#
# 有三点会使合理的标准误大于上方打印的朴素标准误。相关性基于分钟 bar 面板计算，而非逐笔流，因此样本量是数千个
# bar，而不是数百万条消息。未来收益窗口彼此重叠：未来 10 分钟收益与下一分钟起算的 10 分钟收益共享 9 分钟，所以
# 相邻行包含大量相同信息。此外，同一交易时段内的收益率存在序列相关。这些因素都会使有效独立观测数低于 bar 数量。
#
# 因此，相关系数在不同预测周期之间变号，并不能证明效应随周期变化。相关系数落在零的一个标准误范围内，也不能说明
# 完全没有效应：对于当前规模的样本，一个真实但较小的效应同样可能表现为不精确估计。这只能说明该样本无法测量出线性
# 关系；这种关系是否存在、方向如何，仍未确定。
#
# 因此，评估微观结构信号时，值得追问的是经济意义而非单纯的统计显著性：条件收益值多少个基点，往返交易成本又是多少。
# 两者并不一一对应：在此样本中与零无法区分的相关性，仍可能对应足以覆盖成本的条件收益；而精确测得的相关性也可能只
# 值零点几个基点。下方图表以基点表示未来收益，便于将其与交易成本比较。

# %%
if multi_day is not None and len(multi_day) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 两个面板测量相同对象，因此使用同一组行：存在 5 分钟 markout 的 bar。pdf 保留每个预测周期各自的样本，因此必须
#     在此显式配对，不能假定样本相同。
    paired = pdf[["ofi_lag1", "markout_5"]].dropna()

# 为散点图抽样（否则点数过多）。
    sample = paired.sample(min(10000, len(paired)), random_state=42)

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

    z = np.polyfit(sample["ofi_lag1"], sample["markout_5"] * 10000, 1)
    p = np.poly1d(z)
    x_line = np.linspace(-1, 1, 100)
    axes[0].plot(
        x_line, p(x_line), color=COLORS["warm"], linewidth=2, label=f"Trend (slope={z[0]:.2f})"
    )
    axes[0].legend()

# 右面板：分箱十分位分析。
    paired = paired.assign(
        ofi_bin=pd.qcut(paired["ofi_lag1"], q=10, labels=False, duplicates="drop")
    )
    binned = paired.groupby("ofi_bin")["markout_5"].mean() * 10000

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

    fig.suptitle(f"{SYMBOL}: order-flow imbalance against the following return", fontsize=12)
    show_with_alt(
        fig,
        f"Two panels for {SYMBOL}. The left scatters each bar's order-flow imbalance against the return over the following window, one point per bar. The right sorts the bars into ten equal groups by imbalance and draws the mean return of each group as a bar, with an annotation giving the difference between the top and bottom groups in basis points.",
    )

# %% [markdown]
# 观察十分位均值时，可按以下顺序判断证据强弱：
#
# - **单调斜坡。** 若订单流具有方向性，均值应从卖出最强的十分位到买入最强的十分位单调上升。中间分组正负交替，
#   则是噪声被分成十组后的表现。
# - **两端高于中间。** 若信号只存在于极端订单流中，两端分组应明显偏离其余分组。若中间分组与极端分组同样大，说明
#   排序没有发现信号。
# - **最高与最低分组之差大于捕获信号的成本。** 美国高流动性股票的往返交易成本约为 1 至 2 个基点，因此若组间差距
#   只有这个量级，无论正负都不构成优势，只是交易费用。
#
# 第三点才是决定性因素。因此下方会明确列出成本摩擦，并展示为什么即使相关系数略高于零，也未必能转化为可交易的 P&L。

# %% [markdown]
# <a id="5-from-price-response-to-tradable-pl-three-markout-types"></a>
#
# ## 5. 从价格响应到可交易盈亏：三种 Markout 类型
#
# 上方相关性衡量的是基于中间价的*价格响应*信号。交易台实际能保留的收益更少，因为信号和成交之间还隔着两类摩擦。
# 我们在每个预测周期分别计算三种 markout，将这两类摩擦拆开：
#
# - **中间价（p₂ − p₀）**：原始价格响应，即从信号时点到 *h* 个 bar 后的报价中间价收益率。这是计算 OFI 相关性
#   使用的数值，也是对信号优势最宽松的估计。
# - **按延迟调整（p₂ − p₁）**：执行延迟一个 bar 后的相同中间价收益。与中间价 markout 的差值，就是订单等待执行期间
#   衰减的 alpha。
# - **可执行价格（买卖报价）**：做多者在决策时按**卖价**买入，并在 *h* 个 bar 后按**买价**退出。与中间价 markout
#   的差值包含入场支付的半个价差和退出支付的半个价差；§3.3 指出的这种摩擦，会使亚分钟周期的统计信号转为负交易 P&L。
#
# 同时观察这三项，可以看到优势如何消失：时延会侵蚀优势，价差则可能将其完全抵消。

# %% [markdown]
# 三种 markout 只在扣除的成本不同。中间价 markout 表示报价中间价的变化，是完全未计摩擦的信号。按延迟调整的 markout
# 晚一个 bar 开始，这是在 bar 收盘时计算的信号最早可能执行的时点。可执行 markout 还扣除了实际跨越价差交易所支付的成本。
# 比较三种分布可以定位收益损失发生在哪里，而不是预先断言损失存在。

# %%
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

        # 当 h == LATENCY_BARS 时，按延迟调整的 markout 是用价格与其自身比较，因此按定义为零，而非实际测量结果；只在
#         h 大于该值时报告。
        adj_mean = (
            multi_day.drop_nulls([adj_col])[adj_col].mean() * 10000 if h > LATENCY_BARS else None
        )
        summary_rows.append((h, mid_mean, adj_mean, exec_mean))

    fig.suptitle(f"{SYMBOL}: midpoint and executable markouts at four horizons", fontsize=12)
    show_with_alt(
        fig,
        f"Four panels in a two-by-two grid, one per forward horizon, for {SYMBOL}. Each overlays two distributions of returns in basis points: the markout measured on the quote midpoint, and the markout an order that crossed the spread would have realised. The gap between the two distributions is the half-spread paid on entry plus the one paid on exit.",
    )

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
# <a id="6-save-results"></a>
#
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
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **将相关系数与其标准误比较，而不是只与零比较。** 表中列出样本量、估计值及其比值；这个比值才能说明估计值是否
#    足以构成测量。估计值落在一个标准误范围内，只能说明问题尚无定论，不能据此否定效应：对于当前规模的样本，一个
#    真实但较小的效应同样可能表现为不精确估计。它也不能支持对相关系数符号作出判断，或将不同预测周期之间的变号视为
#    周期效应。
#
# 2. **重叠的未来收益窗口不是独立观测。** 每分钟计算一次的 10 分钟收益，与相邻窗口共享 9 分钟，因此有效样本量远小于
#    bar 数量，朴素标准误会低估真实标准误。若检验将这些行视为相互独立，就会高估自身置信度。
#
# 3. **按十分位排序是为了寻找形态，而不是某个数值。** 方向性信号会表现为各组均值单调变化，或两端明显偏离中间组；
#    中间组正负交替则是噪声排序后的常见表现。
#
# 4. **将微观结构信号与交易成本比较。** 若十分位差距只有一次往返交易成本的量级，它就不是微小优势，而只是费用。是否
#    有价值应由这一比较决定，而非仅看统计结果；这也是设置三种 markout 的原因：中间价 markout 表示扣除摩擦前的信号，
#    延迟调整 markout 扣除时延，可执行 markout 再扣除价差。对于本来就没有优势的信号，这些结果展示的是评估方法，而非
#    实际亏损。
#
# 5. **把订单流用作过滤条件，比用来预测方向更有依据。** 避开强烈单边订单流，所要求的数据证据远少于据此预测方向；
#    本 Notebook 的证据支持前者，不支持后者。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只分析一个标的和较短的一段交易日数据，不能据此推断其他标的、时段或交易场所的情况。
# - 相关性是无条件估计。本 Notebook 未将收益分解为永久和暂时成分，也未按价差、波动率或日内时段进行条件化；这些维度
#   可能包含被无条件估计平均掉的结构。
# - 用于比较的成本数值是美国高流动性股票的典型量级，并非这些实际交易的成本测量值。
#
# <a id="databento-vs-itch-when-to-use-each"></a>
#
# ### DataBento 与 ITCH：适用场景
#
# | 维度 | ITCH（免费） | DataBento（约 $10/标的/月） |
# |------|----------------|----------------------|
# | 格式 | 二进制，覆盖全部 NASDAQ 股票 | Parquet，按标的提供 |
# | 预处理工作量 | 较大 | 较小 |
# | 多交易所覆盖 | 否 | 是 |
# | 更适合 | 学习、回测 | 生产、研究 |
#
# ---
#
# **下一步**：第 8 章基于这些微观结构结果，为机器学习模型构造特征与 alpha 因子。
