# ---
# jupyter:
#   jupytext:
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
# # LOB 分析：典型事实与预测模式
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# **对应章节**：§3.3（限价订单簿分析）
#
# ## 目的
#
# 本 Notebook 分析重建后的订单簿数据，验证具有经验依据的市场微观结构模式及其预测
# 能力。这些模式是**第 8 章**特征工程和**第 19 章**执行成本建模的出发点。
#
# ## 在数据管线中的位置
#
# ```
# nasdaq_itch_parser（01）
#        ↓
# order_book_reconstruction（02）→ LOB 快照 → 本 Notebook（03）
#        ↓                                              ↓
# order_lifecycle_analysis（04）               第 8 章：特征工程
# ```
#
# **上游数据**：`02_itch_lob_reconstruction` 生成的 LOB 快照，位于
# `output/ch03/nasdaq_itch/order_book/{SYMBOL}/`
#
# 完整 Notebook 清单与学习路径见 **README.md**。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# | 模式 | 学习内容 | 对应章节 |
# |------|----------|----------|
# | **LOB 重建** | 使用价差有效性检验数据质量 | §3.3 |
# | **价差动态** | 价差和波动率的日内 U 形模式 | 第 8 章：时间特征 |
# | **订单流不平衡** | 买卖压力与后续收益的关系 | 第 8 章：OFI 特征 |
# | **流动性谱** | 不同股票间超过 100 倍的差异 | 第 19 章：价格冲击 |
#
# ## 核心认识
#
# 本节展示的模式是市场微观结构研究中已有充分文献记录的“典型事实”。系统论述可参见
# Bouchaud 等（2018）。
#
# ---

# %% [markdown]
# ## 环境准备

# %%
"""分析重建后的 LOB 数据，检验典型事实与预测模式。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %%
# 可视化样式集中定义在 `utils/style.py`。
import matplotlib.dates as mdates  # noqa: F401 - 用于盘口深度演变图
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter  # noqa: F401

from utils.style import COLORS

# 在 ML4T 配色基础上增加 LOB 专用颜色。
COLORS = {
    **COLORS,
    "bid": "#2E7D32",  # 买盘使用绿色。
    "ask": "#C62828",  # 卖盘使用红色。
}

# %%
# 配置统一的输出目录结构。
from data.equities.loader import load_nasdaq_itch
from utils.paths import get_output_dir

# 所有 ITCH 相关输出放在同一个章节目录下。
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
OUTPUT_DIR = get_output_dir(3, "lob_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 输入：Notebook 02 重建的 LOB 快照。
ORDER_BOOK_DIR = NASDAQ_ITCH_OUTPUT / "order_book"

# 输入：标准数据目录中的预解析 ITCH 消息。
MESSAGES_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：图表与源数据一同保存在 `ORDER_BOOK_DIR/{symbol}/`，不另建
# `lob_analysis` 目录。

# %% [markdown]
# ### 查找可用标的
#
# 扫描订单簿目录，查找已经生成 LOB 数据的标的。

# %%
TRADING_DATE = "2020-01-30"


def discover_available_symbols(base_dir: Path) -> list[str]:
    """查找所有已经生成 LOB 数据的标的。"""
    symbols = []
    if not base_dir.exists():
        return symbols
    for subdir in sorted(base_dir.iterdir()):
        if subdir.is_dir() and (subdir / "lob_snapshots.parquet").exists():
            symbols.append(subdir.name)
    return symbols


AVAILABLE_SYMBOLS = discover_available_symbols(ORDER_BOOK_DIR)

print(f"Data directory: {ORDER_BOOK_DIR}")
print(
    f"Available symbols: {AVAILABLE_SYMBOLS if AVAILABLE_SYMBOLS else 'None (run notebook 02 first)'}"
)
print("(Figures saved to each symbol's directory)")


# %% [markdown]
# ## 1. 加载重建后的 LOB 数据
#
# LOB 快照由 `02_itch_lob_reconstruction.py` 生成，并保存到
# `output/ch03/nasdaq_itch/order_book/{SYMBOL}/`。每个标的使用独立目录，存放快照
# 与订单层数据。
#
# 若数据不存在，请先运行 Notebook 02。


# %%
def load_lob_snapshots(symbol: str, base_dir: Path) -> pl.DataFrame | None:
    """从订单簿目录加载指定标的的 LOB 快照。"""
    symbol_dir = base_dir / symbol
    snapshot_file = symbol_dir / "lob_snapshots.parquet"

    if snapshot_file.exists():
        df = pl.read_parquet(snapshot_file)
        print(f"  {symbol}: {len(df):,} snapshots loaded")
        return df

    print(f"  {symbol}: Not found at {snapshot_file}")
    return None


# %%
# 加载动态发现的可用 LOB 数据。
print("Loading LOB snapshots from order_book_reconstruction output:")
lob_data = {}

for symbol in AVAILABLE_SYMBOLS:
    df = load_lob_snapshots(symbol, ORDER_BOOK_DIR)
    if df is not None:
        lob_data[symbol] = df

assert lob_data, (
    f"No LOB snapshots found at {ORDER_BOOK_DIR}.\n"
    "This notebook needs LOB data from the ITCH pipeline:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py\n"
    "  3. Reconstruct LOB: Run 02_itch_lob_reconstruction.py\n"
    f"  Expected output: {ORDER_BOOK_DIR}/{{SYMBOL}}/lob_snapshots.parquet"
)
print(f"\nLoaded {len(lob_data)} symbols for analysis.")

# %% [markdown]
# ## 2. 价差动态：日内模式
#
# 买卖价差在交易日内通常呈有充分文献记录的 **U 形**：
# - **开盘较宽**：不确定性较高，市场需要消化隔夜信息；
# - **午间较窄**：波动率下降，信息流相对稳定；
# - **收盘前扩大**：投资者调整头寸，尾盘波动上升。
#
# 理论讨论见 §3.3；第 8 章将据此构造日内时段特征。


# %%
def compute_spread_metrics(lob_df: pl.DataFrame) -> pl.DataFrame:
    """根据 LOB 快照计算价差相关指标。"""
    result = lob_df.clone()

    # 确保存在 `spread` 列。
    if "spread" not in result.columns:
        if "best_ask" in result.columns and "best_bid" in result.columns:
            result = result.with_columns((pl.col("best_ask") - pl.col("best_bid")).alias("spread"))

    # 缺少中间价时现场计算。
    if "mid_price" not in result.columns and "best_ask" in result.columns:
        result = result.with_columns(
            ((pl.col("best_ask") + pl.col("best_bid")) / 2).alias("mid_price")
        )

    # 将价差换算为基点；只对正价差具有解释意义。
    if "spread" in result.columns and "mid_price" in result.columns:
        result = result.with_columns(
            (pl.col("spread") / pl.col("mid_price") * 10000).alias("spread_bps")
        )

    return result


# %%
# 选择第一个可用标的分析价差动态。
SPREAD_SYMBOL = list(lob_data.keys())[0] if lob_data else None

spread_1m = None
mid_1m = None

if lob_data and SPREAD_SYMBOL:
    spread_df = compute_spread_metrics(lob_data[SPREAD_SYMBOL])

    # 只保留有效的正价差。
    spread_df = spread_df.filter(pl.col("spread") > 0)

    if len(spread_df) > 10:
        # 转为 pandas，以使用时序操作。
        spread_pd = spread_df.to_pandas()
        if "timestamp" in spread_pd.columns:
            # 强制使用 `datetime64[ns]`；pandas `.plot()` 无法处理此处的微秒精度输入。
            spread_pd["timestamp"] = spread_pd["timestamp"].astype("datetime64[ns]")
            spread_pd = spread_pd.set_index("timestamp")

        # 重采样为 1 分钟频率，降低图形噪声。
        if "spread_bps" in spread_pd.columns:
            spread_1m = spread_pd["spread_bps"].resample("1min").mean()
            mid_1m = spread_pd["mid_price"].resample("1min").last()
    else:
        print(f"Not enough valid spread data for {SPREAD_SYMBOL}")

# %%
# 构建价差动态图的两个面板。
if spread_1m is not None and mid_1m is not None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # 面板 1：中间价。直接使用 matplotlib，保证时间轴处理稳定。
    mid_clean = mid_1m.dropna()
    axes[0].plot(mid_clean.index, mid_clean.values, color=COLORS["blue"], linewidth=1)
    axes[0].set_title(f"{SPREAD_SYMBOL} Mid Price Evolution")
    axes[0].set_ylabel("Price ($)")
    axes[0].grid(True, alpha=0.3)

    # 面板 2：价差及其 rolling mean。
    spread_clean = spread_1m.dropna()
    axes[1].plot(
        spread_clean.index,
        spread_clean.values,
        color=COLORS["slate"],
        linewidth=1,
        alpha=0.7,
        label="Spread",
    )

    # 5 分钟 rolling mean 用于显示趋势并抑制短期噪声。
    if len(spread_clean) > 5:
        rolling_mean = spread_clean.rolling(window=5, min_periods=1).mean()
        axes[1].plot(
            rolling_mean.index,
            rolling_mean.values,
            color=COLORS["amber"],
            linewidth=2,
            label="5-min rolling mean",
        )

    axes[1].set_title("Bid-Ask Spread (Basis Points)")
    axes[1].set_ylabel("Spread (bps)")
    axes[1].set_xlabel("Time")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

# %%
# 设置格式并显示价差动态图。
if spread_1m is not None and mid_1m is not None:
    import matplotlib.dates as mdates

    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate()

    plt.suptitle(
        f"Intraday Spread Dynamics - {SPREAD_SYMBOL} ({TRADING_DATE})",
        fontsize=12,
        fontweight="bold",
    )
    plt.show()

    print(f"\nSpread Statistics ({SPREAD_SYMBOL}):")
    print(f"  Mean: {spread_clean.mean():.2f} bps")
    print(f"  Median: {spread_clean.median():.2f} bps")

# %% [markdown]
# ## 3. Top-of-Book 演变
#
# 本图追踪整个交易时段内最优买价、最优卖价与中间价的变化，并以买卖盘散点的颜色强度
# 表示最优报价处的挂单深度。
#
# - **横轴**：时间；
# - **纵轴**：价格（美元）；
# - **蓝色散点**：最优买价，颜色强度为 `log(bid_size_0)`；
# - **红色散点**：最优卖价，颜色强度为 `log(ask_size_0)`；
# - **黑色曲线**：中间价变化。
#
# `02_itch_lob_reconstruction` 输出 inside quote 快照，即 `best_bid`、`best_ask`、
# `bid_size_0` 和 `ask_size_0`。Numba LOB 路径不处理更深价位；多档订单簿可视化见
# `08_databento_lob_reconstruction`（Databento MBO）。


# %%
def _resample_side_depth(pdf, price_col: str, size_col: str, freq: str) -> list[dict]:
    """将单侧单档深度重采样为散点记录。"""
    if price_col not in pdf.columns or size_col not in pdf.columns:
        return []
    resampled = (
        pdf[[price_col, size_col]].resample(freq).agg({price_col: "last", size_col: "sum"}).dropna()
    )
    return [
        {"timestamp": ts, "price": row[price_col], "depth": row[size_col]}
        for ts, row in resampled.iterrows()
        if row[size_col] > 0
    ]


# %% [markdown]
# ### 构建深度散点数据
# 将订单簿价位重采样到固定频率，供散点图使用。


# %%
def build_depth_scatter_data(
    lob_df: pl.DataFrame, n_levels: int = 1, resample_freq: str = "1min"
) -> tuple:
    """构建 top-of-book / inside quote 可视化所需的散点数据。

    按指定频率重采样，并提取各目标档位的买卖价格与深度。仅当 `lob_df` 中存在逐档
    价格列（`bid_price_{i}`、`ask_price_{i}`）时，`n_levels > 1` 才会返回对应记录；
    对只含 inside quote 的 ITCH 快照，0 档以上会得到空结果。

    参数：
        lob_df：包含买卖价格与数量列的 LOB 快照 DataFrame。
        n_levels：纳入的价位档数；1 表示只使用 top-of-book。
        resample_freq：重采样频率，例如 `"1min"`、`"5min"`。

    返回：
        `(mid_prices_df, bid_scatter_df, ask_scatter_df)` 元组。两个散点 DataFrame
        均包含 `[timestamp, price, depth, log_depth]` 列。
    """
    import pandas as pd

    # 转为 pandas 后执行重采样。
    pdf = lob_df.to_pandas()
    pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
    pdf = pdf.set_index("timestamp")

    # schema 兼容：ITCH Numba LOB 路径输出 top-of-book（best_bid/best_ask），而不是
    # 逐档价格列；将其映射为重采样器所需的 0 档列名。
    if "bid_price_0" not in pdf.columns and "best_bid" in pdf.columns:
        pdf["bid_price_0"] = pdf["best_bid"]
    if "ask_price_0" not in pdf.columns and "best_ask" in pdf.columns:
        pdf["ask_price_0"] = pdf["best_ask"]

    # 重采样中间价。
    if "mid_price" not in pdf.columns:
        pdf["mid_price"] = (pdf["best_bid"] + pdf["best_ask"]) / 2

    mid_prices = pdf["mid_price"].resample(resample_freq).last().dropna()

    # 汇总各档买卖盘散点数据。
    bid_records, ask_records = [], []
    for level in range(n_levels):
        bid_records.extend(
            _resample_side_depth(pdf, f"bid_price_{level}", f"bid_size_{level}", resample_freq)
        )
        ask_records.extend(
            _resample_side_depth(pdf, f"ask_price_{level}", f"ask_size_{level}", resample_freq)
        )

    bid_df = pd.DataFrame(bid_records)
    ask_df = pd.DataFrame(ask_records)

    # 增加对数深度，用于颜色映射。
    if not bid_df.empty:
        bid_df["log_depth"] = np.log1p(bid_df["depth"])
    if not ask_df.empty:
        ask_df["log_depth"] = np.log1p(ask_df["depth"])

    return mid_prices, bid_df, ask_df


# %%
# 构建深度演变散点数据。
import matplotlib.patches as mpatches

DEPTH_SYMBOL = list(lob_data.keys())[0] if lob_data else None
mid_prices = None
bid_scatter = None
ask_scatter = None

if lob_data and DEPTH_SYMBOL:
    depth_lob = lob_data[DEPTH_SYMBOL]

    # ITCH LOB 路径只追踪 inside quote，因此只有一档可用。重采样为 1 分钟频率，
    # 使图形更易读取。
    mid_prices, bid_scatter, ask_scatter = build_depth_scatter_data(
        depth_lob, n_levels=1, resample_freq="1min"
    )

# %%
# 使用散点图显示深度演变。代码保留在单个 cell 中，避免 inline backend 提前渲染
# 带原始纳秒刻度的中间图形（`feedback_split_cell_figure_bug`）。
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    fig, ax = plt.subplots(figsize=(14, 7))

    # 转换为 matplotlib 使用的数值时间戳，并统一为纳秒精度。重采样后的 `mid_prices`
    # 保留 Polars 原始微秒单位（datetime64[us]），字典构造的 DataFrame 则默认使用
    # 纳秒（datetime64[ns]）。若不显式转换，两者会相差 1000 倍并导致坐标轴错位。
    mid_ts_numeric = mid_prices.index.astype("datetime64[ns]").astype(np.int64)
    bid_ts_numeric = bid_scatter["timestamp"].astype("datetime64[ns]").astype(np.int64)
    ask_ts_numeric = ask_scatter["timestamp"].astype("datetime64[ns]").astype(np.int64)

    # 绘制位于中间价下方的蓝色买盘深度。
    ax.scatter(
        bid_ts_numeric,
        bid_scatter["price"],
        c=bid_scatter["log_depth"],
        cmap="Blues",
        alpha=0.4,
        s=15,
        label="Bid",
    )

    # 绘制位于中间价上方的红色卖盘深度。
    ax.scatter(
        ask_ts_numeric,
        ask_scatter["price"],
        c=ask_scatter["log_depth"],
        cmap="Reds",
        alpha=0.4,
        s=15,
        label="Ask",
    )

    # 使用黑色曲线绘制中间价。
    ax.plot(mid_ts_numeric, mid_prices.values, color="black", linewidth=1.5, label="Mid Price")

    # 横轴使用时钟时间标签，避免显示原始纳秒刻度。
    n_ticks = 8
    tick_indices = np.linspace(0, len(mid_prices) - 1, n_ticks, dtype=int)
    tick_positions = mid_ts_numeric[tick_indices]
    tick_labels = [mid_prices.index[i].strftime("%H:%M") for i in tick_indices]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)

    ax.set_ylabel("Price ($)", fontsize=12)
    ax.set_xlabel("Time (ET)", fontsize=12)

    # 使用色块添加图例。
    blue_patch = mpatches.Patch(color="royalblue", alpha=0.6, label="Bid Depth")
    red_patch = mpatches.Patch(color="indianred", alpha=0.6, label="Ask Depth")
    black_line = plt.Line2D([0], [0], color="black", linewidth=1.5, label="Mid Price")
    ax.legend(handles=[blue_patch, red_patch, black_line], loc="upper left")

    ax.set_title(
        f"{DEPTH_SYMBOL} Top-of-Book Evolution | {TRADING_DATE}",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    plt.show()
else:
    print("WARNING: Insufficient LOB data for top-of-book evolution visualization")

# %%
# 汇总统计。
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    print(f"\nTop-of-Book Evolution Summary ({DEPTH_SYMBOL}):")
    print(f"  Time range: {mid_prices.index.min()} to {mid_prices.index.max()}")
    print(f"  Price range: ${mid_prices.min():.2f} to ${mid_prices.max():.2f}")
    print(f"  Bid points: {len(bid_scatter):,}")
    print(f"  Ask points: {len(ask_scatter):,}")
    if not bid_scatter.empty:
        print(f"  Avg bid depth: {bid_scatter['depth'].mean():,.0f} shares")
    if not ask_scatter.empty:
        print(f"  Avg ask depth: {ask_scatter['depth'].mean():,.0f} shares")

# %% [markdown]
# ## 4. 订单流不平衡（OFI）
#
# **订单流不平衡**衡量新增订单、撤单与成交形成的净压力。静态深度只反映某一时点的
# 快照，OFI 则刻画流动性的*动态*变化，即哪一方正在主动增加或移除流动性。
#
# **公式**（按时间桶计算）：
# ```
# OFI =（买盘新增量 − 买盘移除量）−（卖盘新增量 − 卖盘移除量）
# ```
#
# - OFI > 0：净买入压力；
# - OFI < 0：净卖出压力。

# %% [markdown]
# ### 4.1 建立订单登记表
#
# 首先根据 Add 消息（A/F）建立订单登记表，记录各订单所属买卖方向。


# %%
def load_order_registry(messages_dir: Path, symbol: str) -> pl.DataFrame:
    """建立订单登记表：order_reference_number →（方向、数量、价格、时间戳）。"""
    orders = []
    for msg_type in ["A", "F"]:
        path = messages_dir / msg_type
        if path.exists():
            df = (
                pl.scan_parquet(path / "*.parquet")
                .filter(pl.col("stock") == symbol)
                .select(
                    ["order_reference_number", "buy_sell_indicator", "shares", "price", "timestamp"]
                )
                .collect()
            )
            if len(df) > 0:
                orders.append(df)
    if not orders:
        return pl.DataFrame()
    return pl.concat(orders).rename({"buy_sell_indicator": "side"})


# %% [markdown]
# ### 4.2 加载订单移除事件
#
# 追踪订单何时因删除（D）、撤单（X）或成交（E）而从订单簿中移除。


# %% — single function body, cannot split
def load_order_removals(messages_dir: Path, order_refs: set) -> pl.DataFrame:
    """加载登记表中订单对应的撤单、删除与成交消息。"""
    removals = []

    # Delete 消息（D）：整笔订单删除。
    d_path = messages_dir / "D"
    if d_path.exists():
        d_df = (
            pl.scan_parquet(d_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number"])
            .collect()
        )
        if len(d_df) > 0:
            d_df = d_df.with_columns(pl.lit("delete").alias("event_type"))
            removals.append(d_df)

    # Cancel 消息（X）：部分撤单。
    x_path = messages_dir / "X"
    if x_path.exists():
        x_df = (
            pl.scan_parquet(x_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "cancelled_shares"])
            .collect()
        )
        if len(x_df) > 0:
            x_df = x_df.rename({"cancelled_shares": "shares_removed"})
            x_df = x_df.with_columns(pl.lit("cancel").alias("event_type"))
            removals.append(x_df)

    # Execute 消息（E）：订单成交。
    e_path = messages_dir / "E"
    if e_path.exists():
        e_df = (
            pl.scan_parquet(e_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "executed_shares"])
            .collect()
        )
        if len(e_df) > 0:
            e_df = e_df.rename({"executed_shares": "shares_removed"})
            e_df = e_df.with_columns(pl.lit("execute").alias("event_type"))
            removals.append(e_df)

    if not removals:
        return pl.DataFrame()
    return pl.concat(removals, how="diagonal")


# %% [markdown]
# ### 4.3 计算 OFI
#
# 按时间桶聚合新增量与移除量，再计算不平衡指标。


# %%
def _pivot_by_side(
    df: pl.DataFrame, freq: str, value_col: str, bid_name: str, ask_name: str
) -> pl.DataFrame:
    """按时间桶和买卖方向聚合 DataFrame，再 pivot 为宽表。"""
    agg = (
        df.with_columns(pl.col("timestamp").dt.truncate(freq).alias("bucket"))
        .group_by(["bucket", "side"])
        .agg(pl.col(value_col).sum().alias(value_col))
    )
    pivot = agg.pivot(on="side", index="bucket", values=value_col).fill_null(0)
    if "B" in pivot.columns:
        pivot = pivot.rename({"B": bid_name})
    if "S" in pivot.columns:
        pivot = pivot.rename({"S": ask_name})
    return pivot


# %% [markdown]
# ### 使用登记表补全移除事件
# 将订单移除事件与登记表 Join，恢复每次移除事件的买卖方向和数量。


# %%
def _enrich_removals(removals: pl.DataFrame, registry: pl.DataFrame) -> pl.DataFrame:
    """将移除事件与登记表 Join，补全方向、数量及缺失的 `shares_removed`。"""
    removals = removals.join(
        registry.select(["order_reference_number", "side", "shares"]),
        on="order_reference_number",
        how="left",
    )
    # 对整笔删除事件，使用登记表中的订单数量。
    if "shares_removed" not in removals.columns:
        removals = removals.with_columns(pl.col("shares").alias("shares_removed"))
    else:
        removals = removals.with_columns(
            pl.coalesce("shares_removed", "shares").alias("shares_removed")
        )
    return removals


# %% [markdown]
# ### 计算订单流不平衡
# 按指定频率聚合订单簿变化，得到方向性不平衡指标。


# %%
def compute_ofi(messages_dir: Path, symbol: str, freq: str = "1m") -> pl.DataFrame:
    """根据原始 ITCH 消息计算订单流不平衡。"""
    # 建立订单登记表。
    registry = load_order_registry(messages_dir, symbol)
    if registry.is_empty():
        return pl.DataFrame()

    print(f"  {symbol}: {len(registry):,} orders")

    # 加载移除事件，并与登记表 Join 取得买卖方向。
    removals = load_order_removals(messages_dir, set(registry["order_reference_number"].to_list()))

    if not removals.is_empty():
        removals = _enrich_removals(removals, registry)
        print(f"  {symbol}: {len(removals):,} removals")

    # 按时间桶聚合新增量与移除量。
    add_pivot = _pivot_by_side(registry, freq, "shares", "bid_adds", "ask_adds")
    rem_pivot = (
        _pivot_by_side(removals, freq, "shares_removed", "bid_removes", "ask_removes")
        if not removals.is_empty()
        else pl.DataFrame({"bucket": []})
    )

    # Join 两类聚合结果并计算 OFI。
    ofi_df = add_pivot.join(rem_pivot, on="bucket", how="outer").fill_null(0)

    for col in ["bid_adds", "ask_adds", "bid_removes", "ask_removes"]:
        if col not in ofi_df.columns:
            ofi_df = ofi_df.with_columns(pl.lit(0).alias(col))

    # 相减前必须转换为 Int64，避免 UInt32 下溢。例如 UInt32 中 100 − 200 会得到
    # 4,294,967,196，而不是 −100。
    ofi_df = ofi_df.with_columns(
        (
            (pl.col("bid_adds").cast(pl.Int64) - pl.col("bid_removes").cast(pl.Int64))
            - (pl.col("ask_adds").cast(pl.Int64) - pl.col("ask_removes").cast(pl.Int64))
        ).alias("ofi")
    ).sort("bucket")

    return ofi_df


# %% [markdown]
# ### 4.4 OFI 与收益率分析
#
# 将 OFI 与价格数据 Join，衡量其预测能力。


# %%
# 初始化 OFI 分析变量。
OFI_SYMBOL = list(lob_data.keys())[0] if lob_data else None
ofi_arr = None
ret_arr = None
corr_raw = None
corr_log = None

# %%
# 计算 OFI，并与价格数据对齐。
if MESSAGES_DIR.exists() and OFI_SYMBOL:
    print(f"Computing OFI for {OFI_SYMBOL}...")
    ofi_df = compute_ofi(MESSAGES_DIR, OFI_SYMBOL, freq="1m")

    if not ofi_df.is_empty() and OFI_SYMBOL in lob_data:
        lob_df = lob_data[OFI_SYMBOL]

        if "mid_price" in lob_df.columns:
            # 构建价格时间桶。
            prices = (
                lob_df.with_columns(pl.col("timestamp").dt.truncate("1m").alias("bucket"))
                .group_by("bucket")
                .agg(pl.col("mid_price").last())
            )

            # 统一 datetime 单位后执行 Join。
            ofi_df = ofi_df.with_columns(pl.col("bucket").dt.cast_time_unit("us"))
            prices = prices.with_columns(pl.col("bucket").dt.cast_time_unit("us"))
            ofi_prices = ofi_df.join(prices, on="bucket", how="inner")

            # 计算下一期收益率。
            ofi_prices = ofi_prices.sort("bucket").with_columns(
                (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("next_return_bps")
            )

            # 筛选有效观测。
            valid = ofi_prices.filter(
                pl.col("ofi").is_not_null() & pl.col("next_return_bps").is_finite()
            )

            if len(valid) >= 5:
                ofi_arr = valid["ofi"].to_numpy()
                ret_arr = valid["next_return_bps"].to_numpy()

                # 有符号对数变换：sign(x) × log(1 + |x|)。
                ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))

                corr_raw = np.corrcoef(ofi_arr, ret_arr)[0, 1]
                corr_log = np.corrcoef(ofi_log, ret_arr)[0, 1]
            else:
                print(f"WARNING: Only {len(valid)} valid observations - need more LOB data")
else:
    print("WARNING: No ITCH messages found. Run notebook 01 first.")

# %%
# 可视化 OFI 与收益率的关系。
if ofi_arr is not None and ret_arr is not None:
    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 面板 1：OFI 时序，原始值采用 symlog 坐标。
    ofi_scaled = ofi_arr / 1000  # 以千股为显示单位。
    axes[0].bar(range(len(ofi_arr)), ofi_scaled, color=COLORS["slate"], alpha=0.7)
    axes[0].axhline(0, color="black", lw=0.5)
    axes[0].set_xlabel("Time bucket (1-min)")
    axes[0].set_ylabel("OFI (thousands of shares)")
    axes[0].set_title("Order Flow Imbalance Over Time")
    axes[0].set_yscale("symlog", linthresh=1)  # 有符号数据使用对称对数坐标。
    axes[0].grid(True, alpha=0.3)

    # 面板 2：使用对数变换后 OFI 的散点图。
    axes[1].scatter(ofi_log, ret_arr, alpha=0.7, s=80, color=COLORS["slate"])

    # 对数变换数据上的趋势线。
    z = np.polyfit(ofi_log, ret_arr, 1)
    x_line = np.linspace(ofi_log.min(), ofi_log.max(), 100)
    axes[1].plot(x_line, np.polyval(z, x_line), color=COLORS["amber"], lw=2, label="Trend")

    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].axvline(0, color="black", lw=0.5)
    axes[1].set_xlabel("OFI (signed log scale)")
    axes[1].set_ylabel("Next-minute return (bps)")
    axes[1].set_title(f"OFI vs Returns: ρ = {corr_log:.3f}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"Order Flow Imbalance Analysis - {OFI_SYMBOL} ({len(ofi_arr)} observations)",
        fontsize=12,
        fontweight="bold",
    )
    plt.show()

    print(f"\nOFI Analysis ({OFI_SYMBOL}):")
    print(f"  Observations: {len(ofi_arr)}")
    print(f"  Correlation (raw):  {corr_raw:.4f}")
    print(f"  Correlation (log):  {corr_log:.4f}")
    print(f"  OFI range: {ofi_arr.min():,.0f} to {ofi_arr.max():,.0f} shares")


# %% [markdown]
# ### 计算订单簿不平衡
#
# 计算最优价位的买卖盘深度比例，供预测能力分析使用。


# %%
def compute_book_imbalance(lob_df: pl.DataFrame) -> pl.DataFrame:
    """
    根据 LOB 快照计算订单簿不平衡。

    最优价位不平衡：
    `(bid_size_0 - ask_size_0) / (bid_size_0 + ask_size_0)`。

    当买卖两侧均为空时，分母加 1 以避免除零。该处理会使较小数值略微向零偏移，
    但在本分析中可以接受。
    """
    bid_col = "bid_size_0" if "bid_size_0" in lob_df.columns else None
    ask_col = "ask_size_0" if "ask_size_0" in lob_df.columns else None

    if bid_col is None or ask_col is None:
        return lob_df

    result = lob_df.clone()

    # 确保下游筛选所需的 `spread` 列存在。
    if "spread" not in result.columns:
        if "best_ask" in result.columns and "best_bid" in result.columns:
            result = result.with_columns((pl.col("best_ask") - pl.col("best_bid")).alias("spread"))

    # 确保 `mid_price` 列存在。
    if "mid_price" not in result.columns:
        if "best_ask" in result.columns and "best_bid" in result.columns:
            result = result.with_columns(
                ((pl.col("best_ask") + pl.col("best_bid")) / 2).alias("mid_price")
            )

    # 计算不平衡；分母加 1 以避免除零。
    result = result.with_columns(
        ((pl.col(bid_col) - pl.col(ask_col)) / (pl.col(bid_col) + pl.col(ask_col) + 1)).alias(
            "book_imbalance"
        )
    )

    # 计算未来收益率，用于预测能力分析。
    if "mid_price" in result.columns:
        result = result.with_columns(
            (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("future_return_bps")
        )

    return result


# %% [markdown]
# ## 5. 多股票 OFI 分析：与收益率的相关性
#
# 订单流不平衡（OFI）衡量买卖压力随时间的变化：
# OFI =（买盘新增量 − 买盘移除量）−（卖盘新增量 − 卖盘移除量）。
#
# 正 OFI 表示净买入压力，即新增买盘或移除卖盘更多；负 OFI 表示净卖出压力，即新增
# 卖盘或移除买盘更多。
#
# 本节按交易活跃度分层，检验 OFI 在 50 只股票上的预测能力。
#
# **主要发现**：直接使用 OFI 时，它与后续收益率只呈现**较弱且噪声较大的相关性**，
# 相关系数约在 −0.3 至 +0.5 之间，横截面方差很高。
#
# **含义**：原始 OFI 不能直接作为可交易信号。第 6 章将极端 OFI 事件与价差动态结合，
# 构造有条件信号以提取可用信息。
#
# 使用其他股票重新生成结果：
# ```bash
# ITCH_SYMBOL=XYZ uv run python 02_itch_lob_reconstruction.py
# ```


# %% [markdown]
# ### 计算单只股票的 OFI 相关性
#
# 使用 1 分钟时间桶，计算单只股票的 OFI 与收益率相关性。


# %% — single function body, cannot split
def compute_ofi_correlation(lob_df: pl.DataFrame, symbol: str) -> dict | None:
    """计算单只股票的 OFI 与后续收益率相关性。

    使用 Notebook 02 写入 LOB 快照的预计算 OFI，按 1 分钟聚合后与下一分钟收益率
    计算相关性。

    参数：
        lob_df：包含 `ofi` 与 `mid_price` 列的 LOB 快照 DataFrame。
        symbol：用于结果报告的股票代码。

    返回：
        包含股票代码、时间桶数量和相关系数的字典；数据不足时返回 `None`。
    """
    # 检查 `reconstruct_lob_with_ofi` 生成的 OFI 列是否存在。
    if "ofi" not in lob_df.columns:
        print(f"  {symbol}: No OFI column - rerun notebook 02 for this symbol")
        return None

    # 聚合为 1 分钟时间桶。
    df = (
        lob_df.with_columns(pl.col("timestamp").dt.truncate("1m").alias("bucket"))
        .group_by("bucket")
        .agg(
            pl.col("ofi").sum().alias("ofi_1m"),
            pl.col("mid_price").last().alias("mid_price"),
        )
        .sort("bucket")
    )

    # 计算下一分钟收益率。
    df = df.with_columns(
        (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("next_return_bps")
    )

    # 筛选有效观测。
    valid = df.filter(pl.col("ofi_1m").is_not_null() & pl.col("next_return_bps").is_finite())

    if len(valid) < 50:
        return None

    ofi_arr = valid["ofi_1m"].to_numpy()
    returns = valid["next_return_bps"].to_numpy()

    # 使用有符号对数变换计算相关性，降低极端值的主导作用。
    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))
    correlation = np.corrcoef(ofi_log, returns)[0, 1]

    return {
        "symbol": symbol,
        "buckets": len(valid),
        "corr": correlation,
        "ofi_std": float(np.std(ofi_arr)),
    }


# %% [markdown]
# ### 加载订单数量
#
# 根据 Add Order（A）消息统计各股票的每日订单数，用于活跃度分层。


# %%
def load_order_counts() -> dict[str, int]:
    """根据 A 类 Add Order 消息统计各股票的每日订单数。"""
    a_path = MESSAGES_DIR / "A"
    if not a_path.exists():
        return {}
    files = list(a_path.glob("*.parquet"))
    if not files:
        return {}
    counts = pl.scan_parquet(files).group_by("stock").len().collect()
    return {row["stock"]: row["len"] for row in counts.iter_rows(named=True)}


# %% [markdown]
# ### 执行多股票 OFI 分析
#
# 计算所有可用股票的 OFI 与收益率相关性。


# %%
def analyze_all_stocks_ofi(
    lob_data: dict, order_counts: dict[str, int] | None = None
) -> list[dict]:
    """计算所有可用股票的 OFI 与后续收益率相关性。"""
    if order_counts is None:
        order_counts = load_order_counts()

    results = []
    for symbol, df in lob_data.items():
        result = compute_ofi_correlation(df, symbol)
        if result is not None:
            # 加入订单数量，作为更直观的活跃度指标。
            result["order_count"] = order_counts.get(symbol, 0)
            results.append(result)
    return sorted(results, key=lambda x: x["corr"], reverse=True)


# %% [markdown]
# ### 绘制 OFI 与收益率关系
#
# 使用散点图展示不同股票的活跃度与 OFI–收益率相关性。


# %% — single function body, cannot split
def plot_ofi_vs_returns(results: list[dict], ax=None):
    """绘制订单数量（活跃度）与 OFI–收益率相关性的散点图。

    该图说明：在股票横截面上直接使用**订单流不平衡（OFI）**时，它与后续收益率的
    相关性较弱且噪声较大。

    原始微观结构特征不能直接交易。第 6 章说明如何结合极端 OFI 事件和价差动态，
    构造条件信号。

    参数：
        results：包含 `symbol`、`order_count`、`corr` 的字典列表。
        ax：可选的 matplotlib axis；未提供时创建新图。
    """
    if not results:
        print("No results to plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.get_figure()

    # 横轴使用订单数量，比时间桶数量更直观。
    order_counts = np.array([r.get("order_count", r.get("buckets", 0)) for r in results])
    corrs = np.array([r["corr"] for r in results])
    symbols = [r["symbol"] for r in results]

    # 使用适合出版且在灰度下仍可辨识的 coolwarm 配色：蓝色表示负相关，红色表示正相关。
    scatter = ax.scatter(
        order_counts,
        corrs,
        s=150,
        c=corrs,
        cmap="coolwarm",
        vmin=-0.3,
        vmax=0.5,
        edgecolor="black",
        linewidth=1.5,
    )

    # 标注各股票代码。
    for sym, oc, c in zip(symbols, order_counts, corrs, strict=False):
        ax.annotate(
            sym, (oc, c), textcoords="offset points", xytext=(8, 5), fontsize=9, fontweight="bold"
        )

    # 不绘制趋势线，因为此图需要呈现直接相关性没有清晰模式。第 6 章进一步说明，只有
    # 将极端事件与价差动态等条件结合，才能从订单流中提取可交易信息。

    ax.set_xscale("log")
    ax.set_xlabel("Daily Order Count (log scale)", fontsize=12)
    ax.set_ylabel("Correlation: OFI → Next Return (1-min)", fontsize=12)
    ax.set_title(
        "Naive OFI Shows Weak, Noisy Signal",
        fontsize=13,
        fontweight="bold",
    )
    ax.axhline(0, color="gray", linestyle="-", alpha=0.5, linewidth=1.5)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax, label="ρ (correlation)")
    cbar.ax.axhline(0, color="gray", linewidth=1)  # 在色条上标出零点。


# %% [markdown]
# ### 用于印刷的灰度版本
#
# 生成 OFI 与收益率散点图的灰度版本，供印刷出版使用。


# %%
def plot_ofi_vs_returns_grayscale(results: list[dict]):
    """创建用于印刷出版的灰度版本。

    使用标记形状和大小区分股票，不依赖颜色。

    参数：
        results：包含 `symbol`、`order_count`、`corr` 的字典列表。
    """
    if not results:
        print("No results to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    order_counts = np.array([r.get("order_count", r.get("buckets", 0)) for r in results])
    corrs = np.array([r["corr"] for r in results])
    symbols = [r["symbol"] for r in results]

    # 所有散点统一使用灰色；相关系数已由纵轴表示。
    scatter = ax.scatter(
        order_counts,
        corrs,
        s=150,
        c="0.5",  # 中灰色。
        edgecolor="black",
        linewidth=1.5,
    )

    # 标注各股票代码。
    for sym, oc, c in zip(symbols, order_counts, corrs, strict=False):
        ax.annotate(
            sym, (oc, c), textcoords="offset points", xytext=(8, 5), fontsize=9, fontweight="bold"
        )

    ax.set_xscale("log")
    ax.set_xlabel("Daily Order Count (log scale)", fontsize=12)
    ax.set_ylabel("Correlation: OFI → Next Return (1-min)", fontsize=12)
    ax.set_title(
        "Naive OFI Shows Weak, Noisy Signal",
        fontsize=13,
        fontweight="bold",
    )
    ax.axhline(0, color="gray", linestyle="-", alpha=0.5, linewidth=1.5)
    ax.grid(True, alpha=0.3)


# %%
# 图 3.3 固定使用 50 只股票，以保证结果可复现。按活跃度分为 5 层，每层 10 只，
# 均来自已验证 LOB 重建和 OFI 数据的标的。
_HIGH_AND_MID_ACTIVITY = [
    # 第 1 层：高活跃度。
    "QQQ",
    "SPY",
    "TQQQ",
    "IWM",
    "AMD",
    "DIA",
    "AAPL",
    "XLK",
    "SH",
    "MSFT",
    # 第 2 层：中高活跃度。
    "DBO",
    "NWS",
    "AAWW",
    "TAP",
    "AGRX",
    "RUBI",
    "RETA",
    "FPX",
    "FUT",
    "PRTY",
    # 第 3 层：中等活跃度。
    "CDMO",
    "DWX",
    "RYF",
    "OVID",
    "BGR",
    "MITK",
    "PSCU",
    "NWPX",
    "ITRN",
    "AVGR",
]

# %%
# 图 3.3 的低活跃度分层。
_LOW_ACTIVITY = [
    # 第 4 层：中低活跃度。
    "AUG",
    "ISR",
    "ELAT",
    "AFMC",
    "GHG",
    "SBR",
    "PBE",
    "UBP-K",
    "CIK",
    "AIRI",
    # 第 5 层：低活跃度。
    "VGI",
    "PMM",
    "WINS",
    "RCON",
    "JOYY",
    "ISIG",
    "BAC-A",
    "CMRE-E",
    "LOAC",
    "BRN",
]

FIGURE_3_3_SYMBOLS = _HIGH_AND_MID_ACTIVITY + _LOW_ACTIVITY

# %%
# 为图 3.3 筛选具有 OFI 数据的标的。
figure_lob_data = {
    s: lob_data[s] for s in FIGURE_3_3_SYMBOLS if s in lob_data and "ofi" in lob_data[s].columns
}
print(f"\nFigure 3.3: Using {len(figure_lob_data)}/{len(FIGURE_3_3_SYMBOLS)} symbols")

# 在固定标的集合上执行多股票 OFI 分析。
multi_stock_results = analyze_all_stocks_ofi(figure_lob_data)

if len(multi_stock_results) >= 3:
    # 保存 50 只股票的截面结果，使书稿绘图脚本无需重新执行 Notebook 即可重建
    # 图 3.3，满足 Hard Rule 15。
    results_df = pl.DataFrame(
        [
            {
                "symbol": r["symbol"],
                "order_count": r.get("order_count", 0),
                "corr": r["corr"],
                "buckets": r.get("buckets", 0),
            }
            for r in multi_stock_results
        ]
    )
    results_path = OUTPUT_DIR / "figure_3_3_ofi_correlation_50_stocks.parquet"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.write_parquet(results_path)
    print(f"Persisted Fig 3.3 cross-section: {results_path} ({len(results_df)} symbols)")

    # 根据实际数据生成图 3.3 彩色版本。
    plot_ofi_vs_returns(multi_stock_results)
    plt.show()

    # 生成用于印刷出版的灰度版本。
    plot_ofi_vs_returns_grayscale(multi_stock_results)
    plt.show()
else:
    print("\nWARNING: Multi-stock OFI analysis requires multiple stocks for comparison")
    print(
        f"   Only {len(multi_stock_results)} stock(s) available: "
        f"{[r['symbol'] for r in multi_stock_results]}"
    )
    print("   Run notebook 02 with multiple symbols (AAPL, MSFT, UGA, JMST) to see spectrum.")

# %%
# 输出汇总结果。
print("\nFigure 3.3: OFI → Return Correlation Across Stocks")
print("=" * 55)
print(f"{'Symbol':<8} {'Orders':>12} {'Correlation':>12}")
print("-" * 35)
for r in multi_stock_results[:5]:
    oc = r.get("order_count", r.get("buckets", 0))
    print(f"{r['symbol']:<8} {oc:>12,} {r['corr']:>12.3f}")
if len(multi_stock_results) > 8:
    print("...")
    for r in multi_stock_results[-3:]:
        oc = r.get("order_count", r.get("buckets", 0))
        print(f"{r['symbol']:<8} {oc:>12,} {r['corr']:>12.3f}")

if len(multi_stock_results) >= 3:
    corrs = [r["corr"] for r in multi_stock_results]
    print(f"\nCorrelation range: {min(corrs):.2f} to {max(corrs):.2f}")
    print(f"Mean correlation:  {np.mean(corrs):.2f} (weak)")
    print(f"Std deviation:     {np.std(corrs):.2f} (high variance)")
    print("\n→ Naive imbalance is not directly tradeable.")
    print("  Chapter 6 shows how conditional signals extract the edge.")

# %% [markdown]
# ## 6. 汇总统计
#
# 计算本节所用 LOB 数据的汇总指标。


# %%
def compute_liquidity_summary(lob_df: pl.DataFrame) -> dict:
    """根据 LOB 数据计算流动性汇总指标。"""
    metrics = {}

    # 价差指标。
    if "spread" in lob_df.columns:
        valid = lob_df.filter(pl.col("spread") > 0)["spread"]
        if len(valid) > 0:
            metrics["mean_spread"] = valid.mean()
            metrics["median_spread"] = valid.median()

    # 价格。
    if "mid_price" in lob_df.columns:
        metrics["mean_price"] = lob_df["mid_price"].mean()

    # 最优价位深度。
    if "bid_size_0" in lob_df.columns:
        metrics["mean_bid_depth"] = lob_df["bid_size_0"].mean()
    if "ask_size_0" in lob_df.columns:
        metrics["mean_ask_depth"] = lob_df["ask_size_0"].mean()

    return metrics


# %%
# 输出可用股票的汇总结果。
if lob_data:
    print("\n" + "=" * 60)
    print("LOB Analysis Summary")
    print("=" * 60)

    for symbol, df in lob_data.items():
        metrics = compute_liquidity_summary(df)
        print(f"\n{symbol}:")
        print(f"  Snapshots: {len(df):,}")
        if "mean_price" in metrics:
            print(f"  Avg price: ${metrics['mean_price']:.2f}")
        if "mean_spread" in metrics:
            spread_bps = metrics["mean_spread"] / metrics.get("mean_price", 1) * 10000
            print(f"  Avg spread: ${metrics['mean_spread']:.4f} ({spread_bps:.1f} bps)")
        if "mean_bid_depth" in metrics and "mean_ask_depth" in metrics:
            print(
                f"  Avg depth: {metrics['mean_bid_depth']:,.0f} bid / {metrics['mean_ask_depth']:,.0f} ask"
            )


# %% [markdown]
# ## 要点
#
# ### 实证模式
#
# | 模式 | 发现 | 含义 |
# |------|------|------|
# | **价差动态** | 价差呈日内 U 形 | 信号需要控制日内时段效应 |
# | **直接使用不平衡指标** | 与收益率的相关性弱且噪声大 | 原始特征不能直接交易 |
# | **流动性谱** | 不同股票的深度相差 100 倍以上 | 必须标准化 |
# | **订单簿重建** | 有效正价差可以确认解析质量 | 可作为质量检查 |
#
# ### 信号提取问题
#
# 图 3.3 说明一个关键问题：**直接使用订单流指标通常无效**。在 50 只 NASDAQ 股票中，
# 分桶 OFI 与收益率相关系数的横截面均值约为 ρ = 0.01，标准差约为 0.10，范围为
# −0.35 至 0.16。结果以零为中心，且股票间离散程度很高。
#
# **缺少哪些条件？** 第 6 章的订单流反转策略表明，可交易信号需要同时控制：
# - **极端事件**：单侧订单流超过指定分位数阈值；
# - **价差动态**：价差短时偏离正常水平，例如扩张比率异常；
# - **日内时段**：开盘、午间和收盘前的市场行为不同。
#
# ### 与后续章节的联系
#
# | 章节 | 关联内容 |
# |------|----------|
# | **第 6 章** | 使用条件信号构建订单流反转策略 |
# | **第 8 章** | 价差、不平衡和日内时段特征工程 |
# | **第 9 章** | 评估微观结构信号衰减 |
# | **第 19 章** | 使用流动性指标建立价格冲击模型 |
#
# ---
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)

# %%
