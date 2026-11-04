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
# <a id="lob-analysis-stylized-facts-and-predictive-patterns"></a>
#
# # LOB 分析：典型事实与预测模式
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 §3.3 节“从原始消息到限价订单簿”及图 3.3。
#
# <a id="purpose"></a>
#
# ## 目的
#
# 输入是 `02_itch_lob_reconstruction` 生成的重建订单簿。本 Notebook 会据此分析三件事：价差在交易时段内如何变化，
# 最优档的挂单股数如何随价差变化，以及买卖压力的不平衡能否说明下一个时间桶的收益率。最后一项会在股票截面上测量，
# 而不是只看一个标的，因为单个标的无法区分信号与巧合。
#
# <a id="pipeline-position"></a>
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
# `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/`
#
# 完整 Notebook 清单与学习路径见 **README.md**。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 从重建的订单簿中读取买卖价差，并将其表示为基点，使 300 美元股票和 3 美元股票的价差可以比较；
# - 绘制交易时段内价差和最优档深度的变化，并说明它们呈现的形态；
# - 根据原始 ITCH 消息计算订单流不平衡（某一侧新增股数减去移除股数），并指出这种计算忽略了哪些消息；
# - 先计算单只股票的订单流不平衡与下一时间桶收益率之间的相关性，再对 50 只股票进行截面分析，并观察相关系数的
#   分布，而不只关注某个单独数值。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_itch_lob_reconstruction` 生成的 LOB 快照，每个标的一个目录。第 5 节进行截面分析时，需要对每个标的各运行一次
#   该 Notebook。
# - `01_itch_parser` 解析的 ITCH 消息，用于第 4 节计算订单流不平衡。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""分析重建 ITCH 订单簿的价差、深度和订单流不平衡。"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `TRADING_DATE` 表示订单簿所对应的交易日；它用于标注图表，不用于其他筛选，因为每个标的目录只存放一个交易日的数据。
#
# `BUCKET_FREQ` 是汇总订单流不平衡及计算收益率所用的时间间隔。1 分钟足够短，可以观察订单流与随后价格变动之间的
# 可能联系；同时也足够长，能让每个时间桶包含大量消息。
#
# `MIN_BUCKETS` 规定了报告某个标的相关性所需的最少时间桶数量。若只用少数几个点计算相关性，结果只是附带一个数值的
# 噪声；因此交易稀疏的标的会被排除，而不会用不应解读的估计值扩大截面。

# %% tags=["parameters"]
TRADING_DATE = "2020-01-30"
BUCKET_FREQ = "1m"
MIN_BUCKETS = 50

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
OUTPUT_DIR = get_output_dir(3, "lob_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ORDER_BOOK_DIR = NASDAQ_ITCH_OUTPUT / "order_book"
MESSAGES_DIR = load_nasdaq_itch(get_base_path=True)

# %% [markdown]
# <a id="which-symbols-have-a-reconstructed-book"></a>
#
# ### 哪些标的已有重建订单簿
#
# `02_itch_lob_reconstruction` 会为运行过的每个标的写入一个目录，因此目录列表就是可用数据清单；本 Notebook 只能
# 读取其中实际存在的目录。


# %%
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

print(f"Data directory: {display_path(ORDER_BOOK_DIR)}")
print(
    f"Available symbols: {AVAILABLE_SYMBOLS if AVAILABLE_SYMBOLS else 'None (run notebook 02 first)'}"
)


# %% [markdown]
# <a id="1-load-reconstructed-lob-data"></a>
#
# ## 1. 加载重建后的 LOB 数据
#
# LOB 快照由 `02_itch_lob_reconstruction.py` 生成，并保存在
# `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/`。每个标的都有自己的目录，其中包含快照和订单级数据。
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
# <a id="2-spread-dynamics-intraday-patterns"></a>
#
# ## 2. 价差动态：日内模式
#
# 价差是最高买价与最低卖价之间的距离，也就是买入后立即卖出的成本。以美元表示的价差无法在不同股票间直接比较，
# 因此这里将其换算为基点，以中间价的万分之一为单位；这样，3 美元股票上的 1 美分价差和 300 美元股票上的 1 美分价差才会
# 呈现出不同含义。
#
# 价差常被描述为在交易时段内呈 U 形：开盘时，市场仍在消化隔夜信息，价差较宽；日间逐渐收窄；临近收盘时，随着
# 头寸平仓又会变宽。下图只展示一个标的的一个交易日，用于说明这种形态，并不能作为证明。第 8 章会据此构造日内时段
# 特征。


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
# Polars 返回微秒时间戳，而 pandas 重采样和绘图需要纳秒，因此这里显式转换单位，而不依赖推断。
            spread_pd["timestamp"] = spread_pd["timestamp"].astype("datetime64[ns]")
            spread_pd = spread_pd.set_index("timestamp")

        # 重采样为 1 分钟频率，降低图形噪声。
        if "spread_bps" in spread_pd.columns:
            spread_1m = spread_pd["spread_bps"].resample("1min").mean()
            mid_1m = spread_pd["mid_price"].resample("1min").last()
    else:
        print(f"Not enough valid spread data for {SPREAD_SYMBOL}")

# %%
ALT_SPREAD_DYNAMICS = "Two stacked line charts sharing a clock-time axis across one trading session. The upper panel plots the mid price as a single line. The lower panel plots the bid-ask spread in basis points as a thin noisy line with a heavier five-minute rolling mean over it, both on the same axis."

if spread_1m is not None and mid_1m is not None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    mid_clean = mid_1m.dropna()
    axes[0].plot(mid_clean.index, mid_clean.values, color=COLORS["blue"], linewidth=1)
    axes[0].set_title(f"{SPREAD_SYMBOL} mid price, one-minute samples")
    axes[0].set_ylabel("Price ($)")
    axes[0].grid(True, alpha=0.3)

    spread_clean = spread_1m.dropna()
    axes[1].plot(
        spread_clean.index,
        spread_clean.values,
        color=COLORS["slate"],
        linewidth=1,
        alpha=0.7,
        label="Spread",
    )
    if len(spread_clean) > 5:
        rolling_mean = spread_clean.rolling(window=5, min_periods=1).mean()
        axes[1].plot(
            rolling_mean.index,
            rolling_mean.values,
            color=COLORS["amber"],
            linewidth=2,
            label="5-minute rolling mean",
        )

    axes[1].set_title(f"{SPREAD_SYMBOL} bid-ask spread in basis points")
    axes[1].set_ylabel("Spread (bps)")
    axes[1].set_xlabel("Time (US/Eastern)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate()

    show_with_alt(fig, ALT_SPREAD_DYNAMICS)

    print(f"Spread for {SPREAD_SYMBOL} on {TRADING_DATE}:")
    print(f"  Mean:   {spread_clean.mean():.2f} bps")
    print(f"  Median: {spread_clean.median():.2f} bps")

# %% [markdown]
# <a id="3-top-of-book-evolution"></a>
#
# ## 3. 最优档变化
#
# 上图展示最优档交易成本；本图展示最优档的价格位置及其挂单量。每分钟绘制一个买盘点和一个卖盘点，纵坐标是对应
# 一侧的价格，颜色深浅按挂单股数的对数编码，颜色越深表示深度越大。中间价以折线显示在图中。
#
# 颜色使用对数尺度很重要：一个交易时段内最优档深度可能跨越几个数量级；若使用线性颜色尺度，除最繁忙的少数几分钟
# 外，其余时刻将难以区分。
#
# 这些快照只包含订单簿最优档。`08_databento_lob_reconstruction` 会对买卖双方的多个价位重建同类图表。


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
# <a id="build-depth-scatter-data"></a>
#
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
    pdf = lob_df.to_pandas()
    pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
    pdf = pdf.set_index("timestamp")

# ITCH 快照将最优买卖价命名为 best_bid/best_ask；重采样器使用 level-0 字段名，因此这里为其设置别名。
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
DEPTH_SYMBOL = list(lob_data.keys())[0] if lob_data else None
mid_prices = None
bid_scatter = None
ask_scatter = None

if lob_data and DEPTH_SYMBOL:
    depth_lob = lob_data[DEPTH_SYMBOL]

# 这些快照的买卖双方各只有一个价位，因此绘图时 `n_levels=1`。
    mid_prices, bid_scatter, ask_scatter = build_depth_scatter_data(
        depth_lob, n_levels=1, resample_freq="1min"
    )

# %%
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    fig, ax = plt.subplots(figsize=(14, 7))

# 绘图前将两个序列都转换为纳秒：重采样索引仍保留 Polars 的微秒单位，而由字典构造的数据框默认使用纳秒。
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

    ax.set_title(f"{DEPTH_SYMBOL} best bid and ask with resting depth, {TRADING_DATE}")
    ax.grid(True, alpha=0.3)

    show_with_alt(
        fig,
        "A scatter chart over one trading session. Blue points trace the best bid and red points the best ask, one of each per minute, positioned at that side's price and shaded by the logarithm of the shares resting there, so darker points carry more depth. A black line runs between the two bands showing the mid price. The horizontal axis is labelled in clock time and the vertical axis in dollars.",
    )
else:
    print(
        "Not enough snapshots for the depth figure; reconstruct a fuller session in "
        "02_itch_lob_reconstruction."
    )

# %%
# 汇总统计。
if (
    mid_prices is not None
    and len(mid_prices) > 10
    and bid_scatter is not None
    and not bid_scatter.empty
):
    print(f"Top of book for {DEPTH_SYMBOL}:")
    print(f"  Session covered: {mid_prices.index.min()} to {mid_prices.index.max()}")
    print(f"  Mid price range: ${mid_prices.min():.2f} to ${mid_prices.max():.2f}")
    print(f"  Bid points drawn: {len(bid_scatter):,}")
    print(f"  Ask points drawn: {len(ask_scatter):,}")
    if not bid_scatter.empty:
        print(f"  Mean bid depth: {bid_scatter['depth'].mean():,.0f} shares")
    if not ask_scatter.empty:
        print(f"  Mean ask depth: {ask_scatter['depth'].mean():,.0f} shares")

# %% [markdown]
# <a id="4-order-flow-imbalance-built-from-raw-messages"></a>
#
# ## 4. 基于原始消息计算订单流不平衡
#
# 深度表示当前有多少挂单；订单流不平衡表示挂单朝哪个方向变化。在每个时间桶内，统计买盘新增股数并减去买盘移除股数，
# 对卖盘执行相同计算，再取两者之差：
#
# $$\text{OFI} = (\text{bid adds} - \text{bid removes}) - (\text{ask adds} - \text{ask removes})$$
#
# 正值表示买盘相较卖盘有所扩大，是买入压力的体现；负值则相反。
#
# **此处计算所包含的消息。** 新增订单来自 `A` 和 `F`，移除订单来自 `D`、`X`、`E` 和 `C`。这里不读取 `U`
# 替换消息，因此订单从一个价位移到另一个价位时不会计入这项计算。这是为了手动构造该指标而采用的有意简化：
# `02_itch_lob_reconstruction` 会在重建循环中计算不平衡，并处理替换消息；第 5 节使用的是该结果。两种结果不会精确到
# 股数完全一致，报告截面结果的章节会说明使用的是哪一种。

# %% [markdown]
# <a id="build-the-order-registry"></a>
#
# ### 构建订单登记表
#
# 移除消息指定的是订单，而不是买卖方向。因此第一步要根据新增消息建立登记表，记录当天创建的每笔订单编号、买卖方向、
# 数量和创建时的价格。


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
# <a id="load-the-removals"></a>
#
# ### 加载移除事件
#
# 四种消息类型会从订单簿中移除股数：`D` 删除订单剩余部分，`X` 撤销订单的一部分，`E` 和 `C` 则执行订单。`C`
# 还包含 `E` 没有的成交价格和 printable 标记，但两者都不会改变 `executed_shares`，因此它们从订单簿移除的股数相同；
# 若遗漏 `C`，就会低估成交量。
#
# `D` 不携带股数，因为它会移除订单的全部剩余部分：删除股数等于最初新增的股数减去此前的撤单和成交股数。若删除时
# 扣除整个原始数量，就会把部分成交订单重复计算两次：一次计入已成交部分，一次又计入剩余部分。


# %%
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

# 带价格的执行消息（C）：从订单簿移除相同股数，但单独记录成交价。
    c_path = messages_dir / "C"
    if c_path.exists():
        c_df = (
            pl.scan_parquet(c_path / "*.parquet")
            .filter(pl.col("order_reference_number").is_in(order_refs))
            .select(["timestamp", "order_reference_number", "executed_shares"])
            .collect()
        )
        if len(c_df) > 0:
            c_df = c_df.rename({"executed_shares": "shares_removed"})
            c_df = c_df.with_columns(pl.lit("execute").alias("event_type"))
            removals.append(c_df)

    if not removals:
        return pl.DataFrame()
    return pl.concat(removals, how="diagonal")


# %% [markdown]
# <a id="aggregate-into-buckets"></a>
#
# ### 按时间桶聚合
#
# 在每个时间桶内分别汇总买卖两侧的新增量和移除量，每侧各占一列，再将四列合并计算不平衡。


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
# <a id="enrich-removals-with-registry-data"></a>
#
# ### 使用登记表补全移除事件
# 将订单移除事件与登记表连接，补出每次移除事件的买卖方向和股数。


# %%
def _enrich_removals(removals: pl.DataFrame, registry: pl.DataFrame) -> pl.DataFrame:
    """将移除事件与登记表连接，并按仍在订单簿中的股数计算每笔删除。"""
    removals = removals.join(
        registry.select(["order_reference_number", "side", "shares"]),
        on="order_reference_number",
        how="left",
    )
    if "shares_removed" not in removals.columns:
        removals = removals.with_columns(pl.lit(None, dtype=pl.Int64).alias("shares_removed"))

# 该订单此前已被撤单和成交移除的股数。若删除消息与部分成交时间戳相同，删除必须排在部分成交之后；Polars 不保证
# 相同排序键的输入顺序，因此这里显式将删除消息排在最后。
    sized = pl.col("shares_removed").fill_null(0).cast(pl.Int64)
    removals = removals.sort(
        ["order_reference_number", "timestamp", (pl.col("event_type") == "delete")]
    ).with_columns((sized.cum_sum() - sized).over("order_reference_number").alias("removed_before"))
    return removals.with_columns(
        pl.when(pl.col("shares_removed").is_null())
        .then((pl.col("shares").cast(pl.Int64) - pl.col("removed_before")).clip(lower_bound=0))
        .otherwise(pl.col("shares_removed").cast(pl.Int64))
        .alias("shares_removed")
    ).drop("removed_before")


# %% [markdown]
# <a id="compute-order-flow-imbalance"></a>
#
# ### 计算订单流不平衡
# 按指定频率聚合订单簿变化，得到方向性不平衡指标。


# %%
def compute_ofi(messages_dir: Path, symbol: str, freq: str) -> pl.DataFrame:
    """根据原始 ITCH 消息计算订单流不平衡。

    参数：
        messages_dir：已解析的 ITCH 消息存储目录，每种消息类型一个子目录。
        symbol：要计算订单流不平衡的股票。
        freq：时间桶宽度，格式为 Polars duration 字符串。调用方传入 `BUCKET_FREQ`，使单股分析和截面分析使用相同的
            时间间隔。
    """
# 构建订单登记表。
    registry = load_order_registry(messages_dir, symbol)
    if registry.is_empty():
        return pl.DataFrame()

    print(f"  {symbol}: {len(registry):,} orders")

    # 将移除事件连接到登记表，以补出买卖方向。
    removals = load_order_removals(messages_dir, set(registry["order_reference_number"].to_list()))

    if not removals.is_empty():
        removals = _enrich_removals(removals, registry)
        print(f"  {symbol}: {len(removals):,} removals")

    # 按时间桶聚合新增量与移除量。
    add_pivot = _pivot_by_side(registry, freq, "shares", "bid_adds", "ask_adds")
# 空结果也必须为时间桶列指定类型。`pl.DataFrame({"bucket": []})` 会将其设为 Null；此时再与 datetime 键连接，就会
# 因模式不匹配而失败，而不是像“该交易时段没有移除事件”时应有的那样原样返回新增订单。
    rem_pivot = (
        _pivot_by_side(removals, freq, "shares_removed", "bid_removes", "ask_removes")
        if not removals.is_empty()
        else pl.DataFrame(schema={"bucket": add_pivot.schema["bucket"]})
    )

# 一个时间桶可能只有新增事件、没有移除事件，也可能只有移除事件、没有新增事件，因此连接时会保留两侧，并合并键值，
# 而不是丢弃任意一侧的数据。
    ofi_df = add_pivot.join(rem_pivot, on="bucket", how="full", coalesce=True).fill_null(0)

    for col in ["bid_adds", "ask_adds", "bid_removes", "ask_removes"]:
        if col not in ofi_df.columns:
            ofi_df = ofi_df.with_columns(pl.lit(0).alias(col))

# 股数以无符号整数读入，而不平衡指标是有符号数值。相减前必须先转换类型：在 UInt32 中计算 100 - 200 会溢出为
# 4,294,967,196。
    ofi_df = ofi_df.with_columns(
        (
            (pl.col("bid_adds").cast(pl.Int64) - pl.col("bid_removes").cast(pl.Int64))
            - (pl.col("ask_adds").cast(pl.Int64) - pl.col("ask_removes").cast(pl.Int64))
        ).alias("ofi")
    ).sort("bucket")

    return ofi_df


# %% [markdown]
# <a id="imbalance-against-the-next-buckets-return"></a>
#
# ### 订单流不平衡与下一时间桶的收益率
#
# 将时间桶与每个桶结束时的中间价对齐，计算随后一个时间桶的收益率并求相关性。收益率向前移一个时间桶，使每个不平衡
# 值都与其*之后*发生的变化匹配；只有这种对齐方式才可能用于预测，而非衡量同时发生的变化。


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
    ofi_df = compute_ofi(MESSAGES_DIR, OFI_SYMBOL, freq=BUCKET_FREQ)

    if not ofi_df.is_empty() and OFI_SYMBOL in lob_data:
        lob_df = lob_data[OFI_SYMBOL]

        if "mid_price" in lob_df.columns:
            # 构建价格时间桶。
            prices = (
                lob_df.with_columns(pl.col("timestamp").dt.truncate(BUCKET_FREQ).alias("bucket"))
                .group_by("bucket")
                .agg(pl.col("mid_price").last())
            )

            # 统一 datetime 单位后执行连接。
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
                print(
                    f"Only {len(valid)} buckets survived the return filter; a correlation "
                    f"needs more than that to mean anything."
                )
else:
    print("No parsed ITCH messages found. Run 01_itch_parser first.")

# %%
# 可视化 OFI 与收益率的关系。
if ofi_arr is not None and ret_arr is not None:
    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 面板 1：OFI 时序，原始值采用 symlog 坐标。
    ofi_scaled = ofi_arr / 1000  # 以千股为显示单位。
    axes[0].bar(range(len(ofi_arr)), ofi_scaled, color=COLORS["slate"], alpha=0.7)
    axes[0].axhline(0, color="black", lw=0.5)
    axes[0].set_xlabel(f"Time bucket ({BUCKET_FREQ})")
    axes[0].set_ylabel("OFI (thousands of shares)")
    axes[0].set_title(f"Imbalance per {BUCKET_FREQ} bucket")
    axes[0].set_yscale("symlog", linthresh=1)  # 带符号数据的对数尺度。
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
    axes[1].set_ylabel("Next-bucket return (bps)")
    axes[1].set_title("Next-bucket return against order-flow imbalance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Order-flow imbalance and next-bucket return over {BUCKET_FREQ}, {OFI_SYMBOL}",
        fontsize=12,
    )

    show_with_alt(
        fig,
        f"Two panels side by side. The left is a bar chart of order-flow imbalance per {BUCKET_FREQ} bucket "
        "against bucket number, on a symmetric logarithmic vertical scale with a line at zero, so bars run "
        "both above and below. The right is a scatter of the next bucket's return in basis points against the "
        "signed log of the same imbalance, with a straight fitted trend line through it and reference lines "
        "at zero on both axes.",
    )

    print(f"Order-flow imbalance for {OFI_SYMBOL}, {BUCKET_FREQ} buckets:")
    print(f"  Buckets: {len(ofi_arr)}")
    print(f"  Correlation with next-bucket return, raw imbalance: {corr_raw:.4f}")
    print(f"  Correlation with next-bucket return, signed log:    {corr_log:.4f}")
    print(f"  Imbalance range: {ofi_arr.min():,.0f} to {ofi_arr.max():,.0f} shares")


# %% [markdown]
# <a id="5-the-same-measurement-across-fifty-stocks"></a>
#
# ## 5. 在 50 只股票上执行同一测量
#
# 单只股票的相关性只是一个数值，无法判断订单流是否包含信息，还是这只股票恰好处于趋势中。截面分析可以帮助区分：
# 对 50 只股票执行同一测量，观察相关系数的分布，而不是只看其中某一个值。
#
# 这里使用的是订单簿重建过程按秒计算的订单流不平衡，再将其汇总到 1 分钟时间桶；并非第 4 节手动计算的版本，后者
# 忽略了替换消息。
#
# 只有贡献了至少 `MIN_BUCKETS` 个时间桶的标的才会出现在图中，因此点数最多为 50。单元会打印本次实际点数，读者无需
# 手动数图上的点。
#
# 这 50 只股票是预先固定的，而非运行时动态发现，因此每次运行都会绘制同一截面。它们按每日消息数分为五层，每层选十只；
# 若截面只包含交易活跃的股票，回答的问题就会更狭窄。若要重建其他标的，可运行 `02_itch_lob_reconstruction`，并将
# `ITCH_SYMBOL` 设为对应标的。


# %% [markdown]
# <a id="one-stocks-correlation"></a>
#
# ### 单只股票的相关性
#
# 将每秒订单流不平衡汇总到 `BUCKET_FREQ` 时间桶，取每个时间桶结束时的中间价，再计算该桶不平衡与下一桶收益率的
# 相关性。这里使用带符号对数变换：保留正负方向，同时压缩数值幅度；否则，少数数值极大的时间桶就会主导 Pearson
# 相关性。


# %%
def compute_ofi_correlation(lob_df: pl.DataFrame, symbol: str) -> dict | None:
    """计算分桶后的订单流不平衡与下一时间桶收益率之间的相关性。

    参数：
        lob_df：包含 `ofi` 和 `mid_price` 的 LOB 快照。
        symbol：用于报告的股票代码。

    返回：
        包含股票代码、时间桶数量、相关性和不平衡指标离散度的字典；若该股票贡献的时间桶少于 MIN_BUCKETS，则返回 None。
    """
    if "ofi" not in lob_df.columns:
        print(f"  {symbol}: snapshots carry no ofi column")
        return None

    # 聚合为 1 分钟时间桶。
    df = (
        lob_df.with_columns(pl.col("timestamp").dt.truncate(BUCKET_FREQ).alias("bucket"))
        .group_by("bucket")
        .agg(
            pl.col("ofi").sum().alias("ofi_bucket"),
            pl.col("mid_price").last().alias("mid_price"),
        )
        .sort("bucket")
    )

    # 计算下一分钟收益率。
    df = df.with_columns(
        (pl.col("mid_price").pct_change().shift(-1) * 10000).alias("next_return_bps")
    )

# 筛选有效观测。
    valid = df.filter(pl.col("ofi_bucket").is_not_null() & pl.col("next_return_bps").is_finite())

    if len(valid) < MIN_BUCKETS:
        return None

    ofi_arr = valid["ofi_bucket"].to_numpy()
    returns = valid["next_return_bps"].to_numpy()

    ofi_log = np.sign(ofi_arr) * np.log1p(np.abs(ofi_arr))
    correlation = np.corrcoef(ofi_log, returns)[0, 1]

    return {
        "symbol": symbol,
        "buckets": len(valid),
        "corr": correlation,
        "ofi_std": float(np.std(ofi_arr)),
    }


# %% [markdown]
# <a id="how-active-each-stock-was"></a>
#
# ### 各股票的交易活跃度
#
# 一只股票全天收到的新增订单消息数，是衡量其报价活跃度最直接的指标，也是截面图的横轴变量。


# %%
def load_order_counts() -> dict[str, int]:
    """统计每只股票的新增订单消息数，将 A 和 F 合并计算。

    F 是携带市场参与者标识符的 Add Order，因此和 A 一样会创建订单编号。F 占当天全部新增订单的 1%，但对部分报价
    稀疏的股票而言，占比可达三分之一；上方的 `load_order_registry` 会同时读取两种消息。
    """
# 按消息类型分别扫描，而不是一次传入所有文件：F 含有 A 不含的 `attribution` 列，合并扫描两者会因模式不匹配而报错。
    counts: dict[str, int] = {}
    for msg_type in ("A", "F"):
        files = list((MESSAGES_DIR / msg_type).glob("*.parquet"))
        if not files:
            continue
        by_stock = pl.scan_parquet(files).select("stock").group_by("stock").len().collect()
        for row in by_stock.iter_rows(named=True):
            counts[row["stock"]] = counts.get(row["stock"], 0) + row["len"]
    return counts


# %% [markdown]
# <a id="the-cross-section"></a>
#
# ### 股票截面
#
# 对每个已有订单簿的标的执行单股测量，附上其每日订单数，并剔除报价过少、无法可靠估计的标的。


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
# <a id="reading-the-cross-section"></a>
#
# ### 解读股票截面
#
# 每个点代表一只股票：横轴是当天收到的订单数，纵轴是订单流不平衡与收益率之间的相关性。横轴采用对数尺度，因为截面
# 中各股票的每日订单数跨越数个数量级。应关注各点围绕零的分布范围，以及该范围是否会随交易活跃度上升而收窄。


# %%
def plot_ofi_vs_returns(results: list[dict], ax=None):
    """绘制每只股票的每日订单数与不平衡指标收益率相关性之间的散点图。

    参数：
        results：每只股票对应一个字典，包含 `symbol`、`order_count` 和 `corr`。
        ax：可选坐标轴；若为 None，则创建新图。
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

# 负值用蓝色、正值用红色，颜色尺度以零为中心，并根据实际观测到的最大相关性范围设置，因此中性色始终对应零。
    color_bound = float(np.max(np.abs(corrs))) if len(corrs) else 1.0
    scatter = ax.scatter(
        order_counts,
        corrs,
        s=150,
        c=corrs,
        cmap="coolwarm",
        vmin=-color_bound,
        vmax=color_bound,
        edgecolor="black",
        linewidth=1.5,
    )

    # 标注各股票代码。
    for sym, oc, c in zip(symbols, order_counts, corrs, strict=False):
        ax.annotate(
            sym, (oc, c), textcoords="offset points", xytext=(8, 5), fontsize=9, fontweight="bold"
        )

    ax.set_xscale("log")
    ax.set_xlabel("Add messages received that day (log scale)", fontsize=12)
    ax.set_ylabel("Correlation, imbalance to next-bucket return", fontsize=12)
    ax.set_title("Imbalance-return correlation by trading activity")
    ax.axhline(0, color="gray", linestyle="-", alpha=0.5, linewidth=1.5)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax, label="Correlation")
    cbar.ax.axhline(0, color="gray", linewidth=1)
    return fig


# %% [markdown]
# 下方五个分层根据当天股票的新增订单消息数抽取，每层选十只，随后固定下来。固定样本才能让图表可复现；若每次运行都
# 重新抽取截面，图表就会因为与订单流无关的原因而变化。

# %%
HIGH_AND_MID_ACTIVITY = [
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

LOW_ACTIVITY = [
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

CROSS_SECTION_SYMBOLS = HIGH_AND_MID_ACTIVITY + LOW_ACTIVITY

# %%
cross_section_data = {
    sym: lob_data[sym]
    for sym in CROSS_SECTION_SYMBOLS
    if sym in lob_data and "ofi" in lob_data[sym].columns
}
print(
    f"Cross-section: {len(cross_section_data)} of {len(CROSS_SECTION_SYMBOLS)} symbols have "
    f"a reconstructed book with imbalance"
)

cross_section_results = analyze_all_stocks_ofi(cross_section_data)
print(
    f"Of those, {len(cross_section_results)} contributed at least {MIN_BUCKETS} buckets "
    f"and carry a correlation"
)

if len(cross_section_results) >= 3:
# 书中的绘图脚本会根据已保存的股票截面重新生成此图，而不会重新运行本章的 ITCH 数据流程。
    results_df = pl.DataFrame(
        [
            {
                "symbol": r["symbol"],
                "order_count": r.get("order_count", 0),
                "corr": r["corr"],
                "buckets": r.get("buckets", 0),
            }
            for r in cross_section_results
        ]
    )
    results_path = OUTPUT_DIR / "ofi_correlation_cross_section.parquet"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.write_parquet(results_path)
    print(f"Saved cross-section to {display_path(results_path)}")

    print(f"Cross-section: {len(cross_section_results)} NASDAQ stocks")
    fig = plot_ofi_vs_returns(cross_section_results)
    show_with_alt(
        fig,
        "A scatter chart with one labelled point per stock. The horizontal axis is the number of add messages the stock received that day, on a logarithmic scale spanning several orders of magnitude; the vertical axis is that stock's correlation between bucketed order-flow imbalance and the next bucket's return, with a horizontal line at zero. Points are shaded blue through red by the same correlation, on a scale centred on zero, and a colour bar to the right gives the mapping.",
    )
else:
    print(
        f"Only {len(cross_section_results)} symbol(s) cleared the bucket threshold; the "
        f"cross-section needs at least three. Run 02_itch_lob_reconstruction for more "
        f"symbols with ITCH_SYMBOL."
    )

# %% [markdown]
# 将股票截面整理成表格，按相关性从最高的正值排到最低的负值，并在表格下方给出整个样本的分布范围。

# %%
cross_section_table = pl.DataFrame(
    [
        {
            "symbol": r["symbol"],
            "add_messages": r.get("order_count", 0),
            "buckets": r.get("buckets", 0),
            "correlation": r["corr"],
        }
        for r in cross_section_results
    ]
)
cross_section_table

# %%
if len(cross_section_results) >= 3:
    corrs = np.array([r["corr"] for r in cross_section_results])
    print(f"Correlations across {len(corrs)} stocks:")
    print(f"  Range:              {corrs.min():.3f} to {corrs.max():.3f}")
    print(f"  Mean:               {corrs.mean():.3f}")
    print(f"  Standard deviation: {corrs.std():.3f}")
    print(f"  Positive:           {(corrs > 0).sum()} of {len(corrs)}")

# %% [markdown]
# <a id="6-summary-statistics"></a>
#
# ## 6. 汇总统计
#
# 计算本节分析的 LOB 数据的汇总指标。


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
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **价差用基点表示，不要用美元。** 美元价差混合了交易成本和价格水平，因此无法跨股票比较，也无法比较价格发生变化
#    前后的价差。
# 2. **先压缩数据，再计算相关性。** 分桶后的订单流呈厚尾分布，直接对原始值计算 Pearson 相关性会被少数几个大桶主导。
#    带符号对数变换保留方向并压缩幅度。本 Notebook 会同时报告变换前后的结果，两者差距体现了变换的影响。
# 3. **单只股票无法回答的问题，可以通过截面观察。** 单个相关系数缺少参照；股票截面提供了一个分布，而应解读的是该
#    分布的离散程度。
# 4. **说明使用的是哪种不平衡指标。** 本章使用两种指标：一种手动根据新增和移除消息计算，会忽略替换消息；另一种在
#    订单簿重建过程中计算，会处理替换消息。同名指标的计算口径不同，因此每个章节都会标明其来源。
# 5. **固定截面样本，保证图表可复现。** 若在运行时动态发现股票，图表就会因与研究问题无关的原因发生变化。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所和一个交易日。这里的所有数据都是单个时段中路由至 NASDAQ 的活动，因此不能据此推断其他时段或
#   其他场所的情况。
# - 相关性与生成它的数据来自同一时段：没有数据拆分、留出集或任何保留数据。结果描述的是当天，并不预测其他交易日。
# - 报价稀疏的股票会因未达到时间桶阈值而被排除，因此截面只包含报价数量足以测量的股票。
# - 订单簿只包含最优档，因此这里的深度指最优报价处的深度。
#
# <a id="bridge-to-later-chapters"></a>
#
# ### 与后续章节的联系
#
# | 章节 | 相关内容 |
# |------|----------|
# | **第 6 章** | 根据极端订单流和价差设定条件的订单流策略 |
# | **第 8 章** | 特征工程：价差、不平衡指标和日内时段 |
# | **第 9 章** | 评估微观结构信号的衰减 |
# | **第 19 章** | 使用流动性建立价格冲击模型 |
#
# ---
#
# <a id="reference"></a>
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)

# %%
