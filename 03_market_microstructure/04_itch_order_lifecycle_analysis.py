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
# <a id="order-lifecycle-analysis-from-submission-to-cancellation-or-execution"></a>
#
# # 订单生命周期分析：从提交到撤单或成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 追踪每笔 NASDAQ 限价订单从提交到首个终止事件（删除、部分撤单或替换），以及到首次
# 成交的时间，并统计 ITCH 样本中的撤单率、成交率及相应分布。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 根据 ITCH 的新增（`A`/`F`）、删除（`D`）、部分撤单（`X`）、替换（`U`）和成交（`E`/`C`）消息重建订单生命周期；
# - 统计订单最终撤单和成交的频率，并说明为什么两种比率相加不等于 1；
# - 以同时展示微秒和小时的尺度，测量订单在不同结果发生前存续了多久；
# - 区分样本结束时仍在簿上的订单，与已经成交后又被删除的订单，避免重复计入两种结果。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# 第 §3.3 节“从原始消息到限价订单簿”中有关撤单率、撤单耗时和成交耗时的实证结果。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 已解析的 ITCH 消息 Parquet，位于 `data/equities/market/microstructure/nasdaq_itch/messages/`
#   （由 `01_itch_parser` 或 Rust 解析器生成）；
# - 最后一节会读取 `05_itch_trading_activity` 写出的增强版 `E` 和 `C` 消息 Parquet。若要运行最后一节，请先运行该
#   Notebook；此前各节只需已解析的消息。
#
# ---

# %% [markdown]
# <a id="what-an-orders-life-story-is-good-for"></a>
#
# ## 订单生命周期能说明什么
#
# 订单簿展示每个价位上的挂单数量，却不显示订单会在那里停留多久；而存续时间决定其他参与者是否来得及与之成交。
# 一笔订单即使在簿上出现，只要在一毫秒内就被撤回，反应较慢的参与者就无法利用这部分流动性。
#
# 从订单生命周期可以直接回答四个问题：
#
# | 问题 | 生命周期分析可以回答什么 |
# |------|--------------------------|
# | 我的被动订单会成交吗？ | 按订单规模和买卖方向统计最终成交的订单占比 |
# | 报价需要多久更新一次？ | 订单存续时间的分布 |
# | 订单流是否包含信息？ | 最终成交的订单此前挂在簿上的时间是更长还是更短 |
# | 跨越价差成交需要付出什么成本？ | 订单到达时仍挂在簿上的展示数量 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""追踪限价订单从提交到撤单或成交的生命周期。"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
from itch_message_specs import MESSAGE_SPECS
from matplotlib.ticker import FuncFormatter

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `SYMBOL` 用于选择要逐笔跟踪订单的股票。一个交易日的全场消息有数亿条，而一个活跃标的也有数百万条，因此逐笔分析
# 只针对一个标的；最后一节则只读取每条消息中的两列，将分析范围扩展回整个交易日。
#
# `MAX_ORDERS` 限制按标的筛选后读取的行数。`None` 表示读取全部行，仓库记录的运行采用这一设置。较小的上限可以在
# 使用相同代码路径的情况下快速完成首次试跑。

# %% tags=["parameters"]
SYMBOL = "AAPL"
MAX_ORDERS = None

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "order_lifecycle"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Input directory (messages):  {display_path(MESSAGE_DIR)}")
print(f"Output directory (analysis): {display_path(OUTPUT_DIR)}")
print(f"Symbol under analysis: {SYMBOL}")

# %%
if not MESSAGE_DIR.exists():
    print(f"Message directory not found: {display_path(MESSAGE_DIR)}")
    print("Run 01_itch_parser first to parse ITCH data.")
    available = []
else:
    available = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
    print(f"\nAvailable message types: {available}")

# 检查是否存在可分析的消息数据。
HAS_MESSAGE_DATA = len(available) > 0

if not HAS_MESSAGE_DATA:
    raise RuntimeError(
        "No parsed ITCH message data found.\n"
        "This notebook requires output from 01_itch_parser (full parse ~60min).\n"
        f"Expected directory: {MESSAGE_DIR}"
    )

# D、X、E、C 和 U 消息不包含股票代码，只有 R（Stock Directory）消息分配的数字 stock_locate，
# 因此必须先将股票代码解析为该编号。
r_dir = MESSAGE_DIR / "R"
if r_dir.exists():
    stock_directory = pl.scan_parquet(r_dir).collect()
    symbol_match = stock_directory.filter(pl.col("stock") == SYMBOL)
    if len(symbol_match) > 0:
        STOCK_LOCATE = symbol_match["stock_locate"][0]
        print(f"\nAnalyzing symbol: {SYMBOL} (stock_locate={STOCK_LOCATE})")
    else:
        raise ValueError(f"Symbol {SYMBOL} not found in R messages")
else:
    raise RuntimeError("R (Stock Directory) messages not found")


# %% [markdown]
# <a id="loading-one-symbols-messages"></a>
#
# ## 加载单个标的的消息
#
# 以下函数用于从 Parquet 文件加载不同消息类型。


# %%
def _load_filtered_df(msg_dir, symbol, stock_locate, columns, limit):
    """扫描 Parquet，按 symbol/stock_locate 筛选并选择列，最后执行 collect。"""
    lf = pl.scan_parquet(msg_dir / "*.parquet")
    schema = lf.collect_schema()

    # 在 collect 前筛选，使筛选条件下推到 Parquet 扫描阶段，只读取匹配的 row group。
    if "stock" in schema and symbol:
        lf = lf.filter(pl.col("stock") == symbol)
    elif "stock_locate" in schema and stock_locate is not None:
        lf = lf.filter(pl.col("stock_locate") == stock_locate)

    if columns:
        # 只选择实际存在的列。
        available_cols = schema.names()
        valid_cols = [c for c in columns if c in available_cols]
        if valid_cols:
            lf = lf.select(valid_cols)

    # 按标的筛选后再应用行数上限。
    if limit:
        lf = lf.head(limit)

    return lf.collect()


# %% [markdown]
# <a id="post-process-message-dataframe"></a>
#
# ### 后处理消息 DataFrame
# 加载后校验时间戳 dtype，并规范化 ITCH price4 格式。


# %%
def _postprocess_message_df(df, msg_type):
    """校验时间戳 dtype，并规范化 ITCH price4 格式。"""
    # 校验时间戳 dtype，保证持续时间计算正确。
    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if not isinstance(ts_dtype, pl.Datetime):
            # 若时间戳为午夜以来的纳秒整数，则转换为 duration。
            if ts_dtype in (pl.Int64, pl.UInt64, pl.Int32, pl.UInt32):
                df = df.with_columns(
                    pl.duration(nanoseconds=pl.col("timestamp")).alias("timestamp")
                )
                print(
                    f"  Warning: {msg_type} timestamps converted from integer (assumed nanoseconds)"
                )

    # 将 ITCH price4 格式除以 10000；ITCH 价格整数隐含 4 位小数。
    price_cols = ["price", "execution_price"]
    for col in price_cols:
        if col in df.columns:
            # 启发式判断：价格中位数大于 10000 时，视为尚未规范化。
            median_price = df.select(pl.col(col).median()).item()
            if median_price is not None and median_price > 10000:
                df = df.with_columns((pl.col(col) / 10000).alias(col))

    return df


# %% [markdown]
# <a id="load-message-type"></a>
#
# ### 加载指定消息类型
# 加载一类 ITCH 消息，可选按标的筛选并选择列。


# %%
def load_message_type(
    msg_type: str,
    columns: list | None = None,
    limit: int | None = None,
    symbol: str | None = None,
    stock_locate: int | None = None,
) -> pl.DataFrame:
    """使用 Polars 从 Parquet 文件加载指定消息类型。

    参数：
        msg_type：消息类型代码，例如 A、D、E。
        columns：可选的目标列列表。
        limit：可选的行数上限，适用于大文件测试。
        symbol：按股票代码筛选，适用于含 `stock` 列的 A、F、P、R 消息。
        stock_locate：按 `stock_locate` ID 筛选，适用于 D、E、X、C、U 消息。

    返回：
        包含指定列的 DataFrame，时间戳已校验为 Datetime 类型。消息目录不存在时返回
        空 DataFrame。

    说明：
        不同 ITCH 消息类型的列不同：
        - A、F、P、R 含 `stock` 列，应按 symbol 筛选；
        - D、E、X、C、U 只有 `stock_locate`，应按该 ID 筛选。
        始终先执行相应筛选，避免加载全市场数据。
    """
    msg_dir = MESSAGE_DIR / msg_type
    if not msg_dir.exists():
        return pl.DataFrame()

    # 未指定时使用 `MAX_ORDERS` 作为默认上限。
    if limit is None:
        limit = MAX_ORDERS

    # 未指定时使用全局 symbol/stock_locate。
    if symbol is None:
        symbol = SYMBOL
    if stock_locate is None:
        stock_locate = STOCK_LOCATE

    try:
        df = _load_filtered_df(msg_dir, symbol, stock_locate, columns, limit)
        return _postprocess_message_df(df, msg_type)
    except Exception as e:
        print(f"Error loading {msg_type}: {e}")
        return pl.DataFrame()


# %% [markdown]
# <a id="count-messages-by-type"></a>
#
# ### 按类型统计消息数量
#
# 汇总全部 Parquet 分区中的消息数量。


# %%
def count_messages() -> dict[str, int]:
    """统计每种 ITCH 消息类型的行数。

    解析器会为每种消息类型写入一个目录，其他 Notebook 会在旁边写入派生数据目录，
    因此这里只统计 ITCH 规范定义的单字母消息类型。
    """
    counts = {}
    for path in MESSAGE_DIR.iterdir():
        if not path.is_dir() or path.name not in MESSAGE_SPECS:
            continue
        try:
            dset = ds.dataset(path.as_posix(), format="parquet")
            counts[path.name] = sum(f.metadata.num_rows for f in dset.get_fragments())
        except (OSError, ValueError):
            continue
    return counts


# %% [markdown]
# <a id="1-what-the-day-is-made-of"></a>
#
# ## 1. 交易日中的消息构成
#
# 跟踪单笔订单之前，先了解当天的消息构成。各类型消息数量跨越多个数量级：新增和删除消息很多，而时段事件只有少数；
# 因此纵轴采用对数尺度。若使用线性尺度，图中只会看见两根柱，其余 17 根几乎不可见。

# %%
if HAS_MESSAGE_DATA:
    message_counts = count_messages()
    # 按数量降序排列。
    message_counts = dict(sorted(message_counts.items(), key=lambda x: -x[1]))

    labelled = {f"{code}  {MESSAGE_SPECS[code]['name']}": n for code, n in message_counts.items()}

    fig, ax = plt.subplots(figsize=(10, 6))
    pd.Series(labelled).sort_values().plot.barh(ax=ax, color=COLORS["blue"])
    ax.set_xscale("log")
    ax.set_title("Messages published per ITCH message type, one trading day")
    ax.set_xlabel("Messages (log scale)")
    ax.set_ylabel("")
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per ITCH message type, each labelled with its letter code and name, sorted with the most numerous type at the top and the rarest at the bottom. The horizontal axis counts messages on a logarithmic scale spanning roughly one to several hundred million, so the shortest bars are single-digit counts and the longest run the full width.",
    )

    print("Message counts:")
    for msg_type, count in message_counts.items():
        print(f"  {msg_type} {MESSAGE_SPECS[msg_type]['name']:<28}: {count:>12,}")

# %% [markdown]
# 对照图表两端的消息类型：新进入订单簿的订单（`A`、`F`）和未成交便离开订单簿的订单（`D`、`X`）数量较多；成交
# 消息（`E`、`C`）则少得多。交易场所发布的报价远多于实际成交，下文将量化这一差距。

# %% [markdown]
# <a id="2-what-the-orders-look-like"></a>
#
# ## 2. 订单的特征
#
# 加载限价委托提交记录，即 Add Order 消息，分析订单特征。

# %%
# 加载并合并 Add Order 消息。
if HAS_MESSAGE_DATA:
    # A 表示匿名 Add Order，F 包含参与者归属信息。
    add_a = load_message_type("A")
    add_f = load_message_type("F")

    # 合并两类消息；使用 `diagonal_relaxed` 兼容 schema 差异。
    if len(add_a) > 0 and len(add_f) > 0:
        limit_orders = pl.concat([add_a, add_f], how="diagonal_relaxed")
    elif len(add_a) > 0:
        limit_orders = add_a
    elif len(add_f) > 0:
        limit_orders = add_f
    else:
        limit_orders = pl.DataFrame()

    if len(limit_orders) > 0:
        # 统一列名。
        rename_map = {
            "order_reference_number": "order",
            "buy_sell_indicator": "side",
            "timestamp": "submitted",
            "stock": "ticker",
        }
        for old, new in rename_map.items():
            if old in limit_orders.columns:
                limit_orders = limit_orders.rename({old: new})

        # 使用 Polars when/then 将方向转换为数值；先转为字符串，兼容 bytes/string 混用。
        if "side" in limit_orders.columns:
            limit_orders = limit_orders.with_columns(pl.col("side").cast(pl.Utf8).alias("side_str"))
            limit_orders = limit_orders.with_columns(
                pl.when(pl.col("side_str") == "B")
                .then(1)
                .when(pl.col("side_str") == "S")
                .then(-1)
                .otherwise(0)
                .alias("side_num")
            )

        print(f"Loaded {len(limit_orders):,} limit orders")
        print(limit_orders.schema)

# %%
# 价格合理性检查。
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and "price" in limit_orders.columns:
    price_stats = limit_orders.select(
        [
            pl.col("price").min().alias("min"),
            pl.col("price").median().alias("median"),
            pl.col("price").max().alias("max"),
        ]
    ).row(0, named=True)
    print("Price sanity check (should be plausible dollar values):")
    print(
        f"  Min: ${price_stats['min']:.2f}, Median: ${price_stats['median']:.2f}, Max: ${price_stats['max']:.2f}"
    )

    # 若价格仍像缩放后的整数则发出警告；ITCH 通常按 1/10000 缩放。
    if price_stats["median"] > 100000:
        print("  WARNING: Prices appear to be scaled integers, not dollars!")
        print("  Check that the ITCH parser normalizes prices correctly.")

# %% [markdown]
# <a id="how-large-a-typical-order-is"></a>
#
# ### 典型订单有多大

# %%
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and "shares" in limit_orders.columns:
    # 统计最常见的订单数量。
    order_sizes = (
        limit_orders.group_by(["shares", "side_num"])
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("proportion"))
        .sort("count", descending=True)
    )

    print("Top 10 Most Common Order Sizes:")
    top_10 = order_sizes.head(10)
    for row in top_10.iter_rows(named=True):
        print(
            f"  {row['shares']:>8,.0f} shares (side={row['side_num']:>2}): {row['proportion']:.2%}"
        )

    # 转为 pandas 并执行 pivot 后绘制分布。
    order_sizes_pd = order_sizes.to_pandas()
    size_by_side = order_sizes_pd.pivot_table(
        index="shares", columns="side_num", values="proportion", aggfunc="sum"
    ).rename(columns={1: "Buy", -1: "Sell"})

    fig, ax = plt.subplots(figsize=(10, 5))
    size_by_side.nlargest(15, "Buy").sort_values("Buy").plot.barh(
        ax=ax, color={"Buy": COLORS["positive"], "Sell": COLORS["negative"]}
    )
    ax.set_title(f"{SYMBOL}: the fifteen most common order sizes, by side")
    ax.set_xlabel("Share of orders")
    ax.set_ylabel("Order size (shares)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.legend(title="Side")
    show_with_alt(
        fig,
        "A horizontal bar chart with one pair of bars per order size, green for buys and red for sells, sorted so the most common size is at the top. The horizontal axis is the share of that side's orders, formatted as a percentage; the vertical axis lists the order sizes in shares.",
    )

# %% [markdown]
# 从图中可以读出两点。通常有一种规模的订单占比很大：100 股是美国股票交易沿用至今的标准整手数量，也是订单的默认规模。
# 小于 100 股的订单既有整手倍数，也有零散股数；零股并不少见，这说明可见订单簿中的订单规模并非都是整齐的整数倍。
#
# 应比较每个规模上的绿柱和红柱，而不是单独解读任何一侧。若买卖双方采用相同的订单规模，规模反映的就是惯例，而非信号。

# %% [markdown]
# <a id="where-the-dollars-are"></a>
#
# ### 资金分布在哪里

# %%
if (
    HAS_MESSAGE_DATA
    and len(limit_orders) > 0
    and "price" in limit_orders.columns
    and "shares" in limit_orders.columns
):
    # 计算每笔订单的美元金额。
    limit_orders = limit_orders.with_columns(
        (pl.col("shares").cast(pl.Float64) * pl.col("price").cast(pl.Float64)).alias("value")
    )

    # 按订单数量统计金额贡献。
    value_by_size = limit_orders.group_by(["shares", "side_num"]).agg(
        pl.col("value").sum().alias("total_value")
    )

    total_value = value_by_size.select(pl.col("total_value").sum()).item()
    value_by_size = value_by_size.with_columns(
        (pl.col("total_value") / total_value).alias("value_share")
    )

    # 转为 pandas，供 pivot 后绘图。
    value_by_size_pd = value_by_size.to_pandas()
    value_pivot = value_by_size_pd.pivot_table(
        index="shares", columns="side_num", values="value_share", aggfunc="sum"
    ).rename(columns={1: "Buy", -1: "Sell"})

    fig, ax = plt.subplots(figsize=(10, 5))
    value_pivot.nlargest(10, "Buy").sort_values("Buy").plot.barh(
        ax=ax, color={"Buy": COLORS["positive"], "Sell": COLORS["negative"]}
    )
    ax.set_title(f"{SYMBOL}: share of submitted dollar value by order size")
    ax.set_xlabel("Share of total dollar value")
    ax.set_ylabel("Order size (shares)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    ax.legend(title="Side")
    show_with_alt(
        fig,
        "A horizontal bar chart with one pair of bars per order size, green for buys and red for sells, showing each size's share of the total dollar value submitted rather than its share of the order count. Sizes run down the vertical axis and the horizontal axis is a percentage.",
    )

# %% [markdown]
# <a id="3-orders-that-leave-without-trading"></a>
#
# ## 3. 未成交便离开订单簿的订单
#
# 现代市场的撤单率极高。下面对此进行量化。
#
# <a id="methodology-note"></a>
#
# ### 统计口径
#
# ITCH 包含多种订单终止消息：
# - **D（Delete）**：完全删除订单，撤回展示流动性；
# - **X（Cancel）**：部分撤单，减少订单数量；
# - **U（Replace）**：终止原订单并创建新订单，用于更新报价。
#
# 本分析采用以下口径：
# - 每笔订单只追踪**到首个终止事件的时间**，不统计全部事件；
# - Replace（U）终止原订单，同时创建替代订单；
# - 一笔订单可能发生多个事件，例如先部分撤单、后完全删除；
# - 时间统计统一使用**首个事件时间戳**。

# %%
# 加载 Delete、Cancel 与 Replace 终止消息。
orders_with_cancel = None
orders_with_exec = None
cancelled_orders_df = None
executed_orders_df = None
termination_by_type = None

if HAS_MESSAGE_DATA and len(limit_orders) > 0:
    delete_msgs = load_message_type("D", columns=["order_reference_number", "timestamp"])
    cancel_msgs = load_message_type("X", columns=["order_reference_number", "timestamp"])
    replace_msgs = load_message_type("U", columns=["original_order_reference_number", "timestamp"])

    # 统一各类终止消息的 schema。
    termination_events = []

    if len(delete_msgs) > 0:
        delete_msgs = delete_msgs.rename(
            {"order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("delete").alias("termination_type"))
        termination_events.append(delete_msgs.select(["order", "terminated", "termination_type"]))

    if len(cancel_msgs) > 0:
        cancel_msgs = cancel_msgs.rename(
            {"order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("cancel").alias("termination_type"))
        termination_events.append(cancel_msgs.select(["order", "terminated", "termination_type"]))

    if len(replace_msgs) > 0:
        replace_msgs = replace_msgs.rename(
            {"original_order_reference_number": "order", "timestamp": "terminated"}
        ).with_columns(pl.lit("replace").alias("termination_type"))
        termination_events.append(replace_msgs.select(["order", "terminated", "termination_type"]))

# %%
# 每笔订单只保留首个终止事件，再与限价订单连接。
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and termination_events:
    all_terminations = pl.concat(termination_events)
    print(f"Total termination events: {len(all_terminations):,}")

    # 一笔订单可能被多条终止消息引用，因此只保留最早的一条。
    # 若统计每个事件，就会根据订单被涉及的次数对订单加权。
    first_termination = (
        all_terminations.sort("terminated")
        .group_by("order")
        .agg(
            [
                pl.col("terminated").first().alias("cancelled"),
                pl.col("termination_type").first().alias("termination_type"),
            ]
        )
    )

    print(f"Unique orders with termination: {len(first_termination):,}")

    # 统计首个终止事件的类型分布。
    termination_by_type = (
        first_termination.group_by("termination_type")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    print("\nTermination breakdown (first event per order):")
    for row in termination_by_type.iter_rows(named=True):
        print(f"  {row['termination_type']:>10}: {row['count']:>12,}")

    # 将事件连接到限价订单，得到完整生命周期。
    orders_with_cancel = limit_orders.join(first_termination, on="order", how="left")
    print(f"\nOrders with termination data: {len(orders_with_cancel):,}")

# %% [markdown]
# <a id="how-often-an-order-is-terminated"></a>
#
# ### 订单终止频率

# %%
if HAS_MESSAGE_DATA and orders_with_cancel is not None and len(orders_with_cancel) > 0:
    # 按每笔订单的首个事件计算终止率。
    total_orders = orders_with_cancel.select(pl.col("order").n_unique()).item()
    terminated_orders = (
        orders_with_cancel.filter(pl.col("cancelled").is_not_null())
        .select(pl.col("order").n_unique())
        .item()
    )

    termination_rate = terminated_orders / total_orders
    remaining = total_orders - terminated_orders

    print("=" * 50)
    print("ORDER TERMINATION ANALYSIS")
    print("=" * 50)
    print(f"Total unique orders:     {total_orders:>12,}")
    print(f"Orders terminated:       {terminated_orders:>12,}")
    print("  (delete/cancel/replace)")
    print(f"Still live or unknown:   {remaining:>12,}")
    print(f"Termination rate:        {termination_rate:>12.1%}")
    print("=" * 50)

    print("'Terminated' counts the first Delete, Cancel or Replace to name the order.")
    print(
        "'Still live or unknown' holds orders with no termination message in the sample, "
        "including ones that executed; Section 5 separates those."
    )

# %% [markdown]
# 解读该比率时要注意，它将三种不同事件都计为一种结果：`D` 完全撤回订单，`X` 减少订单数量，`U` 则通过撤销旧编号并
# 生成新编号，将订单移到另一个价格或数量。只有第一种符合日常所说的“撤单”。
#
# 该比率也不等于“从未成交”的订单比例。一笔订单可能部分成交后再被删除，因此会同时计入此处的终止率和下方的成交率。
# 第 5 节会将每笔订单归入且仅归入一个类别。
#
# 高终止率反映了一个报价成本低且持续更新的市场：挂单是一份持续有效的报价，只要其依据发生变化，发送方就会重新定价；
# 而在这种数据 feed 中，重新定价意味着撤销一笔订单并提交另一笔。

# %% [markdown]
# <a id="how-long-an-order-lives-before-it-is-terminated"></a>
#
# ### 订单终止前的存续时间
#
# 此处的终止事件是首条引用该订单的 `D`、`X` 或 `U` 消息；此前部分成交的订单仍计入统计。
#
# 生命周期根据纳秒差值计算，而不使用秒级辅助函数，因为大量订单的存续时间不到一秒；若只记录整秒，它们都会变成零。
# 这会影响下方结果：中位数、分位数表和两个直方图都关注分布中的亚秒部分，而截断时间精度会恰好抹掉这一部分。


# %%
# 计算到首个终止事件的时间统计量。
if HAS_MESSAGE_DATA and orders_with_cancel is not None:
    cancelled_orders_df = orders_with_cancel.filter(pl.col("cancelled").is_not_null())

    if len(cancelled_orders_df) > 0:
        cancelled_orders_df = cancelled_orders_df.with_columns(
            ((pl.col("cancelled") - pl.col("submitted")).dt.total_nanoseconds() / 1e9).alias(
                "cancel_time"
            )
        )

        cancel_time_stats = cancelled_orders_df.select(
            [
                pl.col("cancel_time").count().alias("count"),
                pl.col("cancel_time").mean().alias("mean"),
                pl.col("cancel_time").std().alias("std"),
                pl.col("cancel_time").min().alias("min"),
                pl.col("cancel_time").quantile(0.1).alias("10%"),
                pl.col("cancel_time").quantile(0.25).alias("25%"),
                pl.col("cancel_time").quantile(0.5).alias("50%"),
                pl.col("cancel_time").quantile(0.75).alias("75%"),
                pl.col("cancel_time").quantile(0.9).alias("90%"),
                pl.col("cancel_time").quantile(0.95).alias("95%"),
                pl.col("cancel_time").quantile(0.99).alias("99%"),
                pl.col("cancel_time").max().alias("max"),
            ]
        ).row(0, named=True)

        print("Time to Cancellation (seconds):")
        print("-" * 40)
        for stat, value in cancel_time_stats.items():
            print(f"{stat:>10}: {value:>12.4f}")

# %% [markdown]
# 订单生命周期从微秒级延伸到整个交易时段，因此直方图采用对数时间轴。若使用线性坐标，除第一根柱外其余都会是空的，
# 而第一根柱又会掩盖整个分布形态。

# %%
if HAS_MESSAGE_DATA and cancelled_orders_df is not None and len(cancelled_orders_df) > 0:
    lifetimes = cancelled_orders_df.filter(pl.col("cancel_time") > 0)["cancel_time"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5))
    if len(lifetimes):
        edges = np.logspace(np.log10(lifetimes.min()), np.log10(lifetimes.max()), 41)
        ax.hist(lifetimes, bins=edges, edgecolor="none", alpha=0.8, color=COLORS["slate"])
        ax.set_xscale("log")
        median_life = float(np.median(lifetimes))
        ax.axvline(
            median_life,
            color="red",
            linestyle="--",
            label=f"Median of the plotted orders: {median_life:.4g} s",
        )
        ax.legend()
    ax.set_title(f"{SYMBOL}: time from submission to first termination")
    ax.set_xlabel("Seconds (log scale)")
    ax.set_ylabel("Number of orders")
    show_with_alt(
        fig,
        "A histogram of order lifetimes on a logarithmic horizontal axis running from well under a millisecond to the length of a trading session. A dashed vertical line marks the median of the plotted orders and is labelled with its value in seconds. The vertical axis counts orders.",
    )

    n_cancelled = len(cancelled_orders_df)
    for label, cutoff in (("1 millisecond", 0.001), ("1 second", 1.0), ("10 seconds", 10.0)):
        share = cancelled_orders_df.filter(pl.col("cancel_time") < cutoff).height / n_cancelled
        print(f"Terminated within {label}: {share:.1%}")
    zero_length = cancelled_orders_df.filter(pl.col("cancel_time") <= 0).height
    print(
        f"Orders with a non-positive lifetime (excluded from the log-scaled figure): "
        f"{zero_length:,} of {n_cancelled:,}"
    )

# %% [markdown]
# <a id="4-the-orders-that-trade"></a>
#
# ## 4. 成交订单
#
# 两种消息类型会报告成交。`E` 表示按订单展示价格成交；`C` 表示按不同价格成交，用于报告隐藏成交或价格改善成交。两者
# 都会引用订单编号，而一笔订单分批成交时可能被多次引用，因此需要合并两种消息流，并为每笔订单保留首次成交记录。
#
# 使用首次成交，才能明确定义这里的“成交耗时”。它表示订单开始成交前的等待时间，而非订单完成所需的时间。

# %%
if HAS_MESSAGE_DATA and len(limit_orders) > 0:
    exec_e = load_message_type("E", columns=["order_reference_number", "timestamp"])
    exec_c = load_message_type("C", columns=["order_reference_number", "timestamp"])

    executions = []
    if len(exec_e) > 0:
        exec_e = exec_e.rename({"order_reference_number": "order", "timestamp": "executed"})
        executions.append(exec_e.select(["order", "executed"]))

    if len(exec_c) > 0:
        exec_c = exec_c.rename({"order_reference_number": "order", "timestamp": "executed"})
        executions.append(exec_c.select(["order", "executed"]))

    if executions:
        all_executions = pl.concat(executions)

        print(f"Total execution events: {len(all_executions):,}")

        # 一笔订单可能分批成交；这里只保留首次成交时间。
        first_execution = (
            all_executions.sort("executed")
            .group_by("order")
            .agg(pl.col("executed").first().alias("executed"))
        )

        print(f"Unique orders with execution: {len(first_execution):,}")

        # 使用去重后的成交记录与限价订单 Join。
        orders_with_exec = limit_orders.join(first_execution, on="order", how="left")

# %% [markdown]
# <a id="how-often-an-order-fills"></a>
#
# ### 订单成交频率

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None and len(orders_with_exec) > 0:
    # 计算至少发生一次成交的订单占比。
    total_orders = orders_with_exec.select(pl.col("order").n_unique()).item()
    executed_orders = (
        orders_with_exec.filter(pl.col("executed").is_not_null())
        .select(pl.col("order").n_unique())
        .item()
    )

    exec_rate = executed_orders / total_orders

    print("=" * 50)
    print("EXECUTION RATE ANALYSIS")
    print("=" * 50)
    print(f"Total unique orders:     {total_orders:>12,}")
    print(f"Orders executed:         {executed_orders:>12,}")
    print(f"Execution rate:          {exec_rate:>12.1%}")
    print("=" * 50)

# %% [markdown]
# <a id="how-long-a-fill-takes-to-arrive"></a>
#
# ### 首次成交需要等待多久

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None:
    # 计算从提交到首次成交的时间。
    executed_orders_df = orders_with_exec.filter(pl.col("executed").is_not_null())

    if len(executed_orders_df) > 0:
        executed_orders_df = executed_orders_df.with_columns(
            ((pl.col("executed") - pl.col("submitted")).dt.total_nanoseconds() / 1e9).alias(
                "exec_time"
            )
        )

        # 汇总统计。
        exec_time_stats = executed_orders_df.select(
            [
                pl.col("exec_time").count().alias("count"),
                pl.col("exec_time").mean().alias("mean"),
                pl.col("exec_time").std().alias("std"),
                pl.col("exec_time").min().alias("min"),
                pl.col("exec_time").quantile(0.1).alias("10%"),
                pl.col("exec_time").quantile(0.25).alias("25%"),
                pl.col("exec_time").quantile(0.5).alias("50%"),
                pl.col("exec_time").quantile(0.75).alias("75%"),
                pl.col("exec_time").quantile(0.9).alias("90%"),
                pl.col("exec_time").quantile(0.95).alias("95%"),
                pl.col("exec_time").quantile(0.99).alias("99%"),
                pl.col("exec_time").max().alias("max"),
            ]
        ).row(0, named=True)

        print("Time to Execution (seconds):")
        print("-" * 40)
        for stat, value in exec_time_stats.items():
            print(f"{stat:>10}: {value:>12.4f}")

# %% [markdown]
# <a id="5-one-outcome-per-order"></a>
#
# ## 5. 每笔订单只归入一种结果
#
# **注意**：成交与终止并不互斥，一笔订单可以先部分成交、随后撤单。本节会将订单统一划分为互斥的结果类别。

# %%
unified = None

if (
    HAS_MESSAGE_DATA
    and orders_with_cancel is not None
    and orders_with_exec is not None
    and len(limit_orders) > 0
):
    # 从全部订单出发，建立统一结果表。
    unified = limit_orders.select(["order"]).unique()

    # 添加成交标记。
    executed_orders_set = (
        orders_with_exec.filter(pl.col("executed").is_not_null()).select("order").unique()
    )
    # implode 会将 Series 汇总为单个集合，用于执行成员资格测试。直接传入 Series 在 Polars 中含义不明确，
    # 并会在渲染结果中打印弃用警告。
    unified = unified.with_columns(
        pl.col("order").is_in(executed_orders_set["order"].implode()).alias("has_execution")
    )

    # 添加 termination 标记。
    terminated_orders_set = (
        orders_with_cancel.filter(pl.col("cancelled").is_not_null()).select("order").unique()
    )
    unified = unified.with_columns(
        pl.col("order").is_in(terminated_orders_set["order"].implode()).alias("has_termination")
    )

    # 构造互斥的结果类别。
    unified = unified.with_columns(
        pl.when(pl.col("has_execution") & pl.col("has_termination"))
        .then(pl.lit("Executed then Terminated"))
        .when(pl.col("has_execution") & ~pl.col("has_termination"))
        .then(pl.lit("Executed Only"))
        .when(~pl.col("has_execution") & pl.col("has_termination"))
        .then(pl.lit("Terminated Only"))
        .otherwise(pl.lit("Still Live/Unknown"))
        .alias("outcome")
    )

# %%
if unified is not None:
    # 计算结果分类统计。
    outcome_stats = (
        unified.group_by("outcome")
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum()).alias("rate"))
        .sort("count", descending=True)
    )

    print("=" * 60)
    print("UNIFIED ORDER OUTCOME CLASSIFICATION")
    print("=" * 60)
    total_unified = unified.shape[0]
    print(f"Total unique orders: {total_unified:,}")
    print("-" * 60)
    for row in outcome_stats.iter_rows(named=True):
        print(f"  {row['outcome']:<25}: {row['count']:>10,} ({row['rate']:>6.1%})")
    print("=" * 60)
    print("\nNote: 'Executed then Terminated' means partial fill then cancel/delete.")
    print("This reconciles execution and termination rates into exclusive categories.")

# %% [markdown]
# <a id="6-which-happens-sooner-a-withdrawal-or-a-fill"></a>
#
# ## 6. 撤单和成交，哪一种先发生

# %%
if (
    HAS_MESSAGE_DATA
    and cancelled_orders_df is not None
    and len(cancelled_orders_df) > 0
    and executed_orders_df is not None
    and len(executed_orders_df) > 0
):
    # 创建比较表。
    print("Time Comparison: Cancellations vs. Executions (seconds)")
    print("=" * 60)
    print(f"{'Statistic':<15} {'Cancellations':>15} {'Executions':>15}")
    print("-" * 60)
    for stat in ["10%", "25%", "50%", "75%", "90%"]:
        cancel_val = cancel_time_stats.get(stat, 0)
        exec_val = exec_time_stats.get(stat, 0)
        print(f"{stat:<15} {cancel_val:>15.4f} {exec_val:>15.4f}")

# %%
if (
    HAS_MESSAGE_DATA
    and cancelled_orders_df is not None
    and len(cancelled_orders_df) > 0
    and executed_orders_df is not None
    and len(executed_orders_df) > 0
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax, frame, column, colour, label in (
        (
            axes[0],
            cancelled_orders_df,
            "cancel_time",
            COLORS["negative"],
            "termination",
        ),
        (
            axes[1],
            executed_orders_df,
            "exec_time",
            COLORS["positive"],
            "execution",
        ),
    ):
        values = frame.filter(pl.col(column) > 0)[column].to_numpy()
        if len(values):
            edges = np.logspace(np.log10(values.min()), np.log10(values.max()), 41)
            ax.hist(values, bins=edges, alpha=0.8, color=colour, edgecolor="none")
            ax.set_xscale("log")
        ax.set_title(f"Time from submission to {label}")
        ax.set_xlabel("Seconds (log scale)")
        ax.set_ylabel("Number of orders")

    show_with_alt(
        fig,
        "Two histograms side by side, each on a logarithmic seconds axis running from well under a millisecond to the length of a session. The left panel, in red, counts orders by how long they lived before being terminated; the right, in green, counts orders by how long they lived before their first execution. The two panels have independent vertical scales.",
    )

# %% [markdown]
# <a id="7-what-the-fills-looked-like"></a>
#
# ## 7. 成交情况
#
# `E` 或 `C` 消息包含订单编号和成交数量，但不含买卖方向或限价。若要判断成交方向，或成交价相对于发送方报价的优劣，
# 就必须将成交消息连接回创建该订单的新增消息。`05_itch_trading_activity` 会执行一次连接并写出结果，因此本节直接
# 读取其输出，不重复计算。若该输出不存在，本节不会打印结果，Notebook 其余部分仍可运行。

# %%
# 在扫描时按 stock_locate 筛选：增强文件覆盖整个交易场所。
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

if ENRICHED_DIR.exists():
    enriched_e = None
    enriched_c = None

    e_file = ENRICHED_DIR / "E.parquet"
    c_file = ENRICHED_DIR / "C.parquet"

    # 按 `stock_locate` 筛选，避免全日数据导致 OOM。
    if e_file.exists():
        lf = pl.scan_parquet(e_file)
        if "stock_locate" in lf.collect_schema().names():
            lf = lf.filter(pl.col("stock_locate") == STOCK_LOCATE)
        enriched_e = lf.collect()
        print(f"Loaded {len(enriched_e):,} enriched E messages for {SYMBOL}")

    if c_file.exists():
        lf = pl.scan_parquet(c_file)
        if "stock_locate" in lf.collect_schema().names():
            lf = lf.filter(pl.col("stock_locate") == STOCK_LOCATE)
        enriched_c = lf.collect()
        print(f"Loaded {len(enriched_c):,} enriched C messages for {SYMBOL}")
else:
    print(f"Enriched data not found at {display_path(ENRICHED_DIR)}")
    print("Run 05_itch_trading_activity first to generate the enriched E/C/X parquets.")
    enriched_e = None
    enriched_c = None

# %%
# 按买卖方向统计成交。
if enriched_e is not None and "side" in enriched_e.columns:
    side_summary = (
        enriched_e.filter(pl.col("side").is_not_null())
        .group_by("side")
        .agg(
            pl.col("executed_shares").sum().alias("total_shares"),
            pl.len().alias("execution_count"),
        )
    )

    print("\n=== Execution Summary by Side (E messages) ===")
    print(side_summary)

    if len(side_summary) > 0:
        total_exec = side_summary.select(pl.col("execution_count").sum()).item()
        buy_rows = side_summary.filter(pl.col("side") == "B")
        sell_rows = side_summary.filter(pl.col("side") == "S")
        buy_count = buy_rows["execution_count"].item() if len(buy_rows) > 0 else 0
        sell_count = sell_rows["execution_count"].item() if len(sell_rows) > 0 else 0

        print(f"\nBuy executions:  {buy_count:>10,} ({buy_count / total_exec:.1%})")
        print(f"Sell executions: {sell_count:>10,} ({sell_count / total_exec:.1%})")
    else:
        print("  No executions with side information available.")

# %%
# 价格改善分析，仅使用 C 消息。
if enriched_c is not None and "price_improvement_raw" in enriched_c.columns:
    # 筛选有效的价格改善数据。
    valid_pi = enriched_c.filter(
        pl.col("price_improvement_raw").is_not_null() & pl.col("side").is_not_null()
    )

    if len(valid_pi) > 0:
        print("\n=== Price Improvement Analysis (C messages) ===")
        print("Note: C messages are executions at a DIFFERENT price than the order's limit.")
        print("Typically for hidden/iceberg orders.")

        # 按买卖方向分析。对买单而言，`price_improvement_raw` 为负表示成交价低于限价；
        # 对卖单而言，该值为正表示成交价高于限价，两者均属于价格改善。
        for side_label, side_code, better_sign in [
            ("Buy", "B", "negative"),
            ("Sell", "S", "positive"),
        ]:
            side_data = valid_pi.filter(pl.col("side") == side_code)
            if len(side_data) == 0:
                continue

            pi = side_data["price_improvement_raw"]
            mean_pi = pi.mean()
            median_pi = pi.median()

            # 从隐含 4 位小数的价格单位换算为美元。
            mean_pi_dollars = mean_pi / 10000
            median_pi_dollars = median_pi / 10000

            # 统计优于、等于和劣于限价的成交。
            if side_code == "B":
                improved = side_data.filter(pl.col("price_improvement_raw") < 0).height
                worse = side_data.filter(pl.col("price_improvement_raw") > 0).height
            else:
                improved = side_data.filter(pl.col("price_improvement_raw") > 0).height
                worse = side_data.filter(pl.col("price_improvement_raw") < 0).height
            same = side_data.filter(pl.col("price_improvement_raw") == 0).height

            print(f"\n{side_label} Orders ({len(side_data):,} executions):")
            print(f"  Mean price diff:   ${mean_pi_dollars:>8.4f}")
            print(f"  Median price diff: ${median_pi_dollars:>8.4f}")
            print(f"  Better than limit: {improved:>8,} ({improved / len(side_data):.1%})")
            print(f"  At limit price:    {same:>8,} ({same / len(side_data):.1%})")
            print(f"  Worse than limit:  {worse:>8,} ({worse / len(side_data):.1%})")

# %% [markdown]
# <a id="how-to-read-those-two-tables"></a>
#
# ### 如何解读这两张表
#
# 买卖方向的成交笔数可以说明当天的成交是否偏向一侧。成交笔数与成交股数可能给出不同结论：笔数均衡但成交量悬殊，说明
# 买卖双方的成交规模不同；当订单分批成交时，方向性订单流就会呈现这种情况。
#
# 价格改善表将每笔 `C` 成交与订单原有的限价进行比较。`C` 正是用于报告成交价偏离展示价格的成交，因此关键不在于
# 差值是否非零，而在于成交是否对发送方有利：买入价优于限价意味着支付更少，卖出价优于限价意味着收入更多。表格将
# 成交分为优于、等于和劣于限价三类，从而区分价格改善与价格劣化的混合情况和统一偏移；仅看平均值无法做到这一点。

# %% [markdown]
# <a id="8-two-narrower-timings-across-the-whole-venue"></a>
#
# ## 8. 全场范围内的两项简化计时
#
# 前面的分析都针对单个标的。现在可以为全场当天的每笔订单计算两种耗时，因为只需读取三列——订单编号和两个时间戳——
# 而且只扫描这些列就能将数据装入内存。
#
# 这两项指标与上方的定义不同，因此并列阅读时要注意口径差异。本节将订单生命周期终点定义为首次 `D` 删除；单标的分析
# 则将首次 `D`、`X` 或 `U` 都视为终止事件。本节将首次成交定义为首次 `E`；单标的分析还计入 `C`。因此，若订单被
# 替换而非删除，或首先通过 `C` 成交，它在本节中可能缺失，或只会从较晚事件开始计时。这里的指标是全场范围内的删除
# 耗时和首次 `E` 成交耗时；单标的指标覆盖的事件类型更多，但只针对一个标的。
#
# 这里有意缩小统计范围：`D` 和 `E` 是 feed 中数量最多的两类消息；只读取它们，才能在不按标的筛选的情况下扫描数亿条
# 订单记录。

# %%
if HAS_MESSAGE_DATA:
    print("Loading venue-wide order data (A+F, D, E messages)...")
    started = perf_counter()

    # 读取所有新增订单（A + F），不按标的筛选。上方第 2 节也会使用数据存储中已有的两种消息类型之一构造订单；
    # 本流程必须与之保持一致：完整交易时段包含两种消息，部分数据存储则未必同时包含。
    venue_add_scans = [
        pl.scan_parquet(MESSAGE_DIR / code / "*.parquet").select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("submitted"),
        )
        for code in ("A", "F")
        if (MESSAGE_DIR / code).is_dir() and any((MESSAGE_DIR / code).glob("*.parquet"))
    ]
    assert venue_add_scans, f"No A or F add messages under {MESSAGE_DIR}"
    venue_adds = pl.concat(venue_add_scans)
    venue_add_count = venue_adds.select(pl.len()).collect().item()
    print(f"Total Add orders (A+F): {venue_add_count:,} ({perf_counter() - started:.1f}s)")

    # --- 到 Delete 事件的时间 ---
    print("\nComputing time-to-cancellation...")
    cancel_started = perf_counter()
    venue_deletes = (
        pl.scan_parquet(MESSAGE_DIR / "D" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("deleted"),
        )
        .group_by("order")
        .agg(pl.col("deleted").min())
    )
    venue_cancel_times = (
        venue_adds.join(venue_deletes, on="order", how="inner")
        .with_columns(
            (pl.col("deleted") - pl.col("submitted")).dt.total_nanoseconds().alias("cancel_ns")
        )
        .select("cancel_ns")
        .collect()
    )
    cancel_seconds = venue_cancel_times["cancel_ns"].cast(pl.Float64) / 1e9
    venue_cancelled = len(venue_cancel_times)
    print(
        f"Orders with delete events: {venue_cancelled:,} ({perf_counter() - cancel_started:.1f}s)"
    )

    # 序列为空表示数据存储中的新增订单都没有被删除，下面所有占比的分母都为零。Polars 对均值返回 None；
    # 若直接格式化该值会报错，而不是显示“没有该结果”。
    if venue_cancelled:
        print(f"\nTime to deletion (D only), venue-wide ({venue_cancelled:,} orders):")
        print(f"  Within 500 ms:     {(cancel_seconds < 0.5).mean():.1%}")
        print(f"  Within 1 second:   {(cancel_seconds < 1.0).mean():.1%}")
        print(f"  Within 10 seconds: {(cancel_seconds < 10.0).mean():.1%}")
        print(f"  Median:            {cancel_seconds.median():.3f} s")
    else:
        print("\nNo add in this store was deleted, so there is no time to deletion.")
    del venue_cancel_times, cancel_seconds

    # --- 到首次成交的时间 ---
    print("\nComputing time-to-execution...")
    exec_started = perf_counter()
    venue_execs = (
        pl.scan_parquet(MESSAGE_DIR / "E" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("executed"),
        )
        .group_by("order")
        .agg(pl.col("executed").min())
    )
    venue_exec_times = (
        venue_adds.join(venue_execs, on="order", how="inner")
        .with_columns(
            (pl.col("executed") - pl.col("submitted")).dt.total_nanoseconds().alias("exec_ns")
        )
        .select("exec_ns")
        .collect()
    )
    exec_seconds = venue_exec_times["exec_ns"].cast(pl.Float64) / 1e9
    venue_executed = len(venue_exec_times)
    print(
        f"Orders with execution events: {venue_executed:,} ({perf_counter() - exec_started:.1f}s)"
    )

    if venue_executed:
        print(f"\nTime to first E fill, venue-wide ({venue_executed:,} orders):")
        print(f"  Within 1 millisecond: {(exec_seconds < 0.001).mean():.1%}")
        print(f"  Median:               {exec_seconds.median():.3f} s")
        print(f"  Over 40 minutes:      {(exec_seconds > 2400).mean():.1%}")
    else:
        print("\nNo add in this store was executed, so there is no time to first fill.")
    del venue_exec_times, exec_seconds

    print(f"\nTotal runtime: {perf_counter() - started:.1f}s")

# %% [markdown]
# 应将上面两组耗时对照起来看。被删除的订单通常很快就会删除；成交订单等待时间更长，其中一部分会等待交易时段的大部分
# 时间。这种差异来自市场机制：订单所依据的价格一旦变化，发送方就会撤单；而只有其他参与者选择跨越价差时，订单才会
# 成交，这并不由订单发送方控制。
#
# 两组订单可能重叠，因为订单可以部分成交后再被删除；因此这是同一交易日的两种观察结果，而非互不相交的集合。两组统计
# 也都以相应事件已经发生为条件：从未删除的订单不会出现在第一组，从未成交的订单不会出现在第二组。若订单部分成交后
# 到收盘时仍在簿上，它会出现在第二组，而不在第一组。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **终止与成交并非互补事件。** 订单可以部分成交后再撤回，因此两种比率会重叠，相加不等于 1。若要统计“从未成交”
#    的订单数，应使用统一分类结果，而不能用 1 减去另一项比率。
# 2. **替换不等于撤单。** `U` 会撤销一个订单编号并生成新编号，这就是该 feed 中报价重新定价的表现。若把它算作撤单，
#    就会高估实际离开订单簿的流动性。
# 3. **使用纳秒差值计算存续时间。** 许多订单的生命周期不到一秒，若只记录整秒，它们都会变成零，从而抹去分析所关注的
#    那部分分布。
# 4. **生命周期直方图采用对数坐标。** 存续时间从微秒到数小时不等；若使用线性坐标，整个分布都会落在第一个区间内。
# 5. **单个标的不代表全场，两个分析流程测量的事件也不同。** 逐笔分析必须针对单个标的，统计 `D`、`X`、`U`、`E` 和
#    `C`；全场分析则遍历所有订单，但只读取三列和 `D`、`E` 消息。两种结果分别报告，其差异部分来自样本范围，部分来自
#    定义口径。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所和一个交易日：仅包含路由至 NASDAQ 的订单。
# - 此处统计的结果必须在该交易时段内实际观察到。收盘时仍在订单簿中的订单尚未观察到终止事件，但这不等于它永远不会
#   终止。挂单状态也不排斥其他结果：部分成交的订单仍会留在簿上，并计入首次成交耗时；部分撤单（`X`）也会被计为终止，
#   即使订单仍有剩余部分留在簿上。
# - 成交耗时指到**首次**成交的时间。若一笔订单分多次成交，这里只计首次成交，因此不表示订单完成所需的总时间。
# - 隐藏订单不会以新增消息的形式出现，因此本分析无法描述其生命周期。
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **Notebook 05**：`itch_trading_activity`，分析消息数量和成交量集中度。
# - **Notebook 06**：`itch_intraday_patterns`，分析成交量和波动率的 U 形模式。
# - **第 8 章**：根据订单流数据构造预测特征。

# %% [markdown]
# ---
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Harris, L. (2003). *Trading and Exchanges: Market Microstructure for Practitioners*.
#   Oxford University Press.
# - Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
#   *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
#   Cambridge University Press.
#   [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
