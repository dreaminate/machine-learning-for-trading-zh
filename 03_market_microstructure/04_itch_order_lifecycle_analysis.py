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
# # 订单生命周期分析：从提交到撤单或成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 追踪每笔 NASDAQ 限价订单从提交到首个终止事件（删除、部分撤单或替换），以及到首次
# 成交的时间，并统计 ITCH 样本中的撤单率、成交率及相应分布。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 根据新增（`A`/`F`）、删除（`D`）、部分撤单（`X`）、替换（`U`）和成交
#   （`E`/`C`）消息重建订单生命周期；
# - 计算撤单率与成交率；现代股票市场的撤单率约为 96%，成交率约为 4%；同时分析 HFT
#   驱动订单流的时间分布；
# - 区分样本结束时仍在簿上的订单与成交后又被删除的订单，避免重复计算撤单与成交。
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中关于撤单率以及撤单、成交等待时间分布的实证部分。
#
# ## 前置条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 中存在已解析的
#   ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成；
# - 单标的分析默认使用 AAPL，全市场汇总使用全部可用交易日。
#
# ---

# %% [markdown]
# ## 为什么要研究订单生命周期
#
# 订单生命周期直接影响以下研究与交易问题：
#
# | 应用 | 研究问题 |
# |------|----------|
# | **执行算法** | 估计不同价位的成交概率 |
# | **做市** | 校准报价更新频率 |
# | **信号开发** | 根据订单持续时间识别知情交易 |
# | **交易成本** | 建模滑点与市场冲击 |
#
# 约 96% 的撤单率具有深远影响：
# - 大多数“可见”流动性都是**虚幻的**，会在你与之成交前消失；
# - 做市商会随新信息持续更新报价；
# - 主动执行策略必须考虑订单簿状态的快速变化。

# %% [markdown]
# ## 环境准备

# %%
"""追踪限价订单从提交到撤单或成交的生命周期。"""

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pyarrow.dataset as ds
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from data import load_nasdaq_itch
from utils.paths import get_output_dir

sns.set_style("whitegrid")


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %%
# 配置统一的输出目录结构；所有 ITCH 相关输出放在同一个章节目录下。
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：标准加载路径中的已解析消息。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：本 Notebook 的分析结果。
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "order_lifecycle"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 分析配置。
# `SYMBOL`：目标股票；为控制内存占用，必须筛选到单只股票。
SYMBOL = "AAPL"

# `MAX_ORDERS`：测试时可选的行数上限；`None` 表示按股票筛选后不设上限。
MAX_ORDERS = None

print(f"Input directory (messages): {MESSAGE_DIR}")
print(f"Output directory (analysis): {OUTPUT_DIR}")
print(f"Analyzing symbol: {SYMBOL}")

# %%
if not MESSAGE_DIR.exists():
    print(f"\nWARNING: Message directory not found: {MESSAGE_DIR}")
    print("   Run 01_itch_parser first to parse ITCH data.")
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

# 获取目标股票的 `stock_locate`，用于筛选缺少 `stock` 列的 D/E/X/U 消息。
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
# ## 辅助函数
#
# 以下函数用于从 Parquet 文件加载不同消息类型。


# %%
def _load_filtered_df(msg_dir, symbol, stock_locate, columns, limit):
    """扫描 Parquet，按 symbol/stock_locate 筛选并选择列，最后执行 collect。"""
    lf = pl.scan_parquet(msg_dir / "*.parquet")
    schema = lf.collect_schema()

    # collect 前按 symbol/stock_locate 筛选，使 predicate pushdown 生效。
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
# ### 按类型统计消息数量
#
# 汇总全部 Parquet 分区中的消息数量。


# %%
def count_messages() -> dict[str, int]:
    """按类型统计消息数量。"""
    counts = {}
    for sub in MESSAGE_DIR.iterdir():
        if sub.is_dir():
            try:
                dset = ds.dataset(sub.as_posix(), format="parquet")
                counts[sub.name] = sum(f.metadata.num_rows for f in dset.get_fragments())
            except Exception:
                pass
    return counts


# %% [markdown]
# ## 1. 交易日概览
#
# 首先观察消息类型分布，用于刻画市场活动。

# %%
if HAS_MESSAGE_DATA:
    message_counts = count_messages()
    # 按数量降序排列。
    message_counts = dict(sorted(message_counts.items(), key=lambda x: -x[1]))

    # 转为 pandas，供 matplotlib 绘制简单字典数据。
    import pandas as pd

    fig, ax = plt.subplots(figsize=(10, 5))
    pd.Series(message_counts).sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set_xscale("log")
    ax.set_title("Trading Message Frequency (Log Scale)")
    ax.set_xlabel("Number of Messages")
    sns.despine()
    plt.tight_layout()
    plt.show()

    print("Message counts:")
    for msg_type, count in message_counts.items():
        print(f"  {msg_type}: {count:>12,}")

# %% [markdown]
# **主要观察**：
# - Add Order（A、F）与撤单相关消息（D、X）占消息流的大部分；
# - 实际成交消息（E、C）明显更少；
# - 两者的不对称初步反映了较高的订单撤回和更新频率。

# %% [markdown]
# ## 2. 订单特征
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
# ### 2.1 订单数量分布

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
    size_by_side.nlargest(15, "Buy").sort_values("Buy").plot.barh(ax=ax)
    ax.set_title("Most Frequent Order Sizes")
    ax.set_xlabel("Fraction of Orders")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **观察结果**：
# - 整手订单，即 100 的整数倍，占主要部分；
# - 100 股订单通常最常见，来源包括零售和算法交易；
# - 买卖两侧的数量分布通常较为对称。

# %% [markdown]
# ### 2.2 订单金额分布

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
    value_pivot.nlargest(10, "Buy").sort_values("Buy").plot.barh(ax=ax)
    ax.set_title("Order Value Contribution by Size")
    ax.set_xlabel("Share of Total Dollar Value")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 3. 撤单
#
# 现代市场的撤单率极高。下面对此进行量化。
#
# ### 统计口径
#
# ITCH 包含多类 termination 消息：
# - **D（Delete）**：完全删除订单，撤回展示流动性；
# - **X（Cancel）**：部分撤单，减少订单数量；
# - **U（Replace）**：终止原订单并创建新订单，用于更新报价。
#
# 本分析采用以下口径：
# - 每笔订单只追踪**到首个 termination 事件的时间**，不统计全部事件；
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
# 每笔订单只保留首个 termination 事件，再与限价订单 Join。
if HAS_MESSAGE_DATA and len(limit_orders) > 0 and termination_events:
    all_terminations = pl.concat(termination_events)
    print(f"Total termination events: {len(all_terminations):,}")

    # 每笔订单只保留首个 termination 事件，避免多事件订单造成统计偏差。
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

    # 与限价订单 Join，得到完整生命周期。
    orders_with_cancel = limit_orders.join(first_termination, on="order", how="left")
    print(f"\nOrders with termination data: {len(orders_with_cancel):,}")

# %% [markdown]
# ### 3.1 Termination 事件发生率

# %%
if HAS_MESSAGE_DATA and orders_with_cancel is not None and len(orders_with_cancel) > 0:
    # 按每笔订单的首个事件计算 termination 发生率。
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

    # 使用与统计口径一致的标签绘图。`Still Live/Unknown` 包括：
    # - 样本结束时可能仍在簿上的订单；
    # - 已成交的订单，后文单独处理；
    # - 样本中没有 termination 事件的订单。
    fig, ax = plt.subplots(figsize=(6, 6))
    sizes = [termination_rate, 1 - termination_rate]
    labels = [
        f"Terminated\n({termination_rate:.1%})",
        f"Still Live/Unknown\n({1 - termination_rate:.1%})",
    ]
    colors = ["#e74c3c", "#95a5a6"]  # 红色表示已终止，灰色表示未知。
    ax.pie(sizes, labels=labels, colors=colors, autopct="", startangle=90)
    ax.set_title("Order Termination Rate\n(Delete, Cancel, or Replace)")
    plt.tight_layout()
    plt.show()

    # 如果数据可用，同时输出 termination 类型分布。
    if termination_by_type is not None and len(termination_by_type) > 0:
        print("\nNote: 'Terminated' includes Delete, Cancel, and Replace events.")
        print("Replace creates a new order - market makers updating quotes.")
        print("'Still Live/Unknown' may include executed orders (see below).")

# %% [markdown]
# **主要发现**：现代市场中订单终止和更新事件发生率很高。
#
# **口径说明**：上述 termination 发生率包括：
# - Delete（D）：完全撤单；
# - Cancel（X）：部分减少数量；
# - Replace（U）：修改订单并创建新订单。
#
# 它**不等于“未成交撤单率”**，因为部分订单会先部分成交、再终止。第 5 节使用互斥结果
# 分类将这些情况分开统计。
#
# 较高的 termination 发生率反映：
# - 做市商通过 Replace 持续更新报价；
# - 算法交易者动态管理库存风险；
# - 市场状态变化后，交易者撤回原订单；
# - 部分展示流动性只短暂存在，尚未成交即被撤回。

# %% [markdown]
# ### 3.2 到首个 Termination 事件的时间
#
# 此处 termination 指首个 Delete（D）、Cancel（X）或 Replace（U）事件，也包括此前
# 已经部分成交的订单。


# %%
# 计算到首个 termination 事件的时间统计量。
if HAS_MESSAGE_DATA and orders_with_cancel is not None:
    cancelled_orders_df = orders_with_cancel.filter(pl.col("cancelled").is_not_null())

    if len(cancelled_orders_df) > 0:
        cancelled_orders_df = cancelled_orders_df.with_columns(
            ((pl.col("cancelled") - pl.col("submitted")).dt.total_seconds()).alias("cancel_time")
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

# %%
# 绘制 termination 等待时间分布直方图。
if HAS_MESSAGE_DATA and cancelled_orders_df is not None and len(cancelled_orders_df) > 0:
    cancel_times_pd = (
        cancelled_orders_df.filter(pl.col("cancel_time") <= 60).select("cancel_time").to_pandas()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    _ct = cancel_times_pd["cancel_time"]
    ax.hist(_ct, bins=np.linspace(_ct.min(), _ct.max(), 31), edgecolor="none", alpha=0.7)
    ax.axvline(
        cancel_time_stats["50%"],
        color="red",
        linestyle="--",
        label=f"Median: {cancel_time_stats['50%']:.2f}s",
    )
    ax.set_title("Distribution of Time to Cancellation (Orders < 60 seconds)")
    ax.set_xlabel("Seconds from Submission to Cancellation")
    ax.set_ylabel("Number of Orders")
    ax.legend()
    plt.tight_layout()
    plt.show()

    # 计算短时终止事件占比。
    sub_second = cancelled_orders_df.filter(pl.col("cancel_time") < 1).shape[0] / len(
        cancelled_orders_df
    )
    sub_10_sec = cancelled_orders_df.filter(pl.col("cancel_time") < 10).shape[0] / len(
        cancelled_orders_df
    )
    print(f"\n{sub_second:.1%} of cancellations happen within 1 second")
    print(f"{sub_10_sec:.1%} of cancellations happen within 10 seconds")

# %% [markdown]
# **主要发现**：大部分 termination 事件发生在毫秒至秒级，短暂展示的流动性是现代
# 电子市场的重要特征。

# %% [markdown]
# ## 4. 成交
#
# 下面分析实际发生成交的订单。

# %%
if HAS_MESSAGE_DATA and len(limit_orders) > 0:
    # 加载成交消息。E 表示 Order Executed；C 表示 Order Executed with Price，
    # 成交价与提交价格不同。一笔订单可能发生多次部分成交。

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

        # 每笔订单只保留首次成交。一笔订单可能多次部分成交，此处使用首笔成交时间。
        first_execution = (
            all_executions.sort("executed")
            .group_by("order")
            .agg(pl.col("executed").first().alias("executed"))
        )

        print(f"Unique orders with execution: {len(first_execution):,}")

        # 使用去重后的成交记录与限价订单 Join。
        orders_with_exec = limit_orders.join(first_execution, on="order", how="left")

# %% [markdown]
# ### 4.1 成交率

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
# ### 4.2 首次成交等待时间

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None:
    # 计算从提交到首次成交的时间。
    executed_orders_df = orders_with_exec.filter(pl.col("executed").is_not_null())

    if len(executed_orders_df) > 0:
        executed_orders_df = executed_orders_df.with_columns(
            ((pl.col("executed") - pl.col("submitted")).dt.total_seconds()).alias("exec_time")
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
# ## 5. 统一订单结果分类
#
# **注意**：成交与 termination 并不互斥，一笔订单可以先部分成交、随后撤单。本节构建
# 统一且互斥的订单结果分类。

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
    unified = unified.with_columns(
        pl.col("order").is_in(executed_orders_set["order"]).alias("has_execution")
    )

    # 添加 termination 标记。
    terminated_orders_set = (
        orders_with_cancel.filter(pl.col("cancelled").is_not_null()).select("order").unique()
    )
    unified = unified.with_columns(
        pl.col("order").is_in(terminated_orders_set["order"]).alias("has_termination")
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
# ## 6. 比较 Termination 与成交等待时间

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
    # 绘制双直方图。
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # termination 等待时间，采用对数尺度。
    ax1 = axes[0]
    cancel_times = (
        cancelled_orders_df.filter(pl.col("cancel_time") > 0)
        .select("cancel_time")
        .to_numpy()
        .flatten()
    )
    _lc = np.log10(cancel_times + 0.001)
    ax1.hist(_lc, bins=np.linspace(_lc.min(), _lc.max(), 31), alpha=0.7, color="red")
    ax1.set_title("Time to Cancellation (log10 seconds)")
    ax1.set_xlabel("log10(seconds)")
    ax1.set_ylabel("Count")

    # 成交等待时间，采用对数尺度。
    ax2 = axes[1]
    exec_times = (
        executed_orders_df.filter(pl.col("exec_time") > 0).select("exec_time").to_numpy().flatten()
    )
    _le = np.log10(exec_times + 0.001)
    ax2.hist(_le, bins=np.linspace(_le.min(), _le.max(), 31), alpha=0.7, color="green")
    ax2.set_title("Time to Execution (log10 seconds)")
    ax2.set_xlabel("log10(seconds)")
    ax2.set_ylabel("Count")

    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 7. 成交最活跃的股票
#
# 哪些股票的成交活动最集中？

# %%
if HAS_MESSAGE_DATA and orders_with_exec is not None:
    # 取得包含股票代码的已成交订单。
    executed_with_ticker = orders_with_exec.filter(
        pl.col("executed").is_not_null() & pl.col("ticker").is_not_null()
    )

    if len(executed_with_ticker) > 0 and "value" in executed_with_ticker.columns:
        # 按股票代码聚合。
        ticker_summary = (
            executed_with_ticker.group_by("ticker")
            .agg(
                [
                    pl.col("value").sum().alias("value"),
                    pl.col("shares").sum().alias("shares"),
                    pl.len().alias("trade_count"),
                ]
            )
            .sort("value", descending=True)
        )

        total_value = ticker_summary.select(pl.col("value").sum()).item()
        ticker_summary = ticker_summary.with_columns(
            (pl.col("value") / total_value).alias("value_share")
        )

        # 取前 25 只股票；若分析已限定为单只股票，则结果更少。加载器通过 `SYMBOL`
        # 参数筛选单只股票以控制内存，因此设置该参数时 `ticker_summary` 通常只有一行。
        # 根据是否启用标的筛选决定图表标签，而不是根据结果行数判断，这样将来把
        # `SYMBOL` 扩展为列表时，标签仍与统计口径一致。
        top_25 = ticker_summary.head(25)
        n_symbols = len(top_25)
        total_share = top_25.select(pl.col("value_share").sum()).item()
        symbol_filtered = SYMBOL is not None

        # 转为 pandas 后绘图。
        top_25_pd = top_25.to_pandas()

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.bar(range(len(top_25_pd)), top_25_pd["value_share"], color="darkblue")
        ax.set_xticks(range(len(top_25_pd)))
        ax.set_xticklabels(top_25_pd["ticker"], rotation=45, ha="right")
        if symbol_filtered:
            ax.set_title(
                f"Traded Value (filtered to SYMBOL={SYMBOL} — "
                f"single-symbol drilldown, see notebook header)"
            )
        else:
            ax.set_title(f"Top {n_symbols} Symbols by Traded Value ({total_share:.1%} of total)")
        ax.set_xlabel("Symbol")
        ax.set_ylabel("Share of Dollar Volume")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1%}"))
        plt.tight_layout()
        plt.show()

        if symbol_filtered:
            print(
                f"\nSingle-symbol drilldown: SYMBOL={SYMBOL} accounts "
                f"for {total_share:.1%} of traded dollar volume within the filtered slice."
            )
        else:
            print(
                f"\nTop {n_symbols} symbols account for {total_share:.1%} of traded dollar volume"
            )

# %% [markdown]
# ## 8. 成交特征（补全后的数据）
#
# 使用 Notebook 01 补全后的 E/C 消息，在订单层面分析成交方向、成交价格与价格改善。

# %%
# 加载补全后的成交数据。必须按 `stock_locate` 筛选，避免将全日全市场数据载入内存。
ENRICHED_DIR = MESSAGE_DIR / "enriched"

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
    print(f"Enriched data not found at {ENRICHED_DIR}")
    print("Run notebook 01 enrichment step to generate this data.")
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
# ### 成交特征总结
#
# 补全后的成交数据表明：
#
# 1. **买卖方向平衡**：买卖成交笔数大致平衡，但成交量可能不同；知情交易通常具有方向性。
#
# 2. **价格改善（C 消息）**：大多数隐藏订单在限价附近成交，价格改善或不利偏差通常较小。
#
# 3. **订单归因**：将成交记录 Join 回原订单后，可以追踪完整生命周期并分析执行质量。

# %% [markdown]
# ## 核心要点
#
# ### 订单生命周期统计
#
# | 指标 | 典型值 | 含义 |
# |------|--------|------|
# | **撤单率** | 约 96% | 大多数可见流动性都是虚幻的 |
# | **撤单时间中位数** | 小于 1 秒 | 报价持续更新 |
# | **成交率** | 约 4% | 只有少部分订单成交 |
# | **成交量集中度** | 前 25 只股票占主导 | 重点研究高流动性标的 |
#
# ### 对交易的含义
#
# 1. **不要轻信展示流动性**：其中大部分会在你与之成交前消失。
#
# 2. **速度很重要**：能够成交的订单会迅速成交，陈旧订单则会被撤销。
#
# 3. **做市是动态过程**：约 96% 的撤单率反映了持续的报价更新。
#
# 4. **逆向选择**：实际成交的订单可能被知情交易者“狙击”。
#
# ### 后续内容
#
# - **Notebook 05**：`trading_activity_overview`，分析消息数量与成交量集中度。
# - **Notebook 06**：`intraday_patterns`，分析成交量和波动率的 U 形模式。
# - **第 8 章**：根据订单流数据构建预测特征。
#
# ---
#
# **参考文献**：Harris, L. (2003). *Trading and Exchanges: Market Microstructure for Practitioners*.
# Oxford University Press.
#
# ---

# %% [markdown]
# ## 9. 全市场订单生命周期统计
#
# 上述单股票分析刻画 AAPL 的订单动态。本节对全部约 1.866 亿笔订单（A+F 消息）
# 计算相同的等待时间指标，得到第 3 章引用的全市场统计结果。

# %%
# 计算全市场 termination 与成交等待时间。为控制内存，只加载
# `(order_reference_number, timestamp)`，不按股票筛选。
if HAS_MESSAGE_DATA:
    import time as _time

    print("Loading market-wide order data (A+F, D, E messages)...")
    _t0 = _time.time()

    # 加载全部 Add Order（A + F），不按股票筛选。
    _adds_a = pl.scan_parquet(MESSAGE_DIR / "A" / "*.parquet").select(
        pl.col("order_reference_number").alias("order"),
        pl.col("timestamp").alias("submitted"),
    )
    _adds_f = pl.scan_parquet(MESSAGE_DIR / "F" / "*.parquet").select(
        pl.col("order_reference_number").alias("order"),
        pl.col("timestamp").alias("submitted"),
    )
    _all_adds = pl.concat([_adds_a, _adds_f])
    _n_total = _all_adds.select(pl.len()).collect().item()
    print(f"Total Add orders (A+F): {_n_total:,} ({_time.time() - _t0:.1f}s)")

    # --- 到 Delete 事件的时间 ---
    print("\nComputing time-to-cancellation...")
    _t1 = _time.time()
    _all_deletes = (
        pl.scan_parquet(MESSAGE_DIR / "D" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("deleted"),
        )
        .group_by("order")
        .agg(pl.col("deleted").min())
    )
    _cancel_times = (
        _all_adds.join(_all_deletes, on="order", how="inner")
        .with_columns(
            (pl.col("deleted") - pl.col("submitted")).dt.total_nanoseconds().alias("cancel_ns")
        )
        .select("cancel_ns")
        .collect()
    )
    _ct = _cancel_times["cancel_ns"].cast(pl.Float64) / 1e9
    _n_cancelled = len(_cancel_times)
    print(f"Orders with delete events: {_n_cancelled:,} ({_time.time() - _t1:.1f}s)")

    _within_500ms = (_ct < 0.5).mean()
    _within_1s = (_ct < 1.0).mean()
    _within_10s = (_ct < 10.0).mean()
    _median_cancel = _ct.median()

    print(f"\nTime to Cancellation (market-wide, {_n_cancelled:,} orders):")
    print(f"  Within 500ms:    {_within_500ms:.1%}")
    print(f"  Within 1 second: {_within_1s:.1%}")
    print(f"  Within 10 seconds: {_within_10s:.1%}")
    print(f"  Median: {_median_cancel:.2f}s")
    del _cancel_times, _ct

    # --- 到首次成交的时间 ---
    print("\nComputing time-to-execution...")
    _t2 = _time.time()
    _all_execs = (
        pl.scan_parquet(MESSAGE_DIR / "E" / "*.parquet")
        .select(
            pl.col("order_reference_number").alias("order"),
            pl.col("timestamp").alias("executed"),
        )
        .group_by("order")
        .agg(pl.col("executed").min())
    )
    _exec_times = (
        _all_adds.join(_all_execs, on="order", how="inner")
        .with_columns(
            (pl.col("executed") - pl.col("submitted")).dt.total_nanoseconds().alias("exec_ns")
        )
        .select("exec_ns")
        .collect()
    )
    _et = _exec_times["exec_ns"].cast(pl.Float64) / 1e9
    _n_executed = len(_exec_times)
    print(f"Orders with execution events: {_n_executed:,} ({_time.time() - _t2:.1f}s)")

    _within_1ms = (_et < 0.001).mean()
    _median_exec = _et.median()
    _over_40min = (_et > 2400).mean()

    print(f"\nTime to Execution (market-wide, {_n_executed:,} orders):")
    print(f"  Within 1ms: {_within_1ms:.1%}")
    print(f"  Median: {_median_exec:.1f}s")
    print(f"  Over 40 minutes: {_over_40min:.1%}")
    del _exec_times, _et

    print(f"\nTotal runtime: {_time.time() - _t0:.1f}s")

# %% [markdown]
# **全市场结果**与本章引用的数据一致：
# - 41% 的撤单在 500 毫秒内发生，50% 在 1 秒内，80% 在 10 秒内；
# - 撤单时间中位数约为 1 秒；
# - 10% 的首次成交在 1 毫秒内发生，中位数约为 6 秒，1% 等待超过 40 分钟。
#
# 这些分布反映了算法做市的特征：报价与撤回通常在亚秒级完成，而最终成交的挂单可能
# 需要等待更长时间。

# %% [markdown]
# ---
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
