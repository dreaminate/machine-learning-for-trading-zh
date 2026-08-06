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
# # 交易活动概览：NASDAQ 市场结构
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 建立本章所需的全市场 ITCH 背景：统计消息类型构成、股票间成交金额集中度，并生成
# `06_itch_intraday_patterns` 与 `07_itch_stylized_facts` 共用的标准补全成交 Parquet。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 统计多日样本中的 ITCH 消息类型，并比较新增、撤单和成交消息的相对频率；
# - 将 `E`/`C`/`X` 消息与 R 消息提供的 `stock_locate → stock` 目录、A/F
#   Add Order 属性及 U Replace 链 Join，构建可归属到股票的成交表；
# - 量化股票池成交金额的 Pareto 式集中度。
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”，其中全市场统计段落引用本 Notebook。
#
# ## 前置条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 中存在已解析的
#   ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成；
# - Notebook 06 和 07 将读取本 Notebook 写入
#   `output/ch03/nasdaq_itch/trading_activity/` 的标准成交表。
#
# ---

# %% [markdown]
# ## 1. 环境准备与配置

# %%
"""使用 TotalView-ITCH 数据概览 NASDAQ 交易活动。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl
import pyarrow.dataset as ds
import seaborn as sns
from IPython.display import display

from data import load_nasdaq_itch
from utils.paths import get_output_dir

sns.set_style("whitegrid")

# %% tags=["parameters"]
# 生产规模默认值。
MAX_ROWS = 0

# %%
# 统一输出目录结构；所有 ITCH 相关结果放在同一个章节目录下。
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")

# 输入：标准加载路径中的已解析消息。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：本 Notebook 的分析结果；成交汇总供 Notebook 06 和 07 使用。
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROW_LIMIT = MAX_ROWS or None

print(f"Input directory (messages): {MESSAGE_DIR}")
print(f"Output directory (analysis): {OUTPUT_DIR}")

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


# %% [markdown]
# ## 2. 按类型统计消息数量
#
# 每类消息存放在独立的 Parquet 子目录中。本节统计数据集中各类消息的数量。


# %%
def count_parquet_rows(base_dir: Path) -> dict[str, int]:
    """
    统计各 Parquet 子目录中的总行数，即消息数量。

    参数：
        base_dir：包含 A/、C/、E/ 等子目录的基础目录。

    返回：
        子目录名称（例如 `A`）到总行数的映射。
    """
    message_counts = {}
    for sub in sorted(base_dir.iterdir()):
        if sub.is_dir():
            try:
                dset = ds.dataset(sub.as_posix(), format="parquet")
                total_rows = sum(frag.metadata.num_rows for frag in dset.get_fragments())
                message_counts[sub.name] = total_rows
            except (OSError, FileNotFoundError) as e:
                print(f"Error reading {sub.name}: {e}")
            except Exception as e:
                # 记录非预期错误，便于调试。
                print(f"Unexpected error reading {sub.name}: {type(e).__name__}: {e}")
    return message_counts


# %%
if HAS_MESSAGE_DATA:
    message_summary = count_parquet_rows(MESSAGE_DIR)

    # matplotlib 在此使用 pandas 输入，因此先转换。
    import pandas as pd

    fig, ax = plt.subplots(figsize=(8, 5))
    pd.Series(message_summary).sort_values().plot.barh(ax=ax)
    ax.set_title("Message Counts by Type")
    ax.set_xlabel("Number of Messages")
    plt.tight_layout()
    plt.show()

    # 输出汇总。
    print("\nMessage Type Summary:")
    for msg_type, count in sorted(message_summary.items(), key=lambda x: -x[1]):
        print(f"  {msg_type}: {count:>12,}")

# %% [markdown]
# ### 消息类型参考
#
# | 类型 | 名称 | 含义 |
# |------|------|------|
# | **A** | Add Order | 新限价委托进入订单簿 |
# | **F** | Add Order (Attributed) | 与 A 相同，并包含市场参与者 ID |
# | **E** | Order Executed | 订单部分或全部成交 |
# | **C** | Order Executed w/Price | 以不同价格成交 |
# | **X** | Order Cancel | 部分撤单 |
# | **D** | Order Delete | 从订单簿中完全删除订单 |
# | **P** | Trade | 非展示成交 |
# | **Q** | Cross Trade | 开盘或收盘集合竞价成交 |

# %% [markdown]
# ## 4. 成交归属：补全 E/C 消息
#
# E（Order Executed）和 C（Order Executed with Price）消息包含 `stock_locate`，
# 但不含股票代码。通过以下 Join 补全字段：
#
# 1. **R 消息**：`stock_locate → stock` 映射，用于基础归属；
# 2. **A/F 消息**：`order_ref → (price, side)`，用于执行质量分析。
#
# 补全后可以按股票代码筛选成交，并分析执行质量。
#
# **说明**：补全操作在 Notebook 05 执行，而不是 Notebook 01。结果保存到
# `messages/enriched/`，供需要股票层面成交数据的 Notebook 04、06、07 复用。


# %%
def _build_stock_directory(message_dir: Path) -> pl.DataFrame | None:
    """从 R（Stock Directory）消息加载 `stock_locate → stock` 映射。"""
    r_path = message_dir / "R"
    if not r_path.exists():
        print("No R (Stock Directory) messages found. Cannot enrich.")
        return None

    print("Building stock_locate -> stock mapping from R messages...")
    stock_directory = (
        pl.scan_parquet(r_path / "*.parquet").select("stock_locate", "stock").collect()
    )
    print(f"  {len(stock_directory):,} stocks in directory")
    return stock_directory


# %% [markdown]
# ### 构建订单属性
# 根据 A/F 消息，将订单引用号映射到价格、方向与股票代码。


# %%
def _build_order_attrs(message_dir: Path) -> pl.DataFrame | None:
    """根据 A/F 消息构建 `order_ref → (price, side, stock)` 映射。"""
    print("Building order_ref -> attributes mapping from A/F messages...")

    a_path = message_dir / "A"
    if not a_path.exists():
        print("No A (Add Order) messages found. Cannot enrich.")
        return None

    orders_a = pl.scan_parquet(a_path / "*.parquet").select(
        "order_reference_number",
        "price",
        "buy_sell_indicator",
        "stock",
    )

    # F 消息结构相同，并额外包含参与者归属信息（MPID）。
    f_path = message_dir / "F"
    if f_path.exists() and list(f_path.glob("*.parquet")):
        orders_f = pl.scan_parquet(f_path / "*.parquet").select(
            "order_reference_number",
            "price",
            "buy_sell_indicator",
            "stock",
        )
        order_attrs = pl.concat([orders_a, orders_f]).collect()
    else:
        order_attrs = orders_a.collect()

    print(f"  {len(order_attrs):,} orders with attributes")
    return order_attrs


# %% [markdown]
# ### 应用订单替换关系
# 纳入 U（Replace）消息，使新订单引用号继承原订单属性。


# %%
def _apply_replacements(message_dir: Path, order_attrs: pl.DataFrame) -> pl.DataFrame:
    """纳入 U（Replace）消息，使 `new_order_ref` 继承原订单属性。"""
    u_path = message_dir / "U"
    if not (u_path.exists() and list(u_path.glob("*.parquet"))):
        return order_attrs

    print("Processing U (Replace) messages for order lineage...")
    replacements = (
        pl.scan_parquet(u_path / "*.parquet")
        .select(
            "original_order_reference_number",
            "new_order_reference_number",
            "price",  # U 消息包含更新后的价格。
        )
        .collect()
    )

    # 对每条替换消息查找原订单属性。
    replaced = (
        replacements.join(
            order_attrs.select("order_reference_number", "buy_sell_indicator", "stock"),
            left_on="original_order_reference_number",
            right_on="order_reference_number",
            how="left",
        )
        .select(
            pl.col("new_order_reference_number").alias("order_reference_number"),
            "price",  # 使用 U 消息中的新价格。
            "buy_sell_indicator",
            "stock",
        )
        .drop_nulls()
    )

    print(f"  {len(replaced):,} replacement orders tracked")
    return pl.concat([order_attrs, replaced])


# %% [markdown]
# ### 补全 E 消息
# 为 Order Executed 消息添加股票代码与订单属性。


# %%
def _enrich_e_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame, order_attrs: pl.DataFrame
) -> int | None:
    """为 E（Order Executed）消息补充股票代码与订单属性。"""
    e_path = message_dir / "E"
    if not e_path.exists():
        return None

    print("Enriching E (Order Executed) messages...")
    executions_e = pl.scan_parquet(e_path / "*.parquet").collect()

    # 通过 `stock_locate` Join 股票代码。
    enriched_e = executions_e.join(stock_directory, on="stock_locate", how="left")

    # Join 订单属性，即价格与方向。
    enriched_e = enriched_e.join(
        order_attrs.select(
            "order_reference_number",
            pl.col("price").alias("order_price"),
            pl.col("buy_sell_indicator").alias("side"),
        ),
        on="order_reference_number",
        how="left",
    )

    # E 消息按订单限价成交。
    enriched_e = enriched_e.with_columns(pl.col("order_price").alias("execution_price"))

    enriched_e.write_parquet(enriched_dir / "E.parquet")
    matched = enriched_e.filter(pl.col("stock").is_not_null()).height
    count = len(enriched_e)
    print(f"  {count:,} executions enriched ({matched:,} with stock match)")
    return count


# %% [markdown]
# ### 补全 C 消息
# 为 Order Executed with Price 消息添加股票代码与订单属性。


# %%
def _enrich_c_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame, order_attrs: pl.DataFrame
) -> int | None:
    """补全 C（Order Executed with Price）消息，并计算价格改善。"""
    c_path = message_dir / "C"
    if not c_path.exists():
        return None

    print("Enriching C (Order Executed with Price) messages...")
    executions_c = pl.scan_parquet(c_path / "*.parquet").collect()

    enriched_c = executions_c.join(stock_directory, on="stock_locate", how="left")

    enriched_c = enriched_c.join(
        order_attrs.select(
            "order_reference_number",
            pl.col("price").alias("order_price"),
            pl.col("buy_sell_indicator").alias("side"),
        ),
        on="order_reference_number",
        how="left",
    )

    # C 消息包含 `execution_price`，可据此计算价格改善。
    enriched_c = enriched_c.with_columns(
        (pl.col("execution_price").cast(pl.Int64) - pl.col("order_price").cast(pl.Int64)).alias(
            "price_improvement_raw"
        )
    )

    enriched_c.write_parquet(enriched_dir / "C.parquet")
    count = len(enriched_c)
    print(f"  {count:,} executions with price enriched")
    return count


# %% [markdown]
# ### 补全 X 消息
# 为 Order Cancel 消息添加股票代码。


# %%
def _enrich_x_messages(
    message_dir: Path, enriched_dir: Path, stock_directory: pl.DataFrame
) -> int | None:
    """为 X（Order Cancel）消息补充股票代码。"""
    x_path = message_dir / "X"
    if not x_path.exists():
        return None

    print("Enriching X (Order Cancel) messages...")
    cancels = pl.scan_parquet(x_path / "*.parquet").collect()

    enriched_x = cancels.join(stock_directory, on="stock_locate", how="left")

    enriched_x.write_parquet(enriched_dir / "X.parquet")
    count = len(enriched_x)
    print(f"  {count:,} cancellations enriched")
    return count


# %% [markdown]
# ### 补全成交相关消息
# 编排 E/C/X 消息补全流程，加入股票代码与订单属性。


# %%
def enrich_execution_messages(message_dir: Path) -> dict[str, int]:
    """
    为 E/C/X 消息补充股票代码与订单属性。

    生成补全后的 Parquet 文件，可用于：
    - 按股票代码筛选成交；
    - 比较成交价与限价，分析执行质量；
    - 按订单特征分析成交率。

    返回各类型补全消息的数量。
    """
    enriched_dir = message_dir / "enriched"
    enriched_dir.mkdir(exist_ok=True)

    stock_directory = _build_stock_directory(message_dir)
    if stock_directory is None:
        return {}

    order_attrs = _build_order_attrs(message_dir)
    if order_attrs is None:
        return {}
    order_attrs = _apply_replacements(message_dir, order_attrs)

    counts = {}
    for label, fn in [
        ("E", lambda: _enrich_e_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("C", lambda: _enrich_c_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("X", lambda: _enrich_x_messages(message_dir, enriched_dir, stock_directory)),
    ]:
        result = fn()
        if result is not None:
            counts[label] = result

    print(f"\nEnriched files saved to: {enriched_dir}")
    return counts


# %%
# 已解析数据存在但补全文件不存在时，执行补全流程。
if HAS_MESSAGE_DATA and (MESSAGE_DIR / "R").exists():
    enriched_dir = MESSAGE_DIR / "enriched"
    # 检查补全流程是否已经执行。
    if not (enriched_dir / "E.parquet").exists():
        print("Running execution enrichment...")
        enrichment_counts = enrich_execution_messages(MESSAGE_DIR)
        print("\n=== Enrichment Summary ===")
        for msg_type, count in enrichment_counts.items():
            print(f"  {msg_type}: {count:,} messages")
    else:
        print(f"Enriched files already exist in {enriched_dir}")
        print("  Delete the directory and re-run to regenerate.")

# %% [markdown]
# ## 5. 按股票统计成交量与成交金额
#
# 分析以下实际成交消息：
# - `C`：带价格的订单执行消息（Order Executed with Price）；
# - `E`：订单执行消息（Order Executed）；
# - `P`：普通成交（Trade）；
# - `Q`：交叉成交（Cross Trade）。


# %%
def _unify_columns(df: pl.DataFrame, msg_type: str) -> pl.DataFrame | None:
    """将不同 ITCH 消息类型的列名统一为公共 schema。"""
    cols = {c.lower(): c for c in df.columns}

    # 统一 `shares` 列。
    if "executed_shares" in cols:
        df = df.with_columns(pl.col(cols["executed_shares"]).cast(pl.Float64).alias("shares"))
    elif "shares" in cols:
        df = df.with_columns(pl.col(cols["shares"]).cast(pl.Float64).alias("shares"))
    else:
        return None

    # 统一 `price` 列。
    if "execution_price" in cols:
        df = df.with_columns(pl.col(cols["execution_price"]).cast(pl.Float64).alias("price"))
    elif "cross_price" in cols:
        df = df.with_columns(pl.col(cols["cross_price"]).cast(pl.Float64).alias("price"))
    elif "price" in cols:
        df = df.with_columns(pl.col(cols["price"]).cast(pl.Float64).alias("price"))
    else:
        return None

    # 处理时间戳。
    if "timestamp" in cols:
        df = df.with_columns(pl.col(cols["timestamp"]).alias("timestamp"))

    # 处理股票代码，原列名可能是 `stock` 或 `ticker`。
    if "ticker" in cols:
        df = df.with_columns(pl.col(cols["ticker"]).alias("ticker"))
    elif "stock" in cols:
        df = df.with_columns(pl.col(cols["stock"]).alias("ticker"))
    else:
        return None

    df = df.with_columns(pl.lit(msg_type).alias("msg_type"))

    keep_cols = ["timestamp", "ticker", "shares", "price", "msg_type"]
    existing = [c for c in keep_cols if c in df.columns]
    return df.select(existing)


# %% [markdown]
# ### 加载单一消息类型
# 从补全后或原始 Parquet 文件加载一类 ITCH 成交消息。


# %%
def _load_single_msg_type(
    base_dir: Path, msg_type: str, max_rows: int | None
) -> pl.DataFrame | None:
    """加载一种 ITCH 成交消息类型：C、E、P 或 Q。"""
    enriched_file = base_dir / "enriched" / f"{msg_type}.parquet"
    msg_folder = base_dir / msg_type

    try:
        if enriched_file.exists():
            lf = pl.scan_parquet(enriched_file)
            if max_rows:
                lf = lf.head(max_rows)
            df = lf.collect()
        elif msg_folder.is_dir():
            lf = pl.scan_parquet(msg_folder / "*.parquet")
            if max_rows:
                lf = lf.head(max_rows)
            df = lf.collect()
        else:
            return None

        if len(df) == 0:
            return None

        return _unify_columns(df, msg_type)

    except (OSError, FileNotFoundError, pl.exceptions.ComputeError) as e:
        print(f"Error loading {msg_type}: {e}")
    except Exception as e:
        print(f"Unexpected error loading {msg_type}: {type(e).__name__}: {e}")
    return None


# %% [markdown]
# ### 规范化成交数据
# 合并成交 DataFrame，清理股票代码，规范化 ITCH 价格并计算成交金额。


# %%
def _normalize_trades(trades: list[pl.DataFrame], type_counts: dict[str, int]) -> pl.DataFrame:
    """合并成交 DataFrame，清理股票代码，规范化价格并计算金额。"""
    all_trades = pl.concat(trades)
    all_trades = all_trades.drop_nulls(subset=["ticker", "shares", "price"])

    # 去除 ITCH 股票代码的填充空格；该字段为固定 8 字符宽度。
    all_trades = all_trades.with_columns(pl.col("ticker").str.strip_chars().alias("ticker"))

    # 将 ITCH price4 格式除以 10000。仅当价格中位数大于 10000、看起来仍为缩放整数时
    # 执行规范化。
    median_price = all_trades.select(pl.col("price").median()).item()
    if median_price is not None and median_price > 10000:
        all_trades = all_trades.with_columns((pl.col("price") / 10000).alias("price"))

    all_trades = all_trades.with_columns((pl.col("shares") * pl.col("price")).alias("value"))

    # 输出消息类型构成。
    if type_counts:
        print("Execution message type breakdown:")
        for mt, count in sorted(type_counts.items()):
            print(f"  {mt}: {count:>12,}")

    return all_trades


# %% [markdown]
# ### 加载成交
# 加载并合并 C、E、P、Q 消息，构造统一成交 DataFrame。


# %%
def load_executions(base_dir: Path, max_rows: int | None = None) -> pl.DataFrame:
    """
    使用 Polars 加载 C、E、P、Q 类型的成交数据。

    对 E 和 C 消息优先使用含股票代码的补全文件。P/Q 本身包含 `stock`，使用原始文件。

    返回包含 `timestamp`、`ticker`、`shares`、`price`、`value`、`msg_type` 的
    DataFrame。
    """
    trades = []
    type_counts = {}

    for msg_type in ["C", "E", "P", "Q"]:
        df = _load_single_msg_type(base_dir, msg_type, max_rows)
        if df is not None:
            type_counts[msg_type] = len(df)
            trades.append(df)

    if not trades:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime,
                "ticker": pl.Utf8,
                "shares": pl.Float64,
                "price": pl.Float64,
                "value": pl.Float64,
                "msg_type": pl.Utf8,
            }
        )

    return _normalize_trades(trades, type_counts)


# %%
if HAS_MESSAGE_DATA:
    trade_df = load_executions(MESSAGE_DIR, max_rows=ROW_LIMIT)
    print(f"\nLoaded {len(trade_df):,} trades total")
    print(trade_df.schema)

    # 价格合理性检查。ITCH 价格可能按 1/10000 缩放；解析器应已换算为美元，这里使用
    # 样例统计进行确认。
    if "price" in trade_df.columns and len(trade_df) > 0:
        price_stats = trade_df.select(
            [
                pl.col("price").min().alias("min"),
                pl.col("price").median().alias("median"),
                pl.col("price").max().alias("max"),
            ]
        ).row(0, named=True)
        print("\nPrice sanity check (should be plausible dollar values):")
        print(
            f"  Min: ${price_stats['min']:.2f}, Median: ${price_stats['median']:.2f}, Max: ${price_stats['max']:.2f}"
        )
        if price_stats["median"] > 100000:
            print("  WARNING: Prices appear scaled - check parser normalization!")

    # 检查时间戳类型。
    if "timestamp" in trade_df.columns and len(trade_df) > 0:
        ts_dtype = trade_df.schema["timestamp"]
        print(f"\nTimestamp dtype: {ts_dtype}")
        # 在 Polars 中通过 `base_type` 检查 dtype。
        is_datetime = (
            ts_dtype.base_type() == pl.Datetime if hasattr(ts_dtype, "base_type") else False
        )
        if not is_datetime:
            print("  WARNING: Timestamps may need conversion for time-based analysis")

    print("\nSample trades:")
    display(trade_df.head().to_pandas())

# %% [markdown]
# ### 4.1 按股票汇总成交
#
# 汇总成交股数与美元金额，观察哪些股票主导市场活动。

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    trade_summary = trade_df.group_by("ticker").agg(
        [
            pl.col("shares").sum().alias("total_shares"),
            pl.col("value").sum().alias("total_value"),
            pl.col("shares").count().alias("trade_count"),
        ]
    )

    # 计算各股票的成交金额和成交量占比。
    total_value = trade_summary.select(pl.col("total_value").sum()).item()
    total_shares = trade_summary.select(pl.col("total_shares").sum()).item()

    trade_summary = trade_summary.with_columns(
        [
            (pl.col("total_value") / total_value).alias("share_of_value"),
            (pl.col("total_shares") / total_shares).alias("share_of_volume"),
        ]
    )

    trade_summary = trade_summary.sort("total_value", descending=True)

    print("Top 10 Tickers by Dollar Volume:")
    display(trade_summary.head(10).to_pandas())

    # 集中度分析。
    top_50 = trade_summary.head(50)
    sum_top_50 = top_50.select(pl.col("share_of_value").sum()).item()
    print(f"\nConcentration: Top 50 tickers account for {sum_top_50:.1%} of total dollar volume")

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    # 绘制累计集中度曲线。
    cum_val = trade_summary.select(pl.col("share_of_value").cum_sum()).to_series().to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(len(cum_val)), cum_val, linewidth=2)
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.7, label="50% of value")
    ax.axhline(0.8, color="orange", linestyle="--", alpha=0.7, label="80% of value")

    # 计算覆盖 50% 和 80% 成交金额所需的股票数量。
    n_50 = np.searchsorted(cum_val, 0.5) + 1
    n_80 = np.searchsorted(cum_val, 0.8) + 1

    ax.axvline(n_50, color="red", linestyle=":", alpha=0.5)
    ax.axvline(n_80, color="orange", linestyle=":", alpha=0.5)

    ax.set_title("Concentration of Traded Value Across Tickers")
    ax.set_ylabel("Cumulative Share of Dollar Volume")
    ax.set_xlabel("Ticker Rank by Value")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.legend()
    ax.set_xlim(0, min(500, len(cum_val)))
    sns.despine()
    plt.tight_layout()
    plt.show()

    print(f"Tickers needed for 50% of value: {n_50}")
    print(f"Tickers needed for 80% of value: {n_80}")

# %% [markdown]
# **主要发现**：少量股票贡献了大部分成交金额。这是股票市场常见的集中现象，交易活动
# 主要由少数高流动性股票贡献。

# %% [markdown]
# ## 保存下游 Notebook 所需结果
#
# 保存成交汇总，供 `06_itch_intraday_patterns` 和 `07_itch_stylized_facts` 使用。

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    # 保存下游 Notebook 使用的成交汇总。
    output_path = OUTPUT_DIR / "trade_summary.parquet"
    trade_summary.write_parquet(output_path)
    print(f"Saved trade summary to {output_path}")

    # 保存 Notebook 06/07 使用的标准成交表。该表是成交提取的唯一标准来源；如有补全
    # 后的 E/C 文件，则优先使用。
    trades_path = OUTPUT_DIR / "trades.parquet"
    trade_df.write_parquet(trades_path)
    print(f"Saved canonical trades to {trades_path}")
    print(f"  {len(trade_df):,} trades across {trade_df['ticker'].n_unique():,} tickers")

# %% [markdown]
# ## 要点
#
# 1. **消息规模**：ITCH 每日产生数亿条消息。
# 2. **集中度**：少量股票主导市场交易活动。
# 3. **前 50 只股票**：贡献接近一半的总成交金额。
#
# **下一节**：`06_itch_intraday_patterns` 分析日内时段模式。
#
# ---
#
# ## 参考文献
#
# Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
# *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
# Cambridge University Press.
# [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
