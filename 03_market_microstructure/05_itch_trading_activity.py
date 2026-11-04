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
# <a id="trading-activity-overview-nasdaq-market-structure"></a>
#
# # 交易活动概览：NASDAQ 市场结构
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 建立本章所需的全市场 ITCH 背景：统计消息类型构成、股票间成交金额集中度，并生成
# `06_itch_intraday_patterns` 与 `07_itch_stylized_facts` 共用的标准补全成交 Parquet。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 统计多日样本中的 ITCH 消息类型，并比较新增、撤单和成交消息的相对频率；
# - 将 `E`/`C`/`X` 消息与基于 `R` 的 `stock_locate → stock` 目录、`A`/`F`
#   新增订单属性（含 `U` 替换谱系）连接起来，构建可归属到股票的成交表；
# - 量化股票池成交金额的 Pareto 式集中度。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# 第 §3.3 节“从原始消息到限价订单簿”中市场整体统计段落引用了本 Notebook。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 已解析的 ITCH 消息 Parquet，位于 `data/equities/market/microstructure/nasdaq_itch/messages/`
#   （由 `01_itch_parser` 或 Rust 解析器生成）；
# - Notebook 06 和 07 会读取本 Notebook 写入
#   `03_market_microstructure/output/nasdaq_itch/trading_activity/` 的标准成交表。
#
# ---

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 环境准备与配置

# %%
"""使用 TotalView-ITCH 数据概览 NASDAQ 交易活动。"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
from IPython.display import display
from itch_message_specs import MESSAGE_SPECS

from data import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `MAX_ROWS` 限制每种消息类型的读取行数；设为 0 表示读取全部行，仓库记录的运行采用这一设置。设置较小的上限可在
# 几秒内运行相同的代码路径。
#
# `REBUILD_ENRICHED` 决定是否重新生成下方的增强数据文件。文件体积较大，生成需要几分钟，因此已有这些文件的读者可以
# 跳过该步骤；仓库记录的运行会重新生成，因为从缓存读取的结果并不等于 Notebook 自行复现的结果。

# %% tags=["parameters"]
MAX_ROWS = 0
REBUILD_ENRICHED = True

# %%
NASDAQ_ITCH_OUTPUT = get_output_dir(3, "nasdaq_itch")
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = NASDAQ_ITCH_OUTPUT / "trading_activity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ENRICHED_DIR = NASDAQ_ITCH_OUTPUT / "enriched"

ROW_LIMIT = MAX_ROWS or None

print(f"Input directory (messages):  {display_path(MESSAGE_DIR)}")
print(f"Output directory (analysis): {display_path(OUTPUT_DIR)}")

if not MESSAGE_DIR.exists():
    print(f"Message directory not found: {display_path(MESSAGE_DIR)}")
    print("Run 01_itch_parser first to parse ITCH data.")
    available = []
else:
    available = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
    print(f"Available message types: {available}")

# 检查是否存在可分析的消息数据。
HAS_MESSAGE_DATA = len(available) > 0

if not HAS_MESSAGE_DATA:
    raise RuntimeError(
        "No parsed ITCH message data found.\n"
        "This notebook requires output from 01_itch_parser (full parse ~60min).\n"
        f"Expected directory: {display_path(MESSAGE_DIR)}"
    )


# %% [markdown]
# <a id="2-counting-messages-by-type"></a>
#
# ## 2. 按类型统计消息
#
# 每类消息存放在独立的 Parquet 子目录中。本节统计数据集中各类消息的数量。


# %%
def count_parquet_rows(base_dir: Path) -> dict[str, int]:
    """统计各 ITCH 消息类型的行数。

    只统计 ITCH 规范定义的单字母代码，因此其他工具遗留在存储中的目录不会被误画成交易场所发布的消息类型。

    参数：
        base_dir：包含 A/、C/、E/ 等子目录的目录。

    返回：
        从消息类型代码到总行数的映射。
    """
    message_counts = {}
    for path in sorted(base_dir.iterdir()):
        if not path.is_dir() or path.name not in MESSAGE_SPECS:
            continue
        try:
            dset = ds.dataset(path.as_posix(), format="parquet")
            message_counts[path.name] = sum(frag.metadata.num_rows for frag in dset.get_fragments())
        except (OSError, ValueError) as exc:
            print(f"Could not read {path.name}: {type(exc).__name__}: {exc}")
    return message_counts


# %%
if HAS_MESSAGE_DATA:
    message_summary = count_parquet_rows(MESSAGE_DIR)
    labelled = {f"{code}  {MESSAGE_SPECS[code]['name']}": n for code, n in message_summary.items()}

    fig, ax = plt.subplots(figsize=(9, 6))
    pd.Series(labelled).sort_values().plot.barh(ax=ax, color=COLORS["blue"])
    ax.set_xscale("log")
    ax.set_title("Messages published per ITCH message type")
    ax.set_xlabel("Messages (log scale)")
    ax.set_ylabel("")
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per ITCH message type, labelled with its letter code and name and sorted with the most numerous type at the top and the rarest at the bottom. The horizontal axis counts messages on a logarithmic scale, so single-digit counts and counts in the hundreds of millions are both readable on the same chart.",
    )

    print("Message counts:")
    for msg_type, count in sorted(message_summary.items(), key=lambda x: -x[1]):
        print(f"  {msg_type} {MESSAGE_SPECS[msg_type]['name']:<28}: {count:>12,}")

# %% [markdown]
# <a id="message-type-reference"></a>
#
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
# <a id="3-execution-attribution-enriching-ec-messages"></a>
#
# ## 3. 成交归属：补全 E/C 消息
#
# E（Order Executed）和 C（Order Executed with Price）消息包含 `stock_locate`，但不含股票代码。通过以下连接补全字段：
#
# 1. **R 消息**：`stock_locate → stock` 映射，用于基础归属；
# 2. **A/F 消息**：`order_ref → (price, side)`，用于执行质量分析。
#
# 补全后可以按股票代码筛选成交，并分析执行质量。
#
# 结果写入 `03_market_microstructure/output/nasdaq_itch/enriched/`，供
# `04_itch_order_lifecycle_analysis` 和 `07_itch_stylized_facts` 读取，因此本章只需执行一次连接，而不必重复三次。
# 由于这些文件由本 Notebook 派生生成，所以放在本章的输出目录中，而不是已解析消息旁边。消息存储位置由读者挂载到
# `ML4T_DATA_PATH` 的目录决定，例如共享检出目录、同步文件夹或只读挂载目录。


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
# <a id="build-order-attributes"></a>
#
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
# <a id="follow-the-replace-chains"></a>
#
# ### 跟踪替换链
#
# `U` 消息会撤销一个订单编号并生成另一个编号；新编号不会出现在新增消息中，因此仅凭新增消息无法为引用该编号的成交
# 分配股票。只解析一跳还不够：在 `A → U → U` 链中，只有先解析第一个 `U`，才能确定第二个 `U` 的来源；替换链可能
# 有多层。
#
# 若每次只沿链解析一跳，就需要执行与最长链等长的轮数；完整交易日中最长链约有一万层，因为做市商可能整场持续改写同一
# 报价。因此这里采用指针倍增来压缩替换链：每轮将每个编号记录的父编号替换为*其父编号*，使剩余链深减半。即使链长
# 达一万，也只需 14 轮，而不是一万轮。
#
# 当每个编号都指向其链条起点的新增消息后，买卖方向和股票代码取自该新增消息，价格则取自 `U` 消息，因为它表示替换
# 报价所用的价格。仍无法解析的记录会被报告，而不会被静默丢弃。
#
# 轮数上限用于阻止循环引用。每轮都会使指针覆盖的链深翻倍，因此 40 轮已足以覆盖任何订单簿都不可能出现的链长；若
# 运行达到上限，说明编号之间形成了循环引用，而非真的存在极长链。


# %%
MAX_REPLACEMENT_PASSES = 40


def _apply_replacements(message_dir: Path, order_attrs: pl.DataFrame) -> pl.DataFrame:
    """解析 U（Replace）替换链，使每个新订单编号都能继承其订单属性。

    使用指针倍增压缩每条替换链，链深每翻倍只需一轮，而无需逐跳遍历。
    """
    u_path = message_dir / "U"
    if not (u_path.exists() and list(u_path.glob("*.parquet"))):
        return order_attrs

    print("Processing U (Replace) messages for order lineage...")
    # 每个新编号保留一行：记录它替换了哪个编号，以及它的报价。若同一交易日重复发出某编号，会破坏调用方要求的唯一性，
    # 因此这里只保留第一条。
    links = (
        pl.scan_parquet(u_path / "*.parquet")
        .select(
            pl.col("new_order_reference_number").alias("order_reference_number"),
            pl.col("original_order_reference_number").alias("ancestor"),
            "price",
        )
        .collect()
        .unique(subset="order_reference_number", keep="first")
    )
    total_replacements = links.height

    passes = 0
    while passes < MAX_REPLACEMENT_PASSES:
        doubled = links.join(
            links.select(
                pl.col("order_reference_number").alias("ancestor"),
                pl.col("ancestor").alias("grandparent"),
            ),
            on="ancestor",
            how="left",
        )
        # 若父编号本身也是被替换的编号，就仍需继续追溯。若所有父编号都不再指向替换编号，每条链就都已指向起始新增消息。
        if not doubled["grandparent"].is_not_null().any():
            break
        links = doubled.select(
            "order_reference_number",
            pl.coalesce("grandparent", "ancestor").alias("ancestor"),
            "price",
        )
        passes += 1

    newly = links.join(
        order_attrs.select("order_reference_number", "buy_sell_indicator", "stock"),
        left_on="ancestor",
        right_on="order_reference_number",
        how="inner",
    ).select("order_reference_number", "price", "buy_sell_indicator", "stock")

    unresolved = total_replacements - newly.height
    print(
        f"  {newly.height:,} of {total_replacements:,} replacements "
        f"resolved over {passes} doubling pass(es)"
    )
    if unresolved:
        print(
            f"  {unresolved:,} replacements name a parent this sample never saw and "
            f"stay unattributed"
        )
    return pl.concat([order_attrs, newly])


# %% [markdown]
# <a id="enrich-e-messages"></a>
#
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
# <a id="enrich-c-messages"></a>
#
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
# <a id="enrich-x-messages"></a>
#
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
# <a id="enrich-execution-messages"></a>
#
# ### 补全成交相关消息
# 编排 E/C/X 消息补全流程，加入股票代码与订单属性。


# %%
def enrich_execution_messages(message_dir: Path, enriched_dir: Path) -> dict[str, int]:
    """
    为 E/C/X 消息补充股票代码与订单属性。

    生成补全后的 Parquet 文件，可用于：
    - 按股票代码筛选成交；
    - 比较成交价与限价，分析执行质量；
    - 按订单特征分析成交率。

    Args:
        message_dir: Parsed ITCH message store, read only.
        enriched_dir: Where the enriched files are written. Under the chapter's output
            directory, not beside the messages: this is derived data, and writing it
            into the data root puts it in whatever the reader has mounted there.

    Returns count of enriched messages by type.
    """
    enriched_dir.mkdir(parents=True, exist_ok=True)

    stock_directory = _build_stock_directory(message_dir)
    if stock_directory is None:
        return {}

    order_attrs = _build_order_attrs(message_dir)
    if order_attrs is None:
        return {}
    order_attrs = _apply_replacements(message_dir, order_attrs)

    # 下方所有增强步骤都会按订单编号将成交消息连接到此表。若编号重复，成交行就会被复制，后续所有计数和求和都会膨胀，
    # 因此在执行这些步骤前先验证订单编号唯一。
    n_refs = order_attrs["order_reference_number"].n_unique()
    assert n_refs == order_attrs.height, (
        f"order attributes hold {order_attrs.height:,} rows for {n_refs:,} distinct order "
        f"references; joining on a duplicated key would multiply executions"
    )

    counts = {}
    for label, fn in [
        ("E", lambda: _enrich_e_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("C", lambda: _enrich_c_messages(message_dir, enriched_dir, stock_directory, order_attrs)),
        ("X", lambda: _enrich_x_messages(message_dir, enriched_dir, stock_directory)),
    ]:
        result = fn()
        if result is not None:
            counts[label] = result

    print(f"\nEnriched files saved to: {display_path(enriched_dir)}")
    return counts


# %%
if HAS_MESSAGE_DATA and (MESSAGE_DIR / "R").exists():
    already_built = (ENRICHED_DIR / "E.parquet").exists()
    if REBUILD_ENRICHED or not already_built:
        print("Running execution enrichment...")
        enrichment_counts = enrich_execution_messages(MESSAGE_DIR, ENRICHED_DIR)
        print("\nEnrichment summary:")
        for msg_type, count in enrichment_counts.items():
            print(f"  {msg_type}: {count:,} messages")
    else:
        print(
            f"Reusing the enriched files already in {display_path(ENRICHED_DIR)}; set "
            f"REBUILD_ENRICHED to rebuild them from the parsed messages."
        )

# %% [markdown]
# <a id="4-trade-volume-and-value-by-ticker"></a>
#
# ## 4. 按股票统计成交量和成交金额
#
# 我们分析以下反映实际交易的消息类型中的**成交记录**：
# - `'C'`：Order Executed with Price
# - `'E'`：Order Executed
# - `'P'`：Trade (regular)
# - `'Q'`：Cross Trade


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
# <a id="load-single-message-type"></a>
#
# ### 加载单一消息类型
# 从补全后或原始 Parquet 文件加载一类 ITCH 成交消息。


# %%
def _load_single_msg_type(
    base_dir: Path, enriched_dir: Path, msg_type: str, max_rows: int | None
) -> pl.DataFrame | None:
    """加载一种 ITCH 成交消息（C、E、P 或 Q）。"""
    enriched_file = enriched_dir / f"{msg_type}.parquet"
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
# <a id="normalize-trades"></a>
#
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
# <a id="load-executions"></a>
#
# ### 加载成交
# 加载并合并 C、E、P、Q 消息，构造统一成交 DataFrame。


# %%
def load_executions(
    base_dir: Path, enriched_dir: Path, max_rows: int | None = None
) -> pl.DataFrame:
    """
    使用 Polars 加载 C、E、P、Q 类型的成交数据。

    对 E 和 C 消息优先使用含股票代码的补全文件。P/Q 本身包含 `stock`，使用原始文件。

    返回包含 `timestamp`、`ticker`、`shares`、`price`、`value`、`msg_type` 的
    DataFrame。
    """
    trades = []
    type_counts = {}

    for msg_type in ["C", "E", "P", "Q"]:
        df = _load_single_msg_type(base_dir, enriched_dir, msg_type, max_rows)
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
    trade_df = load_executions(MESSAGE_DIR, ENRICHED_DIR, max_rows=ROW_LIMIT)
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
# <a id="which-tickers-the-days-dollars-went-through"></a>
#
# ### 当日成交金额流向了哪些股票
#
# 按股票汇总成交，分别统计股数和成交金额。两种指标的排名并不相同，因为 3 美元股票的一股和 300 美元股票的一股不可
# 直接比较；成交金额排名才能说明当日风险转移到了哪里。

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

    ax.set_title("Cumulative share of traded dollar value by ticker rank")
    ax.set_ylabel("Cumulative share of dollar volume")
    ax.set_xlabel("Ticker rank by traded value")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.legend()
    ax.set_xlim(0, min(500, len(cum_val)))
    show_with_alt(
        fig,
        "A cumulative curve rising steeply from the origin and then flattening, plotting the running share of the day's traded dollar value against ticker rank, with rank on the horizontal axis truncated at five hundred and the share on the vertical axis as a percentage. Two dashed horizontal reference lines mark the fifty and eighty percent levels, each meeting a dotted vertical line at the rank where the curve crosses it.",
    )

    print(f"Tickers reaching 50% of traded value: {n_50}")
    print(f"Tickers reaching 80% of traded value: {n_80}")

# %% [markdown]
# 从曲线上读取两个阈值：累计成交金额达到当日总额一半和五分之四时对应的排名，数值会打印在图下方。相较于交易场所
# 报价的数千只股票，这两个排名都很靠前；两者之间的差距则表示长尾衰减得有多快。
#
# 这带来直接的实践启示：按流动性筛选交易股票，并不会只保留市场中很小的一部分，而是能覆盖其中绝大多数；在曲线趋平
# 后的股票上构建策略，与在此前股票上交易，面对的是不同的市场状态。

# %% [markdown]
# <a id="save-output-for-downstream-notebooks"></a>
#
# ## 保存下游 Notebook 所需结果
#
# 保存成交汇总，供 `06_itch_intraday_patterns` 和 `07_itch_stylized_facts` 使用。

# %%
if HAS_MESSAGE_DATA and len(trade_df) > 0:
    # 保存下游 Notebook 使用的成交汇总。
    output_path = OUTPUT_DIR / "trade_summary.parquet"
    trade_summary.write_parquet(output_path)
    print(f"Saved per-ticker trade summary to {display_path(output_path)}")

    trades_path = OUTPUT_DIR / "trades.parquet"
    trade_df.write_parquet(trades_path)
    print(f"Saved the trade table to {display_path(trades_path)}")
    print(f"  {len(trade_df):,} trades across {trade_df['ticker'].n_unique():,} tickers")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **交易场所发布的报价远多于成交。** 新增和删除消息占据了绝大多数消息量，成交消息只占很小一部分；这与
#    `04_itch_order_lifecycle_analysis` 按订单测量到的情况一致。
# 2. **成交消息本身不会说明交易的是哪只股票。** `E` 和 `C` 只携带数值型 `stock_locate` 和订单编号，因此股票代码
#    需要从 `R` 目录获取，买卖方向和限价则来自创建该订单的新增消息。
# 3. **替换链必须追踪到底。** `U` 会生成新编号，而其父编号本身也可能来自另一条 `U`；只解析一跳会漏掉部分成交归属。
#    这里会反复解析，直到不再发现新的替换关系。
# 4. **按键执行左连接前，先确认键唯一。** 若订单编号重复，成交行数就会被复制，后续所有计数和求和都会产生错误，而且
#    这种错误不会自动报告。
# 5. **按成交金额排序，而非按股数排序。** 两种排名不同；成交金额排名才能说明当日风险流向。
# 6. **连接只做一次。** 后续三个 Notebook 会读取本 Notebook 写出的增强文件，因此股票归属只需有一套定义，而非三套。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所和一个交易时段。这里仅包含路由至 NASDAQ 的活动，因此某只股票的占比是其在该场所内的份额，而非
#   综合市场成交量中的份额。
# - `P` 成交是非展示成交，没有可归属的挂单，因此无法据此评估其相对于限价的执行质量。
# - 若替换链的父编号落在样本范围之外，该替换仍无法归属；程序会打印未归属数量，而不会将其静默纳入其他统计。
#
# **下一节**：`06_itch_intraday_patterns` 会读取上方写出的成交表。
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
