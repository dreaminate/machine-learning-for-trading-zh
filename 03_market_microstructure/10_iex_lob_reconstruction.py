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
# <a id="iex-lob-reconstruction-free-market-data-alternative"></a>
#
# # IEX LOB 重建：免费的市场数据替代方案
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 从 IEX DEEP 重建价位层面（L2）的限价订单簿。IEX DEEP 是这一粒度下唯一免费且允许
# 再分发的 L2 feed。然后与 `02_itch_lob_reconstruction` 中订单层面（L3）的 NASDAQ
# ITCH 重建结果比较。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 将 IEX DEEP pcap 二进制文件解析为结构化消息，并解释其 11 种消息类型与 ITCH
#   约 20 种消息类型的差异；
# - 根据 `PriceLevelUpdate` 消息维护逐价位订单簿，并识别仅含深度的数据无法回答的问题，
#   如逐笔订单追踪与单订单撤单率；
# - 通过正价差和合理深度校验重建结果，并说明相对 ITCH 缺少的 queue position 与订单
#   生命周期信息。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.2 的 IEX HIST/DEEP 数据 feed 分类，以及 §3.3 中与 ITCH、DataBento 并列的第三种
# 订单簿重建实现。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - IEX DEEP pcap 位于
#   `data/equities/market/microstructure/iex/deep/*.pcap.gz`
#   （通过 `data/equities/market/microstructure/iex_download.py --deep --smallest` 下载）。
#
# > **数据说明（重要）**：`--smallest` 会选择 IEX 成交量最低的 DEEP 文件，以缩小下载体积。在仓库提供的运行中，该文件
# > 对应一个非交易日，唯一的金融工具是 IEX 内部的**测试代码**（ZIEXT、ZEXIT、ZXIET），其价格为固定占位值。因此，
# > 下方的重建、价差和深度统计用于通过 IEX 合成测试代码验证*解析器和 L2 算法*，**不代表真实证券的市场微观结构**。
# > 若要在真实证券上复现这些分析，请下载完整交易日的 DEEP 文件（去掉 `--smallest`），并筛选目标代码；代码路径完全相同。
#
# <a id="iex-vs-nasdaq-key-differences"></a>
#
# ## IEX 与 NASDAQ 的主要差异
#
# | 维度 | NASDAQ ITCH | IEX DEEP |
# |------|-------------|----------|
# | 订单簿粒度 | 订单级（L3） | 价位聚合（L2） |
# | 占美国股票成交量的份额 | 最大的单一交易场所之一 | 个位数百分比的小份额 |
# | 速度减速机制 | 无 | 延迟 350μs |
# | 消息类型数量 | 约 20 种 | 11 种 |
# | 数据访问 | 需授权 | 免费公开下载 |
#
# > **来源说明（必须保留）**：数据由 IEX 免费提供。访问或使用 IEX Historical Data，即表示你同意
# > [IEX Historical Data Terms of Use](https://www.iexexchange.io/legal/hist-data-terms).
# >
# > **DEEP 说明**：DEEP 提供各价位的聚合深度，但不含单笔订单 ID。可以看到每个价格
# > 的总数量，无法知道由多少笔订单构成。

# %%
"""根据 IEX DEEP 数据重建 L2 限价订单簿。"""

from pathlib import Path

import polars as pl

from data import load_iex_hist
from utils.paths import get_output_dir
from utils.style import show_plotly_with_alt

# %% tags=["parameters"]
MAX_MESSAGES = 0  # 0 表示全部消息。
SAVE_PARSED = True  # 将解析后数据保存到输出目录。

# %%
# 路径。
OUTPUT_DIR = get_output_dir(3, "iex_deep")

# 规范化 `MAX_MESSAGES`：0 表示不设上限。
if MAX_MESSAGES == 0:
    MAX_MESSAGES = None

# %% [markdown]
# <a id="1-load-raw-iex-hist-data"></a>
#
# ## 1. 加载原始 IEX HIST 数据
#
# IEX 按 T+1 提供 HIST 数据，并滚动保留 12 个月的历史数据。本节使用标准加载器查找已下载的 pcap 文件。
#
# **数据 feed**：
# - **TOPS（Top of Book）**：最优买卖报价与成交；
# - **DEEP（Depth of Book）**：完整逐价位深度，是本 Notebook 重建 LOB 的输入。
#
# 下载命令：
# ```bash
# python data/equities/market/microstructure/iex_download.py --deep --smallest
# ```

# %%
# 从标准目录取得原始 pcap 文件。
deep_files = load_iex_hist(feed="deep", get_raw_files=True)
assert deep_files, (
    "No IEX DEEP data found. Download first:\n"
    "  uv run python data/equities/market/microstructure/iex_download.py --deep --smallest"
)
print(f"Found {len(deep_files)} DEEP file(s):")
for f in deep_files:
    size_mb = f.stat().st_size / 1e6
    print(f"  {f.name} ({size_mb:.1f} MB)")

try:
    tops_files = load_iex_hist(feed="tops", get_raw_files=True)
    print(f"\nFound {len(tops_files)} TOPS file(s):")
    for f in tops_files:
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name} ({size_mb:.1f} MB)")
except Exception:
    tops_files = []  # TOPS 为可选数据。

# %% [markdown]
# <a id="2-parse-iex-tp-protocol"></a>
#
# ## 2. 解析 IEX-TP 协议
#
# IEX 使用自有二进制协议 IEX-TP 封装消息 payload，`iex_parser` 库负责底层解码。
#
# **主要 DEEP 消息类型**：
# - `price_level_update`：逐价位 LOB 深度变化；
# - `quote_update`：最优买卖报价变化；
# - `trade_report`：成交报告。

# %%
from iex_parser import DEEP_1_0, TOPS_1_6, Parser

print("iex_parser library available")


# %% [markdown]
# <a id="extract-symbol-from-iex-message"></a>
#
# ### 从 IEX 消息提取股票代码
#
# 将 IEX 消息中的 symbol 字段从原始 bytes 或字符串解码。


# %%
def _extract_symbol(msg: dict) -> str:
    """从原始 IEX 消息解码股票代码，兼容 bytes 与 str。"""
    symbol_raw = msg.get("symbol", b"")
    if isinstance(symbol_raw, bytes):
        return symbol_raw.decode().strip()
    return str(symbol_raw).strip()


# %% [markdown]
# <a id="normalize-iex-side-field"></a>
#
# ### 规范化 IEX 方向字段
#
# IEX 可能用多种格式编码订单方向，统一转换为 `bid` 或 `ask`。


# %%
def _normalize_side(msg: dict, side_debug: set) -> str:
    """将 IEX 方向字段统一为 `bid` 或 `ask`，并保留原始值供调试。"""
    # 方向可能表示为 `B`/`S`、bytes、0/1 或 `buy`/`sell`。
    side_raw_orig = msg.get("side", msg.get("msg_flag", ""))
    side_debug.add((type(side_raw_orig).__name__, repr(side_raw_orig)))

    side_raw = side_raw_orig
    if isinstance(side_raw, bytes):
        side_raw = side_raw.decode()
    side_raw = str(side_raw).upper().strip()
    # IEX 规范：0x42 = `B`（买盘），0x53 = `S`（卖盘）。
    is_bid = side_raw in ("B", "BUY", "0", "66")  # 66 = ord('B')。
    return "bid" if is_bid else "ask"


# %% [markdown]
# <a id="dispatch-a-single-deep-message"></a>
#
# ### 分派单条 DEEP 消息
#
# 根据消息类型，将解析结果写入对应缓冲区。


# %%
def _process_deep_message(msg, symbol_str, trades, quotes, price_levels, side_debug):
    """将单条 DEEP 消息分派到对应累积列表。"""
    msg_type = msg.get("type")

    if msg_type == "price_level_update":
        price_levels.append(
            {
                "timestamp": msg["timestamp"],
                "symbol": symbol_str,
                "side": _normalize_side(msg, side_debug),
                "price": float(msg["price"]),
                "size": msg["size"],
            }
        )

    elif msg_type == "quote_update":
        bid = float(msg["bid_price"])
        ask = float(msg["ask_price"])
        if bid > 0 and ask > 0:
            quotes.append(
                {
                    "timestamp": msg["timestamp"],
                    "symbol": symbol_str,
                    "bid_price": bid,
                    "bid_size": msg["bid_size"],
                    "ask_price": ask,
                    "ask_size": msg["ask_size"],
                }
            )

    elif msg_type == "trade_report":
        price = float(msg["price"])
        if price > 0:
            trades.append(
                {
                    "timestamp": msg["timestamp"],
                    "symbol": symbol_str,
                    "price": price,
                    "size": msg["size"],
                }
            )


# %% [markdown]
# <a id="build-result-dataframes"></a>
#
# ### 构建结果 DataFrame
#
# 将累积的消息缓冲区转换为 Polars DataFrame，供下游分析使用。


# %%
def _buffers_to_dataframes(
    trades: list, quotes: list, price_levels: list, total: int, side_debug: set
) -> dict:
    """将消息缓冲区封装为由 DataFrame 组成的结果字典。"""
    return {
        "trades": pl.DataFrame(trades) if trades else pl.DataFrame(),
        "quotes": pl.DataFrame(quotes) if quotes else pl.DataFrame(),
        "price_levels": pl.DataFrame(price_levels) if price_levels else pl.DataFrame(),
        "total_messages": total,
        "side_debug": side_debug,
    }


# %% [markdown]
# <a id="parse-iex-deep-messages"></a>
#
# ### 解析 IEX DEEP 消息
#
# 从原始 IEX DEEP pcap 文件提取成交、报价与价位更新。


# %%
def parse_iex_deep(
    pcap_path: Path,
    symbols: list[str] | None = None,
    max_messages: int | None = None,
) -> dict:
    """
    将 IEX DEEP pcap 文件解析为结构化 DataFrame。

    DEEP 通过 `price_level_update` 消息提供完整逐价位深度，同时包含 TOPS 的报价与
    成交消息类型。

    参数：
        pcap_path：`.pcap.gz` 文件路径，必须是 DEEP 而不是 TOPS 格式。
        symbols：可选的目标股票列表，例如 `['AAPL', 'MSFT']`。
        max_messages：可选的消息上限，用于测试大文件。

    返回：
        包含 `trades`、`quotes`、`price_levels`、`total_messages` 的字典。
    """
    trades = []
    quotes = []
    price_levels = []
    total = 0
    side_debug = set()

    symbols_upper = None
    if symbols:
        symbols_upper = {s.upper().strip() for s in symbols}

    with Parser(str(pcap_path), DEEP_1_0) as reader:
        try:
            msg_iter = iter(reader)
        except Exception:
            msg_iter = reader

        while True:
            try:
                msg = next(msg_iter)
            except StopIteration:
                break
            except (ValueError, OSError, EOFError) as e:
                # Python 3.13+ 中 scapy pcap reader 可能抛出 `ValueError`；读取压缩
                # pcap 到 EOF 时也可能报错。两种情况均按消息流结束处理。
                print(f"\n  [Parser] Stopped after {total:,} messages ({type(e).__name__})")
                break

            total += 1

            symbol_str = _extract_symbol(msg)
            if symbols_upper and symbol_str not in symbols_upper:
                continue

            _process_deep_message(msg, symbol_str, trades, quotes, price_levels, side_debug)

            if max_messages and total >= max_messages:
                break

    return _buffers_to_dataframes(trades, quotes, price_levels, total, side_debug)


# %% [markdown]
# <a id="3-parse-deep-data"></a>
#
# ## 3. 解析 DEEP 数据
#
# 解析已下载的 DEEP 文件，提取报价、成交与价位更新。

# %%
if deep_files:
    pcap_file = deep_files[0]
    print(f"Parsing: {pcap_file.name}")

    data = parse_iex_deep(pcap_file, max_messages=MAX_MESSAGES)

    print(f"\nParsed {data['total_messages']:,} messages")
    print(f"  Quotes: {len(data['quotes']):,}")
    print(f"  Trades: {len(data['trades']):,}")
    print(f"  Price Levels: {len(data['price_levels']):,}")

    # 调试：显示实际出现的原始方向值。
    if data.get("side_debug"):
        print(f"\nRaw side values seen: {data['side_debug']}")

    # 显示各类数据样例。
    if not data["quotes"].is_empty():
        print("\nSample quotes:")
        print(data["quotes"].head(5))

    if not data["trades"].is_empty():
        print("\nSample trades:")
        print(data["trades"].head(5))

    if not data["price_levels"].is_empty():
        print("\nSample price levels:")
        print(data["price_levels"].head(5))

        # 诊断方向分布。
        side_counts = data["price_levels"].group_by("side").agg(pl.len().alias("count"))
        print("\nSide distribution:")
        print(side_counts)
else:
    print("No DEEP files to parse")
    data = None

# %% [markdown]
# <a id="4-lob-reconstruction-from-price-level-updates"></a>
#
# ## 4. 根据价位更新重建 LOB
#
# IEX DEEP 提供**价位聚合**更新，因此重建过程较简单：
# - 每条 `price_level_update` 给出某价位更新后的总数量；
# - 数量为 0 表示移除该价位；
# - 与 ITCH 不同，无需追踪单笔订单 ID。


# %%
class IEXOrderBook:
    """
    根据 IEX DEEP 价位更新重建的简化限价订单簿。

    ITCH 重建需要追踪单笔订单；IEX 直接提供各价位聚合数量，因此状态机更简单。
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: dict[float, int] = {}  # 价格 → 数量
        self.asks: dict[float, int] = {}  # 价格 → 数量
        self.last_update = None

    def update(self, timestamp: int, side: str, price: float, size: int):
        """应用一条价位更新。"""
        book = self.bids if side == "bid" else self.asks

        if size == 0:
            # 移除价位。
            book.pop(price, None)
        else:
            # 更新该价位数量。
            book[price] = size

        self.last_update = timestamp

    def best_bid(self) -> tuple[float, int] | None:
        """返回最优买价及其数量。"""
        if not self.bids:
            return None
        price = max(self.bids.keys())
        return (price, self.bids[price])

    def best_ask(self) -> tuple[float, int] | None:
        """返回最优卖价及其数量。"""
        if not self.asks:
            return None
        price = min(self.asks.keys())
        return (price, self.asks[price])

    def spread(self) -> float | None:
        """返回买卖价差。"""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid and ask:
            return ask[0] - bid[0]
        return None

    def midpoint(self) -> float | None:
        """返回中间价。"""
        bid = self.best_bid()
        ask = self.best_ask()
        if bid and ask:
            return (bid[0] + ask[0]) / 2
        return None

    def depth(self, levels: int = 5) -> dict:
        """返回买卖两侧前 N 档价位。"""
        bid_prices = sorted(self.bids.keys(), reverse=True)[:levels]
        ask_prices = sorted(self.asks.keys())[:levels]

        return {
            "bids": [(p, self.bids[p]) for p in bid_prices],
            "asks": [(p, self.asks[p]) for p in ask_prices],
        }


# %% [markdown]
# <a id="capture-a-single-lob-snapshot"></a>
#
# ### 捕获单个 LOB 快照
#
# 记录指定时间戳的当前订单簿状态，包括最优买卖价、价差和中间价。


# %%
def _capture_snapshot(book: IEXOrderBook, timestamp) -> dict:
    """以字典返回当前订单簿状态快照。"""
    bid = book.best_bid()
    ask = book.best_ask()
    return {
        "timestamp": timestamp,
        "bid_price": bid[0] if bid else None,
        "bid_size": bid[1] if bid else None,
        "ask_price": ask[0] if ask else None,
        "ask_size": ask[1] if ask else None,
        "spread": book.spread(),
        "midpoint": book.midpoint(),
    }


# %% [markdown]
# <a id="reconstruct-lob-snapshots"></a>
#
# ### 重建 LOB 快照
#
# 使用 `IEXOrderBook` 状态机，根据价位更新构建定期快照。


# %%
def reconstruct_lob_snapshots(
    price_levels: pl.DataFrame,
    symbol: str,
    snapshot_interval_sec: float = 1.0,  # 默认 1 秒。
) -> pl.DataFrame:
    """
    根据价位更新重建定期 LOB 快照。

    参数：
        price_levels：单只股票的价位更新 DataFrame。
        symbol：目标股票代码。
        snapshot_interval_sec：快照间隔，单位为秒，默认 1.0。

    返回：
        包含 `timestamp`、`bid_price`、`bid_size`、`ask_price`、`ask_size`、
        `spread`、`midpoint` 的 DataFrame。
    """
    from datetime import timedelta

    # 筛选目标股票并按时间排序。
    df = price_levels.filter(pl.col("symbol") == symbol).sort("timestamp")

    if df.is_empty():
        return pl.DataFrame()

    book = IEXOrderBook(symbol)
    snapshots = []

    # 获取首个时间戳，类型可能是 datetime 或纳秒整数。
    start_time = df["timestamp"][0]
    snapshot_delta = timedelta(seconds=snapshot_interval_sec)

    # 同时兼容 datetime 和纳秒整数。
    if isinstance(start_time, int):
        # 将纳秒整数转换为 datetime。
        import datetime as dt

        start_time = dt.datetime.fromtimestamp(start_time / 1e9)
        # 同时转换整列。
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")).alias("timestamp"))

    next_snapshot = start_time + snapshot_delta

    for row in df.iter_rows(named=True):
        # 达到快照间隔时记录状态。
        while row["timestamp"] >= next_snapshot:
            snapshots.append(_capture_snapshot(book, next_snapshot))
            next_snapshot += snapshot_delta

        # 应用价位更新。
        book.update(row["timestamp"], row["side"], row["price"], row["size"])

    return pl.DataFrame(snapshots)


# %% [markdown]
# <a id="5-reconstruct-lob-for-active-symbols"></a>
#
# ## 5. 为活跃标的重建 LOB

# %%
if data and not data["price_levels"].is_empty():
    # 查找价位更新最活跃的股票。
    symbol_counts = (
        data["price_levels"]
        .group_by("symbol")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    print("Most active symbols (by price level updates):")
    print(symbol_counts.head(10))

    # 为最活跃股票重建 LOB。
    top_symbol = symbol_counts["symbol"][0]
    print(f"\nReconstructing LOB for: {top_symbol}")

    snapshots = reconstruct_lob_snapshots(
        data["price_levels"],
        top_symbol,
        snapshot_interval_sec=1.0,  # 1 秒。
    )

    print(f"Generated {len(snapshots):,} snapshots")
    if not snapshots.is_empty():
        print("\nSample snapshots:")
        print(snapshots.head(10))
else:
    print("No price level data to reconstruct")
    snapshots = pl.DataFrame()
    top_symbol = None

# %%
# 检查数据完整性。
if not snapshots.is_empty():
    valid_spreads = snapshots.filter(pl.col("spread").is_not_null())
    valid_midpoints = snapshots.filter(pl.col("midpoint").is_not_null())

    print("Data completeness:")
    print(
        f"  Snapshots with spread: {len(valid_spreads):,} ({100 * len(valid_spreads) / len(snapshots):.1f}%)"
    )
    print(
        f"  Snapshots with midpoint: {len(valid_midpoints):,} ({100 * len(valid_midpoints) / len(snapshots):.1f}%)"
    )

    if not valid_spreads.is_empty():
        print("\nSpread statistics:")
        print(f"  Min: ${valid_spreads['spread'].min():.4f}")
        print(f"  Mean: ${valid_spreads['spread'].mean():.4f}")
        print(f"  Max: ${valid_spreads['spread'].max():.4f}")
    else:
        print("\nWARNING: No valid spread data - order book may be one-sided")

# %% [markdown]
# <a id="6-save-parsed-data-to-canonical-location"></a>
#
# ## 6. 将解析结果保存到标准目录
#
# 保存解析结果，使其可通过 `load_iex_hist()` 直接加载。

# %%
if data and SAVE_PARSED:
    # 从文件名提取日期，例如 `20180908_IEXTP1_DEEP1.0.pcap.gz`。
    date_str = pcap_file.name.split("_")[0]

    # 将各类数据保存到 `OUTPUT_DIR`。
    for dtype, parsed_df in [
        ("quotes", data["quotes"]),
        ("trades", data["trades"]),
        ("price_levels", data["price_levels"]),
    ]:
        if not parsed_df.is_empty():
            type_dir = OUTPUT_DIR / dtype
            type_dir.mkdir(parents=True, exist_ok=True)
            output_path = type_dir / f"{date_str}.parquet"
            parsed_df.write_parquet(output_path)
            print(f"Saved {len(parsed_df):,} rows to {output_path}")

    print(f"\nData saved to: {OUTPUT_DIR}")
else:
    print("Skipping save (SAVE_PARSED=False or no data)")

# %% [markdown]
# <a id="7-visualization-lob-evolution"></a>
#
# ## 7. 可视化：LOB 演变

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.style import COLORS

if not snapshots.is_empty() and top_symbol:
    # 只保留中间价和价差有效的记录；两者都要求买卖两侧同时存在。
    valid_snapshots = snapshots.filter(
        pl.col("midpoint").is_not_null() & pl.col("spread").is_not_null()
    )

    print(f"Total snapshots: {len(snapshots):,}")
    print(f"Valid snapshots (with midpoint/spread): {len(valid_snapshots):,}")

    if valid_snapshots.is_empty():
        print("\nWARNING: No valid snapshots to visualize.")
        print("This can happen when the order book only has one side (bids or asks, not both).")
        print("Test symbols like ZIEXT/ZEXIT may not have two-sided markets.")

        # 显示当前实际存在的数据。
        has_bid = snapshots.filter(pl.col("bid_price").is_not_null())
        has_ask = snapshots.filter(pl.col("ask_price").is_not_null())
        print(f"\nSnapshots with bids: {len(has_bid):,}")
        print(f"Snapshots with asks: {len(has_ask):,}")
else:
    print("No snapshots to visualize")

# %%
if not snapshots.is_empty() and top_symbol:
    valid_snapshots = snapshots.filter(
        pl.col("midpoint").is_not_null() & pl.col("spread").is_not_null()
    )

    if not valid_snapshots.is_empty():
        # 时间戳已经是 datetime。
        snapshots_plot = valid_snapshots.with_columns(pl.col("timestamp").alias("time"))
    else:
        snapshots_plot = pl.DataFrame()

# %%
if not snapshots.is_empty() and top_symbol and not snapshots_plot.is_empty():
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(f"{top_symbol} Midpoint", "Bid-Ask Spread"),
        vertical_spacing=0.1,
    )

    # 中间价。
    fig.add_trace(
        go.Scatter(
            x=snapshots_plot["time"].to_list(),
            y=snapshots_plot["midpoint"].to_list(),
            mode="lines",
            name="Midpoint",
            line=dict(color=COLORS["blue"], width=1.5),
        ),
        row=1,
        col=1,
    )

    # 价差。
    fig.add_trace(
        go.Scatter(
            x=snapshots_plot["time"].to_list(),
            y=snapshots_plot["spread"].to_list(),
            mode="lines",
            name="Spread",
            line=dict(color=COLORS["amber"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(212, 168, 75, 0.2)",
        ),
        row=2,
        col=1,
    )

# %%
if not snapshots.is_empty() and top_symbol and not snapshots_plot.is_empty():
    fig.update_layout(
        title=f"{top_symbol}: midpoint and spread reconstructed from IEX DEEP",
        height=500,
        showlegend=True,
        template="ml4t",
    )

    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Spread ($)", row=2, col=1)

    show_plotly_with_alt(
        fig,
        f"Two stacked panels sharing a time axis for {top_symbol}. The upper traces the midpoint of the best bid and offer through the session as a single line. The lower traces the bid-ask spread in dollars as a single line filled down to zero.",
    )

# %% [markdown]
# <a id="8-key-takeaways-iex-vs-itch"></a>
#
# ## 8. 要点：IEX 与 ITCH 对比
#
# | 维度 | NASDAQ ITCH | IEX DEEP |
# |------|-------------|----------|
# | 订单簿粒度 | 订单级（L3） | 价位聚合（L2） |
# | 占美国股票成交量的份额 | 最大的单一交易场所之一 | 个位数百分比的小份额 |
# | 速度减速机制 | 无 | 延迟 350μs |
# | 消息类型数量 | 约 20 种 | 11 种 |
# | 数据访问 | 需授权 | 免费公开下载 |
#
# **结论**：IEX HIST 是免费且允许再分发的 L2 数据源，可支持本 Notebook 中的订单簿动态、价差和基础微观结构分析。它
# 不提供订单级（L3）粒度，因此单订单撤单率和 queue position 问题需要使用 ITCH 或 Databento。请注意，上方结果来自
# `--smallest` 文件中的 IEX 测试代码，只用于验证处理流程，并不描述真实交易证券；若要获得真实价差和深度统计，请使用
# 完整交易日文件重新运行。
#
# ---
#
# > **归属说明**：数据由 IEX 提供。访问或使用 IEX Historical Data 即表示同意
# > [IEX Historical Data Terms of Use](https://www.iexexchange.io/legal/hist-data-terms)。

# %% [markdown]
# <a id="references"></a>
#
# ## 参考资料
#
# - [IEX HIST Data Download](https://iextrading.com/trading/market-data/)
# - [IEX DEEP Specification](https://iextrading.com/docs/IEX%20DEEP%20Specification.pdf)
# - [iex_parser Python Library](https://github.com/rob-blackbourn/iex_parser)
# - [IEX Historical Data Terms](https://www.iexexchange.io/legal/hist-data-terms)
