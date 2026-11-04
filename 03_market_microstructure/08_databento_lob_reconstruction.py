# %% [markdown]
# <a id="databento-mbo-limit-order-book-reconstruction"></a>
#
# # Databento MBO：限价订单簿重建
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 根据 Databento MBO 消息重建单个 NASDAQ 标的在单个交易日的限价订单簿，计算价差
# 与深度特征，并输出供 bar 采样和成交方向分类 Notebook 复用的逐快照 Parquet。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 按正确语义处理 Databento MBO `A`/`C`/`M`/`F`/`T`/`R` 消息，其中 `F`
#   更新订单簿状态，`T` 只记录成交 tape；
# - 构建模块化的 `OrderState -> PriceLevel -> BookSide -> LOB` 重建引擎，并处理
#   `UNDEF_PRICE`、未知订单 ID 和仅 top-of-book 数据源等场所差异；
# - 根据快照计算并校验最优买卖价、中间价、绝对/基点价差和多档深度等微观结构特征。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# 第 §3.3 节“从原始消息到限价订单簿”；图 3.2 中 NASDAQ 可见价差的分布由本 Notebook 绘制。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 以下目录中存在 Databento XNAS-ITCH MBO Parquet：
#   `data/equities/market/microstructure/market_by_order/{SYMBOL}/`.
#
# <a id="why-an-execution-arrives-twice"></a>
#
# ## 为什么每次成交会产生两条消息
#
# Databento MBO 会为每次成交生成**两条消息**：
#
# | 消息 | 是否更新订单簿 | 用途 |
# |------|----------------|------|
# | **F（Fill）** | 是 | 减少簿上订单的剩余数量 |
# | **T（Trade）** | 否 | 成交 tape，以及 bar 所需的主动方标签 |
#
# F 用于更新订单簿状态，T 用于构建 bar，见 `17_databento_bar_sampling`。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""根据 Databento MBO 消息构建模块化 LOB 重建引擎。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# 导入 MBO 数据加载器。
from data import load_mbo_data

# 导入 ML4T 路径解析工具。
from utils.paths import display_path, get_output_dir
from utils.style import show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `SYMBOL` 指定要重建订单簿的标的。MBO 数据按标的提供，每个订单簿也只描述一个金融工具，因此这是对分析对象的选择，
# 而非样本规模。
#
# `SNAPSHOT_FREQ_MS` 设置订单簿快照的记录频率。消息流会持续更新；5 秒通常足以观察流动性变化，同时也能将一段消息
# 压缩成读者可以查看的数据帧。
#
# `N_LEVELS` 设置每侧快照记录的价位数。设为 1 只记录最优档；设为 5 则能观察更深层的流动性，不只看到最高买价和
# 最低卖价上的挂单规模。下方深度面板就展示了这一点。

# %% tags=["parameters"]
SYMBOL = "NVDA"
SNAPSHOT_FREQ_MS = 5000
N_LEVELS = 5

# %%
OUTPUT_DIR = get_output_dir(3, "databento")

# 由加载器解析磁盘目录结构；该结构曾经调整过一次。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DATA_DIR = data_files[0].parent if data_files else None

# 价格缩放：Databento 原始格式使用 nanodollar（1e9 倍），但 Parquet 可能已预先换算
# 为美元。下文自动判断；价格大于 1e6 时通常为 nanodollar，否则视为美元。
PRICE_SCALE_NANODOLLARS = 1e9
PRICE_SCALE_DOLLARS = 1.0

# Databento 记录 flags，采用 bitmask。参见：
# https://databento.com/docs/standards-and-conventions/common-fields-enums-types
F_LAST = 128  # 事件中的最后一条消息。
F_TOB = 32  # 仅 top-of-book，例如 IEXG、NYSE National。
F_SNAPSHOT = 8  # 快照消息。
F_MAYBE_BAD = 2  # 可能存在错误。

# `UNDEF_PRICE` 常量，等于 int64 最大值减 1。
UNDEF_PRICE = 9223372036854775807

# %% [markdown]
# <a id="1-load-mbo-data"></a>
#
# ## 1. 加载 MBO 数据
#
# 加载 Databento MBO 数据，并筛选常规交易时段（RTH）。这里按 UTC 小时筛选只是近似；
# 生产系统应使用能处理夏令时的正式市场日历。

# %% [markdown]
# <a id="select-columns-and-cast-timestamps"></a>
#
# ### 选择列并转换时间戳
# 只保留 LOB 重建所需列，并确保时间戳采用纳秒精度。


# %%
MBO_COLUMNS = [
    "ts_event",
    "ts_recv",
    "action",
    "side",
    "price",
    "size",
    "order_id",
    "flags",
    "publisher_id",
]


def _select_and_cast_columns(df: pl.DataFrame) -> pl.DataFrame:
    """选择 MBO 列，并将时间戳转换为纳秒精度 datetime。"""
    cols = [c for c in MBO_COLUMNS if c in df.columns]
    df = df.select(cols)
    if "ts_event" in df.columns:
        df = df.with_columns(pl.col("ts_event").cast(pl.Datetime("ns")))
    if "ts_recv" in df.columns:
        df = df.with_columns(pl.col("ts_recv").cast(pl.Datetime("ns")))
    return df


# %% [markdown]
# <a id="load-filter-and-sort"></a>
#
# ### 加载、筛选与排序
# 读取 Parquet，选择目标列，按时间排序并筛选 RTH。


# %%
def load_and_filter_mbo(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    """Load and preprocess DataBento MBO data.

    Named distinctly from the imported ``load_mbo_data`` file-lister above: this
    reads one parquet, selects the MBO columns, sorts chronologically, and
    filters to Regular Trading Hours.

    Args:
        file_path: Path to parquet file
        max_rows: Maximum rows to return (for testing)

    返回：
        已筛选至 RTH 并按时间戳排序的 MBO 消息 DataFrame。
    """
    df = _select_and_cast_columns(pl.read_parquet(file_path))

    # 先按事件时间戳、再按 `order_id` 排序，保证顺序确定。
    sort_cols = ["ts_event"] if "ts_event" in df.columns else ["ts_recv"]
    if "order_id" in df.columns:
        sort_cols.append("order_id")
    df = df.sort(sort_cols)

    # 筛选 RTH：13:30–21:00 UTC 近似对应 09:30–16:00 ET，此处忽略夏令时。
    # 生产环境应使用正式市场日历处理夏令时和节假日。
    ts_col = "ts_event" if "ts_event" in df.columns else "ts_recv"
    df = df.filter(
        (
            (pl.col(ts_col).dt.hour() > 13)
            | ((pl.col(ts_col).dt.hour() == 13) & (pl.col(ts_col).dt.minute() >= 30))
        )
        & (pl.col(ts_col).dt.hour() < 21)
    )

    if max_rows is not None:
        df = df.head(max_rows)

    return df


# %%
# 加载数据
mbo = None
preprocessed_path = OUTPUT_DIR / f"{SYMBOL}_mbo_rth.parquet"

if preprocessed_path.exists():
    print(f"Loading from {preprocessed_path}...")
    mbo = pl.read_parquet(preprocessed_path)
    print(f"Messages: {len(mbo):,}")
else:
    data_files = sorted(SYMBOL_DATA_DIR.glob("*.parquet")) if SYMBOL_DATA_DIR.exists() else []
    if data_files:
        print(f"Loading from {data_files[0].name}...")
        mbo = load_and_filter_mbo(data_files[0])
        print(f"Messages: {len(mbo):,}")
    else:
        print("No DataBento data found. This notebook requires DataBento MBO data.")
        print(f"Expected location: {SYMBOL_DATA_DIR}")

# %%
# 简要检查数据。
if mbo is not None and len(mbo) > 0:
    # 消息类型分布。
    action_counts = mbo.group_by("action").len().sort("len", descending=True)
    total = len(mbo)

    print("\n=== Message Type Distribution ===")
    for row in action_counts.iter_rows():
        action, count = row
        pct = count / total * 100
        label = {
            "A": "Add",
            "C": "Cancel",
            "M": "Modify",
            "F": "Fill",
            "T": "Trade",
            "R": "Reset",
        }.get(action, action)
        print(f"  {action} ({label:7s}): {count:>10,} ({pct:5.1f}%)")

    # 成交方向归属，是 bar 构建的关键输入。
    trades = mbo.filter(pl.col("action") == "T")
    if len(trades) > 0:
        side_counts = trades.group_by("side").len().sort("side")
        total_trades = len(trades)

        print("\n=== Trade Side Attribution ===")
        for row in side_counts.iter_rows():
            side, count = row
            pct = count / total_trades * 100
            label = {"B": "Buy", "A": "Sell", "N": "Unknown"}.get(side, side)
            print(f"  {side}: {count:>10,} ({pct:5.1f}%) - {label}")

        usable = trades.filter(pl.col("side") != "N").height
        print(f"\n  Usable for imbalance bars: {usable:,} ({usable / total_trades * 100:.1f}%)")

# %% [markdown]
# <a id="2-the-reconstruction-engine"></a>
#
# ## 2. 订单簿重建引擎
#
# 将 LOB 重建拆分为模块化组件，便于维护和测试。
#
# <a id="tracking-one-order"></a>
#
# ### 跟踪单笔订单
#
# 订单簿中的每笔订单都维护当前状态。


# %%
@dataclass(slots=True)
class OrderState:
    """订单簿中单笔订单的当前状态。

    属性：
        side：`B` 表示买盘，`A` 表示卖盘。
        price：价格，可以是原始 nanodollar 或预先换算后的美元。
        size：当前剩余数量，随 Fill/Cancel 递减。
        is_tob：是否为 top-of-book 合成订单。
    """

    side: str
    price: int | float
    size: int
    is_tob: bool = False


# %% [markdown]
# <a id="aggregating-orders-into-a-price-level"></a>
#
# ### 将订单汇总到价位
#
# 一个价位聚合同一价格上的全部订单。


# %%
@dataclass(slots=True)
class PriceLevel:
    """单个价位的聚合深度。

    属性：
        price：原始或已缩放价格。
        size：该价位全部订单的总数量。
        order_count：不同订单数量，不含 TOB 合成订单。
    """

    price: int | float
    size: int = 0
    order_count: int = 0


# %% [markdown]
# <a id="one-side-of-the-book"></a>
#
# ### 订单簿的一侧
#
# 买盘与卖盘分别管理，并按价格优先级排序。


# %%
@dataclass
class BookSide:
    """限价订单簿的单侧结构，即买盘或卖盘。

    使用 Counter 以 O(1) 复杂度增减数量，只在查询价位时排序。对于高频更新、仅偶尔
    查询前几档的场景，这比持续维护有序结构更高效。

    属性：
        levels：价格到总数量的映射。
        order_ids：该侧订单 ID 集合，用于计数。
        is_bid：`True` 表示买盘并按价格降序，`False` 表示卖盘并按升序。
    """

    levels: Counter = field(default_factory=Counter)
    order_ids: set = field(default_factory=set)
    is_bid: bool = True

    def add_size(self, price: int | float, size: int, order_id: int | None = None) -> None:
        """在指定价位增加数量。"""
        self.levels[price] += size
        if order_id is not None:
            self.order_ids.add(order_id)

    def remove_size(self, price: int | float, size: int, order_id: int | None = None) -> None:
        """从指定价位移除数量，移除量不超过现有数量。"""
        available = self.levels.get(price, 0)
        decrement = min(size, available)
        self.levels[price] -= decrement
        if self.levels[price] <= 0:
            del self.levels[price]
        if order_id is not None:
            self.order_ids.discard(order_id)

    def clear(self) -> None:
        """清空全部价位，用于 TOB 替换或 Reset。"""
        self.levels.clear()
        self.order_ids.clear()

    def get_top_levels(self, n: int) -> list[PriceLevel]:
        """按价格优先级返回前 N 档价位。

        买盘按价格从高到低，卖盘按价格从低到高。

        当前实现不逐价位追踪 `order_count`，因此返回 0。生产系统若需要真实订单数，
        应按价位维护订单集合。
        """
        if not self.levels:
            return []

        # 按价格优先级排序。
        prices = sorted(self.levels.keys(), reverse=self.is_bid)[:n]

        # `order_count=0` 表示当前未实现逐价位订单计数；这需要维护订单到价位的映射。
        return [PriceLevel(price=p, size=self.levels[p], order_count=0) for p in prices]

    def get_best_price(self) -> int | float | None:
        """返回最优价；该侧为空时返回 `None`。"""
        if not self.levels:
            return None
        if self.is_bid:
            return max(self.levels.keys())
        return min(self.levels.keys())

    def get_total_depth(self, n_levels: int | None = None) -> int:
        """返回前 N 档总深度；N 为 `None` 时返回全部深度。"""
        if n_levels is None:
            return sum(self.levels.values())
        top = self.get_top_levels(n_levels)
        return sum(level.size for level in top)


# %% [markdown]
# <a id="the-book-itself"></a>
#
# ### 订单簿本身
#
# 完整 LOB 组合买卖两侧，并计算特征。


# %%
@dataclass
class LimitOrderBook:
    """包含买卖两侧的完整限价订单簿。

    处理内容：
    - 通过登记表追踪订单；
    - Add、Modify、Cancel、Fill、Trade、Reset 动作；
    - IEXG 等场所使用的 top-of-book（TOB）flag；
    - 用于清空单侧订单簿的 `UNDEF_PRICE`；
    - 价差、深度和不平衡等特征。

    属性：
        bids：买盘。
        asks：卖盘。
        orders：`order_id → OrderState` 登记表。
        price_scale：将原始价格换算为美元的除数。
    """

    bids: BookSide = field(default_factory=lambda: BookSide(is_bid=True))
    asks: BookSide = field(default_factory=lambda: BookSide(is_bid=False))
    orders: dict[int, OrderState] = field(default_factory=dict)
    price_scale: float = 1.0  # 重建器识别格式后设置。

    # 诊断计数器。
    unknown_order_count: int = 0
    negative_size_count: int = 0

    def _get_side(self, side: str) -> BookSide:
        """根据方向返回对应一侧订单簿。"""
        return self.bids if side == "B" else self.asks


# %% [markdown]
# `apply` 方法处理 Add、Modify、Cancel、Fill、Trade、Reset 等 MBO 动作，更新
# 订单簿状态，并兼容全深度和仅 top-of-book 的场所。


# %%
def _apply_tob_replace(self, side, price, size, order_id, book_side):
    """对 IEXG、NYSE National 等 TOB 场所替换整侧订单簿。"""
    stale_ids = [oid for oid, order in self.orders.items() if order.side == side and order.is_tob]
    for oid in stale_ids:
        del self.orders[oid]
    book_side.clear()
    book_side.add_size(price, size, order_id=None)
    self.orders[order_id] = OrderState(side, price, size, is_tob=True)


LimitOrderBook._apply_tob_replace = _apply_tob_replace

# %% [markdown]
# <a id="cancelfill-handler"></a>
#
# ### Cancel/Fill 处理器
# 收到 Cancel 或 Fill 动作时，从订单簿中扣减数量。


# %%
def _apply_cancel_fill(self, size, order_id):
    """处理 Cancel/Fill；使用已有订单方向，而不是消息中的方向。"""
    existing = self.orders.get(order_id)
    if existing is None:
        self.unknown_order_count += 1
        return

    existing_side = self._get_side(existing.side)
    actual_decrement = min(size, existing.size)
    if actual_decrement < size:
        self.negative_size_count += 1

    existing_side.remove_size(existing.price, actual_decrement, None)
    existing.size -= actual_decrement

    if existing.size <= 0:
        del self.orders[order_id]
        existing_side.order_ids.discard(order_id)


LimitOrderBook._apply_cancel_fill = _apply_cancel_fill

# %% [markdown]
# <a id="apply-action-dispatcher"></a>
#
# ### 动作分派器
# 将 Add、Cancel、Fill、Modify、Trade、Clear 等 MBO 动作分派到对应处理器。


# %%
def _apply(
    self,
    action: str,
    side: str,
    price: int | float,
    size: int,
    order_id: int,
    flags: int = 0,
) -> None:
    """应用一条 MBO 消息以更新订单簿状态。

    参数：
        action：消息动作 A、M、C、F、T、R 或 N。
        side：订单方向；A 为卖盘，B 为买盘，N 为中性。
        price：原始 nanodollar 或已换算的美元价格。
        size：股数。
        order_id：唯一订单标识。
        flags：Databento flags bitmask。
    """
    if action in ("T", "N"):
        return

    if action == "R":
        self.bids.clear()
        self.asks.clear()
        self.orders.clear()
        return

    if side == "N":
        return

    book_side = self._get_side(side)

    # `UNDEF_PRICE` 与 TOB flag 同时出现时，清空整侧订单簿。
    if price == UNDEF_PRICE and (flags & F_TOB):
        book_side.clear()
        return

    if action == "A":
        if flags & F_TOB:
            self._apply_tob_replace(side, price, size, order_id, book_side)
        else:
            self.orders[order_id] = OrderState(side, price, size)
            book_side.add_size(price, size, order_id)

    elif action == "M":
        if flags & F_TOB:
            self._apply_tob_replace(side, price, size, order_id, book_side)
        else:
            existing = self.orders.get(order_id)
            if existing is None:
                self.unknown_order_count += 1
                self.orders[order_id] = OrderState(side, price, size)
                book_side.add_size(price, size, order_id)
            else:
                old_side = self._get_side(existing.side)
                old_side.remove_size(existing.price, existing.size, order_id)
                self.orders[order_id] = OrderState(side, price, size)
                book_side.add_size(price, size, order_id)

    elif action in ("C", "F"):
        self._apply_cancel_fill(size, order_id)


LimitOrderBook.apply = _apply


# %% [markdown]
# <a id="reading-features-off-the-book"></a>
#
# ### 从订单簿读取特征
#
# 将 BBO、价差和深度特征计算作为方法加入 `LimitOrderBook`。


# %%
def _get_bbo(self) -> tuple[float | None, float | None]:
    """返回以美元计价的最优买价和卖价。"""
    best_bid = self.bids.get_best_price()
    best_ask = self.asks.get_best_price()
    # 显式检查 `None`；价格 0 在语义上仍是有效值，尽管极少出现。
    return (
        best_bid / self.price_scale if best_bid is not None else None,
        best_ask / self.price_scale if best_ask is not None else None,
    )


LimitOrderBook.get_bbo = _get_bbo

# %% [markdown]
# <a id="spread-computation"></a>
#
# ### 价差计算
# 根据当前 BBO 计算以基点表示的买卖价差。


# %%
def _get_spread_bps(self) -> float | None:
    """返回以基点表示的买卖价差。"""
    best_bid, best_ask = self.get_bbo()
    if best_bid is None or best_ask is None:
        return None
    mid = (best_bid + best_ask) / 2
    if mid <= 0:
        return None
    return ((best_ask - best_bid) / mid) * 10000


LimitOrderBook.get_spread_bps = _get_spread_bps

# %% [markdown]
# <a id="feature-extraction"></a>
#
# ### 特征提取
# 根据当前订单簿状态计算价差、深度和不平衡等微观结构特征。


# %%
def _get_features(self, n_levels: int = 5) -> dict[str, Any]:
    """根据当前订单簿状态计算微观结构特征。

    参数：
        n_levels：深度计算纳入的价位档数。

    返回：
        包含价差、深度与不平衡特征的字典。
    """
    best_bid, best_ask = self.get_bbo()

    if best_bid is None or best_ask is None:
        return {}

    mid_price = (best_bid + best_ask) / 2
    spread = best_ask - best_bid
    spread_bps = (spread / mid_price) * 10000 if mid_price > 0 else 0

    bid_depth = self.bids.get_total_depth(n_levels)
    ask_depth = self.asks.get_total_depth(n_levels)
    total_depth = bid_depth + ask_depth
    depth_imbalance = (bid_depth - ask_depth) / total_depth if total_depth > 0 else 0

    # 逐档数量。
    bid_levels = self.bids.get_top_levels(n_levels)
    ask_levels = self.asks.get_top_levels(n_levels)

    features = {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid_price,
        "spread": spread,
        "spread_bps": spread_bps,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "total_depth": total_depth,
        "depth_imbalance": depth_imbalance,
    }

    # 加入逐档数量和价格；实际档数不足时用 0/NaN 填充。下游图 3.2 生成器等工具需要
    # 逐档价格，才能将买卖盘深度绘制为价格–成交量条形图。
    for i in range(n_levels):
        features[f"bid_size_{i + 1}"] = bid_levels[i].size if i < len(bid_levels) else 0
        features[f"ask_size_{i + 1}"] = ask_levels[i].size if i < len(ask_levels) else 0
        features[f"bid_price_{i + 1}"] = (
            bid_levels[i].price if i < len(bid_levels) else float("nan")
        )
        features[f"ask_price_{i + 1}"] = (
            ask_levels[i].price if i < len(ask_levels) else float("nan")
        )

    return features


LimitOrderBook.get_features = _get_features


# %% [markdown]
# <a id="driving-the-reconstruction"></a>
#
# ### 驱动重建过程
#
# 重建器处理 MBO 消息流并定期生成快照。为提高性能，迭代使用 **numpy array**，而不是
# `to_dicts()`。


# %%
class LOBReconstructor:
    """处理 MBO 消息，重建 LOB 并计算特征。

    性能优化：
    - 将列提取为 numpy array，避免 `to_dicts()` 开销；
    - 使用整数纳秒控制快照时间，避免 datetime 转换；
    - 在紧凑循环中处理消息，降低 Python 开销。

    Usage:
        reconstructor = LOBReconstructor(snapshot_freq_ms=SNAPSHOT_FREQ_MS, n_levels=N_LEVELS)
        snapshots_df = reconstructor.process(mbo_dataframe)
    """

    def __init__(
        self,
        snapshot_freq_ms: int = 5000,
        n_levels: int = 5,
        price_scale: float | None = None,
    ):
        """初始化重建器。

        参数：
            snapshot_freq_ms：快照间隔，单位毫秒；默认 5000，即 5 秒。
            n_levels：深度特征使用的价位档数。
            price_scale：原始价格换算为美元的除数；为 `None` 时自动判断。
        """
        self.snapshot_freq_ms = snapshot_freq_ms
        self.n_levels = n_levels
        self.price_scale = price_scale  # 为 `None` 时自动判断。


# %% [markdown]
# <a id="extract-numpy-arrays"></a>
#
# ### 提取 NumPy 数组
# 将选定的 Polars 列转换为 numpy array，以便快速迭代；通常比 `to_dicts()` 快 5–10 倍。


# %%
def _mbo_to_numpy(
    messages: pl.DataFrame, ts_col: str
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """将 MBO 列提取为 numpy array，供快照循环使用。"""
    has_flags = "flags" in messages.columns
    df = messages.select(
        [
            pl.col(ts_col).alias("ts"),
            pl.col("action"),
            pl.col("side"),
            pl.col("price"),
            pl.col("size"),
            pl.col("order_id"),
        ]
        + ([pl.col("flags")] if has_flags else [])
    ).with_columns(pl.col("ts").dt.epoch("ns").alias("ts_ns"))

    return (
        df["ts"].to_numpy(),
        df["ts_ns"].to_numpy(),
        df["action"].to_numpy(),
        df["side"].to_numpy(),
        df["price"].to_numpy(),
        df["size"].to_numpy(),
        df["order_id"].to_numpy(),
        df["flags"].to_numpy() if has_flags else np.zeros(len(df), dtype=np.uint8),
    )


# %% [markdown]
# `process` 方法校验列、自动判断价格缩放、提取 numpy array，并执行快照循环。


# %%
def _prepare_mbo_arrays(
    self, messages: pl.DataFrame
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """校验列、判断价格缩放，并提取 numpy array。"""
    # 确定时间戳列。
    ts_col = "ts_event" if "ts_event" in messages.columns else "ts_recv"

    # 校验必要列。
    required = [ts_col, "action", "side", "price", "size", "order_id"]
    missing = [c for c in required if c not in messages.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 自动判断价格缩放。
    if self.price_scale is None:
        median_price = messages["price"].median()
        if median_price > 1e6:
            price_scale = PRICE_SCALE_NANODOLLARS
            print(f"  Auto-detected price format: nanodollars (scale={price_scale:.0e})")
        else:
            price_scale = PRICE_SCALE_DOLLARS
            print("  Auto-detected price format: dollars (no scaling)")
    else:
        price_scale = self.price_scale

    arrays = _mbo_to_numpy(messages, ts_col)
    return arrays + (price_scale,)


LOBReconstructor._prepare_mbo_arrays = _prepare_mbo_arrays

# %% [markdown]
# <a id="process-mbo-messages"></a>
#
# ### 处理 MBO 消息
# 逐条应用消息以更新 LOB，并定期生成快照。


# %%
def _process(self, messages: pl.DataFrame) -> pl.DataFrame:
    """处理 MBO 消息并返回 LOB 快照。

    参数：
        messages：MBO 消息 DataFrame，必要列包括：
            - `ts_event` 或 `ts_recv` 时间戳；
            - `action`、`side`、`price`、`size`、`order_id`；
            - 可选的 `flags`，用于 TOB 处理。

    返回：
        每个快照一行、包含相应特征的 DataFrame。
    """
    (
        ts_arr,
        ts_ns_arr,
        action_arr,
        side_arr,
        price_arr,
        size_arr,
        order_id_arr,
        flags_arr,
        price_scale,
    ) = self._prepare_mbo_arrays(messages)

    book = LimitOrderBook(price_scale=price_scale)
    snapshots: list[dict[str, Any]] = []
    snapshot_delta_ns = int(self.snapshot_freq_ms) * 1_000_000
    last_snapshot_ns: int | None = None

    n_messages = len(ts_ns_arr)
    for i in range(n_messages):
        action = str(action_arr[i])
        side = str(side_arr[i])
        price = float(price_arr[i])
        size = int(size_arr[i])
        order_id = int(order_id_arr[i])
        flags = int(flags_arr[i])

        book.apply(action, side, price, size, order_id, flags)

        now_ns = int(ts_ns_arr[i])
        if last_snapshot_ns is None or now_ns >= last_snapshot_ns + snapshot_delta_ns:
            features = book.get_features(self.n_levels)
            if features:
                features["timestamp"] = ts_arr[i]
                snapshots.append(features)
            last_snapshot_ns = now_ns

    # 这两类计数都需要报告：若窗口从交易时段中途开始，它们都可能正常出现；在其他情况下则应引起注意。
    if book.unknown_order_count > 0:
        print(f"  {book.unknown_order_count:,} messages named an order the book had not seen added")
    if book.negative_size_count > 0:
        print(
            f"  {book.negative_size_count:,} messages would have driven a resting size "
            f"below zero and were clamped"
        )

    return pl.DataFrame(snapshots)


LOBReconstructor.process = _process


# %% [markdown]
# <a id="3-running-it"></a>
#
# ## 3. 运行重建
#
# 根据 MBO 消息样本重建 LOB，并分析结果。

# %%
mbo_sample = None
lob = None

if mbo is not None and len(mbo) > 0:
    # 示例只使用前 10 分钟；完整重建的计算量较大。
    ts_col = "ts_event" if "ts_event" in mbo.columns else "ts_recv"
    first_ts = mbo.select(pl.col(ts_col).first()).item()
    end_time = first_ts + pl.duration(minutes=10)
    mbo_sample = mbo.filter(pl.col(ts_col) <= end_time)

    print("Sample period: 10 minutes")
    print(f"Messages: {len(mbo_sample):,}")

    # 显示动作分布。
    print("\nAction distribution:")
    print(mbo_sample.group_by("action").len().sort("action"))

    # 重建 LOB。
    print("\nReconstructing LOB...")
    reconstructor = LOBReconstructor(snapshot_freq_ms=SNAPSHOT_FREQ_MS, n_levels=N_LEVELS)
    lob = reconstructor.process(mbo_sample)
    print(f"Snapshots: {len(lob):,}")

    print("\nSample LOB features:")
    print(lob.head())

# %% [markdown]
# <a id="4-what-the-spread-did"></a>
#
# ## 4. 价差的变化
#
# 在考虑价格冲击之前，价差就是一轮买卖的成本：以卖价买入、以买价卖出，两者之差就是损失。下方从四个角度展示价差：
# 它在所选时间窗口内如何变化、数值如何分布、中间价如何变化，以及价差是否随价格水平变化。
#
# 最后一个面板需要谨慎解读，因为两种不同因素都可能造成倾斜。以基点表示的价差将价格作为分母，因此即使流动性不变，
# 同一美元价差在更高股价下看起来也会更小。另一方面，美元价差本身也会随流动性变化，这才是通常希望观察的效应。该
# 散点图无法区分两者：它只能显示是否存在关系，不能说明是哪种机制造成的。
#
# DataBento 的消息时间戳采用 UTC，本 Notebook 没有进行时区转换，因此下方时间轴显示 UTC，而不是交易所本地时间。

# %%
if lob is not None and len(lob) > 0:
    print("=== Spread Statistics ===\n")
    print(f"Mean spread: ${lob['spread'].mean():.4f}")
    print(f"Median spread: ${lob['spread'].median():.4f}")
    print(f"Mean spread (bps): {lob['spread_bps'].mean():.2f}")
    print(f"Std spread (bps): {lob['spread_bps'].std():.2f}")

    # 仅在可视化边界转换为 pandas。
    lob_pd = lob.to_pandas()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 价差时序。
    ax = axes[0, 0]
    ax.plot(lob_pd["timestamp"], lob_pd["spread_bps"], alpha=0.7, linewidth=0.8)
    ax.axhline(lob_pd["spread_bps"].mean(), color="red", linestyle="--", label="Mean", alpha=0.7)
    ax.set_title("Spread through the window")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Spread (bps)")
    ax.legend()

    # 价差分布。
    ax = axes[0, 1]
    ax.hist(lob_pd["spread_bps"], bins=50, edgecolor="white", alpha=0.7)
    ax.axvline(lob_pd["spread_bps"].mean(), color="red", linestyle="--", label="Mean")
    ax.axvline(lob_pd["spread_bps"].median(), color="green", linestyle="--", label="Median")
    ax.set_title("Distribution of the spread across snapshots")
    ax.set_xlabel("Spread (bps)")
    ax.set_ylabel("Frequency")
    ax.legend()

    # 中间价。
    ax = axes[1, 0]
    ax.plot(lob_pd["timestamp"], lob_pd["mid_price"], alpha=0.7, linewidth=0.8)
    ax.set_title("Mid price through the window")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Price ($)")

    # 价差与价格水平。
    ax = axes[1, 1]
    ax.scatter(lob_pd["mid_price"], lob_pd["spread_bps"], alpha=0.3, s=10)
    ax.set_title("Spread against the price level it was quoted at")
    ax.set_xlabel("Mid price ($)")
    ax.set_ylabel("Spread (bps)")

    show_with_alt(
        fig,
        "Four panels in a two-by-two grid. Top left plots the spread in basis points against time as a thin line with a dashed horizontal line at its mean. Top right is a histogram of the same spreads with dashed vertical lines at the mean and the median. Bottom left plots the mid price against time. Bottom right scatters the spread in basis points against the mid price in dollars, one point per snapshot.",
    )

# %% [markdown]
# <a id="5-what-was-resting-behind-the-touch"></a>
#
# ## 5. 最优档之后的挂单深度
#
# 深度表示各价位上的挂单数量。深度不平衡定义为买盘深度减去卖盘深度，再除以两者总和，其取值在 -1 到 1 之间，是
# 预测下一次价格变动的经典候选指标之一：买盘挂单多于卖盘，通常被解读为买入意愿强于卖出意愿。
#
# 下方第四个面板会检验这种解读：将每个快照的不平衡值与其后的中间价变化绘制为散点。应观察点云形态，而不是单个点：
# 若存在关系，点云会呈倾斜状；若不存在，点云则较为圆散。单个标的在一个时间窗口内的结果不足以定论。
#
# `03_itch_lob_analysis` 会在股票截面上执行相关检验，但测量的是另一种量：统计某个时间间隔内新增和移除的股数，
# 并与下一分钟收益率比较。这里的深度不平衡是某一时点挂单状态的快照。两者相关，但不是同一预测指标，也不对应相同的
# 预测期限。

# %%
# 深度统计与数据准备。
if lob is not None and len(lob) > 0:
    print("=== Depth Statistics ===\n")
    print(f"Mean bid depth: {lob['bid_depth'].mean():,.0f}")
    print(f"Mean ask depth: {lob['ask_depth'].mean():,.0f}")
    print(f"Mean depth imbalance: {lob['depth_imbalance'].mean():.4f}")
    print(f"Std depth imbalance: {lob['depth_imbalance'].std():.4f}")

    # 加入价格变化，供预测能力分析。
    lob_pd = lob.to_pandas()
    lob_pd["price_change"] = lob_pd["mid_price"].pct_change() * 10000  # 单位为基点。

# %%
# 四面板深度可视化：深度、不平衡时序、分布与预测关系。
if lob is not None and len(lob) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.fill_between(
        range(len(lob_pd)), lob_pd["bid_depth"], alpha=0.5, label="Bid Depth", color="green"
    )
    ax.fill_between(
        range(len(lob_pd)), -lob_pd["ask_depth"], alpha=0.5, label="Ask Depth", color="red"
    )
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("Depth resting on each side, by snapshot")
    ax.set_xlabel("Snapshot number")
    ax.set_ylabel("Depth (shares)")
    ax.legend()

    ax = axes[0, 1]
    colors = ["green" if x > 0 else "red" for x in lob_pd["depth_imbalance"]]
    ax.bar(range(len(lob_pd)), lob_pd["depth_imbalance"], color=colors, alpha=0.5, width=1.0)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("Depth imbalance, by snapshot")
    ax.set_xlabel("Snapshot number")
    ax.set_ylabel("(bid depth - ask depth) / total depth")

    ax = axes[1, 0]
    ax.hist(lob_pd["depth_imbalance"], bins=50, edgecolor="white", alpha=0.7)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_title("Distribution of depth imbalance")
    ax.set_xlabel("Imbalance")
    ax.set_ylabel("Frequency")

    ax = axes[1, 1]
    ax.scatter(
        lob_pd["depth_imbalance"].iloc[:-1], lob_pd["price_change"].iloc[1:], alpha=0.3, s=10
    )
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_title("Depth imbalance against the next snapshot's price change")
    ax.set_xlabel("Depth imbalance at t")
    ax.set_ylabel("Mid-price change from t to t+1 (bps)")

    show_with_alt(
        fig,
        "Four panels in a two-by-two grid, indexed by snapshot number rather than clock time. Top left fills bid depth upward in green and ask depth downward in red about a zero line. Top right is a bar chart of depth imbalance per snapshot, each bar coloured green above zero and red below. Bottom left is a histogram of those imbalances with a dashed line at zero. Bottom right scatters the imbalance at one snapshot against the mid-price change to the next, in basis points, with reference lines at zero on both axes.",
    )

# %% [markdown]
# <a id="6-saving-the-snapshots"></a>
#
# ## 6. 保存快照

# %%
if lob is not None:
    output_path = OUTPUT_DIR / f"{SYMBOL}_lob_features.parquet"
    lob.write_parquet(output_path)
    print(f"Saved {len(lob):,} snapshots to {display_path(output_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# <a id="mbo-message-semantics"></a>
#
# ### MBO 消息语义
#
# | 动作 | 含义 | 是否更新订单簿 |
# |------|------|----------------|
# | **A** | 新增订单 | 是 |
# | **M** | 修改订单价格或数量 | 是 |
# | **C** | 部分或全部撤单 | 是 |
# | **F** | 成交并减少簿上订单数量 | 是 |
# | **T** | 仅供记录的成交消息 | 否 |
# | **R** | Reset/清空订单簿 | 是，清空全部状态 |
#
# <a id="tob-handling-iexg-nyse-national"></a>
#
# ### TOB 处理（IEXG、NYSE National）
#
# 部分场所只提供 top-of-book 数据。当 `flags & F_TOB` 时：
# - **Add**：使用新的 top-of-book 替换整侧；
# - **UNDEF_PRICE**：清空整侧，表示没有深度。
#
# <a id="features-computed"></a>
#
# ### 计算的特征
#
# | 特征 | 含义 |
# |------|------|
# | `spread_bps` | 以基点表示的买卖价差 |
# | `depth_imbalance` | `(bid_depth - ask_depth) / total_depth` |
# | `bid_size_N`、`ask_size_N` | 第 N 档深度 |
#
# <a id="performance-notes"></a>
#
# ### 性能说明
#
# - **Array 迭代**通常比 `to_dicts()` 快 5–10 倍；
# - **整数纳秒**避免 datetime 转换开销；
# - **使用 Counter 维护价位**可使增减操作达到 O(1)，只在查询时排序。
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# 1. **Bar 构建**：参见 `17_databento_bar_sampling`。
# 2. **订单流不平衡分析**：参见 `09_databento_mbo_analysis`。
# 3. **特征工程**：参见第 8 章的 Notebook。
#
# ---
#
# **参考资料**：
# - Databento MBO schema：https://databento.com/docs/schemas-and-data-formats/mbo
# - Databento LOB 示例：https://databento.com/docs/examples/order-book/limit-order-book
# - López de Prado (2018): "Advances in Financial Machine Learning"
