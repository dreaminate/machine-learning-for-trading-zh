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
# <a id="order-book-reconstruction-from-nasdaq-itch-messages"></a>
#
# # 根据 NASDAQ ITCH 消息重建订单簿
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 根据 NASDAQ 逐笔委托（MBO）消息，为单个标的的单个交易日重建**限价订单簿（LOB）**，生成秒级最优档快照序列及
# 每秒订单流不平衡（OFI）。重建过程会在内部跟踪每笔未成交订单；每个快照记录最高买价、最低卖价，以及各自挂单股数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 将一个交易日中的 `A`/`F`/`D`/`X`/`E`/`C`/`U` 消息转换为订单簿，并随时查询买卖双方每个价位的挂单股数；
# - 跟踪 Replace（`U`）消息如何撤销一个订单编号并生成新编号，并说明为什么只读取新增订单的重建方式无法处理连续替换；
# - 统计交叉报价（即买价高于卖价）来检查重建结果；真实订单簿中不会出现这种情况，因此它可作为重建错误；
# - 计算每秒订单流不平衡：买盘新增股数减去买盘移除股数，再减去卖盘新增股数减去卖盘移除股数。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 中存在已解析的
#   ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成；
# - 熟悉 §3.2 的数据源分类和 §3.3 的 LOB 重建算法。
#
# **输出**：每秒 LOB 快照保存在
# `03_market_microstructure/output/nasdaq_itch/order_book/{SYMBOL}/lob_snapshots.parquet`.

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""根据 NASDAQ ITCH MBO 消息重建限价订单簿。"""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from limit_orderbook import (
    get_stock_locate_mapping,
    load_itch_messages,
    reconstruct_lob_with_ofi,
)

from data.equities.loader import load_nasdaq_itch
from utils.paths import display_path, get_output_dir
from utils.style import show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `SYMBOL` 和 `TRADING_DATE` 用于选择要重建的标的和交易日。ITCH 是覆盖整个交易场所的数据 feed，而每个订单簿只
# 描述一个标的在一个交易日内的状态。
#
# `START_TIME` 和 `END_TIME` 限定的是*保留*的快照，而不是读取的消息。美国股票交易场所的常规交易时段为东部时间
# 09:30 至 16:00，读者通常需要查看这段时间内的订单簿。`START_TIME` 之前的消息仍必须处理，因为盘前 04:00 添加的
# 订单可能在 09:31 被删除；若未曾将其加入订单簿，之后就无法扣减其股数。
#
# `MESSAGE_LIMIT` 限制每种消息类型的读取数量。AAPL 一个标的日有数百万条消息，完整处理约需一分钟；设置较小的上限，
# 可以在执行相同代码路径的同时缩短首次试跑时间。`None` 表示读取全部消息，仓库中记录的运行就是这样设置的。
#
# `SNAPSHOT_FREQ` 设置订单簿快照的记录频率，只接受 `100ms`、`500ms`、`1s`、`5s`、`10s` 或 `1min`；其他值
# 会被拒绝，不会静默地按 1 秒处理。1 秒的频率足以观察流动性变化，也能将一个交易日控制在数万行；若设为 `100ms`，
# 行数和内存占用都会增至十倍。

# %% tags=["parameters"]
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
START_TIME = "09:30:00"
END_TIME = "16:00:00"
MESSAGE_LIMIT = None
SNAPSHOT_FREQ = "1s"

# %% [markdown]
# 批量处理多个标的时，可在环境变量中设置 `ITCH_SYMBOL`，无需修改上方单元；未设置该变量时使用这里的参数值。

# %%
symbol = os.environ.get("ITCH_SYMBOL", SYMBOL)

ITCH_DIR = load_nasdaq_itch(get_base_path=True)
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "order_book"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Input messages:   {display_path(ITCH_DIR)}")
print(f"Output directory: {display_path(OUTPUT_DIR)}")

# %%
# 检查由 `01_itch_parser` 或 Rust 解析器生成的 ITCH 数据。
assert ITCH_DIR.exists(), (
    f"Parsed ITCH data not found at {ITCH_DIR}.\n"
    "Run the ITCH pipeline first:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py (Section 4) or Rust parser (Section 6)"
)
msg_types = sorted([d.name for d in ITCH_DIR.iterdir() if d.is_dir()])
assert len(msg_types) > 0, f"No message types in {ITCH_DIR} — run 01_itch_parser first"
print(f"Available message types: {msg_types}")

# %% [markdown]
# <a id="1-understanding-itch-message-types"></a>
#
# ## 1. 理解 ITCH 消息类型
#
# NASDAQ ITCH v5.0 提供逐笔委托（MBO）数据，包含以下主要消息类型：
#
# | 类型 | 名称 | 含义 |
# |------|------|------|
# | **A** | Add Order | 新限价委托进入订单簿 |
# | **F** | Add Order (MPID) | 与 A 相同，并包含市场参与者 ID |
# | **E** | Order Executed | 订单部分或全部成交 |
# | **C** | Order Executed w/Price | 以不同价格成交，常涉及隐藏订单 |
# | **X** | Order Cancel | 部分撤单 |
# | **D** | Order Delete | 从订单簿中完全删除订单 |
# | **U** | Order Replace | 修改价格或数量，语义等同撤单后重报 |
# | **P** | Trade | 非展示成交 |
#
# **价格格式**：以隐含四位小数的整数表示，因此字段值 3212000 对应 321.20 美元。
#
# **时区说明**：ITCH 时间戳是美国东部时间午夜以来的纳秒数，即交易所本地时间。
# 数据本身不带时区；与其他数据源 Join 之前，应先转换为 `America/New_York`。


# %% [markdown]
# <a id="2-load-messages-for-target-symbol"></a>
#
# ## 2. 加载目标标的消息
#
# 加载 LOB 重建所需的全部消息类型，并预先执行 Join，为 D/X/E 消息补充价格与买卖方向。

# %%
# 从 R 消息中获取本标的对应的 stock_locate 编号。
stock_map = get_stock_locate_mapping(ITCH_DIR)
assert symbol in stock_map, f"Symbol {symbol} not found in stock directory"
symbol_locate = stock_map[symbol]
print(f"Symbol {symbol} has stock_locate = {symbol_locate}")

# %% [markdown]
# 新增订单有两种消息类型：`A` 不包含会员标识符，`F` 则包含。重建过程不使用该标识符，因此会合并两种消息构建订单簿。
# 一个完整交易日始终包含这两种消息；`load_itch_messages` 在存储中没有某种类型时会返回 None，因此缺少其中一种说明
# 数据不完整——解析可能提前停止，或使用了缩减样例——此时会根据现有消息构建订单簿。

# %%
# A 和 F 类型的新增订单消息都包含 `stock` 列。
add_a = load_itch_messages(ITCH_DIR, "A", symbol=symbol, max_messages=MESSAGE_LIMIT)
add_f = load_itch_messages(ITCH_DIR, "F", symbol=symbol, max_messages=MESSAGE_LIMIT)

# 选择公共列后合并 A 与 F 消息。
common_cols = [
    "stock_locate",
    "tracking_number",
    "timestamp",
    "order_reference_number",
    "buy_sell_indicator",
    "shares",
    "stock",
    "price",
]
add_frames = [df.select(common_cols) for df in (add_a, add_f) if df is not None]
assert add_frames, (
    f"No add messages of either type for {symbol} in {ITCH_DIR}. The book cannot be built "
    "without them; check that the parse wrote the A and F directories."
)
if add_f is None:
    print("No F (add with attribution) messages in this store; building the book from A alone")
add_orders = pl.concat(add_frames)

# D、X、E、C、U 消息不含 `stock` 列，因此按 stock_locate 筛选。
deletes = load_itch_messages(ITCH_DIR, "D", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)
cancels = load_itch_messages(ITCH_DIR, "X", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)
executions = load_itch_messages(
    ITCH_DIR, "E", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT
)
executions_c = load_itch_messages(
    ITCH_DIR, "C", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT
)
replaces = load_itch_messages(ITCH_DIR, "U", stock_locate=symbol_locate, max_messages=MESSAGE_LIMIT)

# P 类型的成交消息包含 `stock` 列。
trades = load_itch_messages(ITCH_DIR, "P", symbol=symbol, max_messages=MESSAGE_LIMIT)


def n_messages(frame: pl.DataFrame | None) -> int:
    """返回消息数量；存储中不存在该类型时返回 0。"""
    return 0 if frame is None else len(frame)


def until(frame: pl.DataFrame | None, cutoff: datetime) -> pl.DataFrame | None:
    """返回截至 `cutoff` 的消息；若缺少该类型，则继续返回 None。"""
    return None if frame is None else frame.filter(pl.col("timestamp") <= cutoff)


# %% [markdown]
# <a id="why-the-add-messages-are-not-enough-on-their-own"></a>
#
# ### 为什么仅靠新增订单消息还不够
#
# `D`、`X` 或 `E` 消息只包含订单编号。要知道它作用于哪个价位，就必须查出该编号对应的订单。直观做法是到 `A`/`F`
# 新增消息中查找每个编号，但这样会漏掉当天很大一部分数据，因为 Replace（`U`）消息会撤销一个编号并生成*新的*编号。
# 在 `A → U` 之后，当前有效订单是 `U` 创建的订单；之后的 `D` 消息会引用这个从未出现在新增消息中的编号。
#
# 因此，重建过程会维护自己的有效订单池，并在处理过程中将 `U` 的结果加入订单池，而不是事先只根据新增消息解析编号。
# 下方单元会测量对这个标的日采用“先查新增消息”方式会漏掉多少数据。
#
# 只有在处理完整交易日时，这项测量才有意义。`MESSAGE_LIMIT` 会分别截断每种消息类型，因此设置上限后，缺少某个编号
# 也可能只是因为对应的新增消息位于截断位置之后；单元会注明当前报告的是哪种情况。


# %%
def share_not_in_adds(frame: pl.DataFrame, ref_col: str) -> tuple[int, int]:
    """统计 `ref_col` 中有多少订单编号从未由 A/F 新增消息创建。"""
    if frame is None or frame.height == 0:
        return 0, 0
    missing = (
        frame.select(ref_col)
        .join(add_refs, left_on=ref_col, right_on="order_reference_number", how="anti")
        .height
    )
    return missing, frame.height


add_refs = add_orders.select("order_reference_number").unique()
complete_day = MESSAGE_LIMIT is None
u_reason = (
    "came from another U rather than an add"
    if complete_day
    else "is absent from the loaded add sample"
)
dxe_reason = "no add ever created" if complete_day else "absent from the loaded add sample"
if not complete_day:
    print(
        f"MESSAGE_LIMIT={MESSAGE_LIMIT:,} truncates each message type separately, so the "
        f"counts below describe this sample, not the day."
    )

missing_u, total_u = share_not_in_adds(replaces, "original_order_reference_number")
if total_u:
    print(f"\nReplace (U) messages: {total_u:,}")
    print(f"  ...whose replaced order {u_reason}: {missing_u:,} ({missing_u / total_u * 100:.1f}%)")

missing_dxe, total_dxe = 0, 0
for frame in (deletes, cancels, executions):
    missing, total = share_not_in_adds(frame, "order_reference_number")
    missing_dxe += missing
    total_dxe += total
if total_dxe:
    print(f"\nD/X/E messages: {total_dxe:,}")
    print(
        f"  ...naming an order {dxe_reason}: {missing_dxe:,} ({missing_dxe / total_dxe * 100:.1f}%)"
    )

# %%
print(f"\nSymbol: {symbol}")
print(f"Trading Date: {TRADING_DATE}")
print("\nMessage counts:")
print(f"  Add orders (A+F): {len(add_orders):,}")
print(f"  Deletes (D): {n_messages(deletes):,}")
print(f"  Cancels (X): {n_messages(cancels):,}")
print(f"  Executions (E): {n_messages(executions):,}")
print(f"  Replaces (U): {n_messages(replaces):,}")
print(f"  Trades (P): {n_messages(trades):,}")

# %% [markdown]
# 新增消息的前几行展示了重建过程读取的字段：`order_reference_number` 是后续 `D`、`X` 或 `E` 消息引用的订单编号；
# `buy_sell_indicator` 指明买卖方向；`price` 和 `shares` 则表示订单的挂单价位和股数。

# %%
add_orders.head(5)

# %% [markdown]
# 并非每笔新增订单都用于立即成交。以市场价格为基准的订单，以及远离最优报价的挂单，可能位于接近零或数十万的哨兵
# 价格上，因此绝对最小值和最大值无法说明该标的实际交易在哪些价位。第 1 和第 99 百分位数更能界定可见流动性的实际分布范围。

# %%
add_prices = add_orders["price"]
print(f"Price range (min to max):        ${add_prices.min():,.2f} - ${add_prices.max():,.2f}")
print(
    f"Central range (1st to 99th pct): "
    f"${add_prices.quantile(0.01):,.2f} - ${add_prices.quantile(0.99):,.2f}"
)

# %% [markdown]
# <a id="3-order-book-reconstruction-algorithm"></a>
#
# ## 3. 订单簿重建算法
#
# <a id="two-structures-and-why-both-are-needed"></a>
#
# ### 两种数据结构，以及为什么两者缺一不可
#
# 重建过程维护**订单池**和**订单簿**两种结构。订单池将每个有效订单编号映射到买卖方向、价格和*剩余*股数；订单簿
# 则记录每个价位上买卖双方的挂单总股数：
#
# ```
# pool = {order_ref: (side, price, shares_remaining), ...}
# book = {
#     "B": {price: total_shares, ...},  # 买盘
#     "S": {price: total_shares, ...},  # 卖盘
# }
# ```
#
# 仅有订单簿无法处理消息，因为 `D` 和 `E` 指定的是订单，而不是价格。仅有订单池则无法在不扫描的情况下回答最优档
# 报价是什么。因此，每条消息都会先查询订单池，找到它作用的价位，再更新订单簿中的股数：
#
# | 消息 | 订单池 | 订单簿 |
# |------|--------|--------|
# | `A`/`F` 新增 | 记录新订单 | 在对应价格上增加股数 |
# | `D` 删除 | 移除订单 | 扣除该订单的剩余股数 |
# | `X` 撤单 | 减少剩余股数 | 扣除撤销的股数 |
# | `E` 执行 | 减少剩余股数 | 扣除成交的股数 |
# | `C` 带价格执行 | 减少剩余股数 | 按订单原挂单价扣除股数 |
# | `U` 替换 | 撤销旧编号并记录新编号 | 在旧价位扣除股数，在新价位增加股数 |
#
# 只有记录剩余股数，`D` 才能正确处理。若一笔新增 500 股的订单已经成交 300 股，订单簿中只剩 200 股；删除消息也应
# 只扣除 200 股。若按原始数量扣除 500 股，价位上的股数就会变成负数。
#
# `limit_orderbook` 中的 `reconstruct_lob_with_ofi` 会在编译后的循环中执行上述处理；`14_itch_bar_sampling` 也会
# 调用同一模块。

# %% [markdown]
# <a id="4-run-reconstruction"></a>
#
# ## 4. 执行重建

# %% [markdown]
# 从交易日开始直到 `END_TIME` 的所有消息都会处理，但只保留 `START_TIME` 之后的快照。两个时间边界不同，是因为在
# 第一条快照有意义之前，订单池必须先积累状态：盘前 04:00 新增、05:00 部分成交、09:31 删除的订单，只有在这三条
# 消息都被读取后，订单簿状态才正确。若从 09:30 才开始读取，删除消息到来时，订单池中还没有这笔订单。

# %%
start_time = datetime.strptime(f"{TRADING_DATE} {START_TIME}", "%Y-%m-%d %H:%M:%S")
end_time = datetime.strptime(f"{TRADING_DATE} {END_TIME}", "%Y-%m-%d %H:%M:%S")

add_all = add_orders.filter(pl.col("timestamp") <= end_time)
del_all = until(deletes, end_time)
can_all = until(cancels, end_time)
exec_all = until(executions, end_time)
exec_c_all = until(executions_c, end_time)
rep_all = until(replaces, end_time)

print(f"Messages for LOB reconstruction (up to {end_time.time()}):")
print(f"  Add orders: {len(add_all):,}")
print(f"  Deletes: {n_messages(del_all):,}")
print(f"  Cancels: {n_messages(can_all):,}")
print(f"  Executions (E): {n_messages(exec_all):,}")
print(f"  Executions (C): {n_messages(exec_c_all):,}")
print(f"  Replaces: {n_messages(rep_all):,}")

# %% [markdown]
# 重建过程在编译后的内核中遍历消息，并同步累计订单流不平衡；因此构建订单簿和测量订单流是在同一遍处理中完成的。

# %%
lob = reconstruct_lob_with_ofi(
    add_all,
    del_all,
    can_all,
    exec_all,
    executions_c=exec_c_all,
    replaces=rep_all,
    snapshot_freq=SNAPSHOT_FREQ,
)

# 重建使用当日全部历史，输出只保留 RTH 快照。
if len(lob) > 0:
    lob = lob.filter(pl.col("timestamp") >= start_time)

assert len(lob) > 0, (
    f"LOB reconstruction returned 0 snapshots for {symbol} on {TRADING_DATE}. "
    "Check that the trading date has parsed ITCH messages on disk."
)

# %%
print(f"LOB snapshots: {len(lob):,}")

# %%
lob.head()

# %% [markdown]
# <a id="spread-validity"></a>
#
# ### 价差有效性
#
# 交叉报价指快照中的最高买价高于最低卖价。真实订单簿不会处于这种状态，因为这两个订单本应已经成交。因此，每个交叉
# 快照都表示重建有误：可能是漏掉了消息，或从错误的价位扣除了股数。下方的计数就是重建错误率。

# %%
valid_count = (lob["spread"] > 0).sum()
crossed_count = (lob["spread"] < 0).sum()
print(f"Valid spreads (spread > 0): {valid_count:,} ({valid_count / len(lob) * 100:.1f}%)")
print(f"Crossed quotes (spread < 0): {crossed_count:,} ({crossed_count / len(lob) * 100:.1f}%)")

# %% [markdown]
# <a id="order-flow-imbalance-per-second"></a>
#
# ### 每秒订单流不平衡
#
# OFI =（买盘新增量 − 买盘移除量）−（卖盘新增量 − 卖盘移除量），按 1 秒聚合。
# 累计 OFI 用于刻画交易日内的净买卖压力。

# %%
lob.select(
    pl.col("ofi").mean().alias("mean"),
    pl.col("ofi").std().alias("std"),
    pl.col("ofi").quantile(0.5).alias("median"),
    pl.col("ofi").min().alias("min"),
    pl.col("ofi").max().alias("max"),
)

# %% [markdown]
# <a id="5-visualize-order-book-dynamics"></a>
#
# ## 5. 可视化订单簿动态
#
# 价差和不平衡指标的完整时序分析见 **`03_itch_lob_analysis`**。本节只观察市场深度，
# 用于检查重建后的订单簿结构。

# %%
# 为该标的创建输出目录。
symbol_dir = OUTPUT_DIR / symbol
symbol_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="market-depth-through-the-session"></a>
#
# ### 整个交易时段内的市场深度
#
# 上下两个面板共用覆盖整个交易日的时间轴。上方面板显示每分钟累计的带符号订单流不平衡；下方面板显示每分钟内最高
# 买价和最低卖价上的挂单股数均值。

# %%
ALT_LOB_DYNAMICS = "Two stacked line charts sharing a time axis across one trading session. The upper panel plots order-flow imbalance per minute as a single dark line oscillating about a dashed zero line, with the vertical range clipped to the first and ninety-ninth percentiles. The lower panel plots two lines, bid depth in green and ask depth in red, showing the shares resting at the top of the book in each minute."

# %%
lob_pd = lob.to_pandas().set_index("timestamp")
ofi_1m = (
    lob_pd[["ofi", "bid_size_0", "ask_size_0"]]
    .resample("1min")
    .agg({"ofi": "sum", "bid_size_0": "mean", "ask_size_0": "mean"})
)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax1 = axes[0]
ofi_series = ofi_1m["ofi"].fillna(0)
ofi_series.plot(ax=ax1, color="#1E3A5F", linewidth=1.0, label="1-min OFI")
ax1.axhline(0, color="gray", linestyle="--", linewidth=0.5)
ofi_values = ofi_series.to_numpy()
if len(ofi_values):
    low, high = np.nanpercentile(ofi_values, [1, 99])
    pad = max(abs(low), abs(high)) * 0.15
    ax1.set_ylim(low - pad, high + pad)
ax1.set_title(f"{symbol} order-flow imbalance per minute")
ax1.set_ylabel("OFI (shares per minute)")
ax1.legend(loc="upper right")

ax2 = axes[1]
ofi_1m["bid_size_0"].plot(ax=ax2, label="Bid depth (top of book)", color="green", alpha=0.7)
ofi_1m["ask_size_0"].plot(ax=ax2, label="Ask depth (top of book)", color="red", alpha=0.7)
ax2.set_title(f"{symbol} shares resting at the best bid and the best ask, per minute")
ax2.set_ylabel("Shares")
ax2.set_xlabel("Time (US/Eastern)")
ax2.legend()

show_with_alt(fig, ALT_LOB_DYNAMICS)

# %% [markdown]
# `03_itch_lob_analysis` 会进一步分析这些快照，研究深度不平衡，以及订单流能否预示下一次价格变动。

# %% [markdown]
# <a id="6-save-results"></a>
#
# ## 6. 保存结果

# %%
output_file = symbol_dir / "lob_snapshots.parquet"
lob.write_parquet(output_file)
print(f"Saved LOB snapshots to: {display_path(output_file)}")
print(f"Rows: {lob.height:,}  Columns: {lob.width}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **跟踪订单剩余数量，而不是最初数量。** 一笔 500 股的新增订单在先后成交 100 股和 200 股后，还剩 200 股；删除
#    时也应只移除这 200 股。若扣除原始的 500 股，价位上的股数就会变成负数，并在该交易时段后续处理中持续累积错误。
# 2. **替换会生成新订单。** `U` 会撤销一个订单编号并生成另一个编号，因此若只根据新增消息查找编号，所有被替换过的订单
#    都会丢失。本 Notebook 前面打印的计数展示了该问题在这个标的日中的影响程度。
# 3. **从交易日开始读取，从开盘时段开始保存快照。** 两个时间窗口不同：订单池必须读取盘前新增消息，因为后续消息可能
#    会引用这些订单。
# 4. **`C` 报告的成交价可能从未显示在订单簿中。** 该消息携带 `execution_price`，表示成交实际发生的价格；但从订单簿
#    移除的股数仍应从订单原挂单价扣除，因为订单曾在该价位显示。`P` 消息始终表示非展示成交，因此它们从未进入可见订单
#    簿，也不会改变订单簿状态。
# 5. **交叉报价比例就是重建错误率。** 真实订单簿中不会出现交叉报价，因此该比例是直接的重建检查，而不是市场现象。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只覆盖一个交易场所。ITCH 记录的是路由到 NASDAQ 的活动，因此重建的是 NASDAQ 订单簿，而不是美国所有交易场所的
#   综合报价。
# - 快照只记录订单簿最优档。订单池包含所有价位，但写出的数据只有最高买价、最低卖价及各自的挂单股数。
# - 隐藏流动性本身不可见：从未展示的订单不会进入可见订单簿，只能观察到其成交消息（`P`）。
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **`03_itch_lob_analysis`**：价差动态、OFI 预测能力与流动性谱。
# - **第 8 章**：使用 LOB 指标开展特征工程。
# - **第 19 章**：使用市场深度和不平衡指标建立价格冲击模型。
#
# ---
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).
#   *Trades, Quotes and Prices: Financial Markets Under the Microscope*.
#   Cambridge University Press.
#   [https://doi.org/10.1017/9781009028943](https://doi.org/10.1017/9781009028943)
#
# - Gould, M. D., Porter, M. A., Williams, S., McDonald, M., Fenn, D. J., & Howison, S. D. (2013).
#   "Limit order books." *Quantitative Finance*, 13(11), 1709-1742.
#   [https://doi.org/10.1080/14697688.2013.803148](https://doi.org/10.1080/14697688.2013.803148)
