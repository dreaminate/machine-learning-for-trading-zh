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
# # 根据 NASDAQ ITCH 消息重建订单簿
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 使用 NASDAQ ITCH message-by-order（MBO）数据，重建单个标的在单个交易日的
# **限价订单簿（LOB）**。输出为 1 秒频率的 top-of-book 快照，包括最优买卖价、对应
# 挂单量以及每秒订单流不平衡（OFI）。重建过程在内部追踪完整的逐笔订单状态，输出
# 快照只记录最优买卖盘。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 将 ITCH `A`/`F`/`D`/`X`/`E`/`C`/`U` 消息更新到订单簿状态，并正确处理
#   Replace（`U`）链和订单池；
# - 通过价差为正的比例检验重建质量，目标是超过 99% 的快照未发生买卖盘交叉；
# - 生成每秒 OFI，作为短周期订单流信号的基础；
# - 理解逐笔订单追踪与价位聚合各自的用途和取舍。
#
# ## 对应章节
#
# §3.3“从原始消息到限价订单簿”。
#
# ## 前置条件
#
# - `data/equities/market/microstructure/nasdaq_itch/messages/` 中存在已解析的
#   ITCH 消息 Parquet，由 `01_itch_parser` 或 Rust 解析器生成；
# - 熟悉 §3.2 的数据源分类和 §3.3 的 LOB 重建算法。
#
# **输出**：每秒 LOB 快照保存至
# `output/ch03/nasdaq_itch/order_book/{SYMBOL}/lob_snapshots.parquet`.

# %% [markdown]
# ## 环境准备

# %%
"""根据 NASDAQ ITCH MBO 消息重建限价订单簿。"""

import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from limit_orderbook import (
    get_stock_locate_mapping,
    load_itch_messages,
    reconstruct_lob_with_ofi,
)

from data.equities.loader import load_nasdaq_itch
from utils.paths import get_output_dir

# %%
# 输入：标准数据目录中的预解析 ITCH 消息。
ITCH_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：按标的组织的 LOB 快照。
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "order_book"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Input messages: {ITCH_DIR}")
print(f"Output directory: {OUTPUT_DIR}")

# %% tags=["parameters"]
# 配置参数；CI 通过 Papermill 注入覆盖值。
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
START_TIME = "09:30:00"
END_TIME = "16:00:00"
MAX_MESSAGES = 0  # 0 表示读取全部消息。

# %%
# 批量处理时可通过环境变量覆盖标的代码。
SYMBOL = os.environ.get("ITCH_SYMBOL", SYMBOL)

# 规范化 `MAX_MESSAGES`：0 表示不设上限。
if MAX_MESSAGES == 0:
    MAX_MESSAGES = None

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
# ## 1. 理解 ITCH 消息类型
#
# NASDAQ ITCH 5.0 提供 message-by-order（MBO）数据，重建订单簿主要使用以下类型：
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
# **价格格式**：整数隐含 4 位小数，例如 3212000 表示 321.20 美元。
#
# **时区说明**：ITCH 时间戳是美国东部时间午夜以来的纳秒数，即交易所本地时间。
# 数据本身不带时区；与其他数据源 Join 之前，应先转换为 `America/New_York`。


# %% [markdown]
# ## 2. 加载目标标的消息
#
# 加载 LOB 重建所需的全部消息类型，并预先执行 Join，为 D/X/E 消息补充价格与买卖方向。

# %%
# %%
# 从 R 消息取得目标标的的 `stock_locate` ID。
stock_map = get_stock_locate_mapping(ITCH_DIR)
assert SYMBOL in stock_map, f"Symbol {SYMBOL} not found in stock directory"
symbol_locate = stock_map[SYMBOL]
print(f"Symbol {SYMBOL} has stock_locate = {symbol_locate}")

# %%
# Add Order（A 和 F 类型）包含 `stock` 列。
add_a = load_itch_messages(ITCH_DIR, "A", symbol=SYMBOL, max_messages=MAX_MESSAGES)
add_f = load_itch_messages(ITCH_DIR, "F", symbol=SYMBOL, max_messages=MAX_MESSAGES)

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
add_orders = pl.concat([add_a.select(common_cols), add_f.select(common_cols)])

# D、X、E、C、U 消息没有 `stock` 列，需按 `stock_locate` 筛选。
deletes = load_itch_messages(ITCH_DIR, "D", stock_locate=symbol_locate, max_messages=MAX_MESSAGES)
cancels = load_itch_messages(ITCH_DIR, "X", stock_locate=symbol_locate, max_messages=MAX_MESSAGES)
executions = load_itch_messages(
    ITCH_DIR, "E", stock_locate=symbol_locate, max_messages=MAX_MESSAGES
)
executions_c = load_itch_messages(
    ITCH_DIR, "C", stock_locate=symbol_locate, max_messages=MAX_MESSAGES
)
replaces = load_itch_messages(ITCH_DIR, "U", stock_locate=symbol_locate, max_messages=MAX_MESSAGES)

# P 消息表示成交，并包含 `stock` 列。
trades = load_itch_messages(ITCH_DIR, "P", symbol=SYMBOL, max_messages=MAX_MESSAGES)

# %%
# =========================================================================
# 关键步骤：将 D/X/E 消息与 Add Order 预先 Join，取得价格和买卖方向。
# =========================================================================
# 正确重建 LOB 必须补全这些信息。D/X/E 消息只有 `order_reference_number`，需与
# Add Order 关联后才能取得订单价格和方向。

order_cols = ["order_reference_number", "buy_sell_indicator", "price", "shares"]
orders_lookup = add_orders.select(order_cols).rename({"shares": "original_shares"})

# =========================================================================
# 注意：不得根据订单查找结果筛除 D/X/E/C 消息。
# =========================================================================
# 订单不仅可由 A/F 创建，也可由 U（Replace）消息创建。例如以下消息链：
#   A → U → U → E → D
# 其中 E 与 D 引用的是 U 创建的订单，因此不会出现在 `orders_lookup` 中。重建时会从
# `submitted_orders` 查找订单信息。此处 Join 只用于兼容仍要求这些列的代码，不能
# 根据 Join 结果过滤消息。
#
# 早期预 Join 方案假设所有订单都始于 A/F；对于约 95% 的 Replace 链，这一假设不成立。

# %%
# Join D 消息，但不筛选；订单可能来自 U 链。
if len(deletes) > 0:
    deletes = deletes.join(
        orders_lookup,
        on="order_reference_number",
        how="left",
    )
    # 不筛选；重建时从订单池查找订单信息。

# Join X 消息，但不筛选。
if len(cancels) > 0:
    cancels = cancels.join(
        orders_lookup,
        on="order_reference_number",
        how="left",
    )
    # 不筛选。

# Join E 消息，但不筛选。
if len(executions) > 0:
    executions = executions.join(
        orders_lookup,
        on="order_reference_number",
        how="left",
    )
    # 不筛选。

# %%
# Join C 消息，但不筛选。
if executions_c is not None and len(executions_c) > 0:
    executions_c = executions_c.join(
        orders_lookup,
        on="order_reference_number",
        how="left",
    )
    # 不筛选。

# U（Replace）消息同样不能按 Join 结果筛选。Replace 链可以是 `A → U → U → U`，
# 即 U 创建的订单再次被替换。`original_order_reference_number` 可能指向前一条 U
# 创建的订单，而不是 A/F Add Order。重建时应从订单池查找原订单。
if replaces is not None and len(replaces) > 0:
    # 对始于 A/F 的订单，通过 Join 取得 `original_side`。
    replaces = replaces.join(
        orders_lookup.rename(
            {
                "order_reference_number": "original_order_reference_number",
                "price": "original_price",
                "buy_sell_indicator": "original_side",
                "original_shares": "replaced_shares",
            }
        ),
        on="original_order_reference_number",
        how="left",
    )
    # 不得按 `original_price.is_not_null()` 筛选。许多 U 消息引用的是其他 U 创建的
    # 订单，而不是 A/F；重建时从订单池取得方向。

# %%
print(f"\nSymbol: {SYMBOL}")
print(f"Trading Date: {TRADING_DATE}")
print("\nMessage counts:")
print(f"  Add orders (A+F): {len(add_orders):,}")
print(f"  Deletes (D): {len(deletes):,}")
print(f"  Cancels (X): {len(cancels):,}")
print(f"  Executions (E): {len(executions):,}")
print(f"  Replaces (U): {len(replaces) if replaces is not None else 0:,}")
print(f"  Trades (P): {len(trades):,}")

# %% [markdown]
# 检查 Add 消息结构。`order_reference_number` 是 Join key，后续 D/X/E 消息依靠
# 它定位所影响的价位和买卖方向。

# %%
add_orders.head(5)

# %%
print(f"Price range: ${add_orders['price'].min():.2f} - ${add_orders['price'].max():.2f}")

# %% [markdown]
# ## 3. 订单簿重建算法
#
# ### 为什么采用价位聚合
#
# 我们采用**价位聚合**，而不是逐笔订单追踪：
#
# ```
# book = {
#     "B": {price1: total_shares, price2: total_shares, ...},  # 买盘
#     "S": {price1: total_shares, price2: total_shares, ...},  # 卖盘
# }
# ```
#
# **各类消息的处理规则**：
# - **A/F（Add）**：在对应价位增加委托量；
# - **D（Delete）**：从对应价位扣除原订单剩余量；
# - **X（Cancel）**：从对应价位扣除撤销量；
# - **E（Execute）**：从对应价位扣除成交量；
# - **U（Replace）**：从原价位扣除原订单剩余量，并在新价位加入新订单量。
#
# 这种方法比逐笔订单追踪更稳健，因为不需要在每笔订单的整个生命周期内持续追踪
# 单独的订单 ID。
#
# **说明**：`reconstruct_lob_with_ofi` 从 `limit_orderbook` 导入，供本 Notebook 与
# `14_itch_bar_sampling` 的 Lee–Ready 成交方向分类共同使用。

# %% [markdown]
# ## 4. 执行重建

# %%
# 使用配置的时间窗口，默认覆盖完整常规交易时段（RTH）09:30–16:00。
# 必须加载从当日开始至 `end_time` 的全部消息，因为撤单和成交消息可能引用数小时前在
# 盘前提交的订单。
start_time = datetime.strptime(f"{TRADING_DATE} {START_TIME}", "%Y-%m-%d %H:%M:%S")
end_time = datetime.strptime(f"{TRADING_DATE} {END_TIME}", "%Y-%m-%d %H:%M:%S")

# 关键要求：纳入从当日开始到 `end_time` 的全部消息。09:31 的 Delete/Execute
# 消息可能引用 04:00 盘前提交的 Add Order；缺少完整历史就无法正确追踪剩余数量。
#
# 订单池按事件逐步更新：
# - 04:00：新增订单 12345，数量 500 股；
# - 05:00：成交 200 股，剩余 300 股；
# - 09:31：删除订单 12345，此时应移除 300 股，而不是原始的 500 股。
#
# 只在 `start_time` 之后生成快照。
add_all = add_orders.filter(pl.col("timestamp") <= end_time)
del_all = deletes.filter(pl.col("timestamp") <= end_time)
can_all = cancels.filter(pl.col("timestamp") <= end_time)
exec_all = executions.filter(pl.col("timestamp") <= end_time)
exec_c_all = (
    executions_c.filter(pl.col("timestamp") <= end_time) if executions_c is not None else None
)
rep_all = replaces.filter(pl.col("timestamp") <= end_time) if replaces is not None else None

print(f"Messages for LOB reconstruction (up to {end_time.time()}):")
print(f"  Add orders: {len(add_all):,}")
print(f"  Deletes: {len(del_all):,}")
print(f"  Cancels: {len(can_all):,}")
print(f"  Executions (E): {len(exec_all):,}")
print(f"  Executions (C): {len(exec_c_all) if exec_c_all is not None else 0:,}")
print(f"  Replaces: {len(rep_all) if rep_all is not None else 0:,}")

# %%
# 使用 Numba 加速函数重建 LOB，并在同一遍处理中计算订单流不平衡：
# OFI =（买盘新增量 − 买盘移除量）−（卖盘新增量 − 卖盘移除量）。
lob = reconstruct_lob_with_ofi(
    add_all,
    del_all,
    can_all,
    exec_all,
    executions_c=exec_c_all,
    replaces=rep_all,
    n_levels=5,
    snapshot_freq="1s",
)

# 重建使用当日全部历史，输出只保留 RTH 快照。
if len(lob) > 0:
    lob = lob.filter(pl.col("timestamp") >= start_time)

assert len(lob) > 0, (
    f"LOB reconstruction returned 0 snapshots for {SYMBOL} on {TRADING_DATE}. "
    "Check that the trading date has parsed ITCH messages on disk."
)

# %%
print(f"LOB snapshots: {len(lob):,}")

# %%
lob.head()

# %% [markdown]
# ### 价差有效性
#
# 正确重建的订单簿几乎始终应保持正价差。若出现买卖盘交叉（`bid > ask`），通常说明
# 消息缺失或订单池更新有误。

# %%
valid_count = (lob["spread"] > 0).sum()
crossed_count = (lob["spread"] < 0).sum()
print(f"Valid spreads (spread > 0): {valid_count:,} ({valid_count / len(lob) * 100:.1f}%)")
print(f"Crossed quotes (spread < 0): {crossed_count:,} ({crossed_count / len(lob) * 100:.1f}%)")

# %% [markdown]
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
# ## 5. 可视化订单簿动态
#
# 价差和不平衡指标的完整时序分析见 **`03_itch_lob_analysis`**。本节只观察市场深度，
# 用于检查重建后的订单簿结构。

# %%
# 创建标的输出目录。
symbol_dir = OUTPUT_DIR / SYMBOL
symbol_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### 5.1 市场深度

# %%
lob_pd = lob.to_pandas().set_index("timestamp")
ofi_1m = (
    lob_pd[["ofi", "bid_size_0", "ask_size_0"]]
    .resample("1min")
    .agg({"ofi": "sum", "bid_size_0": "mean", "ask_size_0": "mean"})
)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax1 = axes[0]
# 每分钟有符号 OFI：正值表示该分钟内净买入压力，负值表示净卖出压力。开盘集合竞价
# 会主导累计值的尺度，因此分钟值比累计曲线更便于观察日内变化。
ofi_series = ofi_1m["ofi"].fillna(0)
ofi_series.plot(ax=ax1, color="#1E3A5F", linewidth=1.0, label="1-min OFI")
ax1.axhline(0, color="gray", linestyle="--", linewidth=0.5)
# 纵轴采用第 1 与第 99 百分位区间，避免极端分钟压缩其余交易时段的波动。
_vals = ofi_series.to_numpy()
if len(_vals):
    _lo, _hi = np.nanpercentile(_vals, [1, 99])
    _pad = max(abs(_lo), abs(_hi)) * 0.15
    ax1.set_ylim(_lo - _pad, _hi + _pad)
ax1.set_title(f"{SYMBOL} per-minute order-flow imbalance (signed)")
ax1.set_ylabel("OFI (shares per minute)")
ax1.legend(loc="upper right")

ax2 = axes[1]
ofi_1m["bid_size_0"].plot(ax=ax2, label="Bid Depth (L0)", color="green", alpha=0.7)
ofi_1m["ask_size_0"].plot(ax=ax2, label="Ask Depth (L0)", color="red", alpha=0.7)
ax2.set_title(f"{SYMBOL} top-of-book depth — bid and ask sizes evolve through the session")
ax2.set_ylabel("Shares")
ax2.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# 深度不平衡及其收益预测能力见 **`03_itch_lob_analysis`** 第 7 节。

# %% [markdown]
# ## 6. 保存结果

# %%
output_file = symbol_dir / "lob_snapshots.parquet"
lob.write_parquet(output_file)
print(f"Saved LOB snapshots to: {output_file}")
print(f"Shape: {lob.shape}")

# %% [markdown]
# ## 要点
#
# ### 必须追踪订单池
#
# **关键结论**：正确重建订单簿必须追踪每笔订单的*剩余数量*，不能只保留原始订单数据。
#
# 核心难点是正确处理消息链：
#
# ```
# A（新增 500 股）→ E（成交 100 股）→ E（成交 200 股）→ D（删除剩余订单）
# ```
#
# 两次成交后还剩 200 股。Delete 消息必须移除这 200 股，而不是原始的 500 股。因此，
# 订单池需要在每次成交后更新剩余数量。
#
# ### Replace（U）消息链
#
# Replace 消息会创建新的订单引用号，例如 `A → U → U → U`。
#
# 订单被替换后，新的 `order_reference_number` 成为有效引用。后续 D/E/X 消息会引用
# U 创建的订单，而不只引用 A/F Add Order。若只追踪 A/F 订单，约 95% 的 Replace
# 链将无法正确处理。
#
# ### 技术总结
#
# 1. **订单池追踪**：按 `order_reference_number` 维护剩余数量。
# 2. **U 创建新订单**：Replace 消息生成新的订单引用号。
# 3. **C 消息使用原订单价格更新订单簿**：成交报告价格不一定等于订单簿价格。
# 4. **P 消息不改变展示订单簿**：它表示非展示或隐藏流动性的成交。
#
# ### 后续内容
#
# - **`03_itch_lob_analysis`**：价差动态、OFI 预测能力与流动性谱。
# - **第 8 章**：使用 LOB 指标开展特征工程。
# - **第 19 章**：使用市场深度和不平衡指标建立价格冲击模型。
#
# ---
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
