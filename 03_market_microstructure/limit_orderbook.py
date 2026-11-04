"""限价订单簿（LOB）辅助函数。

本模块提供从 ITCH 消息重建 LOB 的共享函数，由以下 Notebook 使用：
- ``03_market_microstructure/02_itch_lob_reconstruction.py``：LOB 快照；
- ``03_market_microstructure/14_itch_bar_sampling.py``：Lee–Ready 成交方向分类。

替换（Replace，U）消息会形成 A → U → U → U 的订单引用链。后续消息通过
``order_reference_number`` 指向此前由新增（Add，A/F）或替换（Replace，U）创建的订单，
因此重建时必须维护当前订单状态，不能只回查原始新增消息。

模块还提供带 OFI 计算的 Numba 加速版本，可用于生产环境。
"""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numba
import numpy as np
import polars as pl
from numba import float64, int64
from numba.typed import Dict as NumbaDict
from tqdm.auto import tqdm


def get_stock_locate_mapping(itch_dir: Path) -> dict[str, int]:
    """从 R（Stock Directory）消息加载 ``stock -> stock_locate`` 映射。

    R 消息给出股票代码与 ``stock_locate`` 数字标识的对应关系，其他 ITCH 消息通过该标识
    关联股票。

    参数
    ----------
    itch_dir : Path
        已解析 ITCH 消息子目录（A/、D/、R/ 等）的根目录。

    返回
    -------
    dict[str, int]
        股票代码到 ``stock_locate`` ID 的映射。
    """
    r_dir = itch_dir / "R"
    if not r_dir.exists():
        return {}
    df = pl.scan_parquet(r_dir).collect()
    return dict(zip(df["stock"].to_list(), df["stock_locate"].to_list(), strict=False))


def load_itch_messages(
    itch_dir: Path,
    msg_type: str,
    symbol: str = None,
    stock_locate: int = None,
    max_messages: int = None,
) -> pl.DataFrame | None:
    """从 Parquet 加载一种已解析的 ITCH 消息。

    参数
    ----------
    itch_dir : Path
        已解析 ITCH 消息子目录的根目录。
    msg_type : str
        ITCH 消息类型，例如 A、D、E、X、P 或 R。
    symbol : str, 可选
        对含 ``stock`` 字段的 A、F、P、R 消息按股票代码筛选。
    stock_locate : int, 可选
        对不含 ``stock`` 字段的 D、X、E、U 消息按 ``stock_locate`` 筛选。
    max_messages : int, 可选
        最多返回的消息数，在筛选后应用。

    返回
    -------
    pl.DataFrame 或 None
        包含所需列的 DataFrame，时间戳已校验为 Datetime 类型。消息目录不存在时返回空 DataFrame。

    说明
    -----
    各消息类型的字段不同：
    - A、F（Add）含 ``stock``；
    - D、X、E、U（修改订单）只有 ``stock_locate``；
    - P（Trade）含 ``stock``；
    - R（Stock Directory）定义 ``stock_locate -> stock`` 映射。
    """
    msg_dir = itch_dir / msg_type
    if not msg_dir.exists():
        return None

    # 使用惰性扫描，使筛选条件可以下推。
    lf = pl.scan_parquet(msg_dir)

    # 先读取字段模式，确认可用字段。
    schema = lf.collect_schema()

    # 若存在 stock 字段，则按股票代码筛选。
    if symbol and "stock" in schema:
        lf = lf.filter(pl.col("stock") == symbol)

    # 对缺少 stock 字段的消息按 stock_locate 筛选。
    if stock_locate is not None and "stock_locate" in schema:
        lf = lf.filter(pl.col("stock_locate") == stock_locate)

    # 行数上限在筛选之后应用。
    if max_messages is not None:
        lf = lf.head(max_messages)

    # 应用全部筛选后再 collect。
    df = lf.collect()

    # 将隐含 4 位小数的 price4 整数转换为价格。
    price_cols = ["price", "execution_price"]
    for col in price_cols:
        if col in df.columns:
            df = df.with_columns((pl.col(col) / 10000).alias(col))

    return df


def load_messages_for_symbol(
    itch_dir: Path,
    symbol: str,
    stock_locate: int = None,
    max_messages: int = None,
    start_time: datetime = None,
    end_time: datetime = None,
) -> dict[str, pl.DataFrame]:
    """加载单个股票的全部订单与成交消息。

    读取 A、F、D、X、E、C、U、P 消息，并按需应用时间筛选。

    参数
    ----------
    itch_dir : Path
        已解析 ITCH 消息子目录的根目录。
    symbol : str
        股票代码，例如 ``"AAPL"``。
    stock_locate : int, 可选
        ``stock_locate`` ID；为 ``None`` 时从 R 消息查询。
    max_messages : int, 可选
        每种消息的最大行数。
    start_time : datetime, 可选
        只保留不早于该时间的消息。
    end_time : datetime, 可选
        只保留不晚于该时间的消息。

    返回
    -------
    dict[str, pl.DataFrame]
        键为 A、F、D、X、E、C、U、P，值为筛选后的 DataFrame。
    """
    # 未传入 stock_locate 时，从 R 消息查询。
    if stock_locate is None:
        mapping = get_stock_locate_mapping(itch_dir)
        stock_locate = mapping.get(symbol)
        if stock_locate is None:
            raise ValueError(f"Symbol {symbol} not found in stock directory")

    messages = {}

    # 含 stock 字段的消息按股票代码筛选。
    for msg_type in ["A", "F", "P"]:
        df = load_itch_messages(itch_dir, msg_type, symbol=symbol, max_messages=max_messages)
        if df is not None and len(df) > 0:
            if start_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") >= start_time)
            if end_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") <= end_time)
            messages[msg_type] = df
        else:
            messages[msg_type] = pl.DataFrame()

    # 只含 stock_locate 的消息按数字 ID 筛选。
    for msg_type in ["D", "X", "E", "C", "U"]:
        df = load_itch_messages(
            itch_dir, msg_type, stock_locate=stock_locate, max_messages=max_messages
        )
        if df is not None and len(df) > 0:
            if start_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") >= start_time)
            if end_time and "timestamp" in df.columns:
                df = df.filter(pl.col("timestamp") <= end_time)
            messages[msg_type] = df
        else:
            messages[msg_type] = pl.DataFrame()

    return messages


def _get_snapshot(book: dict, n_levels: int, timestamp) -> dict | None:
    """从当前订单簿状态提取前 N 档。

    参数
    ----------
    book : dict
        键 B、S 分别表示买盘与卖盘，每侧保存 ``price -> size``。
    n_levels : int
        每侧提取的价格档数。
    timestamp : datetime
        当前快照的时间戳。

    返回
    -------
    dict 或 None
        含买卖价格和数量的快照；缺少任一侧时返回 ``None``。
    """
    snapshot = {"timestamp": timestamp}

    # 买盘按价格从高到低。
    bids = sorted(book["B"].items(), key=lambda x: -x[0])[:n_levels]
    for i, (price, size) in enumerate(bids):
        snapshot[f"bid_price_{i}"] = price
        snapshot[f"bid_size_{i}"] = size

    # 卖盘按价格从低到高。
    asks = sorted(book["S"].items(), key=lambda x: x[0])[:n_levels]
    for i, (price, size) in enumerate(asks):
        snapshot[f"ask_price_{i}"] = price
        snapshot[f"ask_size_{i}"] = size

    # 只有买盘和卖盘都存在时才返回完整快照。
    if bids and asks:
        snapshot["best_bid"] = bids[0][0]
        snapshot["best_ask"] = asks[0][0]
        snapshot["spread"] = asks[0][0] - bids[0][0]
        snapshot["mid_price"] = (asks[0][0] + bids[0][0]) / 2
        return snapshot
    return None


def reconstruct_lob(
    add_orders: pl.DataFrame,
    deletes: pl.DataFrame,
    cancels: pl.DataFrame,
    executions: pl.DataFrame,
    executions_c: pl.DataFrame | None = None,
    replaces: pl.DataFrame | None = None,
    n_levels: int = 10,
    snapshot_freq: str = "1s",
    snapshot_start: datetime | None = None,
    show_progress: bool = True,
) -> pl.DataFrame:
    """通过订单状态跟踪，从 ITCH 消息重建限价订单簿。

    本实现遵循参考 C++ 实现（martinobdl/ITCH）与 ML4T 第 2 版的模式，正确追踪每笔
    订单的剩余股数。

    关键认识：Delete（D）消息必须使用订单的**当前**剩余股数，而不是 Add 消息中的原始
    股数。订单在删除前可能已经部分成交或部分撤单。

    参数
    ----------
    add_orders : pl.DataFrame
        合并后的 A、F Add 消息。
    deletes : pl.DataFrame
        D 消息，删除整笔订单的剩余量。
    cancels : pl.DataFrame
        X 消息，包含 ``cancelled_shares`` 的部分撤单。
    executions : pl.DataFrame
        E 消息，包含 ``executed_shares`` 的订单成交。
    executions_c : pl.DataFrame, 可选
        C 消息，带成交价的订单成交。
    replaces : pl.DataFrame, 可选
        U 消息，订单替换。
    n_levels : int
        每侧输出的价格档数。
    snapshot_freq : str
        快照最小时间间隔，例如 ``"1s"``、``"100ms"``。
    snapshot_start : datetime, 可选
        只在该时间之后生成快照。
    show_progress : bool
        是否显示进度条。

    返回
    -------
    pl.DataFrame
        含 bid/ask 价格与数量的 LOB 快照时间序列。
    """
    # 订单状态：order_ref -> {side, price, shares（剩余量）}。
    submitted_orders: dict[int, dict] = {}

    # 按价格档聚合的订单簿。
    book = {"B": Counter(), "S": Counter()}

    # 合并全部会改变订单簿的消息。
    all_messages = []

    # 新增（Add，A/F）。
    for row in add_orders.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "A",
                "order_ref": row["order_reference_number"],
                "side": row["buy_sell_indicator"],
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 删除（Delete，D）。
    for row in deletes.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "D",
                "order_ref": row["order_reference_number"],
            }
        )

    # 撤单（Cancel，X）。
    for row in cancels.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "X",
                "order_ref": row["order_reference_number"],
                "shares": row["cancelled_shares"],
            }
        )

    # 成交执行（Execute，E）。
    for row in executions.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "E",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 带成交价的 Execute（C）。
    if executions_c is not None and len(executions_c) > 0:
        for row in executions_c.iter_rows(named=True):
            all_messages.append(
                {
                    "timestamp": row["timestamp"],
                    "tracking_number": row.get("tracking_number", 0),
                    "type": "C",
                    "order_ref": row["order_reference_number"],
                    "shares": row["executed_shares"],
                }
            )

    # 替换（Replace，U）。
    if replaces is not None and len(replaces) > 0:
        for row in replaces.iter_rows(named=True):
            all_messages.append(
                {
                    "timestamp": row["timestamp"],
                    "tracking_number": row.get("tracking_number", 0),
                    "type": "U",
                    "order_ref": row["new_order_reference_number"],
                    "old_order_ref": row["original_order_reference_number"],
                    "side": row.get("original_side"),
                    "price": row["price"],
                    "shares": row["shares"],
                }
            )

    # 以 timestamp、tracking_number 排序，尽量恢复交易所消息顺序。
    all_messages.sort(key=lambda x: (x["timestamp"], x["tracking_number"]))
    print(f"Total messages to process: {len(all_messages):,}")

    # 记录交叉订单簿状态出现的次数。
    crossed_count = 0

    # 按最小时间间隔生成事件驱动快照。
    snapshots = []
    last_snapshot_time = None
    freq_map = {
        "1s": timedelta(seconds=1),
        "100ms": timedelta(milliseconds=100),
        "500ms": timedelta(milliseconds=500),
        "5s": timedelta(seconds=5),
        "10s": timedelta(seconds=10),
        "1min": timedelta(minutes=1),
    }
    snapshot_delta = freq_map.get(snapshot_freq, timedelta(seconds=1))

    iterator = tqdm(all_messages, desc="Reconstructing LOB") if show_progress else all_messages

    for msg in iterator:
        ts = msg["timestamp"]
        msg_type = msg["type"]
        order_ref = msg.get("order_ref")

        if msg_type == "A":
            side = msg["side"]
            price = msg["price"]
            shares = msg["shares"]
            submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
            book[side][price] += shares

        elif msg_type == "D":
            order = submitted_orders.pop(order_ref, None)
            if order:
                side = order["side"]
                price = order["price"]
                remaining = order["shares"]
                book[side][price] -= remaining
                if book[side][price] <= 0:
                    del book[side][price]

        elif msg_type == "X" or msg_type in ("E", "C"):
            shares = msg["shares"]
            order = submitted_orders.get(order_ref)
            if order:
                order["shares"] -= shares
                book[order["side"]][order["price"]] -= shares
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]
                if order["shares"] <= 0:
                    submitted_orders.pop(order_ref, None)

        elif msg_type == "U":
            old_ref = msg.get("old_order_ref")
            old_order = submitted_orders.pop(old_ref, None)
            if old_order:
                book[old_order["side"]][old_order["price"]] -= old_order["shares"]
                if book[old_order["side"]][old_order["price"]] <= 0:
                    del book[old_order["side"]][old_order["price"]]

            side = msg.get("side") or (old_order["side"] if old_order else None)
            if side:
                price = msg["price"]
                shares = msg["shares"]
                submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
                book[side][price] += shares

                # 检查买价是否高于卖价。
        if book["B"] and book["S"]:
            best_bid = max(book["B"].keys())
            best_ask = min(book["S"].keys())
            if best_bid > best_ask:
                crossed_count += 1

                # 处理到首条满足时间间隔的消息时记录快照。
        should_snapshot = snapshot_start is None or ts >= snapshot_start
        if should_snapshot and (
            last_snapshot_time is None or (ts - last_snapshot_time) >= snapshot_delta
        ):
            snapshot = _get_snapshot(book, n_levels, ts)
            if snapshot:
                snapshots.append(snapshot)
            last_snapshot_time = ts

    print(f"Generated {len(snapshots):,} snapshots")
    if crossed_count > 0:
        print(f"WARNING: {crossed_count:,} crossed book states detected")

    if snapshots:
        return pl.DataFrame(snapshots)
    return pl.DataFrame()


# =============================================================================
# Numba 加速的 LOB 重建与 OFI
# =============================================================================

# Numba 内核使用的消息类型编码。
MSG_ADD = 0
MSG_DELETE = 1
MSG_CANCEL = 2
MSG_EXECUTE = 3
MSG_REPLACE = 4

# 买卖方向编码。
SIDE_BID = 0
SIDE_ASK = 1


@numba.jit(nopython=True)
def _numba_reconstruct_lob(
    timestamps: np.ndarray,
    tracking_numbers: np.ndarray,
    msg_types: np.ndarray,
    order_refs: np.ndarray,
    old_order_refs: np.ndarray,
    sides: np.ndarray,
    prices: np.ndarray,
    shares: np.ndarray,
    snapshot_interval_ns: int,
) -> tuple:
    """LOB 重建与 OFI 计算的 Numba 核心。

    返回一组数组，由调用方组装为 DataFrame。
    """
    n_messages = len(timestamps)

    # 订单状态：order_ref -> (side, price_int, shares)。价格乘以 10000 后作为整数键。
    order_sides = NumbaDict.empty(key_type=int64, value_type=int64)
    order_prices = NumbaDict.empty(key_type=int64, value_type=int64)
    order_shares = NumbaDict.empty(key_type=int64, value_type=int64)

    # 订单簿状态：买盘和卖盘分别保存 price_int -> total_shares。
    bid_book = NumbaDict.empty(key_type=int64, value_type=int64)
    ask_book = NumbaDict.empty(key_type=int64, value_type=int64)

    # 预分配快照数组。数组容量同时受两个上限约束，取其中较紧的上限。
    # 只有时钟相对上一个快照推进了完整间隔时才记录，因此每个间隔最多记录一个，且每条消息最多记录一个。
    # Numba 的 nopython 模式不检查边界，所以若只按消息数量分配缓冲区，缩短时间间隔后就会发生越界写入。
    if n_messages == 0:
        span_ns = int64(0)
    else:
        span_ns = timestamps[n_messages - 1] - timestamps[0]
    by_interval = span_ns // snapshot_interval_ns + 2
    max_snapshots = by_interval if by_interval < n_messages + 1 else n_messages + 1
    snap_timestamps = np.zeros(max_snapshots, dtype=np.int64)
    snap_best_bid = np.zeros(max_snapshots, dtype=np.float64)
    snap_best_ask = np.zeros(max_snapshots, dtype=np.float64)
    snap_mid_price = np.zeros(max_snapshots, dtype=np.float64)
    snap_spread = np.zeros(max_snapshots, dtype=np.float64)
    snap_bid_size_0 = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_size_0 = np.zeros(max_snapshots, dtype=np.int64)

    # 每个快照时间间隔的 OFI 累计量及其组成项。
    snap_ofi = np.zeros(max_snapshots, dtype=np.float64)
    snap_bid_add = np.zeros(max_snapshots, dtype=np.int64)
    snap_bid_remove = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_add = np.zeros(max_snapshots, dtype=np.int64)
    snap_ask_remove = np.zeros(max_snapshots, dtype=np.int64)

    # 当前时间间隔的累积量。
    curr_bid_add = int64(0)
    curr_bid_remove = int64(0)
    curr_ask_add = int64(0)
    curr_ask_remove = int64(0)

    # 快照数量与交叉订单簿状态计数。
    n_snapshots = 0
    last_snapshot_ts = int64(-1)
    crossed_count = 0

    for i in range(n_messages):
        ts = timestamps[i]
        msg_type = msg_types[i]
        order_ref = order_refs[i]
        price = prices[i]
        share_count = shares[i]
        side = sides[i]

        price_int = int64(price * 10000 + 0.5)  # 四舍五入，避免使用浮点数作为键。

        if msg_type == MSG_ADD:
            # 新增订单。
            order_sides[order_ref] = side
            order_prices[order_ref] = price_int
            order_shares[order_ref] = share_count

            if side == SIDE_BID:
                if price_int in bid_book:
                    bid_book[price_int] += share_count
                else:
                    bid_book[price_int] = share_count
                curr_bid_add += share_count
            else:
                if price_int in ask_book:
                    ask_book[price_int] += share_count
                else:
                    ask_book[price_int] = share_count
                curr_ask_add += share_count

        elif msg_type == MSG_DELETE:
            # 整笔删除，移除当前剩余量。
            if order_ref in order_sides:
                o_side = order_sides[order_ref]
                o_price = order_prices[order_ref]
                o_shares = order_shares[order_ref]

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= o_shares
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += o_shares
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= o_shares
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += o_shares

                del order_sides[order_ref]
                del order_prices[order_ref]
                del order_shares[order_ref]

        elif msg_type in (MSG_CANCEL, MSG_EXECUTE):
            # 部分撤单或成交。
            if order_ref in order_sides:
                o_side = order_sides[order_ref]
                o_price = order_prices[order_ref]

                order_shares[order_ref] -= share_count

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= share_count
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += share_count
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= share_count
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += share_count

                if order_shares[order_ref] <= 0:
                    del order_sides[order_ref]
                    del order_prices[order_ref]
                    del order_shares[order_ref]

        elif msg_type == MSG_REPLACE:
            # Replace：移除旧订单，再加入新订单。
            old_ref = old_order_refs[i]
            if old_ref in order_sides:
                o_side = order_sides[old_ref]
                o_price = order_prices[old_ref]
                o_shares = order_shares[old_ref]

                if o_side == SIDE_BID:
                    if o_price in bid_book:
                        bid_book[o_price] -= o_shares
                        if bid_book[o_price] <= 0:
                            del bid_book[o_price]
                    curr_bid_remove += o_shares
                else:
                    if o_price in ask_book:
                        ask_book[o_price] -= o_shares
                        if ask_book[o_price] <= 0:
                            del ask_book[o_price]
                    curr_ask_remove += o_shares

                # 新订单继承旧订单方向。
                order_sides[order_ref] = o_side
                order_prices[order_ref] = price_int
                order_shares[order_ref] = share_count

                if o_side == SIDE_BID:
                    if price_int in bid_book:
                        bid_book[price_int] += share_count
                    else:
                        bid_book[price_int] = share_count
                    curr_bid_add += share_count
                else:
                    if price_int in ask_book:
                        ask_book[price_int] += share_count
                    else:
                        ask_book[price_int] = share_count
                    curr_ask_add += share_count

                del order_sides[old_ref]
                del order_prices[old_ref]
                del order_shares[old_ref]

        # 检查订单簿是否交叉。
        if len(bid_book) > 0 and len(ask_book) > 0:
            best_bid_int = int64(0)
            for p in bid_book:
                if p > best_bid_int:
                    best_bid_int = p
            best_ask_int = int64(9999999999)
            for p in ask_book:
                if p < best_ask_int:
                    best_ask_int = p
            if best_bid_int > best_ask_int:
                crossed_count += 1

        # 处理到首条满足时间间隔的消息时记录快照。
        if last_snapshot_ts < 0 or (ts - last_snapshot_ts) >= snapshot_interval_ns:
            if len(bid_book) > 0 and len(ask_book) > 0:
                # 查找最佳买价与最佳卖价。
                best_bid_int = int64(0)
                best_bid_size = int64(0)
                for p in bid_book:
                    if p > best_bid_int:
                        best_bid_int = p
                        best_bid_size = bid_book[p]

                best_ask_int = int64(9999999999)
                best_ask_size = int64(0)
                for p in ask_book:
                    if p < best_ask_int:
                        best_ask_int = p
                        best_ask_size = ask_book[p]

                # 将 price4 整数还原为 float 价格。
                best_bid = best_bid_int / 10000.0
                best_ask = best_ask_int / 10000.0

                # 计算当前时间间隔的 OFI。
                ofi = float64(curr_bid_add - curr_bid_remove) - float64(
                    curr_ask_add - curr_ask_remove
                )

                # 记录快照。上方的容量上限足以容纳结果；保留此检查，是为了让今后对触发条件的修改只会截断结果，
                # 而不会破坏堆内存。
                if n_snapshots >= max_snapshots:
                    break
                snap_timestamps[n_snapshots] = ts
                snap_best_bid[n_snapshots] = best_bid
                snap_best_ask[n_snapshots] = best_ask
                snap_mid_price[n_snapshots] = (best_bid + best_ask) / 2.0
                snap_spread[n_snapshots] = best_ask - best_bid
                snap_bid_size_0[n_snapshots] = best_bid_size
                snap_ask_size_0[n_snapshots] = best_ask_size
                snap_ofi[n_snapshots] = ofi
                snap_bid_add[n_snapshots] = curr_bid_add
                snap_bid_remove[n_snapshots] = curr_bid_remove
                snap_ask_add[n_snapshots] = curr_ask_add
                snap_ask_remove[n_snapshots] = curr_ask_remove

                n_snapshots += 1
                last_snapshot_ts = ts

                # 为下一个时间间隔清空累积量。
                curr_bid_add = int64(0)
                curr_bid_remove = int64(0)
                curr_ask_add = int64(0)
                curr_ask_remove = int64(0)

    return (
        snap_timestamps[:n_snapshots],
        snap_best_bid[:n_snapshots],
        snap_best_ask[:n_snapshots],
        snap_mid_price[:n_snapshots],
        snap_spread[:n_snapshots],
        snap_bid_size_0[:n_snapshots],
        snap_ask_size_0[:n_snapshots],
        snap_ofi[:n_snapshots],
        snap_bid_add[:n_snapshots],
        snap_bid_remove[:n_snapshots],
        snap_ask_add[:n_snapshots],
        snap_ask_remove[:n_snapshots],
        crossed_count,
    )


def reconstruct_lob_with_ofi(
    add_orders: pl.DataFrame,
    deletes: pl.DataFrame,
    cancels: pl.DataFrame,
    executions: pl.DataFrame,
    executions_c: pl.DataFrame | None = None,
    replaces: pl.DataFrame | None = None,
    snapshot_freq: str = "1s",
    show_progress: bool = True,
) -> pl.DataFrame:
    """
    在编译循环中重建 LOB 并计算 OFI。

    输出最优价位档快照：最佳买价、最佳卖价及各自挂单股数。内部订单簿保留所有价格档，输出中只记录最优价位档。
    重建过程中同时计算订单流不平衡（OFI）。

    OFI = (Bid Adds - Bid Removes) - (Ask Adds - Ask Removes)

    该指标反映净订单流压力：正 OFI 表示买入压力，即新增买盘或移除卖盘更多；负 OFI
    表示卖出压力。

    参数
    ----------
    add_orders : pl.DataFrame
        合并后的 A、F Add 消息。
    deletes : pl.DataFrame
        D 消息，删除整笔订单的剩余量。
    cancels : pl.DataFrame
        X 消息，部分撤单。
    executions : pl.DataFrame
        E 消息，订单成交。
    executions_c : pl.DataFrame, 可选
        C 消息，带成交价的订单成交。
    replaces : pl.DataFrame, 可选
        U 消息（订单替换）。
    snapshot_freq : str
        快照最小时间间隔，例如 ``"1s"``、``"100ms"``、``"1min"``。
    show_progress : bool
        是否显示进度；进度仅涉及预处理，Numba 本身速度很快。

    返回
    -------
    pl.DataFrame
        LOB 快照时间序列，主要字段为：
        - ``timestamp``：快照时间；
        - ``best_bid``、``best_ask``、``mid_price``、``spread``：报价；
        - ``bid_size_0``、``ask_size_0``：最优价位档深度；
        - ``ofi``：当前时间间隔的订单流不平衡；
        - ``bid_add``、``bid_remove``、``ask_add``、``ask_remove``：OFI 组成项。
    """
    # 将快照频率转换为纳秒。
    freq_ns_map = {
        "100ms": 100_000_000,
        "500ms": 500_000_000,
        "1s": 1_000_000_000,
        "5s": 5_000_000_000,
        "10s": 10_000_000_000,
        "1min": 60_000_000_000,
    }
    if snapshot_freq not in freq_ns_map:
        raise ValueError(
            f"snapshot_freq={snapshot_freq!r} is not one of {sorted(freq_ns_map)}. "
            "Silently falling back to one second would mislabel every axis that "
            "interpolates the value."
        )
    snapshot_interval_ns = freq_ns_map[snapshot_freq]

    # 构造传入 Numba 内核的消息数组。
    if show_progress:
        print("Preparing messages for Numba kernel...")

    # 统计消息总量，用于预分配。
    n_add = len(add_orders)
    n_del = len(deletes) if deletes is not None else 0
    n_cancel = len(cancels) if cancels is not None else 0
    n_exec = len(executions) if executions is not None else 0
    n_exec_c = len(executions_c) if executions_c is not None and len(executions_c) > 0 else 0
    n_replace = len(replaces) if replaces is not None and len(replaces) > 0 else 0
    n_total = n_add + n_del + n_cancel + n_exec + n_exec_c + n_replace

    # 预分配统一消息数组。
    timestamps = np.zeros(n_total, dtype=np.int64)
    tracking_numbers = np.zeros(n_total, dtype=np.int64)
    msg_types = np.zeros(n_total, dtype=np.int64)
    order_refs = np.zeros(n_total, dtype=np.int64)
    old_order_refs = np.zeros(n_total, dtype=np.int64)
    sides = np.zeros(n_total, dtype=np.int64)
    prices = np.zeros(n_total, dtype=np.float64)
    shares_arr = np.zeros(n_total, dtype=np.int64)

    idx = 0

    # 新增（Add，A/F）。
    if n_add > 0:
        ts_col = add_orders["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_add] = ts_col
        tracking_numbers[idx : idx + n_add] = (
            add_orders["tracking_number"].to_numpy()
            if "tracking_number" in add_orders.columns
            else np.zeros(n_add, dtype=np.int64)
        )
        msg_types[idx : idx + n_add] = MSG_ADD
        order_refs[idx : idx + n_add] = add_orders["order_reference_number"].to_numpy()
        # 将方向编码为 B->0、S->1。
        side_strs = add_orders["buy_sell_indicator"].to_list()
        sides[idx : idx + n_add] = np.array([SIDE_BID if s == "B" else SIDE_ASK for s in side_strs])
        prices[idx : idx + n_add] = add_orders["price"].to_numpy()
        shares_arr[idx : idx + n_add] = add_orders["shares"].to_numpy()
        idx += n_add

    # 删除（Delete，D）。
    if n_del > 0:
        ts_col = deletes["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_del] = ts_col
        tracking_numbers[idx : idx + n_del] = (
            deletes["tracking_number"].to_numpy()
            if "tracking_number" in deletes.columns
            else np.zeros(n_del, dtype=np.int64)
        )
        msg_types[idx : idx + n_del] = MSG_DELETE
        order_refs[idx : idx + n_del] = deletes["order_reference_number"].to_numpy()
        idx += n_del

    # 撤单（Cancel，X）。
    if n_cancel > 0:
        ts_col = cancels["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_cancel] = ts_col
        tracking_numbers[idx : idx + n_cancel] = (
            cancels["tracking_number"].to_numpy()
            if "tracking_number" in cancels.columns
            else np.zeros(n_cancel, dtype=np.int64)
        )
        msg_types[idx : idx + n_cancel] = MSG_CANCEL
        order_refs[idx : idx + n_cancel] = cancels["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_cancel] = cancels["cancelled_shares"].to_numpy()
        idx += n_cancel

    # 成交执行（Execute，E）。
    if n_exec > 0:
        ts_col = executions["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_exec] = ts_col
        tracking_numbers[idx : idx + n_exec] = (
            executions["tracking_number"].to_numpy()
            if "tracking_number" in executions.columns
            else np.zeros(n_exec, dtype=np.int64)
        )
        msg_types[idx : idx + n_exec] = MSG_EXECUTE
        order_refs[idx : idx + n_exec] = executions["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_exec] = executions["executed_shares"].to_numpy()
        idx += n_exec

    # 带成交价的 Execute（C）。
    if n_exec_c > 0:
        ts_col = executions_c["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_exec_c] = ts_col
        tracking_numbers[idx : idx + n_exec_c] = (
            executions_c["tracking_number"].to_numpy()
            if "tracking_number" in executions_c.columns
            else np.zeros(n_exec_c, dtype=np.int64)
        )
        msg_types[idx : idx + n_exec_c] = MSG_EXECUTE
        order_refs[idx : idx + n_exec_c] = executions_c["order_reference_number"].to_numpy()
        shares_arr[idx : idx + n_exec_c] = executions_c["executed_shares"].to_numpy()
        idx += n_exec_c

    # 替换（Replace，U）。
    if n_replace > 0:
        ts_col = replaces["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        timestamps[idx : idx + n_replace] = ts_col
        tracking_numbers[idx : idx + n_replace] = (
            replaces["tracking_number"].to_numpy()
            if "tracking_number" in replaces.columns
            else np.zeros(n_replace, dtype=np.int64)
        )
        msg_types[idx : idx + n_replace] = MSG_REPLACE
        order_refs[idx : idx + n_replace] = replaces["new_order_reference_number"].to_numpy()
        old_order_refs[idx : idx + n_replace] = replaces[
            "original_order_reference_number"
        ].to_numpy()
        prices[idx : idx + n_replace] = replaces["price"].to_numpy()
        shares_arr[idx : idx + n_replace] = replaces["shares"].to_numpy()
        idx += n_replace

    # 以 timestamp、tracking_number 排序。
    sort_idx = np.lexsort((tracking_numbers, timestamps))
    timestamps = timestamps[sort_idx]
    tracking_numbers = tracking_numbers[sort_idx]
    msg_types = msg_types[sort_idx]
    order_refs = order_refs[sort_idx]
    old_order_refs = old_order_refs[sort_idx]
    sides = sides[sort_idx]
    prices = prices[sort_idx]
    shares_arr = shares_arr[sort_idx]

    if show_progress:
        print(f"Processing {n_total:,} messages with Numba...")

    # 执行 Numba 内核。
    result = _numba_reconstruct_lob(
        timestamps,
        tracking_numbers,
        msg_types,
        order_refs,
        old_order_refs,
        sides,
        prices,
        shares_arr,
        snapshot_interval_ns,
    )

    (
        snap_ts,
        snap_best_bid,
        snap_best_ask,
        snap_mid,
        snap_spread,
        snap_bid_size,
        snap_ask_size,
        snap_ofi,
        snap_bid_add,
        snap_bid_remove,
        snap_ask_add,
        snap_ask_remove,
        crossed_count,
    ) = result

    if show_progress:
        print(f"Generated {len(snap_ts):,} snapshots")
        if crossed_count > 0:
            print(f"WARNING: {crossed_count:,} crossed book states detected")

    if len(snap_ts) == 0:
        return pl.DataFrame()

    # 把纳秒整数还原为 datetime。
    timestamps_dt = snap_ts.astype("datetime64[ns]")

    # 组装输出 DataFrame。
    df = pl.DataFrame(
        {
            "timestamp": timestamps_dt,
            "best_bid": snap_best_bid,
            "best_ask": snap_best_ask,
            "mid_price": snap_mid,
            "spread": snap_spread,
            "bid_size_0": snap_bid_size,
            "ask_size_0": snap_ask_size,
            "ofi": snap_ofi,
            "bid_add": snap_bid_add,
            "bid_remove": snap_bid_remove,
            "ask_add": snap_ask_add,
            "ask_remove": snap_ask_remove,
        }
    )

    return df


def classify_trades_lee_ready(
    itch_dir: Path,
    symbol: str,
    start_time: datetime = None,
    end_time: datetime = None,
    show_progress: bool = True,
) -> pl.DataFrame:
    """使用 Lee-Ready 算法和正确的 LOB 重建，对成交方向进行分类。

    Lee–Ready（1991）通过比较成交价与报价中点对成交分类：
    1. 报价检验（Quote Test）：成交价高于中间价记为买方主动，低于中间价记为卖方主动；
    2. Tick 检验（后备方法）：价格上涨记为买方主动，价格下跌记为卖方主动。

    本函数在处理成交的同时维护 LOB 状态，使用与 ``reconstruct_lob()`` 相同的正确重建
    逻辑。

    参数
    ----------
    itch_dir : Path
        已解析 ITCH 消息子目录的根目录。
    symbol : str
        股票代码，例如 ``"AAPL"``。
    start_time : datetime, 可选
        只加载不早于该时间的消息。
    end_time : datetime, 可选
        不处理晚于该时间的消息。
    show_progress : bool
        是否显示进度条。

    返回
    -------
    pl.DataFrame
        字段为 timestamp、price、shares、side 的成交；side=1 表示买方主动，-1 表示
        卖方主动，0 表示成交价位于中间价或无法分类。
    """
    # 加载该股票在指定时间窗口内的全部消息。
    messages = load_messages_for_symbol(
        itch_dir, symbol, start_time=start_time, end_time=end_time
    )

    # 合并 A、F Add；F 的 attribution 字段不参与订单簿状态。
    add_a = messages.get("A", pl.DataFrame())
    add_f = messages.get("F", pl.DataFrame())
    if len(add_f) > 0 and "attribution" in add_f.columns:
        add_f = add_f.drop("attribution")
    if len(add_a) > 0 and len(add_f) > 0:
        add_orders = pl.concat([add_a, add_f])
    elif len(add_a) > 0:
        add_orders = add_a
    elif len(add_f) > 0:
        add_orders = add_f
    else:
        print("No add orders found")
        return pl.DataFrame()

    trades = messages.get("P", pl.DataFrame())
    if len(trades) == 0:
        print("No trades found")
        return pl.DataFrame()

    # 构造 LOB 更新与 P 成交的统一消息流。
    all_messages = []

    # 新增订单（Add）。
    for row in add_orders.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "A",
                "order_ref": row["order_reference_number"],
                "side": row["buy_sell_indicator"],
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 删除订单（Delete）。
    for row in messages.get("D", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "D",
                "order_ref": row["order_reference_number"],
            }
        )

    # 撤单（Cancel）。
    for row in messages.get("X", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "X",
                "order_ref": row["order_reference_number"],
                "shares": row["cancelled_shares"],
            }
        )

    # 成交执行（Execute）。
    for row in messages.get("E", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "E",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 带成交价的 Execute。
    for row in messages.get("C", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "C",
                "order_ref": row["order_reference_number"],
                "shares": row["executed_shares"],
            }
        )

    # 替换订单（Replace）。
    for row in messages.get("U", pl.DataFrame()).iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "U",
                "order_ref": row["new_order_reference_number"],
                "old_order_ref": row["original_order_reference_number"],
                "side": row.get("original_side"),
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # P（Non-Cross Trade）消息。
    for row in trades.iter_rows(named=True):
        all_messages.append(
            {
                "timestamp": row["timestamp"],
                "tracking_number": row.get("tracking_number", 0),
                "type": "P",
                "price": row["price"],
                "shares": row["shares"],
            }
        )

    # 以 timestamp、tracking_number 排序，尽量恢复交易所消息顺序。
    all_messages.sort(key=lambda x: (x["timestamp"], x["tracking_number"]))
    print(f"Processing {len(all_messages):,} messages for Lee-Ready classification...")

    # 顺序更新订单簿并分类成交。
    submitted_orders: dict[int, dict] = {}
    book = {"B": Counter(), "S": Counter()}
    classified_trades = []
    last_price = None
    last_tick_dir = 0

    iterator = tqdm(all_messages, desc="Lee-Ready") if show_progress else all_messages

    for msg in iterator:
        msg_type = msg["type"]

        if msg_type == "A":
            order_ref = msg["order_ref"]
            side = msg["side"]
            price = msg["price"]
            shares = msg["shares"]
            submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
            book[side][price] += shares

        elif msg_type == "D":
            order_ref = msg["order_ref"]
            order = submitted_orders.pop(order_ref, None)
            if order:
                book[order["side"]][order["price"]] -= order["shares"]
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]

        elif msg_type == "X" or msg_type in ("E", "C"):
            order_ref = msg["order_ref"]
            shares = msg["shares"]
            order = submitted_orders.get(order_ref)
            if order:
                order["shares"] -= shares
                book[order["side"]][order["price"]] -= shares
                if book[order["side"]][order["price"]] <= 0:
                    del book[order["side"]][order["price"]]
                if order["shares"] <= 0:
                    submitted_orders.pop(order_ref, None)

        elif msg_type == "U":
            old_ref = msg.get("old_order_ref")
            order_ref = msg["order_ref"]
            old_order = submitted_orders.pop(old_ref, None)
            if old_order:
                book[old_order["side"]][old_order["price"]] -= old_order["shares"]
                if book[old_order["side"]][old_order["price"]] <= 0:
                    del book[old_order["side"]][old_order["price"]]

            side = msg.get("side") or (old_order["side"] if old_order else None)
            if side:
                price = msg["price"]
                shares = msg["shares"]
                submitted_orders[order_ref] = {"side": side, "price": price, "shares": shares}
                book[side][price] += shares

        elif msg_type == "P":
            # 使用 Lee–Ready 规则分类成交方向。
            trade_price = msg["price"]
            trade_shares = msg["shares"]
            trade_ts = msg["timestamp"]

            # 取得当前报价中点。
            if book["B"] and book["S"]:
                best_bid = max(book["B"].keys())
                best_ask = min(book["S"].keys())
                midpoint = (best_bid + best_ask) / 2

                # 报价检验（Quote Test）。
                if trade_price > midpoint:
                    side = 1  # 买方主动。
                elif trade_price < midpoint:
                    side = -1  # 卖方主动。
                else:
                    # 成交价位于报价中点时，使用 tick test。
                    if last_price is not None:
                        if trade_price > last_price:
                            last_tick_dir = 1
                        elif trade_price < last_price:
                            last_tick_dir = -1
                    side = last_tick_dir
            else:
                # 订单簿不可用时只做 tick test。
                if last_price is not None:
                    if trade_price > last_price:
                        side = 1
                    elif trade_price < last_price:
                        side = -1
                    else:
                        side = last_tick_dir
                else:
                    side = 0

            classified_trades.append(
                {
                    "timestamp": trade_ts,
                    "price": trade_price,
                    "shares": trade_shares,
                    "side": side,
                }
            )
            last_price = trade_price

    print(f"Classified {len(classified_trades):,} trades")

    if classified_trades:
        result = pl.DataFrame(classified_trades)
        # 输出分类覆盖情况。
        buy_count = (result["side"] == 1).sum()
        sell_count = (result["side"] == -1).sum()
        unknown_count = (result["side"] == 0).sum()
        print(f"  Buys: {buy_count:,} ({100 * buy_count / len(result):.1f}%)")
        print(f"  Sells: {sell_count:,} ({100 * sell_count / len(result):.1f}%)")
        if unknown_count > 0:
            print(f"  Unknown: {unknown_count:,} ({100 * unknown_count / len(result):.1f}%)")
        return result

    return pl.DataFrame()
