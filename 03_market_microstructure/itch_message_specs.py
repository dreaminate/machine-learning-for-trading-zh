"""NASDAQ TotalView-ITCH 5.0 消息规范。

本模块定义 ITCH 协议的二进制消息格式，供 Python 教学 parser 与 Rust parser 共用。

规范原文：https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf
"""

import struct
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import polars as pl

# ITCH 5.0 消息规范。每种消息由字段名与 struct 格式码定义固定二进制结构。
# 格式码：H=uint16，I=uint32，Q=uint64，s=char，Ns=N 个字符。
MESSAGE_SPECS = {
    "S": {  # 系统事件（System Event）。
        "name": "System Event",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("event_code", "s"),
        ],
    },
    "R": {  # 股票目录（Stock Directory）。
        "name": "Stock Directory",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("market_category", "s"),
            ("financial_status", "s"),
            ("round_lot_size", "I"),
            ("round_lots_only", "s"),
            ("issue_classification", "s"),
            ("issue_subtype", "2s"),
            ("authenticity", "s"),
            ("short_sale_threshold", "s"),
            ("ipo_flag", "s"),
            ("luld_reference_price_tier", "s"),
            ("etp_flag", "s"),
            ("etp_leverage_factor", "I"),
            ("inverse_indicator", "s"),
        ],
    },
    "A": {  # 新增订单，不含 MPID。
        "name": "Add Order",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
        ],
    },
    "F": {  # 新增订单，包含 MPID。
        "name": "Add Order MPID",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
            ("attribution", "4s"),
        ],
    },
    "E": {  # 订单成交。
        "name": "Order Executed",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("executed_shares", "I"),
            ("match_number", "Q"),
        ],
    },
    "C": {  # 带成交价的订单成交。
        "name": "Order Executed with Price",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("executed_shares", "I"),
            ("match_number", "Q"),
            ("printable", "s"),
            ("execution_price", "I"),
        ],
    },
    "X": {  # 部分撤单。
        "name": "Order Cancel",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("cancelled_shares", "I"),
        ],
    },
    "D": {  # 删除订单。
        "name": "Order Delete",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
        ],
    },
    "U": {  # 替换订单。
        "name": "Order Replace",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("original_order_reference_number", "Q"),
            ("new_order_reference_number", "Q"),
            ("shares", "I"),
            ("price", "I"),
        ],
    },
    "P": {  # 非交叉成交（Non-Cross Trade）。
        "name": "Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("order_reference_number", "Q"),
            ("buy_sell_indicator", "s"),
            ("shares", "I"),
            ("stock", "8s"),
            ("price", "I"),
            ("match_number", "Q"),
        ],
    },
    "Q": {  # 交叉成交（Cross Trade）。
        "name": "Cross Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("shares", "Q"),
            ("stock", "8s"),
            ("cross_price", "I"),
            ("match_number", "Q"),
            ("cross_type", "s"),
        ],
    },
    "H": {  # 股票交易状态。
        "name": "Trading Action",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("trading_state", "s"),
            ("reserved", "s"),
            ("reason", "4s"),
        ],
    },
    "Y": {  # Reg SHO 卖空价格测试限制标志。
        "name": "Reg SHO Restriction",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("reg_sho_action", "s"),
        ],
    },
    "L": {  # 市场参与者状态。
        "name": "Market Participant Position",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("mpid", "4s"),
            ("stock", "8s"),
            ("primary_market_maker", "s"),
            ("market_maker_mode", "s"),
            ("market_participant_state", "s"),
        ],
    },
    "V": {  # 市场宽度熔断阈值（MWCB Decline Level）。
        "name": "MWCB Decline Level",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("level_1", "Q"),
            ("level_2", "Q"),
            ("level_3", "Q"),
        ],
    },
    "W": {  # 市场宽度熔断状态。
        "name": "MWCB Status",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("breached_level", "s"),
        ],
    },
    "J": {  # LULD 拍卖价格区间。
        "name": "LULD Auction Collar",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("auction_collar_reference_price", "I"),
            ("upper_auction_collar_price", "I"),
            ("lower_auction_collar_price", "I"),
            ("auction_collar_extension", "I"),
        ],
    },
    "K": {  # IPO 报价期更新。
        "name": "IPO Quoting Period",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("stock", "8s"),
            ("ipo_quotation_release_time", "I"),
            ("ipo_quotation_release_qualifier", "s"),
            ("ipo_price", "I"),
        ],
    },
    "B": {  # 撤销成交（Broken Trade）。
        "name": "Broken Trade",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("match_number", "Q"),
        ],
    },
    "I": {  # 净订单不平衡指标（NOII）。
        "name": "NOII",
        "fields": [
            ("stock_locate", "H"),
            ("tracking_number", "H"),
            ("timestamp", "6s"),
            ("paired_shares", "Q"),
            ("imbalance_shares", "Q"),
            ("imbalance_direction", "s"),
            ("stock", "8s"),
            ("far_price", "I"),
            ("near_price", "I"),
            ("current_reference_price", "I"),
            ("cross_type", "s"),
            ("price_variation_indicator", "s"),
        ],
    },
}

# S 消息使用的系统事件代码。
EVENT_CODES = {
    "O": "Start of Messages",
    "S": "Start of System Hours",
    "Q": "Start of Market Hours",
    "M": "End of Market Hours",
    "E": "End of System Hours",
    "C": "End of Messages",
}

# struct 格式码到 Polars 类型的映射，用于写出 Parquet 前显式转换。
_STRUCT_TO_POLARS = {
    "H": pl.UInt16,  # 无符号 short，2 bytes。
    "I": pl.UInt32,  # 无符号 int，4 bytes。
    "Q": pl.UInt64,  # 无符号 long long，8 bytes。
}


def build_parsers(specs: dict | None = None) -> tuple[dict, dict]:
    """为每种消息构造 namedtuple 与 struct 格式字符串。

    Args:
        specs: 消息规范字典；默认使用 ``MESSAGE_SPECS``。

    Returns:
        ``(namedtuples_dict, format_strings_dict)``。
    """
    if specs is None:
        specs = MESSAGE_SPECS

    namedtuples = {}
    formats = {}

    for msg_type, spec in specs.items():
        fields = [f[0] for f in spec["fields"]]
        fmt_codes = [f[1] for f in spec["fields"]]

        namedtuples[msg_type] = namedtuple(msg_type, fields)
        formats[msg_type] = ">" + "".join(fmt_codes)  # 网络字节序，大端。

    return namedtuples, formats


def build_parquet_schemas(specs: dict | None = None) -> dict[str, dict[str, pl.DataType]]:
    """根据消息规范生成 Parquet schema。

    这里只列出需要显式转换的数值字段。字符串与 timestamp 在解析阶段单独处理。

    Args:
        specs: 消息规范字典；默认使用 ``MESSAGE_SPECS``。

    Returns:
        消息类型到 ``column -> dtype`` 映射的字典。
    """
    if specs is None:
        specs = MESSAGE_SPECS

    schemas = {}

    for msg_type, spec in specs.items():
        schema = {}
        for field_name, fmt_code in spec["fields"]:
            # 跳过单独处理的 timestamp 与字符串字段。
            if fmt_code == "6s" or fmt_code.endswith("s"):
                continue

            # 将 struct 格式码映射为 Polars 类型。
            if fmt_code in _STRUCT_TO_POLARS:
                schema[field_name] = _STRUCT_TO_POLARS[fmt_code]

        schemas[msg_type] = schema

    return schemas


# 预先构造常用 parser 与 schema。
NT_DICT, FMT_DICT = build_parsers()
PARQUET_SCHEMAS = build_parquet_schemas()


def parse_timestamp(ts_bytes: bytes) -> int:
    """把 6-byte ITCH timestamp 转为午夜起算的纳秒数。"""
    return int.from_bytes(ts_bytes, byteorder="big")


def parse_price4(price_int: int) -> float:
    """把隐含 4 位小数的 ITCH price4 整数转为 float。"""
    return price_int / 10000


def get_message_size(msg_type: str) -> int:
    """返回消息类型的 byte 长度，不含长度前缀。"""
    if msg_type not in FMT_DICT:
        raise ValueError(f"Unknown message type: {msg_type}")
    return struct.calcsize(FMT_DICT[msg_type])


def print_message_formats() -> None:
    """打印所有消息格式及 byte 长度。"""
    print("ITCH Message Formats:\n")
    for msg_type, spec in MESSAGE_SPECS.items():
        fmt = FMT_DICT[msg_type]
        size = struct.calcsize(fmt)
        print(f"  {msg_type} ({spec['name']:25}): {size:2} bytes - {fmt}")


def flush_to_parquet(
    buffers: dict[str, list[dict]],
    output_dir: Path,
    base_ts: datetime,
    file_counters: dict[str, int],
    schemas: dict[str, dict[str, pl.DataType]] | None = None,
) -> None:
    """把消息 buffer 写入文件名不重复的 Parquet 分片。

    Args:
        buffers: 消息类型到已解析记录列表的映射。
        output_dir: Parquet 输出目录，每种消息使用一个子目录。
        base_ts: 用于 datetime 转换的当日午夜基准时间。
        file_counters: 记录每种消息分片序号的可变字典。
        schemas: 可选 schema 覆盖；默认使用 ``PARQUET_SCHEMAS``。
    """

    if schemas is None:
        schemas = PARQUET_SCHEMAS

    for msg_type, records in buffers.items():
        if not records:
            continue
        df = pl.DataFrame(records)

        # 显式转换类型，使输出与 Rust parser 的 schema 一致。
        if msg_type in schemas:
            cast_exprs = [
                pl.col(col).cast(dtype)
                for col, dtype in schemas[msg_type].items()
                if col in df.columns
            ]
            if cast_exprs:
                df = df.with_columns(cast_exprs)

        # 把午夜起算纳秒数转换为 Polars 原生纳秒精度 datetime。
        if "timestamp" in df.columns:
            df = df.with_columns(
                (
                    pl.lit(base_ts).cast(pl.Datetime("ns"))
                    + pl.duration(nanoseconds=pl.col("timestamp"))
                ).alias("timestamp")
            )

        out_dir = output_dir / msg_type
        out_dir.mkdir(parents=True, exist_ok=True)

        # 每次 flush 使用独立文件名，避免覆盖既有分片。
        file_idx = file_counters[msg_type]
        df.write_parquet(out_dir / f"part-{file_idx:06d}.parquet")
        file_counters[msg_type] += 1

    buffers.clear()
