"""为第 3 章市场微观结构 notebook 生成最小合成测试数据。

数据规模适合测试，并符合第 3 章及相关 notebook 所需的 schema；相关范围还包括
第 2 章单份期货合约和第 4 章预测市场。

输出写入 ~/ml4t/test-data/data/，CI 将该目录设为 ML4T_DATA_PATH。

用法：
    uv run python tests/generate_test_microstructure.py
"""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl

# 输出根目录
TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data" / "data"

# 固定 seed，确保结果可复现
RNG = np.random.default_rng(42)


# ═════════════════════════════════════════════════════════════════════════════
# 1. ITCH 解析后消息，供 NB 02-10 使用
# ═════════════════════════════════════════════════════════════════════════════
# 写入 load_nasdaq_itch() 解析的 ITCH 消息目录：
#   目标目录：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
# Notebook 02-10 通过 utils.limit_orderbook.load_itch_messages(itch_dir, msg_type, symbol) 读取


def _ns_timestamp(hour: int, minute: int, second: int = 0, micro: int = 0) -> datetime:
    """在 ITCH 交易日 2020-01-30 上生成纳秒精度 datetime。"""
    return datetime(2020, 1, 30, hour, minute, second, micro)


def generate_itch_messages() -> None:
    """生成全部 ITCH 消息类型的 parquet 文件。"""
    itch_dir = (
        TEST_DATA_ROOT / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
    )

    # R：证券目录消息
    r_dir = itch_dir / "R"
    r_dir.mkdir(parents=True, exist_ok=True)
    r_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 2, 3], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(4, 0, 0),
            ],
            "stock": ["AAPL", "MSFT", "NVDA"],
            "market_category": ["Q", "Q", "Q"],
            "financial_status": ["N", "N", "N"],
            "round_lot_size": pl.Series([100, 100, 100], dtype=pl.UInt32),
            "round_lots_only": ["N", "N", "N"],
            "issue_classification": ["C", "C", "C"],
            "issue_subtype": ["Z", "Z", "Z"],
            "authenticity": ["P", "P", "P"],
            "short_sale_threshold": ["N", "N", "N"],
            "ipo_flag": ["N", "N", "N"],
            "luld_reference_price_tier": ["1", "1", "1"],
            "etp_flag": ["N", "N", "N"],
            "etp_leverage_factor": pl.Series([0, 0, 0], dtype=pl.UInt32),
            "inverse_indicator": ["N", "N", "N"],
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    r_df.write_parquet(r_dir / "part-000000.parquet")

    # S：系统事件消息
    s_dir = itch_dir / "S"
    s_dir.mkdir(parents=True, exist_ok=True)
    s_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([0, 0, 0, 0], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(4, 0, 0),
                _ns_timestamp(9, 30, 0),
                _ns_timestamp(16, 0, 0),
                _ns_timestamp(20, 0, 0),
            ],
            "event_code": ["O", "Q", "M", "C"],
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    s_df.write_parquet(s_dir / "part-000000.parquet")

    # A：新增订单消息
    # 为 AAPL（stock_locate=1）生成 20 笔订单，覆盖 10:00-15:00
    a_dir = itch_dir / "A"
    a_dir.mkdir(parents=True, exist_ok=True)

    n_orders = 20
    base_price_aapl = 320.0  # 接近 AAPL 2020 年 1 月的价格水平
    order_refs = list(range(1001, 1001 + n_orders))
    sides = ["B" if i % 2 == 0 else "S" for i in range(n_orders)]
    shares = [int(RNG.integers(100, 1001)) for _ in range(n_orders)]
    # 买价略低于基准价，卖价略高于基准价
    prices = []
    for i, side in enumerate(sides):
        offset = RNG.uniform(0.01, 0.50)
        if side == "B":
            prices.append(round(base_price_aapl - offset, 4))
        else:
            prices.append(round(base_price_aapl + offset, 4))

    # 时间戳分布在 10:00-15:00，共 300 分钟或 18,000 秒
    a_timestamps = [
        _ns_timestamp(10, 0) + timedelta(seconds=int(i * 18000 / n_orders)) for i in range(n_orders)
    ]

    # 按 ITCH 规范以 price4 整数存储价格，即价格乘以 10,000
    a_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * n_orders, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * n_orders, dtype=pl.UInt16),
            "timestamp": a_timestamps,
            "order_reference_number": pl.Series(order_refs, dtype=pl.UInt64),
            "buy_sell_indicator": sides,
            "shares": pl.Series(shares, dtype=pl.UInt32),
            "stock": ["AAPL"] * n_orders,
            "price": pl.Series([int(p * 10000) for p in prices], dtype=pl.UInt32),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    a_df.write_parquet(a_dir / "part-000000.parquet")

    # D：删除订单消息
    d_dir = itch_dir / "D"
    d_dir.mkdir(parents=True, exist_ok=True)
    delete_refs = [1001, 1003, 1005, 1007, 1009]
    d_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 5, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 5, dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[0] + timedelta(seconds=30),
                a_timestamps[2] + timedelta(seconds=30),
                a_timestamps[4] + timedelta(seconds=30),
                a_timestamps[6] + timedelta(seconds=30),
                a_timestamps[8] + timedelta(seconds=30),
            ],
            "order_reference_number": pl.Series(delete_refs, dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    d_df.write_parquet(d_dir / "part-000000.parquet")

    # E：订单执行消息
    e_dir = itch_dir / "E"
    e_dir.mkdir(parents=True, exist_ok=True)
    exec_refs = [1002, 1004, 1006, 1008, 1010, 1012, 1014, 1016]
    exec_shares = [min(shares[r - 1001] // 2, 200) for r in exec_refs]
    e_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 8, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 8, dtype=pl.UInt16),
            "timestamp": [a_timestamps[r - 1001] + timedelta(seconds=60) for r in exec_refs],
            "order_reference_number": pl.Series(exec_refs, dtype=pl.UInt64),
            "executed_shares": pl.Series(exec_shares, dtype=pl.UInt32),
            "match_number": pl.Series(list(range(5001, 5009)), dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    e_df.write_parquet(e_dir / "part-000000.parquet")

    # X：撤单消息
    x_dir = itch_dir / "X"
    x_dir.mkdir(parents=True, exist_ok=True)
    cancel_refs = [1011, 1013, 1015]
    cancel_shares = [shares[r - 1001] // 3 for r in cancel_refs]
    x_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 3, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 3, dtype=pl.UInt16),
            "timestamp": [a_timestamps[r - 1001] + timedelta(seconds=45) for r in cancel_refs],
            "order_reference_number": pl.Series(cancel_refs, dtype=pl.UInt64),
            "cancelled_shares": pl.Series(cancel_shares, dtype=pl.UInt32),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    x_df.write_parquet(x_dir / "part-000000.parquet")

    # C：带成交价的订单执行消息
    c_dir = itch_dir / "C"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_refs = [1017, 1018]
    c_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1] * 2, dtype=pl.UInt16),
            "tracking_number": pl.Series([0] * 2, dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[16] + timedelta(seconds=90),
                a_timestamps[17] + timedelta(seconds=90),
            ],
            "order_reference_number": pl.Series(c_refs, dtype=pl.UInt64),
            "executed_shares": pl.Series([shares[16] // 4, shares[17] // 4], dtype=pl.UInt32),
            "match_number": pl.Series([6001, 6002], dtype=pl.UInt64),
            "printable": ["Y", "Y"],
            "execution_price": pl.Series(
                [int(prices[16] * 10000), int(prices[17] * 10000)], dtype=pl.UInt32
            ),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    c_df.write_parquet(c_dir / "part-000000.parquet")

    # P：非交叉成交消息
    p_dir = itch_dir / "P"
    p_dir.mkdir(parents=True, exist_ok=True)
    p_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 1, 1], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0, 0], dtype=pl.UInt16),
            "timestamp": [
                _ns_timestamp(11, 30, 0),
                _ns_timestamp(13, 0, 0),
                _ns_timestamp(14, 30, 0),
            ],
            "order_reference_number": pl.Series([2001, 2002, 2003], dtype=pl.UInt64),
            "buy_sell_indicator": ["B", "S", "B"],
            "shares": pl.Series([200, 150, 300], dtype=pl.UInt32),
            "stock": ["AAPL", "AAPL", "AAPL"],
            "price": pl.Series([int(base_price_aapl * 10000)] * 3, dtype=pl.UInt32),
            "match_number": pl.Series([7001, 7002, 7003], dtype=pl.UInt64),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    p_df.write_parquet(p_dir / "part-000000.parquet")

    # U：订单替换消息
    u_dir = itch_dir / "U"
    u_dir.mkdir(parents=True, exist_ok=True)
    u_df = pl.DataFrame(
        {
            "stock_locate": pl.Series([1, 1], dtype=pl.UInt16),
            "tracking_number": pl.Series([0, 0], dtype=pl.UInt16),
            "timestamp": [
                a_timestamps[18] + timedelta(seconds=20),
                a_timestamps[19] + timedelta(seconds=20),
            ],
            "original_order_reference_number": pl.Series([1019, 1020], dtype=pl.UInt64),
            "new_order_reference_number": pl.Series([3001, 3002], dtype=pl.UInt64),
            "shares": pl.Series([500, 600], dtype=pl.UInt32),
            "price": pl.Series(
                [int((base_price_aapl - 0.10) * 10000), int((base_price_aapl + 0.10) * 10000)],
                dtype=pl.UInt32,
            ),
        }
    ).cast({"timestamp": pl.Datetime("ns")})
    u_df.write_parquet(u_dir / "part-000000.parquet")

    print(f"  ITCH messages written to {itch_dir}")
    for sub in sorted(itch_dir.iterdir()):
        if sub.is_dir() and sub.name != "enriched":
            n = pl.scan_parquet(sub / "*.parquet").select(pl.len()).collect().item()
            print(f"    {sub.name}/: {n} rows")


# ═════════════════════════════════════════════════════════════════════════════
# 2. Databento MBO，供 NB 09-13 使用
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
# 文件名采用 Databento 约定：xnas-itch-YYYYMMDD.mbo.dbn.parquet
# NB09、NB12 要求 timestamp 列，NB10、NB11、NB13 也会使用该列
# 为兼容不同 notebook，同时提供值相同的 ts_event 与 timestamp


def _generate_mbo_day(base_date: datetime, base_price_nano: int, start_order_id: int) -> list[dict]:
    """生成一天具有合理 bid/ask 结构的 MBO 消息。

    返回由行字典组成的列表，尚未转换为 DataFrame。
    """
    rows: list[dict] = []
    order_id = start_order_id
    n_cycles = 50  # 50 个循环分布在 6.5 小时交易时段内

    for cycle in range(n_cycles):
        cycle_start_ms = cycle * 468_000  # 每个循环约 7.8 分钟

        # 阶段 1：新增订单并构建订单簿，每个循环 15 笔
        for i in range(15):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + i * 100)
            side = "B" if i % 2 == 0 else "A"
            if side == "B":
                price_offset = -RNG.integers(1, 51) * 10_000_000
            else:
                price_offset = RNG.integers(1, 51) * 10_000_000
            price = base_price_nano + price_offset
            size = int(RNG.integers(1, 501))
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "A",
                    "side": side,
                    "price": price,
                    "size": size,
                    "order_id": order_id,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )
            order_id += 1

        # 阶段 2：修改订单，每个循环 3 笔
        for i in range(3):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 1500 + i * 200)
            mod_order = order_id - 15 + i * 5
            mod_side = "B" if i % 2 == 0 else "A"
            if mod_side == "B":
                price_offset = -RNG.integers(1, 31) * 10_000_000
            else:
                price_offset = RNG.integers(1, 31) * 10_000_000
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "M",
                    "side": mod_side,
                    "price": base_price_nano + price_offset,
                    "size": int(RNG.integers(1, 300)),
                    "order_id": mod_order,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )

        # 阶段 3：撤单，每个循环 3 笔
        for i in range(3):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 2100 + i * 200)
            cancel_order = order_id - 14 + i * 5
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "C",
                    "side": "A" if i % 2 == 0 else "B",
                    "price": base_price_nano,
                    "size": 0,
                    "order_id": cancel_order,
                    "flags": 0,
                    "publisher_id": 39,
                }
            )

        # 阶段 4：完全成交（F）与普通成交（T），每个循环 10 笔
        for i in range(10):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 2700 + i * 300)
            fill_order = order_id - 13 + i
            fill_size = int(RNG.integers(1, 200))
            # 对主动方方向施加偏置，形成较合理的不平衡区间
            # 连续 10 个循环约含 100 笔成交，方向偏置为 95%，从而形成持续不平衡并触发 bar 边界
            # 该设置只用于模拟机构订单流的连续性，不代表真实市场分布
            run_idx = cycle // 10
            if run_idx % 2 == 0:
                aggressor = "B" if RNG.random() < 0.95 else "A"
            else:
                aggressor = "A" if RNG.random() < 0.95 else "B"
            trade_price = base_price_nano + RNG.integers(-5, 6) * 10_000_000
            fill_side = "A" if aggressor == "B" else "B"
            rows.append(
                {
                    "ts_event": ts,
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(1, 100))),
                    "action": "F",
                    "side": fill_side,
                    "price": trade_price,
                    "size": fill_size,
                    "order_id": fill_order,
                    "flags": 128,
                    "publisher_id": 39,
                }
            )
            rows.append(
                {
                    "ts_event": ts + timedelta(microseconds=1),
                    "ts_recv": ts + timedelta(microseconds=int(RNG.integers(2, 150))),
                    "action": "T",
                    "side": aggressor,
                    "price": trade_price,
                    "size": fill_size,
                    "order_id": fill_order,
                    "flags": 128,
                    "publisher_id": 39,
                }
            )

    return rows


def generate_mbo_data() -> None:
    """为 NVDA 生成合成 Databento MBO tick 数据。

    各 notebook 的关键 schema 要求如下：
    - NB09（lee_ready）直接读取 parquet，要求 timestamp 列；
    - NB10（information_bars）要求 xnas-itch-YYYYMMDD.mbo.dbn.parquet 形式的文件名；
    - NB11（lob_reconstruction）直接读取 parquet，要求 ts_event 列；
    - NB12（mbo_analysis）直接读取 parquet，要求 timestamp 列；
    - NB13（bar_sampling）要求 timestamp 列和 xnas-itch-* 形式的文件名。

    数据同时包含 ts_event 与 timestamp，并采用 Databento 文件命名。观测分布在多个小时，
    数量足以贯通分析代码，但不用于评价真实市场行为。
    """
    mbo_dir = TEST_DATA_ROOT / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
    mbo_dir.mkdir(parents=True, exist_ok=True)

    # 删除旧文件；此前文件名为 20241104.parquet
    old_file = mbo_dir / "20241104.parquet"
    if old_file.exists():
        old_file.unlink()

    base_price_nano = 140_000_000_000  # 以纳美元计价，对应 140 美元

    # 生成 3 天数据。NB13（bar_sampling）计算跨日 CV，至少需要 2 天；
    # 更多成交记录也有利于 NB10（information_bars）的测试覆盖
    trading_days = [
        datetime(2024, 11, 4, 14, 30, 0),  # 美东周一 09:30 对应的 UTC 时间
        datetime(2024, 11, 5, 14, 30, 0),  # 周二
        datetime(2024, 11, 6, 14, 30, 0),  # 周三
    ]

    for day_idx, base_date in enumerate(trading_days):
        rows = _generate_mbo_day(base_date, base_price_nano, 100_000 + day_idx * 10_000)

        df = (
            pl.DataFrame(rows)
            .cast(
                {
                    "ts_event": pl.Datetime("ns"),
                    "ts_recv": pl.Datetime("ns"),
                    "price": pl.Int64,
                    "size": pl.Int64,
                    "order_id": pl.Int64,
                    "flags": pl.Int64,
                    "publisher_id": pl.Int64,
                }
            )
            .sort("ts_event")
        )

        # 添加标准 timestamp 列，其值与 ts_event 相同，以兼容各 notebook
        # NB09、NB12、NB13 使用 timestamp；NB10、NB11 使用 ts_event
        df = df.with_columns(pl.col("ts_event").alias("timestamp"))

        # 按 Databento 约定命名：xnas-itch-YYYYMMDD.mbo.dbn.parquet
        # NB10、NB13 按 file_path.name.split("-")[2].split(".")[0] 解析日期
        date_str = base_date.strftime("%Y%m%d")
        out_file = mbo_dir / f"xnas-itch-{date_str}.mbo.dbn.parquet"
        df.write_parquet(out_file)
        print(f"  MBO day {date_str}: {len(df)} rows -> {out_file}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. AlgoSeek TAQ，供 NB 15-16 使用
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "trade_and_quotes" / "symbol=AAPL" / "data.parquet"
# NB15 要求 TRADE、QUOTE BID、QUOTE ASK、QUOTE BID NB、QUOTE ASK NB 事件类型
# NB15 使用 NBBO 报价与成交规模分布进行价差分析


def generate_taq_data() -> None:
    """生成 AAPL 在 2020-03-16 的合成 AlgoSeek TAQ tick 数据。

    各 notebook 的关键 schema 要求如下：
    - NB15（taq_eda）需要 TRADE、QUOTE BID NB、QUOTE ASK NB 事件进行价差分析，
      并需要足够多的成交记录计算规模分布；
    - NB16（taq_lob）需要 QUOTE BID/ASK 事件重建限价订单簿。

    共生成约 600 条分布合理的合成事件，仅用于测试分析流程。
    """
    taq_dir = (
        TEST_DATA_ROOT
        / "equities"
        / "market"
        / "microstructure"
        / "trade_and_quotes"
        / "symbol=AAPL"
    )
    taq_dir.mkdir(parents=True, exist_ok=True)

    # 2020-03-16 为高波动交易日，AAPL 价格约为 250 美元
    base_date = datetime(2020, 3, 16)
    base_price = 250.0
    exchanges = ["Q", "N", "Z", "P", "K"]

    rows = []
    # 生成约 600 行，混合成交、交易所报价和 NBBO 报价
    # NB15 使用 TRADE 进行成交分析，并用 QUOTE BID NB / QUOTE ASK NB 计算价差
    for i in range(600):
        # 在 09:30-16:00 之间随机取时点，共 6.5 小时或 23,400 秒
        seconds_offset = int(RNG.integers(0, 23400))
        ts = base_date + timedelta(
            hours=9, minutes=30, seconds=seconds_offset, microseconds=int(RNG.integers(0, 999999))
        )

        # 事件类型约为：15% 成交、20% NBBO 买价、20% NBBO 卖价、
        # 20% 交易所买价和 20% 交易所卖价
        # NB15 的价差分析要求 QUOTE BID NB 与 QUOTE ASK NB
        r = RNG.random()
        if r < 0.15:
            event_type = "TRADE"
            price = round(base_price + RNG.normal(0, 5), 2)
            quantity = int(RNG.integers(10, 10001))
        elif r < 0.35:
            event_type = "QUOTE BID NB"
            price = round(base_price - abs(RNG.normal(0.03, 0.10)), 2)
            quantity = int(RNG.integers(100, 5001))
        elif r < 0.55:
            event_type = "QUOTE ASK NB"
            price = round(base_price + abs(RNG.normal(0.03, 0.10)), 2)
            quantity = int(RNG.integers(100, 5001))
        elif r < 0.75:
            event_type = "QUOTE BID"
            price = round(base_price - abs(RNG.normal(0.05, 0.20)), 2)
            quantity = int(RNG.integers(100, 5001))
        else:
            event_type = "QUOTE ASK"
            price = round(base_price + abs(RNG.normal(0.05, 0.20)), 2)
            quantity = int(RNG.integers(100, 5001))

        rows.append(
            {
                "timestamp": ts,
                "event_type": event_type,
                "price": price,
                "quantity": quantity,
                "exchange": exchanges[int(RNG.integers(0, len(exchanges)))],
                "conditions": "00000000",
            }
        )

    df = (
        pl.DataFrame(rows)
        .cast(
            {
                "timestamp": pl.Datetime("us"),
                "price": pl.Float64,
                "quantity": pl.Int64,
            }
        )
        .sort("timestamp")
    )

    df.write_parquet(taq_dir / "data.parquet")
    print(f"  TAQ data: {len(df)} rows -> {taq_dir / 'data.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. IEX 解析后数据，供 NB 14 使用
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed" / {type}/


def generate_iex_data() -> None:
    """生成合成 IEX DEEP 解析后数据。"""
    parsed_dir = (
        TEST_DATA_ROOT / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed"
    )

    base_date = datetime(2025, 1, 15, 14, 30, 0)  # 美东 09:30 对应的 UTC 时间
    base_price = 240.0  # 接近 AAPL 的价格水平

    # ── 报价 ─────────────────────────────────────────────────────────────
    quotes_dir = parsed_dir / "quotes"
    quotes_dir.mkdir(parents=True, exist_ok=True)

    quote_rows = []
    for i in range(30):
        ts = base_date + timedelta(seconds=i * 60)
        spread = round(abs(RNG.normal(0.02, 0.01)), 4)
        mid = base_price + RNG.normal(0, 0.5)
        quote_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "bid_price": round(mid - spread / 2, 2),
                "bid_size": int(RNG.integers(100, 5001)),
                "ask_price": round(mid + spread / 2, 2),
                "ask_size": int(RNG.integers(100, 5001)),
            }
        )

    quotes_df = pl.DataFrame(quote_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "bid_price": pl.Float64,
            "ask_price": pl.Float64,
            "bid_size": pl.Int64,
            "ask_size": pl.Int64,
        }
    )
    quotes_df.write_parquet(quotes_dir / "data.parquet")
    print(f"  IEX quotes: {len(quotes_df)} rows -> {quotes_dir / 'data.parquet'}")

    # ── 成交 ─────────────────────────────────────────────────────────────
    trades_dir = parsed_dir / "trades"
    trades_dir.mkdir(parents=True, exist_ok=True)

    trade_rows = []
    for i in range(20):
        ts = base_date + timedelta(seconds=i * 90 + int(RNG.integers(0, 30)))
        trade_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "price": round(base_price + RNG.normal(0, 0.3), 2),
                "size": int(RNG.integers(1, 501)),
            }
        )

    trades_df = pl.DataFrame(trade_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "price": pl.Float64,
            "size": pl.Int64,
        }
    )
    trades_df.write_parquet(trades_dir / "data.parquet")
    print(f"  IEX trades: {len(trades_df)} rows -> {trades_dir / 'data.parquet'}")

    # 价格档位
    price_levels_dir = parsed_dir / "price_levels"
    price_levels_dir.mkdir(parents=True, exist_ok=True)

    pl_rows = []
    for i in range(40):
        ts = base_date + timedelta(seconds=i * 45)
        side = "bid" if i % 2 == 0 else "ask"
        offset = RNG.uniform(0.01, 0.50)
        price = round(base_price - offset if side == "bid" else base_price + offset, 2)
        pl_rows.append(
            {
                "timestamp": ts,
                "symbol": "AAPL",
                "side": side,
                "price": price,
                "size": int(RNG.integers(100, 3001)),
            }
        )

    pl_df = pl.DataFrame(pl_rows).cast(
        {
            "timestamp": pl.Datetime("ns"),
            "price": pl.Float64,
            "size": pl.Int64,
        }
    )
    pl_df.write_parquet(price_levels_dir / "data.parquet")
    print(f"  IEX price_levels: {len(pl_df)} rows -> {price_levels_dir / 'data.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. CME 单份合约，供第 2 章 NB 04-06 使用
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "futures" / "market" / "individual" / "{PRODUCT}" / "data.parquet"
# schema 与 load_cme_futures(continuous=False) 的返回值一致：
#   字段：timestamp（datetime[ns, UTC]）、rtype、publisher_id、instrument_id、
#   open、high、low、close、volume、product
#
# NB06（futures_continuous）要求：
# - 多份合约的日期区间存在重叠；
# - 成交量模式能够识别近月合约；
# - 合约数量足以检测移仓并生成 adj_close。


def generate_individual_futures() -> None:
    """为 ES、NQ、CL 生成合成 CME 单份合约数据。

    NB06 连续合约构造的关键要求如下：
    - 合约日期区间必须重叠，以表示同期交易；
    - 近月合约成交量最高，以便基于成交量检测移仓；
    - 至少包含 3 份且移仓边界清晰的合约；
    - 数据点足以计算移仓缺口并生成 adj_close。
    """
    individual_dir = TEST_DATA_ROOT / "futures" / "market" / "individual"

    products = {
        "ES": {"base_price": 4500.0, "tick": 0.25},
        "NQ": {"base_price": 15500.0, "tick": 0.25},
        "CL": {"base_price": 75.0, "tick": 0.01},
    }

    # 合约月份代码：H=3 月、M=6 月、U=9 月、Z=12 月
    # instrument_id 编码合约月份。模拟 2024 年相互重叠的 4 份季度合约，并按成交量移仓
    contract_specs = [
        # 元组依次为 instrument_id、起始日偏移、结束日偏移、保持近月的截止日
        # 合约 1（H24）：第 0-29 日为近月，随后移仓至合约 2
        (49701, 0, 59, 29),
        # 合约 2（M24）：第 30-89 日为近月，随后移仓至合约 3
        (49702, 15, 119, 89),
        # 合约 3（U24）：第 90-149 日为近月，随后移仓至合约 4
        (49703, 75, 179, 149),
        # 合约 4（Z24）：第 150 日起为近月
        (49704, 135, 209, 209),
    ]

    for product, cfg in products.items():
        prod_dir = individual_dir / product
        prod_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        start = datetime(2024, 1, 2, 0, 0, 0)

        for inst_id, start_day, end_day, front_until in contract_specs:
            # 按品种调整 instrument_id，确保唯一
            if product == "NQ":
                inst_id += 1000
            elif product == "CL":
                inst_id += 2000

            for day_offset in range(start_day, end_day + 1):
                # 每日生成一根 bar；以 24 小时间隔模拟小时频结构
                ts = start + timedelta(days=day_offset)

                # 价格小幅漂移
                base = cfg["base_price"] + RNG.normal(0, cfg["base_price"] * 0.002)
                o = round(base, 2)
                h = round(base + abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                l = round(base - abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                c = round(base + RNG.normal(0, cfg["base_price"] * 0.0005), 2)

                # 近月合约成交量高，远月合约成交量低
                if day_offset <= front_until:
                    vol = int(RNG.integers(10000, 50001))  # 近月：高成交量
                else:
                    vol = int(RNG.integers(100, 3001))  # 远月：低成交量

                rows.append(
                    {
                        "timestamp": ts,
                        "rtype": 35,
                        "publisher_id": 1,
                        "instrument_id": inst_id,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": vol,
                        "product": product,
                    }
                )

        df = (
            pl.DataFrame(rows)
            .cast(
                {
                    "timestamp": pl.Datetime("ns", time_zone="UTC"),
                    "rtype": pl.UInt8,
                    "publisher_id": pl.UInt16,
                    "instrument_id": pl.UInt32,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "volume": pl.UInt64,
                }
            )
            .sort("timestamp")
        )

        df.write_parquet(prod_dir / "data.parquet")
        print(f"  Futures individual {product}: {len(df)} rows -> {prod_dir / 'data.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 6. Kalshi 事件，供第 4 章 NB 13 使用
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "prediction_markets" / "kalshi_events.parquet"
# schema：timestamp（Date）、symbol（str）、open/high/low/close（Float64）、volume（Int64）


def generate_kalshi_data() -> None:
    """生成合成 Kalshi 预测市场数据。"""
    pm_dir = TEST_DATA_ROOT / "prediction_markets"
    pm_dir.mkdir(parents=True, exist_ok=True)

    # 5 份合约，每份约 10 天，共约 50 行
    contracts = [
        "KXFED-27APR-T4.25",
        "KXFED-27APR-T4.50",
        "KXFED-27JUN-T4.00",
        "KXINFL-27MAR-T3.0",
        "KXGDP-27Q1-T2.0",
    ]

    rows = []
    base_date = date(2027, 3, 1)

    for contract in contracts:
        # 每份合约设置一个基准概率，并允许其随时间漂移
        base_prob = RNG.uniform(0.2, 0.8)
        for day in range(10):
            d = base_date + timedelta(days=day)
            # 概率随机游走
            base_prob = max(0.01, min(0.99, base_prob + RNG.normal(0, 0.03)))
            o = round(base_prob, 2)
            h = round(min(0.99, base_prob + abs(RNG.normal(0, 0.02))), 2)
            l = round(max(0.01, base_prob - abs(RNG.normal(0, 0.02))), 2)
            c = round(max(0.01, min(0.99, base_prob + RNG.normal(0, 0.01))), 2)
            vol = int(RNG.integers(50, 5001))

            rows.append(
                {
                    "timestamp": d,
                    "symbol": contract,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": vol,
                }
            )

    df = (
        pl.DataFrame(rows)
        .cast(
            {
                "timestamp": pl.Date,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Int64,
            }
        )
        .sort(["symbol", "timestamp"])
    )

    df.write_parquet(pm_dir / "kalshi_events.parquet")
    print(f"  Kalshi events: {len(df)} rows -> {pm_dir / 'kalshi_events.parquet'}")


# ═════════════════════════════════════════════════════════════════════════════
# 主入口
# ═════════════════════════════════════════════════════════════════════════════


def main() -> None:
    print(f"Generating test microstructure data in {TEST_DATA_ROOT}\n")

    print("1. ITCH Parsed Messages")
    generate_itch_messages()

    print("\n2. DataBento MBO")
    generate_mbo_data()

    print("\n3. AlgoSeek TAQ")
    generate_taq_data()

    print("\n4. IEX Parsed Data")
    generate_iex_data()

    print("\n5. CME Individual Futures")
    generate_individual_futures()

    print("\n6. Kalshi Prediction Markets")
    generate_kalshi_data()

    print("\nDone.")


if __name__ == "__main__":
    main()
