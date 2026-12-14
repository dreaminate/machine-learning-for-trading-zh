"""Generate minimal synthetic test data for Ch03 microstructure notebooks.

Creates test-sized datasets that match the schemas expected by Ch03 notebooks
and related notebooks (Ch02 futures individual, Ch04 prediction markets).

Writes to ~/ml4t/test-data/data/ which serves as ML4T_DATA_PATH
in CI.

Usage:
    uv run python tests/generate_test_microstructure.py --check
    uv run python tests/generate_test_microstructure.py --output-root DIR
    uv run python tests/generate_test_microstructure.py            # writes the live fixture

It owns sixteen files. Four more that it used to write are production-sourced and
belong to `create_test_data.py` instead: the ITCH `A`, `P` and `R` message files and
`futures/market/individual/ES/data.parquet`. Those were widened from production on
2026-05-06 and 2026-05-17 and this script was not updated, so for four months, running
it overwrote 19,361 real ES bars with 345 synthetic ones and 2,500 real ITCH adds and
trades with 20 and 3. `PRODUCTION_SOURCED` now names them and `_write` refuses them,
so the two producers no longer contend for the same path.

`--check` regenerates to a scratch directory and reports any output that stopped
reproducing the fixture, writing nothing. It exits non-zero when one disagrees.
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

# ── 输出根目录 ──────────────────────────────────────────────────────────────
TEST_DATA_ROOT = Path.home() / "ml4t" / "test-data" / "data"

# 用于保证结果可复现的随机种子。
#
# 六个函数共用一个生成器，按 `generate_all` 调用顺序抽取随机数，因此它们并不独立：单独调用某个函数，与按顺序调用时写出的字节不同。
# 这就是 `create_test_data.DATASETS` 将本文件声明为一个整体、而不是按函数拆成多项的原因——拆分要么会改变当前 fixture 的所有字节，
# 要么需要为每个函数单独设置种子，结果仍会发生同样变化。
SEED = 42
RNG = np.random.default_rng(SEED)

# `generate_all` 写入的所有内容，均作为输出目录下的根路径列出。create_test_data.py 中的 `Dataset.owns` 从这里构建；
# 若生成器增加新输出，应先在此添加路径，声明便会同步更新。
GENERATED_ROOTS: tuple[str, ...] = (
    "equities/market/microstructure/nasdaq_itch/messages",
    "equities/market/microstructure/market_by_order/NVDA",
    "equities/market/microstructure/trade_and_quotes",
    "equities/market/microstructure/iex/deep/parsed",
    "futures/market/individual",
    "prediction_markets",
)

# `GENERATED_ROOTS` 中有些路径本模块不得写入：fixture 从生产数据获取这些路径，对应的负责者是 create_test_data.py 中的
# `build_nasdaq_itch_messages` 和 `build_individual_futures_es`。
#
# 但仍在此处构造这些数据框，原因有二。合成的 `D`、`E`、`X`、`C` 和 `U` 消息以 `A` 分块中的订单引用、时间戳和股份数量为键；
# 删除该分块就会让它们失去引用对象。此外，`A` 和 ES 分块会消耗模块级 `RNG` 中的随机数，而后续每个输出都取决于它的当前位置；
# 如果删去这些抽取步骤，本模块负责的 16 个文件的字节内容都会变化。
PRODUCTION_SOURCED: frozenset[str] = frozenset(
    {
        "equities/market/microstructure/nasdaq_itch/messages/A/part-000000.parquet",
        "equities/market/microstructure/nasdaq_itch/messages/P/part-000000.parquet",
        "equities/market/microstructure/nasdaq_itch/messages/R/part-000000.parquet",
        "futures/market/individual/ES/data.parquet",
    }
)


def _write(frame: pl.DataFrame, path: Path, root: Path) -> bool:
    """将 ``frame`` 写入 ``path``，除非该路径归生产数据所有。返回是否写入。"""
    if path.relative_to(root).as_posix() in PRODUCTION_SOURCED:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return True


# ═════════════════════════════════════════════════════════════════════════════
# 1. ITCH 解析后的消息（供 NB 02-10 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 这些文件写入 load_nasdaq_itch() 解析的 ITCH 消息路径：
#   ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
# 笔记本 02-10 通过 utils.limit_orderbook.load_itch_messages(itch_dir, msg_type, symbol) 读取。


def _ns_timestamp(hour: int, minute: int, second: int = 0, micro: int = 0) -> datetime:
    """在 ITCH 交易日（2020-01-30）生成纳秒精度的日期时间。"""
    return datetime(2020, 1, 30, hour, minute, second, micro)


def generate_itch_messages(root: Path = TEST_DATA_ROOT) -> None:
    """生成所有 ITCH 消息类型的 parquet 文件。"""
    itch_dir = root / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"

    # ── R（股票目录）──────────────────────────────────────────────
    r_dir = itch_dir / "R"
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
    _write(r_df, r_dir / "part-000000.parquet", root)

    # ── S（系统事件）────────────────────────────────────────────────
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

    # ── A（新增订单）───────────────────────────────────────────────────
    # 为 AAPL 生成 20 条订单（stock_locate=1），时间跨度为 10:00 至 15:00。
    a_dir = itch_dir / "A"

    n_orders = 20
    base_price_aapl = 320.0  # AAPL 2020 年 1 月左右的价格
    order_refs = list(range(1001, 1001 + n_orders))
    sides = ["B" if i % 2 == 0 else "S" for i in range(n_orders)]
    shares = [int(RNG.integers(100, 1001)) for _ in range(n_orders)]
    # 价格：bid 略低于基准价，ask 略高于基准价
    prices = []
    for i, side in enumerate(sides):
        offset = RNG.uniform(0.01, 0.50)
        if side == "B":
            prices.append(round(base_price_aapl - offset, 4))
        else:
            prices.append(round(base_price_aapl + offset, 4))

    # 时间戳分布在 10:00-15:00（300 分钟 = 18000 秒）内
    a_timestamps = [
        _ns_timestamp(10, 0) + timedelta(seconds=int(i * 18000 / n_orders)) for i in range(n_orders)
    ]

    # 按规范，价格以 ITCH price4 整数保存（乘以 10000）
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
    _write(a_df, a_dir / "part-000000.parquet", root)

    # ── D（删除订单）────────────────────────────────────────────────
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

    # ── E（订单成交）──────────────────────────────────────────────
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

    # ── X（撤销订单）────────────────────────────────────────────────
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

    # ── C（含价格的订单成交）───────────────────────────────────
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

    # ── P（非交叉成交）─────────────────────────────────────────────
    p_dir = itch_dir / "P"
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
    _write(p_df, p_dir / "part-000000.parquet", root)

    # ── U（替换订单）───────────────────────────────────────────────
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
        if not sub.is_dir() or sub.name == "enriched":
            continue
        target = sub / "part-000000.parquet"
        if target.relative_to(root).as_posix() in PRODUCTION_SOURCED:
            print(f"    {sub.name}/: production-sourced, left alone")
            continue
        n = pl.scan_parquet(sorted(sub.glob("*.parquet"))).select(pl.len()).collect().item()
        print(f"    {sub.name}/: {n} rows")


# ═════════════════════════════════════════════════════════════════════════════
# 2. DataBento MBO（供 NB 09-13 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
# 文件名格式：xnas-itch-YYYYMMDD.mbo.dbn.parquet（DataBento 约定）
# NB09、NB12 需要 "timestamp" 列；NB10、NB11、NB13 也会读取该列。
# 为兼容这些笔记本，同时提供 ts_event 和 timestamp（值相同）。


def _generate_mbo_day(base_date: datetime, base_price_nano: int, start_order_id: int) -> list[dict]:
    """生成一天的 MBO 消息，并构造符合真实情况的 bid/ask 结构。

    返回行字典列表（尚未转换为 DataFrame）。
    """
    rows: list[dict] = []
    order_id = start_order_id
    n_cycles = 50  # 将 50 个周期分布在 6.5 小时的交易时段内

    for cycle in range(n_cycles):
        cycle_start_ms = cycle * 468_000  # 每个周期约 7.8 分钟

        # 阶段 1：新增订单（构建订单簿）——每个周期 15 笔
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

        # 阶段 2：修改订单——每个周期 3 笔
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

        # 阶段 3：撤销订单——每个周期 3 笔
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

        # 阶段 4：订单成交（F）和交易（T）——每个周期 10 笔
        for i in range(10):
            ts = base_date + timedelta(milliseconds=cycle_start_ms + 2700 + i * 300)
            fill_order = order_id - 13 + i
            fill_size = int(RNG.integers(1, 200))
            # 对主动方施加偏向，模拟真实的失衡区间。
            # 连续 10 个周期（约 100 笔交易）保持 95% 的方向偏向，形成持续失衡并触发 bar 边界。
            # 这模拟了机构真实的订单流模式。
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


def generate_mbo_data(root: Path = TEST_DATA_ROOT) -> None:
    """为 NVDA 生成合成的 DataBento MBO tick 数据。

    笔记本要求的关键模式：
    - NB09（lee_ready）：需要 "timestamp" 列，直接读取 parquet。
    - NB10（information_bars）：文件名格式应为 xnas-itch-YYYYMMDD.mbo.dbn.parquet。
    - NB11（lob_reconstruction）：需要 "ts_event" 列，直接读取 parquet。
    - NB12（mbo_analysis）：需要 "timestamp" 列，直接读取 parquet。
    - NB13（bar_sampling）：需要 "timestamp" 列，文件名格式如 xnas-itch-*。

    同时包含 ts_event 和 timestamp 两列，并采用 DataBento 文件命名约定。
    数据量也足够（分布在多个小时内），可支持有意义的分析。
    """
    mbo_dir = root / "equities" / "market" / "microstructure" / "market_by_order" / "NVDA"
    mbo_dir.mkdir(parents=True, exist_ok=True)

    # 如果旧文件存在则将其删除（旧文件名为 20241104.parquet）
    old_file = mbo_dir / "20241104.parquet"
    if old_file.exists():
        old_file.unlink()

    base_price_nano = 140_000_000_000  # 140 美元，以纳美元为单位

    # 生成 3 天数据。NB13（bar_sampling）计算逐日 CV，至少需要 2 天；NB10（information_bars）也需要更多交易数据。
    trading_days = [
        datetime(2024, 11, 4, 14, 30, 0),  # 周一美东时间 9:30（UTC）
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

        # 添加规范的 "timestamp" 列（与 ts_event 相同），供需要该列的笔记本读取。
        # NB09、NB12、NB13 使用 "timestamp"；NB10、NB11 使用 "ts_event"。
        df = df.with_columns(pl.col("ts_event").alias("timestamp"))

        # 按 DataBento 命名约定写入文件：xnas-itch-YYYYMMDD.mbo.dbn.parquet
        # NB10 和 NB13 会解析文件名：file_path.name.split("-")[2].split(".")[0]
        date_str = base_date.strftime("%Y%m%d")
        out_file = mbo_dir / f"xnas-itch-{date_str}.mbo.dbn.parquet"
        df.write_parquet(out_file)
        print(f"  MBO day {date_str}: {len(df)} rows -> {out_file}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. AlgoSeek TAQ（供 NB 15-16 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "trade_and_quotes" / "symbol=AAPL" / "data.parquet"
# NB15 要求以下事件类型：TRADE、QUOTE BID、QUOTE ASK、QUOTE BID NB、QUOTE ASK NB。
# NB15 使用 NBBO 报价和交易规模分布进行价差分析。


def generate_taq_data(root: Path = TEST_DATA_ROOT) -> None:
    """为 2020-03-16 的 AAPL 生成合成 AlgoSeek TAQ tick 数据。

    笔记本要求的关键模式：
    - NB15（taq_eda）：需要 TRADE、QUOTE BID NB、QUOTE ASK NB 事件类型以进行价差分析；同时需要足够多的交易数据来统计交易规模分布。
    - NB16（taq_lob）：需要 QUOTE BID/ASK 事件类型来重建限价订单簿。

    生成约 600 个符合真实分布的事件。
    """
    taq_dir = root / "equities" / "market" / "microstructure" / "trade_and_quotes" / "symbol=AAPL"
    taq_dir.mkdir(parents=True, exist_ok=True)

    # 2020 年 3 月 16 日：AAPL 约 250 美元，当日波动很大
    base_date = datetime(2020, 3, 16)
    base_price = 250.0
    exchanges = ["Q", "N", "Z", "P", "K"]

    rows = []
    # 生成约 600 行，混合交易所成交、报价和 NBBO 报价。
    # NB15 需要 TRADE 事件进行交易分析，使用 QUOTE BID NB / QUOTE ASK NB 进行价差分析。
    for i in range(600):
        # 在 9:30 至 16:00 之间随机选择时间（6.5 小时 = 23400 秒）
        seconds_offset = int(RNG.integers(0, 23400))
        ts = base_date + timedelta(
            hours=9, minutes=30, seconds=seconds_offset, microseconds=int(RNG.integers(0, 999999))
        )

        # 事件类型分布：
        # 约 15% 为交易，约 20% 为 NBBO bid，约 20% 为 NBBO ask，约 20% 为交易所 bid，约 20% 为交易所 ask。
        # NB15 的价差分析需要 QUOTE BID NB 和 QUOTE ASK NB。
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
# 4. IEX 解析数据（供 NB 14 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed" / {type}/


def generate_iex_data(root: Path = TEST_DATA_ROOT) -> None:
    """生成合成的 IEX DEEP 解析数据。"""
    parsed_dir = root / "equities" / "market" / "microstructure" / "iex" / "deep" / "parsed"

    base_date = datetime(2025, 1, 15, 14, 30, 0)  # 美东时间 9:30（UTC）
    base_price = 240.0  # 近似 AAPL 的价格

    # ── 报价 ───────────────────────────────────────────────────────────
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

    # ── 交易 ───────────────────────────────────────────────────────────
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

    # ── 价格档位 ─────────────────────────────────────────────────────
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
# 5. CME 单独合约（供 Ch02 NB 04-06 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "futures" / "market" / "individual" / "{PRODUCT}" / "data.parquet"
# 模式与 load_cme_futures(continuous=False) 的返回值一致：
#   timestamp (datetime[ns, UTC]), rtype, publisher_id, instrument_id,
#   open, high, low, close, volume, product
#
# NB06（futures_continuous）要求：
# - 多个合约的日期范围必须有重叠
# - 成交量模式足以识别近月合约
# - 合约数量足够，以便 roll 检测可以生成 adj_close


def generate_individual_futures(root: Path = TEST_DATA_ROOT) -> None:
    """为 ES、NQ、CL 生成合成的 CME 单独合约数据。

    NB06（连续合约构建）的主要要求：
    - 合约的交易时间必须重叠
    - 近月合约的成交量应最大（供基于成交量的 roll 检测使用）
    - 至少需要 3 个合约，并且 roll 切换关系清晰
    - 数据点必须足够多，使 roll 间隔能够产生 adj_close
    """
    individual_dir = root / "futures" / "market" / "individual"

    products = {
        "ES": {"base_price": 4500.0, "tick": 0.25},
        "NQ": {"base_price": 15500.0, "tick": 0.25},
        "CL": {"base_price": 75.0, "tick": 0.01},
    }

    # 合约月份代码：H=3 月，M=6 月，U=9 月，Z=12 月。
    # Instrument ID 编码合约月份。模拟 4 个季度合约在 2024 年内重叠交易，并依据成交量切换 roll。
    contract_specs = [
        # (instrument_id, start_day_offset, end_day_offset, is_front_until_day)
        # 合约 1（H24）：第 0-29 天为近月，之后切换到合约 2
        (49701, 0, 59, 29),
        # 合约 2（M24）：第 30-89 天为近月，之后切换到合约 3
        (49702, 15, 119, 89),
        # 合约 3（U24）：第 90-149 天为近月，之后切换到合约 4
        (49703, 75, 179, 149),
        # 合约 4（Z24）：从第 150 天开始一直为近月
        (49704, 135, 209, 209),
    ]

    for product, cfg in products.items():
        prod_dir = individual_dir / product
        prod_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        start = datetime(2024, 1, 2, 0, 0, 0)

        for inst_id, start_day, end_day, front_until in contract_specs:
            # 按产品调整 instrument_id，确保其唯一
            if product == "NQ":
                inst_id += 1000
            elif product == "CL":
                inst_id += 2000

            for day_offset in range(start_day, end_day + 1):
                # 每天生成一根 bar（对类似小时频率的数据间隔 24 小时）
                ts = start + timedelta(days=day_offset)

                # 价格略有漂移
                base = cfg["base_price"] + RNG.normal(0, cfg["base_price"] * 0.002)
                o = round(base, 2)
                h = round(base + abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                l = round(base - abs(RNG.normal(0, cfg["base_price"] * 0.001)), 2)
                c = round(base + RNG.normal(0, cfg["base_price"] * 0.0005), 2)

                # 成交量：近月时较高，远月时较低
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

        out_file = prod_dir / "data.parquet"
        if _write(df, out_file, root):
            print(f"  Futures individual {product}: {len(df)} rows -> {out_file}")
        else:
            print(f"  Futures individual {product}: production-sourced, left alone")


# ═════════════════════════════════════════════════════════════════════════════
# 6. Kalshi 事件（供 Ch04 NB 13 使用）
# ═════════════════════════════════════════════════════════════════════════════
# 路径：ML4T_DATA_PATH / "prediction_markets" / "kalshi_events.parquet"
# 模式：timestamp (Date), symbol (str), open/high/low/close (Float64), volume (Int64)


def generate_kalshi_data(root: Path = TEST_DATA_ROOT) -> None:
    """生成合成的 Kalshi 预测市场数据。"""
    pm_dir = root / "prediction_markets"
    pm_dir.mkdir(parents=True, exist_ok=True)

    # 5 个合约，每个约 10 天，共约 50 行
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
        # 为每个合约设定一个初始概率，并使其随时间漂移
        base_prob = RNG.uniform(0.2, 0.8)
        for day in range(10):
            d = base_date + timedelta(days=day)
            # 概率的随机游走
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


def generate_all(root: Path = TEST_DATA_ROOT, *, quiet: bool = False) -> list[Path]:
    """将所有合成 fixture 写入 ``root``，并返回已写入的文件列表。

    首先重设随机种子，使同一进程中第二次调用可以复现第一次结果。否则模块级生成器会在多次调用间保留当前状态，
    写出的字节会不同，无法用作 `Dataset.build`。

    调用顺序也是输出的一部分：参见 `SEED`。
    """
    global RNG
    RNG = np.random.default_rng(SEED)

    def say(message: str) -> None:
        if not quiet:
            print(message)

    say(f"Generating test microstructure data in {root}\n")
    for index, (label, generate) in enumerate(
        (
            ("ITCH Parsed Messages", generate_itch_messages),
            ("DataBento MBO", generate_mbo_data),
            ("AlgoSeek TAQ", generate_taq_data),
            ("IEX Parsed Data", generate_iex_data),
            ("CME Individual Futures", generate_individual_futures),
            ("Kalshi Prediction Markets", generate_kalshi_data),
        ),
        start=1,
    ):
        say(f"{'' if index == 1 else chr(10)}{index}. {label}")
        generate(root)
    say("\nDone.")

    written: list[Path] = []
    for relative in GENERATED_ROOTS:
        target = root / relative
        if target.is_dir():
            written.extend(
                sorted(
                    p
                    for p in target.rglob("*")
                    if p.is_file() and p.relative_to(root).as_posix() not in PRODUCTION_SOURCED
                )
            )
        elif target.is_file():
            written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    """在写入任何内容前解析命令行参数。

    此前这里没有参数解析器，因此未知参数会被忽略，脚本仍继续运行：用户输入 `--help` 试图查看用法时，脚本却悄悄用更小的合成文件覆盖了四个 fixture。
    加入参数解析器后，未知参数会报错，而不会触发写入。
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-root",
        type=Path,
        default=TEST_DATA_ROOT,
        help=f"where to write (default: {TEST_DATA_ROOT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="generate to a scratch directory and report which outputs disagree with "
        "--output-root, writing nothing to it",
    )
    args = parser.parse_args(argv)

    if not args.check:
        generate_all(args.output_root)
        return 0

    import filecmp
    import tempfile

    with tempfile.TemporaryDirectory(prefix="generate-test-microstructure-") as scratch:
        written = generate_all(Path(scratch), quiet=True)
        disagree = []
        for produced in written:
            relative = produced.relative_to(scratch)
            existing = args.output_root / relative
            if not existing.exists():
                disagree.append((relative, "absent"))
            elif not filecmp.cmp(produced, existing, shallow=False):
                disagree.append((relative, "differs"))

    print(f"{len(written)} outputs, {len(written) - len(disagree)} reproduce {args.output_root}")
    for relative, why in disagree:
        print(f"  {why}: {relative}")
    return 1 if disagree else 0


if __name__ == "__main__":
    raise SystemExit(main())
