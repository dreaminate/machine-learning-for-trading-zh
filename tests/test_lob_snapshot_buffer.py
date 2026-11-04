"""LOB 快照缓冲区大小必须根据快照间隔确定。

``_numba_reconstruct_lob`` 以 nopython 模式运行，不执行边界检查，因此快照缓冲区若小于快照数量，就会越界写入堆内存，而不是抛出异常。此前缓冲区大小为 ``n_messages // 100 + 10000``，与快照间隔毫无关系：缩短 ``02_itch_lob_reconstruction`` 中声明的参数 ``SNAPSHOT_FREQ`` 会增加快照数，却不会扩大缓冲区。下方测试案例会生成 20,000 个快照，而该公式仅分配 10,400 个；修复前会导致解释器因 ``free(): invalid pointer`` 而中止。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

# 按路径加载，而非按名称导入：章节目录以数字为前缀，且只会在笔记本运行时加入 sys.path。因此，`import limit_orderbook` 对同目录笔记本有效，但在 tests/ 下无法解析。
_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "03_market_microstructure" / "limit_orderbook.py"
)
_spec = importlib.util.spec_from_file_location("ch03_limit_orderbook", _MODULE_PATH)
limit_orderbook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(limit_orderbook)
reconstruct_lob_with_ofi = limit_orderbook.reconstruct_lob_with_ofi

N_MESSAGES = 40_000
SPAN_SECONDS = 3_600


def _adds() -> pl.DataFrame:
    """持续一小时，每 90 毫秒添加一次订单，在两个价位和买卖双方之间交替。

    仅用两个价位，而非 40,000 个价位，可使内核中寻找最优价的扫描对每条消息保持 O(1) 复杂度；订单不会被移除，因此订单簿两侧始终有订单，每个间隔边界都会产生一个快照。
    """
    step_ns = int(SPAN_SECONDS * 1e9) // N_MESSAGES
    base = np.datetime64("2026-01-02T14:30:00", "ns").astype("int64")
    offsets = np.arange(N_MESSAGES, dtype=np.int64) * step_ns
    is_bid = np.arange(N_MESSAGES) % 2 == 0
    return pl.DataFrame(
        {
            "timestamp": pl.Series(base + offsets, dtype=pl.Int64).cast(pl.Datetime("ns")),
            "tracking_number": np.zeros(N_MESSAGES, dtype=np.int64),
            "order_reference_number": np.arange(1, N_MESSAGES + 1, dtype=np.int64),
            "buy_sell_indicator": np.where(is_bid, "B", "S"),
            "shares": np.full(N_MESSAGES, 100, dtype=np.int64),
            "price": np.where(is_bid, 100.0, 100.01),
        }
    )


def _reconstruct(freq: str) -> pl.DataFrame:
    adds = _adds()
    empty = adds.head(0)
    return reconstruct_lob_with_ofi(
        adds, empty, empty, empty, snapshot_freq=freq, show_progress=False
    )


@pytest.mark.parametrize(
    ("freq", "expected"),
    [("1s", 3_334), ("500ms", 6_667), ("100ms", 20_000)],
)
def test_snapshot_count_follows_the_interval(freq: str, expected: int) -> None:
    assert len(_reconstruct(freq)) == expected


def test_a_short_interval_exceeds_the_old_message_count_buffer() -> None:
    """直接回归检查：快照数超过 ``n // 100 + 10000`` 所能容纳的数量。"""
    lob = _reconstruct("100ms")
    assert len(lob) > N_MESSAGES // 100 + 10_000


def test_snapshots_are_ordered_and_at_least_one_interval_apart() -> None:
    gaps = _reconstruct("500ms")["timestamp"].diff().drop_nulls().dt.total_nanoseconds()
    assert gaps.min() >= 500_000_000


def test_an_unrecognised_frequency_is_refused() -> None:
    """Polars 风格的 '1m' 不在映射表中；若每秒采样一次，坐标轴的标注也会错误。"""
    with pytest.raises(ValueError, match="1m"):
        _reconstruct("1m")
