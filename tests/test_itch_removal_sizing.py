"""删除消息应移除订单剩余部分，而非订单最初添加的数量。

`03_market_microstructure/03_itch_lob_analysis` 会根据添加和移除消息手动构建订单流失衡。ITCH 的 `D` 消息不携带股数，因此必须推导其数量。若直接使用最初添加的数量，任何先部分成交或取消、再被删除的订单都会被重复计数，从而夸大失衡指标的两侧。

CI 夹具无法覆盖此情况：其删除、取消和执行引用编号彼此不相交，因此夹具中的订单不会先被部分移除再删除。本测试从笔记本源码中读取该函数，并使用能够覆盖此情况的数据帧驱动它。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "03_market_microstructure" / "03_itch_lob_analysis.py"


@pytest.fixture(scope="module")
def enrich_removals() -> Any:
    """从笔记本实际提供的源码中编译其 `_enrich_removals` 函数。"""
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_enrich_removals"
    ]
    assert functions, f"_enrich_removals is no longer defined in {NOTEBOOK}"
    namespace: dict[str, Any] = {"pl": pl}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["_enrich_removals"]


def _registry() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "order_reference_number": pl.Series([1, 2, 3], dtype=pl.UInt64),
            "side": ["B", "S", "B"],
            "shares": pl.Series([500, 300, 100], dtype=pl.UInt32),
        }
    )


def _removals(rows: list[tuple[int, int, int | None, str]]) -> pl.DataFrame:
    timestamps, refs, removed, events = zip(*rows)
    return pl.DataFrame(
        {
            "timestamp": pl.Series(timestamps, dtype=pl.Int64),
            "order_reference_number": pl.Series(refs, dtype=pl.UInt64),
            "shares_removed": pl.Series(removed, dtype=pl.Int64),
            "event_type": list(events),
        }
    )


def _removed_per_order(enriched: pl.DataFrame) -> dict[int, int]:
    totals = enriched.group_by("order_reference_number").agg(pl.col("shares_removed").sum())
    return dict(zip(*totals.to_dict(as_series=False).values()))


def test_a_partially_filled_order_does_not_remove_more_than_it_added(enrich_removals) -> None:
    enriched = enrich_removals(
        _removals(
            [
                (10, 1, 300, "execute"),
                (20, 1, None, "delete"),
                (30, 2, None, "delete"),
                (15, 3, 40, "cancel"),
                (25, 3, 60, "execute"),
            ]
        ),
        _registry(),
    )
    # 订单 1 最初添加 500 股，成交 300 股，因此删除消息移除剩余的 200 股。
    # 若按原始数量计算，就会从 500 股的订单中移除 800 股。
    assert _removed_per_order(enriched) == {1: 500, 2: 300, 3: 100}
    delete = enriched.filter(
        (pl.col("order_reference_number") == 1) & (pl.col("event_type") == "delete")
    )
    assert delete["shares_removed"].to_list() == [200]


def test_a_delete_only_frame_is_sized_from_the_registry(enrich_removals) -> None:
    """未加载取消或执行消息时，`shares_removed` 列完全不存在。"""
    enriched = enrich_removals(
        pl.DataFrame(
            {
                "timestamp": pl.Series([30], dtype=pl.Int64),
                "order_reference_number": pl.Series([2], dtype=pl.UInt64),
                "event_type": ["delete"],
            }
        ),
        _registry(),
    )
    assert enriched["shares_removed"].to_list() == [300]


def test_a_delete_sorts_after_a_partial_that_shares_its_timestamp(enrich_removals) -> None:
    """时间戳相同时，不能在成交之前计算删除消息的数量。"""
    enriched = enrich_removals(
        _removals([(10, 1, None, "delete"), (10, 1, 300, "execute")]),
        _registry(),
    )
    assert _removed_per_order(enriched) == {1: 500}


def test_removals_exceeding_the_add_leave_the_delete_at_zero(enrich_removals) -> None:
    enriched = enrich_removals(
        _removals([(10, 3, 150, "execute"), (20, 3, None, "delete")]),
        _registry(),
    )
    assert _removed_per_order(enriched) == {3: 150}
