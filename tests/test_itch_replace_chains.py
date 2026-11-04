"""无论替换链有多长，替换订单都继承链首订单的属性。

`05_itch_trading_activity` 通过沿 ITCH `U`（替换）消息回溯到启动该链的添加消息，将执行记录归属到股票和买卖方向。完整交易日中最长的链约有一万跳，因为做市商会在整个交易时段不断改写同一报价。因此，解析成本必须随链深度每翻倍只增加一次遍历，而不能每跳都遍历一次。

CI 夹具中的链只有一跳，因此本测试会用足够深的订单链驱动该函数，以区分这两种成本。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "03_market_microstructure" / "05_itch_trading_activity.py"


@pytest.fixture(scope="module")
def apply_replacements() -> Any:
    """从笔记本实际提供的源码中编译其 `_apply_replacements` 函数。"""
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "_apply_replacements")
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "MAX_REPLACEMENT_PASSES" for t in node.targets
            )
        )
    ]
    assert len(wanted) == 2, f"_apply_replacements or its pass cap is missing from {NOTEBOOK}"
    namespace: dict[str, Any] = {"pl": pl, "Path": Path}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace["_apply_replacements"]


def _write_u(tmp_path: Path, rows: list[tuple[int, int, float]]) -> Path:
    """构造一个只包含给定 U 消息的消息目录。"""
    originals, news, prices = zip(*rows) if rows else ((), (), ())
    u_dir = tmp_path / "U"
    u_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "original_order_reference_number": pl.Series(originals, dtype=pl.UInt64),
            "new_order_reference_number": pl.Series(news, dtype=pl.UInt64),
            "price": pl.Series(prices, dtype=pl.Float64),
        }
    ).write_parquet(u_dir / "part-000000.parquet")
    return tmp_path


def _adds(refs_sides_stocks: list[tuple[int, str, str]]) -> pl.DataFrame:
    refs, sides, stocks = zip(*refs_sides_stocks)
    # 列顺序须与 `_build_order_attrs` 的顺序一致，解析后的行会叠加到该结构上。
    return pl.DataFrame(
        {
            "order_reference_number": pl.Series(refs, dtype=pl.UInt64),
            "price": pl.Series([10.0] * len(refs), dtype=pl.Float64),
            "buy_sell_indicator": list(sides),
            "stock": list(stocks),
        }
    )


def _attrs_of(frame: pl.DataFrame, ref: int) -> dict[str, Any]:
    row = frame.filter(pl.col("order_reference_number") == ref)
    assert row.height == 1, f"expected one row for {ref}, got {row.height}"
    return row.to_dicts()[0]


def test_a_deep_chain_resolves_to_the_add_that_started_it(apply_replacements, tmp_path) -> None:
    """模拟整个时段中持续报价的策略：一条添加消息被改写一千次。"""
    depth = 1000
    rows = [(1000 + i, 1001 + i, 20.0 + i) for i in range(depth)]
    resolved = apply_replacements(_write_u(tmp_path, rows), _adds([(1000, "B", "AAPL")]))

    assert resolved.height == 1 + depth
    last = _attrs_of(resolved, 1000 + depth)
    # 买卖方向和代码取自添加消息；价格取自替换消息中的报价。
    assert last["buy_sell_indicator"] == "B"
    assert last["stock"] == "AAPL"
    assert last["price"] == pytest.approx(20.0 + depth - 1)
    assert _attrs_of(resolved, 1500)["stock"] == "AAPL"


def test_order_references_stay_unique(apply_replacements, tmp_path) -> None:
    """调用方会在补充属性前检查唯一性，因此解析过程必须保留唯一性。"""
    rows = [(1000 + i, 1001 + i, 20.0) for i in range(50)]
    rows.append((1000, 1001, 99.0))  # 再次发出相同的新引用编号
    resolved = apply_replacements(_write_u(tmp_path, rows), _adds([(1000, "S", "NVDA")]))

    assert resolved["order_reference_number"].n_unique() == resolved.height


def test_two_chains_do_not_cross(apply_replacements, tmp_path) -> None:
    rows = [(10, 11, 1.0), (11, 12, 2.0), (20, 21, 3.0), (21, 22, 4.0)]
    resolved = apply_replacements(
        _write_u(tmp_path, rows), _adds([(10, "B", "AAPL"), (20, "S", "MSFT")])
    )

    assert _attrs_of(resolved, 12)["stock"] == "AAPL"
    assert _attrs_of(resolved, 12)["buy_sell_indicator"] == "B"
    assert _attrs_of(resolved, 22)["stock"] == "MSFT"
    assert _attrs_of(resolved, 22)["buy_sell_indicator"] == "S"


def test_a_chain_with_no_add_is_reported_not_attributed(apply_replacements, tmp_path) -> None:
    """若父订单位于样本之外，整条链都应保持未解析状态，而不作猜测。"""
    rows = [(10, 11, 1.0), (11, 12, 2.0), (900, 901, 3.0), (901, 902, 4.0)]
    resolved = apply_replacements(_write_u(tmp_path, rows), _adds([(10, "B", "AAPL")]))

    assert set(resolved["order_reference_number"].to_list()) == {10, 11, 12}
    assert resolved.filter(pl.col("order_reference_number").is_in([901, 902])).is_empty()


def test_a_cycle_terminates(apply_replacements, tmp_path) -> None:
    """引用链形成循环时，深度翻倍过程也必须终止。"""
    rows = [(10, 11, 1.0), (11, 12, 2.0), (12, 10, 3.0)]
    resolved = apply_replacements(_write_u(tmp_path, rows), _adds([(99, "B", "AAPL")]))

    assert resolved["order_reference_number"].to_list() == [99]


def test_no_u_messages_leaves_the_adds_untouched(apply_replacements, tmp_path) -> None:
    adds = _adds([(10, "B", "AAPL")])
    assert apply_replacements(tmp_path, adds).equals(adds)
