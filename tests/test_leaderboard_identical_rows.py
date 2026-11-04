"""若排行榜某行在所有列上都与其上方一行相同，它就不是第二个结果。

若规格增加了该配置从未设置过的字段，则该配置会保留原有结果：回测身份变了，数值却没变。`best` 会对注册表中的所有代次进行排名，因此两行会相互竞争，而包含十行的表格可能只展示五种配置。

2026-09-14 的测量结果：`us_firm_characteristics` 中，240 种资产配置配置有 80 种重复，2,276 种信号配置有 912 种重复；`etfs` 有 1,767 种配置，其中 424 种重复；`crypto_perps_funding` 有 2,109 种配置，其中 273 种重复。有一对配置的规格仅在 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding` 上不同，而这两者都是由 schema 显式化的隐式默认值。

该规则有意采用足以修复问题的最小范围。本测试固定验证其两个方面：仅 `backtest_hash` 不同的行会被移除；调用方可见的其他任何列只要不同，该行就会保留。
"""

from __future__ import annotations

import polars as pl

from case_studies.utils.backtest_explorer import _drop_rows_a_reader_cannot_tell_apart


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


BASE = {
    "backtest_hash": "aaaa",
    "prediction_hash": "p1",
    "source": "gbm/leaves_31_huber",
    "sharpe": 3.5829,
    "top_k": 20,
}


def test_a_re_keyed_identity_collapses_to_one_row() -> None:
    df = _frame([BASE, {**BASE, "backtest_hash": "bbbb"}])
    out = _drop_rows_a_reader_cannot_tell_apart(df)
    assert out.height == 1
    assert out["backtest_hash"].to_list() == ["aaaa"], "the first row under the query order wins"


def test_a_row_differing_anywhere_visible_is_kept() -> None:
    """负向对照。若没有此项检查，规则即使把所有行都合并，也仍可能通过。"""
    cases = [
        ("sharpe", 3.5828),
        ("top_k", 50),
        ("source", "gbm/leaves_31_mae"),
        ("prediction_hash", "p2"),
    ]
    for column, other in cases:
        df = _frame([BASE, {**BASE, "backtest_hash": "bbbb", column: other}])
        out = _drop_rows_a_reader_cannot_tell_apart(df)
        assert out.height == 2, f"rows differing in {column} are two results"


def test_a_float_difference_below_display_precision_is_still_a_difference() -> None:
    """实测配对中有四组只在小数点后第六位之后才一致，因此不会被合并。

    规则根据数值判断，而非根据显示结果判断，因此即使两行在表格中显示相同，仍会计为两行。这种处理方向更保守：只要数值不同，此函数就不会删除其中一行。
    """
    df = _frame([BASE, {**BASE, "backtest_hash": "bbbb", "sharpe": 3.5829000001}])
    assert _drop_rows_a_reader_cannot_tell_apart(df).height == 2


def test_nulls_compare_equal_so_a_re_keyed_row_with_missing_metrics_collapses() -> None:
    row = {**BASE, "sharpe": None}
    df = _frame([row, {**row, "backtest_hash": "bbbb"}])
    assert _drop_rows_a_reader_cannot_tell_apart(df).height == 1


def test_order_is_preserved() -> None:
    rows = [
        {**BASE, "backtest_hash": "aaaa", "sharpe": 3.6},
        {**BASE, "backtest_hash": "bbbb", "sharpe": 3.6},
        {**BASE, "backtest_hash": "cccc", "sharpe": 3.4},
    ]
    out = _drop_rows_a_reader_cannot_tell_apart(_frame(rows))
    assert out["sharpe"].to_list() == [3.6, 3.4]
    assert out["backtest_hash"].to_list() == ["aaaa", "cccc"]
