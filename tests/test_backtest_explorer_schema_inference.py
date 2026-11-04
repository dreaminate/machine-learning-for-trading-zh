"""registry 写入后新增指标，不得导致所有选择该指标的查询都失败。

`BacktestExplorer._query` 根据 `sqlite3.Row` 映射构建 frame。Polars 会根据前 `infer_schema_length` 行推断 schema，默认值为 100；因此，如果某列在较早行中始终为 NULL，后续才出现浮点数，它就会被推断为 `Null` 类型，之后无法接受浮点数。新指标总会呈现这种形态：`ruin` 随 #834 引入，此前记录的所有回测中该列都为 NULL。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.backtest_explorer import BacktestExplorer


def _registry_with_a_late_metric(path: Path, n_null_rows: int, n_valued_rows: int) -> None:
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE backtest_metrics (backtest_hash TEXT, sharpe REAL, ruin REAL)")
    db.executemany(
        "INSERT INTO backtest_metrics VALUES (?, ?, NULL)",
        [(f"h{i:04d}", 0.5) for i in range(n_null_rows)],
    )
    db.executemany(
        "INSERT INTO backtest_metrics VALUES (?, ?, ?)",
        [(f"h{n_null_rows + i:04d}", 0.5, 0.0) for i in range(n_valued_rows)],
    )
    db.commit()
    db.close()


@pytest.fixture
def explorer(tmp_path: Path) -> BacktestExplorer:
    case_dir = tmp_path / "run_log"
    case_dir.mkdir(parents=True)
    _registry_with_a_late_metric(case_dir / "registry.db", n_null_rows=180, n_valued_rows=18)
    instance = BacktestExplorer.__new__(BacktestExplorer)
    instance._db_path = case_dir / "registry.db"
    return instance


def test_a_metric_null_for_more_than_a_schema_window_still_reads(
    explorer: BacktestExplorer,
) -> None:
    """首个浮点数之前有 180 行 `ruin` 都是 NULL，这正是生产环境中 `etfs` 出问题的原因。"""
    frame = explorer._query("SELECT * FROM backtest_metrics")

    assert frame.height == 198
    assert frame.schema["ruin"] == pl.Float64
    assert frame.get_column("ruin").null_count() == 180
    assert frame.get_column("ruin").drop_nulls().to_list() == [0.0] * 18


def test_a_column_null_in_every_row_stays_readable(explorer: BacktestExplorer) -> None:
    """全为 NULL 的情况仍必须可读：目前尚无任何一行记录该指标，不应被视为错误。"""
    frame = explorer._query("SELECT backtest_hash, ruin FROM backtest_metrics LIMIT 180")

    assert frame.height == 180
    assert frame.get_column("ruin").null_count() == 180


def test_an_empty_result_is_an_empty_frame(explorer: BacktestExplorer) -> None:
    frame = explorer._query("SELECT * FROM backtest_metrics WHERE backtest_hash = 'absent'")

    assert frame.is_empty()
