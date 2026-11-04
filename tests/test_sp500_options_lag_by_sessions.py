"""`90_ic_diagnostic` 中的 feature lag 按交易时段计数，而非按行计数。

期权 panel 对每个 symbol 都是稀疏的：只有其所选合约有报价的交易时段才会有一行；lag sweep 读取的 validation window 之间还隔着训练区间。
因此，按 symbol 的行做 shift 会回到上一行；只有当该合约在两者之间的每个交易时段都有报价时，这一行才恰好对应 `lag` 个交易时段之前。
图中的坐标轴单位是交易时段，因此滞后值必须来自正好这么多个交易时段之前，否则应为缺失。
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from case_studies.sp500_options._ic_diagnostics import lagged_by_sessions
from case_studies.utils.coverage import absent_calendar_sessions
from utils.paths import get_case_study_dir

SESSIONS = pl.Series("timestamp", [date(2024, 1, 1) + timedelta(days=d) for d in range(10)])


def _panel() -> pl.DataFrame:
    # "A" 每个交易时段都有报价；"B" 跳过第 2-4 个时段，因此它的第 5 行紧跟在第 1 行之后。
    a = [("A", SESSIONS[i], float(i)) for i in range(10)]
    b = [("B", SESSIONS[i], 100.0 + i) for i in (0, 1, 5, 6, 7, 8, 9)]
    return pl.DataFrame(a + b, schema=["symbol", "timestamp", "x"], orient="row")


def _value(frame: pl.DataFrame, symbol: str, session: int) -> float | None:
    return frame.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == SESSIONS[session]))[
        "lagged"
    ].item()


def test_a_complete_series_is_lagged_by_its_rows() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 2, alias="lagged", sessions=SESSIONS)
    assert _value(lagged, "A", 5) == 3.0
    assert _value(lagged, "A", 1) is None


def test_a_lag_reaching_into_a_gap_is_missing_not_the_row_before_it() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 1, alias="lagged", sessions=SESSIONS)
    # B 的第 5 行紧跟在第 1 行之后，但 B 在第 4 个交易时段没有报价。
    assert _value(lagged, "B", 5) is None
    assert _value(lagged, "B", 6) == 105.0


def test_a_lag_spanning_a_gap_reads_the_session_that_many_back() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 5, alias="lagged", sessions=SESSIONS)
    # 第 6 个交易时段之前五个时段是第 1 个时段，B 在此有报价：对应往前数两行，而不是五行。
    assert _value(lagged, "B", 6) == 101.0
    assert _value(lagged, "B", 7) is None


def test_the_input_rows_are_kept_one_for_one() -> None:
    panel = _panel()
    lagged = lagged_by_sessions(panel, "x", 3, alias="lagged", sessions=SESSIONS)
    assert lagged.height == panel.height
    assert (
        lagged.select("symbol", "timestamp", "x")
        .sort("symbol", "timestamp")
        .equals(panel.sort("symbol", "timestamp"))
    )


def _feature_artifact() -> Path | None:
    """优先使用当前 checkout 自带的 artifact，否则使用维护者的 artifact store。"""
    relative = Path("features") / "financial.parquet"
    for root in (
        get_case_study_dir("sp500_options", create=False),
        Path(os.environ.get("ML4T_ARTIFACT_ROOT", Path.home() / "Dropbox/ml4t/case-studies"))
        / "sp500_options",
    ):
        if (root / relative).exists():
            return root / relative
    return None


def test_real_options_panel_lags_land_exactly_that_many_sessions_back() -> None:
    path = _feature_artifact()
    if path is None:
        pytest.skip("no sp500_options feature artifact")
    panel = (
        pl.read_parquet(path, columns=["symbol", "timestamp"])
        .unique(["symbol", "timestamp"])
        .with_columns(pl.col("timestamp").alias("source"))
    )
    sessions = panel["timestamp"].unique().sort()
    # session grid 使用 panel 自身日期，因此必须对应交易所的交易日。
    assert absent_calendar_sessions(sessions.to_list(), calendar="NYSE") == []
    number = sessions.to_frame().with_row_index("n")
    for lag in (5, 63):
        lagged = (
            lagged_by_sessions(panel, "source", lag, alias="lagged", sessions=sessions)
            .drop_nulls("lagged")
            .join(number, on="timestamp")
            .join(number.rename({"timestamp": "lagged", "n": "n_lagged"}), on="lagged")
        )
        assert lagged.height > 0
        off = lagged.filter(pl.col("n") - pl.col("n_lagged") != lag).height
        assert off == 0, f"lag {lag}: {off} of {lagged.height} values are not {lag} sessions back"
