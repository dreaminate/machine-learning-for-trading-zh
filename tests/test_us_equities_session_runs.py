"""美国股票特征按交易时段计数，而同一标的的行未必对应连续时段。

该档案没有证券标识符；交易所重新分配代码后，经过数月或数年间隔，新的证券仍会使用同一代码（WPP、ENTR）。此时仅按代码偏移会得到一项跨越两家公司的“单日”收益。`03_financial_features` 和 `04_model_based_features` 中所有按标的执行的偏移和窗口，都会同时依据交易时段计数器上的标的与其 `contiguous_run` 计算。本测试在该档案上核验：按这种方式构造的单时段收益等于从前一交易时段连接而来的收益，而仅按标的构造则不满足这一点。
"""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from case_studies.utils.feature_engineering import contiguous_run

WINDOW = 252


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    from ml4t.diagnostic.splitters.calendar import TradingCalendar

    from data import load_us_equities

    try:
        raw = load_us_equities(start_date="1990-01-01", end_date="2018-03-31")
    except Exception as exc:  # licensed data, absent from most checkouts
        pytest.skip(f"no US equities archive: {exc}")
    raw = raw.select("symbol", pl.col("timestamp").cast(pl.Date), "adj_close")
    dates = raw.select("timestamp").unique().sort("timestamp")
    settling = pl.Series(
        TradingCalendar("NYSE")
        .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
        .to_numpy()
    ).cast(pl.Date)
    sessions = (
        dates.filter(settling == pl.col("timestamp"))
        .with_row_index("session")
        .with_columns(pl.col("session").cast(pl.Int64))
    )
    return (
        raw.join(sessions, on="timestamp")
        .with_columns(contiguous_run("session", "symbol").alias("_run"))
        .sort("symbol", "timestamp")
    )


def _has_gaps(panel: pl.DataFrame) -> None:
    if panel.select("symbol", "_run").n_unique() == panel["symbol"].n_unique():
        pytest.skip("no symbol in this extract misses a session")


def test_one_session_returns_are_one_session_apart(panel: pl.DataFrame) -> None:
    _has_gaps(panel)
    previous = panel.select(
        "symbol", (pl.col("session") + 1).alias("session"), pl.col("adj_close").alias("_prev")
    )
    expected = panel.join(previous, on=["symbol", "session"], how="left").select(
        "symbol", "timestamp", (pl.col("adj_close") / pl.col("_prev") - 1).alias("expected")
    )

    def disagreements(over: list[str]) -> int:
        got = panel.select(
            "symbol",
            "timestamp",
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over(over) - 1).alias("got"),
        ).join(expected, on=["symbol", "timestamp"], validate="1:1")
        return got.filter(
            ~pl.col("got").eq_missing(pl.col("expected"))
            & ~((pl.col("got") - pl.col("expected")).abs() < 1e-12).fill_null(False)
        ).height

    assert disagreements(["symbol"]) > 0, "no symbol's rows skip a session any more"
    assert disagreements(["symbol", "_run"]) == 0


def test_a_year_window_over_the_run_spans_a_year_of_sessions(panel: pl.DataFrame) -> None:
    _has_gaps(panel)

    def spans(over: list[str]) -> pl.Series:
        first = pl.col("session").shift(WINDOW - 1).over(over)
        return panel.select((pl.col("session") - first + 1).alias("s"))["s"].drop_nulls()

    assert (spans(["symbol"]) > WINDOW).any()
    assert (spans(["symbol", "_run"]) == WINDOW).all()
