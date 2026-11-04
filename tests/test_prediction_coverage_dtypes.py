"""表示同一时刻的 `Date` 和 `Datetime` 必须作为 coverage key 判定相等。

`_canonical_key_frame` 曾将除 `fold_id` 以外的所有 key 列直接转换为 `String`，保留的是 dtype 的文本表示，而不是时刻本身：
`2016-01-29` 与 `2016-01-29 00:00:00.000` 无法匹配。因此，注册表数据帧与另一加载器生成的数据帧相遇时，
所有预期行都会被报告为缺失，所有实际行都会被报告为额外行。

两个方向都出现 100% 不匹配，就是这一问题的特征。它看起来像数据问题，因此值得固定测试：促使读者检查数据的数字，
完全由 dtype 造成。
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from case_studies.utils.registry.completeness import evaluate_prediction_coverage

DAYS = [dt.date(2016, 1, 29), dt.date(2016, 2, 1), dt.date(2016, 2, 2)]


def _keys(timestamps: pl.Series) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "MSFT"],
            "timestamp": timestamps,
            "fold_id": [0, 0, 1],
        }
    )


def _dates() -> pl.Series:
    return pl.Series("timestamp", DAYS, dtype=pl.Date)


def _datetimes(unit: str) -> pl.Series:
    return pl.Series(
        "timestamp", [dt.datetime.combine(d, dt.time()) for d in DAYS], dtype=pl.Datetime(unit)
    )


def _predictions(timestamps: pl.Series) -> pl.DataFrame:
    return _keys(timestamps).with_columns(y_score=pl.Series([0.1, 0.2, 0.3]))


def test_a_date_expectation_matches_millisecond_datetime_predictions() -> None:
    coverage = evaluate_prediction_coverage(_keys(_dates()), _predictions(_datetimes("ms")))

    assert coverage.n_missing == 0
    assert coverage.n_extra == 0


def test_the_two_datetime_units_of_one_instant_also_match() -> None:
    coverage = evaluate_prediction_coverage(_keys(_datetimes("us")), _predictions(_datetimes("ns")))

    assert coverage.n_missing == 0
    assert coverage.n_extra == 0


def test_a_genuinely_different_day_is_still_reported() -> None:
    """规范化不能让所有内容都匹配。"""
    shifted = pl.Series("timestamp", [d + dt.timedelta(days=7) for d in DAYS], dtype=pl.Date)

    coverage = evaluate_prediction_coverage(_keys(_dates()), _predictions(shifted))

    assert coverage.n_missing == 3
    assert coverage.n_extra == 3
