"""只有横截面可计分时，日期才计入 canonical 覆盖率。

该计数对应 ``ic_n_days``：即 ``cross_sectional_ic_series`` 返回系数的日期数；只有至少 ``min_obs`` 个实体同时具有有限预测值和有限实际收益时，
该函数才会为该日返回系数。如果只统计有行的日期，那么即使某个 prediction set 每天都有行，只是部分日期只有两个可用名称，也会被读作完整覆盖；
原始路径却会正确降低其覆盖率，``full_coverage_prediction_sql`` 会将这两个计数相互比较。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

import case_studies.utils.notebook_contracts as contracts
from case_studies.utils.notebook_contracts import IC_MIN_OBS, canonical_coverage_days

WINDOW = (dt.date(2020, 1, 1), dt.date(2020, 1, 31))


def _write(
    case_dir: Path,
    rows: list[dict],
    prediction_hash: str = "abc",
    prediction_col: str = "prediction",
    actual_col: str = "actual",
    entity_col: str = "symbol",
) -> None:
    out = case_dir / "run_log" / "predictions" / prediction_hash
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {
                "timestamp": r["timestamp"],
                entity_col: r["entity"],
                prediction_col: r["prediction"],
                actual_col: r["actual"],
            }
            for r in rows
        ]
    ).write_parquet(out / "predictions.parquet")


def _rows(day: int, n: int, prediction=None, actual=None) -> list[dict]:
    """横截面必须在名称之间有变化，因为秩相关需要这种差异。

    ``prediction`` 和 ``actual`` 会将每个名称对应的值覆盖为常数，测试就借此构造相关性未定义的情况。
    """
    return [
        {
            "timestamp": dt.datetime(2020, 1, day, 16, 0),
            "entity": f"S{i}",
            "prediction": float(i) if prediction is None else prediction,
            "actual": float(i) * 0.5 if actual is None else actual,
        }
        for i in range(n)
    ]


@pytest.fixture(autouse=True)
def _fixed_window(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(contracts, "canonical_window", None, raising=False)
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "canonical_window", lambda *a, **k: WINDOW)


def _count(case_dir: Path, **kwargs) -> int | None:
    return canonical_coverage_days("cs", "fwd_ret_5d", "validation", "abc", case_dir=case_dir)


def test_a_date_whose_cross_section_is_too_thin_does_not_count(tmp_path: Path) -> None:
    """2 日有三个名称。IC 序列不会为该日返回系数。"""
    rows = _rows(2, IC_MIN_OBS - 2) + _rows(3, 40) + _rows(6, 40)
    _write(tmp_path, rows)
    assert _count(tmp_path) == 2


def test_a_date_at_exactly_min_obs_counts(tmp_path: Path) -> None:
    """规则为 >= min_obs，因此刚好达到下限的日期会参与计分，而不会被丢弃。"""
    _write(tmp_path, _rows(2, IC_MIN_OBS) + _rows(3, 40))
    assert _count(tmp_path) == 2


def test_rows_present_but_unusable_do_not_make_a_date_scorable(tmp_path: Path) -> None:
    """2 日有四十行，且全部为 NaN。有数据行不等于可计分。"""
    rows = _rows(2, 40, prediction=float("nan")) + _rows(3, 40)
    _write(tmp_path, rows)
    assert _count(tmp_path) == 1


def test_an_infinite_prediction_is_not_a_value(tmp_path: Path) -> None:
    rows = _rows(2, 40, actual=float("inf")) + _rows(3, 40)
    _write(tmp_path, rows)
    assert _count(tmp_path) == 1


def test_a_repeated_entity_does_not_widen_the_cross_section(tmp_path: Path) -> None:
    """横截面由名称集合构成。四个名称各重复多次，仍然只算四个。"""
    duplicated = _rows(2, IC_MIN_OBS - 1) * 3
    _write(tmp_path, duplicated + _rows(3, 40))
    assert _count(tmp_path) == 1


def test_a_constant_cross_section_has_no_correlation_to_count(tmp_path: Path) -> None:
    """2 日有四十个名称，但每个名称的得分都相同，因此 Spearman 相关性未定义。

    仅按横截面宽度统计会把该日期计入，但 IC 序列会为该日期返回 null；因此，这两个计数恰好会相差这一天。
    """
    _write(tmp_path, _rows(2, 40, prediction=0.7) + _rows(3, 40))
    assert _count(tmp_path) == 1


def test_a_constant_realized_return_is_the_same_case(tmp_path: Path) -> None:
    _write(tmp_path, _rows(2, 40, actual=0.0) + _rows(3, 40))
    assert _count(tmp_path) == 1


def test_the_continuous_return_decides_a_classification_prediction_set(tmp_path: Path) -> None:
    """分类标签会同时保存类别目标以及用于评估的收益。

    `registry/store.py` 会将连续收益作为 `eval_actual` 与类别列一起写入。IC 是根据收益计算的，因此，如果某日的类别不同而收益相同，
    就不会产生系数；如果先解析 `actual`，则会把该日计入。
    """
    out = tmp_path / "run_log" / "predictions" / "abc"
    out.mkdir(parents=True)
    rows = _rows(2, 40) + _rows(3, 40)
    pl.DataFrame(
        {
            "timestamp": [r["timestamp"] for r in rows],
            "symbol": [r["entity"] for r in rows],
            "prediction": [r["prediction"] for r in rows],
            # 两个日期上的类别目标都有变化……
            "actual": [float(i % 2) for i in range(len(rows))],
            # ……但 IC 所依据的收益在 2 日保持不变。
            "eval_actual": [0.0 if r["timestamp"].day == 2 else r["actual"] for r in rows],
        }
    ).write_parquet(out / "predictions.parquet")

    assert _count(tmp_path) == 1


def test_dates_outside_the_window_are_excluded(tmp_path: Path) -> None:
    outside = [{**r, "timestamp": dt.datetime(2019, 12, 31, 16, 0)} for r in _rows(3, 40)]
    _write(tmp_path, _rows(3, 40) + outside)
    assert _count(tmp_path) == 1


def test_intraday_timestamps_collapse_to_one_decision_date(tmp_path: Path) -> None:
    """一个交易时段内的每一分钟都属于同一个日期。"""
    minutes = [
        {**r, "timestamp": dt.datetime(2020, 1, 3, 9, 30 + m)}
        for m in range(20)
        for r in _rows(3, 40)
    ]
    _write(tmp_path, minutes)
    assert _count(tmp_path) == 1


def test_the_eoa_column_names_resolve(tmp_path: Path) -> None:
    """预测数据的 schema 并不统一：eoa 使用 y_score / y_true。"""
    _write(tmp_path, _rows(3, 40), prediction_col="y_score", actual_col="y_true")
    assert _count(tmp_path) == 1


def test_the_cme_entity_column_resolves(tmp_path: Path) -> None:
    """cme_futures 使用 product 作为键，因此只按 symbol 查找会重复计数行。"""
    _write(tmp_path, _rows(3, IC_MIN_OBS - 1) * 3, entity_col="product")
    assert _count(tmp_path) == 0


def test_an_unrecognised_schema_is_cannot_evaluate_not_zero(tmp_path: Path) -> None:
    """调用方需要区分 None 和 0；无法读取的 schema 不能被误判为空。"""
    out = tmp_path / "run_log" / "predictions" / "abc"
    out.mkdir(parents=True)
    pl.DataFrame({"timestamp": [dt.datetime(2020, 1, 3)], "mystery": [1.0]}).write_parquet(
        out / "predictions.parquet"
    )
    assert _count(tmp_path) is None


def test_a_missing_parquet_is_cannot_evaluate(tmp_path: Path) -> None:
    assert _count(tmp_path) is None
