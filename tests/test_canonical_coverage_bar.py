"""canonical 资格门槛必须基于所有预测，而不能只基于某个阶段。

`full_coverage_prediction_sql` 会计算 `MAX(ic_n_days)`，并将其应用于所有 `(split, family, label)` 组合，
不受 stage 限制。canonical 路径替换了该比较，因此必须保持相同的门槛：若先筛选到正在解析的 stage 再计算最大值，
那么只要该模型族的完整覆盖预测从未在该 stage 回测过，门槛就会降低，覆盖不完整的预测也会因此符合条件。
"""

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.registry import queries

COVERAGE = {"full": 500, "short": 480}


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """一个模型族包含两个预测：只有覆盖较短的那个关联了回测。"""
    run_log = tmp_path / "run_log"
    run_log.mkdir(parents=True)
    db = sqlite3.connect(run_log / "registry.db")
    db.executescript("""
        CREATE TABLE training_runs (
            training_hash TEXT PRIMARY KEY, family TEXT, label TEXT, config_name TEXT
        );
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
        );
        CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
        CREATE TABLE prediction_metrics (prediction_hash TEXT PRIMARY KEY);
    """)
    db.execute("INSERT INTO training_runs VALUES ('T1', 'gbm', 'fwd_ret_5d', 'leaves_7')")
    db.executemany(
        "INSERT INTO prediction_sets VALUES (?, 'T1', 'validation')",
        [("full",), ("short",)],
    )
    db.executemany(
        "INSERT INTO prediction_metrics VALUES (?)",
        [("full",), ("short",)],
    )
    db.commit()
    db.close()

    monkeypatch.setattr(
        queries,
        "canonical_coverage_days",
        lambda cs, label, split, prediction_hash, cdir: COVERAGE.get(prediction_hash),
    )
    return tmp_path


def test_the_bar_is_the_family_best_across_every_prediction(case_dir: Path) -> None:
    bar = queries._canonical_family_coverage_bar("fixture", "fwd_ret_5d", "validation", case_dir)

    assert bar == {"gbm": 500}, (
        "the bar must be the full-coverage prediction's 500 even though only the "
        "480-day one has a backtest at the stage being resolved"
    )


def test_the_bar_is_scoped_to_an_explicit_population(case_dir: Path) -> None:
    bar = queries._canonical_family_coverage_bar(
        "fixture",
        "fwd_ret_5d",
        "validation",
        case_dir,
        prediction_hashes={"short"},
    )

    assert bar == {"gbm": 480}


def test_a_prediction_that_cannot_be_evaluated_does_not_set_the_bar(
    case_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`canonical_coverage_days` 会在结果为 "cannot evaluate" 时返回 None；这既不能被视为零覆盖率，也不能作为该模型族的最大值。"""
    monkeypatch.setattr(
        queries,
        "canonical_coverage_days",
        lambda cs, label, split, prediction_hash, cdir: None if prediction_hash == "full" else 480,
    )

    bar = queries._canonical_family_coverage_bar("fixture", "fwd_ret_5d", "validation", case_dir)

    assert bar == {"gbm": 480}


def test_a_prediction_without_metrics_does_not_set_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指标尚未计算完成时就提交的 prediction_set 不得设定模型族门槛——full_coverage_prediction_sql 在原始路径上要求存在 prediction_metrics 行（它会连接 pm），canonical 门槛也必须如此。"""
    run_log = tmp_path / "run_log"
    run_log.mkdir(parents=True)
    db = sqlite3.connect(run_log / "registry.db")
    db.executescript("""
        CREATE TABLE training_runs (
            training_hash TEXT PRIMARY KEY, family TEXT, label TEXT, config_name TEXT
        );
        CREATE TABLE prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
        );
        CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
        CREATE TABLE prediction_metrics (prediction_hash TEXT PRIMARY KEY);
    """)
    db.execute("INSERT INTO training_runs VALUES ('T1', 'gbm', 'fwd_ret_5d', 'leaves_7')")
    db.executemany(
        "INSERT INTO prediction_sets VALUES (?, 'T1', 'validation')",
        [("full",), ("short",)],
    )
    # 只有 'short' 有 prediction_metrics 行；'full' 没有指标。
    db.execute("INSERT INTO prediction_metrics VALUES ('short')")
    db.commit()
    db.close()

    monkeypatch.setattr(
        queries,
        "canonical_coverage_days",
        lambda cs, label, split, prediction_hash, cdir: COVERAGE.get(prediction_hash),
    )

    bar = queries._canonical_family_coverage_bar("fixture", "fwd_ret_5d", "validation", tmp_path)

    assert bar == {"gbm": 480}, (
        "the metricless 'full' prediction (coverage 500) must not set the bar - "
        "only 'short' (coverage 480, has a prediction_metrics row) is eligible"
    )


def test_an_empty_universe_yields_no_bar(tmp_path: Path) -> None:
    (tmp_path / "run_log").mkdir()

    assert queries._canonical_family_coverage_bar("fixture", "l", "validation", tmp_path) == {}


def test_intraday_timestamps_count_one_decision_date_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """分钟 bar 案例研究的 `timestamp` 是 Datetime；若在转换为 Date 之前去重，每根 bar 都会被当作独立的决策日期，
    其计数也就无法与它所代表的日频 `ic_n_days` 相比较。

    frame 中包含已实现收益和实体列，因为这里统计的是*可计分*日期；只有当至少 `min_obs` 个实体同时具有有限预测值和有限收益值，
    且这些值在横截面上存在变化时，该日期才可计分——任一侧为常数时都无法计算秩相关。
    每根 bar 有八个名称，且各自取值不同，因此每个日期都超过最低数量要求，并能得到有定义的系数；
    所以本测试只测量去重行为。
    """
    import datetime as dt

    import polars as pl

    from case_studies.utils import cv_window, notebook_contracts

    pred_dir = tmp_path / "run_log" / "predictions" / "H"
    pred_dir.mkdir(parents=True)
    bars = [dt.datetime(2020, 1, day, hour) for day in (6, 7, 8) for hour in (9, 10, 11, 12)]
    rows = [(bar, f"S{i}") for bar in bars for i in range(8)]
    pl.DataFrame(
        {
            "timestamp": [t for t, _ in rows],
            "symbol": [s for _, s in rows],
            "prediction": [float(s[1:]) for _, s in rows],
            "actual": [float(s[1:]) * 0.5 for _, s in rows],
        }
    ).write_parquet(pred_dir / "predictions.parquet")
    monkeypatch.setattr(
        cv_window,
        "canonical_window",
        lambda cs, label, split: (dt.date(2020, 1, 6), dt.date(2020, 1, 8)),
    )

    days = notebook_contracts.canonical_coverage_days(
        "fixture", "label", "validation", "H", tmp_path
    )

    assert days == 3, f"three calendar days across twelve bars, got {days}"
