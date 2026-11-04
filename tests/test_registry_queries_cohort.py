"""case_studies/utils/registry/queries.py 中 cohort_metrics 覆盖逻辑的测试。

固定验证 ``load_backtest_metrics`` 的三项行为：

1. 对于模型族的 leader 行，``cohort_metrics`` 中的 ER 值会覆盖旧的 ``dsr``、
   ``dsr_pvalue``、``expected_max_sharpe`` 和 ``min_trl_periods`` 列；非 leader 行仍返回
   NULL（Phase-H 之后已删除旧 backtest_metrics 列）。
2. 迁移前的回退逻辑：注册表中没有 ``cohort_metrics`` 表时，返回原始 ``backtest_metrics`` 行，
   并为覆盖列填入空值占位。通过探测 ``sqlite_master``（``_table_exists``）来判断是否回退，
   因此只在需要时处理这一狭窄情形。
3. 防范重复 leader_hash：若两个模型族批次意外共享 leader_hash，联接会保留第一行并发出警告，
   不会展开多行并悄然改变行数。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest


def _bootstrap_registry(db_path: Path, *, with_cohort_metrics: bool = True) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        # 最小化的 backtest_metrics schema：仅包含覆盖逻辑所需列、backtest_hash 和一个透传列。
        conn.execute(
            """
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY,
                sharpe REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO backtest_metrics(backtest_hash, sharpe) VALUES (?, ?)",
            [("hash_leader", 1.2), ("hash_other", 0.6)],
        )
        if with_cohort_metrics:
            conn.execute(
                """
                CREATE TABLE cohort_metrics (
                    cohort_type TEXT NOT NULL,
                    stage TEXT,
                    label TEXT NOT NULL,
                    family TEXT,
                    leader_hash TEXT NOT NULL,
                    k_variants INTEGER,
                    dsr_er REAL,
                    dsr_er_pvalue REAL,
                    expected_max_sharpe_er REAL,
                    min_trl_periods_er REAL,
                    leader_min_trl REAL,
                    pbo REAL,
                    pbo_n_combinations REAL,
                    pbo_median_oos_rank REAL,
                    pbo_mean_degradation REAL,
                    pbo_n_folds REAL,
                    reality_check_pvalue REAL,
                    reality_check_statistic REAL,
                    reality_check_k REAL
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


def _seed_cohort_row(
    db_path: Path,
    *,
    leader_hash: str,
    stage: str = "signal",
    label: str = "fwd_ret_21d",
    family: str = "linear",
    dsr_er: float = 0.85,
    dsr_er_pvalue: float = 0.02,
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO cohort_metrics(
                cohort_type, stage, label, family, leader_hash, k_variants,
                dsr_er, dsr_er_pvalue, expected_max_sharpe_er, min_trl_periods_er,
                leader_min_trl, pbo, pbo_n_combinations, pbo_median_oos_rank,
                pbo_mean_degradation, pbo_n_folds, reality_check_pvalue,
                reality_check_statistic, reality_check_k
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "family",
                stage,
                label,
                family,
                leader_hash,
                30,
                dsr_er,
                dsr_er_pvalue,
                1.5,
                40.0,
                40.0,
                0.18,
                20.0,
                3.5,
                0.1,
                6.0,
                0.04,
                0.7,
                30.0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def registry_with_cohort(tmp_path: Path) -> Path:
    case_dir = tmp_path / "case_x"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=True)
    _seed_cohort_row(db_path, leader_hash="hash_leader")
    return case_dir


@pytest.fixture
def registry_without_cohort(tmp_path: Path) -> Path:
    case_dir = tmp_path / "case_y"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=False)
    return case_dir


def test_cohort_override_applies_to_leader_and_skips_non_leader(
    registry_with_cohort: Path,
) -> None:
    from case_studies.utils.registry.queries import load_backtest_metrics

    df = load_backtest_metrics("case_x", case_dir=registry_with_cohort)
    assert df.height == 2  # 保留原行数

    leader = df.filter(pl.col("backtest_hash") == "hash_leader")
    other = df.filter(pl.col("backtest_hash") == "hash_other")

    assert leader["dsr"].item() == pytest.approx(0.85)
    assert leader["dsr_pvalue"].item() == pytest.approx(0.02)
    assert leader["k_variants"].item() == 30
    assert leader["pbo"].item() == pytest.approx(0.18)
    # 非 leader 行的覆盖列应为空值。
    assert other["dsr"].item() is None
    assert other["pbo"].item() is None


def test_missing_cohort_table_returns_raw_rows_with_null_overrides(
    registry_without_cohort: Path,
) -> None:
    from case_studies.utils.registry.queries import load_backtest_metrics

    df = load_backtest_metrics("case_y", case_dir=registry_without_cohort)
    assert df.height == 2
    assert {"dsr", "pbo", "reality_check_pvalue"}.issubset(df.columns)
    # cohort_metrics 表不存在时，所有覆盖列都应为空值。
    assert df["dsr"].is_null().all()
    assert df["pbo"].is_null().all()


def test_duplicate_leader_hash_keeps_row_cardinality_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """两个模型族批次共享 leader_hash 时，不得展开为多行。"""
    import logging

    from case_studies.utils.registry.queries import load_backtest_metrics

    case_dir = tmp_path / "case_z"
    db_path = case_dir / "run_log" / "registry.db"
    _bootstrap_registry(db_path, with_cohort_metrics=True)
    _seed_cohort_row(db_path, leader_hash="hash_leader", family="linear", dsr_er=0.85)
    _seed_cohort_row(db_path, leader_hash="hash_leader", family="gbm", dsr_er=0.99)

    with caplog.at_level(logging.WARNING, logger="case_studies.utils.registry.queries"):
        df = load_backtest_metrics("case_z", case_dir=case_dir)
    # 保留原行数；联接未展开出重复行。
    assert df.height == 2
    assert any("duplicate family-cohort leader_hash" in r.message for r in caplog.records)
