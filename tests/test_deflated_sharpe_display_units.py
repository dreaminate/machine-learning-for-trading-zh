"""折减 Sharpe 应与被校正的 Sharpe 使用相同单位。

`cohort_metrics` 按 `ml4t-diagnostic` 的返回单位逐期存储折减 Sharpe 和预期最大 Sharpe，旁边的其他 Sharpe 值则是年化值。四个案例 Notebook 曾把原值并列，例如年化 Sharpe 为 2.42，预期最大值为 0.49，折减值为 -0.81，三者无法直接比较。只有单位一致，“Sharpe 减去预期最大值等于折减 Sharpe”的恒等式才成立。
"""

import datetime as dt
import sqlite3

import numpy as np
import polars as pl
import pytest

from case_studies.utils import notebook_render
from case_studies.utils.registry.store import _open_registry
from case_studies.utils.uncertainty import (
    annualize_per_period_sharpe_fields,
    compute_cohort_metrics,
)

PERIODS_PER_YEAR = 252
VARIANTS = ("raw", "mp", "er")


@pytest.fixture(scope="module")
def cohort() -> dict:
    """用二十个日频策略生成一条与流水线写入格式相同的候选组记录。"""
    rng = np.random.default_rng(0)
    timestamps = [dt.datetime(2020, 1, 1) + dt.timedelta(days=i) for i in range(500)]
    returns = {
        f"h{i:02d}": pl.DataFrame(
            {"timestamp": timestamps, "ret": rng.normal(0.0004 * (i % 3), 0.01, 500)}
        )
        for i in range(20)
    }
    return compute_cohort_metrics(returns, periods_per_year=PERIODS_PER_YEAR)


@pytest.mark.parametrize("variant", VARIANTS)
def test_annualized_deflation_is_on_the_leader_sharpe_scale(cohort, variant):
    """检查各单期字段都已年化。加密货币策略分析中的旧实现曾漏掉 MP 和 ER 的预期最大值。"""
    shown = annualize_per_period_sharpe_fields(cohort, PERIODS_PER_YEAR)

    assert shown["leader_sharpe"] - shown[f"expected_max_sharpe_{variant}"] == pytest.approx(
        shown[f"dsr_{variant}"], abs=1e-9
    )
    assert shown[f"dsr_{variant}_pvalue"] == cohort[f"dsr_{variant}_pvalue"]


def _seed_leader(db_path, cohort: dict) -> None:
    at = "2026-12-01T00:00:00Z"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO training_runs (training_hash, family, config_name, label, created_at) "
            "VALUES ('t1', 'gbm', 'default', 'fwd_ret_1d', ?)",
            (at,),
        )
        db.execute(
            "INSERT INTO prediction_sets (prediction_hash, training_hash, split, created_at) "
            "VALUES ('p1', 't1', 'validation', ?)",
            (at,),
        )
        db.execute(
            "INSERT INTO prediction_metrics (prediction_hash, ic_mean, ic_n_days, computed_at) "
            "VALUES ('p1', 0.02, 500, ?)",
            (at,),
        )
        db.execute(
            "INSERT INTO backtest_runs (backtest_hash, prediction_hash, stage, created_at) "
            "VALUES ('b1', 'p1', 'signal', ?)",
            (at,),
        )
        db.execute(
            "INSERT INTO backtest_metrics (backtest_hash, sharpe, computed_at) VALUES ('b1', ?, ?)",
            (cohort["leader_sharpe"], at),
        )
        db.execute(
            "INSERT INTO cohort_metrics (cohort_type, stage, label, family, leader_hash, "
            "k_variants, periods_per_year, computed_at, leader_sharpe, dsr_er, dsr_er_pvalue, "
            "expected_max_sharpe_er, dsr_mp, dsr_raw) "
            "VALUES ('family', 'signal', 'fwd_ret_1d', 'gbm', 'b1', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                cohort["k_variants"],
                PERIODS_PER_YEAR,
                at,
                cohort["leader_sharpe"],
                cohort["dsr_er"],
                cohort["dsr_er_pvalue"],
                cohort["expected_max_sharpe_er"],
                cohort["dsr_mp"],
                cohort["dsr_raw"],
            ),
        )


def test_selection_adjusted_leader_table_returns_deflation_on_the_sharpe_scale(
    tmp_path, monkeypatch, cohort
):
    """若读取器将原始单期值与年化 Sharpe 并列返回，测试应失败。"""
    _open_registry(tmp_path).close()
    db_path = tmp_path / "run_log" / "registry.db"
    _seed_leader(db_path, cohort)
    monkeypatch.setattr(notebook_render, "registry_path", lambda _case_study: db_path)

    leader = notebook_render.selection_adjusted_leader_table("etfs", stage="signal").row(
        0, named=True
    )
    shown = annualize_per_period_sharpe_fields(cohort, PERIODS_PER_YEAR)

    assert leader["sharpe"] - leader["expected_max_sharpe"] == pytest.approx(
        leader["dsr"], abs=1e-9
    )
    assert leader["dsr_mp"] == pytest.approx(shown["dsr_mp"], abs=1e-9)
    assert leader["dsr_raw"] == pytest.approx(shown["dsr_raw"], abs=1e-9)
    assert leader["dsr_pvalue"] == cohort["dsr_er_pvalue"]
