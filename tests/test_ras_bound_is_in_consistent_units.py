"""候选组 RAS 下界必须统一使用标准化后的单期单位计算，最后再年化。

Paleologo 下界针对已缩放至单位方差的收益，从单期 Sharpe 中扣除单期惩罚。若传入年化 Sharpe，却用原始收益测量复杂度，观测 Sharpe 会被放大每年期数的平方根倍，而数据窥探惩罚会按收益波动率被缩小。这种下界可能让没有预测能力的策略通过。
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.stats import rademacher_complexity, ras_sharpe_adjustment

from case_studies.utils.uncertainty import compute_cohort_metrics

PERIODS = 252


def _cohort(returns: np.ndarray) -> dict[str, pl.DataFrame]:
    days = [date(2000, 1, 1) + timedelta(days=i) for i in range(returns.shape[0])]
    return {
        f"{i:012x}": pl.DataFrame({"timestamp": days, "ret": returns[:, i]})
        for i in range(returns.shape[1])
    }


def _cohort_ras(returns: np.ndarray) -> dict:
    return compute_cohort_metrics(
        _cohort(returns), periods_per_year=PERIODS, rademacher_n_simulations=500
    )


def test_zero_skill_leader_gets_no_positive_bound():
    """一百个真实 Sharpe 均为零的策略中，选中策略的下界不应为正。"""
    positives = 0
    for seed in range(10):
        returns = np.random.default_rng(seed).normal(0.0, 0.01, (PERIODS, 100))
        positives += _cohort_ras(returns)["ras_leader"] > 0
    assert positives == 0


def test_stored_bound_is_the_annualized_per_period_bound():
    """存储的下界应等于在单期单位下手算的下界乘以 sqrt(P)。"""
    rng = np.random.default_rng(3)
    returns = rng.normal(0.002, 0.01, (PERIODS, 5)) + rng.normal(0, 0.01, (PERIODS, 1))
    metrics = _cohort_ras(returns)

    standardized = returns / returns.std(axis=0, ddof=1)
    complexity = rademacher_complexity(standardized, n_simulations=500, random_state=0)
    bound = ras_sharpe_adjustment(standardized.mean(axis=0), complexity, PERIODS, 5)
    leader = int(metrics["leader_hash"], 16)

    np.testing.assert_allclose(metrics["ras_complexity"], complexity)
    np.testing.assert_allclose(metrics["ras_leader"], bound[leader] * np.sqrt(PERIODS))


def test_strong_leader_keeps_a_positive_bound():
    """对照：若十年中单期 Sharpe 达 0.8，应能通过下界检验。"""
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0, 0.01, (10 * PERIODS, 20))
    returns[:, 7] += 0.008
    metrics = _cohort_ras(returns)
    assert metrics["leader_hash"] == f"{7:012x}"
    assert metrics["ras_leader"] > 0
