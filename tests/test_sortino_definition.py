"""Sortino ratio 只有一个定义，因此区间应描述它旁边打印的那个数值。

`case_studies/utils/uncertainty.py` 曾使用三种 downside deviation：所有期间的 shortfall、仅负收益的均方根，以及相对于自身均值的标准差。
引擎写入 `backtest_metrics.sortino` 时使用第一种，而其 bootstrap 区间却按第二种计算。在 `us_firm_characteristics` 的 validation rank-1
结果中，99 个按月期间有 20 个为负；因此存储值 13.876 落在其自身 CI [4.22, 9.65] 之外，偏离幅度恰好对应两种定义之间的
sqrt(n / n_negative) 倍差异，§5 forest plot 也因此报错，而不是绘制一条长度为负的 bar。
"""

from __future__ import annotations

import numpy as np

from case_studies.utils.uncertainty import (
    _sample_stats,
    _sortino,
    compute_backtest_uncertainty,
)

# 均值为 0.006；shortfall (0, -0.01, 0, -0.02, 0) 的均方为 0.0001，因此 downside deviation 恰为 0.01，ratio 为 0.6 * sqrt(12)。
SERIES = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
SORTINO_AT_12 = 0.6 * np.sqrt(12.0)


def test_the_downside_deviation_averages_over_every_period() -> None:
    # 将两个负值平方的均值按 2 而非 5 计算会得到 1.31；本文件以前使用的正是这种做法，存储指标却从未与它一致。
    assert _sample_stats(SERIES, 12).sortino == float(SORTINO_AT_12)


def test_the_cohort_leader_uses_the_same_ratio() -> None:
    assert _sortino(SERIES, 12) == _sample_stats(SERIES, 12).sortino


def test_the_bootstrap_interval_contains_the_point_estimate() -> None:
    """直接陈述发生破坏的性质，而不是给出公式。

    一般来说，对某个序列重采样得到的 percentile interval 不一定包含全样本估计值；但若序列表现正常，且两者使用相同估计器，区间
    不应完全落在估计值的一侧。此前两侧使用不同 downside deviation，恰好造成了这种情况。
    """
    rng = np.random.default_rng(0)
    returns = rng.normal(0.004, 0.02, size=180)
    point = _sample_stats(returns, 12).sortino
    uncertainty = compute_backtest_uncertainty(returns, periods_per_year=12, n_boot=400, seed=1)

    assert uncertainty["sortino_ci95_lo"] <= point <= uncertainty["sortino_ci95_hi"]
    assert uncertainty["sharpe_ci95_lo"] <= _sample_stats(returns, 12).sharpe
