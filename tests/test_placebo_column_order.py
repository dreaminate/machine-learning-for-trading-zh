"""安慰剂总体不能受输入数据帧的列顺序影响。

`run_placebo_benchmark` 会通过 `rng.choice(n_symbols, ...)` 抽取列位置，因此随机投资组合持有哪些标的取决于 `daily_returns_wide` 的列顺序。调用方若通过 `pivot` 构建该数据帧，就会按首次出现顺序排列；这取决于所读取 parquet 的内容，而非任何代码。因此，即便随机种子相同，只要上游制品因行顺序变化而重新生成，策略所比较的分布也会悄然改变；固定种子会让结果看起来像是已固定的。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.factor_attribution import run_placebo_benchmark


def _universe(seed: int = 0, n_symbols: int = 12, n_days: int = 300):
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    # 每个标的的均值互不相同，因此标的集合不同的投资组合，其收益也不同；若各列相同，本测试就无法区分两种顺序。
    rets = pd.DataFrame(
        rng.standard_normal((n_days, n_symbols)) * 0.01 + np.linspace(-0.002, 0.002, n_symbols),
        index=dates,
        columns=symbols,
    )
    factors = pd.DataFrame(
        rng.standard_normal((n_days, 6)) * 0.005,
        index=dates,
        columns=["mkt_rf", "smb", "hml", "rmw", "cma", "mom"],
    )
    factors["rf"] = 0.0
    return rets, factors


def test_a_shuffled_column_order_gives_the_same_placebo_distribution() -> None:
    rets, factors = _universe()
    shuffled = rets[list(reversed(rets.columns))]

    a = run_placebo_benchmark(rets, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(shuffled, factors, n_sims=40, top_k=3, seed=42)

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])
    assert a["alpha_ann_std"] == pytest.approx(b["alpha_ann_std"])
    assert a["r_squared_mean"] == pytest.approx(b["r_squared_mean"])


def test_the_sorted_order_is_the_one_that_is_kept() -> None:
    """当前两个调用方都会传入已排序的列，因此修复不能改变它们的结果。

    调整顺序后必须与现有调用方的顺序一致，而不能采用第三种规范顺序；否则所有调用方的安慰剂图都会发生变化，尽管该缺陷原本并未影响它们。
    """
    rets, factors = _universe()
    assert list(rets.columns) == sorted(rets.columns)

    a = run_placebo_benchmark(rets, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(
        rets[list(reversed(rets.columns))], factors, n_sims=40, top_k=3, seed=42
    )

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])


def test_a_dropped_all_nan_column_does_not_shift_the_rest() -> None:
    """`dropna(axis=1, how='all')` 会在排序前执行，因此全空标的不能导致其他标的移位：它会从总体中移除，而不会被重命名成相邻标的。"""
    rets, factors = _universe()
    with_hole = rets.copy()
    with_hole["S05"] = np.nan

    a = run_placebo_benchmark(with_hole, factors, n_sims=40, top_k=3, seed=42)
    b = run_placebo_benchmark(
        with_hole[list(reversed(with_hole.columns))], factors, n_sims=40, top_k=3, seed=42
    )

    assert a["alpha_ann_mean"] == pytest.approx(b["alpha_ann_mean"])
