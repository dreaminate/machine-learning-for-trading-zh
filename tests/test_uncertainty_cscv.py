"""测试 ``case_studies/utils/uncertainty.py`` 的 CSCV 分区与 PBO 冒烟路径。

覆盖 P2.5 新增的两部分：

1. ``_cscv_split_pairs``：当 ``n_folds`` 为 2、3、4 时，检查 IS/OOS 分区形状与
   平衡关系，包括折数为奇数时的非对称情况。
2. 向 ``compute_cohort_metrics`` 传入 ``fold_returns_by_hash`` 做端到端检查，确认
   ``pbo``、``pbo_median_oos_rank`` 与 ``pbo_mean_degradation`` 均有值，即
   ``compute_pbo`` 字段名和分区连接保持正确。
"""

from __future__ import annotations

from math import comb

import numpy as np
import polars as pl
import pytest


@pytest.mark.parametrize(
    "n_folds, is_half, oos_half",
    [
        (2, 1, 1),  # 平衡分区
        (3, 1, 2),  # 非对称分区，多出的一折分给 OOS
        (4, 2, 2),  # 平衡分区
    ],
)
def test_cscv_split_pairs_partition_shape(n_folds: int, is_half: int, oos_half: int) -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    rng = np.random.default_rng(0)
    k_variants = 5
    fold_sharpes = rng.normal(size=(n_folds, k_variants))

    is_perf, oos_perf = _cscv_split_pairs(fold_sharpes)

    expected_n = comb(n_folds, n_folds // 2)
    assert is_perf.shape == (expected_n, k_variants)
    assert oos_perf.shape == (expected_n, k_variants)

    # 每一行都必须分别是原矩阵中 ``is_half`` 个 IS 折和 ``oos_half`` 个 OOS 折的
    # 均值；通过重建底层总和进行验证。
    for row_is, row_oos in zip(is_perf, oos_perf, strict=True):
        # IS 均值 × is_half + OOS 均值 × oos_half == 全部折之和
        total = fold_sharpes.sum(axis=0)
        reconstructed = row_is * is_half + row_oos * oos_half
        np.testing.assert_allclose(reconstructed, total, atol=1e-12)


def test_cscv_split_pairs_single_fold_returns_empty() -> None:
    from case_studies.utils.uncertainty import _cscv_split_pairs

    is_perf, oos_perf = _cscv_split_pairs(np.array([[1.0, 2.0, 3.0]]))
    assert is_perf.shape == (0, 3)
    assert oos_perf.shape == (0, 3)


def test_compute_cohort_metrics_populates_pbo_with_fold_returns() -> None:
    """端到端冒烟检查：至少 2 个变体且至少 2 折时，传入
    ``fold_returns_by_hash`` 后，PBO 字段必须为非空。

    P2.5 之前的代码会调用 ``compute_pbo(fs, fs)``，并读取错误的 ``PBOResult``
    属性名；这两类问题都会在本测试中表现为 NULL。
    """
    from case_studies.utils.uncertainty import compute_cohort_metrics

    rng = np.random.default_rng(7)
    n_periods = 252
    timestamps = pl.datetime_range(
        start=pl.datetime(2020, 1, 1),
        end=pl.datetime(2020, 12, 31),
        interval="1d",
        eager=True,
    ).head(n_periods)

    def _make_frame(mu: float) -> pl.DataFrame:
        ret = rng.normal(loc=mu / 252, scale=0.01, size=n_periods)
        return pl.DataFrame({"timestamp": timestamps, "ret": ret})

    # 构造 3 个“变体”，键采用 32 位十六进制 hash 形式，可满足下游外键约定；
    # 本测试只要求字典键稳定。
    returns_by_hash = {f"{i:032x}": _make_frame(mu=mu) for i, mu in enumerate([0.05, 0.08, 0.12])}

    n_folds = 4
    fold_returns_by_hash = {
        h: rng.normal(loc=0.0, scale=1.0, size=n_folds) for h in returns_by_hash
    }

    out = compute_cohort_metrics(
        returns_by_hash,
        periods_per_year=252.0,
        fold_returns_by_hash=fold_returns_by_hash,
        rademacher_n_simulations=50,
        rademacher_seed=0,
    )

    assert out, "compute_cohort_metrics returned empty dict — alignment failed"
    assert out["leader_hash"] in returns_by_hash
    assert out["k_variants"] == 3

    # PBO 字段必须有值，这是历史缺陷的直接检查面
    assert out["pbo"] is not None
    assert 0.0 <= out["pbo"] <= 1.0
    assert out["pbo_n_combinations"] == float(comb(n_folds, n_folds // 2))
    assert out["pbo_median_oos_rank"] is not None
    assert out["pbo_mean_degradation"] is not None
    assert out["pbo_n_folds"] == float(n_folds)
