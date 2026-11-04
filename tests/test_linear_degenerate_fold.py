"""线性模型的折可以产生哪些预测，以及哪些情况会使运行停止。

声明惩罚系数网格，就是为了扫描到模型有效区间以外的范围。在惩罚较强的一端，所有系数都会变为零，模型对每一行都预测其截距。这正是该网格应生成的结果，评分层也应记录此结果：如果某折没有横截面变化，就不会产生 IC；``n_folds`` 旁边的 ``n_folds_ic`` 会显示这一情况（``case_studies/utils/registry/metrics.py``）。

若在该折上中止拟合，当二元标签 ``fwd_dir_8h`` 的某个配置在第 0 折退化时，就会损失 28 个配置。非有限预测则属于另一类情况：这是没有结果可记录的数值故障，因此仍须停止运行。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from case_studies.utils.linear import _fold_predictions


class _Constant:
    """所有系数都已收缩至零的回归模型。"""

    def __init__(self, value: float = 0.25) -> None:
        self.value = value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value, dtype=np.float64)


class _NonFinite:
    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.linspace(0.0, 1.0, len(X))
        out[0] = np.nan
        return out


class _ConstantProba:
    """为每行分配相同类别概率的分类器。"""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(np.array([0.6, 0.4]), (len(X), 1))


@pytest.fixture
def fold() -> dict[str, np.ndarray | int]:
    return {"fold": 0, "X_val": np.arange(24, dtype=np.float64).reshape(8, 3)}


def _context(task_type: str = "regression", class_values: tuple[int, ...] = (0, 1)):
    return SimpleNamespace(task_type=task_type, class_values=class_values)


def test_constant_regression_predictions_are_returned(fold):
    """惩罚系数扫描中退化的一端是有效结果，而非失败。"""
    predictions = _fold_predictions(_Constant(), fold, _context())

    assert predictions.shape == (8,)
    assert np.all(predictions == 0.25)
    assert float(np.std(predictions)) == 0.0


def test_constant_classification_predictions_are_returned(fold):
    """这一点对经过概率重映射的分类预测同样成立；此前 fwd_dir_8h 正是在此处失败。"""
    predictions = _fold_predictions(_ConstantProba(), fold, _context("classification"))

    assert predictions.shape == (8,)
    assert float(np.std(predictions)) == 0.0
    # P(class=1) * 1 + P(class=0) * 0
    assert np.allclose(predictions, 0.4)


def test_non_finite_predictions_still_raise(fold):
    """NaN 没有可供下游记录的结果，因此会使运行停止。"""
    with pytest.raises(ValueError, match="non-finite"):
        _fold_predictions(_NonFinite(), fold, _context())


def test_varying_predictions_are_unchanged(fold):
    """常规路径不变：输入相同，输出也相同。"""

    class _Linear:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return X[:, 0] * 2.0

    predictions = _fold_predictions(_Linear(), fold, _context())

    assert np.allclose(predictions, fold["X_val"][:, 0] * 2.0)
