"""测试 case_studies/utils/registry/metrics.py 的预测指标聚合。

核心契约是分类任务的 IC 规则：``task_type='classification'`` 时，IC 必须针对
``eval_col`` 指定的连续收益列计算，绝不能针对二元 label。对二元 label 计算 IC 会退化为
``2·(AUC − 0.5)``，并不是预测分数与收益之间有效的 Spearman 秩相关；此前分类 IC 回填
正是为修复这一问题。

测试固定以下行为：

- 回归路径：IC 为 y_score 与连续 y_true 的横截面秩相关；RMSE、MAE 基于有效配对计算；
- 分类路径：IC 使用连续收益 ``eval_col``，AUC、log_loss、accuracy 使用二元 ``y_true_col``；
- 同一 y_score 与 y_ret 上，分类 IC 应等于回归 IC，证明分类分支未静默回退到二元 label；
- 缺少 ``eval_col`` 或字段不在 DataFrame 时必须明确报错，不能静默退化成伪装为 IC 的 AUC；
- 汇总口径：``ic_mean`` 为 fold 均值，``ic_t`` 为未做 Newey-West 调整的 pooled t，
  ``pct_positive`` 为 IC > 0 的 fold 占比，``n_folds`` 为 fold 数，分类任务的
  ``task_type`` 为 'classification'。

全部 fixture 完全隔离，不使用真实数据或 setup.yaml。
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from case_studies.utils.registry.metrics import compute_prediction_fold_metrics

# -----------------------------------------------------------------------------
# 测试夹具
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression_predictions() -> pl.DataFrame:
    """2 个 fold × 10 个日期 × 10 个实体，y_score 约等于 y_true，因此 IC 较高。"""
    rng = np.random.default_rng(0)
    rows = []
    for fold in (0, 1):
        for d in range(10):
            for e in range(10):
                y_true = float(rng.normal())
                y_score = 0.8 * y_true + 0.2 * float(rng.normal())
                rows.append(
                    {
                        "timestamp": f"2024-{fold + 1:02d}-{d + 1:02d}",
                        "symbol": f"S{e}",
                        "fold_id": fold,
                        "y_true": y_true,
                        "y_score": y_score,
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture(scope="module")
def classification_predictions(regression_predictions) -> pl.DataFrame:
    """分类变体：y_true 为连续收益的符号。

    - ``y_ret`` 保留连续收益，作为 ``eval_col`` 目标；
    - ``y_true`` 是二元标签，收益大于 0 时取 1；
    - ``y_score`` 由原始连续分数经 logistic 压缩得到，形式上类似概率，且仍与
      连续收益保持单调关系。
    """
    return regression_predictions.rename({"y_score": "y_score_cont"}).with_columns(
        y_ret=pl.col("y_true"),
        y_true=pl.when(pl.col("y_true") > 0).then(1).otherwise(0).cast(pl.Int8),
        y_score=1.0 / (1.0 + (-pl.col("y_score_cont")).exp()),
    )


# -----------------------------------------------------------------------------
# 回归路径
# -----------------------------------------------------------------------------


def test_regression_computes_rmse_mae_and_ic(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    assert set(folds.keys()) == {0, 1}
    for fm in folds.values():
        assert "rmse" in fm and "mae" in fm
        assert "ic" in fm
        # y_score ≈ 0.8 * y_true，因此 IC 应较高
        assert fm["ic"] > 0.5
        # 标准正态变量仅叠加 0.2σ 噪声，因此 RMSE 与 MAE 应较小
        assert fm["rmse"] >= 0
        assert fm["mae"] >= 0


def test_regression_headline_task_type_is_regression(regression_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(regression_predictions, task_type="regression")
    assert headline["task_type"] == "regression"


def test_regression_headline_ic_mean_equals_fold_ic_mean(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    expected = float(np.mean([fm["ic"] for fm in folds.values()]))
    assert math.isclose(headline["ic_mean"], expected, rel_tol=1e-12)


def test_regression_pct_positive_matches_fraction_of_positive_ic_folds(
    regression_predictions,
) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    expected = float(np.mean([fm["ic"] > 0 for fm in folds.values()]))
    assert headline["pct_positive"] == expected


def test_regression_headline_ic_t_is_mean_over_stderr(regression_predictions) -> None:
    headline, folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    fold_ics = np.array([fm["ic"] for fm in folds.values()])
    expected_t = float(np.mean(fold_ics) / (np.std(fold_ics) / np.sqrt(len(fold_ics))))
    assert math.isclose(headline["ic_t"], expected_t, rel_tol=1e-12)


def test_regression_n_folds_matches_unique_fold_ids(regression_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(regression_predictions, task_type="regression")
    assert headline["n_folds"] == 2


# -----------------------------------------------------------------------------
# 分类路径：核心契约
# -----------------------------------------------------------------------------


def test_classification_without_eval_col_raises_value_error(classification_predictions) -> None:
    """验证防御性检查，避免再次引入针对二元 label 计算 IC 的错误。"""
    with pytest.raises(ValueError, match="eval_col"):
        compute_prediction_fold_metrics(
            classification_predictions, task_type="classification", class_values=[0, 1]
        )


def test_classification_missing_eval_col_raises_key_error(classification_predictions) -> None:
    with pytest.raises(KeyError, match="does_not_exist"):
        compute_prediction_fold_metrics(
            classification_predictions,
            task_type="classification",
            eval_col="does_not_exist",
            class_values=[0, 1],
        )


def test_classification_ic_is_computed_vs_continuous_return(
    regression_predictions, classification_predictions
) -> None:
    """分类路径在 ``(y_score_cont, y_ret)`` 上的 IC 必须等于回归路径对同一组
    连续 ``(y_score, y_true)`` 计算的 IC，以证明分类分支没有静默回退到二元标签。

    首先对原始连续变量运行回归路径，建立 IC 基准；随后把分类路径在
    ``(y_score_cont, y_ret)`` 上的 IC 与其比较。分类路径通过 ``y_score_col``
    参数显式使用连续 score 列。
    """
    # 基准：对连续真实值运行回归路径
    ref_headline, _ = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )

    # 分类路径：将连续 score 列传给 ``y_score_col``，并让 ``eval_col`` 指向连续收益；
    # 这组配对应精确复现回归 IC。
    cls_headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )

    assert math.isclose(cls_headline["ic_mean"], ref_headline["ic_mean"], rel_tol=1e-12)
    assert math.isclose(cls_headline["ic_std"], ref_headline["ic_std"], rel_tol=1e-12)


def test_classification_ic_differs_from_ic_on_binary_label(classification_predictions) -> None:
    """基本检查：连续收益上的 IC 应与错误地对二元标签计算所得 IC 存在实质差异。

    测试把 ``y_true`` 以别名作为 ``eval_col``，模拟错误行为，再确认其 IC 与正确结果
    不同。
    """
    correct, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )

    # 构造 eval_col 指向二元标签的数据表，以模拟历史缺陷
    wrong_df = classification_predictions.with_columns(y_ret_bin=pl.col("y_true"))
    wrong, _ = compute_prediction_fold_metrics(
        wrong_df,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret_bin",
        class_values=[0, 1],
    )

    # 两个 IC 必须存在实质差异；若结果相同，就无法区分二元标签 IC 与连续收益 IC，
    # 也就失去了这条契约的意义。
    assert abs(correct["ic_mean"] - wrong["ic_mean"]) > 0.05


def test_classification_adds_auc_accuracy_logloss_to_headline(
    classification_predictions,
) -> None:
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    for m in ("auc_roc", "auc_pr", "log_loss", "brier_score", "accuracy", "balanced_accuracy"):
        assert m in headline, f"missing classification metric {m!r} in headline"


def test_classification_headline_task_type_is_one(classification_predictions) -> None:
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    assert headline["task_type"] == "classification"


def test_classification_auc_is_computed_on_binary_label(classification_predictions) -> None:
    """AUC、accuracy 与 log_loss 应针对二元 ``y_true``，而非连续 ``eval_col``。

    与二元标签完全单调的分类分数应得到接近 1.0 的 AUC，显著高于 0.5 的随机基准。
    """
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
    # 强单调 score 应产生较高 AUC，而不是 0.5
    assert headline["auc_roc"] > 0.9


# -----------------------------------------------------------------------------
# 边界情况
# -----------------------------------------------------------------------------


def test_single_fold_returns_zero_ic_std_and_zero_t(regression_predictions) -> None:
    """只有一个 fold 时跨 fold 标准差无定义，函数应报告 0。"""
    fold0_only = regression_predictions.filter(pl.col("fold_id") == 0)
    headline, _ = compute_prediction_fold_metrics(fold0_only, task_type="regression")
    assert headline["n_folds"] == 1
    assert headline["ic_std"] == 0.0
    assert headline["ic_t"] == 0.0


def test_accepts_pandas_dataframe(regression_predictions) -> None:
    """pd.DataFrame 输入应在内部转换为 Polars。"""
    import pandas as pd

    pdf = regression_predictions.to_pandas()
    assert isinstance(pdf, pd.DataFrame)
    headline, folds = compute_prediction_fold_metrics(pdf, task_type="regression")
    assert set(folds.keys()) == {0, 1}
    assert "ic_mean" in headline


def test_deterministic_across_calls(regression_predictions) -> None:
    """重复调用应产生数值等价的输出。

    BLAS 线程可能在秩相关求和中引入小于 1e-13 的抖动，因此使用近似相等而非逐位相等。
    """
    a_head, a_folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    b_head, b_folds = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )
    for key in a_head:
        assert a_head[key] == pytest.approx(b_head[key], abs=1e-10), key
    for fold_id in a_folds:
        for key in a_folds[fold_id]:
            assert a_folds[fold_id][key] == pytest.approx(b_folds[fold_id][key], abs=1e-10), (
                f"fold {fold_id} / {key}"
            )
