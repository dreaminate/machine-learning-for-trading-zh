"""case_studies/utils/registry/metrics.py 的测试：预测指标聚合。

本测试固定验证的关键约定是*分类 IC 规则*：当 ``task_type='classification'`` 时，IC 必须基于 ``eval_col`` 指定的连续收益列计算，不能基于二元标签计算。若基于二元标签计算 IC，结果会退化为 ``2·(AUC − 0.5)``，并非收益的有效 Spearman 秩相关；4 月份的分类 IC 回填正是为修复这一错误。

本组测试固定验证以下行为：

- 回归路径：IC 是 y_score 与连续型 y_true 的横截面秩相关；RMSE / MAE 只在有效配对上计算。
- 分类路径：IC 使用 ``eval_col``（连续收益），AUC / log_loss / accuracy 使用二元 ``y_true_col``。
- 分类 IC 的 y_score + y_ret 结果应与相同 y_score + y_ret 的回归 IC 一致；也就是说，分类分支不能静默回退到使用二元标签计算 IC。
- 缺少 ``eval_col``（或数据帧中不存在该列）时必须明确报错，不能静默地将 AUC 包装成 IC 返回。
- 汇总指标：``ic_mean`` = 各折均值，``ic_t`` = 不含 Newey-West 调整的汇总 t 统计量，``pct_positive`` = IC > 0 的折所占比例，``n_folds`` = 折数，分类任务的 ``task_type`` = 'classification'。
- IC 未定义的折（例如分数恒定、无法计算秩相关）必须从所有汇总指标中排除，不能让 NaN 污染结果；无法计算 ``ic_t`` 时应返回 None，而非 0.0。

所有夹具都是独立构造的，不依赖真实数据或 setup.yaml。
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

# `model_analysis` 会在模块级导入 lightgbm，并在 OpenMP 导入顺序门控中替代其角色（.github/scripts/check_openmp_import_order.py）。必须在其他代码导入 scikit-learn 之前加载它；`compute_prediction_fold_metrics` 首次调用时会导入 scikit-learn，因此将其导入语句放在此处，而非使用它的测试函数内部。
from case_studies.utils import model_analysis
from case_studies.utils.registry.metrics import compute_prediction_fold_metrics

# -----------------------------------------------------------------------------
# 夹具
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression_predictions() -> pl.DataFrame:
    """构造 2 折 × 10 个日期 × 10 个实体的数据，其中 y_score ≈ y_true（IC 较高）。"""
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
    """分类任务夹具：y_true 为连续收益的符号。

    - ``y_ret`` 保留连续收益（即 eval_col 目标值）
    - ``y_true`` 是二元标签（收益 > 0 时为 1）
    - ``y_score`` 是将原始连续分数通过 logistic 函数压缩后得到的概率型分数，因此仍与连续收益保持单调关系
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
        # y_score ≈ 0.8 * y_true，因此 IC 应较高。
        assert fm["ic"] > 0.5
        # 在标准正态数据上加入 0.2σ 噪声后，RMSE / MAE 应较小。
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
# 分类路径：此处是关键约定。
# -----------------------------------------------------------------------------


def test_classification_without_eval_col_raises_value_error(classification_predictions) -> None:
    """防止重新引入“基于二元标签计算 IC”错误的保护性检查。"""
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
    """(y_score_cont, y_ret) 上的分类 IC 必须等于相同连续数据对 (y_score, y_true) 上的回归 IC，从而证明分类分支没有静默回退到基于二元标签计算 IC。

    先将原始连续数据对输入回归路径，以确定正确的 IC 值；再将 (y_score_cont, y_ret) 上的分类 IC 与之比较。分类 IC 通过 ``y_score_col`` 覆盖项使用连续分数列。
    """
        # 参照结果：针对连续真实值运行回归。
    ref_headline, _ = compute_prediction_fold_metrics(
        regression_predictions, task_type="regression"
    )

        # 分类运行：通过 ``y_score_col`` 指定连续分数列，
        # 并将 ``eval_col`` 指向连续收益；二者组合应精确复现回归 IC。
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
    """合理性检查：基于连续收益计算的 IC，与错误地基于二元标签计算出的 IC 应有明显差异。

    将 y_true 别名为 eval_col，以模拟错误行为，并检查其 IC 与正确计算结果不同。
    """
    correct, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )

        # 构造 eval_col 指向二元标签的数据帧，以模拟该错误。
    wrong_df = classification_predictions.with_columns(y_ret_bin=pl.col("y_true"))
    wrong, _ = compute_prediction_fold_metrics(
        wrong_df,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret_bin",
        class_values=[0, 1],
    )

        # 两个 IC 值必须有明显差异。若二者相同，就无法区分基于二元标签和基于连续值计算的 IC，该规则也就失去意义。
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
    """AUC / accuracy / log_loss 应基于二元 y_true，而非连续 eval_col。若分类分数与二元标签完全单调，则 AUC 应为 1.0（明显高于 0.5 的随机基线）。
    """
    headline, _ = compute_prediction_fold_metrics(
        classification_predictions,
        task_type="classification",
        y_score_col="y_score_cont",
        eval_col="y_ret",
        class_values=[0, 1],
    )
        # 分数与标签高度单调 ⇒ AUC 应较高，而非 0.5。
    assert headline["auc_roc"] > 0.9


# -----------------------------------------------------------------------------
# 边界情况
# -----------------------------------------------------------------------------


def test_single_fold_reports_zero_ic_std_and_null_t(regression_predictions) -> None:
    """只有一个折时不存在跨折离散度，因此没有可报告的 t 统计量。"""
    fold0_only = regression_predictions.filter(pl.col("fold_id") == 0)
    headline, _ = compute_prediction_fold_metrics(fold0_only, task_type="regression")
    assert headline["n_folds"] == 1
    assert headline["n_folds_ic"] == 1
    assert headline["ic_std"] == 0.0
    assert headline["ic_t"] is None


# -----------------------------------------------------------------------------
# IC 未定义的折
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fourfold_predictions() -> pl.DataFrame:
    """构造 4 折 × 10 个日期 × 10 个实体的数据，其中 y_score ≈ y_true。"""
    rng = np.random.default_rng(7)
    rows = []
    for fold in range(4):
        for d in range(10):
            for e in range(10):
                y_true = float(rng.normal())
                rows.append(
                    {
                        "timestamp": f"2024-{fold + 1:02d}-{d + 1:02d}",
                        "symbol": f"S{e}",
                        "fold_id": fold,
                        "y_true": y_true,
                        "y_score": 0.8 * y_true + 0.2 * float(rng.normal()),
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture(scope="module")
def predictions_with_one_constant_fold(fourfold_predictions) -> pl.DataFrame:
    """第 3 折为所有实体赋予相同分数，因此没有横截面 IC。

    当 L1 配置的惩罚项使某一折中的所有系数归零时，就会出现此情况：预测值变为常数，逐日秩相关无法定义，``cross_sectional_ic`` 会为该折返回 NaN。
    """
    return fourfold_predictions.with_columns(
        y_score=pl.when(pl.col("fold_id") == 3).then(1.0).otherwise(pl.col("y_score"))
    )


def test_constant_fold_yields_nan_fold_ic(predictions_with_one_constant_fold) -> None:
    """下方测试的前置条件：常数折确实会产生 NaN。"""
    _, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert all(np.isfinite(folds[f]["ic"]) for f in (0, 1, 2))
    assert not np.isfinite(folds[3]["ic"])


def test_undefined_fold_ic_does_not_zero_the_headline_t(
    predictions_with_one_constant_fold,
) -> None:
    """含 NaN 的折不得使 ``ic_t`` 变为哨兵值 0.0。

    回归测试。直接使用 ``np.mean``/``np.std`` 汇总会传播 NaN；又因为 ``np.nan > 0`` 为 False，离散度检查就会回退到 ``0.0``。这相当于为从未实际汇总过 IC 的配置记录“t = 0”（即“该 IC 与零无异”）。已发布 ETF 注册表中有六行出现了这种情况：8 折平均 IC 为 +0.054，但 ``ic_t = 0.0``。
    """
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    defined = np.array([folds[f]["ic"] for f in (0, 1, 2)])
    expected_t = float(np.mean(defined) / (np.std(defined) / np.sqrt(len(defined))))
    assert headline["ic_t"] is not None
    assert headline["ic_t"] != 0.0
    assert math.isclose(headline["ic_t"], expected_t, rel_tol=1e-12)


def test_headline_aggregates_over_the_folds_with_a_defined_ic(
    predictions_with_one_constant_fold,
) -> None:
    """``ic_mean`` / ``ic_std`` 根据产生有效 IC 的折计算。"""
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    defined = [folds[f]["ic"] for f in (0, 1, 2)]
    assert math.isclose(headline["ic_mean"], float(np.mean(defined)), rel_tol=1e-12)
    assert math.isclose(headline["ic_std"], float(np.std(defined)), rel_tol=1e-12)


def test_n_folds_ic_counts_only_folds_with_an_ic(predictions_with_one_constant_fold) -> None:
    """``n_folds`` 仍表示总折数；``n_folds_ic`` 则显示实际覆盖折数。"""
    headline, _ = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 3


def test_pct_positive_ignores_folds_without_an_ic(predictions_with_one_constant_fold) -> None:
    """含 NaN 的折不得被计为非正值折。

    ``np.nan > 0`` 为 False，因此旧表达式会静默地将每个 IC 未定义的折都计为不支持该信号。
    """
    headline, folds = compute_prediction_fold_metrics(
        predictions_with_one_constant_fold, task_type="regression"
    )
    assert all(folds[f]["ic"] > 0 for f in (0, 1, 2))
    assert headline["pct_positive"] == 1.0


def test_single_defined_fold_reports_null_t(fourfold_predictions) -> None:
    """四折中有三折为常数 ⇒ 只剩一个 IC ⇒ 无离散度 ⇒ 无 t 统计量。"""
    one_left = fourfold_predictions.with_columns(
        y_score=pl.when(pl.col("fold_id") == 0).then(pl.col("y_score")).otherwise(1.0)
    )
    headline, _ = compute_prediction_fold_metrics(one_left, task_type="regression")
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 1
    assert headline["ic_mean"] is not None
    assert headline["ic_t"] is None


def test_headline_ic_is_null_when_no_fold_defines_one(fourfold_predictions) -> None:
    """所有折均为常数 ⇒ 无内容可取平均，因此应返回 NULL，而非 0.0。"""
    all_constant = fourfold_predictions.with_columns(y_score=pl.lit(1.0))
    headline, _ = compute_prediction_fold_metrics(all_constant, task_type="regression")
    assert headline["n_folds"] == 4
    assert headline["n_folds_ic"] == 0
    assert headline["ic_mean"] is None
    assert headline["ic_t"] is None
    assert headline["pct_positive"] is None


def test_accepts_pandas_dataframe(regression_predictions) -> None:
    """pd.DataFrame 输入会在内部转换为 polars 数据帧。"""
    import pandas as pd

    pdf = regression_predictions.to_pandas()
    assert isinstance(pdf, pd.DataFrame)
    headline, folds = compute_prediction_fold_metrics(pdf, task_type="regression")
    assert set(folds.keys()) == {0, 1}
    assert "ic_mean" in headline


def test_deterministic_across_calls(regression_predictions) -> None:
    """重复调用应产生数值等价的输出。

    BLAS 多线程可能使秩相关求和产生小于 1e-13 的抖动，因此使用近似相等判断，而非逐位完全相同。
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


# -----------------------------------------------------------------------------
# 日度 IC 未定义的情形（问题 #493）
#
# ml4t-diagnostic 0.1.2 会将无法计算的日期报告为空值。下方测试保护另一面：该版本发布前写入的 `daily_metrics.parquet` 会存储 NaN，而 polars 的 `drop_nulls` 会保留 NaN，因此仅依赖 drop_nulls 的读取方仍会得到 NaN 均值。对当前制品的测量结果：477 个文件中含 32 个 NaN，且没有空值。
# -----------------------------------------------------------------------------


def test_defined_ic_drops_nan_as_well_as_null() -> None:
    """仅调用 `drop_nulls` 不够；`defined_ic` 会同时移除两种空值表示。"""
    from case_studies.utils.notebook_contracts import defined_ic

    frame = pl.DataFrame({"ic": [0.1, float("nan"), None, -0.3]})

    assert frame.drop_nulls("ic").height == 3  # NaN 会被 drop_nulls 保留下来。
    assert math.isnan(frame.drop_nulls("ic")["ic"].mean())

    kept = defined_ic(frame)
    assert kept.height == 2
    assert kept["ic"].to_list() == [0.1, -0.3]
    assert kept["ic"].mean() == pytest.approx(-0.1)


def test_defined_ic_passes_through_a_frame_without_an_ic_column() -> None:
    frame = pl.DataFrame({"date": ["2024-01-01"], "n_obs": [7]})
    from case_studies.utils.notebook_contracts import defined_ic

    assert defined_ic(frame).equals(frame)


def test_daily_ic_headline_survives_a_tied_date(regression_predictions) -> None:
    """当某日期的所有分数都相同时，不得让日度汇总指标变成 NaN。"""
    tied_date = regression_predictions["timestamp"].min()
    with_tie = regression_predictions.with_columns(
        y_score=pl.when(pl.col("timestamp") == tied_date).then(1.0).otherwise(pl.col("y_score"))
    )

    headline, _ = compute_prediction_fold_metrics(with_tie, task_type="regression")

    assert headline["ic_mean_daily"] is not None
    assert np.isfinite(headline["ic_mean_daily"])
    assert np.isfinite(headline["ic_t_hac"])
    # 并列日期会被排除，而非计为 IC 为零的日期。
    assert headline["ic_n_days"] == with_tie["timestamp"].n_unique() - 1


def test_load_daily_metrics_series_normalises_a_legacy_nan(tmp_path, monkeypatch) -> None:
    """在 0.1.2 之前写入的 parquet 中可能包含 NaN；加载器必须将其转换为空值。"""
    prediction_hash = "deadbeefcafe"
    artifact_dir = tmp_path / "run_log" / "predictions" / prediction_hash
    artifact_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "fold_id": [0, 0, 0],
            "ic": [0.2, float("nan"), -0.4],
            "n_obs": [12, 12, 12],
        }
    ).write_parquet(artifact_dir / "daily_metrics.parquet")

    monkeypatch.setattr(model_analysis, "get_case_study_dir", lambda _cs: tmp_path)
    loaded = model_analysis.load_daily_metrics_series("any_case_study", prediction_hash)

    assert loaded["ic"].is_nan().sum() == 0
    assert loaded["ic"].null_count() == 1
    assert loaded.drop_nulls("ic")["ic"].mean() == pytest.approx(-0.1)


def test_plot_rolling_daily_ic_ignores_an_undefined_date(monkeypatch) -> None:
    """单个 NaN 日期不能使整段滚动均值曲线窗口变为空白。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from case_studies.utils import model_viz as model_viz_module
    from case_studies.utils.model_viz import plot_rolling_daily_ic

    window = 20
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 3, 20), interval="1d", eager=True)
    ic = [0.05] * len(dates)
    ic[10] = float("nan")
    frame = pl.DataFrame({"date": dates, "ic": ic, "n_obs": [12] * len(dates)})

    # `plot_rolling_daily_ic` 会将图形交给 `show_with_alt`，随后图形被关闭。
    # 因此，之后读取 `plt.gcf()` 会得到一个全新的空图形，下面的查找完全找不到曲线；
    # 测试没有断言滚动均值，反而因 IndexError 失败。应在交接处捕获图形，
    # 这是仍能获取其艺术对象的唯一时点。
    captured: list = []
    monkeypatch.setattr(model_viz_module, "show_with_alt", lambda fig, alt: captured.append(fig))

    plt.close("all")
    plot_rolling_daily_ic(frame, window=window, label="test")

    (fig,) = captured
    (line,) = [
        artist
        for artist in fig.axes[0].get_lines()
        if artist.get_label().startswith("Rolling mean")
    ]
    ydata = np.asarray(line.get_ydata(), dtype=float)

        # 只有窗口预热期允许未定义。若保留此 NaN，还会使后续 `window` 个点也变为空白，因为所有覆盖该日期的窗口都会包含 NaN。
    assert np.count_nonzero(~np.isfinite(ydata)) == window - 1
    assert np.isfinite(ydata[-1])
    plt.close("all")
