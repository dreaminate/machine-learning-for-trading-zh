"""跨案例研究洞察诊断的行为测试。"""

from __future__ import annotations

import json

import polars as pl
import pytest

from case_studies.utils import insight_chapter
from case_studies.utils.conformal import (
    holdout_conformal_embargo_steps,
    walk_forward_conformal_coverage,
)


def test_compare_ic_uses_only_shared_intraday_timestamps() -> None:
    left = pl.DataFrame(
        {
            "date": ["2026-01-02 09:30", "2026-01-02 10:00", "2026-01-03 09:30"],
            "ic": [0.9, 0.2, 0.4],
        }
    ).with_columns(pl.col("date").str.to_datetime().cast(pl.Datetime("ms")))
    right = pl.DataFrame(
        {
            "date": ["2026-01-02 10:00", "2026-01-03 09:30", "2026-01-03 10:00"],
            "ic": [0.1, 0.3, -0.9],
        }
    ).with_columns(pl.col("date").str.to_datetime().cast(pl.Datetime("us")))

    result = insight_chapter.compare_ic_on_shared_timestamps(left, right)

    assert result == {
        "left_ic": pytest.approx(0.3),
        "right_ic": pytest.approx(0.2),
        "n_timestamps": 2,
    }


def _write_prediction_panel(
    prediction_dir, residuals: dict[str, list[float]], *, fold_ids: list[int] | None = None
):
    """每个（日期、标的）对应一行，且 `y_true - y_score` 与 `residuals` 中的定义一致。"""
    lengths = {len(values) for values in residuals.values()}
    assert len(lengths) == 1
    steps = lengths.pop()
    days = [f"2020-{1 + step // 28:02d}-{1 + step % 28:02d}" for step in range(steps)]
    scores = [float(step) / steps for step in range(steps)]
    folds = fold_ids or [1 if step < steps // 2 else 0 for step in range(steps)]
    pl.DataFrame(
        {
            "timestamp": [day for day in days for _ in residuals],
            "symbol": [symbol for _ in days for symbol in residuals],
            "y_true": [
                scores[step] + residuals[symbol][step]
                for step in range(steps)
                for symbol in residuals
            ],
            "y_score": [scores[step] for step in range(steps) for _ in residuals],
            "fold_id": [folds[step] for step in range(steps) for _ in residuals],
        }
    ).write_parquet(prediction_dir / "predictions.parquet")


def _selected(prediction_hash: str, spec: dict, *, label: str = "fwd_ret_5d") -> dict:
    return {
        "case_study": "probe",
        "family": "gbm",
        "config_name": "probe-config",
        "label": label,
        "prediction_hash": prediction_hash,
        "spec_json": json.dumps(spec),
    }


_TWO_FOLD_SPEC = {"computation": {"expected_prediction_keys": {"n_folds": 2}}}
_FOUR_FOLD_SPEC = {"computation": {"expected_prediction_keys": {"n_folds": 4}}}


def test_selected_prediction_conformal_coverage_measures_the_sizing_widths(
    tmp_path, monkeypatch
) -> None:
    """本章报告了用于配置资产的估计器 `conformal_weighted`。

    本测试会对照同一制品中的 `walk_forward_conformal_coverage`，因为要固定的是两者属于同一项测量这一事实：此前本章会另外运行一个估计器——将不同标的合并、固定使用最早的折，且不设隔离期——并将其覆盖率作为策略的覆盖率打印出来。
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
    )
    expected = walk_forward_conformal_coverage(
        pl.read_parquet(prediction_dir / "predictions.parquet"), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1
    assert result.row(0, named=True) == {
        "case_study": "probe",
        "family": "gbm",
        "config_name": "probe-config",
        "prediction_hash": "prediction-a",
        **expected[0],
    }


def test_selected_prediction_conformal_coverage_defaults_to_the_reviewed_horizon(
    tmp_path, monkeypatch
) -> None:
    """由该行自身的 label 决定隔离期，确保图表和区间宽度对残差覆盖范围的解释一致。因此，选中的行必须包含 `label`。
    """
    case_dir = tmp_path / "case_studies" / "etfs"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    row = _selected("prediction-a", _TWO_FOLD_SPEC)
    row["case_study"] = "etfs"
    defaulted = insight_chapter.conformal_coverage_for_selected_prediction(row, levels=(0.80,))
    explicit = insight_chapter.conformal_coverage_for_selected_prediction(
        row, levels=(0.80,), embargo_steps=holdout_conformal_embargo_steps("etfs", "fwd_ret_5d")
    )
    assert defaulted.equals(explicit)

    # 若行中没有 `label`，则回退到训练规格中的标签；二者名称相同。
    # `us_equities_panel/15_model_analysis` 正是这样构建该行：将标签附加到此函数返回的数据帧，而非传入的字典。
    unlabelled = {key: value for key, value in row.items() if key != "label"}
    unlabelled["spec_json"] = json.dumps({**_TWO_FOLD_SPEC, "label": "fwd_ret_5d"})
    assert insight_chapter.conformal_coverage_for_selected_prediction(
        unlabelled, levels=(0.80,)
    ).equals(explicit)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="names a label"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            unlabelled | {"spec_json": json.dumps(_TWO_FOLD_SPEC)}, levels=(0.80,)
        )


def test_selected_prediction_conformal_coverage_takes_a_non_contiguous_geometry(
    tmp_path, monkeypatch
) -> None:
    """运行可以采用任意折编号方式，现有一次扫描便是如此。

    ``us_equities_panel/deep_learning/fwd_ret_5d`` 声明了四折，写入的编号为 0、5、10 和 15。检查目标是确保每个已声明的折都存在，而非要求编号从零开始连续计数：与 ``range(n_folds)`` 比较会直接拒绝该制品，正是这一点曾导致第 13 章无法执行。
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    stride_five = [(step // 20) * 5 for step in range(80)]
    assert sorted(set(stride_five)) == [0, 5, 10, 15]
    _write_prediction_panel(
        prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80}, fold_ids=stride_five
    )
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-a", _FOUR_FOLD_SPEC), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1


def test_selected_prediction_conformal_coverage_still_refuses_a_missing_fold(
    tmp_path, monkeypatch
) -> None:
    """四个已声明折中的三个，编号不连续。缺少某一折才是失败条件。"""
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    short = [(step // 27) * 5 for step in range(80)]
    assert sorted(set(short)) == [0, 5, 10]
    _write_prediction_panel(
        prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80}, fold_ids=short
    )
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="expected 4 declared folds"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _FOUR_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_rejects_all_null_declared_fold(
    tmp_path, monkeypatch
) -> None:
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "timestamp": ["2019-01-02"] * 40 + ["2020-01-02"] * 40,
            "symbol": ["AAA"] * 80,
            "y_true": [0.1] * 40 + [None] * 40,
            "y_score": [0.0] * 40 + [None] * 40,
            "fold_id": [0] * 40 + [1] * 40,
        }
    ).write_parquet(prediction_dir / "predictions.parquet")
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match=r"observed \[0\]"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_rejects_non_finite_rows(
    tmp_path, monkeypatch
) -> None:
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-a"
    prediction_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "timestamp": ["2019-01-02"] * 40 + ["2020-01-02"] * 40,
            "symbol": ["AAA"] * 80,
            "y_true": [0.1] * 80,
            "y_score": [0.0] * 79 + [float("inf")],
            "fold_id": [0] * 40 + [1] * 40,
        }
    ).write_parquet(prediction_dir / "predictions.parquet")
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="non-finite y_score"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-a", _TWO_FOLD_SPEC), levels=(0.80,), embargo_steps=1
        )


def test_selected_prediction_conformal_coverage_reads_the_legacy_spec_shape(
    tmp_path, monkeypatch
) -> None:
    """当前存在两种规格结构，旧版结构仍在写入。

    `build_training_spec` 会将 `n_folds` 放在顶层，完全不生成 `computation` 键；`run_dl_cv` 仍会使用这种结构，且 LEGACY_IDENTITY_VERSION 仍受支持。若只读取 identity-v3 的位置，这类记录都会得到 0。于是，声明五折的记录会触发“至少需要两个已声明折”的错误，而只容忍“少于 30 行”的 12_case_study_insights 会中止本章，而不会降级处理。
    """
    case_dir = tmp_path / "case_studies" / "probe"
    prediction_dir = case_dir / "run_log" / "predictions" / "prediction-legacy"
    prediction_dir.mkdir(parents=True)
    _write_prediction_panel(prediction_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    legacy = insight_chapter.conformal_coverage_for_selected_prediction(
        _selected("prediction-legacy", {"family": "deep_learning", "n_folds": 2}),
        levels=(0.80,),
        embargo_steps=1,
    )

    assert legacy["nominal_level"].to_list() == [0.80]


def test_selected_prediction_conformal_coverage_still_rejects_a_single_fold(
    tmp_path, monkeypatch
) -> None:
    """回退逻辑不能将真正的一折拒绝条件变成通过。"""
    case_dir = tmp_path / "case_studies" / "probe"
    (case_dir / "run_log" / "predictions" / "prediction-one").mkdir(parents=True)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    with pytest.raises(insight_chapter.RegistrySelectionError, match="at least two declared folds"):
        insight_chapter.conformal_coverage_for_selected_prediction(
            _selected("prediction-one", {"family": "deep_learning", "n_folds": 1}),
            levels=(0.80,),
            embargo_steps=1,
        )


def _write_booster(booster_dir, *, fold: int) -> None:
    """真实的双特征 LightGBM booster，以确保加载器解析流水线实际写出的内容。

    `weak` 虽然较弱，但确实发生过切分：两个折上的增益分别为 287 和 160，而 `strong` 对应为 9,125 和 7,312。此前它在五轮中使用 0.1 的系数，导致其增益恰好为零，因此下方断言的排序包含了 booster 从未使用过的特征。`top_features_by_gain` 现在会移除这类特征，因此测试会失败。
    """
    import lightgbm as lgb
    import numpy as np

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(200, 2))
    y = 3.0 * x[:, 0] + 0.6 * x[:, 1] + rng.normal(scale=0.01, size=200)
    model = lgb.LGBMRegressor(n_estimators=30, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def test_gbm_feature_importance_reads_the_boosters_the_training_stage_writes(
    tmp_path, monkeypatch
) -> None:
    """booster 文件位于该运行自身的 `models` 目录下。

    加载器此前只会在其旁边和上一级目录查找，因此每个案例研究都会返回空数据帧，基于这些数据帧构建的章节也不会发布任何内容，但所有检查仍会通过。
    """
    case_dir = tmp_path / "case_studies" / "probe"
    training_dir = case_dir / "run_log" / "training" / "hash-a"
    _write_booster(training_dir / "models" / "boosters", fold=0)
    _write_booster(training_dir / "models" / "boosters", fold=1)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.load_gbm_feature_importance("probe", "hash-a", "probe-config", top_n=2)

    assert sorted(result["fold_id"].unique().to_list()) == [0, 1]
    ordered = (
        result.group_by("feature")
        .agg(pl.col("importance_norm").mean())
        .sort("importance_norm", descending=True)["feature"]
        .to_list()
    )
    assert ordered == ["strong", "weak"]


def test_gbm_feature_importance_still_reads_the_older_layouts(tmp_path, monkeypatch) -> None:
    """迁移 booster 之前写入的运行日志仍可使用。"""
    case_dir = tmp_path / "case_studies" / "probe"
    _write_booster(case_dir / "run_log" / "training" / "hash-b" / "boosters", fold=0)
    monkeypatch.setattr(insight_chapter, "get_case_study_dir", lambda _case_study: case_dir)

    result = insight_chapter.load_gbm_feature_importance("probe", "hash-b", "probe-config", top_n=2)

    assert result.height > 0


def test_gbm_feature_importance_measures_only_the_selected_checkpoint(
    tmp_path, monkeypatch
) -> None:
    """特征重要性属于被选中的模型，而非所有已保存的迭代轮次。

    训练过程会保存所有提升轮次；配置则是在该训练轨迹上的某个检查点处选定的。此处的 booster 经过拟合，使前几轮按 `early` 切分，后续轮次按 `late` 切分，因此两种读取方式会产生不同结果。
    """
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(0)
    early = rng.normal(size=400)
    late = rng.normal(size=400)
    # 只有 `early` 能解释信号；`late` 只能解释前几轮拟合之后剩下的部分，因此它会在 booster 的后续轮次中才出现。
    y = 5.0 * early + 0.05 * late
    model = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.5, num_leaves=4, min_child_samples=5, verbose=-1
    )
    model.fit(np.column_stack([early, late]), y, feature_name=["early", "late"])
    booster_dir = tmp_path / "case_studies" / "probe" / "run_log" / "training" / "h" / "models"
    booster_dir = booster_dir / "boosters"
    booster_dir.mkdir(parents=True)
    model.booster_.save_model(str(booster_dir / "fold_0.txt"))
    monkeypatch.setattr(
        insight_chapter, "get_case_study_dir", lambda _cs: tmp_path / "case_studies" / "probe"
    )

    def gain(num_iteration):
        frame = insight_chapter.load_gbm_feature_importance(
            "probe", "h", "probe-config", top_n=2, num_iteration=num_iteration
        )
        return dict(frame.group_by("feature").agg(pl.col("importance").mean()).iter_rows())

    first_three = gain(3)
    everything = gain(None)

    # 运行三轮时，没有任何树按 `late` 切分，因此它的增益为零，不会列入特征排名；但在整个 booster 中，它确实有增益。这正是本测试要覆盖的差异，且此处最为明显。
    assert "late" not in first_three
    assert everything["late"] > 0
    assert insight_chapter.load_gbm_feature_importance(
        "probe", "h", "probe-config", top_n=2, num_iteration=10_000
    ).equals(insight_chapter.load_gbm_feature_importance("probe", "h", "probe-config", top_n=2))
