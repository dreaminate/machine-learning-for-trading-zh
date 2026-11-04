import numpy as np
import polars as pl
import pytest

from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    load_daily_metrics_series,
    load_fold_metrics_from_registry,
    load_gbm_feature_importance,
    load_metrics_from_registry,
    load_predictions,
    prediction_correlation_matrix,
)
from case_studies.utils.model_viz import _sorted_fold_columns
from case_studies.utils.registry import (
    register_fold_metrics,
    register_prediction_set,
    register_training_run,
)


def test_best_model_per_family_uses_daily_cross_sectional_ic() -> None:
    metrics = pl.DataFrame(
        {
            "family": ["linear", "linear", "gbm"],
            "config_name": ["pooled_leader", "daily_leader", "gbm_daily"],
            "ic_mean": [0.30, 0.10, 0.20],
            "ic_mean_daily": [0.05, 0.15, 0.12],
            "ic_n_days": [500, 500, 500],
        }
    )

    selected = best_model_per_family_fast(metrics)

    assert selected.filter(pl.col("family") == "linear")["config_name"].item() == "daily_leader"


def test_best_model_per_family_rejects_a_partially_covered_representative() -> None:
    """覆盖期较短的候选项即使得分较高，也不能代表该模型族。"""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm"],
            "config_name": ["short_window", "full_window"],
            "ic_mean_daily": [0.40, 0.12],
            "ic_n_days": [40, 500],
        }
    )

    selected = best_model_per_family_fast(metrics)

    assert selected.height == 1
    assert selected["config_name"].item() == "full_window"
    # 若没有覆盖条件，40 日记录会仅凭得分胜出。
    assert (
        best_model_per_family_fast(metrics, require_full_coverage=False)["config_name"].item()
        == "short_window"
    )


def test_best_model_per_family_compares_coverage_within_a_label() -> None:
    """历史区间不同的标签仍须在各自范围内进行比较。"""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "gbm", "gbm"],
            "label": ["fwd_ret_1d", "fwd_ret_1d", "fwd_ret_60d", "fwd_ret_60d"],
            "config_name": ["short_1d", "full_1d", "short_60d", "full_60d"],
            "ic_mean_daily": [0.40, 0.12, 0.50, 0.09],
            "ic_n_days": [40, 500, 30, 120],
        }
    )

    eligible = best_model_per_family_fast(metrics, require_full_coverage=True)

    # 每个模型族返回一行；该行来自自身标签的完整覆盖候选池，而非历史区间更长的另一个标签。
    assert eligible["config_name"].item() in {"full_1d", "full_60d"}


def test_best_model_per_family_refuses_to_drop_a_family_with_no_coverage() -> None:
    """某模型族的覆盖情况若全为空值，就应停止比较，而不是直接略去该模型族。"""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm", "linear"],
            "config_name": ["full", "short", "uncounted"],
            "ic_mean_daily": [0.10, 0.40, 0.90],
            "ic_n_days": [500, 40, None],
        }
    )

    with pytest.raises(ValueError, match="linear"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_names_the_label_whose_coverage_is_missing() -> None:
    """某模型族在一个标签上仍有覆盖，而在另一个标签上完全缺失；应按分组检查。"""
    metrics = pl.DataFrame(
        {
            "family": ["gbm", "gbm"],
            "label": ["fwd_ret_1d", "fwd_ret_60d"],
            "config_name": ["backfilled", "uncounted"],
            "ic_mean_daily": [0.10, 0.90],
            "ic_n_days": [500, None],
        }
    )

    with pytest.raises(ValueError, match="gbm/fwd_ret_60d"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_refuses_to_compare_without_a_coverage_column() -> None:
    metrics = pl.DataFrame(
        {
            "family": ["gbm"],
            "config_name": ["only"],
            "ic_mean_daily": [0.1],
        }
    )

    with pytest.raises(ValueError, match="ic_n_days"):
        best_model_per_family_fast(metrics)


def test_best_model_per_family_breaks_exact_ties_deterministically() -> None:
    """分数相同时，不能根据行顺序决定结果。"""
    rows = {
        "family": ["gbm", "gbm"],
        "config_name": ["b_config", "a_config"],
        "prediction_hash": ["bbb", "aaa"],
        "ic_mean_daily": [0.2, 0.2],
        "ic_n_days": [500, 500],
    }
    forward = best_model_per_family_fast(pl.DataFrame(rows))
    reversed_rows = {k: list(reversed(v)) for k, v in rows.items()}
    backward = best_model_per_family_fast(pl.DataFrame(reversed_rows))

    assert forward["prediction_hash"].item() == "aaa"
    assert backward["prediction_hash"].item() == "aaa"


def test_registry_loader_exposes_daily_ic_as_selection_metric(tmp_path, monkeypatch) -> None:
    for config_name, fold_ic, daily_ic in (
        ("fold_winner", 0.30, 0.05),
        ("daily_winner", 0.10, 0.15),
    ):
        training_hash = register_training_run(
            "test",
            {
                "family": "latent_factors",
                "label": "fwd_ret_5d",
                "config_name": config_name,
                "params": {},
                "seed": 42,
            },
            case_dir=tmp_path,
        )
        register_prediction_set(
            "test",
            training_hash,
            checkpoint_value=1,
            split="validation",
            metrics={"ic_mean": fold_ic, "ic_mean_daily": daily_ic, "ic_std": 0.01},
            case_dir=tmp_path,
        )

    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    metrics = load_metrics_from_registry("test", families=["latent_factors"])

    assert metrics["config_name"].to_list() == ["daily_winner", "fold_winner"]
    assert metrics["ic_mean"].to_list() == [0.15, 0.05]


def test_registry_loaders_preserve_exact_prediction_identity(tmp_path, monkeypatch) -> None:
    prediction_hashes = []
    for variant, daily_ic in (("old_input", 0.20), ("current_input", 0.10)):
        training_hash = register_training_run(
            "test",
            {
                "family": "deep_learning",
                "label": "fwd_ret_5d",
                "config_name": "same_display_config",
                "params": {"input_lineage": variant},
                "seed": 42,
            },
            case_dir=tmp_path,
        )
        prediction_hashes.append(
            register_prediction_set(
                "test",
                training_hash,
                checkpoint_value=5,
                checkpoint_kind="epoch",
                split="validation",
                predictions=pl.DataFrame(
                    {
                        "timestamp": ["2020-01-01"] * 5 + ["2020-01-02"] * 5,
                        "symbol": ["A", "B", "C", "D", "E"] * 2,
                        "y_true": list(range(5)) * 2,
                        "y_score": [daily_ic + rank for rank in range(5)] * 2,
                    }
                ),
                metrics={"ic_mean": daily_ic, "ic_mean_daily": daily_ic, "ic_std": 0.01},
                case_dir=tmp_path,
            )
        )
        register_fold_metrics(
            "test",
            prediction_hashes[-1],
            {0: {"ic": daily_ic}, 1: {"ic": daily_ic}},
            case_dir=tmp_path,
        )

    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    metrics = load_metrics_from_registry("test", families=["deep_learning"])
    folds = load_fold_metrics_from_registry("test", families=["deep_learning"])
    exact = load_predictions("test", prediction_hash=prediction_hashes[1])

    assert metrics.height == 2
    assert set(metrics["prediction_hash"].to_list()) == set(prediction_hashes)
    assert metrics["ic_mean"].to_list() == [0.20, 0.10]
    assert set(folds["prediction_hash"].to_list()) == set(prediction_hashes)
    assert exact["prediction_hash"].unique().to_list() == [prediction_hashes[1]]


def test_daily_metrics_series_computes_missing_derived_artifact(tmp_path, monkeypatch) -> None:
    predictions = pl.DataFrame(
        {
            "timestamp": ["2026-01-02 09:30"] * 5 + ["2026-01-02 10:00"] * 5,
            "symbol": ["A", "B", "C", "D", "E"] * 2,
            "fold_id": [0] * 10,
            "y_true": list(range(5)) * 2,
            "y_score": list(range(5)) + list(reversed(range(5))),
        }
    ).with_columns(pl.col("timestamp").str.to_datetime())
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        "case_studies.utils.model_analysis.load_predictions",
        lambda *_args, **_kwargs: predictions,
    )

    result = load_daily_metrics_series("test", "prediction-a").sort("date")

    assert result["date"].n_unique() == 2
    assert result["ic"].to_list() == [1.0, -1.0]


def test_prediction_correlation_averages_daily_cross_sectional_spearman() -> None:
    rows = []
    scores = {
        "2020-01-02": ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        "2020-01-03": ([100.0, 200.0, 300.0], [3.0, 2.0, 1.0]),
    }
    for timestamp, (left, right) in scores.items():
        for family, values in (("left", left), ("right", right)):
            rows.extend(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "family": family,
                    "config_name": "model",
                    "checkpoint_value": 1,
                    "y_score": value,
                }
                for symbol, value in zip(["A", "B", "C"], values, strict=True)
            )
    predictions = pl.DataFrame(rows).with_columns(pl.col("timestamp").str.to_date())
    models = [
        {"family": "left", "config_name": "model", "checkpoint": 1},
        {"family": "right", "config_name": "model", "checkpoint": 1},
    ]

    matrix, labels = prediction_correlation_matrix(predictions, models=models)

    assert labels == ["left/model", "right/model"]
    assert np.isclose(matrix[0, 1], 0.0, atol=1e-12)


def test_fold_columns_are_sorted_numerically() -> None:
    assert _sorted_fold_columns(["10", "2", "1", "0"]) == ["0", "1", "2", "10"]


def _write_booster(booster_dir, fold: int) -> None:
    import lightgbm as lgb

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(200, 2))
    y = 3.0 * x[:, 0] + 0.1 * x[:, 1] + rng.normal(scale=0.01, size=200)
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def _write_dead_booster(booster_dir, fold: int) -> None:
    """booster 未作任何切分的折；常数目标就会产生这种情况。

    此时每个特征的增益都是 0.0，因此加载器逐折归一化时会出现零除以零。这是构造排名规则必须处理的 NaN 的唯一方式；真实数据折中也会出现这种情况：折内目标没有方差，或 `min_child_samples` 大于该折的行数。
    """
    import lightgbm as lgb

    booster_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + fold)
    x = rng.normal(size=(200, 2))
    y = np.full(200, 3.0)
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, verbose=-1)
    model.fit(x, y, feature_name=["strong", "weak"])
    assert model.booster_.feature_importance("split").sum() == 0, "fixture must make no split"
    model.booster_.save_model(str(booster_dir / f"fold_{fold}.txt"))


def _register_gbm(tmp_path, config_name: str) -> str:
    return register_training_run(
        "test",
        {
            "family": "gbm",
            "label": "fwd_ret_5d",
            "config_name": config_name,
            "params": {},
            "seed": 42,
        },
        case_dir=tmp_path,
    )


def test_gbm_importance_reads_the_boosters_the_training_stage_writes(tmp_path, monkeypatch) -> None:
    """booster 文件位于该运行自身的 `models` 目录下。

    加载器此前只会在其旁边和上一级目录查找，因此每个案例研究都会退回到特征与预测相关性这一回退方案，并在 booster 文件仍位于磁盘上时发布较弱的指标。
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert sorted(result["fold_id"].unique().to_list()) == [0, 1]
    assert result["config_name"].unique().to_list() == ["probe_config"]
    ordered = (
        result.group_by("feature")
        .agg(pl.col("importance_norm").mean())
        .sort("importance_norm", descending=True)["feature"]
        .to_list()
    )
    # “weak” 对“strong”主导的目标仅贡献 0.1，因此在五棵、每棵四叶节点的树中，booster 从未按它切分：15 次切分、增益 5402.9；而它自身为 0 次切分、增益 0.0。因此该特征不应出现在图表中；下方测试会对此作出断言。本案例检查的是 booster 的读取目录。
    assert ordered == ["strong"]


def test_a_feature_no_booster_split_on_is_not_charted(tmp_path, monkeypatch) -> None:
    """加载器应沿用第 12 章的排名规则，而非直接按原始值排序截取。

    某特征未被任何树用于切分时，其增益恰为零；本夹具就包含这种特征：`_write_booster` 使用五棵、每棵四个叶节点的树拟合 `3.0 * strong + 0.1 * weak`，因此每一折中 `weak` 都有 0 次切分、增益为 0.0。加载器此前仍会将其传给图表，因为 `sort("mean_imp", descending=True).head(top_n)` 会像其他特征一样对零增益特征排序；而 polars 的排序并不稳定，因此加载同一组 booster 时，零增益并列组中哪些特征进入图表也会变化。
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    charted = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)["feature"]
    assert charted.unique().to_list() == ["strong"]

    # 规则的另一半是：每次加载时，并列组都采用相同方式截取。但本测试无法验证这一点，也不在此验证。一旦移除 `weak`，此夹具只剩一个特征，而 `top_n` 为 2，因此没有需要打破的平局，也没有截断边界落在并列组内；重复运行循环面对任何平局处理规则，甚至没有规则时都会通过。为了验证此点而构造两组总增益相同的真实 booster，会比直接测试更差：
    # `tests/test_gbm_importance.py::test_a_tie_block_straddling_the_cut_is_resolved_the_same_way_every_time`.


def test_a_fold_that_made_no_split_is_dropped_rather_than_poisoning_the_others(
    tmp_path, monkeypatch
) -> None:
    """不能让一个无效折决定整张图表的结果。

    该折的 booster 对所有特征增益都为 0，因此用该折的最大值归一化后，每个特征都会得到 NaN。NaN 会在排名规则计算均值时继续传播；polars 对 `NaN > 0` 返回 True，并将 NaN 排在所有浮点值之前。若不删除该折，图表就会把按字母顺序排在最前面的 `top_n` 个名称伪装成增益排名；而唯一被树用于切分的特征 `strong` 反而会被排除。加载器会汇总案例研究中的所有配置，因此会删除该折并对其余配置排名，而不会像 `insight_chapter` 的单配置加载器那样拒绝整个运行。
    """
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_booster(booster_dir, fold=0)
    _write_dead_booster(booster_dir, fold=1)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert not result["importance_norm"].is_nan().any()
    assert result["fold_id"].unique().to_list() == [0], "the dead fold contributes nothing"
    assert result["feature"].unique().to_list() == ["strong"]


def test_a_run_whose_every_fold_is_dead_returns_none(tmp_path, monkeypatch) -> None:
    """若返回空数据帧，调用方就会将其绘制成没有任何柱条的图表。"""
    pytest.importorskip("lightgbm")
    training_hash = _register_gbm(tmp_path, "probe_config")
    booster_dir = tmp_path / "run_log" / "training" / training_hash / "models" / "boosters"
    _write_dead_booster(booster_dir, fold=0)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    assert load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2) is None


def test_gbm_importance_still_reads_the_older_booster_layouts(tmp_path, monkeypatch) -> None:
    """迁移 booster 之前写入的运行日志仍可使用。"""
    pytest.importorskip("lightgbm")
    beside = _register_gbm(tmp_path, "beside_config")
    one_up = _register_gbm(tmp_path, "one_up_config")
    _write_booster(tmp_path / "run_log" / "training" / beside / "boosters", fold=0)
    _write_booster(tmp_path / "run_log" / "models" / one_up / "boosters", fold=0)
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    result = load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2)

    assert result is not None
    assert sorted(result["config_name"].unique().to_list()) == ["beside_config", "one_up_config"]


def test_gbm_importance_returns_none_when_no_booster_layout_is_present(
    tmp_path, monkeypatch
) -> None:
    """已登记运行存在，但其中没有 booster 文件，因此会执行调用方的回退逻辑。

    若没有此项检查，上述两个测试即使面对完全忽略文件系统的加载器，也仍会通过。
    """
    pytest.importorskip("lightgbm")
    _register_gbm(tmp_path, "no_boosters")
    monkeypatch.setattr("case_studies.utils.model_analysis.get_case_study_dir", lambda _: tmp_path)

    assert load_gbm_feature_importance("test", label="fwd_ret_5d", top_n=2) is None
