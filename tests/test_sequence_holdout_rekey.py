"""sequence 和 TabM 的 holdout hook 必须调用 validation key 规则，不能重新实现一份。

`validate_locked_expected_keys` 会将 spec 的 eligibility manifest 与生成它的规则进行比较。因此，若 hook 用自己的规则副本计算 manifest，
就会生成一个能够登记、通过校验，却恰好在无迹可查处出错的 holdout——检查和取值都一致，因为它们来自同一个错误。

因此，下方的等值测试只覆盖较弱的一半。关键测试会用一个返回明显不同 frame 的函数替换共享 key 函数，并要求 hook 的结果随之变化：
若 hook 重新实现了该规则，它就会忽略替换函数并继续返回原本“正确”的结果；本文件正是为了捕获这一失败。

这些 hook 的来源是 `sp500_options`。将其 label buffer 修正为日历时间后，选中的配置从 `linear/lasso_f0.7` 变成了
`deep_learning/patchtst`；此前没有任何案例研究要求 sequence 模型族生成 holdout。
"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

HOLDOUT_CV = {
    "folds": [
        {
            "fold": "2",
            "train_start": "2005-01-31T00:00:00",
            "train_end": "2015-12-31T00:00:00",
            "val_start": "2016-01-29T00:00:00",
            "val_end": "2016-12-30T00:00:00",
        }
    ],
    "identity": "holdout_identity",
    "split": "holdout",
    "calendar": None,
    "request": {"source": "case_study_holdout"},
}


def _dataset() -> pl.DataFrame:
    timestamps = pl.datetime_range(
        pl.datetime(2005, 1, 31), pl.datetime(2016, 12, 30), interval="1mo", eager=True
    )
    return pl.DataFrame(
        {
            "timestamp": [t for t in timestamps for _ in ("A", "B")],
            "symbol": ["A", "B"] * len(timestamps),
            "feature": [0.1] * (2 * len(timestamps)),
            "fwd_ret_1m": [0.01, -0.01] * len(timestamps),
        }
    )


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    mds = SimpleNamespace(
        dataset=_dataset(),
        date_col="timestamp",
        entity_cols=["symbol"],
        label_col="fwd_ret_1m",
        feature_names=["feature"],
        task_type="regression",
        class_values=[],
        eval_label_col=None,
        temporal_by_fold=None,
        # 用空列表而非 None：Darts key builder 会无条件接收 `list(mds.temporal_keys)`，因此生产环境不会给它传入 None。
        temporal_keys=[],
        temporal_feature_names=[],
        input_lineage={"artifacts": []},
    )
    monkeypatch.setattr("utils.modeling.load_modeling_dataset", lambda *a, **k: mds)
    monkeypatch.setattr(
        "case_studies.utils.cv_window.canonical_window",
        lambda *a, **k: (date(2016, 1, 29), date(2016, 12, 30)),
    )
    return SimpleNamespace(
        case_study="fixture_case_study",
        labels=SimpleNamespace(get=lambda name, **_: SimpleNamespace(name=name, digest="d")),
    )


def _sequence_spec(library: str = "pytorch", architecture: str = "patchtst") -> dict[str, Any]:
    return {
        "family": "deep_learning",
        "label": "fwd_ret_1m",
        "seed": 42,
        "config_name": "patchtst",
        "computation": {
            "cv": HOLDOUT_CV,
            "expected_prediction_keys": {
                "digest": "the_validation_digest",
                "n_rows": 48,
                "n_folds": 2,
            },
            "model": {
                "class": architecture,
                "implementation": library,
                "objective": "regression",
                "params": {
                    "architecture": architecture,
                    "lookback": 3,
                    "batch_size": 32,
                    "checkpoint_interval": 5,
                    "n_epochs": 10,
                },
            },
            "preprocessing": {"class": "fold_train_standardization", "calendar_id": "NYSE"},
        },
    }


def _tabm_spec() -> dict[str, Any]:
    return {
        "family": "tabular_dl",
        "label": "fwd_ret_1m",
        "computation": {
            "cv": HOLDOUT_CV,
            "expected_prediction_keys": {
                "digest": "the_validation_digest",
                "n_rows": 48,
                "n_folds": 2,
            },
            "model": {
                "class": "TabMModel",
                "implementation": "pytorch",
                "objective": "regression",
                "params": {},
            },
        },
    }


def _marker_frame() -> pl.DataFrame:
    """构造真实计算不会返回的 frame，以便 digest 能标识数据来源。"""
    return pl.DataFrame(
        {"symbol": ["Z"], "timestamp": [datetime(2016, 6, 30)], "fold": [2]},
        schema={"symbol": pl.String, "timestamp": pl.Datetime, "fold": pl.Int64},
    )


def test_the_sequence_hook_writes_a_one_fold_manifest(study: Any) -> None:
    from case_studies.utils import deep_learning

    spec = _sequence_spec()
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    manifest = spec["computation"]["expected_prediction_keys"]
    assert manifest["n_folds"] == 1
    assert manifest["digest"] != "the_validation_digest"
    assert manifest["n_rows"] > 0


def test_the_sequence_hook_takes_its_keys_from_sequence_validation_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """替换规则后，hook 返回的结果也必须随之改变。"""
    from case_studies.utils import deep_learning

    marker = _marker_frame()
    monkeypatch.setattr(deep_learning, "sequence_validation_keys", lambda *a, **k: marker)

    spec = _sequence_spec()
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"] == {
        "digest": value_digest(marker, ("symbol", "timestamp", "fold")),
        "n_rows": 1,
        "n_folds": 1,
    }


def test_the_darts_branch_takes_its_keys_from_darts_validation_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """尚无已发布配置使用的分支，也必须遵循同一规则。"""
    from case_studies.utils import darts_forecasting, deep_learning

    marker = _marker_frame()
    monkeypatch.setattr(darts_forecasting, "darts_validation_keys", lambda *a, **k: marker)

    spec = _sequence_spec(library="darts", architecture="tsmixer")
    deep_learning.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"]["digest"] == value_digest(
        marker, ("symbol", "timestamp", "fold")
    )


def test_the_tabm_hook_takes_its_keys_from_tabm_expected_keys(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """尚无案例研究选择其生成 holdout 的模型族，也必须遵循同一规则。"""
    from case_studies.utils import tabular_dl

    marker = _marker_frame()
    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: marker)

    spec = _tabm_spec()
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    from case_studies.utils.artifact_digest import value_digest

    assert spec["computation"]["expected_prediction_keys"] == {
        "digest": value_digest(marker, ("symbol", "timestamp", "fold")),
        "n_rows": 1,
        "n_folds": 1,
    }


def test_the_tabm_hook_rekeys_class_weights_from_the_function_that_wrote_them(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """分类 spec 还包含另一个以 fold 为键的字段，该字段也必须同步更新。

    若 `task.imbalance.effective_class_weights_by_fold` 仍以 validation folds 为键，`validate_locked_holdout_keying` 会拒绝该 spec。
    因此，hook 若只重新设置 `expected_prediction_keys` 的键，就会生成一个能够登记、却在重建时失败的 spec。权重应由
    `_tabm_class_weights_by_fold` 生成，也就是写入 validation 权重时使用的函数，而不是再写一份相同规则；此处即用于证明这一点。
    """
    from case_studies.utils import tabular_dl

    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: _marker_frame())
    monkeypatch.setattr(tabular_dl, "_tabm_class_weights_by_fold", lambda *a, **k: {2: (0.25, 4.0)})

    spec = _tabm_spec()
    spec["computation"]["task"] = {
        "type": "classification",
        "imbalance": {
            "method": "balanced",
            "effective_class_weights_by_fold": {"0": [1.0, 1.0], "1": [2.0, 0.5]},
        },
    }
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    assert spec["computation"]["task"]["imbalance"]["effective_class_weights_by_fold"] == {
        "2": [0.25, 4.0]
    }


def test_a_regression_spec_keeps_no_class_weights_to_rekey(
    study: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """常见情况不能凭空获得该模型族从未写入的字段。"""
    from case_studies.utils import tabular_dl

    monkeypatch.setattr(tabular_dl, "_tabm_expected_keys", lambda *a, **k: _marker_frame())

    spec = _tabm_spec()
    tabular_dl.rekey_holdout_spec(study, spec, validation_spec={"computation": {"cv": {}}})

    assert "task" not in spec["computation"]
