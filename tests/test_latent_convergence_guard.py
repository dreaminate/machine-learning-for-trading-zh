"""每次迭代式潜在因子拟合都会记录收敛判定；未收敛的总体会被运行器拒绝。

`_require_ipca_convergence` 会读取 ``converged`` 标记，但此前只有 ``library_bridge`` 的 IPCA 分支会写入该标记。SDF、CAE 和 SAE 分支没有写入，因此即使拟合从未完成识别，运行仍会登记，预测也会加入总体；`require_complete` 和笔记本中的 IC 表格都会通过，故障发生时并不可见。

不同模型的判定内容并不相同，本测试会分别说明。IPCA 会报告交替最小二乘是否在 ``tol`` 范围内收敛。三个梯度下降模型没有这类容差——短轮次拟合中，SAE 的训练损失在最后一步经常上升——因此这些模型可检查的是拟合是否得到有限的最终目标值；SDF 还须检查最终 Sharpe 是否有限。delta 会作为诊断信息记录，但有意不将其用作门控条件。
"""

from __future__ import annotations

import numpy as np
import pytest

from case_studies.utils.latent_factors import library_bridge
from case_studies.utils.latent_factors.cv import _require_fit_convergence


def _panel(seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    chars_train = rng.normal(size=(24, 6, 3)).astype(np.float32)
    returns_train = (rng.normal(size=(24, 6)) * 0.01).astype(np.float32)
    chars_val = rng.normal(size=(8, 6, 3)).astype(np.float32)
    returns_val = (rng.normal(size=(8, 6)) * 0.01).astype(np.float32)
    return chars_train, returns_train, chars_val, returns_val


def test_a_diverged_tail_is_not_hidden_by_an_earlier_finite_objective() -> None:
    """最终目标值是最后记录的目标值，而非最后一个有限值。

    `_latest_sdf_sharpe` 会向前回溯以寻找有限值，因此运行到 NaN 的拟合会报告发散前的 Sharpe。若收敛判定也采用相同做法，就会将该拟合判为收敛，与实际情况相反。
    """
    history = [
        {"epoch": 1.0, "train_loss": 0.5},
        {"epoch": 2.0, "train_loss": 0.4},
        {"epoch": 3.0, "train_loss": float("nan")},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is False
    assert np.isnan(determination["terminal_objective"])
    assert determination["iterations"] == 3


def test_the_cae_validation_summary_entry_is_not_the_terminal_objective() -> None:
    """CAE 会在各检查点条目之后追加一个 ``validation_best`` 条目；该条目包含 ``val_loss``，而没有 ``train_loss``。若从最后一个条目读取目标值，就会报告所有 CAE 拟合均未产生目标值。"""
    history = [
        {"epoch": 5.0, "train_loss": 0.3},
        {"epoch": 10.0, "train_loss": 0.2},
        {"epoch": 0.0, "checkpoint": "validation_best", "val_loss": 0.1},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is True
    assert determination["terminal_objective"] == pytest.approx(0.2)
    assert determination["objective_delta"] == pytest.approx(-0.1)
    assert determination["iterations"] == 2


def test_a_rising_objective_still_converges() -> None:
    """短轮次 SAE 拟合的最终损失高于前一步。若按损失变化量设置门槛，就会拒绝本来有效的拟合，因此只记录 delta，不将其用作门控条件。"""
    history = [
        {"epoch": 1.0, "train_loss": 1.61},
        {"epoch": 2.0, "train_loss": 1.44},
        {"epoch": 3.0, "train_loss": 1.64},
    ]
    determination = library_bridge.fit_convergence(history)
    assert determination["converged"] is True
    assert determination["objective_delta"] == pytest.approx(0.2)


def test_an_empty_history_never_converges() -> None:
    determination = library_bridge.fit_convergence([])
    assert determination["converged"] is False
    assert determination["terminal_objective"] is None
    assert determination["objective_delta"] is None
    assert determination["iterations"] == 0


def test_the_sdf_criterion_also_requires_a_finite_terminal_sharpe() -> None:
    """若损失有限而 Sharpe 非有限，则拟合所报告的该项统计量不存在。同一历史记录仍会通过未检查 Sharpe 的判定条件。"""
    history = [
        {"epoch": 1.0, "phase": "conditional", "train_loss": 0.4, "train_sharpe": 0.2},
        {"epoch": 2.0, "phase": "conditional", "train_loss": 0.3, "train_sharpe": float("nan")},
    ]
    assert library_bridge.fit_convergence(history, require_finite_sharpe=True)["converged"] is False
    assert library_bridge.fit_convergence(history)["converged"] is True


def test_a_real_sdf_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_sdf_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_epochs_unc=3,
        n_epochs_moment=2,
        n_epochs_cond=3,
        checkpoint_epochs=[3],
        beta_n_epochs=3,
        beta_checkpoint_epochs=[3],
        beta_default_checkpoint=3,
        output_mode="weights",
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective_and_sharpe"
    assert np.isfinite(extras["terminal_objective"])
    assert np.isfinite(extras["terminal_sharpe"])
    assert extras["iterations"] == 6


def test_a_real_cae_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_cae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_factors=2,
        n_epochs=3,
        checkpoint_interval=None,
        checkpoint_epochs=[3],
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective"
    assert np.isfinite(extras["terminal_objective"])


def test_a_real_sae_fit_records_its_convergence_determination() -> None:
    chars_train, returns_train, chars_val, returns_val = _panel()
    _, extras = library_bridge.run_sae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_epochs=3,
        checkpoint_interval=None,
        checkpoint_epochs=[3],
        seed=1,
    )
    assert extras["converged"] is True
    assert extras["convergence_criterion"] == "finite_terminal_objective"
    assert np.isfinite(extras["terminal_objective"])


@pytest.mark.parametrize("model_name", ["sdf", "cae", "sae", "ipca"])
def test_the_guard_refuses_a_cohort_a_fold_did_not_converge_in(model_name: str) -> None:
    with pytest.raises(RuntimeError, match=r"folds \[2\].*refusing to register"):
        _require_fit_convergence(
            model_name,
            [{"fold_id": 1, "converged": True}, {"fold_id": 2, "converged": False}],
        )


@pytest.mark.parametrize("model_name", ["sdf", "cae", "sae"])
def test_the_guard_refuses_a_cohort_that_recorded_no_determination(model_name: str) -> None:
    """运行器若停止写入标记，就必须明确失败，不能悄然失去保护。IPCA 除外：该分支会将标记缺失视为拟合未收敛，历史附加结果也正是按这一解释写入的。"""
    with pytest.raises(RuntimeError, match="no convergence determination"):
        _require_fit_convergence(model_name, [{"fold_id": 0}])


def test_the_guard_leaves_pca_alone() -> None:
    """PCA 是确定性分解，不存在需要收敛的迭代，因此不会记录收敛判定，也不应要求其提供判定。"""
    _require_fit_convergence("pca", [{"fold_id": 0}])


def test_the_determination_never_reaches_the_training_identity() -> None:
    """收敛判定说明拟合结果如何，而不说明拟合了什么。

    `computation` 会整体参与哈希，因此写入其中的键会改变所有注册表中的每条已登记记录的哈希。`_apply_latent_factor_runtime_spec` 会从首折附加字段中复制固定允许列表，而判定信息的键都不在其中。本测试固定这一点，因为若添加该键，就会导致四个案例研究重新拟合，而非仅增加诊断信息。
    """
    from case_studies.utils.latent_factors.cv import _apply_latent_factor_runtime_spec

    determination = library_bridge.fit_convergence(
        [{"epoch": 1.0, "train_loss": 0.4, "train_sharpe": 0.2}],
        require_finite_sharpe=True,
    )

    def _spec(fold_extras: list[dict]) -> dict:
        return _apply_latent_factor_runtime_spec(
            spec={
                "family": "latent_factors",
                "config_name": "sdf",
                "label": "fwd_ret_1m",
                "params": {"n_factors": 3},
                "seed": 42,
            },
            model_name="sdf",
            n_factors=3,
            n_epochs=2,
            model_kwargs={},
            fold_extras=fold_extras,
            feature_names=["a", "b"],
            splits=[{"fold": 0}],
            task_type="regression",
            class_values=None,
            eval_label_col=None,
            input_digest="deadbeef",
            macro_digest=None,
            runtime_spec={"device": "cpu"},
        )

    base = {"fold_id": 0, "checkpoint_epochs": [0, 5], "output_mode": "weights"}
    assert _spec([base]) == _spec([{**base, **determination}])
