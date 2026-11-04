"""潜在因子运行器声明的版本，以及这些版本所代表的拟合结果。

``LATENT_ADAPTER_VERSION`` 和五个逐模型版本会写入每个潜在因子训练身份，用来替代十四个文件的 SHA-256 摘要。该摘要方案有两方面的问题：``panel.py`` 中的一条注释就会使所有已登记的潜在因子运行失效；同时它还将各模型耦合在一起，因此 SAE 改动也会触发 IPCA 重新拟合。只有经过检查的版本声明才有意义，本文件负责执行这一检查。

下方通过拟合结果固定 PCA、IPCA、CAE 和 SAE。SDF 没有这样做：在编写本测试时，拟合成本仍高到不适合放进单元测试。因此，SDF 虽然声明了版本且能被分派，但其行为并未固定，若发生静默变化，本测试不会失败。
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from case_studies.utils.latent_factors.adapter import _source_identity
from case_studies.utils.latent_factors.cae import run_cae_fold
from case_studies.utils.latent_factors.cv import (
    _MODEL_RUNNERS,
    _apply_latent_factor_runtime_spec,
)
from case_studies.utils.latent_factors.ipca import run_ipca_fold
from case_studies.utils.latent_factors.pca import run_pca_fold
from case_studies.utils.latent_factors.sae import run_sae_fold
from case_studies.utils.latent_factors.versions import (
    LATENT_ADAPTER_VERSION,
    LATENT_MODEL_VERSIONS,
    latent_model_version,
)

PINNED_VERSIONS = {
    "latent_adapter": 1,
    "pca": 1,
    "ipca": 1,
    "cae": 1,
    "sae": 2,
    "sdf": 1,
}
PINNED_IPCA_PREDICTIONS = "0be530a116515880"
PINNED_CAE_PREDICTIONS = "82a8721e8c074459"
PINNED_SAE_PREDICTIONS = "01594687acc5416c"
SAE_BATCH = 64

N_DATES, N_ASSETS, N_CHARS, N_FACTORS = 24, 12, 4, 2


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]


@pytest.fixture
def panel() -> dict[str, np.ndarray]:
    """小型均衡面板；其形状只需保持固定即可。"""
    rng = np.random.default_rng(0)
    loadings = rng.standard_normal((N_CHARS, N_FACTORS))

    def block(n_dates: int) -> tuple[np.ndarray, np.ndarray]:
        chars = rng.standard_normal((n_dates, N_ASSETS, N_CHARS))
        factors = rng.standard_normal((n_dates, N_FACTORS))
        returns = np.einsum("tnc,cf,tf->tn", chars, loadings, factors)
        return chars, returns + 0.1 * rng.standard_normal((n_dates, N_ASSETS))

    chars_train, returns_train = block(N_DATES)
    chars_val, returns_val = block(N_DATES // 2)
    return {
        "chars_train": chars_train,
        "returns_train": returns_train,
        "chars_val": chars_val,
        "returns_val": returns_val,
    }


class TestWhatEntersTheIdentity:
    def test_the_identity_declares_versions_rather_than_source_digests(self) -> None:
        """若这里出现 64 位十六进制字符串，就意味着源文件哈希方案又回来了。"""
        identity = _source_identity("pca")

        assert identity["latent_adapter"] == LATENT_ADAPTER_VERSION
        assert not any(isinstance(value, str) and len(value) == 64 for value in identity.values())

    def test_it_covers_the_shared_machinery_and_the_one_model_being_fitted(self) -> None:
        assert set(_source_identity("ipca")) == {"latent_adapter", "latent_model"}

    def test_every_model_the_runner_dispatches_to_declares_a_version(self) -> None:
        """若 `_MODEL_RUNNERS` 可调用的模型没有声明版本，那么其拟合所用的身份信息就无法描述该模型。"""
        for model_name in _MODEL_RUNNERS:
            assert isinstance(latent_model_version(model_name), int)

    def test_an_undeclared_model_is_refused_rather_than_given_a_default(self) -> None:
        with pytest.raises(KeyError):
            latent_model_version("no_such_model")

    def test_bumping_one_models_version_leaves_the_others_untouched(self, monkeypatch) -> None:
        """此测试替代的旧问题：对十四个文件计算同一个摘要，导致修改 sae.py 也会改变所有 IPCA 身份。重点不在于两个模型使用不同版本号，而在于修改一个模型时，只改变该模型自身的身份。"""
        before = {name: _source_identity(name) for name in _MODEL_RUNNERS}
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)
        after = {name: _source_identity(name) for name in _MODEL_RUNNERS}

        assert after["sae"] != before["sae"]
        assert {k: v for k, v in after.items() if k != "sae"} == {
            k: v for k, v in before.items() if k != "sae"
        }


class TestTheDeclaredVersions:
    """若下方的固定结果发生变化，说明该运行器产出的结果已不同于当前版本下所有已登记记录所代表的结果。请在模型自身模块中提升版本常量，并在同一提交中更新固定结果。"""

    def test_the_declared_versions_match_what_this_file_pins(self) -> None:
        assert PINNED_VERSIONS["latent_adapter"] == LATENT_ADAPTER_VERSION
        assert PINNED_VERSIONS["pca"] == LATENT_MODEL_VERSIONS["pca"]
        assert PINNED_VERSIONS["ipca"] == LATENT_MODEL_VERSIONS["ipca"]
        assert PINNED_VERSIONS["cae"] == LATENT_MODEL_VERSIONS["cae"]
        assert PINNED_VERSIONS["sae"] == LATENT_MODEL_VERSIONS["sae"]
        assert PINNED_VERSIONS["sdf"] == LATENT_MODEL_VERSIONS["sdf"]

    def test_pca_forecasts_no_cross_section_on_a_zero_mean_panel(self, panel) -> None:
        """PCA 没有固定摘要，因为在此夹具上没有值得固定的结果。

        实测结果：每个预测值都不超过 5.3e-17，整个预测只是同一行的重复，标准差为 3.1e-17。这是浮点舍入误差，而非实际预测；结果本身是正确的——`ExpandingMeanFactorForecaster` 预测训练因子收益的均值，而夹具中的因子来自均值为零的正态分布，因此每项资产的预期收益按构造即为零。

        直到 2026-08-25，本测试一直固定这一微小结果的摘要。它在此工作树中通过，但在 `test-unit-image` 中因 `'46f3b4d94810ba1f' == '4d62f4ceefc58141'` 而失败。这正是固定无有效信号的数值会遇到的问题：在 1e-17 的量级，每一位都由累积舍入误差决定，因此不同 BLAS 实现无法得到一致结果，而且双方都没有错。此外，这种固定结果也无法发现运行器改动，因为预测出不同零值的运行器看起来会与预测出相同零值的运行器完全一致。

        因此，此处改为断言流水线实际承诺的行为：能够运行、结果可复现、形状与掩码正确，并且不会预测横截面收益。若给夹具因子设置非零均值，就会产生值得固定的真实预测；但这也会改变本文件中的其他所有固定结果，因此不作此修改。
        """
        predictions, _ = run_pca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
        )
        again, _ = run_pca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
        )
        array = np.asarray(predictions)

        assert np.array_equal(array, np.asarray(again), equal_nan=True), (
            "two PCA fits on one panel disagree, so LATENT_MODEL_VERSIONS['pca'] does not stand "
            "for a reproducible fit"
        )
        assert array.shape == panel["returns_val"].shape
        assert np.isfinite(array).all(), (
            "returns_val is finite throughout, so no prediction may be NaN"
        )
        assert np.abs(array).max() < 1e-9, (
            "PCA now forecasts a non-zero cross-section on a zero-mean factor panel. "
            "Either the forecaster stopped predicting the mean training factor return, "
            "or the fixture stopped drawing zero-mean factors - both change what every "
            "other pin in this file measures"
        )

    def test_ipca_reproduces_its_pinned_predictions(self, panel) -> None:
        predictions, _ = run_ipca_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            max_iter=20,
        )

        assert _digest(np.asarray(predictions)) == PINNED_IPCA_PREDICTIONS, (
            "the IPCA runner now fits a different result; bump LATENT_MODEL_VERSIONS['ipca'] in "
            "case_studies/utils/latent_factors/ipca.py and update this pin in the same commit"
        )

    def test_cae_reproduces_its_pinned_predictions(self, panel) -> None:
        """神经网络运行器通过 `library_bridge` 调用库，因此本测试既覆盖模型，也覆盖桥接层的关键字参数；此前 SAE 正是在这里丢失了 `batch_size`，导致它将整个面板作为一个批次进行训练。"""
        checkpoints, _ = run_cae_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            n_epochs=2,
            checkpoint_interval=1,
            device="cpu",
            seed=42,
        )

        stacked = np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])
        assert _digest(stacked) == PINNED_CAE_PREDICTIONS, (
            "the CAE runner now fits a different result; bump LATENT_MODEL_VERSIONS['cae'] in "
            "case_studies/utils/latent_factors/cae.py and update this pin in the same commit"
        )

    def test_sae_reproduces_its_pinned_predictions(self, panel) -> None:
        checkpoints, _ = run_sae_fold(
            panel["chars_train"],
            panel["returns_train"],
            panel["chars_val"],
            panel["returns_val"],
            N_FACTORS,
            n_epochs=2,
            checkpoint_interval=1,
            batch_size=SAE_BATCH,
            device="cpu",
            seed=42,
        )

        stacked = np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])
        assert _digest(stacked) == PINNED_SAE_PREDICTIONS, (
            "the SAE runner now fits a different result; bump LATENT_MODEL_VERSIONS['sae'] in "
            "case_studies/utils/latent_factors/sae.py and update this pin in the same commit"
        )

    def test_the_sae_batch_size_reaches_the_library(self, panel) -> None:
        """SAE 配置项停在 2 的原因：`run_sae_fold_with_library` 构建 `SAEConfig` 时没有传入 `batch_size`，因此使用了库默认值 `None`，将整个面板作为一个批次训练；单个折就会分配 21.72 GiB，并在 24 GB 显卡上发生 OOM。仅固定预测结果无法发现再次遗漏该参数，因为此面板小于默认批次，两种设置下的训练结果会相同。真正能确保该关键字传递的，是要求两种批次大小产生不同结果。"""

        def fit(batch_size: int) -> np.ndarray:
            checkpoints, _ = run_sae_fold(
                panel["chars_train"],
                panel["returns_train"],
                panel["chars_val"],
                panel["returns_val"],
                N_FACTORS,
                n_epochs=2,
                checkpoint_interval=1,
                batch_size=batch_size,
                device="cpu",
                seed=42,
            )
            return np.concatenate([np.asarray(checkpoints[e]) for e in sorted(checkpoints)])

        minibatched = fit(SAE_BATCH)
        full_panel = fit(10 * N_DATES * N_ASSETS)

        assert not np.allclose(minibatched, full_panel), (
            "minibatched and full-batch SAE fits agree, so `batch_size` is not reaching the "
            "library and the OOM this guards against is back"
        )


class TestBothRegistrationPathsAgree:
    """潜在因子拟合可通过两条路径进入注册表；声明的版本必须同时写入两条路径才有意义。迁移后的路径经过 `adapter._source_identity`；旧版 `run_case_study_model` 路径则在 `_apply_latent_factor_runtime_spec` 中构建规格，但其中既没有运行器版本，也没有 `batch_size`。沿旧路径运行的笔记本会匹配版本提升前的训练哈希，并从缓存中读取旧的全批次 SAE 预测，而不会重新拟合；因此版本提升恰恰在最需要发挥作用的地方失效。"""

    @staticmethod
    def _legacy_spec(model_name: str, **model_kwargs):
        return _apply_latent_factor_runtime_spec(
            spec={
                "family": "latent_factors",
                "config_name": model_name,
                "label": "fwd_ret_1m",
                "params": {"n_factors": N_FACTORS},
                "seed": 42,
            },
            model_name=model_name,
            n_factors=N_FACTORS,
            n_epochs=2,
            model_kwargs=model_kwargs,
            fold_extras=[],
            feature_names=["a", "b"],
            splits=[{"fold": 0}],
            task_type="regression",
            class_values=None,
            eval_label_col=None,
            input_digest="deadbeef",
            macro_digest=None,
            runtime_spec={"device": "cpu"},
        )

    def test_the_legacy_path_records_the_declared_runner_version(self) -> None:
        spec = self._legacy_spec("sae")

        assert spec["params"]["runner_version"] == latent_model_version("sae")

    def test_a_version_bump_moves_the_legacy_spec(self, monkeypatch) -> None:
        before = self._legacy_spec("sae")
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)
        after = self._legacy_spec("sae")

        assert before != after, (
            "a runner version bump does not reach the legacy registration path, so a notebook on "
            "it would reuse pre-bump predictions from cache instead of refitting"
        )

    def test_a_version_bump_moves_both_paths_together(self, monkeypatch) -> None:
        """版本声明之所以有效，取决于这一性质：两条路径都不能漏掉版本提升。"""
        migrated_before, legacy_before = _source_identity("sae"), self._legacy_spec("sae")
        monkeypatch.setitem(LATENT_MODEL_VERSIONS, "sae", LATENT_MODEL_VERSIONS["sae"] + 1)

        assert _source_identity("sae") != migrated_before
        assert self._legacy_spec("sae") != legacy_before

    def test_the_legacy_path_separates_batch_sizes(self) -> None:
        """`batch_size` 会改变梯度，因此它属于身份信息，而非运行时细节。出于同样原因，上方受 IPCA 求解器控制的参数也纳入了身份。"""
        assert self._legacy_spec("sae", batch_size=64) != self._legacy_spec("sae", batch_size=512)
