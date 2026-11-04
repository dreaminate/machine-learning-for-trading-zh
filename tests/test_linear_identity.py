"""线性模型运行器声明的版本，以及该版本预期吸收的浮点误差。

``LINEAR_RUNNER_VERSION`` 会写入每个线性模型训练身份，用来替代 ``linear.py`` 的 SHA-256 摘要。该摘要方案行不通——一条注释就会使所有已登记的线性模型结果失效——但版本声明只有经过检查才有意义，本文件负责执行这一检查。
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Lasso, Ridge

from case_studies.utils.folds import clear_memo, prepare_raw_folds, standardized_fold
from case_studies.utils.linear import (
    DERIVED_PARAM_SIGNIFICANT_DIGITS,
    LINEAR_RUNNER_VERSION,
    _quantize_derived,
    _source_identity,
)
from utils.modeling import resolve_linear_params

from .test_folds import SPLITS, _dataset

PINNED_VERSION = 1
# 直接固定三个系数，而非其字节摘要。对 `coef_.tobytes()` 计算 SHA-256 会比较到最后一位；不同 LAPACK 上的 Ridge 求解会在最后一位产生差异。本文件曾在此处通过，却因 CI 运行器第 13 位有效数字的噪声而失败；这正是模块文档字符串说明要吸收的误差。`derived_params` 已对标量作了区分；对于数组，则使用三个浮点数和明确容差，而运行器真正改变时，系数的变动会远大于 1e-9。
PINNED_RIDGE_COEFFICIENTS = (
    0.00038760841870323333,
    -0.00026657319533138007,
    -0.0001506637077594966,
)
PINNED_LASSO_ALPHA = 0.000197181801558


@pytest.fixture(autouse=True)
def _clean_memo():
    clear_memo()
    yield
    clear_memo()


@pytest.fixture
def fold():
    return standardized_fold(prepare_raw_folds(_dataset(), SPLITS, use_cache=False)[0])


class TestQuantizingADerivedParameter:
    """本测试用于覆盖的缺陷：两条路径计算出相同的 alpha，但最后两位不一致；这会改变训练身份，而拟合本身并无变化。"""

    def test_the_two_values_that_forked_an_identity_now_agree(self) -> None:
        assert _quantize_derived(0.004286799774493045) == _quantize_derived(0.004286799774493049)

    def test_a_difference_the_fit_would_notice_survives(self) -> None:
        assert _quantize_derived(0.004286) != _quantize_derived(0.004287)

    @pytest.mark.parametrize("magnitude", [1e-9, 1e-3, 1.0, 1e3, 1e9])
    def test_the_resolution_is_relative_not_absolute(self, magnitude: float) -> None:
        """不同案例研究中的折退化阈值相差几个数量级，因此按固定小数位数舍入会让较小的 alpha 完全变为零。"""
        value = 1.234567890123456 * magnitude
        quantized = _quantize_derived(value)

        assert quantized != 0.0
        assert abs(quantized - value) / value < 10.0 ** -(DERIVED_PARAM_SIGNIFICANT_DIGITS - 1)

    def test_values_that_are_not_derived_floats_pass_through(self) -> None:
        assert _quantize_derived(0.0) == 0.0
        assert _quantize_derived(42) == 42
        assert _quantize_derived("auto") == "auto"
        assert _quantize_derived(None) is None

    def test_a_non_finite_value_is_not_rounded(self) -> None:
        assert np.isnan(_quantize_derived(float("nan")))
        assert np.isinf(_quantize_derived(float("inf")))


class TestWhatEntersTheIdentity:
    def test_the_identity_declares_versions_rather_than_source_digests(self) -> None:
        """若这里出现 64 位十六进制字符串，就意味着源文件哈希方案又回来了。"""
        identity = _source_identity()

        assert identity["linear_runner"] == LINEAR_RUNNER_VERSION
        assert not any(isinstance(value, str) and len(value) == 64 for value in identity.values())

    def test_it_covers_both_the_runner_and_the_shared_preparation(self) -> None:
        """数据准备逻辑位于本模块之外，但决定了每次拟合所接收的数组。"""
        assert {"linear_runner", "fold_preparation", "preprocessing"} <= set(_source_identity())


class TestTheDeclaredVersion:
    """若下方任一固定结果发生变化，说明线性模型运行器产出的结果已不同于当前版本下所有已登记记录所代表的结果。请提升 ``LINEAR_RUNNER_VERSION``，并在同一提交中更新这些固定结果。"""

    def test_the_declared_version_matches_what_this_file_pins(self) -> None:
        assert LINEAR_RUNNER_VERSION == PINNED_VERSION

    def test_a_fixed_alpha_fit_reproduces_its_pinned_coefficients(self, fold) -> None:
        model = Ridge(alpha=1.0, random_state=42).fit(fold["X_train"], fold["y_train"])

        np.testing.assert_allclose(
            model.coef_,
            PINNED_RIDGE_COEFFICIENTS,
            rtol=1e-9,
            err_msg=(
                "the linear runner now fits different coefficients; bump "
                "LINEAR_RUNNER_VERSION in case_studies/utils/linear.py and update this pin "
                "in the same commit"
            ),
        )

    def test_a_derived_alpha_reproduces_its_pinned_value(self, fold) -> None:
        config = {"model_class": "Lasso", "params": {"alpha_frac": 0.5}}
        resolved = resolve_linear_params(config, fold["X_train"], fold["y_train"])

        assert _quantize_derived(resolved["alpha"]) == PINNED_LASSO_ALPHA

    def test_the_quantized_alpha_is_what_the_estimator_is_given(self, fold) -> None:
        """已记录的身份必须描述实际拟合的模型，而非相邻模型。"""
        config = {"model_class": "Lasso", "params": {"alpha_frac": 0.5}}
        resolved = resolve_linear_params(config, fold["X_train"], fold["y_train"])
        quantized = _quantize_derived(resolved["alpha"])

        model = Lasso(alpha=quantized).fit(fold["X_train"], fold["y_train"])

        assert model.get_params()["alpha"] == quantized
