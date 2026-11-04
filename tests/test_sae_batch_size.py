"""SAE 以 minibatch 方式拟合，是因为 runner 声明了批量大小，而非库默认提供了该设置。

``SAEConfig.batch_size`` 默认为 ``None``，训练循环会将其解释为一个批次包含整个训练窗口。在日频股票 panel 上，这意味着一次梯度更新要处理
约 25 万行，会耗尽一张 24 GB 显卡；因此 SAE 根本无法在生产宽度下运行。这从来不是关于梯度估计的选择：``run_cae_fold`` 一直会传入
``batch_size``，而它的配对函数 ``run_sae_fold`` 却没有传入任何值。

这些测试固定的是最终传到模型的值，而非调用中是否出现该关键字；因为从调用点看，一个被接受后却丢弃的参数与正常生效的参数并无区别。
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from case_studies.utils.latent_factors import sae
from case_studies.utils.latent_factors.library_bridge import SAEConfig


def test_the_runner_declares_a_batch_size_rather_than_inheriting_none() -> None:
    """这一对函数都传入该参数，不会将其留给库的默认值处理。"""
    sae_default = inspect.signature(sae.run_sae_fold).parameters["batch_size"].default
    assert isinstance(sae_default, int) and sae_default > 0

    from case_studies.utils.latent_factors import cae

    cae_default = inspect.signature(cae.run_cae_fold).parameters["batch_size"].default
    assert sae_default == cae_default, "the pair should agree unless a case study overrides"

    # 此处要覆盖的是库自己的默认值；若它将来不再是 None，应重新审视此测试，而非不加判断地保留。
    assert SAEConfig.batch_size is None or SAEConfig().batch_size is None


def test_the_declared_batch_size_reaches_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """从调用点看，一个被接受却从未转发的参数与正常参数没有区别。"""
    from case_studies.utils.latent_factors import library_bridge

    seen: dict = {}

    class _Spy:
        def __init__(self, config):
            seen["batch_size"] = config.batch_size

    monkeypatch.setattr(library_bridge, "SAEModel", _Spy)
    monkeypatch.setattr(
        library_bridge,
        "_run_checkpointed_signal_pipeline",
        lambda **kw: {"checkpoint_predictions": {}},
    )

    rng = np.random.default_rng(0)
    chars = rng.normal(size=(4, 6, 3)).astype(np.float32)
    rets = rng.normal(size=(4, 6)).astype(np.float32)

    # 经由 adapter 调用的 runner `run_sae_fold` 进行测试，而不是直接调用 bridge。
    # 本文件要防止的回归是 runner 没有转发该值，问题发生在 bridge 上一层；从 bridge 开始的测试无法发现它。
    sae.run_sae_fold(chars, rets, chars, rets, 5, batch_size=4096)

    assert seen["batch_size"] == 4096
