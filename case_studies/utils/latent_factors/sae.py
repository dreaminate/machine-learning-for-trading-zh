"""在带日期的横截面数据上训练监督自编码器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from case_studies.utils.latent_factors.common import TaskType
from case_studies.utils.latent_factors.library_bridge import run_sae_fold_with_library

# 当本模块的变化会改变拟合后的 SAE 结果时递增版本号。它通过
# `adapter._source_identity` 进入每个 SAE 训练身份；该函数声明模块行为，而不对这些
# 字节计算哈希，原因见该函数说明。


def run_sae_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    factor_returns_train: np.ndarray | None = None,
    n_epochs: int = 50,
    checkpoint_interval: int | None = 5,
    checkpoint_epochs: list[int] | None = None,
    lr: float = 1e-4,
    bottleneck_dim: int = 96,
    aux_hidden_dim: int = 96,
    main_hidden_units: list[int] | None = None,
    hidden_units: list[int] | None = None,
    dropout_rates: list[float] | None = None,
    noise_std: float = 0.035,
    alpha: float = 1.0,
    aux_weight: float = 1.0,
    batch_size: int = 10_000,
    task_type: TaskType = "regression",
    seed: int = 42,
    device: str = "cpu",
    log_fn=print,
    artifact_dir: Path | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """训练 SAE，并在所请求的检查点网格上生成预测。

    ``batch_size`` 在此显式声明，而非交由库决定；其默认值与同系列的
    ``run_cae_fold`` 相同。此运行器过去省略了该参数，而 ``SAEConfig.batch_size`` 默认
    为 ``None``；训练循环会将其解释为整个训练窗口只分一个批次。在日频股票面板上，这
    相当于约 25 万行，会耗尽 24 GB 显卡的显存。这并非对梯度估计作出的决定，而是这一组
    接口中唯一没有传入的参数。案例研究若要使用不同取值，应在
    ``modeling.latent_factors.model_kwargs.sae`` 下声明。该值会与其他模型参数一样沿相同
    路径传入拟合，并一并纳入训练身份的哈希。
    """
    # 为与 PCA/IPCA/CAE/SDF 保持一致，`n_factors` 属于运行器 API 约定；但 SAE 没有
    # n_factors 参数，对应作用由 `bottleneck_dim` 承担。
    del log_fn, n_factors
    return run_sae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        factor_returns_train=factor_returns_train,
        n_epochs=n_epochs,
        checkpoint_interval=checkpoint_interval,
        checkpoint_epochs=checkpoint_epochs,
        lr=lr,
        bottleneck_dim=bottleneck_dim,
        aux_hidden_dim=aux_hidden_dim,
        main_hidden_units=main_hidden_units,
        hidden_units=hidden_units,
        dropout_rates=dropout_rates,
        noise_std=noise_std,
        alpha=alpha,
        aux_weight=aux_weight,
        batch_size=batch_size,
        task_type=task_type,
        seed=seed,
        device=device,
        artifact_dir=artifact_dir,
    )
