"""在带日期的横截面数据上训练条件自编码器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from case_studies.utils.latent_factors.common import TaskType
from case_studies.utils.latent_factors.library_bridge import run_cae_fold_with_library

# 当本模块的变化会改变拟合后的 CAE 结果时递增版本号。它通过
# `adapter._source_identity` 进入每个 CAE 训练身份；该函数声明模块行为，而不对这些
# 字节计算哈希，原因见该函数说明。


def run_cae_fold(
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
    n_ensemble: int = 1,
    hidden_units: tuple[int, ...] = (32,),
    lambda_l1: float = 1e-4,
    batch_size: int = 10_000,
    lr: float = 1e-3,
    task_type: TaskType = "regression",
    seed: int = 42,
    device: str = "cpu",
    log_fn=print,
    artifact_dir: Path | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """训练 CAE，并根据所请求的检查点网格生成预测。"""
    del log_fn
    return run_cae_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_factors=n_factors,
        factor_returns_train=factor_returns_train,
        n_epochs=n_epochs,
        checkpoint_interval=checkpoint_interval,
        checkpoint_epochs=checkpoint_epochs,
        n_ensemble=n_ensemble,
        hidden_units=hidden_units,
        lambda_l1=lambda_l1,
        batch_size=batch_size,
        lr=lr,
        task_type=task_type,
        seed=seed,
        device=device,
        artifact_dir=artifact_dir,
    )
