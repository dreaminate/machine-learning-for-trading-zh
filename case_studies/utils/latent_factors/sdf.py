"""在带日期的横截面数据上训练随机贴现因子网络。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from case_studies.utils.latent_factors.library_bridge import run_sdf_fold_with_library

SDFOutputMode = Literal["weights", "expected_returns", "beta_network"]


# 当本模块的变化会改变拟合后的 SDF 结果时递增版本号。它通过
# `adapter._source_identity` 进入每个 SDF 训练身份；该函数声明模块行为，而不对这些
# 字节计算哈希，原因见该函数说明。


def run_sdf_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    *,
    macro_train: np.ndarray | None = None,
    macro_val: np.ndarray | None = None,
    n_factors: int = 5,
    state_dim_sdf: int = 4,
    state_dim_moment: int = 32,
    hidden_dim: int = 64,
    n_instruments: int = 8,
    dropout: float = 0.05,
    n_epochs_unc: int = 256,
    n_epochs_moment: int = 64,
    n_epochs_cond: int = 1024,
    checkpoint_interval: int | None = None,
    checkpoint_epochs: list[int] | None = None,
    beta_n_epochs: int = 256,
    beta_checkpoint_interval: int | None = None,
    beta_checkpoint_epochs: list[int] | None = None,
    beta_default_checkpoint: int | None = None,
    output_mode: SDFOutputMode = "beta_network",
    expected_return_mapper: str = "linear",
    burn_in_epochs: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    log_fn=print,
    seed: int = 42,
    device: str = "cpu",
    artifact_dir: Path | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """训练 SDF 网络并生成各检查点的预测。"""
    del n_factors, log_fn
    return run_sdf_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        macro_train=macro_train,
        macro_val=macro_val,
        state_dim_sdf=state_dim_sdf,
        state_dim_moment=state_dim_moment,
        hidden_dim=hidden_dim,
        n_instruments=n_instruments,
        dropout=dropout,
        n_epochs_unc=n_epochs_unc,
        n_epochs_moment=n_epochs_moment,
        n_epochs_cond=n_epochs_cond,
        checkpoint_interval=checkpoint_interval,
        checkpoint_epochs=checkpoint_epochs,
        beta_n_epochs=beta_n_epochs,
        beta_checkpoint_interval=beta_checkpoint_interval,
        beta_checkpoint_epochs=beta_checkpoint_epochs,
        beta_default_checkpoint=beta_default_checkpoint,
        output_mode=output_mode,
        expected_return_mapper=expected_return_mapper,
        burn_in_epochs=burn_in_epochs,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        artifact_dir=artifact_dir,
    )
