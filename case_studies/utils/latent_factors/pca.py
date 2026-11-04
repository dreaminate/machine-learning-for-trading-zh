"""持久 ID 数据集的收益面板 PCA 基准模型。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from case_studies.utils.latent_factors.library_bridge import run_pca_fold_with_library

# 当本模块的变化会改变拟合后的 PCA 结果时递增版本号。它通过
# `adapter._source_identity` 纳入每个 PCA 训练身份；该函数声明行为版本，而不对这些
# 字节计算哈希，原因见该函数说明。


def run_pca_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在训练收益面板上拟合 PCA，并生成预期收益预测。"""
    del chars_train, chars_val
    return run_pca_fold_with_library(
        returns_train,
        returns_val,
        n_factors=n_factors,
        artifact_dir=artifact_dir,
    )
