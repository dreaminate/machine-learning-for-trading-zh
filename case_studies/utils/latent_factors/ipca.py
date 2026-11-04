"""对带日期的横截面数据进行工具变量主成分分析。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ml4t.models.configs import IPCAConfig

from case_studies.utils.latent_factors.library_bridge import run_ipca_fold_with_library

# 当本模块的变化会改变拟合后的 IPCA 结果时递增版本号。它通过
# `adapter._source_identity` 纳入每个 IPCA 训练身份；该函数声明行为版本，而不对这些
# 字节计算哈希，原因见该函数说明。


def run_ipca_fold(
    chars_train: np.ndarray,
    returns_train: np.ndarray,
    chars_val: np.ndarray,
    returns_val: np.ndarray,
    n_factors: int,
    *,
    max_iter: int = IPCAConfig().max_iter,
    tol: float = 1e-6,
    factor_ridge: float = 1e-6,
    gamma_ridge: float = 1e-6,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在不平衡的带日期横截面上拟合 IPCA，并使用训练集风险溢价进行预测。"""
    return run_ipca_fold_with_library(
        chars_train,
        returns_train,
        chars_val,
        returns_val,
        n_factors=n_factors,
        max_iter=max_iter,
        tol=tol,
        factor_ridge=factor_ridge,
        gamma_ridge=gamma_ridge,
        artifact_dir=artifact_dir,
    )
