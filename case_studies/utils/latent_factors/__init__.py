"""供各案例共用的潜在因子工具。"""

from __future__ import annotations

# 必须先于下方 ml4t.* 库导入 torch。torch wheel 自带的 CUDA runtime 会导出
# `cudaGetDriverEntryPointByVersion`，但依赖图或 `LD_LIBRARY_PATH` 可访问的
# 旧版系统 `libcudart.so.12` 不包含该符号。若潜在因子栈中的相邻导入先加载
# 系统 cudart，随后执行 torch 的 `from torch._C import *` 会因未定义符号失败，
# 并在 SDF、CAE、SAE notebook 中表现为 ImportError。预先导入 torch 可确保
# 优先解析其自带 cudart
import torch  # noqa: F401

from case_studies.utils.latent_factors.cae import run_cae_fold
from case_studies.utils.latent_factors.cv import load_fold_extras, run_latent_factor_cv
from case_studies.utils.latent_factors.ipca import run_ipca_fold
from case_studies.utils.latent_factors.panel import (
    compute_managed_portfolios,
    prepare_panel_data,
    prepare_ragged_panel_data,
    rank_normalize_cross_section,
)
from case_studies.utils.latent_factors.pca import run_pca_fold
from case_studies.utils.latent_factors.sae import run_sae_fold
from case_studies.utils.latent_factors.sdf import run_sdf_fold

EXPENSIVE_MODELS = frozenset({"sdf", "cae", "sae"})

__all__ = [
    "EXPENSIVE_MODELS",
    "compute_managed_portfolios",
    "load_fold_extras",
    "prepare_panel_data",
    "prepare_ragged_panel_data",
    "rank_normalize_cross_section",
    "run_cae_fold",
    "run_ipca_fold",
    "run_latent_factor_cv",
    "run_pca_fold",
    "run_sae_fold",
    "run_sdf_fold",
]
