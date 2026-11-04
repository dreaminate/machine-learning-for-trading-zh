"""案例研究共用的潜在因子工具。"""

from __future__ import annotations

# 在下方的 ml4t.* 库之前导入 torch。Torch wheel 自带的 CUDA 运行时导出了
# `cudaGetDriverEntryPointByVersion`，但依赖关系图（或 `LD_LIBRARY_PATH`）中可访问的
# 较旧系统版本 `libcudart.so.12` 并未导出该符号。若潜在因子调用栈中的同级模块先触发
# 系统 cudart 加载，之后 torch 执行 `from torch._C import *` 时就会因未定义符号而失败，
# 并在 SDF/CAE/SAE notebook 中表现为 ImportError。先导入 torch 可确保符号解析优先采用
# 其自带的 cudart。
import torch  # noqa: F401

from case_studies.utils.latent_factors.adapter import (
    LatentFactorContext,
    reconstruct_locked_request,
    resolve_model_request,
    run_resolved_request,
    validate_locked_run,
)
from case_studies.utils.latent_factors.cae import run_cae_fold
from case_studies.utils.latent_factors.cv import load_fold_extras, run_latent_factor_cv
from case_studies.utils.latent_factors.holdout import (
    holdout_training_floor,
    rekey_holdout_spec,
)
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
    "LatentFactorContext",
    "compute_managed_portfolios",
    "load_fold_extras",
    "prepare_panel_data",
    "prepare_ragged_panel_data",
    "rank_normalize_cross_section",
    "reconstruct_locked_request",
    "holdout_training_floor",
    "rekey_holdout_spec",
    "run_cae_fold",
    "run_ipca_fold",
    "run_latent_factor_cv",
    "run_pca_fold",
    "run_sae_fold",
    "run_sdf_fold",
    "resolve_model_request",
    "run_resolved_request",
    "validate_locked_run",
]
