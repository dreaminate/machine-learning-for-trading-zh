"""第 13 章案例研究模板共用的深度学习流水线基础设施。

提供：
- create_model()：PyTorch 深度学习架构工厂（nlinear、lstm、patchtst、tcn）
- run_dl_cv()：带逐 epoch 检查点 IC 评估的前向滚动交叉验证

横截面 IC 的计算委托给
``ml4t.diagnostic.metrics.cross_sectional_ic``，输入为 polars 数据帧，包含
(date, symbol, y_true, y_pred).

Usage:
    from case_studies.utils.deep_learning import run_dl_cv
    from utils.modeling import load_configs

    dl_configs = load_configs("etfs", "fwd_ret_21d", "deep_learning")
    result = run_dl_cv(dataset_pd, splits, configs=dl_configs,
                       n_features=44, feature_names=..., label_col=...)
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import yaml
from ml4t.diagnostic.metrics import cross_sectional_ic
from torch.utils.data import DataLoader

from case_studies.research.identity import ResolvedSpec
from case_studies.research.models import ModelRun
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.cv_results import (
    assemble_cv_result,
    combine_cv_results,
    rebuild_cv_result_from_registry,
)
from case_studies.utils.folds import fold_seed
from case_studies.utils.registry.store import (
    _save_parquet,
    clear_fold_predictions,
    flush_fold_predictions,
    flush_fold_training_log,
    incremental_prediction_shards,
)
from case_studies.utils.runtime import cpu_seconds, source_commit
from case_studies.utils.sequence_dataset import (
    GAP_MASK_FEATURES,
    GAP_POLICY_ID,
    FoldSequenceDataset,
    collate_sequences,
    collate_with_metadata,
    materialize_store_metadata,
    prepare_fold_sequence_stores,
    sequence_validation_keys,
)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
from utils.artifact_specs import resolve_label_horizon
from utils.modeling import RANDOM_SEED, seed_everything

if TYPE_CHECKING:
    from case_studies.research.workspace import Study

from case_studies.utils.preview_fields import (
    SEQUENCE_PREVIEW_FIELDS as _SEQUENCE_PREVIEW_FIELDS,
)

SEQUENCE_RUNNER_VERSION = 1
# 2：#767 (174154ad) 改变了序列模型族的拟合输入。过去，`np.nan_to_num(..., nan=0.0)` 会在 `_build_symbol_arrays` 中、
# `_compute_feature_stats` 之前运行，因此缺失特征变成原始零值，参与均值和标准差计算，随后像真实观测一样标准化——在 seoa 的
# `garch_cond_vol` 中，该值落在 -1.64 个标准差处，低于所有实测值，并影响其他每个标的的标准化。现在改为用训练均值填补。这会产生不同
# 的设计矩阵，而不是重命名，因此版本 1 的运行与采用修正后填补方式的运行不能共用训练身份。
# 3：窗口按面板预期周期排列，而不是按标的自身行顺序排列，因此标的缺少某周期的行时，该周期仍保留其窗口位置，并由模型读取的两个通道
# 描述：`__observed__` 和 `__periods_since_observation__`。资格条件也随之变化：窗口中至少有 `min_observed_fraction` 比例的
# 单元已观测，且连续缺失长度不超过 `max_consecutive_gap`；此前则要求每个单元均有观测。窗口内容和窗口集合都已改变，因此设计矩阵
# 再次不同。直接调用 `run_dl_cv` 的调用方通过 `sequence_identity_params` 登记运行，并由此数值体现该策略。
SEQUENCE_PREPARATION_VERSION = 3
SEQUENCE_STATE_VERSION = 1
SEQUENCE_BACKEND_VERSIONS = {"darts": 1, "pytorch": 1}
SEQUENCE_ARCHITECTURE_VERSIONS = {
    "lstm": 1,
    "nbeats": 1,
    "nlinear": 1,
    "patchtst": 1,
    "tcn": 1,
    "tsmixer": 1,
}


@dataclass(frozen=True)
class SequenceResearchContext:
    dataset_pd: pd.DataFrame
    splits: tuple[dict[str, Any], ...]
    config: dict[str, Any]
    feature_names: tuple[str, ...]
    label_col: str
    date_col: str
    entity_col: str
    task_type: str
    class_values: tuple[Any, ...]
    temporal_by_fold: pd.DataFrame | None
    temporal_keys: tuple[str, ...]
    temporal_feature_names: tuple[str, ...]
    expected_keys: pl.DataFrame
    max_train_sequences: int
    runtime_provenance: dict[str, Any]
    prediction_split: str = "validation"
    published_checkpoints: tuple[int, ...] | None = None
    # 仅用于预览，并刻意不纳入 `sequence_identity_params`：限制评分的验证窗口数会改变运行覆盖范围，但不会改变拟合内容。
    max_predict_sequences: int = 0
    # 相邻训练窗口之间的观测数。为零时保留所有窗口。
    train_sequence_stride: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sequence_source_identity(config: dict[str, Any]) -> dict[str, int | str]:
    """返回可能改变序列模型结果的实现版本声明。"""
    architecture = str(config["params"]["architecture"])
    library = "darts" if config.get("library") == "darts" else "pytorch"
    try:
        architecture_version = SEQUENCE_ARCHITECTURE_VERSIONS[architecture]
        backend_version = SEQUENCE_BACKEND_VERSIONS[library]
    except KeyError as exc:
        raise ValueError(f"no implementation version declared for {exc.args[0]!r}") from exc
    return {
        "sequence_runner": SEQUENCE_RUNNER_VERSION,
        "sequence_preparation": SEQUENCE_PREPARATION_VERSION,
        "sequence_state": SEQUENCE_STATE_VERSION,
        "backend": f"{library}/v{backend_version}",
        "architecture": f"{architecture}/v{architecture_version}",
    }


def _sequence_runtime_identity(config: dict[str, Any]) -> dict[str, str]:
    packages = {
        "numpy": importlib.metadata.version("numpy"),
        "torch": importlib.metadata.version("torch"),
    }
    if config.get("library") == "darts":
        packages.update(
            {
                "darts": importlib.metadata.version("darts"),
                "pytorch-lightning": importlib.metadata.version("pytorch-lightning"),
            }
        )
    return packages


def _sequence_runtime_provenance(study: Study, config: dict[str, Any]) -> dict[str, Any]:
    commit = source_commit(study.release_root)
    return {
        "entry_point": "case_studies.utils.deep_learning",
        "packages": _sequence_runtime_identity(config),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": commit,
    }


def _normalize_sequence_splits(
    splits: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    fields = ("fold", "train_start", "train_end", "val_start", "val_end")
    return tuple(
        {
            key: int(split[key]) if key == "fold" else str(split[key])
            for key in fields
            if split.get(key) is not None
        }
        for split in splits
    )


def _select_sequence_observations(
    frame: pl.DataFrame | pd.DataFrame,
    *,
    date_col: str,
    cadence: str | None,
    calendar: str | None,
) -> pl.DataFrame | pd.DataFrame:
    if cadence is None:
        return frame
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    supported = {"monthly_month_end", "weekly", "weekly_friday", "weekly_friday_close"}
    if cadence not in supported:
        raise ValueError(f"unsupported sequence decision cadence {cadence!r}")
    if date_col not in frame.columns:
        raise ValueError(f"decision cadence requires timestamp column {date_col!r}")
    timestamps = (
        frame.get_column(date_col).unique()
        if isinstance(frame, pl.DataFrame)
        else pl.Series(date_col, frame[date_col].unique().to_numpy())
    )
    selected = resolve_rebalance_timestamps(
        timestamps,
        cadence,
        calendar or "NYSE",
    )
    if selected.is_empty():
        raise ValueError(f"decision cadence {cadence!r} selected no observations")
    if isinstance(frame, pl.DataFrame):
        return frame.join(pl.DataFrame({date_col: selected}), on=date_col, how="semi")
    return frame.loc[frame[date_col].isin(selected.to_pandas())].copy()


def _sequence_splits(mds, request: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from case_studies.utils.artifact_digest import value_digest

    cv = request.get("cv")
    if cv is None:
        splits = [dict(split) for split in mds.splits]
        normalized = _normalize_sequence_splits(splits)
        cv_record = {
            "request": {"source": "case_study_default"},
            "folds": list(normalized),
            "identity": value_digest(pl.DataFrame(list(normalized))),
        }
    else:
        resolved = cv.resolve(mds.dataset.select(mds.date_col).unique(), date_col=mds.date_col)
        splits = [dict(fold) for fold in resolved.normalized_folds]
        cv_record = resolved.as_dict()
    requested_folds = request["preview_reductions"].get("folds")
    if requested_folds is not None:
        selected = {int(fold) for fold in requested_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        if {int(split["fold"]) for split in splits} != selected:
            raise ValueError("preview fold reduction refers to an unavailable fold")
        cv_record = {**cv_record, "preview_folds": sorted(selected)}
    if not splits:
        raise ValueError("sequence request resolved no cross-validation folds")
    from utils.modeling import validate_temporal_split_geometry

    validate_temporal_split_geometry(splits, mds.splits, mds.temporal_by_fold)
    return splits, cv_record


def _resolve_sequence_config(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {**config, "params": dict(config.get("params") or {})}
    top_level = {"batch_size", "checkpoint_interval", "n_epochs", "seed"}
    runtime_fields = {"device", "num_threads"}
    unknown = set(overrides) - top_level - runtime_fields - set(resolved["params"])
    if unknown:
        raise ValueError(f"unsupported sequence overrides: {sorted(unknown)}")
    for key, value in overrides.items():
        if key in top_level:
            resolved[key] = value
        elif key not in runtime_fields:
            resolved["params"][key] = value
    architecture = str(resolved["params"].get("architecture", ""))
    library = resolved.get("library", "pytorch")
    if library == "darts":
        from case_studies.utils.darts_forecasting import SUPPORTED_DARTS_ARCHITECTURES

        if architecture not in SUPPORTED_DARTS_ARCHITECTURES:
            raise ValueError(f"unsupported Darts sequence architecture {architecture!r}")
    elif library != "pytorch" or architecture not in _get_model_registry():
        raise ValueError(f"unsupported PyTorch sequence architecture {architecture!r}")
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints

    declared_epoch_checkpoints(
        int(resolved.get("n_epochs", 100)),
        int(resolved.get("checkpoint_interval", 5)),
    )
    return resolved


def resolve_dl_device(config: Mapping[str, Any] | None, requested: str | None = None) -> str:
    """将案例研究声明的序列训练后端解析为 torch device。

    ``config`` 是案例研究的 ``modeling.dl`` 配置块，``requested`` 是运行时覆盖值；空值表示“使用案例研究的声明”。必须显式声明：
    若笔记本在未声明时回退到 ``gpu``，就会把缺少配置块变成无人写明的硬件要求，并导致没有 CUDA 的环境运行失败。

    已解析的设备属于运行登记身份的一部分，因此加速器不可用时应在此抛出异常，而不是让运行改在 CPU 上重新训练，再把结果登记成使用了
    加速器。传入 ``requested="cpu"`` 表示明确请求并记录一次 CPU 运行。
    """
    declared = (config or {}).get("device")
    source = "the DEVICE override"
    if requested:
        device = str(requested).lower()
    elif declared:
        device, source = str(declared).lower(), "modeling.dl.device"
    else:
        raise ValueError(
            "modeling.dl.device must be declared explicitly in config/setup.yaml, "
            "or supplied as the DEVICE parameter"
        )
    if device == "gpu":
        device = "cuda"
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported sequence device {device!r} (from {source})")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"{source} requests a GPU and no CUDA device is visible. Make the GPU "
            f"available, or set DEVICE='cpu' so the change is recorded with the run."
        )
    return device


def resolve_dl_max_train_sequences(
    config: Mapping[str, Any] | None, reduction: int = 0
) -> tuple[int, int]:
    """解析每折中序列配置抽取的训练窗口数。

    返回 ``(effective, reduction)``。``config`` 是案例研究的 ``modeling.dl`` 配置块；``reduction`` 是预览请求的缩减值，0
    表示没有请求缩减。

    **上限属于模型，而不属于执行层级。** 面板中的每一行都会开始一个窗口，因此分钟级面板上未设上限的单折会构造数千万个几乎相同、
    且彼此重叠的序列——相邻窗口除一个观测外都相同。抽取窗口的数量会改变拟合结果，因此同名配置在预览时和正式运行时必须代表同一个
    模型。这与 `modeling.gbm.max_bin` 属于同一类问题：该值过去取决于当前可见设备，后来才改为显式声明，原因正是如此。

    此解析逻辑建立之前，唯一的数据来源是 ``preview_reductions``，因此标准运行必然不设上限，模型声明也无处保存。

    未提供表示不设上限，这正是日频面板所需的行为，也是所有已迁移案例研究已经登记的行为，因此添加该键不会改变现有身份。预览只能降低
    有效上限：提高上限会使缩减运行拟合的窗口数超过它所演练的标准运行。
    """
    declared_raw = (config or {}).get("max_train_sequences")
    declared = 0 if declared_raw is None else int(declared_raw)
    if declared < 0:
        raise ValueError(
            f"modeling.dl.max_train_sequences must be zero (uncapped) or positive, not {declared}"
        )
    reduction = int(reduction or 0)
    if reduction < 0:
        raise ValueError(
            f"the max_train_sequences preview reduction must be zero or positive, not {reduction}"
        )
    if declared and reduction:
        if reduction > declared:
            raise ValueError(
                f"a preview asked for {reduction} training sequences where "
                f"modeling.dl.max_train_sequences declares {declared}. A preview "
                "rehearses the canonical run and cannot fit on more windows than it."
            )
        return reduction, reduction
    return (reduction or declared), reduction


def resolve_dl_train_sequence_stride(
    config: Mapping[str, Any] | None,
    *,
    horizon: str | None,
    dates: Any,
) -> int:
    """解析 ``modeling.dl`` 声明的训练窗口步长，以面板观测数计。

    未声明时返回 0，表示保留该折中的每个有效窗口。

    ``train_sequence_stride_horizons`` 表示相邻训练窗口之间间隔多少个标签预测期；因此 ``1`` 表示每个预测期抽取一个窗口，且同一标的的
    相邻窗口不会携带重叠标签。该值以预测期而非观测数表示，这样一条声明就能覆盖案例研究训练的所有标签：在分钟级面板上，五分钟标签
    步长为五个观测，六十分钟标签步长为六十个观测，二者来自同一项声明。

    应根据时间戳测量观测网格，而不是用声明频率相除，因为二者可能不一致：nasdaq100 声明的决策频率为 15 分钟，但在特征所基于的
    1 分钟网格上训练。

    与 ``max_train_sequences`` 互斥。前者声明窗口间隔，后者声明窗口数量；一次运行无法同时遵循二者。希望使用重叠窗口的案例研究应
    改为声明窗口数。
    """
    from case_studies.utils.registry.metrics import horizon_in_observations

    declared_raw = (config or {}).get("train_sequence_stride_horizons")
    if declared_raw is None:
        return 0
    declared = int(declared_raw)
    if declared <= 0:
        raise ValueError(
            "modeling.dl.train_sequence_stride_horizons must be a positive number of label "
            f"horizons, not {declared}"
        )
    if (config or {}).get("max_train_sequences") is not None:
        raise ValueError(
            "modeling.dl declares both train_sequence_stride_horizons and max_train_sequences. "
            "The first spaces training windows and the second counts them; declare one."
        )
    periods = horizon_in_observations(horizon, dates)
    if periods is None:
        raise ValueError(
            f"train_sequence_stride_horizons needs a sub-daily label horizon to measure "
            f"against the observation grid, and {horizon!r} does not resolve to one. A daily, "
            "weekly or monthly horizon has no fixed length in seconds on a trading calendar."
        )
    return declared * int(periods)


def _sequence_runtime_spec(
    device: str,
    *,
    seed: int,
    num_threads: int,
) -> dict[str, Any]:
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    normalized = device.lower().replace("gpu", "cuda")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for sequence training, but CUDA is unavailable")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported sequence device {device!r}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return {
        "device": normalized,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "num_threads": num_threads,
        "seed": seed,
    }


def _configure_sequence_runtime(spec: dict[str, Any]) -> None:
    torch.set_num_threads(int(spec["num_threads"]))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed_everything(int(spec["seed"]))


def resolve_model_request(study: Study, request: dict[str, Any]):
    from case_studies.research.contracts import ExecutionTier
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints
    from utils.cv_splits import make_walk_forward_config
    from utils.modeling import load_configs, load_modeling_dataset

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _SEQUENCE_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported sequence preview reductions: {sorted(unknown_reductions)}")
    study.require_writable()
    study.activate(tier)
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    mds = load_modeling_dataset(
        study.case_study,
        label_ref.name,
        max_symbols=int(reductions.get("max_symbols", 0)),
    )
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("sequence runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"sequence runner does not support entity key {entity_col!r}")
    if mds.task_type != "regression":
        raise ValueError("sequence runner currently supports regression labels only")
    cv = request.get("cv")
    splits, cv_record = _sequence_splits(mds, request)
    configs = {
        config["config_name"]: config
        for config in load_configs(
            study.case_study, label_ref.name, "deep_learning", case_dir=study.root
        )
    }
    try:
        configured = configs[request["config_name"]]
    except KeyError as error:
        raise ValueError(f"unknown sequence configuration {request['config_name']!r}") from error
    config = _resolve_sequence_config(configured, request["overrides"])
    if config.get("family") != "deep_learning":
        raise ValueError(f"sequence preset belongs to unsupported family {config.get('family')!r}")
    preset_cadence = config["params"].get("decision_cadence")
    requested_cadence = cv.decision_cadence if cv is not None else None
    if preset_cadence and requested_cadence and preset_cadence != requested_cadence:
        raise ValueError(
            f"sequence preset requires decision cadence {preset_cadence!r}, "
            f"not {requested_cadence!r}"
        )
    decision_cadence = requested_cadence or preset_cadence
    if decision_cadence is not None:
        config["params"]["decision_cadence"] = decision_cadence
    dataset = _select_sequence_observations(
        mds.dataset,
        date_col=mds.date_col,
        cadence=decision_cadence,
        calendar=cv.calendar if cv is not None else None,
    )
    seed = int(config.get("seed", RANDOM_SEED))
    runtime = _sequence_runtime_spec(
        str(request["overrides"].get("device", "cuda")),
        seed=seed,
        num_threads=int(request["overrides"].get("num_threads", 8)),
    )
    setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text()) or {}
    dl_setup = (setup.get("modeling") or {}).get("dl") or {}
    max_train_sequences, sequence_reduction = resolve_dl_max_train_sequences(
        dl_setup,
        int(reductions.get("max_train_sequences", 0)),
    )
    # 根据本次运行实际用于训练的观测数计算，也就是 `_select_sequence_observations` 刚返回的数量，而不是传入的原始面板大小。
    train_sequence_stride = resolve_dl_train_sequence_stride(
        dl_setup,
        horizon=resolve_label_horizon(study.case_study, label_ref.name, setup),
        dates=dataset.get_column(mds.date_col)
        if isinstance(dataset, pl.DataFrame)
        else pl.Series(mds.date_col, dataset[mds.date_col].to_numpy()),
    )
    # 仅供预览使用，在 `modeling.dl` 中没有对应字段：训练样本上限属于模型，而限制验证集评分范围只会缩减覆盖面。配置无需声明此值，
    # 因此这里只读取预览请求。
    predict_reduction = int(reductions.get("max_predict_sequences", 0))
    if predict_reduction < 0:
        raise ValueError(
            "the max_predict_sequences preview reduction must be zero or positive, "
            f"not {predict_reduction}"
        )
    calendar_id = make_walk_forward_config(study.case_study, date_col=mds.date_col).calendar_id
    lookback = int(config["params"].get("lookback", 60))
    dataset_pd = dataset.to_pandas()
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import (
            darts_training_identity,
            darts_validation_keys,
        )

        # darts_validation_keys 会按实体列命名键，并在面板提供该列时加入 `position`，与另外三个输出 `symbol` 的键构造器不同。目前没有
        # 以 product 为键的案例研究配置 Darts 预设，因此此组合尚未经过实际调用；应在此拒绝，而不是等到缺少哈希键时才在下游失败。
        if entity_col != "symbol":
            raise ValueError(f"Darts presets require the symbol entity key, not {entity_col!r}")
        # 应拒绝，而不是忽略。Darts 对整个序列进行预测，因此缩减键集合不会缩短前向计算，只会比模型实际生成的结果少发布一些键。静默地
        # 不执行缩减，比明确表示无法缩减更糟，因为预览看起来仍像是已经缩减。
        if predict_reduction:
            raise ValueError(
                "max_predict_sequences is not supported for Darts presets: they forecast "
                "whole series, so capping prediction keys saves no work"
            )

        expected = darts_validation_keys(
            dataset_pd,
            splits,
            config=config,
            feature_names=list(mds.feature_names),
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=entity_col,
            case_study=study.case_study,
            calendar_id=calendar_id,
            temporal_by_fold=mds.temporal_by_fold,
            temporal_keys=list(mds.temporal_keys),
            temporal_feature_names=list(mds.temporal_feature_names),
        )
        sequence_identity = darts_training_identity(
            config,
            mds.label_col,
            case_study=study.case_study,
            input_data_spec=mds.input_lineage,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
        )
        preprocessing = {
            "class": "fold_train_standardization",
            "base_target": sequence_identity["base_target_data_spec"],
            "calendar_id": calendar_id,
            "decision_cadence": decision_cadence,
            "input_chunk_length": sequence_identity["input_chunk_length"],
            "output_chunk_length": sequence_identity["output_chunk_length"],
        }
        sequence_feature_names = tuple(mds.feature_names)
    else:
        expected = sequence_validation_keys(
            dataset_pd,
            splits,
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=entity_col,
            lookback=lookback,
            calendar_id=calendar_id,
            max_predict_sequences=predict_reduction,
        )
        sequence_identity = {
            "input_data_spec": mds.input_lineage,
            "lookback": lookback,
            "max_train_sequences": max_train_sequences,
            # 仅在存在声明时写入。`computation` 会整体参与哈希，因此无条件写入零会改变所有已登记序列运行的 training_hash，而它们都没有对窗口
            # 使用步长抽取。
            **({"train_sequence_stride": train_sequence_stride} if train_sequence_stride else {}),
        }
        preprocessing = {
            "class": "fold_train_standardization",
            "calendar_id": calendar_id,
            "gap_policy": GAP_POLICY_ID,
            "lookback": lookback,
        }
        # 观测掩码和陈旧度计数是模型读取的输入，因此与其限定的特征一同声明，而不是在加载器内部追加。Darts 预设通过自己的窗口机制预测
        # 整个序列，不会读取这两个字段。
        sequence_feature_names = (*mds.feature_names, *GAP_MASK_FEATURES)
    checkpoints = declared_epoch_checkpoints(
        int(config.get("n_epochs", 100)), int(config.get("checkpoint_interval", 5))
    )
    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(sequence_feature_names),
        "task": {
            "type": "regression",
            "class_values": [],
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "cv": cv_record,
        "model": {
            "class": config["params"]["architecture"],
            "implementation": config.get("library", "pytorch"),
            "objective": "regression",
            "params": {
                **config["params"],
                "batch_size": int(config["batch_size"]),
                "checkpoint_interval": int(config["checkpoint_interval"]),
                "n_epochs": int(config["n_epochs"]),
            },
        },
        "preprocessing": preprocessing,
        "checkpoint_schedule": [
            {"kind": "epoch", "value": checkpoint} for checkpoint in checkpoints
        ],
        "expected_prediction_keys": {
            "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
            "n_rows": expected.height,
            "n_folds": expected["fold"].n_unique(),
        },
        "input_data_spec": sequence_identity,
        # `sampling` 记录预览缩减了什么，而不是配置声明了什么。锁定 holdout 运行器将其解释为“本次运行是否经过缩减”，并拒绝任何非零值；
        # 因此，属于模型且同样适用于 holdout 重新拟合的声明上限应放在 `input_data_spec` 中。
        # 未使用时省略该键，而不是写入零：`computation` 会整体参与哈希，因此无条件增加第三个键会改变每个已登记序列运行的 training_hash。
        # 预览设置该键后会得到锁定 holdout 运行器本就会拒绝的 spec，这正是预期行为。
        "sampling": {
            "max_symbols": int(reductions.get("max_symbols", 0)),
            "max_train_sequences": sequence_reduction,
            **({"max_predict_sequences": predict_reduction} if predict_reduction else {}),
        },
        "numerics": runtime,
        "source_identity": _sequence_source_identity(config),
        "runtime_identity": _sequence_runtime_identity(config),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    runtime_provenance = _sequence_runtime_provenance(study, config)
    spec = ResolvedSpec.create(
        family="deep_learning",
        label=label_ref.name,
        seed=seed,
        computation=computation,
        provenance=runtime_provenance,
        config_name=config["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = SequenceResearchContext(
        dataset_pd=dataset_pd,
        splits=tuple(splits),
        config=config,
        feature_names=tuple(sequence_feature_names),
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        max_train_sequences=max_train_sequences,
        max_predict_sequences=predict_reduction,
        train_sequence_stride=train_sequence_stride,
        runtime_provenance=runtime_provenance,
    )
    return spec, context


@dataclass(frozen=True)
class LockedSequenceInputs:
    """锁定的序列 spec 对自身输入所作的全部规定。

    从 spec 而非预设推导，因此运行之后对预设的修改不会改变重建结果。下方两个调用方都需要且必须使用完全相同的这组输入：
    `rekey_holdout_spec` 写入资格清单，`reconstruct_locked_request` 对其进行检查；若各自推导，就等于用两份规则实现同一约束，
    它们会一直一致，直到某次修改使其不再一致。
    """

    label_ref: Any
    mds: Any
    split: dict[str, Any]
    config: dict[str, Any]
    dataset_pd: Any
    lookback: int
    decision_cadence: str | None
    preprocessing: dict[str, Any]


def locked_sequence_inputs(study: Study, spec: dict[str, Any]) -> LockedSequenceInputs:
    """根据锁定序列运行自身的 spec 重建输入。

    配置取自记录的模型配置块，而不是 `load_configs`，原因与 `reconstruct_locked_request` 中的一致：预设可变，spec 不可变；
    因此，读取预设会让选择之后的改动改变重新拟合内容，却不改变读者能看到的任何信息。

    构造任何窗口之前，先将数据集抽稀到锁定的决策频率，因为 `resolve_model_request` 也会在该处抽稀。按每个交易时段重建周频锁定
    运行，并不是更便宜的重新拟合，而是不同的模型。
    """
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.models import locked_holdout_split
    from case_studies.utils.registry import training_hash_from_spec
    from utils.modeling import load_modeling_dataset

    computation = spec["computation"]
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or mds.entity_cols[:1] not in (["symbol"], ["product"]):
        raise ValueError("locked sequence runner requires canonical entity and timestamp keys")
    if mds.task_type != "regression":
        raise ValueError("locked sequence runner currently supports regression labels only")
    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)

    model = computation.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("params"), dict):
        raise ValueError("locked sequence model specification is missing")
    model_params = dict(model["params"])
    required_training = {
        name: model_params.pop(name, None)
        for name in ("batch_size", "checkpoint_interval", "n_epochs")
    }
    if any(value is None for value in required_training.values()):
        raise ValueError("locked sequence model omits exact training parameters")
    config = _resolve_sequence_config(
        {
            "family": "deep_learning",
            "library": model.get("implementation"),
            "config_name": str(
                spec.get("config_name") or f"locked-{training_hash_from_spec(spec)}"
            ),
            "params": model_params,
            **required_training,
            "seed": int(spec["seed"]),
        },
        {},
    )

    preprocessing = computation.get("preprocessing")
    if not isinstance(preprocessing, dict) or not preprocessing.get("calendar_id"):
        raise ValueError("locked sequence preprocessing omits the exact calendar")
    decision_cadence = config["params"].get("decision_cadence")
    locked_cv = computation.get("cv") or {}
    locked_cv_request = locked_cv.get("request") or {}
    # 检查字段是否存在，而不是值是否为真。若 CVSpec.calendar 未设置，其值为 None；已解析的 CV 记录仍会写入该键，因此 None 是可完全复现
    # 的选择，而不是缺失值——拒绝它会挡住仅未指定日历的标准周频运行。只有配置块完全没有提及该键时，才没有选择可复现；此时若使用默认值，
    # 一旦 resolve_rebalance_timestamps 开始遵循日历，就会在不同于拟合时所用日历的日历上静默抽稀。
    for block in (locked_cv, locked_cv_request):
        if "calendar" in block:
            cadence_calendar = block["calendar"]
            break
    else:
        if decision_cadence is not None:
            raise ValueError(
                "locked cadence-selected sequence training does not record its calendar, "
                "so its observation selection cannot be reproduced"
            )
        cadence_calendar = None
    dataset_pd = _select_sequence_observations(
        mds.dataset,
        date_col=mds.date_col,
        cadence=decision_cadence,
        calendar=cadence_calendar,
    ).to_pandas()
    return LockedSequenceInputs(
        label_ref=label_ref,
        mds=mds,
        split=split,
        config=config,
        dataset_pd=dataset_pd,
        lookback=int(config["params"].get("lookback", 60)),
        decision_cadence=decision_cadence,
        preprocessing=dict(preprocessing),
    )


def locked_sequence_expected_keys(
    study: Study,
    inputs: LockedSequenceInputs,
    *,
    splits: list[dict[str, Any]],
):
    """根据锁定配置指定的分支，返回 ``splits`` 的资格清单。

    一个函数、两个调用方，这正是该函数存在的目的。`rekey_holdout_spec` 将返回值写入 spec；`reconstruct_locked_request` 按此
    返回值检查 spec。若将规则写两遍，二者会一直一致，直到某次改动只触及其中一处；但这种分歧不会暴露为失败——
    `validate_locked_expected_keys` 会按写入清单的规则校验清单，因此基于第二版规则构建的 holdout 仍会登记并通过校验，只是结果有误，
    且表面看不出来。

    序列模型只在具有完整 lookback 历史且观测足够密集、可构成有效窗口的位置生成预测，因此这些键并不覆盖该折中的每个
    (entity, date)。该规则由 `sequence_validation_keys` 和 `darts_validation_keys` 实现，校验路径会调用它们；此处直接调用，
    不重复陈述其逻辑。
    """
    config = inputs.config
    mds = inputs.mds
    calendar_id = str(inputs.preprocessing["calendar_id"])
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import darts_validation_keys

        return darts_validation_keys(
            inputs.dataset_pd,
            splits,
            config=config,
            feature_names=list(mds.feature_names),
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=mds.entity_cols[0],
            case_study=study.case_study,
            calendar_id=calendar_id,
            temporal_by_fold=mds.temporal_by_fold,
            temporal_keys=list(mds.temporal_keys),
            temporal_feature_names=list(mds.temporal_feature_names),
        )
    return sequence_validation_keys(
        inputs.dataset_pd,
        splits,
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        lookback=inputs.lookback,
        calendar_id=calendar_id,
    )


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    """在锁定前，基于 holdout 折原位重算由折推导的字段。

    `case_studies.research.holdout._rekey_holdout_spec` 分派到的序列模型处理分支。此函数出现之前，所有序列模型 holdout 都会以
    `NotImplementedError` 拒绝运行；修正标签缓冲区、使 `sp500_options` 的选择从 `linear/lasso_f0.7` 转向
    `deep_learning/patchtst` 的那一天，正是该问题阻止了运行。

    只重键控一个字段。`expected_prediction_keys` 原本描述传入的验证折，现在必须描述推导出的 holdout 折：沿用原值会锁定一个
    `validate_locked_run` 会拒绝的清单；删除它则会锁定另一个会以不同原因被拒绝的清单。没有第二个字段需要处理。序列模型不会根据某折
    自身的训练行解析参数——其 `model` 配置块为 `{class, implementation, objective,
    params}`，其中每项都已声明——因此无需提供
    `effective_params_by_fold` 供 `linear` 的回放与验证步骤处理。

    `validation_spec` 未使用，原因与潜在因子 hook 中相同：保留它是为了让分派逻辑能传给每个模型族；只有参数由数据推导的模型族才有内容
    可供核验。
    """
    inputs = locked_sequence_inputs(study, spec)
    expected = locked_sequence_expected_keys(study, inputs, splits=[inputs.split])
    spec["computation"]["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected["fold"].n_unique(),
    }


def reconstruct_locked_request(
    study: Study,
    spec: dict[str, Any],
    *,
    checkpoint_kind: str,
    checkpoint_value: int | None,
):
    """在不读取可变预设的情况下重建序列模型 holdout 拟合。"""
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.cv import (
        require_fold_scoped_temporal_holdout_coverage,
    )
    from case_studies.research.models import (
        ResolvedModelRequest,
        validate_locked_expected_keys,
    )
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints

    if checkpoint_kind != "epoch" or checkpoint_value is None:
        raise ValueError("sequence holdout requires one locked epoch checkpoint")
    study.require_writable()
    study.activate(ExecutionTier.CANONICAL)
    computation = spec["computation"]
    if computation.get("sampling") != {"max_symbols": 0, "max_train_sequences": 0}:
        raise ValueError("locked sequence holdout requires unreduced canonical inputs")
    # 上方的 `sampling` 证明本次运行没有经过 PREVIEW 缩减。配置声明的上限属于另一种情况，必须传递给重新拟合：它属于模型，因此 holdout
    # 抽取的窗口数若与验证拟合不同，这不是更便宜的运行，而是由不同模型回答 holdout；输出中却没有任何信息能显示这一点。应从存储的 spec
    # 中读取，而不是重新读取 setup.yaml，以免选择之后的改动静默改变重新拟合内容。
    locked_max_train_sequences = int(
        (computation.get("input_data_spec") or {}).get("max_train_sequences", 0)
    )
    # 同一规则的另一种形式：若运行对训练窗口做了间隔，holdout 上也必须采用相同间隔，否则重新拟合得到的是不同模型。
    locked_train_sequence_stride = int(
        (computation.get("input_data_spec") or {}).get("train_sequence_stride", 0)
    )
    inputs = locked_sequence_inputs(study, spec)
    label_ref = inputs.label_ref
    mds = inputs.mds
    split = inputs.split
    config = inputs.config
    model = spec["computation"].get("model")
    if mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names:
        # 检查覆盖范围，而不是折边界兼容性——`latent_factors/adapter.py:603` 和 `gbm.py` 出于相同原因也采用这种方式。兼容性检查会询问
        # stage-04 产物是否声明了具有此几何结构的折；对 holdout 而言，这个问题没有合适答案：该折是在 stage 04 运行之后才推导的，因此
        # 产物并未声明它；重建产物来补充声明又会改变选择时依据的 sha256。特征按 (entity, date) 连接，因此运行需要的是覆盖训练和评估日期
        # 的行，而不是一个专为它标记的折。
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )

    expected_model = {
        "class": config["params"]["architecture"],
        "implementation": config.get("library", "pytorch"),
        "objective": "regression",
        "params": {
            **config["params"],
            "batch_size": int(config["batch_size"]),
            "checkpoint_interval": int(config["checkpoint_interval"]),
            "n_epochs": int(config["n_epochs"]),
        },
    }
    if model != expected_model:
        raise ValueError("locked sequence model specification does not reproduce exactly")
    checkpoints = declared_epoch_checkpoints(
        int(config["n_epochs"]), int(config["checkpoint_interval"])
    )
    expected_schedule = [{"kind": "epoch", "value": value} for value in checkpoints]
    if (
        computation.get("checkpoint_schedule") != expected_schedule
        or checkpoint_value not in checkpoints
    ):
        raise ValueError("locked sequence checkpoint is absent from its exact schedule")
    numerics = computation.get("numerics")
    if not isinstance(numerics, dict):
        raise ValueError("locked sequence numerics are missing")
    reproduced_numerics = _sequence_runtime_spec(
        str(numerics.get("device")),
        seed=int(numerics.get("seed")),
        num_threads=int(numerics.get("num_threads")),
    )
    if numerics != reproduced_numerics or int(spec["seed"]) != int(numerics["seed"]):
        raise ValueError("locked sequence numerics cannot be reproduced")

    preprocessing = inputs.preprocessing
    decision_cadence = inputs.decision_cadence
    dataset_pd = inputs.dataset_pd
    lookback = inputs.lookback
    expected = locked_sequence_expected_keys(study, inputs, splits=[split])
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import darts_training_identity

        input_data_spec = darts_training_identity(
            config,
            mds.label_col,
            case_study=study.case_study,
            input_data_spec=mds.input_lineage,
            max_train_sequences=locked_max_train_sequences,
            train_sequence_stride=locked_train_sequence_stride,
        )
        expected_preprocessing = {
            "class": "fold_train_standardization",
            "base_target": input_data_spec["base_target_data_spec"],
            "calendar_id": preprocessing["calendar_id"],
            "decision_cadence": decision_cadence,
            "input_chunk_length": input_data_spec["input_chunk_length"],
            "output_chunk_length": input_data_spec["output_chunk_length"],
        }
        sequence_feature_names = tuple(mds.feature_names)
    else:
        input_data_spec = {
            "input_data_spec": mds.input_lineage,
            "lookback": lookback,
            "max_train_sequences": locked_max_train_sequences,
            **(
                {"train_sequence_stride": locked_train_sequence_stride}
                if locked_train_sequence_stride
                else {}
            ),
        }
        expected_preprocessing = {
            "class": "fold_train_standardization",
            "calendar_id": preprocessing["calendar_id"],
            "gap_policy": GAP_POLICY_ID,
            "lookback": lookback,
        }
        sequence_feature_names = (*mds.feature_names, *GAP_MASK_FEATURES)
    validate_locked_expected_keys(spec, expected)
    expected_inputs = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(sequence_feature_names),
        "task": {
            "type": "regression",
            "class_values": [],
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "preprocessing": expected_preprocessing,
        "input_data_spec": input_data_spec,
        "source_identity": _sequence_source_identity(config),
        "runtime_identity": _sequence_runtime_identity(config),
    }
    for name, expected_value in expected_inputs.items():
        if computation.get(name) != expected_value:
            raise ValueError(f"locked sequence {name} does not match the available computation")
    context = SequenceResearchContext(
        dataset_pd=dataset_pd,
        splits=(split,),
        config=config,
        feature_names=tuple(sequence_feature_names),
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        max_train_sequences=locked_max_train_sequences,
        train_sequence_stride=locked_train_sequence_stride,
        runtime_provenance=_sequence_runtime_provenance(study, config),
        prediction_split="holdout",
        published_checkpoints=(int(checkpoint_value),),
    )
    return ResolvedModelRequest(study, "deep_learning", spec, context)


def _cached_sequence_run(study: Study, spec: dict[str, Any], context: SequenceResearchContext):
    from case_studies.research.models import ModelRun
    from case_studies.research.results import PredictionResult, Result, TrainingResult
    from case_studies.utils.registry import prediction_hash_from_parts, training_hash_from_spec

    training_hash = training_hash_from_spec(spec)
    computation = spec["computation"]
    checkpoint_values = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    published = context.published_checkpoints or checkpoint_values
    try:
        training = Result.open(
            study, training_hash, include_preview=spec["execution_tier"] == "preview"
        )
        predictions = tuple(
            Result.open(
                study,
                prediction_hash_from_parts(
                    training_hash,
                    checkpoint,
                    context.prediction_split,
                    checkpoint_kind="epoch",
                    identity_version=spec["identity_version"],
                ),
                include_preview=spec["execution_tier"] == "preview",
            )
            for checkpoint in published
        )
    except KeyError:
        return None
    if not isinstance(training, TrainingResult) or any(
        not isinstance(result, PredictionResult) or not result.complete for result in predictions
    ):
        return None
    model_root = training.root / "run_log" / "training" / training.hash / "models"
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    try:
        if context.config.get("library") == "darts":
            from case_studies.utils.darts_forecasting import (
                validate_darts_checkpoint_population,
            )

            validate_darts_checkpoint_population(
                model_root,
                config_name=context.config["config_name"],
                fold_ids=fold_ids,
                checkpoints=checkpoint_values,
                architecture=context.config["params"]["architecture"],
            )
        else:
            from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

            validate_deep_checkpoint_population(
                model_root,
                config_name=context.config["config_name"],
                fold_ids=fold_ids,
                checkpoints=checkpoint_values,
                architecture=context.config["params"]["architecture"],
            )
    except ValueError:
        return None
    complete_predictions = tuple(
        result for result in predictions if isinstance(result, PredictionResult)
    )
    return ModelRun(
        training=training,
        predictions=complete_predictions,
        diagnostics={"reused": True},
    )


def _predict_reconstructed_sequence(
    model: nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = torch.as_tensor(
                sequences[start : start + batch_size], dtype=torch.float32, device=device
            )
            parts.append(model(batch).detach().cpu().numpy())
    if not parts:
        raise ValueError("locked sequence checkpoint produced no predictions")
    return np.concatenate(parts)


def _sorted_by_checkpoint(
    frames: dict[int, list[pl.DataFrame]],
    context: SequenceResearchContext,
) -> pl.DataFrame:
    """逐个检查点拼接重建的各折，并在每个检查点内排序。

    过去会按 (entity, date, fold, checkpoint) 一次性排序整个数据帧。唯一读取方 `_publish_sequence_predictions` 会从中取出一个检查点；
    而在单个检查点内，第四个键是常量——因此按前三个键对每个检查点的行排序，就能使每个发布切片包含相同的行且顺序一致。这样可以避免
    一次排序 160 million 行：排序大约需要输入数据三倍的空间（实测输入为 0.69 GB，内存增长 2.13 GB，流式引擎也没有更省），
    在 nasdaq 重建中——两个折、每折 4 million 个验证行、共 20 个检查点——这意味着约占用 21 GB 来生成 7 GB 数据帧。
    """
    ordered: list[pl.DataFrame] = []
    for checkpoint in sorted(frames):
        parts = frames[checkpoint]
        ordered.append(pl.concat(parts).sort(context.entity_col, context.date_col, "fold_id"))
        parts.clear()
    return pl.concat(ordered)


def _reconstruct_pytorch_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
) -> pl.DataFrame:
    from case_studies.utils.deep_model_state import deep_checkpoint_path, restore_deep_model
    from case_studies.utils.sequence_dataset import materialize_sequences

    frames: dict[int, list[pl.DataFrame]] = {}
    lookback = int(context.config["params"].get("lookback", 60))
    calendar_id = str(computation["preprocessing"]["calendar_id"])
    device = torch.device(str(computation["numerics"]["device"]))

    def model_factory(name: str, config: Mapping[str, Any]) -> nn.Module:
        return create_model(name, dict(config))

    dates = context.dataset_pd[context.date_col]
    for split in context.splits:
        train_mask = (dates >= split["train_start"]) & (dates <= split["train_end"])
        val_mask = (dates >= split["val_start"]) & (dates <= split["val_end"])
        train_store, val_store, _ = prepare_fold_sequence_stores(
            context.dataset_pd,
            train_mask=train_mask,
            val_mask=val_mask,
            feature_names=list(context.feature_names),
            label_col=context.label_col,
            date_col=context.date_col,
            entity_col=context.entity_col,
            lookback=lookback,
            # 重建流程只确认训练数据存储存在——它检查的标准化参数来自已存储检查点，而非这些行。按运行声明的上限抽取窗口，而不是处理每个窗口，
            # 可避免该检查在分钟级面板上生成数百万个序列。
            max_train_sequences=int(
                (computation.get("input_data_spec") or {}).get("max_train_sequences", 0)
            ),
            train_sequence_stride=int(
                (computation.get("input_data_spec") or {}).get("train_sequence_stride", 0)
            ),
            temporal_by_fold=context.temporal_by_fold,
            temporal_keys=list(context.temporal_keys),
            temporal_feature_names=list(context.temporal_feature_names),
            fold_id=int(split["fold"]),
            val_start=split["val_start"],
            calendar_id=calendar_id,
        )
        if not train_store.n_sequences or not val_store.n_sequences:
            raise ValueError(f"locked sequence fold {split['fold']} cannot be reconstructed")
        sequences, actual, timestamps, entities = materialize_sequences(val_store)
        for checkpoint in computation["checkpoint_schedule"]:
            value = int(checkpoint["value"])
            model, preprocessing, metadata = restore_deep_model(
                deep_checkpoint_path(
                    model_root,
                    context.config["config_name"],
                    int(split["fold"]),
                    value,
                ),
                model_factory,
            )
            expected_metadata = {
                "config_name": context.config["config_name"],
                "fold": int(split["fold"]),
                "checkpoint_kind": "epoch",
                "checkpoint_value": value,
            }
            if metadata != expected_metadata:
                raise ValueError("locked sequence checkpoint metadata changed")
            stored_mean = preprocessing.get("mean")
            stored_scale = preprocessing.get("scale")
            if (
                preprocessing.get("feature_names") != list(context.feature_names)
                or int(preprocessing.get("lookback", -1)) != lookback
                or stored_mean is None
                or stored_scale is None
                or train_store.feature_mean is None
                or train_store.feature_scale is None
                or not np.array_equal(stored_mean, train_store.feature_mean)
                or not np.array_equal(stored_scale, train_store.feature_scale)
            ):
                raise ValueError("locked sequence preprocessing state changed")
            model = model.to(device)
            prediction = _predict_reconstructed_sequence(
                model,
                sequences,
                device,
                batch_size=int(context.config["batch_size"]),
            )
            frames.setdefault(int(value), []).append(
                pl.DataFrame(
                    {
                        context.date_col: timestamps,
                        context.entity_col: entities,
                        "fold_id": int(split["fold"]),
                        "y_score": prediction,
                        "y_true": actual,
                        "config": context.config["config_name"],
                        "epoch": value,
                    }
                )
            )
    if not frames:
        raise ValueError("locked sequence fitted state produced no predictions")
    return _sorted_by_checkpoint(frames, context)


def _reconstruct_darts_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
    case_study: str,
) -> pl.DataFrame:
    from case_studies.utils.darts_forecasting import (
        _attach_darts_target,
        _attach_expected_periods,
        _overlay_fold_temporal_features,
        _parse_label_horizon,
        _predict_fold,
        _prepare_fold_series,
        _resolve_chunk_lengths,
        darts_checkpoint_path,
        darts_forecast_reduction,
        load_darts_checkpoint,
    )

    config = context.config
    input_chunk_length, output_chunk_length = _resolve_chunk_lengths(
        config, _parse_label_horizon(context.label_col)
    )
    # 使用与 darts_validation_keys 相同的流水线和顺序：先取预期周期，因为滞后标签目标由它们构造；再调用 _attach_darts_target，
    # 该函数根据 params.darts_target 分派。若直接调用 _attach_base_target，则每种配置都会生成一期目标；重放滞后标签检查点时，
    # 评分所用目标就与拟合时不同。
    dataset = _attach_expected_periods(
        context.dataset_pd.copy(),
        date_col=context.date_col,
        calendar_id=str(computation["preprocessing"]["calendar_id"]),
        case_study=case_study,
    )
    dataset = _attach_darts_target(
        dataset,
        case_study=case_study,
        date_col=context.date_col,
        entity_col=context.entity_col,
        label_col=context.label_col,
        config=config,
    )
    frames: dict[int, list[pl.DataFrame]] = {}
    has_temporal = bool(
        context.temporal_by_fold is not None
        and context.temporal_keys
        and context.temporal_feature_names
    )
    for split in context.splits:
        fold_dataset = (
            _overlay_fold_temporal_features(
                dataset,
                split,
                context.date_col,
                context.temporal_by_fold,
                list(context.temporal_keys),
                list(context.temporal_feature_names),
            )
            if has_temporal
            else dataset
        )
        fold_series = _prepare_fold_series(
            fold_dataset,
            split,
            list(context.feature_names),
            context.label_col,
            context.date_col,
            context.entity_col,
            input_chunk_length,
            output_chunk_length,
        )
        for checkpoint in computation["checkpoint_schedule"]:
            value = int(checkpoint["value"])
            model, metadata = load_darts_checkpoint(
                darts_checkpoint_path(
                    model_root,
                    config["config_name"],
                    int(split["fold"]),
                    value,
                ),
                device=str(computation["numerics"]["device"]),
            )
            expected_metadata = {
                "config_name": config["config_name"],
                "fold": int(split["fold"]),
                "checkpoint_kind": "epoch",
                "checkpoint_value": value,
            }
            if metadata != expected_metadata:
                raise ValueError("locked Darts checkpoint metadata changed")
            frame = _predict_fold(
                model,
                fold_series,
                int(split["fold"]),
                context.date_col,
                context.entity_col,
                output_chunk_length,
                forecast_reduction=darts_forecast_reduction(config.get("params", {})),
            ).with_columns(
                pl.lit(config["config_name"]).alias("config"),
                pl.lit(value).alias("epoch"),
            )
            frames.setdefault(int(value), []).append(frame)
    if not frames or any(part.is_empty() for parts in frames.values() for part in parts):
        raise ValueError("locked Darts fitted state produced incomplete predictions")
    return _sorted_by_checkpoint(frames, context)


def _reconstruct_sequence_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
    case_study: str,
) -> dict[str, Any]:
    _configure_sequence_runtime(computation["numerics"])
    checkpoints = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    if context.config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import validate_darts_checkpoint_population

        validate_darts_checkpoint_population(
            model_root,
            config_name=context.config["config_name"],
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=context.config["params"]["architecture"],
        )
        predictions = _reconstruct_darts_predictions(model_root, context, computation, case_study)
    else:
        from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

        validate_deep_checkpoint_population(
            model_root,
            config_name=context.config["config_name"],
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=context.config["params"]["architecture"],
        )
        predictions = _reconstruct_pytorch_predictions(model_root, context, computation)
    return {"all_predictions": predictions, "grid_results": []}


def _publish_sequence_predictions(
    study: Study,
    computation: dict[str, Any],
    context: SequenceResearchContext,
    training,
    result: dict[str, Any],
) -> tuple:
    """按预期键名，为每个已发布检查点登记一个预测集。"""
    prediction_results = []
    # 锁定的 holdout 运行只会在 holdout 切分上发布其锁定选择的检查点。其他所有运行都会将整个声明的检查点计划作为验证集发布，
            # published_checkpoints 为 None 表示这种情况。
    published = context.published_checkpoints or tuple(
        int(item["value"]) for item in computation["checkpoint_schedule"]
    )
    for checkpoint in published:
        predictions = (
            result["all_predictions"]
            .filter(
                (pl.col("config") == context.config["config_name"])
                & (pl.col("epoch") == checkpoint)
            )
            .drop("config", "epoch")
            .rename({"fold_id": "fold", "y_true": "actual", "y_score": "prediction"})
        )
        # 预期键属于内部契约，实体列始终命名为 `symbol`；运行器会输出案例研究实际使用、供读取者看到的键名。
        if context.entity_col != "symbol":
            predictions = predictions.rename({context.entity_col: "symbol"})
        prediction_results.append(
            study.results.publish_predictions(
                training,
                checkpoint_kind="epoch",
                checkpoint_value=int(checkpoint),
                split=context.prediction_split,
                predictions=predictions,
                expected_keys=context.expected_keys,
                task_type="regression",
                class_values=None,
                label=context.label_col,
            )
        )
    return tuple(prediction_results)


def _claim_staging_tree(train_dir: Path) -> tuple[Path, Any]:
    """接管 `train_dir` 下已终止尝试的暂存目录，或创建一个新的暂存目录。

    没有机制阻止同一训练哈希的两个运行同时进行——`nb-run.sh` 锁定的是并发槽位，而不是每个哈希——因此只有确认前一个写入进程已退出，
    才能接管目录。通过暂存目录旁的锁文件调用 `flock` 来声明所有权：无论持有进程如何退出，内核都会释放锁；锁空闲表示没有活动写入者，
    锁被占用则跳过该目录。残留声明文件不能证明运行仍在进行，缺少声明文件也不能证明运行已终止；只有锁状态能作出判断。

    锁文件位于暂存目录旁边而非目录内部，因此 `os.replace` 提升目录时不会把锁文件一并带入 `models/`。

    返回暂存目录和已打开的锁文件；调用方必须持有该锁，直到目录被提升或放弃。
    """
    import fcntl

    train_dir.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(train_dir.glob(".models.*.tmp")):
        if not candidate.is_dir():
            continue
        handle = (train_dir / f"{candidate.name}.lock").open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            print(f"  staging tree {candidate.name} is held by a live run - not adopting it")
            continue
        return candidate, handle
    staging = train_dir / f".models.{uuid.uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    handle = (train_dir / f"{staging.name}.lock").open("a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return staging, handle


def _folds_already_fitted(
    staging: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
) -> tuple[int, ...]:
    """按声明顺序，返回暂存目录中已完整保存的声明折。"""
    checkpoints = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    config_name = context.config["config_name"]
    architecture = context.config["params"]["architecture"]
    if context.config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import complete_darts_checkpoint_folds

        return complete_darts_checkpoint_folds(
            staging,
            config_name=config_name,
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=architecture,
        )
    from case_studies.utils.deep_model_state import complete_deep_checkpoint_folds

    return complete_deep_checkpoint_folds(
        staging,
        config_name=config_name,
        fold_ids=fold_ids,
        checkpoints=checkpoints,
        architecture=architecture,
    )


def _folds_with_prediction_shards(
    save_dir: Path | None,
    configs: list[dict[str, Any]],
    folds: set[int],
) -> set[int]:
    """将 `folds` 缩窄为增量预测分片仍保存在磁盘上的折。"""
    if save_dir is None:
        return set()
    incr_dir = Path(save_dir) / "_incremental"
    if not incr_dir.exists():
        return set()
    present: set[int] = set()
    for cfg in configs:
        for stem, _checkpoint, _path in incremental_prediction_shards(incr_dir, cfg["config_name"]):
            _, _, fold = stem.rpartition("_fold")
            if fold.isdigit():
                present.add(int(fold))
    dropped = folds - present
    if dropped:
        print(f"  no prediction shards for fold(s) {sorted(dropped)} - refitting them")
    return folds & present


def _clear_partial_folds(staging: Path, config_name: str, folds: Sequence[int]) -> int:
    """删除即将重新拟合各折的检查点，并报告删除的文件数。

    检查点不可变：`write_deep_checkpoint` 遇到内容不同的既有文件时会抛出 `FileExistsError`，而不是覆盖文件；重新拟合所得权重与
    中断尝试不同，因为恢复后的运行会从不同的 RNG 状态开始处理该折。因此，重新拟合前必须删除运行中断时留下的不完整折。

    仅处理本次运行即将重写的折，且仅限于本次运行已声明所有权的暂存目录。已经完成的折绝不会传入此函数。
    """
    import shutil

    removed = 0
    for fold in folds:
        fold_dir = Path(staging) / config_name / f"fold_{int(fold):02d}"
        if not fold_dir.is_dir():
            continue
        removed += sum(1 for path in fold_dir.rglob("*") if path.is_file())
        shutil.rmtree(fold_dir)
    return removed


def run_resolved_request(
    study: Study,
    spec: dict[str, Any],
    context: SequenceResearchContext,
):
    from case_studies.research.models import ModelRun

    cached = _cached_sequence_run(study, spec, context)
    if cached is not None:
        return cached
    computation = spec["computation"]
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    train_dir = training.root / "run_log" / "training" / training.hash
    model_dir = train_dir / "models"
    reused_fitted_state = model_dir.exists()
    if reused_fitted_state:
        result = _reconstruct_sequence_predictions(
            model_dir, context, computation, study.case_study
        )
    else:
        # 若有已终止尝试留下的目录，则接管该目录；否则创建新的 `.models.<uuid>.tmp`。
        # 名称按每次尝试单独生成：由于 `nb-run.sh` 锁定的是并发槽位而不是训练哈希，同一训练哈希的两个运行可能同时执行；若共享路径，
        # 两个写入者会交错写入同一目录，随后将其提升为损坏的 `models/`，却仍通过校验。`_claim_staging_tree` 只接管 `flock` 空闲的
        # 目录，而空闲锁正好表示写入者已退出。
        staging, staging_lock = _claim_staging_tree(train_dir)
        already_fitted = _folds_already_fitted(staging, context, computation)
        declared_folds = [int(split["fold"]) for split in context.splits]
        missing_folds = [fold for fold in declared_folds if fold not in already_fitted]
        if already_fitted:
            dropped = _clear_partial_folds(staging, context.config["config_name"], missing_folds)
            print(
                f"Resuming {staging.name}: {len(already_fitted)} of {len(declared_folds)} "
                f"folds already fitted, refitting {missing_folds}"
                + (f" ({dropped} partial checkpoint file(s) dropped)" if dropped else "")
            )
        _configure_sequence_runtime(computation["numerics"])
        fit_wall_t0 = time.perf_counter()
        fit_cpu_t0 = cpu_seconds()
        try:
            if missing_folds:
                result = run_dl_cv(
                    context.dataset_pd,
                    list(context.splits),
                    configs=[context.config],
                    n_features=len(context.feature_names),
                    feature_names=list(context.feature_names),
                    label_col=context.label_col,
                    date_col=context.date_col,
                    entity_col=context.entity_col,
                    device=computation["numerics"]["device"],
                    save_dir=train_dir / "diagnostics",
                    max_train_sequences=context.max_train_sequences,
                    max_predict_sequences=context.max_predict_sequences,
                    train_sequence_stride=context.train_sequence_stride,
                    register=False,
                    case_study=study.case_study,
                    already_fitted_folds=already_fitted,
                    temporal_by_fold=context.temporal_by_fold,
                    temporal_keys=list(context.temporal_keys),
                    temporal_feature_names=list(context.temporal_feature_names),
                    checkpoint_root=staging,
                    strict=True,
                    seed=int(spec["seed"]),
                    num_threads=int(computation["numerics"]["num_threads"]),
                )
            os.replace(staging, model_dir)
            # 只有在该目录以暂存名称从 `train_dir` 移走之后才删除锁文件。若目录仍可被接管时先移除锁文件，就会破坏所有权声明：后续运行会在
            # 同一路径创建新文件并锁住它，进而接管另一个运行正在写入的目录。
            (train_dir / f"{staging.name}.lock").unlink(missing_ok=True)
        except Exception:
            # 保留该目录。它包含本次运行已写入的所有检查点——2026-09-13 机器崩溃时实测为 16 折中的 7 折、139 个检查点、39 MB，
            # 最后一次写入发生在机器故障前 90 秒——删除它会使中断的序列运行必须从头完成整次拟合，而非只补做尚未到达的折。
            #
            # 保留它不会让部分拟合看起来已经完成。上方的热路径以 `model_dir.exists()` 为判断条件，`models/` 只会由前一行的
            # `os.replace` 创建；若目标目录已完整存在，该提升操作会抛出 `OSError: Directory not empty`，而不是覆盖它。按构造，
            # `.models.*.tmp` 目录对这里的所有读取者都不可见。
            #
            # 它也不会让未捕获的进程终止比已捕获异常更易恢复；旧处理器恰恰造成了相反结果：`SIGKILL` 会跳过此代码块并遗留该目录，
            # 因此 papermill 转换成 Python 异常的故障会删除状态，而断电却会保留状态。
            #
            # 代价是占用磁盘，但很小：整个 artifacts 根目录中以此方式遗留的 11 个目录总共占 63 MB。
            raise
        finally:
            # 关闭文件会释放 `flock`，因此本次运行未能提升的目录可由下次运行接管。锁文件本身仍留在原处。
            staging_lock.close()
        fit_wall_s = time.perf_counter() - fit_wall_t0
        fit_cpu_s = cpu_seconds() - fit_cpu_t0
        if already_fitted or not missing_folds:
            # 本次运行拟合了 `missing_folds`，其余折从磁盘读取，因此 `result` 只覆盖本次拟合的折。从提升后的目录重建属于热路径，会返回完整的
            # 声明样本并在过程中校验——与未中断运行本会发布的预测相同；恢复运行不能发布更窄的样本。
            result = _reconstruct_sequence_predictions(
                model_dir, context, computation, study.case_study
            )

    prediction_results = _publish_sequence_predictions(
        study, computation, context, training, result
    )
    runtime_path = train_dir / "runtime.json"
    if runtime_path.exists() and not reused_fitted_state:
        runtime = json.loads(runtime_path.read_text())
        if result["grid_results"]:
            runtime["elapsed_s"] = sum(
                float(row.get("elapsed_s", 0.0)) for row in result["grid_results"]
            )
        runtime_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")
    if result["grid_results"] and not reused_fitted_state:
        # 上述秒数写入 runtime.json；同一身份再次登记时会逐字节比较该产物，但没有任何查询读取它。
        # `training_runs.elapsed_s` 是 `reference/case-study-runtimes.md` 的数据来源，而整个运行集群已登记的序列记录中，该列此前均为
        # NULL。只有拟合路径会记录耗时：从持久化状态提供结果的运行没有拟合成本，写入耗时会覆盖原始拟合的测量值。
        from case_studies.utils.registry.registration import record_training_runtime
        from case_studies.utils.runtime import resource_measurement

        record_training_runtime(
            study.case_study,
            training.hash,
            case_dir=training.root,
            # 两个数都来自同一时间段——拟合区块——因为 `cores_used` 是二者之比；用一个时间段测得的 CPU 总时长除以另一个时间段测得的壁钟
            # 时间总量，并不能得到核心数。逐折合计仍写入上方的 runtime.json；注册表成本核算使用的是此值。
            measured=resource_measurement(
                elapsed_s=fit_wall_s,
                cpu_s=fit_cpu_s,
            ),
        )
    return ModelRun(
        training=training,
        predictions=prediction_results,
        diagnostics={"reused": reused_fitted_state},
    )


def validate_locked_run(
    study: Study,
    spec: dict[str, Any],
    context: SequenceResearchContext,
    run: ModelRun,
) -> str:
    """验证选定的预测及已持久化的序列检查点样本。"""
    from case_studies.utils.registry import training_hash_from_spec
    from case_studies.utils.registry.specs import canonical_json

    if run.training.hash != training_hash_from_spec(spec) or len(run.predictions) != 1:
        raise ValueError("locked sequence run has the wrong training or prediction identity")
    selected = context.published_checkpoints
    prediction = run.predictions[0]
    record = prediction.registry_record()
    if (
        selected is None
        or len(selected) != 1
        or (
            record["split"],
            record["checkpoint_kind"],
            record["checkpoint_value"],
        )
        != (context.prediction_split, "epoch", selected[0])
    ):
        raise ValueError("locked sequence run published the wrong checkpoint")
    # 过去会重新加载检查点并再次推理，再按 rtol=atol=1e-7 与已发布预测比较。Torch 使用 float32 计算（eps 1.19e-7），cuDNN
    # 重新运行时也可能选择不同算法，因此比较会因舍入误差失败。运行记录的是检查点身份和下方的拟合状态摘要。
    prediction.load()
    reopened = _cached_sequence_run(study, spec, context)
    if reopened is None or reopened.predictions[0].hash != prediction.hash:
        raise ValueError("locked sequence fitted state cannot be reused exactly")
    model_root = run.training.root / "run_log" / "training" / run.training.hash / "models"
    files = {
        str(path.relative_to(model_root)): _sha256(path)
        for path in sorted(model_root.rglob("*"))
        if path.is_file()
    }
    if not files:
        raise ValueError("locked sequence run has no fitted state")
    return hashlib.sha256(canonical_json(files).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 模型工厂（延迟导入——models 包可能未部署）
# ---------------------------------------------------------------------------


def _get_model_registry() -> dict[str, type[nn.Module]]:
    """从 case_studies/config/{model_type}/ 延迟加载模型类。"""
    from case_studies.config.lstm.lstm import LSTMRegressor
    from case_studies.config.nlinear.nlinear import NLinear
    from case_studies.config.patchtst.patchtst import PatchTST
    from case_studies.config.tcn.tcn import TCNRegressor

    # 不包含 tsmixer：`_CONFIG_LIBRARY_OVERRIDES` 会将该配置名分派到 Darts，因此其原生实现无法触达，也从未产生已登记运行。
    return {
        "nlinear": NLinear,
        "lstm": LSTMRegressor,
        "patchtst": PatchTST,
        "tcn": TCNRegressor,
    }


def create_model(
    name: str,
    config: dict[str, Any],
) -> nn.Module:
    """按名称创建深度学习模型。

    Parameters
    ----------
    name : str
        架构名称："nlinear"、"lstm"、"patchtst"、"tcn"、"tsmixer"。
    config : dict
        传给构造函数的架构专属关键字参数。

    Returns
    -------
    nn.Module
    """
    registry = _get_model_registry()
    if name not in registry:
        raise ValueError(f"Unknown model: {name!r}. Available: {list(registry.keys())}")
    return registry[name](**config)


# ---------------------------------------------------------------------------
# 配置 → 架构关键字参数
# ---------------------------------------------------------------------------

# 架构 → 构造函数维度参数（运行时注入）
_DIM_INJECT: dict[str, dict[str, str]] = {
    "lstm": {"input_size": "n_features"},
    "nlinear": {"n_features": "n_features", "lookback": "lookback"},
    "patchtst": {"n_features": "n_features", "lookback": "lookback"},
    "tcn": {"n_features": "n_features"},
    "tsmixer": {"n_features": "n_features", "seq_len": "lookback"},
}


def build_arch_kwargs(cfg: dict[str, Any], n_features: int, lookback: int) -> dict[str, Any]:
    """从配置字典中提取架构构造函数所需的关键字参数。

    读取 YAML ``params`` 字典，移除 ``architecture`` 和 ``lookback``（元数据/训练字段），并按架构构造函数的要求注入运行时维度
    (n_features、lookback)。
    """
    params = dict(cfg.get("params", {}))
    params.pop("architecture", None)
    params.pop("decision_cadence", None)
    params.pop("lookback", None)

    dim_vals = {"n_features": n_features, "lookback": lookback}
    arch = cfg["params"].get("architecture", resolve_arch_name(cfg["config_name"]))
    for param_name, source_key in _DIM_INJECT.get(arch, {}).items():
        params[param_name] = dim_vals[source_key]

    return params


# ---------------------------------------------------------------------------
# MC Dropout 推理
# ---------------------------------------------------------------------------


def mc_dropout_predict(
    model: nn.Module,
    X: torch.Tensor,
    n_samples: int = 50,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """MC Dropout：推理期间保持 dropout 激活，并进行 N 次前向传播。

    Parameters
    ----------
    model : nn.Module
        带 dropout 层的已训练模型。
    X : torch.Tensor
        位于目标设备上的输入张量。
    n_samples : int
        随机前向传播次数。
    batch_size : int
        推理批次大小。

    Returns
    -------
    mean_pred : np.ndarray
        MC 抽样预测的均值。
    std_pred : np.ndarray
        标准差（认知不确定性估计值）。
    """
    # 在推理期间启用 dropout
    model.train()
    for m in model.modules():
        if not isinstance(m, nn.Dropout):
            m.eval()

    device = next(model.parameters()).device
    all_preds = []

    with torch.no_grad():
        for _ in range(n_samples):
            preds = []
            for start in range(0, len(X), batch_size):
                batch = X[start : start + batch_size].to(device)
                preds.append(model(batch).cpu().numpy())
            all_preds.append(np.concatenate(preds))

    model.eval()
    all_preds_arr = np.stack(all_preds, axis=0)  # (n_samples, n_obs)
    return all_preds_arr.mean(axis=0), all_preds_arr.std(axis=0)


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------


def _read_prediction_shards(paths: Sequence[Path]) -> pl.DataFrame:
    """按给定顺序读取增量预测分片并合并为一个数据帧。

    一次读取整组分片比逐文件读取更快，也会为下游筛选保留单个数据块。不同折的分片可能采用不同的时间戳精度，多文件读取会因此拒绝；
    此时回退到精度转换所需的逐文件读取。两种路径都会转换精度，因为精度属于已登记预测集哈希的一部分。
    """
    paths = list(paths)
    if not paths:
        return pl.DataFrame()
    try:
        frame = pl.read_parquet(paths)
    except pl.exceptions.PolarsError:
        return pl.concat(
            [
                pl.read_parquet(path).cast({"timestamp": pl.Datetime("us")}, strict=False)
                for path in paths
            ],
            how="diagonal_relaxed",
        )
    return frame.cast({"timestamp": pl.Datetime("us")}, strict=False)


def _train_one_config(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int,
    checkpoint_interval: int,
    device: torch.device,
    checkpoint_callback: Callable[[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray], None]
    | None = None,
    epoch_callback: Callable[[dict[str, Any]], None] | None = None,
    state_callback: Callable[[int, nn.Module], None] | None = None,
) -> tuple[dict[int, float], dict[int, float]]:
    """训练单个模型配置，并将各检查点的预测交给调用方。

    训练至完成（不提前停止）。``checkpoint_callback`` 会在每个检查点到达时逐个接收它，并负责该检查点后续的全部处理。此函数过去还会
    累积每个检查点的验证预测并返回，但没有读取者：唯一调用方通过回调持久化每个检查点，并在下一行删除返回的字典。nasdaq 单折有
    4 million 个验证行、共 20 个检查点；该字典会无意义地占用 640 MB，直到该折结束。

    Returns
    -------
        checkpoint_ics：dict[epoch, ic]
        epoch_losses：dict[epoch, avg_loss]
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    checkpoint_ics: dict[int, float] = {}
    epoch_losses: dict[int, float] = {}

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()
        # 小批次训练
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for n_batches, (X_batch, y_batch) in enumerate(train_loader, 1):
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_losses[epoch] = avg_loss

        # 在检查点 epoch 评估并保存预测
        if epoch % checkpoint_interval == 0 or epoch == n_epochs:
            model.eval()
            y_parts: list[np.ndarray] = []
            pred_parts: list[np.ndarray] = []
            date_parts: list[np.ndarray] = []
            entity_parts: list[np.ndarray] = []
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for X_batch, y_batch, timestamps, entities in val_loader:
                    X_batch = X_batch.to(device, non_blocking=True)
                    y_batch_dev = y_batch.to(device, non_blocking=True)
                    pred_batch = model(X_batch)
                    pred_parts.append(pred_batch.cpu().numpy())
                    y_parts.append(y_batch.cpu().numpy())
                    date_parts.append(timestamps)
                    entity_parts.append(entities)
                    val_loss += criterion(pred_batch, y_batch_dev).item()
                    val_batches += 1

            val_preds = np.concatenate(pred_parts)
            y_val = np.concatenate(y_parts)
            val_dates = np.concatenate(date_parts)
            val_entities = np.concatenate(entity_parts)
            avg_val_loss = val_loss / max(val_batches, 1)

            ic_frame = pl.DataFrame(
                {
                    "date": val_dates,
                    "symbol": val_entities,
                    "y_true": y_val,
                    "y_pred": val_preds,
                }
            )
            ic = cross_sectional_ic(
                ic_frame,
                ic_frame,
                pred_col="y_pred",
                ret_col="y_true",
                date_col="date",
                entity_col="symbol",
                min_obs=5,
            )["ic_mean"]
            checkpoint_ics[epoch] = ic
            if state_callback is not None:
                state_callback(epoch, model)
            if checkpoint_callback is not None:
                checkpoint_callback({epoch: val_preds}, y_val, val_dates, val_entities)
            if epoch_callback is not None:
                epoch_callback(
                    {
                        "epoch": epoch,
                        "train_loss": avg_loss,
                        "val_loss": avg_val_loss,
                        "ic": ic,
                        "epoch_s": time.time() - epoch_start,
                    }
                )
            print(
                "      epoch "
                f"{epoch:3d}/{n_epochs}: "
                f"train_loss={avg_loss:.6f}, val_loss={avg_val_loss:.6f}, IC={ic:+.4f}",
                flush=True,
            )
        else:
            if epoch_callback is not None:
                epoch_callback(
                    {
                        "epoch": epoch,
                        "train_loss": avg_loss,
                        "val_loss": None,
                        "ic": None,
                        "epoch_s": time.time() - epoch_start,
                    }
                )
            print(f"      epoch {epoch:3d}/{n_epochs}: train_loss={avg_loss:.6f}", flush=True)

    return checkpoint_ics, epoch_losses


# ---------------------------------------------------------------------------
# 增量保存辅助函数
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 配置名 → 架构解析
# ---------------------------------------------------------------------------

# 将网格配置名映射为模型注册表键
_CONFIG_ARCH_MAP: dict[str, str] = {
    "nlinear": "nlinear",
    "lstm_h64": "lstm",
    "lstm_h128": "lstm",
    "patchtst": "patchtst",
    "tcn": "tcn",
    "tsmixer": "tsmixer",
}


def resolve_arch_name(config_name: str) -> str:
    """将网格配置名（例如 'lstm_h64'）映射到模型注册表键（'lstm'）。"""
    if config_name in _CONFIG_ARCH_MAP:
        return _CONFIG_ARCH_MAP[config_name]
    # 回退：尝试按前缀匹配
    for prefix in _get_model_registry():
        if config_name.startswith(prefix):
            return prefix
    raise ValueError(f"Cannot resolve architecture for config: {config_name!r}")


# ---------------------------------------------------------------------------
# 注册表集成
# ---------------------------------------------------------------------------


def _register_dl_config(
    *,
    case_study: str,
    label: str,
    config_name: str,
    architecture: str,
    n_epochs: int | None,
    best_epoch: int,
    lookback: int,
    n_folds: int,
    ic_mean: float,
    predictions,
    notebook: str | None = None,
    learning_curves=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
    identity_params: dict[str, Any] | None = None,
) -> str:
    """登记单个深度学习配置——直接委托给 register_epoch_checkpoint。"""
    from case_studies.utils.registry import register_epoch_checkpoint

    return register_epoch_checkpoint(
        case_study,
        family="deep_learning",
        library="pytorch",
        config_name=config_name,
        label=label,
        n_folds=n_folds,
        n_epochs=n_epochs,
        best_epoch=best_epoch,
        ic_mean=ic_mean,
        predictions=predictions,
        extra_params={"architecture": architecture, "lookback": lookback},
        learning_curves=learning_curves,
        entry_point=notebook,
        started_at=started_at,
        elapsed_s=elapsed_s,
        prediction_split=prediction_split,
        spec_extra_params=identity_params,
    )


def _decision_time_checkpoint_metrics(
    frame: pl.DataFrame,
    *,
    date_col: str,
    entity_col: str,
) -> dict[str, float | int]:
    """对一个汇总检查点评分，每个决策时间戳的权重相等。"""
    stats = cross_sectional_ic(
        frame,
        frame,
        pred_col="y_score",
        ret_col="y_true",
        date_col=date_col,
        entity_col=entity_col,
        min_obs=5,
    )
    return {
        "ic_mean": float(stats["ic_mean"]),
        "ic_std": float(stats["ic_std"]),
        "ic_n_days": int(stats["n_periods"]),
    }


# ---------------------------------------------------------------------------
# 交叉验证主流水线
# ---------------------------------------------------------------------------


def sequence_identity_params(
    config: dict[str, Any],
    *,
    identity_params: dict[str, Any] | None,
    input_data_spec: dict[str, Any] | None,
    label_col: str,
    case_study: str | None,
    max_train_sequences: int,
    device: str,
    train_sequence_stride: int = 0,
) -> dict[str, Any] | None:
    """一次序列训练运行中构成身份的字段。

    ``device`` 是其中之一。同一配置分别在 CPU 和 GPU 上拟合并非同一次拟合——内核不同、归约顺序不同，非确定性特征也不同
    （``reference/gpu-reproducibility.md``）——因此不能共用 ``training_hash``。否则，已完成的 CPU 运行会满足“已完成”检查并跳过
    GPU 拟合，另一次运行也可能登记在并未实际使用的设备下。设备索引会被去掉：``cuda:0`` 与 ``cuda:1`` 对数值来源作出的是同一种声明。
    """
    from case_studies.utils.darts_forecasting import darts_training_identity, uses_darts_backend

    params = dict(identity_params or {})
    params["device"] = torch.device(str(device).lower().replace("gpu", "cuda")).type
    # 准备流程版本应写入每个序列身份，而不只是通过运行器自身 spec 组装的身份。`us_equities_panel/12_dl_weekly.py` 直接调用此函数登记，
    # 因此若不写入版本，该笔记本仍会以版本 1 身份记录已因 #767 改变设计矩阵的拟合；第 13.5 表引用的正是该笔记本，旧身份会被当作结果读取。
    params["sequence_preparation"] = SEQUENCE_PREPARATION_VERSION
    if input_data_spec is not None:
        if uses_darts_backend([config]):
            if case_study is None:
                raise ValueError("Darts identity requires case_study")
            params.update(
                darts_training_identity(
                    config,
                    label_col,
                    case_study=case_study,
                    input_data_spec=input_data_spec,
                    max_train_sequences=max_train_sequences,
                    train_sequence_stride=train_sequence_stride,
                )
            )
        else:
            params.update(
                {
                    "batch_size": config.get("batch_size", 2048),
                    "input_data_spec": input_data_spec,
                    "lookback": config.get("params", {}).get("lookback", 60),
                    "max_train_sequences": max_train_sequences,
                    # 仅在有声明时写入：`computation` 会整体参与哈希，且目前没有已登记的序列运行对窗口使用步长抽取。
                    **(
                        {"train_sequence_stride": train_sequence_stride}
                        if train_sequence_stride
                        else {}
                    ),
                }
            )
    return params or None


def run_dl_cv(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    configs: list[dict[str, Any]],
    n_features: int,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str = "symbol",
    device: str = "cuda",
    save_dir: Path | None = None,
    max_train_sequences: int = 0,
    max_predict_sequences: int = 0,
    train_sequence_stride: int = 0,
    register: bool = False,
    case_study: str | None = None,
    notebook: str | None = None,
    selected_folds: list[int] | None = None,
    already_fitted_folds: Sequence[int] | None = None,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    force_retrain: bool = False,
    prediction_split: str = "validation",
    identity_params: dict[str, Any] | None = None,
    input_data_spec: dict[str, Any] | None = None,
    checkpoint_root: Path | None = None,
    strict: bool = False,
    seed: int = RANDOM_SEED,
    num_threads: int = 8,
) -> dict[str, Any]:
    """执行带逐 epoch 检查点 IC 评估的深度学习前向滚动交叉验证。

    所有训练参数（n_epochs、batch_size、lookback、checkpoint_interval）均从各配置字典读取。配置字典来自 ``load_configs()``。

    Parameters
    ----------
    dataset_pd : pandas DataFrame
        包含特征、标签、日期和实体列的完整数据集。
    splits : list[dict]
        由 generate_cv_splits() 生成的前向滚动切分。
    configs : list[dict]
        来自 ``load_configs()`` 的配置字典。每个字典都必须包含 ``config_name``、``params``（其中含 ``architecture`` 和架构专属
        关键字参数），以及训练参数 ``n_epochs``、``batch_size``、``checkpoint_interval``。``params.lookback`` 控制序列长度。
    n_features : int
        输入特征数（注入架构构造函数）。
    feature_names : list[str]
        用作特征的列名。
    label_col : str
        目标列名。
    date_col : str
        日期/时间戳列名。
    entity_col : str
        实体列名（默认值为 "symbol"）。
    device : str
        "cuda" 或 "cpu"。
    save_dir : Path, optional
        保存模型检查点和预测结果的目录。

    Returns
    -------
    包含以下键的 dict：
        grid_results: list[dict] — 按最佳 IC 排序的逐配置结果
        best_config_name: str
        best_epoch: int
        best_ic: float
        predictions: pl.DataFrame — 最佳配置的 OOS 预测
        all_predictions: pl.DataFrame — 所有配置 × epoch 检查点的预测
        fold_metrics: pl.DataFrame — 最佳配置逐折横截面 IC
        all_learning_curves: pl.DataFrame — IC × epoch × config
    """
    from case_studies.utils.darts_forecasting import (
        run_darts_cv,
        uses_darts_backend,
    )

    _configure_sequence_runtime(
        _sequence_runtime_spec(device, seed=int(seed), num_threads=int(num_threads))
    )

    cadences = {cfg.get("params", {}).get("decision_cadence") for cfg in configs}
    if len(cadences) > 1:
        raise ValueError("sequence configurations with different decision cadences must run apart")
    decision_cadence = next(iter(cadences), None)
    dataset_pd = _select_sequence_observations(
        dataset_pd,
        date_col=date_col,
        cadence=decision_cadence,
        calendar=None,
    )
    assert isinstance(dataset_pd, pd.DataFrame)

    if register and save_dir is None:
        raise ValueError(
            "register=True requires save_dir for incremental prediction saves. "
            "Pass save_dir=CASE_DIR / 'run_log' / 'training' / 'deep_learning'"
        )

    cached_result = None

    def _config_identity_params(cfg: dict[str, Any]) -> dict[str, Any] | None:
        return sequence_identity_params(
            cfg,
            identity_params=identity_params,
            input_data_spec=input_data_spec,
            label_col=label_col,
            case_study=case_study,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
            device=device,
        )

    from case_studies.utils.registry import build_training_spec

    training_specs = {
        cfg["config_name"]: build_training_spec(
            cfg["family"],
            cfg["config_name"],
            label_col,
            n_folds=len(splits),
            n_epochs=cfg.get("n_epochs"),
            extra_params=_config_identity_params(cfg),
        )
        for cfg in configs
    }

    # 筛除 training_hash 已完成的配置（除非设置 force_retrain）。折优先训练不能在某折中途跳过单个配置，因此必须在进入折循环之前完成筛选。
    if register and case_study and not force_retrain:
        from case_studies.utils.registry import (
            load_prediction_sets,
            training_hash_from_spec,
            training_run_status,
        )

        pending_configs = []
        cached_configs = []
        for cfg in configs:
            try:
                spec = training_specs[cfg["config_name"]]
                status = training_run_status(case_study, spec)
                split_rows = load_prediction_sets(
                    case_study,
                    training_hash=training_hash_from_spec(spec),
                    split=prediction_split,
                )
                split_complete = not split_rows.is_empty()
                if status.complete and split_complete:
                    if checkpoint_root is not None:
                        from case_studies.utils.deep_model_state import declared_epoch_checkpoints

                        checkpoint_values = declared_epoch_checkpoints(
                            int(cfg.get("n_epochs", 100)),
                            int(cfg.get("checkpoint_interval", 5)),
                        )
                        fold_ids = tuple(int(split["fold"]) for split in splits)
                        if uses_darts_backend([cfg]):
                            from case_studies.utils.darts_forecasting import (
                                validate_darts_checkpoint_population,
                            )

                            validate_darts_checkpoint_population(
                                checkpoint_root,
                                config_name=cfg["config_name"],
                                fold_ids=fold_ids,
                                checkpoints=checkpoint_values,
                                architecture=cfg["params"]["architecture"],
                            )
                        else:
                            from case_studies.utils.deep_model_state import (
                                validate_deep_checkpoint_population,
                            )

                            validate_deep_checkpoint_population(
                                checkpoint_root,
                                config_name=cfg["config_name"],
                                fold_ids=fold_ids,
                                checkpoints=checkpoint_values,
                                architecture=resolve_arch_name(cfg["config_name"]),
                            )
                    print(
                        f"  SKIP {cfg['config_name']:25s}  ({status.summary()}, split={prediction_split})"
                    )
                    cached_configs.append(cfg)
                    continue
                if status.complete and not split_complete:
                    print(
                        f"  RETRAIN {cfg['config_name']:25s}  missing {prediction_split} predictions"
                    )
                elif status.partial:
                    print(f"  RETRAIN {cfg['config_name']:25s}  partial state: {status.summary()}")
            except Exception as exc:
                print(f"  WARN: skip-check failed for {cfg['config_name']}: {exc}")
            pending_configs.append(cfg)

        if cached_configs:
            cached_result = rebuild_cv_result_from_registry(
                case_study,
                cached_configs,
                label_col=label_col,
                n_folds=len(splits),
                prediction_split=prediction_split,
                date_col=date_col,
                entity_col=entity_col,
                training_specs=training_specs,
            )
        if not pending_configs:
            print("All configs already complete - rebuilt results from the registry.")
            assert cached_result is not None
            return cached_result
        configs = pending_configs

    if register and case_study and force_retrain:
        from case_studies.utils.registry import clear_prediction_sets, training_hash_from_spec

        for cfg in configs:
            # 使用本次运行实际登记的 spec，而不是从其字段子集另建一个 spec。此处重建时曾遗漏 `extra_params`，因此清理操作针对的是从未写入过
            # 的哈希，所有过期预测集都在重新训练后留存，并与新记录并列。若调用方既未传 `identity_params` 也未传 `input_data_spec`，
            # 两种 spec 过去会恰好一致，因此问题未被发现；`sequence_identity_params` 现在始终输出 `device`，所以今后任何调用方都不会再
            # 得到相同哈希。
            removed = clear_prediction_sets(
                case_study,
                training_hash_from_spec(training_specs[cfg["config_name"]]),
                split=prediction_split,
            )
            if removed["prediction_sets"]:
                print(
                    f"  cleared {removed['prediction_sets']} prior {prediction_split} "
                    f"checkpoint(s) for {cfg['config_name']}"
                )

    # 在分派到任一后端之前完成。过去此筛选发生在 `run_darts_cv` 之后，因此它会收到每个切分；Darts 恢复运行就会重新拟合已经接管的折，
    # 并在第一个折遇到不可变检查点冲突。
    adopted = {int(fold) for fold in (already_fitted_folds or [])}
    if adopted and not uses_darts_backend(configs):
        # 原生后端恢复运行时会从 `save_dir/_incremental` 下的预测分片汇总数据；这些分片由已接管的折在前一次中断运行时写入，此后未被清理。
        # `clear_fold_predictions` 会在某折开始时删除一个 `(config, fold)` 通配组，因此只有重新拟合的折会丢失自己的分片。若某折分片已
        # 不存在，它就无法贡献检查点指标；仍接管该折会使每个检查点都缺少预期样本数并被跳过，汇总过程也无内容可组装。应重新拟合该折，
        # 只增加一折成本，而不是在其他折已经付出成本后令整个恢复运行失败。
        adopted = _folds_with_prediction_shards(save_dir, configs, adopted)
    if selected_folds:
        selected = {int(fold) for fold in selected_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        print(f"Selected folds: {sorted(selected)}")
        if not splits:
            raise ValueError(f"No splits matched selected_folds={selected_folds}")
    if adopted:
        splits = [split for split in splits if int(split["fold"]) not in adopted]
        print(f"Already fitted, not refitting: {sorted(adopted)}")
        if not splits:
            raise ValueError("every declared fold is already fitted; nothing to run")

    if uses_darts_backend(configs):
        fresh_result = run_darts_cv(
            dataset_pd,
            splits,
            configs=configs,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            device=device,
            save_dir=save_dir,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
            register=register,
            case_study=case_study,
            notebook=notebook,
            prediction_split=prediction_split,
            identity_params=identity_params,
            input_data_spec=input_data_spec,
            temporal_by_fold=temporal_by_fold,
            temporal_keys=temporal_keys,
            temporal_feature_names=temporal_feature_names,
            checkpoint_root=checkpoint_root,
            strict=strict,
            already_fitted_folds=sorted(adopted),
        )
        if cached_result is not None:
            return combine_cv_results(
                [cached_result, fresh_result],
                date_col=date_col,
                entity_col=entity_col,
            )
        return fresh_result

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for deep learning, but CUDA is unavailable")
    torch_device = torch.device(device)

    seed_everything(seed)

    # 从配置中提取 lookback（折优先序列处理要求其保持一致）
    lookback = configs[0].get("params", {}).get("lookback", 60)
    calendar_id = None
    if case_study:
        from utils.cv_splits import make_walk_forward_config

        calendar_id = make_walk_forward_config(case_study, date_col=date_col).calendar_id

    dates_series = dataset_pd[date_col]

    # 折优先网格搜索：一次只为一折构造序列，在该折上训练所有配置，再释放数据后进入下一折。
    # 因此内存中一次只保留一折的张量；对大型数据集至关重要（例如 us_equities_panel：9M+ 行 × 16 折）。
    print(f"Fold-major CV: {len(splits)} folds × {len(configs)} configs × {lookback} lookback")

    # 逐配置累加器（轻量，只保存预测和 IC）
    config_acc: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        config_acc[cfg["config_name"]] = {
            "fold_checkpoint_ics": {},  # {epoch: [ic_per_fold]}
            "preds": [],
            "elapsed_s": 0.0,
            "started_at": None,
        }

    n_valid_folds = 0
    # 已接管的折也属于此处。它们的分片已在上方读回，检查点保存在暂存目录中，因此逐检查点覆盖比较和目录校验都必须将其纳入预期：否则前者会
    # 跳过每个检查点，后者则会将其视为未声明产物。
    expected_fold_ids: list[int] = sorted(adopted)

    _has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    for split in splits:
        # 折编号是拟合输入，而不是标签：重新编号窗口会改变每个窗口的随机种子。见 `folds.fold_seed`。
        seed_everything(fold_seed(seed, split["fold"]))

        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= split["val_start"]) & (dates_series <= split["val_end"])

        print(f"\n  Fold {split['fold']}: creating sequences...")
        train_store, val_store, fold_info = prepare_fold_sequence_stores(
            dataset_pd,
            train_mask=train_mask,
            val_mask=val_mask,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            max_train_sequences=max_train_sequences,
            max_predict_sequences=max_predict_sequences,
            train_sequence_stride=train_sequence_stride,
            temporal_by_fold=temporal_by_fold if _has_fold_temporal else None,
            temporal_keys=temporal_keys,
            temporal_feature_names=temporal_feature_names,
            fold_id=split["fold"],
            val_start=split["val_start"],
            calendar_id=calendar_id,
        )

        if fold_info["train_sequences"] < 100 or fold_info["val_sequences"] < 50:
            if strict:
                raise ValueError(
                    f"Fold {split['fold']} is too small: "
                    f"train={fold_info['train_sequences']}, val={fold_info['val_sequences']}"
                )
            print(
                "    Skipped "
                f"(train={fold_info['train_sequences']}, val={fold_info['val_sequences']})"
            )
            continue

        print(
            f"    train={fold_info['train_sequences']:,} seq across "
            f"{fold_info['train_symbols']} symbols"
        )
        print(
            f"    val={fold_info['val_sequences']:,} seq across {fold_info['val_symbols']} symbols"
        )
        print("    creating datasets...")

        train_ds = FoldSequenceDataset(train_store, device=torch_device)
        val_ds = FoldSequenceDataset(val_store, include_metadata=True, device=torch_device)

        # 架构输入宽度应由加载器实际生成的内容决定，而不是调用方的声明。数据存储会在数据特征后追加观测掩码和陈旧度计数；因此若调用方只按
        # 自身声明的特征计数，构造的模型就会比实际批次更窄，并在第一次前向传播中触发形状错误，错误信息既不指出掩码，也不指出调用方。
        store_width = int(train_store.features[0].shape[1])
        if n_features != store_width:
            declared = [name for name in feature_names if name not in GAP_MASK_FEATURES]
            if n_features != len(declared):
                raise ValueError(
                    f"n_features={n_features} matches neither the declared data features "
                    f"({len(declared)}) nor the sequence store's width ({store_width})"
                )
            n_features = store_width

        n_train_seq = len(train_ds)
        n_val_seq = len(val_ds)
        n_valid_folds += 1
        expected_fold_ids.append(int(split["fold"]))
        print("    datasets ready")

        # 释放该折数据前，在此折上训练所有配置
        for cfg in configs:
            config_name = cfg["config_name"]
            cfg_n_epochs = cfg.get("n_epochs", 100)
            cfg_batch_size = cfg.get("batch_size", 2048)
            cfg_checkpoint = cfg.get("checkpoint_interval", 5)
            arch_name = cfg["params"].get("architecture", resolve_arch_name(config_name))
            arch_kwargs = build_arch_kwargs(cfg, n_features, lookback)

            if config_acc[config_name]["started_at"] is None:
                config_acc[config_name]["started_at"] = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            print(f"    {config_name}:")

            # num_workers 保持为 0，sampler 和 seed 也保持不变：它们共同决定哪些序列进入哪个批次，已登记结果也是在这一设置下生成的。改变的
            # 只是批次的收集方式，现在由数据集的 __getitems__ 通过一次索引操作完成。
            # 固定内存用于等待复制到 GPU 的主机张量。数据集若直接在 GPU 上收集数据，就没有此类复制，也无需固定内存。
            train_loader = DataLoader(
                train_ds,
                batch_size=cfg_batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=torch_device.type == "cuda" and not train_ds.returns_device_tensors,
                collate_fn=collate_sequences,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch_device.type == "cuda" and not val_ds.returns_device_tensors,
                collate_fn=collate_with_metadata,
            )

            model = create_model(arch_name, arch_kwargs)

            epoch_rows: list[dict[str, Any]] = []
            incr_dir = save_dir / "_incremental" if save_dir is not None else None
            log_dir = save_dir / "_incremental_logs" if save_dir is not None else None
            y_val_store = val_dates_store = val_entities_store = None
            if incr_dir is not None:
                incr_dir.mkdir(parents=True, exist_ok=True)
                clear_fold_predictions(incr_dir, config_name, split["fold"])
                y_val_store, val_dates_store, val_entities_store = materialize_store_metadata(
                    val_store
                )
            if log_dir is not None:
                log_dir.mkdir(parents=True, exist_ok=True)

            def _on_checkpoint(
                checkpoint_preds_so_far: dict[int, np.ndarray],
                y_val_full: np.ndarray,
                val_dates_full: np.ndarray,
                val_entities_full: np.ndarray,
                *,
                _incr_dir: Path | None = incr_dir,
                _config_name: str = config_name,
                _fold: int = split["fold"],
            ) -> None:
                if _incr_dir is None:
                    return
                flush_fold_predictions(
                    _incr_dir,
                    _config_name,
                    _fold,
                    checkpoint_preds_so_far,
                    val_dates_full,
                    val_entities_full,
                    y_val_full,
                    date_col,
                    entity_col,
                )

            def _on_epoch(
                epoch_row: dict[str, Any],
                *,
                _config_name: str = config_name,
                _fold: int = split["fold"],
                _n_train_seq: int = n_train_seq,
                _n_val_seq: int = n_val_seq,
                _epoch_rows: list[dict[str, Any]] = epoch_rows,
                _log_dir: Path | None = log_dir,
            ) -> None:
                row = {
                    "config": _config_name,
                    "fold": _fold,
                    "epoch": int(epoch_row["epoch"]),
                    "train_loss": float(epoch_row["train_loss"]),
                    "val_loss": (
                        float(epoch_row["val_loss"]) if epoch_row["val_loss"] is not None else None
                    ),
                    "ic": float(epoch_row["ic"]) if epoch_row["ic"] is not None else None,
                    "epoch_s": float(epoch_row["epoch_s"]),
                    "n_train": _n_train_seq,
                    "n_val": _n_val_seq,
                }
                _epoch_rows.append(row)
                if _log_dir is not None:
                    flush_fold_training_log(_log_dir, _config_name, _fold, _epoch_rows)

            train_kwargs: dict[str, Any] = {}
            if checkpoint_root is not None:
                from case_studies.utils.deep_model_state import (
                    deep_checkpoint_path,
                    write_deep_checkpoint,
                )

                if train_store.feature_mean is None or train_store.feature_scale is None:
                    raise ValueError("sequence fold has no fitted preprocessing state")
                preprocessing = {
                    "feature_names": list(feature_names),
                    "mean": train_store.feature_mean.copy(),
                    "scale": train_store.feature_scale.copy(),
                    "lookback": int(lookback),
                }

                def persist_state(
                    epoch: int,
                    fitted_model: nn.Module,
                    *,
                    _fold: int = int(split["fold"]),
                    _config_name: str = config_name,
                    _architecture: str = arch_name,
                    _model_kwargs: dict[str, Any] = arch_kwargs,
                    _preprocessing: dict[str, Any] = preprocessing,
                ) -> None:
                    write_deep_checkpoint(
                        deep_checkpoint_path(checkpoint_root, _config_name, _fold, epoch),
                        model=fitted_model,
                        architecture=_architecture,
                        model_kwargs=_model_kwargs,
                        preprocessing=_preprocessing,
                        metadata={
                            "config_name": _config_name,
                            "fold": _fold,
                            "checkpoint_kind": "epoch",
                            "checkpoint_value": epoch,
                        },
                    )

                train_kwargs["state_callback"] = persist_state

            checkpoint_ics, epoch_losses = _train_one_config(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                n_epochs=cfg_n_epochs,
                checkpoint_interval=cfg_checkpoint,
                device=torch_device,
                checkpoint_callback=_on_checkpoint,
                epoch_callback=_on_epoch,
                **train_kwargs,
            )

            elapsed = time.perf_counter() - t0
            acc = config_acc[config_name]
            acc["elapsed_s"] += elapsed

            # 汇总各折逐检查点的 IC
            for ep, ic in checkpoint_ics.items():
                acc["fold_checkpoint_ics"].setdefault(ep, []).append(ic)

            best_ep = max(checkpoint_ics, key=lambda e: checkpoint_ics[e])
            for row in epoch_rows:
                row["elapsed_s"] = round(elapsed, 1)
                row["best_epoch"] = best_ep
                row["best_ic"] = float(checkpoint_ics[best_ep])
            acc.setdefault("training_log", []).extend(epoch_rows)

            del model, train_loader, val_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(
                f"      best_ep={best_ep}, "
                f"IC={checkpoint_ics[best_ep]:+.4f} "
                f"({elapsed:.1f}s, {len(checkpoint_ics)} checkpoints)"
            )

        # 构造下一折序列前释放当前折的数据集。这些数据集可能将该折特征保留在 GPU 上，因此应释放这些内存块供机器其他进程使用，而不是一直占用到
        # 当前进程退出。
        del train_ds, val_ds, train_store, val_store
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n_valid_folds == 0:
        raise ValueError("No valid folds created. Check data size vs lookback.")

    # 后处理每次读回一个 (config, checkpoint) 切片并随后释放。过去会先将所有增量保存内容重新组装为一个数据帧，再从中切片；这样整个预测集会常驻
    # 内存，同时旁边还存有逐配置副本和逐 epoch 副本，组装结果则成为第四份副本。一个序列
    # 每个配置都包含每一折的所有检查点——此处为两折 20 个检查点，而梯度提升模型只有 10 个；nasdaq 单折有 4 million 个验证行，因此这些副本
    # 都不小。
    incr_dir = save_dir / "_incremental" if save_dir is not None else None
    shards_by_config: dict[str, dict[int, list[Path]]] = {}
    if incr_dir is not None and incr_dir.exists():
        for shard_cfg in configs:
            by_epoch: dict[int, list[Path]] = {}
            for _stem, shard_epoch, shard_path in incremental_prediction_shards(
                incr_dir, shard_cfg["config_name"]
            ):
                by_epoch.setdefault(shard_epoch, []).append(shard_path)
            shards_by_config[shard_cfg["config_name"]] = by_epoch

    # --- 按配置汇总结果（后处理） ---
    config_results: list[dict[str, Any]] = []
    all_curves: list[dict] = []
    training_log: list[dict] = []
    # 按循环发现顺序列出覆盖所有折的每个 (config, epoch) 检查点。汇总结果也按此顺序从分片读回。
    complete_slices: list[tuple[str, int]] = []
    log_dir = save_dir / "_incremental_logs" if save_dir is not None else None
    incremental_logs = pl.DataFrame()
    if log_dir is not None and log_dir.exists():
        log_files = sorted(log_dir.glob("*.parquet"))
        if log_files:
            incremental_logs = pl.concat(
                [pl.read_parquet(f) for f in log_files], how="diagonal_relaxed"
            )

    for cfg in configs:
        config_name = cfg["config_name"]
        acc = config_acc[config_name]
        cfg_shards = shards_by_config.get(config_name, {})

        epoch_scores: list[tuple[int, float, float, int]] = []
        for epoch in sorted(cfg_shards):
            ep_df = _read_prediction_shards(cfg_shards[epoch])
            fold_ids = sorted(ep_df["fold_id"].unique().to_list())
            if fold_ids != sorted(expected_fold_ids):
                del ep_df
                continue
            metrics = _decision_time_checkpoint_metrics(
                ep_df,
                date_col=date_col,
                entity_col=entity_col,
            )
            del ep_df
            ic_mean = float(metrics["ic_mean"])
            ic_std = float(metrics["ic_std"])
            ic_n_days = int(metrics["ic_n_days"])
            all_curves.append(
                {
                    "config": config_name,
                    "epoch": epoch,
                    "ic_mean": ic_mean,
                    "ic_std": ic_std,
                    "ic_n_days": ic_n_days,
                }
            )
            complete_slices.append((config_name, int(epoch)))
            epoch_scores.append((epoch, ic_mean, ic_std, ic_n_days))

        if epoch_scores:
            full_coverage = max(item[3] for item in epoch_scores)
            eligible_scores = [item for item in epoch_scores if item[3] == full_coverage]
            best_cp, best_ic_val, _best_ic_std, best_ic_n_days = max(
                eligible_scores, key=lambda item: item[1]
            )
        else:
            best_cp = 0
            best_ic_val = float("nan")
            best_ic_n_days = 0

        config_results.append(
            {
                "config_name": config_name,
                "best_epoch": best_cp,
                "best_ic": best_ic_val,
                "ic_n_days": best_ic_n_days,
                "elapsed_s": acc["elapsed_s"],
                "started_at": acc["started_at"],
            }
        )

        if incremental_logs.height > 0:
            cfg_logs = incremental_logs.filter(pl.col("config") == config_name)
            if cfg_logs.height > 0:
                training_log.extend(cfg_logs.to_dicts())
        else:
            for entry in acc.get("training_log", []):
                training_log.append({"config": config_name, **entry})

        print(
            f"  {config_name}: best_epoch={best_cp}, IC={best_ic_val:+.4f} ({acc['elapsed_s']:.1f}s)"
        )

        if checkpoint_root is not None:
            from case_studies.utils.deep_model_state import (
                declared_epoch_checkpoints,
                validate_deep_checkpoint_population,
            )

            validate_deep_checkpoint_population(
                checkpoint_root,
                config_name=config_name,
                fold_ids=tuple(sorted(set(expected_fold_ids) | adopted)),
                checkpoints=declared_epoch_checkpoints(
                    int(cfg.get("n_epochs", 100)),
                    int(cfg.get("checkpoint_interval", 5)),
                ),
                architecture=resolve_arch_name(config_name),
            )

        # 增量登记：每个检查点汇总完成后立即持久化。若只登记原始 IC 峰值，当该峰值在部分验证范围内的日频 IC 未定义时，读取者就无法应用
        # 检查点级覆盖保护条件。
        if register and case_study and epoch_scores:
            try:
                from case_studies.utils.registry import register_prediction_set

                arch = resolve_arch_name(config_name)
                cfg_curves_df = pl.DataFrame([c for c in all_curves if c["config"] == config_name])
                epoch_ic = {epoch: ic for epoch, ic, _std, _days in epoch_scores}
                epochs = sorted(cfg_shards)
                first_ep = best_cp if best_cp in epochs else epochs[0]
                first_slice = _read_prediction_shards(cfg_shards[first_ep]).drop("config", "epoch")
                t_hash = _register_dl_config(
                    case_study=case_study,
                    label=label_col,
                    config_name=config_name,
                    architecture=arch,
                    n_epochs=cfg.get("n_epochs"),
                    best_epoch=int(first_ep),
                    lookback=lookback,
                    n_folds=len(splits),
                    ic_mean=epoch_ic.get(first_ep, best_ic_val),
                    predictions=first_slice,
                    notebook=notebook,
                    learning_curves=cfg_curves_df if cfg_curves_df.height > 0 else None,
                    started_at=acc.get("started_at"),
                    elapsed_s=acc.get("elapsed_s"),
                    prediction_split=prediction_split,
                    identity_params=_config_identity_params(cfg),
                )
                del first_slice
                for epoch, _ic, _epoch_std, _days in epoch_scores:
                    if epoch == first_ep:
                        continue
                    epoch_preds = _read_prediction_shards(cfg_shards[epoch]).drop("config", "epoch")
                    register_prediction_set(
                        case_study,
                        training_hash=t_hash,
                        checkpoint_value=int(epoch),
                        checkpoint_kind="epoch",
                        split=prediction_split,
                        predictions=epoch_preds,
                        metrics={"ic_mean": epoch_ic[epoch]},
                    )
                    del epoch_preds
                print(
                    f"    registered {config_name} incrementally "
                    f"({len(epoch_scores)} per-epoch slices)"
                )
            except Exception as exc:
                if strict:
                    raise
                print(f"    WARN: incremental registration failed for {config_name}: {exc}")

    del config_acc
    gc.collect()

    # 按循环记录的顺序读取；这与按 (config, checkpoint) 从单个数据帧切片时的顺序一致：先配置，再检查点，最后折。
    complete_predictions = _read_prediction_shards(
        [
            shard
            for slice_config, slice_epoch in complete_slices
            for shard in shards_by_config[slice_config][slice_epoch]
        ]
    )
    gc.collect()

    learning_curves = pl.DataFrame(all_curves) if all_curves else pl.DataFrame()
    training_log_df = pl.DataFrame(training_log) if training_log else pl.DataFrame()
    fresh_result = assemble_cv_result(
        learning_curves,
        complete_predictions,
        date_col=date_col,
        entity_col=entity_col,
        metadata={row["config_name"]: row for row in config_results},
        training_log=training_log_df,
    )
    predictions = fresh_result["predictions"]

    print(
        f"\n  Best: {fresh_result['best_config_name']} @ epoch "
        f"{fresh_result['best_epoch']} (IC={fresh_result['best_ic']:+.4f})"
    )

    # 保存最终输出
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if predictions.height > 0:
            _save_parquet(save_dir / "predictions.parquet", predictions)
        if complete_predictions.height > 0:
            _save_parquet(save_dir / "all_predictions.parquet", complete_predictions)
        if learning_curves.height > 0:
            _save_parquet(save_dir / "learning_curves.parquet", learning_curves)
        if training_log_df.height > 0:
            _save_parquet(save_dir / "training_log.parquet", training_log_df)
        print(f"  Saved to {save_dir}")

    # 注意：每个配置会在上方按配置汇总循环中增量登记（计算出该配置的 best_epoch 后立即登记）。旧的批量登记代码块已删除，以免重复写入。

    if cached_result is not None:
        return combine_cv_results(
            [cached_result, fresh_result],
            date_col=date_col,
            entity_col=entity_col,
        )
    return fresh_result


# 已弃用的私有别名。30 个笔记本单元仍以带前导下划线的名称导入它们，这也是它们最初看起来像私有接口的原因；实际上每个名称都是跨模块接口，
# 现在已公开。保留别名可使这些调用方继续工作，直到各笔记本重新执行并改用公开名称；最后一个调用方迁移后即可删除别名。
_resolve_arch_name = resolve_arch_name
_build_arch_kwargs = build_arch_kwargs
