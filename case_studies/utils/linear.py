from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import polars as pl
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from case_studies.research.contracts import ExecutionTier
from case_studies.research.cv import (
    require_fold_scoped_temporal_compatibility,
    require_fold_scoped_temporal_holdout_coverage,
)
from case_studies.research.identity import ResolvedSpec
from case_studies.research.models import ModelRun
from case_studies.research.recovery import ExecutionAttempt, ExecutionLedger
from case_studies.research.results import PredictionResult, Result, TrainingResult
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.derived_params import (
    DERIVED_PARAM_SIGNIFICANT_DIGITS as _DERIVED_PARAM_SIGNIFICANT_DIGITS,
)
from case_studies.utils.derived_params import (
    quantize_derived as _quantize_shared,
)
from case_studies.utils.folds import (
    FOLD_PREPARATION_VERSION,
    PREPROCESSING_ID,
    folds_built,
    prepare_standardized_folds,
)
from case_studies.utils.registry import prediction_hash_from_parts, training_hash_from_spec
from case_studies.utils.registry.registration import _with_prediction_label
from case_studies.utils.registry.specs import canonical_json
from case_studies.utils.registry.store import _timestamps_as_utc
from case_studies.utils.runtime import cpu_seconds, resource_measurement, source_commit
from utils.modeling import (
    load_modeling_dataset,
    resolve_linear_params,
)

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


# 坐标下降及其底层 BLAS 内核按线程顺序执行归约，因此拟合结果确定地取决于线程池，而非仅取决于数据。crypto_perps_funding 的
# lasso_f0.08 实测：两种线程策略下 training_hash 均为 51c3b31a83a2，预测摘要则分别为未限额时的 37352b2ff14a4b6a（线程池 16/24）
# 和限额后的 c81ca6b5302e1dc2。
# 该值固定，而非从主机推导：类似 -1 的值会随主机改变，因此无法保证结果在不同读者的硬件上保持身份稳定。
LINEAR_THREAD_LIMIT = 1

_MODEL_CLASSES = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ElasticNet": ElasticNet,
    "LogisticRegression": LogisticRegression,
}
from case_studies.utils.preview_fields import LINEAR_PREVIEW_FIELDS as _PREVIEW_FIELDS

# 声明此运行器的行为版本。当此处改动会改变拟合结果时应提升版本，包括分派的模型类、超参数推导方式、拟合流程或预测内容。日志、注释、重构或运行
# 仅作记录的内容发生变化时，不要提升版本。
LINEAR_RUNNER_VERSION = 1

# 重新导出该符号，使运行器的调用方和测试只需使用一个导入路径。其规则及测量过程位于 case_studies/utils/derived_params.py；GBM 运行器基于相同
# 原因也在此使用 Huber delta 的相关逻辑。
DERIVED_PARAM_SIGNIFICANT_DIGITS = _DERIVED_PARAM_SIGNIFICANT_DIGITS


@dataclass(frozen=True)
class LinearContext:
    folds: tuple[dict[str, Any], ...]
    fold_ids: tuple[int, ...]
    feature_names: tuple[str, ...]
    label_col: str
    eval_label_col: str | None
    date_col: str
    entity_col: str
    task_type: str
    class_values: tuple[Any, ...]
    expected_keys: pl.DataFrame
    runtime_provenance: dict[str, Any]
    prediction_split: str = "validation"
    checkpoint_kind: str = "final"
    checkpoint_value: int | None = None
    immutable_recovery: bool = False


@dataclass
class _BatchCandidate:
    index: int
    request: dict[str, Any]
    config: dict[str, Any]
    effective_params: dict[str, dict[str, Any]]
    spec: dict[str, Any] | None = None
    context: LinearContext | None = None
    training: TrainingResult | None = None
    ledger: ExecutionLedger | None = None
    attempt: ExecutionAttempt | None = None
    shards: list[Path] = field(default_factory=list)
    reused_folds: list[int] = field(default_factory=list)
    fitted_folds: list[int] = field(default_factory=list)
    fit_elapsed_s: float = 0.0
    started_at_s: float = 0.0
    started_cpu_s: float = 0.0
    result: ModelRun | None = None
    error: Exception | None = None


def _sha256(path: Path) -> str:
    """计算拟合状态产物的摘要。恢复流程会比较该摘要；身份不使用它。"""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_identity() -> dict[str, int | str]:
    """以声明版本标识运行器行为，而非对其进行指纹计算。

    过去该值是 ``linear.py`` 和 ``utils/modeling.py`` 的 SHA-256，因此编辑任一文件都会使所有已登记的线性模型结果失效——包括只改注释、
    日志行，或不改变行为的重构。这与“不会改变结果的修复不得强制重新拟合”这一规则相冲突，也使同一配置无法跨越相邻函数中的无关修改继续复用。

    现在改为版本声明。当本模块的改动会改变拟合结果时，提高 ``LINEAR_RUNNER_VERSION``；共享折准备逻辑则由 ``FOLD_PREPARATION_VERSION``
    以相同方式标识。``tests/test_linear_identity.py`` 会固定检验这些版本所描述的系数；若系数改变而版本未提升，测试就会失败，因此声明会经过检查，
    而不是被盲目信任。
    """
    return {
        "linear_runner": LINEAR_RUNNER_VERSION,
        "fold_preparation": FOLD_PREPARATION_VERSION,
        "preprocessing": PREPROCESSING_ID,
    }


def _runtime_identity() -> dict[str, str]:
    return {
        "joblib": importlib.metadata.version("joblib"),
        "numpy": importlib.metadata.version("numpy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
    }


def _runtime_provenance(study: Study, *, notebook: str | None = None) -> dict[str, Any]:
    commit = source_commit(study.release_root)
    record: dict[str, Any] = {
        "entry_point": "case_studies.utils.linear",
        "packages": _runtime_identity(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": commit,
    }
    # `notebook_path` 表示生成该行的笔记本；`entry_point` 表示运行的模块。
    # 两者回答不同问题，且模块确实由多个笔记本共用，因此 `entry_point` 无法也不应标识笔记本。二者都属于
    # `registry/specs.py:_V2_PROVENANCE_FIELDS`，不会进入训练身份。调用方没有指定笔记本时留空：holdout 重建并非笔记本运行，错误的笔记本名称比
    # 不提供名称更糟。
    if notebook:
        record["notebook_path"] = notebook
    return record


def _normalize_folds(splits: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    fields = ("fold", "train_start", "train_end", "val_start", "val_end")
    return tuple(
        {
            key: int(split[key]) if key == "fold" else str(split[key])
            for key in fields
            if split.get(key) is not None
        }
        for split in splits
    )


def _select_splits(
    mds,
    request: dict[str, Any],
    label_timeline: pl.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cv = request.get("cv")
    if cv is None:
        splits = list(mds.splits)
        normalized = _normalize_folds(splits)
        cv_record = {
            "request": {"source": "case_study_default"},
            "folds": list(normalized),
            "identity": value_digest(pl.DataFrame(list(normalized))),
        }
    else:
        resolved = cv.resolve(label_timeline, date_col=mds.date_col)
        splits = [dict(fold) for fold in resolved.normalized_folds]
        cv_record = resolved.as_dict()

    reductions = request["preview_reductions"]
    requested_folds = reductions.get("folds")
    if requested_folds is not None:
        selected = {int(fold) for fold in requested_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        if {int(split["fold"]) for split in splits} != selected:
            raise ValueError("preview fold reduction refers to an unavailable fold")
        cv_record = {**cv_record, "preview_folds": sorted(selected)}
    if not splits:
        raise ValueError("model request resolved no cross-validation folds")
    return splits, cv_record


def _expected_keys(folds: list[dict[str, Any]], entity_col: str, date_col: str) -> pl.DataFrame:
    frames = [
        pl.from_pandas(fold["meta"][[entity_col, date_col]])
        .with_columns(pl.lit(int(fold["fold"]), dtype=pl.Int64).alias("fold"))
        .rename({entity_col: "symbol", date_col: "timestamp"})
        .select("symbol", "timestamp", "fold")
        for fold in folds
    ]
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("linear request produced duplicate expected prediction keys")
    return expected


def _load_preset(config_name: str) -> dict[str, Any]:
    from case_studies.utils.registry.specs import load_preset

    config = load_preset("linear", config_name)
    if config.get("family") != "linear":
        raise ValueError(f"preset {config_name!r} belongs to {config.get('family')!r}")
    model_class = config.get("model_class")
    if model_class not in _MODEL_CLASSES:
        raise ValueError(
            f"unsupported linear model class {model_class!r}; expected {sorted(_MODEL_CLASSES)}"
        )
    return config


def _quantize_derived(value: Any) -> Any:
    """将数据推导的浮点数四舍五入到承载信息的有效位数。

    参见 :mod:`case_studies.utils.derived_params`。在记录数值和传给估计器之前应用该处理，使身份始终描述实际拟合的模型。
    """
    return _quantize_shared(value)


def _effective_params(config: dict[str, Any], overrides: dict[str, Any], folds) -> dict[str, dict]:
    merged = {**dict(config.get("params") or {}), **overrides}
    cls = _MODEL_CLASSES[config["model_class"]]
    supported = cls().get_params(deep=True)
    if "random_state" in supported and "random_state" not in merged:
        merged["random_state"] = 42
    candidate = {**config, "params": merged}
    effective = {}
    for fold in folds:
        resolved = resolve_linear_params(candidate, fold["X_train"], fold["y_train"])
        resolved = {key: _quantize_derived(value) for key, value in resolved.items()}
        try:
            model = cls(**resolved)
        except TypeError as exc:
            raise ValueError(
                f"invalid parameters for {config['model_class']}: {sorted(resolved)}"
            ) from exc
        effective[str(int(fold["fold"]))] = model.get_params(deep=True)
    return effective


def _fixed_effective_params(
    config: dict[str, Any],
    overrides: dict[str, Any],
    fold_ids: tuple[int, ...],
) -> dict[str, dict[str, Any]] | None:
    merged = {**dict(config.get("params") or {}), **overrides}
    if "alpha_frac" in merged:
        return None
    cls = _MODEL_CLASSES[config["model_class"]]
    supported = cls().get_params(deep=True)
    if "random_state" in supported and "random_state" not in merged:
        merged["random_state"] = 42
    try:
        resolved = cls(**merged).get_params(deep=True)
    except TypeError as exc:
        raise ValueError(
            f"invalid parameters for {config['model_class']}: {sorted(merged)}"
        ) from exc
    return {str(fold_id): dict(resolved) for fold_id in fold_ids}


def _boundary_literal(dtype: pl.DataType, value: Any) -> pl.Expr:
    raw = str(value)
    if dtype == pl.Date:
        return pl.lit(datetime.fromisoformat(raw[:10]).date())
    if dtype.base_type() == pl.Datetime:
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            parsed = datetime.fromisoformat(f"{raw[:10]}T00:00:00")
        return pl.lit(parsed).cast(dtype)
    return pl.lit(value).cast(dtype)


def _expected_keys_from_dataset(
    dataset: pl.DataFrame,
    splits: list[dict[str, Any]],
    *,
    entity_col: str,
    date_col: str,
    label_col: str,
) -> pl.DataFrame:
    dtype = dataset.schema[date_col]
    label_valid = pl.col(label_col).is_not_null()
    if dataset.schema[label_col] in {pl.Float32, pl.Float64}:
        label_valid &= pl.col(label_col).is_not_nan()
    frames = []
    for split in splits:
        val_start = split.get("val_start", split.get("test_start"))
        val_end = split.get("val_end", split.get("test_end"))
        frame = (
            dataset.filter(
                (pl.col(date_col) >= _boundary_literal(dtype, val_start))
                & (pl.col(date_col) <= _boundary_literal(dtype, val_end))
                & label_valid
            )
            .select(entity_col, date_col)
            .with_columns(pl.lit(int(split["fold"]), dtype=pl.Int64).alias("fold"))
            .rename({entity_col: "symbol", date_col: "timestamp"})
            .select("symbol", "timestamp", "fold")
        )
        if frame.is_empty():
            raise ValueError(f"linear request produced no validation keys for fold {split['fold']}")
        frames.append(frame)
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("linear request produced duplicate expected prediction keys")
    return expected


def _build_resolved_request(
    study: Study,
    request: dict[str, Any],
    *,
    label_ref,
    mds,
    splits: list[dict[str, Any]],
    cv_record: dict[str, Any],
    config: dict[str, Any],
    effective: dict[str, dict[str, Any]],
    expected: pl.DataFrame,
    folds: tuple[dict[str, Any], ...],
    runtime_provenance: dict[str, Any],
) -> tuple[dict[str, Any], LinearContext]:
    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    max_symbols = int(reductions.get("max_symbols", 0))
    train_sample_frac = float(reductions.get("train_sample_frac", 1.0))
    entity_col = mds.entity_cols[0]
    input_lineage = mds.input_lineage
    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "task": {
            "type": mds.task_type,
            "class_values": list(mds.class_values),
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "cv": cv_record,
        "model": {
            "class": config["model_class"],
            "implementation": "scikit-learn",
            "objective": "classification" if mds.task_type == "classification" else "regression",
            "effective_params_by_fold": effective,
        },
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
        "numerics": {
            "thread_limit": LINEAR_THREAD_LIMIT,
            "deterministic_reduction": True,
        },
        "checkpoint_schedule": [{"kind": "final", "value": None}],
        "expected_prediction_keys": {
            "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
            "n_rows": expected.height,
            "n_folds": expected.get_column("fold").n_unique(),
        },
        "input_data_spec": input_lineage,
        "sampling": {"train_sample_frac": train_sample_frac, "max_symbols": max_symbols},
        "source_identity": _source_identity(),
        "runtime_identity": _runtime_identity(),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    spec = ResolvedSpec.create(
        family="linear",
        label=label_ref.name,
        seed=42,
        computation=computation,
        provenance=runtime_provenance,
        config_name=request["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = LinearContext(
        folds=folds,
        fold_ids=tuple(int(split["fold"]) for split in splits),
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        expected_keys=expected,
        runtime_provenance=runtime_provenance,
    )
    return spec, context


# 当前正在解析的配置所使用的连接后数据集。同一标签的每个配置都会读取同一数据集；若每个配置都重新读取，etfs 上每次耗时 0.8s，而在面板数据上
# 耗时高得多，特征 parquet 大小分别为 4.2 GB、6.8 GB（而非 140 MB）。
#
# 缓存只有一个条目，并且每次都会重新校验，而非盲目信任。只有当决定加载器返回结果的所有条件都未改变时，读取旧结果才安全；因此条目会记录生成它的
# 加载器及输入文件状态。若命中缓存却无法证明二者均未改变，就丢弃该条目。跳过这项检查会让运行读取已经被替换的数据集。
_INPUT_MEMO: dict[tuple[str, str, str, int], tuple[Any, Any, Any, tuple]] = {}


def _artifact_stamp(mds: Any) -> tuple:
    """数据集构建所用每个文件的大小和修改时间。"""
    artifacts = (getattr(mds, "lineage_inputs", None) or {}).get("artifacts") or {}
    stamp = []
    for name, path in sorted(artifacts.items()):
        try:
            info = Path(path).stat()
            stamp.append((name, info.st_size, info.st_mtime_ns))
        except OSError:
            stamp.append((name, None, None))
    return tuple(stamp)


def _config_stamp(study: Study) -> str:
    """对推导前向滚动折所用配置计算摘要。

    产物戳涵盖特征和标签文件，但折边界并非从这些文件推导：前向滚动参数保存在 `setup.yaml` 中，修改参数会改变 `mds.splits`，却不会改动任何
    parquet 文件。应根据配置内容计算摘要，而不是根据文件大小和修改时间，因为关键配置修改后文件长度常常不变——例如将 `train_size: 4D` 改为
    `train_size: 3D`，文件大小和修改时间都可能保持不变。
    """
    root = Path(study.root) / "config"
    if not root.is_dir():
        return ""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.yaml")):
        digest.update(str(path.relative_to(root)).encode())
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"\x00unreadable")
    return digest.hexdigest()


def _load_inputs(study: Study, request: dict[str, Any], tier, max_symbols: int):
    key = (study.case_study, request["label"], str(tier.value), max_symbols)
    cached = _INPUT_MEMO.get(key)
    if cached is not None:
        label_ref, mds, loader, stamp = cached
        if loader is load_modeling_dataset and stamp == (
            _artifact_stamp(mds),
            _config_stamp(study),
        ):
            return label_ref, mds
        _INPUT_MEMO.clear()
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=max_symbols)
    _INPUT_MEMO.clear()
    _INPUT_MEMO[key] = (
        label_ref,
        mds,
        load_modeling_dataset,
        (_artifact_stamp(mds), _config_stamp(study)),
    )
    return label_ref, mds


def clear_input_memo() -> None:
    """释放暂存的数据集，用于测试以及在标签之间释放内存。"""
    _INPUT_MEMO.clear()


def _load_batch_base(
    study: Study,
    request: dict[str, Any],
    *,
    inputs: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported linear preview reductions: {sorted(unknown_reductions)}")
    study.require_writable()
    study.activate(tier)
    max_symbols = int(reductions.get("max_symbols", 0))
    train_sample_frac = float(reductions.get("train_sample_frac", 1.0))
    if not 0 < train_sample_frac <= 1:
        raise ValueError("train_sample_frac must be in (0, 1]")
    if inputs is None:
        label_ref, mds = _load_inputs(study, request, tier, max_symbols)
    else:
        label_ref, mds = inputs
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"linear runner does not support entity key {entity_col!r}")
    label_timeline = label_ref.load().select(mds.date_col).unique()
    splits, cv_record = _select_splits(mds, request, label_timeline)
    if (
        request.get("cv") is not None
        and mds.temporal_by_fold is not None
        and mds.temporal_keys
        and mds.temporal_feature_names
    ):
        require_fold_scoped_temporal_compatibility(splits, mds.temporal_artifact_splits)
    expected = _expected_keys_from_dataset(
        mds.dataset,
        splits,
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    return {
        "train_sample_frac": train_sample_frac,
        "label_ref": label_ref,
        "mds": mds,
        "splits": splits,
        "cv_record": cv_record,
        "expected": expected,
        "runtime_provenance": _runtime_provenance(study, notebook=request.get("notebook")),
    }


def _input_compatibility_key(request: dict[str, Any]) -> tuple[str, str, int]:
    reductions = request["preview_reductions"]
    return (
        request["label"],
        request["execution_tier"],
        int(reductions.get("max_symbols", 0)),
    )


def _compatibility_key(request: dict[str, Any]) -> str:
    cv = request.get("cv")
    cv_value = asdict(cv) if cv is not None else None
    reductions = request["preview_reductions"]
    return canonical_json(
        {
            "label": request["label"],
            "execution_tier": request["execution_tier"],
            "cv": cv_value,
            "folds": reductions.get("folds"),
            "max_symbols": reductions.get("max_symbols", 0),
            "train_sample_frac": reductions.get("train_sample_frac", 1.0),
            "preprocessing": "median-imputer-standard-scaler/v1",
        }
    )


def resolve_model_request(study: Study, request: dict[str, Any]):
    base = _load_batch_base(study, request)
    mds = base["mds"]
    # 与批处理规划器使用相同的准备流程。过去两处分别实现时，标准化设计矩阵会相差 1.4e-11，足以改变所有数据推导的 alpha，使同一声明配置产生两个训练身份。
    folds = prepare_standardized_folds(
        mds, base["splits"], train_sample_frac=base["train_sample_frac"]
    )
    if len(folds) != len(base["splits"]):
        raise ValueError("linear request did not prepare every declared fold")

    config = _load_preset(request["config_name"])
    effective = _effective_params(config, request["overrides"], folds)
    return _build_resolved_request(
        study,
        request,
        label_ref=base["label_ref"],
        mds=mds,
        splits=base["splits"],
        cv_record=base["cv_record"],
        config=config,
        effective=effective,
        expected=base["expected"],
        folds=tuple(folds),
        runtime_provenance=base["runtime_provenance"],
    )


def _require_holdout_temporal_features(mds, split: dict[str, Any]) -> None:
    """若按折限定的时序产物未覆盖 holdout 折，则拒绝重键控到该折。

    Stage 04 按验证折写入基于模型的特征，`locked_holdout_split` 从 spec 的 CV 中读取 holdout 折编号，缺省为 0。以下两种错误都会静默发生：

    - 产物中不存在该 holdout 编号，因此连接不到任何时序特征行，模型最终使用全空特征拟合，而不是选择时所用的特征；
    - holdout 编号与某个验证编号冲突——缺省为 0，且每个案例研究都有第 0 折——于是成功连接到基于该验证折训练窗口拟合的特征；该窗口在
      holdout 区间开始前就结束了。整个过程不会抛出异常，holdout 预测只是使用了错误版本的特征计算。

    此处要检查的是覆盖范围，而不是折边界兼容性；`gbm.py` 和 `latent_factors/adapter.py:603` 也采用相同逻辑。兼容性检查会询问产物是否声明了
    具有该几何结构的折；但对于 holdout，产物从未声明该折，因为它是在 stage 04 运行后才推导出来的，而且重建产物以补充声明会改变选择时所依据的
    sha256。此前进行此项检查，导致所有携带按折区分的基于模型特征的线性案例研究都无法重拟合 holdout。特征按 (entity, date) 连接，因此运行所需
    的只是覆盖训练和评估日期范围的行。

    `reconstruct_locked_request` 也会执行相同检查。此处再次检查，可在 holdout spec 尚在构建时拒绝无效请求，而不是等登记之后才拒绝。
    """
    if mds.temporal_by_fold is None or not mds.temporal_keys or not mds.temporal_feature_names:
        return
    try:
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )
    except ValueError as exc:
        raise ValueError(
            f"holdout fold {int(split['fold'])} "
            f"({split['train_start']}..{split['train_end']} train, "
            f"{split['val_start']}..{split['val_end']} evaluation) is not covered by the "
            f"fold-scoped temporal artifact. The {len(mds.temporal_feature_names)} model-based "
            "features would be joined from the wrong rows or from none at all, so the holdout "
            "would not evaluate the configuration selection ranked. Check that stage 04 emitted "
            "model-based feature rows spanning the holdout window; do NOT regenerate the "
            "artifact to add a fold declaration, which moves a digest the selection was made "
            "under and buys nothing this check reads."
        ) from exc


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    """在锁定前，基于 holdout 折原位重算由折推导的字段。

    ``spec`` 传入时，CV 已替换为单个推导出的 holdout 折，而 ``expected_prediction_keys`` 和 ``effective_params_by_fold`` 仍描述
    验证折。锁定后，二者都会分别由 ``validate_locked_expected_keys`` 和 ``reconstruct_locked_request`` 检查；沿用它们会导致执行时失败，
    删除它们则会以另一种方式失败。因此必须重新计算。

    重新计算不等于复制。由数据推导的惩罚项——任何 ``alpha_frac`` 配置——都是根据各折自身的训练行解析，因此 holdout 折的 alpha 与每个验证折都
    不同；若沿用验证折参数，就会锁定一个并非选择过程所选的模型。在 ``fx_pairs`` 上实测：84 个线性 spec 中有 48 个参数会随折变化，包含
    ``lasso_f0.85``。

    参数推导规则保存在预设中，而非 spec；spec 只记录解析结果。因此按 ``config_name`` 加载预设，并在使用前**与已记录的验证折核验**：若重放规则
    得不到 spec 已记录的参数，就说明预设在验证运行后发生了变化；此时从新预设推导 holdout 参数会静默锁定不同配置。检查一折即可确认这一点，若检查
    8 折则需付出 8 次折准备成本。
    """
    from case_studies.research.models import locked_holdout_split

    computation = spec["computation"]
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("locked linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]

    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    _require_holdout_temporal_features(mds, split)
    expected = _expected_keys_from_dataset(
        mds.dataset,
        [split],
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    computation["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected.get_column("fold").n_unique(),
    }

    model = computation.get("model")
    if not isinstance(model, dict) or "effective_params_by_fold" not in model:
        return
    recorded = model["effective_params_by_fold"]
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError("locked linear spec records no effective parameters to re-key")

    config = _load_preset(spec["config_name"])
    validation_folds = _normalize_folds(validation_spec["computation"]["cv"]["folds"])
    witness = next((fold for fold in validation_folds if str(int(fold["fold"])) in recorded), None)
    if witness is None:
        raise ValueError(
            "locked linear spec records parameters for no fold the validation CV declares"
        )
    witness_id = str(int(witness["fold"]))
    replayed = _effective_params(
        config, {}, prepare_standardized_folds(mds, [dict(witness)], train_sample_frac=1.0)
    )
    if replayed.get(witness_id) != recorded[witness_id]:
        raise ValueError(
            f"preset {spec['config_name']!r} no longer reproduces the recorded parameters for "
            f"validation fold {witness_id}: {replayed.get(witness_id)!r} != "
            f"{recorded[witness_id]!r}. The holdout parameters are derived from this preset, so "
            "locking now would evaluate a configuration other than the one selection ranked."
        )

    holdout_folds = prepare_standardized_folds(mds, [split], train_sample_frac=1.0)
    if not holdout_folds:
        raise ValueError("locked linear holdout fold could not be prepared")
    model["effective_params_by_fold"] = _effective_params(config, {}, holdout_folds)


def reconstruct_locked_request(
    study: Study,
    spec: dict[str, Any],
    *,
    checkpoint_kind: str,
    checkpoint_value: int | None,
):
    """重建线性模型 holdout 拟合，不读取可变预设。"""
    from case_studies.research.models import (
        ResolvedModelRequest,
        locked_holdout_split,
        validate_locked_expected_keys,
    )

    study.require_writable()
    study.activate(ExecutionTier.CANONICAL)
    if spec.get("seed") != 42:
        raise ValueError("locked linear seed cannot be reproduced")
    computation = spec["computation"]
    sampling = computation.get("sampling")
    if sampling != {"train_sample_frac": 1.0, "max_symbols": 0}:
        raise ValueError("locked linear holdout requires an unreduced canonical dataset")
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("locked linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"locked linear runner does not support entity key {entity_col!r}")

    expected_inputs = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "input_data_spec": mds.input_lineage,
        "source_identity": _source_identity(),
        "runtime_identity": _runtime_identity(),
        "task": {
            "type": mds.task_type,
            "class_values": list(mds.class_values),
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
        "checkpoint_schedule": [{"kind": "final", "value": None}],
    }
    for name, expected_value in expected_inputs.items():
        if computation.get(name) != expected_value:
            raise ValueError(f"locked linear {name} does not match the available computation")
    if (checkpoint_kind, checkpoint_value) != ("final", None):
        raise ValueError("linear holdout supports only the final checkpoint")

    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    if mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names:
        # 检查覆盖范围，而非折边界兼容性；`latent_factors/adapter.py:603` 和 `gbm.py` 也基于相同原因采用这一分支。兼容性检查会询问 stage-04 产物
        # 是否声明了具有该几何结构的折；对 holdout 而言没有合适答案，因为该折是在 stage-04 运行后才推导的，产物并未声明它；重建产物以补充声明又会
        # 改变选择时依据的 sha256。特征按 (entity, date) 连接，因此运行只需要覆盖训练和评估日期的行，无需为它们标记折编号。
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )
    expected = _expected_keys_from_dataset(
        mds.dataset,
        [split],
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    validate_locked_expected_keys(spec, expected)
    # holdout 拟合的准备方式必须与交叉验证拟合完全一致，否则用于评分的模型就不是选择阶段选出的模型。
    folds = prepare_standardized_folds(mds, [split], train_sample_frac=1.0)
    if not folds:
        raise ValueError("locked linear holdout fold could not be prepared")
    fold = folds[0]

    model = computation.get("model")
    if not isinstance(model, dict) or model.get("class") not in _MODEL_CLASSES:
        raise ValueError("locked linear model class cannot be reconstructed")
    fold_id = str(split["fold"])
    effective = model.get("effective_params_by_fold")
    if not isinstance(effective, dict) or set(effective) != {fold_id}:
        raise ValueError("locked linear model must declare parameters for the holdout fold")
    params = effective[fold_id]
    try:
        reconstructed = _MODEL_CLASSES[model["class"]](**params).get_params(deep=True)
    except TypeError as exc:
        raise ValueError("locked linear model parameters cannot be reconstructed") from exc
    if reconstructed != params:
        raise ValueError("locked linear model parameters do not reproduce exactly")
    expected_model = {
        "class": model["class"],
        "implementation": "scikit-learn",
        "objective": "classification" if mds.task_type == "classification" else "regression",
        "effective_params_by_fold": effective,
    }
    if model != expected_model:
        raise ValueError("locked linear model specification is unsupported")

    context = LinearContext(
        folds=(fold,),
        fold_ids=(int(split["fold"]),),
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        expected_keys=expected,
        runtime_provenance=_runtime_provenance(study),
        prediction_split="holdout",
        checkpoint_kind=checkpoint_kind,
        checkpoint_value=checkpoint_value,
        immutable_recovery=True,
    )
    return ResolvedModelRequest(study, "linear", spec, context)


def _cached_run(study: Study, spec: dict[str, Any], context: LinearContext) -> ModelRun | None:
    training_hash = training_hash_from_spec(spec)
    prediction_hash = prediction_hash_from_parts(
        training_hash,
        context.checkpoint_value,
        context.prediction_split,
        checkpoint_kind=context.checkpoint_kind,
        identity_version=spec["identity_version"],
    )
    try:
        training = Result.open(
            study,
            training_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
        prediction = Result.open(
            study,
            prediction_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
    except KeyError:
        return None
    if not isinstance(training, TrainingResult) or not isinstance(prediction, PredictionResult):
        return None
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    if not prediction.complete:
        return None
    manifest = model_dir / "manifest.json"
    expected_files = {f"fold_{fold_id}.joblib" for fold_id in context.fold_ids}
    if not manifest.is_file():
        return None
    record = json.loads(manifest.read_text())
    if set(record.get("files") or {}) != expected_files:
        return None
    if any(_sha256(model_dir / name) != digest for name, digest in record["files"].items()):
        return None
    if context.immutable_recovery:
        ledger = ExecutionLedger(study, training.root)
        shard_dir = training.root / "run_log" / "training" / training.hash / "prediction_folds"
        for fold_id in context.fold_ids:
            params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
            if not ledger.reusable_fold(
                training_hash=training.hash,
                candidate_identity=training.hash,
                fold_id=fold_id,
                fitted_state=model_dir / f"fold_{fold_id}.joblib",
                prediction_shard=shard_dir / f"fold_{fold_id}.parquet",
                resolved_settings=params,
            ):
                return None
    return ModelRun(
        training=training,
        predictions=(prediction,),
        diagnostics={
            "cache_hit": True,
            "reused_folds": sorted(context.fold_ids),
            "fitted_folds": [],
        },
    )


def _fold_predictions(model: Any, fold: dict[str, Any], context: LinearContext) -> np.ndarray:
    if context.task_type == "classification":
        predict_proba = getattr(model, "predict_proba", None)
        if not callable(predict_proba):
            raise ValueError("classification linear model must expose predict_proba")
        probabilities = predict_proba(fold["X_val"])
        predictions = probabilities @ np.asarray(sorted(context.class_values), dtype=np.float64)
    else:
        predictions = np.asarray(model.predict(fold["X_val"]), dtype=np.float64)
    fold_id = int(fold["fold"])
    # 非有限预测属于数值失败，应停止运行。常数预测则不是：若声明配置的惩罚项在某折将所有系数压为零，模型会在所有位置预测截距，这是惩罚强度网格中
    # 的一种合法结果，也是网格要揭示的现象。评分层已能处理此情况——横截面无变异的折不产生 IC，汇总指标只聚合有 IC 的折；`n_folds` 旁的
    # `n_folds_ic` 可显示折数缺口（`registry/metrics.py`）。若在此抛出异常，一个退化配置就会中止整个样本群体；过去一个二元标签因此丢失了 28 个配置。
    if not np.isfinite(predictions).all():
        raise ValueError(f"linear fold {fold_id} produced non-finite predictions")
    return predictions


def _prediction_frame(
    fold: dict[str, Any], predictions: np.ndarray, context: LinearContext
) -> pl.DataFrame:
    fold_id = int(fold["fold"])
    metadata = fold.get("meta_pl")
    if metadata is not None:
        frame = metadata.select(context.entity_col, context.date_col)
    else:
        frame = pl.from_pandas(fold["meta"][[context.entity_col, context.date_col]])
    frame = frame.with_columns(
        pl.lit(fold_id, dtype=pl.Int64).alias("fold"),
        pl.Series("prediction", predictions),
        pl.Series("actual", fold["y_val"]),
    )
    if fold.get("y_eval") is not None:
        frame = frame.with_columns(pl.Series("eval_actual", fold["y_eval"]))
    return frame.rename({context.entity_col: "symbol", context.date_col: "timestamp"}).with_columns(
        pl.col("timestamp").cast(context.expected_keys.schema["timestamp"])
    )


def _record_runtime(
    study: Study,
    training: TrainingResult,
    *,
    elapsed_s: float,
    cpu_s: float | None = None,
    fit_s: float | None = None,
) -> None:
    """在注册表记录本次训练运行的成本。

    仅看壁钟时间无法区分机器满负荷运行与等待中的运行，因此还要记录 CPU 秒数及二者之比；峰值常驻内存则用于判断两个笔记本能否共用机器。测量结果
    写入注册表，而不只写在运行目录的 ``runtime.json`` 中：同一身份再次登记时会逐字节比较该产物，而用于安排下次运行的查询会读取该列。
    """
    from case_studies.utils.registry.registration import record_training_runtime

    record_training_runtime(
        study.case_study,
        training.hash,
        case_dir=training.root,
        measured=resource_measurement(elapsed_s=elapsed_s, cpu_s=cpu_s, fit_s=fit_s),
    )


def _fit_or_reuse_fold(
    spec: dict[str, Any],
    context: LinearContext,
    training: TrainingResult,
    ledger: ExecutionLedger,
    fold: dict[str, Any],
) -> tuple[Path, bool, float]:
    """拟合一个配置的一折，并返回其持久化分片路径。

    返回路径而非数据帧，才能限制一个兼容组的内存占用。折优先执行会让组内每个配置都使用同一份预处理折，因此若返回数据帧，它会一直保留到该配置
    完成——而对每个配置而言，这都要等到最后一折处理完之后。
    """
    fold_id = int(fold["fold"])
    params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    shard_dir = training.root / "run_log" / "training" / training.hash / "prediction_folds"
    model_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f"fold_{fold_id}.joblib"
    shard = shard_dir / f"fold_{fold_id}.parquet"
    if ledger.reusable_fold(
        training_hash=training.hash,
        candidate_identity=training.hash,
        fold_id=fold_id,
        fitted_state=artifact,
        prediction_shard=shard,
        resolved_settings=params,
    ):
        return shard, True, 0.0
    completed = ledger.fold_completion_exists(
        training_hash=training.hash,
        candidate_identity=training.hash,
        fold_id=fold_id,
    )
    if context.immutable_recovery and completed:
        raise ValueError(f"locked linear fold {fold_id} has conflicting persisted artifacts")
    if context.immutable_recovery and artifact.is_file() and shard.is_file():
        try:
            persisted = joblib.load(artifact)
            if persisted.get("feature_names") != context.feature_names:
                raise ValueError("feature identity changed")
            recovered = _prediction_frame(
                fold,
                _fold_predictions(persisted["model"], fold, context),
                context,
            )
            if not pl.read_parquet(shard).equals(recovered):
                raise ValueError("prediction shard changed")
            del recovered
            ledger.complete_fold(
                training_hash=training.hash,
                candidate_identity=training.hash,
                fold_id=fold_id,
                fitted_state=artifact,
                prediction_shard=shard,
                resolved_settings=params,
            )
            return shard, True, 0.0
        except Exception as exc:
            raise ValueError(
                f"locked linear fold {fold_id} has conflicting uncommitted artifacts"
            ) from exc
    if context.immutable_recovery and (artifact.exists() or shard.exists()):
        incomplete = (
            training.root
            / "run_log"
            / "training"
            / training.hash
            / "incomplete_folds"
            / f"fold_{fold_id}.{uuid.uuid4().hex}"
        )
        incomplete.mkdir(parents=True)
        for path in (artifact, shard):
            if path.exists():
                os.replace(path, incomplete / path.name)

    started = time.perf_counter()
    cls = _MODEL_CLASSES[spec["computation"]["model"]["class"]]
    model = cls(**params)
    thread_limit = int(
        spec["computation"].get("numerics", {}).get("thread_limit", LINEAR_THREAD_LIMIT)
    )
    with threadpool_limits(limits=thread_limit):
        model.fit(fold["X_train"], fold["y_train"])
        predictions = _fold_predictions(model, fold, context)
    frame = _prediction_frame(fold, predictions, context)
    artifact_temp = model_dir / f".{artifact.name}.{uuid.uuid4().hex}.tmp"
    shard_temp = shard_dir / f".{shard.name}.{uuid.uuid4().hex}.tmp"
    try:
        joblib.dump(
            {
                "feature_names": context.feature_names,
                "model": model,
                "preprocessor": fold["preprocessor"],
            },
            artifact_temp,
        )
        frame.write_parquet(shard_temp)
        os.replace(artifact_temp, artifact)
        os.replace(shard_temp, shard)
        ledger.complete_fold(
            training_hash=training.hash,
            candidate_identity=training.hash,
            fold_id=fold_id,
            fitted_state=artifact,
            prediction_shard=shard,
            resolved_settings=params,
        )
    finally:
        artifact_temp.unlink(missing_ok=True)
        shard_temp.unlink(missing_ok=True)
    return shard, False, time.perf_counter() - started


def _write_model_manifest(training: TrainingResult, *, immutable: bool = False) -> None:
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    files = {path.name: _sha256(path) for path in sorted(model_dir.glob("fold_*.joblib"))}
    manifest = model_dir / "manifest.json"
    record = {"files": files, "schema_version": 1}
    if immutable and manifest.exists():
        if json.loads(manifest.read_text()) != record:
            raise ValueError("locked linear fitted-state manifest conflict")
        return
    manifest_temp = model_dir / f".manifest.{uuid.uuid4().hex}.tmp"
    try:
        manifest_temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(manifest_temp, manifest)
    finally:
        manifest_temp.unlink(missing_ok=True)


def _fit_or_reuse_predictions(
    spec: dict[str, Any],
    context: LinearContext,
    training: TrainingResult,
    ledger: ExecutionLedger,
) -> tuple[pl.DataFrame, list[int], list[int]]:
    shards = []
    reused_folds = []
    fitted_folds = []
    for fold in context.folds:
        fold_id = int(fold["fold"])
        shard, reused, _ = _fit_or_reuse_fold(spec, context, training, ledger, fold)
        shards.append(shard)
        if reused:
            reused_folds.append(fold_id)
        else:
            fitted_folds.append(fold_id)

    _write_model_manifest(training, immutable=context.immutable_recovery)
    predictions = pl.scan_parquet(shards).sort("symbol", "timestamp", "fold").collect()
    return predictions, reused_folds, fitted_folds


def _prepare_batch_fold(base: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    """单独构建并返回一个预处理折。

    批处理路径将折循环置于外层，避免一次持有整个折集合；但若此处仍请求整个集合并从中挑选单折，就会重新引入该问题：若集合未超出记忆化预算，则构建
    一次并共享；若超出——`us_equities_panel` 有 16 折，每折 9.97 million 行、71 个特征，共 90 GB——就不会保留任何内容，每次调用都会重建全部
    16 折后只返回其中一折。请求单个切分的内存有界且耗时随单折规模线性变化。各折准备过程互相独立，因此单独构建的折与和其他折一起构建时完全相同。
    """
    folds = prepare_standardized_folds(
        base["mds"], [split], train_sample_frac=base["train_sample_frac"]
    )
    if len(folds) != 1 or int(folds[0]["fold"]) != int(split["fold"]):
        raise ValueError(f"linear request could not prepare fold {split['fold']}")
    return folds[0]


def _resolve_batch_candidate(
    study: Study,
    candidate: _BatchCandidate,
    base: dict[str, Any],
) -> None:
    placeholder_folds = tuple({"fold": int(split["fold"])} for split in base["splits"])
    spec, context = _build_resolved_request(
        study,
        candidate.request,
        label_ref=base["label_ref"],
        mds=base["mds"],
        splits=base["splits"],
        cv_record=base["cv_record"],
        config=candidate.config,
        effective=candidate.effective_params,
        expected=base["expected"],
        folds=placeholder_folds,
        runtime_provenance=base["runtime_provenance"],
    )
    candidate.spec = spec
    candidate.context = context
    cached = _cached_run(study, spec, context)
    if cached is not None:
        candidate.result = cached
        return
    candidate.started_at_s = time.perf_counter()
    candidate.started_cpu_s = cpu_seconds()
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    candidate.training = training
    candidate.ledger = ExecutionLedger(study, training.root)
    candidate.attempt = candidate.ledger.start(training.hash)


def _fail_batch_candidate(candidate: _BatchCandidate, error: Exception) -> None:
    if candidate.error is not None:
        return
    candidate.error = error
    if candidate.attempt is not None:
        candidate.attempt.finish(
            "failed",
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "reused_folds": candidate.reused_folds,
                "fitted_folds": candidate.fitted_folds,
            },
        )
        candidate.attempt = None


def _progress(message: str) -> None:
    """每个工作单元输出并立即刷新的时间戳日志行。

    特意不使用 tqdm 进度条。本运行器输出有两种读取方式，进度条均不适用：papermill 会将其捕获到笔记本单元格中，`nb-run.sh` 会将其同时写入日志，
    供数小时后通过 grep 查询运行是否仍在推进。进度条使用回车符重写同一行，日志中会变成不可读的单行，捕获的单元格也只显示最终帧——因此到了 07:30，
    它提供的信息与完全没有输出一样少。

    逐行日志能提供进度条无法提供的信息：每个工作单元的完成时间。因此“4 小时没有新日志行”就成为清晰可读的状态，这正是此函数要回答的问题。
    """
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def _run_batch_candidate_fold(candidate: _BatchCandidate, fold: dict[str, Any]) -> None:
    if candidate.result is not None or candidate.error is not None:
        return
    assert candidate.spec is not None
    assert candidate.context is not None
    assert candidate.training is not None
    assert candidate.ledger is not None
    fold_id = int(fold["fold"])
    if fold_id in candidate.reused_folds or fold_id in candidate.fitted_folds:
        return
    try:
        shard, reused, elapsed = _fit_or_reuse_fold(
            candidate.spec,
            candidate.context,
            candidate.training,
            candidate.ledger,
            fold,
        )
    except Exception as exc:
        _fail_batch_candidate(candidate, exc)
        return
    candidate.shards.append(shard)
    candidate.fit_elapsed_s += elapsed
    _progress(
        f"  fold {fold_id} {'reused' if reused else 'fitted'} for "
        f"{candidate.request.get('config_name', '?')} "
        f"in {elapsed:6.1f}s (config total {candidate.fit_elapsed_s:7.1f}s)"
    )
    (candidate.reused_folds if reused else candidate.fitted_folds).append(fold_id)


def _reuse_batch_candidate_fold(candidate: _BatchCandidate, fold_id: int) -> bool:
    if candidate.result is not None or candidate.error is not None:
        return True
    assert candidate.spec is not None
    assert candidate.training is not None
    assert candidate.ledger is not None
    params = candidate.spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
    training_dir = candidate.training.root / "run_log" / "training" / candidate.training.hash
    artifact = training_dir / "models" / f"fold_{fold_id}.joblib"
    shard = training_dir / "prediction_folds" / f"fold_{fold_id}.parquet"
    if not candidate.ledger.reusable_fold(
        training_hash=candidate.training.hash,
        candidate_identity=candidate.training.hash,
        fold_id=fold_id,
        fitted_state=artifact,
        prediction_shard=shard,
        resolved_settings=params,
    ):
        return False
    candidate.shards.append(shard)
    candidate.reused_folds.append(fold_id)
    return True


def _finish_batch_candidate(study: Study, candidate: _BatchCandidate) -> None:
    if candidate.result is not None or candidate.error is not None:
        return
    assert candidate.spec is not None
    assert candidate.context is not None
    assert candidate.training is not None
    assert candidate.attempt is not None
    try:
        if len(candidate.shards) != len(candidate.context.fold_ids):
            raise RuntimeError(
                f"linear candidate produced {len(candidate.shards)} of "
                f"{len(candidate.context.fold_ids)} fold shards"
            )
        _write_model_manifest(candidate.training)
        predictions = (
            pl.scan_parquet(candidate.shards).sort("symbol", "timestamp", "fold").collect()
        )
        prediction = study.results.publish_predictions(
            candidate.training,
            checkpoint_kind="final",
            checkpoint_value=None,
            split="validation",
            predictions=predictions,
            expected_keys=candidate.context.expected_keys,
            task_type=candidate.context.task_type,
            class_values=list(candidate.context.class_values) or None,
            eval_col="eval_actual" if candidate.context.eval_label_col else None,
            label=candidate.context.label_col,
        )
        diagnostics = {
            "cache_hit": False,
            "reused_folds": candidate.reused_folds,
            "fitted_folds": candidate.fitted_folds,
        }
        candidate.attempt.finish("completed", diagnostics)
        candidate.attempt = None
        _record_runtime(
            study,
            candidate.training,
            elapsed_s=time.perf_counter() - candidate.started_at_s,
            cpu_s=cpu_seconds() - candidate.started_cpu_s,
            fit_s=candidate.fit_elapsed_s,
        )
        candidate.result = ModelRun(candidate.training, (prediction,), diagnostics)
    except Exception as exc:
        _fail_batch_candidate(candidate, exc)


def _run_batch_group(
    study: Study,
    indexed_requests: list[tuple[int, dict[str, Any]]],
    compatibility_key: str,
    base: dict[str, Any],
    *,
    report_batch: bool,
    planned_effective: dict[int, dict[str, dict[str, Any]]] | None = None,
) -> list[_BatchCandidate]:
    fold_ids = tuple(int(split["fold"]) for split in base["splits"])
    candidates = []
    dependent = []
    for index, request in indexed_requests:
        config = _load_preset(request["config_name"])
        effective = (
            planned_effective[index]
            if planned_effective is not None
            else _fixed_effective_params(config, request["overrides"], fold_ids)
        )
        candidate = _BatchCandidate(index, request, config, effective or {})
        candidates.append(candidate)
        if effective is None:
            dependent.append(candidate)
            continue
        _resolve_batch_candidate(study, candidate, base)
    dependent_indices = {candidate.index for candidate in dependent}

    preparation_elapsed_s = 0.0
    # 该组实际构建的折数。准备结果由所有配置共享并跨运行缓存，因此若统计请求数，就会把未实际发生的工作也算进去。
    built_before = folds_built()
    first_pass_needed = bool(dependent) or any(
        candidate.result is None and candidate.error is None for candidate in candidates
    )
    if first_pass_needed:
        _progress(
            f"linear group {compatibility_key[:12]}: {len(candidates)} configurations x "
            f"{len(fold_ids)} folds, fold-major"
        )
        for split in base["splits"]:
            fold_id = int(split["fold"])
            fixed_pending = [
                candidate
                for candidate in candidates
                if candidate.index not in dependent_indices
                and not _reuse_batch_candidate_fold(candidate, fold_id)
            ]
            if not dependent and not fixed_pending:
                continue
            started = time.perf_counter()
            try:
                fold = _prepare_batch_fold(base, split)
            except Exception as exc:
                for candidate in candidates:
                    _fail_batch_candidate(candidate, exc)
                break
            preparation_elapsed_s += time.perf_counter() - started
            _progress(
                f"fold {fold_id} of {len(fold_ids)} prepared in "
                f"{time.perf_counter() - started:.1f}s; {len(fixed_pending)} configurations "
                f"to fit on it"
            )
            for candidate in dependent:
                if candidate.error is not None:
                    continue
                try:
                    candidate.effective_params.update(
                        _effective_params(candidate.config, candidate.request["overrides"], [fold])
                    )
                except Exception as exc:
                    _fail_batch_candidate(candidate, exc)
            for candidate in fixed_pending:
                _run_batch_candidate_fold(candidate, fold)
            del fold

    for candidate in candidates:
        if candidate.index not in dependent_indices:
            _finish_batch_candidate(study, candidate)

    active_dependent = []
    for candidate in dependent:
        if candidate.error is not None:
            continue
        if set(candidate.effective_params) != {str(fold_id) for fold_id in fold_ids}:
            _fail_batch_candidate(
                candidate,
                RuntimeError("linear candidate did not resolve parameters for every fold"),
            )
            continue
        try:
            _resolve_batch_candidate(study, candidate, base)
        except Exception as exc:
            _fail_batch_candidate(candidate, exc)
            continue
        if candidate.result is None:
            active_dependent.append(candidate)

    if active_dependent:
        for split in base["splits"]:
            fold_id = int(split["fold"])
            pending = [
                candidate
                for candidate in active_dependent
                if not _reuse_batch_candidate_fold(candidate, fold_id)
            ]
            if not pending:
                continue
            started = time.perf_counter()
            try:
                fold = _prepare_batch_fold(base, split)
            except Exception as exc:
                for candidate in active_dependent:
                    _fail_batch_candidate(candidate, exc)
                break
            preparation_elapsed_s += time.perf_counter() - started
            for candidate in pending:
                _run_batch_candidate_fold(candidate, fold)
            del fold
        for candidate in active_dependent:
            _finish_batch_candidate(study, candidate)

    group_digest = hashlib.sha256(compatibility_key.encode()).hexdigest()[:12]
    fit_elapsed_s = sum(candidate.fit_elapsed_s for candidate in candidates)
    measured_s = preparation_elapsed_s + fit_elapsed_s
    for candidate in candidates:
        if candidate.result is None or not report_batch:
            continue
        candidate.result.diagnostics.update(
            {
                "execution_order": "fold_major",
                "compatibility_group": group_digest,
                "compatibility_group_size": len(candidates),
                "base_fold_preparations": folds_built() - built_before,
                "base_fold_preparation_s": preparation_elapsed_s,
                "candidate_fit_s": candidate.fit_elapsed_s,
                "preparation_fraction": (preparation_elapsed_s / measured_s if measured_s else 0.0),
                "disk_fold_cache": False,
            }
        )
    return candidates


def plan_model_requests(
    study: Study,
    requests: list[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[Any, ...]]:
    """一次性解析一批请求，不进行拟合或写入结果行。"""
    if not requests:
        raise ValueError("linear batch planner requires at least one request")
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        groups.setdefault(_compatibility_key(request), []).append((index, request))

    ordered: list[dict[str, Any] | None] = [None] * len(requests)
    planned_groups = []
    # 缓存只保留一个条目，而不是不断增长的字典。该缓存使使用同一输入的两个兼容组只读取一次面板；若保留所有组的面板，多标签计划就会在整个运行期间
    # 为每个标签各自保留一个建模数据集。2026-09-10 在 nasdaq100_microstructure 上实测，每个标签调用一次 `load_modeling_dataset` 且没有释放：
    # 未进行任何拟合前，常驻内存依次达到 6.71、12.65、18.41、22.53 GiB，峰值为 35.79 GiB。其 06_linear 在一次调用中拟合 4 个标签，
    # 并在第三个标签处因 48.6 GB 占用而崩溃。
    cached_input_key: tuple[str, str, int] | None = None
    cached_inputs: tuple[Any, Any] | None = None
    for key, indexed_requests in groups.items():
        input_key = _input_compatibility_key(indexed_requests[0][1])
        if cached_input_key != input_key:
            # 在读取下一面板之前释放，因此两者不会同时驻留。
            cached_input_key, cached_inputs = None, None
        base = _load_batch_base(
            study,
            indexed_requests[0][1],
            inputs=cached_inputs,
        )
        cached_input_key, cached_inputs = input_key, (base["label_ref"], base["mds"])
        fold_ids = tuple(int(split["fold"]) for split in base["splits"])
        candidates = []
        dependent = []
        for index, request in indexed_requests:
            config = _load_preset(request["config_name"])
            effective = _fixed_effective_params(config, request["overrides"], fold_ids)
            candidate = _BatchCandidate(index, request, config, effective or {})
            candidates.append(candidate)
            if effective is None:
                dependent.append(candidate)

        if dependent:
            for split in base["splits"]:
                fold = _prepare_batch_fold(base, split)
                try:
                    for candidate in dependent:
                        candidate.effective_params.update(
                            _effective_params(
                                candidate.config,
                                candidate.request["overrides"],
                                [fold],
                            )
                        )
                finally:
                    del fold

        placeholder_folds = tuple({"fold": fold_id} for fold_id in fold_ids)
        for candidate in candidates:
            if set(candidate.effective_params) != {str(fold_id) for fold_id in fold_ids}:
                raise RuntimeError(
                    f"linear planner did not resolve every fold for "
                    f"{candidate.request['config_name']}"
                )
            spec, _ = _build_resolved_request(
                study,
                candidate.request,
                label_ref=base["label_ref"],
                mds=base["mds"],
                splits=base["splits"],
                cv_record=base["cv_record"],
                config=candidate.config,
                effective=candidate.effective_params,
                expected=base["expected"],
                folds=placeholder_folds,
                runtime_provenance=base["runtime_provenance"],
            )
            ordered[candidate.index] = spec
        planned_groups.append(
            (
                key,
                indexed_requests,
                base,
                {candidate.index: candidate.effective_params for candidate in candidates},
            )
        )
        # payload 会在整个运行期间保留，而 `mds` 远大于 `base` 中的其他内容。`run_model_plan` 到达本组时重新加载其面板，结束后再释放，因此任一时刻
        # 只保留一个面板，而不是每个组各留一个。规划阶段的其他结果不会重建——切分、预期键和 `base` 中的来源信息仍采用原规划值——因此身份不会改变。
        base["mds"] = None
    cached_input_key, cached_inputs = None, None
    # 保留 `_INPUT_MEMO` 中最后一组的面板，而不是清空。它是单条目备忘，下一次未命中时会自行清除，因此最多占用一个面板而非每组一个，也让单组规划可以
    # 不经第二次读取直接进入执行阶段。
    if any(spec is None for spec in ordered):
        raise RuntimeError("linear batch planner did not resolve every request")
    return tuple(spec for spec in ordered if spec is not None), tuple(planned_groups)


def run_model_plan(study: Study, payload: tuple[Any, ...]) -> tuple[ModelRun, ...]:
    ordered: list[ModelRun | None] = [
        None for _ in range(sum(len(indexed) for _, indexed, _, _ in payload))
    ]
    failures = []
    for key, indexed_requests, base, planned_effective in payload:
        if base.get("mds") is None:
            # 规划阶段将其释放，而不是让每组面板一直保留到运行结束。
            # 每组重新加载一次只需进行一次扫描，nasdaq100_microstructure 分钟面板约耗时 18 s；相比之下，原方案会在包含 4 个标签的调用期间持续占用
            # 22.53 GiB。
            request = indexed_requests[0][1]
            tier = ExecutionTier(request["execution_tier"])
            study.require_writable()
            study.activate(tier)
            _, base["mds"] = _load_inputs(
                study,
                request,
                tier,
                int(dict(request["preview_reductions"]).get("max_symbols", 0)),
            )
        try:
            candidates = _run_batch_group(
                study,
                indexed_requests,
                key,
                base,
                report_batch=len(ordered) > 1,
                planned_effective=planned_effective,
            )
        except Exception as error:
            failures.append(error)
            continue
        finally:
            # 无论该组执行了什么操作，现在都释放其面板，下一组会加载自己的面板。
            base["mds"] = None
            clear_input_memo()
        for candidate in candidates:
            if candidate.error is not None:
                failures.append(candidate.error)
            elif candidate.result is not None:
                ordered[candidate.index] = candidate.result
    if failures:
        raise failures[0]
    if any(result is None for result in ordered):
        raise RuntimeError("linear planned batch did not produce every requested result")
    return tuple(result for result in ordered if result is not None)


def run_model_requests(study: Study, requests: list[dict[str, Any]]) -> tuple[ModelRun, ...]:
    if not requests:
        raise ValueError("linear batch runner requires at least one request")
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        groups.setdefault(_compatibility_key(request), []).append((index, request))

    ordered: list[ModelRun | None] = [None] * len(requests)
    failures: list[Exception] = []
    # 保留一个条目，而非不断增长的字典——见 `plan_model_requests`。以输入为键的字典会把每个标签的面板都保留到调用结束；在
    # nasdaq100_microstructure 上，4 个标签在任何拟合开始前就会占用 22.53 GiB。
    cached_input_key: tuple[str, str, int] | None = None
    cached_inputs: tuple[Any, Any] | None = None
    for key, indexed_requests in groups.items():
        input_key = _input_compatibility_key(indexed_requests[0][1])
        if cached_input_key != input_key:
            cached_input_key, cached_inputs = None, None
        base = _load_batch_base(
            study,
            indexed_requests[0][1],
            inputs=cached_inputs,
        )
        cached_input_key, cached_inputs = input_key, (base["label_ref"], base["mds"])
        candidates = _run_batch_group(
            study,
            indexed_requests,
            key,
            base,
            report_batch=len(requests) > 1,
        )
        for candidate in candidates:
            if candidate.error is not None:
                failures.append(candidate.error)
            elif candidate.result is not None:
                ordered[candidate.index] = candidate.result
    if failures:
        raise failures[0]
    if any(result is None for result in ordered):
        raise RuntimeError("linear batch did not produce every requested result")
    return tuple(result for result in ordered if result is not None)


def run_resolved_request(
    study: Study,
    spec: dict[str, Any],
    context: LinearContext,
) -> ModelRun:
    cached = _cached_run(study, spec, context)
    if cached is not None:
        return cached

    started = time.perf_counter()
    started_cpu = cpu_seconds()
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    ledger = ExecutionLedger(study, training.root)
    attempt = ledger.start(training.hash)
    try:
        predictions, reused_folds, fitted_folds = _fit_or_reuse_predictions(
            spec, context, training, ledger
        )
        prediction = study.results.publish_predictions(
            training,
            checkpoint_kind=context.checkpoint_kind,
            checkpoint_value=context.checkpoint_value,
            split=context.prediction_split,
            predictions=predictions,
            expected_keys=context.expected_keys,
            task_type=context.task_type,
            class_values=list(context.class_values) or None,
            eval_col="eval_actual" if context.eval_label_col else None,
            label=context.label_col,
        )
        diagnostics = {
            "cache_hit": False,
            "reused_folds": reused_folds,
            "fitted_folds": fitted_folds,
        }
        attempt.finish("completed", diagnostics)
    except Exception as exc:
        attempt.finish("failed", {"error_type": type(exc).__name__, "error": str(exc)})
        raise
    _record_runtime(
        study,
        training,
        elapsed_s=time.perf_counter() - started,
        cpu_s=cpu_seconds() - started_cpu,
    )
    return ModelRun(training=training, predictions=(prediction,), diagnostics=diagnostics)


def validate_locked_run(
    study: Study,
    spec: dict[str, Any],
    context: LinearContext,
    run: ModelRun,
) -> str:
    """校验持久化拟合、预测分片和选中的预测结果。"""
    if run.training.hash != training_hash_from_spec(spec) or len(run.predictions) != 1:
        raise ValueError("locked linear run has the wrong training or prediction identity")
    prediction = run.predictions[0]
    record = prediction.registry_record()
    expected_checkpoint = (
        context.prediction_split,
        context.checkpoint_kind,
        context.checkpoint_value,
    )
    if (
        record["split"],
        record["checkpoint_kind"],
        record["checkpoint_value"],
    ) != expected_checkpoint:
        raise ValueError("locked linear run published the wrong checkpoint")
    published = prediction.load().sort("symbol", "timestamp", "fold")

    training_dir = run.training.root / "run_log" / "training" / run.training.hash
    model_dir = training_dir / "models"
    manifest = model_dir / "manifest.json"
    if not manifest.is_file():
        raise ValueError("locked linear run has no fitted-state manifest")
    manifest_record = json.loads(manifest.read_text())
    expected_files = {f"fold_{fold_id}.joblib" for fold_id in context.fold_ids}
    if set(manifest_record.get("files") or {}) != expected_files:
        raise ValueError("locked linear fitted-state manifest has the wrong fold population")
    ledger = ExecutionLedger(study, run.training.root)
    shards = []
    for fold_id in context.fold_ids:
        params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
        artifact = model_dir / f"fold_{fold_id}.joblib"
        shard = training_dir / "prediction_folds" / f"fold_{fold_id}.parquet"
        if manifest_record["files"][artifact.name] != _sha256(artifact):
            raise ValueError("locked linear fitted-state digest does not validate")
        if not ledger.reusable_fold(
            training_hash=run.training.hash,
            candidate_identity=run.training.hash,
            fold_id=fold_id,
            fitted_state=artifact,
            prediction_shard=shard,
            resolved_settings=params,
        ):
            raise ValueError("locked linear completed-fold record does not validate")
        shards.append(pl.read_parquet(shard))
    # 发布时，如果预测帧尚未包含标签，流水线会为其添加标签（`_with_prediction_label` 是 4 个模型族共同使用的唯一发布路径）；逐折分片已先写入磁盘。
    # 因此，在比较重建帧与已发布帧之前，重建帧也必须以相同方式附加标签。否则本检查会比较 5 列帧与 6 列帧，永远无法通过；直到线性配置首次
    # 携带 holdout 才会触发，而 fx_pairs 正是在载体选择修正后发生这种情况。应添加该标签，而不是删掉已发布列，因为重建结果必须与发布时的标签一致。
    # 分片保存的是拟合过程写出的原始帧；`published` 经 `PredictionResult.load` 读取后，会将 `Date` 决策时间列扩展为 `Datetime(us, 'UTC')`，
    # 以便不同模型族进行连接。`equals` 会比较 dtype，因此重建帧必须采用同样转换，否则检查会因表示形式而失败，而不是检测它本来要比较的数值。
    reconstructed = _timestamps_as_utc(
        _with_prediction_label(
            pl.concat(shards).sort("symbol", "timestamp", "fold"), str(spec["label"])
        ),
        widen_dates=True,
    )
    if not reconstructed.equals(published):
        raise ValueError("locked linear fitted state does not reproduce published predictions")
    return hashlib.sha256(canonical_json(manifest_record).encode()).hexdigest()
