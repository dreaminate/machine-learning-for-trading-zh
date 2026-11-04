"""案例研究产物配套文件的兼容加载器。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from utils.paths import get_case_study_dir

try:
    from ml4t.backtest.spec_io import load_spec as _load_shared_spec
except ImportError:  # pragma: no cover - 取决于当前安装状态
    _load_shared_spec = None


def _artifact_root(case_study_id: str) -> Path:
    return get_case_study_dir(case_study_id, create=False) / "config" / "artifacts"


def _to_mapping(spec: Any) -> dict[str, Any]:
    if isinstance(spec, Mapping):
        return dict(spec)
    if hasattr(spec, "to_dict"):
        return dict(spec.to_dict())
    raise TypeError(f"Unsupported artifact spec type: {type(spec).__name__}")


def _load_spec(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if _load_shared_spec is not None:
        return _to_mapping(_load_shared_spec(path))
    with path.open() as f:
        data = yaml.safe_load(f)
    return dict(data) if data else None


@cache
def _load_setup_config_cached(case_study_id: str) -> dict[str, Any]:
    path = get_case_study_dir(case_study_id, create=False) / "config" / "setup.yaml"
    if not path.exists():
        return {}
    with path.open() as f:
        data = yaml.safe_load(f)
    return dict(data) if data else {}


def load_setup_config(case_study_id: str) -> dict[str, Any]:
    """返回某案例研究解析后的完整 `config/setup.yaml`。

    `load_evaluation_config` 只返回 `evaluation` 区块。
    还需要 `labels` 信息的调用方，包括缓冲、主要标签和变体缓冲，应通过这里读取文件，
    而不自行重新解析 YAML。
    """
    return deepcopy(_load_setup_config_cached(case_study_id))


@cache
def _load_market_data_spec_cached(case_study_id: str) -> dict[str, Any] | None:
    return _load_spec(_artifact_root(case_study_id) / "market_data.yaml")


@cache
def _load_label_spec_cached(case_study_id: str, label: str) -> dict[str, Any] | None:
    return _load_spec(_artifact_root(case_study_id) / "labels" / f"{label}.yaml")


@cache
def _load_feature_spec_cached(case_study_id: str, feature_set: str) -> dict[str, Any] | None:
    return _load_spec(_artifact_root(case_study_id) / "features" / f"{feature_set}.yaml")


def load_market_data_spec(case_study_id: str) -> dict[str, Any] | None:
    spec = _load_market_data_spec_cached(case_study_id)
    return deepcopy(spec) if spec is not None else None


def load_label_spec(case_study_id: str, label: str) -> dict[str, Any] | None:
    spec = _load_label_spec_cached(case_study_id, label)
    return deepcopy(spec) if spec is not None else None


def load_feature_spec(case_study_id: str, feature_set: str) -> dict[str, Any] | None:
    spec = _load_feature_spec_cached(case_study_id, feature_set)
    return deepcopy(spec) if spec is not None else None


def resolve_storage_path(
    case_study_id: str,
    spec: dict[str, Any] | None,
    default_relative_path: str,
) -> Path:
    if spec is None:
        return get_case_study_dir(case_study_id, create=False) / default_relative_path
    storage = spec.get("storage", {})
    rel_path = storage.get("path", default_relative_path)
    return get_case_study_dir(case_study_id, create=False) / str(rel_path)


def resolve_label_buffer(
    case_study_id: str,
    label: str,
    setup: Mapping[str, Any] | None = None,
) -> str | None:
    label_spec = load_label_spec(case_study_id, label)
    if label_spec is not None:
        definition = label_spec.get("definition", {})
        if definition.get("buffer"):
            return str(definition["buffer"])

    labels = (setup or {}).get("labels", {})
    if labels.get("primary") == label and labels.get("buffer"):
        return str(labels["buffer"])
    variant_buffers = labels.get("variant_buffers", {})
    if label in variant_buffers:
        return str(variant_buffers[label])
    return None


LABEL_BUFFER_UNITS = ("sessions", "calendar")
DEFAULT_LABEL_BUFFER_UNIT = "sessions"


def resolve_label_buffer_unit(
    case_study_id: str,
    label: str,
    setup: Mapping[str, Any] | None = None,
) -> str:
    """确定标签缓冲按交易时段还是日历时间计数。

    缓冲写作时长，例如 ``21D``、``35D``、``8H``，但时长本身没有说明采用哪种口径，
    而这两种口径都在使用。按交易时段排列的日频面板中，``21D`` 表示 21 个交易时段；
    若从留出集边界减去 21 个日历日，会泄露约六个交易时段的数据。
    ``sp500_options`` 为 ``ret_to_expiry`` 声明 ``35D``，
    这是真正按日历计的期权到期期限。若读成 35 个交易时段，就会删去约七周，而正确值应为五周；
    这造成的是数据损失而非泄露，但仍会使数据框早于必要时点结束。

    没有声明时，各调用方都会独立猜测，而且无论在哪里猜，都有一类标签会被误解。
    这里就是该项声明；默认值为 ``sessions``，因为只要配置了交易日历，
    每个 ``D`` 缓冲原本就按这种口径解释。

    声明方式及优先顺序与缓冲本身（:func:`resolve_label_buffer`）一致：
    可在标签规格的 ``definition.buffer_unit`` 下声明；
    或在 ``setup.yaml`` 中，为主要标签使用 ``labels.buffer_unit``，
    为变体使用 ``labels.variant_buffer_units[<label>]``。
    """
    label_spec = load_label_spec(case_study_id, label)
    declared: Any = None
    if label_spec is not None:
        declared = (label_spec.get("definition", {}) or {}).get("buffer_unit")

    if declared is None:
        labels = (setup or {}).get("labels", {})
        if labels.get("primary") == label:
            declared = labels.get("buffer_unit")
        if declared is None:
            declared = (labels.get("variant_buffer_units") or {}).get(label)

    if declared is None:
        return DEFAULT_LABEL_BUFFER_UNIT
    unit = str(declared)
    if unit not in LABEL_BUFFER_UNITS:
        raise ValueError(
            f"{case_study_id}/{label}: buffer_unit is {unit!r}, "
            f"not one of {list(LABEL_BUFFER_UNITS)}"
        )
    return unit


def resolve_label_horizon(
    case_study_id: str,
    label: str,
    setup: Mapping[str, Any] | None = None,
) -> str | None:
    """返回结果期限，该期限可能短于交叉验证缓冲。"""
    label_spec = load_label_spec(case_study_id, label)
    if label_spec is not None:
        definition = label_spec.get("definition", {})
        if definition.get("horizon"):
            return str(definition["horizon"])

    labels = (setup or {}).get("labels", {})
    horizon = (labels.get("horizons") or {}).get(label)
    return str(horizon) if horizon else resolve_label_buffer(case_study_id, label, setup)


def resolve_market_semantics(
    case_study_id: str,
    setup: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    market_spec = load_market_data_spec(case_study_id) or {}
    semantics = market_spec.get("semantics", {})
    evaluation = (setup or {}).get("evaluation", {})
    return {
        "calendar": semantics.get("calendar") or evaluation.get("calendar"),
        "timezone": semantics.get("timezone"),
        "data_frequency": semantics.get("data_frequency"),
        "timestamp_semantics": semantics.get("timestamp_semantics"),
        "session_start_time": semantics.get("session_start_time"),
        "bar_type": semantics.get("bar_type"),
    }


def resolve_market_runtime(case_study_id: str) -> dict[str, Any]:
    market_spec = load_market_data_spec(case_study_id) or {}
    runtime = market_spec.get("runtime", {})
    return dict(runtime) if isinstance(runtime, Mapping) else {}


__all__ = [
    "DEFAULT_LABEL_BUFFER_UNIT",
    "LABEL_BUFFER_UNITS",
    "load_feature_spec",
    "load_label_spec",
    "load_market_data_spec",
    "resolve_label_buffer",
    "resolve_label_buffer_unit",
    "resolve_label_horizon",
    "resolve_market_runtime",
    "resolve_market_semantics",
    "resolve_storage_path",
]
