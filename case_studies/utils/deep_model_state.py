from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = 1


def declared_epoch_checkpoints(n_epochs: int, checkpoint_interval: int) -> tuple[int, ...]:
    if n_epochs < 1 or checkpoint_interval < 1:
        raise ValueError("n_epochs and checkpoint_interval must be positive")
    checkpoints = list(range(checkpoint_interval, n_epochs + 1, checkpoint_interval))
    if not checkpoints or checkpoints[-1] != n_epochs:
        checkpoints.append(n_epochs)
    return tuple(checkpoints)


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def _tensorize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, Mapping):
        return {str(key): _tensorize(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_tensorize(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"unsupported checkpoint value {type(value).__name__}")


def _untensorize(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {key: _untensorize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_untensorize(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _semantic_digest(value: Any) -> str:
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(b"tensor")
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        elif isinstance(item, Mapping):
            digest.update(b"mapping")
            for key in sorted(item):
                digest.update(str(key).encode())
                update(item[key])
        elif isinstance(item, list | tuple):
            digest.update(b"sequence")
            for member in item:
                update(member)
        else:
            digest.update(repr(item).encode())

    update(value)
    return digest.hexdigest()


def checkpoint_sidecar(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.json")


def deep_checkpoint_path(root: Path, config_name: str, fold: int, checkpoint: int) -> Path:
    return Path(root) / config_name / f"fold_{fold:02d}" / f"epoch_{checkpoint:04d}.pt"


def write_deep_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    architecture: str,
    model_kwargs: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> Path:
    """写入一个不可变的拟合检查点及其摘要 sidecar。"""
    path = Path(path)
    sidecar = checkpoint_sidecar(path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "architecture": architecture,
        "model_kwargs": _tensorize(model_kwargs),
        "preprocessing": _tensorize(preprocessing),
        "metadata": _tensorize(metadata),
        "state_dict": _cpu_state_dict(model),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    checkpoint_tmp = path.with_name(f".{path.name}.{token}.tmp")
    sidecar_tmp = sidecar.with_name(f".{sidecar.name}.{token}.tmp")
    try:
        torch.save(payload, checkpoint_tmp)
        record = {
            "schema_version": SCHEMA_VERSION,
            "sha256": _sha256(checkpoint_tmp),
            "content_sha256": _semantic_digest(payload),
            "size": checkpoint_tmp.stat().st_size,
            "architecture": architecture,
            "metadata": _tensorize(metadata),
        }
        sidecar_tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        if path.exists() or sidecar.exists():
            if path.is_file() and sidecar.is_file():
                existing = json.loads(sidecar.read_text())
                if existing.get("content_sha256") == record["content_sha256"] and _sha256(
                    path
                ) == existing.get("sha256"):
                    return path
            raise FileExistsError(f"immutable checkpoint conflict: {path}")
        os.replace(checkpoint_tmp, path)
        try:
            os.replace(sidecar_tmp, sidecar)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    finally:
        checkpoint_tmp.unlink(missing_ok=True)
        sidecar_tmp.unlink(missing_ok=True)
    return path


def load_deep_checkpoint(path: Path) -> dict[str, Any]:
    """仅在不可变摘要约定校验通过后加载检查点。"""
    path = Path(path)
    sidecar = checkpoint_sidecar(path)
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"checkpoint or sidecar is missing: {path}")
    record = json.loads(sidecar.read_text())
    actual_digest = _sha256(path)
    if record.get("schema_version") != SCHEMA_VERSION or record.get("sha256") != actual_digest:
        raise ValueError(f"checkpoint digest does not match its sidecar: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema: {payload.get('schema_version')}")
    return _untensorize(payload)


def restore_deep_model(
    path: Path,
    factory: Callable[[str, Mapping[str, Any]], nn.Module],
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """重建拟合后的模型，并返回其预处理信息和元数据。"""
    payload = load_deep_checkpoint(path)
    model = factory(payload["architecture"], payload["model_kwargs"])
    tensor_state = {
        name: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        for name, value in payload["state_dict"].items()
    }
    model.load_state_dict(tensor_state, strict=True)
    model.eval()
    return model, payload["preprocessing"], payload["metadata"]


def _deep_checkpoint_defect(
    path: Path, *, config_name: str, architecture: str | None
) -> str | None:
    """说明此检查点为何不能作为可用的拟合状态；可用时返回 None。

    下方的严格总体检查和逐折报告都会在此判定单个检查点，因此恢复运行绝不会接受
    晋升操作会拒绝的文件。
    """
    try:
        payload = load_deep_checkpoint(path)
    except (FileNotFoundError, ValueError) as error:
        return f"fitted checkpoint population is incomplete: {path} ({error})"
    metadata = payload["metadata"]
    required_metadata = {
        "config_name": config_name,
        "fold": int(path.parent.name.removeprefix("fold_")),
        "checkpoint_kind": "epoch",
        "checkpoint_value": int(path.stem.removeprefix("epoch_")),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in required_metadata.items()
        if metadata.get(key) != value
    }
    if architecture is not None and payload["architecture"] != architecture:
        mismatches["architecture"] = (payload["architecture"], architecture)
    if mismatches:
        return f"fitted checkpoint metadata mismatch at {path}: {mismatches}"
    return None


def validate_deep_checkpoint_population(
    root: Path,
    *,
    config_name: str,
    fold_ids: list[int] | tuple[int, ...],
    checkpoints: list[int] | tuple[int, ...],
    architecture: str | None = None,
) -> tuple[Path, ...]:
    """要求拟合状态的文件集合与单个请求声明的总体完全一致。"""
    expected = tuple(
        deep_checkpoint_path(root, config_name, fold, checkpoint)
        for fold in sorted({int(value) for value in fold_ids})
        for checkpoint in sorted({int(value) for value in checkpoints})
    )
    if not expected:
        raise ValueError("checkpoint validation requires folds and checkpoint values")
    for path in expected:
        defect = _deep_checkpoint_defect(path, config_name=config_name, architecture=architecture)
        if defect is not None:
            raise ValueError(defect)
    actual = {
        path for path in (Path(root) / config_name).glob("fold_*/epoch_*.pt") if path.is_file()
    }
    extras = actual - set(expected)
    if extras:
        raise ValueError(
            f"fitted checkpoint population contains undeclared artifacts: "
            f"{[str(path) for path in sorted(extras)]}"
        )
    return expected


def complete_deep_checkpoint_folds(
    root: Path,
    *,
    config_name: str,
    fold_ids: list[int] | tuple[int, ...],
    checkpoints: list[int] | tuple[int, ...],
    architecture: str | None = None,
) -> tuple[int, ...]:
    """返回 `root` 下已包含所有声明检查点的各个折。

    此函数只报告状态，不会因目录结构不完整而抛出异常。只有某折所有已声明的检查点
    都通过 `validate_deep_checkpoint_population` 所执行的同一项检查，该折才会计入；
    因此此处列出的折都能通过晋升操作的检查。若运行中断导致某折只写入一部分文件，
    该折就不会计入，重新拟合时会覆盖已有内容。
    """
    wanted = sorted({int(value) for value in checkpoints})
    complete = []
    for fold in sorted({int(value) for value in fold_ids}):
        paths = [deep_checkpoint_path(root, config_name, fold, value) for value in wanted]
        if paths and all(
            _deep_checkpoint_defect(path, config_name=config_name, architecture=architecture)
            is None
            for path in paths
        ):
            complete.append(fold)
    return tuple(complete)
