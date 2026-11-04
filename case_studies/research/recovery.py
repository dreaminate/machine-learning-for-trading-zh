from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from case_studies.utils.registry.specs import canonical_json
from case_studies.utils.registry.store import _open_registry, _utc_now

if TYPE_CHECKING:
    from .workspace import Study


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(root: Path, path: Path) -> str:
    """返回制品在 Study 自身路径空间中的地址。

    刻意不解析符号链接。若某个 Study 的 ``run_log`` 是指向共享制品存储的符号链接，制品解析后的路径会位于 Study 根目录之外；
    因此解析路径会拒绝一个按 Study 自身的路径体系实际上位于其内部的文件。若 ``run_log`` 是真实目录——例如由
    ``ML4T_OUTPUT_DIR`` 驱动的情况——路径则不会离开根目录，因此此前运行没有遇到该问题；这就是它能够通过早期运行的全部原因。
    触发条件是目录布局，而非执行层级。

    从用途上说，解析路径也是错误的。结果是一个相对于 Study 的标签：``reusable_fold`` 会将它与存储行比较；若需要重新
    打开制品——``scripts/prove_cme_futures_interface.py`` 就是如此——该标签会与 Study 根目录拼接，因此必须按 Study 自身
    使用的路径来标识制品。解析后的标签无法在这次拼接中保持有效，而且会悄悄依赖写入时符号链接指向的位置；
    若之后重新指向存储位置，已完成的折就无法匹配，导致已完成的工作被再次运行。

    ``..`` 仍会在不跟随符号链接的情况下规范化清除，因此若路径越出 Study 根目录，就会遭到拒绝，而不会被记录成包含 ``..`` 的标签。
    """
    relative = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    if relative == os.pardir or relative.startswith(f"{os.pardir}{os.sep}"):
        raise ValueError(f"completed-fold artifact is outside the study root: {path}")
    return relative


@dataclass(frozen=True)
class ExecutionAttempt:
    study: Study
    root: Path
    id: str
    scientific_identity: str

    def finish(self, status: str, diagnostics: dict[str, Any]) -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("execution attempt status must be completed or failed")
        db = _open_registry(self.root)
        try:
            updated = db.execute(
                "UPDATE execution_attempts SET status = ?, diagnostics_json = ?, "
                "completed_at = ? WHERE attempt_id = ? AND status = 'running'",
                (status, canonical_json(diagnostics), _utc_now(), self.id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"execution attempt {self.id} is not running")
            db.commit()
        finally:
            db.close()


class ExecutionLedger:
    def __init__(self, study: Study, root: Path | None = None) -> None:
        self.study = study
        self.root = root or study.root

    def start(self, scientific_identity: str) -> ExecutionAttempt:
        self.study.require_writable()
        attempt_id = uuid.uuid4().hex
        db = _open_registry(self.root)
        try:
            db.execute(
                "INSERT INTO execution_attempts "
                "(attempt_id, scientific_identity, status, diagnostics_json, started_at) "
                "VALUES (?,?,?,?,?)",
                (attempt_id, scientific_identity, "running", "{}", _utc_now()),
            )
            db.commit()
        finally:
            db.close()
        return ExecutionAttempt(self.study, self.root, attempt_id, scientific_identity)

    def fold_completion_exists(
        self,
        *,
        training_hash: str,
        candidate_identity: str,
        fold_id: int,
    ) -> bool:
        db_path = self.root / "run_log" / "registry.db"
        with sqlite3.connect(db_path) as db:
            row = db.execute(
                "SELECT 1 FROM candidate_fold_completions WHERE training_hash = ? "
                "AND candidate_identity = ? AND fold_id = ?",
                (training_hash, candidate_identity, fold_id),
            ).fetchone()
        return row is not None

    def reusable_fold(
        self,
        *,
        training_hash: str,
        candidate_identity: str,
        fold_id: int,
        fitted_state: Path,
        prediction_shard: Path,
        resolved_settings: dict[str, Any],
    ) -> bool:
        db_path = self.root / "run_log" / "registry.db"
        with sqlite3.connect(db_path) as db:
            row = db.execute(
                "SELECT fitted_state_path, fitted_state_digest, prediction_shard_path, "
                "prediction_shard_digest, resolved_settings_json "
                "FROM candidate_fold_completions WHERE training_hash = ? "
                "AND candidate_identity = ? AND fold_id = ?",
                (training_hash, candidate_identity, fold_id),
            ).fetchone()
        if row is None or not fitted_state.is_file() or not prediction_shard.is_file():
            return False
        expected_paths = (
            _relative(self.root, fitted_state),
            _relative(self.root, prediction_shard),
        )
        return (
            row[0] == expected_paths[0]
            and row[2] == expected_paths[1]
            and row[1] == _sha256(fitted_state)
            and row[3] == _sha256(prediction_shard)
            and json.loads(row[4]) == json.loads(canonical_json(resolved_settings))
        )

    def complete_fold(
        self,
        *,
        training_hash: str,
        candidate_identity: str,
        fold_id: int,
        fitted_state: Path,
        prediction_shard: Path,
        resolved_settings: dict[str, Any],
    ) -> None:
        if not fitted_state.is_file() or not prediction_shard.is_file():
            raise ValueError("completed fold requires fitted state and prediction shard artifacts")
        row = (
            training_hash,
            candidate_identity,
            fold_id,
            _relative(self.root, fitted_state),
            _sha256(fitted_state),
            _relative(self.root, prediction_shard),
            _sha256(prediction_shard),
            canonical_json(resolved_settings),
            _utc_now(),
        )
        db = _open_registry(self.root)
        try:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR REPLACE INTO candidate_fold_completions "
                "(training_hash, candidate_identity, fold_id, fitted_state_path, "
                "fitted_state_digest, prediction_shard_path, prediction_shard_digest, "
                "resolved_settings_json, completed_at) VALUES (?,?,?,?,?,?,?,?,?)",
                row,
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
