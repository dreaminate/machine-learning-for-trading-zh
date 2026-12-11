"""Auditable, idempotent maintenance for semantically duplicate backtests."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
    backtest_hash_from_parts,
    canonical_json,
    prediction_hash_from_parts,
    project_training_identity,
    training_hash_from_spec,
)
from .store import _git_hash, _open_registry, _prediction_dir, _save_json, _training_dir, _utc_now

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


@dataclass(frozen=True)
class DuplicateBacktest:
    keep_hash: str
    drop_hashes: tuple[str, ...]


@dataclass(frozen=True)
class TrainingIdentityMigration:
    source_training_hash: str
    target_training_hash: str
    prediction_map: dict[str, str]
    migrated_fields: tuple[str, ...]
    created: bool

    def with_created(self, created: bool) -> TrainingIdentityMigration:
        return replace(self, created=created)


_MIGRATABLE_FIELDS = frozenset({"computation.source_identity"})


def _normalized_training_identity(spec: dict[str, Any]) -> dict[str, Any]:
    projection = project_training_identity(spec)
    common = {
        "family": projection["family"],
        "label": projection["label"],
        "seed": projection["seed"],
        "execution_tier": projection["execution_tier"],
    }
    if spec["identity_version"] == IDENTITY_VERSION:
        computation = projection["computation"]
    else:
        computation = {
            key: value
            for key, value in projection.items()
            if key not in {*common, "identity_version", "resolved_spec_schema"}
        }
    return {**common, "computation": copy.deepcopy(computation)}


def _remove_path(record: dict[str, Any], path: str) -> None:
    parts = path.split(".")
    parent: Any = record
    for part in parts[:-1]:
        if not isinstance(parent, dict) or part not in parent:
            return
        parent = parent[part]
    if isinstance(parent, dict):
        parent.pop(parts[-1], None)


def _first_difference(left: Any, right: Any, prefix: str = "") -> str:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                return path
            difference = _first_difference(left[key], right[key], path)
            if difference:
                return difference
        return ""
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{prefix}.length"
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            difference = _first_difference(left_item, right_item, f"{prefix}[{index}]")
            if difference:
                return difference
        return ""
    return "" if left == right else prefix


def _artifact_manifest(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _row(db: sqlite3.Connection, table: str, key: str, value: str) -> dict[str, Any] | None:
    cursor = db.execute(f'SELECT * FROM "{table}" WHERE "{key}" = ?', (value,))
    values = cursor.fetchone()
    if values is None:
        return None
    return dict(zip((column[0] for column in cursor.description), values, strict=True))


def _insert_record(db: sqlite3.Connection, table: str, record: dict[str, Any]) -> None:
    columns = tuple(record)
    placeholders = ",".join("?" for _ in columns)
    column_sql = ",".join(f'"{column}"' for column in columns)
    db.execute(
        f'INSERT INTO "{table}" ({column_sql}) VALUES ({placeholders})',
        tuple(record[column] for column in columns),
    )


def _reconcile_table_schema(
    source_db: sqlite3.Connection,
    target_db: sqlite3.Connection,
    table: str,
) -> None:
    source_columns = source_db.execute(f'PRAGMA table_info("{table}")').fetchall()
    target_names = {row[1] for row in target_db.execute(f'PRAGMA table_info("{table}")').fetchall()}
    for column in source_columns:
        name = str(column[1])
        if name in target_names:
            continue
        declared_type = str(column[2] or "TEXT")
        target_db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {declared_type}')


def _validate_manifest_files(model_root: Path, manifest: Path) -> None:
    try:
        files = json.loads(manifest.read_text()).get("files")
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError(f"invalid fitted-state manifest: {manifest}") from exc
    if not isinstance(files, dict) or not files:
        raise ValueError(f"empty fitted-state manifest: {manifest}")
    for relative, expected_digest in files.items():
        artifact = model_root / relative
        if (
            not artifact.is_file()
            or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected_digest
        ):
            raise ValueError(f"fitted-state manifest mismatch: {artifact}")


def _validate_fitted_state(source: Any, spec: dict[str, Any]) -> None:
    computation = spec.get("computation", spec)
    model = computation.get("model")
    cv = computation.get("cv")
    schedule = computation.get("checkpoint_schedule")
    if not isinstance(model, dict) or not isinstance(cv, dict) or not isinstance(schedule, list):
        raise ValueError("source training spec does not declare its fitted-state population")
    folds = cv.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("source training spec does not declare any folds")
    fold_ids = tuple(int(fold["fold"]) for fold in folds)
    config_name = spec.get("config_name")
    if not isinstance(config_name, str) or not config_name:
        raise ValueError("source training spec has no fitted-state config name")
    model_root = source.root / "run_log" / "training" / source.hash / "models"
    family = str(spec["family"])
    if family == "deep_learning":
        try:
            checkpoints = tuple(int(item["value"]) for item in schedule)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("deep-learning fitted state requires numeric checkpoints") from exc
        architecture = str(model.get("class"))
        if model.get("implementation") == "darts":
            from case_studies.utils.darts_forecasting import validate_darts_checkpoint_population

            validate_darts_checkpoint_population(
                model_root,
                config_name=config_name,
                fold_ids=fold_ids,
                checkpoints=checkpoints,
                architecture=architecture,
            )
        else:
            from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

            validate_deep_checkpoint_population(
                model_root,
                config_name=config_name,
                fold_ids=fold_ids,
                checkpoints=checkpoints,
                architecture=architecture,
            )
        return
    if family == "tabular_dl":
        manifests = tuple(
            model_root / config_name / f"fold_{fold_id:02d}" / "manifest.json"
            for fold_id in fold_ids
        )
    else:
        manifests = (model_root / "manifest.json",)
    for manifest in manifests:
        _validate_manifest_files(model_root, manifest)


def _clone_prediction_records(
    source_db: sqlite3.Connection,
    target_db: sqlite3.Connection,
    source_hash: str,
    target_hash: str,
    target_training_hash: str,
) -> None:
    prediction = _row(source_db, "prediction_sets", "prediction_hash", source_hash)
    assert prediction is not None
    prediction.update(
        prediction_hash=target_hash,
        training_hash=target_training_hash,
        created_at=_utc_now(),
    )
    _insert_record(target_db, "prediction_sets", prediction)
    for table in ("prediction_coverage", "prediction_metrics"):
        record = _row(source_db, table, "prediction_hash", source_hash)
        if record is not None:
            record["prediction_hash"] = target_hash
            _insert_record(target_db, table, record)
    cursor = source_db.execute(
        "SELECT * FROM fold_metrics WHERE prediction_hash = ?", (source_hash,)
    )
    columns = tuple(column[0] for column in cursor.description)
    for values in cursor.fetchall():
        record = dict(zip(columns, values, strict=True))
        record["prediction_hash"] = target_hash
        _insert_record(target_db, "fold_metrics", record)


def _existing_migration(
    study: Study,
    source_training_hash: str,
    target_training_hash: str,
    target_spec: dict[str, Any],
    migrated_fields: tuple[str, ...],
) -> TrainingIdentityMigration | None:
    target_root = study.storage_root(target_spec["execution_tier"])
    with closing(_open_registry(target_root)) as db:
        record = _row(
            db,
            "training_identity_migrations",
            "target_training_hash",
            target_training_hash,
        )
        target_exists = _row(db, "training_runs", "training_hash", target_training_hash)
    if record is None:
        if target_exists is not None:
            raise ValueError(
                f"target training identity {target_training_hash} already exists without an "
                "equivalence record"
            )
        return None
    if (
        record["source_training_hash"] != source_training_hash
        or json.loads(record["target_spec_json"]) != target_spec
    ):
        raise ValueError(f"target training identity {target_training_hash} has another migration")
    proof = json.loads(record["proof_json"])
    if proof.get("migrated_fields") != list(migrated_fields):
        raise ValueError(f"target training identity {target_training_hash} has another proof scope")
    prediction_map = json.loads(record["prediction_map_json"])
    from case_studies.research.results import PredictionResult, Result, TrainingResult

    training = Result.open(study, target_training_hash, include_preview=True)
    if not isinstance(training, TrainingResult) or not training.complete:
        raise ValueError(f"recorded target training identity {target_training_hash} is incomplete")
    for prediction_hash in prediction_map.values():
        prediction = Result.open(study, prediction_hash, include_preview=True)
        if not isinstance(prediction, PredictionResult) or not prediction.complete:
            raise ValueError(f"recorded target prediction {prediction_hash} is incomplete")
    return TrainingIdentityMigration(
        source_training_hash,
        target_training_hash,
        prediction_map,
        migrated_fields,
        False,
    )


def migrate_equivalent_training_identity(
    study: Study,
    source_training_hash: str,
    target_spec: dict[str, Any],
    *,
    migrated_fields: tuple[str, ...] = ("computation.source_identity",),
) -> TrainingIdentityMigration:
    """在不重新拟合的前提下，物化已有证据证明等价的训练身份。

    **仅处理训练记录；因果记录没有迁移路径，必须重新拟合。** 因果运行由
    ``register_causal_run`` 登记到 ``causal_runs``，其身份会使用 ``CAUSAL_RUNNER_VERSION``；
    因此声明版本递增时，每个案例研究中的因果身份都会像训练身份一样改变，而本函数不处理
    因果记录。为其扩展支持并非简单扩大参数类型：本函数依赖 ``TrainingResult``、预测映射，
    以及以源训练哈希和目标训练哈希为键的 ``training_identity_migrations`` 证明记录；因果
    运行的迁移则需要独立迁移记录、独立的身份规范化逻辑，以及对应因果运行的
    ``_validate_fitted_state`` 实现。

    在此明确说明，是因为维护者会根据本函数估算重跑成本。若只看到“有迁移脚本”，就认为
    版本递增代价很低，那么估算会漏掉所有因果部分的完整重拟合成本；等给出估算后才发现，
    就为时已晚。
    """
    from case_studies.research.results import PredictionResult, Result, TrainingResult

    study.require_writable()
    if target_spec.get("identity_version") not in SUPPORTED_IDENTITY_VERSIONS:
        raise ValueError("target spec must use a supported identity version")
    if not migrated_fields or not set(migrated_fields) <= _MIGRATABLE_FIELDS:
        raise ValueError(f"unsupported migrated fields: {sorted(set(migrated_fields))}")
    target_training_hash = training_hash_from_spec(target_spec)
    if target_training_hash == source_training_hash:
        raise ValueError("source and target already have the same training identity")

    source = Result.open(study, source_training_hash, include_preview=True)
    if not isinstance(source, TrainingResult) or not source.complete:
        raise ValueError(f"source {source_training_hash} is not a complete training result")
    source_spec = source.spec()
    if source_spec.get("config_name") != target_spec.get("config_name"):
        raise ValueError("training artifact config_name differs between source and target")
    source_identity = _normalized_training_identity(source_spec)
    target_identity = _normalized_training_identity(target_spec)
    for path in migrated_fields:
        _remove_path(source_identity, path)
        _remove_path(target_identity, path)
    difference = _first_difference(source_identity, target_identity)
    if difference:
        raise ValueError(f"training computations differ at {difference}")

    existing = _existing_migration(
        study,
        source_training_hash,
        target_training_hash,
        target_spec,
        migrated_fields,
    )
    if existing is not None:
        return existing

    _validate_fitted_state(source, source_spec)
    source_training_dir = _training_dir(source.root, source_training_hash)
    source_manifest = _artifact_manifest(source_training_dir)
    with closing(sqlite3.connect(source.root / "run_log" / "registry.db")) as source_db:
        source_db.row_factory = sqlite3.Row
        training_record = _row(source_db, "training_runs", "training_hash", source_training_hash)
        assert training_record is not None
        prediction_rows = source_db.execute(
            "SELECT prediction_hash, checkpoint_value, checkpoint_kind, split "
            "FROM prediction_sets WHERE training_hash = ? ORDER BY prediction_hash",
            (source_training_hash,),
        ).fetchall()
        if not prediction_rows:
            raise ValueError(f"source {source_training_hash} has no prediction results")
        prediction_map: dict[str, str] = {}
        prediction_manifests: dict[str, dict[str, str]] = {}
        for prediction_row in prediction_rows:
            source_prediction_hash = str(prediction_row[0])
            prediction = Result.open(study, source_prediction_hash, include_preview=True)
            if not isinstance(prediction, PredictionResult) or not prediction.complete:
                raise ValueError(f"source prediction {source_prediction_hash} is incomplete")
            target_prediction_hash = prediction_hash_from_parts(
                target_training_hash,
                prediction_row[1],
                prediction_row[3],
                checkpoint_kind=prediction_row[2],
                identity_version=target_spec["identity_version"],
            )
            if target_prediction_hash in prediction_map.values():
                raise ValueError("source predictions collapse to one target identity")
            prediction_map[source_prediction_hash] = target_prediction_hash
            prediction_manifests[source_prediction_hash] = _artifact_manifest(
                _prediction_dir(prediction.root, source_prediction_hash)
            )

        target_root = study.storage_root(target_spec["execution_tier"])
        target_training_dir = _training_dir(target_root, target_training_hash)
        target_prediction_dirs = {
            source_hash: _prediction_dir(target_root, target_hash)
            for source_hash, target_hash in prediction_map.items()
        }
        collisions = [
            path
            for path in (target_training_dir, *target_prediction_dirs.values())
            if path.exists()
        ]
        if collisions:
            raise ValueError(f"target artifact paths already exist: {collisions}")
        with closing(_open_registry(target_root)) as target_db:
            if any(
                _row(target_db, "prediction_sets", "prediction_hash", target_hash) is not None
                for target_hash in prediction_map.values()
            ):
                raise ValueError("a target prediction identity already exists")

        token = uuid.uuid4().hex
        staged_training = target_training_dir.with_name(f".{target_training_hash}.{token}.tmp")
        staged_predictions = {
            source_hash: target_dir.with_name(f".{target_dir.name}.{token}.tmp")
            for source_hash, target_dir in target_prediction_dirs.items()
        }
        finalized: list[Path] = []
        try:
            shutil.copytree(source_training_dir, staged_training)
            _save_json(staged_training / "spec.json", target_spec)
            for source_hash, staged in staged_predictions.items():
                shutil.copytree(_prediction_dir(source.root, source_hash), staged)
            staged_source_manifest = dict(source_manifest)
            staged_source_manifest.pop("spec.json", None)
            staged_target_manifest = _artifact_manifest(staged_training)
            staged_target_manifest.pop("spec.json", None)
            if staged_target_manifest != staged_source_manifest:
                raise RuntimeError("staged training artifacts differ from the proven source")
            for source_hash, staged in staged_predictions.items():
                if _artifact_manifest(staged) != prediction_manifests[source_hash]:
                    raise RuntimeError(
                        f"staged prediction artifacts differ from source {source_hash}"
                    )
            target_training_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_training, target_training_dir)
            finalized.append(target_training_dir)
            for source_hash, target_dir in target_prediction_dirs.items():
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_predictions[source_hash], target_dir)
                finalized.append(target_dir)

            with closing(_open_registry(target_root)) as target_db:
                target_db.execute("BEGIN IMMEDIATE")
                for table in (
                    "training_runs",
                    "prediction_sets",
                    "prediction_coverage",
                    "prediction_metrics",
                    "fold_metrics",
                ):
                    _reconcile_table_schema(source_db, target_db, table)
                if (
                    _row(target_db, "training_runs", "training_hash", target_training_hash)
                    is not None
                ):
                    raise ValueError(f"target training identity {target_training_hash} appeared")
                migrated_training = dict(training_record)
                migrated_training.update(
                    training_hash=target_training_hash,
                    family=target_spec["family"],
                    label=target_spec["label"],
                    config_name=target_spec.get("config_name"),
                    spec_json=canonical_json(target_spec),
                    created_at=_utc_now(),
                    git_commit=_git_hash(),
                    entry_point=f"identity-migration:{source_training_hash}",
                    identity_version=target_spec["identity_version"],
                    execution_tier=target_spec["execution_tier"],
                )
                _insert_record(target_db, "training_runs", migrated_training)
                for source_hash, target_hash in prediction_map.items():
                    _clone_prediction_records(
                        source_db,
                        target_db,
                        source_hash,
                        target_hash,
                        target_training_hash,
                    )
                proof = {
                    "migrated_fields": list(migrated_fields),
                    "source_artifacts": source_manifest,
                    "source_identity": project_training_identity(source_spec),
                    "source_predictions": prediction_manifests,
                    "target_identity": project_training_identity(target_spec),
                }
                _insert_record(
                    target_db,
                    "training_identity_migrations",
                    {
                        "target_training_hash": target_training_hash,
                        "source_training_hash": source_training_hash,
                        "target_spec_json": canonical_json(target_spec),
                        "prediction_map_json": canonical_json(prediction_map),
                        "proof_json": canonical_json(proof),
                        "created_at": _utc_now(),
                    },
                )
                target_db.commit()
        except Exception:
            for path in reversed(finalized):
                shutil.rmtree(path, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(staged_training, ignore_errors=True)
            for staged in staged_predictions.values():
                shutil.rmtree(staged, ignore_errors=True)

    return TrainingIdentityMigration(
        source_training_hash,
        target_training_hash,
        prediction_map,
        migrated_fields,
        True,
    )


def _referencing_tables(
    db: sqlite3.Connection, parent: str, parent_key: str
) -> list[tuple[str, str]]:
    """查找 schema 中每个引用 ``parent(parent_key)`` 的 (table, column)。

    直接读取 ``PRAGMA foreign_key_list``，而非手动列举表项，这样以后新增的 schema 表无需
    有人记得在此补充，也会自动覆盖。此函数就是为修复手动维护清单导致的问题而建：
    `cohort_metrics.leader_hash` 引用了 `backtest_runs`，却未列在清单中；启用外键后，
    缺少该表会使原本静默遗留的孤儿记录变成 IntegrityError，并中止删除。
    """
    found: list[tuple[str, str]] = []
    tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for table in tables:
        if table == parent:
            continue
        for fk in db.execute(f"PRAGMA foreign_key_list({table})"):
            # (id, seq, table, from, to, on_update, on_delete, match)
            if fk[2] == parent and (fk[4] or parent_key) == parent_key:
                found.append((table, fk[3]))
    return found


# schema 文档中声明了、但并未定义为外键的引用，`PRAGMA foreign_key_list` 无法找到。
# 此处逐一列出，并说明为何没有设置外键。
#
# `backtest_paired_metrics.benchmark_hash` 经常保存合成基准，而不是注册过的基准；策略比较所用
# 的等权总体并不是 backtest_runs 中的一行，因此若添加外键，会拒绝常见情况。其旁边的
# `challenger_hash` 则有对应外键。
#
# `holdout_evaluations` 和 `holdout_staging` 以研究锁为键，其中三个哈希列记录该锁解析出的
# 身份，而非指向其他表。
#
# pragma 查询与此清单互为补充，不能彼此取代：pragma 可发现之后新增且声明了外键的表；此处
# 则列出有意未定义外键的引用。`test_delete_prediction_generation` 会将两者与
# `REGISTRY_SCHEMA_SQL` 固定比较，确保新加入的非强制引用会导致检查失败，而不是被静默漏掉。
_UNENFORCED_BACKTEST_REFERENCES = (("backtest_paired_metrics", "benchmark_hash"),)
# 每张旧表各列一个条目，并以预测哈希作为删除键。这两行都标识完整代际，即训练、预测和回测哈希
# 的组合；若再列出回测哈希列，就会重复删除同一行，两个条目还会互相掩盖问题：其中一个拼错了，
# 另一个仍能删除该行，测试依旧通过。无法被测试发现错误的声明并非安全网。
_UNENFORCED_PREDICTION_REFERENCES = (
    ("holdout_evaluations", "holdout_prediction_hash"),
    ("holdout_staging", "holdout_prediction_hash"),
)
# 供 `delete_backtest` 使用，通过回测定位同样两行。预测集保留而回测删除时，相关记录也应删除，避免引用不存在的回测。`delete_prediction_generation` 则按上文原因通过预测列级联。
_UNENFORCED_GENERATION_BACKTEST_REFERENCES = (
    ("holdout_evaluations", "holdout_backtest_hash"),
    ("holdout_staging", "holdout_backtest_hash"),
)


def _existing(db: sqlite3.Connection, refs: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return [(table, column) for table, column in refs if table in tables]


def _delete_backtest_rows(
    db: sqlite3.Connection, backtest_hashes: list[str], counts: dict[str, int]
) -> None:
    """先删每个回测的引用行，再删 ``backtest_runs`` 行，并累计到 ``counts``。"""
    backtest_refs = _referencing_tables(db, "backtest_runs", "backtest_hash") + _existing(
        db, _UNENFORCED_BACKTEST_REFERENCES
    )
    for backtest_hash in backtest_hashes:
        for table, column in backtest_refs:
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (backtest_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        cur = db.execute("DELETE FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,))
        counts["backtest_runs"] = counts.get("backtest_runs", 0) + cur.rowcount


def delete_backtest(db_path: Path, backtest_hash: str) -> dict[str, int]:
    """删除一个回测、所有引用行及其工件目录。

    与 `delete_prediction_generation` 使用同样的模式驱动级联，但保留预测集，用于同一留出预测上的另一策略替代旧回测。返回各表删除行数。"""
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(str(db_path))) as db:
        db.execute("PRAGMA foreign_keys = ON")
        _delete_backtest_rows(db, [backtest_hash], counts)
        for table, column in _existing(db, _UNENFORCED_GENERATION_BACKTEST_REFERENCES):
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (backtest_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        db.commit()
    directory = db_path.parent / "backtest" / backtest_hash
    if directory.is_dir():
        shutil.rmtree(directory)
    return {table: n for table, n in counts.items() if n}


def delete_prediction_generation(db_path: Path, prediction_hash: str) -> dict[str, int]:
    """删除一个预测集、基于该预测集的全部回测，以及引用两者中任一项的所有记录。

    返回每张表删除的行数，使调用方可以报告实际删除内容，而非只声称删除成功。

    子表从 schema 中推导，而不是手动列举。删除两条父表记录却留下子表记录，比保留整代数据
    更糟：父记录已不存在，因此没有提示说明存在孤儿记录；但从子表侧进行连接查询仍会找到这些记录。

    此连接已启用外键。SQLite 默认在每个连接中关闭外键，因此 schema 中的 REFERENCES 子句
    默认不会强制约束；若漏掉子表，删除会静默成功而不抛错——最初版本正是如此发布的。
    """
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(str(db_path))) as db:
        db.execute("PRAGMA foreign_keys = ON")
        backtests = [
            row[0]
            for row in db.execute(
                "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
                (prediction_hash,),
            )
        ]
        _delete_backtest_rows(db, backtests, counts)
        prediction_refs = _referencing_tables(db, "prediction_sets", "prediction_hash") + _existing(
            db, _UNENFORCED_PREDICTION_REFERENCES
        )
        for table, column in prediction_refs:
            cur = db.execute(f"DELETE FROM {table} WHERE {column} = ?", (prediction_hash,))
            counts[table] = counts.get(table, 0) + cur.rowcount
        cur = db.execute(
            "DELETE FROM prediction_sets WHERE prediction_hash = ?", (prediction_hash,)
        )
        counts["prediction_sets"] = cur.rowcount
        db.commit()

    run_log = db_path.parent
    for directory in [run_log / "predictions" / prediction_hash] + [
        run_log / "backtest" / backtest_hash for backtest_hash in backtests
    ]:
        if directory.is_dir():
            shutil.rmtree(directory)

    return {table: n for table, n in counts.items() if n}


def find_semantic_backtest_duplicates(db_path: Path) -> list[DuplicateBacktest]:
    """查找仅因规格默认值的规范化形式不同、身份语义相同的记录。"""
    with closing(sqlite3.connect(str(db_path))) as db:
        rows = db.execute(
            "SELECT backtest_hash, prediction_hash, stage, spec_json FROM backtest_runs"
        ).fetchall()

    groups: dict[tuple[str, str | None, str], list[str]] = {}
    for stored_hash, prediction_hash, stage, spec_json in rows:
        if not spec_json:
            continue
        spec = json.loads(spec_json)
        semantic_hash = backtest_hash_from_parts(prediction_hash, spec)
        groups.setdefault((prediction_hash, stage, semantic_hash), []).append(stored_hash)

    duplicates = []
    for (_prediction_hash, _stage, semantic_hash), hashes in groups.items():
        if len(hashes) < 2:
            continue
        ordered = sorted(hashes)
        # 保留当前代码仍能寻址的记录。一个分组会为规格曾使用过的每种写法各保存一行，而其中只有
        # 一行对应 ``backtest_hash_from_parts`` 当前返回的地址：若删掉该行，下一次扫描在计算出的
        # 地址上就找不到记录，于是会重新运行并再次登记配置；留下的记录则位于无人查询的地址上。
        # 此处十六进制字符串的顺序本身没有含义；它只用于这样一种分组的平局决胜：没有任何存储哈希
        # 是当前哈希的情况，而每个已经变更两次写法的分组都属于这种情况。
        keep = semantic_hash if semantic_hash in hashes else ordered[0]
        duplicates.append(DuplicateBacktest(keep, tuple(h for h in ordered if h != keep)))
    return sorted(duplicates, key=lambda item: item.keep_hash)


def deduplicate_semantic_backtests(
    db_path: Path, *, apply: bool = False
) -> list[DuplicateBacktest]:
    """移除未被引用的语义重复项；除非 ``apply`` 为 true，否则只进行试运行。"""
    duplicates = find_semantic_backtest_duplicates(db_path)
    if not apply or not duplicates:
        return duplicates

    drops = [item for group in duplicates for item in group.drop_hashes]
    with closing(sqlite3.connect(str(db_path))) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        placeholders = ",".join("?" for _ in drops)
        references = {
            "backtest_paired_metrics.challenger_hash": db.execute(
                f"SELECT challenger_hash FROM backtest_paired_metrics WHERE challenger_hash IN ({placeholders})",
                drops,
            ).fetchall(),
            "backtest_paired_metrics.benchmark_hash": db.execute(
                f"SELECT benchmark_hash FROM backtest_paired_metrics WHERE benchmark_hash IN ({placeholders})",
                drops,
            ).fetchall(),
            "cohort_metrics.leader_hash": db.execute(
                f"SELECT leader_hash FROM cohort_metrics WHERE leader_hash IN ({placeholders})",
                drops,
            ).fetchall(),
        }
        live_refs = {name: rows for name, rows in references.items() if rows}
        if live_refs:
            raise RuntimeError(f"Refusing to delete referenced backtests: {live_refs}")

        db.execute(
            f"DELETE FROM backtest_fold_metrics WHERE backtest_hash IN ({placeholders})", drops
        )
        db.execute(f"DELETE FROM backtest_metrics WHERE backtest_hash IN ({placeholders})", drops)
        db.execute(f"DELETE FROM backtest_runs WHERE backtest_hash IN ({placeholders})", drops)
    return duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    groups = deduplicate_semantic_backtests(args.registry, apply=args.apply)
    mode = "applied" if args.apply else "dry-run"
    print(f"{mode}: {sum(len(group.drop_hashes) for group in groups)} duplicate rows")
    for group in groups:
        print(f"keep={group.keep_hash} drop={','.join(group.drop_hashes)}")


if __name__ == "__main__":
    main()
