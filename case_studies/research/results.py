from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.registry import register_prediction_set, register_training_run
from case_studies.utils.registry.specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
)

from .contracts import ExecutionTier

# 制品摘要校验会从磁盘读取制品，而 `complete` 会在整个总体的循环中调用——CandidateSet.members 和 OfficialPopulation 都会
# 重新检查每个成员；由于 members 是属性，若不缓存校验结果，每次访问都会为每个成员重读两个 parquet 文件。已发布制品不可变，
# 缓存键包含文件大小和纳秒级修改时间，因此文件被替换时会跳过缓存。
_VERIFIED_ARTIFACT_DIGESTS: dict[tuple[str, int, int], str] = {}


def _verified_digest(path: Path, load, digest_fn=None) -> str:
    from case_studies.utils.artifact_digest import value_digest

    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    digest = _VERIFIED_ARTIFACT_DIGESTS.get(key)
    if digest is None:
        digest = (digest_fn or value_digest)(load())
        _VERIFIED_ARTIFACT_DIGESTS[key] = digest
    return digest


if TYPE_CHECKING:
    from .workspace import Study


def _record(db: sqlite3.Connection, query: str, params: tuple) -> dict[str, Any] | None:
    cursor = db.execute(query, params)
    row = cursor.fetchone()
    if row is None:
        return None
    return dict(zip((column[0] for column in cursor.description), row, strict=True))


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def _training_identity_projection(db: sqlite3.Connection, alias: str = "") -> str:
    columns = _columns(db, "training_runs")
    prefix = f"{alias}." if alias else ""
    identity = (
        f"{prefix}identity_version AS identity_version"
        if "identity_version" in columns
        else "NULL AS identity_version"
    )
    tier = (
        f"{prefix}execution_tier AS execution_tier"
        if "execution_tier" in columns
        else "NULL AS execution_tier"
    )
    return f"{identity}, {tier}"


def _stored_source(
    db: sqlite3.Connection,
    result_hash: str,
    result_kind: str,
    default: str,
) -> tuple[str, Path | None]:
    tables = {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    if "overlay_references" not in tables:
        return default, None
    row = db.execute(
        "SELECT source_root FROM overlay_references WHERE result_hash = ? AND result_kind = ?",
        (result_hash, result_kind),
    ).fetchone()
    return ("released", Path(row[0]).resolve()) if row is not None else (default, None)


# 这是 :meth:`Result.protocol` 中允许随收益期限改变的字段。其余字段——`split` 和 `execution_tier`——在任何待比较的结果集合中
# 都必须一致；候选集会拒绝不一致的成员。此列表属于 `protocol` 返回内容的定义，而非某个案例研究，因此与其放在一起；
# 要跨期限比较的案例研究应将这些字段声明为 `comparable_fields`，而不是各自维护一份副本。
HORIZON_DEPENDENT_PROTOCOL_FIELDS: tuple[str, ...] = (
    "cv",
    "feature_artifacts",
    "label_artifact",
)


@dataclass(frozen=True)
class Result:
    study: Study
    hash: str
    kind: str
    execution_tier: str
    identity_version: int | None
    origin: str = "workspace"
    source_root: Path | None = None

    @classmethod
    def open(
        cls,
        study: Study,
        result_hash: str,
        *,
        include_preview: bool = False,
    ) -> Result:
        roots = []
        if not study.read_only:
            roots.append((study.root, ExecutionTier.CANONICAL.value, "workspace"))
        roots.append((study.release_case_root, ExecutionTier.CANONICAL.value, "released"))
        if include_preview and not study.read_only and study.output_root is not None:
            roots.append(
                (
                    study.output_root / ".preview" / study.case_study,
                    ExecutionTier.PREVIEW.value,
                    "workspace",
                )
            )
        for root, namespace, origin in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with closing(sqlite3.connect(db_path)) as db:
                tables = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if "training_runs" not in tables:
                    continue
                identity_projection = _training_identity_projection(db)
                training = _record(
                    db,
                    f"SELECT {identity_projection} FROM training_runs WHERE training_hash = ?",
                    (result_hash,),
                )
                if training is not None:
                    tier = training["execution_tier"] or namespace
                    result_origin, source_root = _stored_source(db, result_hash, "training", origin)
                    return TrainingResult(
                        study,
                        result_hash,
                        "training",
                        tier,
                        training["identity_version"],
                        result_origin,
                        source_root,
                    )
                prediction = None
                if "prediction_sets" in tables:
                    identity_projection = _training_identity_projection(db, "t")
                    prediction = _record(
                        db,
                        f"""
                        SELECT {identity_projection}
                        FROM prediction_sets p
                        JOIN training_runs t ON t.training_hash = p.training_hash
                        WHERE p.prediction_hash = ?
                        """,
                        (result_hash,),
                    )
                if prediction is not None:
                    tier = prediction["execution_tier"] or namespace
                    result_origin, source_root = _stored_source(
                        db, result_hash, "prediction", origin
                    )
                    return PredictionResult(
                        study,
                        result_hash,
                        "prediction",
                        tier,
                        prediction["identity_version"],
                        result_origin,
                        source_root,
                    )
                backtest = None
                if {"prediction_sets", "backtest_runs"} <= tables:
                    identity_projection = _training_identity_projection(db, "t")
                    backtest = _record(
                        db,
                        f"""
                        SELECT {identity_projection}
                        FROM backtest_runs b
                        JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
                        JOIN training_runs t ON t.training_hash = p.training_hash
                        WHERE b.backtest_hash = ?
                        """,
                        (result_hash,),
                    )
                if backtest is not None:
                    tier = backtest["execution_tier"] or namespace
                    return BacktestResult(
                        study,
                        result_hash,
                        "backtest",
                        tier,
                        backtest["identity_version"],
                        origin,
                    )
        # 因果哈希对应同一注册表文件中的真实行；若将其报告为“未知”，就会让读者去寻找其实就在那里的运行记录。
        # `Result` 表示训练、预测和回测；因果运行由 `register_causal_run` 登记到 `causal_runs`，并通过
        # `case_studies.research.causal.CausalResult` 读取。它使用单独的模型，因为因果身份没有可关联的训练哈希。
        # 只在最终返回时检查，因此已找到的路径无需额外开销。
        for root, _namespace, _origin in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with closing(sqlite3.connect(db_path)) as db:
                has_table = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'causal_runs'"
                ).fetchone()
                if has_table is None:
                    continue
                row = db.execute(
                    "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (result_hash,)
                ).fetchone()
            if row is not None:
                raise KeyError(
                    f"{result_hash!r} is a causal run in {db_path}, which Result does not "
                    "model. Read it with case_studies.research.causal.CausalResult.open("
                    "study, causal_hash), and note that migrate_equivalent_training_identity "
                    "does not reach causal rows - a causal re-run refits rather than migrates."
                )
        raise KeyError(f"Unknown result hash {result_hash!r}")

    @property
    def root(self) -> Path:
        if self.source_root is not None:
            return self.source_root
        if self.origin == "released":
            return self.study.release_case_root
        return self.study.storage_root(self.execution_tier)

    @property
    def complete(self) -> bool:
        """判断此结果是否完整：注册表行、规格和制品信息均一致。

        这是唯一的完整性判断条件。`completeness` 会回答同一问题并指出未通过的原因，便于调用方报告哪个成员出错以及出错方式。
        每个子类都重写 `completeness`，而不是此属性。
        """
        return self.completeness() is None

    def completeness(self) -> str | None:
        """完整时返回 None，否则用一行说明缺少或不一致的内容。"""
        return f"{self.kind} {self.hash} has no completeness rule"

    def registry_record(self) -> dict[str, Any]:
        table, key = {
            "training": ("training_runs", "training_hash"),
            "prediction": ("prediction_sets", "prediction_hash"),
            "backtest": ("backtest_runs", "backtest_hash"),
        }[self.kind]
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            record = _record(db, f"SELECT * FROM {table} WHERE {key} = ?", (self.hash,))
        assert record is not None
        return record

    def spec(self) -> dict[str, Any]:
        record = self.registry_record()
        if self.kind == "prediction":
            return {
                "training_hash": record["training_hash"],
                "checkpoint_kind": record["checkpoint_kind"],
                "checkpoint_value": record["checkpoint_value"],
                "split": record["split"],
            }
        return json.loads(record.get("spec_json") or "{}")

    def artifacts(self) -> tuple[Path, ...]:
        directory = (
            self.root
            / "run_log"
            / {
                "training": "training",
                "prediction": "predictions",
                "backtest": "backtest",
            }[self.kind]
            / self.hash
        )
        if not directory.exists():
            return ()
        return tuple(sorted(path for path in directory.rglob("*") if path.is_file()))

    def lineage(self) -> dict[str, Any]:
        if self.kind == "training":
            return {"training_hash": self.hash, "training_spec": self.spec()}
        record = self.registry_record()
        if self.kind == "prediction":
            training = Result.open(
                self.study,
                record["training_hash"],
                include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
            )
            return {
                "training_hash": training.hash,
                "training_spec": training.spec(),
                "prediction_hash": self.hash,
            }
        prediction = Result.open(
            self.study,
            record["prediction_hash"],
            include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
        )
        return {
            **prediction.lineage(),
            "backtest_hash": self.hash,
            "strategy_spec": self.spec(),
        }

    def protocol(self) -> dict[str, Any]:
        lineage = self.lineage()
        training = lineage["training_spec"]
        computation = training.get("computation", training)
        split = None
        if self.kind == "prediction":
            split = self.registry_record()["split"]
        elif self.kind == "backtest":
            prediction = Result.open(
                self.study,
                self.registry_record()["prediction_hash"],
                include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
            )
            split = prediction.registry_record()["split"]
        return {
            "label_artifact": computation.get("label_artifact"),
            "feature_artifacts": computation.get("feature_artifacts"),
            "cv": computation.get("cv"),
            "split": split,
            "execution_tier": self.execution_tier,
        }


def normalized_feature_artifacts(value: Any) -> Any:
    """将 `computation.feature_artifacts` 规范为其所指输入的集合，无论原始结构如何。

    七个生成方会写入此字段，其中六个写入 `mds.input_lineage["artifacts"]`——
    `{role: {"sha256": <hex>, "size": <int>}}`——而 latent 适配器写入 `case.input_data_spec["files"]`，
    其形式为 `{"role": ..., "sha256": "sha256:<hex>"}` 列表。两者表达的是同一件事，只是写法不同。
    2026-09-07 在 `etfs` 上测量一个 latent 运行和一个 `fwd_ret_21d` 线性运行：二者包含相同的三个角色——
    financial、label、model_based——并携带相同的三个 sha256 值；区别只在于一种带前缀但不含文件大小，另一种含文件大小但不带前缀。

    因此，一个同时包含这两个模型族的候选集会因为 `feature_artifacts` 拒绝两个基于相同文件拟合的成员；唯一绕过方法是将该字段声明为可比较，
    但这样也会关闭对本可正常比较的成员所进行的检查。

    比较要回答的是两个成员是否基于相同输入拟合。这取决于文件内容，而不是生成方如何序列化答案，因此统一比较
    `{role: <content hash>}`。删除 `size` 字段，因为文件大小由内容决定，sha256 已提供完整信息。

    未识别的结构会原样返回，因此陌生格式仍进行精确比较，而不会悄悄与所有内容都判为相同。
    """
    if isinstance(value, dict) and all(isinstance(item, dict) for item in value.values()):
        return {
            str(role): _content_hash(record.get("sha256")) for role, record in sorted(value.items())
        }
    if isinstance(value, list) and all(
        isinstance(item, dict) and "role" in item and "sha256" in item for item in value
    ):
        return {str(item["role"]): _content_hash(item["sha256"]) for item in value}
    return value


def _content_hash(value: Any) -> Any:
    """返回不带前缀的 sha256 摘要，接受带或不带 `sha256:` 前缀的输入。"""
    if isinstance(value, str) and value.startswith("sha256:"):
        return value[len("sha256:") :]
    return value


@dataclass(frozen=True)
class TrainingResult(Result):
    def fitted_states(self) -> list[Any]:
        """按折顺序返回此运行保存的拟合状态。

        运行会保存模型族在不重新拟合的情况下复现预测所需的信息；其结构由模型族自行定义：线性运行器会保存包含 `model`、
        `preprocessor` 和 `feature_names` 的映射。此处原样返回这些对象，而不解释其结构，因为请求拟合状态的调用方已经知道
        自己查询的是哪个模型族。这是受支持的读取方式；`run_log/training/<hash>/models/` 下的目录结构属于实现细节，
        Notebook 若自行打开这些文件，就相当于使用注册表尚未核验的信息。
        """
        import joblib

        models = self.root / "run_log" / "training" / self.hash / "models"
        # 按折顺序，而非文件名顺序排列：字典序会把 fold_10 排在 fold_2 之前；`us_equities_panel` 声明了 16 个切分。
        paths = sorted(models.glob("fold_*.joblib"), key=lambda path: int(path.stem.split("_")[1]))
        if not paths:
            raise FileNotFoundError(
                f"training run {self.hash} stored no fitted state under {models}"
            )
        return [joblib.load(path) for path in paths]

    def completeness(self) -> str | None:
        if self.identity_version not in SUPPORTED_IDENTITY_VERSIONS:
            return f"identity_version {self.identity_version} is not supported"
        if not self.spec():
            return "the registry holds no spec for this training run"
        spec_path = self.root / "run_log" / "training" / self.hash / "spec.json"
        try:
            if json.loads(spec_path.read_text()) != self.spec():
                return f"{spec_path} disagrees with the registry spec"
        except (OSError, json.JSONDecodeError):
            return f"{spec_path} is missing or unreadable"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            completed_attempt = (
                db.execute(
                    "SELECT 1 FROM execution_attempts "
                    "WHERE scientific_identity = ? AND status = 'completed' LIMIT 1",
                    (self.hash,),
                ).fetchone()
                if "execution_attempts" in tables
                else None
            )
            prediction_hashes = (
                [
                    row[0]
                    for row in db.execute(
                        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ?",
                        (self.hash,),
                    ).fetchall()
                ]
                if "prediction_sets" in tables
                else []
            )
        if completed_attempt is not None:
            return None
        if any(
            isinstance(
                result := Result.open(
                    self.study,
                    prediction_hash,
                    include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
                ),
                PredictionResult,
            )
            and result.complete
            for prediction_hash in prediction_hashes
        ):
            return None
        return (
            "no completed execution attempt, and none of its "
            f"{len(prediction_hashes)} prediction sets is complete"
        )


@dataclass(frozen=True)
class PredictionResult(Result):
    def coverage(self) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'prediction_coverage'"
            ).fetchone()
            if exists is None:
                return None
            return _record(
                db,
                "SELECT * FROM prediction_coverage WHERE prediction_hash = ?",
                (self.hash,),
            )

    def completeness(self) -> str | None:
        coverage = self.coverage()
        prediction_file = self.root / "run_log" / "predictions" / self.hash / "predictions.parquet"
        if self.identity_version not in SUPPORTED_IDENTITY_VERSIONS:
            return f"identity_version {self.identity_version} is not supported"
        if not coverage:
            return "no prediction_coverage row"
        if coverage["status"] != "complete":
            return f"prediction_coverage.status is {coverage['status']!r}, not 'complete'"
        if not prediction_file.is_file():
            return f"{prediction_file} is missing"
        # artifact_digest 是作为可空列加入已有表的，因此在该列出现之前登记的行会将其设为 NULL，没有可供比较的值。
        # register_prediction_set 会将 NULL 视为“旧记录，需要回填”，而不是冲突；完整性检查必须遵循相同规则，
        # 否则已有注册表中的每个预测都会被报告为不完整，Lifecycle.lock 也会拒绝一项制品齐全的回测。
        # 此后写入的行都会携带摘要，并按该摘要校验。
        recorded_digest = coverage.get("artifact_digest")
        if recorded_digest:
            try:
                # 校验 `register_prediction_set` 记录的同一个摘要：数据框的 `label` 列说明覆盖检查应采用哪项声明，
                # 它不属于内容身份；因此带标签制品与该列出现前写入的无标签制品会得到相同摘要，也都不会被报告为不完整。
                from case_studies.utils.artifact_digest import published_prediction_digest

                # 使用 `pl.read_parquet`，而非 `self.load`：记录的摘要描述的是写入方登记的数据框；`load` 会扩展 `Date` 决策时间列，
                # 使所有模型族呈现统一的数据类型。`value_digest` 会区分 `Date` 和 `Datetime`，因此若通过 `load` 校验，
                # 就会将规范化后的数据框与规范化前计算的摘要比较，并报告这三个模型族写入的每个制品都不匹配。
                if (
                    _verified_digest(
                        prediction_file,
                        partial(pl.read_parquet, prediction_file),
                        published_prediction_digest,
                    )
                    != recorded_digest
                ):
                    return f"{prediction_file} does not match its recorded digest"
            except (OSError, ValueError, pl.exceptions.PolarsError):
                return f"{prediction_file} could not be read to verify its digest"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            headline = db.execute(
                "SELECT 1 FROM prediction_metrics WHERE prediction_hash = ?", (self.hash,)
            ).fetchone()
            fold_count = db.execute(
                "SELECT COUNT(*) FROM fold_metrics WHERE prediction_hash = ?", (self.hash,)
            ).fetchone()[0]
        if headline is None:
            return "no prediction_metrics row"
        if fold_count != coverage["n_folds_expected"]:
            return (
                f"{fold_count} fold_metrics rows against "
                f"{coverage['n_folds_expected']} folds expected"
            )
        return None

    def load(self):
        """读取此预测集的制品，并为所有模型族统一决策时间的数据类型。

        除时间戳列外，返回的 Parquet 内容保持原样。gbm、linear 和 tabular_dl 的时间戳列类型是 `Date`，而 deep_learning 和
        latent_factors 使用 `Datetime(us, 'UTC')`——二者表示相同的决策时间，且每个带时区的值都在午夜；若直接按
        (timestamp, symbol) 连接两类数据，结果将为空。此处通过 `_timestamps_as_utc` 扩展为带时区的类型，而不缩窄类型，
        因为缩窄会在日内案例研究中悄悄丢弃具体时刻。此操作只读：扩展会改变 `value_digest`，因此制品及其所有已登记摘要均保持不变；
        `normalize_prediction_columns` 无论如何都会生成相同的引擎数据框（已于 2026-09-14 在一个包含 710 万行的 gbm 制品上验证）。
        """
        import polars as pl

        from case_studies.utils.registry.store import _timestamps_as_utc

        path = self.root / "run_log" / "predictions" / self.hash / "predictions.parquet"
        return _timestamps_as_utc(pl.read_parquet(path), widen_dates=True)

    def folds(self):
        """返回此预测集登记的逐折指标。

        汇总指标 `ic_mean` 是这些值的平均，因此若 Notebook 要根据各折的离散程度进行论证——符号变化频率、各折与自身均值的偏离程度，
        或横截面是否随窗口滚动而收窄——就需要平均值所基于的各行。重新读取这些值，可使相关论证能够由已发布制品核验，
        而不必依赖后来运行从缓存复用结果时无法重现的旧拟合输出。
        """
        import polars as pl

        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            rows = db.execute(
                "SELECT fold_id, ic, ic_std, n_entities FROM fold_metrics "
                "WHERE prediction_hash = ? ORDER BY fold_id",
                (self.hash,),
            ).fetchall()
        return pl.DataFrame(rows, schema=["fold_id", "ic", "ic_std", "n_entities"], orient="row")


@dataclass(frozen=True)
class BacktestResult(Result):
    def completeness(self) -> str | None:
        record = self.registry_record()
        spec_path = self.root / "run_log" / "backtest" / self.hash / "spec.json"
        try:
            stored_spec = json.loads(spec_path.read_text())
        except (OSError, json.JSONDecodeError):
            return f"{spec_path} is missing or unreadable"
        stored_spec.pop("_runtime_backtest_config", None)
        if stored_spec != self.spec():
            return f"{spec_path} disagrees with the registry spec"
        prediction = Result.open(
            self.study,
            record["prediction_hash"],
            include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
        )
        if not isinstance(prediction, PredictionResult):
            return f"prediction {record['prediction_hash']} is not a registered prediction set"
        prediction_reason = prediction.completeness()
        if prediction_reason is not None:
            return f"its prediction {prediction.hash} is partial: {prediction_reason}"
        returns = self.root / "run_log" / "backtest" / self.hash / "daily_returns.parquet"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            metrics = db.execute(
                "SELECT 1 FROM backtest_metrics WHERE backtest_hash = ?", (self.hash,)
            ).fetchone()
        # 与 prediction_coverage.artifact_digest 一样，在 artifact_digests_json 列出现之前写入的每一行 backtest_runs 都会是 NULL。
        # 应将其视为“没有记录摘要可供校验”，退回到检查收益文件是否存在，而不是报告所有已有回测都不完整。
        recorded_digests = record.get("artifact_digests_json")
        if not recorded_digests:
            if metrics is None:
                return "no backtest_metrics row"
            if not returns.is_file():
                return f"{returns} is missing"
            return None
        try:
            artifact_digests = json.loads(recorded_digests)
        except (json.JSONDecodeError, TypeError):
            return "backtest_runs.artifact_digests_json is not readable JSON"
        if not isinstance(artifact_digests, dict):
            return "backtest_runs.artifact_digests_json is not an object"
        if "daily_returns.parquet" not in artifact_digests:
            return "backtest_runs.artifact_digests_json records no daily_returns.parquet"
        for filename, expected_digest in artifact_digests.items():
            path = returns.parent / filename
            try:
                if not path.is_file():
                    return f"{path} is missing"
                if _verified_digest(path, partial(pl.read_parquet, path)) != expected_digest:
                    return f"{path} does not match its recorded digest"
            except (OSError, ValueError, pl.exceptions.PolarsError):
                return f"{path} could not be read to verify its digest"
        if metrics is None:
            return "no backtest_metrics row"
        return None


class ResultsCatalog:
    def __init__(self, study: Study) -> None:
        self.study = study

    def register_training(
        self,
        spec: dict[str, Any],
        *,
        execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
        runtime_provenance: dict[str, Any] | None = None,
        started_at: str | None = None,
    ) -> TrainingResult:
        """登记一个训练身份。``started_at`` 记录该任务开始的时间。

        训练运行会在拟合前登记，因为必须先有身份，才能在该身份下写入任何内容；``elapsed_s`` 则稍后由
        :func:`record_training_cost` 填写。在这两个时刻之间——某个 nasdaq 配置的间隔目前已超过七小时——
        该行没有说明拟合是在运行、已结束还是卡住。

        ``started_at`` 补上了这项信息。有了它，``elapsed_s`` 仍为 NULL 的行也能读懂：根据当前时间可以看出该配置已运行多久，
        并与同组配置比较。若没有该字段，事后唯一能恢复的耗时是 ``created_at - started_at``；整个数据集过去就只剩下这种粗略信息。

        与 ``entry_point`` 一样，它是**表字段，不属于 ``spec``**，因此记录该值不会改变任何训练哈希。这里不能修改 ``computation``。
        """
        self.study.require_writable()
        tier = ExecutionTier(execution_tier)
        resolved = dict(spec)
        resolved.setdefault("identity_version", IDENTITY_VERSION)
        resolved.setdefault("execution_tier", tier.value)
        if (
            resolved["identity_version"] not in SUPPORTED_IDENTITY_VERSIONS
            or resolved["execution_tier"] != tier.value
        ):
            raise ValueError(
                "training spec identity version or execution tier conflicts with request"
            )
        if resolved["identity_version"] == IDENTITY_VERSION:
            from .identity import ResolvedSpec

            ResolvedSpec.from_dict(resolved)
        computation = resolved.get("computation", resolved)
        if tier is ExecutionTier.PREVIEW and not computation.get("preview_reductions"):
            raise ValueError("preview training specs must identity-cover every preview reduction")
        if tier is ExecutionTier.CANONICAL and computation.get("preview_reductions"):
            raise ValueError("canonical training specs cannot contain preview reductions")
        case_dir = self.study.activate(tier)
        training_hash = register_training_run(
            self.study.case_study,
            resolved,
            case_dir=case_dir,
            # 这是表字段，不属于 `resolved`，因此记录它不会改变训练哈希。
            # `spec_json.provenance.entry_point` 是另一个字段，记录运行器模块（`case_studies.utils.linear`）；此处记录的是 Notebook。
            #
            # 若 Study 未告知入口，则回退到请求自身的 `notebook_path`。这两处声明的是同一信息：`open_study(entry_point=...)` 会设置表列，
            # `build_requests(notebook=...)` 会设置溯源字段；Notebook 只声明其中一项是常见情况，而非例外：2026-09-12 对调用
            # `run_model_population` 的 53 个 Notebook 进行测量，20 个声明了 `entry_point`，13 个只声明了 `notebook`，
            # 另有 20 个都未声明。若不回退，这 13 个 Notebook 会在行中携带该值，却将表列登记为 NULL。
            # 九个生产注册表共 1160 条训练行中，该列有 785 条为 NULL；只有 nasdaq100_microstructure 和
            # sp500_equity_option_analytics 是干净的，因为它们的所有 Notebook 都声明了 `entry_point`。
            #
            # 迁移方向由 `tests/test_model_registry.py` 中记录的决定确定（2026-08-25）：迁移完成后保留表列，移除
            # `json_extract(runtime_json, '$.notebook_path')` 中的冗余值。因此应由溯源信息填充表列，不能反向处理。
            # 若显式传入 `entry_point`，仍以它为准，因为 Study 被明确告知了它所服务的 Notebook。
            entry_point=self.study.entry_point or (runtime_provenance or {}).get("notebook_path"),
            runtime_provenance=runtime_provenance,
            # 在此处设置默认值，而非要求每个调用点都传入：即使调用方忘记提供，也应留下可读的行；
            # 对所有先登记再拟合的路径而言，“身份登记时间”与“工作开始时间”相差不过几秒。
            started_at=started_at or datetime.now(UTC).isoformat(),
        )
        result = Result.open(
            self.study,
            training_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(result, TrainingResult)
        return result

    def publish_predictions(
        self,
        training: TrainingResult,
        *,
        checkpoint_kind: str,
        checkpoint_value: int | None,
        split: str,
        predictions,
        expected_keys,
        allow_partial: bool = False,
        metrics: dict[str, float | dict] | None = None,
        task_type: str = "regression",
        class_values: list | None = None,
        eval_col: str | None = None,
        label: str | None = None,
    ) -> PredictionResult:
        self.study.require_writable()
        if training.study != self.study or training.kind != "training":
            raise ValueError("training result belongs to another study")
        tier = ExecutionTier(training.execution_tier)
        case_dir = self.study.activate(tier)
        from .cv import EligibilityManifest

        if isinstance(expected_keys, EligibilityManifest):
            expected_keys = expected_keys.eligible_keys
        prediction_hash = register_prediction_set(
            self.study.case_study,
            training.hash,
            checkpoint_kind=checkpoint_kind,
            checkpoint_value=checkpoint_value,
            split=split,
            predictions=predictions,
            expected_keys=expected_keys,
            allow_partial=allow_partial,
            metrics=metrics,
            task_type=task_type,
            class_values=class_values,
            eval_col=eval_col,
            label=label,
            case_dir=case_dir,
        )
        result = Result.open(
            self.study,
            prediction_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(result, PredictionResult)
        return result

    def partial_members(
        self, result_hashes, *, include_preview: bool = False
    ) -> list[tuple[str, str]]:
        """返回 `result_hashes` 中不完整的哈希及各自原因。

        冻结前应使用此检查，而不是依赖 `table()` 返回的 `complete` 列。该列只根据注册表推导：确认身份当前有效、覆盖完整、
        指标行存在、折数匹配以及制品文件存在。`Result.complete` 会检查所有这些条件，并进一步读取磁盘：
        比较 `spec.json` 与注册表规格、核对每个已登记制品摘要与文件；对于回测，还会检查其使用的预测制品。
        因此，`complete` 列是必要条件但不充分；Notebook 即使通过该列检查，数个单元之后 `CandidateSet.create` 仍可能拒绝同一批行。

        此处读取磁盘不会增加额外成本：几步之后冻结操作也会读取相同文件，而 `_VERIFIED_ARTIFACT_DIGESTS` 会缓存每个文件的验证结果。
        这样做的好处是，拒绝会在能够指出相关行的单元中发生。
        """
        partial = []
        for result_hash in result_hashes:
            result = self.open(result_hash, include_preview=include_preview)
            reason = result.completeness()
            if reason is not None:
                partial.append((result_hash, reason))
        return partial

    def open(self, result_hash: str, *, include_preview: bool | None = None) -> Result:
        """在此 study 自身的层级下，从其注册表解析一个哈希。

        `include_preview` 默认采用 study 的 `execution_tier`，而不是固定为 False。每个调用方传入的哈希都来自*当前 study* 的注册表，
        因此若该 study 是 preview，该哈希只存在于 preview 注册表。若固定为 False，所有查询都会只搜索 canonical 和已发布注册表；
        `open_selection_field` 的实时排名会在解析刚排名过的第一个成员时抛出 KeyError。`declare_official_population` 已通过在调用点
        显式传入 True 绕过此问题；将判断放在此处，则覆盖其余三个调用点。

        对 canonical study，默认值仍与之前一样为 False。即使设为 True，`Result.open` 也会将 preview 根目录*追加*在 canonical 和已发布根目录
        之后，因此能在 canonical 中解析的哈希仍会从 canonical 中解析。
        """
        if include_preview is None:
            include_preview = self.study.execution_tier is ExecutionTier.PREVIEW
        return Result.open(self.study, result_hash, include_preview=include_preview)
