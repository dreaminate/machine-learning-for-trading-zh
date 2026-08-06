"""实验 registry 数据的查询与读取 API。"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import polars as pl

from ..notebook_contracts import (
    degenerate_prediction_sql,
    excluded_family_sql,
    filter_active_model_rows,
)
from .specs import canonical_json
from .store import (
    _backtest_dir,
    _case_dir,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _registry_db_path,
    _run_log_dir,
    _stage_filter_clause,
    _training_dir,
)

logger = logging.getLogger(__name__)

# SQLite 3.32 之前的构建中，SQLITE_MAX_VARIABLE_NUMBER 默认为 999；系统 Python
# 和部分 CI 镜像仍常见该限制。将 IN 子句参数按一半上限分块，为同一语句中的其他
# 绑定参数预留空间
_IN_CLAUSE_CHUNK = 500


def _table_exists(case_dir: Path, table: str) -> bool:
    """通过 ``sqlite_master`` 检查数据表；磁盘上没有 registry 时返回 False。"""
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return False
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        return row is not None
    finally:
        db.close()


def _existing_prediction_hashes(case_dir: Path) -> set[str] | None:
    """返回有实体 parquet 文件的 prediction hash；返回 None 表示不做过滤。

    仅当预测目录不存在时返回 None，此时不做过滤。目录存在但没有有效文件时返回
    空集合，此时会过滤掉全部结果。
    """
    pred_base = _run_log_dir(case_dir) / "predictions"
    if not pred_base.exists():
        return None
    return {d.name for d in pred_base.iterdir() if (d / "predictions.parquet").exists()}


def _query_table(
    case_dir: Path,
    query: str,
    params: tuple = (),
):
    """执行查询并返回 Polars DataFrame。"""
    import polars as pl

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(query, params).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        db.close()


def load_training_runs(
    case_study: str,
    *,
    family: str | None = None,
    label: str | None = None,
    case_dir: Path | None = None,
):
    """加载训练运行，可按 family 和/或 label 过滤。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM training_runs"
    conditions = []
    params: list[str] = []
    if family:
        conditions.append("family = ?")
        params.append(family)
    if label:
        conditions.append("label = ?")
        params.append(label)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_prediction_sets(
    case_study: str,
    *,
    training_hash: str | None = None,
    split: str | None = None,
    case_dir: Path | None = None,
):
    """加载预测集，可选过滤条件。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM prediction_sets"
    conditions = []
    params: list[str] = []
    if training_hash:
        conditions.append("training_hash = ?")
        params.append(training_hash)
    if split:
        conditions.append("split = ?")
        params.append(split)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_prediction_metrics(
    case_study: str,
    *,
    prediction_hash: str | None = None,
    case_dir: Path | None = None,
):
    """加载宽格式预测指标，可选过滤条件。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM prediction_metrics"
    conditions = []
    params: list[str] = []
    if prediction_hash:
        conditions.append("prediction_hash = ?")
        params.append(prediction_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    return _query_table(case_dir, query, tuple(params))


def load_backtest_runs(
    case_study: str,
    *,
    prediction_hash: str | None = None,
    case_dir: Path | None = None,
):
    """加载回测运行，可按 prediction_hash 过滤。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_runs"
    params: list[str] = []
    if prediction_hash:
        query += " WHERE prediction_hash = ?"
        params.append(prediction_hash)
    query += " ORDER BY created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_backtest_metrics(
    case_study: str,
    *,
    backtest_hash: str | None = None,
    case_dir: Path | None = None,
):
    """加载宽格式回测指标，可选过滤条件。

    若存在匹配的 cohort 行，则选择偏差列 ``dsr``、``dsr_pvalue``、
    ``expected_max_sharpe``、``min_trl_periods``、``pbo``、
    ``reality_check_*``、``k_variants``、``leader_min_trl`` 会使用持久化
    ``cohort_metrics`` 表中 effective-rank（ER）值覆盖，其中
    cohort_type='family' 且 leader_hash=backtest_hash。若某行不是任何
    (stage, label, family) cohort 的 leader，则保留底层 ``backtest_metrics`` 值，
    通常为 NULL。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_metrics"
    conditions = []
    params: list[str] = []
    if backtest_hash:
        conditions.append("backtest_hash = ?")
        params.append(backtest_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return df

    # LEFT JOIN cohort_metrics（cohort_type='family'），有 ER 值时覆盖选择偏差列
    hashes = df["backtest_hash"].to_list()
    overrides = {
        "dsr": "_cm_dsr",
        "dsr_pvalue": "_cm_dsr_pvalue",
        "expected_max_sharpe": "_cm_expected_max_sharpe",
        "min_trl_periods": "_cm_min_trl_periods",
        "k_variants": "_cm_k_variants",
        "leader_min_trl": "_cm_leader_min_trl",
        "pbo": "_cm_pbo",
        "pbo_n_combinations": "_cm_pbo_n_combinations",
        "pbo_median_oos_rank": "_cm_pbo_median_oos_rank",
        "pbo_mean_degradation": "_cm_pbo_mean_degradation",
        "pbo_n_folds": "_cm_pbo_n_folds",
        "reality_check_pvalue": "_cm_reality_check_pvalue",
        "reality_check_statistic": "_cm_reality_check_statistic",
        "reality_check_k": "_cm_reality_check_k",
    }

    def _ensure_legacy_columns(out: pl.DataFrame) -> pl.DataFrame:
        """Phase H 之后，backtest_metrics 删除了旧版选择偏差列。

        若读取方仍按这些名称索引行，例如 ``full["dsr"]``，缺少列会触发 KeyError。
        此处补充值为 null 的 Float64 列，使读取方得到 ``None``。
        """
        missing = [c for c in overrides if c not in out.columns]
        if missing:
            out = out.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
        return out

    # 迁移前 registry 可能完全没有该表，部分案例从未执行 cohort_metrics backfill。
    # 通过 sqlite_master 检查，使缺表能与下游 SQL 语法错误或磁盘 I/O 错误区分。
    # 这比旧版直接捕获 ``OperationalError`` 更精确；后者会吞掉所有 SQLite
    # 失败模式，包括拼写错误、锁冲突和本函数现已分块规避的 IN 上限溢出
    if not _table_exists(case_dir, "cohort_metrics"):
        return _ensure_legacy_columns(df)

    # 当两个 family cohort 共享 leader_hash 时，ORDER BY 使去重具备确定性，
    # 详见下方 warning 路径。SQLite 默认不规定行顺序，否则
    # `unique(keep='first')` 保留的 ER 覆盖值可能在不同运行中静默变化。
    # SELECT 同时携带 stage/label/family，并使用连接前删除的 _cm_ 别名，
    # 使 warning 能说明最终保留了哪一行 cohort
    cm_query_template = """
        SELECT leader_hash,
               stage                  AS _cm_stage,
               label                  AS _cm_label,
               family                 AS _cm_family,
               dsr_er                 AS _cm_dsr,
               dsr_er_pvalue          AS _cm_dsr_pvalue,
               expected_max_sharpe_er AS _cm_expected_max_sharpe,
               min_trl_periods_er     AS _cm_min_trl_periods,
               k_variants             AS _cm_k_variants,
               leader_min_trl         AS _cm_leader_min_trl,
               pbo                    AS _cm_pbo,
               pbo_n_combinations     AS _cm_pbo_n_combinations,
               pbo_median_oos_rank    AS _cm_pbo_median_oos_rank,
               pbo_mean_degradation   AS _cm_pbo_mean_degradation,
               pbo_n_folds            AS _cm_pbo_n_folds,
               reality_check_pvalue   AS _cm_reality_check_pvalue,
               reality_check_statistic AS _cm_reality_check_statistic,
               reality_check_k        AS _cm_reality_check_k
          FROM cohort_metrics
         WHERE cohort_type = 'family'
           AND leader_hash IN ({placeholders})
         ORDER BY stage, label, family
    """
    cm_frames: list[pl.DataFrame] = []
    for start in range(0, len(hashes), _IN_CLAUSE_CHUNK):
        chunk = hashes[start : start + _IN_CLAUSE_CHUNK]
        placeholders = ",".join("?" for _ in chunk)
        chunk_df = _query_table(
            case_dir, cm_query_template.format(placeholders=placeholders), tuple(chunk)
        )
        if not chunk_df.is_empty():
            cm_frames.append(chunk_df)
    if not cm_frames:
        return _ensure_legacy_columns(df)
    cm_df = pl.concat(cm_frames, how="vertical_relaxed")

    # 防止 cohort_metrics 中出现重复 leader_hash 行。唯一索引位于
    # (cohort_type, stage, label, family)，因此同一 backtest_hash 可能同时是两个
    # family cohort 的 leader。此时直接 LEFT JOIN 会扇出，使 backtest_metrics
    # 一行变成多行。这里检测并发出 warning，同时保留首项，使连接后的行数与原表一致
    if cm_df["leader_hash"].n_unique() < cm_df.height:
        dupe_hashes = (
            cm_df.group_by("leader_hash")
            .agg(pl.len().alias("n"))
            .filter(pl.col("n") > 1)["leader_hash"]
            .to_list()
        )
        # 分块 SQL 中按 stage、label、family 排序，再结合此处最终排序，使
        # `unique(keep='first')` 在不同运行中保持确定性。否则 SQLite 行顺序未定义，
        # 重复 leader hash 最终保留的 ER 值可能静默变化
        cm_df = cm_df.sort(["leader_hash", "_cm_stage", "_cm_label", "_cm_family"])
        cm_df = cm_df.unique(subset=["leader_hash"], keep="first")
        kept = (
            cm_df.filter(pl.col("leader_hash").is_in(dupe_hashes))
            .select(
                pl.col("leader_hash"),
                pl.col("_cm_stage").alias("stage"),
                pl.col("_cm_label").alias("label"),
                pl.col("_cm_family").alias("family"),
            )
            .head(5)
            .to_dicts()
        )
        logger.warning(
            "cohort_metrics has duplicate family-cohort leader_hash rows for %s "
            "(n=%d); keeping first by ORDER BY stage, label, family. "
            "Kept (first 5): %s",
            case_study,
            len(dupe_hashes),
            kept,
        )

    # 删除 stage/label/family 辅助列；这些列只用于保证去重确定性，并在上方 warning
    # 中说明保留的行
    cm_df = cm_df.drop(["_cm_stage", "_cm_label", "_cm_family"])

    df = df.join(cm_df, left_on="backtest_hash", right_on="leader_hash", how="left")
    exprs = []
    for base, cm_col in overrides.items():
        if cm_col not in df.columns:
            continue
        if base in df.columns:
            # 两列都存在，即 Phase H 之前的 registry：执行 coalesce。行属于 family
            # leader 时 cohort 值优先，否则沿用 backtest_metrics
            exprs.append(pl.coalesce(pl.col(cm_col), pl.col(base)).alias(base))
        else:
            # Phase H 之后，backtest_metrics 不再包含旧版列；将 cohort_metrics 值
            # 以基础名称设为别名，使现有读取方继续工作
            exprs.append(pl.col(cm_col).alias(base))
    if exprs:
        df = df.with_columns(exprs)
    drop_cols = [c for c in overrides.values() if c in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)
    return _ensure_legacy_columns(df)


def load_backtest_fold_metrics(
    case_study: str,
    *,
    backtest_hash: str | None = None,
    case_dir: Path | None = None,
):
    """从 `backtest_fold_metrics` 加载逐 fold 回测指标。

    返回宽格式 fold 级明细，包括 Sharpe、Sortino、max DD、年化收益、Calmar、
    95% 置信区间与 bootstrap 元数据。可按 backtest_hash 过滤，读取单条 rank-1
    lineage。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    query = "SELECT * FROM backtest_fold_metrics"
    conditions = []
    params: list[str] = []
    if backtest_hash:
        conditions.append("backtest_hash = ?")
        params.append(backtest_hash)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY fold_id"

    return _query_table(case_dir, query, tuple(params))


# ---------------------------------------------------------------------------
# 跨案例研究查询
# ---------------------------------------------------------------------------


def load_all_training_runs():
    """加载全部案例的训练运行。"""
    import polars as pl

    from utils.paths import REPO_ROOT

    cs_dir = REPO_ROOT / "case_studies"
    frames = []
    for d in sorted(cs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        db_path = _registry_db_path(d)
        if not db_path.exists():
            continue
        df = _query_table(d, "SELECT * FROM training_runs")
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(d.name).alias("case_study")))
    return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


def load_all_prediction_metrics():
    """加载全部案例的预测指标。"""
    import polars as pl

    from utils.paths import REPO_ROOT

    cs_dir = REPO_ROOT / "case_studies"
    frames = []
    for d in sorted(cs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        db_path = _registry_db_path(d)
        if not db_path.exists():
            continue
        df = _query_table(d, "SELECT * FROM prediction_metrics")
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(d.name).alias("case_study")))
    return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


# ---------------------------------------------------------------------------
# 面向回测的查询
# ---------------------------------------------------------------------------


def load_prediction_index(
    case_study: str,
    *,
    label: str | None = None,
    split: str | None = None,
    family: str | None = None,
    case_dir: Path | None = None,
):
    """加载连接 training_runs、prediction_sets 与 IC 指标的预测索引。

    返回 DataFrame 包含以下列：
        prediction_hash, training_hash, family, config_name, label,
        split, checkpoint_value, source, ic_mean, predictions_path

    ``source`` 列遵循 ``{family}/{split}/{config_name}`` 约定。
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        print(f"\n  No model registry found for '{case_study}'.")
        print("  Run a model notebook first to generate predictions:")
        print(f"    uv run python case_studies/{case_study}/06_linear.py\n")
        return pl.DataFrame()

    query = """
        SELECT
            p.prediction_hash,
            p.training_hash,
            t.family,
            t.config_name,
            t.label,
            p.split,
            p.checkpoint_value,
            m.ic_mean
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        LEFT JOIN prediction_metrics m
            ON p.prediction_hash = m.prediction_hash
    """
    conditions = []
    params: list[str] = []
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family", for_backtest=True)
    if label:
        conditions.append("t.label = ?")
        params.append(label)
    if split and split != "all":
        conditions.append("p.split = ?")
        params.append(split)
    if family:
        conditions.append("t.family = ?")
        params.append(family)
    if exclude_clause:
        conditions.append(exclude_clause.removeprefix(" AND "))
        params.extend(exclude_params)
    # 排除任一 fold 中预测为常数、IC 为 NULL 的预测集，禁止其进入回测 sweep；
    # 详见 degenerate_prediction_sql()
    conditions.append(degenerate_prediction_sql("p.prediction_hash").removeprefix(" AND "))
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY m.ic_mean DESC NULLS LAST"

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    # 构建 source 字符串：{family}/{split}/{config_name}
    df = df.with_columns(
        (
            pl.col("family") + pl.lit("/") + pl.col("split") + pl.lit("/") + pl.col("config_name")
        ).alias("source"),
    )

    # 添加 predictions_path，并过滤出有实体文件的条目。预置 registry 可能包含没有
    # parquet 文件的生产 hash；CI 模型运行会生成带真实文件的新条目
    pred_base = _run_log_dir(case_dir) / "predictions"
    df = df.with_columns(
        (
            pl.lit(str(pred_base))
            + pl.lit("/")
            + pl.col("prediction_hash")
            + pl.lit("/predictions.parquet")
        ).alias("predictions_path"),
    )
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df


# ---------------------------------------------------------------------------
# Spec 文件 I/O
# ---------------------------------------------------------------------------


def read_training_spec(
    case_study: str,
    training_hash: str,
    *,
    case_dir: Path | None = None,
) -> dict:
    """读取训练运行的 spec.json。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _training_dir(case_dir, training_hash) / "spec.json"
    if not path.exists():
        # 对迁移条目回退到 config.json
        path = _training_dir(case_dir, training_hash) / "config.json"
        config = json.loads(path.read_text())
        return config.get("spec", config)
    return json.loads(path.read_text())


def read_backtest_spec(
    case_study: str,
    backtest_hash: str,
    *,
    case_dir: Path | None = None,
) -> dict:
    """读取回测运行的 spec.json。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _backtest_dir(case_dir, backtest_hash) / "spec.json"
    if not path.exists():
        path = _backtest_dir(case_dir, backtest_hash) / "config.json"
        config = json.loads(path.read_text())
        return config.get("spec", config)
    return json.loads(path.read_text())


def read_predictions(
    case_study: str,
    prediction_hash: str,
    *,
    case_dir: Path | None = None,
):
    """读取预测集的 predictions.parquet。"""
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _prediction_dir(case_dir, prediction_hash) / "predictions.parquet"
    df = pl.read_parquet(path)
    # 将旧版列名统一为规范 schema
    renames = {}
    if "actual" in df.columns and "y_true" not in df.columns:
        renames["actual"] = "y_true"
    if "prediction" in df.columns and "y_score" not in df.columns:
        renames["prediction"] = "y_score"
    if "fold" in df.columns and "fold_id" not in df.columns:
        renames["fold"] = "fold_id"
    if renames:
        df = df.rename(renames)
    return df


# ---------------------------------------------------------------------------
# 文件系统辅助函数（公开）
# ---------------------------------------------------------------------------


def training_dir(case_study: str, training_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回训练运行的文件系统目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _training_dir(case_dir, training_hash)


def prediction_dir(case_study: str, prediction_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回预测集的文件系统目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _prediction_dir(case_dir, prediction_hash)


def backtest_dir(case_study: str, backtest_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回回测运行的文件系统目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _backtest_dir(case_dir, backtest_hash)


def load_existing_backtest_hashes(
    case_study: str,
    *,
    stage: str | None = None,
    case_dir: Path | None = None,
) -> set[str]:
    """返回已登记的 backtest hash，可选择按 stage 过滤。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return set()

    query = "SELECT backtest_hash FROM backtest_runs"
    params: tuple[str, ...] = ()
    if stage is not None:
        query += " WHERE stage = ?"
        params = (stage,)

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute(query, params).fetchall()
    finally:
        db.close()

    return {row[0] for row in rows}


# ---------------------------------------------------------------------------
# Source 字符串辅助函数
# ---------------------------------------------------------------------------


def model_source(family: str, config_name: str | None) -> str:
    """规范 source 标识符：``{family}/{config_name}``。

    这是唯一生成 source 字符串的函数，供登记、回测加载与结果 JSON 使用。
    """
    if config_name:
        return f"{family}/{config_name}"
    return family


# ---------------------------------------------------------------------------
# 跨层级查询
# ---------------------------------------------------------------------------


# resolve_best_predictions() 输出的规范 schema。无匹配结果时返回 schema 稳定的
# 空 DataFrame，使下游 `.select("source", ...)` 能显示“无匹配行”，而不是抛出
# 难以理解的 ColumnNotFoundError，并提示 "valid columns: []"
_BEST_PREDICTIONS_SCHEMA: dict[str, pl.DataType] = {
    "prediction_hash": pl.Utf8,
    "training_hash": pl.Utf8,
    "family": pl.Utf8,
    "config_name": pl.Utf8,
    "label": pl.Utf8,
    "split": pl.Utf8,
    "checkpoint_value": pl.Float64,
    "sharpe": pl.Float64,
    "source": pl.Utf8,
    "predictions_path": pl.Utf8,
}


def resolve_best_predictions(
    case_study: str,
    label: str,
    *,
    split: str | None,
    top_n: int = 10,
    stage: str = "signal",
    chapter_filter: str | None = None,
    case_dir: Path | None = None,
):
    """返回指定阶段按回测 Sharpe 排序的前 N 个 prediction hash。

    依次连接 backtest_metrics（Sharpe）、backtest_runs、prediction_sets、
    training_runs，并按 ``stage`` 列过滤。

    参数
    ----
    case_study : str
        案例标识符。
    label : str
        用于过滤训练运行的标签。
    split : str or None
        必需。章节流水线的 allocation、cost、risk lineage 传入 "validation"；
        诚实 OOS 评估传入 "holdout"；只有在有意混合的跨 split 审计查询中才传
        ``None``。混合 split 会静默优先选择 holdout 而不是 validation 预测，
        导致章节叙述中的 allocation/cost/risk 行为 NULL。
    top_n : int
        返回的最佳预测数量。
    stage : str
        用于过滤的流水线阶段，例如 "signal"、"allocation"。
    chapter_filter : str, optional
        基于章节的过滤值，例如 "ch16"；内部转换为 stage。
    case_dir : Path, optional
        覆盖案例目录。

    返回
    ----
    pl.DataFrame
        列：prediction_hash, training_hash, family, config_name,
        source, label, split, sharpe, predictions_path
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    # 查找前 N 个不同模型配置，每项配置以其最佳检查点表示
    #
    # 单项模型配置，例如 latent_factors/sae，可能有多个 prediction hash，每个检查点
    # epoch 对应一个。若不去重，前 N 列表可能被单个模型的检查点占满，掩盖模型多样性
    #
    # 两阶段方法：
    #   1. 内层：每个 (family, config_name) 取最佳 Sharpe，每项不同配置一行
    #   2. 外层：对配置排序并取 top_n，再解析回实际 prediction_hash
    #
    # 优先使用 stage 列；未迁移数据库回退到 spec_json LIKE
    stage_clause, stage_params = _stage_filter_clause(stage, chapter_filter)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")

    split_clause = ""
    params: list[str] = [label] + stage_params + exclude_params
    if split:
        split_clause = "AND p.split = ?"
        params.append(split)
    params.append(str(top_n))

    query = f"""
        WITH per_prediction AS (
            -- Best backtest Sharpe per prediction_hash (a prediction may have
            -- been backtested with multiple signal methods)
            SELECT
                p.prediction_hash,
                p.training_hash,
                p.split,
                p.checkpoint_value,
                t.family,
                t.config_name,
                t.label,
                MAX(bm.sharpe) AS sharpe
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE t.label = ?
              {stage_clause}
              {exclude_clause}
              {degenerate_clause}
              {split_clause}
            GROUP BY p.prediction_hash
        ),
        best_per_config AS (
            -- Best checkpoint per (family, config_name): one row per distinct model
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY family, config_name
                    ORDER BY sharpe DESC, checkpoint_value DESC
                ) AS rn
            FROM per_prediction
        )
        SELECT
            prediction_hash,
            training_hash,
            family,
            config_name,
            label,
            split,
            checkpoint_value,
            sharpe
        FROM best_per_config
        WHERE rn = 1
        ORDER BY sharpe DESC
        LIMIT ?
    """

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    # 构建 source 字符串
    df = df.with_columns(
        (pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))).alias(
            "source"
        ),
    )

    # 添加 predictions_path，并过滤出有实体文件的条目
    pred_base = _run_log_dir(case_dir) / "predictions"
    df = df.with_columns(
        (
            pl.lit(str(pred_base))
            + pl.lit("/")
            + pl.col("prediction_hash")
            + pl.lit("/predictions.parquet")
        ).alias("predictions_path"),
    )
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df


def resolve_best_backtest_runs(
    case_study: str,
    label: str,
    *,
    split: str | None,
    stage: str | None = None,
    chapter: str | None = None,
    top_n: int = 3,
    case_dir: Path | None = None,
):
    """返回指定阶段按 Sharpe 排序的前 N 个回测运行。

    供第 18、19 章从 allocation 阶段查找最佳 prediction + allocator 组合。

    参数
    ----
    case_study : str
        案例标识符。
    label : str
        过滤标签。
    split : str or None
        必需。章节流水线的 cost/risk lineage 传入 "validation"；诚实 OOS 评估
        传入 "holdout"；只有在有意混合的跨 split 审计查询中才传 ``None``。
        将其设为必需项的缺陷背景参见 ``resolve_best_predictions``。
    stage : str, optional
        流水线阶段："signal", "allocation", "cost_sensitivity",
        "risk_overlay".
    chapter : str, optional
        **已弃用。** 旧版章节标签，例如 "ch17"。提供 ``stage`` 时忽略。
    top_n : int
        返回的最佳运行数量。
    case_dir : Path, optional
        覆盖案例目录。

    返回
    ----
    pl.DataFrame
        列：backtest_hash, prediction_hash, spec_json, sharpe
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame()

    # 将 chapter 映射为 stage
    if stage is None and chapter:
        _chapter_to_stage = {
            "ch16": "signal",
            "ch17": "allocation",
            "ch18": "cost_sensitivity",
            "ch19": "risk_overlay",
        }
        stage = _chapter_to_stage.get(chapter, chapter)

    stage_clause, stage_params = _stage_filter_clause(stage)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")

    split_clause = ""
    split_params: list[str] = []
    if split:
        split_clause = "AND p.split = ?"
        split_params = [split]

    query = f"""
        SELECT
            b.backtest_hash,
            b.prediction_hash,
            b.spec_json,
            bm.sharpe,
            t.family,
            t.config_name
        FROM backtest_metrics bm
        JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE t.label = ?
          {exclude_clause}
          {stage_clause}
          {degenerate_clause}
          {split_clause}
        ORDER BY bm.sharpe DESC
        LIMIT ?
    """
    df = _query_table(
        case_dir,
        query,
        tuple([label] + exclude_params + stage_params + split_params + [str(top_n)]),
    )
    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    # 过滤出有实体预测文件的条目
    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    return df.select("backtest_hash", "prediction_hash", "spec_json", "sharpe")


def load_paired_metrics(
    case_study: str,
    *,
    challenger_hash: str | None = None,
    benchmark_kind: str | None = None,
    case_dir: Path | None = None,
):
    """加载指定案例的 ``backtest_paired_metrics`` 行。

    可按 ``challenger_hash`` 和/或 ``benchmark_kind`` 过滤，二者均为可选条件。
    没有匹配行时返回空 Polars DataFrame。
    """
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)

    where: list[str] = []
    params: list[str] = []
    if challenger_hash is not None:
        where.append("challenger_hash = ?")
        params.append(challenger_hash)
    if benchmark_kind is not None:
        where.append("benchmark_kind = ?")
        params.append(benchmark_kind)

    sql = "SELECT * FROM backtest_paired_metrics"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY computed_at DESC"

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        return pl.DataFrame()
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(sql, tuple(params)).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 迁移：回填 stage 列
# ---------------------------------------------------------------------------


def backfill_stages(case_study: str | None = None) -> dict[str, int]:
    """为现有 backtest_runs 行回填 ``stage`` 列。

    对每个 ``stage IS NULL`` 的行，根据 spec_json 推断阶段：
      - 含 "chapter":"ch19" 或风险规则 -> risk_overlay
      - 含 "chapter":"ch18" -> cost_sensitivity
      - 含 "chapter":"ch17" 或 allocation 键 -> allocation
      - 其他情况 -> signal

    参数
    ----
    case_study : str, optional
        需要回填的单个案例。为 None 时回填全部案例。

    返回
    ----
    dict[str, int]
        case_study_id -> 更新行数的映射。
    """
    from utils.paths import get_case_study_dir

    if case_study:
        case_studies = [case_study]
    else:
        case_studies = [
            "etfs",
            "crypto_perps_funding",
            "nasdaq100_microstructure",
            "sp500_equity_option_analytics",
            "us_firm_characteristics",
            "fx_pairs",
            "cme_futures",
            "sp500_options",
            "us_equities_panel",
        ]

    result = {}
    for cs_id in case_studies:
        try:
            case_dir = get_case_study_dir(cs_id)
        except Exception as exc:
            logger.warning("Could not resolve case study dir for %s: %s", cs_id, exc)
            continue
        db_path = _registry_db_path(case_dir)
        if not db_path.exists():
            continue

        db = _open_registry(case_dir)
        try:
            # 检查 stage 列是否存在；_open_registry 中的 CREATE TABLE IF NOT EXISTS
            # 按设计应已添加该列
            cursor = db.execute(
                "SELECT backtest_hash, spec_json, prediction_hash "
                "FROM backtest_runs WHERE stage IS NULL"
            )
            rows = cursor.fetchall()
            updated = 0
            for b_hash, spec_json_str, pred_hash in rows:
                if not spec_json_str:
                    continue
                try:
                    spec = json.loads(spec_json_str)
                except (json.JSONDecodeError, TypeError):
                    continue
                stage = _infer_stage(spec, case_dir=case_dir, prediction_hash=pred_hash)
                db.execute(
                    "UPDATE backtest_runs SET stage = ? WHERE backtest_hash = ?",
                    (stage, b_hash),
                )
                updated += 1
            db.commit()
            result[cs_id] = updated
            if updated:
                logger.info("Backfilled %d stage values for '%s'", updated, cs_id)
        finally:
            db.close()

    return result
