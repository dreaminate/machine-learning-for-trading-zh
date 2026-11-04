"""实验注册表数据的查询与读取 API。"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import polars as pl

from ..notebook_contracts import (
    canonical_coverage_days,
    degenerate_prediction_sql,
    excluded_family_sql,
    filter_active_model_rows,
    full_coverage_prediction_sql,
)
from ..sweep_config import top_n_cap
from .specs import IDENTITY_VERSION
from .store import (
    _backtest_dir,
    _case_dir,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _registry_db_path,
    _run_log_dir,
    _stage_filter_clause,
    _timestamps_as_utc,
    _training_dir,
)

logger = logging.getLogger(__name__)

# SQLite 将负数 LIMIT 视为不设上限；当 ``top_n`` 为 0（表示依照 ``sweep_config.top_n_cap``
# 返回所有候选项）时，查询仍须在该处绑定一个参数。
_SQL_NO_LIMIT = -1

# 3.32 之前的 SQLite 构建版中，SQLITE_MAX_VARIABLE_NUMBER 默认为 999；系统 Python 和部分 CI
# 镜像仍常使用这些版本。IN 子句参数按其一半分块，以便同一语句中的其他绑定参数留有余量。
_IN_CLAUSE_CHUNK = 500


def _table_exists(case_dir: Path, table: str) -> bool:
    """查询 ``sqlite_master`` 中是否有指定表。若磁盘上不存在注册表，则返回 False。"""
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
    """返回确有 parquet 文件的预测哈希；若返回 None，则跳过筛选。

    仅当 predictions 目录不存在时才返回 None（不筛选）。若目录存在但没有有效文件，则返回空集合
   （过滤掉全部预测集）。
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
    """加载训练运行；可选按 family 和/或 label 筛选。"""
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
    current_execution_only: bool = False,
    case_dir: Path | None = None,
):
    """加载预测集；可选仅保留当前训练运行对应的预测集。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    if current_execution_only:
        query = (
            "SELECT p.* FROM prediction_sets p "
            "JOIN training_runs t ON t.training_hash = p.training_hash"
        )
        prefix = "p."
    else:
        query = "SELECT * FROM prediction_sets"
        prefix = ""
    conditions = []
    params: list[str] = []
    if training_hash:
        conditions.append(f"{prefix}training_hash = ?")
        params.append(training_hash)
    if split:
        conditions.append(f"{prefix}split = ?")
        params.append(split)
    if current_execution_only:
        conditions.append("p.created_at >= COALESCE(t.started_at, t.created_at)")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += f" ORDER BY {prefix}created_at DESC"

    return _query_table(case_dir, query, tuple(params))


def load_prediction_metrics(
    case_study: str,
    *,
    prediction_hash: str | None = None,
    case_dir: Path | None = None,
):
    """加载预测指标（宽格式）；可选进行筛选。"""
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
    """加载回测运行；可选按 prediction_hash 筛选。"""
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
    """加载回测指标（宽格式）；可选进行筛选。

    若存在匹配的 cohort 记录（cohort_type='family'、leader_hash=backtest_hash），则选择偏差相关列
   （``dsr``、``dsr_pvalue``、``expected_max_sharpe``、``min_trl_periods``、``pbo``、
    ``reality_check_*``、``k_variants``、``leader_min_trl``）会被持久化表 ``cohort_metrics`` 中
    的 effective-rank（ER）值覆盖。若某行并非任何 (stage, label, family) cohort 的领先者，则保留
    ``backtest_metrics`` 原值（通常为 NULL）。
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

    # LEFT JOIN cohort_metrics（cohort_type='family'），并在存在有效排名值时，用 ER 值覆盖
    # 选择偏差相关列。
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
        """Phase-H 之后，backtest_metrics 移除了旧版选择偏差列。若使用方按这些列名访问记录
        （例如 ``full["dsr"]``），缺少列就会引发 KeyError。将列补为 null Float64 后，使用方
        会读取到 ``None``。
        """
        missing = [c for c in overrides if c not in out.columns]
        if missing:
            out = out.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
        return out

    # 迁移前的注册表（某些案例从未进行 cohort_metrics 回填）可能完全没有此表。先查询
    # sqlite_master，以便下游能区分“表不存在”和 SQL 语法错误或磁盘 I/O 错误；这比
    # 以前裸捕获 ``OperationalError`` 范围更窄。此前该处理会吞掉所有 SQLite 故障，
    # 包括拼写错误、锁争用，以及本函数现已通过分块处理的 IN 参数超限问题。
    if not _table_exists(case_dir, "cohort_metrics"):
        return _ensure_legacy_columns(df)

    # 两个 family cohort 共用 leader_hash 时（见下方警告分支），ORDER BY 可保证去重
    # 结果确定。SQLite 未规定行顺序，因此 `unique(keep=
    # 'first')` 留下的 ER 覆盖值会在
    # 不同运行间悄然变化。SELECT 中一并读取 stage/label/family（使用连接前会删除的
    # _cm_ 别名），即可让警告说明最终保留了哪条 cohort 记录。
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

    # 检查 cohort_metrics 中是否有重复的 (leader_hash) 行。唯一索引建立在
    # (cohort_type, stage, label, family) 上，因此同一个 backtest_hash 可以成为不同
    # family cohort 的领先者。此时若直接 LEFT JOIN，一条 backtest_metrics 记录会扩展为
    # 多条。这里会检测并发出警告，同时只保留首次出现的记录，以确保连接前后行数完全一致。
    if cm_df["leader_hash"].n_unique() < cm_df.height:
        dupe_hashes = (
            cm_df.group_by("leader_hash")
            .agg(pl.len().alias("n"))
            .filter(pl.col("n") > 1)["leader_hash"]
            .to_list()
        )
        # 分块 SQL 中按 stage、label、family 排序，再加上此处的最终排序，可使
        # `unique(keep='first')` 在不同运行间保持确定。否则 SQLite 行顺序未规定，任何重复领先者
        # 哈希所保留的 ER 值都可能悄然变化。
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

    # 删除 stage/label/family 辅助列——这些列仅用于确保去重结果确定，并在上方警告中报告
    # 被保留的记录。
    cm_df = cm_df.drop(["_cm_stage", "_cm_label", "_cm_family"])

    df = df.join(cm_df, left_on="backtest_hash", right_on="leader_hash", how="left")
    exprs = []
    for base, cm_col in overrides.items():
        if cm_col not in df.columns:
            continue
        if base in df.columns:
            # 两边列都存在（Phase-H 之前的注册表）时使用 coalesce：若该行是 family cohort 领先者，
            # 则使用 cohort 值，否则保留 backtest_metrics 的值。
            exprs.append(pl.coalesce(pl.col(cm_col), pl.col(base)).alias(base))
        else:
            # Phase-H 之后，backtest_metrics 不再包含旧列；将 cohort_metrics 的值设为原列名别名，
            # 以兼容现有调用方。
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
    """从 `backtest_fold_metrics` 加载逐折回测指标。

    以宽格式返回逐折明细（Sharpe、Sortino、最大回撤、年化收益、Calmar），以及 95% 置信区间和
    自助法元数据。通过 backtest_hash 筛选，可提取单一 rank-1 血缘。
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
    """加载所有案例研究的训练运行。"""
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
    """加载所有案例研究的预测指标。"""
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


def _spans_identity_generations(case_dir: Path) -> bool:
    """当 ``training_runs`` 中存在多个身份代际的记录时返回 True。

    ``identity_version`` 为 NULL 表示一个身份代际，而非代际信息缺失：在该字段出现前写入的行
    就会如此。整个数据库没有此列时也属于同一情况。无论是哪种情况，如果数据库中只有一个代际，
    查询就无需跨代际筛选。
    """
    try:
        versions = _query_table(case_dir, "SELECT DISTINCT identity_version FROM training_runs", ())
    except sqlite3.OperationalError:
        return False
    return versions.height > 1


def load_prediction_index(
    case_study: str,
    *,
    label: str | None = None,
    split: str | None = None,
    family: str | None = None,
    case_dir: Path | None = None,
):
    """连接 training_runs、prediction_sets 和 IC 指标，加载预测索引。

    返回一个 DataFrame，列包括：
        prediction_hash, training_hash, family, config_name, label,
        split, checkpoint_value, source, ic_mean, predictions_path

    ``source`` 列遵循 ``{family}/{split}/{config_name}`` 格式。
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
    params: list[str | int] = []
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family", for_backtest=True)
    # 注册表中可能同时存在重建前后的记录。若跨代际选取，就会比较按不同身份规则拟合的模型，因此
    # 回测必须只选取当前代际。旧记录创建于该字段出现之前，故此字段为 NULL。
    #
    # 仅当存储中确实存在多个代际时才应用此筛选。它用于避免跨代际选取；只有一个代际的存储不需要
    # 筛选。以前无条件筛选会清空所有早于此字段的注册表，包括 CI 预置的夹具——其
    # training_runs 表根本没有 identity_version 列——并使三个案例研究的模型阶段后续回测作业
    # 从通过变成 "No predictions found"。
    if _spans_identity_generations(case_dir):
        conditions.append("t.identity_version = ?")
        params.append(IDENTITY_VERSION)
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
    # 排除任一折中存在恒定预测（NULL-IC）的预测集，使其不进入回测扫描；见
    # degenerate_prediction_sql()。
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

    # 构造 source 字符串：{family}/{split}/{config_name}
    df = df.with_columns(
        (
            pl.col("family") + pl.lit("/") + pl.col("split") + pl.lit("/") + pl.col("config_name")
        ).alias("source"),
    )

    # 添加 predictions_path，并筛选出有实体文件的记录。
    # 预置注册表可能含有无 parquet 文件的生产哈希；CI 中的模型运行会产生有实际文件的新记录。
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
# 规格文件读写
# ---------------------------------------------------------------------------


def read_training_spec(
    case_study: str,
    training_hash: str,
    *,
    case_dir: Path | None = None,
) -> dict:
    """读取训练运行对应的 spec.json。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _training_dir(case_dir, training_hash) / "spec.json"
    if not path.exists():
        # 对已迁移记录，回退读取 config.json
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
    """读取回测运行对应的 spec.json。"""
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
    """读取预测集对应的 predictions.parquet。"""
    import polars as pl

    if case_dir is None:
        case_dir = _case_dir(case_study)
    path = _prediction_dir(case_dir, prediction_hash) / "predictions.parquet"
    df = pl.read_parquet(path)
    # 将旧版列名规范化为规范 schema
    renames = {}
    if "actual" in df.columns and "y_true" not in df.columns:
        renames["actual"] = "y_true"
    if "prediction" in df.columns and "y_score" not in df.columns:
        renames["prediction"] = "y_score"
    if "fold" in df.columns and "fold_id" not in df.columns:
        renames["fold"] = "fold_id"
    if renames:
        df = df.rename(renames)
    # 无时区的决策时间列与带 UTC 时区的列表示同一时刻，因此这里只为其本地化时区，不转换实际时间。
    # 这样，在 `_timestamps_as_utc` 加入写入器之前保存的制品，仍可与之后保存的制品连接。
    # `widen_dates` 用同样方式处理 `pl.Date` 列；这种列没有时区，无法通过无时区分支修复。
    # 此操作只在读取时执行，因为扩展日期类型会改变 `value_digest`。
    return _timestamps_as_utc(df, widen_dates=True)


# ---------------------------------------------------------------------------
# 文件系统辅助函数（公开）
# ---------------------------------------------------------------------------


def training_dir(case_study: str, training_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回训练运行在文件系统中的目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _training_dir(case_dir, training_hash)


def prediction_dir(case_study: str, prediction_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回预测集在文件系统中的目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _prediction_dir(case_dir, prediction_hash)


def backtest_dir(case_study: str, backtest_hash: str, *, case_dir: Path | None = None) -> Path:
    """返回回测运行在文件系统中的目录。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)
    return _backtest_dir(case_dir, backtest_hash)


def load_existing_backtest_hashes(
    case_study: str,
    *,
    stage: str | None = None,
    case_dir: Path | None = None,
) -> set[str]:
    """返回已登记的回测哈希；可选按 stage 筛选。"""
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
# 来源字符串辅助函数
# ---------------------------------------------------------------------------


def model_source(family: str, config_name: str | None) -> str:
    """规范来源标识符：``{family}/{config_name}``。

    本函数是生成来源字符串的唯一位置。
    注册过程、回测加载和 results JSON 均使用此标识符。
    """
    if config_name:
        return f"{family}/{config_name}"
    return family


# ---------------------------------------------------------------------------
# 跨层级查询
# ---------------------------------------------------------------------------


# resolve_best_predictions() 的规范输出 schema。无匹配行时返回 schema 稳定的空 DataFrame，
# 可使下游 `.select("source", ...)` 报告 "(no matching rows)"，而不是难以理解的
# ColumnNotFoundError 和 "valid columns: []"。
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


def _finalize_predictions_frame(df: pl.DataFrame, case_study: str, case_dir: Path):
    """供 ``resolve_best_predictions`` 两种覆盖窗口路径共用的尾部处理。

    剔除排除的模型族，附加 ``source``/``predictions_path``，并仅保留磁盘上有实体 parquet 文件
    的预测集。按原样返回数据框（仍可能为空），而不返回调用方使用的 schema 稳定空值标记；该标记
    由调用方自行应用。
    """
    import polars as pl

    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    df = df.with_columns(
        (pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))).alias(
            "source"
        ),
    )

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


def _canonical_family_coverage_bar(
    case_study: str,
    label: str,
    split: str,
    case_dir: Path,
    prediction_hashes: set[str] | None = None,
) -> dict[str, int]:
    """在符合资格的预测总体中，计算每个模型族在窗口内的最大覆盖率。

    资格覆盖门槛应取该模型族的最高覆盖率，而非当前阶段恰好有回测的那些行中的最高值。若在阶段
    筛选后再取最大值，当模型族覆盖完整的预测从未在该阶段回测时，门槛就会降低，覆盖不完整的
    预测也因此通过。原始路径由 ``full_coverage_prediction_sql`` 防止此问题：其中
    ``MAX(ic_n_days)`` 子查询会遍历符合资格的全部 ``(split, family, label)`` 成员，不按阶段
    限定。显式指定不可变总体本身就是资格边界，因此不应将其外部已退役的身份用于设定比较门槛。

    必须存在 ``prediction_metrics`` 行，与原始路径的隐式要求一致（``full_coverage_prediction_sql``
    会连接 ``pm``）：未计算指标的预测集不能用于设定其他候选项必须达到的门槛。
    """
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")
    query = f"""
        SELECT p.prediction_hash, t.family
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split = ?
          {exclude_clause}
          {degenerate_clause}
    """
    universe = _query_table(case_dir, query, tuple([label, split] + exclude_params))
    bar: dict[str, int] = {}
    if universe.is_empty():
        return bar
    if prediction_hashes is not None:
        universe = universe.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if universe.is_empty():
            return bar
    for prediction_hash, family in universe.select("prediction_hash", "family").iter_rows():
        days = canonical_coverage_days(case_study, label, split, prediction_hash, case_dir)
        if days is None:
            continue
        if days > bar.get(family, -1):
            bar[family] = days
    return bar


_UNIVERSE_JSON_PATH = "$.strategy.signal.universe_filter"


def _universe_filter_clause(universe_filter: str | None) -> tuple[str, list[str]]:
    """将排名所读取的回测限定到一个总体，并返回需绑定的参数。

    ``None`` 表示不限定总体。若注册表只包含一个总体，这样处理正确；若包含两个则不正确：
    ``per_prediction`` 会对某个预测的全部回测取 ``MAX(sharpe)``，因此混合总体的注册表会按
    预测在哪个总体中得分更高来排名；只在一个总体中参与扫描的预测，也会与同时在两个总体中扫描
    的预测进行比较。

    ``"full"`` 表示不受限总体，以下两种规格都表示该总体：扫描 notebook 只会在需要筛选时设置
    ``signal.universe_filter``——见 ``14_backtest`` 中的 ``if universe is not None`` 条件；
    总体筛选轴出现之前登记的记录也没有这个键，因此 ``json_extract`` 会返回 SQL NULL；
    sp500_options 的成本级联则会在第 1、2 层记录字符串 ``"full"``。``COALESCE`` 会将二者
    视为相同总体，``BacktestExplorer.best`` 已使用同一判断方式。

    由于 ``get_universe_filters_for`` 会将两种写法规范化为同一个值，因此也接受 ``"none"`` 作为
    ``"full"`` 的另一种写法。
    """
    if not universe_filter:
        return "", []
    name = str(universe_filter).strip()
    if name.lower() in ("full", "none"):
        name = "full"
    return (
        f"AND COALESCE(json_extract(b.spec_json, '{_UNIVERSE_JSON_PATH}'), 'full') = ?",
        [name],
    )


def _resolve_best_predictions_canonical(
    case_study: str,
    label: str,
    *,
    split: str | None,
    top_n: int,
    stage: str,
    chapter_filter: str | None,
    universe_filter: str | None,
    case_dir: Path | None,
    checkpoints_per_config: int,
    prediction_hashes: set[str] | None,
    backtest_hashes: set[str] | None = None,
):
    """``resolve_best_predictions(coverage_window="canonical")`` 模式。

    用 ``canonical_coverage_days``（根据每个预测集的 parquet 重算、且限定在规范窗口内的天数）
    重新排名，取代 SQL 中基于已存 ``ic_n_days`` 的 ``full_coverage_prediction_sql`` 比较。
    必须显式指定 ``split``——规范窗口由 ``(case_study, label, split)`` 确定。
    """
    import polars as pl

    if not split:
        raise ValueError("coverage_window='canonical' requires an explicit split")

    if case_dir is None:
        case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    stage_clause, stage_params = _stage_filter_clause(stage, chapter_filter)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")

    backtest_cte = ""
    backtest_clause = ""
    params: list[str] = []
    if backtest_hashes is not None:
        backtest_cte = "WITH backtest_members(backtest_hash) AS (SELECT value FROM json_each(?))"
        backtest_clause = "AND b.backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
        params.append(json.dumps(sorted(backtest_hashes)))
    params += [label] + stage_params + exclude_params + [split]
    universe_clause, universe_params = _universe_filter_clause(universe_filter)
    params.extend(universe_params)

    # 与原始路径使用相同的 per_prediction 形状，但不包含 full_coverage_prediction_sql：下方会
    # 用 Python 计算的 canonical_coverage_days 替代该比较。
    query = f"""
        {backtest_cte}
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
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {stage_clause}
          {exclude_clause}
          {degenerate_clause}
          AND p.split = ?
          {universe_clause}
          {backtest_clause}
        GROUP BY p.prediction_hash
    """
    per_prediction = _query_table(case_dir, query, tuple(params))
    if per_prediction.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    if prediction_hashes is not None:
        per_prediction = per_prediction.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if per_prediction.is_empty():
            return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    in_window = {
        h: canonical_coverage_days(case_study, label, split, h, case_dir)
        for h in per_prediction["prediction_hash"].unique().to_list()
    }
    bar = _canonical_family_coverage_bar(
        case_study,
        label,
        split,
        case_dir,
        prediction_hashes=prediction_hashes,
    )
    per_prediction = per_prediction.with_columns(
        pl.col("prediction_hash").replace_strict(in_window, default=None).alias("_in_window_days"),
        pl.col("family").replace_strict(bar, default=None).alias("_family_bar"),
    ).filter(pl.col("_in_window_days").is_not_null())
    if per_prediction.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    per_prediction = per_prediction.filter(pl.col("_in_window_days") == pl.col("_family_bar")).drop(
        "_in_window_days", "_family_bar"
    )

    cap = top_n_cap(top_n)
    top_cfgs = (
        per_prediction.group_by(["family", "config_name"])
        .agg(pl.col("sharpe").max().alias("_best"))
        .sort("_best", descending=True)
    )
    if cap is not None:
        top_cfgs = top_cfgs.head(cap)
    top_cfgs = top_cfgs.select(["family", "config_name"])
    ranked = (
        # `nulls_equal` 与原始路径的 `pp.config_name IS tc.config_name` 一致（见
        # `_resolve_best_predictions`）。`config_name` 允许为空，group_by 会保留空值分组；若用
        # 默认的内连接，该分组的所有行都会被删除，导致即使该模型族的 Sharpe 最高，也会在排序中
        # 被静默移除。
        per_prediction.join(top_cfgs, on=["family", "config_name"], how="inner", nulls_equal=True)
        .sort(["sharpe", "checkpoint_value"], descending=[True, True])
        .with_columns(pl.int_range(pl.len()).over(["family", "config_name"]).alias("_rn"))
        .filter(pl.col("_rn") < max(1, int(checkpoints_per_config)))
        .drop("_rn")
        .sort("sharpe", descending=True)
    )
    df = ranked.select(
        "prediction_hash",
        "training_hash",
        "family",
        "config_name",
        "label",
        "split",
        "checkpoint_value",
        "sharpe",
    )
    df = _finalize_predictions_frame(df, case_study, case_dir)
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    return df


def resolve_best_predictions(
    case_study: str,
    label: str,
    *,
    split: str | None,
    top_n: int = 10,
    stage: str = "signal",
    chapter_filter: str | None = None,
    universe_filter: str | None = None,
    case_dir: Path | None = None,
    checkpoints_per_config: int = 1,
    coverage_window: str = "raw",
    prediction_hashes: set[str] | None = None,
    backtest_hashes: set[str] | None = None,
):
    """返回指定阶段按回测 Sharpe 排名的前 N 个预测哈希。

    连接 backtest_metrics（Sharpe）、backtest_runs、prediction_sets 和 training_runs，并按
    ``stage`` 列筛选。

    参数
    ----------
    case_study : str
        案例研究标识符。
    label : str
        用于筛选训练运行的标签。
    split : str or None
        必填。章节流程中的配置/成本/风险阶段应传入 "validation"，表示验证集血缘；进行严格的
        样本外评估时应传入 "holdout"；仅在有意混合不同数据划分的审计查询中才传入 ``None``。
        混合划分会静默地优先选中留出集预测，而非验证集预测，导致章节说明中的配置/成本/风险行
        变成 NULL。
    top_n : int
        返回的顶级模型配置数。计数单位是不同的 ``(family, config_name)``，而非预测集：当
        ``checkpoints_per_config > 1`` 时，数据框行数会超过 ``top_n``。
    stage : str
        用于筛选的流水线阶段："signal"、"allocation" 等。
    chapter_filter : str, optional
        按章节筛选（例如 "ch16"）；函数内部会将其转换为阶段。
    universe_filter : str, optional
        只在声明了此总体的回测中对各预测排名。``None``（默认值）表示使用全部回测；若案例研究
        扫描多个总体，这会将其混在一起。``"full"`` 选择未声明筛选条件的记录；见
        ``_universe_filter_clause``。
    case_dir : Path, optional
        覆盖案例研究目录。
    checkpoints_per_config : int
        每个继续评估的配置贡献多少个检查点，按最佳者优先排列。
    coverage_window : str
        "raw"（默认值）：通过 ``full_coverage_prediction_sql`` 比较已存的 ``ic_n_days``；
        所有现有调用方的行为不变。"canonical"：从每个预测集的 parquet 重算覆盖率，并限定在
        ``canonical_window(case_study, label, split)`` 范围内。当案例研究的预测集早于规范窗口
        变更，且不同候选的 ``ic_n_days`` 差异仅由窗口外日期造成时使用。必须提供 ``split``。
    prediction_hashes : set[str], optional
        在配置和检查点排名前，将符合资格的集合限制为这些预测身份。
    backtest_hashes : set[str], optional
        限制各预测用于排名的 Sharpe 回测身份。通常这些身份就是前一阶段发布的候选集成员。
        ``prediction_hashes`` 无法代替此筛选：注册表不可变，因此有效预测若在改变入场网格或引擎
        配置后重新扫描，仍会保留已退役的回测；对所有历史回测取 ``MAX(sharpe)`` 会用当前结果
        中不存在的数值为配置排名。只限制预测身份也无法解决这一问题，因为过期回测行仍属于当前
        有效预测。

    返回
    -------
    pl.DataFrame
        列：prediction_hash、training_hash、family、config_name、source、label、split、
        sharpe、predictions_path
    """
    import polars as pl

    if coverage_window == "canonical":
        return _resolve_best_predictions_canonical(
            case_study,
            label,
            split=split,
            top_n=top_n,
            stage=stage,
            chapter_filter=chapter_filter,
            universe_filter=universe_filter,
            case_dir=case_dir,
            checkpoints_per_config=checkpoints_per_config,
            prediction_hashes=prediction_hashes,
            backtest_hashes=backtest_hashes,
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    # 查找前 N 个互不重复的模型配置，每个配置保留其最佳的 ``checkpoints_per_config`` 个检查点。
    #
    # 单个模型配置（例如 latent_factors/sae）可能对应多个预测哈希，即每个检查点 epoch 一个。
    # 若不去重，前 N 项可能被同一模型的不同检查点占满，掩盖模型多样性。
    #
    # 分三个阶段处理：
    #   1. per_prediction：每个 prediction_hash 保留最佳 Sharpe
    #   2. top_configs：按 (family, config_name) 的最佳 Sharpe 排序，取前 top_n 个配置
    #   3. ranked：对每个继续参与排序的配置，保留其最佳 N 个检查点
    #
    # 优先使用 stage 列；对尚未迁移的数据库，回退到 spec_json LIKE 查询。
    stage_clause, stage_params = _stage_filter_clause(stage, chapter_filter)
    exclude_clause, exclude_params = excluded_family_sql(case_study, "t.family")
    degenerate_clause = degenerate_prediction_sql("p.prediction_hash")
    population_cte = ""
    population_clause = ""
    coverage_clause = full_coverage_prediction_sql("p", "t", "pm")

    split_clause = ""
    params: list[str] = []
    if prediction_hashes is not None:
        population_cte = "population_members(prediction_hash) AS (SELECT value FROM json_each(?)),"
        population_clause = (
            "AND p.prediction_hash IN (SELECT prediction_hash FROM population_members)"
        )
        coverage_clause = full_coverage_prediction_sql(
            "p",
            "t",
            "pm",
            population_subquery="SELECT prediction_hash FROM population_members",
        )
        params.append(json.dumps(sorted(prediction_hashes)))
    backtest_cte = ""
    backtest_clause = ""
    if backtest_hashes is not None:
        # 第二个 CTE；由于 CTE 按此顺序生成，它的参数也第二个绑定。此处筛选的是 BACKTEST 侧，
        # 而非预测侧：二者解决不同问题，只有这种筛选能排除仍属当前预测、但已退役的扫描结果。
        backtest_cte = "backtest_members(backtest_hash) AS (SELECT value FROM json_each(?)),"
        backtest_clause = "AND b.backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
        params.append(json.dumps(sorted(backtest_hashes)))
        if prediction_hashes is None:
            # 资格门槛也必须随范围限制而调整，否则这个限制反而有害无益。
            # `full_coverage_prediction_sql` 会保留 `ic_n_days` 达到各自 (split, family, label) 最大值
            # 的记录。若在所有历史身份上计算最大值，一个已退役且覆盖率更高的预测可能会设定出命名总体
            # 中任何成员都达不到的门槛，导致查询无结果。将范围限定为这些回测背后的预测后，门槛就会
            # 与当前候选的最佳覆盖率一致。若调用方显式提供 `prediction_hashes`，则由其限定门槛，
            # 因为此时总体本身就是调用方指定的。
            coverage_clause = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery=(
                    "SELECT prediction_hash FROM backtest_runs "
                    "WHERE backtest_hash IN (SELECT backtest_hash FROM backtest_members)"
                ),
            )
    params.extend([label, *stage_params, *exclude_params])
    if split:
        split_clause = "AND p.split = ?"
        params.append(split)
    universe_clause, universe_params = _universe_filter_clause(universe_filter)
    params.extend(universe_params)
    cap = top_n_cap(top_n)
    params.append(str(_SQL_NO_LIMIT if cap is None else cap))
    params.append(str(max(1, int(checkpoints_per_config))))

    query = f"""
        WITH {population_cte}{backtest_cte}
        per_prediction AS (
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
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE t.label = ?
              {stage_clause}
              {exclude_clause}
              {degenerate_clause}
              {coverage_clause}
              {split_clause}
              {universe_clause}
              {population_clause}
              {backtest_clause}
            GROUP BY p.prediction_hash
        ),
        top_configs AS (
            -- The advancing model configs, ranked by their best checkpoint's Sharpe
            SELECT family, config_name
            FROM per_prediction
            GROUP BY family, config_name
            ORDER BY MAX(sharpe) DESC
            LIMIT ?
        ),
        ranked AS (
            -- Rank checkpoints within each advancing config, best first
            SELECT pp.*,
                ROW_NUMBER() OVER (
                    PARTITION BY pp.family, pp.config_name
                    ORDER BY pp.sharpe DESC, pp.checkpoint_value DESC
                ) AS rn
            FROM per_prediction pp
            JOIN top_configs tc
              ON pp.family = tc.family
             AND pp.config_name IS tc.config_name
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
        FROM ranked
        WHERE rn <= CAST(? AS INTEGER)
        ORDER BY sharpe DESC
    """

    df = _query_table(case_dir, query, tuple(params))
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)
    df = _finalize_predictions_frame(df, case_study, case_dir)
    if df.is_empty():
        return pl.DataFrame(schema=_BEST_PREDICTIONS_SCHEMA)

    return df


def _resolve_best_backtest_runs_canonical(
    case_study: str,
    label: str,
    *,
    split: str | None,
    stage: str | None,
    chapter: str | None,
    top_n: int,
    case_dir: Path | None,
    prediction_hashes: set[str] | None,
):
    """``resolve_best_backtest_runs(coverage_window="canonical")`` 模式。

    与 ``_resolve_best_predictions_canonical`` 采用相同的替代方式：移除
    ``full_coverage_prediction_sql``，改为在 Python 中使用 ``canonical_coverage_days``
    重新筛选。
    """
    import polars as pl

    if not split:
        raise ValueError("coverage_window='canonical' requires an explicit split")

    if case_dir is None:
        case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame()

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
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {exclude_clause}
          {stage_clause}
          {degenerate_clause}
          AND p.split = ?
    """
    df = _query_table(case_dir, query, tuple([label] + exclude_params + stage_params + [split]))
    if df.is_empty():
        return df
    if prediction_hashes is not None:
        df = df.filter(pl.col("prediction_hash").is_in(prediction_hashes))
        if df.is_empty():
            return df

    in_window = {
        h: canonical_coverage_days(case_study, label, split, h, case_dir)
        for h in df["prediction_hash"].unique().to_list()
    }
    bar = _canonical_family_coverage_bar(
        case_study,
        label,
        split,
        case_dir,
        prediction_hashes=prediction_hashes,
    )
    df = df.with_columns(
        pl.col("prediction_hash").replace_strict(in_window, default=None).alias("_in_window_days"),
        pl.col("family").replace_strict(bar, default=None).alias("_family_bar"),
    ).filter(pl.col("_in_window_days").is_not_null())
    if df.is_empty():
        return df
    df = df.filter(pl.col("_in_window_days") == pl.col("_family_bar")).drop(
        "_in_window_days", "_family_bar"
    )

    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    existing = _existing_prediction_hashes(case_dir)
    if existing is not None:
        df = df.filter(pl.col("prediction_hash").is_in(list(existing)))

    df = df.sort("sharpe", descending=True)
    cap = top_n_cap(top_n)
    if cap is not None:
        df = df.head(cap)
    return df.select("backtest_hash", "prediction_hash", "spec_json", "sharpe")


def resolve_best_backtest_runs(
    case_study: str,
    label: str,
    *,
    split: str | None,
    stage: str | None = None,
    chapter: str | None = None,
    top_n: int = 3,
    case_dir: Path | None = None,
    coverage_window: str = "raw",
    prediction_hashes: set[str] | None = None,
):
    """返回指定阶段按 Sharpe 排名的前 N 个回测运行。

    第 18 章和第 19 章使用此函数，从资产配置阶段选出表现最佳的预测与配置器组合。

    参数
    ----------
    case_study : str
        案例研究标识符。
    label : str
        用于筛选的标签。
    split : str or None
        必填。章节流程中的成本/风险阶段应传入 "validation"，表示验证集血缘；进行严格的样本外
        评估时应传入 "holdout"；仅在有意混合不同数据划分的审计查询中才传入 ``None``。设为必填
        的问题背景见 ``resolve_best_predictions``。
    stage : str, optional
        流水线阶段："signal"、"allocation"、"cost_sensitivity"、"risk_overlay"。
    chapter : str, optional
        **已弃用。** 旧版章节标签（例如 "ch17"）。提供 ``stage`` 时会忽略此参数。
    top_n : int
        返回的头部回测数。
    case_dir : Path, optional
        覆盖案例研究目录。
    coverage_window : str
        参见 ``resolve_best_predictions``。"raw"（默认值）保持原有行为；"canonical" 必须
        显式指定 ``split``。
    prediction_hashes : set[str], optional
        在覆盖率筛选和排名前，将符合资格的集合限定为这些预测身份。

    Returns
    -------
    pl.DataFrame
        列：backtest_hash、prediction_hash、spec_json、sharpe
    """
    import polars as pl

    if coverage_window == "canonical":
        return _resolve_best_backtest_runs_canonical(
            case_study,
            label,
            split=split,
            stage=stage,
            chapter=chapter,
            top_n=top_n,
            case_dir=case_dir,
            prediction_hashes=prediction_hashes,
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db_path = _registry_db_path(case_dir)
    if not db_path.exists():
        logger.warning("No registry.db found for '%s'", case_study)
        return pl.DataFrame()

    # 将章节映射为阶段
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
    population_cte = ""
    population_clause = ""
    coverage_clause = full_coverage_prediction_sql("p", "t", "pm")

    split_clause = ""
    split_params: list[str] = []
    if split:
        split_clause = "AND p.split = ?"
        split_params = [split]

    params: list[str] = []
    if prediction_hashes is not None:
        population_cte = (
            "WITH population_members(prediction_hash) AS (SELECT value FROM json_each(?))"
        )
        population_clause = (
            "AND p.prediction_hash IN (SELECT prediction_hash FROM population_members)"
        )
        coverage_clause = full_coverage_prediction_sql(
            "p",
            "t",
            "pm",
            population_subquery="SELECT prediction_hash FROM population_members",
        )
        params.append(json.dumps(sorted(prediction_hashes)))
    cap = top_n_cap(top_n)
    params.extend(
        [
            label,
            *exclude_params,
            *stage_params,
            *split_params,
            str(_SQL_NO_LIMIT if cap is None else cap),
        ]
    )

    query = f"""
        {population_cte}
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
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          {exclude_clause}
          {stage_clause}
          {degenerate_clause}
          {coverage_clause}
          {split_clause}
          {population_clause}
        ORDER BY bm.sharpe DESC
        LIMIT ?
    """
    df = _query_table(
        case_dir,
        query,
        tuple(params),
    )
    if df.is_empty():
        return df
    df = filter_active_model_rows(df, case_study)
    if df.is_empty():
        return df

    # 筛选确有预测文件的记录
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
    """加载指定案例研究的 ``backtest_paired_metrics`` 记录。

    可选按 ``challenger_hash`` 和/或 ``benchmark_kind`` 筛选。若无匹配记录，则返回空的
    Polars DataFrame。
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
    """为已有 backtest_runs 记录回填 ``stage`` 列。

    对每条 ``stage IS NULL`` 的记录，从 spec_json 推断阶段：
      - 包含 "chapter":"ch19" 或风险规则 -> risk_overlay
      - 包含 "chapter":"ch18" -> cost_sensitivity
      - 包含 "chapter":"ch17" 或 allocation 键 -> allocation
      - 其他情况 -> signal

    参数
    ----------
    case_study : str, optional
        要回填的单个案例研究。若为 None，则回填所有案例研究。

    返回
    -------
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
            # 检查 stage 列是否存在（_open_registry 中的 CREATE TABLE IF NOT EXISTS 应已添加该列）。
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
