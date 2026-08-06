"""实验 registry 的存储、schema 与文件系统辅助函数。"""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .specs import _validate_spec, canonical_json, training_hash_from_spec

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
UTC = UTC

# ---------------------------------------------------------------------------
# 数据库模式
# ---------------------------------------------------------------------------

REGISTRY_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS training_runs (
    training_hash     TEXT PRIMARY KEY,
    family            TEXT NOT NULL,
    label             TEXT NOT NULL,
    config_name       TEXT,
    spec_json         TEXT,
    created_at        TEXT NOT NULL,
    git_commit        TEXT,
    entry_point       TEXT,
    started_at        TEXT,
    elapsed_s         REAL
);

CREATE INDEX IF NOT EXISTS idx_training_family_label ON training_runs(family, label);
CREATE INDEX IF NOT EXISTS idx_training_config_name ON training_runs(config_name);

CREATE TABLE IF NOT EXISTS prediction_sets (
    prediction_hash     TEXT PRIMARY KEY,
    training_hash       TEXT NOT NULL REFERENCES training_runs(training_hash),
    checkpoint_value    INTEGER,
    checkpoint_kind     TEXT,
    split               TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pred_training ON prediction_sets(training_hash);
CREATE INDEX IF NOT EXISTS idx_pred_split ON prediction_sets(split);

CREATE TABLE IF NOT EXISTS prediction_metrics (
    prediction_hash  TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
    computed_at      TEXT NOT NULL,
    ic_mean REAL, ic_std REAL, ic_t REAL, n_folds REAL,
    pct_positive REAL, task_type TEXT,
    accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
    log_loss REAL, brier_score REAL
);

CREATE TABLE IF NOT EXISTS fold_metrics (
    prediction_hash  TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
    fold_id          INTEGER NOT NULL,
    computed_at      TEXT NOT NULL,
    ic REAL, ic_std REAL, n_entities REAL,
    rmse REAL, mae REAL,
    accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
    log_loss REAL, brier_score REAL,
    "auc_class_-1" REAL, auc_class_0 REAL, auc_class_1 REAL,
    PRIMARY KEY (prediction_hash, fold_id)
);

CREATE INDEX IF NOT EXISTS idx_fold_metrics_pred ON fold_metrics(prediction_hash);

CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_hash    TEXT PRIMARY KEY,
    prediction_hash  TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
    spec_json        TEXT,
    stage            TEXT,
    created_at       TEXT NOT NULL,
    git_commit       TEXT,
    started_at       TEXT,
    elapsed_s        REAL
);

CREATE INDEX IF NOT EXISTS idx_backtest_pred ON backtest_runs(prediction_hash);
CREATE INDEX IF NOT EXISTS idx_backtest_stage ON backtest_runs(stage);

CREATE TABLE IF NOT EXISTS backtest_metrics (
    backtest_hash    TEXT PRIMARY KEY REFERENCES backtest_runs(backtest_hash),
    computed_at      TEXT NOT NULL,
    sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
    cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
    tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
    var_95 REAL, cvar_95 REAL, n_periods REAL,
    num_trades REAL, total_commission REAL, total_slippage REAL, avg_turnover REAL
);

CREATE TABLE IF NOT EXISTS backtest_fold_metrics (
    backtest_hash    TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
    fold_id          INTEGER NOT NULL,
    computed_at      TEXT NOT NULL,
    sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
    cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
    tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
    var_95 REAL, cvar_95 REAL, n_days REAL,
    PRIMARY KEY (backtest_hash, fold_id)
);

CREATE INDEX IF NOT EXISTS idx_bt_fold_metrics ON backtest_fold_metrics(backtest_hash);

CREATE TABLE IF NOT EXISTS causal_runs (
    causal_hash      TEXT PRIMARY KEY,
    label            TEXT NOT NULL,
    treatment        TEXT,
    confounders_json TEXT,
    embargo          INTEGER,
    n_folds          INTEGER,
    n_obs            INTEGER,
    dml_effect       REAL,
    dml_se_hac       REAL,
    p_value_hac      REAL,
    naive_effect     REAL,
    confounding_bias_pct REAL,
    refutation_p     REAL,
    spec_json        TEXT,
    notebook         TEXT,
    started_at       TEXT,
    elapsed_s        REAL,
    git_commit       TEXT,
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_causal_label ON causal_runs(label);

CREATE TABLE IF NOT EXISTS backtest_paired_metrics (
    challenger_hash       TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
    benchmark_hash        TEXT NOT NULL,
    benchmark_kind        TEXT,
    periods_per_year      INTEGER,
    bootstrap_block_length INTEGER,
    bootstrap_n           INTEGER,
    sharpe_diff           REAL,
    sharpe_diff_ci95_lo   REAL,
    sharpe_diff_ci95_hi   REAL,
    ret_diff              REAL,
    ret_diff_ci95_lo      REAL,
    ret_diff_ci95_hi      REAL,
    max_dd_diff           REAL,
    max_dd_diff_ci95_lo   REAL,
    max_dd_diff_ci95_hi   REAL,
    info_ratio            REAL,
    info_ratio_ci95_lo    REAL,
    info_ratio_ci95_hi    REAL,
    prob_challenger_wins  REAL,
    p_value               REAL,
    computed_at           TEXT NOT NULL,
    PRIMARY KEY (challenger_hash, benchmark_hash)
);

CREATE INDEX IF NOT EXISTS idx_paired_challenger ON backtest_paired_metrics(challenger_hash);
CREATE INDEX IF NOT EXISTS idx_paired_kind ON backtest_paired_metrics(benchmark_kind);

CREATE TABLE IF NOT EXISTS cohort_metrics (
    cohort_type   TEXT NOT NULL,
    stage         TEXT,
    label         TEXT NOT NULL,
    family        TEXT,
    leader_hash   TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
    k_variants                  INTEGER NOT NULL,
    periods_per_year            REAL NOT NULL,
    computed_at                 TEXT NOT NULL,
    n_trials_effective_mp       REAL,
    n_trials_effective_er       REAL,
    dsr_raw                     REAL, dsr_raw_pvalue REAL,
    expected_max_sharpe_raw     REAL, min_trl_periods_raw REAL,
    dsr_mp                      REAL, dsr_mp_pvalue  REAL,
    expected_max_sharpe_mp      REAL, min_trl_periods_mp  REAL,
    dsr_er                      REAL, dsr_er_pvalue  REAL,
    expected_max_sharpe_er      REAL, min_trl_periods_er  REAL,
    ras_leader                  REAL,
    ras_complexity              REAL,
    ras_n_strategies            REAL,
    ras_pvalue                  REAL,
    reality_check_pvalue        REAL,
    reality_check_statistic     REAL,
    reality_check_k             REAL,
    pbo                         REAL,
    pbo_n_combinations          REAL,
    pbo_median_oos_rank         REAL,
    pbo_mean_degradation        REAL,
    pbo_n_folds                 REAL,
    leader_sharpe               REAL,
    leader_sortino              REAL,
    leader_min_trl              REAL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cohort_unique
    ON cohort_metrics(cohort_type, COALESCE(stage, ''), label, COALESCE(family, ''));
CREATE INDEX IF NOT EXISTS idx_cohort_leader ON cohort_metrics(leader_hash);
"""


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _git_hash() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


VALID_STAGES = {"signal", "allocation", "cost_sensitivity", "risk_overlay"}


def _stage_filter_clause(
    stage: str | None, chapter_filter: str | None = None
) -> tuple[str, list[str]]:
    """构建用于 stage 过滤的 SQL WHERE 子句片段。

    使用参数化查询，返回 (clause, params)。
    """
    if stage:
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage {stage!r}, expected one of {VALID_STAGES}")
        return "AND b.stage = ?", [stage]

    if chapter_filter:
        pattern = f'%"chapter":"{chapter_filter}"%'
        return "AND b.spec_json LIKE ?", [pattern]
    return "AND b.stage = 'signal'", []


def _infer_stage(
    spec: dict,
    *,
    case_dir: Path | None = None,
    prediction_hash: str | None = None,
) -> str:
    """根据 strategy_spec 内容推断流水线阶段。

    同时提供 ``case_dir`` 和 ``prediction_hash`` 时，还会检查
    ``prediction_sets.split``。若预测属于 ``split='holdout'``，无论 spec 内容如何，
    stage 都强制设为 ``'holdout'``。这样即使 rank-1 lineage 继续进入 allocation 或
    risk_overlay 阶段策略，也能统一通过 ``stage='holdout'`` 识别 holdout 回测。
    """
    if case_dir is not None and prediction_hash is not None:
        try:
            db = sqlite3.connect(_registry_db_path(case_dir))
            try:
                row = db.execute(
                    "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
                    (prediction_hash,),
                ).fetchone()
            finally:
                db.close()
            if row is not None and row[0] == "holdout":
                return "holdout"
        except sqlite3.DatabaseError:
            # Registry 尚未初始化，继续根据 spec 推断
            pass
    strategy = spec.get("strategy", spec)
    risk = strategy.get("risk", {})
    if risk and risk.get("name") != "baseline":
        return "risk_overlay"
    # 成本敏感性：显式 chapter tag 为 ch18；否则应由调用方明确设置
    chapter = spec.get("chapter", "")
    if chapter == "ch18":
        return "cost_sensitivity"
    if "allocation" in strategy:
        alloc = strategy["allocation"]
        if isinstance(alloc, dict) and alloc.get("method", "equal_weight") != "equal_weight":
            return "allocation"
    return "signal"


# ---------------------------------------------------------------------------
# 路径辅助函数
# ---------------------------------------------------------------------------


def _case_dir(case_study: str) -> Path:
    """解析案例目录，并遵循 ML4T_OUTPUT_DIR 设置。"""
    from utils.paths import get_case_study_dir

    return get_case_study_dir(case_study)


def _run_log_dir(case_dir: Path) -> Path:
    return case_dir / "run_log"


def _registry_db_path(case_dir: Path) -> Path:
    return _run_log_dir(case_dir) / "registry.db"


def _training_dir(case_dir: Path, t_hash: str) -> Path:
    return _run_log_dir(case_dir) / "training" / t_hash


def get_training_dir(case_study: str, spec: dict) -> Path:
    """预先计算指定 spec 的训练工件目录。

    应在训练前使用该函数获取 save_dir，使 booster、系数、学习曲线等模型工件
    直接写入 registry。

    用法::

        spec = build_training_spec("gbm", "default_mse", "fwd_ret_21d", ...)
        train_dir = get_training_dir("etfs", spec)
        result = train_gbm_config(config, folds, save_dir=train_dir, ...)
        register_training_run("etfs", spec=spec)  # 写入 spec.json，booster 已就位

    返回
    ----
    Path
        该 spec 对应的 ``run_log/training/{hash}/``。
    """
    spec = _validate_spec(spec)
    t_hash = training_hash_from_spec(spec)
    case_dir = _case_dir(case_study)
    d = _training_dir(case_dir, t_hash)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prediction_dir(case_dir: Path, p_hash: str) -> Path:
    return _run_log_dir(case_dir) / "predictions" / p_hash


def _backtest_dir(case_dir: Path, b_hash: str) -> Path:
    return _run_log_dir(case_dir) / "backtest" / b_hash


# ---------------------------------------------------------------------------
# 数据库连接与迁移
# ---------------------------------------------------------------------------


def _open_registry(case_dir: Path) -> sqlite3.Connection:
    db_path = _registry_db_path(case_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # 容许并发写入，例如并行 backfill，或 notebook 与脚本同时写同一 registry
    # SQLite driver timeout 设为 120 秒，服务端 busy_timeout 设为 60 秒；
    # 若不设置，短暂写冲突也会立即抛出 "database is locked"
    db = sqlite3.connect(str(db_path), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    # 执行 CREATE TABLE IF NOT EXISTS 前先迁移现有数据库
    _migrate_registry(db)
    db.executescript(REGISTRY_SCHEMA_SQL)
    return db


def _table_has_column(db: sqlite3.Connection, table: str, column: str) -> bool:
    """检查数据表是否包含指定列。"""
    return column in {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def _migrate_registry(db: sqlite3.Connection) -> None:
    """对现有 registry 应用增量 schema 迁移。"""
    # 检查 backtest_runs 表是否存在
    tables = {
        row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "backtest_runs" not in tables:
        return  # 新数据库将由 schema 脚本创建全部对象

    # 迁移 1：为 backtest_runs 添加 stage 列
    cols = {row[1] for row in db.execute("PRAGMA table_info(backtest_runs)").fetchall()}
    if "stage" not in cols:
        db.execute("ALTER TABLE backtest_runs ADD COLUMN stage TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS idx_backtest_stage ON backtest_runs(stage)")

    # 迁移 2：为 training_runs 添加 runtime 列
    if "training_runs" in tables:
        tr_cols = {row[1] for row in db.execute("PRAGMA table_info(training_runs)").fetchall()}
        if "started_at" not in tr_cols:
            db.execute("ALTER TABLE training_runs ADD COLUMN started_at TEXT")
        if "elapsed_s" not in tr_cols:
            db.execute("ALTER TABLE training_runs ADD COLUMN elapsed_s REAL")

    # 迁移 2b：为 backtest_runs 添加 runtime 列
    if "started_at" not in cols:
        db.execute("ALTER TABLE backtest_runs ADD COLUMN started_at TEXT")
    if "elapsed_s" not in cols:
        db.execute("ALTER TABLE backtest_runs ADD COLUMN elapsed_s REAL")

    # 迁移 3：指标表由长格式转为宽格式
    if "prediction_metrics" in tables:
        pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
        if "metric" in pm_cols:
            _migrate_tall_to_wide(db)

    # 迁移 4：task_type 从数值（1.0 / 0.0）改为字符串
    # （"classification" / "regression"）。当前 schema 已为 TEXT，但旧行仍保留
    # float 编码；若不迁移，按 ``task_type = 'classification'`` 过滤会遗漏这些行
    if "prediction_metrics" in tables:
        pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
        if "task_type" in pm_cols:
            db.execute(
                "UPDATE prediction_metrics SET task_type = 'classification' "
                "WHERE task_type IN (1, 1.0, '1', '1.0')"
            )
            db.execute(
                "UPDATE prediction_metrics SET task_type = 'regression' "
                "WHERE task_type IN (0, 0.0, '0', '0.0')"
            )
    if "fold_metrics" in tables:
        fm_cols = {row[1] for row in db.execute("PRAGMA table_info(fold_metrics)").fetchall()}
        if "task_type" in fm_cols:
            db.execute(
                "UPDATE fold_metrics SET task_type = 'classification' "
                "WHERE task_type IN (1, 1.0, '1', '1.0')"
            )
            db.execute(
                "UPDATE fold_metrics SET task_type = 'regression' "
                "WHERE task_type IN (0, 0.0, '0', '0.0')"
            )

    db.commit()


# ---------------------------------------------------------------------------
# 迁移 3：从长格式（每行一个指标）pivot 为宽格式（每列一个指标）
# ---------------------------------------------------------------------------

_TALL_TO_WIDE_TABLES = {
    "prediction_metrics": {
        "key_cols": ["prediction_hash"],
        "metrics": [
            "ic_mean",
            "ic_std",
            "ic_t",
            "n_folds",
            "n_obs",
            "n_periods",
            "pct_positive",
            "task_type",
            "accuracy",
            "balanced_accuracy",
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
            "dml_effect",
            "dml_se_hac",
            "p_value_hac",
            "naive_effect",
            "confounding_bias_pct",
            "refutation_p",
            "ate",
            "ate_se",
        ],
    },
    "fold_metrics": {
        "key_cols": ["prediction_hash", "fold_id"],
        "metrics": [
            "ic",
            "ic_std",
            "n_periods",
            "n_obs",
            "n_entities",
            "rmse",
            "mae",
            "accuracy",
            "balanced_accuracy",
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
            "auc_class_-1",
            "auc_class_0",
            "auc_class_1",
        ],
    },
    "backtest_metrics": {
        "key_cols": ["backtest_hash"],
        "metrics": [
            "sharpe",
            "sortino",
            "total_return",
            "max_drawdown",
            "cagr",
            "volatility",
            "calmar",
            "omega",
            "stability",
            "tail_ratio",
            "win_rate",
            "kurtosis",
            "skewness",
            "var_95",
            "cvar_95",
            "n_periods",
            "num_trades",
            "total_commission",
            "total_slippage",
            "avg_turnover",
        ],
    },
    "backtest_fold_metrics": {
        "key_cols": ["backtest_hash", "fold_id"],
        "metrics": [
            "sharpe",
            "sortino",
            "total_return",
            "max_drawdown",
            "cagr",
            "volatility",
            "calmar",
            "omega",
            "stability",
            "tail_ratio",
            "win_rate",
            "kurtosis",
            "skewness",
            "var_95",
            "cvar_95",
            "n_days",
        ],
    },
}


def _migrate_tall_to_wide(db: sqlite3.Connection) -> None:
    """将 4 张指标表由长格式（每行一个指标）pivot 为宽格式（每列一个指标）。

    检测数据中不在预定义列表内的指标名称，并自动将其添加为列。
    """
    logger.info("Migrating metric tables from tall to wide format...")

    for table, spec in _TALL_TO_WIDE_TABLES.items():
        tall_table = f"_{table}_tall"
        key_cols = spec["key_cols"]
        known_metrics = spec["metrics"]

        # 检查数据表是否仍为长格式
        if not _table_has_column(db, table, "metric"):
            continue

        # 查找数据中不在预定义列表内的指标名称
        existing_metrics = {
            row[0] for row in db.execute(f"SELECT DISTINCT metric FROM {table}").fetchall()
        }
        extra_metrics = sorted(existing_metrics - set(known_metrics))
        all_metrics = known_metrics + extra_metrics

        # 重命名旧表
        db.execute(f"ALTER TABLE {table} RENAME TO {tall_table}")

        # 删除旧的用户创建索引，跳过不可删除的自动索引
        for idx_row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name=?",
            (tall_table,),
        ).fetchall():
            if not idx_row[0].startswith("sqlite_autoindex_"):
                db.execute(f"DROP INDEX IF EXISTS {idx_row[0]}")

        # 构建 pivot SELECT
        group_cols = ", ".join(key_cols)
        case_expressions = []
        for m in all_metrics:
            case_expressions.append(f"MAX(CASE WHEN metric = '{m}' THEN value END) AS \"{m}\"")

        insert_cols = key_cols + ["computed_at"] + [f'"{m}"' for m in all_metrics]
        insert_cols_str = ", ".join(insert_cols)

        pivot_sql = f"""
            INSERT INTO {table} ({insert_cols_str})
            SELECT {group_cols}, MAX(computed_at) AS computed_at,
                   {", ".join(case_expressions)}
            FROM {tall_table}
            GROUP BY {group_cols}
        """

        # 新宽表最终由 REGISTRY_SCHEMA_SQL 中的 schema 脚本创建，但需先添加附加指标列
        # _open_registry 会在迁移后执行 REGISTRY_SCHEMA_SQL，因此此处先使用已知列
        # 手动创建数据表
        _create_wide_table(db, table, key_cols, all_metrics)

        # Pivot 数据
        row_count_before = db.execute(f"SELECT COUNT(*) FROM {tall_table}").fetchone()[0]
        db.execute(pivot_sql)
        row_count_after = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        logger.info(f"  {table}: {row_count_before:,} tall rows → {row_count_after:,} wide rows")

        # 删除旧的长格式表
        db.execute(f"DROP TABLE {tall_table}")

    logger.info("Migration complete. Run VACUUM to reclaim space.")


def _create_wide_table(
    db: sqlite3.Connection,
    table: str,
    key_cols: list[str],
    metric_cols: list[str],
) -> None:
    """使用给定列创建宽格式指标表。"""
    # 构建列定义
    col_defs = []
    for kc in key_cols:
        if kc.endswith("_id"):
            col_defs.append(f"{kc} INTEGER NOT NULL")
        else:
            col_defs.append(f"{kc} TEXT NOT NULL")
    col_defs.append("computed_at TEXT NOT NULL")
    for m in metric_cols:
        col_defs.append(f'"{m}" REAL')

    pk_cols = ", ".join(key_cols)
    all_col_defs = ",\n    ".join(col_defs)

    sql = f"""CREATE TABLE IF NOT EXISTS {table} (
    {all_col_defs},
    PRIMARY KEY ({pk_cols})
)"""
    db.execute(sql)

    # 为 fold 表的第一个键列添加索引
    if len(key_cols) > 1:
        idx_name = f"idx_{table}_{key_cols[0].replace('_hash', '')}"
        db.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({key_cols[0]})")


# ---------------------------------------------------------------------------
# 文件 I/O 辅助函数
# ---------------------------------------------------------------------------


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def _save_parquet(path: Path, frame) -> None:
    """将 DataFrame 写入 parquet，并安全处理 pl.Object 列。

    Polars 无法将 ``pl.Object`` 类型列直接写入 parquet，因为 Object 是不透明的
    Python 对象，parquet 没有对应 schema。写入前，通过逐元素 ``str()`` 将所有
    Object 列转换为 ``pl.String``。这样，即使深度学习的学习曲线或训练日志中
    偶尔包含 Object 类型诊断列，写入操作仍保持幂等。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(frame, "write_parquet"):
        # Polars 路径
        try:
            import polars as _pl

            obj_cols = [c for c in frame.columns if frame[c].dtype == _pl.Object]
            if obj_cols:
                frame = frame.with_columns(
                    _pl.col(c).map_elements(str, return_dtype=_pl.String) for c in obj_cols
                )
        except ImportError:  # pragma: no cover
            pass
        frame.write_parquet(path)
    else:
        frame.to_parquet(path, index=False)


# ---------------------------------------------------------------------------
# fold 级增量持久化（防止异常中断丢失结果）
# ---------------------------------------------------------------------------


def flush_fold_predictions(
    incr_dir: Path,
    config_name: str,
    fold: int,
    checkpoint_preds: dict[int, np.ndarray],
    val_dates: np.ndarray,
    val_entities: np.ndarray | None,
    y_val: np.ndarray,
    date_col: str,
    entity_col: str,
) -> None:
    """将单个 fold 的检查点预测写入 parquet，防止异常中断时丢失结果。

    供 deep_learning、tabular_dl、darts_forecasting 运行器共用，并处理来自 pandas
    datetime 数组的 Object 类型日期列。
    """
    import numpy as np
    import polars as pl

    dates_series = pl.Series(date_col, val_dates)
    if dates_series.dtype == pl.Object:
        dates_series = dates_series.map_elements(str, return_dtype=pl.String).str.to_datetime(
            strict=False
        )

    frames = []
    for ep, preds in checkpoint_preds.items():
        n = len(preds)
        entities = val_entities if val_entities is not None else np.array(["unknown"] * n)
        df = pl.DataFrame(
            {
                date_col: dates_series,
                entity_col: entities,
                "y_true": y_val.astype(np.float64),
                "y_score": preds.astype(np.float64),
                "fold_id": np.full(n, fold, dtype=np.int32),
                "config": [config_name] * n,
                "epoch": np.full(n, ep, dtype=np.int32),
            }
        )
        frames.append(df)

    if frames:
        _save_parquet(incr_dir / f"{config_name}_fold{fold}.parquet", pl.concat(frames))


def flush_fold_training_log(
    log_dir: Path,
    config_name: str,
    fold: int,
    epoch_rows: list[dict],
) -> None:
    """将单个 fold 的逐 epoch 训练日志写入 parquet，防止异常中断时丢失结果。"""
    if not epoch_rows:
        return
    import polars as pl

    df = pl.DataFrame(epoch_rows)
    _save_parquet(log_dir / f"{config_name}_fold{fold}.parquet", df)


# ---------------------------------------------------------------------------
# 指标写入
# ---------------------------------------------------------------------------


def _upsert_wide_metrics(
    db: sqlite3.Connection,
    table: str,
    key_values: dict[str, object],
    metrics: dict[str, float],
    computed_at: str | None = None,
) -> None:
    """在宽格式指标表中插入或更新指标列。

    使用 SQLite 原生 UPSERT（``ON CONFLICT(key) DO UPDATE``），使部分写入保留
    未提供的列。通过 ``ALTER TABLE`` 自动将未知指标名添加为新列。
    """
    if not metrics:
        return
    if computed_at is None:
        computed_at = _utc_now()

    # 确保所有指标列存在，并记录其声明的 SQLite 类型，避免将字符串
    # 例如 ``task_type='regression'`` 盲目转换为 float
    col_types = {
        row[1]: (row[2] or "").upper()
        for row in db.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for metric_name, metric_value in metrics.items():
        if metric_name not in col_types:
            col_type = "TEXT" if isinstance(metric_value, str) else "REAL"
            db.execute(f'ALTER TABLE {table} ADD COLUMN "{metric_name}" {col_type}')
            col_types[metric_name] = col_type

    def _coerce(name: str, v):
        if v is None:
            return None
        if col_types.get(name, "REAL").startswith("TEXT"):
            return str(v)
            # 字符串写入非 TEXT 列时先尝试转换为 float，失败则原样传入
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                return v
        try:
            return float(v)
        except (TypeError, ValueError):
            return v

    insert_cols = list(key_values.keys()) + ["computed_at"] + list(metrics.keys())
    insert_vals = (
        list(key_values.values())
        + [computed_at]
        + [_coerce(name, v) for name, v in metrics.items()]
    )
    quoted_cols = ", ".join(f'"{c}"' for c in insert_cols)
    placeholders = ", ".join("?" for _ in insert_cols)

    # 冲突目标为调用方提供的主键列
    conflict_cols = ", ".join(f'"{c}"' for c in key_values.keys())
    update_clause = ", ".join(f'"{c}" = excluded."{c}"' for c in ["computed_at", *metrics.keys()])

    db.execute(
        f"INSERT INTO {table} ({quoted_cols}) VALUES ({placeholders}) "
        f"ON CONFLICT({conflict_cols}) DO UPDATE SET {update_clause}",
        insert_vals,
    )
