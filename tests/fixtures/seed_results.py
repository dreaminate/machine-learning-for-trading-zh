"""为测试输出目录生成最小结果 fixture。

下游笔记本需要：
1. results/*.json — 供部分下游比较使用的旧格式
2. run_log/registry.db — case_study_insights、model_analysis 和 backtest 笔记本通过 utils.case_study_analytics 查询的 SQLite registry
3. results/causal_dml.json — Ch15 因果分析结论
4. results/ch08_features.json、ch09_temporal.json — Ch08/09 摘要

所有 fixture 都使用符合模式要求的最小数据。只有目标文件不存在时才写入（真实上游运行结果优先）。
"""

import hashlib
import json
import sqlite3
import warnings
from pathlib import Path

import yaml

from case_studies.utils.registry.specs import IDENTITY_VERSION
from case_studies.utils.registry.store import _open_registry
from tests.fixture_registry import choose_reference_panel, panel_signature

REPO_ROOT = Path(__file__).parent.parent.parent
CS_ROOT = REPO_ROOT / "case_studies"

# 流水线中的所有模型家族
FAMILIES = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"]

# 各家族的代表性配置名称。Linear 有两项，以便 Ch26 能找到 lasso。
FAMILY_CONFIGS = {
    "linear": ["ridge_a1.0", "lasso_a0.01"],
    "gbm": ["lgb_default_mse"],
    "tabular_dl": ["tabm_s"],
    "deep_learning": ["lstm_64"],
    "latent_factors": ["pca_5"],
    "causal_dml": ["dml_linear"],
}

# 回测阶段（Ch16-19）
BACKTEST_STAGES = ["signal", "allocation", "cost_sensitivity", "risk_overlay"]

# 所有 fixture 条目的时间戳
FIXTURE_TS = "2026-01-01T00:00:00"


def _linear_fixture(label: str) -> dict:
    """最小的线性模型结果 JSON，仅满足下游 ``best_model`` 查询所需。"""
    return {
        "case_study_id": "fixture",
        "chapter": "ch11",
        "stage": f"linear_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "best_model": "ridge",
            "hpo_method": "grid",
            "models": {
                "ridge": {"ic_mean": 0.01, "ic_std": 0.005, "best_alpha": 1.0},
                "ols": {"ic_mean": 0.008, "ic_std": 0.006},
                "lasso": {"ic_mean": 0.009, "ic_std": 0.005, "best_alpha": 0.01},
            },
        },
    }


def _gbm_fixture(label: str) -> dict:
    """最小的 GBM 结果 JSON，仅满足下游 ``val_ic_mean`` 查询所需。"""
    return {
        "case_study_id": "fixture",
        "chapter": "ch12",
        "stage": f"gbm_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "device": "cpu",
            "num_boost_round": 5,
            "n_configs": 1,
            "best_config": "default_mse",
            "best_iteration": 5,
            "val_ic_mean": 0.015,
            "grid": {"default_mse": {"best_ic": 0.015, "best_iteration": 5}},
        },
    }


def _tabular_dl_fixture(label: str) -> dict:
    """最小的 TabDL 结果 JSON。"""
    return {
        "case_study_id": "fixture",
        "chapter": "ch12",
        "stage": f"tabular_dl_{label}",
        "timestamp": "2026-01-01T00:00:00",
        "git_commit": "fixture",
        "notebook": "fixture",
        "summary": {
            "n_folds": 2,
            "n_features": 10,
            "n_rows": 100,
            "primary_label": label,
            "label_column": "y",
            "val_ic_mean": 0.012,
            "best_config": "tabm_s",
        },
    }


def _make_hash(content: str) -> str:
    """为 fixture 数据生成确定性的 12 位哈希。"""
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def _migrate_long_to_wide(db_path: Path) -> None:
    """将 registry.db 指标表从长格式（metric/value 对）迁移为宽格式（每个指标一列）。

    旧版中间数据使用 EAV 风格的表：
      fold_metrics(prediction_hash, fold_id, metric, value, computed_at)
      backtest_metrics(backtest_hash, metric, value, detail_json, computed_at)

    生产代码使用宽格式表：
      fold_metrics(prediction_hash, fold_id, computed_at, ic, ic_std, rmse, ...)
      backtest_metrics(backtest_hash, computed_at, sharpe, sortino, ...)
    """
    db = sqlite3.connect(str(db_path))

    # --- 迁移 prediction_metrics ---
    pm_cols = {r[1] for r in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
    if "metric" in pm_cols and "ic_mean" not in pm_cols:
        rows = db.execute(
            "SELECT prediction_hash, metric, value, computed_at FROM prediction_metrics"
        ).fetchall()
        db.execute("DROP TABLE prediction_metrics")
        db.execute("""
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
                computed_at TEXT NOT NULL,
                ic_mean REAL, ic_std REAL, ic_t REAL, n_folds REAL, n_obs REAL,
                n_periods REAL, pct_positive REAL, task_type REAL,
                accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
                log_loss REAL, brier_score REAL
            )
        """)
        wide = {}
        for pred_hash, metric, value, computed_at in rows:
            if pred_hash not in wide:
                wide[pred_hash] = {"computed_at": computed_at}
            wide[pred_hash][metric] = value

        valid_cols = {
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
        }
        for pred_hash, vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (2 + len(cols_present)))
            col_names = ", ".join(["prediction_hash", "computed_at"] + cols_present)
            values = [pred_hash, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO prediction_metrics ({col_names}) VALUES ({placeholders})",
                values,
            )

    # --- 迁移 fold_metrics ---
    fm_cols = {r[1] for r in db.execute("PRAGMA table_info(fold_metrics)").fetchall()}
    if "metric" in fm_cols and "ic" not in fm_cols:
        rows = db.execute(
            "SELECT prediction_hash, fold_id, metric, value, computed_at FROM fold_metrics"
        ).fetchall()
        db.execute("DROP TABLE fold_metrics")
        db.execute("""
            CREATE TABLE fold_metrics (
                prediction_hash TEXT NOT NULL REFERENCES prediction_sets(prediction_hash),
                fold_id INTEGER NOT NULL, computed_at TEXT NOT NULL,
                ic REAL, ic_std REAL, n_periods REAL, n_obs REAL, n_entities REAL,
                rmse REAL, mae REAL,
                accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
                log_loss REAL, brier_score REAL,
                PRIMARY KEY (prediction_hash, fold_id)
            )
        """)
        # 将长格式转换为宽格式
        wide = {}
        for pred_hash, fold_id, metric, value, computed_at in rows:
            key = (pred_hash, fold_id)
            if key not in wide:
                wide[key] = {"computed_at": computed_at}
            wide[key][metric] = value

        valid_cols = {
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
        }
        for (pred_hash, fold_id), vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (3 + len(cols_present)))
            col_names = ", ".join(["prediction_hash", "fold_id", "computed_at"] + cols_present)
            values = [pred_hash, fold_id, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO fold_metrics ({col_names}) VALUES ({placeholders})", values
            )

    # --- 迁移 backtest_metrics ---
    bm_cols = {r[1] for r in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()}
    if "metric" in bm_cols and "sharpe" not in bm_cols:
        rows = db.execute(
            "SELECT backtest_hash, metric, value, computed_at FROM backtest_metrics"
        ).fetchall()
        db.execute("DROP TABLE backtest_metrics")
        db.execute("""
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY REFERENCES backtest_runs(backtest_hash),
                computed_at TEXT NOT NULL,
                sharpe REAL, sortino REAL, total_return REAL, max_drawdown REAL,
                cagr REAL, volatility REAL, calmar REAL, omega REAL, stability REAL,
                tail_ratio REAL, win_rate REAL, kurtosis REAL, skewness REAL,
                var_95 REAL, cvar_95 REAL, n_periods REAL,
                num_trades REAL, total_commission REAL, total_slippage REAL, avg_turnover REAL
            )
        """)
        # 将长格式转换为宽格式
        wide = {}
        for b_hash, metric, value, computed_at in rows:
            if b_hash not in wide:
                wide[b_hash] = {"computed_at": computed_at}
            wide[b_hash][metric] = value

        valid_cols = {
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
        }
        for b_hash, vals in wide.items():
            cols_present = [c for c in valid_cols if c in vals]
            placeholders = ", ".join(["?"] * (2 + len(cols_present)))
            col_names = ", ".join(["backtest_hash", "computed_at"] + cols_present)
            values = [b_hash, vals["computed_at"]] + [vals[c] for c in cols_present]
            db.execute(
                f"INSERT OR IGNORE INTO backtest_metrics ({col_names}) VALUES ({placeholders})",
                values,
            )

    # --- 迁移 backtest_fold_metrics（如果是长格式）---
    bfm_cols = {r[1] for r in db.execute("PRAGMA table_info(backtest_fold_metrics)").fetchall()}
    if "metric" in bfm_cols and "sharpe" not in bfm_cols:
        rows = db.execute(
            "SELECT backtest_hash, fold_id, metric, value, computed_at FROM backtest_fold_metrics"
        ).fetchall()
        db.execute("DROP TABLE backtest_fold_metrics")
        db.execute("""
            CREATE TABLE backtest_fold_metrics (
                backtest_hash TEXT NOT NULL REFERENCES backtest_runs(backtest_hash),
                fold_id INTEGER NOT NULL, metric TEXT NOT NULL,
                value REAL, computed_at TEXT NOT NULL,
                PRIMARY KEY (backtest_hash, fold_id, metric)
            )
        """)
        for row in rows:
            db.execute("INSERT OR IGNORE INTO backtest_fold_metrics VALUES (?,?,?,?,?)", row)

    db.commit()
    db.close()


def _add_cohort_metrics_table(db_path: Path) -> None:
    """将 cohort_metrics 和 backtest_paired_metrics 表添加到现有 test-data registry。

    模式与 case_studies/utils/registry/store.py 一致。两个表均从空表开始；消费者使用 LEFT JOIN / fetchall→pl.DataFrame，
    因此 CI 中留空即可。真实数据回填由 scripts/backfill_cohort_metrics.py 和 01_aggregate_synthesis 中的配对指标填充程序负责。
    """
    db = sqlite3.connect(str(db_path))
    db.executescript("""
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
    """)
    db.commit()
    db.close()


def _upgrade_seeded_registry(cs_dir: Path) -> None:
    """将从 test-data 复制来的 registry 升级到规范模式和身份版本。

    `_open_registry` 是生产代码打开任意 registry 时使用的函数：它会迁移旧 registry，接着运行 REGISTRY_SCHEMA_SQL，
    然后声明 uncertainty 列。这样，已发布 registry 缺少的表和列由真实运行中也会调用的同一段代码补齐，
    而不是由一份可能逐渐偏离的副本补齐。

    模式无法提供的是字段值。`identity_version` 出现之前写入的 registry 在该列中为 NULL，catalog 会将其视为 "legacy"，
    因此永远无法判为 complete；它也完全没有 coverage 行。这里只为缺少这些值的行回填，已记录身份的行保持不变。
    """
    db = _open_registry(cs_dir)
    try:
        db.execute(
            "UPDATE training_runs SET identity_version = ? WHERE identity_version IS NULL",
            (IDENTITY_VERSION,),
        )
        db.execute(
            "UPDATE training_runs SET execution_tier = 'canonical' WHERE execution_tier IS NULL"
        )
        uncovered = db.execute(
            """SELECT p.prediction_hash, COUNT(f.fold_id)
               FROM prediction_sets p
               LEFT JOIN fold_metrics f ON f.prediction_hash = p.prediction_hash
               WHERE p.prediction_hash NOT IN (SELECT prediction_hash FROM prediction_coverage)
               GROUP BY p.prediction_hash"""
        ).fetchall()
        for p_hash, n_folds in uncovered:
            # n_folds_expected 必须与实际存在的 fold_metrics 行数相等：catalog 会比较两者，
            # 因此如果此处写入常量，行就会因相反的原因被标为 incomplete。
            db.execute(
                """INSERT OR IGNORE INTO prediction_coverage
                   (prediction_hash, expected_key_digest, actual_key_digest,
                    n_expected, n_actual, n_duplicates, n_missing, n_extra,
                    n_null, n_non_finite, n_folds_expected, n_folds_actual,
                    schema_json, artifact_digest, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    p_hash,
                    _make_hash(f"keys/{p_hash}"),
                    _make_hash(f"keys/{p_hash}"),
                    100,
                    100,
                    0,
                    0,
                    0,
                    0,
                    0,
                    n_folds,
                    n_folds,
                    json.dumps({"symbol": "String", "timestamp": "Date"}),
                    # 使用空字符串，而不是 NULL：prediction_coverage.artifact_digest 为 NOT NULL，
                    # 在 INSERT OR IGNORE 下，NULL 会悄悄丢弃整行而不报错；最初的实现因此一行 coverage 都没写入，
                    # 却仍通过了断言存在 23 行的测试。
                    # `results.py:419` 使用 `if recorded_digest:` 检查，因此在下方步骤填入摘要前，"" 会被视为 "not recorded, backfill it"。
                    "",
                    "complete",
                ),
            )
        db.commit()
    finally:
        db.close()


def _seed_registry_db(cs_dir: Path, cs_id: str, primary_label: str) -> None:
    """创建最小的 registry.db，其中包含所有家族和阶段的条目。

    模式由生产代码使用的 `_open_registry` 提供，因此不会偏离规范模式。
    创建的条目可供 utils.case_study_analytics 和 utils.model_analysis 查询，避免运行时报错。
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if db_path.exists():
        try:
            _db = sqlite3.connect(str(db_path))
            cols = {r[1] for r in _db.execute("PRAGMA table_info(training_runs)").fetchall()}
            tables = {
                r[0]
                for r in _db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            bm_cols = {r[1] for r in _db.execute("PRAGMA table_info(backtest_metrics)").fetchall()}
            fm_cols = {r[1] for r in _db.execute("PRAGMA table_info(fold_metrics)").fetchall()}
            pm_cols = {
                r[1] for r in _db.execute("PRAGMA table_info(prediction_metrics)").fetchall()
            }
            _db.close()

            # 核心模式检查：training_runs 必须有 training_hash
            has_core = "training_hash" in cols
            # 宽格式指标检查
            bm_wide = "sharpe" in bm_cols
            fm_wide = "ic" in fm_cols
            pm_wide = "ic_mean" in pm_cols
            has_all_tables = (
                "fold_metrics" in tables
                and "backtest_runs" in tables
                and "cohort_metrics" in tables
            )

            if has_core and has_all_tables and bm_wide and fm_wide and pm_wide:
                # 此处不能直接返回。“完全是最新版本”只检查了人工挑选的五列，而 test-data 发布的九个 registry 都满足这五项，
                # 却仍缺少十三张表和两列。因此，#893 的首次修复没有改变任何结果：只有完全没有复制 registry 时才会执行下方的规范 DDL，
                # 而 conftest 并不会走这条路径。应将复制来的 registry 升级到完整模式。
                _upgrade_seeded_registry(cs_dir)
                return

            # 模式已存在但缺少 cohort_metrics——只添加该表，不重建整个 registry（保留已播种的行）。
            if has_core and "cohort_metrics" not in tables:
                _add_cohort_metrics_table(db_path)
                tables.add("cohort_metrics")
                has_all_tables = (
                    "fold_metrics" in tables
                    and "backtest_runs" in tables
                    and "cohort_metrics" in tables
                )
                if has_core and has_all_tables and bm_wide and fm_wide and pm_wide:
                    return

            if not has_core:
                # 旧模式（使用 run_id 而非 training_hash）——必须重建
                db_path.unlink()
            else:
                # 核心模式符合要求，但指标需要迁移
                if not bm_wide or not fm_wide or not pm_wide:
                    _migrate_long_to_wide(db_path)
                # 继续执行后续逻辑以补入缺失条目
        except Exception:
            db_path.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    db = _open_registry(cs_dir)
    # 直接使用规范模式，而不是重述一份副本。此处过去重复写了九条 CREATE TABLE 语句，docstring 还声称它们与 REGISTRY_SCHEMA_SQL
    # “完全一致”，却没有检查这一承诺。两者后来在十三张表（包括每张 research-boundary 表和 prediction_coverage）以及
    # training_runs.identity_version 上发生偏离，导致研究 API 的笔记本从一个看似完整的 fixture 中解析出空 catalog（#893）。

    # 各家族的 IC 值（合理排序：gbm > linear > dl > others）
    ic_values = {
        "linear": 0.018,
        "gbm": 0.025,
        "tabular_dl": 0.022,
        "deep_learning": 0.020,
        "latent_factors": 0.015,
        "causal_dml": 0.012,
    }

    # 为每个家族/配置插入训练运行、预测集和指标。
    # 所有标签都会插入（不只主标签），以便 Ch26 笔记本能找到 lasso/fwd_ret_1d 这样的配置与标签组合。
    best_pred_hash = None
    best_ic = -1.0
    all_labels = [primary_label]

    # 从 setup.yaml 获取变体标签
    setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
    if setup_path.exists():
        setup = yaml.safe_load(setup_path.read_text())
        variants = setup.get("labels", {}).get("variants", [])
        if isinstance(variants, list):
            for v in variants:
                name = v if isinstance(v, str) else v.get("name", "")
                if name and name not in all_labels:
                    all_labels.append(name)

    for family in FAMILIES:
        config_names = FAMILY_CONFIGS[family]
        for config_name in config_names:
            for label in all_labels:
                t_hash = _make_hash(f"{cs_id}/{family}/{config_name}/{label}")
                p_hash = _make_hash(f"pred/{t_hash}/validation")
                ic = ic_values.get(family, 0.01)

                spec = {"family": family, "config_name": config_name, "label": label}
                db.execute(
                    """INSERT OR IGNORE INTO training_runs
                       (training_hash, family, label, config_name, spec_json, created_at,
                        git_commit, entry_point, identity_version, execution_tier)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        t_hash,
                        family,
                        label,
                        config_name,
                        json.dumps(spec),
                        FIXTURE_TS,
                        "fixture",
                        "fixture",
                        # 若不写入此值，catalog 会将所有播种行视为 "legacy"，并判定为 incomplete；按当前 identity 筛选的笔记本因此看不到任何内容。
                        # 读取 IDENTITY_VERSION 而不是硬编码为 3，能让 fixture 自动跟随下一个版本更新，避免更新合入当天又悄悄回退为 legacy。
                        IDENTITY_VERSION,
                        "canonical",
                    ),
                )
                db.execute(
                    """INSERT OR IGNORE INTO prediction_sets
                       (prediction_hash, training_hash, checkpoint_value, checkpoint_kind, split, created_at)
                       VALUES (?,?,?,?,?,?)""",
                    (p_hash, t_hash, 100, "final", "validation", FIXTURE_TS),
                )
                db.execute(
                    """INSERT OR IGNORE INTO prediction_metrics
                       (prediction_hash, computed_at, ic_mean, ic_std, ic_t, n_folds)
                       VALUES (?,?,?,?,?,?)""",
                    (p_hash, FIXTURE_TS, ic, ic * 0.3, ic / (ic * 0.3), 2),
                )
                # Fold 指标（2 个 fold）——与生产模式一致的宽格式
                for fold_id in range(2):
                    fold_ic = ic + (0.002 if fold_id == 0 else -0.002)
                    db.execute(
                        """INSERT OR IGNORE INTO fold_metrics
                           (prediction_hash, fold_id, computed_at, ic, ic_std, n_entities, rmse, mae)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (
                            p_hash,
                            fold_id,
                            FIXTURE_TS,
                            fold_ic,
                            fold_ic * 0.3,
                            5,
                            0.05,
                            0.03,
                        ),
                    )

                # `complete` 是多个条件的合取（research/catalog.py:308-313）：身份版本有效、coverage 行标记为 complete、存在 prediction_metrics 行、
                # fold_metrics 与 n_folds_expected 一致，并且磁盘上存在对应产物。fixture 原先只提供了五项中的三项，因此每行都会被视为 partial。
                # 上方的两条 fold_metrics 行决定 n_folds_expected 应取的值；摘要则由写入产物的 _backfill_all_prediction_parquets 填入。
                db.execute(
                    """INSERT OR IGNORE INTO prediction_coverage
                       (prediction_hash, expected_key_digest, actual_key_digest,
                        n_expected, n_actual, n_duplicates, n_missing, n_extra,
                        n_null, n_non_finite, n_folds_expected, n_folds_actual,
                        schema_json, artifact_digest, status)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        p_hash,
                        _make_hash(f"keys/{p_hash}"),
                        _make_hash(f"keys/{p_hash}"),
                        100,
                        100,
                        0,
                        0,
                        0,
                        0,
                        0,
                        2,
                        2,
                        json.dumps({"symbol": "String", "timestamp": "Date"}),
                        # 使用空字符串，而不是 NULL：prediction_coverage.artifact_digest 为 NOT NULL；在 INSERT OR IGNORE 下，NULL 会悄悄丢弃整行而不报错。
                        # 最初版本因此一行 coverage 都没有写入，却仍通过了断言存在 23 行的测试。
                        # `results.py:419` 使用 `if recorded_digest:` 检查，因此在下方步骤填入摘要前，"" 会被视为 "not recorded, backfill it"。
                        "",
                        "complete",
                    ),
                )

                if label == primary_label and ic > best_ic:
                    best_ic = ic
                    best_pred_hash = p_hash

    # 为每个阶段插入回测运行记录（使用最佳模型的预测）
    if best_pred_hash:
        sharpe_by_stage = {
            "signal": 0.8,
            "allocation": 0.9,
            "cost_sensitivity": 0.7,
            "risk_overlay": 0.85,
        }
        for stage in BACKTEST_STAGES:
            b_hash = _make_hash(f"bt/{cs_id}/{stage}/{best_pred_hash}")
            spec = {
                "stage": stage,
                "prediction_hash": best_pred_hash,
                "chapter": f"ch{16 + BACKTEST_STAGES.index(stage)}",
                "signal": {"method": "equal_weight_top_k", "top_k": 5},
                "allocation": {"method": "equal_weight"},
                "costs": {"commission_bps": 5, "slippage_bps": 5},
                "execution": {"rebalance": "monthly"},
            }
            db.execute(
                """INSERT OR IGNORE INTO backtest_runs
                   (backtest_hash, prediction_hash, spec_json, stage, created_at, git_commit)
                   VALUES (?,?,?,?,?,?)""",
                (b_hash, best_pred_hash, json.dumps(spec), stage, FIXTURE_TS, "fixture"),
            )
            sharpe = sharpe_by_stage.get(stage, 0.5)
            db.execute(
                """INSERT OR IGNORE INTO backtest_metrics
                   (backtest_hash, computed_at, sharpe, sortino, total_return,
                    max_drawdown, cagr, volatility, calmar, n_periods)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    b_hash,
                    FIXTURE_TS,
                    sharpe,
                    sharpe * 1.2,
                    sharpe * 0.1,
                    -0.15,
                    sharpe * 0.05,
                    0.12,
                    sharpe * 0.33,
                    252,
                ),
            )

    db.commit()
    db.close()

    # 为 registry 中的所有 prediction_hashes 创建合成预测 parquet（包括 fixture 生成和从生产数据抽样得到的预测）。
    # 使用 setup.yaml 中的真实 symbol，并让日期覆盖 holdout 边界，以便回测笔记本可以运行（结果为合成数据，但流水线能够完成）。
    _backfill_all_prediction_parquets(cs_dir, cs_id)


def _backfill_all_backtest_artifacts(cs_dir: Path) -> None:
    """为 backtest_runs 中的每条记录生成合成 daily_returns.parquet。

    创建 `run_log/backtest/{hash}/daily_returns.parquet`，其中包含短小的日频 Float64 收益序列，供解析回测哈希并读取日收益产物的笔记本
    （例如 17_portfolio_construction/01_portfolio_metrics）加载。数值为有界随机噪声；CI 只需流水线完成，不要求复现生产表现。
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return

    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute("SELECT backtest_hash FROM backtest_runs").fetchall()
    except sqlite3.OperationalError:
        rows = []
    db.close()
    if not rows:
        return

    bt_root = cs_dir / "run_log" / "backtest"
    bt_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_days = 1000
    import datetime as _dt

    base = _dt.date(2020, 1, 1)
    day_list = [base + _dt.timedelta(days=i) for i in range(n_days)]

    for (b_hash,) in rows:
        artifact_dir = bt_root / b_hash
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / "daily_returns.parquet"
        if not path.exists():
            returns = rng.normal(loc=0.0005, scale=0.012, size=n_days).astype("float64")
            df = _pl.DataFrame({"timestamp": day_list, "daily_return": returns}).with_columns(
                _pl.col("timestamp").cast(_pl.Date)
            )
            df.write_parquet(path)

    _redescribe_backtest_digests(db_path, bt_root)


def _redescribe_backtest_digests(db_path: Path, bt_root: Path) -> None:
    """确保每条 backtest_runs 记录的摘要映射与磁盘上的产物一致。

    从生产数据抽样得到的行携带生产环境写入的摘要映射，其中包括 `equity.parquet` 和 `weights.parquet` 在内的六个文件；fixture 只包含其中一个，
    且为合成文件，因此其内容也无法与记录的摘要匹配。`BacktestResult.completeness` 会遍历映射并报告第一个找不到的文件，
    导致每个抽样回测都被判为 incomplete。

    只有笔记本查询完整性时，这个问题才会显现。随后 `_complete_only` 会丢弃整个字段，而 `resolve_field_members` 会报告已声明标签没有可排名的
    validation 回测——运行看起来像是尚未完成，实际问题是 fixture 行描述了 fixture 从未包含的产物。sp500_equity_option_analytics 的
    17_costs 和 20_strategy_analysis 就因此失败。

    因此，根据磁盘上的文件重写映射，并使用与校验器相同的算法计算摘要。这样 CI 会实际执行摘要校验分支，而不是让每条 fixture 行都走旧版 NULL 回退路径；
    同时遵守本 seeder 的一贯规则：fixture 行描述的是 fixture 实际包含的内容。
    """
    try:
        import polars as _pl

        from case_studies.research.results import _verified_digest
    except ImportError:
        return

    from functools import partial

    db = sqlite3.connect(str(db_path))
    try:
        hashes = [row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")]
        for b_hash in hashes:
            present = sorted(
                path for path in (bt_root / b_hash).glob("*.parquet") if path.is_file()
            )
            if not present:
                continue
            digests = {
                path.name: _verified_digest(path, partial(_pl.read_parquet, path))
                for path in present
            }
            db.execute(
                "UPDATE backtest_runs SET artifact_digests_json = ? WHERE backtest_hash = ?",
                (json.dumps(digests, sort_keys=True), b_hash),
            )
        db.commit()
    except sqlite3.OperationalError:
        pass
    finally:
        db.close()


# prediction artifact 用来标识资产的列名。通常使用 `symbol`；cme_futures 使用 `product`，旧版 test-data 还包含
# `entity` 和 `ticker`。从数据框中解析列名，而不是按案例研究逐项声明，确保无论原面板使用哪种约定都能读取。
ENTITY_COLUMN_CANDIDATES = ("symbol", "product", "entity", "ticker")

# seeded artifact 包含的不同日期数。与合成网格的预算一致：采用参考面板时使用其键，而不是沿用其长度。
SEEDED_DATE_BUDGET = 60


def _reference_panels(cs_dir: Path, hash_rows: list, survives, _pl) -> dict:
    """为每个 (split, label) 选择一个键/目标面板，来源为保留下来的产物。

    选择规则依次为：优先选组内最多未改写产物共享的面板，其次选较大的面板，最后选哈希值最低者。每次重新生成都必须得到相同选择；
    将数据播种到该组原有面板上，才能让新生成的数据与复制来的产物连接，而不仅是新生成的数据彼此可连接。

    面板必须来自真实数据，而不能是任意面板。若某组没有真实面板，整个标签组都会退回 ``_weekday_grid``；它在时间窗口内只生成约 60 个日期，
    相邻日期大约间隔 8 个工作日。8H 标签无法使用该网格，CI 中的 13_backtest 因
    "decision intervals [9 days, 10 days, 12 days] do not match horizon 8H" 拒绝处理；与此同时，同一案例研究中有四个真实产物采用正确的
    8 小时网格，却未被使用。现在播种时会保留磁盘上的所有产物，因此只要某组本身有产物，就能使用真实面板。

    日期会按 ``SEEDED_DATE_BUDGET`` 抽样；所选日期是参考面板日期的子集，而 registry 已将这些日期限制在 split 窗口内，
    因此合成网格所遵守的 split 边界仍然成立。
    """
    groups: dict = {}
    for p_hash, split, label in hash_rows:
        if survives(p_hash):
            groups.setdefault((split, label), []).append(p_hash)

    panels = {}
    for key, hashes in groups.items():
        by_signature: dict = {}
        for p_hash in sorted(hashes):
            frame = _pl.read_parquet(
                cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
            )
            entity = next((c for c in ENTITY_COLUMN_CANDIDATES if c in frame.columns), None)
            if entity is None or not {"timestamp", "actual"} <= set(frame.columns):
                continue
            signature = panel_signature(frame, entity)
            by_signature.setdefault(signature, []).append((p_hash, frame, entity))
        if not by_signature:
            continue
        _, entries = choose_reference_panel(by_signature)
        _, frame, entity = entries[0]
        panels[key] = _subsampled_panel(frame, entity, _pl)
    return panels


def _intraday_split_skeleton(panels: dict, split, _pl):
    """返回同一 split 下另一标签的参考面板，仅包含键和 fold。

    只有当此案例研究的面板在一天以内均匀间隔时才会返回。对于日频案例研究，合成的工作日网格足以作为替代，且不同标签可以合法地采用不同日期；
    对于日内案例研究，它完全不能作为替代，因为决策时间取决于案例研究，而不是标签。
    """
    from datetime import timedelta

    candidates = []
    for (panel_split, panel_label), panel in sorted(
        panels.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
    ):
        if panel_split != split or panel_label is None:
            continue
        dates = panel["timestamp"].unique().sort()
        if dates.len() < 2:
            continue
        if dates.diff().drop_nulls().min() < timedelta(days=1):
            candidates.append(panel)
    return candidates[0] if candidates else None


def _subsampled_panel(frame, entity: str, _pl):
    """将参考产物精简为规范的播种列和日期预算。

    保留参考产物自身的 timestamp 和标识符数据类型：播种产物必须与参考产物通过精确连接匹配；若任一侧转换该键的数据类型，所有行都会悄悄丢失。
    标识符也保留参考产物中的名称。此前曾按案例研究将其重命名为 ``entity_col``，原因是误以为“cme_futures 使用 ``product`` 作为注册键”。
    实际并非如此：全部九个规范 registry 中的预测产物都以 ``symbol`` 为键，包括 cme_futures；该列存储产品根代码，而其标签文件使用 ``product``。
    这次重命名只让 fixture 与 `07_conformal_position_sizing` 彼此一致，却与所有 registry 都不一致。
    """
    dates = frame["timestamp"].unique().sort()
    # 日频参考面板的日期间隔本来就会因周末而不均匀，按 stride 抽样没有问题，还能让播种面板覆盖整个时间窗口。
    # 对间隔均匀的日内参考面板则不能这样做：crypto_perps_funding 每 8 小时决策一次，一年共有 1956 个时点；若 stride 为 1956 // 60，
    # 播种集合的决策间隔会变成 10 天 16 小时，13_backtest 会因 horizon 为 8H 而拒绝。此后面板就无法恢复——要检查的正是时间间隔——
    # 因此，对日频以下的参考面板，应按原生间隔保留连续片段。其末尾仍取参考面板的最后一个决策时点，与原先 stride 的目标一致；
    # 由于片段中的日期都来自参考面板，它也仍在 split 窗口内。
    from datetime import timedelta

    # 只要求最小间隔，而不是所有间隔相同：已按 fold 切分的面板会在 fold 之间出现间隔；若要求间隔值唯一，
    # 恰好会拒绝本函数要识别的日内面板。
    gaps = dates.diff().drop_nulls() if dates.len() > 1 else None
    evenly_spaced_intraday = gaps is not None and gaps.min() < timedelta(days=1)
    if evenly_spaced_intraday:
        # 在每个 fold 内处理，而不是跨整个面板。若只取平铺的尾部片段，结果会完全落在最后一个 fold 中，
        # 播种集合的 n_folds 就会变为 1，而 expanding-window conformal calibration 会直接拒绝。
        fold_col = next((c for c in ("fold", "fold_id") if c in frame.columns), None)
        if fold_col is None:
            kept = dates.tail(SEEDED_DATE_BUDGET)
        else:
            folds = frame[fold_col].unique().sort()
            per_fold = max(2, SEEDED_DATE_BUDGET // max(1, folds.len()))
            kept = (
                frame.group_by(fold_col)
                .agg(_pl.col("timestamp").unique().sort().tail(per_fold))
                .explode("timestamp")["timestamp"]
                .unique()
                .sort()
            )
    else:
        step = max(1, dates.len() // SEEDED_DATE_BUDGET)
        kept = dates.gather(range(0, dates.len(), step))
        if kept[-1] != dates[-1]:
            kept = kept.append(dates[-1:])
    panel = frame.filter(_pl.col("timestamp").is_in(kept.implode()))
    if "fold" in panel.columns:
        fold = _pl.col("fold")
    else:
        # 与合成网格保持一致：fold 按日期划分，而不是按行划分；否则每个 symbol 都会落入同一个 fold，按 symbol 执行的 conformal calibration 将失效。
        fold = (
            _pl.col("timestamp")
            .rank("dense")
            .sub(1)
            .floordiv(max(1, kept.len() // 2 + 1))
            .mod(2)
            .alias("fold")
        )
    columns = [
        _pl.col(entity).alias("symbol"),
        _pl.col("timestamp"),
        fold.alias("fold"),
        _pl.col("actual"),
    ]
    # 分类标签的参考产物中同时包含类别标签和连续型评估目标。若此处删除该列，同组播种集合就必须为已有的列另造值，
    # 导致组内两个成员对实际收益率的记录不一致。
    if "eval_actual" in panel.columns:
        columns.append(_pl.col("eval_actual"))
    return panel.select(columns)


def _label_artifact_panel(cs_dir: Path, label: str, window, n_folds: int, _pl):
    """从 fixture 自身的标签产物中获取键/目标面板。

    这是使用合成网格之前的最后手段，也是 cohort leader 所需的来源。`sample_registry_for_tests` 会抽取 registry 行，但不复制预测产物；
    因此，若某标签所属组在磁盘上没有产物，就无从获取面板，只能退回到 `_weekday_grid`，并用占位 symbol 和随机 `actual` 填充。
    随后，按哈希固定 leader 的 replay 笔记本会在后续阶段因真实价格相关性未达到 >0.99 门槛而失败，问题远在此处之后才暴露。

    标签产物已经包含在 fixture 中，是正确的数据来源：每本笔记本都会按它的 (entity, timestamp) 键执行连接；标签列则是笔记本校验的实际值，
    由阶段 02 根据 fixture 自己的价格计算，因此相关性门槛按构造即可满足。这正是缺失 leader 警告中的注释要求的做法；
    这里使用的也不是生产产物副本，因为任何上游数据重新生成后，副本都会过时。

    若产物不存在、缺少可用键，或在 split 窗口内没有数据，则返回 None；这些情况仍由合成网格覆盖。
    """
    from datetime import timedelta

    path = cs_dir / "labels" / f"{label}.parquet"
    if not path.is_file():
        return None
    try:
        frame = _pl.read_parquet(path)
    except Exception:  # noqa: BLE001 - 此处不负责修复不可读的标签文件
        return None
    entity = next((c for c in ENTITY_COLUMN_CANDIDATES if c in frame.columns), None)
    if entity is None or "timestamp" not in frame.columns or label not in frame.columns:
        return None

    start, end = window
    as_date = _pl.col("timestamp")
    if frame.schema["timestamp"] != _pl.Date:
        as_date = as_date.cast(_pl.Date)
    frame = frame.filter((as_date >= start) & (as_date <= end)).drop_nulls([label])
    if frame.is_empty():
        return None

    # 只接受日频或更粗粒度的数据。对于日频以下的面板，`_subsampled_panel` 会按原生间隔保留连续片段——这是必要的：stride 会让 8H 标签的决策相隔十天，
    # 因此 `13_backtest` 会按 horizon 拒绝。对于分钟线标签，该片段只有连续 60 分钟：在 nasdaq100_microstructure 中测得，所有播种集合都缩至
    # 2021-06-15 14:44 至 15:43 之间，覆盖一年窗口中的一小时，导致 sweep 中每种配置得出相同 Sharpe；`14_backtest` 在 `hist(..., bins=30)` 处报错
    # "Too many bins for data range"。合成网格可以覆盖整个窗口，因此在能够保持日内标签间距地抽样之前，日内案例研究更适合使用该网格。
    stamps = frame.get_column("timestamp").unique().sort()
    if stamps.len() > 1:
        gaps = stamps.diff().drop_nulls()
        if gaps.len() and gaps.min() < timedelta(days=1):
            return None
    # `actual` 是标签自身的实际值，因此不重新生成；它就是固定该标签的笔记本预期读取的目标，而不是替代数据。
    frame = frame.select(
        _pl.col(entity),
        _pl.col("timestamp"),
        _pl.col(label).alias("actual"),
    ).sort("timestamp", entity)
    panel = _subsampled_panel(frame, entity, _pl)
    # 如果数据框没有 fold 列，`_subsampled_panel` 默认使用两个 fold。registry 行记录运行声明的 fold 数，产物包含更少 fold 时会像 fold 数错误一样失败；
    # 因此在此根据抽样后保留的日期重新分配：每个 fold 使用一个连续区块，区块大小向下取整，余数由最后一个区块吸收，与合成网格的做法一致。
    kept = panel["timestamp"].unique()
    block = max(1, kept.len() // max(1, n_folds))
    # 按排名分配，而不是通过字典映射：Python datetime 往返后会变为微秒精度，`replace_strict` 不会将它与毫秒类型列匹配；
    # 所有日内案例研究都使用毫秒类型列。
    return panel.with_columns(
        _pl.col("timestamp")
        .rank("dense")
        .sub(1)
        .floordiv(block)
        .clip(upper_bound=n_folds - 1)
        .cast(_pl.Int64)
        .alias("fold")
    )


def _normalize_prediction_timestamp_zone(cs_dir: Path) -> None:
    """将某个案例研究的预测产物统一到标签使用的时区。

    `_subsampled_panel` 会保留各参考产物自身的数据类型，原因是：播种集合必须通过精确连接与其参考产物匹配，
    转换任一侧的键都会悄悄丢弃所有行。这对于同一个 (split, label) 组内是正确的，却不保证跨组一致；
    因此，如果 fixture 自身的产物使用不同类型，读取两个标签的笔记本就会失败：

        SchemaError: failed to determine supertype of datetime[us] and
                     datetime[us, UTC]

    crypto_perps_funding 包含九个产物，使用三种数据类型：四个为 `ms, UTC`，四个为不带时区的 `ms`，一个为不带时区的 `us`。
    去掉时区后，八个 validation 产物会落到相同的网格上，holdout 产物则落到自己的网格上；三者表达的是相同的时刻，只是写法不同。

    目标时区取自案例研究自身的标签，而不是多数投票或默认值，因为预测最终要与标签连接。crypto 的标签全都使用 `ms, UTC`；
    如果把预测转换为无时区格式，只会把一种冲突换成另一种：

        datatypes of join keys don't match - `timestamp`: datetime[ms] on left
        does not match `timestamp`: datetime[ms, UTC] on right

    只处理时区，不改变时间单位：fixture 原本就会在不同标签和特征间混用
    `ms` 和 `us`，且未造成问题；统一时间单位只会重写产物，却解决不了任何问题。无论如何处理时区，时间值都保持不变，
    因此 replay 笔记本对 cohort leader 执行的历史目标检查不会受影响；这也使重写原本会在播种后保留的产物变得安全。

    如果案例研究的产物已经与其标签使用相同的时区，则不作处理。
    """
    predictions = cs_dir / "run_log" / "predictions"
    if not predictions.is_dir():
        return
    try:
        import polars as _pl
    except ImportError:
        return

    zone = None
    for label_file in sorted((cs_dir / "labels").glob("*.parquet")):
        try:
            dtype = _pl.read_parquet_schema(label_file).get("timestamp")
        except Exception:  # noqa: BLE001 - 此处不负责修复不可读的标签文件
            continue
        if isinstance(dtype, _pl.Datetime):
            zone = dtype.time_zone
            break
    if zone is None:
        return

    for path in sorted(predictions.glob("*/predictions.parquet")):
        try:
            dtype = _pl.read_parquet_schema(path).get("timestamp")
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(dtype, _pl.Datetime) or dtype.time_zone == zone:
            continue
        frame = _pl.read_parquet(path)
        column = _pl.col("timestamp")
        # 无时区列与带时区列表示相同的墙上时钟，因此应附加时区而不移动时间；如果时区确实不同，则进行转换。
        if dtype.time_zone is None:
            frame = frame.with_columns(column.dt.replace_time_zone(zone))
        else:
            frame = frame.with_columns(column.dt.convert_time_zone(zone))
        frame.write_parquet(path)


def _drop_stale_conformal_widths(cs_dir: Path) -> None:
    """删除与旁边预测不再匹配的 widths 产物。

    ``load_conformal_widths`` 会重新生成缺失的 ``conformal_widths.parquet``；如果文件缺少 ``calibration_version`` 列，即早于该列引入的版本，
    它会拒绝加载，而不是悄悄误读。fixture 中的 crypto_perps_funding/4d279db5157d 正好包含这样一个旧文件，导致
    14_portfolio_management 在第 13 个单元格失败。

    旁边的预测一经重写，widths 文件也会过时，因为校准残差来自已经不存在的分数。因此两者都会删除，并留待按需重新生成。
    删除就是全部修复内容：本模块无须实现如何计算 widths。
    """
    predictions = cs_dir / "run_log" / "predictions"
    if not predictions.is_dir():
        return
    try:
        import polars as _pl
    except ImportError:
        return
    for widths in predictions.glob("*/conformal_widths.parquet"):
        try:
            columns = _pl.read_parquet_schema(widths).keys()
        except Exception:  # noqa: BLE001 - 无法读取的产物应视为过期
            widths.unlink(missing_ok=True)
            continue
        if "calibration_version" not in columns:
            widths.unlink(missing_ok=True)


def _record_prediction_artifact_digests(cs_dir: Path) -> None:
    """在产物存在后，记录其实际摘要。

    `PredictionResult.complete` 会将 parquet 的 `value_digest(...)` 与 `prediction_coverage.artifact_digest`
    (`research/results.py:419-423`) 比较；此检查比 catalog 的 `complete` 列更严格，后者读取 `coverage.status` 后就会停止。
    因此，某个样本总体可能在 catalog 中顺利冻结，却在下一行被 `require_complete` 拒绝。本处发生的就是这种情况：fixture 写入了
    `_make_hash` 生成的伪 12 位哈希，而 `value_digest` 会生成 16 位哈希，因此任何播种预测都无法与之匹配，所有进入严格判定的路径都会得到
    `complete=False`。

    记录真实摘要优于不记录。`results.py:412-418` 会将 NULL 视为 "legacy, backfill it"，而不是冲突，因此 NULL 也能工作；
    但这样 fixture 就没有如实记录已有产物的信息，日后如果开始要求摘要，就会发现没有任何记录。

    此函数在 `_backfill_all_prediction_parquets` 之后运行，因为只有所描述的文件存在后才能计算摘要。

    所有有产物的行都会重新记录摘要，而不只是尚为空的行。播种流程会在抽样后重写产物：`_backfill_all_prediction_parquets` 会为其中大部分写入合成分数，
    `_normalize_prediction_timestamp_zone` 则会重写其余产物的 timestamp 列。因此，沿用生产数据的摘要会描述一个已经不存在的文件。
    抽样器之前不会复制 `prediction_coverage`，所以所有行到此处时都为空，尚未暴露这个区别；一旦开始复制该表，过期的生产摘要就会保留下来，
    使每个读取该预测的调用方都将它视为 incomplete。
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return
    import polars as pl

    from case_studies.utils.artifact_digest import value_digest

    with sqlite3.connect(str(db_path)) as db:
        rows = db.execute(
            "SELECT prediction_hash, artifact_digest FROM prediction_coverage"
        ).fetchall()
        for p_hash, recorded in rows:
            artifact = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
            if not artifact.is_file():
                continue
            try:
                digest = value_digest(pl.read_parquet(artifact))
            except Exception:
                continue
            if digest == recorded:
                continue
            db.execute(
                "UPDATE prediction_coverage SET artifact_digest = ? WHERE prediction_hash = ?",
                (digest, p_hash),
            )
        db.commit()


def _declared_long_short(cs_id: str) -> bool:
    """返回案例研究声明的选股模式；如果无法读取，则使用仅做多模式。

    `get_declared_long_short` 会调用 `get_backtest_config`，解析案例研究配置中超出 fixture 所需的部分。
    读取失败时回退到仅做多，保留了某个案例研究的 backtest 区块无法加载时 seeder 原有的行为，
    不会因为这一个案例研究而导致仓库中所有 fixture 都失败。
    """
    try:
        from case_studies.utils.sweep_config import get_declared_long_short

        return get_declared_long_short(cs_id)
    except Exception:
        return False


def _seeded_panel_width(setup: dict, *, long_short: bool) -> int:
    """确定合成预测面板必须包含多少个实体。

    10 曾是用于控制速度的上限，却悄悄决定了 CI 能测量何种集中度。`get_top_k_values_for` 会丢弃大于或等于可交易股票池规模的 k，
    因为持有全部标的是等权基准，而不是基于预测的投资组合；因此，只有 10 个名称的面板会从已声明网格中删除 `top_k` 10 和 20，
    而不是让它们退化运行。九个案例研究中有六个声明了至少为 20 的 k，但这些策略分支在 CI 中从未执行过。

    因此，面板宽度取能让最宽的声明集中度形成有效限制的最小数量，最低为原来的 10，以免影响未声明宽范围的案例研究；
    同时不超过调用处该案例研究自身标签所包含的实体数。

    形成“有效限制”所需的宽度并非固定为一个值。仅做多策略在 ``k`` 下需要 ``k + 1`` 个名称：这样策略选择的是严格子集，
    这是筛选器要检查的属性。多空策略每侧选取 ``k`` 个名称，因此 ``get_top_k_values_for`` 会丢弃 ``k`` 中满足 ``2k > n_assets`` 的项，
    所需宽度为 ``2k + 1``。如果把每个案例研究都按仅做多策略来设宽，七个声明了截面空头仓位的案例研究中，最宽的策略分支仍会像以前一样被过滤；
    本函数正是为修复这个缺陷而设。

    选股模式取自 ``mapping.position_state_space``，并通过 sweep 自身调用的 ``get_declared_long_short`` 读取；
    不取自 ``account.allow_short_selling``，因为 ``sp500_options`` 虽有做空执行权限，选股时仍采用仅做多模式。
    """
    sweep = ((setup.get("backtest") or {}).get("sweep")) or {}
    declared: set[int] = set()
    for values in (sweep.get("top_k_grid") or {}).values():
        declared.update(values if isinstance(values, list) else [values])
    cascade_k = (sweep.get("htm_cost_cascade") or {}).get("top_k")
    if cascade_k:
        declared.add(cascade_k)
    numeric = {int(k) for k in declared if isinstance(k, int | float)}
    if not numeric:
        return 10
    sides = 2 if long_short else 1
    return max(10, sides * max(numeric) + 1)


def _label_files_primary_first(cs_dir: Path, primary_label: str | None) -> list[Path]:
    """返回案例研究的标签 parquet，主标签排在最前。

    其他文件仍按字母顺序排列，因此若主标签没有 parquet，或其 parquet 缺少键列，
    就会按此前完全相同的顺序回退到其他文件。
    """
    files = sorted((cs_dir / "labels").glob("*.parquet"))
    if not primary_label:
        return files
    primary = cs_dir / "labels" / f"{primary_label}.parquet"
    if primary not in files:
        return files
    return [primary, *(path for path in files if path != primary)]


def _backfill_all_prediction_parquets(cs_dir: Path, cs_id: str) -> None:
    """为 registry 中的每个哈希生成合成预测 parquet。

    注册在同一个 (split, label) 下的所有哈希都会使用同一组键和目标面板播种，因此任意两者都可以连接。
    如果 fixture 已有产物，此函数会保留它，并使用该产物提供面板，详见 ``_reference_panels``。
    否则，面板会根据 setup.yaml 中的 symbol 和 registry 行声明的时间窗口构建：``validation`` 行使用 CV 验证窗口，
    ``holdout`` 行使用配置的 holdout 窗口。因此，播种产物不会声明超出所属 split 的决策日期。
    无论哪种情况，预测值都是随机噪声。

    即使存在复制来的中间产物，加密货币产物也会统一，因为其模型分析要求使用同一个面板；但每个标签的 cohort-leader 预测除外，
    replay 笔记本会按哈希固定该预测，并将其与真实历史值比较。因此会保留磁盘上已有的真实产物，并以它作为同一标签其余数据的播种面板。
    """
    db_path = cs_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return

    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    # 与上方的 numpy/polars 导入分开处理：若缺少此模块，所有哈希都会退回到相对于 holdout 的网格，fixture 质量会下降。
    # 如果把它放进同一个 try 块，导入失败就会跳过整个回填，导致笔记本完全没有预测产物。
    try:
        from case_studies.utils.cv_window import canonical_window
    except ImportError:
        canonical_window = None

    # 获取每个 prediction hash 及其注册时所属的 split 和 label，使每个产物都能在自身窗口内构建。
    # 某些案例研究使用的 registry 版本早于此连接，因此缺少表或列时必须退回旧的仅按哈希处理方式，而不是中止播种。
    db = sqlite3.connect(str(db_path))
    try:
        hash_rows = db.execute(
            """
            SELECT ps.prediction_hash, ps.split, t.label
            FROM prediction_sets ps
            LEFT JOIN training_runs t ON ps.training_hash = t.training_hash
            """
        ).fetchall()
    except sqlite3.OperationalError:
        hash_rows = [
            (r[0], None, None)
            for r in db.execute("SELECT prediction_hash FROM prediction_sets").fetchall()
        ]
    # 每个预测对应的训练运行自身声明了多少个 fold。合成面板携带不同的数量并非仅仅质量较低，而是会被拒绝：
    # `insight_chapter.load_selected_predictions` 会从训练 spec 读取声明数量，并拒绝 fold 列不恰好枚举
    # `range(n_folds)` 的产物。此处曾将 fold 数硬编码为 2，因此任何到达该检查的笔记本都会看到
    # `expected fold IDs [0..7], observed [0, 1]`，无论抽样器选中了哪个哈希；这就是扩充样本导致 etfs/77ca2284b27b 的 Ch13 失败的原因。
    declared_folds: dict[str, int] = {}
    try:
        from case_studies.utils.registry.specs import declared_fold_count

        for _p_hash, _spec_json in db.execute(
            """
            SELECT ps.prediction_hash, t.spec_json
            FROM prediction_sets ps
            JOIN training_runs t ON ps.training_hash = t.training_hash
            """
        ).fetchall():
            if not _spec_json:
                continue
            try:
                count = declared_fold_count(json.loads(_spec_json))
            except (ValueError, TypeError):
                continue
            if count > 0:
                declared_folds[_p_hash] = count
    except (sqlite3.OperationalError, ImportError):
        pass
    # Cohort-leader 预测是 strategy-analysis/portfolio/cost/risk 笔记本按哈希固定的载体，查询方式为
    # cohort_metrics(cohort_type='stagelabel', stage='signal')。这些笔记本会用真实原始价格检查载体的历史目标（例如要求相关系数 >0.99），
    # 合成噪声无法满足该条件，因此这些哈希会保留磁盘上已有的真实产物，不会进入下方通用重写流程。
    # 若 registry 版本早于 cohort_metrics 表，则没有 cohort leader 需要豁免；这是此处唯一允许的特殊情况。若直接捕获 OperationalError，
    # 也会掩盖模式偏移或查询拼写错误，清空豁免集合，随后让下方重写流程用噪声覆盖所有真实载体产物。
    has_cohort_metrics = (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cohort_metrics'"
        ).fetchone()
        is not None
    )
    cohort_leader_hashes: set = set()
    if has_cohort_metrics:
        cohort_leader_hashes = {
            r[0]
            for r in db.execute(
                """
                SELECT DISTINCT b.prediction_hash
                FROM cohort_metrics c
                JOIN backtest_runs b ON b.backtest_hash = c.leader_hash
                WHERE c.cohort_type = 'stagelabel' AND c.stage = 'signal'
                """
            ).fetchall()
        }
    db.close()
    if not hash_rows:
        return

    # 从 setup.yaml 读取 symbol 列表（否则使用通用默认值）
    setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
    symbols = ["SYM0", "SYM1", "SYM2", "SYM3", "SYM4"]
    holdout_start = "2024-01-01"
    # 案例研究的 LABELS 用于实体的列名。预测产物不遵循此列名——所有 registry 中都以 `symbol` 为键——因此这里只用它来从合成网格中
    # 查找应借用的数据类型和值。
    label_entity_col = "symbol"
    # 预测产物需要在类别标签旁携带连续型评估目标的标签。生产环境通过 setup.yaml 中的 `labels.classification_eval_label` 决定是否包含此列：
    # utils.modeling.load_modeling_dataset 会为分类标签读取该配置，之后所有 writer 都将目标列保存为 `eval_actual`（registry/store.py）。
    # 此映射精确对应实际情况——全部九个规范 registry 中，只有此处列出的标签对应产物才包含该列——因此也用于确定哪些合成产物需要它。
    # 下面声明播种面板所依据的标签以及面板宽度；两项都来自案例研究自身的配置。
    primary_label: str | None = None
    panel_width = 10
    eval_target_labels: set = set()
    if setup_path.exists():
        setup = yaml.safe_load(setup_path.read_text())
        eval_target_labels = set((setup.get("labels") or {}).get("classification_eval_label") or {})
        primary_label = (setup.get("labels") or {}).get("primary")
        panel_width = _seeded_panel_width(setup, long_short=_declared_long_short(cs_id))
        universe = setup.get("universe", {})
        assets = universe.get("assets", [])
        if assets:
            symbols = assets[:panel_width]
        if cs_id == "cme_futures":
            label_entity_col = "product"
        eval_cfg = setup.get("evaluation", {})
        if eval_cfg.get("holdout_start"):
            holdout_start = eval_cfg["holdout_start"]

    from datetime import date, timedelta

    def _weekday_grid(start: date, end: date) -> list[date]:
        """返回覆盖 ``start`` 到 ``end``（含两端）的约 60 个工作日。"""
        days = []
        d = start
        while d <= end:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)
        if not days:
            return days
        step = max(1, len(days) // 60)
        grid = days[::step]
        # 保留真实的结束日期：消费者会将产物的最后一个决策日期与窗口结束日比较，而抽样可能会丢掉该日期。
        if grid[-1] != days[-1]:
            grid.append(days[-1])
        return grid

    # 当无法推导哈希对应的窗口时使用回退网格。按 split 分别配置，而不是所有 split 共用一个范围：如果使用相对于 holdout 的统一范围，
    # 其中有六个月会越过边界，导致 `validation` 哈希包含 holdout 内的决策日期；本函数就是为了避免此问题。
    # 这些降级场景都可能正常发生（label 为 NULL、缺少 label parquet、registry 模式较旧），因此也必须遵守同一契约。
    ho = date.fromisoformat(holdout_start)
    unknown_split_window = (ho - timedelta(days=730), ho + timedelta(days=180))
    fallback_windows = {
        "validation": (ho - timedelta(days=730), ho - timedelta(days=1)),
        "holdout": (ho, ho + timedelta(days=180)),
    }

    def _window_for(split: str | None, label: str | None) -> tuple[date, date]:
        """返回注册在 ``split`` 下的哈希允许覆盖的日期范围。

        播种产物若超出其所属 split 的窗口，并非 fixture 质量较低，而是数据错误：强制验证/holdout 封闭边界的笔记本会读取产物最后一个决策日期，
        并拒绝该载体。若案例研究无法推导此标签的时间窗口，则回退到该 split 自身相对于 holdout 的网格。
        """
        fallback = fallback_windows.get(split or "", unknown_split_window)
        if canonical_window is None or split not in fallback_windows or not label:
            return fallback
        try:
            window = canonical_window(cs_id, label, split=split)
        except Exception:  # noqa: BLE001 — 缺少 label parquet 不应中断播种
            return fallback
        if not window:
            return fallback
        # 若窗口内没有工作日，生成的网格和产物都会为空。回退到该 split 自身的网格可保持边界；过去使用的全局网格会越过边界。
        return window if _weekday_grid(*window) else fallback

    # 合成面板必须满足的键类型。生产环境写入的预测会沿用标签中的 (entity, timestamp) 数据类型，笔记本随后将两者连接；
    # 若标签使用 UInt32 和 Datetime，而面板使用字符串和日期，问题不会在此处显现，而会在后续阶段的 polars 连接中失败：
    #
    #   symbol: str on left does not match symbol: u32 on right      (us_firm_characteristics)
    #   timestamp: date on left does not match timestamp: datetime[us]  (nasdaq100_microstructure)
    #
    # 因此，只要案例研究的标签文件包含实体值和两个键的数据类型，就从标签中读取；否则回退到 setup.yaml 中的 symbol 列表。
    # 只有合成网格需要这样处理：从复制产物借用的面板已经使用生产数据类型。
    #
    # 必须选择正确的标签文件，而不只是磁盘上的第一个文件。下游连接会把这些产物与案例研究的标签和特征按键连接，因此应使用训练预测时对应的标签。
    # 在八个案例研究中，字母序第一个 parquet 恰好就是该标签，但 sp500_options 不是：其 `fwd_ret_10d` 是仅供诊断的标签，
    # 覆盖生产数据中的 621 个名称，而模型使用的 `ret_to_expiry` 只有 22 个。此前该案例研究的所有播种预测都按错误股票池的字母序开头建立键——
    # A、AAP、ABBV、ABC、ABMD、ABT、ACN、ADBE——其中只有 AAL 和 AAPL 属于案例研究实际交易的标签。
    entity_dtype = None
    timestamp_dtype = None
    for label_file in _label_files_primary_first(cs_dir, primary_label):
        try:
            schema = _pl.read_parquet_schema(label_file)
        except Exception:  # noqa: BLE001 - 此处不负责修复不可读的标签文件
            continue
        if label_entity_col not in schema or "timestamp" not in schema:
            continue
        entity_dtype = schema[label_entity_col]
        timestamp_dtype = schema["timestamp"]
        try:
            entities = (
                _pl.read_parquet(label_file, columns=[label_entity_col])[label_entity_col]
                .unique()
                .sort()
                .head(panel_width)
                .to_list()
            )
        except Exception:  # noqa: BLE001
            entities = []
        if entities:
            symbols = entities
        break

    n_symbols = len(symbols)
    target_rng = np.random.default_rng(42)
    templates: dict[tuple[tuple[date, date], int], tuple[object, int]] = {}

    def _template_for(window: tuple[date, date], n_folds: int = 2):
        """每个 (window, fold count) 复用一个数据框；再按哈希添加分数。"""
        cached = templates.get((window, n_folds))
        if cached is not None:
            return cached
        dates = _weekday_grid(*window)
        n_dates = len(dates)
        n = n_symbols * n_dates
        rows_symbol = [s for _ in dates for s in symbols]
        rows_date = [d for d in dates for _ in range(n_symbols)]
        # 生产环境的规范模式为 prediction / actual / fold（而非 y_score / y_true / fold_id）。
        # 笔记本按列名读取；如果这里使用非规范名称，下游笔记本就会在解析 registry 中的哈希时悄悄失败。
        #
        # Fold 分配必须与 walk-forward CV 一致：每个 symbol 在各自窗口覆盖的日期中都要出现在每个 fold 内。
        # 若按行索引（例如 i % 2）分配 fold，就会悄悄把不同 symbol 分散到不同 fold，破坏逐 symbol 的 conformal calibration
        # （每个 symbol 最终只落入一个 fold）。因此应按日期分区，使同一天的所有 symbol 属于同一个 fold。
        # 每个 fold 使用连续的日期块，使网格与 walk-forward CV 一致，并确保每个声明的 fold id 都出现。区块大小向下取整，最后一个区块吸收余数：
        # 如果向上取整，而网格日期数仅略多于 fold 数，最高编号的 fold 就会为空；缺失 fold id 会像 fold 数错误一样触发检查失败。
        block = max(1, n_dates // max(1, n_folds))
        rows_fold = [
            min(_di // block, n_folds - 1) for _di in range(n_dates) for _ in range(n_symbols)
        ]
        frame = _pl.DataFrame(
            {
                "symbol": _pl.Series(rows_symbol, dtype=entity_dtype)
                if entity_dtype is not None
                else _pl.Series(rows_symbol),
                "timestamp": _pl.Series(rows_date).cast(timestamp_dtype or _pl.Date),
                "fold": rows_fold,
                "actual": target_rng.normal(0, 0.01, n).tolist(),
            }
        )
        # `actual` 由此函数生成，且确定为连续收益，因此基于此面板的分类集合可以直接用它评估。
        # 所有窗口都会携带该列，而非只为分类集合添加：仅增加一列，就能保持面板结构统一；哪些标签需要它则在写入时决定。
        frame = frame.with_columns(_pl.col("actual").alias("eval_actual"))
        templates[(window, n_folds)] = (frame, n)
        return templates[(window, n_folds)]

    missing_leaders = sorted(
        p_hash
        for p_hash in cohort_leader_hashes
        if not (cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet").is_file()
    )

    def _survives(p_hash: str) -> bool:
        """当下方循环会原样保留此产物时返回 True。

        fixture 已包含的产物就是其 registry 行所描述的对象；若替换该产物，fixture 就会自相矛盾：registry 行继续报告一个已不在磁盘上的预测集合的
        覆盖度和 IC，遵守 `rules/notebook-standards.md` C9（校验读取的产物是否与 registry 描述一致）的笔记本便无法通过 CI。
        `16_strategy_simulation/08_signal_method_comparison` 曾遇到此问题，不得不放宽检查。

        crypto_perps_funding 过去被豁免此规则：某次批量发布提交（70924077）加入了
        `rewrite_existing = cs_id == "crypto_perps_funding"`，但既没有单独说明原因，之后也没有留下记录。
        对已发布 fixture 的测量表明，该分支是唯一会重写 fixture 已包含产物的路径——共 5 个，且全部属于加密货币——
        它重算了分数，但 registry 行仍描述旧产物。其余 8 个案例研究早已遵循此行为，因此移除该例外是让加密货币与它们保持一致，
        而不是引入新规则。
        """
        pred_file = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
        return pred_file.is_file()

    # 同一 (split, label) 下的两组预测必须能按 (timestamp, entity) 连接，否则配对分析的笔记本就无法测量任何内容：
    # 14_latent_factors/09_case_study_insights 会根据共同目标比较潜在因子和监督模型配置，却报告 "Aligned targets disagree:
    # maximum gap None"；这是因为连接结果为空，max() 无可处理的值。潜在因子集合使用了 SYM0..SYM4 的合成工作日网格，监督模型集合则复制自生产数据。
    # 占位符号无法按任何键与真实标的匹配；因此，如果 fixture 已包含产物，播种集合就复用其键、fold 和实际目标，只合成分数——
    # 优先复用会被保留的产物，否则使用之后会按自身键重写的产物。只有完全没有产物的组才保留合成网格。
    reference_panels = _reference_panels(cs_dir, hash_rows, _survives, _pl)
    label_panels: dict = {}
    fabricated_leaders: list = []

    def _label_panel(split, label, n_folds):
        """使用 fixture 自身的标签产物作为面板，每个键只计算一次。

        与 `_template_for` 一样，缓存键也包含 fold 数：同一标签的两个运行可能声明不同的 fold 数，每个产物都必须使用自己的数量。
        """
        key = (split, label, n_folds)
        if key not in label_panels:
            label_panels[key] = _label_artifact_panel(
                cs_dir, label, _window_for(split, label), n_folds, _pl
            )
        return label_panels[key]

    for p_hash, split, label in hash_rows:
        pred_dir = cs_dir / "run_log" / "predictions" / p_hash
        pred_file = pred_dir / "predictions.parquet"
        if _survives(p_hash):
            continue
        reference = reference_panels.get((split, label))
        borrowed = False
        if reference is None:
            # 对于没有自身产物的标签，只在以下情况下借用同一 split 中另一标签的决策网格：本案例研究已有面板间隔均匀且低于日频；
            # 这种情况下合成工作日网格完全无法表示其决策时间。crypto_perps_funding 的所有标签每 8 小时决策一次，
            # `fwd_dir_8h` 是 `fwd_ret_8h` 的方向分类版本，因此两者共享同一组键。
            #
            # 只借用键和 fold。下方会重新生成 `actual`，因为借出标签的实际值并非当前标签的实际值——方向标签的目标是类别，不是收益。
            reference = _intraday_split_skeleton(reference_panels, split, _pl)
            borrowed = reference is not None
        if reference is None:
            # 此组没有产物，也没有可借用的面板：直接根据 fixture 自身的标签产物构建面板，而不是合成一个。`borrowed` 保持 False，
            # 因为此处目标值就是当前标签的实际值，不能在下方重新生成。
            reference = _label_panel(split, label, declared_folds.get(p_hash, 2))
        if reference is not None:
            template, n = reference, reference.height
        else:
            template, n = _template_for(_window_for(split, label), declared_folds.get(p_hash, 2))
        pred_dir.mkdir(parents=True, exist_ok=True)
        score_seed = int(hashlib.sha256(p_hash.encode()).hexdigest()[:16], 16)
        scores = np.random.default_rng(score_seed).normal(0, 0.01, n).tolist()
        frame = template.with_columns(_pl.Series("prediction", scores))
        if borrowed:
            actual_seed = int(
                hashlib.sha256(f"actual/{split}/{label}".encode()).hexdigest()[:16], 16
            )
            frame = frame.with_columns(
                _pl.Series("actual", np.random.default_rng(actual_seed).normal(0, 0.01, n).tolist())
            )
        if label in eval_target_labels and "eval_actual" not in frame.columns:
            # 复制来的面板不包含该列。其 `actual` 不能代替该目标：分类集合中的 actual 是类别标签，对它计算秩相关衡量的是类别区分度，而不是收益排名。
            # 07_case_study_insights 拒绝这种替代方式。因此，按每个 (split, label) 组生成同一连续型目标，使组内所有集合对实际收益一致。
            group_seed = int(hashlib.sha256(f"{split}/{label}".encode()).hexdigest()[:16], 16)
            frame = frame.with_columns(
                _pl.Series(
                    "eval_actual",
                    np.random.default_rng(group_seed).normal(0, 0.01, frame.height),
                )
            )
        if label not in eval_target_labels and "eval_actual" in frame.columns:
            # 生产环境中的回归集合从不携带该列，而当前播种所用的面板可能来自带有此列的分类产物。
            frame = frame.drop("eval_actual")
        frame.write_parquet(str(pred_file))
        if p_hash in missing_leaders and reference is None:
            fabricated_leaders.append(p_hash)

    if fabricated_leaders:
        # 上方的豁免只能保留已存在的产物，因此没有产物的 cohort leader 会进入此循环。如果它落在真实面板上——同组的其他产物、借用的日内骨架，
        # 或 fixture 自身的标签产物——就会携带 replay 笔记本按哈希固定的键和实际目标，无需报告问题。剩余情况是：leader 被播种到合成实体网格上，
        # 目标值也是合成的，因此无法通过与真实价格比较的 >0.99 相关性门槛；直到后续数个阶段才会失败，远离本函数执行的位置。
        #
        # 只报告而不抛错：如果该组确实没有标签产物，本函数无法修复；抛错会让每次重新生成都因本函数没有引入的缺口而中止。
        #
        # 不要通过复制生产产物来掩盖问题。任何上游数据重新生成后，复制来的 fixture 都会过时；而且所有案例研究都在端到端重新训练。
        # 该门槛需要的是实体、时间戳均来自 fixture 自身的面板，目标值也应来自其标签；`_label_artifact_panel` 正是按此构建面板。
        warnings.warn(
            f"{cs_id}: cohort-leader prediction(s) "
            f"{', '.join(sorted(fabricated_leaders))} have no artifact on disk and no "
            "panel to seed onto - not from their own group, not borrowed, and not from "
            "the fixture's own label artifact - so each gets synthetic scores on a "
            "fabricated entity grid that a replay notebook's historical-target check "
            "will reject. Add the label artifact this case study is missing; never copy "
            "the production prediction.",
            RuntimeWarning,
            stacklevel=2,
        )


def _seed_causal_json(results_dir: Path, cs_id: str, label: str) -> None:
    """为 Ch15 分析播种 results/causal_dml.json。"""
    path = results_dir / "causal_dml.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "label": label,
                "treatment": "momentum_21d",
                "summary": {
                    "ate": 0.003,
                    "ate_se": 0.001,
                    "refutation_placebo": {"new_effect": 0.0001, "p_value": 0.85},
                    "refutation_subset": {"new_effect": 0.0028, "p_value": 0.02},
                },
            },
            indent=2,
        )
    )


def _seed_feature_json(results_dir: Path, cs_id: str) -> None:
    """为 Ch08 特征摘要播种 results/ch08_features.json。"""
    path = results_dir / "ch08_features.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "evaluation": {
                    "n_features": 15,
                    "n_features_tested": 15,
                    "n_significant_fdr05": 8,
                    "inflation_factor": 1.5,
                    "max_pairwise_corr": 0.72,
                    "corr_pairs_above_07": 3,
                    "top_features": ["past_ret_21d", "vol_21d", "rsi_14"],
                    "metrics": {"ic_mean": 0.02, "ic_std": 0.01},
                },
            },
            indent=2,
        )
    )


def _seed_temporal_json(results_dir: Path, cs_id: str) -> None:
    """为 Ch09 时间摘要播种 results/ch09_temporal.json。"""
    path = results_dir / "ch09_temporal.json"
    if path.exists():
        return
    path.write_text(
        json.dumps(
            {
                "case_study_id": cs_id,
                "incremental_evaluation": {
                    "temporal_models": ["arima", "garch", "kalman"],
                    "ic_contribution": {"arima": 0.005, "garch": 0.003, "kalman": 0.002},
                },
            },
            indent=2,
        )
    )


def _drop_legacy_conformal_widths(cs_dir: Path) -> None:
    """删除缺少 `calibration_version` 列的旧版 conformal widths。

    `case_studies/utils/conformal.py` 会拒绝缺少该列的 widths 产物，因为其中记录的校准结果无法识别，基于它做出的仓位决策也无法归属到具体版本。
    如果文件不存在，它会重新生成产物；因此，删除旧文件正好符合拒绝加载时的“保留并重新生成”要求。

    fixture 数据中包含部分旧文件：ml4t/third-edition-test-data 中有 2026-08-25 写入、尚未包含该列的 widths；
    第一本使用 `conformal_weighted` 确定仓位的笔记本会因这些文件失败，而不是因其自身逻辑失败。在此处删除它们，
    就无需为了一个代码本可重建的列而同时更新那个仓库和本仓库。
    """
    import polars as _pl

    widths = cs_dir / "run_log" / "predictions"
    if not widths.is_dir():
        return
    for path in widths.glob("*/conformal_widths.parquet"):
        try:
            columns = _pl.read_parquet(path).columns
        except Exception:  # 无法读取的文件由下游按 "no prior widths" 处理
            continue
        if "calibration_version" not in columns:
            path.unlink()


def _seed_demo_predictions(cs_dir: Path, cs_id: str, primary_label: str) -> None:
    """为实时模拟笔记本（Ch25）播种演示预测 parquet。

    Ch25 笔记本首先检查 CASE_DIR / "models" / "predictions_reg_{horizon}d.parquet"。
    CASE_DIR = get_case_study_dir()；在测试中，它会重定向到 ML4T_OUTPUT_DIR。
    我们在该路径写入一个扁平预测文件，使首个检查通过。
    """
    try:
        import numpy as np
        import polars as _pl
    except ImportError:
        return

    CS_CONFIGS = {
        "cme_futures": {
            "asset_col": "product",
            "assets": ["CL", "NG", "GC", "ES", "ZN", "6E"],
            "horizons": [5, 21],
        },
        "fx_pairs": {
            "asset_col": "symbol",
            "assets": ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"],
            "horizons": [1, 5],
        },
        "us_equities_panel": {
            "asset_col": "symbol",
            "assets": ["AAPL", "MSFT", "GOOGL", "AMZN"],
            "horizons": [5, 21],
        },
        "etfs": {
            "asset_col": "symbol",
            "assets": ["SPY", "QQQ", "IWM", "EFA", "TLT"],
            "horizons": [21],
        },
    }
    config = CS_CONFIGS.get(cs_id)
    if not config:
        return

    rng = np.random.default_rng(42)
    models_dir = cs_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for horizon in config["horizons"]:
        pred_file = models_dir / f"predictions_reg_{horizon}d.parquet"
        if pred_file.exists():
            continue
        n_days = 60
        rows = []
        for i in range(n_days):
            for asset in config["assets"]:
                rows.append(
                    {
                        "timestamp": f"2024-{(i // 22) + 1:02d}-{(i % 22) + 1:02d}",
                        config["asset_col"]: asset,
                        "prediction": float(rng.normal(0, 0.01)),
                    }
                )
        df = _pl.DataFrame(rows).with_columns(_pl.col("timestamp").str.to_date().alias("timestamp"))
        df.write_parquet(str(pred_file))


def _write_if_missing(path: Path, data: dict) -> None:
    """仅当 JSON 文件尚不存在时才写入。"""
    if path.exists():
        return
    path.write_text(json.dumps(data, indent=2))


def seed_results(output_dir: Path, case_study_ids: list[str]) -> None:
    """将最小结果 fixture 写入测试输出目录。

    创建：
    1. results/*.json — 供部分下游比较使用的旧版格式
    2. run_log/registry.db — 供 case_study_insights 和 model_analysis 查询的 SQLite registry
    3. results/causal_dml.json — Ch15 因果分析结论
    4. results/ch08_features.json、ch09_temporal.json — Ch08/09 摘要

    仅写入尚不存在的文件（同一测试会话中运行的上游笔记本可能已经生成真实结果）。
    """
    for cs_id in case_study_ids:
        setup_path = CS_ROOT / cs_id / "config" / "setup.yaml"
        if not setup_path.exists():
            continue

        setup = yaml.safe_load(setup_path.read_text())
        primary_label = setup.get("labels", {}).get("primary")
        if not primary_label:
            continue

        # 获取此案例研究的所有标签配置
        labels = [primary_label]
        variants = setup.get("labels", {}).get("variants", [])
        if isinstance(variants, list):
            labels.extend(v if isinstance(v, str) else v.get("name", "") for v in variants)

        cs_dir = output_dir / cs_id
        results_dir = cs_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        for label in labels:
            if not label:
                continue

            # 线性模型 fixture
            linear_path = results_dir / f"linear_{label}.json"
            if not linear_path.exists():
                linear_path.write_text(json.dumps(_linear_fixture(label), indent=2))

            # GBM 模型 fixture
            gbm_path = results_dir / f"gbm_{label}.json"
            if not gbm_path.exists():
                gbm_path.write_text(json.dumps(_gbm_fixture(label), indent=2))

            # TabDL 模型 fixture
            tabdl_path = results_dir / f"tabular_dl_{label}.json"
            if not tabdl_path.exists():
                tabdl_path.write_text(json.dumps(_tabular_dl_fixture(label), indent=2))

        # Registry DB——insights 和分析笔记本的主要数据源
        _seed_registry_db(cs_dir, cs_id, primary_label)

        # 为 registry 中的所有哈希回填预测 parquet
        # （必须在 _seed_registry_db 之后运行，即使 registry 已经预先播种也要运行）
        _backfill_all_prediction_parquets(cs_dir, cs_id)
        _drop_stale_conformal_widths(cs_dir)
        _normalize_prediction_timestamp_zone(cs_dir)
        _record_prediction_artifact_digests(cs_dir)
        _drop_legacy_conformal_widths(cs_dir)

        # 为 registry 中所有回测哈希回填 daily_returns.parquet，使解析回测哈希并读取日收益产物的下游笔记本
        # （例如 17/01_portfolio_metrics）有文件可加载。
        # 必须在外层循环运行，因为模式已是最新版本时 _seed_registry_db 会提前返回，跳过任何提交后处理。
        _backfill_all_backtest_artifacts(cs_dir)

        # Ch15 因果分析结论
        _seed_causal_json(results_dir, cs_id, primary_label)

        # Ch08/09 特征和时间摘要
        _seed_feature_json(results_dir, cs_id)
        _seed_temporal_json(results_dir, cs_id)

        # Ch25 实时模拟演示预测
        _seed_demo_predictions(cs_dir, cs_id, primary_label)
