"""实验注册表的存储、schema 与文件系统辅助函数。"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ..runtime import worktree_marker
from .specs import (
    IDENTITY_VERSION,
    _validate_spec,
    training_hash_from_spec,
)

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
UTC = UTC

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
#
# 下方 SQL 中不要加入说明文字。SQLite 会将表的 CREATE 语句原样存入 `sqlite_master`，并在
# 执行 `ALTER TABLE ... DROP COLUMN` 时重新解析；若语句末尾带有 `--` 注释，该次重新解析会
# 因 "incomplete input" 失败。因此，为后续读者写的注释可能会在多年后导致迁移失败。应在此处，
# 或在添加列的迁移上方说明列的用途。
#
# `prediction_metrics.direction_label_error` 说明为何已声明对应的方向标签，但针对它计算仍未
# 成功时，`direction_label` 会是 NULL；若无该字段，此 NULL 会与“该标签未声明方向标签”无法区分。
# 此列在 schema 中显式声明，而不交给 `_upsert_wide_metrics` 自动添加。自动添加会根据首次写入
# 的值确定列类型：健康注册表中成功运行会写入 None，从而使该列成为 REAL，后续所有文字错误说明
# 都会写入数值列。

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
    elapsed_s         REAL,
    runtime_json      TEXT,
    identity_version  INTEGER,
    execution_tier    TEXT
);

CREATE INDEX IF NOT EXISTS idx_training_family_label ON training_runs(family, label);
CREATE INDEX IF NOT EXISTS idx_training_config_name ON training_runs(config_name);

CREATE TABLE IF NOT EXISTS training_identity_migrations (
    target_training_hash TEXT PRIMARY KEY REFERENCES training_runs(training_hash),
    source_training_hash TEXT NOT NULL,
    target_spec_json     TEXT NOT NULL,
    prediction_map_json TEXT NOT NULL,
    proof_json          TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_migration_source
    ON training_identity_migrations(source_training_hash);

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

CREATE TABLE IF NOT EXISTS prediction_coverage (
    prediction_hash     TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
    expected_key_digest TEXT NOT NULL,
    actual_key_digest   TEXT NOT NULL,
    n_expected          INTEGER NOT NULL,
    n_actual            INTEGER NOT NULL,
    n_duplicates        INTEGER NOT NULL,
    n_missing           INTEGER NOT NULL,
    n_extra             INTEGER NOT NULL,
    n_null              INTEGER NOT NULL,
    n_non_finite        INTEGER NOT NULL,
    n_folds_expected    INTEGER NOT NULL,
    n_folds_actual      INTEGER NOT NULL,
    schema_json          TEXT NOT NULL,
    artifact_digest      TEXT NOT NULL,
    status              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_metrics (
    prediction_hash  TEXT PRIMARY KEY REFERENCES prediction_sets(prediction_hash),
    computed_at      TEXT NOT NULL,
    ic_mean REAL, ic_std REAL, ic_t REAL, n_folds REAL,
    pct_positive REAL, task_type TEXT,
    accuracy REAL, balanced_accuracy REAL, auc_roc REAL, auc_pr REAL,
    log_loss REAL, brier_score REAL,
    direction_label_error TEXT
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
    elapsed_s        REAL,
    artifact_digests_json TEXT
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
    -- Which estimator produced dml_se_hac: "driscoll_kraay", "newey_west", or
    -- "failed". Without it the row cannot say what its own standard error is, and
    -- the two robust estimators differ by whether the caller supplied decision-time
    -- groups. manual_dml_timeseries used to seed se_hac with the HC0 value and report
    -- a successful Driscoll-Kraay whatever happened, so a fallback was indistinguishable
    -- from a robust result in the row, in the p-value, and in the prose.
    covariance_type  TEXT,
    p_value_hac      REAL,
    naive_effect     REAL,
    confounding_bias_pct REAL,
    refutation_p     REAL,
    refutation_n_successful INTEGER,
    refutation_placebo_json TEXT,
    -- The placebo t-statistics behind refutation_p, which is the statistic the
    -- test is computed on since the correction. The thetas
    -- above stay because they are still what a reader wants to see on the effect scale,
    -- but a figure drawn from them no longer shows the distribution the p-value came
    -- from: permuting the treatment inflates var(T_res) and shrinks every placebo theta
    -- toward zero, which is the defect. Two columns because these are two quantities.
    refutation_placebo_t_json TEXT,
    -- The share of treatment rows block permutation could not move, because they sit in
    -- segments too short to hold two blocks. The runner warns that it must be read
    -- alongside the p-value - the bias runs toward p = 1 - and the warning fires only on
    -- a fresh fit, so without the column a reader who regenerates the result from the
    -- registry gets the p-value and no way to see whether to trust it.
    refutation_frozen_fraction REAL,
    spec_json        TEXT,
    notebook         TEXT,
    started_at       TEXT,
    elapsed_s        REAL,
    git_commit       TEXT,
    -- The causal identity this run retires, mirroring official_populations. A causal
    -- refit produces a second canonical identity for the same label, and without a
    -- declared chain CausalResult.one sees two and refuses forever - there is no
    -- recency rule to fall back on, and there should not be one in a registry that is
    -- otherwise entirely spec-addressed. Declared by a person through the notebook's
    -- SUPERSEDES_CAUSAL parameter, never inferred from created_at.
    supersedes_hash  TEXT REFERENCES causal_runs(causal_hash),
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
    -- The trials the correction was computed over, which is the K a notebook prints
    -- beside a deflated Sharpe and so has to be the K that deflated it.
    k_variants                  INTEGER NOT NULL,
    -- The configurations the cohort holds. Larger than k_variants exactly when a
    -- regularisation grid ran past the point where the penalty stops binding and
    -- several configurations produced one series; see uncertainty._distinct_trials.
    k_variants_submitted        INTEGER,
    -- sha256 over the cohort's sorted member backtest hashes. A count cannot say
    -- which variants a stored correction was computed over: swap one retired member
    -- for one live member and k_variants is unchanged, so a reader comparing counts
    -- accepts a correction from a different cohort than the one it asked for.
    member_digest               TEXT,
    -- The members that digest covers, as a sorted JSON array. The digest is one-way, so
    -- with it alone verifying a row means rebuilding the member list from the registry
    -- and re-hashing it - and that rebuild replays every selection rule in force when
    -- the row was written. When one has moved since, a real membership disagreement is
    -- indistinguishable from a rule change. Stored, the comparison is against a fact and
    -- names the members that differ; see uncertainty.cohort_membership_diff.
    members_json                TEXT,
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

-- What a sweep found when it measured a member's cross-sectional coverage. The sweep and the
-- carrier resolver used to answer "which predictions are admissible" separately: the sweep
-- through `prediction_members_in_force`, which charges every member against the feature panel
-- it was offered, and the resolver through `full_coverage_prediction_sql`, whose `ic_n_days`
-- bar counts decision days and cannot see a family that scored every day for half the
-- universe. The resolver was the looser of the two, so a prediction the sweep refused to
-- backtest could still carry the case study.
--
-- Recording the measurement makes them one object rather than two implementations that agree
-- by inspection. Only members a sweep actually measured appear here; a member nothing has
-- measured is absent, which is not the same as admitted and is what the readers treat it as.
--
-- The counts are stored beside the verdict because nothing else in the registry holds the
-- declared denominator. `prediction_coverage.n_expected` is built by the model family's own
-- adapter from its own prepared fold inputs, so it says the model produced what it set out to
-- produce and cannot say how much of the declared universe that was. Measured on
-- sp500_equity_option_analytics: all 140 predictions this table rules `admitted = 0` carry a
-- `prediction_coverage` row reading `status = 'complete'` and `n_missing = 0`, whose
-- `n_expected` values (125,119 / 126,458 / 126,478) are exactly the narrowed numerators here
-- against `n_declared` of 246,641 / 248,460 / 249,373. Both are true of the same predictions,
-- and only one of them answers "did this cover the cross-section its peers ranked".
-- The five counts, in the order they narrow: `n_declared` is the (entity, session) pairs the
-- label declares for the split; `n_delivered` is how many of those this prediction set
-- carries; `n_offered` is how many of `n_declared` the input feature panel reached, so a
-- family is charged for what it lost rather than for what it was never given, and is NULL
-- when no panel was supplied; `n_delivered_offered` is how many of `n_offered` the set
-- carries, and that over `n_offered` is the ratio the admissibility threshold applies to.
-- `n_entities_declared` is the width of the declared cross-section. All five are NULL on a
-- member no sweep has measured, because zero of zero is a measurement and absence is not.
CREATE TABLE IF NOT EXISTS prediction_admissibility (
    prediction_hash      TEXT PRIMARY KEY,
    admitted             INTEGER NOT NULL,
    reason               TEXT,
    recorded_at          TEXT NOT NULL,
    git_commit           TEXT,
    n_declared           INTEGER,
    n_delivered          INTEGER,
    n_offered            INTEGER,
    n_delivered_offered  INTEGER,
    n_entities_declared  INTEGER
);

CREATE INDEX IF NOT EXISTS idx_prediction_admissibility_admitted
    ON prediction_admissibility(admitted);

CREATE TABLE IF NOT EXISTS candidate_sets (
    set_hash                 TEXT PRIMARY KEY,
    name                     TEXT NOT NULL,
    member_kind              TEXT NOT NULL,
    comparison_contract_json TEXT NOT NULL,
    created_at               TEXT NOT NULL,
    git_commit               TEXT,
    supersedes_hash          TEXT
);

CREATE TABLE IF NOT EXISTS candidate_set_members (
    set_hash    TEXT NOT NULL REFERENCES candidate_sets(set_hash),
    member_hash TEXT NOT NULL,
    ordinal     INTEGER NOT NULL,
    PRIMARY KEY (set_hash, ordinal),
    UNIQUE (set_hash, member_hash)
);

-- A candidate set is identified by its members and its comparison contract, so two names for
-- the same comparison resolve to one `candidate_sets` row. The binding therefore cannot live
-- on that row: a union that adds nothing to one of its inputs has the input's identity and its
-- own name, and both names have to resolve. Lineage is per name, because superseding is a
-- statement about which generation of a named comparison is in force.
CREATE TABLE IF NOT EXISTS candidate_set_names (
    name            TEXT NOT NULL,
    set_hash        TEXT NOT NULL REFERENCES candidate_sets(set_hash),
    supersedes_hash TEXT,
    created_at      TEXT NOT NULL,
    git_commit      TEXT,
    PRIMARY KEY (name, set_hash)
);

CREATE INDEX IF NOT EXISTS idx_candidate_set_names_hash ON candidate_set_names(set_hash);


CREATE TABLE IF NOT EXISTS execution_attempts (
    attempt_id          TEXT PRIMARY KEY,
    scientific_identity TEXT NOT NULL,
    status              TEXT NOT NULL,
    diagnostics_json    TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    completed_at        TEXT
);

CREATE INDEX IF NOT EXISTS idx_execution_attempt_identity
    ON execution_attempts(scientific_identity, started_at);

CREATE TABLE IF NOT EXISTS candidate_fold_completions (
    training_hash           TEXT NOT NULL REFERENCES training_runs(training_hash),
    candidate_identity      TEXT NOT NULL,
    fold_id                 INTEGER NOT NULL,
    fitted_state_path       TEXT NOT NULL,
    fitted_state_digest     TEXT NOT NULL,
    prediction_shard_path   TEXT NOT NULL,
    prediction_shard_digest TEXT NOT NULL,
    resolved_settings_json  TEXT NOT NULL,
    completed_at            TEXT NOT NULL,
    PRIMARY KEY (training_hash, candidate_identity, fold_id)
);

CREATE TABLE IF NOT EXISTS official_populations (
    population_hash  TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    member_kind      TEXT NOT NULL,
    snapshot_json    TEXT NOT NULL,
    supersedes_hash  TEXT REFERENCES official_populations(population_hash),
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_population_name
    ON official_populations(name, created_at);

CREATE TABLE IF NOT EXISTS official_population_members (
    population_hash TEXT NOT NULL REFERENCES official_populations(population_hash),
    member_hash     TEXT NOT NULL,
    ordinal         INTEGER NOT NULL,
    PRIMARY KEY (population_hash, ordinal),
    UNIQUE (population_hash, member_hash)
);

CREATE TABLE IF NOT EXISTS overlay_references (
    result_hash TEXT NOT NULL,
    result_kind TEXT NOT NULL,
    source_root TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (result_hash, result_kind)
);

CREATE TABLE IF NOT EXISTS decision_artifacts (
    decision_hash       TEXT PRIMARY KEY,
    decision_kind       TEXT NOT NULL,
    spec_json           TEXT NOT NULL,
    artifact_digest     TEXT NOT NULL,
    canonical           INTEGER NOT NULL,
    created_at          TEXT NOT NULL
);

-- One declared edge per superseded input artifact: "the file registered runs pin as
-- `supersedes_sha256` was deliberately replaced by `sha256`". A training run fits on
-- whatever is on disk, so without a declaration a regenerated artifact silently mixes two
-- vintages into one population. `register_training_run` refuses
-- an undeclared change and `declare_artifact_supersession` is how an author declares one.
CREATE TABLE IF NOT EXISTS artifact_supersessions (
    artifact_name      TEXT NOT NULL,
    sha256             TEXT NOT NULL,
    supersedes_sha256  TEXT NOT NULL,
    declared_at        TEXT NOT NULL,
    PRIMARY KEY (artifact_name, supersedes_sha256)
);

"""


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _git_hash() -> str | None:
    """返回 ``git_commit`` 列使用的短提交哈希，并附带工作树标记。

    根据进程工作目录解析；该目录就是 notebook 自身所在目录，因此返回值标识运行时使用的
    checkout。工作树标记用于区分源码可追溯与不可追溯的记录；见
    :func:`case_studies.utils.runtime.worktree_marker`。
    """
    try:
        commit = (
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
    return commit + worktree_marker()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


VALID_STAGES = {"signal", "allocation", "cost_sensitivity", "risk_overlay"}


def _stage_filter_clause(
    stage: str | None, chapter_filter: str | None = None
) -> tuple[str, list[str]]:
    """构造 SQL WHERE 子句片段，用于按阶段筛选。

    使用参数化查询，并返回 (clause, params)。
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

    若同时提供 ``case_dir`` 和 ``prediction_hash``，还会检查
    ``prediction_sets.split``：若预测集属于 ``split='holdout'``，则无论规格内容如何，
    阶段都强制设为 ``'holdout'``。即使 rank-1 血缘延伸到了 allocation 或 risk_overlay
    阶段的策略，此规则仍可让所有留出期回测都通过 ``stage='holdout'`` 识别。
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
            # 注册表尚未初始化，继续根据规格推断。
            pass
    strategy = spec.get("strategy", spec)
    # 先读取显式标签，再读取风险配置块，因为标签表示调用方正在执行的阶段，而风险配置块只说明策略
    # 包含哪些内容。当前回测顺序是先风险阶段、后成本敏感性，因此成本敏感性会运行于风险阶段的优胜者，
    # 每条成本记录也都会带有风险叠加设置。若优先根据叠加设置推断阶段，就会使真正的成本敏感性运行
    # 无法识别为 `cost_sensitivity`。在 sp500_equity_option_analytics 中测得：基于 `trailing_5pct`
    # 承载者的 17 个成本网格点全都被登记为 `risk_overlay`。
    #
    # 当成本和风险还是资产配置下的并行分支时，此问题不会发生，因为成本运行不带风险叠加设置，
    # 阶段会继续按标签判断。
    chapter = spec.get("chapter", "")
    if chapter == "ch18":
        return "cost_sensitivity"
    risk = strategy.get("risk", {})
    if risk and risk.get("name") != "baseline":
        return "risk_overlay"
    if "allocation" in strategy:
        alloc = strategy["allocation"]
        if isinstance(alloc, dict) and alloc.get("method", "equal_weight") != "equal_weight":
            return "allocation"
    return "signal"


# ---------------------------------------------------------------------------
# 路径辅助函数
# ---------------------------------------------------------------------------


def _case_dir(case_study: str) -> Path:
    """解析案例研究目录，并遵循 ML4T_OUTPUT_DIR 设置。"""
    from utils.paths import get_case_study_dir

    return get_case_study_dir(case_study)


def _run_log_dir(case_dir: Path) -> Path:
    return case_dir / "run_log"


def _registry_db_path(case_dir: Path) -> Path:
    return _run_log_dir(case_dir) / "registry.db"


def _training_dir(case_dir: Path, t_hash: str) -> Path:
    return _run_log_dir(case_dir) / "training" / t_hash


def get_training_dir(case_study: str, spec: dict) -> Path:
    """预先确定某个规格对应的训练制品目录。

    用于在训练前获取 save_dir，使模型制品（提升器、系数和学习曲线）可直接写入注册表。

    Usage::

        spec = build_training_spec("gbm", "default_mse", "fwd_ret_21d", ...)
        train_dir = get_training_dir("etfs", spec)
        result = train_gbm_config(config, folds, save_dir=train_dir, ...)
        register_training_run("etfs", spec=spec)  # spec.json written, boosters already in place

    返回值
    -------
    Path
        ``run_log/training/{hash}/`` for this spec.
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
    # 允许多个写入方并发访问（例如并行回填、notebook 和脚本同时写入同一注册表）。SQLite 驱动
    # 超时设为 120 秒，服务端 busy_timeout 为 60 秒。若不设置这些超时，任何短暂的写入冲突
    # 都会立即触发 "database is locked" 错误。
    db = sqlite3.connect(str(db_path), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    # 执行 CREATE TABLE IF NOT EXISTS 之前，先迁移现有数据库。
    _migrate_registry(db)
    db.executescript(REGISTRY_SCHEMA_SQL)
    _backfill_candidate_set_names(db)
    _declare_uncertainty_columns(db)
    return db


def _backfill_candidate_set_names(db: sqlite3.Connection) -> None:
    """为每个已存储候选集补上其身份记录中对应的名称。

    `candidate_sets` 每组成员只保存一行，因此其中的 `name` 列只能记录这组成员第一次写入时
    使用的名称；同一组成员的第二个名称无处保存，因而被丢弃。现在名称绑定保存在
    `candidate_set_names` 中，本函数会将已有绑定迁移过去。此操作在 schema 脚本之后运行，
    而不放在 `_migrate_registry` 中，因为后者运行时该表尚不存在。

    每条现有记录迁移一个绑定，并保留该行的血缘信息，使迁移后的注册表仍可解析之前所有名称。

    写入前会先进行读取探测，这一点比看起来更重要。每条访问注册表的路径都会调用
    `_open_registry`，因此无条件执行 `INSERT ... SELECT` 会在每次打开时都获取写锁；而
    `busy_timeout` 为 60 秒，争用中的一次打开就会阻塞一分钟。探测本身是可覆盖查询条件的只读
    操作，能立即返回；回填完成后（即首次打开后）也不会再获取写锁。
    """
    pending = db.execute(
        "SELECT EXISTS (SELECT 1 FROM candidate_sets s WHERE NOT EXISTS ("
        "  SELECT 1 FROM candidate_set_names n"
        "  WHERE n.name = s.name AND n.set_hash = s.set_hash))"
    ).fetchone()[0]
    if not pending:
        return
    db.execute(
        "INSERT OR IGNORE INTO candidate_set_names "
        "(name, set_hash, supersedes_hash, created_at, git_commit) "
        "SELECT name, set_hash, supersedes_hash, created_at, git_commit FROM candidate_sets"
    )
    db.commit()


# 不确定性计算层每次运行都会产生的指标列，上方的 CREATE TABLE 语句并未列出。
# ``_upsert_wide_metrics`` 会在首次写入未知指标时自动添加新列；没有此处声明时，注册表结构
# 就取决于写入历史：从未登记回测的 ``backtest_metrics`` 有 22 列，登记过回测的则有 37 列。
# 结果是，每个读取置信区间的 notebook 在重置后刚创建的注册表上都会报错
# ``no such column: m.sharpe_ci95_lo``，而重建流程总是从这些新注册表开始。
#
# 每组列名都对应一个生产方的返回字段；生产方新增键时，应在此处同步增加：
#   backtest_metrics, backtest_fold_metrics  <- compute_backtest_uncertainty (utils/uncertainty.py)
#   prediction_metrics                       <- the ic_/auc_ blocks in registry/metrics.py
_BACKTEST_UNCERTAINTY_COLUMNS = (
    "sharpe_se_lo",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "sortino_ci95_lo",
    "sortino_ci95_hi",
    "ann_return_hac_se",
    "ann_return_ci95_lo",
    "ann_return_ci95_hi",
    "max_dd_ci95_lo",
    "max_dd_ci95_hi",
    "calmar_ci95_lo",
    "calmar_ci95_hi",
    "psr_pvalue",
    "bootstrap_block_length",
    "bootstrap_n",
)

# 每次运行都由 `compute_portfolio_metrics` 写入：投资路径是否亏尽本金，以及发生时对应的期间索引。
_BACKTEST_RUIN_COLUMNS = ("ruin", "ruin_period")

# 每次运行都由 `RiskTriggerLog.as_metrics` 写入：各项已声明风险控制触发的次数；若未声明相应
# 风险控制，则写入 NULL。
_BACKTEST_RISK_TRIGGER_COLUMNS = (
    "risk_triggers",
    "risk_triggers_stop_loss",
    "risk_triggers_trailing_stop",
    "risk_triggers_time_exit",
    "risk_triggers_max_drawdown",
    "risk_triggers_daily_loss",
)

_DECLARED_METRIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "backtest_metrics": _BACKTEST_UNCERTAINTY_COLUMNS
    + _BACKTEST_RUIN_COLUMNS
    + _BACKTEST_RISK_TRIGGER_COLUMNS,
    # 同时记录 n_periods：数据折表会声明 n_days，指标计算过程则会写入这两个值。
    "backtest_fold_metrics": _BACKTEST_UNCERTAINTY_COLUMNS
    + _BACKTEST_RUIN_COLUMNS
    + ("n_periods",),
    "prediction_metrics": tuple(
        f"{metric}_{suffix}"
        for metric in ("ic", "auc")
        for suffix in (
            "mean_daily",
            "std_daily",
            "n_days",
            "se_naive",
            "naive_lo",
            "naive_hi",
            "se_hac",
            "ci_lo",
            "ci_hi",
            "t_hac",
            "p_hac",
            "hac_lag",
            "boot_lo",
            "boot_hi",
            "boot_block",
        )
    )
    # 两个生产方各自采用不同的名称：IC 带有正负号，因此统计的是高于零的日期比例；而 AUC 的
    # 空基准值是 0.5。
    + ("ic_pct_positive", "auc_pct_above_null"),
}


def _declare_uncertainty_columns(db: sqlite3.Connection) -> None:
    """确保每张指标表都包含完整字段，无论当前是否已有数据写入。"""
    for table, columns in _DECLARED_METRIC_COLUMNS.items():
        existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        for column in columns:
            if column not in existing:
                db.execute(f'ALTER TABLE {table} ADD COLUMN "{column}" REAL')
    db.commit()


def _table_has_column(db: sqlite3.Connection, table: str, column: str) -> bool:
    """检查表中是否包含指定列。"""
    return column in {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def current_causal_identities(
    db, *, label: str, tier: str = "canonical", exclude: str | None = None
) -> list[str]:
    """返回读取方当前对 *label* 会解析到的因果身份。

    当某行规格包含当前 ``identity_version``、其 ``execution_tier`` 与请求值一致，且没有其他
    行声明要替代它时，该行才是当前记录。

    解析逻辑集中放在此处，而不是分别放在两个调用方旁边，以确保只有一个推导规则。
    ``CausalResult.one`` 决定读取方会解析什么；``register_causal_run`` 决定允许写入什么。若
    二者推导的集合不一致，注册过程就可能因读取方看不到的歧义而被拒绝，或写入一个读取方无法
    解析的身份。第一版曾复制了两份逻辑，结果不到一小时两处规则就不一致：一处统计所有
    SUPPORTED_IDENTITY_VERSION，另一处仅统计当前版本；因此已有旧版记录时，该标签的首个 v3
    注册无法通过。以读取方使用的规则为准，因为用户最终会通过读取方访问记录。
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()}
    supersedes_column = (
        "supersedes_hash" if "supersedes_hash" in columns else "NULL AS supersedes_hash"
    )
    rows = db.execute(
        f"SELECT causal_hash, spec_json, {supersedes_column} FROM causal_runs "
        "WHERE label = ? ORDER BY causal_hash",
        (label,),
    ).fetchall()
    retired = {row[2] for row in rows if row[2]}
    current = []
    for causal_hash, spec_json, _ in rows:
        spec = json.loads(spec_json or "{}")
        if spec.get("identity_version") != IDENTITY_VERSION:
            continue
        if str(spec.get("execution_tier", tier)) != tier:
            continue
        if causal_hash in retired or causal_hash == exclude:
            continue
        current.append(causal_hash)
    return current


def causal_identities_retired(db, *, label: str) -> set[str]:
    """返回被其他记录声明为替代对象的所有因果哈希。"""
    columns = {row[1] for row in db.execute("PRAGMA table_info(causal_runs)").fetchall()}
    if "supersedes_hash" not in columns:
        return set()
    return {
        row[0]
        for row in db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE label = ? AND supersedes_hash IS NOT NULL",
            (label,),
        ).fetchall()
    }


def _migrate_registry(db: sqlite3.Connection) -> None:
    """对现有注册表应用增量 schema 迁移。"""
    # 检查 backtest_runs 表是否存在
    tables = {
        row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if not tables:
        return  # 新数据库——schema 脚本会创建所有内容

    # 迁移 1：为 backtest_runs 添加 stage 列。
    cols: set[str] = set()
    if "backtest_runs" in tables:
        cols = {row[1] for row in db.execute("PRAGMA table_info(backtest_runs)").fetchall()}
        if "stage" not in cols:
            db.execute("ALTER TABLE backtest_runs ADD COLUMN stage TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_backtest_stage ON backtest_runs(stage)")
            cols.add("stage")

    # 迁移 2：为 training_runs 添加运行时列。
    if "training_runs" in tables:
        tr_cols = {row[1] for row in db.execute("PRAGMA table_info(training_runs)").fetchall()}
        training_columns = {
            "config_name": "TEXT",
            "spec_json": "TEXT",
            "git_commit": "TEXT",
            "entry_point": "TEXT",
            "started_at": "TEXT",
            "elapsed_s": "REAL",
            "runtime_json": "TEXT",
            "identity_version": "INTEGER",
            "execution_tier": "TEXT",
        }
        for column, sql_type in training_columns.items():
            if column not in tr_cols:
                db.execute(f"ALTER TABLE training_runs ADD COLUMN {column} {sql_type}")

    if "prediction_sets" in tables:
        prediction_cols = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_sets)").fetchall()
        }
        prediction_columns = {"checkpoint_value": "INTEGER", "checkpoint_kind": "TEXT"}
        for column, sql_type in prediction_columns.items():
            if column not in prediction_cols:
                db.execute(f"ALTER TABLE prediction_sets ADD COLUMN {column} {sql_type}")

    if "cohort_metrics" in tables:
        cohort_cols = {row[1] for row in db.execute("PRAGMA table_info(cohort_metrics)").fetchall()}
        if "member_digest" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN member_digest TEXT")
        # cohort 包含的配置数与校正所基于的试验数并不相同：正则化网格达到饱和后，仍可能提交多个
        # 配置，最终只产生一个序列。`k_variants` 才是试验数，因为它就是打印在 deflated Sharpe
        # 旁边的 K；该字段记录提交了多少配置，二者结合可说明网格超出饱和范围多少。见
        # `uncertainty._distinct_trials`。
        if "k_variants_submitted" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN k_variants_submitted INTEGER")
        if "members_json" not in cohort_cols:
            db.execute("ALTER TABLE cohort_metrics ADD COLUMN members_json TEXT")

    if "prediction_coverage" in tables:
        coverage_cols = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_coverage)").fetchall()
        }
        if "schema_json" not in coverage_cols:
            db.execute("ALTER TABLE prediction_coverage ADD COLUMN schema_json TEXT")
        if "artifact_digest" not in coverage_cols:
            db.execute("ALTER TABLE prediction_coverage ADD COLUMN artifact_digest TEXT")

    if "prediction_admissibility" in tables:
        admissibility_columns = {
            "n_declared": "INTEGER",
            "n_delivered": "INTEGER",
            "n_offered": "INTEGER",
            "n_delivered_offered": "INTEGER",
            "n_entities_declared": "INTEGER",
        }
        existing_admissibility = {
            row[1] for row in db.execute("PRAGMA table_info(prediction_admissibility)").fetchall()
        }
        for column, sql_type in admissibility_columns.items():
            if column not in existing_admissibility:
                db.execute(f"ALTER TABLE prediction_admissibility ADD COLUMN {column} {sql_type}")

    # 迁移 2b：为 backtest_runs 添加运行时列。
    if "backtest_runs" in tables:
        backtest_columns = {
            "spec_json": "TEXT",
            "stage": "TEXT",
            "git_commit": "TEXT",
            "started_at": "TEXT",
            "elapsed_s": "REAL",
            "artifact_digests_json": "TEXT",
        }
        for column, sql_type in backtest_columns.items():
            if column not in cols:
                db.execute(f"ALTER TABLE backtest_runs ADD COLUMN {column} {sql_type}")

    # 成功的安慰剂抽样次数决定反证检验是否有能力拒绝原假设：加一校正会将 p 值下限设为
    # 1 / (n + 1)，因此抽样次数不超过 19 时，无论数据如何都无法通过。若不记录次数，只
    # 有 refutation_p 的读取方就无法区分统计功效不足和检验失败。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_n_successful"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_n_successful INTEGER")

    # 只追加列，无需重算：该列不属于因果计算规格，不会改变因果哈希，也不会使已登记记录失效。
    if "causal_runs" in tables and not _table_has_column(db, "causal_runs", "supersedes_hash"):
        db.execute("ALTER TABLE causal_runs ADD COLUMN supersedes_hash TEXT")

    # 与上一列相同的候选集版本。候选集根据会迁移的注册表生成，因此重新运行固定候选集的阶段，
    # 会在同一名称下再生成一个候选集；若未声明前一代身份，同一名称就会解析为两个仍有效的身份，
    # 导致所有读取方报错。
    if "candidate_sets" in tables and not _table_has_column(
        db, "candidate_sets", "supersedes_hash"
    ):
        db.execute("ALTER TABLE candidate_sets ADD COLUMN supersedes_hash TEXT")

    # 只追加列，且不参与任何哈希：注册表列不会进入规格，因此不改变身份，也不使已登记记录失效。
    # 设置此字段是因为 NULL `direction_label` 曾表示两种相反情况：“该标签未声明方向标签”——
    # `fwd_ret_24h` 在所有模型族中都合法地属于这种情况；以及“已声明方向标签，但根据该标签
    # 评分失败”——`crypto_perps_funding` 的每个 `deep_learning` 运行连续数月都属于这种情况，
    # 当时唯一记录只是成功运行后会被执行框架删除的 papermill 日志警告。为确定列类型，现予以
    # 显式声明：若由 `_upsert_wide_metrics` 自动添加，健康运行首先写入的 None 会使列类型推断为 REAL。
    if "prediction_metrics" in tables and not _table_has_column(
        db, "prediction_metrics", "direction_label_error"
    ):
        db.execute("ALTER TABLE prediction_metrics ADD COLUMN direction_label_error TEXT")

    # 区块置换无法移动的处理样本行占比。每次拟合都会计算并发出警告；但缓存命中时不会执行拟合，
    # 因此重跑时虽会报告 p 值，却无法看出该值是否因置换受限而偏向 1。该列仅为新增，且不属于
    # 因果计算规格，因此不改变因果哈希，也不使已登记记录失效。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_frozen_fraction"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_frozen_fraction REAL")

    # 计算 refutation_p 所用的安慰剂抽样值。过去仅存储标量，因此每本因果 notebook 绘制的
    # 置换分布图在注册表中没有数据来源，尽管正文进行了介绍，图表仍被保护条件拦截而显示为空。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_placebo_json"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_placebo_json TEXT")

    # 进行校正后，refutation_p 是根据安慰剂 t 统计量计算的。此列只追加，且不属于因果计算
    # 规格，因此不会改变因果哈希。该列新增前写入的行保留 NULL，这是如实的记录：那次运行的
    # p 值基于原始 theta 计算，无法将其背后的抽样值还原为 t 统计量尺度。
    if "causal_runs" in tables and not _table_has_column(
        db, "causal_runs", "refutation_placebo_t_json"
    ):
        db.execute("ALTER TABLE causal_runs ADD COLUMN refutation_placebo_t_json TEXT")

    # 记录哪个协方差估计器生成了 dml_se_hac。此列只追加，且不属于因果计算规格，因此不改变
    # 因果哈希，也不使已登记记录失效。此列新增前写入的行保留 NULL，这是如实的记录：当时并未
    # 记录估计器信息，且无法事后归因，因为后备路径曾将 HC0 数值记在 robust 名称之下。
    if "causal_runs" in tables and not _table_has_column(db, "causal_runs", "covariance_type"):
        db.execute("ALTER TABLE causal_runs ADD COLUMN covariance_type TEXT")

    # 迁移 3：指标表从长格式转为宽格式。
    if "prediction_metrics" in tables:
        pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
        if "metric" in pm_cols:
            _migrate_tall_to_wide(db)

    # 迁移 4：task_type 从数值编码（1.0 / 0.0）改为字符串
    #（"classification" / "regression"）。schema 现为 TEXT，但旧行仍使用浮点数编码；
    # 若不迁移，筛选 ``task_type = 'classification'`` 的使用方就会漏掉这些记录。
    #
    # 写入前先查询，因为所有访问注册表的路径都会调用 `_open_registry`；即使没有匹配行，`UPDATE`
    # 也会获取写锁。`busy_timeout` 为 60 秒时，一次有锁争用的打开操作就会等待一分钟，而上次
    # 转换完最后一条旧记录后，本无需再次改写。预查询使用相同条件读取，并在不修改表的情况下判断
    # 是否需要迁移。
    for table in ("prediction_metrics", "fold_metrics"):
        if table not in tables:
            continue
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}  # noqa: S608
        if "task_type" not in columns:
            continue
        legacy = db.execute(
            f"SELECT EXISTS (SELECT 1 FROM {table} "  # noqa: S608
            "WHERE task_type IN (1, 1.0, '1', '1.0', 0, 0.0, '0', '0.0'))"
        ).fetchone()[0]
        if not legacy:
            continue
        db.execute(
            f"UPDATE {table} SET task_type = 'classification' "  # noqa: S608
            "WHERE task_type IN (1, 1.0, '1', '1.0')"
        )
        db.execute(
            f"UPDATE {table} SET task_type = 'regression' "  # noqa: S608
            "WHERE task_type IN (0, 0.0, '0', '0.0')"
        )

    db.commit()


# ---------------------------------------------------------------------------
# 迁移 3：指标表从 tall（每行一项指标）→ wide（每列一项指标）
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
    """将四张指标表从长格式（每行一项指标）透视为宽格式（每列一项指标）。

    自动检测数据中不在预定义列表里的指标名称，并将其添加为列。
    """
    logger.info("Migrating metric tables from tall to wide format...")

    for table, spec in _TALL_TO_WIDE_TABLES.items():
        tall_table = f"_{table}_tall"
        key_cols = spec["key_cols"]
        known_metrics = spec["metrics"]

        # 检查该表是否仍为长格式
        if not _table_has_column(db, table, "metric"):
            continue

        # 查找数据中所有未列入预定义名单的指标名称
        existing_metrics = {
            row[0] for row in db.execute(f"SELECT DISTINCT metric FROM {table}").fetchall()
        }
        extra_metrics = sorted(existing_metrics - set(known_metrics))
        all_metrics = known_metrics + extra_metrics

        # 重命名旧表
        db.execute(f"ALTER TABLE {table} RENAME TO {tall_table}")

        # 删除旧的用户创建索引（无法删除的自动索引除外）
        for idx_row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name=?",
            (tall_table,),
        ).fetchall():
            if not idx_row[0].startswith("sqlite_autoindex_"):
                db.execute(f"DROP INDEX IF EXISTS {idx_row[0]}")

        # 构造透视查询 SELECT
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

        # 此时需要通过 schema 脚本（已包含在 REGISTRY_SCHEMA_SQL 中）创建新宽表，但必须先添加额外指标列。
        # _open_registry 会在迁移完成后才运行 REGISTRY_SCHEMA_SQL，因此此处先根据已知列手动建表。
        _create_wide_table(db, table, key_cols, all_metrics)

        # 透视数据
        row_count_before = db.execute(f"SELECT COUNT(*) FROM {tall_table}").fetchone()[0]
        db.execute(pivot_sql)
        row_count_after = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        logger.info(f"  {table}: {row_count_before:,} tall rows → {row_count_after:,} wide rows")

        # 删除旧长表
        db.execute(f"DROP TABLE {tall_table}")

    logger.info("Migration complete. Run VACUUM to reclaim space.")


def _create_wide_table(
    db: sqlite3.Connection,
    table: str,
    key_cols: list[str],
    metric_cols: list[str],
) -> None:
    """根据给定列创建宽格式指标表。"""
    # 构造列定义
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

    # 为数据折表的第一个键列添加索引
    if len(key_cols) > 1:
        idx_name = f"idx_{table}_{key_cols[0].replace('_hash', '')}"
        db.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({key_cols[0]})")


# ---------------------------------------------------------------------------
# 文件输入输出辅助函数
# ---------------------------------------------------------------------------


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


_PREDICTION_TIME_COLUMNS = ("timestamp", "date", "datetime", "ts")


def _timestamps_as_utc(predictions, *, widen_dates: bool = False):
    """写入前，为无时区的决策时间列显式添加 UTC 时区。

    `gbm`、`linear` 和 `tabular_dl` 写入 `Datetime(_, 'UTC')`；`deep_learning` 则经由
    `flush_fold_predictions` 到达此处，其日期来自 numpy `datetime64` 数组，因此没有时区。
    在 crypto_perps_funding 中测得：578 个制品带 UTC 时区、100 个不带时区；它们的标签、数据
    折、19 个标的和 2,189 个决策时点均相同，且表示完全相同的时刻。带时区的值永远不会与无
    时区的值相等，因此两个模型族按 (timestamp, symbol) 精确连接时结果为空。假设案例研究的
    所有制品都使用同一 dtype 的代码则会丢弃这些行，而非报错。

    此处将无时区值视为 UTC，这与其原有含义相同：每个生产方都根据标签制品自身的时间轴生成这些
    时间戳，无时区值与带时区值实际表示的是同一时刻。这只是添加时区标记，不会转换墙上时间。

    `value_digest` 会忽略时区（但会区分时间单位），因此经此处重写的制品保持原摘要不变，
    不会触发不可变制品检查。出于同样的原因，时间单位有意保持不变。

    `widen_dates` 用于处理时区规则无法识别的第三种 dtype。`pl.Date` 列完全不含时区，因此
    上方的无时区分支会跳过；结果是同一案例研究中存在两种 dtype：us_equities_panel 有 688 个
    预测制品使用 `Date`（gbm、linear、tabular_dl），另有 42 个使用 `Datetime(us, 'UTC')`
   （deep_learning、latent_factors）。决策时点完全相同，所有带时区的时间值均位于午夜。
    `Date` 永远不等于 `Datetime`，因此这两个模型族按 (timestamp, symbol) 连接时会得不到任何结果。

    扩展 dtype 的操作只在读取时进行，且该标记默认为关闭；与时区标记调整不同，此操作**会改变
    摘要**：`value_digest` 会区分 `Date` 和 `Datetime`（2026-09-14 实测），因此在写入路径扩展
    dtype 会重新生成这三个模型族已登记的所有制品哈希，并导致所有相应的不可变制品检查失败。读取
    制品的调用方传入 True；`register_prediction_set` 不得这样做。
    """
    if predictions is None:
        return predictions
    try:
        import polars as pl
    except ImportError:  # pragma: no cover
        return predictions

    if isinstance(predictions, pl.DataFrame):
        naive = [
            column
            for column in _PREDICTION_TIME_COLUMNS
            if column in predictions.columns
            and isinstance(predictions.schema[column], pl.Datetime)
            and predictions.schema[column].time_zone is None
        ]
        dates = (
            [
                column
                for column in _PREDICTION_TIME_COLUMNS
                if column in predictions.columns and predictions.schema[column] == pl.Date
            ]
            if widen_dates
            else []
        )
        if not naive and not dates:
            return predictions
        return predictions.with_columns(
            *(pl.col(column).dt.replace_time_zone("UTC") for column in naive),
            *(
                pl.col(column).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
                for column in dates
            ),
        )

    # pandas 数据会直接处理，不做转换。旧版注册分支和新版分支中使用 pandas 的路径都会把调用方
    # 自己的数据框交给写入器；为此对任意数据框调用 `pl.from_pandas` 属于超出当前需求的改动。
    # 无时区的 pandas 列同样会本地化为 UTC，已有时区的列则保持原样。
    # pandas 没有 `widen_dates` 的对应处理：它没有单独的 date dtype，只有带或不带时区的
    # datetime64，而下方的无时区分支已覆盖后者。
    import pandas as pd

    if not isinstance(predictions, pd.DataFrame):
        return predictions
    naive = [
        column
        for column in _PREDICTION_TIME_COLUMNS
        if column in predictions.columns
        and pd.api.types.is_datetime64_any_dtype(predictions[column])
        and getattr(predictions[column].dtype, "tz", None) is None
    ]
    if not naive:
        return predictions
    localized = predictions.copy()
    for column in naive:
        localized[column] = localized[column].dt.tz_localize("UTC")
    return localized


def _save_parquet(path: Path, frame) -> None:
    """将 DataFrame 写入 parquet，并安全处理 pl.Object 列。

    Polars 无法直接将 ``pl.Object`` 类型的列写入 parquet（Object dtype 是不透明的 Python
    对象，而 parquet 没有对应的 schema）。写入前会逐元素调用 ``str()``，将 Object 列转换为
    ``pl.String``。这样，对有时含 Object 类型诊断列的 DL 学习曲线和训练日志进行写入时，
    结果也保持幂等。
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
# 逐折增量持久化（保障崩溃安全）
# ---------------------------------------------------------------------------


_INCREMENTAL_SHARD = re.compile(r"^(?P<stem>.+)_ep(?P<epoch>\d+)\.parquet$")


def incremental_shard_path(incr_dir: Path, config_name: str, fold: int, epoch: int) -> Path:
    """一个 (config, fold, checkpoint) 三元组唯一会写入的文件路径。"""
    return incr_dir / f"{config_name}_fold{int(fold)}_ep{int(epoch)}.parquet"


def clear_fold_predictions(incr_dir: Path, config_name: str, fold: int) -> None:
    """清除此前对该 (config, fold) 组合运行时遗留的文件。

    每个分片只写入一次，不会重写。因此若重新拟合产生的检查点少于上次运行，残留文件就可能被
    误读为本次结果。以前每折重写一个文件会隐式截断这些残留。
    """
    if not incr_dir.exists():
        return
    for path in incr_dir.glob(f"{config_name}_fold{int(fold)}_ep*.parquet"):
        path.unlink()
    legacy = incr_dir / f"{config_name}_fold{int(fold)}.parquet"
    if legacy.exists():
        legacy.unlink()


def incremental_prediction_shards(
    incr_dir: Path,
    config_name: str | None = None,
) -> list[tuple[str, int, Path]]:
    """按各分片行拼接后的顺序，返回 ``(stem, checkpoint, path)``。

    此顺序与每折写入单个文件时相同：数据折按 ``<config>_fold<fold>`` 字典序排列；每折内的
    检查点按拟合顺序升序排列。注册表身份不依赖该顺序，因为 ``published_prediction_digest``
    会对行哈希排序；但这些运行器写出的每个制品都依赖此顺序。保持顺序后，才能将本次改动与其
    替代的实现进行比较。
    """
    pattern = "*.parquet" if config_name is None else f"{config_name}_fold*.parquet"
    shards: list[tuple[str, int, Path]] = []
    legacy: list[str] = []
    for path in incr_dir.glob(pattern):
        match = _INCREMENTAL_SHARD.match(path.name)
        if match is None:
            legacy.append(path.name)
            continue
        shards.append((match["stem"], int(match["epoch"]), path))
    if legacy:
        raise ValueError(
            f"{incr_dir} holds {len(legacy)} prediction file(s) written one-per-fold by an "
            f"earlier version ({', '.join(sorted(legacy)[:3])}). They carry every checkpoint "
            f"the fold reached and would be counted a second time alongside the per-checkpoint "
            f"shards beside them. Delete the directory and re-fit."
        )
    shards.sort(key=lambda item: (item[0], item[1]))
    return shards


def incremental_prediction_files(incr_dir: Path, config_name: str | None = None) -> list[Path]:
    """按 :func:`incremental_prediction_shards` 所用相同顺序返回分片路径。"""
    return [path for _stem, _epoch, path in incremental_prediction_shards(incr_dir, config_name)]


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
    *,
    eval_actual: np.ndarray | None = None,
    eval_col: str = "eval_actual",
) -> None:
    """将每个检查点的逐折预测分别写入 parquet 分片。

    供 deep_learning、tabular_dl 和 darts_forecasting 运行器共用。处理来自 pandas
    datetime 数组的 Object 类型日期列。

    每个 (config, fold, checkpoint) 对应一个分片，且只写一次。序列模型运行器在每个检查点处
    都会传入迄今拟合过的所有检查点；过去它因此会将这些数据全部重写进每折的一个文件，使构建的
    数据帧和写入的字节量都按检查点数的平方增长。一个 nasdaq 数据折有 3,993,874 行验证数据，
    实测每个检查点占 172 MB：在总共 20 个检查点的第 20 个检查点处，写入器需要构建 3.8 GB
    数据帧，并将早已写过 19 次的文件再写一遍；该折最后写入了相当于 210 个检查点的数据，
    其中只有 20 个是新数据。已存在的分片不会重复写入。
    """
    import numpy as np
    import polars as pl

    dates_series = pl.Series(date_col, val_dates)
    if dates_series.dtype == pl.Object:
        dates_series = dates_series.map_elements(str, return_dtype=pl.String).str.to_datetime(
            strict=False
        )

    for ep, preds in checkpoint_preds.items():
        shard = incremental_shard_path(incr_dir, config_name, fold, ep)
        if shard.exists():
            continue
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
        if eval_actual is not None:
            df = df.with_columns(pl.Series(eval_col, eval_actual.astype(np.float64)))
        _save_parquet(shard, df)
        del df


def flush_fold_training_log(
    log_dir: Path,
    config_name: str,
    fold: int,
    epoch_rows: list[dict],
) -> None:
    """将某一折的逐 epoch 训练日志写入 parquet，避免崩溃时丢失数据。"""
    if not epoch_rows:
        return
    import polars as pl

    df = pl.DataFrame(epoch_rows)
    _save_parquet(log_dir / f"{config_name}_fold{fold}.parquet", df)


# ---------------------------------------------------------------------------
# 插入指标
# ---------------------------------------------------------------------------


def _upsert_wide_metrics(
    db: sqlite3.Connection,
    table: str,
    key_values: dict[str, object],
    metrics: Mapping[str, object],
    computed_at: str | None = None,
) -> None:
    """在宽格式指标表中插入或更新指标列。

    使用 SQLite 原生 UPSERT（``ON CONFLICT(key) DO UPDATE``），使部分写入保留未提供的列。
    遇到未知指标名称时，会通过 ``ALTER TABLE`` 自动添加新列。
    """
    if not metrics:
        return
    if computed_at is None:
        computed_at = _utc_now()

    # 确保所有指标列都存在，并记录其声明的 SQLite 类型，避免将字符串（例如
    # ``task_type='regression'``）一律强制转换为 float。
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
        # 字符串若存储在非 TEXT 列中，则尝试转换为 float；若失败则原样保留。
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

    # 冲突目标列为调用方提供的主键列。
    conflict_cols = ", ".join(f'"{c}"' for c in key_values.keys())
    update_clause = ", ".join(f'"{c}" = excluded."{c}"' for c in ["computed_at", *metrics.keys()])

    db.execute(
        f"INSERT INTO {table} ({quoted_cols}) VALUES ({placeholders}) "
        f"ON CONFLICT({conflict_cols}) DO UPDATE SET {update_clause}",
        insert_vals,
    )
