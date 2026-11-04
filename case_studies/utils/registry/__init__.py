"""统一的实验注册表，使用内容寻址存储。

Three-level entity model::

    training_run → prediction_set → backtest_run

每个层级都由其规格（定义身份的配置）的确定性哈希标识。数据库是精简、可查询的索引；
文件系统中的 ``spec.json`` 是事实来源。

Usage::

    from case_studies.utils.registry import (
        build_training_spec,
        load_preset,
        register_training_run,
        register_prediction_set,
        register_prediction_metrics,
        register_backtest_run,
        register_backtest_metrics,
        load_training_runs,
        load_prediction_sets,
        load_prediction_metrics,
    )

    # Build spec from preset + context
    spec = build_training_spec("gbm", "leaves_15_huber", "fwd_ret_21d",
                               n_folds=8, max_bin=63)

    # Register a training run
    training_hash = register_training_run("etfs", spec=spec)

    # Register predictions at a checkpoint
    prediction_hash = register_prediction_set(
        "etfs", training_hash,
        checkpoint_value=150, checkpoint_kind="tree_limit",
        predictions=predictions_df,
    )

    # Register metrics for those predictions
    register_prediction_metrics("etfs", prediction_hash, {
        "ic_mean": 0.031,
        "ic_std": 0.015,
    })
"""

# --- 完整性 ---
from .completeness import (
    BacktestRunStatus,
    PredictionCoverage,
    TrainingRunStatus,
    backtest_run_status,
    evaluate_prediction_coverage,
    skip_backtest_if_complete,
    skip_training_if_complete,
    training_run_status,
)

# --- 血缘 ---
from .lineage import modeling_input_fingerprint

# --- 维护 ---
from .maintenance import (
    DuplicateBacktest,
    TrainingIdentityMigration,
    deduplicate_semantic_backtests,
    find_semantic_backtest_duplicates,
    migrate_equivalent_training_identity,
)

# --- 指标 ---
from .metrics import (
    compute_backtest_fold_metrics,
    compute_classification_metrics_from_predictions,
    compute_cross_sectional_direction_auc,
    compute_fold_metrics_from_predictions,
    compute_prediction_fold_metrics,
)

# --- 查询 ---
from .queries import (
    backfill_stages,
    backtest_dir,
    load_all_prediction_metrics,
    load_all_training_runs,
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_backtest_runs,
    load_existing_backtest_hashes,
    load_paired_metrics,
    load_prediction_index,
    load_prediction_metrics,
    load_prediction_sets,
    load_training_runs,
    model_source,
    prediction_dir,
    read_backtest_spec,
    read_predictions,
    read_training_spec,
    resolve_best_backtest_runs,
    resolve_best_predictions,
    training_dir,
)

# --- 注册 ---
from .registration import (
    clear_prediction_sets,
    register_backtest_fold_metrics,
    register_backtest_metrics,
    register_backtest_run,
    register_cohort_metrics,
    register_epoch_checkpoint,
    register_fold_metrics,
    register_paired_metrics,
    register_prediction_metrics,
    register_prediction_set,
    register_training_run,
)

# --- 规格 ---
from .specs import (
    DEFAULT_SEED,
    HASH_LENGTH,
    IDENTITY_VERSION,
    LEGACY_IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    canonical_value,
    compute_hash,
    load_preset,
    prediction_hash_from_parts,
    project_training_identity,
    training_hash_from_spec,
)

# --- 存储 ---
from .store import (
    REGISTRY_SCHEMA_SQL,
    VALID_STAGES,
    current_causal_identities,
    get_training_dir,
)

__all__ = [
    # 因果身份。将此函数导出，是因为手动判断“哪条因果记录当前有效”会采用更窄的规则：只看
    # supersession，而忽略身份版本和执行层级。`current_causal_identities` 是唯一的推导逻辑；
    # 其文档字符串也记录了首版中两份逻辑在一小时内就出现分歧的情况。此前必须导入 `.store`
    # 才能访问该函数，这种不便促使调用方自行编写逻辑。
    "current_causal_identities",
    # 规格
    "DEFAULT_SEED",
    "HASH_LENGTH",
    "IDENTITY_VERSION",
    "LEGACY_IDENTITY_VERSION",
    "SUPPORTED_IDENTITY_VERSIONS",
    "canonical_json",
    "canonical_value",
    "compute_hash",
    "training_hash_from_spec",
    "prediction_hash_from_parts",
    "project_training_identity",
    "backtest_hash_from_parts",
    "load_preset",
    "build_training_spec",
    "modeling_input_fingerprint",
    # 存储
    "REGISTRY_SCHEMA_SQL",
    "VALID_STAGES",
    "get_training_dir",
    # 注册
    "register_training_run",
    "clear_prediction_sets",
    "register_epoch_checkpoint",
    "register_prediction_set",
    "register_prediction_metrics",
    "register_fold_metrics",
    "register_backtest_run",
    "register_backtest_metrics",
    "register_backtest_fold_metrics",
    "register_paired_metrics",
    "register_cohort_metrics",
    # 完整性
    "TrainingRunStatus",
    "BacktestRunStatus",
    "PredictionCoverage",
    "evaluate_prediction_coverage",
    "training_run_status",
    "backtest_run_status",
    "skip_training_if_complete",
    "skip_backtest_if_complete",
    # 指标
    "compute_prediction_fold_metrics",
    "compute_backtest_fold_metrics",
    "compute_fold_metrics_from_predictions",
    "compute_classification_metrics_from_predictions",
    "compute_cross_sectional_direction_auc",
    # 维护
    "DuplicateBacktest",
    "TrainingIdentityMigration",
    "find_semantic_backtest_duplicates",
    "deduplicate_semantic_backtests",
    "migrate_equivalent_training_identity",
    # 查询
    "load_training_runs",
    "load_prediction_sets",
    "load_prediction_metrics",
    "load_backtest_runs",
    "load_backtest_metrics",
    "load_backtest_fold_metrics",
    "load_all_training_runs",
    "load_all_prediction_metrics",
    "load_existing_backtest_hashes",
    "load_paired_metrics",
    "load_prediction_index",
    "read_training_spec",
    "read_backtest_spec",
    "read_predictions",
    "training_dir",
    "prediction_dir",
    "backtest_dir",
    "model_source",
    "resolve_best_predictions",
    "resolve_best_backtest_runs",
    "backfill_stages",
]
