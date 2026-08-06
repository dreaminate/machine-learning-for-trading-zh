"""采用内容寻址存储的统一实验 registry。

三级实体模型::

    training_run → prediction_set → backtest_run

每一级都由 spec，即定义身份的配置，生成确定性 hash 作为标识。数据库是精简、
可查询的索引；文件系统中的 ``spec.json`` 是事实来源。

用法::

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

    # 根据 preset 与上下文构建 spec
    spec = build_training_spec("gbm", "leaves_15_huber", "fwd_ret_21d",
                               n_folds=8, max_bin=63)

    # 登记训练运行
    training_hash = register_training_run("etfs", spec=spec)

    # 登记检查点预测
    prediction_hash = register_prediction_set(
        "etfs", training_hash,
        checkpoint_value=150, checkpoint_kind="tree_limit",
        predictions=predictions_df,
    )

    # 登记对应预测指标
    register_prediction_metrics("etfs", prediction_hash, {
        "ic_mean": 0.031,
        "ic_std": 0.015,
    })
"""

# 完整性
from .completeness import (
    BacktestRunStatus,
    TrainingRunStatus,
    backtest_run_status,
    skip_backtest_if_complete,
    skip_training_if_complete,
    training_run_status,
)

# 指标
from .metrics import (
    compute_backtest_fold_metrics,
    compute_classification_metrics_from_predictions,
    compute_fold_metrics_from_predictions,
    compute_prediction_fold_metrics,
    compute_regression_vs_binary_auc,
)

# 查询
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

# 登记
from .registration import (
    register_backtest_fold_metrics,
    register_backtest_metrics,
    register_backtest_run,
    register_epoch_checkpoint,
    register_fold_metrics,
    register_paired_metrics,
    register_prediction_metrics,
    register_prediction_set,
    register_training_run,
)

# spec
from .specs import (
    DEFAULT_SEED,
    HASH_LENGTH,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    compute_hash,
    load_preset,
    prediction_hash_from_parts,
    training_hash_from_spec,
)

# 存储
from .store import (
    REGISTRY_SCHEMA_SQL,
    VALID_STAGES,
    get_training_dir,
)

__all__ = [
    # spec
    "DEFAULT_SEED",
    "HASH_LENGTH",
    "canonical_json",
    "compute_hash",
    "training_hash_from_spec",
    "prediction_hash_from_parts",
    "backtest_hash_from_parts",
    "load_preset",
    "build_training_spec",
    # 存储
    "REGISTRY_SCHEMA_SQL",
    "VALID_STAGES",
    "get_training_dir",
    # 登记
    "register_training_run",
    "register_epoch_checkpoint",
    "register_prediction_set",
    "register_prediction_metrics",
    "register_fold_metrics",
    "register_backtest_run",
    "register_backtest_metrics",
    "register_backtest_fold_metrics",
    "register_paired_metrics",
    # 完整性
    "TrainingRunStatus",
    "BacktestRunStatus",
    "training_run_status",
    "backtest_run_status",
    "skip_training_if_complete",
    "skip_backtest_if_complete",
    # 指标
    "compute_prediction_fold_metrics",
    "compute_backtest_fold_metrics",
    "compute_fold_metrics_from_predictions",
    "compute_classification_metrics_from_predictions",
    "compute_regression_vs_binary_auc",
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
