"""各案例研究模型分析笔记本共用的辅助函数。

从注册表加载所有预测，并计算横截面 IC、学习曲线、逐折诊断、预测一致性、分桶单调性和条件于市场状态的分析。

Usage:
    from case_studies.utils.model_analysis import (
        load_predictions,
        model_summary_table,
        fold_performance_matrix,
        prediction_bucket_monotonicity,
        prediction_correlation_matrix,
        regime_conditional_ic,
    )
"""

from __future__ import annotations

import sqlite3
import warnings
from typing import Any

# 应先于 ml4t.diagnostic 导入 lightgbm，因为后者会间接加载 scikit-learn。两者各自携带 OpenMP 运行时，先加载者会被整个进程采用；在 macOS ARM64
# 上，后加载者的首次多线程拟合会在 `__kmp_suspend_initialize_thread` 内崩溃，并连带终止内核且不打印 traceback。`learning_curve_data` 会在读取时
# 再局部导入一次 lightgbm；此处导入仅用于确保先后顺序。`import x` 在排序中位于 `from x import y` 之前，因此 isort 会将其留在这里。
import lightgbm  # noqa: F401
import numpy as np
import polars as pl

# 应先于 ml4t.diagnostic 导入 torch。ml4t.diagnostic 会间接加载 `cuda` Python 包，后者会 dlopen 较旧的系统版 `libcudart.so.12`
# (12.0.146) 并优先解析符号；随后导入 torch 时会报 `undefined symbol: cudaGetDriverEntryPointByVersion`。先加载 torch 可确保使用其捆绑的 CUDA
# 运行时。与 `case_studies/utils/latent_factors/__init__.py` 相同。
import torch  # noqa: F401
from ml4t.diagnostic.metrics import cross_sectional_ic

from case_studies.research.population import retired_prediction_hashes
from utils.paths import get_case_study_dir

from .booster_paths import booster_dir
from .gbm_importance import top_features_by_gain
from .notebook_contracts import defined_ic, degenerate_prediction_sql

# ---------------------------------------------------------------------------
# 注册表快速指标（无需加载原始预测）
# ---------------------------------------------------------------------------


def load_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
    *,
    include_retired: bool = False,
) -> pl.DataFrame:
    """直接从注册表读取预计算的 IC 指标。

    比加载原始预测快得多——此函数查询 prediction_metrics 表，其中保存训练运行时计算的 ic_mean/ic_std。

    每个当前有效版本的预测集返回一行，包含精确的训练和预测哈希，以及模型身份和指标。

    注册表保留所有版本，而替代关系记录在上层的 ``official_populations`` 中，因此直接连接 ``training_runs`` 和 ``prediction_metrics`` 的查询也会
    读取已退役版本。若调用方要按查询结果排名，这种错误并非中性：某个版本通常因为样本较短或覆盖较窄而被重新拟合；较窄的样本更容易取得较高分，
    因此过期记录会倾向于排在前面。2026-09-18 在 ``cme_futures`` 实测，一个已退役的深度学习版本仅覆盖其声明的 (entity, session) 对的
    71.4%，排名却高于取代它的完整重拟合结果；书中表 14.3 有两个单元格也取自退役记录。此处默认剔除退役版本；传入 ``include_retired=True``
    可有意查看历史记录。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))

    # 检查哪些不确定性列存在（旧版注册表可能尚未回填日频不确定性指标）。
    pm_cols = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)").fetchall()}
    unc_cols = [
        c
        for c in (
            "ic_mean_daily",
            "ic_se_hac",
            "ic_ci_lo",
            "ic_ci_hi",
            "ic_boot_lo",
            "ic_boot_hi",
            "ic_t_hac",
            "ic_p_hac",
            "ic_n_days",
            "ic_hac_lag",
            "auc_mean_daily",
            "auc_se_hac",
            "auc_ci_lo",
            "auc_ci_hi",
            "auc_n_days",
        )
        if c in pm_cols
    ]
    extra_cols = "".join(f", pm.{c}" for c in unc_cols)

    # 保留具有日频汇总 IC（回填后）或旧版折聚合 `ic_mean`（尚未回填或部分迁移）的记录。
    # 未回填记录的 ``ic_mean_daily`` 列可能存在但值为 null；通过逻辑或同时展示两种记录，避免部分回填时排行榜静默丢行。
    has_daily = "ic_mean_daily" in pm_cols
    primary_filter = (
        "(pm.ic_mean_daily IS NOT NULL OR pm.ic_mean IS NOT NULL)"
        if has_daily
        else "pm.ic_mean IS NOT NULL"
    )
    primary_select = (
        "COALESCE(pm.ic_mean_daily, pm.ic_mean) AS ic_mean"
        if has_daily
        else "pm.ic_mean AS ic_mean"
    )
    query = f"""
        SELECT
            t.training_hash,
            p.prediction_hash,
            t.family,
            t.config_name,
            t.label,
            p.checkpoint_value,
            p.checkpoint_kind,
            {primary_select},
            pm.ic_std{extra_cols}
        FROM prediction_metrics pm
        JOIN prediction_sets p ON pm.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.split = 'validation'
          AND {primary_filter}
          {degenerate_prediction_sql("p.prediction_hash")}
    """
    params: list[Any] = []

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if families is not None:
        placeholders = ",".join("?" * len(families))
        query += f" AND t.family IN ({placeholders})"
        params.extend(families)

    rows = db.execute(query, params).fetchall()
    retired = set() if include_retired else retired_prediction_hashes(db)
    db.close()

    if retired:
        rows = [row for row in rows if row[1] not in retired]
    if not rows:
        return pl.DataFrame()

    schema: dict[str, Any] = {
        "training_hash": pl.Utf8,
        "prediction_hash": pl.Utf8,
        "family": pl.Utf8,
        "config_name": pl.Utf8,
        "label": pl.Utf8,
        "checkpoint_value": pl.Int64,
        "checkpoint_kind": pl.Utf8,
        "ic_mean": pl.Float64,
        "ic_std": pl.Float64,
    }
    for c in unc_cols:
        schema[c] = pl.Float64

    df = pl.DataFrame(rows, schema=schema, orient="row")

    return df.sort("ic_mean", descending=True)


def load_fold_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    """从注册表的 fold_metrics 表加载逐折 IC 指标。

    返回 DataFrame，包含精确的训练和预测哈希，以及模型族、配置、标签、检查点、折编号和逐折指标。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))

    # 检查 fold_metrics 表是否存在
    tables = db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='fold_metrics'"
    ).fetchall()
    if not tables:
        db.close()
        return pl.DataFrame()

    # 仅选择当前 `fold_metrics` schema 中存在的列（预测侧 fold_metrics 不含 n_periods / n_obs，这些字段属于 backtest_fold_metrics）。旧调用方
    # 曾直接选取这些字段并崩溃。
    query = """
        SELECT
            t.training_hash,
            p.prediction_hash,
            t.family,
            t.config_name,
            t.label,
            p.checkpoint_value,
            fm.fold_id,
            fm.ic,
            fm.ic_std,
            fm.n_entities,
            fm.rmse,
            fm.mae
        FROM fold_metrics fm
        JOIN prediction_sets p ON fm.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.split = 'validation'
    """
    params: list[Any] = []

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if families is not None:
        placeholders = ",".join("?" * len(families))
        query += f" AND t.family IN ({placeholders})"
        params.extend(families)

    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return pl.DataFrame()

    df = pl.DataFrame(
        rows,
        schema={
            "training_hash": pl.Utf8,
            "prediction_hash": pl.Utf8,
            "family": pl.Utf8,
            "config_name": pl.Utf8,
            "label": pl.Utf8,
            "checkpoint_value": pl.Int64,
            "fold_id": pl.Int64,
            "ic": pl.Float64,
            "ic_std": pl.Float64,
            "n_entities": pl.Float64,
            "rmse": pl.Float64,
            "mae": pl.Float64,
        },
        orient="row",
    )

    # 注册表键为 (prediction_hash, fold_id)。保留预测身份，避免下游连接合并不同运行的结果。
    df = df.unique(
        subset=["prediction_hash", "fold_id"],
        keep="last",
    )

    return df.sort("family", "config_name", "label", "checkpoint_value", "fold_id")


def load_all_metrics(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame:
    """从注册表加载预计算的 IC 指标。

    用于排行榜和学习曲线的快速路径，不加载原始预测。
    """
    result = load_metrics_from_registry(case_study_id, label=label)
    if result.height == 0:
        return pl.DataFrame()

    return result.sort("ic_mean", descending=True)


def best_model_per_family_fast(
    metrics: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    coverage_col: str = "ic_n_days",
    require_full_coverage: bool = True,
) -> pl.DataFrame:
    """根据存储指标，为每个模型族找出代表配置和检查点。

    该代表项会在所有下游比较中代表整个模型族，因此其评分时段必须与比较对象相同。预测集即使运行中途失败，注册表仍会保留已有记录；其分数只对实际完成的
    决策日求均值，而非原本要求的全部决策日。由于窗口越短越容易取得高分，这类分数往往反而最高。

    因此，应在每个 ``(family, label)`` 组内先保留 ``coverage_col`` 最大的记录，再从中选择最高分。按标签分组，而非全局分组，能让具有不同历史范围的
    标签各自在组内比较。

    若 ``ic_col`` 完全相同，则按 ``prediction_hash`` 决胜，使同一注册表在任何机器和任何重复运行中都返回同一代表项。

    设置 ``require_full_coverage=False`` 可查看所有已评分记录的诊断结果，但不能据此比较不同模型族。
    """
    if metrics.height == 0:
        return metrics
    if ic_col not in metrics.columns:
        raise ValueError(f"Selection metric {ic_col!r} is not present")

    eligible = metrics.filter(pl.col(ic_col).is_not_null())

    if require_full_coverage:
        if coverage_col not in eligible.columns:
            raise ValueError(
                f"Coverage column {coverage_col!r} is not present, so no representative "
                f"can be shown to cover the same period as the rows it is compared "
                f"against. Backfill it, or pass require_full_coverage=False and treat "
                f"the result as a diagnostic rather than a comparison."
            )
        group_keys = ["family", "label"] if "label" in eligible.columns else ["family"]
        covered = eligible.filter(
            pl.col(coverage_col).is_not_null()
            & (pl.col(coverage_col) == pl.col(coverage_col).max().over(group_keys))
        )

        # 若某组所有记录的覆盖计数都为 null，就无法证明其覆盖天数与其他组一致，且上方筛选会将整组移除。必须在筛选实际分组的粒度上检查：若某模型族
        # 的一个标签已回填、另一个未回填，按模型族整体检查会通过，但未回填标签会消失；而代表配置是跨标签选择的，因此静默丢弃标签可能改变代表该模型族的配置。
        def _groups(frame: pl.DataFrame) -> set[tuple]:
            return set(map(tuple, frame.select(group_keys).unique().rows()))

        lost = sorted(_groups(eligible) - _groups(covered))
        if lost:
            named = ", ".join("/".join(str(part) for part in group) for group in lost)
            raise ValueError(
                f"No prediction set carries {coverage_col!r} for {named}, so those rows "
                f"cannot be compared against the ones that do. Backfill the column for "
                f"those runs, or pass require_full_coverage=False and treat the whole "
                f"result as a diagnostic rather than a comparison."
            )
        eligible = covered

    tie_break = ["prediction_hash"] if "prediction_hash" in eligible.columns else []
    return (
        eligible.sort([ic_col, *tie_break], descending=[True, *[False] * len(tie_break)])
        .group_by("family")
        .first()
        .sort([ic_col, "family"], descending=[True, False])
    )


# ---------------------------------------------------------------------------
# 从注册表加载预测
# ---------------------------------------------------------------------------


def load_predictions(
    case_study_id: str,
    *,
    prediction_hash: str | None = None,
    family: str | None = None,
    label: str | None = None,
    config_name: str | None = None,
    checkpoint_value: int | None = None,
    split: str = "validation",
) -> pl.DataFrame:
    """从注册表加载预测。

    查询连接后的 prediction_sets 和 training_runs，再读取对应的预测 parquet。筛选条件应尽可能具体，避免加载不必要的数据。

    Parameters
    ----------
    family : str, optional
        模型族（例如 'linear'、'gbm'）。强烈建议提供。
    prediction_hash : str, optional
        精确登记的预测行。提供后，其他筛选项仅用于一致性检查，不能替代行身份。
    label : str, optional
        目标标签（例如 'fwd_ret_21d'）。
    config_name : str, optional
        指定配置（例如 'ridge_a10000000.0'）。
    checkpoint_value : int, optional
        指定检查点 epoch 或树数。
    split : str
        'validation' 或 'holdout'。

    Returns
    -------
    含有以下列的 pl.DataFrame：
        timestamp, symbol, y_true, y_score, fold_id,
        family, config_name, label, checkpoint_value, checkpoint_kind,
        training_hash, prediction_hash
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"

    if not db_path.exists():
        raise FileNotFoundError(f"Registry not found: {db_path}")

    db = sqlite3.connect(str(db_path))

    query = """
        SELECT
            t.training_hash,
            t.family,
            t.config_name,
            t.label,
            p.prediction_hash,
            p.checkpoint_value,
            p.checkpoint_kind,
            p.split
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        WHERE p.split = ?
    """
    params: list[Any] = [split]

    if label is not None:
        query += " AND t.label = ?"
        params.append(label)
    if family is not None:
        query += " AND t.family = ?"
        params.append(family)
    if config_name is not None:
        query += " AND t.config_name = ?"
        params.append(config_name)
    if prediction_hash is not None:
        query += " AND p.prediction_hash = ?"
        params.append(prediction_hash)
    if checkpoint_value is not None:
        query += " AND p.checkpoint_value = ?"
        params.append(checkpoint_value)

    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return pl.DataFrame()

    pred_dir = case_dir / "run_log" / "predictions"
    frames = []

    for t_hash, fam, config, lbl, p_hash, cp_val, cp_kind, sp in rows:
        parquet_path = pred_dir / p_hash / "predictions.parquet"
        if not parquet_path.exists():
            continue

        df = pl.read_parquet(parquet_path)

        # 将旧列名规范化为标准 schema
        renames = {}
        if "actual" in df.columns and "y_true" not in df.columns:
            renames["actual"] = "y_true"
        if "prediction" in df.columns and "y_score" not in df.columns:
            renames["prediction"] = "y_score"
        if "fold" in df.columns and "fold_id" not in df.columns:
            renames["fold"] = "fold_id"
        if renames:
            df = df.rename(renames)

        # 规范化时间戳 dtype：注册表中同时存在无时区和带时区（UTC）的 Datetime[ms]。转换为无时区毫秒精度，使 diagonal_relaxed 拼接能推导出统一的超类型。
        if "timestamp" in df.columns:
            ts_dtype = df.schema["timestamp"]
            if isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
                df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

        # 添加元数据列
        df = df.with_columns(
            pl.lit(fam).alias("family"),
            pl.lit(config).alias("config_name"),
            pl.lit(lbl).alias("label"),
            pl.lit(cp_val).alias("checkpoint_value"),
            pl.lit(cp_kind).alias("checkpoint_kind"),
            pl.lit(t_hash).alias("training_hash"),
            pl.lit(p_hash).alias("prediction_hash"),
        )
        frames.append(df)

    if not frames:
        return pl.DataFrame()

    return pl.concat(frames, how="diagonal_relaxed")


# ---------------------------------------------------------------------------
# 模型汇总表
# ---------------------------------------------------------------------------


def model_summary_table(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
    *,
    horizon: int = 1,
    n_boot: int = 1000,
) -> pl.DataFrame:
    """构建汇总表，使用日频汇总不确定性比较所有模型。

    按 (family, config_name, checkpoint_value) 分组，报告跨折合并的日频横截面 IC，以及 :func:`compute_ic_uncertainty` 得到的朴素、HAC 和区块
    bootstrap 区间。为保持向后兼容，仍会输出逐折 `ic_mean` / `ic_std`，但**不应**将其用作主要不确定性估计——N≈8-16 折的样本量过小。

    Parameters
    ----------
    horizon : int
        前向收益预测期，以标签步长为单位。用于确定 HAC 滞后阶数和 bootstrap 区块长度。默认值为 1；应传入实际预测期（例如 fwd_ret_21d 传 21），
        以计算考虑自相关的标准误。
    """
    if all_preds.height == 0:
        return pl.DataFrame()

    from ml4t.diagnostic.metrics import (
        compute_ic_uncertainty,
        cross_sectional_ic_series,
    )

    groups = all_preds.group_by(["family", "config_name", "label", "checkpoint_value"]).agg(
        pl.len().alias("n_predictions")
    )

    results = []
    for row in groups.iter_rows(named=True):
        mask = (
            (pl.col("family") == row["family"])
            & (pl.col("config_name") == row["config_name"])
            & (pl.col("label") == row["label"])
        )
        if row["checkpoint_value"] is not None:
            mask = mask & (pl.col("checkpoint_value") == row["checkpoint_value"])

        subset = all_preds.filter(mask)
        _entity = "symbol" if "symbol" in subset.columns else None
        stats = cross_sectional_ic(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )

        # 日频汇总 IC 和不确定性（HAC + 区块 bootstrap）。
        daily_ic = cross_sectional_ic_series(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        unc: dict[str, float] = {}
        defined = defined_ic(daily_ic) if isinstance(daily_ic, pl.DataFrame) else None
        if defined is not None and defined.height >= 3:
            u = compute_ic_uncertainty(
                defined.select("ic"),
                horizon=int(max(1, horizon)),
                n_boot=n_boot,
            )
            unc = {
                "ic_mean_daily": u["mean_ic"],
                "ic_se_naive": u["se_naive"],
                "ic_naive_lo": u["ci_naive_lower"],
                "ic_naive_hi": u["ci_naive_upper"],
                "ic_se_hac": u["se_hac"],
                "ic_ci_lo": u["ci_hac_lower"],
                "ic_ci_hi": u["ci_hac_upper"],
                "ic_t_hac": u["t_hac"],
                "ic_p_hac": u["p_hac"],
                "ic_hac_lag": float(u["hac_lag"]),
                "ic_n_days": float(u["n_days"]),
                "ic_boot_lo": u["ci_boot_lower"],
                "ic_boot_hi": u["ci_boot_upper"],
            }

        n_folds = subset["fold_id"].n_unique() if "fold_id" in subset.columns else 0

        results.append(
            {
                "family": row["family"],
                "config_name": row["config_name"],
                "label": row["label"],
                "checkpoint": row["checkpoint_value"],
                "n_folds": n_folds,
                **stats,
                **unc,
            }
        )

    result_df = pl.DataFrame(results)
    return result_df.sort("ic_mean", descending=True)


# ---------------------------------------------------------------------------
# 学习曲线数据
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 最佳模型选择
# ---------------------------------------------------------------------------


def select_best_checkpoint(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """对每个 (family, config)，按平均 IC 找出最佳检查点。

    返回包含每个配置最佳检查点及 IC 统计量的 DataFrame。
    """
    summary = model_summary_table(all_preds, date_col)
    if summary.height == 0:
        return summary

    # 对每个 (family, config_name, label)，保留 IC 最高的检查点
    best = (
        summary.sort("ic_mean", descending=True)
        .group_by(["family", "config_name", "label"])
        .first()
    )

    return best.sort("ic_mean", descending=True)


def select_best_per_family(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """为每个模型族找出唯一最佳 (config, checkpoint)。

    每个模型族返回一行，并按 IC 排序。
    """
    best_configs = select_best_checkpoint(all_preds, date_col)
    if best_configs.height == 0:
        return best_configs

    best_family = (
        best_configs.sort("ic_mean", descending=True).group_by(["family", "label"]).first()
    )

    return best_family.sort("ic_mean", descending=True)


# ---------------------------------------------------------------------------
# 折级表现矩阵（规范中的图 2）
# ---------------------------------------------------------------------------


def fold_performance_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """构建折 × 模型表现矩阵。

    Parameters
    ----------
    models : list[dict], optional
        包含 'family'、'config_name'、'checkpoint' 键的字典列表。若为 None，则对每个 (family, config) 使用最佳检查点。

    Returns
    -------
    含有 model_label、fold_id、ic_mean 列的 pl.DataFrame
    """
    if models is None:
        best = select_best_checkpoint(all_preds, date_col)
        models = [
            {"family": r["family"], "config_name": r["config_name"], "checkpoint": r["checkpoint"]}
            for r in best.iter_rows(named=True)
        ]

    results = []
    for m in models:
        mask = (pl.col("family") == m["family"]) & (pl.col("config_name") == m["config_name"])
        if m.get("checkpoint") is not None:
            mask = mask & (pl.col("checkpoint_value") == m["checkpoint"])

        subset = all_preds.filter(mask)
        if subset.height == 0:
            continue

        label = f"{m['family']}/{m['config_name']}"
        for fold in sorted(subset["fold_id"].unique().to_list()):
            fold_preds = subset.filter(pl.col("fold_id") == fold)
            _entity = "symbol" if "symbol" in fold_preds.columns else None
            stats = cross_sectional_ic(
                fold_preds,
                fold_preds,
                pred_col="y_score",
                ret_col="y_true",
                date_col=date_col,
                entity_col=_entity,
                method="spearman",
                min_obs=5,
            )
            results.append(
                {
                    "model_label": label,
                    "fold_id": fold,
                    "ic_mean": stats["ic_mean"],
                    "ic_t": stats["ic_t"],
                    "n_periods": stats["n_periods"],
                }
            )

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 预测分桶单调性（规范中的图 4）
# ---------------------------------------------------------------------------


def prediction_bucket_monotonicity(
    preds: pl.DataFrame,
    n_buckets: int = 10,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """按预测分数分桶，计算每个分桶的平均实现收益。

    对每个日期，将预测排序后划分为分位桶，再汇总所有日期上各桶的实现收益均值。若从低分桶到高分桶的收益单调上升，表示具有排序能力。

    返回包含 bucket、mean_return、mean_score、n_obs 列的 DataFrame。
    """
    dates = preds[date_col].unique().sort().to_list()
    bucket_returns: dict[int, list[float]] = {i: [] for i in range(n_buckets)}
    bucket_scores: dict[int, list[float]] = {i: [] for i in range(n_buckets)}

    for d in dates:
        day = preds.filter(pl.col(date_col) == d)
        scores = day["y_score"].to_numpy()
        returns = day["y_true"].to_numpy()
        valid = ~(np.isnan(scores) | np.isnan(returns))
        if valid.sum() < n_buckets:
            continue

        s, r = scores[valid], returns[valid]
        # 按排名分桶
        ranks = np.argsort(np.argsort(s))  # 0..n-1
        buckets = np.minimum(ranks * n_buckets // len(s), n_buckets - 1)

        for b in range(n_buckets):
            mask_b = buckets == b
            if mask_b.any():
                bucket_returns[b].append(float(r[mask_b].mean()))
                bucket_scores[b].append(float(s[mask_b].mean()))

    results = []
    for b in range(n_buckets):
        if bucket_returns[b]:
            results.append(
                {
                    "bucket": b + 1,
                    "mean_return": float(np.mean(bucket_returns[b])),
                    "mean_score": float(np.mean(bucket_scores[b])),
                    "n_obs": len(bucket_returns[b]),
                }
            )

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 预测相关矩阵（规范中的图 6）
# ---------------------------------------------------------------------------


def prediction_correlation_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
) -> tuple[np.ndarray, list[str]]:
    """计算模型预测之间的两两 Spearman 相关性。

    按 (date, entity) 对齐预测后计算秩相关性。仅使用所有模型均有预测的日期。

    返回 (correlation_matrix, model_labels)。
    """
    if models is None:
        best = select_best_per_family(all_preds, date_col)
        models = [
            {"family": r["family"], "config_name": r["config_name"], "checkpoint": r["checkpoint"]}
            for r in best.iter_rows(named=True)
        ]

    # 按模型提取预测，以 (date, entity) 为键
    model_preds = {}
    labels = []

    for m in models:
        mask = (pl.col("family") == m["family"]) & (pl.col("config_name") == m["config_name"])
        if m.get("checkpoint") is not None:
            mask = mask & (pl.col("checkpoint_value") == m["checkpoint"])

        subset = all_preds.filter(mask)
        if subset.height == 0:
            continue

        label = f"{m['family']}/{m['config_name']}"
        # 构造连接键
        keyed = subset.select([date_col, entity_col, "y_score"]).rename({"y_score": label})
        model_preds[label] = keyed
        labels.append(label)

    if len(labels) < 2:
        return np.array([]), labels

    # 按 (date, entity) 执行合并
    merged = model_preds[labels[0]]
    for lbl in labels[1:]:
        merged = merged.join(model_preds[lbl], on=[date_col, entity_col], how="inner")

    # 在每个决策时点内排序并计算横截面相关性，再让每个决策时点在报告的平均相关系数中权重相等。
    n = len(labels)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            daily = merged.group_by(date_col).agg(
                pl.corr(pl.col(labels[i]).rank(), pl.col(labels[j]).rank()).alias("rho")
            )
            r = daily["rho"].drop_nulls().mean()
            if r is not None:
                corr[i, j] = r
                corr[j, i] = r

    return corr, labels


# ---------------------------------------------------------------------------
# 条件于市场状态的 IC（规范中的图 8）
# ---------------------------------------------------------------------------


def regime_conditional_ic(
    preds: pl.DataFrame,
    regime_col: str = "volatility_regime",
    regime_values: list | None = None,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """计算按市场状态变量分组的 IC。

    若预测结果中没有 regime_col，则尝试从 y_true 推导（例如，根据横截面收益的滚动标准差构造波动率状态）。

    返回包含 regime、ic_mean、ic_std、ic_t、n_periods 列的 DataFrame。
    """
    if regime_col not in preds.columns:
        # 根据横截面收益离散程度自动计算波动率状态
        daily_std = (
            preds.group_by(date_col).agg(pl.col("y_true").std().alias("cs_std")).sort(date_col)
        )
        median_std = daily_std["cs_std"].median()
        daily_std = daily_std.with_columns(
            pl.when(pl.col("cs_std") > median_std)
            .then(pl.lit("high_vol"))
            .otherwise(pl.lit("low_vol"))
            .alias(regime_col)
        )
        preds = preds.join(daily_std.select([date_col, regime_col]), on=date_col, how="left")

    if regime_values is None:
        regime_values = sorted(preds[regime_col].unique().drop_nulls().to_list())

    results = []
    for regime in regime_values:
        subset = preds.filter(pl.col(regime_col) == regime)
        _entity = "symbol" if "symbol" in subset.columns else None
        stats = cross_sectional_ic(
            subset,
            subset,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        results.append({"regime": regime, **stats})

    return pl.DataFrame(results) if results else pl.DataFrame()


# ---------------------------------------------------------------------------
# 加载特征重要性（规范中的图 7）
# ---------------------------------------------------------------------------


def load_gbm_feature_importance(
    case_study_id: str,
    label: str | None = None,
    top_n: int = 15,
) -> pl.DataFrame | None:
    """从已保存的 booster 文件读取 GBM 特征重要性。

    训练阶段会将 booster 写入该运行自己的模型目录 run_log/training/{hash}/models/boosters/。此处按折提取基于增益的重要性。

    返回包含 config_name、fold_id、feature、importance 列的 DataFrame。若未找到 booster 文件，则返回 None。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"

    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    try:
        import lightgbm as lgb
    except ImportError:
        return None

    results = []
    for t_hash, config_name in rows:
        run_booster_dir = booster_dir(case_dir, t_hash)
        if run_booster_dir is None:
            continue

        for booster_file in sorted(run_booster_dir.glob("*.txt")):
            # 从文件名提取折编号：fold_0.txt 或 {config}_fold0.txt
            name = booster_file.stem
            fold_str = name.split("fold")[-1].lstrip("_") if "fold" in name else "0"
            try:
                fold_id = int(fold_str)
            except ValueError:
                continue

            model = lgb.Booster(model_file=str(booster_file))
            importance = model.feature_importance(importance_type="gain")
            feature_names = model.feature_name()

            for feat, imp in zip(feature_names, importance, strict=False):
                results.append(
                    {
                        "config_name": config_name,
                        "fold_id": fold_id,
                        "feature": feat,
                        "importance": float(imp),
                    }
                )

    if not results:
        return None

    df = pl.DataFrame(results)

    # 若某个 (config, fold) 的 booster 完全没有产生分裂，其最大增益为零，因此用它归一化会导致零除零，使该折所有特征都变成 NaN。
    # NaN 会继续传播到排名规则计算的均值；而 polars 对 `NaN > 0` 返回 True，并将 NaN 排在所有浮点数之前，因此一个失效折就可能让整张图变成按
    # 字母顺序排列、却被标为增益排名的列表。此处选择丢弃该折而非抛错：此加载器汇总案例研究中的所有 GBM 配置，一个失效折仍可由其他折提供排名；
    # 而 `insight_chapter` 的加载器只读取单个配置，因此会直接抛错。
    # 2026-09-19 实测：此处服务的 4 个案例研究在 331 个 (config, fold) 组中均无最大增益为零的情况，因此当前发布内容不会触发此分支。
    df = df.with_columns(fold_max=pl.col("importance").max().over(["config_name", "fold_id"]))
    df = df.filter(pl.col("fold_max") > 0)
    if df.is_empty():
        return None

    # 按 (config, fold) 归一化至 [0, 1]
    df = df.with_columns(importance_norm=pl.col("importance") / pl.col("fold_max")).drop("fold_max")

    # 使用共用规则排序和截断：剔除从未分裂的特征，并以名称打破平局。此加载器汇总案例研究中的所有 GBM 配置，因此均值按 (configuration, fold) 计算，
    # 而不是只按折计算；两种方式使用同一规则，其 docstring 已说明汇总口径的影响。
    return df.filter(pl.col("feature").is_in(top_features_by_gain(df, top_n)))


def load_linear_coefficients(
    case_study_id: str,
    label: str | None = None,
    top_n: int = 15,
) -> pl.DataFrame | None:
    """从注册表训练目录读取线性模型系数。

    返回包含 config_name、fold、feature、coefficient 列的 DataFrame。若未找到系数文件，则返回 None。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'linear'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    frames = []
    for t_hash, config_name in rows:
        coef_path = case_dir / "run_log" / "training" / t_hash / "coefficients.parquet"
        if not coef_path.exists():
            continue
        try:
            df = pl.read_parquet(coef_path)
            if "config_name" not in df.columns:
                df = df.with_columns(pl.lit(config_name).alias("config_name"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read coefficients {coef_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    result = pl.concat(frames)

    # 按跨折平均 |coefficient| 选择 top_n 个特征（排除截距）。
    top_features = (
        result.filter(pl.col("feature") != "_intercept_")
        .group_by("feature")
        .agg(pl.col("coefficient").abs().mean().alias("mean_abs"))
        .sort("mean_abs", descending=True)
        .head(top_n)["feature"]
        .to_list()
    )

    return result.filter(
        pl.col("feature").is_in(top_features) | (pl.col("feature") == "_intercept_")
    )


def load_gbm_learning_curves(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame | None:
    """从注册表训练目录读取 GBM 学习曲线。

    返回包含 config、iteration、ic_mean、ic_std 列的 DataFrame。若未找到学习曲线文件，则返回 None。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))
    query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    params: list = []
    if label is not None:
        query += " AND label = ?"
        params.append(label)
    rows = db.execute(query, params).fetchall()
    db.close()

    if not rows:
        return None

    frames = []
    for t_hash, config_name in rows:
        lc_path = case_dir / "run_log" / "training" / t_hash / "learning_curves.parquet"
        if not lc_path.exists():
            continue
        try:
            df = pl.read_parquet(lc_path)
            if "dataset" not in df.columns:
                df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read learning curves {lc_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    return pl.concat(frames)


def load_gbm_fold_metrics(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame | None:
    """从注册表 fold_metrics 表读取 GBM 逐折 IC 指标。

    首先检查训练期间为所有案例研究填充的 fold_metrics 数据库表。若表为空，则回退到训练目录中的 parquet 文件。

    返回包含 config_name、fold_id、ic_mean 列的 DataFrame。若未找到逐折指标，则返回 None。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))

    # 首选来源：注册表数据库中的 fold_metrics 表
    try:
        query = """
            SELECT t.config_name, fm.fold_id, fm.ic AS ic_mean
            FROM fold_metrics fm
            JOIN prediction_sets p ON fm.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE t.family = 'gbm'
              AND p.split != 'holdout'
        """
        params: list = []
        if label is not None:
            query += " AND t.label = ?"
            params.append(label)
        rows = db.execute(query, params).fetchall()
    except sqlite3.Error as exc:
        warnings.warn(
            f"fold_metrics query failed for {case_study_id} (falling back to parquet): {exc}",
            stacklevel=2,
        )
        rows = []
    db.close()

    if rows:
        df = pl.DataFrame(
            {
                "config_name": [r[0] for r in rows],
                "fold_id": [r[1] for r in rows],
                "ic_mean": [r[2] for r in rows],
            },
        )
        df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
        return df

    # 回退来源：训练目录中的 parquet 文件
    db = sqlite3.connect(str(db_path))
    t_query = "SELECT training_hash, config_name FROM training_runs WHERE family = 'gbm'"
    t_params: list = []
    if label is not None:
        t_query += " AND label = ?"
        t_params.append(label)
    t_rows = db.execute(t_query, t_params).fetchall()
    db.close()

    frames = []
    for t_hash, config_name in t_rows:
        fm_path = case_dir / "run_log" / "training" / t_hash / "fold_metrics.parquet"
        if not fm_path.exists():
            continue
        try:
            df = pl.read_parquet(fm_path)
            if "config_name" not in df.columns:
                df = df.with_columns(pl.lit(config_name).alias("config_name"))
            if "dataset" not in df.columns:
                df = df.with_columns(pl.lit(case_study_id).alias("dataset"))
            frames.append(df)
        except Exception as exc:
            warnings.warn(f"Failed to read fold metrics {fm_path}: {exc}", stacklevel=2)
            continue

    if not frames:
        return None

    return pl.concat(frames)


# ---------------------------------------------------------------------------
# 日频 IC 时间序列与不可区分配置检测
# ---------------------------------------------------------------------------


def load_daily_metrics_series(
    case_study_id: str,
    prediction_hash: str,
) -> pl.DataFrame:
    """加载或计算一个预测集的逐折日频 IC 序列。

    若存在 `daily_metrics.parquet`，优先读取它。较早登记的预测可能没有该派生产物，因此会根据原始验证预测计算相同序列，而不向注册表写入任何内容。仅在
    两种数据来源都不可用时返回空数据帧。
    """
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "run_log" / "predictions" / prediction_hash / "daily_metrics.parquet"
    if path.exists():
        # ml4t-diagnostic 0.1.2 之前写入的文件会将未定义日期存为 NaN，而非 null；在此统一规范化，使所有调用方采用同一约定。
        return pl.read_parquet(path).with_columns(
            pl.when(pl.col("ic").is_finite()).then(pl.col("ic")).otherwise(None).alias("ic")
        )

    predictions = load_predictions(
        case_study_id,
        prediction_hash=prediction_hash,
        split="validation",
    )
    if predictions.is_empty():
        return pl.DataFrame()

    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    entity_col = next(
        (column for column in ("symbol", "product") if column in predictions.columns),
        None,
    )
    join_columns = ["timestamp", *([entity_col] if entity_col else [])]
    fold_series = []
    for fold_id in predictions["fold_id"].unique().drop_nulls().sort().to_list():
        fold = predictions.filter(pl.col("fold_id") == fold_id)
        series = cross_sectional_ic_series(
            fold.select(*join_columns, "y_score"),
            fold.select(*join_columns, "y_true"),
            pred_col="y_score",
            ret_col="y_true",
            date_col="timestamp",
            entity_col=entity_col,
            method="spearman",
            min_obs=5,
        )
        fold_series.append(
            series.rename({"timestamp": "date"}).with_columns(fold_id=pl.lit(fold_id))
        )
    return pl.concat(fold_series) if fold_series else pl.DataFrame()


def indistinguishable_groups(
    metrics: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
) -> pl.DataFrame:
    """将 HAC 置信区间重叠的行归为不可区分的组。

    按 IC 点估计值进行简单扫描，为每行输出一个 ``group`` 整数：当某行置信区间与当前组的上界相交时，该行才会归入同一组。可用于在排行榜中标注
    “组 N 中的配置在此置信水平下统计上不可区分”。

    返回增加了 ``group`` 列的输入数据帧。
    """
    if metrics.height == 0 or any(c not in metrics.columns for c in (ic_col, lo_col, hi_col)):
        return metrics

    ordered = metrics.sort(ic_col, descending=True, nulls_last=True)
    rows = list(ordered.iter_rows(named=True))
    groups: list[int] = []
    g = 0
    running_lo = float("inf")
    for r in rows:
        ic = r.get(ic_col)
        lo = r.get(lo_col)
        hi = r.get(hi_col)
        if ic is None or lo is None or hi is None:
            groups.append(-1)
            continue
        if not groups:
            groups.append(g)
            running_lo = float(lo)
            continue
        if float(hi) >= running_lo:
            groups.append(g)
            running_lo = max(running_lo, float(lo))
        else:
            g += 1
            groups.append(g)
            running_lo = float(lo)

    return ordered.with_columns(pl.Series("group", groups))


def _align_date_dtype(keyed: dict[str, pl.DataFrame], date_col: str) -> dict[str, pl.DataFrame]:
    """将 ``date_col`` 转为同一 dtype，以便执行交集连接。

    同一注册表可能同时存有同一交易日的两种表示方式：etfs 的 ``timestamp`` 在 277 个预测文件中是 ``Date``，在 123 个文件中是午夜的
    ``Datetime``，原因是各模型族由相隔数月编写的笔记本登记。连接键 dtype 不一致会抛出 ``SchemaError``，而不是返回空结果，因此跨这些模型族的比较
    会直接失败。

    将 ``Date`` 扩宽为 ``Datetime`` 不会丢失信息——日期会变为午夜，与 datetime 类型行已有的值一致——因此两种类型同时出现时统一采取扩宽。
    窄化会截断真实的时刻，所以绝不执行：真正使用日内时间戳的案例研究会保留时刻；若其还包含 Date 类型行，交集为空才是两个键集合确实不相交的正确结果。
    除这两种类型外的其他 dtype 保持不变，让连接操作自行拒绝；猜测转换方式会伪造数据含义。
    """
    dtypes = {frame.schema[date_col] for frame in keyed.values()}
    if len(dtypes) < 2 or not dtypes <= {pl.Date, *(pl.Datetime(u) for u in ("ms", "us", "ns"))}:
        return keyed
    target = next(dt for dt in dtypes if dt != pl.Date)
    return {
        name: (
            frame.with_columns(pl.col(date_col).cast(target))
            if frame.schema[date_col] == pl.Date
            else frame
        )
        for name, frame in keyed.items()
    }


def common_sample_daily_ic(
    predictions: dict[str, pl.DataFrame],
    *,
    entity_col: str = "symbol",
    date_col: str = "timestamp",
    score_col: str = "y_score",
    target_col: str = "y_true",
) -> tuple[dict[str, float], int, int]:
    """在多个预测集共有的行上，计算各自的日频秩 IC。

    两个模型族即使在相同*数量*的验证日期上评分，也不一定可比：序列模型会舍弃平坦模型仍保留的预热行，因此同一天在不同模型中可能包含不同的横截面。
    此时比较已存储的 IC，衡量到的既有模型差异，也有样本差异。

    本函数按精确的 ``(entity, date)`` 键求交集，并在交集保留的数据上重新计算日频横截面 Spearman 相关性。

    **仅对键求交集还不够，第二次交集正是为此而设。** 若某个模型在某日的分数为常数，该日没有横截面相关性——秩相关未定义，而不是 0——其他
    模型仍可能有定义。若逐模型删除这些日期，各自均值就会基于不同日期集计算，使本函数原本要消除的样本差异在下一步重新出现。因此先计算每个模型的
    日频 IC，再对**所有**模型均有定义的日期求交集，并在该日期集上计算每个均值。实体数少于 2 的日期对所有模型都未定义，也会在同一次交集中剔除。

    返回的计数描述的也是同一日期集。若报告键的交集而非第二次交集后的日期数，就会多报第二次交集剔除的日期数量；读者恰好需要知道这个数量才能判断
    比较结果。

    列名默认为 :func:`load_predictions` 返回的 ``y_score``、``y_true``；这是这些数据帧唯一支持的数据来源。

    返回 ``({name: mean_daily_ic}, n_dates, n_rows_per_set)``。
    """
    if not predictions:
        return {}, 0, 0

    keyed = {
        name: df.select(entity_col, date_col, score_col, target_col).unique(
            subset=[entity_col, date_col]
        )
        for name, df in predictions.items()
    }
    keyed = _align_date_dtype(keyed, date_col)
    common: pl.DataFrame | None = None
    for frame in keyed.values():
        keys = frame.select(entity_col, date_col)
        common = keys if common is None else common.join(keys, on=[entity_col, date_col])
    if common is None or common.is_empty():
        return {}, 0, 0

    per_day: dict[str, pl.DataFrame] = {}
    scored_dates: pl.DataFrame | None = None
    for name, frame in keyed.items():
        sample = frame.join(common, on=[entity_col, date_col])
        daily = (
            sample.group_by(date_col)
            .agg(
                pl.corr(
                    pl.col(score_col).rank(), pl.col(target_col).rank(), method="pearson"
                ).alias("ic"),
                pl.len().alias("n"),
            )
            # 这两种形式都表示未定义。若一侧没有方差（即某日所有分数均相同），`pl.corr` 会返回 NaN，而不是 null；且 `is_not_null()` 对 NaN
            # 返回 True，因此仅按 null 筛选会保留这些日期，并将 NaN 带入均值。
            .filter((pl.col("n") >= 2) & pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
            .select(date_col, "ic")
        )
        per_day[name] = daily
        dates = daily.select(date_col)
        scored_dates = dates if scored_dates is None else scored_dates.join(dates, on=date_col)

    if scored_dates is None or scored_dates.is_empty():
        return {name: float("nan") for name in keyed}, 0, 0

    ics = {
        name: float(daily.join(scored_dates, on=date_col)["ic"].mean())
        for name, daily in per_day.items()
    }
    shared_rows = common.join(scored_dates, on=date_col)
    return ics, scored_dates.height, shared_rows.height


def align_join_clock(
    frame: pl.DataFrame, dtype: pl.Datetime, column: str = "timestamp"
) -> pl.DataFrame:
    """将时间戳列转换为 `dtype`，避免连接时静默匹配不到任何行。

    预测产物与面板产物的时间单位不同，有时还存在时区差异。序列路径会将数据帧经 pandas 往返转换；原本的 ``datetime64[ns]`` 返回后会变为
    ``us``，而不是面板写入时使用的单位；时区也可能在同一过程中丢失。二者表示的实际时刻相同。

    **这种差异是有意的，不能在源头统一。** ``artifact_digest.value_digest`` 会将时间单位纳入摘要，``computation.expected_prediction_keys.digest``
    也基于该列计算；因此，重写存储单位会改变每个已登记序列运行的 ``training_hash``。为消除表面差异而重新键控整个注册表，是这里代价最高的错误。

    因此，应在各个连接位置进行规范化，本函数即用于此目的。朴素时间值会被标注为其实际表示的 UTC 时刻，而不是统一删除所有值的时区；替换操作先于类型
    转换，因为将无时区列转换成带时区 dtype 会改变时刻，而非仅添加时区标记。

    `crypto_perps_funding/13_backtest.py::on_clock_dtype` 是针对该笔记本自身时钟编写的相同函数，且比本函数更早存在；因修改它需要编辑并重新执行代码
    单元，暂时予以保留。该笔记本下次运行时再将它合并到此函数中。
    """
    have = frame.schema[column]
    if have == dtype:
        return frame
    stamp = pl.col(column)
    if getattr(have, "time_zone", None) is None and dtype.time_zone is not None:
        stamp = stamp.dt.replace_time_zone("UTC")
    elif getattr(have, "time_zone", None) is not None and dtype.time_zone is None:
        stamp = stamp.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return frame.with_columns(stamp.cast(dtype))
