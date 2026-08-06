"""各案例模型分析 notebook 共用的工具函数。

本模块从 registry 加载预测结果，并计算横截面 IC、学习曲线、fold 级诊断、
预测一致性、分桶单调性及条件于市场状态的分析结果。

用法：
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
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# 必须先导入 torch，再导入 ml4t.diagnostic。后者会间接加载 Python 的 `cuda`
# 包，由此 dlopen 系统中较旧的 `libcudart.so.12`（12.0.146）并优先完成符号解析；
# 随后再导入 torch 会报错 `undefined symbol: cudaGetDriverEntryPointByVersion`。
# 先加载 torch 可确保优先使用其自带的 CUDA runtime。该处理与
# `case_studies/utils/latent_factors/__init__.py` 一致。
import torch  # noqa: F401
from ml4t.diagnostic.metrics import cross_sectional_ic

from utils.paths import get_case_study_dir

from .notebook_contracts import degenerate_prediction_sql

# ---------------------------------------------------------------------------
# 从 registry 快速读取指标（无需加载原始预测）
# ---------------------------------------------------------------------------


def load_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    """直接从 registry 读取预先计算的 IC 指标。

    该路径查询 ``prediction_metrics`` 表，其中保存训练阶段计算的
    ``ic_mean`` 与 ``ic_std``，速度远快于重新加载原始预测。

    返回包含以下字段的 DataFrame：
        family, config_name, label, checkpoint_value, checkpoint_kind,
        ic_mean, ic_std
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame()

    db = sqlite3.connect(str(db_path))

    # 探测可用的不确定性字段；较早的 registry 可能建立于日频不确定性回填之前。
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

    # 保留含日频 pooled IC（回填后）或旧版 fold 聚合 ``ic_mean``（回填前或
    # 迁移不完整）的记录。``ic_mean_daily`` 字段可能已经存在，但未回填记录仍为空；
    # 使用 OR 条件可同时覆盖两种格式，避免部分回填时排行榜静默漏掉记录。
    has_daily = "ic_mean_daily" in pm_cols
    primary_filter = (
        "(pm.ic_mean_daily IS NOT NULL OR pm.ic_mean IS NOT NULL)"
        if has_daily
        else "pm.ic_mean IS NOT NULL"
    )
    query = f"""
        SELECT
            t.family,
            t.config_name,
            t.label,
            p.checkpoint_value,
            p.checkpoint_kind,
            pm.ic_mean,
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
    db.close()

    if not rows:
        return pl.DataFrame()

    schema: dict[str, Any] = {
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

    # 对重复记录去重；部分配置存在多次训练运行，这里保留聚合后的结果。
    agg_exprs = [pl.col("ic_mean").mean(), pl.col("ic_std").mean()]
    for c in unc_cols:
        agg_exprs.append(pl.col(c).mean())

    df = df.group_by(["family", "config_name", "label", "checkpoint_value", "checkpoint_kind"]).agg(
        agg_exprs
    )

    return df.sort("ic_mean", descending=True)


def load_fold_metrics_from_registry(
    case_study_id: str,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    """从 registry 的 ``fold_metrics`` 表读取逐 fold IC 指标。

    返回包含以下字段的 DataFrame：
        family, config_name, label, checkpoint_value, fold_id, ic, ic_std,
        n_entities, rmse, mae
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

    # 仅按当前 schema 选择 ``fold_metrics`` 中实际存在的字段。预测侧
    # fold_metrics 不含 n_periods/n_obs；这两个字段属于 backtest_fold_metrics。
    # 旧调用方曾直接选择这些字段并因此报错。
    query = """
        SELECT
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

    # 对重复运行去重：每组 (config, label, checkpoint, fold) 保留最新记录
    df = df.unique(
        subset=["family", "config_name", "label", "checkpoint_value", "fold_id"],
        keep="last",
    )

    return df.sort("family", "config_name", "label", "checkpoint_value", "fold_id")


def load_all_metrics(
    case_study_id: str,
    label: str | None = None,
) -> pl.DataFrame:
    """从 registry 读取预先计算的 IC 指标。

    该快速路径供排行榜和学习曲线使用，无需加载原始预测。
    """
    result = load_metrics_from_registry(case_study_id, label=label)
    if result.height == 0:
        return pl.DataFrame()

    return result.sort("ic_mean", descending=True)


def best_model_per_family_fast(
    metrics: pl.DataFrame,
) -> pl.DataFrame:
    """根据预计算指标选出各模型族最优的 (config, checkpoint)。

    该方法不必从原始预测重新计算 IC，速度远快于 ``select_best_per_family()``。
    """
    if metrics.height == 0:
        return metrics

    return (
        metrics.filter(pl.col("ic_mean").is_not_null())
        .sort("ic_mean", descending=True)
        .group_by("family")
        .first()
        .sort("ic_mean", descending=True)
    )


# ---------------------------------------------------------------------------
# 从 registry 加载预测
# ---------------------------------------------------------------------------


def load_predictions(
    case_study_id: str,
    *,
    family: str | None = None,
    label: str | None = None,
    config_name: str | None = None,
    checkpoint_value: int | None = None,
    split: str = "validation",
) -> pl.DataFrame:
    """从 registry 加载预测结果。

    查询 ``prediction_sets`` 与 ``training_runs`` 的连接结果，再读取匹配的
    prediction parquet。过滤条件应尽量具体，以免加载无关数据。

    参数
    ----------
    family : str, optional
        模型族，例如 ``linear``、``gbm``。建议明确指定。
    label : str, optional
        目标标签，例如 ``fwd_ret_21d``。
    config_name : str, optional
        指定配置，例如 ``ridge_a10000000.0``。
    checkpoint_value : int, optional
        指定 checkpoint 的 epoch 或树数量。
    split : str
        ``validation`` 或 ``holdout``。

    返回
    -------
    包含以下字段的 ``pl.DataFrame``：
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

        # 将旧版字段名统一到标准 schema
        renames = {}
        if "actual" in df.columns and "y_true" not in df.columns:
            renames["actual"] = "y_true"
        if "prediction" in df.columns and "y_score" not in df.columns:
            renames["prediction"] = "y_score"
        if "fold" in df.columns and "fold_id" not in df.columns:
            renames["fold"] = "fold_id"
        if renames:
            df = df.rename(renames)

        # 统一 timestamp 类型：registry 中同时存在无时区和含 UTC 时区的
        # Datetime[ms]。转换为无时区的毫秒时间，使 diagonal_relaxed concat
        # 能够确定统一的父类型。
        if "timestamp" in df.columns:
            ts_dtype = df.schema["timestamp"]
            if isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
                df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

        # 补充元数据字段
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
    """构建模型比较汇总表，并报告基于日频 pooled IC 的不确定性。

    按 (family, config_name, checkpoint_value) 分组，跨 fold 汇总日频横截面 IC，
    同时给出 :func:`compute_ic_uncertainty` 计算的朴素区间、HAC 区间和 block
    bootstrap 区间。为兼容旧调用方，结果仍输出 fold 级 ``ic_mean``/``ic_std``，
    但不应将其作为主要不确定性估计：8-16 个 fold 的样本量过小。

    参数
    ----------
    horizon : int
        前瞻收益期限，以标签步长为单位。该参数决定 HAC lag 和 bootstrap block
        长度，默认值为 1。为使标准误考虑自相关，应传入真实期限，例如
        ``fwd_ret_21d`` 对应 21。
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

        # 日频 pooled IC 及其不确定性（HAC + block bootstrap）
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
        if isinstance(daily_ic, pl.DataFrame) and daily_ic.drop_nulls("ic").height >= 3:
            u = compute_ic_uncertainty(
                daily_ic.drop_nulls("ic").select("ic"),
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
# 最优模型选择
# ---------------------------------------------------------------------------


def select_best_checkpoint(
    all_preds: pl.DataFrame,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """按 mean IC 选出各 (family, config) 的最优 checkpoint。

    返回每项配置的最优 checkpoint 及其 IC 统计量。
    """
    summary = model_summary_table(all_preds, date_col)
    if summary.height == 0:
        return summary

    # 每组 (family, config_name, label) 保留 IC 最高的 checkpoint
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
    """选出各模型族唯一最优的 (config, checkpoint)。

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
# fold 级表现矩阵（规范中的图 2）
# ---------------------------------------------------------------------------


def fold_performance_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
) -> pl.DataFrame:
    """构建 fold × model 表现矩阵。

    参数
    ----------
    models : list[dict], optional
        字典列表，每项包含 ``family``、``config_name``、``checkpoint``。
        若为 None，则使用各 (family, config) 的最优 checkpoint。

    返回
    -------
    包含 ``model_label``、``fold_id``、``ic_mean`` 字段的 ``pl.DataFrame``。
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
    """计算各预测分数桶的平均已实现收益。

    每个日期内先按预测值划分分位数桶，再跨日期计算各桶已实现收益的平均值。
    收益从低分桶到高分桶单调递增，说明模型具有排序能力。

    返回包含 ``bucket``、``mean_return``、``mean_score``、``n_obs`` 字段的
    DataFrame。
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
        # 按预测值排序并划分到各桶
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
# 预测相关性矩阵（规范中的图 6）
# ---------------------------------------------------------------------------


def prediction_correlation_matrix(
    all_preds: pl.DataFrame,
    models: list[dict] | None = None,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
) -> tuple[np.ndarray, list[str]]:
    """计算模型预测两两之间的 Spearman 相关系数。

    按 (date, entity) 对齐预测后计算秩相关，仅使用所有模型均有预测的日期。

    返回 ``(correlation_matrix, model_labels)``。
    """
    if models is None:
        best = select_best_per_family(all_preds, date_col)
        models = [
            {"family": r["family"], "config_name": r["config_name"], "checkpoint": r["checkpoint"]}
            for r in best.iter_rows(named=True)
        ]

    # 提取各模型预测，并以 (date, entity) 为键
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
        # 构造用于合并的键
        keyed = subset.select([date_col, entity_col, "y_score"]).rename({"y_score": label})
        model_preds[label] = keyed
        labels.append(label)

    if len(labels) < 2:
        return np.array([]), labels

    # 按 (date, entity) 合并全部模型
    merged = model_preds[labels[0]]
    for lbl in labels[1:]:
        merged = merged.join(model_preds[lbl], on=[date_col, entity_col], how="inner")

    # 通过 Polars rank + Pearson 计算两两 Spearman 相关系数
    ranked = merged.select([pl.col(lbl).rank().alias(lbl) for lbl in labels])
    n = len(labels)
    corr = np.eye(n)
    # 每对模型使用 Polars corr，避免 SciPy UDF 的额外开销
    for i in range(n):
        for j in range(i + 1, n):
            r = ranked.select(pl.corr(labels[i], labels[j])).item()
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
    """计算条件于市场状态变量的 IC。

    若预测数据中不存在 ``regime_col``，则尝试根据 ``y_true`` 构造，例如利用
    横截面收益滚动标准差划分波动率状态。

    返回包含 ``regime``、``ic_mean``、``ic_std``、``ic_t``、``n_periods``
    字段的 DataFrame。
    """
    if regime_col not in preds.columns:
        # 根据横截面收益离散度自动划分波动率状态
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
    """从保存的 booster 文件加载 GBM 特征重要性。

    在 ``run_log/training/{hash}/boosters/`` 中查找 LightGBM booster 的
    ``.txt`` 文件，并提取各 fold 基于 gain 的特征重要性。

    返回包含 ``config_name``、``fold_id``、``feature``、``importance`` 字段的
    DataFrame；未找到 booster 文件时返回 None。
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
        booster_dir = case_dir / "run_log" / "training" / t_hash / "boosters"
        if not booster_dir.exists():
            # 同时检查旧版目录 run_log/models/{hash}/boosters
            booster_dir = case_dir / "run_log" / "models" / t_hash / "boosters"
        if not booster_dir.exists():
            continue

        for booster_file in sorted(booster_dir.glob("*.txt")):
            # 从文件名提取 fold：fold_0.txt 或 {config}_fold0.txt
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

    # 在各 (config, fold) 内归一化到 [0, 1]
    df = df.with_columns(
        (pl.col("importance") / pl.col("importance").max().over(["config_name", "fold_id"])).alias(
            "importance_norm"
        )
    )

    # 按跨 fold 平均重要性筛选前 top_n 个特征
    top_features = (
        df.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_imp"))
        .sort("mean_imp", descending=True)
        .head(top_n)["feature"]
        .to_list()
    )

    return df.filter(pl.col("feature").is_in(top_features))


def load_linear_coefficients(
    case_study_id: str,
    label: str | None = None,
    top_n: int = 15,
) -> pl.DataFrame | None:
    """从 registry 训练目录加载线性模型系数。

    返回包含 ``config_name``、``fold``、``feature``、``coefficient`` 字段的
    DataFrame；未找到系数文件时返回 None。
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

    # 按跨 fold 平均 |coefficient| 筛选前 top_n 个特征，不含截距项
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
    """从 registry 训练目录加载 GBM 学习曲线。

    返回包含 ``config``、``iteration``、``ic_mean``、``ic_std`` 字段的
    DataFrame；未找到学习曲线文件时返回 None。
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
    """从 registry 的 ``fold_metrics`` 表加载 GBM 逐 fold IC 指标。

    首先检查训练各案例时写入的 ``fold_metrics`` 数据库表；若表为空，则回退到
    训练目录中的 parquet 文件。

    返回包含 ``config_name``、``fold_id``、``ic_mean`` 字段的 DataFrame；
    未找到 fold 指标时返回 None。
    """
    case_dir = get_case_study_dir(case_study_id)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    db = sqlite3.connect(str(db_path))

    # 首选数据源：registry 数据库中的 fold_metrics 表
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

    # 后备数据源：训练目录中的 parquet 文件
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
# 日频 IC 时间序列与统计不可区分配置识别
# ---------------------------------------------------------------------------


def load_daily_metrics_series(
    case_study_id: str,
    prediction_hash: str,
) -> pl.DataFrame:
    """加载单个预测集逐 fold 的日频 IC parquet；若有 AUC 也一并加载。

    返回下载案例工件中 ``run_log/predictions/{hash}/daily_metrics.parquet``
    对应的数据。该数据可用于绘制滚动 IC，或直接在日频序列上重新运行 bootstrap，
    无需再次读取原始预测。文件不存在时返回空 DataFrame。
    """
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "run_log" / "predictions" / prediction_hash / "daily_metrics.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(path)


def indistinguishable_groups(
    metrics: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
) -> pl.DataFrame:
    """将 HAC 置信区间重叠的记录归入统计不可区分组。

    按 IC 点估计进行一次顺序扫描，并为每行生成整数 ``group``：当一行的置信区间
    与当前组边界相交时，将其归入同一组。该结果可用于在排行榜中标注“第 N 组内的
    配置在当前置信水平下无法统计区分”。

    返回输入 DataFrame，并新增 ``group`` 字段。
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
