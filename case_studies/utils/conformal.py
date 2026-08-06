"""用于仓位配置的逐预测集 Mondrian split-conformal 区间宽度。

采用 walk-forward 扩展窗口校准：实体 i 在 fold-k 的宽度为
2·q_{1-α}(|y_true − y_score|)，残差来自 folds {0..k-1} 且只限实体 i。
时间上最早的 fold 没有 walk-forward 历史，因此回退到 cross-conformal 校准，
合并其他全部 validation folds。按构造，最早 fold 的“其他 folds”都位于未来，
所以该校准具有前视性，并非严格 walk-forward。由于 validation 集相对于训练整体仍为
OOS，其聚合覆盖率仍成立；``compute_holdout_conformal_widths`` 也采用同类权衡。
最早 fold 的 ``coverage_summary`` 应视为独立 cohort，不能与严格 walk-forward folds
直接比较。某 fold 内校准残差少于 ``min_calibration_n`` 的实体不生成宽度，
运行时 allocator 会把它们从 top-K 选择中删除。

存储位置与 ``predictions.parquet`` 相同，位于同一 prediction-hash 目录。写入过程识别
alpha：新 alpha 会追加到现有 ``conformal_widths.parquet``，同一 alpha 的旧记录则被
替换，因此单个产物可以包含多个 alpha。无论源 predictions.parquet 使用 ``product``
还是 ``stock_id``，输出实体列始终为 ``symbol``，与
``backtest_loaders.load_predictions_for_backtest`` 的标准化结果一致。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from utils.paths import get_case_study_dir

ID_COLS: tuple[str, ...] = ("symbol", "product")

# Legacy 到 canonical 的列名映射。IC 统一之前的旧预测 parquet 使用
# {fold, prediction, actual}；新版使用 {fold_id, y_score, y_true}。
_LEGACY_RENAME: dict[str, str] = {
    "fold": "fold_id",
    "prediction": "y_score",
    "actual": "y_true",
}

DEFAULT_ALPHA: float = 0.20
DEFAULT_MIN_CALIBRATION_N: int = 30


def _detect_id_col(columns: list[str]) -> str:
    for c in ID_COLS:
        if c in columns:
            return c
    raise ValueError(
        f"predictions.parquet has no canonical entity column "
        f"(expected one of {ID_COLS}); found {columns}"
    )


def _predictions_dir(case_study: str, prediction_hash: str) -> Path:
    return get_case_study_dir(case_study) / "run_log" / "predictions" / prediction_hash


def _write_widths(path: Path, new_widths: pl.DataFrame, alpha: float) -> None:
    """将区间宽度持久化到 ``path``，并按 alpha 合并。

    如果 ``path`` 已存在，则删除相同 ``alpha`` 的记录并用 ``new_widths`` 替换；
    其他 alpha 的记录保留。这样单个文件可以承载多个 alpha，与
    ``load_conformal_widths`` 按 ``alpha`` 筛选的预期一致。
    """
    merged = new_widths
    if path.exists():
        # 容忍并发 worker 尚未写完的文件。并行扫描中，两个 worker 可能同时针对同一
        # prediction_hash 调用 load_conformal_widths() 自动生成宽度。无法读取的现有文件
        # 视为“没有旧宽度”，并直接覆盖。
        try:
            existing = pl.read_parquet(path)
        except (pl.exceptions.ComputeError, pl.exceptions.NoDataError, OSError, EOFError):
            # 并发写入未完成时，零字节文件或缺少 magic bytes 的文件可能抛出
            # NoDataError/OSError，而不只是 ComputeError；任何不可读文件都视为
            # “没有旧宽度”。
            existing = None
        if existing is not None:
            # 这里可以直接比较 alpha 浮点值：写入和读回均为 Float64，经过 parquet
            # 往返后两侧 bit 完全一致。
            keep = existing.filter(pl.col("alpha") != alpha)
            merged = pl.concat([keep, new_widths], how="diagonal_relaxed")
    merged.write_parquet(path)


def compute_conformal_widths(
    case_study: str,
    prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    write: bool = True,
) -> pl.DataFrame:
    """计算 Mondrian split-conformal 宽度，并按需持久化。

    对每个可以校准宽度的 `(timestamp, entity)` 返回一行，列为
    ``[timestamp, <id_col>, fold_id, width, alpha, calibration_n]``。
    宽度等于实体在历史 folds 残差上的 2·q_{1-α}(|y_true − y_score|)。时间上最早的
    fold 没有 walk-forward 历史，因此回退到合并其他全部 validation folds 的
    cross-conformal 校准，与 holdout 模式相同。最早 fold 的“其他 folds”按构造都在
    未来，所以其校准具有前视性，并非严格 walk-forward；其 ``coverage_summary``
    不应与严格 walk-forward folds 直接比较。

    写入过程识别 alpha，详见模块 docstring。同一 prediction hash 的现有
    ``conformal_widths.parquet`` 会保留其他 alpha 的记录，仅替换当前 ``alpha``。

    以下情况抛出 ``ValueError``：
      * predictions.parquet 缺失或 fold id 少于 2 个，即 ``fold_id`` 退化；
        至少需要 2 个 folds 才能定义 walk-forward 历史或 cross-conformal 回退；
      * 经过历史 fold 或回退筛选后，没有任何 fold 中的实体达到 ``min_calibration_n``。
    """
    pred_dir = _predictions_dir(case_study, prediction_hash)
    pred_path = pred_dir / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.parquet not found: {pred_path}")

    preds = pl.read_parquet(pred_path)
    legacy_present = {k: v for k, v in _LEGACY_RENAME.items() if k in preds.columns}
    if legacy_present:
        preds = preds.rename(legacy_present)
    src_id_col = _detect_id_col(preds.columns)
    # Canonical 输出以 "symbol" 为键，与 backtest_loaders 标准化保持一致。
    if src_id_col != "symbol":
        preds = preds.rename({src_id_col: "symbol"})
    id_col = "symbol"

    required = {"timestamp", id_col, "y_true", "y_score", "fold_id"}
    missing = required - set(preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{prediction_hash}: predictions.parquet missing "
            f"columns {sorted(missing)}; got {preds.columns}"
        )

    preds = preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())

    folds = sorted(preds["fold_id"].unique().to_list())
    if not folds or len(folds) < 2:
        raise ValueError(
            f"{case_study}/{prediction_hash}: degenerate fold_id "
            f"(n_folds={len(folds)}); expanding-window calibration needs ≥2 folds"
        )

    # 不同案例中的 fold ID 不一定按时间排序。部分 CV 方案把最新 fold 标为 fold_id=0，
    # 如 nasdaq100、crypto；另一些方案把最新 fold 标为最高 fold_id，例如
    # us_equities_panel 的 fwd_ret_5d/21d。因此根据各 fold 最早时间戳推导
    # walk-forward 顺序。
    fold_ts = preds.group_by("fold_id").agg(ts_min=pl.col("timestamp").min()).sort("ts_min")
    fold_chronological = fold_ts["fold_id"].to_list()
    # 构建逐 fold 校准池。除时间上最早的 fold 外，校准池均为严格 walk-forward 的
    # 历史 folds 前缀。最早 fold 回退到“其他全部 folds”；其前视性限制见模块 docstring。
    prior_folds_for: dict[int, list[int]] = {}
    for i, f in enumerate(fold_chronological):
        prior_folds_for[f] = (
            fold_chronological[:i] if i > 0 else [g for g in fold_chronological if g != f]
        )

    fold_widths_rows: list[pl.DataFrame] = []
    for k in folds:
        prior = prior_folds_for[k]
        cal = preds.filter(pl.col("fold_id").is_in(prior))
        if cal.is_empty():
            continue
        widths_k = (
            cal.group_by(id_col)
            .agg(
                q=pl.col("abs_resid").quantile(1.0 - alpha, interpolation="higher"),
                calibration_n=pl.len(),
            )
            .filter(pl.col("calibration_n") >= min_calibration_n)
            .with_columns(
                fold_id=pl.lit(k, dtype=pl.Int64),
                width=2.0 * pl.col("q"),
                alpha=pl.lit(alpha, dtype=pl.Float64),
            )
            .select(id_col, "fold_id", "width", "alpha", "calibration_n")
        )
        fold_widths_rows.append(widths_k)

    if not fold_widths_rows:
        raise ValueError(
            f"{case_study}/{prediction_hash}: no fold had prior-fold "
            f"calibration data after applying min_calibration_n={min_calibration_n}"
        )

    fold_widths = pl.concat(fold_widths_rows)

    timestamps = preds.select("timestamp", id_col, "fold_id").unique()
    widths = (
        timestamps.join(fold_widths, on=[id_col, "fold_id"], how="inner")
        .select("timestamp", id_col, "fold_id", "width", "alpha", "calibration_n")
        .sort("timestamp", id_col)
    )

    if write:
        out = _predictions_dir(case_study, prediction_hash) / "conformal_widths.parquet"
        _write_widths(out, widths, alpha)

    return widths


def compute_holdout_conformal_widths(
    case_study: str,
    val_prediction_hash: str,
    holdout_prediction_hash: str,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_calibration_n: int = DEFAULT_MIN_CALIBRATION_N,
    embargo_steps: int = 0,
    write: bool = True,
) -> pl.DataFrame:
    """计算 holdout 窗口内逐标的 pooled split-conformal 宽度。

    校准集为 validation 预测集的全部残差，并在每个 symbol 内跨 folds 合并。
    预测集为 holdout 预测 parquet 中的每个 `(timestamp, symbol)` 对。

    将逐标的 pooled q_{1-α}(|y_true − y_score|) 扩展到该 symbol 的整个 holdout
    窗口，即每个 symbol 只有一个宽度，在全部 holdout 时间戳上一致应用。Validation
    残差少于 ``min_calibration_n`` 的标的不生成宽度；运行时 allocator 会将它们从
    top-K 选择中删除。

    ``embargo_steps`` 会从校准集中删除末尾 ``embargo_steps`` 个不同的 validation
    时间戳。当前瞻收益标签期限 ``h`` 非零时必须这样处理：validation 时间戳 ``t``
    的残差依赖 ``(t, t+h]`` 内实现的收益；若 ``t+h`` 落入 holdout 窗口，残差会将
    holdout 期间的价格信息泄漏到校准中。该参数应设为以数据步长表示的标签期限。
    例如，日频交易日历上的 ``fwd_ret_21d`` 设为 ``21``；8 小时 crypto 数据上的
    ``fwd_ret_24h`` 设为 ``3``；15 分钟 bars 上的 ``fwd_ret_15m`` 设为 ``1``。

    输出 schema 与 ``compute_conformal_widths`` 的 validation 输出一致：
    ``[timestamp, symbol, fold_id, width, alpha, calibration_n]``。
    ``fold_id = -1`` 是 sentinel，表示“holdout，不划分 fold”。
    """
    val_dir = _predictions_dir(case_study, val_prediction_hash)
    val_path = val_dir / "predictions.parquet"
    if not val_path.exists():
        raise FileNotFoundError(f"val predictions.parquet not found: {val_path}")

    val_preds = pl.read_parquet(val_path)
    legacy_val = {k: v for k, v in _LEGACY_RENAME.items() if k in val_preds.columns}
    if legacy_val:
        val_preds = val_preds.rename(legacy_val)
    src_id_val = _detect_id_col(val_preds.columns)
    if src_id_val != "symbol":
        val_preds = val_preds.rename({src_id_val: "symbol"})

    required = {"timestamp", "symbol", "y_true", "y_score"}
    missing = required - set(val_preds.columns)
    if missing:
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: val predictions.parquet missing "
            f"columns {sorted(missing)}; got {val_preds.columns}"
        )

    val_preds = val_preds.filter(
        pl.col("y_true").is_not_null() & pl.col("y_score").is_not_null()
    ).with_columns(abs_resid=(pl.col("y_true") - pl.col("y_score")).abs())

    if embargo_steps > 0:
        unique_ts = sorted(val_preds.select("timestamp").unique().to_series().to_list())
        if len(unique_ts) <= embargo_steps:
            raise ValueError(
                f"{case_study}/{val_prediction_hash}: embargo_steps={embargo_steps} "
                f">= n_val_timestamps={len(unique_ts)}; no calibration data left "
                f"after embargo"
            )
        cutoff_ts = unique_ts[-embargo_steps - 1]
        val_preds = val_preds.filter(pl.col("timestamp") <= cutoff_ts)

    per_symbol_widths = (
        val_preds.group_by("symbol")
        .agg(
            q=pl.col("abs_resid").quantile(1.0 - alpha, interpolation="higher"),
            calibration_n=pl.len(),
        )
        .filter(pl.col("calibration_n") >= min_calibration_n)
        .with_columns(
            width=2.0 * pl.col("q"),
            alpha=pl.lit(alpha, dtype=pl.Float64),
        )
        .select("symbol", "width", "alpha", "calibration_n")
    )

    if per_symbol_widths.is_empty():
        raise ValueError(
            f"{case_study}/{val_prediction_hash}: no symbol has ≥{min_calibration_n} "
            f"val residuals; cannot compute pooled per-symbol widths"
        )

    ho_dir = _predictions_dir(case_study, holdout_prediction_hash)
    ho_path = ho_dir / "predictions.parquet"
    if not ho_path.exists():
        raise FileNotFoundError(f"holdout predictions.parquet not found: {ho_path}")

    ho_preds = pl.read_parquet(ho_path)
    legacy_ho = {k: v for k, v in _LEGACY_RENAME.items() if k in ho_preds.columns}
    if legacy_ho:
        ho_preds = ho_preds.rename(legacy_ho)
    src_id_ho = _detect_id_col(ho_preds.columns)
    if src_id_ho != "symbol":
        ho_preds = ho_preds.rename({src_id_ho: "symbol"})

    ho_required = {"timestamp", "symbol"}
    ho_missing = ho_required - set(ho_preds.columns)
    if ho_missing:
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: holdout predictions.parquet "
            f"missing columns {sorted(ho_missing)}; got {ho_preds.columns}"
        )

    ho_keys = ho_preds.select("timestamp", "symbol").unique()

    widths = (
        ho_keys.join(per_symbol_widths, on="symbol", how="inner")
        .with_columns(fold_id=pl.lit(-1, dtype=pl.Int64))
        .select("timestamp", "symbol", "fold_id", "width", "alpha", "calibration_n")
        .sort("timestamp", "symbol")
    )

    if widths.is_empty():
        raise ValueError(
            f"{case_study}/{holdout_prediction_hash}: pooled-width join with "
            f"holdout predictions produced no rows. Holdout symbol set may not "
            f"overlap with val-calibrated symbols."
        )

    if write:
        out = ho_dir / "conformal_widths.parquet"
        _write_widths(out, widths, alpha)

    return widths


def load_conformal_widths(
    case_study: str, prediction_hash: str, *, alpha: float | None = None
) -> pl.DataFrame:
    """加载已持久化宽度；传入 alpha 时筛选指定值。

    文件缺失时，通过 ``compute_conformal_widths`` 自动生成
    ``conformal_widths.parquet``，使 conformal_weighted allocator 能在 canonical
    扫描中端到端工作，无需单独执行宽度 bootstrap。自动生成只计算默认 alpha；
    新预测集若需要非默认 alpha，调用方应预先计算宽度。
    """
    path = _predictions_dir(case_study, prediction_hash) / "conformal_widths.parquet"
    if not path.exists():
        compute_conformal_widths(case_study, prediction_hash)
    df = pl.read_parquet(path)
    if alpha is not None:
        available = sorted(set(df["alpha"].to_list()))
        df = df.filter(pl.col("alpha") == alpha)
        if df.is_empty():
            raise ValueError(f"No widths at alpha={alpha} in {path}; available alphas: {available}")
    return df


def coverage_summary(case_study: str, prediction_hash: str, *, alpha: float | None = None) -> dict:
    """逐 fold 计算覆盖率与宽度离散度诊断，不产生副作用。"""
    pred_dir = _predictions_dir(case_study, prediction_hash)
    preds = pl.read_parquet(pred_dir / "predictions.parquet")
    src_id_col = _detect_id_col(preds.columns)
    # 宽度文件始终使用 canonical "symbol"，详见 compute_conformal_widths。
    widths = load_conformal_widths(case_study, prediction_hash, alpha=alpha)
    id_col = "symbol"

    n_total = preds[src_id_col].n_unique()
    folds = sorted(widths["fold_id"].unique().to_list())
    by_fold = []
    for k in folds:
        wk = widths.filter(pl.col("fold_id") == k).select(id_col, "width").unique()
        n_with = wk.height
        w_min = float(wk["width"].min()) if n_with else float("nan")
        w_max = float(wk["width"].max()) if n_with else float("nan")
        by_fold.append(
            {
                "fold_id": k,
                "n_with_width": n_with,
                "n_total": n_total,
                "frac_covered": n_with / n_total if n_total else 0.0,
                "mean_width": float(wk["width"].mean()) if n_with else float("nan"),
                "median_width": float(wk["width"].median()) if n_with else float("nan"),
                "width_p10": float(wk["width"].quantile(0.10)) if n_with else float("nan"),
                "width_p90": float(wk["width"].quantile(0.90)) if n_with else float("nan"),
                "max_min_ratio": (w_max / max(w_min, 1e-12)) if n_with else float("nan"),
            }
        )
    return {
        "case_study": case_study,
        "prediction_hash": prediction_hash,
        "id_col": id_col,
        "n_entities": n_total,
        "n_folds_with_widths": len(folds),
        "by_fold": by_fold,
    }
