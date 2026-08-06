"""预测与回测指标计算。"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def compute_prediction_fold_metrics(
    predictions,
    *,
    y_true_col: str = "y_true",
    y_score_col: str = "y_score",
    fold_col: str = "fold_id",
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    label: str | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """根据预测 DataFrame 计算标准化指标。

    根据传入的 ``task_type`` 决定需要计算的指标。

    ``task_type="classification"`` 时必须提供 ``eval_col``，并指向生成二元或类别
    标签所依据的连续收益列。IC 相对该连续收益计算；AUC、log_loss、accuracy 等
    相对二元 ``y_true_col`` 计算。若直接相对二元标签计算 IC，结果会退化为
    ``2·(AUC - 0.5)``，不能作为收益的有效 Spearman 秩相关系数。

    返回 (headline_metrics, fold_metrics)，其中：
    - headline_metrics：跨全部 fold 汇总
    - fold_metrics：以 fold_id 为键的逐 fold 明细

    回归指标：ic、ic_std、rmse、mae、n_entities
    分类指标：ic、ic_std、auc_roc、log_loss、brier_score、
        accuracy, balanced_accuracy, auc_pr, n_entities
    """
    import numpy as np
    import polars as pl
    from ml4t.diagnostic.metrics import (
        compute_auc_uncertainty,
        compute_ic_uncertainty,
        cross_sectional_auc_series,
        cross_sectional_ic,
        cross_sectional_ic_series,
    )

    from utils.modeling import compute_classification_metrics

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    if class_values is None:
        class_values = []

    is_classification = task_type == "classification"
    if is_classification:
        if not eval_col:
            raise ValueError(
                "compute_prediction_fold_metrics(task_type='classification') requires "
                "eval_col — the continuous return column to compute IC against. "
                "Computing IC vs the binary label is 2·(AUC − 0.5) in disguise."
            )
        if eval_col not in predictions.columns:
            raise KeyError(
                f"eval_col {eval_col!r} not present in predictions DataFrame "
                f"(columns: {predictions.columns}). The caller must materialize the "
                f"continuous-return column on every prediction row before registering."
            )
        ic_target_col = eval_col
    else:
        ic_target_col = y_true_col

    folds = sorted(predictions[fold_col].unique().drop_nulls().to_list())
    fold_results = {}

    for fold_id in folds:
        fold_preds = predictions.filter(pl.col(fold_col) == fold_id)

        # 逐日期截面 IC：直接传入 polars DataFrame，不经 numpy 往返转换
        _entity = entity_col if entity_col and entity_col in fold_preds.columns else None
        ic_result = cross_sectional_ic(
            fold_preds,
            fold_preds,
            pred_col=y_score_col,
            ret_col=ic_target_col,
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )

        yt_fold = fold_preds[y_true_col].to_numpy().astype(float)
        yp_fold = fold_preds[y_score_col].to_numpy().astype(float)
        valid_all = ~(np.isnan(yt_fold) | np.isnan(yp_fold))

        fold_m: dict[str, float] = {
            "ic": ic_result["ic_mean"],
            "ic_std": ic_result["ic_std"],
            "n_entities": int(fold_preds[entity_col].n_unique())
            if entity_col in fold_preds.columns
            else 0,
        }

        if not is_classification:
            fold_m["rmse"] = (
                float(np.sqrt(np.mean((yt_fold[valid_all] - yp_fold[valid_all]) ** 2)))
                if valid_all.any()
                else 0.0
            )
            fold_m["mae"] = (
                float(np.mean(np.abs(yt_fold[valid_all] - yp_fold[valid_all])))
                if valid_all.any()
                else 0.0
            )
        else:
            # 分类指标：在二元 y_true 上计算 AUC、log_loss、accuracy
            cls_m = compute_classification_metrics(yt_fold, yp_fold, class_values)
            # compute_classification_metrics 不会为多分类有序标签，例如 {-1, 0, 1}，
            # 返回单一 auc_roc。这里将其合并为“上涨与非上涨”，即第 6b 节对称 panel
            # 的自然方向信号，并将结果持久化为 auc_roc。这样无论标签是二分类还是
            # 三分类，对称 panel 都只需要查询 registry
            if len(class_values) > 2 and "auc_roc" not in cls_m:
                from sklearn.metrics import roc_auc_score

                yb01 = (yt_fold[valid_all] > 0).astype(int)
                yp_v = yp_fold[valid_all]
                if 0 < yb01.sum() < len(yb01):
                    cls_m["auc_roc"] = float(roc_auc_score(yb01, yp_v))
            fold_m.update(cls_m)

        fold_results[fold_id] = fold_m

    # 汇总 headline 指标；IC 始终计算
    fold_ics = [fm["ic"] for fm in fold_results.values()]
    headline: dict[str, float | str] = {
        "ic_mean": float(np.mean(fold_ics)) if fold_ics else 0.0,
        "ic_std": float(np.std(fold_ics)) if len(fold_ics) > 1 else 0.0,
        "ic_t": float(np.mean(fold_ics) / (np.std(fold_ics) / np.sqrt(len(fold_ics))))
        if len(fold_ics) > 1 and np.std(fold_ics) > 0
        else 0.0,
        "n_folds": len(folds),
        "pct_positive": float(np.mean([ic > 0 for ic in fold_ics])) if fold_ics else 0.0,
        "task_type": "classification" if task_type == "classification" else "regression",
    }

        # 汇总分类 headline 指标，取跨 fold 均值
    if task_type == "classification":
        cls_metric_names = [
            "auc_roc",
            "auc_pr",
            "log_loss",
            "brier_score",
            "accuracy",
            "balanced_accuracy",
        ]
        for m_name in cls_metric_names:
            vals = [fm[m_name] for fm in fold_results.values() if m_name in fm]
            if vals:
                headline[m_name] = float(np.mean(vals))

    # 日频汇总不确定性（HAC + block bootstrap）
    # 观测单位是日期，而不是单项资产预测。将所有 fold 的 OOS 日期汇总为单一序列，
    # 再计算 HAC 标准误与 stationary block-bootstrap 置信区间。
    # `model_analysis` notebook 使用这些结果展示 headline IC/AUC 与置信区间
    horizon = _infer_horizon_from_label(label)
    _entity = entity_col if entity_col and entity_col in predictions.columns else None

    daily_ic = cross_sectional_ic_series(
        predictions,
        predictions,
        pred_col=y_score_col,
        ret_col=ic_target_col,
        date_col=date_col,
        entity_col=_entity,
        method="spearman",
        min_obs=5,
    )
    if isinstance(daily_ic, pl.DataFrame) and daily_ic.drop_nulls("ic").height >= 3:
        ic_unc = compute_ic_uncertainty(
            daily_ic.drop_nulls("ic").select("ic"),
            horizon=int(max(1, horizon)),
            n_boot=1000,
        )
        headline.update(
            {
                "ic_mean_daily": ic_unc["mean_ic"],
                "ic_std_daily": ic_unc["std_ic"],
                "ic_n_days": float(ic_unc["n_days"]),
                "ic_pct_positive": ic_unc["pct_positive"],
                "ic_se_naive": ic_unc["se_naive"],
                "ic_naive_lo": ic_unc["ci_naive_lower"],
                "ic_naive_hi": ic_unc["ci_naive_upper"],
                "ic_se_hac": ic_unc["se_hac"],
                "ic_ci_lo": ic_unc["ci_hac_lower"],
                "ic_ci_hi": ic_unc["ci_hac_upper"],
                "ic_t_hac": ic_unc["t_hac"],
                "ic_p_hac": ic_unc["p_hac"],
                "ic_hac_lag": float(ic_unc["hac_lag"]),
                "ic_boot_lo": ic_unc["ci_boot_lower"],
                "ic_boot_hi": ic_unc["ci_boot_upper"],
                "ic_boot_block": ic_unc["boot_block_size"],
            }
        )

    if is_classification:
        # 标签为二元 0/1 时，计算日频 AUC 与不确定性
        unique_classes = predictions[y_true_col].drop_nulls().unique().sort().to_list()
        if set(int(v) for v in unique_classes) <= {0, 1} and len(unique_classes) == 2:
            daily_auc = cross_sectional_auc_series(
                predictions,
                predictions,
                pred_col=y_score_col,
                label_col=y_true_col,
                date_col=date_col,
                entity_col=_entity,
                min_obs=5,
            )
            if isinstance(daily_auc, pl.DataFrame) and daily_auc.drop_nulls("auc").height >= 3:
                auc_unc = compute_auc_uncertainty(
                    daily_auc.drop_nulls("auc").select("auc"),
                    horizon=int(max(1, horizon)),
                    n_boot=1000,
                )
                headline.update(
                    {
                        "auc_mean_daily": auc_unc["mean_auc"],
                        "auc_std_daily": auc_unc["std_auc"],
                        "auc_n_days": float(auc_unc["n_days"]),
                        "auc_pct_above_null": auc_unc["pct_above_null"],
                        "auc_se_naive": auc_unc["se_naive"],
                        "auc_naive_lo": auc_unc["ci_naive_lower"],
                        "auc_naive_hi": auc_unc["ci_naive_upper"],
                        "auc_se_hac": auc_unc["se_hac"],
                        "auc_ci_lo": auc_unc["ci_hac_lower"],
                        "auc_ci_hi": auc_unc["ci_hac_upper"],
                        "auc_t_hac": auc_unc["t_hac"],
                        "auc_p_hac": auc_unc["p_hac"],
                        "auc_hac_lag": float(auc_unc["hac_lag"]),
                        "auc_boot_lo": auc_unc["ci_boot_lower"],
                        "auc_boot_hi": auc_unc["ci_boot_upper"],
                        "auc_boot_block": auc_unc["boot_block_size"],
                    }
                )

    return headline, fold_results


def _infer_horizon_from_label(label: str | None) -> int:
    """根据标签名称解析以标签步长为单位的远期收益期限。

    `fwd_ret_5d` -> 5，`fwd_dir_21d` -> 21，`fwd_class_1m` -> 21，
    `fwd_carry_8h` -> 1，即一根 8 小时 bar。标签缺失时默认为 1。
    调用方应始终传入 `label=`，使 HAC lag 与 horizon-1 一致。
    """
    if not label:
        return 1
    import re

    s = label.lower()
    m = re.search(r"(\d+)\s*([dhwm])", s)
    if not m:
        return 1
    n = int(m.group(1))
    unit = m.group(2)
    if unit == "d":
        return n
    if unit == "h":
        return max(1, n // 8)
    if unit == "w":
        return n * 5
    if unit == "m":
        return n * 21
    return n


def compute_backtest_fold_metrics(
    daily_returns,
    case_study_id: str,
    label: str = "",
    *,
    periods_per_year: int = 0,
) -> dict[int, dict[str, float]]:
    """按 fold 边界切分日收益，并计算逐 fold 回测指标。

    使用 setup.yaml 的 evaluation 配置确定 fold 边界，再在每个 fold 的收益切片上
    计算 PortfolioAnalysis 指标。

    参数
    ----
    daily_returns : pl.DataFrame
        [timestamp, daily_return]，完整回测收益序列。
    case_study_id : str
        用于加载 setup.yaml 的案例标识符。
    label : str
        标签名称，例如 "fwd_ret_21d"；用于计算 fold 边界所需的 label buffer。
    periods_per_year : int
        年化期数。为 0 时根据数据频率自动识别。

    返回
    ----
    dict[int, dict[str, float]]
        {fold_id: {metric: value, ...}, ...}
    """
    import re

    import polars as pl

    from case_studies.utils.backtest_runner import compute_portfolio_metrics
    from case_studies.utils.cv_window import fold_boundaries

    if not isinstance(daily_returns, pl.DataFrame):
        daily_returns = pl.from_pandas(daily_returns)

    # 根据案例交易日历或数据频率确定 periods_per_year
    if periods_per_year == 0 or periods_per_year is None:
        # 尝试根据 setup.yaml 获取 exchange_calendars 交易日历
        try:
            from case_studies.utils.backtest_runner import calendar_periods_per_year
            from utils.cv_splits import load_evaluation_config

            eval_cfg = load_evaluation_config(case_study_id)
            calendar = eval_cfg.get("calendar", "NYSE")
            periods_per_year = calendar_periods_per_year(calendar)
        except (KeyError, FileNotFoundError, ImportError):
            # 后备方式：根据数据频率估计
            n_obs = len(daily_returns)
            if n_obs > 1:
                ts = daily_returns["timestamp"].unique().sort()
                span_days = (
                    (ts[-1] - ts[0]).total_seconds() / 86400
                    if hasattr(ts[-1] - ts[0], "total_seconds")
                    else float(
                        (ts[-1] - ts[0]).cast(pl.Duration("ms")).dt.total_milliseconds() / 86400000
                    )
                )
                span_years = span_days / 365.25
                obs_per_year = n_obs / span_years if span_years > 0.01 else 252
                if obs_per_year > 350:
                    periods_per_year = 365
                elif obs_per_year > 200:
                    periods_per_year = 252
                elif obs_per_year > 40:
                    periods_per_year = 52
                elif obs_per_year > 8:
                    periods_per_year = 12
                else:
                    periods_per_year = max(1, int(obs_per_year))
            else:
                periods_per_year = 252

    # 根据标签名称推断 label buffer，例如 "fwd_ret_21d" -> "21D"
    label_buffer = "0D"
    if label:
        m = re.search(r"(\d+)[dD]", label)
        if m:
            label_buffer = f"{m.group(1)}D"
        elif "8h" in label.lower():
            label_buffer = "1D"

    # fold 边界从建模数据集推导，与 canonical_window 使用同一来源。不要把只含
    # validation 的 daily_returns 传给 walk-forward splitter；当 train_size 大于
    # validation 窗口时，该做法会失败，例如 8 年窗口配置 10 年 train_size
    splits = fold_boundaries(case_study_id, label)
    if not splits:
        logger.warning(
            "Cannot load fold boundaries for %s/%s — skipping fold metrics", case_study_id, label
        )
        return {}

    fold_results: dict[int, dict[str, float]] = {}

    # 将时间戳转为 Date，以便与 fold 边界统一比较
    ts_dtype = daily_returns["timestamp"].dtype
    if ts_dtype != pl.Date:
        daily_returns = daily_returns.with_columns(pl.col("timestamp").cast(pl.Date))

    for split in splits:
        fold_id = split["fold"]
        val_start = str(split["val_start"])[:10]  # 格式为 "YYYY-MM-DD"
        val_end = str(split["val_end"])[:10]

        from datetime import date as date_cls

        start_date = date_cls.fromisoformat(val_start)
        end_date = date_cls.fromisoformat(val_end)

        mask = (daily_returns["timestamp"] >= start_date) & (daily_returns["timestamp"] <= end_date)

        fold_returns = daily_returns.filter(mask)

        if len(fold_returns) < 5:
            logger.debug("Fold %d has only %d returns — skipping", fold_id, len(fold_returns))
            continue

        returns_arr = fold_returns["daily_return"].to_numpy()
        fold_metrics = compute_portfolio_metrics(returns_arr, periods_per_year=periods_per_year)

        # 添加 fold 元数据
        fold_metrics["n_days"] = len(fold_returns)

        fold_results[fold_id] = fold_metrics

    return fold_results


def compute_classification_metrics_from_predictions(
    predictions,
    *,
    y_true_col: str = "actual",
    y_score_col: str = "prediction",
    fold_col: str = "fold",
    eval_col: str | None = None,
    label: str | None = None,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    class_values: list | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """为现有预测 DataFrame 计算分类指标（AUC/log_loss/brier/accuracy）。

    这是 :func:`compute_prediction_fold_metrics` 的轻量包装函数，固定使用
    ``task_type="classification"``。未提供 ``class_values`` 时，根据
    ``y_true_col`` 的唯一值自动推导。这样 notebook 与 registry AUC backfill 脚本
    会走同一代码路径：后续训练运行登记分类预测集时，通过
    ``compute_prediction_fold_metrics`` 写入 ``auc_roc``；对已有预测集 backfill
    时，则通过本函数写入 ``auc_roc``。两者底层都使用同一个指标函数
    ``compute_classification_metrics``。

    预测 parquet 缺少 ``eval_col``，即连续收益列时，无法计算相对收益的 IC，
    只返回 AUC、log_loss 等分类指标。headline IC 字段填为 0.0 / NaN，以保持
    schema 稳定。

    返回 (headline_metrics, fold_metrics)。
    """
    import polars as pl

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    if class_values is None:
        class_values = (
            predictions[y_true_col].drop_nulls().unique().sort().cast(pl.Float64).to_list()
        )
        # float 值均为整数时转为 int，这通常出现在以 float32 保存的类别标签中
        # 该处理保留 `compute_classification_metrics` 使用的 {-1, 0, 1} 三状态顺序
        if all(float(v).is_integer() for v in class_values):
            class_values = [int(v) for v in class_values]

    # eval_col 缺失时，回退到将 y_true 作为 IC 目标。相对二元标签计算的 IC 没有
    # 解释价值，但上游函数仍可生成分类指标。headline IC 会退化为 2*(AUC-0.5)；
    # eval_col 缺失时，下游会丢弃 IC 字段，只持久化 AUC 指标族
    have_eval = eval_col and eval_col in predictions.columns
    if have_eval:
        return compute_prediction_fold_metrics(
            predictions,
            y_true_col=y_true_col,
            y_score_col=y_score_col,
            fold_col=fold_col,
            date_col=date_col,
            entity_col=entity_col,
            task_type="classification",
            class_values=class_values,
            eval_col=eval_col,
            label=label,
        )

    # 没有 eval_col 时，逐 fold 直接计算分类指标
    import numpy as np

    from utils.modeling import compute_classification_metrics

    folds = sorted(predictions[fold_col].unique().drop_nulls().to_list())
    fold_results: dict[int, dict[str, float]] = {}
    for fold_id in folds:
        fold_preds = predictions.filter(pl.col(fold_col) == fold_id)
        yt = fold_preds[y_true_col].to_numpy().astype(float)
        yp = fold_preds[y_score_col].to_numpy().astype(float)
        cls_m = compute_classification_metrics(yt, yp, class_values)
        # compute_classification_metrics 不会为多分类有序标签，例如 {-1, 0, 1}，
        # 返回单一 auc_roc。这里将其合并为“上涨与非上涨”，即第 6b 节对称 panel
        # 的自然方向信号，并将结果持久化为 auc_roc
        if len(class_values) > 2 and "auc_roc" not in cls_m:
            from sklearn.metrics import roc_auc_score

            valid = np.isfinite(yt) & np.isfinite(yp)
            yb01 = (yt[valid] > 0).astype(int)
            if 0 < yb01.sum() < len(yb01):
                cls_m["auc_roc"] = float(roc_auc_score(yb01, yp[valid]))
        fold_results[fold_id] = cls_m

    # Headline：对所有 fold 都生成的各项指标取跨 fold 均值
    headline: dict[str, float] = {"task_type": "classification"}
    if fold_results:
        keys = set().union(*(fm.keys() for fm in fold_results.values()))
        for k in keys:
            vals = [fm[k] for fm in fold_results.values() if k in fm]
            if vals:
                headline[k] = float(np.mean(vals))

    return headline, fold_results


def compute_regression_vs_binary_auc(
    predictions,
    binary_labels,
    *,
    y_score_col: str = "prediction",
    binary_col: str = "y_binary",
    join_keys: tuple[str, ...] = ("symbol", "timestamp"),
) -> dict[str, float]:
    """计算回归分数相对同源二元方向标签的 AUC。

    供 AUC backfill 的 Cohort B 使用：将回归预测集 ``fwd_ret_5d`` 与匹配的二元
    方向标签 ``fwd_dir_5d`` 按 (symbol, timestamp) 连接，再计算 AUC。回归分数
    视为排序信号，分数越高表示上涨可能性越大；AUC 衡量相对实际方向，高分样本
    是否排在低分样本之前。

    参数
    ----
    predictions : pl.DataFrame
        回归预测集，列中包含 ``y_score_col`` 与 ``join_keys``。
    binary_labels : pl.DataFrame
        同源标签 parquet，包含二元方向列 ``binary_col`` ∈ {0, 1} 以及匹配的
        ``join_keys``。
    y_score_col : str
        ``predictions`` 中的连续分数列。
    binary_col : str
        ``binary_labels`` 中的二元 {0, 1} 方向列。
    join_keys : tuple of str
        连接键，默认为 ``(symbol, timestamp)``。

    返回
    ----
    dict[str, float]
        ``{"auc_roc": float, "auc_pr": float, "n_obs": int}``。连接结果少于
        100 行或二元列退化时返回空字典。
    """
    import numpy as np
    import polars as pl
    from sklearn.metrics import average_precision_score, roc_auc_score

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)
    if not isinstance(binary_labels, pl.DataFrame):
        binary_labels = pl.from_pandas(binary_labels)

    join = predictions.join(
        binary_labels.select([*join_keys, binary_col]),
        on=list(join_keys),
        how="inner",
    )
    if join.height < 100:
        return {}
    yb = join[binary_col].to_numpy().astype(float)
    ys = join[y_score_col].to_numpy().astype(float)
    valid = np.isfinite(ys) & np.isfinite(yb)
    if valid.sum() < 100:
        return {}
    yb, ys = yb[valid], ys[valid]
    # 转换为 {0,1}：将正方向视为类别 1
    yb01 = (yb > 0).astype(int)
    if yb01.sum() == 0 or yb01.sum() == len(yb01):
        return {}
    return {
        "auc_roc": float(roc_auc_score(yb01, ys)),
        "auc_pr": float(average_precision_score(yb01, ys)),
        "n_obs": int(len(yb01)),
    }


def compute_fold_metrics_from_predictions(
    all_predictions,
    best_config: str,
    best_epoch: int,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
):
    """根据已登记预测表计算逐 fold 截面 IC。

    筛选最佳 (config, epoch)，再按 fold_id 分组，返回包含
    [fold_id, ic_mean, n_test] 的 polars DataFrame。

    供 deep_learning、tabular_dl、darts_forecasting 运行器在 CV 结束时组装
    fold_metrics 汇总。
    """
    import polars as pl
    from ml4t.diagnostic.metrics import cross_sectional_ic

    if all_predictions.height == 0 or best_config is None:
        return pl.DataFrame()

    best_preds = all_predictions.filter(
        (pl.col("config") == best_config) & (pl.col("epoch") == best_epoch)
    )
    if best_preds.height == 0:
        return pl.DataFrame()

    rows = []
    for fold_id in sorted(best_preds["fold_id"].unique().to_list()):
        fold_df = best_preds.filter(pl.col("fold_id") == fold_id)
        _entity = entity_col if entity_col and entity_col in fold_df.columns else None
        result = cross_sectional_ic(
            fold_df,
            fold_df,
            pred_col="y_score",
            ret_col="y_true",
            date_col=date_col,
            entity_col=_entity,
            method="spearman",
            min_obs=5,
        )
        rows.append(
            {
                "fold_id": fold_id,
                "ic_mean": result["ic_mean"],
                "n_test": fold_df.height,
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()
