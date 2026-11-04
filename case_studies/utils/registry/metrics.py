"""计算预测与回测指标。"""

from __future__ import annotations

import logging
import math
from typing import Any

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
    label_buffer: str | None = None,
    direction_labels=None,
    direction_col: str | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """根据预测 DataFrame 计算标准化指标。

    根据给定的 ``task_type`` 决定要计算哪些指标。

    ``label_buffer`` 是案例研究在 ``setup.yaml`` 中声明的持有期。将其除以预测时间戳的
    间隔后，可得到日内标签的 HAC 带宽；仅凭标签名称无法表达其重叠范围。若未提供此值，
    则退回到从标签名称解析期限，这会把分钟级标签误读为月度标签。

    当 ``task_type="classification"`` 时，必须提供 ``eval_col``，并指定其中含有二元或
    类别标签所依据的连续收益。IC 根据该连续收益计算；AUC、log_loss、accuracy 等则根据
    二元的 ``y_true_col`` 计算。若将 IC 对二元标签计算，结果会退化为 ``2·(AUC − 0.5)``，
    这不是收益的有效 Spearman 秩相关。

    返回 (headline_metrics, fold_metrics)，其中：
    - headline_metrics：汇总所有数据折的指标
    - fold_metrics：按 fold_id 标识的逐折明细

    分数为常数的数据折不会产生截面 IC。headline ``ic_mean`` / ``ic_std`` / ``ic_t`` /
    ``pct_positive`` 只根据实际产生 IC 的数据折计算；``n_folds_ic`` 报告这些数据折数，
    并与 ``n_folds`` 对照。若定义出 IC 的数据折少于两个，或各折没有离散程度，``ic_t``
    就为 None。逐折计算的 ``ic_t`` 仅用于诊断；推断统计量是下方根据每日 IC 序列及其置信
    区间计算的 ``ic_t_hac``。

    回归指标：ic、ic_std、rmse、mae、n_entities
    分类指标：ic、ic_std、auc_roc、log_loss、brier_score、accuracy、balanced_accuracy、
        auc_pr、n_entities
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

    from case_studies.utils.notebook_contracts import defined_ic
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

        # 逐日期的截面 IC：直接传入 polars 数据框（不往返转换为 numpy）。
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
            # 分类指标：根据二元 y_true 计算 AUC/log_loss/accuracy。
            cls_m = compute_classification_metrics(yt_fold, yp_fold, class_values)
            # 多分类有序标签（例如 {-1, 0, 1}）无法由 compute_classification_metrics 直接得到单一
            # auc_roc。先合并为“上涨 vs 未上涨”来计算——这是 §6b 对称面板采用的自然方向信号——再将
            # 结果作为 auc_roc 持久化；无论标签是二元还是三分类，该对称面板都只需查询注册表即可。
            if len(class_values) > 2 and "auc_roc" not in cls_m:
                from sklearn.metrics import roc_auc_score

                yb01 = (yt_fold[valid_all] > 0).astype(int)
                yp_v = yp_fold[valid_all]
                if 0 < yb01.sum() < len(yb01):
                    cls_m["auc_roc"] = float(roc_auc_score(yb01, yp_v))
            fold_m.update(cls_m)

        fold_results[fold_id] = fold_m

    # 汇总统计只根据产生了*有定义* IC 的数据折计算。
    #
    # 某折的分数若为常数，就不存在截面秩相关，因此 `cross_sectional_ic` 会为其返回 NaN——
    # 曾有一个 L1 配置在一折中将所有系数归零，暴露了此问题。直接用 `np.mean`/`np.std` 汇总
    # 会使 NaN 传播到每个主要指标；而且 `np.nan > 0` 为 False，导致 `ic_t` 检查落入哨兵值
    # `0.0`。存储 `ic_t = 0.0` 会被理解为“该 IC 与零无法区分”，这是一个明确判断；但“无法
    # 计算”并非这个判断。应只汇总有定义 IC 的折，将其数量记入 `n_folds_ic`，与 `n_folds`
    # 并列以显示覆盖情况；不存在的 t 统计量返回 None（SQL NULL）。
    #
    # `ic_std` 仍沿用未定义时返回 0.0 的约定：`case_studies/utils/gbm.py` 中的
    # `_verify_cached_config` 会通过 `float()` 读取存储值，而 NULL 会导致其报错。
    fold_ics = [fm["ic"] for fm in fold_results.values()]
    defined_ics = [float(ic) for ic in fold_ics if ic is not None and np.isfinite(ic)]
    n_ic = len(defined_ics)
    ic_dispersion = float(np.std(defined_ics)) if n_ic > 1 else 0.0
    headline: dict[str, float | str | None] = {
        "ic_mean": float(np.mean(defined_ics)) if n_ic else None,
        "ic_std": ic_dispersion,
        "ic_t": float(np.mean(defined_ics) / (ic_dispersion / np.sqrt(n_ic)))
        if n_ic > 1 and ic_dispersion > 0
        else None,
        "n_folds": len(folds),
        "n_folds_ic": n_ic,
        "pct_positive": float(np.mean([ic > 0 for ic in defined_ics])) if n_ic else None,
        "task_type": "classification" if task_type == "classification" else "regression",
    }

    # 汇总分类主要指标（跨折取均值）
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

    # ---- 按日汇总的不确定性（HAC + 区块自助法）-----------------
    # 观测单位是日期，而非资产预测。将各折所有样本外日期合并为单一序列，计算 HAC 标准误和
    # 平稳区块自助法置信区间。`model_analysis` notebook 使用此方法计算主要 IC/AUC 及其置信区间。
    horizon = horizon_in_observations(
        label_buffer, predictions[date_col] if date_col in predictions.columns else None
    )
    if horizon is None:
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
    defined_daily_ic = defined_ic(daily_ic) if isinstance(daily_ic, pl.DataFrame) else None
    if defined_daily_ic is not None and defined_daily_ic.height >= 3:
        ic_unc = compute_ic_uncertainty(
            defined_daily_ic.select("ic"),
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
        # 标签为二元 0/1 时，计算每日 AUC 及其不确定性。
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

    # 这是上方分类路径的对应实现。分类模型根据其标签来源的连续收益评分 IC；回归模型则根据
    # 从其自身收益派生的方向标签评分 AUC。两类方向标签都可选——九个案例研究中有五个根本未
    # 声明分类标签——且二者都不是选择标准，选择标准仍是验证集回测 Sharpe。
    if not is_classification and direction_labels is not None and direction_col:
        # 不得因此终止运行。这是对上述已计算指标的补充读取；同类标签的 schema 异常不能导致
        # 整次运行的结果丢失。
        #
        # 但失败原因必须留在读取方能看到的位置。过去错误只写入 `logger.warning`，记录在运行成功后
        # 会被执行框架删除的 papermill 日志中；数据库行的 `direction_label` 则留为 NULL。这个值
        # 与“该标签未声明对应的方向标签”时使用的 NULL 完全相同；后者是各模型族在
        # `fwd_ret_24h` 上的合法状态。两者表面相同、含义相反，这种歧义掩盖了一个真实结果：
        # `crypto_perps_funding` 中每个 `deep_learning` 运行都曾在此因时间单位不匹配而失败；
        # 连接问题修复后，21 个显著集合中有 20 个 AUC 低于 0.5，且置信区间排除了 0.5。
        #
        # 因此，失败原因会写在缺失值旁。成功路径也会清除旧原因，而非仅在失败路径写入，这样存储的
        # 错误不会在其原因消失后继续残留：成功计算时会明确将该字段覆盖为 NULL，无论上次尝试留下
        # 什么内容，调用方都无需记得清除。
        try:
            computed = compute_cross_sectional_direction_auc(
                predictions,
                direction_labels,
                y_score_col=y_score_col,
                direction_col=direction_col,
                date_col=date_col,
                entity_col=_entity,
                horizon=int(max(1, horizon)),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("direction AUC against %s not computed: %s", direction_col, exc)
            # 对文本进行截断，因为此信息是指标行中的诊断项，而非日志：错误类型和首行已足以识别
            # 问题；polars 的 schema 错误后面还会带数百字符的数据框详情。
            detail = " ".join(str(exc).split())
            headline["direction_label_error"] = f"{type(exc).__name__}: {detail}"[:300]
        else:
            headline.update(computed)
            # 返回空结果是第三种状态，以前它和抛出异常一样不易察觉。当连接后的数据框太小、标签
            # 退化，或有定义 AUC 的日期少于三个时，函数会拒绝计算而非抛出异常；这几种情形都会
            # 留下相同的 NULL。能运行到这里本身就说明已声明并请求对应的方向标签，因此“拒绝计算”
            # 与“不存在此标签”是两种不同含义，值得在对应记录中注明。
            headline["direction_label_error"] = (
                None
                if computed
                else (
                    "not computable: fewer than 100 joined rows, a degenerate direction "
                    "label, or fewer than 3 dates carrying a defined AUC"
                )
            )

    return headline, fold_results


# 大小写有区别：`M` 表示月，`min` 表示分钟；不区分二者曾导致 15 分钟标签使用 314 阶滞后的
# HAC 带宽。此处有意不接受单独的 `m`——它可能表示二者中的任意一个，而九个案例研究都没有
# 声明该写法，因此拒绝它不会造成损失，并能从源头消除歧义。
_SUB_DAILY_UNITS = {
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "T": 60.0,
    "h": 3600.0,
    "H": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}


def _duration_seconds(text: str | None) -> float | None:
    """返回已声明时长对应的秒数，例如 ``15min``、``60_minute`` 或 ``8H``。

    仅能解析日内时长。交易日历中的一天、一周或一个月没有固定秒数；此辅助函数就是为了避免
    将它们当成固定秒数处理。
    """
    if not text:
        return None
    import re

    match = re.fullmatch(r"\s*(\d+)\s*[_-]?\s*([A-Za-z]+)\s*", str(text))
    if match is None:
        return None
    unit = match.group(2)
    seconds = _SUB_DAILY_UNITS.get(unit) or _SUB_DAILY_UNITS.get(unit.lower())
    if seconds is None:
        return None
    return int(match.group(1)) * seconds


def _observation_step_seconds(dates: Any) -> float | None:
    """计算 IC 序列相邻观测之间的秒数。

    该序列在每个不同决策时间戳上各有一个 IC，因此计算滞后数时使用的步长就是这里所求的时长。
    此处直接根据时间戳测量，而不采用声明的频率，因为两者可能不一致：nasdaq100 声明每 15 分钟
    再平衡一次，但预测是在构造特征所用的一分钟网格上登记的。

    取正时间间隔的众数，而非均值：隔夜或周末的时段间隔并非网格步长；若纳入平均值，会放大
    步长并缩小由此计算出的每个滞后数。
    """
    import polars as pl

    if dates is None or not isinstance(dates, pl.Series):
        return None
    stamps = dates.drop_nulls().unique().sort()
    if stamps.len() < 3:
        return None
    if stamps.dtype == pl.Date:
        stamps = stamps.cast(pl.Datetime("us"))
    if stamps.dtype.base_type() != pl.Datetime:
        return None
    gaps = stamps.diff().drop_nulls().dt.total_microseconds()
    gaps = gaps.filter(gaps > 0)
    if gaps.is_empty():
        return None
    return float(gaps.mode().min()) / 1e6


def horizon_in_observations(label_buffer: str | None, dates: Any) -> int | None:
    """计算日内标签的持有期跨越多少个 IC 观测。

    标签名称无法表达这一信息。``fwd_ret_15m`` 表示 15 分钟，``fwd_ret_1m`` 表示一个月；
    两者都会被解析为数字后接 ``m``。将前者误读为月份，会把一个 15 分钟标签解析为 315，
    并将 HAC 带宽设为 314 阶滞后。案例研究声明的缓冲期可以区分二者：分别是 ``15min`` 和
    ``1M``。将缓冲期除以计算滞后时所用序列的步长，就可把时长转换为
    ``compute_ic_uncertainty`` 所需的重叠阶数。

    除非缓冲期是日内时长，否则返回 ``None``；日频、周频和月频标签仍由
    :func:`_infer_horizon_from_label` 处理。交易日历中的一天、一周和一个月都没有固定秒数，
    因此在此处没有日历可用时无法执行相同的除法运算。
    """
    buffer_s = _duration_seconds(label_buffer)
    step_s = _observation_step_seconds(dates)
    if buffer_s is None or step_s is None or step_s <= 0:
        return None
    return max(1, math.ceil(buffer_s / step_s))


def _infer_horizon_from_label(label: str | None) -> int:
    """根据标签名称解析前向收益期限，以标签步长为单位。

    `fwd_ret_5d` -> 5，`fwd_dir_21d` -> 21，`fwd_class_1m` -> 21，
    `fwd_carry_8h` -> 1（一个 8 小时 bar）。标签缺失时默认返回 1。调用方应始终传入
    `label=`，使 HAC 滞后阶数与 horizon-1 相符。

    有些已部署的标签没有 `<number><unit>` 标记。`ret_to_expiry`（标普 500 期权，持有至到期）
    根据其 `buffer: 35D` 设置会重叠约 35 个交易日；若将其解析为 1，会悄悄把 HAC 带宽设得
    过小（第 13 章 §13.9 曾出现此问题）。此处会按名称识别该标签。任何*其他*无法解析的标签
    都会触发警告，并保守地回退为 1；调用方应在调用处显式传入期限。
    """
    if not label:
        return 1
    import re

    s = label.lower()
    # 为不含 <number><unit> 标记的标签指定期限。
    if "to_expiry" in s:
        return 35
    m = re.search(r"(\d+)\s*([dhwm])", s)
    if not m:
        import warnings

        warnings.warn(
            f"_infer_horizon_from_label: label {label!r} has no <number><unit> "
            "token and is not a named horizon; defaulting to horizon=1, which "
            "under-lags the HAC bandwidth for any overlapping label. Pass an "
            "explicit horizon at the call site.",
            stacklevel=2,
        )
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
    """按各数据折边界切分每日收益，并计算逐折回测指标。

    使用 setup.yaml 中的评估配置确定折边界，然后对每折的收益片段计算 PortfolioAnalysis 指标。

    参数
    ----------
    daily_returns : pl.DataFrame
        [timestamp, daily_return]：完整的回测收益序列。
    case_study_id : str
        用于加载 setup.yaml 的案例研究标识符。
    label : str
        标签名称（例如 "fwd_ret_21d"），用于计算确定折边界的标签缓冲期。
    periods_per_year : int
        年化因子。若为 0，则根据数据频率自动推断。

    返回
    -------
    dict[int, dict[str, float]]
        {fold_id: {metric: value, ...}, ...}
    """
    import re

    import polars as pl

    from case_studies.utils.backtest_runner import compute_portfolio_metrics
    from case_studies.utils.cv_window import fold_boundaries

    if not isinstance(daily_returns, pl.DataFrame):
        daily_returns = pl.from_pandas(daily_returns)

    # 确定 periods_per_year 的优先顺序：先采用 daily_returns 网格声明的约定，再用交易所日历，
    # 最后根据实际数据频率推断。三者中只有 `evaluation.periods_per_year` 能区分真正的月频序列
    #（us_firm，12）与按月再平衡、但按日盯市的策略（etfs，252）。
    # 调用方若未提供该值——代码树中只有 `BacktestExplorer.backfill_fold_metrics` 如此——就会使用
    # 与 `run_backtest` 相同的频率核对，避免把经过稀疏化的回填网格按声明的日频年化。
    if periods_per_year == 0 or periods_per_year is None:
        try:
            from case_studies.utils.backtest_runner import reconcile_periods_per_year
            from case_studies.utils.uncertainty import periods_per_year_from_setup

            declared = int(periods_per_year_from_setup(case_study_id))
            periods_per_year = (
                reconcile_periods_per_year(declared, daily_returns, case_study=case_study_id)
                if declared
                else 0
            )
        except (KeyError, FileNotFoundError, ImportError):
            periods_per_year = 0
    if periods_per_year == 0 or periods_per_year is None:
        # 尝试从 setup.yaml 获取日历 → exchange_calendars
        try:
            from case_studies.utils.backtest_runner import calendar_periods_per_year
            from utils.cv_splits import load_evaluation_config

            eval_cfg = load_evaluation_config(case_study_id)
            calendar = eval_cfg.get("calendar", "NYSE")
            periods_per_year = calendar_periods_per_year(calendar)
        except (KeyError, FileNotFoundError, ImportError):
            # 后备方案：根据数据频率估算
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

    # 根据标签名称推断缓冲期（例如 "fwd_ret_21d" → "21D"）
    label_buffer = "0D"
    if label:
        m = re.search(r"(\d+)[dD]", label)
        if m:
            label_buffer = f"{m.group(1)}D"
        elif "8h" in label.lower():
            label_buffer = "1D"

    # 数据折边界根据建模数据集推导（与 canonical_window 使用相同的数据源）。避免将仅含验证集的
    # daily_returns 传给滚动前推切分器；若 train_size 大于验证窗口长度就会失败（例如用 10Y
    # train_size 切分 8Y 验证窗口）。
    splits = fold_boundaries(case_study_id, label)
    if not splits:
        logger.warning(
            "Cannot load fold boundaries for %s/%s — skipping fold metrics", case_study_id, label
        )
        return {}

    fold_results: dict[int, dict[str, float]] = {}

    # 将时间戳转换为 Date，以便统一与折边界比较
    ts_dtype = daily_returns["timestamp"].dtype
    if ts_dtype != pl.Date:
        daily_returns = daily_returns.with_columns(pl.col("timestamp").cast(pl.Date))

    # 在切分序列前，先从完整收益序列确定账户何时归零。破产之后才开始的折，其收益全为零；
    # 仅含零值的片段与策略没有交易无法区分：对其调用 `compute_portfolio_metrics` 会报告
    # `ruin=0`、Sharpe 为 0、且没有回撤；这会生成一条看似正常的记录，然而该期间组合已不存在。
    # 包含破产时点的折会自行检测出来；之后的折则收到该信息。
    from case_studies.utils.backtest_runner import first_ruin_index

    ruin_index = first_ruin_index(daily_returns["daily_return"].to_numpy())
    ruin_date = None if ruin_index is None else daily_returns["timestamp"].to_list()[ruin_index]

    for split in splits:
        fold_id = split["fold"]
        val_start = str(split["val_start"])[:10]  # "YYYY-MM-DD"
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
        if ruin_date is not None and start_date > ruin_date:
            from case_studies.utils.backtest_runner import _apply_ruin_semantics

            # 此折开始时账户已归零。应报告破产信息，而不是报告其后留下的零收益；同时沿用完整
            # 收益路径中的破产索引，使逐折记录与总体记录对破产时点的判断一致。
            fold_metrics = _apply_ruin_semantics(fold_metrics, ruin_index)

        # 添加数据折元数据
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
    """为已有的预测 DataFrame 计算分类指标（AUC/log_loss/brier/accuracy）。

    这是对 :func:`compute_prediction_fold_metrics` 的轻量封装，固定使用
    ``task_type="classification"``；若未提供 ``class_values``，则根据 ``y_true_col``
    的唯一值自动推导。此封装使 notebook 与注册表 AUC 回填脚本调用同一路径：未来登记分类
    预测集的训练运行会通过 ``compute_prediction_fold_metrics`` 填充 ``auc_roc``；而已有
    预测集的回填则通过此函数填充 ``auc_roc``。二者底层使用同一个指标函数
    (``compute_classification_metrics``)。

    若预测 parquet 中缺少 ``eval_col``（连续收益），则无法计算收益 IC；此时只返回分类指标
    （AUC/log_loss 等）。为保持 schema 稳定，主要 IC 字段填为 0.0 / NaN。

    返回 (headline_metrics, fold_metrics)。
    """
    import polars as pl

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    if class_values is None:
        class_values = (
            predictions[y_true_col].drop_nulls().unique().sort().cast(pl.Float64).to_list()
        )
        # 浮点数值为整数时转换为 int（float32 存储的分类标签通常如此）。这会保留
        # `compute_classification_metrics` 使用的 {-1, 0, 1} 三态顺序。
        if all(float(v).is_integer() for v in class_values):
            class_values = [int(v) for v in class_values]

    # 若缺少 eval_col，就退回到将 y_true 作为 IC 目标；根据二元标签计算的 IC 毫无意义，
    # 但上游函数仍会生成分类指标。主要 IC 会退化为 2*(AUC-0.5)；下游在缺少 eval_col 时
    # 会舍弃 IC 字段，只持久化 AUC 指标。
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

    # 缺少 eval_col：手动逐折计算分类指标。
    import numpy as np

    from utils.modeling import compute_classification_metrics

    folds = sorted(predictions[fold_col].unique().drop_nulls().to_list())
    fold_results: dict[int, dict[str, float]] = {}
    for fold_id in folds:
        fold_preds = predictions.filter(pl.col(fold_col) == fold_id)
        yt = fold_preds[y_true_col].to_numpy().astype(float)
        yp = fold_preds[y_score_col].to_numpy().astype(float)
        cls_m = compute_classification_metrics(yt, yp, class_values)
        # 多分类有序标签（例如 {-1, 0, 1}）无法由 compute_classification_metrics 直接
        # 得到单一的 auc_roc。将标签合并为“上涨 vs 未上涨”后计算，并作为 auc_roc 持久化；
        # 这是 §6b 对称面板采用的自然方向信号。
        if len(class_values) > 2 and "auc_roc" not in cls_m:
            from sklearn.metrics import roc_auc_score

            valid = np.isfinite(yt) & np.isfinite(yp)
            yb01 = (yt[valid] > 0).astype(int)
            if 0 < yb01.sum() < len(yb01):
                cls_m["auc_roc"] = float(roc_auc_score(yb01, yp[valid]))
        fold_results[fold_id] = cls_m

    # 对各折均生成的每项指标，计算其跨折均值作为主要指标。
    headline: dict[str, float] = {"task_type": "classification"}
    if fold_results:
        keys = set().union(*(fm.keys() for fm in fold_results.values()))
        for k in keys:
            vals = [fm[k] for fm in fold_results.values() if k in fm]
            if vals:
                headline[k] = float(np.mean(vals))

    return headline, fold_results


_CLOCK_UNIT_NS = {"ms": 1_000_000, "us": 1_000, "ns": 1}


def _cast_to_label_clock(frame, date_col: str, target):
    """将预测时间戳转换到标签使用的时钟；若转换会截断精度，则拒绝转换。

    此函数只用于预测一侧。标签面板是权威来源，因为 `value_digest` 对时间单位敏感：若预测
    数据框被改写为不同单位，就无法再重现其规格记录的 `expected_prediction_keys.digest`。
    因此，`registry/store.py::_timestamps_as_utc` 会规范化时区，但有意保留时间单位。读取时
    转换不会产生成本，也不会改变已存储的字节。

    polars 会静默执行精度变窄的转换，因此这里会检查标签确实无法表示的精度，以免直到连接时才
    发现匹配行数悄悄减少。
    """
    import polars as pl

    source_unit = getattr(frame.schema[date_col], "time_unit", None)
    target_unit = getattr(target, "time_unit", None)
    source_ns = _CLOCK_UNIT_NS.get(source_unit or "", 0)
    target_ns = _CLOCK_UNIT_NS.get(target_unit or "", 0)

    if source_ns and target_ns and source_ns < target_ns:
        remainder = target_ns // source_ns
        lost = frame.select(
            (pl.col(date_col).dt.timestamp(source_unit) % remainder != 0).sum()
        ).item()
        if lost:
            raise ValueError(
                f"cannot put {date_col!r} on the label's clock without losing precision: "
                f"{lost:,} of {frame.height:,} prediction stamps carry sub-{target_unit} "
                f"detail that {target_unit!r} cannot hold. The label panel is the authority "
                "on the decision clock, so this is a producer that is stamping finer than "
                "the panel it is scored against."
            )
    return frame.with_columns(pl.col(date_col).cast(target))


def compute_cross_sectional_direction_auc(
    predictions,
    direction_labels,
    *,
    y_score_col: str = "y_score",
    direction_col: str,
    date_col: str = "timestamp",
    entity_col: str | None = "symbol",
    horizon: int = 1,
    min_obs: int = 5,
    n_boot: int = 1000,
) -> dict[str, float]:
    """逐日期计算回归分数与对应方向标签之间的 AUC。

    这是 ``compute_prediction_fold_metrics`` 已为分类模型执行操作的反向对应：分类模型使用其
    标签来源连续收益计算 IC。此处则用回归模型的预测分数与从*其自身*收益派生的方向标签计算
    AUC，因此可以在同一期限上同时比较回归和分类模型的这两项指标。

    **AUC 按截面计算：先在每个日期内计算，再取平均**，与 IC 完全相同。将所有
    ``(entity, date)`` 行合并成一个 ROC 会测量其他内容：若某日大多数横截面成员都上涨，
    高分就更容易对应正向结果，无论它在当日的排名如何；这样汇总后的数值会把基准率变化
    错当成模型表现。仅在同时包含两种标签的分类记录上测量时，月度横截面近乎平衡的
    ``us_firm_characteristics`` 中，两种 AUC 相差 0.0002；而在
    ``sp500_equity_option_analytics`` 中，汇总 AUC 为 0.5308，截面 AUC 为 0.5063，即
    高于 0.5 的幅度分别为 0.0308 和 0.0063，前者是后者的五倍。

    该分数用于排序信号：分数越高，越可能上涨。若标签超过两个等级，则按 ``> 0`` 将标签
    合并为上涨与未上涨，这与分类路径处理有序面板时采用的约定相同。

    返回与分类路径完全相同键名的 ``auc_*`` 数据块，并附上 ``direction_label``，注明作为
    比较对象的对应方向标签。这样两种任务类型都会填充相同的列，查询方无需区分正在读取哪种
    结果。若连接后的数据太少、标签退化，或有定义 AUC 的日期少于三个，则返回 ``{}``；
    “不可计算”不是一个数值。
    """
    import polars as pl
    from ml4t.diagnostic.metrics import compute_auc_uncertainty, cross_sectional_auc_series

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)
    if not isinstance(direction_labels, pl.DataFrame):
        direction_labels = pl.from_pandas(direction_labels)

    join_keys = [date_col] + ([entity_col] if entity_col else [])
    missing = [k for k in (*join_keys, direction_col) if k not in direction_labels.columns]
    if missing:
        raise KeyError(f"direction label frame is missing {missing}")
    if y_score_col not in predictions.columns:
        raise KeyError(f"predictions are missing {y_score_col!r}")

    left = predictions.select([*join_keys, y_score_col])
    right = direction_labels.select([*join_keys, direction_col])
    # 按日历日期索引的标签 parquet 与带 `datetime[ms]` 时间戳的预测进行连接时，polars 会直接
    # 拒绝，而不会自动转换。将预测时间戳缩窄为日期，不会凭空增加标签原本不含的精度；仅当标签
    # 为日频或更低频、且两侧 dtype 确有差异时，这样处理才正确。日内标签两侧均为 Datetime，
    # 无需转换。
    left_dt, right_dt = left.schema[date_col], right.schema[date_col]
    if left_dt != right_dt:
        if right_dt == pl.Date and left_dt in (
            pl.Datetime,
            *(pl.Datetime(u) for u in ("ms", "us", "ns")),
        ):
            left = left.with_columns(pl.col(date_col).cast(pl.Date))
        elif left_dt == pl.Date:
            right = right.with_columns(pl.col(date_col).cast(pl.Date))
        elif isinstance(left_dt, pl.Datetime) and isinstance(right_dt, pl.Datetime):
            # 只在时间单位或时区上不同的两个 Datetime 仍指向同一时刻；这正是曾导致指标完全丢失的
            # 情况：`deep_learning` 和 `latent_factors` 通过 `flush_fold_predictions` 写入注册表，
            # 其日期来自 numpy `datetime64` 数组，因此对应制品的单位为 `us`，而标签面板使用 `ms`。
            # 七个案例研究中共有 1,548 个制品受到此规则影响。
            #
            # 标签面板是权威口径，转换方向只能将预测对齐到标签，不能反过来：`value_digest` 对时间
            # 单位敏感，改写预测数据框的时间单位会改变 `computation.expected_prediction_keys.digest`，
            # 使制品无法重现其自身规格记录的摘要。因此 `registry/store.py::_timestamps_as_utc` 只
            # 统一时区，并明确保留原时间单位。只有读取数据时才允许转换。
            #
            # 此转换不会丢失精度，并且会进行核查，而非直接假设如此：`crypto_perps_funding` 中全部
            # 200 个 `us` 制品都没有行包含亚毫秒部分，因此转换为标签的时间单位不会改变时刻。若时间戳
            # 实际精度高于标签精度，则属于另一种情况；下方的 `assert_no_precision_loss` 会拒绝此类
            # 转换，而不会静默截断精度。
            left = _cast_to_label_clock(left, date_col, right_dt)
        else:
            raise TypeError(
                f"cannot align join key {date_col!r}: predictions are {left_dt}, "
                f"direction label {direction_col!r} is {right_dt}"
            )

    joined = left.join(right, on=join_keys, how="inner")
    # 连接结果为空表示键不匹配，而非标签不存在；二者不能混为一谈。
    # `us_firm_characteristics` 的预测行将实体重新编号为连续的 1..2712，而标签 parquet 使用
    # 实际 permno；两边键 dtype 相同，却没有任何重叠。因此若此处静默返回 `{}`，就会被理解为
    #“该案例研究未声明方向标签”，但事实并非如此。应指出不匹配来自哪一侧，并让调用方记录日志。
    if joined.height == 0:
        raise ValueError(
            f"no rows join predictions to {direction_col!r} on {join_keys}: "
            f"{predictions.height:,} prediction rows and {direction_labels.height:,} label "
            f"rows share no key. The prediction entity id is probably not the label's."
        )
    if joined.height < 100:
        return {}

    joined = joined.filter(
        pl.col(y_score_col).is_finite() & pl.col(direction_col).is_not_null()
    ).with_columns((pl.col(direction_col) > 0).cast(pl.Int8).alias("__up"))
    if joined.height < 100:
        return {}
    positives = int(joined.get_column("__up").sum())
    if positives == 0 or positives == joined.height:
        return {}

    daily = cross_sectional_auc_series(
        joined,
        joined,
        pred_col=y_score_col,
        label_col="__up",
        date_col=date_col,
        entity_col=entity_col,
        min_obs=min_obs,
    )
    if not isinstance(daily, pl.DataFrame) or daily.drop_nulls("auc").height < 3:
        return {}

    unc = compute_auc_uncertainty(
        daily.drop_nulls("auc").select("auc"), horizon=int(max(1, horizon)), n_boot=n_boot
    )
    return {
        "auc_mean_daily": unc["mean_auc"],
        "auc_std_daily": unc["std_auc"],
        "auc_n_days": float(unc["n_days"]),
        "auc_pct_above_null": unc["pct_above_null"],
        "auc_se_naive": unc["se_naive"],
        "auc_naive_lo": unc["ci_naive_lower"],
        "auc_naive_hi": unc["ci_naive_upper"],
        "auc_se_hac": unc["se_hac"],
        "auc_ci_lo": unc["ci_hac_lower"],
        "auc_ci_hi": unc["ci_hac_upper"],
        "auc_t_hac": unc["t_hac"],
        "auc_p_hac": unc["p_hac"],
        "auc_hac_lag": float(unc["hac_lag"]),
        "auc_boot_lo": unc["ci_boot_lower"],
        "auc_boot_hi": unc["ci_boot_upper"],
        "auc_boot_block": unc["boot_block_size"],
        "direction_label": direction_col,
    }


def compute_fold_metrics_from_predictions(
    all_predictions,
    best_config: str,
    best_epoch: int,
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    eval_col: str | None = None,
):
    """根据已登记的预测表计算逐折截面 IC。

    筛选最佳 (config, epoch)，再按 fold_id 分组，并返回包含
    [fold_id, ic_mean, n_test, n_entities] 的 polars DataFrame。

    供 deep_learning、tabular_dl 和 darts_forecasting 运行器使用，以便在 CV 结束时汇总
    fold_metrics。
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

    actual_col = eval_col if eval_col and eval_col in best_preds.columns else "y_true"
    rows = []
    for fold_id in sorted(best_preds["fold_id"].unique().to_list()):
        fold_df = best_preds.filter(pl.col("fold_id") == fold_id)
        _entity = entity_col if entity_col and entity_col in fold_df.columns else None
        result = cross_sectional_ic(
            fold_df,
            fold_df,
            pred_col="y_score",
            ret_col=actual_col,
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
                "n_entities": (
                    fold_df[entity_col].n_unique() if entity_col in fold_df.columns else 0
                ),
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()
