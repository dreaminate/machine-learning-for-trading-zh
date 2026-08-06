"""逐案例 ``*_model_analysis.py`` 与各章洞察 notebook 的渲染工具。

本模块配合 :mod:`case_studies.utils.analytics` 的 registry 查询，生成包含不确定性
信息的表格和图形。所有工具函数均返回 Polars DataFrame 或 Matplotlib Figure。

表格（返回 Polars DataFrame）：
    - :func:`holdout_decay_table`：各模型族 val IC ± CI 与 holdout IC ± CI；
    - :func:`selection_adjusted_leader_table`：各领先模型的 DSR/PBO/RC/k-variant。

图形（返回 Matplotlib Figure）：
    - :func:`headline_forest_plot`：按点估计排序的 IC ± CI 森林图；
    - :func:`fold_heatmap_with_ci`：带显著性明暗标记的 fold × family IC 热力图。

坐标轴叠加层（原位修改调用方传入的 ax）：
    - :func:`regime_coverage_strip`：fold IC 分布下方按市场状态着色的条带。

分类任务工具（Phase C 开始时补充）：
    - :func:`classification_triple`：AUC ± CI、accuracy ± CI、连续目标 IC ± CI；
    - :func:`cross_task_matrix`：{回归模型，分类模型} × {IC，AUC} 的 2×2 矩阵。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from case_studies.utils.analytics import (
    PRIMARY_LABELS,
    SHORT_NAMES,
    _query,
    _registry_path,
)
from case_studies.utils.notebook_contracts import degenerate_prediction_sql
from utils.style import COLORS

# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------


def holdout_decay_table(
    case_study: str,
    *,
    label: str | None = None,
    families: list[str] | None = None,
) -> pl.DataFrame:
    """比较 rank-1 领先模型的 validation 与 holdout IC、95% CI 及衰减幅度。

    按第 16 章选择流程的设计，每个案例至多有一个基于 holdout 重新训练的模型，
    即信号阶段的 rank-1 领先模型。本表按模型族逐行报告其 val 到 holdout 的衰减；
    未获选为 rank-1 的模型族，其 holdout 字段为空。

    数据始终从 ``prediction_sets`` 现查，不依赖预计算工件。优先使用
    ``ic_mean_daily`` 与 HAC CI；若尚未完成日频 pooled 回填，则回退到旧版
    ``ic_mean``，目前所有 holdout split 均采用该回退路径。

    返回字段：
        family, config_name, label,
        val_ic, val_ci_lo, val_ci_hi, val_ic_source,
        ho_ic,  ho_ci_lo,  ho_ci_hi,  ho_ic_source,
        decay_pp, decay_pct
    """
    label = label or PRIMARY_LABELS[case_study]
    db = _registry_path(case_study)
    if not db.exists():
        return pl.DataFrame()

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    # 优先使用日频 pooled IC 与 HAC CI；尚未完成回填时回退到旧版 ic_mean。
    # 截至 2026-04-30，holdout split 也在该回退范围内。
    sql = f"""
        SELECT
            t.family,
            t.config_name,
            t.label,
            p.split,
            COALESCE(pm.ic_mean_daily, pm.ic_mean) AS ic,
            pm.ic_ci_lo,
            pm.ic_ci_hi,
            pm.ic_n_days,
            CASE WHEN pm.ic_mean_daily IS NOT NULL THEN 'daily_hac' ELSE 'fold_mean' END AS ic_source
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split IN ('validation', 'holdout')
          {family_clause}
          AND COALESCE(pm.ic_mean_daily, pm.ic_mean) IS NOT NULL
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return pl.DataFrame()

    # 每个模型族至多有一个 holdout 重训练结果，即信号阶段 rank-1 领先模型。
    # 对这些模型族，记录中的 config_name 与 val_ic 必须来自实际被重训练的同一配置，
    # 不能采用 validation IC rank-1 配置，因为两者未必是同一模型。若只按 `family`
    # 连接，会把两个不同配置混为一行。例如某 ETF 案例的 validation IC rank-1 是
    # nlinear，而 holdout 重训练对象是 lstm_h64，此时会把 lstm_h64 的 holdout IC
    # 错误归给 nlinear。
    ho_leaders = (
        rows.filter(pl.col("split") == "holdout")
        .sort("ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select(
            "family",
            "config_name",
            pl.col("ic").alias("ho_ic"),
            pl.col("ic_ci_lo").alias("ho_ci_lo"),
            pl.col("ic_ci_hi").alias("ho_ci_hi"),
            pl.col("ic_source").alias("ho_ic_source"),
        )
    )

    # 对存在 holdout 重训练的模型族，提取同一 (family, config) 的 val IC。
    # 一项配置可能有多个 validation 预测，例如 DL checkpoints；这里取 IC 最高者，
    # 与 validation rank-1 的选择口径一致。
    val_rows = rows.filter(pl.col("split") == "validation")
    val_for_ho = (
        val_rows.join(
            ho_leaders.select("family", "config_name"),
            on=["family", "config_name"],
            how="inner",
        )
        .sort("ic", descending=True, nulls_last=True)
        .group_by(["family", "config_name"])
        .first()
        .select(
            "family",
            "config_name",
            "label",
            pl.col("ic").alias("val_ic"),
            pl.col("ic_ci_lo").alias("val_ci_lo"),
            pl.col("ic_ci_hi").alias("val_ci_hi"),
            pl.col("ic_source").alias("val_ic_source"),
        )
    )

    # 没有 holdout 重训练的模型族仍显示其 validation IC rank-1 领先模型；
    # 经过下方 left join 后，ho_* 字段为空。
    ho_families = ho_leaders.select("family")
    val_no_ho = (
        val_rows.join(ho_families, on="family", how="anti")
        .sort("ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select(
            "family",
            "config_name",
            "label",
            pl.col("ic").alias("val_ic"),
            pl.col("ic_ci_lo").alias("val_ci_lo"),
            pl.col("ic_ci_hi").alias("val_ci_hi"),
            pl.col("ic_source").alias("val_ic_source"),
        )
    )

    val = pl.concat([val_for_ho, val_no_ho])
    out = val.join(ho_leaders.drop("config_name"), on="family", how="left")
    out = out.with_columns(
        decay_pp=(pl.col("ho_ic") - pl.col("val_ic")),
        decay_pct=pl.when(pl.col("val_ic").abs() > 0)
        .then((pl.col("ho_ic") - pl.col("val_ic")) / pl.col("val_ic").abs() * 100.0)
        .otherwise(None),
    )
    return out.sort("val_ic", descending=True, nulls_last=True)


def selection_adjusted_leader_table(
    case_study: str,
    *,
    stage: str = "signal",
    label: str | None = None,
) -> pl.DataFrame:
    """返回各模型族 rank-1 回测及选择偏差调整后的统计量。

    将 ``backtest_metrics`` 与 ``training_runs`` 连接，并按 leader-hash 对已持久化的
    ``cohort_metrics``（cohort_type='family'）执行 LEFT JOIN。旧字段名 ``dsr``、
    ``dsr_pvalue``、``expected_max_sharpe`` 保存 **effective-rank (ER) DSR**，
    这是库维护者建议的默认口径；同时输出 ``dsr_mp`` 与 ``dsr_raw`` 供敏感性分析。
    非领先模型族记录的选择偏差字段为 NULL。

    返回字段：
        family, config_name, label,
        sharpe, sharpe_ci95_lo, sharpe_ci95_hi,
        psr_pvalue, dsr, dsr_pvalue, expected_max_sharpe,
        dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue,
        n_trials_effective_er, n_trials_effective_mp,
        ras_leader, ras_pvalue,
        reality_check_pvalue, pbo, k_variants
    """
    db = _registry_path(case_study)
    if not db.exists():
        return pl.DataFrame()

    label_clause = ""
    params: list = [stage]
    if label:
        label_clause = "AND t.label = ?"
        params.append(label)

    sql = f"""
        SELECT
            t.family,
            t.config_name,
            t.label,
            bm.sharpe,
            bm.sharpe_ci95_lo,
            bm.sharpe_ci95_hi,
            bm.psr_pvalue,
            cm.dsr_er                 AS dsr,
            cm.dsr_er_pvalue          AS dsr_pvalue,
            cm.expected_max_sharpe_er AS expected_max_sharpe,
            cm.dsr_mp,
            cm.dsr_mp_pvalue,
            cm.dsr_raw,
            cm.dsr_raw_pvalue,
            cm.n_trials_effective_er,
            cm.n_trials_effective_mp,
            cm.ras_leader,
            cm.ras_pvalue,
            cm.reality_check_pvalue,
            cm.pbo,
            cm.k_variants
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        LEFT JOIN cohort_metrics cm
               ON cm.cohort_type = 'family'
              AND cm.stage = b.stage
              AND cm.label = t.label
              AND cm.family = t.family
              AND cm.leader_hash = b.backtest_hash
        WHERE b.stage = ?
          {label_clause}
          AND bm.sharpe IS NOT NULL
          {degenerate_prediction_sql("p.prediction_hash")}
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return pl.DataFrame()

    # LEFT JOIN 后部分数值字段可能全部为 NULL；显式转换为 Float64，避免 Polars
    # 将其推断为 Null 类型而导致下游 ``.round()`` 调用失败。
    float_cols = [
        "dsr",
        "dsr_pvalue",
        "expected_max_sharpe",
        "dsr_mp",
        "dsr_mp_pvalue",
        "dsr_raw",
        "dsr_raw_pvalue",
        "n_trials_effective_er",
        "n_trials_effective_mp",
        "ras_leader",
        "ras_pvalue",
        "reality_check_pvalue",
        "pbo",
    ]
    casts = [pl.col(c).cast(pl.Float64) for c in float_cols if c in rows.columns]
    if casts:
        rows = rows.with_columns(casts)

    leaders = rows.sort("sharpe", descending=True, nulls_last=True).group_by("family").first()
    return leaders.sort("sharpe", descending=True, nulls_last=True)


# ---------------------------------------------------------------------------
# 图形
# ---------------------------------------------------------------------------


def headline_forest_plot(
    df: pl.DataFrame,
    *,
    ic_col: str = "ic_mean_daily",
    ci_lo_col: str = "ic_ci_lo",
    ci_hi_col: str = "ic_ci_hi",
    label_col: str = "config_name",
    family_col: str = "family",
    task_type_col: str | None = None,
    title: str = "",
    figsize: tuple[float, float] = (8.0, None),  # type: ignore[assignment]
) -> Figure:
    """绘制按点估计排序并带 95% CI 的森林图。

    包含零的置信区间使用低饱和度灰色；不跨零的置信区间采用
    :data:`utils.style.COLORS` 中对应模型族的颜色。零值参考线使用虚线。

    参数
    ----------
    df : pl.DataFrame
        必须包含 ``ic_col``、``ci_lo_col``、``ci_hi_col``、``label_col``、
        ``family_col``。可选的 ``task_type_col`` 用于补充任务类型标记。
    """
    required = {ic_col, ci_lo_col, ci_hi_col, label_col, family_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"forest plot missing columns: {missing}")

    sorted_df = df.sort(ic_col, descending=False, nulls_last=True).drop_nulls(ic_col)
    n = sorted_df.height
    if n == 0:
        raise ValueError("forest plot received empty (or fully-null) data")

    height = figsize[1] if figsize[1] is not None else max(2.5, 0.32 * n + 1.0)
    fig, ax = plt.subplots(figsize=(figsize[0], height), constrained_layout=True)

    ic = sorted_df[ic_col].to_numpy()
    lo = sorted_df[ci_lo_col].to_numpy()
    hi = sorted_df[ci_hi_col].to_numpy()
    families = sorted_df[family_col].to_list()
    labels = sorted_df[label_col].to_list()
    if task_type_col and task_type_col in sorted_df.columns:
        task_types = sorted_df[task_type_col].to_list()
        labels = [f"{lbl}  [{tt}]" if tt else lbl for lbl, tt in zip(labels, task_types)]

    family_palette = {
        "linear": COLORS.get("blue", "C0"),
        "gbm": COLORS.get("orange", "C1"),
        "deep_learning": COLORS.get("green", "C2"),
        "tabular_dl": COLORS.get("purple", "C3"),
        "latent_factors": COLORS.get("red", "C4"),
        "causal": COLORS.get("brown", "C5"),
        "benchmark": COLORS.get("gray", "C7"),
    }

    y_positions = np.arange(n)
    for i, (point, lo_i, hi_i, fam) in enumerate(zip(ic, lo, hi, families)):
        # NumPy 浮点数组以 NaN 表示空值；np.isfinite 同时捕获由 None 转换而来的
        # NaN 与显式 NaN。调用 ``to_numpy()`` 后，单纯判断 ``is not None`` 恒为真，
        # 会让 NaN 进入绘图过程。
        ci_valid = bool(np.isfinite(lo_i) and np.isfinite(hi_i))
        crosses_zero = ci_valid and lo_i <= 0 <= hi_i
        color = "#999999" if (not ci_valid or crosses_zero) else family_palette.get(fam, "#444444")
        if ci_valid:
            ax.plot([lo_i, hi_i], [i, i], color=color, linewidth=2.0, alpha=0.85)
        if np.isfinite(point):
            ax.plot(point, i, marker="o", color=color, markersize=6, zorder=3)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Information Coefficient (daily-pooled, 95% HAC CI)")
    if title:
        ax.set_title(title)
    ax.grid(True, axis="x", linestyle=":", alpha=0.3)
    return fig


def fold_heatmap_with_ci(
    case_study: str,
    label: str | None = None,
    *,
    families: list[str] | None = None,
    significance_threshold: float = 0.05,
    title: str = "",
) -> Figure:
    """绘制 fold IC × family 热力图，并弱化 p-value 高于阈值的单元格。

    数据来自 ``fold_metrics`` 与 ``training_runs`` 的连接结果。每个
    (family, fold) 单元格显示该组合的 rank-1 配置 IC；若 HAC t 统计量对应的
    p 值大于 ``significance_threshold``，则以灰色显示。

    返回
    -------
    matplotlib.figure.Figure
    """
    label = label or PRIMARY_LABELS[case_study]
    db = _registry_path(case_study)
    if not db.exists():
        raise FileNotFoundError(f"no registry for {case_study}")

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    sql = f"""
        SELECT
            t.family,
            t.config_name,
            fm.fold_id,
            fm.ic,
            fm.ic_std,
            fm.n_entities
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN fold_metrics fm ON p.prediction_hash = fm.prediction_hash
        WHERE t.label = ?
          AND p.split = 'validation'
          {family_clause}
          AND fm.ic IS NOT NULL
          {degenerate_prediction_sql("p.prediction_hash")}
    """
    df = _query(db, sql, tuple(params))
    if df.is_empty():
        raise ValueError(f"no fold metrics for {case_study} / {label}")

    leaders = (
        df.group_by(["family", "config_name"])
        .agg(pl.col("ic").mean().alias("avg_ic"))
        .sort("avg_ic", descending=True, nulls_last=True)
        .group_by("family")
        .first()
        .select("family", "config_name")
    )
    df = df.join(leaders, on=["family", "config_name"], how="inner")

    # 近似 |t| = |ic| / SE(ic)，其中 SE = ic_std / sqrt(n_entities)。若 fold
    # 缺少 ic_std 或 n_entities，则按不显著单元格处理。
    df = df.with_columns(
        t_approx=pl.when((pl.col("ic_std") > 0) & (pl.col("n_entities") > 0))
        .then(pl.col("ic").abs() / (pl.col("ic_std") / pl.col("n_entities").sqrt()))
        .otherwise(0.0)
    )

    pivot = df.pivot(values="ic", index="family", on="fold_id", aggregate_function="first")
    family_order = pivot["family"].to_list()
    fold_cols = [c for c in pivot.columns if c != "family"]
    fold_cols.sort(key=lambda c: int(c) if str(c).isdigit() else c)
    matrix = pivot.select(fold_cols).to_numpy()

    sig_pivot = df.pivot(
        values="t_approx", index="family", on="fold_id", aggregate_function="first"
    ).select(fold_cols)
    t_matrix = sig_pivot.to_numpy()
    with np.errstate(invalid="ignore"):
        p_matrix = 2.0 * (1.0 - _phi(np.abs(t_matrix)))
    significant = p_matrix <= significance_threshold

    fig, ax = plt.subplots(
        figsize=(max(6.0, 0.5 * len(fold_cols) + 2.0), 0.5 * len(family_order) + 1.5),
        constrained_layout=True,
    )
    vmax = float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 0.05
    cmap = plt.get_cmap("RdBu_r")
    for i, fam in enumerate(family_order):
        for j, fold in enumerate(fold_cols):
            value = matrix[i, j]
            sig = significant[i, j] if significant.shape == matrix.shape else False
            if value is None or np.isnan(value):
                continue
            color = cmap(0.5 + 0.5 * (value / vmax) if vmax > 0 else 0.5)
            if not sig:
                color = (0.85, 0.85, 0.85, 1.0)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white"))
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )

    ax.set_xlim(0, len(fold_cols))
    ax.set_ylim(0, len(family_order))
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(fold_cols)) + 0.5)
    ax.set_xticklabels([str(c) for c in fold_cols])
    ax.set_yticks(np.arange(len(family_order)) + 0.5)
    ax.set_yticklabels(family_order)
    ax.set_xlabel("Fold")
    if title:
        ax.set_title(title)
    return fig


def _phi(x: np.ndarray) -> np.ndarray:
    """计算标准正态分布 CDF；保持为私有函数以避免依赖 SciPy。"""
    # Abramowitz & Stegun 26.2.17 的 erf 近似，最大绝对误差为 1.5e-7
    a1, a2, a3, a4, a5, p = (
        0.254829592,
        -0.284496736,
        1.421413741,
        -1.453152027,
        1.061405429,
        0.3275911,
    )
    sign = np.where(x < 0, -1.0, 1.0)
    ax = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + p * ax)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-ax * ax)
    return 0.5 * (1.0 + sign * y)


# ---------------------------------------------------------------------------
# 坐标轴叠加层
# ---------------------------------------------------------------------------


def regime_coverage_strip(
    ax: Axes,
    fold_dates: list[tuple[str, str]],
    regime_lookup: dict[str, str],
    *,
    palette: dict[str, str] | None = None,
    strip_height_frac: float = 0.06,
) -> None:
    """在已有 fold IC 分布图下方绘制按市场状态着色的条带。

    本函数原位修改 ``ax``，在现有绘图区下方增加一条细横带，并按各 fold 所属
    市场状态着色。

    参数
    ----------
    ax : matplotlib Axes
        已有的 fold IC 坐标轴，例如 fold IC 箱线图或条带图。
    fold_dates : list of (start_iso, end_iso)
        每个 fold 一项，顺序与 x 轴一致。
    regime_lookup : dict[str, str]
        将 fold 键（如 ``"2020-Q1"`` 或 fold 起始日期）映射到市场状态标签。
    palette : dict[str, str], optional
        将市场状态标签映射到颜色；默认使用分类色板。
    """
    n_folds = len(fold_dates)
    if n_folds == 0:
        return

    palette = palette or {
        "calm": COLORS.get("blue", "#1f77b4"),
        "stress": COLORS.get("red", "#d62728"),
        "drift": COLORS.get("orange", "#ff7f0e"),
        "structural_break": COLORS.get("purple", "#9467bd"),
    }

    y0, y1 = ax.get_ylim()
    span = y1 - y0
    strip_top = y0
    strip_bot = y0 - strip_height_frac * span

    for i, (start, end) in enumerate(fold_dates):
        regime = regime_lookup.get(start, regime_lookup.get(end, "calm"))
        color = palette.get(regime, "#cccccc")
        ax.add_patch(
            plt.Rectangle(
                (i + 0.5, strip_bot),
                1.0,
                strip_top - strip_bot,
                facecolor=color,
                edgecolor="white",
                linewidth=0.5,
                clip_on=False,
            )
        )

    ax.set_ylim(strip_bot - 0.02 * span, y1)


# ---------------------------------------------------------------------------
# 分类任务支持（Phase C）
# ---------------------------------------------------------------------------


def classification_triple(
    case_study: str,
    classification_label: str,
    regression_label: str,
    *,
    families: list[str] | None = None,
    n_boot: int = 2000,
    block_length: int | None = None,
) -> pl.DataFrame:
    """汇总各模型族 rank-1 配置的 AUC、accuracy 与连续目标 IC 及其 CI。

    加载各模型族在 ``classification_label`` 上的 rank-1 预测集，从
    ``prediction_metrics`` 读取 AUC 与 accuracy，并在匹配的连续标签上计算
    预测分数相对于连续收益的 IC。

    返回字段：
        family, config_name, classification_label, regression_label,
        auc, auc_ci_lo, auc_ci_hi,
        accuracy, accuracy_ci_lo, accuracy_ci_hi,
        ic_continuous, ic_ci_lo, ic_ci_hi

    状态：占位接口，AUC/accuracy 的 block-bootstrap CI 尚未接入。
    计划在 Phase C 开始时用于 us_firm、sp500_eo 与 crypto。
    """
    raise NotImplementedError(
        "classification_triple is a Phase-C helper; implementation is queued for the "
        "us_firm / sp500_eo / crypto_perps walkthrough."
    )


def cross_task_matrix(
    case_study: str,
    regression_label: str,
    classification_label: str,
    *,
    families: list[str] | None = None,
) -> pl.DataFrame:
    """构建 {回归模型，分类模型} × {连续目标 IC，二元目标 AUC} 矩阵。

    该表用于检验两个经验问题：回归模型是否也具有分类能力，以及分类模型的连续
    分数是否与连续收益相关。

    覆盖限制：仅适用于同时在两类标签上完成训练的模型族。已确认 ``linear`` 与
    ``gbm`` 有相应覆盖；``latent_factors`` 只有 ``us_firm_characteristics``
    的一次分类运行；所有案例中的 ``deep_learning`` 均无分类运行。

    返回字段：
        family, config_name,
        ic_from_regression_model,   ic_reg_ci_lo,   ic_reg_ci_hi,
        ic_from_classification_model, ic_cls_ci_lo, ic_cls_ci_hi,
        auc_from_regression_model,  auc_reg_ci_lo, auc_reg_ci_hi,
        auc_from_classification_model, auc_cls_ci_lo, auc_cls_ci_hi

    状态：占位接口，计划在 Phase C 实现。
    """
    raise NotImplementedError(
        "cross_task_matrix is a Phase-C helper; implementation is queued for the "
        "us_firm / sp500_eo / crypto_perps walkthrough."
    )


# ---------------------------------------------------------------------------
# Conformal coverage 诊断（spine v2 第 7 节）
# ---------------------------------------------------------------------------


def conformal_coverage_diagnostic(
    case_study: str,
    label: str | None = None,
    *,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    families: list[str] | None = None,
) -> pl.DataFrame:
    """计算各模型族在不同名义置信水平下的 inductive split-conformal 覆盖率。

    对各模型族按 ``ic_mean_daily`` 选出的 rank-1 validation 配置，加载 OOF 预测，
    使用 **fold 0** 作为校准集估计对称绝对残差分位数，再在其余 fold 上计算各名义
    置信水平的经验覆盖率。区间宽度以真实值标准差的倍数报告，使不同收益尺度的
    模型族可以比较。

    返回字段：
        family, config_name, nominal_level,
        empirical_coverage, mean_interval_width_frac_std, n_test
    """
    label = label or PRIMARY_LABELS[case_study]
    db = _registry_path(case_study)
    if not db.exists():
        return pl.DataFrame()

    family_clause = ""
    params: list = [label]
    if families:
        placeholders = ",".join("?" * len(families))
        family_clause = f"AND t.family IN ({placeholders})"
        params.extend(families)

    sql = f"""
        SELECT
            t.family,
            t.config_name,
            p.prediction_hash,
            pm.ic_mean_daily
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE t.label = ?
          AND p.split = 'validation'
          AND pm.ic_mean_daily IS NOT NULL
          {family_clause}
    """
    rows = _query(db, sql, tuple(params))
    if rows.is_empty():
        return pl.DataFrame()

    leaders = (
        rows.sort("ic_mean_daily", descending=True, nulls_last=True).group_by("family").first()
    )

    pred_dir = db.parent / "predictions"
    out_rows: list[dict] = []
    for fam, cfg, p_hash in zip(
        leaders["family"].to_list(),
        leaders["config_name"].to_list(),
        leaders["prediction_hash"].to_list(),
    ):
        pq = pred_dir / p_hash / "predictions.parquet"
        if not pq.exists():
            continue
        df = pl.read_parquet(pq)
        ren = {}
        if "actual" in df.columns and "y_true" not in df.columns:
            ren["actual"] = "y_true"
        if "prediction" in df.columns and "y_score" not in df.columns:
            ren["prediction"] = "y_score"
        if "fold" in df.columns and "fold_id" not in df.columns:
            ren["fold"] = "fold_id"
        if ren:
            df = df.rename(ren)
        if "y_true" not in df.columns or "y_score" not in df.columns:
            continue
        df = df.drop_nulls(["y_true", "y_score"])
        if df.height == 0 or "fold_id" not in df.columns:
            continue

        df = df.with_columns((pl.col("y_true") - pl.col("y_score")).abs().alias("abs_resid"))
        scale = float(df["y_true"].std() or 0.0)
        if not np.isfinite(scale) or scale == 0:
            continue

        fold_ids = sorted(df["fold_id"].unique().to_list())
        if len(fold_ids) < 2:
            continue

        cal = df.filter(pl.col("fold_id") == fold_ids[0])
        tst = df.filter(pl.col("fold_id").is_in(fold_ids[1:]))
        if cal.height < 30 or tst.height < 30:
            continue

        cal_res = cal["abs_resid"].to_numpy()
        tst_res = tst["abs_resid"].to_numpy()
        n_cal = len(cal_res)
        for level in levels:
            alpha = 1.0 - level
            q_level = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
            q_hat = float(np.quantile(cal_res, q_level))
            cov = float((tst_res <= q_hat).mean())
            width_std = (2.0 * q_hat) / scale
            out_rows.append(
                {
                    "family": fam,
                    "config_name": cfg,
                    "nominal_level": float(level),
                    "empirical_coverage": cov,
                    "mean_interval_width_frac_std": float(width_std),
                    "n_test": int(len(tst_res)),
                }
            )

    if not out_rows:
        return pl.DataFrame()
    return pl.DataFrame(out_rows).sort(["family", "nominal_level"])


__all__ = [
    "holdout_decay_table",
    "selection_adjusted_leader_table",
    "headline_forest_plot",
    "fold_heatmap_with_ci",
    "regime_coverage_strip",
    "classification_triple",
    "cross_task_matrix",
    "conformal_coverage_diagnostic",
]
