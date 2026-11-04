"""供 model_analysis 笔记本共用的可视化辅助函数。

每个函数绘制一张图，并可选打印汇总统计量。所有函数都接收预先计算的数据（由 model_analysis.py
中的辅助函数生成），并输出 matplotlib 图表。笔记本负责提供叙述背景；本模块负责绘制图表。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

from case_studies.utils.notebook_contracts import defined_ic
from utils.style import (
    COLOR_CYCLER,
    COLORS,
    MARKER_CYCLER,
    add_message_title,
    ml4t_diverging,
    ml4t_palette,
    show_with_alt,
)

ML4T_DIVERGING_CMAP = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
ML4T_SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "ml4t_sequential", list(reversed(ml4t_palette(5)))
)

# 每个模型家族使用固定的 ML4T 品牌色：色相彼此区分，在色带和白底上均清晰可辨，并且在所有模型分析
# 图表中保持一致，使读者在箱线图、单调性图和森林图中都能将同一家族识别为相同颜色。
# 字典以不带前缀的家族名为键；例如 model_labels 中的 "gbm/leaves_31_mse" 会按 "/" 拆分。
# 未知标签则回退到分类颜色循环器。
FAMILY_COLORS = {
    "linear": COLORS["blue"],  # 藏青
    "gbm": COLORS["amber"],  # 金色
    "tabular_dl": COLORS["copper"],  # 铜色
    "deep_learning": COLORS["positive"],  # 绿色
    "latent_factors": COLORS["negative"],  # 红色
    "causal": COLORS["neutral"],  # 石板灰
    "causal_dml": COLORS["neutral"],
    "benchmark": COLORS["slate"],
}


def _span(values, fmt: str = "{:+.3f}") -> str:
    """描述图表实际绘制的有限值范围。

    此处的替代文本根据绘图数据计算，而不是手动撰写，因此不会与图表内容脱节，也不会描述一张
    实际没有展示的图。
    """
    arr = np.asarray(list(values), dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "no finite values"
    if arr.size == 1:
        return fmt.format(float(arr[0]))
    return f"{fmt.format(float(arr.min()))} to {fmt.format(float(arr.max()))}"


def _family_color(label: str, i: int = 0) -> str:
    """返回模型家族的品牌色；若无对应颜色，则回退到分类颜色循环器。"""
    return FAMILY_COLORS.get(label.split("/")[0], COLOR_CYCLER[i % len(COLOR_CYCLER)])


def _sorted_fold_columns(columns: list[str]) -> list[str]:
    """按数值顺序返回透视后的折列。"""
    return sorted(columns, key=lambda column: int(column))


# ---------------------------------------------------------------------------
# 图 1：交叉验证时间线
# ---------------------------------------------------------------------------


def plot_cv_timeline(
    fold_ranges: pl.DataFrame,
    n_splits: int,
    holdout_start: str | None = None,
    date_col: str = "timestamp",
    title: str = "Walk-forward validation preserves the holdout boundary",
) -> None:
    """用水平条形图绘制滚动前向各折的验证窗口。"""
    if fold_ranges.height == 0:
        return

    fig, ax = plt.subplots(figsize=(12, max(4, n_splits * 0.6)), layout="tight")

    for row in fold_ranges.iter_rows(named=True):
        fold = row["fold_id"]
        vs = row["val_start"]
        ve = row["val_end"]
        ax.barh(
            fold,
            (ve - vs).days,
            left=vs,
            height=0.6,
            color=COLORS.get("amber", "#F59E0B"),
            alpha=0.8,
            label="Validation" if fold == 0 else "",
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Fold")
    ax.set_yticks(range(n_splits))
    ax.set_yticklabels([f"Fold {i}" for i in range(n_splits)])
    ax.invert_yaxis()
    add_message_title(ax, title)

    if holdout_start:
        import pandas as pd

        ax.axvline(
            pd.Timestamp(holdout_start),
            color="gray",
            linestyle="--",
            linewidth=1,
            label="Holdout start",
        )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        dict(zip(labels, handles, strict=False)).values(),
        dict(zip(labels, handles, strict=False)).keys(),
        loc="lower right",
    )
    fig.tight_layout()
    starts = fold_ranges["val_start"].to_list()
    ends = fold_ranges["val_end"].to_list()
    alt = (
        f"Horizontal bar chart of {n_splits} walk-forward validation windows, one bar per fold, "
        f"covering {min(starts)} to {max(ends)}."
    )
    if holdout_start:
        alt += f" A dashed vertical line marks the holdout start at {holdout_start}."
    show_with_alt(fig, alt)


# ---------------------------------------------------------------------------
# 图 2：按折和模型展示的性能热力图
# ---------------------------------------------------------------------------


def plot_fold_heatmap(
    fold_ic: pl.DataFrame,
    title: str = "Validation performance varies across folds",
) -> tuple[list[str], list[str], np.ndarray]:
    """绘制折 × 模型 IC 热力图，并标注均值。

    返回 (model_labels, fold_cols, matrix)，供下游使用。
    """
    if fold_ic.height == 0:
        return [], [], np.array([])

    pivot = fold_ic.pivot(on="fold_id", index="model_label", values="ic_mean")
    model_labels = pivot["model_label"].to_list()
    fold_cols = _sorted_fold_columns([c for c in pivot.columns if c != "model_label"])
    matrix = pivot.select(fold_cols).to_numpy()
    row_means = np.nanmean(matrix, axis=1)

    n_models = len(model_labels)
    n_folds = len(fold_cols)

    fig, ax = plt.subplots(figsize=(max(8, n_folds * 1.2), max(4, n_models * 0.8)))

    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)), 0.01)
    im = ax.imshow(matrix, cmap=ML4T_DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(n_models):
        for j in range(n_folds):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color=color)

    ax.set_xticks(range(n_folds))
    ax.set_xticklabels([f"Fold {c}" for c in fold_cols], rotation=45, ha="right")
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(model_labels)
    add_message_title(ax, title)

    for i, mean in enumerate(row_means):
        ax.text(
            n_folds + 0.3,
            i,
            f"{mean:+.3f}",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.text(n_folds + 0.3, -0.7, "Mean", ha="left", va="center", fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, label="IC", shrink=0.8)
    show_with_alt(
        fig,
        f"Heatmap of information coefficient for {n_models} models down the rows and "
        f"{n_folds} validation folds across the columns, each cell annotated with its value. "
        f"Cell values span {_span(matrix)}; the per-model means printed at the right span "
        f"{_span(row_means)}.",
    )

    return model_labels, fold_cols, matrix


# ---------------------------------------------------------------------------
# 图 3：折级性能分布箱线图
# ---------------------------------------------------------------------------


def plot_fold_boxplot(
    fold_ic: pl.DataFrame,
    title: str = "Fold dispersion limits confidence in family rankings",
) -> None:
    """绘制箱线图，并叠加按抖动位置显示的各模型家族折级 IC 散点。"""
    if fold_ic.height == 0:
        return

    families = fold_ic["model_label"].unique().sort().to_list()
    n_families = len(families)

    fig, ax = plt.subplots(figsize=(max(8, n_families * 1.5), 5), layout="tight")

    bp_data = []
    for fam in families:
        vals = fold_ic.filter(pl.col("model_label") == fam)["ic_mean"].to_numpy()
        bp_data.append(vals)

    bp = ax.boxplot(
        bp_data,
        positions=list(range(n_families)),
        widths=0.5,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black"),
    )

    palette = [_family_color(fam, i) for i, fam in enumerate(families)]
    for patch, color in zip(bp["boxes"], palette, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    rng = np.random.default_rng(42)
    for i, (fam, vals) in enumerate(zip(families, bp_data, strict=False)):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(
            np.full_like(vals, i) + jitter,
            vals,
            color=palette[i % len(palette)],
            alpha=0.7,
            s=30,
            zorder=5,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(list(range(n_families)))
    ax.set_xticklabels([l.split("/")[0] for l in families], rotation=30, ha="right")
    ax.set_ylabel("Mean IC per Fold")
    add_message_title(ax, title)
    fig.tight_layout()
    n_folds = fold_ic["fold_id"].n_unique()
    show_with_alt(
        fig,
        f"Box plot of mean IC per fold for {n_families} model families, with each fold's value "
        f"overlaid as a jittered point and the mean marked by a diamond. Across "
        f"{n_folds} folds the plotted values span {_span(np.concatenate(bp_data))}, "
        f"against a dashed line at zero.",
    )


# ---------------------------------------------------------------------------
# 图 4：预测分桶单调性
# ---------------------------------------------------------------------------


def plot_bucket_monotonicity(
    bucket_results: dict[str, pl.DataFrame],
    n_buckets: int,
    unconditional_mean: float | None = None,
    label_name: str = "Forward Return",
    cost_range: list[int] | None = None,
    title: str = "Higher scores do not guarantee monotonic realized returns",
) -> None:
    """绘制各模型家族在不同预测分桶上的平均收益。"""
    if not bucket_results:
        return

    fig, ax = plt.subplots(figsize=(10, 6), layout="tight")

    for i, (label, buckets) in enumerate(bucket_results.items()):
        color = _family_color(label, i)
        marker = MARKER_CYCLER[i % len(MARKER_CYCLER)]
        x = buckets["bucket"].to_numpy()
        y = buckets["mean_return"].to_numpy()
        ax.plot(x, y, marker=marker, label=label, color=color, linewidth=2)

    if unconditional_mean is not None:
        ax.axhline(
            unconditional_mean,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            label=f"Unconditional mean ({unconditional_mean:.4f})",
        )

    ax.set_xlabel(f"Prediction Bucket (1 = lowest, {n_buckets} = highest)")
    ax.set_ylabel(f"Mean Realized {label_name}")
    add_message_title(ax, title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    plotted = np.concatenate([b["mean_return"].to_numpy() for b in bucket_results.values()])
    alt = (
        f"Line chart of mean realized {label_name.lower()} against prediction bucket, one line per "
        f"model family, for {len(bucket_results)} families over {n_buckets} buckets ordered lowest "
        f"to highest score. Plotted means span {_span(plotted, '{:+.4f}')}."
    )
    if unconditional_mean is not None:
        alt += f" A dashed line marks the unconditional mean at {unconditional_mean:+.4f}."
    show_with_alt(fig, alt)

    # 成本背景
    if cost_range:
        print(
            f"\nTop-bottom bucket spread vs trading costs ({cost_range[0]}–{cost_range[1]} bps per leg):"
        )
        for label, buckets in bucket_results.items():
            top = buckets.filter(pl.col("bucket") == n_buckets)["mean_return"][0]
            bottom = buckets.filter(pl.col("bucket") == 1)["mean_return"][0]
            spread = top - bottom
            spread_bps = spread * 10000
            cost_ratio_low = spread_bps / (2 * cost_range[0])
            cost_ratio_high = spread_bps / (2 * cost_range[1])
            print(
                f"  {label:20s}  spread={spread_bps:+.0f} bps  "
                f"edge/cost={cost_ratio_low:.1f}–{cost_ratio_high:.1f}x"
            )


# ---------------------------------------------------------------------------
# 图 5：预测相关性热力图
# ---------------------------------------------------------------------------


def plot_correlation_matrix(
    corr_matrix: np.ndarray,
    labels: list[str],
    title: str = "Model rankings share limited common signal",
) -> None:
    """绘制预测两两相关性的热力图。"""
    if corr_matrix.size == 0 or len(labels) < 2:
        return

    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, n * 1.2), max(5, n)))

    im = ax.imshow(corr_matrix, cmap=ML4T_SEQUENTIAL_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            val = corr_matrix[i, j]
            color = "white" if val > 0.7 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

    short_labels = [l.split("/")[0] for l in labels]
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_labels)
    add_message_title(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    off_diag = corr_matrix[np.triu_indices(n, k=1)]
    show_with_alt(
        fig,
        f"Heatmap of pairwise prediction correlation between {n} models, symmetric about the "
        f"diagonal and annotated with each value. The {off_diag.size} distinct off-diagonal "
        f"correlations span {_span(off_diag, '{:.2f}')} and average "
        f"{float(np.nanmean(off_diag)):.2f}.",
    )

    print(f"\nAverage pairwise correlation: {off_diag.mean():.2f}")
    print(f"Range: {off_diag.min():.2f} to {off_diag.max():.2f}")


# ---------------------------------------------------------------------------
# 图 6：学习曲线
# ---------------------------------------------------------------------------


def plot_learning_curves(
    cp_data: pl.DataFrame,
    cp_families: list[str],
    titles: dict[str, str] | None = None,
) -> None:
    """绘制每个模型家族中各配置的 IC 随检查点变化曲线。"""
    if not cp_families or cp_data.height == 0:
        return

    n_panels = len(cp_families)
    plotted_ic: list[np.ndarray] = []
    n_configs = 0
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), squeeze=False, layout="tight")

    for idx, family in enumerate(sorted(cp_families)):
        ax = axes[idx, 0]
        fam_data = cp_data.filter(pl.col("family") == family)

        for config in sorted(fam_data["config_name"].unique().to_list()):
            cfg_data = fam_data.filter(pl.col("config_name") == config).sort("checkpoint_value")
            x = cfg_data["checkpoint_value"].to_numpy()
            y = cfg_data["ic_mean_daily"].to_numpy()

            ax.plot(x, y, marker=".", label=config, linewidth=1.5)
            plotted_ic.append(y)
            n_configs += 1

            if "ic_std" in cfg_data.columns:
                y_std = cfg_data["ic_std"].to_numpy()
                valid = ~np.isnan(y_std)
                if valid.any():
                    ax.fill_between(x[valid], (y - y_std)[valid], (y + y_std)[valid], alpha=0.15)

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_xlabel("Checkpoint (epoch / trees)")
        ax.set_ylabel("Mean IC (across folds)")
        title = titles.get(family) if titles else None
        add_message_title(ax, title or f"{family} performance changes across checkpoints")
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    show_with_alt(
        fig,
        f"{n_panels} stacked line charts, one per model family "
        f"({', '.join(sorted(cp_families))}), plotting mean IC across folds against the training "
        f"checkpoint for {n_configs} configurations in total, each against a dashed line at zero. "
        f"Plotted IC spans "
        f"{_span(np.concatenate(plotted_ic) if plotted_ic else np.array([]))}.",
    )


# ---------------------------------------------------------------------------
# 图 7：特征重要性稳定性热力图
# ---------------------------------------------------------------------------


def plot_feature_importance_heatmap(
    importance_df: pl.DataFrame,
    top_n: int = 15,
    title: str = "A small feature set remains important across folds",
) -> None:
    """以热力图展示各折间的归一化特征重要性。"""
    if importance_df is None or importance_df.height == 0:
        return

    pivot = (
        importance_df.group_by(["feature", "fold_id"])
        .agg(pl.col("importance_norm").mean())
        .pivot(on="fold_id", index="feature", values="importance_norm")
    )

    fold_cols = _sorted_fold_columns([c for c in pivot.columns if c != "feature"])
    features = pivot["feature"].to_list()
    imp_matrix = pivot.select(fold_cols).to_numpy()
    mean_imp = np.nanmean(imp_matrix, axis=1)
    sort_idx = np.argsort(mean_imp)[::-1]

    n_show = min(top_n, len(features))
    features_sorted = [features[i] for i in sort_idx[:n_show]]
    matrix_sorted = imp_matrix[sort_idx[:n_show]]

    fig, ax = plt.subplots(figsize=(max(8, len(fold_cols)), max(6, n_show * 0.4)))

    im = ax.imshow(matrix_sorted, cmap=ML4T_SEQUENTIAL_CMAP, aspect="auto", vmin=0, vmax=1)
    for i in range(n_show):
        for j in range(len(fold_cols)):
            val = matrix_sorted[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    ax.set_xticks(range(len(fold_cols)))
    ax.set_xticklabels([f"Fold {c}" for c in fold_cols], rotation=45, ha="right")
    ax.set_yticks(range(n_show))
    ax.set_yticklabels(features_sorted)
    add_message_title(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    show_with_alt(
        fig,
        f"Heatmap of normalized feature importance for the {n_show} features with the highest mean "
        f"importance, down the rows, across {len(fold_cols)} folds along the columns, each cell "
        f"annotated with its value. Plotted importances span {_span(matrix_sorted, '{:.2f}')}, on a "
        f"scale from 0 to 1.",
    )

    # 按绘制上方热力图所用的相同聚合方式汇总各折重复出现情况。
    #
    # `importance_df` 对每个 (config, fold, feature) 组合各有一行，因此一个折的前五条原始记录可能是
    # 五个配置都选中了同一特征。在 `nasdaq100_microstructure` 上测得：fold 0 的前五名全是
    # `time_since_open`。若直接计数，一项只在单个折中进入前五的特征就可能跨过“多数折”阈值：
    # 两折时阈值为 1.5，同一折中的两个配置就足以通过。
    #
    # 因此先将数据聚合为每个 (feature, fold) 一个值，再据此取得各折前五名，最后统计 DISTINCT FOLDS，
    # 而不是统计行数。同一注册表上，按行计数得到两个持续特征，按折计数得到三个——`rv_30m` 位于
    # 两折的前五名中，但原始行数统计没有识别出它。
    n_total_folds = importance_df["fold_id"].n_unique()
    per_fold = importance_df.group_by(["feature", "fold_id"]).agg(
        pl.col("importance_norm").mean().alias("importance_norm")
    )
    top5_per_fold = (
        per_fold.sort(["fold_id", "importance_norm"], descending=[False, True])
        .group_by("fold_id")
        .head(5)
    )
    recurrence = (
        top5_per_fold.group_by("feature")
        .agg(pl.col("fold_id").n_unique().alias("n_folds_top5"))
        .sort("n_folds_top5", descending=True)
    )
    persistent = recurrence.filter(pl.col("n_folds_top5") >= n_total_folds * 0.75)
    if persistent.height > 0:
        print(f"\nPersistent features (top-5 in ≥75% of folds): {persistent['feature'].to_list()}")


# ---------------------------------------------------------------------------
# 图 8：按市场状态分组的性能柱状图
# ---------------------------------------------------------------------------


def plot_regime_bars(
    regime_df: pl.DataFrame,
    title: str = "Model performance changes sign across volatility regimes",
) -> None:
    """按模型家族绘制各波动率状态的 IC 分组柱状图。"""
    if regime_df.height == 0:
        return

    regimes = sorted(regime_df["regime"].unique().to_list())
    families = sorted(regime_df["family"].unique().to_list())
    n_fam = len(families)

    fig, ax = plt.subplots(figsize=(max(8, n_fam * 2), 5), layout="tight")

    x = np.arange(n_fam)
    plotted_ic: list[float] = []
    width = 0.35
    colors_regime = {
        "low_vol": COLORS.get("blue", "#3B82F6"),
        "high_vol": COLORS.get("amber", "#F59E0B"),
    }

    has_hac = "ic_se_hac" in regime_df.columns
    for i, regime in enumerate(regimes):
        regime_data = regime_df.filter(pl.col("regime") == regime)
        ics, ses = [], []
        for fam in families:
            fam_data = regime_data.filter(pl.col("family") == fam)
            if fam_data.height > 0:
                # 若已运行日频不确定性回填，优先使用 HAC 标准误。
                # 仅当缺少 HAC 时，才回退到折标准差除以 sqrt(n)。
                if has_hac and fam_data["ic_se_hac"][0] is not None:
                    ic = (
                        fam_data.get_column("ic_mean_daily")[0]
                        if "ic_mean_daily" in fam_data.columns
                        else fam_data["ic_mean"][0]
                    )
                    se = fam_data["ic_se_hac"][0]
                else:
                    ic = fam_data["ic_mean"][0]
                    std = fam_data["ic_std"][0]
                    n = fam_data["n_periods"][0]
                    se = std / np.sqrt(max(n, 1))
                ics.append(ic)
                ses.append(se)
            else:
                ics.append(0)
                ses.append(0)

        plotted_ic.extend(ics)
        offset = (i - 0.5) * width
        bars = ax.bar(
            x + offset,
            ics,
            width,
            yerr=ses,
            label=regime.replace("_", " ").title(),
            color=colors_regime.get(regime, f"C{i}"),
            alpha=0.8,
            capsize=3,
        )

        for j, (bar, ic) in enumerate(zip(bars, ics, strict=False)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{ic:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=30, ha="right")
    ax.set_ylabel("Mean IC")
    add_message_title(ax, title)
    ax.legend()
    fig.tight_layout()
    show_with_alt(
        fig,
        f"Grouped bar chart of mean IC for {n_fam} model families along the x-axis, one bar per "
        f"volatility regime ({', '.join(r.replace('_', ' ') for r in regimes)}), with error bars "
        f"and a dashed line at zero. Plotted IC spans {_span(plotted_ic)}.",
    )


# ---------------------------------------------------------------------------
# HAC 置信区间排行榜和日频 IC 滚动图
# ---------------------------------------------------------------------------


def plot_hac_ci_leaderboard(
    metrics: pl.DataFrame,
    *,
    label_col: str = "config_name",
    family_col: str = "family",
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
    boot_lo_col: str = "ic_boot_lo",
    boot_hi_col: str = "ic_boot_hi",
    title: str = "Daily-pooled IC ± HAC 95% CI",
    top_n: int | None = 25,
) -> None:
    """以点图展示日频汇总 IC 排名，并标出 HAC 置信区间。

    每行代表一个模型配置；点表示日频 IC 点估计，粗线表示 HAC 95% 置信区间，若有 bootstrap 置信
    区间，则用较淡的外层线表示。HAC 置信区间有重叠的配置会以淡色阴影带聚在一起，方便读者查看
    哪些差距仍处于噪声范围内。
    """
    if metrics.height == 0 or ic_col not in metrics.columns:
        return

    df = metrics.sort(ic_col, descending=True, nulls_last=True)
    if top_n is not None and df.height > top_n:
        df = df.head(top_n)

    n = df.height
    fig, ax = plt.subplots(figsize=(8, max(3.5, n * 0.28)), layout="tight")

    family_order = list(dict.fromkeys(df[family_col].to_list()))
    palette = {
        f: COLORS.get(c, f"C{i}")
        for i, (f, c) in enumerate(
            zip(family_order, ("blue", "amber", "emerald", "violet", "rose", "teal"), strict=False)
        )
    }

    y = np.arange(n)[::-1]  # 从上到下按 IC 从高到低排列
    has_boot = boot_lo_col in df.columns and boot_hi_col in df.columns

    # 对无法区分的置信区间使用阴影带：标出相互重叠的置信区间。
    if {lo_col, hi_col}.issubset(df.columns):
        ic_vals = df[ic_col].to_numpy()
        lo_vals = df[lo_col].to_numpy()
        hi_vals = df[hi_col].to_numpy()
        running_lo = float("inf")
        band_start = None
        band_idx = 0
        for k in range(n):
            lo, hi = lo_vals[k], hi_vals[k]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            if band_start is None:
                band_start = k
                running_lo = lo
                continue
            if hi >= running_lo:
                running_lo = max(running_lo, lo)
            else:
                if k - band_start >= 2:
                    ax.axhspan(
                        y[k - 1] - 0.45,
                        y[band_start] + 0.45,
                        color=("0.92" if band_idx % 2 == 0 else "0.96"),
                        zorder=0,
                    )
                    band_idx += 1
                band_start = k
                running_lo = lo
        if band_start is not None and n - band_start >= 2:
            ax.axhspan(
                y[n - 1] - 0.45,
                y[band_start] + 0.45,
                color=("0.92" if band_idx % 2 == 0 else "0.96"),
                zorder=0,
            )

    for k in range(n):
        row = df.row(k, named=True)
        fam = row.get(family_col, "?")
        col = palette.get(fam, "0.4")
        ic = row.get(ic_col)
        lo = row.get(lo_col)
        hi = row.get(hi_col)
        if ic is None or not np.isfinite(ic):
            continue
        if has_boot:
            blo = row.get(boot_lo_col)
            bhi = row.get(boot_hi_col)
            if blo is not None and bhi is not None:
                ax.hlines(y[k], blo, bhi, color="0.7", linewidth=1.0, zorder=2)
        if lo is not None and hi is not None:
            ax.hlines(y[k], lo, hi, color=col, linewidth=2.5, zorder=3)
        ax.plot(ic, y[k], "o", color=col, markersize=5, zorder=4)

    ax.axvline(0, color="0.5", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r[family_col]} / {r[label_col]}" for r in df.iter_rows(named=True)],
        fontsize=7,
    )
    ax.set_xlabel("Daily-pooled IC")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    fig.tight_layout()
    ics = df[ic_col].to_numpy().astype(float)
    if {lo_col, hi_col}.issubset(df.columns):
        los = df[lo_col].to_numpy().astype(float)
        his = df[hi_col].to_numpy().astype(float)
        # 上方绘图循环会跳过点估计缺失或非有限的行，因此即使某行有有效区间但没有 `ic`，也不会被绘制。
        # 若在此处计入该行，报告描述的就会是图表上不存在的条形。
        finite = np.isfinite(los) & np.isfinite(his) & np.isfinite(ics)
        excludes_zero = int(np.sum(finite & ((los > 0) | (his < 0))))
        ci_clause = (
            f" {excludes_zero} of the {int(finite.sum())} intervals drawn exclude zero, "
            f"which a dashed vertical line marks."
        )
    else:
        ci_clause = " A dashed vertical line marks zero."
    show_with_alt(
        fig,
        f"Dot plot of {n} model configurations, one row each, ordered by daily-pooled IC with the "
        f"highest at the top. The dot is the point estimate and the bar is its HAC 95% confidence "
        f"interval"
        f"{', with a fainter bootstrap interval behind it' if has_boot else ''}. "
        f"Point estimates span {_span(ics, '{:+.4f}')}.{ci_clause}",
    )


def plot_label_horizon_forest(
    metrics: pl.DataFrame,
    *,
    families: list[str] | None = None,
    labels: list[str] | None = None,
    label_display: dict[str, str] | None = None,
    family_display: dict[str, str] | None = None,
    ic_col: str = "ic_mean_daily",
    lo_col: str = "ic_ci_lo",
    hi_col: str = "ic_ci_hi",
    family_col: str = "family",
    label_col: str = "label",
    title: str = "",
) -> None:
    """以小多图森林图展示每个 (family, label) 的 rank-1 IC ± HAC 95% 置信区间。

    每个子图对应一个标签/跨度；子图内各家族沿 y 轴的位置固定，顺序由调用方提供。没有运行记录的
    (family, label) 组合会在零点处画一段灰色的“no run”标记，使缺口可见。跨越零的置信区间使用
    柔和灰色；不跨越零的置信区间使用该家族在 :data:`utils.style.COLORS` 中的颜色。

    Parameters
    ----------
    metrics
        长格式数据帧，每个 rank-1 配置的 (family, label) 组合一行。必需列：
        ``family_col``、``label_col``、``ic_col``、``lo_col`` 和 ``hi_col``。
    families
        y 轴上的家族显示顺序。默认使用 ``metrics`` 中出现的唯一家族列表，并排序。
    labels
        子图中的标签显示顺序。默认使用 ``metrics`` 中出现的唯一标签列表，并排序。
    """
    if metrics is None or metrics.height == 0 or ic_col not in metrics.columns:
        return

    fams = list(families) if families else sorted(metrics[family_col].unique().to_list())
    lbls = list(labels) if labels else sorted(metrics[label_col].unique().to_list())
    n_lab = len(lbls)
    n_fam = len(fams)
    if n_lab == 0 or n_fam == 0:
        return

    family_palette = {f: _family_color(f) for f in fams}
    label_display = label_display or {}
    family_display = family_display or {}

    fig, axes = plt.subplots(
        1,
        n_lab,
        figsize=(3.2 * n_lab + 0.5, max(2.5, 0.45 * n_fam + 1.2)),
        sharey=True,
        constrained_layout=True,
    )
    if n_lab == 1:
        axes = [axes]

    y_pos = np.arange(n_fam)
    plotted_ic: list[float] = []
    n_drawn = 0
    n_excludes_zero = 0
    for ax, lbl in zip(axes, lbls):
        sub = metrics.filter(pl.col(label_col) == lbl)
        sub_map = {r[family_col]: r for r in sub.iter_rows(named=True)}
        for i, fam in enumerate(fams):
            row = sub_map.get(fam)
            if row is None or row.get(ic_col) is None or not np.isfinite(row.get(ic_col)):
                ax.text(
                    0.0,
                    y_pos[i],
                    "no run",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="0.55",
                    style="italic",
                )
                continue
            ic = float(row[ic_col])
            lo = row.get(lo_col)
            hi = row.get(hi_col)
            ci_valid = lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi)
            crosses_zero = bool(ci_valid and lo <= 0 <= hi)
            plotted_ic.append(ic)
            n_drawn += 1
            n_excludes_zero += int(ci_valid and not crosses_zero)
            color = (
                "#999999" if (not ci_valid or crosses_zero) else family_palette.get(fam, "#444444")
            )
            if ci_valid:
                ax.plot([lo, hi], [y_pos[i], y_pos[i]], color=color, linewidth=2.0, alpha=0.85)
            ax.plot(ic, y_pos[i], marker="o", color=color, markersize=6, zorder=3)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(label_display.get(lbl, lbl), fontsize=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [family_display.get(f, f) for f in fams],
        fontsize=9,
    )
    axes[0].invert_yaxis()
    fig.supxlabel("Information Coefficient (daily-pooled, 95% HAC CI)", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    show_with_alt(
        fig,
        f"Forest plot in {n_lab} side-by-side panels, one per label "
        f"({', '.join(label_display.get(l, l) for l in lbls)}), each showing daily-pooled IC with "
        f"its 95% HAC confidence interval for {n_fam} model families on a shared y-axis. "
        f"{n_drawn} of the {n_lab * n_fam} family-label pairs have a run, the rest marked "
        f"'no run'; {n_excludes_zero} of the drawn intervals exclude zero and are shown in the "
        f"family colour, the remainder in grey. Point estimates span "
        f"{_span(plotted_ic, '{:+.4f}')}.",
    )


def plot_rolling_daily_ic(
    daily_metrics: pl.DataFrame,
    *,
    window: int = 63,
    label: str = "",
) -> None:
    """绘制日频 IC 滚动均值，并用淡色阴影带表示日频噪声。

    输入数据帧应包含列 ``[fold_id, date, ic, n_obs]``（由回填流程写出的
    `daily_metrics.parquet`）。先按 ``date`` 排序，再跨折计算滚动均值。
    """
    if daily_metrics is None or daily_metrics.height == 0 or "ic" not in daily_metrics.columns:
        return

    df = defined_ic(daily_metrics).sort("date")
    if df.height == 0:
        # 上方的保护检查输入；`defined_ic` 会删除未定义日期，也可能将所有日期都删掉。对空日期数组做
        # 归约会报错，因此在这里返回，以保持此前替代文本版本绘制空图时的行为。
        return
    if df.height < window:
        window = max(5, df.height // 4)

    dates = df["date"].to_numpy()
    ic = df["ic"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 3.2), layout="tight")
    ax.plot(dates, ic, color="0.7", linewidth=0.4, alpha=0.6, label="Daily IC")
    if window > 1 and df.height >= window:
        roll_mean = (
            df.with_columns(pl.col("ic").rolling_mean(window).alias("__roll"))
            .get_column("__roll")
            .to_numpy()
        )
        ax.plot(
            dates,
            roll_mean,
            color=COLORS.get("blue", "#3B82F6"),
            linewidth=1.6,
            label=f"Rolling mean ({window}d)",
        )

    ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cross-sectional IC")
    ax.set_title(f"Daily IC time series{(' - ' + label) if label else ''}")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    alt = (
        f"Line chart of daily cross-sectional IC over {df.height} days from {dates.min()} to "
        f"{dates.max()}, against a dashed line at zero. Daily values span {_span(ic)}"
    )
    if window > 1 and df.height >= window:
        alt += f", and a {window}-day rolling mean drawn over them spans {_span(roll_mean)}"
    show_with_alt(fig, alt + ".")
