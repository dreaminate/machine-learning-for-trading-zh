# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="case-study-insights-gradient-boosting"></a>
#
# # 案例研究洞察：梯度提升
#
# **Docker 镜像**：`ml4t`
#
# **目的**：汇总各案例研究中的 LightGBM 结果，并与线性基线（第 11 章）及表格深度学习变体（TabM）进行比较。
# 每个案例研究的深入分析见 `case_studies/{cs}/13_model_analysis.py`；本 notebook 则横向比较全部九个案例研究。
#
# **学习目标**
#
# - 对每个案例研究，查看主标签上 IC 最高的 GBM 配置的日均 Spearman IC 及其 HAC 区间
# - 比较 GBM 的设计选择——损失函数、树深度和最优迭代次数——并找出取得最高 IC 的运行配置
# - 在已完成留出集重训的案例中，检查各折 IC 分布以及从验证集到留出集的衰减
# - 按标签分面比较覆盖完整的 GBM 与线性模型的日 IC 点估计；不要把各折汇总值当作不确定性估计
# - 按标签（预测期限视角）扩展比较，并考察分类与回归指标的对称关系
# - 检查相对于线性基线的特征重要性排名变化、各折排名稳定性，以及 TabM、GBM 与线性模型的三方比较
#
# **书中对应内容**：第 12.6 节“案例研究洞察”。
#
# **预备条件**：每个案例研究的 `07_gbm.py` 流程已将 GBM 结果写入 `run_log/registry.db`。若存在 `tabular_dl.py`，其中还会加入 TabM 记录。教学 notebook NB01–NB11 介绍了相关技术。

# %%
"""案例研究洞察：汇总各案例研究的梯度提升注册表结果。

以下每项比较都只对覆盖相同折数、相同天数的配置进行排名。
"""

import sqlite3
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ml4t.diagnostic 会通过 dlopen 加载 cudart；先加载 torch，可使其捆绑的 CUDA
# runtime 优先使用。与 case_studies/utils/model_analysis.py 中的优先级处理方式相同。
import torch  # noqa: F401
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import rankdata
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score

from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    PRIMARY_LABELS,
    SHORT_NAMES,
)
from case_studies.utils.insight_chapter import (
    SYMMETRY_TABLE_SCHEMA,
    collect_fold_ic_per_cs,
    collect_gbm_checkpoint_trajectories,
    collect_grid_per_cs,
    collect_multi_label_per_cs,
    collect_rank1_per_cs,
    discover_symmetry_pairs,
    load_gbm_feature_importance,
    parse_gbm_config,
    plot_cross_cs_forest,
)
from case_studies.utils.model_analysis import (
    load_metrics_from_registry,
    load_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_with_alt

# LightGBM 在数组和 eval_set 上拟合时会记录合成特征名，之后 sklearn 对没有可供比较的特征名的数组每次执行 predict 都会发出警告。这里只屏蔽这一条消息，而非整个警告类别：拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

# %% tags=["parameters"]
FAMILY = "gbm"
BASELINE_FAMILY = "linear"
SEED = 42


# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-scope-and-coverage"></a>
#
# ## 1. 范围与覆盖情况
#
# GBM 网格包含四种树深度配置（7 / 15 / 31 / 63 个叶节点）与三种回归损失函数（MSE / MAE / Huber），每种配置在 10 个提升检查点上评估。方向标签还加入了二元逻辑回归变体。主要指标是主标签的日均横截面 Spearman IC 及其 HAC 置信区间（`prediction_metrics.ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi`、`ic_t_hac`）。线性模型（第 11 章）和 TabM（`tabular_dl`）作为基线一并载入。

# %%
coverage_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    gbm = load_metrics_from_registry(cs, families=[FAMILY])
    tabm = load_metrics_from_registry(cs, families=["tabular_dl"])
    lin = load_metrics_from_registry(cs, families=[BASELINE_FAMILY])
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[cs],
            "primary_label": primary,
            "gbm_labels": gbm["label"].n_unique() if not gbm.is_empty() else 0,
            "gbm_configs_primary": (
                gbm.filter(pl.col("label") == primary)["config_name"].n_unique()
                if not gbm.is_empty()
                else 0
            ),
            "tabm_configs": tabm["config_name"].n_unique() if not tabm.is_empty() else 0,
            "linear_present": not lin.is_empty(),
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
print("GBM / TabM / Linear coverage per case study (primary label and labels trained):")
coverage_df

# %% [markdown]
# <a id="2-cross-cs-forest-of-highest-ic-gbm-configurations"></a>
#
# ## 2. 各案例研究中 IC 最高的 GBM 配置森林图
#
# 对每个案例研究，绘制主标签上日均 IC 最高的 GBM 配置及其 HAC 区间。实心标记表示 $|t_{HAC}| > 2$（置信区间不含零）；空心标记表示置信区间与零重叠。

# %%
gbm_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
)
print(
    "Highest-IC GBM configuration per case study (primary label, average daily IC ± HAC 95 % CI):"
)
gbm_rank1.select(
    "short_name",
    "label",
    "config_name",
    pl.col("checkpoint_value").cast(pl.Int64).alias("trees"),
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
    pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
)

# %%
fig, forest_ax = plot_cross_cs_forest(
    gbm_rank1,
    family=FAMILY,
    title="Highest-IC GBM per case study, with HAC intervals",
)
forest_ax.set_xlabel("Average daily IC (HAC 95 % CI)")
show_with_alt(
    fig,
    "Forest plot of average daily IC with a HAC interval, one row per case study on its "
    "primary label, against a vertical line at zero. A filled marker is an interval that "
    "excludes zero and an open one an interval that does not.",
)

# %% [markdown]
# 下一个单元格根据所选记录得出跨案例研究结论；其中提及的案例研究和数值都由刚才的计算产生。

# %%
clear_zero = gbm_rank1.filter((pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))[
    "short_name"
].to_list()
overlap_zero = gbm_rank1.filter((pl.col("ic_ci_lo") <= 0) & (pl.col("ic_ci_hi") >= 0))[
    "short_name"
].to_list()
display(
    Markdown(
        "**Computed reading.** "
        f"The GBM HAC interval excludes zero for {len(clear_zero)} of "
        f"{gbm_rank1.height} case studies ({', '.join(clear_zero) or 'none'}). "
        f"It overlaps zero for {', '.join(overlap_zero) or 'none'}."
    )
)

# %% [markdown]
# <a id="3-within-family-comparison"></a>
#
# ## 3. 同一模型家族内的比较
#
# 在主标签上，各项设计选择会使 IC 改变多少？以下三个小节依照结构化网格展开：损失函数（3a）、树深度（3b）和检查点动态（3c）。每项都显示 HAC 区间，以明确不同运行点之间的分辨能力。


# %%
grid_primary = collect_grid_per_cs(
    CASE_STUDY_IDS,
    FAMILY,
    config_parser=parse_gbm_config,
)
grid_regression = grid_primary.filter(pl.col("objective_kind") == "regression")
print(
    f"Per-(CS, config) GBM grid: {grid_primary.height} rows total, "
    f"{grid_regression.height} regression rows."
)

# %% [markdown]
# <a id="3a-loss-function-mse--mae--huber"></a>
#
# ### 3a. 损失函数（MSE / MAE / Huber）
#
# 对每个案例研究，在每种回归损失函数中选出 IC 最高的配置，再将三个（案例研究、损失函数）组合对应的 IC 值及其 HAC 区间并列绘制。

# %%
loss_best = (
    grid_regression.sort("ic_mean_daily", descending=True, nulls_last=True)
    .unique(subset=["case_study", "loss"], keep="first")
    .filter(pl.col("loss").is_in(["mse", "mae", "huber"]))
)

# %%
losses_present = ["mse", "mae", "huber"]
loss_colors = {
    "mse": COLORS["neutral"],
    "mae": COLORS["blue"],
    "huber": COLORS["copper"],
}
cs_order = sorted(loss_best["short_name"].unique().to_list())

# %% [markdown]
# 此辅助函数添加柱形和区间，但不会在 notebook 单元格之间渲染尚未完成的图。


# %%
def add_loss_bars(ax: plt.Axes, x: np.ndarray, width: float) -> None:
    for i, loss in enumerate(losses_present):
        sub = loss_best.filter(pl.col("loss") == loss)
        ic, err_lo, err_hi = [], [], []
        for cs in cs_order:
            row = sub.filter(pl.col("short_name") == cs)
            if row.height == 0:
                ic.append(np.nan)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                r = row.row(0, named=True)
                ic.append(r["ic_mean_daily"])
                err_lo.append(r["ic_mean_daily"] - r["ic_ci_lo"])
                err_hi.append(r["ic_ci_hi"] - r["ic_mean_daily"])
        ax.bar(
            x + (i - 1) * width,
            np.array(ic, dtype=float),
            width=width,
            yerr=np.vstack([err_lo, err_hi]),
            capsize=2,
            color=loss_colors[loss],
            alpha=0.9,
            label=loss.upper(),
        )


# %% [markdown]
# 统一标签和零值参考线使分组置信区间便于比较。

# %%
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(cs_order))
width = 0.26
add_loss_bars(ax, x, width)
ax.set_xticks(x)
ax.set_xticklabels(cs_order, rotation=35, ha="right")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_ylabel("Average daily IC (HAC 95 % CI)")
ax.set_title("Highest-IC GBM by loss function and case study")
ax.legend(frameon=False, fontsize=9, loc="best")
show_with_alt(
    fig,
    "Grouped bars of average daily IC, one group per case study and one bar per loss "
    "function, against a line at zero.",
)

# %%
# 汇总：对每个案例研究而言，三种损失函数中哪一种取得最高 IC？
loss_top_per_cs = (
    loss_best.sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .group_by("loss", maintain_order=True)
    .len()
    .rename({"len": "n_cs_with_highest_ic"})
    .sort(["n_cs_with_highest_ic", "loss"], descending=[True, False])
)
print(
    "Loss function achieving the highest IC per case study (count across regression-primary CSs):"
)
loss_top_per_cs

# %%
loss_count_text = ", ".join(
    f"{row['loss'].upper()}: {row['n_cs_with_highest_ic']}"
    for row in loss_top_per_cs.iter_rows(named=True)
)
display(
    Markdown(
        f"**Computed loss comparison.** Highest-IC loss counts are {loss_count_text}. "
        "The plotted HAC intervals show whether within-panel loss differences are resolved."
    )
)

# %% [markdown]
# <a id="3b-tree-depth-heatmap"></a>
#
# ### 3b. 树深度热力图
#
# 在每个案例研究中，将每种叶节点配置（7 / 15 / 31 / 63 个叶节点）取得的最高 IC 显示为一个热力图单元格。若面板呈现清晰的对角线，说明某种深度更有优势；若不同叶节点数对应的颜色近乎平坦，则说明在当前信噪比下，树深度这一参数难以区分效果。

# %%
depth_pivot = (
    grid_regression.filter(pl.col("leaves").is_not_null())
    .group_by(["short_name", "leaves"], maintain_order=True)
    .agg(pl.col("ic_mean_daily").max().alias("ic"))
    .sort(["short_name", "leaves"])
)
ic_matrix = depth_pivot.pivot(index="short_name", on="leaves", values="ic").sort("short_name")
leaf_cols = sorted(
    [c for c in ic_matrix.columns if c != "short_name"],
    key=lambda s: int(s),
)
matrix_values = ic_matrix.select(leaf_cols).to_numpy()
cs_labels = ic_matrix["short_name"].to_list()

fig, ax = plt.subplots(figsize=(7.5, 5))
vmax = float(np.nanmax(np.abs(matrix_values))) if np.isfinite(matrix_values).any() else 0.05
diverging_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
im = ax.imshow(matrix_values, cmap=diverging_cmap, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(np.arange(len(leaf_cols)))
ax.set_xticklabels([f"{c} leaves" for c in leaf_cols])
ax.set_yticks(np.arange(len(cs_labels)))
ax.set_yticklabels(cs_labels)
for i in range(len(cs_labels)):
    for j in range(len(leaf_cols)):
        v = matrix_values[i, j]
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color=COLORS["silver"] if abs(v) > 0.6 * vmax else COLORS["neutral"],
            )
ax.set_title("Highest-IC GBM by leaf profile and case study")
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Average daily IC")
show_with_alt(
    fig,
    "Heatmap of average daily IC with one row per case study and one column per leaf "
    "count, each cell shaded by its value against the colour bar.",
)

# %%
depth_spread = (
    depth_pivot.group_by("short_name", maintain_order=True)
    .agg(
        min_ic=pl.col("ic").min(),
        max_ic=pl.col("ic").max(),
        n_leaf_profiles=pl.col("leaves").n_unique(),
    )
    .with_columns(spread=pl.col("max_ic") - pl.col("min_ic"))
    .sort("spread", descending=True)
)
widest_depth = depth_spread.row(0, named=True)
display(
    Markdown(
        f"**Computed depth comparison.** {widest_depth['short_name']} has the widest "
        f"leaf-profile range in this snapshot ({widest_depth['spread']:+.4f} IC across "
        f"{widest_depth['n_leaf_profiles']} profiles). Read each range against that panel's "
        "HAC interval rather than treating the largest point estimate as a resolved difference."
    )
)

# %% [markdown]
# <a id="3c-checkpoint-dynamics"></a>
#
# ### 3c. 检查点动态
#
# 在提升过程中的哪个位置，检查点达到最高 IC？对每个案例研究，我们绘制验证集 IC 最高的 GBM 配置的平均横截面 IC 随提升检查点（树的数量，50–500）的变化。提升流程会在训练时写入 `learning_curves.parquet`，图中的轨迹取自该文件；最终提前停止时选定检查点对应的 IC 会写入 `prediction_metrics` 中被选中的记录。

# %%
ckpt_df = collect_gbm_checkpoint_trajectories(gbm_rank1)
if ckpt_df.is_empty() or "short_name" not in ckpt_df.columns:
    msg = (
        "collect_gbm_checkpoint_trajectories returned no rows - "
        "learning_curves.parquet is missing for every case study. "
        "Re-run the GBM boosting sweep before this notebook."
    )
    raise RuntimeError(msg)
print(
    f"Per-checkpoint IC for {ckpt_df['short_name'].n_unique()} case studies "
    f"({ckpt_df.height} (CS, iteration) rows)."
)

# %%
# 按每个案例研究达到峰值 IC 时的迭代次数排序；如迭代次数相同，则按峰值大小排序。
peak_table = (
    ckpt_df.group_by("short_name", maintain_order=True)
    .agg(
        pl.col("iteration")
        .filter(pl.col("ic_mean") == pl.col("ic_mean").max())
        .first()
        .alias("argmax_iter"),
        pl.col("ic_mean").max().alias("max_ic"),
    )
    .sort(["argmax_iter", "max_ic"], descending=[False, True])
)
cs_order = peak_table["short_name"].to_list()

# %% [markdown]
# 小多图让每条轨迹使用独立坐标轴，同时共用树数量刻度。

# %%
fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True)
for i, cs in enumerate(cs_order):
    ax = axes.flat[i]
    sub = ckpt_df.filter(pl.col("short_name") == cs).sort("iteration")
    cfg = sub["config_name"].first()
    x = sub["iteration"].to_numpy()
    ic = sub["ic_mean"].to_numpy()
    color = COLORS["blue"]
    argmax = int(x[ic.argmax()])
    ax.plot(x, ic, "o-", color=color, linewidth=1.6, markersize=4)
    ax.axvline(argmax, color=color, linewidth=0.6, linestyle=":", alpha=0.7)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.6, linestyle="--")
    ax.set_title(f"{cs}  ({cfg.replace('_', ' ')})", fontsize=9)
    if i % 3 == 0:
        ax.set_ylabel("IC (mean across folds)")
    if i // 3 == 2:
        ax.set_xlabel("Boosting iteration")
min_peak = int(peak_table["argmax_iter"].min())
max_peak = int(peak_table["argmax_iter"].max())
fig.suptitle("Validation IC against boosting iteration, per case study", fontsize=10)
show_with_alt(
    fig,
    "One small panel per case study, each showing validation IC against boosting "
    "iteration for that case study's selected configuration, with the peak marked.",
)

# %%
peak_table

# %%
early_peaks = peak_table.filter(pl.col("argmax_iter") <= 150)["short_name"].to_list()
budget_peaks = peak_table.filter(pl.col("argmax_iter") == max_peak)["short_name"].to_list()
display(
    Markdown(
        f"**Computed checkpoint reading.** {len(early_peaks)} of {peak_table.height} panels "
        f"peak by 150 trees ({', '.join(early_peaks) or 'none'}). "
        f"{len(budget_peaks)} peak at the observed {max_peak}-tree boundary "
        f"({', '.join(budget_peaks) or 'none'})."
    )
)

# %% [markdown]
# <a id="4-stability-and-uncertainty"></a>
#
# ## 4. 稳定性与不确定性
#
# 日均 IC 及其 HAC 置信区间是主要指标。各折 IC 用于诊断稳定性，验证集到留出集的衰减用于诊断泛化能力。

# %% [markdown]
# <a id="4a-per-fold-ic-distribution"></a>
#
# ### 4a. 各折 IC 分布
#
# 对每个案例研究中 IC 最高的 GBM 配置，以箱线图叠加散点显示各折 IC 分布。可对照第 11 章 §4 中的线性模型面板，观察 GBM 的折间稳定性。

# %%
gbm_fold = collect_fold_ic_per_cs(gbm_rank1)
gbm_fold_summary = (
    gbm_fold.group_by(["case_study", "short_name"], maintain_order=True)
    .agg(
        n_folds=pl.col("ic").count(),
        median=pl.col("ic").median(),
        std=pl.col("ic").std(),
        pct_positive=(pl.col("ic") > 0).mean(),
    )
    .sort("median", descending=True)
)
print("Per-fold IC summary for the highest-IC GBM configuration (primary label):")
gbm_fold_summary

# %%
order = gbm_rank1.sort("ic_mean_daily", descending=True)["short_name"].to_list()
present = [c for c in order if c in gbm_fold["short_name"].unique().to_list()]

fig, ax = plt.subplots(figsize=(11, 4.5))
data = [gbm_fold.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
positions = np.arange(len(present))
ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
for i, arr in enumerate(data):
    if len(arr):
        ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_xticks(positions)
ax.set_xticklabels(present, rotation=30, ha="right")
ax.set_ylabel("Per-fold Spearman IC")
ax.set_title("Per-fold IC of the highest-IC GBM configuration")
show_with_alt(
    fig,
    "Box plots of per-fold Spearman IC, one box per case study with the individual folds "
    "overlaid as points, against a dashed line at zero.",
)

# %%
gbm_positive_majority = gbm_fold_summary.filter(pl.col("pct_positive") > 0.5)[
    "short_name"
].to_list()
gbm_min_folds = int(gbm_fold_summary["n_folds"].min())
display(
    Markdown(
        f"**Computed fold diagnostic.** {len(gbm_positive_majority)} of "
        f"{gbm_fold_summary.height} selected GBM rows have a positive-fold majority "
        f"({', '.join(gbm_positive_majority) or 'none'}). The smallest exact fold panel "
        f"contains {gbm_min_folds} folds; inference remains attached to the daily HAC series."
    )
)

# %% [markdown]
# <a id="4b-validation--holdout-decay-dumbbell"></a>
#
# ### 4b. 验证集到留出集的衰减哑铃图
#
# 对于已执行留出集重训的案例研究，用哑铃图连接验证折 IC 与嵌套留出集 IC。注册表中没有 GBM 留出集记录的案例研究将被排除；这一缺口会明确呈现，不会被悄然忽略。


# %%
HOLDOUT_QUERY = """
    SELECT p.prediction_hash, t.training_hash, t.config_name,
           pm.ic_mean_daily, pm.ic_ci_lo, pm.ic_ci_hi, pm.ic_n_days
    FROM prediction_metrics pm
    JOIN prediction_sets p ON pm.prediction_hash = p.prediction_hash
    JOIN training_runs t ON p.training_hash = t.training_hash
    WHERE t.family = ? AND t.label = ? AND t.config_name = ? AND p.split = 'holdout'
"""


# %%
def load_selected_holdout(case_study: str, family: str, config_name: str) -> dict | None:
    """为验证集选出的配置载入唯一一条留出集记录。"""
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    primary = PRIMARY_LABELS[case_study]
    rows = db.execute(
        HOLDOUT_QUERY,
        (family, primary, config_name),
    ).fetchall()
    db.close()
    valid = [
        row
        for row in rows
        if row[6] is not None
        and row[6] > 0
        and all(value is not None and np.isfinite(value) for value in row[3:7])
    ]
    if not valid:
        return None
    if len(valid) != 1:
        raise RuntimeError(f"Ambiguous holdout rows for {case_study}/{family}/{config_name}")
    row = valid[0]
    return {
        "case_study": case_study,
        "short_name": SHORT_NAMES[case_study],
        "label": primary,
        "prediction_hash": row[0],
        "training_hash": row[1],
        "config_name": row[2],
        "holdout_ic": row[3],
        "holdout_ci_lo": row[4],
        "holdout_ci_hi": row[5],
        "holdout_n_days": row[6],
    }


# %%
holdout_rows = []
for selected in gbm_rank1.iter_rows(named=True):
    holdout = load_selected_holdout(
        selected["case_study"],
        FAMILY,
        selected["config_name"],
    )
    if holdout is not None:
        holdout_rows.append(holdout)
holdout_df = pl.DataFrame(holdout_rows) if holdout_rows else pl.DataFrame()
print(
    f"GBM holdout for the validation-selected configuration is available for "
    f"{holdout_df.height} of {gbm_rank1.height} case studies."
)

# %% [markdown]
# 绘图前先将可用记录与验证集选出的配置对齐。

# %% [markdown]
# 线段及端点区间显示每项变化的方向和不确定性。

# %%
if not holdout_df.is_empty():
    val_lookup = {r["case_study"]: r for r in gbm_rank1.iter_rows(named=True)}
    decay_rows = []
    for r in holdout_rows:
        v = val_lookup.get(r["case_study"])
        if v is None:
            continue
        decay_rows.append(
            {
                "short_name": r["short_name"],
                "val_ic": v["ic_mean_daily"],
                "val_lo": v["ic_ci_lo"],
                "val_hi": v["ic_ci_hi"],
                "holdout_ic": r["holdout_ic"],
                "holdout_lo": r["holdout_ci_lo"],
                "holdout_hi": r["holdout_ci_hi"],
            }
        )
    decay_df = pl.DataFrame(decay_rows).sort("val_ic", descending=True)


# %% [markdown]
# 图例元素区分端点与各线段所表示的变化方向。


# %%
def holdout_legend() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color=COLORS["blue"], label="Validation"),
        Line2D([0], [0], marker="D", color=COLORS["amber"], label="Holdout"),
        Line2D([0], [0], color=COLORS["positive"], linewidth=2, label="Holdout ≥ Val"),
        Line2D([0], [0], color=COLORS["negative"], linewidth=2, label="Holdout < Val"),
    ]


# %% [markdown]
# 完整哑铃图在同一个渲染单元格中组装，避免 Jupyter 捕获到未完成的图。


# %%
def plot_holdout_decay(decay_df: pl.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.5 * decay_df.height + 1)))
    y = np.arange(decay_df.height)
    val, ho = decay_df["val_ic"].to_numpy(), decay_df["holdout_ic"].to_numpy()
    val_lo, val_hi = decay_df["val_lo"].to_numpy(), decay_df["val_hi"].to_numpy()
    ho_lo, ho_hi = decay_df["holdout_lo"].to_numpy(), decay_df["holdout_hi"].to_numpy()
    for i in range(decay_df.height):
        color = COLORS["positive"] if ho[i] >= val[i] else COLORS["negative"]
        ax.plot([val[i], ho[i]], [i, i], color=color, linewidth=2.2, zorder=1)
    ax.errorbar(val, y, xerr=[val - val_lo, val_hi - val], fmt="o", color=COLORS["blue"], capsize=3)
    ax.errorbar(ho, y, xerr=[ho - ho_lo, ho_hi - ho], fmt="D", color=COLORS["amber"], capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(decay_df["short_name"].to_list())
    ax.invert_yaxis()
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_xlabel("Average daily IC (HAC 95 % CI)")
    ax.set_title("Validation and holdout IC for the highest-IC GBM configuration")
    ax.legend(handles=holdout_legend(), loc="best", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# %% [markdown]
# 仅当存在与所选配置精确对应的留出集记录时，才渲染完整图表。

# %%
if holdout_df.is_empty():
    display(
        Markdown(
            "**No holdout chart**: no case study in this run has a holdout result for its "
            "selected GBM configuration, so there is nothing to join a validation IC to."
        )
    )
else:
    fig = plot_holdout_decay(decay_df)
    show_with_alt(
        fig,
        "One horizontal line per case study joining its validation IC to its holdout IC, "
        "with a marker at each end, against a dashed line at zero.",
    )

# %%
holdout_names = holdout_df["short_name"].to_list() if not holdout_df.is_empty() else []
display(
    Markdown(
        f"**Computed holdout coverage.** The validation-selected GBM configuration has an "
        f"exact primary-label holdout row for {len(holdout_names)} of {gbm_rank1.height} "
        f"case studies ({', '.join(holdout_names) or 'none'}). No aggregate decay claim is "
        "made when this coverage is sparse."
    )
)

# %% [markdown]
# <a id="5-gbm-versus-linear"></a>
#
# ## 5. GBM 与线性模型比较
#
# 对每个案例研究，GBM 相比覆盖完整的最强线性配置将日均 IC 提高了多少？两个描述性视图分别比较主标签的点估计（5a）和不同标签上的同一差值（5b）。我们不把两组折汇总值当作不确定性估计；每个模型家族的 HAC 区间都根据其按时间排列的日 IC 序列计算。

# %%
linear_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=BASELINE_FAMILY,
)
linear_fold = collect_fold_ic_per_cs(linear_rank1)


# %% [markdown]
# `select_rank1` 使同一模型家族内的候选配置可比——使用相同折数和相同天数——但这种比较只在家族内部成立。两个家族各自内部可比，评分窗口仍可能不同；下方打印的天数会显示这一点。若对此类配对直接求差，就会把窗口差异归因于模型家族，因此这类配对会被剔除。

# %%
delta_all = (
    gbm_rank1.select(
        "case_study",
        "short_name",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
        pl.col("prediction_hash").alias("gbm_prediction_hash"),
    )
    .join(
        linear_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("linear_ic"),
            pl.col("ic_n_days").alias("linear_days"),
            pl.col("prediction_hash").alias("linear_prediction_hash"),
        ),
        on="case_study",
        how="inner",
    )
    .with_columns(delta=pl.col("gbm_ic") - pl.col("linear_ic"))
    .sort("delta", descending=True)
)
delta_excluded = delta_all.filter(pl.col("gbm_days") != pl.col("linear_days"))
delta_primary = delta_all.filter(pl.col("gbm_days") == pl.col("linear_days"))

if not delta_excluded.is_empty():
    display(
        Markdown(
            f"**Excluded for unequal coverage:** {delta_excluded.height} of "
            f"{delta_all.height} case studies have a selected GBM and a selected Linear configuration scored "
            "over a different number of days. Their difference would mix a window "
            "effect into a family effect, so they are left out of the chart below."
        )
    )
    display(delta_excluded.select("short_name", "gbm_days", "linear_days"))

if delta_primary.is_empty():
    display(
        Markdown(
            "**No comparison is possible.** No case study has a selected GBM and a "
            "selected Linear configuration scored over the same number of days, so there "
            "is no matched primary-label delta to report."
        )
    )
else:
    print("Descriptive GBM minus Linear daily-IC delta at matched full coverage:")
    display(
        delta_primary.select(
            "short_name",
            pl.col("gbm_ic").round(4),
            pl.col("linear_ic").round(4),
            pl.col("delta").round(4),
            "gbm_days",
            "linear_days",
        )
    )

# %%
if not delta_primary.is_empty():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(delta_primary.height)
    delta = delta_primary["delta"].to_numpy()
    colors = [COLORS["blue"] if value >= 0 else COLORS["amber"] for value in delta]
    ax.barh(y, delta, color=colors, alpha=0.9)
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(delta_primary["short_name"].to_list())
    ax.invert_yaxis()
    ax.set_xlabel("Average daily IC point-estimate delta (GBM - Linear)")
    ax.set_title("Matched-coverage GBM minus Linear at the primary label")
    show_with_alt(
        fig,
        "Horizontal bars of the difference in average daily IC between the GBM and the "
        "linear model on matched coverage, one bar per case study, against a line at zero.",
    )

# %%
n_positive = delta_primary.filter(pl.col("delta") > 0).height
display(
    Markdown(
        f"**Computed comparison.** GBM has the higher daily-IC point estimate in "
        f"{n_positive} of the {delta_primary.height} case studies whose two selections were "
        f"scored over the same number of days, out of {delta_all.height} with a selection in "
        "both families. This chart is descriptive: the two model families have separate "
        "daily-series HAC intervals, so no paired-fold confidence claim is attached to "
        "their difference."
    )
)

# %% [markdown]
# <a id="5b-gbm-minus-linear-faceted-by-label"></a>
#
# ### 5b. 按标签分面的 GBM 减线性模型
#
# 每个案例研究的主标签差值只对应一个预测期限。将两个模型家族都完成训练的所有标签按面板展示，可检查 GBM 的优势（或没有优势）是否在不同预测期限下保持一致。


# %%
HORIZON_EXCLUSIONS = {
    (
        "nasdaq100_microstructure",
        "gbm",
        "fwd_ret_5m",
    ): "two complete GBM candidates tie for rank one in the provisional registry",
    (
        "sp500_equity_option_analytics",
        "linear",
        "fwd_ret_risk_adj_5d",
    ): "five complete Linear candidates tie for rank one",
}


def regression_labels(cs: str, family: str) -> list[str]:
    df = load_metrics_from_registry(cs, families=[family])
    if df.is_empty():
        return []
    return [
        lbl
        for lbl in df["label"].unique().to_list()
        if lbl is not None
        and lbl.startswith("fwd_ret_")
        and "spot" not in lbl
        and (cs, family, lbl) not in HORIZON_EXCLUSIONS
    ]


# %% [markdown]
# 两个模型家族都使用同一完整覆盖选择器，因此各家族所选配置都可与本家族的其他候选配置比较。但这并不意味着两个被选配置彼此可比，所以下方连接操作只保留双方评分天数相同的单元格。

# %%
gbm_horizon = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
    labels=lambda cs: regression_labels(cs, FAMILY),
)
lin_horizon = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=BASELINE_FAMILY,
    labels=lambda cs: regression_labels(cs, BASELINE_FAMILY),
)

# %% [markdown]
# 有两个可选的模型家族—标签单元格存在歧义：NASDAQ-100 GBM 的 `fwd_ret_5m` 有两个覆盖完整的第一名候选配置，而标普 500 股票期权线性模型的 `fwd_ret_risk_adj_5d` 单元格有五个。我们将这些单元格排除，而不任意选定其中一个。主标签以及所有没有歧义的家族—标签单元格仍保留在 notebook 中。

# %% [markdown]
# 匹配后的案例研究与标签记录构成模型家族差异的描述性面板。

# %%
facet_all = (
    gbm_horizon.select(
        "case_study",
        "short_name",
        "label",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
    )
    .join(
        lin_horizon.select(
            "case_study",
            "label",
            pl.col("ic_mean_daily").alias("lin_ic"),
            pl.col("ic_n_days").alias("lin_days"),
        ),
        on=["case_study", "label"],
        how="inner",
    )
    .with_columns(delta=pl.col("gbm_ic") - pl.col("lin_ic"))
    .sort(["short_name", "label"])
)
# 覆盖规则与 5a 的跨家族比较相同：每个家族的所选配置在本家族内部可比，但这并不意味着两个家族彼此可比。
facet_excluded = facet_all.filter(pl.col("gbm_days") != pl.col("lin_days"))
facet_df = facet_all.filter(pl.col("gbm_days") == pl.col("lin_days"))

if not facet_excluded.is_empty():
    display(
        Markdown(
            f"**Excluded for unequal coverage:** {facet_excluded.height} of "
            f"{facet_all.height} (case study, label) cells pair selections scored over a "
            "different number of days."
        )
    )
    display(facet_excluded.select("short_name", "label", "gbm_days", "lin_days"))

if facet_df.is_empty():
    display(
        Markdown(
            "**No comparison is possible.** No (case study, label) cell pairs a selected "
            "GBM and a selected Linear configuration scored over the same number of days."
        )
    )
else:
    print(f"GBM-minus-Linear deltas across {facet_df.height} matched-coverage (CS, label) cells:")
    display(
        facet_df.select(
            "short_name",
            "label",
            pl.col("gbm_ic").round(4).alias("gbm"),
            pl.col("lin_ic").round(4).alias("lin"),
            pl.col("delta").round(4).alias("delta"),
            "gbm_days",
            "lin_days",
        )
    )

# %%
if not facet_df.is_empty():
    cs_sorted = sorted(facet_df["short_name"].unique().to_list())
    fig, ax = plt.subplots(figsize=(11, max(3.5, 0.45 * facet_df.height + 1.5)))
    y_off = 0
    yticks, ylabels = [], []
    for cs in cs_sorted:
        sub = facet_df.filter(pl.col("short_name") == cs)
        for r in sub.iter_rows(named=True):
            color = COLORS["blue"] if r["delta"] >= 0 else COLORS["amber"]
            ax.barh(y_off, r["delta"], color=color, height=0.65, alpha=0.9)
            yticks.append(y_off)
            ylabels.append(f"{cs} · {r['label']}")
            y_off += 1
        y_off += 0.5  # 案例研究之间的间隔
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_xlabel("Average daily IC delta (GBM − Linear)")
    ax.set_title("GBM minus Linear, by label within each case study")
    show_with_alt(
        fig,
        "Horizontal bars of the IC difference between the GBM and the linear model, one "
        "bar per label grouped by case study, against a line at zero.",
    )

# %%
if facet_df.is_empty():
    display(
        Markdown(
            "**No horizon comparison.** Every (case study, label) cell paired selections "
            "scored over a different number of days, so there is no matched range to "
            "report."
        )
    )
else:
    facet_positive = facet_df.filter(pl.col("delta") > 0).height
    largest_facet = facet_df.sort("delta", descending=True).row(0, named=True)
    smallest_facet = facet_df.sort("delta").row(0, named=True)
    display(
        Markdown(
            f"**Computed horizon comparison.** GBM has the higher point estimate in "
            f"{facet_positive} of {facet_df.height} matched case-study/label cells. The range "
            f"runs from {smallest_facet['short_name']} {smallest_facet['label']} "
            f"({smallest_facet['delta']:+.4f}) to {largest_facet['short_name']} "
            f"{largest_facet['label']} ({largest_facet['delta']:+.4f})."
        )
    )

# %% [markdown]
# <a id="6-multi-label-horizon-and-metric-symmetry"></a>
#
# ## 6. 多标签预测期限与指标对称性

# %% [markdown]
# <a id="6a-gbm-ic-across-regression-labels-per-case-study"></a>
#
# ### 6a. 各案例研究中 GBM 在不同回归标签上的 IC

# %%
HORIZON_DAYS = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}

# %% [markdown]
# 只有映射到至少两个预测期限的面板才纳入对数尺度比较。
#
# 第 13 章中的配套图也会剔除评分折仅覆盖案例研究建模网格一部分的单元格，因为在共用 IC 坐标轴上把部分网格点与完整网格点放在一起，会让人误以为同一指标随预测期限变化。`gbm_horizon` 也包含相同的 `covers_fold_grid` 列，但此单元格不会按该列筛选，因为 GBM 或线性模型的运行都不可能只覆盖部分网格：整个代码库中，只有 `us_equities_panel/12_dl_weekly` 这个深度学习 notebook 使用非零的 `MAX_FOLDS`。如果任何 GBM 或线性 notebook 开始减少折数，重新阅读此单元格前就需要像第 13 章那样保留并报告覆盖情况。

# %%
plot_horizon = gbm_horizon.with_columns(
    horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
).filter(pl.col("horizon_days").is_not_null())
multi_cs = (
    plot_horizon.group_by("short_name", maintain_order=True)
    .len()
    .filter(pl.col("len") >= 2)["short_name"]
    .to_list()
)
plot_horizon = plot_horizon.filter(pl.col("short_name").is_in(multi_cs))

# %% [markdown]
# 每条线都带有自己的 HAC 区间；标记和线型用于补充紧凑的配色方案。

# %%
if plot_horizon.height > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = ml4t_palette(5, categorical=True)
    cs_sorted = sorted(plot_horizon["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        # 按 (horizon_days, label) 排序：两个目标可能共用一个预测期限，标签的次序会决定折线先经过哪个点；若只按预测期限排序，同一数据的图可能在不同运行间发生变化。
        sub = plot_horizon.filter(pl.col("short_name") == cs).sort(["horizon_days", "label"])
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Horizon (trading days, log scale)")
    ax.set_ylabel("Average daily IC (HAC 95 % CI band)")
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_title("Highest-IC GBM configuration across regression horizons")
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    show_with_alt(
        fig,
        "Average daily IC against label horizon on a log axis, one line per case study, "
        "against a line at zero.",
    )

# %%
horizon_ranges = (
    plot_horizon.group_by("short_name", maintain_order=True)
    .agg(
        n_horizons=pl.len(),
        min_ic=pl.col("ic_mean_daily").min(),
        max_ic=pl.col("ic_mean_daily").max(),
    )
    .with_columns(ic_range=pl.col("max_ic") - pl.col("min_ic"))
    .sort("ic_range", descending=True)
)
display(
    Markdown(
        f"**Computed horizon coverage.** {horizon_ranges.height} case studies have at least "
        "two comparable regression horizons. Their exact IC ranges are shown above; no "
        "cross-horizon trend is asserted for single-horizon panels."
    )
)

# %% [markdown]
# <a id="6b-classification--regression-metric-symmetry"></a>
#
# ### 6b. 分类与回归指标的对称关系
#
# 在连续收益标签上训练的 GBM 会得到回归分数；同一模型类别也可以针对相同预测期限的二元方向标签训练。在同时具有与回归标签配对的二元方向标签的案例研究中，会产生两个对称的问题：
#
# - **方向 A**——将 GBM 分类模型的分数与*连续*收益计算 IC，以检验方向分类器是否也能作为有效的*横截面排序器*。该值从 `task_type='classification'` 记录的 `prediction_metrics.ic_mean_daily` 中读取。
# - **方向 B**——将 GBM 回归模型的分数与*二元*方向计算 AUC，以检验连续回归分数是否也能作为有效的*二元分类器*。这里根据原始 OOF 预测即时计算。
#
# 配对关系从注册表中发现，而不是在此处列出。若该模型家族为同一预测期限的 `fwd_ret_<horizon>` 标签以及 `fwd_dir_<horizon>` 或 `fwd_class_<horizon>` 标签注册了验证集预测，且方向标签自身的取值域是二元的，则该案例研究符合条件。三元标签需要多类别分数，超出本节范围，因此会通过检查其取值域并报告名称来跳过，而不是因为名单中没有它就忽略：此前手写的固定列表漏掉了 `us_firm_characteristics`，却报告了列表自身的完整计数；此前此处的注释还把 `fwd_class_1m` 称为三元标签，但它的取值域实际是 {0, 1}。线性模型家族在第 11 章 §6b 中采用了相同做法。

# %%
SYMMETRY_PAIRS, SYMMETRY_SKIPS = discover_symmetry_pairs(CASE_STUDY_IDS, FAMILY)
for line in SYMMETRY_SKIPS:
    print(f"  skipped {line}")
print(
    f"{sum(len(pairs) for pairs in SYMMETRY_PAIRS.values())} matched label pairs across "
    f"{len(SYMMETRY_PAIRS)} case studies"
)


# %% [markdown]
# 二元标签先按规范时间戳和标的代码对齐，再将回归分数作为方向分类器进行评估。

# %%


def load_binary_label(cs: str, dir_label: str) -> pl.DataFrame:
    p = get_case_study_dir(cs) / "labels" / f"{dir_label}.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    return df.rename({dir_label: "y_dir"}).select("timestamp", "symbol", "y_dir")


# %%
def gbm_direction_b_auc(selected: dict, dir_label: str) -> dict | None:
    cs = selected["case_study"]
    reg_label = selected["label"]
    preds = load_predictions(
        cs,
        family=FAMILY,
        label=reg_label,
        config_name=selected["config_name"],
        checkpoint_value=selected["checkpoint_value"],
        split="validation",
    ).filter(pl.col("prediction_hash") == selected["prediction_hash"])
    if preds.height == 0:
        return None
    dir_df = load_binary_label(cs, dir_label)
    if dir_df.is_empty():
        return None
    canonical_types = {"timestamp": pl.Datetime("ms"), "symbol": pl.Utf8}
    for column, dtype in canonical_types.items():
        if preds[column].dtype != dir_df[column].dtype:
            preds = preds.with_columns(pl.col(column).cast(dtype))
            dir_df = dir_df.with_columns(pl.col(column).cast(dtype))
    merged = preds.join(dir_df, on=["timestamp", "symbol"], how="inner")
    domain = set(merged["y_dir"].unique().drop_nulls().to_list())
    if not domain.issubset({0, 1}):
        print(f"  SKIP {cs}/{dir_label}: y_dir domain {domain} is not binary {{0,1}}")
        return None
    merged = merged.filter(pl.col("y_dir").is_in([0, 1]) & pl.col("y_score").is_not_null())
    if merged.height == 0 or merged["y_dir"].n_unique() < 2:
        return None
    auc = float(roc_auc_score(merged["y_dir"].to_numpy(), merged["y_score"].to_numpy()))
    return {
        "case_study": cs,
        "short_name": SHORT_NAMES[cs],
        "reg_label": reg_label,
        "dir_label": dir_label,
        "reg_config": selected["config_name"],
        "reg_prediction_hash": selected["prediction_hash"],
        "reg_score_auc": auc,
        "n": merged.height,
    }


# %%
direction_labels = {
    cs: [direction_label for _, direction_label in pairs] for cs, pairs in SYMMETRY_PAIRS.items()
}
direction_rank1 = collect_multi_label_per_cs(
    SYMMETRY_PAIRS,
    family=FAMILY,
    labels=lambda cs: direction_labels[cs],
)

# %% [markdown]
# 方向 A 取自选中的分类记录；方向 B 则使用精确匹配的、已选回归预测哈希值与配对的二元标签计算。

# %%
sym_rows = []
for cs, pairs in SYMMETRY_PAIRS.items():
    for reg_lbl, dir_lbl in pairs:
        cls_ic = cls_lo = cls_hi = cls_t = cls_cfg = None
        cls_auc = cls_auc_lo = cls_auc_hi = None
        cls_selected = direction_rank1.filter(
            (pl.col("case_study") == cs) & (pl.col("label") == dir_lbl)
        )
        if not cls_selected.is_empty():
            top = cls_selected.row(0, named=True)
            cls_ic = top["ic_mean_daily"]
            cls_lo = top.get("ic_ci_lo")
            cls_hi = top.get("ic_ci_hi")
            cls_t = top.get("ic_t_hac")
            cls_cfg = top["config_name"]
            # 分类器相对于自身方向标签的 AUC。它是书中表 12.4 的第三列，与上方 IC 位于 `prediction_metrics` 的同一行；在 2026-09-18 之前，选择器不会读取该值，因此本 notebook 曾发布无法根据自身输出复现的表格。
            cls_auc = top.get("auc_mean_daily")
            cls_auc_lo = top.get("auc_ci_lo")
            cls_auc_hi = top.get("auc_ci_hi")
        reg_selected = gbm_horizon.filter(
            (pl.col("case_study") == cs) & (pl.col("label") == reg_lbl)
        )
        b = (
            gbm_direction_b_auc(reg_selected.row(0, named=True), dir_lbl)
            if not reg_selected.is_empty()
            else None
        )
        sym_rows.append(
            {
                "short_name": SHORT_NAMES[cs],
                "reg_label": reg_lbl,
                "dir_label": dir_lbl,
                "cls_config": cls_cfg,
                "cls_score_ic": cls_ic,
                "cls_score_ic_lo": cls_lo,
                "cls_score_ic_hi": cls_hi,
                "cls_score_ic_t": cls_t,
                "cls_score_auc": cls_auc,
                "cls_score_auc_lo": cls_auc_lo,
                "cls_score_auc_hi": cls_auc_hi,
                "reg_config": (b or {}).get("reg_config"),
                "reg_score_auc": (b or {}).get("reg_score_auc"),
                "n_b": (b or {}).get("n"),
            }
        )

# %% [markdown]
# 汇总表同时显示两个指标方向及其对应的所选记录身份。

# %%

# 这里需要完整 schema，而不是 `schema_overrides`。发现过程可能合理地返回空结果：例如所有声明的配对都被跳过，或者该家族在注册表中没有分类运行记录。若由空列表配合部分覆盖项构建数据框，它将完全没有字符串列，下方的筛选便会触发 `ColumnNotFoundError`，本节原本要展示给读者的跳过原因也无法显示。使用列结构正确的空数据框会渲染为空表，这才是正确结果。
sym_df = pl.DataFrame(sym_rows, schema=SYMMETRY_TABLE_SCHEMA)
print(
    "Direction A (GBM classification score → IC), the classifier's own AUC, "
    "and Direction B (GBM regression score → AUC):"
)
sym_df.select(
    "short_name",
    "reg_label",
    "dir_label",
    pl.col("cls_score_ic").round(4).alias("A_ic"),
    pl.col("cls_score_ic_lo").round(4).alias("A_lo"),
    pl.col("cls_score_ic_hi").round(4).alias("A_hi"),
    pl.col("cls_score_ic_t").round(2).alias("A_t"),
    pl.col("cls_score_auc").round(4).alias("native_auc"),
    pl.col("cls_score_auc_lo").round(4).alias("native_lo"),
    pl.col("cls_score_auc_hi").round(4).alias("native_hi"),
    pl.col("reg_score_auc").round(4).alias("B_auc"),
)

# %%
if sym_df.is_empty():
    raise RuntimeError(
        "no declared regression/direction pair qualified, so there is nothing to compare. "
        f"Skipped: {'; '.join(SYMMETRY_SKIPS) or 'nothing'}"
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
labels_y = [f"{r['short_name']} · {r['dir_label']}" for r in sym_df.iter_rows(named=True)]
y = np.arange(sym_df.height)

ax = axes[0]
ic = sym_df["cls_score_ic"].to_numpy()
lo = sym_df["cls_score_ic_lo"].to_numpy()
hi = sym_df["cls_score_ic_hi"].to_numpy()
ax.errorbar(
    ic,
    y,
    xerr=[ic - lo, hi - ic],
    fmt="o",
    color=COLORS["blue"],
    capsize=3,
    lw=1,
)
ax.axvline(0, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(labels_y)
ax.invert_yaxis()
ax.set_xlabel("Average daily IC (HAC 95 % CI)")
ax.set_title("Classification score against the continuous return")

ax = axes[1]
auc = sym_df["reg_score_auc"].to_numpy()
ax.scatter(auc, y, color=COLORS["copper"], s=60, zorder=3)
ax.axvline(0.5, color=COLORS["neutral"], lw=0.7, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels([])
ax.invert_yaxis()
ax.set_xlabel("AUC (regression score, pooled OOF)")
ax.set_title("Regression score against the binary direction")

show_with_alt(
    fig,
    "Two panels. Left: the classification score's IC against the continuous return, one "
    "row per pair with its HAC interval, against a line at zero. Right: the regression "
    "score's pooled out-of-fold AUC against the binary direction, against a line at one "
    "half.",
)

# %%
direction_a_positive = sym_df.filter(pl.col("cls_score_ic") > 0).height
direction_b_valid = sym_df.filter(pl.col("reg_score_auc").is_not_null())
native_valid = sym_df.filter(pl.col("cls_score_auc").is_not_null())
native_clears = native_valid.filter(pl.col("cls_score_auc_lo") > 0.5).height
# 已出现配对的数量并不等于整个语料中的配对数量，因此在同一句中列出被跳过的候选项，而不只留给上方的日志。
skip_note = (
    f", with {len(SYMMETRY_SKIPS)} candidate pair(s) skipped ({'; '.join(SYMMETRY_SKIPS)})"
    if SYMMETRY_SKIPS
    else ", with no candidate pair skipped"
)
max_auc_distance = (
    float((direction_b_valid["reg_score_auc"] - 0.5).abs().max())
    if not direction_b_valid.is_empty()
    else float("nan")
)
display(
    Markdown(
        f"**Computed metric symmetry.** Direction A is positive in {direction_a_positive} of "
        f"{sym_df.height} matched cells, discovered from the registry rather than declared"
        f"{skip_note}. The classifier's own AUC clears one half on "
        f"{native_clears} of {native_valid.height} cells. Direction B is available in "
        f"{direction_b_valid.height} cells, with maximum absolute distance from chance of "
        f"{max_auc_distance:.4f}."
    )
)

# %% [markdown]
# <a id="7-interpretability"></a>
#
# ## 7. 可解释性
#
# 三项诊断均读取各个已选运行所保存的折模型：特征重要性排名相对于线性基线的变化（7a）、GBM 特征重要性排名的折间稳定性（7b），以及 TabM、GBM 和线性模型的三方比较（7c）。


# %%
NON_FEATURE_COLS = {"timestamp", "symbol", "stock_id", "product", "position", "instrument_id"}
IMPORTANCE_CASES = ["etfs", "sp500_options", "us_firm_characteristics", "us_equities_panel"]

# 惩罚拟合会将系数压到恰好为零，而模型未使用的特征没有排名。若将这些特征与其他特征一起排名，比较结果中就会充满按特征名打破的并列项，因此这里会将其剔除并报告剩余特征数。
ZERO_TOL = 1e-12


def _load_linear_importance(cs: str, training_hash: str) -> dict[str, float]:
    """在一次线性模型训练运行的各折上，计算每个特征绝对系数的均值。

    流程会将每折拟合后的估计器保存在该次运行的 `models` 目录下；系数保存在估计器中，而非单独存放于数据表。模型在每一折中都将系数置零的特征会被剔除。
    """
    models_dir = get_case_study_dir(cs) / "run_log" / "training" / training_hash / "models"
    fold_paths = sorted(models_dir.glob("fold_*.joblib")) if models_dir.exists() else []
    rows = []
    for fold_path in fold_paths:
        with warnings.catch_warnings():
            # 这里只读取 `coef_`，从不用于预测，因此在此反序列化由其他 scikit-learn 版本序列化的估计器是安全的。
            warnings.filterwarnings(
                "ignore", category=InconsistentVersionWarning, module="sklearn.base"
            )
            payload = joblib.load(fold_path)
        names = list(payload["feature_names"])
        coef = np.asarray(payload["model"].coef_, dtype=float).ravel()
        if coef.size != len(names):
            raise RuntimeError(
                f"{cs} {training_hash}: {fold_path.name} carries {coef.size} coefficients "
                f"against {len(names)} feature names, so the two cannot be paired."
            )
        rows.extend(
            {"feature": name, "abs_coef": abs(float(value))}
            for name, value in zip(names, coef, strict=True)
        )
    if not rows:
        return {}
    return dict(
        pl.DataFrame(rows)
        .group_by("feature", maintain_order=True)
        .agg(pl.col("abs_coef").mean())
        .filter(pl.col("abs_coef") > ZERO_TOL)
        .sort("abs_coef", descending=True)
        .iter_rows()
    )


# %% [markdown]
# 两个模型家族的排名字典使用相同的特征交集。


# %%
def _feature_ranks(
    gbm_imp_df: pl.DataFrame,
    linear_imp: dict[str, float],
) -> tuple[dict[str, int], dict[str, int]]:
    gbm_imp = dict(
        gbm_imp_df.group_by("feature", maintain_order=True)
        .agg(pl.col("importance").mean().alias("imp"))
        .iter_rows()
    )
    # 并列时按特征名打破平局，而不依赖集合的迭代顺序：增益重要性经常相同；由于字符串哈希因进程而异，同一注册表在不同运行中曾产生不同排名。
    common = sorted(set(gbm_imp) & set(linear_imp))
    gbm_order = sorted(common, key=lambda feature: (-gbm_imp[feature], feature))
    linear_order = sorted(common, key=lambda feature: (-linear_imp[feature], feature))
    return (
        {feature: rank for rank, feature in enumerate(gbm_order, 1)},
        {feature: rank for rank, feature in enumerate(linear_order, 1)},
    )


# %% [markdown]
# <a id="7a-feature-importance---gbm-versus-the-linear-baseline"></a>
#
# ### 7a. GBM 与线性基线的特征重要性比较
#
# 对于同时保存了提升模型和线性折模型的案例研究，分别按 GBM 增益重要性和线性模型的平均 |系数| 对特征排名，二者均对各折取平均。排名差 `linear_rank − gbm_rank` 为正，表示 GBM 对该特征的排名高于线性模型（通常是交互或状态特征）；为负则表示线性模型对该特征的排名更高（通常是单调预测因子）。基线采用验证集选出的线性配置，因此 Lasso 等稀疏模型只计入保留下来的特征；`n_common_features` 表示共同特征剩余的数量。


# %%
def feature_rank_shift(cs: str) -> dict | None:
    gbm_selected = gbm_rank1.filter(pl.col("case_study") == cs)
    linear_selected = linear_rank1.filter(pl.col("case_study") == cs)
    if gbm_selected.is_empty() or linear_selected.is_empty():
        return None
    gbm_row = gbm_selected.row(0, named=True)
    linear_row = linear_selected.row(0, named=True)
    gbm_imp_df = load_gbm_feature_importance(
        cs,
        gbm_row["training_hash"],
        gbm_row["config_name"],
        top_n=50,
        num_iteration=gbm_row["checkpoint_value"],
    )
    if gbm_imp_df.is_empty():
        return None
    linear_imp = _load_linear_importance(cs, linear_row["training_hash"])
    gbm_ranks, linear_ranks = _feature_ranks(gbm_imp_df, linear_imp)
    if not gbm_ranks:
        return None
    shifts = pl.DataFrame(
        [
            {
                "feature": f,
                "gbm_rank": gbm_ranks[f],
                "linear_rank": linear_ranks[f],
                "rank_shift": linear_ranks[f] - gbm_ranks[f],
            }
            for f in gbm_ranks
        ]
    )
    min_shift = shifts["rank_shift"].min()
    return {
        "short_name": SHORT_NAMES[cs],
        "n_common_features": shifts.height,
        "median_abs_shift": float(shifts["rank_shift"].abs().median()),
        "max_gbm_promotion": int(shifts["rank_shift"].max() or 0),
        "max_linear_promotion": int(-min_shift if min_shift else 0),
        "_shifts": shifts,
    }


# %% [markdown]
# 仅在两组精确匹配的已选产物都存在时进行比较。

# %%
rank_shift_summary = [
    entry for cs in IMPORTANCE_CASES if (entry := feature_rank_shift(cs)) is not None
]

print(f"Computed GBM-vs-linear rank shifts for {len(rank_shift_summary)} case studies.")
shift_summary_df = (
    pl.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in rank_shift_summary]
    )
    if rank_shift_summary
    else pl.DataFrame()
)
shift_summary_df

# %%
if not rank_shift_summary:
    display(
        Markdown(
            "**No promotion chart**: no case study has both a GBM importance artifact and "
            "linear fold models, so there is no pair of rankings to difference."
        )
    )
else:
    # 每个面板都对各自案例研究的特征排序，因此纵轴类别各不相同，不能共用；若共用一个坐标轴，所有面板的柱形旁都会显示最后一个面板的特征名称。
    fig, axes = plt.subplots(
        1,
        len(rank_shift_summary),
        figsize=(4.5 * len(rank_shift_summary), 4.5),
    )
    if len(rank_shift_summary) == 1:
        axes = [axes]
    for ax, entry in zip(axes, rank_shift_summary, strict=False):
        # `rank_shift` 是整数，特征很容易出现相同值；否则 head/tail 会从并列组中任意选取成员，导致相同数据的不同运行绘制出不同的特征名称。
        s = entry["_shifts"].sort(["rank_shift", "feature"], descending=[True, False])
        n_show = min(15, s.height)
        top_promotions = s.head(n_show // 2)
        bot_promotions = s.tail(n_show - top_promotions.height)
        plot_set = pl.concat([top_promotions, bot_promotions]).sort(
            ["rank_shift", "feature"], descending=[False, True]
        )
        y = np.arange(plot_set.height)
        colors = [
            COLORS["blue"] if v > 0 else COLORS["amber"] for v in plot_set["rank_shift"].to_list()
        ]
        ax.barh(y, plot_set["rank_shift"].to_numpy(), color=colors, height=0.6, alpha=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(plot_set["feature"].to_list(), fontsize=7)
        ax.axvline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
        ax.set_xlabel("Linear rank − GBM rank (positive = GBM promotion)")
        ax.set_title(entry["short_name"])
    fig.suptitle("Feature rank difference between the linear baseline and the GBM")
    show_with_alt(
        fig,
        "One panel per case study of horizontal bars, each panel labelled with its own "
        "features and each bar's length the difference between that feature's "
        "linear-baseline rank and its GBM rank, against a line at zero; bars to the right "
        "are features the GBM ranks higher.",
    )

# %% [markdown]
# 排名变化用于描述两个模型家族如何使用共同的特征库，并不能证明某个排名上升的特征导致了 GBM 与线性模型之间的表现差异。

# %% [markdown]
# <a id="7b-per-fold-feature-rank-stability"></a>
#
# ### 7b. 特征排名的折间稳定性
#
# 对每个案例研究，先按平均增益确定 GBM 排名靠前的 10 个特征，再在各折内重新排名。折间两两 Spearman 排名相关系数的均值，用于衡量是否始终由相同特征占主导，还是排名靠前的特征会随市场状态而变化。


# %%
def pairwise_rank_correlation(fold_arrays: list[np.ndarray]) -> tuple[float, float] | None:
    """返回特征排名两两相关系数的均值和最小值。

    排名计算会处理并列。连续两次执行 ``argsort`` 会为相同的重要性分配不同序号，并按数组位置打破并列。这既会夸大仅在并列意义上相同的折之间的相关性，也会使结果依赖行顺序。Spearman 相关系数基于平均排名定义。
    """
    ranks = [rankdata(-values, method="average") for values in fold_arrays]
    pairs = [
        np.corrcoef(ranks[i], ranks[j])[0, 1]
        for i in range(len(ranks))
        for j in range(i + 1, len(ranks))
        if ranks[i].size > 1 and ranks[j].size > 1
    ]
    if not pairs:
        return None
    return float(np.mean(pairs)), float(np.min(pairs))


# %% [markdown]
# 每行只使用与精确选定训练身份关联的折。


# %%
def feature_rank_stability(cs: str) -> dict | None:
    selected = gbm_rank1.filter(pl.col("case_study") == cs)
    if selected.is_empty():
        return None
    row = selected.row(0, named=True)
    gbm_imp_df = load_gbm_feature_importance(
        cs,
        row["training_hash"],
        row["config_name"],
        top_n=30,
        num_iteration=row["checkpoint_value"],
    )
    if gbm_imp_df.is_empty():
        return None
    top_features = (
        gbm_imp_df.group_by("feature", maintain_order=True)
        .agg(pl.col("importance").mean().alias("mean_imp"))
        .sort(["mean_imp", "feature"], descending=[True, False])
        .head(10)["feature"]
        .to_list()
    )
    sub = (
        gbm_imp_df.filter(pl.col("feature").is_in(top_features))
        .group_by(["feature", "fold_id"], maintain_order=True)
        .agg(pl.col("importance").mean())
    )
    pivot = sub.pivot(index="feature", on="fold_id", values="importance").drop_nulls()
    fold_cols = [c for c in pivot.columns if c != "feature"]
    if len(fold_cols) < 2 or pivot.height < 3:
        return None
    correlations = pairwise_rank_correlation([pivot[c].to_numpy() for c in fold_cols])
    if correlations is None:
        return None
    mean_corr, min_corr = correlations
    return {
        "short_name": SHORT_NAMES[cs],
        "n_folds": len(fold_cols),
        "n_top_features": len(top_features),
        "mean_pairwise_rank_corr": mean_corr,
        "min_pairwise_rank_corr": min_corr,
    }


# %% [markdown]
# 若可用的完整折少于两个，或排名靠前的特征不足三个，则不显示此项诊断。

# %%
stability_rows = [
    entry for cs in IMPORTANCE_CASES if (entry := feature_rank_stability(cs)) is not None
]

stability_df = pl.DataFrame(stability_rows)
if stability_rows:
    print("Per-fold feature-rank stability for the top-10 GBM features per case study:")
else:
    print(
        "No case study cleared the bar for this diagnostic: it needs saved boosters, at "
        "least two complete folds and at least three features ranked in all of them."
    )
stability_df

# %%
if not stability_df.is_empty():
    most_stable = stability_df.sort("mean_pairwise_rank_corr", descending=True).row(0, named=True)
    least_stable = stability_df.sort("mean_pairwise_rank_corr").row(0, named=True)
    display(
        Markdown(
            f"**Computed feature stability.** Mean pairwise top-feature rank correlation spans "
            f"{least_stable['mean_pairwise_rank_corr']:+.2f} ({least_stable['short_name']}) to "
            f"{most_stable['mean_pairwise_rank_corr']:+.2f} ({most_stable['short_name']}). "
            "Treat this as a regime-stability diagnostic, not as model-performance inference."
        )
    )
else:
    display(
        Markdown(
            "**No stability figures**: the table above is empty, so there is no rank "
            "correlation to report."
        )
    )

# %% [markdown]
# <a id="7c-tabm-versus-gbm-versus-linear---three-way-picture"></a>
#
# ### 7c. TabM、GBM 与线性模型的三方比较
#
# TabM（Gorishniy 等，ICLR 2025）是一种采用秩一适配器的 MLP 集成，使用与 GBM 相同的平面特征矩阵。对于每个案例研究，分别在三个模型家族内部选出平均日 IC 最高的配置，并在主标签上并列展示。

# %%
tabm_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family="tabular_dl",
)

# %% [markdown]
# 覆盖情况的判定规则与前两个小节相同，只是从两个模型家族扩展到了三个。每个家族所选配置在本家族内部可比，但不一定能与其他家族的配置比较，因此仅当某家族覆盖的天数与该案例研究所选 GBM 配置相同时，才会显示该家族。由于数据框以 GBM 为基础构建，图表也按 GBM 排序，所以 GBM 是参照家族。不匹配的家族会记为 null 并在图中显示为空缺，与完全没有结果的家族处理方式相同。

# %%
three_way = (
    gbm_rank1.select(
        "case_study",
        "short_name",
        pl.col("ic_mean_daily").alias("gbm_ic"),
        pl.col("ic_n_days").alias("gbm_days"),
    )
    .join(
        linear_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("lin_ic"),
            pl.col("ic_n_days").alias("lin_days"),
        ),
        on="case_study",
        how="left",
    )
    .join(
        tabm_rank1.select(
            "case_study",
            pl.col("ic_mean_daily").alias("tabm_ic"),
            pl.col("ic_n_days").alias("tabm_days"),
        ),
        on="case_study",
        how="left",
    )
    .with_columns(
        lin_ic=pl.when(pl.col("lin_days") == pl.col("gbm_days"))
        .then(pl.col("lin_ic"))
        .otherwise(None),
        tabm_ic=pl.when(pl.col("tabm_days") == pl.col("gbm_days"))
        .then(pl.col("tabm_ic"))
        .otherwise(None),
    )
    .sort("gbm_ic", descending=True)
)

_lin_mismatch = pl.col("lin_days").is_not_null() & (pl.col("lin_days") != pl.col("gbm_days"))
_tabm_mismatch = pl.col("tabm_days").is_not_null() & (pl.col("tabm_days") != pl.col("gbm_days"))
coverage_masked = three_way.filter(_lin_mismatch | _tabm_mismatch)
# 按模型家族单元格计数，而不是按行计数：同一个案例研究可能在线性模型和 TabM 两处都不匹配，按行计数会将其误报为一次。
n_masked_cells = three_way.select((_lin_mismatch.sum() + _tabm_mismatch.sum()).alias("n")).item()
if not coverage_masked.is_empty():
    display(
        Markdown(
            f"**Masked for unequal coverage:** {n_masked_cells} case study/family "
            f"cells across {coverage_masked.height} case studies have a selection scored over "
            "a different number of days than the GBM selection, so they are left blank rather "
            "than plotted beside it."
        )
    )
    display(coverage_masked.select("short_name", "gbm_days", "lin_days", "tabm_days"))

print("Linear / GBM / TabM highest-validation-IC average daily IC per case study (primary label):")
display(
    three_way.select(
        "short_name",
        pl.col("lin_ic").round(4).alias("linear"),
        pl.col("gbm_ic").round(4).alias("gbm"),
        pl.col("tabm_ic").round(4).alias("tabm"),
        "gbm_days",
    )
)

# %%
fig, ax = plt.subplots(figsize=(11, 5))
cs_sorted = three_way["short_name"].to_list()
x = np.arange(len(cs_sorted))
width = 0.27
fam_colors = {
    "linear": COLORS["blue"],
    "gbm": COLORS["amber"],
    "tabm": COLORS["copper"],
}
ax.bar(
    x - width,
    three_way["lin_ic"].to_numpy(),
    width=width,
    color=fam_colors["linear"],
    label="Linear",
)
ax.bar(x, three_way["gbm_ic"].to_numpy(), width=width, color=fam_colors["gbm"], label="GBM")
ax.bar(
    x + width, three_way["tabm_ic"].to_numpy(), width=width, color=fam_colors["tabm"], label="TabM"
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_xticks(x)
ax.set_xticklabels(cs_sorted, rotation=35, ha="right")
ax.set_ylabel("Average daily IC")
ax.set_title("Highest validation IC by model family and case study")
ax.legend(frameon=False, fontsize=9, loc="best")
show_with_alt(
    fig,
    "Grouped bars of highest validation IC, one group per case study and one bar per "
    "model family, against a line at zero.",
)

# %% [markdown]
# 该比较会明确呈现两个方向上的覆盖情况：没有结果的模型家族仍为 null；所选配置的评分天数与并列 GBM 配置不同的家族也仍为 null。两者都不会用其他标签或不同验证区间的结果代替。

# %%
tabm_present = set(tabm_rank1["case_study"].to_list())
tabm_missing = [SHORT_NAMES[cs] for cs in CASE_STUDY_IDS if cs not in tabm_present]
tabm_mismatched = three_way.filter(
    pl.col("tabm_days").is_not_null() & (pl.col("tabm_days") != pl.col("gbm_days"))
)["short_name"].to_list()
tabm_above_gbm = three_way.filter(pl.col("tabm_ic") > pl.col("gbm_ic"))["short_name"].to_list()
display(
    Markdown(
        f"**Computed three-family reading.** TabM has no result for "
        f"{', '.join(tabm_missing) or 'no case study'}, and is masked for unequal coverage "
        f"in {', '.join(tabm_mismatched) or 'no case study'}. Among the rows where both "
        "families were scored over the same number of days, TabM's point estimate exceeds "
        f"GBM for {', '.join(tabm_above_gbm) or 'none'}."
    )
)

# %% [markdown]
# <a id="8-cross-cs-takeaways"></a>
#
# ## 8. 跨案例研究要点
#
# 以下综合结果根据选定的预测哈希值及其完整折面板计算。

# %%
if delta_primary.is_empty():
    delta_takeaway = (
        "- No case study has a selected GBM and a selected Linear configuration scored over the same number of "
        "days, so there is no matched primary-label comparison to summarize.\n"
    )
else:
    top_delta = delta_primary.row(0, named=True)
    delta_takeaway = (
        f"- GBM has the higher average-daily-IC point estimate in {n_positive} of "
        f"{delta_primary.height} matched-coverage primary-label comparisons.\n"
        f"- The largest GBM-minus-linear point estimate is {top_delta['short_name']} "
        f"at {top_delta['delta']:+.4f}; family differences remain descriptive without a "
        "registered daily paired-difference estimator.\n"
    )
display(
    Markdown(
        "**Key takeaways**\n\n"
        + delta_takeaway
        + f"- {len(HORIZON_EXCLUSIONS)} ambiguous optional family-horizon cells are excluded "
        "rather than selected arbitrarily.\n"
        f"- TabM exceeds GBM on {len(tabm_above_gbm)} comparable rows; missing TabM coverage "
        "remains null rather than being substituted.\n\n"
        "**Next**: Ch13 extends the comparison with temporal deep-learning architectures; "
        "Ch14 adds latent-factor models on qualifying panels."
    )
)
