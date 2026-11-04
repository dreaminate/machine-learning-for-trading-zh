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
# <a id="what-the-architectures-did-across-the-books-case-studies"></a>
#
# # 各种架构在本书案例研究中的表现
#
# **Docker 镜像**：`ml4t`
#
# 本章的每个 notebook 都在一个面板的一次切分上演示某种架构，并各自指出单次切分无法对架构进行排名。这个 notebook 才真正提出排名问题。它读取注册表——包含深度学习流程所覆盖案例研究的 walk-forward 运行结果——并比较 LSTM、NLinear、TSMixer、TCN 和 PatchTST 彼此之间的表现，以及它们与第 11 章线性基线、第 12 章梯度提升模型和表格网络 TabM 的表现。
#
# 此处不会训练任何模型。所有数值都来自已经完成的运行，因此这里是本章唯一进行跨数据集比较的位置；各案例研究的详细分析则位于 `case_studies/{cs}/11_model_analysis.py`。
#
# **阅读时要记住两点。** 每项比较仅纳入覆盖相同折数和相同天数的配置，避免某个模型仅凭评估窗口更容易或更短而占优。其次，各折结果的分布只是对这些折的描述，并非置信区间——日 IC 的 HAC 区间才是不确定性估计，小提琴图并不是。
#
# **学习目标**
#
# - 解读带 HAC 95% 区间的日均 Spearman IC，并说明该区间涵盖和不涵盖什么。
# - 检查各架构与各案例研究的覆盖图，先留意哪些单元格为空，再查看有结果的单元格。
# - 将各折分布、检查点轨迹和 conformal 覆盖率视为运行诊断，而非模型得分。
# - 在共享时间戳上比较深度学习与最强表格模型家族，并说明为何点估计差异并非统计检验。
# - 将每种架构归入相应类别——循环、MLP 类、卷积、注意力——并考察类别能否比单个模型更好地解释结果。
#
# **书中对应内容**：第 13.7 节（实践框架）和第 13.9 节（案例研究洞察）。
#
# **预备条件**：每个案例研究的各架构训练 notebook（`dl_lstm.py`、`dl_nlinear.py`、`dl_tsmixer.py`、`dl_tcn.py`、`dl_patchtst.py`）已将 `deep_learning` 家族的运行结果写入各自的 `run_log/registry.db`。线性模型、GBM 和 TabM 基线来自第 11–12 章的流程。

# %%
"""案例研究洞察：汇总各案例研究的深度学习注册表结果。"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ml4t.diagnostic 会通过 dlopen 加载 cudart；先加载 torch，可使其捆绑的 CUDA
# runtime 优先使用。与 case_studies/utils/model_analysis.py 中的优先级处理方式相同。
import torch  # noqa: F401
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# %%
from case_studies.utils.analytics import (
    CASE_STUDY_IDS,
    DATASET_META,
    PRIMARY_LABELS,
    SHORT_NAMES,
)
from case_studies.utils.insight_chapter import (
    RegistrySelectionError,
    collect_checkpoint_fold_trajectories,
    collect_fold_ic_per_cs,
    collect_grid_per_cs,
    collect_multi_label_per_cs,
    collect_rank1_per_cs,
    compare_ic_on_shared_timestamps,
    conformal_coverage_for_selected_prediction,
    plot_cross_cs_forest,
    plot_multi_label_horizon,
    plot_per_fold_violin,
)
from case_studies.utils.model_analysis import (
    load_daily_metrics_series,
    load_metrics_from_registry,
)
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_with_alt

# %% [markdown]
# 此处仅按具体消息和模块屏蔽一条警告，而非使用全局过滤器。指定 `by` 分组后，polars 无法验证数据框是否已排序，因此每次分组 `join_asof` 都会发出提示。`case_studies/utils/conformal.py` 会在每次连接前按实体和步数自行排序，正好满足警告所指的前置条件；因此，该警告只表示 polars 无法执行这一检查，并非实际问题。该模块或其他位置产生的所有其他警告仍会输出。

# %%
warnings.filterwarnings(
    "ignore",
    message="Sortedness of columns cannot be checked",
    category=UserWarning,
    module=r".*case_studies\.utils\.conformal",
)

# %% tags=["parameters"]
SEED = 42
FAMILY = "deep_learning"
TABULAR_BASELINES = ("linear", "gbm", "tabular_dl")
CONFORMAL_LEVEL = 0.90

# %%
set_global_seeds(SEED)


# %% [markdown]
# **架构辅助函数**：将注册表中的 `config_name` 映射为所有下游表格和图形使用的显示名称，使四种 LSTM 变体合并为单个 `LSTM` 行，并保持各架构网格一致。


# %%
def architecture(config_name: str) -> str:
    """深度学习配置的显示名称（各 LSTM 变体统一显示为 'LSTM'）。"""
    if config_name.startswith("lstm"):
        return "LSTM"
    return {"nlinear": "NLinear", "tsmixer": "TSMixer", "tcn": "TCN", "patchtst": "PatchTST"}.get(
        config_name,
        config_name.upper(),
    )


# %% [markdown]
# 架构类别用于汇总比较，完整网格加载器则明确保留缺失的架构。

# %%
ARCH_CLASS = {
    "LSTM": "recurrent",
    "NLinear": "MLP-style",
    "TSMixer": "MLP-style",
    "TCN": "convolutional",
    "PatchTST": "attention",
}

dl_grid = collect_grid_per_cs(
    CASE_STUDY_IDS,
    FAMILY,
)


# %% [markdown]
# 下方每项比较都只对覆盖相同折数和相同天数的配置进行排名，避免某个模型仅凭评估窗口更短或更容易而占优。

# %% [markdown]
# <a id="1-scope-and-coverage"></a>
#
# ## 1. 范围与覆盖情况
#
# 各案例研究中的深度学习网格并不相同——并非每种架构都会在每个面板上训练，而且美国公司特征（月度横截面）完全没有深度学习家族。主要指标是各案例研究主标签的日均 Spearman IC 及其 HAC 95% 置信区间（`prediction_metrics.ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi`、`ic_t_hac`）。同时载入线性基线（第 11 章）、GBM（第 12 章）和 TabM（`tabular_dl`，第 12 章），以便计算 §5 中的差值。

# %%
coverage_rows = []
for cs in CASE_STUDY_IDS:
    primary = PRIMARY_LABELS[cs]
    dl = dl_grid.filter(pl.col("case_study") == cs)
    if dl.is_empty():
        coverage_rows.append(
            {
                "case_study": SHORT_NAMES[cs],
                "primary_label": primary,
                "dl_archs": "-",
                "n_dl_configs": 0,
            }
        )
        continue
    archs = sorted({architecture(c) for c in dl["config_name"].unique().to_list()})
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[cs],
            "primary_label": primary,
            "dl_archs": ", ".join(archs),
            "n_dl_configs": dl["config_name"].n_unique(),
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
print("DL architecture coverage per case study (primary label):")
coverage_df

# %%
# 主标签上的架构 × 案例研究覆盖矩阵
all_archs_sorted = ["LSTM", "NLinear", "TSMixer", "TCN", "PatchTST"]
avail_rows = []
for cs in CASE_STUDY_IDS:
    dl = dl_grid.filter(pl.col("case_study") == cs)
    if dl.is_empty():
        for arch in all_archs_sorted:
            avail_rows.append({"short_name": SHORT_NAMES[cs], "architecture": arch, "ic": None})
        continue
    by_arch = (
        dl.with_columns(
            architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8)
        )
        # 本 notebook 的所有 group_by 都设置 maintain_order：polars 不会在 group_by 后保留输入顺序，
        # 因此即使底层数据相同，五个渲染单元——两张表和三个列出案例研究名称的计算句子——也会在不同运行中顺序变化。
        # 数值本身并未变化，这使问题难以察觉：真实数值变化和单纯重排在 diff 中看起来相同。
        .group_by("architecture", maintain_order=True)
        .agg(pl.col("ic_mean_daily").max().alias("ic"))
    )
    arch_to_ic = dict(by_arch.iter_rows())
    for arch in all_archs_sorted:
        avail_rows.append(
            {
                "short_name": SHORT_NAMES[cs],
                "architecture": arch,
                "ic": arch_to_ic.get(arch),
            }
        )

avail_df = pl.DataFrame(avail_rows)
avail_pivot = avail_df.pivot(index="short_name", on="architecture", values="ic").sort("short_name")
print(
    "Highest-IC DL configuration per (case study × architecture) at the primary label "
    "(blank = no run eligible for the comparison):"
)
avail_pivot.select(["short_name", *all_archs_sorted])

# %% [markdown]
# 架构覆盖情况根据完整日期且折数完全一致的候选项计算。缺失的模型家族仍保持缺失，不会用时间跨度较短或已过期的候选项填补。

# %%
architecture_coverage = (
    dl_grid.with_columns(
        architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8)
    )
    .group_by("architecture", maintain_order=True)
    .agg(n_case_studies=pl.col("case_study").n_unique())
    # 并列时按名称排序。NLinear 和 LSTM 的覆盖案例数都是 8，TCN 和 PatchTST 都是 3；
    # `sort` 不会保留并列行的输入顺序，因此若不这样处理，表格、图表柱形顺序以及据此生成的句子都会在运行间发生变化。
    .sort(["n_case_studies", "architecture"], descending=[True, False])
)
missing_dl = [
    SHORT_NAMES[cs] for cs in CASE_STUDY_IDS if cs not in set(dl_grid["case_study"].to_list())
]
display(
    Markdown(
        "**Computed coverage.** "
        f"{dl_grid['case_study'].n_unique()} of {len(CASE_STUDY_IDS)} case studies have a "
        f"complete DL candidate; missing: {', '.join(missing_dl) or 'none'}."
    )
)
architecture_coverage

# %% [markdown]
# <a id="2-cross-cs-forest-of-highest-ic-dl-configurations"></a>
#
# ## 2. 各案例研究中 IC 最高的深度学习配置森林图
#
# 对每个有深度学习覆盖的案例研究，绘制其主标签上日均 IC 最高的架构和配置，并显示 HAC 95% 置信区间。实心标记表示 $|t_{HAC}| > 2$（置信区间不含零）；空心标记表示置信区间与零重叠。

# %%
dl_rank1 = collect_rank1_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
)
dl_rank1_display = dl_rank1.with_columns(
    architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
)
print("Highest-IC DL configuration per case study (primary label, average daily IC ± HAC 95 % CI):")
dl_rank1_display.select(
    "short_name",
    "label",
    "architecture",
    "config_name",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_ci_lo").round(4).alias("ci_lo"),
    pl.col("ic_ci_hi").round(4).alias("ci_hi"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
    pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
)

# %%
fig, forest_ax = plot_cross_cs_forest(
    dl_rank1,
    family=FAMILY,
    title="Highest-IC DL per case study, average daily IC with HAC 95 % CI",
)
forest_ax.set_xlabel("Average daily IC (HAC 95 % CI)")
show_with_alt(
    fig,
    "A forest plot, one row per case study, ordered so the largest value is at the top. Each row "
    "is a horizontal HAC 95 percent interval around the daily-pooled IC of that case study's "
    "highest-IC deep-learning configuration, with a dashed vertical line at zero. The marker is "
    "filled where the absolute HAC t-statistic exceeds two and hollow where it does not; the "
    "legend gives that distinction.",
)

# %%
n_dl_total = dl_rank1.height
n_sig = int((dl_rank1["ic_t_hac"].abs() > 2.0).sum())
print(f"DL CI excludes zero ({{|t_HAC|>2}}) on {n_sig} of {n_dl_total} DL-covered case studies.")

# %%
dl_clear_names = dl_rank1.filter(pl.col("ic_t_hac").abs() > 2)["short_name"].to_list()
dl_overlap_names = dl_rank1.filter(pl.col("ic_t_hac").abs() <= 2)["short_name"].to_list()
display(
    Markdown(
        f"**Computed DL inference.** The HAC interval excludes zero for {len(dl_clear_names)} "
        f"of {dl_rank1.height} selected rows ({', '.join(dl_clear_names) or 'none'}) and "
        f"overlaps zero for {', '.join(dl_overlap_names) or 'none'}."
    )
)

# %% [markdown]
# <a id="3-within-family-comparison"></a>
#
# ## 3. 同一模型家族内的比较
#
# 三个小节依次考察架构网格：各案例研究中不同架构的最高 IC（3a）、各架构取得最高 IC 的汇总次数（3b），以及各案例研究最高 IC 配置的逐检查点 IC 轨迹（3c）。

# %% [markdown]
# <a id="3a-architecture--case-study-heatmap"></a>
#
# ### 3a. 架构 × 案例研究热力图
#
# 对每个案例研究，以热力图单元格显示各架构达到的最高 IC。空白单元格表示没有符合条件的运行，可能有两种情况：该架构从未在此案例研究上训练，或虽然训练过，但其运行未覆盖与该行其他配置相同的折数和天数。两者都是覆盖情况，而非低分，因此保留空白，不进行填充。

# %%
arch_cols = all_archs_sorted
cs_labels = avail_pivot["short_name"].to_list()
matrix_values = avail_pivot.select(arch_cols).to_numpy()

fig, ax = plt.subplots(figsize=(7.5, 4.5))
finite_vals = matrix_values[np.isfinite(matrix_values.astype(float))]
vmax = float(np.nanmax(np.abs(finite_vals))) if finite_vals.size else 0.05
masked = np.ma.array(matrix_values.astype(float), mask=~np.isfinite(matrix_values.astype(float)))
cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
cmap.set_bad(color=COLORS["silver_muted"])
im = ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(np.arange(len(arch_cols)))
ax.set_xticklabels(arch_cols)
ax.set_yticks(np.arange(len(cs_labels)))
ax.set_yticklabels(cs_labels)
for i in range(len(cs_labels)):
    for j in range(len(arch_cols)):
        v = matrix_values[i, j]
        if v is not None and np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:+.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color=COLORS["silver"] if abs(v) > 0.6 * vmax else COLORS["neutral"],
            )
        else:
            ax.text(j, i, "-", ha="center", va="center", fontsize=8, color=COLORS["silver_muted"])
ax.set_title("Highest-IC DL configuration per (case study × architecture)")
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Average daily IC")
show_with_alt(
    fig,
    "A heatmap with one row per case study and one column per architecture, on a diverging colour "
    "scale centred at zero and symmetric about the largest absolute value present. Each cell is "
    "the highest daily IC that architecture reached on that case study, printed in the cell "
    "as well as shaded; greyed-out cells are pairs with no run eligible for the comparison, "
    "whether because the architecture was not trained there or because its runs did not "
    "cover the same folds and days. A colour bar gives the scale.",
)

# %%
leader_text = ", ".join(
    f"{row['short_name']}: {row['architecture']}"
    for row in dl_rank1_display.sort("short_name").iter_rows(named=True)
)
display(
    Markdown(
        f"**Highest-IC architecture per case study.** {leader_text}. Blank heatmap cells are "
        "coverage gaps, and they are counted as such rather than as a low score."
    )
)

# %% [markdown]
# <a id="3b-aggregate-which-architecture-achieves-the-highest-ic-most-often"></a>
#
# ### 3b. 汇总：哪种架构最常取得最高 IC
#
# 在具有深度学习覆盖的案例研究中，各架构在主标签上取得最高 IC 的次数分别是多少？柱形上同时标注了该架构取得最高 IC 的案例研究的平均 IC（上表还列出了这些案例研究中的最小值和最大值）；幅度与次数同样重要。

# %%
arch_top_counts = (
    dl_rank1_display.group_by("architecture", maintain_order=True)
    .agg(
        n_cs_with_highest_ic=pl.col("case_study").len(),
        ic_mean=pl.col("ic_mean_daily").mean(),
        ic_min=pl.col("ic_mean_daily").min(),
        ic_max=pl.col("ic_mean_daily").max(),
    )
    .sort(["n_cs_with_highest_ic", "architecture"], descending=[True, False])
)
print("Architecture achieving the highest IC at the primary label (count across DL-covered CSs):")
arch_top_counts

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.bar(
    arch_top_counts["architecture"].to_list(),
    arch_top_counts["n_cs_with_highest_ic"].to_list(),
    color=COLORS["blue"],
)
ax.set_xlabel("Architecture")
ax.set_ylabel("Winning case studies")
ax.set_title("DL architectures achieving the highest IC per case study (count)")
ax.set_ylim(0, float(arch_top_counts["n_cs_with_highest_ic"].max()) + 0.6)
for i, (n, ic) in enumerate(
    zip(
        arch_top_counts["n_cs_with_highest_ic"].to_list(),
        arch_top_counts["ic_mean"].to_list(),
    )
):
    ax.text(i, n + 0.1, f"IC={ic:+.3f}", ha="center", fontsize=9)
show_with_alt(
    fig,
    "A bar chart with one bar per deep-learning architecture, its height the number of case "
    "studies where that architecture reached the highest IC, sorted from most to fewest. Each bar "
    "is annotated above with the mean IC across those case studies, so a tall bar built on small "
    "ICs is visible as such.",
)

# %%
architecture_count_text = ", ".join(
    f"{row['architecture']}: {row['n_cs_with_highest_ic']}"
    for row in arch_top_counts.iter_rows(named=True)
)
display(
    Markdown(
        f"**Computed architecture counts.** {architecture_count_text}. Counts describe the "
        "point-estimate leaders; they do not establish superiority across panels."
    )
)

# %% [markdown]
# <a id="3c-checkpoint-dynamics"></a>
#
# ### 3c. 检查点动态
#
# 对每个案例研究中 IC 最高的深度学习配置，绘制逐检查点（epoch）的 IC 轨迹，并叠加各折之间的四分位距（IQR）区间。曲线出现峰值，说明提前停止能发挥明显作用；曲线平坦，则表明在当前预算内优化过程较为平稳。

# %%
checkpoint_folds = collect_checkpoint_fold_trajectories(dl_rank1)
ckpt_df = (
    checkpoint_folds.group_by(
        ["short_name", "config_name", "checkpoint_value"], maintain_order=True
    )
    .agg(
        ic_median=pl.col("ic").median(),
        ic_q25=pl.col("ic").quantile(0.25),
        ic_q75=pl.col("ic").quantile(0.75),
    )
    .filter(pl.col("checkpoint_value").is_not_null())
    .with_columns(
        architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
    )
    .sort(["short_name", "checkpoint_value"])
)

# %%
if not ckpt_df.is_empty():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    palette = ml4t_palette(5, categorical=True)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    line_styles = ["-", "--", "-.", ":"]
    cs_sorted = sorted(ckpt_df["short_name"].unique().to_list())
    for i, cs in enumerate(cs_sorted):
        sub = ckpt_df.filter(pl.col("short_name") == cs).sort("checkpoint_value")
        x = sub["checkpoint_value"].to_numpy()
        med = sub["ic_median"].to_numpy()
        q25 = sub["ic_q25"].to_numpy()
        q75 = sub["ic_q75"].to_numpy()
        color = palette[i % len(palette)]
        arch = sub["architecture"].to_list()[0]
        ax.fill_between(x, q25, q75, color=color, alpha=0.10)
        ax.plot(
            x,
            med,
            color=color,
            marker=markers[i],
            linestyle=line_styles[i % len(line_styles)],
            label=f"{cs} ({arch})",
            linewidth=1.6,
            markersize=4,
            alpha=0.9,
        )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_xlabel("Training epoch (checkpoint)")
    ax.set_ylabel("Per-fold IC median (IQR band)")
    ax.set_title("Checkpoint dynamics for the highest-IC DL configuration per case study")
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    show_with_alt(
        fig,
        "One set of axes carrying a line per case study: the per-fold median IC against the "
        "training epoch of the saved checkpoint, each line shaded with its interquartile band and "
        "drawn in its own colour, marker and dash pattern. A dashed horizontal line marks zero, "
        "and the legend names each case study with its architecture.",
    )
else:
    print("No DL checkpoint data available.")

# %%
trajectory_peaks = (
    ckpt_df.sort("ic_median", descending=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .select("short_name", "architecture", "checkpoint_value", "ic_median")
    .sort(["checkpoint_value", "short_name"])
)
peak_text = ", ".join(
    f"{row['short_name']}: {int(row['checkpoint_value'])}"
    for row in trajectory_peaks.iter_rows(named=True)
)
display(Markdown(f"**Computed checkpoint peaks.** Selected median-IC peaks occur at {peak_text}."))

# %% [markdown]
# <a id="4-stability-and-uncertainty"></a>
#
# ## 4. 稳定性与不确定性
#
# 日均 IC 及其 HAC 置信区间是主要指标；逐折 IC 用于诊断稳定性，conformal 覆盖率用于诊断校准情况。

# %% [markdown]
# <a id="4a-per-fold-ic-distribution"></a>
#
# ### 4a. 逐折 IC 分布
#
# 对每个有深度学习覆盖的案例研究，以箱线图叠加散点展示最高 IC 配置的逐折 IC 分布，并按主要 IC 从左到右排序。

# %%
dl_fold = collect_fold_ic_per_cs(dl_rank1)
dl_fold_summary = (
    dl_fold.group_by(["case_study", "short_name"], maintain_order=True)
    .agg(
        n_folds=pl.col("ic").count(),
        median=pl.col("ic").median(),
        std=pl.col("ic").std(),
        pct_positive=(pl.col("ic") > 0).mean(),
    )
    .sort("median", descending=True)
)
print("Per-fold IC summary for the highest-IC DL configuration (primary label):")
dl_fold_summary

# %%
order = dl_rank1.sort("ic_mean_daily", descending=True)["short_name"].to_list()
fig, _ = plot_per_fold_violin(
    dl_fold,
    order=order,
    title="Per-fold IC of the highest-IC DL configuration, primary label",
)
show_with_alt(
    fig,
    "A box plot with one box per case study, ordered by average daily IC, showing the "
    "distribution of per-fold Spearman ICs for that case study's highest-IC deep-learning "
    "configuration. Every individual fold is also drawn as a semi-transparent point over its box, "
    "and a dashed horizontal line marks zero.",
)

# %% [markdown]
# 各折汇总值仅用于诊断稳定性。统计推断仍基于按时间顺序排列的日 IC 序列，而非少量折汇总值。

# %%
positive_majority = dl_fold_summary.filter(pl.col("pct_positive") > 0.5)["short_name"].to_list()
display(
    Markdown(
        f"**Computed fold diagnostic.** {len(positive_majority)} of "
        f"{dl_fold_summary.height} selected DL rows have a positive-fold majority: "
        f"{', '.join(positive_majority) or 'none'}."
    )
)

# %% [markdown]
# <a id="4b-cross-fitted-oof-fold-calibration-at-the-90--nominal-level"></a>
#
# ### 4b. 90% 名义水平下的交叉拟合 OOF 折校准
#
# 此处测量的区间宽度供 `conformal_weighted` 资产配置器用于确定仓位大小：对截至 `t - h` 时已知的每个残差按标的进行校准；其中 `h` 是数据步数上的仓位时滞，即 `max(1, label horizon)`。即使预测期限为零，时滞也至少为一步，因为作出仓位决策时，记录结果的行尚未出现。若某个标的自身的残差数量不足，则回退到基于所有标的合并计算的分位数。绝对残差落在该半宽以内时，决策即视为覆盖。
# 校准良好的深度学习信号应位于对角线附近（实证覆盖率 = 名义水平）；点位于对角线下方表示区间过窄，位于上方则表示区间过宽。每个案例研究的区间宽度以相应结果的标准差为单位报告，使交易收益量级不同的案例研究仍可比较。
#
# 应将此图视为残差离散程度的诊断，而非覆盖率保证。Split conformal 的有限样本覆盖要求校准残差与评估残差可交换，而收益残差并不可交换；此外，每个 OOF 折可能来自不同的拟合模型，资产配置流程也不会读取区间或覆盖水平。

# %%
conformal_rows = []
conformal_unavailable = []
for selected in dl_rank1.iter_rows(named=True):
    cs = selected["case_study"]
    try:
        df = conformal_coverage_for_selected_prediction(selected)
    except RegistrySelectionError as error:
        if "fewer than 30 rows" not in str(error):
            raise
        conformal_unavailable.append(SHORT_NAMES[cs])
        continue
    sub = df.filter(pl.col("nominal_level") == CONFORMAL_LEVEL)
    if sub.is_empty():
        continue
    r = sub.row(0, named=True)
    conformal_rows.append(
        {
            "short_name": SHORT_NAMES[cs],
            "config_name": r["config_name"],
            "architecture": architecture(r["config_name"]),
            "nominal_level": r["nominal_level"],
            "empirical_coverage": r["empirical_coverage"],
            "interval_width_frac_std": r["mean_interval_width_frac_std"],
            "n_test": r["n_test"],
        }
    )

conformal_df = pl.DataFrame(conformal_rows).sort("short_name")
print(
    f"Cross-fitted OOF calibration at the {CONFORMAL_LEVEL:.0%} nominal level; "
    f"insufficient rows: {', '.join(conformal_unavailable) or 'none'}"
)
conformal_df.select(
    "short_name",
    "architecture",
    pl.col("empirical_coverage").round(3).alias("empirical_cov"),
    pl.col("interval_width_frac_std").round(3).alias("width_frac_std"),
    "n_test",
)


# %%
def label_placements(x: np.ndarray, y: np.ndarray) -> list[tuple[int, int, str]]:
    """为每个数据点的标签设置偏移量（单位为点）和水平对齐方式。

    默认将标签放在标记右侧。若两个坐标轴上相邻的数据点彼此接近，则让两个标签交替放在左右两侧：当多个案例研究的覆盖率区间很窄时，纵向堆叠会导致标签重叠；而逐个向上推高标签，则会使最上方标签超出坐标轴。
    """
    order = sorted(range(len(y)), key=lambda i: y[i])
    y_span = float(np.ptp(y)) or 1.0
    x_span = float(np.ptp(np.log10(x))) or 1.0
    placements: list[tuple[int, int, str]] = [(8, 4, "left")] * len(y)
    side = 0
    for rank, index in enumerate(order):
        if rank:
            previous = order[rank - 1]
            close = abs(y[index] - y[previous]) / y_span < 0.12 and (
                abs(np.log10(x[index]) - np.log10(x[previous])) / x_span < 0.25
            )
            side = 1 - side if close else 0
        placements[index] = (8, 4, "left") if side == 0 else (-8, 4, "right")
    return placements


# %% [markdown]
# 完整校准图在同一个渲染单元格中组装。水平参考线表示名义目标，而非性能阈值。


# %%
def plot_conformal_coverage(conformal_df: pl.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 6))
    emp = conformal_df["empirical_coverage"].to_numpy()
    width = conformal_df["interval_width_frac_std"].to_numpy()
    names = conformal_df["short_name"].to_list()
    gap = np.abs(emp - CONFORMAL_LEVEL)
    cmap = LinearSegmentedColormap.from_list(
        "ml4t_calibration_gap", [COLORS["silver_muted"], COLORS["amber"]]
    )
    sc = ax.scatter(
        width,
        emp,
        s=90,
        edgecolor=COLORS["silver"],
        c=gap,
        cmap=cmap,
        vmin=0.0,
        vmax=max(0.01, float(gap.max())),
    )
    for (dx, dy, ha), name, xv, yv in zip(
        label_placements(width, emp), names, width, emp, strict=True
    ):
        ax.annotate(name, (xv, yv), textcoords="offset points", xytext=(dx, dy), ha=ha)
    ax.axhline(
        CONFORMAL_LEVEL,
        color=COLORS["neutral"],
        linestyle="--",
        label=f"Nominal {CONFORMAL_LEVEL:.0%}",
    )
    ax.set_xscale("log")
    ax.margins(x=0.25, y=0.12)
    ax.set_xlabel(
        "Mean interval width, as a fraction of the outcome standard deviation over the "
        "same rows (log scale)"
    )
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Cross-fitted out-of-fold calibration at the {CONFORMAL_LEVEL:.0%} level")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.04, label="Absolute coverage gap")
    return fig


# %%
if not conformal_df.is_empty():
    fig = plot_conformal_coverage(conformal_df)
    show_with_alt(
        fig,
        "A scatter with one labelled point per case study: empirical coverage on the vertical "
        "axis against mean interval width on the horizontal, on a logarithmic scale, the width "
        "divided by the standard deviation of the outcomes over the same evaluated rows so that "
        "case studies trading different return magnitudes stay comparable. A dashed horizontal "
        "line marks the nominal coverage level, so vertical distance from it is the calibration "
        "error, and each point is shaded by the absolute size of that error against a colour "
        "bar.",
    )

# %%
if not conformal_df.is_empty():
    conformal_gap = conformal_df.with_columns(
        gap=(pl.col("empirical_coverage") - pl.col("nominal_level")).abs()
    ).sort("gap", descending=True)
    furthest = conformal_gap.row(0, named=True)
    nearest = conformal_gap.sort("gap").row(0, named=True)
    display(
        Markdown(
            f"**Computed conformal diagnostic.** The nearest panel to nominal is "
            f"{nearest['short_name']} ({nearest['empirical_coverage']:.3f}); the furthest is "
            f"{furthest['short_name']} ({furthest['empirical_coverage']:.3f}). The oldest OOF "
            "fold supplies calibration state and later OOF folds come from different fits, so "
            "this diagnostic is not a same-model conformal or operational coverage guarantee."
        )
    )

# %% [markdown]
# <a id="5-dl-versus-tabular-baselines"></a>
#
# ## 5. 深度学习与表格基线比较
#
# 深度学习模型进入一个竞争激烈的领域：对每个案例研究，都与线性模型、GBM 和 TabM 中 IC 最高的表格配置比较。所选模型会在评估时间戳的精确交集上重新评分。Notebook 不会根据少量折汇总值推断不确定性。


# %%
def family_rank1_collect(family: str) -> pl.DataFrame:
    df = collect_rank1_per_cs(
        CASE_STUDY_IDS,
        family=family,
    )
    if df.is_empty():
        return pl.DataFrame()
    return df.select(
        "case_study",
        "short_name",
        "config_name",
        "prediction_hash",
        "training_hash",
        "ic_n_days",
        pl.col("ic_mean_daily").alias(f"{family}_ic"),
    )


# %% [markdown]
# 对每个表格模型家族使用相同的完整覆盖选择器，再为每个案例研究选出点估计最高的配置。

# %%
linear_rank1 = family_rank1_collect("linear")
gbm_rank1 = family_rank1_collect("gbm")
tabm_rank1 = family_rank1_collect("tabular_dl")

# %%
ic_lookup = {
    "linear": linear_rank1,
    "gbm": gbm_rank1,
    "tabular_dl": tabm_rank1,
}


def dl_tabular_delta(cs: str) -> dict | None:
    """将选定的深度学习记录与最强表格模型家族记录进行比较。"""
    dl_row = dl_rank1.filter(pl.col("case_study") == cs)
    if dl_row.is_empty():
        return None
    selected_dl = dl_row.row(0, named=True)
    family_rows = {}
    for fam in TABULAR_BASELINES:
        sub = ic_lookup[fam].filter(pl.col("case_study") == cs)
        if not sub.is_empty():
            family_rows[fam] = sub.row(0, named=True)
    if not family_rows:
        return None
    best_fam = max(family_rows, key=lambda family: family_rows[family][f"{family}_ic"])
    best_row = family_rows[best_fam]
    dl_daily = load_daily_metrics_series(cs, selected_dl["prediction_hash"])
    baseline_daily = load_daily_metrics_series(cs, best_row["prediction_hash"])
    if dl_daily.is_empty() or baseline_daily.is_empty():
        return None
    matched = compare_ic_on_shared_timestamps(dl_daily, baseline_daily)
    return {
        "case_study": cs,
        "short_name": SHORT_NAMES[cs],
        "dl_arch": architecture(selected_dl["config_name"]),
        "dl_ic": matched["left_ic"],
        "dl_prediction_hash": selected_dl["prediction_hash"],
        "best_baseline_family": best_fam,
        "best_baseline_ic": matched["right_ic"],
        "baseline_prediction_hash": best_row["prediction_hash"],
        "matched_timestamps": matched["n_timestamps"],
        "delta": matched["left_ic"] - matched["right_ic"],
    }


# %% [markdown]
# 比较时从每个模型家族中选取覆盖完整的记录，再根据双方共享的评估时间戳计算点估计。该表不会估计模型之间差值的不确定性。

# %%
delta_rows = [entry for cs in CASE_STUDY_IDS if (entry := dl_tabular_delta(cs)) is not None]

delta_df = pl.DataFrame(delta_rows).sort("delta", descending=True)
print("DL minus highest-IC full-coverage tabular baseline on shared timestamps (primary label):")
delta_df.select(
    "short_name",
    "dl_arch",
    "best_baseline_family",
    pl.col("dl_ic").round(4).alias("dl"),
    pl.col("best_baseline_ic").round(4).alias("base"),
    pl.col("delta").round(4),
    "matched_timestamps",
    "dl_prediction_hash",
    "baseline_prediction_hash",
)

# %% [markdown]
# <a id="5a-dl-versus-highest-ic-tabular-baseline---scatter"></a>
#
# ### 5a. 深度学习与 IC 最高的表格基线：散点图
#
# 散点图以 IC 最高的表格基线为横轴，以 IC 最高的深度学习配置为纵轴，每个案例研究对应一个点。点位于对角线上方，表示深度学习优于 IC 最高的表格基线；点位于下方，则表示表格基线优于深度学习信号。标记形状表示所选表格模型家族，颜色仅表示点估计差异的方向。

# %%
fam_marker = {"linear": "o", "gbm": "s", "tabular_dl": "D"}


def add_scatter_points(ax: plt.Axes, delta_df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    xs = delta_df["best_baseline_ic"].to_numpy()
    ys = delta_df["dl_ic"].to_numpy()
    rows = zip(
        xs,
        ys,
        delta_df["short_name"],
        delta_df["dl_arch"],
        delta_df["best_baseline_family"],
        strict=False,
    )
    for x, y, name, arch, family in rows:
        ax.scatter(
            x,
            y,
            s=90,
            marker=fam_marker[family],
            facecolor=COLORS["positive"] if y > x else COLORS["negative"],
            edgecolor=COLORS["blue"],
            linewidth=1.4,
        )
        ax.annotate(f"{name} ({arch})", (x, y), textcoords="offset points", xytext=(8, 4))
    return xs, ys


# %% [markdown]
# 统一坐标尺度和相等线使点估计比较更易解读，同时不会暗示存在配对不确定性估计。


# %%
def format_scatter_axes(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray) -> None:
    lo = float(min(np.min(xs), np.min(ys))) - 0.005
    hi = float(max(np.max(xs), np.max(ys))) + 0.005
    ax.plot([lo, hi], [lo, hi], color=COLORS["neutral"], linestyle="--")
    ax.axhline(0, color=COLORS["silver_muted"], linewidth=0.5)
    ax.axvline(0, color=COLORS["silver_muted"], linewidth=0.5)
    ax.set_xlabel("Selected tabular baseline IC on shared timestamps")
    ax.set_ylabel("Selected DL IC on shared timestamps")
    ax.set_title("DL vs highest-IC tabular baseline on shared timestamps")


# %% [markdown]
# 标记形状表示所选表格模型家族；填充颜色仅表示观察到的差异方向。


# %%
def scatter_legend_elements() -> list[Line2D]:
    family_labels = {"linear": "Linear", "gbm": "GBM", "tabular_dl": "TabM"}
    elements = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color=COLORS["silver"],
            markerfacecolor=COLORS["silver_muted"],
            markeredgecolor=COLORS["blue"],
            markersize=9,
            label=f"Highest-IC tabular = {family_labels[family]}",
        )
        for family, marker in fam_marker.items()
    ]
    for color, label in [
        (COLORS["positive"], "DL point estimate > tabular"),
        (COLORS["negative"], "DL point estimate < tabular"),
    ]:
        elements.append(Line2D([0], [0], marker="o", color=color, label=label))
    elements.append(Line2D([0], [0], color=COLORS["neutral"], linestyle="--", label="DL = tabular"))
    return elements


# %% [markdown]
# 只有在所有绘图辅助函数定义完毕后，才创建图形。

# %%
fig, ax = plt.subplots(figsize=(8.5, 6.5))
xs, ys = add_scatter_points(ax, delta_df)
format_scatter_axes(ax, xs, ys)
ax.legend(handles=scatter_legend_elements(), loc="upper left", frameon=False, fontsize=8)
show_with_alt(
    fig,
    "A scatter with one labelled point per case study: the deep-learning daily IC on the vertical "
    "axis against the highest-IC tabular family's on the horizontal, on a common scale with a "
    "dashed diagonal where the two are equal. Each point is filled green above the diagonal and "
    "red below it, and its marker shape says which tabular family it was compared against. Labels "
    "give the case study and its deep-learning architecture.",
)

# %%
n_above = int((ys > xs).sum())
print(
    f"DL > tabular point estimate on {n_above}/{len(ys)} case studies. "
    "No paired-fold inference is attached to this difference."
)

# %% [markdown]
# <a id="5b-when-does-dl-help-diagnostic-table"></a>
#
# ### 5b. 深度学习何时有帮助？诊断表
#
# 在相同差值基础上，对照面板级特征：数据频率、资产范围大小（实体数）以及 IC 最高的表格模型家族。各行按“深度学习减表格模型”的点估计差值从大到小排序。

# %%
diagnostic_rows = []
for r in delta_df.iter_rows(named=True):
    cs = r["case_study"]
    meta = DATASET_META.get(cs, {})
    diagnostic_rows.append(
        {
            "short_name": r["short_name"],
            "frequency": meta.get("frequency"),
            "entities": meta.get("entities"),
            "best_tabular": r["best_baseline_family"],
            "tab_ic": r["best_baseline_ic"],
            "dl_arch": r["dl_arch"],
            "dl_ic": r["dl_ic"],
            "delta": r["delta"],
            "matched_timestamps": r["matched_timestamps"],
        }
    )

diagnostic_df = pl.DataFrame(diagnostic_rows)
print("DL-help diagnostic table (sorted by point-estimate delta, largest first):")
diagnostic_df.select(
    "short_name",
    "frequency",
    "entities",
    "best_tabular",
    "dl_arch",
    pl.col("tab_ic").round(4).alias("tab_ic"),
    pl.col("dl_ic").round(4).alias("dl_ic"),
    pl.col("delta").round(4).alias("delta"),
    "matched_timestamps",
)

# %%
display(
    Markdown(
        f"**Computed baseline comparison.** DL has the higher shared-timestamp point estimate "
        f"in {n_above} of {delta_df.height} comparable case studies. The table does not test "
        "whether these differences are statistically distinguishable."
    )
)

# %% [markdown]
# <a id="6-multi-label-horizon-view"></a>
#
# ## 6. 多标签预测期限视角
#
# 只有至少注册了两个完整回归标签的案例研究才会纳入预测期限图。只包含单个数据点的序列会被排除，而非补齐。


# %%
def regression_labels(cs: str) -> list[str]:
    df = load_metrics_from_registry(cs, families=[FAMILY])
    if df.is_empty():
        return []
    return [
        lbl
        for lbl in df["label"].unique().to_list()
        if lbl is not None and (lbl.startswith("fwd_ret_") or lbl == "ret_to_expiry")
    ]


# %% [markdown]
# 只有已注册且覆盖完整的标签才会纳入预测期限统计和图形；“完整”是相对于案例研究自身的折网格衡量，而非依据运行所声明的内容。`us_equities_panel/12_dl_weekly` 设置 `MAX_FOLDS = 4`，并在按周五重采样的面板上对该案例研究 16 个建模折中的 4 个评分，因此其 `fwd_ret_5d` 点是覆盖四分之一网格的周度 IC。若将该点画在此图上，它会与日度 `fwd_ret_1d` 点共用“日均 IC”坐标轴，读起来就像同一个量随预测期限变化。若无法推导某个单元格的折网格，则仍予保留，因为“未测量”不等于“测量后覆盖不足”；下方单元格会打印这些保留单元格中有多少属于此情况。
#
# 折网格无法推导有两种原因，打印的计数不会将二者区分。在此工作树中，原因是两个日内案例研究的折边界包含时刻，而 `fold_boundary_date` 无法处理。另一种情况会影响读者而非我们：`case_studies/*/labels` 被 Git 忽略，发布包只包含 `run_log/`，因此从下载包运行本章时，所有案例研究都无法推导网格。此时每个保留单元格都会显示“无法推导”，不会排除任何内容——包括本筛选原本意图排除的 `us_equities_panel` 周度数据点。若统计结果为“17 个中 17 个”，意味着标签文件缺失，并不表示已检查 17 个网格且发现它们都无法推导。

# %%
dl_horizon_all = collect_multi_label_per_cs(
    CASE_STUDY_IDS,
    family=FAMILY,
    labels=regression_labels,
)
# 此处 `!= False` 并非 `== False` 的补集：无法推导折网格的行在该列上为 null，对 null 执行两种比较都会返回 null，而 `filter` 会丢弃 null 行。
# 若写成取反条件，就会悄然移除五个日内单元格以及一个部分网格单元格，使统计总数从 18 降到 12。
if dl_horizon_all.is_empty():
    partial_grid = dl_horizon_all
    dl_horizon = dl_horizon_all
else:
    partial_grid = dl_horizon_all.filter(pl.col("covers_fold_grid") == False)  # noqa: E712
    dl_horizon = dl_horizon_all.filter(
        pl.col("covers_fold_grid").is_null() | pl.col("covers_fold_grid")
    )
unmeasured = 0 if dl_horizon.is_empty() else dl_horizon["covers_fold_grid"].null_count()
print(
    f"DL multi-label horizon coverage: {dl_horizon.height} (CS, label) cells "
    f"across {dl_horizon['case_study'].n_unique() if not dl_horizon.is_empty() else 0} case studies."
)
# 下方排除操作只报告能够推导折网格的单元格。还要说明有多少单元格从未测量，避免把“无”误读为“所有单元格都经过检查且符合条件”。
print(f"Fold grid not derivable for {unmeasured} of {dl_horizon.height} retained cells.")
if partial_grid.is_empty():
    print("Excluded for scoring part of the fold grid: none")
else:
    for row in partial_grid.iter_rows(named=True):
        print(
            f"Excluded {row['short_name']}/{row['label']}: "
            f"{row['n_folds_scored']} of {row['n_folds_canonical']} modelling folds scored"
        )

multi_horizon_cs = (
    dl_horizon.group_by("short_name", maintain_order=True)
    .len()
    .filter(pl.col("len") >= 2)["short_name"]
    .to_list()
)
if multi_horizon_cs:
    fig, horizon_ax = plot_multi_label_horizon(
        dl_horizon,
        title="Highest-IC DL configuration across regression horizons",
    )
    horizon_ax.set_ylabel("Average daily IC (HAC 95 % CI band)")
    show_with_alt(
        fig,
        "A line per case study of daily-pooled IC against forecast horizon in trading days, on a "
        "logarithmic horizontal axis, each line shaded with its HAC 95 percent band and drawn in "
        "its own colour, marker and dash pattern. Only case studies with at least two mapped "
        "horizons appear. A dashed horizontal line marks zero.",
    )
else:
    print(
        "No case study has ≥2 DL labels - horizon comparison is degenerate at the registry "
        "snapshot used here."
    )

# %%
display(
    Markdown(
        f"**Computed horizon coverage.** {len(multi_horizon_cs)} case studies carry at least "
        f"two DL horizons the census retained ({', '.join(multi_horizon_cs) or 'none'}). "
        "Retained means the label covered the case study's modelling fold grid, or the grid "
        "could not be derived for it - not that every one was checked and found complete, "
        "which the count printed above says it was not. Cross-panel horizon claims remain out "
        "of scope when the remaining panels have only one trained label."
    )
)

# %% [markdown]
# <a id="7-architectural-patterns"></a>
#
# ## 7. 架构模式
#
# 五种架构可归为四类：循环网络（LSTM）、MLP 类（NLinear、TSMixer）、卷积网络（TCN）和注意力模型（PatchTST）。对每一类，我们查看该类至少训练过一种配置的案例研究中所达到的最高 IC。


# %%
def architecture_class_rows(cs: str) -> list[dict]:
    """为每个已训练的架构类别返回 IC 最高且覆盖完整的记录。"""
    df = dl_grid.filter(pl.col("case_study") == cs)
    if df.is_empty():
        return []
    df = (
        df.with_columns(
            architecture=pl.col("config_name").map_elements(architecture, return_dtype=pl.Utf8),
        )
        .with_columns(
            arch_class=pl.col("architecture").replace_strict(ARCH_CLASS, default=None),
        )
        .filter(pl.col("ic_mean_daily").is_not_null() & pl.col("arch_class").is_not_null())
    )
    if df.is_empty():
        return []
    by_class = (
        df.sort("ic_mean_daily", descending=True)
        .group_by("arch_class", maintain_order=True)
        .first()
        .select("arch_class", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "ic_t_hac", "config_name")
    )
    return [{"short_name": SHORT_NAMES[cs], **r} for r in by_class.iter_rows(named=True)]


# %% [markdown]
# 缺失的架构类别保持缺失，不进行填补。

# %%
class_rows = [row for cs in CASE_STUDY_IDS for row in architecture_class_rows(cs)]
class_df = pl.DataFrame(class_rows)
print("Highest IC per (case study × architecture class):")
class_df.sort(["short_name", "arch_class"]).select(
    "short_name",
    "arch_class",
    "config_name",
    pl.col("ic_mean_daily").round(4).alias("ic"),
    pl.col("ic_t_hac").round(2).alias("t_hac"),
)

# %%
arch_classes = ["recurrent", "MLP-style", "convolutional", "attention"]
class_colors = {
    "recurrent": COLORS["blue"],
    "MLP-style": COLORS["amber"],
    "convolutional": COLORS["copper"],
    "attention": COLORS["positive"],
}

cs_order_class = sorted(class_df["short_name"].unique().to_list())
x = np.arange(len(cs_order_class))
width = 0.20


def add_architecture_bars(ax: plt.Axes) -> None:
    for i, cls in enumerate(arch_classes):
        sub = class_df.filter(pl.col("arch_class") == cls)
        ic, err_lo, err_hi = [], [], []
        for cs in cs_order_class:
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
            x + (i - 1.5) * width,
            np.array(ic, dtype=float),
            width=width,
            yerr=np.vstack([err_lo, err_hi]),
            capsize=2,
            color=class_colors[cls],
            label=cls,
        )


# %% [markdown]
# HAC 区间对应各个已选日 IC 序列，并非架构类别之间差值的不确定性估计。

# %%
fig, ax = plt.subplots(figsize=(11, 5))
add_architecture_bars(ax)
ax.set_xticks(x)
ax.set_xticklabels(cs_order_class, rotation=35, ha="right")
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
ax.set_ylabel("Average daily IC (HAC 95 % CI)")
ax.set_title("Highest IC per architectural class per case study")
ax.legend(frameon=False, fontsize=9, loc="best", ncol=4)
show_with_alt(
    fig,
    "A grouped bar chart with one group per case study and one bar per architectural class - "
    "recurrent, MLP-style, convolutional and attention - each bar the highest daily IC that class "
    "reached on that case study, carrying an asymmetric HAC 95 percent error bar. A dashed "
    "horizontal line marks zero and the legend gives the class colours.",
)

# %%
class_top_per_cs = (
    class_df.sort("ic_mean_daily", descending=True)
    .group_by("short_name", maintain_order=True)
    .first()
    .group_by("arch_class", maintain_order=True)
    .agg(n_cs_with_highest_ic=pl.col("short_name").len())
    .sort(["n_cs_with_highest_ic", "arch_class"], descending=[True, False])
)
print("Architectural class achieving the highest IC per case study (count):")
class_top_per_cs

# %%
class_count_text = ", ".join(
    f"{row['arch_class']}: {row['n_cs_with_highest_ic']}"
    for row in class_top_per_cs.iter_rows(named=True)
)
display(
    Markdown(
        f"**Computed architecture-class counts.** {class_count_text}. These are "
        "point-estimate counts, not cross-case superiority estimates."
    )
)

# %% [markdown]
# <a id="cross-cs-key-takeaways"></a>
#
# ## 跨案例研究要点
#
# 以下综合结果根据选定的预测哈希及其完整折面板计算。

# %%
largest_dl_delta = delta_df.row(0, named=True)
display(
    Markdown(
        "**Key takeaways**\n\n"
        f"- {dl_rank1.height} case studies have a complete primary-label DL candidate; "
        f"{len(dl_clear_names)} have HAC intervals that exclude zero.\n"
        f"- DL has the higher full-coverage point estimate in {n_above} of "
        f"{delta_df.height} comparisons with the strongest tabular family.\n"
        f"- The largest DL-minus-tabular point estimate is {largest_dl_delta['short_name']} "
        f"at {largest_dl_delta['delta']:+.4f}; the comparison remains descriptive without a "
        "registered daily paired-difference estimator.\n\n"
        "**Next**: Ch14 adds latent-factor models on panels that satisfy the dimensionality "
        "gate; Ch15 layers causal effects on top of the predictive stack."
    )
)
