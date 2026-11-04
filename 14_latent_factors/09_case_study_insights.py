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
# <a id="case-study-insights-latent-factors"></a>
#
# # 案例研究洞察：潜在因子
#
# **目的**：汇总九个案例研究中已注册的潜在因子结果，并在共同验证样本上比较所选潜在模型和监督模型。
#
# **学习目标**
#
# - 查看各面板的估计器覆盖情况和最高日均秩 IC。
# - 比较 PCA、IPCA、CAE、SDF 和 SAE 时，不混用不同排序统计量。
# - 使用配对的逐日 IC 评估所选潜在模型和监督模型。
# - 衡量神经潜在估计器是否产生互补的排序结果。
#
# **书中对应内容**：第 14.8 节（案例研究洞察）。
#
# **预备条件**：案例研究流程已生成各自的 `run_log/registry.db` 文件和预测产物。本 notebook 读取这些不可变产物，不会训练模型或写入结果。

# %%
"""跨案例研究汇总：潜在因子验证结果。"""

# case_studies.utils.model_analysis 会在模块作用域导入 lightgbm，因此不能在导入 ml4t.diagnostic（会加载 scikit-learn）之后再触发该模块：二者都捆绑了 OpenMP runtime，进程中先加载的版本会生效，而在 macOS ARM64 上这会使 LightGBM 段错误。本 notebook 只读取注册表、不拟合任何模型，因此此处明确固定导入顺序，而不依赖后续代码的导入次序。
import lightgbm  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# 在导入 ml4t.diagnostic 之前加载 torch，使其捆绑的 CUDA runtime 优先使用。
import torch  # noqa: F401
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from ml4t.diagnostic.metrics import compute_ic_uncertainty

from case_studies.utils.analytics import CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES
from case_studies.utils.insight_chapter import collect_rank1_per_cs
from case_studies.utils.model_analysis import load_metrics_from_registry, load_predictions
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
FAMILY = "latent_factors"
SUPERVISED_FAMILIES = ("linear", "gbm", "tabular_dl", "deep_learning")
ESTIMATORS = ("pca", "ipca", "cae", "sdf", "sae")
N_BOOT = 1000
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# 注册表中的配置名称较为简略。此显示映射会让图表更易读，同时保持选择操作仍使用注册表中的原始值。

# %%
ESTIMATOR_NAMES = {
    "pca": "PCA",
    "ipca": "IPCA",
    "cae": "CAE",
    "sdf": "SDF",
    "sae": "SAE",
}
FAMILY_NAMES = {
    "linear": "Linear",
    "gbm": "GBM",
    "tabular_dl": "TabM",
    "deep_learning": "Deep learning",
}

# %% [markdown]
# <a id="1-registry-coverage"></a>
#
# ## 1. 注册表覆盖情况
#
# 覆盖情况是冻结注册表中的观测结果，并不意味着缺失的估计器不适用。空白单元格表示该估计器在该面板主标签上没有已注册的验证 IC 记录。

# %%
qualifying_case_studies = [
    cs for cs in CASE_STUDY_IDS if not load_metrics_from_registry(cs, families=[FAMILY]).is_empty()
]
print(
    f"Loaded latent-factor results for {len(qualifying_case_studies)} of "
    f"{len(CASE_STUDY_IDS)} case studies."
)

# %%
coverage_rows = []
for case_study in qualifying_case_studies:
    metrics = load_metrics_from_registry(
        case_study,
        label=PRIMARY_LABELS[case_study],
        families=[FAMILY],
    )
    available = set(metrics["config_name"].unique().to_list())
    coverage_rows.append(
        {
            "case_study": SHORT_NAMES[case_study],
            **{estimator: int(estimator in available) for estimator in ESTIMATORS},
        }
    )
coverage = pl.DataFrame(coverage_rows)

# %% [markdown]
# 覆盖图显示实验网格并不均衡：数据面板较宽的案例会纳入条件估计器和神经估计器，较窄的面板则覆盖的估计器更少。哪些单元格有结果取决于当前注册表快照。

# %%
coverage_values = coverage.select(ESTIMATORS).to_numpy()
coverage_cmap = ListedColormap([COLORS["silver_muted"], COLORS["blue"]])
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.imshow(coverage_values, cmap=coverage_cmap, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(ESTIMATORS)), [ESTIMATOR_NAMES[e] for e in ESTIMATORS])
ax.set_yticks(range(coverage.height), coverage["case_study"].to_list())
ax.set_xlabel("Latent-factor estimator")
ax.set_ylabel("Case study")
for row in range(coverage.height):
    for col in range(len(ESTIMATORS)):
        label = "available" if coverage_values[row, col] else "not run"
        color = COLORS["silver"] if coverage_values[row, col] else COLORS["neutral"]
        ax.text(col, row, label, ha="center", va="center", fontsize=8, color=color)
add_message_title(
    ax,
    "Latent-factor estimator coverage by case study",
    subtitle="Registered validation results at each case study's primary label",
)
show_with_alt(
    fig,
    "Grid with one row per case study and one column per latent-factor estimator (PCA, "
    "IPCA, CAE, SDF, SAE). Each cell is shaded dark where a validation result is "
    "registered and pale where it is not, and carries the word 'available' or 'not run'. "
    "Some rows are filled across every column and at least one has only two filled "
    "cells.",
)

# %% [markdown]
# <a id="2-highest-mean-daily-ic-by-case-study"></a>
#
# ## 2. 各案例研究的最高日均 IC
#
# 选择和报告采用相同统计量：先在每个决策日期内计算 Spearman 秩 IC，再对日期取平均。误差线是注册表中的 HAC 95% 区间，其滞后长度反映标签预测期限。

# %%
latent_winners = collect_rank1_per_cs(qualifying_case_studies, family=FAMILY).with_columns(
    estimator=pl.col("config_name").replace_strict(
        ESTIMATOR_NAMES,
        default=pl.col("config_name").str.to_uppercase(),
    )
)
latent_winners = latent_winners.sort("ic_mean_daily")
print("Highest-IC latent estimator per case study (primary label, validation):")
for winner in latent_winners.sort("ic_mean_daily", descending=True).iter_rows(named=True):
    print(
        f"  {winner['short_name']:<14} {winner['estimator']:<5} "
        f"IC={winner['ic_mean_daily']:+.4f} "
        f"[{winner['ic_ci_lo']:+.4f}, {winner['ic_ci_hi']:+.4f}]"
    )

# %%
names = latent_winners["short_name"].to_list()
means = latent_winners["ic_mean_daily"].to_numpy()
lower = means - latent_winners["ic_ci_lo"].to_numpy()
upper = latent_winners["ic_ci_hi"].to_numpy() - means
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.errorbar(
    means,
    range(len(names)),
    xerr=np.vstack([lower, upper]),
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=3,
)
for y, row in enumerate(latent_winners.iter_rows(named=True)):
    ax.annotate(
        f"{row['estimator']}  {row['ic_mean_daily']:+.3f}",
        (row["ic_mean_daily"], y),
        xytext=(5, 6),
        textcoords="offset points",
        fontsize=8,
    )
ax.set_yticks(range(len(names)), names)
ax.set_ylim(-0.6, len(names) - 1 + 0.8)
ax.set_xlabel("Mean daily Spearman IC (HAC 95% interval)")
ax.set_ylabel("Case study")
zero_line(ax, axis="x")
add_message_title(
    ax,
    "Highest validation IC per case study, with HAC intervals",
    subtitle="Highest registered validation IC at the primary label",
)
show_with_alt(
    fig,
    "Horizontal error-bar chart with one row per case study, ordered so the highest mean "
    "daily Spearman IC is at the top. Each row is a point with its HAC 95% interval, "
    "annotated with the leading estimator's name and its IC, against a dashed line at "
    "zero. The intervals are wide relative to the gaps between panels, and the "
    "lowest-scoring rows have intervals that reach across zero.",
)

# %% [markdown]
# 上表列出各面板的领先估计器，图中则以 HAC 区间展示相同数值。没有任何一种估计器在所有面板上都领先。先看区间再看排名：如果区间跨越零，该面板的领先模型就无法与完全没有排序能力区分。哪种估计器排名最好，取决于具体面板和预测目标，而非估计器本身。

# %% [markdown]
# <a id="3-estimators-on-one-panel"></a>
#
# ## 3. 同一面板上的估计器比较
#
# 将数据集和目标固定为美国公司面板及其主标签，可以排除两类差异来源。但剩余差异并不只是训练目标：IPCA 的特征敞口是线性的，CAE 使用神经映射，SDF 与 SAE 在结构和拟合方法上也各不相同。因此，这里比较的是不同估计器，而非在其他条件不变时比较不同目标函数。

# %%
us_firms_metrics = (
    load_metrics_from_registry(
        "us_firm_characteristics",
        label=PRIMARY_LABELS["us_firm_characteristics"],
        families=[FAMILY],
    )
    .filter(pl.col("ic_mean_daily").is_not_null())
    .sort("ic_mean_daily", descending=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .with_columns(
        estimator=pl.col("config_name").replace_strict(
            ESTIMATOR_NAMES,
            default=pl.col("config_name").str.to_uppercase(),
        )
    )
    .sort("ic_mean_daily")
)
print("US Firms estimators by mean daily IC (best checkpoint each):")
for objective in us_firms_metrics.sort("ic_mean_daily", descending=True).iter_rows(named=True):
    print(
        f"  {objective['estimator']:<5} IC={objective['ic_mean_daily']:+.4f} "
        f"[{objective['ic_ci_lo']:+.4f}, {objective['ic_ci_hi']:+.4f}]"
    )

# %%
objective_names = us_firms_metrics["estimator"].to_list()
objective_means = us_firms_metrics["ic_mean_daily"].to_numpy()
objective_lo = objective_means - us_firms_metrics["ic_ci_lo"].to_numpy()
objective_hi = us_firms_metrics["ic_ci_hi"].to_numpy() - objective_means
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.errorbar(
    objective_means,
    range(len(objective_names)),
    xerr=np.vstack([objective_lo, objective_hi]),
    fmt="o",
    color=COLORS["amber"],
    ecolor=COLORS["copper"],
    capsize=3,
)
for y, value in enumerate(objective_means):
    ax.annotate(f"{value:+.3f}", (value, y), xytext=(5, 5), textcoords="offset points")
ax.set_yticks(range(len(objective_names)), objective_names)
ax.set_ylim(-0.6, len(objective_names) - 1 + 0.8)
ax.set_xlabel("Mean daily Spearman IC (HAC 95% interval)")
ax.set_ylabel("Estimator")
zero_line(ax, axis="x")
add_message_title(
    ax,
    "US Firms validation IC by latent-factor estimator",
    subtitle="Best checkpoint per estimator, monthly primary label",
)
show_with_alt(
    fig,
    "Horizontal error-bar chart with one row per latent-factor estimator on the US Firms "
    "panel, ordered with the highest mean daily Spearman IC at the top. Each point "
    "carries its value as a label and a HAC 95% interval, against a dashed line at zero. "
    "Most of the intervals span zero; the lowest row is the one that lies entirely on the "
    "negative side.",
)

# %% [markdown]
# 上方打印的排序是结果本身，图中额外显示各估计器的 HAC 区间。各区间高度重叠，因此估计器之间的差异远小于点估计所显示的程度。无论如何，这只是验证集比较，也无法将差异归因于两个估计器之间的任何单一不同之处。

# %% [markdown]
# <a id="4-latent-factors-versus-supervised-models"></a>
#
# ## 4. 潜在因子模型与监督模型比较
#
# 注册表会先在各监督模型家族内选出日均 IC 最高的配置，再在家族之间进行选择。对每对选中模型，根据相同的时间戳—实体键对预测值进行内连接。随后在完全相同的横截面内，逐日重新计算两个模型的 IC 及其差值。
#
# HAC 区间以验证集模型选择结果为条件。它是配对稳定性诊断，并非无偏的选择后假设检验。

# %% [markdown]
# 标签后缀决定最低依赖期限。月度目标使用一个月，日度目标则使用标签中标注的天数。


# %%
def label_horizon(label: str) -> int:
    """返回目标的观测期限长度。"""
    suffix = label.rsplit("_", maxsplit=1)[-1]
    digits = "".join(character for character in suffix if character.isdigit())
    return max(1, int(digits)) if digits else 1


# %% [markdown]
# CME 预测产物在监督流程中使用标准 `product` 标识符，而较早的潜在因子产物使用 `symbol`。二者指向同一期货合约，因此加载器只在此比较数据框内部将两个字段统一为 `entity`。


# %%
def selected_predictions(case_study: str, row: dict, score_name: str) -> pl.DataFrame:
    """加载一个所选验证预测集，并使用统一的实体键。

    通过 `prediction_hash`（即预测集身份）定位，而不是使用描述该预测集的四个属性。这些属性并非唯一键：修改估计器参数后重新拟合同一配置，会写出第二个预测集，但模型家族、标签、配置和检查点字段都相同；而 `sp500_equity_option_analytics` 中每个 `latent_factors/sae` 检查点都有四个版本。按这些属性筛选会返回全部四个版本，使每个（时间戳，实体）组合都重复四次，并触发下方保护检查。这正是保护检查的用途；正确做法是按已选中的记录行查询。
    """
    frame = load_predictions(
        case_study,
        prediction_hash=row["prediction_hash"],
        split="validation",
    )
    entity = "product" if "product" in frame.columns else "symbol"
    selected = frame.select(
        pl.col("timestamp").cast(pl.Datetime("us")),
        pl.col(entity).cast(pl.Utf8).alias("entity"),
        pl.col("y_true").alias(f"{score_name}_target"),
        pl.col("y_score").alias(f"{score_name}_score"),
    )
    if selected.height != selected.unique(["timestamp", "entity"]).height:
        raise ValueError(f"Duplicate validation keys for {case_study} {score_name}")
    return selected


# %% [markdown]
# 配对计算会在每个日期内分别对两个得分和共同目标排序。逐日排名的 Pearson 相关系数就是 Spearman IC。该函数会返回完整且按时间排序的日度序列，供独立的不确定性计算使用。


# %%
def paired_daily_ic(latent: pl.DataFrame, supervised: pl.DataFrame) -> pl.DataFrame:
    """按时间戳和实体精确对齐后，计算配对的逐日 IC。"""
    joined = latent.join(supervised, on=["timestamp", "entity"], how="inner")
    target_gap = joined.select(
        (pl.col("latent_target") - pl.col("supervised_target")).abs().max()
    ).item()
    # 同一标签的两次记录只能在目标值尺度对应的 float32 精度范围内一致：某个预测产物可能经过 float32 流程写出，而其配对记录未经过。
    # 因而此处使用相对阈值，而非原先的绝对阈值 1e-10；旧阈值在目标值较小时有效，但在月收益可达 7.0 的 us_firm_characteristics 上失效，误差达到 2.1e-07。
    # 本 notebook 构造的四组配对中，相对差值分别为 0、1.8e-08、3.0e-08 和 4.2e-08，而 float32 eps 为 1.19e-07。
    # 该阈值仍能区分浮点噪声与此检查要捕捉的问题：相同键上连接了不同标签，此时二者相差 1.4 到 6.0。
    magnitude = joined.select(
        pl.max_horizontal(
            pl.col("latent_target").abs().max(), pl.col("supervised_target").abs().max()
        )
    ).item()
    tolerance = float(np.finfo(np.float32).eps) * max(1.0, abs(magnitude or 0.0))
    if target_gap is None or target_gap > tolerance:
        raise ValueError(
            f"Aligned targets disagree: maximum gap {target_gap} exceeds {tolerance:.3g} "
            f"at a target magnitude of {magnitude}"
        )
    ranked = joined.with_columns(
        pl.col("latent_score").rank(method="average").over("timestamp").alias("latent_rank"),
        pl.col("supervised_score")
        .rank(method="average")
        .over("timestamp")
        .alias("supervised_rank"),
        pl.col("latent_target").rank(method="average").over("timestamp").alias("target_rank"),
    )
    return (
    # 此处无需 maintain_order：该处理链以 .sort("timestamp") 结束，且 timestamp 是唯一分组键，聚合后每组只对应一个时间戳，因此排序已完全确定结果顺序。
    # 对顺序已确定的 group_by 强行固定次序，会让后续维护者误以为这里存在第 13 章的问题；当时有十个未排序的 group_by，
    # 导致五个渲染单元在不同运行间顺序变化，而此处并非那种情况。
        ranked.group_by("timestamp")
        .agg(
            pl.len().alias("n_obs"),
            pl.corr("latent_rank", "target_rank").alias("latent_ic"),
            pl.corr("supervised_rank", "target_rank").alias("supervised_ic"),
        )
        .filter(pl.col("n_obs") >= 5)
        .with_columns((pl.col("latent_ic") - pl.col("supervised_ic")).alias("delta"))
        .drop_nulls(["latent_ic", "supervised_ic", "delta"])
        .sort("timestamp")
    )


# %% [markdown]
# 使用 `ic_mean_daily` 为每个面板选择监督模型中最强的注册记录；潜在模型的选择和所有已展示排名也都使用这一列。

# %%
supervised_winners = {}
for case_study in qualifying_case_studies:
    metrics = load_metrics_from_registry(
        case_study,
        label=PRIMARY_LABELS[case_study],
        families=list(SUPERVISED_FAMILIES),
    ).filter(pl.col("ic_mean_daily").is_not_null())
    supervised_winners[case_study] = metrics.sort("ic_mean_daily", descending=True).row(
        0, named=True
    )

# %%
comparison_rows = []
paired_series = {}
for latent_row in latent_winners.iter_rows(named=True):
    case_study = latent_row["case_study"]
    supervised_row = supervised_winners[case_study]
    latent = selected_predictions(case_study, latent_row, "latent")
    supervised = selected_predictions(case_study, supervised_row, "supervised")
    daily = paired_daily_ic(latent, supervised)
    paired_series[case_study] = daily
    uncertainty = compute_ic_uncertainty(
        daily.select(pl.col("delta").alias("ic")),
        horizon=label_horizon(latent_row["label"]),
        n_boot=N_BOOT,
        seed=SEED,
    )
    comparison_rows.append(
        {
            "case_study": case_study,
            "short_name": latent_row["short_name"],
            "latent_name": latent_row["estimator"],
            "supervised_name": FAMILY_NAMES[supervised_row["family"]],
            "latent_ic": daily["latent_ic"].mean(),
            "supervised_ic": daily["supervised_ic"].mean(),
            "delta": uncertainty["mean_ic"],
            "delta_lo": uncertainty["ci_hac_lower"],
            "delta_hi": uncertainty["ci_hac_upper"],
            "n_dates": uncertainty["n_days"],
            "n_common": latent.join(supervised, on=["timestamp", "entity"], how="inner").height,
        }
    )
comparison = pl.DataFrame(comparison_rows).sort("delta")
print("Latent minus supervised, paired on common dates and entities:")
for pair in comparison.sort("delta", descending=True).iter_rows(named=True):
    print(
        f"  {pair['short_name']:<14} {pair['latent_name']:<5} vs "
        f"{pair['supervised_name']:<14} delta={pair['delta']:+.4f} "
        f"[{pair['delta_lo']:+.4f}, {pair['delta_hi']:+.4f}] "
        f"dates={pair['n_dates']}, rows={pair['n_common']:,}"
    )

# %% [markdown]
# 上方面板比较配对样本的平均 IC；下方面板单独展示“潜在模型减监督模型”的差值及其 HAC 区间。点估计位于零左侧时，表示所选监督模型表现更好。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dashboard_2x2"], constrained_layout=False)
fig.subplots_adjust(hspace=0.65, left=0.18, right=0.98, top=0.94, bottom=0.1)
y = np.arange(comparison.height)
for idx, row in enumerate(comparison.iter_rows(named=True)):
    axes[0].plot(
        [row["supervised_ic"], row["latent_ic"]],
        [idx, idx],
        color=COLORS["silver_muted"],
        linewidth=2,
    )
axes[0].scatter(comparison["supervised_ic"], y, color=COLORS["amber"], label="Supervised")
axes[0].scatter(comparison["latent_ic"], y, color=COLORS["blue"], label="Latent")
axes[0].set_yticks(y, comparison["short_name"].to_list())
axes[0].set_xlabel("Mean daily Spearman IC")
axes[0].set_ylabel("Case study")
    # 图例标记与数据点使用相同形状，因此需要放在空坐标轴上，而非下方一行图表内。
axes[0].set_ylim(-1.3, comparison.height - 1 + 0.5)
axes[0].legend(loc="lower right", ncol=2)
zero_line(axes[0], axis="x")
add_message_title(axes[0], "Selected latent and supervised validation IC by panel")

delta = comparison["delta"].to_numpy()
delta_lo = delta - comparison["delta_lo"].to_numpy()
delta_hi = comparison["delta_hi"].to_numpy() - delta
axes[1].errorbar(
    delta,
    y,
    xerr=np.vstack([delta_lo, delta_hi]),
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=3,
)
for idx, value in enumerate(delta):
    axes[1].annotate(f"{value:+.3f}", (value, idx), xytext=(4, 5), textcoords="offset points")
axes[1].set_yticks(y, comparison["short_name"].to_list())
axes[1].set_ylim(-0.6, comparison.height - 1 + 0.8)
axes[1].set_xlabel("Latent minus supervised mean daily IC (HAC 95% interval)")
axes[1].set_ylabel("Case study")
zero_line(axes[1], axis="x")
add_message_title(axes[1], "Latent minus supervised IC with HAC 95% intervals")
show_with_alt(
    fig,
    "Two stacked panels, one row per case study in both. The upper panel places two "
    "points on a shared mean-daily-IC axis for each case study, amber for the selected "
    "supervised model and navy for the selected latent model, joined by a light line, "
    "against a dashed zero line; on some case studies the two sit close together and on "
    "others they are clearly apart. The lower panel plots the latent-minus-supervised "
    "difference for each case study with its HAC 95% interval and a value label, against "
    "a dashed zero line. Some intervals span zero and some lie wholly to one side of it, "
    "and each point carries its value as a label.",
)

# %% [markdown]
# 潜在模型在一些面板上领先，在另一些面板上落后。配对设计使比较具有可解释性：每个差值都基于相同日期上的相同资产计算。但区间仍反映经过验证集选择后的不确定性，因此不能将其视为留出集检验。

# %% [markdown]
# <a id="5-neural-estimator-agreement-on-us-firms"></a>
#
# ## 5. 美国公司面板上神经估计器的一致性
#
# 平均秩相关较低，表示两个估计器对公司的排序不同，这可能有助于集成多样化。先在每个月内部计算相关性，再对月份取平均，避免横截面较大的月份主导诊断结果。

# %% [markdown]
# 此辅助函数会将一对所选模型对齐到共同观测值上，并返回其月度 Spearman 相关序列的均值。


# %%
def mean_daily_score_correlation(left: pl.DataFrame, right: pl.DataFrame) -> float:
    """在共同预测记录上计算逐日 Spearman 相关系数的均值。"""
    joined = left.join(right, on=["timestamp", "entity"], how="inner")
    ranked = joined.with_columns(
        pl.col("left_score").rank(method="average").over("timestamp").alias("left_rank"),
        pl.col("right_score").rank(method="average").over("timestamp").alias("right_rank"),
    )
    daily = (
        # 与上方的 `paired_daily_ic` 相同：键唯一，末尾进行排序，调用方再求均值，因此排序无法改变结果。
        ranked.group_by("timestamp")
        .agg(pl.len().alias("n_obs"), pl.corr("left_rank", "right_rank").alias("correlation"))
        .filter(pl.col("n_obs") >= 5)
        .drop_nulls("correlation")
        .sort("timestamp")
    )
    return float(daily["correlation"].mean())


# %%
neural_metrics = (
    load_metrics_from_registry(
        "us_firm_characteristics",
        label=PRIMARY_LABELS["us_firm_characteristics"],
        families=[FAMILY],
    )
    .filter(pl.col("config_name").is_in(["cae", "sdf", "sae"]))
    .filter(pl.col("ic_mean_daily").is_not_null())
    .sort("ic_mean_daily", descending=True)
    .group_by("config_name", maintain_order=True)
    .first()
)
neural_predictions = {}
for row in neural_metrics.iter_rows(named=True):
    frame = selected_predictions("us_firm_characteristics", row, "left")
    neural_predictions[row["config_name"]] = frame.select("timestamp", "entity", "left_score")

# %%
neural_names = sorted(neural_predictions)
agreement = np.eye(len(neural_names))
for i, left_name in enumerate(neural_names):
    for j in range(i + 1, len(neural_names)):
        right_name = neural_names[j]
        left = neural_predictions[left_name]
        right = neural_predictions[right_name].rename({"left_score": "right_score"})
        agreement[i, j] = mean_daily_score_correlation(left, right)
        agreement[j, i] = agreement[i, j]

# %%
off_diagonal = agreement[np.triu_indices(len(neural_names), k=1)]
print(
    f"Neural estimator agreement on US Firms: {len(off_diagonal)} pairs, mean monthly "
    f"rank correlation {off_diagonal.min():+.2f} to {off_diagonal.max():+.2f}"
)

# %%
correlation_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
image = ax.imshow(agreement, cmap=correlation_cmap, vmin=-1, vmax=1)
display_names = [ESTIMATOR_NAMES[name] for name in neural_names]
ax.set_xticks(range(len(display_names)), display_names)
ax.set_yticks(range(len(display_names)), display_names)
ax.set_xlabel("Neural latent estimator")
ax.set_ylabel("Neural latent estimator")
for row in range(len(display_names)):
    for col in range(len(display_names)):
        value = agreement[row, col]
        ax.text(
            col,
            row,
            f"{value:+.2f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.6 else COLORS["neutral"],
        )
colorbar = fig.colorbar(image, ax=ax, shrink=0.8)
colorbar.set_label("Mean monthly Spearman correlation")
add_message_title(
    ax,
    "Rank agreement between neural latent estimators",
    subtitle="Per-month correlations, averaged over common validation months",
)
show_with_alt(
    fig,
    "Square heatmap of the mean monthly Spearman correlation between the neural latent "
    "estimators, with the same estimator names on both axes, a diverging color scale from "
    "-1 to 1, a colorbar, and every cell labeled. The diagonal is fixed at +1.00 by "
    "construction. The off-diagonal pairs all sit well short of one, in the low positive "
    "range.",
)

# %% [markdown]
# 打印的非对角线相关范围明显低于 1，因此这三种神经估计器并非仅以不同形式重复同一排名。这支持将它们作为不同的集成输入进行测试。第 20 章会按照其中定义的留出流程作出投资组合决策。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 注册表的覆盖范围不均衡，因此空白单元格不代表性能结果。
# - 没有任何潜在估计器在所有面板上都领先。第 2 节会列出各面板的领先模型，具体结果也会随注册表快照变化。
# - 固定面板和目标后，各估计器在架构和拟合方式上仍然不同，而且区间高度重叠；因此第 3 节只展示排序结果，不将排名归因于某一项差异。
# - 逐日配对比较显示，潜在模型和监督模型都未能在所有面板上占优。这些是模型选择后的验证集诊断。
# - 神经估计器生成的月度公司排序各不相同，因此可将模型多样性作为第 20 章中的可检验输入，而非预设假设。
#
# **下一步**：第 15 章研究因果效应；第 20 章则按照其中定义的留出流程评估这些预测信号如何组合。
