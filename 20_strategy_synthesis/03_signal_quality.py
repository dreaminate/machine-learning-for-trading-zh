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
# <a id="signal-evidence-is-the-chosen-signal-trustworthy"></a>
#
# # 信号证据：所选信号可靠吗？
#
# **Docker 镜像**：`ml4t`
#
# 这里并非第 11–15 章模型家族叙述的完整回顾。它**只**展示会影响后续交易决策的信号证据：
# 验证集 IC、留出集 IC、稳定性、可复现性标记，以及所选信号是否足够可靠、可以用于交易。
#
# **范围说明**：第 11–15 章的分析笔记本讲解各模型家族揭示了什么。本笔记本则将各案例研究所选信号的验证集和留出集证据并列，
# 考察这些信号是否经得住检验。
#
# **学习目标**：
# - 判断哪些案例研究具有可靠的信号证据
# - 比较验证集 IC 与留出集 IC（信号的持续性）
# - 识别可复现性和稳定性方面的问题
#
# **教材对应内容**：第 20 章第 20.3 节（信号质量与预测不确定性）
#
# **前置要求**：先运行 [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb)。

# %%
"""第 20 章信号证据——仅展示与交易决策相关的信号证据。"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display

warnings.filterwarnings("ignore")

from utils.paths import get_chapter_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"

# 显示名称
DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

FAMILY_NAMES = {
    "linear": "Linear",
    "gbm": "GBM",
    "deep_learning": "Deep Learning",
    "tabular_dl": "Tabular DL",
    "latent_factors": "Latent Factors",
}

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据

# %%
ic_df = pl.read_parquet(OUTPUT_DIR / "ic_comparison.parquet")
variant_df = pl.read_parquet(OUTPUT_DIR / "variant_analysis.parquet")
synthesis = json.load((OUTPUT_DIR / "all_synthesis.json").open())

print(f"IC comparison: {len(ic_df)} entries across {ic_df['case_study'].n_unique()} case studies")
print(
    f"Variant analysis: {len(variant_df)} variants across {variant_df['case_study'].n_unique()} case studies"
)

# %% [markdown]
# <a id="ic-landscape-heatmap"></a>
#
# ## IC 格局热图
#
# 哪些模型家族在各类资产中产生了最强的信号？
#
# 每个单元格表示某模型家族在该案例研究中登记的所有预测的平均信息系数，采用该案例研究的主要标签，并排除留出集划分。
# 这是对整个超参数扫描结果求平均，因此衡量的是该家族通常的表现，而非其最佳配置能达到的水平。同一扫描中的最大值记录在下文使用的
# `ic_best` 列中；两者回答的问题不同，模型家族的排名也可能不同。

# %%
# 构建 IC 矩阵：案例研究 × 模型家族
ic_matrix = ic_df.pivot(on="family", index="case_study", values="ic_mean")

# 按平均 IC 对案例研究排序
case_order = (
    ic_df.group_by("case_study")
    .agg(avg_ic=pl.col("ic_mean").mean())
    .sort("avg_ic", descending=True)["case_study"]
    .to_list()
)

family_order = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"]
family_labels = [FAMILY_NAMES.get(f, f) for f in family_order]

# 构建热图矩阵
matrix_data = []
for cs in case_order:
    row = []
    for fam in family_order:
        val = ic_matrix.filter(pl.col("case_study") == cs).select(fam)
        if len(val) > 0 and val[0, 0] is not None:
            row.append(float(val[0, 0]))
        else:
            row.append(np.nan)
    matrix_data.append(row)

matrix_arr = np.array(matrix_data)

fig, ax = plt.subplots(figsize=(10, 7))
# RdYlGn 是发散色图，因此零值必须位于中点。若让颜色范围自动缩放，恰好全部高于零的范围会把较弱的正 IC 涂成红色，
# 而全部低于零的范围则会把负 IC 涂成绿色。
ic_extent = float(np.nanmax(np.abs(matrix_arr))) if np.isfinite(matrix_arr).any() else 1.0
im = ax.imshow(matrix_arr, cmap="RdYlGn", aspect="auto", vmin=-ic_extent, vmax=ic_extent)

ax.set_xticks(range(len(family_labels)))
ax.set_xticklabels(family_labels, rotation=45, ha="right")
ax.set_yticks(range(len(case_order)))
ax.set_yticklabels(case_order)

# 标注单元格
for i in range(len(case_order)):
    for j in range(len(family_order)):
        val = matrix_arr[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 0.75 * ic_extent else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9, color=color)

plt.colorbar(im, ax=ax, label="Mean IC across the family's predictions", shrink=0.8)
ax.set_title("Mean IC by case study and model family")
show_with_alt(
    fig,
    "Heatmap of mean information coefficient with case studies as rows and model "
    "families as columns, each cell annotated with its value and coloured on a "
    "red-to-green scale centred on zero. Blank cells are families that case "
    "study did not run.",
)

# %% [markdown]
# <a id="signal-sharpe-heatmap"></a>
#
# ## 信号 Sharpe 热图
#
# 上方的 IC 热图衡量的是*预测质量*。这张配套热图衡量的是*信号质量*——将各模型家族的预测转为仓位后，Sharpe 的中位数。
# 两项排名往往不一致：某个家族的平均 IC 可能领先，但信号 Sharpe 中位数并不领先，反之亦然。这是对第 20.3 节将详细讨论的
# IC 与 Sharpe 脱节现象的首次具体展示。

# %%
sharpe_matrix = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("case_study", "family")
    .agg(median_sharpe=pl.col("sharpe").median())
    .pivot(on="family", index="case_study", values="median_sharpe")
)

sharpe_data = []
sharpe_rows = []
for cs in case_order:
    sub = sharpe_matrix.filter(pl.col("case_study") == cs)
    if sub.is_empty():
        continue
    row = []
    for fam in family_order:
        if fam in sub.columns:
            v = sub[fam].item()
            row.append(float(v) if v is not None else np.nan)
        else:
            row.append(np.nan)
    sharpe_data.append(row)
    sharpe_rows.append(cs)

sharpe_arr = np.array(sharpe_data)

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(sharpe_arr, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)

ax.set_xticks(range(len(family_labels)))
ax.set_xticklabels(family_labels, rotation=45, ha="right")
ax.set_yticks(range(len(sharpe_rows)))
ax.set_yticklabels(sharpe_rows)

for i in range(len(sharpe_rows)):
    for j in range(len(family_order)):
        val = sharpe_arr[i, j]
        if not np.isnan(val):
            color = "white" if abs(val) > 1.2 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

plt.colorbar(im, ax=ax, label="Median signal-stage Sharpe", shrink=0.8)
ax.set_title("Median signal-stage Sharpe by case study and model family")
show_with_alt(
    fig,
    "Heatmap of the median signal-stage Sharpe with case studies as rows and "
    "model families as columns, annotated per cell and coloured red to green on "
    "a scale from -2 to +2 centred on zero.",
)

# %% [markdown]
# 并读两张热图，可以区分排序质量与平均预测质量：前者由根据预测构建的多空组合的 Sharpe 衡量，后者由 IC 衡量。
# 一个家族的平均预测可能准确，但对极端值的排序仍可能很差，反之亦然。
#
# 家族内部的离散程度与其中心水平同样重要。如果某家族的最佳配置远高于其中位数，说明配置选择本身对结果影响很大；
# 而该选择是在验证集上作出的。

# %% tags=["results"]
_sp = (
    variant_df.filter(pl.col("sharpe").is_not_null())
    .group_by("family")
    .agg(
        median_sharpe=pl.col("sharpe").median(),
        max_sharpe=pl.col("sharpe").max(),
        n=pl.len(),
    )
    .with_columns(spread=pl.col("max_sharpe") - pl.col("median_sharpe"))
    .sort("spread", descending=True)
)
_w = _sp.row(0, named=True)
_agree = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .join(
        variant_df.filter(pl.col("sharpe").is_not_null())
        .group_by("case_study", "family")
        .agg(median_sharpe=pl.col("sharpe").median())
        .sort("median_sharpe", descending=True)
        .group_by("case_study")
        .first()
        .select("case_study", sharpe_leader="family"),
        on="case_study",
        how="inner",
    )
)
_same = _agree.filter(pl.col("family") == pl.col("sharpe_leader")).height
display(
    Markdown(
        f"Widest within-family spread: **{FAMILY_NAMES.get(_w['family'], _w['family'])}**, "
        f"whose best of {_w['n']} configurations reaches Sharpe "
        f"{_w['max_sharpe']:.2f} against a median of {_w['median_sharpe']:.2f}, "
        f"a gap of {_w['spread']:.2f}. Across the {_agree.height} case studies "
        "where both measurements exist, the family with the highest mean IC is "
        f"also the family with the highest median signal Sharpe in {_same} of "
        "them. The two rankings are related but not the same measurement, which "
        "is the disconnect Section 20.3 takes up."
    )
)

# %% [markdown]
# <a id="model-family-comparison"></a>
#
# ## 模型家族比较
#
# 哪个模型家族在不同资产类别中表现得最稳定？

# %%
family_stats = (
    ic_df.group_by("family")
    .agg(
        n_studies=pl.col("case_study").n_unique(),
        mean_ic=pl.col("ic_mean").mean(),
        median_ic=pl.col("ic_mean").median(),
        std_ic=pl.col("ic_mean").std(),
        max_ic=pl.col("ic_mean").max(),
        min_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("mean_ic", descending=True)
)

# %% [markdown]
# <a id="model-family-summary"></a>
#
# ### 模型家族汇总

# %%
family_stats

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 箱线图
ic_pandas = ic_df.to_pandas()
ic_pandas["family_label"] = ic_pandas["family"].map(FAMILY_NAMES)
sns.boxplot(
    data=ic_pandas,
    x="family_label",
    y="ic_mean",
    ax=axes[0],
    order=[FAMILY_NAMES[f] for f in family_order if f in ic_pandas["family"].values],
)
axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
axes[0].set_xlabel("")
axes[0].set_ylabel("Mean IC")
axes[0].set_title("IC Distribution by Model Family")
axes[0].tick_params(axis="x", rotation=30)

# 柱状图：正 IC 的数量
pos_counts = family_stats.with_columns(
    pct_positive=(pl.col("n_positive") / pl.col("n_studies") * 100).round(0),
)
fam_labels = [FAMILY_NAMES.get(f, f) for f in pos_counts["family"].to_list()]
axes[1].barh(fam_labels, pos_counts["pct_positive"].to_list())
axes[1].set_xlabel("% Case Studies with Positive IC")
axes[1].set_title("Model Reliability Across Asset Classes")
axes[1].set_xlim(0, 100)
for i, v in enumerate(pos_counts["pct_positive"].to_list()):
    axes[1].text(v + 1, i, f"{v:.0f}%", va="center")

show_with_alt(
    fig,
    "Left: box plots of mean IC per model family across case studies, with a "
    "reference line at zero. Right: horizontal bars giving, for each family, the "
    "percentage of the case studies it ran on where its mean IC was positive.",
)

# %% [markdown]
# <a id="ic-by-asset-class-characteristics"></a>
#
# ## 按资产类别特征观察 IC
#
# 资产池规模、频率或成本机制能否预测 IC？

# %% [markdown]
# 下方的 `best_ic` 来自 `ic_comparison.parquet`，而不是 `all_synthesis.json` 的 models 区块。该区块将各家族最大值存放在名为
# `ic_mean` 的键下；若在此读取它，就会把最大值标在与上方热图平均值相同的轴标签下。parquet 文件将两者分开：`ic_mean` 是家族平均值，
# `ic_best` 是家族最大值。

# %%
_best_ic = (
    ic_df.filter(pl.col("ic_best").is_not_null())
    .group_by("case_study")
    .agg(best_ic=pl.col("ic_best").max())
)
meta_df = (
    pl.DataFrame(
        [
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "universe_size": data["meta"]["universe_size"],
                "frequency": data["meta"]["frequency"],
                "cost_bps": data["meta"]["cost_bps"],
                "n_families": len(data["pipeline_summary"]["models"]),
            }
            for cs, data in synthesis.items()
        ]
    )
    # 内连接会剔除没有已登记 IC 的案例研究，而不是把它们用虚构的零值绘出。
    .join(_best_ic, on="case_study", how="inner")
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# IC 与资产池规模
meta_pd = meta_df.to_pandas()
axes[0].scatter(meta_pd["universe_size"], meta_pd["best_ic"], s=80)
for _, row in meta_pd.iterrows():
    axes[0].annotate(
        row["case_study"],
        (row["universe_size"], row["best_ic"]),
        fontsize=7,
        ha="center",
        va="bottom",
    )
axes[0].set_xlabel("Universe Size (instruments)")
axes[0].set_ylabel("Best IC")
axes[0].set_title("Signal Quality vs Universe Size")
axes[0].set_xscale("log")

# IC 与成本
axes[1].scatter(meta_pd["cost_bps"], meta_pd["best_ic"], s=80)
for _, row in meta_pd.iterrows():
    axes[1].annotate(
        row["case_study"], (row["cost_bps"], row["best_ic"]), fontsize=7, ha="center", va="bottom"
    )
axes[1].set_xlabel("Transaction Cost (bps per leg)")
axes[1].set_ylabel("Best IC")
axes[1].set_title("Signal Quality vs Transaction Costs")

show_with_alt(
    fig,
    "Two scatter panels, each point a case study labelled by name: best IC "
    "against universe size on a log axis, and best IC against the assumed "
    "per-leg transaction cost in basis points.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 哪个家族在哪个案例中领先，是这份注册表所呈现的结果，并非对这些家族普遍成立的事实，因此下方会据此计算，而不把结果写死。
# 重新运行后仍成立的两点是结构性的：没有任何家族在所有案例中都领先，资产池规模也不会按 IC 高低排列案例研究。

# %% tags=["results"]
_leaders = (
    ic_df.filter(pl.col("ic_mean").is_not_null())
    .sort("ic_mean", descending=True)
    .group_by("case_study")
    .first()
    .select("case_study", "family", "ic_mean")
    .sort("ic_mean", descending=True)
)
_lead_counts = _leaders.group_by("family").len().sort("len", descending=True).rows(named=True)
_fam = family_stats.row(0, named=True)
_hi, _lo = _leaders.row(0, named=True), _leaders.row(-1, named=True)
display(
    Markdown(
        f"**Highest mean IC per case study** ranges from {_lo['ic_mean']:.4f} "
        f"({_lo['case_study']}, {FAMILY_NAMES.get(_lo['family'], _lo['family'])}) "
        f"to {_hi['ic_mean']:.4f} ({_hi['case_study']}, "
        f"{FAMILY_NAMES.get(_hi['family'], _hi['family'])}).\n\n"
        "**Which family leads, and how often**: "
        + ", ".join(
            f"{FAMILY_NAMES.get(r['family'], r['family'])} {r['len']}" for r in _lead_counts
        )
        + f" of {_leaders.height}. No family leads everywhere.\n\n"
        f"**Best family average**: {FAMILY_NAMES.get(_fam['family'], _fam['family'])}, "
        f"mean IC {_fam['mean_ic']:.4f} over the {_fam['n_studies']} case studies "
        f"it ran on, positive on {_fam['n_positive']} of them."
    )
)

# %% [markdown]
# IC 与资产池规模的散点图没有显示出排序关系：资产池最大的案例研究并非 IC 最高，最小的也并非最低。即使这种关系确实存在，
# 九个数据点也不足以确立它。因此，这张图用于说明明显的混杂因素并未驱动这些差异，而不是排除这种关系。这些案例研究之间真正不同的，
# 是标签期限、特征集合，以及市场摩擦消耗了多少可预测变动——§04 将接着讨论这些问题。
#
# <a id="known-limitations"></a>
#
# ## 已知局限
#
# - 此处所有 IC 都在验证折上衡量，因此相对于选择过程属于样本内数值：配置正是依据这些 IC 选出的。§01 中的留出集比较才会体现这种选择的代价。
# - 每个家族的均值是对该家族实际扫描过的配置求平均，而不同家族和案例研究的配置数可能相差一个数量级。扫描 28 个配置的家族，
#   与扫描 150 个配置的家族，其均值精度并不相当；两者也都没有附带区间估计。
# - 案例研究没有运行某个家族时，该家族就不会出现在其中。空白单元格表示未尝试；热图不会区分从未尝试与尝试后失败这两种情况。
#
# **下一步**：[`04_signal_to_strategy`](04_signal_to_strategy.ipynb) 将探讨 IC 与 Sharpe 之间的差距。
