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
# <a id="yield-curve-decomposition-level-slope-and-curvature"></a>
#
# # 收益率曲线分解：水平、斜率与曲率
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子**
#
# 本 notebook 演示 PCA 最著名的应用之一：将美国国债收益率曲线分解为三个主要因子。
#
# **学习目标：**
# - 对国债收益率变化应用 PCA，并解读得到的因子。
# - 理解 PCA 为何特别适用于收益率曲线（宏观驱动因素的维度较低）。
# - 可视化因子载荷、时间序列和重构质量。
# - 将因子分解与实际的因子对冲联系起来。
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## 在研究框架中的位置
#
# 收益率曲线 PCA 是典型的**阶段 1**分解（图 14.9）：将收益率横截面压缩为三个正交因子。在本 notebook 中，收益率曲线分析基本止步于阶段 1：因子代表可解释的风险维度，可用于对冲和风险分解，而非收益率预测。当因子用于预测时，才需要双阶段框架中的阶段 2 和阶段 3；股票面板上的完整流程见 [`04_ipca`](04_ipca.ipynb)。本 notebook 仅使用完整样本进行描述性分解和局部敏感性分析，不包含目标变量、模型选择、回测或性能结论，因此不需要训练/验证/测试切分。
#
# **关键概念（Litterman 和 Scheinkman，1991）：**收益率曲线面板的前三个主成分具有可辨识的形式；下方的载荷图会展示每个因子的具体形态，而非要求读者直接接受标签。
#
# - PC1（水平）：整条曲线朝一个方向平移，因此所有载荷符号相同。
# - PC2（斜率）：曲线变陡或变平，因此短端和长端的载荷符号相反。
# - PC3（曲率）：曲线呈蝶式扭转，因此中段载荷与两端相反。
#
# 各因子解释的方差占比会与载荷及其 Bootstrap 区间一同打印，因为这些数值是当前样本的性质，而非收益率曲线本身的固定属性。
#
# **预备条件**：完成 [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)；需要 FRED 宏观数据。
#
# **数据来源**：FRED 宏观 parquet（标准数据，不调用 API）。使用 8 个美国国债恒定期限序列（1Y、2Y、3Y、5Y、7Y、10Y、20Y、30Y），构成足够密集的期限网格，以清晰展现经典的水平/斜率/曲率模式。
#
# **书中对应内容**：第 14 章第 14.4 节（解读收益率曲线）。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""收益率曲线分解：通过 PCA 提取水平、斜率和曲率因子。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import load_macro
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    label_line_ends,
    ml4t_palette,
    show_with_alt,
    zero_line,
)

# %%

# 期限以年计，用于所有收益率曲线图的横坐标位置
MATURITIES_YEARS = [1, 2, 3, 5, 7, 10, 20, 30]
MATURITY_LABELS = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

# %% [markdown]
# <a id="2-data-loading-treasury-yields-from-fred-parquet"></a>
#
# ## 2. 数据加载：从 FRED Parquet 获取国债收益率
#
# 我们从标准 FRED 宏观 parquet 加载 8 个国债恒定期限收益率序列（DGS1 至 DGS30）。这是 FRED 恒定期限序列中最密集的网格，包含 8 个期限点，覆盖收益率曲线从短端（1Y）到长端（30Y）的范围。

# %% tags=["parameters"]
# 生产默认值（Papermill 会在 CI 测试时覆盖）
START_DATE = "2000-01-01"
END_DATE = "2024-12-01"

# %%
# FRED 国债恒定期限序列
YIELD_SERIES = {
    "dgs1": "1Y",
    "dgs2": "2Y",
    "dgs3": "3Y",
    "dgs5": "5Y",
    "dgs7": "7Y",
    "dgs10": "10Y",
    "dgs20": "20Y",
    "dgs30": "30Y",
}

yield_cols = list(YIELD_SERIES.keys())

# %%
fred_data = load_macro(start_date=START_DATE, end_date=END_DATE)

yields = (
    fred_data.select(["timestamp"] + yield_cols)
    .sort("timestamp")
    .rename({c: YIELD_SERIES[c] for c in yield_cols})
    .drop_nulls()
)

yield_names = list(YIELD_SERIES.values())
timestamps = yields["timestamp"].to_numpy()

# %%
print(
    f"Loaded {len(yields):,} calendar observations from {timestamps[0]} "
    f"through {timestamps[-1]} across {len(yield_names)} maturities."
)

# %% [markdown]
# <a id="3-yield-curve-visualization"></a>
#
# ## 3. 收益率曲线可视化
#
# 不同日期的收益率曲线展示了样本期间期限结构的演变，从互联网泡沫后时期一直到当前较高利率环境。

# %%
observed_curve_levels = (
    yields.with_columns(
        pl.any_horizontal(pl.col(yield_names).diff() != 0).alias("observed_curve_update")
    )
    .filter(pl.col("observed_curve_update"))
    .drop("observed_curve_update")
)
n_observed_levels = len(observed_curve_levels)
sample_indices = [
    0,
    n_observed_levels // 4,
    n_observed_levels // 2,
    3 * n_observed_levels // 4,
    n_observed_levels - 1,
]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)

curve_colors = ml4t_palette(4, categorical=True) + [COLORS["neutral"]]
for idx, color in zip(sample_indices, curve_colors, strict=False):
    row = observed_curve_levels.row(idx, named=True)
    curve = [row[c] for c in yield_names]
    label = str(row["timestamp"])
    ax.plot(
        MATURITIES_YEARS,
        curve,
        marker="o",
        color=color,
        label=label,
        linewidth=2,
        markersize=7,
    )

ax.set_xlabel("Maturity (years)")
ax.set_ylabel("Yield (%)")
ax.set_xticks([1, 5, 10, 20, 30])
ax.set_xticklabels(["1Y", "5Y", "10Y", "20Y", "30Y"])
label_line_ends(ax, expand_right=0.16)
add_message_title(
    ax,
    "Treasury yield by maturity, on five selected dates",
    subtitle="Five observed Treasury curves across eight maturities, 2000-2024",
)
show_with_alt(
    fig,
    "A line chart of Treasury yield in percent against maturity in years, one line per selected "
    "date, each labelled at its right end with that date. The lines differ in level and in shape, "
    "some rising with maturity and some falling.",
)

# %% [markdown]
# <a id="4-yield-changes-for-pca"></a>
#
# ## 4. 用于 PCA 的收益率变化
#
# PCA 通常应用于收益率*变化*而非收益率水平，因为变化序列更平稳，也能捕捉我们希望建模的动态。

# %%
calendar_changes = yields.with_columns(pl.col(c).diff() for c in yield_names).drop_nulls()

# 宏观面板按日历日排列，并向前填充 FRED 观测值。因此，周末和节假日行会包含八个精确零值，并不代表新的收益率曲线观测。这里只保留真实观测值；单个期限收益率保持不变仍属于有效观测。
stale_calendar_row = pl.all_horizontal(pl.col(yield_names) == 0)
yield_changes = calendar_changes.filter(~stale_calendar_row)
n_stale_rows = len(calendar_changes) - len(yield_changes)

change_timestamps = yield_changes["timestamp"].to_numpy()

# %%
print(
    f"Retained {len(yield_changes):,} observed curve changes after removing "
    f"{n_stale_rows:,} forward-filled zero-change calendar rows."
)

# %% [markdown]
# PCA 前先标准化收益率变化（相关矩阵 PCA），使每个期限的影响不受其波动水平支配。如果各期限的方差差异具有经济意义，例如希望高波动短端主导第一主成分，一些从业者会直接对协方差矩阵应用 PCA。标准化后，各期限对因子结构的贡献相等。

# %%
scaler = StandardScaler()
changes_np = yield_changes.select(yield_names).to_numpy()
changes_scaled = scaler.fit_transform(changes_np)

# %% [markdown]
# <a id="5-pca-on-yield-changes"></a>
#
# ## 5. 对收益率变化进行 PCA
#
# PCA 将收益率变化分解为正交因子：
#
# $$z(\Delta y_i) = \beta_{i,1} f_1 + \beta_{i,2} f_2 + \beta_{i,3} f_3 + \epsilon_i$$
#
# 其中 $z(\Delta y_i)$ 是标准化的收益率变化，$f_k$ 是主成分得分，$\beta_{i,k}$ 是其相关系数 PCA 载荷。第 10 节会在应用关键利率 DV01 前，将拟合的变化转换回基点。对于八个期限，我们预计前三个主成分会重现 Litterman–Scheinkman（1991）的经典水平/斜率/曲率模式。

# %%
# 对小型矩阵而言，svd_solver='full' 是默认值；此处显式指定以便说明
pca = PCA(svd_solver="full")
pca.fit(changes_scaled)

var_explained = pca.explained_variance_ratio_
cumvar_explained = np.cumsum(var_explained)

n_meaningful = 3

# %% [markdown]
# 特征向量的符号是任意的——$v$ 与 $-v$ 描述同一方向——因此下面会固定符号，使各主成分的名称与实际含义一致：水平因子的载荷全部为正，表示收益率曲线平行上移；斜率因子长端为正、短端为负，因此正得分表示曲线变陡；曲率因子的中段载荷为正，因此正得分表示曲线中段相对两端上升。若不固定符号，半数运行可能会把曲线变平称为变陡。

# %%
loadings = pca.components_[:n_meaningful].copy()  # NumPy 数组，形状为 (n_meaningful, n_rates)
loading_names = ["PC1 (Level)", "PC2 (Slope)", "PC3 (Curvature)"]
scores_np = pca.transform(changes_scaled)

signs = np.ones(n_meaningful)
if loadings[0].mean() < 0:
    signs[0] = -1.0
if loadings[1, -1] - loadings[1, 0] < 0:
    signs[1] = -1.0
belly = np.array([1, 2, 3, 4, 5])
wings = np.array([0, 6, 7])
if loadings[2, belly].mean() - loadings[2, wings].mean() < 0:
    signs[2] = -1.0
loadings = loadings * signs[:, None]
scores_np[:, :n_meaningful] = scores_np[:, :n_meaningful] * signs

# 保存关键统计量
pc1_variance = var_explained[0] * 100
pc2_variance = var_explained[1] * 100
pc3_variance = var_explained[2] * 100
top3_cumvar = cumvar_explained[2] * 100

# %%
print(
    f"Variance shares: Level {pc1_variance:.2f}%, Slope {pc2_variance:.2f}%, "
    f"Curvature {pc3_variance:.2f}%; cumulative {top3_cumvar:.2f}%."
)

# %% [markdown]
# **解读**：PC1 解释了大部分方差；PC2 捕捉与 PC1 正交的曲线变陡/变平维度；PC3 捕捉中段与两端之间的曲率扭转。三个主成分合计解释了几乎全部日变化方差，印证 Litterman–Scheinkman 的经典发现：收益率曲线实质上是三维结构。下方的载荷会进一步确立各因子的经济含义。

# %% [markdown]
# <a id="moving-block-stability-check"></a>
#
# ### 移动区块稳定性检验
#
# 仅对全样本拟合一次 PCA，无法判断经济标签是否稳定。我们对连续的 21 个观测区块进行重采样，在每个 Bootstrap 样本内重新拟合缩放器和 PCA，再通过置换和符号对齐，将所有主成分与全样本基底匹配。由此得到的区间刻画了载荷曲线的抽样变化，同时保留收益率变化的短期依赖性。

# %%
N_BOOTSTRAP = 500
BLOCK_LENGTH = 21
RANDOM_SEED = 42

# %% [markdown]
# 循环索引采样器会不断拼接随机抽取的连续区块，直到达到原始样本长度。循环回绕可避免对样本端点进行特殊处理。


# %%
def moving_block_indices(
    n_observations: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """抽取指定长度的循环移动区块 Bootstrap 索引。"""
    n_blocks = int(np.ceil(n_observations / block_length))
    starts = rng.integers(0, n_observations, size=n_blocks)
    offsets = np.arange(block_length)
    return ((starts[:, None] + offsets) % n_observations).ravel()[:n_observations]


# %% [markdown]
# Bootstrap 主成分可能发生符号或顺序变化，但经济含义并未改变。计算区间前，使用一对一的匈牙利算法将完整正交基底与参考基底对齐。


# %%
def align_to_reference(
    candidate: np.ndarray,
    candidate_variance: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将主成分的顺序和符号与参考正交基底对齐。"""
    similarity = candidate @ reference.T
    candidate_idx, reference_idx = linear_sum_assignment(-np.abs(similarity))
    aligned = np.empty_like(candidate)
    aligned_variance = np.empty_like(candidate_variance)
    aligned_cosine = np.empty_like(candidate_variance)
    for source, target in zip(candidate_idx, reference_idx, strict=True):
        direction = 1.0 if similarity[source, target] >= 0 else -1.0
        aligned[target] = direction * candidate[source]
        aligned_variance[target] = candidate_variance[source]
        aligned_cosine[target] = abs(similarity[source, target])
    return aligned, aligned_variance, aligned_cosine


# %%
rng = np.random.default_rng(RANDOM_SEED)
reference_components = pca.components_.copy()
reference_components[:n_meaningful] = loadings
bootstrap_loadings = np.empty((N_BOOTSTRAP, n_meaningful, len(yield_names)))
bootstrap_variance = np.empty((N_BOOTSTRAP, n_meaningful))
bootstrap_cosine = np.empty((N_BOOTSTRAP, n_meaningful))

for bootstrap_id in range(N_BOOTSTRAP):
    sample_idx = moving_block_indices(len(changes_np), BLOCK_LENGTH, rng)
    sample_scaled = StandardScaler().fit_transform(changes_np[sample_idx])
    sample_pca = PCA(svd_solver="full").fit(sample_scaled)
    aligned, aligned_variance, aligned_cosine = align_to_reference(
        sample_pca.components_, sample_pca.explained_variance_ratio_, reference_components
    )
    bootstrap_loadings[bootstrap_id] = aligned[:n_meaningful]
    bootstrap_variance[bootstrap_id] = aligned_variance[:n_meaningful]
    bootstrap_cosine[bootstrap_id] = aligned_cosine[:n_meaningful]

# %%
loading_ci_low, loading_ci_high = np.percentile(bootstrap_loadings, [2.5, 97.5], axis=0)
variance_ci_low, variance_ci_high = np.percentile(bootstrap_variance * 100, [2.5, 97.5], axis=0)
median_cosine = np.median(bootstrap_cosine, axis=0)

print(
    "Median aligned loading cosine: "
    + ", ".join(
        f"{name.split()[0]} {cosine:.3f}"
        for name, cosine in zip(loading_names, median_cosine, strict=True)
    )
)

# %% [markdown]
# <a id="6-factor-loadings-figure-144"></a>
#
# ## 6. 因子载荷（图 14.4）
#
# 载荷展示各因子在不同期限上的分布。使用覆盖 1Y 至 30Y 的密集期限网格时，前三个主成分会呈现经典的水平/斜率/曲率模式。

# %%
loading_messages = [
    "PC1 loading across maturities: the level factor",
    "PC2 loading across maturities: the slope factor",
    "PC3 loading across maturities: the curvature factor",
]
component_colors = ml4t_palette(3, categorical=True)
loading_limit = 1.08 * np.max(np.abs([loading_ci_low, loading_ci_high]))

# %%
fig, axes = plt.subplots(
    3,
    1,
    figsize=FIGSIZE["grid_3x2"],
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

for i, (ax, message, color) in enumerate(
    zip(axes, loading_messages, component_colors, strict=False)
):
    loading = loadings[i]

    zero_line(ax)
    ax.fill_between(
        MATURITIES_YEARS,
        loading_ci_low[i],
        loading_ci_high[i],
        color=color,
        alpha=0.2,
        label="95% block-bootstrap interval",
    )
    ax.plot(MATURITIES_YEARS, loading, color=color, marker="o", linewidth=2.5, markersize=6)

    ax.set_ylabel("Loading")
    ax.set_ylim(-loading_limit, loading_limit)
    ax.set_xticks([1, 5, 10, 20, 30])
    ax.set_xticklabels(["1Y", "5Y", "10Y", "20Y", "30Y"])
    add_message_title(
        ax,
        message,
        subtitle="Point estimate with its block-bootstrap interval",
    )
axes[-1].set_xlabel("Maturity (years)")
show_with_alt(
    fig,
    "Three stacked panels sharing a maturity axis in years and a common loading scale. "
    "Each plots one component's loading at each maturity as a marked line, with a "
    "shaded block-bootstrap interval around it and a dashed line at zero.",
)
for i in range(3):
    print(
        f"PC{i + 1}: {var_explained[i] * 100:.1f}% of variance "
        f"[95% CI {variance_ci_low[i]:.1f}-{variance_ci_high[i]:.1f}%]"
    )

# %% [markdown]
# **PC1（水平）**：所有期限上的载荷均为近似相等的正值，表示整条曲线近似平行移动。这是收益率变化的主导模式，受到通胀预期变化和利率整体水平的驱动。
#
# **PC2（斜率）**：载荷从短端到长端单调递增（短端为负，长端为正）。PC2 为正表示曲线*变陡*（长端利率上升幅度超过短端）。斜率变化反映经济周期动态：紧缩周期中曲线通常变平，宽松周期中通常变陡。
#
# **PC3（曲率）**：曲线中段与两端的符号相反，形成“蝶式”扭转，即中间期限的变化方向不同于短端和长端。该因子反映期限溢价定价和凸性效应中的细微变化。

# %% [markdown]
# <a id="7-scree-plot"></a>
#
# ## 7. 碎石图

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

n_components = len(var_explained)

# 单个主成分的方差占比
ax1 = axes[0]
ax1.bar(range(1, n_components + 1), var_explained * 100, color=COLORS["blue"])
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Variance Explained (%)")
ax1.set_xticks(range(1, n_components + 1))
add_message_title(
    ax1,
    "Variance explained per principal component",
    subtitle="Individual correlation-PCA shares",
)

# 累计方差占比
ax2 = axes[1]
ax2.plot(
    range(1, n_components + 1),
    cumvar_explained * 100,
    color=COLORS["blue"],
    marker="o",
    linewidth=2,
    markersize=8,
)
ax2.axhline(y=95, color=COLORS["amber"], linestyle="--", alpha=0.7, label="95% threshold")
ax2.axhline(y=99, color=COLORS["copper"], linestyle="--", alpha=0.7, label="99% threshold")
ax2.set_xlabel("Number of Components")
ax2.set_ylabel("Cumulative Variance Explained (%)")
ax2.set_xticks(range(1, n_components + 1))
ax2.set_ylim(0, 105)
ax2.legend()
add_message_title(
    ax2,
    "Cumulative variance explained by component count",
    subtitle="With dashed references at the 95% and 99% levels",
)

show_with_alt(
    fig,
    "Two stacked panels. The upper is a bar chart of the share of variance each principal "
    "component explains, in percent, against component number. The lower plots the cumulative "
    "share against the number of components retained, with dashed horizontal references at the 95 "
    "and 99 percent levels.",
)

# %% [markdown]
# 第一主成分占主导，三个主成分已解释几乎全部方差，PC3 之后的成分增加的解释能力可以忽略。收益率曲线的有效维度为三，正是 Litterman 和 Scheinkman（1991）在美国国债市场记录的水平/斜率/曲率结构。

# %% [markdown]
# <a id="8-factor-shock-time-series"></a>
#
# ## 8. 因子冲击时间序列
#
# PCA 是对收益率*变化*拟合的，因此其得分是每日冲击，而非收益率水平。将每个得分除以拟合得到的标准差，就可以在可比尺度上呈现三个主成分。63 个观测值的滚动均值可以揭示近期曲线变化的持续方向，同时不会将这些变化错误标记为曲线水平或倒挂状态。

# %%
factor_names = ["Level", "Slope", "Curvature"]
scores_for_plot = scores_np[:, :n_meaningful]
factor_zscores = scores_for_plot / np.sqrt(pca.explained_variance_[:n_meaningful])
ROLLING_WINDOW = 63
rolling_factor_shocks = np.column_stack(
    [
        np.convolve(
            factor_zscores[:, component],
            np.ones(ROLLING_WINDOW) / ROLLING_WINDOW,
            mode="valid",
        )
        for component in range(n_meaningful)
    ]
)
rolling_timestamps = change_timestamps[ROLLING_WINDOW - 1 :]

# %%
fig, axes = plt.subplots(
    n_meaningful,
    1,
    figsize=FIGSIZE["grid_3x2"],
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
shock_messages = [
    "Level factor score over time",
    "Slope factor score over time",
    "Curvature factor score over time",
]
shock_limit = 1.05 * np.max(np.abs(rolling_factor_shocks))

for i, (ax, name, message, color) in enumerate(
    zip(axes, factor_names, shock_messages, component_colors, strict=False)
):
    ax.plot(rolling_timestamps, rolling_factor_shocks[:, i], color=color, linewidth=1.1)
    zero_line(ax)
    ax.set_ylabel(name, fontsize=12)
    ax.set_ylim(-shock_limit, shock_limit)
    ax.tick_params(axis="both", labelsize=11)
    add_message_title(ax, message, subtitle="63-observation mean standardized shock")

axes[-1].set_xlabel("Date", fontsize=12)
show_with_alt(
    fig,
    "Three stacked panels sharing a date axis, one per component, each plotting that component's "
    "standardized factor score over time against a dashed line at zero.",
)

# %% [markdown]
# 快速宽松期间，滚动水平冲击会显著转负；紧缩阶段则转正。斜率和曲率序列分别刻画近期曲线变陡/变平和蝶式变化方向。这些是描述性变化，并非衰退信号或当前曲线水平估计；要解释各阶段的经济原因，还需要本 PCA 之外的信息。

# %% [markdown]
# <a id="9-reconstruction-quality"></a>
#
# ## 9. 重构质量
#
# 使用前 $K$ 个主成分重构收益率变化：
#
# $$\Delta \hat{y} = F_K \Lambda_K^T$$
#
# 其中 $F_K$ 为 $(T \times K)$ 得分矩阵，$\Lambda_K$ 为 $(K \times N)$ 载荷矩阵。由于三个因子已解释几乎全部方差，重构的收益率变化应能在各期限上紧密跟踪实际值。

# %%
# 使用前三个主成分重构收益率变化
n_reconstruct = 3
# 确保一致使用符号已校正的得分和载荷
scores_3pc = scores_np[:, :n_reconstruct]
reconstructed_scaled = scores_3pc @ loadings[:n_reconstruct]
reconstructed_np = scaler.inverse_transform(reconstructed_scaled)

# 按期限计算重构 RMSE（单位：基点）
actual_std_bps = changes_np.std(axis=0) * 100
rmse_bps = np.sqrt(((changes_np - reconstructed_np) ** 2).mean(axis=0)) * 100
rmse_ratio_pct = rmse_bps / actual_std_bps * 100

# %%
# 叠加展示近期实际变化与重构变化，并汇总所有期限
target = "10Y"
target_idx = yield_names.index(target)
recent_observations = 504
recent_slice = slice(-recent_observations, None)
recent_tick_indices = np.linspace(
    len(change_timestamps) - recent_observations, len(change_timestamps) - 1, 3, dtype=int
)
recent_tick_dates = change_timestamps[recent_tick_indices]
recent_tick_labels = [np.datetime_as_string(date, unit="M") for date in recent_tick_dates]

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], constrained_layout=True)
axes[0].plot(
    change_timestamps[recent_slice],
    changes_np[recent_slice, target_idx] * 100,
    color=COLORS["blue"],
    linewidth=0.9,
    label="Actual",
)
axes[0].plot(
    change_timestamps[recent_slice],
    reconstructed_np[recent_slice, target_idx] * 100,
    color=COLORS["amber"],
    linewidth=0.9,
    label=f"Reconstructed ({n_reconstruct} PCs)",
)
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Observed change (bps)")
axes[0].set_xticks(recent_tick_dates, recent_tick_labels)
axes[0].legend()
add_message_title(
    axes[0],
    "Observed and three-component reconstructed 10Y changes",
    subtitle="The most recent stretch of the sample",
)

rmse_positions = np.arange(len(yield_names))
axes[1].bar(rmse_positions, rmse_ratio_pct, color=COLORS["blue"])
axes[1].set_xlabel("Maturity")
axes[1].set_ylabel("RMSE / observed standard deviation (%)")
axes[1].set_ylim(0, 22)
axes[1].set_xticks(rmse_positions, yield_names)
axes[1].tick_params(axis="x", labelsize=8)
for position, ratio in zip(rmse_positions, rmse_ratio_pct, strict=True):
    axes[1].text(position, ratio + 0.5, f"{ratio:.1f}", ha="center", fontsize=7)
add_message_title(
    axes[1],
    "Reconstruction error by maturity",
    subtitle="RMSE as a percentage of that maturity's observed-change volatility",
)

show_with_alt(
    fig,
    "Two panels. The left plots the observed daily change in the 10-year yield in basis points "
    "against date, over the most recent stretch of the sample, with the three-component "
    "reconstruction drawn over it. The right is a bar chart of reconstruction RMSE as a "
    "percentage of observed-change volatility, one bar per maturity, each labelled with its "
    "value.",
)

# %% [markdown]
# **如何解读**：右侧面板的柱形是关键——每根柱形表示某一期限的重构误差占该期限实际变化幅度的比例；柱形较低表示三个因子能够解释该期限的大部分变化，柱形较高则表示解释能力较弱。归一化使得不同期限之间可以比较；若直接比较原始 RMSE，实际上只是在按波动率给期限排序。
#
# 左侧面板以日度分辨率展示同一情况，值得与柱形图一起查看：某一期限的总体误差可能看起来尚可，但仍可能在个别日期上偏差很大。剩余部分是三因子基底无法表示的变化，而 PCA 本身无法说明其成因。

# %% [markdown]
# <a id="10-practical-application-generalized-duration"></a>
#
# ## 10. 实际应用：广义久期
#
# 低维结构有助于高效对冲。投资组合经理无需分别管理数十只债券的敞口，而是中和三个因子敞口：水平、斜率和曲率敏感度。
#
# 1. **水平久期**：对平行移动的敏感度（传统 DV01）。
# 2. **斜率久期**：对曲线变陡/变平的敏感度。
# 3. **曲率久期**：对蝶式扭转的敏感度。
#
# 这种“广义久期”框架可使用美国国债期货、利率互换等流动性较高的工具，针对收益率曲线的特定变化进行更精确的对冲。完整对冲讨论见第 14 章第 14.4 节。

# %% [markdown]
# 每个载荷都处于标准化收益率空间，不能直接用于对冲。下方会将其转换回基点，这是关键利率 DV01 轮廓使用的单位；这样二者相乘即可得到单位因子得分对应的敞口。

# %%
factor_moves_bps = loadings * scaler.scale_[None, :] * 100

# 示例投资组合的关键利率 DV01 轮廓，单位为每基点 1,000 美元。
portfolio_krd = np.array([0.10, 0.25, 0.40, 0.80, 1.20, 1.60, 1.20, 0.80])
unhedged_factor_exposure = factor_moves_bps @ portfolio_krd

# 使用 2Y、10Y 和 30Y 关键利率工具作为三个相互独立的对冲方向。
hedge_indices = np.array([1, 5, 7])
hedge_positions = np.linalg.solve(factor_moves_bps[:, hedge_indices], -unhedged_factor_exposure)
hedged_krd = portfolio_krd.copy()
hedged_krd[hedge_indices] += hedge_positions
hedged_factor_exposure = factor_moves_bps @ hedged_krd

assert np.max(np.abs(hedged_factor_exposure)) < 1e-10

# %%
positions = np.arange(len(yield_names))
factor_positions = np.arange(n_meaningful)
width = 0.36
panel_specs = [
    (
        positions,
        portfolio_krd,
        hedged_krd,
        yield_names,
        "After hedge",
        "Key-rate maturity",
        "Key-rate DV01 ($1,000 per bp)",
        "Key-rate DV01 by maturity, before and after the hedge",
    ),
    (
        factor_positions,
        unhedged_factor_exposure,
        hedged_factor_exposure,
        factor_names,
        "After hedge",
        "Factor",
        "Factor exposure ($1,000 per score unit)",
        "Factor exposure by component, before and after the hedge",
    ),
]

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
for ax, spec in zip(axes, panel_specs, strict=True):
    x, before, after, tick_labels, after_label, xlabel, ylabel, title = spec
    ax.bar(x - width / 2, before, width, label="Before hedge", color=COLORS["blue"])
    ax.bar(x + width / 2, after, width, label=after_label, color=COLORS["amber"])
    zero_line(ax)
    if len(x) > 3:
        shown = np.array([0, 1, 3, 5, 7])
        ax.set_xticks(x[shown], np.asarray(tick_labels)[shown])
    else:
        ax.set_xticks(x, tick_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend()
    add_message_title(ax, title)
show_with_alt(
    fig,
    "Two stacked panels comparing the position before and after the hedge, with paired bars in "
    "each. The upper gives key-rate DV01 in thousands of dollars per basis point at each "
    "maturity, against a line at zero; the lower gives exposure to each of the three factors in "
    "thousands of dollars per unit of factor score.",
)

# %% [markdown]
# **发现**：在这个局部线性示例中，配置三种彼此独立的关键利率工具，可以将拟合得到的三个因子敞口都降至数值上的零。这只是代数意义上的敞口匹配，并非回测。生产级对冲还必须将目标权重映射到实际期货或互换，并考虑凸性、持有收益、基差风险、流动性和交易成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **八个期限、三个关键方向。** 可通过累计方差图核验这一结论，打印的占比则说明总方差如何分配到三个因子。载荷形态对应 Litterman 和 Scheinkman 于 1991 年记录的水平、斜率和曲率结构；移动区块 Bootstrap 则衡量这些形态有多少由当前样本确定，而非由重采样造成。
#
# 2. **宏观驱动因素维度较低**：收益率曲线可压缩，反映其底层驱动因素（通胀预期、经济周期、期限溢价）本身也是低维的。这与股票形成鲜明对比：股票除了较少的系统性核心因子外，还存在数千个特异因子。
#
# 3. **实际对冲**：关键利率示例展示了三个相互独立的对冲方向如何中和拟合得到的水平、斜率和曲率敞口。这只是局部敏感性计算，并非实际对冲绩效的证据。
#
# **下一步**：时变因子模型会依据可观测特征扩展 PCA，详见 [`04_ipca`](04_ipca.ipynb)。
