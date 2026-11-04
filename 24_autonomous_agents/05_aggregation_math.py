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
# <a id="from-opinions-to-probabilities"></a>
#
# # 从观点到概率
#
# **Docker 镜像**：`ml4t`
#
# 多个智能体分别为同一个问题给出了概率。直接求均值是显而易见的做法，也是很强的基线，但它会把
# 阅读同一篇文章的三个智能体当作三条独立观测，也会将意见分歧明显的面板与意见一致的面板同等对待。
# 本 Notebook 介绍改进聚合方式的计算方法，以及判断这些计算何时并不满足其假设。
#
# 这里不会调用模型。所有计算都可以直接求解，或通过对几百个合成预测执行网格搜索完成；因此值得在
# 多智能体 Notebook 之前阅读，而不是之后阅读：预测面板的价值取决于相关性和校准，而非提示词。
#
# **学习目标**：
# - 将多个概率预测合并为一个，并说明每种组合规则对预测者作出了什么假设。
# - 计算多位预测者意见一致时，将聚合概率从基准率推开多远的多样性因子。
# - 展示仅改变假设相关性时聚合概率的变化，并据此判断可以在多大程度上信任极值化。
# - 根据已解决问题的预测拟合校准指数，将其固定后，再用未参与拟合的观测值评分。
#
# **书中对应内容**：第 24 章第 24.7 节（多智能体预测系统：聚合）
#
# **前置条件**：无。本 Notebook 不会调用模型。

# %%
"""从观点到概率：多智能体预测的聚合计算。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from agent_pipeline import (
    MODEL_CALIBRATION_D,
    find_optimal_d,
    logodds_extremize,
    neyman_extremize,
    neyman_extremize_weighted,
    platt_scale,
)

from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
N_FORECASTERS = 3
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-averaging-problem"></a>
#
# ## 平均值的问题
#
# 假设三位相互独立的分析师都估计 NVIDIA 超预期的概率为 65%。简单平均结果仍然是 65%，但三条
# 独立来源意见一致时，我们应当*更加*确信，而非保持同等确信程度。
#
# **Neyman 极值化**对此进行了形式化：预测者意见一致时，聚合结果应按**多样性因子** $d$ 的比例，
# 从基准率（50%）向外推移：
#
# $$d = \sqrt{\frac{n}{1 + (n-1)\rho}}$$
#
# 其中，$n$ 是预测者人数，$\rho$ 是预测者两两之间的相关系数。
#
# $$p_{\text{extreme}} = p_{\text{base}} + d \cdot (\bar{p} - p_{\text{base}})$$

# %%
# 三位预测者的概率均为 65%，但假设的相关性不同
probs = [0.65, 0.65, 0.65]

# 相互独立（rho=0）：多样性收益最大
result_independent = neyman_extremize(probs, base=0.5, correlation=0.0)
print(
    f"Independent (ρ=0.0): d={result_independent.extremization_factor:.2f}, "
    f"p={result_independent.extremized_probability:.2f}"
)

# 假设中等相关性（rho=0.3）：示例情景
result_moderate = neyman_extremize(probs, base=0.5, correlation=0.3)
print(
    f"Moderate (ρ=0.3):    d={result_moderate.extremization_factor:.2f}, "
    f"p={result_moderate.extremized_probability:.2f}"
)

# 假设高相关性（rho=0.7）：共享研究资料的示例情景
result_correlated = neyman_extremize(probs, base=0.5, correlation=0.7)
print(
    f"Correlated (ρ=0.7):  d={result_correlated.extremization_factor:.2f}, "
    f"p={result_correlated.extremized_probability:.2f}"
)

# %% [markdown]
# **发现**：三位预测者都给出 65% 的概率时，假设相互独立，聚合结果为 76%；假设高度相关，则只有
# 67%。多样性因子 $d$ 量化了每位预测者增加多少新信息。如果他们都在阅读相同的卖方研究（$\rho=0.7$），
# 增加分析师几乎不会改变聚合结果。

# %% [markdown]
# <a id="visualizing-the-extremization-factor"></a>
#
# ## 可视化极值化因子
#
# $d$ 如何随预测者数量及其相关性变化？

# %%
# 面板 (a)：$d$ 与预测者数量的关系
correlations = [0.0, 0.1, 0.3, 0.5, 0.7]
n_range = list(range(2, 12))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for rho in correlations:
    d_values = [
        min(3.0, math.sqrt(n / (1 + (n - 1) * rho)) if (1 + (n - 1) * rho) > 0 else 1.0)
        for n in n_range
    ]
    axes[0].plot(n_range, d_values, marker="o", markersize=4, label=f"ρ={rho}")

axes[0].set_xlabel("Number of Forecasters")
axes[0].set_ylabel("Diversity Factor d")
axes[0].set_title("Correlation Caps the Diversity Benefit")
axes[0].legend()
_ = axes[0].axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="d=1 (no extremization)")

# 面板 (b)：聚合概率与相关性的关系
mean_p = 0.65
base = 0.5
rho_range = np.linspace(0, 0.9, 50)
for n in [2, 3, 5, 8]:
    agg_probs = []
    for rho in rho_range:
        d_raw = math.sqrt(n / (1 + (n - 1) * rho)) if (1 + (n - 1) * rho) > 0 else 1.0
        d = max(1.0, min(3.0, d_raw))
        p_extreme = base + d * (mean_p - base)
        agg_probs.append(max(0.01, min(0.99, p_extreme)))
    axes[1].plot(rho_range, agg_probs, label=f"n={n}")

axes[1].set_xlabel("Forecaster Correlation (ρ)")
axes[1].set_ylabel("Aggregate Probability")
axes[1].set_title("Aggregate Probability vs Correlation (mean=65%)")
axes[1].legend()
axes[1].axhline(0.65, color="gray", linestyle="--", alpha=0.5)

show_with_alt(
    fig,
    "Two mathematical plots show the extremization factor for assumed agent correlations and how those factors transform a fixed mean probability. The correlations are illustrative inputs.",
)

# %% [markdown]
# **解读**：
# 辅助函数和面板 (a) 出于实现考虑将 $d$ 限制为不超过 3.0。若不设此上限，相互独立的情况下，
# $d$ 会按 $\sqrt{n}$ 增长。此处的相关性是示例假设，并非对金融分析师间依赖关系的测量。
#
# - **(a)** 预测者越多，$d$ 越大，但边际收益递减；相关性越高，这种现象越明显。当 $\rho=0.5$ 时，
#   预测者从 3 位增至 8 位，$d$ 几乎没有变化。
# - **(b)** 相关系数为零时，8 位预测者给出 65% 的概率，聚合结果会上升至 92%。当 $\rho=0.7$ 时，
#   同样 8 位预测者的聚合结果只有 68%。**相关性限制了多样性能够带来的收益**。

# %% [markdown]
# <a id="disagreement-when-forecasters-diverge"></a>
#
# ## 分歧：预测者意见不一时
#
# 该公式使用均值、智能体数量和假设的误差相关性，不考虑概率的离散程度。若数量、基准率和相关性
# 相同，均值相等就会得到相同的聚合结果。

# %%
# 情景：专业人士意见不一
divergent = [0.30, 0.90, 0.93]
result_divergent = neyman_extremize(divergent, base=0.5, correlation=0.3)

print(f"Specialist probabilities: {divergent}")
print(f"Simple mean: {sum(divergent) / len(divergent):.2f}")
print(
    f"Neyman (ρ=0.3): {result_divergent.extremized_probability:.2f} "
    f"(d={result_divergent.extremization_factor:.2f})"
)

# 对比：意见高度一致
tight = [0.70, 0.72, 0.71]
result_tight = neyman_extremize(tight, base=0.5, correlation=0.3)

print(f"\nTight agreement: {tight}")
print(f"Simple mean: {sum(tight) / len(tight):.2f}")
print(f"Neyman (ρ=0.3): {result_tight.extremized_probability:.2f}")

# %% [markdown]
# **发现**：两个面板的均值都是 71%，且得到相同的极值化概率。第一个面板中的明显分歧值得单独检查；
# 但这个基于均值的公式不会因分歧而降低确信程度。

# %% [markdown]
# <a id="platt-scaling-post-hoc-calibration"></a>
#
# ## Platt 缩放：事后校准
#
# **Platt 缩放**根据观测到的校准情况调整概率。公式如下：
#
# $$p' = \frac{d \cdot p^a}{d \cdot p^a + (1-p)^a}$$
#
# - $a > 1$ 会使概率远离 0.5（对应置信度不足的智能体）。
# - $a < 1$ 会使概率趋近 0.5（对应过度自信的智能体）。
# - $d$ 会非对称地移动中点。
#
# 这在代数上等价于本章的逻辑参数化形式 $p' = \sigma(a \cdot \text{logit}(p) + \log d)$；
# 两种写法在 $b = \log d$ 时一致。

# %%
fig, ax = plt.subplots(figsize=(8, 6))

p_range = np.linspace(0.01, 0.99, 100)

# 不同的 a 值
for a, label in [
    (0.5, "a=0.5 (compress)"),
    (1.0, "a=1.0 (identity)"),
    (1.5, "a=1.5 (extremize)"),
    (2.0, "a=2.0 (strong extremize)"),
]:
    calibrated = [platt_scale(p, a=a, d=1.0) for p in p_range]
    ax.plot(p_range, calibrated, label=label)

ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Perfect calibration")
ax.set_xlabel("Original Probability")
ax.set_ylabel("Calibrated Probability")
ax.set_title("Platt Scaling: Effect of Parameter a")
ax.legend(loc="upper left")
ax.set_aspect("equal")
show_with_alt(
    fig,
    "Probability transformations for fixed Platt slopes are compared with the identity line. These curves illustrate the formula, not measured model calibration.",
)

# %% [markdown]
# $a$ 大于 1 时，曲线偏离对角线，概率向两端移动；$a$ 小于 1 时，曲线则向中间弯曲。某位预测者
# 需要哪个方向的调整，并非曲线本身能回答的问题。必须根据已解决问题的预测来衡量，而且测量时必须
# 使用未参与拟合转换的观测值，否则就只会报告该转换旨在产生的改善。

# %% [markdown]
# <a id="weighting-the-panel"></a>
#
# ## 对预测面板加权
#
# 智能体并非总能互换使用。如果设计能够证明某位智能体应比其他智能体权重更高——例如问题所涉行业
# 的专家，或在此类问题上有过往记录的智能体——则应采用加权均值，并相应调整面板规模。若三位智能体
# 中一位占据了大部分权重，就不能把它视作三位预测者。
#
# **赫芬达尔指数**用于衡量这种集中度。它是归一化权重平方和，其倒数表示要达到相同集中程度，
# 等权重预测者的数量应为多少：
#
# $$\text{HI} = \sum w_i^2, \qquad n_{\text{weight}} = \frac{1}{\text{HI}}$$
#
# 权重均匀时，该指标恰好等于面板规模；若所有权重都分配给一位智能体，则为 1。随后再应用相关性
# 调整 $n_{\text{adjusted}} = n_{\text{weight}} / [1 + (n_{\text{weight}} - 1)\rho]$，并以
# 调整后的数值作为 $d^2$。

# %%
# 三位智能体的置信度不同
probs_w = [0.72, 0.58, 0.65]
weights_equal = [1.0, 1.0, 1.0]
weights_skewed = [0.8, 0.3, 0.5]  # 第一位智能体最自信

result_equal = neyman_extremize_weighted(probs_w, weights_equal, base=0.5, correlation=0.3)
result_skewed = neyman_extremize_weighted(probs_w, weights_skewed, base=0.5, correlation=0.3)

pl.DataFrame(
    [
        {
            "weighting": "equal",
            "mean": result_equal.raw_probability,
            "extremized": result_equal.extremized_probability,
            "d": result_equal.extremization_factor,
            "n_eff": result_equal.effective_n,
        },
        {
            "weighting": "skewed",
            "mean": result_skewed.raw_probability,
            "extremized": result_skewed.extremized_probability,
            "d": result_skewed.extremization_factor,
            "n_eff": result_skewed.effective_n,
        },
    ]
)

# %% [markdown]
# **发现**：权重偏斜时，加权均值会向最自信的智能体（0.72）偏移；与此同时，有效样本量下降，
# 极值化幅度减小。这可以防止确信程度集中于单一意见时过度极值化。

# %% [markdown]
# <a id="log-odds-extremization"></a>
#
# ## 对数胜算极值化
#
# 这是 Neyman 方法之外的另一种方案：在**对数胜算空间**中操作，使转换自然地围绕 0.5 保持对称：
#
# $$p' = \sigma(a \cdot \text{logit}(p)), \quad \text{logit}(p) = \log\frac{p}{1-p}$$
#
# 这与 Platt 缩放效果相同，但参数含义更直观：$a > 1$ 表示极值化，$a < 1$ 表示压缩。

# %%
fig, ax = plt.subplots(figsize=(8, 6))

p_range = np.linspace(0.01, 0.99, 100)

for a, label in [
    (0.5, "a=0.5 (compress)"),
    (1.0, "a=1.0 (identity)"),
    (1.5, "a=1.5 (moderate extremize)"),
    (2.0, "a=2.0 (strong extremize)"),
]:
    calibrated = [logodds_extremize(p, a) for p in p_range]
    ax.plot(p_range, calibrated, label=label)

ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Identity")
ax.set_xlabel("Original Probability")
ax.set_ylabel("Calibrated Probability")
ax.set_title("Log-Odds Extremization")
ax.legend(loc="upper left")
ax.set_aspect("equal")
show_with_alt(
    fig,
    "Fixed log-odds scaling curves are compared with unchanged probabilities. Larger coefficients push probabilities farther from one half.",
)

# %% [markdown]
# **解读**：对数胜算极值化产生的曲线与 Platt 缩放十分相似，但所处空间更容易解释。参数 $a$ 直接
# 控制概率向 0 或 1 推移的幅度。AIA Forecaster 使用此方法进行逐模型校准。

# %% [markdown]
# <a id="per-model-calibration"></a>
#
# ## 逐模型校准
#
# 不同 LLM 的校准特征各不相同，因此最好根据历史预测逐模型调整极值化参数 $d$。下表列出的是示例
# 起始值，并非来自 AIA 论文；该论文建议对所有预测者使用统一的 $d=\sqrt{3}$，避免逐模型调参。

# %%
pl.DataFrame({"model": list(MODEL_CALIBRATION_D.keys()), "d": list(MODEL_CALIBRATION_D.values())})

# %% [markdown]
# **说明**：这些数值只是示例起点，并非论文中的常数。实际应用中，应使用自己的已解决问题预测通过
# `find_optimal_d` 调整 $d$；也可以退回论文建议的统一值 $d=\sqrt{3}$。

# %% [markdown]
# <a id="finding-the-optimal-calibration-parameter"></a>
#
# ## 寻找最优校准参数
#
# 对于一组已有结果的预测，可以通过网格搜索找到使 Brier 分数最小的 $a$ 参数。这是校准预测系统的
# 严谨方法。

# %%
# 用于演示的模拟已解决问题预测
set_global_seeds(SEED)
n_questions = 24
true_probs = np.random.beta(2, 2, n_questions)
outcomes = (np.random.random(n_questions) < true_probs).astype(float)
# 智能体略微缺乏自信（概率被推向 0.5）
raw_forecasts = [0.5 + 0.6 * (p - 0.5) + np.random.normal(0, 0.05) for p in true_probs]
raw_forecasts = [max(0.05, min(0.95, p)) for p in raw_forecasts]

result_cal = find_optimal_d(raw_forecasts, outcomes)
print(f"Optimal a:        {result_cal.optimal_d:.3f}")
print(f"Brier (before):   {result_cal.brier_before:.4f}")
print(f"Brier (after):    {result_cal.brier_after:.4f}")
print(f"Improvement:      {result_cal.improvement_pct:.1f}%")

# %%
# 可视化校准效果
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 校准前
axes[0].scatter(raw_forecasts, outcomes, alpha=0.6, s=40)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set_xlabel("Predicted Probability")
axes[0].set_ylabel("Outcome (0 or 1)")
axes[0].set_title("Before Calibration")

# 校准后
calibrated = [logodds_extremize(p, result_cal.optimal_d) for p in raw_forecasts]
axes[1].scatter(calibrated, outcomes, alpha=0.6, s=40, color="tab:orange")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[1].set_xlabel("Calibrated Probability")
axes[1].set_ylabel("Outcome (0 or 1)")
axes[1].set_title("After Calibration")

show_with_alt(
    fig,
    "Synthetic probability and outcome pairs appear before and after the declared calibration transform. This is an arithmetic demonstration, not held-out forecasting evidence.",
)

# %% [markdown]
# **发现**：最优 $a > 1$ 意味着原始预测信心不足（概率被压向 0.5）。校准后，极端预测进一步远离
# 0.5，使这组包含 24 个问题的演示数据上 Brier 分数下降。24 个问题面板中的 Brier 改善幅度主要受
# 抽样噪声影响；在部署系统中调整 $a$，需要规模更大的已解决问题预测面板和留出验证。

# %% [markdown]
# <a id="sensitivity-analysis-how-many-agents-do-you-need"></a>
#
# ## 敏感性分析：需要多少个智能体？
#
# 一个实际问题：在 LLM 调用预算既定时，应该运行多少个专业智能体？

# %%
fig, ax = plt.subplots(figsize=(8, 5))

# 固定每个智能体的概率，改变 n 和 rho
for rho in [0.1, 0.3, 0.5]:
    effective_n = []
    agent_counts = list(range(1, 11))
    for n in agent_counts:
        denom = 1 + (n - 1) * rho
        d = math.sqrt(n / denom) if denom > 0 else 1.0
        effective_n.append(d**2)

    ax.plot(agent_counts, effective_n, "o-", label=f"ρ={rho}")

ax.plot(agent_counts, agent_counts, "k--", alpha=0.3, label="n_eff = n (independent)")
ax.set_xlabel("Number of Agents")
ax.set_ylabel("Effective N (information content)")
ax.set_title("Diminishing Returns: Effective N vs Agent Count")
ax.legend()
show_with_alt(
    fig,
    "Effective panel size grows with agent count for assumed correlations and approaches the corresponding reciprocal-correlation ceiling.",
)

# %% [markdown]
# 前几个智能体会使有效规模快速上升，随后逐渐逼近一个只取决于相关性的上限：固定 $\rho > 0$ 时，
# 无论增加多少智能体，它都会趋近于 $1/\rho$。这个上限回答了预算问题。曲线转折点之后，增加智能体
# 需要付出完整成本，却只能增加一小部分观测；若想获得更多信息，应降低 $\rho$，而不是提高 $n$：
# 使用不同证据、不同表述方式和不同模型。
#
# 这是公式计算，而非测量结果。它说明给定假设相关性时公式会得出什么结论；但相关性本身尚无人估计。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **均值是其他方法必须在样本外超越的基线。** 极值化和校准都是在此基础上调整；若在评估数据上
#    拟合调整参数，就谈不上真正评估。
# 2. **极值化是在假设独立性，而不只是意见一致。** 如果智能体因阅读相同的三篇文章而意见一致，它们
#    合起来仍只提供一条观测。关键在于 $\rho$，而此公式将它作为输入，而非估计值。
# 3. **面板内的分散程度不会进入该公式。** 三位智能体分别给出 20%、65% 和 90%，与三位意见相差
#    不超过一个百分点的智能体，在相同假设相关性下会得到相同聚合结果。若要考虑分歧，就必须将其
#    纳入估计的依赖模型或改用其他规则。
# 4. **增加智能体会遇到由相关性决定、而非预算决定的上限。** 有效规模趋近于 $1/\rho$，因此应通过
#    改变智能体阅读的内容来增加多样性，而非仅仅运行更多智能体。
# 5. **校准参数应先拟合并固定，再用未见过的观测值评估。** 任何其他顺序都会用拟合数据衡量曲线对
#    这些数据点的贴合程度。
#
# **当前实现的已知局限。** 本页所有结果都以一个无人测量过的相关性为前提，而且假设面板中的预测者
# 可以互换：每一对预测者都使用同一个 $\rho$。用于确保输出定义良好的截断操作并非理论的一部分，
# 因此接近边界的聚合结果部分是由截断造成的。校准演示使用来自已知生成过程的模拟预测，这是最容易的
# 情况；真实预测面板规模较小、结果需要较长时间才能确定，而且样本并非同分布。
#
# **下一步**：[`06_multi_agent_research`](06_multi_agent_research.ipynb) 将检验多个相同研究智能体对
# 同一个问题进行预测后，是否形成值得聚合的面板，还是最终得到相同结果。
#
# **书中对应内容**：第 24.7 节讨论聚合理论，包括其与 Condorcet 陪审团定理和预测市场设计的联系。
