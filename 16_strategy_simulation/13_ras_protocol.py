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
# <a id="charging-a-strategy-for-the-class-it-was-chosen-from"></a>
#
# # 根据策略所属的候选类别向其收取复杂度代价
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第16章，§16.7——策略层面的过拟合控制。
#
# 本 notebook 演示如何使用 `ml4t-diagnostic` 中的 Rademacher Anti-Serum（RAS）协议检测回测过拟合。
#
# **学习目标**
#
# - 估计有限策略类别的经验 Rademacher 复杂度。
# - 在对结果进行年化之前，先以原生频率单位应用 RAS 界限。
# - 比较 RAS 和折减 Sharpe 比率（DSR）的假设与输出。
# - 解读针对 Sharpe 比率、信息系数和参数网格的 RAS 诊断结果。
#
# **前置条件**：熟悉 Sharpe 比率、信息系数、多重检验和 NumPy 数组运算。
#
# <a id="two-corrections-two-different-questions"></a>
#
# ## 两种校正，回答两个不同问题
#
# | 方面 | DSR | RAS |
# |--------|-----|-----|
# | 相关性 | 原始试验数需要另行调整为有效试验数 | 使用候选策略表现矩阵 |
# | 假设 | Sharpe 抽样的渐近近似 | 有限样本次高斯下界 |
# | 输出 | 超过选择基准的尾部概率 | 表现下界 |
# | 计算方式 | 已知试验统计量后可用闭式计算 | 蒙特卡洛复杂度估计 |
#
# <a id="the-vocabulary-defined-once"></a>
#
# ## 术语（在此统一定义）
#
# - **Rademacher 复杂度（R̂）**：衡量一个候选类别拟合随机符号的能力。
# - **Massart 界限**：针对有限候选类别、考虑尺度的上界。
# - **RAS 调整**：θ ≥ θ̂ - 2R̂ - estimation_error
# - **数据窥探偏差**：选择“最佳”策略所造成的选择偏差。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Paleologo, G. (2024). "Elements of Quantitative Investing", Chapter 8
# - Mohri, Rostamizadeh & Talwalkar (2018). "Foundations of Machine Learning"

# %%
"""演示在策略选择中如何应用 Rademacher 复杂度调整。"""

import math

import numpy as np

# 可视化
import plotly.graph_objects as go

# ml4t-diagnostic 中的 RAS 函数
from ml4t.diagnostic.evaluation.stats import (
    deflated_sharpe_ratio_from_statistics,
    rademacher_complexity,
    ras_ic_adjustment,
    ras_sharpe_adjustment,
)
from plotly.subplots import make_subplots
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
N_SIMULATIONS = 5000
CLASS_PERIODS = 252
CLASS_CANDIDATES = 100
SWEEP_PERIODS = 504
SWEEP_CANDIDATES = 500
IC_PERIODS = 252
IC_SIGNALS = 50
IC_TRUE_SIGNALS = 5
IC_TRUE_VALUE = 0.03
IC_KAPPA = 0.1
IC_HURDLE = 0.01
GRID_HURDLE = 0.5
HOURLY_DAYS = 90
CHECK_SHARPE = 1.0
CHECK_SAMPLES = 504
CHECK_TRIALS = 100
CHECK_VARIANCE = 0.3
CONFIDENCE = 0.05
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **蒙特卡洛抽样次数。** 复杂度估计所平均的随机符号向量数量。它只影响复杂度数值的精度。
#
# **候选类别实验。** 设定候选数量和历史长度。本节会在固定数量下比较独立、相关和相同的候选集合。固定数量和历史长度，才能让比较反映依赖关系，而非集合规模。
#
# **扫描实验。** 在一个规模更大、彼此相关的候选集合上应用 Sharpe 调整。候选越多，统计惩罚越大；历史越长，统计惩罚越小。
#
# **信号实验。** 设定候选信号数量、其中真实信号的数量，以及真实信号的强度。这些值让少数真实信号处在大量噪声之中，而该调整正是为此类情况设计的。
#
# **置信设置。** 该界限所允许的失败概率。数值越小，保证越强，相应的统计惩罚也越大。

# %%
set_global_seeds(SEED)
EULER_MASCHERONI = 0.5772156649

# %% [markdown]
# <a id="a-deflated-sharpe-ratio-to-compare-against"></a>
#
# ### 用于比较的折减 Sharpe 比率
#
# 这里提供一个自包含的 DSR 辅助函数，以便在同一组数据上比较其输出与 RAS 调整结果。


# %%
def _expected_max_sharpe(variance_trials: float, n_trials: int) -> float:
    """计算原生抽样频率下多次试验 Sharpe 最大值的期望。"""
    if n_trials <= 1 or variance_trials <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - (1.0 / n_trials))
    z2 = stats.norm.ppf(1.0 - (np.exp(-1.0) / n_trials))
    weight = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    return float(np.sqrt(variance_trials) * weight)


# %% [markdown]
# 格式化函数将原生频率计算与年化展示分开，避免 DSR 基准和观测 Sharpe 以不同单位进行比较。


# %%
def _format_dsr_result(
    probability: float,
    z_score: float,
    expected_max: float,
    annualizer: float,
    observed_sharpe: float,
    confidence_level: float,
) -> dict[str, float | bool]:
    """以本 notebook 使用的年化尺度返回 DSR 各组成项。"""
    expected_max_annual = expected_max * annualizer
    return {
        "dsr": probability,
        "z_score": z_score,
        # 使用 `sf` 而非 `1 - cdf`：用1减去一个接近1的概率会因相消而只留下少数有效数字；当 z = 9 时，结果会恰好变成0。
        "p_value": float(stats.norm.sf(z_score)),
        "expected_max_sharpe": expected_max_annual,
        "adjusted_sharpe": observed_sharpe - expected_max_annual,
        "is_significant": probability >= confidence_level,
    }


# %% [markdown]
# 本地 DSR 辅助函数明确展示了该单位换算。它是下面固定输入比较所用的教学基准，并非用于替代库实现。


# %%
def deflated_sharpe_ratio(
    observed_sharpe: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_samples: int = 252,
    n_trials: int = 1,
    variance_trials: float = 0.0,
    confidence_level: float = 0.95,
    return_format: str = "probability",
    return_components: bool = False,
    periods_per_year: int = 252,
) -> float | dict[str, float | bool]:
    """根据年化 Sharpe 统计量和原生频率观测值计算 DSR。"""
    annualizer = np.sqrt(periods_per_year)
    observed_native = observed_sharpe / annualizer
    variance_native = max(variance_trials, 0.0) / periods_per_year
    expected_max = _expected_max_sharpe(variance_native, n_trials)
    variance = 1.0 - skewness * observed_native + ((kurtosis - 1.0) / 4.0) * observed_native**2
    denominator = np.sqrt(max(variance, 1e-12))
    z_score = (observed_native - expected_max) * np.sqrt(max(n_samples - 1, 1)) / denominator
    probability = float(stats.norm.cdf(z_score))
    components = _format_dsr_result(
        probability, float(z_score), expected_max, annualizer, observed_sharpe, confidence_level
    )
    if return_components:
        return components
    if return_format == "probability":
        return probability
    if return_format == "zscore":
        return float(z_score)
    if return_format == "adjusted_sharpe":
        return float(components["adjusted_sharpe"])
    if return_format == "p_value":
        return float(components["p_value"])
    raise ValueError(f"Unknown return_format: {return_format}")


# %% [markdown]
# <a id="the-same-inputs-through-the-library"></a>
#
# ### 使用库处理相同输入
#
# 上面的辅助函数将论文公式写了出来，并在非正态方差项中使用观测 Sharpe。该库则在调整后的基准处计算方差，还支持此辅助函数不具备的校正，因此两者的结果在整体行为上相符，但数值不会精确到最后一位。这里展示这一比较，是为了让差异一目了然，而非留待之后才发现。

# %%
local_probability = deflated_sharpe_ratio(
    observed_sharpe=CHECK_SHARPE,
    skewness=0.0,
    kurtosis=3.0,
    n_samples=CHECK_SAMPLES,
    n_trials=CHECK_TRIALS,
    variance_trials=CHECK_VARIANCE,
    return_format="probability",
)
library_probability = deflated_sharpe_ratio_from_statistics(
    observed_sharpe=CHECK_SHARPE / np.sqrt(252),
    n_samples=CHECK_SAMPLES,
    n_trials=CHECK_TRIALS,
    variance_trials=CHECK_VARIANCE / 252,
    skewness=0.0,
    excess_kurtosis=0.0,
).probability
print(f"Local implementation: {local_probability:.4f}")
print(f"ml4t-diagnostic:      {library_probability:.4f}")

# %% [markdown]
# <a id="1-what-rademacher-complexity-measures"></a>
#
# ## 1. Rademacher 复杂度衡量什么
#
# Rademacher 复杂度衡量一组策略拟合随机噪声的能力：
#
# $$\hat{R} = \mathbb{E}_\epsilon\left[\max_n \frac{\epsilon^T x^n}{T}\right]$$
#
# 其中，$\epsilon$ 是由相互独立的随机符号构成的向量，每个符号以相同概率取正一或负一。


# %%
def normalize_column_norms(values: np.ndarray) -> np.ndarray:
    """将每个候选路径归一化至欧几里得范数 sqrt(T)。"""
    target_norm = np.sqrt(values.shape[0])
    norms = np.linalg.norm(values, axis=0)
    return values * (target_norm / np.maximum(norms, 1e-12))


# %% [markdown]
# Massart 有限类界限取决于候选路径范数的最大值。当输入矩阵未归一化时，保留该尺度至关重要。


# %%
def massart_upper_bound(performance: np.ndarray) -> float:
    """以矩阵的原生单位返回 Massart 有限类界限。"""
    n_periods, n_candidates = performance.shape
    max_norm = np.linalg.norm(performance, axis=0).max()
    return float(max_norm * np.sqrt(2 * np.log(n_candidates)) / n_periods)


# %%
class_rng = np.random.default_rng(SEED)
class_shape = (CLASS_PERIODS, CLASS_CANDIDATES)

X_uncorrelated = normalize_column_norms(class_rng.standard_normal(class_shape))
base_strategy = class_rng.standard_normal(CLASS_PERIODS)
X_correlated = normalize_column_norms(
    base_strategy[:, None] + class_rng.standard_normal(class_shape) * 0.1
)
X_identical = normalize_column_norms(np.repeat(base_strategy[:, None], CLASS_CANDIDATES, axis=1))

R_uncorrelated = rademacher_complexity(X_uncorrelated, N_SIMULATIONS, SEED)
R_correlated = rademacher_complexity(X_correlated, N_SIMULATIONS, SEED)
R_identical = rademacher_complexity(X_identical, N_SIMULATIONS, SEED)
massart_bound = massart_upper_bound(X_uncorrelated)

print(f"Candidates in each class: {CLASS_CANDIDATES}, over {CLASS_PERIODS} periods")
print(f"Massart bound for this count and scale: {massart_bound:.4f}")
print(f"  Independent candidates: {R_uncorrelated:.4f} ({R_uncorrelated / massart_bound:.0%})")
print(f"  Correlated candidates:  {R_correlated:.4f} ({R_correlated / massart_bound:.0%})")
print(f"  Identical candidates:   {R_identical:.4f} ({R_identical / massart_bound:.0%})")

# %%
# 将经验复杂度与共同的归一化界限进行比较。
fig = go.Figure()

strategies = ["Uncorrelated", "Correlated", "Identical"]
R_values = [R_uncorrelated, R_correlated, R_identical]

fig.add_trace(
    go.Bar(
        x=strategies,
        y=R_values,
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["positive"]],
        name="R̂",
    )
)

fig.add_hline(
    y=massart_bound,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="Massart's bound",
)

fig.update_layout(
    title="Rademacher complexity by candidate correlation structure",
    yaxis_title="Rademacher Complexity (R̂)",
    height=400,
)

show_plotly_with_alt(
    fig,
    (
        f"Bar chart of the estimated Rademacher complexity for {len(strategies)} candidate-"
        "class structures, one bar per structure, with a dashed red line marking Massart's "
        "bound for a finite class of this size. The bound depends only on the candidate "
        "count, so it is the same for every bar and is what each estimate is being read "
        "against."
    ),
)

# %% [markdown]
# 在候选数、样本量和列范数固定时，这个构造类别中共同变动越多，经验复杂度越低。因此，RAS 能够区分紧密相关的参数族与数量相同、但几乎相互独立的一组试验。

# %% [markdown]
# <a id="2-the-charge-applied-to-a-candidate-class"></a>
#
# ## 2. 对候选类别施加的统计惩罚
#
# 下面的界限是 Paleologo 提出的 Rademacher Anti-Serum 方法：
#
# $$\theta_n \geq \hat{\theta}_n - 2\hat{R} - 3\sqrt{\frac{2\log(2/\delta)}{T}} - \sqrt{\frac{2\log(2N/\delta)}{T}}$$
#
# 该界限中的每一项都采用每期、经过波动率标准化的收益单位。观测估计值和下界只在展示时进行年化。

# %%
sweep_rng = np.random.default_rng(SEED)
sweep_base = sweep_rng.standard_normal(SWEEP_PERIODS) * 0.01 + 0.0002
strategy_returns = (
    sweep_base[:, None] + sweep_rng.standard_normal((SWEEP_PERIODS, SWEEP_CANDIDATES)) * 0.005
)

# 将每条路径转换为每期 Sharpe 单位，但不去除其均值。
return_volatility = np.std(strategy_returns, axis=0, ddof=1)
standardized_returns = strategy_returns / return_volatility
observed_sharpe_native = np.mean(standardized_returns, axis=0)
observed_sharpe = observed_sharpe_native * np.sqrt(252)

print(f"Candidates: {SWEEP_CANDIDATES} over {SWEEP_PERIODS} days")
print(f"  Largest observed annualized Sharpe: {np.max(observed_sharpe):.3f}")
print(f"  Mean:                               {np.mean(observed_sharpe):.3f}")
print(f"  Smallest:                           {np.min(observed_sharpe):.3f}")

# %%
R_hat = rademacher_complexity(standardized_returns, N_SIMULATIONS, SEED)
massart_returns = massart_upper_bound(standardized_returns)

print(f"Rademacher complexity of this candidate class: {R_hat:.4f}")
print(f"Massart bound for the same count and scale:    {massart_returns:.4f}")
print(f"The class realizes {R_hat / massart_returns:.0%} of the bound")

# %%
# 先以原生单位应用界限，再将结果年化以供展示。
adjusted_sharpe_native = ras_sharpe_adjustment(
    observed_sharpe=observed_sharpe_native,
    complexity=R_hat,
    n_samples=SWEEP_PERIODS,
    n_strategies=SWEEP_CANDIDATES,
    delta=CONFIDENCE,
)
adjusted_sharpe = adjusted_sharpe_native * np.sqrt(252)

# 比较正的点估计和正的 RAS 下界。
n_positive_raw = np.sum(observed_sharpe > 0)
n_positive_ras = np.sum(adjusted_sharpe > 0)

sweep_best = int(np.argmax(observed_sharpe))
print("Candidates whose Sharpe is positive:")
print(
    f"  As a point estimate:  {n_positive_raw}/{SWEEP_CANDIDATES}"
    f" ({n_positive_raw / SWEEP_CANDIDATES:.0%})"
)
print(
    f"  As a lower bound:     {n_positive_ras}/{SWEEP_CANDIDATES}"
    f" ({n_positive_ras / SWEEP_CANDIDATES:.0%})"
)
print("Largest observed candidate:")
print(f"  Point estimate: {observed_sharpe[sweep_best]:.3f}")
print(f"  Lower bound:    {adjusted_sharpe[sweep_best]:.3f}")
print(f"  Charged:        {observed_sharpe[sweep_best] - adjusted_sharpe[sweep_best]:.3f}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Lower bound against estimate", "Both distributions"],
)

fig.add_trace(
    go.Scatter(
        x=observed_sharpe,
        y=adjusted_sharpe,
        mode="markers",
        marker=dict(
            size=5,
            color=np.where(adjusted_sharpe > 0, COLORS["positive"], COLORS["negative"]),
            opacity=0.5,
        ),
        name="Candidates",
    ),
    row=1,
    col=1,
)

sr_range = [float(np.min(observed_sharpe)), float(np.max(observed_sharpe))]
fig.add_trace(
    go.Scatter(
        x=sr_range,
        y=sr_range,
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="No adjustment",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=observed_sharpe,
        name="Observed",
        marker_color=COLORS["blue"],
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Histogram(
        x=adjusted_sharpe,
        name="RAS lower bound",
        marker_color=COLORS["amber"],
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=2,
)

fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"], row=1, col=1)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["negative"], row=1, col=1)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["negative"], row=1, col=2)

fig.update_layout(
    title=(
        "RAS lower bound and observed Sharpe across the candidate set"
        f"<br><sup>{SWEEP_CANDIDATES} correlated candidates over {SWEEP_PERIODS} days; "
        "annualized Sharpe ratios</sup>"
    ),
    height=430,
    barmode="overlay",
    margin=dict(t=110),
)
fig.update_xaxes(title_text="Observed Sharpe ratio", row=1, col=1)
fig.update_yaxes(title_text="Lower bound on the Sharpe ratio", row=1, col=1)
fig.update_xaxes(title_text="Annualized Sharpe ratio", row=1, col=2)
fig.update_yaxes(title_text="Candidate count", row=1, col=2)

show_plotly_with_alt(
    fig,
    (
        f"Two panels over a sweep of {SWEEP_CANDIDATES:,} correlated candidates. The left "
        "panel scatters the RAS lower bound against the observed Sharpe, one point per "
        "candidate, with a dashed diagonal marking no adjustment. The right panel overlays "
        "two histograms on one Sharpe axis, the observed ratios and the adjusted lower "
        "bounds, so the shift between them is the adjustment. Correlated rather than "
        "independent candidates, because that is the case the Rademacher bound is meant to "
        "handle."
    ),
)

# %% [markdown]
# 下界分布位于点估计左侧，因为 RAS 会针对类别复杂度和有限样本不确定性同时施加统计惩罚。因此，仅有一个看起来不错的入选 Sharpe 还不够：下界必须越过决策门槛，证据才能经得住搜索校正。

# %% [markdown]
# <a id="3-the-same-class-through-both-corrections"></a>
#
# ## 3. 用两种校正处理同一类别
#
# 比较两种多重检验校正。

# %%
# 比较 RAS 和 DSR
best_sharpe = np.max(observed_sharpe)
variance_trials = np.var(observed_sharpe, ddof=1)

# DSR 分析
dsr_result = deflated_sharpe_ratio(
    observed_sharpe=best_sharpe,
    n_trials=SWEEP_CANDIDATES,
    variance_trials=variance_trials,
    n_samples=SWEEP_PERIODS,
    return_components=True,
)

# RAS 分析（最佳策略）
ras_adjusted_best = adjusted_sharpe[sweep_best]

print("=== RAS vs DSR Comparison ===")
print(f"\nBest observed Sharpe: {best_sharpe:.3f}")
print("\nDSR Analysis:")
print(f"  Expected max (E[max]): {dsr_result['expected_max_sharpe']:.3f}")
print(f"  DSR probability: {dsr_result['dsr']:.3f}")
print(f"  p-value: {dsr_result['p_value']:.4f}")

print("\nRAS Analysis:")
print(f"  Rademacher complexity: {R_hat:.4f}")
print(f"  Adjusted SR: {ras_adjusted_best:.3f}")
print(f"  Adjustment magnitude: {best_sharpe - ras_adjusted_best:.3f}")
print(f"  Positive 95% lower bound: {'Yes' if ras_adjusted_best > 0 else 'No'}")

# %% [markdown]
# DSR 和 RAS 回答的问题不同。DSR 报告相对于选择基准的尾部概率，RAS 则报告有限样本下界。两者一起解读，可以避免把概率误认为有保证的最低表现。

# %% [markdown]
# <a id="4-the-same-charge-on-signal-quality-rather-than-returns"></a>
#
# ## 4. 将相同代价应用于信号质量，而非收益

# %%
ic_rng = np.random.default_rng(SEED)
ic_matrix = ic_rng.uniform(-0.05, 0.05, size=(IC_PERIODS, IC_SIGNALS))
ic_matrix[:, :IC_TRUE_SIGNALS] += IC_TRUE_VALUE
observed_ic = np.mean(ic_matrix, axis=0)

print(f"Candidate signals: {IC_SIGNALS}, of which {IC_TRUE_SIGNALS} carry a real value")
print(f"Observations per signal: {IC_PERIODS}")
print(f"Largest observed mean:   {np.max(observed_ic):.4f}")
print(f"Mean across candidates:  {np.mean(observed_ic):.4f}")

# %%
# 使用与调整方法相同的有界 IC 单位计算复杂度。
R_hat_ic = rademacher_complexity(ic_matrix, N_SIMULATIONS, SEED)

# 对 IC 应用 RAS 调整。
adjusted_ic = ras_ic_adjustment(
    observed_ic=observed_ic,
    complexity=R_hat_ic,
    n_samples=IC_PERIODS,
    delta=CONFIDENCE,
    kappa=IC_KAPPA,
)

ic_above_raw = int(np.sum(observed_ic > IC_HURDLE))
ic_above_ras = int(np.sum(adjusted_ic > IC_HURDLE))
real_above_raw = int(np.sum(observed_ic[:IC_TRUE_SIGNALS] > IC_HURDLE))
real_above_ras = int(np.sum(adjusted_ic[:IC_TRUE_SIGNALS] > IC_HURDLE))
noise_above_raw = int(np.sum(observed_ic[IC_TRUE_SIGNALS:] > IC_HURDLE))
noise_above_ras = int(np.sum(adjusted_ic[IC_TRUE_SIGNALS:] > IC_HURDLE))

print(f"Rademacher complexity of the signal class: {R_hat_ic:.4f}")
print(f"Signals clearing the hurdle, as a point estimate: {ic_above_raw}/{IC_SIGNALS}")
print(f"Signals clearing it as a lower bound:             {ic_above_ras}/{IC_SIGNALS}")
print(f"  Of the {IC_TRUE_SIGNALS} real signals:   {real_above_raw} raw, {real_above_ras} bounded")
print(
    f"  Of the {IC_SIGNALS - IC_TRUE_SIGNALS} null signals:  "
    f"{noise_above_raw} raw, {noise_above_ras} bounded"
)

# %% [markdown]
# 在这个有界构造中，原始门槛能够识别出经过有意偏移的信号，但 RAS 下界仍更保守。这是在诊断有限样本中的搜索不确定性，并非声称这些合成信号能够盈利交易。

# %% [markdown]
# <a id="5-a-parameter-sweep-is-a-candidate-class"></a>
#
# ## 5. 参数扫描构成一个候选类别
#
# 对三个设置进行网格搜索，感觉不像是在测试数百个策略；这正是它危险的原因：候选数等于各维度数量的乘积，而人们往往不会把它记下来。七种回看窗口乘以五种持有期，再乘以四种头寸数量，就是140个候选者；每个都是一次试验。
#
# 下面的路径是相关的合成抽样，并非在价格上运行动量策略的结果。这里既不计算排名，也不执行再平衡，任何参数值都不会影响收益序列；此处使用网格只是为了表示其规模。本节衡量的是这种形状且具有这种共同变动程度的类别会被施加多大的代价。

# %%
grid_rng = np.random.default_rng(SEED)
grid_axes = {"lookback": 7, "holding": 5, "positions": 4}
grid_size = math.prod(grid_axes.values())

grid_base = grid_rng.standard_normal(SWEEP_PERIODS) * 0.01 + 0.0001
grid_returns = grid_base[:, None] + grid_rng.standard_normal((SWEEP_PERIODS, grid_size)) * 0.003
standardized_daily = grid_returns / np.std(grid_returns, axis=0, ddof=1)
daily_sharpe_native = np.mean(standardized_daily, axis=0)
sharpe_ratios = daily_sharpe_native * np.sqrt(252)

R_hat_daily = rademacher_complexity(standardized_daily, N_SIMULATIONS, SEED)
massart_daily = massart_upper_bound(standardized_daily)
adjusted_sharpe_daily = ras_sharpe_adjustment(
    observed_sharpe=daily_sharpe_native,
    complexity=R_hat_daily,
    n_samples=SWEEP_PERIODS,
    n_strategies=grid_size,
    delta=CONFIDENCE,
) * np.sqrt(252)

grid_best = int(np.argmax(sharpe_ratios))
print(f"Grid axes: {grid_axes}")
print(f"Candidates the grid actually tests: {grid_size}")
print(f"Rademacher complexity: {R_hat_daily:.4f}, Massart bound: {massart_daily:.4f}")
print(f"Largest observed annualized Sharpe: {sharpe_ratios[grid_best]:.3f}")
print(f"Its lower bound after the charge:   {adjusted_sharpe_daily[grid_best]:.3f}")
print(f"Candidates clearing a Sharpe of {GRID_HURDLE}:")
print(f"  As point estimates: {int(np.sum(sharpe_ratios > GRID_HURDLE))}")
print(f"  As lower bounds:    {int(np.sum(adjusted_sharpe_daily > GRID_HURDLE))}")

# %% [markdown]
# 140 次相关抽样中的最大值较大，正是因为进行了 140 次抽样；该界限针对的就是这种搜索过程。
# 此处的统计惩罚足以使下界大幅降至负值：当两年的数据要支撑 140 个候选时，有限样本保证就是这样。
# 这并非断言策略很差，而是说现有证据无法排除策略很差的可能性。
#
# 实际影响在于试验记录，而非统计计算本身。网格搜索的试验次数是各轴候选数量的乘积，
# 其中也包括曾经扫描过、后来舍弃的那些轴。只按记得运行过的策略数量进行校正，算不上有效校正。

# %% [markdown]
# <a id="6-the-same-class-at-a-different-sampling-frequency"></a>
#
# ## 6. 在不同抽样频率下处理同一类别
#
# 该界限中容易弄错的一点是年化步骤的位置。RAS 表达式中的每一项都使用每期、经过波动率标准化的单位，因此必须先按数据本身的频率计算界限，再进行换算。若反过来，先将观测 Sharpe 年化，再减去每期复杂度，就会混用不同单位，并在不易察觉的情况下低估应扣减的幅度。
#
# 小时序列的年化因子不是252的平方根，因此能明显看出差异。这里的路径同样是合成且相关的；没有加载资金费率，也没有构造任何头寸。

# %%
hourly_rng = np.random.default_rng(SEED)
hourly_periods = 24 * HOURLY_DAYS
hourly_grid_size = 5 * 4 * 4

hourly_base = hourly_rng.standard_normal(hourly_periods) * 0.002 + 0.00005
hourly_returns = (
    hourly_base[:, None] + hourly_rng.standard_normal((hourly_periods, hourly_grid_size)) * 0.001
)
print(f"Hourly candidates: {hourly_grid_size} over {hourly_periods:,} hourly observations")

# 根据标准化路径计算原生频率和年化 Sharpe 估计值。
hourly_annualizer = np.sqrt(24 * 365)
hourly_volatility = np.std(hourly_returns, axis=0, ddof=1)
standardized_hourly = hourly_returns / hourly_volatility
hourly_sharpe_native = np.mean(standardized_hourly, axis=0)
hourly_sharpe = hourly_sharpe_native * hourly_annualizer

# %%
# 以每期 Sharpe 单位应用 RAS。
R_hat_hourly = rademacher_complexity(standardized_hourly, N_SIMULATIONS, SEED)
massart_hourly = massart_upper_bound(standardized_hourly)

adjusted_hourly_native = ras_sharpe_adjustment(
    observed_sharpe=hourly_sharpe_native,
    complexity=R_hat_hourly,
    n_samples=hourly_periods,
    n_strategies=hourly_grid_size,
    delta=CONFIDENCE,
)
adjusted_hourly = adjusted_hourly_native * hourly_annualizer

print(f"Annualizer at this frequency: sqrt(24 x 365) = {hourly_annualizer:.1f}")
print(f"Rademacher complexity: {R_hat_hourly:.4f}, Massart bound: {massart_hourly:.4f}")
print(f"Largest observed annualized Sharpe: {np.max(hourly_sharpe):.2f}")
print(f"Largest lower bound:                {np.max(adjusted_hourly):.2f}")
print(
    f"Candidates whose lower bound clears a Sharpe of 1: "
    f"{int(np.sum(adjusted_hourly > 1.0))}/{hourly_grid_size}"
)

# %% [markdown]
# 小时序列的观测值数量比日频序列多一个数量级，但统计惩罚并不会因此消失。样本量会缩小界限中的估计误差项，却不会缩小复杂度项；复杂度取决于候选集合拟合噪声的能力，而非噪声本身有多少。
#
# 此处年化因子是8,760的平方根，而非252的平方根，因此必须先计算界限，再应用年化。若先将观测 Sharpe 年化，再从中减去每期复杂度，那么对这个频率下的策略，统计扣减幅度仅约为应有值的六分之一。

# %% [markdown]
# <a id="references-1"></a>
#
# ## 参考文献
#
# - Paleologo, G. (2024). "Elements of Quantitative Investing", Chapter 8
# - Mohri, Rostamizadeh & Talwalkar (2018). "Foundations of Machine Learning"
# - GitHub: https://github.com/RSv618/rademacher-anti-serum

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - Rademacher 复杂度衡量候选矩阵的实际拟合能力，因此试验间的依赖性会被直接纳入，而非仅通过原始数量间接处理。
# - 计算 RAS 时，必须使用每期、经过波动率标准化且未去均值的收益；年化只是之后用于展示的一步。
# - DSR 提供经选择调整后的概率，RAS 提供表现下界。两者互为补充，不能相互替代。
# - 纳入类别复杂度和抽样不确定性后，较强的点估计仍可能无法越过下界门槛。
#
# **局限。** 这些示例使用合成的 IID 路径来单独展示公式。真实交易收益通常存在序列依赖和状态变化，因此需要考虑依赖关系的重抽样或集中界设计。这些示例也没有纳入交易成本和组合构建。
#
# 本 notebook 实现了第16章 §16.7 中讨论的策略层面过拟合控制。接下来阅读 `14_cost_sensitivity`，检验执行成本假设改变后，入选策略是否仍然可行。
#
# <a id="the-three-calls-in-order"></a>
#
# ## 按顺序调用这三个步骤
#
# ```python
# from ml4t.diagnostic.evaluation.stats import (
#     rademacher_complexity,
#     ras_sharpe_adjustment,
#     ras_ic_adjustment,
# )
#
# # 第1步：标准化但不去均值，然后计算原生频率估计值
# standardized = candidate_returns / candidate_returns.std(axis=0, ddof=1)
# observed_native = standardized.mean(axis=0)
# R_hat = rademacher_complexity(standardized, n_simulations=5000)
#
# # 第2步：应用 RAS 调整
# adjusted_native = ras_sharpe_adjustment(
#     observed_native,
#     complexity=R_hat,
#     n_samples=n_periods,
#     n_strategies=n_candidates,
#     delta=confidence,
# )
#
# # 第3步：应用原生单位的界限后再进行年化
# adjusted_sharpe = adjusted_native * np.sqrt(periods_per_year)
# positive_lower_bound = adjusted_sharpe > 0
# ```
#
# <a id="which-correction-to-reach-for"></a>
#
# ## 如何选择校正方法
#
# | 场景 | 使用方法 |
# |----------|-----|
# | 独立、低相关的试验 | 比较两者并说明各自假设 |
# | 相关参数扫描 | 使用 RAS，或在使用 DSR 前估计有效试验数 |
# | 快速诊断 | 使用 DSR，但要注明原始试验数的局限 |
# | 对外报告的研究结果 | 报告诊断结果、输入和假设 |
