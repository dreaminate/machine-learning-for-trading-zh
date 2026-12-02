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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="how-much-do-you-actually-know-from-a-sharpe-ratio"></a>
#
# # 从 Sharpe 比率中究竟能知道多少？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# Sharpe 比率是根据样本计算出的估计值，和任何估计值一样，围绕其所估计的真实量存在抽样分布。这个分布比大多数人预期的宽得多：对于一年的日频数据，年化 Sharpe 的标准误差约为1。因此，报告出明显正值的策略与完全没有优势的策略，其统计证据也会相互重叠。
#
# 本 notebook 提供评估单个策略 Sharpe 比率所需的工具：其真实值超过基准的概率、要让这一概率具有说服力所需的历史数据长度，以及当收益存在偏度、厚尾或序列依赖——这三种特征在真实收益中都很常见——时结果会如何变化。
#
# 本 notebook 刻意不处理更难的问题。这里始终分析事先选定的单个策略。从大量候选策略中搜索并挑出的最大 Sharpe 需要另一种校正，相关内容见 `12_dsr_validation`。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 为 Sharpe 比率计算置信区间，并结合点估计解读该区间。
# - 根据样本自身的偏度和峰度，而非正态分布假设，计算策略真实 Sharpe 超过某个阈值的概率。
# - 计算目标 Sharpe 需要多少观测值才能与零区分开，并据此决定是否值得开展实验。
# - 当收益存在序列依赖时对 Sharpe 进行年化，并判断在现实长度的样本上应在多大程度上相信该校正。
# - 说明为什么从众多候选者中挑出的高 Sharpe 并不能构成证据，即使它的单策略统计量看起来很有说服力。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第16章第16.7节（策略层面的过拟合控制）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 日收益序列、年化 Sharpe 比率，以及对抽样分布的基本理解。
#
# <a id="the-vocabulary-defined-once"></a>
#
# ## 本 notebook 中使用的术语（在此统一定义）
#
# | | |
# |---|---|
# | **PSR**，probabilistic Sharpe ratio | 给定样本长度和分布形态，策略真实 Sharpe 超过指定基准的概率 |
# | **MinTRL**，minimum track record length | 观测 Sharpe 达到显著性阈值所需的观测数 |
# | **统计功效规划**（Power planning） | *在*收集数据之前，为了在目标 Sharpe 确实存在时有指定概率将其检出，所需的观测数 |
# | **DSR**，deflated Sharpe ratio | 对从多个候选者中选择最大值进行校正后的 PSR。`12_dsr_validation` |
# | **Lo 年化** | 当收益存在序列依赖时，将 Sharpe 从一种频率换算至另一种频率，而非直接乘以频率比的平方根 |
#
# <a id="references"></a>
#
# ## 参考文献
#
# - López de Prado et al. (2025). "How to Use the Sharpe Ratio". ADIA Lab.
# - Bailey & López de Prado (2014). "The Deflated Sharpe Ratio".
# - Lo (2002). "The Statistics of Sharpe Ratios".

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""固定策略的 Sharpe 推断与业绩记录规划。"""

# 可视化
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from ml4t.diagnostic.evaluation.stats import (
    compute_min_trl,
)
from ml4t.diagnostic.evaluation.stats import (
    deflated_sharpe_ratio as lib_dsr,
)
from scipy.stats import norm

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
N_SIMULATIONS = 1000
SAMPLE_START = "2020"
SAMPLE_END = "2023"
DEMO_TRUE_SR = 0.5
DEMO_SAMPLE_DAYS = 252
DEMO_ANNUAL_VOL = 0.15
SEARCH_STRATEGIES = 30
SEARCH_REAL = 5
SEARCH_DAYS = 504
SEARCH_TRUE_SR = 0.8
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **蒙特卡洛抽样次数。** 抽样分布演示要生成多少条合成业绩记录。增加抽样次数会让直方图更平滑，但不会改变估计量本身。
#
# **样本窗口。** 所有真实数据示例使用的 SPY 历史数据时间范围。该窗口足够短，可以作为现实的评估期；但正如本 notebook 所示，它远不足以支撑人们通常在其上计算的那些统计量。
#
# **演示策略。** 参数包括真实年化 Sharpe、样本长度和年化波动率。只有前两项会影响结果：计算 Sharpe 比率时波动率会抵消；设置波动率是为了让模拟收益处于容易理解的尺度。
#
# **搜索实验。** 参数包括测试的策略数、其中真实有效的策略数、每条业绩记录的长度，以及真实策略的 Sharpe。这些参数决定了对入选策略统计量的简单解读会出错得多严重；这正是第6节要说明的问题。

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)
spy = load_etfs(symbols=["SPY"]).to_pandas()
spy = spy.set_index("timestamp").sort_index()
spy_returns = spy["close"].pct_change().dropna()
spy_sample = spy_returns.loc[SAMPLE_START:SAMPLE_END]
print(f"SPY history loaded: {spy_returns.index[0]:%Y-%m-%d} to {spy_returns.index[-1]:%Y-%m-%d}")
print(f"Sample used below:  {spy_sample.index[0]:%Y-%m-%d} to {spy_sample.index[-1]:%Y-%m-%d}")
print(f"Observations in the sample: {len(spy_sample):,}")

# %% [markdown]
# <a id="1-what-a-sharpe-ratios-sampling-distribution-looks-like"></a>
#
# ## 1. Sharpe 比率的抽样分布是什么样的
#
# Sharpe 比率是一个存在抽样不确定性的**点估计**。当原生频率的收益独立同分布且服从正态分布时：
#
# $$\hat{SR} \sim \mathcal{N}\!\left(SR,\;\sqrt{\frac{1 + \tfrac{1}{2}SR^{2}}{T}}\right).$$
#
# 真实收益既可能非正态，*也*可能存在序列依赖，这两种影响都会改变 $\widehat{SR}$ 的标准误差。下面分别处理这两项调整：
#
# 1. **非正态独立同分布（Mertens 2002）。** 给定样本偏度 $\gamma_3$ 和峰度 $\gamma_4$，每期方差为
#
#    $$\text{Var}\bigl(\widehat{SR}\bigr) = \frac{1}{T}\!\left[1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4 - 1}{4}\widehat{SR}^{\,2}\right].$$
#
#    这是渐近形式。PSR 推导中的实现使用 $T-1$ 进行有限样本贝塞尔校正。
#
# 2. **自相关校正年化（Lo 2002，公式17）。** 如果在原生频率下估计 $\widehat{SR}(1)$，当收益存在自相关时，年化结果就*不等于* $\sqrt{q}\,\widehat{SR}(1)$。§4 会实现 Lo 的校正，并用真实收益展示两者差异。
#
# 对于**非正态 + AR(1)** 的组合方差，`ml4t.diagnostic.evaluation.stats.sharpe_inference.compute_sharpe_variance` 实现了 López de Prado（2025）的闭式公式；我们将在 §8 中与之对照。


# %%
def sharpe_ratio_variance(
    sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0, periods_per_year: int = 252
) -> float:
    """计算在独立同分布、非正态收益下年化 Sharpe 的 Mertens 方差估计。

    此处不考虑自相关。若要对序列相关进行年化校正，请使用 ``lo_2002_annualized_sharpe``；若要同时校正非正态和 AR(1)，请使用库中的方差计算函数。
    """
    if n < 2:
        raise ValueError("Need at least 2 observations for Sharpe-ratio inference.")

    # 将年化 SR 转换为每期 SR，以便代入 Mertens 公式。
    sr_period = sr / np.sqrt(periods_per_year)
    excess_kurtosis = kurtosis - 3

    # 有限样本 PSR 方差使用 n - 1（贝塞尔校正）。
    variance_numerator = 1 - sr_period * skewness + 0.25 * sr_period**2 * (excess_kurtosis + 2)
    if variance_numerator <= 0:
        raise ValueError("The estimated Sharpe-ratio variance must be positive.")
    var_period = variance_numerator / (n - 1)

    # 换算回年化方差：Var(SR_annual) = q * Var(SR_period)
    var_annual = var_period * periods_per_year
    return max(var_annual, 1e-10)


# %% [markdown]
# <a id="annualizing-a-sharpe-when-returns-are-serially-dependent"></a>
#
# ### 收益存在序列依赖时对 Sharpe 进行年化
#
# Lo（2002，公式17）指出，当收益存在自相关时，教科书中的
# $\widehat{SR}(q) = \sqrt{q}\,\widehat{SR}(1)$ 规则并不正确。给定样本自相关 $\hat\rho_k$，年化 SR 为
#
# $$\widehat{SR}(q) = \widehat{SR}(1)\cdot
#     \frac{q}{\sqrt{q + 2\sum_{k=1}^{q-1}(q-k)\hat\rho_k}}.$$
#
# 当所有 $\hat\rho_k = 0$ 时，该公式会简化为 $\sqrt{q}\,\widehat{SR}(1)$。正自相关会增大分母，从而降低年化 Sharpe；负自相关则相反。当收益并非独立同分布时，这是将日频 Sharpe 转换为年化 Sharpe 的正确方法。在有限样本中，估计全部 $q-1$ 个自相关系数会不稳定，因此除非另行指定，该实现使用 Newey–West 滞后截断。§4 将用真实 SPY 收益演示。


# %%
def _sample_autocorrelations(values: np.ndarray, max_lag: int) -> np.ndarray:
    """返回截至 ``max_lag`` 阶的中心化样本自相关系数。"""
    centered = values - values.mean()
    energy = float((centered**2).sum())
    return np.array(
        [float((centered[:-lag] * centered[lag:]).sum()) / energy for lag in range(1, max_lag + 1)]
    )


# %%
def lo_2002_annualized_sharpe(
    returns: pd.Series, periods_per_year: int = 252, max_lag: int | None = None
) -> dict:
    """使用 Lo（2002，公式17）对 Sharpe 年化；默认采用 Newey–West 滞后阶数。"""
    r = pd.Series(returns).dropna().to_numpy()
    if r.size < 4:
        raise ValueError("Need at least 4 observations to estimate autocorrelations.")

    sr_period = float(r.mean() / r.std(ddof=1))
    q = int(periods_per_year)
    if q < 2:
        raise ValueError("periods_per_year must be at least 2.")
    if max_lag is None:
        max_lag = max(1, int(np.floor(4 * (r.size / 100) ** (2 / 9))))
    if max_lag < 1:
        raise ValueError("max_lag must be positive.")
    max_lag = min(max_lag, r.size - 2)

    rho = _sample_autocorrelations(r, max_lag)

    weights = np.array([q - k for k in range(1, max_lag + 1)], dtype=float)
    weighted_sum = float((weights * rho).sum())

    denom = q + 2.0 * weighted_sum
    if denom <= 0:
        raise ValueError("Lo annualization denominator is not positive for these returns.")
    multiplier = q / np.sqrt(denom)
    sr_annual_lo = sr_period * multiplier
    sr_annual_iid = sr_period * np.sqrt(q)

    return {
        "sr_period": sr_period,
        "sr_annual_iid": float(sr_annual_iid),
        "sr_annual_lo": float(sr_annual_lo),
        "annualization_multiplier_iid": float(np.sqrt(q)),
        "annualization_multiplier_lo": float(multiplier),
        "weighted_autocorrelation_sum": weighted_sum,
        "rho_lag1": float(rho[0]) if rho.size else 0.0,
        "max_lag": max_lag,
    }


# %% [markdown]
# <a id="from-variance-to-standard-error"></a>
#
# ### 从方差到标准误差
#
# 将 Sharpe 比率的方差估计转换为标准误差。


# %%
def sharpe_ratio_se(
    sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0, periods_per_year: int = 252
) -> float:
    """计算年化 Sharpe 比率的标准误差。"""
    return np.sqrt(sharpe_ratio_variance(sr, n, skewness, kurtosis, periods_per_year))


# %% [markdown]
# 观察该分布宽度最简单的方法是：从真实 Sharpe 已知的策略生成许多条业绩记录，按实际从业者的做法计算每条记录的 Sharpe，然后观察这些估计值的分散程度。直方图上叠加了理论标准误差分布，因此可以将上面的公式与模拟结果比较验证，而不是直接相信公式。

# %%
daily_vol = DEMO_ANNUAL_VOL / np.sqrt(252)
daily_mean = DEMO_TRUE_SR * DEMO_ANNUAL_VOL / 252
simulated_srs = np.array(
    [
        np.mean(draw) / np.std(draw, ddof=1) * np.sqrt(252)
        for draw in rng.normal(daily_mean, daily_vol, size=(N_SIMULATIONS, DEMO_SAMPLE_DAYS))
    ]
)
theoretical_se = sharpe_ratio_se(DEMO_TRUE_SR, DEMO_SAMPLE_DAYS)

print(f"True annualized Sharpe:  {DEMO_TRUE_SR}")
print(f"Observations per draw:   {DEMO_SAMPLE_DAYS}")
print(f"Mean of the estimates:   {np.mean(simulated_srs):.3f}")
print(f"Spread of the estimates: {np.std(simulated_srs, ddof=1):.3f}")
print(f"Standard error, formula: {theoretical_se:.3f}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(
    simulated_srs,
    bins=50,
    density=True,
    alpha=0.55,
    color=COLORS["blue_light"],
    label="Simulated estimates",
)
grid = np.linspace(simulated_srs.min(), simulated_srs.max(), 300)
ax.plot(
    grid,
    norm.pdf(grid, loc=DEMO_TRUE_SR, scale=theoretical_se),
    color=COLORS["amber"],
    lw=2,
    label="Sampling distribution from the formula",
)
ax.axvline(DEMO_TRUE_SR, color=COLORS["positive"], linestyle="--", lw=2, label="True Sharpe ratio")
ax.axvline(0, color=COLORS["neutral"], linestyle=":", alpha=0.6)
ax.set_xlabel("Estimated annualized Sharpe ratio")
ax.set_ylabel("Density")
add_message_title(
    ax,
    "Sampling distribution of the estimated Sharpe ratio",
    subtitle=(
        f"{N_SIMULATIONS:,} simulated track records of {DEMO_SAMPLE_DAYS} days, "
        f"all from one strategy with a true annualized Sharpe of {DEMO_TRUE_SR}"
    ),
)
ax.legend()
_share_negative = float((simulated_srs < 0).mean())
show_with_alt(
    fig,
    (
        f"Histogram of {N_SIMULATIONS:,} simulated Sharpe estimates in grey with the "
        "analytical sampling distribution drawn over it as an amber curve, a dotted vertical "
        "line at zero and a dashed green line at the true Sharpe the draws were generated "
        "from. Every draw is the same length and the same underlying process, so the width of "
        "the histogram is estimation noise alone. Drawn with the formula on top to show what "
        "the closed form is claiming about that noise."
    ),
)

# %% [markdown]
# 这些估计值以真实值为中心，这是唯一令人安心的地方。它们的分散程度约为一个 Sharpe 单位，因此对一个确实盈利的策略，四分之一的模拟结果却是负值。若从业者拿到这些业绩记录中的任意一条，并被问到“这个策略有效吗”，单看 Sharpe 无法回答。

# %% [markdown]
# <a id="2-the-probability-that-the-true-sharpe-clears-a-benchmark"></a>
#
# ## 2. 真实 Sharpe 超过基准的概率
#
# PSR 回答的问题是：**真实 SR 超过某个基准的概率是多少？**
#
# $$PSR(\hat{SR}, SR^*) = \Phi\left(\frac{\hat{SR} - SR^*}{\hat{\sigma}(\hat{SR})}\right)$$
#
# 其中，$SR^*$ 为基准（通常为0或无风险利率）。


# %%
def probabilistic_sharpe_ratio(
    observed_sr: float, benchmark_sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0
) -> dict:
    """针对年化基准进行单侧 PSR 推断。

    方差计算纳入样本量、偏度和 Pearson 峰度。
    """
    if not np.isfinite(observed_sr) or not np.isfinite(benchmark_sr):
        raise ValueError("Sharpe ratios must be finite.")
    se = sharpe_ratio_se(observed_sr, n, skewness, kurtosis)
    z_score = (observed_sr - benchmark_sr) / se
    psr = norm.cdf(z_score)

    # 使用 `sf` 而不是 `1 - psr`：用1减去接近1的概率会因相消而只留下少数有效数字；当 z = 9 时，计算结果会恰好变成零。
    upper_tail = float(norm.sf(z_score))
    one_sided_p_value = upper_tail
    two_sided_p_value = 2 * min(psr, upper_tail)

    return {
        "psr": psr,
        "z_score": z_score,
        "standard_error": se,
        "p_value": one_sided_p_value,
        "p_value_two_sided": two_sided_p_value,
        "ci_95_lower": observed_sr - 1.96 * se,
        "ci_95_upper": observed_sr + 1.96 * se,
    }


# %%
# 示例：评估一个策略
observed_sr = 1.2
n_obs = 252  # 1年
benchmark = 0  # 与零基准进行检验

psr_result = probabilistic_sharpe_ratio(observed_sr, benchmark, n_obs)

print("=== Probabilistic Sharpe Ratio ===")
print(f"\nObserved SR: {observed_sr}")
print(f"Sample size: {n_obs} days")
print(f"Benchmark: {benchmark}")
print(f"\nPSR (P(true SR > {benchmark})): {psr_result['psr']:.1%}")
print(f"Z-score: {psr_result['z_score']:.2f}")
print(f"P-value (one-sided): {psr_result['p_value']:.4f}")
print(f"P-value (two-sided): {psr_result['p_value_two_sided']:.4f}")
print(f"95% CI: [{psr_result['ci_95_lower']:.2f}, {psr_result['ci_95_upper']:.2f}]")

# %% [markdown]
# 同一个观测 Sharpe 在不同样本长度下代表的含义不同。查看下面的 `psr` 列，可以看到对策略的信心有多少来自业绩记录的长度，而非策略表现；置信区间则以读者可以据此采取行动的数值形式，表达了同一层含义。

# %%
sample_sizes = [63, 126, 252, 504, 756, 1008]
observed_sr = 0.8

# %%
psr_rows = []
for n in sample_sizes:
    result = probabilistic_sharpe_ratio(observed_sr, 0, n)
    psr_rows.append(
        {
            "days": n,
            "years": n / 252,
            "standard_error": result["standard_error"],
            "psr": result["psr"],
            "ci_95_lower": result["ci_95_lower"],
            "ci_95_upper": result["ci_95_upper"],
        }
    )

pl.DataFrame(psr_rows)

# %% [markdown]
# <a id="3-how-much-history-a-sharpe-needs-before-it-means-anything"></a>
#
# ## 3. Sharpe 需要多少历史数据才有意义
#
# MinTRL 回答的问题是：**要以指定置信度超过基准，需要多少数据？**
#
# 给定一个观测 SR 和显著性水平，标准 MinTRL 会计算所需的最少观测数。另有一项前瞻性规划计算，会在数据收集之前加入统计功效目标。
#
# 令 $SR_p = SR_{ann}/\sqrt{q}$ 表示收益序列原生频率下的 Sharpe，其中 $q$ 是每年的期数。标准有限样本 MinTRL 为
#
# $$T_{min} = 1 +
# \frac{z_{1-\alpha}^{2}\left[1-\gamma_3SR_p+
# \frac{\gamma_4-1}{4}SR_p^2\right]}{(SR_p-SR_p^*)^2}.$$
#
# 在 $SR_p^*=0$ 且收益服从正态分布的前瞻性规划中，使用相同的每期 Sharpe 单位，可得：
#
# $$T_\text{plan} \approx
# \frac{(z_{1-\alpha}+z_{1-\beta})^2\left(1 + \tfrac{1}{2}SR_p^2\right)}{SR_p^2}.$$


# %%
def _validate_mintrl_inputs(
    target_sr: float, benchmark_sr: float, alpha: float, power: float, periods_per_year: int
) -> None:
    """拒绝无效的业绩记录规划输入。"""
    if target_sr <= benchmark_sr:
        raise ValueError("target_sr must exceed benchmark_sr.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1.")
    if not 0 < power < 1:
        raise ValueError("power must lie strictly between 0 and 1.")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive.")


# %%
def minimum_track_record_length(
    target_sr: float,
    benchmark_sr: float = 0,
    alpha: float = 0.05,
    power: float = 0.80,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
) -> dict:
    """返回标准 MinTRL 和前瞻性统计功效规划周期。"""
    _validate_mintrl_inputs(target_sr, benchmark_sr, alpha, power, periods_per_year)

    z_alpha = norm.ppf(1 - alpha)
    z_beta = norm.ppf(power)

    sr_period = target_sr / np.sqrt(periods_per_year)
    bench_period = benchmark_sr / np.sqrt(periods_per_year)
    excess_kurtosis = kurtosis - 3

    # 每期方差的分子
    numer = 1 - sr_period * skewness + 0.25 * sr_period**2 * (excess_kurtosis + 2)
    sr_diff = sr_period - bench_period

    # 标准有限样本 MinTRL 包含贝塞尔校正偏移量。
    min_trl_sig = 1 + z_alpha**2 * numer / (sr_diff**2)

    # 本章前瞻性大样本规划近似会加上所需统计功效对应的分位数。这是一个设计目标，不是第二次 p 值检验。
    planning_length = (z_alpha + z_beta) ** 2 * numer / (sr_diff**2)

    return {
        "min_trl_significance": int(np.ceil(min_trl_sig)),
        "planning_length_with_power": int(np.ceil(planning_length)),
        "target_sr": target_sr,
        "benchmark_sr": benchmark_sr,
        "alpha": alpha,
        "power": power,
        "z_alpha": z_alpha,
        "z_beta": z_beta,
    }


# %%
# 不同 Sharpe 比率下的 MinTRL
# %% [markdown]
# 每个目标 Sharpe 对应两个数值。第一个表示观测记录长度达到多少时可以越过显著性阈值。第二个更长，因为它还要求在效应确实存在时有指定概率将其检出；决定是否值得开始实验时，应使用第二个数值。

# %%
mintrl_rows = []
for sr in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
    result = minimum_track_record_length(sr)
    mintrl_rows.append(
        {
            "target_sr": sr,
            "min_trl_significance_days": result["min_trl_significance"],
            "planning_length_days": result["planning_length_with_power"],
            "planning_length_years": result["planning_length_with_power"] / 252,
        }
    )
pl.DataFrame(mintrl_rows)

# %%
# 将 MinTRL 可视化
sr_range = np.linspace(0.2, 2.5, 100)
min_trl_values = [minimum_track_record_length(sr)["planning_length_with_power"] for sr in sr_range]

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(sr_range, min_trl_values, color=COLORS["blue"], lw=2)
ax.axhline(252, color=COLORS["positive"], linestyle="--", label="1 year")
ax.axhline(504, color=COLORS["amber"], linestyle="--", label="2 years")
ax.axhline(756, color=COLORS["negative"], linestyle="--", label="3 years")

ax.set_xlabel("Target annualized Sharpe ratio")
ax.set_ylabel("Trading days required (log scale)")
add_message_title(
    ax,
    "Trading days required against the target Sharpe ratio",
    subtitle="Log scale; prospective horizon at one-sided alpha 0.05 and power 0.80",
)
ax.set_yscale("log")
ax.legend()
ax.grid(True, alpha=0.3)


show_with_alt(
    fig,
    (
        "Line chart of the trading days required to distinguish a Sharpe ratio from zero "
        "against the target annualized Sharpe, on a logarithmic vertical axis, with dashed "
        "horizontal lines at one, two and three years of sessions. The axis is logarithmic "
        "because the requirement scales with the inverse square of the target; the reference "
        "lines convert the vertical axis into calendar terms."
    ),
)

sr_05 = minimum_track_record_length(0.5)
print(
    "\nPlanning result: a target annualized SR of 0.5 needs "
    f"{sr_05['planning_length_with_power'] / 252:.1f} years for 80% power."
)

# %% [markdown]
# <a id="4-what-changes-when-returns-are-neither-normal-nor-independent"></a>
#
# ## 4. 收益既非正态、也非独立时会发生什么变化
#
# 真实收益通常具有以下特征：
# - **负偏度**（崩盘风险）
# - **超额峰度**（厚尾）
# - **自相关**（动量/均值回归）
#
# 偏度和峰度的影响通过 §1 中的 Mertens（2002）公式进入 Sharpe 的**方差**（`sharpe_ratio_variance`）；下表会将其继续传递到 PSR 中。自相关则通过 Lo（2002，公式17）的年化方法单独纳入，造成教科书中的 $\sqrt{q}\,\widehat{SR}(1)$ 规则与自相关校正后结果之间的差异。下面将根据真实 SPY 收益同时衡量这两项影响。


# %%
def compute_return_moments(returns: pd.Series) -> dict:
    """计算收益的均值、标准差、偏度和峰度。"""
    from scipy.stats import kurtosis, skew

    return {
        "mean": returns.mean(),
        "std": returns.std(),
        "skewness": skew(returns),
        "kurtosis": kurtosis(returns, fisher=False),  # 常规峰度（正态分布为3）
        "excess_kurtosis": kurtosis(returns),  # 超额峰度（正态分布为0）
        "sharpe": returns.mean() / returns.std() * np.sqrt(252),
    }


# %%
# 分析真实收益的矩
moments = compute_return_moments(spy_sample)

print(f"SPY daily return moments, {SAMPLE_START} to {SAMPLE_END}")
for key, value in moments.items():
    print(f"{key:20}: {value:.4f}")

# %%
# 比较是否进行非正态调整时的 PSR
observed_sr = moments["sharpe"]
n = len(spy_sample)

# 正态假设
psr_normal = probabilistic_sharpe_ratio(observed_sr, 0, n, skewness=0, kurtosis=3)

# 根据实际矩进行调整
psr_adjusted = probabilistic_sharpe_ratio(
    observed_sr, 0, n, skewness=moments["skewness"], kurtosis=moments["kurtosis"]
)

# %% [markdown]
# **PSR 对比：正态假设与偏度/峰度调整后**（观测 SR / 样本量见上文）。注意：本比较只针对*非正态性*进行调整；自相关校正会通过 Lo（2002）的年化公式另行纳入，下面马上演示。

# %%
pl.DataFrame(
    {
        "metric": [
            "Standard error",
            "PSR",
            "One-sided p-value",
            "95% CI lower",
            "95% CI upper",
        ],
        "normal": [
            psr_normal["standard_error"],
            psr_normal["psr"],
            psr_normal["p_value"],
            psr_normal["ci_95_lower"],
            psr_normal["ci_95_upper"],
        ],
        "adjusted": [
            psr_adjusted["standard_error"],
            psr_adjusted["psr"],
            psr_adjusted["p_value"],
            psr_adjusted["ci_95_lower"],
            psr_adjusted["ci_95_upper"],
        ],
    }
)

# %% [markdown]
# <a id="the-correction-on-real-spy-returns"></a>
#
# ### 对真实 SPY 收益进行校正
#
# 对 SPY 2020–2023 序列应用 `lo_2002_annualized_sharpe`。教科书中的 IID 规则给出 $\sqrt{252}\,\widehat{SR}(1)$；Lo 的校正在分母中加入加权自相关项。两种年化结果之差，就是第16.7节叙述所提醒的自相关差异。

# %%
lo_result = lo_2002_annualized_sharpe(spy_sample, periods_per_year=252)
pl.DataFrame(
    {
        "quantity": [
            "Native (daily) SR",
            "Annualized SR - IID (sqrt(q) rule)",
            "Annualized SR - Lo (2002, Eq. 17)",
            "Annualization multiplier - IID",
            "Annualization multiplier - Lo",
            f"Sum_{{k=1}}^{{{lo_result['max_lag']}}}(q-k) * rho_k",
            "rho at lag 1",
        ],
        "value": [
            lo_result["sr_period"],
            lo_result["sr_annual_iid"],
            lo_result["sr_annual_lo"],
            lo_result["annualization_multiplier_iid"],
            lo_result["annualization_multiplier_lo"],
            lo_result["weighted_autocorrelation_sum"],
            lo_result["rho_lag1"],
        ],
    }
)

# %% [markdown]
# 该乘数不一定等于 $\sqrt{252}$，而且在此样本中与其相差很大。加权自相关为正时，方差会随期限增加得快于线性比例，因而年化 Sharpe 会降低；自相关为负时则会提高，而本样本正是后一种情况。
#
# 在采用校正后的数值之前，先看看它是如何构造的。每个 $\hat\rho_k$ 的标准误差约为 $1/\sqrt{T}$；在一千个观测值时约为0.03。公式再将每个系数乘以一个接近 $q$ 的权重——此处约为250。因此，单个自相关系数有0.03的抽样误差，就会使分母变化约15；在真实效应尚未显现之前，这已经相当于 $q$ 的6%。这种校正在理论上正确，但在这种滞后结构下，实际估计会很嘈杂。
#
# 观察这种估计有多嘈杂，最简单的办法是逐年分别计算。

# %%
lo_by_year = pl.DataFrame(
    [
        {
            "year": year,
            "days": int(len(spy_sample.loc[year])),
            "sr_annual_iid": lo_2002_annualized_sharpe(spy_sample.loc[year])["sr_annual_iid"],
            "sr_annual_lo": lo_2002_annualized_sharpe(spy_sample.loc[year])["sr_annual_lo"],
            "multiplier_lo": lo_2002_annualized_sharpe(spy_sample.loc[year])[
                "annualization_multiplier_lo"
            ],
            "rho_lag1": lo_2002_annualized_sharpe(spy_sample.loc[year])["rho_lag1"],
        }
        for year in [str(y) for y in range(int(SAMPLE_START), int(SAMPLE_END) + 1)]
    ]
)
lo_by_year

# %% [markdown]
# 对同一标的的四年数据而言，该乘数的年际变化范围约为5个单位，与其在汇总样本上产生的全部校正幅度相当。作为依据的1阶自相关在不同年份之间还改变了符号。这正是估计量主要受抽样误差支配时的表现。
#
# 这并不意味着校正有误，忽略序列依赖也不是更稳妥的选择——未校正规则只是另一种估计量，它假设所有自相关恰好为零。这意味着校正后的 Sharpe 与未校正的 Sharpe 一样，都应被视为带有宽区间的点估计；这正是本 notebook 全篇讨论的主题。

# %% [markdown]
# <a id="what-five-years-of-a-sharpe-of-one-is-worth"></a>
#
# ### 五年数据得到 Sharpe 为1，究竟说明什么
#
# 给出一个具体参照，因为“区间很宽”比一个明确数字更容易被忽略。某策略在五年日频数据上报告年化 Sharpe 为1——多数资产配置者会认为这是一段相当长的业绩记录。下面分别计算两次区间：一次假定收益服从正态分布，另一次则使用上面根据真实 SPY 收益测得的偏度和峰度。

# %%
five_year_days = 252 * 5
five_year_normal = probabilistic_sharpe_ratio(1.0, 0, five_year_days, skewness=0.0, kurtosis=3.0)
five_year_actual = probabilistic_sharpe_ratio(
    1.0, 0, five_year_days, skewness=moments["skewness"], kurtosis=moments["kurtosis"]
)
pl.DataFrame(
    {
        "assumption": ["Normal returns", "Measured skew and kurtosis"],
        "standard_error": [five_year_normal["standard_error"], five_year_actual["standard_error"]],
        "ci_95_lower": [five_year_normal["ci_95_lower"], five_year_actual["ci_95_lower"]],
        "ci_95_upper": [five_year_normal["ci_95_upper"], five_year_actual["ci_95_upper"]],
        "ci_width": [
            five_year_normal["ci_95_upper"] - five_year_normal["ci_95_lower"],
            five_year_actual["ci_95_upper"] - five_year_actual["ci_95_lower"],
        ],
    }
)

# %% [markdown]
# <a id="5-putting-it-together-for-one-strategy"></a>
#
# ## 5. 将各项方法用于一个策略
#
# 下面的显著性结论依据 Mertens 对偏度和峰度的校正，并假设收益不存在序列依赖。旁边还会报告经过 Lo 校正的 Sharpe，作为诊断参考，但不会将其用于显著性计算：如上一节所示，在此样本长度下，校正后的年化结果不够稳定，无法用于判断是否越过阈值。


# %%
def _sharpe_sample_statistics(returns: pd.Series) -> tuple[pd.Series, int, float, float, float]:
    """返回清洗后的观测值及其 Sharpe 分布计算输入。"""
    from scipy.stats import kurtosis, skew

    clean = pd.Series(returns).dropna()
    if len(clean) < 4:
        raise ValueError("Need at least 4 finite returns for complete Sharpe inference.")
    std_ret = clean.std(ddof=1)
    if std_ret <= 0:
        raise ValueError("Return standard deviation must be positive.")
    observed_sr = clean.mean() / std_ret * np.sqrt(252)
    return clean, len(clean), observed_sr, skew(clean), kurtosis(clean, fisher=False)


# %%
def _observed_mintrl(
    observed_sr: float,
    benchmark_sr: float,
    alpha: float,
    skewness: float,
    kurtosis: float,
) -> dict:
    """返回标准 MinTRL；若观测结果不超过基准，则返回无穷大。"""
    if observed_sr <= benchmark_sr:
        return {
            "min_trl_significance": np.inf,
            "planning_length_with_power": np.inf,
        }
    return minimum_track_record_length(
        observed_sr,
        benchmark_sr,
        alpha=alpha,
        power=0.80,
        skewness=skewness,
        kurtosis=kurtosis,
    )


# %%
def complete_sharpe_inference(
    returns: pd.Series, benchmark_sr: float = 0, alpha: float = 0.05
) -> dict:
    """整合固定策略的 PSR、MinTRL 和 Lo 年化。

    选择偏差校正仍由 Notebook 12 中单独的 DSR 层处理。
    """
    clean, n, observed_sr, skew_val, kurt_val = _sharpe_sample_statistics(returns)
    psr_result = probabilistic_sharpe_ratio(observed_sr, benchmark_sr, n, skew_val, kurt_val)
    mintrl_result = _observed_mintrl(observed_sr, benchmark_sr, alpha, skew_val, kurt_val)
    lo_block = lo_2002_annualized_sharpe(clean, periods_per_year=252)
    is_significant_psr = psr_result["p_value"] < alpha
    has_sufficient_data = n >= mintrl_result.get("min_trl_significance", np.inf)
    iid_mertens_inference_status = "SIGNIFICANT" if is_significant_psr else "NOT SIGNIFICANT"

    return {
        "n_observations": n,
        "observed_sr_iid": observed_sr,
        "observed_sr_lo": lo_block["sr_annual_lo"],
        "annualization_multiplier_lo": lo_block["annualization_multiplier_lo"],
        "weighted_autocorrelation_sum": lo_block["weighted_autocorrelation_sum"],
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "psr": psr_result["psr"],
        "psr_p_value": psr_result["p_value"],
        "ci_95": (psr_result["ci_95_lower"], psr_result["ci_95_upper"]),
        "min_trl": mintrl_result.get("min_trl_significance", np.inf),
        "planning_length_80pct_power": mintrl_result.get("planning_length_with_power", np.inf),
        "has_sufficient_data": has_sufficient_data,
        "iid_mertens_inference_status": iid_mertens_inference_status,
        "iid_mertens_p_value": psr_result["p_value"],
    }


# %%
# 应用于 SPY
spy_inference = complete_sharpe_inference(spy_sample, benchmark_sr=0)

print("=== Complete Sharpe Ratio Inference: SPY (2020-2023) ===")
print("\n--- Basic Statistics ---")
print(f"Observations:                       {spy_inference['n_observations']}")
print(f"Observed annualized SR (IID rule):  {spy_inference['observed_sr_iid']:.3f}")
print(f"Observed annualized SR (Lo 2002):   {spy_inference['observed_sr_lo']:.3f}")
print(f"Lo annualization multiplier:        {spy_inference['annualization_multiplier_lo']:.3f}")
print(f"Skewness:                           {spy_inference['skewness']:.3f}")
print(f"Kurtosis:                           {spy_inference['kurtosis']:.2f}")

print("\n--- Probabilistic Sharpe Ratio ---")
print(f"PSR (P(true SR > 0)): {spy_inference['psr']:.1%}")
print(f"One-sided p-value: {spy_inference['psr_p_value']:.4f}")
print(f"95% CI: [{spy_inference['ci_95'][0]:.3f}, {spy_inference['ci_95'][1]:.3f}]")

print("\n--- Power Analysis ---")
print(f"MinTRL (days): {spy_inference['min_trl']}")
print(f"MinTRL (years): {spy_inference['min_trl'] / 252:.1f}")
print(f"Has sufficient data: {spy_inference['has_sufficient_data']}")

print(f"\nIID Mertens PSR inference outcome: {spy_inference['iid_mertens_inference_status']}")

# %% [markdown]
# <a id="6-what-the-same-machinery-does-to-a-strategy-that-was-searched-for"></a>
#
# ## 6. 将同一套方法用于搜索后选出的策略
#
# 演示从多个策略中进行选择时，如何使用完整分析框架。

# %%
selection_rng = np.random.default_rng(SEED)
true_sr_values = selection_rng.permutation(
    [SEARCH_TRUE_SR] * SEARCH_REAL + [0.0] * (SEARCH_STRATEGIES - SEARCH_REAL)
).tolist()

search_daily_vol = DEMO_ANNUAL_VOL / np.sqrt(252)
strategy_returns = {
    f"Strategy_{index + 1}": pd.Series(
        selection_rng.normal(true_sr * DEMO_ANNUAL_VOL / 252, search_daily_vol, SEARCH_DAYS)
    )
    for index, true_sr in enumerate(true_sr_values)
}
observed_sharpes = {
    name: (rets.mean() / rets.std(ddof=1) * np.sqrt(252), true_sr_values[index])
    for index, (name, rets) in enumerate(strategy_returns.items())
}
sorted_strategies = sorted(observed_sharpes.items(), key=lambda item: -item[1][0])

print(f"Strategies tested:        {SEARCH_STRATEGIES}")
print(f"Of which genuinely work:  {SEARCH_REAL}, at a true annualized Sharpe of {SEARCH_TRUE_SR}")
print(f"Track record length:      {SEARCH_DAYS} days each")

# %% [markdown]
# 此处的真实值已知，但对统计量计算过程隐藏；只有这样才能看出选择过程带来了什么影响。在没有校正的研究过程中，人们会按观测 Sharpe 排序并查看表格顶部；`true_sr` 列所示的真实值则是他们看不到的。

# %%
top10 = pl.DataFrame(
    [
        {
            "strategy": name,
            "observed_sr": obs_sr,
            "true_sr": true_sr,
            "is_real": "YES" if true_sr > 0 else "no",
        }
        for name, (obs_sr, true_sr) in sorted_strategies[:10]
    ]
)
top10

# %% [markdown]
# 排名第一的策略属于哪一类取决于本次抽样结果，因此演示不应依赖这一点。真正要关注的是排名最高的零真实 Sharpe 策略：每次抽样中它都存在，而没有校正的研究流程会依据与真实策略完全相同的证据接受它。

# %%
best_name, (best_sr, best_true_sr) = sorted_strategies[0]
best_returns = strategy_returns[best_name]

best_null_name, (best_null_sr, _) = next(
    (name, values) for name, values in sorted_strategies if values[1] == 0.0
)
best_null_returns = strategy_returns[best_null_name]
best_null_rank = [name for name, _ in sorted_strategies].index(best_null_name) + 1

print(f"Top-ranked strategy:            {best_name}, observed {best_sr:.3f}")
print(f"Its true annualized Sharpe:     {best_true_sr}")
print(f"Highest-ranked strategy with no edge: {best_null_name}, rank {best_null_rank}")
print(f"Its observed annualized Sharpe: {best_null_sr:.3f}")
print(
    f"Real strategies inside the top {SEARCH_REAL}: "
    f"{sum(1 for _, (_, true_sr) in sorted_strategies[:SEARCH_REAL] if true_sr > 0)}"
)

# %% [markdown]
# 现在对这个真实 Sharpe 为零的策略运行完整的单策略分析。它在某次抽样中是否越过显著性阈值取决于运气；关键是，对于不知道真相的读者，数字看起来如何。一个完全没有优势的策略也可能得到体面的年化 Sharpe、较高的盈利概率，并排在名次前列。这些统计量本身没有错——它们回答的是关于单条序列的问题，却没有考虑到另外29条序列必须落败，研究者才会注意到这一条。
#
# 延长业绩记录或扩大搜索范围后，同样的流程会开始让毫无优势的策略越过阈值。`12_dsr_validation` 将提供所需校正。

# %%
null_inference = complete_sharpe_inference(best_null_returns, benchmark_sr=0, alpha=0.05)
print(f"Strategy with no edge at all: {best_null_name}")
print(f"  Observed annualized Sharpe: {null_inference['observed_sr_iid']:.3f}")
print(f"  PSR, probability true Sharpe exceeds zero: {null_inference['psr']:.1%}")
print(f"  One-sided p-value: {null_inference['psr_p_value']:.4f}")
print(f"  95% interval: [{null_inference['ci_95'][0]:.3f}, {null_inference['ci_95'][1]:.3f}]")
print(f"  Single-strategy conclusion: {null_inference['iid_mertens_inference_status']}")

inference_result = complete_sharpe_inference(best_returns, benchmark_sr=0, alpha=0.05)

print(f"\n=== Per-strategy inference: '{best_name}' (selected from 30) ===")
print(f"\nTrue SR (hidden ground truth): {best_true_sr:.1f}")
print(f"Observed annualized SR (IID rule):   {inference_result['observed_sr_iid']:.3f}")
print(f"Observed annualized SR (Lo 2002):    {inference_result['observed_sr_lo']:.3f}")
print(f"Lo annualization multiplier:         {inference_result['annualization_multiplier_lo']:.3f}")

print("\n--- Single-strategy view (PSR) ---")
print(f"PSR (P(true SR > 0)): {inference_result['psr']:.1%}")
print(f"One-sided p-value: {inference_result['psr_p_value']:.4f}")
print(f"95% CI: [{inference_result['ci_95'][0]:.3f}, {inference_result['ci_95'][1]:.3f}]")

print(
    "\nPer-strategy IID Mertens PSR inference outcome: "
    f"{inference_result['iid_mertens_inference_status']}"
)
print(
    "\nNote: this verdict ignores the 29 other strategies that lost the "
    "selection contest. Notebook 12 applies the DSR correction; the case-"
    "study cohort_metrics table reports DSR for production strategies."
)

# %% [markdown]
# <a id="7-when-to-do-which-of-these"></a>
#
# ## 7. 何时使用这些方法
#
# <a id="before-running-the-backtest"></a>
#
# ### 运行回测之前
#
# 1. **定义目标 SR**：达到怎样的 SR，策略才值得采用？
# 2. **规划统计功效**：现有数据是否足以检出目标效应？
# 3. **规划多重检验**：你将测试多少个变体？
#
# <a id="after-running-the-backtest"></a>
#
# ### 运行回测之后
#
# 1. **计算观测 SR**，并给出置信区间（PSR）
# 2. **校正非正态性**，使用实际偏度/峰度
# 3. **校正多重检验**，如果测试了多个策略则使用 DSR
# 4. **与标准 MinTRL 比较**：观测效应是否越过显著性门槛？


# %%
def _print_checklist_statistics(inference: dict) -> None:
    """打印样本信息和收益分布两部分内容。"""
    print("\n[1] BASIC STATISTICS")
    print(f"    Observations:        {inference['n_observations']}")
    print(f"    SR (IID rule):       {inference['observed_sr_iid']:.3f}")
    print(f"    SR (Lo 2002, Eq.17): {inference['observed_sr_lo']:.3f}")
    print(
        f"    Lo annualizer:       {inference['annualization_multiplier_lo']:.3f}"
        f"   (sqrt(252) = 15.875)"
    )
    print(f"    95% CI (PSR):        [{inference['ci_95'][0]:.3f}, {inference['ci_95'][1]:.3f}]")

    print("\n[2] RETURN DISTRIBUTION")
    skew_flag = "near-normal" if abs(inference["skewness"]) < 0.5 else "non-normal"
    kurt_flag = "near-normal" if abs(inference["kurtosis"] - 3) < 1 else "fat tails"
    print(f"    Skewness:         {inference['skewness']:.3f}  ({skew_flag})")
    print(f"    Kurtosis:         {inference['kurtosis']:.2f}   ({kurt_flag})")


# %%
def _print_checklist_planning(
    inference: dict, mintrl: dict, target_sr: float, alpha: float
) -> None:
    """打印前瞻性规划和固定策略 PSR 两部分内容。"""
    print("\n[3] PROSPECTIVE POWER PLANNING")
    print(f"    Target SR:        {target_sr:.2f}")
    print(
        f"    Planning length:  {mintrl['planning_length_with_power']} days "
        f"({mintrl['planning_length_with_power'] / 252:.1f} years)"
    )
    sufficient = inference["n_observations"] >= mintrl["planning_length_with_power"]
    shortfall = mintrl["planning_length_with_power"] - inference["n_observations"]
    suffix = "sufficient" if sufficient else f"shortfall {shortfall} days"
    print(f"    Current data:     {inference['n_observations']} days  ({suffix})")

    print("\n[4] PER-STRATEGY PSR")
    psr_flag = "below alpha" if inference["psr_p_value"] < alpha else "above alpha"
    print(f"    PSR:              {inference['psr']:.1%}")
    print(f"    One-sided p:      {inference['psr_p_value']:.4f}  ({psr_flag})")


# %%
def sharpe_ratio_checklist(returns: pd.Series, target_sr: float, alpha: float = 0.05) -> None:
    """打印单策略 Sharpe 推断检查清单（PSR + MinTRL + Lo）。

    选择偏差（多重检验）部分请参见 Notebook 12。
    """
    inference = complete_sharpe_inference(returns, benchmark_sr=0, alpha=alpha)
    mintrl = minimum_track_record_length(target_sr, alpha=alpha, power=0.80)

    print("=" * 60)
    print("SHARPE RATIO INFERENCE CHECKLIST (single strategy)")
    print("=" * 60)
    _print_checklist_statistics(inference)
    _print_checklist_planning(inference, mintrl, target_sr, alpha)
    print("\n" + "=" * 60)
    print(
        "Per-strategy IID Mertens PSR inference outcome: "
        f"{inference['iid_mertens_inference_status']}"
    )
    print("For selection bias across candidate strategies, see Notebook 12.")
    print("=" * 60)


# %%
# 对 SPY 运行检查清单
sharpe_ratio_checklist(spy_sample, target_sr=0.5)

# %% [markdown]
# 对排名最高的模拟策略运行同一检查清单。检查清单中的每一项都计算正确，但其支持的结论却是错误的，因为所有输入都没有记录该序列是经搜索筛选出来的。

# %%
sharpe_ratio_checklist(best_returns, target_sr=SEARCH_TRUE_SR)

# %% [markdown]
# 在一系列目标 Sharpe 下的规划期限，均使用全文统一的显著性水平和检出概率。应将它视为开展实验之前的可行性检查，而不是对已收集数据的评判。

# %%
mintrl_summary = pl.DataFrame(
    [
        {
            "target_sr": sr_val,
            "planning_days": minimum_track_record_length(sr_val)["planning_length_with_power"],
            "planning_years": minimum_track_record_length(sr_val)["planning_length_with_power"]
            / 252,
        }
        for sr_val in [0.3, 0.5, 0.8, 1.0, 1.5]
    ]
)
mintrl_summary

# %% [markdown]
# 随着业绩记录延长，同一结论也可用读者更容易讨论的单位表示：观测 Sharpe 置信区间宽度的一半。

# %%
ci_width_rows = []
for n_ci in [126, 252, 504, 1260]:
    se_ci = sharpe_ratio_se(0.5, n_ci)
    ci_width_rows.append({"days": n_ci, "ci_half_width": 1.96 * se_ci})
pl.DataFrame(ci_width_rows)

# %% [markdown]
# <a id="8-the-same-calculations-from-the-library"></a>
#
# ## 8. 使用库实现相同计算
#
# 上述实现展示了固定策略 PSR、标准 MinTRL、前瞻性统计功效规划和 Lo 年化的计算机制。在生产环境中，该库接收原始收益，加入 AR(1) 方差校正，并对候选策略集合应用 DSR 搜索校正。

# %%
# --- 使用库计算 PSR（单策略，K=1）---
spy_result = lib_dsr(spy_sample.values, frequency="daily")

print("=== Library PSR: SPY (2020-2023) ===")
print(f"  Sharpe (annualized): {spy_result.sharpe_ratio_annualized:.3f}")
print(f"  Probability SR > 0:  {spy_result.probability:.1%}")
print(f"  Significant (95%):   {spy_result.is_significant}")
print(f"  Min TRL:             {spy_result.min_trl_years:.1f} years")
print(f"  Adequate sample:     {spy_result.has_adequate_sample}")

# 比较两者所依据的假设，而不要期待结果完全相同：本地 PSR 是 Mertens 独立同分布/非正态结果，而该库还纳入了1阶依赖。
local_psr = probabilistic_sharpe_ratio(
    spy_inference["observed_sr_iid"],
    0,
    spy_inference["n_observations"],
    skewness=spy_inference["skewness"],
    kurtosis=spy_inference["kurtosis"],
)
pl.DataFrame(
    {
        "method": ["Local Mertens", "ml4t-diagnostic"],
        "dependence_model": ["IID", "AR(1)"],
        "probability_sr_above_zero": [local_psr["psr"], spy_result.probability],
        "one_sided_p_value": [local_psr["p_value"], spy_result.p_value],
    }
)

# %%
# --- 使用库计算 DSR（多个策略，K=30）---
strategy_arrays = [strategy_returns[name].values for name in strategy_returns]
dsr_result = lib_dsr(strategy_arrays, frequency="daily")

# 库返回的是单期预期最大 Sharpe 和单期折减 Sharpe。
# 先年化，再与最佳 Sharpe 比较。
annualizer = np.sqrt(252)
print("=== Library DSR: 30 Simulated Strategies ===")
print(f"  Best Sharpe (annualized):             {dsr_result.sharpe_ratio_annualized:.3f}")
print(f"  DSR probability:                      {dsr_result.probability:.1%}")
print(f"  Expected max from noise (annualized): {dsr_result.expected_max_sharpe * annualizer:.3f}")
print(f"  Deflated Sharpe (annualized):         {dsr_result.deflated_sharpe * annualizer:.3f}")
print(f"  Significant (95%):                    {dsr_result.is_significant}")

# %%
# --- 使用库计算 MinTRL ---
mintrl_result = compute_min_trl(
    returns=best_returns.values,
    target_sharpe=0.5 / np.sqrt(252),  # 年化0.5 → 日频
    frequency="daily",
)

print("=== Library MinTRL ===")
print(f"  Observed Sharpe: {mintrl_result.observed_sharpe * np.sqrt(252):.3f} (annualized)")
print("  Benchmark Sharpe: 0.5 (annualized)")
print(f"  MinTRL: {mintrl_result.min_trl_years:.1f} years ({mintrl_result.min_trl} days)")
print("\nThe library handles frequency conversion, autocorrelation,")
print("and higher moments automatically. See NB12/NB13 for DSR + RAS.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **报告区间，而非单一数字。** 一年日频数据计算出的年化 Sharpe，其标准误差约为1。没有样本长度的 Sharpe 无法解读；即便说明了样本长度，大多数 Sharpe 最终仍会被发现与零无法区分。
# 2. **在收集数据之前先算出所需历史长度。** 规划计算以目标 Sharpe 为输入，返回需要多长的业绩记录才能有较大概率将其检出。应先运行该计算：如果一个目标需要十年数据，它就不是可行的研究计划，而是在提醒你去寻找更强的效应。
# 3. **使用样本自身的分布形态。** 偏度和峰度会直接影响 Sharpe 的方差。对厚尾收益序列假定正态分布，会低估不确定性，并使策略看起来更好。
# 4. **一种校正在理论上正确，在实践中也可能无法使用。** 收益存在依赖时，应采用考虑自相关的年化估计量；但在此长度的样本中，该乘数的年际变化幅度超过了它自身校正的价值。在让某项调整改变决策之前，先检查其稳定性。
# 5. **单策略统计量看不见搜索过程。** 第6节检查清单中的每个数字都是在所选策略上正确计算的，但所得结论却是错误的，因为输入没有记录该序列是30个候选者中最大的那个。必须报告测试过多少候选者，否则这些统计量无法回答完整的问题。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 方差公式是渐近公式。对于此处展示的最短样本长度，它们本身也是近似值，所生成的区间偏乐观，而非保守。
# - 自相关校正采用 Newey–West 滞后截断，因此假设截断阶数以后的所有自相关系数都恰好为零。这是一个假设，而非测量结果。
# - 搜索演示从相互独立的策略中抽样。真实候选策略集合彼此相关，因此有效独立试验次数会小于候选数；折减 Sharpe 需要估计的因素之一就是这个数量。
# - 本文没有讨论收益序列是否平稳。某策略的优势若在样本期中途衰减，仍可能得到体面的 Sharpe 和毫无意义的区间。
#
# <a id="further-reading"></a>
#
# ## 延伸阅读
#
# - [López de Prado et al. (2025). "How to Use the Sharpe Ratio"](https://www.adialab.ae/research-series/how-to-use-the-sharpe-ratio)
# - [GitHub: zoonek/2025-sharpe-ratio](https://github.com/zoonek/2025-sharpe-ratio)
# - [Bailey & López de Prado (2014). "The Deflated Sharpe Ratio"](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)
# - [Lo (2002). "The Statistics of Sharpe Ratios"](https://www.jstor.org/stable/4480291)
