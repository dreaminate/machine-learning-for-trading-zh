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
# <a id="correcting-a-sharpe-ratio-for-the-search-that-found-it"></a>
#
# # 校正经过搜索筛选出的 Sharpe 比率
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第16章，§16.7——策略层面的过拟合控制。
#
# 本 notebook 展示如何使用 `ml4t-diagnostic` 中的折减 Sharpe 比率（Deflated Sharpe Ratio，DSR）对**回测进行全面验证**。
#
# <a id="what-the-corrections-do"></a>
#
# ## 这些校正的作用
#
# 1. **选择偏差校正**：调整多策略检验的影响。
# 2. **非正态性调整**：考虑偏度和峰度。
# 3. **概率解释**：针对选择基准的单侧证据。
# 4. **实用阈值**：Sharpe 比率何时具有统计显著性？
#
# <a id="why-a-selected-sharpe-needs-a-different-benchmark"></a>
#
# ## 为何入选的 Sharpe 需要不同的基准
#
# 当我们测试 N 个策略并保留观测 Sharpe 最大的那个时：
# - **零假设下的最大 Sharpe 期望值**：E[max(SR₁,...,SRₙ)] ≈ √(2 log N) × σ_SR
# - **入选 Sharpe 可能产生误导**：零假设基准会随试验次数增加而升高。
# - **DSR 进行校正**：将观测 Sharpe 与按试验次数调整后的基准进行比较。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Bailey, D.H. & López de Prado, M. (2014). "The Deflated Sharpe Ratio"
# - López de Prado, M. (2018). "Advances in Financial Machine Learning", Ch. 14

# %%
"""验证针对选择偏差和非正态收益所作的 Sharpe 比率校正。"""

from itertools import combinations

import numpy as np
import plotly.graph_objects as go
import polars as pl

# ml4t-diagnostic
from ml4t.diagnostic.evaluation.stats import (
    compute_pbo,
    deflated_sharpe_ratio_from_statistics,
    rademacher_complexity,
    ras_sharpe_adjustment,
)
from plotly.subplots import make_subplots
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
N_SIMULATIONS = 10000
NULL_STRATEGIES = 100
NULL_PERIODS = 252
SELECTED_SHARPE = 1.5
VARIANT_COUNT = 30
VARIANT_TRUE_SHARPE = 0.5
VARIANT_PERIODS = 504
NONNORMAL_TRIALS = 50
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **零假设策略集合。** 模拟多少个完全没有优势的策略，以及每条记录有多长。策略数决定观测到的最大 Sharpe 会有多高；记录长度决定每个单独估计值有多嘈杂。两者都会影响本 notebook 后续采用的校正。
#
# **入选 Sharpe。** 在第2至4节贯穿使用的单个策略的 Sharpe。大多数人会认为这个数值不错，这正是重点：我们对一个看似成功的结果进行折减。
#
# **变体扫描。** 第二个实验中，所有候选策略都具有*相同*的真实优势，因此其中最大的观测 Sharpe 等于该优势加上“成为最大值”的运气。变体数量和记录长度决定后一部分有多大。

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)
EULER_MASCHERONI = 0.5772156649


# %% [markdown]
# <a id="the-deflated-sharpe-ratio-step-by-step"></a>
#
# ### 一步步计算折减 Sharpe 比率
#
# 这里给出一个自包含的 DSR 实现，逐步展示其数学计算。下面会与 `ml4t-diagnostic` 中用于生产环境的辅助函数进行比较。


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
# 将 DSR 各组成项转换为年化报告尺度。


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
# 根据年化输入和原生频率观测值计算折减 Sharpe 比率。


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
    if return_format in {"adjusted_sharpe", "adjusted"}:
        return float(components["adjusted_sharpe"])
    if return_format == "p_value":
        return float(components["p_value"])
    raise ValueError(f"Unknown return_format: {return_format}")


# %% [markdown]
# <a id="the-same-thing-from-the-library"></a>
#
# ### 使用库执行相同计算
#
# 上面的实现明确展示了数学过程。在实际使用中（以及案例研究 notebook 中），我们会直接调用 `ml4t-diagnostic`。该库并不是对上述简化公式的直接替换：它根据自身的有限样本多重试验约定重新缩放跨试验 Sharpe 方差，并在调整后的基准处计算非正态方差。它还支持自相关，并返回最小业绩记录长度（MinTRL）诊断。本地辅助函数则在非正态方差项中使用观测 Sharpe，以便直接展示论文中的公式。

# %%
check_sharpe, check_skew, check_kurt, check_n = 1.5, -0.3, 4.0, 252
check_trials, check_variance = 50, 0.5

local_probability = deflated_sharpe_ratio(
    observed_sharpe=check_sharpe,
    skewness=check_skew,
    kurtosis=check_kurt,
    n_samples=check_n,
    n_trials=check_trials,
    variance_trials=check_variance,
    return_format="probability",
)
library_result = deflated_sharpe_ratio_from_statistics(
    observed_sharpe=check_sharpe / np.sqrt(252),  # 该库使用原生频率
    n_samples=check_n,
    n_trials=check_trials,
    variance_trials=check_variance / 252,
    skewness=check_skew,
    excess_kurtosis=check_kurt - 3.0,
)

print(f"Local implementation:  {local_probability:.4f}")
print(f"ml4t-diagnostic:       {library_result.probability:.4f}")
print(f"Library minimum track record: {library_result.min_trl_years:.1f} years")
print(f"Library says the sample is adequate: {library_result.has_adequate_sample}")

# %% [markdown]
# <a id="the-uncorrected-version-for-comparison"></a>
#
# ### 未校正版本，用于比较
#
# 本 notebook 的验证示例使用本地实现。


# %%
# 在本地实现 probabilistic_sharpe_ratio（不属于 ml4t-diagnostic）
def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float = 0.0,
    n_observations: int = 252,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
) -> float:
    """根据年化 Sharpe 和原生频率观测值计算 PSR。"""
    annualizer = np.sqrt(periods_per_year)
    observed_native = observed_sr / annualizer
    benchmark_native = benchmark_sr / annualizer
    variance = 1.0 - skewness * observed_native + ((kurtosis - 1.0) / 4.0) * observed_native**2
    se_sr = np.sqrt(max(variance, 1e-12) / max(n_observations - 1, 1))
    z = (observed_native - benchmark_native) / se_sr
    return float(stats.norm.cdf(z))


# %% [markdown]
# <a id="1-what-the-deflated-sharpe-ratio-adjusts-for"></a>
#
# ## 1. 折减 Sharpe 比率调整哪些因素
#
# DSR 会针对以下因素调整观测 Sharpe 比率：
# 1. **试验次数（K）**：测试的策略越多，最大值的期望值越高。
# 2. **非正态性**：偏斜或厚尾收益会放大 Sharpe。
# 3. **试验间方差**：受测策略之间的方差较大。
#
# $$DSR = \Phi\!\left(\frac{(\widehat{SR}-SR_0^*)\sqrt{T-1}}
# {\sqrt{1-\gamma_3\widehat{SR}+\frac{\gamma_4-1}{4}\widehat{SR}^{\,2}}}\right)$$
#
# 此表达式中的 Sharpe 使用收益序列的原生频率。辅助函数接收年化 Sharpe，并在内部进行换算。


# %%
def simulate_null_universe(n_strategies: int, n_periods: int, daily_vol: float = 0.01) -> dict:
    """计算预期收益恰好为零的策略的 Sharpe 比率。"""
    draws = rng.normal(0, daily_vol, size=(n_strategies, n_periods))
    sharpes = draws.mean(axis=1) / draws.std(axis=1, ddof=1) * np.sqrt(252)
    return {
        "sharpes": sharpes,
        "mean_sharpe": float(sharpes.mean()),
        "max_sharpe": float(sharpes.max()),
        "min_sharpe": float(sharpes.min()),
        "variance_sharpe": float(sharpes.var(ddof=1)),
    }


results = simulate_null_universe(NULL_STRATEGIES, NULL_PERIODS)

# 估计这么多个零假设 Sharpe 的最大值会落在何处的两种方法。
crude_expected_max = np.sqrt(252 / NULL_PERIODS) * np.sqrt(2 * np.log(NULL_STRATEGIES))
gumbel_expected_max = _expected_max_sharpe(
    results["variance_sharpe"] / 252, NULL_STRATEGIES
) * np.sqrt(252)

print(f"Strategies simulated, all with zero expected return: {NULL_STRATEGIES}")
print(f"Days per strategy: {NULL_PERIODS}")
print(f"Mean observed Sharpe:    {results['mean_sharpe']:.3f}")
print(f"Worst observed Sharpe:   {results['min_sharpe']:.3f}")
print(f"Best observed Sharpe:    {results['max_sharpe']:.3f}")
print(f"Variance across trials:  {results['variance_sharpe']:.3f}")
print(f"Expected best, sqrt(2 log N) approximation: {crude_expected_max:.3f}")
print(f"Expected best, extreme-value formula:       {gumbel_expected_max:.3f}")

# %% [markdown]
# 这里打印两种预测，因为它们代表不同的量，而且这种差异很重要。$\sqrt{2\log N}$ 是常见的粗略估算上界；它确实是一个上界，位于期望值之上，而非等于期望值。极值表达式给出最大值的期望，也是折减 Sharpe 比率内部使用的表达式。
#
# 两者都不是对上面所打印的这一批抽样结果的预测，这是第三个值得注意的问题。一百次抽样中的最大值本身也是一个分布很宽的随机变量，因此某一批结果落在其期望值任一侧都很正常。校正依据的是期望值，而不是某一批抽样的偶然结果；所以这里打印出的最大值不能作为支持或反驳任一表达式的证据。
#
# 出于同样的原因，这里也打印了试验间 Sharpe 方差：它是校正的输入，而非输出结果的描述。这里的真实方差由记录长度决定，而非策略本身的任何特征——一年的日频数据下它接近1——但一百次试验得到的*测量值*会因抽样不同而波动约三分之一。下面每节都使用测量值而非名义值，因此后续校正也会受到这种噪声影响。

# %%
# 可视化分布
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=results["sharpes"],
        nbinsx=30,
        name="Observed Sharpes",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
)

# 添加标记
fig.add_vline(
    x=0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="True SR=0",
)
fig.add_vline(
    x=results["max_sharpe"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Max={results['max_sharpe']:.2f}",
)

fig.update_layout(
    title="Distribution of observed Sharpe ratios across the tested strategies",
    xaxis_title="Observed Sharpe Ratio",
    yaxis_title="Count",
    height=400,
)
show_plotly_with_alt(
    fig,
    (
        f"Histogram of the observed Sharpe ratios from {NULL_STRATEGIES:,} strategies "
        "simulated with no edge at all, with a dashed vertical line at the true Sharpe of "
        "zero and a second at the largest value the sample produced. Every strategy here has "
        "the same true Sharpe by construction, so the spread is sampling noise and the "
        "maximum is what selecting the best of this many produces from noise alone."
    ),
)

# %% [markdown]
# <a id="2-what-the-correction-costs-a-good-looking-strategy"></a>
#
# ## 2. 校正会给看似不错的策略带来怎样的折减
#
# 使用 `ml4t-diagnostic` 计算经过适当校正的 DSR。

# %%
# 生成一个观测 Sharpe = 1.5 的“入选”策略
n_periods = NULL_PERIODS
target_sharpe = SELECTED_SHARPE

# 生成达到目标 Sharpe 的收益
daily_vol = 0.01
daily_mean = (target_sharpe * daily_vol) / np.sqrt(252)
returns = rng.normal(daily_mean, daily_vol, n_periods)

# 计算统计量
observed_sharpe = np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252)
skewness = stats.skew(returns)
kurtosis = stats.kurtosis(returns) + 3  # 从超额峰度换算为原始峰度

print(f"Observed Sharpe: {observed_sharpe:.3f}")
print(f"Skewness: {skewness:.3f}")
print(f"Excess Kurtosis: {kurtosis - 3:.3f}")

# %%
trials_list = [1, 5, 10, 25, 50, 100, 200, 500]
dsr_results = []
variance_trials = results["variance_sharpe"]

for k in trials_list:
    # 计算 DSR
    dsr_result = deflated_sharpe_ratio(
        observed_sharpe=observed_sharpe,
        skewness=skewness,
        kurtosis=kurtosis,
        n_samples=n_periods,
        n_trials=k,
        variance_trials=variance_trials,
        return_format="probability",
    )

    dsr_results.append({"n_trials": k, "dsr_probability": dsr_result})

dsr_df = pl.DataFrame(dsr_results)

# %% [markdown]
# **DSR 与试验次数的关系**（多重检验折减：观测 Sharpe 不变时，试验次数越多，零假设上界越高，DSR 越低）：

# %%
dsr_df

# %%
# 可视化 DSR 随试验次数增加而下降
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dsr_df.get_column("n_trials").to_list(),
        y=(dsr_df.get_column("dsr_probability") * 100).to_list(),
        mode="lines+markers",
        name="DSR Probability",
        line={"color": COLORS["blue"], "width": 2},
    )
)
fig.add_hline(
    y=95,
    line_dash="dash",
    line_color=COLORS["positive"],
    annotation_text="95% confidence",
)
fig.add_hline(
    y=50,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="50-50 chance",
)
fig.update_layout(
    title="Deflated Sharpe probability against the number of strategies tested",
    xaxis_title="Number of Strategies Tested",
    yaxis_title="DSR probability (%)",
    xaxis_type="log",
    height=500,
)
_n_trials_ticks = dsr_df.get_column("n_trials").to_list()
fig.update_xaxes(
    tickmode="array",
    tickvals=_n_trials_ticks,
    ticktext=[str(t) for t in _n_trials_ticks],
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of the deflated Sharpe probability in percent against the number of "
        "strategies tested, on a logarithmic horizontal axis, with dashed reference lines at "
        "95 percent and at 50. One observed Sharpe is held fixed across the whole curve and "
        "only the trial count varies, so the curve is the deflation alone rather than a "
        "change in the estimate."
    ),
)

# %% [markdown]
# <a id="3-the-same-result-in-three-units"></a>
#
# ## 3. 用三种单位表示同一结果
#
# DSR 函数支持多种输出格式，以适用于不同用途。

# %%
k = 50
dsr_inputs = {
    "observed_sharpe": observed_sharpe,
    "skewness": skewness,
    "kurtosis": kurtosis,
    "n_samples": n_periods,
    "n_trials": k,
    "variance_trials": variance_trials,
}
dsr_prob = deflated_sharpe_ratio(**dsr_inputs, return_format="probability")
dsr_zscore = deflated_sharpe_ratio(**dsr_inputs, return_format="zscore")
dsr_adjusted = deflated_sharpe_ratio(**dsr_inputs, return_format="adjusted")

print("=" * 60)
print(f"DSR RESULTS (Observed SR={observed_sharpe:.3f}, K={k} trials)")
print("=" * 60)
print(f"\nProbability above the selection benchmark: {dsr_prob:.1%}")
print(f"Z-score: {dsr_zscore:.3f}")
print(f"Adjusted Sharpe: {dsr_adjusted:.3f}")

# %% [markdown]
# <a id="4-how-much-skewness-and-kurtosis-matter"></a>
#
# ## 4. 偏度和峰度有多大影响
#
# 偏度和峰度会显著影响 Sharpe 比率的可靠性。

# %%
# 分析非正态性的影响
skewness_values = [-1.5, -0.5, 0, 0.5, 1.5]
kurtosis_values = [3, 5, 7, 10]  # 原始峰度（正态分布为3）

results_matrix = []

for skew in skewness_values:
    for kurt in kurtosis_values:
        dsr = deflated_sharpe_ratio(
            observed_sharpe=SELECTED_SHARPE,
            skewness=skew,
            kurtosis=kurt,
            n_samples=NULL_PERIODS,
            n_trials=NONNORMAL_TRIALS,
            variance_trials=variance_trials,
            return_format="probability",
        )
        results_matrix.append(
            {
                "skewness": skew,
                "kurtosis": kurt,
                "excess_kurtosis": kurt - 3,
                "dsr_probability": dsr,
            }
        )

nonnorm_df = pl.DataFrame(results_matrix)

# %%
pivot = nonnorm_df.pivot(on="kurtosis", index="skewness", values="dsr_probability")
skew_col = pivot.get_column("skewness").to_list()
kurt_cols = [c for c in pivot.columns if c != "skewness"]
z_values = pivot.select(kurt_cols).to_numpy() * 100

fig = go.Figure(
    data=go.Heatmap(
        z=z_values,
        x=[f"k={k}" for k in kurt_cols],
        y=[f"s={s:.1f}" for s in skew_col],
        # 使用顺序色阶而非发散色阶：折减概率没有适合作为发散色阶中心点的有意义中点；红到绿的渐变会让读者把较高单元格解读为更好，而本表并不作出这种判断。
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar={"title": "DSR %"},
        text=np.round(z_values, 1),
        texttemplate="%{text}%",
        textfont={"size": 12},
    )
)

fig.update_layout(
    title="Deflated Sharpe probability by skewness and kurtosis",
    xaxis_title="Kurtosis",
    yaxis_title="Skewness",
    height=400,
)
show_plotly_with_alt(
    fig,
    (
        "Heatmap of the deflated Sharpe probability in percent over a grid of skewness and "
        "kurtosis settings, one cell per pair, each labelled. The observed Sharpe, sample "
        "length and trial count are held fixed across the grid, so the surface isolates what "
        "the two non-normality corrections do on their own. Rows and columns are the two "
        "moments, so a row reads as one moment varying and a column as the other."
    ),
)

# %% [markdown]
# <a id="5-selecting-the-largest-sharpe-from-variants-that-all-work-equally-well"></a>
#
# ## 5. 从表现同样有效的变体中挑选最大 Sharpe
#
# 第1节展示了在所有策略都无效的集合中进行选择会发生什么。本节讨论更难、也更现实的情况：每个候选策略都具有*相同*的真实优势，因此通过排序并没有什么可发现的。最大观测 Sharpe 与其他策略之间的差异完全来自运气，校正必须恰好消除这部分差异。
#
# 这些收益是根据参数分布抽取的样本，并非在价格上运行策略所得：这里既不加载 ETF 数据，也不计算任何信号。基于真实数据的扫描见案例研究。

# %%
# 生成30个真实 Sharpe 相同的合成变体。
n_variants = VARIANT_COUNT
true_sharpe = VARIANT_TRUE_SHARPE
n_periods = VARIANT_PERIODS
daily_vol = 0.015
daily_mean = true_sharpe * daily_vol / np.sqrt(252)

variant_results = []
variant_returns = np.empty((n_periods, n_variants))

for i in range(n_variants):
    candidate_returns = rng.normal(daily_mean, daily_vol, n_periods)
    variant_returns[:, i] = candidate_returns
    obs_sharpe = candidate_returns.mean() / candidate_returns.std(ddof=1) * np.sqrt(252)
    variant_results.append(
        {
            "variant": i + 1,
            "observed_sharpe": obs_sharpe,
            "skewness": stats.skew(candidate_returns),
            "kurtosis": stats.kurtosis(candidate_returns) + 3,
        }
    )

variants_df = pl.DataFrame(variant_results)
best = variants_df.filter(pl.col("observed_sharpe") == pl.col("observed_sharpe").max()).row(
    0, named=True
)

print(f"Sampled {n_variants} synthetic strategy variants")
print(f"\nBest variant (#{int(best['variant'])}):")
print(f"  Observed Sharpe: {best['observed_sharpe']:.3f}")
print(f"  Skewness: {best['skewness']:.3f}")
print(f"  Kurtosis: {best['kurtosis']:.3f}")

# %%
# 计算各变体之间的 Sharpe 方差
variance_across_variants = variants_df.get_column("observed_sharpe").var()

# 计算最佳变体的 DSR
dsr_best = deflated_sharpe_ratio(
    observed_sharpe=best["observed_sharpe"],
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_samples=n_periods,
    n_trials=n_variants,
    variance_trials=variance_across_variants,
    return_format="probability",
)

# 同时计算未经多重检验校正的原始 PSR
psr_best = probabilistic_sharpe_ratio(
    observed_sr=best["observed_sharpe"],
    benchmark_sr=0.0,
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_observations=n_periods,
)

print("=" * 60)
print("DSR ADJUSTMENT ON BEST-OF-30 SYNTHETIC VARIANTS")
print("=" * 60)
print(f"\nVariants sampled: {n_variants}")
print(f"Variance across variants: {variance_across_variants:.4f}")
print(f"\nBest variant Sharpe: {best['observed_sharpe']:.3f}")
print("\nWithout multiple-testing correction (PSR):")
print(f"  Probability SR > 0: {psr_best:.1%}")
print("\nWith multiple-testing correction (DSR):")
print(f"  Probability above selection benchmark: {dsr_best:.1%}")
print(f"\n{'SIGNIFICANT' if dsr_best > 0.95 else 'NOT SIGNIFICANT'} at 95% confidence")

# %% [markdown]
# <a id="6-a-second-correction-with-a-different-idea-of-the-penalty"></a>
#
# ## 6. 第二种校正，其惩罚思路有所不同
#
# DSR 和 RAS 都用于处理回测过拟合，但视角不同：
# - **DSR**：多重检验校正（测试了多少个策略？）
# - **RAS**：复杂度惩罚（候选收益类别拟合随机符号的容易程度）。
#
# RAS 下界适用于收益已缩放至单位方差的单期 Sharpe 比率。因此，代码先将每个变体的收益除以其自身波动率，再测量复杂度；从单期 Sharpe 中扣除两项惩罚后，才把下界年化，以便与年化 DSR 并列比较。

# %%
# 将每个变体的收益缩放为单位方差，再用同一组候选收益序列计算复杂度。
standardized_variants = variant_returns / variant_returns.std(axis=0, ddof=1)
R_hat = rademacher_complexity(
    standardized_variants,
    n_simulations=1000,
    random_state=SEED,
)
annualizer = np.sqrt(252)


def ras_per_period(observed_annual_sharpe: float):
    """对年化 Sharpe 作 RAS 调整，各项运算统一使用单期单位。"""
    return ras_sharpe_adjustment(
        observed_sharpe=np.array([observed_annual_sharpe / annualizer]),
        complexity=R_hat,
        n_samples=n_periods,
        n_strategies=n_variants,
        delta=0.05,
        return_result=True,
    )


ras_best = ras_per_period(best["observed_sharpe"])
ras_adjusted = float(ras_best.adjusted_values[0] * annualizer)

# DSR 调整后的 Sharpe
dsr_adjusted_sharpe = deflated_sharpe_ratio(
    observed_sharpe=best["observed_sharpe"],
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_samples=n_periods,
    n_trials=n_variants,
    variance_trials=variance_across_variants,
    return_format="adjusted",
)

print("=" * 60)
print("DSR vs RAS COMPARISON")
print("=" * 60)
print(f"\nObserved Sharpe: {best['observed_sharpe']:.3f}")
print(f"\nDSR Adjusted Sharpe: {dsr_adjusted_sharpe:.3f}")
print(f"RAS Adjusted Sharpe: {ras_adjusted:.3f}")
print(f"\nRademacher Complexity: {R_hat:.4f}")
print(
    f"Annualized RAS penalties: data snooping {ras_best.data_snooping_penalty * annualizer:.2f}, "
    f"estimation error {ras_best.estimation_error * annualizer:.2f}"
)
print("\nInterpretation:")
print(f"  DSR penalizes for {n_variants} trials tested")
print(f"  RAS penalizes the candidate return class (R={R_hat:.4f})")

# %% [markdown]
# RAS 的两项惩罚来源不同。数据窥探惩罚等于标准化收益序列的复杂度乘以二。候选家族中独立的收益模式越多，这项惩罚越大。估计误差项只取决于样本长度、变体数和 `delta`，因为下界要对所有变体同时成立。年化时，两项惩罚都乘以每年期数的平方根。下面的扫描固定这两项，只改变观测 Sharpe，因此 RAS 线就是对角线向下平移两项惩罚之和。
#
# 下图横轴为观测 Sharpe，纵轴为校正后的 Sharpe，均按年化单位显示。灰色虚线表示不作校正；同一横坐标下，DSR 或 RAS 曲线与虚线的垂直距离就是对应方法的惩罚。

# %%
# 可视化一系列观测 Sharpe 对应的调整结果
observed_range = np.linspace(0.5, 2.5, 20)

dsr_adjusted_list = []
ras_adjusted_list = []

for sr in observed_range:
    dsr_adj = deflated_sharpe_ratio(
        observed_sharpe=sr,
        skewness=-0.3,
        kurtosis=4.0,
        n_samples=n_periods,
        n_trials=n_variants,
        variance_trials=variance_across_variants,
        return_format="adjusted",
    )

    ras_adj = float(ras_per_period(sr).adjusted_values[0] * annualizer)

    dsr_adjusted_list.append(dsr_adj)
    ras_adjusted_list.append(ras_adj)

# %%
# 绘制 DSR 与 RAS 的调整结果
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=observed_range,
        mode="lines",
        name="Observed (no adjustment)",
        line={"dash": "dash", "color": COLORS["neutral"]},
    )
)
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=dsr_adjusted_list,
        mode="lines+markers",
        name="DSR Adjusted",
        line={"color": COLORS["blue"]},
    )
)
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=ras_adjusted_list,
        mode="lines+markers",
        name="RAS Adjusted",
        line={"color": COLORS["amber"]},
    )
)

fig.update_layout(
    title="Adjusted against observed Sharpe ratio, under two corrections",
    xaxis_title="Observed Sharpe Ratio",
    yaxis_title="Adjusted Sharpe Ratio",
    height=500,
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of adjusted against observed Sharpe ratio, with the RAS and DSR "
        "adjustments as separate lines and a dashed grey diagonal marking no adjustment at "
        "all. Both adjustments are applied to the same observed values on the horizontal "
        "axis, so vertical distance from the diagonal is each method's penalty at that "
        "observation. Both are in annualized Sharpe units, and the RAS line sits a constant "
        "penalty below the diagonal because its complexity term does not depend on the "
        "observed value."
    ),
)

# %% [markdown]
# <a id="7-choosing-between-them-and-what-a-threshold-implies"></a>
#
# ## 7. 如何选择，以及阈值意味着什么
#
# <a id="when-each-one-applies"></a>
#
# ### 各自适用的情况
#
# | 情况 | 推荐方法 |
# |-----------|--------------------|
# | 测试了许多策略变体 | DSR |
# | 复杂机器学习模型 | RAS |
# | 参数优化 | DSR |
# | 特征选择 | RAS |
# | 两者都适用 | 同时使用，并报告更保守的结果 |
#
# <a id="what-a-strategy-has-to-clear"></a>
#
# ### 策略必须达到什么标准
#
# 所需的观测 Sharpe 并非一个通用查表值，而是取决于样本长度、试验间离散程度、偏度和峰度。下面的计算固定这些假设，并针对不同试验次数求解相应阈值。

# %%
# 计算不同试验次数下达到显著性所需的最小 Sharpe
trial_counts = [5, 10, 25, 50, 100, 200, 500]
min_sharpes = []

for k in trial_counts:
    # 二分查找使 DSR > 0.95 的最小 Sharpe
    low, high = 0.5, 4.0

    while high - low > 0.01:
        mid = (low + high) / 2
        dsr = deflated_sharpe_ratio(
            observed_sharpe=mid,
            skewness=-0.3,
            kurtosis=4.0,
            n_samples=VARIANT_PERIODS,
            n_trials=k,
            variance_trials=variance_across_variants,
            return_format="probability",
        )

        if dsr < 0.95:
            low = mid
        else:
            high = mid

    min_sharpes.append({"n_trials": k, "min_sharpe_95": (low + high) / 2})

min_sharpe_df = pl.DataFrame(min_sharpes)

# %% [markdown]
# 该表给出在不同试验次数下，策略的观测 Sharpe 必须达到多少才能越过折减阈值。应在开始搜索之前阅读，而不是搜索结束之后；它说明了搜索需要找到怎样的结果。

# %%
min_sharpe_df

# %% [markdown]
# <a id="8-asking-whether-the-selection-itself-was-stable"></a>
#
# ## 8. 检查选择过程本身是否稳定
#
# PBO 从*选择过程*角度补充 DSR。将观测值划分为偶数个数据块后，组合对称交叉验证（CSCV）会将一半数据块分配给 IS，另一半互补数据块分配给 OOS。样本内选出的策略在样本外有多少次排在后半部分？
#
# 输入矩阵的每一行都必须表示一个互补的 CSCV 划分，每个单元格都必须根据对应策略的收益序列计算。独立随机生成的 IS/OOS 评分矩阵并未实现这一机制。
#
# 我们使用实际模拟的收益序列构造两个诊断场景：
#
# 1. **全噪声集合。** 每个候选策略的真实 SR = 0。按样本内最大值进行选择，就是在噪声中进行选择。
# 2. **混合集合。** 少数候选策略具有真实优势，其余都是噪声。稳定有效的候选策略可以在 IS 和 OOS 中都保持优势。

# %%
PBO_OBSERVATIONS = 4800
N_BLOCKS = 10
N_STRATEGIES = 20
PBO_TRUE_SR_SIGNAL = 1.5
DSR_PASS_THRESHOLD = 0.95
PBO_REJECT_THRESHOLD = 0.25


# %% [markdown]
# 模拟候选策略的收益历史，用于比较 DSR 和 PBO。


# %%
def simulate_strategy_returns(
    true_sr_by_strategy: np.ndarray,
    n_observations: int,
    daily_vol: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    """为每个候选策略模拟一段收益历史。"""
    rng = np.random.default_rng(seed)
    daily_means = true_sr_by_strategy * daily_vol / np.sqrt(252)
    return rng.normal(
        loc=daily_means,
        scale=daily_vol,
        size=(n_observations, len(true_sr_by_strategy)),
    )


# %%
def _sharpe_from_moments(count: int, sums: np.ndarray, sums_sq: np.ndarray) -> np.ndarray:
    """根据充分统计量计算样本年化 Sharpe。"""
    means = sums / count
    variances = np.maximum((sums_sq - sums**2 / count) / (count - 1), 1e-12)
    return means / np.sqrt(variances) * np.sqrt(252)


# %% [markdown]
# 构造互补的样本内和样本外 CSCV Sharpe 矩阵。


# %%
def cscv_sharpe_matrices(
    strategy_returns: np.ndarray,
    n_blocks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """为每种 CSCV 组合构建互补的 IS/OOS Sharpe 行。"""
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer of at least 2")
    blocks = np.array_split(strategy_returns, n_blocks, axis=0)
    counts = np.array([len(block) for block in blocks])
    sums = np.stack([block.sum(axis=0) for block in blocks])
    sums_sq = np.stack([(block**2).sum(axis=0) for block in blocks])
    total_count, total_sums = counts.sum(), sums.sum(axis=0)
    total_sums_sq = sums_sq.sum(axis=0)
    split_indices = list(combinations(range(n_blocks), n_blocks // 2))
    is_sharpes = np.empty((len(split_indices), strategy_returns.shape[1]))
    oos_sharpes = np.empty_like(is_sharpes)
    for row, selected in enumerate(split_indices):
        selected = np.asarray(selected)
        is_count = int(counts[selected].sum())
        is_sums = sums[selected].sum(axis=0)
        is_sums_sq = sums_sq[selected].sum(axis=0)
        is_sharpes[row] = _sharpe_from_moments(is_count, is_sums, is_sums_sq)
        oos_sharpes[row] = _sharpe_from_moments(
            total_count - is_count, total_sums - is_sums, total_sums_sq - is_sums_sq
        )
    return is_sharpes, oos_sharpes


# %% [markdown]
# <a id="when-nothing-works"></a>
#
# ### 所有策略都无效时
#
# 按样本内最大值进行选择，就是在噪声中进行选择。输出结果报告了这一模拟面板中由此产生的排名不稳定频率。

# %%
true_sr_noise = np.zeros(N_STRATEGIES)
noise_returns = simulate_strategy_returns(
    true_sr_noise,
    n_observations=PBO_OBSERVATIONS,
    seed=42,
)
is_noise, oos_noise = cscv_sharpe_matrices(noise_returns, N_BLOCKS)
pbo_noise = compute_pbo(is_performance=is_noise, oos_performance=oos_noise)
pbo_noise_dict = pbo_noise.to_dict() if hasattr(pbo_noise, "to_dict") else pbo_noise

print(
    f"All-noise PBO: {pbo_noise_dict['pbo']:.1%} "
    "(selection on noise has no persistent OOS advantage)"
)

# %% [markdown]
# <a id="when-something-does"></a>
#
# ### 有策略有效时
#
# 隐藏的真实情况是：策略0、7、14具有稳定的正预期收益，其余都是噪声。输出结果衡量由此得到的 PBO。

# %%
true_sr_mixed = np.zeros(N_STRATEGIES)
true_sr_mixed[[0, 7, 14]] = PBO_TRUE_SR_SIGNAL
mixed_returns = simulate_strategy_returns(
    true_sr_mixed,
    n_observations=PBO_OBSERVATIONS,
    seed=42,
)
is_mixed, oos_mixed = cscv_sharpe_matrices(mixed_returns, N_BLOCKS)
pbo_mixed = compute_pbo(is_performance=is_mixed, oos_performance=oos_mixed)
pbo_mixed_dict = pbo_mixed.to_dict() if hasattr(pbo_mixed, "to_dict") else pbo_mixed

print(
    f"Mixed-edge PBO: {pbo_mixed_dict['pbo']:.1%} "
    "(stable edge can persist across complementary samples)"
)

# %% [markdown]
# <a id="the-two-side-by-side"></a>
#
# ### 并列比较两种情况
#
# 下表对比两个场景，并展示在这次抽样中加入具有稳定正均值的候选策略是否会改变 PBO。

# %%
# 本节其余部分和图表使用的主要场景。
is_performance = is_mixed
oos_performance = oos_mixed
pbo_result = pbo_mixed
pbo_result_dict = pbo_mixed_dict
pbo_value = pbo_result_dict["pbo"]

pl.DataFrame(
    {
        "scenario": [
            "All noise (SR=0 for all)",
            f"Mixed (3 strategies with SR={PBO_TRUE_SR_SIGNAL:g})",
        ],
        "pbo": [pbo_noise_dict["pbo"], pbo_mixed_dict["pbo"]],
        "n_combinations": [
            pbo_noise_dict.get("n_combinations", 0),
            pbo_mixed_dict.get("n_combinations", 0),
        ],
        "degradation_mean": [
            pbo_noise_dict.get("degradation_mean", pbo_noise_dict.get("degradation")),
            pbo_mixed_dict.get("degradation_mean", pbo_mixed_dict.get("degradation")),
        ],
    }
)

# %% [markdown]
# <a id="how-the-block-count-changes-the-answer"></a>
#
# ### 数据块数量如何改变结果
#
# 数据块数量会改变互补 CSCV 划分的数量。这里对同一个混合优势收益面板重新分组，以保持数据和 IS/OOS 样本大小不变。

# %%
block_counts = [4, 6, 8, 10, 12, 16]
pbo_by_blocks = []

for n_blocks in block_counts:
    is_perf, oos_perf = cscv_sharpe_matrices(mixed_returns, n_blocks)
    pbo_res = compute_pbo(is_performance=is_perf, oos_performance=oos_perf)
    pbo_res_dict = pbo_res.to_dict() if hasattr(pbo_res, "to_dict") else pbo_res
    pbo_by_blocks.append(
        {
            "n_blocks": n_blocks,
            "pbo": pbo_res_dict["pbo"],
            "n_combinations": pbo_res_dict.get("n_combinations", 0),
        }
    )

pbo_blocks_df = pl.DataFrame(pbo_by_blocks)

# %% [markdown]
# 同一模拟收益面板下的 **PBO 与 CSCV 数据块数量的关系**：

# %%
pbo_blocks_df

# %%
# 可视化 PBO 对 CSCV 划分数量的敏感性。
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(
    go.Scatter(
        x=pbo_blocks_df["n_blocks"].to_list(),
        y=(pbo_blocks_df["pbo"] * 100).to_list(),
        name="PBO (%)",
        mode="lines+markers",
        line={"color": COLORS["blue"]},
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Scatter(
        x=pbo_blocks_df["n_blocks"].to_list(),
        y=pbo_blocks_df["n_combinations"].to_list(),
        name="Combinations",
        mode="lines+markers",
        line={"color": COLORS["amber"]},
    ),
    secondary_y=True,
)

fig.update_layout(
    title="Backtest overfitting probability and combination count, by block count",
    xaxis_title="Number of CSCV blocks",
    height=400,
)
fig.add_hline(y=50, line_dash="dash", line_color=COLORS["neutral"], secondary_y=False)
fig.update_yaxes(title_text="PBO (%)", range=[-5, 100], secondary_y=False)
fig.update_yaxes(
    title_text="Number of combinations",
    type="log",
    tickmode="array",
    tickvals=pbo_blocks_df["n_combinations"].to_list(),
    # 根据数值生成标签，而非手动输入：若数据块划分网格改变，手写标签就可能对应到错误的刻度。
    ticktext=[f"{n:,}" for n in pbo_blocks_df["n_combinations"].to_list()],
    secondary_y=True,
)
show_plotly_with_alt(
    fig,
    (
        "Dual-axis line chart against the number of CSCV blocks. The left axis carries the "
        "backtest overfitting probability in percent with a dashed reference line at 50; the "
        "right, logarithmic, axis carries the number of train/test combinations the block "
        "count produces. The two series share a panel because both are consequences of the "
        "same block count, and they measure unrelated quantities."
    ),
)

# %% [markdown]
# <a id="dsr-and-pbo-answer-different-questions"></a>
#
# ### DSR 和 PBO 回答不同问题
#
# DSR 将入选 Sharpe 与多重检验基准进行比较；PBO 则评估 IS 中的选择在互补样本间是否稳定。下面的收益面板为每个候选策略设置各不相同的数据块特定优势，但对每个候选策略而言，这些优势跨数据块的平均值为零；这样无需凭空构造相互独立的 IS/OOS 评分矩阵，也能产生时间不稳定性。最终结果由计算得到的诊断指标决定；示例不会强迫任一种方法通过或失败。


# %%
def simulate_regime_sensitive_returns(
    n_observations: int,
    n_strategies: int,
    n_blocks: int,
    seed: int,
    block_sharpe_scale: float = 3.0,
    daily_vol: float = 0.01,
) -> np.ndarray:
    """模拟预期收益随时间数据块而变化的候选策略。"""
    rng = np.random.default_rng(seed)
    block_sharpes = rng.normal(0, block_sharpe_scale, (n_blocks, n_strategies))
    block_sharpes -= block_sharpes.mean(axis=0, keepdims=True)
    result = np.empty((n_observations, n_strategies))
    for indices, block_sr in zip(
        np.array_split(np.arange(n_observations), n_blocks), block_sharpes
    ):
        daily_means = block_sr * daily_vol / np.sqrt(252)
        result[indices] = rng.normal(daily_means, daily_vol, (len(indices), n_strategies))
    return result


# %%
true_n_trials = 200
reported_n_trials = 10
overfit_returns = simulate_regime_sensitive_returns(
    n_observations=PBO_OBSERVATIONS,
    n_strategies=true_n_trials,
    n_blocks=N_BLOCKS,
    seed=123,
)
is_perf_overfit, oos_perf_overfit = cscv_sharpe_matrices(overfit_returns, N_BLOCKS)
best_idx = int(np.argmax(is_perf_overfit[0]))
best_is_sharpe = float(is_perf_overfit[0, best_idx])
best_oos_sharpe = float(oos_perf_overfit[0, best_idx])
first_blocks = np.array_split(overfit_returns, N_BLOCKS, axis=0)[: N_BLOCKS // 2]
first_is_returns = np.concatenate(first_blocks)[:, best_idx]
is_skewness = float(stats.skew(first_is_returns))
is_kurtosis = float(stats.kurtosis(first_is_returns) + 3)
is_sharpe_variance = float(np.var(is_perf_overfit[0], ddof=1))

# %%
# 分别使用少报的试验数和真实试验数计算 DSR，并与 PBO 比较。
dsr_underreported = deflated_sharpe_ratio(
    observed_sharpe=best_is_sharpe,
    skewness=is_skewness,
    kurtosis=is_kurtosis,
    n_samples=len(first_is_returns),
    n_trials=reported_n_trials,
    variance_trials=is_sharpe_variance,
    return_format="probability",
)

dsr_true = deflated_sharpe_ratio(
    observed_sharpe=best_is_sharpe,
    skewness=is_skewness,
    kurtosis=is_kurtosis,
    n_samples=len(first_is_returns),
    n_trials=true_n_trials,
    variance_trials=is_sharpe_variance,
    return_format="probability",
)

pbo_overfit = compute_pbo(
    is_performance=is_perf_overfit,
    oos_performance=oos_perf_overfit,
)
pbo_overfit_dict = pbo_overfit.to_dict() if hasattr(pbo_overfit, "to_dict") else pbo_overfit

# %%
print("\n" + "=" * 70)
print("CASE STUDY: TRIAL CORRECTION AND TEMPORAL STABILITY")
print("=" * 70)
print(f"\nTrue trials tested: {true_n_trials}")
print(f"Reported trials: {reported_n_trials}")
print(f"\nBest strategy IS Sharpe: {best_is_sharpe:.2f}")
print(f"Best strategy OOS Sharpe: {best_oos_sharpe:.2f}")
print(f"Performance degradation: {(best_is_sharpe - best_oos_sharpe):.2f}")

_ur_verdict = "passes" if dsr_underreported >= DSR_PASS_THRESHOLD else "fails"
_true_verdict = "passes" if dsr_true >= DSR_PASS_THRESHOLD else "fails"
_pbo_verdict = (
    "flags instability" if pbo_overfit_dict["pbo"] > PBO_REJECT_THRESHOLD else "does not flag"
)

print("\n--- DETECTION RESULTS ---")
print(f"DSR (under-reported trials={reported_n_trials}): {dsr_underreported:.1%}, {_ur_verdict}")
print(f"DSR (true trial count={true_n_trials}): {dsr_true:.1%}, {_true_verdict}")
print(f"PBO (all CSCV splits): {pbo_overfit_dict['pbo']:.1%}, {_pbo_verdict}")
print("\nDSR tests the selected split against its trial benchmark.")
print("PBO tests whether selection persists across complementary time blocks.")

# %% [markdown]
# <a id="which-of-the-three-to-reach-for"></a>
#
# ### 三种方法如何选择
#
# | 方法 | 适用情况 | 衡量内容 |
# |--------|----------|----------|
# | **DSR** | 已知试验次数和离散程度 | 超过选择基准的证据 |
# | **PBO** | 基于 CSCV 选择策略 | 样本内选出的策略在样本外排名低于中位数的频率 |
# | **RAS** | 候选策略表现矩阵 | 基于复杂度的表现下界 |
#
# **决策框架**：
#
# 1. 已知试验次数和试验间离散程度时，使用 DSR。
# 2. 能够获得互补 CSCV 表现时，使用 PBO。
# 3. 能够获得候选收益或预测类别时，使用 RAS。
# 4. 在查看诊断结果之前设定决策阈值。
# 5. 将这些诊断视为互补证据，而非部署规则。
#
# **建议**：使用多种方法。如果任何一种发出警示，都应进一步调查。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="what-to-take-away"></a>
#
# ### 需要理解的要点
#
# 1. **选择偏差可以测量**：零假设下的最大 Sharpe 会随试验次数增加而上升。
# 2. **非正态性的影响取决于条件**：偏度和峰度会改变 DSR 的分母。当观测 Sharpe 低于基准时，分母增大会使负 z 分数向零靠近，并可能小幅提高概率；若观测 Sharpe 高于基准，则方向相反。
# 3. **DSR 提供经过校准的统计量**：其基准纳入了选择过程。
# 4. **PBO 使用 CSCV**：每种 IS 数据块分配都配有互补的 OOS 划分。
# 5. **组合使用多种方法**：通过 DSR、PBO 和 RAS 全面检测过拟合。
#
# <a id="what-to-do"></a>
#
# ### 应采取的做法
#
# 1. **始终跟踪试验次数**：记录每个测试过的策略变体。
# 2. **同时报告 DSR 和原始 Sharpe**：披露完整试验次数。
# 3. **采用现实的参数**：在计算中考虑非正态性。
# 4. **预先登记阈值**：在检查结果之前选定决策标准。
#
# <a id="the-checklist"></a>
#
# ### 检查清单
#
# - [ ] 统计所有测试过的策略变体，包括很早就放弃的变体。
# - [ ] 测量这些变体之间的 Sharpe 方差，而不是假定一个方差值。
# - [ ] 测量入选策略收益的偏度和峰度。
# - [ ] 使用上述全部数据计算折减 Sharpe 比率。
# - [ ] 根据同一收益面板的互补 CSCV 划分计算 PBO。
# - [ ] 比较三种校正，并调查结果不一致之处。
# - [ ] 使用在上述计算开始之前就记录下来的阈值。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本 notebook 中的每个策略都是参数化抽样生成的。真实候选策略共用数据、特征和信号，因此它们的 Sharpe 比率彼此相关，有效独立试验次数小于候选数。把原始候选数输入校正会导致过度折减；若输入有效次数，则需要先对其进行估计。
# - 假设试验次数已知。实际上，人们通常不会记录那些看了一眼就放弃的变体；第8节展示了少报试验次数会如何影响结果。
# - 校正方法将收益矩视为已知。对于较短的业绩记录，这些矩本身的估计误差范围很宽，并会传递到折减后的概率中，但这里没有展示这种影响。
# - PBO 假设各数据块可交换。某策略的优势若确实在样本期内衰减，统计量会将其标记为不稳定；这个判断在统计意义上正确，但若将其解读为过拟合则会产生误导。

# %%
# 汇总
print("=" * 80)
print("OVERFITTING DETECTION SUMMARY")
print("=" * 80)

print("\n1. SELECTION BIAS DEMONSTRATION:")
print(f"   - Tested 100 null strategies, best had SR = {results['max_sharpe']:.2f}")
print("   - Every candidate was generated with zero expected return")

print("\n2. DSR DECAY WITH TRIALS:")
print(f"   - 1 trial: DSR = {dsr_df.row(0, named=True)['dsr_probability']:.1%}")
print(f"   - 100 trials: DSR = {dsr_df.row(5, named=True)['dsr_probability']:.1%}")
print(f"   - 500 trials: DSR = {dsr_df.row(7, named=True)['dsr_probability']:.1%}")

print("\n3. CASE STUDY RESULT:")
print(f"   - Best synthetic variant: SR = {best['observed_sharpe']:.2f}")
print(f"   - Without correction (PSR): {psr_best:.1%}")
print(f"   - With DSR correction: {dsr_best:.1%}")

print("\n4. DSR vs RAS:")
print(f"   - DSR adjusted Sharpe: {dsr_adjusted_sharpe:.3f}")
print(f"   - RAS adjusted Sharpe: {ras_adjusted:.3f}")

print("\n5. PBO ANALYSIS:")
print(f"   - Probability of Backtest Overfitting: {pbo_value:.1%}")
print("   - Computed from all complementary CSCV splits")

print("\n" + "=" * 80)
