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
# <a id="value-at-risk-and-conditional-value-at-risk"></a>
#
# # 风险价值与条件风险价值
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# **风险价值（VaR）**回答一个问题：接下来的一天若情况不佳但未达到灾难程度，持仓可能损失多少？选定一个置信水平，例如以二十天里最差的那一天为界，VaR 就是其余十九天不会超过的损失值。它只是损失分布的一个分位数，仅此而已。
#
# 这也是 VaR 的弱点，而**条件风险价值（CVaR）**正是对此的补充。VaR 给出损失阈值，却没有描述尾部损失有多重。CVaR 又称预期短缺（expected shortfall），衡量给定尾部概率内的平均损失。在连续分布下，它等于损失超过 VaR 阈值时的条件均值。
#
# 本 notebook 使用19年的真实 ETF 收益，以四种方法计算 VaR 和 CVaR，并检验这些数值是否经得起实际结果的核验。随后还会回答已发布 VaR 数值通常没有回答的两个问题：分散化投资组合能降低多少风险，以及在关键市场状态下风险会恶化多少。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 用四种方法估计损失分位数：根据观测收益、拟合正态分布、对正态分位数按观测分布形态进行校正，以及通过模拟估计；并说明各自的假设
# - 通过统计损失超过风险估计值的次数，并检查该次数是否与所声称的置信水平一致，来检验风险估计是否准确
# - 衡量分散化能降低多少组合尾部风险，并说明为何对 VaR 而言这是观测结果、对 CVaR 而言则是理论保证
# - 根据市场状态对风险估计进行条件分析，并确保用于分类的状态标签在对应收益出现时已经可知
# - 使用一种对低估惩罚大于高估的损失函数，对比波动率预测；这反映了风险管理实际面对的不对称性
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# - 第19.3节：衡量尾部风险：VaR 与 CVaR
# - 第19.4节：回撤、路径风险与恢复时间
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - 熟悉日收益序列和滚动波动率估计
# - 能够解读基于分位数的损失指标和回测超限次数

# %%
"""基于真实 ETF 收益计算风险价值与条件风险价值。"""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from arch import arch_model
from IPython.display import Markdown, display
from ml4t.diagnostic.evaluation.distribution import analyze_distribution
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

logging.disable(logging.INFO)

# %% tags=["parameters"]
SYMBOL = "SPY"
SEED = 42
PORTFOLIO_SYMBOLS = ["SPY", "AGG", "GLD", "EFA", "EEM"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
ROLLING_WINDOW = 252
REGIME_WINDOW = 63
REGIME_MIN_HISTORY = 252
FORECAST_EVALUATION_START = "2020-01-02"
N_MC_SIMULATIONS = 10_000
CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]
BACKTEST_CONFIDENCE = 0.95
ROLLING_VAR_WINDOW = 21
EWMA_LAMBDA = 0.94

# %%
OUTPUT_DIR = get_output_dir(19, "var_cvar")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `SYMBOL` 用于单资产分析，`PORTFOLIO_SYMBOLS` 用于分散化分析。五项资产分别覆盖美国股票、美国债券、黄金、发达市场和新兴市场，因此组成资产不太可能同时下跌。
# - `START_DATE` 和 `END_DATE` 界定样本范围。起始日期特意设在2008年之前，因为不包含危机时期的尾部风险样本无法衡量正确的问题。
# - `ROLLING_WINDOW` 是计算滚动 VaR 所使用的回溯窗口，约为一个交易年。窗口越短，对波动率变化反应越快，但用于估计极端尾部的观测也越少：本节报告的最高置信水平，大约只依赖窗口内最差的两三个交易日。
# - `REGIME_WINDOW` 是计算波动率状态的窗口，约为一个季度；`REGIME_MIN_HISTORY` 则规定必须积累多少历史数据后，notebook 才会将波动率划分为三分位状态。
# - `FORECAST_EVALUATION_START` 是波动率预测比较的起始日期。GARCH 模型严格使用该日期之前的数据估计，因此所有方法的比较均为样本外评估。
# - `CONFIDENCE_LEVELS` 是并列报告的覆盖水平；`BACKTEST_CONFIDENCE` 则是回测所采用的置信水平。
# - `ROLLING_VAR_WINDOW` 和 `EWMA_LAMBDA` 是三种波动率预测方法中两种方法的参数。lambda 按 RiskMetrics 约定设置：每日方差估计保留昨天估计值的一定比例，其余部分由昨天的平方收益补足。
# - `N_MC_SIMULATIONS` 是模拟 VaR 抽取的路径数，仅影响该项估计的精度。

# %% [markdown]
# <a id="1-load-etf-returns"></a>
#
# ## 1. 加载 ETF 收益
#
# 单资产 VaR 分析使用 SPY；组合层面的分散化效应则使用五只 ETF 组成的多元化组合，涵盖美国股票、美国综合债券、黄金、发达市场和新兴市场。

# %%
etf_panel = (
    load_etfs()
    .filter(
        (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
        & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
        & pl.col("symbol").is_in(PORTFOLIO_SYMBOLS)
    )
    .sort(["symbol", "timestamp"])
)

returns_panel = (
    etf_panel.with_columns(ret=(pl.col("close") / pl.col("close").shift(1) - 1).over("symbol"))
    .drop_nulls("ret")
    .select(["timestamp", "symbol", "ret"])
)

# 单资产分析使用 SPY 的完整历史数据。下方组合 VaR 部分使用 returns_wide，
# 其中只保留五只 ETF 日期日历的交集。
returns_spy = (
    returns_panel.filter(pl.col("symbol") == SYMBOL).sort("timestamp").select(["timestamp", "ret"])
)
returns_wide = returns_panel.pivot(values="ret", index="timestamp", on="symbol").drop_nulls()
print(f"Loaded {returns_spy.height:,} {SYMBOL} daily returns (single-asset path)")
print(
    f"Loaded {returns_wide.height:,} aligned daily returns across "
    f"{len(PORTFOLIO_SYMBOLS)} ETFs (portfolio path)"
)
print(f"  {SYMBOL}: {returns_spy['timestamp'].min()} to {returns_spy['timestamp'].max()}")
print(
    f"  Portfolio (aligned): {returns_wide['timestamp'].min()} to {returns_wide['timestamp'].max()}"
)

dates = returns_spy["timestamp"].to_numpy()
returns = returns_spy["ret"].to_numpy()
N_DAYS = len(returns)

# %%
summary_stats = pl.DataFrame(
    {
        "metric": ["Mean (%)", "Std (%)", "Skewness", "Excess kurtosis"],
        SYMBOL: [
            np.mean(returns) * 100,
            np.std(returns) * 100,
            stats.skew(returns),
            stats.kurtosis(returns),
        ],
    }
).with_columns(pl.col(SYMBOL).round(4))
summary_stats

# %% [markdown]
# <a id="2-var-computation-methods"></a>
#
# ## 2. VaR 计算方法
#
# 每种方法都从不同的分布视角估计同一个损失分位数。历史 VaR 是非参数方法；参数 VaR 假设收益服从高斯分布；Cornish-Fisher 方法根据偏度和峰度调整高斯分位数；蒙特卡洛 VaR 则从拟合的 Student-t 分布中抽样，以体现厚尾特征。

# %% [markdown]
# <a id="historical-var"></a>
#
# ### 历史 VaR
#
# 历史 VaR 使用经验收益分布，不施加参数化分布形状假设。


# %%
def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """历史（非参数）VaR：$\\text{VaR}_\\alpha = -q_{1-\\alpha}(r)$。"""
    alpha = 1 - confidence
    return -np.percentile(returns, alpha * 100)


# %% [markdown]
# <a id="parametric-var"></a>
#
# ### 参数 VaR
#
# 假设收益近似服从正态分布时，高斯 VaR 可作为简洁的基准。


# %%
def parametric_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """参数（高斯）VaR：$-\\mu + \\sigma\\,\\Phi^{-1}(1-\\alpha)$。"""
    mu = np.mean(returns)
    sigma = np.std(returns)
    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha)
    return -(mu - z * sigma)


# %% [markdown]
# ### Cornish-Fisher VaR
#
# Cornish-Fisher VaR 根据偏度和峰度调整高斯分位数。


# %%
def cornish_fisher_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """使用偏度/峰度修正高斯分位数的 Cornish-Fisher VaR。"""
    mu = np.mean(returns)
    sigma = np.std(returns)
    s = stats.skew(returns)
    k = stats.kurtosis(returns)

    alpha = 1 - confidence
    z = stats.norm.ppf(alpha)
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return -(mu + z_cf * sigma)


# %% [markdown]
# <a id="monte-carlo-var"></a>
#
# ### 蒙特卡洛 VaR
#
# 蒙特卡洛 VaR 从拟合的 Student-t 分布中抽样，模拟未来路径并估计损失阈值。这里使用简单收益率，`horizon` 天的收益按日复利。Student-t 分布没有下界，只要有一次抽样意味着单日亏光本金或损失超过本金，函数就会报错。所有抽样均通过检查后，才计算各条路径的累计收益。`06_stress_testing` 在多日压力测试中也先检查单日损失下界，再计算复利。


# %%
def monte_carlo_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    n_simulations: int = N_MC_SIMULATIONS,
    horizon: int = 1,
    seed: int = SEED,
) -> float:
    """从拟合的 Student-t 分布抽样，估计蒙特卡洛 VaR。

    简单收益路径按 $\\prod_t (1 + r_t) - 1$ 复利累积。在 `horizon=1` 时，这与直接求和仅有舍入差异；期限越长，两种计算的差异越明显。
    """
    df, loc, scale = stats.t.fit(returns)
    rng = np.random.default_rng(seed)
    simulated = rng.standard_t(df, size=(n_simulations, horizon)) * scale + loc
    support_violations = int((simulated <= -1).sum())
    if support_violations:
        raise ValueError(
            f"Student-t sampled {support_violations} simple returns at or below -100%: "
            f"a t fitted with df={df:.2f} puts mass below the floor on a simple return, so "
            f"{n_simulations:,} paths of {horizon} days cannot all be compounded. Fit the "
            f"distribution to log returns, or shorten the horizon."
        )
    cumulative = np.prod(1 + simulated, axis=1) - 1
    alpha = 1 - confidence
    return -np.percentile(cumulative, alpha * 100)


# %% [markdown]
# <a id="method-comparison"></a>
#
# ### 方法比较
#
# 当尾部分布形状假设最重要时，各方法会产生分歧。尤其当经验超额峰度较大时，截断的 Cornish-Fisher 展开可能不稳定，因此需要通过覆盖率回测检验该估计，而不能自动认为它优于更简单的方法。

# %%
var_results = []
for conf in CONFIDENCE_LEVELS:
    var_results.append(
        {
            "confidence": conf,
            "historical": historical_var(returns, conf) * 100,
            "parametric": parametric_var(returns, conf) * 100,
            "cornish_fisher": cornish_fisher_var(returns, conf) * 100,
            "monte_carlo": monte_carlo_var(returns, conf) * 100,
        }
    )
var_df = pl.DataFrame(var_results)

# %%
fig = go.Figure()
x = [f"{round(c * 100)}%" for c in CONFIDENCE_LEVELS]
for method in ["historical", "parametric", "cornish_fisher", "monte_carlo"]:
    fig.add_trace(go.Bar(x=x, y=var_df[method], name=method.replace("_", " ").title()))
fig.update_layout(
    title="VaR by confidence level, four estimation methods",
    xaxis=dict(title="Confidence level", type="category"),
    yaxis_title="VaR (% of NAV)",
    barmode="group",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Grouped bars of VaR by confidence level, four methods per level. Three of the four sit "
    "close together at the shallowest level while Cornish-Fisher is a fraction of their height; "
    "by the deepest level Cornish-Fisher is the tallest bar by a wide margin and the other "
    "three have fanned apart, which is where the assumption about tail shape starts to matter.",
)

# %% [markdown]
# <a id="3-conditional-value-at-risk-cvar--expected-shortfall"></a>
#
# ## 3. 条件风险价值（CVaR / 预期短缺）
#
# CVaR 又称预期短缺（expected shortfall），取最差的 $1-\alpha$ 比例结果的平均损失。对连续分布，这等于损失突破 VaR 阈值时的条件平均损失。CVaR 满足次可加性，并纳入整个尾部的损失信息。当关注损失程度时，这两点使其成为常用的一致性风险度量。

# %% [markdown]
# <a id="historical-cvar"></a>
#
# ### 历史 CVaR
#
# 历史 CVaR 对最差的 $(1-\alpha) \cdot n$ 个已实现收益求平均。如果这个数不是整数，就按小数部分给边界上的那条观测赋权。直接把所有小于等于 VaR 分位数的收益都纳入平均，在收益有重复值时会得出不同结果。例如，若分位数落在一组零收益交易日上，这些日期会全部计入，使尾部涵盖的概率质量超过规定的 $1-\alpha$，估计量也就不再满足次可加性。


# %%
def historical_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """历史预期短缺：取样本中最差 $1-\\alpha$ 比例的平均损失。

    每条观测的概率为 1/n。令 m = (1 - confidence) * n，最差的 floor(m) 条收益按全额计入，下一条只取 m 的小数部分。这样即使多条观测等于 VaR 阈值，尾部也只涵盖规定的概率质量。
    """
    m = (1 - confidence) * len(returns)
    weights = np.clip(m - np.arange(len(returns)), 0, 1)
    return -float(np.dot(np.sort(returns), weights) / m)


# %% [markdown]
# <a id="parametric-cvar"></a>
#
# ### 参数 CVaR
#
# 参数 CVaR 在高斯分布假设下进一步解析估计预期尾部损失。


# %%
def parametric_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """参数（高斯）CVaR：$-\\mu + \\sigma \\frac{\\phi(\\Phi^{-1}(1-\\alpha))}{\\alpha}$。"""
    mu = np.mean(returns)
    sigma = np.std(returns)
    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha)
    phi_z = stats.norm.pdf(z)
    return -(mu - sigma * phi_z / alpha)


# %% [markdown]
# ### Student-t CVaR
#
# Student-t CVaR 可以描述比高斯分布更厚的尾部。


# %%
def student_t_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """基于拟合 Student-t 分布计算 CVaR（闭式表达）。"""
    df, loc, scale = stats.t.fit(returns)
    alpha = 1 - confidence
    t_val = stats.t.ppf(alpha, df)
    f_t = stats.t.pdf(t_val, df)
    return -loc + scale * (df + t_val**2) / ((df - 1) * alpha) * f_t


# %% [markdown]
# <a id="comparing-var-with-cvar"></a>
#
# ### 比较 VaR 与 CVaR

# %%
risk_measures = []
for conf in CONFIDENCE_LEVELS:
    risk_measures.append(
        {
            "confidence": conf,
            "var_historical": historical_var(returns, conf) * 100,
            "cvar_historical": historical_cvar(returns, conf) * 100,
            "var_parametric": parametric_var(returns, conf) * 100,
            "cvar_parametric": parametric_cvar(returns, conf) * 100,
            "cvar_student_t": student_t_cvar(returns, conf) * 100,
        }
    )
risk_df = pl.DataFrame(risk_measures)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["VaR comparison", "CVaR comparison"],
    shared_yaxes=True,
)
fig.add_trace(go.Bar(x=x, y=risk_df["var_historical"], name="VaR Historical"), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=risk_df["var_parametric"], name="VaR Parametric"), row=1, col=1)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_historical"], name="CVaR Historical"), row=1, col=2)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_parametric"], name="CVaR Parametric"), row=1, col=2)
fig.add_trace(go.Bar(x=x, y=risk_df["cvar_student_t"], name="CVaR Student-t"), row=1, col=2)
fig.update_yaxes(title_text="Risk (%)", row=1, col=1)
fig.update_yaxes(title_text="Risk (%)", row=1, col=2)
for col in [1, 2]:
    fig.update_xaxes(
        title_text="Confidence level",
        type="category",
        tickmode="array",
        tickvals=x,
        ticktext=x,
        row=1,
        col=col,
    )
fig.update_layout(title="VaR and CVaR estimates by confidence level", barmode="group", height=400)
show_plotly_with_alt(
    fig,
    "Two grouped bar panels on a shared vertical scale, VaR estimates on the left and CVaR "
    "estimates on the right, each with one group per confidence level. Every CVaR bar stands "
    "taller than the VaR bar for the same method and confidence level. How far it stands above "
    "depends on the method: the historical pair separates further at each deeper level while "
    "the parametric pair stays about as far apart throughout.",
)

# %% [markdown]
# 比较左右两幅图时，要对照同一种方法和同一置信水平。在所示各档，历史估计和正态参数估计的 CVaR 都高于各自的 VaR。随置信水平提高，历史估计的两者差距扩大，正态模型的差距则一直较小。在最高置信水平下，Student-t 模型给出的 CVaR 高于正态模型，反映了拟合分布的厚尾。

# %% [markdown]
# <a id="4-a-bound-that-assumes-nothing-about-the-distribution"></a>
#
# ## 4. 不依赖分布假设的上界
#
# Cantelli（单边 Chebyshev）不等式仅要求均值和方差有限，不依赖分布假设，即可给出最坏情形的尾部概率上界：
#
# $$P(X - \mu \geq k\sigma) \leq \frac{1}{1 + k^2}$$
#
# 该上界远弱于高斯上界，但适用于*任意*分布；当分布假设存疑时，可将其用作保守的压力测试基准。

# %%
k_values = [1.0, 1.5, 2.0, 3.0]
standardized_losses = (np.mean(returns) - returns) / np.std(returns)
cantelli_df = pl.DataFrame(
    {
        "k": k_values,
        "cantelli_bound": [1.0 / (1.0 + k**2) for k in k_values],
        "gaussian_tail": [stats.norm.sf(k) for k in k_values],
        "empirical_spy_tail": [np.mean(standardized_losses >= k) for k in k_values],
    }
).with_columns(pl.exclude("k").round(4))

fig = go.Figure()
for column, label in [
    ("cantelli_bound", "Cantelli bound"),
    ("gaussian_tail", "Gaussian tail"),
    ("empirical_spy_tail", "Empirical SPY tail"),
]:
    fig.add_trace(go.Scatter(x=k_values, y=cantelli_df[column], mode="lines+markers", name=label))
fig.update_layout(
    title="Tail probability against downside deviation, three estimates",
    xaxis_title="Downside deviation from mean (standard deviations)",
    yaxis_title="Tail probability",
    yaxis_tickformat=".1%",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Three curves of tail probability against standard deviations below the mean. The Cantelli bound sits far above both the Gaussian curve and the observed SPY frequencies at every point.",
)

# %% tags=["results"]
cantelli_k2 = cantelli_df.filter(pl.col("k") == 2.0).row(0, named=True)
display(
    Markdown(
        f"At $k=2$, the Cantelli bound is {cantelli_k2['cantelli_bound']:.1%}, "
        f"compared with {cantelli_k2['gaussian_tail']:.1%} under a Gaussian model and "
        f"{cantelli_k2['empirical_spy_tail']:.1%} in this SPY sample. The bound is "
        "distribution-free, but its conservatism limits its use as a day-to-day forecast."
    )
)

# %% [markdown]
# <a id="5-what-shape-is-the-return-distribution"></a>
#
# ## 5. 收益分布是什么形状
#
# `analyze_distribution` 和 `analyze_tails` 来自 `ml4t.diagnostic`，它们汇总了矩、正态性检验、Hill 估计器和 QQ 图诊断。这为参数方法、Cornish-Fisher 方法和 Student-t 方法的选择提供了实证依据。

# %%
dist_result = analyze_distribution(returns)
tail_analysis = dist_result.tail_analysis_result
distribution_summary = pl.DataFrame(
    {
        "metric": [
            "Jarque-Bera p-value",
            "Shapiro-Wilk p-value",
            "Hill tail index",
            "Normal QQ R-squared",
            "Student-t QQ R-squared",
            "Recommended distribution",
        ],
        "value": [
            f"{dist_result.jarque_bera_result.p_value:.4g}",
            f"{dist_result.shapiro_wilk_result.p_value:.4g}",
            f"{tail_analysis.hill_result.tail_index:.3f}",
            f"{tail_analysis.qq_normal.r_squared:.3f}",
            f"{tail_analysis.qq_t.r_squared:.3f}",
            dist_result.recommended_distribution,
        ],
    }
)
distribution_summary

# %% [markdown]
# <a id="6-did-the-estimates-hold-up"></a>
#
# ## 6. 风险估计经得起检验吗？
#
# VaR 估计的可靠性取决于其经验超限率。Kupiec 失败比例检验在二项分布零假设下，将实际超限率与设定的覆盖水平进行比较。


# %% [markdown]
# <a id="kupiec-proportion-of-failures-test"></a>
#
# ### Kupiec 失败比例检验


# %%
def kupiec_test(exceptions: np.ndarray, expected_rate: float) -> tuple[float, float]:
    """返回 Kupiec 似然比统计量及其 p 值。"""
    n = len(exceptions)
    x = int(np.sum(exceptions))
    p = expected_rate
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        lr = 2 * (x * np.log(x / (n * p)) + (n - x) * np.log((n - x) / (n * (1 - p))))
    return lr, float(stats.chi2.sf(lr, 1))


# %% [markdown]
# <a id="rolling-var-backtest-helper"></a>
#
# ### 滚动 VaR 回测辅助函数


# %%
def backtest_var(
    returns: np.ndarray,
    window: int = ROLLING_WINDOW,
    confidence: float = 0.95,
    method: str = "historical",
) -> dict:
    """使用实际一步损失回测滚动 VaR 估计值。"""
    var_func = {
        "historical": historical_var,
        "parametric": parametric_var,
        "cornish_fisher": cornish_fisher_var,
    }[method]

    var_estimates, exceptions = [], []
    for i in range(window, len(returns)):
        past = returns[i - window : i]
        v = var_func(past, confidence)
        var_estimates.append(v)
        exceptions.append(-returns[i] > v)

    var_estimates = np.array(var_estimates)
    exceptions = np.array(exceptions)
    n_exc = int(exceptions.sum())
    rate = n_exc / len(exceptions)
    expected = 1 - confidence
    lr, p_value = kupiec_test(exceptions, expected)

    return {
        "method": method,
        "n_observations": len(exceptions),
        "n_exceptions": n_exc,
        "exception_rate": rate,
        "expected_rate": expected,
        "exception_ratio": rate / expected,
        "kupiec_pvalue": p_value,
        "var_estimates": var_estimates,
        "exceptions": exceptions,
    }


# %%
backtest_results = []
for method in ["historical", "parametric", "cornish_fisher"]:
    backtest_results.append(
        backtest_var(returns, window=ROLLING_WINDOW, confidence=BACKTEST_CONFIDENCE, method=method)
    )

backtest_summary = pl.DataFrame(
    [
        {
            "method": r["method"],
            "exceptions": r["n_exceptions"],
            "rate_pct": r["exception_rate"] * 100,
            "ratio": r["exception_ratio"],
            "kupiec_p": r["kupiec_pvalue"],
            "reject_5pct": bool(r["kupiec_pvalue"] < 0.05),
        }
        for r in backtest_results
    ]
).with_columns(
    pl.col("rate_pct").round(4),
    pl.col("ratio").round(4),
    pl.col("kupiec_p").round(4),
)
backtest_summary

# %% [markdown]
# 超限率衡量其与设定覆盖目标之间的距离；Kupiec 检验则判断该差异在统计上是否显著偏离正确的无条件覆盖率。无法拒绝原假设只能提供覆盖率方面的证据，并不能证明模型有效。

# %% tags=["results"]
best_result = min(backtest_results, key=lambda r: abs(r["exception_ratio"] - 1))
backtest_by_method = {result["method"]: result for result in backtest_results}
historical_result = backtest_by_method["historical"]
parametric_result = backtest_by_method["parametric"]
cornish_fisher_result = backtest_by_method["cornish_fisher"]
display(
    Markdown(
        f"Historical VaR has an exception ratio of {historical_result['exception_ratio']:.2f} "
        f"with Kupiec $p={historical_result['kupiec_pvalue']:.3f}$. Parametric and "
        f"Cornish-Fisher VaR produce ratios of {parametric_result['exception_ratio']:.2f} "
        f"and {cornish_fisher_result['exception_ratio']:.2f}; their Kupiec p-values are "
        f"{parametric_result['kupiec_pvalue']:.3f} and "
        f"{cornish_fisher_result['kupiec_pvalue']:.3f}."
    )
)

# %%
test_dates = dates[ROLLING_WINDOW:]
test_returns = returns[ROLLING_WINDOW:]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=test_dates,
        y=test_returns * 100,
        mode="lines",
        name="Returns",
        line=dict(color=COLORS["neutral"], width=1),
    )
)
fig.add_trace(
    go.Scatter(
        x=test_dates,
        y=-best_result["var_estimates"] * 100,
        mode="lines",
        name="VaR (95%)",
        line=dict(color=COLORS["blue"], dash="dash"),
    )
)
mask = best_result["exceptions"]
fig.add_trace(
    go.Scatter(
        x=test_dates[mask],
        y=test_returns[mask] * 100,
        mode="markers",
        name="VaR exceptions",
        marker=dict(color=COLORS["negative"], size=6, symbol="x"),
    )
)
fig.update_layout(
    title="Daily returns against the VaR line over the sample",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    height=500,
)
show_plotly_with_alt(
    fig,
    "A daily return series with a dashed VaR line beneath it and crosses marking the days the loss exceeded that line. The crosses are not spread evenly: they bunch tightly in 2008 and 2020 and are sparse for long stretches between.",
)

# %% [markdown]
# <a id="7-rolling-var-and-cvar"></a>
#
# ## 7. 滚动 VaR 与 CVaR

# %%
rolling_var, rolling_cvar = [], []
for i in range(ROLLING_WINDOW, len(returns)):
    past = returns[i - ROLLING_WINDOW : i]
    rolling_var.append(historical_var(past, 0.95))
    rolling_cvar.append(historical_cvar(past, 0.95))
rolling_var = np.array(rolling_var)
rolling_cvar = np.array(rolling_cvar)
rolling_dates = dates[ROLLING_WINDOW:]

rolling_summary = pl.DataFrame(
    {
        "metric": ["Mean VaR(95%)", "Mean CVaR(95%)", "Mean CVaR/VaR ratio"],
        "value": [
            f"{np.mean(rolling_var) * 100:.3f}%",
            f"{np.mean(rolling_cvar) * 100:.3f}%",
            f"{np.mean(rolling_cvar) / np.mean(rolling_var):.2f}x",
        ],
    }
)
rolling_summary

# %%
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, subplot_titles=["Rolling VaR and CVaR", "CVaR / VaR ratio"]
)
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_var * 100,
        mode="lines",
        name="VaR 95%",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
_ = fig

# %% [markdown]
# 两条序列都使用过去 252 个交易日的日收益，且不进行年化。下方面板将预期短缺除以 VaR 进行归一化，以展示无法单靠损失阈值增大来解释的尾部严重程度变化。

# %%
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_cvar * 100,
        mode="lines",
        name="CVaR 95%",
        line=dict(color=COLORS["negative"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=rolling_dates,
        y=rolling_cvar / rolling_var,
        mode="lines",
        name="Ratio",
        line=dict(color=COLORS["copper"]),
    ),
    row=2,
    col=1,
)
fig.update_yaxes(title_text="Risk (%)", row=1, col=1)
fig.update_yaxes(title_text="CVaR / VaR", row=2, col=1)
fig.update_layout(
    title=(
        "Rolling VaR and CVaR, and the ratio between them"
        "<br><sup>252-trading-day trailing window; daily, unannualized returns</sup>"
    ),
    height=600,
)
show_plotly_with_alt(
    fig,
    "Two stacked panels over the full sample. The upper shows rolling VaR and CVaR moving together, spiking in 2008 and 2020. The lower shows their ratio, which stays above one throughout and moves independently of the level above it.",
)

# %% [markdown]
# <a id="8-tail-risk-conditioned-on-the-volatility-state"></a>
#
# ## 8. 按波动率状态分析尾部风险
#
# 无条件 VaR 对不同状态取平均，会掩盖高波动期出现的尾部放大。每天使用截至前一收盘的63个交易日日波动率，并使用当时可得的扩展式时点三分位阈值。当天收益绝不会用于定义自身所属状态。

# %%
regime_frame = returns_spy.with_columns(
    rolling_vol=pl.col("ret").rolling_std(window_size=REGIME_WINDOW).shift(1)
)
rolling_vol = regime_frame["rolling_vol"].to_numpy()
low_threshold = np.full(len(rolling_vol), np.nan)
high_threshold = np.full(len(rolling_vol), np.nan)
regimes = np.full(len(rolling_vol), None, dtype=object)

# %% [markdown]
# 每个日期的扩展阈值只使用截至当日上午已可获得的滞后波动率观测。最低历史长度要求可避免样本早期三分位划分不稳定。

# %%
for i, current_vol in enumerate(rolling_vol):
    available_history = rolling_vol[: i + 1]
    available_history = available_history[np.isfinite(available_history)]
    if np.isfinite(current_vol) and len(available_history) >= REGIME_MIN_HISTORY:
        low_threshold[i], high_threshold[i] = np.quantile(available_history, [0.33, 0.67])
        regimes[i] = (
            "Low Vol"
            if current_vol <= low_threshold[i]
            else "Mid Vol"
            if current_vol <= high_threshold[i]
            else "High Vol"
        )

valid_regimes = np.array([regime is not None for regime in regimes])
vol_dates = dates[valid_regimes]
vol_returns = returns[valid_regimes]
regimes = regimes[valid_regimes]

regime_rows = []
regime_stats = {}
for regime in ["Low Vol", "Mid Vol", "High Vol"]:
    mask = regimes == regime
    regime_ret = vol_returns[mask]
    var_val = historical_var(regime_ret, 0.95) * 100
    cvar_val = historical_cvar(regime_ret, 0.95) * 100
    regime_stats[regime] = {"var": var_val, "cvar": cvar_val, "n": int(mask.sum())}
    regime_rows.append(
        {
            "regime": regime,
            "n_days": int(mask.sum()),
            "var_95_pct": var_val,
            "cvar_95_pct": cvar_val,
            "cvar_var_ratio": cvar_val / var_val,
        }
    )
regime_df = pl.DataFrame(regime_rows).with_columns(pl.exclude("regime").round(3))

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["VaR by regime", "CVaR by regime"])
regime_names = list(regime_stats.keys())
colors = [COLORS["positive"], COLORS["amber"], COLORS["negative"]]
for col_i, metric in enumerate(["var", "cvar"], 1):
    vals = [regime_stats[r][metric] for r in regime_names]
    fig.add_trace(
        go.Bar(x=regime_names, y=vals, marker_color=colors, showlegend=False),
        row=1,
        col=col_i,
    )
    fig.update_yaxes(title_text=f"{metric.upper()} (%)", row=1, col=col_i)
fig.update_layout(
    title=(
        "VaR and CVaR by point-in-time volatility state"
        "<br><sup>Prior-close 63-trading-day volatility; expanding point-in-time terciles</sup>"
    ),
    height=400,
)
show_plotly_with_alt(
    fig,
    "Two bar panels, VaR on the left and CVaR on the right, each with one bar per volatility state. Both rise steeply from the low state to the high one.",
)

# %% tags=["results"]
low_vol_stats = regime_stats["Low Vol"]
high_vol_stats = regime_stats["High Vol"]
display(
    Markdown(
        f"CVaR rises from {low_vol_stats['cvar']:.2f}% in the low-volatility state to "
        f"{high_vol_stats['cvar']:.2f}% in the high-volatility state, a "
        f"{high_vol_stats['cvar'] / low_vol_stats['cvar']:.1f}x increase. Because each "
        "label is available before the return it classifies, a risk control can use this "
        "state without same-bar look-ahead."
    )
)

# %% [markdown]
# <a id="9-how-deep-the-losses-went-and-how-long-recovery-took"></a>
#
# ## 9. 损失有多深，以及恢复用了多久
#
# VaR 和 CVaR 是单点损失度量；回撤则刻画*路径*风险——损失有多深、恢复需要多久。对于同一底层收益序列，回撤指标与尾部指标强调的是同一分布的不同方面。


# %%
def drawdown_path(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回累计财富、滚动峰值和回撤（负百分比）序列。"""
    wealth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1
    return wealth, peak, dd


wealth, peak, drawdown = drawdown_path(returns)
max_dd = float(drawdown.min())
max_dd_idx = int(drawdown.argmin())
# 索引 -1 表示第一笔收益发生之前的价格观测。
peak_idx = int(np.argmax(np.r_[1.0, wealth[: max_dd_idx + 1]])) - 1
peak_date = (
    etf_panel.filter(pl.col("symbol") == SYMBOL)["timestamp"].min()
    if peak_idx == -1
    else dates[peak_idx]
)
recovery_offset = np.where(wealth[max_dd_idx:] >= peak[max_dd_idx])[0]
recovery_idx = int(max_dd_idx + recovery_offset[0]) if recovery_offset.size else None

drawdown_summary = pl.DataFrame(
    {
        "metric": [
            "Max drawdown",
            "Max-drawdown trough date",
            "Prior peak date",
            "Recovery date",
            "Drawdown duration (trading days)",
            "Recovery duration (trading days)",
        ],
        "value": [
            f"{max_dd * 100:.2f}%",
            str(pd.Timestamp(dates[max_dd_idx]).date()),
            str(pd.Timestamp(peak_date).date()),
            str(pd.Timestamp(dates[recovery_idx]).date())
            if recovery_idx is not None
            else "not recovered in sample",
            str(max_dd_idx - peak_idx),
            str(recovery_idx - max_dd_idx) if recovery_idx is not None else "not recovered",
        ],
    }
)
drawdown_summary

# %%
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, subplot_titles=[f"{SYMBOL} growth of $1", "Drawdown"]
)
fig.add_trace(
    go.Scatter(x=dates, y=wealth, mode="lines", name="Wealth", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=peak,
        mode="lines",
        name="Peak",
        line=dict(color=COLORS["neutral"], dash="dash"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=drawdown * 100,
        mode="lines",
        name="Drawdown",
        fill="tozeroy",
        line=dict(color=COLORS["negative"]),
    ),
    row=2,
    col=1,
)
_ = fig

# %% [markdown]
# 下方面板按负百分比绘制回撤，并将零值置于顶部，这是常用约定：序列创出新高时曲线处于零位，发生下跌时曲线向下，因此可直接从坐标轴读取各个谷底的深度。

# %%
fig.update_yaxes(title_text="Wealth ($1 → x)", row=1, col=1)
fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
fig.update_layout(
    title=f"{SYMBOL} wealth curve and drawdown",
    height=600,
    showlegend=True,
)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis: growth of one dollar with its running peak above, and drawdown below plotted as a negative percentage from a zero line at the top. The 2008 trough is by far the deepest and the recovery back to the previous peak takes years.",
)

# %% [markdown]
# 最大回撤是样本中的最差路径损失；从谷底到恢复所需的时间则是配置者和风险管理人员实际承受的操作压力。尾部指标（CVaR）与路径指标（最大回撤）通常会同步变化，但路径指标还会响应损失的*先后顺序*——即使两个分布的 CVaR 相同，其回撤过程也可能截然不同。

# %% [markdown]
# <a id="10-how-much-diversification-removes"></a>
#
# ## 10. 分散化能降低多少风险
#
# 组合尾部风险与单项风险加权估计之间的差距，衡量其经验分散化收益。与 CVaR 不同，VaR 通常不满足次可加性，因此本样本中观察到的正 VaR 分散化收益只是经验结果，而非数学保证。


# %%
def portfolio_tail_risk(
    returns_matrix: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.95,
) -> dict:
    """计算组合的经验 VaR 和 CVaR，并与单项风险的加权估计比较。"""
    portfolio_returns = returns_matrix @ weights
    individual_var = np.array(
        [historical_var(returns_matrix[:, i], confidence) for i in range(returns_matrix.shape[1])]
    )
    individual_cvar = np.array(
        [historical_cvar(returns_matrix[:, i], confidence) for i in range(returns_matrix.shape[1])]
    )
    undiversified_var = float(np.sum(weights * individual_var))
    undiversified_cvar = float(np.sum(weights * individual_cvar))
    diversified_var = float(historical_var(portfolio_returns, confidence))
    diversified_cvar = float(historical_cvar(portfolio_returns, confidence))
    return {
        "portfolio_var": diversified_var,
        "portfolio_cvar": diversified_cvar,
        "undiversified_var": undiversified_var,
        "undiversified_cvar": undiversified_cvar,
        "var_benefit": 1 - diversified_var / undiversified_var,
        "cvar_benefit": 1 - diversified_cvar / undiversified_cvar,
        "portfolio_returns": portfolio_returns,
    }


# %%
asset_returns = returns_wide.select(PORTFOLIO_SYMBOLS).to_numpy()
weights = np.ones(len(PORTFOLIO_SYMBOLS)) / len(PORTFOLIO_SYMBOLS)
port_var_result = portfolio_tail_risk(asset_returns, weights, confidence=0.95)

portfolio_summary = pl.DataFrame(
    {
        "metric": ["VaR", "CVaR"],
        "portfolio_pct": [
            port_var_result["portfolio_var"] * 100,
            port_var_result["portfolio_cvar"] * 100,
        ],
        "weighted_standalone_pct": [
            port_var_result["undiversified_var"] * 100,
            port_var_result["undiversified_cvar"] * 100,
        ],
    }
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=portfolio_summary["metric"],
        y=portfolio_summary["portfolio_pct"],
        name="Equal-weight portfolio",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=portfolio_summary["metric"],
        y=portfolio_summary["weighted_standalone_pct"],
        name="Weighted stand-alone risk",
        marker_color=COLORS["amber"],
    )
)
fig.update_layout(
    title="Portfolio tail risk against the weighted stand-alone sum",
    xaxis_title="Tail measure (95% confidence)",
    yaxis_title="Loss (% of NAV)",
    barmode="group",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Grouped bars comparing the equal-weight portfolio's VaR and CVaR against the weighted sum of the same measures computed for each fund on its own. The portfolio bars are visibly shorter.",
)

# %% tags=["results"]
display(
    Markdown(
        f"The equal-weight portfolio's VaR is {port_var_result['portfolio_var']:.2%}, "
        f"compared with {port_var_result['undiversified_var']:.2%} for the weighted "
        f"stand-alone estimates, an empirical benefit of {port_var_result['var_benefit']:.1%}. "
        f"CVaR falls by {port_var_result['cvar_benefit']:.1%}; unlike VaR, this benefit is "
        "consistent with CVaR's general subadditivity property."
    )
)

# %% [markdown]
# <a id="does-the-benefit-hold-when-it-is-needed"></a>
#
# ### 风险发生时分散化收益是否仍然存在
#
# 如果在实际发生损失的状态下分散化收益消失，那么全样本范围内测得的收益几乎毫无用处——资产类别间的相关性众所周知在危机期高于平稳期。将相同的波动率标签应用于对齐后的 ETF 面板，可按状态拆分分散化收益。每个标签在其分类的收益出现前已经可知，因此组合当时可以据此调整。

# %%
regime_labels = pl.DataFrame({"timestamp": vol_dates, "regime": regimes})
portfolio_by_regime = returns_wide.join(regime_labels, on="timestamp", how="inner")
regime_portfolio_rows = []
for regime in ["Low Vol", "Mid Vol", "High Vol"]:
    regime_matrix = portfolio_by_regime.filter(pl.col("regime") == regime).select(PORTFOLIO_SYMBOLS)
    result = portfolio_tail_risk(regime_matrix.to_numpy(), weights, confidence=0.95)
    regime_portfolio_rows.append(
        {
            "regime": regime,
            "n_days": regime_matrix.height,
            "var_benefit_pct": result["var_benefit"] * 100,
            "cvar_benefit_pct": result["cvar_benefit"] * 100,
        }
    )
regime_portfolio_df = pl.DataFrame(regime_portfolio_rows)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=regime_portfolio_df["regime"],
        y=regime_portfolio_df["var_benefit_pct"],
        name="VaR benefit",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=regime_portfolio_df["regime"],
        y=regime_portfolio_df["cvar_benefit_pct"],
        name="CVaR benefit",
        marker_color=COLORS["copper"],
    )
)
fig.update_layout(
    title="Empirical diversification benefit by volatility state",
    xaxis_title="Point-in-time volatility state",
    yaxis_title="Empirical diversification benefit (%)",
    barmode="group",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Grouped bars of the VaR and CVaR diversification benefit, one pair per volatility state, showing how much of the standalone tail risk the portfolio removes in each.",
)

# %% tags=["results"]
regime_portfolio_lookup = {row["regime"]: row for row in regime_portfolio_df.iter_rows(named=True)}
low_regime_benefit = regime_portfolio_lookup["Low Vol"]["cvar_benefit_pct"]
high_regime_benefit = regime_portfolio_lookup["High Vol"]["cvar_benefit_pct"]
benefit_direction = "contracts" if high_regime_benefit < low_regime_benefit else "expands"
display(
    Markdown(
        f"The empirical CVaR benefit {benefit_direction} from {low_regime_benefit:.1f}% "
        f"in the low-volatility state to {high_regime_benefit:.1f}% in the "
        "high-volatility state. The result is sample-specific; the point-in-time labels "
        "make the comparison one a risk control could have acted on at the time."
    )
)

# %% [markdown]
# <a id="11-scoring-volatility-forecasts"></a>
#
# ## 11. 评估波动率预测
#
# 风险管理依赖准确的波动率预测。我们使用两种互补的损失函数评估预测质量：
#
# $$\text{MSE} = \frac{1}{T}\sum_{t=1}^T (\hat{\sigma}_t^2 - \sigma_t^2)^2$$
#
# $$\text{QLIKE} = \frac{1}{T}\sum_{t=1}^T \left[\log(\hat{\sigma}_t^2) + \frac{\sigma_t^2}{\hat{\sigma}_t^2}\right]$$
#
# QLIKE 的非对称惩罚使其更适用于风险管理：低估波动率（对风险管理有害）会比高估波动率受到更重的惩罚。
# 我们使用日收益平方作为波动率代理值 $\sigma_t^2$。更深入的 GARCH 处理见第9章；此处仅用一个简化的 GARCH(1,1) 拟合进行比较。


# %% [markdown]
# <a id="qlike-loss"></a>
#
# ### QLIKE 损失
#
# QLIKE 对低估波动率的惩罚强于高估波动率。


# %%
def qlike_loss(forecast_var: np.ndarray, proxy_var: np.ndarray) -> float:
    """QLIKE 损失：$\\log(\\hat{\\sigma}^2) + \\sigma^2_{\\text{proxy}} / \\hat{\\sigma}^2$。"""
    mask = (forecast_var > 0) & np.isfinite(forecast_var) & np.isfinite(proxy_var)
    f, p = forecast_var[mask], proxy_var[mask]
    return float(np.mean(np.log(f) + p / f))


# %% [markdown]
# <a id="variance-mse"></a>
#
# ### 方差 MSE
#
# MSE 为比较波动率预测提供对称的基准损失。


# %%
def variance_mse(forecast_var: np.ndarray, proxy_var: np.ndarray) -> float:
    """方差 MSE：$(\\hat{\\sigma}^2 - \\sigma^2_{\\text{proxy}})^2$。"""
    return float(np.mean((forecast_var - proxy_var) ** 2))


# %%
ret_series = pd.Series(returns, index=pd.DatetimeIndex(dates))
proxy_var = ret_series**2

# 对于日期 t，滚动方差和 EWMA 方差只使用截至 t-1 的收益。GARCH 参数
# 仅在评估边界之前的观测值上估计一次；随后固定模型，并随评估期收益到达
# 递归更新条件方差。
rolling_var_21 = ret_series.rolling(ROLLING_VAR_WINDOW).var().shift(1).dropna()
# RiskMetrics EWMA：sigma^2_t = lambda * sigma^2_{t-1} + (1 - lambda) * r^2_{t-1}，即对收益平方进行
# 指数加权平均。pandas 的 .ewm().var() 是另一种估计量——以加权均值为中心计算的
# 去偏加权方差——因此它不是这里 lambda 公式所表示的量。
ewma_var = (ret_series**2).ewm(alpha=1 - EWMA_LAMBDA).mean().shift(1).dropna()
garch_model = arch_model(ret_series * 100, vol="Garch", p=1, q=1, dist="normal")
garch_fit = garch_model.fit(last_obs=FORECAST_EVALUATION_START, disp="off")
garch_forecast = garch_fit.forecast(
    horizon=1,
    start=FORECAST_EVALUATION_START,
    align="target",
    reindex=True,
)
garch_var = (garch_forecast.variance["h.1"] / 10_000).dropna()

common_idx = rolling_var_21.index.intersection(ewma_var.index).intersection(garch_var.index)
common_idx = common_idx[common_idx >= pd.Timestamp(FORECAST_EVALUATION_START)]
proxy_aligned = proxy_var.loc[common_idx].values
rolling_aligned = rolling_var_21.loc[common_idx].values
ewma_aligned = ewma_var.loc[common_idx].values
garch_aligned = garch_var.loc[common_idx].values

forecast_eval_df = pl.DataFrame(
    [
        {
            "method": name,
            "qlike": qlike_loss(fcast, proxy_aligned),
            "mse_x_1e6": variance_mse(fcast, proxy_aligned) * 1e6,
        }
        for name, fcast in [
            ("Rolling 21d", rolling_aligned),
            (f"EWMA λ={EWMA_LAMBDA}", ewma_aligned),
            ("GARCH(1,1)", garch_aligned),
        ]
    ]
).with_columns(pl.exclude("method").round(4))

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["QLIKE", "Variance MSE"])
fig.add_trace(
    go.Scatter(
        x=forecast_eval_df["method"],
        y=forecast_eval_df["qlike"],
        mode="markers+text",
        text=[f"{value:.3f}" for value in forecast_eval_df["qlike"]],
        textposition="top center",
        marker=dict(color=COLORS["blue"], size=12),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=forecast_eval_df["method"],
        y=forecast_eval_df["mse_x_1e6"],
        mode="markers+text",
        text=[f"{value:.3f}" for value in forecast_eval_df["mse_x_1e6"]],
        textposition="top center",
        marker=dict(color=COLORS["copper"], size=12),
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig.update_yaxes(title_text="Average QLIKE (lower is better)", row=1, col=1)
fig.update_yaxes(title_text="MSE (x 1e-6; lower is better)", row=1, col=2)
fig.update_layout(
    title="Volatility forecasts scored by QLIKE and by variance MSE",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Two panels of labelled points comparing three volatility forecasts, by QLIKE on the left and variance MSE on the right. The two loss functions do not order the three methods identically.",
)

# %% tags=["results"]
qlike_winner = forecast_eval_df.sort("qlike").row(0, named=True)
mse_winner = forecast_eval_df.sort("mse_x_1e6").row(0, named=True)
display(
    Markdown(
        f"From {common_idx.min().date()} through {common_idx.max().date()}, "
        f"{qlike_winner['method']} has the lowest QLIKE ({qlike_winner['qlike']:.3f}) and "
        f"{mse_winner['method']} has the lowest variance MSE "
        f"({mse_winner['mse_x_1e6']:.3f} x $10^{{-6}}$). GARCH parameters are estimated "
        "before this interval, while rolling and EWMA forecasts are explicitly lagged. "
        "Squared returns remain a noisy volatility proxy, so small loss gaps should not be "
        "treated as economically decisive."
    )
)

# %% [markdown]
# <a id="12-persist-the-two-artifacts-the-books-figures-read"></a>
#
# ## 12. 持久化书中图表所读取的两个产物
#
# 印刷版书中的两张图由本 notebook 的输出生成，而非 notebook 自带的图表，因此会将对应的两张表写入磁盘。除此之外不会写入其他内容：若某个产物没有明确的读取方，就会多出一项可能悄然过时的内容。

# %%
var_comparison_df = pl.DataFrame(
    {
        "confidence": [f"{round(c * 100)}%" for c in CONFIDENCE_LEVELS] * 4,
        "method": ["historical"] * 3
        + ["parametric"] * 3
        + ["cornish_fisher"] * 3
        + ["monte_carlo"] * 3,
        "var_pct": list(var_df["historical"])
        + list(var_df["parametric"])
        + list(var_df["cornish_fisher"])
        + list(var_df["monte_carlo"]),
    }
)
var_comparison_df.write_parquet(OUTPUT_DIR / "var_method_comparison.parquet")
regime_df.write_parquet(OUTPUT_DIR / "regime_conditional_risk.parquet")
print(
    f"var_method_comparison.parquet   {len(var_comparison_df)} rows -> book figure 19.2\n"
    f"regime_conditional_risk.parquet {len(regime_df)} rows -> book figure 19.3"
)

# %% tags=["results"]
high_low_cvar_ratio = high_vol_stats["cvar"] / low_vol_stats["cvar"]
rolling_cvar_var_ratio = np.mean(rolling_cvar) / np.mean(rolling_var)
display(
    Markdown(
        f"Across {N_DAYS:,} sessions, {best_result['method']} VaR came closest to its exception "
        f"budget, with an exception ratio of {best_result['exception_ratio']:.2f} and Kupiec "
        f"$p={best_result['kupiec_pvalue']:.3f}$. Rolling CVaR averaged "
        f"{rolling_cvar_var_ratio:.2f} times rolling VaR. Conditioning on "
        f"the volatility state raised CVaR by a factor of {high_low_cvar_ratio:.1f} between the "
        f"calmest and most stressed terciles. The equal-weight basket removed "
        f"{port_var_result['cvar_benefit']:.1%} of the weighted stand-alone CVaR. "
        f"{SYMBOL}'s worst drawdown was {max_dd:.1%}, taking "
        f"{recovery_idx - max_dd_idx:,} trading days to recover."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **风险数值本质上是对超限频率的主张，因此应检验它实际出错的频率。** 给定置信水平的 VaR 会预测一个超限率。统计超限次数，将其与该水平所隐含的次数比较，并使用检验判断差异是否超出抽样噪声。未经回测的估计只是一个断言。
#
# 2. **既要报告发生频率，也要报告损失严重程度。** VaR 给出损失分位数；CVaR 衡量给定尾部概率内的平均损失。如果历史样本在 VaR 阈值处有并列观测，只计入填满该尾部所需的权重。两者相差多少取决于尾部形状，这关系到极端情况下风险限额能提供多少保护。
#
# 3. **根据偏度和峰度修正正态分布并非没有代价。** Cornish-Fisher 展开是截断多项式；面对厚尾收益时，它可能以无法改善覆盖率的方式移动分位数。此处其回测表现并不优于普通正态模型。
#
# 4. **应使用早于被分类收益的信息来估计市场状态。** 用于分类某日的波动率数据截至前一日收盘；划分这些波动率的阈值会随时间扩展，而非在全样本上拟合。若状态标签包含前视信息，任何条件风险数值都无法用于其原本要驱动的控制。
#
# 5. **检查分散化收益在真正需要时是否仍然存在。** 长样本平均收益可能主要由占多数的平稳时期主导。按波动率状态拆分，才能回答组合实际面临的问题。
#
# 6. **应选择与决策非对称性相匹配的损失函数。** 平方误差将高估和低估波动率视为同样严重，但风险管理中二者并不等价：低估会使持仓在坏行情到来时过大，因此 QLIKE 会给予更重惩罚。两种损失函数可能对同一组三个预测得出不同排名。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 除波动率状态外，所有估计均为无条件的一日预测。除非收益相互独立，否则不能将一日数值乘以十的平方根来推得十日监管期限；第6节中可见的超限聚集现象并不支持收益独立这一假设。
# - Kupiec 检验只检查超限次数，不检查发生时点。某模型即使次数正确，但若所有超限都集中在一个月，也可能通过检验，却显然存在严重问题。
# - 历史 VaR 无法给出超过窗口内最差观测值的损失，因此在近期市场平静时，恰恰会低估风险。
# - 预测比较使用的波动率代理是日收益平方；它虽然无偏，但噪声极大。因此，两种损失函数之间的小幅差异并不具有决定性。
# - 状态三分位按本样本自身的波动率分布计算，因此这些状态是相对于本时段的波动率分布定义的，而非绝对水平。
# - 分散化结果基于一个样本期内五只 ETF 的等权组合，只描述该组合在这一时期的情况。
#
# **下一步**：[`06_stress_testing`](06_stress_testing.ipynb) 将探讨这些估计应用于未参与拟合的危机时期时会给出什么结果。
