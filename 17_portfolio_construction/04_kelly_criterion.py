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
# <a id="how-much-to-bet-and-why-the-answer-is-unusable-as-given"></a>
#
# # 应投入多少资金，以及为什么公式给出的答案无法直接使用
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 前面的 notebook 讨论应持有哪些资产；本 notebook 讨论账户中有多少资金应该承担风险。这是另一个问题，也有一个明确的答案：使终值财富对数期望最大的资金比例。Kelly 最初针对赔率已知的抛硬币赌博推导了这一比例，之后将其扩展到连续收益和投资组合。
#
# 该推导是精确的，但将其直接应用于市场输入估计值后，得到的答案无法使用。从抛硬币案例一路推导到多资产组合，可以看出问题所在；问题并非公式有误，而是它只优化增长，没有考虑破产风险，也没有借款上限，而且它会直接随预期收益估计值缩放，而这一估计无人能够准确完成。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 推导二元赌博的最优下注比例，并通过模拟展示下注高于或低于该比例时结果分布会如何变化。
# - 将结论扩展到连续收益，并说明所采用的近似及其适用条件。
# - 计算多资产解，解读它隐含的杠杆，并推算在该杠杆下多大的不利变动会使账户资金耗尽。
# - 在滚动窗口上重新计算同一比例，并判断如此不稳定的估计是否可用于实际决策。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第17章第17.4节（定义基线配置器）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_mean_variance_optimization`，了解协方差估计及其不稳定性。
# - 概率基础：期望、方差和乘积的对数。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
"""推导并应用不确定条件下的 Kelly 头寸规模。"""

from collections.abc import Callable

import numpy as np
import plotly.graph_objects as go
import polars as pl
import sympy
from IPython.display import Markdown, display

# 组合分析
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from plotly.subplots import make_subplots
from scipy.optimize import minimize_scalar
from scipy.stats import binom
from sklearn.covariance import LedoitWolf
from sympy import diff, log, pprint, series, solve, symbols

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试注入覆盖值
SEED = 42
RISK_FREE_RATE = 0.02
TRAIN_END = "2019-12-31"
ROLLING_WINDOW_YEARS = 5

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="part-1-kelly-criterion-for-binary-outcomes"></a>
#
# ## 第一部分：二元结果下的 Kelly 准则
#
# Kelly 最初分析结果为二元的博弈（例如抛硬币），假设输赢概率恒定。获胜时返还投入本金，并根据赔率额外支付收益。
#
# **关键变量：**
# - $W_n$：下注 n 次后的财富。
# - $b$：赔率（每单位下注的获胜金额）。
# - $p$：获胜概率。
# - $f$：当前财富中用于承担风险的比例。

# %% [markdown]
# <a id="derivation-of-the-kelly-formula"></a>
#
# ### 推导 Kelly 公式
#
# 经过 $n$ 次试验，其中获胜 $W$ 次，失败 $L = n - W$ 次：
#
# $$W_n = W_0 (1 + bf)^W (1 - f)^L$$
#
# Kelly 准则使期望增长率最大化：
#
# $$g(f) = p \log(1 + bf) + (1-p) \log(1 - f)$$
#
# 对其求导并令导数为零，可得到最优比例：
#
# $$f^* = \frac{bp - (1-p)}{b} = \frac{\text{edge}}{\text{odds}}$$

# %%
# 使用 SymPy 进行符号推导。
f, b, p = symbols("f b p", positive=True, real=True)

# 期望增长率。
growth_rate = p * log(1 + b * f) + (1 - p) * log(1 - f)

print("Growth rate function:")
pprint(growth_rate)

# %%
# 一阶导数（一阶条件）。
first_deriv = diff(growth_rate, f)
print("\nFirst derivative:")
pprint(first_deriv)

# %%
# 求解最优 f。
f_star = solve(first_deriv, f)
print("\nOptimal Kelly fraction:")
pprint(f_star[0])

# 化简形式：f* = (bp + p - 1) / b = (bp - q) / b，其中 q = 1 - p
print("\nSimplified: f* = (edge) / (odds) = (bp - q) / b")

# %%
# 验证二阶条件（最大值处的二阶导数必须为负）。
second_deriv = diff(first_deriv, f)
print("Second derivative:")
pprint(second_deriv)

# 在指定点求值，以验证二阶导数为负。
soc_value = second_deriv.subs([(b, 1), (p, 0.6), (f, 0.2)])
print(f"\nSOC at b=1, p=0.6, f=0.2: {float(soc_value):.4f} (negative = maximum)")

# %% [markdown]
# <a id="kelly-fraction-examples"></a>
#
# ### Kelly 比例示例


# %%
def compute_kelly_fraction(win_prob: float, odds: float = 1.0) -> float:
    """根据给定的获胜概率和赔率计算 Kelly 比例。"""
    edge = odds * win_prob - (1 - win_prob)
    return edge / odds if edge > 0 else 0.0


# %% [markdown]
# 给定下注规模下的期望增长率：长期来看，每次下注的期望复合增长率。


# %%
def compute_growth_rate(win_prob: float, fraction: float, odds: float = 1.0) -> float:
    """根据给定参数计算期望增长率。"""
    if fraction <= 0 or fraction >= 1:
        return -np.inf
    return win_prob * np.log(1 + odds * fraction) + (1 - win_prob) * np.log(1 - fraction)


# 示例计算。
examples = [
    (0.55, 1.0),  # 优势较小，赔率相等
    (0.60, 1.0),  # 优势较大，赔率相等
    (0.55, 2.0),  # 优势较小，赔率为2:1
    (0.70, 0.5),  # 优势较大，但赔率不利
]

pl.DataFrame(
    [
        {
            "win probability": prob,
            "odds won per unit staked": odds,
            "Kelly fraction": compute_kelly_fraction(prob, odds),
            "growth rate per bet": compute_growth_rate(
                prob, compute_kelly_fraction(prob, odds), odds
            ),
        }
        for prob, odds in examples
    ]
)

# %% [markdown]
# <a id="growth-rate-as-function-of-bet-size"></a>
#
# ### 增长率随下注规模的变化

# %%
# 计算不同获胜概率和下注比例下的增长率。
fractions = np.linspace(0.01, 0.99, 100)
probabilities = [0.55, 0.60, 0.65, 0.70, 0.75]

fig = go.Figure()

colors = ml4t_palette(len(probabilities), categorical=True)

for i, prob in enumerate(probabilities):
    kelly = compute_kelly_fraction(prob)
    growth_rates = [compute_growth_rate(prob, f) for f in fractions]

    fig.add_scatter(
        x=fractions,
        y=growth_rates,
        mode="lines",
        name=f"P={prob:.0%}",
        line=dict(color=colors[i % len(colors)], width=2),
    )

    # 标记最优 Kelly 比例。
    optimal_growth = compute_growth_rate(prob, kelly)
    fig.add_scatter(
        x=[kelly],
        y=[optimal_growth],
        mode="markers",
        marker=dict(size=10, color=colors[i % len(colors)], symbol="diamond"),
        showlegend=False,
        hovertemplate=f"Kelly={kelly:.1%}<br>Growth={optimal_growth:.4f}",
    )

# %%
fig.update_layout(
    title="Expected growth rate against bet fraction, by win probability",
    xaxis_title="Bet Fraction (f)",
    yaxis_title="Expected Growth Rate",
    xaxis_tickformat=".0%",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
show_plotly_with_alt(
    fig,
    "Five curves of expected growth rate against bet fraction, one per win probability, each rising to an interior peak marked with a diamond and then falling away steeply towards a bet fraction of one.",
)

# %% [markdown]
# <a id="simulating-wealth-paths"></a>
#
# ### 模拟财富路径


# %%
def simulate_wealth_paths(
    outcomes: np.ndarray,
    fraction: float,
    odds: float = 1.0,
    initial_wealth: float = 100.0,
) -> np.ndarray:
    """模拟采用 Kelly 下注的财富路径。"""
    # 计算增长因子。
    growth_factors = np.where(
        outcomes,
        1 + odds * fraction,  # 获胜
        1 - fraction,  # 失败
    )

    # 累计财富。
    wealth = initial_wealth * np.cumprod(growth_factors, axis=0)
    return wealth


# %% [markdown]
# 下方每个面板都使用同一组抛硬币结果序列，因此面板间只有下注规模不同，比较是成对的，而不是比较两组不同抽样结果。图中展示的是模拟路径的分布：中位数路径、包含中间一半结果的区间，以及包含中间九成结果的区间。


# %%
def add_percentile_bands(
    fig: go.Figure, trials: np.ndarray, wealth_pcts: np.ndarray, col_idx: int, showlegend: bool
) -> None:
    """添加第5至第95百分位和第25至第75百分位区间，并绘制中位数路径。"""
    bands = [
        (4, None),
        (0, "rgba(10, 22, 40, 0.2)"),
        (3, None),
        (1, "rgba(10, 22, 40, 0.4)"),
    ]
    for idx, fillcolor in bands:
        fig.add_scatter(
            x=trials,
            y=wealth_pcts[idx],
            mode="lines",
            line=dict(width=0),
            fill="tonexty" if fillcolor else None,
            fillcolor=fillcolor,
            showlegend=False,
            row=1,
            col=col_idx,
        )
    fig.add_scatter(
        x=trials,
        y=wealth_pcts[2],
        mode="lines",
        line=dict(color=COLORS["blue"], width=2),
        name="Median",
        showlegend=showlegend,
        row=1,
        col=col_idx,
    )


# %%
# 模拟不同 Kelly 倍数下的路径。
n_trials = 1000  # 每条路径的下注次数
n_simulations = 500  # 独立路径数，百分位区间根据这些路径计算
win_prob = 0.55
odds = 1.0
INITIAL_WEALTH = 100.0
kelly = compute_kelly_fraction(win_prob, odds)
kelly_multiples = [0.25, 0.5, 1.0, 1.5, 2.0]
common_outcomes = np.random.default_rng(SEED).random((n_trials, n_simulations)) < win_prob

print(f"{n_simulations:,} independent paths of {n_trials:,} bets each, one shared outcome draw.")

fig = make_subplots(
    rows=1,
    cols=len(kelly_multiples),
    subplot_titles=[f"{mult:.0%} Kelly" for mult in kelly_multiples],
    shared_yaxes=True,
)

for i, mult in enumerate(kelly_multiples):
    fraction = kelly * mult
    wealth = simulate_wealth_paths(common_outcomes, fraction, odds, INITIAL_WEALTH)
    wealth_pcts = np.percentile(wealth, [5, 25, 50, 75, 95], axis=1)
    add_percentile_bands(fig, np.arange(n_trials), wealth_pcts, col_idx=i + 1, showlegend=(i == 0))

# %%
fig.update_xaxes(title_text="Trial")
fig.update_yaxes(type="log", title_text="Wealth")
fig.update_layout(
    title="Simulated wealth at five multiples of the Kelly fraction",
    height=400,
    showlegend=True,
)
show_plotly_with_alt(
    fig,
    "Five panels of simulated wealth on a logarithmic axis against trial number, at a quarter, a half, one, one and a half, and twice the Kelly fraction, the median path rising and the shaded percentile bands widening as the multiple grows.",
)

print(f"Kelly fraction at a win probability of {win_prob:.0%} and even odds: {kelly:.1%}")
print(f"Terminal wealth after {n_trials:,} bets, from {INITIAL_WEALTH:,.0f} of capital:")

terminal_rows = []
for mult in kelly_multiples:
    terminal = simulate_wealth_paths(common_outcomes, kelly * mult, odds, INITIAL_WEALTH)[-1]
    p05, p50, p95 = np.percentile(terminal, [5, 50, 95])
    terminal_rows.append(
        {
            "multiple of Kelly": f"{mult:.0%}",
            "5th percentile": p05,
            "median": p50,
            "95th percentile": p95,
        }
    )
pl.DataFrame(terminal_rows)

# %% [markdown]
# <a id="distribution-of-terminal-wealth"></a>
#
# ### 终值财富分布


# %%
def terminal_wealth_distribution(
    n_trials: int,
    win_prob: float,
    fraction: float,
    odds: float = 1.0,
    initial_wealth: float = 100.0,
) -> pl.DataFrame:
    """计算终值财富的理论分布。"""
    rv = binom(n=n_trials, p=win_prob)

    results = []
    for n_wins in range(n_trials + 1):
        n_losses = n_trials - n_wins
        log_wealth = (
            np.log(initial_wealth)
            + n_wins * np.log(1 + odds * fraction)
            + n_losses * np.log(1 - fraction)
        )
        prob = rv.pmf(n_wins)
        results.append(
            {
                "n_wins": n_wins,
                "log_wealth": log_wealth,
                "wealth": np.exp(log_wealth),
                "probability": prob,
            }
        )

    return pl.DataFrame(results)


# %%
# 比较终值财富分布。
n_trials = 100
win_prob = 0.55
kelly = compute_kelly_fraction(win_prob)

fig = go.Figure()

for mult in [0.5, 1.0, 1.5, 2.0]:
    dist = terminal_wealth_distribution(n_trials, win_prob, kelly * mult)

    # 计算对数财富的期望值。
    expected_log_wealth = (dist["log_wealth"] * dist["probability"]).sum()

    fig.add_scatter(
        x=dist["log_wealth"].to_list(),
        y=dist["probability"].to_list(),
        mode="lines",
        name=f"{mult:.0%} Kelly (E[log W]={expected_log_wealth:.1f})",
        line=dict(width=2),
    )

fig.update_layout(
    title="Terminal log-wealth distribution, by multiple of the Kelly fraction",
    xaxis_title="Log(Wealth)",
    yaxis_title="Probability",
    height=450,
)
show_plotly_with_alt(
    fig,
    "Four terminal log-wealth distributions after a hundred bets, at a half, one, one and a half and twice Kelly, the full-Kelly curve centred highest and the larger multiples spread wider and further left.",
)

# %% [markdown]
# <a id="part-2-kelly-for-continuous-returns-single-asset"></a>
#
# ## 第二部分：连续收益下的 Kelly（单资产）
#
# 对于连续收益分布，我们对 $\log(1+x)$ 进行泰勒展开：
#
# $$\log(1+x) \approx x - \frac{x^2}{2} + \frac{x^3}{3} - ...$$
#
# 当收益较小时，最优 Kelly 比例为：
#
# $$f^* \approx \frac{\mu - r_f}{\sigma^2}$$
#
# 其中，$\mu$ 是预期收益，$r_f$ 是无风险利率，$\sigma^2$ 是方差。

# %% [markdown]
# <a id="taylor-expansion-visualization"></a>
#
# ### 泰勒展开的可视化


# %%
def taylor_polynomial(n_terms: int) -> Callable:
    """返回 log(1+x) 的泰勒多项式近似。"""
    x = symbols("x")
    expansion = series(log(1 + x), x, x0=0, n=n_terms).removeO()
    return sympy.lambdify(x, expansion, "numpy")


# %%
# 比较泰勒近似。
x_vals = np.linspace(-0.5, 1.0, 200)
true_log = np.log(1 + x_vals)

fig = go.Figure()

fig.add_scatter(
    x=x_vals,
    y=true_log,
    mode="lines",
    name="log(1+x)",
    line=dict(width=3, color=COLORS["blue"]),
)

colors = ml4t_palette(4, categorical=True)
for i, n in enumerate([2, 3, 4, 5]):
    taylor = taylor_polynomial(n)
    approx = taylor(x_vals)
    fig.add_scatter(
        x=x_vals,
        y=approx,
        mode="lines",
        name=f"Taylor (n={n})",
        line=dict(width=2, dash="dash", color=colors[i]),
    )

fig.update_layout(
    title="log(1+x) and its Taylor polynomials of order two to five",
    xaxis_title="x",
    yaxis_title="y",
    yaxis_range=[-2, 1.5],
    height=450,
)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"])
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    "The logarithm of one plus x against x, with four Taylor polynomials of increasing order overlaid, each tracking the curve near zero and departing from it further out.",
)

# %% [markdown]
# <a id="kelly-fraction-for-market-returns"></a>
#
# ### 市场收益对应的 Kelly 比例


# %%
def kelly_fraction_continuous(
    mean_return: float, std_return: float, risk_free: float = 0.0
) -> float:
    """根据对数财富的二阶展开计算 Kelly 比例。"""
    excess_return = mean_return - risk_free
    return excess_return / (std_return**2)


# %% [markdown]
# 在已实现收益序列上计算并最大化增长率，而非基于假设分布，因此此版本不涉及正态近似。


# %%
def empirical_growth_rate(returns: np.ndarray, fraction: float, risk_free: float = 0.0) -> float:
    """根据观测到的日收益计算年化平均对数增长率。"""
    daily_risk_free = (1 + risk_free) ** (1 / 252) - 1
    wealth_multiples = 1 + daily_risk_free + fraction * (returns - daily_risk_free)
    if np.any(wealth_multiples <= 0):
        return -np.inf
    return float(np.log(wealth_multiples).mean() * 252)


# %% [markdown]
# 若某个下注比例会使历史上的某次收益对应的财富变为负值，则对数无定义，因此搜索上界由样本中的最差收益决定。


# %%
def optimal_kelly_empirical(returns: np.ndarray, risk_free: float = 0.0) -> tuple[float, float]:
    """在所有观测收益下保持财富为正的前提下优化增长率。"""
    daily_risk_free = (1 + risk_free) ** (1 / 252) - 1
    excess_returns = returns - daily_risk_free
    worst_excess_return = float(excess_returns.min())
    if worst_excess_return >= 0:
        raise ValueError("Observed returns do not establish a finite leverage boundary")
    max_observed_safe = (1 + daily_risk_free) / -worst_excess_return
    result = minimize_scalar(
        lambda fraction: -empirical_growth_rate(returns, fraction, risk_free),
        bounds=(0.0, max_observed_safe * (1 - 1e-9)),
        method="bounded",
    )
    return float(result.x), max_observed_safe


# %%
# 从规范数据中加载 SPY，作为标普500的代理。
etf_data = load_etfs()
spy_data = etf_data.filter(pl.col("symbol") == "SPY").sort("timestamp")
sp500_returns = spy_data.select(
    "timestamp",
    pl.col("close").pct_change().alias("return"),
).drop_nulls()

# 计算年度统计量。
annual_ret = float(sp500_returns["return"].mean() * 252)
annual_vol = float(sp500_returns["return"].std() * np.sqrt(252))

print(
    f"SPY statistics ({sp500_returns['timestamp'].min().year}-"
    f"{sp500_returns['timestamp'].max().year}):"
)
print(f"  Annual Return: {annual_ret:.2%}")
print(f"  Annual Volatility: {annual_vol:.2%}")
print(f"  Sharpe Ratio: {(annual_ret - RISK_FREE_RATE) / annual_vol:.2f}")

# 两种估计都使用相同的年化无风险利率，因此解析泰勒近似和数值优化器是在相同口径下比较。
kelly_approx = kelly_fraction_continuous(annual_ret, annual_vol, RISK_FREE_RATE)
kelly_empirical, max_observed_safe = optimal_kelly_empirical(
    sp500_returns["return"].to_numpy(), RISK_FREE_RATE
)

print("\nKelly Fractions:")
print(f"  Analytical (Taylor approx): {kelly_approx:.1%}")
print(f"  Empirical log-growth optimum: {kelly_empirical:.1%}")
print(f"  Observed-return leverage boundary: {max_observed_safe:.1%}")

# %% [markdown]
# 经验优化器确保每个观测到的 SPY 收益下财富都为正。这是一个明确的历史样本约束，并不能保证未来不会出现更差的收益。

# %% [markdown]
# <a id="rolling-kelly-fraction"></a>
#
# ### 滚动 Kelly 比例
#
# 上面的比例是根据完整历史计算出的单个数值。在移动窗口内重新计算，可以回答头寸配置者真正面对的问题：在每个时点采用该公式，会得到怎样的建议？
#
# 窗口长度需要权衡。Kelly 用预期收益除以方差，而预期收益这一项的估计误差很大——它的标准误差随窗口长度的平方根缩小，因此短窗口下计算出的比例会随噪声大幅波动。五年足以避免估计值被单一年份的收益主导，同时又不至于过长而将序列波动平滑掉，因此能让不稳定性显现出来。缩短窗口会扩大下方的波动范围；延长窗口虽会使曲线变平，却不会让估计更可用于决策。

# %%
rolling_window = int(ROLLING_WINDOW_YEARS * 252)
# 对 N 个收益使用长度为 W 的窗口，会得到 N - W + 1 个估计值。下方图表要展示比例变动幅度，因此需要足够多的估计值；最低要求是一整年的数量。
rolling_estimates = sp500_returns.height - rolling_window + 1
if rolling_estimates < 252:
    raise ValueError(
        f"A {ROLLING_WINDOW_YEARS}-year window over {sp500_returns.height:,} returns leaves "
        f"{rolling_estimates} rolling estimates, fewer than the 252 this chart needs to show "
        "how the fraction moves. Shorten the window or extend the history."
    )

# 滚动均值和标准差。
rolling_stats = sp500_returns.with_columns(
    [
        pl.col("return").rolling_mean(window_size=rolling_window).alias("rolling_mean"),
        pl.col("return").rolling_std(window_size=rolling_window).alias("rolling_std"),
    ]
).drop_nulls()

# 计算 Kelly 比例。
rolling_stats = rolling_stats.with_columns(
    [
        (
            (pl.col("rolling_mean") * 252 - RISK_FREE_RATE) / (pl.col("rolling_std") ** 2 * 252)
        ).alias("kelly"),
    ]
)

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=[
        f"Annualized return and volatility over a {ROLLING_WINDOW_YEARS}-year window",
        "Kelly fraction those two moments imply",
    ],
)

# 滚动收益和波动率。
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=(rolling_stats["rolling_mean"] * 252).to_list(),
    name="Annual Return",
    line=dict(color=COLORS["blue"]),
    row=1,
    col=1,
)
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=(rolling_stats["rolling_std"] * np.sqrt(252)).to_list(),
    name="Annual Volatility",
    line=dict(color=COLORS["amber"]),
    row=1,
    col=1,
)

# Kelly 比例。
kelly_values = rolling_stats["kelly"].to_list()
fig.add_scatter(
    x=rolling_stats["timestamp"].to_list(),
    y=kelly_values,
    name="Kelly Fraction",
    line=dict(color=COLORS["copper"]),
    row=2,
    col=1,
)
_ = fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

# %%
fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_yaxes(title_text="Annualized value", tickformat=".0%", row=1, col=1)
fig.update_yaxes(title_text="Kelly fraction", tickformat=".0%", row=2, col=1)
fig.update_layout(
    height=600,
    title="Rolling annualized return and volatility, and the Kelly fraction they imply",
)
show_plotly_with_alt(
    fig,
    "Two stacked panels against date: rolling annualized return and volatility on top, and the Kelly fraction they imply below, which swings across a very wide range with a reference line at one.",
)

print("\nKelly Fraction Statistics:")
print(f"  Mean: {np.mean(kelly_values):.1%}")
print(f"  Std:  {np.std(kelly_values):.1%}")
print(f"  Min:  {np.min(kelly_values):.1%}")
print(f"  Max:  {np.max(kelly_values):.1%}")

# %% [markdown]
# <a id="part-3-kelly-for-multiple-assets"></a>
#
# ## 第三部分：多资产 Kelly
#
# 对于由 $n$ 项资产构成的组合，最优 Kelly 配置为：
#
# $$\mathbf{f}^* = \Sigma^{-1} \boldsymbol{\mu}$$
#
# 其中，$\Sigma^{-1}$ 是**精度矩阵**（协方差矩阵的逆），$\boldsymbol{\mu}$ 是预期超额收益向量。
#
# 在假设一致时，该向量的方向与最大 Sharpe 组合相同，区别在于向量的长度如何处理。均值-方差解会重新缩放权重，使其总和为1；这样会舍弃向量长度，只保留资产配置比例。Kelly 则保留长度：向量的模长*就是*杠杆，而公式中没有任何因素对其设限。

# %% [markdown]
# <a id="load-multi-asset-data"></a>
#
# ### 加载多资产数据

# %%
# 从规范数据集中加载一组 ETF 数据。
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"]
START_DATE = "2010-01-01"
END_DATE = "2024-12-01"

# 从规范 ETF 数据加载。
multi_etf = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_datetime())
)
prices = (
    multi_etf.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
assets = [column for column in prices.columns if column != "timestamp"]
returns = prices.select(
    "timestamp",
    *[pl.col(symbol).pct_change().alias(symbol) for symbol in assets],
).drop_nulls()
train_returns = returns.filter(pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime())
test_returns = returns.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_datetime())

# %%
if train_returns.is_empty() or test_returns.is_empty():
    raise ValueError("Both train and test windows must contain returns")
if train_returns["timestamp"].max() >= test_returns["timestamp"].min():
    raise ValueError("Train and test windows overlap")

print(
    f"Training: {train_returns['timestamp'].min()} to "
    f"{train_returns['timestamp'].max()} ({train_returns.height:,} returns)"
)
print(
    f"Test: {test_returns['timestamp'].min()} to "
    f"{test_returns['timestamp'].max()} ({test_returns.height:,} returns)"
)

# %%
print(f"Assets with complete history: {len(assets)}")

# %% [markdown]
# 这组固定的八只 ETF 使用当前版本的历史数据，用于演示配置机制；它并非基于历史时点且消除幸存者偏差的投资范围研究。

# %%
# 计算统计量。
train_matrix = train_returns.select(assets).to_numpy()
annual_total_returns = train_matrix.mean(axis=0) * 252
annual_excess_returns = annual_total_returns - RISK_FREE_RATE
annual_cov = np.cov(train_matrix, rowvar=False, ddof=1) * 252

training_moments = pl.DataFrame(
    {
        "symbol": assets,
        "annual_return": annual_total_returns,
        "annual_excess_return": annual_excess_returns,
    }
)
print(f"Training covariance condition number: {np.linalg.cond(annual_cov):.1f}")
training_moments

# %% [markdown]
# <a id="kelly-portfolio-allocation"></a>
#
# ### Kelly 组合配置

# %%
# Kelly 配置。
kelly_allocation = np.linalg.solve(annual_cov, annual_excess_returns)

print(f"Raw Kelly gross leverage: {np.abs(kelly_allocation).sum():.1%}")
print(f"Raw Kelly net exposure: {kelly_allocation.sum():.1%}")

# %%
fig = go.Figure()

fig.add_bar(
    x=assets,
    y=kelly_allocation,
    name="Kelly (Raw)",
    marker_color=COLORS["blue"],
)

# 添加等权参考线。
fig.add_hline(
    y=1 / len(assets),
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Equal Weight: {1 / len(assets):.1%}",
    annotation_position="top left",
)

fig.update_layout(
    title="Raw Kelly allocation per ETF against the equal-weight reference",
    xaxis_title="Asset",
    yaxis_title="Allocation (Can Exceed 100%)",
    yaxis_tickformat=".0%",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Bars of the raw Kelly allocation per ETF, several of them far above the equal-weight reference line and some below zero.",
)

# %% [markdown]
# <a id="fractional-kelly-for-risk-management"></a>
#
# ### 用于风险管理的分数 Kelly
#
# 实践中完整 Kelly 往往过于激进，原因包括：
# - $\mu$ 和 $\Sigma$ 的估计误差。
# - 收益分布非正态（厚尾）。
# - 借款约束。
#
# 实践中常用**半 Kelly**（$f^*/2$），以牺牲一部分增长换取稳定性。

# %% [markdown]
# 下方的分数权重是对原始 Kelly 解按比例缩放，之后不再归一化；因此每个倍数确实对应不同杠杆，而非对同一组合重新缩放。等权组合的总敞口恰好为1，表中所有数值都应以此为参照。

# %%
kelly_multiples = [0.25, 0.5, 1.0]
test_matrix = test_returns.select(assets).to_numpy()

portfolio_returns = {}
portfolio_gross = {}
for mult in kelly_multiples:
    weights = kelly_allocation * mult
    gross = float(np.abs(weights).sum())

    pf_returns = test_matrix @ weights
    portfolio_returns[f"{mult:.0%} Kelly"] = pf_returns
    portfolio_gross[f"{mult:.0%} Kelly"] = gross

# 添加等权组合用于比较（按构造其总敞口为1）。
equal_weights = np.full(len(assets), 1 / len(assets))
portfolio_returns["Equal Weight"] = test_matrix @ equal_weights
portfolio_gross["Equal Weight"] = float(np.abs(equal_weights).sum())

# %% [markdown]
# **总敞口**是各头寸绝对规模之和：若组合做多规模为账户的3倍、做空规模为2倍，则处于风险中的资金规模是账户的5倍，净敞口为做多1倍——其总敞口与做多2.5倍、同时做空2.5倍的组合一样，而后者的净敞口为零。总敞口倒数对应的是使账户耗尽的市场变动幅度；这是一个最坏情形，而非单一市场走势——它要求同一天内所有多头都按该比例下跌，所有空头都按该比例上涨。净敞口远小于总敞口，因此市场整体下跌同样幅度并不会耗尽账户。该数值说明，在高杠杆下，最坏情形可能在一个普通交易时段内发生。

# %%
pl.DataFrame(
    [
        {
            "allocation": name,
            "gross exposure (x account)": gross,
            "adverse move against every leg that empties the account": 1.0 / gross,
        }
        for name, gross in portfolio_gross.items()
    ]
)

# %% [markdown]
# <a id="what-each-kelly-multiple-did-on-the-test-window"></a>
#
# ### 不同 Kelly 倍数在测试窗口中的表现

# %%
dates = test_returns["timestamp"]
comparison_metrics = []

for name, pf_ret in portfolio_returns.items():
    # 这是累计财富路径所达到的最低点，而非单期最差值：本节会据此解读增长曲线，因为图表描述的是路径。
    minimum_wealth_multiple = float(np.min(np.cumprod(1 + pf_ret)))
    if minimum_wealth_multiple <= 0:
        raise ValueError(f"{name} reaches nonpositive wealth in the test window")
    pa = PortfolioAnalysis(
        returns=pl.Series("returns", pf_ret),
        dates=dates,
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )

    metrics = pa.compute_summary_stats()
    comparison_metrics.append(
        {
            "strategy": name,
            "annual_return": metrics.annual_return,
            "annual_vol": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "max_dd": metrics.max_drawdown,
            "gross_exposure": portfolio_gross[name],
            "min_wealth_multiple": minimum_wealth_multiple,
        }
    )

metrics_df = pl.DataFrame(comparison_metrics).sort("gross_exposure", descending=True)
metrics_df

# %% [markdown]
# 各行按总敞口排序，而非按 Sharpe 比率排序；若按 Sharpe 排序，几乎让账户亏空的配置会排在最前面。这并非排序算法的问题：Sharpe 比率用平均日收益除以日标准差，这两个量都无法体现其对应的财富路径曾跌至接近零、投资者根本无法继续持有。解读 Sharpe 时，应同时查看 `min_wealth_multiple` 列，即复合财富路径曾达到的最低点。
#
# 在这些观测值下，所有路径的财富都严格大于零，因此对数和回撤均有定义。这是关于算术结果的陈述，不代表账户能够存续，也不能说明窗口内未出现过更差的收益。

# %%
# 比较累计收益。
fig = go.Figure()

strategy_colors = dict(
    zip(
        portfolio_returns,
        ml4t_palette(len(portfolio_returns), categorical=True),
        strict=True,
    )
)

for name, pf_ret in portfolio_returns.items():
    cum_ret = (1 + pf_ret).cumprod()
    fig.add_scatter(
        x=dates,
        y=cum_ret,
        mode="lines",
        name=name,
        line=dict(color=strategy_colors[name], width=2),
    )

fig.update_layout(
    title="Growth of one dollar on the test window, by allocation",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on the test window at a quarter, a half and one times Kelly, and at equal weight, the leveraged paths swinging across orders of magnitude while equal weight stays near one.",
)

# %%
fig = go.Figure()
for row in metrics_df.iter_rows(named=True):
    fig.add_scatter(
        x=[row["annual_vol"]],
        y=[row["annual_return"]],
        mode="markers+text",
        name=row["strategy"],
        text=[row["strategy"]],
        textposition="middle right" if row["strategy"] == "Equal Weight" else "top center",
        marker=dict(
            size=max(10, abs(row["sharpe"]) * 15),
            color=strategy_colors[row["strategy"]],
        ),
    )
fig.update_layout(
    title="Annualized return against annualized volatility, by allocation",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=450,
)
show_plotly_with_alt(
    fig,
    "Scatter of the four allocations, annualized volatility against annualized return, marker size scaled by absolute Sharpe ratio, the full-Kelly point far out on the volatility axis and below zero on the return axis.",
)

# %% [markdown]
# <a id="part-4-what-the-derivation-assumed"></a>
#
# ## 第四部分：推导所依赖的假设
#
# 本 notebook 中有两类结果，只有第一类是精确的。二元下注的 $f^* = (bp - q)/b$ 是该赌博下最大化预期对数财富的精确解。用于资产的均值除以方差形式则不是精确解：它是将 $\log(1 + x)$ 展开并保留到平方项后得到的，因此属于近似，其准确性取决于代入对数函数的杠杆化收益有多大，而非收益是否接近正态分布。每项结果还依赖市场无法保证的条件。依次列出这些条件，可以区分哪些结论经得住真实数据检验，哪些则经不住。
#
# **赔率已知。** 在二元赌博中，$p$ 和 $b$ 是已知的。对市场资产而言，两者都需要估计；解会除以估计方差，并随估计均值缩放；上方的滚动分析展示了单一标的上的估计值会有多大变化。
#
# **下注会重复多次，且每次下注金额是当前财富的一定比例。** Kelly 是一种长期增长论证：它只说明无限重复时的结果，并未说明对特定投资者而言需要多长时间。下注金额按*当前*财富比例确定，因此在抛硬币场景中不会破产，因为正数的一定比例仍为正。一旦杠杆超过1，这一性质就不再成立，因为头寸规模大于账户资金时，亏损可能超过账户总额。
#
# **杠杆化收益足够小，使二阶展开仍然成立。** 均值除以方差的形式舍弃了平方项之后的所有项；被舍弃项的影响会随着代入对数函数的收益幅度增大，而杠杆恰好会放大该幅度。收益接近正态也不能解决问题：厚尾会加剧被舍弃项的影响，但即使分布表现良好，只要头寸足够大，近似也会失效。
#
# **借款免费且不受限。** 目标函数中没有资金利率，没有总敞口上限，也没有强制平仓规则。第3部分会计算在本样本中，这一假设会带来怎样的结果。

# %%
# 示例：使用收缩估计以获得更稳定的 Kelly 配置。
lw = LedoitWolf()
lw.fit(train_matrix)
shrunk_cov = lw.covariance_ * 252

kelly_shrunk = np.linalg.solve(shrunk_cov, annual_excess_returns)

print(f"Total leverage (raw):    {np.abs(kelly_allocation).sum():.1%}")
print(f"Total leverage (shrunk): {np.abs(kelly_shrunk).sum():.1%}")

comparison = pl.DataFrame(
    {
        "symbol": assets,
        "kelly_raw": kelly_allocation,
        "kelly_shrunk": kelly_shrunk,
        "difference": kelly_allocation - kelly_shrunk,
    }
).with_columns(pl.col(pl.Float64).round(3))
comparison

# %% [markdown]
# <a id="what-the-test-window-actually-says"></a>
#
# ## 测试窗口实际说明什么

# %% [markdown]
# 下方段落中的每个数值都是从上表动态读取的，而非手动输入，因此会随本次运行变化，不会描述早先的运行结果。

# %%
rows = {row["strategy"]: row for row in metrics_df.iter_rows(named=True)}
full, half, quarter = rows["100% Kelly"], rows["50% Kelly"], rows["25% Kelly"]
ruin_move_full = 1.0 / full["gross_exposure"]

display(
    Markdown(
        "The lowest point of the full-Kelly wealth path is what decides how to read the growth "
        f"chart above. At its worst the path is down to {full['min_wealth_multiple']:.1e} times "
        f"the capital it started with, while carrying {full['gross_exposure']:.0f} times that "
        "capital in gross positions - which is the same thing the `max_dd` column says when it "
        f"reads {full['max_dd']:.3f}. The chart's vertical axis is logarithmic, so a fall of that "
        "size still looks like a line on the page; the number is what says the account is gone. "
        "No broker holds a position through it, and the arithmetic above says why: at that gross "
        f"exposure it takes {ruin_move_full:.2%} against every leg at once - every long down that "
        "much and every short up that much - to empty the account. That is a worst case rather "
        "than a market move, since net exposure is a fraction of gross and a uniform decline does "
        f"not do it; what matters is that {full['gross_exposure']:.0f} times leverage puts the "
        "worst case inside a single ordinary session.\n\n"
        f"Halving the fraction does not rescue it: half Kelly bottoms at "
        f"{half['min_wealth_multiple']:.2f} times its starting capital, with a drawdown of "
        f"{abs(half['max_dd']):.1%}, and only at a quarter does the worst point stay above "
        f"{quarter['min_wealth_multiple']:.2f} times. What separates them is not the sign of the "
        "estimates but how much leverage is taken on the strength of them.\n\n"
        "So the curves are not a track record. They are what the formula's answer would have "
        "produced given borrowing that is unlimited, free of interest and never called, and the "
        "value of computing them is precisely that the assumption is visible in the leverage "
        "number rather than hidden."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **Kelly 回答的是增长问题，而非存续问题。** 最大化终值财富对数的期望是一个有依据的目标，但它不描述财富路径，因此即使在达到更高期望之前会经历接近全部亏损的过程，解也仍然可能认为可以接受。
# 2. **公式没有预算概念。** 用协方差矩阵除预期收益会得到一个数值，而公式没有根据可用资金对其设限。实践中使用该公式，意味着还要加上杠杆约束；这一约束至少与公式本身同样重要。
# 3. **分数 Kelly 是上限控制，不是根本解决方案。** 按比例缩放解也会按比例缩放杠杆，因此无法实施的组合即使缩至四分之一，仍有四分之一无法实施。采用分数的原因是输入均为估计值，解会随估计误差缩放；但这还不够，因为无界数值的一个分数仍然无界。
# 4. **单资产滚动估计如实揭示了输入问题。** 在同一标的的滚动五年窗口上应用同一公式，结果在很大范围内波动，任何头寸配置者都难以据此采取行动。这种不稳定性来自估计值，而非市场。
# 5. **检查财富路径，而不只是收益序列。** 杠杆化收益序列可能产生一个看似体面的年化数字，但财富倍数却曾跌到足以让账户终止的水平。只需一行代码计算最低财富倍数，就能看出这一区别。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 全文假设借款免费、不受限且不会被追加保证金。加入资金利率、杠杆上限或强制平仓规则，都会改变第3部分的所有结果。
# - 输入只在训练窗口估计一次，随后冻结。滚动重新估计会持续改变头寸规模；滚动 Kelly 部分展示了变化幅度。
# - 均值除以方差的形式只保留对数展开到平方项。只有代入对数的杠杆化收益较小时该近似才准确；而杠杆会放大收益，因此在杠杆最大、最需要使用该近似时，其准确性反而最差。
# - 投资范围仅包含少量目前仍存在的基金。
#
# **下一步：** [`05_factor_allocation_evidence`](05_factor_allocation_evidence.ipynb) 将检验资产特征是否能够解释后续收益。第17.4节介绍基线配置方法中的 Kelly 头寸规模。
