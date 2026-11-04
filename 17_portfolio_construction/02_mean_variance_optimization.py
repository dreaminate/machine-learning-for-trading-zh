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
# <a id="mean-variance-optimization-and-why-its-answer-is-so-unstable"></a>
#
# # 均值-方差优化及其结果为何如此不稳定
#
# **运行环境**：从仓库根目录执行 `uv run`
#
# <a id="purpose"></a>
#
# ## 目的
# Markowitz 的结论是：对于任意风险水平，都存在一个预期收益最高的组合，并且可以根据各资产的预期收益及其协方差求出该组合。这个解是精确的，数学本身没有争议。真正有争议的是，这两个输入能否估计得足够准确，从而让结果具有实际意义。
#
# 本 notebook 从头构建整套方法——可行域、有效前沿、最大 Sharpe 和最小方差解——然后进行决定这些方法是否有用的检验：用一个时期估计输入，冻结所得权重，再应用到后续时期。同时还运行三种完全不需要预期收益估计的启发式方法；这才是有意义的比较。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在仅做多且满仓的约束下，分别求出风险调整后收益最高和风险最低的组合。
# - 绘制可实现的风险收益组合集合及其边界曲线。
# - 衡量协方差矩阵对输入微小变化的敏感度，并将该数值视为优化器输出的警示，而非矩阵本身的问题。
# - 在一个窗口中估计所有输入、冻结权重，再在后续窗口中评分，并与估计量更少的基线进行比较。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第17章第17.5节（均值-方差优化与 Markowitz 魔咒）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 规范数据集中的 ETF 日价格。

# %% [markdown]
# <a id="the-mean-variance-framework"></a>
#
# ## 均值方差框架
#
# **现代投资组合理论**求解在给定预期收益下使波动率最小的权重，等价地，也是在给定波动率下使预期收益最大的权重。它需要三项输入：每项资产的预期收益、各资产的波动率，以及每对资产之间的协方差。
#
# 分散化之所以有效，是因为组合收益的方差取决于资产间协方差；纳入相关性低于完全相关的资产，可以将组合方差降至资产方差加权平均值以下。给定组合权重向量 $\omega$ 和协方差矩阵 $\Sigma$，组合方差 $\sigma_{\text{PF}}^2$ 为：
#
# $$\sigma_{\text{PF}}^2=\omega^T\Sigma\omega$$
#
# Markowitz 证明，在目标风险约束下最大化组合预期收益，与在目标预期收益水平 $\mu_{PF}$ 约束下最小化组合风险，是一对等价的对偶问题：
#
# $$
# \begin{align}
# \min_\omega & \quad\quad\sigma^2_{\text{PF}}= \omega^T\Sigma\omega\\
# \text{s.t.} &\quad\quad \mu_{\text{PF}}= \omega^T\mu\\
# &\quad\quad \mathbf{1}^\top \omega =1
# \end{align}
# $$
#
# 我们使用 `scipy.optimize.minimize`，根据资产收益、标准差和协方差矩阵的历史估计值计算有效前沿。

# %%
"""根据历史收益构建有效前沿，并测试据此估计的组合。"""

import contextlib
import io

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from ml4t.backtest import (
    BacktestConfig,
    CommissionType,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.config import SlippageType
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.diagnostic.evaluation import (
    PortfolioAnalysis,
)
from ml4t.diagnostic.evaluation.factor import FactorAnalysis, load_fama_french_5factor
from numpy.random import dirichlet
from scipy.optimize import minimize

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试注入覆盖值
N_PORTFOLIOS = 10000  # 用于可视化有效前沿的随机组合数
SEED = 42
TRAIN_END = "2019-12-31"
RISK_FREE_RATE = 0.04
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005

# %%
set_global_seeds(SEED)

ML4T_CATEGORICAL = ml4t_palette(4, categorical=True) + [COLORS["positive"]]
ML4T_SEQUENTIAL = [COLORS["silver_muted"], COLORS["slate"], COLORS["blue"]]

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 交易所交易基金是这里自然的投资范围：每只基金都已持有一篮子分散化资产，因此由30只基金构成的组合属于资产配置决策，而不是个股选择决策；本 notebook 讨论的估计问题也能以最清晰的形式呈现。下方数据面板涵盖不同地区和行业的股票、多个期限的政府债券和公司债券，以及实物资产。

# %%
START = "2015-01-01"
END = "2023-12-31"

# %% [markdown]
# <a id="etf-universe-by-asset-class"></a>
#
# ### 按资产类别划分的 ETF 范围

# %%
# 从不同资产类别中选择分散化的 ETF
SYMBOLS = [
    # 美国股票
    "SPY",
    "QQQ",
    "IWM",
    "VTV",
    "VUG",
    # 国际市场
    "EFA",
    "EEM",
    "VEA",
    # 固定收益
    "AGG",
    "TLT",
    "LQD",
    "HYG",
    "TIP",
    "SHY",
    # 另类资产
    "GLD",
    "SLV",
    "VNQ",
    "DBC",
    # 行业板块
    "XLF",
    "XLE",
    "XLK",
    "XLV",
    "XLI",
    "XLU",
    "XLP",
    "XLY",
    "XLB",
    # 更多固定收益资产
    "BND",
    "IEF",
    "EMB",
]

# %% [markdown]
# <a id="load-daily-prices-from-canonical-data"></a>
#
# ### 从规范数据集中加载日价格

# %%
# 从规范 ETF 数据中加载固定的教学样本范围。
print(f"Loading {len(SYMBOLS)} ETFs from canonical data...")
etf_data = load_etfs(symbols=SYMBOLS, start_date=START, end_date=END)

# 将数据透视为宽格式 Polars 面板，并且仅使用此前的观测值进行填充。
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
print(f"Price data: {prices.height} days, {prices.width - 1} ETFs")
selected_symbols = [c for c in prices.columns if c != "timestamp"]
print(f"Selected ETFs: {selected_symbols[:5]}...")

# %% [markdown]
# 固定投资范围有意混合股票、久期、信用债和实物资产。它是使用当前版本数据构建的受控教学面板，并非对历史时点 ETF 投资机会集合的重建。

# %% [markdown]
# <a id="the-hurdle-rate"></a>
#
# ### 门槛利率
#
# 最大 Sharpe 组合是单位风险对应的超额收益最高的组合，因此需要一个利率作为超额收益的比较基准。下方数值是一种情景假设，而非对本样本期间现金实际收益的估计；它也是一个可调整的参数，读者可以修改后观察结果变化。
#
# 它只影响两个解中的一个。最小方差组合的定义完全不涉及预期收益，因此门槛变化时它不会改变——这初步说明了为何它在样本外的表现如此不同。

# %%
print(f"Scenario hurdle: {RISK_FREE_RATE:.1%} a year")

# %% [markdown]
# <a id="compute-returns--covariance"></a>
#
# ## 计算收益与协方差

# %%
# 使用 Polars 计算日收益。
daily_returns = prices.select(
    pl.col("timestamp"), *[pl.col(c).pct_change().alias(c) for c in selected_symbols]
).drop_nulls()

print(f"Daily returns: {daily_returns.shape[0]} observations")
daily_returns.head()

# %%
# 下方描述性几何分析仅使用全样本收益。
geometry_returns_matrix = daily_returns.select(selected_symbols).to_numpy()
periods_per_year = 252

# %% [markdown]
# <a id="the-two-inputs-and-how-unequally-they-are-estimated"></a>
#
# ### 两项输入，以及二者估计精度的不对称
#
# 优化器需要每项资产的预期收益和每对资产的协方差。两类输入能被估计得多准确，以及这种精度上的不对称，正是本笔记本的主题。
#
# 下方的预期收益是根据首尾两个价格计算的复合增长率。中间的每个观测只有通过最终落在何处的端点才会影响它。这是一种有意采用的极简估计方式，也并不罕见——更长时间跨度的均值并不显然更好——但这意味着收益向量仅依赖每项资产的两个数值。
#
# 协方差则依赖每对资产的全部日度观测，数量达到数千。它的估计精度高得多，同时却是优化器*较不敏感*的输入。两点指向同一结论：均值方差优化器的结果，会由我们了解最不充分的输入主导。

# %%
def annualize_returns_from_prices(prices_df: pl.DataFrame, symbols: list[str]) -> np.ndarray:
    """根据首末价格之间经过的日历时间计算 CAGR。"""
    first_prices = prices_df.select(symbols).row(0)
    last_prices = prices_df.select(symbols).row(-1)
    first_timestamp = prices_df["timestamp"][0]
    last_timestamp = prices_df["timestamp"][-1]
    elapsed_years = (last_timestamp - first_timestamp).days / 365.2425
    if elapsed_years <= 0:
        raise ValueError("CAGR requires a positive elapsed time")

    return np.array(
        [
            (last / first) ** (1 / elapsed_years) - 1
            for first, last in zip(first_prices, last_prices, strict=True)
        ]
    )


geometry_returns = annualize_returns_from_prices(prices, selected_symbols)
print(f"Annualized returns range: [{geometry_returns.min():.2%}, {geometry_returns.max():.2%}]")

# %%
# 协方差矩阵（年化）。
geometry_daily_cov = np.cov(geometry_returns_matrix.T)
geometry_cov = geometry_daily_cov * periods_per_year

print(f"Covariance matrix shape: {geometry_cov.shape}")

# %% [markdown]
# <a id="how-much-independent-movement-is-there-to-diversify-across"></a>
#
# ### 可供分散化的独立变动有多少？

# %%
# 计算相关矩阵。
corr_matrix = np.corrcoef(geometry_returns_matrix.T)

# 交互式相关性热力图。
fig = px.imshow(
    corr_matrix,
    x=selected_symbols,
    y=selected_symbols,
    color_continuous_scale=ml4t_diverging(),
    zmin=-1,
    zmax=1,
    title="Diversification comes from distinct equity and duration blocks",
)
fig.update_layout(height=600, width=700)
show_plotly_with_alt(
    fig,
    "Correlation heatmap of thirty ETF return series, showing a large warm block among the equity funds and a cooler block among the bond funds.",
)

# %%
# 相关性分布（下三角）。
lower_tri = corr_matrix[np.tril_indices(len(corr_matrix), -1)]

fig = px.histogram(
    x=lower_tri,
    nbins=30,
    color_discrete_sequence=[COLORS["blue"]],
    title="Pairwise correlations span hedges to near-lockstep exposures",
    labels={"x": "Correlation", "y": "Count"},
)
fig.add_vline(
    x=lower_tri.mean(),
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"Mean: {lower_tri.mean():.2f}",
    annotation_position="top right",
)
fig.update_layout(showlegend=False)
show_plotly_with_alt(
    fig,
    "Histogram of the 435 pairwise correlations, spread from negative values through to values near one, with the mean marked by a dashed vertical line.",
)

print(f"Correlation stats: Mean={lower_tri.mean():.3f}, Std={lower_tri.std():.3f}")

# %% [markdown]
# **解读**：两两相关性的平均值明显低于1，这是实现分散化的基础。但离散程度同样重要：若相关性在压力时期一同飙升，MVO 就可能高估横截面实际提供的保护程度。

# %% [markdown]
# <a id="how-much-a-small-change-in-the-inputs-moves-the-answer"></a>
#
# ### 输入的微小变化会在多大程度上改变结果
#
# 求解最优权重需要对协方差矩阵求逆，而矩阵求逆会放大误差。条件数表示误差可能放大多少倍：它是最大特征值与最小特征值之比，也是输入相对误差在输出中可能放大倍数的上界。
#
# $$\kappa(\Sigma) = \frac{\sigma_{\text{max}}}{\sigma_{\text{min}}}$$
#
# 条件数接近1，意味着矩阵近似为单位矩阵的缩放形式，求逆不会造成明显问题。条件数较大，则意味着资产空间的某个方向在样本中几乎没有方差；求逆时会除以这个接近零的数值，优化器便可能沿该方向建立极大的头寸。
#
# 使条件数变大的原因不是资产本身风险高，而是它们之间存在*冗余*：两只基金同步变动，就会留下几乎没有独立变化的方向。该投资范围既包括九只美国行业基金，也包括包含这些行业的宽基基金，因此其中自然存在许多这样的组合。下方的特征值谱可以展示这一点。

# %%
condition_number = np.linalg.cond(geometry_cov)
print(f"Condition number: {condition_number:,.0f}")
print(
    "To first order this is the factor by which a relative error in the covariance can be "
    "amplified in its inverse."
)
print(
    "A bound this large is not a prediction that the error grows that much; it is a statement "
    "that nothing in the matrix stops it."
)

# %%
# 协方差特征值谱说明了矩阵求逆为何不稳定。
cov_eigenvalues = np.linalg.eigvalsh(geometry_cov)
eigenvalue_rank = np.arange(1, len(cov_eigenvalues) + 1)

fig = px.line(
    x=eigenvalue_rank,
    y=np.sort(cov_eigenvalues),
    markers=True,
    log_y=True,
    labels={"x": "Ordered Eigenvalue", "y": "Annualized Covariance Eigenvalue"},
    color_discrete_sequence=[COLORS["blue"]],
    title="A wide eigenvalue spread makes covariance inversion fragile",
)
fig.update_layout(height=450)
show_plotly_with_alt(
    fig,
    "The thirty ordered eigenvalues of the annualized covariance matrix on a logarithmic vertical axis, falling by several orders of magnitude from the largest to the smallest.",
)

# %% [markdown]
# 在对数坐标轴上，最大与最小特征值之间的跨度就是条件数。图中最后几个点代表该投资范围几乎没有独立变动的方向，也是矩阵求逆时所除以的特征值。
#
# 有一种解决方法，但本 notebook 不涉及：将样本协方差矩阵向更简单的目标收缩，可以抬高较小的特征值、降低条件数，但代价是将估计值向数据本身并未表明的方向引偏。`03_robust_optimization` 会实施这种方法，并衡量其效果。

# %% [markdown]
# <a id="simulate-random-portfolios"></a>
#
# ## 模拟随机组合
#
# 在求解最优组合之前，先观察所有可行组合会很有帮助。随机抽取仅做多的权重向量，并绘制每个组合的风险和收益，就能填充该集合；其典型形状被称为 *Markowitz 子弹形曲线*。
#
# **Dirichlet 分布**适合用于生成这些向量：它会产生非负且总和为1的数值向量，恰好满足仅做多且满仓的约束。其集中参数决定抽样分布的离散程度。参数较大时，几乎每次抽样都接近等权，只能填充区域中部；下方使用较小参数，使组合的大部分权重落在少数资产上，从而覆盖有效前沿所在的区域边缘。


# %%
def simulate_portfolios(
    returns: np.ndarray,
    cov: np.ndarray,
    n_portfolios: int,
    rf_rate: float = 0.0,
) -> tuple[pl.DataFrame, np.ndarray]:
    """使用 Dirichlet 分布模拟随机的仅做多组合。"""
    n_assets = len(returns)

    # 集中参数为0.05，远低于1，因此每次抽样的大部分权重会落在少数资产上，覆盖可行集合的边角；若参数为1.0，抽样将服从单纯形上的均匀分布，并聚集在接近等权的位置。
    alpha = np.full(n_assets, 0.05)
    weights = dirichlet(alpha=alpha, size=n_portfolios)

    # 组合指标
    pf_returns = weights @ returns
    pf_std = np.sqrt((weights @ cov * weights).sum(axis=1))
    pf_sharpe = (pf_returns - rf_rate) / pf_std

    results = pl.DataFrame(
        {
            "std": pf_std,
            "return": pf_returns,
            "sharpe": pf_sharpe,
        }
    )

    return results, weights


# %%
simulated, sim_weights = simulate_portfolios(
    geometry_returns,
    geometry_cov,
    N_PORTFOLIOS,
    rf_rate=RISK_FREE_RATE,
)

simulated.describe()

# %% [markdown]
# <a id="the-feasible-region-and-where-the-extremes-of-it-sit"></a>
#
# ### 可行域及其极端值所在的位置

# %%
# 转换为 pandas 格式，以供 plotly express 使用。
sim_pd = simulated.to_pandas()

fig = px.scatter(
    sim_pd.sample(n=min(N_PORTFOLIOS, len(sim_pd)), random_state=SEED),
    x="std",
    y="return",
    color="sharpe",
    color_continuous_scale=ML4T_SEQUENTIAL,
    opacity=0.5,
    title="Random portfolios reveal a narrow high-return frontier",
    labels={
        "std": "Annualized Volatility",
        "return": "Annualized Return",
        "sharpe": "Sharpe Ratio",
    },
)

# %%
# 标记模拟结果中的最佳组合。
max_sharpe_idx = simulated["sharpe"].arg_max()
min_vol_idx = simulated["std"].arg_min()

max_sr = simulated.row(max_sharpe_idx)
min_vol = simulated.row(min_vol_idx)

_ = fig.add_scatter(
    x=[max_sr[0]],
    y=[max_sr[1]],
    mode="markers",
    marker=dict(size=15, color=COLORS["amber"], symbol="star"),
    name=f"Max Sharpe (SR={max_sr[2]:.2f})",
)
fig.add_scatter(
    x=[min_vol[0]],
    y=[min_vol[1]],
    mode="markers",
    marker=dict(size=12, color=COLORS["positive"], symbol="circle"),
    name=f"Min Vol (Vol={min_vol[0]:.2%})",
)

fig.update_layout(
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=600,
    margin=dict(r=130),
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
fig.data[0].marker.colorbar.update(title="Sharpe", x=1.04)
show_plotly_with_alt(
    fig,
    "Scatter of ten thousand random long-only portfolios, annualized volatility against annualized return, coloured by Sharpe ratio, with the maximum-Sharpe and minimum-volatility draws marked.",
)

print(f"Simulated Max Sharpe: Return={max_sr[1]:.2%}, Vol={max_sr[0]:.2%}, SR={max_sr[2]:.2f}")
print(f"Simulated Min Vol:    Return={min_vol[1]:.2%}, Vol={min_vol[0]:.2%}, SR={min_vol[2]:.2f}")

# %% [markdown]
# **解读**：随机组合云可用于合理性检查。如果优化器的结果仅略好于大量随机组合，那么 MVO 提供的额外精度并没有带来多少实际优势。

# %% [markdown]
# <a id="portfolio-optimization"></a>
#
# ## 组合优化
#
# 随机组合云通过抽样找到了表现良好的组合；直接求解则能精确找到最优解。下面两个指定解都在同一组约束下对权重向量进行优化：仅做多，因此权重不低于零；满仓投资，因此权重总和为1。`scipy.optimize.minimize` 的 SLSQP 方法可以直接处理这两个约束，所以这里采用数值优化，而非闭式求解——Markowitz 的闭式解允许卖空，而此处不允许。


# %%
def portfolio_return(weights: np.ndarray, returns: np.ndarray) -> float:
    """计算组合预期收益。"""
    return weights @ returns


# %% [markdown]
# 加权组合的波动率；协方差在此处发挥作用。


# %%
def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """计算组合波动率（标准差）。"""
    return np.sqrt(weights @ cov @ weights)


# %% [markdown]
# 根据上面设定的门槛，计算每单位波动率对应的超额收益。


# %%
def portfolio_sharpe(weights: np.ndarray, returns: np.ndarray, cov: np.ndarray, rf: float) -> float:
    """计算组合 Sharpe 比率。"""
    ret = portfolio_return(weights, returns)
    vol = portfolio_volatility(weights, cov)
    return (ret - rf) / vol


# %% [markdown]
# `scipy.optimize.minimize` 只能执行最小化，因此最大化 Sharpe 比率就等于最小化其相反数。


# %%
def neg_sharpe(weights: np.ndarray, returns: np.ndarray, cov: np.ndarray, rf: float) -> float:
    """返回负 Sharpe（供最小化使用）。"""
    return -portfolio_sharpe(weights, returns, cov, rf)


# %%
# 下方全样本组合图表所用的资产数量。
n_assets = len(selected_symbols)


def validate_optimization_result(
    result,
    *,
    label: str,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    target_return: float | None = None,
    expected_returns: np.ndarray | None = None,
    erc_cov: np.ndarray | None = None,
    tolerance: float = 1e-6,
) -> np.ndarray:
    """在权重进入后续分析前，拒绝无效的求解器输出。"""
    if not result.success:
        raise ValueError(f"{label} optimization failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    if not np.isfinite(weights).all() or not np.isfinite(result.fun):
        raise ValueError(f"{label} optimization returned non-finite output")

    budget_residual = abs(weights.sum() - 1.0)
    lower_violation = max(0.0, lower_bound - float(weights.min()))
    upper_violation = max(0.0, float(weights.max()) - upper_bound)
    if max(budget_residual, lower_violation, upper_violation) > tolerance:
        raise ValueError(
            f"{label} constraint residuals exceed tolerance: "
            f"budget={budget_residual:.2e}, lower={lower_violation:.2e}, "
            f"upper={upper_violation:.2e}"
        )

    if target_return is not None:
        if expected_returns is None:
            raise ValueError("expected_returns is required for target-return validation")
        return_residual = abs(portfolio_return(weights, expected_returns) - target_return)
        if return_residual > tolerance:
            raise ValueError(
                f"{label} target-return residual {return_residual:.2e} exceeds tolerance"
            )

    if erc_cov is not None:
        portfolio_variance = weights @ erc_cov @ weights
        risk_contributions = weights * (erc_cov @ weights) / portfolio_variance
        erc_residual = float(np.max(np.abs(risk_contributions - 1 / len(weights))))
        if erc_residual > 5e-3:
            raise ValueError(f"{label} risk-contribution residual {erc_residual:.2e} is too large")
        print(f"{label} max risk-contribution residual: {erc_residual:.2e}")

    return weights


# %% [markdown]
# <a id="maximum-sharpe-ratio-portfolio"></a>
#
# ### 最大 Sharpe 比率组合


# %%
def optimize_max_sharpe(returns: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    """求解使 Sharpe 比率最大的仅做多组合。"""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    bounds = ((0, 1),) * n_inputs
    budget_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        neg_sharpe,
        x0=initial_weights,
        args=(returns, cov, rf),
        method="SLSQP",
        bounds=bounds,
        constraints=budget_constraint,
        options={"ftol": 1e-10, "maxiter": 10000},
    )
    return validate_optimization_result(result, label="Max Sharpe")


geometry_max_sharpe_weights = optimize_max_sharpe(geometry_returns, geometry_cov, RISK_FREE_RATE)

print(f"Max Sharpe Return: {portfolio_return(geometry_max_sharpe_weights, geometry_returns):.2%}")
print(f"Max Sharpe Vol:    {portfolio_volatility(geometry_max_sharpe_weights, geometry_cov):.2%}")
print(
    "Max Sharpe SR:     "
    f"{portfolio_sharpe(geometry_max_sharpe_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}"
)

# %% [markdown]
# <a id="minimum-volatility-portfolio"></a>
#
# ### 最低波动率组合


# %%
def optimize_min_vol(returns: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """求解波动率最低的仅做多组合。"""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    bounds = ((0, 1),) * n_inputs
    budget_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        portfolio_volatility,
        x0=initial_weights,
        args=(cov,),
        method="SLSQP",
        bounds=bounds,
        constraints=budget_constraint,
        options={"ftol": 1e-10, "maxiter": 10000},
    )
    return validate_optimization_result(result, label="Minimum Volatility")


geometry_min_vol_weights = optimize_min_vol(geometry_returns, geometry_cov)

print(f"Min Vol Return: {portfolio_return(geometry_min_vol_weights, geometry_returns):.2%}")
print(f"Min Vol Vol:    {portfolio_volatility(geometry_min_vol_weights, geometry_cov):.2%}")
print(
    "Min Vol SR:     "
    f"{portfolio_sharpe(geometry_min_vol_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}"
)

# %% [markdown]
# <a id="alternative-portfolio-strategies"></a>
#
# ### 其他组合策略

# %%
# 等权组合
equal_weights = np.full(n_assets, 1 / n_assets)

# 逆波动率组合
geometry_asset_vols = np.sqrt(np.diag(geometry_cov))
geometry_inv_vol_weights = (1 / geometry_asset_vols) / (1 / geometry_asset_vols).sum()

# %% [markdown]
# <a id="equal-risk-contribution-erc"></a>
#
# #### 等风险贡献（ERC）
#
# ERC 组合会使每项资产对组合总方差的百分比贡献相等。资产 $i$ 的方差（百分比）贡献为
# $$RC_i = \frac{w_i\,(\Sigma w)_i}{w^\top \Sigma w}.$$
# 各资产的贡献之和为1；我们最小化未归一化贡献 $w_i (\Sigma w)_i$ 与目标 $\sigma_P^2 / N$ 之间差值的平方，这与令 $RC_i = 1/N$ 是等价的。


# %%
def equal_risk_contribution(cov: np.ndarray) -> np.ndarray:
    """通过优化计算等风险贡献权重。

    求解使每项资产对组合总方差贡献相等的权重：对所有 i，均满足 w_i * (Sigma @ w)_i = sigma_P^2 / N。
    """
    n = len(cov)

    def risk_contrib_objective(w):
        port_var = w @ cov @ w
        marginal_contrib = cov @ w
        risk_contrib_pct = w * marginal_contrib / port_var
        return np.sum((risk_contrib_pct - 1 / n) ** 2)

    w0 = np.ones(n) / n
    result = minimize(
        risk_contrib_objective,
        w0,
        method="SLSQP",
        bounds=[(1e-6, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 10000},
    )
    return validate_optimization_result(
        result,
        label="Equal Risk Contribution",
        lower_bound=1e-6,
        erc_cov=cov,
    )


geometry_erc_weights = equal_risk_contribution(geometry_cov)

# %%
# 保存所有组合策略。
geometry_portfolios = {
    "Max Sharpe": geometry_max_sharpe_weights,
    "Min Volatility": geometry_min_vol_weights,
    "Equal Weight": equal_weights,
    "Inverse Vol": geometry_inv_vol_weights,
    "ERC": geometry_erc_weights,
}

# %%
# 计算所有组合的指标。
portfolio_metrics = []

for name, weights in geometry_portfolios.items():
    ret = portfolio_return(weights, geometry_returns)
    vol = portfolio_volatility(weights, geometry_cov)
    sr = portfolio_sharpe(weights, geometry_returns, geometry_cov, RISK_FREE_RATE)
    n_positions = (np.abs(weights) > 0.001).sum()

    portfolio_metrics.append(
        {
            "Portfolio": name,
            "Return": ret,
            "Volatility": vol,
            "Sharpe": sr,
            "Positions": n_positions,
        }
    )

metrics_df = pl.DataFrame(portfolio_metrics)
metrics_df

# %% [markdown]
# **解读**：该表初步展示了不同策略之间的风险收益权衡。只要最低波动率组合的收益低于门槛，其 Sharpe 就会为负；这并非求解器失败：最小化方差并不考虑结果是否超过某个利率，因此其目标函数中没有任何机制会阻止这种情况。等风险贡献和逆波动率组合之所以不同，是因为前者考虑了资产间相关性，而后者只看各资产自身的波动率。

# %% [markdown]
# <a id="efficient-frontier"></a>
#
# ## 有效前沿


# %%
def compute_efficient_frontier(
    returns: np.ndarray,
    cov: np.ndarray,
    min_vol_weights: np.ndarray,
    n_points: int = 50,
) -> pl.DataFrame:
    """从全局最小方差组合开始，计算仅做多组合的上方有效前沿。"""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    if len(min_vol_weights) != n_inputs:
        raise ValueError("Minimum-volatility weights must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    ret_min = portfolio_return(min_vol_weights, returns)
    ret_max = float(returns.max())
    target_returns = np.linspace(ret_min, ret_max, n_points)

    bounds = ((0, 1),) * n_inputs
    frontier_points = []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, returns) - t},
        ]

        result = minimize(
            portfolio_volatility,
            x0=initial_weights,
            args=(cov,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 10000},
        )

        try:
            weights = validate_optimization_result(
                result,
                label=f"Frontier target {target:.4f}",
                target_return=target,
                expected_returns=returns,
            )
        except ValueError as exc:
            print(f"Rejected frontier point: {exc}")
        else:
            frontier_points.append(
                {
                    "target_return": target,
                    "volatility": portfolio_volatility(weights, cov),
                }
            )

    return pl.DataFrame(frontier_points)


# %%
frontier = compute_efficient_frontier(
    geometry_returns,
    geometry_cov,
    geometry_min_vol_weights,
    n_points=40,
)
frontier.head()

# %% [markdown]
# <a id="the-frontier-the-cloud-it-bounds-and-the-five-portfolios-against-it"></a>
#
# ### 有效前沿、其界定的组合云，以及与之对照的五个组合
#
# 一张图展示三类对象：仅做多随机组合形成的云、从上方界定组合云的曲线，以及五种指定解。应关注每个指定组合相对于曲线的位置——根据这些估计值，曲线上的点在其风险水平下是最优的，曲线内的点则不是。

# %% [markdown]
# 图中只抽取了五千个随机组合，而不是全部组合；即使点数远少于总数，该区域的形状也已足够明显。

# %%
fig = go.Figure()

# 模拟组合（为提升绘图性能而抽样）。
sample_idx = np.random.choice(len(simulated), min(5000, len(simulated)), replace=False)
_ = fig.add_scatter(
    x=simulated["std"].to_numpy()[sample_idx],
    y=simulated["return"].to_numpy()[sample_idx],
    mode="markers",
    marker=dict(
        size=4,
        color=simulated["sharpe"].to_numpy()[sample_idx],
        colorscale=ML4T_SEQUENTIAL,
        opacity=0.3,
        colorbar=dict(title="Sharpe", x=1.04),
    ),
    name="Simulated Portfolios",
)

# %% [markdown]
# 有效前沿是该区域的上边界：在每个波动率水平下，它表示根据这些估计值，由这些资产构成的仅做多组合所能达到的最高收益。

# %%
# 有效前沿。
_ = fig.add_scatter(
    x=frontier["volatility"].to_list(),
    y=frontier["target_return"].to_list(),
    mode="lines",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    name="Efficient Frontier",
)

# %% [markdown]
# 三种启发式方法的估计量少于两种优化解，而且它们都不以均值-方差效率为目标，因此其构造方式不会使它们落在前沿上。但这不等于说它们无法到达前沿：若各资产看起来相同——预期收益相等，协方差矩阵与单位矩阵成比例——那么等权、逆波动率和等风险贡献组合都会与最小方差组合重合，并恰好位于前沿上。下面显示的距离反映的是这些估计值在此处所隐含的结果，而非普遍成立的性质。

# %%
# 组合标记。
markers = {
    "Max Sharpe": ("star", COLORS["amber"], 18),
    "Min Volatility": ("circle", COLORS["positive"], 14),
    "Equal Weight": ("pentagon", COLORS["slate"], 12),
    "Inverse Vol": ("x", COLORS["negative"], 12),
    "ERC": ("triangle-down", COLORS["copper"], 12),
}

for name, weights in geometry_portfolios.items():
    ret = portfolio_return(weights, geometry_returns)
    vol = portfolio_volatility(weights, geometry_cov)
    symbol, color, size = markers[name]

    fig.add_scatter(
        x=[vol],
        y=[ret],
        mode="markers",
        marker=dict(
            symbol=symbol,
            color=color,
            size=size,
            line=dict(width=1, color=COLORS["blue"]),
        ),
        name=name,
    )

# %%
fig.update_layout(
    title="In-sample optimization concentrates at the frontier extremes",
    xaxis_title="Annualized Volatility",
    yaxis_title="Annualized Return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=600,
    margin=dict(r=130),
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
show_plotly_with_alt(
    fig,
    "The random portfolio cloud with the efficient frontier drawn along its upper edge and the five named portfolios marked, the two optimized solutions sitting at opposite ends of the curve and the three heuristics inside it.",
)

# %% [markdown]
# **解读**：有效前沿描绘了可行域的上边界。曲线上的组合在每个波动率水平下都能提供最高收益。以下几点值得注意：
#
# - **最大 Sharpe**组合位于从无风险利率出发、通向有效前沿的最陡射线上，但其权重高度集中于少数资产，因此对估计误差敏感。
# - **最低波动率**组合聚集在子弹形曲线的左端，并以牺牲预期收益为代价降低样本内方差。
# - **等权**、**逆波动率**和 **ERC** 组合位于前沿内部，因为该面板展示的是样本内几何关系。下方的测试部分会评估在训练期冻结的权重。
#
# 这种集中现象正是 **Markowitz 魔咒**背后的机制：优化器会将微小的估计差异放大为巨大的权重差异。第17.5节将讨论收缩估计和约束条件方面的补救方法。

# %% [markdown]
# <a id="portfolio-weights-comparison"></a>
#
# ### 组合权重比较

# %%
# 创建权重数据框。
weights_df = pl.DataFrame({"symbol": selected_symbols, **geometry_portfolios})

# 展开数据以供绘图。
weights_long = weights_df.unpivot(index="symbol", variable_name="Portfolio", value_name="Weight")

fig = px.bar(
    weights_long.to_pandas(),
    x="symbol",
    y="Weight",
    color="Portfolio",
    barmode="group",
    color_discrete_sequence=ML4T_CATEGORICAL,
    title="Both optimizers concentrate; the three heuristics hold everything",
)

# 添加等权参考线。
fig.add_hline(
    y=1 / n_assets,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Equal Weight: {1 / n_assets:.1%}",
)

fig.update_layout(
    yaxis_tickformat=".0%",
    height=500,
    width=900,
    xaxis_tickangle=-45,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
show_plotly_with_alt(
    fig,
    "Grouped bars of portfolio weight per ETF for the five allocations, with a dashed line at the equal-weight level. The two optimized allocations put nearly all their weight on one or two funds; the three heuristics hold a position in every fund, though inverse volatility and ERC place their largest weights on the short-Treasury fund.",
)

# %%
# 统计显著持仓数量（>0.1%）。
for name, weights in geometry_portfolios.items():
    n_pos = (np.abs(weights) > 0.001).sum()
    top_weight = np.max(weights)
    print(f"{name:15s}: {n_pos:2d} positions, max weight: {top_weight:.1%}")

# %% [markdown]
# **解读**：这里可以具体看到 Markowitz 魔咒。最大 Sharpe 解通过将权重集中于少数资产，取得了较高的样本内 Sharpe，因为它用于最大化的预期收益向量认为这些资产能带来较高收益。逆波动率和等权组合按构造会持有所有资产：两者都没有预期收益估计值可供集中配置。

# %%
geometry_max_order = np.argsort(geometry_max_sharpe_weights)[::-1]
print("Largest holdings in the in-sample max-Sharpe solution:")
for rank in geometry_max_order[:3]:
    print(f"  {selected_symbols[rank]:<5} {geometry_max_sharpe_weights[rank]:.1%}")
print(
    f"Assets it holds at all: {int((geometry_max_sharpe_weights > 1e-4).sum())}"
    f" of {len(selected_symbols)}"
)
geometry_min_top = int(np.argmax(geometry_min_vol_weights))
print("Largest holding in the minimum-volatility solution:")
print(f"  {selected_symbols[geometry_min_top]:<5} {geometry_min_vol_weights[geometry_min_top]:.1%}")
print(
    f"Assets it holds at all: {int((geometry_min_vol_weights > 1e-4).sum())}"
    f" of {len(selected_symbols)}"
)

# %% [markdown]
# <a id="traintest-portfolio-evaluation"></a>
#
# ## 训练集/测试集组合评估
#
# 前面的有效前沿明确属于样本内几何分析。进行绩效评估时，每项输入估计值和组合权重都只使用截至 `TRAIN_END` 的观测值。我们冻结这些权重，并应用于之后的收益；不会根据测试结果选择配置器或调整参数。

# %%
train_prices = prices.filter(pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime())
train_daily_returns = daily_returns.filter(
    pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime()
)
test_daily_returns = daily_returns.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_datetime())

if train_daily_returns.is_empty() or test_daily_returns.is_empty():
    raise ValueError("Both train and test windows must contain returns")
if train_daily_returns["timestamp"].max() >= test_daily_returns["timestamp"].min():
    raise ValueError("Train and test windows overlap")

train_returns_matrix = train_daily_returns.select(selected_symbols).to_numpy()
test_returns_matrix = test_daily_returns.select(selected_symbols).to_numpy()
test_dates = test_daily_returns["timestamp"].to_list()

train_returns = annualize_returns_from_prices(train_prices, selected_symbols)
train_cov = np.cov(train_returns_matrix.T) * periods_per_year

train_max_sharpe_weights = optimize_max_sharpe(train_returns, train_cov, RISK_FREE_RATE)
train_min_vol_weights = optimize_min_vol(train_returns, train_cov)
train_asset_vols = np.sqrt(np.diag(train_cov))
train_inv_vol_weights = (1 / train_asset_vols) / (1 / train_asset_vols).sum()
train_erc_weights = equal_risk_contribution(train_cov)

test_portfolios = {
    "Max Sharpe": train_max_sharpe_weights,
    "Min Volatility": train_min_vol_weights,
    "Equal Weight": equal_weights,
    "Inverse Vol": train_inv_vol_weights,
    "ERC": train_erc_weights,
}

print(
    f"Training window: {train_daily_returns['timestamp'].min()} to "
    f"{train_daily_returns['timestamp'].max()} ({train_daily_returns.height} returns)"
)
print(
    f"Test window: {test_daily_returns['timestamp'].min()} to "
    f"{test_daily_returns['timestamp'].max()} ({test_daily_returns.height} returns)"
)

# 每日将权重再平衡至固定目标，是此处声明的向量化策略。
test_portfolio_returns = {
    name: test_returns_matrix @ weights for name, weights in test_portfolios.items()
}

# 创建组合收益数据框。
pf_returns_df = pl.DataFrame(
    {
        "timestamp": test_dates,
        **test_portfolio_returns,
    }
)

pf_returns_df.head()

# %% [markdown]
# <a id="cumulative-returns-comparison"></a>
#
# ### 累计收益比较

# %%
# 计算累计收益。
fig = go.Figure()

for i, name in enumerate(test_portfolios):
    cum_ret = (1 + np.array(test_portfolio_returns[name])).cumprod()
    fig.add_scatter(
        x=test_dates,
        y=cum_ret,
        mode="lines",
        name=name,
        line=dict(color=ML4T_CATEGORICAL[i % len(ML4T_CATEGORICAL)]),
    )

fig.update_layout(
    title="Frozen weights diverge once the estimation window ends",
    xaxis_title="Date",
    yaxis_title="Cumulative Return (Growth of $1)",
    height=500,
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
show_plotly_with_alt(
    fig,
    "Five cumulative return paths over the test window, all starting at one and diverging as the frozen weights meet later returns.",
)

# %% [markdown]
# <a id="the-frozen-max-sharpe-portfolio-in-detail"></a>
#
# ### 冻结的最大 Sharpe 组合详解

# %%
# 详细分析最大 Sharpe 组合。
max_sharpe_test_returns = pl.Series("returns", test_portfolio_returns["Max Sharpe"])

analysis = PortfolioAnalysis(
    returns=max_sharpe_test_returns,
    dates=pl.Series("timestamp", test_dates),
    risk_free=RISK_FREE_RATE,
    periods_per_year=252,
)

# 获取完整指标。
metrics = analysis.compute_summary_stats()
print(metrics.summary())

# %% [markdown]
# <a id="what-the-test-period-returns-co-moved-with"></a>
#
# ### 测试期收益与哪些因素共同变动
#
# `PortfolioAnalysis` 报告该测试组合的标准汇总统计量。同一库中的 `FactorAnalysis` 回答另一个问题：“**哪些因素在驱动**该组合的收益？”我们使用 HAC 标准误差，将最大 Sharpe 组合的日收益序列对 Fama-French 五因子模型（Mkt-RF、SMB、HML、RMW、CMA）进行回归。截距是经过因子调整的 alpha。因子载荷描述测试期内组合与市场、规模、价值、盈利能力和投资因子的共同变动，但不能证明这些敞口在测试窗口之外仍会持续。

# %%
factor_load_log = io.StringIO()
with contextlib.redirect_stdout(factor_load_log), contextlib.redirect_stderr(factor_load_log):
    ff_data = load_fama_french_5factor(frequency="daily")
print("Loaded daily Fama-French five-factor data from the configured provider.")

if ff_data.rf_rate is None:
    raise ValueError("Fama-French data must include the aligned risk-free series")

ff_returns_with_rf = ff_data.returns.with_columns(ff_data.rf_rate.rename("RF"))
test_mvo_returns = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates),
        "ret": np.asarray(test_portfolio_returns["Max Sharpe"]),
    }
)
joined = test_mvo_returns.with_columns(pl.col("timestamp").cast(pl.Date)).join(
    ff_returns_with_rf.with_columns(pl.col("timestamp").cast(pl.Date)),
    on="timestamp",
    how="inner",
)
print(
    f"Aligned {joined.height} daily observations with FF5 factors "
    f"({joined['timestamp'].min()} to {joined['timestamp'].max()})"
)

aligned_factor_data = ff_data.__class__(
    returns=joined.select(["timestamp"] + ff_data.factor_names),
    rf_rate=joined["RF"],
    factor_names=ff_data.factor_names,
    source="fama_french",
    frequency="daily",
)
fa = FactorAnalysis(
    returns=joined["ret"].to_numpy(),
    factor_data=aligned_factor_data,
    periods_per_year=252,
)
factor_model = fa.static_model(hac=True)
print(factor_model.summary())

# %% [markdown]
# 从表格顶端开始解读：**alpha** 行表示扣除因子敞口后的残差收益（按日计算，并附 HAC t 统计量）。**因子载荷**表示组合在测试期内获取了各因子收益的多少。调整后 $R^2$ 较高，表示此窗口中的观测收益与所选因子共同变动。

# %%
# 使用 PortfolioAnalysis 比较所有组合策略。
comparison_metrics = []

for name in test_portfolios:
    returns_series = pl.Series("returns", test_portfolio_returns[name])

    pa = PortfolioAnalysis(
        returns=returns_series,
        dates=pl.Series("timestamp", test_dates),
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )

    metrics = pa.compute_summary_stats()

    comparison_metrics.append(
        {
            "Portfolio": name,
            "Annual Return": metrics.annual_return,
            "Annual Vol": metrics.annual_volatility,
            "Sharpe": metrics.sharpe_ratio,
            "Sortino": metrics.sortino_ratio,
            "Calmar": metrics.calmar_ratio,
            "Max DD": metrics.max_drawdown,
            "Win Rate": metrics.win_rate,
            "VaR 95%": metrics.var_95,
        }
    )

comparison_df = pl.DataFrame(comparison_metrics)
comparison_df

# %% [markdown]
# **解读**：有几种明显的模式：
#
# - **最低波动率**组合使训练期方差最小，但不考虑其预期收益或测试收益是否超过情景门槛。
# - **最大 Sharpe**组合追求单位风险超额收益最高，但在训练期高度集中，因此其冻结权重的测试结果对估计误差敏感。
# - **ERC** 和 **逆波动率**策略提供了折中的分散化方式。ERC 均衡的是风险*贡献*（考虑了相关性），而非简单地取单项资产波动率的倒数，因此两种策略得到的权重和指标不同。

# %% [markdown]
# <a id="separating-what-timing-costs-from-what-trading-costs"></a>
#
# ### 区分时序影响和交易成本
#
# 向量化路径使用收盘到收盘收益，每天再平衡至冻结的最大 Sharpe 目标权重。两个引擎路径使用相同的每日目标权重计划、下一根柱成交方式和测试期实际 OHLCV 数据。零成本引擎用于单独衡量时序和引擎机制的影响；随后由计入成本的引擎再加入佣金和滑点。

# %% [markdown]
# 在每根测试柱上提交相同的冻结目标权重。


# %%
class DailyTargetWeightStrategy(Strategy):
    def __init__(self, target_weights: dict[str, float], allow_short: bool):
        self.target_weights = target_weights
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=0.0,
                min_weight_change=0.0,
                allow_fractional=True,
                allow_short=allow_short,
            )
        )

    def on_data(self, timestamp, data, context, broker):
        targets = {asset: weight for asset, weight in self.target_weights.items() if asset in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %%
# 根据仅由训练期估计的权重和测试期实际 OHLCV 数据构建引擎输入。
engine_target_weights = {
    asset: float(weight)
    for asset, weight in zip(selected_symbols, test_portfolios["Max Sharpe"], strict=False)
    if abs(float(weight)) > 1e-8
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())

test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)


# %%
def run_daily_target_engine(*, cost_aware: bool, return_column: str) -> pl.DataFrame:
    """运行每日目标权重再平衡，可选择是否显式计入交易成本。"""
    engine = Engine(
        feed=DataFeed(prices_df=test_prices_long),
        strategy=DailyTargetWeightStrategy(
            engine_target_weights,
            allow_short=allow_short_engine,
        ),
        config=BacktestConfig(
            initial_cash=100_000.0,
            execution_mode=ExecutionMode.NEXT_BAR,
            commission_type=(CommissionType.PERCENTAGE if cost_aware else CommissionType.NONE),
            commission_rate=COMMISSION_RATE if cost_aware else 0.0,
            slippage_type=SlippageType.PERCENTAGE if cost_aware else SlippageType.NONE,
            slippage_rate=SLIPPAGE_RATE if cost_aware else 0.0,
            allow_short_selling=allow_short_engine,
        ),
    )
    return (
        engine.run()
        .to_daily_pnl()
        .select(
            pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
            pl.col("return_pct").alias(return_column),
        )
    )


zero_cost_daily = run_daily_target_engine(
    cost_aware=False,
    return_column="zero_cost_return",
)
cost_aware_daily = run_daily_target_engine(
    cost_aware=True,
    return_column="cost_aware_return",
)

vectorized_daily = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates).cast(pl.Datetime("us")),
        "vectorized_return": np.asarray(test_portfolio_returns["Max Sharpe"]),
    }
)

# %%
# 仅在三条路径共同覆盖的测试日期上进行比较。
bridge = (
    vectorized_daily.join(zero_cost_daily, on="timestamp", how="inner")
    .join(cost_aware_daily, on="timestamp", how="inner")
    .drop_nulls(["vectorized_return", "zero_cost_return", "cost_aware_return"])
    .sort("timestamp")
)

bridge_stats = {}
for label, column in {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}.items():
    portfolio_analysis = PortfolioAnalysis(
        returns=bridge[column],
        dates=bridge["timestamp"],
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )
    bridge_stats[label] = portfolio_analysis.compute_summary_stats()

# %%
print("Execution bridge (train-only Max Sharpe, daily target rebalancing):")
for label, stats in bridge_stats.items():
    print(
        f"  {label}: Sharpe={stats.sharpe_ratio:.3f}, "
        f"MaxDD={stats.max_drawdown:.2%}, Annual Return={stats.annual_return:.2%}"
    )

# %%
bridge_table = pl.DataFrame(
    [
        {
            "Mode": label,
            "Annual Return": stats.annual_return,
            "Sharpe": stats.sharpe_ratio,
            "Max Drawdown": stats.max_drawdown,
        }
        for label, stats in bridge_stats.items()
    ]
)
bridge_table

# %% [markdown]
# 三行结果、两组比较。向量化结果与零成本引擎之间的差距只来自时序和引擎机制：权重相同、价格相同，双方都不收取费用。零成本引擎与成本感知引擎之间的差距则只来自设置块中声明的佣金和滑点。若将向量化结果直接与成本感知结果比较，就会混淆两种影响，并把全部差异都归因于成本。

# %%
fig = go.Figure()
bridge_colors = {
    "Vectorized": COLORS["blue"],
    "Zero-cost engine": COLORS["amber"],
    "Cost-aware engine": COLORS["copper"],
}
for label, column in {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}.items():
    fig.add_scatter(
        x=bridge["timestamp"],
        y=(1 + bridge[column]).cum_prod(),
        mode="lines",
        name=label,
        line=dict(color=bridge_colors[label]),
    )
fig.update_layout(
    title="Frozen targets trade little, so timing outweighs cost here",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=420,
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
show_plotly_with_alt(
    fig,
    "Three growth-of-one-dollar paths for the same frozen allocation: the vectorized calculation, the zero-cost engine, and the cost-aware engine, close together throughout with a small persistent gap.",
)

# %% [markdown]
# <a id="drawdown-analysis"></a>
#
# ### 回撤分析

# %%
# 最大 Sharpe 组合的回撤。
cum_returns = (1 + np.array(test_portfolio_returns["Max Sharpe"])).cumprod()
running_max = np.maximum.accumulate(cum_returns)
drawdown = (cum_returns - running_max) / running_max

fig = go.Figure()

fig.add_scatter(
    x=test_dates,
    y=drawdown,
    mode="lines",
    fill="tozeroy",
    fillcolor="rgba(239, 68, 68, 0.25)",
    line=dict(color=COLORS["negative"], width=1),
    name="Drawdown",
)

# 标记最大回撤。
max_dd_idx = np.argmin(drawdown)
fig.add_scatter(
    x=[test_dates[max_dd_idx]],
    y=[drawdown[max_dd_idx]],
    mode="markers",
    marker=dict(size=10, color=COLORS["blue"]),
    name=f"Max DD: {drawdown[max_dd_idx]:.1%}",
)

fig.update_layout(
    title="Losses cluster into a few deep and persistent falls",
    xaxis_title="Date",
    yaxis_title="Drawdown",
    yaxis_tickformat=".0%",
    height=400,
)
show_plotly_with_alt(
    fig,
    "The underwater curve of the frozen maximum-Sharpe portfolio over the test window, filled below zero, with the deepest point marked.",
)

# %% [markdown]
# **解读**：水下曲线展现了投资者实际经历的 MVO 组合路径。即便组合的平均 Sharpe 很高，如果亏损集中在少数几次深且持续时间长的回撤中，仍然很难持有。

# %% [markdown]
# <a id="where-each-strategy-landed-on-the-test-window"></a>
#
# ### 各策略在测试窗口中的位置

# %%
# 按 Sharpe 比率着色的风险收益散点图。
metrics_for_plot = []
for name in test_portfolios:
    row = comparison_df.filter(pl.col("Portfolio") == name).row(0, named=True)
    metrics_for_plot.append(
        {
            "Portfolio": name,
            "Return": row["Annual Return"],
            "Volatility": row["Annual Vol"],
            "Sharpe": row["Sharpe"],
            "MaxDD": row["Max DD"],
        }
    )

plot_df = pl.DataFrame(metrics_for_plot).to_pandas()

fig = px.scatter(
    plot_df,
    x="Volatility",
    y="Return",
    color="Sharpe",
    text="Portfolio",
    size_max=30,
    color_continuous_scale=ml4t_diverging(),
    title="Higher test return comes with concentrated equity risk",
)

fig.update_traces(textposition="top center", marker=dict(size=16), cliponaxis=False)
fig.update_layout(
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
    margin=dict(l=90, r=100, t=90),
)
show_plotly_with_alt(
    fig,
    "Scatter of the five allocations, test-period annualized volatility against annualized return, each point labelled and coloured by Sharpe ratio.",
)

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 两张表展示了结果。有效前沿之后的全样本表描述的是几何关系：它说明五种组合在基于所有观测值计算的估计结果中的位置，但这些结果都不能视为样本外证据。训练/测试划分之后的比较表才是实际测量：五组权重仅根据训练截止日前的数据确定，再使用之后年份的数据评分；配置器没有根据测试结果选择。
#
# 应将两张表视为不同的分析，而不是同一组合的两种测量。它们使用的权重不同：有效前沿中的组合根据所有观测值估计，测试表中的组合则根据训练截止时点固定。因此，对两者求差比较的是不同配置，而非单个冻结配置的样本外损失。冻结组合的估计误差，应通过训练估计值对训练权重的预测与这些权重后来实际实现的结果之差来衡量；此处两张表都没有进行这种比较。基于同一原因，上方打印的持仓数也描述的是全样本组合，因此只能说明各方法在这些估计条件下的集中程度，不能证明测试结果由什么因素导致：优化器持有30只基金中的少数几只，而三个不估计预期收益的启发式方法则全部持有。
#
# 执行对照桥应单独解读。三行结果仅在建模内容上有所不同，因此向量化与零成本引擎之间的差距反映时序，零成本与成本感知引擎之间的差距反映费用。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **有效前沿是样本的图像，而非可供选择的菜单。** 前沿上的每个点都表示：*给定*从所见数据估计出的输入，优化器会如何配置。用全样本绘制时，它只是描述性结果；要从中了解未来，唯一的方法是在一个窗口估计，再在另一个窗口评分，正如本 notebook 后半部分所做的那样。
# 2. **优化器对估计得最差的输入最敏感。** 预期收益来自每项资产的两个价格端点；协方差则来自每一对资产的数千个观测值。最优解受前者影响更大，这正是最大 Sharpe 权重集中到少数资产、且很少能长期维持的根本原因。
# 3. **条件数高说明存在冗余，而非风险高。** 资产同步变动时，条件数会增大，并留下几乎没有独立变化、供矩阵求逆的方向。应在相信优化器输出之前检查条件数，而不是结果出乎意料后才查看。
# 4. **少估计一些，也是一种策略。** 等权法不估计任何输入；逆波动率法只估计方差；等风险贡献法估计协方差，但不估计收益。每种方法都放弃表达某种观点的能力，以换取不必持有这种观点；测试窗口会体现这一取舍的代价。
# 5. **将配置结果与回测比较时，应把时序影响和成本分开。** 向量化计算与零成本引擎之间的差距体现交易发生的时点；零成本与成本感知引擎之间的差距体现交易成本。把两者合在一起，就会错误地将全部成交差异归因于费用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 在一个投资范围内只使用一个训练窗口和一个测试窗口。若改变划分日期，权重会变化，排名顺序也可能不同；本文没有估计这种变化幅度。
# - 预期收益向量是首末价格之间的增长率。这种选择有其合理性，但噪声很大；本 notebook 之所以使用它，部分原因正是要讨论其噪声问题。
# - 整个测试窗口内权重保持冻结，并每日再平衡至目标值。真实配置会定期重新估计，这会带来自身的换手率和一连串估计误差。
# - 全程仅做多且满仓。若允许卖空，有效前沿会扩大，权重集中问题也会严重得多。
#
# **下一步：** [`03_robust_optimization`](03_robust_optimization.ipynb) 会通过收缩估计和稳健协方差估计直接处理估计问题，并衡量这些方法是否有帮助。
