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
# <a id="portfolio-optimization-library-comparison"></a>
#
# # 组合优化库比较
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 在同一训练面板上比较 PyPortfolioOpt、Riskfolio-Lib 和 skfolio，再使用后续观测值评估各库冻结的配置。
#
# **学习目标**：
# - 通过三个库的 API 拟合可比较的均值-风险配置器。
# - 将模型的向前滚动评估限制在训练窗口内。
# - 比较冻结配置在测试期的风险、收益和集中度。
# - 核对向量化配置与考虑执行过程的每日目标权重。
#
# **书中对应内容**：第17章第17.7节（比较配置器的表现）。
#
# **前置条件**：`02_mean_variance_optimization`、`03_robust_optimization`。

# %% [markdown]
# <a id="library-overview"></a>
#
# ## 库概览
#
# | 库 | 在本 notebook 中的作用 | 使用的接口 |
# |---------|-----------------------|----------------|
# | **PyPortfolioOpt** | 经典、尾部风险、HRP 及惩罚型配置 | 优化器对象 |
# | **Riskfolio-Lib** | 多种风险度量和风险平价 | Portfolio 对象 |
# | **skfolio** | 均值-风险优化、HRP 和向前滚动评估 | sklearn 风格估计器 |
#
# 本比较针对 `ml4t` 镜像中固定的版本。软件包的功能范围和发布频率可能各自变化，与此处演示的方法无关。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %% [markdown]
# <a id="cvxpy-compatibility-check"></a>
#
# ### cvxpy 兼容性检查
#
# Riskfolio-Lib 依赖 cvxpy 的少数内部接口。如果安装的 cvxpy 不兼容，应尽早报告清晰错误，而不是等到优化器内部运行很久后才失败。

# %%
"""比较三个组合库的训练期拟合和后续评估结果。"""

import warnings
from contextlib import contextmanager
from unittest.mock import patch

import cvxpy as cp
import cvxpy.reductions.matrix_stuffing as cvxpy_matrix_stuffing
from cvxpy.problems.problem import Problem as _CvxpyProblem

missing_cvxpy_symbols = [
    name
    for name in ("extract_lower_bounds", "extract_upper_bounds")
    if not hasattr(cvxpy_matrix_stuffing, name)
]
if not hasattr(_CvxpyProblem, "_supports_cpp"):
    missing_cvxpy_symbols.append("Problem._supports_cpp")
if missing_cvxpy_symbols:
    raise RuntimeError(
        "Incompatible cvxpy runtime for the Riskfolio-Lib comparison notebook. "
        "Install the supported cvxpy stack instead of patching site-packages at runtime. "
        f"Missing symbols: {missing_cvxpy_symbols}"
    )

# %% [markdown]
# <a id="third-party-imports"></a>
#
# ### 第三方库导入

# %%
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import riskfolio as rp
from IPython.display import Markdown, display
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
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from plotly.subplots import make_subplots
from pypfopt import (
    EfficientCVaR,
    EfficientFrontier,
    HRPOpt,
    objective_functions,
    risk_models,
)
from scipy.optimize import linprog, minimize
from skfolio import RiskMeasure
from skfolio.cluster import HierarchicalClustering, LinkageMethod
from skfolio.distance import PearsonDistance
from skfolio.model_selection import WalkForward
from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.optimization import HierarchicalRiskParity, MeanRisk, ObjectiveFunction
from skfolio.prior import EmpiricalPrior
from sklearn.base import clone

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会为 CI 测试注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部
SEED = 42
TRAIN_END = "2021-12-31"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04
CVAR_CONFIDENCE = 0.95
FRONTIER_POINTS = 50
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005
TRANSACTION_COST_PENALTY = 0.01
L2_GAMMA = 0.5
ACTIVE_WEIGHT_THRESHOLD = 0.001
WEIGHT_TOLERANCE = 1e-5
COMMON_WEIGHT_TOLERANCE = 5e-4
COMMON_OBJECTIVE_TOLERANCE = 1e-7
MAX_SHARPE_EXCESS_TOLERANCE = 1e-12
INFEASIBLE_MAX_SHARPE_POLICY = "cash"

# 所有通用矩均为日频算术估计。将年化门槛除以年化因子，可以精确保持相同的线性超额收益目标。
RISK_FREE_RATE_DAILY = RISK_FREE_RATE / TRADING_DAYS

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 三个库都使用相同训练行拟合，并在相同的后续观测值上评分，因此它们之间的任何差异都来自方法本身或库的默认设置，而非数据。

# %% [markdown]
# <a id="the-universe-and-where-the-training-window-ends"></a>
#
# ### 投资范围与训练窗口的终点

# %%
# 跨资产类别分散配置的固定教学投资范围。
_FULL_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",  # 股票
    "AGG",
    "TLT",
    "LQD",  # 固定收益
    "GLD",
    "VNQ",
    "DBC",  # 另类资产
]
# 配置。
SYMBOLS = _FULL_UNIVERSE[:MAX_SYMBOLS] if MAX_SYMBOLS else _FULL_UNIVERSE
START_DATE = "2018-01-01"
END_DATE = "2024-12-01"

# %% [markdown]
# <a id="reading-the-panel"></a>
#
# ### 读取数据面板

# %%
etf_data = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE).sort(
    ["timestamp", "symbol"]
)
print(f"Loaded {etf_data.height:,} rows for {len(SYMBOLS)} fixed teaching ETFs")

# %% [markdown]
# <a id="one-column-per-fund-one-row-per-session"></a>
#
# ### 每只基金一列，每个时段一行
#
# 每个库都以这种形式接收输入：按资产和时间排列的收益矩阵，并据此估计各项矩。数据整理成这种形式，是三个库共同流程的最后一步。

# %%
# 在传入基于 pandas 的优化器 API 之前，先使用 Polars 准备规范数据面板。
prices_wide = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
prices = prices_wide.to_pandas().set_index("timestamp")

returns = prices.pct_change().dropna()
tickers = prices.columns.tolist()
num_stocks = len(tickers)
train_prices = prices.loc[:TRAIN_END]
train_returns = returns.loc[:TRAIN_END]
test_returns = returns.loc[returns.index > TRAIN_END]

if train_returns.empty or test_returns.empty:
    raise RuntimeError("The declared training and test windows must both contain returns.")

print(
    f"Training: {train_returns.index.min().date()} to {train_returns.index.max().date()} "
    f"({len(train_returns):,} returns)"
)
print(
    f"Test: {test_returns.index.min().date()} to {test_returns.index.max().date()} "
    f"({len(test_returns):,} returns)"
)

# %% [markdown]
# 固定列表用于教学，并非按历史时点重建的指数成分。所有配置器使用相同训练行、算术样本矩和经济门槛。

# %%
display(
    Markdown(
        f"All Max-Sharpe optimizers use an annual risk-free hurdle of "
        f"**{RISK_FREE_RATE:.1%}**. The daily APIs receive "
        f"**{RISK_FREE_RATE_DAILY:.6%}** under the same arithmetic annualization contract."
    )
)

# %% [markdown]
# <a id="part-1-pyportfolioopt"></a>
#
# ## 第一部分：PyPortfolioOpt
#
# PyPortfolioOpt 最易上手，并且默认设置较为合理。

# %% [markdown]
# 每个库返回的权重容器各不相同。评估之前按资产代码对齐权重，可以避免列顺序错误不易察觉，并明确配置契约。


# %%
def align_weights(weights, name: str) -> pd.Series:
    """将库返回的权重与规范资产代码顺序对齐，并进行验证。"""
    if isinstance(weights, pd.Series):
        aligned = weights.reindex(tickers).fillna(0.0).astype(float)
    elif isinstance(weights, dict):
        aligned = pd.Series(weights, dtype=float).reindex(tickers).fillna(0.0)
    else:
        aligned = pd.Series(np.asarray(weights, dtype=float), index=tickers)

    if not np.isfinite(aligned).all():
        raise RuntimeError(f"{name} returned non-finite weights.")
    if (aligned < -WEIGHT_TOLERANCE).any():
        raise RuntimeError(f"{name} violates the declared long-only bounds.")
    if not np.isclose(aligned.sum(), 1.0, atol=WEIGHT_TOLERANCE):
        raise RuntimeError(f"{name} weights sum to {aligned.sum():.8f}, not one.")
    return aligned


# %% [markdown]
# 求解器封装会保留诊断信息。只有下文指定的两个固定版本库警告会在各自调用范围内屏蔽；可获取到的优化问题必须报告精确的 optimal 状态。


# %%
def assert_optimal_status(problem: cp.Problem, name: str) -> None:
    """要求可检查的 cvxpy 问题具有精确的 optimal 状态。"""
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{name} solver status is {problem.status!r}, not {cp.OPTIMAL!r}.")


CVXPY_STAR_WARNING_PATTERN = (
    r"(?s)\A\s*This use of ``\*`` has resulted in matrix multiplication\.\n"
    r"Using ``\*`` for matrix multiplication has been deprecated since CVXPY 1\.1\.\n"
    r"    Use ``\*`` for matrix-scalar and vector-scalar multiplication\.\n"
    r"    Use ``@`` for matrix-matrix and matrix-vector multiplication\.\n"
    r"    Use ``multiply`` for elementwise multiplication\.\n"
    r"This code path has been hit [0-9]+ times so far\.\s*\Z"
)
PPO_MAX_SHARPE_WARNING = (
    "max_sharpe transforms the optimization problem so additional objectives may not work "
    "as expected."
)
PPO_MAX_SHARPE_WARNING_PATTERN = (
    r"\Amax_sharpe transforms the optimization problem so additional objectives may not work "
    r"as expected\.\Z"
)


# %%
@contextmanager
def suppress_riskfolio_cvxpy_star_warning():
    """仅屏蔽固定版本 Riskfolio 产生的 cvxpy 星号乘法警告。"""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=CVXPY_STAR_WARNING_PATTERN,
            category=UserWarning,
            module=r"\Acvxpy\.expressions\.expression\Z",
        )
        yield


@contextmanager
def suppress_ppo_max_sharpe_objective_warning():
    """仅屏蔽 PPO 对有意调用正则化最大 Sharpe 优化时发出的警告。"""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=PPO_MAX_SHARPE_WARNING_PATTERN,
            category=UserWarning,
            module=r"\Apypfopt\.efficient_frontier\.efficient_frontier\Z",
        )
        yield


# %%
def run_riskfolio(operation, name: str):
    """在限定警告范围并保留 cvxpy 状态可见的条件下运行 Riskfolio。"""
    solver_statuses = []
    original_solve = cp.Problem.solve

    def solve_and_capture(problem, *args, **kwargs):
        value = original_solve(problem, *args, **kwargs)
        solver_statuses.append(problem.status)
        return value

    with (
        suppress_riskfolio_cvxpy_star_warning(),
        patch.object(cp.Problem, "solve", solve_and_capture),
    ):
        result = operation()
    if not solver_statuses:
        raise RuntimeError(f"Riskfolio exposed no solver status for {name}.")
    if any(status != cp.OPTIMAL for status in solver_statuses):
        raise RuntimeError(f"Riskfolio solver statuses for {name}: {solver_statuses}.")
    if result is None or result.empty:
        raise RuntimeError(f"Riskfolio returned no solution for {name}.")
    return result


# %% [markdown]
# 每个筛选器都指定了警告消息、类别和发出警告的模块，因此不会扩展到未明确处理的警告。若优化不收敛或其他位置出现数值警告，仍会正常报告；这正是将警告筛选器限定在如此小的范围内，而不是在整个调用期间关闭警告的原因。

# %% [markdown]
# 为 skfolio 显式提供经验估计器，避免矩的计算口径依赖默认设置。


# %%
def common_empirical_prior() -> EmpiricalPrior:
    """返回 skfolio 显式指定的算术样本矩估计器。"""
    return EmpiricalPrior(
        mu_estimator=EmpiricalMu(),
        covariance_estimator=EmpiricalCovariance(ddof=1, nearest=False),
    )


# %% [markdown]
# <a id="expected-returns--covariance"></a>
#
# ### 预期收益与协方差

# %% [markdown]
# 三个库采用的单位不同：PyPortfolioOpt 需要年化矩，而 Riskfolio-Lib 和 skfolio 接收日频矩及日频门槛，并在日频单位下优化。有效前沿统计量和评估指标的年化会由本 notebook 在下方单独完成，而非在库内部进行。先在日频单位下统一估计，再在每个库接口处换算，才能确保比较的是同一个问题，而非三个不同的估计问题。

# %%
common_mean_daily = train_returns.mean()
common_cov_daily = train_returns.cov(ddof=1)
mu = common_mean_daily * TRADING_DAYS
S = common_cov_daily * TRADING_DAYS

print(f"Expected returns range: [{mu.min():.2%}, {mu.max():.2%}]")
print(f"Covariance matrix shape: {S.shape}")

# %% [markdown]
# 仅做多的最大 Sharpe 风险资产组合至少需要一项资产的预期超额收益为正。如果不满足这一前提，所有库都会在进入各自 API 前执行相同决策：按照声明的门槛将整个组合配置为现金，并报告 `cash_precheck`，而不是调用比率优化器。这是一项经济政策，并非回退到另一个风险资产目标。


# %%
def max_sharpe_regime(expected_returns: pd.Series, risk_free_rate: float) -> str:
    """根据预先声明的规则选择风险资产优化或现金配置状态。"""
    best_excess_return = float((expected_returns - risk_free_rate).max())
    if best_excess_return <= MAX_SHARPE_EXCESS_TOLERANCE:
        return INFEASIBLE_MAX_SHARPE_POLICY
    return "optimize"


# %%
full_training_regime = max_sharpe_regime(common_mean_daily, RISK_FREE_RATE_DAILY)
if full_training_regime != "optimize":
    raise RuntimeError("The full training window requires the predeclared all-cash policy.")
print(f"Full-training Max-Sharpe regime: {full_training_regime}")

# %% [markdown]
# PyPortfolioOpt 直接暴露经典 MVO 的输入，因此最容易理解。这种简洁性有助于教学，但也意味着使用者必须明确选择收缩估计和正则化等稳健性方法。

# %% [markdown]
# <a id="max-sharpe-portfolio"></a>
#
# ### 最大 Sharpe 组合

# %%
ef = EfficientFrontier(mu, S)
weights_sharpe = ef.max_sharpe(risk_free_rate=RISK_FREE_RATE)
assert_optimal_status(ef._opt, "PPO Max Sharpe")
weights_pypfopt_sharpe = align_weights(weights_sharpe, "PPO: Max Sharpe")

# %% [markdown]
# <a id="min-volatility-portfolio"></a>
#
# ### 最低波动率组合

# %%
ef = EfficientFrontier(mu, S)
weights_minvol = ef.min_volatility()
assert_optimal_status(ef._opt, "PPO minimum volatility")
weights_pypfopt_minvol = align_weights(weights_minvol, "PPO: Min Vol")

# %% [markdown]
# <a id="cvar-optimization"></a>
#
# ### CVaR 优化

# %%
cvar = EfficientCVaR(
    mu,
    train_returns,
    beta=CVAR_CONFIDENCE,
    weight_bounds=(0.0, 1.0),
)
weights_cvar = cvar.min_cvar()
assert_optimal_status(cvar._opt, "PPO minimum CVaR")
weights_pypfopt_cvar = align_weights(weights_cvar, "PPO: Min CVaR")

# %% [markdown]
# <a id="hierarchical-risk-parity-hrp"></a>
#
# ### 层次风险平价（HRP）

# %%
hrp = HRPOpt(train_returns)
hrp.optimize(linkage_method="ward")
weights_pypfopt_hrp = align_weights(hrp.clean_weights(), "PPO: HRP")

# %% [markdown]
# <a id="covariance-shrinkage-ledoit-wolf"></a>
#
# ### 协方差收缩（Ledoit-Wolf）

# %%
# 用于获得更稳健协方差估计的收缩方法。
S_shrunk = risk_models.CovarianceShrinkage(train_prices).ledoit_wolf()

ef_shrunk = EfficientFrontier(mu, S_shrunk)
weights_shrunk = ef_shrunk.max_sharpe(risk_free_rate=RISK_FREE_RATE)
assert_optimal_status(ef_shrunk._opt, "PPO shrinkage Max Sharpe")
weights_pypfopt_shrunk = align_weights(weights_shrunk, "PPO: Shrinkage")

# %% [markdown]
# <a id="part-2-riskfolio-lib"></a>
#
# ## 第二部分：Riskfolio-Lib
#
# Riskfolio-Lib 通过一个 Portfolio 对象提供多类风险度量。

# %%
# 创建组合对象，并显式传入前面已定义的样本矩。
port = rp.Portfolio(returns=train_returns)
port.mu = common_mean_daily.to_frame().T
port.cov = common_cov_daily
port.alpha = 1 - CVAR_CONFIDENCE
port.sht = False
port.budget = 1.0
port.solvers = ["CLARABEL"]

if not np.allclose(port.mu.to_numpy().ravel(), common_mean_daily.to_numpy()):
    raise RuntimeError("Riskfolio expected returns drifted from the common daily estimator.")
if not np.allclose(port.cov.to_numpy(), common_cov_daily.to_numpy()):
    raise RuntimeError("Riskfolio covariance drifted from the common daily estimator.")

# %% [markdown]
# <a id="available-risk-measures"></a>
#
# ### 可用的风险度量
#
# 固定版本的 Riskfolio 运行环境包含多类风险度量。本 notebook 使用：
# - **基于偏差**：MV、MAD、MSV、GMD、KT、SKT。
# - **基于分位数**：CVaR、EVaR、RLVaR、WR。
# - **基于回撤**：MDD、ADD、CDaR、EDaR、RLDaR、UCI。
#
# 标准差、最大回撤和 CDaR 在此作为比率优化目标出现。CVaR 则单独处理，采用与另外两个库相同的最小风险目标。

# %% [markdown]
# <a id="max-sharpe-with-different-risk-measures"></a>
#
# ### 使用不同风险度量优化最大 Sharpe

# %%
risk_measures = {
    "MV": "Standard Deviation",
    "MDD": "Max Drawdown",
    "CDaR": "Conditional DaR",
}

riskfolio_weights = {}
for rm, name in risk_measures.items():
    result = run_riskfolio(
        lambda rm=rm: port.optimization(
            model="Classic",
            rm=rm,
            obj="Sharpe",
            rf=RISK_FREE_RATE_DAILY,
            hist=True,
        ),
        f"Max Sharpe with {name}",
    )
    weights = align_weights(result["weights"], f"RF: {name}")
    riskfolio_weights[name] = weights
    n_pos = int((weights > ACTIVE_WEIGHT_THRESHOLD).sum())
    print(f"{name}: {n_pos} positions")

# 匹配 PyPortfolioOpt 和 skfolio 的设定：仅做多、满仓，并最小化经验 CVaR。
result_cvar = run_riskfolio(
    lambda: port.optimization(
        model="Classic",
        rm="CVaR",
        obj="MinRisk",
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "minimum CVaR",
)
riskfolio_weights["Minimum CVaR"] = align_weights(result_cvar["weights"], "RF: Min CVaR")
print(
    "Minimum CVaR: "
    f"{int((riskfolio_weights['Minimum CVaR'] > ACTIVE_WEIGHT_THRESHOLD).sum())} positions"
)

# %% [markdown]
# <a id="risk-parity"></a>
#
# ### 风险平价

# %%
# 风险平价：每项资产对风险的贡献相等。
weights_rp = run_riskfolio(
    lambda: port.rp_optimization(
        model="Classic",
        rm="MV",
        rf=RISK_FREE_RATE_DAILY,
        b=None,  # 等风险贡献
        hist=True,
    ),
    "risk parity",
)
riskfolio_weights["Risk Parity"] = align_weights(weights_rp["weights"], "RF: Risk Parity")
n_pos = int((riskfolio_weights["Risk Parity"] > ACTIVE_WEIGHT_THRESHOLD).sum())
print(f"Risk Parity: {n_pos} positions")

# %% [markdown]
# <a id="efficient-frontier-comparison"></a>
#
# ### 有效前沿比较

# %%
# 计算不同风险度量下的有效前沿。
frontier_mv = run_riskfolio(
    lambda: port.efficient_frontier(
        model="Classic",
        rm="MV",
        points=FRONTIER_POINTS,
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "mean-variance frontier",
)
frontier_cvar = run_riskfolio(
    lambda: port.efficient_frontier(
        model="Classic",
        rm="CVaR",
        points=FRONTIER_POINTS,
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "CVaR frontier",
)


# 转换为可绘图的数据格式。
def frontier_to_df(frontier, mean_returns, covariance, name):
    """将 Riskfolio 有效前沿转换为包含风险与收益的 DataFrame。"""
    results = []
    mean_flat = mean_returns.values.flatten()
    for col in frontier.columns:
        w = frontier[col].values
        ret = (w @ mean_flat) * TRADING_DAYS
        vol = np.sqrt(w @ covariance @ w) * np.sqrt(TRADING_DAYS)
        results.append({"return": ret, "volatility": vol, "frontier": name})
    return pd.DataFrame(results)


cov_np = port.cov.values
ef_mv = frontier_to_df(frontier_mv, port.mu, cov_np, "Mean-Variance")
ef_cvar = frontier_to_df(frontier_cvar, port.mu, cov_np, "CVaR")

# %%
# 绘制两种有效前沿。
fig = go.Figure()

fig.add_scatter(
    x=ef_mv["volatility"],
    y=ef_mv["return"],
    mode="lines",
    name="Mean-Variance",
    line=dict(color=COLORS["blue"], width=3),
)

fig.add_scatter(
    x=ef_cvar["volatility"],
    y=ef_cvar["return"],
    mode="lines",
    name="CVaR",
    line=dict(color=COLORS["amber"], width=2, dash="dash"),
)

fig.update_layout(
    title="Mean-variance and CVaR efficient frontiers on the training window",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized expected return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
)
show_plotly_with_alt(
    fig,
    "Two efficient frontiers over the training window, mean-variance and CVaR, annualized volatility against annualized expected return, tracing similar but not identical curves.",
)

# %% [markdown]
# 两条曲线是训练期诊断，而非测试期表现。它们展示的是后续收益尚未发生时，各种风险定义认为哪些配置有效。

# %% [markdown]
# <a id="part-3-skfolio"></a>
#
# ## 第三部分：skfolio
#
# 在此考察的三个库中，skfolio 最新；它提供 sklearn 风格的 fit/predict API，并内置交叉验证和超参数调优。

# %% [markdown]
# <a id="mean-risk-optimization"></a>
#
# ### 均值-风险优化
#
# skfolio 使用兼容 sklearn 的估计器，可以放入处理流水线中。

# %%
# 使用 skfolio 优化最大 Sharpe。
model_sharpe = MeanRisk(
    objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
    risk_measure=RiskMeasure.VARIANCE,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    risk_free_rate=RISK_FREE_RATE_DAILY,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_sharpe.fit(train_returns)
assert_optimal_status(model_sharpe.problem_, "skfolio Max Sharpe")

skfolio_distribution = model_sharpe.prior_estimator_.return_distribution_
if not np.allclose(skfolio_distribution.mu, common_mean_daily.to_numpy()):
    raise RuntimeError("skfolio expected returns drifted from the common daily estimator.")
if not np.allclose(skfolio_distribution.covariance, common_cov_daily.to_numpy()):
    raise RuntimeError("skfolio covariance drifted from the common daily estimator.")

print(f"skfolio Max Sharpe - Fitted {len(model_sharpe.weights_)} assets")
weights_skfolio_sharpe = align_weights(model_sharpe.weights_, "SKF: Max Sharpe")

# %%
# 使用 skfolio 优化最小方差。
model_minvar = MeanRisk(
    objective_function=ObjectiveFunction.MINIMIZE_RISK,
    risk_measure=RiskMeasure.VARIANCE,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_minvar.fit(train_returns)
assert_optimal_status(model_minvar.problem_, "skfolio minimum variance")

weights_skfolio_minvar = align_weights(model_minvar.weights_, "SKF: Min Var")

# %%
# CVaR 优化。
model_cvar = MeanRisk(
    objective_function=ObjectiveFunction.MINIMIZE_RISK,
    risk_measure=RiskMeasure.CVAR,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    cvar_beta=CVAR_CONFIDENCE,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_cvar.fit(train_returns)
assert_optimal_status(model_cvar.problem_, "skfolio minimum CVaR")

weights_skfolio_cvar = align_weights(model_cvar.weights_, "SKF: Min CVaR")

# %% [markdown]
# <a id="independent-common-objective-checks"></a>
#
# ### 对共同目标进行独立核验
#
# 各库的参数单位和求解器封装不同。下面的独立优化会验证各接口边界处传递的仍是同一个经济问题。


# %%
def negative_common_sharpe(weights: np.ndarray) -> float:
    """计算共同的日频算术超额收益/波动率目标。"""
    excess_return = weights @ common_mean_daily.to_numpy() - RISK_FREE_RATE_DAILY
    volatility = np.sqrt(weights @ common_cov_daily.to_numpy() @ weights)
    return -float(excess_return / volatility)


common_sharpe_oracle = minimize(
    negative_common_sharpe,
    np.full(num_stocks, 1 / num_stocks),
    method="SLSQP",
    bounds=[(0.0, 1.0)] * num_stocks,
    constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
    options={"ftol": 1e-13, "maxiter": 2_000},
)
if not common_sharpe_oracle.success:
    raise RuntimeError(f"Independent Max-Sharpe oracle failed: {common_sharpe_oracle.message}")

common_sharpe_weights = {
    "PPO": weights_pypfopt_sharpe,
    "Riskfolio": riskfolio_weights["Standard Deviation"],
    "skfolio": weights_skfolio_sharpe,
}
for library, weights in common_sharpe_weights.items():
    weight_difference = float(np.max(np.abs(weights.to_numpy() - common_sharpe_oracle.x)))
    if weight_difference > COMMON_WEIGHT_TOLERANCE:
        raise RuntimeError(
            f"{library} Max-Sharpe weights differ from the common oracle by "
            f"{weight_difference:.8f}."
        )
    print(f"{library} Max-Sharpe vs independent oracle: {weight_difference:.2e}")

# %% [markdown]
# 对应的 CVaR 任务是在声明的置信水平（设置单元中的 `CVAR_CONFIDENCE`）下最小化历史损失尾部；权重为仅做多且总和为1，不设收益目标或比率目标。

# %%
# 最小经验 CVaR 可以表示为关于权重、VaR 阈值和尾部松弛变量的线性规划。
training_scenarios = train_returns.to_numpy()
n_scenarios = len(training_scenarios)
tail_coefficient = 1 / ((1 - CVAR_CONFIDENCE) * n_scenarios)
cvar_objective = np.r_[
    np.zeros(num_stocks),
    1.0,
    np.full(n_scenarios, tail_coefficient),
]
cvar_inequality = np.hstack(
    [
        -training_scenarios,
        -np.ones((n_scenarios, 1)),
        -np.eye(n_scenarios),
    ]
)
cvar_oracle = linprog(
    cvar_objective,
    A_ub=cvar_inequality,
    b_ub=np.zeros(n_scenarios),
    A_eq=np.r_[np.ones(num_stocks), np.zeros(1 + n_scenarios)][None, :],
    b_eq=np.array([1.0]),
    bounds=[(0.0, 1.0)] * num_stocks + [(None, None)] + [(0.0, None)] * n_scenarios,
    method="highs",
)
if not cvar_oracle.success:
    raise RuntimeError(f"Independent minimum-CVaR oracle failed: {cvar_oracle.message}")


# %%
def empirical_cvar(weights: pd.Series) -> float:
    """计算独立线性规划所优化的同一历史损失 CVaR。"""
    losses = -(training_scenarios @ weights.to_numpy())
    threshold = np.quantile(losses, CVAR_CONFIDENCE, method="lower")
    return float(threshold + tail_coefficient * np.maximum(losses - threshold, 0).sum())


common_cvar_weights = {
    "PPO": weights_pypfopt_cvar,
    "Riskfolio": riskfolio_weights["Minimum CVaR"],
    "skfolio": weights_skfolio_cvar,
}
for library, weights in common_cvar_weights.items():
    objective_gap = empirical_cvar(weights) - cvar_oracle.fun
    if objective_gap > COMMON_OBJECTIVE_TOLERANCE:
        raise RuntimeError(
            f"{library} minimum-CVaR objective exceeds the common oracle by {objective_gap:.8e}."
        )
    print(f"{library} minimum-CVaR objective gap: {objective_gap:.2e}")

# %% [markdown]
# <a id="hierarchical-risk-parity"></a>
#
# ### 层次风险平价

# %%
# 使用 skfolio 计算 HRP。
model_hrp = HierarchicalRiskParity(
    risk_measure=RiskMeasure.VARIANCE,
    distance_estimator=PearsonDistance(),
    hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.WARD),
)
model_hrp.fit(train_returns)

weights_skfolio_hrp = align_weights(model_hrp.weights_, "SKF: HRP")

# %% [markdown]
# <a id="sklearn-integration-walk-forward-cross-validation"></a>
#
# ### sklearn 集成：向前滚动交叉验证
#
# skfolio 的一项主要优势是原生兼容 sklearn，包括内置的向前滚动交叉验证和组合清除式交叉验证。这里在每折拟合之前都会应用相同的最大 Sharpe 可行性策略。

# %%
# 向前滚动交叉验证：使用一个交易年进行拟合，再用一个季度进行验证。
CV_TRAIN_SIZE = 252
CV_TEST_SIZE = 63
cv = WalkForward(train_size=CV_TRAIN_SIZE, test_size=CV_TEST_SIZE)
n_splits = cv.get_n_splits(train_returns)
print(
    f"Training-only walk-forward CV: {n_splits} splits "
    f"({CV_TRAIN_SIZE}d fit / {CV_TEST_SIZE}d validation)"
)
fold_records = []

# %% [markdown]
# 可行的折使用未经改动的最大 Sharpe 估计器，并要求求解器状态为精确 optimal。不可行的折则按声明的门槛持有现金，不调用比率求解器；所用利率就是设置区块中打印的利率。

# %%
for fold, (train_indices, test_indices) in enumerate(cv.split(train_returns)):
    fold_train = train_returns.iloc[train_indices]
    fold_test = train_returns.iloc[test_indices]
    regime = max_sharpe_regime(fold_train.mean(), RISK_FREE_RATE_DAILY)

    if regime == "cash":
        fold_returns = np.full(len(fold_test), RISK_FREE_RATE_DAILY)
        solver_status = "cash_precheck"
        active_positions = 0
    else:
        fold_model = clone(model_sharpe).fit(fold_train)
        assert_optimal_status(fold_model.problem_, f"skfolio fold {fold} Max Sharpe")
        fold_returns = fold_test.to_numpy() @ fold_model.weights_
        solver_status = fold_model.problem_.status
        active_positions = int((np.abs(fold_model.weights_) > ACTIVE_WEIGHT_THRESHOLD).sum())

    fold_volatility = float(np.std(fold_returns, ddof=1))
    fold_sharpe = (
        None
        if fold_volatility <= np.finfo(float).eps
        else float(
            np.mean(fold_returns - RISK_FREE_RATE_DAILY) / fold_volatility * np.sqrt(TRADING_DAYS)
        )
    )
    fold_records.append(
        {
            "fold": fold,
            "regime": regime,
            "solver_status": solver_status,
            "active_positions": active_positions,
            "annual_return": float(np.mean(fold_returns) * TRADING_DAYS),
            "annual_sharpe": fold_sharpe,
        }
    )

# %%
fold_summary = pl.DataFrame(fold_records)
cash_folds = fold_summary.filter(pl.col("regime") == "cash").height
if cash_folds == 0:
    raise RuntimeError("The walk-forward oracle did not exercise the predeclared cash policy.")
print(f"\nWalk-forward regimes: {n_splits - cash_folds} optimized, {cash_folds} cash")
fold_summary

# %% [markdown]
# 此演示完全位于训练窗口内。现金行明确表示根据所声明门槛作出的可行性决定；优化结果行则展示求解器状态和配置广度。

# %%
portfolios_skf = {
    "Max Sharpe": weights_skfolio_sharpe,
    "Min Variance": weights_skfolio_minvar,
    "Min CVaR": weights_skfolio_cvar,
    "HRP": weights_skfolio_hrp,
}

skfolio_summary = pl.DataFrame(
    [
        {
            "portfolio": name,
            "positions": int((weights.abs() > ACTIVE_WEIGHT_THRESHOLD).sum()),
            "max_weight": float(weights.max()),
        }
        for name, weights in portfolios_skf.items()
    ]
)
skfolio_summary

# %% [markdown]
# 这些汇总行可用于快速检查实现：如果某个模型持续产生高度集中的组合，它可能使用了与其他模型相同的目标，但实际行为却大不相同。

# %% [markdown]
# <a id="part-4-the-fourteen-allocations-and-the-equal-weight-benchmark-on-the-test-window"></a>
#
# ## 第四部分：测试窗口上的14种配置与等权基准
#
# 上述每种配置都在训练面板上拟合，现在已冻结。使用相同的后续收益为它们统一评分，才能将目标不同与 API 不同区分开来：若两个库求解同一问题，它们应得到相同结果；若没有，原因应是默认设置不同，而非方法不同。

# %%
# 收集所有组合权重。
all_portfolios = {
    # PyPortfolioOpt 配置
    "PPO: Max Sharpe": weights_pypfopt_sharpe,
    "PPO: Min Vol": weights_pypfopt_minvol,
    "PPO: Min CVaR": weights_pypfopt_cvar,
    "PPO: HRP": weights_pypfopt_hrp,
    "PPO: Shrinkage": weights_pypfopt_shrunk,
    # Riskfolio-Lib 配置
    "RF: Std Dev": riskfolio_weights["Standard Deviation"],
    "RF: Min CVaR": riskfolio_weights["Minimum CVaR"],
    "RF: Max DD": riskfolio_weights["Max Drawdown"],
    "RF: Conditional DaR": riskfolio_weights["Conditional DaR"],
    "RF: Risk Parity": riskfolio_weights["Risk Parity"],
    # skfolio 配置
    "SKF: Max Sharpe": weights_skfolio_sharpe,
    "SKF: Min Var": weights_skfolio_minvar,
    "SKF: Min CVaR": weights_skfolio_cvar,
    "SKF: HRP": weights_skfolio_hrp,
    # 基准
    "Equal Weight": pd.Series(1 / num_stocks, index=tickers),
}

# %%
# 计算每种策略的组合收益。
test_returns_np = test_returns.values
test_dates = test_returns.index.tolist()

portfolio_returns = {}
for name, weights in all_portfolios.items():
    portfolio_returns[name] = test_returns_np @ weights.reindex(tickers).values

# %% [markdown]
# <a id="risk-and-return-over-the-test-window"></a>
#
# ### 测试窗口上的风险与收益

# %%
# 使用 PortfolioAnalysis 进行全面评估。
evaluation_results = []

for name, pf_returns in portfolio_returns.items():
    pa = PortfolioAnalysis(
        returns=pl.Series("returns", pf_returns),
        dates=pl.Series("timestamp", test_dates),
        risk_free=RISK_FREE_RATE,
        periods_per_year=TRADING_DAYS,
    )

    metrics = pa.compute_summary_stats()

    evaluation_results.append(
        {
            "portfolio": name,
            "library": name.split(":", maxsplit=1)[0] if ":" in name else "Benchmark",
            "annual_return": metrics.annual_return,
            "annual_volatility": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "calmar": metrics.calmar_ratio,
            "max_drawdown": metrics.max_drawdown,
            "var_95": metrics.var_95,
            "cvar_95": metrics.cvar_95,
            "win_rate": metrics.win_rate,
        }
    )

eval_df = pl.DataFrame(evaluation_results).sort("sharpe", descending=True)
eval_df

# %% [markdown]
# 这些指标描述的是冻结配置在后续收益上的表现。它们可用于比较实现方式，但一次历史测试不足以成为永久选择某种实现的依据。

# %% [markdown]
# <a id="what-one-of-them-costs-to-hold"></a>
#
# ### 持有其中一种配置的成本
#
# 向量化矩阵乘法有助于在相同假设下比较优化器。为了将该比较与可部署的执行过程衔接起来，再将其中一个优化组合通过 Engine 重放。

# %% [markdown]
# 对照桥中的策略每天都会恢复到相同的冻结目标权重。引擎在不改变配置策略的情况下，加入下一根柱成交时序、滑点和佣金。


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
# 根据选定的库组合和价格面板构建引擎输入。
bridge_name = "PPO: Max Sharpe"
engine_target_weights = {
    ticker: float(weight)
    for ticker, weight in all_portfolios[bridge_name].items()
    if abs(float(weight)) > 1e-8
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())

test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .drop_nulls()
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)

# %%
# 运行考虑执行过程的模拟并收集日收益。
engine = Engine(
    feed=DataFeed(prices_df=test_prices_long),
    strategy=DailyTargetWeightStrategy(engine_target_weights, allow_short=allow_short_engine),
    config=BacktestConfig(
        initial_cash=100_000.0,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=COMMISSION_RATE,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=SLIPPAGE_RATE,
        allow_short_selling=allow_short_engine,
    ),
)

engine_daily = (
    engine.run()
    .to_daily_pnl()
    .select(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("return_pct").alias("engine_return"),
    )
)
# 在测试期的第一个收益时段，NEXT_BAR 尚未持有目标头寸。应从两条路径中都排除该预热观测值，然后要求两者评分日期集合完全一致且一一对应。
warmup_timestamp = pl.Series("timestamp", [test_dates[0]]).cast(pl.Datetime("us")).item()
vectorized_daily = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates[1:]).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_name][1:],
    }
)
engine_scored = engine_daily.filter(pl.col("timestamp") > warmup_timestamp).sort("timestamp")

if engine_scored["timestamp"].to_list() != vectorized_daily["timestamp"].to_list():
    raise RuntimeError("Engine and vectorized bridge do not contain identical scored bars.")

# %%
# 在已断言一致的共同日期集合上比较向量化结果和引擎结果。
bridge = (
    vectorized_daily.join(engine_scored, on="timestamp", how="inner", validate="1:1")
    .drop_nulls(["vectorized_return", "engine_return"])
    .sort("timestamp")
)
if bridge.height != len(test_dates) - 1:
    raise RuntimeError("Execution bridge lost rows after the matched-bar assertion.")

vec_pa = PortfolioAnalysis(
    returns=bridge["vectorized_return"],
    dates=bridge["timestamp"],
    risk_free=RISK_FREE_RATE,
    periods_per_year=TRADING_DAYS,
)
eng_pa = PortfolioAnalysis(
    returns=bridge["engine_return"],
    dates=bridge["timestamp"],
    risk_free=RISK_FREE_RATE,
    periods_per_year=TRADING_DAYS,
)
vec_stats = vec_pa.compute_summary_stats()
eng_stats = eng_pa.compute_summary_stats()

print(f"Execution bridge ({bridge_name}):")
print(
    f"  Matched bars={bridge.height}, "
    f"window={bridge['timestamp'].min().date()} to {bridge['timestamp'].max().date()}"
)
print(
    f"  Vectorized Sharpe={vec_stats.sharpe_ratio:.3f}, Engine Sharpe={eng_stats.sharpe_ratio:.3f}"
)
print(f"  Vectorized MaxDD={vec_stats.max_drawdown:.2%}, Engine MaxDD={eng_stats.max_drawdown:.2%}")

# %% [markdown]
# 测试期的首个收益是明确的 NEXT_BAR 预热区间，已从两条评分路径中排除。因此，对照桥中的每个观测值在向量化路径和 Engine 路径中都有此前的目标敞口；剩余差距体现的是相同柱上的成交和声明成本。

# %% [markdown]
# <a id="growth-paths-of-the-comparable-implementations"></a>
#
# ### 可比较实现的增长路径
#
# 增长图聚焦可比较的最大 Sharpe 实现及等权基准。展示四条线既能保留跨库比较，又可避免15行图例遮挡信息。

# %%
growth_methods = ["PPO: Max Sharpe", "RF: Std Dev", "SKF: Max Sharpe", "Equal Weight"]
growth_colors = {
    "PPO: Max Sharpe": COLORS["blue"],
    "RF: Std Dev": COLORS["amber"],
    "SKF: Max Sharpe": COLORS["copper"],
    "Equal Weight": COLORS["neutral"],
}
cumulative_growth = {name: np.cumprod(1 + portfolio_returns[name]) for name in growth_methods}

fig = go.Figure()
for name in growth_methods:
    fig.add_scatter(
        # 使用 datetime64 而非索引中的 pandas Timestamp：静态图像输出器需要和交互图一起渲染此图，但无法序列化 Timestamp。
        x=np.asarray(test_dates, dtype="datetime64[ns]"),
        y=cumulative_growth[name],
        mode="lines",
        name=name,
        line=dict(
            color=growth_colors[name],
            # 基准只作为背景参照，因此使用中性色虚线；三个优化路径的线宽相同，因为它们都不是单独的分析对象。
            width=2,
            dash="dash" if name == "Equal Weight" else "solid",
        ),
    )

fig.update_layout(
    title="Three libraries solving one problem, against equal weight",
    xaxis_title="Test timestamp",
    yaxis_title="Growth of $1 (multiple)",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths over the test window: the three libraries' "
    "maximum-Sharpe allocations lie on top of one another so only the last drawn is "
    "visible, and the dashed equal-weight benchmark runs above them for most of the window.",
)

# %% [markdown]
# 风险收益图保留所有配置，但颜色仅用于区分库。悬停标签显示优化器名称，从而避免使用15种颜色的图例。

# %%
eval_pd = eval_df.to_pandas()
library_order = ["PPO", "RF", "SKF", "Benchmark"]
library_colors = dict(zip(library_order, ml4t_palette(4, categorical=True), strict=True))
top_row = eval_df.row(0, named=True)
print(
    f"Highest test Sharpe: {top_row['portfolio']} at {top_row['sharpe']:.3f}, "
    f"annualized return {top_row['annual_return']:.1%} at {top_row['annual_volatility']:.1%} "
    "volatility"
)

fig = go.Figure()
for library in library_order:
    subset = eval_pd.loc[eval_pd["library"] == library]
    fig.add_scatter(
        x=subset["annual_volatility"],
        y=subset["annual_return"],
        mode="markers",
        name=library,
        text=subset["portfolio"],
        customdata=subset[["sharpe", "max_drawdown"]],
        marker=dict(color=library_colors[library], size=11, line=dict(width=1)),
        hovertemplate=(
            "%{text}<br>Annual return=%{y:.1%}<br>Annual volatility=%{x:.1%}"
            "<br>Sharpe=%{customdata[0]:.2f}<br>Max drawdown=%{customdata[1]:.1%}<extra></extra>"
        ),
    )

fig.update_layout(
    title="Risk and return by library, fourteen allocations and the benchmark",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
)
show_plotly_with_alt(
    fig,
    "Scatter of fourteen frozen allocations plus the equal-weight benchmark, annualized volatility against annualized return, coloured by library, with several points from different libraries falling on top of each other.",
)

# %% [markdown]
# 点位重叠时，说明 API 选择的影响可能小于优化目标的影响。该图报告的是一次历史测试，而仅在训练窗口中进行的向前滚动练习则提供稳定性背景。

# %% [markdown]
# 排名热力图可以比较不同指标，而不假装它们的原始尺度彼此一致。所有列中，排名越高越好，包括数值越不负越好的损失类指标。

# %%
metrics_cols = ["sharpe", "sortino", "calmar", "max_drawdown", "var_95"]
metric_labels = ["Sharpe", "Sortino", "Calmar", "Max drawdown", "VaR 95%"]
heatmap_data = eval_pd.set_index("portfolio")[metrics_cols]
ranked = heatmap_data.rank(axis=0)
mean_rank = ranked.mean(axis=1).sort_values(ascending=False)
print("Highest and lowest mean rank across the five metrics:")
print(f"  {mean_rank.index[0]}: {mean_rank.iloc[0]:.1f}")
print(f"  {mean_rank.index[-1]}: {mean_rank.iloc[-1]:.1f}")

fig = go.Figure(
    data=go.Heatmap(
        z=ranked.values,
        x=metric_labels,
        y=ranked.index,
        text=np.rint(ranked.values).astype(int),
        texttemplate="%{text}",
        colorscale=[
            [0, COLORS["bg_light"]],
            [0.5, COLORS["blue_light"]],
            [1, COLORS["blue"]],
        ],
        zmin=1,
        zmax=len(ranked),
        colorbar=dict(title="Rank<br>(higher is better)"),
        hovertemplate="%{y}<br>%{x}: rank %{z:.0f}<extra></extra>",
    )
)
fig.update_layout(
    title="Ranks across five test metrics, one row per allocation",
    xaxis_title="Test metric",
    height=620,
    margin=dict(l=150, r=80, t=90, b=60),
)
show_plotly_with_alt(
    fig,
    "Heatmap of rank across five test metrics, one row per allocation and one column per metric, each cell labelled with its rank and shaded so higher ranks are darker.",
)

# %% [markdown]
# 在每列中都排名居中的配置，与只在一列中排名第一、在其他列中排名最后的配置并不相同；热力图能直观呈现这一点。它仍然只是本测试期的诊断结果，而非第二轮选择。

# %% [markdown]
# <a id="weight-distribution-comparison"></a>
#
# ### 权重分布比较

# %%
concentration_stats = []

for name, weights in all_portfolios.items():
    values = weights.reindex(tickers).to_numpy()
    n_positions = int((np.abs(values) > ACTIVE_WEIGHT_THRESHOLD).sum())
    max_weight = float(np.max(values))
    top5_weight = float(np.sort(values)[-5:].sum())
    hhi = float((values**2).sum())

    concentration_stats.append(
        {
            "portfolio": name,
            "positions": n_positions,
            "max_weight": max_weight,
            "top5_weight": top5_weight,
            "hhi": hhi,
        }
    )

conc_df = pl.DataFrame(concentration_stats).sort("hhi", descending=True)
conc_df

# %% [markdown]
# HHI 将肉眼观察到的集中度转化为可比较的统计量。数值接近等权参考值表示分散程度较高；数值越大则表明越依赖少数单一资产。

# %% [markdown]
# <a id="how-much-each-allocation-depends-on-one-name"></a>
#
# ### 各配置对单项资产的依赖程度

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    horizontal_spacing=0.08,
    subplot_titles=["Active positions", "Herfindahl-Hirschman index"],
)
portfolios = conc_df["portfolio"].to_list()
equal_weight_hhi = 1 / num_stocks
least_concentrated = (
    conc_df.filter(pl.col("portfolio") != "Equal Weight").sort("hhi").row(0, named=True)
)
print(
    f"Across {num_stocks} funds, no long-only fully-invested portfolio can have an HHI below "
    f"equal weight's {equal_weight_hhi:.3f}. The least concentrated optimized allocation is "
    f"{least_concentrated['portfolio']} at {least_concentrated['hhi']:.3f}, holding "
    f"{least_concentrated['positions']} positions."
)

# %% [markdown]
# 水平条形图使所有组合标签都易于阅读。第二个面板将等权 HHI 作为参照，而不是把基准视为另一种优化方法。

# %%
fig.add_bar(
    x=conc_df["positions"].to_list(),
    y=portfolios,
    orientation="h",
    name="Positions",
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)

fig.add_bar(
    x=conc_df["hhi"].to_list(),
    y=portfolios,
    orientation="h",
    name="HHI",
    marker_color=COLORS["amber"],
    row=1,
    col=2,
)

fig.add_vline(
    x=equal_weight_hhi,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"EW reference {equal_weight_hhi:.3f}",
    annotation_position="bottom right",
    row=1,
    col=2,
)

fig.update_layout(
    title="Position count and concentration, against the equal-weight reference",
    height=600,
    showlegend=False,
    margin=dict(l=150, r=40, t=100, b=60),
)
fig.update_xaxes(title_text="Count", row=1, col=1, rangemode="tozero")
fig.update_xaxes(title_text="HHI (0 to 1)", row=1, col=2, rangemode="tozero")
show_plotly_with_alt(
    fig,
    "Two horizontal-bar panels, one row per allocation: active position count on the left and the Herfindahl-Hirschman index on the right, with a dashed line marking the equal-weight index.",
)

# %% [markdown]
# <a id="part-5-practical-considerations"></a>
#
# ## 第五部分：实践考量
#
# PyPortfolioOpt 会直接暴露目标惩罚项。对两组匹配方案进行比较，可以看到换手惩罚如何改变交易距离、L2 正则化如何改变最大 Sharpe 组合的持仓广度。该库会警告，这种有意的目标组合使用了经过变换的公式；下方只对正则化调用产生的这条特定警告进行过滤。

# %%
ef = EfficientFrontier(mu, S)
initial_weights = np.full(num_stocks, 1 / num_stocks)
ef.add_objective(
    objective_functions.transaction_cost,
    w_prev=initial_weights,
    k=TRANSACTION_COST_PENALTY,
)
weights_with_cost = align_weights(ef.min_volatility(), "PPO: Min Vol with turnover penalty")
assert_optimal_status(ef._opt, "PPO minimum volatility with turnover penalty")

ef_no_cost = EfficientFrontier(mu, S)
weights_no_cost = align_weights(ef_no_cost.min_volatility(), "PPO: Min Vol without penalty")
assert_optimal_status(ef_no_cost._opt, "PPO minimum volatility without penalty")

turnover_with = np.abs(weights_with_cost.values - initial_weights).sum()
turnover_without = np.abs(weights_no_cost.values - initial_weights).sum()
turnover_reduction = 1 - turnover_with / turnover_without

ef_sharpe_unregularized = EfficientFrontier(mu, S)
weights_sharpe_unregularized = align_weights(
    ef_sharpe_unregularized.max_sharpe(risk_free_rate=RISK_FREE_RATE),
    "PPO: Unregularized Max Sharpe",
)
assert_optimal_status(ef_sharpe_unregularized._opt, "PPO unregularized Max Sharpe")

ef_reg = EfficientFrontier(mu, S)
ef_reg.add_objective(objective_functions.L2_reg, gamma=L2_GAMMA)
with suppress_ppo_max_sharpe_objective_warning():
    weights_regularized = align_weights(
        ef_reg.max_sharpe(risk_free_rate=RISK_FREE_RATE),
        "PPO: Regularized Max Sharpe",
    )
assert_optimal_status(ef_reg._opt, "PPO regularized Max Sharpe")
unregularized_positions = int((weights_sharpe_unregularized > ACTIVE_WEIGHT_THRESHOLD).sum())
regularized_positions = int((weights_regularized > ACTIVE_WEIGHT_THRESHOLD).sum())

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Turnover from equal weight", "Active Max-Sharpe positions"],
)
fig.add_bar(
    x=["No penalty", "Turnover penalty"],
    y=[turnover_without, turnover_with],
    marker_color=[COLORS["neutral"], COLORS["blue"]],
    showlegend=False,
    row=1,
    col=1,
)
fig.add_bar(
    x=["Unregularized", "L2 regularized"],
    y=[unregularized_positions, regularized_positions],
    marker_color=[COLORS["neutral"], COLORS["amber"]],
    showlegend=False,
    row=1,
    col=2,
)
fig.update_layout(
    title="What the turnover penalty and the L2 penalty each change",
    height=430,
)
fig.update_yaxes(title_text="One-way turnover", tickformat=".0%", rangemode="tozero", row=1, col=1)
fig.update_yaxes(
    title_text=f"Positions above {ACTIVE_WEIGHT_THRESHOLD:.1%}",
    rangemode="tozero",
    row=1,
    col=2,
)
show_plotly_with_alt(
    fig,
    "Two bar panels: one-way turnover from equal weight with and without the turnover penalty, and the active position count of the maximum-Sharpe solution with and without L2 regularization.",
)

# %% [markdown]
# <a id="api-ergonomics-comparison"></a>
#
# ## API 易用性比较
#
# 在相同训练和测试窗口中使用三个库，可以了解各自工作流的优势，而不把某一期排名视为永久结果：
#
# **PyPortfolioOpt** 对标准任务提供最直观的 API。创建 `EfficientFrontier`、调用 `max_sharpe()` 并查看 `portfolio_performance()`，只需很少的样板代码。它内置的目标惩罚项使换手和正则化实验能够被明确表达。
#
# **Riskfolio-Lib** 通过单个 `Portfolio` 对象提供多类风险度量。`optimization()` 方法接受风险度量的字符串代码（`"MV"`、`"CVaR"`、`"MDD"`），便于以编程方式扫描多个目标并比较训练期有效前沿。
#
# **skfolio** 的优势在于 ML 集成。模型是遵循 `fit()` / `predict()` 接口语义的 sklearn 估计器，因此无需适配器即可放入 `Pipeline`、`GridSearchCV` 和向前滚动交叉验证。当组合构建只是更大型 ML 工作流中的一个环节时，这是显著优势。
#
# | 标准 | PyPortfolioOpt | Riskfolio-Lib | skfolio |
# |-----------|----------------|---------------|---------|
# | 优化器对象工作流 | 原生支持 | Portfolio 对象 | 估计器对象 |
# | 多类风险指标 | 部分类别 | 统一接口 | 部分估计器 |
# | ML 工作流集成 | 手动 | 手动 | 原生 sklearn 风格 |
# | 交叉验证 | 手动 | 手动 | 内置（WalkForward、CPCV） |
# | 目标惩罚项 | 原生支持 | 通过模型设置 | 通过约束/设置 |

# %% [markdown]
# <a id="what-the-four-comparisons-produced"></a>
#
# ## 四项比较的结果
#
# 四个数值总结了本 notebook 的比较，每个数值都回答了上文提出的一个问题。

# %%
ppo_test_sharpe = float(eval_df.filter(pl.col("portfolio") == "PPO: Max Sharpe")["sharpe"].item())
skfolio_test_sharpe = float(
    eval_df.filter(pl.col("portfolio") == "SKF: Max Sharpe")["sharpe"].item()
)
max_sharpe_test_gap = abs(ppo_test_sharpe - skfolio_test_sharpe)
print("Two libraries, one Max-Sharpe problem, frozen test window:")
print(f"  PyPortfolioOpt {ppo_test_sharpe:.6f}   skfolio {skfolio_test_sharpe:.6f}")
print(f"  absolute gap   {max_sharpe_test_gap:.6f}")
print("\nThe same allocation, vectorized and through the engine:")
print(
    f"  Sharpe {vec_stats.sharpe_ratio:.3f} -> {eng_stats.sharpe_ratio:.3f} at "
    f"{COMMISSION_RATE * 1e4:.0f} bp commission and {SLIPPAGE_RATE * 1e4:.0f} bp slippage"
)
print("\nWhat the two declared penalties change:")
print(f"  turnover penalty: one-way trading distance {turnover_without:.1%} -> {turnover_with:.1%}")
print(
    f"  L2 penalty of {L2_GAMMA:.1f}: active positions "
    f"{unregularized_positions} -> {regularized_positions}"
)

# %%
display(
    Markdown(
        "PyPortfolioOpt and skfolio, given the same moments, the same hurdle and the same "
        "long-only budget constraint, land within "
        f"**{max_sharpe_test_gap:.6f}** of each other on the test Sharpe ratio."
    )
)

# %% [markdown] tags=["results"]
# 第一组是本 notebook 重点要得出的结果：两个库之间的差距在求解器容差范围内，而非逐位完全相同。这正是要说明的重点：API 不等于方法；若两个库在某个问题上出现显著差异，原因是默认设置不同，而非数学方法不同。
#
# 另外三个数值说明比较中仍有哪些因素未涵盖。将一种配置送入执行引擎后，Sharpe 会发生变化；这一变化同时来自执行时序、成交和成本：引擎在下一根柱成交，因此评分日期相同并不意味着其敞口与向量化计算完全相同。要单独测量声明的佣金和滑点，需要运行两次其他条件完全相同的引擎，一次设置为零成本。换手惩罚会减少交易距离，L2 惩罚会增加持仓数量——两者都是目标项，因此属于读者自行作出的选择，而非库的固有属性。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **三个 API 求解同一目标时，面对的是同一个问题，检查依据是算术结果。** 只需估计一次各项矩，并在每个库的接口边界进行单位转换，匹配的目标就会在求解器容差范围内得到一致结果。差距若超过该范围，就值得检查默认设置是否不同。
# 2. **这些库的区别在工作流，而非答案。** 优化器对象、涵盖多种风险指标的单一组合对象，以及能够直接放入流水线的 sklearn 估计器，分别适用于不同研究问题。应根据配置步骤在整体流程中的位置选择。
# 3. **惩罚项属于目标的一部分，也会改变答案。** 换手惩罚和 L2 正则化都会改变结果；能够显式设置这些项目的库，会把原本隐含的取舍变为明确选择。
# 4. **集中度需要量化。** Herfindahl 指数将“看起来很集中”转换为可比较的数值，可用于比较14种配置并与等权基准对照。
# 5. **单个测试窗口上的排名只描述该窗口。** 此处的所有配置都被冻结并且只评分一次；没有根据结果重新调参，也没有估计更换划分后排名会如何变化。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 一个训练窗口、一个测试窗口，以及一个由当前仍存在的基金构成的固定投资范围。若更改划分日期，14种配置都需要重新拟合。
# - 使用的是 `ml4t` 镜像中固定的库版本。不同版本的功能范围和默认设置会变化，而工作流比较是本 notebook 中较不易过时的部分。
# - 14种配置中只有一种通过执行引擎运行，其余配置均按毛收益进行比较，因此表格排名的是纸面组合。
# - 向前滚动交叉验证在训练窗口内进行，仅作为稳定性演示。每折的验证观测都从该折自身的拟合数据中留出，但它们并非额外的独立测试集：所有这些观测仍位于训练窗口内，下方测试窗口则完全未参与验证。
#
# **下一步**：[`09_allocator_comparison`](09_allocator_comparison.ipynb) 将加入明确的估计风险控制，进一步扩展比较。
#
# **书中对应内容**：第17.7节介绍受控配置器比较框架。
