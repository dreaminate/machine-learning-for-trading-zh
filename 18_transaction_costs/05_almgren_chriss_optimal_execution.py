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
# <a id="almgren-chriss-optimal-execution"></a>
#
# # Almgren-Chriss 最优执行
#
# **Docker 镜像**：`ml4t`
#
# 上一 notebook 中的计划都预先固定，并根据其对当日均价的跟踪程度评分。本 notebook 提出另一个问题：交易越快，价格冲击成本越高；交易越慢，持仓暴露于市场的时间越长。什么计划最能平衡两者？交易者又该如何表达自己更担心哪一类成本？
#
# **实施差额**基准使这一问题有了明确的定义。它以**到达价格**衡量执行效果，即作出交易决策时的价格。在这一基准下，若价格下跌时仍有持仓未卖出，就会产生实际损失；因此，缓慢交易是一种风险，而非优点。
#
# Almgren 和 Chriss（2001）给出了该问题的闭式解。本 notebook 实现这一解，描绘不被其他计划支配的计划集合，并在多条价格路径上模拟各计划的成本。
#
# **学习目标**
# - 说明执行计划需要权衡的两类成本，并指出哪一类会随交易速度增加
# - 根据给定的时机风险厌恶程度计算 Almgren-Chriss 轨迹，并将所得计划解读为清算半衰期，而非抽象参数
# - 描绘有效前沿，并说明沿前沿移动会获得什么、付出什么
# - 区分执行计划能够控制和无法控制的成本部分
# - 在配对模拟价格路径上比较计划，避免比较结果受到抽样噪声影响
# - 解读交易成本报告，并指出其中哪些数据是测量值、哪些是假设值
#
# **书中对应内容：**第18章第18.6节
#
# **前置条件：**阅读 [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb)
# 了解基准计划，并阅读
# [`03_market_impact_calibration`](03_market_impact_calibration.ipynb)
# 了解价格冲击输入的实证解释。

# %% [markdown]
# <a id="the-optimal-execution-problem"></a>
#
# ## 最优执行问题
#
# 卖出持仓时会面临两种方向相反的成本：
#
# 1. **市场冲击。** 每卖出一股都会略微压低价格；在更短时间内加快卖出，会造成更大冲击。一次性卖出全部持仓所承担的冲击最大。
# 2. **时机风险。** 尚未卖出的持仓仍会受到之后市场走势的影响。将卖出分散到一周内，意味着在逐渐缩小的持仓上承担一周的价格不确定性。
#
# 加快交易会降低第二种成本，却会提高第一种成本。没有任何计划能同时将两者最小化，因此不存在唯一的正确答案；只有一组计划，其中降低一种成本需要接受另一种成本上升，交易者需从中选择一个位置。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %%
"""Almgren-Chriss 最优执行：有效前沿、最优轨迹与交易成本分析。"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_RISK_AVERSIONS = 100
SEED = 42
N_SIMULATIONS = 1000
TRAJECTORY_RISK_AVERSIONS = [0.0, 1e-8, 1e-7, 1e-6, 1e-5]
FRONTIER_LOG10_RANGE = (-9, -5)
SIMULATION_RISK_AVERSIONS = [0.0, 1e-7, 1e-6]
REPORT_START = datetime(2021, 10, 1, 9, 30)
REPORT_INTERVAL_MINUTES = 15

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `TRAJECTORY_RISK_AVERSIONS` 指定要同时绘制计划的 $\lambda$ 值，`FRONTIER_LOG10_RANGE` 界定生成前沿时的扫描范围。$\lambda$ 没有自然尺度：它将以美元平方计的方差转换为美元，因此数值大小取决于持仓规模和价格。这里选择的范围能够让当前持仓下的计划出现明显变化；图表按清算半衰期标注计划，该指标不受这些单位影响。
# - `N_RISK_AVERSIONS` 决定有效前沿的采样密度，只影响曲线看起来有多平滑。
# - `N_SIMULATIONS` 表示每个计划模拟的价格路径数量。该值必须为偶数，因为路径成镜像配对生成，使平均价格冲击恰好为零，从而让每个计划的模拟均值恰好等于其解析期望成本，而不只是接近该值。
# - `SIMULATION_RISK_AVERSIONS` 选择要纳入模拟的三个计划。

# %% [markdown]
# <a id="part-1-model-setup"></a>
#
# ## Part 1：模型设置
#
# <a id="price-dynamics"></a>
#
# ### 价格动态
#
# 对于卖出计划，未受影响的价格按下式变化：
# $$S_k = S_{k-1} - \gamma n_k + \sigma_P \tau^{1/2} \xi_k$$
#
# 其中：
# - $S_k$ = 第 $k$ 期后的价格
# - $\sigma_P = S_0\sigma/\sqrt{252}$ = 以美元计的日价格波动率
# - $\tau$ = 时间步长
# - $\xi_k \sim N(0,1)$ = 随机冲击
# - $\gamma n_k$ = 卖出 $n_k$ 股造成的永久价格冲击
#
# <a id="impact-functions"></a>
#
# ### 价格冲击函数
#
# **永久冲击**（信息效应）：
# $$g(n) = \gamma n$$
#
# **暂时冲击**（流动性效应）：
# $$h(n) = \epsilon \, \text{sign}(n) + \eta \frac{n}{\tau}$$
#
# 两种冲击的区别在于订单停止后的变化。**永久冲击**会持续存在：市场得知有人卖出后，会下调对资产价值的判断，之后每笔交易都按更低价格成交。**暂时冲击**是立即要求流动性所付出的额外让价；压力消失后它会衰减，因此只计入造成该冲击的切片，不会转嫁给其他切片。
#
# 模拟卖出价格会扣除半点差、全部暂时冲击，以及该切片自身永久冲击的一半。采用一半是常见约定：切片成交时，价格正被其自身交易逐步压低，因此平均成交价位于它造成的价格变动中点。这也使得在没有随机冲击的运行中，模拟结果与第2部分的期望成本公式完全一致。


# %%
@dataclass
class AlmgrenChrissParams:
    """Almgren-Chriss 模型参数。"""

    X: int = 100_000  # 待清算股数
    T: float = 1.0  # 以天计的交易期限
    N: int = 10  # 交易周期数
    S0: float = 100.0  # 以美元计的到达价格
    sigma: float = 0.30  # 年化收益波动率
    gamma: float = 25.0  # 参与率为 100% ADV 时的永久冲击（基点）
    eta: float = 160.0  # 区间参与率为 100% 时的暂时冲击（基点）
    epsilon: float = 1.0  # 半点差（基点）
    ADV: float = 1_000_000  # 日均成交股数

    def __post_init__(self) -> None:
        """验证输入，并将价格冲击系数转换为价格单位。"""
        positive = {"X": self.X, "T": self.T, "N": self.N, "S0": self.S0, "ADV": self.ADV}
        if any(value <= 0 for value in positive.values()):
            raise ValueError("Position, horizon, periods, price, and ADV must be positive")
        if self.eta <= 0:
            raise ValueError("Temporary-impact coefficient eta must be positive")
        if any(value < 0 for value in (self.sigma, self.gamma, self.epsilon)):
            raise ValueError("Volatility and remaining cost inputs must be nonnegative")
        self.gamma_price = self.gamma * self.S0 / (self.ADV * 10_000)
        self.eta_price = self.eta * self.S0 / (self.ADV * 10_000)
        self.epsilon_price = self.epsilon * self.S0 / 10_000

    @property
    def tau(self) -> float:
        """时间步长。"""
        return self.T / self.N

    @property
    def sigma_daily(self) -> float:
        """日收益波动率。"""
        return self.sigma / np.sqrt(252)

    @property
    def sigma_price_daily(self) -> float:
        """以美元/股计的日价格波动率。"""
        return self.S0 * self.sigma_daily


# %%
params = AlmgrenChrissParams(
    X=100_000,
    T=5.0,
    N=50,
    S0=100.0,
    sigma=0.30,
    gamma=25.0,
    eta=160.0,
    epsilon=1.0,
    ADV=1_000_000,
)

interval_volume = params.ADV * params.tau
twap_slice = params.X / params.N
print(
    f"Selling {params.X:,} shares worth ${params.X * params.S0 / 1e6:.1f}M over {params.T:g} days "
    f"in {params.N} slices\n"
    f"That is {params.X / (params.ADV * params.T):.1%} of the volume traded over the horizon; an "
    f"even slice of {twap_slice:,.0f} shares is {twap_slice / interval_volume:.1%} of the "
    f"{interval_volume:,.0f} shares an interval trades\n"
    f"Price moves {params.sigma_daily:.2%} a day, ${params.sigma_price_daily:.2f} per share, "
    f"which is what an unsold position is exposed to\n"
    f"Selling a full day's volume would move the price {params.gamma:g} bps permanently; a slice "
    f"equal to an interval's entire volume would cost {params.eta:g} bps in temporary impact\n"
    f"Crossing the spread costs {params.epsilon:g} bps, whatever the schedule"
)

# %% [markdown]
# **这些系数的来源。** 波动率和点差的量级依据本书自身的测量结果：`02_spread_estimation` 发现 NASDAQ-100 品种的报价点差中位数约为两个基点，而立即成交的订单需承担其中一半。暂时冲击系数经过设定，使本模型在此处参与率下的成本与 `03_market_impact_calibration` 的平方根模型一致；永久冲击系数则使持久冲击约占总成本的四分之一。这些是处于合理量级上的设定值，而非根据执行记录估计所得；要正确校准它们，恰恰需要执行记录。

# %% [markdown]
# <a id="part-2-execution-cost-and-risk"></a>
#
# ## Part 2：执行成本与风险
#
# <a id="expected-cost-implementation-shortfall"></a>
#
# ### 期望成本（实施差额）
#
# $$E[C] = \frac{1}{2} \gamma X^2 + \epsilon X + \eta \sum_{k=1}^{N} \frac{n_k^2}{\tau}$$
#
# 其中，$n_k$ 是第 $k$ 期交易的股数。
#
# <a id="execution-risk-variance"></a>
#
# ### 执行风险（方差）
#
# $$V[C] = \sigma_P^2 \sum_{k=1}^{N} \tau \, x_k^2$$
#
# 其中，$x_k$ 是交易后仍暴露于下一次价格冲击的持仓。


# %%
def compute_trajectory_from_list(trade_list: np.ndarray, X: int) -> np.ndarray:
    """将交易清单转换为持仓轨迹。"""
    trade_list = np.asarray(trade_list, dtype=float)
    if trade_list.ndim != 1 or not np.isfinite(trade_list).all():
        raise ValueError("trade_list must be a finite one-dimensional array")
    if (trade_list < 0).any() or not np.isclose(trade_list.sum(), X):
        raise ValueError("A liquidation schedule must be nonnegative and sum to X")
    trajectory = np.zeros(len(trade_list) + 1)
    trajectory[0] = X
    for k, n in enumerate(trade_list):
        trajectory[k + 1] = trajectory[k] - n
    return trajectory


# %% [markdown]
# <a id="expected-cost-functional"></a>
#
# #### 期望成本泛函


# %%
def expected_cost(
    trade_list: np.ndarray,
    params: AlmgrenChrissParams,
) -> float:
    """计算期望成本（实施差额）。"""
    trade_list = np.asarray(trade_list, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    X = params.X
    tau = params.tau
    gamma = params.gamma_price
    eta = params.eta_price
    epsilon = params.epsilon_price

    perm_cost = 0.5 * gamma * X**2
    fixed_cost = epsilon * abs(X)
    temp_cost = eta * np.sum(trade_list**2) / tau

    return perm_cost + fixed_cost + temp_cost


# %% [markdown]
# <a id="execution-variance-functional"></a>
#
# #### 执行方差泛函


# %%
def execution_variance(
    trade_list: np.ndarray,
    params: AlmgrenChrissParams,
) -> float:
    """计算执行方差（时机风险）。"""
    trajectory = compute_trajectory_from_list(trade_list, params.X)
    sigma = params.sigma_price_daily
    tau = params.tau

    # 每次冲击都发生在该期交易之后，因此作用于交易后的持仓。
    return sigma**2 * tau * np.sum(trajectory[1:] ** 2)


# %% [markdown]
# <a id="execution-standard-deviation-helper"></a>
#
# #### 执行标准差辅助函数


# %%
def execution_std(trade_list: np.ndarray, params: AlmgrenChrissParams) -> float:
    """计算执行成本的标准差。"""
    return np.sqrt(execution_variance(trade_list, params))


# %%
twap_trades = np.full(params.N, params.X / params.N)

aggressive_trades = np.zeros(params.N)
aggressive_trades[0] = params.X  # 全部在第一个周期交易

gradual_trades = np.zeros(params.N)
gradual_trades[:5] = params.X / 5  # 前5个周期

strategies = {
    "TWAP": twap_trades,
    "Aggressive": aggressive_trades,
    "Front-loaded": gradual_trades,
}

notional = params.X * params.S0
strategy_comparison = pl.DataFrame(
    [
        {
            "strategy": name,
            "spread_bps": params.epsilon_price * params.X / notional * 10_000,
            "permanent_bps": 0.5 * params.gamma_price * params.X**2 / notional * 10_000,
            "temporary_bps": params.eta_price * np.sum(trades**2) / params.tau / notional * 10_000,
            "total_cost_bps": expected_cost(trades, params) / notional * 10_000,
            "risk_bps": execution_std(trades, params) / notional * 10_000,
        }
        for name, trades in strategies.items()
    ]
)
strategy_comparison

# %% [markdown]
# **表格解读**：三个成本列中，只有一列会随计划变化。无论如何卖出，每股都要支付点差；清算整个持仓的永久冲击也不会因耗时一小时或一周而改变，因此这两列在整张表中保持不变。暂时冲击由计划自身造成，也是优化要权衡的部分；风险列则显示计划为此换取了多少风险降低。
#
# 一次性卖出全部持仓没有任何时机风险，因为没有剩余持仓继续暴露于市场；代价是承担最大的暂时冲击。均匀卖出则恰好相反。两者都不是最优解，而是下一节将要描绘的空间中的两个端点。

# %% [markdown]
# <a id="part-3-optimal-trajectory"></a>
#
# ## Part 3：最优轨迹
#
# <a id="mean-variance-optimization"></a>
#
# ### 均值-方差优化
#
# 交易者最小化：
# $$\min_{n_1, ..., n_N} E[C] + \lambda V[C]$$
#
# 其中，$\lambda$ 是风险厌恶参数。
#
# <a id="exact-finite-period-solution"></a>
#
# ### 有限期精确解
#
# 对于此处使用的离散目标，定义：
# $$\theta = \frac{\lambda \sigma_P^2 \tau^2}{\eta}, \qquad
# \alpha = \operatorname{arccosh}\left(1 + \frac{\theta}{2}\right)
# = 2\operatorname{asinh}\left(\frac{\sqrt{\theta}}{2}\right).$$
#
# $N$ 个周期内的精确持仓路径为：
# $$x_k = X \frac{\sinh\left(\alpha(N-k)\right)}{\sinh(\alpha N)}.$$
#
# 常见的连续时间参数是小步长近似值
# $\kappa = \alpha/\tau \approx \sqrt{\lambda\sigma_P^2/\eta}$。当 $\theta$ 不够小时，直接使用该
# 近似可能会误述最优解。$\lambda$ 的数值尺度仍取决于 $\sigma_P$ 和 $\eta$ 使用的美元单位，
# 因此这里报告的是扫描结果，而非通用校准值。


# %%
def optimal_trajectory(
    params: AlmgrenChrissParams,
    risk_aversion: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算 Almgren-Chriss 有限期精确轨迹。

    参数
    ----------
    params : AlmgrenChrissParams
    risk_aversion : float
        风险厌恶参数 λ（数值越高，交易越激进）

    返回值
    -------
    times : array
        时间点
    trajectory : array
        各时间点的最优持仓
    """
    X = params.X
    T = params.T
    N = params.N
    tau = params.tau
    sigma = params.sigma_price_daily
    eta = params.eta_price

    if risk_aversion < 0:
        raise ValueError("risk_aversion must be nonnegative")
    times = np.linspace(0, T, N + 1)
    theta = risk_aversion * sigma**2 * tau**2 / eta
    if theta == 0:
        trajectory = X * (1 - times / T)
    else:
        alpha = 2 * np.arcsinh(np.sqrt(theta) / 2)
        periods_remaining = np.arange(N, -1, -1, dtype=float)
        scaled_remaining = alpha * periods_remaining
        scaled_horizon = alpha * N
        numerator = np.exp(scaled_remaining - scaled_horizon) * -np.expm1(-2 * scaled_remaining)
        denominator = -np.expm1(-2 * scaled_horizon)
        trajectory = X * numerator / denominator
    trajectory[-1] = 0.0

    return times, trajectory


# %% [markdown]
# <a id="convert-trajectory-to-trade-list"></a>
#
# #### 将轨迹转换为交易清单


# %%
def trajectory_to_trades(trajectory: np.ndarray) -> np.ndarray:
    """将持仓轨迹转换为交易清单。"""
    return -np.diff(trajectory)


# %% [markdown]
# <a id="reading-a-schedule-as-a-half-life"></a>
#
# ### 将计划解读为半衰期
#
# $\lambda$ 不容易直接解读，因此下方也用**清算半衰期**标注每个计划：即卖出一半持仓所需的时间。均匀计划的半衰期恰为整个执行期限的一半，紧急程度更高的计划则会更早卖出一半。与 $\lambda$ 不同，这一数值可跨持仓和价格进行比较。


# %%
def liquidation_half_life(times: np.ndarray, trajectory: np.ndarray) -> float:
    """剩余持仓首次降至初始规模一半时所经过的时间。"""
    remaining = trajectory / trajectory[0]
    return float(np.interp(0.5, remaining[::-1], times[::-1]))


# %%
fig = go.Figure()
trajectory_styles = [
    dict(color=COLORS["neutral"], dash="dash", width=1.5),
    dict(color=COLORS["silver"], dash="dot", width=1.5),
    dict(color=COLORS["slate"], dash="dashdot", width=1.5),
    dict(color=COLORS["amber"], dash="solid", width=2),
    dict(color=COLORS["blue"], dash="solid", width=3),
]

for line_style, lambda_ in zip(trajectory_styles, TRAJECTORY_RISK_AVERSIONS):
    times, traj = optimal_trajectory(params, lambda_)
    half_life = liquidation_half_life(times, traj)
    label = f"λ = {lambda_:.0e}" if lambda_ else "λ = 0 (even schedule)"
    _ = fig.add_scatter(
        x=times,
        y=traj / params.X,
        mode="lines",
        name=f"{label}, half sold by day {half_life:.2f}",
        line=line_style,
    )

fig.update_layout(
    title="Remaining position over the execution horizon, by risk aversion",
    xaxis_title="Elapsed execution time (days)",
    yaxis_title="Remaining position",
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1],
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
show_plotly_with_alt(
    fig,
    "Five curves of remaining position against elapsed time, all starting fully invested and "
    "ending at zero. The zero-aversion curve is a straight diagonal; each higher aversion bows "
    "further below it, dropping away from the start and then running along the bottom of the "
    "plot, so most of the position is gone in the first part of the horizon. The legend gives "
    "each curve's half-life.",
)

# %% [markdown]
# **图表解读**：直线对角线表示均匀计划，每期卖出相同股数，不对风险作任何取舍。其下方各曲线表示前期卖得更快，并在剩余期限内保留更小的持仓；这正是降低方差项所计风险的方式。图例中的半衰期以天数表示卖出速度快多少，不受 $\lambda$ 计量单位影响。

# %% [markdown]
# <a id="part-4-efficient-frontier-of-execution"></a>
#
# ## Part 4：执行有效前沿
#
# 在 $\lambda$ 的范围内进行扫描，可描绘模型认为值得考虑的所有计划。将每个计划的期望成本与风险绘在一起，就得到**有效前沿**：其中任何计划都不存在另一个同时更便宜、风险又更低的替代方案。曲线左下方的区域不可达到；右上方的计划则被曲线上的点支配。
#
# 这条曲线让选择变得具体。沿曲线移动并不是在寻找唯一最优点——曲线上每个点对某些人而言都是最优的——而是在决定降低一个基点的不确定性值得付出多少基点的期望成本。


# %%
def compute_efficient_frontier(
    params: AlmgrenChrissParams,
    n_points: int = 50,
) -> pl.DataFrame:
    """计算执行策略的有效前沿。"""
    lambdas = np.logspace(*FRONTIER_LOG10_RANGE, n_points)

    results = []
    for lambda_ in lambdas:
        _, traj = optimal_trajectory(params, lambda_)
        trades = trajectory_to_trades(traj)

        cost = expected_cost(trades, params)
        risk = execution_std(trades, params)

        results.append(
            {
                "lambda": lambda_,
                "expected_cost": cost,
                "cost_bps": cost / (params.X * params.S0) * 10000,
                "risk_std": risk,
                "risk_bps": risk / (params.X * params.S0) * 10000,
            }
        )

    return pl.DataFrame(results)


# %%
frontier = compute_efficient_frontier(params, n_points=N_RISK_AVERSIONS)

strategies_to_mark = [
    (1e-8, "Patient (λ=1e-8)"),
    (1e-7, "Balanced (λ=1e-7)"),
    (1e-6, "Urgent (λ=1e-6)"),
]

# %%
fig = go.Figure()
frontier_for_plot = frontier.sort("risk_bps")
_ = fig.add_scatter(
    x=frontier_for_plot["risk_bps"].to_list(),
    y=frontier_for_plot["cost_bps"].to_list(),
    mode="lines",
    name="Efficient Frontier",
    line=dict(color=COLORS["blue"], width=3),
)
for color, (lambda_, name) in zip(ml4t_palette(3, categorical=True), strategies_to_mark):
    row = (
        frontier.with_columns(distance=(pl.col("lambda").log10() - np.log10(lambda_)).abs())
        .sort("distance")
        .row(0, named=True)
    )
    _ = fig.add_scatter(
        x=[row["risk_bps"]],
        y=[row["cost_bps"]],
        mode="markers",
        marker=dict(size=11, symbol="star", color=color),
        name=name,
    )
fig.update_layout(
    title="Expected implementation shortfall against its standard deviation",
    xaxis_title="Implementation-shortfall standard deviation (bps)",
    yaxis_title="Expected implementation shortfall (bps)",
    height=500,
)
show_plotly_with_alt(
    fig,
    "The efficient frontier as a convex curve falling from left to right: high expected cost with "
    "low risk at the upper left, low cost with high risk at the lower right. Three starred points "
    "mark the patient, balanced and urgent schedules along it. The curve is steep at the urgent "
    "end and nearly flat at the patient end.",
)

# %%
cheapest = frontier.sort("cost_bps").row(0, named=True)
safest = frontier.sort("risk_bps").row(0, named=True)
print(
    f"Cheapest schedule on the frontier: {cheapest['cost_bps']:.2f} bps expected cost, "
    f"{cheapest['risk_bps']:.1f} bps risk\n"
    f"Least risky schedule:              {safest['cost_bps']:.2f} bps expected cost, "
    f"{safest['risk_bps']:.1f} bps risk\n"
    f"Buying that reduction in risk costs "
    f"{safest['cost_bps'] - cheapest['cost_bps']:.2f} bps of expected cost, or "
    f"{(safest['cost_bps'] - cheapest['cost_bps']) / (cheapest['risk_bps'] - safest['risk_bps']):.3f}"
    " bps of cost per basis point of risk removed, averaged across the frontier"
)

# %% [markdown]
# **有效前沿解读**：曲线明显不是直线，这一点最值得记住。在耐心的一端，曲线几乎平坦：风险大幅降低却几乎不增加成本，因为计划只比均匀计划快一点。在紧急的一端，曲线很陡，每进一步降低风险所需的成本都是上一次的数倍。若交易者对紧急程度没有强烈看法，停留在平坦端就会放弃曲线上成本较低的部分。

# %% [markdown]
# <a id="part-5-what-each-schedule-would-actually-have-paid"></a>
#
# ## Part 5：各计划实际会支付多少成本
#
# 有效前沿报告期望成本和标准差，但二者都没有说明结果分布的形状；交易者更关注不利尾部，而非二阶矩本身。
#
# 因此，每种计划都会在一千条模拟价格路径上运行。不同计划共享路径：在第37次模拟中，计划 A 和计划 B 遇到完全相同的冲击序列，所以两者差异来自计划本身，而非随机抽样。路径还按镜像配对生成——每条路径都会再运行一次，并反转所有冲击的符号——因此冲击平均值恰好为零，各计划的模拟均值也就会与解析期望成本完全一致，而非仅仅接近。


# %%
def simulate_single_execution(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    shocks: np.ndarray,
) -> dict:
    """在 Almgren-Chriss 价格动态下模拟一条执行路径。

    `shocks` 是预先生成的标准正态抽样数组（每个周期一个），
    以便不同策略在给定模拟索引下使用*同一条*价格路径进行评估；
    这种配对蒙特卡洛设计可以消除
    策略比较中的抽样噪声。
    """
    trade_list = np.asarray(trade_list, dtype=float)
    shocks = np.asarray(shocks, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    if shocks.shape != trade_list.shape or not np.isfinite(shocks).all():
        raise ValueError("shocks must be finite with one value per trade")
    tau = params.tau
    sigma = params.sigma_price_daily
    gamma = params.gamma_price
    eta = params.eta_price
    epsilon = params.epsilon_price
    price = params.S0
    total_proceeds = 0.0
    prices = [price]

    for k, n_k in enumerate(trade_list):
        exec_price = price - 0.5 * gamma * n_k - epsilon - eta * n_k / tau
        total_proceeds += exec_price * n_k
        price = price - gamma * n_k
        price = price + sigma * np.sqrt(tau) * shocks[k]
        prices.append(price)

    avg_exec_price = total_proceeds / params.X
    is_dollar = params.S0 * params.X - total_proceeds
    is_bps = is_dollar / (params.S0 * params.X) * 10000
    return {
        "avg_exec_price": avg_exec_price,
        "final_price": prices[-1],
        "is_dollar": is_dollar,
        "is_bps": is_bps,
        "total_proceeds": total_proceeds,
    }


# %% [markdown]
# <a id="monte-carlo-wrapper-for-execution-paths"></a>
#
# ### 执行路径的蒙特卡洛封装器


# %%
def simulate_execution(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    n_simulations: int = 1000,
    seed: int = SEED,
) -> pl.DataFrame:
    """
    根据价格动态模拟执行过程。

    各策略共享相同模拟索引对应的价格路径。相邻索引使用
    ``np.random.default_rng(seed + sim // 2)`` 生成反向冲击，
    因此运行次数为偶数时，每个策略的模拟均值都以其解析期望成本为中心。

    返回值
    -------
    包含模拟结果的 DataFrame
    """
    if n_simulations <= 0 or n_simulations % 2:
        raise ValueError("n_simulations must be a positive even integer")
    results = []

    for sim in range(n_simulations):
        pair_index = sim // 2
        rng = np.random.default_rng(seed + pair_index)
        shocks = rng.standard_normal(len(trade_list))
        if sim % 2:
            shocks = -shocks
        result = simulate_single_execution(params, trade_list, shocks)
        result["simulation"] = sim
        results.append(result)

    return pl.DataFrame(results)


# %%
simulation_results = {}

simulation_labels = [
    "Even schedule (λ=0)",
    "Balanced (λ=1e-7)",
    "Urgent (λ=1e-6)",
]
for name, risk_aversion in zip(simulation_labels, SIMULATION_RISK_AVERSIONS):
    _, traj = optimal_trajectory(params, risk_aversion)
    trades = trajectory_to_trades(traj)
    sim_df = simulate_execution(params, trades, n_simulations=N_SIMULATIONS)
    simulation_results[name] = sim_df

# %% [markdown]
# <a id="tca-summary-statistics"></a>
#
# #### 交易成本分析汇总统计

# %%
tca_summary = pl.DataFrame(
    [
        {
            "strategy": name,
            "is_mean_bps": df["is_bps"].mean(),
            "is_std_bps": df["is_bps"].std(),
            "is_p5_bps": df["is_bps"].quantile(0.05),
            "is_p95_bps": df["is_bps"].quantile(0.95),
        }
        for name, df in simulation_results.items()
    ]
)
tca_summary

# %% [markdown]
# **表格解读**：均值是模拟还原出的解析期望成本。两个分位数揭示了均值掩盖的信息：十次模拟中约有九次落入其间。负差额表示执行价格优于到达价格；当持仓尚未卖出时市场朝有利方向变动，就会出现这种情况。因此，分布较宽意味着同时包含较好和较差的结果，而二者都来自同样的波动范围。

# %%
fig = go.Figure()
distribution_colors = ml4t_palette(len(simulation_results), categorical=True)
for color, (name, df) in zip(distribution_colors, simulation_results.items()):
    shortfall = np.sort(df["is_bps"].to_numpy())
    cumulative_probability = np.arange(1, len(shortfall) + 1) / len(shortfall)
    _ = fig.add_scatter(
        x=shortfall,
        y=cumulative_probability,
        mode="lines",
        name=name,
        line=dict(color=color, width=2),
    )
risk_neutral_row = tca_summary.row(0, named=True)
risk_averse_row = tca_summary.row(-1, named=True)
dispersion_reduction = risk_neutral_row["is_std_bps"] - risk_averse_row["is_std_bps"]
mean_cost_increase = risk_averse_row["is_mean_bps"] - risk_neutral_row["is_mean_bps"]
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"], line_width=1)
fig.update_layout(
    title="Cumulative distribution of implementation shortfall, by schedule",
    xaxis_title="Implementation shortfall (bps; positive is worse)",
    yaxis_title="Cumulative probability",
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1],
    height=500,
)
show_plotly_with_alt(
    fig,
    "Three cumulative distribution curves of implementation shortfall. The even schedule's curve "
    "is the shallowest and spans the widest range; the urgent schedule's is much steeper and "
    "narrower, and sits slightly to the right of the others at its centre.",
)

# %% tags=["results"]
display(
    Markdown(
        f"**Reading the curves:** Moving from the even schedule to the urgent one cuts the "
        f"standard deviation of the shortfall by **{dispersion_reduction:.0f} bps**, from "
        f"**{risk_neutral_row['is_std_bps']:.0f}** to **{risk_averse_row['is_std_bps']:.0f}**, and "
        f"raises the mean cost by **{mean_cost_increase:.2f} bps**. The steeper curve is the "
        "narrower distribution: nearly all of its probability is packed into a small range, while "
        "the even schedule's spreads across a range several times as wide in both directions."
    )
)

# %% [markdown]
# <a id="part-6-what-the-linear-impact-assumption-costs"></a>
#
# ## Part 6：线性价格冲击假设会带来什么影响
#
# 第3部分能够得到闭式解，是因为暂时冲击与交易速率呈线性关系。这是为了建模方便所作的假设，而 `03_market_impact_calibration` 表明，实际形状更接近平方根。本节分别使用两种模型为同一计划计价，以衡量该假设的影响。
#
# 只有先将两个模型置于相同尺度上，比较才有意义。指数和系数并非相互独立：将针对某个指数拟合的系数用于另一个指数，会同时改变成本水平和曲线形状，因此比较结果无法说明哪种形状更合理。为此，我们在指定参考参与率处校准两个模型，使其收费相同；两者剩余的差异便只有曲线形状。
#
# 还有三种值得了解、但本节未实现的扩展：流动性在日内变化，因此均匀计划在参与率上并不均匀；波动率随市场状态变化；以及衰减信号，它会带来与风险厌恶无关的加快交易理由。


# %% [markdown]
# <a id="non-linear-impact-extension"></a>
#
# #### 非线性价格冲击扩展


# %%
@dataclass
class ExtendedParams(AlmgrenChrissParams):
    """包含非线性价格冲击的扩展参数。"""

    impact_exponent: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 < self.impact_exponent <= 1:
            raise ValueError("impact_exponent must lie in (0, 1]")


# %% [markdown]
# <a id="non-linear-cost-functional"></a>
#
# #### 非线性成本泛函


# %%
def expected_cost_nonlinear(
    trade_list: np.ndarray,
    params: ExtendedParams,
    reference_participation: float,
) -> float:
    """采用与线性模型匹配的幂律暂时冲击计算期望成本。

    系数经过重新缩放，使两个模型在 `reference_participation` 处的每股让价成本相同，
    因此两者之间只剩指数差异。
    """
    trade_list = np.asarray(trade_list, dtype=float)
    compute_trajectory_from_list(trade_list, params.X)
    if not 0 < reference_participation <= 1:
        raise ValueError("reference_participation must lie in (0, 1]")
    X = params.X
    tau = params.tau
    gamma = params.gamma_price
    epsilon = params.epsilon_price
    alpha = params.impact_exponent

    perm_cost = 0.5 * gamma * X**2
    fixed_cost = epsilon * abs(X)
    interval_market_volume = params.ADV * tau
    participation = trade_list / interval_market_volume
    # 在 p = reference 处，线性模型收费为 eta * p；幂律模型收费为 eta_matched * p**alpha。
    eta_matched = params.eta * reference_participation ** (1 - alpha)
    temp_cost = params.S0 / 10_000 * eta_matched * np.sum(trade_list * participation**alpha)

    return perm_cost + fixed_cost + temp_cost


# %%
extended_params = ExtendedParams(
    X=100_000,
    T=5.0,
    N=50,
    S0=100.0,
    sigma=0.30,
    gamma=25.0,
    eta=160.0,
    epsilon=1.0,
    ADV=1_000_000,
    impact_exponent=0.5,
)

twap_trades = np.full(extended_params.N, extended_params.X / extended_params.N)
reference_participation = twap_slice / interval_volume

print(
    f"Both models matched at {reference_participation:.1%} participation, the rate an even "
    f"schedule trades at\n"
)
print(f"{'schedule':<14}{'participation':>14}{'linear':>12}{'square root':>14}{'ratio':>9}")
for name, trades in strategies.items():
    linear_cost = expected_cost(trades, params)
    nonlinear_cost = expected_cost_nonlinear(trades, extended_params, reference_participation)
    peak = trades.max() / interval_volume
    print(
        f"{name:<14}{peak:>13.0%} {linear_cost:>11,.0f} {nonlinear_cost:>13,.0f} "
        f"{nonlinear_cost / linear_cost:>8.2f}"
    )

# %% [markdown]
# **比较解读**：在均匀计划自身的参与率处完成校准后，两个模型的结果几乎完全一致；剩余的小差异来自固定点差和永久冲击，两种指数形式都不会改变这两项。偏离该点后，模型差异与平方根关系一致：将订单集中为更少、更大的切片会显著提高参与率，而平方根模型给出的成本低于线性模型，因为每股让价的增长幅度低于比例增长。
#
# 实际影响与直观的成本比较结论相反：线性模型高估了快速交易的成本，因此基于该模型优化的交易者会比应有程度更少地前置交易。指数并非成本估计中的细节，它会改变执行计划。

# %% [markdown]
# <a id="part-7-reading-a-transaction-cost-report"></a>
#
# ## Part 7：解读交易成本报告
#
# **交易成本分析**是交易台事后生成的报告：记录实际成交，并与基准进行比较。三种基准分别回答不同问题。
#
# - 以**到达价格**为基准，回答的是从作出决策时起，该决策付出了多少成本。这就是实施差额，会将订单执行期间的市场变动计入计划成本。
# - 以当日**成交量加权平均价格**为基准，回答的是执行价格优于还是劣于当日平均参与水平；它不能说明当天是否适合交易。
# - 以**收盘价**为基准，回答的是如果有人等到收盘才交易，该头寸会花费多少。
#
# 下方报告由均衡计划在一条模拟价格路径上的执行结果生成，因此其中每笔成交都来自上方模型，而非手工录入。


# %%
def generate_tca_report(
    executed_trades: pl.DataFrame,
    benchmark_prices: dict,
    params: AlmgrenChrissParams,
) -> dict:
    """使用到达价格、VWAP 和收盘价基准评估一组成交。"""
    required = {"timestamp", "shares", "exec_price"}
    if not required.issubset(executed_trades.columns):
        raise ValueError(f"executed_trades must contain {sorted(required)}")
    if (executed_trades["shares"] <= 0).any() or (executed_trades["exec_price"] <= 0).any():
        raise ValueError("shares and execution prices must be positive")
    total_shares = executed_trades["shares"].sum()
    total_value = (executed_trades["shares"] * executed_trades["exec_price"]).sum()
    avg_price = total_value / total_shares

    arrival = benchmark_prices["arrival"]
    vwap = benchmark_prices["vwap"]
    close = benchmark_prices["close"]
    if min(arrival, vwap, close) <= 0:
        raise ValueError("benchmark prices must be positive")

    return {
        "total_shares": total_shares,
        "total_value": total_value,
        "avg_exec_price": avg_price,
        "vs_arrival_bps": (arrival - avg_price) / arrival * 10000,
        "vs_vwap_bps": (vwap - avg_price) / vwap * 10000,
        "vs_close_bps": (close - avg_price) / close * 10000,
        "assumed_half_spread_bps": params.epsilon,
    }


# %% [markdown]
# <a id="produce-one-execution-to-report-on"></a>
#
# ### 生成一组执行结果用于报告
#
# 将均衡计划应用于一条模拟价格路径，并记录每笔成交及其成交价格。同一路径下市场自身的成交量加权平均价格是自然的 VWAP 基准，最后一个价格则是收盘价。


# %%
def executed_fills(
    params: AlmgrenChrissParams,
    trade_list: np.ndarray,
    shocks: np.ndarray,
) -> tuple[pl.DataFrame, dict]:
    """返回一次模拟执行产生的成交记录，以及用于评估这些记录的基准。"""
    tau, sigma = params.tau, params.sigma_price_daily
    gamma, eta, epsilon = params.gamma_price, params.eta_price, params.epsilon_price
    price = params.S0
    fills, unaffected = [], []
    for k, n_k in enumerate(trade_list):
        exec_price = price - 0.5 * gamma * n_k - epsilon - eta * n_k / tau
        fills.append(
            {
                "timestamp": REPORT_START + timedelta(minutes=REPORT_INTERVAL_MINUTES * k),
                "shares": float(n_k),
                "exec_price": exec_price,
            }
        )
        unaffected.append(price)
        price = price - gamma * n_k + sigma * np.sqrt(tau) * shocks[k]
    prices = np.asarray(unaffected)
    return pl.DataFrame(fills), {
        "arrival": params.S0,
        # 在该模型中，每个区间的市场成交量相同，因此整个期限的成交量加权平均价就是
        # 各区间价格的普通算术平均值。
        "vwap": float(prices.mean()),
        "close": float(price),
    }


# %%
_, balanced_traj = optimal_trajectory(params, SIMULATION_RISK_AVERSIONS[1])
balanced_trades = trajectory_to_trades(balanced_traj)
report_shocks = np.random.default_rng(SEED).standard_normal(len(balanced_trades))
example_trades, benchmarks = executed_fills(params, balanced_trades, report_shocks)
tca = generate_tca_report(example_trades, benchmarks, params)

# %%
tca_report = pl.DataFrame(
    [
        {"metric": "Shares executed", "value": f"{tca['total_shares']:,.0f}", "kind": "measured"},
        {"metric": "Proceeds ($)", "value": f"{tca['total_value']:,.0f}", "kind": "measured"},
        {
            "metric": "Average fill price ($)",
            "value": f"{tca['avg_exec_price']:.4f}",
            "kind": "measured",
        },
        {
            "metric": "vs arrival price (bps)",
            "value": f"{tca['vs_arrival_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "vs market VWAP (bps)",
            "value": f"{tca['vs_vwap_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "vs closing price (bps)",
            "value": f"{tca['vs_close_bps']:+.1f}",
            "kind": "measured",
        },
        {
            "metric": "Half-spread charged (bps)",
            "value": f"{tca['assumed_half_spread_bps']:.1f}",
            "kind": "assumed",
        },
    ]
)
tca_report

# %% [markdown]
# **报告解读**：`kind` 列是该表的重点。前六行是对实际成交和观测价格进行的计算；最后一行是预先选定的输入值之所以出现在报告中，是因为它从每笔成交中都被扣除了。
#
# 收盘价一行需要特别谨慎解读。在这一执行期限内，价格本身就可能随机波动数百个基点，因此单条路径上的该数值反映的是随机游走恰好结束的位置，而非执行本身。对大量执行取平均后它才有参考价值；单次结果几乎没有意义，这也是第5部分模拟一千次的原因。
#
# 该报告无法将差额拆分为价格冲击和时机成本。要做到这一点，必须知道如果没有发送订单，价格会如何变化；这种价格并不存在于任何观测中，而是反事实。若报告给出冲击成本和时机成本两项数值，它们反映的是某个模型的判断；严谨的报告应说明使用了哪种模型。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **将执行计划能够控制的成本与无法控制的成本分开。** 每股都要支付点差，清算整个持仓的永久冲击也不会因执行时间长短而改变。只有暂时冲击会随计划变化，也只有它值得优化。若报告中的总成本大多是固定成本，就会掩盖计划实际可优化的空间。
#
# 2. **用执行计划表达紧急程度，而不是用形容词。** 模型将对时机风险的厌恶转化为具体轨迹；将轨迹解读为半衰期后，便可跨持仓进行比较。“这笔交易要积极些”并不是任何人都能审计的指令。
#
# 3. **有效前沿是弯曲的，选择位于前沿的哪个位置比是否位于前沿更重要。** 在耐心的一端，大幅降低风险几乎不增加成本；在紧急的一端，每进一步降低风险的成本都是前一次的数倍。两端对不同交易者而言都可能最优，但低成本的风险降低只出现在前沿的一端。
#
# 4. **在相同价格路径上比较计划。** 若每种计划使用各自的随机抽样，两者差异就包含抽样噪声。让所有计划使用同一组镜像配对的冲击，可消除这类噪声，并使模拟均值与解析值完全一致。
#
# 5. **用可与测量结果核对的单位表示价格冲击系数。** 将暂时冲击表示为区间参与率达到100%时的基点成本，便可与 `03_market_impact_calibration` 拟合的平方根系数比较；若将其写成原始价格系数则无法比较，而且相差三个数量级的错误值看起来可能与正确值一样。
#
# 6. **成本报告可以测量基准滑点，却不能测量归因。** 将差额拆分为价格冲击和时机成本，需要知道如果订单从未发出，价格本会是多少。该价格是反事实，因此任何拆分结果都来自模型，并应标明这一点。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 价格冲击系数是设定值，而非根据执行记录拟合所得。它们按本章自身测量结果所暗示的量级设置，因此确定了此处结果的整体形态，而具体水平仍取决于这一选择。
# - 暂时冲击与交易速率呈线性关系，这使得闭式解成为可能；但 `03_market_impact_calibration` 认为实际形状并非如此。第6部分使用平方根指数为同一计划重新计价，以展示差异大小；它并未在该模型下重新优化，因此此处展示的并不是平方根冲击模型下的最优计划。
# - 整个执行期限内的波动率、流动性和价格冲击系数均保持不变。实际日内流动性遵循 `03_market_impact_calibration` 中的分布，因此均匀计划在参与率意义上并不均匀。
# - 价格过程没有漂移，也没有序列相关性，因此模型中不存在值得据以交易的方向判断。衰减信号正是可以从风险厌恶之外的角度支持加快执行的依据，但此处未纳入该因素。
# - 模拟假设每个切片都按模型价格成交，不会出现未成交，也不会与其他参与者的订单交叉。
#
# **下一步**：`08_ml_dynamic_execution` 使计划能够随实时条件变化作出响应，而非提前固定一条轨迹。
#
# **书中对应内容**：第18章第18.6节。
