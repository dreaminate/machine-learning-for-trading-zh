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
# <a id="allocations-that-estimate-less"></a>
#
# # 依赖较少估计的配置方法
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# `02_mean_variance_optimization` 最后指出一个问题：优化器的答案受估计最差的输入支配，结果几乎把所有资金都配置到两项资产上。对此有两类应对方法，本 notebook 会分别运行。
#
# 第一类方法改进估计值。Ledoit-Wolf 收缩将样本协方差矩阵拉向一个结构化目标，以引入已知偏差为代价，换取不同样本间更小的波动。第二类方法则改变优化目标，减少所需输入。风险平价、最小方差和最小条件回撤都完全舍弃预期收益向量，只根据风险进行优化；等权法则不优化任何目标。
#
# 所有方法都在训练窗口中拟合、随后冻结，并在更晚的窗口中评分；同时还通过执行对照桥衡量实施其中一种方法会产生怎样的成本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 拟合收缩协方差估计量，并说明收缩带来的收益和代价。
# - 构造风险贡献相等、方差最小和尾部损失最小的配置，并说明各方法需要哪些输入。
# - 将集中度量化为数值，而不是凭肉眼判断；并据此比较估计量不同的方法。
# - 检查根据训练期回撤拟合出的配置，在之后是否真的有较浅的回撤。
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
# - `02_mean_variance_optimization`，其中提出了这些方法所要解决的问题。
# - 规范数据集中的 ETF 日价格。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""比较 Riskfolio-Lib 配置方法、Ledoit-Wolf 收缩、风险贡献、滚动 Sharpe 和执行对照结果。"""

import cvxpy.reductions.matrix_stuffing as cvxpy_matrix_stuffing
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import riskfolio as rp
from cvxpy.problems.problem import Problem as _CvxpyProblem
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

# 评价模块
from ml4t.diagnostic.evaluation import (
    PortfolioAnalysis,
)

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% [markdown]
# Riskfolio-Lib 通过 CVXPY 接口运行，而该接口会随 CVXPY 版本变化。下面的检查会将版本不匹配报告为环境问题，避免之后出现无法解释的求解器错误。


# %%
missing_cvxpy_symbols = [
    name
    for name in ("extract_lower_bounds", "extract_upper_bounds")
    if not hasattr(cvxpy_matrix_stuffing, name)
]
if not hasattr(_CvxpyProblem, "_supports_cpp"):
    missing_cvxpy_symbols.append("Problem._supports_cpp")
if missing_cvxpy_symbols:
    raise RuntimeError(
        "Incompatible cvxpy runtime for Riskfolio-Lib. Install the supported CVXPY stack. "
        f"Missing symbols: {missing_cvxpy_symbols}"
    )

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试注入覆盖值
SEED = 42
TRAIN_END = "2019-12-31"
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-data-acquisition"></a>
#
# ## 1. 获取数据
#
# 下方 `ETF_UNIVERSE` 列出了11只交易所交易基金，每只代表一种宽泛敞口：美国股票包括标普500、纳斯达克100和罗素2000；美国以外市场包括发达市场和新兴市场；固定收益包括美国综合债券指数、长期美国国债和高收益公司债；此外还有黄金、房地产和大宗商品。每只基金都已是分散化资产组合，因此在这些基金之间进行配置属于资产配置问题，而无需另外处理个股选择问题。这里有意缩小了投资范围：11项资产需要估计55个协方差，而上一 notebook 的30项资产需要估计435个。

# %%
# 多资产 ETF 投资范围
ETF_UNIVERSE = {
    # 美国股票
    "SPY": "S&P 500",
    "QQQ": "NASDAQ 100",
    "IWM": "Russell 2000",
    # 国际股票
    "EFA": "EAFE (Developed)",
    "EEM": "Emerging Markets",
    # 固定收益
    "AGG": "US Aggregate Bond",
    "TLT": "Long Treasury",
    "HYG": "High Yield Corporate",
    # 另类资产
    "GLD": "Gold",
    "VNQ": "Real Estate",
    "DBC": "Commodities",
}

SYMBOLS = list(ETF_UNIVERSE.keys())
START_DATE = "2015-01-01"
END_DATE = "2023-12-31"

# %%
# 从规范 ETF 数据中加载固定的教学样本范围。
etf_data = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE)
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
    .select(["timestamp", *SYMBOLS])
)
close_prices = prices.to_pandas().set_index("timestamp")
print(f"Loaded {len(close_prices):,} days for {close_prices.shape[1]} ETFs")

# %%
# 只计算一次收益，使测试期首个收益仍以训练期最后一个收盘价作为分母。
returns = close_prices.pct_change().dropna()
train_returns = returns.loc[:TRAIN_END]
test_returns = returns.loc[returns.index > TRAIN_END]

if train_returns.empty or test_returns.empty:
    raise ValueError("Both train and test windows must contain returns")
if train_returns.index.max() >= test_returns.index.min():
    raise ValueError("Train and test windows overlap")

print(
    f"Training returns: {train_returns.index.min().date()} to "
    f"{train_returns.index.max().date()} ({len(train_returns):,} observations)"
)
print(
    f"Test returns: {test_returns.index.min().date()} to "
    f"{test_returns.index.max().date()} ({len(test_returns):,} observations)"
)

# %% [markdown]
# 这个固定投资范围有意混合股票、久期、信用债和实物资产。它使用当前版本的 ETF 历史数据，而不是按历史时点还原成分，因此此练习展示的是配置器机制，而非无幸存者偏差的策略检验。

# %% [markdown]
# <a id="2-correlation-analysis"></a>
#
# ## 2. 相关性分析
#
# 下方相关性图和所有配置方法的拟合都只使用训练期观测值。

# %%
# 训练期相关矩阵，并遮盖重复信息的上三角。
corr_matrix = train_returns.corr()
corr_values = corr_matrix.to_numpy()
mask = np.triu(np.ones_like(corr_values, dtype=bool), k=1)
heatmap_values = np.where(mask, np.nan, corr_values)
heatmap_text = np.where(mask, "", np.round(corr_values, 2).astype(str))
off_diagonal = corr_matrix.where(~np.eye(len(corr_matrix), dtype=bool)).stack()
strongest_pair = off_diagonal.idxmax()
print(
    f"Most correlated pair: {ETF_UNIVERSE[strongest_pair[0]]} and "
    f"{ETF_UNIVERSE[strongest_pair[1]]}, at {float(off_diagonal.max()):.2f}"
)

fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_values,
        x=[ETF_UNIVERSE[s] for s in corr_matrix.columns],
        y=[ETF_UNIVERSE[s] for s in corr_matrix.index],
        colorscale=ml4t_diverging(),
        zmid=0,
        zmin=-1,
        zmax=1,
        text=heatmap_text,
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False,
        colorbar=dict(title="Correlation"),
    )
)

fig.update_layout(
    title="Correlation clusters by asset class, which is what shrinkage exploits",
    height=550,
    margin=dict(l=135, b=125, r=40),
)
show_plotly_with_alt(
    fig,
    "Lower-triangle correlation heatmap of eleven ETFs over the training window, each cell labelled, with warm blocks within the equity funds and cooler values between equities and long Treasuries.",
)

# %% [markdown]
# <a id="3-six-allocations-and-what-each-one-has-to-estimate"></a>
#
# ## 3. 六种配置方法及各自需要的估计值
#
# 六种方法都只在训练窗口中拟合，不会接触任何测试期观测值。需要预期收益的方法使用训练窗口内的样本均值；需要协方差的方法则使用 Ledoit-Wolf 收缩估计，而非原始样本矩阵。全文门槛利率均为零，因此下方的 Sharpe 比率都是原始收益风险比。
#
# 风险平价的目标是最小化风险贡献的离散程度：
#
# $$\min_w \sum_{i=1}^{N} \left( w_i \cdot (\Sigma w)_i - \frac{w^\top \Sigma w}{N} \right)^2$$
#
# 其中，$(\Sigma w)_i$ 是资产 $i$ 的边际风险贡献。在最优解中，每项资产对组合方差的贡献都相等。
#
# 1. **均值-方差（最大 Sharpe）**需要两项输入：预期收益向量和协方差矩阵。
# 2. **最小方差**只需要协方差矩阵。
# 3. **风险平价**也称等风险贡献，只需要协方差矩阵。
# 4. **层次风险平价（HRP）**只需要协方差矩阵，并将其作为相关性聚类树来处理，而不是对其求逆。`06_hierarchical_risk_parity` 会从基础部分构建 HRP；这里将它作为另一个配置方法纳入比较。
# 5. **最小 CDaR**两者都不需要。**条件回撤风险**是收益路径经历过的最差回撤的平均值——它关注回撤分布的尾部，而非收益分布的尾部。最小化 CDaR 会直接作用于已实现路径，而非依赖协方差估计。
# 6. **等权**完全不需要估计，是其他五种方法需要超越的基准。
#
# Riskfolio-Lib 使用一对字符串来指定目标：风险度量以及对它执行的操作。下方代码将六种方法中的四种映射到生成它们的函数调用。层次风险平价使用不同的入口，等权法则无需求解器；因此，这两种方法由下面的函数单独处理。


# %%
OPTIMIZATION_SPECS = {
    "max_sharpe": {
        "name": "Max Sharpe (MVO)",
        "call": lambda port: port.optimization(
            model="Classic", rm="MV", obj="Sharpe", rf=0, hist=True
        ),
    },
    "min_variance": {
        "name": "Minimum Variance",
        "call": lambda port: port.optimization(
            model="Classic", rm="MV", obj="MinRisk", rf=0, hist=True
        ),
    },
    "risk_parity": {
        "name": "Risk Parity",
        "call": lambda port: port.rp_optimization(model="Classic", rm="MV", rf=0, hist=True),
    },
    "min_cdar": {
        "name": "Min CDaR",
        "call": lambda port: port.optimization(
            model="Classic", rm="CDaR", obj="MinRisk", rf=0, hist=True
        ),
    },
}


# %%
def optimize_portfolio(method: str, fit_returns: pd.DataFrame) -> dict:
    """根据给定收益窗口拟合一种稳健配置方法。"""
    if method == "equal_weight":
        weights = {symbol: 1 / len(SYMBOLS) for symbol in SYMBOLS}
        return {"name": "Equal Weight", "weights": weights, "covariance": None}

    if method == "hrp":
        w = rp.HCPortfolio(returns=fit_returns).optimization(
            model="HRP",
            codependence="pearson",
            rm="MV",
            rf=0,
            linkage="ward",
            max_k=10,
            leaf_order=True,
            method_cov="ledoit",
        )
        weights = w["weights"].to_dict() if w is not None else None
        return {"name": "HRP", "weights": weights, "covariance": None}

    if method not in OPTIMIZATION_SPECS:
        raise ValueError(f"Unknown method: {method}")

    port = rp.Portfolio(returns=fit_returns)
    port.assets_stats(method_mu="hist", method_cov="ledoit")
    spec = OPTIMIZATION_SPECS[method]
    w = spec["call"](port)

    return {
        "name": spec["name"],
        "weights": w["weights"].to_dict() if w is not None else None,
        "covariance": port.cov.copy(),
    }


# %% [markdown]
# 在求解器输出进入图表或绩效指标之前，拒绝不完整或无效的结果。


# %%
def validate_weights(method: str, weights: dict[str, float]) -> None:
    """验证资产代码覆盖范围、数值有限性、仅做多边界和权重预算。"""
    if set(weights) != set(SYMBOLS):
        missing = sorted(set(SYMBOLS) - set(weights))
        extra = sorted(set(weights) - set(SYMBOLS))
        raise ValueError(f"{method} returned incomplete symbols: missing={missing}, extra={extra}")

    ordered = np.array([weights[symbol] for symbol in SYMBOLS], dtype=float)
    if not np.isfinite(ordered).all():
        raise ValueError(f"{method} returned non-finite weights")
    if ordered.min() < -1e-8:
        raise ValueError(f"{method} violated the long-only boundary")
    if not np.isclose(ordered.sum(), 1.0, atol=1e-6):
        raise ValueError(f"{method} weights sum to {ordered.sum():.8f}, not one")


# %%
# 在训练期观测值上拟合所有数据驱动的配置方法，并冻结其权重。
METHODS = [
    "max_sharpe",
    "min_variance",
    "risk_parity",
    "hrp",
    "min_cdar",
    "equal_weight",
]

results = {}
for method in METHODS:
    result = optimize_portfolio(method, train_returns)
    if result["weights"] is None:
        raise RuntimeError(f"{method} optimization returned no weights.")
    validate_weights(method, result["weights"])
    results[method] = result
    print(f"  {result['name']}: fitted on {len(train_returns):,} training returns")

# %% [markdown]
# <a id="5-weight-comparison"></a>
#
# ## 5. 权重比较

# %%
# 按资产代码而非字典插入顺序构造所有权重数组。
weight_matrix = np.array(
    [[results[method]["weights"].get(symbol, 0.0) for symbol in SYMBOLS] for method in METHODS]
)
method_names = [results[method]["name"] for method in METHODS]
effective_n = {
    results[method]["name"]: 1 / np.square(weight_matrix[position]).sum()
    for position, method in enumerate(METHODS)
}
top_weights = {
    results[method]["name"]: float(weight_matrix[position].max())
    for position, method in enumerate(METHODS)
}

# %% [markdown]
# 热力图展示各方法的资金配置位置。横轴、纵轴和数据值使用同一资产代码顺序，因此优化器内部字典的顺序不会导致资产标签错位。

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=weight_matrix,
        x=[ETF_UNIVERSE[symbol] for symbol in SYMBOLS],
        y=method_names,
        colorscale=ml4t_palette(5)[::-1],
        zmin=0,
        zmax=float(weight_matrix.max()),
        text=np.round(weight_matrix, 2),
        texttemplate="%{text:.2f}",
        colorbar=dict(title="Weight"),
    )
)
fig.update_layout(
    title="Training-only optimizers allocate capital in markedly different ways",
    xaxis_title="Asset",
    yaxis_title="Allocation method",
    height=470,
    margin=dict(l=130, b=120, r=40),
)
show_plotly_with_alt(
    fig,
    "Heatmap of portfolio weight, one row per allocation method and one column per ETF, each cell labelled with its weight.",
)

# %%
concentration_order = sorted(effective_n, key=effective_n.get)
fig = go.Figure(
    go.Bar(
        x=[effective_n[name] for name in concentration_order],
        y=concentration_order,
        orientation="h",
        marker_color=[
            COLORS["amber"] if name == "Equal Weight" else COLORS["blue"]
            for name in concentration_order
        ],
        text=[f"{effective_n[name]:.1f}" for name in concentration_order],
        textposition="outside",
    )
)
fig.update_layout(
    title="An objective without a diversification term concentrates",
    xaxis_title=r"Effective positions, $N_{eff}=1/\sum_i w_i^2$",
    yaxis_title="Allocation method",
    height=420,
    showlegend=False,
    margin=dict(l=135, r=40),
)
show_plotly_with_alt(
    fig,
    "Horizontal bars of effective positions per allocation method, sorted from the most concentrated to the least, with equal weight highlighted at the top of the range.",
)

# %%
for name, positions in sorted(effective_n.items(), key=lambda item: item[1]):
    print(
        f"{name:<20} {positions:5.2f} effective positions, largest weight {top_weights[name]:.1%}"
    )

# %% [markdown]
# 有效持仓数等于权重平方和的倒数：若资金平均分配到五项资产上，有效持仓数为5；若全部配置到一项资产上，则为1。
#
# 排名顺序与上一 notebook 所暗示的不同。舍弃预期收益向量并不能解决集中问题：最小方差和最小条件回撤组合的有效持仓数比最大 Sharpe 组合*更少*，因为最小化风险指标的目标会像最大化收益比率一样，把权重集中到风险最低的单项资产上。这两者都是缺乏相反力量制衡的目标函数所产生的边界解。
#
# 排名靠前和靠后的方法，区别在于优化目标中是否包含分散化要求。风险平价要求每项资产对风险贡献相等，因此不能将大部分资金集中在单一资产上。层次风险平价沿相关性聚类树分配预算，分散程度不如风险平价均匀，但仍然实现了分散。等权法则直接假定了答案。减少估计输入有助于提高稳定性，但这与实现分散化是两回事。

# %% [markdown]
# <a id="6-backtest-each-portfolio"></a>
#
# ## 6. 回测各个组合


# %%
def backtest_portfolio(weights: dict[str, float], evaluation_returns: pd.DataFrame) -> pd.Series:
    """将按资产代码确定的冻结目标权重应用于每个评估期收益。"""
    weight_series = pd.Series(
        {symbol: float(weights[symbol]) for symbol in evaluation_returns.columns},
        dtype=float,
    )
    return evaluation_returns @ weight_series


# 将每种冻结配置应用于后续测试收益，不根据测试结果选择方法。
portfolio_returns = {}
for method, result in results.items():
    port_ret = backtest_portfolio(result["weights"], test_returns)
    portfolio_returns[result["name"]] = port_ret

returns_df = pd.DataFrame(portfolio_returns)
print(f"Frozen-weight test: {returns_df.index[0].date()} to {returns_df.index[-1].date()}")

# %%
cumulative = (1 + returns_df).cumprod()
fig = go.Figure()
method_colors = {
    "Max Sharpe (MVO)": COLORS["neutral"],
    "Minimum Variance": COLORS["slate"],
    "Risk Parity": COLORS["blue"],
    "HRP": COLORS["copper"],
    "Min CDaR": COLORS["positive"],
    "Equal Weight": COLORS["amber"],
}
for col in cumulative.columns:
    fig.add_trace(
        go.Scatter(
            x=cumulative.index,
            y=cumulative[col],
            name=col,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

fig.update_layout(
    title="Every weight here was fixed before the window it is scored on",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor=COLORS["bg_light"]),
)
show_plotly_with_alt(
    fig,
    "Six growth-of-one-dollar paths over the test window, one per frozen allocation, with risk parity and equal weight drawn thicker than the rest.",
)

# %% [markdown]
# <a id="7-performance-comparison"></a>
#
# ## 7. 绩效比较

# %%
# 计算每个冻结组合的测试指标。
metrics_data = []

for name, ret in portfolio_returns.items():
    analysis = PortfolioAnalysis(
        returns=ret.values,
        risk_free=0.0,
        periods_per_year=252,
    )
    metrics = analysis.compute_summary_stats()

    metrics_data.append(
        {
            "portfolio": name,
            "annual_return": metrics.annual_return,
            "annual_volatility": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "max_drawdown": metrics.max_drawdown,
            "calmar": metrics.calmar_ratio,
        }
    )

metrics_df = pl.DataFrame(metrics_data).sort("sharpe", descending=True)
metrics_df

# %% [markdown]
# 此处所有图表都基于测试窗口和零无风险利率门槛，权重在测试期之前拟合，之后不再调整。这样可以公平比较不同配置，但结果仍只描述一个历史时期：排名领先的配置并非因为测试结果而被选中，本文也没有估计它在其他窗口中的排名。

# %% [markdown]
# 向量化路径基于收盘到收盘收益，每天恢复冻结的风险平价目标权重。两条引擎路径则使用测试期实际 OHLCV 数据，提交相同的每日目标权重。零成本路径用于隔离下一根柱成交时序和引擎机制；另一条路径再加入成本。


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
# 准备训练期之后的实际 OHLCV 数据和基于训练期拟合的风险平价目标权重。
bridge_name = "Risk Parity"
engine_target_weights = {
    symbol: float(results["risk_parity"]["weights"][symbol]) for symbol in SYMBOLS
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())
test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .drop_nulls()
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)

# %% [markdown]
# 在零成本设定和已声明的5个基点佣金加5个基点滑点假设下运行每日目标权重引擎。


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
            commission_type=CommissionType.PERCENTAGE if cost_aware else CommissionType.NONE,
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


# %% [markdown]
# 两次引擎运行唯一差别是是否收取成本，因此它们之间的差异就只代表成本影响。


# %%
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
        "timestamp": pl.Series(returns_df.index.to_list()).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_name].to_numpy(),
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
    analysis = PortfolioAnalysis(
        returns=bridge[column],
        dates=bridge["timestamp"],
        risk_free=0.0,
        periods_per_year=252,
    )
    bridge_stats[label] = analysis.compute_summary_stats()

print("Execution bridge (train-only risk parity, daily target rebalancing):")
for label, stats in bridge_stats.items():
    print(
        f"  {label}: Sharpe={stats.sharpe_ratio:.3f}, "
        f"MaxDD={stats.max_drawdown:.2%}, Annual Return={stats.annual_return:.2%}"
    )

# %%
fig = go.Figure()
bridge_columns = {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}
bridge_colors = {
    "Vectorized": COLORS["blue"],
    "Zero-cost engine": COLORS["amber"],
    "Cost-aware engine": COLORS["copper"],
}
for label, column in bridge_columns.items():
    fig.add_scatter(
        x=bridge["timestamp"],
        y=(1 + bridge[column]).cum_prod(),
        mode="lines",
        name=label,
        line=dict(color=bridge_colors[label]),
    )

annual_cost_gap = (
    bridge_stats["Zero-cost engine"].annual_return - bridge_stats["Cost-aware engine"].annual_return
)
print(f"Annualized return given up to commission and slippage: {annual_cost_gap:.2%}")

fig.update_layout(
    title="What the declared trading costs take out of the same allocation",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=440,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
show_plotly_with_alt(
    fig,
    "Three growth-of-one-dollar paths for the frozen risk-parity allocation: vectorized, zero-cost engine and cost-aware engine.",
)

# %% [markdown]
# 向量化与零成本引擎之间的差异反映下一根柱成交时序和引擎机制。零成本与成本感知引擎之间的差异则单独反映相同目标权重下声明的成本。

# %%
# 绘制前沿式比较图之前，先构建风险收益输入。
risk_return_data = []
for name, ret in portfolio_returns.items():
    ret_arr = ret.to_numpy(dtype=float)
    ann_ret = float(np.mean(ret_arr) * 252)
    ann_vol = float(np.std(ret_arr, ddof=1) * np.sqrt(252)) if len(ret_arr) > 1 else 0.0
    risk_return_data.append(
        {
            "name": name,
            "return": ann_ret * 100,
            "volatility": ann_vol * 100,
        }
    )

rr_df = pl.DataFrame(risk_return_data)

# %%
fig = go.Figure()
text_positions = {
    "Max Sharpe (MVO)": "top left",
    "Minimum Variance": "bottom left",
    "Risk Parity": "top center",
    "HRP": "top right",
    "Min CDaR": "bottom center",
    "Equal Weight": "top center",
}
for row in rr_df.iter_rows(named=True):
    name = row["name"]
    fig.add_scatter(
        x=[row["volatility"]],
        y=[row["return"]],
        text=[name],
        mode="markers+text",
        textposition=text_positions[name],
        cliponaxis=False,
        marker=dict(size=14, color=method_colors[name]),
        name=name,
        showlegend=False,
    )

x_min, x_max = rr_df["volatility"].min(), rr_df["volatility"].max()
y_min, y_max = rr_df["return"].min(), rr_df["return"].max()
fig.update_layout(
    title="Test-period return and volatility expose the optimizer trade-offs",
    xaxis_title="Annualized Volatility (%)",
    yaxis_title="Annualized Return (%)",
    height=500,
    xaxis_range=[x_min - 1.2, x_max + 2.2],
    yaxis_range=[y_min - 1.2, y_max + 2.0],
    margin=dict(l=75, r=85, t=80, b=65),
)

show_plotly_with_alt(
    fig,
    "Scatter of the six allocations, test-period annualized volatility against annualized return, each point labelled with its method name.",
)

# %% [markdown]
# 每种配置都在训练窗口拟合，并在测试窗口评估。此排名描述的是这次数据划分，未用于重新调整任何参数。

# %% [markdown]
# <a id="8-drawdown-comparison"></a>
#
# ## 8. 回撤比较


# %%
# 计算回撤。
def compute_drawdown(returns: pd.Series) -> pd.Series:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    return (cumulative - running_max) / running_max


drawdowns = pd.DataFrame({name: compute_drawdown(ret) for name, ret in portfolio_returns.items()})

fig = go.Figure()

for col in drawdowns.columns:
    fig.add_trace(
        go.Scatter(
            x=drawdowns.index,
            y=drawdowns[col] * 100,
            name=col,
            opacity=1.0 if col in {"Risk Parity", "Equal Weight"} else 0.55,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

max_drawdowns = drawdowns.min()
shallowest_name = str(max_drawdowns.idxmax())
deepest_name = str(max_drawdowns.idxmin())
returns_by_name = {
    row["portfolio"]: row["annual_return"] for row in metrics_df.iter_rows(named=True)
}
print(
    f"Shallowest fall: {shallowest_name} at {max_drawdowns[shallowest_name]:.1%}, "
    f"annualized return {returns_by_name[shallowest_name]:.2%}"
)
print(
    f"Deepest fall:    {deepest_name} at {max_drawdowns[deepest_name]:.1%}, "
    f"annualized return {returns_by_name[deepest_name]:.2%}"
)

fig.update_layout(
    title="Shallower drawdowns are bought with return, not gained for free",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=450,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
show_plotly_with_alt(
    fig,
    "Six underwater curves over the test window, one per allocation, all at or below zero, with risk parity and equal weight emphasized.",
)

# %% [markdown]
# 零对应每种配置各自截至当时的历史峰值，因此所有曲线都位于零或其下方。图上方的两行文字将每个极端与其收益对应起来，这才是应作的比较：若某种配置跌得较少，仅因为它少持有了那些发生价格变动的资产，就不能据此说它更好。持有人希望在这种取舍中偏向哪一端，不是数据能够回答的问题。

# %% [markdown]
# <a id="9-risk-contribution-analysis"></a>
#
# ## 9. 风险贡献分析
#
# 资产的**风险贡献**为 $w_i(\Sigma w)_i / (w^\top \Sigma w)$：即资产权重乘以它与组合的协方差，再除以组合方差。按此定义，各资产的贡献份额之和为1，因此可以直接解读为份额。若宽泛地表述为“权重乘以方差导数，再除以方差”，则结果不同，因为方差导数带有系数2，贡献份额之和会变成2。风险平价的定义就是令这些份额相等，因此下图展示了该定义的实现结果。其他配置没有此约束；资金越集中，风险往往会更加集中。但风险集中程度不是权重集中的固定倍数：提高某项资产权重时，该资产与组合的协方差和组合总方差会同时变化，而且它们会朝相反方向改变该资产的风险贡献份额。

# %%
def compute_risk_contribution(weights: dict[str, float], covariance: pd.DataFrame) -> pd.Series:
    """根据给定协方差模型计算各项资产对方差的百分比贡献。"""
    symbols = list(covariance.columns)
    w = pd.Series({symbol: float(weights[symbol]) for symbol in symbols}, dtype=float)
    cov = covariance.loc[symbols, symbols]
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        return pd.Series(0.0, index=w.index)
    marginal = cov @ w
    return w * marginal / port_var


# %%
# 使用各 Riskfolio 优化器保留的、实际拟合得到的 Ledoit-Wolf 协方差矩阵。
rc_methods = ["max_sharpe", "risk_parity", "min_variance"]
rc_table = pd.DataFrame(
    {
        results[m]["name"]: compute_risk_contribution(
            results[m]["weights"], results[m]["covariance"]
        )
        * 100
        for m in rc_methods
        if m in results
    }
)
rc_table = rc_table.reindex(SYMBOLS)
if not np.allclose(rc_table["Risk Parity"].sum(), 100.0, atol=1e-6):
    raise ValueError("Risk-parity contribution shares do not sum to 100%")

# %%
rc_values = rc_table.to_numpy().T
target_contribution = 100 / len(SYMBOLS)
rp_max_deviation = float(np.abs(rc_table["Risk Parity"].to_numpy() - target_contribution).max())
print(
    f"Risk parity's target share is {target_contribution:.2f}% per asset. Its largest deviation "
    f"from that target in sample is {rp_max_deviation:.1e} percentage points, which is the "
    "solver's tolerance rather than a residual imbalance."
)

fig = go.Figure(
    data=go.Heatmap(
        z=rc_values,
        x=[ETF_UNIVERSE[symbol] for symbol in SYMBOLS],
        y=list(rc_table.columns),
        colorscale=ml4t_palette(5)[::-1],
        zmin=0,
        zmax=float(np.nanmax(rc_values)),
        text=np.round(rc_values, 1),
        texttemplate="%{text:.1f}%",
        colorbar=dict(title="Variance contribution (%)"),
    )
)
fig.update_layout(
    title="Only one of these allocations equalizes risk rather than capital",
    xaxis_title="Asset",
    yaxis_title="Allocation method",
    height=390,
    margin=dict(l=135, b=120, r=40),
)
show_plotly_with_alt(
    fig,
    "Heatmap of percentage variance contribution, one row per allocation method and one column per ETF, with the risk-parity row nearly uniform across the assets and the other two rows concentrated.",
)

# %% [markdown]
# 风险平价使用生成其权重的同一 Ledoit-Wolf 协方差矩阵进行检验。最大 Sharpe 和最小方差结果则展示了资金集中可能如何进一步转化为方差贡献集中。

# %% [markdown]
# 对角协方差小案例为等风险贡献提供了第二种实现验证：逆波动率权重必须使每项资产的贡献恰好为三分之一。


# %%
oracle_covariance = pd.DataFrame(
    np.diag([0.04, 0.09, 0.16]),
    index=["A", "B", "C"],
    columns=["A", "B", "C"],
)
oracle_raw_weights = 1 / np.sqrt(np.diag(oracle_covariance))
oracle_raw_weights /= oracle_raw_weights.sum()
oracle_weights = dict(zip(oracle_covariance.columns, oracle_raw_weights, strict=True))
oracle_contributions = compute_risk_contribution(oracle_weights, oracle_covariance)
np.testing.assert_allclose(oracle_contributions.to_numpy(), np.repeat(1 / 3, 3), atol=1e-12)
print(f"Diagonal-covariance ERC oracle: max error={abs(oracle_contributions - 1 / 3).max():.2e}")

# %% [markdown]
# <a id="10-rolling-performance"></a>
#
# ## 10. 滚动绩效

# %%
# 使用至少126个观测值计算252日滚动 Sharpe。
window = 252
rolling_sharpe = pd.DataFrame()

for name, ret in portfolio_returns.items():
    rolling_mean = ret.rolling(window, min_periods=126).mean()
    rolling_std = ret.rolling(window, min_periods=126).std()
    rolling_sharpe[name] = (rolling_mean / rolling_std) * np.sqrt(252)

# 绘图。
fig = go.Figure()

for col in rolling_sharpe.columns:
    fig.add_trace(
        go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe[col],
            name=col,
            opacity=1.0 if col in {"Risk Parity", "Equal Weight"} else 0.5,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["amber"], opacity=0.6)

fig.update_layout(
    title="No allocation stays ahead across the whole test window",
    xaxis_title="Date",
    yaxis_title="Rolling Sharpe ratio (252-day window)",
    height=450,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
show_plotly_with_alt(
    fig,
    "Six rolling 252-day Sharpe ratios against date, crossing each other repeatedly, with reference lines at zero and one.",
)

# %% [markdown]
# 滚动估计使用252个交易日窗口、至少126个观测值、日收益，并按252的平方根进行年化。它们用于诊断稳定性，而非提供另一个策略选择标准。

# %%
test_sharpes = {row["portfolio"]: row["sharpe"] for row in metrics_df.iter_rows(named=True)}
test_drawdowns = {row["portfolio"]: row["max_drawdown"] for row in metrics_df.iter_rows(named=True)}
for name, sharpe in sorted(test_sharpes.items(), key=lambda item: -item[1]):
    print(f"{name:<22} Sharpe {sharpe:6.3f}   max drawdown {test_drawdowns[name]:7.1%}")
print(
    f"{'Risk parity, with costs':<22} Sharpe {bridge_stats['Cost-aware engine'].sharpe_ratio:6.3f}"
)

# %% [markdown]
# 应将最后一行与第一行对照解读：它是同一个风险平价配置，只是通过计入已声明佣金和滑点的引擎运行；两行之间的差异就是实施该配置的成本。上方的任何排名都只是纸面组合的排名。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 三张表格展示了结果，并分别回答不同问题。权重比较表显示各方法将资金配置到哪里；旁边的有效持仓数列将集中度量化，而非仅凭肉眼判断。绩效表则在测试窗口中对六种冻结配置进行评分。最后的执行对照桥会将其中一种——风险平价——交给计入已声明佣金和滑点的引擎运行，因此它的最后一行与上方纸面组合结果之间的差距，就是实施该配置的成本。
#
# 绩效表中的排序只描述本次数据划分。没有根据测试结果重新调整任何配置，本文也没有估计在不同训练/测试划分下这六种配置会如何排名。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **舍弃预期收益估计能提高稳定性，但不会自动带来分散化。** 最小方差和最小条件回撤不需要收益预测，但其配置仍比最大 Sharpe 更集中，因为最小化风险数值与最大化比率一样，都可能得到边界解。只有将分散化要求纳入目标函数，才能使配置更分散；风险平价包含这一要求，而这些最小化方法没有。
# 2. **收缩协方差是在偏差与方差之间有意取舍。** Ledoit-Wolf 将样本矩阵向结构化目标收缩，因此会沿已知方向引入偏差，但不同样本之间的估计差异更小。接受这种偏差的原因是优化器需要对矩阵求逆，而求逆对方差的惩罚远大于对偏差的惩罚。
# 3. **风险平价均衡的是风险，而非资金；且只相对于拟合时使用的协方差而言。** 风险贡献图表明，在样本内各资产贡献可以保持在很小的容差范围内；但样本外能否继续保持相等，是另一个问题，取决于相关性是否维持不变。
# 4. **训练期针对回撤进行优化，并不保证测试期回撤也较小。** 最小 CDaR 优化的是它在训练期间见到的尾部。在判断保护效果是否转移之前，应将其测试期回撤与其他策略进行比较。
# 5. **有效持仓数将集中度转化成数字。** 相比观察条形图，它提供了更好的讨论依据；而且它是少数不需要收益估计值的诊断指标之一。
# 6. **应将成本感知运行与纸面结果并列报告。** 时序和费用是不同机制，而且两者都已明确声明；若不纳入它们，得到的只是无人能够实际持有的组合排名。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只使用一个训练窗口、一个测试窗口和由11只基金构成的一个投资范围。更改划分日期会重新拟合所有配置，也可能改变排名。
# - 测试窗口内权重保持冻结，并每日再平衡至目标值。真实实施会定期重新估计，从而增加换手率，并在每个步骤引入新的估计误差。
# - 全程仅做多且满仓，这也是最大 Sharpe 组合的集中程度看起来相对温和的原因。
# - 无风险门槛为零，因此这里的 Sharpe 都是原始收益风险比，而非超额收益 Sharpe。
#
# **下一步：** [`04_kelly_criterion`](04_kelly_criterion.ipynb) 将讨论焦点从持有哪些资产转向组合中有多少资金应承担风险。第17.5节介绍 Markowitz 魔咒和此处使用的稳健估计量。
