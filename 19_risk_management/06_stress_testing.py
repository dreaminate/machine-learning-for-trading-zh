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
# <a id="stress-testing-and-scenario-analysis"></a>
#
# # 压力测试与情景分析
# **Docker 镜像**：`ml4t`
#
# **目的**：重放历史危机，应用用户定义的情景冲击，并在规范 ETF 配置面板上运行 Monte Carlo 模拟，以量化尾部风险并比较投资组合的稳健性。
#
# **学习目标**：
# 1. 重现 2008 年全球金融危机（GFC）、2020 年 COVID 疫情和 2022 年美联储货币政策收紧期间四种参考配置（60/40、All Weather、Aggressive Equity、Defensive）的投资组合亏损。
# 2. 定义手工编写的同步冲击情景，并通过加权求和应用这些情景。
# 3. 运行对称 Student-t Monte Carlo 模拟，使自由度与峰度匹配，并解读数周期限内的损失分位数和尾部期望损失。
# 4. 比较按市场状态划分的收益统计量（Bull / Calm / High Vol / Bear）。
#
# **教材对应内容**：§19.6（压力测试与情景分析）；§19.1 和 §19.2 也引用了本节内容。
#
# **前置要求**：通过 `01_var_cvar` 了解 VaR、CVaR 的含义以及回撤的定义；通过第 17 章了解投资组合构建；并能够将压力测试表视为决策支持，而非点预测。本笔记本加载自己的价格面板，不读取其他笔记本生成的任何产物。
#
# **数据**：通过 `data.load_etfs()` 获取规范 ETF 面板，包含 SPY、EFA、EEM、AGG、TLT、GLD 和 VNQ；时间范围为 2007-01-01 至 2024-01-01。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""重放历史危机、设计情景并模拟投资组合尾部风险。"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
N_SIMULATIONS = 10_000
HORIZON_DAYS = 20
CONFIDENCE_LEVELS = (0.95, 0.99, 0.999)
REGIME_LOOKBACK = 60
BEAR_TREND_THRESHOLD = -0.05
BULL_TREND_THRESHOLD = 0.10
HIGH_VOL_MULTIPLE = 1.3

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `N_SIMULATIONS` 和 `HORIZON_DAYS` 决定 Monte Carlo 模拟的规模：抽取多少条路径，以及每条路径向前模拟多远。期限为数个交易周，正是风险委员会会关注不利结果可能如何呈现的时间范围。
# - `CONFIDENCE_LEVELS` 是要报告的损失分位数。其中最深的分位数根据少数模拟路径估计，因此会随随机种子明显变化，应将其理解为数量级估计。
# - `REGIME_LOOKBACK` 是读取市场状态所用的窗口，包括滚动波动率和趋势。它也决定分类器需要等待多久才能开始标记状态。
# - `BEAR_TREND_THRESHOLD` 和 `BULL_TREND_THRESHOLD` 是区分市场下跌与上涨的年化滚动收益；`HIGH_VOL_MULTIPLE` 表示滚动波动率必须高于其自身历史中位数多少倍，才将某日视为压力状态。这三个阈值都是为了将本样本划分为可用组而选取的整齐数值，并非估计所得的边界。

# %% [markdown]
# `max_drawdown` 返回权益曲线相对于此前运行峰值的最负值（百分比，而非财富绝对差额）。下方的压力期重放、敏感性分析和市场状态表格都使用这一回撤定义。


# %%
def max_drawdown(returns_array: np.ndarray) -> float:
    """根据一维收益序列计算百分比形式的最大回撤。"""

    values = np.asarray(returns_array, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("returns_array must be one-dimensional and finite")
    if values.size == 0:
        return 0.0
    if np.any(values <= -1):
        raise ValueError("simple returns must be greater than -100%")

    equity_curve = np.concatenate(([1.0], np.cumprod(1 + values)))
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = equity_curve / running_peak - 1
    return float(drawdown.min())


# %% [markdown]
# <a id="1-historical-data"></a>
#
# ## 1. 历史数据

# %%
# 从规范 ETF 标的池加载分散化投资组合
SYMBOLS = {
    "SPY": "US Equity",
    "EFA": "Int'l Equity",
    "EEM": "EM Equity",
    "AGG": "US Bonds",
    "TLT": "Long Treasury",
    "GLD": "Gold",
    "VNQ": "Real Estate",
}

START_DATE = "2007-01-01"  # 纳入 2008 年危机
END_DATE = "2024-01-01"

etf_filtered = load_etfs(
    symbols=list(SYMBOLS),
    start_date=START_DATE,
    end_date=END_DATE,
).sort(["symbol", "timestamp"])

# 转换为宽表
close_prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .select("timestamp", *SYMBOLS)
    .with_columns(pl.col(list(SYMBOLS)).forward_fill())
    .drop_nulls()
)
returns = (
    close_prices.with_columns(
        (pl.col(symbol) / pl.col(symbol).shift(1) - 1).alias(symbol) for symbol in SYMBOLS
    )
    .drop_nulls()
    .sort("timestamp")
)

print(f"Loaded {returns.height:,} daily returns from canonical data")

# %% [markdown]
# 收益面板涵盖了我们要重放的危机，因此为历史压力测试、假设冲击和模拟尾部情景提供了统一的基础数据集。

# %% [markdown]
# <a id="2-historical-crisis-periods"></a>
#
# ## 2. 历史危机时期
#
# 定义用于分析的主要市场压力事件。每个元组包含两个实际观测到的收盘交易日端点。投资组合收益按 `(start close, end close]` 区间复利，因此起始资金时点明确，纳入的第一笔收益属于 `start` 之后的交易日。

# %%
# 主要历史压力时期
STRESS_PERIODS = {
    "2008 GFC Selloff": ("2008-09-02", "2009-03-09"),
    "2010 Flash Crash and Next Session": ("2010-05-05", "2010-05-07"),
    "2011 US Debt Downgrade Selloff": ("2011-08-03", "2011-08-08"),
    "2015 China Devaluation Selloff": ("2015-08-17", "2015-08-25"),
    "2018 Q4 Selloff": ("2018-10-01", "2018-12-24"),
    "2020 COVID Peak-to-Trough": ("2020-02-19", "2020-03-23"),
    "2022 Tightening Jan-to-Oct Selloff": ("2022-01-03", "2022-10-12"),
}
STRESS_PLOT_LABELS = {
    "2008 GFC Selloff": "2008 GFC",
    "2010 Flash Crash and Next Session": "2010 Flash Crash",
    "2011 US Debt Downgrade Selloff": "2011 Debt Downgrade",
    "2015 China Devaluation Selloff": "2015 China Devaluation",
    "2018 Q4 Selloff": "2018 Q4 Selloff",
    "2020 COVID Peak-to-Trough": "2020 COVID",
    "2022 Tightening Jan-to-Oct Selloff": "2022 Tightening",
}

# %% [markdown]
# 下方的投资组合汇总要求资产收益完整且权重之和为 1。它实现的是一个每天收盘时按固定权重再平衡且不计成本的投资组合。该假设使危机间的比较保持一致，但在压力时期可能高估策略的可实施性。


# %%
def aggregate_portfolio_returns(
    asset_returns: pl.DataFrame,
    portfolio_weights: dict[str, float],
) -> pl.DataFrame:
    """使用经过校验的每日固定权重汇总完整资产收益。"""

    if not np.isclose(sum(portfolio_weights.values()), 1.0, rtol=0, atol=1e-12):
        raise ValueError("portfolio weights must sum to one")
    missing_assets = sorted(set(portfolio_weights) - set(asset_returns.columns))
    if missing_assets:
        raise KeyError(f"missing return columns: {missing_assets}")

    selected = asset_returns.select("timestamp", *portfolio_weights)
    invalid = selected.select(
        pl.any_horizontal(
            [pl.col(asset).is_null() | pl.col(asset).is_nan() for asset in portfolio_weights]
        ).any()
    ).item()
    if invalid:
        raise ValueError("portfolio aggregation does not permit missing returns")
    return selected.select(
        "timestamp",
        pl.sum_horizontal(
            [pl.col(asset) * weight for asset, weight in portfolio_weights.items()]
        ).alias("portfolio_return"),
    )


# %% [markdown]
# 压力测试辅助函数将每个边界视为收盘端点，校验两个端点是否都是实际观测到的交易日，并报告实际纳入的收益日期标签。这样可避免将节假日或周末边界悄悄调整为另一个经济窗口。


# %%
def slice_stress_window(
    returns: pl.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple[pl.DataFrame, date, date]:
    """选择明确区间 `(start close, end close]` 内的收益标签。"""

    if returns.schema.get("timestamp") != pl.Date:
        raise TypeError("stress replay requires canonical daily timestamps with Polars Date dtype")
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    endpoints = returns.filter(pl.col("timestamp").is_in([start, end]))["timestamp"].n_unique()
    if endpoints != 2:
        raise ValueError(f"stress endpoints must be observed sessions: {start} to {end}")
    if start >= end:
        raise ValueError("stress start endpoint must precede the end endpoint")
    period_returns = returns.filter(pl.col("timestamp") > start, pl.col("timestamp") <= end)
    if period_returns.is_empty():
        raise ValueError("stress window contains no return observations")
    return period_returns, start, end


# %% [markdown]
# 区间确定后，分析辅助函数会应用经过校验的投资组合汇总方式，并计算连续收盘到收盘收益的压力统计量。


# %%
def analyze_stress_period(
    returns: pl.DataFrame,
    start_date: str,
    end_date: str,
    portfolio_weights: dict[str, float] | None = None,
) -> dict:
    """分析投资组合在压力时期的表现。"""

    period_returns, start, end = slice_stress_window(returns, start_date, end_date)
    if portfolio_weights is None:
        assets = [column for column in returns.columns if column != "timestamp"]
        portfolio_weights = {symbol: 1 / len(assets) for symbol in assets}
    portfolio_ret = aggregate_portfolio_returns(period_returns, portfolio_weights)
    portfolio_values = portfolio_ret["portfolio_return"].to_numpy()
    cum_return = np.prod(1 + portfolio_values) - 1
    max_dd = max_drawdown(portfolio_values)
    asset_cumulative = {
        asset: np.prod(1 + period_returns[asset].to_numpy()) - 1
        for asset in returns.columns
        if asset != "timestamp"
    }
    return {
        "first_return_label": period_returns["timestamp"].min(),
        "end_close": end,
        "cum_return": cum_return,
        "max_drawdown": max_dd,
        "days": period_returns.height,
        "worst_day": portfolio_values.min(),
        "best_day": portfolio_values.max(),
        "volatility": portfolio_values.std(ddof=1) * np.sqrt(252),
        "asset_returns": asset_cumulative,
    }


# %%
# 使用等权投资组合分析所有压力时期
print("Historical Stress Period Analysis")
print("=" * 70)

stress_results = {}
for name, (start, end) in STRESS_PERIODS.items():
    result = analyze_stress_period(returns, start, end)
    stress_results[name] = result
    print(f"\n{name}: close {start} to close {end}")
    print(
        f"  Return labels: {result['first_return_label']:%Y-%m-%d} to "
        f"{result['end_close']:%Y-%m-%d} ({result['days']} sessions)"
    )
    print(f"  Portfolio:    {result['cum_return'] * 100:+.2f}%")
    print(f"  Max Drawdown: {result['max_drawdown'] * 100:.2f}%")
    print(f"  Worst Day:    {result['worst_day'] * 100:.2f}%")
    print(f"  Volatility:   {result['volatility'] * 100:.1f}% (ann.)")

# %% [markdown]
# 历史重放展示了分散化投资组合在相关性趋同、且防御性配置与股票一同受到考验时的表现。下图便于比较不同危机对各类资产造成的损害模式。

# %%
# 可视化压力时期收益
stress_df = pl.DataFrame(
    [
        {
            "Period": name,
            "Period Return": result["cum_return"] * 100,
            **{SYMBOLS[symbol]: value * 100 for symbol, value in result["asset_returns"].items()},
        }
        for name, result in stress_results.items()
    ]
)
stress_long = stress_df.unpivot(
    index="Period", variable_name="Asset", value_name="Return"
).to_pandas()

fig = px.bar(
    stress_long,
    x="Period",
    y="Return",
    color="Asset",
    barmode="group",
    title="No single asset defends every historical stress window",
    color_discrete_sequence=[
        COLORS["blue"],
        COLORS["amber"],
        COLORS["slate"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["neutral"],
        COLORS["blue_light"],
    ],
)
fig.update_layout(
    xaxis_title="Stress Period",
    yaxis_title="Return (%)",
    height=520,
    margin={"b": 100},
)
fig.update_xaxes(
    tickmode="array",
    tickvals=list(STRESS_PLOT_LABELS),
    ticktext=list(STRESS_PLOT_LABELS.values()),
    tickangle=-20,
    automargin=True,
)
show_plotly_with_alt(
    fig,
    "Grouped bars of return by asset for each historical stress window. The ordering of the assets differs between the equity-led selloffs and the 2022 rate-led one, where the long-duration bond bars turn negative alongside the equity bars instead of offsetting them.",
)

# %% [markdown]
# 分组柱状图揭示了风险治理中的一个重要问题：不同配置在不同类型危机中的承受能力差异很大，因此不能只依据一次历史事件来确定风险限额。

# %% [markdown]
# <a id="3-portfolio-comparison-under-stress"></a>
#
# ## 3. 压力情境下的投资组合比较
#
# 比较不同投资组合配置在压力时期的表现。

# %%
# 定义投资组合配置
PORTFOLIOS = {
    "60/40 Stocks/Bonds": {"SPY": 0.60, "AGG": 0.40},
    "All Weather": {"SPY": 0.30, "TLT": 0.40, "GLD": 0.15, "VNQ": 0.15},
    "Aggressive Equity": {"SPY": 0.60, "EFA": 0.20, "EEM": 0.20},
    "Defensive": {"AGG": 0.40, "TLT": 0.30, "GLD": 0.20, "SPY": 0.10},
}

# %% [markdown]
# 比较辅助函数对所有配置使用相同的明确收盘端点和固定权重汇总方式，并为每个投资组合与窗口组合生成一行整洁数据。


# %%
def compare_portfolios_stress(
    returns: pl.DataFrame,
    portfolios: dict[str, dict[str, float]],
    stress_periods: dict[str, tuple],
) -> pl.DataFrame:
    """比较投资组合在不同压力时期的表现。"""
    results = []

    for period_name, (start, end) in stress_periods.items():
        for port_name, weights in portfolios.items():
            result = analyze_stress_period(returns, start, end, weights)
            results.append(
                {
                    "Period": period_name,
                    "Portfolio": port_name,
                    "Return": result["cum_return"] * 100,
                    "Max DD": result["max_drawdown"] * 100,
                    "Worst Day": result["worst_day"] * 100,
                }
            )

    return pl.DataFrame(results)


# %%
comparison_df = compare_portfolios_stress(returns, PORTFOLIOS, STRESS_PERIODS)

pivot_return = comparison_df.pivot(on="Portfolio", index="Period", values="Return")
portfolio_order = list(PORTFOLIOS)
pivot_return_pd = pivot_return.to_pandas().set_index("Period")

# %% [markdown]
# 在相同危机窗口中比较各类配置，可以看出保护与参与之间的权衡。防御型组合在股市崩盘时损失较少，但当压力来自利率而非增长时，它们并非始终表现最佳。

# %%
# 压力表现热力图
fig = go.Figure(
    data=go.Heatmap(
        z=pivot_return.select(portfolio_order).to_numpy(),
        x=portfolio_order,
        y=pivot_return["Period"].to_list(),
        colorscale=ml4t_diverging(),
        zmid=0,
        text=np.round(pivot_return.select(portfolio_order).to_numpy(), 1),
        texttemplate="%{text}%",
        textfont={"size": 10},
    )
)

fig.update_layout(
    title="Defensive allocations help most when bonds diversify equity losses",
    height=450,
    xaxis_title="Portfolio",
    yaxis_title="Stress window",
    margin={"l": 155},
)
fig.update_yaxes(
    tickmode="array",
    tickvals=list(STRESS_PLOT_LABELS),
    ticktext=list(STRESS_PLOT_LABELS.values()),
    automargin=True,
)
show_plotly_with_alt(
    fig,
    "A heatmap of allocation against crisis window, coloured by return, with the deepest losses concentrated in the equity-heavy allocations during the equity-led crises.",
)

# %% [markdown]
# 热力图为委员会提供了简明视图：可以快速看出哪些投资组合在多个历史事件中都较稳健，哪些则依赖于某一种特定危机模式。

# %% [markdown]
# <a id="4-hypothetical-scenario-analysis"></a>
#
# ## 4. 假设情景分析
#
# 创建用户定义的压力情景，以检验投资组合的韧性。这些冲击向量由人工编写，表示多个资产同时变动。它们并非根据协方差矩阵估计而来，不应被视为经过统计校准的相关冲击。


# %% [markdown]
# 假设情景可以用来检验合理但并不完全等同于任何一个历史窗口的风险暴露。我们先定义一个简单的情景对象。


# %%
@dataclass
class StressScenario:
    """用户定义的压力情景。"""

    name: str
    shocks: dict[str, float]  # 资产 -> 冲击幅度
    description: str = ""


# %%
# 定义假设情景
SCENARIOS = [
    StressScenario(
        name="Equity Crash (-30%)",
        shocks={
            "SPY": -0.30,
            "EFA": -0.35,
            "EEM": -0.40,
            "VNQ": -0.25,
            "AGG": 0.02,
            "TLT": 0.10,
            "GLD": 0.05,
        },
        description="Major equity selloff, flight to quality",
    ),
    StressScenario(
        name="Rising Rates (+200bps)",
        shocks={
            "SPY": -0.10,
            "EFA": -0.08,
            "EEM": -0.15,
            "VNQ": -0.20,
            "AGG": -0.10,
            "TLT": -0.25,
            "GLD": -0.05,
        },
        description="Fed tightening, bond selloff",
    ),
]

# %%
SCENARIOS.append(
    StressScenario(
        name="Stagflation",
        shocks={
            "SPY": -0.20,
            "EFA": -0.25,
            "EEM": -0.30,
            "VNQ": -0.15,
            "AGG": -0.05,
            "TLT": -0.10,
            "GLD": 0.20,
        },
        description="High inflation + recession",
    ),
)

# %%
SCENARIOS.extend(
    [
        StressScenario(
            name="Deflation Crisis",
            shocks={
                "SPY": -0.25,
                "EFA": -0.30,
                "EEM": -0.35,
                "VNQ": -0.30,
                "AGG": 0.05,
                "TLT": 0.20,
                "GLD": -0.10,
            },
            description="Severe deflation, long bonds rally",
        ),
        StressScenario(
            name="EM Crisis",
            shocks={
                "SPY": -0.10,
                "EFA": -0.15,
                "EEM": -0.40,
                "VNQ": -0.05,
                "AGG": 0.02,
                "TLT": 0.05,
                "GLD": 0.10,
            },
            description="Emerging market contagion",
        ),
    ]
)

# %% [markdown]
# 应用情景时，只需对资产冲击进行加权求和。将这段逻辑单独处理，可以让情景表更易审查和复用。


# %%
def apply_scenario(
    portfolio_weights: dict[str, float],
    scenario: StressScenario,
) -> dict:
    """计算压力情景对投资组合的影响。"""
    if not np.isclose(sum(portfolio_weights.values()), 1.0, rtol=0, atol=1e-12):
        raise ValueError("portfolio weights must sum to one")
    missing_shocks = sorted(set(portfolio_weights) - set(scenario.shocks))
    if missing_shocks:
        raise KeyError(f"scenario is missing shocks for: {missing_shocks}")
    portfolio_shock = sum(
        weight * scenario.shocks[asset] for asset, weight in portfolio_weights.items()
    )

    return {
        "scenario": scenario.name,
        "portfolio_shock": portfolio_shock,
        "description": scenario.description,
    }


# %%
# 对所有投资组合应用情景
print("Hypothetical Scenario Analysis")
print("=" * 70)

scenario_results = []
for scenario in SCENARIOS:
    print(f"\n{scenario.name}: {scenario.description}")
    for port_name, weights in PORTFOLIOS.items():
        result = apply_scenario(weights, scenario)
        scenario_results.append(
            {
                "Scenario": scenario.name,
                "Portfolio": port_name,
                "Impact": result["portfolio_shock"] * 100,
            }
        )
        print(f"  {port_name}: {result['portfolio_shock'] * 100:+.1f}%")

scenario_df = pl.DataFrame(scenario_results)

# %% [markdown]
# 情景表是最快捷的检验方式，可用于判断投资组合是否意外地集中押注某一种宏观观点，例如利率下降或通胀温和。

# %%
# 可视化情景影响
pivot_scenario = scenario_df.pivot(on="Portfolio", index="Scenario", values="Impact")

fig = go.Figure(
    data=go.Heatmap(
        z=pivot_scenario.select(portfolio_order).to_numpy(),
        x=portfolio_order,
        y=pivot_scenario["Scenario"].to_list(),
        colorscale=ml4t_diverging(),
        zmid=0,
        text=np.round(pivot_scenario.select(portfolio_order).to_numpy(), 1),
        texttemplate="%{text}%",
    )
)

fig.update_layout(
    title="Hand-authored simultaneous shocks expose each portfolio's macro dependency",
    height=400,
    xaxis_title="Portfolio",
    yaxis_title="Scenario",
    margin={"l": 135},
)
fig.update_yaxes(automargin=True)
show_plotly_with_alt(
    fig,
    "A heatmap of allocation against hand-authored scenario, coloured by modelled impact. The rate-shock row separates the allocations differently from the equity-shock rows.",
)

# %% [markdown]
# 假设情景热力图补充了历史热力图：它在我们主动选择的冲击下考察同一个分散化问题，而不是沿用历史中发生过的冲击。

# %% [markdown]
# <a id="5-univariate-portfolio-return-student-t-monte-carlo"></a>
#
# ## 5. 单变量投资组合收益 Student-t Monte Carlo 模拟
#
# 对*投资组合收益序列*进行模拟，而非模拟底层资产收益；使用对称 Student-t 分布，并根据全样本均值、方差和超额峰度进行拟合。每日抽样独立同分布（iid）：模型不包含序列相关性、波动率聚类、市场状态转变或跨资产相关性的变化。固定权重意味着每天在计入成本前再平衡。Student-t 分布的取值范围在下方没有界限，而简单收益率不能低于亏光全部资金的水平；如果带种子的样本越过这一界限，实现会报错，而不会复利计算不可能出现的路径。


# %%
def student_t_parameters(excess_kurtosis: float, target_std: float) -> tuple[float, float]:
    """返回 Student-t 自由度及与方差匹配的尺度参数。"""

    if excess_kurtosis <= 0:
        raise ValueError("a Student-t distribution cannot match non-positive excess kurtosis")
    if target_std <= 0:
        raise ValueError("target standard deviation must be positive")
    df_t = 6 / excess_kurtosis + 4
    scale_t = target_std * np.sqrt((df_t - 2) / df_t)
    implied_variance = scale_t**2 * df_t / (df_t - 2)
    np.testing.assert_allclose(implied_variance, target_std**2, rtol=1e-12, atol=0)
    return df_t, scale_t


# %% [markdown]
# 本地生成器将 iid 和取值范围假设落实到运行逻辑中。它使用拟合参数返回抽取的日度路径，并拒绝对任何无效的简单收益率进行复利计算。


# %%
def simulate_student_t_paths(
    mu: float,
    sigma: float,
    excess_kurtosis: float,
    n_simulations: int,
    horizon_days: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """使用与方差匹配的尺度参数，抽取 iid 对称 Student-t 路径。"""

    df_t, scale_t = student_t_parameters(excess_kurtosis, sigma)
    rng = np.random.default_rng(seed)
    simulated_daily = stats.t.rvs(
        df_t,
        loc=mu,
        scale=scale_t,
        size=(n_simulations, horizon_days),
        random_state=rng,
    )
    support_violations = int((simulated_daily <= -1).sum())
    if support_violations:
        raise ValueError(f"Student-t sampled {support_violations} simple returns at or below -100%")
    return simulated_daily, df_t, scale_t


# %% [markdown]
# 尾部汇总与抽样分开处理，使计算约定一目了然。VaR 是模拟累计收益的下侧分位数；CVaR 是累计收益低于或等于所配置的第一个置信水平对应分位数的所有路径的均值。


# %%
def summarize_simulated_returns(
    simulated_cum: np.ndarray,
    confidence_levels: tuple[float, ...],
) -> dict[str, float]:
    """汇总模拟累计收益的尾部。"""

    var_results = {
        f"VaR_{level:.1%}": np.percentile(simulated_cum, (1 - level) * 100)
        for level in confidence_levels
    }
    cvar_95 = simulated_cum[simulated_cum <= var_results["VaR_95.0%"]].mean()
    return {
        "mean": simulated_cum.mean(),
        "min": simulated_cum.min(),
        **var_results,
        "CVaR_95": cvar_95,
    }


# %% [markdown]
# 投资组合层面的封装会对日度路径进行复利计算，附加拟合诊断信息，并保留原始分布以供可视化比较。


# %%
def monte_carlo_stress_test(
    returns: pl.DataFrame,
    portfolio_weights: dict[str, float],
    n_simulations: int = N_SIMULATIONS,
    horizon_days: int = HORIZON_DAYS,
    confidence_levels: tuple[float, ...] = CONFIDENCE_LEVELS,
    seed: int = SEED,
) -> dict:
    """
    用于估计尾部 VaR/CVaR 的单变量投资组合收益 Student-t Monte Carlo 模拟。

    模拟相互独立的对称 Student-t 投资组合收益，
    使其自由度与经验超额峰度匹配，并调整尺度参数，
    以重现目标日度方差。
    """
    portfolio_returns = aggregate_portfolio_returns(returns, portfolio_weights)[
        "portfolio_return"
    ].to_numpy()

    mu = portfolio_returns.mean()
    sigma = portfolio_returns.std(ddof=1)
    empirical_skew = stats.skew(portfolio_returns, bias=False)
    excess_kurtosis = stats.kurtosis(portfolio_returns, fisher=True, bias=False)
    simulated_daily, df_t, scale_t = simulate_student_t_paths(
        mu, sigma, excess_kurtosis, n_simulations, horizon_days, seed
    )
    simulated_cum = (1 + simulated_daily).prod(axis=1) - 1

    return {
        **summarize_simulated_returns(simulated_cum, confidence_levels),
        "df_t": df_t,
        "scale_t": scale_t,
        "empirical_excess_kurtosis": excess_kurtosis,
        "empirical_skew_diagnostic_only": empirical_skew,
        "support_violations": 0,
        "distribution": simulated_cum,
    }


# %%
# 为每个投资组合运行 Monte Carlo 模拟
print(f"Monte Carlo stress test: {N_SIMULATIONS:,} paths over {HORIZON_DAYS} trading days")
print("=" * 70)

mc_results = {}
for port_name, weights in PORTFOLIOS.items():
    result = monte_carlo_stress_test(returns, weights)
    mc_results[port_name] = result

    print(f"\n{port_name}:")
    print(f"  Expected:    {result['mean'] * 100:+.2f}%")
    print(f"  95% VaR:     {result['VaR_95.0%'] * 100:.2f}%")
    print(f"  99% VaR:     {result['VaR_99.0%'] * 100:.2f}%")
    print(f"  99.9% VaR:   {result['VaR_99.9%'] * 100:.2f}%")
    print(f"  95% CVaR:    {result['CVaR_95'] * 100:.2f}%")
    print(f"  Worst Case:  {result['min'] * 100:.2f}%")
    print(f"  Student-t df: {result['df_t']:.2f} (symmetric; skew not fitted)")
    print(f"  Support violations: {result['support_violations']}")

# %% [markdown]
# Monte Carlo 部分并不是对下一次危机的预测。它将全样本投资组合矩映射为对称 iid 分布下的一种可能尾部范围。经验偏度仅作为诊断信息展示，不参与对称 Student-t 分布的拟合。

# %%
# 可视化收益分布
fig = go.Figure()

for port_name, result in mc_results.items():
    fig.add_trace(
        go.Histogram(x=result["distribution"] * 100, name=port_name, opacity=0.55, nbinsx=100)
    )

fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(
    title="IID Student-t simulations reveal allocation-specific 20-day tail severity",
    xaxis_title="Return (%)",
    yaxis_title="Frequency",
    barmode="overlay",
    height=450,
    colorway=ml4t_palette(4, categorical=True),
)
show_plotly_with_alt(
    fig,
    "Four overlapping histograms of simulated twenty-day cumulative return, one per allocation, with a dashed line at zero. The equity-heavy distributions are visibly wider on both sides.",
)

# %% [markdown]
# 这些模拟分布最适合用于比较不同配置的尾部严重程度。左尾是关注重点，因为资本和治理约束会在此处生效。

# %% [markdown]
# **各投资组合的分布参数。**
# 当经验超额峰度 $\kappa > 0$ 时，Student-t 的自由度为 $\nu = 6 / \kappa + 4$。
# 其尺度参数为 $s = \sigma\sqrt{(\nu-2)/\nu}$，该参数可保持目标日度方差，因为 $\operatorname{Var}(T)=s^2\nu/(\nu-2)$。$\nu$ 越低，尾部越厚。由于拟合的分布是对称的，偏度仅用于诊断。

# %% tags=["results"]
mc_df_table = pl.DataFrame(
    [
        {
            "portfolio": name,
            "df_t": result["df_t"],
            "excess_kurtosis": result["empirical_excess_kurtosis"],
            "empirical_skew_diagnostic_only": result["empirical_skew_diagnostic_only"],
            "support_violations": result["support_violations"],
        }
        for name, result in mc_results.items()
    ]
)
display(mc_df_table.to_pandas().round(3))

# %% [markdown]
# <a id="6-sensitivity-analysis"></a>
#
# ## 6. 敏感性分析
#
# 检验投资组合表现随参数变化的情况。


# %%
def sensitivity_analysis(
    returns: pl.DataFrame,
    base_weights: dict[str, float],
    asset_to_vary: str,
    weight_range: np.ndarray,
    adjust_asset: str,  # 调整某一权重时要相应调整的资产
) -> pl.DataFrame:
    """
    分析投资组合指标对权重变化的敏感性。

    提高某项资产的权重时，按比例降低另一项资产的权重。
    """
    results = []

    for new_weight in weight_range:
        # 调整权重
        weights = base_weights.copy()
        weight_change = new_weight - base_weights[asset_to_vary]
        weights[asset_to_vary] = new_weight
        weights[adjust_asset] = base_weights[adjust_asset] - weight_change

        port_returns = aggregate_portfolio_returns(returns, weights)["portfolio_return"].to_numpy()
        annual_ret = port_returns.mean() * 252
        annual_vol = port_returns.std(ddof=1) * np.sqrt(252)
        sharpe = annual_ret / annual_vol
        max_dd = max_drawdown(port_returns)

        results.append(
            {
                "weight": new_weight,
                "annual_return": annual_ret,
                "volatility": annual_vol,
                "sharpe": sharpe,
                "max_drawdown": max_dd,
            }
        )

    return pl.DataFrame(results)


# %% [markdown]
# 敏感性分析每次只考察一项设计选择。这里调整简单 60/40 投资组合中的股票权重，观察收益、波动率和回撤如何共同变化。

# %%
# 敏感性分析：调整 60/40 投资组合中的股票配置（SPY）
base_60_40 = {"SPY": 0.60, "AGG": 0.40}
weight_range = np.linspace(0.20, 0.80, 13)

sensitivity_df = sensitivity_analysis(returns, base_60_40, "SPY", weight_range, "AGG")
sensitivity_pd = sensitivity_df.to_pandas()

# %% [markdown]
# 四项指标绘制在共用横轴的独立子图中。它们的单位不同，彼此不能直接比较；若使用同一纵轴，会让人误以为它们可以比较。

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Return vs Equity %",
        "Volatility vs Equity %",
        "Sharpe vs Equity %",
        "Max DD vs Equity %",
    ],
)

fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["annual_return"] * 100,
        mode="lines+markers",
        line_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)

_ = fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["volatility"] * 100,
        mode="lines+markers",
        line_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 将上排保留在内存中后，下排会在笔记本渲染图表前补全整张图。这可以防止不完整的中间 Plotly 子图出现在输出中。

# %%
fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["sharpe"],
        mode="lines+markers",
        line_color=COLORS["slate"],
    ),
    row=2,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=sensitivity_pd["weight"] * 100,
        y=sensitivity_pd["max_drawdown"] * 100,
        mode="lines+markers",
        line_color=COLORS["negative"],
    ),
    row=2,
    col=2,
)

fig.update_xaxes(title_text="SPY weight (%)", row=1, col=1)
fig.update_xaxes(title_text="SPY weight (%)", row=1, col=2)
fig.update_xaxes(title_text="SPY weight (%)", row=2, col=1)
fig.update_xaxes(title_text="SPY weight (%)", row=2, col=2)
fig.update_yaxes(title_text="Annualized return (%)", row=1, col=1)
fig.update_yaxes(title_text="Annualized volatility (%)", row=1, col=2)
fig.update_yaxes(title_text="Sharpe ratio", row=2, col=1)
fig.update_yaxes(
    title_text="Maximum drawdown (%)",
    range=[sensitivity_df["max_drawdown"].min() * 110, 0],
    row=2,
    col=2,
)
fig.update_layout(
    title="Equity weight exposes the return-drawdown tradeoff", height=650, showlegend=False
)
show_plotly_with_alt(
    fig,
    "Four panels of annualized return, annualized volatility, Sharpe ratio and maximum drawdown against equity weight, each on its own vertical scale over the same horizontal range. Return and volatility rise with equity weight while the Sharpe ratio falls and the drawdown deepens.",
)

# %% [markdown]
# 该面板将压力管理视为前沿问题，而非寻找单一最优点。它展示股票权重上升时收益、波动率、风险调整后表现和回撤如何共同变化；并不假设样本内夏普比率最高的配置在样本外仍会保持最佳。

# %% [markdown]
# <a id="7-regime-based-stress-analysis-with-lagged-state"></a>
#
# ## 7. 基于滞后市场状态的压力分析
#
# 应用于收益日 $t$ 的状态标签，必须在该日收益实现之前就已确定。因此，趋势和波动率使用此前已完成的 60 个 SPY 交易日。高波动率参考水平是滚动波动率的扩展中位数，同样滞后一个交易日。这个时点状态避免了使用全样本中位数带来的前视偏差，也避免了与当日收益的内生性。此类标签仍只是简单的诊断规则，并非经过优化或验证的交易信号。


# %%
def classify_regime(returns: pl.DataFrame, lookback: int = REGIME_LOOKBACK) -> pl.DataFrame:
    """根据截至 t-1 收盘时可得的 SPY 状态，对第 t 日进行分类。"""

    values = returns["SPY"].to_numpy()
    trailing_vol = np.full(values.size, np.nan)
    labels: list[str | None] = [None] * values.size
    for end in range(lookback - 1, values.size):
        trailing_vol[end] = values[end - lookback + 1 : end + 1].std(ddof=1) * np.sqrt(252)

    for t in range(lookback, values.size):
        historical_vol = trailing_vol[:t][np.isfinite(trailing_vol[:t])]
        if historical_vol.size < lookback:
            continue
        trend = values[t - lookback : t].mean() * 252
        volatility = trailing_vol[t - 1]
        vol_reference = np.median(historical_vol)
        if trend < BEAR_TREND_THRESHOLD:
            labels[t] = "Bear"
        elif trend > BULL_TREND_THRESHOLD and volatility < vol_reference:
            labels[t] = "Bull"
        elif volatility > vol_reference * HIGH_VOL_MULTIPLE:
            labels[t] = "High Vol"
        else:
            labels[t] = "Calm"

    return pl.DataFrame({"timestamp": returns["timestamp"], "regime": labels})


# %% tags=["results"]
# 使用 SPY 划分市场状态
regimes = classify_regime(returns.select("timestamp", "SPY"))

print("Market Regime Distribution")
print("=" * 40)
display(regimes.group_by("regime", maintain_order=True).len().to_pandas())

# %% [markdown]
# 市场状态计数可说明样本是否主要由平静市场构成，或是否包含足够多的压力观测值，从而使市场状态比较具有参考意义。

# %% [markdown]
# 下一个辅助函数根据上面的市场状态标签，汇总投资组合在各状态下的表现。


# %%
def analyze_by_regime(
    returns: pl.DataFrame,
    regimes: pl.DataFrame,
    portfolio_weights: dict[str, float],
) -> pl.DataFrame:
    """按滞后市场状态计算投资组合的条件单日指标。"""

    aligned = aggregate_portfolio_returns(returns, portfolio_weights).join(regimes, on="timestamp")
    return (
        aligned.drop_nulls("regime")
        .group_by("regime", maintain_order=True)
        .agg(
            pl.len().alias("Days"),
            (pl.col("portfolio_return").mean() * 252 * 100).alias("Ann Return"),
            (pl.col("portfolio_return").std() * np.sqrt(252) * 100).alias("Ann Vol"),
            (
                pl.col("portfolio_return").mean() / pl.col("portfolio_return").std() * np.sqrt(252)
            ).alias("Sharpe"),
            (pl.col("portfolio_return").min() * 100).alias("Worst Day"),
        )
        .filter(pl.col("Days") > 20)
        .rename({"regime": "Regime"})
    )


# %% tags=["results"]
# 按市场状态分析各投资组合
print("\nPerformance by Market Regime")
print("=" * 70)

regime_results = {}
regime_tables = []
for port_name, weights in PORTFOLIOS.items():
    regime_df = analyze_by_regime(returns, regimes, weights)
    regime_results[port_name] = regime_df
    regime_tables.append(regime_df.with_columns(pl.lit(port_name).alias("Portfolio")))

regime_summary = pl.concat(regime_tables).select(
    "Portfolio", "Regime", "Days", "Ann Return", "Ann Vol", "Sharpe", "Worst Day"
)
display(regime_summary.to_pandas().round(2))

# %% [markdown]
# 条件单日指标将静态压力测试与时变风险联系起来。投资组合即使全样本平均表现尚可，在熊市或高波动状态下仍可能收益不佳。这里有意不报告最大回撤：将同一市场状态下不连续的交易日拼接起来，会虚构一条没有投资者实际经历过的财富路径。

# %% [markdown]
# <a id="8-stress-test-summary-report"></a>
#
# ## 8. 压力测试总结报告
#
# 一张简洁的决策表为每种配置保留最差历史窗口、最差手工编写情景和模拟尾部指标，而不重新计算或重复前面各节的内容。


# %% tags=["results"]
summary_rows = []
for portfolio_name in PORTFOLIOS:
    historical = (
        comparison_df.filter(pl.col("Portfolio") == portfolio_name)
        .sort("Return")
        .row(0, named=True)
    )
    hypothetical = (
        scenario_df.filter(pl.col("Portfolio") == portfolio_name).sort("Impact").row(0, named=True)
    )
    mc = mc_results[portfolio_name]
    summary_rows.append(
        {
            "Portfolio": portfolio_name,
            "Worst Historical Window": historical["Period"],
            "Historical Return (%)": historical["Return"],
            "Worst Hand-Authored Scenario": hypothetical["Scenario"],
            "Scenario Impact (%)": hypothetical["Impact"],
            "Simulated 95% VaR (%)": mc["VaR_95.0%"] * 100,
            "Simulated 95% CVaR (%)": mc["CVaR_95"] * 100,
        }
    )

stress_report = pl.DataFrame(summary_rows)
display(stress_report.to_pandas().round(2))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
gfc = pivot_return_pd.loc["2008 GFC Selloff"]
tightening = pivot_return_pd.loc["2022 Tightening Jan-to-Oct Selloff"]
tail_cvar = {name: result["CVaR_95"] * 100 for name, result in mc_results.items()}
aggressive_bear = (
    regime_results["Aggressive Equity"].filter(pl.col("Regime") == "Bear").row(0, named=True)
)
gfc_best, gfc_worst = gfc.idxmax(), gfc.idxmin()
tightening_best, tightening_worst = tightening.idxmax(), tightening.idxmin()
tail_best = max(tail_cvar, key=tail_cvar.get)
tail_worst = min(tail_cvar, key=tail_cvar.get)
display(
    Markdown(
        f"In the 2008 selloff, {gfc_best} returned {gfc[gfc_best]:+.1f}% against "
        f"{gfc_worst}'s {gfc[gfc_worst]:+.1f}%. In the 2022 tightening the ordering changed: "
        f"{tightening_best} returned {tightening[tightening_best]:+.1f}% and "
        f"{tightening_worst} returned {tightening[tightening_worst]:+.1f}%. Simulated expected "
        f"shortfall runs from {tail_cvar[tail_best]:.1f}% for {tail_best} to "
        f"{tail_cvar[tail_worst]:.1f}% for {tail_worst}. Aggressive Equity's worst observed day "
        f"in a Bear state was {aggressive_bear['Worst Day']:.1f}%."
    )
)

# %% [markdown]
# 1. **重放多场危机，因为它们并非同一种冲击。** 2008 年，保护投资组合的是没有股票敞口的资产；到了 2022 年，这些资产反而成为亏损来源，因为当时的冲击来自利率，而非增长。用单一历史窗口检验一种配置，实际上只是在检验单一机制。
#
# 2. **把情景写成对所有资产的同步冲击，而不是只冲击一种资产。** 危机同时影响所有资产，也会改变它们之间的相关性。只冲击一种持仓、而让其他资产维持历史关系，会保留危机中已经消失的分散化效果，因而低估损失。
#
# 3. **解读模拟分位数前，先使模拟分布的尾部与数据相匹配。** 即使均值和方差与数据相同，正态分布抽样仍会低估这里的所有尾部损失，因为日收益落在极端值上的概率质量远高于正态分布所允许的水平。至少应将自由度与观测到的超额峰度匹配，并重新缩放以保持方差。
#
# 4. **说明模拟忽略了哪些因素。** 独立日度抽样不包含波动率聚类、市场状态变化或跨资产依赖关系变化；也就是说，它没有包含任何使真实危机成为危机的机制。结果只是将矩映射为一个尾部范围，并非对下一步会发生什么的概率分布。
#
# 5. **根据早于被标记日期的信息划分市场状态。** 这里的趋势和波动率都截至前一日收盘，比较所用的参考水平也会随时间扩展。若状态标签使用当天自身的收益，任何条件风险数值看起来都会比实际情况好得多。
#
# 6. **根据支撑路径数量谨慎解读最深分位数。** 这里报告的最极端置信水平仅依据少数抽样路径估计，因此会随随机种子变化。应将其作为数量级报告，或抽取足够多的路径以稳定估计。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 历史窗口的日期是手工指定的。边界移动几周，就会改变重放中每一笔收益；这里没有检验比较结果对这些日期的敏感程度。
# - 手工编写的情景是对冲击表现形式的判断。它们内部一致，但没有经过任何校准。
# - 模拟对整个样本拟合一个对称分布。真实收益存在偏度；这里将偏度作为诊断信息报告，但对称分布拟合并未使用它。
# - 固定权重意味着投资组合每天都要再平衡且不产生成本。危机期间每日再平衡意味着要在流动性最差时进行最多的交易；`18_transaction_costs` 会对这些交易定价，而本笔记本没有计入。
# - 市场状态阈值是根据本样本自身的波动率分布选取的整齐数值，因此状态划分只反映这一时期的特征。
#
# **下一节**：`07_drift_detection` 将从离线情景测试转向监控实际运行的模型，以便发现其输入何时不再类似于训练数据。
#
# **教材对应内容**：第 19 章第 19.6 节。
