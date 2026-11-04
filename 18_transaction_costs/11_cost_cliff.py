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
# <a id="the-cost-cliff-intraday-strategy-reality-check"></a>
#
# # 成本悬崖：日内策略现实检验
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 展示交易成本如何压垮日内策略。即使策略毛 Sharpe 很高，在将明确的执行成本构成计入换手率后，也可能变得无利可图或仅有微薄利润。
#
# **核心观点**：“成本悬崖”是执行成本拖累耗尽毛收益时对应的换手率水平。成本应按成交名义金额计收，因此相关的交易活动指标是组合 NAV 换手率，而非原始交易笔数。
#
# **重要性：**
# - 日内策略是否可行取决于它实际能够实现的执行成本构成
# - 必须将成本假设与市场实测输入分开
# - 同一假设毛收益在不同执行成本构成下可能存活，也可能失效
#
# **学习目标**
# - 量化明确的日内成本构成对毛收益到净收益的影响
# - 在同一收益序列上比较跨价成交、分拆执行和被动成交假设
# - 估计目标净 Sharpe 所隐含的换手率上限
# - 将成本悬崖作为检验日内策略主张是否合理的发布前检查
#
# **书中对应内容：**第18章第18.8节（设计实用的成本护栏）
#
# **前置条件：**阅读 [`02_spread_estimation`](02_spread_estimation.ipynb) 了解真实点差，并阅读
# [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb) 了解较低频率下的护栏分析框架。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""成本悬崖——日内 Sharpe 衰减与盈亏平衡换手率分析。"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

import utils  # noqa: F401
from data import load_nasdaq100_bars
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 成本构成所依据的散户半点差，是根据下方设定窗口内真实 AlgoSeek
# NASDAQ-100 分钟报价测得的。

# %% tags=["parameters"]
SPREAD_START_DATE = "2021-12-01"
SPREAD_END_DATE = "2021-12-31"

# %% [markdown]
# <a id="1-anchoring-the-spread-to-real-nasdaq-100-quotes"></a>
#
# ## 1. 使用真实 NASDAQ-100 报价确定点差锚点
#
# 只有驱动成本悬崖的点差来自真实数据，分析才可信。我们加载 AlgoSeek NASDAQ-100 分钟线，计算各区间的相对报价点差，再取各品种成交量加权点差的**横截面**分布。对于交易整个指数的策略，应以中位数品种而非流动性最高的超大盘股作为锚点。


# %%
def measure_nasdaq100_spreads(start_date: str, end_date: str) -> pl.DataFrame:
    """计算常规交易时段内各品种成交量加权的相对报价点差（基点）。"""
    return (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .select("symbol", "timestamp", "volume", "close_bid_price", "close_ask_price")
        .filter(
            (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") >= pl.col("close_bid_price"))
            & (pl.col("volume") > 0)
        )
        .with_columns(
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
            rel_spread_bps=(
                (pl.col("close_ask_price") - pl.col("close_bid_price"))
                / ((pl.col("close_ask_price") + pl.col("close_bid_price")) / 2)
                * 1e4
            ),
        )
        .filter((pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960))
        .group_by("symbol")
        .agg(
            vw_rel_spread_bps=(pl.col("rel_spread_bps") * pl.col("volume")).sum()
            / pl.col("volume").sum()
        )
        .sort("vw_rel_spread_bps")
        .collect()
    )


# %% [markdown]
# <a id="measure-the-empirical-spread-anchor"></a>
#
# ### 测量实证点差锚点

# %%
spread_df = measure_nasdaq100_spreads(SPREAD_START_DATE, SPREAD_END_DATE)
if spread_df.is_empty():
    raise ValueError("no valid NASDAQ-100 spread observations were available")
median_rel_spread_bps = float(spread_df["vw_rel_spread_bps"].median())
if not math.isfinite(median_rel_spread_bps) or median_rel_spread_bps <= 0:
    raise ValueError("the measured median relative spread must be finite and positive")
# 跨价成交一次的成本是报价点差的一半。
MEASURED_HALF_SPREAD_BPS = median_rel_spread_bps / 2.0

print(f"NASDAQ-100 symbols measured: {spread_df.height}")
print(f"Median per-symbol relative spread: {median_rel_spread_bps:.2f} bps")
print(f"Measured half-spread (cost to cross): {MEASURED_HALF_SPREAD_BPS:.2f} bps")
print(f"Most liquid name:  {spread_df['vw_rel_spread_bps'][0]:.2f} bps")
print(f"Least liquid name: {spread_df['vw_rel_spread_bps'][-1]:.2f} bps")

# %% [markdown]
# <a id="inspect-the-cross-sectional-distribution"></a>
#
# ### 检查横截面分布

# %%
fig = go.Figure()
fig.add_histogram(
    x=spread_df["vw_rel_spread_bps"].to_list(), nbinsx=30, marker_color=COLORS["blue"]
)
fig.add_vline(
    x=median_rel_spread_bps,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Median {median_rel_spread_bps:.1f} bps",
)
fig.update_layout(
    title="Relative spread across the NASDAQ-100 symbols",
    xaxis_title="Relative spread (bps)",
    yaxis_title="Number of symbols",
    height=380,
)
show_plotly_with_alt(
    fig,
    "A histogram of volume-weighted relative spread, one observation per index member, counts "
    "on the vertical axis. The distribution is right-skewed: most symbols fall in the "
    "narrow-spread bars on the left, and a thin tail of individual symbols runs out to roughly "
    "three times the median. A dashed vertical line marks the median and is labelled with it.",
)

# %% [markdown]
# **发现**：横截面分布说明，为覆盖广泛投资范围的策略采用超大盘股报价作为执行锚点并不具有代表性。下方使用的实证跨价成本输入来自各品种点差的中位数。当参与率随市场成交量变化时，这一成交量加权估计最具参考价值。样本仅包含授权数据窗口内出现的品种；本 notebook 不对历史时点的指数成分或收益筛选作任何主张。

# %% [markdown]
# <a id="2-intraday-cost-components"></a>
#
# ## 2. 日内成本组成
#
# 日内交易会产生多层成本。点差项采用上方实测的半点差；市场冲击、滑点和费用则是在此基础上叠加的机构成本假设。


# %%
@dataclass
class IntradayCostStack:
    """按单边计、以基点表示的每单位成交名义金额执行成本假设。"""

    spread_half: float = 3.0
    market_impact: float = 2.0
    slippage: float = 1.5
    commission: float = 0.5
    exchange_fee: float = 0.3
    clearing_fee: float = 0.1

    @property
    def one_way_bps(self) -> float:
        """每单位成交名义金额的单边总成本（基点）。"""
        return (
            self.spread_half
            + self.market_impact
            + self.slippage
            + self.commission
            + self.exchange_fee
            + self.clearing_fee
        )

    @property
    def round_trip_bps(self) -> float:
        """每单位往返成交名义金额的往返总成本（基点）。"""
        return 2 * self.one_way_bps


# %% [markdown]
# <a id="cost-scenario-presets"></a>
#
# ### 成本场景预设
#
# 只有跨价点差经过实测。分拆执行的点差比例、被动成交点差成本、价格冲击、滑点和费用均为示例假设，用于单独考察执行质量敏感性，并非对某个经纪商、机构或 HFT 策略的估计。

# %%
CROSSING = IntradayCostStack(
    spread_half=MEASURED_HALF_SPREAD_BPS,  # 跨价成交并支付全部实测半点差
    market_impact=3.0,
    slippage=2.0,
    commission=0.0,  # 免佣经纪商
    exchange_fee=0.3,
    clearing_fee=0.1,
)

WORKED_ORDER = IntradayCostStack(
    spread_half=0.375 * MEASURED_HALF_SPREAD_BPS,  # 分拆执行仅跨越部分点差
    market_impact=2.5,
    slippage=1.0,
    commission=0.3,
    exchange_fee=0.2,
    clearing_fee=0.05,
)

PASSIVE_LOW_COST = IntradayCostStack(
    spread_half=0.0,  # 假设被动成交，不承担逆向选择导致的点差拖累
    market_impact=0.5,
    slippage=0.2,
    commission=0.05,
    exchange_fee=-0.2,  # 示例做市返佣
    clearing_fee=0.02,
)

# %% [markdown]
# <a id="compare-scenario-inputs"></a>
#
# ### 比较场景输入

# %%
print("Intraday Cost Comparison (bps):")
cost_rows = []
for component in [
    "spread_half",
    "market_impact",
    "slippage",
    "commission",
    "exchange_fee",
    "clearing_fee",
]:
    cost_rows.append(
        {
            "Component": component,
            "Crossing": getattr(CROSSING, component),
            "Worked order": getattr(WORKED_ORDER, component),
            "Passive low-cost": getattr(PASSIVE_LOW_COST, component),
        }
    )
cost_rows.append(
    {
        "Component": "TOTAL (one-way)",
        "Crossing": CROSSING.one_way_bps,
        "Worked order": WORKED_ORDER.one_way_bps,
        "Passive low-cost": PASSIVE_LOW_COST.one_way_bps,
    }
)
cost_rows.append(
    {
        "Component": "TOTAL (round-trip)",
        "Crossing": CROSSING.round_trip_bps,
        "Worked order": WORKED_ORDER.round_trip_bps,
        "Passive low-cost": PASSIVE_LOW_COST.round_trip_bps,
    }
)
pl.DataFrame(cost_rows)

# %% [markdown]
# **发现**：往返成本构成设定了基准收益门槛。在计入 alpha 之前，跨价场景就已经落后几个基点。两个较低成本构成仅用于敏感性分析；部署前必须通过实际执行流程验证其假设。

# %% [markdown]
# <a id="3-hypothetical-intraday-strategy-profiles"></a>
#
# ## 3. 假设的日内策略范型
#
# 这些范型有意设为假设场景。它们指定毛 Sharpe、年化波动率和组合 NAV 的往返换手率。本节不拟合也不测试任何信号。日往返换手率按 NAV 的单位衡量已开仓并平仓的名义金额，与实现该换手率需要多少笔子订单无关。


# %%
class IntradayStrategy(NamedTuple):
    """假设的毛收益表现和组合换手率。"""

    name: str
    gross_sharpe: float  # 毛 Sharpe
    annual_vol: float  # 年化波动率
    round_trip_nav_turnover_per_day: float


HIGH_TURNOVER = IntradayStrategy(
    name="High turnover",
    gross_sharpe=2.5,
    annual_vol=0.20,
    round_trip_nav_turnover_per_day=1.0,
)

MODERATE_TURNOVER = IntradayStrategy(
    name="Moderate turnover",
    gross_sharpe=2.0,
    annual_vol=0.15,
    round_trip_nav_turnover_per_day=0.4,
)

LOW_TURNOVER = IntradayStrategy(
    name="Low turnover",
    gross_sharpe=1.5,
    annual_vol=0.12,
    round_trip_nav_turnover_per_day=0.1,
)


# %% [markdown]
# <a id="net-performance-calculator"></a>
#
# ### 净收益计算器
#
# 令 $\tau$ 表示日往返 NAV 换手率，$c_{rt}$ 表示以基点计的往返执行成本，$S_g$ 表示毛 Sharpe，$\sigma$ 表示年化波动率。若每年有 $D$ 个交易日，且成本拖累为确定值，则：
#
# $$C_{ann} = D\tau\frac{c_{rt}}{10^4}, \qquad
# S_n = \frac{S_g\sigma - C_{ann}}{\sigma}.$$
#
# 该近似会改变年化收益，但不会改变年化波动率。


# %%
def calculate_intraday_net_performance(
    strategy: IntradayStrategy,
    costs: IntradayCostStack,
    trading_days: int = 252,
) -> dict[str, float | str]:
    """对假设的毛收益范型应用确定性执行成本拖累。"""
    if strategy.annual_vol <= 0:
        raise ValueError("annual_vol must be positive")
    if strategy.round_trip_nav_turnover_per_day < 0:
        raise ValueError("round-trip NAV turnover cannot be negative")
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")

    gross_return = strategy.gross_sharpe * strategy.annual_vol
    annual_round_trip_nav_turnover = strategy.round_trip_nav_turnover_per_day * trading_days

    annual_cost_bps = annual_round_trip_nav_turnover * costs.round_trip_bps
    annual_cost = annual_cost_bps / 10000
    net_return = gross_return - annual_cost

    net_sharpe = net_return / strategy.annual_vol

    return {
        "strategy": strategy.name,
        "gross_sharpe": strategy.gross_sharpe,
        "gross_return": gross_return,
        "daily_round_trip_nav_turnover": strategy.round_trip_nav_turnover_per_day,
        "annual_round_trip_nav_turnover": annual_round_trip_nav_turnover,
        "round_trip_cost_bps": costs.round_trip_bps,
        "annual_cost_bps": annual_cost_bps,
        "annual_cost": annual_cost,
        "net_return": net_return,
        "net_sharpe": net_sharpe,
    }


# %% [markdown]
# <a id="4-the-cost-cliff-demonstration"></a>
#
# ## 4. 成本悬崖示例
#
# 现在将每种示例执行成本构成应用于所有假设策略范型。计算中将成本视为确定性收益拖累，并固定年化波动率。分析不含融资、税费、被动成交风险和实际价格冲击的不确定性，因此这是敏感性分析，而非回测或容量估计。

# %%
strategies = [HIGH_TURNOVER, MODERATE_TURNOVER, LOW_TURNOVER]
cost_scenarios = [
    ("Crossing", CROSSING),
    ("Worked order", WORKED_ORDER),
    ("Passive low-cost", PASSIVE_LOW_COST),
]

results = []
for strategy in strategies:
    for cost_name, costs in cost_scenarios:
        perf = calculate_intraday_net_performance(strategy, costs)
        perf["cost_type"] = cost_name
        results.append(perf)

results_df = pl.DataFrame(results)

# %% [markdown]
# <a id="5-visualizing-the-cost-cliff"></a>
#
# ## 5. 成本悬崖可视化

# %%
colors = {
    "Crossing": COLORS["negative"],
    "Worked order": COLORS["amber"],
    "Passive low-cost": COLORS["positive"],
}
patterns = {"Crossing": "/", "Worked order": "x", "Passive low-cost": "."}
fig = go.Figure()
x_labels = [strategy.name for strategy in strategies]
fig.add_trace(
    go.Bar(
        x=x_labels,
        y=[strategy.gross_sharpe for strategy in strategies],
        name="Gross Sharpe",
        marker_color=COLORS["blue"],
        text=[f"{strategy.gross_sharpe:.2f}" for strategy in strategies],
        textposition="outside",
    )
)

for cost_name, _costs in cost_scenarios:
    subset = results_df.filter(pl.col("cost_type") == cost_name)
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=subset["net_sharpe"].to_list(),
            name=cost_name,
            marker_color=colors[cost_name],
            marker_pattern_shape=patterns[cost_name],
            text=[f"{value:.2f}" for value in subset["net_sharpe"]],
            textposition="outside",
        )
    )

# %% [markdown]
# <a id="add-the-scenario-threshold"></a>
#
# ### 添加场景阈值

# %%
fig.add_hline(
    y=0.5,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Scenario threshold",
    annotation_position="top left",
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"])
fig.update_layout(
    title="Gross and net Sharpe by cost structure and turnover profile",
    yaxis_title="Sharpe Ratio",
    xaxis_title="Hypothetical strategy profile",
    barmode="group",
    height=450,
    showlegend=True,
)

show_plotly_with_alt(
    fig,
    "Grouped bars of Sharpe ratio, one group per turnover profile, each holding the gross Sharpe "
    "and the net Sharpe under three cost structures, every bar labelled with its value. The gross "
    "bar is the tallest in every group and the crossing bar the shortest, with passive low-cost "
    "the tallest of the three net bars. The spread between the net bars narrows sharply from the "
    "high-turnover group to the low-turnover one, where all three land close to the gross bar. A "
    "dashed horizontal line marks the scenario threshold, and the high-turnover crossing bar is "
    "the only one that falls below it.",
)

# %% [markdown]
# <a id="quantitative-reading"></a>
#
# ### 定量解读

# %%
high_crossing = results_df.filter(
    (pl.col("strategy") == HIGH_TURNOVER.name) & (pl.col("cost_type") == "Crossing")
).row(0, named=True)
display(
    Markdown(
        f"**Finding**: for the high-turnover profile, the crossing stack reduces "
        f"Sharpe from **{HIGH_TURNOVER.gross_sharpe:.2f}** to "
        f"**{high_crossing['net_sharpe']:.2f}**, with annual cost drag of "
        f"**{high_crossing['annual_cost']:.1%} of NAV**."
    )
)

# %% [markdown]
# 该比较仅隔离不同成本假设，并不能证明策略实际能够获得被动成交
# 或分拆执行的条件。

# %% [markdown]
# <a id="6-annual-cost-as-percentage-of-gross-return"></a>
#
# ## 6. 年成本占毛收益的比例

# %% [markdown]
# 在波动率固定的近似下，下方比值也等于 Sharpe 的降低比例；因此单独绘制 Sharpe 衰减图会重复呈现相同信息。

# %%
cost_share_df = results_df.with_columns(
    (pl.col("annual_cost") / pl.col("gross_return") * 100).alias("cost_pct_gross")
)

# %% [markdown]
# <a id="compare-return-budget-consumption"></a>
#
# ### 比较收益预算消耗

# %%
fig = go.Figure()

strategy_colors = {
    "High turnover": COLORS["negative"],
    "Moderate turnover": COLORS["amber"],
    "Low turnover": COLORS["blue"],
}
strategy_patterns = {"High turnover": "/", "Moderate turnover": "x", "Low turnover": "."}

for strategy in strategies:
    subset = cost_share_df.filter(pl.col("strategy") == strategy.name)

    fig.add_trace(
        go.Bar(
            x=subset["cost_type"].to_list(),
            y=subset["cost_pct_gross"].to_list(),
            name=strategy.name,
            marker_color=strategy_colors[strategy.name],
            marker_pattern_shape=strategy_patterns[strategy.name],
            text=[f"{value:.0f}%" for value in subset["cost_pct_gross"]],
            textposition="outside",
        )
    )

fig.add_hline(
    y=100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="100% = gross return consumed",
)

fig.update_layout(
    title="Annual cost as a share of gross return, by cost structure",
    yaxis_title="Cost as % of Gross Return",
    xaxis_title="Cost Structure",
    barmode="group",
    height=400,
)

show_plotly_with_alt(
    fig,
    "Grouped bars of annual cost as a share of gross return, one group per cost structure and "
    "one bar per turnover profile, every bar labelled. Within each group the bars fall from high "
    "to low turnover. The crossing group is by far the tallest and its high-turnover bar nearly "
    "reaches the dashed line marking the whole of gross return; the passive low-cost group is "
    "barely off the axis.",
)

# %% [markdown]
# **发现**：成本占毛收益的比例，是检验日内策略主张是否合理的最清晰指标。一旦年度成本接近全部毛收益，策略就没有余量承受模型误差、滑点偏差或实盘表现退化。

# %% [markdown]
# <a id="7-break-even-turnover-analysis"></a>
#
# ## 7. 盈亏平衡换手率分析


# %%
def calculate_break_even_turnover(
    target_net_sharpe: float,
    gross_sharpe: float,
    annual_vol: float,
    costs: IntradayCostStack,
    trading_days: int = 252,
) -> float:
    """达到目标净 Sharpe 时允许的最大日往返 NAV 换手率。"""
    if annual_vol <= 0:
        raise ValueError("annual_vol must be positive")
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")

    gross_return = gross_sharpe * annual_vol
    target_net_return = target_net_sharpe * annual_vol
    max_annual_cost = max(0.0, gross_return - target_net_return)

    round_trip_cost = costs.round_trip_bps / 10000

    if round_trip_cost <= 0:
        return math.inf if max_annual_cost > 0 else 0.0

    max_annual_turnover = max_annual_cost / round_trip_cost
    return max_annual_turnover / trading_days


# %% [markdown]
# <a id="compute-the-turnover-ceilings"></a>
#
# ### 计算换手率上限

# %%
be_rows = []
for gs in [1.5, 2.0, 2.5, 3.0]:
    row = {"Gross Sharpe": gs}
    for cost_name, cost_obj in cost_scenarios:
        max_turnover = calculate_break_even_turnover(
            target_net_sharpe=0.5,
            gross_sharpe=gs,
            annual_vol=0.15,
            costs=cost_obj,
        )
        row[cost_name] = max_turnover
    be_rows.append(row)
break_even_df = pl.DataFrame(be_rows)

# %% [markdown]
# <a id="compare-the-cost-scenarios"></a>
#
# ### 比较成本场景
#
# 低成本场景允许的换手率远高于跨价场景，因此纵轴使用对数刻度以便清晰显示三条曲线。

# %%
line_dashes = {
    "Crossing": "solid",
    "Worked order": "dash",
    "Passive low-cost": "dot",
}
marker_symbols = {
    "Crossing": "circle",
    "Worked order": "square",
    "Passive low-cost": "diamond",
}

fig = go.Figure()
for cost_name, _cost_obj in cost_scenarios:
    values = break_even_df[cost_name].to_list()
    fig.add_trace(
        go.Scatter(
            x=break_even_df["Gross Sharpe"].to_list(),
            y=values,
            name=cost_name,
            mode="lines+markers+text",
            line=dict(color=colors[cost_name], dash=line_dashes[cost_name]),
            marker=dict(symbol=marker_symbols[cost_name], size=8),
            text=["", "", "", f"{values[-1]:.2f}"],
            textposition="top center",
        )
    )

fig.update_layout(
    title="Maximum daily turnover against gross Sharpe, by cost structure",
    xaxis_title="Gross Sharpe",
    yaxis_title="Maximum daily round-trip NAV turnover (log scale)",
    yaxis_type="log",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Three rising lines of maximum sustainable daily turnover against gross Sharpe, one per cost "
    "structure, on a logarithmic vertical axis with the right-hand endpoints labelled. The lines "
    "never cross: the passive low-cost line sits an order of magnitude above the crossing line "
    "across the whole Sharpe range, with the worked-order line between them.",
)

# %% [markdown]
# **解读**：盈亏平衡曲线将成本假设转换为组合换手率上限。若不知道每笔交易的名义金额，就无法有效地按交易笔数设定上限。

# %% [markdown]
# <a id="8-cost-structure-comparison"></a>
#
# ## 8. 成本结构比较

# %% [markdown]
# <a id="key-insights"></a>
#
# ### 关键洞见
#
# 1. **高换手下跨价执行容易失效**：计入点差、冲击和费用后，高换手率范型可能跌破场景门槛。
#
# 2. **执行质量很重要**：相较跨价执行，降低单位成交名义金额的成本可显著扩大可行换手率容量。
#
# 3. **可行性门槛**：所选净 Sharpe 门槛是场景诊断指标，并非普遍适用的部署规则。
#
# 4. **回测为何会高估日内优势**：过于乐观的滑点假设以及不完整的点差/冲击建模，可能掩盖真实的成本悬崖。
#
# 5. **实用规则**：若在预期 NAV 换手率下，保守成本假设会耗尽收益预算，就应拒绝该日内策略方案。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **成本悬崖由换手率决定**：年化往返成本与组合 NAV 换手率呈线性关系，而非与未缩放的交易笔数成比例。
# - **跨价执行是成本最高的情形**：以实测 NASDAQ-100 半点差中位数为锚点时，跨价成本构成造成的收益拖累最大。
# - **成本占毛收益的比例是最清晰的诊断指标**：一旦年成本超过毛收益，策略就没有余量承受模型误差、实盘退化或滑点偏差。
# - **盈亏平衡换手率是部署护栏**：在目标净 Sharpe 下求出每日往返 NAV 换手率上限，就能将其与拟议组合直接比较。
# - **实测量与假设量**：半点差来自真实 NASDAQ-100 报价；市场冲击、滑点和费用是示例成本假设，毛 Sharpe/换手率范型是假设的敏感性场景。本 notebook 不估计 OFI 信号，也不模拟 HFT 成交。
#
# **下一步**：参见 [`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb)，
# 了解明确的费用分解。
#
# **书中对应内容**：第18章第18.8节讨论成本的实用护栏。
