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

# %% [markdown] tags=[]
# <a id="gross-vs-net-performance-analysis"></a>
#
# # 毛收益与净收益分析
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 提供一个描述性分析框架，用于在明确设定场景成本的前提下分析毛收益（理论值）与净收益之间的差距。
#
# **主要学习目标：**
# - 理解毛收益到净收益之间的完整成本构成
# - 在收益序列场景中应用参数化成本
# - 在参数化成本构成下计算净 Sharpe
# - 在统一成本构成下，比较由真实 ETF 收益序列驱动的三类策略范型
#
# **书中对应内容：**第18章第18.8节（设计实用的成本护栏）
#
# **前置条件：**阅读 [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) 了解成本构成，并阅读
# [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb) 了解由换手率决定的盈亏平衡逻辑。

# %% [markdown] tags=[]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %% tags=[]
"""毛收益与净收益分析——描述性成本构成场景计算。"""

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 不执行繁重计算，数秒内即可完成。保留此设置以兼容 Papermill。
SEED = 42
# 三种策略范型均由真实 ETF 日收益序列驱动；
# 它们之间只有换手率/杠杆/空头配置不同。
GROSS_START_DATE = "2021-01-01"
GROSS_END_DATE = "2023-12-31"

# %% tags=[]
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="2-the-cost-stack"></a>
#
# ## 2. 成本构成
#
# 从毛收益转换为净收益需要逐层扣除成本：
#
# ```
# 策略毛收益
#     - 买卖价差成本
#     - 市场冲击成本
#     = 交易损益
#     - 佣金/费用
#     - 融资成本（保证金利息、借券成本）
#     = 交易净损益
#     - 基金费用（管理费、行政费用）
#     = 投资者净收益
# ```


# %% [markdown] tags=[]
# <a id="coststack-dataclass-fields"></a>
#
# ### CostStack dataclass：字段
#
# 此 dataclass 将交易、融资和基金费用参数归在一起，使单个实例包含本 notebook 中使用的全部摩擦成本。


# %% tags=[]
@dataclass
class CostStack:
    spread_cost_bps: float = 2.0
    impact_cost_bps: float = 5.0
    commission_bps: float = 1.0
    exchange_fee_bps: float = 0.5
    margin_rate_annual: float = 0.05
    borrow_rate_annual: float = 0.01
    management_fee_annual: float = 0.02
    admin_fee_annual: float = 0.002

    def trading_cost_per_trade(self, trade_size_pct: float = 0.1) -> float:
        scaled_impact = self.impact_cost_bps * np.sqrt(trade_size_pct / 0.1)
        return self.spread_cost_bps + scaled_impact

    def annual_trading_cost(self, annual_turnover: float) -> float:
        cost_bps = self.trading_cost_per_trade()
        commission_bps = self.commission_bps + self.exchange_fee_bps
        total_bps = cost_bps + commission_bps
        return annual_turnover * 2 * (total_bps / 10000)

    def annual_financing_cost(
        self,
        gross_leverage: float = 1.0,
        short_pct: float = 0.0,
    ) -> float:
        margin_cost = max(0, gross_leverage - 1) * self.margin_rate_annual
        # ``short_pct`` 表示空头名义金额占总敞口的比例。
        short_notional = gross_leverage * short_pct
        borrow_cost = short_notional * self.borrow_rate_annual
        return margin_cost + borrow_cost

    def annual_expense_cost(self) -> float:
        return self.management_fee_annual + self.admin_fee_annual


# %% [markdown] tags=[]
# <a id="default-cost-stack-instance"></a>
#
# ### 默认成本构成实例

# %% tags=[]
# 默认成本构成。
costs = CostStack()

print("Cost Stack Summary:")
print(f"  Trading cost (per trade): {costs.trading_cost_per_trade():.1f} bps")
print(f"  Commission + fees: {costs.commission_bps + costs.exchange_fee_bps:.1f} bps")
print(f"  Margin interest: {costs.margin_rate_annual:.1%} p.a.")
print(f"  Short borrow cost: {costs.borrow_rate_annual:.1%} p.a.")
print(f"  Management fee: {costs.management_fee_annual:.1%} p.a.")

# %% [markdown] tags=[]
# <a id="3-real-return-series-and-strategy-configurations"></a>
#
# ## 3. 真实收益序列与策略配置
#
# **范围**：本节使用三种策略*配置*：高换手 ETF、杠杆多空和低换手配置。每种都使用**真实 ETF 日收益序列**，并在成本构成固定的情况下改变换手率和杠杆，以观察成本如何将毛收益转化为净收益。毛收益序列来自真实数据（QQQ、美元中性 QQQ-IWM 价差和 SPY）；换手率和杠杆是配置选择，不是生成收益的假设。本节是描述性成本分析，不包含基于真实数据的完整 ETF 动量回测。


# %% [markdown] tags=[]
# <a id="load-real-etf-return-series"></a>
#
# ### 加载真实 ETF 收益序列

# %% tags=[]
_panel = load_etfs(
    symbols=["SPY", "QQQ", "IWM"], start_date=GROSS_START_DATE, end_date=GROSS_END_DATE
)
_wide = (
    _panel.sort("symbol", "timestamp")
    .with_columns(r=pl.col("close").pct_change().over("symbol"))
    .pivot(values="r", index="timestamp", on="symbol")
    .sort("timestamp")
    .drop_nulls()
)
spy_ret = _wide["SPY"].to_numpy()
qqq_ret = _wide["QQQ"].to_numpy()
iwm_ret = _wide["IWM"].to_numpy()
ls_ret = qqq_ret - iwm_ret  # 美元中性多 QQQ / 空 IWM 价差
print(
    f"Loaded {_wide.height} daily returns ({GROSS_START_DATE}..{GROSS_END_DATE}) for SPY, QQQ, IWM"
)


# %% [markdown] tags=[]
# <a id="strategy-builder"></a>
#
# ### 策略构建器
#
# 将真实毛收益序列与换手率/杠杆/空头配置组合起来。
# 日单边换手率由年度数值换算得到。


# %% tags=[]
def build_strategy(
    gross_returns: np.ndarray,
    annual_turnover: float,
    gross_leverage: float = 1.0,
    short_pct: float = 0.0,
    name: str = "Strategy",
) -> dict:
    """将真实收益序列与换手率/杠杆配置配对。"""
    daily_turnover = annual_turnover / 252
    return {
        "name": name,
        "gross_returns": gross_returns,
        "turnover": np.full(len(gross_returns), daily_turnover),
        "annual_turnover": annual_turnover,
        "gross_leverage": gross_leverage,
        "short_pct": short_pct,
    }


# %% tags=[]
# 三种描述性配置覆盖换手率和杠杆的不同极端，每种均基于真实收益序列。

# 高换手率 ETF 配置：QQQ，仅做多，不加杠杆，年换手24次。
high_turnover_etf = build_strategy(
    qqq_ret,
    annual_turnover=24.0,  # 年化2400%
    gross_leverage=1.0,
    short_pct=0.0,
    name="High Turnover ETF (24x, Long-Only)",
)

# 杠杆多空场景：QQQ-IWM 价差，总敞口为200%，空头占总敞口的50%
# （即空头金额占 NAV 的100%），年换手6次。
long_short = build_strategy(
    ls_ret,
    annual_turnover=6.0,  # 年化600%
    gross_leverage=2.0,  # 总敞口200%
    short_pct=0.5,
    name="Leveraged Long-Short (6x, 2x Gross)",
)

# 低换手率 ETF 配置：SPY，仅做多，不加杠杆，年换手1次。
value_strategy = build_strategy(
    spy_ret,
    annual_turnover=1.0,  # 年化100%
    gross_leverage=1.0,
    short_pct=0.0,
    name="Low Turnover (1x, Long-Only)",
)

strategies = [high_turnover_etf, long_short, value_strategy]

# %% [markdown] tags=[]
# <a id="4-apply-costs-and-compute-net-returns"></a>
#
# ## 4. 应用成本并计算净收益


# %% tags=[]
def apply_cost_stack(
    strategy: dict,
    costs: CostStack,
) -> dict:
    """应用完整成本构成，计算净收益。"""
    gross_returns = strategy["gross_returns"]
    turnover = strategy["turnover"]

    # 日交易成本
    trading_cost_bps = costs.trading_cost_per_trade()
    commission_bps = costs.commission_bps + costs.exchange_fee_bps
    daily_trading_cost = turnover * 2 * ((trading_cost_bps + commission_bps) / 10000)

    # 日融资成本
    financing_annual = costs.annual_financing_cost(
        strategy["gross_leverage"], strategy["short_pct"]
    )
    daily_financing = financing_annual / 252

    # 每日基金费用
    expense_annual = costs.annual_expense_cost()
    daily_expense = expense_annual / 252

    # 净收益
    net_returns = gross_returns - daily_trading_cost - daily_financing - daily_expense

    return {
        **strategy,
        "net_returns": net_returns,
        "trading_cost": daily_trading_cost,
        "financing_cost": np.full_like(gross_returns, daily_financing),
        "expense_cost": np.full_like(gross_returns, daily_expense),
    }


# 应用成本。
for i, strat in enumerate(strategies):
    strategies[i] = apply_cost_stack(strat, costs)

# %% [markdown] tags=[]
# <a id="5-performance-comparison"></a>
#
# ## 5. 表现比较


# %% tags=[]
def compute_performance(returns: np.ndarray) -> dict:
    """计算表现指标。"""
    ann_return = np.mean(returns) * 252
    ann_vol = np.std(returns, ddof=1) * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    cumulative = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = drawdown.min()

    return {
        "Annual Return": ann_return,
        "Annual Vol": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
    }


# %% tags=[]
# 计算图表标注和后续检查所需的汇总行。
comparison_rows = []
for strat in strategies:
    gross_perf = compute_performance(strat["gross_returns"])
    net_perf = compute_performance(strat["net_returns"])
    drag = gross_perf["Annual Return"] - net_perf["Annual Return"]
    comparison_rows.append(
        {
            "Configuration": strat["name"],
            "Turnover (x)": strat["annual_turnover"],
            "Gross SR": round(gross_perf["Sharpe Ratio"], 2),
            "Net SR": round(net_perf["Sharpe Ratio"], 2),
            "Cost Drag (%)": round(drag * 100, 1),
        }
    )
for row in comparison_rows:
    print(
        f"{row['Configuration']}: gross SR {row['Gross SR']:.2f} -> "
        f"net SR {row['Net SR']:.2f}; cost drag {row['Cost Drag (%)']:.1f}%"
    )

# %% [markdown] tags=[]
# **解读**：计算得到的汇总行展示了同一示例成本构成如何影响三条真实 ETF 收益序列，以及不同换手率和杠杆配置会造成什么变化。这些是描述性全样本场景，并非实际策略表现估计。

# %% [markdown] tags=[]
# <a id="6-equity-curve-comparison"></a>
#
# ## 6. 净值曲线比较

# %% [markdown] tags=[]
# <a id="build-cumulative-equity-series"></a>
#
# ### 构建累计净值序列

# %% tags=[]
equity_series = [
    {
        "name": strat["name"],
        "cum_gross": np.cumprod(1 + strat["gross_returns"]),
        "cum_net": np.cumprod(1 + strat["net_returns"]),
        "timestamp": _wide["timestamp"].to_list(),
    }
    for strat in strategies
]

# %% [markdown] tags=[]
# <a id="stacked-subplot-of-gross-vs-net-equity-curves"></a>
#
# ### 毛收益与净收益曲线的上下分面图

# %% tags=[]
fig = make_subplots(
    rows=len(strategies),
    cols=1,
    subplot_titles=[s["name"] for s in equity_series],
    shared_xaxes=True,
    shared_yaxes=True,
)

for i, eq in enumerate(equity_series):
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["cum_gross"],
            mode="lines",
            name="Gross",
            line=dict(color=COLORS["blue"], dash="dash"),
            showlegend=(i == 0),
        ),
        row=i + 1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"],
            y=eq["cum_net"],
            mode="lines",
            name="Net",
            line=dict(color=COLORS["amber"]),
            showlegend=(i == 0),
        ),
        row=i + 1,
        col=1,
    )

fig.update_layout(
    title="Gross and net cumulative wealth, three strategy profiles",
    height=200 * len(equity_series) + 100,
)
fig.update_xaxes(title_text="Calendar date")
fig.update_yaxes(title_text="Cumulative wealth (start = 1.0)")
show_plotly_with_alt(
    fig,
    "Three stacked panels of cumulative wealth against calendar date, one per strategy profile, "
    "each carrying a dashed gross line and a solid net line from a common starting value. In "
    "every panel the two lines begin together and the net line falls progressively further "
    "below the gross one. The gap is widest in the leveraged long-short panel, where the net "
    "line ends near where it started while the gross line ends well above it, and narrowest in "
    "the low-turnover panel, where the two stay close throughout.",
)

# %% [markdown] tags=[]
# **解读**：净值曲线展示了成本拖累如何沿时间累积，而非抽象概念。每日少量扣减会复利累积，形成明显不同的财富路径；高换手策略尤其如此。

# %% [markdown] tags=[]
# <a id="7-cost-attribution"></a>
#
# ## 7. 成本归因

# %% tags=[]
# 各策略的成本分解。
cost_breakdown = []

for strat in strategies:
    # 年度成本
    trading_annual = np.mean(strat["trading_cost"]) * 252
    financing_annual = np.mean(strat["financing_cost"]) * 252
    expense_annual = np.mean(strat["expense_cost"]) * 252
    total_annual = trading_annual + financing_annual + expense_annual

    cost_breakdown.append(
        {
            "Strategy": strat["name"],
            "Trading Costs": trading_annual,
            "Financing Costs": financing_annual,
            "Fund Expenses": expense_annual,
            "Total Costs": total_annual,
        }
    )

cost_df = pl.DataFrame(cost_breakdown)

# %% [markdown] tags=[]
# **发现**：计算得到的归因对象将执行拖累与融资拖累分开。若策略的主要成本来自杠杆和借券费用，降低换手率并不能解决问题，因此这一区分很重要。

# %% [markdown] tags=[]
# 下方分组图使用该归因对象作为输入。本单元不会写入副作用文件。

# %% tags=[]
# 分组柱状图。
fig = go.Figure()
categories = ["Trading Costs", "Financing Costs", "Fund Expenses"]
colors = ml4t_palette(3, categorical=True)

for i, strat in enumerate(cost_breakdown):
    fig.add_trace(
        go.Bar(
            name=strat["Strategy"],
            x=categories,
            y=[strat[c] for c in categories],
            marker_color=colors[i],
        )
    )

fig.update_layout(
    title="Annual cost by component and strategy profile",
    yaxis_title="Annual cost (%)",
    yaxis_tickformat=".1%",
    barmode="group",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Grouped bars of annual cost by component, three profiles per component. Trading costs are "
    "dominated by the high-turnover profile and are near zero for the low-turnover one. "
    "Financing costs are borne entirely by the leveraged profile and are absent from the other "
    "two. Fund expenses are the same height for all three.",
)

# %% [markdown] tags=[]
# **发现**：分组柱状图说明“成本”并非一个单一旋钮。不同策略范型的失效原因各异，因此应针对主要拖累来源采取措施，而不是把所有摩擦成本当作可以互换的量。

# %% [markdown] tags=[]
# <a id="8-sensitivity-analysis-costs-vs-turnover"></a>
#
# ## 8. 敏感性分析：成本与换手率

# %% tags=[]
# 不同单边成本水平下，净 Sharpe 如何随换手率变化？
turnovers = np.linspace(0.5, 30, 50)
one_way_cost_bps = [5, 10, 20, 40]  # 单边交易成本（基点）

sensitivity_data = []

for cost_bps in one_way_cost_bps:
    for turnover in turnovers:
        # 毛 Sharpe 为1.5，波动率为15%
        gross_daily_ret = 1.5 * 0.15 / 252
        # 年换手率和 cost_bps 都按单边计；一次往返交易包含两条交易腿。
        daily_cost = 2 * turnover / 252 * (cost_bps / 10000)
        net_daily_ret = gross_daily_ret - daily_cost
        net_sharpe = net_daily_ret * 252 / 0.15

        sensitivity_data.append(
            {
                "Turnover": turnover,
                "One-Way Cost (bps)": cost_bps,
                "Net Sharpe": net_sharpe,
            }
        )

sens_df = pl.DataFrame(sensitivity_data)

# %% tags=[]
fig = go.Figure()

for cost_bps, cost_color in zip(
    one_way_cost_bps, ml4t_palette(len(one_way_cost_bps), categorical=True), strict=True
):
    subset = sens_df.filter(pl.col("One-Way Cost (bps)") == cost_bps)
    fig.add_trace(
        go.Scatter(
            x=subset["Turnover"].to_list(),
            y=subset["Net Sharpe"].to_list(),
            mode="lines",
            name=f"{cost_bps} bps one-way",
            line=dict(color=cost_color),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["slate"])
fig.add_hline(
    y=0.5,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="Net SR = 0.5 reference",
    annotation_position="top left",
)

fig.update_layout(
    title="Net Sharpe against annual turnover, one line per one-way cost",
    xaxis_title="Annual One-Way Turnover (x)",
    yaxis_title="Net Sharpe Ratio",
    height=450,
)
show_plotly_with_alt(
    fig,
    "Four straight lines of net Sharpe against annual turnover, one per one-way cost level, all "
    "starting from the same point at zero turnover and fanning downward. The steepest line is "
    "the most expensive one, and it is the only one to fall below the dotted reference and then "
    "below zero inside the plotted turnover range.",
)

# %% [markdown] tags=[]
# **解读**：敏感性图展示了案例研究背后的通用规律。每条线都在固定单边成本水平下，绘制净 Sharpe 随年度单边换手率的变化。即使毛信号质量不变，单笔单边成本越高，可行换手率范围也会显著收窄。

# %% [markdown] tags=[]
# <a id="9-vector-l2-turnover-diagnostic"></a>
#
# ## 9. 向量 L2 换手率诊断
#
# 标准换手率衡量权重变化：$\sum_i |w_{i,t} - w_{i,t-1}|$。
# 此诊断衡量由配置中的风险输入路径引起的权重变化；
# 它无法识别 alpha 信号导致的换手。
#
# 向量 L2 换手率诊断衡量每个权重变化向量的大小。
#
# 这是一个示例向量范数，不是因子投资组合矩阵范数，也不是
# alpha 信号分解。

# %% [markdown] tags=[]
# <a id="set-up-the-covariance-input-scenario"></a>
#
# ### 设置协方差输入场景
#
# 使用20项资产并固定基准协方差，仅在每个周期轻微旋转前两个轴以模拟状态漂移。最小方差权重会响应这一风险输入变化，从而构成描述性的协方差漂移场景。

# %% tags=[]
n_assets = 20
n_periods = 60

np.random.seed(SEED)
base_cov = np.random.randn(n_assets, n_assets)
base_cov = base_cov @ base_cov.T / n_assets + np.eye(n_assets) * 0.5

# %% [markdown] tags=[]
# <a id="roll-the-min-var-portfolio-through-the-rotating-covariance"></a>
#
# ### 在旋转的协方差矩阵下滚动调整最小方差组合

# %% tags=[]
turnovers_fro = []
turnovers_l1 = []
prev_weights = np.ones(n_assets) / n_assets  # 初始权重为等权

for t in range(n_periods):
    angle = 0.05 * t
    rotation = np.eye(n_assets)
    rotation[0, 0] = np.cos(angle)
    rotation[0, 1] = -np.sin(angle)
    rotation[1, 0] = np.sin(angle)
    rotation[1, 1] = np.cos(angle)
    cov_t = rotation @ base_cov @ rotation.T

    inv_cov = np.linalg.inv(cov_t)
    w = inv_cov @ np.ones(n_assets)
    w = w / w.sum()

    delta = w - prev_weights
    turnovers_fro.append(np.linalg.norm(delta))
    turnovers_l1.append(np.sum(np.abs(delta)))
    prev_weights = w

# %% [markdown] tags=[]
# <a id="summarize-covariance-drift-maintenance-turnover"></a>
#
# ### 汇总协方差漂移导致的维护换手

# %% tags=[]
maintenance_l1 = np.asarray(turnovers_l1[1:])
maintenance_l2 = np.asarray(turnovers_fro[1:])
print("Covariance-Drift Maintenance Turnover (20-asset minimum-variance scenario)")
print(f"  Mean one-way L1 turnover after construction: {0.5 * np.mean(maintenance_l1):.4f}")
print(f"  Mean vector L2 turnover after construction:   {np.mean(maintenance_l2):.4f}")

# %% [markdown] tags=[]
# **发现**：排除初始组合构建后，这一旋转协方差场景描述的是由协方差变化驱动的维护换手。它既不是 alpha 信号分解，也不是关于零假设组合的结论。

# %% tags=[]
fig = go.Figure()
fig.add_scatter(
    x=list(range(1, n_periods)),
    y=turnovers_l1[1:],
    mode="lines",
    name="L1 turnover",
    line_color=COLORS["blue"],
)
fig.add_scatter(
    x=list(range(1, n_periods)),
    y=turnovers_fro[1:],
    mode="lines",
    name="Vector L2 turnover",
    line_color=COLORS["amber"],
)
fig.update_layout(
    title="Minimum-variance weight change per rebalancing period",
    xaxis_title="Rebalancing period",
    yaxis_title="Weight change (L1 or vector L2)",
    height=420,
)
show_plotly_with_alt(
    fig,
    "Two flat series of per-period weight change against rebalancing period. The L1 measure sits "
    "roughly three times higher than the vector L2 measure across the whole range; both drift "
    "slightly without trending, and the two never approach one another.",
)

# %% [markdown] tags=[]
# **发现**：在这一固定规则场景中，协方差漂移会产生维护换手。图示的 L1 和向量 L2 路径采用不同范数，并非可相加的 alpha 信号分解。

# %% [markdown] tags=[]
# <a id="10-mechanism-summary"></a>
#
# ## 10. 机制总结
#
# 以下各项分别说明一个输入旋钮（换手率、杠杆、费用率、协方差漂移）与成本构成输出之间的关系。毛收益序列来自真实 ETF；换手率和杠杆则是配置选择，因此成本拖累数值反映的是这些配置作用于真实收益后的结果。
#
# 1. **交易拖累随换手率增加**：计算得到的汇总行展示了提高年度换手率配置对成本构成的影响。
#
# 2. **杠杆会带来融资成本**：杠杆多空配置需要为空头名义金额支付保证金利息和借券费；二者都是明确列出的假设。
#
# 3. **基金费用构成固定拖累**：设定的管理费和行政费用假设不随毛收益变化。
#
# 4. **净 Sharpe 排序反映完整成本构成，而非只反映毛收益**：计算结果基于相同收益路径和明确的成本假设，重新计算各配置的毛收益与净收益指标。
#
# 5. **协方差漂移会改变风险输入**：第9节的场景描述了协方差矩阵旋转时，组合构建完成后的维护性权重变化。

# %% [markdown] tags=[]
# <a id="11-net-sharpe-by-configuration"></a>
#
# ## 11. 各配置的净 Sharpe

# %% tags=[]
# 三种参数化配置下的净 Sharpe 汇总。
print("\nNet Sharpe by Configuration:")
viability_rows = []
for strat in strategies:
    gross_sr = compute_performance(strat["gross_returns"])["Sharpe Ratio"]
    net_sr = compute_performance(strat["net_returns"])["Sharpe Ratio"]
    if net_sr > 1.0:
        net_sr_bucket = "Net SR > 1.0"
    elif net_sr > 0.5:
        net_sr_bucket = "Net SR in (0.5, 1.0]"
    else:
        net_sr_bucket = "Net SR <= 0.5"
    viability_rows.append(
        {
            "Configuration": strat["name"],
            "Gross SR": round(gross_sr, 2),
            "Net SR": round(net_sr, 2),
            "Net SR Bucket": net_sr_bucket,
        }
    )

# %% [markdown] tags=[]
# **机制说明**：计算得到的净 Sharpe 行按配置分入三个净 Sharpe 区间。两个区间边界在上方单元格中设置，仅用于对示例结果分组展示，并不用于判定任何配置是否可在真实数据上部署。此处计算这些结果，是为了展示不同换手率和杠杆配置下毛收益与净收益之间的差距。
#
# **下一步**：参见 [`11_cost_cliff`](11_cost_cliff.ipynb)，了解日内版本的成本计算；参见
# [`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb)，了解明确的模型选择敏感性分析。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **成本构成是分层的**：从毛收益到净收益并非只扣除一项“成本”；交易摩擦、融资成本和基金费用分别对应不同的设计旋钮。降低换手率无法解决由杠杆驱动的成本问题。
# - **杠杆多空策略的主要成本来自融资**：在默认成本构成下，杠杆多空配置因保证金利息和借券损失的 Sharpe 大于因交易摩擦损失的部分；而高换手率仅做多配置损失的 Sharpe 大多来自单笔交易成本。
# - **固定假设下，换手率敏感性呈线性**：第8节曲面显示，在各单边成本水平下，净 Sharpe 都随换手率线性下降。
# - **风险输入漂移会造成维护换手**：最小方差场景中，权重会随协方差旋转而改变，但这并不能得出任何关于 alpha 信号的结论。
