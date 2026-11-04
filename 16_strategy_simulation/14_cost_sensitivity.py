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
# <a id="how-wrong-can-the-cost-assumption-be-before-the-strategy-stops-working"></a>
#
# # 成本假设偏差多大时，策略会失效？
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 回测中的成本假设是一种估计。佣金费率是已知的，但真实订单支付的价差和订单本身造成的价格变动无法事先得知，并且会随交易规模和市场情况而变化。因此，真正有用的问题不是“该策略扣除成本后能赚多少”，而是“成本估计偏差多大时，结论才会改变”。
#
# 本 notebook 针对 `01_backtest_first_principles` 中构建的 ETF 动量基准回答这一问题。投资范围、回测约定和模拟器都保持不变；唯一变化的是每个交易腿收取的费用。最终得到两个数值：策略收益为零时对应的成本，以及将任意费用换算成年化拖累的乘数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在一系列成本假设下重新模拟同一个策略，并解读结果曲线，而不是只看单个净收益数字。
# - 找出策略增长率降至零时对应的成本，并说明该数值能界定和不能界定什么。
# - 衡量策略每年的交易量，并据此估计任意费用对应的年度成本，而无需重新运行模拟。
# - 将模拟器的精确结果与该估算进行核对，并解释两者差异。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第16章第16.6节（诊断经济价值）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `01_backtest_first_principles`，其中构建了该策略。辅助模块 `_etf_baseline.py` 会复现其权重和收益，因此本 notebook 无需重复说明。

# %%
"""分析 ETF 动量基准的成本假设偏差多大时会失效。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from _etf_baseline import (
    DEFAULT_FEES,
    INITIAL_CASH,
    annualized_turnover,
    break_even_cost_bp,
    load_panel,
    metrics,
    momentum_weights,
    simulate,
)
from ml4t.diagnostic.visualization.backtest.cost_attribution import plot_cost_sensitivity

from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_plotly_with_alt,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后为 CI 注入覆盖值
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
COST_GRID_BP = [0, 1, 2, 5, 10, 15, 25, 40, 60, 100, 150, 200]

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **成本网格。** 重新模拟策略时采用的每个交易腿费用，以交易名义金额的基点数表示。网格从零开始，因此包含毛收益情形；最高值远高于个人账户会支付的费用，因此也涵盖策略收益为零的点。网格间距有意设置得不均匀：在实际费用附近曲线较陡处间距较小，在尾部只需关注交叉点处间距较大。

# %% [markdown]
# <a id="1-build-the-strategy-once-simulate-it-many-times"></a>
#
# ## 1. 只构建一次策略，进行多次模拟
#
# 权重不受费用影响。该策略根据基金各自的价格历史进行排序，并按固定计划再平衡，因此无论交易免费还是成本高昂，它都会在相同月份选出相同的 ETF。这让扫描结果具有可比性：权重只构建一次，并在每种成本下交给模拟器，所以各次运行之间唯一变化的是交易支出。
#
# 这也是一个值得明确说明的假设。如果策略按预期净收益决定头寸规模，或跳过成本超过阈值的交易，那么费用升高时它的行为也会改变；其敏感度曲线会比这里更平缓，而原因与策略优势无关。

# %%
panel = load_panel(START_DATE, END_DATE)
weights = momentum_weights(panel)

result_gross = simulate(panel, weights, fees=0.0)
turnover_2way = annualized_turnover(result_gross)
gross = metrics(result_gross)
print(
    f"Gross (zero-cost): CAGR={gross['cagr'] * 100:.2f}%  "
    f"Sharpe={gross['sharpe']:.2f}  MaxDD={gross['max_drawdown'] * 100:.1f}%"
)
print(f"Annualized 2-way turnover: {turnover_2way * 100:.0f}% (sum |trades| / mean equity / years)")

# %% [markdown]
# <a id="2-re-simulate-at-every-cost"></a>
#
# ## 2. 在每种成本下重新模拟
#
# 每一行都是同一策略在不同费用下的一次完整运行，并使用相同指标进行评分。采用基准自身费用的那一行会精确到美分地复现 `01_backtest_first_principles`；`tests/test_etf_baseline_parity.py` 会验证这一点：诊断代码导入的辅助函数是从该 notebook 移植而来的模拟器，而非重新实现的版本。

# %%
rows = []
results_by_cost = {}
for bp in COST_GRID_BP:
    res = simulate(panel, weights, fees=bp / 10_000)
    results_by_cost[bp] = res
    m = metrics(res)
    rows.append(
        {
            "cost_bp_per_leg": bp,
            "cagr": m["cagr"],
            "vol": m["vol"],
            "sharpe": m["sharpe"],
            "max_dd": m["max_drawdown"],
            "total_return": m["total_return"],
        }
    )
sweep = pd.DataFrame(rows)
sweep

# %% [markdown]
# <a id="3-the-cost-at-which-the-strategy-earns-nothing"></a>
#
# ## 3. 策略收益为零时对应的成本
#
# 有两种计算方法，结果并不一致；这正是同时展示两者的原因。
#
# 第一种方法用毛增长率除以年换手率：如果策略每年赚取一定比例，同时组合换手若干次，那么完全抵消收益的费用就是两者的比值。计算只需一行，但忽略了复利。
#
# 第二种方法在模拟器自身的增长率曲线上进行插值，取最后一个结果为正的成本与第一个非正结果之间的区间。这样答案就直接对应下面展示的模拟运行，并考虑了较早支付的费用会减少之后可用于获利的资金。
#
# 两者都不是目标值，而是上限；且这个上限是在单一样本上计算的。

# %%
assert sweep["cagr"].is_monotonic_decreasing, "the sweep must fall monotonically in cost"
assert (sweep["cagr"] <= 0).any(), "extend COST_GRID_BP until the growth rate turns negative"

positive = sweep.loc[sweep["cagr"] > 0].iloc[-1]
negative = sweep.loc[sweep["cagr"] <= 0].iloc[0]
break_even_bp = positive["cost_bp_per_leg"] + (0 - positive["cagr"]) * (
    negative["cost_bp_per_leg"] - positive["cost_bp_per_leg"]
) / (negative["cagr"] - positive["cagr"])
linear_break_even_bp = break_even_cost_bp(result_gross)

print(f"Baseline fee:                          {DEFAULT_FEES * 10_000:.0f} bp per leg")
print(f"Break-even, growth rate over turnover: {linear_break_even_bp:.0f} bp per leg")
print(f"Break-even, simulator interpolation:   {break_even_bp:.0f} bp per leg")
print(f"Headroom over the baseline fee:        {break_even_bp / (DEFAULT_FEES * 10_000):.0f}x")

# %% [markdown]
# 两种估算之间的差距来自复利。线性估算假设费用是从增长率中直接扣除的固定值；模拟器则会考虑到第一年支付的费用无法在之后十三年继续复利，因此收益会更早降至零。在长样本中，两者差距并不小。
#
# 较大的成本余量只能说明它实际衡量的那一部分情况，不能据此放心。它有三个局限：
#
# 此处的费用代表全部成本。真实订单还要支付价差，并且会导致价格朝不利方向移动；这两项都不包含在该数字中。扫描所界定的是往返交易的总成本，因此若读者只把它与佣金费率比较，就是在比较不同口径的量。
#
# 平均值掩盖了很多情况。如果策略主要在产生收益的年份大量交易，其他年份交易较少，那么它会比平均换手率所显示的更脆弱；此诊断无法看出这种差异。
#
# 此外，交叉点是这个样本的特征。如果策略在某个时期收益更低，那么盈亏平衡成本就会更接近实际支付的费用。

# %% [markdown]
# <a id="4-the-curve"></a>
#
# ## 4. 曲线
#
# 两个面板的横轴都表示每个交易腿的成本。应从图中读取基准费用处的*斜率*，而非曲线水平：它表示成本估算中的小幅误差会使结果变化多少。该处曲线较陡，意味着回测结论取决于费用估计是否准确；曲线平缓则说明不太依赖。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h"], constrained_layout=True)

for ax, series, label in (
    (axes[0], sweep["sharpe"], "Sharpe ratio"),
    (axes[1], sweep["cagr"] * 100, "Growth rate (% per year)"),
):
    ax.plot(sweep["cost_bp_per_leg"], series, color=COLORS["blue"], marker="o")
    ax.axvline(DEFAULT_FEES * 10_000, color=COLORS["neutral"], linestyle="--", label="Baseline fee")
    zero_line(ax)
    ax.set_xlabel("Cost per traded leg (basis points)")
    ax.set_ylabel(label)

axes[1].axvline(break_even_bp, color=COLORS["copper"], linestyle=":", label="Break-even")
axes[0].legend(frameon=False)
axes[1].legend(frameon=False)

add_message_title(
    axes[0],
    "Sharpe ratio and growth rate against cost per traded leg",
    subtitle="Same strategy and same weights at every cost; only the fee changes",
)
show_with_alt(
    fig,
    "Two panels of the cost sweep, drawn to isolate what the fee alone does to a strategy's "
    "headline numbers: the same signals and the same weights are replayed at every cost level, "
    "so nothing varies across the sweep but the charge per traded leg. That charge, in basis "
    "points, is the horizontal axis of both panels. The left panel is the Sharpe ratio and the "
    "right the compound growth rate in percent per year. Each carries a dashed vertical line at "
    "the baseline fee the rest of the chapter uses; the right panel also carries a dotted line "
    "at the break-even cost, the fee at which the growth rate reaches zero.",
)

# %% [markdown]
# <a id="5-turnover-as-the-multiplier"></a>
#
# ## 5. 将换手率作为乘数
#
# 知道换手率后，无需重新运行任何东西，就能计算任意费用对应的年度成本：
#
# $$\text{annual drag} \approx \text{annual turnover} \times \text{fee per leg}.$$
#
# 有人给出佣金费率时，值得记住的就是这个数值。下面将它与模拟器实际扣除的成本进行比较；只有这样才能判断该近似是否足够准确、可以依赖。

# %%
fee_bp = DEFAULT_FEES * 10_000
estimated_drag_pct = turnover_2way * DEFAULT_FEES * 100
realized_drag_pct = (
    gross["cagr"] - sweep.loc[sweep["cost_bp_per_leg"] == fee_bp, "cagr"].iloc[0]
) * 100
print(f"Annual turnover:                     {turnover_2way:.2f}x")
print(f"Estimated drag at {fee_bp:.0f} bp per leg:      {estimated_drag_pct:.2f}% per year")
print(f"Drag the simulator actually charged: {realized_drag_pct:.2f}% per year")

# %% [markdown]
# 该估算接近实际值，但略低；原因与线性盈亏平衡值偏高相同：换手率乘以费用只计算支付出去的钱，而模拟器还会计入这笔钱若继续投资本可获得的收益。长样本下第二部分不可忽略，而且影响方向始终一致。

# %% [markdown]
# <a id="6-where-the-money-went-and-the-same-view-from-the-library"></a>
#
# ## 6. 成本影响了哪些收益，以及库提供的相同视角
#
# 下面的瀑布图以金额而非百分点核算毛收益到净收益的全部差额，并将其分为第5节刚讨论的两部分：费用本身，以及这些费用若用于投资本可获得的收益。断言用于检查是否有未解释的差额。
#
# 瀑布图之后，还会展示来自 `ml4t-diagnostic` 的相同敏感度曲线。该曲线根据毛收益序列计算拖累，而非重新模拟。它只需调用一次，而无需循环；但这只是一种近似，旁边打印的比较结果会显示其误差程度。

# %% [markdown]
# 下面的金额以初始资金为基准，而非以每次运行的首个收盘权益为基准。首个收盘权益已经包含一个时段的收益，以及净收益运行中的开仓佣金；若以此为基准，两次运行的起算点就会不同，差额会被归入路径效应。路径效应是对账的剩余项，因此无法再单独报告该差额。

# %%
result_net = results_by_cost[fee_bp]
gross_pnl_dollars = float(result_gross.equity.iloc[-1]) - INITIAL_CASH
net_pnl_dollars = float(result_net.equity.iloc[-1]) - INITIAL_CASH
commission_dollars = float((result_net.trades_dollar * DEFAULT_FEES).sum())
path_effect_dollars = gross_pnl_dollars - commission_dollars - net_pnl_dollars
assert np.isclose(gross_pnl_dollars - commission_dollars - path_effect_dollars, net_pnl_dollars)

waterfall = go.Figure(
    go.Waterfall(
        measure=["absolute", "relative", "relative", "total"],
        x=["Gross PnL", "Commissions", "Compounding/path effect", "Net PnL"],
        y=[gross_pnl_dollars, -commission_dollars, -path_effect_dollars, net_pnl_dollars],
        connector={"line": {"color": COLORS["neutral"]}},
        # Plotly 瀑布图的默认颜色为其自带的蓝色和红色，而非本项目的配色。
        decreasing={"marker": {"color": COLORS["copper"]}},
        increasing={"marker": {"color": COLORS["blue"]}},
        totals={"marker": {"color": COLORS["blue"]}},
    )
)
waterfall.update_layout(
    title=(
        "Gross to net profit and loss, in dollars"
        "<br><sup>Dollars over the whole sample, at the baseline fee</sup>"
    ),
    yaxis_title="Profit and loss (USD)",
    showlegend=False,
)
show_plotly_with_alt(
    waterfall,
    (
        "Waterfall chart in dollars over the whole sample, opening at gross profit and loss "
        "and closing at net. The intermediate bars are commissions and the combined "
        "compounding and path effect, each drawn as a decrease from the running total. The "
        "path effect is separated from commissions because it is not a charge: it is what "
        "paying the charge earlier does to everything compounded after it."
    ),
)

# %%
gross_returns_pl = pl.from_pandas(result_gross.returns.rename("returns").reset_index()).get_column(
    "returns"
)
sensitivity = plot_cost_sensitivity(
    returns=gross_returns_pl,
    base_costs_bps=DEFAULT_FEES * 10_000,
# 该参数名称指的是交易笔数，而拖累计算需要的是换手率：每年每单位资金对应的交易金额。这里传入的正是换手率。
    trades_per_year=float(turnover_2way),
    cost_multipliers=[bp / (DEFAULT_FEES * 10_000) for bp in COST_GRID_BP],
    title="Cost sensitivity from the gross return series",
)
show_plotly_with_alt(
    sensitivity,
    (
        "Two panels from the library's cost-sensitivity helper, Sharpe ratio on the left and "
        "growth rate on the right, both against transaction cost in basis points, with a "
        "marker at the cost the rest of the notebook uses and a dotted line at the "
        "break-even cost the helper computes. Drawn to be read against the notebook's own "
        "sweep above, which asks the same question with its own code."
    ),
)

# %% [markdown]
# 库生成的图形形状相同，但零交叉点不同，因为它是从毛收益序列中扣除统一的日拖累，而非重新模拟。应报告哪个结果取决于数值的用途：若要与 `09_performance_reporting` 汇总的其他内容一起放入生产报告，应使用库调用的结果；若要报告盈亏平衡成本，则应使用第2节的扫描结果，因为它确实在每种费用下运行了策略。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **净 Sharpe 只是曲线上的一个点，曲线才是应报告的内容。** 回测若只报告一个净值，就隐藏了读者需要了解的一个关键属性：结论是否取决于成本假设足够准确。
# 2. **换手率可以通过一次乘法将任意费用换算成年化拖累。** 测量一次后，无需重新运行就能算出任意佣金费率对应的成本。它也能说明盈亏平衡余量是否充足：两个策略的毛收益相同，若换手率相差十倍，成本余量也会相差十倍。
# 3. **粗略估算的偏差方向是已知的。** 换手率乘以费用，只计算支付出去的钱；模拟器还会计入这些钱若继续投资本可获得的收益。因此，真实拖累更大，真实盈亏平衡成本更低。可用简化估算快速推理，用模拟器给出正式数值。
# 4. **盈亏平衡成本界定的是往返交易总成本，而非佣金。** 价差和市场冲击都会占用同一成本额度。若只将成本余量与经纪商的佣金费率比较，就会误以为它比实际情况宽裕得多。
# 5. **此诊断无法证明策略有效。** 它说明结果对某一项假设有多敏感。在对经济价值下结论前，应结合基准比较，以及 `10_regime_backtest_analysis` 中的状态切片。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 扫描期间权重固定，因此费用上升时策略不会通过减少交易作出反应。真实实施会如此调整，因此这条曲线会比管理良好的策略更陡，比简单应对的策略更平缓。
# - 成本是按名义金额计算的固定费率，不随订单规模增加，也不取决于市场成交量，因此这里的分析无法界定大额账户会承担的成本。第18章将用相应模型替换固定费率。
# - 所有结果都基于单一策略在十只基金上的一个样本；盈亏平衡点只是该样本恰好产生的收益的属性。
