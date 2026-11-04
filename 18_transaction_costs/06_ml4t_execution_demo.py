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
# <a id="ml4t-library-market-impact-models"></a>
#
# # ML4T 库：市场冲击模型
#
# **Docker 镜像**：`ml4t`
#
# 前几份 notebook 手动推导了价格冲击模型。回测需要能在每笔成交时调用的代码，而 `ml4t.backtest.execution` 提供了四种模型：
#
# 1. **NoImpact** 不收取任何成本，这也是回测的默认设置，因此回测会偏袒频繁交易的策略。
# 2. **LinearImpact** 按参与率成比例收费。
# 3. **SquareRootImpact** 按波动率乘以参与率平方根的比例收费；`03_market_impact_calibration` 论证了这一曲线形状。
# 4. **PowerLawImpact** 将指数作为参数，因此可涵盖上述两种模型及其间的各种形状。
#
# 四种模型回答的都是同一个问题：相对于当前成交量，这种规模的订单会使价格朝不利方向移动多远？它们都返回**带符号的每股价格变动**：买入为正、卖出为负，因此将其加到决策价格上后，成交价格总会更差。模型间的区别在于关系曲线的形状及其缩放参数。
#
# **学习目标**
# - 通过统一接口调用四种模型中的任意一种，并正确理解符号约定
# - 区分价格冲击模型的指数和系数各自决定什么，并理解为何在统一系数基准前不能比较两个模型的成本水平
# - 将价格冲击模型与参与率上限组合，得到回测会记录的成交结果
# - 将测得的波动率代入系数尚未测量的模型，并说明这能证明什么、不能证明什么
# - 认识到这些模型没有状态；若需要跨子订单保留影响，就必须自行实现持久性
#
# **书中对应内容：**第18章第18.4节
#
# **前置条件：**阅读
# [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) 了解价格冲击系数的经济含义，并阅读
# [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) 了解每根价格柱上的数量约束。

# %% [markdown]
# <a id="imports--setup"></a>
#
# ## 导入与设置

# %%
"""ML4T 库：市场冲击模型——比较回测所用的价格冲击模型 API。"""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest.execution.impact import (
    LinearImpact,
    MarketImpactModel,
    NoImpact,
    PowerLawImpact,
    SquareRootImpact,
)
from ml4t.backtest.execution.limits import VolumeParticipationLimit
from ml4t.backtest.execution.result import ExecutionResult

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
UNIVERSE = ["SPY", "QQQ", "IWM", "EEM", "DBC"]
LOOKBACK_DAYS = 365
IMPACT_COEFFICIENT = 0.5
SCENARIO_VOLATILITY = 0.02
MAX_PARTICIPATION = 0.10
PARAMETERIZATION_PARTICIPATION = 0.05
PERSISTENCE_FRACTION = 0.50

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `UNIVERSE` 和 `LOOKBACK_DAYS` 确定五只 ETF，以及用于计算其价格、成交量和波动率的回溯窗口。这五只 ETF 的波动率范围足够宽，可明显展示模型中波动率项对结果的影响。
# - `IMPACT_COEFFICIENT` 是该库对平方根模型采用的默认值，是预先设定的数值；本 notebook 中所有价格冲击水平都与它成正比。
# - `SCENARIO_VOLATILITY` 是在需要使用单一整数近似值而非实测值时采用的日波动率，使各场景章节之间保持可比。
# - `MAX_PARTICIPATION` 限制单笔订单可占某根价格柱成交量的比例。超过上限的订单只能部分成交，剩余数量会继续保留；回测必须如此处理，不能假定无限量订单都能以同一价格成交。
# - `PARAMETERIZATION_PARTICIPATION` 是比较五只 ETF 时固定采用的参与率，使它们之间唯一不同的因素是实测波动率。
# - `PERSISTENCE_FRACTION` 表示 notebook 将每个子订单价格冲击的多少比例带入下一个子订单的参考价格。库中的模型没有状态，不会自行保留这一影响；该数值是 notebook 自己设定的假设。

# %% [markdown]
# <a id="part-1-understanding-the-impact-model-api"></a>
#
# ## Part 1：理解价格冲击模型 API
#
# 所有价格冲击模型都继承自 `MarketImpactModel`，并实现同一个方法：
#
# ```python
# def calculate(
#     self,
#     quantity: float,    # 订单数量（股）
#     price: float,       # 当前市场价格
#     volume: float,      # 价格柱成交量（每日、分钟等）
#     is_buy: bool,       # 交易方向
# ) -> float:            # 带符号的每股价格变动
# ```
#
# 返回值是以货币单位表示的**带符号每股价格变动**，而非基点：买入为正、卖出为负，因此将其加到决策价格上总会令成交价对交易者更不利。其绝对值就是每股成本。
#
# `volume` 参数需要谨慎处理，因为它是回测最容易引入前视信息的地方。只有价格柱结束后才能知道该柱的总成交量；若据此确定订单规模，就使用了下单时尚不可知的信息。应使用截至当前时点累计的成交量、滞后值或预测值，或者在下一根价格柱执行。下方所有示例都将成交量作为明确设定的场景输入，而非读取订单据称正在交易的同一根价格柱中的总量。
#
# 这些模型也都是**无状态的**：每次调用只看到一个订单，不知道之前发生过什么。对于分切执行的母订单，这一点很重要，因为不会回退的永久冲击应由之后的每个切片继续承担。第4部分会在模型之外显式加入这种持久性。

# %%
# 使用默认参数实例化全部四种模型。
models = {
    "NoImpact": NoImpact(),
    "LinearImpact": LinearImpact(coefficient=0.1),
    "SquareRootImpact": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "PowerLawImpact": PowerLawImpact(coefficient=0.1, exponent=0.5),
}

# 示例交易参数。
price = 100.0
volume = 1_000_000  # 日成交量
is_buy = True

# 股价为100美元的股票在参与率为1%、5%、10%时的价格冲击（价格单位；ADV为1M）
impact_comparison = pl.DataFrame(
    [
        {
            "model": name,
            "impact_per_share_1pct_usd": model.calculate(volume * 0.01, price, volume, is_buy),
            "impact_per_share_5pct_usd": model.calculate(volume * 0.05, price, volume, is_buy),
            "impact_per_share_10pct_usd": model.calculate(volume * 0.10, price, volume, is_buy),
        }
        for name, model in models.items()
    ]
)
impact_comparison

# %% [markdown]
# **发现**：只有统一系数、波动率输入和成交量口径后，模型的成本水平才可比较。该表用于检查 API 和计量单位，展示的是示例参数化方式之间的差异，而非哪种模型最准确。

# %% [markdown]
# <a id="part-2-model-deep-dive"></a>
#
# ## Part 2：深入了解模型
#
# ### LinearImpact
#
# $$\text{Impact} = \text{coefficient} \times \frac{Q}{V} \times P$$
#
# - 简单直观的模型
# 系数构成了该模型的全部内容。它表示订单规模等于市场全部成交量时，每股相对于价格所支付让价的比例；规模更小的订单则按比例支付更少。将系数乘以10,000，即可得到参与率为100%时的基点成本。

# %%
# LinearImpact 敏感性分析
linear = LinearImpact(coefficient=0.1)

participation_rates = np.linspace(0.001, 0.20, 100)
quantities = participation_rates * volume

linear_impacts = [linear.calculate(q, price, volume, is_buy) for q in quantities]
print(f"LinearImpact with coefficient {linear.coefficient}, buying a ${price:.0f} stock:")
for participation in (0.01, 0.10, 1.00):
    impact = linear.calculate(volume * participation, price, volume, is_buy)
    print(
        f"  {participation:>5.0%} of volume -> ${impact:.4f} per share, "
        f"{impact / price * 10_000:>6.0f} bps"
    )

# %% [markdown]
# **输出解读**：三条曲线严格成比例，这正是该模型的定义。这样便于合理性检查——参与率达到100%时，基点成本等于系数乘以10,000——但这也是它的弱点。成比例意味着大订单的最后一股与第一股成本相同，这与 `03_market_impact_calibration` 拟合得到的平方根关系相矛盾。

# %% [markdown]
# <a id="squarerootimpact-almgren-chriss"></a>
#
# ### SquareRootImpact（Almgren-Chriss）
#
# $$\text{Impact} = \text{coefficient} \times \sigma \times \sqrt{\frac{Q}{ADV}} \times P$$
#
# - 各资产类别中常用且有研究依据的基线模型
# 有两个因素对该模型进行缩放。`coefficient` 的作用与线性模型中的系数相同；`volatility` 是品种日收益的标准差，用于描述相同参与率在高波动市场和低波动市场中的成本差异。若价格柱短于一天，`adv_factor` 会将 `volume` 参数换算为日均成交量：它等于每个交易时段的价格柱数，因此日线数据下为1。

# %%
# 不同波动率状态下的 SquareRootImpact
sqrt_low_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY / 2)
sqrt_mid_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY)
sqrt_high_vol = SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY * 2)

sqrt_impacts_low = [sqrt_low_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_impacts_mid = [sqrt_mid_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_impacts_high = [sqrt_high_vol.calculate(q, price, volume, is_buy) for q in quantities]
sqrt_10pct_low = sqrt_low_vol.calculate(volume * 0.10, price, volume, is_buy)
sqrt_10pct_mid = sqrt_mid_vol.calculate(volume * 0.10, price, volume, is_buy)
sqrt_10pct_high = sqrt_high_vol.calculate(volume * 0.10, price, volume, is_buy)

print(f"SquareRootImpact with coefficient {IMPACT_COEFFICIENT}, at the same participation:")
for model, impact in (
    (sqrt_low_vol, sqrt_10pct_low),
    (sqrt_mid_vol, sqrt_10pct_mid),
    (sqrt_high_vol, sqrt_10pct_high),
):
    print(
        f"  volatility {model.volatility:.1%} a day: ${impact:.4f} per share, "
        f"{impact / price * 10_000:.1f} bps"
    )

# %% [markdown]
# **输出解读**：在任何参与率下，波动率翻倍都会使成本翻倍，因为波动率在模型中是直接相乘的系数。这使该模型能像线性模型无法做到的那样响应市场状况：即使订单和品种流动性没有变化，当价格波动更剧烈的一周里，同一订单的成本也会更高。

# %% [markdown]
# ### PowerLawImpact
#
# $$\text{Impact} = \text{coefficient} \times \left(\frac{Q}{V}\right)^{\text{exponent}} \times P$$
#
# 其他两个模型将指数固定，而此模型把指数作为显式参数。指数设为1时得到线性模型；设为0.5时得到平方根模型。指数介于0和1之间时曲线为凹形，每增加一单位参与率所需成本都低于上一单位；指数大于1时曲线为凸形，每增加一单位的成本则更高。
# - `min_impact` 是每股价格变动的绝对下限，而非固定的美元交易成本

# %%
# 不同指数下的 PowerLawImpact
power_linear = PowerLawImpact(coefficient=0.1, exponent=1.0)  # 与 LinearImpact 相同
power_sqrt = PowerLawImpact(coefficient=0.1, exponent=0.5)
power_concave = PowerLawImpact(coefficient=0.1, exponent=0.3)
power_mild_concave = PowerLawImpact(coefficient=0.1, exponent=0.8)

power_impacts_linear = [power_linear.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_sqrt = [power_sqrt.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_concave = [power_concave.calculate(q, price, volume, is_buy) for q in quantities]
power_impacts_mild_concave = [
    power_mild_concave.calculate(q, price, volume, is_buy) for q in quantities
]
power_10pct_linear = power_linear.calculate(volume * 0.10, price, volume, is_buy)
power_10pct_sqrt = power_sqrt.calculate(volume * 0.10, price, volume, is_buy)
power_10pct_concave = power_concave.calculate(volume * 0.10, price, volume, is_buy)

print(f"PowerLawImpact with coefficient {power_linear.coefficient}, at the same participation:")
for model, impact, shape in (
    (power_linear, power_10pct_linear, "linear"),
    (power_sqrt, power_10pct_sqrt, "square root"),
    (power_concave, power_10pct_concave, "strongly concave"),
):
    print(
        f"  exponent {model.exponent}: ${impact:.4f} per share, "
        f"{impact / price * 10_000:.1f} bps ({shape})"
    )

# %% [markdown]
# **发现**：指数介于0和1之间时，曲线均为凹形；指数越小，曲线弯曲越明显。在系数固定且参与率低于1时，指数越小，成本水平也越高，因此曲线弯曲程度和系数必须联合选择或估计。

# %% [markdown]
# <a id="part-3-visual-comparison"></a>
#
# ## Part 3：可视化比较
#
# 第一张图比较上文使用的示例参数集。图中成本水平并不代表模型排名：`SquareRootImpact` 将波动率纳入缩放，而 `PowerLawImpact` 没有。

# %%
fig = go.Figure()
comparison_specs = (
    ("Linear (c=0.1)", linear_impacts, COLORS["blue"], "solid"),
    ("Square root (c=0.5, σ=2%)", sqrt_impacts_mid, COLORS["amber"], "dash"),
    ("Power law (c=0.1, exp=0.5)", power_impacts_sqrt, COLORS["copper"], "dot"),
)
for label, impacts, color, dash in comparison_specs:
    fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )
fig.update_layout(
    title="Signed buy impact against participation rate, by impact model",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=500,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
show_plotly_with_alt(
    fig,
    "Three impact curves against participation rate. The linear one is a straight line through "
    "the origin; the square-root and power-law ones share the same concave shape, rising fast "
    "near zero participation and flattening after it. The power-law curve is the highest of the "
    "three over almost the whole range, even though it is the square-root curve that shares its "
    "shape. The square-root curve starts above the linear one at the smallest participations and "
    "crosses below it early, staying the lowest of the three from there on.",
)

# %% [markdown]
# **图表解读**：仅凭函数形式无法判断成本高低。此处幂律曲线高于平方根曲线，尽管两者形状相同，这是因为其中一个模型乘以波动率、另一个没有，且因此使用了不同口径的系数。若将较高的曲线理解为模型更悲观，实际读到的是系数差异，而非模型差异。

# %% [markdown]
# <a id="volatility-sets-scale"></a>
#
# ### 波动率决定尺度
#
# 系数固定为库的默认值，只有波动率变化，因此三条曲线之间的差异恰好等于波动率之间的倍数差异。此处单独绘图，因为其纵轴尺度与后续幂律模型图不同，无法直接比较。

# %%
volatility_fig = go.Figure()
VOLATILITY_COLORS = ml4t_palette(3, categorical=True)
vol_specs = (
    ("σ=1%", sqrt_impacts_low, VOLATILITY_COLORS[0], "solid"),
    ("σ=2%", sqrt_impacts_mid, VOLATILITY_COLORS[1], "dash"),
    ("σ=4%", sqrt_impacts_high, VOLATILITY_COLORS[2], "dot"),
)
for label, impacts, color, dash in vol_specs:
    volatility_fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )
volatility_fig.update_layout(
    title="Square-root impact against participation rate, by volatility",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=460,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=100),
)
volatility_fig.update_yaxes(rangemode="tozero")
show_plotly_with_alt(
    volatility_fig,
    "Three square-root impact curves, one per volatility, identical in shape and stacked in "
    "proportion to the volatility that scales them.",
)

# %% [markdown]
# <a id="the-exponent-sets-curvature"></a>
#
# ### 指数决定曲率
#
# 此处系数固定，只有指数变化。图示指数均介于0和1之间，因此所有曲线都是凹形；接近1的指数只会形成轻微凹形，曲线接近直线时很容易被误读为凸形。

# %%
EXPONENT_COLORS = ml4t_palette(4, categorical=True)
exponent_specs = (
    ("exp=1.0 (linear)", power_impacts_linear, EXPONENT_COLORS[0], "solid"),
    ("exp=0.8", power_impacts_mild_concave, EXPONENT_COLORS[1], "dash"),
    ("exp=0.5", power_impacts_sqrt, EXPONENT_COLORS[2], "dot"),
    ("exp=0.3", power_impacts_concave, EXPONENT_COLORS[3], "dashdot"),
)
exponent_fig = go.Figure()
for label, impacts, color, dash in exponent_specs:
    exponent_fig.add_scatter(
        x=participation_rates * 100,
        y=[impact / price * 10000 for impact in impacts],
        mode="lines",
        name=label,
        line=dict(width=2.5, color=color, dash=dash),
    )

# %%
exponent_fig.update_layout(
    title="Power-law impact against participation rate, by exponent",
    xaxis_title="Participation rate (% of volume)",
    yaxis_title="Signed buy impact (bps)",
    height=480,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
exponent_fig.update_yaxes(rangemode="tozero")
show_plotly_with_alt(
    exponent_fig,
    "Four power-law impact curves sharing a coefficient. The exponent-one curve is a straight "
    "line; smaller exponents bow further above it and rise more steeply near zero participation.",
)

# %% [markdown]
# **发现**：对任何参与率，波动率翻倍都会使平方根价格冲击翻倍。将指数从一个小于1的正值改为另一个值会改变曲率，但在判断哪种形状成本更高之前，仍须先比较系数。

# %% [markdown]
# <a id="part-4-trade-sequence-simulation"></a>
#
# ## Part 4：交易序列模拟
#
# 母订单被拆为等量子订单，并根据固定的日成交量进行执行。由于模型没有状态，notebook 会将每个子订单价格冲击的指定比例带入下一个子订单的参考价格，见上方 `PERSISTENCE_FRACTION`。该比例是 notebook 的假设，不由库跟踪；所有模型都使用相同的比例，因此模型间比较不会受其影响。

# %%
# 交易序列模拟。
total_shares = 100_000
price = 100.0
adv_shares = 1_000_000
n_child_orders = 10
shares_per_order = total_shares / n_child_orders

# 待比较的模型。
simulation_models = {
    "NoImpact": NoImpact(),
    "LinearImpact": LinearImpact(coefficient=0.1),
    "SquareRootImpact": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "PowerLawImpact": PowerLawImpact(coefficient=0.1, exponent=0.6),
}

# %% [markdown]
# <a id="simulate-multi-order-execution"></a>
#
# ### 模拟多笔订单执行

# %%
# 模拟执行。
results = []
for model_name, model in simulation_models.items():
    exec_price = price
    total_cost = 0.0
    fill_prices = []

    for i in range(n_child_orders):
        # 每个10,000股的子订单都以完整的1,000,000股 ADV 为基准计算。
        impact = model.calculate(shares_per_order, exec_price, adv_shares, is_buy=True)

        # 按计入价格冲击后的价格成交。
        fill_price = exec_price + impact
        fill_prices.append(fill_price)

        # 计算这笔成交的成本。
        order_cost = (fill_price - price) * shares_per_order
        total_cost += order_cost

        # 将设定的场景比例延续到下一个子订单。
        exec_price = exec_price + impact * PERSISTENCE_FRACTION

        results.append(
            {
                "model": model_name,
                "order": i + 1,
                "fill_price": fill_price,
                "impact_per_share_usd": impact,
                "cumulative_cost": total_cost,
            }
        )

results_df = pl.DataFrame(results)

# %% [markdown]
# <a id="first-child-unit-oracle"></a>
#
# ### 首个子订单的单位核验
#
# 线性模型足够简单，可以手工核验，因此适合先确认计量单位，再信任后续结果。首个子订单的参与率等于其股数除以日成交量；线性模型给出的带符号价格变动必须等于系数乘以该参与率再乘以价格。下方单元格会计算等式两侧，若二者不同则抛出错误。

# %% tags=["results"]
first_linear = results_df.filter((pl.col("model") == "LinearImpact") & (pl.col("order") == 1)).row(
    0, named=True
)
first_child_participation = shares_per_order / adv_shares
first_child_impact_per_share = first_linear["impact_per_share_usd"]
expected_impact = LinearImpact().coefficient * first_child_participation * price
if not np.isclose(first_child_impact_per_share, expected_impact):
    raise ValueError("Library linear impact disagrees with coefficient x participation x price")
display(
    Markdown(
        f"**Unit check:** the first child is **{shares_per_order:,.0f} shares** against "
        f"**{adv_shares:,.0f}** of daily volume, a participation rate of "
        f"**{first_child_participation:.1%}**. The library returns "
        f"**${first_child_impact_per_share:.4f} per share**, which is "
        f"**{first_child_impact_per_share / price * 10_000:.1f} bps** of the "
        f"**${price:.0f}** reference price and matches the hand calculation exactly."
    )
)

# %% [markdown]
# <a id="sequence-level-cost-summary"></a>
#
# ### 序列级成本汇总

# %%
# 交易序列成本汇总：100,000股，股价$100。
sequence_summary_rows = []
for model_name in simulation_models.keys():
    model_data = results_df.filter(pl.col("model") == model_name)
    final_cost = model_data["cumulative_cost"][-1]
    sequence_summary_rows.append(
        {
            "model": model_name,
            "vwap_usd": price + final_cost / total_shares,
            "total_cost_usd": final_cost,
            "cost_bps": final_cost / (price * total_shares) * 10000,
        }
    )
sequence_summary = pl.DataFrame(sequence_summary_rows)
sequence_summary

# %% [markdown]
# **发现**：序列汇总固定了母订单、子订单计划和持久性假设。因此，结果差异来自示例模型参数，而非库在内部维护累计状态。

# %%
# 可视化执行路径。
fig = go.Figure()
sequence_colors = dict(
    zip(
        ["NoImpact", "LinearImpact", "SquareRootImpact", "PowerLawImpact"],
        ml4t_palette(4, categorical=True),
        strict=True,
    )
)
sequence_dashes = {
    "NoImpact": "solid",
    "LinearImpact": "solid",
    "SquareRootImpact": "dash",
    "PowerLawImpact": "solid",
}
sequence_markers = {
    "NoImpact": (7, "circle"),
    "LinearImpact": (9, "circle"),
    "SquareRootImpact": (6, "diamond"),
    "PowerLawImpact": (7, "circle"),
}
for model_name in simulation_models:
    model_data = results_df.filter(pl.col("model") == model_name)
    marker_size, marker_symbol = sequence_markers[model_name]
    label = "SqRt = Linear (tie)" if model_name == "SquareRootImpact" else model_name
    fig.add_scatter(
        x=model_data["order"].to_list(),
        y=model_data["fill_price"].to_list(),
        mode="lines+markers",
        name=label,
        line=dict(width=2.5, color=sequence_colors[model_name], dash=sequence_dashes[model_name]),
        marker=dict(size=marker_size, symbol=marker_symbol),
    )

fig.add_hline(
    y=price,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Decision price",
)

fig.update_layout(
    title="Fill price by child order, four impact models",
    xaxis_title="Child order",
    yaxis_title="Fill price (USD)",
    height=520,
    legend=dict(orientation="h", y=-0.23, x=0.5, xanchor="center"),
    margin=dict(b=105),
)
show_plotly_with_alt(
    fig,
    "Fill price against child-order number for four models, over a dashed horizontal line at "
    "the decision price. The no-impact path sits on that line for every child. The other three "
    "already start above it on the first child and climb steadily from there, the power-law path "
    "far above the other two, whose linear and square-root paths lie exactly on top of each "
    "other for the whole sequence.",
)

# %% [markdown]
# **图表解读**：将每个切片一半的价格冲击带入下一个切片的参考价格，会使成交价格逐步上升。若不这样处理，所有子订单都会以相同价格成交，因为模型不会记住之前的订单。
#
# 线性模型和平方根模型的路径重合，这一点值得停下来细看。这里的每个子订单都占相同成交量比例，而恰好在这一参与率下，两组参数计算出的成本相同：线性系数乘以参与率，等于平方根系数乘以波动率再乘以该参与率的平方根。它们只在这一个参与率下相等，在其他参与率下并不相等。`05_almgren_chriss_optimal_execution` 正是有意在某个点上进行这种匹配，以便比较模型形状而不被水平差异干扰；若计划改变参与率，两者会立即分开。

# %% [markdown]
# <a id="part-5-a-real-universe-to-price-orders-against"></a>
#
# ## Part 5：使用真实投资范围为订单计价
#
# 到目前为止，所有数值都是取整后的场景假设。本 notebook 其余部分将使用五只真实 ETF 的成交价格、成交量和收益波动率为订单计价，因此得到的参与率和成本是读者实际可能遇到的情况。
#
# 五只 ETF 名称固定，样本窗口为数据集最近一年。这是回顾性的教学样本，而非任何人事先选定的投资范围；本 notebook 中没有留出数据。

# %%
etf_data = load_etfs()

max_date = etf_data["timestamp"].max()
if max_date is None:
    raise ValueError("ETF dataset is empty; cannot parameterize impact models.")
min_date = max_date - timedelta(days=LOOKBACK_DAYS)
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(UNIVERSE)) & (pl.col("timestamp") >= min_date)
)
missing_symbols = sorted(set(UNIVERSE) - set(etf_filtered["symbol"].unique().to_list()))
if missing_symbols:
    raise ValueError(f"Missing required ETF symbols: {missing_symbols}")

# %% [markdown]
# <a id="compute-descriptive-inputs-in-polars"></a>
#
# ### 使用 Polars 计算描述性输入
#
# 后续计算由每个品种的三个量驱动：平均成交价格、参与率所对应的日均成交量，以及平方根模型使用的日收益标准差（波动率）。同时报告最高价与最低价区间，作为衡量基金价格变动的另一项指标；它不是点差，也不会传入任何模型。

# %%
etf_stats = (
    etf_filtered.sort(["symbol", "timestamp"])
    .with_columns(daily_return=pl.col("close").pct_change().over("symbol"))
    .group_by("symbol")
    .agg(
        observations=pl.len(),
        avg_price=pl.col("close").mean(),
        avg_volume=pl.col("volume").mean(),
        daily_volatility=pl.col("daily_return").std(),
        avg_high_low_range_bps=((pl.col("high") / pl.col("low") - 1) * 10_000).mean(),
    )
    .with_columns(annualized_volatility=pl.col("daily_volatility") * np.sqrt(252))
    .sort("symbol")
)
etf_stats

# %% tags=["results"]
display(
    Markdown(
        f"The sample covers **{etf_filtered['symbol'].n_unique()} ETFs** from "
        f"**{etf_filtered['timestamp'].min():%Y-%m-%d}** through "
        f"**{etf_filtered['timestamp'].max():%Y-%m-%d}**, and their daily volatilities span "
        f"**{etf_stats['daily_volatility'].min():.2%}** to "
        f"**{etf_stats['daily_volatility'].max():.2%}**."
    )
)

# %% [markdown]
# <a id="part-6-backtest-integration-pattern"></a>
#
# ## Part 6：回测集成模式
#
# `FillExecutor` 会在内部读取限价单的 `ExecutionResult`，使用其可成交数量，将带符号价格冲击应用于基础价格一次，再计入滑点，并生成一个 `Fill`，其 `price` 字段包含这些调整。限价单结果中的 `adjusted_price` 和 `impact_cost` 仍是占位字段。下方辅助函数仅为教学目的，将限价与冲击计算的中间结果整理为 `ExecutionResult` 形状的记录；它不是生产执行器的返回值。

# %% [markdown]
# <a id="expose-limit-plus-impact-arithmetic"></a>
#
# ### 展示限价与价格冲击的计算过程


# %%
def compose_limit_and_impact(
    quantity: float,
    side: str,
    decision_price: float,
    volume: float,
    impact_model: MarketImpactModel,
    max_participation: float,
) -> ExecutionResult:
    """将限价与价格冲击的计算结果呈现在检查记录中。"""
    if side not in {"buy", "sell"}:
        raise ValueError("side must be 'buy' or 'sell'")
    if volume <= 0:
        raise ValueError("volume must be positive")

    is_buy = side == "buy"
    limit_result = VolumeParticipationLimit(max_participation=max_participation).calculate(
        abs(quantity), volume, decision_price
    )
    fillable = limit_result.fillable_quantity
    remaining = limit_result.remaining_quantity

    impact = impact_model.calculate(
        quantity=fillable,
        price=decision_price,
        volume=volume,
        is_buy=is_buy,
    )
    adjusted_price = decision_price + impact
    return ExecutionResult(
        fillable_quantity=fillable,
        remaining_quantity=remaining,
        adjusted_price=adjusted_price,
        impact_cost=abs(impact) * fillable,
        participation_rate=limit_result.participation_rate,
    )


# %% [markdown]
# <a id="an-order-book-built-from-the-real-panel"></a>
#
# ### 根据真实面板构建订单簿
#
# 每只 ETF 生成一笔订单，买卖方向交替；订单规模按各基金自身日均成交量的指定倍数设定。按参与率而非股数确定规模，可让成交量相差多个数量级的五只基金之间仍可比较；其中两笔订单被有意设置为超过参与率上限，以测试部分成交流程。

# %%
order_participations = [0.05, 0.10, 0.15, 0.08, 0.20]
trades_data = [
    (
        row["symbol"],
        row["avg_volume"] * participation,
        "buy" if index % 2 == 0 else "sell",
        row["avg_price"],
        row["avg_volume"],
    )
    for index, (row, participation) in enumerate(
        zip(etf_stats.iter_rows(named=True), order_participations, strict=True)
    )
]
pl.DataFrame(
    trades_data,
    schema=["symbol", "order_shares", "side", "decision_price", "daily_volume"],
    orient="row",
)

# %% [markdown]
# <a id="compare-no-impact-vs-square-root-impact"></a>
#
# ### 比较无冲击与平方根冲击模型

# %%
integration_rows = []
for model_name, impact_model in [
    ("NoImpact", NoImpact()),
    (
        "SquareRootImpact",
        SquareRootImpact(coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY),
    ),
]:
    for symbol, qty, side, decision_price, volume in trades_data:
        result = compose_limit_and_impact(
            qty, side, decision_price, volume, impact_model, MAX_PARTICIPATION
        )
        integration_rows.append(
            {
                "model": model_name,
                "symbol": symbol,
                "side": side,
                "decision_price": decision_price,
                "fillable_qty": result.fillable_quantity,
                "remaining_qty": result.remaining_quantity,
                "is_partial": result.is_partial,
                "adjusted_price": result.adjusted_price,
                "participation_rate": result.participation_rate,
                "total_impact_cost_usd": result.impact_cost,
            }
        )

integration_results = pl.DataFrame(integration_rows)
integration_results

# %% [markdown]
# <a id="verify-partial-fills-and-adverse-direction"></a>
#
# ### 核验部分成交与不利价格方向

# %% tags=["results"]
square_root_results = integration_results.filter(pl.col("model") == "SquareRootImpact")
partial_count = square_root_results.filter(pl.col("is_partial")).height
sell_direction_ok = (
    square_root_results.filter(pl.col("side") == "sell")
    .select((pl.col("adjusted_price") < pl.col("decision_price")).all())
    .item()
)
if not sell_direction_ok:
    raise ValueError("A sell order's adjusted price must fall below its decision price")
display(
    Markdown(
        f"**Reading the table:** The {MAX_PARTICIPATION:.0%} cap leaves **{partial_count} of "
        f"{square_root_results.height} orders partially filled**, with the unfilled remainder "
        "carried in `remaining_qty` for a later bar. Under `NoImpact` the adjusted price equals "
        "the decision price on every row; under the square-root model it rises for buys and falls "
        "for sells, which is the sign convention working as intended."
    )
)

# %% [markdown]
# <a id="hold-the-coefficient-fixed-and-substitute-realized-volatility"></a>
#
# ### 固定系数并代入实测波动率

# %%
volatility_parameterized_models = {}

for row in etf_stats.iter_rows(named=True):
    symbol = row["symbol"]
    volatility_parameterized_models[symbol] = SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT,
        volatility=row["daily_volatility"],
        adv_factor=1.0,
    )

parameterized_impact_rows = []
for symbol, model in volatility_parameterized_models.items():
    stats = etf_stats.filter(pl.col("symbol") == symbol).row(0, named=True)
    asset_price = stats["avg_price"]
    asset_volume = stats["avg_volume"]
    quantity = asset_volume * PARAMETERIZATION_PARTICIPATION
    impact = model.calculate(quantity, asset_price, asset_volume, is_buy=True)
    parameterized_impact_rows.append(
        {
            "symbol": symbol,
            "daily_volatility": stats["daily_volatility"],
            "impact_per_share_usd": impact,
            "impact_bps": impact / asset_price * 10_000,
        }
    )
parameterized_impact = pl.DataFrame(parameterized_impact_rows).sort("impact_bps")

# %% [markdown]
# <a id="model-implied-impact-mirrors-the-volatility-input"></a>
#
# ### 模型隐含冲击随波动率输入变化
#
# 下方检查通过闭式公式而非库调用重新计算同一数值，若结果不一致则抛出错误。用第二种方法复现结果，才能让读者信任库的调用结果；否则 notebook 只是相信库自己的计算。

# %%
expected_bps = (
    IMPACT_COEFFICIENT
    * parameterized_impact["daily_volatility"]
    * np.sqrt(PARAMETERIZATION_PARTICIPATION)
    * 10_000
)
if not np.allclose(parameterized_impact["impact_bps"].to_numpy(), expected_bps.to_numpy()):
    raise ValueError("Library impact disagrees with the closed-form square-root expression")

impact_fig = go.Figure()
impact_fig.add_bar(
    x=parameterized_impact["impact_bps"].to_list(),
    y=parameterized_impact["symbol"].to_list(),
    orientation="h",
    marker_color=COLORS["blue"],
    text=[f"{value:.1f}" for value in parameterized_impact["impact_bps"]],
    textposition="outside",
)
impact_fig.update_layout(
    title=(
        "Model-implied buy impact per ETF at a fixed participation rate"
        "<br><sup>Trailing 365 days; 5% ADV; illustrative library-default c=0.5</sup>"
    ),
    xaxis_title="Model-implied buy impact (bps)",
    yaxis_title="ETF",
    height=450,
    margin=dict(r=55),
)
impact_fig.update_xaxes(range=[0, parameterized_impact["impact_bps"].max() * 1.18])
show_plotly_with_alt(
    impact_fig,
    "A horizontal bar per ETF of model-implied impact in basis points, sorted ascending and "
    "labelled with its value. The range across the five funds is roughly threefold.",
)

# %% [markdown]
#

# %% tags=["results"]
lowest_impact = parameterized_impact.row(0, named=True)
highest_impact = parameterized_impact.row(-1, named=True)
display(
    Markdown(
        f"**Reading the chart:** With the coefficient held at {IMPACT_COEFFICIENT:.1f} and "
        f"participation fixed at {PARAMETERIZATION_PARTICIPATION:.0%}, modeled impact runs from "
        f"**{lowest_impact['impact_bps']:.1f} bps** for {lowest_impact['symbol']} to "
        f"**{highest_impact['impact_bps']:.1f} bps** for {highest_impact['symbol']}. Price and "
        "volume cancel at a fixed participation rate, so the ordering is the ordering of the five "
        "volatilities and nothing else. That is a property of the model, not a finding about "
        "these funds: it would hold whatever coefficient was chosen."
    )
)

# %% [markdown]
# <a id="part-7-cross-model-impact-at-increasing-order-sizes"></a>
#
# ## Part 7：不同订单规模下的跨模型价格冲击
#
# 参考价格和成交量采用取整值，而非某只 ETF 的实际值，因为该表旨在用一组统一参与率比较四种模型，取整价格也便于直观核验基点计算。四列分别代表四种假设，按相同方式计价；在选择回测模型前，读者应对这些差异进行压力测试。

# %%
# 汇总比较表。
summary_data = []
reference_price = 100.0
reference_volume = 1_000_000.0

test_scenarios = [
    ("Small trade (1% ADV)", 0.01),
    ("Medium trade (5% ADV)", 0.05),
    ("Large trade (10% ADV)", 0.10),
    ("Very large (20% ADV)", 0.20),
]

test_models = {
    "NoImpact": NoImpact(),
    "Linear (0.1)": LinearImpact(coefficient=0.1),
    "SqRt (2% vol)": SquareRootImpact(
        coefficient=IMPACT_COEFFICIENT, volatility=SCENARIO_VOLATILITY
    ),
    "Power (0.6)": PowerLawImpact(coefficient=0.1, exponent=0.6),
}

for scenario, participation in test_scenarios:
    row = {"Scenario": scenario}
    qty = reference_volume * participation

    for model_name, model in test_models.items():
        impact = model.calculate(qty, reference_price, reference_volume, is_buy=True)
        impact_bps = impact / reference_price * 10_000
        row[model_name] = f"{impact_bps:.1f} bps"

    summary_data.append(row)

summary_df = pl.DataFrame(summary_data)
summary_df

# %% [markdown]
# **发现**：跨模型表格固定了价格、成交量和参与率。因此，成本水平差异反映的是模型假设和参数口径，应对其进行压力测试，而不应误认为实际观测到的执行成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **将带符号的价格冲击恰好加到决策价格一次。** 模型对买入返回正向变动，对卖出返回负向变动，因此两种方向的计算方式相同；若符号错误，成交价就会比决策价格更有利。使用相关成本数值前，应先通过卖出订单核验方向。
#
# 2. **指数与系数并非相互独立，因此两个模型在某处对齐前，比较其成本水平没有意义。** 第3部分有两条曲线形状相同、都呈平方根关系，但由于系数口径不同而处于不同水平。应选择一个参与率将模型对齐，再比较剩余差异。
#
# 3. **按成交量占比而非股数确定订单规模。** 参与率是所有价格冲击模型的输入，也是成交量上限所约束的对象；在成交量相差多个数量级的品种之间，只有它可用于比较。
#
# 4. **回测必须保留未成交的剩余部分。** 设置参与率上限意味着部分订单只能成交一部分；如果回测仍悄悄假定整笔订单全部成交，就等于消除了自己刚刚设置的约束。
#
# 5. **将实测波动率代入系数仍为假设值的模型，不等于完成了校准。** ETF 部分只改变一个输入并固定另一输入，因此展示的是模型自身对波动率的敏感性。估计系数仍需要执行记录，正如 `03_market_impact_calibration` 所述。
#
# 6. **这些模型没有状态，因此由调用方负责处理影响的持久性。** 每次调用只处理一笔订单。分切执行的母订单需要将每个切片的永久冲击带入下一切片的参考价格；本 notebook 会自行处理，而不指望模型自动保留。
#
# 7. **在依赖库的结果前，用第二种方法复现它。** 第5部分根据闭式公式重新计算平方根冲击，若结果不一致便抛出异常；这使本节其余内容建立在证据上，而非单纯信任库。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本 notebook 中所有价格冲击系数均为设定值，包括库默认值。每个成本水平都与系数直接成比例，且没有任何系数根据实际执行记录拟合。
# - 价格冲击根据日均成交量计算，因此不包含 `03_market_impact_calibration` 测得的日内变化：相同订单在相同参与率下，无论午间还是开盘时段，成本都相同。
# - 第4部分的持久性假设是对所有订单统一采用固定比例。真实永久冲击取决于交易揭示的信息量，而该信息量会因订单和品种而异。
# - 五只 ETF 是从最近一年回顾性选定的固定样本，用于覆盖不同波动率，而非从总体中随机抽样。
# - `ExecutionResult.adjusted_price` 和 `impact_cost` 由 notebook 自己的辅助函数填写。生产环境中的 `FillExecutor` 会将价格冲击应用于基础价格并生成 `Fill`；限价结果中的这些字段仍是占位值。
#
# **下一步**：`07_ml4t_volume_participation` 将使用此处的参与率上限，展示其对跨多根价格柱执行的母订单有何影响；`10_gross_vs_net_performance` 会将这些模型纳入完整回测。
#
# **书中对应内容**：第18章第18.4节。
