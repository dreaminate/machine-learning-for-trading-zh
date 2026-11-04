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
# <a id="commission--slippage-model-comparison"></a>
#
# # 佣金与滑点模型比较
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 比较 `ml4t.backtest.models` 中的所有佣金和滑点模型，区分股票股数与期货合约，定义各资产类别的示例成本构成，并测量佣金选择与固定动量规则调仓频率之间的相互作用。
#
# **学习目标**
# - 实例化并比较完整的佣金与滑点模型分类
# - 构建各资产类别对应的成本配置（股票、ETF、期货、加密货币）
# - 量化模型选择对不同交易风格净 Sharpe 的影响程度
# - 理解调仓频率与成本之间的相互作用（日度、周度、月度）
#
# **书中对应内容：**第18章第18.2节（面向从业者的成本分类）
#
# **前置条件：**阅读 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb)
# 了解价格冲击 API，并阅读
# [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb)
# 了解组合层面的净表现瀑布分析。

# %%
"""佣金与滑点模型比较。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.backtest.models import (
    CombinedCommission,
    FixedSlippage,
    FuturesCommission,
    FuturesSlippage,
    NoCommission,
    NoSlippage,
    PercentageCommission,
    PercentageSlippage,
    PerShareCommission,
    SpreadSlippage,
    TieredCommission,
    VolumeShareSlippage,
)
from plotly.subplots import make_subplots

# 带副作用的导入：配置默认 Plotly 渲染器，使其在交互式组件旁嵌入 PNG；
# 这样在 GitHub 浏览渲染后的 .ipynb 时，即使没有运行中的 Plotly 环境，
# 图表也能正常显示。
import utils  # noqa: F401
from data import load_etfs
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_BARS = 1260  # 5年日线数据
INITIAL_CASH = 100_000
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "XLF", "EEM"]  # 高流动性，覆盖不同板块/地区
START_DATE = "2019-01-02"
END_DATE = "2023-12-29"
MOMENTUM_LOOKBACK = 63  # 再平衡信号回溯的交易日数（约一个季度）

# %% [markdown]
# <a id="1-commission-model-taxonomy"></a>
#
# ## 1. 佣金模型分类
#
# 股票类佣金模型接收股数和价格；期货模型则接收合约数、价格和合约乘数。将这两套计量单位分开，可避免把合约数误标为股数。

# %%
equity_commission_models = {
    "NoCommission": NoCommission(),
    "Percentage (10bp)": PercentageCommission(rate=0.001),
    "PerShare ($0.005)": PerShareCommission(per_share=0.005, minimum=1.0),
    "Combined (5bp + $1)": CombinedCommission(percentage=0.0005, fixed=1.0),
    "Tiered": TieredCommission(tiers=[(10_000, 0.001), (50_000, 0.0008), (float("inf"), 0.0005)]),
}
futures_commission_model = FuturesCommission(per_block=2.25)
commission_models = {**equity_commission_models, "FuturesCommission": futures_commission_model}

SHARE_PRICE = 100.0
SHARE_QUANTITIES = [10, 50, 100, 500, 1000, 5000, 10000]

commission_rows = []
for name, model in equity_commission_models.items():
    for quantity in SHARE_QUANTITIES:
        notional = quantity * SHARE_PRICE
        cost = model.calculate("TEST", quantity, SHARE_PRICE)
        commission_rows.append(
            {
                "model": name,
                "quantity": quantity,
                "notional": notional,
                "cost": cost,
                "cost_bps": cost / notional * 10_000,
            }
        )
commission_df = pl.DataFrame(commission_rows)

# %% [markdown]
# <a id="compare-equity-style-cost-profiles"></a>
#
# ### 比较股票类成本曲线

# %%
profile_colors = ml4t_palette(5, categorical=True)
profile_dashes = ["dot", "solid", "dash", "dashdot", "longdash"]
fig = go.Figure()
for (name, _model), color, dash in zip(
    equity_commission_models.items(), profile_colors, profile_dashes, strict=True
):
    subset = commission_df.filter(pl.col("model") == name)
    fig.add_trace(
        go.Scatter(
            x=subset["notional"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            customdata=subset["quantity"].to_list(),
            hovertemplate="Notional: $%{x:,.0f}<br>Quantity: %{customdata:,.0f} shares"
            "<br>Commission: %{y:.2f} bps<extra>%{fullData.name}</extra>",
        )
    )
fig.update_layout(
    title="One-way commission against trade notional, by commission model",
    xaxis_title=f"Trade notional at ${SHARE_PRICE:,.0f} per share (log scale)",
    yaxis_title="One-way commission (bps of notional)",
    xaxis_type="log",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Five lines of one-way commission in basis points against trade notional on a logarithmic "
    "horizontal axis, one per commission model. The no-commission line runs flat along the "
    "bottom and the percentage line runs flat across the whole range. The three models carrying "
    "a minimum or a per-share element each descend to a floor, the per-share one falling from "
    "the smallest ticket and the tiered one holding level before it steps down, so the models "
    "are furthest apart on the small tickets at the left and converge towards the right.",
)

# %% [markdown]
# **发现**：按比例收费的费率以基点计保持不变。最低费用和固定费用在小额订单中占比更高；随着名义金额增大，按股收费和分级门槛会形成不同的成本曲线。

# %% [markdown]
# <a id="normalize-a-futures-contract-example"></a>
#
# ### 对期货合约示例进行单位归一化

# %%
FUTURES_QUANTITY = 10
FUTURES_PRICE = 4_000.0
FUTURES_MULTIPLIER = 50.0
futures_notional = FUTURES_QUANTITY * FUTURES_PRICE * FUTURES_MULTIPLIER
futures_commission = futures_commission_model.calculate(
    "ES", FUTURES_QUANTITY, FUTURES_PRICE, multiplier=FUTURES_MULTIPLIER
)
futures_commission_bps = futures_commission / futures_notional * 10_000
display(
    Markdown(
        f"**Futures example**: {FUTURES_QUANTITY} contracts at "
        f"${FUTURES_PRICE:,.0f} with a ${FUTURES_MULTIPLIER:,.0f} multiplier "
        f"represent **${futures_notional:,.0f}** of notional. The per-contract "
        f"schedule charges **${futures_commission:,.2f}**, or "
        f"**{futures_commission_bps:.2f} bps one way**."
    )
)

# %% [markdown]
# <a id="2-slippage-model-taxonomy"></a>
#
# ## 2. 滑点模型分类
#
# 大多数滑点模型返回单单位价格调整。默认情况下，`SpreadSlippage` 将输入视为完整报价点差，并按每一边收取半点差。`FuturesSlippage` 返回美元总额，因此单独处理，不纳入参与率曲线。

# %%
per_unit_slippage_models = {
    "NoSlippage": NoSlippage(),
    "Fixed ($0.01)": FixedSlippage(amount=0.01),
    "Spread ($0.04 full)": SpreadSlippage(spread=0.04),
    "Percentage (10bp)": PercentageSlippage(rate=0.001),
    "VolumeShare (0.1)": VolumeShareSlippage(impact_factor=0.1),
}
futures_slippage_model = FuturesSlippage(slippage_points=0.25)
slippage_models = {**per_unit_slippage_models, "FuturesSlippage": futures_slippage_model}

SLIPPAGE_PRICE = 100.0
BAR_VOLUME = 1_000_000
PARTICIPATION_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]

slippage_rows = []
for name, model in per_unit_slippage_models.items():
    for participation in PARTICIPATION_RATES:
        quantity = BAR_VOLUME * participation
        adjustment = model.calculate("TEST", quantity, SLIPPAGE_PRICE, BAR_VOLUME)
        slippage_rows.append(
            {
                "model": name,
                "participation": participation,
                "adjustment": adjustment,
                "cost_bps": adjustment / SLIPPAGE_PRICE * 10_000,
            }
        )
slippage_df = pl.DataFrame(slippage_rows)

# %% [markdown]
# <a id="compare-per-unit-slippage-profiles"></a>
#
# ### 比较单位滑点曲线

# %%
slippage_styles = {
    name: (color, dash)
    for (name, _model), color, dash in zip(
        per_unit_slippage_models.items(), profile_colors, profile_dashes, strict=True
    )
}
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Participation-invariant assumptions", "Volume-share response"],
    horizontal_spacing=0.15,
)
for name in ["NoSlippage", "Fixed ($0.01)", "Spread ($0.04 full)", "Percentage (10bp)"]:
    subset = slippage_df.filter(pl.col("model") == name)
    color, dash = slippage_styles[name]
    fig.add_trace(
        go.Scatter(
            x=subset["participation"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            hovertemplate="Participation: %{x:.1%}<br>Slippage: %{y:.2f} bps"
            "<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="add-the-participation-sensitive-panel"></a>
#
# ### 添加参与率敏感面板
#
# 按比例收费曲线提供固定的10个基点作为参考，与成交量占比响应曲线并列展示，并标出二者计算出的交叉点。

# %%
for name in ["Percentage (10bp)", "VolumeShare (0.1)"]:
    subset = slippage_df.filter(pl.col("model") == name)
    color, dash = slippage_styles[name]
    fig.add_trace(
        go.Scatter(
            x=subset["participation"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            showlegend=name == "VolumeShare (0.1)",
            hovertemplate="Participation: %{x:.1%}<br>Slippage: %{y:.2f} bps"
            "<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=2,
    )
fig.update_xaxes(title_text="Order participation", tickformat=".0%", row=1, col=1)
fig.update_xaxes(title_text="Order participation", tickformat=".0%", row=1, col=2)
fig.update_yaxes(title_text="One-way slippage (bps)", range=[-0.5, 11.5], row=1, col=1)
fig.update_yaxes(title_text="One-way slippage (bps)", row=1, col=2)
fig.update_layout(
    title="One-way slippage against order participation, by slippage model",
    height=450,
    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    margin=dict(b=95),
)
show_plotly_with_alt(
    fig,
    "Two panels of one-way slippage against order participation, sharing a legend. In the left "
    "panel four models each draw a flat horizontal line across the whole participation range, at "
    "four different levels, the lowest of them lying along the zero axis. In the right panel the "
    "volume-share model rises steeply and almost linearly with participation, reaching an order "
    "of magnitude above the flat percentage line drawn beside it for reference.",
)

# %% [markdown]
# **发现**：固定费用、点差和百分比费用假设都不会随价格柱参与率变化；成交量占比模型则会响应，因此在相同价格和成交量下，订单规模增大时只有这条曲线会发生变化。

# %%
# `FuturesSlippage` 返回美元总额，而非每单位价格调整值。
futures_slippage = futures_slippage_model.calculate(
    "ES", FUTURES_QUANTITY, FUTURES_PRICE, multiplier=FUTURES_MULTIPLIER
)
futures_slippage_bps = futures_slippage / futures_notional * 10_000
volume_share_crossover = (
    per_unit_slippage_models["Percentage (10bp)"].rate
    / per_unit_slippage_models["VolumeShare (0.1)"].impact_factor
)
display(
    Markdown(
        f"**Futures example**: {FUTURES_QUANTITY} contracts with "
        f"{futures_slippage_model.slippage_points:.2f} points of slippage cost "
        f"**${futures_slippage:,.2f}**, or **{futures_slippage_bps:.2f} bps one way**. "
        f"In the per-unit profile, volume-share slippage meets the 10 bps "
        f"percentage assumption at **{volume_share_crossover:.1%} participation**."
    )
)

# %% [markdown]
# **发现**：合约乘数会将较小的点数价格变动换算为美元总额。因此，在将期货成本与基点费率比较前，必须明确合约数、点数和乘数各自的单位。

# %% [markdown]
# <a id="3-asset-class-cost-configurations"></a>
#
# ## 3. 资产类别成本配置
#
# 我们定义四种示例单边成本构成。每一行都是考虑计量单位的独立场景，并不表示不同市场使用相同订单规模，也不代表这些假设估计了某个经纪商或交易场所的实际情况。

# %%
asset_class_configs = {
    "US Equities (retail)": {
        "commission": PerShareCommission(per_share=0.005, minimum=1.0),
        "slippage": PercentageSlippage(rate=0.0005),
        "trade_qty": 200,
        "trade_price": 150.0,
        "trade_volume": 2_000_000,
        "description": "Illustrative per-share fee with percentage slippage",
    },
    "ETFs (institutional)": {
        "commission": PercentageCommission(rate=0.0003),
        "slippage": VolumeShareSlippage(impact_factor=0.05),
        "trade_qty": 1000,
        "trade_price": 300.0,
        "trade_volume": 10_000_000,
        "description": "Low percentage fee, volume-dependent impact",
    },
    "CME Futures (ES)": {
        "commission": FuturesCommission(per_block=2.25),
        "slippage": FuturesSlippage(slippage_points=0.25),
        "multiplier": 50.0,  # ES 合约乘数（每点$50）
        "trade_qty": 5,
        "trade_price": 5000.0,
        "trade_volume": 50_000,
        "description": "Illustrative per-contract fee and one-tick slippage",
    },
    "Crypto (spot)": {
        "commission": PercentageCommission(rate=0.001),
        "slippage": PercentageSlippage(rate=0.002),
        "trade_qty": 0.5,
        "trade_price": 40_000.0,
        "trade_volume": 500,
        "description": "Illustrative percentage fee and slippage",
    },
}

# %% [markdown]
# <a id="compute-one-way-costs-for-each-asset-class"></a>
#
# ### 计算各资产类别的单边成本


# %%
def asset_class_cost_row(asset_class: str, cfg: dict) -> dict:
    """在单位口径明确的单边成本构成下评估一笔代表性交易。"""
    qty = cfg["trade_qty"]
    price = cfg["trade_price"]
    vol = cfg["trade_volume"]
    multiplier = cfg.get("multiplier", 1.0)
    trade_value = abs(qty * price * multiplier)
    if trade_value <= 0:
        raise ValueError("trade notional must be positive")

    commission_model = cfg["commission"]
    if isinstance(commission_model, FuturesCommission):
        commission = commission_model.calculate("TEST", qty, price, multiplier=multiplier)
    else:
        commission = commission_model.calculate("TEST", qty, price)

    slippage_model = cfg["slippage"]
    if isinstance(slippage_model, FuturesSlippage):
        slippage = slippage_model.calculate("TEST", qty, price, vol, multiplier=multiplier)
    else:
        slippage = slippage_model.calculate("TEST", qty, price, vol) * abs(qty)

    total = commission + slippage
    total_bps = total / trade_value * 10_000
    return {
        "asset_class": asset_class,
        "trade_value": trade_value,
        "commission": commission,
        "slippage": slippage,
        "commission_bps": commission / trade_value * 10_000,
        "slippage_bps": slippage / trade_value * 10_000,
        "total": total,
        "total_bps": total_bps,
        "description": cfg["description"],
    }


# %% [markdown]
# <a id="evaluate-the-four-illustrative-tickets"></a>
#
# ### 评估四种示例订单
#
# 每种佣金和滑点模型都只调用一次，因此输出的是指定交易的单边成本，而非往返成本。

# %%
rows = [asset_class_cost_row(asset_class, cfg) for asset_class, cfg in asset_class_configs.items()]

# %% [markdown]
# **解读**：四行结果将抽象的模型定义转换为原生单位场景。比较各组成部分的占比，可避免总基点数较大的场景掩盖较小成本构成的组成情况。

# %%
slippage_dominant = sum(row["slippage_bps"] > row["commission_bps"] for row in rows)
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[r["asset_class"] for r in rows],
        y=[r["commission_bps"] / r["total_bps"] * 100 for r in rows],
        name="Commission share",
        marker_color=COLORS["blue"],
        marker_pattern_shape="/",
        customdata=[[r["commission_bps"], r["total_bps"]] for r in rows],
        hovertemplate="Commission: %{customdata[0]:.2f} bps"
        "<br>One-way total: %{customdata[1]:.2f} bps<extra></extra>",
    )
)
_ = fig.add_trace(
    go.Bar(
        x=[r["asset_class"] for r in rows],
        y=[r["slippage_bps"] / r["total_bps"] * 100 for r in rows],
        name="Slippage share",
        marker_color=COLORS["amber"],
        marker_pattern_shape="x",
        customdata=[[r["slippage_bps"], r["total_bps"]] for r in rows],
        hovertemplate="Slippage: %{customdata[0]:.2f} bps"
        "<br>One-way total: %{customdata[1]:.2f} bps<extra></extra>",
    )
)

# %% [markdown]
# <a id="label-native-unit-totals"></a>
#
# ### 标注原生单位总额
#
# 柱高用于比较成本组成。直接标注保留了各场景的单边基点量级，避免最大市场的数据压缩其他场景的显示范围。

# %%
for row in rows:
    fig.add_annotation(
        x=row["asset_class"],
        y=103,
        text=f"{row['total_bps']:.2f} bps total",
        showarrow=False,
        font=dict(color=COLORS["neutral"], size=10),
    )
fig.update_layout(
    title="Slippage and commission shares of one-way cost, by asset class",
    xaxis_title="Illustrative asset-class stack",
    yaxis_title="Share of one-way total cost (%)",
    yaxis_range=[0, 112],
    barmode="stack",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Four stacked bars, one per asset-class stack, each running the full height of the axis and "
    "split between a slippage share and a commission share, with the one-way total in basis "
    "points annotated above each bar. Slippage is the larger share in three of the four stacks "
    "and is nearly the whole bar in one of them; the institutional ETF stack reverses that, with "
    "commission taking nearly the whole bar and only a sliver of slippage capping it.",
)

# %%
display(
    Markdown(
        f"**Composition**: slippage is the larger share in **{slippage_dominant} of "
        f"{len(rows)}** of these illustrative stacks."
    )
)

# %% [markdown]
# **发现**：应根据成本组成而非跨市场金额大小，确定首先需要调查的环节。滑点占比较高时应检查执行过程；费用占比较高时应检查经纪商或交易场所的费率表。

# %% [markdown]
# <a id="4-pl-sensitivity-does-model-choice-matter"></a>
#
# ## 4. 损益敏感性：模型选择是否重要？
#
# 对一个按月再平衡的高流动性 ETF 动量策略，我们使用每种适用于股票的佣金模型运行同一动量规则。价格面板来自人工选择的 ETF 投资范围的真实日 OHLCV 数据。该固定范围不是历史时点成分数据，存在幸存者偏差和选择偏差。此处既没有留出集，也没有模型选择，因此结果展示的是成本机制，而非无偏的策略表现。

# %% [markdown]
# <a id="load-the-real-etf-price-panel"></a>
#
# ### 加载真实 ETF 价格面板

# %%
loaded_prices_df = (
    load_etfs(symbols=ETF_SYMBOLS, start_date=START_DATE, end_date=END_DATE)
    .select("timestamp", "symbol", "open", "high", "low", "close", "volume")
    .sort("symbol", "timestamp")
)
dates = loaded_prices_df["timestamp"].unique().sort()[:N_BARS]
test_prices_df = loaded_prices_df.filter(pl.col("timestamp").is_in(dates.implode()))

# %% [markdown]
# <a id="validate-the-canonical-panel"></a>
#
# ### 验证规范价格面板

# %%
SYMBOLS = sorted(test_prices_df["symbol"].unique().to_list())
assert set(SYMBOLS) == set(ETF_SYMBOLS), (
    f"loaded universe {SYMBOLS} does not match requested {ETF_SYMBOLS}; "
    "a missing symbol would silently change the experiment"
)
assert test_prices_df.height > 0, "the ETF panel is empty"
assert test_prices_df.unique(subset=["symbol", "timestamp"]).height == test_prices_df.height
assert test_prices_df.null_count().select(pl.sum_horizontal(pl.all())).item() == 0
for price_column in ["open", "high", "low", "close"]:
    assert test_prices_df.select((pl.col(price_column) > 0).all()).item()
assert test_prices_df.select(
    (pl.col("high") >= pl.max_horizontal("open", "low", "close")).all()
).item()
assert test_prices_df.select(
    (pl.col("low") <= pl.min_horizontal("open", "high", "close")).all()
).item()
assert test_prices_df.select((pl.col("volume") >= 0).all()).item()
coverage = test_prices_df.group_by("symbol").agg(n_sessions=pl.col("timestamp").n_unique())
assert coverage["n_sessions"].n_unique() == 1
assert coverage["n_sessions"][0] == len(dates)
assert test_prices_df.height == len(SYMBOLS) * len(dates)
display(
    Markdown(
        f"Loaded a balanced panel of **{test_prices_df.height:,} rows**, "
        f"**{len(SYMBOLS)} fixed ETFs**, and **{len(dates):,} sessions** from "
        f"**{dates.min()}** through **{dates.max()}**. Canonical keys are unique, "
        "OHLCV values are complete, prices are positive, and volume is nonnegative."
    )
)

# %% [markdown]
# <a id="momentum-based-rebalance-targets"></a>
#
# ### 基于动量的再平衡目标
#
# 再平衡信号采用真实的回溯动量规则：每个再平衡日按 `MOMENTUM_LOOKBACK` 日收益排名，等权持有排名前三的 ETF。
# 收盘时点 $t$ 的信号只使用截至 $t$ 的收盘数据。`NEXT_BAR` 会在该收盘后提交目标权重，并于 $t+1$ 开盘成交。预先计算确定性目标不会改变这一事件顺序。


# %%
momentum = test_prices_df.with_columns(
    mom=pl.col("close").pct_change(MOMENTUM_LOOKBACK).over("symbol")
)

# %% [markdown]
# <a id="convert-the-trailing-rule-into-cadence-specific-targets"></a>
#
# ### 将回溯规则转换为各频率对应的目标权重
#
# 每种频率会在不同的决策日期采样，因此产生不同持仓和交易路径。使用的规则相同，实际信号路径则不同。


# %%
def make_weight_dict(step: int) -> dict:
    """按指定频率，将回溯动量排名前3的品种作为等权目标。"""
    weights = {}
    for ts in dates.gather_every(step):
        ranked = (
            momentum.filter((pl.col("timestamp") == ts) & pl.col("mom").is_not_null())
            .sort("mom", descending=True)
            .head(3)
        )
        if ranked.height == 3:
            weights[ts] = {symbol: 1.0 / 3 for symbol in ranked["symbol"].to_list()}
    return weights


# %% [markdown]
# <a id="monthly-targets-for-the-base-sensitivity-test"></a>
#
# ### 基础敏感性测试的月度目标权重

# %%
weight_dict = make_weight_dict(21)


# %% [markdown]
# <a id="5-monthly-rebalance-sensitivity-harness"></a>
#
# ## 5. 月度再平衡敏感性分析框架
#
# 现在将成本模型接入最小化回测，使比较从单笔成本计算扩展到实际组合结果。


# %%
class SimpleStrategy(Strategy):
    """由预先计算的权重字典驱动的再平衡策略。"""

    def __init__(self, weight_dict):
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.005,
                allow_fractional=True,
            )
        )
        self._weights = weight_dict

    def on_data(self, timestamp, data, context, broker):
        if timestamp not in self._weights:
            return
        # 将目标限制在该价格柱数据中实际存在的品种；
        # 其他未预期的异常应直接显现，而不应被隐藏。
        targets = {a: w for a, w in self._weights[timestamp].items() if a in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %% [markdown]
# <a id="define-the-equity-compatible-commission-variants"></a>
#
# ### 定义适用于股票的佣金模型变体
#
# 由于这些交易对象是 ETF 股份而非期货合约，因此不使用期货模型。所有变体的滑点和策略输入均保持不变。

# %%
commission_tests = dict(equity_commission_models)

# %% [markdown]
# <a id="configure-next-open-execution"></a>
#
# ### 配置下一开盘执行

# %%
base_config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
)

# %% [markdown]
# <a id="execute-one-cost-model-variant"></a>
#
# ### 执行一种成本模型变体
#
# 根据收盘 $t$ 确定的目标会在 `on_data()` 中提交，并于 $t+1$ 开盘成交。该函数会为每种费率安排返回相同的四项诊断指标。


# %%
def run_backtest_variant(weight_dict: dict, commission_model, config: BacktestConfig) -> dict:
    """使用一种佣金模型运行简化策略。"""
    feed = DataFeed(prices_df=test_prices_df)
    strategy = SimpleStrategy(weight_dict)
    engine = Engine(feed=feed, strategy=strategy, config=config)
    engine.broker.commission_model = commission_model
    result = engine.run()
    return {
        "sharpe": float(result.metrics.get("sharpe", 0.0)),
        "total_return": float(result.equity.total_return),
        "total_commission": float(sum(t.fees for t in result.trades)),
        "n_trades": len(result.trades),
    }


# %% [markdown]
# <a id="run-the-monthly-rebalance-cost-comparison"></a>
#
# ### 运行月度再平衡成本比较

# %%
pnl_results = {}
for name, comm_model in commission_tests.items():
    pnl_results[name] = run_backtest_variant(weight_dict, comm_model, base_config)

# %% [markdown]
# **发现**：该比较在固定月度规则下单独考察佣金计算。悬停字段保留收益、费用和交易次数，无需再以终端表格重复展示结果。

# %%
sharpe_vals = [v["sharpe"] for v in pnl_results.values()]
names = list(pnl_results.keys())
sharpe_range = max(sharpe_vals) - min(sharpe_vals)
x_padding = max(sharpe_range * 0.4, 0.01)
monthly_customdata = [
    [metrics["total_return"], metrics["total_commission"], metrics["n_trades"]]
    for metrics in pnl_results.values()
]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        y=names,
        mode="markers+text",
        x=sharpe_vals,
        marker=dict(
            color=profile_colors,
            size=11,
            symbol=["circle", "square", "diamond", "x", "triangle-up"],
        ),
        text=[f"{value:.4f}" for value in sharpe_vals],
        textposition="middle right",
        customdata=monthly_customdata,
        hovertemplate="Sharpe: %{x:.4f}<br>Return: %{customdata[0]:.2%}"
        "<br>Commission: $%{customdata[1]:,.0f}<br>Trades: %{customdata[2]:,.0f}<extra></extra>",
    )
)
fig.update_layout(
    title="Net Sharpe by commission model, monthly rebalancing",
    xaxis_title="Net Sharpe ratio",
    yaxis_title="Commission model",
    xaxis_range=[min(sharpe_vals) - x_padding, max(sharpe_vals) + x_padding],
    height=420,
    showlegend=False,
    margin=dict(l=175),
)
show_plotly_with_alt(
    fig,
    "A dot plot of net Sharpe by commission model, one row per model, each marker a different "
    "shape and colour and labelled with its value. The whole set spans a narrow range of the "
    "Sharpe axis: the no-commission and per-share rows sit at the right-hand end and are almost "
    "indistinguishable from one another, the percentage row sits furthest left, and the tiered "
    "and combined rows fall between them.",
)

# %% [markdown]
# <a id="read-the-monthly-sensitivity"></a>
#
# ### 解读月度敏感性

# %%
display(
    Markdown(
        f"Across the {len(commission_tests)} equity-compatible schedules, "
        f"monthly net Sharpe spans "
        f"**{sharpe_range:.4f}** on this **{len(SYMBOLS)}-ETF**, "
        f"**{len(dates):,}-session** demonstration. This magnitude describes the "
        "fixed panel and rule; it is not an out-of-sample performance estimate."
    )
)

# %% [markdown]
# **机制说明**：Sharpe 区间标量将月度比较压缩为一个数值；其量级仅适用于这一固定动量面板，并非对佣金模型敏感性的普遍结论。本节重点是计算机制：百分比费率和分级费率随成交名义金额成比例累计，按股收费则随股数缩放；它们之间的差异取决于价格水平和交易规模，而不只是再平衡频率。更换投资范围或交易规模后，相对排序也会改变，因此应将此处差异视为机制示例，而非可直接迁移的量级结论。

# %% [markdown]
# <a id="6-cadence-sensitivity"></a>
#
# ## 6. 频率敏感性
#
# 我们以日度、周度和21个交易时段的频率应用同一回溯动量规则。各频率会采样不同日期，生成不同目标和交易，因此比较的是规则与频率共同作用下的路径，而非固定一条毛收益序列。

# %%
cadences = {"daily": 1, "weekly": 5, "monthly": 21}
cadence_weights = {label: make_weight_dict(days) for label, days in cadences.items()}

# %% [markdown]
# <a id="select-the-fee-contrast"></a>
#
# ### 选择费率对比
#
# 零佣金场景作为基线；10个基点的百分比费率用于单独考察同一费率规则在各频率交易路径上的累计影响。

# %%
test_models = {
    "NoCommission": NoCommission(),
    "Percentage (10bp)": PercentageCommission(rate=0.001),
}

# %% [markdown]
# <a id="run-the-frequency-sensitivity-grid"></a>
#
# ### 运行频率敏感性网格

# %%
freq_results = {}
freq_config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
)

for cadence_name in cadences:
    for model_name, comm_model in test_models.items():
        key = f"{cadence_name}/{model_name}"
        result = run_backtest_variant(cadence_weights[cadence_name], comm_model, freq_config)
        freq_results[key] = {
            "cadence": cadence_name,
            "model": model_name,
            "sharpe": result["sharpe"],
            "total_commission": result["total_commission"],
            "n_trades": result["n_trades"],
        }

# %% [markdown]
# **解读**：该网格固定动量公式和执行约定，只改变决策日期。调仓越快时费率造成的 Sharpe 差距越大，反映该路径生成了更多交易。

# %% [markdown]
# **发现**：在本示例中，日度规则属于高换手情形。结论仅适用于测试的三种频率；本 notebook 不会将其外推到日内或季度策略。

# %%
daily_spread = abs(
    freq_results["daily/Percentage (10bp)"]["sharpe"] - freq_results["daily/NoCommission"]["sharpe"]
)
monthly_spread = abs(
    freq_results["monthly/Percentage (10bp)"]["sharpe"]
    - freq_results["monthly/NoCommission"]["sharpe"]
)
amplification = daily_spread / monthly_spread if monthly_spread > 0 else float("inf")
cadence_labels = list(cadences)
frequency_styles = [
    ("NoCommission", COLORS["blue"], "circle", "solid"),
    ("Percentage (10bp)", COLORS["amber"], "square", "dash"),
]
frequency_series = {
    model_name: {
        "sharpe": [freq_results[f"{cadence}/{model_name}"]["sharpe"] for cadence in cadences],
        "commission": [
            freq_results[f"{cadence}/{model_name}"]["total_commission"] for cadence in cadences
        ],
    }
    for model_name in test_models
}

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Net Sharpe", "Total Commission"],
    horizontal_spacing=0.18,
)

# %% [markdown]
# <a id="plot-the-sharpe-paths"></a>
#
# ### 绘制 Sharpe 路径

# %%
for model_name, color, symbol, dash in frequency_styles:
    sharpes = frequency_series[model_name]["sharpe"]
    fig.add_trace(
        go.Scatter(
            x=cadence_labels,
            y=sharpes,
            name=model_name,
            mode="lines+markers+text",
            line=dict(color=color, dash=dash),
            marker=dict(symbol=symbol, size=8),
            text=[f"{value:.3f}" for value in sharpes],
            textposition="top center",
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="add-dollar-fees-and-complete-the-layout"></a>
#
# ### 添加美元费用并完成布局
#
# 第二个面板使用独立的美元尺度。共用的频率标签对齐各路径，但不表示 Sharpe 和费用的量级可以比较。

# %%
for model_name, color, symbol, dash in frequency_styles:
    commissions = frequency_series[model_name]["commission"]
    fig.add_trace(
        go.Scatter(
            x=cadence_labels,
            y=commissions,
            name=model_name,
            mode="lines+markers+text",
            line=dict(color=color, dash=dash),
            marker=dict(symbol=symbol, size=8),
            text=[f"${value:,.0f}" for value in commissions],
            textposition="top center",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_yaxes(title_text="Sharpe Ratio", row=1, col=1)
fig.update_yaxes(title_text="Total commission ($)", title_standoff=12, row=1, col=2)
fig.update_xaxes(title_text="Rebalance cadence", row=1, col=1)
fig.update_xaxes(title_text="Rebalance cadence", row=1, col=2)
fig.update_layout(
    height=480,
    title="Net Sharpe and total commission by rebalance cadence",
    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    margin=dict(b=100, t=100),
)
show_plotly_with_alt(
    fig,
    "Two panels against rebalance cadence, from daily to monthly, comparing a no-commission "
    "path with a percentage-fee path, every point labelled. In the Sharpe panel both paths rise "
    "towards monthly cadence and the gap between them closes as they go. In the commission "
    "panel the no-commission path is flat on zero while the fee path falls steeply from its "
    "daily value, so the two panels move in step.",
)

# %% [markdown]
# **发现**：沿日度交易路径，美元费用与 Sharpe 差距会同步扩大。该图并不表示在此固定样本比较之外，每节省一个基点都能线性提高 Sharpe。

# %%
display(
    Markdown(
        f"The 10 bps commission schedule changes Sharpe by **{daily_spread:.4f}** "
        f"at daily cadence and **{monthly_spread:.4f}** at 21-session cadence, "
        f"a **{amplification:.1f}x** ratio on these cadence-specific paths."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %%
model_count = len(commission_models) + len(slippage_models)
display(
    Markdown(
        f"- **Complete taxonomy**: the configured dictionaries cover "
        f"**{len(commission_models)} commission** and "
        f"**{len(slippage_models)} slippage** models, **{model_count} total**.\n"
        "- **Units come first**: shares, contracts, full spread, half-spread, "
        "per-unit adjustments, and total dollars are not interchangeable.\n"
        f"- **Monthly sensitivity is sample-specific**: commission choice moves "
        f"Sharpe by **{sharpe_range:.4f}** on the fixed ETF panel.\n"
        f"- **Cadence changes the trade path**: the daily fee-induced Sharpe gap "
        f"is **{amplification:.1f}x** the 21-session gap here, without supporting "
        "an intraday or quarterly extrapolation.\n"
        "- **Deployment requires measurement**: replace every illustrative fee, "
        "spread, and impact input with the strategy's executable venue terms.\n\n"
        "**Book**: Chapter 18, Sections 18.2-18.4 cover cost taxonomy, impact, "
        "and cadence.\n\n"
        "**Next**: See [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) "
        "for the execution-facing API."
    )
)
