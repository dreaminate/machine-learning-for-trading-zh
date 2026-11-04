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
# <a id="ml4t-library-volume-participation-limits"></a>
#
# # ML4T 库：成交量参与率上限
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 展示 ml4t.backtest.execution 中的 **VolumeParticipationLimit**，用于模拟真实的机构订单执行：
#
# 1. **成交量参与率概念**：机构为何限制市场足迹
# 2. **VolumeParticipationLimit API**：参数与行为
# 3. **跨多根价格柱部分成交**：大额订单自动拆分
# 4. **参与率比较**：保守、标准和激进的上限
# 5. **真实场景**：受成交量约束的大额订单
# 6. **与价格冲击模型集成**：完整还原执行过程
#
# **核心观点**：大额机构订单无法在不影响市场价格的情况下瞬间成交。成交量参与率上限根据可用流动性，将成交分散到多根价格柱上，以实现更真实的执行。
#
# **学习目标**
# - 说明交易台为何将参与率限制为价格柱可用成交量的一定比例
# - 解读 ML4T 执行经纪模块返回的 `ExecutionResult` 字段
# - 模拟不同参与率上限下跨价格柱和交易日的部分成交
# - 将数量上限与经价格冲击调整的成交定价相结合
#
# **书中对应内容：**第18章第18.5节（作为控制机制的执行算法）
#
# **前置条件：**阅读 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) 了解价格冲击模型 API，并阅读
# [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb) 了解基准计划逻辑。

# %% [markdown]
# <a id="imports--setup"></a>
#
# ## 导入与设置

# %%
"""ML4T 成交量参与率：基于真实 NASDAQ-100 流动性的执行约束。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest.execution import (
    SquareRootImpact,
    VolumeParticipationLimit,
)
from plotly.subplots import make_subplots

from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 母订单将针对由 AlgoSeek NASDAQ-100 分钟线构建的真实日内 (volume, price) 区间序列执行。参与率上限作用于每个区间的*实际*成交量，因此完成时间和实际成交价格完全由真实流动性决定；本 notebook 中不使用任何合成成交量曲线。

# %% tags=["parameters"]
EXEC_SYMBOLS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]  # 高流动性 NASDAQ-100 品种
PRIMARY_SYMBOL = "AAPL"  # 用于真实交易时段执行模拟的品种
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
INTERVAL_MINUTES = 15  # 执行网格；09:30–16:00 每个交易时段分为26个区间
CALIBRATION_SESSIONS = 20  # 执行前用于估计 ADV 的已完成交易时段数
ORDER_PCT_ADV = 0.5  # 母订单占实测 ADV 的比例
PARTICIPATION_RATES = [0.05, 0.10, 0.25]
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="part-1-why-volume-participation-limits"></a>
#
# ## Part 1：为何需要成交量参与率上限？
#
# 机构交易者面临一项基本约束：**订单成交量超过市场成交量的一定比例，就会推动价格朝不利方向变动**。
#
# <a id="the-problem"></a>
#
# ### 问题
#
# 价格冲击取决于订单占当日成交量的比例。仅占日成交量个位数百分比低端的订单，通常能以较小影响被市场吸收；接近日成交量十分之一的订单，在执行过程中就会使价格朝不利方向移动；接近日成交量一半的订单，则无法以接近到达价格的水平成交。
#
# <a id="industry-practice"></a>
#
# ### 行业实践
#
# 机构交易台通常将参与率上限设在十几个百分点到二十个百分点左右，具体选择取决于执行速度与价格冲击之间的权衡。隐蔽型上限将市场足迹降至最低，但接受较长执行期限；标准上限平衡两者；激进上限能快速完成交易，但需承担相应成本，适用于流动性极高的品种或紧急情形。本 notebook 比较的三个上限在参数单元格中设置，并标注在下方每张图中。

# %%
# 展示 VolumeParticipationLimit API。
limit = VolumeParticipationLimit(max_participation=0.10)

print("VolumeParticipationLimit Configuration")
print("=" * 50)
print(f"Max Participation Rate: {limit.max_participation:.0%}")
print(f"Min Volume Threshold:   {limit.min_volume:,.0f}")

# 示例计算。
order_qty = 50_000  # 股
bar_volume = 100_000  # 股
price = 150.0

result = limit.calculate(order_qty, bar_volume, price)

print(f"\nExample: {order_qty:,} share order, {bar_volume:,} bar volume")
print(f"  Max fillable (10%):  {bar_volume * 0.10:,.0f} shares")
print(f"  Fillable quantity:   {result.fillable_quantity:,.0f} shares")
print(f"  Remaining quantity:  {result.remaining_quantity:,.0f} shares")
print(f"  Participation rate:  {result.participation_rate:.1%}")
print(f"  Is partial fill:     {result.is_partial}")

# %%
display(
    Markdown(
        f"**Finding**: A {order_qty:,.0f}-share parent order facing a "
        f"{bar_volume:,.0f}-share bar releases only "
        f"{result.fillable_quantity:,.0f} shares under a "
        f"{limit.max_participation:.0%} participation cap."
    )
)

# %% [markdown]
# <a id="part-2-the-executionresult-object"></a>
#
# ## Part 2：ExecutionResult 对象
#
# VolumeParticipationLimit 计算可成交数量时，会返回包含完整执行详情的
# `ExecutionResult`：
#
# ```python
# @dataclass
# class ExecutionResult:
#     fillable_quantity: float    # 本根价格柱可成交的股数
#     remaining_quantity: float   # 排队等待下一根价格柱成交的股数
#     adjusted_price: float       # 价格（可能已计入冲击）
#     impact_cost: float          # 市场冲击成本
#     participation_rate: float   # 实际成交量占比
# ```

# %%
# 展示参与率上限为10%时的不同执行场景。
limit = VolumeParticipationLimit(max_participation=0.10)
price = 100.0

scenarios = [
    ("Small order (within limit)", 5_000, 100_000),
    ("Medium order (at limit)", 10_000, 100_000),
    ("Large order (exceeds limit)", 50_000, 100_000),
    ("Very large order (5x limit)", 100_000, 100_000),
    ("Low volume bar", 10_000, 10_000),
    ("No volume data", 10_000, None),
]

scenario_rows = []
for name, order_qty, volume in scenarios:
    result = limit.calculate(order_qty, volume, price)
    scenario_rows.append(
        {
            "scenario": name,
            "order_qty": order_qty,
            "bar_volume": volume,
            "fill_qty": result.fillable_quantity,
            "remaining_qty": result.remaining_quantity,
            "participation_rate": result.participation_rate if volume else None,
        }
    )

scenarios_df = pl.DataFrame(scenario_rows)
scenarios_df

# %% [markdown]
# **发现**：`ExecutionResult` 将上限规则转化为可操作的状态。当当前流动性无法安全承接订单时，剩余数量就是经纪端留待下一根价格柱处理的队列。

# %% [markdown]
# <a id="part-3-real-intraday-liquidity"></a>
#
# ## Part 3：真实日内流动性
#
# 参与率上限只有相对于*真实*流动性才有意义。我们加载 AlgoSeek NASDAQ-100 分钟线，将其汇总到15分钟执行网格，并为一个高流动性品种构建连续的区间序列（每个区间包含实际成交量和成交量加权价格）。母订单将逐个区间通过这一真实序列执行。


# %%
def load_intraday_panel(
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    """将常规交易时段的分钟线汇总到日内执行网格。"""
    session_start = 9 * 60 + 30  # 以当天分钟数表示的09:30
    session_end = 16 * 60  # 16:00
    return (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .filter(pl.col("symbol").is_in(symbols))
        .select("timestamp", "symbol", "volume", "last_trade_price")
        .filter(pl.col("last_trade_price").is_not_null() & (pl.col("volume") > 0))
        .with_columns(
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32)
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(timestamp=pl.col("timestamp").dt.truncate(f"{interval_minutes}m"))
        .group_by("symbol", "timestamp")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
        )
        .with_columns(session=pl.col("timestamp").dt.date())
        .sort("symbol", "timestamp")
        .collect()
    )


# %%
panel = load_intraday_panel(EXEC_SYMBOLS, TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)

# 使用已完成的交易时段进行校准，然后严格从其后开始执行。
seq = panel.filter(pl.col("symbol") == PRIMARY_SYMBOL).sort("timestamp")
sessions = seq["session"].unique(maintain_order=True).to_list()
calibration_sessions = sessions[:CALIBRATION_SESSIONS]
execution_sessions = sessions[CALIBRATION_SESSIONS:]
calibration = seq.filter(pl.col("session").is_in(calibration_sessions))
execution = seq.filter(pl.col("session").is_in(execution_sessions))

adv = float(calibration.group_by("session").agg(dv=pl.col("volume").sum())["dv"].mean())
order_shares = int(round(ORDER_PCT_ADV * adv))

print(f"Primary symbol: {PRIMARY_SYMBOL}")
print(
    f"Calibration:    {len(calibration_sessions)} completed sessions through "
    f"{calibration_sessions[-1]}"
)
print(f"Execution:      {execution.height:,} intervals from {execution_sessions[0]}")
print(f"Calibration ADV:{adv:>14,.0f} shares")
print(f"Parent order:   {order_shares:,} shares ({ORDER_PCT_ADV:.0%} of ADV)")

# %% [markdown]
# **发现**：母订单规模固定为该品种实测 ADV 的一定比例，因此相对于单个交易时段的流动性确实较大。这正是参与率上限会实际生效的情形——小订单可在一个区间内全部成交，根本不会触及该约束。

# %% [markdown]
# <a id="walk-the-parent-order-against-real-intervals"></a>
#
# ### 将母订单逐步提交到真实区间
#
# 按成交量参与的订单会随市场成交逐笔响应：每笔市场交易发生后，累计子订单成交量不得超过 `cap × cumulative market
# volume`。将这一可行的连续过程汇总为15分钟价格柱后，区间结束时的成交量恰好为 `cap × realized interval volume`；由于子订单按比例参与整个区间的交易，成交价格就是区间 VWAP。模拟不会在区间开始时预知价格柱最终成交量；不同运行之间只有上限不同。

# %% [markdown]
# 简单的 DataFrame 辅助函数会添加累计成交股数、成本和完成情况。将这些统计单独处理，能让事件循环在 notebook 单元格中更易阅读。


# %%
def execution_frame(rows: list[dict], order_shares: int) -> pl.DataFrame:
    """将成交记录转换为累计执行路径。"""
    df = pl.DataFrame(rows)
    if df.height == 0:
        return df
    return df.with_columns(
        cumulative_shares=pl.col("fill_qty").cum_sum(),
        cumulative_cost=(pl.col("fill_qty") * pl.col("price")).cum_sum(),
    ).with_columns(pct_complete=pl.col("cumulative_shares") / order_shares * 100)


# %% [markdown]
# 执行过程在每个区间应用库中的上限，保留事件时间戳，并将未成交数量排入下一个观测区间。


# %%
def participation_walk(
    intervals: pl.DataFrame,
    order_shares: int,
    max_participation: float,
    min_volume: float = 0.0,
) -> pl.DataFrame:
    """根据真实的 (volume, price) 区间序列执行母订单。"""
    limit = VolumeParticipationLimit(max_participation=max_participation, min_volume=min_volume)
    remaining = order_shares
    rows: list[dict] = []
    sessions = intervals["session"].unique(maintain_order=True).to_list()
    session_index = {session: i for i, session in enumerate(sessions)}
    for i, row in enumerate(intervals.iter_rows(named=True)):
        if remaining <= 0:
            break
        result = limit.calculate(remaining, float(row["volume"]), float(row["price"]))
        if result.fillable_quantity <= 0:
            continue
        rows.append(
            {
                "bar": len(rows),
                "interval": i,
                "session_number": session_index[row["session"]],
                "timestamp": row["timestamp"],
                "bar_volume": float(row["volume"]),
                "price": float(row["price"]),
                "fill_qty": result.fillable_quantity,
                "remaining": result.remaining_quantity,
                "participation": result.participation_rate,
            }
        )
        remaining = result.remaining_quantity
    if remaining > 0:
        print(
            f"WARNING: parent order not fully filled - {remaining:,} of "
            f"{order_shares:,} shares remain after {len(rows)} intervals "
            f"(data window exhausted before completion)"
        )
    return execution_frame(rows, order_shares)


# %%
# 使用同一真实区间序列，对每个参与率上限运行执行过程。
results = {rate: participation_walk(execution, order_shares, rate) for rate in PARTICIPATION_RATES}

print("Participation Rate Comparison")
print(f"Order: {order_shares:,} shares ({PRIMARY_SYMBOL}, {ORDER_PCT_ADV:.0%} of ADV)")
print("=" * 70)
for rate, df in results.items():
    print(
        f"{rate:>5.0%} limit: {df.height:>3} intervals to complete, "
        f"{df['session_number'].max() + 1:>2} sessions, "
        f"avg participation: {df['participation'].mean():.1%}"
    )

comparison_df = pl.DataFrame(
    [
        {
            "participation_limit": rate,
            "intervals_to_complete": df.height,
            "sessions_to_complete": df["session_number"].max() + 1,
            "avg_participation": df["participation"].mean(),
            "vwap": df["cumulative_cost"][-1] / df["cumulative_shares"][-1],
        }
        for rate, df in results.items()
    ]
)

# %% [markdown]
# **发现**：在真实流动性下，唯一改变的因素是参与率上限，因此完成所需区间数和交易时段数的差异可直接归因于市场足迹控制。更严格的上限会使同一母订单跨越更多真实区间和交易时段。

# %% [markdown]
# <a id="plot-completion-paths-by-participation-limit"></a>
#
# ### 按参与率上限绘制完成路径

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["5% Participation", "10% Participation", "25% Participation"],
)

colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for i, (rate, df) in enumerate(results.items()):
    if df.height == 0:
        continue
    fig.add_scatter(
        x=df["bar"].to_list(),
        y=df["pct_complete"].to_list(),
        mode="lines+markers",
        name=f"{rate:.0%}",
        line=dict(color=colors[i], width=2),
        marker=dict(size=5),
        row=1,
        col=i + 1,
    )
    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color=COLORS["neutral"],
        row=1,
        col=i + 1,
    )

fig.update_xaxes(title_text="Executed interval (count)")
fig.update_yaxes(title_text="Parent order filled (%)", range=[0, 105])
fig.update_layout(
    title="Cumulative parent-order fill by executed interval, one panel per cap",
    height=400,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Three side-by-side line charts of cumulative parent-order fill against executed interval, "
    "one panel per participation cap. Every curve climbs from the origin to the dashed "
    "completion line at the top, and the horizontal extent each panel needs shrinks by roughly "
    "an order of magnitude as the cap loosens from left to right.",
)

# %%
summary = {row["participation_limit"]: row for row in comparison_df.iter_rows(named=True)}
clearing = ", ".join(
    f"{row['intervals_to_complete']} intervals ({row['sessions_to_complete']} sessions) "
    f"at a {row['participation_limit']:.0%} cap"
    for row in comparison_df.iter_rows(named=True)
)
display(
    Markdown(
        f"**Finding**: The calibrated half-ADV order clears in {clearing}. "
        "The faster schedule consumes more of each interval's liquidity and "
        "therefore accepts more market-impact risk per fill."
    )
)

# %% [markdown]
# <a id="part-4-large-order-execution-timeline"></a>
#
# ## Part 4：大额订单执行时间线
#
# 同一真实执行过程会给出投资组合经理需要权衡的实际结果：完成订单所需的区间数和交易时段数、根据真实价格计算的实际 VWAP，以及每个区间实际占用的成交量比例。

# %%
# 汇总各参与率上限下的真实执行结果。
for rate, df in results.items():
    if df.height == 0:
        continue
    vwap = df["cumulative_cost"][-1] / df["cumulative_shares"][-1]
    print(f"\n{rate:.0%} Participation Limit:")
    print(f"  Intervals to complete:  {df.height}")
    print(f"  Sessions to complete:   {df['session_number'].max() + 1}")
    print(f"  Realized VWAP:          ${vwap:.4f}")
    print(f"  Avg participation:      {df['participation'].mean():.1%}")

# %%
realized = ", ".join(
    f"${row['vwap']:.2f} at a {row['participation_limit']:.0%} cap"
    for row in comparison_df.iter_rows(named=True)
)
display(
    Markdown(
        f"**Finding**: Realized VWAP differs across caps ({realized}) because the schedules "
        "span different market-price windows. This timing or drift risk is distinct "
        "from the participation footprint measured within each interval."
    )
)

# %% [markdown]
# <a id="visualize-execution-timeline"></a>
#
# ### 可视化执行时间线

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Cumulative Fill (%)",
        "Fill Size per Interval",
        "Execution Price Path",
        "Participation Rate",
    ],
    vertical_spacing=0.12,
    horizontal_spacing=0.1,
)

colors = {0.05: COLORS["blue"], 0.10: COLORS["amber"], 0.25: COLORS["copper"]}

# %% [markdown]
# <a id="trace-helper-for-the-four-panel-diagnostic"></a>
#
# ### 四面板诊断图的轨迹辅助函数


# %%
def add_execution_traces(fig, df: pl.DataFrame, rate: float, color: str) -> None:
    name = f"{rate:.0%}"
    bars = df["bar"].to_list()
    marker = dict(color=color, size=4, opacity=0.6)
    panels = [
        (df["pct_complete"].to_list(), "lines", dict(color=color, width=2), 1, 1, True),
        (df["fill_qty"].to_list(), "markers", marker, 1, 2, False),
        (df["price"].to_list(), "lines", dict(color=color, width=1), 2, 1, False),
        ([p * 100 for p in df["participation"].to_list()], "markers", marker, 2, 2, False),
    ]
    for values, mode, style, row, col, showlegend in panels:
        fig.add_scatter(
            x=bars,
            y=values,
            mode=mode,
            name=name,
            row=row,
            col=col,
            showlegend=showlegend,
            line=style if mode == "lines" else None,
            marker=style if mode == "markers" else None,
        )


# %%
for rate, df in results.items():
    if df.height == 0:
        continue
    add_execution_traces(fig, df, rate, colors[rate])

# %%
# 完成执行诊断面板。
fig.add_hline(y=100, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

fig.update_xaxes(title_text="Interval", row=2, col=1)
fig.update_xaxes(title_text="Interval", row=2, col=2)
fig.update_yaxes(title_text="% Complete", row=1, col=1)
fig.update_yaxes(title_text="Shares", row=1, col=2)
fig.update_yaxes(title_text="Price ($)", row=2, col=1)
fig.update_yaxes(title_text="Participation (%)", row=2, col=2)

fig.update_layout(
    title="Fill, fill size, execution price and participation, by interval",
    height=600,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
show_plotly_with_alt(
    fig,
    "Four panels comparing the three participation caps. Cumulative fill: the loosest cap "
    "reaches the dashed completion line in a short burst while the tightest one climbs almost "
    "linearly over several times as many intervals. Fill size per interval: the loosest cap "
    "takes large fills early that decay quickly, while the tightest cap's fills stay small and "
    "even across the whole horizon. Execution price path: the traded price wanders inside a "
    "narrow band with no trend. Participation rate: each schedule holds a flat horizontal line "
    "at its own cap, with only isolated points below it.",
)

# %% [markdown]
# **发现**：执行时间线直观展示了这种权衡。保守上限会将订单分散到更多真实区间和交易时段；激进上限则提高每个区间的成交量，因此流动性较弱时发生不利价格冲击的可能性也更高。

# %% [markdown]
# <a id="part-5-combining-with-market-impact-models"></a>
#
# ## Part 5：与市场冲击模型结合
#
# 若要更完整地还原执行过程，应结合：
#
# 1. **VolumeParticipationLimit**：控制每根价格柱可以成交*多少数量*
# 2. **MarketImpactModel**：根据参与率调整*价格*
#
# 经纪模块会按顺序应用这两种机制。

# %% [markdown]
# <a id="combined-volume-limit-and-impact-pricing-example"></a>
#
# ### 组合成交量上限与价格冲击定价示例

# %%
# 展示成交量上限与价格冲击的组合效果。
volume_limit = VolumeParticipationLimit(max_participation=0.10)
impact_model = SquareRootImpact(coefficient=0.5, volatility=0.02)

# 场景。
order_qty = 50_000
bar_volume = 100_000
price = 100.0
is_buy = True

# 步骤1：应用成交量上限。
exec_result = volume_limit.calculate(order_qty, bar_volume, price)
fill_qty = exec_result.fillable_quantity

# 步骤2：应用市场冲击。
impact = impact_model.calculate(fill_qty, price, bar_volume, is_buy)
fill_price = price + impact

# %%
print("Combined Execution Model")
print("=" * 60)
print("\n1. Volume Participation Limit (10%):")
print(f"   Order quantity:     {order_qty:,} shares")
print(f"   Bar volume:         {bar_volume:,} shares")
print(f"   Max fillable:       {bar_volume * 0.10:,.0f} shares")
print(f"   Actual fill:        {fill_qty:,.0f} shares")
print(f"   Remaining:          {exec_result.remaining_quantity:,.0f} shares")

print("\n2. Market Impact (Square Root):")
print(f"   Fill quantity:      {fill_qty:,.0f} shares")
print(f"   Base price:         ${price:.4f}")
print(f"   Price impact:       ${impact:.4f} ({impact / price * 10000:.1f} bps)")
print(f"   Fill price:         ${fill_price:.4f}")

print("\n3. Total Execution Cost:")
notional = fill_qty * price
impact_cost = fill_qty * impact
print(f"   Notional:           ${notional:,.2f}")
print(f"   Impact cost:        ${impact_cost:,.2f}")
print(f"   Total cost:         ${notional + impact_cost:,.2f}")

# %% [markdown]
# **发现**：成交量上限与市场冲击回答的是不同问题。上限决定当前可以交易多少持仓；价格冲击模型决定获准成交的切片应承担多少价格让价。

# %% [markdown]
# <a id="part-6-minimum-volume-gate"></a>
#
# ## Part 6：最小成交量门槛
#
# `VolumeParticipationLimit` 还接受 `min_volume` 下限；若价格柱的实际成交量低于该值，就完全禁止执行。下方单元格同时设置两个参数，并报告哪些价格柱被该门槛拦截。
#
# **适用场景：**
# - 避免在流动性不足的时段（如午间）执行
# - 防止在停牌或交易稀少的股票上提交订单
# - 实施用于风险管理的“成交量门槛”

# %% [markdown]
# <a id="minimum-volume-gate-demonstration"></a>
#
# ### 最小成交量门槛示例

# %%
# 并列比较两个参与率上限，展示 min_volume 阈值的作用。
limit_no_gate = VolumeParticipationLimit(max_participation=0.10, min_volume=0)
limit_with_gate = VolumeParticipationLimit(max_participation=0.10, min_volume=5000)

order_qty = 10_000
price = 100.0

volume_levels = [1000, 3000, 5000, 10000, 50000]

gate_rows = []
for vol in volume_levels:
    result_no_gate = limit_no_gate.calculate(order_qty, vol, price)
    result_with_gate = limit_with_gate.calculate(order_qty, vol, price)
    gate_rows.append(
        {
            "bar_volume": vol,
            "no_gate_fill": result_no_gate.fillable_quantity,
            "gate_5k_fill": result_with_gate.fillable_quantity,
            "blocked_by_gate": result_with_gate.fillable_quantity == 0 and vol < 5000,
        }
    )

gate_df = pl.DataFrame(gate_rows)

# %% [markdown]
# 分组柱状图突出显示门槛造成的不连续性：成交量低于阈值时允许成交量骤降为零；成交量恢复后，两种策略的结果则一致。

# %%
fig = go.Figure()
fig.add_bar(
    x=[f"{volume:,}" for volume in gate_df["bar_volume"]],
    y=gate_df["no_gate_fill"].to_list(),
    name="No minimum-volume gate",
    marker_color=COLORS["amber"],
)
fig.add_bar(
    x=[f"{volume:,}" for volume in gate_df["bar_volume"]],
    y=gate_df["gate_5k_fill"].to_list(),
    name="5,000-share minimum",
    marker_color=COLORS["blue"],
)
fig.update_layout(
    title="Permitted fill by realized bar volume, with and without a floor",
    barmode="group",
    xaxis_title="Realized bar volume (shares)",
    xaxis_type="category",
    yaxis_title="Permitted fill (shares)",
)
show_plotly_with_alt(
    fig,
    "Grouped bar chart of permitted fill against realized bar volume, with one bar for the "
    "ungated rule and one for the minimum-volume rule at each volume. On the two thinnest bars "
    "only the ungated rule fills at all; from the threshold volume upward the two rules permit "
    "the same fill, and that fill keeps growing in proportion to bar volume, so the tallest pair "
    "is at the deepest bar.",
)

# %% [markdown]
# **发现**：最小成交量门槛提供了第二层执行约束，避免算法在成交量过低、无法安全支持哪怕很小参与率的价格柱中机械交易。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="volumeparticipationlimit-key-points"></a>
#
# ### VolumeParticipationLimit 要点
#
# 1. **用途**：将成交限制在成交量的一定比例内，以实现更真实的执行
# 2. **部分成交**：大额订单会自动拆分到多根价格柱上
# 3. **经纪模块集成**：经纪模块会在内部跟踪每笔母订单的剩余数量，并在后续价格柱中逐步放出
#
# <a id="parameter-guidelines"></a>
#
# ### 参数指南
#
# `max_participation` 用于调节执行速度与价格冲击：隐蔽设置将市场足迹降至最低并接受最长执行期限；标准设置是机构默认值；激进设置适用于流动性较好的品种或紧急订单。上方比较的三种设置均在参数单元格中定义，并标注在每张图上。`min_volume` 是独立的门槛，会直接禁止在流动性不足时段执行，而不是在这些时段缩小订单规模。
#
# <a id="combining-with-impact-models"></a>
#
# ### 与价格冲击模型结合
#
# 若要更完整地还原执行过程，应结合：
# 1. **VolumeParticipationLimit** - 控制每根价格柱的成交量
# 2. **SquareRootImpact** - 根据参与率调整价格
#
# **下一步**：阅读 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) 了解市场冲击模型选择，并阅读
# [`08_ml_dynamic_execution`](08_ml_dynamic_execution.ipynb) 了解自适应执行策略。

# %%
comparison_df

# %% [markdown]
# **发现**：参与率上限控制执行速度与价格冲击之间的权衡，最小成交量门槛则会阻止在不值得承担这一权衡的价格柱中成交。两者结合后，可将基准计划转化为考虑流动性的执行策略。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **参与率上限将市场足迹约束机制化**：无论母订单多么激进，上限都会将每笔子订单的成交量限制在累计市场成交量的固定比例内。这样便将目标计划转化为一系列可执行的子订单。
#
# 2. **部分成交量会在不同价格柱间累加**：`ExecutionResult` 返回当前价格柱的 `fillable_quantity` 和经纪队列中的 `remaining_quantity`。只有订单完成时，累计成交量才等于母订单数量；否则，剩余量需由下一根价格柱继续承接。
#
# 3. **完成时间与参与率上限大致成反比**：在 AAPL 的真实流动性下，对于同一笔按半个 ADV 校准的订单，上限越高，所需区间数和交易时段数越少。执行提速大致与上限成比例，但每个区间所占用的市场足迹也会相应增加；价格冲击随足迹增大，因此提高上限的实际成本是冲击风险，而非基准成交价变差。
#
# 4. **最小成交量门槛是第二层控制**：没有门槛时，即使设置了参与率上限，算法仍会在成交稀少的价格柱中执行，而此时即便很小的参与率也可能带来风险。`min_volume` 阈值会完全禁止成交，直至流动性恢复；这适用于午间或停牌市场。
#
# 5. **成交量上限与价格冲击模型回答不同问题**：上限决定当前交易*多少数量*；价格冲击模型决定获准切片应支付*多少价格让价*。生产执行会依次组合两者。
