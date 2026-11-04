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
# <a id="etf-momentum-the-same-strategy-run-two-ways"></a>
#
# # ETF 动量：同一策略的两种运行方式
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 一条轮动规则、一组月度目标权重、两种将目标转换为业绩记录的方式。第一种将滞后权重矩阵乘以收益率矩阵，这是用 pandas 或向量化库编写研究代码时常见的起点。第二种将相同目标交给 `ml4t-backtest`，由其逐根 K 线遍历数据、提交订单、按价格成交，并维护股数和现金余额。
#
# 两种运行方式使用相同的资产集合、信号、日期和每美元成交额对应的总成本。因此，期末财富的差异来自执行协议：何时按目标采取行动、按什么价格成交，以及账户是否必须持有整数股并具备足够现金。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 生成一组月度目标权重并驱动两种不同的模拟，使信号本身不会造成结果差异。
# - 使用同一段代码计算期末财富和摘要统计量，衡量两种方式的结果相差多少。
# - 列出两者仍然不同的假设——执行目标的时点、成交价格、成本收取方式，以及是否跟踪股数和现金——并对照代码核实，而不是根据库名称推断。
# - 说明两条日收益率序列之间的高相关性能够以及不能够说明什么。
#
# <a id="book-reference"></a>
#
# ## 教材参考
# 第 16 章第 16.3 节（现代回测工作台）。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - `01_backtest_first_principles`：从头构建本 ETF 动量交易协议。
# - `03_single_asset_vectorbt` 和 `04_single_asset_ml4t_backtest`：分别在单一资产上介绍两种实现方式。

# %% [markdown]
# <a id="two-ways-to-apply-one-target-schedule"></a>
#
# ## 应用同一目标权重安排的两种方式
#
# |  | 数组运算 | 顺序引擎 |
# |---|---|---|
# | 计算内容 | 滞后的目标权重乘以资产收益率，再对资产求和 | 逐根 K 线处理订单、成交、股数和现金余额 |
# | 运行速度优势 | 扫描参数网格，因为整段历史只需一次矩阵运算 | 没有明显优势；每次运行都要遍历所有 K 线 |
# | 必须明确说明的内容 | 无。时点、成交价格和成本由运算本身隐含决定 | 全部。配置必须指定执行模式、佣金和滑点率 |
# | 无法表达的内容 | 任何取决于账户自身状态的情况——止损、未成交订单或现金耗尽 | - |
#
# 这里的数组流程特意采用最简单的形式：滞后权重乘收益率。VectorBT 等向量化投资组合库也能表示下一根 K 线成交和逐笔成本；这样做会让两种方式更接近。本 notebook 隔离比较的是数组运算本身，而非任何特定库的能力上限。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""比较数组运算与顺序实现的 ETF 动量协议一致性。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.diagnostic.evaluation import PortfolioAnalysis

from data import load_etfs, load_macro
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产默认值；Papermill 会在此单元后注入覆盖参数。
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
LOOKBACK_PERIOD = 126
TOP_N = 3
REGIME_THRESHOLD = 0.005
INITIAL_CASH = 100_000
ENGINE_COMMISSION = 0.0005
ENGINE_SLIPPAGE = 0.0005

# %% [markdown]
# <a id="1-what-each-setting-decides"></a>
#
# ## 1. 各项设置决定什么
#
# 两种运行方式使用相同的资产集合、回看窗口、持仓数量和市场状态阈值，因此排名规则本身不会造成两者结果不同。
#
# 两者每美元成交额对应的成本也相同。顺序引擎将费用拆分为两部分：按成交名义金额百分比收取的佣金，以及应用于成交价格的滑点率。该库报告总交易成本时会将二者相加，因此数组流程将总和作为一项成本扣除。总成本对齐后，能够造成结果差异的只剩执行协议——何时执行目标、按什么价格成交，以及是否要遵守整数股和现金余额约束。
#
# ETF 篮子是固定且手工挑选的，宏观历史也是当前快照，而非当时发布值的记录。因此下方数字只描述本样本，并非该规则实盘收益的估计。

# %%
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD", "VNQ", "DBC"]
ARRAY_TURNOVER_COST = ENGINE_COMMISSION + ENGINE_SLIPPAGE

print("Strategy, shared by both runs")
print(f"  Universe: {len(ETF_SYMBOLS)} US-listed ETFs")
print(f"  Lookback window: {LOOKBACK_PERIOD} sessions")
print(f"  Positions held in a risk-on month: {TOP_N}, equally weighted")
print(f"  Risk-on while the 10Y-2Y spread exceeds: {REGIME_THRESHOLD:.2%}")
print(f"  Sample: {START_DATE} through {END_DATE}")
print("Cost per dollar traded, matched between the two runs")
print(f"  Sequential engine: {ENGINE_COMMISSION * 10_000:.0f} bps commission")
print(f"                   + {ENGINE_SLIPPAGE * 10_000:.0f} bps slippage")
print(f"  Array arithmetic:   {ARRAY_TURNOVER_COST * 10_000:.0f} bps on turnover")

# %% [markdown]
# <a id="2-load-the-data-both-runs-share"></a>
#
# ## 2. 加载两种运行方式共用的数据

# %%
etf_pl = load_etfs()
etf_pl = etf_pl.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
etf_pl = etf_pl.filter(
    (pl.col("symbol").is_in(ETF_SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)
assert etf_pl.n_unique(["symbol", "timestamp"]) == len(etf_pl)
required_columns = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
assert set(required_columns) <= set(etf_pl.columns)
assert etf_pl.select(pl.all_horizontal(pl.col(required_columns).is_not_null()).all()).item()
assert etf_pl.select((pl.col("close") > 0).all()).item()
assert etf_pl.select((pl.col("volume") >= 0).all()).item()

# %% [markdown]
# 在数组实现使用的 pandas 接口处，将规范长格式面板透视为宽表。向前填充只延用当时已经可用的观测。

# %%
close_prices_pl = etf_pl.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
close_prices = close_prices_pl.to_pandas()
close_prices.set_index("timestamp", inplace=True)

available_symbols = [s for s in ETF_SYMBOLS if s in close_prices.columns]
assert available_symbols == ETF_SYMBOLS, (
    f"missing from the panel: {set(ETF_SYMBOLS) - set(available_symbols)}"
)
close_prices = close_prices[ETF_SYMBOLS].ffill()
assert not close_prices.isna().any().any()

print(f"Panel: {len(close_prices):,} sessions x {len(ETF_SYMBOLS)} ETFs")
print(f"First session: {close_prices.index.min():%Y-%m-%d}")
print(f"Last session:  {close_prices.index.max():%Y-%m-%d}")

# %%
macro_df = load_macro()
assert macro_df.n_unique("timestamp") == len(macro_df)

yield_curve = (
    macro_df.select("timestamp", (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope"))
    .drop_nulls()
    .to_pandas()
    .set_index("timestamp")
)
yield_curve_aligned = yield_curve.reindex(close_prices.index, method="ffill")
assert not yield_curve_aligned["slope"].isna().any()
regime = (yield_curve_aligned["slope"] > REGIME_THRESHOLD).astype(int)

print(f"Yield-curve observations available: {len(yield_curve):,}")
print(f"Risk-on share of ETF sessions: {regime.mean():.1%}")

# %% [markdown]
# <a id="3-build-one-set-of-target-weights"></a>
#
# ## 3. 构建一组目标权重
#
# 从这里到本节结束的内容由两种运行方式共用。此处生成的权重矩阵是两种模拟唯一使用的输入，因此结果差异只能来自它们各自对该矩阵的处理方式。

# %%
daily_returns = close_prices.pct_change()
cumulative_return = close_prices.pct_change(LOOKBACK_PERIOD)
realized_vol = daily_returns.rolling(LOOKBACK_PERIOD).std() * np.sqrt(252)
momentum_score = cumulative_return / realized_vol
momentum_rank = momentum_score.rank(axis=1, ascending=False)

# %%
weights = pd.DataFrame(np.nan, index=close_prices.index, columns=ETF_SYMBOLS)
month = close_prices.index.to_period("M")
rebalance_dates = pd.DatetimeIndex(close_prices.index.to_series().groupby(month).last())

first_valid_momentum = momentum_rank.dropna(how="all").index[0]
first_day = close_prices.index[0]
weights.loc[first_day, :] = 0.0
weights.loc[first_day, "AGG"] = 0.60
weights.loc[first_day, "TLT"] = 0.40

for date in rebalance_dates:
    weights.loc[date, :] = 0.0
    if date < first_valid_momentum or date not in momentum_rank.index:
        weights.loc[date, "AGG"] = 0.60
        weights.loc[date, "TLT"] = 0.40
        continue

    if regime.loc[date] == 1:
        ranks = momentum_rank.loc[date]
        top_n_etfs = ranks[ranks <= TOP_N].index.tolist()
        weight = 1.0 / len(top_n_etfs) if len(top_n_etfs) > 0 else 0
        for etf in top_n_etfs:
            weights.loc[date, etf] = weight
    else:
        weights.loc[date, "AGG"] = 0.60
        weights.loc[date, "TLT"] = 0.40

weights = weights.ffill()
assert not weights.isna().any().any()
np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)

# %% [markdown]
# <a id="4-run-it-as-arithmetic"></a>
#
# ## 4. 将其作为数组运算运行
#
# 整个模拟只需三行代码。将权重矩阵滞后一行，使当日生效的权重来自前一收盘时点。将其乘以日收益率矩阵，并对资产求和，得到当日投资组合收益；再扣除与目标权重变动幅度成比例的成本。
#
# 这种方法从未表示一个真实账户：没有股数、没有现金，也没有成交。它假设投资组合始终处于目标权重，并获得目标资产的收盘到收盘收益；这与实际买入资产并不相同。

# %%
shifted_weights_vbt = weights.shift(1).fillna(0)
returns_vbt = close_prices.pct_change().fillna(0)
portfolio_returns_vbt = (shifted_weights_vbt * returns_vbt).sum(axis=1)

# 在 t 时点选出的目标会用于 t+1 收益区间。
target_turnover = weights.diff().fillna(weights).abs().sum(axis=1)
executed_turnover = target_turnover.shift(1).fillna(0)
cost_drag = executed_turnover * ARRAY_TURNOVER_COST

portfolio_returns_vbt_net = portfolio_returns_vbt - cost_drag
equity_vbt = INITIAL_CASH * (1 + portfolio_returns_vbt_net).cumprod()

print(f"Array arithmetic, ending equity: ${equity_vbt.iloc[-1]:,.0f}")
print(f"Turnover charged over the sample: {executed_turnover.sum():.1f}x portfolio value")

# %% [markdown]
# <a id="5-run-it-as-an-account"></a>
#
# ## 5. 将其作为账户运行
#
# 引擎逐根 K 线遍历价格历史，并在每根 K 线上调用策略对象。这里的策略只读取传入的目标权重，并要求 Broker 将账户调至这些权重；权重通过引擎的上下文数据框传入，即第 3 节构建的同一权重矩阵。订单生成、仓位规模计算和成交模拟都由引擎负责；`ExecutionMode.NEXT_BAR` 则指定在一根 K 线上提交的订单于下一根 K 线开盘成交。


# %%
class WeightRebalanceStrategy(Strategy):
    """根据上下文中预先计算的目标权重进行再平衡。

    使用 broker.rebalance_to_weights()；仓位规模计算、订单生成和成交模拟均由 Engine 内部处理。
    """

    def __init__(self, assets):
        self.assets = assets

    def on_data(self, timestamp, data, context, broker):
        target_weights = {}
        for asset in self.assets:
            w = context.get(f"w_{asset}", 0.0)
            if w is not None and not np.isnan(w):
                target_weights[asset] = w
        broker.rebalance_to_weights(target_weights)


# %%
# 为 ml4t-backtest Engine 准备数据（价格必须为长格式）。
etf_long = etf_pl.select(
    [
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
)

# 构建 context_df，保存每个时间戳对应的目标权重。
weight_records = []
for date in weights.index:
    row = {"timestamp": pd.Timestamp(date)}
    for sym in ETF_SYMBOLS:
        w = weights.loc[date, sym]
        row[f"w_{sym}"] = float(w) if not np.isnan(w) else 0.0
    weight_records.append(row)

context_df = pl.DataFrame(weight_records).with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
# 将上下文时间戳与价格时间戳对齐。
etf_long = etf_long.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))

# %% [markdown]
# 随后运行顺序引擎，会得到两个回答不同问题的计数。`num_fills` 统计成交次数。`trades` 列表并非成交计数：只有在仓位平仓、翻转或缩减时，引擎才会追加一笔交易；此外，最后一个交易时段仍未平仓的头寸也会按市价计入。因此，开仓和加仓本身不会出现在该列表中。

# %%
feed = DataFeed(prices_df=etf_long, context_df=context_df)
strategy = WeightRebalanceStrategy(assets=ETF_SYMBOLS)

config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    commission_rate=ENGINE_COMMISSION,
    slippage_rate=ENGINE_SLIPPAGE,
    calendar="NYSE",
)
engine = Engine(feed=feed, strategy=strategy, config=config)

results_ml4t = engine.run()

ec_ml4t = results_ml4t["equity"]
equity_ml4t = pd.Series(
    ec_ml4t.values, index=[t.date() if hasattr(t, "timestamp") else t for t in ec_ml4t.timestamps]
)
portfolio_returns_ml4t = equity_ml4t.pct_change().dropna()

print(f"Sequential account, ending equity: ${equity_ml4t.iloc[-1]:,.0f}")
print(f"Fills: {results_ml4t['num_fills']:,}")
print(f"Closed, reduced or still-open positions: {len(results_ml4t['trades']):,}")

# %% [markdown]
# 在计算比较指标之前先对齐两条收益序列，以消除框架比较中的日期集合差异。

# %%
array_returns = portfolio_returns_vbt_net.copy()
engine_returns = portfolio_returns_ml4t.copy()
array_returns.index = pd.to_datetime(array_returns.index)
engine_returns.index = pd.to_datetime(engine_returns.index)
comparison_returns = pd.concat(
    {"array_based": array_returns, "ml4t_backtest": engine_returns}, axis=1, join="inner"
).dropna()
assert comparison_returns.index.is_unique
assert not comparison_returns.isna().any().any()

# %% [markdown]
# <a id="6-compare-the-two-with-one-metric-implementation"></a>
#
# ## 6. 使用同一套指标实现进行比较
#
# 两条收益序列都通过同一个 `PortfolioAnalysis` 对象处理，因此两边的 Sharpe、Sortino 和回撤都由相同代码计算。这一点比听起来更重要：不同回测库对相同收益率报告不同 Sharpe 比率的情况很常见，但这并无信息量，因为差异来自年化或无风险利率约定，而非策略本身。比较引擎应比较其收益序列，而非报告结果。

# %%
vbt_analysis = PortfolioAnalysis(
    returns=comparison_returns["array_based"].to_numpy(), periods_per_year=252
)
ml4t_analysis = PortfolioAnalysis(
    returns=comparison_returns["ml4t_backtest"].to_numpy(), periods_per_year=252
)

vbt_stats = vbt_analysis.compute_summary_stats()
ml4t_stats = ml4t_analysis.compute_summary_stats()

metrics_labels = [
    "Total Return (%)",
    "CAGR (%)",
    "Volatility (%)",
    "Sharpe",
    "Sortino",
    "Max Drawdown (%)",
]
metric_scales = [100, 100, 100, 1, 1, 100]
vbt_vals = [
    vbt_stats.total_return,
    vbt_stats.annual_return,
    vbt_stats.annual_volatility,
    vbt_stats.sharpe_ratio,
    vbt_stats.sortino_ratio,
    vbt_stats.max_drawdown,
]
ml4t_vals = [
    ml4t_stats.total_return,
    ml4t_stats.annual_return,
    ml4t_stats.annual_volatility,
    ml4t_stats.sharpe_ratio,
    ml4t_stats.sortino_ratio,
    ml4t_stats.max_drawdown,
]

# %% [markdown]
# 该表使用相同日期的收益率和相同的指标实现；但执行和摩擦成本假设仍刻意保持不同。

# %%
parity_df = pl.DataFrame(
    {
        "metric": metrics_labels,
        "array_based": [float(v) * scale for v, scale in zip(vbt_vals, metric_scales, strict=True)],
        "ml4t_backtest": [
            float(value) * scale for value, scale in zip(ml4t_vals, metric_scales, strict=True)
        ],
        "array_minus_engine": [
            (float(vbt) - float(engine)) * scale
            for vbt, engine, scale in zip(vbt_vals, ml4t_vals, metric_scales, strict=True)
        ],
    }
)
parity_df

# %%
vbt_total = vbt_stats.total_return
ml4t_total = ml4t_stats.total_return
rel_diff = abs(vbt_total - ml4t_total) / max(abs(vbt_total), 0.0001)
ending_gap = float(equity_vbt.iloc[-1] - equity_ml4t.iloc[-1])
correlation = comparison_returns.corr().iloc[0, 1]

print(f"Common daily returns compared: {len(comparison_returns):,}")
print(f"Correlation between the two return series: {correlation:.4f}")
print(f"Total return, relative difference: {rel_diff:.1%}")
print(f"Ending equity, array minus sequential: ${ending_gap:,.0f}")

# %% [markdown]
# 依次从这四个数字中解读两点。
#
# 相关系数描述的是每日变化。它接近 1，是因为两条序列对相同资产集合作出反应，且持仓目标几乎相同。这表示两次运行对哪些日期表现好、表现好到什么程度大体一致。但它不说明收益水平：每日收益中的微小恒定差异不会体现在相关系数中，却会通过复利积累并影响最终结果。
#
# 总收益的相对差异才是关键；十四年间每日小幅差异的复利累积正会造成这种结果。两次运行的每美元成交成本相同，因此剩下的差异都来自执行协议：一种假定目标资产已持有，直接获得收盘到收盘收益；另一种则必须在下一交易日开盘用现有现金购买整数股。`07_engine_divergence_anatomy` 会逐项拆解这些差异；在这里它们共同作用，无法识别各自的贡献。

# %% [markdown]
# <a id="7-what-the-gap-looks-like-over-time"></a>
#
# ## 7. 差异随时间的变化
#
# 第一张图在同一坐标轴上绘制两条权益曲线。第二张图直接绘制两者之差，这是观察两条看起来几乎相同的曲线如何逐渐拉开距离的唯一方式。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=equity_vbt.index,
        y=equity_vbt,
        name="Array arithmetic",
        line=dict(color=COLORS["blue"], width=2),
    )
)

fig.add_trace(
    go.Scatter(
        x=equity_ml4t.index,
        y=equity_ml4t,
        name="Sequential engine",
        line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    )
)

fig.update_layout(
    title=(
        "Two simulations of one strategy, matched on cost per dollar traded"
        "<br><sup>US-listed ETF basket; monthly rebalance; equity in USD, "
        "starting from the same cash</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio equity (USD)",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of portfolio equity in US dollars for one strategy under two simulators, "
        "the array-arithmetic run in solid navy and the sequential-engine run in dashed grey, "
        "both from the same starting capital on one axis. The two consume the same weights "
        "and the same prices; what differs is that one applies the weights as vectorized "
        "arithmetic over the whole panel and the other steps through sessions in order. Drawn "
        "on a shared axis to show what that difference in method does to the level."
    ),
)

# %%
# 随时间变化的差异（先对齐索引类型）。
eq_vbt_dt = equity_vbt.copy()
eq_ml4t_dt = equity_ml4t.copy()
eq_vbt_dt.index = pd.to_datetime(eq_vbt_dt.index)
eq_ml4t_dt.index = pd.to_datetime(eq_ml4t_dt.index)
shared_eq = eq_vbt_dt.index.intersection(eq_ml4t_dt.index)
diff_series = eq_vbt_dt.loc[shared_eq] - eq_ml4t_dt.loc[shared_eq]

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=diff_series.index,
        y=diff_series,
        name="Array minus sequential",
        line=dict(color=COLORS["copper"], width=2),
    )
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(
    title=(
        "Array equity minus sequential equity, over the sample"
        "<br><sup>Array equity minus sequential equity, in USD; positive means the "
        "arithmetic is ahead</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Array minus sequential equity (USD)",
    height=400,
)
_nonzero_diff = diff_series[diff_series.abs() > 0]
_sign_changes = int(((_nonzero_diff > 0) != (_nonzero_diff > 0).shift(1)).iloc[1:].sum())
show_plotly_with_alt(
    fig,
    (
        "Line chart of array equity minus sequential equity in US dollars against date, with "
        "a dashed line at zero. Above the line the arithmetic run is ahead and below it the "
        "engine is. Drawn as a difference rather than as two curves because a difference "
        "resolves changes that are smaller than the line width on the panel above."
    ),
)

# %% [markdown]
# <a id="8-what-is-still-different-between-the-two-runs"></a>
#
# ## 8. 两次运行仍有哪些差异
#
# 每美元成交成本已对齐，但仍有五项差异；它们都是人为设定的建模假设，而非库本身的属性。
#
# |  | 数组运算 | 顺序引擎 |
# |---|---|---|
# | 调仓成本 | 每个交易时段都会免费重新应用目标权重，只在权重矩阵变化时收取换手成本 | 每次调仓都是真实订单：`on_data` 在每个交易时段调用 `rebalance_to_weights`，每笔成交都支付佣金和滑点 |
# | 执行目标的时点 | 立即执行，并用于接下来收盘到收盘收益 | 在该根 K 线上提交订单，下一根 K 线成交 |
# | 成交价格 | 隐含为收盘价，因为收益率正是按收盘到收盘计算 | 下一根 K 线的开盘价，并按滑点率向不利于订单的方向调整 |
# | 成本计费基数 | 目标权重的变化，不论是否真的能成交 | 实际成交的名义金额 |
# | 账户持有的资产 | 可取任意实数的权重 | 使用现有现金买入的整数股 |
#
# 第一项差异最大，也最不容易被察觉；一种常见说法并不准确。差异并非“引擎交易、数组方式不交易”。`(weights.shift(1) * returns).sum(axis=1)` 会在第一个交易时段之后的每个时段重新应用完整目标；由于 `weights.shift(1).fillna(0)` 使数组账户在开盘时段持有零仓位，因此它也会在之后每天被隐含地调回目标：价格变化会令隐含持仓漂移，下一行公式又会将其恢复。差异在于费用。`cost_drag` 根据 `weights.diff()` 计算，并应用相同的一期滞后，因此数组方式只对下方打印的 78 次目标变化收费，每次费用都计入新目标生效并开始产生收益的交易时段。
#
# 引擎无法这样操作。恢复目标权重意味着必须发送订单，下方计数展示了同样调仓的代价：3,522 次尝试再平衡中，有 2,911 次进入市场并产生 6,518 笔成交，每笔都支付佣金和滑点。两个模型都每天调仓，但只有一个模型为此付费，这就是该行所显示的成本。
#
# 最后一项差异容易被忽视，原因不同。账户只能用有限现金买入整数股，因此无法恰好达到目标权重；由此产生的残差也不会以零为中心，因为向下取整是唯一始终不会超出资金的方向。这会产生权重漂移，随后又由第一项所述的调仓成本来修正。
#
# 这五项差异在此共同作用，本 notebook 并未将它们拆开。
# `07_engine_divergence_anatomy` 会逐项改变并衡量每一项的影响。

# %%
# 使用 fillna(weights) 让初始配置计入换手率，与第 5 节中的 executed_turnover 计算方式一致。
_weight_change_dates = int((weights.diff().fillna(weights).abs().sum(axis=1) > 0).sum())
print(f"Sessions in the panel:                  {len(close_prices):,}")
print(f"Dates the weight matrix changes:        {_weight_change_dates:,}")
print(f"Rebalances the engine attempted:        {len(close_prices):,}")
print(f"Of those, ones that produced a trade:   {results_ml4t['num_rebalance_events']:,}")
print(f"Fills:                                  {results_ml4t['num_fills']:,}")
print(f"Turnover charged on the array side:     {executed_turnover.sum():.1f}x portfolio value")

# %% [markdown]
# <a id="9-which-one-to-reach-for"></a>
#
# ## 9. 该选择哪种实现方式
#
# | 如果想了解 | 建议从哪种方式开始 | 原因 |
# |------------|----------------|------|
# | 这条规则在参数网格上的表现如何？ | 数组运算 | 整段历史只需进行一次矩阵运算，运行一百组参数也很便宜 |
# | 这里是否存在任何信号？ | 数组运算 | 初步筛查不需要准确模拟成交，只需要正确排序 |
# | 这条规则实际能赚多少？ | 顺序引擎 | 成交、现金和股数决定了收益率序列与实际业绩记录的区别 |
# | 订单未成交或触发止损时会怎样？ | 顺序引擎 | 数组形式无法表达依赖账户自身状态的决策 |
# | 两种实现是否一致？ | 明确假设后两者均可 | 一致性取决于交易协议，而非库本身 |
#
# 顺序很重要：先决定交易协议，再选择最容易写清楚并检查该协议的实现方式。先选一个库，再根据它的行为反推协议，正是第 8 节中的假设会被无意引入的原因。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **同一策略的两次运行即使使用相同信号、资产集合和成本率，结果仍可能不同。**造成差异的是执行协议，而协议的每个部分都是一种选择：在哪根 K 线上下单、按什么价格成交、仓位是否为整数，以及现金是否构成约束。
# 2. **日收益率序列的相关性几乎不能用于检验实现是否一致。**每日收益中的微小持续差异会复利累积为巨大的财富差异，同时相关系数仍接近 1。应比较收益水平，并观察其随时间的变化。
# 3. **比较收益序列，而非报告。**Sharpe 和回撤依赖年化及无风险利率约定，不同库的约定可能不同，因此即使两种引擎使用相同收益序列，统计量也可能不同。应使用同一指标实现处理两种结果。
# 4. **两种风格都不是天然的参考实现。**数组形式不是引擎的近似版本，引擎也不自动代表正确实现。应信任能够编码你打算检验的交易协议的实现。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 两种运行都使用同一组固定的、人工挑选的十只现存基金，因此都存在选择偏差和幸存者偏差。
# - 此处测得的差异是四项因素共同作用的结果。本 notebook 不会将差异拆分归因于其中任何一项。
# - 顺序引擎的滑点按成交价格收取固定费率，不考虑订单大小或市场成交量。第 18 章会用考虑这些因素的成本模型替换它。
#
# **下一步**：`07_engine_divergence_anatomy` 会逐项改变执行假设，并衡量每项假设的影响。速度与保真度之间的权衡详见第 16.3 节。
