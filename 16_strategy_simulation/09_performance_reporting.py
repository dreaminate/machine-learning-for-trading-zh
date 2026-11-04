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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="reporting-a-backtest-so-somebody-else-can-audit-it"></a>
#
# # 报告一份回测结果，让他人能够审计
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 一次完成的回测会产生一大堆成交、持仓和权益值。报告则是少量数字，让没有运行过回测的人据此判断结果是否可信。本 notebook
# 为一个策略编制这份报告——策略规则和执行约定与 `04_single_asset_ml4t_backtest` 中的 RSI 策略完全相同——并说明报告各部分的用途。
#
# 报告有意将四类证据分开，因为它们回答的是不同问题；把它们混在一起，报告就可能美化策略表现：组合自身的轨迹、它与经历相同条件的基准之间的关系、资金实际处于风险中的时间比例，以及往返交易平仓后的表现。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 对同一策略分别运行含成本和不含成本的版本，并将两者的差异视为实施该策略的代价。
# - 让基准通过同一引擎，在相同日期交易同一标的，从而使比较只反映交易规则的差异。
# - 仅根据已平仓交易报告往返交易统计，并说明为何样本结束时的未平仓头寸计入权益曲线、却不能计入胜率。
# - 对佣金和滑点各计一次，并通过将交易盈亏与账户价值变动核对来证明这一点。
# - 计算这次回测达到盈亏平衡时的成本率，并说明该数字涵盖和不涵盖哪些内容。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第16章第16.5节（绩效指标与报告）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `04_single_asset_ml4t_backtest`，其中规定了本 notebook 所报告策略的规则、预热期和成交约定。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""根据遵循相同回测约定的 BTC 回测结果，生成可审计的绩效报告。"""

import itertools
import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.analytics import MAEMFEAnalyzer, TradeAnalyzer
from ml4t.backtest.config import ExecutionPrice, ShareType
from ml4t.diagnostic.integration import portfolio_analysis_from_result
from ml4t.diagnostic.visualization import add_annotation
from ml4t.diagnostic.visualization.portfolio import (
    plot_cumulative_returns,
    plot_drawdown_underwater,
    plot_monthly_returns_heatmap,
    plot_rolling_sharpe,
)

from data import load_crypto_perps
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会在此单元格后注入覆盖值
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 100_000
FEES = 0.001  # 每笔成交10个基点
SLIPPAGE = 0.0005  # 每笔成交5个基点
RSI_PERIOD = 14
RSI_LOWER = 30
RSI_UPPER = 70
POSITION_SIZE = 0.95
ROLLING_WINDOW_DAYS = 365
N_BARS = 0  # 0表示使用完整日期范围；正数表示仅保留最新的若干根柱

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **RSI 周期。** 指标用于计算平均涨幅和平均跌幅的天数。它同时决定预热期：经过这么多根柱之前不会产生信号，也不能进行交易。
#
# **入场和退出水平。** RSI 值跌破较低水平时买入，升破较高水平时卖出。两者之间的间隔能避免策略因每次小幅波动而反复切换。
#
# **头寸规模。** 多头头寸目标占用的权益比例。该值特意设为低于1：订单会在下一根柱的开盘价成交，而下单时无人知道该价格；若目标恰好为1，遇到向上跳空时就没有缓冲空间。
#
# **佣金和滑点。** 每笔成交都会产生这两项成本。佣金按名义金额收取；滑点是从做出决策到订单成交期间，价格朝不利于订单的方向移动所造成的成本。两者都在此设置，并在毛收益运行中同时关闭，因此实施成本体现为可观察到的差异，而不是未经验证的说法。
#
# **柱数上限。** 设为0时使用完整日期范围；设为正数时仅保留最新的若干根柱，可在不改代码的情况下缩小运行规模。

# %%
print(f"Signal:   {RSI_PERIOD}-day RSI, buy below {RSI_LOWER}, sell above {RSI_UPPER}")
print(f"Sizing:   target {POSITION_SIZE:.0%} of equity when long, fractional units")
print(f"Costs:    {FEES:.2%} commission and {SLIPPAGE:.2%} slippage per fill, net run only")
print(f"Capital:  {INITIAL_CASH:,} USDT")
print(f"Sample:   {START_DATE} to {END_DATE}, UTC days")

# %% [markdown]
# <a id="1-rebuild-the-exact-backtest-being-reported"></a>
#
# ## 1. 重建本报告所依据的同一回测
#
# 此处的策略与 `04_single_asset_ml4t_backtest` 完全相同。其 RSI 使用涨幅和跌幅的简单滚动均值，因此只有完整预热窗口结束后才会出现首个有效值。基于收盘价计算的信号会在 UTC 日期收盘后提交，并在下一个 UTC 日期的开盘时成交。

# %% [markdown]
# <a id="rsi-indicator"></a>
#
# ### RSI 指标


# %%
def compute_rsi(close: pl.Series, period: int = 14) -> pl.Series:
    """根据涨幅和跌幅的简单滚动均值计算 RSI。"""
    delta = close.diff()
    gain = delta.clip(lower_bound=0.0)
    loss = (-delta).clip(lower_bound=0.0)
    avg_gain = gain.rolling_mean(window_size=period, min_samples=period)
    avg_loss = loss.rolling_mean(window_size=period, min_samples=period)

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# %% [markdown]
# <a id="rsi-strategy"></a>
#
# ### RSI 策略
#
# 目标权重直接表达配置规则。使用小数单位可以避免按整数单位截断；对于 BTC 这类价格较高的资产，这种截断的影响尤其明显。


# %%
class RSIMeanReversionStrategy(Strategy):
    """仅做多的 RSI 阈值策略。"""

    def __init__(
        self,
        rsi_lower: float = 30,
        rsi_upper: float = 70,
        position_size: float = 0.95,
    ):
        self.rsi_lower = rsi_lower
        self.rsi_upper = rsi_upper
        self.position_size = position_size

    def on_data(self, timestamp, data, context, broker):
        """根据收盘价计算的 RSI 状态提交目标权重订单。"""
        rsi = context.get("rsi")
        if rsi is None or np.isnan(rsi):
            return

        asset = "BTCUSDT"
        if data.get(asset) is None:
            return

        position = broker.get_position(asset)
        is_in_position = position is not None and position.quantity > 0

        if not is_in_position and rsi < self.rsi_lower:
            broker.order_target_percent(asset, self.position_size)
        elif is_in_position and rsi > self.rsi_upper:
            broker.order_target_percent(asset, 0.0)


# %% [markdown]
# <a id="a-benchmark-that-faced-the-same-conditions"></a>
#
# ### 经历相同条件的基准
#
# 对于仅做多的单资产规则，买入并持有是合适的基准，但很容易在无意中让它占据优势。这里的基准通过同一引擎运行，使用相同的柱、目标敞口、下一开盘成交约定、小数单位、日历和成本。
#
# 基准也等待相同的预热期。RSI 指标有值之前，策略无法下单；若基准在第一根柱就买入，它便会在策略不允许交易的窗口内持有资产。本样本中该窗口行情上涨，因此基准会获得很大优势，看起来像是基准策略获胜。故两者都从信号可用时开始，唯一差别是交易规则。


# %%
class BuyAndHoldStrategy(Strategy):
    """在首根可交易柱买入，并持有至样本结束。"""

    def __init__(self, position_size: float = 0.95):
        self.position_size = position_size
        self.submitted = False

    def on_data(self, timestamp, data, context, broker):
        """在该策略也能够开始交易的首根柱入场。"""
        asset = "BTCUSDT"
        rsi = context.get("rsi")
        if rsi is None or np.isnan(rsi):
            return
        if not self.submitted and data.get(asset) is not None:
            broker.order_target_percent(asset, self.position_size)
            self.submitted = True


# %% [markdown]
# <a id="canonical-daily-bars-and-indicator-context"></a>
#
# ### 规范的日线柱和指标上下文
#
# BTC 永续合约数据以小时柱提供。将其聚合为 UTC 日线时保留规范的 `symbol` 和 `timestamp` 键，并在计算任何信号之前验证 OHLC 约定。

# %%
_crypto = load_crypto_perps(
    symbols=["BTCUSDT"],
    start_date=START_DATE,
    end_date=END_DATE,
)
prices_df = (
    _crypto.filter(
        (pl.col("symbol") == "BTCUSDT")
        & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
        & (pl.col("timestamp") < pl.lit(END_DATE).str.to_datetime().dt.replace_time_zone("UTC"))
    )
    .sort("timestamp")
    .with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    .sort(["symbol", "timestamp"])
)
if N_BARS > 0:
    prices_df = prices_df.tail(N_BARS)

price_columns = ["open", "high", "low", "close"]
assert prices_df.n_unique(["symbol", "timestamp"]) == len(prices_df)
assert prices_df["symbol"].unique().to_list() == ["BTCUSDT"]
assert prices_df.select(pl.col(price_columns).is_not_null().all()).row(0) == (True,) * 4
assert prices_df.select((pl.col(price_columns) > 0).all()).row(0) == (True,) * 4
assert prices_df.select((pl.col("high") >= pl.max_horizontal("open", "close", "low")).all()).item()
assert prices_df.select((pl.col("low") <= pl.min_horizontal("open", "close", "high")).all()).item()
assert len(prices_df) > RSI_PERIOD

print(f"Loaded {len(prices_df):,} unique BTC UTC-day bars")

# %%
rsi_values = compute_rsi(prices_df["close"], RSI_PERIOD)
context_df = prices_df.select("timestamp").with_columns(rsi_values.alias("rsi"))
rsi_valid = context_df["rsi"].drop_nulls().drop_nans()

assert len(rsi_valid) <= len(context_df) - RSI_PERIOD
assert rsi_valid.is_between(0, 100, closed="both").all()
print(f"RSI warmup leaves {len(rsi_valid):,} valid observations from {len(context_df):,} bars")

# %% [markdown]
# <a id="gross-net-and-benchmark-runs"></a>
#
# ### 毛收益、净收益和基准运行
#
# 策略的毛收益和净收益运行使用相同信号和时序。毛收益运行不计模型中的成本；净收益运行和基准则都计入成本。`ShareType.FRACTIONAL`、`calendar="crypto"` 和 `ExecutionMode.NEXT_BAR` 明确规定了单位规模、年化方式和成交约定。

# %%
config_gross = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    execution_price=ExecutionPrice.OPEN,
    commission_rate=0.0,
    slippage_rate=0.0,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)
config_net = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    execution_price=ExecutionPrice.OPEN,
    commission_rate=FEES,
    slippage_rate=SLIPPAGE,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)

# %%
strategy_parameters = {
    "rsi_lower": RSI_LOWER,
    "rsi_upper": RSI_UPPER,
    "position_size": POSITION_SIZE,
}
results_gross = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=RSIMeanReversionStrategy(**strategy_parameters),
    config=config_gross,
).run()
results_net = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=RSIMeanReversionStrategy(**strategy_parameters),
    config=config_net,
).run()
benchmark_results = Engine(
    feed=DataFeed(prices_df=prices_df, context_df=context_df),
    strategy=BuyAndHoldStrategy(position_size=POSITION_SIZE),
    config=config_net,
).run()

assert results_gross.equity is not None and results_gross.equity.periods_per_year == 365
assert results_net.equity is not None and results_net.equity.periods_per_year == 365
assert benchmark_results.equity is not None and benchmark_results.equity.periods_per_year == 365
assert all(fill.asset == "BTCUSDT" for fill in results_net.fills)
assert all(fill.price_source == "open" for fill in results_net.fills)
assert len(benchmark_results.fills) == 1
assert len(benchmark_results.trades) == 1
assert benchmark_results.trades[0].status == "open"

# %%
run_summary = pl.DataFrame(
    {
        "run": ["RSI gross", "RSI net", "Buy and hold net"],
        "final_value_usdt": [
            float(results_gross["final_value"]),
            float(results_net["final_value"]),
            float(benchmark_results["final_value"]),
        ],
        "total_return_pct": [
            float(results_gross["total_return_pct"]),
            float(results_net["total_return_pct"]),
            float(benchmark_results["total_return_pct"]),
        ],
        "fills": [
            len(results_gross.fills),
            len(results_net.fills),
            len(benchmark_results.fills),
        ],
    }
).with_columns(pl.col(["final_value_usdt", "total_return_pct"]).round(2))
display(run_summary)

# %% [markdown]
# <a id="2-line-the-three-return-series-up-by-date"></a>
#
# ## 2. 按日期对齐三组收益序列
#
# Alpha、beta 和信息比率都会接收两组收益数组，并假设一组中的第 $i$ 个元素与另一组中的第 $i$ 个元素描述同一天。该接口不会检查这一点。如果其中一组少一天，或早一天开始，那么所有相对基准的数值都会基于错位的序列计算，却不会触发任何错误。
#
# 因此，首先将三个结果转换为带键的日频数据框，再按日期进行一对一连接，并明确要求连接两侧各只有一行。之后才将数据转换为数组。连接后的断言用于检查日期对齐是否仍然成立。


# %%
def daily_return_frame(result, column_name: str) -> pl.DataFrame:
    """返回按日历日排序且日期唯一的收益数据框。"""
    frame = (
        result.to_daily_pnl(session_aligned=False)
        .select(pl.col("date"), pl.col("return_pct").alias(column_name))
        .sort("date")
    )
    assert frame.n_unique("date") == len(frame)
    return frame


# %%
daily_returns = (
    daily_return_frame(results_gross, "gross_return")
    .join(daily_return_frame(results_net, "net_return"), on="date", how="inner", validate="1:1")
    .join(
        daily_return_frame(benchmark_results, "benchmark_return"),
        on="date",
        how="inner",
        validate="1:1",
    )
)

assert len(daily_returns) == len(results_net.to_daily_pnl(session_aligned=False))
assert daily_returns.select(pl.all().is_not_null().all()).row(0) == (True,) * 4

analysis_gross = portfolio_analysis_from_result(results_gross, calendar="crypto")
analysis_net = portfolio_analysis_from_result(
    results_net,
    calendar="crypto",
    benchmark=daily_returns["benchmark_return"],
)
analysis_benchmark = portfolio_analysis_from_result(benchmark_results, calendar="crypto")

assert analysis_net.dates.to_list() == daily_returns["date"].to_list()
assert np.allclose(analysis_gross.returns, daily_returns["gross_return"], rtol=0, atol=1e-12)
assert np.allclose(analysis_net.returns, daily_returns["net_return"], rtol=0, atol=1e-12)
assert np.allclose(
    analysis_benchmark.returns,
    daily_returns["benchmark_return"],
    rtol=0,
    atol=1e-12,
)

elapsed_days = (daily_returns["date"].max() - daily_returns["date"].min()).days
elapsed_years = elapsed_days / 365.0
assert elapsed_years > 0
print(
    f"Aligned {len(daily_returns):,} crypto daily returns from "
    f"{daily_returns['date'].min()} to {daily_returns['date'].max()}"
)

# %% [markdown]
# 日收益和风险统计每年按365个观测值计算，遵循 `crypto` 日历约定。活动率使用首末带键观测之间实际经过的时间。将这两个量分开处理，可以避免用行数除以365所导致的一年误差。

# %% [markdown]
# <a id="3-what-the-portfolio-earned-and-how-it-compares"></a>
#
# ## 3. 组合取得了怎样的收益，以及如何进行比较

# %%
metrics_gross = analysis_gross.compute_summary_stats()
metrics_net = analysis_net.compute_summary_stats()
metrics_benchmark = analysis_benchmark.compute_summary_stats()
dd_result = analysis_net.compute_drawdown_analysis()
dist = analysis_net.compute_returns_distribution()

# %% [markdown]
# 第一张表呈现组合自身的表现：取得了多少收益、波动多大、最大跌幅有多深。第二张表呈现组合与基准之间的关系，其中每个数字都来自上面按日期对齐的收益向量，而非分别计算的两组汇总数据。
#
# 两张表都描述整个样本。这里没有留出数据，因此其中任何结果都不是对该规则未来表现的估计。

# %%
performance_table = pl.DataFrame(
    {
        "metric": [
            "Total return",
            "Annual return",
            "Annual volatility",
            "Sharpe ratio",
            "Sortino ratio",
            "Maximum drawdown",
            "Calmar ratio",
        ],
        "rsi_gross": [
            metrics_gross.total_return,
            metrics_gross.annual_return,
            metrics_gross.annual_volatility,
            metrics_gross.sharpe_ratio,
            metrics_gross.sortino_ratio,
            metrics_gross.max_drawdown,
            metrics_gross.calmar_ratio,
        ],
        "rsi_net": [
            metrics_net.total_return,
            metrics_net.annual_return,
            metrics_net.annual_volatility,
            metrics_net.sharpe_ratio,
            metrics_net.sortino_ratio,
            metrics_net.max_drawdown,
            metrics_net.calmar_ratio,
        ],
        "buy_hold_net": [
            metrics_benchmark.total_return,
            metrics_benchmark.annual_return,
            metrics_benchmark.annual_volatility,
            metrics_benchmark.sharpe_ratio,
            metrics_benchmark.sortino_ratio,
            metrics_benchmark.max_drawdown,
            metrics_benchmark.calmar_ratio,
        ],
    }
).with_columns(pl.col(["rsi_gross", "rsi_net", "buy_hold_net"]).round(4))

# %% [markdown]
# **匹配相同回测约定后的组合表现：**

# %%
display(performance_table)

# %%
benchmark_metrics = pl.DataFrame(
    {
        "metric": ["Annual alpha", "Beta", "Information ratio"],
        "rsi_net_vs_buy_hold": [
            metrics_net.alpha,
            metrics_net.beta,
            metrics_net.information_ratio,
        ],
    }
).with_columns(pl.col("rsi_net_vs_buy_hold").round(4))
display(benchmark_metrics)

# %%
print(f"RSI net total return:        {metrics_net.total_return:.2%}")
print(f"Buy-and-hold total return:   {metrics_benchmark.total_return:.2%}")
print(f"Beta of RSI net to benchmark: {metrics_net.beta:.2f}")

# %% [markdown]
# beta 低于1，是策略大部分时间不在市场中的表现：它无法参与自己没有持仓的行情。这说明的是敞口，而非策略能力。策略可以通过减少交易把 beta 降到任意水平；上表中的 alpha 才用于考察它选择的持仓时机是否恰当。

# %%
fig = plot_cumulative_returns(
    analysis_net,
    benchmark_label="Buy and hold",
    show_benchmark=True,
    log_scale=False,
)
fig.data[0].name = "RSI net"
fig.data[1].name = "Buy and hold"
fig.data[0].line.color = COLORS["blue"]
fig.data[1].line.color = COLORS["neutral"]
for trace in fig.data:
    add_annotation(
        fig,
        text=trace.name,
        x=trace.x[-1],
        y=trace.y[-1],
        xref="x",
        yref="y",
        xshift=8,
        xanchor="left",
        yanchor="middle",
        font={"color": trace.line.color, "size": 11},
    )
fig.update_layout(
    title=(
        "Cumulative return, RSI rule against buy-and-hold"
        f"<br><sup>Net cumulative return; both target {POSITION_SIZE:.0%} of equity and fill at "
        "the next open</sup>"
    ),
    yaxis_title="Cumulative return",
    height=500,
    margin={"r": 105},
)
_curves = {
    trace.name: [float(v) for v in trace.y if v is not None and np.isfinite(v)]
    for trace in fig.data
}
_curve_phrase = "; ".join(
    f"{name} runs from {min(vals):.0%} to {max(vals):.0%} and ends at {vals[-1]:.0%}"
    for name, vals in _curves.items()
    if vals
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of net cumulative return in percent for two rules run on the same bars "
        "with the same costs, each direct-labelled at the right rather than in a legend. Both "
        "share one linear axis, so the taller series sets the scale for both."
    ),
)

# %% [markdown]
# <a id="4-how-much-of-the-time-capital-was-at-risk"></a>
#
# ## 4. 资金有多少时间处于风险之中
#
# Sharpe 比率无法说明策略在样本期内实际持仓的时间比例。两个规则即使 Sharpe 相同，若一个每天持仓，另一个只持仓十分之一的时间，它们代表的情况也完全不同：第二个规则让资金闲置，而这些资金原本可以用于其他用途；按每单位*已投入*资金计算，它的收益要高得多。
#
# 总敞口是各头寸的绝对值之和；净敞口则带有方向符号。对仅做多的规则而言，两者相同，但应当检查而不是想当然——下面的断言将“该策略从不做空”这一说法变成了运行结果所证实的事实。

# %%
exposure_df = (
    results_net.to_portfolio_state_dataframe()
    .with_columns(
        gross_exposure_pct=pl.col("gross_exposure") / pl.col("equity"),
        net_exposure_pct=pl.col("net_exposure") / pl.col("equity"),
    )
    .sort("timestamp")
)
assert len(exposure_df) == len(prices_df)
assert exposure_df.select(pl.col("equity").is_finite().all()).item()
assert np.allclose(
    exposure_df["gross_exposure_pct"],
    exposure_df["net_exposure_pct"],
    rtol=0,
    atol=1e-12,
)

exposure_summary = pl.DataFrame(
    {
        "metric": [
            "Mean gross exposure",
            "Mean net exposure",
            "Maximum gross exposure",
            "Time invested",
        ],
        "value": [
            exposure_df["gross_exposure_pct"].mean(),
            exposure_df["net_exposure_pct"].mean(),
            exposure_df["gross_exposure_pct"].max(),
            (exposure_df["gross_exposure_pct"] > 1e-12).mean(),
        ],
    }
).with_columns(pl.col("value").round(4))
display(exposure_summary)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=exposure_df["timestamp"].to_list(),
        y=exposure_df["gross_exposure_pct"].to_list(),
        name="Gross exposure",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=exposure_df["timestamp"].to_list(),
        y=exposure_df["net_exposure_pct"].to_list(),
        name="Net exposure",
        line=dict(color=COLORS["amber"], width=1, dash="dot"),
    )
)
fig.update_layout(
    title=(
        "Gross and net exposure over the sample"
        "<br><sup>Position value divided by contemporaneous equity; net backtest</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Share of equity at risk",
    yaxis_tickformat=".0%",
    height=420,
    hovermode="x unified",
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of gross exposure in solid navy and net exposure in dotted amber, each as "
        "position value divided by contemporaneous equity, against date. Both are marked "
        "daily, so a position's exposure drifts between fills as prices move rather than "
        "holding at the level it was opened at. Gross counts position value regardless of "
        "direction and net counts it signed, so the two coincide only for a book that is "
        "entirely on one side and long; this strategy is long-only."
    ),
)

# %% [markdown]
# <a id="5-what-the-completed-round-trips-looked-like"></a>
#
# ## 5. 已完成的往返交易表现如何
#
# 回测结束时若仍持有头寸，就会留下尚未了结的交易。权益曲线必须计入它，因为这笔资金确实处于风险之中，并按最后一个价格估值。但胜率、盈亏比和平均持有期不能计入它，因为这些指标只有在交易平仓后才有定义。若把当前盈利的未平仓头寸算进去，而提前一周结束的报告却会将其排除，这就是不必编造数字也能美化策略表现的简单做法。
#
# 因此，下面的所有统计数据都只来自 `status="closed"` 的交易；断言会检查筛选出的交易数是否与引擎记录相符，而不是仅仅相信筛选条件正确。

# %%
closed_trades = [trade for trade in results_net.trades if trade.status == "closed"]
open_trades = [trade for trade in results_net.trades if trade.status == "open"]
assert len(closed_trades) == int(results_net["num_trades"])
assert len(open_trades) <= 1

trades_df = results_net.to_trades_dataframe().filter(pl.col("status") == "closed")
assert len(trades_df) == len(closed_trades)
assert len(trades_df) > 0
assert trades_df["direction"].unique().to_list() == ["long"]

analyzer = TradeAnalyzer(closed_trades)
mfe_analyzer = MAEMFEAnalyzer(closed_trades)
trade_summary = pl.DataFrame(
    {
        "metric": [
            "Closed round trips",
            "Win rate",
            "Profit factor",
            "Payoff ratio",
            "Average net trade",
            "Average bars held",
            "MFE/MAE edge ratio",
            "Trade efficiency",
            "Mean MFE",
            "Mean MAE",
        ],
        "value": [
            float(analyzer.num_trades),
            analyzer.win_rate,
            analyzer.profit_factor,
            analyzer.payoff_ratio,
            analyzer.avg_trade,
            analyzer.avg_bars_held,
            mfe_analyzer.edge_ratio,
            mfe_analyzer.efficiency,
            mfe_analyzer.mfe_mean,
            mfe_analyzer.mae_mean,
        ],
    }
).with_columns(pl.col("value").round(4))
display(trade_summary)

# %% [markdown]
# MFE 和 MAE 汇总的是已经发生的价格路径，用于描述每笔已完成交易经历了多大的有利和不利波动。若没有单独的验证设计，它们就不能用于选择或验证止损和止盈水平。

# %%
trade_log = trades_df.select(
    "symbol",
    "entry_time",
    "exit_time",
    "direction",
    "pnl",
    "net_return",
    "mfe",
    "mae",
    "exit_reason",
    "bars_held",
)
display(trade_log)

# %%
exit_reasons = (
    trades_df.group_by("exit_reason")
    .agg(
        closed_trades=pl.len(),
        mean_net_pnl=pl.col("pnl").mean(),
        total_net_pnl=pl.col("pnl").sum(),
        win_rate=(pl.col("pnl") > 0).mean(),
    )
    .sort("closed_trades", descending=True)
)
display(exit_reasons)

# %% [markdown]
# <a id="6-charge-every-cost-exactly-once"></a>
#
# ## 6. 每项成本都只计一次
#
# 滑点已经体现在成交价中：引擎记录的价格就是订单实际成交价，它恰好比原本希望达到的价格差一个滑点。因此，先用成交价计算盈亏、再扣除记录的滑点，就会把滑点重复计算，使策略看起来比引擎实际计算的结果更差。要还原参考价格下的盈亏，应先从含滑点的价格中去掉入场和退出滑点，再将滑点金额和佣金各扣除一次：
#
# $$
# \text{net P\&L}
# = \text{reference-price P\&L}
# - \text{slippage cost}
# - \text{commission}.
# $$

# %%
all_trades_df = results_net.to_trades_dataframe()
assert all_trades_df["direction"].unique().to_list() == ["long"]

reconciled_trades = (
    all_trades_df.with_columns(
        entry_reference_price=pl.col("entry_price") - pl.col("entry_slippage"),
        exit_reference_price=pl.col("exit_price") + pl.col("exit_slippage"),
    )
    .with_columns(
        reference_gross_pnl=(pl.col("exit_reference_price") - pl.col("entry_reference_price"))
        * pl.col("quantity")
        * pl.col("multiplier"),
        slippage_cost=(pl.col("entry_slippage") + pl.col("exit_slippage"))
        * pl.col("quantity").abs()
        * pl.col("multiplier"),
    )
    .with_columns(
        execution_cost=pl.col("fees") + pl.col("slippage_cost"),
        reconciled_net_pnl=pl.col("reference_gross_pnl") - pl.col("slippage_cost") - pl.col("fees"),
    )
)
assert np.allclose(reconciled_trades["reconciled_net_pnl"], reconciled_trades["pnl"], atol=1e-8)

cost_reconciliation = reconciled_trades.select(
    pl.col("reference_gross_pnl").sum().alias("reference_price_pnl"),
    pl.col("slippage_cost").sum().alias("slippage_cost"),
    pl.col("fees").sum().alias("commission"),
    pl.col("pnl").sum().alias("net_realized_and_marked_pnl"),
)
assert np.isclose(
    cost_reconciliation["reference_price_pnl"].item()
    - cost_reconciliation["slippage_cost"].item()
    - cost_reconciliation["commission"].item(),
    cost_reconciliation["net_realized_and_marked_pnl"].item(),
    atol=1e-8,
)
assert np.isclose(
    cost_reconciliation["net_realized_and_marked_pnl"].item(),
    float(results_net["final_value"]) - INITIAL_CASH,
    atol=1e-8,
)
display(cost_reconciliation)

# %% [markdown]
# <a id="one-way-turnover-and-break-even-cost"></a>
#
# ### 单边换手率与盈亏平衡成本
#
# 换手率使用每笔成交，包括样本结束时未平仓头寸的入场成交。执行基准价格根据含滑点的成交价和买卖方向直接还原。不使用成交记录报价上下文中的 `reference_price`，因为它可能代表另一种价格来源。盈亏平衡成本率按固定的已观测路径，以单边执行基准名义金额为分母计算：
#
# $$
# c_{\text{break-even}}
# = \frac{\text{reference-price gross P\&L}}{\text{total one-way reference notional}}.
# $$
#
# 该比率对已观测数量而言是精确的，但假定交易路径固定。它不会对市场冲击建模，也不允许不同的成本率改变后续目标数量或信号。

# %%
fills_df = (
    results_net.to_fills_dataframe()
    .with_columns(
        execution_base_price=pl.when(pl.col("side") == "buy")
        .then(pl.col("price") - pl.col("slippage"))
        .otherwise(pl.col("price") + pl.col("slippage")),
    )
    .with_columns(
        reference_notional=pl.col("quantity").abs() * pl.col("execution_base_price"),
        slippage_cost=pl.col("quantity").abs() * pl.col("slippage").abs(),
    )
    .with_columns(fill_cost=pl.col("commission") + pl.col("slippage_cost"))
)

# %% [markdown]
# 先汇总成交名义金额和成本，再根据实际观测到的日历跨度对交易活动进行年化。

# %%
total_reference_notional = float(fills_df["reference_notional"].sum())
total_fill_cost = float(fills_df["fill_cost"].sum())
average_equity = float(results_net.to_portfolio_state_dataframe()["equity"].mean())
annual_turnover = (total_reference_notional / average_equity) / elapsed_years
observed_cost_bps = total_fill_cost / total_reference_notional * 10_000
reference_price_pnl = float(cost_reconciliation["reference_price_pnl"].item())
assert np.isclose(
    total_fill_cost,
    cost_reconciliation["slippage_cost"].item() + cost_reconciliation["commission"].item(),
    atol=1e-8,
)

if total_reference_notional > 0 and reference_price_pnl > 0:
    breakeven_bps = reference_price_pnl / total_reference_notional * 10_000
    cost_margin_bps = breakeven_bps - observed_cost_bps
else:
    breakeven_bps = np.nan
    cost_margin_bps = np.nan

turnover_table = pl.DataFrame(
    {
        "metric": [
            "Elapsed years",
            "Annual one-way turnover",
            "Observed cost per one-way notional (bps)",
            "Fixed-path break-even cost per one-way notional (bps)",
            "Cost margin (bps)",
        ],
        "value": [
            elapsed_years,
            annual_turnover,
            observed_cost_bps,
            breakeven_bps,
            cost_margin_bps,
        ],
    }
).with_columns(pl.col("value").round(2))
display(turnover_table)

# %%
if np.isfinite(breakeven_bps):
    print(f"Cost actually paid, per one-way notional:  {observed_cost_bps:.1f} bps")
    print(f"Cost at which this path breaks even:       {breakeven_bps:.1f} bps")
    print(f"Margin:                                    {cost_margin_bps:.1f} bps")
else:
    print("Break-even cost is undefined: gross P&L or traded notional is not positive.")

# %% [markdown]
# **这次运行不存在成本余量。** 毛盈亏并非正值，所以不存在一个能让这条路径达到盈亏平衡的成本水平：即使成本为零，它也没有盈利；因此表中两项都显示为 NaN。下面并非对本次运行数字的解读，而是在该余量存在时它代表什么。保留这段说明，是因为在下一次运行产生该数值之前，理解其含义很有价值。
#
# 当毛盈亏为正时，该余量回答“执行成本还能增加多少，策略才会开始亏钱”，并可在实际交易前与经纪商的收费表进行比较。
#
# 即使如此，该余量仍受“交易路径固定”这一假设限制。每笔交易成本更高时，策略的交易行为也会不同：有些入场将无法覆盖自身成本，持仓时间会延长，成交顺序也会与当前路径不同。因此，该余量只是成本承受能力的上限，并非更高成本下策略行为的预测。它也不包含市场冲击——此处滑点采用固定费率，不会随订单规模增加；第18章将替换这一设定。

# %% [markdown]
# <a id="7-four-views-of-the-same-return-series"></a>
#
# ## 7. 同一收益序列的四种视角
#
# 从四个角度观察同一净收益序列，分别回答汇总表无法回答的问题：组合低于前期峰值持续了多久，而不只是跌了多深；风险调整后收益来自整个样本期，还是其中某一段；哪些月份贡献了结果；以及对于大部分时间空仓的规则，日收益分布呈现怎样的形态。

# %%
fig = plot_drawdown_underwater(analysis=analysis_net)
fig.data[0].line.color = COLORS["negative"]
fig.data[0].fillcolor = COLORS["negative"]
fig.data[0].opacity = 0.3
fig.data[1].marker.color = COLORS["negative"]
fig.update_layout(
    title=(
        "Drawdown from the high-water mark"
        "<br><sup>Net peak-to-trough return; zero is the high-water mark</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Drawdown",
    height=360,
)
show_plotly_with_alt(
    fig,
    (
        "Filled drawdown chart from the high-water mark, zero at the top and losses below, "
        "against date. Each point is the distance from the highest portfolio value reached up "
        "to that date, so the series is flat wherever the rule holds no position and nothing "
        "is at risk."
    ),
)

# %% [markdown]
# 该库为两条参考线标注了数值和形容词。把形容词打印在坐标轴上，等于对本 notebook 尚未完成评估的策略作出判断，读者也无法对此提出异议；因此下面的图保留数值，去掉形容词。

# %%
rolling = analysis_net.compute_rolling_metrics(windows=[ROLLING_WINDOW_DAYS], metrics=["sharpe"])
fig = plot_rolling_sharpe(rolling_result=rolling)
fig.data[0].line.color = COLORS["blue"]
for shape in fig.layout.shapes:
    shape.line.color = COLORS["neutral"]
for annotation in fig.layout.annotations:
    annotation.font.color = COLORS["neutral"]
# 从标签而非图形中读取数值：有三条线、两个标注。
for annotation in fig.layout.annotations:
    level = re.search(r"\(([\d.]+)\)", annotation.text or "")
    if level:
        annotation.text = f"Sharpe {level.group(1)}"
fig.update_layout(
    title=(
        "Rolling Sharpe ratio over the sample"
        f"<br><sup>{ROLLING_WINDOW_DAYS}-day rolling Sharpe, annualized on a 365-day year</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Rolling Sharpe ratio",
    height=420,
)
_roll = [float(v) for v in fig.data[0].y if v is not None and np.isfinite(v)]
_roll_signs = [v > 0 for v in _roll if v != 0]
_crossings = sum(1 for a, b in itertools.pairwise(_roll_signs) if a != b)
show_plotly_with_alt(
    fig,
    (
        f"Line chart of the {ROLLING_WINDOW_DAYS}-day rolling Sharpe ratio against date, with "
        "dashed horizontal reference lines at the library's two conventional levels. The "
        "series starts one window into the sample, because that is the first date a full "
        "window exists. Each point is computed from that window alone, so the line says what "
        "the same rule would have looked like to someone measuring over a window ending "
        "there."
    ),
)

# %%
fig = plot_monthly_returns_heatmap(analysis_net)
fig.data[0].colorscale = ml4t_diverging()
fig.update_layout(
    title=(
        "Return by calendar month and year"
        "<br><sup>Net calendar-month return; annual column compounds monthly observations</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Year",
)
_month_columns = [i for i, label in enumerate(fig.data[0].x) if label != "Annual"]
_months = [
    float(row[i])
    for row in fig.data[0].z
    for i in _month_columns
    if row[i] is not None and np.isfinite(row[i])
]
_zero_months = sum(1 for v in _months if v == 0)
show_plotly_with_alt(
    fig,
    (
        "Heatmap of net return by calendar month and year, one row per year and one column "
        "per month, with a compounded annual column at the right, on a diverging scale where "
        "positive is green and negative red and each cell is labelled. The annual column "
        "compounds its row: one plus each monthly return multiplied together, minus one. That "
        "is a different quantity from the cells beside it, which is why it sits apart."
    ),
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=daily_returns["net_return"].to_list(),
        nbinsx=60,
        name="Daily returns",
        marker_color=COLORS["blue"],
        opacity=0.85,
        hovertemplate="Return: %{x:.2%}<br>Count: %{y}<extra></extra>",
    )
)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_width=1)
fig.add_vline(
    x=dist.var_95,
    line_color=COLORS["negative"],
    line_dash="dot",
    annotation_text=f"VaR 95%: {dist.var_95:.2%}",
    annotation_position="top left",
)
fig.update_layout(
    title=(
        "Distribution of daily returns"
        "<br><sup>Net calendar-day returns; vertical line marks the empirical 95% VaR</sup>"
    ),
    xaxis_title="Daily return",
    yaxis_title="Number of days",
    xaxis_tickformat=".1%",
    bargap=0.04,
    height=420,
)
_daily = daily_returns["net_return"].to_list()
_flat_days = sum(1 for r in _daily if r == 0)
show_plotly_with_alt(
    fig,
    (
        "Histogram of daily net returns with a dotted red vertical line at the empirical "
        "95 percent value at risk and a thin line at zero. The rule is out of the market on "
        "many sessions, so a zero return is a distinct outcome rather than a small one, and "
        "it collects in the bar at zero rather than spreading across neighbouring bins."
    ),
)

# %% [markdown]
# <a id="8-the-report-itself"></a>
#
# ## 8. 报告本身
#
# 简明报告将组合表现、基准关系、实施成本和交易行为分别呈现。报告中的精确数值由刚刚计算出的对象生成，而不是复制到 Markdown 中。

# %%
report = {
    "Annual return (gross)": f"{metrics_gross.annual_return:.2%}",
    "Annual return (net)": f"{metrics_net.annual_return:.2%}",
    "Annual volatility (net)": f"{metrics_net.annual_volatility:.2%}",
    "Sharpe ratio (net)": f"{metrics_net.sharpe_ratio:.2f}",
    "Sortino ratio (net)": f"{metrics_net.sortino_ratio:.2f}",
    "Maximum drawdown": f"{metrics_net.max_drawdown:.2%}",
    "Maximum drawdown duration": f"{dd_result.max_duration_days} days",
    "Beta vs buy-and-hold": f"{metrics_net.beta:.2f}",
    "Closed round trips": str(analyzer.num_trades),
    "Open trades at sample end": str(len(open_trades)),
    "Win rate": f"{analyzer.win_rate:.1%}",
    "Annual one-way turnover": f"{annual_turnover:.1%}",
    "Mean gross exposure": f"{exposure_df['gross_exposure_pct'].mean():.1%}",
    "Observed one-way cost": f"{observed_cost_bps:.1f} bps",
}
report_df = pl.DataFrame({"metric": list(report), "value": list(report.values())})
display(report_df)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **基准必须面对相同约束，包括那些容易被忽略的约束。** 有预热期的策略在预热期内不能交易。如果买入并持有基准能在这期间交易，它衡量的就不是交易规则，而是预热期的影响；在趋势明显的样本中，这种差异会超过报告试图展示的大多数影响。
# 2. **比较之前先连接。** 相对基准的统计量接收两个数组，并假设两者已经对齐。按日期一对一连接两组收益序列，并在转换为数组前断言连接结果符合预期，才能确保 alpha 和 beta 确实具有其名称所指的含义。
# 3. **权益和往返交易回答的是不同问题。** 样本结束时的未平仓头寸确实使资金处于风险之中，因此权益曲线必须将其计入；但该笔交易尚未了结，不能计入胜率。若从同一组交易中计算两者，尚未了结的亏损就可能悄悄从报告中消失。
# 4. **每项成本只计一次，并证明这一点。** 成交价已经包含滑点，因此再把记录的滑点加到根据这些价格计算的盈亏中，就会重复计算。这里的核对过程还原参考价格下的盈亏，只扣除一次佣金和滑点，并断言所得结果等于账户价值的变动。真正的检查是这条断言，而不是文字说明。
# 5. **决定是否交易时，盈亏平衡成本率比 Sharpe 比率更有用。** 它把整次回测转化成一个数字，读者可以将其与经纪商的实际收费表进行比较。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 一个资产、一条规则、一个样本，没有留出数据。每个数字都描述其计算所用的期间，没有一个用于估计该规则未来的表现。
# - 入场和退出水平采用 RSI 的常用默认值，并非根据这份数据选择。这样可以避免样本偏差，但也意味着这里没有证据表明这些水平足够好。
# - 滑点是每笔成交的固定费率，不会随订单规模增加，也不取决于市场成交量，因此这些成本数字低估了大额账户实际承担的成本。
# - 盈亏平衡余量假定已观测到的交易路径固定。成本提高后，实际发生的交易会改变，因此该余量限定的是成本承受范围，而不是预测策略行为。
#
# **下一步：** `10_regime_backtest_analysis` 会按市场状态拆分这份报告，并考察各状态下哪些数字仍然成立。第16.5节介绍指标的解释方式和从业者使用的阈值。
