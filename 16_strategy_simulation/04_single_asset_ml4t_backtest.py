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
# <a id="single-asset-backtest-with-ml4t-backtest"></a>
#
# # 使用 ml4t-backtest 进行单资产回测
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍事件驱动回测引擎 **ml4t-backtest**。我们将 notebook 03（VectorBT）中的 RSI 均值回归规则实现为一系列决策、待处理订单、成交和投资组合状态更新。
#
# <a id="when-to-use-ml4t-backtest-vs-vectorbt"></a>
#
# ## 何时使用 ml4t-backtest，何时使用 VectorBT
#
# | 维度 | ml4t-backtest | VectorBT |
# |------|---------------|----------|
# | **自然的表示方式** | 顺序决策和状态转换 | 带时间戳的数组和投资组合信号 |
# | **状态呈现方式** | 明确表示订单、成交、现金和持仓 | 通过向量化投资组合规则表达状态 |
# | **研究优势** | 处理依赖路径的策略逻辑 | 快速进行参数和信号分析 |
# | **可信度条件** | 引擎设置与交易协议一致 | 数组语义与交易协议一致 |
#
# 默认情况下，这两种表示方式都不一定真实。可信度来自对信息时点、成交、仓位规模、成本和核算假设的明确说明与检验。
#
# **学习目标**：
# 1. 使用 `on_data` 回调实现生产风格的 `Strategy` 类。
# 2. 运行事件驱动回测，在下一交易日开盘执行并明确计入成本。
# 3. 对账成交、已平仓交易 P&L 和交易协议匹配的基准。
#
# **教材参考**：第 16 章第 16.3–16.5 节（模拟流程与报告）。
#
# **预备条件**：先完成 [`03_single_asset_vectorbt`](03_single_asset_vectorbt.ipynb)。
#
# <a id="key-concepts-introduced"></a>
#
# ## 本节引入的关键概念
#
# 1. **Strategy 类**：通过 `on_data()` 方法封装交易逻辑。
# 2. **DataFeed**：组合 OHLCV 价格和上下文数据（指标）。
# 3. **Engine**：协调回测执行，并应用佣金和滑点。
# 4. **Broker**：管理订单、持仓和投资组合状态。
# 5. **ExecutionMode**：控制订单成交时点（同一根 K 线或下一根 K 线）。
#
# <a id="strategy-rsi-mean-reversion-on-btc"></a>
#
# ## 策略：BTC 上的 RSI 均值回归
#
# - **做多入场**：RSI < 30（超卖）。
# - **出场**：RSI > 70（超买）。
# - **仓位规模**：每笔交易使用 95% 资金。
# - **交易成本**：10 bps 佣金 + 5 bps 滑点。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""对单资产进行事件驱动回测，并明确处理时序、仓位规模和成本核算。"""

from datetime import datetime

import numpy as np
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
from ml4t.backtest.analytics import MAEMFEAnalyzer, TradeAnalyzer
from ml4t.backtest.config import ShareType
from ml4t.backtest.sessions import SessionConfig, compute_session_pnl
from plotly.subplots import make_subplots

from data import load_crypto_perps
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产默认值；CI 会由 Papermill 注入覆盖参数。
START_DATE = "2020-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 100_000
FEES = 0.001  # 每笔交易收取 10 bps 费用。
SLIPPAGE = 0.0005  # 5 bps 滑点。
RSI_PERIOD = 14
RSI_LOWER = 30  # 超卖阈值。
RSI_UPPER = 70  # 超买阈值。
POSITION_SIZE = 0.95  # 每笔交易使用 95% 资金。

# %%
display(
    Markdown(
        f"The rule uses a **{RSI_PERIOD}-day RSI**, enters below **{RSI_LOWER}**, "
        f"exits above **{RSI_UPPER}**, and targets **{POSITION_SIZE:.0%}** exposure. "
        f"Each fill pays a **{FEES:.2%} fee** plus **{SLIPPAGE:.2%} slippage**."
    )
)

# %% [markdown]
# <a id="1-data-acquisition"></a>
#
# ## 1. 获取数据
#
# 加载 BTC/USDT 永续合约数据，将每个 UTC 日内的三根 8 小时 K 线聚合起来，并保留规范的 `symbol` 和 `timestamp` 键。对于连续交易的市场，按 UTC 日聚合是一种日历约定，并非交易所交易时段的收盘定义。

# %%
_crypto = load_crypto_perps(
    symbols=["BTCUSDT"],
    start_date=START_DATE,
    end_date=END_DATE,
)
btc_df = (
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

prices_df = btc_df

# %% [markdown]
# 聚合后必须保持规范键唯一。OHLC 值必须为正且内部一致，以免格式错误的输入影响指标和 Broker。

# %%
assert prices_df.n_unique(["symbol", "timestamp"]) == len(prices_df)
assert prices_df["symbol"].unique().to_list() == ["BTCUSDT"]
price_columns = ["open", "high", "low", "close"]
assert prices_df.select(pl.col(price_columns).is_not_null().all()).row(0) == (True,) * 4
assert prices_df.select((pl.col(price_columns) > 0).all()).row(0) == (True,) * 4
assert prices_df.select((pl.col("high") >= pl.max_horizontal("open", "close", "low")).all()).item()
assert prices_df.select((pl.col("low") <= pl.min_horizontal("open", "close", "high")).all()).item()
assert len(prices_df) > RSI_PERIOD

print(f"Loaded {len(prices_df):,} daily bars from local crypto dataset")
print(f"Date range: {prices_df['timestamp'].min()} to {prices_df['timestamp'].max()}")

# %% [markdown]
# <a id="2-rsi-indicator-calculation"></a>
#
# ## 2. 计算 RSI 指标
#
# 计算与 VectorBT 默认指标相同的滚动平均涨跌幅 RSI。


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


# 计算 RSI 并添加到上下文数据中。
rsi_values = compute_rsi(prices_df["close"], RSI_PERIOD)

# 创建包含 RSI 的上下文 DataFrame。
context_df = prices_df.select(["timestamp"]).with_columns(rsi_values.alias("rsi"))

rsi_valid = context_df["rsi"].drop_nulls().drop_nans()
assert len(rsi_valid) <= len(context_df) - RSI_PERIOD
assert rsi_valid.is_between(0, 100, closed="both").all()
print(f"RSI Statistics ({len(rsi_valid)}/{len(context_df)} valid):")
print(f"  Mean: {rsi_valid.mean():.1f}")
print(f"  Std:  {rsi_valid.std():.1f}")
print(f"  Min:  {rsi_valid.min():.1f}")
print(f"  Max:  {rsi_valid.max():.1f}")

# %%
# 可视化价格和 RSI。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.7, 0.3],
    subplot_titles=["BTC/USDT Price", "RSI (14)"],
)

fig.add_trace(
    go.Scatter(
        x=prices_df["timestamp"].to_list(),
        y=prices_df["close"].to_list(),
        name="BTC",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=context_df["timestamp"].to_list(),
        y=context_df["rsi"].to_list(),
        name="RSI",
        line=dict(color=COLORS["amber"]),
    ),
    row=2,
    col=1,
)

# 添加 RSI 阈值线。
fig.add_hline(y=RSI_LOWER, line_dash="dash", line_color=COLORS["positive"], row=2, col=1)
# 将返回值赋给变量，而不是单独调用：add_hline 会返回图形对象；若将裸调用作为单元最后一条语句，Jupyter 会把它渲染为额外输出，且没有替代文本。
_ = fig.add_hline(y=RSI_UPPER, line_dash="dash", line_color=COLORS["negative"], row=2, col=1)

# %%
# 设置布局并显示。
fig.update_layout(
    height=600,
    title=(
        "BTC/USDT close and its RSI, with the entry and exit thresholds marked"
        "<br><sup>14-day simple rolling gain/loss means; UTC daily bars</sup>"
    ),
    showlegend=True,
    xaxis2_title="Date",
    yaxis_title="Price (USDT)",
    yaxis2_title="RSI",
)
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels on a shared date axis. The upper panel is the BTC/USDT close in "
        f"USDT. The lower panel is the {RSI_PERIOD}-period RSI computed from those closes, in "
        "amber, with dashed horizontal lines at the entry and exit thresholds. Same "
        "construction as the vectorized notebook's first figure, drawn here so the two "
        "engines can be compared on an identical starting point."
    ),
)

# %% [markdown]
# <a id="3-define-strategy-class"></a>
#
# ## 3. 定义策略类
#
# `Strategy` 类是 ml4t-backtest 的核心。你需要继承该类并实现 `on_data()` 方法；回测期间每根 K 线都会调用该方法。
#
# <a id="two-conventions-the-subclass-has-to-follow"></a>
#
# ### 子类必须遵循的五项约定
#
# 1. **将参数作为构造函数参数传入。**构造策略时传入阈值和回看窗口，同一个类无需修改代码即可在其他设置下运行。直接写在 `on_data()` 中的值只能通过编辑代码来改变。
#
# 2. **使用 `broker.get_position()` 检查持仓**：没有持仓时返回 `None`，否则返回包含 `quantity`、`entry_price`、`unrealized_pnl` 的 `Position` 对象。
#
# 3. **通过 `context.get()` 访问上下文数据**：预先计算并通过 `context_df` 传入的指标可在此处读取。始终检查 `None`/`NaN`。
#
# 4. **明确表达仓位规模**：`broker.order_target_percent()` 根据目标投资组合权重，以及信号 K 线上可用的信息生成订单。
#
# 5. **妥善处理数据可用性**：较早的 K 线可能缺少指标所需的历史数据，交易前应进行检查。
#
# <a id="rsi-mean-reversion-logic"></a>
#
# ### RSI 均值回归逻辑
#
# - **做多入场**：RSI < 30（超卖，预期均值回归反弹）。
# - **多头出场**：RSI > 70（超买，止盈）。


# %%
class RSIMeanReversionStrategy(Strategy):
    """仅做多的 RSI 阈值策略。"""

    def __init__(
        self,
        rsi_lower: float = 30,
        rsi_upper: float = 70,
        position_size: float = 0.95,
    ):
        """保存入场、出场和目标权重参数。"""
        self.rsi_lower = rsi_lower
        self.rsi_upper = rsi_upper
        self.position_size = position_size

    def on_data(self, timestamp, data, context, broker):
        """根据收盘时的 RSI 状态提交目标权重订单。"""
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
# <a id="4-run-backtest"></a>
#
# ## 4. 运行回测
#
# 运行回测需要三个组件：
#
# 1. **DataFeed**：逐根 K 线提供 OHLCV 数据和上下文（指标）。
# 2. **Strategy**：上方实现的交易逻辑。
# 3. **Engine**：协调执行、应用成本并跟踪投资组合。
#
# <a id="execution-mode"></a>
#
# ### 执行模式
#
# `execution_mode` 参数控制订单的成交时点：
#
# - `SAME_BAR`：订单可以在信号 K 线上成交，因此需要有效的 K 线内时序假设。
# - `NEXT_BAR`：决策后提交的订单在下一根 K 线的开盘价成交。
#
# 对于这个根据日收盘数据生成的信号，`NEXT_BAR` 确立了有效的事件顺序：UTC 收盘后观测 RSI、提交订单，再于下一个 UTC 日开盘时成交。其他策略应根据自身延迟作出选择，而不是套用一种通用模式。

# %% [markdown]
# `DataFeed` 将 OHLCV 价格与策略读取指标的上下文数据框组合起来。价格数据框必须包含 `timestamp`、`symbol`、`open`、`high`、`low`、`close` 和 `volume`；上下文数据框是可选的，其中的列会以上下文字典形式传给策略，且其 `timestamp` 列必须与价格数据框对齐。

# %%
feed = DataFeed(
    prices_df=prices_df,
    context_df=context_df,
)

strategy = RSIMeanReversionStrategy(
    rsi_lower=RSI_LOWER,
    rsi_upper=RSI_UPPER,
    position_size=POSITION_SIZE,
)

config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    commission_rate=FEES,
    slippage_rate=SLIPPAGE,
    share_type=ShareType.FRACTIONAL,
    calendar="crypto",
)

engine = Engine(feed=feed, strategy=strategy, config=config)

# %%
print("Running backtest...")
results = engine.run()
assert results.equity is not None
assert results.equity.periods_per_year == 365
assert all(fill.asset == "BTCUSDT" for fill in results.fills)

closed_trades = [trade for trade in results.trades if trade.status == "closed"]
open_trades = [trade for trade in results.trades if trade.status == "open"]
assert len(closed_trades) == int(results["num_trades"])
assert len(open_trades) <= 1

# %% [markdown]
# **投资组合表现摘要**（使用 ml4t-backtest 实现 RSI 均值回归）：

# %%
pl.DataFrame(
    {
        "metric": [
            "Final value ($)",
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Closed round trips",
            "Win rate (%)",
        ],
        "value": [
            float(results["final_value"]),
            float(results["total_return_pct"]),
            float(results["sharpe"]),
            float(results["max_drawdown_pct"]),
            float(results["num_trades"]),
            float(results.get("win_rate", 0) * 100),
        ],
    }
)

# %% [markdown]
# 全样本结果仅用于描述，因为规则的选择也使用了其中的每个日期。下一个单元会注入当前结果，使得数据或引擎语义变化时，文字解读不会与结果脱节。

# %%
display(
    Markdown(
        f"The event-driven RSI rule finishes at **${results['final_value']:,.0f}** "
        f"(**{results['total_return_pct']:.2f}%**) with a **{results['sharpe']:.2f} Sharpe ratio** "
        f"and **-{results['max_drawdown_pct']:.2f}% maximum drawdown**. It completes "
        f"**{len(closed_trades)} closed round trips**"
        + (f" and has **{len(open_trades)} open trade** at the sample end." if open_trades else ".")
        + " These in-sample results describe the configured simulation; they do not establish a "
        "persistent mean-reversion premium."
    )
)

# %% [markdown]
# <a id="5-daily-returns-artifact-calendar-vs-session-alignment"></a>
#
# ## 5. 日收益率产物（日历日与交易时段对齐）

# %%
# 根据权益曲线构建日收益率产物（按日历日聚合）。
ec = results.equity
equity_df = pl.DataFrame(
    {
        "timestamp": pl.Series("timestamp", ec.timestamps, dtype=pl.Datetime, strict=False),
        "equity": pl.Series("equity", ec.values, dtype=pl.Float64, strict=False),
    }
).sort("timestamp")

calendar_daily = (
    equity_df.with_columns(pl.col("timestamp").dt.truncate("1d").alias("timestamp"))
    .group_by("timestamp")
    .agg(
        open_equity=pl.col("equity").first(),
        close_equity=pl.col("equity").last(),
    )
    .sort("timestamp")
)
calendar_daily = calendar_daily.with_columns(
    pl.lit("BTCUSDT").alias("symbol"),
    ((pl.col("close_equity") - pl.col("close_equity").shift(1)) / pl.col("close_equity").shift(1))
    .fill_null(0.0)
    .alias("daily_return"),
)
assert calendar_daily.n_unique(["symbol", "timestamp"]) == len(calendar_daily)
assert calendar_daily.schema["timestamp"].base_type() == pl.Datetime

OUTPUT_DIR = get_output_dir(16, "single_asset_ml4t_backtest")
daily_returns_path = OUTPUT_DIR / "daily_returns_calendar.parquet"
calendar_daily.select(["symbol", "timestamp", "daily_return"]).write_parquet(daily_returns_path)
print(f"Saved daily returns artifact: {daily_returns_path.name}")

# %% [markdown]
# 这个包含三条观测的 CME 示例展示了隔夜交易时段边界与日历日边界的区别。中部时间 17:00 之后的观测会使用下一交易时段的标签。

# %%
cme_equity_demo = [
    (datetime(2024, 1, 8, 16, 30), 100_000.0),  # 星期一时段（17:00 之前）。
    (datetime(2024, 1, 8, 17, 30), 100_400.0),  # 星期二时段（17:00 之后）。
    (datetime(2024, 1, 9, 16, 0), 100_900.0),  # 星期二收盘。
]
session_demo = compute_session_pnl(
    cme_equity_demo,
    SessionConfig(calendar="CME_Equity", timezone="America/Chicago"),
)
# %% [markdown]
# 按 CME 交易时段对齐的日收益率（这个三根 K 线的示例跨越了中部时间 17:00 边界）：

# %%
session_demo.select(["session_date", "return_pct"])

# %% [markdown]
# 期货交易时段会跨越日历日边界，例如 CME 的晚间开盘，因此必须按交易时段聚合。本 notebook 的 BTC 日收益率产物则明确采用 UTC 日历日约定，以适应连续交易的市场。

# %% [markdown]
# <a id="6-analyze-trade-statistics"></a>
#
# ## 6. 分析交易统计量
#
# 投资组合指标描述资产变化路径；已平仓交易指标描述已实现的往返交易。未平仓头寸会按市价计入投资组合权益，但不纳入胜率和盈亏统计。

# %%
analyzer = TradeAnalyzer(closed_trades)
assert analyzer.num_trades > 0
net_trade_returns = np.array([trade.net_return for trade in closed_trades])
net_wins = net_trade_returns[net_trade_returns > 0]
net_losses = net_trade_returns[net_trade_returns < 0]
assert len(net_wins) > 0 and len(net_losses) > 0
net_payoff_ratio = float(net_wins.mean() / abs(net_losses.mean()))

pl.DataFrame(
    {
        "metric": [
            "Closed round trips",
            "Win rate (%)",
            "Profit factor",
            "Net payoff ratio",
            "Average net trade (%)",
            "Average bars held",
        ],
        "value": [
            float(analyzer.num_trades),
            analyzer.win_rate * 100,
            analyzer.profit_factor,
            net_payoff_ratio,
            float(net_trade_returns.mean() * 100),
            analyzer.avg_bars_held,
        ],
    }
)

# %% [markdown]
# <a id="reconcile-the-trade-log-and-execution-costs"></a>
#
# ## 核对交易日志与执行成本
#
# 引擎记录的是计入滑点后的入场价和出场价。要还原扣除模型执行成本前的 P&L，需从成交价格中去除入场和出场滑点，再明确扣除滑点金额和佣金。逐笔交易的恒等式为
#
# $$\text{net P\&L}=\text{reference-price P\&L}-\text{slippage cost}-\text{commission}. $$
#
# 下方断言会独立核对每笔已平仓往返交易是否满足该恒等式。

# %%
trades_df = results.to_trades_dataframe().filter(pl.col("status") == "closed")
assert trades_df["direction"].unique().to_list() == ["long"]

trades_df = (
    trades_df.with_columns(
        entry_reference_price=pl.col("entry_price") - pl.col("entry_slippage"),
        exit_reference_price=pl.col("exit_price") + pl.col("exit_slippage"),
    )
    .with_columns(
        reference_gross_pnl=(pl.col("exit_reference_price") - pl.col("entry_reference_price"))
        * pl.col("quantity")
        * pl.col("multiplier"),
        execution_costs=pl.col("fees")
        + (pl.col("entry_slippage") + pl.col("exit_slippage"))
        * pl.col("quantity").abs()
        * pl.col("multiplier"),
    )
    .with_columns(reconciled_net_pnl=pl.col("reference_gross_pnl") - pl.col("execution_costs"))
)
assert np.allclose(trades_df["reconciled_net_pnl"], trades_df["pnl"], rtol=0, atol=1e-8)

trades_df.select(
    "symbol",
    "entry_time",
    "exit_time",
    "quantity",
    "reference_gross_pnl",
    "execution_costs",
    "pnl",
    "pnl_percent",
).head(10)

# %% [markdown]
# 下方的汇总只覆盖已平仓交易，因此核对的是已实现交易 P&L，不会混入样本结束时的未平仓头寸及其未实现收益。

# %%
closed_gross_pnl = float(trades_df["reference_gross_pnl"].sum())
closed_execution_costs = float(trades_df["execution_costs"].sum())
closed_net_pnl = float(trades_df["pnl"].sum())
assert np.isclose(closed_gross_pnl - closed_execution_costs, closed_net_pnl, atol=1e-8)

pl.DataFrame(
    {
        "component": ["Reference-price P&L", "Execution costs", "Net closed-trade P&L"],
        "value_usdt": [closed_gross_pnl, -closed_execution_costs, closed_net_pnl],
    }
)

# %%
round_trip_cost_bps = 2 * (FEES + SLIPPAGE) * 10_000
display(
    Markdown(
        f"At the configured rates, a completed entry and exit costs approximately "
        f"**{round_trip_cost_bps:.0f} bps of fixed notional** before gap and sizing effects. "
        f"Across the closed trades here, the independently reconciled execution cost is "
        f"**${closed_execution_costs:,.0f}**."
    )
)

# %% [markdown]
# <a id="7-performance-visualization"></a>
#
# ## 7. 表现可视化
#
# 投资组合价值展示策略何时持仓、何时持有现金。回撤衡量权益相对于运行峰值的百分比跌幅；水下图的零值固定在顶部。

# %%
ec = results.equity
fig = go.Figure(
    go.Scatter(
        x=ec.timestamps,
        y=ec.values,
        name="Portfolio Value",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.update_layout(
    title=(
        "Portfolio value under the RSI rule"
        "<br><sup>Portfolio value net of configured fees and slippage; full sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio Value (USDT)",
    height=450,
    hovermode="x unified",
)
show_plotly_with_alt(
    fig,
    (
        "Line chart of the RSI rule's portfolio value in USDT over the sample, starting from "
        "the configured initial cash, as the event-driven engine computes it. The rule holds "
        "cash between an exit and the next entry, so the series is flat on every session it "
        "is not invested."
    ),
)

# %%
drawdown_pct = ec.drawdown_series() * 100
drawdown_floor = min(float(drawdown_pct.min()) * 1.05, -1.0)
fig_dd = go.Figure(
    go.Scatter(
        x=ec.timestamps,
        y=drawdown_pct,
        name="Drawdown",
        fill="tozeroy",
        fillcolor=COLORS["silver_muted"],
        line=dict(color=COLORS["negative"]),
    )
)
fig_dd.update_layout(
    title=(
        "Drawdown of the RSI portfolio from its running peak"
        "<br><sup>Close-to-close peak-to-trough loss; net, full sample</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    yaxis_range=[drawdown_floor, 0],
    height=400,
    hovermode="x unified",
)
show_plotly_with_alt(
    fig_dd,
    (
        "Filled drawdown chart measured from the portfolio's own running peak, zero at the "
        "top and losses below, in percent. Each point is the distance from the highest value "
        "reached up to that date."
    ),
)

# %% [markdown]
# <a id="8-compare-to-buy-and-hold-benchmark"></a>
#
# ## 8. 与买入并持有基准比较
#
# 只有在交易协议可比时，基准才有参考价值。下方买入并持有策略使用相同的引擎、信号时点目标权重、下一交易日开盘执行、允许非整数 BTC 数量的持仓方式、费用和滑点率、加密资产年化方式及样本。其一次性入场在样本结束时仍保持未平仓。


# %%
class BuyAndHoldStrategy(Strategy):
    """提交目标权重入场订单，并在整个样本期内保持持仓。"""

    def __init__(self, position_size: float = 0.95):
        self.position_size = position_size
        self.submitted = False

    def on_data(self, timestamp, data, context, broker):
        """在第一个可用 K 线上提交基准入场订单。"""
        asset = "BTCUSDT"
        if not self.submitted and data.get(asset) is not None:
            broker.order_target_percent(asset, self.position_size)
            self.submitted = True


# %%
benchmark_feed = DataFeed(prices_df=prices_df)
benchmark_engine = Engine(
    feed=benchmark_feed,
    strategy=BuyAndHoldStrategy(position_size=POSITION_SIZE),
    config=config,
)
benchmark_results = benchmark_engine.run()
assert benchmark_results.equity is not None
assert benchmark_results.equity.periods_per_year == 365
assert len(benchmark_results.fills) == 1
assert len(benchmark_results.trades) == 1
assert benchmark_results.trades[0].status == "open"

# %% [markdown]
# **交易协议匹配的策略比较**（日收益率按加密资产每年 365 日进行年化）：

# %%
comparison = pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Fill count"],
        "rsi_strategy": [
            float(results["total_return_pct"]),
            float(results["sharpe"]),
            float(results["max_drawdown_pct"]),
            float(len(results.fills)),
        ],
        "buy_and_hold": [
            float(benchmark_results["total_return_pct"]),
            float(benchmark_results["sharpe"]),
            float(benchmark_results["max_drawdown_pct"]),
            float(len(benchmark_results.fills)),
        ],
    }
)
comparison.with_columns(pl.col(["rsi_strategy", "buy_and_hold"]).round(3))

# %%
strategy_return = float(results["total_return_pct"])
benchmark_return = float(benchmark_results["total_return_pct"])
return_leader = "Buy-and-hold" if benchmark_return > strategy_return else "The RSI strategy"
display(
    Markdown(
        f"**{return_leader}** leads total return in this sample: **{benchmark_return:.2f}%** "
        f"for buy-and-hold versus **{strategy_return:.2f}%** for RSI. Their Sharpe ratios are "
        f"**{benchmark_results['sharpe']:.2f}** and **{results['sharpe']:.2f}**; maximum "
        f"drawdowns are **-{benchmark_results['max_drawdown_pct']:.2f}%** and "
        f"**-{results['max_drawdown_pct']:.2f}%**, respectively. This is an in-sample exposure "
        "comparison, not evidence that either rule will dominate out of sample."
    )
)

# %%
benchmark_ec = benchmark_results.equity
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=ec.timestamps,
        y=ec.values,
        name="RSI Strategy",
        line=dict(color=COLORS["blue"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=benchmark_ec.timestamps,
        y=benchmark_ec.values,
        name="Buy & Hold",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
fig.update_layout(
    title=(
        "Portfolio value, RSI rule against buy-and-hold on one protocol"
        "<br><sup>Portfolio value; same engine, allocation, next-open fills, and costs</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="Portfolio Value (USDT, log scale)",
    yaxis_type="log",
    yaxis_tickformat="~s",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    hovermode="x unified",
)
show_plotly_with_alt(
    fig,
    (
        "Portfolio value for the RSI rule in solid navy and buy-and-hold in dashed grey, on a "
        "logarithmic axis. Both are run through the same engine with the same allocation, the "
        "same next-open fills and the same costs, from the same starting capital, so the only "
        "difference between them is the entry and exit rule. The axis is logarithmic so that "
        "equal proportional moves are equal distances on the page whatever each series' "
        "level, which is what lets two curves of different magnitude share a panel."
    ),
)

# %% [markdown]
# <a id="9-mfemae-analysis"></a>
#
# ## 9. MFE/MAE 分析
#
# 最大有利变动（MFE）和最大不利变动（MAE）展示每笔已平仓交易从入场到出场的过程。下方全样本水平是回顾性诊断：它们来自产生这些结果的同一批交易，因此不是止损或止盈建议。

# %%
mfe_analyzer = MAEMFEAnalyzer(closed_trades)
levels = mfe_analyzer.optimal_exit_levels()
excursion_df = trades_df.with_row_index("trade_id", offset=1)

# %% [markdown]
# 柱形显示每笔交易期间达到的最高和最低标记收益；菱形表示最终实现收益。图表将不利变动绘制在零值以下。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=excursion_df["trade_id"],
        y=excursion_df["mfe"] * 100,
        name="Maximum favorable excursion",
        marker_color=COLORS["positive"],
    )
)
fig.add_trace(
    go.Bar(
        x=excursion_df["trade_id"],
        y=excursion_df["mae"] * 100,
        name="Maximum adverse excursion",
        marker_color=COLORS["negative"],
    )
)
fig.add_trace(
    go.Scatter(
        x=excursion_df["trade_id"],
        y=excursion_df["pnl_percent"] * 100,
        name="Realized return",
        mode="markers",
        marker=dict(color=COLORS["blue"], size=8, symbol="diamond"),
    )
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=1)
fig.update_layout(
    title=(
        "Favorable and adverse excursion against realized return, by closed trade"
        "<br><sup>Closed RSI round trips; full-sample retrospective diagnostic</sup>"
    ),
    xaxis_title="Closed Trade Number",
    yaxis_title="Return from Entry (%)",
    barmode="relative",
    height=450,
)
show_plotly_with_alt(
    fig,
    (
        "Bar chart over the closed round trips, one pair of bars per trade in the order they "
        "closed: maximum favorable excursion above zero, maximum adverse excursion below, "
        "with the realized return marked as a diamond. The two excursions are the best and "
        "worst unrealized returns reached while the trade was open, so each pair brackets the "
        "diamond between them. Drawn to separate what a trade did while it was open from what "
        "it settled at."
    ),
)

# %%
display(
    Markdown(
        f"The closed trades have an **{mfe_analyzer.edge_ratio:.2f} MFE-to-|MAE| edge ratio**. "
        f"The analyzer's full-sample percentile references are **{levels['stop_loss']:.2%}** for "
        f"adverse excursion and **{levels['take_profit']:.2%}** for favorable excursion, with a "
        f"**{levels['risk_reward']:.2f}** ratio. These levels require separate validation before "
        "they can enter a trading rule."
    )
)

# %% [markdown]
# <a id="10-relating-the-event-driven-and-vectorized-implementations"></a>
#
# ## 10. 联系事件驱动实现与向量化实现
#
# Notebook 03 与本 notebook 现在使用相同的 BTC 输入、UTC 日聚合、简单滚动 RSI、前一收盘决策时点、下一交易日开盘成交约定、允许非整数 BTC 数量的持仓方式和百分比成本。仍有一项刻意保留的仓位计算差异：
#
# - **VectorBT** 在执行所在行的开盘时点确定百分比仓位对应的数量。
# - **ml4t-backtest** 在决策日收盘时将同一信号目标转换为单位数量，随后将数量排队，并在下一交易日开盘成交。因此，隔夜跳空会使成交时实际权重偏离目标。
#
# 仅凭汇总指标的差异无法确定原因。Notebook 06 会在专门的对等协议下隔离引擎约定，而不是事后将任何残余差异归因于某个原因。

# %% [markdown]
# **执行方式：VectorBT 与 ml4t-backtest 的比较。**
#
# | 方面 | VectorBT（NB 03） | ml4t-backtest（NB 04） |
# |------|------------------|----------------------|
# | 执行模型 | 向量化 | 事件驱动 |
# | 订单表示 | 带时间戳的信号 | 待处理订单对象 |
# | 持仓状态 | 投资组合模拟 | 明确的 Broker 状态 |
# | 参数分析 | 自然的数组工作流 | 重复顺序运行 |
# | 交易路径记录 | 投资组合记录 | 逐笔交易状态和价格变动 |

# %% [markdown]
# <a id="see-also"></a>
#
# ## 另见
#
# - **`03_single_asset_vectorbt`** 使用面向数组的投资组合实现相同的 RSI 规则。
# - **`06_framework_parity`** 在专门的对等协议下对齐引擎约定。
# - **`09_performance_reporting`** 将结果扩展为诊断报告。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 下方综合说明根据当前运行生成，使结果解读与实际执行的 notebook 保持一致。

# %%
display(
    Markdown(
        f"""
### 1. Sequential state is the reason to use the event loop

`DataFeed`, `Strategy`, `Engine`, and `Broker` make decisions, pending orders, fills, cash, and
positions explicit. That visibility supports path-dependent logic, but does not make unspecified
assumptions realistic.

### 2. Event ordering is part of the strategy definition

The {RSI_PERIOD}-day close-derived RSI is observed after the UTC day closes. `NEXT_BAR` then fills
the queued fractional order at the next open. The target weight is converted to units at signal
time, so an overnight gap can move the realized fill-time weight.

### 3. Accounting should reconcile independently

The run completes **{len(closed_trades)} closed round trips**. Reference-price P&L less modeled
slippage and commission reconciles to closed-trade net P&L within the asserted tolerance.

### 4. Benchmarks and diagnostics need the same protocol boundary

**{return_leader}** leads this matched in-sample comparison. MFE/MAE levels describe the observed
trade paths; they are not validated exit rules.

**Next:** `06_framework_parity` isolates engine semantics, and `09_performance_reporting` builds the
reporting layer described in Chapter 16, Sections 16.3-16.5.
"""
    )
)
