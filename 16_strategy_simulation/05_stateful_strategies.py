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
# <a id="stateful-strategy-patterns"></a>
#
# # 有状态策略模式
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 展示何时用顺序回测来表示交易策略最为清晰。
# 在本章中，“向量化”指将策略表示为预先计算并对齐的数组，例如信号、排名、目标权重或成本估计。
# “顺序式”指逐根 K 线评估策略，同时维护持仓、已实现 P&L、权益或待处理订单等可变状态。
#
# 许多策略都可以用这两种方式实现。如果完整交易协议可以预先确定，基于数组的方法速度快，而且能自然地扩展到参数网格，代价是需要在内存中生成更大的中间对象。若后续决策依赖先前的成交结果或 Broker 状态，而这些状态难以编码为固定矩阵，顺序式引擎就更有用。
#
# 两者的差异也体现在描述方式上。交易本身具有循环特征：观察市场、更新状态、作出决策、执行，然后重复。基于数组的回测将该循环压缩为对齐的矩阵，换取了速度和宽范围的参数扫描；但逻辑也会更抽象，若没有明确写下时序、成交或状态转换，错误就更难发现。顺序回测则更接近向交易员描述策略或在实盘系统中实现策略的方式。
#
# <a id="the-core-distinction"></a>
#
# ## 核心区别
#
# 基于数组：根据已观测数据和预设规则计算 `signals[t]`、`weights[t]` 或 `orders[t]`，然后更新投资组合。
#
# 顺序式：根据已观测数据和不断变化的状态更新 `action[t]`，例如 `action[t] = g(data[0:t], positions[t-1], fills[0:t-1], equity[t-1])`。
#
# 本 notebook 使用 `ml4t-backtest` 实现顺序式策略。这些示例旨在展示显式状态何时有用，并不是说其他框架永远无法复现相同的交易协议。
#
# <a id="three-patterns-demonstrated"></a>
#
# ## 展示的三种模式
#
# | 模式 | 为什么顺序状态自然适用 |
# |------|------------------------|
# | **自适应 Kelly 仓位** | 仓位大小依赖已实现的交易结果，因此需要递归更新，而非固定权重矩阵 |
# | **配对交易** | 两条腿共享现金、保证金并需协调成交，显式状态更便于推理 |
# | **回撤断路器** | 敞口随实际权益路径变化，因此未来操作取决于投资组合此前的演变 |
#
# **学习目标**：
# 1. 区分基于数组的回测与带顺序状态的模拟。
# 2. 实现规则依赖先前成交、持仓或权益的策略。
# 3. 判断顺序模拟增加的灵活性何时值得付出相应代价。
#
# **教材参考**：第 16 章第 16.3 节——何时事件驱动模拟最适合表示交易策略。
#
# **预备条件**：[`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb)，了解 `ml4t-backtest` API（Engine、Strategy、DataFeed）。
#
# **库参考**：有关五种模式类别和 Broker 状态 API 的说明，请参阅 [Stateful Strategies 用户指南](https://github.com/stefan-jansen/ml4t-backtest/blob/main/docs/user-guide/stateful-strategies.md)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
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
from ml4t.backtest.config import ShareType
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产默认值；Papermill 会在此单元后注入覆盖参数。
N_BARS = 500
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="data-real-etf-bars-from-load_etfs"></a>
#
# ## 数据：来自 `load_etfs` 的真实 ETF 行情
#
# 每种模式都使用一个真实 ETF 时间窗口，窗口选择取决于要展示的状态行为。数据路径与第 16 章的其他 notebook 相同（`load_etfs` 会返回正式发布版本所用资产集合的日频 OHLCV）。下方每个章节都会按需加载一个时间窗口。


# %%
def _load_single_window(symbol: str, start: str, n_bars: int) -> pl.DataFrame:
    """从 ``start`` 开始，为 ``symbol`` 加载最早的 ``n_bars`` 根日 OHLCV K 线。

    返回堆叠后的 Polars DataFrame，其 schema 为 ``DataFeed`` 所需的 timestamp/symbol/OHLCV
    格式（timestamp 使用 datetime 类型，以兼容引擎）。
    """
    df = (
        load_etfs()
        .filter((pl.col("symbol") == symbol) & (pl.col("timestamp") >= pl.lit(start).str.to_date()))
        .sort("timestamp")
        .head(n_bars)
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    )
    if df.height < n_bars:
        raise ValueError(
            f"load_etfs returned {df.height} bars for {symbol} from {start}; need {n_bars}"
        )
    result = df.select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    assert result.n_unique(["symbol", "timestamp"]) == len(result)
    assert result["symbol"].unique().to_list() == [symbol]
    return result


# %% [markdown]
# 配对交易需要第二个加载器：先仅保留两个标的都存在的时间戳，再截取共同时间窗口。


# %%
def _load_pair_window(symbol_a: str, symbol_b: str, start: str, n_bars: int) -> pl.DataFrame:
    """加载两个标的时间戳对齐的日 OHLCV 数据，并限制为共同时间戳。

    两条腿都截取前 ``n_bars`` 个共同交易日。
    """
    raw = (
        load_etfs()
        .filter(
            pl.col("symbol").is_in([symbol_a, symbol_b])
            & (pl.col("timestamp") >= pl.lit(start).str.to_date())
        )
        .sort(["timestamp", "symbol"])
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    )
    # 按 timestamp 对两条腿执行内连接，以确保面板按 K 线对齐。
    counts = raw.group_by("timestamp").len()
    shared = counts.filter(pl.col("len") == 2)["timestamp"]
    panel = raw.join(
        counts.filter(pl.col("len") == 2).select("timestamp"), on="timestamp", how="semi"
    ).sort(["timestamp", "symbol"])
    # 取两个标的都有观测的最早 n_bars 个时间戳。
    shared_sorted = sorted(shared.to_list())[:n_bars]
    if len(shared_sorted) < n_bars:
        raise ValueError(
            f"Only {len(shared_sorted)} aligned bars for {symbol_a}/{symbol_b} "
            f"from {start}; need {n_bars}"
        )
    result = panel.filter(pl.col("timestamp").is_in(shared_sorted)).select(
        ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    )
    assert result.n_unique(["symbol", "timestamp"]) == len(result)
    assert sorted(result["symbol"].unique().to_list()) == sorted([symbol_a, symbol_b])
    assert result.group_by("symbol").len()["len"].unique().to_list() == [n_bars]
    return result


# %% [markdown]
# <a id="signal-generator"></a>
#
# ### 信号生成器
#
# 为加载的价格数据生成动量、随机或交替信号。


# %%
def make_signals(
    prices: pl.DataFrame,
    signal_fn: str = "momentum",
    lookback: int = 20,
    seed: int = 42,
) -> pl.DataFrame:
    """生成动量、设定随机种子的随机信号，或交替信号。"""
    parts = []
    for asset in prices["symbol"].unique().to_list():
        asset_df = prices.filter(pl.col("symbol") == asset).sort("timestamp")
        close = asset_df["close"]

        if signal_fn == "momentum":
            signal = (close / close.shift(lookback) - 1).fill_null(0.0)
        elif signal_fn == "random":
            asset_seed = seed + sum(ord(c) for c in asset)
            signal = pl.Series(np.random.default_rng(asset_seed).uniform(-1, 1, len(close)))
        elif signal_fn == "alternating":
            vals = np.zeros(len(close))
            for i in range(len(close)):
                vals[i] = 1.0 if (i // lookback) % 2 == 0 else -1.0
            signal = pl.Series(vals)
        else:
            raise ValueError(f"Unknown signal_fn: {signal_fn}")

        parts.append(
            pl.DataFrame(
                {
                    "timestamp": asset_df["timestamp"],
                    "symbol": asset_df["symbol"],
                    "signal": signal,
                }
            )
        )

    return pl.concat(parts).sort(["timestamp", "symbol"])


# %% [markdown]
# <a id="pattern-1-adaptive-kelly-sizing-feedback-loop"></a>
#
# ## 模式 1：自适应 Kelly 仓位（反馈循环）
#
# **核心思路**：每次入场时的仓位规模会根据先前交易的已实现胜率和盈亏比进行调整。反馈循环如下：
#
# ```
# position_size → P&L → Kelly_fraction → next_position_size
# ```
#
# **为什么固定矩阵不便于实现**：第 N 根 K 线上的 Kelly 比例取决于第 0 到 N-1 根 K 线的交易结果，而这些结果本身又受到之前 Kelly 仓位的影响。该规则天然具有递归性。可以将其写成递归代码，但不能表示为单个预先计算好的信号矩阵。
#
# <a id="kelly-formula"></a>
#
# ### Kelly 公式
#
# Kelly 准则决定应承担风险的最优资金比例：
#
# $$f^* = W - \frac{1 - W}{R}$$
#
# 其中 $W$ 为胜率，$R$ 为平均盈利 / 平均亏损。
# 为了安全起见，我们使用 **half-Kelly**，即公式所得资金比例的一半。


# %% [markdown]
# 仓位计算辅助函数只读取 Broker 在当前决策时点已经提供的已实现 P&L 事件。在胜场和负场都积累到足够证据以更新 half-Kelly 之前，它会返回基础目标仓位。


# %%
def _kelly_size(self, broker, asset):
    """根据先前已实现的交易结果计算有界的 half-Kelly 目标仓位。"""
    stats = broker.get_asset_stats(asset)
    if stats.total_trades < self.min_trades:
        return self.base_size

    wins = [pnl for pnl in stats.recent_pnls if pnl > 0]
    losses = [pnl for pnl in stats.recent_pnls if pnl <= 0]
    if not wins or not losses:
        return self.base_size

    avg_win = sum(wins) / len(wins)
    avg_loss = abs(sum(losses) / len(losses))
    if avg_loss == 0:
        return self.max_size

    payoff_ratio = avg_win / avg_loss
    full_kelly = stats.recent_win_rate - (1 - stats.recent_win_rate) / payoff_ratio
    fractional_kelly = max(0.0, full_kelly) * self.kelly_fraction
    return max(self.min_size, min(self.max_size, fractional_kelly))


# %% [markdown]
# 事件回调会在每次入场决策时记录目标仓位，并提交到下一根 K 线执行。出场也遵循相同的滞后执行约定。


# %%
def _kelly_on_data(self, timestamp, data, context, broker):
    for asset, bar in data.items():
        signals = bar.get("signals", {})
        signal = signals.get(self.signal_column, 0) if signals else 0
        signal = 0 if signal is None else signal
        if bar.get("close", 0) <= 0:
            continue

        position = broker.get_position(asset)
        if position is None and signal > self.entry_threshold:
            size_fraction = self._kelly_size(broker, asset)
            self.size_history.append(size_fraction)
            self.entry_times.append(timestamp)
            broker.order_target_percent(asset, size_fraction)
        elif position is not None and signal < self.exit_threshold:
            broker.close_position(asset)


# %% [markdown]
# 策略对象持有可变历史状态，并将每个步骤交给上方两个小型辅助函数处理。


# %%
class AdaptiveKellySizingStrategy(Strategy):
    """根据已实现胜率和盈亏比自适应调整仓位规模。"""

    _kelly_size = _kelly_size
    on_data = _kelly_on_data

    def __init__(
        self,
        signal_column: str = "signal",
        entry_threshold: float = 0.01,
        exit_threshold: float = -0.01,
        base_size: float = 0.10,
        min_size: float = 0.02,
        max_size: float = 0.25,
        kelly_fraction: float = 0.5,
        min_trades: int = 5,
    ):
        self.signal_column = signal_column
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.base_size = base_size
        self.min_size = min_size
        self.max_size = max_size
        self.kelly_fraction = kelly_fraction
        self.min_trades = min_trades
        self.size_history: list[float] = []
        self.entry_times: list[datetime] = []


# %% [markdown]
# <a id="run-kelly-strategy"></a>
#
# ### 运行 Kelly 策略
#
# 我们使用 2018-01 至 2019-12 的 QQQ 日线（500 个交易日）。该窗口覆盖 2018 年第四季度的回调和随后的 2019 年复苏，因此已实现胜率和盈亏比变化足够明显，可以展示 Kelly 反馈循环。

# %%
prices = _load_single_window(symbol="QQQ", start="2018-01-01", n_bars=N_BARS)
signals = make_signals(prices, signal_fn="momentum", lookback=20, seed=SEED)
KELLY_SYMBOL = "QQQ"

config = BacktestConfig(
    initial_cash=100_000,
    commission_rate=0.001,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
    share_type=ShareType.FRACTIONAL,
    calendar="NYSE",
)

# Kelly 策略。
kelly_strategy = AdaptiveKellySizingStrategy(
    entry_threshold=0.02,
    exit_threshold=-0.01,
    base_size=0.10,
    min_size=0.02,
    max_size=0.25,
    kelly_fraction=0.5,
    min_trades=3,
)

feed = DataFeed(prices_df=prices, signals_df=signals)
engine = Engine(feed=feed, strategy=kelly_strategy, config=config)
kelly_result = engine.run()

# %% [markdown]
# **自适应 Kelly 仓位——回测摘要：**

# %%
m = kelly_result.metrics
pl.DataFrame(
    {
        "metric": [
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Total trades",
            "Win rate (%)",
        ],
        "value": [
            float(m["total_return_pct"]),
            float(m["sharpe"]),
            float(m["max_drawdown_pct"]),
            float(m["num_trades"]),
            float(m.get("win_rate", 0) * 100),
        ],
    }
)

# %% [markdown]
# 下方输出报告信号时点目标资金比例的实际范围，可区分真正触发反馈循环的策略与仅包含自适应代码、但从未实际使用它的策略。

# %% [markdown]
# <a id="visualize-position-size-adaptation"></a>
#
# ### 可视化仓位规模的自适应变化
#
# 关键可观测现象是：策略根据自身交易结果不断更新，因此仓位规模会随时间变化。

# %%
if kelly_strategy.size_history:
    trade_numbers = np.arange(1, len(kelly_strategy.size_history) + 1)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trade_numbers,
            y=kelly_strategy.size_history,
            mode="lines+markers",
            name="Adaptive target",
            line=dict(color=COLORS["blue"]),
            marker=dict(size=4),
        )
    )
    fig.add_hline(
        y=kelly_strategy.base_size,
        line_dash="dash",
        line_color=COLORS["neutral"],
        annotation_text=f"Base target ({kelly_strategy.base_size:.0%})",
    )
    fig.update_layout(
        title=(
            "Kelly target fraction of equity, by entry"
            "<br><sup>QQQ, signal-time target fraction by entry; full teaching sample</sup>"
        ),
        xaxis_title="Trade Number",
        yaxis_title="Target Fraction of Equity",
        height=400,
    )
# 这是前缀计数，而非总次数：辅助函数之后仍可能再次返回基础仓位。
    show_plotly_with_alt(
        fig,
        (
            "Line chart of the Kelly target fraction of equity against trade number, one point per "
            "entry in the order the trades were taken, with a dashed horizontal line at the "
            "configured base target. The sizing helper returns the base target until enough "
            "trades have closed to estimate a win rate and a payoff ratio, and until the closed "
            "trades include both a win and a loss; past that point the Kelly formula sets the "
            "fraction. Drawn against trade number rather than date because the sizing changes on "
            "trade events, not on the calendar."
        ),
    )

# %%
kelly_size_min = min(kelly_strategy.size_history)
kelly_size_max = max(kelly_strategy.size_history)
kelly_size_mean = float(np.mean(kelly_strategy.size_history))
kelly_adapted_entries = sum(
    not np.isclose(size, kelly_strategy.base_size) for size in kelly_strategy.size_history
)
display(
    Markdown(
        f"The rule changes its target on **{kelly_adapted_entries} of "
        f"{len(kelly_strategy.size_history)} entry submissions**. Targets range from "
        f"**{kelly_size_min:.1%} to {kelly_size_max:.1%}** and average "
        f"**{kelly_size_mean:.1%}**, compared with the {kelly_strategy.base_size:.0%} base."
    )
)

# %% [markdown]
# <a id="compare-to-fixed-size-baseline"></a>
#
# ### 与固定仓位基准比较
#
# 为观察自适应仓位的影响，对相同信号使用固定的基础仓位比例运行策略。


# %%
class FixedSizeStrategy(Strategy):
    """基准策略：始终使用固定仓位（不进行自适应调整）。"""

    def __init__(self, size=0.10, entry_threshold=0.02, exit_threshold=-0.01):
        self.size = size
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def on_data(self, timestamp, data, context, broker):
        for asset, bar in data.items():
            signals = bar.get("signals", {})
            signal = signals.get("signal", 0) if signals else 0
            if signal is None:
                signal = 0
            price = bar.get("close", 0)
            if price <= 0:
                continue

            position = broker.get_position(asset)
            if position is None and signal > self.entry_threshold:
                broker.order_target_percent(asset, self.size)
            elif position is not None and signal < self.exit_threshold:
                broker.close_position(asset)


fixed_strategy = FixedSizeStrategy(size=0.10, entry_threshold=0.02, exit_threshold=-0.01)
feed_fixed = DataFeed(prices_df=prices, signals_df=signals)
engine_fixed = Engine(feed=feed_fixed, strategy=fixed_strategy, config=config)
fixed_result = engine_fixed.run()

# %% [markdown]
# **自适应 Kelly 与固定仓位基准比较**——信号相同，仓位规则不同：

# %%
fm = fixed_result.metrics
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "adaptive_kelly": [
            float(m["total_return_pct"]),
            float(m["sharpe"]),
            float(m["max_drawdown_pct"]),
            float(m["num_trades"]),
        ],
        "fixed_10pct": [
            float(fm["total_return_pct"]),
            float(fm["sharpe"]),
            float(fm["max_drawdown_pct"]),
            float(fm["num_trades"]),
        ],
    }
)

# %%
kelly_return = float(m["total_return_pct"])
fixed_return = float(fm["total_return_pct"])
kelly_trades = int(m["num_trades"])
fixed_trades = int(fm["num_trades"])
assert kelly_trades == fixed_trades
kelly_leader = "Adaptive Kelly" if kelly_return > fixed_return else "Fixed 10% sizing"
display(
    Markdown(
        f"**{kelly_leader}** has the higher full-sample return: "
        f"**{kelly_return:.2f}%** for adaptive sizing versus **{fixed_return:.2f}%** for the "
        f"fixed rule. Both use the same signals and complete **{kelly_trades} closed "
        "trades**, so the comparison isolates the recursive sizing decisions in this sample."
    )
)

# %% [markdown]
# **关键观察**：两个策略使用相同的入场和出场信号，但 Kelly 会根据已实现结果更新敞口。连续亏损后会降低仓位；连续盈利后则可以逐步恢复仓位。这种递归状态更新在顺序引擎中实现直接，而用静态数组计算则不方便表达。

# %% [markdown]
# <a id="pattern-2-pairs-trading-contingent-multi-leg-execution"></a>
#
# ## 模式 2：配对交易（依赖条件的多腿执行）
#
# **核心思路**：交易两种相关资产之间的价差，但分阶段建立配对头寸。策略先开立主腿，等待观察实际成交，再根据实际成交的名义金额而非理想化目标权重确定对冲腿规模。
#
# **为什么固定矩阵不便于实现**：价差信号很容易预先计算，但交易管理取决于成交情况。对冲腿规模取决于主腿的实际成交数量和入场价格，而这两者都是模拟过程的输出。如果无法及时建立对冲，就应平掉主腿，而不是把它当成一笔有效的独立交易。
#
# <a id="spread-trading-logic"></a>
#
# ### 价差交易逻辑
#
# 1. 计算价格比 B/A 的滚动 z-score。
# 2. 高于入场阈值时：先做多 A 主腿，再通过做空 B 建立对冲。
# 3. 低于负的入场阈值时：先做多 B 主腿，再通过做空 A 建立对冲。
# 4. 根据主腿的实际成交结果确定对冲规模，而非使用预期目标。
# 5. z-score 回到出场区间内，或无法完成对冲时，平掉这组配对头寸。


# %% [markdown]
# 这些小型状态辅助函数将主腿入场、对冲规模计算和状态重置清晰地拆分为独立的转换步骤。


# %%
def _reset_pair_state(self) -> None:
    self.pair_status = "flat"
    self.lead_asset = None
    self.hedge_asset = None
    self.pending_bars = 0


# %%
def _start_pair(self, long_asset: str, short_asset: str, long_price: float, broker) -> None:
    shares = broker.get_account_value() * self.position_size / long_price
    if shares <= 0:
        return
    broker.submit_order(long_asset, shares)
    self.lead_asset = long_asset
    self.hedge_asset = short_asset
    self.pair_status = "waiting_for_lead_fill"
    self.pending_bars = 0


# %%
def _submit_hedge(self, short_price: float, broker) -> None:
    if self.lead_asset is None or self.hedge_asset is None:
        return
    lead_position = broker.get_position(self.lead_asset)
    if lead_position is None or lead_position.quantity <= 0:
        return

    realized_notional = abs(lead_position.quantity) * lead_position.entry_price
    hedge_shares = realized_notional / short_price
    if hedge_shares <= 0:
        return
    broker.submit_order(self.hedge_asset, -hedge_shares)
    self.pair_status = "waiting_for_hedge_fill"
    self.pending_bars = 0


# %% [markdown]
# z-score 只使用截至当前收盘时点的历史价格比。


# %%
def _compute_pair_zscore(self):
    if len(self.price_history_a) < self.lookback:
        return None
    ratios = [
        b / a
        for a, b in zip(
            self.price_history_a[-self.lookback :],
            self.price_history_b[-self.lookback :],
            strict=False,
        )
        if a > 0
    ]
    if len(ratios) < 2:
        return None
    mean_ratio = sum(ratios) / len(ratios)
    variance = sum((ratio - mean_ratio) ** 2 for ratio in ratios) / (len(ratios) - 1)
    standard_deviation = variance**0.5
    if standard_deviation == 0:
        return None
    current_ratio = self.price_history_b[-1] / self.price_history_a[-1]
    return (current_ratio - mean_ratio) / standard_deviation


# %% [markdown]
# 待处理状态会先检查实际持仓，再推进或平掉这组配对头寸。返回 `True` 表示该状态已处理当前 K 线，事件回调无需再执行其他逻辑。


# %%
def _handle_pending_pair(self, price_a: float, price_b: float, broker) -> bool:
    lead_position = broker.get_position(self.lead_asset) if self.lead_asset else None
    hedge_position = broker.get_position(self.hedge_asset) if self.hedge_asset else None
    if self.pair_status == "waiting_for_lead_fill":
        if lead_position is not None and lead_position.quantity > 0:
            hedge_price = price_b if self.hedge_asset == self.asset_b else price_a
            self._submit_hedge(hedge_price, broker)
        else:
            self.pending_bars += 1
            if self.pending_bars > 1:
                self._reset_pair_state()
        return True

    if self.pair_status != "waiting_for_hedge_fill":
        return False
    if lead_position is not None and hedge_position is not None and hedge_position.quantity < 0:
        self.pair_status = "paired"
        self.pending_bars = 0
        self.pairs_established += 1
    else:
        self.pending_bars += 1
        if self.pending_bars > 1:
            if self.lead_asset is not None:
                broker.close_position(self.lead_asset)
            self.failed_hedges += 1
            self._reset_pair_state()
    return True


# %% [markdown]
# 只有在待处理成交都已解决之后，空仓和配对持仓状态才会响应滚动 z-score。


# %%
def _update_pair_position(self, zscore: float, price_a: float, price_b: float, broker) -> None:
    if self.pair_status == "flat":
        if zscore > self.entry_zscore:
            self._start_pair(self.asset_a, self.asset_b, price_a, broker)
        elif zscore < -self.entry_zscore:
            self._start_pair(self.asset_b, self.asset_a, price_b, broker)
    elif self.pair_status == "paired" and abs(zscore) < self.exit_zscore:
        broker.close_position(self.asset_a)
        broker.close_position(self.asset_b)
        self.pairs_exited += 1
        self._reset_pair_state()


# %% [markdown]
# 事件回调将数据观测、待处理成交状态转换和 z-score 决策整合为一个简洁的状态机步骤。


# %%
def _pairs_on_data(self, timestamp, data, context, broker):
    bar_a = data.get(self.asset_a)
    bar_b = data.get(self.asset_b)
    if bar_a is None or bar_b is None:
        return
    price_a, price_b = bar_a.get("close", 0), bar_b.get("close", 0)
    if price_a <= 0 or price_b <= 0:
        return

    self.price_history_a.append(price_a)
    self.price_history_b.append(price_b)
    zscore = self._compute_zscore()
    self.zscore_history.append(0.0 if zscore is None else zscore)
    if zscore is None:
        self.status_history.append(self.pair_status)
        return

    if not self._handle_pending_pair(price_a, price_b, broker):
        self._update_pair_position(zscore, price_a, price_b, broker)
    self.status_history.append(self.pair_status)


# %% [markdown]
# 策略对象负责持有可变状态，并调用上方的状态转换辅助函数。


# %%
class PairsTradingStrategy(Strategy):
    """通过分阶段、有状态的配对入场进行价差交易。"""

    _reset_pair_state = _reset_pair_state
    _start_pair = _start_pair
    _submit_hedge = _submit_hedge
    _compute_zscore = _compute_pair_zscore
    _handle_pending_pair = _handle_pending_pair
    _update_pair_position = _update_pair_position
    on_data = _pairs_on_data

    def __init__(
        self,
        asset_a: str = "XLF",
        asset_b: str = "KRE",
        lookback: int = 20,
        entry_zscore: float = 2.0,
        exit_zscore: float = 0.5,
        position_size: float = 0.10,
    ):
        self.asset_a, self.asset_b = asset_a, asset_b
        self.lookback, self.entry_zscore = lookback, entry_zscore
        self.exit_zscore, self.position_size = exit_zscore, position_size
        self.price_history_a: list[float] = []
        self.price_history_b: list[float] = []
        self.pair_status: str = "flat"
        self.lead_asset: str | None = None
        self.hedge_asset: str | None = None
        self.pending_bars = self.failed_hedges = 0
        self.pairs_established = self.pairs_exited = 0
        self.zscore_history: list[float] = []
        self.status_history: list[str] = []


# %% [markdown]
# <a id="load-a-correlated-etf-pair"></a>
#
# ### 加载一组相关 ETF
#
# 金融板块 ETF（XLF）和区域银行 ETF（KRE）通常同向变动，但在区域银行承压期间，两者的价格比会大幅偏离；最明显的例子是 2023 年 3 月硅谷银行倒闭。这种紧密联动与间歇性价差扩大并存的特征，适合用来检验分阶段入场机制。使用整数股会迫使对冲腿根据主腿的实际成交作出响应，而非根据理想化的分数目标仓位调整。


# %%
pair_prices = _load_pair_window(symbol_a="XLF", symbol_b="KRE", start="2022-01-01", n_bars=N_BARS)
PAIR_A, PAIR_B = "XLF", "KRE"
pair_close = pair_prices.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
pair_return_corr = pair_close.select(
    pl.corr(pl.col(PAIR_A).pct_change(), pl.col(PAIR_B).pct_change())
).item()

pair_config = BacktestConfig(
    initial_cash=100_000,
    allow_short_selling=True,
    commission_rate=0.001,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
    share_type=ShareType.INTEGER,
    calendar="NYSE",
)

pairs_strategy = PairsTradingStrategy(
    asset_a=PAIR_A,
    asset_b=PAIR_B,
    lookback=20,
    entry_zscore=2.0,
    exit_zscore=0.5,
    position_size=0.15,
)

feed = DataFeed(prices_df=pair_prices)
engine = Engine(feed=feed, strategy=pairs_strategy, config=pair_config)
pairs_result = engine.run()

# %% [markdown]
# **配对交易——回测摘要：**

# %%
pm = pairs_result.metrics
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "value": [
            float(pm["total_return_pct"]),
            float(pm["sharpe"]),
            float(pm["max_drawdown_pct"]),
            float(pm["num_trades"]),
        ],
    }
)

# %% [markdown]
# 下一个单元会注入当前的联动程度、收益率和状态机计数。收益相关性高并不保证价格比平稳，这正是这条刻意保持简单的规则所揭示的风险。

# %%
display(
    Markdown(
        f"XLF and KRE daily returns have **{pair_return_corr:.2f} correlation** in this sample, "
        f"yet the staged rule returns **{pm['total_return_pct']:.2f}%**. It establishes "
        f"**{pairs_strategy.pairs_established} pairs**, submits exits for "
        f"**{pairs_strategy.pairs_exited}**, and records **{pairs_strategy.failed_hedges} failed "
        "hedges**. Each engine trade is one asset leg, so the raw closed-trade count is not a "
        f"count of completed pairs. The simulation ends in the **{pairs_strategy.pair_status}** "
        "pair state."
    )
)

# %% [markdown]
# <a id="visualize-spread-z-score-and-trading-activity"></a>
#
# ### 可视化价差 z-score 和交易活动

# %%
# 准备配对交易可视化数据。
if pairs_strategy.zscore_history:
    close_a = pair_prices.filter(pl.col("symbol") == PAIR_A).sort("timestamp")["close"].to_numpy()
    close_b = pair_prices.filter(pl.col("symbol") == PAIR_B).sort("timestamp")["close"].to_numpy()
    dates = pair_prices.filter(pl.col("symbol") == PAIR_A).sort("timestamp")["timestamp"].to_list()
    z_dates = dates[len(dates) - len(pairs_strategy.zscore_history) :]
    z_vals = pairs_strategy.zscore_history

# %%
# 构建配对交易图。
if pairs_strategy.zscore_history:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=["Asset Prices", "Price Ratio (B/A)", "Spread Z-Score"],
    )

# %% [markdown]
# 将两种价格、价格比和滚动 z-score 分别绘制在不同面板中。

# %%
if pairs_strategy.zscore_history:
    fig.add_trace(
        go.Scatter(x=dates, y=close_a.tolist(), name=PAIR_A, line=dict(color=COLORS["blue"])),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=close_b.tolist(), name=PAIR_B, line=dict(color=COLORS["copper"])),
        row=1,
        col=1,
    )

    ratio = close_b / close_a
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ratio.tolist(),
            name=f"{PAIR_B}/{PAIR_A} Ratio",
            line=dict(color=COLORS["amber"]),
        ),
        row=2,
        col=1,
    )

    _ = fig.add_trace(
        go.Scatter(x=z_dates, y=z_vals, name="Z-Score", line=dict(color=COLORS["blue"])),
        row=3,
        col=1,
    )

# %%
# 添加阈值线并显示图表。
if pairs_strategy.zscore_history:
    fig.add_hline(y=2.0, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=-2.0, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=0.5, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)
    fig.add_hline(y=-0.5, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)

    fig.update_layout(
        height=700,
        title=(
            "XLF and KRE prices, their ratio, and the ratio z-score"
            "<br><sup>XLF/KRE, 20-day ratio z-score; full teaching sample</sup>"
        ),
        showlegend=True,
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="KRE / XLF", row=2, col=1)
    fig.update_yaxes(title_text="Z-Score", row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    show_plotly_with_alt(
        fig,
        (
            f"Three stacked panels on a shared date axis. The top panel is the {PAIR_A} and "
            f"{PAIR_B} closing prices on one axis. The middle panel is their ratio. The bottom "
            "panel is that ratio's rolling z-score, with dashed lines at the entry bands and "
            "dotted lines at the exit bands. The z-score is taken over a rolling window rather "
            "than the whole sample, so it re-centres as the ratio's level moves, and the three "
            "panels are stacked to show the same dates through each transform the rule applies."
        ),
    )

# %% [markdown]
# **关键观察**：价差信号可以预先计算，但交易本身需要作为有状态对象管理。策略先开立主腿，根据主腿的实际成交确定对冲规模，并在无法及时建立对冲时平仓。这一条件取决于模拟执行状态，而不仅是 z-score 轨迹。

# %% [markdown]
# <a id="pattern-3-drawdown-circuit-breaker-path-dependent-sizing"></a>
#
# ## 模式 3：回撤断路器（依赖路径的仓位规模）
#
# **核心思路**：监控投资组合回撤，随着回撤加深逐步降低仓位规模。达到关键阈值时，完全停止新开仓；随着投资组合恢复，再逐渐恢复正常仓位。
#
# **为什么固定矩阵不便于实现**：第 N 根 K 线上的仓位乘数取决于截至 N-1 根 K 线的回撤，但实际权益路径又取决于先前交易使用的仓位规模。权益与敞口会共同演变，因此将规则写成递归状态更新比使用预设权重更直接。
#
# <a id="three-drawdown-zones"></a>
#
# ### 三个回撤区间
#
# 回撤按相对于运行峰值的正值亏损比例衡量，因此数值越大代表状况越差；各区间从零开始向上划分。
#
# | 区间 | 相对峰值的回撤 | 行为 |
# |------|----------------|------|
# | **Normal** | 低于警戒阈值 | 使用完整仓位；乘数向 1 恢复 |
# | **Caution** | 位于两个阈值之间 | 降低仓位，乘数线性下降至零 |
# | **Halt** | 超过暂停阈值 | 不再开新仓；乘数为零 |
#
# 下方运行会明确设置两个阈值，并在图表的回撤面板中标注，因此可以从该次运行的输出中读取实际使用的区间边界，而不是依赖本表的固定描述。


# %% [markdown]
# 状态更新会将当前账户回撤映射为下一时点的目标乘数。


# %%
def _update_circuit_state(self, equity: float) -> None:
    self.peak_equity = max(self.peak_equity, equity)
    drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity else 0.0
    if drawdown < self.caution_threshold:
        self.sizing_multiplier = min(1.0, self.sizing_multiplier + self.recovery_rate)
    elif drawdown < self.halt_threshold:
        range_fraction = (drawdown - self.caution_threshold) / (
            self.halt_threshold - self.caution_threshold
        )
        self.sizing_multiplier = self.reduction_factor * (1 - range_fraction)
    else:
        self.sizing_multiplier = 0.0
    self.multiplier_history.append(self.sizing_multiplier)
    self.drawdown_history.append(drawdown)


# %% [markdown]
# 事件回调只对新开仓应用当前乘数。现有持仓仍根据出场信号处理，因此断路器无法撤销已经发生的亏损。


# %%
def _circuit_on_data(self, timestamp, data, context, broker):
    equity = broker.get_account_value()
    self._update_circuit_state(equity)
    for asset, bar in data.items():
        signals = bar.get("signals", {})
        signal = signals.get(self.signal_column, 0) if signals else 0
        signal = 0 if signal is None else signal
        if bar.get("close", 0) <= 0:
            continue

        position = broker.get_position(asset)
        if position is None and signal > self.entry_threshold:
            if self.sizing_multiplier <= 0:
                continue
            broker.order_target_percent(asset, self.base_size * self.sizing_multiplier)
        elif position is not None and signal < self.exit_threshold:
            broker.close_position(asset)


# %% [markdown]
# 策略对象只保留参数和递归账户状态。


# %%
class DrawdownCircuitBreakerStrategy(Strategy):
    """当投资组合回撤超过阈值时降低仓位或暂停交易。"""

    _update_circuit_state = _update_circuit_state
    on_data = _circuit_on_data

    def __init__(
        self,
        signal_column: str = "signal",
        entry_threshold: float = 0.01,
        exit_threshold: float = -0.01,
        base_size: float = 0.10,
        caution_threshold: float = 0.05,
        halt_threshold: float = 0.10,
        reduction_factor: float = 0.5,
        recovery_rate: float = 0.01,
    ):
        self.signal_column = signal_column
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.base_size = base_size
        self.caution_threshold = caution_threshold
        self.halt_threshold = halt_threshold
        self.reduction_factor = reduction_factor
        self.recovery_rate = recovery_rate
        self.peak_equity = 0.0
        self.sizing_multiplier = 1.0
        self.multiplier_history: list[float] = []
        self.drawdown_history: list[float] = []


# %% [markdown]
# <a id="run-circuit-breaker-strategy"></a>
#
# ### 运行回撤断路器策略
#
# 我们加载 2019-08 至 2021-07 的 SPY 日线（500 个交易日）。该窗口涵盖 2019 年末的平稳期、2020 年 2–3 月的新冠疫情暴跌（五周内峰谷回撤约三分之一），以及随后一直持续到 2021 年的复苏期。交替入场/出场信号会迫使策略在权益路径仍受损时考虑重新入场，而这正是断路器必须覆盖信号的时刻。

# %%
crash_prices = _load_single_window(symbol="SPY", start="2019-08-01", n_bars=N_BARS)
crash_signals = make_signals(crash_prices, signal_fn="alternating", lookback=12)
CRASH_SYMBOL = "SPY"

# 断路器策略。
cb_strategy = DrawdownCircuitBreakerStrategy(
    entry_threshold=0.0,
    exit_threshold=0.0,
    base_size=0.30,
    caution_threshold=0.03,
    halt_threshold=0.06,
    reduction_factor=0.5,
    recovery_rate=0.02,
)

feed = DataFeed(prices_df=crash_prices, signals_df=crash_signals)
engine = Engine(feed=feed, strategy=cb_strategy, config=config)
cb_result = engine.run()

# 未保护基准（信号相同，不启用断路器）。
unprotected = FixedSizeStrategy(size=0.30, entry_threshold=0.0, exit_threshold=0.0)
feed_base = DataFeed(prices_df=crash_prices, signals_df=crash_signals)
engine_base = Engine(feed=feed_base, strategy=unprotected, config=config)
base_result = engine_base.run()

cbm = cb_result.metrics
bm = base_result.metrics

# %% [markdown]
# **回撤断路器与未保护基准的比较**（信号相同；受保护策略达到警戒/暂停阈值后，仓位规则会有所不同）：

# %%
pl.DataFrame(
    {
        "metric": ["Total return (%)", "Sharpe ratio", "Max drawdown (%)", "Total trades"],
        "with_breaker": [
            float(cbm["total_return_pct"]),
            float(cbm["sharpe"]),
            float(cbm["max_drawdown_pct"]),
            float(cbm["num_trades"]),
        ],
        "unprotected": [
            float(bm["total_return_pct"]),
            float(bm["sharpe"]),
            float(bm["max_drawdown_pct"]),
            float(bm["num_trades"]),
        ],
    }
)

# %%
cb_trades = int(cbm["num_trades"])
base_trades = int(bm["num_trades"])
trade_reduction = 1 - cb_trades / base_trades
halt_bars = sum(np.isclose(value, 0.0) for value in cb_strategy.multiplier_history)
display(
    Markdown(
        f"The breaker completes **{cb_trades} closed trades**, versus **{base_trades}** for the "
        f"unprotected rule, a **{trade_reduction:.0%} reduction**. It blocks new entries on "
        f"**{halt_bars} bars** after the drawdown reaches the {cb_strategy.halt_threshold:.0%} "
        f"halt threshold. Maximum drawdown is **{cbm['max_drawdown_pct']:.2f}%** with the breaker "
        f"and **{bm['max_drawdown_pct']:.2f}%** without it because the first crash leg occurs "
        "while the protected strategy already holds a position."
    )
)

# %% [markdown]
# <a id="visualize-circuit-breaker-behavior"></a>
#
# ### 可视化断路器行为
#
# 核心图示：回撤区间及其对应的仓位乘数。

# %%
# 准备断路器可视化数据和权益轨迹。
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    dates = (
        crash_prices.filter(pl.col("symbol") == CRASH_SYMBOL)
        .sort("timestamp")["timestamp"]
        .to_list()
    )
    n = min(len(dates), len(cb_strategy.multiplier_history))

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=["Portfolio Equity", "Drawdown (%)", "Sizing Multiplier"],
    )

# %% [markdown]
# 第一个面板比较受保护与未受保护的账户价值。

# %%
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    eq = cb_result.to_equity_dataframe()
    fig.add_trace(
        go.Scatter(
            x=eq["timestamp"].to_list(),
            y=eq["equity"].to_list(),
            name="Equity (Protected)",
            line=dict(color=COLORS["blue"]),
        ),
        row=1,
        col=1,
    )

    eq_base = base_result.to_equity_dataframe()
    fig.add_trace(
        go.Scatter(
            x=eq_base["timestamp"].to_list(),
            y=eq_base["equity"].to_list(),
            name="Equity (Unprotected)",
            line=dict(color=COLORS["neutral"], dash="dash"),
        ),
        row=1,
        col=1,
    )

# %%
# 添加回撤曲线和阈值线。
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    dd_pct = [-d * 100 for d in cb_strategy.drawdown_history[:n]]
    fig.add_trace(
        go.Scatter(
            x=dates[:n],
            y=dd_pct,
            name="Drawdown",
            fill="tozeroy",
            line=dict(color=COLORS["negative"]),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=-100 * cb_strategy.caution_threshold,
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=f"Caution ({cb_strategy.caution_threshold:.0%})",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=-100 * cb_strategy.halt_threshold,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text=f"Halt ({cb_strategy.halt_threshold:.0%})",
        row=2,
        col=1,
    )

# %% [markdown]
# 最后一个面板展示递归敞口控制的变化。

# %%
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    fig.add_trace(
        go.Scatter(
            x=dates[:n],
            y=cb_strategy.multiplier_history[:n],
            name="Sizing Multiplier",
            line=dict(color=COLORS["positive"]),
        ),
        row=3,
        col=1,
    )

# %%
# 添加阈值参考线并显示图表。
if cb_strategy.multiplier_history and cb_strategy.drawdown_history:
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"], row=3, col=1)
    fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=3, col=1)

    fig.update_layout(
        height=800,
        title=(
            "Equity, drawdown and sizing multiplier under the circuit breaker"
            "<br><sup>SPY, protected and unprotected rules; full teaching sample</sup>"
        ),
    )
    fig.update_yaxes(title_text="Portfolio Value (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", range=[min(dd_pct) * 1.1, 0], row=2, col=1)
    fig.update_yaxes(title_text="Target Multiplier", range=[-0.05, 1.05], row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    show_plotly_with_alt(
        fig,
        (
            "Three stacked panels on a shared date axis. The top panel holds two equity curves "
            "built from the same signals, one with the circuit breaker active and one without, so "
            "the only difference between them is the breaker. The middle panel is the protected "
            "rule's drawdown as a negative percentage below zero, against dashed lines at the "
            "caution and halt thresholds drawn with the same sign; the breaker itself compares a "
            "positive loss fraction internally, and the panel negates it so losses read downward. "
            "The bottom panel is the sizing multiplier the breaker applies, which is the mechanism "
            "connecting the other two panels."
        ),
    )

# %% [markdown]
# **关键观察**：只限制新开仓的断路器无法弥补已开仓位的亏损。本次运行在回撤超过暂停阈值后退出至现金；此后权益无法自行恢复，因此规则会一直保持暂停。生产策略需要明确的重置、外部注资或重新入场协议。这里的启示是未来操作依赖已实现的投资组合状态，而不是断路器会自动提升收益。

# %% [markdown]
# <a id="summary-when-sequential-state-helps"></a>
#
# ## 总结：顺序状态何时有用
#
# | 模式 | 静态数组形式 | 顺序引擎 | 原因 |
# |------|------------|----------|------|
# | 根据交易信号入场、出场 | 直接明了 | 也可实现 | 决策只依赖可观测数据 |
# | 等权再平衡 | 直接明了 | 也可实现 | 协议固定后即可确定目标权重 |
# | 仓位随已实现 P&L 自适应 | 递归实现，不够直接 | 自然适用 | 仓位规模取决于先前已实现的结果 |
# | 跨资产协调资金 | 可以实现，但簿记繁杂 | 自然适用 | 成交、现金和保证金会使多条腿相互关联 |
# | 依赖权益路径的行为 | 递归实现，不够直接 | 自然适用 | 权益与仓位规模共同演变 |
# | 响应式订单管理 | 无法用固定矩阵表示 | 自然适用 | 成交会触发新的条件订单 |
# | 金字塔加仓（条件入场） | 无法用固定矩阵表示 | 自然适用 | 第 N 次入场取决于之前的入场 |
#
# **经验法则**：如果完整交易协议可以预先计算为对齐数组，就使用基于数组的流程。如果后续操作依赖可变的投资组合状态，显式的顺序模拟通常更清晰、更安全。
#
# <a id="additional-patterns"></a>
#
# ## 其他模式
#
# 该库的 `examples/stateful_strategies.py` 中还包含两个此处未展示的模式：
#
# - **金字塔加仓**：当未实现 P&L 达到阈值时，向已有盈利的仓位追加头寸。
# - **网格交易**：响应式限价单管理，每次成交都会在相邻价格水平触发新订单。
#
# 所有五种模式的代码、说明和测试指南，请参阅 [有状态策略用户指南](https://github.com/stefan-jansen/ml4t-backtest/blob/main/docs/user-guide/stateful-strategies.md)。
#
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **基于数组的回测速度快，因为它们处理预先计算好的数组**，并可自然扩展到参数网格；但状态空间增大时也会占用大量内存。
#
# 2. **关键问题并非抽象地讨论“向量化还是事件驱动”。**真正要问的是：交易协议能否在执行前固定，还是后续操作取决于不断变化的状态。
#
# 3. **顺序模拟通常更自然地描述交易过程。**它保留了观察、更新状态、采取行动和处理结果的循环，而不是将这些状态转换隐藏在数组对齐之中。
#
# 4. **当成交、已实现 P&L、权益**或跨资产协调会反馈到未来决策时，顺序模拟就很有价值。
#
# 5. **这些示例是建模模式，不是对库能力的普遍限制。**重点是让状态依赖关系变得可见、可检查。
#
# **下一步**：第 19 章会在生产风险管理中应用这些模式。
# **教材**：第 16.3 节讨论速度与保真度之间的权衡，以及有状态策略为何最适合用事件驱动模拟表达。
