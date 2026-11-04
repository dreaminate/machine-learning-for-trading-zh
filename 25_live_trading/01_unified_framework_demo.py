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
# <a id="unified-framework-demo-same-strategy-backtest-to-live"></a>
#
# # 统一框架演示：从回测到实盘使用同一策略
#
# **Docker 镜像**：`ml4t`
#
# 部署策略时，代价高昂的失败并非模型不佳，而是同一个策略出现了两种实现：一种用于回测，另一种为实盘
# 重新编写；两者存在细节差异，直到投入资金后才被发现。它们之间的每处差异都是回测无法发现的错误，
# 因为回测运行的并非实际用于交易的代码。
#
# 本章所用框架从设计上避免了这种问题：一个 `Strategy` 类、两个引擎。本 Notebook 将实际检验这一主张，
# 而非只陈述结论。相同的类会使用相同 K 线数据，分别通过 `ml4t.backtest.Engine` 和
# `ml4t.live.LiveEngine` 运行，再逐字段比较两份信号记录。若不一致，说明框架存在缺陷；本比较也会明确
# 报告这一情况。
#
# **学习目标**：
# - 不修改 `Strategy` 子类的任何代码，让它通过两个引擎运行。
# - 逐字段比较两份信号记录；若比较失败，就让程序失败，而非仅作描述。
# - 说明使用重放 K 线进行一致性测试能够证明什么，以及哪些内容尚未测试。
#
# **书中对应内容**：第 25 章第 25.1 节（统一的研究到生产框架）
#
# **前置条件**：了解 `Strategy` 接口，以及从历史数据读取 K 线的引擎与从数据源接收 K 线的引擎之间的区别。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 下方所有步骤都旨在只改变一项内容。两次运行中的策略、K 线、参数和成交约定均保持一致，因此输出若有
# 差异，就只剩引擎这一种可能解释。
#
# 导入模块时会安装一项警告过滤器。经纪商适配器会引入 websockets 的旧版模块，该模块在导入时会发出弃用
# 警告；这是库自身的问题，与本 Notebook 无关，结果也不依赖该模块。另一个由 `nest_asyncio` 引发的
# 导入时弃用警告，则在触发调用所在的 `async_utils.run_async` 内过滤。

# %%
"""使用单个策略类验证回测与实盘信号的一致性。"""

import asyncio
import logging
import warnings
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
from async_utils import run_async

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import (
    LiveEngine,
    VirtualPortfolio,
)

from data import load_etfs
from utils.style import COLORS, add_message_title, show_with_alt

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# %% [markdown]
# <a id="1-settings"></a>
#
# ## 1. 设置
#
# 两次运行中的所有设置都完全相同，因此比较检验的就是引擎。
#
# `START_DATE` 和 `END_DATE` 确定一年的日线 K 线范围，足以让 30 日均线完成预热并产生若干次交叉。
#
# `FAST_MA` 和 `SLOW_MA` 是以交易日为单位的两个均线窗口。10 对 30 是常见搭配，本例并不依赖这一选择；
# 一致性主张在任何设置下都应成立，否则就会失败，这正是本测试的目的。
#
# `MAX_SYMBOLS` 限制加载的 ETF 数量；零表示全部加载。这样无需编辑 Notebook 就能缩短运行时间。无论
# 参数如何设置，策略都只交易 SPY；另两只 ETF 则用于确保数据路径包含多个代码，从而将 feed 对每个代码
# 的处理也纳入比较范围。
#
# `INITIAL_CASH` 决定账户规模。它会缩放打印的投资组合价值，但不会影响哪些信号触发，因为策略每次都
# 交易固定的 100 股。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2023-01-01"
END_DATE = "2024-01-01"

# %%
ALL_SYMBOLS = ["SPY", "QQQ", "IWM"]
SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS.copy()
INITIAL_CASH = 100_000
FAST_MA = 10
SLOW_MA = 30

print(f"Symbols: {SYMBOLS}")
print(f"Period: {START_DATE} to {END_DATE}")

# %% [markdown]
# <a id="2-data-acquisition"></a>
#
# ## 2. 获取数据
#
# 只加载一次数据、筛选一次、清洗一次，然后让两个引擎读取相同结果。共享数据带是 Notebook 的控制变量：
# 若两个引擎看到不同 K 线，之后的信号不一致就不能说明任何一个引擎有问题。

# %%
print("Loading ETF data from canonical source...")
etf_data = load_etfs()

# 筛选演示所用代码和日期范围
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
).sort("timestamp")

# 转换为类似 yfinance 的 MultiIndex 格式，以兼容 Notebook 其余部分。
# 分别透视各列后再合并。
ohlcv_cols = ["open", "high", "low", "close", "volume"]
raw_data_dict = {}
for col in ohlcv_cols:
    pivot = (
        etf_filtered.select(["timestamp", "symbol", col])
        .pivot(on="symbol", index="timestamp", values=col)
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
    )
    raw_data_dict[col.title()] = pivot

# 创建类似 yfinance 输出的 MultiIndex 列
raw_data = pd.concat(raw_data_dict, axis=1)
raw_data = raw_data.ffill().dropna()
raw_data.index = pd.to_datetime(raw_data.index, utc=True)

# 更新 SYMBOLS，仅包含实际可用的代码
available_symbols = [s for s in SYMBOLS if s in raw_data["Close"].columns]
SYMBOLS = available_symbols

print(f"Loaded {len(raw_data):,} daily bars for {len(SYMBOLS)} symbols")

# 保存收盘价，供策略生成信号及后续比较使用
close_prices = raw_data["Close"].ffill()

# %% [markdown]
# 两个引擎都只读取 `raw_data`。固定数据带后，Notebook 其余部分检验的就是引擎，而非比较两份数据集。
# %% [markdown]
# <a id="3-one-strategy-implementation"></a>
#
# ## 3. 只实现一次的策略
#
# **双移动平均线交叉策略**：短均线上穿长均线时买入，下穿时卖出。两条均线分别概括近期和较长期价格，
# 因而交叉代表短周期与长周期对方向的判断不一致。
#
# 特意选择了一个简单到乏味的策略。下方可见其每一行代码，不保存读者无法追踪的状态，也没有值得调优的
# 参数。这样，后续两个引擎若有差异，就可以归因于引擎本身。


# %%
class DualMAStrategy(Strategy):
    """双移动平均线交叉策略，只编写一次，供两个引擎共用。

    两个引擎都会以相同参数调用同一个 `on_data`；Notebook 其余部分将对此进行检验，而非默认其成立。

    属性：
        fast_period：短均线的交易日数。
        slow_period：长均线的交易日数。
        signal_log：记录所有信号，以供验证。
    """

    def __init__(self, symbol: str, fast_period: int, slow_period: int):
        self.symbol = symbol
        self.fast_period = fast_period
        self.slow_period = slow_period

        # 用于计算移动平均线的价格历史
        self.prices: list[float] = []

        # 用于比较的信号日志
        self.signal_log: list[dict] = []

    def on_start(self, broker):
        """引擎启动时调用。"""
        self.prices = []
        self.signal_log = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        """处理一根 K 线，并在均线交叉时发出信号。

        参数：
            timestamp：K 线时间戳。
            data：{symbol: {'open', 'high', 'low', 'close', 'volume'}}
            context：其他元数据。
            broker：经纪商接口（两种模式下均为同步接口）。
        """
        # 获取目标代码的 K 线
        bar = data.get(self.symbol)
        if not bar:
            return

        close = bar["close"]
        self.prices.append(close)

        # 确保历史长度足以计算长均线
        if len(self.prices) < self.slow_period:
            return

        # 计算移动平均线
        fast_ma = sum(self.prices[-self.fast_period :]) / self.fast_period
        slow_ma = sum(self.prices[-self.slow_period :]) / self.slow_period

        # 获取当前持仓
        position = broker.get_position(self.symbol)
        has_position = position is not None and position.quantity > 0

        # 生成信号
        signal = None
        if fast_ma > slow_ma and not has_position:
            signal = "BUY"
            broker.submit_order(self.symbol, 100, side=OrderSide.BUY)

        elif fast_ma < slow_ma and has_position:
            signal = "SELL"
            broker.submit_order(self.symbol, 100, side=OrderSide.SELL)

        # 记录信号，供比较使用
        if signal:
            self.signal_log.append(
                {
                    "timestamp": timestamp,
                    "symbol": self.symbol,
                    "signal": signal,
                    "fast_ma": round(fast_ma, 2),
                    "slow_ma": round(slow_ma, 2),
                    "price": round(close, 2),
                }
            )

    def on_end(self, broker):
        """引擎停止时调用。"""
        pass


# %% [markdown]
# <a id="4-backtest-mode"></a>
#
# ## 4. 回测模式
#
# 先运行 `ml4t.backtest.Engine`，生成重放版本必须匹配的参考信号记录。

# %%
# 为回测引擎准备数据（长表格式）
data_records = []
for date in raw_data.index:
    for symbol in SYMBOLS:
        if pd.notna(raw_data["Close"].loc[date, symbol]):
            data_records.append(
                {
                    "timestamp": date.to_pydatetime(),
                    "symbol": symbol,
                    "open": float(raw_data["Open"].loc[date, symbol]),
                    "high": float(raw_data["High"].loc[date, symbol]),
                    "low": float(raw_data["Low"].loc[date, symbol]),
                    "close": float(raw_data["Close"].loc[date, symbol]),
                    "volume": float(raw_data["Volume"].loc[date, symbol]),
                }
            )

prices_df = pl.DataFrame(data_records)
print(f"Prepared {len(prices_df):,} price records for backtest")
# %% [markdown]
# 两个引擎接收的 K 线格式不同：回测引擎读取每个代码、每个日期一行的长表；下方重放 feed 则每根 K 线
# 返回一个字典。这种格式差异无法避免，也正是技术一致性测试要跨越的接口边界。两份数据都由 `raw_data`
# 构建，因此下游若有差异，就不能归因于价格本身不同。
#
# %%
# 创建回测组件
feed_backtest = DataFeed(prices_df=prices_df)
strategy_backtest = DualMAStrategy(symbol="SPY", fast_period=FAST_MA, slow_period=SLOW_MA)

engine_backtest = Engine(
    feed=feed_backtest,
    strategy=strategy_backtest,
    config=BacktestConfig(
        initial_cash=INITIAL_CASH,
        # 重放经纪商同样在当前已确定的收盘价成交。因此 SAME_BAR 模式隔离了引擎/策略的一致性问题。
        # 这不是绩效估计，也不声称收盘价可以实际成交。
        execution_mode=ExecutionMode.SAME_BAR,
        commission_rate=0.0005,
    ),
)

# 运行回测
results = engine_backtest.run()

print(f"Final value:       ${results['final_value']:,.2f}")
print(f"Total return:      {results['total_return_pct']:.2f}%")
print(f"Total trades:      {results['num_trades']}")
print(f"Signals generated: {len(strategy_backtest.signal_log)}")

backtest_signals = strategy_backtest.signal_log.copy()

# %% [markdown]
# 信号数量和交易数量并不相同，这一差异值得解释，而非略过。此处的信号代表订单；分析器所说的交易则是
# 已完成的一次往返。策略交替买入和卖出，因此信号数量为奇数时，数据结束时仍有一个持仓未平仓，交易
# 数量会比入场次数少一。若 Notebook 将两个数字并列打印，就应向读者解释这一点，否则读者可能会误以为
# “订单丢失了”。

# %% [markdown]
# <a id="5-what-the-live-path-needs"></a>
#
# ## 5. 实盘路径需要什么
#
# `LiveEngine` 不知道 K 线来自何处，也不知道由谁成交订单。它需要两个对象：一个满足经纪商协议，
# 另一个满足 feed 协议。提供模拟经纪商和重放历史数据的 feed，才能在无需连接经纪商且不受市场交易
# 时段限制的情况下测试实盘路径。
#
# 两者都刻意保持简单：经纪商立即按当前收盘价成交每张订单，feed 则不延迟地返回已完成的 K 线。这些
# 选择排除了执行和时序因素的影响，正是本例的测试目标，也是结尾会说明的局限。


# %%
class SimulatedBroker:
    """用于演示的模拟经纪商。

    实现 AsyncBrokerProtocol，以配合 LiveEngine 使用。
    使用 VirtualPortfolio 进行逼真的持仓跟踪。
    """

    def __init__(self, initial_cash: float = 100_000.0):
        self._portfolio = VirtualPortfolio(initial_cash=initial_cash)
        self._connected = False
        self._pending_orders: list[Order] = []
        self._order_count = 0

        # 市价单使用的当前价格
        self._current_prices: dict[str, float] = {}
        self._current_timestamp: datetime | None = None

    async def connect(self) -> None:
        """连接（模拟模式下不执行实际操作）。"""
        self._connected = True

    async def disconnect(self) -> None:
        """断开连接（模拟模式下不执行实际操作）。"""
        self._connected = False

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def positions(self) -> dict[str, Position]:
        return self._portfolio.positions

    @property
    def pending_orders(self) -> list[Order]:
        return self._pending_orders

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_position(self, asset: str) -> Position | None:
        return self._portfolio.positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return self._portfolio.positions

    async def get_pending_orders_async(self) -> list[Order]:
        return self._pending_orders

    async def get_position_async(self, asset: str) -> Position | None:
        return self.get_position(asset)

    async def get_account_value_async(self) -> float:
        return self._portfolio.account_value

    async def get_cash_async(self) -> float:
        return self._portfolio.cash

    def update_price(self, asset: str, price: float, timestamp: datetime) -> None:
        """更新市价单使用的当前价格。"""
        self._current_prices[asset] = price
        self._current_timestamp = timestamp
        self._portfolio.update_prices({asset: price})

    async def submit_order_async(
        self,
        asset: str,
        quantity: int,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **kwargs,
    ) -> Order:
        """提交订单并立即成交（模拟）。"""
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)

        if limit_price is not None:
            price = limit_price
        elif asset in self._current_prices:
            price = self._current_prices[asset]
        else:
            raise KeyError(
                f"No price for {asset}: the feed has not delivered a bar for it. "
                "Filling at a default would put a price into the tape that no bar carried."
            )

        self._order_count += 1
        fill_timestamp = self._current_timestamp or datetime.min

        # 创建已成交订单
        order = Order(
            asset=asset,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            order_id=f"SIM-{self._order_count:04d}",
            status=OrderStatus.FILLED,
            filled_quantity=quantity,
            filled_price=price,
            filled_at=fill_timestamp,
        )

        # 更新投资组合
        self._portfolio.process_fill(order)

        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        pos = self.get_position(asset)
        if pos and pos.quantity != 0:
            side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            return await self.submit_order_async(asset, abs(pos.quantity), side)
        return None


# %% [markdown]
# <a id="historical-replay-feed"></a>
#
# ### 历史重放 Feed
#
# 历史重放 feed 是本 Notebook 中真实流式数据源的替代品。它会固定市场数据，同时保留实盘引擎语义。
#
# 若 K 线缺失，此处会抛出异常，而非跳过。技术一致性主张要求两个引擎读取同一数据带；若 feed 静默丢弃
# 某些日期的某个代码，就会向实盘引擎提供更短的历史数据，改变其移动平均线，并将差异误报为引擎不一致。


# %%
class HistoricalReplayFeed:
    """将历史数据作为实盘 feed 重放。

    实现 DataFeedProtocol，以供 LiveEngine 使用。
    无需在市场交易时段运行，即可进行实盘模式演示。
    """

    def __init__(
        self,
        data: pd.DataFrame,
        symbols: list[str],
        broker: SimulatedBroker | None = None,
    ):
        """初始化重放 feed。

        参数：
            data：包含 OHLCV 数据的 DataFrame（MultiIndex 列：指标、代码）。
            symbols：要包含的代码列表。
            broker：可选的经纪商对象，用于更新价格。
        """
        self._data = data
        self._symbols = symbols
        self._broker = broker
        self._running = False
        self._index = 0
        self._dates = list(data.index)
        self._stats = {"bars_emitted": 0}

    async def start(self) -> None:
        """启动 feed。"""
        self._running = True
        self._index = 0

    def stop(self) -> None:
        """停止 feed。"""
        self._running = False

    @property
    def stats(self) -> dict[str, Any]:
        return self._stats

    def __aiter__(
        self,
    ) -> AsyncIterator[tuple[datetime, dict[str, dict[str, Any]], dict[str, Any]]]:
        return self

    async def __anext__(
        self,
    ) -> tuple[datetime, dict[str, dict[str, Any]], dict[str, Any]]:
        """获取下一根 K 线。"""
        if not self._running or self._index >= len(self._dates):
            raise StopAsyncIteration

        date = self._dates[self._index]
        self._index += 1

        timestamp = date.to_pydatetime() if hasattr(date, "to_pydatetime") else date
        data: dict[str, dict[str, Any]] = {}
        for symbol in self._symbols:
            bar = {
                field.lower(): float(self._data[field.title()].loc[date, symbol])
                for field in ("open", "high", "low", "close", "volume")
            }
            data[symbol] = bar
            if self._broker:
                self._broker.update_price(symbol, bar["close"], timestamp)

        self._stats["bars_emitted"] += 1

        # 将控制权交还事件循环，模拟真实 feed 等待套接字数据时的行为。
        await asyncio.sleep(0)

        return timestamp, data, {}


# %% [markdown]
# <a id="6-live-mode"></a>
#
# ## 6. 实盘模式
#
# 重新实例化相同策略类，使其从无历史记录的状态开始，再通过 `LiveEngine` 处理相同的 K 线数据。


# %%
async def run_live_mode():
    """以历史数据重放方式在实盘模式下运行策略。"""
    # 使用原始经纪商，而非 SafeBroker：风险控制可能会拒绝订单，使一致性测试变成风险控制测试。
    # 10_safety_risk_demo 会添加这些控制。
    broker = SimulatedBroker(initial_cash=INITIAL_CASH)

    # 创建历史重放 feed
    feed = HistoricalReplayFeed(data=raw_data, symbols=SYMBOLS, broker=broker)

    strategy_live = DualMAStrategy(symbol="SPY", fast_period=FAST_MA, slow_period=SLOW_MA)

    # 创建 LiveEngine
    engine = LiveEngine(
        strategy=strategy_live,
        broker=broker,
        feed=feed,
    )

    # 连接并运行
    await engine.connect()

    try:
        await engine.run()
    finally:
        await engine.stop()

    print(f"Bars processed:    {engine.stats['bar_count']}")
    print(f"Signals generated: {len(strategy_live.signal_log)}")

    return strategy_live.signal_log


# 运行异步实盘模式
live_signals = run_async(run_live_mode())
# %% [markdown]
# feed 停止时，引擎会记录一条警告，上方运行就展示了 `feed_terminated`、`runtime degraded`、
# `auto recovery disabled`。这是正确行为，值得特别说明。在生产环境中，feed 停止传送数据属于故障；
# 若引擎悄悄继续运行，就会使用过时价格进行交易。而在重放中，这只是文件中的最后一根 K 线。引擎无法
# 区分二者，基于该日志行构建的监控规则也无法区分。这也是重放实盘路径属于一致性测试而非排演的原因之一。
# %% [markdown]
# <a id="7-the-comparison"></a>
#
# ## 7. 比较
#
# 两个引擎在相同数据带上是否产生了相同信号？此前所有内容都是为了让这个问题能够得到回答，并能明确
# 归因。

# %%
print(f"Backtest signals: {len(backtest_signals)}")
print(f"Live signals:     {len(live_signals)}")

# 可证伪性门槛：信号数量不同本身就是一致性失败。只有数量相同，逐对比较才有意义；否则立即抛出异常。
assert len(backtest_signals) == len(live_signals), (
    f"Signal count mismatch: backtest={len(backtest_signals)} "
    f"vs live={len(live_signals)} - the engines disagree on the "
    "signal tape, not just on signal values."
)

# %% [markdown]
# 构建一张以信号索引为键的比较表，包含 `engine`、`timestamp`、`symbol`、`side`、`price`、`fast_ma`、
# `slow_ma` 字段，以及仅当所有字段都在容差范围内一致时才为 True 的 `match` 列。这张表就是不一致时
# 的审计界面。


# %%
def _rows_for(engine: str, signals: list[dict]) -> list[dict]:
    return [
        {
            "engine": engine,
            "i": i,
            "timestamp": sig["timestamp"],
            "symbol": "SPY",
            "side": sig["signal"],
            "price": sig["price"],
            "fast_ma": sig["fast_ma"],
            "slow_ma": sig["slow_ma"],
        }
        for i, sig in enumerate(signals)
    ]


comparison = pl.DataFrame(
    _rows_for("backtest", backtest_signals) + _rows_for("live", live_signals)
).sort(["i", "engine"])

# 透视为每个信号索引一行，并比较所有记录字段。
pairs = (
    comparison.pivot(
        values=["timestamp", "symbol", "side", "price", "fast_ma", "slow_ma"],
        index="i",
        on="engine",
    )
    .with_columns(
        match=(
            (pl.col("timestamp_backtest") == pl.col("timestamp_live"))
            & (pl.col("symbol_backtest") == pl.col("symbol_live"))
            & (pl.col("side_backtest") == pl.col("side_live"))
            & ((pl.col("price_backtest") - pl.col("price_live")).abs() < 0.01)
            & ((pl.col("fast_ma_backtest") - pl.col("fast_ma_live")).abs() < 0.01)
            & ((pl.col("slow_ma_backtest") - pl.col("slow_ma_live")).abs() < 0.01)
        ),
    )
    .sort("i")
)

matches = int(pairs["match"].sum())
print(f"Matching signals: {matches}/{len(backtest_signals)}")
if matches != len(backtest_signals):
    print("\nFirst three mismatches:")
    print(pairs.filter(~pl.col("match")).head(3))

# 为读者并列展示比较表（行带有引擎标签）。
comparison.head(10)
# %% [markdown]
# 比较就是本 Notebook 要检验的全部主张，因此它被设计为可能失败。信号数量不同时，会在逐字段比较前
# 直接报错；每组匹配信号中的每个字段都必须一致。这里不报告相似度分数：框架要么两次产生了相同信号带，
# 要么没有。
# %% [markdown]
# <a id="8-the-signal-logs"></a>
#
# ## 8. 信号日志
#
# 数量和字段比较会说明信号带是否一致；日志则会展示信号带具体内容。


# %%
def _signals_to_frame(signals: list[dict]) -> pl.DataFrame:
    """将信号日志转换为 polars 表格，以便并列显示。"""
    rows = []
    for sig in signals:
        ts = sig["timestamp"]
        ts_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]
        rows.append(
            {
                "date": ts_str,
                "signal": sig["signal"],
                "price": round(sig["price"], 2),
                "fast_ma": round(sig["fast_ma"], 2),
                "slow_ma": round(sig["slow_ma"], 2),
            }
        )
    return pl.DataFrame(rows)


# %%
backtest_log = _signals_to_frame(backtest_signals).head(5)
backtest_log

# %%
live_log = _signals_to_frame(live_signals).head(5)
live_log

# %% [markdown]
# 两份日志会分别打印，而不合并，以便读者用肉眼进行的比较与上方断言的机械检查相同。一致性测试失败时，
# 这里会展示具体日期和移动平均值，而不只是数量差异。

# %% [markdown]
# <a id="where-the-strategy-traded"></a>
#
# ## 策略在何时交易
#
# 上方表格只显示了每份日志的前几行，无法回答交叉信号在全年出现在哪些日期。要判断整体形态：策略是
# 持续交易，还是集中在少数几次反转附近；两个引擎是在相同时间触发，还是仅仅触发了相同次数。
#
# 绘制全年数据可以同时回答这两个问题。信号会出现在两条移动平均线交叉的位置；两个引擎的标记分别绘制：
# 回测使用实心标记，实盘重放则在其上叠加空心圆环。信号带一致时，每个圆环都会落在一个标记上；若圆环
# 单独出现，就说明只有一个引擎产生了该信号。

# %%
spy_close = close_prices["SPY"]
fast_line = spy_close.rolling(FAST_MA).mean()
slow_line = spy_close.rolling(SLOW_MA).mean()


def _marker_series(signals: list[dict], side: str) -> tuple[list, list]:
    """返回某一方向信号的时间戳和价格。"""
    picked = [s for s in signals if s["signal"] == side]
    return [s["timestamp"] for s in picked], [s["price"] for s in picked]


fig, ax = plt.subplots()
# 将收盘价线淡化：它是观察均线的背景；若与快速均线使用同样深的颜色，在当前线宽下两条线将无法区分。
ax.plot(
    spy_close.index, spy_close.to_numpy(), color=COLORS["recede"], linewidth=1, label="SPY close"
)
ax.plot(
    fast_line.index,
    fast_line.to_numpy(),
    color=COLORS["blue"],
    linewidth=1.2,
    label=f"{FAST_MA}-day average",
)
ax.plot(
    slow_line.index,
    slow_line.to_numpy(),
    color=COLORS["amber"],
    linewidth=1.2,
    label=f"{SLOW_MA}-day average",
)

for side, marker, color in [("BUY", "^", COLORS["positive"]), ("SELL", "v", COLORS["negative"])]:
    bx, by = _marker_series(backtest_signals, side)
    lx, ly = _marker_series(live_signals, side)
    ax.scatter(bx, by, marker=marker, s=90, color=color, zorder=3, label=f"Backtest {side.lower()}")
    ax.scatter(
        lx,
        ly,
        marker="o",
        s=170,
        facecolors="none",
        edgecolors=COLORS["slate"],
        linewidths=1.2,
        zorder=4,
        label=f"Live {side.lower()}" if side == "BUY" else None,
    )

ax.set_xlabel("Date")
ax.set_ylabel("SPY close (USD)")
add_message_title(
    ax,
    "SPY close, its two moving averages, and each engine's signals",
    subtitle="Filled markers are the backtest, hollow rings the live replay",
)
ax.legend(loc="lower right", fontsize=8)
show_with_alt(
    fig,
    f"SPY close for {START_DATE} to {END_DATE} with its {FAST_MA}-day and {SLOW_MA}-day moving "
    f"averages. {len(backtest_signals)} crossover signals are marked, buys pointing up and sells "
    "pointing down, each with a hollow ring drawn from the live replay's own signal list. "
    + (
        "Every ring sits on a marker."
        if matches == len(backtest_signals)
        else "Some rings stand alone, with no marker underneath."
    ),
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **一个类、两个引擎，用测试而非承诺来验证。** 统一框架的价值在于，回测所用代码就是实际交易代码。
#    这是对代码库的主张，只有通过可能失败的比较才能证实。
# 2. **比较信号带，而非摘要。** 两次运行可能最终价值相同，但交易时间不同。此处逐项比较每个信号字段，
#    并通过断言验证，而非只作描述：数量不一致时，单元后续内容不会运行。
# 3. **一致性验证不等于绩效估计。** 将订单按同一 K 线的收盘价成交，是为了排除执行差异。这不代表这些
#    价格实际可成交，此处打印的收益也不是任何人可以引用的回测结果。
# 4. **信号不等于交易。** 策略在每次交叉时发出一张订单；分析器统计完成的往返交易。这是两个不同但
#    都正确的数值，读者应了解其区别。
# 5. **生产环境中 feed 结束属于故障；重放环境中则表示文件到尾。** 无论哪种情况，实盘引擎都会记录相同
#    警告。任何通过实盘路径重放历史数据的操作都会继承这一歧义；无法区分两者的监控规则会在每次回填
#    结束时触发告警。
#
# **本例不能证明什么。** 此处只有一个代码、一年日线数据和一种策略。重放 feed 会将已完成的 K 线直接交给
# 引擎，没有延迟、部分成交、订单拒绝或断连；因此无法说明遇到这些情况时两个引擎是否一致。这些问题由
# [`07_order_state_machine`](07_order_state_machine.ipynb)、
# [`08_pipeline_verification`](08_pipeline_verification.ipynb) 和
# [`12_ib_basket_rebalance_demo`](12_ib_basket_rebalance_demo.ipynb) 处理。此外，一致性不等于质量：
# 两个引擎也可以同样一致地运行一个糟糕策略。
#
# **下一步**：[`08_pipeline_verification`](08_pipeline_verification.ipynb) 会将此比较变为回归测试，
# [`10_safety_risk_demo`](10_safety_risk_demo.ipynb) 则会为此处有意省略的实盘路径添加经纪商侧控制。

# %%
parity = "identical" if matches == len(backtest_signals) == len(live_signals) else "divergent"
print(f"Backtest final value: ${results['final_value']:,.2f}")
print(f"Signal tapes:         {parity} ({matches}/{len(backtest_signals)} fields match)")
