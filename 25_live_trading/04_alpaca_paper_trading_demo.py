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
# <a id="alpaca-paper-trading-demo"></a>
#
# # Alpaca 模拟交易演示
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 25 章第 25.3 节（接入 Alpaca）
#
# [`03_ib_paper_trading_demo`](03_ib_paper_trading_demo.ipynb) 将相同策略接入了 Interactive Brokers。
# 本 Notebook 则将其接入 Alpaca，有趣之处在于变化很少：经纪商类和 feed 类不同，但 `Strategy`、影子
# 模式和订单日志都相同。两个经纪商的差异在于接入成本，而非策略需要了解的内容。
#
# 默认情况下，即使没有 Alpaca 账户也可以运行。离线路径使用模拟经纪商处理确定性 K 线，因此本 Notebook
# 可在持续集成环境中执行，也方便没有注册账户的读者阅读。该路径关于策略接口的演示是真实的；关于 Alpaca
# 本身的演示则不是，Notebook 会在每一步明确区分两者。
#
# **学习目标**
# - 在策略连接经纪商前检查环境、SDK 和账户状态，并将其分别视为独立门槛。
# - 以影子模式包装策略，使订单仅被记录而不会发送出去。
# - 经纪商使用模拟实现时，区分一次运行实际证明了什么，以及它仅仅演练了什么。
#
# **前置条件**：参阅 [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 了解共用的
# `Strategy` 接口。只有运行默认关闭的实时路径时，才需要 Alpaca 模拟账户及 `ALPACA_API_KEY` /
# `ALPACA_SECRET_KEY`。

# %%
"""通过影子模式风险控制将 ml4t 策略接入 Alpaca。"""

import asyncio
import logging
import os
import warnings
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from async_utils import run_async
from ml4t.backtest import OrderSide, Strategy

from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds

# 经纪商适配器会导入已弃用的 websockets 旧版模块，因此必须在导入之前安装过滤器。这属于库自身的问题，
# 与本 Notebook 无关，结果也不依赖该模块。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

# alpaca-py 是可选经纪商 SDK；模拟路径无需安装它也能运行。本 try/except 是 Notebook 中唯一的可选导入。
HAS_ALPACA_SDK = False
try:
    import alpaca  # noqa: F401
    from alpaca.trading.client import TradingClient
    from ml4t.live import AlpacaBroker, AlpacaDataFeed, LiveEngine, LiveRiskConfig
    from ml4t.live.safety import SafeBroker

    HAS_ALPACA_SDK = True
except ImportError:
    pass

# 为本 Notebook 单独配置日志记录器，而不修改根记录器：导入的库一旦附加日志处理器，basicConfig 就不会
# 执行任何操作；重新配置根记录器要么无效，要么会令每行日志重复打印两次。
logger = logging.getLogger("alpaca_paper_demo")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(_handler)
logging.getLogger("alpaca").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

if HAS_ALPACA_SDK:
    print("[OK] ml4t.live Alpaca components imported")
else:
    print("Alpaca SDK not installed (uv add alpaca-py); running simulation only")

# %% tags=["parameters"]
DEMO_DURATION_SECONDS = 60
MAX_SYMBOLS = 0
SIMULATION_STEPS = 10
LIVE_FEED = 0  # 显式启用选项；默认离线执行，不涉及真实下单
SEED = 42

# %% [markdown]
# 首先处理一个环境覆盖项。Alpaca WebSocket 循环与无界面 Notebook 执行器安装的嵌套事件循环不兼容：
# `asyncio.wait_for` 无法可靠取消内部流式任务，因此无人值守运行可能超过时长限制，无法结束。检测到该
# 执行器后，会关闭实时 feed 并运行模拟路径。交互式 Jupyter 会话不受影响。
#
# 在无法监督自身的环境中强制使用安全路径是合理默认值；运行输出也会明确报告这一点，而不会静默切换分支。

# %%
if os.environ.get("ML4T_HEADLESS_PAPERMILL") == "1":
    LIVE_FEED = 0
    print("Headless papermill detected: LIVE_FEED disabled, simulated path will run")

set_global_seeds(SEED)

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
PAPER_TRADING = True

ALL_SYMBOLS = ["SPY", "QQQ", "IWM"]
SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS.copy()

# %% [markdown]
# <a id="1-credential-verification"></a>
#
# ## 1. 验证凭据
#
# Alpaca 使用 API 密钥进行身份验证。模拟交易需要：
# - 在 https://alpaca.markets 注册账户。
# - 在控制面板生成 API 密钥。
# - 设置环境变量（切勿硬编码！）


# %%
def verify_credentials():
    """检查 API 凭据和 SDK 是否可用。"""
    if not HAS_ALPACA_SDK:
        print("\n" + "=" * 60)
        print("ALPACA SDK NOT INSTALLED")
        print("=" * 60)
        print("\nTo connect to Alpaca, install the SDK:")
        print("   uv add alpaca-py")
        print("\nRunning in DEMO MODE with simulated broker...")
        return False

    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        print("\n" + "=" * 60)
        print("ALPACA CREDENTIALS NOT FOUND")
        print("=" * 60)
        print("\nTo run this notebook with real Alpaca connection:")
        print("1. Create an Alpaca account at https://alpaca.markets")
        print("2. Generate API keys in the dashboard")
        print("3. Set environment variables:")
        print("   export ALPACA_API_KEY='PKXXXXXXXX'")
        print("   export ALPACA_SECRET_KEY='xxxxxxxxxx'")
        print("\nRunning in DEMO MODE with simulated broker...")
        return False

    print("\n" + "=" * 60)
    print("ALPACA CREDENTIALS VERIFIED")
    print("=" * 60)
    print(f"Paper Trading: {'YES' if PAPER_TRADING else 'NO (LIVE!)'}")
    return True


HAS_CREDENTIALS = verify_credentials()

# %% [markdown]
# **发现**：凭据门槛明确区分缺少 SDK 和缺少密钥，使 Notebook 在接触经纪商连接之前就能确认执行模式。
#
# **交易含义**：实盘 Notebook 不应隐瞒当前处于已认证、影子模式还是完全模拟状态，因为这一状态决定了
# 下游每项操作的运行风险。
#
# %% [markdown]
# <a id="2-connect-to-alpaca"></a>
#
# ## 2. 连接 Alpaca
#
# AlpacaBroker 类负责：
# - 通过 REST API 处理订单和账户信息。
# - 通过 WebSocket 获取实时订单更新。
# - 自动同步持仓和订单。


# %%
def get_alpaca_account_snapshot():
    """获取账户快照，但不启动经纪商的流式会话。"""
    if not HAS_CREDENTIALS:
        return None, None, None, None

    print("\n" + "=" * 60)
    print("CONNECTING TO ALPACA")
    print("=" * 60)

    trading_client = TradingClient(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=PAPER_TRADING,
    )
    account = trading_client.get_account()
    raw_positions = trading_client.get_all_positions()

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=PAPER_TRADING,
    )

    print("\nConnected to Alpaca")
    print(f"   Paper Trading: {'YES' if PAPER_TRADING else 'NO'}")

    nlv = float(account.equity)
    cash = float(account.cash)

    print("\nACCOUNT READINESS")
    print("   Account values received: [OK]")

    # 获取持仓
    positions = {
        position.symbol: {
            "quantity": float(position.qty),
            "entry_price": float(position.avg_entry_price),
            "current_price": float(position.current_price or position.avg_entry_price),
        }
        for position in raw_positions
    }
    print(f"   Open positions received: {len(positions)}")

    return broker, nlv, cash, positions


# 建立连接
if LIVE_FEED and HAS_CREDENTIALS and HAS_ALPACA_SDK:
    try:
        broker, nlv, cash, positions = get_alpaca_account_snapshot()
    except Exception as e:
        print(f"\nConnection failed: {e}")
        print("\nTroubleshooting:")
        print("1. Are your API keys correct?")
        print("2. Is your account enabled for paper trading?")
        print("3. Check https://status.alpaca.markets for outages")
        raise RuntimeError("Alpaca paper session unavailable") from e
else:
    broker = None
    print("Offline mode selected; no Alpaca account request was made.")

# %% [markdown]
# **发现**：账户摘要确认经纪商适配器提供了策略在后续会话中依赖的现金、权益和持仓状态。
#
# **交易含义**：实盘策略在开始监听市场数据前，应始终验证经纪商快照状态合理；否则，即使信号正确，也可能
# 基于陈旧持仓执行。
#
# %% [markdown]
# <a id="3-etf-momentum-strategy"></a>
#
# ## 3. ETF 动量策略
#
# 此策略与回测中使用的策略**完全相同**。它使用 ETF 案例中的 SPY、QQQ 和 IWM。


# %%
class ETFMomentumStrategy(Strategy):
    """用于实盘交易的 ETF 动量策略。

    跟踪各 ETF 的 5 日动量，并在动量穿越阈值时生成信号。

    这与回测中使用的代码完全相同，实盘无需修改！
    """

    def __init__(self, lookback: int = 5, threshold: float = 0.02, position_size: int = 10):
        self.lookback = lookback
        self.threshold = threshold
        self.position_size = position_size
        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []

    def on_start(self, broker):
        """引擎启动时调用。"""
        logger.info(f"Strategy started: ETFMomentum(lookback={self.lookback})")
        for symbol in SYMBOLS:
            self.prices[symbol] = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        """每根 K 线都会调用。

        参数：
            timestamp：K 线时间戳。
            data：{symbol: {'open', 'high', 'low', 'close', 'volume'}}。
            context：其他元数据（vwap、trade_count 等）。
            broker：经纪商实例（同步接口）。
        """
        for symbol, bar in data.items():
            if symbol not in self.prices:
                self.prices[symbol] = []

            close = bar["close"]
            self.prices[symbol].append(close)

            # 计算动量
            if len(self.prices[symbol]) > self.lookback:
                old_price = self.prices[symbol][-self.lookback - 1]
                momentum = (close - old_price) / old_price

                # 获取当前持仓
                position = broker.get_position(symbol)
                has_position = position is not None and position.quantity > 0

                # 生成信号
                if momentum > self.threshold and not has_position:
                    signal = {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "BUY",
                        "momentum": momentum,
                        "price": close,
                    }
                    self.signals.append(signal)
                    logger.info(f"BUY {symbol}: Momentum {momentum:.2%} > {self.threshold:.2%}")
                    broker.submit_order(symbol, self.position_size, side=OrderSide.BUY)

                elif momentum < -self.threshold and has_position:
                    signal = {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "SELL",
                        "momentum": momentum,
                        "price": close,
                    }
                    self.signals.append(signal)
                    logger.info(f"SELL {symbol}: Momentum {momentum:.2%} < -{self.threshold:.2%}")
                    broker.submit_order(symbol, self.position_size, side=OrderSide.SELL)

    def on_end(self, broker):
        """引擎停止时调用。"""
        logger.info(f"Strategy ended. Signals generated: {len(self.signals)}")


# %% [markdown]
# <a id="structured-signal-and-order-log"></a>
#
# ### 结构化信号和订单日志
#
# 实时和模拟路径都会将信号和订单意图累积到 Polars 表格中，使审阅者能够以相同格式检查策略每一步的
# 决策，无论使用 Alpaca 还是 Notebook 内的模拟经纪商。


# %%
def signals_to_frame(signals: list[dict]) -> pl.DataFrame:
    """将策略信号累积器渲染为 Polars 表格以供显示。"""
    if not signals:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime,
                "symbol": pl.String,
                "action": pl.String,
                "momentum": pl.Float64,
                "price": pl.Float64,
            }
        )
    return pl.DataFrame(signals)


# %% [markdown]
# <a id="4-safe-broker-configuration"></a>
#
# ## 4. SafeBroker 配置
#
# 实盘运行前，使用 `SafeBroker` 包装经纪商，提供以下能力：
# - 影子模式（仅处理虚拟订单）。
# - 仓位限制。
# - 订单速率限制。
# - 熔断开关。


# %%
def create_safe_broker(underlying_broker):
    """根据风险配置创建 SafeBroker。"""
    risk_state_path = get_output_dir(25, "alpaca_paper_demo") / "risk_state.json"
    risk_config = LiveRiskConfig(
        shadow_mode=True,  # 关键设置：仅提交虚拟订单！
        max_position_value=50_000.0,
        max_order_value=10_000.0,
        max_orders_per_minute=10,
        dedup_window_seconds=0.0,  # 演示时禁用
        state_file=str(risk_state_path),
    )

    safe_broker = SafeBroker(underlying_broker, risk_config)

    print("\n" + "=" * 60)
    print("RISK CONFIGURATION (SHADOW MODE)")
    print("=" * 60)
    print("   Shadow Mode: ENABLED (no real orders)")
    print(f"   Max Position Value: ${risk_config.max_position_value:,.0f}")
    print(f"   Max Order Value: ${risk_config.max_order_value:,.0f}")
    print(f"   Rate Limit: {risk_config.max_orders_per_minute}/minute")
    print(f"   Risk State: {display_path(risk_state_path)}")

    return safe_broker, risk_config


# %% [markdown]
# **发现**：风险配置打印信息会在实时 feed 开始发送数据前，明确显示影子模式和风险敞口限制。
#
# **交易含义**：经纪商包装器应明确展示启用的限制，因为实盘部署是否安全，取决于运行时实际启用的控制。
#
# %% [markdown]
# <a id="5-real-time-data-feed"></a>
#
# ## 5. 实时数据 Feed
#
# AlpacaDataFeed 会订阅实时市场数据：
# - **bars**：OHLCV 聚合数据（默认 1 分钟）。
# - **quotes**：含数量的买价/卖价。
# - **trades**：逐笔交易。
#
# 数据来源：
# - **IEX**：免费，部分标的的行情延迟 15 分钟。
# - **SIP**：付费，提供所有交易所的实时行情。


# %% [markdown]
# <a id="simulated-path-flat-dict-portfolio"></a>
#
# ### 模拟路径：扁平字典投资组合
#
# 缺少凭据或 SDK 时，演示会使用 Notebook 内的简易经纪商。投资组合采用扁平字典
#（`{"cash": float, "positions": {symbol: {qty, entry_price}}}`），而非嵌套数据类，以便直接读取模拟状态
# 并转换为 Polars 表格，与实时路径并列显示。


# %%
class MockBroker:
    """用于无凭据模拟路径的最小同步经纪商。

    投资组合使用扁平字典，以便检查模拟状态；这里有意不使用 SafeBroker 包装器，因为影子模式需要模拟路径
    无法提供的最新报价。
    """

    REF_PRICES = {"SPY": 600.0, "QQQ": 520.0, "IWM": 225.0}

    def __init__(self, initial_cash: float = 100_000.0):
        self.portfolio = {"cash": initial_cash, "positions": {}}
        self.order_log: list[dict] = []
        self.current_prices = dict(self.REF_PRICES)
        self.current_timestamp = datetime(2025, 1, 2, tzinfo=UTC)

    def update_market(self, timestamp: datetime, prices: dict[str, float]) -> None:
        """更新后续成交所用的模拟市场行情。"""
        self.current_timestamp = timestamp
        self.current_prices.update(prices)

    def get_position(self, symbol: str):
        pos = self.portfolio["positions"].get(symbol)
        if pos is None:
            return None

        class _PosView:
            quantity = pos["quantity"]

        return _PosView()

    def submit_order(self, asset: str, quantity: int, side=None, **kwargs) -> dict:
        price = self.current_prices[asset]
        if isinstance(side, OrderSide):
            side_name = side.value.upper()
        elif side is None:
            side_name = "BUY"
        else:
            side_name = str(getattr(side, "value", side)).upper()
        status = "rejected"
        if side is None or side == OrderSide.BUY:
            cost = quantity * price
            if cost <= self.portfolio["cash"]:
                self.portfolio["cash"] -= cost
                pos = self.portfolio["positions"].get(asset)
                if pos is None:
                    self.portfolio["positions"][asset] = {
                        "quantity": quantity,
                        "entry_price": price,
                    }
                else:
                    total_qty = pos["quantity"] + quantity
                    avg = (pos["quantity"] * pos["entry_price"] + quantity * price) / total_qty
                    self.portfolio["positions"][asset] = {
                        "quantity": total_qty,
                        "entry_price": avg,
                    }
                status = "filled"
        elif side == OrderSide.SELL:
            pos = self.portfolio["positions"].get(asset)
            if pos is not None and pos["quantity"] >= quantity:
                self.portfolio["cash"] += quantity * price
                remaining = pos["quantity"] - quantity
                if remaining == 0:
                    del self.portfolio["positions"][asset]
                else:
                    self.portfolio["positions"][asset] = {
                        "quantity": remaining,
                        "entry_price": pos["entry_price"],
                    }
                status = "filled"
        else:
            status = "unsupported"
        order = {
            "order_id": f"SIM-{len(self.order_log) + 1}",
            "timestamp": self.current_timestamp,
            "symbol": asset,
            "side": side_name,
            "quantity": quantity,
            "price": price,
            "status": status,
        }
        self.order_log.append(order)
        return order


# %% [markdown]
# <a id="live-path-engine-wiring"></a>
#
# ### 实时路径：引擎连接
#
# 实时路径按 `AlpacaDataFeed > SafeBroker > LiveEngine` 的顺序构建组件。每个辅助函数都足够简短，便于快速检查；
# `run_engine_for_duration` 是唯一的异步部分，`display_engine_results` 则只进行只读后处理。


# %%
def create_alpaca_engine(strategy):
    """连接并构建 AlpacaDataFeed、SafeBroker 和 LiveEngine。"""
    safe_broker, _ = create_safe_broker(broker)
    feed = AlpacaDataFeed(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        symbols=SYMBOLS,
        data_type="bars",
        feed="iex",
    )
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    # 在 nest_asyncio 环境下 Alpaca SDK 会频繁重试；降低重试日志的输出级别。
    for name in [
        "alpaca",
        "alpaca.data",
        "alpaca.data.live",
        "alpaca.data.live.websocket",
        "alpaca.trading.stream",
        "websockets",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)
    return engine, safe_broker, feed


# %%
async def run_engine_for_duration(engine, duration_s: int):
    """连接引擎，并让其流式运行最多 `duration_s` 秒。"""
    await asyncio.wait_for(engine.connect(), timeout=10)
    try:
        await asyncio.wait_for(engine.run(), timeout=duration_s)
    except TimeoutError:
        print(f"Demo duration ({duration_s}s) reached")


# %%
def display_engine_results(strategy, safe_broker, feed, engine):
    """打印引擎统计信息，并将策略信号日志渲染为 Polars 表格。"""
    print("Engine stats:", {k: engine.stats[k] for k in list(engine.stats)[:6]})
    print("Feed stats: ", {k: feed.stats[k] for k in list(feed.stats)[:6]})

    vp = safe_broker._virtual_portfolio
    print(f"Virtual Portfolio cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        value = pos.quantity * (pos.current_price or pos.entry_price)
        print(f"   {symbol}: {pos.quantity} shares @ ${pos.entry_price:.2f} = ${value:,.2f}")

    print(f"\nSignals: {len(strategy.signals)}")
    return signals_to_frame(strategy.signals)


# %%
async def run_live_demo_with_feed():
    """运行明确选择的 Alpaca 路径或离线模拟路径。"""
    if not LIVE_FEED:
        print(f"LIVE_FEED={LIVE_FEED}: running the offline simulation")
        return await run_simulated_demo()
    if not HAS_CREDENTIALS or broker is None:
        raise RuntimeError("LIVE_FEED requires the Alpaca SDK and paper credentials")

    print("LIVE TRADING DEMO (Shadow Mode)")
    strategy = ETFMomentumStrategy(lookback=5, threshold=0.02, position_size=10)
    engine, safe_broker, feed = create_alpaca_engine(strategy)
    print(f"Starting live engine for {DEMO_DURATION_SECONDS}s; watching {', '.join(SYMBOLS)}")

    try:
        await run_engine_for_duration(engine, DEMO_DURATION_SECONDS)
    finally:
        feed.stop()
    return display_engine_results(strategy, safe_broker, feed, engine), pl.DataFrame()


# %%
async def run_simulated_demo() -> tuple[pl.DataFrame, pl.DataFrame]:
    """使用扁平字典 MockBroker 运行策略，并返回信号日志。"""
    print("SIMULATED DEMO (no live Alpaca feed)")
    strategy = ETFMomentumStrategy(lookback=3, threshold=0.01, position_size=10)
    mock_broker = MockBroker()
    strategy.on_start(mock_broker)

    set_global_seeds(SEED)
    base_prices = dict(MockBroker.REF_PRICES)
    start = datetime(2025, 1, 2, 14, 30, tzinfo=UTC)
    for step in range(SIMULATION_STEPS):
        timestamp = start + timedelta(minutes=step)
        data = {}
        for symbol in SYMBOLS:
            base_prices[symbol] *= 1 + np.random.normal(0.001, 0.01)
            data[symbol] = {
                "open": base_prices[symbol] * 0.999,
                "high": base_prices[symbol] * 1.002,
                "low": base_prices[symbol] * 0.998,
                "close": base_prices[symbol],
                "volume": int(np.random.randint(100000, 1000000)),
            }
        mock_broker.update_market(timestamp, {symbol: bar["close"] for symbol, bar in data.items()})
        strategy.on_data(timestamp, data, {}, mock_broker)
    strategy.on_end(mock_broker)

    print(f"Simulated cash: ${mock_broker.portfolio['cash']:,.2f}")
    for symbol, pos in mock_broker.portfolio["positions"].items():
        value = pos["quantity"] * pos["entry_price"]
        print(f"   {symbol}: {pos['quantity']} shares @ ${pos['entry_price']:.2f} = ${value:,.2f}")
    print(f"Signals: {len(strategy.signals)}; Orders: {len(mock_broker.order_log)}")

    signal_frame = signals_to_frame(strategy.signals)
    order_frame = (
        pl.DataFrame(mock_broker.order_log)
        if mock_broker.order_log
        else pl.DataFrame(
            schema={
                "order_id": pl.String,
                "timestamp": pl.Datetime,
                "symbol": pl.String,
                "side": pl.String,
                "quantity": pl.Int64,
                "price": pl.Float64,
                "status": pl.String,
            }
        )
    )
    return signal_frame, order_frame


# %%
# 运行演示
demo_signal_log, demo_order_log = run_async(run_live_demo_with_feed())
demo_signal_log

# %%
demo_order_log

# %% [markdown]
# **发现**：所选执行模式明确可见。离线路径使用可检查的经纪商演练相同策略接口；选择启用的实时路径则
# 会增加 `SafeBroker` 和 Alpaca 传输控制。
#
# **交易含义**：保持实时路径和模拟路径在结构上对齐，更容易发现真正的经纪商侧问题，而不是排查演示环境
# 引入的差异。
#
# %% [markdown]
# <a id="6-order-type-demonstrations"></a>
#
# ## 6. 订单类型演示
#
# Alpaca 支持多种订单类型：
# - **MARKET**：以当前最优价格立即执行。
# - **LIMIT**：以指定价格或更优价格执行。
# - **STOP**：价格达到止损价时触发市价单。
# - **STOP_LIMIT**：价格达到止损价时触发限价单。


# %%
async def demonstrate_order_types():
    """以影子模式演示不同订单类型。"""
    if not HAS_CREDENTIALS or broker is None:
        print("\nSkipping order demo - no credentials")
        return
    if not LIVE_FEED:
        # SafeBroker 需要最新市场数据以检查陈旧度；没有实时 WebSocket feed 就没有近期报价，因此
        # submit_order_async 会抛出 RiskLimitError。无界面 papermill 下跳过此演示。
        print(f"\nLIVE_FEED={LIVE_FEED}: skipping order-type demo (needs live market data)")
        return

    print("\n" + "=" * 60)
    print("ORDER TYPE DEMONSTRATIONS (Shadow Mode)")
    print("=" * 60)

    safe_broker, _ = create_safe_broker(broker)

    from ml4t.backtest.types import OrderType

    # 市价单
    print("\n1. MARKET ORDER")
    order = await safe_broker.submit_order_async("SPY", 10, side=OrderSide.BUY)
    print(f"   Order ID: {order.order_id}")
    print("   Type: MARKET")
    print(f"   Status: {order.status.value}")

    # 限价单
    print("\n2. LIMIT ORDER")
    order = await safe_broker.submit_order_async(
        "QQQ", 5, side=OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=500.00
    )
    print(f"   Order ID: {order.order_id}")
    print("   Type: LIMIT @ $500.00")
    print(f"   Status: {order.status.value}")

    # 止损单
    print("\n3. STOP ORDER")
    order = await safe_broker.submit_order_async(
        "IWM", 10, side=OrderSide.SELL, order_type=OrderType.STOP, stop_price=220.00
    )
    print(f"   Order ID: {order.order_id}")
    print("   Type: STOP @ $220.00")
    print(f"   Status: {order.status.value}")

    # 显示虚拟投资组合
    vp = safe_broker._virtual_portfolio
    print("\nVirtual Portfolio After Orders:")
    print(f"   Cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        print(f"   {symbol}: {pos.quantity} shares")


run_async(demonstrate_order_types())

# %% [markdown]
# **发现**：可选实时路径为每种订单类型定义了影子模式示例。默认离线运行会明确跳过这些订单提交，因为此
# 路径没有 Alpaca 客户端、实时 feed 或 `SafeBroker`。
#
# **交易含义**：配置好凭据并接入实时模拟交易 feed 后，可以先在影子模式下提交订单，测试路由、验证和
# 防护措施，而不产生实际敞口。
#
# %% [markdown]
# <a id="7-clean-shutdown"></a>
#
# ## 7. 安全关闭
#
# 会话结束时应明确断开连接，使下一次运行从已知经纪商状态开始，而不是继承过时订阅或会话假设。


# %%
# 断开 Alpaca 连接
if broker is not None:
    run_async(broker.disconnect())
    print("\nDisconnected from Alpaca")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本 Notebook 定义完整的可选 Alpaca 集成工作流，默认执行确定性的离线策略/经纪商路径。设置
# `LIVE_FEED=True`、配置凭据并安装 SDK 后，还可以演练：
#
# 1. **身份验证**：通过环境变量提供 API key/secret。
# 2. **连接**：访问模拟交易账户。
# 3. **账户信息**：查询权益、现金和持仓。
# 4. **实时 Feed**：订阅 K 线/报价/逐笔交易。
# 5. **安全交易**：在影子模式下使用 SafeBroker。
# 6. **订单类型**：市价单、限价单和止损单。
#
# <a id="alpaca-vs-ib-comparison"></a>
#
# ### Alpaca 与 IB 对比
#
# | 特性 | Alpaca | Interactive Brokers |
# |---------|--------|---------------------|
# | 最低余额 | 无 | 无（但保证金要求较高） |
# | 佣金 | 免费 | 每笔交易 $0–1 |
# | 实时数据 | 免费（IEX） | 需付费订阅 |
# | API 复杂度 | 简单 REST | 复杂的 socket 协议 |
# | 加密资产 | 支持（24/7） | 有限支持 |
# | 模拟交易 | 支持 | 支持 |
#
# <a id="next-steps"></a>
#
# ### 后续步骤
#
# 1. 先在影子模式下运行 1–2 周。
# 2. 验证信号是否符合回测预期。
# 3. 启用模拟交易（`shadow_mode=False`）。
# 4. 在模拟交易环境中监控 2–4 周。
# 5. 再逐步以小仓位过渡到实盘。
#
# <a id="crypto-trading"></a>
#
# ### 加密资产交易
#
# 24/7 加密资产交易演示见 `05_alpaca_crypto_live_demo.py`。

# %%
print("\n" + "=" * 60)
print("ALPACA PAPER TRADING DEMO COMPLETE")
print("=" * 60)
print(f"Symbols: {', '.join(SYMBOLS)}")
print(f"Paper Trading: {'YES' if PAPER_TRADING else 'NO'}")
shadow_mode_state = "ENABLED" if LIVE_FEED else "NOT ACTIVE (offline simulation)"
print(f"Shadow Mode: {shadow_mode_state}")
execution_mode = "Alpaca shadow feed" if LIVE_FEED else "offline simulation"
print(f"Execution Mode: {execution_mode}")
print("The same ETFMomentumStrategy interface drives the selected execution path.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **迁移改动中，经纪商部分最少。** 从 Interactive Brokers 切换到 Alpaca，只需更换经纪商类和 feed 类；
#    策略、风险包装器、订单日志和引擎对象都相同。这正是经纪商抽象的用途，也说明交易场所的选择属于
#    运行决策，而非研究决策。
# 2. **分别检查环境、SDK 和账户。** 三者的失败原因和修复方式都不同：缺少密钥是配置问题，缺少软件包是
#    安装问题，账户被拒是权限问题。笼统地报告“连接失败”会掩盖这三种区别。
# 3. **实盘部署应从影子模式开始。** 使用真实价格、真实账户状态和真实策略，但只记录订单而不发送。除了
#    无法撤销的步骤外，其余环节都可以先行验证。
# 4. **说明运行中哪些环节是真实的。** 本例离线运行，因此只验证了策略接口和订单日志，没有验证 Alpaca
#    的成交、延迟或拒绝行为。若演示不区分真实部分和模拟部分，就会误导读者信任不该信任的内容。
#
# **当前实现的已知局限。** 默认路径不会连接 Alpaca，因此不会出现实盘中重要的失败模式——订单被拒、部分
# 成交、socket 断连或报价过时。模拟 K 线来自固定随机种子，而非真实市场。影子模式只能证明订单没有发送，
# 不能证明它们会以假设价格成交。
#
# **下一步**：[`05_alpaca_crypto_live_demo`](05_alpaca_crypto_live_demo.ipynb) 会将相同部署模式用于永不
# 收盘的市场，届时本 Notebook 可以依赖的交易时段边界将不复存在。
