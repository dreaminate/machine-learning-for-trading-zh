# ---
# jupyter:
#   jupytext:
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
# <a id="interactive-brokers-paper-trading-demo"></a>
#
# # Interactive Brokers 模拟交易演示
#
# **章节**：25——实盘交易系统
# **对应小节**：25.2（接入 Interactive Brokers）
# **学习成果**：LO2——将 ml4t-backtest 策略连接到实盘经纪商
#
# **Docker 镜像**：`ml4t`（要求 IB TWS/Gateway 在主机端口 7497 上运行）
#
# 本 Notebook 演示：
# 1. 连接到 IB TWS 模拟交易账户。
# 2. 查询账户信息和持仓。
# 3. 请求历史数据，为策略预热。
# 4. 接入实时数据源并聚合 tick。
# 5. 在影子模式下安全地提交订单。
#
# **学习目标**：
# - 在实盘引擎启动前验证 IB 连接、账户状态和预热数据。
# - 在影子模式实盘工作流中复用同一个回测策略。
# - 演练明确失败的设置检查流程：若 TWS/Gateway 无法连接或市场已收盘，Notebook 不会用历史数据伪造
#   实盘行为。
#
# **前置条件**：
# - 启动 IB TWS 或 Gateway，并启用 API。
# - 模拟交易端口：TWS 为 7497，Gateway 为 4002。
# - 设置 `IB_ACCOUNT` 环境变量，值为 IB 模拟账户 ID（例如 `DU1234567`）；若未设置，Notebook 会向
#   `IBBroker` 传入 `None`，由经纪商选择会话中的默认账户。
# - 了解本实盘交易章节使用的 ETF 动量示例。

# %%
"""通过影子模式风险控制将 ml4t 策略接入 IB。"""

import os

# %% [markdown]
# `MARKET_DATA_TYPE` 决定 TWS 返回哪类报价。设为 `None` 时使用会话当前配置；如果模拟账户订阅了实时
# Level 1 行情，这是正确选择。若模拟账户没有这类订阅，它会以 "No market data available..." 拒绝市价单，
# 因此本 Notebook 改为请求延迟报价。TWS 接受四个值：1 表示实时，2 表示冻结，3 表示延迟，4 表示延迟冻结。

# %% tags=["parameters"]
# 生产默认值。Papermill 可在 CI 中注入覆盖值。
IB_HOST = "127.0.0.1"
IB_PORT = 7497  # 模拟交易端口
CLIENT_ID = 10  # 每个 Notebook 使用唯一 ID
ACCOUNT = os.environ.get(
    "IB_ACCOUNT"
)  # 运行前设置 IB_ACCOUNT=DU...；若为 None，则使用会话默认账户
MARKET_DATA_TYPE: int | None = 3  # 延迟报价；见上方说明
SYMBOLS = ["SPY", "QQQ", "IWM"]  # 监控的 ETF
WARMUP_DAYS = 10  # 至少要有 lookback + 1 个日收盘价
LIVE_DURATION_SECONDS = 75

# %%
import asyncio
import logging
import warnings
from datetime import datetime

os.environ.setdefault("NUMEXPR_MAX_THREADS", "16")

from async_utils import run_async

from utils.paths import display_path, get_output_dir

# %%
# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 减少 ib_async 产生的噪声
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)

# %%
# 导入 ml4t.live 组件
from ml4t.backtest import OrderSide, Strategy
from ml4t.live import LiveEngine, LiveRiskConfig
from ml4t.live.brokers.ib import IBBroker
from ml4t.live.feeds import BarAggregator, IBDataFeed
from ml4t.live.safety import SafeBroker

print("[OK] ml4t.live components imported successfully")

# %% [markdown]
# 导入检查会先于任何 Interactive Brokers 连接尝试执行，因此缺少依赖包的环境与无法连接 TWS 的会话会
# 产生不同错误。如果把两种情况合并成一个不透明错误，就会拖慢实盘部署的故障排查。

# %% [markdown]
# <a id="1-connect-to-interactive-brokers"></a>
#
# ## 1. 连接 Interactive Brokers
#
# TWS/Gateway 必须满足以下条件：
# - 启用 API 访问（Edit > Global Configuration > API > Settings）。
# - 设置 socket 端口（模拟交易默认值：7497）。
# - 勾选 "Enable ActiveX and Socket Clients"。

# %%
# 创建 IBBroker 实例
broker = IBBroker(
    host=IB_HOST,
    port=IB_PORT,
    client_id=CLIENT_ID,
    account=ACCOUNT,
    market_data_type=MARKET_DATA_TYPE,
)

print(f"IBBroker configured for {IB_HOST}:{IB_PORT}")
print(f"Account selection: {'configured paper account' if ACCOUNT else 'session default'}")
print(f"Client ID: {CLIENT_ID}")


# %% [markdown]
# 主机、端口、账户和客户端 ID 会打印出来，而非只作为上方单元中的常量，因为账户或会话不匹配是最常见的
# 实盘故障之一，且在订单已提交到错误账户前都不易察觉。
#


# %%
async def connect_to_ib():
    """连接 IB 并显示账户摘要。"""
    print("\n" + "=" * 60)
    print("CONNECTING TO INTERACTIVE BROKERS")
    print("=" * 60)

    await broker.connect()

    account = str(broker._account or "")
    if not account.startswith("DU"):
        await broker.disconnect()
        raise RuntimeError("Refusing to continue: connected IB account is not a paper account")

    print("\n[OK] Connected to IB")
    print("   Paper account identity: [OK]")
    # 获取账户数值
    nlv = await broker.get_account_value_async()
    cash = await broker.get_cash_async()

    print("\nACCOUNT READINESS")
    print("   Account values received: [OK]")

    # 获取持仓
    positions = await broker.get_positions_async()
    print(f"   Open positions received: {len(positions)}")

    return nlv, cash, positions


# %%
# 运行连接流程
try:
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
    nlv, cash, positions = run_async(connect_to_ib())
except Exception as exc:
    print()
    print("=" * 60)
    print("ERROR: IB paper session unreachable")
    print("=" * 60)
    print(f"Could not connect to {IB_HOST}:{IB_PORT}")
    print(f"Underlying error: {type(exc).__name__}: {exc}")
    print()
    print("Setup checklist:")
    print("  1. Start TWS or IB Gateway and log into a paper account.")
    print("  2. Edit -> Global Configuration -> API -> Settings:")
    print("     - 'Enable ActiveX and Socket Clients' must be checked.")
    print(f"     - Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).")
    print("     - 127.0.0.1 must be in 'Trusted IPs', or 'Read-Only API' unchecked.")
    print("  3. Confirm no other client is using this client_id.")
    print()
    print("Re-run this notebook once TWS is reachable.")
    raise RuntimeError("IB paper session unreachable") from exc

# %% [markdown]
# TWS 无法连接时，连接单元会打印检查清单并停止，而不是用占位数据替代，并让 Notebook 其余部分看起来
# 仿佛已经完成交易。经纪商断连是一种运行状态，因此应在信号循环前检查，而不是等到循环内部再处理。

# %% [markdown]
# <a id="2-request-historical-data"></a>
#
# ## 2. 请求历史数据
#
# 实盘运行策略前，需要历史数据来：
# - 计算初始指标值（例如移动平均线）。
# - 为仓位规模设定基线。
# - 验证数据质量。
#
# IB 通过 `reqHistoricalData` 提供历史 K 线。

# %%
from ib_async import Stock


async def get_historical_data(symbol: str, days: int = 5) -> list[dict]:
    """向 IB 请求历史日线 K 线，并返回 OHLCV 记录。"""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await broker.ib.qualifyContractsAsync(contract)
    if not qualified:
        raise RuntimeError(f"IB could not qualify the {symbol} contract")

    # `timeout=0` 会禁用 ib_async 内部的 `asyncio.wait_for` 包装器，该包装器在 Python 3.14 的
    # nest_asyncio 环境下会失败。
    bars = await broker.ib.reqHistoricalDataAsync(
        contract,
        endDateTime="",
        durationStr=f"{days} D",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=True,
        timeout=0,
    )

    result = []
    for bar in bars:
        result.append(
            {
                "timestamp": bar.date,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
            }
        )

    if not result:
        raise RuntimeError(f"IB returned no warm-up bars for {symbol}")
    return result


# %%
# 请求指定代码的历史数据
print("\n" + "=" * 60)
print("HISTORICAL DATA (Warm-up)")
print("=" * 60)

historical_data = {}
try:
    for symbol in SYMBOLS:
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        bars = run_async(get_historical_data(symbol, WARMUP_DAYS))
        if len(bars) < 6:
            raise RuntimeError(f"{symbol} returned {len(bars)} bars; at least 6 are required")
        historical_data[symbol] = bars
        latest = bars[-1]
        print(f"\n{symbol}: {len(bars)} days of data")
        print(
            f"   Latest: {latest['timestamp']} - Close: ${latest['close']:.2f}, Volume: {latest['volume']:,}"
        )
except Exception:
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
    run_async(broker.disconnect())
    raise

assert set(historical_data) == set(SYMBOLS)

# %% [markdown]
# 预热步骤会打印指标初始化所用的准确 K 线。若预热路径不确定，那么重连或开盘后的最初几分钟内，仓位
# 规模就会基于尚未完成预热的指标计算。

# %% [markdown]
# <a id="3-strategy-definition"></a>
#
# ## 3. 定义策略
#
# 此处策略与回测中使用的策略**完全相同**。`on_data` 签名同时适用于 `ml4t.backtest.Engine` 和
# `ml4t.live.LiveEngine`。


# %%
class MomentumStrategy(Strategy):
    """供回测和实盘引擎共用的五日 ETF 动量策略。"""

    def __init__(self, lookback: int = 5, threshold: float = 0.02):
        self.lookback = lookback
        self.threshold = threshold
        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []

    def on_start(self, broker):
        """引擎启动时调用。"""
        logger.info(f"Strategy started: Momentum({self.lookback}, {self.threshold})")
        for symbol, bars in historical_data.items():
            self.prices[symbol] = [bar["close"] for bar in bars]
            logger.info(f"  {symbol}: Loaded {len(self.prices[symbol])} historical prices")

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        """更新滚动动量，并处理穿越阈值的情况。"""
        for symbol, bar in data.items():
            prices = self.prices.setdefault(symbol, [])
            close = bar["close"]
            prices.append(close)
            if len(prices) <= self.lookback:
                continue
            momentum = (close - prices[-self.lookback - 1]) / prices[-self.lookback - 1]
            position = broker.get_position(symbol)
            has_position = position is not None and position.quantity > 0
            side = None
            if momentum > self.threshold and not has_position:
                side = OrderSide.BUY
            elif momentum < -self.threshold and has_position:
                side = OrderSide.SELL
            if side is None:
                continue
            action = side.value.upper()
            self.signals.append(
                {"timestamp": timestamp, "symbol": symbol, "action": action, "momentum": momentum}
            )
            logger.info(f"{action} {symbol}: momentum {momentum:.2%}")
            broker.submit_order(symbol, 100, side=side)

    def on_end(self, broker):
        """引擎停止时调用。"""
        logger.info(f"Strategy ended. Signals generated: {len(self.signals)}")


# %% [markdown]
# <a id="4-safe-broker-configuration"></a>
#
# ## 4. SafeBroker 配置
#
# 实盘运行前，使用 `SafeBroker` 包装经纪商，提供以下能力：
# - 影子模式（虚拟订单由 `VirtualPortfolio` 处理，不会发送到 IB）。
# - 仓位和订单金额上限、速率限制、熔断开关。
# - 持久化 `RiskState`，使重启后可以恢复每日亏损计数器。
# - 启动对账：`safe_broker.connect()` 会将已保存的上次运行快照与经纪商当前持仓和待处理订单进行比较。


# %%
RISK_STATE_PATH = get_output_dir(25, "ib_paper_demo") / "risk_state.json"
risk_config = LiveRiskConfig(
    shadow_mode=True,  # 关键设置：仅提交虚拟订单！
    max_position_value=50_000.0,
    max_order_value=10_000.0,
    max_orders_per_minute=5,
    max_daily_loss=2_500.0,
    max_data_staleness_seconds=60,
    dedup_window_seconds=0.0,  # 演示时禁用
    state_file=str(RISK_STATE_PATH),
)

safe_broker = SafeBroker(broker, risk_config)
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
run_async(safe_broker.connect())

print("\n" + "=" * 60)
print("RISK CONFIGURATION (SHADOW MODE)")
print("=" * 60)
print("   Shadow Mode: [OK] ENABLED (no real orders)")
print(f"   Max Position Value: ${risk_config.max_position_value:,.0f}")
print(f"   Max Order Value: ${risk_config.max_order_value:,.0f}")
print(f"   Max Daily Loss: ${risk_config.max_daily_loss:,.0f}")
print(f"   Max Data Staleness: {risk_config.max_data_staleness_seconds}s")
print(f"   Rate Limit: {risk_config.max_orders_per_minute}/minute")
print(f"   Risk State: {display_path(RISK_STATE_PATH)}")
report = safe_broker.reconciliation_report
print(f"   Startup Reconciliation: {'clean' if report and report['clean'] else 'review report'}")

# %% [markdown]
# <a id="5-real-time-data-feed"></a>
#
# ## 5. 实时数据 Feed
#
# `IBDataFeed` 会订阅 IB 实时 tick 数据；`BarAggregator` 将其聚合为分钟 K 线供策略使用。只有市场开盘时，
# 实盘 Notebook 才有意义。若收盘后启动，Notebook 会明确失败，而不是用历史 K 线替代（将回测伪装成实盘）。


# %%
def _is_rth_now(zone: str = "America/New_York") -> bool:
    """当系统当前时间处于美国股票常规交易时段时返回 True。"""
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(zone))
    if now.weekday() >= 5:
        return False
    open_t = now.replace(hour=9, minute=30, second=0, microsecond=0)
    close_t = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_t <= now <= close_t


# %% [markdown]
# 将 feed、聚合器和引擎组装在一个辅助函数中，使下方限时运行仅关注生命周期和清理。


# %%
def build_live_stack() -> tuple[BarAggregator, LiveEngine]:
    """构建 IB feed、分钟聚合器和影子执行引擎。"""
    ib_feed = IBDataFeed(ib=broker.ib, symbols=SYMBOLS, tick_throttle_ms=1000)
    feed = BarAggregator(source_feed=ib_feed, bar_size_minutes=1, assets=SYMBOLS)
    strategy = MomentumStrategy(lookback=5, threshold=0.02)
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    return feed, engine


# %% [markdown]
# 在常规交易时段内限时运行，可验证连接，同时避免留下无人值守的策略循环。


# %%
async def run_live_demo(duration_seconds: int = 30):
    """使用 IB 实时数据运行策略指定时长。"""
    print("\n" + "=" * 60)
    print("LIVE TRADING DEMO (Shadow Mode)")
    print("=" * 60)

    if not _is_rth_now():
        print()
        print("ERROR: Market is closed. This notebook requires an open RTH session.")
        print("US equity RTH: 09:30-16:00 America/New_York, Mon-Fri.")
        print("Re-run during RTH; the notebook will not synthesize live behaviour from history.")
        raise RuntimeError("IB live-feed gate requires an open US-equity RTH session")

    feed, engine = build_live_stack()
    print(f"\nStarting live engine for {duration_seconds} seconds...")
    print("   Watching: " + ", ".join(SYMBOLS))

    engine_task: asyncio.Task | None = None
    try:
        await engine.connect()

        # 限时运行。Notebook 内核的 nest_asyncio 环境下，`asyncio.wait_for` 不可靠，因此手动控制超时。
        engine_task = asyncio.create_task(engine.run())
        await asyncio.sleep(duration_seconds)
        print(f"\nDemo duration ({duration_seconds}s) reached")
    finally:
        if engine_task is not None and not engine_task.done():
            engine_task.cancel()
            try:
                await engine_task
            except asyncio.CancelledError:
                pass
        feed.stop()
        print("\nEngine Statistics:")
        for key, value in engine.stats.items():
            print(f"   {key}: {value}")


# 影子订单流程定义后再运行实盘工作流，以确保外层 `finally` 代码块始终能够释放 IB 会话。

# %% [markdown]
# 无论是否启用实时 feed，策略和风险配置都相同；变化的只有传输层。保持这一边界才能测试整个技术栈，
# 也确保更换 feed 不会改变交易规则。

# %% [markdown]
# <a id="6-order-submission-demo"></a>
#
# ## 6. 订单提交演示
#
# 下方演示影子模式下的订单提交。订单会作为虚拟订单跟踪，但绝不会发送给 IB。


# %%
async def fetch_ib_snapshot(symbol: str) -> float | None:
    """从 IB 获取 `symbol` 的一份延迟最优报价快照，并返回中间价。"""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await broker.ib.qualifyContractsAsync(contract)
    if not qualified:
        return None
    ticker = broker.ib.reqMktData(qualified[0], "", snapshot=True, regulatorySnapshot=False)
    deadline = datetime.now().timestamp() + 5.0
    while datetime.now().timestamp() < deadline:
        bid = float(ticker.bid) if ticker.bid and ticker.bid > 0 else None
        ask = float(ticker.ask) if ticker.ask and ticker.ask > 0 else None
        last = float(ticker.last) if ticker.last and ticker.last > 0 else None
        close = float(ticker.close) if ticker.close and ticker.close > 0 else None
        if bid and ask:
            return (bid + ask) / 2
        if last:
            return last
        if close:
            return close
        await asyncio.sleep(0.2)
    return None


# %% [markdown]
# 下方每笔订单都会先从 IB 获取真实快照报价并记录到 `SafeBroker`；不会使用研究阶段价格或内存模拟值。
# 这一顺序体现了本章要教授的运行纪律。延迟行情足以用于演示；账户是否订阅了实时行情则属于账户级配置。
#
# 按当前 SPY 和 QQQ 价格设置这两笔订单的数量，以符合 `max_order_value` 上限，因此演示会出现虚拟成交，
# 而非触发金额限制拒绝。其他所有控制仍会应用于每条订单腿。


# %%
async def demonstrate_order_submission():
    """使用 IB 实时快照报价演示影子模式订单提交。"""
    print("\n" + "=" * 60)
    print("ORDER SUBMISSION DEMO (Shadow Mode)")
    print("=" * 60)

    print("\nFetching delayed snapshot quotes from IB...")
    snapshot_prices = {}
    for symbol in SYMBOLS:
        price = await fetch_ib_snapshot(symbol)
        if price is None:
            raise RuntimeError(f"No IB snapshot quote received for {symbol} within 5 seconds")
        safe_broker.record_market_snapshot(symbol, price)
        snapshot_prices[symbol] = price
        print(f"   {symbol}: ${price:,.2f}")
    assert set(snapshot_prices) == set(SYMBOLS)

    orders = [("SPY", 10), ("QQQ", 12)]

    for symbol, qty in orders:
        print(f"\nSubmitting virtual BUY order: {qty} shares {symbol}")
        order = await safe_broker.submit_order_async(symbol, qty, side=OrderSide.BUY)
        print(f"   Order ID: {order.order_id}")
        print(f"   Status: {order.status.value}")
        print(f"   Side: {order.side.value}")
        print(f"   Quantity: {order.quantity}")

    vp = safe_broker._virtual_portfolio
    print("\nFinal Virtual Portfolio:")
    print(f"   Cash: ${vp.cash:,.2f}")
    for symbol, pos in vp.positions.items():
        value = pos.quantity * (pos.current_price or pos.entry_price)
        print(f"   {symbol}: {pos.quantity} shares @ ${pos.entry_price:.2f} = ${value:,.2f}")


# %% [markdown]
# 外层统一的清理边界覆盖实时 feed 演示和虚拟订单演示。


# %%
async def run_shadow_workflow() -> None:
    """运行实时 feed 和影子订单门槛，并确保执行清理。"""
    try:
        await run_live_demo(duration_seconds=LIVE_DURATION_SECONDS)
        await demonstrate_order_submission()
    finally:
        await safe_broker.disconnect()


warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
run_async(run_shadow_workflow())

# %% [markdown]
# 每次提交后都会打印影子投资组合，因此无需承担资金风险即可查看从交易意图到持仓的整个过程。生产故障
# 最早会在此流程中暴露，因为策略、经纪商适配器和风险防护会同时参与。

# %% [markdown]
# <a id="7-clean-shutdown"></a>
#
# ## 7. 安全关闭
#
# 应始终正常断开连接，避免影响下一次运行。规范的关闭流程属于实盘可靠性的一部分，因为陈旧会话和未释放
# 的订阅同样是运行故障。

# %%
print("\n[OK] Shadow workflow completed and disconnected from IB")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本 Notebook 演示了完整的 IB 集成工作流：
#
# 1. **连接**：连接到 TWS/Gateway 模拟交易账户。
# 2. **账户信息**：查询 NLV、现金和持仓。
# 3. **历史数据**：请求 K 线，以便策略预热。
# 4. **实时 Feed**：订阅 tick 数据并聚合为 K 线。
# 5. **安全交易**：在影子模式下使用 SafeBroker。
# 6. **订单提交**：通过 VirtualPortfolio 跟踪虚拟订单。
#
# <a id="key-takeaways"></a>
#
# ### 要点总结
#
# - 回测和实盘使用**同一个 Strategy 类**。
# - **先使用影子模式**——真实交易前务必测试。
# - **SafeBroker** 提供 8 层保护。
# - **IBBroker** 处理所有 IB 特定细节。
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

# %%
print("\n" + "=" * 60)
print("DEMO COMPLETE")
print("=" * 60)
print("Paper account readiness: verified")
print(f"Symbols Monitored: {', '.join(SYMBOLS)}")
print("Shadow Mode: ENABLED [OK]")
print("\nThe same MomentumStrategy that runs in backtest")
print("completed the IB shadow workflow without sending an order to the venue.")

# %% [markdown]
# <a id="key-takeaways-1"></a>
#
# ## 要点总结
#
# IB 的连接和市场结构比 Alpaca 更复杂，但上述执行架构会吸收这些差异，使策略本身无需了解。连接、预热
# 和影子模式控制成为标准流程后，在经纪商之间迁移策略只需修改配置，而无需重写代码。
#
# **下一步**：先比较 `04_alpaca_paper_trading_demo` 中更简单的 REST 风格路径，再参阅
# `08_pipeline_verification` 检查研究输出和实盘输入是否仍然一致。
