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
# <a id="alpaca-crypto-live-trading-demo"></a>
#
# # Alpaca 加密资产实盘交易演示
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 25 章第 25.3 节（接入 Alpaca）
#
# **目的**：演示连接 Alpaca 的全天候加密资产策略在运行层面的结构：案例研究中的 19 个永续合约如何映射
# 到 Alpaca 的美元现货市场，基于动量的 z-score 信号如何通过经纪商连接路由，以及资金费率时段的时序
# 如何纳入执行循环。
#
# **数据契约——实现了什么，未实现什么**：
# - 部署信号是**动量 z-score 代理指标**，并非第 6 章的永续合约—现货溢价指数。第 6 章溢价指数的生产
#   路径应从交易场所 feed 读取永续合约和现货价格，计算 `(perp - spot) / spot`，再取滚动 z-score；
#   本 Notebook 尚未接入该数据，而是使用收盘到收盘的动量 z-score 作为形态相似的替代指标。
# - 模拟路径（无凭据）使用最简模拟经纪商，**不是** SafeBroker 影子模式测试。只有配置了凭据的实时路径
#   才会在本 Notebook 中通过 SafeBroker 执行。
# - 案例研究的目标范围包含 19 个永续合约；Alpaca 仅支持其中严格的子集作为美元现货交易对。下方范围
#   映射表会明确展示这一差距。
#
# **学习目标**
# - 对比 24/7 加密资产部署与常规交易时段股票部署的运行要求。
# - 检查案例研究中的哪些永续合约可在 Alpaca 交易，哪些会在交易场所边界被排除。
# - 将考虑资金费率时段的日志记录接入面向经纪商的加密资产执行循环。
#
# **前置条件**：
# - 已开通加密资产交易的 Alpaca 账户（实时路径）。
# - 环境变量 ALPACA_API_KEY、ALPACA_SECRET_KEY（实时路径）。

# %%
"""演示适用于全天候市场的加密货币模拟交易部署循环。"""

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

# 经纪商适配器会导入已弃用的 websockets 旧版模块，因此必须在导入之前安装过滤器。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

HAS_ALPACA_SDK = False
try:
    import alpaca  # noqa: F401
    from ml4t.live import AlpacaBroker, AlpacaDataFeed, LiveEngine, LiveRiskConfig
    from ml4t.live.safety import SafeBroker

    HAS_ALPACA_SDK = True
except ImportError:
    pass


# 导入的库一旦为根日志记录器添加处理器，basicConfig 就不会执行任何操作。因此本 Notebook 会使用独立
# 日志记录器，不依赖哪些模块先被导入。
logger = logging.getLogger("alpaca_crypto_demo")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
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
SIMULATION_STEPS = 20
LIVE_FEED = 0  # 显式启用选项；默认离线执行，适用于模拟交易
SEED = 42

# %% [markdown]
# 与 [`04_alpaca_paper_trading_demo`](04_alpaca_paper_trading_demo.ipynb) 中的情况相同，应优先处理一个
# 环境覆盖项：Alpaca WebSocket 循环与无界面执行器安装的嵌套事件循环不兼容，因此无人值守运行可能超过
# 时长限制而无法结束。检测到该执行器后，会关闭实时 feed 并运行模拟路径。交互式 Jupyter 不受影响。

# %%
if os.environ.get("ML4T_HEADLESS_PAPERMILL") == "1":
    LIVE_FEED = 0

set_global_seeds(SEED)

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
PAPER_TRADING = True

# %% [markdown]
# <a id="1-universe-mapping-case-study-to-alpaca"></a>
#
# ## 1. 范围映射：从案例研究到 Alpaca
#
# crypto_perps_funding 案例研究定义了由 19 个 Binance 永续合约组成的范围（以 USDT 为计价后缀）。Alpaca
# 提供美元现货交易，只支持其中一部分。下表会明确列出差距，使读者可以准确查看哪些策略持仓能通过
# Alpaca 路由，哪些需要改用其他交易场所。


# %%
# 来源：case_studies/crypto_perps_funding/config/setup.yaml :: universe.symbols（n_assets = 19）
CASE_STUDY_PERP_UNIVERSE = [
    "AAVEUSDT",
    "ADAUSDT",
    "APTUSDT",
    "ATOMUSDT",
    "AVAXUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "COMPUSDT",
    "DOGEUSDT",
    "DOTUSDT",
    "ETHUSDT",
    "INJUSDT",
    "LINKUSDT",
    "MKRUSDT",
    "NEARUSDT",
    "SOLUSDT",
    "SUIUSDT",
    "UNIUSDT",
    "XRPUSDT",
]

# Alpaca 美元现货交易代码与案例研究永续合约的对应关系，于 2026-07-22 根据
# <https://alpaca.markets/support/what-cryptocurrencies-does-alpaca-currently-support> 核验。
# 交易场所支持范围可能变化，因此应以 Alpaca Assets API 为准。
PERP_TO_ALPACA_USD = {
    "AAVEUSDT": "AAVE/USD",
    "ADAUSDT": "ADA/USD",
    "AVAXUSDT": "AVAX/USD",
    "BTCUSDT": "BTC/USD",
    "DOGEUSDT": "DOGE/USD",
    "DOTUSDT": "DOT/USD",
    "ETHUSDT": "ETH/USD",
    "LINKUSDT": "LINK/USD",
    "MKRUSDT": "MKR/USD",
    "SOLUSDT": "SOL/USD",
    "UNIUSDT": "UNI/USD",
    "XRPUSDT": "XRP/USD",
}

UNIVERSE_MAPPING = pl.DataFrame(
    [
        {
            "perp_symbol": perp,
            "alpaca_usd_pair": PERP_TO_ALPACA_USD.get(perp),
            "tradeable_on_alpaca": perp in PERP_TO_ALPACA_USD,
        }
        for perp in CASE_STUDY_PERP_UNIVERSE
    ]
)
UNIVERSE_MAPPING

# %%
COVERAGE_FRACTION = UNIVERSE_MAPPING["tradeable_on_alpaca"].mean()
print(
    f"\nCoverage: {len(PERP_TO_ALPACA_USD)}/{len(CASE_STUDY_PERP_UNIVERSE)} perps "
    f"({COVERAGE_FRACTION:.0%}) tradeable on Alpaca USD spot."
)

# 本 Notebook 后续可运行的子集（按案例研究中的顺序）
ALL_CRYPTO_SYMBOLS = [
    PERP_TO_ALPACA_USD[p] for p in CASE_STUDY_PERP_UNIVERSE if p in PERP_TO_ALPACA_USD
]
CRYPTO_SYMBOLS = ALL_CRYPTO_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_CRYPTO_SYMBOLS.copy()

# %% [markdown]
# <a id="2-crypto-market-characteristics"></a>
#
# ## 2. 加密市场特征
#
# 加密市场与股票市场的差异：
#
# | 方面 | 股票 | 加密资产 |
# |--------|----------|--------|
# | 交易时段 | 美国东部时间 9:30–16:00 | 全年 24/7 |
# | 结算 | T+2 | 即时 |
# | 最小交易单位 | 1 股 | 可拆分 |
# | 波动率 | 较低 | 高出数倍 |
# | 资金费率 | 不适用 | 每 8 小时一次 |

# %%
print(f"24/7 market access; symbols routed via Alpaca USD spot: {', '.join(CRYPTO_SYMBOLS)}")

# %% [markdown]
# <a id="3-credential-check"></a>
#
# ## 3. 凭据检查
#
# 凭据检查会决定 Notebook 运行哪条路径：实时路径（Alpaca 美元现货）或模拟路径（模拟经纪商）。模拟路径
# 并非影子模式测试——这一区别很重要，因为影子模式意味着连接真实经纪商并虚拟路由订单，而模拟路径并不
# 具备真实经纪商连接。

# %%
HAS_CREDENTIALS = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY) and HAS_ALPACA_SDK
if HAS_CREDENTIALS:
    print("Alpaca paper credentials are available; live transport still requires LIVE_FEED=1.")
else:
    print("No Alpaca credentials; running mock-broker simulation (not SafeBroker shadow mode)")

# %% [markdown]
# **发现**：凭据检查会在创建任何策略状态前，明确显示 Notebook 已连接、处于模拟模式，还是只完成了部分配置。
#
# **交易含义**：加密资产 Notebook 应明确显示执行模式，因为全天候和周末运行会放大将影子会话误认为已路由
# 经纪商会话所带来的代价。
#
# %% [markdown]
# <a id="4-momentum-z-score-strategy-premium-proxy"></a>
#
# ## 4. 动量 Z-Score 策略（溢价代理）
#
# 部署信号是**动量 z-score 代理指标**，并非第 6 章的溢价指数。策略先计算每根 K 线的收益，再使用滚动
# 均值和标准差将其转换为 z-score。它具有溢价信号的*形状*（以零为中心、无量纲的均值回归驱动项），
# 但无需永续合约 feed，因此可以完全运行在 Alpaca 美元现货交易场所上。
#
# **本例未实现的生产接线方式**：从交易场所 feed 读取永续合约和现货收盘价，计算 `(perp - spot) / spot`，
# 再取滚动 z-score。下方策略结构可以用这个序列替换动量代理指标。


# %% [markdown]
# <a id="funding-windows"></a>
#
# ### 资金费率时段
#
# 永续合约没有到期日，因此只有多头和空头之间定期支付的现金——即在固定时刻结算的**资金费率**——会
# 推动其价格向现货价格靠拢。在这些时刻持仓就需要支付或收取资金费率，因此资金费率时钟属于执行决策，
# 而非会计细节。
#
# 资金费率时段以 UTC 表示，比较前必须先统一时区。无时区时间戳按 UTC 解释，带时区时间戳则先转换为 UTC；
# 否则其他时区的时钟可能会悄悄错过所有时段，却看起来仍在检查它们。

# %%
FUNDING_HOURS_UTC = [0, 8, 16]


def _is_funding_hour(timestamp: datetime) -> bool:
    """若 `timestamp` 对应 Binance 的 UTC 资金费率时点，则返回 True。

    无时区时间戳按 UTC 解释；带时区时间戳在比较前转换为 UTC。
    """
    if timestamp.tzinfo is None:
        ts_utc = timestamp.replace(tzinfo=UTC)
    else:
        ts_utc = timestamp.astimezone(UTC)
    return ts_utc.hour in FUNDING_HOURS_UTC


def _compute_momentum_zscore(prices: list[float], lookback: int) -> float:
    """溢价代理指标：收盘到收盘收益的滚动 z-score。"""
    if len(prices) < lookback + 2:
        return 0.0
    baseline_prices = prices[-lookback - 2 : -1]
    baseline_returns = [
        (baseline_prices[i] - baseline_prices[i - 1]) / baseline_prices[i - 1]
        for i in range(1, len(baseline_prices))
    ]
    mean_ret = float(np.mean(baseline_returns))
    std_ret = float(np.std(baseline_returns))
    if std_ret < 1e-8:
        return 0.0
    current_ret = (prices[-1] - prices[-2]) / prices[-2] if len(prices) >= 2 else 0.0
    return (current_ret - mean_ret) / std_ret


# %%
# compliance: skip cell_size - 同一 Strategy 实现将信号与经纪商状态关联
class CryptoPremiumStrategy(Strategy):
    """通过加密资产经纪商路由基于动量 z-score 代理指标的均值回归策略。"""

    def __init__(
        self,
        lookback: int = 10,
        entry_threshold: float = 1.5,
        exit_threshold: float = 0.25,
        position_size: float = 0.1,
    ):
        self.lookback = lookback
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.position_size = position_size

        self.prices: dict[str, list[float]] = {}
        self.signals: list[dict] = []
        self.funding_events: list[dict] = []

    def on_start(self, broker):
        logger.info(
            f"Strategy started: lookback={self.lookback}, entry={self.entry_threshold:.2f}z"
        )
        for symbol in CRYPTO_SYMBOLS:
            self.prices[symbol] = []

    def _route_signal(self, broker, timestamp, symbol, close, zscore, current_qty):
        """将 z-score 转换为现货多头入场或退出动作。"""
        if zscore < -self.entry_threshold and current_qty <= 0:
            action, side = "BUY", OrderSide.BUY
            qty = self.position_size
            reason = "z-score below -entry_threshold (mean reversion long)"
        elif zscore >= -self.exit_threshold and current_qty > 0:
            action = "CLOSE"
            side = OrderSide.SELL
            qty = current_qty
            reason = "negative z-score reverted toward zero"
        else:
            return
        self.signals.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "action": action,
                "zscore": zscore,
                "price": close,
                "reason": reason,
            }
        )
        logger.info(f"{action} {symbol}: z-score={zscore:.2f}")
        order = broker.submit_order(symbol, qty, side=side)
        if isinstance(order, dict):
            self.signals[-1]["order_status"] = order["status"]

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker):
        for symbol, bar in data.items():
            if symbol not in self.prices:
                self.prices[symbol] = []
            close = bar["close"]
            self.prices[symbol].append(close)

            zscore = _compute_momentum_zscore(self.prices[symbol], self.lookback)
            position = broker.get_position(symbol)
            current_qty = position.quantity if position else 0.0

            if _is_funding_hour(timestamp):
                self.funding_events.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "position": current_qty,
                        "zscore": zscore,
                    }
                )

            self._route_signal(broker, timestamp, symbol, close, zscore, current_qty)

    def on_end(self, broker):
        logger.info(
            f"Strategy ended. Signals: {len(self.signals)}; funding events: {len(self.funding_events)}"
        )


# %% [markdown]
# <a id="5-simulated-path-flat-dict-mock-broker"></a>
#
# ## 5. 模拟路径：扁平字典模拟经纪商
#
# 缺少凭据时，演示会使用简易模拟经纪商。投资组合采用扁平字典，因此无需检查嵌套数据类即可查看模拟状态。
# 这**不是** SafeBroker 影子模式测试，因为影子模式需要连接真实底层经纪商。


# %%
DEFAULT_REF_PRICES = {
    "AAVE/USD": 280.0,
    "ADA/USD": 0.65,
    "AVAX/USD": 35.0,
    "BTC/USD": 43000.0,
    "DOGE/USD": 0.15,
    "DOT/USD": 7.0,
    "ETH/USD": 2200.0,
    "LINK/USD": 14.0,
    "MKR/USD": 1700.0,
    "SOL/USD": 100.0,
    "UNI/USD": 6.5,
    "XRP/USD": 0.55,
}


class MockCryptoBroker:
    """用于无凭据模拟路径的最简同步经纪商。

    仅支持做多：若现有库存不足，SELL 请求会被拒绝。策略遵守现货交易场所的此项限制，不会建立空头头寸。
    """

    def __init__(self, initial_cash: float = 10_000.0):
        self.portfolio = {"cash": initial_cash, "positions": {}}
        self.order_log: list[dict] = []
        self.current_prices = dict(DEFAULT_REF_PRICES)
        self.current_timestamp = datetime(2026, 1, 1, tzinfo=UTC)

    def update_market(self, timestamp: datetime, prices: dict[str, float]) -> None:
        """更新后续模拟成交所使用的市场行情。"""
        self.current_timestamp = timestamp
        self.current_prices.update(prices)

    def get_position(self, symbol: str):
        pos = self.portfolio["positions"].get(symbol)
        if pos is None:
            return None

        class _PosView:
            quantity = pos["quantity"]

        return _PosView()

    def submit_order(self, asset: str, quantity: float, side=None, **kwargs) -> dict:
        price = self.current_prices[asset]
        side_name = side.value if hasattr(side, "value") else str(side or "BUY")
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
                    self.portfolio["positions"][asset] = {"quantity": total_qty, "entry_price": avg}
                status = "filled"
        elif side == OrderSide.SELL:
            pos = self.portfolio["positions"].get(asset)
            if pos is not None and pos["quantity"] >= quantity:
                self.portfolio["cash"] += quantity * price
                remaining = pos["quantity"] - quantity
                if remaining > 0:
                    self.portfolio["positions"][asset] = {
                        "quantity": remaining,
                        "entry_price": pos["entry_price"],
                    }
                else:
                    del self.portfolio["positions"][asset]
                status = "filled"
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


# %%
async def run_simulated_crypto_demo() -> dict:
    """使用模拟经纪商运行策略，并返回简要结果字典。"""
    print("MOCK-BROKER SIMULATION (no Alpaca connection)")
    strategy = CryptoPremiumStrategy(
        lookback=10,
        entry_threshold=1.5,
        exit_threshold=0.25,
        position_size=0.01,
    )
    mock = MockCryptoBroker()
    strategy.on_start(mock)

    set_global_seeds(SEED)
    base_prices = {sym: DEFAULT_REF_PRICES[sym] for sym in CRYPTO_SYMBOLS}
    # 从已知 UTC 资金费率时点开始，使资金费率事件捕获能够测试新增的时区感知检查。
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i in range(SIMULATION_STEPS):
        timestamp = start + timedelta(hours=i)
        data = {}
        for symbol in CRYPTO_SYMBOLS:
            base_prices[symbol] *= 1 + np.random.normal(0.001, 0.03)
            data[symbol] = {
                "open": base_prices[symbol] * 0.998,
                "high": base_prices[symbol] * 1.01,
                "low": base_prices[symbol] * 0.99,
                "close": base_prices[symbol],
                "volume": int(np.random.randint(100, 10000)),
            }
        mock.update_market(timestamp, {symbol: bar["close"] for symbol, bar in data.items()})
        strategy.on_data(timestamp, data, {}, mock)
    strategy.on_end(mock)

    signals_df = pl.DataFrame(strategy.signals) if strategy.signals else pl.DataFrame()
    funding_df = (
        pl.DataFrame(strategy.funding_events) if strategy.funding_events else pl.DataFrame()
    )
    orders_df = pl.DataFrame(mock.order_log) if mock.order_log else pl.DataFrame()
    if len(orders_df):
        assert orders_df.filter(pl.col("status") == "rejected").is_empty()
    return {
        "signals": signals_df,
        "funding_events": funding_df,
        "orders": orders_df,
        "broker": mock,
    }


# %% [markdown]
# <a id="6-live-path-alpaca-engine-wiring"></a>
#
# ## 6. 实时路径：连接 Alpaca 引擎
#
# 配置凭据并设置 `LIVE_FEED=1` 后，演示会按 `AlpacaDataFeed > SafeBroker > LiveEngine` 连接组件，并且
# 最多运行 `DEMO_DURATION_SECONDS` 秒。本 Notebook 仅在 SafeBroker 层涉及影子模式。模拟路径使用上方的
# 模拟经纪商，并非影子模式测试。


# %%
def create_alpaca_crypto_engine(strategy):
    """为加密资产实盘演示连接 AlpacaDataFeed、SafeBroker 和 LiveEngine。"""
    broker = AlpacaBroker(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY, paper=PAPER_TRADING)
    risk_state_path = get_output_dir(25, "alpaca_crypto_demo") / "risk_state.json"
    risk_config = LiveRiskConfig(
        shadow_mode=True,
        max_position_value=5_000.0,
        max_order_value=1_000.0,
        max_orders_per_minute=20,
        state_file=str(risk_state_path),
    )
    safe_broker = SafeBroker(broker, risk_config)
    feed = AlpacaDataFeed(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        symbols=CRYPTO_SYMBOLS,
        data_type="bars",
    )
    engine = LiveEngine(strategy=strategy, broker=safe_broker, feed=feed)
    for name in [
        "alpaca",
        "alpaca.data",
        "alpaca.data.live",
        "alpaca.data.live.websocket",
        "alpaca.trading.stream",
        "websockets",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)
    print(f"Risk State: {display_path(risk_state_path)}")
    return engine, safe_broker, feed, broker


# %%
async def run_live_alpaca_demo() -> dict:
    """运行显式选择的 Alpaca 模拟交易实时路径。"""
    strategy = CryptoPremiumStrategy(
        lookback=10,
        entry_threshold=1.5,
        exit_threshold=0.25,
        position_size=0.01,
    )
    engine, safe_broker, feed, raw_broker = create_alpaca_crypto_engine(strategy)
    print(
        f"Starting Alpaca crypto engine for {DEMO_DURATION_SECONDS}s; symbols {', '.join(CRYPTO_SYMBOLS)}"
    )
    try:
        await asyncio.wait_for(engine.connect(), timeout=10)
        await asyncio.wait_for(engine.run(), timeout=DEMO_DURATION_SECONDS)
    except TimeoutError:
        print("Demo duration reached")
    finally:
        feed.stop()
        await raw_broker.disconnect()

    signals_df = pl.DataFrame(strategy.signals) if strategy.signals else pl.DataFrame()
    funding_df = (
        pl.DataFrame(strategy.funding_events) if strategy.funding_events else pl.DataFrame()
    )
    return {
        "signals": signals_df,
        "funding_events": funding_df,
        "orders": pl.DataFrame(),
        "broker": safe_broker,
    }


# %%
# 分派：仅显式启用 LIVE_FEED 才会进入实时路径。
async def crypto_demo_dispatch():
    if not LIVE_FEED:
        print(f"LIVE_FEED={LIVE_FEED}: running the offline mock-broker simulation")
        return await run_simulated_crypto_demo()
    if not HAS_CREDENTIALS:
        raise RuntimeError("LIVE_FEED requires the Alpaca SDK and paper credentials")
    return await run_live_alpaca_demo()


crypto_results = run_async(crypto_demo_dispatch())

print("\nRESULTS")
print(
    f"Signals: {len(crypto_results['signals'])}; "
    f"Funding events: {len(crypto_results['funding_events'])}; "
    f"Orders: {len(crypto_results['orders'])}"
)
crypto_results["signals"]

# %%
crypto_results["funding_events"]

# %%
crypto_results["orders"]

# %% [markdown]
# **发现**：结果部分在一次重放中关联信号、资金费率事件和投资组合状态，让读者从经纪商交互的角度了解
# 策略在纯回测之外的运行情况。
#
# **交易含义**：这些时间戳仅作运行标记。Alpaca 现货持仓不会收取永续合约资金费率；生产资金费率策略
# 需要永续合约交易场所的现金流记录。
#
# %% [markdown]
# <a id="7-247-trading-considerations"></a>
#
# ## 7. 24/7 交易注意事项
#
# 部署加密资产策略时：
#
# 1. **基础设施**：
#    - 部署在云端，确保持续运行。
#    - 实施心跳监控。
#    - 妥善处理断线重连。
#
# 2. **风险管理**：
#    - 波动率较高时应设置更紧的止损。
#    - 考虑杠杆仓位的强平风险。
#    - 监控交易所维护时段。
#
# 3. **资金费率**：
#    - Binance：UTC 00:00、08:00、16:00。
#    - 跟踪资金费率，优化入场/退出时机。
#    - 长期累积的资金费率可能相当可观。

# %%
print("\n" + "=" * 60)
print("24/7 TRADING CONSIDERATIONS")
print("=" * 60)

print("\n1. Always-On Infrastructure:")
print("   - Cloud VM or container deployment")
print("   - Automatic restart on failure")
print("   - Health check endpoints")

print("\n2. Funding Rate Timing:")
print("   - Binance: 00:00, 08:00, 16:00 UTC")
print("   - Treat these as clock markers on Alpaca spot, not funding cash flows")
print("   - Reconcile actual funding PnL only on the perpetual venue")

print("\n3. Weekend Considerations:")
print("   - Liquidity may be lower")
print("   - Volatility can spike")
print("   - No 'market close' for stops")

# %% [markdown]
# **发现**：运行检查清单表明，24/7 交易既是信号问题，也是基础设施问题。
#
# **交易含义**：即使策略在回测中表现稳定，若它假设有维护时段或沿用常规股票交易时段的监控模式，仍
# 可能在实际运行中失败。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **范围映射是硬性交易场所约束，不是软性目标。** 当前 Alpaca 列表已将 ADA 纳入可映射子集。上方输出
#   会计算当前覆盖率；不受支持的永续合约需要通过其他适配器接入。
# - **部署信号是动量 z-score 代理指标，而非第 6 章溢价指数。** 生产接线需通过交易场所 feed 读取永续
#   合约和现货收盘价，计算 `(perp - spot) / spot`；策略结构相同，但 Alpaca 美元现货场所缺少相应输入序列。
# - **资金费率时段检测必须统一为 UTC。** 检查会将无时区时间戳按 UTC 处理，并在比较费率时段前转换带时区
#   的时间戳。其他时区的时钟会悄悄错过所有资金费率事件，却仍看似在检查，既不报错也不留日志。
# - **模拟路径不是影子模式。** 无凭据时，演示仅使用扁平字典 `MockCryptoBroker` 供检查；影子模式需要连接
#   真实经纪商并由 `SafeBroker` 包装，只有配置凭据的实时路径才提供此能力。
#
# **下一步**：参阅 `09_crypto_funding_deployment_loop.py`，了解以 OKX 为交易场所、面向生产的永续合约
# 部署循环。
