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
# <a id="pipeline-verification-backtest-vs-live-parity"></a>
#
# # 流水线验证：回测与实盘的一致性
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 25 章第 25.6 节（通过流水线验证确保技术一致性）
#
# [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 比较了两个引擎对交叉策略唯一产物——信号——
# 的处理结果。这足以展示思路，但不足以支持部署。实盘流水线即使在信号上保持一致，也可能在生成信号的
# 特征、特征输入的预测值，或信号转换出的订单规模上出现差异；这些问题分别涉及本书技术栈的不同部分。
#
# 因此要逐阶段检查一致性，并将每个阶段作为门槛，而非仅作报告。相同 K 线产生的特征必须完全一致；
# 相同特征得到的预测必须完全一致；相同信号转换成的订单规模也必须完全一致。若测试只打印差异，失败时
# 就可能无人察觉；因此下方测试套件会统计门槛，最后一个单元会对该计数作断言。
#
# **学习目标**
# - 将一致性主张拆分为多个阶段，使失败结果能够指出出问题的层。
# - 构建确定性数据带，供两条流水线共同运行，不依赖读者机器上的任何随机状态。
# - 区分不应出现的差异与预期内、必须明确声明的差异。
# - 创建一个能令持续集成运行失败的测试套件，而不是只描述测试结论。
#
# **前置条件**：[`01_unified_framework_demo`](01_unified_framework_demo.ipynb)，了解该比较的单阶段版本。

# %%
"""流水线验证：逐阶段检查回测与实盘的一致性。"""

import asyncio
import logging
import os
import sys
import tempfile
import warnings
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# 经纪商适配器会导入已弃用的 websockets 旧版模块。
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\.legacy")

import numpy as np
from async_utils import run_async
from ml4t.backtest import OrderSide, Strategy
from ml4t.backtest.types import Order, OrderStatus, OrderType
from ml4t.live import LiveRiskConfig
from ml4t.live.safety import SafeBroker, VirtualPortfolio
from ml4t.live.wrappers import ThreadSafeBrokerWrapper

from utils.reproducibility import set_global_seeds

# 这里有意设置 force=True：已导入的库可能已经为根日志记录器附加处理器；若不强制设置，basicConfig 会
# 静默无效，Notebook 的日志也不会显示。
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("pipeline_verification")

print("[OK] Components imported")

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `N_BARS` 是合成数据带中的 K 线数量。30 根足以让最长特征窗口完成预热，并保留后续各阶段用于比较的
# K 线；同时数量足够少，便于逐行检查失败情况。
#
# `SEED` 用于固定数据带。一致性测试比较的是两条流水线，因此关键不在于使用哪一条数据带，而在于每次
# 在所有机器上都使用完全相同的数据带。

# %% tags=["parameters"]
N_BARS = 30
SEED = 12345

# %%
set_global_seeds(SEED)

# %% [markdown]
# **学习目标**
# - 构建能够测试回测和实盘流水线的确定性数据。
# - 逐阶段比较特征、预测和订单逻辑。
# - 将一致性检查转化为回归测试，使行为出现差异时明确失败。

# %% [markdown]
# **发现**：在同一个 Notebook 中导入相同的回测和实盘组件，就是第一项一致性测试。如果基础设施无法在
# 单一环境中共存，那么本章关于统一框架的主张在任何策略逻辑运行之前就已失效。

# %% [markdown]
# <a id="1-define-test-strategy"></a>
#
# ## 1. 定义测试策略
#
# 策略刻意设计为确定性，使回测和实盘输出之间的任何差异都属于技术错误，而非统计波动。


# %%
@dataclass
class VerificationResult:
    """单项验证测试的结果。"""

    test_name: str
    passed: bool
    expected: Any
    actual: Any
    message: str = ""
    skipped: bool = False
    expected_difference: bool = False


# 不应为了方便而让一致性测试放过差异。任何有意的偏差都应单独声明，并通过明确的契约测试。
EXPECTED_DIFFERENCE: set[str] = set()


# %% [markdown]
# <a id="deterministic-policy-functions"></a>
#
# ### 确定性策略函数
#
# 这些纯函数隔离了两个执行路径都必须复现的四项决策。


# %%
def compute_features(prices: list[float], lookback: int) -> dict[str, float]:
    """根据最近的完整回看窗口计算特征向量。"""
    if len(prices) < lookback:
        return {}
    values = np.asarray(prices[-lookback:])
    returns = np.diff(values) / values[:-1]
    return {
        "momentum": (values[-1] / values[0]) - 1,
        "volatility": float(np.std(returns)),
        "mean": float(np.mean(values)),
        "current": float(values[-1]),
    }


# %% [markdown]
# 预测采用固定线性规则，因此出现差异时只能来自实现偏移。


# %%
def compute_prediction(features: dict[str, float]) -> float:
    """将完整特征向量映射为一个确定性评分。"""
    if not features:
        return 0.0
    return (
        features["momentum"] * 0.5
        - features["volatility"] * 0.3
        + (features["current"] / features["mean"] - 1) * 0.2
    )


# %% [markdown]
# 持仓状态会限制入场和退出；处于不交易区间时唯一的动作是 HOLD。


# %%
def compute_signal(prediction: float, threshold: float, has_position: bool) -> str:
    """根据评分和当前持仓状态生成订单意图。"""
    if prediction > threshold and not has_position:
        return "BUY"
    if prediction < -threshold and has_position:
        return "SELL"
    return "HOLD"


# %% [markdown]
# 固定比例仓位规模使一致性测试专注于输入和状态是否相同。


# %%
def compute_size(signal: str, price: float, cash: float, position_quantity: int) -> int:
    """根据现金计算入场规模，并将退出数量限制在当前多头仓位以内。"""
    if signal == "HOLD":
        return 0
    target = max(0, int(cash * 0.1 / price))
    return target if signal == "BUY" else min(target, max(0, position_quantity))


# %% [markdown]
# 成交记录会在订单提交后捕获实际订单和经纪商状态。


# %%
def fill_record(
    timestamp: datetime,
    symbol: str,
    signal: str,
    size: int,
    price: float,
    order: Order,
    broker: Any,
) -> dict[str, Any]:
    positions = tuple(
        sorted((asset, int(item.quantity)) for asset, item in broker.positions.items())
    )
    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "signal": signal,
        "size": size,
        "price": price,
        "order_id": order.order_id,
        "status": order.status.value,
        "filled_quantity": int(order.filled_quantity),
        "filled_price": float(order.filled_price),
        "cash": float(broker.get_cash()),
        "positions": positions,
    }


# %% [markdown]
# 逐代码处理步骤会在提交可执行意图前，记录所有中间值。


# %%
def process_symbol(strategy: Any, timestamp: datetime, symbol: str, bar: dict, broker: Any) -> None:
    """使一个代码完整经过决策流水线。"""
    prices = strategy.prices.setdefault(symbol, deque(maxlen=strategy.lookback + 5))
    close = bar["close"]
    prices.append(close)
    features = compute_features(list(prices), strategy.lookback)
    strategy.feature_log.append(
        {"timestamp": timestamp, "symbol": symbol, "features": features.copy()}
    )
    if not features:
        return

    prediction = compute_prediction(features)
    strategy.prediction_log.append(
        {"timestamp": timestamp, "symbol": symbol, "prediction": prediction}
    )
    position = broker.get_position(symbol)
    signal = compute_signal(
        prediction, strategy.threshold, bool(position and position.quantity > 0)
    )
    strategy.signal_log.append(
        {"timestamp": timestamp, "symbol": symbol, "signal": signal, "prediction": prediction}
    )
    if signal == "HOLD":
        return

    cash = broker.get_cash()
    position_quantity = int(position.quantity) if position else 0
    size = compute_size(signal, close, cash, position_quantity)
    if size <= 0:
        return
    side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
    order = broker.submit_order(symbol, size, side=side)
    strategy.order_log.append(fill_record(timestamp, symbol, signal, size, close, order, broker))


# %% [markdown]
# <a id="verifiable-strategy"></a>
#
# ### 可验证策略
#
# 策略自身维护状态，并将每个代码交由上方可观测的决策步骤处理。


# %%
class VerifiableStrategy(Strategy):
    """带有阶段日志的策略，供回测与实盘比较。"""

    def __init__(self, lookback: int = 10, threshold: float = 0.02):
        self.lookback = lookback
        self.threshold = threshold
        self.prices: dict[str, deque] = {}
        self.feature_log: list[dict] = []
        self.prediction_log: list[dict] = []
        self.signal_log: list[dict] = []
        self.order_log: list[dict] = []

    def on_start(self, broker: Any) -> None:
        logger.info("VerifiableStrategy started")

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker: Any) -> None:
        for symbol, bar in data.items():
            process_symbol(self, timestamp, symbol, bar, broker)

    def on_end(self, broker: Any) -> None:
        logger.info("Strategy ended: %s orders", len(self.order_log))


# %% [markdown]
# <a id="2-create-test-data"></a>
#
# ## 2. 生成测试数据
#
# 回测和实盘都会处理的确定性测试数据。
#
# 确定性在此处至关重要，因为任何随机性都会削弱差异与产生差异的代码路径之间的因果联系。本 Notebook
# 要隔离的是技术偏差，而非市场噪声。

# %% [markdown]
# 一致性测试的可靠程度取决于两条流水线读取的数据带，因此它必须在所有机器上完全相同。固定随机数生成器
# 种子是简单的一半；更难的是，不能使用 Python 内置 `hash()` 派生每个代码的偏移量：除非解释器启动时
# 设置固定 `PYTHONHASHSEED`，否则字符串的 `hash()` 会按进程随机化，而 Notebook 无法为自身设置该变量。
# 这样两次运行就会读取不同数据带，任何差异都无法归因。因此这里直接写出偏移量。

# %%
set_global_seeds(SEED)

SYMBOLS = ["SPY", "QQQ"]
SYMBOL_OFFSETS = {"SPY": 101, "QQQ": 202}


# %%
def generate_test_data() -> list[tuple[datetime, dict]]:
    """生成确定性的 OHLCV K 线。"""
    data = []
    base_prices = {"SPY": 500.0, "QQQ": 400.0}

    for i in range(N_BARS):
        timestamp = datetime(2025, 1, 1, 10, 0) + timedelta(minutes=i)
        bar_data = {}

        for symbol in SYMBOLS:
            np.random.seed(SEED + i * 100 + SYMBOL_OFFSETS[symbol])
            # SPY 先上涨再下跌，QQQ 走势相反，以确保测试框架会覆盖 BUY 和 SELL 订单路径，而不仅只有 HOLD。
            regime = 1.0 if i < N_BARS // 2 else -1.0
            direction = regime if symbol == "SPY" else -regime
            change = direction * 0.004 + np.random.normal(0, 0.0005)
            base_prices[symbol] *= 1 + change
            price = base_prices[symbol]

            bar_data[symbol] = {
                "open": price * 0.999,
                "high": price * 1.002,
                "low": price * 0.998,
                "close": price,
                "volume": 1000000,
            }

        data.append((timestamp, bar_data))

    return data


# %%
TEST_DATA = generate_test_data()
print(f"[OK] Generated {len(TEST_DATA)} test bars for {SYMBOLS}")

# %% [markdown]
# **发现**：上方生成的 K 线构成两个引擎共用的输入数据带。正是这条共享数据带，使 Notebook 可以将差异
# 归因于实现细节，而非市场状态不同。

# %% [markdown]
# <a id="3-run-backtest-pipeline"></a>
#
# ## 3. 运行回测流水线
#
# 回测运行会生成参考输出。后续每项比较都会检查实盘风格路径能否在相同合成市场数据带上复现相同的特征值、
# 预测和订单意图。


# %%
class TestDataFeed:
    """用于重放测试数据的简单 feed。"""

    def __init__(self, data: list):
        self._data = data
        self._index = 0
        self._running = False

    async def start(self):
        self._running = True
        self._index = 0

    def stop(self):
        self._running = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._running or self._index >= len(self._data):
            raise StopAsyncIteration
        timestamp, bar_data = self._data[self._index]
        self._index += 1
        await asyncio.sleep(0.001)  # 最小延迟
        return timestamp, bar_data, {}

    @property
    def stats(self):
        return {"bars": self._index}


# %% [markdown]
# <a id="in-memory-reference-broker"></a>
#
# ### 内存参考经纪商
#
# 参考经纪商会立即按最近的合成价格成交，并更新一个虚拟投资组合。


# %%
class BacktestBroker:
    """用于参考重放的最简同步经纪商。"""

    order_prefix = "BT"

    def __init__(self):
        self._portfolio = VirtualPortfolio(initial_cash=100_000.0)
        self._prices: dict[str, float] = {}
        self._next_order_id = 1

    @property
    def positions(self):
        return self._portfolio.positions

    def get_position(self, asset):
        return self._portfolio.positions.get(asset)

    def get_cash(self):
        return self._portfolio.cash

    def update_price(self, symbol, price):
        self._prices[symbol] = price

    def submit_order(self, asset, quantity, side=None, **kwargs):
        price = self._prices.get(asset, 100.0)
        order_id = f"{self.order_prefix}-{self._next_order_id:04d}"
        self._next_order_id += 1
        order = Order(
            asset=asset,
            side=side or OrderSide.BUY,
            quantity=quantity,
            order_type=OrderType.MARKET,
            order_id=order_id,
            status=OrderStatus.FILLED,
            created_at=datetime.now(),
            filled_price=price,
            filled_quantity=quantity,
        )
        self._portfolio.process_fill(order)
        return order


# %% [markdown]
# <a id="backtest-driver"></a>
#
# ### 回测驱动程序
#
# 参考驱动程序会记录每个阶段，不使用线程或风险控制包装器。


# %%
backtest_strategy = VerifiableStrategy(lookback=10, threshold=0.01)


async def run_backtest():
    """通过参考策略和经纪商重放固定数据带。"""

    broker = BacktestBroker()
    backtest_strategy.on_start(broker)

    for timestamp, bar_data in TEST_DATA:
        for symbol, bar in bar_data.items():
            broker.update_price(symbol, bar["close"])
        backtest_strategy.on_data(timestamp, bar_data, {}, broker)

    backtest_strategy.on_end(broker)


# %%
print("BACKTEST PIPELINE")
backtest_executed = False
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        run_async(run_backtest())
    backtest_executed = True
except RuntimeError as _e:
    if "Timeout" in str(_e) or "task" in str(_e).lower():
        print(f"Async backtest skipped (Papermill environment): {_e}")
    else:
        raise

print("\nBacktest Results:")
print(f"   Features computed: {len(backtest_strategy.feature_log)}")
print(f"   Predictions made: {len(backtest_strategy.prediction_log)}")
print(f"   Signals generated: {len(backtest_strategy.signal_log)}")
print(f"   Orders submitted: {len(backtest_strategy.order_log)}")
if backtest_strategy.order_log:
    print(f"   Final cash: ${backtest_strategy.order_log[-1]['cash']:,.2f}")
    print(f"   Final positions: {backtest_strategy.order_log[-1]['positions']}")

# %% [markdown]
# **发现**：回测运行在固定合成数据带上，为流水线的每个阶段确立参考计数。
#
# **交易含义**：若没有这样的基线运行，后续实盘风格路径出现差异时就很难分类，因为缺少公认正确的输出
# 供比较。
#
# %% [markdown]
# <a id="4-run-live-pipeline-simulated"></a>
#
# ## 4. 运行实盘流水线（模拟）
#
# 实盘流水线使用模拟基础设施，使 Notebook 可以隔离框架行为，而不引入经纪商或网络噪声。

# %%
print("\n" + "=" * 60)
print("LIVE PIPELINE (Simulated)")
print("=" * 60)

live_strategy = VerifiableStrategy(lookback=10, threshold=0.01)


def _temporary_state_path() -> str:
    """返回一个不存在的临时路径，供 SafeBroker 保存状态。"""
    fd, name = tempfile.mkstemp(prefix="nb08_safe_broker_", suffix=".json")
    os.close(fd)
    Path(name).unlink(missing_ok=True)
    return name


# %% [markdown]
# 实盘风格经纪商增加 `SafeBroker` 所需的异步接口，同时复用参考经纪商相同的成交记账逻辑。


# %%
class LiveBroker(BacktestBroker):
    """围绕内存参考经纪商构建的异步适配器。"""

    order_prefix = "LIVE"

    def __init__(self):
        super().__init__()
        self._connected = False

    @property
    def execution_capabilities(self):
        return frozenset()

    async def connect(self):
        self._connected = True

    async def disconnect(self):
        self._connected = False

    async def is_connected_async(self):
        return self._connected

    @property
    def pending_orders(self):
        return []

    async def get_positions_async(self):
        return self.positions

    async def get_account_value_async(self):
        return self._portfolio.cash

    async def get_cash_async(self):
        return self._portfolio.cash

    async def submit_order_async(self, asset, quantity, side=None, **kwargs):
        return self.submit_order(asset, quantity, side=side, **kwargs)

    async def cancel_order_async(self, order_id):
        return False

    async def close_position_async(self, asset):
        return None


# %% [markdown]
# 实盘驱动程序会增加风险包装器和同步策略适配器，然后重放相同的数据带。


# %%
async def run_live():
    """使用实盘风格包装器在固定数据带上运行策略。"""
    broker = LiveBroker()
    state_path = Path(_temporary_state_path())
    risk_config = LiveRiskConfig(
        shadow_mode=True,
        max_position_value=100_000.0,
        max_order_value=50_000.0,
        dedup_window_seconds=0.0,
        state_file=str(state_path),
    )
    safe_broker = SafeBroker(broker, risk_config)
    loop = asyncio.get_running_loop()
    wrapped_broker = ThreadSafeBrokerWrapper(safe_broker, loop)
    feed = TestDataFeed(TEST_DATA)
    try:
        await safe_broker.connect()
        live_strategy.on_start(wrapped_broker)
        await feed.start()
        async for timestamp, data, context in feed:
            for symbol, bar in data.items():
                broker.update_price(symbol, bar["close"])
                safe_broker.record_market_snapshot(symbol, bar["close"], timestamp)
            await asyncio.to_thread(live_strategy.on_data, timestamp, data, context, wrapped_broker)
        live_strategy.on_end(wrapped_broker)
    finally:
        feed.stop()
        await safe_broker.disconnect()
        state_path.unlink(missing_ok=True)


# %%
live_executed = False
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        run_async(run_live())
    live_executed = True
except RuntimeError as _e:
    if "Timeout" in str(_e) or "task" in str(_e).lower():
        print(f"Async live test skipped (Papermill environment): {_e}")
    else:
        raise

print("\nLive Results:")
print(f"   Features computed: {len(live_strategy.feature_log)}")
print(f"   Predictions made: {len(live_strategy.prediction_log)}")
print(f"   Signals generated: {len(live_strategy.signal_log)}")
print(f"   Orders submitted: {len(live_strategy.order_log)}")
if live_strategy.order_log:
    print(f"   Final cash: ${live_strategy.order_log[-1]['cash']:,.2f}")
    print(f"   Final positions: {live_strategy.order_log[-1]['positions']}")

# %% [markdown]
# **发现**：实盘风格重放会在相同数据上生成第二份经过完整埋点的流水线轨迹。这样就能将回测与实盘的比较
# 从直觉判断变为可测量的比较。
#
# **交易含义**：技术一致性应通过相同输入和记录的阶段输出进行验证，而不能从汇总收益大致相似推断。
#
# %% [markdown]
# <a id="5-verification-tests"></a>
#
# ## 5. 验证测试
#
# 验证测试会逐阶段比较回测和实盘输出，是判断一致性是否保持、是否破坏的发布门槛。


# %%
TEST_NAMES = (
    "Feature Count Parity",
    "Feature Value Parity",
    "Prediction Parity",
    "Signal Parity",
    "Order Count Parity",
    "Order Fill Parity",
    "Cash Path Parity",
    "Position Path Parity",
    "Order ID Uniqueness",
)


# %% [markdown]
# 若某条路径跳过执行，会生成明确的失败记录并保留原因，不会提升该候选版本。


# %%
def skipped_results() -> list[VerificationResult]:
    """任一重放未执行时，构造完整的失败结果集。"""
    message = "SKIPPED: one replay did not execute, so parity cannot be evaluated"
    return [
        VerificationResult(
            test_name=name,
            passed=False,
            expected="N/A",
            actual="N/A",
            message=message,
            skipped=True,
            expected_difference=name in EXPECTED_DIFFERENCE,
        )
        for name in TEST_NAMES
    ]


# %% [markdown]
# 检查数量是否一致，避免基于 zip 的值比较掩盖记录缺失。


# %%
def count_result(name: str, reference: list[dict], candidate: list[dict]) -> VerificationResult:
    """比较流水线某一阶段的完整记录数量。"""
    return VerificationResult(
        test_name=name,
        passed=len(reference) == len(candidate),
        expected=len(reference),
        actual=len(candidate),
        message=f"Backtest: {len(reference)}, Live: {len(candidate)}",
    )


# %% [markdown]
# 记录一致性检查身份标识和值；只有指定的浮点字段允许使用容差。


# %%
def matching_records(
    reference: list[dict],
    candidate: list[dict],
    fields: tuple[str, ...],
    float_fields: tuple[str, ...] = (),
) -> int:
    """统计有序记录中指定字段匹配的数量。"""
    matches = 0
    for left, right in zip(reference, candidate, strict=False):
        same = True
        for field in fields:
            if field in float_fields:
                same &= abs(float(left[field]) - float(right[field])) < 1e-10
            else:
                same &= left[field] == right[field]
        matches += int(same)
    return matches


# %% [markdown]
# 若日志为空或数量不同，序列比较就会失败，避免无意义的空比较通过测试。


# %%
def sequence_result(
    name: str,
    reference: list[dict],
    candidate: list[dict],
    fields: tuple[str, ...],
    float_fields: tuple[str, ...] = (),
) -> VerificationResult:
    """比较两份完整、有序的阶段日志。"""
    matches = matching_records(reference, candidate, fields, float_fields)
    complete = bool(reference) and len(reference) == len(candidate)
    ratio = matches / len(reference) if complete else 0.0
    return VerificationResult(
        test_name=name,
        passed=ratio == 1.0,
        expected=1.0,
        actual=ratio,
        message=f"{matches}/{len(reference)} reference records match",
    )


# %% [markdown]
# 每条执行路径还必须生成唯一订单 ID，才能审计成交情况。


# %%
def unique_order_ids_result(reference: list[dict], candidate: list[dict]) -> VerificationResult:
    """分别要求两条执行路径都生成非空且唯一的订单 ID。"""
    reference_ids = [record["order_id"] for record in reference]
    candidate_ids = [record["order_id"] for record in candidate]
    passed = bool(reference_ids) and len(reference_ids) == len(set(reference_ids))
    passed &= bool(candidate_ids) and len(candidate_ids) == len(set(candidate_ids))
    return VerificationResult(
        test_name="Order ID Uniqueness",
        passed=passed,
        expected="unique IDs on both paths",
        actual=f"backtest={reference_ids}; live={candidate_ids}",
        message=f"Backtest: {len(set(reference_ids))}/{len(reference_ids)} unique; "
        f"Live: {len(set(candidate_ids))}/{len(candidate_ids)} unique",
    )


# %% [markdown]
# 第一组结果覆盖提交订单前的特征、预测和信号。


# %%
def pipeline_results(bt: VerifiableStrategy, live: VerifiableStrategy) -> list[VerificationResult]:
    """比较订单提交之前的确定性决策流水线。"""
    return [
        count_result("Feature Count Parity", bt.feature_log, live.feature_log),
        sequence_result(
            "Feature Value Parity",
            bt.feature_log,
            live.feature_log,
            ("timestamp", "symbol", "features"),
        ),
        sequence_result(
            "Prediction Parity",
            bt.prediction_log,
            live.prediction_log,
            ("timestamp", "symbol", "prediction"),
            ("prediction",),
        ),
        sequence_result(
            "Signal Parity",
            bt.signal_log,
            live.signal_log,
            ("timestamp", "symbol", "signal"),
        ),
    ]


# %% [markdown]
# 第二组检查已提交订单、实际成交和经纪商状态路径。


# %%
def execution_results(bt: VerifiableStrategy, live: VerifiableStrategy) -> list[VerificationResult]:
    """比较订单成交情况和成交后的经纪商状态。"""
    return [
        count_result("Order Count Parity", bt.order_log, live.order_log),
        sequence_result(
            "Order Fill Parity",
            bt.order_log,
            live.order_log,
            (
                "timestamp",
                "symbol",
                "signal",
                "size",
                "price",
                "status",
                "filled_quantity",
                "filled_price",
            ),
            ("price", "filled_price"),
        ),
        sequence_result("Cash Path Parity", bt.order_log, live.order_log, ("cash",), ("cash",)),
        sequence_result("Position Path Parity", bt.order_log, live.order_log, ("positions",)),
        unique_order_ids_result(bt.order_log, live.order_log),
    ]


# %% [markdown]
# 发布门槛将两组结果合并；若任一重放被跳过，则按失败处理。


# %%
def run_verification_tests() -> list[VerificationResult]:
    """运行完整的一致性契约。"""
    if not (backtest_executed and live_executed):
        return skipped_results()
    return pipeline_results(backtest_strategy, live_strategy) + execution_results(
        backtest_strategy, live_strategy
    )


# %% [markdown]
# 面向读者的报告会显示所有检查，包括跳过的检查和有意设置差异的阶段。


# %%
print("\n" + "=" * 60)
print("VERIFICATION RESULTS")
print("=" * 60)
results = run_verification_tests()


# %% [markdown]
# 简洁的状态标签可使 Notebook 和 CI 输出中的详细表格保持易读。


# %%
def result_status(result: VerificationResult) -> str:
    if result.skipped:
        return "[SKIP]"
    if result.passed:
        return "[OK] PASS"
    if result.expected_difference:
        return "[EXPECTED] DIFF"
    return "[FAIL] FAIL"


# %%
for result in results:
    print(f"\n{result_status(result)}: {result.test_name}")
    print(f"   {result.message}")
    if not result.passed and not result.skipped:
        print(f"   Expected: {result.expected}")
        print(f"   Actual: {result.actual}")

# %% [markdown]
# **发现**：验证部分将多个一致性问题整理为明确的通过/失败测试，使部署就绪状态成为 CI 系统可以强制
# 检查的产物。
#
# **交易含义**：若不自动执行一致性检查，团队最终会在时间压力下跳过它们，回测与实盘之间的差距就会
# 再次以运行事故的形式出现。
#
# %% [markdown]
# <a id="6-regression-test-output"></a>
#
# ## 6. 回归测试输出
#
# 此摘要采用适合 CI 集成的格式，使 Notebook 成为可复现的部署门槛，而不只是叙述性演示。

# %%
print("\n" + "=" * 60)
print("CI REGRESSION TEST SUMMARY")
print("=" * 60)

# CI 门槛只统计实际运行、且不属于 EXPECTED_DIFFERENCE 的测试。跳过的测试和已明确声明的差异不计入
# 通过/失败数量。当前测试框架不预期任何差异。
gate_results = [r for r in results if not r.skipped and not r.expected_difference]
passed = sum(1 for r in gate_results if r.passed)
failed = sum(1 for r in gate_results if not r.passed)
skipped = sum(1 for r in results if r.skipped)
expected_diff = sum(1 for r in results if r.expected_difference)

print(f"\nGate tests passed:  {passed}/{len(gate_results)}")
print(f"Gate tests failed:  {failed}/{len(gate_results)}")
print(f"Expected differences (informational): {expected_diff}")
print(f"Skipped:           {skipped}")

if skipped == len(results):
    print("\n[FAIL] LIVE PIPELINE NOT EXECUTED")
    print("   Parity could not be evaluated; this candidate cannot be promoted")
    exit_code = 1
elif failed == 0 and len(gate_results) > 0:
    print("\n[OK] ALL GATED VERIFICATION TESTS PASSED")
    print("   Technical parity confirmed between backtest and live pipelines")
    exit_code = 0
else:
    print("\n[FAIL] VERIFICATION FAILED")
    print("   Investigate failing tests before deploying live")
    for r in gate_results:
        if not r.passed:
            print(f"   - {r.test_name}: {r.message}")
    exit_code = 1

print(f"\nExit code: {exit_code}")

# %% [markdown]
# **发现**：CI 风格摘要将 Notebook 结果转换为机器可读的发布门槛。
#
# **交易含义**：只有能够向自动化工具明确报告一致性通过或失败的代码路径，才应部署到生产环境。
#
# %% [markdown]
# <a id="pytest-assertion-pattern"></a>
#
# ## Pytest 断言模式
#
# 库级测试套件会直接断言相同的一致性条件。下方模式模拟了将本 Notebook 升级为 CI 测试框架的项目中，
# `tests/live/test_parity.py` 应包含的内容。


# %%
def test_parity_gate(results: list[VerificationResult]) -> None:
    """用于一致性门槛的 Pytest 断言模式。

    若流水线被跳过，则说明未评估一致性，因此会阻止提升候选版本。EXPECTED_DIFFERENCE 结果仅供参考，
    只有受门槛约束的结果必须通过。
    """
    if all(r.skipped for r in results):
        raise AssertionError("Live pipeline did not execute; parity gate is incomplete")

    gated = [r for r in results if not r.skipped and not r.expected_difference]
    failed = [r for r in gated if not r.passed]
    assert not failed, "Parity gate failed: " + ", ".join(r.test_name for r in failed)


if __name__ == "__main__":
    test_parity_gate(results)

# %%
print("\n" + "=" * 60)
print("PIPELINE VERIFICATION COMPLETE")
print("=" * 60)
if skipped == len(results):
    print("Result: [FAIL] live pipeline did not execute")
elif failed == 0:
    print(
        f"Result: [OK] {passed}/{len(gate_results)} gated tests passed; "
        f"{expected_diff} expected differences"
    )
else:
    print(f"Result: [FAIL] {failed}/{len(gate_results)} gated tests failed")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **四个一致性阶段分别捕捉不同类型的错误。** 特征一致性会发现数据顺序和浮点运算顺序问题；预测一致性
#   会发现模型版本或预处理偏移；信号一致性会发现阈值或持仓状态错误；订单一致性会发现仓位计算和取整差异。
# - **在单独契约证明某项差异合理之前，差异都应视为失败。** 两条路径使用相同数据带，因此特征数量、身份
#   标识和值都必须完全匹配；测试框架不会放过预热差异。
# - **跳过不等于通过。** 若实盘流水线无法执行（例如受 Papermill 异步限制），测试框架会报告 `FAIL`，
#   而不是基于空实盘日志让一致性测试通过。两条路径都实际执行前，候选版本不能提升。
# - **确定性测试仍须覆盖决策路径。** 固定的逐代码种子偏移量和两阶段数据带可跨进程复现，同时确保实际
#   触发 BUY 和 SELL 比较，而不是执行空测试。
#
# **下一步**：将同一一致性测试框架扩展到真实特征流水线和已保存模型产物；每当经纪商包装器、仓位计算
# 逻辑或预处理代码发生变化时，都应重新运行。
