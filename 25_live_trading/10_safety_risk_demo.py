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
# <a id="safebroker-risk-controls-demo"></a>
#
# # SafeBroker 风险控制演示
#
# **Docker 镜像**：`ml4t`
#
# **章节位置**：25.7（运行就绪）
#
# **涉及的实现能力**：
# - ml4t.live.safety：SafeBroker、LiveRiskConfig、RiskState、RiskLimitError
# - ml4t.live.safety：VirtualPortfolio，用于影子模式下的持仓跟踪
# - 熔断开关、持仓限制、订单限制、回撤监控
#
# **核心内容**：
# 本 Notebook 使用合成经纪商，演示 SafeBroker 的六项风险控制在触发失败条件时的行为：
#
# 1. **订单规模限制**：每笔订单的最大股数和最大金额
# 2. **持仓限制**：最大金额、最大股数和总敞口
# 3. **速率限制**：每分钟的最大订单数
# 4. **资产限制**：允许或禁止交易的资产列表
# 5. **熔断开关**：重启后仍然生效的紧急停机机制
# 6. **影子模式**：VirtualPortfolio 跟踪成交情况，但不操作经纪商
#
# 另外三项控制——重复订单过滤、价格偏离检查和日损监控——可通过 `LiveRiskConfig` 配置，但本 Notebook 不演示这些控制。`13_runtime_safety_showcase` 会演示日损触发熔断开关和陈旧数据拒绝。
#
# **重要性**：
# 实时交易可能导致真实资金损失。这些防护措施构成纵深防御，用于应对程序缺陷、API 错误、误操作和失控策略。
#
# **学习目标**
# - 观察策略提出不安全请求时，各层防护如何以拒绝方式关闭。
# - 区分订单级检查、投资组合级检查和持久化熔断开关。
# - 将风险控制输出视为操作检查清单，而不是库功能介绍。
#
# **前置条件**
# - 阅读第 25.7 节关于运行就绪的内容，以及本章前文介绍的经纪商封装。
# - 了解影子模式，并理解为什么仅靠模拟交易不足以作为发布门槛。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 设置有意保持精简，因为本 Notebook 的重点是展示风险引擎的决策。轻量级模拟经纪商足以呈现故障模式和防护措施。

# %%
"""SafeBroker 风险控制演示：演练六项控制措施及影子记账。"""

import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from async_utils import run_async
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import LiveRiskConfig, RiskLimitError, SafeBroker, VirtualPortfolio
from ml4t.live.protocols import ExecutionCapability

from utils.paths import get_output_dir

print("[OK] ml4t.live risk controls imported")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# %% tags=["parameters"]
# 生产默认值；papermill 会为 CI 注入覆盖值
RATE_LIMIT_PER_MINUTE = 3
STATE_DIR = get_output_dir(25, "safety_risk_demo") / "temporary_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
MANAGED_STATE_PATHS: list[Path] = []


# %% [markdown]
# 每个风险控制场景使用唯一的状态路径，因此无需共享文件也能测试持久化行为。


# %%
def _temporary_state_path(prefix: str = "nb10_state_") -> str:
    """返回一个独立的状态路径，并跟踪对应的状态文件和日志文件。"""
    state_path = STATE_DIR / f"{prefix}{len(MANAGED_STATE_PATHS) // 2 + 1:02d}.json"
    journal_path = state_path.with_name(f"{state_path.stem}-journal{state_path.suffix}l")
    for path in (state_path, journal_path):
        path.unlink(missing_ok=True)
        MANAGED_STATE_PATHS.append(path)
    return str(state_path)


# %% [markdown]
# <a id="1-mock-broker-for-testing"></a>
#
# ## 1. 用于测试的模拟经纪商
#
# 查询接口将经纪商状态与成交机制分开。因此，每笔被拦截的订单都能归因于风险层，而不是连通性问题或市场数据噪声。


# %%
class MockBrokerQueries:
    """`SafeBroker` 所需的只读方法和连接方法。"""

    async def connect(self) -> None:
        self._connected = True
        logger.info("MockBroker: Connected")

    async def disconnect(self) -> None:
        self._connected = False
        logger.info("MockBroker: Disconnected")

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def execution_capabilities(self):
        return frozenset({ExecutionCapability.LIMIT})

    def assert_paper_trading(self) -> None:
        return None

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions.copy()

    @property
    def pending_orders(self) -> list[Order]:
        return self._pending_orders.copy()

    def get_position(self, asset: str) -> Position | None:
        return self._positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return self._positions.copy()

    async def get_pending_orders_async(self) -> list[Order]:
        return self._pending_orders.copy()

    async def get_position_async(self, asset: str) -> Position | None:
        return self._positions.get(asset)

    async def get_account_value_async(self) -> float:
        position_value = sum(
            abs(p.quantity) * (p.current_price or p.entry_price) for p in self._positions.values()
        )
        return self._cash + position_value

    async def get_cash_async(self) -> float:
        return self._cash


# %% [markdown]
# 除经纪商本地的序列号外，订单构造是纯操作。


# %%
def make_filled_order(
    broker: Any,
    asset: str,
    quantity: int,
    side: OrderSide,
    order_type: OrderType,
    limit_price: float | None,
    stop_price: float | None,
) -> Order:
    """构造一笔立即成交的合成订单。"""
    broker._order_counter += 1
    price = limit_price or 100.0
    return Order(
        asset=asset,
        side=side,
        quantity=quantity,
        order_type=order_type,
        limit_price=limit_price,
        stop_price=stop_price,
        order_id=f"MOCK-{broker._order_counter}",
        status=OrderStatus.FILLED,
        filled_quantity=quantity,
        filled_price=price,
        filled_at=datetime.now(UTC),
    )


# %% [markdown]
# 成交记账根据同一笔带符号的交易同时更新持仓数量和现金。


# %%
def apply_mock_fill(broker: Any, order: Order) -> None:
    """将一笔已成交订单应用到合成经纪商状态。"""
    asset, quantity, side = order.asset, order.quantity, order.side
    price = float(order.filled_price)
    signed_qty = quantity if side == OrderSide.BUY else -quantity
    current = broker._positions.get(asset)
    if current:
        new_qty = current.quantity + signed_qty
        if new_qty == 0:
            del broker._positions[asset]
        else:
            current.quantity = new_qty
    else:
        broker._positions[asset] = Position(
            asset=asset,
            quantity=signed_qty,
            entry_price=price,
            entry_time=datetime.now(UTC),
            current_price=price,
        )
    transaction = quantity * price
    broker._cash += transaction if side == OrderSide.SELL else -transaction


# %% [markdown]
# 可变经纪商在查询接口之外还增加了立即成交的订单提交能力。


# %%
class MockBroker(MockBrokerQueries):
    """用于演练 `SafeBroker` 控制措施的合成经纪商。"""

    def __init__(self, initial_cash: float = 100_000.0):
        self._cash = initial_cash
        self._positions: dict[str, Position] = {}
        self._pending_orders: list[Order] = []
        self._connected = False
        self._order_counter = 0

    async def submit_order_async(
        self,
        asset: str,
        quantity: int,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **_: Any,
    ) -> Order:
        """立即成交一笔订单并更新合成账户状态。"""
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)
        order = make_filled_order(self, asset, quantity, side, order_type, limit_price, stop_price)
        apply_mock_fill(self, order)
        logger.info("MockBroker: %s %s %s @ $%.2f", side.value, quantity, asset, order.filled_price)
        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        pos = self._positions.get(asset)
        if pos and pos.quantity != 0:
            side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            return await self.submit_order_async(asset, abs(pos.quantity), side)
        return None


# %% [markdown]
# <a id="2-demo-helper-function"></a>
#
# ## 2. 演示辅助函数
#
# 一个辅助函数负责运行每笔待尝试的订单并打印结果，使 Notebook 看起来像操作员控制台：请求要么获准执行，要么由控制层解释拦截原因。每种预期的放行或拦截结果都会成为可执行断言。


# %%
def run_demo(coro, expect_error: bool = False):
    """运行异步演示；如果结果不符合预期，则使 Notebook 失败。"""
    try:
        result = run_async(coro)
    except RiskLimitError as e:
        if not expect_error:
            raise AssertionError(f"Unexpected risk block: {e}") from e
        print(f"   [OK] Blocked as expected: {e}")
        return None
    if expect_error:
        raise AssertionError("Expected RiskLimitError, but the order was accepted")
    print("   [OK] Order accepted by control layer")
    return result


# %% [markdown]
# 下面的每个演示都会通过同一辅助函数报告结果，因此一眼就能区分获准订单和被拦截订单。生产环境的风险层也需要这种一致性：错误报告不一致，会让人在时间紧迫时难以诊断真实事故。

# %% [markdown]
# <a id="3-demonstration-order-size-limits"></a>
#
# ## 3. 演示：订单规模限制
#
# SafeBroker 会限制每笔订单的最大规模（股数和金额）。
#
# 第一个演示回答最简单的生产问题：一笔有缺陷的订单是否可能在其他机制来得及响应之前就造成重大损失？

# %%
print("\n" + "=" * 70)
print("DEMO 1: Order Size Limits")
print("=" * 70)

# 使用临时文件保存状态，以避免冲突
state_file = _temporary_state_path()

broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_order_shares=50,  # 每笔订单最多 50 股
    max_order_value=5_000.0,  # 每笔订单最多 5,000 美元
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 为本演示涉及的每项资产提供参考报价，以初始化数据陈旧检查。
safe_broker.record_market_snapshot("AAPL", 100.0)
safe_broker.record_market_snapshot("TSLA", 600.0)

print("\n1. Order within limits (10 shares @ $100 = $1,000):")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

print("\n2. Order exceeds share limit (100 shares, limit is 50):")
run_demo(
    safe_broker.submit_order_async("AAPL", 100, OrderSide.BUY),
    expect_error=True,
)

print("\n3. Order exceeds value limit (10 shares @ $600 = $6,000):")
# 先通过创建持仓设置价格
broker._positions["TSLA"] = Position(
    asset="TSLA",
    quantity=1,
    entry_price=600.0,
    entry_time=datetime.now(UTC),
    current_price=600.0,
)
run_demo(
    safe_broker.submit_order_async(
        "TSLA", 10, OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=600.0
    ),
    expect_error=True,
)

# %% [markdown]
# 订单规模控制会在经纪商收到请求前拦截股数过多或名义金额过大的订单，从而避免一次输入错误造成严重影响。

# %% [markdown]
# <a id="4-demonstration-position-limits"></a>
#
# ## 4. 演示：持仓限制
#
# SafeBroker 会限制最大持仓规模和总敞口。这回答了投资组合层面的问题：一连串单笔均有效的订单，是否仍可能将账户推入不安全的总体状态？

# %%
print("\n" + "=" * 70)
print("DEMO 2: Position Limits")
print("=" * 70)

# 将金额上限设得远高于待尝试持仓，以单独检验股数上限。
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=100_000.0,
    max_position_shares=100,
    max_total_exposure=200_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

print("\n1. Share cap: start with 50 shares @ $100:")
run_demo(safe_broker.submit_order_async("AAPL", 50, OrderSide.BUY))
print("\n2. Share cap: adding 60 would reach 110 shares:")
run_demo(
    safe_broker.submit_order_async("AAPL", 60, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 使用另一个经纪商实例，将单个持仓金额上限与股数上限、总敞口上限分开检验。

# %%
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())
config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=10_000.0,
    max_position_shares=200,
    max_total_exposure=200_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("MSFT", 150.0)

print("\n3. Position-value cap: 100 MSFT @ $150 would be $15,000:")
run_demo(
    safe_broker.submit_order_async(
        "MSFT", 100, OrderSide.BUY, order_type=OrderType.LIMIT, limit_price=150.0
    ),
    expect_error=True,
)

# %% [markdown]
# 第三个经纪商实例先建立两个有效持仓，然后通过新订单仅触发总敞口上限。

# %%
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())
config = LiveRiskConfig(
    execution_mode="paper",
    max_position_value=20_000.0,
    max_position_shares=200,
    max_total_exposure=15_000.0,
    max_order_value=20_000.0,
    max_order_shares=200,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
for symbol in ("AAPL", "MSFT", "GOOGL"):
    safe_broker.record_market_snapshot(symbol, 100.0)

print("\n4. Total exposure: build valid $5,000 and $8,000 positions:")
run_demo(safe_broker.submit_order_async("AAPL", 50, OrderSide.BUY))
run_demo(safe_broker.submit_order_async("MSFT", 80, OrderSide.BUY))
print("\n5. Total exposure: another $3,000 would raise exposure to $16,000:")
run_demo(
    safe_broker.submit_order_async("GOOGL", 30, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 上述每个场景都使用独立的经纪商实例，使股数上限、单个持仓金额上限和总敞口上限分别在各自账户中触发，不会被更早的控制掩盖。设置投资组合级上限，是因为故障往往来自一系列单看合理、累积后却形成不合理持仓的订单。

# %% [markdown]
# <a id="5-demonstration-rate-limiting"></a>
#
# ## 5. 演示：速率限制
#
# SafeBroker 限制每分钟的订单数。当循环无人值守时，反复出现的小错误可能与一笔超大订单同样具有破坏性，因此速率限制很重要。

# %%
print("\n" + "=" * 70)
print("DEMO 3: Rate Limiting")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_orders_per_minute=RATE_LIMIT_PER_MINUTE,
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    dedup_window_seconds=0.0,  # 本演示中禁用重复订单去重
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)

print("\nSubmitting 5 orders rapidly (limit is 3/minute):")
symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]  # 使用不同标的，避免触发重复订单去重
for sym in symbols:
    safe_broker.record_market_snapshot(sym, 100.0)
for i in range(5):
    print(f"\nOrder {i + 1} ({symbols[i]}):")
    run_demo(
        safe_broker.submit_order_async(symbols[i], 10, OrderSide.BUY),
        expect_error=(i >= 3),  # 预期第 3 笔订单之后会报错
    )

# %% [markdown]
# 尽管这批订单中的每一笔都通过了其他所有检查，速率控制仍会在第 4 笔订单处拦截。吞吐量上限可以保护账户，避免失控循环、重复信号或过于频繁的执行代码触发经纪商的速率限制封禁。

# %% [markdown]
# <a id="6-demonstration-asset-restrictions"></a>
#
# ## 6. 演示：资产限制
#
# SafeBroker 可以将交易限制在允许的资产内，也可以禁止特定资产。即使标的选择逻辑出错，这也是实时系统确保策略不超出获批范围的方式。

# %%
print("\n" + "=" * 70)
print("DEMO 4: Asset Restrictions")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

# 仅允许指定 ETF
config = LiveRiskConfig(
    execution_mode="paper",
    allowed_assets={"SPY", "QQQ", "IWM"},  # 允许列表
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 仅为 SPY 初始化报价：AAPL 会在运行陈旧检查前被资产限制检查拦截。
safe_broker.record_market_snapshot("SPY", 100.0)

print("\n1. Trading SPY (allowed):")
run_demo(safe_broker.submit_order_async("SPY", 10, OrderSide.BUY))

print("\n2. Trading AAPL (not in allowed list):")
run_demo(
    safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 现在检验禁止列表路径：对未列入禁止列表的资产进行的交易会获准执行；对任何已列出标的进行的交易都会在到达经纪商前被拒绝。

# %%
print("\n--- Testing Blocked Assets ---")
state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    blocked_assets={"TSLA", "GME", "AMC"},  # 禁止列表中的高波动股票
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
# 仅为 AAPL 初始化报价：GME 会在运行陈旧检查前被资产限制检查拦截。
safe_broker.record_market_snapshot("AAPL", 100.0)

print("\n3. Trading AAPL (not blocked):")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

print("\n4. Trading GME (blocked):")
run_demo(
    safe_broker.submit_order_async("GME", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 允许列表和禁止列表为策略可交易的资产划定了明确边界。这是运行保障，而非研究便利：它能防止标的选择缺陷将订单发送到不受支持或明确禁止的金融工具。

# %% [markdown]
# <a id="7-demonstration-kill-switch"></a>
#
# ## 7. 演示：熔断开关
#
# 熔断开关是一种重启后仍有效的紧急停机机制。遇到某些情况时，最安全的做法就是停止所有新订单，直到有人明确解除系统停机状态。

# %%
print("\n" + "=" * 70)
print("DEMO 5: Kill Switch")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    execution_mode="paper",
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    dedup_window_seconds=0.0,  # 本演示中禁用
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

print("\n1. Normal trading before kill switch:")
run_demo(safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))

print("\n2. Activating kill switch (manual emergency halt):")
safe_broker.enable_kill_switch("Manual test - simulating emergency")
print("   Kill switch activated!")

print("\n3. Attempting to trade with kill switch active:")
run_demo(
    safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY),
    expect_error=True,
)

# %% [markdown]
# 从同一状态文件重建 `SafeBroker`。如果锁存状态没有随新实例恢复，内存中的开关就毫无意义。

# %%
print("\n4. Checking state persistence...")
safe_broker.close_persistence()
new_safe_broker = SafeBroker(MockBroker(), config)
print(f"   Kill switch still active: {new_safe_broker._state.kill_switch_activated}")
print(f"   Reason: {new_safe_broker._state.kill_switch_reason}")
assert new_safe_broker._state.kill_switch_activated

print("\n5. Disabling kill switch (manual recovery):")
new_safe_broker.disable_kill_switch()
print("   Kill switch disabled!")

print("\n6. Trading after recovery:")
new_safe_broker.record_market_snapshot("AAPL", 100.0)
_ = run_demo(new_safe_broker.submit_order_async("AAPL", 10, OrderSide.BUY))
new_safe_broker.close_persistence()

# %% [markdown]
# 第二个 `SafeBroker` 从状态文件读取锁存状态，因此停机状态会在设置它的进程结束后继续生效，而不会随着内核消失。如果停机状态无法跨进程保留，重启就可能悄悄重新启用因真实风险事件而被停止的策略。

# %% [markdown]
# <a id="8-demonstration-shadow-mode"></a>
#
# ## 8. 演示：影子模式
#
# 影子模式会记录订单，但不执行订单。它使用 VirtualPortfolio 真实地跟踪持仓，以避免无限买入循环。

# %%
print("\n" + "=" * 70)
print("DEMO 6: Shadow Mode (No Broker Submission)")
print("=" * 70)

state_file = _temporary_state_path()
broker = MockBroker()
run_async(broker.connect())

config = LiveRiskConfig(
    shadow_mode=True,  # 启用影子模式
    max_order_value=50_000.0,
    max_position_value=100_000.0,
    state_file=state_file,
)
safe_broker = SafeBroker(broker, config)
safe_broker.record_market_snapshot("AAPL", 100.0)

print("\n1. Submitting order in shadow mode:")
order = run_demo(safe_broker.submit_order_async("AAPL", 100, OrderSide.BUY))

print("\n2. Checking virtual position (shadows real broker):")
pos = safe_broker.get_position("AAPL")
if pos:
    print(f"   Virtual position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
else:
    raise AssertionError("Shadow order did not update the virtual position")

print("\n3. Checking real broker position (should be empty):")
real_pos = broker.get_position("AAPL")
if real_pos:
    raise AssertionError(f"Shadow order reached the real broker: {real_pos.quantity} shares")
else:
    print("   Real broker has NO position (correct - shadow mode)")

print("\n4. Virtual portfolio account value:")
value = run_async(safe_broker.get_account_value_async())
print(f"   Virtual account value: ${value:,.2f}")

# %% [markdown]
# 影子模式会更新虚拟投资组合，而底层经纪商仍保持空仓，因此可以观察完整路由路径，又不会改变真实持仓。这使它成为端到端验证路由的第一步，先于模拟交易，更先于实时交易。

# %% [markdown]
# <a id="9-demonstration-virtualportfolio-details"></a>
#
# ## 9. 演示：VirtualPortfolio 细节
#
# VirtualPortfolio 负责跟踪影子模式下的持仓，包括加权平均成本基础和持仓方向反转。

# %%
print("\n" + "=" * 70)
print("DEMO 7: VirtualPortfolio Position Tracking")
print("=" * 70)

portfolio = VirtualPortfolio(initial_cash=100_000.0)

print("\n1. Initial state:")
print(f"   Cash: ${portfolio.cash:,.2f}")
print(f"   Positions: {len(portfolio.positions)}")

# 模拟买入订单
buy_order = Order(
    asset="AAPL",
    side=OrderSide.BUY,
    quantity=100,
    filled_quantity=100,
    filled_price=150.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(buy_order)

print("\n2. After buying 100 AAPL @ $150:")
pos = portfolio.positions.get("AAPL")
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
print(f"   Account value: ${portfolio.account_value:,.2f}")
assert pos.quantity == 100
assert pos.entry_price == 150.0
assert portfolio.account_value == 100_000.0

# %%
# 以更高价格增加持仓
buy_order2 = Order(
    asset="AAPL",
    side=OrderSide.BUY,
    quantity=100,
    filled_quantity=100,
    filled_price=160.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(buy_order2)

print("\n3. After buying 100 more AAPL @ $160 (weighted avg cost):")
pos = portfolio.positions.get("AAPL")
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
assert pos.quantity == 200
assert pos.entry_price == 155.0

# 部分卖出
sell_order = Order(
    asset="AAPL",
    side=OrderSide.SELL,
    quantity=50,
    filled_quantity=50,
    filled_price=170.0,
    status=OrderStatus.FILLED,
)
portfolio.process_fill(sell_order)

print("\n4. After selling 50 AAPL @ $170:")
pos = portfolio.positions.get("AAPL")
print(f"   Position: {pos.quantity} shares @ ${pos.entry_price:.2f}")
print(f"   Cash: ${portfolio.cash:,.2f}")
print(f"   Account value: ${portfolio.account_value:,.2f}")
assert pos.quantity == 150
assert pos.entry_price == 155.0
assert portfolio.account_value == 103_000.0

# %%
for managed_path in MANAGED_STATE_PATHS:
    for candidate in (
        managed_path,
        managed_path.with_name(f"{managed_path.name}.lock"),
        managed_path.with_name(f"{managed_path.name}.head"),
    ):
        candidate.unlink(missing_ok=True)

unexpected_state_files = list(STATE_DIR.iterdir())
assert not unexpected_state_files, f"Temporary state residue: {unexpected_state_files}"
STATE_DIR.rmdir()
print(f"[OK] Cleaned {len(MANAGED_STATE_PATHS)} managed state and journal paths")

# %% [markdown]
# 虚拟投资组合会明确记录成本基础和部分平仓，而不是将其留作实现细节。缺少这类记账的影子或模拟环境会掩盖它原本应该暴露的状态管理缺陷，而这些缺陷在实时交易中会造成资金损失。

# %% [markdown]
# <a id="summary-controls-exercised-above"></a>
#
# ## 总结：以上演示的控制措施
#
# | 控制措施 | 本 Notebook 展示的内容 |
# |---------|---------------------------|
# | **订单规模限制** | 在经纪商收到请求前拒绝超过每笔订单股数或金额上限的订单 |
# | **持仓限制** | 单个持仓金额和股数上限阻止了不安全的累积 |
# | **速率限制** | 达到每分钟上限时拦截了突发提交的有效订单 |
# | **资产限制** | 允许和禁止资产列表守住标的范围边界 |
# | **熔断开关** | 手动停机；`SafeBroker` 重建后仍保留锁存状态 |
# | **影子模式** | `VirtualPortfolio` 跟踪成交，而底层经纪商仍保持空仓 |
#
# **其他位置演示的控制措施**：
# - **重复订单过滤**和**价格偏离检查**通过 `LiveRiskConfig.dedup_window_seconds` 和 `LiveRiskConfig.max_price_deviation_pct` 配置；本 Notebook 不会将它们呈现为已执行的结果。
# - **日损回撤监控**和**陈旧数据拒绝**在 `13_runtime_safety_showcase` 中演示；该示例使同一个 `SafeBroker` 实例触发这两种故障模式，并完整锁存熔断开关。
#
# **演示依赖的其他功能**：
# - **状态持久化**：熔断开关和每日计数器在重启后仍然保留。
# - **原子写入**：状态文件通过原子 JSON 写入防止损坏。
#
# **最佳实践**：
# 1. 始终从 `shadow_mode=True` 开始。
# 2. 再逐步过渡到模拟交易。
# 3. 进行实时交易时使用保守的限制。
# 4. 监控状态文件中的熔断开关触发记录。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **纵深防御**：SafeBroker 叠加独立控制措施，避免单个配置错误导致订单不受检查。上文演示了其中六项控制；其余重复订单、误操作和回撤门槛通过相同的 `LiveRiskConfig` 接口接入，但不声称它们是本 Notebook 展示的结果。
# 2. **通过 LiveRiskConfig 配置**：订单规模、持仓敞口、速率上限和回撤阈值都是参数，而非硬编码逻辑。
# 3. **熔断开关在重启后仍有效**：紧急停机状态会跨进程重启保留，必须手动解除，从而避免意外重新启用已停止的策略。
# 4. **使用 VirtualPortfolio 的影子模式**：订单会被记录并通过真实的成本基础记账方式跟踪，而不会触及经纪商，因此这是最安全的第一步部署方式。
#
# **下一步**：将这些控制与 `08_pipeline_verification` 中的一致性检查结合起来；从影子模式转向模拟交易时，继续使用相同的 SafeBroker 配置。
