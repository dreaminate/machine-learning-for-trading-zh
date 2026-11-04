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
# <a id="runtime-safety-showcase-stale-data-kill-switch-reconciliation-health"></a>
#
# # 运行时安全演示：陈旧数据、熔断开关、对账与健康状态
#
# **Docker 镜像**：`ml4t`
#
# **章节位置**：25.7（运行就绪）
#
# **涉及的实现能力**：
# - `ml4t.live.safety`：强制执行 `max_data_staleness_seconds` 和 `max_daily_loss`
# - `ml4t.live.safety`：持久化 `RiskState`，以及 `SafeBroker.connect()` 的启动对账
# - `ml4t.live.engine`：`LiveEngine.runtime_status()`，以及 `ok` / `waiting_for_data` /
#   `feed_silent` / `idle_market_closed` / `broker_disconnected` / `stopped` 健康状态
# - 将 `ml4t-live` CLI 用作进程外的操作界面
#
# **本 Notebook 的用途**
#
# `10_safety_risk_demo` 介绍了可配置的风险范围，即策略作者向操作者开放的各项设置。本 Notebook 检验运行时信任契约：在实时部署必须承受的故障场景中，*发生故障时*会怎样。只有当它所防范的条件出现时，控制措施确实会触发，预检清单才有意义。这里会逐一将每项控制推入其设计要应对的故障模式。
#
# **学习目标**
# - 观察 `SafeBroker` 如何拒绝基于陈旧 `MarketSnapshot` 的订单，以及日损超限后的订单；并确认重建 `SafeBroker` 后熔断开关仍处于锁存状态。
# - 检查由故意制造偏差的持久化状态文件生成的不干净 `reconciliation_report`，然后解决偏差并重新连接，获得干净报告。
# - 读取 `LiveEngine.runtime_status()`，观察引擎如何切换经过 §25.7 定义的健康状态。
# - 使用 `ml4t-live` CLI 在进程外检查持久化状态文件。
#
# **前置条件**
# - 安装 `pyproject.toml` 锁定版本的 `ml4t-live`（在仓库根目录运行 `uv sync`）。
# - 阅读 §25.7 了解运行要求；阅读 `10_safety_risk_demo` 了解可配置的风险范围。
# - 不需要经纪商凭据或交易所访问权限：所有演示都使用合成经纪商。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 导入依赖、设置日志，并构造满足 `SafeBroker` 所需协议的最小异步经纪商。合成经纪商有意保留状态，使每个演示都能在不连接实时交易场所的情况下，设置其持仓、订单和账户价值快照。

# %%
"""运行时安全演示：陈旧数据、日损、对账和引擎健康状态。"""

import asyncio
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from ml4t.backtest.strategy import Strategy
from ml4t.backtest.types import Order, OrderSide, OrderStatus, OrderType, Position
from ml4t.live import LiveRiskConfig, RiskLimitError, RiskState, SafeBroker
from ml4t.live.engine import LiveEngine

from utils.paths import get_output_dir

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_demo(awaitable):
    """在 Notebook 内核当前事件循环之外运行异步演示。"""
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(awaitable)).result()


# %% tags=["parameters"]
# 生产默认值；papermill 可能会注入覆盖值
STALE_DATA_WAIT_SECONDS = 1.5  # 使用陈旧数据重试前等待的时间
KILL_SWITCH_LOSS_USD = 1_000.0  # 触发熔断的合成权益回撤
HEALTH_OBSERVATION_SECONDS = 6  # 观察引擎健康状态所用的总墙上时间
STATE_DIR = get_output_dir(25, "runtime_safety_showcase") / "temporary_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="a-synthetic-broker"></a>
#
# ### 合成经纪商
#
# 查询接口只公开 `SafeBroker` 需要的状态。订单提交在单独的单元中实现，使读者能够区分经纪商状态读取与经纪商状态修改。


# %%
class DemoBrokerQueries:
    """`SafeBroker` 所需的连接方法和只读方法。"""

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def is_connected_async(self) -> bool:
        return self._connected

    @property
    def execution_capabilities(self):
        return frozenset()

    def assert_paper_trading(self) -> None:
        return None

    def get_position(self, asset: str) -> Position | None:
        return self.positions.get(asset)

    async def get_position_async(self, asset: str) -> Position | None:
        return self.positions.get(asset)

    async def get_positions_async(self) -> dict[str, Position]:
        return dict(self.positions)

    async def get_pending_orders_async(self) -> list[Order]:
        return list(self.pending_orders)

    async def get_account_value_async(self) -> float:
        return self.account_value

    async def get_cash_async(self) -> float:
        return self.account_value


# %% [markdown]
# 可变经纪商只会在本地追加合成订单，不会建立外部连接。


# %%
class DemoBroker(DemoBrokerQueries):
    def __init__(
        self,
        *,
        positions: dict[str, Position] | None = None,
        pending_orders: list[Order] | None = None,
        account_value: float = 100_000.0,
    ) -> None:
        self._connected = False
        self.positions = dict(positions or {})
        self.pending_orders = list(pending_orders or [])
        self.account_value = float(account_value)
        self._order_counter = 0

    async def submit_order_async(
        self,
        asset: str,
        quantity: float,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        **_: Any,
    ) -> Order:
        if side is None:
            side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            quantity = abs(quantity)
        self._order_counter += 1
        order = Order(
            asset=asset,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            order_id=f"DEMO-{self._order_counter:04d}",
            status=OrderStatus.PENDING,
            created_at=datetime.now(UTC),
        )
        self.pending_orders.append(order)
        return order

    async def cancel_order_async(self, order_id: str) -> bool:
        return False

    async def close_position_async(self, asset: str) -> Order | None:
        return None


# %% [markdown]
# <a id="1-stale-data-rejection"></a>
#
# ## 1. 陈旧数据拒绝
#
# 每当引擎收到 K 线，`SafeBroker` 都会为相应资产保存一个 `MarketSnapshot`。每笔订单意图都会根据该快照的时间跨度和
# `LiveRiskConfig.max_data_staleness_seconds` 进行检查。若快照已超过这一阈值，就会抛出 `RiskLimitError`，因为此时最新已知价格已不够可靠，无法据此确定订单规模。
#
# 下方演示将陈旧阈值设为 1 秒，先使用新鲜快照接受一笔订单，再等待超过阈值后提交另一笔订单。第二笔订单必须失败。系统不会重试，也不会回退到陈旧价格：策略会等待新数据，或者停止操作。


# %%
def _temp_state_path(prefix: str) -> Path:
    """返回独立 Notebook 输出目录中一个尚不存在的路径。"""
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=STATE_DIR)
    os.close(fd)
    p = Path(name)
    p.unlink(missing_ok=True)
    return p


def _cleanup_state_path(path: Path) -> None:
    """删除临时风险状态文件及其默认同级日志文件。"""
    journal = path.with_name(f"{path.stem}-journal{path.suffix or '.json'}l")
    for candidate in (
        path,
        path.with_name(f"{path.name}.lock"),
        journal,
        journal.with_name(f"{journal.name}.lock"),
        journal.with_name(f"{journal.name}.head"),
    ):
        candidate.unlink(missing_ok=True)


stale_state = _temp_state_path("nb13_stale_")
stale_broker = DemoBroker()
stale_safe = SafeBroker(
    stale_broker,
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_data_staleness_seconds=1.0,
        state_file=str(stale_state),
    ),
)
run_demo(stale_safe.connect())

# 使用新鲜快照，订单获准
stale_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
fresh_order = run_demo(stale_safe.submit_order_async("DEMO", 10))
print(f"fresh_data_order: accepted ({fresh_order.order_type.value} {fresh_order.quantity} DEMO)")

# 等待时间超过陈旧阈值
time.sleep(STALE_DATA_WAIT_SECONDS)

try:
    run_demo(stale_safe.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"stale_data_block: {exc}")
else:
    raise AssertionError("Stale market data did not block the second order")

run_demo(stale_safe.disconnect())
_cleanup_state_path(stale_state)

# %% [markdown]
# 第二笔订单不会到达经纪商适配器；`RiskLimitError` 同时包含测得的时间跨度和配置阈值，操作者可据此决定是放宽陈旧窗口、调查数据源，还是停机。
#
# 交易场所故障期间数据源停止更新，是常见的实时故障之一。若此时仍按最后已知价格交易，止损策略就可能反过来造成止损本想避免的损失。陈旧检查在运行时强制落实了 §25.7 的预检要求：价格必须是当前价格，而非陈旧价格。

# %% [markdown]
# <a id="2-auto-kill-switch-trip-on-daily-loss-breach"></a>
#
# ## 2. 日损超限时自动触发熔断开关
#
# 每次提交订单时也会读取经纪商账户价值。第一次读取会记录本会话的起始权益；之后每次读取都会计算相对于该基准的日内损失，并将低于零的损失截为零。当损失超过 `LiveRiskConfig.max_daily_loss` 时，熔断开关会锁存，订单也会被拒绝。
#
# 演示通过在会话中途修改经纪商的 `account_value` 来模拟权益回撤。第一笔订单记录会话起始权益；之后权益下跌，下一笔订单便会触发熔断开关。持久化的 `RiskState` 会记录触发原因，因此当天重启后锁存状态仍会恢复。

# %%
killswitch_state = _temp_state_path("nb13_killswitch_")
killswitch_broker = DemoBroker(account_value=100_000.0)
killswitch_safe = SafeBroker(
    killswitch_broker,
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_daily_loss=KILL_SWITCH_LOSS_USD,
        max_data_staleness_seconds=60.0,
        state_file=str(killswitch_state),
    ),
)
run_demo(killswitch_safe.connect())
killswitch_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})

# 将 session_start_equity 锚定在 100,000 美元
run_demo(killswitch_safe.submit_order_async("DEMO", 1))
print(f"pre_drawdown_state: kill_switch={killswitch_safe._state.kill_switch_activated}")

# 模拟权益下跌
killswitch_broker.account_value = 100_000.0 - (KILL_SWITCH_LOSS_USD + 250.0)
killswitch_safe._record_market_data(datetime.now(UTC), {"DEMO": {"close": 99.0}}, {})

try:
    run_demo(killswitch_safe.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"daily_loss_block: {exc}")
else:
    raise AssertionError("Daily-loss breach did not block the order")

print(
    "post_breach_state: "
    f"kill_switch={killswitch_safe._state.kill_switch_activated} "
    f"daily_loss=${killswitch_safe._state.daily_loss:,.0f} "
    f"reason={killswitch_safe._state.kill_switch_reason!r}"
)
run_demo(killswitch_safe.disconnect())

# %% [markdown]
# <a id="2a-reconstructing-safebroker-from-the-state-file"></a>
#
# ### 2a. 从状态文件重建 `SafeBroker`
#
# 引擎实际重启时，会从状态文件重新实例化 `SafeBroker`。锁存状态和触发原因都会保留；下一笔订单会在进入熔断开关之后的任何风险检查前被拒绝。

# %%
killswitch_safe2 = SafeBroker(
    DemoBroker(account_value=100_000.0),
    LiveRiskConfig(
        execution_mode="paper",
        max_order_value=10_000.0,
        max_daily_loss=KILL_SWITCH_LOSS_USD,
        max_data_staleness_seconds=60.0,
        state_file=str(killswitch_state),
    ),
)
print(
    "after_restart_state: "
    f"kill_switch={killswitch_safe2._state.kill_switch_activated} "
    f"reason={killswitch_safe2._state.kill_switch_reason!r}"
)
run_demo(killswitch_safe2.connect())
killswitch_safe2._record_market_data(datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
try:
    run_demo(killswitch_safe2.submit_order_async("DEMO", 1))
except RiskLimitError as exc:
    print(f"post_restart_block: {exc}")
else:
    raise AssertionError("Persisted kill switch did not block the restarted broker")
run_demo(killswitch_safe2.disconnect())

# 为后续演示重置状态
_cleanup_state_path(killswitch_state)

# %% [markdown]
# 熔断开关落实了 §25.7 的要求：它必须独立于受其控制的组件。锁存状态保存在状态文件中，因此引擎崩溃后重新连接不会静默重新启用交易；引擎恢复前，操作者必须明确清除锁存状态。促使 `12_ib_basket_rebalance_demo` 增加启动对账的周五盘后订单积压，是持仓维度上的同类故障，而非盈亏维度上的故障。
#
# 将熔断开关锁存到持久化状态，才能使其在紧急情况下真正可用。非持久化的熔断开关只是进程内存中的一个标志；在混乱的一天结束后恢复系统时，才发现两者差别，已经太晚。

# %% [markdown]
# <a id="3-reconciliation-report-on-a-divergent-state-file"></a>
#
# ## 3. 对账报告：状态文件与经纪商状态不一致
#
# `SafeBroker.connect()` 会将上一会话的持久化快照与经纪商当前权威状态进行比较。下方演示写入一个状态文件，声称策略在上次会话结束时持有 10 股 AAPL，并有一笔仍有效的 LIMIT 订单；随后连接到完全没有这些记录的经纪商。对账报告会列出所有偏差；生产环境的启动程序会拒绝开始新交易循环，直到报告干净，或者操作者明确清除了持久化状态。

# %%
recon_state = _temp_state_path("nb13_recon_")
divergent = RiskState(
    date=datetime.now(UTC).date().isoformat(),
    persisted_positions={"AAPL": 10.0},
    persisted_pending_orders=[
        {
            "asset": "AAPL",
            "side": "buy",
            "quantity": 10.0,
            "order_type": "limit",
            "limit_price": 150.0,
        }
    ],
)
recon_state.write_text(json.dumps(divergent.to_dict(), indent=2))
recon_state.chmod(0o600)

recon_broker = DemoBroker(
    positions={
        "MSFT": Position(
            asset="MSFT",
            quantity=5,
            entry_price=410.0,
            entry_time=datetime.now(UTC),
        )
    }
)
recon_safe = SafeBroker(
    recon_broker,
    LiveRiskConfig(execution_mode="paper", state_file=str(recon_state)),
)
run_demo(recon_safe.connect())

report = recon_safe.reconciliation_report
print(f"clean: {report['clean']}")
print(f"missing_positions:    {report['missing_positions']}")
print(f"unexpected_positions: {report['unexpected_positions']}")
print(f"quantity_mismatches:  {report['quantity_mismatches']}")
print(f"missing_pending_orders:    {len(report['missing_pending_orders'])} order(s)")
print(f"unexpected_pending_orders: {len(report['unexpected_pending_orders'])} order(s)")
assert report["clean"] is False
assert report["missing_positions"] == {"AAPL": 10.0}
assert report["unexpected_positions"] == {"MSFT": 5.0}
assert len(report["missing_pending_orders"]) == 1

# %% [markdown]
# 报告会指出哪些持仓和订单存在差异，以及差异方向。`missing_positions` 是持久化状态预期存在、但经纪商已不再报告的持仓，通常出现在手动平仓、盘后成交或隔夜公司行动之后。`unexpected_positions` 是经纪商当前存在、但持久化状态中没有记录的持仓，通常来自上次持久化后才到达的成交，或在系统外创建的持仓。
#
# 读取报告只完成了一半工作，另一半是解决偏差。操作者应在经纪商图形界面中调查偏差，并在弄清原因后重新运行；如果已知偏差无害，则清除持久化状态并重新连接，以建立干净基线。

# %%
run_demo(recon_safe.disconnect())
_cleanup_state_path(recon_state)

# 干净基线：持久化持仓与经纪商状态完全一致
clean_state = _temp_state_path("nb13_recon_clean_")
matched_state = RiskState(
    date=datetime.now(UTC).date().isoformat(),
    persisted_positions={"MSFT": 5.0},
    persisted_pending_orders=[],
)
clean_state.write_text(json.dumps(matched_state.to_dict(), indent=2))
clean_state.chmod(0o600)

recon_broker_clean = DemoBroker(
    positions={
        "MSFT": Position(
            asset="MSFT",
            quantity=5,
            entry_price=410.0,
            entry_time=datetime.now(UTC),
        )
    }
)
recon_safe_clean = SafeBroker(
    recon_broker_clean,
    LiveRiskConfig(execution_mode="paper", state_file=str(clean_state)),
)
run_demo(recon_safe_clean.connect())
clean_report = recon_safe_clean.reconciliation_report
print(f"after_reset clean: {clean_report['clean']}")
assert clean_report["clean"] is True
run_demo(recon_safe_clean.disconnect())
_cleanup_state_path(clean_state)

# %% [markdown]
# 生产启动程序应像处理身份验证探测失败一样处理不干净的对账报告：拒绝启动并等待操作者采取行动。`12_ib_basket_rebalance_demo` 实现了这一策略：报告不干净时，IB 组合循环不会提交订单。

# %% [markdown]
# <a id="4-engine-health-states"></a>
#
# ## 4. 引擎健康状态
#
# `LiveEngine.runtime_status()` 会返回一个字典，其中的 `health` 字段将引擎和数据源状态归纳为少量便于操作者理解的类别：`stopped`、`waiting_for_data`、
# `ok`、`feed_silent`、`idle_market_closed` 和 `broker_disconnected`。下方演示基于合成数据源和空操作策略构建一个小型引擎，在短暂且有界的时间窗口内运行它，随后停止数据源并报告健康状态变化。不连接真实交易场所，也不需要经纪商连接，只观察引擎自身的状态记录。
#
# 示例数据源没有声明股票标的，因此引擎会将其视为连续市场。这样就不依赖墙上时钟所处的交易时段，使得健康状态序列在任何时间都可以复现。


# %%
@dataclass
class IdleStrategy(Strategy):
    """忽略所有 K 线的策略，因此此处只观察健康状态。"""

    bars_seen: int = 0

    def __post_init__(self) -> None:
        try:
            super().__init__()
        except TypeError:
            pass

    def on_data(self, *args: Any, **kwargs: Any) -> None:
        self.bars_seen += 1

    def on_start(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_end(self, *args: Any, **kwargs: Any) -> None:
        return None


# %% [markdown]
# <a id="toy-market-data-feed"></a>
#
# #### 示例市场数据源
#
# 最小异步数据源会发出固定数量的 K 线，然后停止更新。将其与 `IdleStrategy` 配合，可以在不依赖真实市场的情况下呈现 LiveEngine 的健康状态变化（`waiting_for_data` → `ok` → `feed_silent`）。


# %%
@dataclass
class _ToyFeed:
    """发出一根 K 线后保持静默，直到被停止的合成数据源。"""

    initial_bars: int = 1
    start_delay_seconds: float = 0.2
    bar_interval_seconds: float = 0.1
    silent_after_initial: bool = True
    stopped: bool = field(default=False)

    async def start(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True

    def __aiter__(self):
        return self._stream()

    async def _stream(self):
        await asyncio.sleep(self.start_delay_seconds)
        for _ in range(self.initial_bars):
            if self.stopped:
                return
            yield (datetime.now(UTC), {"DEMO": {"close": 100.0}}, {})
            await asyncio.sleep(self.bar_interval_seconds)
        # 进入静默：不再发出 K 线，只保持迭代器打开
        while not self.stopped:
            await asyncio.sleep(0.1)


# %% [markdown]
# 将数据源、策略和演示经纪商接入 `LiveEngine`，并设置较短的数据源静默超时，以便示例数据源停止发出 K 线后，监视器能迅速切换到 `feed_silent`。

# %%
broker_h = DemoBroker()
feed_h = _ToyFeed(initial_bars=2, start_delay_seconds=0.2, bar_interval_seconds=0.05)
strategy_h = IdleStrategy()
engine = LiveEngine(
    strategy=strategy_h,
    broker=broker_h,
    feed=feed_h,
    feed_silence_seconds=1.0,
    watchdog_poll_seconds=0.25,
)


# %% [markdown]
# `observe_engine` 会在有界时间窗口内轮询 `runtime_status()`，并在每次预期的健康状态变化发生时记录下来。


# %%
async def observe_engine() -> list[tuple[float, str]]:
    """运行引擎，直到每个预期的健康状态变化都发生。"""
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    deadline = started_at + HEALTH_OBSERVATION_SECONDS
    transitions = [(0.0, engine.runtime_status()["health"])]

    async def wait_for_health(expected: str) -> None:
        while loop.time() < deadline:
            health = engine.runtime_status()["health"]
            if health == expected:
                transitions.append((round(loop.time() - started_at, 2), health))
                return
            await asyncio.sleep(0.01)
        observed = [health for _, health in transitions]
        raise AssertionError(f"expected health {expected!r}; observed {observed}")

    await engine.connect()
    run_task = asyncio.create_task(engine.run())
    for expected in ("waiting_for_data", "ok", "feed_silent"):
        await wait_for_health(expected)
    await engine.stop()
    run_task.cancel()
    try:
        await run_task
    except asyncio.CancelledError:
        pass
    transitions.append((round(loop.time() - started_at, 2), engine.runtime_status()["health"]))
    return transitions


# %%
timeline = run_demo(observe_engine())

# %%
last = None
transitions: list[dict] = []
for t, health in timeline:
    if health != last:
        transitions.append({"t_seconds": round(t, 2), "health": health})
        last = health
health_timeline = pl.DataFrame(transitions)
observed_health = health_timeline["health"].to_list()
assert observed_health == [
    "stopped",
    "waiting_for_data",
    "ok",
    "feed_silent",
    "stopped",
], observed_health
health_timeline

# %% [markdown]
# 打印的序列会合并连续重复的健康状态，因此观察到的输出为 `stopped → waiting_for_data → ok → feed_silent → stopped`。短暂的初始延迟使等待状态能够被观察到，而数据源的连续市场约定消除了对股票交易时段的依赖。所有这些状态变化都不需要真实交易场所。
#
# 监视器或监督进程读取的就是 `runtime_status()`。这些类别有意保持精简，因为操作者往往要在压力下据此采取行动：即使在策略循环内部看来二者都像“数据停止”，`feed_silent` 和 `broker_disconnected` 也需要不同的响应。

# %%
assert not list(STATE_DIR.iterdir()), list(STATE_DIR.iterdir())
STATE_DIR.rmdir()
assert not STATE_DIR.exists(), STATE_DIR
print("Temporary state artifacts: cleaned")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **陈旧数据拒绝**可防止根据运行时已不再信任的价格进行交易。每笔订单意图都会按资产检查陈旧阈值。
# 2. **日损熔断开关**会锁存在持久化状态中；重新构建实例不会将其重置，因此它可作为紧急控制措施。
# 3. **启动对账**会显示持久化快照与经纪商权威状态之间的所有偏差。生产环境的启动程序在报告不干净时会拒绝开始新循环。
# 4. **引擎健康状态**将运行时状况归纳为一组精简的操作词汇，供监督进程直接读取。
#
# **下一步**：`10_safety_risk_demo` 介绍可配置的风险范围；`12_ib_basket_rebalance_demo` 展示在 IB 模拟组合再平衡中如何使用相同的控制措施；§25.7 则将抽象的预检要求与此处演示的运行时强制行为联系起来。
