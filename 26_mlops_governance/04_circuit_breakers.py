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
# <a id="circuit-breakers-for-trading-systems"></a>
#
# # 交易系统的熔断器
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中位置**：第 26 章第 26.5 节
# **前置条件**：第 25 章的部署验证，以及第 26 章的监控章节。
#
# **学习目标**：
# - 构建一个状态机，决定自动化系统何时停止交易、何时可以重试，以及何时恢复正常，并将其用于每项可能触发停机的规则。
# - 编写四项停机规则，分别捕捉策略失效的不同方式，并将它们合并为对交易引擎问题“现在可以交易吗？”的单一回答。
# - 维护记录每次状态变化的审计日志，使操作者事后能够重建哪项规则停止了交易以及原因。
# - 区分市场因素导致的停机和基础设施故障导致的停机，因为两者需要不同的响应。
#
# **熔断器**是在某项测量指标越过限值时关闭系统，并且只有通过明确检查后才重新开启的规则。该概念源自电气工程，本例沿用其含义：重点不在限值本身，而在于关闭是自动的，重新开启则不是自动的。
#
# 下方构建四种熔断器：针对权益曲线的回撤熔断器、日损熔断器、连续亏损熔断器和延迟熔断器。本章第 26.5 节还列出了更多类型（周回撤、持仓规模、行业、波动率、价差、日内波动）；它们都使用相同的状态机，只是触发条件不同，因此这里先将状态机单独构建。

# %%
"""交易系统的熔断器：共享停机状态机与四项独立规则。"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto
from typing import cast

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")


# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# **模拟设置。** `SIMULATION_START` 和 `N_STEPS` 选择熔断器运行所依据的市场历史：从该日期起 SPY 的前 `N_STEPS` 个交易时段。`INITIAL_VALUE` 是模拟账户的起始值，只决定数值的尺度。
#
# **四项限值。** `MAX_DRAWDOWN` 是账户低于自身运行峰值的最大幅度；`MAX_DAILY_LOSS` 是单个交易时段内可承受的最大亏损，以该时段开盘值为基准，而非账户初始值；`MAX_CONSECUTIVE_LOSSES` 是可容忍的连续亏损时段数；`MAX_LATENCY_MS` 是系统往返延迟的上限。这四项限值设在真实交易团队熟悉的范围内，并非由本例推导：交易团队能够承受多少风险取决于其资本和投资者，本 Notebook 中没有任何计算可以回答这一问题。
#
# **恢复交易。** 每种熔断器都有自己的恢复超时，因为不同条件消退的速度不同。队列排空后，延迟可能在几分钟内恢复；回撤则不会，因此其超时以小时计。超时后，熔断器不会直接关闭，而是进入半开状态，由下一次观测决定后续状态。
#
# **熔断器读取的数据。** `LATENCY_WINDOW` 表示延迟熔断器在与限值比较前，平均多少个近期测量值，以免单次往返缓慢就停止交易；`LATENCY_HISTORY` 限制保留的测量值数量。
#
# **合成延迟序列。** 本仓库没有记录系统延迟的序列，因此延迟熔断器使用指数分布抽样驱动：系统健康时的均值为 `LATENCY_NORMAL_MS`；运行到 `LATENCY_STRESS_FRACTION` 所占比例后，均值变为 `LATENCY_STRESSED_MS`，此时滚动平均值会越过限值。与此相对，市场路径使用真实数据。

# %% tags=["parameters"]
SIMULATION_START = "2020-01-02"
N_STEPS = 100
INITIAL_VALUE = 100_000
MAX_DRAWDOWN = 0.10
MAX_DAILY_LOSS = 0.02
MAX_CONSECUTIVE_LOSSES = 5
MAX_LATENCY_MS = 100.0
DRAWDOWN_RECOVERY_HOURS = 4
DAILY_LOSS_RECOVERY_HOURS = 1
CONSECUTIVE_LOSS_RECOVERY_MINUTES = 30
LATENCY_RECOVERY_MINUTES = 5
LATENCY_WINDOW = 10
LATENCY_HISTORY = 100
LATENCY_NORMAL_MS = 20.0
LATENCY_STRESSED_MS = 150.0
LATENCY_STRESS_FRACTION = 0.8
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="1-the-state-machine-every-breaker-shares"></a>
#
# ## 1. 所有熔断器共用的状态机
#
# 熔断器有三种状态。**关闭**沿用电路中的含义：电路连通，交易继续。**打开**表示电路断开，不进行交易。**半开**介于二者之间：经过足够时间后，熔断器愿意再次检查；下一次观测决定是关闭熔断器，还是再次打开并等待另一个超时时段。
#
# 半开状态值得专门设计，也需要精确定义。超时后，熔断器从打开转为半开；在检查触发条件前，该时刻的交易会重新获准。下一次观测再作决定：若条件已经消退，就关闭熔断器；否则重新打开，并再等待一个完整超时时段。
#
# 因此，半开是一次试运行，而非最终判定，这也符合电气工程中该名称的原意。若超时到期就直接关闭熔断器，系统会在触发它的问题仍存在时恢复正常运行，直到该条件再次触发才停机；若只能手动关闭熔断器，则必须有人随时值守。这里的设计会恢复交易，而紧接着的下一次观测就可以撤销恢复状态。


# %%
class BreakerState(Enum):
    """熔断器状态。"""

    CLOSED = auto()  # 正常运行
    OPEN = auto()  # 已停机，不进行交易
    HALF_OPEN = auto()  # 测试状态，限制交易


# %% [markdown]
# 熔断器事件构成审计轨迹。每次状态变化都会记录原因和触发它的阈值。


# %%
@dataclass
class BreakerEvent:
    """触发熔断器的事件。"""

    timestamp: datetime
    breaker_name: str
    old_state: BreakerState
    new_state: BreakerState
    reason: str
    value: float | None = None
    threshold: float | None = None


# %% [markdown]
# 熔断器基类实现共用状态机。具体熔断器只需定义各自的触发条件。


# %%
def transition_breaker(
    breaker,
    new_state: BreakerState,
    reason: str,
    value: float | None = None,
    threshold: float | None = None,
    event_time: datetime | None = None,
) -> None:
    event_time = event_time or datetime.now()
    event = BreakerEvent(
        timestamp=event_time,
        breaker_name=breaker.name,
        old_state=breaker.state,
        new_state=new_state,
        reason=reason,
        value=value,
        threshold=threshold,
    )
    breaker.history.append(event)
    breaker.state = new_state
    if new_state == BreakerState.OPEN and event.old_state != BreakerState.OPEN:
        breaker.trip_count += 1
        breaker.trip_time = event_time
# 审计轨迹回调在每次状态转换时触发（CLOSED↔OPEN、OPEN→HALF_OPEN、
# HALF_OPEN↔CLOSED/OPEN）。on_trip 只在状态转换进入 OPEN 时触发，
# 因此管理器级告警只针对熔断触发事件。
    if breaker.on_transition:
        breaker.on_transition(event)
    if breaker.on_trip and new_state == BreakerState.OPEN:
        breaker.on_trip(event)


# %% [markdown]
# 将状态转换逻辑放在类外，使每个具体熔断器都能继承简洁、易读的状态机。


# %%
def advance_breaker_state(
    breaker, event_time: datetime | None = None, **kwargs: object
) -> BreakerState:
    event_time = event_time or datetime.now()
    if breaker.state == BreakerState.OPEN:
        if breaker.trip_time and event_time - breaker.trip_time >= breaker.recovery_timeout:
            transition_breaker(
                breaker, BreakerState.HALF_OPEN, "Recovery timeout elapsed", event_time=event_time
            )
        return breaker.state

    should_trip, reason, value, threshold = breaker.check_condition(**kwargs)
    if should_trip:
        if breaker.state == BreakerState.HALF_OPEN:
            transition_breaker(
                breaker,
                BreakerState.OPEN,
                f"Recovery failed: {reason}",
                value,
                threshold,
                event_time,
            )
        else:
            transition_breaker(breaker, BreakerState.OPEN, reason, value, threshold, event_time)
    elif breaker.state == BreakerState.HALF_OPEN:
        transition_breaker(
            breaker, BreakerState.CLOSED, "Recovery successful", event_time=event_time
        )
    return breaker.state


# %% [markdown]
# 抽象基类现在将具体机制委托给辅助函数，只保留各类熔断器共用的公开接口。


# %%
class CircuitBreaker(ABC):
    def __init__(
        self,
        name: str,
        recovery_timeout: timedelta = timedelta(hours=1),
        on_trip: Callable[[BreakerEvent], None] | None = None,
        on_transition: Callable[[BreakerEvent], None] | None = None,
    ):
        self.name = name
        self.recovery_timeout = recovery_timeout
        self.on_trip = on_trip
        self.on_transition = on_transition

        self.state = BreakerState.CLOSED
        self.trip_time: datetime | None = None
        self.trip_count = 0
        self.history: list[BreakerEvent] = []

    @abstractmethod
    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        pass

    def update(self, event_time: datetime | None = None, **kwargs: object) -> BreakerState:
        return advance_breaker_state(self, event_time=event_time, **kwargs)

    def _transition(self, new_state, reason, value=None, threshold=None, event_time=None):
        transition_breaker(self, new_state, reason, value, threshold, event_time)

    def reset(self, event_time: datetime | None = None):
        """手动将熔断器重置为 CLOSED。"""
        self._transition(BreakerState.CLOSED, "Manual reset", event_time=event_time)
        self.trip_time = None

    def is_open(self) -> bool:
        """检查交易是否已停止。"""
        return self.state == BreakerState.OPEN

    def allows_trading(self) -> bool:
        """检查当前是否允许交易。"""
        return self.state in [BreakerState.CLOSED, BreakerState.HALF_OPEN]


# %% [markdown]
# 以上内容都是共用逻辑。下方的具体熔断器只需提供 `check_condition`，回答一个问题——是否已越过限值——并返回数值和阈值，以便审计日志记录原因。这就是全部扩展接口：新增规则只需新增条件，而不需要另建框架。

# %% [markdown]
# <a id="2-specific-circuit-breaker-implementations"></a>
#
# ## 2. 具体熔断器实现
#
# 当运行峰值到当前值的跌幅超过阈值时，回撤熔断器会触发：
#
# $$DD_t = 1 - \frac{V_t}{\max_{u \le t} V_u}$$
#
# 其中，$V_t$ 是步骤 $t$ 时的投资组合价值。


# %%
class DrawdownBreaker(CircuitBreaker):
    """当相对运行峰值的回撤超过阈值时触发。"""

    def __init__(
        self,
        name: str,
        max_drawdown: float = MAX_DRAWDOWN,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_drawdown = max_drawdown
        self.peak_value = 0

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if portfolio_value is None:
            return False, "", None, None

        # 更新峰值
        self.peak_value = max(self.peak_value, portfolio_value)

        if self.peak_value == 0:
            return False, "", None, None

        drawdown = (self.peak_value - portfolio_value) / self.peak_value

        if drawdown >= self.max_drawdown:
            return True, f"Drawdown {drawdown:.1%} exceeds limit", drawdown, self.max_drawdown

        return False, "", drawdown, self.max_drawdown


# %% [markdown]
# 日损控制和连续亏损控制捕捉不同的故障模式：前者应对日内剧烈冲击，后者应对策略反复作出不佳判断。


# %%
class DailyLossBreaker(CircuitBreaker):
    """
    当日亏损超过阈值时触发。
    """

    def __init__(
        self,
        name: str,
        max_daily_loss: float = MAX_DAILY_LOSS,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_daily_loss = max_daily_loss
        self.start_of_day_value: float | None = None

    def reset_day(self, current_value: float):
        """在交易日开始时调用。"""
        self.start_of_day_value = current_value

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if portfolio_value is None:
            return False, "", None, None

        if self.start_of_day_value is None:
            self.start_of_day_value = portfolio_value
            return False, "", None, None

        daily_pnl = (portfolio_value - self.start_of_day_value) / self.start_of_day_value

        if daily_pnl <= -self.max_daily_loss:
            return (
                True,
                f"Daily loss {abs(daily_pnl):.1%} exceeds limit",
                daily_pnl,
                -self.max_daily_loss,
            )

        return False, "", daily_pnl, -self.max_daily_loss


# %% [markdown]
# 当亏损来自反复的错误预测，而非一次市场冲击时，连续亏损逻辑是策略健康状况的轻量级代理指标。


# %%
class ConsecutiveLossBreaker(CircuitBreaker):
    """
    连续亏损达到 N 笔后触发。
    """

    def __init__(
        self,
        name: str,
        max_consecutive: int = MAX_CONSECUTIVE_LOSSES,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_consecutive = max_consecutive
        self.consecutive_losses = 0

    def record_trade(self, pnl: float):
        """记录交易结果。"""
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if self.consecutive_losses >= self.max_consecutive:
            return (
                True,
                f"{self.consecutive_losses} consecutive losses",
                float(self.consecutive_losses),
                float(self.max_consecutive),
            )

        return False, "", float(self.consecutive_losses), float(self.max_consecutive)


# %% [markdown]
# 第四种熔断器监控系统，而非市场。交易系统变慢时，使用的价格可能已经变化，这种亏损途径不会被任何市场风险规则发现。它与其他熔断器共用同一状态机，因为引擎询问是否可以交易时，应得到一个统一回答，而不是多个答案。


# %%
class LatencyBreaker(CircuitBreaker):
    """
    当系统延迟超过阈值时触发。
    """

    def __init__(
        self,
        name: str,
        max_latency_ms: float = MAX_LATENCY_MS,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.max_latency_ms = max_latency_ms
        self.latency_history: list[float] = []

    def record_latency(self, latency_ms: float):
        """记录操作延迟。"""
        self.latency_history.append(latency_ms)
        self.latency_history = self.latency_history[-LATENCY_HISTORY:]

    def check_condition(
        self, portfolio_value: float | None = None, **kwargs: object
    ) -> tuple[bool, str, float | None, float | None]:
        if not self.latency_history:
            return False, "", None, None

        avg_latency = float(np.mean(self.latency_history[-LATENCY_WINDOW:]))

        if avg_latency > self.max_latency_ms:
            return (
                True,
                f"Latency {avg_latency:.1f}ms exceeds limit",
                avg_latency,
                self.max_latency_ms,
            )

        return False, "", avg_latency, self.max_latency_ms


# %% [markdown]
# 四项触发条件都不复杂，这是有意为之。对交易团队的保护来自它们在不同情形下分别触发：一次冲击触发日损规则，持续缓慢亏损触发回撤规则，信号失效触发连续亏损规则，系统降级触发延迟规则。设计一条更复杂的规则可能更擅长处理其中一种情况，却无法处理其他三种。

# %% [markdown]
# <a id="3-breaker-manager-multi-level-defense"></a>
#
# ## 3. 熔断器管理器：多层防御


# %%
def make_trip_callback(
    manager,
    breaker: CircuitBreaker,
) -> Callable[[BreakerEvent], None]:
    """封装熔断器的 on_trip，使管理器级别的触发告警也能发出。"""
    original_callback = breaker.on_trip

    def wrapped_callback(event: BreakerEvent):
        if original_callback:
            original_callback(event)
        if manager.on_any_trip:
            manager.on_any_trip(event)

    return wrapped_callback


# %%
def make_transition_logger(manager) -> Callable[[BreakerEvent], None]:
    """将每次熔断器状态转换追加到管理器审计日志。"""

    def log_transition(event: BreakerEvent):
        manager.event_log.append(event)

    return log_transition


# %% [markdown]
# 管理器主要是一个轻量协调层：负责注册、集中管理状态，并为所有熔断器触发事件维护统一日志。


# %%
class BreakerManager:
    """
    按层级管理多个熔断器。

    任一熔断器触发都会停止交易。
    """

    def __init__(self, on_any_trip: Callable[[BreakerEvent], None] | None = None):
        self.breakers: dict[str, CircuitBreaker] = {}
        self.on_any_trip = on_any_trip
        self.event_log: list[BreakerEvent] = []

    def add_breaker(self, breaker: CircuitBreaker):
        breaker.on_trip = make_trip_callback(self, breaker)
        breaker.on_transition = make_transition_logger(self)
        self.breakers[breaker.name] = breaker

    def check_all(self, **kwargs) -> bool:
        for breaker in self.breakers.values():
            breaker.update(**kwargs)
        return all(b.allows_trading() for b in self.breakers.values())

    def get_status(self) -> dict[str, dict]:
        """获取所有熔断器的状态。"""
        return {
            name: {
                "state": breaker.state.name,
                "trip_count": breaker.trip_count,
                "allows_trading": breaker.allows_trading(),
            }
            for name, breaker in self.breakers.items()
        }

    def reset_all(self, event_time: datetime | None = None):
        """重置所有熔断器。"""
        for breaker in self.breakers.values():
            breaker.reset(event_time=event_time)


# %% [markdown]
# 管理器集中记录事件，并对交易引擎最关心的运行问题给出一个统一答案：现在是否仍允许交易？


# %%
announced_breakers: set[str] = set()


def alert_handler(event: BreakerEvent):
    """每个熔断器只发出首次触发通知；完整细节记录在事件日志中。"""
    if event.breaker_name in announced_breakers:
        return
    announced_breakers.add(event.breaker_name)
    detail = f" ({event.value:.4f} vs {event.threshold:.4f})" if event.value is not None else ""
    print(f"ALERT {event.breaker_name}: {event.reason}{detail}")


# %% [markdown]
# 为每个风险层配置一种熔断器，使后续模拟能够展示各项独立保护措施如何相互作用。

# %%
manager = BreakerManager(on_any_trip=alert_handler)

# 添加不同层级的熔断器
DRAWDOWN_BREAKER = f"drawdown_{MAX_DRAWDOWN:.0%}"
DAILY_LOSS_BREAKER = f"daily_loss_{MAX_DAILY_LOSS:.0%}"
CONSECUTIVE_LOSS_BREAKER = f"consecutive_{MAX_CONSECUTIVE_LOSSES}"
LATENCY_BREAKER = f"latency_{MAX_LATENCY_MS:.0f}ms"

manager.add_breaker(
    DrawdownBreaker(
        name=DRAWDOWN_BREAKER,
        max_drawdown=MAX_DRAWDOWN,
        recovery_timeout=timedelta(hours=DRAWDOWN_RECOVERY_HOURS),
    )
)

manager.add_breaker(
    DailyLossBreaker(
        name=DAILY_LOSS_BREAKER,
        max_daily_loss=MAX_DAILY_LOSS,
        recovery_timeout=timedelta(hours=DAILY_LOSS_RECOVERY_HOURS),
    )
)

manager.add_breaker(
    ConsecutiveLossBreaker(
        name=CONSECUTIVE_LOSS_BREAKER,
        max_consecutive=MAX_CONSECUTIVE_LOSSES,
        recovery_timeout=timedelta(minutes=CONSECUTIVE_LOSS_RECOVERY_MINUTES),
    )
)

manager.add_breaker(
    LatencyBreaker(
        name=LATENCY_BREAKER,
        max_latency_ms=MAX_LATENCY_MS,
        recovery_timeout=timedelta(minutes=LATENCY_RECOVERY_MINUTES),
    )
)

print(f"Breaker Manager configured with {len(manager.breakers)} breakers.")


# %% [markdown]
# 四种熔断器、四种故障模式、一个停机决策、一份日志。只有所有熔断器都允许交易时，`check_all` 才返回 true；因此新增熔断器只会使系统更加谨慎，而不会降低谨慎程度。

# %% [markdown]
# <a id="4-run-the-breakers-over-a-real-market-shock"></a>
#
# ## 4. 在真实市场冲击中运行熔断器
#
# 市场路径使用 SPY 自 `SIMULATION_START` 起的真实日收益。从 2020 年 1 月开始，窗口会包含 2 月和 3 月的抛售，因此两种亏损熔断器面对的是实际交易时段和真实幅度，而不是为触发熔断而挑选的分布。
#
# 延迟序列是例外：由于本仓库没有记录系统延迟的数据，它是从指数分布抽取的。循环开始前立即设置随机种子，使抽样可复现；本次运行中其他内容均不带随机性。
#
# 运行过程中会从熔断器中记录两项限值，用于下方图形。两者都会变化，因此应直接从熔断器读取，而不是绘制为水平线：回撤限值跟随运行峰值；日损限值则在每个交易时段开始时重置为该时段的开盘价值。

# %%
set_global_seeds(SEED)

portfolio_values = [INITIAL_VALUE]
trading_allowed = []
breaker_states = {name: [] for name in manager.breakers.keys()}
drawdown_limits: list[float] = []
daily_loss_limits: list[float] = []


# %% [markdown]
# 需要说明下方账户价值代表什么，因为这会影响图形的解读。熔断器停止交易后，序列仍继续跟踪 SPY，因此从首次停机开始，它就是一个*反事实*结果：假设没有任何因素阻止交易，账户本会如何变化。这样才能看清停机效果；这并不代表任何人实际赚取或亏损的资金。

# %%
covid_returns = (
    load_etfs()
    .filter(
        (pl.col("symbol") == "SPY")
        & (pl.col("timestamp") >= pl.lit(SIMULATION_START).str.to_date())
    )
    .sort("timestamp")
    .with_columns(pl.col("close").pct_change().alias("ret"))
    .drop_nulls("ret")
    .head(N_STEPS)
    .select("timestamp", "ret")
)
if covid_returns.height < N_STEPS:
    raise ValueError(
        f"SPY from {SIMULATION_START} returned {covid_returns.height} sessions; "
        f"the simulation needs {N_STEPS}"
    )

# %%
simulation_dates = covid_returns["timestamp"].to_list()
manager.reset_all(event_time=pd.Timestamp(simulation_dates[0]).to_pydatetime())
manager.event_log.clear()  # 丢弃 CLOSED→CLOSED 重置转换，使审计轨迹更清晰
drawdown_breaker = cast(DrawdownBreaker, manager.breakers[DRAWDOWN_BREAKER])
daily_loss_breaker = cast(DailyLossBreaker, manager.breakers[DAILY_LOSS_BREAKER])
consecutive_loss_breaker = cast(ConsecutiveLossBreaker, manager.breakers[CONSECUTIVE_LOSS_BREAKER])
latency_breaker = cast(LatencyBreaker, manager.breakers[LATENCY_BREAKER])

n_steps = N_STEPS
real_returns = covid_returns["ret"].to_numpy()
for i in range(n_steps):
    event_time = pd.Timestamp(simulation_dates[i]).to_pydatetime()
    # 在计入当日收益前调用：若不执行这一步，熔断器就会从初始时点开始计算亏损。
    start_of_day_value = portfolio_values[-1]
    daily_loss_breaker.reset_day(start_of_day_value)

    returns = float(real_returns[i])
    new_value = start_of_day_value * (1 + returns)
    portfolio_values.append(new_value)

    trade_pnl = new_value - start_of_day_value
    consecutive_loss_breaker.record_trade(trade_pnl)

    stressed = i >= int(n_steps * LATENCY_STRESS_FRACTION)
    latency = np.random.exponential(LATENCY_STRESSED_MS if stressed else LATENCY_NORMAL_MS)
    latency_breaker.record_latency(latency)

    can_trade = manager.check_all(portfolio_value=new_value, event_time=event_time)
    trading_allowed.append(can_trade)
    drawdown_limits.append(drawdown_breaker.peak_value * (1 - drawdown_breaker.max_drawdown))
    daily_loss_limits.append(start_of_day_value * (1 - daily_loss_breaker.max_daily_loss))

    # 记录状态
    for name, breaker in manager.breakers.items():
        breaker_states[name].append(breaker.state.value)


# %%
print(f"\nSimulation complete: {n_steps} steps")
print(f"Final portfolio value: ${portfolio_values[-1]:,.2f}")
print(f"Trading halted {sum(not x for x in trading_allowed)} times")


# %% [markdown]
# 本次运行将真实市场冲击与合成基础设施故障结合起来，二者发生在不同时间。下方各面板要呈现的正是这种区别：两种情况最后都会停止交易，但操作者接下来的处理方式不同。

# %%
state_colors = {
    BreakerState.CLOSED.value: COLORS["positive"],
    BreakerState.OPEN.value: COLORS["negative"],
    BreakerState.HALF_OPEN.value: COLORS["amber"],
}

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], constrained_layout=True)

ax1 = axes[0]
ax1.plot(simulation_dates, portfolio_values[1:], color=COLORS["blue"], linewidth=1.5)
y_min = min(portfolio_values) * 0.985
y_max = max(portfolio_values) * 1.005
ax1.set_ylim(y_min, y_max)
ax1.fill_between(
    simulation_dates,
    portfolio_values[1:],
    y_min,
    where=[not allowed for allowed in trading_allowed],
    color=COLORS["negative"],
    alpha=0.18,
    label="Trading halted",
)
ax1.axhline(INITIAL_VALUE, color=COLORS["neutral"], linestyle="--", alpha=0.5)
ax1.plot(
    simulation_dates,
    daily_loss_limits,
    color=COLORS["amber"],
    linestyle="--",
    linewidth=1,
    label="Daily-loss limit",
)
ax1.plot(
    simulation_dates,
    drawdown_limits,
    color=COLORS["negative"],
    linestyle="--",
    linewidth=1,
    label="Drawdown limit",
)
ax1.set_ylabel("Counterfactual account value ($)")
add_message_title(
    ax1,
    "Account value against the two limits that move with it",
    subtitle="Shaded where the combined control halts trading",
)
ax1.legend(loc="lower left", fontsize=8)

ax2 = axes[1]
for y_pos, (name, states) in enumerate(breaker_states.items()):
    for i, s in enumerate(states):
        ax2.barh(
            y_pos,
            1,
            left=mdates.date2num(simulation_dates[i]),
            color=state_colors[s],
            height=0.8,
        )
ax2.set_yticks(range(len(breaker_states)))
ax2.set_yticklabels(list(breaker_states.keys()), fontsize=9)
ax2.set_xlim(simulation_dates[0], simulation_dates[-1])
ax2.set_ylim(-0.5, len(breaker_states) - 0.5)
ax2.set_xlabel("Monitoring date")
add_message_title(
    ax2,
    "State of each breaker, one row per breaker",
    subtitle=(
        f"{BreakerState.CLOSED.name}=green, {BreakerState.OPEN.name}=red, "
        f"{BreakerState.HALF_OPEN.name}=amber"
    ),
)

ax3 = axes[2]
ax3.fill_between(
    simulation_dates,
    [1 if x else 0 for x in trading_allowed],
    step="mid",
    color=COLORS["positive"],
    alpha=0.5,
    label="Trading allowed",
)
ax3.fill_between(
    simulation_dates,
    [0 if x else 1 for x in trading_allowed],
    step="mid",
    color=COLORS["negative"],
    alpha=0.5,
    label="Trading halted",
)
ax3.set_xlim(simulation_dates[0], simulation_dates[-1])
ax3.set_ylim(-0.1, 1.1)
ax3.set_yticks([0, 1])
ax3.set_yticklabels(["Halted", "Active"])
ax3.set_xlabel("Monitoring date")
add_message_title(
    ax3,
    "Combined halt decision across all four breakers",
    subtitle="Trading proceeds only where every breaker allows it",
)
ax3.legend()

for ax in axes:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

show_with_alt(
    fig,
    "Three stacked panels sharing a date axis. Top: the account value as a line, with a "
    "dashed amber daily-loss limit and a dashed red drawdown limit that both move with it, "
    "and red shading over the sessions on which trading is halted. Middle: one horizontal "
    "row per breaker, each session coloured green for closed, red for open and amber for "
    "half-open. Bottom: a filled band that is green where trading is allowed and red where "
    "it is halted.",
)


# %% [markdown]
# 中间面板用于诊断，而非统计停机次数。横向阅读一行可查看某个熔断器的历史：它保持打开状态多久，以及半开试运行后是关闭还是重新打开。纵向阅读一列可查看哪些熔断器曾同时打开；反复重叠就是单个事件触发多项规则时的表现。
#
# 面板只能展示时序和重叠情况。这里不会将一个熔断器的停机状态传递到另一个熔断器的输入中——收益、亏损和延迟都是独立于交易是否获准而生成的——因此本次运行中的同时触发表示两项规则响应了同一交易时段，而不是一项导致了另一项。在实盘系统中，停机后下一次观测所依据的交易也会停止，这种区别确实存在；可以从这条时间线开始调查。

# %% [markdown]
# <a id="5-final-status-report"></a>
#
# ## 5. 最终状态报告
#
# 模拟结果概览：

# %%
final_return = portfolio_values[-1] / INITIAL_VALUE - 1
print(
    f"Simulation: {n_steps} steps | "
    f"initial ${INITIAL_VALUE:,.0f} -> final ${portfolio_values[-1]:,.0f} "
    f"({final_return:+.2%})"
)


# %% [markdown]
# <a id="breaker-status-at-end-of-simulation"></a>
#
# ### 模拟结束时的熔断器状态

# %%
breaker_status_df = pl.DataFrame(
    [
        {
            "breaker": name,
            "state": status["state"],
            "trips": status["trip_count"],
            "status": "Active" if status["allows_trading"] else "HALTED",
        }
        for name, status in manager.get_status().items()
    ]
)
breaker_status_df


# %% [markdown]
# <a id="event-log-last-five-transitions"></a>
#
# ### 事件日志（最后五次状态转换）

# %%
event_log_df = pl.DataFrame(
    [
        {
            "timestamp": event.timestamp.date().isoformat(),
            "breaker": event.breaker_name,
            "transition": f"{event.old_state.name} -> {event.new_state.name}",
            "reason": event.reason,
        }
        for event in manager.event_log[-5:]
    ]
)
event_log_df


# %% [markdown]
# 日志记录每次状态转换，包括半开探测和关闭，而不只是触发事件。这使其成为事后分析产物：事后到场的操作者可以重建事件顺序，而不只是看到一组告警。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 将状态机与触发条件分开。所有熔断器共用关闭、打开、半开的生命周期，使引擎只需作出一个停机决策并记录一份日志；新增规则只需实现 `check_condition` 方法。
# 2. 将恢复正常设计为试运行，而非直接恢复。超时后熔断器进入半开状态，并允许进行一次观测对应的交易；该观测会关闭熔断器，或者使其重新打开并等待完整超时。如果计时器到期就直接关闭熔断器，系统会在导致停机的问题仍存在时恢复正常运行。
# 3. 选择能应对不同情况的熔断器。回撤规则和日损规则听起来相似，却捕捉不同问题；日损熔断器之所以如此，是因为它的基准每个交易时段都会重置。若省略重置，它测量的就是从初始时点开始的亏损，相当于换了数值的回撤规则。
# 4. 记录每次状态转换，而非只记录每次触发。半开探测和关闭事件能让操作者事后重建事件顺序，而只记录触发的告警流恰好会丢掉这些信息。
# 5. 将基础设施熔断器纳入同一控制平面。系统变慢时会基于陈旧价格交易，任何市场风险规则都无法发现这一问题。
#
# **已知限制**
#
# - 此处跟踪的是 SPY 账户路径，而非策略；停机后仍继续跟踪。因此它构成一个反事实——假设没有任何因素阻止交易，账户本会如何变化——首次停机之后的收益并非任何人实际赚取的收益。
# - 延迟序列来自指数分布，因为本仓库没有记录系统延迟的数据。它展示了熔断器状态转换，但不能说明真实延迟的表现。
# - 四项限值看似合理，但未经校准。交易团队能够承受多少风险取决于其资本和投资者，本例无法回答这一问题。
# - 每次迭代代表一个交易日，因此日损熔断器看到的是整个交易时段的总变动，而非时段内的变化路径。真实的日内熔断器会根据路径触发。
# - 同理，这里也无法区分四种恢复超时。它们分别是 4 小时、1 小时、30 分钟和 5 分钟，而两次迭代之间最短间隔为 24 小时，因此每种超时都会在下一步前到期：无论设置何值，打开状态的熔断器都会在次日尝试恢复。上方回撤熔断器的 31 次触发反映的正是这一循环，而非其策略设计：SPY 在窗口的大部分时间里都低于 10% 阈值；每次恢复尝试后的次日重新打开，导致该熔断器在窗口内约每两天触发一次。四个数值按真实部署中的方式设置；若要区分其效果，需要按分钟推进的模拟。
#
# **下一步**：继续阅读 [`05_feast_feature_store`](05_feast_feature_store.ipynb)，了解如何将这些安全控制与保持训练和服务输入一致的数据治理层连接起来。
