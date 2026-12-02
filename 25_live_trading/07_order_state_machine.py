# %% [markdown]
# <a id="order-lifecycle-state-machine"></a>
#
# # 订单生命周期状态机
#
# **Docker 镜像**：`ml4t`
#
# **第 25 章：实盘交易系统**
# **对应小节**：概念讨论见第 25.5 节（订单生命周期管理）
#
# <a id="purpose"></a>
#
# ## 目的
# 将订单生命周期可视化，并用有限状态机实现。
#
# <a id="implementation-skills"></a>
#
# ## 实现要点
# - 如何对订单状态及其转换建模。
# - 如何处理部分成交和取消。
# - 如何将内存中的生命周期验证与持久化恢复控制分开。
# - 如何维护符合合规要求的审计轨迹。
#
# **学习目标**
# - 将经纪商事件映射到有限的有效订单状态集合。
# - 识别哪些状态转换是安全的、终态的或运行上存在歧义的。
# - 将状态日志作为对账工具，而非仅仅视为实现细节。
#
# **前置条件**
# - 阅读第 25.5 节，了解经纪商确认、部分成交和取消/替换工作流。
# - 了解生产环境中的审计轨迹为何需要持久化存储，而不能只保存在此处的内存演示中。
#
# <a id="order-lifecycle-overview"></a>
#
# ## 订单生命周期概览
#
# 本书图 25.2 绘制了完整的状态图。下方的转换表是权威版本；本 Notebook 后续生成的图表则便于读者查看
# 操作人员最常遇到的路径。

# %%
"""对订单状态、转换和审计轨迹建模。"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import polars as pl

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="1-order-states-definition"></a>
#
# ## 1. 订单状态定义
#
# 订单状态遵循交易所/经纪商惯例。每种状态都有相应属性，用于规定允许执行哪些操作。


# %%
# compliance: skip cell_size - one Enum definition with three property helpers
class OrderState(Enum):
    """订单生命周期中的所有可能状态。"""

    # 初始状态
    PENDING_NEW = auto()  # 订单已提交，等待经纪商确认
    NEW = auto()  # 经纪商已确认订单

    # 活跃状态
    ACCEPTED = auto()  # 交易所已接受订单
    PARTIALLY_FILLED = auto()  # 部分数量已成交

    # 修改状态
    PENDING_CANCEL = auto()  # 已提交取消请求

    # 终态（不再发生后续转换）
    FILLED = auto()  # 全部成交
    CANCELED = auto()  # 已成功取消
    REJECTED = auto()  # 经纪商/交易所已拒绝
    EXPIRED = auto()  # 有效期已过
    SUSPENDED = auto()  # 交易已暂停

    @property
    def is_terminal(self) -> bool:
        """检查是否为终态。"""
        return self in {
            OrderState.FILLED,
            OrderState.CANCELED,
            OrderState.REJECTED,
            OrderState.EXPIRED,
        }

    @property
    def is_active(self) -> bool:
        """检查订单是否处于活跃状态（可以成交）。"""
        return self in {
            OrderState.NEW,
            OrderState.ACCEPTED,
            OrderState.PARTIALLY_FILLED,
        }

    @property
    def can_cancel(self) -> bool:
        """检查订单是否可以取消。"""
        return self in {
            OrderState.NEW,
            OrderState.ACCEPTED,
            OrderState.PARTIALLY_FILLED,
            OrderState.SUSPENDED,
        }


# %%
state_properties = pl.DataFrame(
    [
        {
            "state": s.name,
            "terminal": s.is_terminal,
            "active": s.is_active,
            "can_cancel": s.can_cancel,
        }
        for s in OrderState
    ]
)
state_properties

# %% [markdown]
# 上方状态属性表明确说明了运行约束：并非所有可见订单都能修改或取消。因此，实盘系统需要状态感知逻辑，
# 而非只使用 "open" 或 "closed" 这类简单布尔标志。


# %% [markdown]
# <a id="2-state-transition-rules"></a>
#
# ## 2. 状态转换规则
#
# 定义状态间的有效转换，并明确列出无效路径。在实盘系统中，尽早拒绝非法转换，比根据不一致的经纪商回调
# 推断意图更安全。


# %%
class OrderEvent(Enum):
    """触发状态转换的事件。"""

    ACKNOWLEDGE = auto()  # 经纪商确认订单
    ACCEPT = auto()  # 交易所接受订单
    PARTIAL_FILL = auto()  # 部分成交
    FILL = auto()  # 全部成交
    CANCEL_REQUEST = auto()  # 请求取消
    CANCEL_CONFIRM = auto()  # 确认取消
    REJECT = auto()  # 订单被拒
    EXPIRE = auto()  # 订单有效期已过
    SUSPEND = auto()  # 交易暂停


# %% [markdown]
# <a id="transition-table"></a>
#
# ### 转换表
#
# `VALID_TRANSITIONS` 将每个 `(state, event)` 对映射到下一个状态。终态对应空转换字典，明确表示“没有
# 出向边”。`SUSPENDED` 是一个退出方式特殊的非终态：交易可以恢复（回到 `ACCEPTED`），订单也仍可取消。
#
# 本教学 Notebook 有意**不涉及**替换流程（修改未完成订单的价格或数量）。生产环境中的替换处理位于
# `ml4t.live.safety`，并作为下方生命周期的扩展；若将其与核心转换混在一起，就会掩盖审计过程。


# %%
# compliance: skip cell_size - 单个字典字面量描述状态机边
VALID_TRANSITIONS: dict[OrderState, dict[OrderEvent, OrderState]] = {
    OrderState.PENDING_NEW: {
        OrderEvent.ACKNOWLEDGE: OrderState.NEW,
        OrderEvent.REJECT: OrderState.REJECTED,
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,  # 成交回报先于确认到达
        OrderEvent.FILL: OrderState.FILLED,  # 成交回报先于确认到达
    },
    OrderState.NEW: {
        OrderEvent.ACCEPT: OrderState.ACCEPTED,
        OrderEvent.REJECT: OrderState.REJECTED,
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,  # 部分成交先于受理到达
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
    OrderState.ACCEPTED: {
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
        OrderEvent.EXPIRE: OrderState.EXPIRED,
        OrderEvent.SUSPEND: OrderState.SUSPENDED,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderEvent.PARTIAL_FILL: OrderState.PARTIALLY_FILLED,
        OrderEvent.FILL: OrderState.FILLED,
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
    OrderState.PENDING_CANCEL: {
        OrderEvent.CANCEL_CONFIRM: OrderState.CANCELED,
        OrderEvent.FILL: OrderState.FILLED,  # 取消确认前可能已经成交
        OrderEvent.REJECT: OrderState.ACCEPTED,  # 取消请求被拒，恢复活跃状态
    },
    # 终态没有出向转换
    OrderState.FILLED: {},
    OrderState.CANCELED: {},
    OrderState.REJECTED: {},
    OrderState.EXPIRED: {},
    OrderState.SUSPENDED: {
        OrderEvent.ACCEPT: OrderState.ACCEPTED,  # 暂停后恢复
        OrderEvent.CANCEL_REQUEST: OrderState.PENDING_CANCEL,
    },
}


# %% [markdown]
# <a id="the-pending_cancel-race"></a>
#
# ### PENDING_CANCEL 竞态
#
# 查看 `PENDING_CANCEL` 的三条出向边：订单可以确认取消（`CANCEL_CONFIRM` 转为 `CANCELED`），也可能在
# 取消请求到达撮合引擎前成交（`FILL` 转为 `FILLED`），或者取消请求被拒并恢复到 `ACCEPTED`。这是取消
# 请求尚在传输途中而原始订单已成交的典型竞态。若简单实现在收到 `CANCEL_REQUEST` 时就将订单标为已取消，
# 一旦成交先发生，内部状态就会与经纪商账簿悄悄不一致；显式引入 `PENDING_CANCEL` 状态，可以将竞态作为
# 正常转换处理，而非制造对账事故。


# %% [markdown]
# <a id="valid-events-helper"></a>
#
# ### 有效事件辅助函数
#
# 此辅助函数会列出每种当前状态下允许发生的事件，供运维人员判断收到的经纪商更新是预期之内、存在延迟，
# 还是结构上不可能。


# %%
def get_valid_events(state: OrderState) -> list[OrderEvent]:
    """获取指定状态下允许发生的事件。"""
    return list(VALID_TRANSITIONS.get(state, {}).keys())


valid_events = pl.DataFrame(
    [
        {
            "state": s.name,
            "valid_events": ", ".join(e.name for e in get_valid_events(s)) or "(terminal)",
        }
        for s in OrderState
    ]
)
valid_events

# %% [markdown]
# 有效事件列表是本 Notebook 的第一项对账辅助信息。它准确展示允许的状态转换，因此可以将异常经纪商回调
# 诊断为合法但顺序异常（例如确认延迟），或真实错误。


# %% [markdown]
# <a id="3-order-state-machine-implementation"></a>
#
# ## 3. 实现订单状态机
#
# 状态机负责强制执行有效转换，并维护审计历史。
#
# 这是从抽象工作流图到验证真实经纪商回调的代码之间的桥梁。内存日志支持单进程运行；持久化存储和用于
# 崩溃恢复的幂等重放属于生产控制，不在本 Notebook 范围内。


# %%
@dataclass
class StateTransition:
    """状态转换记录。"""

    timestamp: datetime
    from_state: OrderState
    to_state: OrderState
    event: OrderEvent
    metadata: dict = field(default_factory=dict)


# %% [markdown]
# <a id="stateful-order"></a>
#
# ### 有状态订单
#
# 订单对象负责强制执行有效转换并保留历史记录。
#
# 此对象会明确记录状态、成交和回调，因为若将这些内容隐藏在松散关联的标志后面，实盘订单管理就容易失败。


# %%
# compliance: skip cell_size - 一个数据类维护转换和成交不变量
@dataclass
class Order:
    """通过状态机管理生命周期的订单。"""

    id: str
    symbol: str
    side: str
    qty: float
    order_type: str

    # 状态跟踪
    state: OrderState = OrderState.PENDING_NEW
    history: list[StateTransition] = field(default_factory=list)

    # 执行跟踪
    filled_qty: float = 0
    avg_fill_price: float | None = None

    # 回调
    on_transition: "Callable[[Order, StateTransition], None] | None" = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.qty) or self.qty <= 0:
            raise ValueError("Order quantity must be finite and positive")

    def apply_event(
        self,
        event: OrderEvent,
        metadata: dict | None = None,
    ) -> OrderState:
        """
        应用事件并触发状态转换。

        参数
        ----------
        event : OrderEvent
            要应用的事件。
        metadata : dict, optional
            其他数据（例如成交价、数量）。

        返回值
        -------
        OrderState
            转换后的新状态。

        异常
        ------
        ValueError
            转换无效时抛出。
        """
        valid_events = VALID_TRANSITIONS.get(self.state, {})

        if event not in valid_events:
            raise ValueError(
                f"Invalid transition: {self.state.name} + {event.name}. "
                f"Valid events: {[e.name for e in valid_events.keys()]}"
            )

        metadata_snapshot = dict(metadata or {})
        fill = self._validate_fill(event, metadata_snapshot)
        old_state = self.state
        new_state = valid_events[event]

        # 创建转换记录
        transition = StateTransition(
            timestamp=datetime.now(),
            from_state=old_state,
            to_state=new_state,
            event=event,
            metadata=metadata_snapshot,
        )

        # 只有所有不变量都验证通过后，才提交状态、历史记录和成交统计。因此成交元数据无效时，订单不会变化。
        self.state = new_state
        self.history.append(transition)
        if fill is not None:
            fill_qty, fill_price = fill
            prior_value = (self.avg_fill_price or 0.0) * self.filled_qty
            self.filled_qty += fill_qty
            self.avg_fill_price = (prior_value + fill_price * fill_qty) / self.filled_qty

        # 调用转换回调
        if self.on_transition:
            self.on_transition(self, transition)

        return new_state

    def _validate_fill(self, event: OrderEvent, metadata: dict) -> tuple[float, float] | None:
        """验证成交元数据，不修改订单状态。"""
        if event not in {OrderEvent.FILL, OrderEvent.PARTIAL_FILL}:
            return None
        if "qty" not in metadata or "price" not in metadata:
            raise ValueError(f"{event.name} requires qty and price metadata")
        fill_qty = float(metadata["qty"])
        fill_price = float(metadata["price"])
        if not math.isfinite(fill_qty) or not math.isfinite(fill_price):
            raise ValueError("Fill quantity and price must be finite")
        if fill_qty <= 0 or fill_price <= 0:
            raise ValueError("Fill quantity and price must be positive")

        remaining = self.remaining_qty
        tolerance = 1e-9
        if event is OrderEvent.PARTIAL_FILL and not fill_qty < remaining - tolerance:
            raise ValueError(
                f"PARTIAL_FILL quantity {fill_qty:g} must be below remaining {remaining:g}"
            )
        if event is OrderEvent.FILL and not math.isclose(
            fill_qty, remaining, rel_tol=0.0, abs_tol=tolerance
        ):
            raise ValueError(f"FILL quantity {fill_qty:g} must equal remaining {remaining:g}")
        return fill_qty, fill_price

    @property
    def remaining_qty(self) -> float:
        """剩余待成交数量。"""
        return max(0.0, self.qty - self.filled_qty)

    @property
    def fill_pct(self) -> float:
        """已成交比例。"""
        return self.filled_qty / self.qty if self.qty > 0 else 0


# %% [markdown]
# <a id="transition-logger"></a>
#
# ### 转换日志记录器
#
# 当经纪商状态与策略内部状态不一致时，实践人员会使用转换日志进行审计。没有这份记录，对账就只能靠猜。
#
# 在演示过程中，回调会打印每次状态转换。


# %%
def log_transition(order: Order, transition: StateTransition):
    """用于记录状态转换的回调函数。"""
    print(
        f"  [{transition.timestamp.strftime('%H:%M:%S')}] "
        f"{transition.from_state.name} -> {transition.to_state.name} "
        f"(event: {transition.event.name})"
    )


# %% [markdown]
# <a id="lifecycle-walkthrough"></a>
#
# ### 生命周期演示
#
# 买入订单会依次经过经纪商确认、交易所接受、部分成交和全部成交。每次转换都会通过已注册的回调打印，
# 从而按顺序累积审计轨迹。


# %%
order = Order(
    id="ORD-001",
    symbol="AAPL",
    side="buy",
    qty=100,
    order_type="limit",
    on_transition=log_transition,
)

print(f"Order {order.id}: {order.side} {order.qty} {order.symbol}")
print("\nLifecycle:")

order.apply_event(OrderEvent.ACKNOWLEDGE)
order.apply_event(OrderEvent.ACCEPT)
order.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 50, "price": 175.50})
order.apply_event(OrderEvent.FILL, {"qty": 50, "price": 175.75})

print(f"\nFinal State: {order.state.name}")
print(f"Filled: {order.filled_qty}/{order.qty} @ ${order.avg_fill_price:.2f}")

# %% [markdown]
# 生命周期演示展示了从确认到部分成交再到最终成交的一条具体路径，并在每次转换发生时记录日志。
#
# 若生产系统需要事后解释订单为何以特定成交数量和平均价格结束，这就是所需的最小事件轨迹。
#
# %%
# 演示无效转换的处理方式
print("Attempting invalid transition:")

# 尝试取消已成交订单
try:
    order.apply_event(OrderEvent.CANCEL_REQUEST)
except ValueError as e:
    print(f"  Error: {e}")

# 成交回报可能先于订单确认到达，状态机应接受这种消息顺序。
order2 = Order(id="ORD-002", symbol="MSFT", side="sell", qty=50, order_type="market")
print(f"\nOrder {order2.id} state: {order2.state.name}")
order2.apply_event(OrderEvent.FILL, {"qty": 50, "price": 415.20})
print(f"  Fill before acknowledgment -> {order2.state.name}, filled {order2.filled_qty:g}")

# 无效成交元数据必须保持原子性：拒绝操作后，状态、历史记录和成交统计都应保持不变。
atomic_probe = Order(id="ORD-ATOMIC", symbol="SPY", side="buy", qty=10, order_type="limit")
atomic_probe.apply_event(OrderEvent.ACKNOWLEDGE)
atomic_probe.apply_event(OrderEvent.ACCEPT)
before_invalid_fill = (
    atomic_probe.state,
    len(atomic_probe.history),
    atomic_probe.filled_qty,
    atomic_probe.avg_fill_price,
)
try:
    atomic_probe.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 12, "price": 500})
except ValueError as e:
    print(f"  Atomic fill guard: {e}")
after_invalid_fill = (
    atomic_probe.state,
    len(atomic_probe.history),
    atomic_probe.filled_qty,
    atomic_probe.avg_fill_price,
)
assert after_invalid_fill == before_invalid_fill


# %% [markdown]
# 订单生命周期示例展示了正常的状态推进、成交回报先于确认到达，以及显式拒绝无效状态转移。ORD-002 已成交后才到达的确认没有带来新信息。订单既已越过该确认对应的状态，经纪商适配器便丢弃这条消息；若继续传递给状态机，终态 `FILLED` 会拒绝它。
#
# 状态机很有用，因为它能让运行错误无法被忽视：非法经纪商事件会变成明确异常，而非静默破坏状态。

# %% [markdown]
# <a id="drawing-the-state-machine"></a>
#
# ## 绘制状态机
#
# 转换表是权威定义，但很难仅凭记忆掌握。下图以更易阅读的形式展示相同信息，布局首先服务于可读性，而非
# 美观：成功订单的路径沿单列垂直向下，因此正常流程是一条直线；所有可能的错误路径都在对应高度向右展开，
# 使箭头互不重叠，且每种失败都能从其起始状态直接追踪。
#
# 实盘订单处理因路径理解错误而失败的情况远多于语法错误；绘制路径图正是为了帮助理解流程。

# %%
STATE_POSITIONS = {
    OrderState.PENDING_NEW: (2, 9),
    OrderState.NEW: (2, 7),
    OrderState.ACCEPTED: (2, 5),
    OrderState.PARTIALLY_FILLED: (2, 3),
    OrderState.FILLED: (2, 1),
    OrderState.REJECTED: (6, 7),
    OrderState.SUSPENDED: (6.5, 6),
    OrderState.PENDING_CANCEL: (6, 4),
    OrderState.CANCELED: (10, 4),
    OrderState.EXPIRED: (6, 2.5),
}

CATEGORY_COLORS = {
    "initial": COLORS["silver_muted"],
    "active": COLORS["blue_light"],
    "pending": COLORS["amber"],
    "terminal_good": COLORS["positive"],
    "terminal_bad": COLORS["negative"],
}
STATE_COLORS = {
    OrderState.PENDING_NEW: CATEGORY_COLORS["initial"],
    OrderState.NEW: CATEGORY_COLORS["active"],
    OrderState.ACCEPTED: CATEGORY_COLORS["active"],
    OrderState.PARTIALLY_FILLED: CATEGORY_COLORS["active"],
    OrderState.FILLED: CATEGORY_COLORS["terminal_good"],
    OrderState.PENDING_CANCEL: CATEGORY_COLORS["pending"],
    OrderState.CANCELED: CATEGORY_COLORS["terminal_bad"],
    OrderState.REJECTED: CATEGORY_COLORS["terminal_bad"],
    OrderState.EXPIRED: CATEGORY_COLORS["terminal_bad"],
    OrderState.SUSPENDED: CATEGORY_COLORS["pending"],
}

# 展示运维人员最常用的路径。ACCEPTED 到 FILLED 的捷径绘制为弧线，避免与主干上的 PARTIALLY_FILLED
# 节点重叠。
DIAGRAM_TRANSITIONS = [
    (OrderState.PENDING_NEW, OrderState.NEW, "ACK"),
    (OrderState.NEW, OrderState.ACCEPTED, "ACCEPT"),
    (OrderState.ACCEPTED, OrderState.PARTIALLY_FILLED, "PARTIAL"),
    (OrderState.PARTIALLY_FILLED, OrderState.FILLED, "FILL"),
    (OrderState.ACCEPTED, OrderState.FILLED, "FILL"),
    (OrderState.NEW, OrderState.REJECTED, "REJECT"),
    (OrderState.ACCEPTED, OrderState.PENDING_CANCEL, "CANCEL"),
    (OrderState.PENDING_CANCEL, OrderState.CANCELED, "CONFIRM"),
    (OrderState.ACCEPTED, OrderState.EXPIRED, "EXPIRE"),
    (OrderState.ACCEPTED, OrderState.SUSPENDED, "SUSPEND"),
]
DIAGRAM_LABEL_POSITIONS = {
    (OrderState.PENDING_NEW, OrderState.NEW): (3.2, 8.0),
    (OrderState.NEW, OrderState.ACCEPTED): (0.7, 6.0),
    (OrderState.ACCEPTED, OrderState.PARTIALLY_FILLED): (0.6, 4.0),
    (OrderState.PARTIALLY_FILLED, OrderState.FILLED): (3.2, 2.0),
    (OrderState.ACCEPTED, OrderState.FILLED): (0.15, 3.0),
    (OrderState.NEW, OrderState.REJECTED): (4.0, 7.55),
    (OrderState.ACCEPTED, OrderState.PENDING_CANCEL): (4.2, 4.55),
    (OrderState.PENDING_CANCEL, OrderState.CANCELED): (8.0, 4.55),
    (OrderState.ACCEPTED, OrderState.EXPIRED): (4.0, 3.35),
    (OrderState.ACCEPTED, OrderState.SUSPENDED): (3.15, 6.25),
}


# %%
# compliance: skip cell_size - 方框、箭头和图例循环共用同一画布
def visualize_state_machine():
    """根据权威转换表渲染运维中选定的状态路径。"""
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
    ax.set_xlim(-0.5, 13)
    ax.set_ylim(-0.2, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    add_message_title(
        ax,
        "Success descends the spine while exceptions branch right",
        subtitle="Selected operator paths; the transition table is authoritative",
    )

    box_hw, box_hh = 0.95, 0.42
    for state, (x, y) in STATE_POSITIONS.items():
        rect = mpatches.FancyBboxPatch(
            (x - box_hw, y - box_hh),
            2 * box_hw,
            2 * box_hh,
            boxstyle="round,pad=0.03,rounding_size=0.18",
            facecolor=STATE_COLORS[state],
            edgecolor=COLORS["blue"],
            linewidth=2 if state.is_terminal else 1,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y,
            state.name.replace("_", "\n"),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=(
                COLORS["silver"]
                if state
                in {
                    OrderState.NEW,
                    OrderState.ACCEPTED,
                    OrderState.PARTIALLY_FILLED,
                    OrderState.FILLED,
                    OrderState.CANCELED,
                    OrderState.REJECTED,
                    OrderState.EXPIRED,
                }
                else COLORS["neutral"]
            ),
        )

    for from_state, to_state, label in DIAGRAM_TRANSITIONS:
        x1, y1 = STATE_POSITIONS[from_state]
        x2, y2 = STATE_POSITIONS[to_state]
        dx, dy = x2 - x1, y2 - y1
        dist = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / dist, dy / dist

        pull = box_hw + 0.08 if abs(ux) > abs(uy) else box_hh + 0.08
        sx, sy = x1 + ux * pull, y1 + uy * pull
        ex, ey = x2 - ux * pull, y2 - uy * pull

        arced = (from_state, to_state) == (OrderState.ACCEPTED, OrderState.FILLED)
        connstyle = "arc3,rad=-0.55" if arced else "arc3,rad=0"

        ax.annotate(
            "",
            xy=(ex, ey),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="->",
                color=COLORS["neutral"],
                lw=1.4,
                connectionstyle=connstyle,
            ),
        )

        label_x, label_y = DIAGRAM_LABEL_POSITIONS[(from_state, to_state)]

        ax.text(
            label_x,
            label_y,
            label,
            fontsize=8,
            color=COLORS["neutral"],
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.9},
        )

    legend_items = [
        (CATEGORY_COLORS["initial"], "Initial state"),
        (CATEGORY_COLORS["active"], "Active (can fill)"),
        (CATEGORY_COLORS["pending"], "Pending action"),
        (CATEGORY_COLORS["terminal_good"], "Success (terminal)"),
        (CATEGORY_COLORS["terminal_bad"], "Failure (terminal)"),
    ]
    legend_x, legend_y_top = 11.6, 9.0
    for i, (color, label) in enumerate(legend_items):
        ax.add_patch(
            mpatches.Rectangle(
                (legend_x, legend_y_top - i * 0.55),
                0.32,
                0.32,
                facecolor=color,
                edgecolor=COLORS["blue"],
            )
        )
        ax.text(
            legend_x + 0.45,
            legend_y_top + 0.16 - i * 0.55,
            label,
            fontsize=9,
            va="center",
        )

    return fig


fig = visualize_state_machine()
show_with_alt(
    fig,
    "State diagram of the order lifecycle. The path a filled order takes runs down the left as "
    "pending, accepted, working, partially filled, filled. Rejection, cancellation and expiry "
    "branch off to the right, and the terminal states have no outgoing arrows.",
)

# %% [markdown]
# 图表展示了哪些路径会正常结束，哪些会以拒绝、取消或过期收尾。
#
# 运维团队需要这种简化状态图，因为同一订单在最终结果确定前，可能会经历多个活跃和待处理状态。
#
# %% [markdown]
# <a id="5-order-history-analysis"></a>
#
# ## 5. 订单历史分析
#
# 订单历史分析将关注点从单个订单转向一组生命周期结果，更接近对账和合规团队检查真实执行日志的方式。

# %%
# 创建多个具有不同生命周期的订单
orders = []

# 订单 1：正常成交
o1 = Order(id="ORD-001", symbol="AAPL", side="buy", qty=100, order_type="market")
o1.apply_event(OrderEvent.ACKNOWLEDGE)
o1.apply_event(OrderEvent.ACCEPT)
o1.apply_event(OrderEvent.FILL, {"qty": 100, "price": 175.50})
orders.append(o1)

# 订单 2：部分成交后取消
o2 = Order(id="ORD-002", symbol="MSFT", side="buy", qty=200, order_type="limit")
o2.apply_event(OrderEvent.ACKNOWLEDGE)
o2.apply_event(OrderEvent.ACCEPT)
o2.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 75, "price": 380.00})
o2.apply_event(OrderEvent.CANCEL_REQUEST)
o2.apply_event(OrderEvent.CANCEL_CONFIRM)
orders.append(o2)

# 订单 3：被拒
o3 = Order(id="ORD-003", symbol="GOOGL", side="sell", qty=50, order_type="limit")
o3.apply_event(OrderEvent.ACKNOWLEDGE)
o3.apply_event(OrderEvent.REJECT)
orders.append(o3)

# 订单 4：多次部分成交
o4 = Order(id="ORD-004", symbol="AMZN", side="buy", qty=150, order_type="limit")
o4.apply_event(OrderEvent.ACKNOWLEDGE)
o4.apply_event(OrderEvent.ACCEPT)
o4.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 30, "price": 178.00})
o4.apply_event(OrderEvent.PARTIAL_FILL, {"qty": 50, "price": 178.25})
o4.apply_event(OrderEvent.FILL, {"qty": 70, "price": 178.10})
orders.append(o4)

# %%
order_summary = pl.DataFrame(
    [
        {
            "id": o.id,
            "symbol": o.symbol,
            "side": o.side,
            "qty": int(o.qty),
            "filled": int(o.filled_qty),
            "state": o.state.name,
            "transitions": len(o.history),
        }
        for o in orders
    ]
)
order_summary

# %% [markdown]
# 汇总表清楚地表明，即使提交逻辑完全相同，订单也可能因转换路径不同而以成交、取消或拒绝结束。因此，
# 对账时必须检查生命周期历史，不能只查看终态。
#
# 生产日志应同时保留订单最终状态和转换次数，以便团队在异常复杂或过长的路径演变为运行事故之前及时发现。
#
# %%
# 可视化订单时间线
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

colors_by_state = {
    OrderState.PENDING_NEW: COLORS["silver_muted"],
    OrderState.NEW: COLORS["blue_light"],
    OrderState.ACCEPTED: COLORS["blue_light"],
    OrderState.PARTIALLY_FILLED: COLORS["amber"],
    OrderState.FILLED: COLORS["positive"],
    OrderState.PENDING_CANCEL: COLORS["amber_light"],
    OrderState.CANCELED: COLORS["negative"],
    OrderState.REJECTED: COLORS["negative"],
}

for i, order in enumerate(orders):
    y = len(orders) - i - 1

    # 绘制状态方框
    for j, transition in enumerate(order.history):
        color = colors_by_state.get(transition.to_state, COLORS["neutral"])
        rect = mpatches.Rectangle(
            (j, y - 0.3),
            0.9,
            0.6,
            facecolor=color,
            edgecolor=COLORS["blue"],
        )
        ax.add_patch(rect)

        # 状态名称
        name = transition.to_state.name.replace("_", "\n")
        text_color = (
            COLORS["silver"]
            if transition.to_state
            in {OrderState.NEW, OrderState.ACCEPTED, OrderState.FILLED, OrderState.REJECTED}
            else COLORS["neutral"]
        )
        ax.text(
            j + 0.45,
            y,
            name,
            ha="center",
            va="center",
            fontsize=7,
            color=text_color,
        )

    # 订单标签
    ax.text(-0.5, y, f"{order.id}\n{order.symbol}", ha="right", va="center", fontsize=9)

n_steps = max(len(o.history) for o in orders)
ax.set_xlim(-1, n_steps + 0.5)
ax.set_ylim(-1, len(orders))
ax.set_xlabel("State Transition Sequence", fontsize=12)
add_message_title(
    ax,
    "Identical submissions can end along different lifecycle paths",
    subtitle="Four deterministic order-event sequences",
)
ax.set_yticks([])
ax.set_xticks(range(n_steps))
ax.set_xticklabels([f"T{i}" for i in range(n_steps)])

show_with_alt(
    fig,
    f"Timeline of {len(orders)} order lifecycles across {n_steps} event steps, one row each. "
    "Identical submissions diverge: some run to filled, others end in rejection or "
    "cancellation, and the step at which each diverges is visible on the horizontal axis.",
)

# %% [markdown]
# 两个提交方式完全相同的订单可能以不同状态结束，时间线会展示它们分别在哪一步出现分歧。因此应保存完整
# 路径，而不只是最终状态：仅显示 `CANCELED` 无法说明订单此前是否挂单等待了一小时，而这一点关系到对账
# 异常究竟来自经纪商还是策略。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 订单管理是受控的状态转换问题；十种显式状态和转换表取代含糊的 "open/closed" 标志，避免隐藏生产错误。
# - `PENDING_CANCEL` 是典型示例：它将取消与成交竞态作为常规状态转换处理，而非对账事故。
# - 生产系统必须持久化状态和历史记录，并对重放的经纪商事件去重；本内存教学实现有意止步于转换验证。
# - 此处不涉及替换订单流程，相关实现位于 `ml4t.live.safety`；它们会建立在上述生命周期之上，而不会
#   扩展核心状态机。
#
# **下一步**：参阅 `04_alpaca_paper_trading_demo.ipynb` 和 `03_ib_paper_trading_demo.ipynb`，了解如何
# 将生命周期规则连接到真实经纪商订单提交；然后阅读 `08_pipeline_verification.ipynb`，查看这些控制如何
# 纳入第 25 章的整体部署技术栈。
