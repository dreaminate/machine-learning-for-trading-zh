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
# <a id="composable-exit-rules-and-portfolio-limits"></a>
#
# # 可组合退出规则与投资组合限额
# **Docker 镜像**：`ml4t`
#
# **第 19 章：风险管理**
#
# <a id="purpose"></a>
#
# ## 目的
# 使用 `ml4t.backtest.risk` 库评估仓位级退出规则、组合规则优先级，并检验投资组合层面的风险限额。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 配置仓位级退出规则（`StopLoss`、`TrailingStop`、`TakeProfit`）
# - 通过优先级和布尔逻辑组合多条规则（`RuleChain`、`AllOf`、`AnyOf`）
# - 设置投资组合级风险限额（`MaxDrawdownLimit`、`DailyLossLimit`）
# - 解读每条规则的动作、成交价格和原因
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# 第 19.4 节（回撤与恢复）、19.7 节（自适应控制）以及 19.8 节（熔断机制与治理）。
#
# <a id="prerequisites"></a>
#
# ## 前置要求
# - 熟悉第 16 章介绍的回测框架
# - 通过 `02_exit_strategies` 和 `03_position_sizing_mae_mfe` 了解这些规则的分析动机

# %%
"""配置并评估仓位规则和投资组合限额。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.backtest.risk import (
    AllOf,
    AnyOf,
    DailyLossLimit,
    GrossExposureLimit,
    MaxDrawdownLimit,
    MaxPositionsLimit,
    NetExposureLimit,
    PortfolioState,
    PositionState,
    RuleChain,
    ScaledExit,
    StopLoss,
    TakeProfit,
    TighteningTrailingStop,
    TimeExit,
    TrailingStop,
)

from data import load_etfs
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_BARS = 252

# %% [markdown]
# <a id="1-position-level-exit-rules"></a>
#
# ## 1. 仓位级退出规则
#
# `ml4t.backtest.risk.position` 模块提供作用于单个仓位的退出规则。每条规则都会评估一个 `PositionState`，并返回一个 `PositionAction`（HOLD、EXIT_FULL、EXIT_PARTIAL 或 ADJUST_STOP）。

# %% [markdown]
# <a id="creating-position-states"></a>
#
# ### 创建仓位状态
#
# 简洁的状态工厂让示例聚焦于规则行为。多头和空头收益均以入场名义金额作为统一分母。


# %%
def create_position_state(
    symbol: str = "SPY",
    side: str = "long",
    entry_price: float = 100.0,
    current_price: float = 100.0,
    bars_held: int = 0,
    bar_open: float | None = None,
    bar_high: float | None = None,
    bar_low: float | None = None,
    high_water_mark: float | None = None,
    low_water_mark: float | None = None,
) -> PositionState:
    """创建供规则评估使用的 PositionState。"""
    if side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'")

    direction = 1.0 if side == "long" else -1.0
    unrealized_return = direction * (current_price - entry_price) / entry_price
    high_mark = max(entry_price, current_price) if high_water_mark is None else high_water_mark
    low_mark = min(entry_price, current_price) if low_water_mark is None else low_water_mark

    return PositionState(
        asset=symbol,
        side=side,
        entry_price=entry_price,
        current_price=current_price,
        bar_open=current_price if bar_open is None else bar_open,
        bar_high=current_price if bar_high is None else bar_high,
        bar_low=current_price if bar_low is None else bar_low,
        quantity=100.0,
        initial_quantity=100.0,
        unrealized_pnl=direction * (current_price - entry_price) * 100.0,
        unrealized_return=unrealized_return,
        bars_held=bars_held,
        high_water_mark=high_mark,
        low_water_mark=low_mark,
        max_favorable_excursion=max(0, unrealized_return),
        max_adverse_excursion=min(0, unrealized_return),
    )


# %% [markdown]
# <a id="static-exit-rules"></a>
#
# ### 静态退出规则
#
# 静态规则使用固定阈值，在仓位存续期间不会变化。

# %%
stop_loss = StopLoss(pct=0.05)
take_profit = TakeProfit(pct=0.10)
time_exit = TimeExit(max_bars=20)

# %% [markdown]
# **`StopLoss`** 在相对于入场价的亏损达到设定百分比后退出。它以入场价为基准，因此即使仓位盈利，退出水平也不会移动。

# %%
scenarios = [
    ("Entry price", 100.0, 100.0),
    ("Down 3%", 100.0, 97.0),
    ("Down 5% (trigger)", 100.0, 95.0),
    ("Down 7%", 100.0, 93.0),
]

for name, entry, current in scenarios:
    state = create_position_state(entry_price=entry, current_price=current)
    action = stop_loss.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    print(f"  {name}: entry=${entry}, current=${current} -> {status}")
    if action.reason:
        print(f"    Reason: {action.reason}")

# %% [markdown]
# **`TakeProfit`** 与其相反：当相对于入场价的收益达到目标后退出。

# %%
scenarios = [
    ("Entry price", 100.0, 100.0),
    ("Up 5%", 100.0, 105.0),
    ("Above 10% (trigger)", 100.0, 110.01),
    ("Up 15%", 100.0, 115.0),
]

for name, entry, current in scenarios:
    state = create_position_state(entry_price=entry, current_price=current)
    action = take_profit.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    print(f"  {name}: entry=${entry}, current=${current} -> {status}")

# %% [markdown]
# **`TimeExit(max_bars=20)`** 在 20 根 K 线后退出，不考虑 P&L。

# %%
for bars in [5, 15, 19, 20, 25]:
    state = create_position_state(bars_held=bars)
    action = time_exit.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    print(f"  Bars held: {bars} -> {status}")

# %% [markdown]
# <a id="dynamic-exit-rules"></a>
#
# ### 动态退出规则
#
# 动态规则的阈值会随仓位表现调整。

# %% [markdown]
# **`TrailingStop`** 以入场后达到的最高价为基准，而非入场价，因此退出水平会随着仓位盈利逐步上移，绝不下移。该规则使用截至前一根已完成 K 线的最高水位标记，并在评估当前 K 线后更新该状态。

# %%
trailing_stop = TrailingStop(pct=0.05)

states = [
    create_position_state(entry_price=100, current_price=100),
    create_position_state(entry_price=100, current_price=110),
    create_position_state(entry_price=100, current_price=120),  # 创出新高
    create_position_state(entry_price=100, current_price=116),  # 下跌 3.3%
    create_position_state(entry_price=100, current_price=114),  # 下跌 5%（触发）
]

hwm = 100.0
for state in states:
    state.high_water_mark = hwm
    action = trailing_stop.evaluate(state)
    status = "TRIGGERED" if action.action.name != "HOLD" else "hold"
    trail_level = hwm * 0.95
    print(f"  Price ${state.current_price}: prior HWM=${hwm}, trail=${trail_level:.1f} -> {status}")
    hwm = max(hwm, state.current_price)

# %% [markdown]
# **`TighteningTrailingStop`** 根据（达到的收益、跟踪宽度）配对计划，在仓位盈利时收窄跟踪范围。其依据是，未实现收益值得更严格地保护；代价是可能会提前止损离场，而该仓位本来还会继续上涨。

# %%
tightening = TighteningTrailingStop(
    [
        (0.00, 0.05),
        (0.10, 0.03),
        (0.20, 0.02),
    ]
)

for peak_price in [108.0, 116.0, 128.0]:
    current_price = peak_price * 0.96
    state = create_position_state(
        entry_price=100,
        current_price=current_price,
        high_water_mark=peak_price,
    )
    action = tightening.evaluate(state)
    status = action.reason if action.reason else "hold"
    print(f"  Peak ${peak_price:.0f}, current ${current_price:.2f}: {status}")

# %% [markdown]
# **`ScaledExit`** 在一系列获利目标处分批卖出，每次按设定比例卖出当时剩余仓位的一部分。与这里的其他规则不同，它具有状态：会记住哪些目标已触发，因此一个实例只能用于单个仓位，并且用于其他仓位前必须重置。

# %%
scaled = ScaledExit(
    [
        (0.05, 0.25),
        (0.10, 0.33),
        (0.15, 0.50),
    ]
)

# 使用略微超出各小数阈值的价格，避免二进制浮点表示把预期的越界触发
# 变成相等判定。
for return_pct in [0.03, 0.0501, 0.08, 0.1001, 0.1501]:
    state = create_position_state(entry_price=100, current_price=100 * (1 + return_pct))
    action = scaled.evaluate(state)
    if action.action.name == "EXIT_PARTIAL":
        print(f"  At {return_pct:.2%}: EXIT {action.pct:.0%} of position ({action.reason})")
    else:
        print(f"  At {return_pct:.2%}: hold")

scaled.reset()

# %% [markdown]
# <a id="2-rule-composition"></a>
#
# ## 2. 规则组合
#
# `ml4t.backtest.risk` 模块提供多种规则组合模式：
#
# - **RuleChain**：按优先级顺序检查，以首个非 HOLD 动作为准
# - **AllOf**：所有规则都必须触发（AND 逻辑）
# - **AnyOf**：任一规则都可触发（OR 逻辑，是 RuleChain 的别名）

# %% [markdown]
# **`RuleChain`** 按顺序评估规则，并返回首个非 HOLD 动作。因此，顺序本身就是策略：若把止损放在首位，同时触及止损和目标位的 K 线就会被记为止损；在无法得知 K 线内部价格先后顺序时，这是较保守的解读。

# %%
chain = RuleChain(
    [
        StopLoss(pct=0.05),
        TakeProfit(pct=0.10),
        TrailingStop(pct=0.03),
        TimeExit(max_bars=20),
    ]
)

# 测试情景
test_cases = [
    ("Loss triggers stop", 100, 94, 5, 100),  # 止损
    ("Profit triggers TP", 100, 112, 5, 112),  # 止盈
    ("Trail triggers", 100, 108, 5, 115),  # 从 115 跌至 108（跌幅超过 3%）
    ("Time triggers", 100, 102, 22, 105),  # 持有 22 根 K 线
    ("Nothing triggers", 100, 102, 5, 102),  # 全部持有
]

for name, entry, current, bars, hwm in test_cases:
    state = create_position_state(entry_price=entry, current_price=current, bars_held=bars)
    state.high_water_mark = hwm
    action = chain.evaluate(state)
    if action.action.name != "HOLD":
        print(f"  {name}: {action.reason}")
    else:
        print(f"  {name}: HOLD")

# %% [markdown]
# **`AllOf`** 要求所有规则都触发后才退出。下方示例将收益阈值与最短持有期结合，因此短时间内盈利或长时间持平都不会单独触发退出。

# %%
all_of = AllOf(
    [
        TakeProfit(pct=0.01),
        TimeExit(max_bars=5),
    ]
)

test_cases = [
    ("Profitable, 3 bars", 0.05, 3),
    ("Profitable, 5 bars", 0.05, 5),
    ("Loss, 10 bars", -0.02, 10),
    ("Breakeven, 5 bars", 0.0, 5),
]

for name, ret, bars in test_cases:
    state = create_position_state(entry_price=100, current_price=100 * (1 + ret), bars_held=bars)
    state.unrealized_return = ret
    action = all_of.evaluate(state)
    status = "EXIT" if action.action.name != "HOLD" else "HOLD"
    print(f"  {name} (ret={ret:.0%}, bars={bars}): {status}")

# %% [markdown]
# **`AnyOf`** 在任一规则触发时退出，因此等同于 `RuleChain`。可以沿用 `02_exit_strategies` 中的经验：若某条规则在几乎每根 K 线上都会触发，它就会支配任何包含它的组合。

# %%
any_of = AnyOf(
    [
        StopLoss(pct=0.05),
        TakeProfit(pct=0.10),
        TimeExit(max_bars=20),
    ]
)
{
    "AnyOf type": type(any_of).__name__,
    "rules in chain": len(any_of.rules),
    "doc": (AnyOf.__doc__ or "").strip().splitlines()[0] if AnyOf.__doc__ else "",
}

# %% [markdown]
# <a id="3-portfolio-level-limits"></a>
#
# ## 3. 投资组合级限额
#
# 投资组合限额作用于整个投资组合状态，而非单个仓位。它们实现了第 19.8 节讨论的**熔断机制**和**防护栏**。

# %% [markdown]
# `create_portfolio_state` 将输入项（权益、高水位标记、仓位、日度 P&L）封装为 `PortfolioState`，使每项限额检查都只需处理一个对象。下方示例用它搭建演示；在生产环境中，回测器会在每根 K 线上根据经纪商状态重建 `PortfolioState`。


# %%
def create_portfolio_state(
    equity: float = 100000,
    initial_equity: float = 100000,
    high_water_mark: float = 100000,
    num_positions: int = 5,
    positions: dict[str, float] | None = None,
    daily_pnl: float = 0,
) -> PortfolioState:
    """创建供限额检查使用的 PortfolioState。"""
    if positions is None:
        positions = {f"ASSET_{i}": equity / 10 for i in range(num_positions)}
    else:
        num_positions = len(positions)

    gross = sum(abs(v) for v in positions.values())
    net = sum(positions.values())

    drawdown = (
        (high_water_mark - equity) / high_water_mark
        if high_water_mark > 0 and equity < high_water_mark
        else 0.0
    )

    return PortfolioState(
        equity=equity,
        initial_equity=initial_equity,
        high_water_mark=high_water_mark,
        current_drawdown=drawdown,
        num_positions=num_positions,
        positions=positions,
        daily_pnl=daily_pnl,
        gross_exposure=gross,
        net_exposure=net,
    )


# %% [markdown]
# **`MaxDrawdownLimit`** 包含警告和清算两个阈值，因此从“关注此情况”升级到“全部平仓”的过程已写入规则，而非在压力下临时决定。

# %%
dd_limit = MaxDrawdownLimit(max_drawdown=0.20, warn_threshold=0.15)

for dd_pct in [0.05, 0.10, 0.15, 0.18, 0.20, 0.25]:
    equity = 100000 * (1 - dd_pct)
    state = create_portfolio_state(equity=equity, high_water_mark=100000)
    result = dd_limit.check(state)
    if result.breached:
        print(f"  Drawdown {dd_pct:.0%}: {result.action.upper()} - {result.reason}")
    else:
        print(f"  Drawdown {dd_pct:.0%}: OK")

# %% [markdown]
# **`DailyLossLimit`** 在当日亏损超过当前权益的一定比例阈值时清算。以当前权益而非期初权益为基准，意味着随着组合规模缩小，限额的绝对金额也会收紧。

# %%
daily_limit = DailyLossLimit(max_daily_loss_pct=0.02)

for daily_pnl in [500, 0, -1000, -2000, -2500]:
    state = create_portfolio_state(equity=100000, daily_pnl=daily_pnl)
    result = daily_limit.check(state)
    pct = daily_pnl / 100000 * 100
    if result.breached:
        print(f"  Daily P&L ${daily_pnl:+,} ({pct:+.1f}%): {result.action.upper()}")
    else:
        print(f"  Daily P&L ${daily_pnl:+,} ({pct:+.1f}%): OK")

# %% [markdown]
# **`MaxPositionsLimit`** 在未平仓仓位数达到 10 时停止开仓。

# %%
pos_limit = MaxPositionsLimit(max_positions=10)

for n_pos in [5, 8, 10, 12]:
    positions = {f"ASSET_{i}": 10000 for i in range(n_pos)}
    state = create_portfolio_state(num_positions=n_pos, positions=positions)
    result = pos_limit.check(state)
    if result.breached:
        print(f"  {n_pos} positions: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {n_pos} positions: OK")

# %% [markdown]
# **`GrossExposureLimit`** 在总敞口超过阈值时停止新交易。总敞口将每个仓位的绝对值相加，因此等规模的多头和空头会被计为两份，而不是相互抵消为零——这正是该指标的用意，因为两者可能同时亏损。

# %%
gross_limit = GrossExposureLimit(max_gross_exposure=1.5)

for leverage in [0.8, 1.0, 1.3, 1.5, 2.0]:
    positions = {"LONG": 100000 * leverage / 2, "SHORT": -100000 * leverage / 2}
    state = create_portfolio_state(
        equity=100000,
        positions=positions,
        num_positions=2,
    )
    result = gross_limit.check(state)
    if result.breached:
        print(f"  {leverage:.0%} gross: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {leverage:.0%} gross: OK")

# %% [markdown]
# **`NetExposureLimit`** 限制的是带符号仓位之和，即方向性市场敞口。投资组合的净敞口可能处于很窄的范围内，但总仓位依然很大；因此两个限额约束的是不同风险，投资组合需要同时设置。

# %%
net_limit = NetExposureLimit(max_net_exposure=0.10, min_net_exposure=-0.10)

test_cases = [
    ("Neutral", {"LONG": 50000, "SHORT": -50000}),
    ("+5% net", {"LONG": 55000, "SHORT": -50000}),
    ("+15% net", {"LONG": 60000, "SHORT": -45000}),
    ("-12% net", {"LONG": 44000, "SHORT": -56000}),
]

for name, positions in test_cases:
    state = create_portfolio_state(equity=100000, positions=positions, num_positions=2)
    result = net_limit.check(state)
    if result.breached:
        print(f"  {name}: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {name}: OK")

# %% [markdown]
# <a id="4-practical-example-layered-rule-configuration"></a>
#
# ## 4. 实例：分层规则配置
#
# 仓位规则和投资组合限额处理的是不同决策。下方配置展示了这两个层次；此外，治理流程仍须在这些类之外规定告警升级、审批和恢复程序。

# %%
# 定义仓位级规则
position_rules = RuleChain(
    [
        StopLoss(pct=0.03),  # 3% 硬止损
        TighteningTrailingStop(
            [
                (0.00, 0.05),  # 初始跟踪宽度为 5%
                (0.10, 0.03),  # 盈利达到 10% 时收窄至 3%
                (0.20, 0.02),  # 盈利达到 20% 时收窄至 2%
            ]
        ),
        TakeProfit(pct=0.30),  # 30% 止盈
        TimeExit(max_bars=60),  # 60 根 K 线后退出
    ]
)

# 定义投资组合级限额
portfolio_limits = [
    MaxDrawdownLimit(max_drawdown=0.15, warn_threshold=0.10),
    DailyLossLimit(max_daily_loss_pct=0.02),
    MaxPositionsLimit(max_positions=20),
    GrossExposureLimit(max_gross_exposure=1.0),
]

# %% [markdown]
# 这两个层次回答的是不同问题，且都不可或缺。仓位规则按优先级决定如何处理一笔交易的不利变化：以入场价为基准的硬止损、随盈利扩大而收紧的跟踪止损、最终目标位，以及防止仓位无限期持有的最长持有期。投资组合限额则决定何时完全停止交易，无论具体是哪笔仓位造成问题：权益高点以来的回撤、单个交易日的亏损、未平仓仓位数量以及总敞口。
#
# 仓位规则看不到整个投资组合，投资组合限额也不知道应该平掉哪笔交易。上方单元格给出了配置值；下方单元格会将其打印出来，确保读者看到的正是本次评估所用的配置。

# %%
print("Position rules, in priority order:")
for rule in position_rules.rules:
    print(f"  {type(rule).__name__}")
print("\nPortfolio limits:")
for limit in portfolio_limits:
    print(f"  {type(limit).__name__}")

# %% [markdown]
# <a id="evaluate-illustrative-position-paths"></a>
#
# ### 评估示例仓位路径

# %%
positions_sim = [
    {
        "symbol": "AAPL",
        "entry_price": 150.0,
        "prices": [150, 148, 146, 145.5, 145],  # 下跌 -> 止损
    },
    {
        "symbol": "GOOGL",
        "entry_price": 100.0,
        "prices": [100, 108, 115, 118, 113],  # 上涨后触发跟踪止损
    },
    {
        "symbol": "MSFT",
        "entry_price": 300.0,
        "prices": [300, 305, 310, 308, 312],  # 稳步上涨，持有
    },
]

# %%
for pos in positions_sim:
    print(f"\n{pos['symbol']} (entry: ${pos['entry_price']})")

    hwm = pos["entry_price"]
    for i, price in enumerate(pos["prices"]):
        state = create_position_state(
            symbol=pos["symbol"],
            entry_price=pos["entry_price"],
            current_price=price,
            bars_held=i,
            high_water_mark=hwm,
        )

        action = position_rules.evaluate(state)
        ret = (price / pos["entry_price"] - 1) * 100

        if action.action.name != "HOLD":
            print(f"  Bar {i}: ${price} ({ret:+.1f}%) HWM=${hwm:.0f} -> EXIT: {action.reason}")
            break
        else:
            print(f"  Bar {i}: ${price} ({ret:+.1f}%) HWM=${hwm:.0f} -> hold")
        hwm = max(hwm, price)

# %% [markdown]
# <a id="portfolio-limit-check"></a>
#
# ### 投资组合限额检查

# %%
portfolio = create_portfolio_state(
    equity=92000,  # 从 100k 下跌
    initial_equity=100000,
    high_water_mark=105000,  # 峰值时曾上涨 5%
    daily_pnl=-1800,  # 今日下跌 1,800 美元
    num_positions=8,
    positions={f"POS_{i}": 11500 for i in range(8)},  # 总敞口为 100%
)

print("\nPortfolio State:")
print(f"  Equity: ${portfolio.equity:,.0f}")
print(f"  High Water Mark: ${portfolio.high_water_mark:,.0f}")
print(f"  Current Drawdown: {portfolio.current_drawdown:.1%}")
print(f"  Daily P&L: ${portfolio.daily_pnl:+,.0f} ({portfolio.daily_pnl / portfolio.equity:.1%})")
print(f"  Positions: {portfolio.num_positions}")
print(f"  Gross Exposure: {portfolio.gross_exposure / portfolio.equity:.0%}")

print("\nLimit Checks:")
for limit in portfolio_limits:
    result = limit.check(portfolio)
    limit_name = limit.__class__.__name__
    if result.breached:
        print(f"  {limit_name}: {result.action.upper()} - {result.reason}")
    else:
        print(f"  {limit_name}: OK")

# %% [markdown]
# <a id="5-rule-diagnostics"></a>
#
# ## 5. 规则诊断
#
# 下方图表展示的是规则机制，而非策略表现。阈值会在评估前固定；每张图都在受控状态下调用库函数，而不是对实际收益进行截断或重写。

# %% [markdown]
# <a id="trigger-timing-on-a-real-price-path"></a>
#
# ### 真实价格路径上的触发时机
#
# 仓位在 2020 年首个 SPY 收盘后建立。此后的每根 K 线提供实际观测到的 OHLC 区间。跟踪规则使用截至前一根已完成 K 线的最高水位标记，从而保持库的默认滞后时序，避免在评估当前 K 线最低价之前使用其最高价。

# %%
spy = (
    load_etfs(symbols=["SPY"], start_date="2020-01-01", end_date="2020-12-31")
    .sort("timestamp")
    .head(N_BARS)
)
entry_date = spy.item(0, "timestamp")
entry_price = float(spy.item(0, "close"))
print(f"Entry after {entry_date}: SPY close ${entry_price:.2f}; bars loaded: {spy.height}")

# %% [markdown]
# `first_trigger` 明确给出了事件顺序。入场所在 K 线不会参与测试；当前 K 线的 OHLC 对生效中的止损单可见；只有在某根 K 线结束且没有退出时，水位标记才会更新。


# %%
def first_trigger(frame: pl.DataFrame, rule_name: str, rule: object) -> dict[str, object]:
    """返回规则对首个收盘时点入场的多头仓位给出的首个动作。"""
    entry = float(frame.item(0, "close"))
    high_water_mark = entry
    low_water_mark = entry

    for bars_held, bar in enumerate(frame.iter_rows(named=True), start=0):
        if bars_held == 0:
            continue
        state = create_position_state(
            entry_price=entry,
            current_price=float(bar["close"]),
            bars_held=bars_held,
            bar_open=float(bar["open"]),
            bar_high=float(bar["high"]),
            bar_low=float(bar["low"]),
            high_water_mark=high_water_mark,
            low_water_mark=low_water_mark,
        )
        action = rule.evaluate(state)
        if action.action.name != "HOLD":
            return {
                "rule": rule_name,
                "timestamp": bar["timestamp"],
                "bars_held": bars_held,
                "close": float(bar["close"]),
                "fill_price": action.fill_price,
                "reason": action.reason,
            }
        high_water_mark = max(high_water_mark, float(bar["high"]))
        low_water_mark = min(low_water_mark, float(bar["low"]))

    raise RuntimeError(f"{rule_name} did not trigger within the observed path")


# %% [markdown]
# 同一入场点和 K 线输入三条彼此独立的规则。它们的首次动作保留了库采用的成交价格约定和可读原因。

# %%
timeline_rules = {
    "Stop loss 5%": StopLoss(pct=0.05),
    "Trailing stop 3%": TrailingStop(pct=0.03),
    "Take profit 15%": TakeProfit(pct=0.15),
}
trigger_results = pl.DataFrame(
    [first_trigger(spy, rule_name, rule) for rule_name, rule in timeline_rules.items()]
).sort("timestamp")
trigger_results

# %% [markdown]
# 触发标记使用成交价格，而曲线展示日收盘价。使用统一日期轴可避免时间接近的下跌期触发标记重叠成一团。

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spy["timestamp"].to_list(),
        y=spy["close"].to_list(),
        name="SPY close",
        line=dict(color=COLORS["neutral"], width=2),
    )
)
for result, color in zip(
    trigger_results.iter_rows(named=True),
    ml4t_palette(trigger_results.height, categorical=True),
    strict=True,
):
    fig.add_trace(
        go.Scatter(
            x=[result["timestamp"]],
            y=[result["fill_price"]],
            mode="markers",
            name=result["rule"],
            marker=dict(color=color, size=11, line=dict(color=COLORS["bg_light"], width=1)),
            hovertemplate=(
                f"{result['rule']}<br>%{{x|%Y-%m-%d}}<br>Fill $%{{y:.2f}}<extra></extra>"
            ),
        )
    )
fig.update_layout(
    title=(
        "SPY Trigger Dates Differ Across Exit Rules"
        "<br><sup>Long entry after the first 2020 close; default stop-price fills</sup>"
    ),
    xaxis_title="Date",
    yaxis_title="SPY price ($)",
    height=430,
    legend_title_text="First action",
)
show_plotly_with_alt(
    fig,
    "A price path with markers showing where each rule in the chain would have triggered, so the order in which they fire is visible against the same series.",
)

# %% [markdown]
# <a id="rule-priority-across-position-states"></a>
#
# ### 不同仓位状态下的规则优先级
#
# 仅使用收盘价的网格将规则组合语义单独呈现。当 20 根 K 线的时间退出与价格规则重叠时，`RuleChain` 会返回声明顺序靠前的规则。

# %%
return_grid = np.arange(-10, 16, 1)
bars_grid = np.arange(0, 31, 2)
exit_chain = RuleChain([StopLoss(pct=0.05), TakeProfit(pct=0.10), TimeExit(max_bars=20)])
exit_code = {"HOLD": 0, "stop_loss": 1, "take_profit": 2, "time_exit": 3}
exit_surface = np.zeros((len(bars_grid), len(return_grid)), dtype=int)

for row_idx, bars_held in enumerate(bars_grid):
    for col_idx, return_pct in enumerate(return_grid):
        state = create_position_state(
            entry_price=100.0,
            current_price=100.0 * (1 + return_pct / 100),
            bars_held=int(bars_held),
        )
        action = exit_chain.evaluate(state)
        reason_key = next((key for key in exit_code if action.reason.startswith(key)), "HOLD")
        exit_surface[row_idx, col_idx] = exit_code[reason_key]

# %% [markdown]
# 分类图将 `HOLD`、入场止损、获利目标和时间退出区分开来。颜色表示动作，而非表现。

# %%
exit_colors = [
    COLORS["silver_muted"],
    COLORS["negative"],
    COLORS["positive"],
    COLORS["amber"],
]
exit_scale = [
    [0.0, exit_colors[0]],
    [1 / 6, exit_colors[0]],
    [1 / 6, exit_colors[1]],
    [0.5, exit_colors[1]],
    [0.5, exit_colors[2]],
    [5 / 6, exit_colors[2]],
    [5 / 6, exit_colors[3]],
    [1.0, exit_colors[3]],
]

# %% [markdown]
# 颜色条直接标出每种动作的名称，读者无需自行解读分类编码。

# %%
fig = go.Figure(
    go.Heatmap(
        x=return_grid,
        y=bars_grid,
        z=exit_surface,
        zmin=0,
        zmax=3,
        colorscale=exit_scale,
        colorbar=dict(
            title="First action",
            tickmode="array",
            tickvals=[0, 1, 2, 3],
            ticktext=["HOLD", "STOP", "PROFIT", "TIME"],
        ),
        hovertemplate="Return %{x}%<br>Bars %{y}<br>Action code %{z}<extra></extra>",
    )
)
fig.update_layout(
    title=(
        "Rule Priority Resolves Overlapping Exit Conditions"
        "<br><sup>Close-only state grid; stop loss precedes take profit and time exit</sup>"
    ),
    xaxis_title="Return from entry (%)",
    yaxis_title="Bars held",
    height=430,
)
show_plotly_with_alt(
    fig,
    "A grid of position states by rule, coloured by the action each rule returns, showing which rule claims each region of the state space under the chain's priority order.",
)

# %% [markdown]
# <a id="portfolio-escalation-surface"></a>
#
# ### 投资组合告警升级表面图
#
# 投资组合状态图组合了两项独立检查，不会虚构实际收益。每个单元格都会构造一个 `PortfolioState`，调用两项限额；若两者都被突破，则报告较严重的动作。

# %%
drawdown_grid = np.arange(0, 26, 2.5)
daily_loss_grid = np.arange(0, 4.1, 0.5)
portfolio_surface = np.zeros((len(drawdown_grid), len(daily_loss_grid)), dtype=int)

for row_idx, drawdown_pct in enumerate(drawdown_grid):
    for col_idx, daily_loss_pct in enumerate(daily_loss_grid):
        equity = 100000 * (1 - drawdown_pct / 100)
        state = create_portfolio_state(
            equity=equity,
            high_water_mark=100000,
            daily_pnl=-equity * daily_loss_pct / 100,
            num_positions=0,
            positions={},
        )
        actions = {
            result.action
            for result in (dd_limit.check(state), daily_limit.check(state))
            if result.breached
        }
        portfolio_surface[row_idx, col_idx] = (
            2 if "liquidate" in actions else 1 if "warn" in actions else 0
        )

# %% [markdown]
# 表面图中的边界来自类的约定，并非近似值：每项限额都会在一个设定水平发出警告，在另一个水平执行清算；而日亏损限额没有警告区间，一旦触发便直接清算。

# %%
portfolio_colors = [COLORS["silver_muted"], COLORS["amber"], COLORS["negative"]]
portfolio_scale = [
    [0.0, portfolio_colors[0]],
    [0.25, portfolio_colors[0]],
    [0.25, portfolio_colors[1]],
    [0.75, portfolio_colors[1]],
    [0.75, portfolio_colors[2]],
    [1.0, portfolio_colors[2]],
]
fig = go.Figure(
    go.Heatmap(
        x=daily_loss_grid,
        y=drawdown_grid,
        z=portfolio_surface,
        zmin=0,
        zmax=2,
        colorscale=portfolio_scale,
        colorbar=dict(
            title="Action",
            tickmode="array",
            tickvals=[0, 1, 2],
            ticktext=["OK", "WARN", "LIQUIDATE"],
        ),
        hovertemplate="Daily loss %{x}%<br>Drawdown %{y}%<extra></extra>",
    )
)
fig.update_layout(
    title=(
        "Drawdown and Daily-Loss Limits Form an Escalation Surface"
        "<br><sup>MaxDrawdownLimit(20%, warn 15%) and DailyLossLimit(2%)</sup>"
    ),
    xaxis_title="Daily loss (% of current equity)",
    yaxis_title="Drawdown from high-water mark (%)",
    height=430,
)
show_plotly_with_alt(
    fig,
    "A surface of portfolio state by limit outcome in three bands - no action, warn, and liquidate - with the warning band visible only for the limits that define one.",
)

# %% [markdown]
# <a id="6-demonstrated-api-coverage"></a>
#
# ## 6. 已演示的 API 覆盖范围
#
# 此处清单仅汇总上文实际使用的类。数量由名称列表计算，因此不会与所展示的清单不一致。

# %%
demonstrated_api = {
    "Position rules": (
        "StopLoss",
        "TakeProfit",
        "TimeExit",
        "TrailingStop",
        "TighteningTrailingStop",
        "ScaledExit",
    ),
    "Composition patterns": ("RuleChain", "AllOf", "AnyOf"),
    "Portfolio limits": (
        "MaxDrawdownLimit",
        "DailyLossLimit",
        "MaxPositionsLimit",
        "GrossExposureLimit",
        "NetExposureLimit",
    ),
}
library_coverage = pl.DataFrame(
    {
        "category": list(demonstrated_api),
        "count": [len(names) for names in demonstrated_api.values()],
        "examples": [", ".join(names) for names in demonstrated_api.values()],
    }
)
library_coverage

# %% [markdown]
# **章节衔接**：
#
# - §19.4 在回撤和恢复管理中介绍 `StopLoss`、`TrailingStop` 和 `TighteningTrailingStop`。
# - §19.7 通过 `RuleChain` 介绍自适应控制。
# - §19.8 通过 `MaxDrawdownLimit`、`DailyLossLimit` 介绍熔断机制。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **退出规则和投资组合限额是不同的控制手段，不能互相替代。** 仓位规则关注单笔交易并决定是否平仓；投资组合限额关注整个组合并决定是否继续交易。即使每个仓位单独看都正常，整个组合仍可能超过回撤限额；反过来，即使组合整体没有问题，也可能需要平掉某一笔仓位。
#
# 2. **规则链中的顺序属于策略，而非实现细节。** 首个触发的规则生效，因此若规则链先评估目标位再评估止损，那么一根同时触及两者的 K 线就会被记录为盈利退出。应有意识地决定并明确说明顺序；`02_exit_strategies` 也出于同样原因处理了这一问题。
#
# 3. **弄清哪些规则会保存状态。** 这里大多数规则都会在每根 K 线上重新评估仓位，而分批退出规则不会：它会记住哪些目标已触发，因此在不同仓位间复用同一实例，会从第二个仓位开始悄悄跳过已触发的目标。
#
# 4. **检查每条规则在当前 K 线上能使用哪些信息。** 若移动止损读取当前 K 线的最高价设置随后用于判断的水位标记，就使用了订单当时并不可得的信息。这里的默认规则使用已完成 K 线的数据更新水位标记。
#
# 5. **区分总敞口和净敞口，并同时限制两者。** 总敞口对仓位绝对值求和，净敞口则对带符号仓位求和。市场中性组合的净敞口可能接近零，但总敞口仍很大；若组合加杠杆，只设置其中一个限额就无法捕捉全部风险。
#
# 6. **限额类负责执行阈值，而不负责决定阈值。** 阈值应由风险授权确定；配套流程——通知谁、谁可以批准覆盖、满足什么条件才能恢复交易——不属于库本身，但正是这些流程让熔断机制可用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 这里的每个示例都在评估人工构造的状态，而非回测。它们没有衡量应用这些规则能带来多少收益或成本；诊断结果展示的是规则何时触发，而非该时点触发是否正确。
# - 仓位状态是手工构造的，分别放在每个阈值的两侧。这适合演示接口约定，但不能说明真实路径到达这些状态的频率。
# - 所有退出都未计入成本。规则之间的主要区别在于平仓频率，而交易成本恰恰取决于这一点。
# - 投资组合限额依据组合的单个状态快照检查，而不是一段连续序列，因此这里没有演示限额突破并停止交易后会发生什么。
#
# API 参考：`ml4t.backtest.risk`。
#
# **下一节**：[`11_systematic_risk_sweep`](11_systematic_risk_sweep.ipynb) 将这些仓位规则应用于不同阈值网格，并解读得到的结果面。
