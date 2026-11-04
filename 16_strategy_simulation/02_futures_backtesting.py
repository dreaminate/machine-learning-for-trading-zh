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
# <a id="futures-backtesting-with-contract-specifications"></a>
#
# # 根据合约规格进行期货回测
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 使用 **ml4t-backtest** 引擎介绍期货专属的回测机制。报告中的每个日期都曾用于构建策略规则，因此这里没有样本外估计；换月处理仅作示例，并不能直接用于实盘部署。
#
# | 方面 | 股票 | 期货 |
# |------|------|------|
# | **盈亏公式** | (exit - entry) × qty | (exit - entry) × qty × **multiplier** |
# | **成本** | 成交金额的百分比 | **每份合约固定美元费用** |
# | **交易时段** | 市场交易时段（9:30-4 ET） | **夜盘时段**（例如 5 PM CT） |
# | **多空交易** | 卖空需要借入股票 | 无需借入股票；多空两腿都需要保证金 |
# | **仓位规模** | 股数 × 价格 | 合约数 × 价格 × **multiplier** |
#
# **学习目标**：
# 1. 定义 `ContractSpec`，并理解乘数如何将点数转换为美元盈亏。
# 2. 使用名义金额（价格 × 乘数）正确确定仓位规模。
# 3. 实现多空动量策略（这类策略很适合期货）。
# 4. 比较按合约收费与按百分比收费的成本。
# 5. 分析多元资产类别中的行业盈亏归因。
#
# **教材参考**：第 16 章第 16.2–16.3 节，交易协议和事件驱动验证。
#
# **预备条件**：
# - 第 2 章 NB 04（[`04_cme_futures_eda`](../02_financial_data_universe/04_cme_futures_eda.ipynb)）：CME 数据结构。
# - 第 2 章 NB 05（[`05_futures_session_aggregation`](../02_financial_data_universe/05_futures_session_aggregation.ipynb)）：交易时段边界（4 PM CT）。
# - 第 2 章 NB 06（[`06_futures_continuous`](../02_financial_data_universe/06_futures_continuous.ipynb)）：连续合约构造。
# - 第 16 章 NB 01–03：回测基本原理和 ml4t-backtest 基础。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""使用乘数感知模拟在 ml4t-backtest 中进行期货回测。"""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import Markdown, display

# 数据加载。
# 导入 ml4t-backtest。
from ml4t.backtest import (
    AssetClass,
    BacktestConfig,
    ContractSpec,
    DataFeed,
    Engine,
    ExecutionMode,
    OrderSide,
    Strategy,
)
from ml4t.backtest.config import CommissionType, SlippageType

from data import load_cme_futures
from utils.paths import REPO_ROOT
from utils.style import COLOR_CYCLER, COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产默认值；Papermill 会在此单元后注入覆盖参数。
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 10_000_000
LOOKBACK = 63  # 动量回看期约 3 个月。
REBALANCE_EVERY = 21  # 约每月再平衡一次（以交易日计）。
LONG_N = 2  # 做多动量排名前 2 的产品。
SHORT_N = 2  # 做空动量排名后 2 的产品。
RUN_FULL_UNIVERSE = True


# %%
def format_usd(value: float) -> str:
    """格式化带符号的美元金额，使负号位于货币符号之前。"""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


# %%
# 六个演示产品，每个行业一个。
PRODUCTS = ["ES", "CL", "GC", "ZN", "6E", "ZC"]

# %% [markdown]
# 合约规格是当前静态元数据。YAML 中的保证金比例依据 2025-12-31 的价格和 2026-05-16 的 CME 利率快照确定；模拟将其应用于 2018–2023 年，但不模拟历史合约规格或保证金变化。

# %%
SPECS_PATH = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"


def load_contract_specs_from_yaml(yaml_path: Path) -> dict[str, ContractSpec]:
    """从期货规格文件中加载点值乘数和保证金比例。"""
    with yaml_path.open() as file:
        raw = yaml.safe_load(file)

    specs = {}
    for symbol, info in raw["products"].items():
        initial_margin = info.get("initial_margin_pct")
        maintenance_margin = info.get("maintenance_margin_pct")
        assert (initial_margin is None) == (maintenance_margin is None)
        margin_pct = (initial_margin, maintenance_margin) if initial_margin is not None else None
        specs[symbol] = ContractSpec(
            symbol=symbol,
            asset_class=AssetClass.FUTURE,
            multiplier=info["tick_value"] / info["tick_size"],
            tick_size=info["tick_size"],
            margin_pct=margin_pct,
        )
    return specs


FULL_SPECS = load_contract_specs_from_yaml(SPECS_PATH)
DEMO_SPECS = {product: FULL_SPECS[product] for product in PRODUCTS}

# %% [markdown]
# <a id="1-load-cme-futures-data"></a>
#
# ## 1. 加载 CME 期货数据
#
# 使用 `load_cme_futures()` 加载按交易时段对齐的日线数据。这些日线以**中部时间下午 4 点为交易时段边界**（而非 UTC 午夜）；将 Databento 小时线聚合为日线时段的方法见第 2 章 NB 05。

# %%
cme_data = load_cme_futures(products=PRODUCTS, tenors=[0], start_date=START_DATE, end_date=END_DATE)

available_products = sorted(cme_data["product"].unique().to_list())
missing_products = [product for product in PRODUCTS if product not in available_products]
if missing_products:
    print(f"Unavailable in current data slice: {missing_products}")
PRODUCTS = [product for product in PRODUCTS if product in available_products]
if len(PRODUCTS) < LONG_N + SHORT_N:
    raise ValueError(
        "Need at least LONG_N + SHORT_N products after filtering for available futures data."
    )

print(f"Loaded {len(cme_data):,} daily bars for {cme_data['product'].n_unique()} products")
print(f"Date range: {cme_data['session_date'].min()} to {cme_data['session_date'].max()}")
print(f"Products: {sorted(cme_data['product'].unique().to_list())}")

# %% [markdown]
# 已加载的交易时段日线样本（前六行）：

# %%
cme_data.head(6)

# %% [markdown]
# <a id="2-contract-specifications---why-multipliers-matter"></a>
#
# ## 2. 合约规格——乘数为何重要
#
# 每份期货合约都有一个**乘数**（点值），用于将价格变化换算为美元盈亏：
#
# $$\text{P\&L} = (\text{exit} - \text{entry}) \times \text{qty} \times \textbf{multiplier}$$
#
# 只要点值不等于 1，省略乘数就会低估或高估美元盈亏。下表根据当前合约规格计算其影响。

# %%
spec_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    spec_rows.append(
        {
            "product": product,
            "point_value_usd": float(spec.multiplier),
            "tick_size": float(spec.tick_size),
            "initial_margin_pct": float(spec.margin_pct[0]),
            "maintenance_margin_pct": float(spec.margin_pct[1]),
        }
    )
pl.DataFrame(spec_rows)

# %% [markdown]
# 乘数范围及每份合约的近似名义金额：

# %%
notional_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    # 名义金额使用同期成交价，而非比率调整后的历史价格。
    last_price = cme_data.filter(pl.col("product") == product)["raw_close"][-1]
    notional_rows.append(
        {
            "product": product,
            "multiplier": float(spec.multiplier),
            "last_price": float(last_price),
            "notional_usd": float(last_price * spec.multiplier),
        }
    )
pl.DataFrame(notional_rows)

# %% [markdown]
# **未使用合约乘数时的 P&L 误差。**将一个有代表性的价格变化重新估值，假设每份合约的 multiplier = 1。“correct”列显示每份合约实际的美元盈亏；乘数越大，误差也越大。

# %%
examples = [
    ("ES", 10.0),  # 10 个标普指数点。
    ("CL", 0.50),  # 每桶 50 美分。
    ("GC", 5.0),  # 每盎司 5 美元。
    ("ZN", 0.5),  # 半个点。
    ("6E", 0.0010),  # 10 pips。
    ("ZC", 2.0),  # 每蒲式耳 2 美分。
]
error_rows = []
for product, move in examples:
    mult = DEMO_SPECS[product].multiplier
    error_rows.append(
        {
            "product": product,
            "move": move,
            "wrong_pnl_usd": move * 1.0,
            "correct_pnl_usd": move * mult,
            "multiplier": mult,
        }
    )
pl.DataFrame(error_rows)

# %%
# 可视化各产品乘数的范围。
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[DEMO_SPECS[p].symbol for p in PRODUCTS],
        y=[DEMO_SPECS[p].multiplier for p in PRODUCTS],
        text=[f"${DEMO_SPECS[p].multiplier:,.0f}" for p in PRODUCTS],
        textposition="outside",
        marker_color=COLORS["blue"],
    )
)
fig.update_layout(
    title="Contract multiplier by product, US dollars per point",
    xaxis_title="Product",
    yaxis_title="Multiplier ($)",
    yaxis_type="log",
    height=400,
)
show_plotly_with_alt(
    fig,
    (
        "Bar chart of contract multiplier by product, one bar per product, on a logarithmic "
        "dollar axis with each bar labelled by its own multiplier. The axis is logarithmic "
        "because the multipliers are set by each contract's specification rather than by "
        "anything comparable across products, and a linear axis would put most of them on the "
        "baseline. Drawn to establish what has to be applied before a point move in any of "
        "these products can be read as a dollar move."
    ),
)

# %% [markdown]
# <a id="3-prepare-data-for-datafeed"></a>
#
# ## 3. 为 DataFeed 准备数据
#
# ml4t-backtest 的 `DataFeed` 需要以下字段：`timestamp`（Datetime）、`symbol`、`open`、`high`、`low`、`close`、`volume`。CME 数据保留规范的 `product` 标识符；在馈送边界处将其别名映射为 `symbol`，是通用引擎所需的格式。时间戳表示中部时间下午 4 点收盘对应的交易时段标签，而非午夜时点的观测。
#
# 本示例使用比率调整后的连续合约 OHLC 计算信号和引擎估值，同时使用原始近月合约收盘价确定合约数量。这样可以避免动量序列出现拼接跳变，但并不代表显式换月。报告的美元 P&L 是基于连续序列的研究近似值，不包含换月订单、换月成本或合约级成交历史。

# %%
feed_source = cme_data.with_columns(
    pl.col("session_date").cast(pl.Datetime).alias("timestamp"),
    pl.col("product").alias("symbol"),
)

prices_df = feed_source.select(
    "timestamp",
    "symbol",
    pl.col("adj_open").alias("open"),
    pl.col("adj_high").alias("high"),
    pl.col("adj_low").alias("low"),
    pl.col("adj_close").alias("close"),
    "volume",
).sort(["timestamp", "symbol"])

roll_transitions = (
    cme_data.sort(["product", "session_date"])
    .with_columns(
        (pl.col("cum_ratio") != pl.col("cum_ratio").shift(1).over("product"))
        .fill_null(False)
        .alias("roll_transition")
    )["roll_transition"]
    .sum()
)

print(f"DataFeed prices: {prices_df.shape}")
print(f"Schema: {dict(prices_df.schema)}")
print(f"Detected ratio-adjustment transitions in the demo panel: {roll_transitions:,}")

# %% [markdown]
# DataFeed 行样例（第一个时间戳，所有资产）：

# %%
first_ts = prices_df["timestamp"][0]
prices_df.filter(pl.col("timestamp") == first_ts)

# %% [markdown]
# <a id="4-momentum-signal"></a>
#
# ## 4. 动量信号
#
# 对每个产品计算过去 63 个交易时段的收益率。该信号用于策略中的横截面排序。

# %%
# 计算每个产品的回看动量。
momentum_df = feed_source.sort(["symbol", "timestamp"]).with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(LOOKBACK).over("symbol") - 1).alias("momentum")
)

# 原始收盘价仅用于同期名义金额仓位计算的分母。
signals_df = momentum_df.select(["timestamp", "symbol", "raw_close", "momentum"])

valid_count = signals_df.filter(pl.col("momentum").is_not_null()).shape[0]
print(f"Signal rows: {len(signals_df):,} ({valid_count:,} with valid momentum)")

# %%
# 按产品展示动量随时间的变化。
fig = go.Figure()
for product in PRODUCTS:
    prod_data = momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())
    fig.add_trace(
        go.Scatter(
            x=prod_data["timestamp"].to_list(),
            y=prod_data["momentum"].to_list(),
            name=product,
            mode="lines",
            line={"color": COLOR_CYCLER[PRODUCTS.index(product)]},
        )
    )

fig.update_layout(
    title=f"Trailing {LOOKBACK}-session return by product",
    xaxis_title="Date",
    yaxis_title="Trailing return",
    yaxis_tickformat=".0%",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
# 波动范围最大的产品根据数据确定，而非预先指定：START_DATE 是 Papermill 参数，因此窗口较短时可能完全不包含 2020 年原油事件。
_ranges = {
    product: (
        momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())[
            "momentum"
        ].min(),
        momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())[
            "momentum"
        ].max(),
    )
    for product in PRODUCTS
}
_widest = max(_ranges, key=lambda k: (_ranges[k][1] or 0) - (_ranges[k][0] or 0))
_lo, _hi = _ranges[_widest]
show_plotly_with_alt(
    fig,
    (
        f"Line chart of each product's trailing {LOOKBACK}-session return over the sample, one "
        "line per product on a shared date axis. Returns rather than prices, so products "
        "whose price levels differ by orders of magnitude can share an axis at all. Drawn "
        "because this is the quantity a cross-sectional ranking sorts on: what the rule "
        "compares each month is these lines' values on one date."
    ),
)

# %% [markdown]
# <a id="5-futures-momentum-strategy"></a>
#
# ## 5. 期货动量策略
#
# 横截面动量根据近期表现为产品排序。我们**做多**表现最好的产品，**做空**表现最差的产品。这种多空结构很适合期货：
#
# - **无需借入股票**：期货做空需要保证金，而非借入股票。
# - **盈亏对称**：多头和空头的成本结构相同。
# - **总敞口明确**：可以将正负名义金额放在一起进行预算。
#
# <a id="position-sizing-for-futures"></a>
#
# ### 期货仓位规模
#
# 每个仓位都以相等的名义敞口为目标：
#
# $$\text{contracts} = \left\lfloor \frac{\text{allocation}}{\text{price} \times \text{multiplier}} \right\rfloor$$
#
# 向下取整可确保每个选中产品的仓位不超过其分配金额。如果单份合约的价值超过分配金额，就不执行该目标，而不是强行建立超额仓位。


# %%
def compute_target_contracts(
    data,
    specs: dict[str, ContractSpec],
    long_n: int,
    short_n: int,
    capital_base: float,
) -> tuple[dict[str, int], int] | None:
    """根据当前信号排序，并将等额名义敞口转换为带符号的整数合约数量。"""
    momentum = {
        asset: value
        for asset, bar in data.items()
        if (value := bar.get("signals", {}).get("momentum")) is not None and np.isfinite(value)
    }
    if len(momentum) < long_n + short_n:
        return None

    ranked = sorted(momentum, key=momentum.get, reverse=True)
    directions = {asset: 1 for asset in ranked[:long_n]}
    directions.update({asset: -1 for asset in ranked[-short_n:]})
    allocation = capital_base / (long_n + short_n)
    targets = {}
    skipped = 0
    for asset, direction in directions.items():
        raw_close = data[asset].get("signals", {}).get("raw_close")
        if raw_close is None or not np.isfinite(raw_close) or raw_close <= 0:
            continue
        quantity = int(allocation / (raw_close * specs[asset].multiplier))
        if quantity == 0:
            skipped += 1
        else:
            targets[asset] = direction * quantity
    return targets, skipped


# %%
def submit_contract_deltas(target_quantities: dict[str, int], broker) -> None:
    """提交从当前合约数量到目标数量的带符号订单增量。"""
    for asset in sorted(set(broker.positions) | set(target_quantities)):
        position = broker.get_position(asset)
        current_quantity = position.quantity if position is not None else 0.0
        delta = target_quantities.get(asset, 0.0) - current_quantity
        if abs(delta) < 1e-12:
            continue
        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        broker.submit_order(asset, abs(delta), side)


# %%
class FuturesMomentumStrategy(Strategy):
    """期货横截面动量策略，使用正确的合约规模计算方法。

    每经过 N 根 K 线再平衡一次：做多表现最好的产品，做空表现最差的产品。
    仓位按名义金额（价格 x 乘数）计算，以确保不同合约规模的产品具有相同的美元敞口。
    """

    def __init__(
        self,
        contract_specs: dict[str, ContractSpec],
        long_n: int = 2,
        short_n: int = 2,
        rebalance_every: int = 21,
    ):
        self.specs = contract_specs
        self.long_n = long_n
        self.short_n = short_n
        self.rebalance_every = rebalance_every
        self.bar_count = 0
        self.target_history = []
        self.zero_contract_targets = 0

    def on_data(self, timestamp, data, context, broker):
        self.bar_count += 1
        if self.bar_count % self.rebalance_every != 0:
            return
        current_equity = broker.get_account_value()
        if current_equity <= 0:
            return
        target_result = compute_target_contracts(
            data, self.specs, self.long_n, self.short_n, current_equity
        )
        if target_result is None:
            return
        target_quantities, skipped = target_result
        self.zero_contract_targets += skipped
        self.target_history.append((timestamp, dict(sorted(target_quantities.items()))))
        submit_contract_deltas(target_quantities, broker)


# %% [markdown]
# <a id="6-configure-and-run-backtest"></a>
#
# ## 6. 配置并运行回测
#
# `BacktestConfig` 控制所有行为设置。期货回测中：
#
# - `CommissionType.PER_CONTRACT` 按每份合约每个成交方向收取示例性的**两美元**费用，这是便于教学的整数金额，并非经纪商报价。
# - `allow_short_selling=True` 启用空头仓位。
# - `allow_leverage=True` 启用 `ContractSpec` 中按产品设定的保证金比例。
# - 5 bps 的百分比滑点是为了简化而采用的统一单位假设；生产级期货模拟器会使用产品专属的最小跳动、价差、流动性和换月成本。
#
# 动量和用于仓位规模计算的原始价格都在交易时段收盘时读取。`ExecutionMode.NEXT_BAR` 会保持已提交的整数合约数量不变，并在下一交易时段的调整后开盘价成交，因此信号不会获得进入自身成交价之前的收益。
#
# `ContractSpec` 是**产品元数据**（每种工具静态不变），而非行为参数。将 `contract_specs=` 传给 `Engine` 构造函数后，Engine 会自动将其传递给 `Broker`。

# %%
config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    # 示例性的按合约收取佣金。
    commission_type=CommissionType.PER_CONTRACT,
    commission_per_share=2.00,
    commission_minimum=2.00,
    # 滑点：价格的 5 bps。
    slippage_type=SlippageType.PERCENTAGE,
    slippage_rate=0.0005,
    # 期货回测需要启用卖空和杠杆。
    allow_short_selling=True,
    allow_leverage=True,
)

# 使用价格和动量信号创建 DataFeed。
feed = DataFeed(prices_df=prices_df, signals_df=signals_df)

# 创建策略。
strategy = FuturesMomentumStrategy(
    contract_specs=DEMO_SPECS,
    long_n=LONG_N,
    short_n=SHORT_N,
    rebalance_every=REBALANCE_EVERY,
)

# 使用合约规格创建引擎；Engine 会将规格传递给 Broker。
engine = Engine(feed=feed, strategy=strategy, config=config, contract_specs=DEMO_SPECS)

# 运行回测。
result = engine.run()

print(f"Completed target rebalances: {len(strategy.target_history):,}")
print(f"Targets below one-contract granularity: {strategy.zero_contract_targets:,}")

# %% [markdown]
# **期货动量回测——使用合约规格。**

# %%
pl.DataFrame(
    {
        "metric": [
            "Initial capital ($)",
            "Final value ($)",
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Total trades",
            "Win rate (%)",
        ],
        "value": [
            float(INITIAL_CASH),
            float(result.metrics["final_value"]),
            float(result.metrics["total_return_pct"]),
            float(result.metrics["sharpe"]),
            float(result.metrics["max_drawdown_pct"]),
            float(result.metrics["num_trades"]),
            float(result.metrics["win_rate"] * 100),
        ],
    }
)

# %% [markdown]
#
# %%
display(
    Markdown(
        f"The six-product teaching run returns **{result.metrics['total_return_pct']:.2f}%** with "
        f"a **{result.metrics['sharpe']:.2f} Sharpe** and "
        f"**{result.metrics['max_drawdown_pct']:.2f}% maximum drawdown**. The result is descriptive "
        "and in-sample. It motivates volatility targeting and portfolio-level risk limits rather "
        "than supporting a performance claim."
    )
)

# %% [markdown]
# <a id="7-analyze-trades"></a>
#
# ## 7. 分析交易
#
# 验证 Broker 是否对每种产品应用了正确的乘数。
# 每笔交易的 P&L 都应体现合约乘数的影响。

# %%
trades_df = result.to_trades_dataframe()
closed_trades = trades_df.filter(pl.col("status") == "closed")

print(f"Total trades: {len(trades_df)} ({len(closed_trades)} closed)")

# %% [markdown]
# 已平仓交易样本，包含正确计入乘数的 P&L 和成本分解：

# %%
closed_trades.select(
    [
        "symbol",
        "direction",
        "quantity",
        "entry_price",
        "exit_price",
        "pnl",
        "pnl_percent",
        "gross_pnl",
        "cost_drag",
        "bars_held",
    ]
).head(10)

# %% [markdown]
# 按产品汇总交易（P&L、胜率）：

# %%
trade_summary = (
    closed_trades.group_by("symbol")
    .agg(
        pl.len().alias("trades"),
        pl.col("pnl").sum().alias("total_pnl"),
        pl.col("pnl").mean().alias("avg_pnl"),
        (pl.col("pnl") > 0).mean().alias("win_rate"),
    )
    .sort("total_pnl", descending=True)
)
trade_summary

# %%
best_product = trade_summary.row(0, named=True)
worst_product = trade_summary.row(-1, named=True)
display(
    Markdown(
        f"P&L is concentrated: **{best_product['symbol']}** contributes "
        f"**{format_usd(best_product['total_pnl'])}**, while "
        f"**{worst_product['symbol']}** contributes "
        f"**{format_usd(worst_product['total_pnl'])}**. This small-universe result motivates the broader "
        "universe comparison, but does not establish diversification."
    )
)

# %% [markdown]
# <a id="8-without-multipliers---the-error"></a>
#
# ## 8. 不使用乘数时的误差
#
# 受控反事实将 Broker 的每个乘数都替换为 1，同时重放乘数感知版本生成的完全相同目标合约数量安排。这样可防止反事实中的权益路径变化反馈到仓位规模计算中。反事实改变的是引擎的仓位估值、保证金基数和点数到美元 P&L 的转换，而非预期订单。

# %%
UNIT_MULTIPLIER_SPECS = {
    product: ContractSpec(
        symbol=product,
        asset_class=AssetClass.FUTURE,
        multiplier=1.0,
        tick_size=spec.tick_size,
        margin_pct=spec.margin_pct,
    )
    for product, spec in DEMO_SPECS.items()
}


class TargetScheduleStrategy(Strategy):
    """重放预先计算的带符号合约数量安排，不重新计算仓位规模。"""

    def __init__(self, schedule):
        self.schedule = schedule
        self.target_history = []

    def on_data(self, timestamp, data, context, broker):
        if timestamp not in self.schedule:
            return
        target_quantities = self.schedule[timestamp]
        self.target_history.append((timestamp, target_quantities))
        submit_contract_deltas(target_quantities, broker)


# %%
target_schedule = dict(strategy.target_history)
feed_nomult = DataFeed(prices_df=prices_df, signals_df=signals_df)
strategy_nomult = TargetScheduleStrategy(target_schedule)
engine_nomult = Engine(
    feed=feed_nomult,
    strategy=strategy_nomult,
    config=config,
    contract_specs=UNIT_MULTIPLIER_SPECS,
)
result_nomult = engine_nomult.run()

assert strategy.target_history == strategy_nomult.target_history

# %%
pl.DataFrame(
    {
        "metric": ["Final value ($)", "Total return (%)", "Max drawdown (%)"],
        "with_specs": [
            result.metrics["final_value"],
            result.metrics["total_return_pct"],
            result.metrics["max_drawdown_pct"],
        ],
        "without_multipliers": [
            result_nomult.metrics["final_value"],
            result_nomult.metrics["total_return_pct"],
            result_nomult.metrics["max_drawdown_pct"],
        ],
    }
)

# %%
# 叠加绘制权益曲线。
fig = go.Figure()
ec_with = result.equity
ec_without = result_nomult.equity

fig.add_trace(
    go.Scatter(
        x=ec_with.timestamps,
        y=ec_with.values,
        name="Multiplier-aware",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=ec_without.timestamps,
        y=ec_without.values,
        name="Unit-multiplier counterfactual",
        line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    )
)
fig.add_hline(y=INITIAL_CASH, line_dash="dot", line_color=COLORS["neutral"])

fig.update_layout(
    title="Equity under broker multipliers and under unit multipliers",
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    yaxis_tickformat="$,.0f",
    height=450,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
# 图表描述从所绘制的序列中读取数值，而不写死本次运行碰巧得到的具体结果：INITIAL_CASH 是 Papermill 参数，因此测试模式下的运行可能使用不同的初始资金，任何硬编码在此处的数值都会与图表矛盾。
show_plotly_with_alt(
    fig,
    (
        "Line chart of portfolio value in dollars for two runs of the same strategy on the "
        "same signals. The solid navy line applies each contract's real multiplier; the "
        "dashed grey line is a counterfactual in which every multiplier is replaced by one "
        "and nothing else is changed. Both start from the same capital and share an axis. "
        "Drawn as a pair because the multiplier is the only difference between them, so the "
        "panel isolates what that one field does to a futures backtest."
    ),
)

# %% [markdown]
#
# %%
display(
    Markdown(
        f"With the same intended contract targets, the multiplier-aware run returns "
        f"**{result.metrics['total_return_pct']:.2f}%**, versus "
        f"**{result_nomult.metrics['total_return_pct']:.2f}%** under unit multipliers. The gap "
        "shows why point values are part of the accounting contract; neither curve should be read "
        "as a deployable rolled-futures performance estimate."
    )
)

# %% [markdown]
# <a id="9-sector-attribution"></a>
#
# ## 9. 行业盈亏归因
#
# 期货涵盖多个资产类别。每个产品都会映射到所属行业，并在行业内汇总已实现 P&L。在这个包含六个产品的示例中，每个行业恰好只有一个产品，因此下方图表只是将单个产品的 P&L 标为所属行业，并没有真正进行行业汇总；只有当资产集合足够大、每个行业包含多个产品时，这种分组才真正有意义。这里并未假设各行业之间不相关。

# %%
SECTOR_MAP = {
    "ES": "Equity Index",
    "CL": "Energy",
    "GC": "Metals",
    "ZN": "Rates",
    "6E": "FX",
    "ZC": "Agriculture",
}

sector_pnl = (
    closed_trades.with_columns(
        pl.col("symbol").replace_strict(SECTOR_MAP, default="Other").alias("sector")
    )
    .group_by("sector")
    .agg(
        pl.col("pnl").sum().alias("total_pnl"),
        pl.len().alias("trades"),
        (pl.col("pnl") > 0).mean().alias("win_rate"),
    )
    .sort("total_pnl", descending=True)
)
sector_pnl

# %%
# 可视化行业 P&L。
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=sector_pnl["sector"].to_list(),
        y=sector_pnl["total_pnl"].to_list(),
        marker_color=[
            COLORS["positive"] if pnl > 0 else COLORS["negative"]
            for pnl in sector_pnl["total_pnl"].to_list()
        ],
        text=[format_usd(p) for p in sector_pnl["total_pnl"].to_list()],
        textposition="outside",
    )
)
fig.update_layout(
    title="Realized P&L by sector",
    xaxis_title="Sector",
    yaxis_title="Total P&L ($)",
    yaxis_tickformat="$,.0f",
    height=400,
)
show_plotly_with_alt(
    fig,
    (
        "Bar chart of realized profit and loss by sector, one bar per sector, each labelled "
        "with its dollar value and coloured green above zero and red below. Sectors are "
        "ordered by their value rather than alphabetically. Each sector holds a single "
        "product in this demonstration, so the chart relabels per-product profit and loss by "
        "the sector its product belongs to rather than aggregating several products within a "
        "sector."
    ),
)

# %% [markdown]
#
# %%
best_sector = sector_pnl.row(0, named=True)
worst_sector = sector_pnl.row(-1, named=True)
display(
    Markdown(
        f"With one product per sector, sector and product attribution are identical. "
        f"**{best_sector['sector']}** contributes the most P&L "
        f"(**{format_usd(best_sector['total_pnl'])}**), while "
        f"**{worst_sector['sector']}** contributes the least "
        f"(**{format_usd(worst_sector['total_pnl'])}**). The wider universe tests whether "
        "adding eligible products changes this concentration."
    )
)

# %% [markdown]
# <a id="10-full-available-universe"></a>
#
# ## 10. 扩展到全部可用资产
#
# 从六个演示产品扩展到当前 CME 数据快照和当前规格文件中都存在的所有产品。这是一个固定的当前教学资产集合，并非历史成分集合，也不是消除了幸存者偏差的资产集合估计。每根 K 线上的产品是否符合条件，仍取决于该时间戳的数据可用性。

# %%
print(f"Loaded {len(FULL_SPECS)} product specifications from YAML")

# %% [markdown]
# 根据原始 YAML 中独立的最小跳动值关系，交叉核对实例化后的点值：点值等于 tick value 除以 tick size。

# %%
with SPECS_PATH.open() as file:
    raw_specification = yaml.safe_load(file)["products"]

verify_rows = []
for product in PRODUCTS:
    engine_multiplier = DEMO_SPECS[product].multiplier
    tick_identity = (
        raw_specification[product]["tick_value"] / raw_specification[product]["tick_size"]
    )
    verify_rows.append(
        {
            "product": product,
            "engine_multiplier": float(engine_multiplier),
            "tick_value_over_tick_size": float(tick_identity),
            "match": abs(engine_multiplier - tick_identity) < 1e-12,
        }
    )
multiplier_check = pl.DataFrame(verify_rows)
assert multiplier_check["match"].all()
multiplier_check

# %%
if RUN_FULL_UNIVERSE:
    cme_all = load_cme_futures(tenors=[0], start_date=START_DATE, end_date=END_DATE)
    available_products = set(cme_all["product"].unique().to_list())
    universe = sorted(available_products & set(FULL_SPECS.keys()))

    print(f"\nAvailable in data: {len(available_products)} products")
    print(f"Have specs for:    {len(FULL_SPECS)} products")
    print(f"Universe:          {len(universe)} products")
    print(f"Products: {universe}")

    cme_all = cme_all.filter(pl.col("product").is_in(universe))

# %%
if RUN_FULL_UNIVERSE:
    feed_full_source = cme_all.with_columns(
        pl.col("session_date").cast(pl.Datetime).alias("timestamp"),
        pl.col("product").alias("symbol"),
    )

    prices_full = feed_full_source.select(
        "timestamp",
        "symbol",
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
        "volume",
    ).sort(["timestamp", "symbol"])

    signals_full = (
        feed_full_source.sort(["symbol", "timestamp"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(LOOKBACK).over("symbol") - 1).alias(
                "momentum"
            )
        )
        .select(["timestamp", "symbol", "raw_close", "momentum"])
    )

# %%
if RUN_FULL_UNIVERSE:
    universe_specs = {p: FULL_SPECS[p] for p in universe}

    feed_full = DataFeed(prices_df=prices_full, signals_df=signals_full)
    strategy_full = FuturesMomentumStrategy(
        contract_specs=universe_specs,
        long_n=6,
        short_n=6,
        rebalance_every=REBALANCE_EVERY,
    )
    engine_full = Engine(
        feed=feed_full, strategy=strategy_full, config=config, contract_specs=universe_specs
    )

    result_full = engine_full.run()
    print(f"Full-universe target rebalances: {len(strategy_full.target_history):,}")
    print(f"Full-universe targets below one contract: {strategy_full.zero_contract_targets:,}")

# %% [markdown]
# 六个产品的基准与完整 CME 资产集合比较——动量规则和成本相同：

# %%
if RUN_FULL_UNIVERSE:
    comparison = pl.DataFrame(
        {
            "metric": [
                "Products",
                "Final value ($)",
                "Sharpe ratio",
                "Max drawdown (%)",
                "Total trades",
            ],
            "six_products": [
                float(len(PRODUCTS)),
                float(result.metrics["final_value"]),
                float(result.metrics["sharpe"]),
                float(result.metrics["max_drawdown_pct"]),
                float(result.metrics["num_trades"]),
            ],
            "full_universe": [
                float(len(universe)),
                float(result_full.metrics["final_value"]),
                float(result_full.metrics["sharpe"]),
                float(result_full.metrics["max_drawdown_pct"]),
                float(result_full.metrics["num_trades"]),
            ],
        }
    )
else:
    comparison = pl.DataFrame({"note": ["Skipped full-universe scaling (RUN_FULL_UNIVERSE=False)"]})
comparison

# %% [markdown]
#
# %%
if RUN_FULL_UNIVERSE:
    sharpe_relation = (
        "higher" if result_full.metrics["sharpe"] > result.metrics["sharpe"] else "lower"
    )
    drawdown_relation = (
        "higher"
        if result_full.metrics["max_drawdown_pct"] > result.metrics["max_drawdown_pct"]
        else "lower"
    )
    display(
        Markdown(
            f"Expanding from **{len(PRODUCTS)} to {len(universe)} products** changes closed trades "
            f"from **{result.metrics['num_trades']:.0f} to {result_full.metrics['num_trades']:.0f}**. "
            f"The broader run has a **{sharpe_relation} Sharpe** "
            f"(**{result_full.metrics['sharpe']:.2f}** versus **{result.metrics['sharpe']:.2f}**) "
            f"and **{drawdown_relation} maximum drawdown** "
            f"(**{result_full.metrics['max_drawdown_pct']:.2f}%** versus "
            f"**{result.metrics['max_drawdown_pct']:.2f}%**). Universe breadth alone does not "
            "establish diversification; Ch17-19 add risk-targeted sizing and sector constraints."
        )
    )

# %% [markdown]
# <a id="11-cost-analysis---per-contract-vs-percentage"></a>
#
# ## 11. 成本分析：按合约收费与按百分比收费
#
# 对名义金额收取统一百分比的佣金，无法在单位名义金额不同的产品之间复现固定的按合约收费。我们将配置中的示例性每合约每边 $2 费用与当前名义金额进行比较；这不是经纪商报价。

# %% [markdown]
# 按产品列出每份合约的名义金额，以及固定 \$2 佣金折算为名义金额百分比后的数值。由于乘数和价格不同，各产品的成本百分比差异明显；下方打印的最小值和最大值量化了六个演示合约的差距。

# %%
cost_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    price = float(cme_data.filter(pl.col("product") == product)["raw_close"][-1])
    notional = price * spec.multiplier
    cost_rows.append(
        {
            "product": product,
            "price": price,
            "multiplier": float(spec.multiplier),
            "notional_usd": notional,
            "two_dollar_pct_of_notional": 2.0 / notional * 100,
        }
    )
cost_table = pl.DataFrame(cost_rows)
_cost_min = cost_table["two_dollar_pct_of_notional"].min()
_cost_max = cost_table["two_dollar_pct_of_notional"].max()
print(
    f"$2/contract cost as % of notional: min {_cost_min:.4f}%, "
    f"max {_cost_max:.4f}% (ratio {_cost_max / _cost_min:.1f}×)"
)
cost_table

# %%
smallest_notional = cost_table.sort("notional_usd").row(0, named=True)
largest_notional = cost_table.sort("notional_usd").row(-1, named=True)
display(
    Markdown(
        f"The current demo notionals range from **${smallest_notional['notional_usd']:,.0f}** "
        f"({smallest_notional['product']}) to **${largest_notional['notional_usd']:,.0f}** "
        f"({largest_notional['product']}), a **{largest_notional['notional_usd'] / smallest_notional['notional_usd']:.1f}x** "
        f"spread. A flat $2 fee therefore ranges from **{_cost_min:.4f}%** to "
        f"**{_cost_max:.4f}%** of notional. Per-contract and percentage cost models encode "
        "different assumptions rather than interchangeable units."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **合约元数据属于核算的一部分。**点值乘数将价格变动换算为美元；tick size 和保证金字段则决定成交和仓位是否合规。
#
# 2. **仓位规模按名义金额计算**：$q = \lfloor \text{alloc} / (\text{price} \times \text{multiplier}) \rfloor$。这样可以确保乘数不同的产品具有相同的美元敞口。
#
# 3. **多空交易不需要借入股票**，但多头和空头都需要保证金。本 notebook 不模拟融资、组合保证金抵扣或随时间变化的保证金安排。
#
# 4. **成本单位必须与交易协议一致。**本例按每份合约每边收取示例性的 $2 费用，并设置 5 bps 滑点；生产环境的估计应按产品和时间分别计算。
#
# 5. **行业归因揭示的是集中度**，本身并不能证明分散化。第 10 节根据当前运行结果比较更广的资产集合；第 17–19 章则检验风险目标仓位规模和行业约束。
#
# 6. **连续合约序列的结果只是近似值。**比率调整价格有助于生成稳定信号，但本 notebook 不执行单份合约的换月，也不收取换月专属成本。
#
# <a id="next-steps"></a>
#
# ## 下一步
#
# - **CME 案例研究**：`case_studies/cme_futures/strategy/backtest.py`
# - **第 17 章**：基于保证金的仓位规模与投资组合构建。
# - **第 18 章**：期货交易成本分解。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
#
# - **第 2 章 NB 05**：交易时段边界聚合（中部时间下午 4 点 → 日线）。
# - **第 2 章 NB 06**：连续合约构造（Panama/比率调整）。
# - `ml4t.backtest.types.ContractSpec`：完整 API 参考。
