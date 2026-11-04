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
# <a id="interactive-brokers-basket-rebalance-demo"></a>
#
# # Interactive Brokers 组合再平衡演示
#
# **第 25 章：实时交易系统**
# **章节位置**：25.2（接入 Interactive Brokers）
#
# **Docker 镜像**：`ml4t`（需要在主机端口 7497 运行 IB TWS/Gateway）
#
# 本 Notebook 将 `03_ib_paper_trading_demo` 从单笔订单流程扩展为针对固定 20 只美国大盘股标的的完整日频再平衡流程。发布运行只做规划；选择启用的模拟交易路径则展示单笔订单演示无法涵盖的三种机制：
#
# 1. **对账。** 将 IB 当前持仓与模型目标持仓进行比较，并计算弥合差额所需的订单组合。在生产环境中，这是*唯一*修正持仓偏差的环节；如果没有这一步，每次偏离都会累积。
# 2. **组合规划和可选提交。** 构建完整的差额组合。只有明确授权的模拟运行才会通过 `SafeBroker` 并发路由订单。
# 3. **成交后归因契约。** 可选的模拟交易路径会将成交与最近一个已完成收盘价进行比较。发布模式只报告计划名义金额，不会修改经纪商状态。
#
# **标的范围**：20 只固定的美国大盘股（AAPL、MSFT、GOOGL、AMZN、META、NVDA、JPM、V、JNJ、PG、UNH、HD、DIS、MA、BAC、KO、PEP、XOM、CVX、WMT）。
#
# **交叉引用**
# - 第 25.2 节：Interactive Brokers 接入概述
# - 第 25.5 节：订单生命周期管理（`SafeBroker` 使用的状态机）
# - 第 25.7 节：运行就绪（组合外围的熔断开关和风险限制）
#
# **学习目标**
# - 将经纪商当前持仓与模型目标持仓进行比较，并将差额表示为具体订单列表。
# - 检查不会修改账户状态、且保留逐笔订单风险输入的订单计划。
# - 了解明确授权的模拟运行如何对账成交并估算执行成本。
#
# **前置条件**
# - 阅读第 25.2 节了解 IB 连接，第 25.5 节了解订单状态机。
# - 运行 IB TWS 或 Gateway，并启用模拟账户 API 访问。这是必需条件：如果会话不可访问，Notebook 会明确报错，绝不会改用模拟对象。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 设置与配置
#
# 参数单元固定部署范围：要连接的主机和端口、每次再平衡投入的名义金额，以及做多一侧覆盖的标的数。生产环境中的覆盖值通过 Papermill 传入。

# %%
"""IB 组合再平衡演示：通过 IB 模拟交易对 20 只美国大盘股进行日频再平衡。"""

import asyncio
import hashlib
import json
import logging
import warnings
from datetime import UTC, datetime

import matplotlib.pyplot as plt
import polars as pl
from async_utils import run_async
from ib_async import Stock
from ml4t.backtest import OrderSide, OrderType
from ml4t.live import LiveRiskConfig, SafeBroker
from ml4t.live.brokers.ib import IBBroker

from utils.paths import display_path, get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt


def run_demo(awaitable):
    """运行异步演示，仅屏蔽 nest_asyncio 在 Python 3.14 中的弃用警告。"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        return run_async(awaitable)


# %% [markdown]
# `MARKET_DATA_TYPE` 决定 TWS 返回哪种报价。将其设为 `None` 会沿用会话配置；如果模拟账户订阅了实时 Level 1 行情，这就是合适的选择。没有这类订阅的模拟账户会因 "No market data
# available..." 拒绝 MARKET 订单，因此本 Notebook 改为请求延迟报价。TWS 接受四个取值：1 表示实时，2 表示冻结，3 表示延迟，4 表示冻结的延迟数据。

# %% tags=["parameters"]
IB_HOST = "127.0.0.1"
IB_PORT = 7497
CLIENT_ID = 12
ACCOUNT = ""
UNIVERSE = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "JPM",
    "V",
    "JNJ",
    "PG",
    "UNH",
    "HD",
    "DIS",
    "MA",
    "BAC",
    "KO",
    "PEP",
    "XOM",
    "CVX",
    "WMT",
]
TOP_K_LONG = 5
TARGET_NOTIONAL_USD = 50_000
MAX_POSITION_USD = 15_000
MAX_ORDER_USD = 12_000
MAX_DAILY_LOSS_USD = 5_000
WARMUP_DAYS = 60
OUTSIDE_RTH = False  # 设为 True 才允许市价订单在延长交易时段执行
MARKET_DATA_TYPE: int | None = 3  # 使用延迟报价；见上文
SUBMIT_PAPER_ORDERS = False  # 只有明确选择启用后才执行；发布运行只读

# %%
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("basket_demo")
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)

print("=" * 60)
print("IB BASKET REBALANCE DEMO")
print("=" * 60)
print(f"Universe: {len(UNIVERSE)} names ({', '.join(UNIVERSE[:5])}, ...)")
print(f"Long leg: top {TOP_K_LONG} by signal")
print(f"Target notional per leg: ${TARGET_NOTIONAL_USD:,}")
print(f"Position cap: ${MAX_POSITION_USD:,}  |  Order cap: ${MAX_ORDER_USD:,}")
print(f"Host/port: {IB_HOST}:{IB_PORT}  client_id={CLIENT_ID}")
print(f"Order submission: {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (planning only)'}")

# %% [markdown]
# 配置横幅会明确显示部署边界。持仓和订单上限属于风险控制，而非建议：`SafeBroker` 会强制执行这些限制，超限时会在订单到达 IB 前抛出异常。

# %% [markdown]
# <a id="2-connect-to-ib-paper-session"></a>
#
# ## 2. 连接 IB 模拟会话
#
# 本 Notebook 必须能够连接到 IB 模拟会话，不会静默回退。如果 TWS 或 IB Gateway 未在配置的主机和端口运行，单元会打印可执行的设置说明并退出。真实经纪商不可用时悄悄替换成模拟状态的演示，不符合本章要传达的操作规范。

# %%
OUTPUT_DIR = get_output_dir(25, "ib_basket_rebalance_demo")
STATE_FILE = OUTPUT_DIR / "risk_state.json"
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# 连接门槛会拒绝无法访问的服务，以及任何并非 IB 模拟账户的受管账户。


# %%
async def open_ib_session() -> IBBroker:
    """连接 IB 模拟会话。连接失败时抛出异常并提供可执行的说明。"""
    broker = IBBroker(
        host=IB_HOST,
        port=IB_PORT,
        client_id=CLIENT_ID,
        account=ACCOUNT or None,
        market_data_type=MARKET_DATA_TYPE,
    )
    try:
        await asyncio.wait_for(broker.connect(), timeout=10.0)
    except (TimeoutError, ConnectionRefusedError, OSError) as exc:
        print()
        print("=" * 60)
        print("ERROR: IB paper session unreachable")
        print("=" * 60)
        print(f"Could not connect to {IB_HOST}:{IB_PORT} (client_id={CLIENT_ID})")
        print(f"Underlying error: {type(exc).__name__}: {exc}")
        print()
        print("Setup checklist:")
        print("  1. Start TWS or IB Gateway and log into a paper account.")
        print("  2. Edit -> Global Configuration -> API -> Settings:")
        print("     - 'Enable ActiveX and Socket Clients' must be checked.")
        print(f"     - Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).")
        print("     - 127.0.0.1 must be in 'Trusted IPs', or unchecked 'Read-Only API'.")
        print(f"  3. Confirm no other client is using client_id={CLIENT_ID}.")
        print()
        print("Re-run this notebook once TWS is reachable.")
        raise SystemExit(1) from exc
    accounts = [str(account) for account in broker.ib.managedAccounts()]
    if not accounts or any(not account.upper().startswith("DU") for account in accounts):
        await broker.disconnect()
        raise RuntimeError(
            "Refusing non-paper IB session: every managed account must start with 'DU'"
        )
    logger.info("Connected to IB paper session at %s:%s", IB_HOST, IB_PORT)
    return broker


# %%
broker = run_demo(open_ib_session())
print(f"\nVerified IB paper session connected at {IB_HOST}:{IB_PORT}")

# %% [markdown]
# 执行到此行意味着模拟会话确实已连接。此后的每笔订单、持仓快照和对账差异都反映经纪商的权威状态，而非进程内模拟结果。

# %% [markdown]
# <a id="3-wrap-in-safebroker-and-reconcile-persisted-state"></a>
#
# ## 3. 使用 SafeBroker 封装并对账持久化状态
#
# `SafeBroker` 会执行持仓和订单上限、在多次运行之间持久化熔断开关状态，并在 `connect()` 时将上一会话的持久化快照与经纪商当前持仓和待处理订单进行比较。报告不干净意味着会话之间发生了变化（盘后订单未清除、手动平仓，或上次持久化后才到达的部分成交）；提交组合前，Notebook 必须停止并由操作者调查。

# %%
risk_config = LiveRiskConfig(
    max_position_value=MAX_POSITION_USD,
    max_order_value=MAX_ORDER_USD,
    max_daily_loss=MAX_DAILY_LOSS_USD,
    max_data_staleness_seconds=120,
    shadow_mode=not SUBMIT_PAPER_ORDERS,
    state_file=str(STATE_FILE),
)
safe_broker = SafeBroker(broker, risk_config)
run_demo(safe_broker.connect())

report = safe_broker.reconciliation_report
if report is None or not report["clean"]:
    print()
    print("=" * 60)
    print("ERROR: Startup reconciliation is not clean")
    print("=" * 60)
    print(f"State file: {STATE_FILE}")
    if report is not None:
        for key in (
            "missing_positions",
            "unexpected_positions",
            "quantity_mismatches",
            "missing_pending_orders",
            "unexpected_pending_orders",
        ):
            value = report.get(key)
            if value:
                print(f"  {key}: {value}")
    print()
    print("Investigate the divergence in TWS before re-running the basket loop.")
    print(f"If the divergence is expected (manual flatten, etc.), delete {STATE_FILE} to reset.")
    raise SystemExit(1)

print(
    f"SafeBroker configured with max_position=${MAX_POSITION_USD:,}, "
    f"max_order=${MAX_ORDER_USD:,}, max_daily_loss=${MAX_DAILY_LOSS_USD:,}"
)
print(f"Reconciliation: clean (state file {display_path(STATE_FILE)})")

# %% [markdown]
# `SafeBroker.connect()` 是发现会话间状态变化所造成损害的唯一环节。上一次运行遗留的盘后待处理订单、在图形界面中手动平仓，或上次持久化后才到达的部分成交，都会显示在不干净的对账报告中；在操作者解决偏差前，Notebook 不会启动组合。由于每条交易腿都会经过 `safe_broker`，后续的持仓和订单上限会统一生效。

# %% [markdown]
# <a id="4-fetch-warmup-bars-from-ib"></a>
#
# ## 4. 从 IB 获取预热 K 线
#
# 再平衡依据 20 日动量信号对标的排序，因此 Notebook 需要约三个月的近期日频历史数据。实时交易 Notebook 必须从将执行订单的同一经纪商会话获取预热 K 线。使用研究阶段的数据加载器，可能会基于过时价格对标的排序，并根据不再反映实时行情的历史价位计算持仓规模。我们通过 `reqHistoricalDataAsync` 为标的范围中的每个标的获取 `WARMUP_DAYS` 天的日频 K 线，并通过 `asyncio.gather` 并行发送 20 个请求。


# %%
IB_BAR_AUDIT: list[dict] = []


# %% [markdown]
# 解析前会对 IB 原始 K 线计算哈希并计数，以便复现经纪商数据边界。


# %%
def audit_ib_bars(symbol: str, bars: list) -> dict:
    """返回原始记录身份和重复日期诊断信息。"""
    canonical = [
        {
            "date": str(bar.date),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume or 0),
        }
        for bar in bars
    ]
    dates = [row["date"] for row in canonical]
    payload = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode()
    return {
        "symbol": symbol,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(canonical),
        "duplicate_dates": len(dates) - len(set(dates)),
    }


# %% [markdown]
# 每个标的解析器都会保留标的身份信息，并将一根 IB 原始 K 线转换为一条规范行。


# %%
async def fetch_one_symbol_bars(ib_app: object, symbol: str, days: int) -> list[dict]:
    """从 IB 获取 `symbol` 的日频 OHLCV K 线。如果该合约没有 IB 数据，则返回 []。"""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await ib_app.qualifyContractsAsync(contract)
    if not qualified:
        logger.warning("IB could not qualify %s; skipping", symbol)
        return []
    raw_bars = await ib_app.reqHistoricalDataAsync(
        qualified[0],
        endDateTime="",
        durationStr=f"{days} D",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=True,
        # `timeout=0` 会禁用 ib_async 内部的 `asyncio.wait_for` 封装；在 Python 3.14 中配合 nest_asyncio 时，该封装会失败。IB 请求仍会使用自己的网络超时。
        timeout=0,
    )
    audit = audit_ib_bars(symbol, raw_bars)
    rows = []
    for bar in raw_bars:
        ts = bar.date
        if not isinstance(ts, datetime):
            ts = datetime.combine(ts, datetime.min.time())
        rows.append(
            {
                "symbol": symbol,
                "timestamp": ts,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(bar.volume or 0),
            }
        )
    audit["parsed_rows"] = len(rows)
    IB_BAR_AUDIT.append(audit)
    return rows


# %% [markdown]
# 通过 `asyncio.gather` 并行获取各标的数据，再将各行拼接为一个供后续步骤使用的 OHLCV 面板。


# %%
async def fetch_warmup_bars(ib_app: object, universe: list[str], days: int) -> pl.DataFrame:
    """从 IB 并行获取 `universe` 中每个标的的日频 K 线。"""
    per_symbol = await asyncio.gather(*[fetch_one_symbol_bars(ib_app, s, days) for s in universe])
    rows = [r for symbol_rows in per_symbol for r in symbol_rows]
    if not rows:
        raise RuntimeError(
            "IB returned zero bars for the entire universe; check market-data subscriptions"
        )
    return pl.DataFrame(rows).sort(["symbol", "timestamp"])


# %%
bars = run_demo(fetch_warmup_bars(broker.ib, UNIVERSE, WARMUP_DAYS))
ib_audit_frame = pl.DataFrame(IB_BAR_AUDIT)
if len(ib_audit_frame) == 0:
    raise RuntimeError("No IB bar payload reached the parser audit")
assert (ib_audit_frame["raw_rows"] == ib_audit_frame["parsed_rows"]).all()
assert ib_audit_frame["duplicate_dates"].sum() == 0


# %% [markdown]
# 决策面板会排除当前 UTC 日期，并通过原始计数核对排除情况。


# %%
bars = bars.filter(pl.col("timestamp").dt.date() < datetime.now(UTC).date())
if len(bars) == 0:
    raise RuntimeError("IB returned no completed daily bars before the current UTC date")

completed_counts = bars.group_by("symbol").len().rename({"len": "completed_rows"})
ib_audit_frame = (
    ib_audit_frame.join(completed_counts, on="symbol", how="left")
    .with_columns(pl.col("completed_rows").fill_null(0))
    .with_columns(current_or_future_rows_excluded=pl.col("parsed_rows") - pl.col("completed_rows"))
)
assert (ib_audit_frame["current_or_future_rows_excluded"] >= 0).all()
print(
    ib_audit_frame.select(
        "symbol",
        "payload_sha256",
        "raw_rows",
        "completed_rows",
        "current_or_future_rows_excluded",
    )
)

print(
    f"\nWarmup bars: {len(bars):,} rows over {bars['symbol'].n_unique()} symbols (last close: {bars['timestamp'].max().date()})"
)
latest_close = (
    bars.group_by("symbol")
    .agg(
        pl.col("close").last().alias("last_close"),
        pl.col("timestamp").last().alias("timestamp"),
    )
    .sort("symbol")
)
print(f"Latest close table: {len(latest_close)} symbols")

# %% [markdown]
# <a id="5-signal-computation-and-target-basket"></a>
#
# ## 5. 信号计算与目标组合
#
# 该信号是简单的 20 日动量代理指标，足以用于演示实时交易机制；不过第 6 章已经说明，朴素动量本身不足以成为研究级因子。目标组合做多信号排名前 `TOP_K_LONG` 的标的，其余全部保持空仓。


# %%
def compute_target_basket(bars_frame: pl.DataFrame, top_k: int, notional: float) -> pl.DataFrame:
    """返回包含 `symbol`、`signal` 和 `target_qty` 的数据框，表示当前再平衡状态。"""
    log_close = pl.col("close").log()
    with_momentum = bars_frame.with_columns(
        momentum_20d=(log_close - log_close.shift(20)).over("symbol"),
        last_close=pl.col("close").last().over("symbol"),
    )
    latest = (
        with_momentum.group_by("symbol", maintain_order=True)
        .agg(
            pl.col("momentum_20d").last().alias("signal"),
            pl.col("last_close").last().alias("last_close"),
        )
        .sort("signal", descending=True)
    )
    longs = latest.head(top_k).with_columns(
        target_notional=pl.lit(notional / top_k),
        target_qty=(pl.lit(notional / top_k) / pl.col("last_close")).round(0).cast(pl.Float64),
    )
    flats = latest.tail(len(latest) - top_k).with_columns(
        target_notional=pl.lit(0.0), target_qty=pl.lit(0.0)
    )
    return pl.concat([longs, flats], how="vertical").sort("signal", descending=True)


target = compute_target_basket(bars, TOP_K_LONG, TARGET_NOTIONAL_USD)
print("\nTarget basket (top 5 by signal):")
target.head(TOP_K_LONG)

# %% [markdown]
# 排序后的动量视图会在经纪商状态发生任何变化之前，明确显示每个标的进入或未进入目标组合的原因。

# %%
plot_target = target.sort("signal")
target_symbols = set(target.head(TOP_K_LONG)["symbol"].to_list())
bar_colors = [
    COLORS["positive"] if symbol in target_symbols else COLORS["neutral"]
    for symbol in plot_target["symbol"].to_list()
]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(
    plot_target["symbol"].to_list(),
    plot_target["signal"].to_list(),
    color=bar_colors,
)
ax.axvline(0, linestyle="--", color=COLORS["neutral"], linewidth=1)
ax.set(xlabel="20-day log return (decimal)", ylabel="US equity")
add_message_title(
    ax,
    "The strongest 20-day momentum names form the target basket",
    subtitle="Completed IB daily bars; green identifies the planned long leg",
)
show_with_alt(
    fig,
    "Horizontal bar chart of the 20-day log return for each name in the universe, sorted by "
    "signal, with a dashed line at zero. Colour marks membership: the names taken as the "
    "long leg of the target basket are drawn in one colour and the names left flat in another.",
)

# %% [markdown]
# 发送订单前打印目标组合的前几行，可审计预期的投资组合状态。在生产环境中，同一张表会作为再平衡意图记录并保存，以便与成交后的状态进行比较。

# %% [markdown]
# <a id="6-reconciliation-current-positions-versus-target"></a>
#
# ## 6. 对账：当前持仓与目标持仓
#
# 对账是区分真正实时交易循环与“发出信号后不管”的流水线的关键步骤。`current` 数据框来自经纪商，`target` 数据框来自模型；`delta` 数据框表示从当前持仓转换到目标持仓所需的订单组合。


# %%
async def fetch_current_positions(active_broker: object, universe: list[str]) -> pl.DataFrame:
    """返回按标的代码索引的经纪商当前持仓数据框，其中包含标的范围内的每个标的。"""
    raw = await active_broker.get_positions_async()
    rows = []
    for sym in universe:
        pos = raw.get(sym)
        rows.append(
            {
                "symbol": sym,
                "current_qty": float(pos.quantity) if pos else 0.0,
                "entry_price": float(pos.entry_price) if pos else 0.0,
            }
        )
    return pl.DataFrame(rows)


current_positions = run_demo(fetch_current_positions(broker, UNIVERSE))

# %% [markdown]
# `reconcile` 会连接当前持仓和目标持仓，并生成 `delta_qty` 列，即驱动组合提交步骤的逐标的订单指令。


# %%
def reconcile(current: pl.DataFrame, target_frame: pl.DataFrame) -> pl.DataFrame:
    """连接当前持仓和目标持仓，并生成 `delta_qty` 列作为逐标的订单指令。"""
    joined = current.join(target_frame, on="symbol", how="full", coalesce=True).with_columns(
        pl.col("target_qty").fill_null(0.0),
        pl.col("current_qty").fill_null(0.0),
    )
    return joined.with_columns(
        delta_qty=pl.col("target_qty") - pl.col("current_qty"),
    ).filter(pl.col("delta_qty").abs() > 0)


orders_needed = reconcile(current_positions, target)
print(f"\nReconciliation: {len(orders_needed)} orders needed to reach target")
print(orders_needed.select(["symbol", "current_qty", "target_qty", "delta_qty", "last_close"]))

# %% [markdown]
# 差额表是审计界面。每行都对应一笔有明确依据的订单；未出现的行（差额已为零）则隐含表示当前状态与目标一致。生产运行会在提交订单前检查点保存此表，因此再平衡中途崩溃后可以从同一意图恢复。

# %% [markdown]
# <a id="6b-cache-reference-prices-for-safebroker"></a>
#
# ## 6b. 为 SafeBroker 缓存参考价格
#
# 如果资产没有缓存近期价格快照，`SafeBroker.submit_order_async` 就会拒绝订单。我们使用第 4 节信号所用的同一批 `reqHistoricalDataAsync` 数据，为每个标的缓存最近一个已完成的日收盘价。Notebook 会在选取这些观测前排除当前 UTC 日期，以免未完成的日线泄漏到仓位规模计算中。
#
# 连续循环部署会将此初始缓存替换为由 `LiveEngine` 驱动的流式 `IBDataFeed`，使每次再平衡前都有持续刷新的报价。对于本次一次性的规划演示，已完成的收盘价为安全检查提供了可复现的参考值。

# %%
for row in latest_close.iter_rows(named=True):
    safe_broker.record_market_snapshot(
        row["symbol"], float(row["last_close"]), timestamp=row["timestamp"]
    )
print(f"Cached {len(latest_close)} IB-sourced reference prices for SafeBroker staleness guard")

# %% [markdown]
# <a id="7-basket-submission"></a>
#
# ## 7. 提交组合订单
#
# 通过 `asyncio.gather` 提交组合订单可以并行执行 I/O，而不改变逐笔订单的语义。每条交易腿仍会经过 `SafeBroker`，因此上限和熔断开关都会统一生效。


# %%
def dry_run_basket(basket: pl.DataFrame) -> list[dict]:
    """将订单差额转换为可审计的交易意图，不调用经纪商。"""
    return [
        {
            "symbol": row["symbol"],
            "side": "buy" if row["delta_qty"] > 0 else "sell",
            "quantity": abs(row["delta_qty"]),
            "delta_qty": row["delta_qty"],
            "order_id": None,
            "last_close": row["last_close"],
            "status": "dry_run",
        }
        for row in basket.to_dicts()
    ]


# %% [markdown]
# 提交的一条交易腿将收盘价作为风险检查提示；IB 收到的仍然是市价订单。


# %%
async def submit_one_basket_order(active_broker: SafeBroker, row: dict) -> dict:
    """通过 `SafeBroker` 提交一笔差额订单，并返回其审计记录。"""
    qty = abs(row["delta_qty"])
    side = OrderSide.BUY if row["delta_qty"] > 0 else OrderSide.SELL
    record = {
        "symbol": row["symbol"],
        "side": side.value,
        "quantity": qty,
        "delta_qty": row["delta_qty"],
        "order_id": None,
        "last_close": row["last_close"],
    }
    try:
        order = await active_broker.submit_order_async(
            asset=row["symbol"],
            quantity=qty,
            side=side,
            order_type=OrderType.MARKET,
            limit_price=float(row["last_close"]),
            outsideRth=OUTSIDE_RTH,
        )
        record.update(status="submitted", order_id=getattr(order, "order_id", None))
    except Exception as exc:  # noqa: BLE001
        record["status"] = f"rejected: {exc}"
    return record


# %% [markdown]
# 组合提交由一个显式开关控制：发布模式返回交易意图，而经授权的模拟运行会通过风险封装并发提交所有交易腿。


# %%
async def submit_basket(active_broker: SafeBroker, basket: pl.DataFrame) -> list[dict]:
    """规划或提交每一笔非零再平衡差额订单。"""
    if not SUBMIT_PAPER_ORDERS:
        return dry_run_basket(basket)
    tasks = [submit_one_basket_order(active_broker, row) for row in basket.to_dicts()]
    return await asyncio.gather(*tasks)


# %%
submissions = run_demo(submit_basket(safe_broker, orders_needed))
submissions_frame = pl.DataFrame(submissions) if submissions else pl.DataFrame()
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] == "dry_run" for record in submissions)
label = "submitted" if SUBMIT_PAPER_ORDERS else "planned"
print(f"\nBasket {label}: {len(submissions_frame)} orders")
if len(submissions_frame):
    print(submissions_frame)

# %% [markdown]
# 成交数据框是执行问题首次显现的地方。出现 `rejected` 状态的行，或 `fill_price` 与 `last_close` 之间存在较大差异时，操作者都必须在下一次再平衡前进行调查。

# %% [markdown]
# <a id="8-wait-for-fills-and-reconcile-post-submission-state"></a>
#
# ## 8. 等待成交并对账提交后的状态
#
# `submit_order_async` 会在订单进入队列后立即返回；成交结果通过 IB 回调异步到达。短暂等待可让路由完成，随后重新获取的持仓便会反映已执行的组合。等待后仍存在差额，意味着订单未成交或被拒绝；操作者需要在下一次再平衡前看到这一情况。


# %%
async def wait_for_basket_to_settle(
    active_broker: object, expected_symbols: list[str], timeout_s: float = 15.0
) -> dict:
    """轮询经纪商的持仓更新，直到所有预期标的都已反映在持仓中，或等待超时。"""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        if hasattr(active_broker, "_sync_positions"):
            await active_broker._sync_positions()
        positions = await active_broker.get_positions_async()
        present = {s for s, p in positions.items() if p.quantity != 0}
        missing = [s for s in expected_symbols if s not in present]
        if not missing:
            return positions
        await asyncio.sleep(1.0)
    return await active_broker.get_positions_async()


if SUBMIT_PAPER_ORDERS:
    expected_long = orders_needed.filter(pl.col("delta_qty") > 0)["symbol"].to_list()
    raw_post = run_demo(wait_for_basket_to_settle(broker, expected_long, timeout_s=15.0))
    post_positions = run_demo(fetch_current_positions(broker, UNIVERSE))
    post_delta = reconcile(post_positions, target)
    print(f"\nPost-submission residual deltas: {len(post_delta)}")
    if len(post_delta):
        print(post_delta.select(["symbol", "current_qty", "target_qty", "delta_qty"]))
    else:
        print("All positions reconciled to target.")
else:
    raw_post = run_demo(broker.get_positions_async())
    post_positions = current_positions
    post_delta = orders_needed
    print("\nPost-submission reconciliation skipped: planning mode made no broker mutations.")

# %% [markdown]
# **发现：**提交后仍有差额并不一定是程序缺陷，也可能是组合提交过程中触发了熔断开关或风险上限，导致某条交易腿被拦截。需要结合第 7 步中的逐笔订单状态才能区分，因此这两项结果会并列打印。

# %% [markdown]
# <a id="9-execution-cost-and-expected-versus-realised-pl"></a>
#
# ## 9. 执行成本与预期—实际盈亏
#
# 最后一步会估算每条交易腿的执行成本，并将其汇总后与部署名义金额进行比较。在生产环境中，这个数值会输入第 26 章（MLOps 与治理）的流程：`fill_price` 与 `last_close` 之间持续出现偏差，是交易场所或路由器假设发生变化的首个信号。


# %%
def execution_summary(submissions: pl.DataFrame, raw_positions: dict) -> dict:
    """将已提交订单与成交后持仓交叉核对，并报告相对于 last_close 的滑点。

    对于新建的多头持仓，成交后的 `entry_price` 是该标的的加权平均成交价。我们将其与提交时的 `last_close` 比较，以基点估算日内滑点。
    """
    if not len(submissions):
        return {"orders": 0, "notional": 0.0, "slippage_bps": 0.0, "buys": 0, "sells": 0}

    def fill_price_for(symbol: str) -> float | None:
        pos = raw_positions.get(symbol)
        return float(pos.entry_price) if pos and pos.quantity != 0 else None

    enriched = submissions.with_columns(
        fill_price=pl.col("symbol").map_elements(fill_price_for, return_dtype=pl.Float64),
    ).with_columns(
        slippage_bps=(
            (pl.col("fill_price") - pl.col("last_close")) / pl.col("last_close") * 10_000.0
        ).cast(pl.Float64),
        notional=(pl.col("fill_price") * pl.col("quantity")).cast(pl.Float64),
    )
    filled = enriched.filter(pl.col("fill_price").is_not_null())
    total_notional = float(filled["notional"].sum()) if len(filled) else 0.0
    vwap_slip = (
        float((filled["slippage_bps"] * filled["notional"]).sum() / total_notional)
        if total_notional
        else 0.0
    )
    return {
        "orders_submitted": len(submissions),
        "orders_filled": len(filled),
        "notional": total_notional,
        "slippage_bps_vwap": vwap_slip,
        "buys": int((submissions["side"] == "buy").sum()),
        "sells": int((submissions["side"] == "sell").sum()),
    }


# %%
if SUBMIT_PAPER_ORDERS:
    summary = execution_summary(submissions_frame, raw_post)
else:
    summary = {
        "orders_planned": len(submissions_frame),
        "broker_mutations": 0,
        "planned_notional": (
            float((submissions_frame["quantity"] * submissions_frame["last_close"]).sum())
            if len(submissions_frame)
            else 0.0
        ),
    }
print("\nExecution summary:")
for key, value in summary.items():
    if key in {"notional", "planned_notional"}:
        print(f"  {key:18s}: ${value:,.2f}")
    elif key == "slippage_bps_vwap":
        print(f"  {key:18s}: {value:+.2f} bps")
    else:
        print(f"  {key:18s}: {value}")

# %% [markdown]
# <a id="10-end-of-day-flatten-via-market-on-close"></a>
#
# ## 10. 通过收盘市价单在日终平仓
#
# 每日组合策略在开盘时建立持仓，并在下一次再平衡时重新评估；除非操作者明确平仓，否则会留下隔夜敞口。对此，最直接的工具是收盘市价单（Market-On-Close，MOC）：IB 会将其排入收盘集合竞价队列，目标是官方收盘价。但交易所截止时间、停牌和经纪商拒单仍使成交无法得到保证。
#
# 此单元只为本 Notebook 本次运行所建立的持仓提交反向 MOC 订单。账户中已有的持仓和订单不在其状态修改范围内。在连续循环部署中，同一个 MOC 步骤会根据下一次再平衡决策有条件地执行（如果信号仍将标的排在做多范围内，则隔夜持有；否则通过 MOC 平仓）。操作者必须遵守当前经纪商和交易所的截止时间；过晚提交的订单可能被拒绝。


# %% [markdown]
# `submit_eod_flatten` 会为本次运行建立的每个持仓提交一笔 MOC 订单。MOC 工具会将每条交易腿路由到收盘集合竞价；订单方向与当前持仓相反。


# %%
async def submit_eod_flatten(
    active_broker: SafeBroker, symbols_with_qty: list[tuple[str, float]]
) -> list[dict]:
    """为每个非零持仓提交一笔 MOC 订单，通过收盘集合竞价平仓。"""

    async def one_flatten(symbol: str, qty: float) -> dict:
        side = OrderSide.SELL if qty > 0 else OrderSide.BUY
        try:
            order = await active_broker.submit_order_async(
                asset=symbol,
                quantity=abs(qty),
                side=side,
                order_type=OrderType.MOC,
            )
            return {
                "symbol": symbol,
                "side": side.value,
                "quantity": abs(qty),
                "order_id": getattr(order, "order_id", None),
                "status": "submitted",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "symbol": symbol,
                "side": side.value,
                "quantity": abs(qty),
                "order_id": None,
                "status": f"rejected: {exc}",
            }

    tasks = [one_flatten(s, q) for s, q in symbols_with_qty]
    return await asyncio.gather(*tasks)


# %% [markdown]
# `confirm_orders_accepted` 会等待 IB 确认接受每笔 MOC 订单，然后才断开连接。没有这个门槛时，快速清理会与订单确认发生竞态，导致已排队订单始终未进入收盘集合竞价队列。


# %%
async def confirm_orders_accepted(
    active_ib: object, expected_count: int, timeout_s: float = 5.0
) -> list[dict]:
    """等待 IB 确认所有预期的未结订单（status != 'PendingSubmit'）。"""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        trades = active_ib.openTrades()
        statuses = [t.orderStatus.status for t in trades]
        if len(trades) >= expected_count and all(s != "PendingSubmit" for s in statuses):
            break
        await asyncio.sleep(0.5)
    return [
        {
            "symbol": t.contract.symbol,
            "order_type": t.order.orderType,
            "tif": t.order.tif,
            "ib_status": t.orderStatus.status,
        }
        for t in active_ib.openTrades()
    ]


# %%
if SUBMIT_PAPER_ORDERS:
    opened_symbols = {
        row["symbol"]
        for row in submissions
        if row["status"] == "submitted" and row["delta_qty"] > 0
    }
    post_flatten_positions = run_demo(fetch_current_positions(broker, UNIVERSE))
    to_flatten = [
        (row["symbol"], row["current_qty"])
        for row in post_flatten_positions.iter_rows(named=True)
        if row["symbol"] in opened_symbols and row["current_qty"] != 0
    ]
    if to_flatten:
        flatten_records = run_demo(submit_eod_flatten(safe_broker, to_flatten))
        flatten_frame = pl.DataFrame(flatten_records)
        print(f"\nEnd-of-day flatten: submitted {len(flatten_frame)} MOC order(s)")
        print(flatten_frame)

        ack = run_demo(confirm_orders_accepted(broker.ib, expected_count=len(to_flatten)))
        print(f"\nIB acknowledgement ({len(ack)} orders open at IB):")
        for row in ack:
            print(
                f"  {row['symbol']}: orderType={row['order_type']} "
                f"tif={row['tif']} status={row['ib_status']}"
            )
    else:
        print("\nEnd-of-day flatten: this run opened no positions.")
else:
    print("\nEnd-of-day flatten skipped: planning mode created no positions or orders.")

# %% [markdown]
# **发现：**MOC 工具将日终平仓简化为每条交易腿一次库调用。没有它，组合策略必须在美东时间 16:00 前提交市价单，或者接受隔夜敞口。MOC 路径明确且可审计，但仍受交易所接受和经纪商确认这两道门槛限制。
#
# **操作提示：**大多数模拟账户中的 TWS `Global Configuration → API → Settings → Auto-cancel API
# orders on disconnect` 默认设置为*启用*。启用该项后，Notebook 一断开连接，IB 就会取消这些 MOC 订单，从而导致平仓失败。明确选择启用模拟订单提交的操作者，在依赖已排队的 DAY 订单前，必须先核对该账户级设置。

# %% [markdown]
# <a id="11-teardown"></a>
#
# ## 11. 清理

# %%
run_demo(broker.disconnect())
print(f"\nIB paper session closed at {datetime.now(UTC).isoformat(timespec='seconds')}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **再平衡循环的核心是对账。** 日频再平衡并不是“提交这些订单”，而是“比较当前持仓和目标持仓，然后只提交差额”。差额表就是审计产物。
# 2. **组合 I/O 通过 `asyncio.gather` 并行处理；订单控制仍由 `SafeBroker` 执行。**并行提交是延迟优化，执行上限是风险控制；将两层分开可以避免二者相互覆盖。
# 3. **成交后对账是独立步骤。**用于*规划*组合的同一对账流程也用于*验证*组合。剩余差额会指出具体故障模式。
# 4. **执行成本是监控信号，而不是 KPI。**启用模拟订单提交后，连续多次再平衡中的平均滑点偏差会作为第 26 章的监控输入。
# 5. **程序化平仓是循环的一部分，而非操作员的额外工作。**在开盘时建立持仓的每日组合策略需要明确的平仓路径。`OrderType.MOC` 会将每条新建交易腿送入收盘集合竞价，但仍受交易所接受和截止时间规则约束。规划模式不会产生需要平仓的敞口。
# 6. **实时交易的数据源来自经纪商。**本 Notebook 的预热 K 线和提交前报价均来自 IB。研究阶段的数据加载器可能采用不同的截止日期、存续标的范围或数据供应商，因此训练流水线使用的来源与实时执行路径不同。第 25.6 节关于特征一致性的讨论同样适用：如果实时和训练数据源不同，信号可能会给出模型从未验证过的标的排名。
#
# **下一步：**参见 `10_safety_risk_demo`，了解 `SafeBroker` 如何对本组合的每条交易腿执行熔断开关和状态持久化控制。
