# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="fx-pairs-deployment-loop"></a>
#
# # 外汇货币对部署循环
#
# **第 25 章：实时交易系统**
# **章节位置**：25.6（通过流水线验证确保技术一致性）
#
# **Docker 镜像**：`ml4t`（需要在主机端口 7497 运行 IB TWS/Gateway，并具有外汇交易权限）
#
# 本 Notebook 演示本章的外汇部署循环。*第 12 章*的外汇货币对案例研究使用 20 个主要货币对和交叉货币对（从 `AUD_JPY` 到
# `USD_JPY`）训练日频横截面模型；本 Notebook 则通过 Interactive Brokers 模拟账户重现该策略的部署循环。该账户同时提供实时数据平面（通过 IDEALPRO 上的 `reqHistoricalDataAsync` 获取日频外汇 K 线）和执行平面（在 IDEALPRO 上下达外汇现货订单）。循环包含六个步骤：
#
# 1. **连接** TWS 或 IB Gateway 模拟会话。
# 2. **训练** Ridge 回归模型，使用历史 20 个货币对的日频面板和一组简洁的内联特征方案（收益、动量、波动率）。
# 3. **持久化**部署产物到配置的独立输出目录。
# 4. **预测**最新横截面：从 IB 获取日频外汇 K 线，并为全部 20 个货币对评分。
# 5. **规划**基于已确认资格的 IB 外汇合约、在 IDEALPRO 上构建得到的 Top-K 做多组合；只有明确选择启用后才提交模拟订单。
# 6. **持久化**本次运行，保存为用于监控和审计的 JSON 记录。
#
# **为什么只用一个交易场所？** 外汇是少数可以由单一经纪商同时提供数据平面和执行平面的资产类别之一：IB 的 IDEALPRO 交易台在外汇交易周内提供连续的银行间报价，模拟账户也通过相同的数据和订单流进行路由（显然，模拟成交不会影响真实市场）。这与 NB09 中的加密货币部署循环不同；由于没有单一零售交易场所同时提供二者，NB09 必须将数据（OKX）和执行（Alpaca 模拟交易）分开。
#
# **重要说明。** 本 Notebook 是一次部署工程演练，不构成投资建议。使用真实账户凭据进行 IB 模拟交易会调用真实经纪商会话，但不会投入资金。本 Notebook 旨在讲解部署循环的操作机制，不建议使用真实资金交易这一策略。
#
# **交叉引用**
# - 第 12 章：外汇货币对案例研究（模型训练和注册表）
# - 第 7 章：日频外汇的前向收益标签
# - 第 25.2 节：接入 Interactive Brokers
# - 第 25.6 节：跨交易场所的流水线验证
# - 第 26 章：重复模型服务与监控
#
# **学习目标**
# - 不使用模拟组件，实际运行外汇货币对策略的重新训练和部署循环。
# - 使用同一经纪商（IB 模拟账户）同时提供数据平面和执行平面，并分析相较于 NB09 这种对称结构如何简化流程。
# - 展示外汇部署特有的摩擦：合约确认资格和 IDEALPRO 最小交易量。
#
# **前置条件**
# - 本地运行 **TWS 或 IB Gateway**，已启用 API 访问并登录模拟账户。默认端口为 7497（TWS）或 4002（Gateway）。
# - `ML4T_DATA_PATH/fx_pairs` 下的历史外汇面板（通过 `data.load_fx_pairs` 加载）。
# - 前向收益标签 parquet 文件：`case_studies/fx_pairs/labels/fwd_ret_1d.parquet`。

# %%
"""外汇货币对部署循环：在 IB 上训练、预测、模拟交易并持久化。"""

import asyncio
import hashlib
import json
import logging
import pickle
import warnings
from datetime import UTC, datetime, timedelta

import matplotlib.pyplot as plt
import polars as pl
from async_utils import run_async
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import load_fx_pairs
from utils.config import CASE_STUDIES_DIR
from utils.paths import display_path, get_chapter_dir, get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

try:
    from ib_async import Forex
except ImportError as exc:
    raise RuntimeError(
        "ib_async is required for the IB data and execution planes. "
        "Install with: uv pip install ib_async"
    ) from exc

from ml4t.backtest import OrderSide
from ml4t.live.brokers.ib import IBBroker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fx_pairs_deployment")
logging.getLogger("ml4t").setLevel(logging.WARNING)
# ib_async 会通过 `Wrapper.error` 以 INFO 级别记录 IB 状态码 2100–2199（“Market data farm connection is OK”），因此 basicConfig(INFO) 会在连接单元中输出其中的 14 条。订单验证警告和所有错误仍会以 WARNING 或更高等级显示。
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)


def run_demo(awaitable):
    """运行异步演示，仅屏蔽 nest_asyncio 在 Python 3.14 中的弃用警告。"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        return run_async(awaitable)


# %% tags=["parameters"]
TRAIN_END_DATE = "2024-12-31"
RIDGE_ALPHA = 1.0
TOP_K = 5  # 做多预测收益排名前 K 的货币对
BASE_QTY_PER_LEG = 20_000.0  # 每条交易腿的基准货币单位数；IDEALPRO 的主要货币对按 1,000 单位递增
IB_HOST = "127.0.0.1"
IB_PORT = 7497  # TWS 模拟账户端口为 7497，Gateway 模拟账户端口为 4002
IB_CLIENT_ID = 11
IB_HISTORICAL_DURATION = "60 D"
IB_CONNECT_TIMEOUT_S = 30.0  # Gateway 即使接受套接字但从不完成同步，也不能让程序一直挂起
SUBMIT_PAPER_ORDERS = False  # 仅在明确选择启用后执行；发布运行采用 dry-run

# %% [markdown]
# <a id="1-setup-and-ib-connection"></a>
#
# ## 1. 设置并连接 IB
#
# 同一个 TWS/Gateway 会话同时支持数据和执行。若会话无法访问，Notebook 会明确报错，而不会静默降级。部署循环若隐藏故障模式，就会传递错误的经验。

# %%
CHAPTER_DIR = get_chapter_dir(25)
ARTIFACTS_DIR = get_output_dir(25, "fx_deployment")
RUNS_DIR = ARTIFACTS_DIR / "runs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

CASE_STUDY_UNIVERSE = [
    "AUD_JPY",
    "AUD_NZD",
    "AUD_USD",
    "CAD_JPY",
    "CHF_JPY",
    "EUR_AUD",
    "EUR_CAD",
    "EUR_CHF",
    "EUR_GBP",
    "EUR_JPY",
    "EUR_USD",
    "GBP_AUD",
    "GBP_CHF",
    "GBP_JPY",
    "GBP_USD",
    "NZD_JPY",
    "NZD_USD",
    "USD_CAD",
    "USD_CHF",
    "USD_JPY",
]

# IB Forex 标的代码会去掉下划线（在 IDEALPRO 上，EUR_USD → EURUSD）。
IB_SYMBOL = {sym: sym.replace("_", "") for sym in CASE_STUDY_UNIVERSE}


# %% [markdown]
# 实时特征方案与下文训练的精简日频模型保持一致。


# %%
FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "vol_ratio",
    "rsi_14",
    "dist_ma_21d",
]


# %% [markdown]
# 启动横幅会明确显示服务、数据、执行、产物和状态变更的边界。


# %%
print("=" * 70)
print("FX PAIRS DEPLOYMENT LOOP")
print("=" * 70)
print(f"Strategy universe: {len(CASE_STUDY_UNIVERSE)} pairs (case-study underscored)")
print(f"  Single venue:    Interactive Brokers paper ({IB_HOST}:{IB_PORT})")
print("  Data plane:      reqHistoricalDataAsync, daily MIDPOINT bars")
print("  Execution plane: Forex spot on IDEALPRO")
print(f"Artifacts dir:     {display_path(ARTIFACTS_DIR)}")
print(f"Order submission:  {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)'}")

# %%
print("\nConnecting to IB paper session ...")


# %% [markdown]
# 连接门槛会拒绝无法访问的服务，以及任何并非 IB 模拟账户的受管账户。连接调用设有截止时间，因为 Gateway 可能接受套接字连接后，却始终不响应持仓和订单同步请求，导致 Notebook 一直等待，既不报错，也无法继续检查。`12_ib_basket_rebalance_demo` 也以相同方式限制连接等待时间。


# %%
async def open_ib() -> IBBroker:
    broker = IBBroker(host=IB_HOST, port=IB_PORT, client_id=IB_CLIENT_ID)
    try:
        await asyncio.wait_for(broker.connect(), timeout=IB_CONNECT_TIMEOUT_S)
    except Exception as exc:
        msg = (
            f"Could not connect to IB at {IB_HOST}:{IB_PORT} "
            f"within {IB_CONNECT_TIMEOUT_S:.0f}s: {exc}\n"
            "Checklist:\n"
            "  1. Start TWS or IB Gateway and log into a paper account.\n"
            "  2. Configure → API → Settings: enable ActiveX/Socket Clients.\n"
            f"     Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).\n"
            "  3. Allow 127.0.0.1 in Trusted IPs.\n"
            "  4. Re-run this notebook once TWS is reachable."
        )
        raise RuntimeError(msg) from exc
    accounts = [str(account) for account in broker.ib.managedAccounts()]
    if not accounts or any(not account.upper().startswith("DU") for account in accounts):
        await broker.disconnect()
        raise RuntimeError(
            "Refusing non-paper IB session: every managed account must start with 'DU'"
        )
    print(f"Connected to a verified IB paper session ({len(accounts)} managed account(s)).")
    return broker


# %%
broker = run_demo(open_ib())

# %% [markdown]
# <a id="qualify-forex-contracts"></a>
#
# ### 确认外汇合约资格
#
# 每个外汇货币对都必须先在 IB 合约范围中解析，之后才能定价或交易。我们一次性确认案例研究中全部 20 个货币对的资格，并将确认后的 Forex 合约缓存在经纪商对象中，以便后续的 `submit_order_async` 调用能够找到它们。


# %%
async def qualify_forex_contracts():
    """解析案例研究所用货币对的 `Forex(symbol)` 合约并将其缓存。

    `IBBroker._contracts` 是经纪商在 `submit_order_async` 中查询的缓存；在此填充该缓存，可确保提交路径使用已确认资格的 Forex 合约（IDEALPRO），而不是默认的 `Stock(symbol, "SMART", "USD")`。
    """
    pairs_to_qualify = [Forex(IB_SYMBOL[sym]) for sym in CASE_STUDY_UNIVERSE]
    qualified = await broker.ib.qualifyContractsAsync(*pairs_to_qualify)
    qualified_by_local = {q.localSymbol.replace(".", ""): q for q in qualified if q.conId}
    out = {}
    missing = []
    for sym in CASE_STUDY_UNIVERSE:
        ib_sym = IB_SYMBOL[sym]
        if ib_sym in qualified_by_local:
            contract = qualified_by_local[ib_sym]
            out[sym] = contract
            broker._contracts[ib_sym] = contract
        else:
            missing.append(sym)
    return out, missing


qualified_contracts, missing_contracts = run_demo(qualify_forex_contracts())
print(
    f"\nQualified {len(qualified_contracts)}/{len(CASE_STUDY_UNIVERSE)} Forex contracts "
    f"on IDEALPRO."
)
if missing_contracts:
    print(f"  Missing: {', '.join(missing_contracts)}")

# %% [markdown]
# 上方的资格确认表是本次运行中覆盖情况的权威结果。缺失的合约会明确显示，且绝不会进入实时横截面。这个显式门槛避免将经纪商覆盖范围变成未说明的假设。

# %% [markdown]
# <a id="2-build-training-panel"></a>
#
# ## 2. 构建训练面板
#
# `load_fx_pairs` 加载的历史日频 K 线是训练数据源。将特征与前向收益标签连接起来，构成 Ridge 模型的拟合面板。

# %%
print("\n" + "=" * 70)
print("STEP 2: BUILD TRAINING PANEL")
print("=" * 70)

prices = (
    load_fx_pairs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
# load_fx_pairs 返回日内 K 线；将每个（标的、日期）压缩为一行，使用每个交易时段的最后一根 K 线。
prices = (
    prices.with_columns(pl.col("timestamp").dt.date().alias("_session_date"))
    .group_by(["symbol", "_session_date"], maintain_order=True)
    .agg(
        [
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        ]
    )
    .rename({"_session_date": "timestamp"})
    .sort(["symbol", "timestamp"])
)
print(f"Loaded daily prices: {prices.shape}")

# %% [markdown]
# <a id="feature-schema"></a>
#
# ### 特征方案
#
# 部署循环的八特征方案基于日频 OHLCV 计算。窗口大小以交易日计。训练面板（步骤 2）和实时横截面（步骤 4）都会使用该方案。


# %%
def daily_rsi_expression(window: int = 14) -> pl.Expr:
    """返回每个标的的有界滚动 RSI 表达式。"""
    change = pl.col("close") - pl.col("close").shift(1).over("symbol")
    avg_gain = change.clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    avg_loss = (-change).clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    return (100 * avg_gain / (avg_gain + avg_loss).clip(lower_bound=1e-10)).alias("rsi_14")


# %% [markdown]
# 先计算收益，因为波动率以及短期与长期波动率之比都依赖收益。


# %%
def compute_features_daily(panel: pl.DataFrame) -> pl.DataFrame:
    """在日频面板上计算部署循环的八特征方案。"""
    returns = [
        ((pl.col("close") / pl.col("close").shift(h).over("symbol")) - 1).alias(f"ret_{h}d")
        for h in (1, 5, 21)
    ]
    volatility = [
        pl.col("ret_1d").rolling_std(window_size=h).over("symbol").alias(f"vol_{h}d")
        for h in (5, 21)
    ]
    distance = (
        (pl.col("close") / pl.col("close").rolling_mean(window_size=21).over("symbol")) - 1
    ).alias("dist_ma_21d")
    return (
        panel.sort(["symbol", "timestamp"])
        .with_columns(returns)
        .with_columns(volatility + [daily_rsi_expression(), distance])
        .with_columns(
            (pl.col("vol_5d") / pl.col("vol_21d").clip(lower_bound=1e-8)).alias("vol_ratio")
        )
    )


# %%
panel = compute_features_daily(prices)
print(f"Features computed: {panel.shape}")

# %% [markdown]
# <a id="join-forward-return-labels"></a>
#
# ### 连接前向收益标签
#
# 将八特征面板与 fx_pairs 案例研究中的 1 日前向收益标签 parquet 文件配对，构成监督训练面板。

# %%
labels_path = CASE_STUDIES_DIR / "fx_pairs" / "labels" / "fwd_ret_1d.parquet"
labels = pl.read_parquet(labels_path)
print(f"Labels loaded: {labels.shape}, cols: {labels.columns}")

labels = labels.with_columns(pl.col("timestamp").cast(pl.Date))
train_panel = panel.with_columns(
    pl.col("timestamp").shift(-1).over("symbol").alias("_label_end")
).join(
    labels.select(["symbol", "timestamp", "fwd_ret_1d"]),
    on=["symbol", "timestamp"],
    how="inner",
)
print(f"After label join: {train_panel.shape}")

# %% [markdown]
# <a id="3-train-and-persist"></a>
#
# ## 3. 训练并持久化
#
# 基于八特征方案训练的 Ridge 回归模型会生成每个货币对的日频预期收益预测。

# %%
TRAIN_CUTOFF_EXCLUSIVE = datetime.fromisoformat(TRAIN_END_DATE).date() + timedelta(days=1)
train_full = train_panel.filter(pl.col("_label_end") < TRAIN_CUTOFF_EXCLUSIVE).drop_nulls(
    subset=FEATURE_COLS + ["fwd_ret_1d"]
)
print(
    f"\nTraining rows with 1D label endpoints before "
    f"{TRAIN_CUTOFF_EXCLUSIVE}: {train_full.shape[0]:,}"
)

X_train = train_full.select(FEATURE_COLS).to_numpy()
y_train = train_full["fwd_ret_1d"].to_numpy()

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

model = Ridge(alpha=RIDGE_ALPHA).fit(X_train_scaled, y_train)
print(f"Ridge fit: alpha={RIDGE_ALPHA}, n={len(y_train):,}")

# %% [markdown]
# 将模型、缩放器、特征方案和训练元数据持久化到独立输出目录。将特征方案与二进制产物放在一起，可使推断路径在评分前验证输入。

# %%
model_path = ARTIFACTS_DIR / "model.pkl"
scaler_path = ARTIFACTS_DIR / "scaler.pkl"
features_path = ARTIFACTS_DIR / "feature_columns.json"
metadata_path = ARTIFACTS_DIR / "training_metadata.json"

with open(model_path, "wb") as f:
    pickle.dump(model, f)
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)
metadata = {
    "case_study": "fx_pairs",
    "label": "fwd_ret_1d",
    "task": "regression",
    "train_end_date": TRAIN_END_DATE,
    "train_rows": int(train_full.shape[0]),
    "num_features": len(FEATURE_COLS),
    "ridge_alpha": RIDGE_ALPHA,
    "trained_at_utc": datetime.now(UTC).isoformat(),
    "training_data_source": "load_fx_pairs (canonical FX panel)",
    "inference_data_source": "IB reqHistoricalDataAsync (IDEALPRO daily MIDPOINT)",
}
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Persisted artefacts to {display_path(ARTIFACTS_DIR)}")

# %% [markdown]
# <a id="4-live-cross-section-from-ib"></a>
#
# ## 4. 从 IB 获取实时横截面
#
# 通过 IB 的 `reqHistoricalDataAsync` 获取每个货币对最新的日频 K 线，将其拼接为面板，计算八项特征，并提取每个标的最新的有效特征行。

# %%
print("\n" + "=" * 70)
print("STEP 4: LIVE CROSS-SECTION FROM IB")
print("=" * 70)
IB_BAR_AUDIT: list[dict] = []


# %% [markdown]
# 解析前会对 IB 原始 K 线计算哈希并计数，以便复现实时记录边界。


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
# 每个货币对解析器都会保留标的身份信息，并将一根 IB 原始 K 线转换为一条规范行。


# %%
async def fetch_one_pair(sym, contract):
    bars = await broker.ib.reqHistoricalDataAsync(
        contract,
        endDateTime="",
        durationStr=IB_HISTORICAL_DURATION,
        barSizeSetting="1 day",
        whatToShow="MIDPOINT",
        # 外汇不像股票那样按常规交易时段（RTH）过滤；对外汇设置 IB 的 useRTH=True 会将数据限制在经纪商定义的交易时间窗口内（跳过
        # 周末间隔和任何维护暂停）。
        useRTH=True,
        formatDate=1,
        # timeout=0 会禁用 ib_async 内部的 asyncio.wait_for；在 Python 3.14 中配合 nest_asyncio 时，该函数会抛出
        # "Timeout should be used inside a task"。IB 仍会使用自己的网络超时。
        timeout=0,
    )
    audit = audit_ib_bars(sym, bars)
    if not bars:
        audit["parsed_rows"] = 0
        IB_BAR_AUDIT.append(audit)
        return pl.DataFrame()
    rows = [
        {
            "symbol": sym,
            "timestamp": (b.date.date() if hasattr(b.date, "date") else b.date),
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume or 0),
        }
        for b in bars
    ]
    audit["parsed_rows"] = len(rows)
    IB_BAR_AUDIT.append(audit)
    return pl.DataFrame(rows)


# %% [markdown]
# 通过 `asyncio.gather` 并行获取案例研究范围内各标的的数据，并收集每个货币对的获取错误，以便在运行记录中呈现。


# %%
async def fetch_all_pairs():
    """并行获取整个案例研究标的范围的日频 K 线。"""
    syms_with_contracts = [
        (sym, qualified_contracts[sym]) for sym in CASE_STUDY_UNIVERSE if sym in qualified_contracts
    ]
    missing_now = [sym for sym in CASE_STUDY_UNIVERSE if sym not in qualified_contracts]

    async def safe_fetch(sym, contract):
        try:
            df = await fetch_one_pair(sym, contract)
            return sym, df, None
        except Exception as exc:
            return sym, None, repr(exc)[:160]

    fetched = await asyncio.gather(*[safe_fetch(s, c) for s, c in syms_with_contracts])
    out_frames = []
    errors = [(sym, "no qualified contract") for sym in missing_now]
    for sym, df, err in fetched:
        if err is not None:
            errors.append((sym, err))
        elif df is None or len(df) == 0:
            errors.append((sym, "empty bars"))
        else:
            out_frames.append(df)
    if not out_frames:
        return pl.DataFrame(), errors
    return pl.concat(out_frames).sort(["symbol", "timestamp"]), errors


# %%
live_prices, fetch_errors = run_demo(fetch_all_pairs())

if fetch_errors:
    print(f"Fetch errors: {len(fetch_errors)} of {len(CASE_STUDY_UNIVERSE)} pairs")
    for sym, e in fetch_errors[:8]:
        print(f"  {sym}: {e}")

if len(live_prices) == 0:
    raise RuntimeError(
        "IB returned no bars for any pair, so the cross-section cannot be built. "
        f"Check TWS market-data permissions. First 3 errors: {fetch_errors[:3]}"
    )


# %% [markdown]
# 必须先确认解析器的数据守恒，再剔除可能尚未完成的当日日线。


# %%
ib_audit_frame = pl.DataFrame(IB_BAR_AUDIT)
if len(ib_audit_frame) == 0:
    raise RuntimeError("No IB bar payload reached the parser audit")
assert (ib_audit_frame["raw_rows"] == ib_audit_frame["parsed_rows"]).all()
assert ib_audit_frame["duplicate_dates"].sum() == 0


# %% [markdown]
# 标记为今天日期的日线可能尚在形成，因此只保留当前 UTC 日期之前的交易时段数据。这样可以设置保守的决策边界，并保证无论何时重跑，边界都相同。

# %%
live_prices = live_prices.filter(pl.col("timestamp") < datetime.now(UTC).date())
if len(live_prices) == 0:
    raise RuntimeError("IB returned no completed daily bars before the current UTC date")

completed_counts = live_prices.group_by("symbol").len().rename({"len": "completed_rows"})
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

n_pairs = live_prices["symbol"].n_unique()
print(f"Live bars: {live_prices.shape} across {n_pairs} pairs")

# %% [markdown]
# 在实时面板上计算八项特征，并提取每个标的最新的有效特征行；该行就是推断输入。

# %%
live_panel = compute_features_daily(live_prices)
latest_features = (
    live_panel.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in FEATURE_COLS]))
    .group_by("symbol")
    .agg(pl.all().last())
    .sort("symbol")
)
print(f"Latest valid feature rows: {latest_features.shape[0]} of {len(CASE_STUDY_UNIVERSE)} pairs")

# %% [markdown]
# <a id="5-predict-and-rank"></a>
#
# ## 5. 预测并排序
#
# 为最新横截面评分，按预测收益排序，并选择排名前 K 的货币对做多。本演示中的策略只做多排名靠前的货币对；生产版本还会做空排名靠后的 K 个标的（IB Forex 支持做空），但本演示仅保留做多组合，以突出部署机制这一学习目标。
#
# 正预测收益筛选发生在选取 Top-K 之前。在持续的风险规避型横截面中，所有预测值都可能为负；如果不先筛选就直接选取 Top-K，组合中的持仓都将是模型预计会亏损的标的。

# %%
print("\n" + "=" * 70)
print("STEP 5: PREDICT AND RANK")
print("=" * 70)

X_live = latest_features.select(FEATURE_COLS).to_numpy()
X_live_scaled = scaler.transform(X_live)
y_pred = model.predict(X_live_scaled)

predictions = (
    latest_features.select(["symbol", "timestamp", "close"])
    .with_columns(pl.Series("pred_ret_1d", y_pred))
    .sort("pred_ret_1d", descending=True)
)

top_k = predictions.filter(pl.col("pred_ret_1d") > 0).head(TOP_K)
print(f"\nTop-{TOP_K} predicted-return pairs (long basket):")
print(top_k)
print("\nFull cross-section:")
print(predictions)

# %% [markdown]
# 排序后的预测图清楚显示了决策边界。高于零的柱形可以进入做多组合；预测为负的标的保持空仓。

# %%
plot_predictions = predictions.sort("pred_ret_1d")
colors = [
    COLORS["positive"] if value > 0 else COLORS["neutral"]
    for value in plot_predictions["pred_ret_1d"].to_list()
]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(
    plot_predictions["symbol"].to_list(),
    plot_predictions["pred_ret_1d"].to_list(),
    color=colors,
)
ax.axvline(0, linestyle="--", color=COLORS["neutral"], linewidth=1)
ax.set(xlabel="Predicted 1-day return (decimal)", ylabel="FX pair")
add_message_title(
    ax,
    "Only positive FX forecasts qualify for the long basket",
    subtitle="Completed IB daily bars; green identifies eligible long positions",
)
show_with_alt(
    fig,
    "Horizontal bar chart of the predicted one-day return for each FX pair in the live "
    "cross-section, sorted by forecast, with a dashed line at zero. Colour marks the sign: "
    "bars to the right of zero are the pairs eligible for the long basket, and the basket "
    "is taken from that side.",
)

# %% [markdown]
# <a id="6-plan-ib-paper-orders"></a>
#
# ## 6. 规划 IB 模拟订单
#
# 基于已确认资格的 Forex 合约构建做多组合。发布运行只记录 dry-run 意图；明确选择启用后才会提交 IB 模拟市价订单。数量固定为 `BASE_QTY_PER_LEG` 个基准货币单位，并按 1,000 单位取整。若采用 USD 名义金额构建组合，就需要显式进行每个货币对的交叉汇率换算（EUR/USD 的报价货币是 USD，而 EUR/JPY 的报价货币是 JPY）；本演示使用固定基准货币数量，避免这些额外换算。

# %%
print("\n" + "=" * 70)
print("STEP 6: PAPER EXECUTION (IB)")
print("=" * 70)


def round_to_step(qty: float, step: float = 1000.0) -> float:
    return float(int(qty // step) * step)


# %% [markdown]
# Top-K 中的每一行都会以固定的基准货币数量传入 `IBBroker.submit_order_async`。记录会包含已解析的 IB 标的代码、参考价格、提交状态和任何错误，因此运行 JSON 本身就包含完整说明。


# %%
async def submit_fx_intent(row: dict) -> dict:
    """规划或提交一项外汇做多意图，并返回审计记录。"""
    symbol = row["symbol"]
    ib_symbol = IB_SYMBOL[symbol]
    record = {
        "symbol": symbol,
        "ib_symbol": ib_symbol,
        "pred_ret_1d": row["pred_ret_1d"],
        "ref_price": row["close"],
    }
    qty = round_to_step(BASE_QTY_PER_LEG, step=1000.0)
    if qty <= 0:
        return record | {"status": "qty_too_small"}
    if not SUBMIT_PAPER_ORDERS:
        return record | {"status": "dry_run", "qty": qty}
    try:
        order = await broker.submit_order_async(
            asset=ib_symbol,
            quantity=qty,
            side=OrderSide.BUY,
        )
        order_id = getattr(order, "id", None)
        return record | {
            "status": "submitted",
            "qty": qty,
            "order_id": order_id if order_id is not None else str(order),
        }
    except Exception as exc:
        logger.warning("IB submit failed for %s (%s): %s", symbol, ib_symbol, exc)
        return record | {"status": "submit_failed", "error": repr(exc)[:200]}


# %% [markdown]
# 无论是 dry-run 还是经授权的模拟执行，组合驱动器都会保留确定性的标的顺序。


# %%
async def submit_basket(intents: list[dict]) -> list[dict]:
    """按排名顺序处理选出的外汇交易意图。"""
    return [await submit_fx_intent(row) for row in intents]


# %%
exec_results = run_demo(submit_basket(top_k.to_dicts()))
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] == "dry_run" for record in exec_results)

status_counts = {}
for r in exec_results:
    status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

print("\nExecution summary:")
for status, n in sorted(status_counts.items()):
    print(f"  {status:<22} {n}")

print("\nPer-symbol detail:")
for r in exec_results:
    extras = []
    if "qty" in r:
        extras.append(f"qty={r['qty']:.0f}")
    if "order_id" in r:
        extras.append(f"order={str(r['order_id'])[:24]}")
    if "error" in r:
        extras.append(r["error"][:60])
    extra = " ".join(extras)
    print(f"  {r['symbol']:<8} pred={r['pred_ret_1d']:+.5f} → {r['status']:<16} {extra}")

# %% [markdown]
# <a id="7-persist-run-json"></a>
#
# ## 7. 持久化运行记录 JSON
#
# 每个循环都会生成一条审计记录。记录存储在配置的独立输出目录中，因此实时运行记录可以不断累积，而不会污染工作树。

# %%
print("\n" + "=" * 70)
print("STEP 7: PERSIST RUN")
print("=" * 70)

run_ts = datetime.now(UTC)
run = {
    "run_ts_utc": run_ts.isoformat(),
    "case_study": "fx_pairs",
    "model_metadata": metadata,
    "ib_session": {
        "host": IB_HOST,
        "port": IB_PORT,
        "client_id": IB_CLIENT_ID,
        "qualified_contracts": list(qualified_contracts.keys()),
        "missing_contracts": missing_contracts,
        "fetch_errors": [{"symbol": s, "error": e} for s, e in fetch_errors],
        "bar_parser_audit": ib_audit_frame.to_dicts(),
    },
    "predictions": predictions.to_dicts(),
    "top_k_basket": top_k.to_dicts(),
    "execution": exec_results,
    "summary": {
        "n_pairs_predicted": len(predictions),
        "top_k": TOP_K,
        "status_counts": status_counts,
    },
}
run_path = RUNS_DIR / f"{run_ts.strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run, f, indent=2, default=str)
print(f"Run persisted: {display_path(run_path)}")


# %% [markdown]
# 正常断开连接，避免 Notebook 留下仍在运行的 IB 会话。


# %%
async def close_ib():
    try:
        await broker.disconnect()
    except Exception as exc:
        logger.warning("IB disconnect: %s", exc)


run_demo(close_ib())
print("Disconnected from IB.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **一个交易场所即可为外汇提供实时数据和执行。** 与 NB09 中加密货币数据由 OKX 提供、执行由 Alpaca 负责不同，针对外汇货币对范围，IB 可作为两个平面的单一实时接口，因此部署循环也相应简化。
# 2. **合约资格确认是独立的部署步骤。** Forex 合约（IDEALPRO，6 字符的 localSymbol）与案例研究中的标的代码（`AUD_JPY`）不是同一个对象；获取数据或提交订单之前，必须先通过 IB 解析该合约。将确认资格后的合约缓存在经纪商对象中，是让这一解析过程明确且可复用的最轻量机制。
# 3. **部署产物不是研究产物。** 第 12 章 fx_pairs 案例研究在 `case_studies/fx_pairs/03_financial_features` 中构建的金融特征矩阵上拟合模型；该矩阵远比部署循环能够从经纪商 feed 重新计算的范围宽。本循环直接从原始 OHLCV 内联计算八项特征，使用的是其中的一个子集。数据相同、标签相同，但特征范围和代码路径不同。
# 4. **IDEALPRO 的最小交易量和基准货币语义确实存在。** 数量会按每步 1,000 个基准货币单位取整。Notebook 为每条交易腿使用固定的基准货币数量，而非 USD 名义金额，因为 Forex 货币对的语义（`Forex('EURUSD')` 以 USD 报价，而 `Forex('EURJPY')` 以 JPY 报价）意味着若不额外换算交叉汇率，统一的“USD 名义金额”目标并不明确。
# 5. **订单提交必须明确选择启用。** 发布运行将 `SUBMIT_PAPER_ORDERS=False`，记录 dry-run 组合，并且不会通过经纪商修改模拟账户。
#
# **下一步**：参见 `08_pipeline_verification.ipynb`，了解如何系统测试各流水线阶段的一致性；参见 `10_safety_risk_demo.ipynb`，了解生产部署中用于保护本循环的 SafeBroker 控制措施。
