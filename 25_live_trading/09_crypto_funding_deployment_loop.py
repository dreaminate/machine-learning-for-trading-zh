# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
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
# <a id="crypto-funding-deployment-loop"></a>
#
# # 加密货币资金费率部署循环
#
# **书中位置**：第 25 章第 25.6 节（通过流水线验证确保技术一致性）
#
# **依赖**：可选依赖组 `live`（`uv sync --extra live`），其中提供数据平面所需的 `python-okx`，以及执行平面所需的
# `alpaca-py`。
#
# 本 Notebook 演示本章的加密货币部署循环。*第 12 章*的资金费率案例研究使用源自 Binance 的永续合约进行训练；本 Notebook
# 则在两个不同交易场所重现该策略的部署流程：OKX 提供实时数据平面（当前可用的 19 个永续合约研究标的子集中，包含 OHLCV
# K 线和 8 小时资金费率），Alpaca 模拟交易则为 Alpaca 上以 USD 计价的现货加密货币标的子集提供执行平面。整个循环分为六步：
#
# 1. **连接** OKX 公共 API（数据）和 Alpaca 模拟账户（执行）。
# 2. **训练** LightGBM 三分类方向模型，使用历史 Binance 衍生的 8 小时面板；特征方案与实时流水线计算的 13 个特征相同。
# 3. **持久化**部署产物，并将其与案例研究的研究注册表分开保存。
# 4. **预测**最新横截面：获取 OKX 实时 K 线和资金费率、计算特征，并为当前所有可用永续合约评分。
# 5. **交易**通过 Alpaca 加密货币模拟交易执行得到的组合，覆盖 Alpaca 上架的 11 个 USD 计价现货交易对；其余永续合约则记录为仅产生信号。
# 6. **持久化**本次运行，保存为用于监控和审计的 JSON 记录。
#
# **交易场所分工**（Binance 研究 → OKX 实时数据 → Alpaca 执行）以及 USD 计价现货交易对中缺少 8 个标的的覆盖缺口，其理由见 §25.3 和 §25.6。
#
# **重要说明。** 本 Notebook 是一次部署工程演练，不构成投资建议。使用真实账户凭据进行 Alpaca 模拟交易会调用真实经纪商会话，但不会投入资金。本 Notebook
# 旨在讲解部署循环的操作机制，不建议使用真实资金交易这一策略。
#
# **交叉引用**
# - 第 12 章：资金费率案例研究（模型训练和注册表）
# - 第 7 章：三重障碍法和方向标签
# - 第 25.3 节：接入 Alpaca
# - 第 25.6 节：通过流水线验证确保技术一致性
# - 第 26 章：重复模型服务与监控
#
# **学习目标**
# - 不使用模拟组件，实际运行资金费率策略的重新训练和部署循环。
# - 区分数据平面交易场所（OKX）和执行平面交易场所（Alpaca 模拟交易），并分别分析二者。
# - 展示研究标的范围与实时执行能力不匹配所带来的覆盖成本。
#
# **前置条件**
# - 可以访问 OKX 公共 API（获取 OHLCV 和资金费率端点无需密钥）。
# - 只有经操作者授权、将 `SUBMIT_PAPER_ORDERS=True` 的运行才需要 Alpaca 模拟账户凭据；发布运行采用 dry-run。
# - `ML4T_DATA_PATH/crypto_perps` 下的历史 8 小时永续合约数据，以及 `ML4T_DATA_PATH/crypto_premium` 下的溢价指数数据。
# - 方向标签 parquet 文件：`case_studies/crypto_perps_funding/labels/fwd_dir_8h_3c.parquet`。

# %%
"""加密货币资金费率部署循环：刷新、重新拟合、预测、模拟交易并持久化。"""

import hashlib
import json
import logging
import os
import pickle
import sys
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"\s*Use of plotly\.io\.kaleido\.scope\..*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"\s*websockets\.legacy is deprecated.*",
)

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from async_utils import run_async
from sklearn.preprocessing import StandardScaler

from data import load_crypto_perps, load_crypto_premium
from utils.paths import display_path, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("crypto_funding_deployment")
logging.getLogger("ml4t").setLevel(logging.WARNING)

# %% tags=["parameters"]
TRAIN_END_DATE = "2024-12-31"  # 历史训练截止时间
NUM_BOOST_ROUND = 200
LEARNING_RATE = 0.05
NUM_LEAVES = 31
NUM_THREADS = 4
SEED = 42
TRAIN_DEVICE = "cpu"  # 在 CPU 上确定性训练；读者可逐位重现该产物
PROB_LONG_THRESHOLD = (
    0.30  # P(up) 只要有非微小的概率质量即可；演示阈值较宽松（生产环境：≥0.45）
)
PROB_SHORT_THRESHOLD = (
    0.30  # P(down) 只要有非微小的概率质量即可；演示阈值较宽松（生产环境：≥0.45）
)
NOTIONAL_PER_LEG_USD = 100.0  # 每个标的的模拟交易名义金额
SUBMIT_PAPER_ORDERS = False  # 仅在明确选择启用后执行；发布运行采用 dry-run
MIN_OKX_LIVE_COVERAGE = 0.75
MAX_FUNDING_AGE_HOURS = 8.0  # 资金费率每 8 小时结算一次；最多允许错过一次结算

# %% [markdown]
# <a id="1-setup-and-venue-connections"></a>
#
# ## 1. 设置与交易场所连接
#
# 两个交易场所各司其职。若任一场所无法访问，Notebook 会明确报错，而不会静默降级。部署循环若隐藏故障模式，就会传递错误的经验。

# %%
CHAPTER_DIR = get_chapter_dir(25)
CASE_STUDIES_ROOT = Path(os.environ.get("CASE_STUDIES_DIR", CHAPTER_DIR.parent / "case_studies"))
ARTIFACTS_DIR = get_output_dir(25, "crypto_funding_deployment")
RUNS_DIR = ARTIFACTS_DIR / "runs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# 请求部署的标的范围固定为研究案例使用的 19 个永续合约。实时交易场所可能下架某个合约，因此循环会记录可用子集并执行门槛检查，而不会静默更改研究标的范围。


# %%
CASE_STUDY_UNIVERSE = [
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

# 案例研究中的永续合约代码到 OKX 产品 ID 的映射
OKX_INSTRUMENT = {sym: f"{sym[:-4]}-USDT-SWAP" for sym in CASE_STUDY_UNIVERSE}


# %% [markdown]
# 本演示明确列出 11 个交易对的映射，用于模拟执行演练。


# %% [markdown]
# 这里直接写出映射，而不是查询交易场所；这一选择的两个方面都很重要。使用 USD 交易对而不是 USDT 交易对，是因为模拟账户以 USD 入金，报价币种不匹配就意味着交易的是另一种工具。使用固定列表而不是实时查询交易目录，是因为交易场所的上架列表会变化；若 Notebook 静默跟踪这些变化，每次运行都会得到不同的标的范围，而且没有任何记录说明当时使用了哪一组标的。
#
# 代价是列表会过时；在这里接受这个代价是合理的：映射过时会因交易场所不再上架某个标的而显式失败，静默更新则会在读者不知情时改变策略。

# %%
ALPACA_USD_PAIR = {
    "AAVEUSDT": "AAVE/USD",
    "ADAUSDT": "ADA/USD",
    "AVAXUSDT": "AVAX/USD",
    "BTCUSDT": "BTC/USD",
    "DOGEUSDT": "DOGE/USD",
    "DOTUSDT": "DOT/USD",
    "ETHUSDT": "ETH/USD",
    "LINKUSDT": "LINK/USD",
    "SOLUSDT": "SOL/USD",
    "UNIUSDT": "UNI/USD",
    "XRPUSDT": "XRP/USD",
}


# %% [markdown]
# 序列化后的特征顺序同时也是模型的输入契约。


# %%
FEATURE_COLS = [
    "premium_zscore",
    "premium_change_1bar",
    "premium_change_3bar",
    "ret_1bar",
    "ret_3bar",
    "ret_21bar",
    "vol_3bar",
    "vol_21bar",
    "vol_ratio_3bar",
    "rsi_14",
    "dist_vwap_3bar",
    "premium_level",
    "funding_zscore_21bar",
]


# %% [markdown]
# 启动横幅会显示研究、数据、执行、产物和状态变更的边界。


# %%
print("=" * 70)
print("CRYPTO FUNDING DEPLOYMENT LOOP")
print("=" * 70)
print(f"Strategy universe: {len(CASE_STUDY_UNIVERSE)} perps (Binance-style USDT-quoted)")
print(
    f"  Data plane:      OKX public API "
    f"(requesting {len(CASE_STUDY_UNIVERSE)} *-USDT-SWAP instruments)"
)
print(
    f"  Execution plane: Alpaca paper crypto on USD pairs "
    f"({len(ALPACA_USD_PAIR)}/{len(CASE_STUDY_UNIVERSE)} symbols)"
)
unmatched = sorted(set(CASE_STUDY_UNIVERSE) - set(ALPACA_USD_PAIR))
print(f"  Signal-only:     {len(unmatched)} perps with no Alpaca USD listing")
print(f"                   {', '.join(unmatched)}")
print(f"Artifacts dir:     {display_path(ARTIFACTS_DIR)}")
print(f"Order submission:  {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)'}")

set_global_seeds(SEED)

# %% [markdown]
# 案例研究的 19 个永续合约中，有 8 个不在演示所用的固定 Alpaca 映射中。策略研究采用的是按资金费率数据深度选出的标的范围，而执行演练使用更窄的现货范围。这个明确披露的缺口展示了 §25.6 所讨论的研究与部署对齐成本，但不声称此处列出了交易场所当前的全部标的。

# %% [markdown]
# <a id="1a-okx-data-plane"></a>
#
# ### 1a. OKX 数据平面
#
# OKX 是资金费率和 OHLCV K 线的实时数据源。Notebook 使用公共 REST 端点，无需 OKX API 密钥。若缺少 OKX SDK 或 API 无法访问，Notebook 会在此停止，而不会退回历史数据。预测步骤的核心就是使用实时横截面。

# %%
try:
    import okx.MarketData as MarketData
    import okx.PublicData as PublicData
except ImportError as e:
    raise RuntimeError(
        "OKX SDK is required for the data plane. Install with: uv pip install python-okx"
    ) from e

market_api = MarketData.MarketAPI(flag="0")  # 0 = 实时
public_api = PublicData.PublicAPI(flag="0")
OKX_CANDLE_AUDIT: list[dict] = []
OKX_FUNDING_AUDIT: list[dict] = []

# %% [markdown]
# <a id="fetch-1h-ohlcv-bars"></a>
#
# #### 获取 1 小时 OHLCV K 线
#
# OKX 的 v5 API 为 SWAP 产品提供 `1H`、`4H` 和 `1D` K 线，但不提供 `8H`。因此我们先获取小时级 K 线，再在后续步骤中聚合，使实时数据频率与策略按 8 小时资金费率对齐的决策周期一致。


# %%
def audit_okx_candle_payload(inst_id: str, rows: list[list[str]]) -> dict:
    """在解析前汇总一份 OKX 原始 K 线载荷。"""
    well_formed = [row for row in rows if len(row) > 8]
    confirmed = [row for row in well_formed if row[8] == "1"]
    timestamps = [row[0] for row in confirmed]
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    return {
        "instrument": inst_id,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(rows),
        "malformed_rows": len(rows) - len(well_formed),
        "unconfirmed_rows": len(well_formed) - len(confirmed),
        "confirmed_rows": len(confirmed),
        "duplicate_confirmed_timestamps": len(timestamps) - len(set(timestamps)),
    }


# %% [markdown]
# 解析器会先记录原始数据的守恒计数和载荷哈希，再转换已确认的 K 线。


# %%
def fetch_okx_candles_1h(inst_id: str, limit: int = 300) -> pl.DataFrame:
    """获取一个 OKX 永续合约的 1 小时 OHLCV K 线。`limit` 上限为 300。"""
    result = market_api.get_candlesticks(instId=inst_id, bar="1H", limit=str(min(limit, 300)))
    if result.get("code") != "0":
        raise RuntimeError(f"OKX candles error for {inst_id}: {result}")
    rows = result["data"]
    audit = audit_okx_candle_payload(inst_id, rows)
    confirmed_rows = [row for row in rows if len(row) > 8 and row[8] == "1"]
    if not confirmed_rows:
        audit["parsed_rows"] = 0
        OKX_CANDLE_AUDIT.append(audit)
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("ms", "UTC"),
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )
    df = pl.DataFrame(
        {
            "timestamp": [int(r[0]) for r in confirmed_rows],
            "open": [float(r[1]) for r in confirmed_rows],
            "high": [float(r[2]) for r in confirmed_rows],
            "low": [float(r[3]) for r in confirmed_rows],
            "close": [float(r[4]) for r in confirmed_rows],
            "volume": [float(r[5]) for r in confirmed_rows],
        }
    )
    parsed = df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    ).sort("timestamp")
    audit["parsed_rows"] = len(parsed)
    OKX_CANDLE_AUDIT.append(audit)
    return parsed


# %% [markdown]
# <a id="aggregate-1h-bars-to-8h-windows"></a>
#
# #### 将 1 小时 K 线聚合为 8 小时窗口
#
# 窗口标签采用 8 小时区间的*起点*，这与案例研究面板的约定一致：每行时间戳是策略做出决策时对应的资金结算时刻。


# %%
def aggregate_to_8h(bars_1h: pl.DataFrame) -> pl.DataFrame:
    """将 1 小时 OHLCV K 线聚合为与 UTC 00/08/16 对齐的 8 小时窗口。"""
    if len(bars_1h) == 0:
        return bars_1h
    return (
        bars_1h.sort("timestamp")
        .group_by_dynamic("timestamp", every="8h", period="8h", closed="left")
        .agg(
            [
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("_n_hours"),
            ]
        )
        .filter(pl.col("_n_hours") == 8)
        .drop("_n_hours")
    )


# %% [markdown]
# <a id="fetch-funding-rate-history"></a>
#
# #### 获取历史资金费率
#
# OKX 每 8 小时发布一次已实现资金费率。在 §4 构建实时面板时，Notebook 会通过向后 as-of 连接，将最近一笔资金费率关联到每根 8 小时 K 线上。


# %%
def audit_okx_funding_payload(inst_id: str, rows: list[dict]) -> dict:
    """在解析前汇总一份 OKX 原始资金费率载荷。"""
    well_formed = [
        row
        for row in rows
        if row.get("fundingTime") is not None and row.get("fundingRate") is not None
    ]
    timestamps = [row["fundingTime"] for row in well_formed]
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    return {
        "instrument": inst_id,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(rows),
        "malformed_rows": len(rows) - len(well_formed),
        "parsed_rows": len(well_formed),
        "duplicate_timestamps": len(timestamps) - len(set(timestamps)),
    }


# %% [markdown]
# 资金费率解析器与 K 线解析器采用相同的原始载荷身份识别和守恒边界。


# %%
def fetch_okx_funding_history(inst_id: str, limit: int = 100) -> pl.DataFrame:
    """获取单个 OKX 永续合约的已实现资金费率历史。"""
    result = public_api.funding_rate_history(instId=inst_id, limit=str(limit))
    if result.get("code") != "0":
        raise RuntimeError(f"OKX funding history error for {inst_id}: {result}")
    rows = result["data"]
    audit = audit_okx_funding_payload(inst_id, rows)
    OKX_FUNDING_AUDIT.append(audit)
    parsed_rows = [
        row
        for row in rows
        if row.get("fundingTime") is not None and row.get("fundingRate") is not None
    ]
    if not parsed_rows:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("ms", "UTC"),
                "funding_rate": pl.Float64,
            }
        )
    df = pl.DataFrame(
        {
            "timestamp": [int(row["fundingTime"]) for row in parsed_rows],
            "funding_rate": [float(row["fundingRate"]) for row in parsed_rows],
        }
    )
    return df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    ).sort("timestamp")


# %% [markdown]
# 在获取完整横截面之前，先用单个标的进行连通性探测；若失败，就会提前停止。


# %%
# 使用单个标的检查 OKX 连通性
print("\nOKX connectivity check on BTC-USDT-SWAP ...")
test_1h = fetch_okx_candles_1h("BTC-USDT-SWAP", limit=24)
test_8h = aggregate_to_8h(test_1h)
test_funding = fetch_okx_funding_history("BTC-USDT-SWAP", limit=5)
print(f"  1H candles: {len(test_1h)} bars; aggregated to {len(test_8h)} 8H bars")
print(f"  latest 8H close = ${test_8h['close'][-1]:,.2f} at {test_8h['timestamp'][-1]}")
print(
    f"  funding:    {len(test_funding)} entries; latest funding = "
    f"{test_funding['funding_rate'][-1]:.4%}"
)
OKX_CANDLE_AUDIT.clear()
OKX_FUNDING_AUDIT.clear()

# %% [markdown]
# <a id="1b-alpaca-paper-execution-plane"></a>
#
# ### 1b. Alpaca 模拟执行平面
#
# 执行平面采用 Alpaca 加密货币模拟交易。发布模式禁用订单提交，因此不会加载或检查凭据。经操作者授权的提交运行会从环境变量加载凭据；若缺少凭据，就会明确标记为 `no_credentials`。

# %%
if SUBMIT_PAPER_ORDERS:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY") if SUBMIT_PAPER_ORDERS else None
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY") if SUBMIT_PAPER_ORDERS else None
HAS_ALPACA = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)

if HAS_ALPACA and SUBMIT_PAPER_ORDERS:
    from ml4t.backtest import OrderSide
    from ml4t.live.brokers.alpaca import AlpacaBroker

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=True,
    )
    print("\nAlpaca paper credentials detected and explicit submission enabled.")
else:
    broker = None
    reason = "submission disabled" if HAS_ALPACA else "credentials not set"
    print(f"\nAlpaca execution plane will dry-run only ({reason}).")

# %% [markdown]
# <a id="2-build-training-panel"></a>
#
# ## 2. 构建训练面板
#
# 训练面板由历史 Binance 衍生的 8 小时永续合约数据与案例研究的方向标签连接而成。我们按策略的决策频率（每 8 小时一次，与资金结算对齐）计算特征，以便将同一特征流水线直接用于 OKX 实时数据，无需转换频率。

# %%
print("\n" + "=" * 70)
print("STEP 2: BUILD TRAINING PANEL")
print("=" * 70)

prices = (
    load_crypto_perps(frequency="8h")
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
premium = (
    load_crypto_premium(frequency="8h")
    .select(["symbol", "timestamp", "premium_index_close"])
    .rename({"premium_index_close": "premium"})
    .sort(["symbol", "timestamp"])
)
funding_proxy = premium.with_columns((pl.col("premium") / 3.0).alias("funding_rate")).select(
    ["symbol", "timestamp", "funding_rate"]
)
print(f"Loaded prices : {prices.shape}")
print(f"Loaded premium: {premium.shape}")
panel = prices.join(premium, on=["symbol", "timestamp"], how="left").join(
    funding_proxy, on=["symbol", "timestamp"], how="left"
)
print(f"Joined panel  : {panel.shape}")


# %% [markdown]
# <a id="feature-computation"></a>
#
# ### 特征计算
#
# 8 小时频率下的 13 个特征包括溢价形态、收益、波动率、RSI 和与 VWAP 的距离。简短的表达式构造器使训练路径和实时路径保持一致。


# %%
def rolling_zscore_expression(column: str, alias: str, window: int = 21) -> pl.Expr:
    """返回按标的滚动计算的 z-score 表达式。"""
    values = pl.col(column)
    center = values.rolling_mean(window_size=window).over("symbol")
    scale = values.rolling_std(window_size=window).over("symbol").clip(lower_bound=1e-8)
    return ((values - center) / scale).alias(alias)


# %% [markdown]
# RSI 使用平均上涨幅度除以平均总变动幅度，因此结果保持在 0–100 范围内。


# %%
def crypto_rsi_expression(window: int = 14) -> pl.Expr:
    """返回按标的滚动计算的 RSI 表达式。"""
    change = pl.col("close") - pl.col("close").shift(1).over("symbol")
    avg_gain = change.clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    avg_loss = (-change).clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    return (100 * avg_gain / (avg_gain + avg_loss).clip(lower_bound=1e-10)).alias("rsi_14")


# %% [markdown]
# 三根 K 线的 VWAP 使价格距离特征与短期波动率使用相同的 24 小时窗口。


# %%
def vwap_distance_expression(window: int = 3) -> pl.Expr:
    """返回收盘价相对于按标的滚动计算的 VWAP 的比值。"""
    value = (pl.col("close") * pl.col("volume")).rolling_sum(window_size=window).over("symbol")
    volume = pl.col("volume").rolling_sum(window_size=window).over("symbol").clip(lower_bound=1e-8)
    return (pl.col("close") / (value / volume) - 1).alias("dist_vwap_3bar")


# %% [markdown]
# 构造特征时按依赖顺序应用各表达式：先计算收益，再计算波动率。


# %%
def compute_features_8h(panel: pl.DataFrame) -> pl.DataFrame:
    """在 8 小时面板上计算部署方案中的 13 个特征。"""
    shape = [
        rolling_zscore_expression("premium", "premium_zscore"),
        (pl.col("premium") - pl.col("premium").shift(1).over("symbol")).alias(
            "premium_change_1bar"
        ),
        (pl.col("premium") - pl.col("premium").shift(3).over("symbol")).alias(
            "premium_change_3bar"
        ),
        pl.col("premium").alias("premium_level"),
        rolling_zscore_expression("funding_rate", "funding_zscore_21bar"),
    ]
    returns = [
        ((pl.col("close") / pl.col("close").shift(h).over("symbol")) - 1).alias(f"ret_{h}bar")
        for h in (1, 3, 21)
    ]
    volatility = [
        pl.col("ret_1bar").rolling_std(window_size=h).over("symbol").alias(f"vol_{h}bar")
        for h in (3, 21)
    ]
    ratio = (pl.col("vol_3bar") / pl.col("vol_21bar").clip(lower_bound=1e-8)).alias(
        "vol_ratio_3bar"
    )
    return (
        panel.sort(["symbol", "timestamp"])
        .with_columns(shape + returns)
        .with_columns(volatility + [crypto_rsi_expression(), vwap_distance_expression()])
        .with_columns(ratio)
    )


# %%
panel_features = compute_features_8h(panel)
print(f"Features computed: {panel_features.shape}")

# 连接三分类方向标签。以 CHAPTER_DIR.parent 为基准，使 Notebook 无论从哪个 cwd 启动都能解析标签（与
# 02_etfs_deployment_loop 使用的约定一致）。
labels_path = CASE_STUDIES_ROOT / "crypto_perps_funding" / "labels" / "fwd_dir_8h_3c.parquet"
labels = pl.read_parquet(labels_path)
labels_sha256 = hashlib.sha256(labels_path.read_bytes()).hexdigest()
print(f"Labels loaded: {labels.shape}")
print(f"Label SHA-256: {labels_sha256}")

train_panel = panel_features.join(labels, on=["symbol", "timestamp"], how="inner")
print(f"After label join: {train_panel.shape}")

# %% [markdown]
# <a id="3-train-and-persist"></a>
#
# ## 3. 训练并持久化
#
# 使用训练截止时点之前的历史面板训练 LightGBM 三分类器，并针对案例研究中的 `fwd_dir_8h_3c` 标签进行评分（下一根 K 线的方向按三分位划分为 {down, flat, up}，再重新标记为 {0, 1, 2}）。模型足够小，每个部署循环都能在几秒内重新拟合。

# %%
TRAIN_CUTOFF_EXCLUSIVE = datetime.fromisoformat(TRAIN_END_DATE).replace(tzinfo=UTC) + timedelta(
    days=1
)
train_full = train_panel.filter(
    pl.col("timestamp") + pl.duration(hours=8) < TRAIN_CUTOFF_EXCLUSIVE
).drop_nulls(subset=FEATURE_COLS + ["fwd_dir_8h_3c"])
print(
    f"\nTraining rows with 8H label endpoints before "
    f"{TRAIN_CUTOFF_EXCLUSIVE.date()}: {train_full.shape[0]:,}"
)

X_train = train_full.select(FEATURE_COLS).to_numpy()
y_train = (train_full["fwd_dir_8h_3c"].to_numpy() + 1).astype(int)  # 将 {-1,0,1} 重新映射为 {0,1,2}

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)


# %% [markdown]
# LightGBM 在 CPU 上使用固定随机种子训练；特征缩放器只在训练行上拟合，因此验证行和实时行都不会参与其均值和尺度的计算。


# %%
train_dataset = lgb.Dataset(X_train_scaled, label=y_train)
model = lgb.train(
    {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": LEARNING_RATE,
        "num_leaves": NUM_LEAVES,
        "verbose": -1,
        "device_type": TRAIN_DEVICE,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": NUM_THREADS,
        "max_bin": 63,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "data_random_seed": SEED,
    },
    train_dataset,
    num_boost_round=NUM_BOOST_ROUND,
)
print(f"Model trained: {NUM_BOOST_ROUND} rounds, {NUM_LEAVES} leaves")


# %% [markdown]
# `deterministic` 和 `force_col_wise` 会固定 LightGBM 构造直方图的顺序，因此在相同的锁定环境中，输入相同的重跑会生成相同的 booster。不同平台或不同编译方式的 LightGBM 仍可能产生差异；CUDA 版本自身的不同运行之间也可能不同。因此，跨环境验证应比较预测结果，而不是比较哈希。

# %% [markdown]
# 模型、缩放器和特征顺序共同构成一份部署产物契约。


# %%
model_path = ARTIFACTS_DIR / "model.txt"
scaler_path = ARTIFACTS_DIR / "scaler.pkl"
features_path = ARTIFACTS_DIR / "feature_columns.json"
metadata_path = ARTIFACTS_DIR / "training_metadata.json"

model.save_model(str(model_path))
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)


# %% [markdown]
# 元数据会记录精确的时间边界、设备、随机种子，以及从研究数据源切换到实时数据源这一变化。


# %%
metadata = {
    "case_study": "crypto_perps_funding",
    "label": "fwd_dir_8h_3c",
    "class_labels": [-1, 0, 1],
    "class_remap": {"-1": 0, "0": 1, "1": 2},
    "train_end_date": TRAIN_END_DATE,
    "train_rows": int(train_full.shape[0]),
    "num_features": len(FEATURE_COLS),
    "num_boost_round": NUM_BOOST_ROUND,
    "learning_rate": LEARNING_RATE,
    "num_leaves": NUM_LEAVES,
    "num_threads": NUM_THREADS,
    "seed": SEED,
    "train_device": TRAIN_DEVICE,
    "labels_sha256": labels_sha256,
    "trained_at_utc": datetime.now(UTC).isoformat(),
    "training_data_source": "load_crypto_perps + load_crypto_premium (Binance-derived)",
    "inference_data_source": "OKX public API (USDT-SWAP perpetuals)",
}
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Persisted artefacts to {display_path(ARTIFACTS_DIR)}")

# %% [markdown]
# 部署产物与案例研究中的研究产物是*分别拟合*的。二者使用相同数据和标签，但特征子集不同（部署流水线能计算的 13 个特征），代码路径也不同（本 Notebook 的 `compute_features_8h`，而非 `case_studies/crypto_perps_funding/03_financial_features.py`）。沿用超参数选择，但不沿用训练权重。这种分离才是合适的架构：研究产物存放在注册表中，部署产物存放在 `25_live_trading/output/crypto_funding_deployment/` 下。

# %% [markdown]
# <a id="4-live-cross-section-from-okx"></a>
#
# ## 4. 从 OKX 获取实时横截面
#
# 从 OKX 获取请求研究范围内最新的 8 小时 K 线和资金费率，记录不可用的标的，将可用子集合并为面板，并计算相同的 13 特征方案。最长的滚动窗口需要 21 根完整的 8 小时 K 线。获取 250 根小时 K 线可提供约 31 组完整数据，另加一组不完整数据作为缓冲。

# %%
print(f"\n{'=' * 70}\nSTEP 4: LIVE CROSS-SECTION FROM OKX\n{'=' * 70}")

live_frames = []
live_funding_frames = []
fetch_errors = []
available_symbols = []
for sym, inst_id in OKX_INSTRUMENT.items():
    try:
        bars_1h = fetch_okx_candles_1h(inst_id, limit=250)
        bars_8h = aggregate_to_8h(bars_1h)
        OKX_CANDLE_AUDIT[-1].update(
            eight_hour_rows=len(bars_8h),
            confirmed_rows_dropped_in_incomplete_groups=len(bars_1h) - 8 * len(bars_8h),
        )
        funding = fetch_okx_funding_history(inst_id, limit=50)
        if len(bars_8h) == 0 or len(funding) == 0:
            raise RuntimeError(
                f"Incomplete OKX data for {inst_id}: "
                f"{len(bars_8h)} aggregated bars and {len(funding)} funding rows"
            )
        live_frames.append(bars_8h.with_columns(pl.lit(sym).alias("symbol")))
        live_funding_frames.append(funding.with_columns(pl.lit(sym).alias("symbol")))
        available_symbols.append(sym)
    except Exception as e:
        OKX_CANDLE_AUDIT[:] = [row for row in OKX_CANDLE_AUDIT if row["instrument"] != inst_id]
        OKX_FUNDING_AUDIT[:] = [row for row in OKX_FUNDING_AUDIT if row["instrument"] != inst_id]
        fetch_errors.append((sym, repr(e)))
        logger.info("OKX venue coverage skip for %s: %s", sym, e)

coverage = len(available_symbols) / len(CASE_STUDY_UNIVERSE)
print(
    f"OKX venue coverage: {len(available_symbols)} of "
    f"{len(CASE_STUDY_UNIVERSE)} requested perps ({coverage:.1%})"
)
if fetch_errors:
    print("Unavailable at OKX: " + ", ".join(sym for sym, _ in fetch_errors))
if coverage < MIN_OKX_LIVE_COVERAGE:
    raise RuntimeError(
        f"OKX venue coverage {coverage:.1%} is below the "
        f"{MIN_OKX_LIVE_COVERAGE:.0%} deployment floor"
    )


# %% [markdown]
# 在接受实时面板之前，原始、已确认、已解析和已聚合的数据计数必须相互核对一致。


# %%
audit_frame = pl.DataFrame(OKX_CANDLE_AUDIT)
if len(audit_frame) == 0:
    raise RuntimeError("No OKX candle payload reached the parser audit")
audit_frame = audit_frame.with_columns(
    conserved=(
        pl.col("raw_rows")
        == pl.col("malformed_rows") + pl.col("unconfirmed_rows") + pl.col("confirmed_rows")
    ),
    parsed_matches_confirmed=pl.col("parsed_rows") == pl.col("confirmed_rows"),
    aggregation_conserved=(
        pl.col("parsed_rows")
        == 8 * pl.col("eight_hour_rows") + pl.col("confirmed_rows_dropped_in_incomplete_groups")
    ),
)
assert audit_frame["conserved"].all()
assert audit_frame["parsed_matches_confirmed"].all()
assert audit_frame["aggregation_conserved"].all()
assert audit_frame["duplicate_confirmed_timestamps"].sum() == 0
assert len(audit_frame) == len(available_symbols)
assert set(audit_frame["instrument"]) == {OKX_INSTRUMENT[sym] for sym in available_symbols}
print(
    audit_frame.select(
        "instrument",
        "payload_sha256",
        "raw_rows",
        "confirmed_rows",
        "eight_hour_rows",
    )
)

# %% [markdown]
# 资金费率载荷也必须保留每一条原始记录，并确保发布时间戳唯一。

# %%
funding_audit_frame = pl.DataFrame(OKX_FUNDING_AUDIT)
if len(funding_audit_frame) == 0:
    raise RuntimeError("No OKX funding payload reached the parser audit")
funding_audit_frame = funding_audit_frame.with_columns(
    conserved=pl.col("raw_rows") == pl.col("malformed_rows") + pl.col("parsed_rows")
)
assert funding_audit_frame["conserved"].all()
assert funding_audit_frame["duplicate_timestamps"].sum() == 0
assert len(funding_audit_frame) == len(available_symbols)
assert set(funding_audit_frame["instrument"]) == {OKX_INSTRUMENT[sym] for sym in available_symbols}
print(
    funding_audit_frame.select(
        "instrument",
        "payload_sha256",
        "raw_rows",
        "parsed_rows",
    )
)


# %%
if not live_frames:
    raise RuntimeError(
        f"OKX returned no live bars for any of the {len(OKX_INSTRUMENT)} perps. "
        f"Errors: {fetch_errors}"
    )


# %% [markdown]
# 拼接过程会保留按标的划分的获取边界，并在计算特征前报告覆盖情况。


# %%
live_prices = pl.concat(live_frames).sort(["symbol", "timestamp"])
print(f"Live bars: {live_prices.shape} across {live_prices['symbol'].n_unique()} perps")

live_funding = pl.DataFrame()
if live_funding_frames:
    live_funding = pl.concat(live_funding_frames).sort(["symbol", "timestamp"])
    print(f"Live funding: {live_funding.shape} across {live_funding['symbol'].n_unique()} perps")


# %% [markdown]
# 资金每 8 小时结算一次，而 K 线到达得频繁得多，因此必须先对齐两者，才能将其用于特征。连接按标的分别向后进行：每根 K 线匹配自身时间戳之前或恰好同时的最近一笔资金费率，这也是该 K 线收盘时唯一已知的费率。向前连接或最近值连接会把一笔资金费率记录放进其发生时间之前的 K 线中，使生成的特征悄悄包含一小段未来信息。


# %%
if len(live_funding) > 0:
    parts = []
    for sym in live_prices["symbol"].unique().to_list():
        sym_bars = live_prices.filter(pl.col("symbol") == sym).sort("timestamp")
        sym_fund = live_funding.filter(pl.col("symbol") == sym).sort("timestamp")
        if len(sym_fund) == 0:
            sym_bars = sym_bars.with_columns(
                [
                    pl.lit(None, dtype=pl.Float64).alias("funding_rate"),
                    pl.lit(None, dtype=pl.Float64).alias("premium"),
                    pl.lit(None, dtype=pl.Datetime("ms", "UTC")).alias("funding_asof"),
                ]
            )
        else:
            sym_fund_asof = sym_fund.select(["timestamp", "funding_rate"]).with_columns(
                pl.col("timestamp").alias("funding_asof")
            )
            joined = sym_bars.join_asof(sym_fund_asof, on="timestamp", strategy="backward")
            sym_bars = joined.with_columns((pl.col("funding_rate") * 3.0).alias("premium"))
        parts.append(sym_bars)
    live_panel = pl.concat(parts).sort(["symbol", "timestamp"])
else:
    live_panel = live_prices.with_columns(
        [
            pl.lit(None, dtype=pl.Float64).alias("funding_rate"),
            pl.lit(None, dtype=pl.Float64).alias("premium"),
            pl.lit(None, dtype=pl.Datetime("ms", "UTC")).alias("funding_asof"),
        ]
    )


# %% [markdown]
# 每个标的最新的完整数据行是唯一可用于推断的实时观测，但数据完整不代表数据当前。只要数据源保持静默，as-of 连接就会继续向前沿用最后一笔资金费率，因此只要曾经到达过一笔费率，`funding_rate` 及由其计算的 `premium` 就不会再为空：即使某个标的一周前就停止发布资金费率，它仍会生成完整的特征行，空值检查也无法区分它与实时数据。空值计数只能说明序列何时开始，不能说明之后是否持续更新。要回答后一个问题，需检查匹配记录相对于 8 小时结算网格的时间间隔；如果某个标的的费率早于 `MAX_FUNDING_AGE_HOURS` 所允许的范围，就将其从横截面中剔除，而不参与评分。


# %%
live_features = compute_features_8h(live_panel).with_columns(
    ((pl.col("timestamp") - pl.col("funding_asof")).dt.total_minutes() / 60.0).alias(
        "funding_age_hours"
    )
)

# 每个标的最新的有效特征行就是待预测候选行
latest_candidates = (
    live_features.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in FEATURE_COLS]))
    .group_by("symbol")
    .agg(pl.all().last())
    .sort("symbol")
)
print(
    f"Latest valid feature rows: {latest_candidates.shape[0]} of {len(CASE_STUDY_UNIVERSE)} perps"
)
assert set(latest_candidates["symbol"]) == set(available_symbols)

funding_age = latest_candidates["funding_age_hours"]
print(
    f"Funding age at the inference row: median {funding_age.median():.1f}h, "
    f"max {funding_age.max():.1f}h (tolerance {MAX_FUNDING_AGE_HOURS:.0f}h)"
)
is_fresh = pl.col("funding_age_hours").is_not_null() & (
    pl.col("funding_age_hours") <= MAX_FUNDING_AGE_HOURS
)
stale_funding = latest_candidates.filter(~is_fresh).select("symbol", "funding_age_hours")
if len(stale_funding) > 0:
    print("Dropped for stale funding: " + ", ".join(stale_funding["symbol"]))
    print(stale_funding)

latest_features = latest_candidates.filter(is_fresh)
fresh_coverage = len(latest_features) / len(CASE_STUDY_UNIVERSE)
print(
    f"Inference cross-section: {len(latest_features)} of "
    f"{len(CASE_STUDY_UNIVERSE)} requested perps ({fresh_coverage:.1%})"
)
if fresh_coverage < MIN_OKX_LIVE_COVERAGE:
    raise RuntimeError(
        f"Coverage after the funding-freshness gate is {fresh_coverage:.1%}, below the "
        f"{MIN_OKX_LIVE_COVERAGE:.0%} deployment floor"
    )

# %% [markdown]
# <a id="5-predict-direction-probabilities"></a>
#
# ## 5. 预测方向概率
#
# 使用刚训练好的模型为最新横截面评分。每个标的的输出是 `P(down) / P(flat) / P(up)` 概率分布。交易步骤会将 `P(up)` 和 `P(down)` 与设定阈值比较。

# %%
print("\n" + "=" * 70)
print("STEP 5: PREDICT")
print("=" * 70)

if len(latest_features) == 0:
    raise RuntimeError(
        "No valid feature rows for any symbol; cannot predict. Check OKX data fetch."
    )

X_live = latest_features.select(FEATURE_COLS).to_numpy()
X_live_scaled = scaler.transform(X_live)
probs = model.predict(X_live_scaled)  # 形状为 (n, 3) → [P(down), P(flat), P(up)]
assert np.isfinite(probs).all()
assert np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-6)


# %% [markdown]
# 概率数据框在三个类别概率旁保留标的和时间戳身份信息。


# %%
predictions = latest_features.select(["symbol", "timestamp", "close"]).with_columns(
    [
        pl.Series("p_down", probs[:, 0]),
        pl.Series("p_flat", probs[:, 1]),
        pl.Series("p_up", probs[:, 2]),
    ]
)
assert predictions.select(pl.struct(["symbol", "timestamp"]).n_unique()).item() == len(predictions)

# %% [markdown]
# 两个方向的阈值可能同时触发：当不变概率足够低时，上下两个尾部概率都能超过各自阈值。此时，系统选择概率更大的尾部，因此仓位取决于模型对两个方向的排序，而不取决于代码中条件的书写顺序。


# %%
predictions = predictions.with_columns(
    pl.when((pl.col("p_up") >= PROB_LONG_THRESHOLD) & (pl.col("p_up") >= pl.col("p_down")))
    .then(pl.lit("long"))
    .when((pl.col("p_down") >= PROB_SHORT_THRESHOLD) & (pl.col("p_down") > pl.col("p_up")))
    .then(pl.lit("short"))
    .otherwise(pl.lit("flat"))
    .alias("intent")
)

print(predictions.sort(pl.col("p_up"), descending=True).head(10))

# %% [markdown]
# 概率边际在同一视图中展示方向和强度。正值倾向于上涨，负值倾向于下跌。

# %%
plot_predictions = predictions.with_columns(
    (pl.col("p_up") - pl.col("p_down")).alias("direction_edge")
).sort("direction_edge")
intent_colors = {
    "long": COLORS["positive"],
    "short": COLORS["negative"],
    "flat": COLORS["neutral"],
}
fig = go.Figure()
for intent in ["short", "flat", "long"]:
    subset = plot_predictions.filter(pl.col("intent") == intent)
    if len(subset) == 0:
        continue
    fig.add_bar(
        x=subset["direction_edge"].to_list(),
        y=subset["symbol"].to_list(),
        name=intent,
        orientation="h",
        marker_color=intent_colors[intent],
    )
fig.update_layout(
    title="Intent follows class probability, not the size of the directional edge",
    xaxis_title="P(up) minus P(down)",
    yaxis_title="Perpetual swap",
    barmode="stack",
    legend_title_text="Intent",
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the directional edge, P(up) minus P(down), for each perpetual in "
    "the live cross-section, sorted and coloured by the intent it produced. "
    + ", ".join(
        f"{intent}: {len(plot_predictions.filter(pl.col('intent') == intent))}"
        for intent in ["short", "flat", "long"]
    )
    + ".",
)

# %% [markdown]
# <a id="6-trade-alpaca-paper-crypto"></a>
#
# ## 6. 交易：Alpaca 加密货币模拟交易
#
# 将交易意图映射为 Alpaca 加密货币模拟订单，处理 11 个 USD 计价现货交易对。其余 8 个未匹配的永续合约只记录信号。Alpaca 交易的是以 *USD* 计价的*现货*，而策略研究使用了带资金费率收益的 *USDT* 计价*永续合约*，因此模拟执行部分是一次接线演练（在真实经纪商会话中检验订单语义），并不能忠实复现资金费率策略的盈亏。这里刻意保留了两项摩擦：现货与永续合约不同（Alpaca 上没有资金费率现金流）；USD 与 USDT 不同（模拟账户会自动为 USD 入金，但不会为 USDT 入金，因此 USDT 交易对订单会因余额不足而失败，除非操作者手动为账户补充 USDT）。

# %%
print("\n" + "=" * 70)
print("STEP 6: PAPER EXECUTION (ALPACA)")
print("=" * 70)


# %% [markdown]
# 分类结果会区分模型没有交易意图、交易场所不匹配、执行已禁用和不支持做空这几种情况。


# %%
def classify_crypto_intent(row: dict) -> dict:
    """构建审计记录，并对所有未提交订单的结果进行分类。"""
    symbol, intent = row["symbol"], row["intent"]
    record = {
        "symbol": symbol,
        "intent": intent,
        "p_up": row["p_up"],
        "p_down": row["p_down"],
        "p_flat": row["p_flat"],
        "ref_price": row["close"],
    }
    if intent == "flat":
        return record | {"status": "skipped_flat"}
    alpaca_pair = ALPACA_USD_PAIR.get(symbol)
    if alpaca_pair is None:
        return record | {
            "status": "signal_only",
            "reason": "no Alpaca USD-quoted spot listing",
        }
    record["alpaca_pair"] = alpaca_pair
    if intent == "short":
        record["status"] = "short_unsupported"
    elif not SUBMIT_PAPER_ORDERS:
        record["status"] = "dry_run"
    elif not HAS_ALPACA:
        record["status"] = "no_credentials"
    return record


# %% [markdown]
# 只有获得授权的做多意图才会提交给经纪商；发布默认模式下的所有记录都会更早返回。


# %%
async def submit_crypto_intent(row: dict) -> dict:
    """规划或提交一项加密资产交易意图。"""
    record = classify_crypto_intent(row)
    if "status" in record:
        return record
    ref_price = float(record["ref_price"])
    quantity = round(NOTIONAL_PER_LEG_USD / ref_price, 6) if ref_price > 0 else 0.0
    try:
        order = await broker.submit_order_async(
            asset=record["alpaca_pair"],
            quantity=quantity,
            side=OrderSide.BUY,
        )
        record.update(
            status="submitted",
            qty=quantity,
            order_id=getattr(order, "id", None) or str(order),
        )
    except Exception as exc:
        record.update(status="submit_failed", error=repr(exc))
        logger.warning("Alpaca submit failed for %s: %s", record["symbol"], exc)
    return record


# %% [markdown]
# 只有同时具备凭据和明确的模拟订单授权时，才会开启交易场所会话。


# %%
async def submit_basket(intents: list[dict]) -> list[dict]:
    """通过有界经纪商会话处理完整的预测横截面。"""
    if broker is not None:
        await broker.connect()
    try:
        return [await submit_crypto_intent(row) for row in intents]
    finally:
        if broker is not None:
            await broker.disconnect()


# %%
intents = predictions.to_dicts()
exec_results = run_async(submit_basket(intents))
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] != "submitted" for record in exec_results)

status_counts: dict[str, int] = {}
for r in exec_results:
    status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

print("\nExecution summary:")
for status, n in sorted(status_counts.items()):
    print(f"  {status:<22} {n}")

print("\nPer-symbol detail:")
for r in exec_results:
    extras = []
    if "alpaca_pair" in r:
        extras.append(r["alpaca_pair"])
    if "qty" in r:
        extras.append(f"qty={r['qty']}")
    if "order_id" in r:
        extras.append(f"order={str(r['order_id'])[:16]}")
    if "error" in r:
        extras.append(r["error"][:60])
    extra = " ".join(extras)
    print(f"  {r['symbol']:<10} {r['intent']:<6} p_up={r['p_up']:.2f} → {r['status']:<20} {extra}")

# %% [markdown]
# 执行摘要会区分空仓意图、缺少映射、不支持现货做空、主动选择 dry-run，以及缺少凭据。每种状态都对应不同的操作者响应。由于发布模式禁用了订单提交，其中不应出现 `submitted` 记录。

# %% [markdown]
# <a id="7-persist-run-json"></a>
#
# ## 7. 持久化运行记录 JSON
#
# 运行记录是每个循环的审计轨迹，其中会保存模型指纹、预测横截面，以及每个标的的执行处置。运行期间生成的 JSON 文件位于已加入 gitignore 的输出目录下，并会随部署循环不断累积。

# %%
print("\n" + "=" * 70)
print("STEP 7: PERSIST RUN")
print("=" * 70)

run_ts = datetime.now(UTC)
run = {
    "run_ts_utc": run_ts.isoformat(),
    "case_study": "crypto_perps_funding",
    "model_metadata": metadata,
    "data_plane": {
        "venue": "OKX",
        "instruments_requested": CASE_STUDY_UNIVERSE,
        "instruments_fetched": available_symbols,
        "coverage": coverage,
        "minimum_coverage": MIN_OKX_LIVE_COVERAGE,
        "instruments_scored": latest_features["symbol"].to_list(),
        "coverage_after_funding_freshness": fresh_coverage,
        "maximum_funding_age_hours": MAX_FUNDING_AGE_HOURS,
        "stale_funding": stale_funding.to_dicts(),
        "fetch_errors": [{"symbol": s, "error": e} for s, e in fetch_errors],
        "latest_bar_ts_utc": str(live_prices["timestamp"].max()),
        "candle_parser_audit": audit_frame.to_dicts(),
        "funding_parser_audit": funding_audit_frame.to_dicts(),
    },
    "execution_plane": {
        "venue": "Alpaca paper crypto",
        "credentials_present": HAS_ALPACA,
        "submit_enabled": SUBMIT_PAPER_ORDERS,
        "alpaca_supported_universe": list(ALPACA_USD_PAIR.keys()),
    },
    "predictions": predictions.to_dicts(),
    "execution": exec_results,
    "summary": {
        "n_symbols_predicted": len(predictions),
        "n_long": int((predictions["intent"] == "long").sum()),
        "n_short": int((predictions["intent"] == "short").sum()),
        "n_flat": int((predictions["intent"] == "flat").sum()),
        "status_counts": status_counts,
    },
}
run_path = RUNS_DIR / f"{run_ts.strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run, f, indent=2, default=str)
print(f"Run persisted: {display_path(run_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **两个交易场所、两种角色、两类风险。** OKX 提供驱动策略的资金费率信号；Alpaca 加密货币模拟交易用于执行演练。Notebook 会分别暴露两个平面上的故障：OKX 无响应与 Alpaca 缺少交易对是不同的运行事件。
# 2. **研究标的范围不一定与部署范围一致。** 固定教学映射将 11 个永续合约映射到 Alpaca 模拟交易，并将其余 8 个记录为仅产生信号。OKX 数据平面会单独记录实时交易场所已下架的合约，并在覆盖度低于声明下限时停止。即使数据仍在返回，某个标的也可能已不再满足新鲜度要求：只要数据源保持静默，资金费率 as-of 连接就会沿用最后一笔记录，因此应根据其相对于 8 小时结算网格的时间间隔检查新鲜度，而不是检查空值。这三类缺口都是明确的部署输入。
# 3. **部署产物不是研究产物。** 数据和标签相同，但特征子集（实时流水线能计算的 13 项）和代码路径不同。研究阶段的超参数选择会用于部署，但不会沿用训练权重。
# 4. **现货与永续、USD 与 USDT 是需要衡量的限制。** Alpaca 模拟交易以 USD 买卖现货加密货币；案例研究则交易可赚取资金费率的 USDT 计价永续掉期合约。两项实际摩擦是：现货没有资金费率现金流；Alpaca 模拟账户会自动为 USD 入金，但不会为 USDT 入金（USDT 交易对订单会因余额不足而失败，除非手动入金）。模拟执行会使用真实凭据演练真实经纪商会话机制，但不能忠实复现资金费率策略的盈亏。
# 5. **订单提交必须明确选择启用。** 发布运行将 `SUBMIT_PAPER_ORDERS=False`，记录 dry-run 处置结果，并且不会连接 Alpaca。是否进行模拟执行由操作者另行决定。
#
# **下一步**：参见 `08_pipeline_verification.ipynb`，了解如何系统测试各流水线阶段的一致性；参见 `10_safety_risk_demo.ipynb`，了解生产部署中用于保护本循环的 SafeBroker 控制措施。
