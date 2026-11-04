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
# <a id="provider-comparison-multi-source-data-acquisition"></a>
#
# # 数据供应商比较：多源数据获取
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 展示 `ml4t.data.providers` 对 YahooFinance、WikiPrices 和 FRED 提供的统一
# `fetch_ohlcv()` 接口，并构造 fallback 策略与价格水平供应商比较报告。本 notebook
# 同时建立后续 ETF 案例使用的轮动股票池。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 使用同一调用签名从多个供应商获取 OHLCV。
# - 构造按优先级排序的 fallback 读取器，提高生产流程韧性。
# - 量化供应商分歧，包括行数与价格差异统计，使多源拼接可审计。
# - 使用支持 vintage 的 FRED 获取风险 overlay 所需宏观序列。
#
# <a id="book-reference"></a>
#
# ## 对应章节
# 第 2 章 §2.3 多源拼接。这里生成的 ETF 股票池供 `case_studies/etfs/` 流程使用。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - 能够联网调用 YahooFinance 与 FRED。本 notebook 用于演示数据获取，这是出版运行流程中
#   少数有意执行实时 API 调用的位置。
# - 历史数据位于
#   `ML4T_DATA_PATH/equities/market/us_equities/us_equities.parquet`。
# - 第 8 节需要已设置免费申请的 `FRED_API_KEY`。

# %%
"""数据供应商比较：使用 ml4t-data provider 获取多源数据。"""

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.data.providers import WikiPricesProvider, YahooFinanceProvider
from ml4t.data.providers.fred import FREDProvider

from utils.paths import display_path
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# `AS_OF_DATE` 固定所有时间窗口的右端点，使不同版本图书的输出保持稳定，而不会随实际日期变化。修订图书时再更新此值。
#
# 第 7 节计算 Sharpe 比率时会减去 `RISK_FREE_RATE`。它作为参数而非计算式中的常数，因为这是一个选择；错误的
# 取值会改变其所影响表格中的排序。
#
# 只有最后一节（第 8 节）需要 FRED 密钥，因此其余 Notebook 内容无需密钥即可运行。

# %% tags=["parameters"]
AS_OF_DATE = "2025-01-15"
HISTORY_YEARS = 5

COMPARE_SYMBOL = "AAPL"
COMPARE_START = "2017-01-01"
COMPARE_END = "2017-12-31"
DISCREPANCY_PCT = 0.1  # 收盘价差异超过此值才视为分歧，而非舍入误差
EXACT_MATCH_PCT = 0.01  # 低于此值则视为两边收盘价相同

RISK_FREE_RATE = 2.0  # 年化百分比，在 Sharpe 比率中扣除
TRADING_DAYS_PER_YEAR = 252

FRED_SERIES = ["VIXCLS", "DGS10"]
FRED_START = "2023-01-01"
FRED_END = "2024-01-01"

# %% [markdown]
# ---
#
# <a id="section-1-understanding-the-provider-architecture"></a>
#
# ## 第 1 节：理解 Provider 架构
#
# `ml4t-data` 为多源数据获取提供**统一接口**。所有 provider 都继承 `BaseProvider`，
# 并实现相同的 `fetch_ohlcv()` 方法。
#
# <a id="key-benefits"></a>
#
# ### 主要优势
# 1. **一致性**：无论数据源是什么，都使用相同 API。
# 2. **验证**：自动检查 OHLC 不变量。
# 3. **Polars 输出**：`22_pandas_polars_benchmark` 会衡量这一点的价值。
# 4. **速率限制**：内置请求节流，避免 API 封禁。
# 5. **熔断机制**：自动检测故障并恢复。

# %% [markdown]
# 下表列出可用的数据供应商。本 Notebook 实际使用 Yahoo、WikiPrices 和 FRED；其他供应商需要各自的 API key，并在
# 使用它们的资产类别 Notebook 中展示。

# %%
providers_info = pl.DataFrame(
    {
        "provider": [
            "YahooFinanceProvider",
            "WikiPricesProvider",
            "FREDProvider",
            "EODHDProvider",
            "BinanceAPIProvider",
        ],
        "asset_class": [
            "US Equities, ETFs",
            "US Equities (Historical)",
            "Economic Indicators",
            "Global Equities",
            "Crypto",
        ],
        "api_key_required": [
            "No",
            "No (local file)",
            "Yes (free)",
            "Yes (free tier)",
            "No",
        ],
        "date_range": ["~30 years", "1962-2018", "50+ years", "~20 years", "~5 years"],
        "demonstrated_in": [
            "this notebook",
            "this notebook",
            "this notebook",
            "10_crypto_perps_eda",
            "10_crypto_perps_eda",
        ],
    }
)
providers_info

# %% [markdown]
# ---
#
# <a id="section-2-fetching-data-with-yahoo-finance"></a>
#
# ## 第 2 节：使用 Yahoo Finance 获取数据
#
# Yahoo Finance 无需 API key，是最容易上手的数据源。这里读取动量策略使用的 ETF 股票池。

# %%
# 定义轮动策略的 ETF 股票池
ETF_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"]

end_date = AS_OF_DATE
start_date = (
    datetime.strptime(AS_OF_DATE, "%Y-%m-%d") - timedelta(days=HISTORY_YEARS * 365)
).strftime("%Y-%m-%d")

print(f"Fetching data from {start_date} to {end_date}")
print(f"ETF Universe: {ETF_UNIVERSE}")

# %%
# 创建 Yahoo Finance provider
yahoo = YahooFinanceProvider()

# 以 SPY 为主要示例
spy_data = yahoo.fetch_ohlcv("SPY", start_date, end_date)

print(f"Fetched {len(spy_data)} rows of SPY data")
print(f"Date range: {spy_data['timestamp'].min()} to {spy_data['timestamp'].max()}")
print("\nSample data:")
print(spy_data.head())

# %%
# 检查 schema；`ml4t-data` 为不同 provider 提供一致列名
print("Schema (consistent across all providers):")
for name, dtype in spy_data.schema.items():
    print(f"  {name}: {dtype}")

# %%
# 读取完整 ETF 股票池；任何代码缺失都明确报错
etf_data = {symbol: yahoo.fetch_ohlcv(symbol, start_date, end_date) for symbol in ETF_UNIVERSE}
print(
    f"Fetched {len(etf_data)}/{len(ETF_UNIVERSE)} ETFs · "
    f"{sum(len(d) for d in etf_data.values()):,} total daily rows"
)

# %%
# 合并为带 `symbol` 列的单一 DataFrame
combined_dfs = []
for symbol, df in etf_data.items():
    combined_dfs.append(df.with_columns(pl.lit(symbol).alias("symbol")))

etf_universe_df = pl.concat(combined_dfs).sort(["symbol", "timestamp"])

(
    etf_universe_df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.len().alias("rows"),
        pl.col("close").last().alias("last_close"),
    )
    .sort("symbol")
)

# %% [markdown]
# ---
#
# <a id="section-3-historical-data-with-wikiprices"></a>
#
# ## 第 3 节：使用 WikiPrices 获取历史数据
#
# Yahoo Finance 对 30 年以上长期回测存在局限。WikiPrices 提供约 1962—2018 年的美国股票
# 长历史，其中包含许多退市股票。
#
# **主要优点**：包含退市公司，但仍需显式检查生存者偏差并处理退市收益，见
# `08_survivorship_bias_detection`。

# %%
from utils import ML4T_DATA_PATH

WIKI_PATHS = [
    # 首选：`ML4T_DATA_PATH` 下的标准目录结构
    ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet",
    # Docker 挂载，目录层级相同
    Path("/data/equities/market/us_equities/us_equities.parquet"),
    # 测试 fixture，即 CI 子集
    Path("/app/tests/fixtures/data/equities/market/us_equities/us_equities.parquet"),
    Path("tests/fixtures/data/equities/market/us_equities/us_equities.parquet"),
]

wiki = None
wiki_path_used = None
wiki_load_errors = []

# %% [markdown]
# <a id="wikiprices-schema-adapter"></a>
#
# ### WikiPrices Schema 适配器
#
# 当 WikiPrices 已标准化为 `symbol` / `timestamp` 列时，该适配器提供与库中 provider
# 相同的 `fetch_ohlcv()` 接口。


# %%
class CanonicalWikiPricesAdapter:
    """标准化本地 Wiki Prices Parquet 的适配器。"""

    def __init__(self, parquet_path: Path):
        self.parquet_path = Path(parquet_path)

    def fetch_ohlcv(self, symbol: str, start: str, end: str) -> pl.DataFrame:
        start_date = datetime.strptime(start, "%Y-%m-%d").date()
        end_date = datetime.strptime(end, "%Y-%m-%d").date()
        return (
            pl.scan_parquet(self.parquet_path)
            .filter(
                (pl.col("symbol") == symbol)
                & pl.col("timestamp").is_between(start_date, end_date, closed="both")
            )
            .select(
                [
                    pl.col("timestamp").cast(pl.Datetime("us")).alias("timestamp"),
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "adj_close",
                    "adj_open",
                    "adj_high",
                    "adj_low",
                    "adj_volume",
                    "ex_dividend",
                    "split_ratio",
                ]
            )
            .sort("timestamp")
            .collect()
        )

    def list_available_symbols(self) -> list[str]:
        return (
            pl.scan_parquet(self.parquet_path)
            .select(pl.col("symbol").unique().sort())
            .collect()
            .to_series()
            .to_list()
        )

    def close(self) -> None:
        """与 provider 生命周期 API 保持一致。"""
        return None


# %% [markdown]
# <a id="load-wikiprices-provider"></a>
#
# ### 读取 WikiPrices Provider
#
# 依次尝试本地安装、Docker 和 CI fixture 路径，以定位 WikiPrices 数据。

# %%
for wiki_path in WIKI_PATHS:
    if wiki_path.exists():
        print(f"  Found: {display_path(wiki_path)}")
        try:
            wiki = WikiPricesProvider(parquet_path=wiki_path)
            wiki_path_used = wiki_path
            break
        except Exception as e:
            # 文件存在但读取失败属于真实错误，不能静默跳过
            wiki_load_errors.append((wiki_path, str(e)))
            print(f"  ERROR loading {display_path(wiki_path)}: {e}")

# 如果找到了文件却全部读取失败，说明实现存在问题，应明确报错
if wiki is None and wiki_load_errors:
    error_msg = "WikiPrices files found but failed to load:\n"
    for path, err in wiki_load_errors:
        error_msg += f"  {path}: {err}\n"
    raise RuntimeError(error_msg)

# %%
if wiki is None:
    raise RuntimeError(
        f"WikiPrices parquet not found in any of: {[str(p) for p in WIKI_PATHS]}. "
        "Materialise it via WikiPricesProvider.download(api_key=<nasdaq>) first."
    )

print(f"WikiPrices loaded from: {display_path(wiki_path_used)}")

# 读取 AAPL 长期历史。若本地标准 schema 使用 asset/date 而非 symbol/timestamp，
# 需要适配器封装。
try:
    aapl_historical = wiki.fetch_ohlcv("AAPL", "1990-01-01", "2018-03-27")
except Exception as e:
    if 'unable to find column "ticker"' not in str(e):
        raise
    print("Detected canonical schema; switching to CanonicalWikiPricesAdapter.")
    wiki = CanonicalWikiPricesAdapter(wiki_path_used)
    aapl_historical = wiki.fetch_ohlcv("AAPL", "1990-01-01", "2018-03-27")

print(
    f"AAPL data: {len(aapl_historical)} rows · "
    f"{aapl_historical['timestamp'].min()} → {aapl_historical['timestamp'].max()}"
)
aapl_historical.head()

# %%
# WikiPrices 包含退市公司，这是避免生存者偏差的关键条件。
available_symbols = wiki.list_available_symbols()
print(f"WikiPrices contains {len(available_symbols):,} symbols; sample: {available_symbols[:10]}")

# %% [markdown]
# ---
#
# <a id="section-4-multi-provider-fallback-strategy"></a>
#
# ## 第 4 节：多 Provider Fallback 策略
#
# 生产系统需要能够处理以下情况的稳健策略：
# 1. API 失败；
# 2. 速率限制；
# 3. 数据缺口；
# 4. 历史覆盖不足。
#
# **Fallback 模式**按优先级尝试 provider，直到某个 provider 成功返回数据。


# %%
@dataclass
class FetchResult:
    """多 provider 读取尝试的结果。"""

    success: bool
    data: pl.DataFrame | None
    provider_used: str | None
    providers_tried: list[str]
    error_messages: dict[str, str]


# %% [markdown]
# <a id="fallback-fetch"></a>
#
# ### Fallback 读取
#
# 按优先级尝试多个 provider，返回第一个成功结果。


# %%
def fetch_with_fallback(
    symbol: str,
    start: str,
    end: str,
    providers: list,
    provider_names: list[str],
) -> FetchResult:
    """
    按顺序尝试多个 provider 读取数据。

    参数
    ----------
    symbol : str
        证券代码
    start, end : str
        日期范围，格式为 YYYY-MM-DD
    providers : list
        待尝试的 provider 实例
    provider_names : list[str]
        用于日志记录的名称

    返回
    -------
    FetchResult
        包含数据与元数据的结果
    """
    errors = {}
    tried = []

    for provider, name in zip(providers, provider_names, strict=False):
        tried.append(name)
        try:
            data = provider.fetch_ohlcv(symbol, start, end)
            if len(data) > 0:
                return FetchResult(
                    success=True,
                    data=data,
                    provider_used=name,
                    providers_tried=tried,
                    error_messages=errors,
                )
            else:
                errors[name] = "Empty result"
        except Exception as e:
            errors[name] = str(e)

    return FetchResult(
        success=False,
        data=None,
        provider_used=None,
        providers_tried=tried,
        error_messages=errors,
    )


# %%
# 优先尝试 Yahoo，失败后使用 WikiPrices
providers = [yahoo, wiki]
provider_names = ["Yahoo Finance", "WikiPrices"]

result = fetch_with_fallback("AAPL", "2020-01-01", "2020-12-31", providers, provider_names)
if not result.success:
    raise RuntimeError(f"All providers failed: {result.error_messages}")
print(
    f"Success via {result.provider_used}: {len(result.data):,} rows; tried {result.providers_tried}"
)


# %% [markdown]
# ---
#
# <a id="section-5-combining-historical-and-recent-data"></a>
#
# ## 第 5 节：合并历史与近期数据
#
# 对 30 年以上回测，合并：
# 1. **WikiPrices**（1962—2018 年），包含退市股票；
# 2. **Yahoo Finance**（2018 年至今），提供近期数据。
#
# 两个数据源在不同时间段各有覆盖，因此要构建一份从 20 世纪 60 年代延伸至今的面板，必须同时使用两者，并明确
# 设定拼接边界。


# %%
def build_complete_history(
    symbol: str,
    yahoo_provider,
    wiki_provider=None,
    start_date: str = "1990-01-01",
    end_date: str = None,
) -> pl.DataFrame:
    """合并 2018 年前 WikiPrices 与 2018 年后 Yahoo Finance，构造完整 OHLCV 历史。"""
    if end_date is None:
        end_date = AS_OF_DATE

    parts = []

    # WikiPrices 截止日期
    wiki_end = "2018-03-27"

    # 第 1 部分：WikiPrices 历史数据
    if wiki_provider and start_date < wiki_end:
        try:
            historical = wiki_provider.fetch_ohlcv(symbol, start_date, wiki_end)
            if len(historical) > 0:
                parts.append(historical)
                print(f"  WikiPrices: {len(historical)} rows ({start_date} to {wiki_end})")
        except Exception as e:
            print(f"  WikiPrices: {e}")

    # 第 2 部分：Yahoo Finance 近期数据
    yahoo_start = "2018-03-28" if start_date < wiki_end else start_date
    try:
        recent = yahoo_provider.fetch_ohlcv(symbol, yahoo_start, end_date)
        if len(recent) > 0:
            parts.append(recent)
            print(f"  Yahoo Finance: {len(recent)} rows ({yahoo_start} to {end_date})")
    except Exception as e:
        print(f"  Yahoo Finance: {e}")

    if not parts:
        raise ValueError(f"No data found for {symbol}")

    # 合并前统一字段与类型；两个 provider 都应包含
    # timestamp、open、high、low、close、volume
    standard_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    standardized = []
    for df in parts:
        # 只选择标准列，确保 schema 一致
        df_std = df.select(standard_cols)
        # 统一类型：timestamp 使用微秒精度，数值列使用 Float64
        df_std = df_std.with_columns(
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("open", "high", "low", "close").cast(pl.Float64),
            pl.col("volume").cast(
                pl.Float64
            ),  # 不同 provider 的 Volume 可能是 Int64 或 Float64
        )
        standardized.append(df_std)

    # 合并并去重
    combined = pl.concat(standardized).sort("timestamp").unique("timestamp")
    print(f"  Combined: {len(combined)} rows total")

    return combined


# %%
# 构造 1990 年至今的完整 AAPL 历史
aapl_complete = build_complete_history("AAPL", yahoo, wiki, "1990-01-01")
print(
    f"Combined: {len(aapl_complete):,} rows · "
    f"{aapl_complete['timestamp'].min()} → {aapl_complete['timestamp'].max()}"
)


# %% [markdown]
# ---
#
# <a id="section-6-provider-data-comparison"></a>
#
# ## 第 6 节：Provider 数据比较
#
# Yahoo Finance 与 WikiPrices 都提供收盘价，但复权约定和覆盖日期不同，两条序列可能出现
# 大幅偏离。比较流程包括：
#
# 1. 按日期对齐多个 provider 的数据；
# 2. 量化行数与价格差异；
# 3. 区分系统性差异与随机差异；
# 4. 诊断拆股、分红与时间处理等原因。
#
# **重要性**：多源策略必须知道 provider 在何处不一致。小差异会在回测中累积，大差异则可能
# 表示数据错误。


# %%
def compare_providers_detailed(
    symbol: str,
    start: str,
    end: str,
    provider_a,
    provider_b,
    name_a: str = "Provider A",
    name_b: str = "Provider B",
) -> dict:
    """
    详细比较两个 provider 对同一证券提供的数据。

    返回字典包括：
    - `summary`：汇总统计；
    - `aligned`：逐行对照 DataFrame；
    - `discrepancies`：provider 存在显著分歧的行。
    """
    try:
        data_a = provider_a.fetch_ohlcv(symbol, start, end)
        data_b = provider_b.fetch_ohlcv(symbol, start, end)
    except Exception as e:
        return {"error": str(e), "summary": None, "aligned": None, "discrepancies": None}

    # 将时间戳统一为日期后关联；不同 provider 的时间部分可能不同
    data_a = data_a.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    data_b = data_b.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))

    # 按日期 inner join，取得重叠记录
    aligned = data_a.select(["timestamp", "open", "high", "low", "close", "volume"]).join(
        data_b.select(["timestamp", "open", "high", "low", "close", "volume"]),
        on="timestamp",
        suffix="_b",
    )

    # 计算差异
    aligned = aligned.with_columns(
        [
            ((pl.col("close") - pl.col("close_b")) / pl.col("close_b") * 100).alias(
                "close_diff_pct"
            ),
            ((pl.col("volume") - pl.col("volume_b")) / pl.col("volume_b") * 100).alias(
                "volume_diff_pct"
            ),
        ]
    )

    discrepancies = aligned.filter(pl.col("close_diff_pct").abs() > DISCREPANCY_PCT)

    # 汇总统计量
    summary = {
        "symbol": symbol,
        "period": f"{start} to {end}",
        f"{name_a}_rows": len(data_a),
        f"{name_b}_rows": len(data_b),
        "aligned_rows": len(aligned),
        "missing_in_a": len(data_b) - len(aligned),
        "missing_in_b": len(data_a) - len(aligned),
        "mean_close_diff_pct": aligned["close_diff_pct"].mean() if len(aligned) > 0 else None,
        "max_close_diff_pct": aligned["close_diff_pct"].abs().max() if len(aligned) > 0 else None,
        "discrepancy_days": len(discrepancies),
        "exact_matches": len(aligned.filter(pl.col("close_diff_pct").abs() < EXACT_MATCH_PCT)),
    }

    return {"summary": summary, "aligned": aligned, "discrepancies": discrepancies}


# %%
comparison_result = compare_providers_detailed(
    COMPARE_SYMBOL,
    COMPARE_START,
    COMPARE_END,
    yahoo,
    wiki,
    "Yahoo",
    "WikiPrices",
)
if comparison_result.get("error"):
    raise RuntimeError(f"Comparison failed: {comparison_result['error']}")

summary = comparison_result["summary"]
summary_df = pl.DataFrame([summary])
summary_df

# %%
disc = comparison_result["discrepancies"]
print(
    f"Days where the two closes differ by more than {DISCREPANCY_PCT}%: "
    f"{len(disc):,} of {len(comparison_result['aligned']):,} overlapping"
)
disc.select(["timestamp", "close", "close_b", "close_diff_pct"]).head(5)


# %% [markdown]
# <a id="reading-the-comparison"></a>
#
# ### 解读比较结果
#
# 两个供应商报价来自同一交易所，因此原始成交价格一致；它们采用的复权口径却不同，上方统计数据表明，这一差异
# 主导了其他所有差异：精确匹配数为零，而且在所有重叠日期，价格差异都大致是相同的大比例。
#
# 应识别的特征是整年维持固定偏移。舍入差异会很小且逐日变化；日期错位的拆股会表现为阶跃，即拆股日前一致、之后
# 不一致；而统一比例则表示两条序列的价格相同，只是追溯复权方式不同。本例的原因也可以确定时间：Yahoo 的调整后
# 收盘价反映了 Apple 在 2020 年的拆股，而 WikiPrices 数据流于 2018 年停止，无法记录这一事件。
#
# 因此，比较供应商数据时，首先应检查的不是平均差异，而是差异随时间变化的*形状*。比较前应先统一复权口径，否则
# 比较结果衡量的只是复权方式，而非数据本身。

# %% [markdown]
# ---
#
# <a id="section-7-etf-universe-performance"></a>
#
# ## 第 7 节：ETF 股票池表现
#
# 可视化开头定义的七只核心 ETF，它们代表轮动策略中的不同资产类别：
#
# | 代码 | 资产类别 | 组合角色 |
# |--------|-------------|-------------------|
# | SPY | 美国大盘股 | Risk-on 股票敞口 |
# | QQQ | 美国科技股 | 高 beta 成长 |
# | IWM | 美国小盘股 | 周期性敞口 |
# | EFA | 海外发达市场 | 地域分散 |
# | EEM | 新兴市场 | 增长与风险配置 |
# | TLT | 长期美国国债 | 避险资产 |
# | GLD | 黄金 | 通胀与危机对冲 |
#
# 轮动策略根据动量信号在这些资产之间切换，详见第 7 章。

# %%
# 计算起点为 100 的标准化价格
fig = go.Figure()

for symbol, df in etf_data.items():
    # 将起点标准化为 100
    normalized = (df["close"] / df["close"][0]) * 100

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"].to_list(),
            y=normalized.to_list(),
            name=symbol,
            mode="lines",
        )
    )
    # 七条序列超出分类调色板的颜色数量，因此直接在末端标注代码，而不是依赖重复颜色和图例识别。
    fig.add_annotation(
        x=df["timestamp"][-1],
        y=normalized[-1],
        text=f" {symbol}",
        showarrow=False,
        xanchor="left",
        font=dict(size=10),
    )

fig.update_layout(
    title="Core ETFs rebased to 100 at each series' first observation",
    xaxis_title="Date",
    yaxis_title="Normalized Price",
    height=500,
    showlegend=False,
    margin=dict(r=70),
)

fig.add_hline(y=100, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)

show_plotly_with_alt(
    fig,
    "Seven price series rebased to a hundred at their own first observation and plotted "
    "over five years, each labelled at its right-hand end, with a dashed reference line at "
    "a hundred. All seven drop sharply in the first weeks, recover together, and separate "
    "from 2022 onward. Five finish well above the reference line, one finishes on it, and "
    "one runs below it for most of the window and ends furthest down.",
)

# %%
# 计算表现统计量
performance_stats = []

for symbol, df in etf_data.items():
    returns = df["close"].pct_change().drop_nulls()

    total_return = (df["close"][-1] / df["close"][0] - 1) * 100
    annual_return = ((1 + total_return / 100) ** (TRADING_DAYS_PER_YEAR / len(df)) - 1) * 100
    volatility = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100
    sharpe = (annual_return - RISK_FREE_RATE) / volatility if volatility > 0 else 0

    performance_stats.append(
        {
            "symbol": symbol,
            "total_return_pct": total_return,
            "annual_return_pct": annual_return,
            "volatility_pct": volatility,
            "sharpe_ratio": sharpe,
            "trading_days": len(df),
        }
    )

performance_df = pl.DataFrame(performance_stats).sort("annual_return_pct", descending=True)
performance_df

# %% [markdown]
# ---
#
# <a id="section-8-economic-data-with-fredprovider"></a>
#
# ## 第 8 节：使用 FREDProvider 获取经济数据
#
# FRED（Federal Reserve Economic Data）提供 80 多万条经济时间序列，可用于宏观状态识别
# 与风险管理。交易研究常用序列包括：
#
# | 序列 | 含义 | 频率 |
# |--------|-------------|-----------|
# | VIXCLS | VIX 波动率指数 | 日频 |
# | DGS10 | 10 年期美国国债收益率 | 日频 |
# | T10Y2Y | 收益率曲线斜率 | 日频 |
# | UNRATE | 失业率 | 月频 |
# | ICSA | 首次申领失业金人数 | 周频 |
#
# **免费 API key 申请地址**：https://fred.stlouisfed.org/docs/api/api_key.html

# %%
if not os.getenv("FRED_API_KEY"):
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it. Only this "
        "section needs it."
    )

fred = FREDProvider()
vix = fred.fetch_ohlcv(FRED_SERIES[0], FRED_START, FRED_END)
treasury_10y = fred.fetch_ohlcv(FRED_SERIES[1], FRED_START, FRED_END)
fred.close()

vix_mean = float(vix["close"].mean())
vix_max = float(vix["close"].max())
last_yield = float(treasury_10y.filter(pl.col("close").is_not_null())["close"][-1])
print(
    f"{FRED_SERIES[0]}: {len(vix):,} obs, mean {vix_mean:.1f}, max {vix_max:.1f}. "
    f"{FRED_SERIES[1]} last value {last_yield:.2f}%"
)
vix.head()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **一个接口，多个数据源。** 同一个 `fetch_ohlcv()` 调用可以访问股票数据供应商、历史档案和宏观数据档案。
#    将供应商视为配置，而非为每个数据源编写专用代码，切换数据源只需改动一行。
#
# 2. **数据获取应优先回退，而非立即失败，但必须记录数据来源。** 某一天缺失时改用下一个供应商是合理的；但若不
#    记录实际响应的供应商，之后就无法审计面板数据。
#
# 3. **比较两个供应商时，测量到的通常是复权惯例，而非数据差异。** 上方运行中，两条数据流的原始价格完全一致，
#    但所有调整后收盘价都大致按相同比例不同，因为其中一个供应商应用了另一方覆盖期结束后发生的拆股。精确匹配数
#    为零、平均差异很大，但这两个数值都不意味着数据有错误。
#
# 4. **观察差异的形状，而不只看平均值。** 舍入误差很小且逐日变化；日期错位的公司行动会形成阶跃；整个窗口内
#    保持统一比例则意味着复权口径不同。三种情况需要不同修复方法，平均差异无法将它们区分开。
#
# 5. **拼接历史数据需要明确边界。** 历史数据流在一个已知日期结束，因此应按该日期筛选拼接，而不是事后去重；
#    上方打印的行数可以确认没有重复计数。
#
# **下一步**：`17_complete_pipeline` 会端到端使用该资产池（接入 → 质量检查 → 存储 → 查询）；
# `18_data_management` 则会为生产流程增加 `DataManager`/`Universe`/`HiveStorage` 层。

# %%
# 关闭 provider 会话
yahoo.close()
wiki.close()
print(f"   - Total rows: {len(etf_universe_df):,}")
