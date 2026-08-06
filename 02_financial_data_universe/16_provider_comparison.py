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
# # 数据供应商比较：多源数据获取
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 展示 `ml4t.data.providers` 对 YahooFinance、WikiPrices 和 FRED 提供的统一
# `fetch_ohlcv()` 接口，并构造 fallback 策略与价格水平供应商比较报告。本 notebook
# 同时建立后续 ETF 案例使用的轮动股票池。
#
# ## 学习目标
# - 使用同一调用签名从多个供应商获取 OHLCV。
# - 构造按优先级排序的 fallback 读取器，提高生产流程韧性。
# - 量化供应商分歧，包括行数与价格差异统计，使多源拼接可审计。
# - 使用支持 vintage 的 FRED 获取风险 overlay 所需宏观序列。
#
# ## 对应章节
# 第 2 章 §2.3 多源拼接。这里生成的 ETF 股票池供 `case_studies/etfs/` 流程使用。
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

HAS_FRED = bool(os.getenv("FRED_API_KEY"))
if not HAS_FRED:
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it."
    )

# 为保证可复现性，固定 as-of 日期，使不同图书版本之间输出稳定；修订图书时再更新。
AS_OF_DATE = "2025-01-15"


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ---
#
# ## 第 1 节：理解 Provider 架构
#
# `ml4t-data` 为多源数据获取提供**统一接口**。所有 provider 都继承 `BaseProvider`，
# 并实现相同的 `fetch_ohlcv()` 方法。
#
# ### 主要优点
# 1. **一致性**：不同数据源使用同一 API；
# 2. **验证**：自动检查 OHLC 不变量；
# 3. **Polars 输出**：相比 pandas 替代方案可快 10 至 100 倍；
# 4. **限流**：内置节流，降低 API 封禁风险；
# 5. **熔断器**：自动检测失败并恢复。

# %%
# `ml4t-data` provider 概览。本 notebook 演示 Yahoo、WikiPrices 与 FRED；其他 provider
# 需要 API key，将在对应资产类别 notebook 中介绍。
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
# ## 第 2 节：使用 Yahoo Finance 获取数据
#
# Yahoo Finance 无需 API key，是最容易上手的数据源。这里读取动量策略使用的 ETF 股票池。

# %%
# 定义轮动策略的 ETF 股票池
ETF_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"]

# 日期范围：以 `AS_OF_DATE` 为终点取五年日频数据，保证可复现
end_date = AS_OF_DATE
start_date = (datetime.strptime(AS_OF_DATE, "%Y-%m-%d") - timedelta(days=5 * 365)).strftime(
    "%Y-%m-%d"
)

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
# ### 读取 WikiPrices Provider
#
# 依次尝试本地安装、Docker 和 CI fixture 路径，以定位 WikiPrices 数据。

# %%
for wiki_path in WIKI_PATHS:
    if wiki_path.exists():
        print(f"  Found: {wiki_path}")
        try:
            wiki = WikiPricesProvider(parquet_path=wiki_path)
            wiki_path_used = wiki_path
            break
        except Exception as e:
            # 文件存在但读取失败属于真实错误，不能静默跳过
            wiki_load_errors.append((wiki_path, str(e)))
            print(f"  ERROR loading {wiki_path}: {e}")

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

print(f"WikiPrices loaded from: {wiki_path_used}")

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
# ## 第 5 节：合并历史与近期数据
#
# 对 30 年以上回测，合并：
# 1. **WikiPrices**（1962—2018 年），包含退市股票；
# 2. **Yahoo Finance**（2018 年至今），提供近期数据。
#
# 这样可以同时利用长历史和当前覆盖。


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

    # 识别显著差异，即价格差异超过 0.1%
    discrepancies = aligned.filter(pl.col("close_diff_pct").abs() > 0.1)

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
        "exact_matches": len(aligned.filter(pl.col("close_diff_pct").abs() < 0.01)),
    }

    return {"summary": summary, "aligned": aligned, "discrepancies": discrepancies}


# %%
comparison_result = compare_providers_detailed(
    "AAPL", "2017-01-01", "2017-12-31", yahoo, wiki, "Yahoo", "WikiPrices"
)
if comparison_result.get("error"):
    raise RuntimeError(f"Comparison failed: {comparison_result['error']}")

summary = comparison_result["summary"]
summary_df = pl.DataFrame([summary])
summary_df

# %%
# 若存在差异，则显示最前面的记录
disc = comparison_result["discrepancies"]
if len(disc) > 0:
    disc.select(["timestamp", "close", "close_b", "close_diff_pct"]).head(5)
else:
    print("No significant Yahoo↔WikiPrices price discrepancies for AAPL 2017.")


# %% [markdown]
# ### 真实 Provider 差异的常见形态
#
# 比较 Yahoo Finance 与 WikiPrices 历史数据时，常见情况包括：
#
# | 形态 | 典型幅度 | 原因 |
# |---------|-------------------|-------|
# | **精确匹配** | <0.01% | 底层来源相同 |
# | **小幅漂移** | 0.01% 至 0.1% | 舍入、复权时点差异 |
# | **阶跃变化** | 1% 至 10% | 拆股复权日期不同 |
# | **系统性偏移** | 稳定百分比 | 分红处理不同 |
#
# **核心结论**：原始行情可能来自同一交易所，但*复权*处理会分叉，并主导比较结果。上方
# AAPL 2017 年示例中，249 个重叠交易日全部相差约 77%，没有精确匹配。原因是 Yahoo
# 收盘价向历史追溯反映了 Apple 2020 年 4:1 拆股，而 WikiPrices 在 2018 年结束，没有应用
# 这次拆股。比较两个 provider 前，必须先统一复权口径并检查覆盖窗口。

# %% [markdown]
# ---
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

fig.update_layout(
    title=f"Core ETF Universe Performance ({len(etf_data)} ETFs, Normalized to 100)",
    xaxis_title="Date",
    yaxis_title="Normalized Price",
    height=500,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

# 添加数值 100 的水平参考线
fig.add_hline(y=100, line_dash="dash", line_color="gray", opacity=0.5)

fig.show()

# %%
# 计算表现统计量
performance_stats = []

for symbol, df in etf_data.items():
    returns = df["close"].pct_change().drop_nulls()

    total_return = (df["close"][-1] / df["close"][0] - 1) * 100
    annual_return = ((1 + total_return / 100) ** (252 / len(df)) - 1) * 100
    volatility = returns.std() * np.sqrt(252) * 100
    sharpe = (annual_return - 2) / volatility if volatility > 0 else 0  # 假设无风险利率为 2%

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
# 从 FRED 读取同一窗口内的 VIX 与 10 年期美国国债收益率
fred = FREDProvider()
vix = fred.fetch_ohlcv("VIXCLS", "2023-01-01", "2024-01-01")
treasury_10y = fred.fetch_ohlcv("DGS10", "2023-01-01", "2024-01-01")
fred.close()

vix_mean = float(vix["close"].mean())
vix_max = float(vix["close"].max())
last_yield = float(treasury_10y.filter(pl.col("close").is_not_null())["close"][-1])
print(
    f"VIX 2023: {len(vix):,} obs · mean {vix_mean:.1f}, max {vix_max:.1f} · "
    f"DGS10 last yield {last_yield:.2f}%"
)
vix.head()

# %% [markdown]
# ## 要点
#
# 以下结果概括了七只 ETF 轮动股票池的多源数据获取情况。
#
# ### 定量结果
# - **ETF 股票池**：五年内每只约 1,256 个交易日。QQQ 表现最好，总收益 +138.5%、
#   年化收益 +19.1%、Sharpe 0.66；TLT 最差，总收益 −28.6%、年化收益 −6.5%、
#   Sharpe −0.47。EEM 基本持平，总收益 +0.85%、Sharpe −0.08。该五年窗口处于债券熊市、
#   股票牛市状态，有助于轮动案例理解：真正的分散不能只依赖久期，还需要其他非股票资产。
# - **WikiPrices 覆盖**：约 3,200 个历史代码，覆盖 1962—2018 年并包含退市股票。
#   使用历史数据避免生存者偏差时，这是必要条件。
# - **Yahoo 与 WikiPrices 比较（AAPL 2017）**：没有精确匹配；249 个重叠日全部相差约 77%。
#   Yahoo 自动复权收盘价反映 Apple 2020 年 4:1 拆股，而 WikiPrices 在 2018 年结束，
#   早于该事件。辅助函数逐行暴露价格差异，避免忽略复权口径不匹配。
# - **AAPL 拼接历史**：以 2018-03-27 为截止点合并 WikiPrices 与 Yahoo，得到约 8,800 个
#   日频行，覆盖 1990 年至今，且没有重复记录。
# - **FRED**：VIXCLS 与 DGS10 使用和股票 provider 相同的调用签名读取，说明统一 API
#   可以自然扩展到宏观风险 overlay。
#
# ### 实务含义
# - **一个签名对接多个数据源**：统一 `fetch_ohlcv()` 降低了切换 provider 的成本。
#   Provider 应作为配置，而不是为每个数据源编写一套专用代码。
# - 生产数据获取应优先采用 **fallback，而非立即失败**：与其缺失一个交易日，不如尝试
#   下一 provider；但必须记录实际使用的数据源，保留完整审计轨迹。
# - **比较结果就是数据契约**：不能盲目信任两个 provider。应对重叠窗口逐行比较，
#   任何复权方法不一致都应视为需要处理的问题，而不是可接受特性。
#
# **下一步**：`17_complete_pipeline` 将端到端处理该股票池，包括摄取、质量门、存储与查询；
# `18_data_management` 将加入生产环境的 `DataManager` / `Universe` / `HiveStorage` 层。

# %%
# 关闭 provider 会话
yahoo.close()
wiki.close()
print(f"   - Total rows: {len(etf_universe_df):,}")
