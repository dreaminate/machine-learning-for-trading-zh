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
# # 完整数据流程：从多源获取到 ML 就绪数据
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 将本章的多 provider 获取、OHLC 验证、来源归因与高效存储组合为两条端到端流程：
# 一条股票流程拼接 1990—2018 年 WikiPrices 与 2018 年至今的 Yahoo；一条加密资产流程
# 使用本地 Binance 小时频永续合约面板。最后说明 `ml4t.data.DataManager` 如何用少量代码
# 实现相同逻辑。
#
# ## 学习目标
# - 构造多源股票数据流程，并在每个边界执行验证。
# - 识别加密资产全天候数据缺口，并添加交易时段特征。
# - 为每行标记来源，使多源数据可审计。
# - 使用 `ml4t.data` 提供的高层 `DataManager` + `Universe` + `HiveStorage` API
#   替代显式流程。
#
# ## 对应章节
# 第 2 章 §2.3 多源拼接与生产流程。流程输出供 ETF 和加密永续合约案例使用。
#
# ## 前置条件
# - WikiPrices Parquet 位于
#   `ML4T_DATA_PATH/equities/market/us_equities/us_equities.parquet`.
# - 可通过 `data.load_crypto_perps` 读取加密永续合约小时频 Parquet。
# - 能够实时访问 YahooFinance；股票流程用它获取 2018 年至今的数据，与
#   `16_provider_comparison` 采用相同约定。
#
# ## 股票池选择说明
# WikiPrices 覆盖约 3,200 只美国个股，时间为 1962—2018 年，但**不包含**指数 ETF。
# 因此，下方股票流程以 AAPL、MSFT、JPM 三只大盘股为示例，使 WikiPrices 与 Yahoo
# 的拼接具有实际意义。ETF 轮动案例自 2008 年起只使用 Yahoo，见 `case_studies/etfs/`。

# %%
"""完整数据流程：从多源获取到 ML 就绪数据。"""

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from ml4t.data.providers import WikiPricesProvider, YahooFinanceProvider

from data import load_crypto_perps
from utils import DATA_DIR
from utils.paths import get_output_dir

# 固定 `AS_OF_DATE`，使不同图书版本之间输出稳定，保证可复现性。
AS_OF_DATE = "2025-01-15"
print(f"Data path: {DATA_DIR}")


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ---
#
# ## 1. 流程架构
#
# 生产数据流程包含三个阶段：
#
# | 阶段 | 输入 | 输出 |
# |-------|--------|---------|
# | **获取** | Yahoo Finance、WikiPrices、Binance | 各来源原始 OHLCV |
# | **处理** | 原始 OHLCV | 已验证、标准化并带来源标签的 DataFrame |
# | **存储** | 带标签 DataFrame | 按证券代码与日期分区的 Parquet |
#
# 后续设计遵循四项原则：
#
# 1. **Provider 独立**：编排层不应依赖每行数据的具体来源；
# 2. **边界验证**：每个输入与输出点都检查 OHLC 不变量、缺口阈值和重复时间戳；
# 3. **来源归因**：每行都包含 `source` 列，便于下游调试；
# 4. **增量更新**：重复运行只获取新增数据，第 5 节 `DataManager` API 会透明处理。

# %% [markdown]
# ---
#
# ## 2. 股票流程：AAPL / MSFT / JPM
#
# ### 要求
#
# - **股票池**：AAPL、MSFT、JPM。三者具有完整 WikiPrices 覆盖；SPY 一类 ETF 在此只有
#   Yahoo 数据。
# - **历史**：1990 年至今，约 35 年。
# - **频率**：日频。
# - **复权**：拆股与分红总收益复权。


# %% [markdown]
# ### 合并多源数据
#
# Wiki Prices 截止于 2018-03-27，之后由 Yahoo Finance 接续。该函数在边界处拼接两个
# 数据源，并为每行标记来源，便于下游审计。


# %%
def _combine_pipeline_sources(
    historical: pl.DataFrame | None,
    recent: pl.DataFrame | None,
    symbol: str,
    wiki_end: str = "2018-03-27",
) -> pl.DataFrame:
    """在 provider 边界处合并 Wiki Prices 与 Yahoo Finance 数据。"""
    if historical is None and recent is None:
        raise ValueError(f"No data available for {symbol}")

    if historical is None:
        return recent.with_columns(pl.lit("yahoo").alias("source"))

    if recent is None:
        return historical.with_columns(pl.lit("wiki").alias("source"))

    # 两个来源均存在时，按正确边界合并
    wiki_end_dt = datetime.strptime(wiki_end, "%Y-%m-%d").date()

    historical = historical.filter(pl.col("timestamp").dt.date() <= wiki_end_dt)
    recent = recent.filter(pl.col("timestamp").dt.date() > wiki_end_dt)

    # 对 Wiki 截止日之后发生的拆股向历史方向补做复权，例如 AAPL 在 2020-08-31 的 4:1 拆股。
    # Wiki 复权价只处理自身覆盖期内已知的拆股，Yahoo 则向历史追溯处理后续全部拆股。若不重新
    # 缩放，拼接序列会在来源边界出现明显阶跃。使用“Yahoo 首个收盘价 / Wiki 最后收盘价”
    # 缩放历史 OHLC；两条序列都已经处理分红，因此该比例隔离了边界后的拆股因子。成交量与
    # 价格反向缩放，例如 4:1 拆股使价格除以 4、成交量乘以 4；因此历史成交量需除以同一比例，
    # 才能与 Yahoo 向历史追溯调整的近期成交量保持一致。
    if len(historical) > 0 and len(recent) > 0:
        wiki_last_close = historical.sort("timestamp")["close"][-1]
        yahoo_first_close = recent.sort("timestamp")["close"][0]
        if wiki_last_close and wiki_last_close > 0 and yahoo_first_close and yahoo_first_close > 0:
            scale = yahoo_first_close / wiki_last_close
            historical = historical.with_columns(
                [
                    (pl.col("open") * scale).alias("open"),
                    (pl.col("high") * scale).alias("high"),
                    (pl.col("low") * scale).alias("low"),
                    (pl.col("close") * scale).alias("close"),
                    (pl.col("volume") / scale).alias("volume"),
                ]
            )

    historical = historical.with_columns(pl.lit("wiki").alias("source"))
    recent = recent.with_columns(pl.lit("yahoo").alias("source"))

    common_cols = list(set(historical.columns) & set(recent.columns))
    combined = pl.concat([historical.select(common_cols), recent.select(common_cols)]).sort(
        "timestamp"
    )

    return combined


# %% [markdown]
# ### 验证流程数据
#
# 检查 OHLC 不变量、零价格或负价格、超过五个日历日的日期缺口，以及重复时间戳。


# %%
def _validate_pipeline_data(df: pl.DataFrame, symbol: str) -> dict[str, Any]:
    """对 OHLCV 数据执行数据质量检查。"""
    issues = []

    # OHLC 不变量
    ohlc_valid = (
        (df["high"] >= df["low"]).all()
        and (df["high"] >= df["open"]).all()
        and (df["high"] >= df["close"]).all()
        and (df["low"] <= df["open"]).all()
        and (df["low"] <= df["close"]).all()
    )
    if not ohlc_valid:
        issues.append("OHLC invariant violations")

    # 零价格与负价格
    if (df["close"] <= 0).any():
        issues.append("Zero or negative prices")

    # 日期缺口
    dates = df["timestamp"].sort().to_list()
    max_gap_days = max(
        (dates[i] - dates[i - 1]).days for i in range(1, len(dates)) if len(dates) > 1
    )

    if max_gap_days > 5:
        issues.append(f"Date gap of {max_gap_days} days")

    # 重复日期
    if df["timestamp"].n_unique() != len(df):
        issues.append(f"Duplicate dates: {len(df) - df['timestamp'].n_unique()}")

    return {
        "symbol": symbol,
        "n_rows": len(df),
        "date_range": (df["timestamp"].min(), df["timestamp"].max()),
        "max_gap_days": max_gap_days if len(dates) > 1 else 0,
        "issues": issues,
        "is_valid": len(issues) == 0,
    }


# %% [markdown]
# ### 从 Wiki Prices 读取历史数据
#
# 从 Wiki Prices Parquet 读取复权 OHLCV，并自动适配磁盘文件使用的 `symbol`、`asset`
# 或 `ticker` 列名 schema。


# %%
def _fetch_wiki_historical(
    wiki_path: Path, symbol: str, start_date: str, end_date: str
) -> pl.DataFrame | None:
    """自动识别 schema，并从 Wiki Prices Parquet 读取历史数据。"""
    schema = set(pl.scan_parquet(wiki_path).collect_schema().names())
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    # 根据磁盘 schema 确定实体列和时间列名称
    if "symbol" in schema:
        entity_col, time_col = "symbol", "timestamp"
    elif "asset" in schema:
        entity_col, time_col = "asset", "timestamp"
    else:
        entity_col, time_col = "ticker", "date"

    df = (
        pl.scan_parquet(wiki_path)
        .filter(
            (pl.col(entity_col) == symbol)
            & (pl.col(time_col) >= pl.lit(start_dt))
            & (pl.col(time_col) <= pl.lit(end_dt))
        )
        .select(
            [
                pl.col(time_col).cast(pl.Datetime("us")).alias("timestamp"),
                pl.col("adj_open").alias("open"),
                pl.col("adj_high").alias("high"),
                pl.col("adj_low").alias("low"),
                pl.col("adj_close").alias("close"),
                pl.col("adj_volume").alias("volume"),
            ]
        )
        .sort("timestamp")
        .collect()
    )
    return df if len(df) > 0 else None


# %% [markdown]
# ### 处理单个股票代码
#
# 让单个代码依次经过读取、合并、验证和来源标记，返回数据与验证报告字典。


# %%
def _process_etf_symbol(
    pipeline: "ETFMomentumPipeline", symbol: str, start_date: str = "1990-01-01"
) -> dict[str, Any]:
    """让单个代码通过完整流程。"""
    print(f"\n{symbol}:")

    # 阶段 1：读取
    historical = pipeline.fetch_historical(symbol, start_date)
    recent = pipeline.fetch_recent(symbol, "2018-03-28")

    wiki_rows = len(historical) if historical is not None else 0
    yahoo_rows = len(recent) if recent is not None else 0
    print(f"  Fetched: Wiki={wiki_rows:,}, Yahoo={yahoo_rows:,}")

    # 阶段 2：合并
    try:
        combined = pipeline.combine_sources(historical, recent, symbol)
    except ValueError as e:
        return {"symbol": symbol, "error": str(e)}

    # 阶段 3：验证
    validation = _validate_pipeline_data(combined, symbol)
    if validation["issues"]:
        for issue in validation["issues"]:
            print(f"  [WARN] {issue}")
        pipeline.stats["validation_errors"] += len(validation["issues"])
    else:
        print(f"  Validated: {len(combined):,} rows, no issues")

    # 阶段 4：添加元数据
    combined = combined.with_columns(
        [pl.lit(symbol).alias("symbol"), pl.lit(datetime.now()).alias("processed_at")]
    )

    pipeline.stats["symbols_processed"] += 1
    pipeline.stats["total_rows"] += len(combined)

    return {"symbol": symbol, "data": combined, "validation": validation}


# %% [markdown]
# ### 运行 ETF 流程
#
# 遍历股票池，使每个代码依次经过读取、合并与验证，再汇总已处理代码数、总行数和验证问题。


# %%
def _run_etf_pipeline(
    pipeline: "ETFMomentumPipeline", symbols: list[str] | None = None
) -> dict[str, Any]:
    """为全部代码运行完整 ETF 流程。"""
    symbols = symbols or pipeline.UNIVERSE
    print("=" * 60)
    print("ETF Momentum Pipeline")
    print("=" * 60)
    print(f"Universe: {symbols}")

    results = {}
    for symbol in symbols:
        results[symbol] = pipeline.process_symbol(symbol)

    print("\n" + "-" * 60)
    print(
        f"Summary: {pipeline.stats['symbols_processed']} symbols, "
        f"{pipeline.stats['total_rows']:,} rows, "
        f"{pipeline.stats['validation_errors']} issues"
    )
    return results


# %% [markdown]
# ### ETF 动量流程
#
# 为每个代码编排 Wiki Prices + Yahoo Finance 多源读取、数据合并、验证与元数据标记。


# %%
class ETFMomentumPipeline:
    """股票流程：合并 1962—2018 年 WikiPrices 与 2018 年至今的 Yahoo Finance。

    WikiPrices 不包含指数 ETF，因此示例股票池使用个股。本书 ETF 轮动案例自 2008 年起
    只使用 Yahoo 数据，见 `case_studies/etfs/`。
    """

    UNIVERSE = ["AAPL", "MSFT", "JPM"]
    WIKI_END_DATE = "2018-03-27"
    END_DATE = AS_OF_DATE

    def __init__(self, wiki_path: Path | None = None, storage_path: Path | None = None):
        """使用指定数据源初始化流程。"""
        from utils import ML4T_DATA_PATH

        self.wiki_path = (
            wiki_path
            or ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet"
        )
        self.storage_path = storage_path or get_output_dir(2, "etf_pipeline")
        self.yahoo_provider = YahooFinanceProvider()
        self.stats = {"symbols_processed": 0, "total_rows": 0, "validation_errors": 0}

    def fetch_historical(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        """从 Wiki Prices 读取 2018 年以前的数据。"""
        if not self.wiki_path.exists():
            raise FileNotFoundError(f"Wiki Prices parquet not found at {self.wiki_path}")
        return _fetch_wiki_historical(self.wiki_path, symbol, start_date, self.WIKI_END_DATE)

    def fetch_recent(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        """从 Yahoo Finance 读取 2018 年至今的数据。"""
        df = self.yahoo_provider.fetch_ohlcv(
            symbol=symbol, start=start_date, end=self.END_DATE, frequency="1d"
        )
        return df if len(df) > 0 else None

    def combine_sources(
        self, historical: pl.DataFrame | None, recent: pl.DataFrame | None, symbol: str
    ) -> pl.DataFrame:
        """合并 Wiki Prices 与 Yahoo Finance 数据。"""
        return _combine_pipeline_sources(historical, recent, symbol, self.WIKI_END_DATE)

    def process_symbol(self, symbol: str, start_date: str = "1990-01-01") -> dict[str, Any]:
        """让单个代码通过完整流程。"""
        return _process_etf_symbol(self, symbol, start_date)

    def run(self, symbols: list[str] | None = None) -> dict[str, Any]:
        """为全部代码运行完整流程。"""
        return _run_etf_pipeline(self, symbols)


# %%
# 在示例股票池上运行股票流程
etf_pipeline = ETFMomentumPipeline()
etf_results = etf_pipeline.run()

# %%
# 可视化拼接数据，每个代码一个面板
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (symbol, result) in zip(axes, etf_results.items(), strict=True):
    df = result["data"]
    for source, color in [("wiki", "#1f77b4"), ("yahoo", "#ff7f0e")]:
        src = df.filter(pl.col("source") == source)
        label = "Wiki Prices" if source == "wiki" else "Yahoo Finance"
        if len(src) > 0:
            ax.plot(
                src["timestamp"].to_list(),
                src["close"].to_list(),
                label=label,
                alpha=0.8,
                linewidth=1,
                color=color,
            )
    ax.axvline(
        datetime(2018, 3, 27), color="red", linestyle="--", alpha=0.5, label="Source transition"
    )
    ax.set_title(f"{symbol}: stitched WikiPrices + Yahoo")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close ($)")
    ax.legend(loc="upper left")
    ax.set_yscale("log")
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
#
# ## 3. 案例 2：加密资产资金费率流程
#
# ### 要求
#
# - **合约池**：BTCUSDT、ETHUSDT 永续合约；
# - **历史**：2020 年至今；
# - **频率**：小时频 OHLCV；
# - **覆盖**：全年无休，没有固定交易时段。


# %% [markdown]
# ### 验证全天候覆盖
#
# 加密市场连续运行，因此检查小时缺口，而不是股票数据中预期的周末和节假日缺口。


# %%
def _validate_crypto_coverage(df: pl.DataFrame, symbol: str) -> dict[str, Any]:
    """验证加密资产数据的全天候覆盖。"""
    issues = []
    df = df.sort("timestamp")

    timestamps = df["timestamp"].to_list()
    expected_hours = len(timestamps) - 1 if len(timestamps) > 1 else 0
    missing_hours = 0

    for i in range(1, len(timestamps)):
        gap_hours = (timestamps[i] - timestamps[i - 1]).total_seconds() / 3600
        if gap_hours > 1.5:
            missing_hours += int(gap_hours) - 1

    coverage_pct = (
        (expected_hours - missing_hours) / expected_hours * 100 if expected_hours > 0 else 0
    )

    if coverage_pct < 99.0:
        issues.append(f"Coverage {coverage_pct:.1f}% ({missing_hours} hours missing)")

    if df["timestamp"].n_unique() != len(df):
        issues.append(f"Duplicate timestamps: {len(df) - df['timestamp'].n_unique()}")

    return {
        "symbol": symbol,
        "n_rows": len(df),
        "hours_coverage": expected_hours,
        "missing_hours": missing_hours,
        "coverage_pct": coverage_pct,
        "issues": issues,
        "is_valid": len(issues) == 0,
    }


# %% [markdown]
# ### 添加交易时段特征
#
# 派生日内时点与星期几字段，供下游分析资金费窗口，以及比较周末与工作日成交量。


# %%
def _add_crypto_session_features(df: pl.DataFrame) -> pl.DataFrame:
    """为加密资产数据添加时间特征。"""
    return df.with_columns(
        [
            pl.col("timestamp").dt.hour().alias("hour_utc"),
            pl.col("timestamp").dt.weekday().alias("day_of_week"),
            (pl.col("timestamp").dt.hour() // 8 * 8).alias("funding_window"),
            pl.col("timestamp").dt.date().alias("session_date"),
            (pl.col("timestamp").dt.weekday() >= 5).alias("is_weekend"),
        ]
    )


# %% [markdown]
# ### 处理单个加密合约
#
# 让单个合约依次经过读取、覆盖验证、特征补充和来源标记，返回数据与验证报告字典。


# %%
def _process_crypto_symbol(
    pipeline: "CryptoFundingRatePipeline", symbol: str, start_date: str = "2020-01-01"
) -> dict[str, Any]:
    """让单个加密合约通过流程。"""
    print(f"\n{symbol}:")

    df = pipeline.fetch_ohlcv(symbol, start_date)
    validation = _validate_crypto_coverage(df, symbol)
    print(f"  Rows: {len(df):,}, Coverage: {validation['coverage_pct']:.1f}%")

    if validation["issues"]:
        for issue in validation["issues"]:
            print(f"  [WARN] {issue}")

    df = _add_crypto_session_features(df)
    df = df.with_columns([pl.lit(symbol).alias("symbol"), pl.lit("local").alias("source")])

    pipeline.stats["symbols_processed"] += 1
    pipeline.stats["total_rows"] += len(df)
    pipeline.stats["hours_of_data"] += validation["hours_coverage"]

    return {"symbol": symbol, "data": df, "validation": validation}


# %% [markdown]
# ### 读取加密资产 OHLCV
#
# 从预加载的小时频加密资产 DataFrame 中，筛选指定日期后的单个合约。


# %%
def _fetch_crypto_ohlcv(crypto_data: pl.DataFrame, symbol: str, start_date: str) -> pl.DataFrame:
    """从 `start_date` 起筛选小时频加密资产面板中的单个合约。"""
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    df = crypto_data.filter(
        (pl.col("symbol") == symbol) & (pl.col("timestamp").dt.date() >= start_dt.date())
    ).drop("symbol")
    if df.is_empty():
        raise RuntimeError(f"No crypto data for {symbol} from {start_date}")
    return df


# %% [markdown]
# ### 运行加密资产流程
#
# 遍历加密合约池，使每个合约依次经过读取、验证与特征补充，再打印汇总。


# %%
def _run_crypto_pipeline(
    pipeline: "CryptoFundingRatePipeline",
    symbols: list[str] | None = None,
    start_date: str = "2023-01-01",
) -> dict:
    """为全部合约运行完整加密资产流程。"""
    symbols = symbols or pipeline.UNIVERSE
    print("=" * 60)
    print("Crypto Funding Rate Pipeline")
    print("=" * 60)
    print(f"Universe: {symbols}")

    results = {}
    for symbol in symbols:
        results[symbol] = pipeline.process_symbol(symbol, start_date)

    print("\n" + "-" * 60)
    print(
        f"Summary: {pipeline.stats['symbols_processed']} symbols, "
        f"{pipeline.stats['total_rows']:,} rows"
    )
    return results


# %% [markdown]
# ### 加密资产资金费率流程
#
# 对本地 Parquet 中的小时频加密永续合约数据编排读取、验证与特征补充。


# %%
class CryptoFundingRatePipeline:
    """
    加密资产资金费率策略的数据流程。

    使用本地存储中预先下载的小时频加密资产数据。
    """

    UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    END_DATE = AS_OF_DATE

    def __init__(self, storage_path: Path | None = None):
        """初始化流程。"""
        self.storage_path = storage_path or get_output_dir(2, "crypto_pipeline")
        self.crypto_data = load_crypto_perps(frequency="1h")
        print(f"Loaded {len(self.crypto_data):,} crypto records")
        self.stats = {"symbols_processed": 0, "total_rows": 0, "hours_of_data": 0}

    def fetch_ohlcv(self, symbol: str, start_date: str) -> pl.DataFrame | None:
        """从本地 Parquet 读取 OHLCV。"""
        return _fetch_crypto_ohlcv(self.crypto_data, symbol, start_date)

    def process_symbol(self, symbol: str, start_date: str = "2020-01-01") -> dict[str, Any]:
        """处理单个加密合约。"""
        return _process_crypto_symbol(self, symbol, start_date)

    def run(self, symbols: list[str] | None = None, start_date: str = "2023-01-01") -> dict:
        """运行完整流程。"""
        return _run_crypto_pipeline(self, symbols, start_date)


# %%
# 运行加密资产流程
crypto_pipeline = CryptoFundingRatePipeline()
crypto_results = crypto_pipeline.run(symbols=["BTCUSDT", "ETHUSDT"], start_date="2024-01-01")

# %%
# 可视化加密资产数据模式：价格序列、小时与星期成交量分布
btc_data = crypto_results["BTCUSDT"]["data"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 面板 1：最近 30 天收盘价
recent_data = btc_data.tail(24 * 30)
axes[0].plot(
    recent_data["timestamp"].to_list(),
    recent_data["close"].to_list(),
    linewidth=0.8,
    alpha=0.8,
    color="#2E86AB",
)
axes[0].set_ylabel("Close ($)")
axes[0].set_title("BTCUSDT: last 30 days")
axes[0].tick_params(axis="x", rotation=45)

# 面板 2：按小时统计平均成交量，并突出资金费窗口
hourly_volume = (
    btc_data.group_by("hour_utc").agg(pl.col("volume").mean().alias("avg_volume")).sort("hour_utc")
)
axes[1].bar(
    hourly_volume["hour_utc"].to_list(),
    hourly_volume["avg_volume"].to_list(),
    color="#2E86AB",
    alpha=0.7,
)
for funding_hour in [0, 8, 16]:
    axes[1].axvline(funding_hour, color="red", linestyle="--", alpha=0.5)
axes[1].set_ylabel("Average volume")
axes[1].set_xlabel("Hour (UTC)")
axes[1].set_title("Volume by hour (funding windows in red)")

# 面板 3：按星期统计平均成交量；周末使用红色
daily_volume = (
    btc_data.group_by("day_of_week")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("day_of_week")
)
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
colors = ["#2E86AB"] * 5 + ["#E94F37"] * 2
axes[2].bar(range(7), daily_volume["avg_volume"].to_list(), color=colors, alpha=0.7)
axes[2].set_xticks(range(7))
axes[2].set_xticklabels(days)
axes[2].set_ylabel("Average volume")
axes[2].set_title("Volume by day (weekend in red)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
#
# ## 4. 存储最佳实践
#
# ### 分区 Parquet 存储
#
# 大型数据集应按时间和证券代码分区：
#
# ```
# output/
# └── etf_momentum/
#     ├── year=2024/
#     │   ├── SPY.parquet
#     │   ├── QQQ.parquet
#     │   └── TLT.parquet
#     └── year=2023/
#         └── ...
# ```
#
# **优点**：
# - **分区裁剪**：只读取需要的日期范围；
# - **增量写入**：添加新数据时无需重写全量历史；
# - **并行读取**：可同时处理多个分区。

# %%
# 流程输出路径示例
print("Storage Example:")
print(f"  ETF output: {etf_pipeline.storage_path}")
print(f"  Crypto output: {crypto_pipeline.storage_path}")

# %% [markdown]
# ---
#
# ## 5. 使用 DataManager 简化流程
#
# 上述流程显式展示了每一步。实际使用中，`ml4t-data` 的 `DataManager` 与 `Universe`
# 可以处理大部分样板代码。下方展示使用高层 API 实现 ETF 流程的方法：

# %%
from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.universe import Universe
from ml4t.data.update_manager import GapDetector
from ml4t.data.validation import OHLCVValidator

# 用一行定义股票池，代替硬编码列表
Universe.add_custom("etf_momentum", ["SPY", "QQQ", "IWM", "TLT", "GLD"])
print(f"Universe: {Universe.get('etf_momentum')}")

# 配置带存储的 DataManager，在一个步骤中完成读取、存储与验证
dm_config = StorageConfig(base_path=get_output_dir(2, "dm_pipeline"), compression="zstd")
dm_storage = HiveStorage(config=dm_config)
dm = DataManager(storage=dm_storage, enable_validation=True)

# 读取并存储全部代码
for symbol in Universe.get("etf_momentum"):
    key = dm.load(symbol, "2024-01-01", AS_OF_DATE, provider="yahoo")
    meta = dm.get_metadata(symbol)
    rows = meta.get("row_count", "?") if meta else "?"
    print(f"  {symbol}: {rows} rows → {key}")

# %%
# 执行验证和缺口检查，并与上方手工 `validate_data()` 对照
validator = OHLCVValidator(max_return_threshold=0.5)
gap_detector = GapDetector(exclude_weekends=True)

for symbol in Universe.get("etf_momentum"):
    key = f"equities/daily/{symbol}"
    if dm_storage.exists(key):
        df = dm_storage.read(key).collect()

        result = validator.validate(df)
        gaps = gap_detector.detect_gaps(df, frequency="daily")

        status = "OK" if result.passed else f"{result.error_count} issues"
        gap_status = f"{len(gaps)} gaps" if gaps else "complete"
        print(f"  {symbol}: {len(df)} rows, {status}, {gap_status}")

# %% [markdown]
# DataManager 版本用几行代码替代约 100 行 provider 实例化、数据合并与验证逻辑；底层仍使用
# 相同 provider 和验证器。完整说明见 `17_data_management` 与 `18_incremental_updates`。

# %% [markdown]
# ## 要点
#
# 以下结果概括了通过第 2 章 §2.3 验证与存储栈构造的两条端到端流程。
#
# ### 定量结果
# - **股票拼接（AAPL/MSFT/JPM，1990 年至今）**：每只股票的拼接面板约有 8,800 个日频行，
#   其中 WikiPrices 在 1990 年至 2018-03-27 提供 7,113 至 7,114 行，Yahoo 在
#   2018-03-28 至 2025-01-15 提供 1,711 行；三只股票共 26,474 行。验证器标记 3 个问题，
#   即每只股票各有一个超过五天的缺口，对应 9·11 后纽交所从 2001-09-10 至 09-17 的休市。
#   这是日历日缺口启发式在 2018 年前数据上的预期行为。
# - **股票流程中的 ETF 限制**：案例股票池 SPY/QQQ/IWM/TLT/GLD 均为指数 ETF，
#   **不在** WikiPrices 中。对这些代码运行同一流程时，WikiPrices 返回 0 行，只得到
#   2018-03-28 以后的 Yahoo 数据。多源拼接对个股有实际意义，对这些 ETF 则没有。
# - **加密资产流程（BTCUSDT、ETHUSDT，自 2024-01-01）**：每个合约 17,544 小时，
#   预期全天候窗口覆盖率为 100%，没有重复时间戳。
# - **DataManager 等价实现**：第 5 节以约 20 行代码实现五个代码的 Yahoo 读取、
#   HiveStorage 写入、OHLCVValidator 与 GapDetector 循环，而手工流程约需 150 行。
#
# ### 实务含义
# - **标记数据来源**：`source` 列使 provider 不匹配问题可调试，也降低迁移风险。
# - **验证器必须匹配数据频率**：股票验证器把超过五天的缺口视为异常；加密资产验证器预期
#   每小时都有数据，并拒绝超过 1.5 小时的缺口。
# - **流程稳定后升级为 DataManager**：显式类流程适合教学；生产环境应使用内置存储、验证
#   与股票池管理的高层 API。
#
# **下一步**：`18_data_management` 将深入介绍 `DataManager`、`Universe` 与 `HiveStorage`
# API；`19_incremental_updates` 将说明降低日常刷新成本的缺口检测和更新策略模式。
