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
# <a id="complete-data-pipeline-multi-source-acquisition-to-ml-ready-data"></a>
#
# # 完整数据流水线：从多源获取到机器学习就绪数据
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 将本章各组件——多供应商数据获取、OHLC 验证、来源标记和高效存储——整合为两条端到端流水线：一条股票流水线将
# WikiPrices（1990—2018 年）与 Yahoo（2018 年至今）拼接，另一条加密资产流水线使用本地 Binance 永续合约小时
# 面板。本 Notebook 还会展示如何用少量代码通过 `ml4t.data.DataManager` 完成相同工作。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 构建多源股票数据流水线，并在每个边界进行验证。
# - 检测 24/7 加密资产数据的覆盖缺口，并添加交易时段特征。
# - 为每一行标记数据来源，使多源数据可审计。
# - 使用 `ml4t.data` 提供的 `DataManager` + `Universe` + `HiveStorage` 高层 API 替代显式流水线。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 2 章 §2.3（多源拼接与生产流水线）。流水线输出供 ETF 和加密货币永续合约案例研究使用。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH/equities/market/us_equities/us_equities.parquet` 下已有 WikiPrices Parquet 文件。
# - 可通过 `data.load_crypto_perps` 读取加密永续合约小时频 Parquet。
# - 能够实时访问 YahooFinance；股票流程用它获取 2018 年至今的数据，与
#   `16_provider_comparison` 采用相同约定。
#
# <a id="note-on-universe-choice"></a>
#
# ## 股票池选择说明
# WikiPrices 覆盖约 3,200 只美国个股，时间为 1962—2018 年，但**不包含**指数 ETF。
# 因此，下方股票流程以 AAPL、MSFT、JPM 三只大盘股为示例，使 WikiPrices 与 Yahoo
# 的拼接具有实际意义。ETF 轮动案例自 2008 年起只使用 Yahoo，见 `case_studies/etfs/`。

# %%
"""完整数据流水线：从多源获取到机器学习就绪数据。"""

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from ml4t.data.providers import WikiPricesProvider, YahooFinanceProvider

from data import load_crypto_perps
from utils import DATA_DIR
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# `AS_OF_DATE` 固定所有时间窗口的右端点，使不同版本图书的输出保持稳定，而不会随实际日期变化。
#
# `WIKI_END_DATE` 是拼接边界。WikiPrices 数据流在该日期停止，因此拼接时会按它筛选，图中也会绘制该边界。这里
# 只声明一次，而不在三个使用它的地方分别重复。
#
# 两个缺口阈值体现的是性质差异，而非程度差异：股票市场会在周末和假日休市，永续期货市场则完全不休市。因此，
# 相同长度的间隔在一个面板中可能是正常周末，在另一个面板中却代表数据中断。

# %% tags=["parameters"]
AS_OF_DATE = "2025-01-15"
WIKI_END_DATE = "2018-03-27"  # WikiPrices 数据流最后发布数据的日期
OVERLAP_START = "2018-03-01"  # 近期数据从该日期开始，以便两个数据源日期重叠

EQUITY_SYMBOLS = ["AAPL", "MSFT", "JPM"]
EQUITY_START = "1990-01-01"
EQUITY_MAX_GAP_DAYS = 5  # 长于任何假日周末造成的间隔

CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
CRYPTO_START = "2024-01-01"
CRYPTO_MAX_GAP_HOURS = 1.5  # 24/7 小时面板不应出现超过一个 bar 的缺口
FUNDING_HOURS_UTC = [0, 8, 16]
RECENT_DAYS = 30  # 加密资产首个面板使用的时间窗口

# %%
print(f"Data path: {display_path(DATA_DIR)}")

# %% [markdown]
# ---
#
# <a id="1-pipeline-architecture"></a>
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
# 1. **供应商独立**：编排层不应依赖每行数据的具体来源；
# 2. **边界验证**：每个输入与输出点都检查 OHLC 不变量、缺口阈值和重复时间戳；
# 3. **来源归因**：每行都包含 `source` 列，便于下游调试；
# 4. **增量更新**：重复运行只获取新增数据，第 5 节 `DataManager` API 会透明处理。

# %% [markdown]
# ---
#
# <a id="2-equity-pipeline"></a>
#
# ## 2. 股票数据流水线
#
# <a id="the-seam-needs-a-rescale-not-just-a-filter"></a>
#
# ### 拼接边界需要重新缩放，而不只是筛选
#
# 拼接边界上有两点需要协调，第一点属于机械问题。两个供应商对时区的处理不同——一个使用无时区时间戳，另一个使用
# UTC 时区时间戳——因此直接拼接会报错，而不会静默混合两种时钟。这种报错是正确的，但仍需解决：两边都是 UTC 日频
# bar，因此统一转换到 UTC 并移除时区标记，可将它们置于同一时钟上，且不会移动任何数据。
#
# 两个数据流都提供调整后价格，但调整时纳入的事件范围不同。WikiPrices 只会对其覆盖窗口内发生的拆股进行前复权，
# 而其覆盖窗口于 2018 年结束。Yahoo 则会追溯调整截至今天发生的所有拆股，包括 2018 年之后的拆股——例如 Apple
# 在 2020 年进行的 1 拆 4。若只在边界处筛选两边数据并直接拼接，价格序列就会出现阶跃；该阶跃反映的是公司行动，
# 而非市场价格变动。
#
# 修复只需要一个比例，但比例的测量位置比看起来更重要。两边价格都已进行分红调整，因此在*两个*数据流都有报价的
# 日期，收盘价之比只反映复权口径差异。如果改为跨边界计算比例——用最后一个历史收盘价除以第一个近期收盘价——
# 就会比较两个不同日期的价格，使期间市场变动也进入调整因子。这会把拼接边界处的收益变为零，并将同一变动带入
# 缩放后的成交量。
#
# 因此，近期数据从边界之前的 `OVERLAP_START` 开始获取，只为确保两个数据流有重叠日期可供测量；调整因子取自双方
# 最后一个共同报价日，拼接时再删除历史数据侧的重叠行。成交量按相反方向缩放——1 拆 4 会使价格降为四分之一、
# 股数增为四倍——因此历史成交量要除以同一调整比例。
#
# 合并步骤会确认重叠区间非空，因为如果获取窗口没有重叠，调整因子就无法计算，缩放步骤会被静默跳过；结果看起来
# 会与“不需要缩放的拼接”完全相同。
#
# <a id="requirements"></a>
#
# ### 要求
#
# - **股票池**：AAPL、MSFT、JPM。三者具有完整 WikiPrices 覆盖；SPY 一类 ETF 在此只有
#   Yahoo 数据。
# - **历史**：1990 年至今，约 35 年。
# - **频率**：日频。
# - **复权**：拆股与分红总收益复权。


# %% [markdown]
# <a id="combine-multi-source-data"></a>
#
# ### 合并多源数据
#
# Wiki Prices 截止于 2018-03-27，之后由 Yahoo Finance 接续。该函数在边界处拼接两个
# 数据源，并为每行标记来源，便于下游审计。


# %%
def _naive_utc(df: pl.DataFrame, column: str = "timestamp") -> pl.DataFrame:
    """将 `column` 统一到 UTC 时钟，并移除时区标记。

    对无时区时间戳，按其已经是 UTC 处理；对带 UTC 时区的时间戳，则先转换再移除时区。两种情况下都不会移动时间，
    处理后即可将两个数据框拼接。
    """
    if df[column].dtype.time_zone is None:
        return df
    return df.with_columns(pl.col(column).dt.convert_time_zone("UTC").dt.replace_time_zone(None))


def _combine_pipeline_sources(
    historical: pl.DataFrame | None,
    recent: pl.DataFrame | None,
    symbol: str,
    wiki_end: str = WIKI_END_DATE,
) -> pl.DataFrame:
    """在 provider 边界处合并 Wiki Prices 与 Yahoo Finance 数据。"""
    if historical is None and recent is None:
        raise ValueError(f"No data available for {symbol}")

    if historical is None:
        return _naive_utc(recent).with_columns(pl.lit("yahoo").alias("source"))

    if recent is None:
        return _naive_utc(historical).with_columns(pl.lit("wiki").alias("source"))

    historical = _naive_utc(historical)
    recent = _naive_utc(recent)

    wiki_end_dt = datetime.strptime(wiki_end, "%Y-%m-%d").date()

    # 调整因子取自双方共同日期；为何不能跨边界计算，见上方 Markdown 说明。
    overlap = (
        historical.select(pl.col("timestamp").dt.date().alias("day"), pl.col("close"))
        .join(
            recent.select(pl.col("timestamp").dt.date().alias("day"), pl.col("close")),
            on="day",
            suffix="_recent",
        )
        .sort("day")
    )
    if not overlap.height:
        raise ValueError(
            f"{symbol}: the two legs share no date, so the adjustment factor cannot be "
            "measured. Fetch the recent leg from before the seam."
        )
    wiki_close = overlap["close"][-1]
    yahoo_close = overlap["close_recent"][-1]
    if not (wiki_close and wiki_close > 0 and yahoo_close and yahoo_close > 0):
        raise ValueError(f"{symbol}: a close of zero or null on the shared date")
    scale = yahoo_close / wiki_close

    historical = historical.filter(pl.col("timestamp").dt.date() <= wiki_end_dt)
    recent = recent.filter(pl.col("timestamp").dt.date() > wiki_end_dt)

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
# <a id="validate-pipeline-data"></a>
#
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

    if max_gap_days > EQUITY_MAX_GAP_DAYS:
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
# <a id="fetch-historical-data-from-wiki-prices"></a>
#
# ### 从 Wiki Prices 读取历史数据
#
# 从 Wiki Prices Parquet 读取复权 OHLCV，并自动适配磁盘文件使用的 `symbol`、`asset`
# 或 `ticker` 字段结构。


# %%
def _fetch_wiki_historical(
    wiki_path: Path, symbol: str, start_date: str, end_date: str
) -> pl.DataFrame | None:
    """自动识别字段结构，并从 Wiki Prices Parquet 读取历史数据。"""
    schema = set(pl.scan_parquet(wiki_path).collect_schema().names())
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    # 根据磁盘字段结构确定实体列和时间列名称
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
# <a id="process-a-single-etf-symbol"></a>
#
# ### 处理单个股票代码
#
# 让单个代码依次经过读取、合并、验证和来源标记，返回数据与验证报告字典。


# %%
def _process_etf_symbol(
    pipeline: "ETFMomentumPipeline", symbol: str, start_date: str = EQUITY_START
) -> dict[str, Any]:
    """让单个代码通过完整流程。"""
    print(f"\n{symbol}:")

    # 阶段 1：读取
    historical = pipeline.fetch_historical(symbol, start_date)
    # 近期数据应从足够早的日期开始，以便与历史数据重叠。重叠日期用于测量缩放因子；没有重叠就无法确定该因子。
    recent = pipeline.fetch_recent(symbol, OVERLAP_START)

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
# <a id="run-etf-pipeline"></a>
#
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
# <a id="etf-momentum-pipeline"></a>
#
# ### ETF 动量流程
#
# 为每个代码编排 Wiki Prices + Yahoo Finance 多源读取、数据合并、验证与元数据标记。


# %%
class ETFMomentumPipeline:
    """股票流程：合并 1962—2018 年 WikiPrices 与 2018 年至今的 Yahoo Finance。

    WikiPrices 不包含指数 ETF，因此示例股票池使用个股。本书 ETF 轮动案例自 2008 年起
    只使用 Yahoo 数据，见 `case_studies/etfs/`。
    """

    UNIVERSE = EQUITY_SYMBOLS
    SEAM = WIKI_END_DATE  # 类中保留对已声明拼接边界的引用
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
        return _fetch_wiki_historical(self.wiki_path, symbol, start_date, self.SEAM)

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
        return _combine_pipeline_sources(historical, recent, symbol, self.SEAM)

    def process_symbol(self, symbol: str, start_date: str = EQUITY_START) -> dict[str, Any]:
        """让单个标的经过完整的数据处理流程。"""
        return _process_etf_symbol(self, symbol, start_date)

    def run(self, symbols: list[str] | None = None) -> dict[str, Any]:
        """为全部代码运行完整流程。"""
        return _run_etf_pipeline(self, symbols)


# %%
# 在示例股票池上运行股票流程
etf_pipeline = ETFMomentumPipeline()
etf_results = etf_pipeline.run()

# %%
# 可视化拼接后的数据——每个标的一个面板
fig, axes = plt.subplots(
    1, len(etf_results), figsize=(6 * len(etf_results), 5), constrained_layout=True, squeeze=False
)
for ax, (symbol, result) in zip(axes[0], etf_results.items(), strict=True):
    df = result["data"]
    for source, color in [("wiki", COLORS["blue"]), ("yahoo", COLORS["amber"])]:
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
        datetime.strptime(WIKI_END_DATE, "%Y-%m-%d"),
        color=COLORS["copper"],
        linestyle="--",
        alpha=0.7,
        label="Source transition",
    )
    ax.set_title(f"{symbol}: close, coloured by source")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close ($)")
    ax.legend(loc="upper left")
    ax.set_yscale("log")
show_with_alt(
    fig,
    "Three panels side by side, one per symbol, each showing a daily close on a logarithmic "
    "axis over three decades in two colours for the two sources, with a dashed vertical line "
    "at the source transition. In every panel the two coloured segments meet at that line "
    "with no visible step, and each series rises across the window.",
)

# %% [markdown]
# ---
#
# <a id="3-case-study-2-crypto-funding-rate-pipeline"></a>
#
# ## 3. 案例 2：加密资产资金费率流程
#
# <a id="requirements-1"></a>
#
# ### 要求
#
# - **合约池**：BTCUSDT、ETHUSDT 永续合约；
# - **历史**：2020 年至今；
# - **频率**：小时频 OHLCV；
# - **覆盖**：全年无休，没有固定交易时段。


# %% [markdown]
# <a id="validate-247-coverage"></a>
#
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
        if gap_hours > CRYPTO_MAX_GAP_HOURS:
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
# <a id="add-session-features"></a>
#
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
# <a id="process-a-single-crypto-symbol"></a>
#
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
# <a id="fetch-crypto-ohlcv"></a>
#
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
# <a id="run-crypto-pipeline"></a>
#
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
# <a id="crypto-funding-rate-pipeline"></a>
#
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
crypto_results = crypto_pipeline.run(symbols=CRYPTO_SYMBOLS, start_date=CRYPTO_START)

# %%
# 可视化加密资产数据模式：价格序列、小时与星期成交量分布
btc_data = crypto_results["BTCUSDT"]["data"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

# 面板 1：最近 30 天收盘价
recent_data = btc_data.tail(24 * RECENT_DAYS)
axes[0].plot(
    recent_data["timestamp"].to_list(),
    recent_data["close"].to_list(),
    linewidth=0.8,
    alpha=0.8,
    color=COLORS["blue"],
)
axes[0].set_ylabel("Close ($)")
axes[0].set_title(f"{CRYPTO_SYMBOLS[0]}: last {RECENT_DAYS} days")
axes[0].tick_params(axis="x", rotation=45)

# 面板 2：按小时统计平均成交量，并突出资金费窗口
hourly_volume = (
    btc_data.group_by("hour_utc").agg(pl.col("volume").mean().alias("avg_volume")).sort("hour_utc")
)
axes[1].bar(
    hourly_volume["hour_utc"].to_list(),
    hourly_volume["avg_volume"].to_list(),
    color=COLORS["blue"],
    alpha=0.7,
)
for funding_hour in FUNDING_HOURS_UTC:
    axes[1].axvline(funding_hour, color=COLORS["copper"], linestyle="--", alpha=0.7)
axes[1].set_ylabel("Average volume")
axes[1].set_xlabel("Hour (UTC)")
axes[1].set_title("Average volume by hour, funding hours marked")

# 面板 3：按星期统计平均成交量；周末使用红色
daily_volume = (
    btc_data.group_by("day_of_week")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("day_of_week")
)
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
colors = [COLORS["blue"]] * 5 + [COLORS["copper"]] * 2
axes[2].bar(range(7), daily_volume["avg_volume"].to_list(), color=colors, alpha=0.7)
axes[2].set_xticks(range(7))
axes[2].set_xticklabels(days)
axes[2].set_ylabel("Average volume")
axes[2].set_title("Average volume by weekday")

show_with_alt(
    fig,
    "Three panels. The left is an hourly price line over the most recent month. The middle "
    "is a bar per hour of the day showing average volume, with dashed vertical lines at the "
    "three funding hours; the bars vary across the day without an obvious peak at those "
    "lines. The right is a bar per weekday in two colours for weekdays and weekend, with "
    "the two weekend bars shorter than the five weekday bars.",
)

# %% [markdown]
# ---
#
# <a id="4-storage-best-practices"></a>
#
# ## 4. 存储最佳实践
#
# <a id="partitioned-parquet-storage"></a>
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
print(f"  ETF output: {display_path(etf_pipeline.storage_path)}")
print(f"  Crypto output: {display_path(crypto_pipeline.storage_path)}")

# %% [markdown]
# ---
#
# <a id="5-simplifying-with-datamanager"></a>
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
# DataManager 版本用几行代码替代约 100 行数据供应商实例化、数据合并与验证逻辑；底层仍使用
# 相同的数据供应商和验证器。完整说明见 `17_data_management` 与 `18_incremental_updates`。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **拼接处理针对的是两种复权口径，而不只是两个日期区间。** 若只在边界处筛选并拼接两个数据流，在旧数据流停止后
#    发生的公司行动会造成价格阶跃，因为旧数据流无法追溯调整它从未见过的事件。两边都已按分红调整，因此只需在拼接
#    边界应用一个比例即可消除口径差异；成交量则乘以该比例的倒数。
#
# 2. **为每行标记数据来源。** `source` 列可以让上图中的拼接边界可见，便于排查供应商差异，也便于回滚数据迁移；
#    代价只是增加一列。
#
# 3. **验证器必须匹配被验证数据的频率。** 股票流水线将多日间隔视为异常，加密资产流水线则将超过一个 bar 周期的
#    间隔视为异常，因为股票市场会休市，而永续期货市场不会。若将一方的阈值用于另一面板，就会把正常日历间隔误报为
#    故障，或漏掉所有数据中断。
#
# 4. **股票验证器发现的缺口来自交易日历，但验证器本身无法判断这一点。** 每个标的被标记的间隔都是同一次市场休市，
#    这是 2001 年 9 月的市场事实，而非数据流故障。缺口检测器只能定位不连续；要判断原因，还需要交易日历。
#
# 5. **流水线稳定后再升级到 `DataManager`。** 上面的显式类用于展示高层 API 内部执行的操作。第 5 节会通过该 API
#    重现相同流程，而生产环境中的实现路径更短。
#
# **下一步**：`18_data_management` 会深入介绍 `DataManager`、`Universe` 和 `HiveStorage` API；
# `19_incremental_updates` 会展示如何结合缺口检测与更新策略，以低成本完成每日刷新。
