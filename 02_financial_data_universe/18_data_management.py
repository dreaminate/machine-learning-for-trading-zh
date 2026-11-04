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
# <a id="data-management-from-download-to-production-pipeline"></a>
#
# # 数据管理：从下载到生产流程
#
# **Docker 镜像**：`ml4t`
#
# **第 2 章：金融数据宇宙**
#
# 前面的 notebook 已完成数据获取与验证。本 notebook 介绍如何使用 `ml4t-data` 的生产功能
# 对数据进行规模化**管理**：
#
# - **DataManager**：获取、存储和更新的统一入口；
# - **Universe**：预定义证券代码列表，例如 S&P 500、NASDAQ 100；
# - **HiveStorage**：使用分区 Parquet 支持快速查询和增量写入；
# - **增量更新**：无需重新下载全部历史即可保持数据新鲜；
# - **CLI**：用于脚本化流程的命令行接口。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# 1. 使用 `DataManager` 作为全部数据操作的统一入口；
# 2. 使用 `Universe` 类读取预定义股票池；
# 3. 使用 Hive 分区 Parquet 存储和查询数据；
# 4. 执行增量更新并检测缺口；
# 5. 使用 `ml4t-data` CLI 构造脚本化流程。
#
# <a id="why-this-matters"></a>
#
# ## 为什么需要数据管理层
#
# 教学示例可以只下载一次，但交易系统需要：
# - **每日更新**：只获取新增数据，速度可达到全量刷新的约 10 倍；
# - **分区存储**：支持快速日期范围查询；
# - **缺口检测**：在回测前确认数据完整；
# - **元数据跟踪**：明确已有数据及其更新时间。
#
# > **ml4t-data 文档**：完整参考见
# > [增量更新指南](https://ml4trading.io/docs/data/user-guide/incremental-updates/)
# > 与[存储指南](https://ml4trading.io/docs/data/user-guide/storage/)。
#
# **前置条件**：已安装 `ml4t-data`，并可联网访问 Yahoo Finance。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""数据管理：DataManager、Universe、HiveStorage 与增量更新。"""

import logging
import shutil
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import structlog

# `ml4t-data` 在每次读取和存储时输出结构化 debug 日志。通过标准库 logging 将级别设为
# WARNING，使 notebook 输出聚焦于示例结果。
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

# 导入 `ml4t-data` 核心组件
from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.universe import Universe

from utils.downloading import update_through_last_complete_bar
from utils.paths import REPO_ROOT, get_output_dir
from utils.style import COLORS, show_plotly_with_alt


def _rel(path):
    """相对于仓库的显示路径，避免在输出中出现机器的绝对路径。"""
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


# 本 notebook 存储示例的工作目录。运行前清理上次生成的内容，保证示例完全可复现。
STORAGE_DIR = get_output_dir(2, "data_management")
if STORAGE_DIR.exists():
    shutil.rmtree(STORAGE_DIR)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

print(f"Storage directory: {_rel(STORAGE_DIR)}")


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# CI 运行时可能需要缩小示例资产池、时间窗口或批处理工作线程数，因此这些参数会单独声明，而不是直接写进调用语句。
# `REBASE_LEVEL` 是下方图表中各序列重新定基后的数值，既用于计算，也会显示在坐标轴标签中。

# %% tags=["parameters"]
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
DEMO_START = "2024-01-01"
DEMO_END = "2024-12-31"
DEMO_PROVIDER = "yahoo"
MAX_WORKERS = 4
STORAGE_SYMBOLS = ["AAPL", "MSFT", "GOOGL"]
DEMO_SYMBOL = STORAGE_SYMBOLS[0]  # 用于演示分区存储的代码
STORAGE_START = "2023-01-01"
STORAGE_END = "2024-12-31"
# 下方读取操作用于演示分区裁剪，因此只读取已存数据中的一个时间窗口，而不是读取全部数据。
READBACK_START = "2024-01-01"
READBACK_END = "2024-12-31"
PIPELINE_UNIVERSE = "etf_momentum"
REBASE_LEVEL = 100.0

# %% [markdown]
# ---
#
# <a id="1-datamanager-the-unified-entry-point"></a>
#
# ## 1. DataManager：统一入口
#
# `DataManager` 通过一个统一接口封装数据源选择、存储和更新操作。对比如下：
#
# ```python
# # 不使用 DataManager，手工调用
# provider = YahooFinanceProvider()
# df = provider.fetch_ohlcv("AAPL", "2024-01-01", "2024-12-31", "daily")
#
# # 使用 DataManager，统一调用
# dm = DataManager()
# df = dm.fetch("AAPL", "2024-01-01", "2024-12-31")
# ```
#
# DataManager 的主要价值体现在批量操作、存储集成与更新流程中。

# %% [markdown]
# <a id="fetch-single-symbol"></a>
#
# ### 读取单个代码

# %%
# 不配置存储的 DataManager，只执行读取
dm = DataManager()

# 获取单个代码（股票数据默认使用 Yahoo Finance）
aapl = dm.fetch(DEMO_SYMBOL, DEMO_START, DEMO_END, provider=DEMO_PROVIDER)

print(f"AAPL: {aapl.shape[0]} rows, {aapl.shape[1]} columns")
print(f"Date range: {aapl['timestamp'].min().date()} to {aapl['timestamp'].max().date()}")
print(f"Columns: {aapl.columns}")
aapl.head(3)

# %% [markdown]
# <a id="batch-fetch-multiple-symbols"></a>
#
# ### 批量读取多个代码
#
# `batch_load` 并行读取多个代码，并返回纵向堆叠的单一 DataFrame。这是全书采用的标准
# 多资产格式。

# %%
# 并行获取 5 只 ETF
etf_symbols = ETF_SYMBOLS
etf_data = dm.batch_load(
    symbols=etf_symbols,
    start=DEMO_START,
    end=DEMO_END,
    provider=DEMO_PROVIDER,
    max_workers=MAX_WORKERS,
)

print(f"Combined: {etf_data.shape[0]:,} rows across {etf_data['symbol'].n_unique()} symbols")

# %% [markdown]
# 行数只能说明调用返回了数据，却不能说明返回的内容是什么。将每条序列都重新定基到首个交易时段的共同水平，可使
# 数据框更易解读；按资产类别而非 ticker 着色，则能体现多资产加载器的价值：三条股票曲线走势接近，而债券和黄金
# 并非如此。跨三个资产类别的批量加载能够展示这种分散情况，单资产加载器则做不到。

# %%
etf_rebased = etf_data.sort("timestamp").with_columns(
    (pl.col("close") / pl.col("close").first().over("symbol") * REBASE_LEVEL).alias("rebased")
)

etf_class = {
    "SPY": "Equities",
    "QQQ": "Equities",
    "IWM": "Equities",
    "TLT": "Long bonds",
    "GLD": "Gold",
}
class_color = {"Equities": COLORS["blue"], "Long bonds": COLORS["copper"], "Gold": COLORS["amber"]}

fig = go.Figure()
seen: set[str] = set()
for sym in etf_symbols:
    s = etf_rebased.filter(pl.col("symbol") == sym)
    cls = etf_class[sym]
    fig.add_trace(
        go.Scatter(
            x=s["timestamp"].to_list(),
            y=s["rebased"].to_list(),
            mode="lines",
            line=dict(color=class_color[cls], width=1.5),
            name=cls,
            legendgroup=cls,
            showlegend=cls not in seen,
            text=sym,
            hovertemplate="%{text}: %{y:.1f}<extra></extra>",
        )
    )
    seen.add(cls)
fig.add_hline(y=REBASE_LEVEL, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
fig.update_layout(
    title="Batch-loaded ETFs, rebased and coloured by asset class",
    xaxis_title="Date",
    yaxis_title=f"Rebased close (first session = {REBASE_LEVEL:.0f})",
    height=420,
    legend_title="Asset class",
)
show_plotly_with_alt(
    fig,
    "Five lines over one year, rebased to a common level at the first session and coloured "
    "in three groups for equities, long bonds and gold, with a dotted reference line at "
    "the rebase level. The three equity lines rise together into the autumn and then "
    "separate, two finishing well above the reference line and one falling back toward "
    "it. The gold line runs highest through the autumn and eases back to join the "
    "equity leaders. The bond line spends almost the whole year below the reference "
    "line and ends furthest below it.",
)

# %% [markdown]
# ---
#
# <a id="2-universe-predefined-symbol-lists"></a>
#
# ## 2. Universe：预定义证券代码列表
#
# `ml4t-data` 提供经过维护、会随指数调仓更新的股票池，无需在 YAML 中维护或硬编码列表。

# %%
print("Available universes:")
for name in Universe.list_universes():
    symbols = Universe.get(name)
    print(f"  {name}: {len(symbols)} symbols")

# %%
# 直接访问股票池
sp500 = Universe.SP500
print(f"\nS&P 500: {len(sp500)} symbols")
print(f"First 10: {sp500[:10]}")
print(f"Last 10:  {sp500[-10:]}")

# %% [markdown]
# 资产池可以直接传给 `batch_load`。完整列表包含整个指数，超出示例所需，因此这里只取其中一个切片。

# %%
sp500_sample = dm.batch_load(
    symbols=sp500[:5],
    start="2024-06-01",
    end="2024-12-31",
    provider=DEMO_PROVIDER,
)
print(
    f"S&P 500 sample: {sp500_sample.shape[0]:,} rows, {sp500_sample['symbol'].n_unique()} symbols"
)

# %%
# 为策略注册自定义股票池
Universe.add_custom("etf_momentum", ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD"])
Universe.add_custom("crypto_arb", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])

print("\nCustom universes registered:")
for name in ["etf_momentum", "crypto_arb"]:
    print(f"  {name}: {Universe.get(name)}")

# %% [markdown]
# ---
#
# <a id="3-hivestorage-partitioned-parquet"></a>
#
# ## 3. HiveStorage：分区 Parquet
#
# 对于需要反复查询的数据，`ml4t-data` 全程使用 Hive 分区 Parquet 作为存储层。HiveStorage 后端会将
# `equities/daily/AAPL` 这样的逻辑键编码为文件系统安全的目录名，并在其下创建 Hive 风格的年、月分区：
#
# ```
# hive_demo/
# ├── .metadata/
# │   └── equities_daily_AAPL.json
# └── equities_daily_AAPL/
#     ├── year=2024/month=1/data.parquet
#     ├── year=2024/month=2/data.parquet
#     └── ...
# ```
#
# **相比平面文件的优点**：
# - **分区裁剪**：查询最近 30 天时只读取一个文件，而不是全部历史；
# - **增量写入**：新增数据可直接追加，无需重写现有分区；
# - **元数据跟踪**：可以知道每个代码的最后更新时间。

# %% [markdown]
# <a id="datamanager-with-storage"></a>
#
# ### 配置存储的 DataManager

# %%
# 初始化存储
storage_config = StorageConfig(
    base_path=STORAGE_DIR / "hive_demo",
    compression="zstd",
    partition_granularity="month",
)
storage = HiveStorage(config=storage_config)

# 为同一个 DataManager 提供存储后端后，即可使用加载、更新和元数据操作。
dm_stored = DataManager(storage=storage)

# %% [markdown]
# <a id="load-and-store"></a>
#
# ### 读取并存储
#
# `DataManager.load()` 在一次调用中从数据供应商获取数据并写入 Hive 分区。存储键编码
# 资产类别、频率与证券代码。

# %%
symbols = STORAGE_SYMBOLS
stored_keys = {}
for symbol in symbols:
    key = dm_stored.load(symbol, STORAGE_START, STORAGE_END, provider=DEMO_PROVIDER)
    stored_keys[symbol] = key
    print(f"  Stored {symbol} → key: {key}")

# %% [markdown]
# <a id="query-stored-data"></a>
#
# ### 查询已存储数据

# %% [markdown]
# `storage.list_keys()` 会遍历磁盘上的目录结构，而不是读取清单文件，因此即使元数据文件缺失或过时，也能报告实际
# 存储的内容。
#
# 下方读取请求指定了日期范围，只有与该范围重叠的分区才会打开。从两年数据中读取一年，大约只会访问一半文件。

# %%
stored_symbols = sorted(storage.list_keys())
print(f"Symbols in storage: {stored_symbols}")
aapl_2024 = storage.read(
    stored_keys[DEMO_SYMBOL],
    start_date=datetime.strptime(READBACK_START, "%Y-%m-%d"),
    end_date=datetime.strptime(READBACK_END, "%Y-%m-%d"),
).collect()
print(
    f"\n{DEMO_SYMBOL} {READBACK_START} to {READBACK_END}: "
    f"{len(aapl_2024)} rows out of {STORAGE_START} to {STORAGE_END} stored (partition-pruned)"
)
print(f"Date range: {aapl_2024['timestamp'].min().date()} to {aapl_2024['timestamp'].max().date()}")

# %% [markdown]
# <a id="metadata"></a>
#
# ### 元数据

# %%
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta:
        print(f"\n{symbol}:")
        for k, v in list(meta.items())[:5]:
            print(f"  {k}: {v}")

# %% [markdown]
# <a id="inspect-partition-structure"></a>
#
# ### 检查分区结构

# %% [markdown]
# 目录名无法从外部直接推算：逻辑键经过编码以确保文件系统安全，每次写入都会提交到新的版本目录，因此写入失败时
# 不会留下可见的半成品分区。因此，调用方应使用 `partitions()` 查询存储实际写入了什么，而不是自行猜测路径并列出
# 目录。

# %%
for symbol in symbols:
    parts = storage.partitions(stored_keys[symbol])
    print(f"{symbol}: {len(parts)} partitions, {sum(p.size_bytes for p in parts) / 1024:.1f} KB")

print("\nAAPL partitions (first 8):")
for part in storage.partitions(stored_keys[DEMO_SYMBOL])[:8]:
    print(f"  {part.label}  ({part.size_bytes / 1024:.1f} KB)")

# %% [markdown]
# 两年数据会按日历月分别保存为 Parquet 文件，这由上方的 `partition_granularity="month"` 设置决定。由此有两点
# 特性，下图会同时展示。日期范围查询只读取与其重叠的月份，因此上方打印的分区裁剪读取只访问了部分文件。增量更新
# 只需写入一个新文件，无需重写任何已有文件，因为已经结束的月份不会再变化。
#
# 文件大小近乎均匀，这是上述设计的直接结果：每个月的交易日数量大致相同，因此没有任何分区大到会主导读取操作。

# %%
aapl_sizes = pl.DataFrame(
    [
        {"period": part.label, "size_kb": part.size_bytes / 1024}
        for part in storage.partitions(stored_keys[DEMO_SYMBOL])
    ]
)

fig = go.Figure(
    go.Bar(
        x=aapl_sizes["period"].to_list(),
        y=aapl_sizes["size_kb"].to_list(),
        marker_color=COLORS["blue"],
    )
)
fig.update_layout(
    title=f"{DEMO_SYMBOL} Hive partitions, one per month",
    xaxis_title="Partition (year-month)",
    yaxis_title="Partition size (KB)",
    height=420,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "A bar per calendar month showing the size in kilobytes of that month's Parquet "
    "partition. The bars are of similar height across the whole span, with small "
    "variation and no month standing out.",
)

# %% [markdown]
# ---
#
# <a id="4-incremental-updates"></a>
#
# ## 4. 增量更新
#
# 核心流程是一次下载历史，此后每天只用新增数据进行**增量更新**。

# %% [markdown]
# <a id="update-a-symbol"></a>
#
# ### 更新单个代码
#
# 增量数据是从最后一个已存储 bar 之后到供应商实际发布的最新 bar 为止的所有内容。这个上界不可省略：Yahoo 会返回
# 当前交易日的一行数据，成交量仍在累计，而 open/high/low/close 尚未生成；供应商会拒绝价格为空的 bar。
# `DataManager.update()` 会获取到 `datetime.now()`，所以每个交易日都会请求这行数据。`update_through_last_complete_bar`
# 也会请求相同增量，但会逐日向前回退以寻找可用窗口，而不是直接计算结束日期，因为供应商有时会拒绝尚未完成的窗口。
# 这一占位行通常会在收盘后数小时内变为完整数据，有时则不会。窗口被拒绝时会记录 error 级别日志，因此出现错误日志
# 后又打印行数，说明回退机制正在工作，而非更新失败。

# %%
# 获取最后一个已存储 bar 之后、直至最近完整交易时段的所有 bar。
for symbol in symbols:
    rows = update_through_last_complete_bar(
        dm_stored, storage, symbol, provider=DEMO_PROVIDER, lookback_days=7
    )
    print(f"  Updated {symbol} → {rows} rows")

# 验证数据是否已更新到当前状态
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta and "last_updated" in meta:
        print(f"  {symbol} last updated: {meta['last_updated']}")

# %% [markdown]
# <a id="understanding-update-strategies"></a>
#
# ### 理解更新策略
#
# `ml4t-data` 支持四种更新策略：
#
# | 策略 | 行为 | 用途 |
# |----------|----------|----------|
# | `INCREMENTAL` | 只获取最后存储时间戳之后的数据 | 每日更新，默认策略 |
# | `APPEND_ONLY` | 从不修改已有行 | 审计安全归档 |
# | `FULL_REFRESH` | 替换该代码全部数据 | 数据损坏后恢复 |
# | `BACKFILL` | 填补历史数据缺口 | 修复缺失区间 |
#
# 默认 `INCREMENTAL` 适合多数流程，`DataManager.update()` 会自动使用。

# %% [markdown]
# <a id="gap-detection"></a>
#
# ### 缺口检测
#
# `exclude_weekends=True` 会将周六和周日排除在缺口之外；如果未显式提供交易日历，这是检测器唯一能推断的日历信息。
#
# 因此，检测结果取决于输入序列的形式，而两种形式会得到相反答案。这里的缓存序列按日历日期密集存储：每个非交易日
# 都沿用前一日收盘价，因此没有缺失值可检测，检测器也不会报告缺口。如果数据流只保留交易日，检测器就会把每个假日
# 都标记为缺口，因为没有交易所日历时，假日休市和数据中断表现为相同的缺失。两种检测结果都不一定错误，但单独任何
# 一种都不能证明覆盖范围完整。
#
# 回测前应验证数据完整性。IncrementalUpdater 可以检测缺失的交易日。

# %%
from ml4t.data.update_manager import GapDetector

gap_detector = GapDetector(exclude_weekends=True)

for symbol, key in stored_keys.items():
    df = storage.read(key).collect()
    gaps = gap_detector.detect_gaps(df, frequency="daily")
    if gaps:
        print(f"{symbol}: {len(gaps)} gap(s) detected")
        for gap in gaps[:3]:
            print(f"  {gap['start'].date()} to {gap['end'].date()} ({gap['size_days']} days)")
    else:
        print(f"{symbol}: No gaps (complete)")

# %% [markdown]
# ---
#
# <a id="5-command-line-interface"></a>
#
# ## 5. 命令行接口
#
# `ml4t-data` 提供用于脚本化流程与 cron 任务的 CLI。主要命令如下：
#
# <a id="fetch-data"></a>
#
# ### 获取数据
# ```bash
# # 单个代码
# ml4t-data fetch AAPL --start 2024-01-01 --end 2024-12-31
#
# # 多个代码
# ml4t-data fetch SPY QQQ IWM TLT --provider yahoo --output data/etfs.parquet
# ```
#
# <a id="update-stored-data"></a>
#
# ### 更新已存储数据
# ```bash
# # 增量更新单个代码，只获取新增数据
# ml4t-data update AAPL --storage-path ./data
#
# # 更新全部已存储代码
# ml4t-data update --all --storage-path ./data
# ```
#
# <a id="validate-data-quality"></a>
#
# ### 验证数据质量
# ```bash
# # 对已存储数据运行 OHLCV 验证
# ml4t-data validate ./data/etfs.parquet
# ```
#
# <a id="list-available-data"></a>
#
# ### 列出可用数据
# ```bash
# # 列出存储中的代码
# ml4t-data list --storage-path ./data
#
# # 列出可用 provider
# ml4t-data info --providers
# ```
#
# <a id="automated-daily-updates-cron"></a>
#
# ### 自动每日更新（Cron）
# ```bash
# # 周一至周五，美东时间下午 6 点，即美国市场收盘后执行
# 0 18 * * 1-5 cd ~/ml4t && ml4t-data update --all --storage-path ./data >> logs/update.log 2>&1
# ```

# %% [markdown]
# ---
#
# <a id="6-putting-it-together-production-data-pipeline"></a>
#
# ## 6. 组合为生产数据流程
#
# 下方组合前述内容，形成完整流程；本书 `data/download_all.py` 编排器采用相同模式。


# %%
def production_pipeline(
    universe_name: str,
    start: str,
    end: str,
    storage_path: Path,
) -> pl.DataFrame:
    """为指定股票池获取、存储并验证数据，再组装为纵向堆叠的 DataFrame。

    `data/download_all.py` 对每个资产类别都采用相同模式，只有股票池和 provider 不同。
    """
    from ml4t.data.validation import OHLCVValidator

    symbols = Universe.get(universe_name)
    print(f"Universe '{universe_name}': {len(symbols)} symbols")

    config = StorageConfig(base_path=storage_path, compression="zstd")
    store = HiveStorage(config=config)
    manager = DataManager(storage=store, enable_validation=True)

    stored = {}
    for symbol in symbols:
        stored[symbol] = manager.load(symbol, start, end, provider=DEMO_PROVIDER)
    print(f"Fetched: {len(stored)} symbols")

    validator = OHLCVValidator(max_return_threshold=0.5)
    issues = 0
    for symbol, key in stored.items():
        df = store.read(key).collect()
        result = validator.validate(df)
        if not result.passed:
            issues += result.error_count
            print(f"  {symbol}: {result.error_count} validation issues")
    print(f"Validated: {issues} total issue(s) across {len(stored)} symbols")

    frames = [
        store.read(key).collect().with_columns(pl.lit(symbol).alias("symbol"))
        for symbol, key in stored.items()
    ]
    combined = pl.concat(frames)
    print(f"Result: {combined.shape[0]:,} rows, {combined['symbol'].n_unique()} symbols")
    return combined


# %%
pipeline_output = production_pipeline(
    universe_name=PIPELINE_UNIVERSE,
    start=DEMO_START,
    end=DEMO_END,
    storage_path=STORAGE_DIR / "pipeline_demo",
)

pipeline_output.head()

# %% [markdown]
# 上方打印的问题数来自极端收益检查触发，并不意味着数据损坏。验证器设置了最大日变动阈值；对一年期 ETF 面板而言，
# 每条序列的最大变动都会被标记。这说明检查正常工作：它提供待调查候选项，但不会判断其中哪些是真正缺陷。
#
# 如何处理候选项是另一个步骤，应放在拥有足够上下文的下游环节。`13_data_quality_framework` 会将这类标记与同一
# 文件中的公司行动列进行对照评估；这正是候选列表与缺陷列表之间的区别。

# %% [markdown]
# ---
#
# <a id="summary"></a>
#
# ## 总结
#
# | 组件 | 用途 | 主要方法 |
# |-----------|---------|------------|
# | **DataManager** | 统一入口 | `fetch()`、`batch_load()`、`load()`、`update()` |
# | **Universe** | 预定义证券代码列表 | `Universe.SP500`、`Universe.get("nasdaq100")` |
# | **HiveStorage** | 分区 Parquet | `read()`、`write()`、分区裁剪 |
# | **GapDetector** | 检测时间序列缺口 | `detect_gaps()`、`detect_gaps_in_storage()` |
# | **CLI** | 脚本化流程与 cron | `ml4t-data fetch`、`ml4t-data update` |
#
# <a id="the-ml4t-data-workflow"></a>
#
# ### ml4t-data 工作流
#
# ```
# 1. 首次读取：dm.load("AAPL", "2020-01-01", "2024-12-31")
# 2. 每日更新：dm.update("AAPL", lookback_days=7)
# 3. 缺口检查：gap_detector.detect_gaps(df, frequency="daily")
# 4. 批量读取：dm.batch_load_universe("sp500", start, end)
# 5. 自动化：cron + ml4t-data update --all
# ```
#
# <a id="key-takeaways"></a>
#
# ### 要点
#
# - **一个入口对接多个数据供应商。** `DataManager.fetch()` 屏蔽数据来自 Yahoo、Binance、
#   AlgoSeek 还是本地 Hive Parquet；切换数据供应商时，用户代码无需改变。
# - **`load()` 缓存优先，`fetch()` 供应商优先。** 研究和回测应使用 `load()`，因为它快、
#   可离线、结果确定；只有必须刷新缓存时才使用 `fetch()`。
# - **Universe 是一等对象。** `Universe.SP500` 等对象把代码列表移出 Notebook，
#   并在库中进行版本控制。
# - **缺口检测是独立职责。** `GapDetector` 检查已存储数据；缺失交易日会作为明确发现返回，
#   而不是静默变成 null。
# - **CLI 是生产操作入口。** Cron 调用的 `ml4t-data update --all` 与 Notebook 演示的是
#   同一条代码路径。
#
# <a id="further-reading"></a>
#
# ### 延伸阅读
#
# - **增量更新**：`19_incremental_updates` 详细介绍本 notebook 中的更新策略及调度方法。
# - **存储格式**：`20_storage_benchmark_file` 比较 Parquet、CSV 与 HDF5；
#   `21_storage_benchmark_database` 评测基于 Postgres 的替代方案。
# - **数据质量**：`13_data_quality_framework` 介绍验证与异常检测。
# - **Provider 比较**：`16_provider_comparison` 演示多源获取。
# - **ml4t-data 文档**：[ml4trading.io/docs/data/](https://ml4trading.io/docs/data/)
