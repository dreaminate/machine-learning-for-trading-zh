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
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# 1. 使用 `DataManager` 作为全部数据操作的统一入口；
# 2. 使用 `Universe` 类读取预定义股票池；
# 3. 使用 Hive 分区 Parquet 存储和查询数据；
# 4. 执行增量更新并检测缺口；
# 5. 使用 `ml4t-data` CLI 构造脚本化流程。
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
# ## 环境设置

# %%
"""数据管理：DataManager、Universe、HiveStorage 与增量更新。"""

import logging
import shutil
from datetime import datetime
from pathlib import Path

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

from utils.paths import get_output_dir

# 本 notebook 存储示例的工作目录。运行前清理上次生成的内容，保证示例完全可复现。
STORAGE_DIR = get_output_dir(2, "data_management")
if STORAGE_DIR.exists():
    shutil.rmtree(STORAGE_DIR)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

print(f"Storage directory: {STORAGE_DIR}")


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ---
#
# ## 1. DataManager：统一入口
#
# `DataManager` 用一个接口封装 provider 选择、存储与更新。对比如下：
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
# ### 读取单个代码

# %%
# 不配置存储的 DataManager，只执行读取
dm = DataManager()

# 读取单个代码；股票默认使用 Yahoo Finance
aapl = dm.fetch("AAPL", "2024-01-01", "2024-12-31", provider="yahoo")

print(f"AAPL: {aapl.shape[0]} rows, {aapl.shape[1]} columns")
print(f"Date range: {aapl['timestamp'].min().date()} to {aapl['timestamp'].max().date()}")
print(f"Columns: {aapl.columns}")
aapl.head(3)

# %% [markdown]
# ### 批量读取多个代码
#
# `batch_load` 并行读取多个代码，并返回纵向堆叠的单一 DataFrame。这是全书采用的标准
# 多资产格式。

# %%
# 并行读取五只 ETF
etf_symbols = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
etf_data = dm.batch_load(
    symbols=etf_symbols,
    start="2024-01-01",
    end="2024-12-31",
    provider="yahoo",
    max_workers=4,
)

print(f"Combined: {etf_data.shape[0]:,} rows across {etf_data['symbol'].n_unique()} symbols")

etf_data.group_by("symbol").len().sort("symbol")

# %% [markdown]
# ---
#
# ## 2. Universe：预定义证券代码列表
#
# `ml4t-data` 提供经过维护、会随指数调仓更新的股票池，无需在 YAML 中维护或硬编码列表。

# %%
# 列出可用股票池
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

# %%
# 配合 `DataManager.batch_load_universe` 可一行读取。完整调用会获取 S&P 500 的 503 个代码，
# 示例只使用较小子集。
sp500_sample = dm.batch_load(
    symbols=sp500[:5],
    start="2024-06-01",
    end="2024-12-31",
    provider="yahoo",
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
# ## 3. HiveStorage：分区 Parquet
#
# 对需要反复查询的数据，`ml4t-data` 统一使用 Hive 分区 Parquet。HiveStorage 后端把逻辑 key
# `equities/daily/AAPL` 转换为文件系统安全的目录名，并在其下建立 Hive 风格的年月分区：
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
# ### 配置存储的 DataManager

# %%
# 初始化存储
storage_config = StorageConfig(
    base_path=STORAGE_DIR / "hive_demo",
    compression="zstd",
    partition_granularity="month",
)
storage = HiveStorage(config=storage_config)

# 配置存储后，可使用 load、update 与 metadata 操作
dm_stored = DataManager(storage=storage)

# %% [markdown]
# ### 读取并存储
#
# `DataManager.load()` 在一次调用中从 provider 读取数据并写入 Hive 分区。存储 key 编码
# 资产类别、频率与证券代码。

# %%
symbols = ["AAPL", "MSFT", "GOOGL"]
stored_keys = {}
for symbol in symbols:
    key = dm_stored.load(symbol, "2023-01-01", "2024-12-31", provider="yahoo")
    stored_keys[symbol] = key
    print(f"  Stored {symbol} → key: {key}")

# %% [markdown]
# ### 查询已存储数据

# %%
# 列出存储内容。`storage.list_keys()` 遍历磁盘目录，因此无论元数据文件内容如何，
# 都会报告每个代码。
stored_symbols = sorted(storage.list_keys())
print(f"Symbols in storage: {stored_symbols}")

# 按日期范围读取，只访问匹配的 `month=k` 分区。因此，从两年归档中读取 2024 年数据时，
# I/O 约减少一半。
aapl_2024 = storage.read(
    stored_keys["AAPL"],
    start_date=datetime(2024, 1, 1),
    end_date=datetime(2024, 12, 31),
).collect()
print(f"\nAAPL 2024 only: {len(aapl_2024)} rows (partition-pruned)")
print(f"Date range: {aapl_2024['timestamp'].min().date()} to {aapl_2024['timestamp'].max().date()}")

# %% [markdown]
# ### 元数据

# %%
# 检查已存储代码的元数据
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta:
        print(f"\n{symbol}:")
        for k, v in list(meta.items())[:5]:
            print(f"  {k}: {v}")

# %% [markdown]
# ### 检查分区结构

# %%
# 查看实际文件布局
hive_root = STORAGE_DIR / "hive_demo"
parquet_files = sorted(hive_root.rglob("*.parquet"))
print(f"Total Parquet files: {len(parquet_files)}")
print("\nExample partition paths (first 8):")
for f in parquet_files[:8]:
    rel = f.relative_to(hive_root)
    size_kb = f.stat().st_size / 1024
    print(f"  {rel}  ({size_kb:.1f} KB)")

# %% [markdown]
# ---
#
# ## 4. 增量更新
#
# 核心流程是一次下载历史，此后每天只用新增数据进行**增量更新**。

# %% [markdown]
# ### 更新单个代码

# %%
# `update()` 检查现有存储，只获取新增数据
for symbol in symbols:
    key = dm_stored.update(symbol, lookback_days=7, provider="yahoo")
    print(f"  Updated {symbol} → {key}")

# 验证数据是否已更新到当前状态
for symbol in symbols:
    meta = dm_stored.get_metadata(symbol)
    if meta and "last_updated" in meta:
        print(f"  {symbol} last updated: {meta['last_updated']}")

# %% [markdown]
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
# ### 缺口检测
#
# 回测前必须验证数据完整性。IncrementalUpdater 可以识别缺失交易日。

# %%
from ml4t.data.update_manager import GapDetector

# 设置 `exclude_weekends=True`，避免把周六、周日计为缺口。这里的缓存序列在日历上连续，
# 非交易日会延续前一收盘价，因此检测器不报告缺口。若输入只包含交易日，则所有缺失时段
# 都会被标记，包括节假日。没有交易所日历时，检测器无法区分节假日与真实缺口；日终流程
# 应再配合日历感知检查。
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
# ## 5. 命令行接口
#
# `ml4t-data` 提供用于脚本化流程与 cron 任务的 CLI。主要命令如下：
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
# ### 更新已存储数据
# ```bash
# # 增量更新单个代码，只获取新增数据
# ml4t-data update AAPL --storage-path ./data
#
# # 更新全部已存储代码
# ml4t-data update --all --storage-path ./data
# ```
#
# ### 验证数据质量
# ```bash
# # 对已存储数据运行 OHLCV 验证
# ml4t-data validate ./data/etfs.parquet
# ```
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
# ### 自动每日更新（Cron）
# ```bash
# # 周一至周五，美东时间下午 6 点，即美国市场收盘后执行
# 0 18 * * 1-5 cd ~/ml4t && ml4t-data update --all --storage-path ./data >> logs/update.log 2>&1
# ```

# %% [markdown]
# ---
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
        stored[symbol] = manager.load(symbol, start, end, provider="yahoo")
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
# 在小型股票池上运行流程
pipeline_output = production_pipeline(
    universe_name="etf_momentum",
    start="2024-01-01",
    end="2024-12-31",
    storage_path=STORAGE_DIR / "pipeline_demo",
)

pipeline_output.head()

# %% [markdown]
# 2024 年 ETF 面板中每个代码各有一个验证问题，原因是
# `OHLCVValidator(max_return_threshold=0.5)` 标记了各序列最大的单日变动。这只是合理性
# 检查，并不代表数据错误。验证器负责提出候选项，下游代码决定删除、winsorize 或保留。
# 相关权衡见 §2.6 数据质量部分。

# %% [markdown]
# ---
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
# ### 要点
#
# - **一个入口对接多个 provider。** `DataManager.fetch()` 屏蔽数据来自 Yahoo、Binance、
#   AlgoSeek 还是本地 Hive Parquet；切换 provider 时，用户代码无需改变。
# - **`load()` 缓存优先，`fetch()` provider 优先。** 研究和回测应使用 `load()`，因为它快、
#   可离线、结果确定；只有必须刷新缓存时才使用 `fetch()`。
# - **Universe 是一等对象。** `Universe.SP500` 等对象把代码列表移出 notebook，
#   并在库中进行版本控制。
# - **缺口检测是独立职责。** `GapDetector` 检查已存储数据；缺失交易日会作为明确发现返回，
#   而不是静默变成 null。
# - **CLI 是生产操作入口。** Cron 调用的 `ml4t-data update --all` 与 notebook 演示的是
#   同一条代码路径。
#
# ### 延伸阅读
#
# - **增量更新**：`19_incremental_updates` 详细介绍本 notebook 中的更新策略及调度方法。
# - **存储格式**：`20_storage_benchmark_file` 比较 Parquet、CSV 与 HDF5；
#   `21_storage_benchmark_database` 评测基于 Postgres 的替代方案。
# - **数据质量**：`13_data_quality_framework` 介绍验证与异常检测。
# - **Provider 比较**：`16_provider_comparison` 演示多源获取。
# - **ml4t-data 文档**：[ml4trading.io/docs/data/](https://ml4trading.io/docs/data/)
