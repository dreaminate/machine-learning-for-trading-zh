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
# # 增量更新：保持市场数据新鲜
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：完整展示更新生命周期，包括首次读取、每日增量、缺口检测和小型健康面板，
# 使 `data/download_all.py --update` 执行的同一流程端到端可见。
#
# **学习目标**：
# 1. 比较全量刷新与增量更新成本；
# 2. 使用 `DataManager.update(..., fill_gaps=False)` 执行每日增量，并理解默认
#    `fill_gaps=True` 为什么不适合 OHLCV；
# 3. 使用 `GapDetector(exclude_weekends=True)` 验证完整性；
# 4. 绘制包含数据量、新鲜度和问题数的三面板健康看板。
#
# **对应章节**：§2.4 数据存储；本例是 notebook 20 与 21 存储评测的运营实现。
#
# **前置条件**：已安装 `ml4t-data`，并可联网访问 Yahoo Finance。
#
# **为什么使用增量更新**：500 个代码 × 10 年的全量刷新约需读取 126 万行；增量运行只获取
# 上次更新后的交易日。两者的网络与磁盘 I/O 相差约两个数量级。

# %% [markdown]
# ## 环境设置

# %%
"""增量更新：通过每日增量获取保持市场数据新鲜。"""

import logging
import shutil
from datetime import datetime

import matplotlib.pyplot as plt
import polars as pl
import structlog

# 降低 `ml4t-data` 结构化日志级别，使 notebook 聚焦示例输出。
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
)

from ml4t.data import DataManager
from ml4t.data.storage import HiveStorage
from ml4t.data.storage.backend import StorageConfig
from ml4t.data.update_manager import GapDetector
from ml4t.data.validation import OHLCVValidator

from utils.paths import get_output_dir
from utils.style import COLORS

# 本 notebook 示例使用的存储目录。清理上次运行内容，使“首次读取 + 更新”序列可复现。
DEMO_DIR = get_output_dir(2, "incremental_updates")
if DEMO_DIR.exists():
    shutil.rmtree(DEMO_DIR)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

print(f"Demo storage: {DEMO_DIR}")


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ---
#
# ## 1. 全量刷新与增量更新
#
# 使用具体示例说明两者差异。

# %% [markdown]
# ### 步骤 1：首次读取完整历史

# %%
# 初始化存储与 DataManager
config = StorageConfig(base_path=DEMO_DIR / "updates_demo", compression="zstd")
storage = HiveStorage(config=config)
dm = DataManager(storage=storage)

symbols = ["AAPL", "MSFT", "GOOGL"]

print("=== Initial Load (Full History) ===")
for symbol in symbols:
    dm.load(symbol, "2023-01-01", "2024-12-31", provider="yahoo")
    meta = dm.get_metadata(symbol)
    print(f"  {symbol}: stored ({meta['row_count']} rows)")

# %% [markdown]
# ### 步骤 2：只获取新增数据的增量更新
#
# `DataManager.update()` 读取存储中的最后时间戳，重新获取一小段重叠窗口
# `lookback_days=7` 以及之后全部数据，再进行合并。这里有意传入 `fill_gaps=False`。
# 库默认的 `fill_gaps=True` 会运行不感知交易日历的缺口检测器，把每个周末和美国节假日
# 都当作缺失交易日并前向填充，静默增加数百个虚假 bar。对 OHLCV 而言，正确做法是保留
# 非交易日缺失状态，并在下游使用日历感知完整性检查。

# %%
print("=== Incremental Update ===")
for symbol in symbols:
    dm.update(symbol, lookback_days=7, provider="yahoo", fill_gaps=False)
    meta = dm.get_metadata(symbol)
    print(f"  {symbol}: updated ({meta['row_count']} rows)")

# %% [markdown]
# 每个代码初始有 502 行，覆盖 2023 年 1 月至 2024 年 12 月。更新会获取七天重叠窗口和
# 此后直至当前的全部交易时段，再合并；最终行数等于原 502 行加真实新增交易日，
# 不包含合成周末或节假日行。

# %% [markdown]
# ---
#
# ## 2. 更新策略
#
# `ml4t-data` 针对不同场景支持四种策略：

# %%
pl.DataFrame(
    {
        "strategy": ["INCREMENTAL", "APPEND_ONLY", "FULL_REFRESH", "BACKFILL"],
        "behavior": [
            "Fetch data after last stored timestamp",
            "Add new rows; never modify existing",
            "Re-download and replace all data",
            "Fetch missing periods inside existing range",
        ],
        "use_case": [
            "Daily updates (default, fastest)",
            "Audit-safe archives",
            "Recovery after corruption",
            "Patch holes in historical data",
        ],
    }
)

# %% [markdown]
# `IncrementalUpdater` 类提供对这些策略的底层控制。多数场景使用采用 `INCREMENTAL`
# 的 `DataManager.update()` 已经足够。

# %% [markdown]
# ---
#
# ## 3. 缺口检测
#
# 运行回测前必须验证数据完整。下载失败、provider 中断或节假日处理都可能造成缺口。

# %%
gap_detector = GapDetector(exclude_weekends=True)

print("=== Gap Detection ===")
for symbol in symbols:
    key = f"equities/daily/{symbol}"
    df = storage.read(key).collect()
    gaps = gap_detector.detect_gaps(df, frequency="daily")
    if gaps:
        print(f"{symbol}: {len(gaps)} gap(s) found")
        for gap in gaps[:5]:
            print(f"  {gap['start'].date()} -> {gap['end'].date()} ({gap['size_days']} days)")
        if len(gaps) > 5:
            print(f"  ... and {len(gaps) - 5} more")
    else:
        print(f"{symbol}: complete (no gaps)")

# %% [markdown]
# `exclude_weekends=True` 会排除周六和周日。由于检测器没有交易所日历，美国市场节假日，
# 如马丁·路德·金纪念日、耶稣受难日和感恩节，仍会被记录为一日缺口。该结果适合日常更新
# 健康检查；用于回测面板前，还应配合日历感知完整性检查。

# %% [markdown]
# ---
#
# ## 4. 数据健康看板
#
# 生产环境应监控整个股票池的数据健康状况。


# %%
def data_health_report(storage: HiveStorage, symbols: list[str]) -> pl.DataFrame:
    """按代码汇总数据新鲜度、缺口数和验证问题数。"""
    validator = OHLCVValidator(max_return_threshold=0.5)
    detector = GapDetector(exclude_weekends=True)
    now = datetime.now()
    rows = []
    for symbol in symbols:
        df = storage.read(f"equities/daily/{symbol}").collect()
        last_date = df["timestamp"].max().replace(tzinfo=None)
        days_stale = (now - last_date).days
        gaps = detector.detect_gaps(df, frequency="daily")
        result = validator.validate(df)
        rows.append(
            {
                "symbol": symbol,
                "status": "stale" if days_stale > 5 else "fresh",
                "rows": len(df),
                "last_date": last_date.date(),
                "days_stale": days_stale,
                "gaps": len(gaps),
                "issues": result.error_count if not result.passed else 0,
            }
        )
    return pl.DataFrame(rows)


# %%
report = data_health_report(storage, symbols)
report

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

axes[0].barh(report["symbol"].to_list(), report["rows"].to_list(), color=COLORS["blue"])
axes[0].set_xlabel("Rows")
axes[0].set_title("Data Volume")

stale_days = report["days_stale"].to_list()
freshness_color = [
    COLORS["positive"] if d <= 3 else COLORS["amber"] if d <= 7 else COLORS["negative"]
    for d in stale_days
]
# 绘制柱状图；`days_stale == 0` 时柱宽为零，因此添加小型标记，避免全部数据均新鲜时
# 面板显示为空。
axes[1].barh(report["symbol"].to_list(), stale_days, color=freshness_color)
zero_mask = [i for i, d in enumerate(stale_days) if d == 0]
if zero_mask:
    axes[1].scatter(
        [0] * len(zero_mask),
        [report["symbol"].to_list()[i] for i in zero_mask],
        color=[freshness_color[i] for i in zero_mask],
        s=80,
        marker="o",
        zorder=3,
        label="Fresh (0 days)",
    )
axes[1].axvline(3, color=COLORS["positive"], linestyle="--", alpha=0.6, label="3-day threshold")
axes[1].axvline(7, color=COLORS["amber"], linestyle="--", alpha=0.6, label="7-day threshold")
axes[1].set_xlim(left=-0.5)
axes[1].set_xlabel("Days Since Update")
axes[1].set_title("Data Freshness")
axes[1].legend(fontsize=8, loc="lower right")

gaps = report["gaps"].to_list()
issues = report["issues"].to_list()
axes[2].barh(report["symbol"].to_list(), gaps, color=COLORS["negative"], label="Gaps")
axes[2].barh(
    report["symbol"].to_list(), issues, left=gaps, color=COLORS["amber"], label="Validation"
)
axes[2].set_xlabel("Count")
axes[2].set_title("Data Issues")
axes[2].legend(fontsize=8, loc="lower right")

fig.suptitle("Data Health Dashboard")
plt.show()

# %% [markdown]
# ---
#
# ## 5. 本书的数据更新流程
#
# 本书 `data/download_all.py` 对全部资产类别实现相同模式。使用 `--update` 可将数据集
# 延伸至当前日期：
#
# ```bash
# # 首次下载，只运行一次
# python data/download_all.py
#
# # 更新到当前日期，每日或每周运行
# python data/download_all.py --update
# ```
#
# `download_all.py` 底层使用：
# - `ETFDataManager.from_config("data/etfs/config.yaml")` → `manager.update()`
# - `CryptoDataManager.from_config("data/crypto/config.yaml")` → `manager.update()`
# - `MacroDataManager.from_config("data/macro/config.yaml")` → `manager.download_treasury_yields()`
# - `FuturesDataManager.from_config("data/futures/config.yaml")` → `manager.download_all()`
#
# 每个 manager 从 YAML 配置读取代码、日期范围与 provider 设置，只更新新增数据。
#
# ### 配置驱动下载
#
# `data/etfs/config.yaml` 中的 ETF 配置定义：
# ```yaml
# etfs:
#   provider: yahoo
#   start: '2006-01-01'
#   end: '2025-12-31'
#   frequency: daily
#   tickers:
#     us_equity_broad:
#       symbols: [SPY, QQQ, IWM, ...]
#     us_sectors:
#       symbols: [XLB, XLC, XLE, ...]
#     # 共 9 个类别、100 只 ETF
# ```
#
# 在 2026 年及以后运行 `--update` 时，数据会自动越过配置中的结束日期延伸至当前，
# 无需修改配置。

# %% [markdown]
# ---
#
# ## 小结
#
# ### 常用模式
#
# | 模式 | 命令 | 使用时机 |
# |------|------|----------|
# | 首次加载 | `dm.load(symbol, start, end)` | 初次获取数据 |
# | 日常更新 | `dm.update(symbol, lookback_days=7)` | 每个交易日 |
# | 缺口检查 | `updater.detect_gaps(df, "daily")` | 回测之前 |
# | 全量刷新 | `UpdateStrategy.FULL_REFRESH` | 数据损坏之后 |
# | 批量更新 | `download_all.py --update` | Cron 定时任务 |
#
# ### 生产环境检查清单
#
# 1. **首次下载**：运行一次 `python data/download_all.py`，耗时约 10 分钟。
# 2. **安排定时更新**：将 `download_all.py --update` 加入 Cron，每天 18:00 执行。
# 3. **监控数据状态**：回测前检查新鲜度、时间缺口和校验结果。
# 4. **执行数据校验**：每次加载时调用 `OHLCVValidator`，参见 `13_data_quality_framework`。
#
# ### 要点
#
# - **真正需要调节的是 `lookback_days`，不是标的列表。** 一次设定足以覆盖数据商的
#   历史修订窗口（Yahoo 约回溯调整 5 个交易日，CRSP 约 30 个交易日），同一更新策略
#   即可适用于不同资产。
# - **缺口检测针对落盘数据，而不是实时数据流。** 每日 Cron 任务在结束前调用
#   `detect_gaps()`，可以在回测读取陈旧分区之前发现遗漏的交易日。
# - **全量刷新是数据恢复手段。** 校验发现数据回退或异常时，应使用
#   `UpdateStrategy.FULL_REFRESH`；不要直接修改已经损坏的 Parquet 文件。
# - **可配置的结束日期可以避免配置陈旧。** 标的列表 YAML 默认以当天为结束日期；
#   `--update` 可在不逐年修改配置的情况下，将数据延伸到文件 `end:` 字段之后。
# - **Cron 与幂等 CLI 共同构成生产接口。** 同一条 `download_all.py --update`
#   命令可用于 Notebook、CI 任务和每日 18:00 的 Cron 任务。
#
# 下一节 `20_storage_benchmark_file` 比较不同文件格式在更新流程写入路径上的吞吐量；
# `21_storage_benchmark_database` 将同类比较扩展到数据库引擎。
#
# ### 相关内容
#
# - **数据质量**：`13_data_quality_framework`，介绍数据校验与异常检测。
# - **DataManager 基础**：`18_data_management`，介绍数据获取、批量处理、Universe 与存储。
# - **存储基准测试**：`20_storage_benchmark_file`（文件格式）和
#   `21_storage_benchmark_database`（数据库引擎）。
# - **下载脚本**：`data/download_all.py`，本书的数据下载编排入口。
# - **ml4t-data 文档**：[ml4trading.io/docs/data/user-guide/incremental-updates/](https://ml4trading.io/docs/data/user-guide/incremental-updates/)
