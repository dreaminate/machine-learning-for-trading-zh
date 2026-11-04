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
# <a id="incremental-updates-keeping-market-data-fresh"></a>
#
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
# **增量更新的必要性**：全量刷新会重新获取某个标的的全部历史数据，而增量更新只获取自上次更新后的交易时段。对于
# 数百个标的、十年历史的资产池，全量刷新每次要处理数百万行，而每日增量更新只需处理数百行。第 1 节会在示例资产池
# 上测量两者的差异。

# %% [markdown]
# <a id="setup"></a>
#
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

from utils.downloading import update_through_last_complete_bar
from utils.paths import display_path, get_output_dir
from utils.style import COLORS, show_with_alt

# 本 notebook 示例使用的存储目录。清理上次运行内容，使“首次读取 + 更新”序列可复现。
DEMO_DIR = get_output_dir(2, "incremental_updates")
if DEMO_DIR.exists():
    shutil.rmtree(DEMO_DIR)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

print(f"Demo storage: {display_path(DEMO_DIR)}")


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 新鲜度阈值包含两项判断：日频股票数据若超过一个周末没有更新，就表示滞后；超过一周没有更新，则表示数据源中断。
# 看板会绘制这两条阈值线，并据此着色。

# %% tags=["parameters"]
DEMO_SYMBOLS = ["AAPL", "MSFT", "GOOGL"]
FULL_HISTORY_START = "2023-01-01"
FULL_HISTORY_END = "2024-12-31"
DEMO_PROVIDER = "yahoo"
UPDATE_LOOKBACK_DAYS = 7

FRESH_DAYS = 3  # 滞后不超过这些天仍视为新鲜
STALE_DAYS = 7  # 超过此值表示数据流不只是滞后
MAX_RETURN_THRESHOLD = 0.5  # 验证器的极端收益截断阈值
STORAGE_COMPRESSION = "zstd"

# %% [markdown]
# ---
#
# <a id="1-full-refresh-vs-incremental-update"></a>
#
# ## 1. 全量刷新与增量更新
#
# 使用具体示例说明两者差异。

# %% [markdown]
# <a id="step-1-initial-load-full-history"></a>
#
# ### 步骤 1：首次读取完整历史

# %%
config = StorageConfig(base_path=DEMO_DIR / "updates_demo", compression=STORAGE_COMPRESSION)
storage = HiveStorage(config=config)
dm = DataManager(storage=storage)

symbols = DEMO_SYMBOLS

print("=== Initial Load (Full History) ===")
for symbol in symbols:
    dm.load(symbol, FULL_HISTORY_START, FULL_HISTORY_END, provider=DEMO_PROVIDER)
    meta = dm.get_metadata(symbol)
    print(f"  {symbol}: stored ({meta['row_count']} rows)")

# %% [markdown]
# <a id="step-2-incremental-update-only-new-data"></a>
#
# ### 步骤 2：只获取新增数据的增量更新
#
# 更新流程会读取存储中的最后一个时间戳，并重新获取一个小范围的重叠区间（`UPDATE_LOOKBACK_DAYS`），以便用供应商
# 修订后的 bar 替换已存储版本，再合并此后所有数据。
#
# **结束位置比起始位置更重要。** Yahoo 会将当前交易日作为一行返回，此时成交量仍在累计，open/high/low/close
# 尚未生成。没有价格的记录不算有效 bar，数据供应商会因此拒绝：
#
# ```
# DataValidationError: yahoo: Column 'open' contains 1 null values
# ```
#
# `DataManager.update()` 会获取数据直至 `datetime.now()`，因此每个交易日都会请求这一行。
# `update_through_last_complete_bar` 执行相同增量更新，但会**查找**可用窗口的结束位置，而不是直接计算它。它从
# 当前交易所日期的前一天开始——使用交易所本地时间而非 UTC，因为纽约时间 22:00 时 UTC 日期已经是第二天——若供应商
# 拒绝该窗口，就逐日向前回退。
#
# 日期本身无法判断何时应回退。占位行通常会在收盘后几小时内补齐，但有时不会：八个半小时后，Yahoo 的 AAPL
# 2026-09-03 日频 bar 仍为 `NaN, NaN, NaN, NaN, 37197362`，而结束于 2026-09-02 的相同窗口每列都有效。
# 从日历日期看，两种情况完全相同，因此必须向数据供应商查询。
#
# 窗口被拒绝时，ml4t-data 会记录 error 级别日志。如果下方出现
# `Failed to fetch AAPL: yahoo: Column 'open' contains 1 null values`，随后一行又打印了数据行数，说明回退机制
# 正常工作：第一个窗口请求了供应商尚未发布的 bar，第二个窗口则成功获取。
#
# 不应盲目调用 `update()` 的另一个原因是其默认参数 `fill_gaps=True`：它使用不考虑交易日历的缺口检测器，会把每个
# 周末和美国假日都视为缺失交易日并向前填充，使每个标的凭空增加数百根 bar。对于 OHLCV 数据，正确做法是让非交易日
# 保持缺失，并在下游依靠感知交易日历的完整性检查；第 3 节会使用 `GapDetector` 进行该检查。

# %%
print("=== Incremental Update ===")
for symbol in symbols:
    rows = update_through_last_complete_bar(
        dm, storage, symbol, provider=DEMO_PROVIDER, lookback_days=UPDATE_LOOKBACK_DAYS
    )
    print(f"  {symbol}: updated ({rows} rows)")

# %% [markdown]
# 每个标的最初有 502 行数据（2023-01 至 2024-12）。更新会获取 7 天重叠窗口，以及截至最近完整 bar 的所有交易时段，
# 然后合并数据。最终行数恰好等于原始 502 行加上新增交易时段数量——不会合成周末/假日行，也不会纳入仍在进行中的
# 半成品 bar。

# %% [markdown]
# ---
#
# <a id="2-update-strategies"></a>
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
# <a id="3-gap-detection"></a>
#
# ## 3. 缺口检测
#
# 运行回测前必须验证数据完整。下载失败、数据供应商中断或节假日处理都可能造成缺口。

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
# <a id="4-data-health-dashboard"></a>
#
# ## 4. 数据健康看板
#
# 生产环境应监控整个股票池的数据健康状况。


# %%
def data_health_report(storage: HiveStorage, symbols: list[str]) -> pl.DataFrame:
    """逐标的统计数据新鲜度、缺口数量和验证问题数量。"""
    validator = OHLCVValidator(max_return_threshold=MAX_RETURN_THRESHOLD)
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
                "status": "stale" if days_stale > STALE_DAYS else "fresh",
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
axes[0].set_title("Rows stored")

stale_days = report["days_stale"].to_list()
freshness_color = [
    COLORS["positive"]
    if d <= FRESH_DAYS
    else COLORS["amber"]
    if d <= STALE_DAYS
    else COLORS["negative"]
    for d in stale_days
]
# 宽度为零的柱形不会绘制，因此如果整个资产池都完全新鲜，面板就会空白。下方标记点会显示出来，让读者看到数据，
# 而不是空图。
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
axes[1].axvline(
    FRESH_DAYS, color=COLORS["positive"], linestyle="--", alpha=0.6, label=f"{FRESH_DAYS} days"
)
axes[1].axvline(
    STALE_DAYS, color=COLORS["amber"], linestyle="--", alpha=0.6, label=f"{STALE_DAYS} days"
)
axes[1].set_xlim(left=-0.5)
axes[1].set_xlabel("Days Since Update")
axes[1].set_title("Days since last update")
axes[1].legend(fontsize=8, loc="lower right")

gaps = report["gaps"].to_list()
issues = report["issues"].to_list()
axes[2].barh(report["symbol"].to_list(), gaps, color=COLORS["negative"], label="Gaps")
axes[2].barh(
    report["symbol"].to_list(), issues, left=gaps, color=COLORS["amber"], label="Validation"
)
axes[2].set_xlabel("Count")
axes[2].set_title("Gaps and validation flags")
axes[2].legend(fontsize=8, loc="lower right")

fig.suptitle("Per-symbol storage health")
show_with_alt(
    fig,
    "Three horizontal-bar panels sharing a symbol axis. The left shows rows stored per "
    "symbol, with bars of near-equal length. The middle shows days since the last update "
    "against two dashed threshold lines, with a coloured marker at zero for each symbol "
    "that is fully up to date. The right stacks gap counts and validation flags per "
    "symbol.",
)

# %% [markdown]
# ---
#
# <a id="5-the-books-update-workflow"></a>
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
# 每个管理器从 YAML 配置读取代码、日期范围与数据供应商设置，只更新新增数据。
#
# <a id="config-driven-downloads"></a>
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
# <a id="summary"></a>
#
# ## 小结
#
# <a id="key-patterns"></a>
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
# <a id="production-checklist"></a>
#
# ### 生产环境检查清单
#
# 1. **首次下载**：运行一次 `python data/download_all.py`，耗时约 10 分钟。
# 2. **安排定时更新**：将 `download_all.py --update` 加入 Cron，每天 18:00 执行。
# 3. **监控数据状态**：回测前检查新鲜度、时间缺口和校验结果。
# 4. **执行数据校验**：每次加载时调用 `OHLCVValidator`，参见 `13_data_quality_framework`。
#
# <a id="key-takeaways"></a>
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
# <a id="cross-references"></a>
#
# ### 相关内容
#
# - **数据质量**：`13_data_quality_framework`，介绍数据校验与异常检测。
# - **DataManager 基础**：`18_data_management`，介绍数据获取、批量处理、Universe 与存储。
# - **存储基准测试**：`20_storage_benchmark_file`（文件格式）和
#   `21_storage_benchmark_database`（数据库引擎）。
# - **下载脚本**：`data/download_all.py`，本书的数据下载编排入口。
# - **ml4t-data 文档**：[ml4trading.io/docs/data/user-guide/incremental-updates/](https://ml4trading.io/docs/data/user-guide/incremental-updates/)
