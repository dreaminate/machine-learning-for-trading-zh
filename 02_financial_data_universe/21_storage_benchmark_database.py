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
# <a id="storage-benchmark-database-engines"></a>
#
# # 存储基准测试：数据库引擎
#
# **Docker 镜像**：`benchmark`
#
# > **必须使用 Docker**：本 Notebook 依赖 `benchmark` 环境及相应数据库服务。
# > 运行命令如下：
# > ```bash
# > docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb
# > docker compose --profile benchmark run --rm benchmark python 02_financial_data_universe/21_storage_benchmark_database.py
# > ```
#
# **测试对象**：支持查询的金融时间序列数据库
#
# <a id="database-categories"></a>
#
# ## 数据库类别
#
# | 类别 | 示例 | 特点 |
# |------|------|------|
# | **嵌入式** | SQLite、DuckDB、ArcticDB | 进程内运行，无需服务器 |
# | **时间序列服务器** | ClickHouse、QuestDB、TimescaleDB | 面向生产规模，需要 Docker |
# | **通用数据库** | PostgreSQL、InfluxDB | 作为基准参照 |
# | **HFT 专用** | kdb+/PyKX | 交易领域的行业标准 |
#
# <a id="operations-benchmarked"></a>
#
# ## 测试操作
#
# 1. **写入** - 批量插入性能
# 2. **读取** - 全表扫描
# 3. **范围查询** - 7 天时间窗口（回测工作流）
# 4. **OHLCV 聚合** - 将分钟 bar 重采样为日频 bar
# 5. **ASOF Join** - 交易与报价对齐（对市场微观结构分析至关重要）
#
# <a id="timing-policy"></a>
#
# ## 计时策略
#
# 所有引擎都采用同一计时策略。若不同引擎按不同规则计时，就不应放在同一张图中比较，因此在此统一说明规则，并由
# `time_write` / `time_read` 辅助函数强制执行，而非通过每次调用的参数控制：
#
# - **写入**（`time_write`）- 单次计时，不预热，目标表在本次运行时新建。每个数据集只需批量加载一次，因此就按此
#   方式计时。重复写入会在只追加的引擎中附加重复行，或者需要执行不属于写入操作本身的清理流程。
# - **写入柱形表示客户端付出的成本，而不同客户端存在差异。** SQLite、DuckDB、ClickHouse 和 kdb+ 可以一次性
#   接收整个面板（`to_sql`、扫描 Parquet、`insert_df`、`set`）。PostgreSQL 和 TimescaleDB 则需要为
#   `execute_values` 的每行构造一个 Python tuple，InfluxDB 需要为行协议的每行构造一个 `Point`。这些对象构造属于
#   使用对应接口的成本，因此计时区域会包含它；此外，这三个引擎还会单独测量该成本并打印占比，相关数据汇总在图表
#   上方。三个数字只统计*明确测量的*逐行构造成本。每种客户端都会在某处执行转换和序列化——`to_sql` 仍需准备并
#   绑定每一行，`insert_df` 仍需序列化整个数据框——这些开销无法从外部单独拆分。因此，没有单独测量客户端占比的
#   写入柱形并非纯引擎性能。应将每根写入柱形解读为“通过该引擎的 Python 客户端写入本面板的总成本”，而非引擎
#   本身的摄取速度。
# - **持久化过程包含在计时范围内。** PostgreSQL 和 TimescaleDB 同步提交，因此计时调用包含其刷盘成本。QuestDB（ILP
#   + WAL）和 InfluxDB 会在数据可查询前先确认写入，所以计时调用中还会通过 `wait_until_rows_visible` 轮询，
#   直至数据首次可查询。这样所有写入计时都在同一事件结束：数据已持久化且可读取。
# - **读取、聚合和连接**（`time_read`）- 先进行一次不计时的预热，再对 `TIMING_RUNS` 次运行取平均。**这些是
#   缓存预热后的数据**，数据位于操作系统页缓存及各服务器缓冲池中，因此会让所有使用缓存的引擎显得更快。客户端
#   无法清空服务器缓存；因此本基准中的“冷”读会对嵌入式引擎是冷缓存、对服务器却是热缓存，既不冷也不可比。采用
#   缓存预热且统一的计时方法，是可测量的选择；§2.4 在报告这些数据时也会说明这一点。
# - **每次读取都会与预期行数进行精确验证。** 下方每个查询都是确定性的，查询执行前就知道答案，因此结果略有偏差
#   就意味着答案错误，而非可以容忍的误差；否则，一个静默返回截断数据的查询反而会在图表中显示为最快。
#
# <a id="what-the-size-column-does-and-does-not-mean"></a>
#
# ## 存储大小这一列代表什么、不代表什么
#
# 与计时数据不同，各引擎暴露的统计口径各异，因此磁盘占用大小**并未**采用统一方式测量。应将这一列理解为“该引擎
# 报告的存储占用”，而不是可直接比较的压缩率：
#
# | 引擎 | 数据来源 | 统计内容 |
# |------|----------|----------|
# | SQLite / DuckDB | 磁盘上的文件大小 | 数据库文件 |
# | ClickHouse | `system.parts.bytes_on_disk` | **压缩后**的数据分区 |
# | QuestDB | `table_storage().diskSize` | 表在磁盘上的完整占用 |
# | PostgreSQL / TimescaleDB | `pg_total_relation_size` / `hypertable_size` | 表**及索引**（hypertable 还包括其全部分块） |
# | InfluxDB | *未提供* | 客户端 API 不提供每个 bucket 的大小，因此留空，而不记为零 |
#
# 将 ClickHouse 的压缩分区与 PostgreSQL 的表和索引总大小进行比较，并不能比较压缩效果。文件格式 Notebook
#（`20_storage_benchmark_file`）会对所有候选格式采用相同口径测量大小，因此可以直接比较。
#
# <a id="quick-start"></a>
#
# ## 快速开始
#
# ```bash
# # 仅测试嵌入式数据库。除基础安装外，DuckDB 和 SQLite 无需额外依赖。
# uv run python 02_financial_data_universe/21_storage_benchmark_database.py
#
# # 同时测试服务器数据库时，在宿主机上运行（Compose 会发布相应端口）。
# docker compose --profile databases up -d timescaledb postgres clickhouse questdb influxdb
# uv run --extra db-benchmark python 02_financial_data_universe/21_storage_benchmark_database.py
# ```
#
# `db-benchmark` extra 还会安装 ArcticDB，但它没有 Linux ARM64 wheel，也没有源码分发包。在 ARM64 上，安装会在
# Notebook 启动前失败，因此可选导入保护来不及跳过它；请使用上面的 Docker 方式，其中的 `benchmark` 镜像包含服务器
# 客户端，但不包含 ArcticDB。
#
# 数据规模由下方的 `BENCHMARK_SCALE` 参数控制，而不是由环境变量控制：参数单元之后的单元会将该参数写入环境，供
# `utils.storage_benchmarks` 读取。因此，命令行中的 `BENCHMARK_SCALE=...` 前缀会在读取前被覆盖。可直接修改该参数，
# 也可像 CI 一样通过 Papermill 注入参数来更改规模。
#
# 无论哪些引擎成功响应，靠近页面底部的覆盖报告都会列出产生本页数据的引擎，以及未能产生数据的引擎。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""存储基准测试——金融时间序列数据库引擎对比。"""

import contextlib
import gc
import json
import os
import shutil
import sqlite3
import subprocess
import time as time_module
import urllib.parse
import urllib.request
from datetime import UTC, timedelta
from pathlib import Path

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `BENCHMARK_SCALE` 用于选择面板规模；§2.4 引用的是生产环境设置，CI 则通过 Papermill 将其覆盖为小规模。每个
# 报告数值的单元也会报告生成该数值时使用的规模，因此从本页单独截取的图表仍会保留其来源信息。
#
# `RANGE_QUERY_SHARE` 表示范围查询应选取的面板比例。这里使用比例而非固定天数，是因为面板的日历跨度会随规模扩大：
# 固定的七天窗口会选中大规模面板的五分之一，却会覆盖小规模面板的*全部*数据，从而悄然使图表中的范围查询面板变成
# 全表扫描的另一份副本。
#
# `LOG_AXIS_RATIO` 表示图表面板切换到对数 x 轴的跨度阈值；该阈值根据本次实际绘制的柱形测定，而非沿用过去某次
# 运行的假设。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"
RANGE_QUERY_SHARE = 0.2
LOG_AXIS_RATIO = 10.0

# %% [markdown]
# `utils.storage_benchmarks` 在导入时从环境中读取规模，因此必须在导入前设置该变量，不能在之后将其作为参数传给函数。

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

import pandas as pd
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import display_path, get_output_dir
from utils.storage_benchmarks import (
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    DB_CONFIG,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    N_TICKS_QUOTES,
    N_TICKS_TRADES,
    TIMING_RUNS,
    WAL_FLUSH_TIMEOUT,
    BenchmarkResult,
    estimate_memory_mb,
    force_materialize_pandas,
    force_materialize_polars,
    generate_ohlcv_data,
    generate_tick_data,
    get_scale_config,
    save_benchmark_results,
    save_chart,
    time_read,
    time_write,
    validate_result,
    wait_until_rows_visible,
)
from utils.style import COLORS, show_plotly_with_alt

# %%
OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="check-available-databases"></a>
#
# ## 检查可用数据库

# %%
benchmark_status = {
    # 嵌入式数据库：安装相应 Python 包后即可使用。
    "SQLite": {"expected": True, "tested": False, "category": "embedded"},
    # 下方会无条件导入 DuckDB；若其缺失就会报错，而不会降低本次运行所采用的基准要求。
    "DuckDB": {"expected": True, "tested": False, "category": "embedded"},
    "ArcticDB": {"expected": False, "tested": False, "category": "embedded"},
    # 服务器数据库：需要 Docker 服务。
    "ClickHouse": {"expected": True, "tested": False, "category": "server"},
    "QuestDB": {"expected": True, "tested": False, "category": "server"},
    "TimescaleDB": {"expected": True, "tested": False, "category": "server"},
    "InfluxDB": {"expected": True, "tested": False, "category": "server"},
    "PostgreSQL": {"expected": True, "tested": False, "category": "server"},
    "kdb+/PyKX": {"expected": False, "tested": False, "category": "hft"},
}

print("=" * 70)
print(f"DATABASE BENCHMARK - Scale: {ACTIVE_SCALE}")
print("=" * 70)

# %% [markdown]
# <a id="which-engines-are-present"></a>
#
# ### 当前有哪些引擎可用
#
# `benchmark`（ARM64）和 `benchmark-full`（x86）镜像都包含 DuckDB，SQLite 则随 Python 一同提供，因此两者始终
# 可用。若缺少 DuckDB，Notebook 会拒绝继续运行，而不会悄悄将其排除。ArcticDB 仅适用于 x86，包含在
# `benchmark-full` 中；若当前环境没有它，报告会将其标记为不可用。

# %%
try:
    import duckdb  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "DuckDB is not available in the current image.\n"
        "This notebook runs in the `benchmark` image:\n"
        "  docker compose --profile benchmark run --rm benchmark \\\n"
        "      python 02_financial_data_universe/21_storage_benchmark_database.py"
    ) from exc

print("\n### Embedded Databases")
print("[OK] DuckDB: Available")
print("[OK] SQLite: Available (built-in)")

# %% [markdown]
# 下方的 ArcticDB 保护捕获的是 `Exception`，而不只是 `ImportError`。即使 ArcticDB 已安装，也可能因其他原因无法运行，
# 例如遇到不受支持的 protobuf 时会引发 `NotImplementedError`。若保护只捕获 `ImportError`，Notebook 仍会因此中止。
# 一个可选引擎在所有无法使用的情况下都必须保持可选，而不只是缺少安装包时如此。

# %%
try:
    import arcticdb as adb

    HAS_ARCTICDB = True
    benchmark_status["ArcticDB"]["expected"] = True
    print("[OK] ArcticDB: Available")
except Exception as exc:
    HAS_ARCTICDB = False
    print(f"○ ArcticDB: unavailable, skipping ({type(exc).__name__}: {exc})")

# %%
# === 检查服务器数据库 ===
print("\n### Server Databases (Docker required)")

# ClickHouse
try:
    import clickhouse_connect

    ch_client = clickhouse_connect.get_client(
        host=DB_CONFIG["clickhouse"]["host"], port=DB_CONFIG["clickhouse"]["port"]
    )
    ch_client.query("SELECT 1")
    HAS_CLICKHOUSE = True
    print("[OK] ClickHouse: Available")
except Exception:
    HAS_CLICKHOUSE = False
    print("[FAIL] ClickHouse: Not available (start Docker)")

# QuestDB
try:
    urllib.request.urlopen(
        f"http://{DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']}/exec?query=SELECT%201",
        timeout=2,
    )
    HAS_QUESTDB = True
    print("[OK] QuestDB: Available")
except Exception:
    HAS_QUESTDB = False
    print("[FAIL] QuestDB: Not available (start Docker)")

# %%
# 检查 TimescaleDB 与 InfluxDB 是否可用。
try:
    import psycopg2

    ts_conn = psycopg2.connect(
        host=DB_CONFIG["timescaledb"]["host"],
        port=DB_CONFIG["timescaledb"]["port"],
        user=DB_CONFIG["timescaledb"]["user"],
        password=DB_CONFIG["timescaledb"]["password"],
        database=DB_CONFIG["timescaledb"]["database"],
        connect_timeout=2,
    )
    ts_conn.close()
    HAS_TIMESCALEDB = True
    print("[OK] TimescaleDB: Available")
except Exception:
    HAS_TIMESCALEDB = False
    print("[FAIL] TimescaleDB: Not available (start Docker)")

# InfluxDB
try:
    from influxdb_client import InfluxDBClient

    influx_test = InfluxDBClient(
        url=f"http://{DB_CONFIG['influxdb']['host']}:{DB_CONFIG['influxdb']['port']}",
        token=DB_CONFIG["influxdb"]["token"],
        org=DB_CONFIG["influxdb"]["org"],
        timeout=2000,
    )
    HAS_INFLUXDB = bool(influx_test.ready())
    influx_test.close()
    del influx_test
    if HAS_INFLUXDB:
        print("[OK] InfluxDB: Available")
    else:
        print("[FAIL] InfluxDB: Not ready")
except Exception:
    HAS_INFLUXDB = False
    print("[FAIL] InfluxDB: Not available (start Docker)")

# %%
# 原生 PostgreSQL，与 TimescaleDB 分开测试。
try:
    import psycopg2

    pg_conn_check = psycopg2.connect(
        host=DB_CONFIG["postgres"]["host"],
        port=DB_CONFIG["postgres"]["port"],
        user=DB_CONFIG["postgres"]["user"],
        password=DB_CONFIG["postgres"]["password"],
        database=DB_CONFIG["postgres"]["database"],
        connect_timeout=2,
    )
    pg_conn_check.close()
    HAS_POSTGRES = True
    print("[OK] PostgreSQL: Available")
except Exception:
    HAS_POSTGRES = False
    print("[FAIL] PostgreSQL: Not available (start Docker)")

# %% [markdown]
# <a id="kdb-via-pykx-in-ipc-mode"></a>
#
# ### 通过 PyKX 使用 IPC 模式访问 kdb+
#
# 导入 PyKX *之前*会先查找 q 二进制文件和许可证，且这个顺序不可更改。绝不能在未授权模式
#（`PYKX_UNLICENSED=1`）下导入 PyKX。未授权导入会使进程进入一种状态：后续执行 numpy 操作时可能发生段错误，
# 而崩溃会出现在 `generate_ohlcv_data` 中，远离真正导致问题的导入语句，因此看起来像是数据错误。没有许可证就没有
# 可供基准测试的内容，所以此时完全不导入 PyKX，并跳过 kdb+。

# %%
HAS_PYKX = False
Q_BINARY: Path | None = None

# 依次检查宿主机安装位置与 Docker 挂载位置中的 q 二进制文件。
Q_BINARY_LOCATIONS = [
    Path.home() / ".kx" / "bin" / "q",  # 标准安装位置
    Path("/opt/kx/bin/q"),  # 备用系统路径
]
KX_LICENSE_DIRS = [Path.home() / ".pykx", Path.home() / ".kx"]

for q_path in Q_BINARY_LOCATIONS:
    if q_path.exists() and q_path.is_file():
        Q_BINARY = q_path
        break

KX_LICENSE_FILE = next(
    (d / f for d in KX_LICENSE_DIRS for f in ("kc.lic", "k4.lic") if (d / f).exists()), None
)

if Q_BINARY is None or KX_LICENSE_FILE is None:
    print("○ PyKX/kdb+: Optional (not configured) — skipping, no result will be claimed")
    if Q_BINARY is None:
        print("    → Get a free personal edition: https://kx.com/kdb-personal-edition-download/")
        print(f"    → Install the q binary to: {display_path(Q_BINARY_LOCATIONS[0])}")
    if KX_LICENSE_FILE is None:
        print(f"    → Place the licence file (kc.lic) in: {display_path(KX_LICENSE_DIRS[0])}")
else:
    try:
        # q 通过 QLIC 查找许可证，不会仅因许可证文件存在于磁盘上就自动加载；若未设置 QLIC，q 进程会启动后因
        # "no license loaded" 而退出。
        os.environ["QLIC"] = str(KX_LICENSE_FILE.parent)
        import pykx as kx

        HAS_PYKX = True
        benchmark_status["kdb+/PyKX"]["expected"] = True
        print(
            f"[OK] PyKX/kdb+ {kx.__version__}: Available "
            f"(IPC mode, licence {display_path(KX_LICENSE_FILE)})"
        )
    except Exception as exc:
        # 与 ArcticDB 一样，即使可选引擎已安装但无法使用，也不能让本次运行中止，无论它因此抛出哪种异常。
        print(f"○ PyKX/kdb+: unavailable, skipping ({type(exc).__name__}: {exc})")

# %% [markdown]
# `expected` 标记某个引擎是否属于本章的比较对象；`available` 则表示该引擎是否通过了当前机器上的可用性检查。这是
# 两个不同的问题；若将它们混为一谈，未启动 Docker 的笔记本就会被报告为有五项测试失败。下方三个计数以及末尾的覆盖
# 报告都直接读取状态表，而非写死为常量，因此新增引擎时，主要工作就是将其加入该表。

# %%
AVAILABILITY = {
    "SQLite": True,
    "DuckDB": True,
    "ArcticDB": HAS_ARCTICDB,
    "ClickHouse": HAS_CLICKHOUSE,
    "QuestDB": HAS_QUESTDB,
    "TimescaleDB": HAS_TIMESCALEDB,
    "InfluxDB": HAS_INFLUXDB,
    "PostgreSQL": HAS_POSTGRES,
    "kdb+/PyKX": HAS_PYKX,
}
assert set(AVAILABILITY) == set(benchmark_status), (
    "every engine in the status table needs an availability flag"
)
for _engine, _is_available in AVAILABILITY.items():
    benchmark_status[_engine]["available"] = _is_available

n_embedded = sum(v["available"] for v in benchmark_status.values() if v["category"] == "embedded")
n_servers = sum(v["available"] for v in benchmark_status.values() if v["category"] == "server")
n_hft = sum(v["available"] for v in benchmark_status.values() if v["category"] == "hft")

print(f"\n[OK] {n_embedded} embedded + {n_servers} server + {n_hft} HFT database(s) available")

if n_servers == 0:
    print("\n[WARN]  No server databases. Start Docker containers:")
    print(
        "   docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb postgres"
    )

# %% [markdown]
# <a id="generate-test-data"></a>
#
# ## 生成测试数据

# %%
scale_cfg = get_scale_config(ACTIVE_SCALE)
print(f"\nTarget: {scale_cfg['target_memory']} in-memory")
print(f"OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")
print(f"Tick: {N_TICKS_TRADES:,} trades, {N_TICKS_QUOTES:,} quotes")

print("\n=== Generating synthetic data ===\n")

# 生成 OHLCV 数据。
ohlcv_df = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
total_rows = len(ohlcv_df)
memory_mb = estimate_memory_mb(ohlcv_df)
print(f"OHLCV data: {total_rows:,} rows ({memory_mb:.2f} MB)")

# 生成用于 ASOF Join 的逐笔数据。
trades_df, quotes_df = generate_tick_data(
    n_trades=N_TICKS_TRADES, n_quotes=N_TICKS_QUOTES, n_symbols=N_SYMBOLS
)
print(f"Tick data: {len(trades_df):,} trades, {len(quotes_df):,} quotes")

# 部分工具仅接受 pandas，因此同时保留 pandas 版本。
ohlcv_pandas = ohlcv_df.to_pandas()
trades_pandas = trades_df.to_pandas()
quotes_pandas = quotes_df.to_pandas()

# 汇总基准测试结果。
results: list[BenchmarkResult] = []

# %% [markdown]
# <a id="measuring-the-row-construction-that-is-written-out"></a>
#
# ### 测量逐行构造开销
#
# PostgreSQL、TimescaleDB 和 InfluxDB 通过要求每行传入一个 Python 对象的接口连接服务器，因此构造这些对象也是
# 经由这些接口写入的成本之一，必须计入写入计时。由于对象构造是一个独立表达式，也可以单独计时；下方辅助函数就会
# 执行此操作。测得的结果只是这三个客户端各自开销的下界，并非全部开销：客户端仍需转换并序列化收到的数据；接口接收
# 整个数据框的其他客户端也会执行这些操作。这里不会测量这部分开销。

# %%
client_side_build: dict[str, float] = {}


def measure_row_build(engine: str, build) -> float:
    """单独测量引擎客户端逐行构造对象的耗时。"""
    gc.collect()
    started = time_module.perf_counter()
    rows = build()
    elapsed = time_module.perf_counter() - started
    del rows
    gc.collect()
    client_side_build[engine] = elapsed
    return elapsed


def report_row_build(engine: str, write_seconds: float) -> None:
    """打印客户端逐行构造时间占该引擎写入时间的比例。"""
    build_seconds = client_side_build[engine]
    print(
        f"  Client-side row building: {build_seconds:.3f}s of the {write_seconds:.3f}s "
        f"write ({build_seconds / write_seconds:.0%})"
    )


# %% [markdown]
# <a id="benchmark-windows"></a>
#
# ## 基准测试窗口
#
# 下方所有引擎都会复用两个派生量，从而回答*同一个*问题，并以相同的预期行数进行验证：
#
# - **范围查询**：选择面板中最早的若干个交易时段，也就是回测会遍历的数据片段。窗口按面板比例设定，而非固定的
#   日历天数，因为面板跨度取决于数据规模。七个日历日占大规模面板的五分之一，却会覆盖小规模面板的全部数据；若范围
#   查询选中每一行，它就只是换了名字的全表扫描：图表会显示两个面板，实际上测量的却是同一个查询，读者也无从辨别。
#   按比例确定窗口可以让不同规模下的查询保持一致，下方单元还会打印实际覆盖的比例。
# - **聚合**：将分钟 bar 重采样为**日频** bar。所有引擎都按日分桶；若仍按分钟分桶，对某些引擎来说几乎没有变化，
#   对另一些引擎却会显著缩减数据，这样就无法进行公平比较。

# %%
session_first_ts = (
    ohlcv_df.group_by(pl.col("timestamp").dt.date().alias("session"))
    .agg(pl.col("timestamp").min().alias("first_ts"))
    .sort("session")["first_ts"]
    .to_list()
)
n_sessions = len(session_first_ts)
range_sessions = max(1, round(RANGE_QUERY_SHARE * n_sessions))

range_start = ohlcv_df["timestamp"].min()
if range_sessions < n_sessions:
    range_end = session_first_ts[range_sessions]
else:
    range_end = ohlcv_df["timestamp"].max() + timedelta(minutes=1)

range_expected_rows = ohlcv_df.filter(
    (pl.col("timestamp") >= range_start) & (pl.col("timestamp") < range_end)
).height
range_share = range_expected_rows / total_rows
agg_expected_rows = ohlcv_df.select(
    pl.struct("symbol", pl.col("timestamp").dt.truncate("1d")).n_unique()
).item()

print(f"Panel spans {n_sessions} trading sessions: {range_start} → {ohlcv_df['timestamp'].max()}")
print(
    f"Range query  : first {range_sessions} of {n_sessions} sessions, "
    f"{range_start} ≤ timestamp < {range_end} "
    f"→ {range_expected_rows:,} rows ({range_share:.1%} of panel)"
)
print(f"Aggregation  : minute bars → {agg_expected_rows:,} daily bars")
if range_sessions >= n_sessions:
    print(
        "  [WARN] The panel is only one window wide at this scale, so the range query "
        "reads every row and its chart panel repeats the full scan."
    )

# %% [markdown]
# ---
# <a id="part-1-embedded-databases"></a>
#
# # 第一部分：嵌入式数据库
# ---

# %% [markdown]
# <a id="sqlite-embedded-rdbms"></a>
#
# ## SQLite（嵌入式关系数据库）
#
# SQLite 是嵌入式关系数据库：
# - 符合 ACID，数据存储在单个文件中；
# - 适合事务型负载（OLTP）；
# - 分析查询优化能力有限；
# - 不原生支持 ASOF Join。

# %%
print("\n" + "=" * 70)
print("SQLITE BENCHMARK")
print("=" * 70)

benchmark_status["SQLite"]["tested"] = True
sqlite_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.db"


# 写入。
def write_sqlite():
    if sqlite_path.exists():
        sqlite_path.unlink()
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        ohlcv_pandas.to_sql("ohlcv", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_symbol_timestamp ON ohlcv(symbol, timestamp)")


write_time, _ = time_write(write_sqlite)
sqlite_size = sqlite_path.stat().st_size
results.append(BenchmarkResult("SQLite", "write", write_time, sqlite_size, total_rows))

# %% [markdown]
# <a id="sqlite-read-and-aggregation"></a>
#
# ### SQLite 读取与聚合


# %%
def read_sqlite():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        df = pd.read_sql("SELECT * FROM ohlcv", conn)
    return force_materialize_pandas(df)


read_time, sqlite_result = time_read(read_sqlite)
validate_result(sqlite_result, total_rows, "SQLite read")
results.append(BenchmarkResult("SQLite", "read", read_time, sqlite_size, total_rows))

# %% [markdown]
# <a id="sqlite-range-query"></a>
#
# ### SQLite 范围查询
#
# SQLite 将时间戳存为 ISO-8601 文本，并按字典序排序，因此下方的字符串边界会使用覆盖索引 `(symbol, timestamp)`。


# %%
SQLITE_TS_FMT = "%Y-%m-%d %H:%M:%S"


def sqlite_range_query():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        df = pd.read_sql(
            "SELECT * FROM ohlcv WHERE timestamp >= ? AND timestamp < ?",
            conn,
            params=(range_start.strftime(SQLITE_TS_FMT), range_end.strftime(SQLITE_TS_FMT)),
        )
    return force_materialize_pandas(df)


range_time, sqlite_range = time_read(sqlite_range_query)
validate_result(sqlite_range, range_expected_rows, "SQLite range query")
results.append(BenchmarkResult("SQLite", "range_query", range_time, 0, len(sqlite_range)))

# %% [markdown]
# <a id="sqlite-ohlcv-aggregation"></a>
#
# ### SQLite OHLCV 聚合
#
# `open` 是按时间排序后的交易时段首个价格，`close` 是最后一个价格；这不等同于 `MIN(open)` / `MAX(close)`，
# 后者是另一种统计量，而且是错误的统计口径。SQLite 没有 `first`/`last` 聚合函数，因此 OHLCV 汇总需要使用窗口
# 函数。与原生支持 `first`/`last` 的引擎相比，这会增加 SQLite 的耗时；而这部分耗时正是回答“在 SQLite 上执行
# 这种聚合需要多久”的真实结果。


# %%
def sqlite_aggregation():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        query = """
            SELECT DISTINCT symbol, date(timestamp) as bar_date,
                   FIRST_VALUE(open) OVER w as open,
                   MAX(high) OVER w as high,
                   MIN(low) OVER w as low,
                   LAST_VALUE(close) OVER w as close,
                   SUM(volume) OVER w as volume
            FROM ohlcv
            WINDOW w AS (
                PARTITION BY symbol, date(timestamp) ORDER BY timestamp
                ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
            )
        """
        return pd.read_sql(query, conn)


agg_time, agg_result = time_read(sqlite_aggregation)
validate_result(agg_result, agg_expected_rows, "SQLite aggregation")
results.append(BenchmarkResult("SQLite", "aggregation", agg_time, 0, len(agg_result)))

print(f"\nSQLite: {sqlite_size / 1e6:.1f} MB")
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
print(f"  Range query: {range_time:.3f}s ({len(sqlite_range):,} rows)")
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
print("  Note: No native ASOF join")

# %% [markdown]
# <a id="duckdb-embedded-analytics"></a>
#
# ## DuckDB（嵌入式分析数据库）
#
# DuckDB 面向分析型负载（OLAP）设计：
# - 采用列式存储与向量化执行；
# - 从 v1.1 起原生支持 ASOF Join；
# - 可对 Parquet 执行零拷贝读取；
# - 支持处理超过内存容量的数据。

# %%
print("\n" + "=" * 70)
print("DUCKDB BENCHMARK")
print("=" * 70)

benchmark_status["DuckDB"]["tested"] = True
duckdb_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.duckdb"
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"

# 先保存为 Parquet，以采用 DuckDB 常见的数据处理流程。
ohlcv_df.write_parquet(parquet_path)


# 写入 DuckDB 原生表。
def write_duckdb():
    if duckdb_path.exists():
        duckdb_path.unlink()
    conn = duckdb.connect(str(duckdb_path))
    conn.execute("CREATE TABLE ohlcv AS SELECT * FROM read_parquet(?)", [str(parquet_path)])
    conn.close()


write_time, _ = time_write(write_duckdb)
duckdb_size = duckdb_path.stat().st_size
results.append(BenchmarkResult("DuckDB", "write", write_time, duckdb_size, total_rows))


# 读取。
def read_duckdb():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    df = conn.execute("SELECT * FROM ohlcv").pl()
    conn.close()
    return force_materialize_polars(df)


read_time, duckdb_result = time_read(read_duckdb)
validate_result(duckdb_result, total_rows, "DuckDB read")
results.append(BenchmarkResult("DuckDB", "read", read_time, duckdb_size, total_rows))


# %%
# 范围查询。
def duckdb_range_query():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    df = conn.execute(
        "SELECT * FROM ohlcv WHERE timestamp >= ? AND timestamp < ?", [range_start, range_end]
    ).pl()
    conn.close()
    return force_materialize_polars(df)


range_time, duckdb_range = time_read(duckdb_range_query)
validate_result(duckdb_range, range_expected_rows, "DuckDB range query")
results.append(BenchmarkResult("DuckDB", "range_query", range_time, 0, len(duckdb_range)))


# %%
# 聚合。
def duckdb_aggregation():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    result = conn.execute("""
        SELECT symbol, date_trunc('day', timestamp) as bar_date,
               FIRST(open ORDER BY timestamp) as open, MAX(high) as high,
               MIN(low) as low, LAST(close ORDER BY timestamp) as close,
               SUM(volume) as volume
        FROM ohlcv GROUP BY symbol, bar_date ORDER BY symbol, bar_date
    """).pl()
    conn.close()
    return result


agg_time, agg_result = time_read(duckdb_aggregation)
validate_result(agg_result, agg_expected_rows, "DuckDB aggregation")
results.append(BenchmarkResult("DuckDB", "aggregation", agg_time, 0, len(agg_result)))

# ASOF Join。
trades_path = BENCHMARK_DIR / f"trades_{ACTIVE_SCALE.lower()}.parquet"
quotes_path = BENCHMARK_DIR / f"quotes_{ACTIVE_SCALE.lower()}.parquet"
trades_df.sort(["symbol", "timestamp"]).write_parquet(trades_path)
quotes_df.sort(["symbol", "timestamp"]).write_parquet(quotes_path)


def duckdb_asof():
    conn = duckdb.connect()
    result = conn.execute(f"""
        SELECT t.*, q.bid, q.ask, q.bid_size, q.ask_size
        FROM read_parquet('{trades_path}') t
        ASOF LEFT JOIN read_parquet('{quotes_path}') q
          ON t.symbol = q.symbol AND t.timestamp >= q.timestamp
    """).pl()
    conn.close()
    return result


asof_time, asof_result = time_read(duckdb_asof)
validate_result(asof_result, N_TICKS_TRADES, "DuckDB ASOF join")
results.append(BenchmarkResult("DuckDB", "asof_join", asof_time, 0, len(asof_result)))

print(f"\nDuckDB: {duckdb_size / 1e6:.1f} MB")
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
print(f"  Range query: {range_time:.3f}s ({len(duckdb_range):,} rows)")
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
print(f"  ASOF Join: {asof_time:.3f}s ({N_TICKS_TRADES / asof_time / 1e6:.2f}M trades/s)")

# %% [markdown]
# <a id="arcticdb-versioned-dataframes"></a>
#
# ## ArcticDB（带版本管理的数据框）
#
# ArcticDB 面向带版本管理的时间序列存储而设计：
# - “数据框的 Git”——版本历史与时间回溯；
# - 针对金融时间序列进行了优化；
# - 使用 LMDB 作为本地后端，并支持 S3/Azure 云存储。
#
# ArcticDB 支持读取和聚合，但不参与范围查询。它的服务端 `date_range` 过滤依赖 datetime *索引*；而本面板采用
# `timestamp` 列，这是规范的数据模式。若要将过滤下推，就必须采用与上方计时所用布局不同的写入方式。因此，范围查询
# 面板会排除 ArcticDB，而不会用其他引擎无需承担的客户端过滤来计时。

# %%
if HAS_ARCTICDB:
    print("\n" + "=" * 70)
    print("ARCTICDB BENCHMARK")
    print("=" * 70)

    benchmark_status["ArcticDB"]["tested"] = True
    arctic_path = BENCHMARK_DIR / f"arctic_{ACTIVE_SCALE.lower()}"

    if arctic_path.exists():
        shutil.rmtree(arctic_path)

    ac = adb.Arctic(f"lmdb://{arctic_path}")
    lib = ac.get_library("benchmark", create_if_missing=True)

    def write_arctic():
        lib.write("ohlcv", ohlcv_pandas, prune_previous_versions=True)

    write_time, _ = time_write(write_arctic)
    arctic_size = sum(f.stat().st_size for f in arctic_path.rglob("*") if f.is_file())
    results.append(BenchmarkResult("ArcticDB", "write", write_time, arctic_size, total_rows))

    def read_arctic():
        df = lib.read("ohlcv").data
        return force_materialize_pandas(df)

    read_time, arctic_result = time_read(read_arctic, n_runs=min(2, TIMING_RUNS))
    validate_result(arctic_result, total_rows, "ArcticDB read")
    results.append(BenchmarkResult("ArcticDB", "read", read_time, arctic_size, total_rows))

    def arctic_aggregation():
        df = lib.read("ohlcv").data
        return (
            df.groupby(["symbol", pd.Grouper(key="timestamp", freq="D")])
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            )
            .reset_index()
        )

    agg_time, agg_result = time_read(arctic_aggregation, n_runs=min(2, TIMING_RUNS))
    validate_result(agg_result, agg_expected_rows, "ArcticDB aggregation")
    results.append(BenchmarkResult("ArcticDB", "aggregation", agg_time, 0, len(agg_result)))

    print(f"\nArcticDB: {arctic_size / 1e6:.1f} MB")
    print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
    print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
    print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
    print("  Note: Versioning enabled (time travel supported)")

    shutil.rmtree(arctic_path)
else:
    print("\nArcticDB benchmark skipped — install via the benchmark-full image (x86 only).")

# %% [markdown]
# ---
# <a id="part-2-server-databases-docker-required"></a>
#
# # 第二部分：服务器数据库（需要 Docker）
# ---

# %% [markdown]
# <a id="clickhouse-olap-analytics"></a>
#
# ## ClickHouse（OLAP 分析）
#
# ClickHouse 的主要优势：
# - 支持超大规模聚合，吞吐量可达每秒数十亿行；
# - 列式压缩通常可达到 10–15 倍；
# - 原生支持 ASOF JOIN。

# %%
if HAS_CLICKHOUSE:
    print("\n" + "=" * 70)
    print("CLICKHOUSE BENCHMARK")
    print("=" * 70)

    benchmark_status["ClickHouse"]["tested"] = True

    ch_client.command("DROP TABLE IF EXISTS ohlcv_benchmark")
    ch_client.command("""
        CREATE TABLE ohlcv_benchmark (
            timestamp DateTime64(3), symbol String,
            open Float64, high Float64, low Float64, close Float64,
            volume Int64, vwap Float64, num_trades Int32
        ) ENGINE = MergeTree()
        PARTITION BY toYYYYMM(timestamp) ORDER BY (symbol, timestamp)
    """)

    # 写入。
    def write_clickhouse():
        ch_client.insert_df("ohlcv_benchmark", ohlcv_pandas)

    ch_write_time, _ = time_write(write_clickhouse)
    ch_size = (
        ch_client.query(
            "SELECT sum(bytes_on_disk) FROM system.parts WHERE table = 'ohlcv_benchmark'"
        ).result_set[0][0]
        or 0
    )
    results.append(BenchmarkResult("ClickHouse", "write", ch_write_time, ch_size, total_rows))

    # 读取。
    def read_clickhouse():
        return ch_client.query_df("SELECT * FROM ohlcv_benchmark")

    ch_read_time, ch_result = time_read(read_clickhouse, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_result, total_rows, "ClickHouse read")
    results.append(BenchmarkResult("ClickHouse", "read", ch_read_time, ch_size, total_rows))

# %%
if HAS_CLICKHOUSE:
    # 范围查询。
    def clickhouse_range_query():
        return ch_client.query_df(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %(start)s AND timestamp < %(end)s",
            parameters={"start": range_start, "end": range_end},
        )

    ch_range_time, ch_range_result = time_read(clickhouse_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_range_result, range_expected_rows, "ClickHouse range query")
    results.append(
        BenchmarkResult("ClickHouse", "range_query", ch_range_time, 0, len(ch_range_result))
    )

# %%
if HAS_CLICKHOUSE:
    # 聚合：按日分桶，与其他引擎保持一致。
    def clickhouse_ohlcv():
        return ch_client.query_df("""
            SELECT symbol, toStartOfDay(timestamp) as bar_time,
                   argMin(open, timestamp) as open, max(high) as high,
                   min(low) as low, argMax(close, timestamp) as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time
        """)

    ch_agg_time, ch_agg_result = time_read(clickhouse_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_agg_result, agg_expected_rows, "ClickHouse aggregation")
    results.append(BenchmarkResult("ClickHouse", "aggregation", ch_agg_time, 0, len(ch_agg_result)))

# %%
if HAS_CLICKHOUSE:
    # ASOF JOIN。
    ch_client.command("DROP TABLE IF EXISTS ch_trades")
    ch_client.command("DROP TABLE IF EXISTS ch_quotes")
    ch_client.command("""
        CREATE TABLE ch_trades (timestamp DateTime64(9), symbol String, price Float64, size Int64)
        ENGINE = MergeTree() ORDER BY (symbol, timestamp)
    """)
    ch_client.command("""
        CREATE TABLE ch_quotes (timestamp DateTime64(9), symbol String, bid Float64, ask Float64, bid_size Int64, ask_size Int64)
        ENGINE = MergeTree() ORDER BY (symbol, timestamp)
    """)

    trades_sorted_pd = (
        trades_df.sort(["symbol", "timestamp"])
        .select(["timestamp", "symbol", "price", "size"])
        .to_pandas()
    )
    quotes_sorted_pd = (
        quotes_df.sort(["symbol", "timestamp"])
        .select(["timestamp", "symbol", "bid", "ask", "bid_size", "ask_size"])
        .to_pandas()
    )
    ch_client.insert_df("ch_trades", trades_sorted_pd)
    ch_client.insert_df("ch_quotes", quotes_sorted_pd)

# %%
if HAS_CLICKHOUSE:

    def clickhouse_asof():
        return ch_client.query_df("""
            SELECT t.timestamp, t.symbol, t.price, t.size, q.bid, q.ask
            FROM ch_trades t ASOF LEFT JOIN ch_quotes q
            ON t.symbol = q.symbol AND t.timestamp >= q.timestamp
        """)

    ch_asof_time, ch_asof_result = time_read(clickhouse_asof, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_asof_result, N_TICKS_TRADES, "ClickHouse ASOF join")
    results.append(BenchmarkResult("ClickHouse", "asof_join", ch_asof_time, 0, len(ch_asof_result)))

    print(f"\nClickHouse: {ch_size / 1e6:.1f} MB")
    print(f"  Write: {ch_write_time:.3f}s | Read: {ch_read_time:.3f}s")
    print(f"  Range query: {ch_range_time:.3f}s ({len(ch_range_result):,} rows)")
    print(f"  Aggregation: {ch_agg_time:.3f}s ({len(ch_agg_result):,} daily bars)")
    print(f"  ASOF Join: {ch_asof_time:.3f}s ({len(ch_asof_result):,} rows)")

    ch_client.command("DROP TABLE IF EXISTS ohlcv_benchmark")
    ch_client.command("DROP TABLE IF EXISTS ch_trades")
    ch_client.command("DROP TABLE IF EXISTS ch_quotes")
else:
    print("\n⊘ ClickHouse benchmark skipped")

# %% [markdown]
# <a id="questdb-high-throughput-time-series"></a>
#
# ## QuestDB（高吞吐量时间序列数据库）
#
# QuestDB 针对以下场景优化：
# - 通过 ILP 实现每秒百万行以上的高吞吐写入；
# - 提供面向时间序列的 SQL 扩展，如 `SAMPLE BY`；
# - 原生支持 ASOF JOIN。

# %% [markdown]
# QuestDB 通过 ILP 写入，并会在数据可查询之前先确认收到数据。因此，计时区域*内部*会轮询 WAL 提交状态，使
# QuestDB 的写入计时与 PostgreSQL 一样，在数据可读时结束。若在计时调用之外固定等待一段时间，QuestDB 的持久化
# 成本就不会计入。
#
# 整个面板以数据块形式传给 `Sender.dataframe`，因此 QuestDB 不会产生逐行 Python 构造成本，也不会出现在客户端开销表中。

# %%
if HAS_QUESTDB:
    print("\n" + "=" * 70)
    print("QUESTDB BENCHMARK")
    print("=" * 70)

    benchmark_status["QuestDB"]["tested"] = True
    from questdb.ingress import Sender

    def questdb_query(sql, limit: str | None = None):
        """通过 QuestDB 的 HTTP 接口执行 SQL。

        除非显式提供 `limit`，否则 `/exec` 会限制 JSON 结果集的大小，因此下方每个需要完整结果的查询都会传入
        limit。若未传入，接口返回的结果页就会被截断，从而产生“答案错误、耗时却很快”的结果。
        """
        url = (
            f"http://{DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']}"
            f"/exec?query={urllib.parse.quote(sql)}"
        )
        if limit is not None:
            url += f"&limit={limit}"
        response = urllib.request.urlopen(url, timeout=600)
        return json.loads(response.read())

    def questdb_row_count() -> int:
        try:
            payload = questdb_query("SELECT count() FROM ohlcv_benchmark")
        except Exception:
            return 0  # 表尚未创建。
        dataset = payload.get("dataset") or [[0]]
        return int(dataset[0][0])

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")

    questdb_query("""
        CREATE TABLE IF NOT EXISTS ohlcv_benchmark (
            timestamp TIMESTAMP, symbol SYMBOL,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume LONG, vwap DOUBLE, num_trades INT
        ) timestamp(timestamp) PARTITION BY DAY WAL
    """)

    def write_questdb():
        with Sender.from_conf(
            f"http::addr={DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']};"
        ) as sender:
            df_insert = ohlcv_pandas.copy()
            df_insert["timestamp"] = pd.to_datetime(df_insert["timestamp"])
            sender.dataframe(
                df_insert, table_name="ohlcv_benchmark", symbols=["symbol"], at="timestamp"
            )
        return wait_until_rows_visible(
            questdb_row_count, total_rows, timeout=max(60.0, WAL_FLUSH_TIMEOUT * 20)
        )

    qdb_write_time, qdb_visible = time_write(write_questdb)
    assert qdb_visible == total_rows, f"QuestDB ingested {qdb_visible:,} of {total_rows:,}"
    qdb_size = int(
        questdb_query(
            "SELECT sum(diskSize) FROM table_storage() WHERE tableName = 'ohlcv_benchmark'"
        )["dataset"][0][0]
        or 0
    )
    results.append(BenchmarkResult("QuestDB", "write", qdb_write_time, qdb_size, total_rows))

# %%
if HAS_QUESTDB:
        # 读取时显式设置 limit，让接口返回整张表；随后与其他引擎的读取结果一样进行验证。
    def read_questdb():
        # 比预期行数多请求一行：若只请求预期行数，超大的结果会被截断到恰好正确的数量，从而被误判为通过验证。
        return questdb_query("SELECT * FROM ohlcv_benchmark", limit=f"1,{total_rows + 1}")

    qdb_read_time, qdb_result = time_read(read_questdb, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_result, total_rows, "QuestDB read")
    results.append(BenchmarkResult("QuestDB", "read", qdb_read_time, qdb_size, total_rows))

    # 范围查询。
    def questdb_range_query():
        sql = (
            "SELECT * FROM ohlcv_benchmark "
            f"WHERE timestamp >= '{range_start.isoformat()}' "
            f"AND timestamp < '{range_end.isoformat()}'"
        )
        return questdb_query(sql, limit=f"1,{range_expected_rows + 1}")

    qdb_range_time, qdb_range_result = time_read(questdb_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_range_result, range_expected_rows, "QuestDB range query")
    results.append(
        BenchmarkResult(
            "QuestDB", "range_query", qdb_range_time, 0, len(qdb_range_result["dataset"])
        )
    )

    # OHLCV 聚合（SAMPLE BY）：按日分桶，与其他引擎保持一致。
    def questdb_ohlcv():
        return questdb_query(
            """
            SELECT symbol, timestamp as bar_time,
                   first(open) as open, max(high) as high, min(low) as low,
                   last(close) as close, sum(volume) as volume
            FROM ohlcv_benchmark SAMPLE BY 1d ALIGN TO CALENDAR
            """,
            limit=f"1,{agg_expected_rows + 1}",
        )

    qdb_agg_time, qdb_agg_result = time_read(questdb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(qdb_agg_result, agg_expected_rows, "QuestDB aggregation")
    qdb_agg_rows = len(qdb_agg_result["dataset"])
    results.append(BenchmarkResult("QuestDB", "aggregation", qdb_agg_time, 0, qdb_agg_rows))

    print(f"\nQuestDB: {qdb_size / 1e6:.1f} MB")
    print(f"  Write (ILP, to queryable): {qdb_write_time:.3f}s | Read: {qdb_read_time:.3f}s")
    print(f"  Range query: {qdb_range_time:.3f}s ({len(qdb_range_result['dataset']):,} rows)")
    print(f"  OHLCV aggregation: {qdb_agg_time:.3f}s ({qdb_agg_rows:,} daily bars)")

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")
else:
    print("\n⊘ QuestDB benchmark skipped")

# %% [markdown]
# <a id="timescaledb-postgresql--time-series"></a>
#
# ## TimescaleDB（PostgreSQL 时间序列扩展）
#
# TimescaleDB 在 PostgreSQL 基础上增加时间序列优化：
# - 使用 hypertable 自动分区；
# - 使用 `time_bucket()` 执行时间聚合；
# - 保留完整 SQL 能力与关系完整性约束。

# %%
if HAS_TIMESCALEDB:
    print("\n" + "=" * 70)
    print("TIMESCALEDB BENCHMARK")
    print("=" * 70)

    benchmark_status["TimescaleDB"]["tested"] = True
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=DB_CONFIG["timescaledb"]["host"],
        port=DB_CONFIG["timescaledb"]["port"],
        user=DB_CONFIG["timescaledb"]["user"],
        password=DB_CONFIG["timescaledb"]["password"],
        database=DB_CONFIG["timescaledb"]["database"],
    )
    conn.autocommit = True
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
    cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    cur.execute("""
        CREATE TABLE ohlcv_benchmark (
            timestamp TIMESTAMPTZ NOT NULL, symbol TEXT NOT NULL,
            open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION,
            close DOUBLE PRECISION, volume BIGINT, vwap DOUBLE PRECISION, num_trades INTEGER
        );
    """)
    cur.execute(
        "SELECT create_hypertable('ohlcv_benchmark', 'timestamp', chunk_time_interval => INTERVAL '1 day');"
    )

# %% [markdown]
# <a id="timescaledb-write"></a>
#
# ### TimescaleDB 写入
#
# `execute_values` 接收 Python tuple 序列，因此面板中的数据在传到服务器前必须转换为每行一个 tuple。这里使用
# `itertuples`，而非 `iterrows`：`iterrows` 会先将每行封装成 Series，再生成内容相同的 tuple，耗时会高出一个
# 数量级。这部分差异来自 pandas，而非数据库，却会被计入该引擎的写入柱形。下方单元会打印本次运行中对象构造的耗时。
#
# 存储大小采用 `hypertable_size()`，而非 `pg_total_relation_size()`：hypertable 的数据行位于子分块中，因此
# 父关系为空，`pg_total_relation_size` 报告的会是约 16 kB 的目录开销，而非数据大小。

# %%
if HAS_TIMESCALEDB:

    def build_timescaledb_rows():
        return [
            (
                r.timestamp,
                r.symbol,
                r.open,
                r.high,
                r.low,
                r.close,
                int(r.volume),
                r.vwap,
                int(r.num_trades),
            )
            for r in ohlcv_pandas.itertuples(index=False)
        ]

    def write_timescaledb():
        execute_values(
            cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            build_timescaledb_rows(),
        )

    ts_write_time, _ = time_write(write_timescaledb)
    measure_row_build("TimescaleDB", build_timescaledb_rows)
    cur.execute("SELECT hypertable_size('ohlcv_benchmark');")
    ts_size = cur.fetchone()[0]
    results.append(BenchmarkResult("TimescaleDB", "write", ts_write_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 读取。
    def read_timescaledb():
        cur.execute("SELECT * FROM ohlcv_benchmark;")
        return cur.fetchall()

    ts_read_time, ts_result = time_read(read_timescaledb, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_result, total_rows, "TimescaleDB read")
    results.append(BenchmarkResult("TimescaleDB", "read", ts_read_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 范围查询。
    def timescaledb_range_query():
        cur.execute(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %s AND timestamp < %s;",
            (range_start, range_end),
        )
        return cur.fetchall()

    ts_range_time, ts_range_result = time_read(timescaledb_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_range_result, range_expected_rows, "TimescaleDB range query")
    results.append(
        BenchmarkResult("TimescaleDB", "range_query", ts_range_time, 0, len(ts_range_result))
    )

    # 聚合（time_bucket）：按日分桶，与其他引擎保持一致。
    def timescaledb_ohlcv():
        cur.execute("""
            SELECT symbol, time_bucket('1 day', timestamp) as bar_time,
                   first(open, timestamp) as open, max(high) as high,
                   min(low) as low, last(close, timestamp) as close, sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return cur.fetchall()

    ts_agg_time, ts_agg_result = time_read(timescaledb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_agg_result, agg_expected_rows, "TimescaleDB aggregation")
    results.append(
        BenchmarkResult("TimescaleDB", "aggregation", ts_agg_time, 0, len(ts_agg_result))
    )

    print(f"\nTimescaleDB: {ts_size / 1e6:.1f} MB")
    print(f"  Write: {ts_write_time:.3f}s | Read: {ts_read_time:.3f}s")
    report_row_build("TimescaleDB", ts_write_time)
    print(f"  Range query: {ts_range_time:.3f}s ({len(ts_range_result):,} rows)")
    print(f"  OHLCV aggregation: {ts_agg_time:.3f}s ({len(ts_agg_result):,} daily bars)")

    cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    cur.close()
    conn.close()
else:
    print("\n⊘ TimescaleDB benchmark skipped")

# %% [markdown]
# <a id="postgresql-vanilla-rdbms-baseline"></a>
#
# ## PostgreSQL（原生 RDBMS 基准）
#
# 原生 PostgreSQL 是关系数据库基准。它与 TimescaleDB 使用相同的 SQL 接口，但不含
# hypertable、压缩和时间序列函数。两者基于同一数据库引擎，可以据此单独衡量
# TimescaleDB 时间序列扩展带来的收益。

# %%
if HAS_POSTGRES:
    print("\n" + "=" * 70)
    print("POSTGRESQL BENCHMARK")
    print("=" * 70)

    benchmark_status["PostgreSQL"]["tested"] = True
    from psycopg2.extras import execute_values

    pg_conn = psycopg2.connect(
        host=DB_CONFIG["postgres"]["host"],
        port=DB_CONFIG["postgres"]["port"],
        user=DB_CONFIG["postgres"]["user"],
        password=DB_CONFIG["postgres"]["password"],
        database=DB_CONFIG["postgres"]["database"],
    )
    pg_conn.autocommit = True
    pg_cur = pg_conn.cursor()

    pg_cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    pg_cur.execute("""
        CREATE TABLE ohlcv_benchmark (
            timestamp TIMESTAMPTZ NOT NULL, symbol TEXT NOT NULL,
            open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION,
            close DOUBLE PRECISION, volume BIGINT, vwap DOUBLE PRECISION, num_trades INTEGER
        );
    """)
    pg_cur.execute("CREATE INDEX idx_pg_symbol_timestamp ON ohlcv_benchmark(symbol, timestamp);")

# %% [markdown]
# <a id="postgresql-write"></a>
#
# ### PostgreSQL 写入
#
# 这里与 TimescaleDB 使用相同的 `execute_values` 接口，因此逐行构造 Python 对象的方式也相同，并基于相同原因
# 单独测量这部分开销。

# %%
if HAS_POSTGRES:

    def build_postgres_rows():
        return [
            (
                r.timestamp,
                r.symbol,
                r.open,
                r.high,
                r.low,
                r.close,
                int(r.volume),
                r.vwap,
                int(r.num_trades),
            )
            for r in ohlcv_pandas.itertuples(index=False)
        ]

    def write_postgres():
        execute_values(
            pg_cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            build_postgres_rows(),
        )

    pg_write_time, _ = time_write(write_postgres)
    measure_row_build("PostgreSQL", build_postgres_rows)
    pg_cur.execute("SELECT pg_total_relation_size('ohlcv_benchmark');")
    pg_size = pg_cur.fetchone()[0]
    results.append(BenchmarkResult("PostgreSQL", "write", pg_write_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 读取。
    def read_postgres():
        pg_cur.execute("SELECT * FROM ohlcv_benchmark;")
        return pg_cur.fetchall()

    pg_read_time, pg_result = time_read(read_postgres, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_result, total_rows, "PostgreSQL read")
    results.append(BenchmarkResult("PostgreSQL", "read", pg_read_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 范围查询。
    def postgres_range_query():
        pg_cur.execute(
            "SELECT * FROM ohlcv_benchmark WHERE timestamp >= %s AND timestamp < %s;",
            (range_start, range_end),
        )
        return pg_cur.fetchall()

    pg_range_time, pg_range_result = time_read(postgres_range_query, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_range_result, range_expected_rows, "PostgreSQL range query")
    results.append(
        BenchmarkResult("PostgreSQL", "range_query", pg_range_time, 0, len(pg_range_result))
    )

# %%
if HAS_POSTGRES:
    # 聚合（date_trunc 按日分桶；在未安装 TimescaleDB 扩展时模拟 time_bucket）。
    def postgres_ohlcv():
        pg_cur.execute("""
            SELECT symbol, date_trunc('day', timestamp) as bar_time,
                   (array_agg(open ORDER BY timestamp))[1] as open,
                   max(high) as high, min(low) as low,
                   (array_agg(close ORDER BY timestamp DESC))[1] as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return pg_cur.fetchall()

    pg_agg_time, pg_agg_result = time_read(postgres_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_agg_result, agg_expected_rows, "PostgreSQL aggregation")
    results.append(BenchmarkResult("PostgreSQL", "aggregation", pg_agg_time, 0, len(pg_agg_result)))

    print(f"\nPostgreSQL: {pg_size / 1e6:.1f} MB")
    print(f"  Write: {pg_write_time:.3f}s | Read: {pg_read_time:.3f}s")
    report_row_build("PostgreSQL", pg_write_time)
    print(f"  Range query: {pg_range_time:.3f}s ({len(pg_range_result):,} rows)")
    print(f"  OHLCV aggregation: {pg_agg_time:.3f}s ({len(pg_agg_result):,} daily bars)")

    pg_cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    pg_cur.close()
    pg_conn.close()
else:
    print("\n⊘ PostgreSQL benchmark skipped")

# %% [markdown]
# <a id="influxdb-time-series-database"></a>
#
# ## InfluxDB（时间序列数据库）
#
# InfluxDB 是专用时间序列数据库，采用基于 tag 的数据模型和 Flux 查询语言。本节测试
# Python 客户端的 line protocol 写入、Flux 全 bucket 读取，以及先通过
# `aggregateWindow` 按分钟聚合、再用 `pivot` 合并字段的处理性能。

# %%
if HAS_INFLUXDB:
    print("\n" + "=" * 70)
    print("INFLUXDB BENCHMARK")
    print("=" * 70)

    benchmark_status["InfluxDB"]["tested"] = True
    from influxdb_client import InfluxDBClient, Point, WritePrecision
    from influxdb_client.client.write_api import SYNCHRONOUS

    influx_url = f"http://{DB_CONFIG['influxdb']['host']}:{DB_CONFIG['influxdb']['port']}"
    influx_org = DB_CONFIG["influxdb"]["org"]
    influx_token = DB_CONFIG["influxdb"]["token"]
    influx_bucket = DB_CONFIG["influxdb"]["bucket"]

    # 读取超时（毫秒）：L 规模（100 万行）下，Flux 读取及 aggregate/pivot 查询耗时远超客户端默认值，
    # 因此将等待时间延长至数分钟后再放弃。
    influx_client = InfluxDBClient(
        url=influx_url, token=influx_token, org=influx_org, timeout=600_000
    )

    # 重建 bucket，确保每轮测试使用干净环境。
    buckets_api = influx_client.buckets_api()
    existing = buckets_api.find_bucket_by_name(influx_bucket)
    if existing is not None:
        buckets_api.delete_bucket(existing)
    orgs = influx_client.organizations_api().find_organizations()
    org = next((o for o in orgs if o.name == influx_org), None)
    if org is None:
        raise RuntimeError(f"InfluxDB org {influx_org!r} not found on the server")
    buckets_api.create_bucket(bucket_name=influx_bucket, org_id=org.id)
    del buckets_api, existing, orgs, org

# %% [markdown]
# <a id="influxdb-write"></a>
#
# ### InfluxDB 写入
#
# 行协议客户端要求每行传入一个 `Point`，因此 InfluxDB 与 PostgreSQL、TimescaleDB 一样会产生逐行 Python 构造
# 成本；这部分开销既计入写入计时，也会单独测量。计时区域还会轮询数据，直到其首次可查询，因此 InfluxDB 的写入也
# 与其他引擎一样，在数据可读时结束。若在计时调用之外固定等待一段时间，就不会把 InfluxDB 提前确认写入所带来的
# 持久化开销计入。

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    INFLUX_BATCH_ROWS = 10_000
    influx_write_api = influx_client.write_api(write_options=SYNCHRONOUS)

    _influx_ts = pd.to_datetime(ohlcv_pandas["timestamp"])
    if _influx_ts.dt.tz is None:
        _influx_ts = _influx_ts.dt.tz_localize("UTC")
    else:
        _influx_ts = _influx_ts.dt.tz_convert("UTC")
    influx_ts_pandas = _influx_ts

    def build_influx_points():
        return [
            Point("ohlcv")
            .tag("symbol", row.symbol)
            .field("open", float(row.open))
            .field("high", float(row.high))
            .field("low", float(row.low))
            .field("close", float(row.close))
            .field("volume", int(row.volume))
            .field("vwap", float(row.vwap))
            .field("num_trades", int(row.num_trades))
            .time(ts, WritePrecision.NS)
            for ts, row in zip(influx_ts_pandas, ohlcv_pandas.itertuples(index=False), strict=True)
        ]

    def write_influxdb():
        points = build_influx_points()
        # 分批写入，以限制内存占用和请求大小。
        for i in range(0, len(points), INFLUX_BATCH_ROWS):
            influx_write_api.write(
                bucket=influx_bucket, org=influx_org, record=points[i : i + INFLUX_BATCH_ROWS]
            )

    def influx_row_count() -> int:
        count_flux = f"""
        from(bucket: "{influx_bucket}")
          |> range(start: 0)
          |> filter(fn: (r) => r._measurement == "ohlcv" and r._field == "close")
          |> count()
          |> group()
          |> sum()
        """
        try:
            tables = influx_query_api_probe.query(count_flux, org=influx_org)
        except Exception:
            return 0
        return int(sum(r.get_value() for t in tables for r in t.records))

    influx_query_api_probe = influx_client.query_api()

    def write_influxdb_durable():
        write_influxdb()
        return wait_until_rows_visible(
            influx_row_count, total_rows, timeout=max(120.0, WAL_FLUSH_TIMEOUT * 40)
        )

    influx_write_time, influx_visible = time_write(write_influxdb_durable)
    assert influx_visible == total_rows, f"InfluxDB ingested {influx_visible:,} of {total_rows:,}"
    measure_row_build("InfluxDB", build_influx_points)
    # size_bytes=0 会记录为空，而不是零：InfluxDB 客户端 API 不提供每个 bucket 的磁盘占用，因此大小列会将该
    # 引擎留空，而不会让人误以为它免费存储了整个面板。
    results.append(BenchmarkResult("InfluxDB", "write", influx_write_time, 0, total_rows))

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # 读取：通过 pivot 合并各字段，使每个时间戳对应一条完整记录。
    influx_query_api = influx_client.query_api()

    read_flux = f"""
    from(bucket: "{influx_bucket}")
      |> range(start: 0)
      |> filter(fn: (r) => r._measurement == "ohlcv")
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
      |> keep(columns:["_time","symbol","open","high","low","close","volume","vwap","num_trades"])
    """

    def read_influxdb():
        tables = influx_query_api.query(read_flux, org=influx_org)
        rows = []
        for table in tables:
            for record in table.records:
                rows.append(record.values)
        return rows

    influx_read_time, influx_result = time_read(read_influxdb, n_runs=min(3, TIMING_RUNS))
    validate_result(influx_result, total_rows, "InfluxDB read")
    results.append(BenchmarkResult("InfluxDB", "read", influx_read_time, 0, total_rows))

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # 范围查询：Flux range() 接收 RFC-3339 时间边界；写入时已将面板时间戳转换为 UTC，因此查询边界也转换为 UTC。
    range_flux = f"""
    from(bucket: "{influx_bucket}")
      |> range(start: {range_start.replace(tzinfo=UTC).isoformat()}, stop: {range_end.replace(tzinfo=UTC).isoformat()})
      |> filter(fn: (r) => r._measurement == "ohlcv")
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
      |> keep(columns:["_time","symbol","open","high","low","close","volume","vwap","num_trades"])
    """

    def influxdb_range_query():
        tables = influx_query_api.query(range_flux, org=influx_org)
        return [r.values for table in tables for r in table.records]

    influx_range_time, influx_range_result = time_read(
        influxdb_range_query, n_runs=min(3, TIMING_RUNS)
    )
    validate_result(influx_range_result, range_expected_rows, "InfluxDB range query")
    results.append(
        BenchmarkResult("InfluxDB", "range_query", influx_range_time, 0, len(influx_range_result))
    )

# %% [markdown]
# 每个 InfluxDB 句柄使用完后都会立即释放，而不会留给解释器清理。客户端会在析构函数中注销；等解释器开始清理时，
# 注销所需的模块全局变量已经消失，因此任何未释放的句柄都会在最后一个单元运行完后，于 stderr 输出 traceback。
#
# 聚合会按日分桶，并针对每个字段采用符合 OHLCV 定义的归约方式（first、max、min、last、sum），与 TimescaleDB、
# QuestDB 和 PostgreSQL 的计算口径一致。若对所有字段一次性使用 `last()`，不仅会错误处理 open、high、low 和
# volume，而且会相对于执行混合聚合的引擎得到虚假的速度优势。

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    agg_flux = f"""
    src = from(bucket: "{influx_bucket}")
      |> range(start: 0)
      |> filter(fn: (r) => r._measurement == "ohlcv")
    open_  = src |> filter(fn: (r) => r._field == "open")
                 |> aggregateWindow(every: 1d, fn: first, createEmpty: false)
    high_  = src |> filter(fn: (r) => r._field == "high")
                 |> aggregateWindow(every: 1d, fn: max,   createEmpty: false)
    low_   = src |> filter(fn: (r) => r._field == "low")
                 |> aggregateWindow(every: 1d, fn: min,   createEmpty: false)
    close_ = src |> filter(fn: (r) => r._field == "close")
                 |> aggregateWindow(every: 1d, fn: last,  createEmpty: false)
    vol_   = src |> filter(fn: (r) => r._field == "volume")
                 |> aggregateWindow(every: 1d, fn: sum,   createEmpty: false)
    union(tables: [open_, high_, low_, close_, vol_])
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
    """

    def influxdb_ohlcv():
        tables = influx_query_api.query(agg_flux, org=influx_org)
        return [r.values for table in tables for r in table.records]

    influx_agg_time, influx_agg_result = time_read(influxdb_ohlcv, n_runs=min(3, TIMING_RUNS))
    validate_result(influx_agg_result, agg_expected_rows, "InfluxDB aggregation")
    results.append(
        BenchmarkResult("InfluxDB", "aggregation", influx_agg_time, 0, len(influx_agg_result))
    )

    print("\nInfluxDB:")
    print(f"  Write (to queryable): {influx_write_time:.3f}s | Read: {influx_read_time:.3f}s")
    report_row_build("InfluxDB", influx_write_time)
    print(f"  Range query: {influx_range_time:.3f}s ({len(influx_range_result):,} rows)")
    print(f"  OHLCV aggregation: {influx_agg_time:.3f}s ({len(influx_agg_result):,} daily bars)")

    influx_client.close()
    del influx_write_api, influx_query_api, influx_query_api_probe, influx_client
    gc.collect()
else:
    print("\n⊘ InfluxDB benchmark skipped")

# %% [markdown]
# <a id="kdbpykx-hft-industry-standard"></a>
#
# ## kdb+/PyKX（高频交易行业标准）
#
# kdb+ 广泛用于高频交易：
# - 采用内存列式存储；
# - 通过 `aj` 函数原生支持 ASOF Join；
# - 使用面向数组编程的 q 语言。
#
# **环境准备**：需要在 `~/.kx/bin/q` 放置独立 q 二进制文件，并在 `~/.kx/` 或
# `~/.pykx/` 中配置有效许可证。个人许可证可从 kx.com 获取。
#
# 本节使用连接外部 q 进程的 IPC 模式，而不是 PyKX 的嵌入式 q。前者的许可证处理
# 更稳定，也更接近生产环境的部署方式。

# %% [markdown]
# kdb+ 写入使用 `set` 将分列存储的表持久化到磁盘，这是 kdb+ 实际存储表的方式，计时也会持续到数据写入磁盘为止。
# 过去曾将 `-8!`（内存中的 IPC 序列化）计作写入，而同一张图里的其他引擎都将数据写入磁盘或服务器。这是不同的
# 操作，也正是 kdb+ 曾看起来比其他引擎快约 40 倍的原因：它并未完成同样的工作。`.Q.en` 会根据 sym 文件对
# symbol 列进行枚举，这是分列存储表所必需的；整个持久化过程都计入计时范围。

# %%
if HAS_PYKX:
    print("\n" + "=" * 70)
    print("KDB+/PYKX BENCHMARK (IPC mode)")
    print("=" * 70)

    # 启动外部 q 进程。
    Q_PORT = 5099
    q_proc = None

    try:
        print(f"Starting q server on port {Q_PORT}...")
        q_proc = subprocess.Popen(
            [str(Q_BINARY), "-p", str(Q_PORT)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        time_module.sleep(1.0)  # 等待 q 启动。

        # 检查进程是否成功启动。
        if q_proc.poll() is not None:
            stderr = q_proc.stderr.read().decode() if q_proc.stderr else ""
            raise RuntimeError(f"q process failed to start: {stderr}")

        # 通过 IPC 建立连接。
        q = kx.SyncQConnection(port=Q_PORT)
        benchmark_status["kdb+/PyKX"]["tested"] = True
        print(f"Connected to q {q('.z.K').py()} ({q('.z.k').py()})")

        # 通过 IPC 将数据转换为 kdb+ 格式。
        kdb_ohlcv = kx.toq(ohlcv_pandas)
        q["ohlcv"] = kdb_ohlcv

        KDB_DIR = BENCHMARK_DIR / f"kdb_{ACTIVE_SCALE.lower()}"
        if KDB_DIR.exists():
            shutil.rmtree(KDB_DIR)
        KDB_DIR.mkdir(parents=True, exist_ok=True)
        # PyKX 会将 Python str 转换为 q SYMBOL，因此在这里将文件句柄构造成显式的 `:path` symbol，
        # 而不在 q 内部拼接路径。
        KDB_DB_HANDLE = kx.SymbolAtom(f":{KDB_DIR}")
        KDB_TBL_HANDLE = kx.SymbolAtom(f":{KDB_DIR}/ohlcv/")

        def write_pykx():
            return q("{[dir;tbl] tbl set .Q.en[dir; ohlcv]}", KDB_DB_HANDLE, KDB_TBL_HANDLE)

        pykx_write_time, _ = time_write(write_pykx)
        pykx_size = sum(f.stat().st_size for f in KDB_DIR.rglob("*") if f.is_file())
        results.append(
            BenchmarkResult("kdb+/PyKX", "write", pykx_write_time, pykx_size, total_rows)
        )

    except Exception as e:
        print(f"\n⊘ kdb+/PyKX setup failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

# %%
if HAS_PYKX and benchmark_status["kdb+/PyKX"]["tested"]:
    try:
        # 读取：从磁盘重新载入分列存储的表并强制物化结果，与其他引擎执行全表扫描的方式一致；不会只反序列化一份
        # 从未离开内存的数据块。
        def read_pykx():
            return q("{select from get x}", KDB_TBL_HANDLE)

        pykx_read_time, pykx_read_result = time_read(read_pykx)
        validate_result(pykx_read_result.pd(), total_rows, "kdb+ read")
        results.append(BenchmarkResult("kdb+/PyKX", "read", pykx_read_time, pykx_size, total_rows))

        # 范围查询。
        def pykx_range_query():
            return q(
                "{[s;e] select from ohlcv where timestamp >= s, timestamp < e}",
                kx.TimestampAtom(range_start),
                kx.TimestampAtom(range_end),
            )

        pykx_range_time, pykx_range_result = time_read(pykx_range_query)
        validate_result(pykx_range_result.pd(), range_expected_rows, "kdb+ range query")
        results.append(
            BenchmarkResult("kdb+/PyKX", "range_query", pykx_range_time, 0, len(pykx_range_result))
        )

    except Exception as e:
        print(f"\n⊘ kdb+/PyKX read failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

# %%
if HAS_PYKX and benchmark_status["kdb+/PyKX"]["tested"]:
    try:
        # ASOF Join 是 kdb+ 的核心优势之一。
        kdb_trades = kx.toq(trades_df.to_pandas())
        kdb_quotes = kx.toq(quotes_df.to_pandas())
        q["trades"] = q("`symbol`timestamp xasc", kdb_trades)
        q["quotes"] = q("`symbol`timestamp xasc", kdb_quotes)

        def pykx_asof_join():
            return q("aj[`symbol`timestamp; trades; quotes]")

        pykx_asof_time, pykx_asof_result = time_read(pykx_asof_join)
        validate_result(pykx_asof_result.pd(), N_TICKS_TRADES, "kdb+ ASOF join")
        results.append(
            BenchmarkResult("kdb+/PyKX", "asof_join", pykx_asof_time, 0, len(pykx_asof_result))
        )

        # 聚合：按日分桶，与其他引擎保持一致。
        def pykx_ohlcv():
            return q(
                "{select o:first open, h:max high, l:min low, c:last close, v:sum volume "
                "by symbol, bar:`date$timestamp from x}",
                kdb_ohlcv,
            )

        pykx_agg_time, pykx_agg_result = time_read(pykx_ohlcv)
        validate_result(pykx_agg_result.pd(), agg_expected_rows, "kdb+ aggregation")
        results.append(
            BenchmarkResult("kdb+/PyKX", "aggregation", pykx_agg_time, 0, len(pykx_agg_result))
        )

        print(f"\nkdb+/PyKX: {pykx_size / 1e6:.1f} MB")
        print(f"  Write (splayed to disk): {pykx_write_time:.3f}s | Read: {pykx_read_time:.3f}s")
        print(f"  Range query: {pykx_range_time:.3f}s ({len(pykx_range_result):,} rows)")
        print(f"  ASOF Join (aj): {pykx_asof_time:.3f}s ({len(pykx_asof_result):,} rows)")
        print(f"  OHLCV aggregation: {pykx_agg_time:.3f}s ({len(pykx_agg_result):,} daily bars)")

        q.close()

    except Exception as e:
        print(f"\n⊘ kdb+/PyKX benchmark failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

    finally:
        # 清理 q 进程。
        if q_proc and q_proc.poll() is None:
            q_proc.terminate()
            q_proc.wait(timeout=5)
            print("q server stopped")
else:
    print("\n⊘ kdb+/PyKX benchmark skipped")

# %% [markdown]
# ---
# <a id="results-summary"></a>
#
# # 结果汇总
# ---

# %%
print("\n" + "=" * 70)
print("DATABASE BENCHMARK RESULTS")
print("=" * 70)

if results:
    results_df = pl.DataFrame(
        [
            {
                "database": r.name,
                "operation": r.operation,
                "time_s": r.time_seconds,
                "size_mb": r.size_bytes / 1e6 if r.size_bytes else None,
                "rows_per_s": r.rows_per_second,
            }
            for r in results
        ]
    )

    # 按操作汇总。
    for op in ["write", "read", "range_query", "aggregation", "asof_join"]:
        op_data = results_df.filter(pl.col("operation") == op).sort("time_s")
        if len(op_data) > 0:
            print(f"\n{op.upper().replace('_', ' ')}:")
            print(op_data.select(["database", "time_s"]))

# %% [markdown]
# <a id="the-row-construction-inside-three-of-the-write-bars"></a>
#
# ### 三个写入柱形中的逐行构造开销
#
# 这里只有接口要求每行传入一个 Python 对象的引擎，且只统计这些对象的构造时间。某个引擎未出现在此表中，并不表示
# 它的写入耗时完全来自数据库；这只表示其客户端转换发生在一个 Notebook 无法单独计时的调用内部。

# %%
if client_side_build:
    write_times = {r.name: r.time_seconds for r in results if r.operation == "write"}
    print(
        pl.DataFrame(
            [
                {
                    "database": engine,
                    "write_s": write_times[engine],
                    "client_build_s": build_s,
                    "client_share": build_s / write_times[engine],
                }
                for engine, build_s in client_side_build.items()
                if engine in write_times
            ]
        ).sort("client_share", descending=True)
    )
else:
    print(
        "No engine on this run reached its server through a per-row Python interface, "
        "so there is no separately timed row construction to report."
    )

# %% [markdown]
# <a id="the-chart"></a>
#
# ### 图表
#
# 每个面板中的引擎都按开头声明的同一读取策略计时，因此同一面板内的柱形可以比较。每个面板根据实际柱形自行选择
# x 轴尺度：数值跨度较大时使用对数轴，避免短柱难以辨认；跨度较小时使用线性轴，使柱长与耗时保持正比。对数轴上的
# 柱形从坐标轴下限而非零开始，因此两倍差异看起来可能大得多。根据实测跨度而非过去的记录选择坐标轴，可以避免在
# 本次响应的引擎集合变化时造成这种误读。
#
# 三个面板中的柱形数量不会相同，因为每个引擎只会测试其接口支持的操作：ArcticDB 会参加全表扫描计时，但有意不参与
# 范围查询；而原生支持 ASOF join 的引擎也只有少数几个。图表的替代文本根据结果统计各面板的柱形数量，而不是逐一
# 描述图形，因此不会与图像内容不一致；这对无法直接看到图表的读者尤其重要。

# %%
if results:
    _panels = [
        ("read", "Full scan", COLORS["blue"]),
        ("range_query", "Range query", COLORS["slate"]),
        ("asof_join", "ASOF join", COLORS["amber"]),
    ]

    fig = make_subplots(
        rows=1,
        cols=len(_panels),
        subplot_titles=[title for _, title, _ in _panels],
        horizontal_spacing=0.12,
    )

    for col, (op, _title, color) in enumerate(_panels, start=1):
        op_data = results_df.filter(pl.col("operation") == op).sort("time_s")
        if len(op_data) == 0:
            continue
        fig.add_trace(
            go.Bar(
                y=op_data["database"].to_list(),
                x=op_data["time_s"].to_list(),
                orientation="h",
                marker_color=color,
                text=[f"{t:.3f}s" for t in op_data["time_s"].to_list()],
                # "auto" 会将最长柱形的标签放在柱内，避免其延伸到相邻面板的 y 轴标签上；短柱形仍会在柱外显示标签。
                textposition="auto",
                cliponaxis=False,
            ),
            row=1,
            col=col,
        )
        times = op_data["time_s"].to_list()
        spread = max(times) / min(times) if min(times) > 0 else 1.0
        if spread >= LOG_AXIS_RATIO:
            fig.update_xaxes(
                title_text="Seconds (log, lower is better)",
                type="log",
                # 每个数量级设置一个刻度。默认设置还会为次刻度显示标签；在跨两个数量级的坐标轴上，标签会变成
                # "5 0.1 2 5 1 2"，其中 5 会排在 0.1 左侧。
                dtick=1,
                row=1,
                col=col,
            )
        else:
            fig.update_xaxes(title_text="Seconds (lower is better)", type="linear", row=1, col=col)

    fig.update_layout(
        title_text="Read, range-query and ASOF-join time by engine",
        height=500,
        # 固定宽度：默认约 700 px 的宽度会让八个引擎及其数值标签挤在一起。
        width=1050,
        showlegend=False,
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
        # 增大右侧边距，避免 "X.XXXs" 数值标签被裁切。
        margin=dict(l=90, r=90, t=80, b=50),
    )

    _scale_word = {"S": "Small", "M": "Medium", "L": "Large"}.get(ACTIVE_SCALE, ACTIVE_SCALE)
    print(
        f"Warm reads on a {_scale_word}-scale panel: {total_rows:,} rows, "
        f"{n_sessions} sessions, {len(results_df['database'].unique())} engines. "
        f"Range query covers the first {range_sessions} of {n_sessions} sessions "
        f"({range_share:.1%} of the panel)."
    )
    # 根据结果计数，而非手工描述；参见本单元上方的 Markdown。
    _bars = {op: results_df.filter(pl.col("operation") == op).height for op, _title, _c in _panels}
    show_plotly_with_alt(
        fig,
        "Three horizontal-bar panels titled Full scan, Range query and ASOF join. Each "
        "has one bar per database engine, ordered with the slowest at the top and the "
        "fastest at the bottom, and every bar is labelled with its time in seconds. Not "
        "every engine answers every operation, so the panels differ in height: the "
        f"full-scan panel has {_bars['read']} bars, the range-query panel "
        f"{_bars['range_query']}, and the ASOF-join panel {_bars['asof_join']}, that "
        "last one holding only the engines with a native ASOF join. Each panel's x-axis "
        "is seconds, logarithmic where the engines span a wide range and linear where "
        "they do not, with the axis label saying which.",
    )

# %%
if results:
    try:
        fig.write_image(
            OUTPUT_DIR / "server_database_comparison.png", width=1200, height=600, scale=2
        )
    except (RuntimeError, OSError) as exc:
        # 某些基准测试镜像中没有 Kaleido/Chrome。这里会明确报告，而不是静默跳过：否则书中的图表文件会缺失，
        # 且静默跳过与成功写入文件无法区分。
        print(f"PNG export skipped, the static figure was not written: {exc}")
    save_chart(fig, f"database_comparison_{ACTIVE_SCALE.lower()}")
    save_benchmark_results(results, "databases")

# %%
print("\n### BENCHMARK COVERAGE")
tested = [k for k, v in benchmark_status.items() if v["tested"]]
available = [k for k, v in benchmark_status.items() if v["available"]]
print(f"Tested: {len(tested)}/{len(available)} databases available on this machine")
print(f"Absent: {len(benchmark_status) - len(available)} of {len(benchmark_status)}")
for db in sorted(benchmark_status.keys()):
    entry = benchmark_status[db]
    if entry["tested"]:
        status = "[OK]"
    elif entry["available"]:
        status = "[FAIL]"  # 已通过可用性检查，但未执行基准测试。
    else:
        status = "absent"  # 当前环境无法访问该引擎；不报告其测试结果。
    print(f"  {status:<8}{db} ({entry['category']})")

print("\n" + "=" * 70)
print("[OK] Database benchmark complete!")
print("=" * 70)

# %% [markdown]
# 根据本次实际收集的结果列出各项操作中速度最快的引擎。未能响应的引擎不会出现在其中。

# %%
if results:
    fastest = (
        results_df.drop_nulls("time_s")
        .sort("time_s")
        .group_by("operation", maintain_order=True)
        .first()
        .select(["operation", "database", "time_s"])
    )
    print("\nFastest engine per operation (this run):")
    print(fastest)
    print(f"\nEngines benchmarked: {', '.join(sorted(results_df['database'].unique().to_list()))}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 这里不会预先指定哪个引擎最快。上方打印的是本次在你的硬件上运行所得的各项操作最快引擎，结果可能与我们的不同。
# 不同运行之间相对稳定的是结果呈现出的规律：
#
# 1. **存储布局决定扫描成本。** 将同一列连续存储并按批处理的引擎，与将同一行的数据存放在一起、回答两个字段的问题
#    却必须读取全部九个字段的引擎，读取分钟面板的方式不同。DuckDB 和 ClickHouse 属于前一类，SQLite 和
#    PostgreSQL 属于后一类；这是引擎构造方式带来的差异，也是阅读全表扫描面板时首先要关注的内容。
# 2. **范围查询与扫描回答的是不同问题**，而回测关心的是范围查询。上方窗口覆盖面板中最早的若干个交易时段；定义
#    窗口的单元会打印它实际覆盖的行数比例。按时间分区裁剪数据或遍历时间索引的引擎，无需读取其余数据就能完成查询；
#    扫描后再过滤的引擎则做不到。只按全表扫描排名会掩盖这种差异。要留意窗口覆盖比例：若窗口覆盖了整个面板，图表
#    左侧两个面板测量的其实就是同一个查询。
# 3. **写入速度和持久性是同一个数字，而非两个数字。** 这里的写入计时都在数据可查询时结束，因此通过 ILP 写入的
#    QuestDB 和 InfluxDB 等提前确认收到数据的引擎，并不会显得毫无持久化成本。
# 4. **每个写入柱形都包含客户端开销，其中三个引擎可以单独显示这部分开销。** PostgreSQL、TimescaleDB 和
#    InfluxDB 使用的接口要求每行传入一个 Python 对象；对象构造是独立表达式，因此可以单独计时。图表上方的表格
#    给出了这部分耗时。未出现在表中的引擎也有客户端开销，只是转换发生在无法与写入分开计时的调用内部。因此，应将
#    表中数据视为三个引擎客户端开销的下界，而不是全部引擎的完整拆分。
# 5. **比较结果取决于所采用的计时策略。** 上方每个引擎的数字都来自一次冷写入和多次预热读取的平均值。预热读取会
#    让使用缓冲池的引擎显得更快；在冷缓存或跨网络读取时，压缩型引擎则会受益。作出选择前，应在自己的数据写入路径
#    上重新运行基准测试。
#
# 除非提供 q 二进制文件和许可证，否则会跳过 **kdb+/PyKX**；若未完成配置，上方数据中就不会包含它。本章会介绍
# kdb+ 的适用场景，但本 Notebook 不会声称获得了未经测量的结果。
#
# **下一节**：`20_storage_benchmark_file` 比较 Parquet、Arrow、HDF5 等文件格式。
