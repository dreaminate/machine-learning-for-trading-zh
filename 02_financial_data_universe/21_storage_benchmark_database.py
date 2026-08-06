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

# %% [markdown] papermill={"duration": 0.002264, "end_time": "2026-04-05T18:47:14.348860+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.346596+00:00", "status": "completed"}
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
# ## 数据库类别
#
# | 类别 | 示例 | 特点 |
# |------|------|------|
# | **嵌入式** | SQLite、DuckDB、ArcticDB | 进程内运行，无需服务器 |
# | **时间序列服务器** | ClickHouse、QuestDB、TimescaleDB | 面向生产规模，需要 Docker |
# | **通用数据库** | PostgreSQL、InfluxDB | 作为基准参照 |
# | **HFT 专用** | kdb+/PyKX | 交易行业常用方案 |
#
# ## 测试操作
#
# 1. **写入**：批量插入性能。
# 2. **读取**：全表扫描。
# 3. **区间查询**：7 日时间窗口，对应常见回测流程。
# 4. **OHLCV 聚合**：重采样为 bar。
# 5. **ASOF Join**：成交与报价对齐，是市场微观结构研究的关键操作。
#
# ## 快速开始
#
# ```bash
# # 仅测试嵌入式数据库，无需 Docker
# BENCHMARK_SCALE=S uv run python storage_benchmark_databases.py
#
# # 同时测试服务器数据库，需先启动 Docker
# docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb
# BENCHMARK_SCALE=L uv run python storage_benchmark_databases.py
# ```

# %% [markdown] papermill={"duration": 0.001744, "end_time": "2026-04-05T18:47:14.352749+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.351005+00:00", "status": "completed"}
# ## 环境准备

# %% papermill={"duration": 0.387845, "end_time": "2026-04-05T18:47:14.742264+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.354419+00:00", "status": "completed"}
"""面向金融时间序列的数据库引擎存储基准测试。"""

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
import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_output_dir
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
    time_operation,
    validate_result,
)

warnings.filterwarnings("ignore")

# %%
OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %% [markdown] papermill={"duration": 0.001656, "end_time": "2026-04-05T18:47:14.745786+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.744130+00:00", "status": "completed"}
# ## 检查可用数据库

# %% papermill={"duration": 0.229543, "end_time": "2026-04-05T18:47:14.976949+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.747406+00:00", "status": "completed"}
# 记录各数据库的预期状态与实测状态。
benchmark_status = {
    # 嵌入式数据库：安装相应 Python 包后即可使用。
    "SQLite": {"expected": True, "tested": False, "category": "embedded"},
    "DuckDB": {"expected": False, "tested": False, "category": "embedded"},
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

# === 检查嵌入式数据库 ===
# DuckDB 同时包含在 `benchmark`（ARM64）和 `benchmark-full`（x86）镜像中。
# ArcticDB 仅支持 x86，因此只在 `benchmark-full` 中提供。SQLite 由标准库提供。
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
benchmark_status["DuckDB"]["expected"] = True
print("[OK] DuckDB: Available")
print("[OK] SQLite: Available (built-in)")

try:
    import arcticdb as adb

    HAS_ARCTICDB = True
    benchmark_status["ArcticDB"]["expected"] = True
    print("[OK] ArcticDB: Available")
except ImportError:
    HAS_ARCTICDB = False
    print("○ ArcticDB: Not installed (x86-only — use the benchmark-full image)")

# %% papermill={"duration": 0.1, "end_time": "2026-04-05T18:47:14.850000+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.750000+00:00", "status": "completed"}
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

# %% papermill={"duration": 0.01, "end_time": "2026-04-05T18:47:14.960000+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.950000+00:00", "status": "completed"}
# PyKX/kdb+：通过外部 q 进程使用 IPC 模式。
HAS_PYKX = False
Q_BINARY: Path | None = None

# 依次检查宿主机安装位置与 Docker 挂载位置中的 q 二进制文件。
Q_BINARY_LOCATIONS = [
    Path.home() / ".kx" / "bin" / "q",  # 标准安装位置
    Path("/opt/kx/bin/q"),  # 备用系统路径
]
KX_LICENSE_DIRS = [Path.home() / ".pykx", Path.home() / ".kx"]

try:
    os.environ["PYKX_UNLICENSED"] = "1"  # 导入 PyKX 时暂不检查许可证
    import pykx as kx

    # 查找 q 二进制文件。
    for q_path in Q_BINARY_LOCATIONS:
        if q_path.exists() and q_path.is_file():
            Q_BINARY = q_path
            break

    # 检查许可证文件。
    has_license = any((d / "kc.lic").exists() or (d / "k4.lic").exists() for d in KX_LICENSE_DIRS)

    if Q_BINARY and has_license:
        HAS_PYKX = True
        benchmark_status["kdb+/PyKX"]["expected"] = True
        print("[OK] PyKX/kdb+: Available (IPC mode)")
    else:
        print("○ PyKX/kdb+: Optional (not configured)")
        if not Q_BINARY:
            print("    → Get free personal license: https://kx.com/kdb-personal-edition-download/")
            print(f"    → Install q binary to: {Q_BINARY_LOCATIONS[0]}")
        if not has_license:
            print(f"    → Place license file (kc.lic) in: {KX_LICENSE_DIRS[0]}")
except ImportError:
    print("○ PyKX/kdb+: Not installed (optional - uv pip install pykx)")

# %%
# 可用性汇总。
n_embedded = 2 + int(HAS_ARCTICDB)  # SQLite + DuckDB；x86 环境另计 ArcticDB
n_servers = sum([HAS_CLICKHOUSE, HAS_QUESTDB, HAS_TIMESCALEDB, HAS_INFLUXDB, HAS_POSTGRES])
n_hft = int(HAS_PYKX)

print(f"\n[OK] {n_embedded} embedded + {n_servers} server + {n_hft} HFT database(s) available")

if n_servers == 0:
    print("\n[WARN]  No server databases. Start Docker containers:")
    print(
        "   docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb postgres"
    )

# %% [markdown] papermill={"duration": 0.001799, "end_time": "2026-04-05T18:47:14.980817+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.979018+00:00", "status": "completed"}
# ## 生成测试数据

# %% papermill={"duration": 0.042695, "end_time": "2026-04-05T18:47:15.025187+00:00", "exception": false, "start_time": "2026-04-05T18:47:14.982492+00:00", "status": "completed"}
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

# %% [markdown] papermill={"duration": 0.00154, "end_time": "2026-04-05T18:47:15.029228+00:00", "exception": false, "start_time": "2026-04-05T18:47:15.027688+00:00", "status": "completed"}
# ---
# # 第一部分：嵌入式数据库
# ---

# %% [markdown] papermill={"duration": 0.001632, "end_time": "2026-04-05T18:47:15.032364+00:00", "exception": false, "start_time": "2026-04-05T18:47:15.030732+00:00", "status": "completed"}
# ## SQLite（嵌入式 RDBMS）
#
# SQLite 是嵌入式关系数据库：
# - 符合 ACID，数据存储在单个文件中；
# - 适合事务型负载（OLTP）；
# - 分析查询优化能力有限；
# - 不原生支持 ASOF Join。

# %% papermill={"duration": 0.615305, "end_time": "2026-04-05T18:47:15.649225+00:00", "exception": false, "start_time": "2026-04-05T18:47:15.033920+00:00", "status": "completed"}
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


gc.collect()
write_time, _ = time_operation(write_sqlite)
sqlite_size = sqlite_path.stat().st_size
results.append(BenchmarkResult("SQLite", "write", write_time, sqlite_size, total_rows))

# %% [markdown]
# ### SQLite 读取与聚合


# %%
def read_sqlite():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        df = pd.read_sql("SELECT * FROM ohlcv", conn)
    return force_materialize_pandas(df)


gc.collect()
read_time, sqlite_result = time_operation(read_sqlite)
validate_result(sqlite_result, total_rows, "SQLite read")
results.append(BenchmarkResult("SQLite", "read", read_time, sqlite_size, total_rows))

# %% [markdown]
# ### SQLite OHLCV 聚合


# %%
def sqlite_aggregation():
    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        query = """
            SELECT symbol, date(timestamp) as date,
                   MIN(open) as open, MAX(high) as high, MIN(low) as low,
                   MAX(close) as close, SUM(volume) as volume
            FROM ohlcv GROUP BY symbol, date(timestamp)
        """
        return pd.read_sql(query, conn)


gc.collect()
agg_time, agg_result = time_operation(sqlite_aggregation)
results.append(BenchmarkResult("SQLite", "aggregation", agg_time, 0, len(agg_result)))

print(f"\nSQLite: {sqlite_size / 1e6:.1f} MB")
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
print("  Note: No native ASOF join")

# %% [markdown] papermill={"duration": 0.002293, "end_time": "2026-04-05T18:47:15.653422+00:00", "exception": false, "start_time": "2026-04-05T18:47:15.651129+00:00", "status": "completed"}
# ## DuckDB（嵌入式分析引擎）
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


gc.collect()
write_time, _ = time_operation(write_duckdb, n_runs=1, warmup=False)
duckdb_size = duckdb_path.stat().st_size
results.append(BenchmarkResult("DuckDB", "write", write_time, duckdb_size, total_rows))


# 读取。
def read_duckdb():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    df = conn.execute("SELECT * FROM ohlcv").pl()
    conn.close()
    return force_materialize_polars(df)


gc.collect()
read_time, duckdb_result = time_operation(read_duckdb)
validate_result(duckdb_result, total_rows, "DuckDB read")
results.append(BenchmarkResult("DuckDB", "read", read_time, duckdb_size, total_rows))


# %%
# 聚合。
def duckdb_aggregation():
    conn = duckdb.connect(str(duckdb_path), read_only=True)
    result = conn.execute("""
        SELECT symbol, date_trunc('day', timestamp) as date,
               FIRST(open) as open, MAX(high) as high, MIN(low) as low,
               LAST(close) as close, SUM(volume) as volume
        FROM ohlcv GROUP BY symbol, date ORDER BY symbol, date
    """).pl()
    conn.close()
    return result


gc.collect()
agg_time, agg_result = time_operation(duckdb_aggregation)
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


gc.collect()
asof_time, asof_result = time_operation(duckdb_asof)
results.append(BenchmarkResult("DuckDB", "asof_join", asof_time, 0, len(asof_result)))

print(f"\nDuckDB: {duckdb_size / 1e6:.1f} MB")
print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
print(f"  ASOF Join: {asof_time:.3f}s ({N_TICKS_TRADES / asof_time / 1e6:.2f}M trades/s)")

# %% [markdown] papermill={"duration": 0.001821, "end_time": "2026-04-05T18:47:16.218340+00:00", "exception": false, "start_time": "2026-04-05T18:47:16.216519+00:00", "status": "completed"}
# ## ArcticDB（带版本控制的 DataFrame 存储）
#
# ArcticDB 面向带版本控制的时间序列存储：
# - 提供类似“DataFrame 版 Git”的版本历史与 time travel；
# - 针对金融时间序列优化；
# - 本地使用 LMDB 后端，云端支持 S3/Azure。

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

    gc.collect()
    write_time, _ = time_operation(write_arctic, n_runs=min(2, TIMING_RUNS))
    arctic_size = sum(f.stat().st_size for f in arctic_path.rglob("*") if f.is_file())
    results.append(BenchmarkResult("ArcticDB", "write", write_time, arctic_size, total_rows))

    def read_arctic():
        df = lib.read("ohlcv").data
        return force_materialize_pandas(df)

    gc.collect()
    read_time, arctic_result = time_operation(read_arctic, n_runs=min(2, TIMING_RUNS))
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

    gc.collect()
    agg_time, agg_result = time_operation(arctic_aggregation, n_runs=min(2, TIMING_RUNS))
    results.append(BenchmarkResult("ArcticDB", "aggregation", agg_time, 0, len(agg_result)))

    print(f"\nArcticDB: {arctic_size / 1e6:.1f} MB")
    print(f"  Write: {write_time:.3f}s ({total_rows / write_time / 1e6:.2f}M rows/s)")
    print(f"  Read:  {read_time:.3f}s ({total_rows / read_time / 1e6:.2f}M rows/s)")
    print(f"  Aggregation: {agg_time:.3f}s ({len(agg_result):,} daily bars)")
    print("  Note: Versioning enabled (time travel supported)")

    shutil.rmtree(arctic_path)
else:
    print("\nArcticDB benchmark skipped — install via the benchmark-full image (x86 only).")

# %% [markdown] papermill={"duration": 0.001673, "end_time": "2026-04-05T18:47:16.231854+00:00", "exception": false, "start_time": "2026-04-05T18:47:16.230181+00:00", "status": "completed"}
# ---
# # 第二部分：服务器数据库（需要 Docker）
# ---

# %% [markdown] papermill={"duration": 0.002357, "end_time": "2026-04-05T18:47:16.235952+00:00", "exception": false, "start_time": "2026-04-05T18:47:16.233595+00:00", "status": "completed"}
# ## ClickHouse（OLAP 分析引擎）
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

    ch_write_time, _ = time_operation(write_clickhouse, n_runs=1, warmup=False)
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

    ch_read_time, ch_result = time_operation(read_clickhouse, n_runs=min(3, TIMING_RUNS))
    validate_result(ch_result, total_rows, "ClickHouse read")
    results.append(BenchmarkResult("ClickHouse", "read", ch_read_time, ch_size, total_rows))

# %%
if HAS_CLICKHOUSE:
    # 聚合。
    def clickhouse_ohlcv():
        return ch_client.query_df("""
            SELECT symbol, toStartOfMinute(timestamp) as bar_time,
                   argMin(open, timestamp) as open, max(high) as high,
                   min(low) as low, argMax(close, timestamp) as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time
        """)

    ch_agg_time, ch_agg_result = time_operation(clickhouse_ohlcv, n_runs=min(3, TIMING_RUNS))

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

    ch_asof_time, ch_asof_result = time_operation(clickhouse_asof, n_runs=min(3, TIMING_RUNS))
    results.append(BenchmarkResult("ClickHouse", "asof_join", ch_asof_time, 0, len(ch_asof_result)))

    print(f"\nClickHouse: {ch_size / 1e6:.1f} MB")
    print(f"  Write: {ch_write_time:.3f}s | Read: {ch_read_time:.3f}s")
    print(f"  Aggregation: {ch_agg_time:.3f}s ({len(ch_agg_result):,} bars)")
    print(f"  ASOF Join: {ch_asof_time:.3f}s ({len(ch_asof_result):,} rows)")

    ch_client.command("DROP TABLE IF EXISTS ohlcv_benchmark")
    ch_client.command("DROP TABLE IF EXISTS ch_trades")
    ch_client.command("DROP TABLE IF EXISTS ch_quotes")
else:
    print("\n⊘ ClickHouse benchmark skipped")

# %% [markdown] papermill={"duration": 0.001865, "end_time": "2026-04-05T18:47:16.522944+00:00", "exception": false, "start_time": "2026-04-05T18:47:16.521079+00:00", "status": "completed"}
# ## QuestDB（高吞吐时间序列数据库）
#
# QuestDB 针对以下场景优化：
# - 通过 ILP 实现每秒百万行以上的高吞吐写入；
# - 提供面向时间序列的 SQL 扩展，如 `SAMPLE BY`；
# - 原生支持 ASOF JOIN。

# %%
if HAS_QUESTDB:
    print("\n" + "=" * 70)
    print("QUESTDB BENCHMARK")
    print("=" * 70)

    benchmark_status["QuestDB"]["tested"] = True
    from questdb.ingress import Sender

    def questdb_query(sql):
        url = f"http://{DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']}/exec?query={urllib.parse.quote(sql)}"
        response = urllib.request.urlopen(url, timeout=30)
        return json.loads(response.read())

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")

    questdb_query("""
        CREATE TABLE IF NOT EXISTS ohlcv_benchmark (
            timestamp TIMESTAMP, symbol SYMBOL,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume LONG, vwap DOUBLE, num_trades INT
        ) timestamp(timestamp) PARTITION BY DAY WAL
    """)

    # 通过 ILP 写入。
    def write_questdb():
        with Sender.from_conf(
            f"http::addr={DB_CONFIG['questdb']['host']}:{DB_CONFIG['questdb']['http_port']};"
        ) as sender:
            df_insert = ohlcv_pandas.copy()
            df_insert["timestamp"] = pd.to_datetime(df_insert["timestamp"])
            sender.dataframe(
                df_insert, table_name="ohlcv_benchmark", symbols=["symbol"], at="timestamp"
            )

    qdb_write_time, _ = time_operation(write_questdb, n_runs=1, warmup=False)
    time_module.sleep(WAL_FLUSH_TIMEOUT)
    results.append(BenchmarkResult("QuestDB", "write", qdb_write_time, 0, total_rows))

# %%
if HAS_QUESTDB:
    # 读取。
    def read_questdb():
        return questdb_query("SELECT * FROM ohlcv_benchmark")

    qdb_read_time, _ = time_operation(read_questdb, n_runs=min(3, TIMING_RUNS))
    results.append(BenchmarkResult("QuestDB", "read", qdb_read_time, 0, total_rows))

    # 使用 `SAMPLE BY` 聚合 OHLCV。
    def questdb_ohlcv():
        return questdb_query("""
            SELECT symbol, timestamp as bar_time,
                   first(open) as open, max(high) as high, min(low) as low,
                   last(close) as close, sum(volume) as volume
            FROM ohlcv_benchmark SAMPLE BY 1m ALIGN TO CALENDAR
        """)

    qdb_agg_time, qdb_agg_result = time_operation(questdb_ohlcv, n_runs=min(3, TIMING_RUNS))
    qdb_agg_rows = len(qdb_agg_result.get("dataset", [])) if qdb_agg_result else 0

    print("\nQuestDB:")
    print(f"  Write (ILP): {qdb_write_time:.3f}s | Read: {qdb_read_time:.3f}s")
    print(f"  OHLCV aggregation: {qdb_agg_time:.3f}s ({qdb_agg_rows} bars)")

    with contextlib.suppress(Exception):
        questdb_query("DROP TABLE IF EXISTS ohlcv_benchmark")
else:
    print("\n⊘ QuestDB benchmark skipped")

# %% [markdown] papermill={"duration": 0.003248, "end_time": "2026-04-05T18:47:19.949112+00:00", "exception": false, "start_time": "2026-04-05T18:47:19.945864+00:00", "status": "completed"}
# ## TimescaleDB（PostgreSQL + 时间序列扩展）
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

# %%
if HAS_TIMESCALEDB:
    # 写入。
    def write_timescaledb():
        data = [
            (
                row["timestamp"],
                row["symbol"],
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                int(row["volume"]),
                row["vwap"],
                int(row["num_trades"]),
            )
            for _, row in ohlcv_pandas.iterrows()
        ]
        execute_values(
            cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            data,
        )

    ts_write_time, _ = time_operation(write_timescaledb, n_runs=1, warmup=False)
    cur.execute("SELECT pg_total_relation_size('ohlcv_benchmark');")
    ts_size = cur.fetchone()[0]
    results.append(BenchmarkResult("TimescaleDB", "write", ts_write_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 读取。
    def read_timescaledb():
        cur.execute("SELECT * FROM ohlcv_benchmark;")
        return cur.fetchall()

    ts_read_time, ts_result = time_operation(read_timescaledb, n_runs=min(3, TIMING_RUNS))
    validate_result(ts_result, total_rows, "TimescaleDB read")
    results.append(BenchmarkResult("TimescaleDB", "read", ts_read_time, ts_size, total_rows))

# %%
if HAS_TIMESCALEDB:
    # 使用 `time_bucket` 聚合。
    def timescaledb_ohlcv():
        cur.execute("""
            SELECT symbol, time_bucket('1 minute', timestamp) as bar_time,
                   first(open, timestamp) as open, max(high) as high,
                   min(low) as low, last(close, timestamp) as close, sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return cur.fetchall()

    ts_agg_time, ts_agg_result = time_operation(timescaledb_ohlcv, n_runs=min(3, TIMING_RUNS))

    print(f"\nTimescaleDB: {ts_size / 1e6:.1f} MB")
    print(f"  Write: {ts_write_time:.3f}s | Read: {ts_read_time:.3f}s")
    print(f"  OHLCV aggregation: {ts_agg_time:.3f}s ({len(ts_agg_result):,} bars)")

    cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    cur.close()
    conn.close()
else:
    print("\n⊘ TimescaleDB benchmark skipped")

# %% [markdown]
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

# %%
if HAS_POSTGRES:
    # 写入。
    def write_postgres():
        data = [
            (
                row["timestamp"],
                row["symbol"],
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                int(row["volume"]),
                row["vwap"],
                int(row["num_trades"]),
            )
            for _, row in ohlcv_pandas.iterrows()
        ]
        execute_values(
            pg_cur,
            """
            INSERT INTO ohlcv_benchmark (timestamp, symbol, open, high, low, close, volume, vwap, num_trades) VALUES %s
        """,
            data,
        )

    pg_write_time, _ = time_operation(write_postgres, n_runs=1, warmup=False)
    pg_cur.execute("SELECT pg_total_relation_size('ohlcv_benchmark');")
    pg_size = pg_cur.fetchone()[0]
    results.append(BenchmarkResult("PostgreSQL", "write", pg_write_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 读取。
    def read_postgres():
        pg_cur.execute("SELECT * FROM ohlcv_benchmark;")
        return pg_cur.fetchall()

    pg_read_time, pg_result = time_operation(read_postgres, n_runs=min(3, TIMING_RUNS))
    validate_result(pg_result, total_rows, "PostgreSQL read")
    results.append(BenchmarkResult("PostgreSQL", "read", pg_read_time, pg_size, total_rows))

# %%
if HAS_POSTGRES:
    # 按分钟执行 `date_trunc`，在不使用 TimescaleDB 扩展时模拟 `time_bucket`。
    def postgres_ohlcv():
        pg_cur.execute("""
            SELECT symbol, date_trunc('minute', timestamp) as bar_time,
                   (array_agg(open ORDER BY timestamp))[1] as open,
                   max(high) as high, min(low) as low,
                   (array_agg(close ORDER BY timestamp DESC))[1] as close,
                   sum(volume) as volume
            FROM ohlcv_benchmark GROUP BY symbol, bar_time ORDER BY symbol, bar_time;
        """)
        return pg_cur.fetchall()

    pg_agg_time, pg_agg_result = time_operation(postgres_ohlcv, n_runs=min(3, TIMING_RUNS))

    print(f"\nPostgreSQL: {pg_size / 1e6:.1f} MB")
    print(f"  Write: {pg_write_time:.3f}s | Read: {pg_read_time:.3f}s")
    print(f"  OHLCV aggregation: {pg_agg_time:.3f}s ({len(pg_agg_result):,} bars)")

    pg_cur.execute("DROP TABLE IF EXISTS ohlcv_benchmark CASCADE;")
    pg_cur.close()
    pg_conn.close()
else:
    print("\n⊘ PostgreSQL benchmark skipped")

# %% [markdown]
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

    influx_client = InfluxDBClient(
        url=influx_url, token=influx_token, org=influx_org, timeout=60_000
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

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # 写入：构造 line protocol Point，并通过同步 WriteApi 分批提交。
    influx_write_api = influx_client.write_api(write_options=SYNCHRONOUS)

    _influx_ts = pd.to_datetime(ohlcv_pandas["timestamp"])
    if _influx_ts.dt.tz is None:
        _influx_ts = _influx_ts.dt.tz_localize("UTC")
    else:
        _influx_ts = _influx_ts.dt.tz_convert("UTC")
    influx_ts_pandas = _influx_ts

    def write_influxdb():
        # Point 的逐行构造计入写入耗时，与在计时函数内部构造记录的 TimescaleDB 和
        # PostgreSQL 保持同一口径。若将列表推导移到计时区间之外，会漏计序列化成本，
        # 从而使 InfluxDB 的结果偏高。
        points = [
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
            for ts, row in zip(influx_ts_pandas, ohlcv_pandas.itertuples(index=False), strict=False)
        ]
        # 分批写入，控制内存占用和单次请求大小。
        batch_size = 10_000
        for i in range(0, len(points), batch_size):
            influx_write_api.write(
                bucket=influx_bucket, org=influx_org, record=points[i : i + batch_size]
            )

    influx_write_time, _ = time_operation(write_influxdb, n_runs=1, warmup=False)
    time_module.sleep(WAL_FLUSH_TIMEOUT)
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

    influx_read_time, influx_result = time_operation(read_influxdb, n_runs=min(3, TIMING_RUNS))
    validate_result(influx_result, total_rows, "InfluxDB read")
    results.append(BenchmarkResult("InfluxDB", "read", influx_read_time, 0, total_rows))

# %%
if HAS_INFLUXDB and benchmark_status["InfluxDB"]["tested"]:
    # OHLCV 聚合：按字段采用 first/max/min/last/sum，将数据聚合为 1 分钟 bar，
    # 与 TimescaleDB、QuestDB 和 PostgreSQL 的计算口径一致。若对全部字段只执行
    # 一次 `last()`，open/high/low/volume 的语义会出错，而且相对于混合聚合引擎会
    # 得到不真实的速度优势。
    agg_flux = f"""
    src = from(bucket: "{influx_bucket}")
      |> range(start: 0)
      |> filter(fn: (r) => r._measurement == "ohlcv")
    open_  = src |> filter(fn: (r) => r._field == "open")
                 |> aggregateWindow(every: 1m, fn: first, createEmpty: false)
    high_  = src |> filter(fn: (r) => r._field == "high")
                 |> aggregateWindow(every: 1m, fn: max,   createEmpty: false)
    low_   = src |> filter(fn: (r) => r._field == "low")
                 |> aggregateWindow(every: 1m, fn: min,   createEmpty: false)
    close_ = src |> filter(fn: (r) => r._field == "close")
                 |> aggregateWindow(every: 1m, fn: last,  createEmpty: false)
    vol_   = src |> filter(fn: (r) => r._field == "volume")
                 |> aggregateWindow(every: 1m, fn: sum,   createEmpty: false)
    union(tables: [open_, high_, low_, close_, vol_])
      |> pivot(rowKey:["_time","symbol"], columnKey:["_field"], valueColumn:"_value")
    """

    def influxdb_ohlcv():
        tables = influx_query_api.query(agg_flux, org=influx_org)
        return [r.values for table in tables for r in table.records]

    influx_agg_time, influx_agg_result = time_operation(influxdb_ohlcv, n_runs=min(3, TIMING_RUNS))

    print("\nInfluxDB:")
    print(f"  Write: {influx_write_time:.3f}s | Read: {influx_read_time:.3f}s")
    print(f"  OHLCV aggregation: {influx_agg_time:.3f}s ({len(influx_agg_result):,} bars)")

    influx_client.close()
else:
    print("\n⊘ InfluxDB benchmark skipped")

# %% [markdown] papermill={"duration": 0.004298, "end_time": "2026-04-05T18:47:21.061717+00:00", "exception": false, "start_time": "2026-04-05T18:47:21.057419+00:00", "status": "completed"}
# ## kdb+/PyKX（HFT 行业常用方案）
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

        # 写入，即序列化。
        def write_pykx():
            return q("-8!", kdb_ohlcv)

        pykx_write_time, serialized = time_operation(write_pykx, warmup=False)
        pykx_size = len(bytes(serialized))
        results.append(
            BenchmarkResult("kdb+/PyKX", "write", pykx_write_time, pykx_size, total_rows)
        )

    except Exception as e:
        print(f"\n⊘ kdb+/PyKX setup failed: {e}")
        benchmark_status["kdb+/PyKX"]["tested"] = False

# %%
if HAS_PYKX and benchmark_status["kdb+/PyKX"]["tested"]:
    try:
        # 读取，即反序列化。
        def read_pykx():
            return q("-9!", serialized)

        pykx_read_time, _ = time_operation(read_pykx)
        results.append(BenchmarkResult("kdb+/PyKX", "read", pykx_read_time, pykx_size, total_rows))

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

        pykx_asof_time, pykx_asof_result = time_operation(pykx_asof_join)
        results.append(
            BenchmarkResult("kdb+/PyKX", "asof_join", pykx_asof_time, 0, len(pykx_asof_result))
        )

        # 聚合。
        def pykx_ohlcv():
            return q(
                "{select o:first open, h:max high, l:min low, c:last close, v:sum volume "
                "by symbol, bar:`minute$timestamp from x}",
                kdb_ohlcv,
            )

        pykx_agg_time, pykx_agg_result = time_operation(pykx_ohlcv)

        print(f"\nkdb+/PyKX: {pykx_size / 1e6:.1f} MB")
        print(f"  Write: {pykx_write_time:.3f}s | Read: {pykx_read_time:.3f}s")
        print(f"  ASOF Join (aj): {pykx_asof_time:.3f}s ({len(pykx_asof_result)} rows)")
        print(f"  OHLCV aggregation: {pykx_agg_time:.3f}s ({len(pykx_agg_result.pd())} bars)")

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

# %% [markdown] papermill={"duration": 0.001927, "end_time": "2026-04-05T18:47:21.081995+00:00", "exception": false, "start_time": "2026-04-05T18:47:21.080068+00:00", "status": "completed"}
# ---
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

    # 按操作类型汇总。
    for op in ["write", "read", "aggregation", "asof_join"]:
        op_data = results_df.filter(pl.col("operation") == op).sort("time_s")
        if len(op_data) > 0:
            print(f"\n{op.upper().replace('_', ' ')}:")
            print(op_data.select(["database", "time_s"]))

# %%
if results:
    # 可视化。
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Read Performance", "ASOF Join Performance"]
    )

    read_data = results_df.filter(pl.col("operation") == "read").sort("time_s")
    if len(read_data) > 0:
        fig.add_trace(
            go.Bar(
                y=read_data["database"].to_list(),
                x=read_data["time_s"].to_list(),
                orientation="h",
                marker_color="#0a1628",
                name="Read",
                text=[f"{t:.3f}s" for t in read_data["time_s"].to_list()],
                textposition="outside",
            ),
            row=1,
            col=1,
        )

# %%
if results:
    asof_data = results_df.filter(pl.col("operation") == "asof_join").sort("time_s")
    if len(asof_data) > 0:
        fig.add_trace(
            go.Bar(
                y=asof_data["database"].to_list(),
                x=asof_data["time_s"].to_list(),
                orientation="h",
                marker_color="#D4A84B",
                name="ASOF Join",
                text=[f"{t:.3f}s" for t in asof_data["time_s"].to_list()],
                textposition="outside",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title_text=f"Database Comparison (Scale: {ACTIVE_SCALE})",
        height=500,
        showlegend=False,
    )
    # 当耗时横跨多个数量级时，使用对数坐标便于比较。
    fig.update_xaxes(title_text="Seconds (log scale, lower is better)", type="log")
    fig.show()

# %%
if results:
    try:
        fig.write_image(
            OUTPUT_DIR / "server_database_comparison.png", width=1200, height=600, scale=2
        )
    except (RuntimeError, OSError):
        pass  # benchmark 镜像中可能没有 Kaleido/Chrome。
    save_chart(fig, f"database_comparison_{ACTIVE_SCALE.lower()}")
    save_benchmark_results(results, "databases")

# %%
# 覆盖情况报告。
print("\n### BENCHMARK COVERAGE")
tested = [k for k, v in benchmark_status.items() if v["tested"]]
expected = [k for k, v in benchmark_status.items() if v["expected"]]
print(f"Tested: {len(tested)}/{len(expected)} databases")
for db in sorted(benchmark_status.keys()):
    status = "[OK]" if benchmark_status[db]["tested"] else "[FAIL]"
    cat = benchmark_status[db]["category"]
    print(f"  {status} {db} ({cat})")

print("\n" + "=" * 70)
print("[OK] Database benchmark complete!")
print("=" * 70)

# %% [markdown]
# ## 要点
#
# 1. **列式引擎整体占优**：DuckDB 和 ClickHouse 凭借列式存储与向量化执行，通常能
#    提供最高的读写吞吐量。
# 2. **ASOF Join 性能差异明显**：kdb+ 原生支持亚毫秒级 ASOF Join；基于 SQL 的
#    数据库通常需要更复杂的查询模式。
# 3. **按负载选型**：嵌入式分析可选 DuckDB，大规模 OLAP 可选 ClickHouse；需要
#    PostgreSQL 兼容性时使用 TimescaleDB，高吞吐流式写入可考虑 QuestDB。
#
# **下一节**：`20_storage_benchmark_file` 比较 Parquet、Arrow、HDF5 等文件格式。
