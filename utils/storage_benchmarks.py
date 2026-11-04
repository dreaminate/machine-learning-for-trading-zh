"""存储基准测试共用工具。

本模块为本地与服务器基准测试提供共用功能：
- 生成 OHLCV 与逐笔合成数据；
- 带预热和分位数统计的计时工具；
- 通过强制物化校验结果；
- 使用 YAML 或环境变量配置；
- 内存占用估算。
"""

import gc
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml

# =============================================================================
# 配置
# =============================================================================

# 基准测试规模配置：BENCHMARK_SCALE 可取 XS、S、M、L、XL、XXL
BENCHMARK_SCALE = os.environ.get("BENCHMARK_SCALE", "").upper()

# 章节目录路径
from utils.paths import display_path, get_chapter_dir

CHAPTER_DIR = get_chapter_dir(2)
CODE_DIR = CHAPTER_DIR

# 若 YAML 存在，则从中加载配置
CONFIG_PATH = CODE_DIR / "benchmark_config.yaml"


def load_config() -> dict:
    """从 YAML 文件加载基准测试配置。"""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


CONFIG = load_config()

# 新版规模配置来自 YAML 或默认值，格式为：
# 格式：{scale: {ohlcv: {symbols, rows_per_symbol, total_rows}, tick: {...}}}
SCALE_CONFIGS_NEW = {}
if CONFIG.get("scales"):
    for scale_name, scale_cfg in CONFIG["scales"].items():
        ohlcv = scale_cfg.get("ohlcv", {})
        tick = scale_cfg.get("tick", {})
        SCALE_CONFIGS_NEW[scale_name] = {
            "ohlcv": {
                "symbols": ohlcv.get("symbols", 10),
                "rows_per_symbol": ohlcv.get("rows_per_symbol", 1000),
                "total_rows": ohlcv.get("total_rows", 10000),
            },
            "tick": {
                "symbols": tick.get("symbols", 5),
                "trades": tick.get("trades", 5000),
                "quotes": tick.get("quotes", 25000),
            },
            "target_memory": scale_cfg.get("target_memory", "1MB"),
            "description": scale_cfg.get("description", ""),
        }
else:
    # YAML 不存在时使用默认规模配置
    SCALE_CONFIGS_NEW = {
        "XS": {
            "ohlcv": {"symbols": 5, "rows_per_symbol": 200, "total_rows": 1000},
            "tick": {"symbols": 3, "trades": 500, "quotes": 2500},
            "target_memory": "100KB",
            "description": "Unit tests",
        },
        "S": {
            "ohlcv": {"symbols": 10, "rows_per_symbol": 1000, "total_rows": 10000},
            "tick": {"symbols": 5, "trades": 5000, "quotes": 25000},
            "target_memory": "1MB",
            "description": "Quick validation",
        },
        "M": {
            "ohlcv": {"symbols": 50, "rows_per_symbol": 2000, "total_rows": 100000},
            "tick": {"symbols": 10, "trades": 50000, "quotes": 250000},
            "target_memory": "10MB",
            "description": "Development",
        },
        "L": {
            "ohlcv": {"symbols": 100, "rows_per_symbol": 10000, "total_rows": 1000000},
            "tick": {"symbols": 50, "trades": 500000, "quotes": 2500000},
            "target_memory": "100MB",
            "description": "Standard benchmark",
        },
        "XL": {
            "ohlcv": {"symbols": 500, "rows_per_symbol": 20000, "total_rows": 10000000},
            "tick": {"symbols": 100, "trades": 5000000, "quotes": 25000000},
            "target_memory": "1GB",
            "description": "Scale testing",
        },
        "XXL": {
            "ohlcv": {"symbols": 1000, "rows_per_symbol": 100000, "total_rows": 100000000},
            "tick": {"symbols": 500, "trades": 50000000, "quotes": 250000000},
            "target_memory": "10GB",
            "description": "Production-scale",
        },
    }


def get_scale_config(scale: str) -> dict:
    """返回指定规模级别的配置。

    参数：
        scale: 规模名称，可取 XS、S、M、L、XL、XXL。

    返回：
        包含 ohlcv 与 tick 配置的字典。
    """
    if scale not in SCALE_CONFIGS_NEW:
        raise ValueError(f"Unknown scale {scale!r}, expected one of {list(SCALE_CONFIGS_NEW)}")
    return SCALE_CONFIGS_NEW[scale]


# 确定当前规模。BENCHMARK_VERBOSE 控制 import 时是否输出信息，默认 False，
# 以保持 import 输出整洁。
BENCHMARK_VERBOSE = os.environ.get("BENCHMARK_VERBOSE", "0") == "1"

if BENCHMARK_SCALE and BENCHMARK_SCALE in SCALE_CONFIGS_NEW:
    ACTIVE_SCALE = BENCHMARK_SCALE
    scale_cfg = get_scale_config(BENCHMARK_SCALE)
    N_SYMBOLS = scale_cfg["ohlcv"]["symbols"]
    N_ROWS_PER_SYMBOL = scale_cfg["ohlcv"]["rows_per_symbol"]
    N_TICKS_TRADES = scale_cfg["tick"]["trades"]
    N_TICKS_QUOTES = scale_cfg["tick"]["quotes"]
    TIMING_RUNS = CONFIG.get("execution", {}).get("iterations", {}).get(ACTIVE_SCALE, 3)
else:
    # 默认使用 S 规模，便于快速迭代
    ACTIVE_SCALE = "S"
    scale_cfg = get_scale_config("S")
    N_SYMBOLS = scale_cfg["ohlcv"]["symbols"]
    N_ROWS_PER_SYMBOL = scale_cfg["ohlcv"]["rows_per_symbol"]
    N_TICKS_TRADES = scale_cfg["tick"]["trades"]
    N_TICKS_QUOTES = scale_cfg["tick"]["quotes"]
    TIMING_RUNS = 3

# 数据库连接配置，可通过环境变量覆盖
# 默认值采用 `docker-compose.yml` 为随仓库提供的服务设置的值，端口采用其映射到主机的端口。
# 若默认值与仓库中唯一的服务不一致，第一个在容器外按快速开始步骤操作的读者就会遇到失败，
# 而且表现为缺少组织或数据库为空，而非配置错误。
DB_CONFIG = {
    "clickhouse": {
        "host": os.environ.get("CLICKHOUSE_HOST", "localhost"),
        "port": int(os.environ.get("CLICKHOUSE_PORT", "8123")),
    },
    "questdb": {
        "host": os.environ.get("QUESTDB_HOST", "localhost"),
        "http_port": int(os.environ.get("QUESTDB_HTTP_PORT", "9000")),
        "ilp_port": int(os.environ.get("QUESTDB_ILP_PORT", "9009")),
        "pg_port": int(os.environ.get("QUESTDB_PG_PORT", "8812")),
    },
    "timescaledb": {
        "host": os.environ.get("TIMESCALE_HOST", "localhost"),
        "port": int(os.environ.get("TIMESCALE_PORT", "5437")),
        "user": os.environ.get("TIMESCALE_USER", "postgres"),
        "password": os.environ.get("TIMESCALE_PASSWORD", "benchmark"),
        "database": os.environ.get("TIMESCALE_DB", "ml4t"),
    },
    "influxdb": {
        "host": os.environ.get("INFLUXDB_HOST", "localhost"),
        "port": int(os.environ.get("INFLUXDB_PORT", "8086")),
        "org": os.environ.get("INFLUXDB_ORG", "ml4t"),
        "token": os.environ.get("INFLUXDB_TOKEN", "benchmark-token"),
        "bucket": os.environ.get("INFLUXDB_BUCKET", "market_data"),
    },
    "postgres": {
        "host": os.environ.get("POSTGRES_HOST", "localhost"),
        "port": int(os.environ.get("POSTGRES_PORT", "5436")),
        "user": os.environ.get("POSTGRES_USER", "postgres"),
        "password": os.environ.get("POSTGRES_PASSWORD", "benchmark"),
        "database": os.environ.get("POSTGRES_DB", "ml4t"),
    },
}

# WAL 刷盘超时，单位为秒；较慢系统可调整
WAL_FLUSH_TIMEOUT = int(os.environ.get("WAL_FLUSH_TIMEOUT", "3"))

# =============================================================================
# 输出目录
# =============================================================================
# 目录结构：
#   .tmp/                  - 临时数据，由 Git 忽略，每次运行重新生成
#   ../output/benchmark/   - 供书中表格与引用使用的结果 CSV
#   ../figures/            - 书中图形，命名为 figure_3_N_slug.png

# 临时基准测试数据，包括合成 OHLCV、成交与报价
TMP_DIR = CHAPTER_DIR / ".tmp"
TMP_DIR.mkdir(exist_ok=True)
BENCHMARK_DIR = TMP_DIR  # 基准测试 Notebook 使用的别名

# 工作图表，属于临时文件，不是出版图
CHARTS_DIR = TMP_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# 书中表格结果，以 CSV 保存，供正文引用
RESULTS_DIR = CHAPTER_DIR / "output" / "benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 数据类
# =============================================================================


@dataclass
class BenchmarkResult:
    """保存基准测试结果的容器。"""

    name: str
    operation: str
    time_seconds: float
    size_bytes: int = 0
    rows: int = 0

    @property
    def rows_per_second(self) -> float:
        return self.rows / self.time_seconds if self.time_seconds > 0 else 0

    @property
    def mb_per_second(self) -> float:
        return (self.size_bytes / 1e6) / self.time_seconds if self.time_seconds > 0 else 0


# =============================================================================
# 计时与校验
# =============================================================================


def time_operation(func, n_runs: int = TIMING_RUNS, warmup: bool = True) -> tuple[float, Any]:
    """对函数进行计时，包含预热与分位数跟踪。

    参数：
        func: 待计时函数。
        n_runs: 计时运行次数，默认 ``TIMING_RUNS``。
        warmup: 正式计时前是否先运行一次以预热缓存/JIT，默认 True。

    返回：
        (mean_time, result)：平均执行时间及最后一次运行的结果。
    """
    # 预热运行不计入计时结果
    if warmup:
        from contextlib import suppress

        with suppress(Exception):  # 预热失败不属于关键错误
            func()

    # 正式计时运行
    times = []
    result = None
    for _ in range(n_runs):
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return float(np.mean(np.array(times))), result


# -----------------------------------------------------------------------------
# 计时规则
# -----------------------------------------------------------------------------
# 第 2.4 节基准测试的所有格式与引擎都采用同一计时规则。
# 同一次比较中混用规则会使图表失去意义，因此所有调用点都使用 `time_write` / `time_read`，
# 而非临时向 `time_operation` 传入不同的 n_runs/warmup 参数。
#
#   写入 -> 只运行一次，不预热，使用新建存储，并将全部持久化等待
#           （WAL 刷盘、异步写入）计入计时区间内部。
#           每个数据集只执行一次批量加载；重复执行要么会在仅追加引擎中写入重复行，
#           要么需要进行不属于被计时操作的清理。
#
#   读取 -> 一次不计时的预热后，取 TIMING_RUNS 次运行的平均值。
#           操作系统页缓存和各服务器缓冲池均处于热缓存状态，报告也明确采用这一口径。
#           客户端无法清空数据库服务器缓存，因此客户端所谓的“冷”读取，
#           对文件格式是冷的，对服务器却是热的，既不是真正的冷读取，也不可比较。
#           热缓存计时有利于内存映射格式（Feather）及所有带缓冲池的引擎，
#           Notebook 在解释结果时会说明这一点。


def time_write(func) -> tuple[float, Any]:
    """按本章写入规则计时：不预热，只写入一次。

    参数：
        func: 写入函数，必须自行创建存储，并包含所有持久化等待，
            使计时区间在数据已持久化且可查询时才结束。

    返回：
        (time_seconds, result)
    """
    gc.collect()
    return time_operation(func, n_runs=1, warmup=False)


def time_read(func, n_runs: int | None = None) -> tuple[float, Any]:
    """按本章读取规则对读取、聚合或连接计时：取热缓存下的平均值。

    参数：
        func: 读取函数，必须强制物化结果。
        n_runs: 不计时的预热之后，正式计时的运行次数，默认 TIMING_RUNS。

    返回：
        (mean_time_seconds, result)
    """
    gc.collect()
    return time_operation(func, n_runs=n_runs or TIMING_RUNS, warmup=True)


def wait_until_rows_visible(
    count_func, expected_rows: int, timeout: float = 60.0, poll_seconds: float = 0.05
) -> int:
    """阻塞等待，直到异步写入引擎报告 `expected_rows` 行。

    QuestDB（ILP + WAL）和 InfluxDB 在数据行可查询之前就确认写入。
    应在写入计时区间*内部*调用本函数，使其持久化成本与同步引擎
    PostgreSQL/TimescaleDB 一样计入该区间；同步引擎会在写入过程中支付这部分成本。
    本函数替代固定等待，后者既会低估慢速写入，又会高估快速写入。

    参数：
        count_func: 返回当前可见行数的可调用对象。
        expected_rows: 要等待的行数。
        timeout: 判为失败前的等待秒数。
        poll_seconds: 轮询间隔。

    返回：
        达到 `expected_rows` 时的可见行数。

    异常：
        TimeoutError: 数据行始终不可见时抛出。绝不返回不足的行数：
            无提示的不完整写入会产生看似很快却错误的写入耗时，以及下游错误的读取行数。
    """
    deadline = time.perf_counter() + timeout
    visible = 0
    while time.perf_counter() < deadline:
        visible = count_func()
        if visible >= expected_rows:
            return visible
        time.sleep(poll_seconds)
    raise TimeoutError(
        f"Only {visible:,} of {expected_rows:,} rows visible after {timeout:.0f}s; "
        "ingestion did not complete."
    )


def validate_result(
    result: Any, expected_rows: int, operation: str, tolerance: float = 0.0
) -> None:
    """检查基准测试结果是否返回了查询已知应产生的行数。

    每项被测查询都是确定的，运行前就知道答案，因此默认要求精确一致。
    接近正确仍是错误，不能容许；否则被截断的结果反而会在图上显示为最快。

    参数：
        result: 待校验结果，可为 DataFrame、列表、含 'dataset' 的字典或 None。
        expected_rows: 预期行数。
        operation: 错误信息中的操作名称。
        tolerance: 允许的比例偏差。默认零，除非调用方能够解释其查询为何不是完全确定的。

    异常：
        AssertionError: 行数不合理时抛出。
    """
    if result is None:
        return  # None 结果对应可选数据库，跳过校验

    # 根据结果类型提取行数
    if hasattr(result, "shape"):  # DataFrame 结果
        actual_rows = result.shape[0]
    elif isinstance(result, dict) and "dataset" in result:  # QuestDB 结果
        actual_rows = len(result["dataset"])
    elif isinstance(result, list):
        actual_rows = len(result)
    else:
        return  # 未知类型，跳过校验

    # 检查行数是否处于容差范围内
    min_rows = int(expected_rows * (1 - tolerance))
    max_rows = int(expected_rows * (1 + tolerance))

    if not (min_rows <= actual_rows <= max_rows):
        raise AssertionError(
            f"{operation}: Expected {expected_rows:,} rows (±{tolerance:.0%}), got {actual_rows:,}"
        )


# =============================================================================
# 强制物化辅助函数
# =============================================================================


def force_materialize_polars(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """扫描全部字段，强制完整物化 Polars DataFrame。

    Feather/Arrow IPC 等内存映射格式可能只返回句柄而不实际加载数据。
    本函数通过访问每个字段，确保数据真正被读取。

    参数：
        df: Polars DataFrame 或 LazyFrame。

    返回：
        已实际加载到内存的物化 DataFrame。
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    # 访问每个字段，而不只是前三个数值字段，以确保全部数据实际加载，而非仅建立
    # 内存映射。
    exprs = []
    for col_name in df.columns:
        dtype = df[col_name].dtype
        if dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8):
            # 数值字段：计算总和
            exprs.append(pl.col(col_name).sum().alias(f"{col_name}_sum"))
        elif dtype == pl.String:
            # 字符串字段：计算总长度，强制读取全部字符串数据
            exprs.append(pl.col(col_name).str.len_bytes().sum().alias(f"{col_name}_len"))
        elif dtype in (pl.Datetime, pl.Date):
            # Datetime 字段：计算最小值与最大值，强制读取
            exprs.append(pl.col(col_name).min().alias(f"{col_name}_min"))
        else:
            # 其他类型：统计非空值，强制读取
            exprs.append(pl.col(col_name).count().alias(f"{col_name}_count"))

    if exprs:
        _ = df.select(exprs).to_dict()

    return df


def force_materialize_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """扫描全部字段，强制完整物化 pandas DataFrame。

    参数：
        df: pandas DataFrame。

    返回：
        所有数据均已访问的物化 DataFrame。
    """
    # 强制读取全部字段，而不只是前三个数值字段
    result = {}

    # 数值字段：计算总和
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        result["numeric_sums"] = df[numeric_cols].sum().to_dict()

    # 字符串或 object 字段：计算字符串总长度
    object_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(object_cols) > 0:
        result["string_lens"] = {col: df[col].astype(str).str.len().sum() for col in object_cols}

    # Datetime 字段：计算最小值
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(datetime_cols) > 0:
        result["datetime_mins"] = {col: df[col].min() for col in datetime_cols}

    # 强制执行计算
    _ = result

    return df


def read_with_materialization(
    read_func,
    path: Path,
    library: str = "polars",
) -> tuple[float, Any]:
    """在强制物化条件下测量读取操作。

    参数：
        read_func: 数据读取函数，例如 ``pl.read_parquet``、``pd.read_csv``。
        path: 文件路径。
        library: ``"polars"`` 或 ``"pandas"``。

    返回：
        ``(time_seconds, result)``，即读取时间与 DataFrame。
    """
    gc.collect()

    start = time.perf_counter()
    df = read_func(path)

    # 强制物化
    if library == "polars":
        df = force_materialize_polars(df)
    else:
        df = force_materialize_pandas(df)

    elapsed = time.perf_counter() - start
    return elapsed, df


# =============================================================================
# 内存工具
# =============================================================================


def estimate_memory_mb(df: pl.DataFrame | pd.DataFrame) -> float:
    """估算 DataFrame 的内存占用，单位为 MB。

    参数：
        df: Polars 或 pandas DataFrame。

    返回：
        估算内存占用，单位为 MB。
    """
    if isinstance(df, pl.DataFrame):
        return df.estimated_size("mb")
    else:
        return df.memory_usage(deep=True).sum() / 1_000_000


def get_memory_usage_mb() -> float:
    """获取当前进程内存占用，单位为 MB。

    返回：
        内存占用，单位为 MB。
    """
    import psutil

    process = psutil.Process()
    return process.memory_info().rss / 1_000_000


def run_with_gc(func):
    """在函数运行前后执行垃圾回收。

    参数：
        func: 待运行函数。

    返回：
        函数结果。
    """
    gc.collect()
    result = func()
    gc.collect()
    return result


def save_chart(fig: go.Figure, name: str) -> None:
    """将图表保存为 HTML 文件，不打开浏览器。"""
    path = CHARTS_DIR / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print(f"Chart saved: {display_path(path)}")


# =============================================================================
# 数据生成
# =============================================================================


# 美国股票常规交易时段为美东时间 09:30-16:00，包含开盘那一分钟，
# 即每个交易日 390 根一分钟 K 线。
SESSION_OPEN_MINUTE = 9 * 60 + 30
SESSION_BARS = 390
SESSION_START_DATE = "2024-01-02"  # 2024 年首个工作日


def session_minute_grid(n_rows: int, start_date: str = SESSION_START_DATE) -> np.ndarray:
    """生成按交易时段排列的 `n_rows` 个一分钟 K 线时间戳。

    K 线覆盖连续工作日的 09:30-16:00，因此时间网格包含真实分钟面板中的隔夜与周末缺口。
    这对基准测试有两个作用：按日历日期范围查询会选取符合实际的面板比例；
    将分钟 K 线重采样为日 K 线会真正减少数据量，而非几乎保持原样。

    参数：
        n_rows: 要生成的 K 线数量。
        start_date: 首个交易时段的日期，非工作日时向后移至工作日。

    返回：
        长度为 `n_rows`、严格递增的 numpy datetime64[us] 数组。
    """
    n_sessions = int(np.ceil(n_rows / SESSION_BARS))
    session_days = np.busday_offset(
        np.datetime64(start_date, "D"), np.arange(n_sessions), roll="forward"
    )
    session_open = session_days.astype("datetime64[m]") + np.timedelta64(SESSION_OPEN_MINUTE, "m")
    bar_offsets = np.arange(SESSION_BARS, dtype="timedelta64[m]")
    grid = (session_open[:, np.newaxis] + bar_offsets[np.newaxis, :]).ravel()
    return grid[:n_rows].astype("datetime64[us]")


def generate_ohlcv_data(
    n_symbols: int = N_SYMBOLS,
    n_rows: int = N_ROWS_PER_SYMBOL,
    seed: int = 42,
) -> pl.DataFrame:
    """生成贴近实际的合成 OHLCV 面板数据，完全向量化。

    为 `n_symbols` 个标的生成连续常规交易时段的一分钟 K 线面板，每个交易时段 390 根 K 线。
    强制满足 OHLCV 约束：H >= max(O,C)、L <= min(O,C)。

    所有标的共享同一个交易时段网格，这正是同步 K 线面板的形式：
    每个标的都在同一交易时段的同一分钟生成一根 K 线。
    共享网格和低基数标的列是 K 线面板的真实属性，并非生成器制造的假象；
    它们带来的字典编码和差分编码效果，也是格式比较所衡量的内容之一。

    本实现完全使用 NumPy 数组向量化，可在数秒内生成超过 1,000 万行，
    满足 XL/XXL 规模的要求。

    参数：
        n_symbols: 不同标的的数量。
        n_rows: 每个标的一分钟 K 线的数量。
        seed: 用于复现的随机种子。

    返回：
        含 timestamp、symbol、open、high、low、close、volume、vwap、num_trades 列的 Polars DataFrame。
    """
    np.random.seed(seed)
    total_rows = n_symbols * n_rows

    # 一个考虑交易时段的分钟网格，由所有标的共享，见文档字符串。
    single_symbol_times = session_minute_grid(n_rows)
    timestamps = np.tile(single_symbol_times, n_symbols)

    # 生成 symbol 数组，每个标的重复 n_rows 次
    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    symbols = np.repeat(symbol_names, n_rows)

    # 为各标的生成基础价格，再广播到全部记录
    base_prices = 100 + np.random.randn(n_symbols) * 10  # (n_symbols,)

    # 一次性生成全部收益，形状为 (n_symbols, n_rows)
    returns = np.random.randn(n_symbols, n_rows) * 0.001

    # 沿时间轴累计求和后展平
    cumret = np.cumsum(returns, axis=1)  # (n_symbols, n_rows)
    prices = (base_prices[:, np.newaxis] * np.exp(cumret)).flatten()  # (total_rows,)

    # 为全部记录生成 K 线内噪声
    noise = np.abs(np.random.randn(total_rows)) * 0.002

    # 生成 OHLC
    opens = prices * (1 - noise * 0.5)
    closes = prices * (1 + noise * 0.5)
    highs_raw = prices * (1 + noise)
    lows_raw = prices * (1 - noise)

    # 强制满足 OHLC 约束：H >= max(O,C)，L <= min(O,C)
    highs = np.maximum(np.maximum(opens, closes), highs_raw)
    lows = np.minimum(np.minimum(opens, closes), lows_raw)

    # 按对数正态分布生成成交量
    volumes = np.exp(np.random.randn(total_rows) * 0.5 + 10).astype(np.int64)

    # 以典型价格 (H+L+C)/3 近似 VWAP
    vwap = (highs + lows + closes) / 3

    # 生成成交笔数，与成交量成比例并加入噪声
    num_trades = (volumes / 1000 + np.random.randint(10, 100, total_rows)).astype(np.int32)

    # 直接由 NumPy 数组构建 DataFrame，尽可能采用零拷贝
    df = pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbols,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "vwap": vwap,
            "num_trades": num_trades,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Int64,
            "vwap": pl.Float64,
            "num_trades": pl.Int32,
        },
    )

    return df


def generate_tick_data(
    n_trades: int = N_TICKS_TRADES,
    n_quotes: int = N_TICKS_QUOTES,
    n_symbols: int = N_SYMBOLS,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """以全向量化方式生成贴近实际的逐笔合成数据。

    成交与报价相关，成交价位于买卖报价附近，以接近实际市场结构。

    实现完全基于 NumPy 数组向量化，可在数秒内生成数百万条逐笔记录，满足 XL/XXL
    规模测试要求。

    参数：
        n_trades: 逐笔成交总数。
        n_quotes: 逐笔报价总数。
        n_symbols: 唯一标的数量。
        seed: 保证可复现的随机种子。

    返回：
        ``(trades_df, quotes_df)``，即两个 Polars DataFrame。
    """
    np.random.seed(seed)

    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    base_time = np.datetime64("2024-01-01T09:30:00", "us")

    # =========================================================================
    # 报价：全向量化生成
    # =========================================================================

    # 按权重将报价分配到标的，使部分标的更活跃；采用指数权重，使前部标的获得
    # 更多报价。
    weights = np.exp(-np.arange(n_symbols) * 0.1)
    weights = weights / weights.sum()
    quote_symbol_indices = np.random.choice(n_symbols, size=n_quotes, p=weights)
    quote_symbols = symbol_names[quote_symbol_indices]

    # 生成时间戳，相邻记录间隔 100 微秒
    quote_timestamps = base_time + (np.arange(n_quotes) * 100).astype("timedelta64[us]")

    # 使用随机游走生成各标的中间价：先为每个标的生成累计随机游走，再按记录提取
    quotes_per_symbol = np.bincount(quote_symbol_indices, minlength=n_symbols)
    max_quotes_per_symbol = quotes_per_symbol.max()

    # 一次性生成全部标的的随机游走增量
    base_mids = 150 + np.random.randn(n_symbols) * 20  # 各标的起始中间价
    walk_increments = np.random.randn(n_symbols, max_quotes_per_symbol) * 0.01
    walk_paths = base_mids[:, np.newaxis] + np.cumsum(walk_increments, axis=1)

    # 对每条报价，从对应标的随机游走中查找价格，并跟踪其在标的序列中的位置
    symbol_counters = np.zeros(n_symbols, dtype=np.int64)
    mid_prices = np.empty(n_quotes, dtype=np.float64)

    # 使用累计计数执行向量化查找
    for sym_idx in range(n_symbols):
        mask = quote_symbol_indices == sym_idx
        count = mask.sum()
        if count > 0:
            mid_prices[mask] = walk_paths[sym_idx, :count]

    # 生成价差，范围为中间价的 0.01%-0.05%
    spread_pct = 0.0001 + np.abs(np.random.randn(n_quotes)) * 0.0002
    spreads = mid_prices * spread_pct
    bids = mid_prices - spreads / 2
    asks = mid_prices + spreads / 2

    # 按对数正态分布生成数量
    bid_sizes = np.exp(np.random.randn(n_quotes) * 0.3 + 5).astype(np.int64)
    ask_sizes = np.exp(np.random.randn(n_quotes) * 0.3 + 5).astype(np.int64)

    quotes_df = pl.DataFrame(
        {
            "timestamp": quote_timestamps,
            "symbol": quote_symbols,
            "bid": bids,
            "ask": asks,
            "bid_size": bid_sizes,
            "ask_size": ask_sizes,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "bid": pl.Float64,
            "ask": pl.Float64,
            "bid_size": pl.Int64,
            "ask_size": pl.Int64,
        },
    )

    # =========================================================================
    # 成交：全向量化生成
    # =========================================================================

    # 按与报价相同的分布将成交分配到标的
    trade_symbol_indices = np.random.choice(n_symbols, size=n_trades, p=weights)
    trade_symbols = symbol_names[trade_symbol_indices]

    # 生成时间戳，相邻记录间隔 100 微秒，并相对报价偏移 50 微秒
    trade_timestamps = base_time + (np.arange(n_trades) * 100 + 50).astype("timedelta64[us]")

    # 生成成交数量
    trade_sizes = np.exp(np.random.randn(n_trades) * 0.3 + 5).astype(np.int64)

    # 构建初步成交 DataFrame
    trades_prelim = pl.DataFrame(
        {
            "timestamp": trade_timestamps,
            "symbol": trade_symbols,
            "price": np.zeros(n_trades),  # 占位值
            "size": trade_sizes,
        },
        schema={
            "timestamp": pl.Datetime("us"),
            "symbol": pl.String,
            "price": pl.Float64,
            "size": pl.Int64,
        },
    )

    # 使用 ASOF 连接，将每笔成交与最近报价匹配。
    #
    # 指定 `by` 分组后，Polars 无法校验排序情况，因此无论数据框是否已排序，都会对此类连接发出警告。
    # 这里按构造就保证有序：成交时间戳是严格递增的等差序列，在每个标的分组内也递增。
    # 只抑制这一条具体警告，而不屏蔽整个类别，因此其他地方真正的排序问题仍会显示给读者。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sortedness of columns cannot be checked when 'by' groups provided",
            category=UserWarning,
        )
        trades_with_quotes = trades_prelim.join_asof(
            quotes_df.sort(["symbol", "timestamp"]),
            on="timestamp",
            by="symbol",
            strategy="backward",
        )

    # 计算成交价：25% 按卖价、25% 按买价、50% 按中间价
    trade_sides = np.random.rand(n_trades)
    bid_arr = trades_with_quotes["bid"].to_numpy()
    ask_arr = trades_with_quotes["ask"].to_numpy()

    trade_prices = np.where(
        trade_sides < 0.25,
        ask_arr,  # 买入按卖价成交，占 25%
        np.where(
            trade_sides < 0.5,
            bid_arr,  # 卖出按买价成交，占 25%
            (bid_arr + ask_arr) / 2,  # 中间价（50%）
        ),
    )

    # 处理首条报价之前成交导致的 NaN 价格
    trade_prices = np.where(np.isnan(trade_prices), 150.0, trade_prices)

    # 构建最终成交 DataFrame
    trades_df = pl.DataFrame(
        {
            "timestamp": trades_with_quotes["timestamp"],
            "symbol": trades_with_quotes["symbol"],
            "price": trade_prices,
            "size": trades_with_quotes["size"],
        }
    )

    return trades_df, quotes_df


# =============================================================================
# 结果保存
# =============================================================================

# 将 benchmark_type 映射为规范文件名前缀
BENCHMARK_TYPE_TO_FILENAME = {
    "formats": "file_formats",
    "embedded": "embedded_dbs",
    "pandas_polars": "pandas_polars",
    "servers": "server_dbs",
    # 兼容旧版映射
    "local": "local",
    "server": "server",
}


def save_benchmark_results(
    results: list[BenchmarkResult], benchmark_type: str, scale: str | None = None
) -> Path:
    """将基准测试结果保存为供本书出版使用的 CSV。

    结果以规范文件名保存到 ``output/benchmark/``，便于正文引用，例如
    ``file_formats_l.csv``、``embedded_dbs_xl.csv``。

    参数：
        results: ``BenchmarkResult`` 对象列表。
        benchmark_type: ``"formats"``、``"embedded"``、``"pandas_polars"``
            或 ``"servers"``。
        scale: S、L、XL 等规模级别；None 表示自动识别。

    返回：
        已保存 CSV 文件的 Path。
    """
    if scale is None:
        scale = ACTIVE_SCALE

    # 规范文件名前缀
    filename_prefix = BENCHMARK_TYPE_TO_FILENAME.get(benchmark_type, benchmark_type)

    # 构建结果 DataFrame
    df = pl.DataFrame(
        [
            {
                "benchmark_type": benchmark_type,
                "scale": scale,
                "technology": r.name,
                "operation": r.operation,
                "time_seconds": r.time_seconds,
                "size_mb": r.size_bytes / 1_000_000 if r.size_bytes else None,
                "rows": r.rows if r.rows else None,
                "rows_per_second": r.rows_per_second if r.rows else None,
                "mb_per_second": r.mb_per_second if r.size_bytes else None,
                "timestamp": pd.Timestamp.now().isoformat(),
                "n_symbols": N_SYMBOLS,
                "n_rows_per_symbol": N_ROWS_PER_SYMBOL,
            }
            for r in results
        ]
    )

    # 保存为 CSV，供书中表格与正文引用
    csv_path = RESULTS_DIR / f"{filename_prefix}_{scale.lower()}.csv"
    df.write_csv(csv_path)

    print(f"\n📁 Results saved to: {display_path(csv_path)}")
    return csv_path


# =============================================================================
# 输出配置，仅在 BENCHMARK_VERBOSE=1 或作为主程序运行时启用
# =============================================================================


def print_config() -> None:
    """输出当前基准测试配置。"""
    print(f"📊 Scale: {ACTIVE_SCALE} ({scale_cfg['target_memory']} target)")
    print(f"   OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")
    print(f"   Ticks: {N_TICKS_TRADES:,} trades, {N_TICKS_QUOTES:,} quotes")
    print(f"   Timing runs: {TIMING_RUNS}")


# 仅在显式请求时于导入阶段输出
if BENCHMARK_VERBOSE:
    print_config()
