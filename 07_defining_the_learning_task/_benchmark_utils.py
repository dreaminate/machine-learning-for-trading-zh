"""存储性能基准测试的共享工具。

本模块为本地和服务器基准测试提供通用功能：
- 生成 OHLCV 与 tick 合成数据
- 支持预热和分位数统计的计时基础设施
- 通过强制物化验证结果
- 通过 YAML 或环境变量配置
- 内存估算工具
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

warnings.filterwarnings("ignore")

# =============================================================================
# 配置
# =============================================================================

# 已移除旧版 TEST；改用 BENCHMARK_SCALE 环境变量

# 基准规模配置
# BENCHMARK_SCALE：XS、S、M、L、XL、XXL；也兼容旧版 TINY、SMALL、MEDIUM、LARGE
BENCHMARK_SCALE = os.environ.get("BENCHMARK_SCALE", "").upper()

# 章节目录路径
from utils.paths import get_chapter_dir

CHAPTER_DIR = get_chapter_dir(8)
CODE_DIR = CHAPTER_DIR / "code"

# 如果 YAML 存在，则从中加载配置
CONFIG_PATH = CODE_DIR / "benchmark_config.yaml"


def load_config() -> dict:
    """从 YAML 文件加载基准测试配置。"""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


CONFIG = load_config()

# 新版规模配置，来自 YAML 或默认值
# 格式：`{scale: {ohlcv: {symbols, rows_per_symbol, total_rows}, tick: {...}}}`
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

# 旧版规模配置，用于向后兼容
SCALE_CONFIGS = {
    "TINY": (50, 3_000, 50_000, 250_000),  # ~10MB OHLCV
    "SMALL": (100, 15_000, 500_000, 2_500_000),  # ~100MB OHLCV
    "MEDIUM": (250, 30_000, 2_000_000, 10_000_000),  # ~500MB OHLCV
    "LARGE": (500, 30_000, 5_000_000, 25_000_000),  # ~1GB OHLCV
}

# 将旧版名称映射为新版名称
LEGACY_TO_NEW = {"TINY": "M", "SMALL": "L", "MEDIUM": "L", "LARGE": "XL"}


def get_scale_config(scale: str) -> dict:
    """获取指定规模级别的配置。

    参数：
        scale：规模名称，包括 XS、S、M、L、XL、XXL，
               或旧版 TINY、SMALL、MEDIUM、LARGE

    返回：
        包含 ohlcv 和 tick 配置的字典
    """
    # 优先检查新版规模名称
    if scale in SCALE_CONFIGS_NEW:
        return SCALE_CONFIGS_NEW[scale]

    # 将旧版名称映射为新版名称
    if scale in LEGACY_TO_NEW:
        return SCALE_CONFIGS_NEW[LEGACY_TO_NEW[scale]]

    # 默认使用 S，等同于旧版 SMALL
    return SCALE_CONFIGS_NEW["S"]


# 确定当前规模
# BENCHMARK_VERBOSE 控制导入时是否输出；默认 False，保持导入过程简洁
BENCHMARK_VERBOSE = os.environ.get("BENCHMARK_VERBOSE", "0") == "1"

if BENCHMARK_SCALE and (BENCHMARK_SCALE in SCALE_CONFIGS_NEW or BENCHMARK_SCALE in SCALE_CONFIGS):
    ACTIVE_SCALE = (
        BENCHMARK_SCALE
        if BENCHMARK_SCALE in SCALE_CONFIGS_NEW
        else LEGACY_TO_NEW.get(BENCHMARK_SCALE, "S")
    )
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

# 数据库连接配置；环境变量优先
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
        "database": os.environ.get("TIMESCALE_DB", "postgres"),
    },
    "influxdb": {
        "host": os.environ.get("INFLUXDB_HOST", "localhost"),
        "port": int(os.environ.get("INFLUXDB_PORT", "8086")),
        "org": os.environ.get("INFLUXDB_ORG", "benchmark"),
        "token": os.environ.get("INFLUXDB_TOKEN", "benchmark-token"),
        "bucket": os.environ.get("INFLUXDB_BUCKET", "benchmark"),
    },
}

# WAL 刷新超时，单位为秒；较慢系统可以调整
WAL_FLUSH_TIMEOUT = int(os.environ.get("WAL_FLUSH_TIMEOUT", "3"))

# =============================================================================
# 输出目录
# =============================================================================
# 目录结构：
#   .tmp/                  - 临时数据，已被 gitignore，每次运行重新生成
#   ../output/benchmark/   - 书中表格和引用使用的结果 CSV
#   ../figures/            - 书中图表，命名格式为 figure_3_N_slug.png

# 临时基准数据：合成 OHLCV、trades 与 quotes
TMP_DIR = CHAPTER_DIR / ".tmp"
TMP_DIR.mkdir(exist_ok=True)
BENCHMARK_DIR = TMP_DIR  # 向后兼容别名

# 书中表格使用的结果；正文引用 CSV 文件
RESULTS_DIR = CHAPTER_DIR / "output" / "benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 数据类
# =============================================================================


@dataclass
class BenchmarkResult:
    """基准测试结果容器。"""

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
# 计时与验证
# =============================================================================


def drop_os_caches() -> bool:
    """清除操作系统页缓存，以准确执行冷缓存基准测试。

    需要 sudo 权限。成功返回 True，否则返回 False。
    Linux 命令：`sync; echo 3 > /proc/sys/vm/drop_caches`
    """
    import subprocess

    try:
        # 先执行 sync，将脏页写回
        subprocess.run(["sync"], check=True, timeout=30)
        # 清除缓存；需要 sudo 或相应权限
        result = subprocess.run(
            ["sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


def time_operation(func, n_runs: int = TIMING_RUNS, warmup: bool = True) -> tuple[float, Any]:
    """在预热后为函数计时，并记录分位数。

    参数：
        func：待计时函数
        n_runs：计时运行次数，默认为 TIMING_RUNS
        warmup：计时前是否运行一次以预热缓存/JIT，默认为 True

    返回：
        `(mean_time, result)`：平均执行时间和最后一次结果
        如果结果对象支持，分位数等计时统计保存在 `result.timing_stats`
    """
    # 预热运行，不计入计时
    if warmup:
        from contextlib import suppress

        with suppress(Exception):  # 预热失败不影响正式基准测试
            func()

    # 正式计时运行
    times = []
    result = None
    for _ in range(n_runs):
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    # 计算统计量
    times_array = np.array(times)
    mean_time = float(np.mean(times_array))

    # 如果结果对象支持，则将计时统计保存为元数据
    try:
        if hasattr(result, "__dict__"):
            result.timing_stats = {
                "mean": mean_time,
                "std": float(np.std(times_array)),
                "min": float(np.min(times_array)),
                "max": float(np.max(times_array)),
                "p50": float(np.percentile(times_array, 50)),
                "p95": float(np.percentile(times_array, 95)),
                "p99": float(np.percentile(times_array, 99)),
            }
    except Exception:
        pass  # 并非所有结果类型都支持 metadata

    return mean_time, result


def time_cold_cache(func, drop_caches: bool = True) -> tuple[float, Any]:
    """为单次冷缓存读取操作计时。

    为公平比较文件格式，读取前清除操作系统页缓存，
    避免 Feather 等内存映射格式从已缓存页面中获益。

    参数：
        func：待计时函数，应为文件读取操作
        drop_caches：是否先清除操作系统缓存，需要 sudo

    返回：
        `(time, result)`：执行时间与结果
    """
    if drop_caches:
        cache_dropped = drop_os_caches()
        if not cache_dropped:
            print("Warning: Could not drop OS caches (requires sudo)")

    gc.collect()
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start

    return elapsed, result


def validate_result(
    result: Any, expected_rows: int, operation: str, tolerance: float = 0.1
) -> None:
    """验证基准测试结果的行数是否合理。

    参数：
        result：待验证结果，可以是 DataFrame、list、含 `dataset` 的 dict 或 None
        expected_rows：预期行数
        operation：错误消息中使用的操作名称
        tolerance：允许的比例偏差，例如 0.1 表示 10%

    抛出：
        AssertionError：行数不合理时抛出
    """
    if result is None:
        return  # 对 None 结果跳过验证（数据库为可选依赖）

    # 根据结果类型提取行数
    if hasattr(result, "shape"):  # DataFrame 结果
        actual_rows = result.shape[0]
    elif isinstance(result, dict) and "dataset" in result:  # QuestDB 结果
        actual_rows = len(result["dataset"])
    elif isinstance(result, list):
        actual_rows = len(result)
    else:
        return  # 未知类型，跳过验证

    # 检查行数是否在容差范围内
    min_rows = int(expected_rows * (1 - tolerance))
    max_rows = int(expected_rows * (1 + tolerance))

    if not (min_rows <= actual_rows <= max_rows):
        raise AssertionError(
            f"{operation}: Expected {expected_rows:,} rows (±{tolerance:.0%}), got {actual_rows:,}"
        )


# =============================================================================
# 物化辅助函数
# =============================================================================


def force_materialize_polars(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """通过扫描全部字段，强制完整物化 Polars DataFrame。

    Feather/Arrow IPC 等内存映射格式可能只返回 handle 而不加载数据。
    本函数访问每个字段，强制读取实际数据。

    参数：
        df：Polars DataFrame 或 LazyFrame

    返回：
        数据已实际加载到内存的物化 DataFrame
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    # 访问每个字段以强制物化，而不只访问前 3 个数值字段
    # 确保全部数据实际加载，而不是仅建立内存映射
    exprs = []
    for col_name in df.columns:
        dtype = df[col_name].dtype
        if dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8):
            # 数值字段：计算总和
            exprs.append(pl.col(col_name).sum().alias(f"{col_name}_sum"))
        elif dtype == pl.String:
            # 字符串字段：计算长度总和，强制读取全部字符串数据
            exprs.append(pl.col(col_name).str.len_bytes().sum().alias(f"{col_name}_len"))
        elif dtype in (pl.Datetime, pl.Date):
            # 日期时间字段：计算最小值和最大值，强制读取
            exprs.append(pl.col(col_name).min().alias(f"{col_name}_min"))
        else:
            # 其他类型：统计非空值，强制读取
            exprs.append(pl.col(col_name).count().alias(f"{col_name}_count"))

    if exprs:
        _ = df.select(exprs).to_dict()

    return df


def force_materialize_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """通过扫描全部字段，强制完整物化 pandas DataFrame。

    参数：
        df：pandas DataFrame

    返回：
        已访问全部数据的物化 DataFrame
    """
    # 强制读取全部字段，而不只读取前 3 个数值字段
    result = {}

    # 数值字段：计算总和
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        result["numeric_sums"] = df[numeric_cols].sum().to_dict()

    # 字符串/object 字段：计算字符串总长度
    object_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(object_cols) > 0:
        result["string_lens"] = {col: df[col].astype(str).str.len().sum() for col in object_cols}

    # 日期时间字段：计算最小值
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
    """为带强制物化的读取操作计时。

    参数：
        read_func：数据读取函数，例如 pl.read_parquet、pd.read_csv
        path：文件路径
        library：`"polars"` 或 `"pandas"`

    返回：
        `(time_seconds, result)`：读取时间和 DataFrame 构成的元组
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
    """估算 DataFrame 的内存用量，单位为 MB。

    参数：
        df：Polars 或 pandas DataFrame

    返回：
        以 MB 表示的估算内存用量
    """
    if isinstance(df, pl.DataFrame):
        return df.estimated_size("mb")
    else:
        return df.memory_usage(deep=True).sum() / 1_000_000


def get_memory_usage_mb() -> float:
    """获取当前进程内存用量，单位为 MB。

    返回：
        以 MB 表示的内存用量
    """
    try:
        import psutil

        process = psutil.Process()
        return process.memory_info().rss / 1_000_000
    except ImportError:
        return 0.0


def run_with_gc(func):
    """运行函数，并在运行前后执行垃圾回收。

    参数：
        func：待运行函数

    返回：
        函数结果
    """
    gc.collect()
    result = func()
    gc.collect()
    return result


# =============================================================================
# 数据生成
# =============================================================================


def generate_ohlcv_data(
    n_symbols: int = N_SYMBOLS,
    n_rows: int = N_ROWS_PER_SYMBOL,
    seed: int = 42,
) -> pl.DataFrame:
    """生成较真实的合成 OHLCV 面板数据，完全向量化。

    创建包含多个标的和时间序列 bars 的面板数据集。
    强制满足 OHLCV 约束：H >= max(O,C)，L <= min(O,C)。

    本实现使用 numpy 数组完全向量化，可在数秒内生成 1,000 万行以上数据，
    满足 XL/XXL 规模要求。

    参数：
        n_symbols：唯一标的数量
        n_rows：每个标的的行数
        seed：用于复现结果的随机 seed

    返回：
        包含 timestamp、symbol、open、high、low、close、volume、vwap、num_trades
        字段的 Polars DataFrame
    """
    np.random.seed(seed)
    total_rows = n_symbols * n_rows

    # 一次性向量化生成全部时间戳
    base_time = np.datetime64("2024-01-01T00:00:00", "us")
    minute_offsets = np.arange(n_rows, dtype="timedelta64[m]")
    single_symbol_times = base_time + minute_offsets

    # 为全部标的平铺时间戳
    timestamps = np.tile(single_symbol_times, n_symbols)

    # 生成标的数组；每个标的重复 n_rows 次
    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    symbols = np.repeat(symbol_names, n_rows)

    # 按标的生成基准价格，再广播到全部记录
    base_prices = 100 + np.random.randn(n_symbols) * 10  # (n_symbols,)

    # 一次性生成全部记录的收益率：`(n_symbols, n_rows)`
    returns = np.random.randn(n_symbols, n_rows) * 0.001

    # 沿行轴累加，再展平
    cumret = np.cumsum(returns, axis=1)  # (n_symbols, n_rows)
    prices = (base_prices[:, np.newaxis] * np.exp(cumret)).flatten()  # (total_rows,)

    # 为全部记录生成 bar 内噪声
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

    # VWAP 近似：典型价格 `(H+L+C)/3`
    vwap = (highs + lows + closes) / 3

    # 交易笔数：与成交量成比例，并加入噪声
    num_trades = (volumes / 1000 + np.random.randint(10, 100, total_rows)).astype(np.int32)

    # 直接从 numpy 数组构建 DataFrame，尽可能采用零拷贝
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
    """生成较真实的合成 tick 数据，完全向量化。

    为提高模拟真实性，trades 与 quotes 相关，并发生在 bid/ask 附近。

    本实现使用 numpy 数组完全向量化，可在数秒内生成数百万条 ticks，
    满足 XL/XXL 规模要求。

    参数：
        n_trades：trade ticks 总数
        n_quotes：quote ticks 总数
        n_symbols：唯一标的数量
        seed：用于复现结果的随机 seed

    返回：
        `(trades_df, quotes_df)`：Polars DataFrame 元组
    """
    np.random.seed(seed)

    symbol_names = np.array([f"SYM_{i:03d}" for i in range(n_symbols)])
    base_time = np.datetime64("2024-01-01T09:30:00", "us")

    # =========================================================================
    # QUOTES：完全向量化生成
    # =========================================================================

    # 按权重将 quotes 分配给标的，使部分标的更活跃
    # 使用指数权重，让前面的标的获得更多 quotes
    weights = np.exp(-np.arange(n_symbols) * 0.1)
    weights = weights / weights.sum()
    quote_symbol_indices = np.random.choice(n_symbols, size=n_quotes, p=weights)
    quote_symbols = symbol_names[quote_symbol_indices]

    # 生成时间戳，间隔 100 微秒
    quote_timestamps = base_time + (np.arange(n_quotes) * 100).astype("timedelta64[us]")

    # 使用随机游走按标的生成中间价
    # 对每个标的生成累积随机游走，再汇集结果
    quotes_per_symbol = np.bincount(quote_symbol_indices, minlength=n_symbols)
    max_quotes_per_symbol = quotes_per_symbol.max()

    # 一次性生成全部标的的随机游走增量
    base_mids = 150 + np.random.randn(n_symbols) * 20  # 各标的的初始中间价
    walk_increments = np.random.randn(n_symbols, max_quotes_per_symbol) * 0.01
    walk_paths = base_mids[:, np.newaxis] + np.cumsum(walk_increments, axis=1)

    # 为每条 quote 从对应标的随机游走中查找价格
    # 跟踪其在各标的序列中的位置
    symbol_counters = np.zeros(n_symbols, dtype=np.int64)
    mid_prices = np.empty(n_quotes, dtype=np.float64)

    # 使用累积计数执行向量化查找
    for sym_idx in range(n_symbols):
        mask = quote_symbol_indices == sym_idx
        count = mask.sum()
        if count > 0:
            mid_prices[mask] = walk_paths[sym_idx, :count]

    # 生成 spread，为中间价的 0.01%-0.05%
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
    # TRADES：完全向量化生成
    # =========================================================================

    # 按与 quotes 相同的分布将 trades 分配给标的
    trade_symbol_indices = np.random.choice(n_symbols, size=n_trades, p=weights)
    trade_symbols = symbol_names[trade_symbol_indices]

    # 生成时间戳，间隔 100 微秒，并与 quotes 错开 50 微秒
    trade_timestamps = base_time + (np.arange(n_trades) * 100 + 50).astype("timedelta64[us]")

    # 生成数量
    trade_sizes = np.exp(np.random.randn(n_trades) * 0.3 + 5).astype(np.int64)

    # 构建初步 trades DataFrame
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

    # 使用 ASOF join，将每笔 trade 与最近 quote 匹配
    trades_with_quotes = trades_prelim.join_asof(
        quotes_df.sort(["symbol", "timestamp"]),
        on="timestamp",
        by="symbol",
        strategy="backward",
    )

    # 计算 trade 价格：25% 在 ask，25% 在 bid，50% 在 mid
    trade_sides = np.random.rand(n_trades)
    bid_arr = trades_with_quotes["bid"].to_numpy()
    ask_arr = trades_with_quotes["ask"].to_numpy()

    trade_prices = np.where(
        trade_sides < 0.25,
        ask_arr,  # 按卖一价买入（25%）
        np.where(
            trade_sides < 0.5,
            bid_arr,  # 按买一价卖出（25%）
            (bid_arr + ask_arr) / 2,  # 按中间价成交（50%）
        ),
    )

    # 处理首条 quote 之前 trades 的 NaN 价格
    trade_prices = np.where(np.isnan(trade_prices), 150.0, trade_prices)

    # 创建最终 trades DataFrame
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
# 结果存储
# =============================================================================

# 将 benchmark_type 映射为简洁文件名前缀
BENCHMARK_TYPE_TO_FILENAME = {
    "formats": "file_formats",
    "embedded": "embedded_dbs",
    "pandas_polars": "pandas_polars",
    "servers": "server_dbs",
    # 旧版映射
    "local": "local",
    "server": "server",
}


def save_benchmark_results(
    results: list[BenchmarkResult], benchmark_type: str, scale: str | None = None
) -> Path:
    """将基准测试结果保存为 CSV，供书稿使用。

    结果使用简洁文件名保存到 `output/benchmark/`，便于正文引用。
    例如：`file_formats_l.csv`、`embedded_dbs_xl.csv`。

    参数：
        results：BenchmarkResult 对象列表
        benchmark_type：`"formats"`、`"embedded"`、`"pandas_polars"`、`"servers"`
        scale：S、L、XL 等规模级别；传入 None 时自动识别

    返回：
        已保存 CSV 文件的路径
    """
    if scale is None:
        scale = ACTIVE_SCALE

    # 简洁文件名前缀
    filename_prefix = BENCHMARK_TYPE_TO_FILENAME.get(benchmark_type, benchmark_type)

    # 创建结果 DataFrame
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

    # 保存为 CSV，供书中表格和正文引用
    csv_path = RESULTS_DIR / f"{filename_prefix}_{scale.lower()}.csv"
    df.write_csv(csv_path)

    print(f"\nResults saved to: {csv_path}")
    return csv_path


# =============================================================================
# 输出配置；仅在 BENCHMARK_VERBOSE=1 或作为主程序运行时生效
# =============================================================================


def print_config() -> None:
    """输出当前基准测试配置。"""
    print(f"Scale: {ACTIVE_SCALE} ({scale_cfg['target_memory']} target)")
    print(f"   OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")
    print(f"   Ticks: {N_TICKS_TRADES:,} trades, {N_TICKS_QUOTES:,} quotes")
    print(f"   Timing runs: {TIMING_RUNS}")


# 只有明确请求时才在导入阶段输出
if BENCHMARK_VERBOSE:
    print_config()
