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
# # pandas 与 Polars：DataFrame 库基准测试
#
# **Docker 镜像**：`ml4t`
#
# **目的**：比较 pandas 与 Polars 在量化机器学习管线常见金融数据操作上的性能。
# 本次测试针对锁定的运行环境（pandas 2.3.3、Polars 1.41+）；下方版本检测单元会
# 说明 pandas 3.0 的性能特性（Copy-on-Write、PyArrow string）是否启用。
#
# **学习目标**：
# - 理解两个库在不同操作上的性能特征；
# - 根据操作类型和数据规模选择 pandas 或 Polars；
# - 理解 pandas 3.0 的 Copy-on-Write 与 PyArrow string 带来的变化，并判断当前
#   pandas 是否启用这些特性；
# - 测量大规模金融数据集的内存效率。
#
# **对应章节**：第 2 章 §2.4（数据存储），结合文件与数据库基准结果讨论 DataFrame
# 引擎的选型取舍。
#
# **前置知识**：pandas/Polars 基础，以及前述存储基准测试。
#
# ## 测试类别
#
# | 类别 | 操作 | 金融应用场景 |
# |------|------|--------------|
# | A：Rolling | SMA、EMA、rolling std、Sharpe | 时间序列特征 |
# | B：GroupBy | OHLCV 重采样、截面统计 | bar 构建 |
# | C：Window | Z-score、分位数排名、滞后项 | 标准化特征 |
# | D：Filtering | 多条件谓词 | 期权链筛选 |
# | E：Join | ASOF（成交与报价）、anti-join | 逐笔数据匹配 |
# | F：Lazy/Streaming | Parquet scan、predicate pushdown | 大文件处理 |
# | G：Memory | 峰值用量、内存分配模式 | 资源约束分析 |
# | H：String | contains、extract、replace | 标的代码处理 |
#
# ## 快速开始
#
# ```bash
# # 开发测试（S 规模）
# BENCHMARK_SCALE=S docker compose run --rm ml4t python 02_financial_data_universe/22_pandas_polars_benchmark.py
#
# # 标准基准测试（L 规模）
# BENCHMARK_SCALE=L docker compose run --rm ml4t python 02_financial_data_universe/22_pandas_polars_benchmark.py
#
# # 扩展性测试（XL 规模）
# BENCHMARK_SCALE=XL docker compose run --rm ml4t python 02_financial_data_universe/22_pandas_polars_benchmark.py
# ```

# %% [markdown]
# ## 环境准备与版本检测

# %%
"""系统比较 pandas 与 Polars 在金融数据操作上的性能。"""

import gc
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import psutil
from IPython.display import display
from plotly.subplots import make_subplots

from utils.reproducibility import set_global_seeds
from utils.storage_benchmarks import (
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    RESULTS_DIR,
    TIMING_RUNS,
    estimate_memory_mb,
    generate_ohlcv_data,
    generate_tick_data,
    get_scale_config,
    time_operation,
)
from utils.style import COLORS

warnings.filterwarnings("ignore")


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ### 版本与特性检测
#
# pandas 3.0 引入了多项影响性能的变化。下面的单元检查当前安装版本是否启用这些特性；
# 锁定环境使用 pandas 2.3.3，因此默认未启用：
# - **Copy-on-Write（CoW）**：3.0 中默认启用，内部 view 采用修改时复制语义；
# - **PyArrow 后端 string**：3.0 的默认字符串 dtype，可改善内存占用和字符串操作；
# - **新的 `pd.col()` API**：在 assign/groupby 中提供更清晰的列引用方式。

# %%
# 检测版本。
PANDAS_VERSION = pd.__version__
POLARS_VERSION = pl.__version__

print("=" * 70)
print("DATAFRAME LIBRARY BENCHMARK")
print("=" * 70)
print(f"\npandas version: {PANDAS_VERSION}")
print(f"Polars version: {POLARS_VERSION}")

# 检测 pandas 3.0 特性。
PANDAS_MAJOR = int(PANDAS_VERSION.split(".")[0])
IS_PANDAS_3 = PANDAS_MAJOR >= 3

# 检查 Copy-on-Write 状态；pandas 3.0 默认启用。
try:
    COW_ENABLED = pd.options.mode.copy_on_write
except AttributeError:
    COW_ENABLED = False

# 检查 PyArrow string dtype；pandas 3.0 默认采用该 dtype。
try:
    test_series = pd.Series(["test"])
    PYARROW_STRINGS = "pyarrow" in str(test_series.dtype) or test_series.dtype == "string"
except Exception:
    PYARROW_STRINGS = False

print("\npandas 3.0 features:")
print(f"  Copy-on-Write: {'enabled' if COW_ENABLED else 'disabled'}")
print(f"  PyArrow strings: {'yes' if PYARROW_STRINGS else 'no'}")

# 配置 Polars streaming；1.37 及以上版本需要显式启用新引擎。
POLARS_STREAMING = False
try:
    pl.Config.set_engine_affinity(engine="streaming")
    POLARS_STREAMING = True
    print("\nPolars streaming engine: enabled")
except Exception:
    print("\nPolars streaming engine: not available (requires 1.37+)")

# %% [markdown]
# ## 生成测试数据
#
# 使用与存储基准测试相同的合成 OHLCV 和逐笔数据生成器，使各组结果保持可比。

# %%
scale_cfg = get_scale_config(ACTIVE_SCALE)
print(f"\nScale: {ACTIVE_SCALE} ({scale_cfg['target_memory']} target)")
print(f"OHLCV: {N_SYMBOLS} symbols × {N_ROWS_PER_SYMBOL:,} rows/symbol")

print("\n=== Generating synthetic data ===\n")

# 生成 Polars 原生 OHLCV 数据。
ohlcv_pl = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
total_rows = len(ohlcv_pl)
print(f"OHLCV: {total_rows:,} rows ({estimate_memory_mb(ohlcv_pl):.1f} MB)")

# 转换为 pandas；在 pandas 3.0 中会触发 CoW 语义。
ohlcv_pd = ohlcv_pl.to_pandas()
print(f"pandas memory: {ohlcv_pd.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# 生成 Join 基准测试所需的逐笔数据。
trades_pl, quotes_pl = generate_tick_data(
    n_symbols=min(N_SYMBOLS, 50),  # 将逐笔数据的标的数量限制在 50 个以内。
    seed=42,
)
n_trades = len(trades_pl)
n_quotes = len(quotes_pl)
print(f"Trades: {n_trades:,} rows")
print(f"Quotes: {n_quotes:,} rows")

# 将逐笔数据转换为 pandas。
trades_pd = trades_pl.to_pandas()
quotes_pd = quotes_pl.to_pandas()

# 保存测试结果。
results = []


# %% [markdown]
# ## 辅助函数
#
# 强制物化结果，保证计时口径一致。两个库在部分场景中都会延迟实际计算：Polars
# 显式采用 lazy evaluation，pandas 则可能通过 CoW 延后复制。


# %%
def force_eval_pandas(df: pd.DataFrame) -> None:
    """访问全部数据，强制 pandas DataFrame 完成计算。"""
    # 对数值列求和。
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        _ = df[numeric_cols].sum().sum()
    # 对实际字符串列计算长度。
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols[:2]:  # 限制列数，避免字符串操作主导计时。
        try:
            if df[col].dtype == "object" or "string" in str(df[col].dtype):
                _ = df[col].astype(str).str.len().sum()
        except Exception:
            pass  # 实际类型不支持字符串操作时跳过。


# %%
def force_eval_polars(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """强制 Polars DataFrame 完成计算。"""
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    # 访问数值列。
    numeric_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Int64)]
    if numeric_cols:
        _ = df.select([pl.col(c).sum() for c in numeric_cols[:5]]).to_dict()
    return df


# %% [markdown]
# ### 基准测试执行器
# 对两个库的同一操作计时并汇总结果。


# %%
def benchmark_operation(
    name: str,
    category: str,
    pandas_func,
    polars_func,
    n_runs: int = TIMING_RUNS,
) -> dict:
    """比较同一操作在两个库中的执行性能。

    返回包含两个库计时结果的字典。
    """
    # pandas 基准测试。
    gc.collect()
    pd_time, pd_result = time_operation(pandas_func, n_runs=n_runs)

    # Polars 基准测试。
    gc.collect()
    pl_time, pl_result = time_operation(polars_func, n_runs=n_runs)

    # 计算 Polars 相对 pandas 的加速倍数。
    speedup = pd_time / pl_time if pl_time > 0 else float("inf")

    result = {
        "category": category,
        "operation": name,
        "pandas_time": pd_time,
        "polars_time": pl_time,
        "speedup": speedup,
    }

    print(f"  {name}: pandas={pd_time:.4f}s, polars={pl_time:.4f}s, speedup={speedup:.1f}x")

    return result


# %% [markdown]
# ## A 类：Rolling 计算
#
# rolling window 是时间序列特征工程的基础操作。本节测试单窗口、多周期以及 Sharpe
# ratio 等复合计算。

# %%
print("\n" + "=" * 70)
print("CATEGORY A: ROLLING CALCULATIONS")
print("=" * 70)

rolling_results = []

# %% [markdown]
# ### A1：简单 Rolling Mean（20 日 SMA）
#
# 移动平均线是许多交易信号的基础。


# %%
def pd_rolling_mean():
    result = ohlcv_pd.groupby("symbol")["close"].rolling(20).mean().reset_index(drop=True)
    _ = result.sum()  # 强制执行计算。
    return result


# %%
def pl_rolling_mean():
    """使用 Polars window expression 计算各标的 20 日 rolling mean。"""
    result = ohlcv_pl.with_columns(pl.col("close").rolling_mean(20).over("symbol").alias("sma_20"))
    _ = result.select(pl.col("sma_20").sum()).item()
    return result


r = benchmark_operation("rolling_mean_20", "A_rolling", pd_rolling_mean, pl_rolling_mean)
rolling_results.append(r)

# %% [markdown]
# ### A2：Rolling Standard Deviation（波动率）
#
# 波动率估计是风险管理和信号标准化的核心环节。


# %%
def pd_rolling_std():
    result = ohlcv_pd.groupby("symbol")["close"].rolling(20).std().reset_index(drop=True)
    _ = result.sum()
    return result


# %%
def pl_rolling_std():
    """使用 Polars 计算各标的 20 日 rolling standard deviation。"""
    result = ohlcv_pl.with_columns(pl.col("close").rolling_std(20).over("symbol").alias("vol_20"))
    _ = result.select(pl.col("vol_20").sum()).item()
    return result


r = benchmark_operation("rolling_std_20", "A_rolling", pd_rolling_std, pl_rolling_std)
rolling_results.append(r)

# %% [markdown]
# ### A3：多周期 Rolling（1、5、21、63、126、252 日）
#
# 实际特征工程往往需要同时计算多个回看窗口。本项测试比较单次处理多个窗口的能力。

# %%
HORIZONS = [1, 5, 21, 63, 126, 252]


def pd_multi_horizon():
    result = ohlcv_pd.copy()
    for h in HORIZONS:
        result[f"ret_{h}"] = result.groupby("symbol")["close"].pct_change(h)
    force_eval_pandas(result)
    return result


# %%
def pl_multi_horizon():
    """通过一次 `with_columns` 调用计算六个周期的收益率。"""
    # Polars 可在一次 `with_columns` 调用中计算全部周期。
    result = ohlcv_pl.with_columns(
        [pl.col("close").pct_change(h).over("symbol").alias(f"ret_{h}") for h in HORIZONS]
    )
    _ = result.select([pl.col(f"ret_{h}").sum() for h in HORIZONS]).to_dict()
    return result


r = benchmark_operation("multi_horizon_returns", "A_rolling", pd_multi_horizon, pl_multi_horizon)
rolling_results.append(r)

# %% [markdown]
# ### A4：滚动 Sharpe Ratio
#
# 复合计算：rolling mean 除以 rolling std，用于测试链式操作。


# %%
def pd_rolling_sharpe():
    result = ohlcv_pd.copy()
    returns = result.groupby("symbol")["close"].pct_change()
    result["sharpe"] = (returns.rolling(63).mean() / returns.rolling(63).std()) * np.sqrt(252)
    force_eval_pandas(result)
    return result


# %%
def pl_rolling_sharpe():
    """通过链式 Polars window expression 计算 63 日 rolling Sharpe ratio。"""
    result = ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).with_columns(
        (
            pl.col("returns").rolling_mean(63).over("symbol")
            / pl.col("returns").rolling_std(63).over("symbol")
        )
        .mul(np.sqrt(252))
        .alias("sharpe")
    )
    _ = result.select(pl.col("sharpe").sum()).item()
    return result


r = benchmark_operation("rolling_sharpe_63", "A_rolling", pd_rolling_sharpe, pl_rolling_sharpe)
rolling_results.append(r)

# %% [markdown]
# ### A5：指数移动平均
#
# span=20 的 EMA，常用于趋势跟踪信号。


# %%
def pd_ewm():
    result = (
        ohlcv_pd.groupby("symbol")["close"].ewm(span=20, adjust=False).mean().reset_index(drop=True)
    )
    _ = result.sum()
    return result


# %%
def pl_ewm():
    """使用 Polars `ewm_mean` 计算各标的 span=20 指数移动平均。"""
    result = ohlcv_pl.with_columns(
        pl.col("close").ewm_mean(span=20, adjust=False).over("symbol").alias("ema_20")
    )
    _ = result.select(pl.col("ema_20").sum()).item()
    return result


r = benchmark_operation("ewm_span_20", "A_rolling", pd_ewm, pl_ewm)
rolling_results.append(r)

results.extend(rolling_results)

# %% [markdown]
# ## B 类：GroupBy 聚合
#
# GroupBy 是截面分析和重采样的基础操作。

# %%
print("\n" + "=" * 70)
print("CATEGORY B: GROUPBY AGGREGATIONS")
print("=" * 70)

groupby_results = []

# %% [markdown]
# ### B1：OHLCV 重采样（1 分钟频率转日频）
#
# 将分钟 bar 聚合为日频 bar，是 bar 构建管线中的常见操作。


# %%
def pd_resample():
    result = (
        ohlcv_pd.groupby([ohlcv_pd["timestamp"].dt.date, "symbol"])
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .reset_index()
    )
    force_eval_pandas(result)
    return result


# %%
def pl_resample():
    """使用 Polars `group_by` 与 first/last/min/max/sum 将 OHLCV 重采样为日频 bar。"""
    result = ohlcv_pl.group_by([pl.col("timestamp").dt.date().alias("timestamp"), "symbol"]).agg(
        [
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        ]
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("ohlcv_resample_daily", "B_groupby", pd_resample, pl_resample)
groupby_results.append(r)

# %% [markdown]
# ### B2：按日期计算截面统计量
#
# 计算每个时间戳对应的全市场统计量。


# %%
def pd_cross_sectional():
    result = ohlcv_pd.groupby("timestamp").agg(
        {
            "close": ["mean", "std", "min", "max"],
            "volume": ["sum", "mean"],
        }
    )
    result.columns = ["_".join(col) for col in result.columns]
    return result.reset_index()


# %%
def pl_cross_sectional():
    """使用 Polars 计算各时间戳的截面 mean、std、min 与 max。"""
    result = ohlcv_pl.group_by("timestamp").agg(
        [
            pl.col("close").mean().alias("close_mean"),
            pl.col("close").std().alias("close_std"),
            pl.col("close").min().alias("close_min"),
            pl.col("close").max().alias("close_max"),
            pl.col("volume").sum().alias("volume_sum"),
            pl.col("volume").mean().alias("volume_mean"),
        ]
    )
    force_eval_polars(result)
    return result


r = benchmark_operation(
    "cross_sectional_stats", "B_groupby", pd_cross_sectional, pl_cross_sectional
)
groupby_results.append(r)

# %% [markdown]
# ### B3：标的层面统计量
#
# 计算各标的覆盖完整时间区间的汇总统计量。


# %%
def pd_symbol_stats():
    result = ohlcv_pd.groupby("symbol").agg(
        {
            "close": ["mean", "std", "min", "max", "count"],
            "volume": ["sum", "mean"],
            "high": "max",
            "low": "min",
        }
    )
    result.columns = ["_".join(col) for col in result.columns]
    return result.reset_index()


# %%
def pl_symbol_stats():
    """使用 Polars `group_by` 计算各标的 close、volume、high 与 low 汇总统计量。"""
    result = ohlcv_pl.group_by("symbol").agg(
        [
            pl.col("close").mean().alias("close_mean"),
            pl.col("close").std().alias("close_std"),
            pl.col("close").min().alias("close_min"),
            pl.col("close").max().alias("close_max"),
            pl.col("close").count().alias("close_count"),
            pl.col("volume").sum().alias("volume_sum"),
            pl.col("volume").mean().alias("volume_mean"),
            pl.col("high").max().alias("high_max"),
            pl.col("low").min().alias("low_min"),
        ]
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("symbol_stats", "B_groupby", pd_symbol_stats, pl_symbol_stats)
groupby_results.append(r)

results.extend(groupby_results)

# %% [markdown]
# ## C 类：Window Function
#
# window function 根据同组其他记录计算当前值，是截面标准化的基础工具。

# %%
print("\n" + "=" * 70)
print("CATEGORY C: WINDOW FUNCTIONS")
print("=" * 70)

window_results = []

# %% [markdown]
# ### C1：截面 Z-score
#
# 在每个时间戳的截面内对收益率进行标准化。


# %%
def pd_zscore():
    result = ohlcv_pd.copy()
    result["returns"] = result.groupby("symbol")["close"].pct_change()
    grouped = result.groupby("timestamp")["returns"]
    result["zscore"] = (result["returns"] - grouped.transform("mean")) / grouped.transform("std")
    force_eval_pandas(result)
    return result


# %%
def pl_zscore():
    """使用 Polars `.over()` window 计算各时间戳的收益率截面 Z-score。"""
    result = ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).with_columns(
        (
            (pl.col("returns") - pl.col("returns").mean().over("timestamp"))
            / pl.col("returns").std().over("timestamp")
        ).alias("zscore")
    )
    _ = result.select(pl.col("zscore").sum()).item()
    return result


r = benchmark_operation("cross_sectional_zscore", "C_window", pd_zscore, pl_zscore)
window_results.append(r)

# %% [markdown]
# ### C2：分位数排名
#
# 对各标的收益率在同一时点截面内进行排名。


# %%
def pd_rank():
    result = ohlcv_pd.copy()
    result["returns"] = result.groupby("symbol")["close"].pct_change()
    result["rank"] = result.groupby("timestamp")["returns"].rank(pct=True)
    force_eval_pandas(result)
    return result


# %%
def pl_rank():
    """使用 Polars 计算收益率在各时间戳截面内的分位数排名。"""
    result = (
        ohlcv_pl.with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
        .with_columns(pl.col("returns").rank().over("timestamp").alias("rank_raw"))
        .with_columns(
            (pl.col("rank_raw") / pl.col("rank_raw").max().over("timestamp")).alias("rank_pct")
        )
    )
    _ = result.select(pl.col("rank_pct").sum()).item()
    return result


r = benchmark_operation("percentile_rank", "C_window", pd_rank, pl_rank)
window_results.append(r)

# %% [markdown]
# ### C3：滞后值
#
# 创建 1、5、21 日滞后列，供自回归特征使用。

# %%
LAGS = [1, 5, 21]


def pd_lags():
    result = ohlcv_pd.copy()
    for lag in LAGS:
        result[f"close_lag_{lag}"] = result.groupby("symbol")["close"].shift(lag)
    force_eval_pandas(result)
    return result


# %%
def pl_lags():
    """使用 Polars `shift` 与 `.over()` 创建各标的 1、5、21 日滞后列。"""
    result = ohlcv_pl.with_columns(
        [pl.col("close").shift(lag).over("symbol").alias(f"close_lag_{lag}") for lag in LAGS]
    )
    _ = result.select([pl.col(f"close_lag_{lag}").sum() for lag in LAGS]).to_dict()
    return result


r = benchmark_operation("lagged_values", "C_window", pd_lags, pl_lags)
window_results.append(r)

results.extend(window_results)

# %% [markdown]
# ## D 类：Filtering
#
# filtering 根据条件选择数据子集；期权链处理经常涉及复杂谓词。

# %%
print("\n" + "=" * 70)
print("CATEGORY D: FILTERING")
print("=" * 70)

filter_results = []

# %% [markdown]
# ### D1：简单价格筛选

# %%
# 预先计算价格阈值，即中位数。
price_threshold = float(ohlcv_pl.select(pl.col("close").median()).item())


def pd_simple_filter():
    result = ohlcv_pd[ohlcv_pd["close"] > price_threshold]
    force_eval_pandas(result)
    return result


# %%
def pl_simple_filter():
    """使用 Polars `filter` 筛选 close 高于价格中位数的记录。"""
    result = ohlcv_pl.filter(pl.col("close") > price_threshold)
    force_eval_polars(result)
    return result


r = benchmark_operation("simple_filter", "D_filter", pd_simple_filter, pl_simple_filter)
filter_results.append(r)

# %% [markdown]
# ### D2：多条件筛选
#
# 组合价格、成交量和标的条件。

# %%
# 取得筛选所需的标的列表。
symbol_list = ohlcv_pl.select("symbol").unique().head(N_SYMBOLS // 2)["symbol"].to_list()
volume_threshold = float(ohlcv_pl.select(pl.col("volume").median()).item())


def pd_multi_filter():
    result = ohlcv_pd[
        (ohlcv_pd["close"] > price_threshold)
        & (ohlcv_pd["volume"] > volume_threshold)
        & (ohlcv_pd["symbol"].isin(symbol_list))
    ]
    force_eval_pandas(result)
    return result


# %%
def pl_multi_filter():
    """使用 Polars 布尔表达式组合价格、成交量与标的集合条件。"""
    result = ohlcv_pl.filter(
        (pl.col("close") > price_threshold)
        & (pl.col("volume") > volume_threshold)
        & (pl.col("symbol").is_in(symbol_list))
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("multi_condition_filter", "D_filter", pd_multi_filter, pl_multi_filter)
filter_results.append(r)

# %% [markdown]
# ### D3：区间筛选（期权场景）
#
# 模拟按照价内外程度与到期日筛选期权链。


# %%
def pd_range_filter():
    # 模拟条件：价格位于参考价的 95%–105%，成交量处于指定区间。
    ref_price = price_threshold
    result = ohlcv_pd[
        (ohlcv_pd["close"] >= ref_price * 0.95)
        & (ohlcv_pd["close"] <= ref_price * 1.05)
        & (ohlcv_pd["volume"] >= volume_threshold * 0.5)
        & (ohlcv_pd["volume"] <= volume_threshold * 2.0)
    ]
    force_eval_pandas(result)
    return result


# %%
def pl_range_filter():
    """使用 Polars `is_between` 按价格与成交量区间模拟期权价内外筛选。"""
    ref_price = price_threshold
    result = ohlcv_pl.filter(
        pl.col("close").is_between(ref_price * 0.95, ref_price * 1.05)
        & pl.col("volume").is_between(volume_threshold * 0.5, volume_threshold * 2.0)
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("range_filter", "D_filter", pd_range_filter, pl_range_filter)
filter_results.append(r)

results.extend(filter_results)

# %% [markdown]
# ## E 类：Join
#
# Join 是逐笔数据处理（成交与报价匹配）和面板数据处理的关键操作。

# %%
print("\n" + "=" * 70)
print("CATEGORY E: JOINS")
print("=" * 70)

join_results = []

# %% [markdown]
# ### E1：ASOF Join（成交与报价匹配）
#
# 将每笔成交与当时最近一条报价匹配，是逐笔数据分析的基础步骤。

# %%
# ASOF Join 要求输入数据预先排序。
# pandas `merge_asof` 要求左表按 `on` 列排序。
trades_pd_sorted = trades_pd.sort_values("timestamp").reset_index(drop=True)
quotes_pd_sorted = quotes_pd.sort_values("timestamp").reset_index(drop=True)
# Polars 要求同时按 `by` 列和 `on` 列排序。
trades_pl_sorted = trades_pl.sort(["symbol", "timestamp"])
quotes_pl_sorted = quotes_pl.sort(["symbol", "timestamp"])


def pd_asof_join():
    result = pd.merge_asof(
        trades_pd_sorted,
        quotes_pd_sorted,
        on="timestamp",
        by="symbol",
        direction="backward",
    )
    force_eval_pandas(result)
    return result


# %%
def pl_asof_join():
    """使用 Polars `join_asof` 的 backward 策略，将成交匹配到最近一条报价。"""
    result = trades_pl_sorted.join_asof(
        quotes_pl_sorted,
        on="timestamp",
        by="symbol",
        strategy="backward",
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("asof_join", "E_join", pd_asof_join, pl_asof_join)
join_results.append(r)

# %% [markdown]
# ### E2：Anti-Join（查找未匹配成交）
#
# 查找没有对应报价的成交记录，可用于数据质量检查。pandas 3.0 的 merge 新增
# `how='left_anti'`。


# %%
def pd_anti_join():
    # pandas 3.0 使用 anti-join；旧版本走兼容路径。
    if IS_PANDAS_3:
        try:
            result = (
                pd.merge(
                    trades_pd_sorted,
                    quotes_pd_sorted[["timestamp", "symbol"]].drop_duplicates(),
                    on=["timestamp", "symbol"],
                    how="left",
                    indicator=True,
                )
                .query("_merge == 'left_only'")
                .drop("_merge", axis=1)
            )
        except Exception:
            # 兼容路径。
            merged = trades_pd_sorted.merge(
                quotes_pd_sorted[["timestamp", "symbol"]].drop_duplicates(),
                on=["timestamp", "symbol"],
                how="left",
                indicator=True,
            )
            result = merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)
    else:
        merged = trades_pd_sorted.merge(
            quotes_pd_sorted[["timestamp", "symbol"]].drop_duplicates(),
            on=["timestamp", "symbol"],
            how="left",
            indicator=True,
        )
        result = merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)
    force_eval_pandas(result)
    return result


# %%
def pl_anti_join():
    """使用 Polars 原生 anti-join 查找没有匹配报价的成交。"""
    result = trades_pl_sorted.join(
        quotes_pl_sorted.select(["timestamp", "symbol"]).unique(),
        on=["timestamp", "symbol"],
        how="anti",
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("anti_join", "E_join", pd_anti_join, pl_anti_join)
join_results.append(r)

# %% [markdown]
# ### E3：内连接（Inner Join）
#
# 使用标准 inner join 合并相关数据表。

# %%
# 创建较小的查找表，用于 Join 基准测试。
symbols_df_pd = pd.DataFrame(
    {
        "symbol": ohlcv_pd["symbol"].unique(),
        "sector": np.random.choice(["Tech", "Finance", "Healthcare", "Energy"], size=N_SYMBOLS),
    }
)
symbols_df_pl = pl.DataFrame(
    {
        "symbol": ohlcv_pl.select("symbol").unique()["symbol"],
        "sector": np.random.choice(["Tech", "Finance", "Healthcare", "Energy"], size=N_SYMBOLS),
    }
)


def pd_inner_join():
    result = ohlcv_pd.merge(symbols_df_pd, on="symbol", how="inner")
    force_eval_pandas(result)
    return result


# %%
def pl_inner_join():
    """使用 Polars 按 symbol 将 OHLCV 与行业查找表执行 inner join。"""
    result = ohlcv_pl.join(symbols_df_pl, on="symbol", how="inner")
    force_eval_polars(result)
    return result


r = benchmark_operation("inner_join", "E_join", pd_inner_join, pl_inner_join)
join_results.append(r)

results.extend(join_results)

# %% [markdown]
# ## F 类：Lazy Evaluation 与 Streaming
#
# 测试读取 Parquet 时 lazy evaluation 的收益。Polars 通常可通过 predicate
# pushdown 在此类场景中取得较明显的优势。

# %%
print("\n" + "=" * 70)
print("CATEGORY F: LAZY/STREAMING")
print("=" * 70)

lazy_results = []

# 将数据保存为 Parquet，供 lazy 基准测试使用。
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"
ohlcv_pl.write_parquet(parquet_path)
print(f"Parquet file: {parquet_path.stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ### F1：惰性筛选（谓词下推）
#
# 在扫描阶段执行筛选；Polars 可将谓词下推至 Parquet 读取器。


# %%
def pd_lazy_filter():
    # pandas 必须先完整读取，再执行筛选。
    df = pd.read_parquet(parquet_path)
    result = df[df["close"] > price_threshold]
    force_eval_pandas(result)
    return result


# %%
def pl_lazy_filter():
    """使用 Polars lazy API 扫描 Parquet，并通过 predicate pushdown 在读取时筛选。"""
    # Polars 将谓词下推，在读取阶段完成筛选。
    result = pl.scan_parquet(parquet_path).filter(pl.col("close") > price_threshold).collect()
    force_eval_polars(result)
    return result


r = benchmark_operation("lazy_filter", "F_lazy", pd_lazy_filter, pl_lazy_filter)
lazy_results.append(r)

# %% [markdown]
# ### F2：列投影（Column Projection）
#
# 只读取所需列；两个库都会对此进行优化。


# %%
def pd_column_projection():
    df = pd.read_parquet(parquet_path, columns=["timestamp", "symbol", "close", "volume"])
    force_eval_pandas(df)
    return df


# %%
def pl_column_projection():
    """使用 Polars lazy scan 与 column projection 仅读取 Parquet 中的指定列。"""
    df = pl.scan_parquet(parquet_path).select(["timestamp", "symbol", "close", "volume"]).collect()
    force_eval_polars(df)
    return df


r = benchmark_operation("column_projection", "F_lazy", pd_column_projection, pl_column_projection)
lazy_results.append(r)

# %% [markdown]
# ### F3：组合筛选与聚合（Query Optimization）
#
# 用复合查询衡量 Polars query optimizer 的收益。


# %%
def pd_combined_query():
    df = pd.read_parquet(parquet_path)
    result = (
        df[df["close"] > price_threshold]
        .groupby("symbol")
        .agg({"close": "mean", "volume": "sum"})
        .reset_index()
    )
    force_eval_pandas(result)
    return result


# %%
def pl_combined_query():
    """利用 Polars query optimizer，在一次 lazy query 中完成筛选与聚合。"""
    result = (
        pl.scan_parquet(parquet_path)
        .filter(pl.col("close") > price_threshold)
        .group_by("symbol")
        .agg(
            [
                pl.col("close").mean(),
                pl.col("volume").sum(),
            ]
        )
        .collect()
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("combined_query", "F_lazy", pd_combined_query, pl_combined_query)
lazy_results.append(r)

results.extend(lazy_results)

# %% [markdown]
# ## G 类：内存效率
#
# 测量各操作的内存占用。Polars 的列式布局和 streaming 能力通常可以降低内存需求。

# %%
print("\n" + "=" * 70)
print("CATEGORY G: MEMORY EFFICIENCY")
print("=" * 70)

memory_results = []

# %% [markdown]
# ### G1：基准内存占用

# %%
process = psutil.Process()

# pandas 内存变化。
gc.collect()
mem_before = process.memory_info().rss / 1e6
_ = ohlcv_pd.copy()  # 在 pandas 3.0 中，copy 会触发 CoW 语义。
mem_after = process.memory_info().rss / 1e6
pd_mem = mem_after - mem_before

# Polars 内存变化。
gc.collect()
mem_before = process.memory_info().rss / 1e6
_ = ohlcv_pl.clone()
mem_after = process.memory_info().rss / 1e6
pl_mem = mem_after - mem_before

print("Copy/Clone operation memory:")
print(f"  pandas: {pd_mem:.1f} MB")
print(f"  Polars: {pl_mem:.1f} MB")

# DataFrame 估算内存占用。
pd_estimated = ohlcv_pd.memory_usage(deep=True).sum() / 1e6
pl_estimated = ohlcv_pl.estimated_size("mb")

print("\nDataFrame estimated size:")
print(f"  pandas: {pd_estimated:.1f} MB")
print(f"  Polars: {pl_estimated:.1f} MB")
print(f"  Ratio: {pd_estimated / pl_estimated:.2f}x")

memory_results.append(
    {
        "category": "G_memory",
        "operation": "df_estimated_size",
        "pandas_time": pd_estimated,  # 沿用计时字段保存内存值，单位为 MB。
        "polars_time": pl_estimated,
        "speedup": pd_estimated / pl_estimated if pl_estimated > 0 else 1.0,
    }
)

# %% [markdown]
# ## H 类：字符串操作
#
# 字符串处理经常成为性能瓶颈；pandas 3.0 的 PyArrow string 主要改善此类操作。

# %%
print("\n" + "=" * 70)
print("CATEGORY H: STRING OPERATIONS")
print("=" * 70)

string_results = []

# %% [markdown]
# ### H1：字符串包含判断


# %%
def pd_str_contains():
    result = ohlcv_pd[ohlcv_pd["symbol"].str.contains("SYM_0", regex=False)]
    force_eval_pandas(result)
    return result


# %%
def pl_str_contains():
    """使用 Polars `str.contains` 按 symbol 的字面子串匹配筛选记录。"""
    result = ohlcv_pl.filter(pl.col("symbol").str.contains("SYM_0", literal=True))
    force_eval_polars(result)
    return result


r = benchmark_operation("str_contains", "H_string", pd_str_contains, pl_str_contains)
string_results.append(r)

# %% [markdown]
# ### H2：字符串替换


# %%
def pd_str_replace():
    result = ohlcv_pd.copy()
    result["symbol_new"] = result["symbol"].str.replace("SYM_", "SYMBOL_", regex=False)
    force_eval_pandas(result)
    return result


# %%
def pl_str_replace():
    """使用 Polars `str.replace` 的 literal 模式替换 symbol 列中的子串。"""
    result = ohlcv_pl.with_columns(
        pl.col("symbol").str.replace("SYM_", "SYMBOL_", literal=True).alias("symbol_new")
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("str_replace", "H_string", pd_str_replace, pl_str_replace)
string_results.append(r)

# %% [markdown]
# ### H3：String Extract（模式匹配）


# %%
def pd_str_extract():
    result = ohlcv_pd.copy()
    result["symbol_num"] = result["symbol"].str.extract(r"SYM_(\d+)", expand=False)
    force_eval_pandas(result)
    return result


# %%
def pl_str_extract():
    """使用 Polars `str.extract` 的正则捕获组提取 symbol 的数字后缀。"""
    result = ohlcv_pl.with_columns(
        pl.col("symbol").str.extract(r"SYM_(\d+)", group_index=1).alias("symbol_num")
    )
    force_eval_polars(result)
    return result


r = benchmark_operation("str_extract", "H_string", pd_str_extract, pl_str_extract)
string_results.append(r)

results.extend(string_results)

# %% [markdown]
# ## 结果汇总

# %%
print("\n" + "=" * 70)
print("BENCHMARK RESULTS SUMMARY")
print("=" * 70)

# 转换为 DataFrame。
results_df = pl.DataFrame(results)

# 如果存在内存测试结果，将其加入汇总表。
if memory_results:
    memory_df = pl.DataFrame(memory_results)
    results_df = pl.concat([results_df, memory_df])

# 按类别汇总。
print("\n### By Category (Mean Speedup)")
category_summary = (
    results_df.group_by("category")
    .agg(
        [
            pl.col("speedup").mean().alias("mean_speedup"),
            pl.col("speedup").min().alias("min_speedup"),
            pl.col("speedup").max().alias("max_speedup"),
            pl.len().alias("n_ops"),
        ]
    )
    .sort("mean_speedup", descending=True)
)
display(category_summary)

# 整体统计。
print("\n### Overall Statistics")
overall_speedup = results_df.select(pl.col("speedup").mean()).item()
print(f"Mean speedup (Polars vs pandas): {overall_speedup:.1f}x")

operations_faster = results_df.filter(pl.col("speedup") > 1.0).height
operations_slower = results_df.filter(pl.col("speedup") < 1.0).height
print(f"Operations where Polars is faster: {operations_faster}/{len(results_df)}")
print(f"Operations where pandas is faster: {operations_slower}/{len(results_df)}")

# 详细结果。
print("Detailed Results (sorted by speedup):")
display(results_df.sort("speedup", descending=True))

# %% [markdown]
# ## 可视化

# %%
# 创建可视化。
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Speedup by Category",
        "Operation Times (log scale)",
        "Speedup Distribution",
        "pandas vs Polars Times",
    ],
    specs=[
        [{"type": "bar"}, {"type": "bar"}],
        [{"type": "histogram"}, {"type": "scatter"}],
    ],
)

# 1. 各类别加速倍数，使用柱状图。
cat_data = category_summary.sort("mean_speedup", descending=True)
fig.add_trace(
    go.Bar(
        x=cat_data["category"].to_list(),
        y=cat_data["mean_speedup"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"{s:.1f}x" for s in cat_data["mean_speedup"].to_list()],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)

# 2. 各操作耗时，使用分组柱状图。
sorted_results = results_df.sort("speedup", descending=True).head(15)
fig.add_trace(
    go.Bar(
        name="pandas",
        x=sorted_results["operation"].to_list(),
        y=sorted_results["pandas_time"].to_list(),
        marker_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(
        name="Polars",
        x=sorted_results["operation"].to_list(),
        y=sorted_results["polars_time"].to_list(),
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=2,
)

# 3. 加速倍数分布。
fig.add_trace(
    go.Histogram(
        x=results_df["speedup"].to_list(),
        nbinsx=20,
        marker_color=COLORS["blue"],
        opacity=0.7,
    ),
    row=2,
    col=1,
)
fig.add_vline(x=1.0, line_dash="dash", line_color="red", row=2, col=1)

# 4. pandas 与 Polars 耗时散点图。
fig.add_trace(
    go.Scatter(
        x=results_df["pandas_time"].to_list(),
        y=results_df["polars_time"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["blue"], size=10),
        text=results_df["operation"].to_list(),
        hovertemplate="%{text}<br>pandas: %{x:.4f}s<br>Polars: %{y:.4f}s<extra></extra>",
    ),
    row=2,
    col=2,
)
# 添加等性能对角线。
max_time = max(results_df["pandas_time"].max(), results_df["polars_time"].max())
fig.add_trace(
    go.Scatter(
        x=[0, max_time],
        y=[0, max_time],
        mode="lines",
        line=dict(dash="dash", color="gray"),
        showlegend=False,
    ),
    row=2,
    col=2,
)

# 更新图表布局。
fig.update_xaxes(title_text="Category", row=1, col=1)
fig.update_yaxes(title_text="Speedup (Polars/pandas)", row=1, col=1)

fig.update_xaxes(title_text="Operation", tickangle=45, row=1, col=2)
fig.update_yaxes(title_text="Time (s)", type="log", row=1, col=2)

fig.update_xaxes(title_text="Speedup", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)

fig.update_xaxes(title_text="pandas time (s)", row=2, col=2)
fig.update_yaxes(title_text="Polars time (s)", row=2, col=2)

fig.update_layout(
    title_text=f"pandas {PANDAS_VERSION} vs Polars {POLARS_VERSION} Benchmark (Scale: {ACTIVE_SCALE})",
    height=800,
    showlegend=True,
    barmode="group",
)

fig.show()

# %% [markdown]
# ## 保存结果

# %%
# 保存详细结果。
csv_path = RESULTS_DIR / f"pandas_polars_{ACTIVE_SCALE.lower()}.csv"
results_df.write_csv(csv_path)
print(f"Results saved to: {csv_path}")

# 保存汇总结果。
summary_df = pl.DataFrame(
    {
        "metric": [
            "pandas_version",
            "polars_version",
            "scale",
            "total_rows",
            "mean_speedup",
            "operations_tested",
            "polars_faster_count",
            "pandas_faster_count",
            "cow_enabled",
            "pyarrow_strings",
        ],
        "value": [
            PANDAS_VERSION,
            POLARS_VERSION,
            ACTIVE_SCALE,
            str(total_rows),
            f"{overall_speedup:.2f}",
            str(len(results_df)),
            str(operations_faster),
            str(operations_slower),
            str(COW_ENABLED),
            str(PYARROW_STRINGS),
        ],
    }
)
summary_path = RESULTS_DIR / f"pandas_polars_summary_{ACTIVE_SCALE.lower()}.csv"
summary_df.write_csv(summary_path)
print(f"Summary saved to: {summary_path}")

# %% [markdown]
# ## 要点

# %%
# 动态展示本轮测试的类别排名。上方汇总单元已经显示类别表与总体计数，因此本单元只
# 输出排名最高和最低的各两个类别，确保结论始终与实测数据一致。
_ranked = category_summary.sort("mean_speedup", descending=True)
_top2 = _ranked.head(2)["category"].to_list()
_bot2 = _ranked.tail(2)["category"].to_list()
print(f"Scale: {ACTIVE_SCALE} ({total_rows:,} rows)")
print(f"Fastest-on-Polars categories at this scale: {', '.join(_top2)}")
print(f"Smallest-gap (or pandas-faster) categories at this scale: {', '.join(_bot2)}")

# %% [markdown]
# ### 如何解读上表
#
# 每一行表示当前测试规模（`ACTIVE_SCALE`）下，该操作类别中 Polars 相对 pandas 的
# 平均加速倍数。排名会随数据规模变化，因此上方输出直接列出本轮排名最高和最低的
# 各两个类别，以实测结果为准：
#
# - 在 **S 规模（1 万行）**下，固定的 Python 调用开销会缩小差距，但不会完全消除。
#   按类别平均值看，Polars 仍普遍领先，并在大多数单项操作中更快。字符串和 Join 的
#   差距通常最大；较简单的 rolling/window/groupby/filter 操作差距较小，少数单项
#   可能由 pandas 领先。具体排名以本轮输出的前两名和后两名为准。
# - 在 **L / XL 规模（不少于 100 万行）**下，Polars 的并行化会进一步拉大字符串、
#   groupby、Join 和 lazy 操作的差距。随着 Python 固定开销被摊薄，S 规模下差距较小
#   的类别通常也会扩大优势。
#
# 分别在 `BENCHMARK_SCALE=S` 和更大规模下运行本 Notebook，可以直接观察该趋势：
# 行数增加后，并行化摊薄 Python 固定开销，平均加速倍数随之上升。
#
# ### 选型框架
#
# | 数据规模 | 选择 | 理由 |
# |----------|------|------|
# | 少于 10 万行 | 两者均可 | pandas 仍有竞争力，Polars 需要额外学习成本 |
# | 10 万至 100 万行 | 优先 Polars | Join、groupby 和字符串操作的性能差距开始扩大 |
# | 超过 100 万行 | Polars | 并行化优势最明显 |
# | 可视化环节 | 转换为 pandas | 兼容 matplotlib / seaborn |
#
# ### 迁移建议
#
# 1. **pandas 2.x → 3.0**：Copy-on-Write 与 PyArrow string 可在较少改动下改善性能。
# 2. **pandas 3.0 → Polars**：生产管线处理超过 10 万行数据，或主要耗时来自字符串、
#    groupby、Join 时，优先评估迁移。
# 3. **新项目**：数据处理可从 Polars 开始，只在可视化边界转换为 pandas。
#
# **对应章节**：§2.4（数据存储）结合磁盘格式和数据库选型讨论 DataFrame 引擎选择。

# %%
print("=" * 70)
print("BENCHMARK COMPLETE")
print("=" * 70)
print(f"pandas {PANDAS_VERSION} vs Polars {POLARS_VERSION}, scale {ACTIVE_SCALE}")
print(f"Results: {csv_path}")
