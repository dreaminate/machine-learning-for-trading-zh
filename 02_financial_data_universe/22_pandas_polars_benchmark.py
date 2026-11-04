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
# <a id="pandas-vs-polars-dataframe-library-benchmark"></a>
#
# # pandas 与 Polars：DataFrame 库基准测试
#
# **Docker 镜像**：`ml4t`
#
# **用途**：比较 pandas 与 Polars 在机器学习交易流程常见金融数据操作中的性能。本页的每个数值都取决于生成它时所用
# 的两个库版本，因此设置单元会打印两者的版本，以及本次运行环境是否启用了 pandas 较新的性能特性。这里不会预设版本；
# 打印出的值就是本次运行的记录。
#
# **学习目标**：
# - 理解两个库在不同操作下的性能特点；
# - 根据操作类型和数据规模判断何时使用 pandas 或 Polars；
# - 了解 Copy-on-Write 和 PyArrow 字符串会带来哪些变化，并确认当前运行的 pandas 是否启用了这些特性；
# - 衡量大型金融数据集的内存效率。
#
# **对应章节**：第 2 章 §2.4（数据存储），结合文件与数据库基准结果讨论 DataFrame
# 引擎的选型取舍。
#
# **前置知识**：pandas/Polars 基础，以及前述存储基准测试。
#
# <a id="key-categories-tested"></a>
#
# ## 测试的主要类别
#
# | 类别 | 操作 | 金融应用场景 |
# |------|------|--------------|
# | A：滚动计算 | SMA、EMA、滚动标准差、Sharpe | 时间序列特征 |
# | B：分组聚合 | OHLCV 重采样、截面统计 | bar 构建 |
# | C：窗口计算 | Z-score、分位数排名、滞后项 | 标准化特征 |
# | D：筛选 | 多条件谓词 | 期权链筛选 |
# | E：连接 | ASOF（成交与报价）、anti-join | 逐笔数据匹配 |
# | F：惰性/流式计算 | Parquet 扫描、谓词下推 | 大文件处理 |
# | G：内存 | 峰值用量、内存分配模式 | 资源约束分析 |
# | H：字符串 | contains、extract、replace | 标的代码处理 |
#
# <a id="reading-the-numbers"></a>
#
# ## 解读结果
#
# 只有双方计算的是同一结果，基准测试才构成比较。下方每一对实现都会返回计算结果；运行器会分别计算行数以及覆盖数值
# 和字符串内容的校验信息，并在结果不一致时拒绝比较。否则，已经发生偏离的两种实现会并排出现在图表中，却没有任何提示
# 表明它们回答的是不同问题；这里有两组实现曾出现这种情况。
#
# 数据规模由下方的 `BENCHMARK_SCALE` 参数控制。可以直接修改该参数，也可以像 CI 一样通过 Papermill 注入。结果排序
# 会受规模影响，因此汇总信息会在每个数值旁标出所用规模。

# %% [markdown]
# <a id="setup-and-version-detection"></a>
#
# ## 环境准备与版本检测

# %%
"""系统比较 pandas 与 Polars 在金融数据操作上的性能。"""

import gc
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数说明
#
# `BENCHMARK_SCALE` 用于设置面板规模；`utils.storage_benchmarks` 在导入时从环境中读取该参数，因此必须在下方导入
# 之前将其写入环境，而不能在之后传给函数。
#
# 窗口长度和预测期限决定了所计时的特征计算方式。它们集中声明在这里，以确保两个库使用相同的参数进行比较；读者
# 修改参数时也无需在六处代码中逐一查找。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"
SEED = 42

SMA_WINDOW = 20  # A1：简单移动平均。
VOL_WINDOW = 20  # A2：滚动标准差。
SHARPE_WINDOW = 63  # A4：一个季度的交易时段数。
EWM_SPAN = 20  # A5：指数移动平均。
TRADING_DAYS = 252  # A4：年化系数。
HORIZONS = [1, 5, 21, 63, 126, 252]  # A3：收益率回看期限。
LAGS = [1, 5, 21]  # C3：自回归滞后阶数。
TOP_OPERATIONS_CHARTED = 15  # 单项操作面板中显示的操作数量。

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

from utils.paths import display_path  # noqa: E402
from utils.reproducibility import set_global_seeds  # noqa: E402
from utils.storage_benchmarks import (  # noqa: E402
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
from utils.style import COLORS, show_plotly_with_alt  # noqa: E402

set_global_seeds(SEED)

# %% [markdown]
# <a id="version-and-feature-detection"></a>
#
# ### 版本与特性检测
#
# pandas 的三项变化会影响这些计时；下方单元会检查*已安装*的 pandas 是否启用了各项特性，而不是根据版本号作出假设：
#
# - **Copy-on-Write**：内部视图采用写入时复制语义；
# - **PyArrow 支持的字符串**：使用不同的字符串 dtype，因此内存占用和字符串操作成本也不同；
# - **`pd.col()` 表达式 API**：在 assign 和 groupby 中引用列。
#
# 这三项特性在 pandas 3 系列中都成为默认设置，因此较旧版本的 pandas 会在下方单元中显示为未启用。单元报告的状态
# 就是生成本页数据时的实际状态，也会与数据一同写入保存的汇总结果。

# %%
PANDAS_VERSION = pd.__version__
POLARS_VERSION = pl.__version__

print("=" * 70)
print("DATAFRAME LIBRARY BENCHMARK")
print("=" * 70)
print(f"\npandas version: {PANDAS_VERSION}")
print(f"Polars version: {POLARS_VERSION}")

try:
    COW_ENABLED = bool(pd.options.mode.copy_on_write)
except AttributeError:
    COW_ENABLED = False

try:
    PYARROW_STRINGS = "pyarrow" in str(pd.Series(["test"]).dtype)
except Exception:
    PYARROW_STRINGS = False

print("\npandas performance features, as installed:")
print(f"  Copy-on-Write: {'enabled' if COW_ENABLED else 'disabled'}")
print(f"  PyArrow strings: {'yes' if PYARROW_STRINGS else 'no'}")

POLARS_STREAMING = False
try:
    pl.Config.set_engine_affinity(engine="streaming")
    POLARS_STREAMING = True
except Exception:
    POLARS_STREAMING = False
print(f"\nPolars streaming engine: {'enabled' if POLARS_STREAMING else 'not available'}")

# %% [markdown]
# <a id="data-generation"></a>
#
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
# <a id="comparing-two-results-and-forcing-them-to-exist"></a>
#
# ## 比较两种计算结果，并强制完成求值
#
# 旧辅助函数分别强制两个库物化结果，但两边执行的操作并不相同：pandas 版本会对每个数值列求和，再对两个字符串列
# 执行 `.astype(str).str.len()`；Polars 版本最多只对五个数值列求和，也完全不处理字符串。这些工作不属于任何被计时
# 的操作，却在每个类别中都计入了 pandas 的耗时。
#
# 现在，同一种归约既用于强制物化结果，也用于校验两边是否一致；它在计时区域之外执行，因此不会计入任何一方的耗时。
# `result_witness` 遍历 pandas 或 Polars 的结果，返回行数、所有数值绝对值之和、带符号的数值总和，以及所有字符串
# 的字符数。同一操作的两种实现必须在这四项上都一致。
#
# 求和会忽略行顺序，这正符合这里的需求：pandas 和 Polars 返回的分组结果顺序可能不同，但这并不意味着答案不同。
# 之所以还要计算绝对值之和，是因为带符号的总和并非总是可用。截面 z-score 列按定义求和为零，因此两个库的计算结果
# 可能在小数点后第 15 位落在零的两侧，此时比较该数值的相对差异没有意义。带符号总和趋近于零时，绝对值之和仍能保持
# 较大的区分度；带符号总和还能发现符号翻转，这是绝对值之和无法发现的。两者正好弥补对方的盲点。


# %%
def result_witness(result) -> tuple[int, float, float, int]:
    """将结果归约为（行数、绝对值之和、带符号总和、字符串字符数）。

    接受 pandas 或 Polars 的 Series 或 DataFrame。空值会被跳过，而不会传播，因为两个库都会在每个窗口的开头产生
    空值；若校验和为 NaN，就无法与任何值（包括它自身）进行相等比较。
    """
    if isinstance(result, pl.LazyFrame):
        result = result.collect()
    if isinstance(result, pd.Series):
        result = result.to_frame()
    if isinstance(result, pl.Series):
        result = result.to_frame()

    absolute = 0.0
    signed = 0.0
    characters = 0
    if isinstance(result, pd.DataFrame):
        rows = len(result)
        for column in result.columns:
            values = result[column]
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                numbers = values.to_numpy(dtype=float, na_value=np.nan)
                absolute += float(np.nansum(np.abs(numbers)))
                signed += float(np.nansum(numbers))
            elif pd.api.types.is_string_dtype(values) or values.dtype == object:
                characters += int(values.dropna().astype(str).str.len().sum())
    elif isinstance(result, pl.DataFrame):
        rows = result.height
        for column in result.columns:
            values = result[column]
            if values.dtype.is_numeric():
                numbers = values.drop_nulls().cast(pl.Float64)
                absolute += float(numbers.abs().sum() or 0.0)
                signed += float(numbers.sum() or 0.0)
            elif values.dtype == pl.String:
                characters += int(values.drop_nulls().str.len_chars().sum() or 0)
    else:
        raise TypeError(f"cannot take a witness of {type(result).__name__}")

    return rows, absolute, signed, characters


# %% [markdown]
# <a id="benchmark-runner"></a>
#
# ### 基准测试运行器
#
# 对两个库执行同一操作计时、检查结果是否一致，并记录这一对结果。若两者不一致就会报错：比较不同计算结果的图表
# 看起来与比较两种一致实现的图表完全相同，因此还不如不生成图表。


# %%
WITNESS_RELATIVE_TOLERANCE = 1e-9


def benchmark_operation(
    name: str,
    category: str,
    pandas_func,
    polars_func,
    n_runs: int = TIMING_RUNS,
) -> dict:
    """先确认两个库计算结果一致，再分别测量操作耗时。"""
    gc.collect()
    pd_time, pd_result = time_operation(pandas_func, n_runs=n_runs)

    gc.collect()
    pl_time, pl_result = time_operation(polars_func, n_runs=n_runs)

    pd_witness = result_witness(pd_result)
    pl_witness = result_witness(pl_result)
    pd_rows, pd_absolute, pd_signed, pd_characters = pd_witness
    pl_rows, pl_absolute, pl_signed, pl_characters = pl_witness
    # 带符号总和按绝对值之和设定的尺度进行比较，以此限制两种不同求和顺序累积的舍入误差。
    signed_tolerance = WITNESS_RELATIVE_TOLERANCE * max(pd_absolute, pl_absolute, 1.0)
    agrees = (
        pd_rows == pl_rows
        and pd_characters == pl_characters
        and math.isclose(pd_absolute, pl_absolute, rel_tol=WITNESS_RELATIVE_TOLERANCE, abs_tol=0.0)
        and abs(pd_signed - pl_signed) <= signed_tolerance
    )
    if not agrees:
        raise AssertionError(
            f"{name}: the two implementations do not compute the same result. "
            f"pandas (rows, |sum|, sum, characters)={pd_witness}, polars={pl_witness}"
        )

    speedup = pd_time / pl_time if pl_time > 0 else float("inf")
    print(
        f"  {name}: pandas={pd_time:.4f}s, polars={pl_time:.4f}s, "
        f"speedup={speedup:.1f}x, {pd_rows:,} rows agree"
    )
    return {
        "category": category,
        "operation": name,
        "pandas_time": pd_time,
        "polars_time": pl_time,
        "speedup": speedup,
    }


# %% [markdown]
# <a id="category-a-rolling-calculations"></a>
#
# ## A 类：滚动计算
#
# 滚动窗口操作是时间序列特征工程的基础。本节测试单窗口、多预测期限和 Sharpe ratio 等复合计算。

# %%
print("\n" + "=" * 70)
print("CATEGORY A: ROLLING CALCULATIONS")
print("=" * 70)

rolling_results = []

# %% [markdown]
# <a id="a1-simple-rolling-mean"></a>
#
# ### A1：简单滚动均值
#
# 按标的计算 `SMA_WINDOW` 个 bar 的移动平均，这是许多交易信号的基础。两种实现都只返回计算得到的列，因此运行器
# 比较的是同一个量，而不是两个行数恰好相同的数据框。


# %%
def pd_rolling_mean():
    return ohlcv_pd.groupby("symbol")["close"].rolling(SMA_WINDOW).mean().reset_index(drop=True)


# %%
def pl_rolling_mean():
    """使用 Polars 窗口表达式按标的计算 close 的滚动均值。"""
    return ohlcv_pl.select(pl.col("close").rolling_mean(SMA_WINDOW).over("symbol").alias("sma"))


r = benchmark_operation("rolling_mean_20", "A_rolling", pd_rolling_mean, pl_rolling_mean)
rolling_results.append(r)

# %% [markdown]
# <a id="a2-rolling-standard-deviation-volatility"></a>
#
# ### A2：滚动标准差（波动率）
#
# 按标的计算 `VOL_WINDOW` 个 bar 的波动率，用于风险管理和信号标准化。


# %%
def pd_rolling_std():
    return ohlcv_pd.groupby("symbol")["close"].rolling(VOL_WINDOW).std().reset_index(drop=True)


# %%
def pl_rolling_std():
    """按标的计算 close 的滚动标准差，作为波动率。"""
    return ohlcv_pl.select(pl.col("close").rolling_std(VOL_WINDOW).over("symbol").alias("vol"))


r = benchmark_operation("rolling_std_20", "A_rolling", pd_rolling_std, pl_rolling_std)
rolling_results.append(r)

# %% [markdown]
# <a id="a3-multi-horizon-returns"></a>
#
# ### A3：多期限收益率
#
# 特征工程通常需要同时计算多个回看期限，这里使用 `HORIZONS` 中列出的期限。单次遍历的表达式引擎可能在此处拉开
# 与 Python 循环的差距，因此 pandas 侧的循环是有意设置的，而非疏漏。


# %%
def pd_multi_horizon():
    # 每个期限执行一次 groupby，这是 pandas 的常见写法，也是比较内容的一部分；下方的 Polars 实现在一次遍历中
    # 计算全部六个期限。
    return pd.DataFrame(
        {f"ret_{h}": ohlcv_pd.groupby("symbol")["close"].pct_change(h) for h in HORIZONS}
    )


# %%
def pl_multi_horizon():
    """通过一次 Polars 表达式遍历计算所有期限的收益率。"""
    return ohlcv_pl.select(
        [pl.col("close").pct_change(h).over("symbol").alias(f"ret_{h}") for h in HORIZONS]
    )


r = benchmark_operation("multi_horizon_returns", "A_rolling", pd_multi_horizon, pl_multi_horizon)
rolling_results.append(r)

# %% [markdown]
# <a id="a4-rolling-sharpe-ratio"></a>
#
# ### A4：滚动 Sharpe Ratio
#
# 这是一个复合计算：滚动均值除以滚动标准差，再进行年化。本项用于测试串联的窗口操作，也是两侧实现曾经偏离的地方。
# pandas 侧先按标的计算 `pct_change`，再对得到的一维 Series 执行滚动计算，因此窗口会跨过相邻标的的边界，把两者
# 混在一起求平均；Polars 则在两个窗口操作中都使用 `.over("symbol")`，不会跨标的计算。结果图曾将按标的计算的
# Sharpe 与混合多个标的的 Sharpe 放在一起比较，而 Notebook 中没有任何提示能让读者发现这一问题。


# %%
def pd_rolling_sharpe():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    # 这里按标的分组滚动，而不是直接对整个数据框执行滚动计算。`returns` 是与面板对齐的一维 Series，因此
    # `returns.rolling(...)` 会直接跨过一个标的到下一个标的的边界，将两个标的的数据一起求平均。
    grouped = returns.groupby(ohlcv_pd["symbol"])
    sharpe = (
        grouped.rolling(SHARPE_WINDOW).mean() / grouped.rolling(SHARPE_WINDOW).std()
    ) * np.sqrt(TRADING_DAYS)
    return sharpe.reset_index(drop=True).rename("sharpe")


# %%
def pl_rolling_sharpe():
    """使用串联的 Polars 窗口按标的计算滚动 Sharpe ratio。"""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            pl.col("returns").rolling_mean(SHARPE_WINDOW).over("symbol")
            / pl.col("returns").rolling_std(SHARPE_WINDOW).over("symbol")
        )
        .mul(np.sqrt(TRADING_DAYS))
        .alias("sharpe")
    )


r = benchmark_operation("rolling_sharpe_63", "A_rolling", pd_rolling_sharpe, pl_rolling_sharpe)
rolling_results.append(r)

# %% [markdown]
# <a id="a5-exponential-moving-average"></a>
#
# ### A5：指数移动平均
#
# 使用 `EWM_SPAN` 计算指数加权均值；许多趋势跟踪信号都以这种平滑方式为基础。


# %%
def pd_ewm():
    return (
        ohlcv_pd.groupby("symbol")["close"]
        .ewm(span=EWM_SPAN, adjust=False)
        .mean()
        .reset_index(drop=True)
    )


# %%
def pl_ewm():
    """使用 ewm_mean 按标的计算 close 的指数移动平均。"""
    return ohlcv_pl.select(
        pl.col("close").ewm_mean(span=EWM_SPAN, adjust=False).over("symbol").alias("ema")
    )


r = benchmark_operation("ewm_span_20", "A_rolling", pd_ewm, pl_ewm)
rolling_results.append(r)

results.extend(rolling_results)

# %% [markdown]
# <a id="category-b-groupby-aggregations"></a>
#
# ## B 类：分组聚合
#
# 分组聚合是截面分析和重采样的基础操作。

# %%
print("\n" + "=" * 70)
print("CATEGORY B: GROUPBY AGGREGATIONS")
print("=" * 70)

groupby_results = []

# %% [markdown]
# <a id="b1-ohlcv-resampling-1-min-to-daily"></a>
#
# ### B1：OHLCV 重采样（1 分钟频率转日频）
#
# 将分钟 bar 聚合为日频 bar，是 bar 构建管线中的常见操作。


# %%
def pd_resample():
    return (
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
        .reset_index(drop=True)
    )


# %%
def pl_resample():
    """使用 Polars group_by 和 first/max/min/last/sum 将数据重采样为日频 bar。"""
    return (
        ohlcv_pl.group_by([pl.col("timestamp").dt.date().alias("day"), "symbol"])
        .agg(
            [
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
            ]
        )
        .drop(["day", "symbol"])
    )


r = benchmark_operation("ohlcv_resample_daily", "B_groupby", pd_resample, pl_resample)
groupby_results.append(r)

# %% [markdown]
# <a id="b2-cross-sectional-statistics-by-date"></a>
#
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
    return result.reset_index(drop=True)


# %%
def pl_cross_sectional():
    """使用 Polars 按时间戳计算截面统计量（mean、std、min、max）。"""
    return ohlcv_pl.group_by("timestamp").agg(
        [
            pl.col("close").mean().alias("close_mean"),
            pl.col("close").std().alias("close_std"),
            pl.col("close").min().alias("close_min"),
            pl.col("close").max().alias("close_max"),
            pl.col("volume").sum().alias("volume_sum"),
            pl.col("volume").mean().alias("volume_mean"),
        ]
    )


r = benchmark_operation(
    "cross_sectional_stats", "B_groupby", pd_cross_sectional, pl_cross_sectional
)
groupby_results.append(r)

# %% [markdown]
# <a id="b3-symbol-level-statistics"></a>
#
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
    return result.reset_index(drop=True)


# %%
def pl_symbol_stats():
    """使用 Polars group_by 按标的计算汇总统计量（close、volume、high、low）。"""
    return (
        ohlcv_pl.group_by("symbol")
        .agg(
            [
                pl.col("close").mean().alias("close_mean"),
                pl.col("close").std().alias("close_std"),
                pl.col("close").min().alias("close_min"),
                pl.col("close").max().alias("close_max"),
                pl.col("close").count().cast(pl.Int64).alias("close_count"),
                pl.col("volume").sum().alias("volume_sum"),
                pl.col("volume").mean().alias("volume_mean"),
                pl.col("high").max().alias("high_max"),
                pl.col("low").min().alias("low_min"),
            ]
        )
        .drop("symbol")
    )


r = benchmark_operation("symbol_stats", "B_groupby", pd_symbol_stats, pl_symbol_stats)
groupby_results.append(r)

results.extend(groupby_results)

# %% [markdown]
# <a id="category-c-window-functions"></a>
#
# ## C 类：窗口函数
#
# 窗口函数根据同组其他记录计算当前值，是截面标准化的基础工具。

# %%
print("\n" + "=" * 70)
print("CATEGORY C: WINDOW FUNCTIONS")
print("=" * 70)

window_results = []

# %% [markdown]
# <a id="c1-cross-sectional-z-score"></a>
#
# ### C1：截面 Z-score
#
# 在每个时间戳的截面内对收益率进行标准化。


# %%
def pd_zscore():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    grouped = returns.groupby(ohlcv_pd["timestamp"])
    zscore = (returns - grouped.transform("mean")) / grouped.transform("std")
    return zscore.rename("zscore")


# %%
def pl_zscore():
    """使用 Polars `.over()` 窗口按时间戳计算收益率的截面 z-score。"""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            (pl.col("returns") - pl.col("returns").mean().over("timestamp"))
            / pl.col("returns").std().over("timestamp")
        ).alias("zscore")
    )


r = benchmark_operation("cross_sectional_zscore", "C_window", pd_zscore, pl_zscore)
window_results.append(r)

# %% [markdown]
# <a id="c2-percentile-rank"></a>
#
# ### C2：分位数排名
#
# 将每个标的在对应时间戳截面中的收益率排名表示为比例。分母是参与排名的观测数量，这与 pandas 的 `rank(pct=True)`
# 一致。若改为除以最大排名——旧版 Polars 实现正是这样做的——只有最高排名没有并列时结果才一致：一旦出现并列，
# 平均排名会使最高名次低于观测数量，随后整个分组中的两列都会不同，而不只是在并列处不同。


# %%
def pd_rank():
    returns = ohlcv_pd.groupby("symbol")["close"].pct_change()
    return returns.groupby(ohlcv_pd["timestamp"]).rank(pct=True).rename("rank_pct")


# %%
def pl_rank():
    """使用 Polars 在每个时间戳的截面内计算收益率的分位数排名。"""
    return ohlcv_pl.with_columns(
        pl.col("close").pct_change().over("symbol").alias("returns")
    ).select(
        (
            pl.col("returns").rank().over("timestamp") / pl.col("returns").count().over("timestamp")
        ).alias("rank_pct")
    )


r = benchmark_operation("percentile_rank", "C_window", pd_rank, pl_rank)
window_results.append(r)

# %% [markdown]
# <a id="c3-lagged-values"></a>
#
# ### C3：滞后值
#
# `LAGS` 中的每个期限对应一列，这是自回归特征集的常见形式。


# %%
def pd_lags():
    return pd.DataFrame(
        {f"close_lag_{lag}": ohlcv_pd.groupby("symbol")["close"].shift(lag) for lag in LAGS}
    )


# %%
def pl_lags():
    """使用 Polars shift 和 `.over()` 按标的创建多个滞后列（1、5、21 天）。"""
    return ohlcv_pl.select(
        [pl.col("close").shift(lag).over("symbol").alias(f"close_lag_{lag}") for lag in LAGS]
    )


r = benchmark_operation("lagged_values", "C_window", pd_lags, pl_lags)
window_results.append(r)

results.extend(window_results)

# %% [markdown]
# <a id="category-d-filtering"></a>
#
# ## D 类：筛选
#
# 筛选操作根据条件选择数据子集；期权链处理中经常会用到复杂谓词。

# %%
print("\n" + "=" * 70)
print("CATEGORY D: FILTERING")
print("=" * 70)

filter_results = []

# %% [markdown]
# <a id="d1-simple-price-filter"></a>
#
# ### D1：简单价格筛选

# %%
# 预先计算价格阈值，即中位数。
price_threshold = float(ohlcv_pl.select(pl.col("close").median()).item())


def pd_simple_filter():
    result = ohlcv_pd[ohlcv_pd["close"] > price_threshold]
    return result


# %%
def pl_simple_filter():
    """使用 Polars `filter` 筛选 close 高于价格中位数的记录。"""
    result = ohlcv_pl.filter(pl.col("close") > price_threshold)
    return result


r = benchmark_operation("simple_filter", "D_filter", pd_simple_filter, pl_simple_filter)
filter_results.append(r)

# %% [markdown]
# <a id="d2-multi-condition-filter"></a>
#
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
    return result


# %%
def pl_multi_filter():
    """使用 Polars 布尔表达式组合价格、成交量与标的集合条件。"""
    result = ohlcv_pl.filter(
        (pl.col("close") > price_threshold)
        & (pl.col("volume") > volume_threshold)
        & (pl.col("symbol").is_in(symbol_list))
    )
    return result


r = benchmark_operation("multi_condition_filter", "D_filter", pd_multi_filter, pl_multi_filter)
filter_results.append(r)

# %% [markdown]
# <a id="d3-range-filter-options-style"></a>
#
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
    return result


# %%
def pl_range_filter():
    """使用 Polars `is_between` 按价格与成交量区间模拟期权价内外筛选。"""
    ref_price = price_threshold
    result = ohlcv_pl.filter(
        pl.col("close").is_between(ref_price * 0.95, ref_price * 1.05)
        & pl.col("volume").is_between(volume_threshold * 0.5, volume_threshold * 2.0)
    )
    return result


r = benchmark_operation("range_filter", "D_filter", pd_range_filter, pl_range_filter)
filter_results.append(r)

results.extend(filter_results)

# %% [markdown]
# <a id="category-e-joins"></a>
#
# ## E 类：连接
#
# 连接操作对于逐笔数据处理（成交与报价匹配）和面板数据操作都至关重要。

# %%
print("\n" + "=" * 70)
print("CATEGORY E: JOINS")
print("=" * 70)

join_results = []

# %% [markdown]
# <a id="e1-asof-join-trade-quote-matching"></a>
#
# ### E1：ASOF Join（成交与报价匹配）
#
# 将每笔成交与当时最近一条报价匹配，是逐笔数据分析的基础步骤。

# %% [markdown]
# 两个库都要求输入已排序，但所需的排序方式不同。pandas 的 `merge_asof` 要求整个数据框按 `on` 列排序，`by`
# 列由内部处理；Polars 则要求先按 `by` 列、再按 `on` 列排序。排序在此处一次性完成，并放在计时区域之外，因为
# 它是连接操作的前置条件，而不是操作本身的一部分。

# %%
trades_pd_sorted = trades_pd.sort_values("timestamp").reset_index(drop=True)
quotes_pd_sorted = quotes_pd.sort_values("timestamp").reset_index(drop=True)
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
    return result


r = benchmark_operation("asof_join", "E_join", pd_asof_join, pl_asof_join)
join_results.append(r)

# %% [markdown]
# <a id="e2-anti-join-find-unmatched-trades"></a>
#
# ### E2：反连接（Anti-Join，查找未匹配成交）
#
# 查找在相同时间戳没有对应报价的成交，用于检查数据质量。Polars 原生支持反连接；若当前 pandas 也支持，就使用该
# 功能。若不支持，唯一的做法是先进行带指示列的左连接，再筛选结果；这会先物化每一条匹配记录，随后又将其丢弃。这里
# 要测量的正是可用算法的差异，因此单元会检查当前安装的 pandas 支持哪种方式，而不根据版本号推断。
#
# 应将未匹配行数理解为数据生成器的特性，而非数据质量问题。`generate_tick_data` 生成的成交时间与报价时间网格相差
# 50 微秒，因此没有成交与报价时间戳相同，每笔成交都会被判为未匹配。连接操作仍然执行了完整工作量；只是没有覆盖
# 匹配路径。在大多数成交都能匹配的真实逐笔数据中，带指示列的连接需要构造并丢弃的行会比这里更多。


# %% [markdown]
# 下方单元会直接询问 pandas 是否原生支持反连接，而不是根据主版本号推断。版本检查可能无法反映实际安装的 pandas；
# 一旦判断错误，两侧都会运行带指示列的连接，Notebook 就会声称测试了一个实际上并未调用的特性。

# %%
try:
    pd.DataFrame({"k": [1]}).merge(pd.DataFrame({"k": [1]}), on="k", how="left_anti")
    HAS_PANDAS_ANTI_JOIN = True
except (TypeError, ValueError, KeyError):
    HAS_PANDAS_ANTI_JOIN = False
print(f"pandas native anti-join: {'yes' if HAS_PANDAS_ANTI_JOIN else 'no, using indicator merge'}")

ANTI_JOIN_KEYS = ["timestamp", "symbol"]
quote_keys_pd = quotes_pd_sorted[ANTI_JOIN_KEYS].drop_duplicates()
quote_keys_pl = quotes_pl_sorted.select(ANTI_JOIN_KEYS).unique()


def pd_anti_join():
    if HAS_PANDAS_ANTI_JOIN:
        return trades_pd_sorted.merge(quote_keys_pd, on=ANTI_JOIN_KEYS, how="left_anti")
    merged = trades_pd_sorted.merge(quote_keys_pd, on=ANTI_JOIN_KEYS, how="left", indicator=True)
    return merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)


# %%
def pl_anti_join():
    """使用 Polars 原生反连接查找没有匹配报价的成交。"""
    return trades_pl_sorted.join(quote_keys_pl, on=ANTI_JOIN_KEYS, how="anti")


r = benchmark_operation("anti_join", "E_join", pd_anti_join, pl_anti_join)
join_results.append(r)

# %% [markdown]
# <a id="e3-inner-join"></a>
#
# ### E3：内连接
#
# 使用标准内连接合并相关数据表。

# %% [markdown]
# 查找表只构建一次，再转换为另一种库所需的格式，而不是分别构建两张表。过去两侧分别调用 `np.random.choice` 抽取
# 行业，并通过各自库的 `unique()` 获取标的顺序；两种库的排序并不一致。因此两侧连接产生的表也不同，无法构成比较。

# %%
SECTORS = ["Tech", "Finance", "Healthcare", "Energy"]
symbols_df_pl = pl.DataFrame(
    {
        "symbol": sorted(ohlcv_pl["symbol"].unique().to_list()),
        "sector": np.random.choice(SECTORS, size=N_SYMBOLS),
    }
)
symbols_df_pd = symbols_df_pl.to_pandas()


def pd_inner_join():
    result = ohlcv_pd.merge(symbols_df_pd, on="symbol", how="inner")
    return result


# %%
def pl_inner_join():
    """使用 Polars 按 symbol 将 OHLCV 与行业查找表执行 inner join。"""
    result = ohlcv_pl.join(symbols_df_pl, on="symbol", how="inner")
    return result


r = benchmark_operation("inner_join", "E_join", pd_inner_join, pl_inner_join)
join_results.append(r)

results.extend(join_results)

# %% [markdown]
# <a id="category-f-lazy-evaluation-and-streaming"></a>
#
# ## F 类：惰性求值与流式处理
#
# 测试从 Parquet 读取数据时惰性求值带来的收益。Polars 通常可通过谓词下推在此类场景中获得较大优势。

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
# <a id="f1-lazy-filter-predicate-pushdown"></a>
#
# ### F1：惰性筛选（谓词下推）
#
# 在扫描阶段执行筛选；Polars 可将谓词下推至 Parquet 读取器。


# %%
def pd_lazy_filter():
    # pandas 必须先完整读取，再执行筛选。
    df = pd.read_parquet(parquet_path)
    result = df[df["close"] > price_threshold]
    return result


# %%
def pl_lazy_filter():
    """使用 Polars lazy API 扫描 Parquet，并通过 predicate pushdown 在读取时筛选。"""
    # Polars 将谓词下推，在读取阶段完成筛选。
    result = pl.scan_parquet(parquet_path).filter(pl.col("close") > price_threshold).collect()
    return result


r = benchmark_operation("lazy_filter", "F_lazy", pd_lazy_filter, pl_lazy_filter)
lazy_results.append(r)

# %% [markdown]
# <a id="f2-column-projection"></a>
#
# ### F2：列投影
#
# 只读取所需列；两个库都会对此进行优化。


# %%
def pd_column_projection():
    df = pd.read_parquet(parquet_path, columns=["timestamp", "symbol", "close", "volume"])
    return df


# %%
def pl_column_projection():
    """使用 Polars lazy scan 与 column projection 仅读取 Parquet 中的指定列。"""
    df = pl.scan_parquet(parquet_path).select(["timestamp", "symbol", "close", "volume"]).collect()
    return df


r = benchmark_operation("column_projection", "F_lazy", pd_column_projection, pl_column_projection)
lazy_results.append(r)

# %% [markdown]
# <a id="f3-combined-filter--aggregation-query-optimization"></a>
#
# ### F3：组合筛选与聚合（查询优化）
#
# 通过复合查询衡量 Polars 查询优化器带来的收益。


# %%
def pd_combined_query():
    df = pd.read_parquet(parquet_path)
    result = (
        df[df["close"] > price_threshold]
        .groupby("symbol")
        .agg({"close": "mean", "volume": "sum"})
        .reset_index()
    )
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
    return result


r = benchmark_operation("combined_query", "F_lazy", pd_combined_query, pl_combined_query)
lazy_results.append(r)

results.extend(lazy_results)

# %% [markdown]
# <a id="category-g-memory-efficiency"></a>
#
# ## G 类：内存效率
#
# 本节只报告每个库对自身数据框内存开销的统计结果。
#
# 过去这里会用 `psutil` 读取一次副本前后的常驻内存，并将差值当作副本占用的内存。但常驻内存差值无法回答这个问题：
# 分配器会优先使用已持有的内存页，并且释放时不会将内存归还给内核，因此读数反映的是分配器状态，而非副本本身；
# 当时打印的两个数值也没有在 Notebook 其他地方使用。
#
# 这两种统计口径实际测量的内容仍然值得了解，但必须说明它们的区别。两侧的数值列都按每个值 8 字节计算，对比率的
# 影响几乎可以忽略。比率主要由 symbol 列决定，而两个库对此采用了不同表示方式：pandas 将 object 列存为指向 Python
# 字符串对象的指针数组，每个字符串对象还有自己的头部，因此一个 7 个字符的 ticker 会占用几十字节。Polars 则将
# 同一列存为带偏移量的紧凑 UTF-8 数据，ticker 的占用接近其字符本身的大小。
#
# 这里两侧都没有针对重复值做特殊处理。该列保持为 `pl.String`：不同标的只有少数几个，转换为 categorical 确实可以
# 进一步压缩该列，但那将是另一种测量，本 Notebook 不会这样做。
#
# 下方两个数值都先按字节读取，再除以相同的换算因子。Polars 的 `estimated_size("mb")` 返回二进制兆字节，而
# pandas 的 `memory_usage` 返回字节；若只将其中一个除以 1e6、另一个保持原值，比率会被放大约 5%，这个差异足以
# 看起来像是两个库之间的真实差别。

# %%
print("\n" + "=" * 70)
print("CATEGORY G: MEMORY EFFICIENCY")
print("=" * 70)

memory_results = []

# %% [markdown]
# <a id="g1-what-each-library-says-the-panel-costs"></a>
#
# ### G1：各库报告的面板内存开销

# %%
gc.collect()
BYTES_PER_MB = 1e6

pd_estimated = ohlcv_pd.memory_usage(deep=True).sum() / BYTES_PER_MB
pl_estimated = ohlcv_pl.estimated_size("b") / BYTES_PER_MB

pd_symbol_mb = ohlcv_pd["symbol"].memory_usage(deep=True) / BYTES_PER_MB
pl_symbol_mb = ohlcv_pl["symbol"].estimated_size("b") / BYTES_PER_MB

print("Panel size, each library's own accounting:")
print(f"  pandas memory_usage(deep=True): {pd_estimated:.1f} MB")
print(f"  Polars estimated_size:          {pl_estimated:.1f} MB")
print(f"  Ratio:                          {pd_estimated / pl_estimated:.2f}x")
print("\nThe symbol column alone:")
print(
    f"  pandas: {pd_symbol_mb:.1f} MB of the {pd_estimated:.1f} MB, "
    f"{pd_symbol_mb * BYTES_PER_MB / total_rows:.0f} bytes a row"
)
print(
    f"  Polars: {pl_symbol_mb:.1f} MB of the {pl_estimated:.1f} MB, "
    f"{pl_symbol_mb * BYTES_PER_MB / total_rows:.0f} bytes a row"
)
print(f"  The symbols themselves are {len(ohlcv_pl['symbol'][0])} characters.")

memory_results.append(
    {
        "category": "G_memory",
        "measure": "panel_size_mb",
        "pandas_mb": pd_estimated,
        "polars_mb": pl_estimated,
        "ratio": pd_estimated / pl_estimated,
    }
)
memory_results.append(
    {
        "category": "G_memory",
        "measure": "symbol_column_mb",
        "pandas_mb": pd_symbol_mb,
        "polars_mb": pl_symbol_mb,
        "ratio": pd_symbol_mb / pl_symbol_mb,
    }
)

# %% [markdown]
# <a id="category-h-string-operations"></a>
#
# ## H 类：字符串操作
#
# 在包含大量标的代码的数据流程中，字符串操作往往会成为瓶颈。启用了 PyArrow 字符串的 pandas 与未启用时采用的处理
# 方式不同；设置单元会报告本次运行使用的是哪一种情况。

# %%
print("\n" + "=" * 70)
print("CATEGORY H: STRING OPERATIONS")
print("=" * 70)

string_results = []

# %% [markdown]
# <a id="h1-string-contains"></a>
#
# ### H1：字符串包含
#
# 待搜索的子串会从实际存在的标的代码中选取，而不是写死为某个字面值。这里使用 `SYM_0` 这样的字面值无法区分标的：
# 生成器会将标的命名为从 `SYM_000` 开始的序列，因此无论面板有 10 个还是 100 个标的，每个代码都以 `SYM_0` 开头，
# 筛选会选中所有标的；此时谓词永远为真，操作实际退化为全表扫描。选择在标的中占比最接近 `STRING_MATCH_TARGET_SHARE`
# 的数字，就能让子串搜索在不同标的数量下都具有区分度；单元还会打印实际达到的比例。


# %%
STRING_MATCH_TARGET_SHARE = 0.25

_symbols = ohlcv_pl["symbol"].unique().to_list()
STRING_MATCH_PATTERN = min(
    (str(digit) for digit in range(10)),
    key=lambda needle: abs(
        sum(needle in symbol for symbol in _symbols) / len(_symbols) - STRING_MATCH_TARGET_SHARE
    ),
)
_matching_symbols = sum(STRING_MATCH_PATTERN in symbol for symbol in _symbols)
assert 0 < _matching_symbols < len(_symbols), (
    f"{STRING_MATCH_PATTERN!r} matches {_matching_symbols} of {len(_symbols)} symbols, "
    "so the filter is not a filter"
)
print(
    f"String needle {STRING_MATCH_PATTERN!r} matches {_matching_symbols} of "
    f"{len(_symbols)} symbols ({_matching_symbols / len(_symbols):.0%})"
)


def pd_str_contains():
    return ohlcv_pd[ohlcv_pd["symbol"].str.contains(STRING_MATCH_PATTERN, regex=False)]


# %%
def pl_str_contains():
    """按标的列中的字面子串匹配筛选行。"""
    return ohlcv_pl.filter(pl.col("symbol").str.contains(STRING_MATCH_PATTERN, literal=True))


r = benchmark_operation("str_contains", "H_string", pd_str_contains, pl_str_contains)
string_results.append(r)

# %% [markdown]
# <a id="h2-string-replace"></a>
#
# ### H2：字符串替换


# %%
def pd_str_replace():
    return ohlcv_pd["symbol"].str.replace("SYM_", "SYMBOL_", regex=False).rename("symbol_new")


# %%
def pl_str_replace():
    """使用字面匹配模式下的 Polars `str.replace` 替换标的列中的子串。"""
    return ohlcv_pl.select(
        pl.col("symbol").str.replace("SYM_", "SYMBOL_", literal=True).alias("symbol_new")
    )


r = benchmark_operation("str_replace", "H_string", pd_str_replace, pl_str_replace)
string_results.append(r)

# %% [markdown]
# <a id="h3-string-extract-pattern-matching"></a>
#
# ### H3：字符串提取（模式匹配）


# %%
def pd_str_extract():
    return ohlcv_pd["symbol"].str.extract(r"SYM_(\d+)", expand=False).rename("symbol_num")


# %%
def pl_str_extract():
    """通过正则表达式捕获组提取标的代码末尾的数字。"""
    return ohlcv_pl.select(
        pl.col("symbol").str.extract(r"SYM_(\d+)", group_index=1).alias("symbol_num")
    )


r = benchmark_operation("str_extract", "H_string", pd_str_extract, pl_str_extract)
string_results.append(r)

results.extend(string_results)

# %% [markdown]
# <a id="results-summary"></a>
#
# ## 结果汇总
#
# 本单元不会做两件事。
#
# 第一，不会对加速比取算术平均。加速比是比率，交换两个库后，比率的算术平均并不对称：若一项操作中 Polars 快
# 10 倍，而另一项中慢 10 倍，算术平均会得到大于 5 的结果，而不是持平。两者的几何平均为 1（即持平）；交换两个库
# 后，加速比会取倒数，这正是比率汇总应有的性质。
#
# 第二，不会将内存测量与计时结果放在同一张表中。若将它们拼在一起，内存行的单位会是 MB，却出现在
# `pandas_time` 和 `polars_time` 列中；即使添加注释说明，也无法阻止这些数据被计入平均加速比和各库获胜次数，
# 或被画入加速比直方图及以秒为横纵轴的散点图。

# %%
print("\n" + "=" * 70)
print("BENCHMARK RESULTS SUMMARY")
print("=" * 70)

results_df = pl.DataFrame(results)

# 按类别汇总。
print("\n### By category")
category_summary = (
    results_df.group_by("category")
    .agg(
        [
            pl.col("speedup").log().mean().exp().alias("geometric_mean_speedup"),
            pl.col("speedup").min().alias("min_speedup"),
            pl.col("speedup").max().alias("max_speedup"),
            pl.len().alias("n_ops"),
        ]
    )
    .sort("geometric_mean_speedup", descending=True)
)
display(category_summary)

print("\n### Overall")
overall_speedup = results_df.select(pl.col("speedup").log().mean().exp()).item()
print(f"Geometric mean speedup (Polars over pandas): {overall_speedup:.2f}x")

operations_faster = results_df.filter(pl.col("speedup") > 1.0).height
operations_slower = results_df.filter(pl.col("speedup") < 1.0).height
print(f"Operations where Polars is faster: {operations_faster}/{results_df.height}")
print(f"Operations where pandas is faster: {operations_slower}/{results_df.height}")

print("\nDetailed results, sorted by speedup:")
display(results_df.sort("speedup", descending=True))

print("\nMemory, reported separately because megabytes are not seconds:")
display(pl.DataFrame(memory_results))

# %% [markdown]
# <a id="visualization"></a>
#
# ## 可视化

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Speedup by category",
        "Time per operation, widest gaps first",
        "Distribution of speedups",
        "pandas time against Polars time",
    ],
    specs=[
        [{"type": "bar"}, {"type": "bar"}],
        [{"type": "histogram"}, {"type": "scatter"}],
    ],
)

# 1. 按类别统计加速比。
cat_data = category_summary.sort("geometric_mean_speedup", descending=True)
fig.add_trace(
    go.Bar(
        x=cat_data["category"].to_list(),
        y=cat_data["geometric_mean_speedup"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"{v:.1f}x" for v in cat_data["geometric_mean_speedup"].to_list()],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)

# 2. 各项操作耗时（分组柱形图）。
sorted_results = results_df.sort("speedup", descending=True).head(TOP_OPERATIONS_CHARTED)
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
        showlegend=False,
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
        showlegend=False,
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
fig.update_yaxes(title_text="Speedup, geometric mean", row=1, col=1)

fig.update_xaxes(title_text="Operation", tickangle=45, row=1, col=2)
fig.update_yaxes(title_text="Time (s)", type="log", dtick=1, row=1, col=2)

fig.update_xaxes(title_text="Speedup (pandas time / Polars time)", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)

fig.update_xaxes(title_text="pandas time (s)", row=2, col=2)
fig.update_yaxes(title_text="Polars time (s)", row=2, col=2)

fig.update_layout(
    title_text="pandas against Polars, by operation category and by operation",
    height=850,
    width=1200,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    barmode="group",
)

print(
    f"pandas {PANDAS_VERSION} against Polars {POLARS_VERSION}, {ACTIVE_SCALE} scale, "
    f"{total_rows:,} rows, {results_df.height} operations, {TIMING_RUNS} timed runs each. "
    f"The upper-right panel shows the {min(TOP_OPERATIONS_CHARTED, results_df.height)} "
    f"operations with the widest gap."
)
# %% [markdown]
# 替代文本必须描述本次运行实际生成的图像，因此其中属于运行结果而非布局的信息会根据结果统计得出。若在文本中写入
# “每一组中 pandas 的柱形都更高”，就是在对他人的硬件作出结论；而替代文本正是为无法对照图像核实这一结论的读者
# 提供的。

# %%
_charted_pandas_slower = int((sorted_results["pandas_time"] > sorted_results["polars_time"]).sum())
_charted = sorted_results.height
_below_diagonal = operations_faster
show_plotly_with_alt(
    fig,
    "Four panels. Top left, one bar per timed operation category giving the geometric "
    "mean speedup of Polars over pandas, tallest on the left, each labelled with its "
    "multiple, against a dashed line at parity. Top right, paired bars of pandas time "
    "and Polars time on a logarithmic seconds axis, for the operations with the widest "
    "gaps rather than for all of them; the pandas bar is the taller of the pair in "
    f"{_charted_pandas_slower} of the {_charted} pairs shown. Bottom left, a histogram "
    "of the speedups with a dashed line at parity. Bottom right, a scatter of pandas "
    "time against Polars time, one point per operation, with a dashed diagonal marking "
    f"equal times; {_below_diagonal} of the {results_df.height} points sit below the "
    "diagonal, one for each operation Polars finished sooner.",
)

# %% [markdown]
# <a id="save-results"></a>
#
# ## 保存结果

# %%
# 保存详细结果。
csv_path = RESULTS_DIR / f"pandas_polars_{ACTIVE_SCALE.lower()}.csv"
results_df.write_csv(csv_path)
print(f"Results saved to: {display_path(csv_path)}")

# 保存汇总结果。
summary_df = pl.DataFrame(
    {
        "metric": [
            "pandas_version",
            "polars_version",
            "scale",
            "total_rows",
            "geometric_mean_speedup",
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
            str(results_df.height),
            str(operations_faster),
            str(operations_slower),
            str(COW_ENABLED),
            str(PYARROW_STRINGS),
        ],
    }
)
summary_path = RESULTS_DIR / f"pandas_polars_summary_{ACTIVE_SCALE.lower()}.csv"
summary_df.write_csv(summary_path)
print(f"Summary saved to: {display_path(summary_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点

# %% [markdown]
# 下方的排名根据本次运行结果计算，而不会直接写在说明文字中，因为排名会随数据规模和机器而变化。

# %%
_ranked = category_summary.sort("geometric_mean_speedup", descending=True)
_top2 = _ranked.head(2)["category"].to_list()
_bot2 = _ranked.tail(2)["category"].to_list()
print(f"Scale: {ACTIVE_SCALE} ({total_rows:,} rows)")
print(f"Widest Polars margin at this scale: {', '.join(_top2)}")
print(f"Narrowest margin, or pandas ahead: {', '.join(_bot2)}")

# %% [markdown]
# <a id="what-the-table-above-shows"></a>
#
# ### 如何解读上表
#
# 每一行表示本次数据规模下，该类别中 Polars 相对于 pandas 加速比的几何平均值。类别排序取决于数据规模，因此上方
# 单元会从表格中读取本次运行差距最大和最小的类别，而不在说明文字中预先指定。
#
# 不随数据规模变化的是其作用机制。Polars 的每次调用都会先支付固定的计划与调度开销，然后才处理数据。在小面板上，
# 这项开销在短操作中占比较大，因此性能差距较小且不稳定；同一类别在不同运行中可能落在持平线的任一侧。面板增大时，
# 固定开销保持不变，而实际工作量增加，能够并行化的操作就会逐渐拉开差距。在两种规模下运行 Notebook 即可观察到
# 这一趋势；哪些类别变化最大，既取决于所用库，也取决于机器的核心数。
#
# <a id="decision-framework"></a>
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
# <a id="migration-notes"></a>
#
# ### 迁移建议
#
# 1. **升级 pandas**，启用 Copy-on-Write 和 PyArrow 字符串：无需修改调用处，就能同时改变上方的内存数据和字符串
#    操作计时。设置单元会报告本次运行所用的 pandas 是否启用了这些特性。
# 2. **改用 Polars**：在你实际处理的数据规模下，先从上表中性能差距最大的类别开始迁移。
# 3. **新项目**：从 Polars 开始，并在绘图环节转换为 pandas；这是当前生态仍要求使用 pandas 的环节。
#
# **对应章节**：§2.4（数据存储）结合磁盘格式和数据库选型讨论 DataFrame 引擎选择。

# %%
print("=" * 70)
print("BENCHMARK COMPLETE")
print("=" * 70)
print(f"pandas {PANDAS_VERSION} vs Polars {POLARS_VERSION}, scale {ACTIVE_SCALE}")
print(f"Results: {display_path(csv_path)}")
