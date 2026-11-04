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
# <a id="file-format-storage-benchmark"></a>
#
# # 文件格式存储基准测试
#
# **运行环境**：锁定环境（`uv run`），详见下方前置条件。
#
# **目的**：在同一个含 100 万行记录的 OHLCV 面板上，从写入时间、读取时间
# （强制物化后）和磁盘占用三个维度比较 CSV、Parquet、Feather（Arrow IPC）与
# HDF5，使 §2.4 讨论的取舍可以完整复现。
#
# **学习目标**：
# 1. 按第 2.4 节引用的 L 规模，生成确定性的 OHLCV 基准面板（100 个代码 × 10,000 根 1 分钟 bar = 1,000,000 行）。
# 2. 在统一声明的计时策略下，测量各格式的写入和读取时间。
# 3. 对 Feather / HDF5 读取强制物化，避免内存映射或惰性读取看起来像是瞬时完成。
# 4. 量化列投影的性能优势（读取 2 列而非 9 列）。
# 5. 绘制三面板对比图（读取时间 / 写入时间 / 文件大小）。
#
# **对应章节**：§2.4，文件存储基准测试。
#
# **前置条件**：锁定环境中已包含 PyTables（HDF5 后端），因此从仓库根目录运行
# `uv run python 02_financial_data_universe/20_storage_benchmark_file.py` 即可执行本 Notebook；无需数据库服务，
# 与 `21_storage_benchmark_database` 不同。
#
# > **这些基准数据的运行环境**：锁定环境（`uv sync`，即 `uv.lock`），§2.4 报告的数据也来自该环境。当前
# > `benchmark` Docker 镜像解析到的 pandas 版本比 `uv.lock` 锁定的版本*更新*；新版 pandas 字符串 dtype 会使
# > PyTables 存储低基数 `symbol` 列时每行多占约 8 字节，导致相同面板的 HDF5 文件从约 71 MB 增至约 79 MB。
# > CSV、Parquet 和 Feather 不受影响。请在 `uv run` 环境下运行本 Notebook，以复现 §2.4。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境准备

# %%
"""在 L 规模数据上比较 CSV、Parquet、Feather 与 HDF5 的存储性能。"""

import gc
import os
import time

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# `BENCHMARK_SCALE` 用于选择面板规模。§2.4 报告的是生产规模；CI 会通过 Papermill 将其覆盖为小规模。下方的
# `ACTIVE_SCALE` 和打印行数会说明当前页面的数字来自哪种规模。

# %% tags=["parameters"]
BENCHMARK_SCALE = "L"

# %% [markdown]
# `utils.storage_benchmarks` 在导入时会从环境变量读取规模，因此必须在导入之前设置该变量，而不能在之后传给函数。

# %%
os.environ["BENCHMARK_SCALE"] = BENCHMARK_SCALE

import pandas as pd
import plotly.graph_objects as go
import polars as pl

# PyTables 是 HDF5 后端；若当前镜像不含该依赖，应立即报错。
import tables  # noqa: F401
from plotly.subplots import make_subplots

from utils.paths import get_output_dir
from utils.storage_benchmarks import (
    ACTIVE_SCALE,
    BENCHMARK_DIR,
    N_ROWS_PER_SYMBOL,
    N_SYMBOLS,
    BenchmarkResult,
    estimate_memory_mb,
    force_materialize_pandas,
    force_materialize_polars,
    generate_ohlcv_data,
    save_benchmark_results,
    time_read,
    time_write,
    validate_result,
)
from utils.style import COLORS, show_plotly_with_alt

OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="timing-policy"></a>
#
# ## 计时策略
#
# 下方所有数值都采用同一计时策略，并以相同方式应用于四种格式。如果被比较对象采用不同计时策略，就不能构成公平
# 比较，因此在此先说明，而不将说明分散在各个调用位置：
#
# - **写入**（`time_write`）——单次测量，不预热。面板写入是每个数据集只执行一次的操作，因此按此方式计时。
# - **读取**（`time_read`）——先进行一次不计时的预热读取，再对 `TIMING_RUNS` 次读取取平均。**这些是缓存预热
#   后的数据。** 文件刚写入且已反复读取，因此仍位于操作系统页缓存中。
#
# 缓存预热后的读取如实反映了研究循环中的*重复访问*模式，但会让内存映射格式显得更快：Feather 映射的页面已经
# 驻留内存，因此下方读取时间接近其最佳情况。从磁盘首次读取冷文件时，与 Parquet 的差距会缩小；在网络或对象存储
# 上，压缩格式通常会明显胜出，因为需要传输的字节更少。这里的排名仅适用于缓存预热、本地、重复读取的情况——这正是
# §2.4 为这些数字注明的限制。

# %% [markdown]
# <a id="1-generate-the-benchmark-panel"></a>
#
# ## 1. 生成基准面板
#
# `generate_ohlcv_data` 会返回确定性的 OHLCV 面板：各代码使用固定随机种子的随机游走，因此不同运行之间不会因数据
# 漂移而干扰格式比较。L 规模包含 100 个代码 × 10,000 根 1 分钟 bar = 100 万行，分布于 26 个常规交易时段
# （每个时段 390 根 bar），因此面板保留了真实分钟数据中的隔夜和周末缺口。所有代码共用同一交易时段网格，正如
# 任何同步 bar 面板一样。

# %%
ohlcv_df = generate_ohlcv_data(n_symbols=N_SYMBOLS, n_rows=N_ROWS_PER_SYMBOL)
ohlcv_pandas = ohlcv_df.to_pandas()

panel_summary = pl.DataFrame(
    {
        "field": [
            "scale",
            "symbols",
            "rows per symbol",
            "total rows",
            "in-memory size (Polars, MB)",
            "in-memory size (pandas, MB)",
        ],
        "value": [
            ACTIVE_SCALE,
            f"{N_SYMBOLS:,}",
            f"{N_ROWS_PER_SYMBOL:,}",
            f"{len(ohlcv_df):,}",
            f"{estimate_memory_mb(ohlcv_df):.2f}",
            f"{estimate_memory_mb(ohlcv_pandas):.2f}",
        ],
    }
)
panel_summary

# %%
total_rows = len(ohlcv_df)
results: list[BenchmarkResult] = []

# %% [markdown]
# <a id="2-csv--universal-baseline"></a>
#
# ## 2. CSV：通用基准
#
# CSV 是面向行的基准格式：可直接阅读、不压缩，也不保存 schema。其余格式均以它为
# 参照进行比较。

# %%
csv_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.csv"

write_time, _ = time_write(lambda: ohlcv_df.write_csv(csv_path))
csv_size = csv_path.stat().st_size
results.append(BenchmarkResult("CSV", "write", write_time, csv_size, total_rows))


def read_csv_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path))


read_time, csv_result = time_read(read_csv_materialized)
validate_result(csv_result, total_rows, "CSV read")
results.append(BenchmarkResult("CSV", "read", read_time, csv_size, total_rows))


def read_csv_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_csv_columnar)
results.append(BenchmarkResult("CSV", "columnar_read", columnar_time, csv_size, total_rows))

# %% [markdown]
# <a id="3-parquet--compressed-columnar-standard"></a>
#
# ## 3. Parquet：压缩列式标准
#
# Parquet 采用 row group 布局、字典编码和 Snappy 压缩，因此常被用作分析型负载的
# 默认格式。执行列投影时，只需读取目标列对应的 row group 数据块。

# %%
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"

write_time, _ = time_write(lambda: ohlcv_df.write_parquet(parquet_path))
parquet_size = parquet_path.stat().st_size
results.append(BenchmarkResult("Parquet", "write", write_time, parquet_size, total_rows))


def read_parquet_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path))


read_time, parquet_result = time_read(read_parquet_materialized)
validate_result(parquet_result, total_rows, "Parquet read")
results.append(BenchmarkResult("Parquet", "read", read_time, parquet_size, total_rows))


def read_parquet_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_parquet_columnar)
results.append(BenchmarkResult("Parquet", "columnar_read", columnar_time, parquet_size, total_rows))

# %% [markdown]
# <a id="4-feather-arrow-ipc--zero-copy-interchange"></a>
#
# ## 4. Feather（Arrow IPC）：零拷贝交换格式
#
# Feather 通过内存映射打开文件。单独调用 `read_ipc` 几乎会立即返回，因为此时尚未
# 真正读取数据。本节同时记录原始打开时间与列数据实际物化到内存所需的时间；只有
# 物化后的耗时才适合与其他格式比较。

# %%
feather_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.feather"

write_time, _ = time_write(lambda: ohlcv_df.write_ipc(feather_path))
feather_size = feather_path.stat().st_size
results.append(BenchmarkResult("Feather", "write", write_time, feather_size, total_rows))

gc.collect()
start = time.perf_counter()
_ = pl.read_ipc(feather_path)  # 原始句柄：已建立内存映射，但尚未物化
raw_handle_time = time.perf_counter() - start


def read_feather_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path))


read_time, feather_result = time_read(read_feather_materialized)
validate_result(feather_result, total_rows, "Feather read")
results.append(BenchmarkResult("Feather", "read", read_time, feather_size, total_rows))


def read_feather_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path, columns=["close", "volume"]))


columnar_time, _ = time_read(read_feather_columnar)
results.append(BenchmarkResult("Feather", "columnar_read", columnar_time, feather_size, total_rows))

# %% [markdown]
# <a id="5-hdf5--legacy-scientific-container"></a>
#
# ## 5. HDF5：传统科研数据容器
#
# 在早于 Parquet 建立的科研代码库中，HDF5 仍较常见。`pandas.HDFStore` 使用的
# `fixed` 格式不支持列投影，因此为保持比较口径一致，这里将其列读取耗时记为完整
# 读取耗时。

# %%
hdf5_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.h5"


def write_hdf5() -> None:
    with pd.HDFStore(hdf5_path, mode="w") as store:
        store["ohlcv"] = ohlcv_pandas


write_time, _ = time_write(write_hdf5)
hdf5_size = hdf5_path.stat().st_size
results.append(BenchmarkResult("HDF5", "write", write_time, hdf5_size, total_rows))


def read_hdf5_materialized() -> pd.DataFrame:
    with pd.HDFStore(hdf5_path, mode="r") as store:
        df = store["ohlcv"]
    return force_materialize_pandas(df)


read_time, hdf5_result = time_read(read_hdf5_materialized)
validate_result(hdf5_result, total_rows, "HDF5 read")
results.append(BenchmarkResult("HDF5", "read", read_time, hdf5_size, total_rows))
# fixed 格式的 HDF5 不支持列投影；以完整读取耗时作为列读取耗时，使比较图仍能纳入
# 该格式。
results.append(BenchmarkResult("HDF5", "columnar_read", read_time, hdf5_size, total_rows))

# %% [markdown]
# <a id="6-results-summary"></a>
#
# ## 6. 结果汇总

# %%
results_df = pl.DataFrame(
    [
        {
            "format": r.name,
            "operation": r.operation,
            "time_s": r.time_seconds,
            "size_mb": r.size_bytes / 1e6,
            "throughput_M_rows_s": r.rows_per_second / 1e6,
        }
        for r in results
    ]
)

# %%
write_summary = (
    results_df.filter(pl.col("operation") == "write")
    .select(["format", "time_s", "size_mb", "throughput_M_rows_s"])
    .sort("time_s")
)
write_summary

# %%
read_summary = (
    results_df.filter(pl.col("operation") == "read")
    .select(["format", "time_s", "throughput_M_rows_s"])
    .sort("time_s")
)
read_summary

# %%
columnar_summary = (
    results_df.filter(pl.col("operation") == "columnar_read")
    .select(["format", "time_s", "throughput_M_rows_s"])
    .sort("time_s")
)
columnar_summary

# %%
full_read = results_df.filter(pl.col("operation") == "read").select(["format", "time_s"])
col_read = (
    results_df.filter(pl.col("operation") == "columnar_read")
    .select(["format", "time_s"])
    .rename({"time_s": "columnar_time_s"})
)
projection_speedup = (
    full_read.join(col_read, on="format")
    .with_columns(speedup=pl.col("time_s") / pl.col("columnar_time_s"))
    .select(["format", "time_s", "columnar_time_s", "speedup"])
    .sort("speedup", descending=True)
)
projection_speedup

# %% [markdown]
# 内存映射的读取结果必须经过物化才能用于计算。下面的原始 `read_ipc` 句柄耗时不纳入
# 横向比较，只用于观察它与 Feather 物化读取耗时之间的差距。

# %%
print(f"Feather raw handle (memory-mapped, not materialized): {raw_handle_time:.4f} s")

# %% [markdown]
# <a id="7-visualisation"></a>
#
# ## 7. 可视化

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["Read", "Write", "Size"],
    horizontal_spacing=0.12,
)

read_data = results_df.filter(pl.col("operation") == "read").sort("time_s")
write_data = results_df.filter(pl.col("operation") == "write").sort("time_s")
size_data = results_df.filter(pl.col("operation") == "write").sort("size_mb")

fig.add_trace(
    go.Bar(
        y=read_data["format"].to_list(),
        x=read_data["time_s"].to_list(),
        orientation="h",
        marker_color=COLORS["blue"],
        text=[f"{t:.3f}s" for t in read_data["time_s"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        y=write_data["format"].to_list(),
        x=write_data["time_s"].to_list(),
        orientation="h",
        marker_color=COLORS["amber"],
        text=[f"{t:.3f}s" for t in write_data["time_s"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(
        y=size_data["format"].to_list(),
        x=size_data["size_mb"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
        text=[f"{s:.1f} MB" for s in size_data["size_mb"].to_list()],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=3,
)

fig.update_xaxes(title_text="Seconds (log)", row=1, col=1, type="log")
fig.update_xaxes(title_text="Seconds (log)", row=1, col=2, type="log")
fig.update_xaxes(title_text="MB", row=1, col=3)

_scale_word = {"S": "Small", "M": "Medium", "L": "Large"}.get(ACTIVE_SCALE, ACTIVE_SCALE)
print(f"Benchmark panel: {_scale_word} scale, {total_rows:,} rows")
fig.update_layout(
    title_text="Read time, write time and file size by format",
    height=400,
    showlegend=False,
    paper_bgcolor=COLORS["bg_light"],
    plot_bgcolor=COLORS["bg_light"],
    # 加宽右边距，避免 `XX.X MB` 与 `X.XXs` 数值标签被裁切。
    margin=dict(l=60, r=80, t=70, b=50),
)

show_plotly_with_alt(
    fig,
    "Three horizontal-bar panels, one per format in each. The left and middle plot read and "
    "write time on logarithmic axes, each bar labelled with its time in seconds and the "
    "bars sorted shortest at the bottom. The right plots file size in megabytes on a linear "
    "axis, each bar labelled and sorted the same way. The ordering of the formats differs "
    "between the three panels.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **内存映射不等于读取。** 原始 Feather 句柄几乎会立即返回，因为数据尚未被访问；首次访问页面时才会产生成本。
#   物化后的读取结果才适合将四种格式放在同一标准下比较，上方图表也使用了这一计时结果。
# - **没有一种格式在三个面板上都胜出。** 读取最快、写入最快和磁盘占用最小的并非同一种格式，因此这是一项取舍，
#   而不是单一排名。应优先关注哪个指标，取决于面板是只写入一次并反复读取，还是需要通过网络传输。
# - **列投影是列式格式快速读取的关键，CSV 不具备这一优势。** 对 Parquet 和 Feather 而言，只读取数列而非完整
#   schema 的成本大致随所读列数成比例降低。CSV 几乎没有收益，因为读取某一行靠后的字段时，必须解析它之前的所有字段。
# - **压缩缩小的是文件，而不是数据框。** Parquet 的文件大小只有 CSV 的一小部分；但两者读回内存后的占用相同，
#   因为数据最终都存放在相同的 Arrow 缓冲区中。格式选择影响磁盘和网络，不改变数据加载后的内存成本。
# - **HDF5 fixed 格式只支持整表读写。** 它可以读取或写入整个面板，但不支持列投影。
#
# <a id="format-picks"></a>
#
# ### 格式选择
#
# - **长期存储、云端使用、跨语言交换**：Parquet。
# - **Python 工具之间的本地数据交换**：Feather。
# - **需要追加写入的传统 Python 科研管线**：HDF5。
# - **人工查看或小规模导出**：CSV。
#
# <a id="cross-references"></a>
#
# ### 相关内容
#
# - 同一面板上的**数据库引擎**测试：`21_storage_benchmark_database`。
# - 基于 Parquet 的**日常数据生命周期**：`19_incremental_updates`。
# - **库级存储基础组件**：`18_data_management`。

# %%
_results_csv = save_benchmark_results(results, "formats")
