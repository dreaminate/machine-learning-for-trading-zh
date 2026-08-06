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
# # 文件格式存储基准测试
#
# **Docker 镜像**：`benchmark`
#
# **目的**：在同一个含 100 万行记录的 OHLCV 面板上，从写入时间、读取时间
# （强制物化后）和磁盘占用三个维度比较 CSV、Parquet、Feather（Arrow IPC）与
# HDF5，使 §2.4 讨论的取舍可以完整复现。
#
# **学习目标**：
# 1. 生成 §2.4 所采用的确定性 L 规模 OHLCV 基准面板
#    （100 个标的 × 每个标的 10,000 条日频记录 = 1,000,000 行）。
# 2. 分别测量各格式的写入与读取时间，并在每轮测试之间调用 `gc.collect()`。
# 3. 强制物化 Feather / HDF5 的读取结果，避免将内存映射或惰性读取误判为即时完成。
# 4. 量化列投影的性能收益（读取 2 列与读取全部 9 列相比）。
# 5. 绘制包含读取时间、写入时间和文件大小的三联比较图。
#
# **对应章节**：§2.4，文件存储基准测试。
#
# **前置条件**：PyTables（HDF5 后端）仅包含在 `benchmark` Docker 镜像中。
# 本地可使用 `uv run` 运行，也可执行
# `docker compose --profile benchmark run --rm benchmark python …`。

# %% [markdown]
# ## 环境准备

# %%
"""在 L 规模数据上比较 CSV、Parquet、Feather 与 HDF5 的存储性能。"""

import gc
import os
import time

# %% tags=["parameters"]
# 生产基准沿用 §2.4 的 L 规模设定：约 100 万行 OHLCV，内存占用约 100 MB。
# CI 中可通过 Papermill 将 `BENCHMARK_SCALE` 覆盖为 `"S"`。
BENCHMARK_SCALE = "L"

# %%
# `storage_benchmarks` 会在导入时读取 `BENCHMARK_SCALE`，因此必须先设置环境变量。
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
    time_operation,
    validate_result,
)
from utils.style import COLORS

OUTPUT_DIR = get_output_dir(2, "storage_benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. 生成基准面板
#
# `generate_ohlcv_data` 使用固定随机种子，为每个标的生成随机游走序列，从而得到
# 可重复的 OHLCV 面板，避免跨轮次的数据变化干扰格式比较。L 规模包含 100 个标的，
# 每个标的 10,000 行，共 100 万行。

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
# ## 2. CSV：通用基准
#
# CSV 是面向行的基准格式：可直接阅读、不压缩，也不保存 schema。其余格式均以它为
# 参照进行比较。

# %%
csv_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.csv"

gc.collect()
write_time, _ = time_operation(lambda: ohlcv_df.write_csv(csv_path))
csv_size = csv_path.stat().st_size
results.append(BenchmarkResult("CSV", "write", write_time, csv_size, total_rows))


def read_csv_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path))


gc.collect()
read_time, csv_result = time_operation(read_csv_materialized)
validate_result(csv_result, total_rows, "CSV read")
results.append(BenchmarkResult("CSV", "read", read_time, csv_size, total_rows))


def read_csv_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_csv(csv_path, columns=["close", "volume"]))


gc.collect()
columnar_time, _ = time_operation(read_csv_columnar)
results.append(BenchmarkResult("CSV", "columnar_read", columnar_time, csv_size, total_rows))

# %% [markdown]
# ## 3. Parquet：压缩列式标准
#
# Parquet 采用 row group 布局、字典编码和 Snappy 压缩，因此常被用作分析型负载的
# 默认格式。执行列投影时，只需读取目标列对应的 row group 数据块。

# %%
parquet_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.parquet"

gc.collect()
write_time, _ = time_operation(lambda: ohlcv_df.write_parquet(parquet_path))
parquet_size = parquet_path.stat().st_size
results.append(BenchmarkResult("Parquet", "write", write_time, parquet_size, total_rows))


def read_parquet_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path))


gc.collect()
read_time, parquet_result = time_operation(read_parquet_materialized)
validate_result(parquet_result, total_rows, "Parquet read")
results.append(BenchmarkResult("Parquet", "read", read_time, parquet_size, total_rows))


def read_parquet_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_parquet(parquet_path, columns=["close", "volume"]))


gc.collect()
columnar_time, _ = time_operation(read_parquet_columnar)
results.append(BenchmarkResult("Parquet", "columnar_read", columnar_time, parquet_size, total_rows))

# %% [markdown]
# ## 4. Feather（Arrow IPC）：零拷贝交换格式
#
# Feather 通过内存映射打开文件。单独调用 `read_ipc` 几乎会立即返回，因为此时尚未
# 真正读取数据。本节同时记录原始打开时间与列数据实际物化到内存所需的时间；只有
# 物化后的耗时才适合与其他格式比较。

# %%
feather_path = BENCHMARK_DIR / f"ohlcv_{ACTIVE_SCALE.lower()}.feather"

gc.collect()
write_time, _ = time_operation(lambda: ohlcv_df.write_ipc(feather_path))
feather_size = feather_path.stat().st_size
results.append(BenchmarkResult("Feather", "write", write_time, feather_size, total_rows))

gc.collect()
start = time.perf_counter()
_ = pl.read_ipc(feather_path)  # 原始句柄：已建立内存映射，但尚未物化
raw_handle_time = time.perf_counter() - start


def read_feather_materialized() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path))


gc.collect()
read_time, feather_result = time_operation(read_feather_materialized)
validate_result(feather_result, total_rows, "Feather read")
results.append(BenchmarkResult("Feather", "read", read_time, feather_size, total_rows))


def read_feather_columnar() -> pl.DataFrame:
    return force_materialize_polars(pl.read_ipc(feather_path, columns=["close", "volume"]))


gc.collect()
columnar_time, _ = time_operation(read_feather_columnar)
results.append(BenchmarkResult("Feather", "columnar_read", columnar_time, feather_size, total_rows))

# %% [markdown]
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


gc.collect()
write_time, _ = time_operation(write_hdf5)
hdf5_size = hdf5_path.stat().st_size
results.append(BenchmarkResult("HDF5", "write", write_time, hdf5_size, total_rows))


def read_hdf5_materialized() -> pd.DataFrame:
    with pd.HDFStore(hdf5_path, mode="r") as store:
        df = store["ohlcv"]
    return force_materialize_pandas(df)


gc.collect()
read_time, hdf5_result = time_operation(read_hdf5_materialized)
validate_result(hdf5_result, total_rows, "HDF5 read")
results.append(BenchmarkResult("HDF5", "read", read_time, hdf5_size, total_rows))
# fixed 格式的 HDF5 不支持列投影；以完整读取耗时作为列读取耗时，使比较图仍能纳入
# 该格式。
results.append(BenchmarkResult("HDF5", "columnar_read", read_time, hdf5_size, total_rows))

# %% [markdown]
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
# ## 7. 可视化

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "Read time (lower is better)",
        "Write time (lower is better)",
        "File size (smaller is better)",
    ],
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
    ),
    row=1,
    col=3,
)

fig.update_xaxes(title_text="Seconds (log)", row=1, col=1, type="log")
fig.update_xaxes(title_text="Seconds (log)", row=1, col=2, type="log")
fig.update_xaxes(title_text="MB", row=1, col=3)

_scale_word = {"S": "Small", "M": "Medium", "L": "Large"}.get(ACTIVE_SCALE, ACTIVE_SCALE)
fig.update_layout(
    title_text=f"File-Format Comparison ({_scale_word} scale, {total_rows:,} rows)",
    height=400,
    showlegend=False,
    paper_bgcolor=COLORS["bg_light"],
    plot_bgcolor=COLORS["bg_light"],
    # 加宽右边距，避免 `XX.X MB` 与 `X.XXs` 数值标签被裁切。
    margin=dict(l=60, r=80, t=70, b=50),
)

fig.show()

# %% [markdown]
# ## 要点
#
# - **建立内存映射不等于完成读取。** Feather 的原始句柄能在微秒级返回，是因为数据
#   尚未被访问。只有物化读取耗时才具备可比性。
# - **列投影能进一步放大列式格式的优势。** 对 Parquet 和 Feather 而言，读取 2 列
#   相对于读取全部 9 列的耗时大致随列数比例下降；CSV 必须完整解析每一行，收益很小。
# - **压缩节省的是磁盘空间，而不是计算时的内存。** Parquet 文件约为 CSV 的四分之一；
#   读取后两者都落入 Arrow buffer，内存占用相同。
# - **HDF5 fixed 格式只能整表处理。** 它可以读写完整面板，但无法执行列投影。
#
# ### 格式选择
#
# - **长期存储、云端使用、跨语言交换**：Parquet。
# - **Python 工具之间的本地数据交换**：Feather。
# - **需要追加写入的传统 Python 科研管线**：HDF5。
# - **人工查看或小规模导出**：CSV。
#
# ### 相关内容
#
# - 同一面板上的**数据库引擎**测试：`21_storage_benchmark_database`。
# - 基于 Parquet 的**日常数据生命周期**：`19_incremental_updates`。
# - **库级存储基础组件**：`18_data_management`。

# %%
save_benchmark_results(results, "formats")
