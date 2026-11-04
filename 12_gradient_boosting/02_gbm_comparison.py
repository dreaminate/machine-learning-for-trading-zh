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
# <a id="gbm-library-benchmark-sklearn-vs-xgboost-vs-lightgbm-vs-catboost"></a>
#
# # GBM 程序库基准比较：sklearn、XGBoost、LightGBM 与 CatBoost
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 12 章，第 12.2 节**：主力方法——Gradient Boosting Machines
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 在 CPU 和 GPU 上对四种梯度提升实现进行基准测试，衡量准确性（IC）、训练时间和内存消耗。其目标是为从业者选择程序库提供具体数据，而非依赖普遍认知。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 比较 sklearn HistGradientBoosting、XGBoost、LightGBM 和 CatBoost
# - 在真实金融数据集上测量 GPU 加速效果
# - 理解模型复杂度（轻量/中等/重型预设）如何影响准确率、速度和内存之间的权衡
# - 演示单调约束和 SHAP 依赖分析
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.2 节**：程序库比较与 GPU 训练讨论
# - **相关内容**：超参数优化见 `04_optuna_tuning`
# - **相关内容**：SHAP 基础见 `08_shap_analysis`

# %%
"""GBM 程序库基准测试：比较 sklearn、XGBoost、LightGBM 和 CatBoost 的准确率、速度与内存消耗。"""

# 在导入 ml4t.diagnostic 之前先导入 torch。前者会间接 dlopen 系统旧版
# `libcudart.so.12`，并优先占用符号解析；之后再导入 torch 会因
# `undefined symbol: cudaGetDriverEntryPointByVersion` 报错。
import gc
import os
import subprocess
import time
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import psutil
import torch  # noqa: F401
from IPython.display import Markdown, display
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.metrics import ndcg_score

from case_studies.utils.gbm import (
    create_model,
    load_gbm_config,
)

# LightGBM 在使用数组和 eval_set 拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。只屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


from utils.modeling import load_modeling_dataset
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, show_with_alt

# 每个程序库使用一种颜色，CPU 和 GPU 图表保持一致。COLOR_CYCLER 的前四种颜色在视觉上可区分；蓝色、板岩色和中性色都接近海军蓝，在分组柱状图中难以辨认。
LIB_COLORS = {
    "sklearn_hgb": COLOR_CYCLER[0],  # 海军蓝
    "xgboost": COLOR_CYCLER[1],  # 金色
    "lightgbm": COLOR_CYCLER[2],  # 铜色
    "catboost": COLOR_CYCLER[3],  # 绿色
}


def report_no_gpu(section: str) -> None:
    """说明 GPU 章节未产生结果，避免空白章节被误认为缺失。"""
    display(
        Markdown(
            f"**{section}**: no GPU was detected in this run, so this "
            "section is empty. The prose above describes what it measures."
        )
    )


# %% [markdown]
# <a id="gpu-detection"></a>
#
# ### 检测 GPU
# 探测 NVIDIA GPU 是否可用，并测试各 GBM 程序库的 GPU 后端，以确定纳入哪些基准配置。


# %%
def detect_gpu_capabilities() -> dict[str, Any]:
    """检测各 GBM 程序库可用的 GPU 后端。

    先通过 nvidia-smi 探测 NVIDIA GPU，再对每个程序库进行小规模拟合测试。
    """
    caps: dict[str, Any] = {
        "has_nvidia": False,
        "gpu_name": "none",
        "gpu_vram_mb": 0,
        "xgboost_cuda": False,
        "lightgbm_cuda": False,
        "catboost_gpu": False,
    }

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            parts = out.stdout.strip().split(", ")
            caps["has_nvidia"] = True
            caps["gpu_name"] = parts[0]
            caps["gpu_vram_mb"] = int(parts[1]) if len(parts) > 1 else 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    if caps["has_nvidia"]:
        _X = np.random.randn(20, 3).astype(np.float32)
        _y = np.random.randn(20).astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                import xgboost as xgb

                xgb.XGBRegressor(
                    n_estimators=2, device="cuda", tree_method="hist", verbosity=0
                ).fit(_X, _y)
                caps["xgboost_cuda"] = True
            except Exception:
                pass
            try:
                import lightgbm as lgb

                lgb.LGBMRegressor(n_estimators=2, device="cuda", verbose=-1).fit(_X, _y)
                caps["lightgbm_cuda"] = True
            except Exception:
                pass
            try:
                import catboost as cb

                cb.CatBoostRegressor(
                    iterations=2, task_type="GPU", verbose=0, allow_writing_files=False
                ).fit(_X, _y)
                caps["catboost_gpu"] = True
            except Exception:
                pass

    return caps


# %% tags=["parameters"]
CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"
# 0 = 全部标的
MAX_SYMBOLS = 0
SEED = 42
# 限制并行度，以模拟一般读者使用的机器。所有程序库都被限制为 N_JOBS 个线程；同时还必须以 OMP_NUM_THREADS=N_JOBS 运行，以限制 sklearn_hgb 的 OpenMP 路径。
N_JOBS = 8


# %%
set_global_seeds(SEED)
# %%
CHAPTER_DIR = get_chapter_dir(12)
OUTPUT_DIR = CHAPTER_DIR / "output" / "benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-gpu-detection"></a>
#
# ## 1. GPU 检测
#
# 我们探测系统的 GPU 可用性。XGBoost 和 LightGBM 直接使用 CUDA；CatBoost 有自己的 GPU 后端。sklearn 不支持 GPU。

# %%
gpu_caps = detect_gpu_capabilities()

gpu_info = pl.DataFrame([{"capability": k, "value": str(v)} for k, v in gpu_caps.items()])
gpu_info

# %%
HAS_GPU = gpu_caps.get("has_nvidia", False)
GPU_LIBRARIES = []
if HAS_GPU:
    if gpu_caps.get("xgboost_cuda"):
        GPU_LIBRARIES.append("xgboost")
    if gpu_caps.get("lightgbm_cuda"):
        GPU_LIBRARIES.append("lightgbm")
    if gpu_caps.get("catboost_gpu"):
        GPU_LIBRARIES.append("catboost")

print(f"GPU available: {HAS_GPU}")
if HAS_GPU:
    print(f"GPU name: {gpu_caps.get('gpu_name', 'unknown')}")
    print(f"GPU-capable libraries (CUDA only): {GPU_LIBRARIES}")
else:
    print("No NVIDIA GPU detected; running the CPU-only benchmark")

# %% [markdown]
# <a id="2-load-benchmark-data"></a>
#
# ## 2. 加载基准数据
#
# 我们使用 ETF 数据集作为基准目标（99 个标的，约 25.1 万行，71 个特征）。使用单个 walk-forward 折可避免交叉验证开销，同时生成符合实际的训练/测试切分。

# %%
mds = load_modeling_dataset(CASE_STUDY, LABEL, max_symbols=MAX_SYMBOLS)
split = mds.splits[0]  # 仅使用第一折
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

primary_entity_col = mds.entity_cols[0]

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values
dates_train = df.loc[train_mask, date_col].values
symbols_train = df.loc[train_mask, primary_entity_col].values
dates_test = df.loc[test_mask, date_col].values
symbols_test = df.loc[test_mask, primary_entity_col].values

# 删除 NaN 标签
train_valid = np.isfinite(y_train)
test_valid = np.isfinite(y_test)
X_train, y_train = X_train[train_valid], y_train[train_valid]
X_test, y_test = X_test[test_valid], y_test[test_valid]
dates_train, symbols_train = dates_train[train_valid], symbols_train[train_valid]
dates_test, symbols_test = dates_test[test_valid], symbols_test[test_valid]

print(f"Dataset: {CASE_STUDY}")
print(
    f"  Train: {len(X_train):,} rows ({str(split['train_start'])[:10]} → {str(split['train_end'])[:10]})"
)
print(
    f"  Test:  {len(X_test):,} rows ({str(split['val_start'])[:10]} → {str(split['val_end'])[:10]})"
)
print(f"  Features: {len(FEATURE_COLS)}")


# %% [markdown]
# <a id="3-benchmark-infrastructure"></a>
#
# ## 3. 基准测试基础设施
#
# 我们定义基准网格：4 个程序库 × 3 种预设 × {CPU, GPU}。通过 RSS 差值（训练前后进程驻留内存变化）追踪内存使用量。


# %%
def get_rss_mb() -> float:
    """返回当前进程的 RSS（单位：MB）。"""
    return psutil.Process().memory_info().rss / 1e6


# %%
CPU_LIBRARIES = ["sklearn_hgb", "xgboost", "lightgbm", "catboost"]
PRESET_NAMES = ["light", "medium", "heavy"]

# 构建基准网格
benchmark_grid = []
for preset in PRESET_NAMES:
    for lib in CPU_LIBRARIES:
        benchmark_grid.append({"library": lib, "preset": preset, "device": "cpu"})
    if HAS_GPU:
        for lib in GPU_LIBRARIES:
            benchmark_grid.append({"library": lib, "preset": preset, "device": "cuda"})

n_cpu = sum(1 for r in benchmark_grid if r["device"] == "cpu")
n_gpu = sum(1 for r in benchmark_grid if r["device"] == "cuda")
print(f"Benchmark grid: {len(benchmark_grid)} configurations ({n_cpu} CPU + {n_gpu} GPU)")

# 显示预设配置
for name in PRESET_NAMES:
    cfg = load_gbm_config(name)
    print(f"  {name:8s}: {cfg['n_trees']} trees, depth={cfg['max_depth']}, lr={cfg['lr']}")

# %% [markdown]
# <a id="4-run-benchmark"></a>
#
# ## 4. 运行基准测试
#
# 每种配置都在完整训练集上进行训练，并在测试集上预测。我们记录 IC、实际训练耗时和 RSS 内存差值。

# %%
results = []

for i, run in enumerate(benchmark_grid):
    lib, preset, device = run["library"], run["preset"], run["device"]
    config = load_gbm_config(preset)
    label = f"{lib}/{preset}/{device}"

# 创建模型，并将各程序库的并行度限制为 N_JOBS
    model = create_model(lib, config, device=device)
    if lib in ("xgboost", "lightgbm"):
        model.set_params(n_jobs=N_JOBS)
    elif lib == "catboost":
        model.set_params(thread_count=N_JOBS)
# sklearn_hgb 会遵守运行环境中设置的 OMP_NUM_THREADS

# 测量内存前强制执行垃圾回收
    gc.collect()
    rss_before = get_rss_mb()

# 训练并计时
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    rss_after = get_rss_mb()
    mem_delta = max(0, rss_after - rss_before)

# 进行预测并计时（与 IC 计算分开，以便测量原始推理速度）。第一次调用用于预热并分摊首次预测时的分配开销；第二次调用进行实际计时。吞吐量以行/秒报告。
    _ = model.predict(X_test[: min(1024, len(X_test))])
    t1 = time.perf_counter()
    y_pred_test = model.predict(X_test)
    predict_test_elapsed = time.perf_counter() - t1
    t2 = time.perf_counter()
    y_pred_train = model.predict(X_train)
    predict_train_elapsed = time.perf_counter() - t2

    train_ic = cross_sectional_ic_mean(y_train, y_pred_train, dates_train, symbols_train)
    test_ic = cross_sectional_ic_mean(y_test, y_pred_test, dates_test, symbols_test)

    predict_throughput = (
        len(X_test) / predict_test_elapsed if predict_test_elapsed > 0 else float("nan")
    )

    results.append(
        {
            "library": lib,
            "preset": preset,
            "device": device,
            "test_ic": round(test_ic, 4),
            "train_ic": round(train_ic, 4),
            "time_s": round(elapsed, 2),
            "predict_test_s": round(predict_test_elapsed, 4),
            "predict_train_s": round(predict_train_elapsed, 4),
            "predict_rows_per_s": round(predict_throughput, 0),
            "mem_mb": round(mem_delta, 0),
            "n_trees": config["n_trees"],
        }
    )

    print(
        f"  [{i + 1:2d}/{len(benchmark_grid)}] {label:35s}  IC={test_ic:+.4f}  "
        f"fit={elapsed:6.2f}s  pred={predict_test_elapsed:.4f}s ({predict_throughput / 1e3:5.1f}k rows/s)  {mem_delta:5.0f} MB"
    )

# 释放模型，避免内存累积
    del model
    gc.collect()

print(f"\nCompleted {len(results)} benchmark runs")

# %%
# 保存原始基准结果
results_df = pl.DataFrame(results)
benchmark_path = OUTPUT_DIR / "gbm_benchmark.parquet"
results_df.write_parquet(benchmark_path)
# 打印相对仓库根目录的路径，避免 notebook 输出包含依赖机器或容器的绝对路径（例如 Docker 容器中的 /app/...）。
print(f"Saved benchmark results to {benchmark_path.relative_to(CHAPTER_DIR.parent)}")

# %% [markdown]
# <a id="5-accuracy-results-ic"></a>
#
# ## 5. 准确率结果（IC）
#
# 按程序库、预设和设备呈现测试集 IC。仅有一个折时，这种大小的差异不能据此判定方法不同：这里没有区间估计，因此应关注表中的符号和离散程度，而非进行排名。

# %%
# IC 透视表：程序库 × 预设，仅 CPU
ic_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="test_ic")
    .sort("preset")
)
ic_cpu

# %%
if HAS_GPU:
    # 各程序库的 IC 比较：CPU 与 GPU
    ic_device = (
        results_df.filter(pl.col("library").is_in(GPU_LIBRARIES))
        .pivot(on="device", index=["library", "preset"], values="test_ic")
        .sort(["library", "preset"])
    )
    from IPython.display import display

    display(ic_device)

# %% [markdown]
# **解读**：在 ETF 范围的单个 walk-forward 折上，所有程序库和预设的测试 IC 均为负值；具体范围见上表。这并不代表 GBM 家族的表现不佳，而是说明针对噪声较大的 ETF 特征，未经调优的 21 日收益回归在样本外表现如何；这正是本基准所检验的假设。
# 本基准可用于比较*工程表现*（下文的耗时、内存和 GPU 行为）；准确率结论则应基于多折 CV 和调优后的超参数（见 notebook `04_optuna_tuning`）。同一程序库的 CPU 和 GPU 版本可能因浮点精度而产生不同预测（GPU 直方图分箱通常使用 FP32），因此上方 CPU 与 CUDA 列中的 IC 差异正体现了这一点，不是实现错误。

# %% [markdown]
# <a id="6-training-time-results"></a>
#
# ## 6. 训练时间结果
#
# 实际训练耗时反映硬件与算法效率。在中等线程数下，LightGBM 的直方图方法通常在 CPU 上最快；当树数量较多时，CatBoost 和 XGBoost 从 GPU 获得的加速最大。

# %%
# 耗时透视表：程序库 × 预设，仅 CPU
time_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="time_s")
    .sort("preset")
)
time_cpu

# %% [markdown]
# **CPU 线程设置。** 每个模型均使用 `N_JOBS=8` 构建（XGBoost/LightGBM 设置 `n_jobs=8`，CatBoost 设置 `thread_count=8`），并以 `OMP_NUM_THREADS=8` 调用脚本，从而限制 scikit-learn HistGradientBoosting 路径的线程数。八线程代表普通读者使用的机器；每棵树的划分决策不受线程数影响，变化的只有耗时。

# %%
if HAS_GPU:
    # GPU 加速比
    cpu_times = results_df.filter(
        (pl.col("device") == "cpu") & pl.col("library").is_in(GPU_LIBRARIES)
    ).select(["library", "preset", "time_s"])

    gpu_times = results_df.filter(pl.col("device") == "cuda").select(
        ["library", "preset", pl.col("time_s").alias("gpu_time_s")]
    )

    speedup = cpu_times.join(gpu_times, on=["library", "preset"]).with_columns(
        speedup=pl.col("time_s") / pl.col("gpu_time_s")
    )
    from IPython.display import display

    display(speedup)

# %% [markdown]
# <a id="7-prediction-speed"></a>
#
# ## 7. 预测速度
#
# 推理延迟在两种生产场景下尤为重要：walk-forward 回测（跨多折需要数百万次 predict 调用）和实盘交易（再平衡时每根 bar 的延迟）。我们分别报告 CPU 和 GPU 在留出测试集上的实际 `predict()` 耗时，以及等价的每秒行处理量。

# %%
# 预测耗时透视表：程序库 × 预设，仅 CPU
predict_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="predict_test_s")
    .sort("preset")
)
predict_cpu

# %%
# 预测吞吐量以行/秒计量，可用于跨预设比较。
throughput_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="predict_rows_per_s")
    .sort("preset")
)
throughput_cpu

# %%
if not HAS_GPU:
    report_no_gpu("CPU against GPU prediction speed")
else:
    # 提供 GPU 构建版本的程序库之预测加速比。
    cpu_pred = results_df.filter(
        (pl.col("device") == "cpu") & pl.col("library").is_in(GPU_LIBRARIES)
    ).select(["library", "preset", pl.col("predict_test_s").alias("cpu_predict_s")])
    gpu_pred = results_df.filter(pl.col("device") == "cuda").select(
        ["library", "preset", pl.col("predict_test_s").alias("gpu_predict_s")]
    )
    predict_speedup = cpu_pred.join(gpu_pred, on=["library", "preset"]).with_columns(
        speedup=pl.col("cpu_predict_s") / pl.col("gpu_predict_s")
    )
    from IPython.display import display

    display(predict_speedup)

# %% [markdown]
# **解读**：预测速度取决于树的数量、深度和程序库的推理实现。CatBoost 使用*对称（oblivious）树*，将每个预测转为位级路径查找，使推理过程具有确定性，并且在树数量适中时通常最快。XGBoost 和 LightGBM 遍历非对称树，CPU 推理成本相近。对于典型案例研究的行数，批量推理时 GPU `predict()` 通常不值得支付启动开销；上方的加速幅度小于 §6 中的训练加速，小批量时甚至可能低于 1×。

# %% [markdown]
# <a id="8-memory-results"></a>
#
# ## 8. 内存使用结果
#
# RSS 差值（`fit` 前后驻留内存的变化）只是训练内存的粗略下限：原生 C/CUDA 分配，以及分配器已预留的内存或测量期间由 `gc` 回收的内存，都不会显示出来。在当前数据集规模下，差值主要受分配器和 gc 时机影响，而非稳态模型大小：大多数单元格结果为零，少数非零值也无法稳定地对预设或程序库进行排序。应将本面板解读为“在此设置下训练所需内存约为几百 MB”，而非内存排名；如需估算硬件需求，应使用专门的分析器或 RSS 峰值。

# %%
mem_cpu = (
    results_df.filter(pl.col("device") == "cpu")
    .pivot(on="library", index="preset", values="mem_mb")
    .sort("preset")
)
mem_cpu

# %% [markdown]
# <a id="9-visualization"></a>
#
# ## 9. 可视化
#
# 三面板基准汇总：展示所有配置的准确率、速度和内存使用量。

# %%
cpu_df = results_df.filter(pl.col("device") == "cpu").to_pandas()
lib_order = CPU_LIBRARIES
preset_order = PRESET_NAMES
colors = LIB_COLORS

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 面板 (a)：测试集 IC
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[0].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["test_ic"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[0].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[0].set_xticklabels(preset_order)
axes[0].set_xlabel("Preset")
axes[0].set_ylabel("Test IC (Spearman)")
axes[0].set_title("Test IC by preset")

# 训练时间，采用对数刻度。
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[1].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["time_s"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[1].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[1].set_xticklabels(preset_order)
axes[1].set_xlabel("Preset")
axes[1].set_ylabel("Training Time (s, log scale)")
axes[1].set_yscale("log")
axes[1].set_title("Training time by preset")

# 面板 (c)：内存
for lib in lib_order:
    subset = cpu_df[cpu_df["library"] == lib]
    if subset.empty:
        continue
    x = [preset_order.index(p) for p in subset["preset"]]
    axes[2].bar(
        [xi + lib_order.index(lib) * 0.2 for xi in x],
        subset["mem_mb"],
        width=0.18,
        label=lib,
        color=colors[lib],
    )
axes[2].set_xticks([i + 0.3 for i in range(len(preset_order))])
axes[2].set_xticklabels(preset_order)
axes[2].set_xlabel("Preset")
axes[2].set_ylabel("Memory Delta (MB, RSS)")
axes[2].set_title("Resident memory added by preset")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle("Accuracy, training time and memory by library and preset", fontsize=12)
show_with_alt(
    fig,
    "Three panels of grouped bars sharing a preset axis, one bar per library. Left: "
    "test rank IC, with the bars measured from zero. Middle: training time in seconds "
    "on a log scale. Right: the resident memory each fit added, in megabytes.",
)

# %%
if not HAS_GPU:
    report_no_gpu("CPU against GPU timing")
else:
    gpu_df = results_df.filter(pl.col("device") == "cuda").to_pandas()
    cpu_gpu_libs = GPU_LIBRARIES
    gpu_colors = LIB_COLORS  # 每个程序库的颜色与 CPU 图表保持一致

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 比较 CPU 与 GPU 的训练时间。
    for lib in cpu_gpu_libs:
        cpu_sub = cpu_df[(cpu_df["library"] == lib)]
        gpu_sub = gpu_df[(gpu_df["library"] == lib)]
        if cpu_sub.empty and gpu_sub.empty:
            continue
        offset = cpu_gpu_libs.index(lib) * 0.25
        if not cpu_sub.empty:
            x = [preset_order.index(p) for p in cpu_sub["preset"]]
            axes[0].bar(
                [xi + offset for xi in x],
                cpu_sub["time_s"].values,
                width=0.12,
                color=gpu_colors[lib],
                alpha=0.4,
                label=f"{lib} CPU",
            )
        if not gpu_sub.empty:
            x = [preset_order.index(p) for p in gpu_sub["preset"]]
            axes[0].bar(
                [xi + offset + 0.12 for xi in x],
                gpu_sub["time_s"].values,
                width=0.12,
                color=gpu_colors[lib],
                label=f"{lib} GPU",
            )
    axes[0].set_xticks([i + 0.25 for i in range(len(preset_order))])
    axes[0].set_xticklabels(preset_order)
    axes[0].set_xlabel("Preset")
    axes[0].set_ylabel("Training Time (s, log scale)")
    axes[0].set_yscale("log")
    axes[0].set_title("Training time, CPU faded against GPU solid")
    axes[0].legend(fontsize=7, ncol=2)

    # 面板 (b)：GPU 加速比
    speedup_pd = speedup.to_pandas()
    for lib in cpu_gpu_libs:
        sub = speedup_pd[speedup_pd["library"] == lib]
        if sub.empty:
            continue
        x = [preset_order.index(p) for p in sub["preset"]]
        axes[1].bar(
            [xi + cpu_gpu_libs.index(lib) * 0.25 for xi in x],
            sub["speedup"],
            width=0.22,
            label=lib,
            color=gpu_colors[lib],
        )
    axes[1].set_xticks([i + 0.25 for i in range(len(preset_order))])
    axes[1].set_xticklabels(preset_order)
    axes[1].set_xlabel("Preset")
    axes[1].set_ylabel("Speedup (CPU time / GPU time)")
    axes[1].axhline(y=1, color="gray", linestyle="--", linewidth=0.5)
    axes[1].set_title("CPU time divided by GPU time")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"Training time and GPU speedup by preset ({gpu_caps.get('gpu_name', 'GPU')})",
        fontsize=12,
    )
    show_with_alt(
        fig,
        "Two panels sharing a preset axis. Left: training time per library, the CPU bar "
        "faded and the GPU bar solid beside it. Right: the ratio of the two, against a "
        "dashed line at one where neither device is faster.",
    )

# %% [markdown]
# <a id="10-gpu-speedup-at-scale"></a>
#
# ## 10. 大规模数据下的 GPU 加速
#
# 上方 ETF 基准规模较小（训练数据为 22.7 万行），GPU 启动开销会与内核运行时间相互抵消。我们在美国股票面板（约 500 万训练行）上重新运行中等预设，以展示数据规模如何改变结果。LightGBM 的 CUDA 后端只进行双精度计算；其 `gpu_use_dp` 开关 “can be used only in OpenCL implementation
# (`device_type='gpu'`), in CUDA implementation only double precision is currently
# supported”（LightGBM 文档）。消费级 GPU 的 FP64 吞吐量远低于 FP32，因此 LightGBM 的 CUDA 路径能够运行，但相较 XGBoost 或 CatBoost，从 GPU 获得的收益要小得多。
#
# > **请在 `ml4t-gpu` Docker 镜像中运行本 notebook。** 只有该镜像（以及 `rapids`）提供使用 `-DUSE_CUDA=1` 从源码编译的 LightGBM；本地 `uv` 虚拟环境安装的是 PyPI wheel，仅支持 CPU/OpenCL，未构建 CUDA 版本。在 `uv` 环境下，`detect_gpu_capabilities()` 会报告 `lightgbm_cuda=False`，`device=='cuda'` 循环会跳过 LightGBM，其 GPU 行也会因此悄然缺失。如果上方的 GPU 检测面板未列出 xgboost、lightgbm、catboost 三者，说明当前**不在支持 CUDA 的 LightGBM 镜像中**，GPU 数值就是错误的，请勿记录。

# %%
scale_data_ready = False
if HAS_GPU:
    from utils.modeling import load_modeling_dataset

    try:
        scale_mds = load_modeling_dataset("us_equities_panel", "fwd_ret_1d", max_symbols=0)
    except (FileNotFoundError, ValueError) as exc:
        display(
            Markdown(
                "**Scale benchmark skipped**: it re-runs the medium preset on the "
                "`us_equities_panel` case study, whose artifacts this environment cannot "
                f"use. `{type(exc).__name__}: {str(exc).splitlines()[0][:200]}`. The ETF "
                "benchmark above is unaffected."
            )
        )
    else:
        scale_data_ready = True
        scale_split = scale_mds.splits[0]
        scale_df = scale_mds.dataset.to_pandas()
        scale_date = scale_mds.date_col

        scale_train = (scale_df[scale_date] >= scale_split["train_start"]) & (
            scale_df[scale_date] <= scale_split["train_end"]
        )
        X_scale = scale_df.loc[scale_train, scale_mds.feature_names].values
        y_scale = scale_df.loc[scale_train, scale_mds.label_col].values
        valid_scale = np.isfinite(y_scale)
        X_scale, y_scale = X_scale[valid_scale], y_scale[valid_scale]

        print(f"Scale benchmark: {X_scale.shape[0]:,} rows and {X_scale.shape[1]} features")

# %%
if not HAS_GPU:
    report_no_gpu("GPU speedup at scale")
elif not scale_data_ready:
    display(
        Markdown(
            "**No timings**: the scale dataset did not load, so there is nothing here to "
            "benchmark. The cell above says why."
        )
    )
else:
    scale_results = []
    scale_config = load_gbm_config("medium")
    scale_libs = ["xgboost", "lightgbm", "catboost"]

    for lib in scale_libs:
        for device in ["cpu", "cuda"]:
            if device == "cuda" and lib not in GPU_LIBRARIES:
                continue
            model = create_model(lib, scale_config, device=device)
            if lib in ("xgboost", "lightgbm"):
                model.set_params(n_jobs=N_JOBS)
            elif lib == "catboost":
                model.set_params(thread_count=N_JOBS)
            gc.collect()
            t0 = time.perf_counter()
            model.fit(X_scale, y_scale)
            elapsed = time.perf_counter() - t0
            scale_results.append({"library": lib, "device": device, "time_s": round(elapsed, 2)})
            print(f"  {lib:10s} {device:4s}: {elapsed:7.2f}s")
            del model
            gc.collect()

    scale_df_results = pl.DataFrame(scale_results)
    scale_cpu = scale_df_results.filter(pl.col("device") == "cpu").select(
        ["library", pl.col("time_s").alias("cpu_s")]
    )
    scale_gpu = scale_df_results.filter(pl.col("device") == "cuda").select(
        ["library", pl.col("time_s").alias("gpu_s")]
    )
    scale_speedup = scale_cpu.join(scale_gpu, on="library").with_columns(
        speedup=(pl.col("cpu_s") / pl.col("gpu_s"))
    )
    scale_speedup

# %% [markdown]
# **解读**：上表只反映本次在这台机器上的运行结果，不能外推。可推广的是三种程序库表现不同的原因：差异源于架构，而非偶然因素。LightGBM 的 CUDA 后端只进行双精度计算；消费级 GPU 的 FP64 吞吐量远低于 FP32，因此 LightGBM 从设备中获得的收益最小，尽管它在 CPU 上通常三者中最快。应将加速比解读为这种模式的示范，而非可引用的固定数值，因为结果会随负载、线程数和硬件变化。本 notebook 前面的较小 ETF 面板从另一个角度体现了这一点：GPU 启动开销会与内核时间竞争，排序也就更不稳定。
#
# 大规模基准中的每个 CPU 结果都使用 `N_JOBS` 指定的线程数，与上方 ETF 基准相同。因此比较的是数据集中所列行数下的单线程工作量，而非高核心数机器上的线程超额订阅。

# %% [markdown]
# <a id="11-monotonic-constraints-and-shap-dependence"></a>
#
# ## 11. 单调约束与 SHAP 依赖关系
#
# 单调约束要求模型遵循指定方向：受约束特征的影响方向不得反转。我们比较同一特征在施加和未施加负向单调约束时的 SHAP 依赖图，展示约束如何在保留整体关系的同时，消除局部的虚假反转。

# %%
import lightgbm as lgb
import shap

# 训练无约束模型
lgb_free = lgb.LGBMRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    verbose=-1,
    random_state=42,
    n_jobs=N_JOBS,
)
lgb_free.fit(X_train, y_train)

# 选择重要性最高的特征用于约束演示
importance = np.array(lgb_free.feature_importances_, dtype=float)
constraint_idx = int(np.argmax(importance))
constraint_feature = FEATURE_COLS[constraint_idx]

# 受约束模型：对排名第一的特征施加负向单调约束
mc = [0] * len(FEATURE_COLS)
mc[constraint_idx] = -1
lgb_constrained = lgb.LGBMRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    monotone_constraints=mc,
    verbose=-1,
    n_jobs=N_JOBS,
    random_state=42,
)
lgb_constrained.fit(X_train, y_train)

ic_free = cross_sectional_ic_mean(y_test, lgb_free.predict(X_test), dates_test, symbols_test)
ic_con = cross_sectional_ic_mean(y_test, lgb_constrained.predict(X_test), dates_test, symbols_test)
print(f"Feature: {constraint_feature}")
print(f"  Unconstrained IC: {ic_free:.4f}")
print(f"  Constrained IC:   {ic_con:.4f}  (monotone=-1)")

# %% [markdown]
# <a id="shap-dependence-constrained-vs-unconstrained"></a>
#
# ### SHAP 依赖关系：有约束与无约束

# %%
X_sample = X_test[:200]

shap_free = shap.TreeExplainer(lgb_free).shap_values(X_sample)
shap_con = shap.TreeExplainer(lgb_constrained).shap_values(X_sample)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axes[0].scatter(
    X_sample[:, constraint_idx],
    shap_free[:, constraint_idx],
    alpha=0.5,
    s=10,
    color=COLOR_CYCLER[0],
)
axes[0].set_xlabel(constraint_feature)
axes[0].set_ylabel("SHAP value (impact on prediction)")
axes[0].set_title("Unconstrained model")

axes[1].scatter(
    X_sample[:, constraint_idx],
    shap_con[:, constraint_idx],
    alpha=0.5,
    s=10,
    color=COLOR_CYCLER[2],
)
axes[1].set_xlabel(constraint_feature)
axes[1].set_title("Monotone -1 constraint")

fig.suptitle(f"SHAP value against {constraint_feature}, with and without the constraint")
show_with_alt(
    fig,
    f"Two scatter panels on one vertical scale, SHAP value against {constraint_feature}. "
    "Left, the unconstrained model: points spread over the full height of the axis. "
    "Right, the model fitted with a negative monotone constraint on that feature: the "
    "points sit in a narrow band near the top.",
)

# %% tags=["results"]
_free_span = float(shap_free[:, constraint_idx].max() - shap_free[:, constraint_idx].min())
_con_span = float(shap_con[:, constraint_idx].max() - shap_con[:, constraint_idx].min())
display(
    Markdown(
        f"- Range of this feature's SHAP values: unconstrained {_free_span:.4f}, "
        f"constrained {_con_span:.4f}.\n"
        f"- Test IC: unconstrained {ic_free:.4f}, constrained {ic_con:.4f}."
    )
)

# %% [markdown]
# **解读要点。** 两个面板使用同一纵轴，这正是比较基础。有约束模型并未将特征贡献弯成向下曲线，而是将其压平，以较简单的方式满足非递增约束。若某特征与结果的实证关系包含噪声，加入单调先验并不会迫使模型找到单调信号；模型可以停止利用该特征的变化，上方打印的范围展示了这种程度。
#
# 两个测试 IC 数值接近，但在没有区间估计的单折上，这不足以证明约束有效或无效。方向先验在正确时值得施加，但本 notebook 无法判断它是否正确；这需要在多个折上评估有约束和无约束模型。

# %% [markdown]
# <a id="12-learning-to-rank-worked-example-lambdamart"></a>
#
# ## 12. Learning-to-Rank 实例（LambdaMART）
#
# 章节正文讨论了用于横截面选股的排序目标。我们按日期构建 query 分组，并根据前瞻收益生成相关性标签，以此实现精简的 LambdaMART 工作流。

# %%
rank_cols = [date_col, primary_entity_col, *FEATURE_COLS, mds.label_col]
rank_train_df = df.loc[train_mask, rank_cols].copy().sort_values(date_col)
rank_test_df = df.loc[test_mask, rank_cols].copy().sort_values(date_col)
rank_dates_test = rank_test_df[date_col].values
rank_symbols_test = rank_test_df[primary_entity_col].values

train_finite = np.isfinite(rank_train_df[mds.label_col])
test_finite = np.isfinite(rank_test_df[mds.label_col])
rank_train_df = rank_train_df.loc[train_finite].copy()
rank_test_df = rank_test_df.loc[test_finite].copy()

# %%
train_pct = rank_train_df.groupby(date_col)[mds.label_col].rank(method="first", pct=True)
test_pct = rank_test_df.groupby(date_col)[mds.label_col].rank(method="first", pct=True)

rank_train_df["relevance"] = np.minimum((train_pct * 5).astype(int), 4)
rank_test_df["relevance"] = np.minimum((test_pct * 5).astype(int), 4)

X_train_rank = rank_train_df[FEATURE_COLS].values
X_test_rank = rank_test_df[FEATURE_COLS].values
y_train_rel = rank_train_df["relevance"].values
y_test_rel = rank_test_df["relevance"].values
y_train_raw = rank_train_df[mds.label_col].values
y_test_raw = rank_test_df[mds.label_col].values

train_groups = rank_train_df.groupby(date_col).size().to_numpy()
test_groups = rank_test_df.groupby(date_col).size().to_numpy()

print(f"LTR train rows: {len(X_train_rank):,}, groups: {len(train_groups):,}")
print(f"LTR test rows:  {len(X_test_rank):,}, groups: {len(test_groups):,}")

# %%
rank_train_set = lgb.Dataset(X_train_rank, label=y_train_rel, group=train_groups)
rank_valid_set = lgb.Dataset(
    X_test_rank, label=y_test_rel, group=test_groups, reference=rank_train_set
)

lambdarank_params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "label_gain": [0, 1, 3, 7, 15],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "verbose": -1,
    "seed": 42,
    "num_threads": N_JOBS,
}

lambdarank_model = lgb.train(
    lambdarank_params,
    rank_train_set,
    num_boost_round=200,
    valid_sets=[rank_valid_set],
)
lambdarank_scores = lambdarank_model.predict(X_test_rank)

# 用于比较排序质量的回归基线
regression_model = lgb.train(
    {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "verbose": -1,
        "seed": 42,
        "num_threads": N_JOBS,
    },
    lgb.Dataset(X_train_rank, label=y_train_raw),
    num_boost_round=200,
)
regression_scores = regression_model.predict(X_test_rank)


# %% [markdown]
# <a id="mean-group-ndcg"></a>
#
# ### 分组平均 NDCG
# 计算各 query 组的平均 NDCG@k，用于评估 learning-to-rank 方法。


# %%
def mean_group_ndcg(
    y_true_rel: np.ndarray, y_score: np.ndarray, groups: np.ndarray, k: int = 10
) -> float:
    offsets = np.cumsum(np.r_[0, groups])
    ndcg_values = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=False):
        if (end - start) < 2:
            continue
        k_eff = min(k, end - start)
        true_group = y_true_rel[start:end].reshape(1, -1)
        score_group = y_score[start:end].reshape(1, -1)
        ndcg_values.append(ndcg_score(true_group, score_group, k=k_eff))
    return float(np.mean(ndcg_values)) if ndcg_values else np.nan


# %%
ltr_summary = pl.DataFrame(
    {
        "model": ["LambdaMART", "GBDT Regression Baseline"],
        "mean_ndcg_at_10": [
            round(mean_group_ndcg(y_test_rel, lambdarank_scores, test_groups), 4),
            round(mean_group_ndcg(y_test_rel, regression_scores, test_groups), 4),
        ],
        "test_ic_vs_raw_return": [
            round(
                cross_sectional_ic_mean(
                    y_test_raw, lambdarank_scores, rank_dates_test, rank_symbols_test
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(
                    y_test_raw, regression_scores, rank_dates_test, rank_symbols_test
                ),
                4,
            ),
        ],
    }
)
ltr_summary

# %% [markdown]
# **解读**：上表使用两项指标评估各个模型。需要注意，NDCG 列能够说明什么、不能说明什么：LambdaMART 通过排序代理目标训练，并用排序指标评分，因此它在该项上占优只表明设定按预期工作，而非发现了新的规律。IC 列更值得关注，因为排序目标并不要求得分与收益幅度相关；在单折上，两项指标可能只是偶然一致或不一致。
#
# 选择其中哪项指标，不能只由某一个数值决定。排序适用于再平衡时的 top-k 选择；若信号幅度用于确定仓位大小，则回归更适合。无论采用哪种方式，比较都需要多个折才有意义。

# %% [markdown]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点总结
#
# 1. **这一单折基准不能用于给程序库的准确率排名。** ETF 折上各程序库和预设的测试 IC 均为负值，具体范围见上表。该基准用于回答工程问题——耗时、内存、设备行为；要比较准确率高低，需使用调优后的超参数进行多折 CV，见 `04_optuna_tuning`。
#
# 2. **GPU 能带来多少收益取决于程序库，其原因来自架构。** LightGBM 的 CUDA 后端仅支持双精度，而消费级 GPU 的 FP64 吞吐量只有 FP32 的一小部分；因此它从 GPU 获益最少，但在 CPU 上通常最快。表中的加速比仅适用于本次运行和当前机器，可迁移的是差异背后的原因。LightGBM CUDA 路径必须使用 `ml4t-gpu` 镜像，因为本地虚拟环境中的 PyPI wheel 未构建 CUDA 版本。
#
# 3. **CPU 和 GPU 对应相关但不同的估计器。** 不同精度的直方图分箱会改变切分点，这些差异会沿集成模型累积，最终形成大于舍入误差的 IC 差异。不能把 GPU 重跑视为 CPU 结果的复现。
#
# 4. **内存面板只给出下限，且多数读数为零。** RSS 差值主要受内存分配器和垃圾回收时机影响，并且无法观测原生或设备内存分配，因此既不能给程序库排名，也不能据此配置硬件。相关测量应使用分析器或 RSS 峰值；该面板用于展示这种低成本探测能捕捉及无法捕捉的内容。
#
# 5. **单调约束可能通过压平特征的贡献来满足。** 对重要性最高的特征，受约束模型的 SHAP 值收缩到较窄范围内，而非弯曲成向下的曲线；两个测试 IC 也较为接近。若方向先验正确，它能发挥正则化作用；若先验错误，则会在无提示的情况下舍弃该特征。单折无法判断哪种情况成立。
#
# 6. **排序目标和回归目标回答不同问题。** 具体得分见上表。LambdaMART 在 NDCG 上的优势符合预设，因为它以排序代理目标训练，也以排序指标评分；至于其得分是否与收益幅度相关，目标函数并未对此提出要求。再平衡时选择 top-k 应采用排序方法；根据幅度确定仓位时则应使用回归方法。
#
# **下一步**：贝叶斯超参数优化见 `04_optuna_tuning`；SHAP 基础见 `08_shap_analysis`；校准不确定性区间见 `11_conformal_gbm`。
