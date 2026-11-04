# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="chapter-5-sig-wgan---signature-based-wasserstein-gans"></a>
#
# # 第 5 章：Sig-WGAN：基于路径签名的 Wasserstein GAN
#
# **第 5 章：合成数据生成**
# **章节对应**：第 5.5 节（金融时间序列生成对抗网络）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **需要 Docker**：本 Notebook 使用 `signatory` 和 `esig`。这两个软件包仅支持 x86，
# > 默认环境未安装。请运行：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
# > ```
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 Notebook 实现**无条件 Sig-Wasserstein GAN**，即 Sig-CWGAN（Ni et al.,
# Mathematical Finance 2024）的核心方法。该方法以**路径签名**作为
# 比较时间序列分布的严格距离度量。这里构建并训练无条件版本；条件分布扩展
# P(future | past) 只作概念说明，不在本 Notebook 中实现。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 使用 `signatory` 将金融时间序列转换为路径签名；
# - 实现匹配期望签名的无条件 Sig-Wasserstein GAN；
# - 用期望签名（Sig-W1）取代训练得到的判别器，作为训练目标；
# - 理解条件 Sig-CWGAN 如何通过蒙特卡洛期望签名目标扩展上述方法。该机制是论文的
#   关键，但本 Notebook 只解释原理，不实现条件生成路径；
# - 使用基于签名的指标与 TSTR 评估生成数据的保真度。
#
# <a id="cross-references"></a>
#
# ## 前后关联
#
# - **上游**：ETF Universe 数据加载器（`data`）
# - **下游**：用于情景分析的条件生成
# - **书籍**：第 5.5 节讨论基于签名的方法
#
# ---
#
# <a id="the-evolution-from-timegan"></a>
#
# ## 从 TimeGAN 到 Sig-CWGAN
#
# TimeGAN（2019）引入嵌入空间与逐步监督，但其判别器仍通过二元分类器区分真实数据与
# 合成数据，无法为生成器训练提供平滑的梯度曲面。
#
# Sig-CWGAN（2020→2024）包含两项改进：
#
# 1. **签名距离**：不再训练判别器，而是使用**期望签名**刻画
#    时间序列分布。路径签名是一组通用特征，可以唯一确定路径空间上的概率测度。
#
# 2. **条件 W1 指标**：论文的完整方法学习条件分布
#    P(future | past)，而不是无条件分布。对金融研究而言，“已知昨日状态，
#    明日可能如何演化”更具实际价值。本 Notebook 实现无条件 Sig-W1 的核心方法；条件指标
#    只作说明，留待扩展。
#
# <a id="what-are-path-signatures"></a>
#
# ## 什么是路径签名？
#
# 路径签名是由迭代积分构成的无限级数。在忽略重新参数化差异后，它能够完整刻画一条路径：
#
# ```
# Sig(X)_t = (1, ∫dX_s, ∫∫dX_s⊗dX_u, ∫∫∫dX_s⊗dX_u⊗dX_v, ...)
# ```
#
# **关键性质**：
# - **唯一性**：在温和条件下，期望签名 E[Sig(X)] 唯一确定随机过程 X 的分布；
# - **普适性**：任意路径连续泛函均可由签名的线性泛函逼近；
# - **可计算性**：截断路径签名可以实际计算。
#
# <a id="architecture-overview"></a>
#
# ## 架构概览
#
# Sig-CWGAN 包含三个主要组件：
# 1. **路径增广**：将原始收益率转换为适合计算签名的路径；
# 2. **签名计算**：计算截断路径签名；
# 3. **AR-FNN 生成器**：以历史信息为条件的自回归前馈网络。
#
# 完整架构见 `figures/figure_5_10_sigcwgan_architecture.png`。
#
# **关键点**：损失函数比较的是**期望签名**，不是单个样本的签名。对每段历史，使用不同
# 噪声生成 m 条未来路径，计算各自签名并取平均，再与目标比较。这是 Sig-CWGAN 的核心算法。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - **论文**：Ni, H., Szpruch, L., Wiese, M., Liao, S., & Xiao, B. (2024).
#   "Sig-Wasserstein GANs for Conditional Time Series Generation."
#   Mathematical Finance, 34(4), 1179-1227.
#   https://onlinelibrary.wiley.com/doi/full/10.1111/mafi.12423
# - **ArXiv（2020）**：https://arxiv.org/abs/2006.05421
# - **代码**：https://github.com/SigCGANs/Conditional-Sig-Wasserstein-GANs
#
# ---
#
# <a id="paper-exact-data-source"></a>
#
# ## 与论文一致的数据源
#
# **本 Notebook 使用与论文完全相同的数据**：
# - **数据源**：S&P 500 指数日收盘价；
# - **收益率**：对数收益率，即 `log(close_t) - log(close_{t-1})`；
# - **区间**：2005-01-01 至 2020-06-01，与论文一致；
# - **单资产**：论文只使用 `.SPX`，不使用多资产组合。
#
# 原论文使用现已停止服务的 Oxford MAN Realized Library。该数据库提供相同的 S&P 500
# 指数价格，本仓库通过 `load_sp500_index()` 加载。
#
# <a id="warning-signature-dimension-scaling"></a>
#
# ## 注意：签名维度增长
#
# 签名维度按 O(d^depth) 增长，其中 d 是增广后的特征数。
#
# | 资产数 | 增广后 | 四阶签名维度 | 可行性 |
# |-------:|----------------:|-----------------------:|:-------|
# | 1      | 5 个特征        | 780                    | [OK] 快速 |
# | 2      | 7 个特征        | 2,800                  | [OK] 可行 |
# | 5      | 13 个特征       | 30,940                 | 警告：较慢 |
# | 10     | 23 个特征       | 303,600                | [FAIL] OOM |
#
# **本 Notebook 使用 1 个资产（S&P 500），与论文保持一致。**

# %%
"""基于路径签名的条件 Wasserstein 时间序列生成对抗网络（Sig-CWGAN）。"""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim

# %% [markdown]
# <a id="sig-cwgan-architecture"></a>
#
# ## Sig-CWGAN 架构
#
# 该架构以路径签名作为解析形式的判别器，用数学定义明确的距离度量取代训练得到的神经网络。
# %%
from IPython.display import Image, display
from plotly.subplots import make_subplots
from scipy import stats
from tqdm import tqdm

from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "sigcwgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "sigcwgan_architecture.jpeg", width=800))

# 模型持久化检查点路径
CHECKPOINT_PATH = get_output_dir(5, "sigcwgan") / "checkpoints" / "sigcwgan_model.pt"

# %% tags=["parameters"]
N_LAGS = 16  # 路径长度（论文取 16）
SIG_DEPTH = 4  # 签名截断阶数（论文取 4）
LSTM_HIDDEN_DIM = 50  # LSTM 隐藏维度
LSTM_N_LAYERS = 2  # LSTM 层数
TOTAL_STEPS = 2500  # 梯度更新步数（论文取 2500）
BATCH_SIZE = 2000  # 批次大小（论文取 2000）
MC_SAMPLES_TRAIN = 16  # 训练时的蒙特卡洛样本数
MC_SAMPLES_EVAL = 500  # 评估时的蒙特卡洛样本数
RETRAIN = False  # 设为 True 可忽略本地模型检查点
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# 训练需要支持 autograd 求导的路径签名。`signatory` 提供 GPU 加速的可微签名；安装命令为
# `pip install --no-build-isolation signatory`，并且必须先安装 torch。

# %%
import signatory


# %%
def compute_signature_gpu(paths: torch.Tensor, depth: int) -> torch.Tensor:
    """在 GPU 上计算可微路径签名。"""
    return signatory.signature(paths, depth)


# %%
def compute_signature_np(path: np.ndarray, depth: int) -> np.ndarray:
    """计算单条 NumPy 路径的签名。"""
    path_tensor = torch.tensor(path, dtype=torch.float32).unsqueeze(0)
    sig = signatory.signature(path_tensor, depth)
    return sig.squeeze(0).numpy()


# %% [markdown]
# <a id="configuration-ni-et-al-mathematical-finance-2024"></a>
#
# ### 配置（Ni et al., Mathematical Finance 2024）
#
# 以下设置严格沿用原论文：
# - `configs/STOCKS/SigWGAN.json` 给出完整配置；
# - 以布朗运动噪声为输入的 LSTMGenerator；
# - 路径增广顺序：Scale(2, dim=0) &rarr; AddTime &rarr; LeadLag &rarr;
#   VisiTrans("I")；
# - 按签名阶数做阶乘归一化；
# - batch_size=2000、depth=4、lr=1e-3、n_gradient_steps=2500。
#
# **数据源**：S&P 500 指数日收盘价，与 Oxford MAN 数据源一致。论文使用单资产
# .SPX 的收盘价对数收益率，区间为 2005-01-01 至 2020-06-01。
#
# 签名维度按 $O(d^{\text{depth}})$ 增长，其中 $d$ 为特征数。采用四阶签名和上述增广方法，
# 可复现论文的设定。

# %% [markdown]
# `PAPER_REFERENCE` 保存 Ni et al.（2024）在其样本 S&P 500 对数收益率上报告的数值。本 Notebook 会在输出中
# 将这些数值与本次运行结果并列展示，便于直接比较，而不是在说明文字中预先断言结果。

# %%
PAPER_REFERENCE = {"sig_w1": 2.76, "tstr_ratio": 1.0}

# 进度条会向 stderr 写入内容，而 papermill 会捕获每次刷新，因此默认关闭；
# 训练循环会按相同间隔向 stdout 打印损失。将其设为 True，
# 可在交互式会话中观察长时间运行的进度。
PROGRESS_BARS = False

# 高斯增量的标准差；这些增量累积后形成生成器的布朗运动输入路径，
# 该设置沿用论文实现。
BROWNIAN_NOISE_SCALE = 0.1

CONFIG = {
    # 数据：与论文精确一致，使用 S&P 500 单资产对数收益率
    "data_source": "sp500",  # 使用仓库内置的 S&P 500 指数数据
    "start_date": "2005-01-01",  # 论文使用的开始日期
    "end_date": "2020-06-01",  # 论文使用的结束日期（训练数据截止日期）
    "holdout_start": "2018-01-01",  # 用于 TSTR 评估的留出集起始日期
    # 论文的路径长度为 n_lags=16
    "n_lags": N_LAGS,
    # 签名截断阶数与论文一致，为 4
    "sig_depth": SIG_DEPTH,
    # 生成器架构与论文一致，使用 LSTM
    "lstm_hidden_dim": LSTM_HIDDEN_DIM,
    "lstm_n_layers": LSTM_N_LAYERS,
    "noise_dim": 1,  # 单资产设定下遵循论文约定：noise_dim = input_dim
    # 训练设置与论文一致
    "total_steps": TOTAL_STEPS,
    "batch_size": BATCH_SIZE,
    "learning_rate": 1e-3,  # 论文使用 1e-3，而不是 1e-2
    "lr_scheduler_step": 128,  # 论文使用 StepLR(128, 0.95)
    "lr_scheduler_gamma": 0.95,
    # 路径增广配置见 configs/STOCKS/SigWGAN.json
    "scale_factor": 2.0,
    "scale_dim": 0,
    # 条件生成扩展计算期望签名所用的蒙特卡洛样本数
    "mc_samples_train": MC_SAMPLES_TRAIN,
    "mc_samples_eval": MC_SAMPLES_EVAL,
    # 阶乘归一化是关键步骤，论文使用该方法
    "normalise_sig": True,
}

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %% [markdown]
# <a id="data-integrity-and-tstr-methodology"></a>
#
# ## 数据完整性与 TSTR 方法
#
# **关键要求**：本 Notebook 严格划分训练集与留出集，以便无偏地开展
# TSTR（合成数据训练、真实数据测试）评估。
#
# <a id="normalization-preserving-sign-critical"></a>
#
# ### 归一化：保留收益率符号
#
# **注意**：这里使用均值为 0、标准差为 1 的 z-score 标准化，而不是将数据缩放到
# [0,1] 区间的 MinMax 归一化。
#
# 原因在于路径签名使用累积和。若将收益率映射到 [0,1]，每个坐标都会单调递增，路径只能
# “向上”移动，从而破坏收益率的正负号结构。该结构是金融路径与签名具有实际含义的基础。
#
# ```
# 错误：收益率 ∈ [0,1] → 累积和始终上升 → 不存在“向下”移动
# 正确：收益率 ∈ ℝ（已中心化）→ 累积和可升可降 → 路径更符合实际
# ```

# %% [markdown]
# <a id="1-load-financial-data"></a>
#
# ## 1. 加载金融数据
#
# **与论文一致的数据源**：S&P 500 指数日收盘价。
#
# 论文使用现已停止服务的 Oxford MAN Realized Library，其中包含 S&P 500 指数价格。
# 本仓库使用等价的内置 S&P 500 数据。
#
# **与此前实现的主要差异**：
# - **此前**：ETF 简单收益率（SPY、QQQ）；
# - **当前**：S&P 500 指数对数收益率，单资产且与论文一致。


# %%
def load_sp500_log_returns(
    start_date: str, end_date: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """加载与论文一致的 S&P 500 指数对数收益率。

    论文使用 log(close_t) - log(close_{t-1})，而不是简单收益率
    (close_t - close_{t-1}) / close_{t-1}。两者在收益率较小时近似相等，但对数收益率
    具有时间可加性和对称性等更适合建模的性质。

    参数：
        start_date: 起始日期，格式为 YYYY-MM-DD；
        end_date: 结束日期，格式为 YYYY-MM-DD；None 表示使用全部数据。

    返回：
        (log_returns, timestamps)，其中：
        - log_returns：形状为 (n_days, 1) 的 np.ndarray；
        - timestamps：由 datetime64 时间戳组成的 np.ndarray。
    """
    from data import load_sp500_index

    df = load_sp500_index()

    start_dt = pl.lit(start_date).str.to_date()
    df = df.filter(pl.col("timestamp") >= start_dt)

    if end_date is not None:
        end_dt = pl.lit(end_date).str.to_date()
        df = df.filter(pl.col("timestamp") <= end_dt)

    df = df.sort("timestamp")

    # 计算与论文一致的对数收益率
    # log(close_t) - log(close_{t-1}) = log(close_t / close_{t-1})
    df = df.with_columns(pl.col("close").log().diff().alias("log_return")).drop_nulls()

    timestamps = df.select("timestamp").to_numpy().flatten()
    log_returns = df.select("log_return").to_numpy().astype(np.float32)

    print(f"Loaded {len(log_returns)} days of S&P 500 LOG returns")
    print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    print("Return type: LOG returns (paper-exact)")

    return log_returns, timestamps


all_returns, all_timestamps = load_sp500_log_returns(CONFIG["start_date"], CONFIG.get("end_date"))
n_total_days, n_assets = all_returns.shape
print(f"Data shape: {all_returns.shape} (days, assets)")
print(f"Number of assets: {n_assets} (paper uses 1 = S&P 500 only)")

# 关键：以 `holdout_start` 日期为界切分数据
holdout_dt = np.datetime64(CONFIG["holdout_start"])
train_mask = all_timestamps < holdout_dt

returns_train_raw = all_returns[train_mask]
holdout_returns_raw = all_returns[~train_mask]
train_timestamps = all_timestamps[train_mask]
holdout_timestamps = all_timestamps[~train_mask]
n_days = len(returns_train_raw)

print("\nTSTR Data Split (temporal at holdout_start):")
print(
    f"  Training:  {len(returns_train_raw):,} days ({train_timestamps[0]} to {train_timestamps[-1]})"
)
print(
    f"  Holdout:   {len(holdout_returns_raw):,} days ({holdout_timestamps[0]} to {holdout_timestamps[-1]})"
)
print("\nPaper reference period: 2005-01-01 to 2020-06-01 (~3,800 days)")

# 保留原始对数收益率，刻意不做 z-score 标准化，因为论文使用未经变换的序列，
# 其较小的量级会使签名值保持在论文报告的
# Sig-W1 数值所假定的尺度上。
returns = returns_train_raw
holdout_returns = holdout_returns_raw

# 保存统计量供参考，但不据此做归一化
train_mean = returns_train_raw.mean(axis=0)
train_std = returns_train_raw.std(axis=0)

print("\nUsing RAW log returns (paper-exact, no normalization):")
print(f"  Mean: {train_mean[0]:.6f}")
print(f"  Std: {train_std[0]:.6f}")
print(f"  Range: [{returns.min():.6f}, {returns.max():.6f}]")
print("  NOTE: Paper uses raw log returns to keep signature magnitudes small")

# 输出保留原始尺度
returns_original = returns_train_raw
holdout_returns_original = holdout_returns_raw

# %% [markdown]
# <a id="2-path-augmentation-and-signature-computation"></a>
#
# ## 2. 路径增广与签名计算
#
# 计算签名前，需要先对原始收益率路径做**增广**。
#
# **论文使用的处理流程**（configs/STOCKS/SigWGAN.json）：
# 1. **Scale(2, dim=0)**：将第一个维度乘以 2；
# 2. **AddTime**：在最前面加入 [0,1] 的时间坐标；
# 3. **LeadLag**：用领先-滞后变换表示二次变差；
# 4. **VisiTrans("I")**：I 型可见性变换，增加 2 行和 1 列。
#
# **关键区别**：此前实现使用 cumsum_concat + lag_added，与论文不同。论文中的
# 增广方法专门针对基于签名的损失函数设计。
#
# 采用上述增广方法与四阶签名，方法设置与论文一致。


# %%
def scale_transform(path: np.ndarray, scale: float = 2.0, dim: int = 0) -> np.ndarray:
    """对路径的指定维度做缩放。

    论文配置：{"name": "Scale", "scale": 2, "dim": 0}。

    参数：
        path: 形状为 (seq_len, d) 或 (batch, seq_len, d) 的路径；
        scale: 缩放系数；
        dim: 待缩放的维度，0 表示第一个资产。

    返回：
        形状不变的缩放后路径。
    """
    result = path.copy()
    result[..., dim] = scale * result[..., dim]
    return result


# %%
def add_time_transform(path: np.ndarray) -> np.ndarray:
    """在路径前添加 [0,1] 的时间坐标。

    论文配置：{"name": "AddTime"}。

    该变换在签名中显式表示时间，使其不仅能刻画路径形状，也能刻画变化速率。

    参数：
        path: 形状为 (seq_len, d) 的路径。

    返回：
        形状为 (seq_len, d+1) 的路径，第一个坐标为时间。
    """
    seq_len = path.shape[0]
    time = np.linspace(0, 1, seq_len).reshape(-1, 1).astype(path.dtype)
    return np.concatenate([time, path], axis=-1)


# %% [markdown]
# <a id="lead-lag-transform"></a>
#
# ### 领先-滞后变换
#
# 领先-滞后变换将错位复制后的路径加倍，用离散观测恢复二次变差。离散采样会丢失签名所需的
# 连续路径信息，因此该变换十分重要。


# %%
def lead_lag_transform(path: np.ndarray) -> np.ndarray:
    """应用与论文一致的领先-滞后变换。

    论文配置：{"name": "LeadLag"}。

    该变换恢复离散近似中原本会丢失的二次变差信息，这是签名计算的关键。

    lib/augmentations.py 中的实现：
        x_rep = repeat_interleave(x, repeats=2, dim=1)
        x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)

    参数：
        path: 形状为 (seq_len, d) 的路径。

    返回：
        形状为 (2 * seq_len - 1, 2 * d) 的路径。
    """
    # 论文实现：每个点重复两次，再拼接
    # 错位版本以构造领先-滞后配对
    seq_len, d = path.shape

    # 沿序列维度将每个点重复两次
    x_rep = np.repeat(path, 2, axis=0)  # (2*seq_len, d)

    # 构造领先-滞后序列：[x_rep[:-1], x_rep[1:]]
    x_ll = np.concatenate([x_rep[:-1], x_rep[1:]], axis=1)  # (2*seq_len-1, 2*d)

    return x_ll


# %% [markdown]
# <a id="visibility-transform"></a>
#
# ### 可见性变换
#
# I 型可见性变换添加边界行和可见性标记列，使各阶签名项能够正确处理路径初始化。


# %%
def visibility_transform_I(path: np.ndarray) -> np.ndarray:
    """应用与论文一致的 I 型可见性变换。

    论文配置：{"name": "VisiTrans", "type": "I"}。

    lib/augmentations.py 中的实现：
        - 在开头增加 2 行，依次为全零行和首行副本；
        - 增加 1 列可见性标记：0,0,1,1,1,...,1。

    参数：
        path: 形状为 (seq_len, d) 的路径。

    返回：
        形状为 (seq_len + 2, d + 1) 的路径。
    """
    seq_len, d = path.shape

    # 第 0 行：全零
    # 第 1 行：原路径第 0 行的副本
    # 第 2 行及以后：原路径
    init_zeros = np.zeros((1, d), dtype=path.dtype)
    init_copy = path[:1, :]  # 原路径的首行
    main_path = np.concatenate([init_zeros, init_copy, path], axis=0)  # (seq_len+2, d)

    # 新增列：可见性标记 [0, 0, 1, 1, 1, ..., 1]
    new_col = np.concatenate([np.zeros(2), np.ones(seq_len)]).reshape(-1, 1).astype(path.dtype)

    return np.concatenate([main_path, new_col], axis=1)  # (seq_len+2, d+1)


# %%
def cumulative_sum_transform(path: np.ndarray) -> np.ndarray:
    """
    将收益率转换为累积和路径。

    该辅助函数为兼容旧调用保留，当前路径增广流程不使用它。
    """
    return np.cumsum(path, axis=0)


# %% [markdown]
# <a id="paper-augmentation-pipeline"></a>
#
# ### 论文使用的路径增强流水线
#
# `configs/STOCKS/SigWGAN.json` 中的完整处理流程为：
# Scale(2, dim=0) → AddTime → LeadLag → VisiTrans("I")。
# 复现论文结果时必须保持该顺序。


# %%
def augment_path_paper(path: np.ndarray, config: dict) -> np.ndarray:
    """
    应用与论文完全一致的路径增广流程。

    流程来自 configs/STOCKS/SigWGAN.json：
    1. Scale(2, dim=0)
    2. AddTime
    3. LeadLag
    4. VisiTrans("I")

    参数：
        path: 形状为 (seq_len, d) 的原始收益率或价格路径；
        config: 包含 scale_factor 和 scale_dim 的配置字典。

    返回：
        可用于签名计算的增广路径。
    """
    result = path.copy()

    # 1. Scale(2, dim=0)：将第一个维度缩放 2 倍
    result = scale_transform(
        result, scale=config["scale_factor"], dim=config["scale_dim"]
    )

    # 2. AddTime：添加时间坐标
    result = add_time_transform(result)

    # 3. LeadLag：应用领先-滞后变换
    result = lead_lag_transform(result)

    # 4. VisiTrans("I")：应用 I 型可见性变换
    result = visibility_transform_I(result)

    return result


# %% [markdown]
# <a id="signature-dimension-helpers"></a>
#
# ### 签名维度辅助函数
#
# 路径与签名维度会随增广数量及签名阶数呈指数增长。以下辅助函数计算精确维度，用于核验。


# %%
def compute_path_dim_paper(input_dim: int) -> int:
    """计算论文所用增广方法处理后的路径维度。

    Scale(2, dim=0): d → d（维度不变）
    AddTime: d → d+1
    LeadLag: d+1 → 2*(d+1)
    VisiTrans("I"): 2*(d+1) → 2*(d+1)+1

    合计：d → 2*(d+1)+1 = 2d+3
    """
    d = input_dim
    d = d + 1  # AddTime
    d = d * 2  # LeadLag
    d = d + 1  # VisiTrans 增加 1 列
    return d


# %%
def compute_sig_dim_paper(input_dim: int, depth: int) -> int:
    """计算论文所用增广方法处理后的签名维度。

    签名维度 = sum_{k=1}^{depth} path_dim^k
    """
    path_dim = compute_path_dim_paper(input_dim)
    return sum(path_dim**k for k in range(1, depth + 1))


# %% [markdown]
# <a id="factorial-normalized-signatures"></a>
#
# ### 路径签名的阶乘归一化
#
# 未做归一化时，第 $k$ 阶签名的量级为 $O(1/k!)$，高阶项几乎不会影响损失函数。论文将
# 每一阶乘以 $k!$，使各阶量级可比。


# %%
def compute_signature_with_factorial_norm(
    path: np.ndarray, depth: int, normalise: bool = True
) -> np.ndarray:
    """
    按论文方法计算签名，并进行阶乘归一化。

    参考 lib/trainers/sig_wgan.py：
        for i in range(depth):
            expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)

    该操作重新缩放各阶签名，使其量级可比：
    - 一阶项乘以 1!；
    - 二阶项乘以 2!；
    - 三阶项乘以 3!；
    - 四阶项乘以 4!。

    如果不做此处理，由于迭代积分结构，高阶项的量级会小得多，导致训练不稳定。

    参数：
        path: 增广后的路径，形状为 (seq_len, d)；
        depth: 签名截断阶数；
        normalise: 是否应用阶乘归一化，论文中设为 True。

    返回：
        签名向量，可能已归一化。
    """
    sig = compute_signature_np(path, depth)

    if normalise:
        # 增广后的路径维度
        dim = path.shape[-1]
        count = 0
        for level in range(depth):
            level_size = dim ** (level + 1)
            # 第 k 阶乘以 k!
            sig[count : count + level_size] *= math.factorial(level + 1)
            count += level_size

    return sig


# %% [markdown]
# <a id="augment-and-compute-signature"></a>
#
# ### 执行路径增广并计算签名
#
# 以下便捷函数组合完整路径增广流程与经过阶乘归一化的签名计算。


# %%
def augment_and_signature_paper(
    path: np.ndarray, depth: int, config: dict, normalise: bool = True
) -> np.ndarray:
    """执行完整的论文流程：增广路径并计算阶乘归一化签名。

    参数：
        path: 形状为 (seq_len, d) 的原始路径；
        depth: 签名截断阶数；
        config: 配置字典；
        normalise: 是否进行阶乘归一化。

    返回：
        签名向量。
    """
    augmented = augment_path_paper(path, config)
    return compute_signature_with_factorial_norm(augmented, depth, normalise=normalise)


# %% [markdown]
# <a id="verify-augmentation-pipeline"></a>
#
# ### 核验路径增强流水线
#
# 检查理论维度与实际签名输出是否一致。

# %%
print("\n=== Paper-Exact Signature Specification ===")
print("Pipeline: Scale(2, dim=0) → AddTime → LeadLag → VisiTrans('I')")
print(f"Input dimension: {n_assets}")
path_dim = compute_path_dim_paper(n_assets)
sig_dim = compute_sig_dim_paper(n_assets, CONFIG["sig_depth"])
print(f"Path dimension after augmentations: {path_dim}")
print(f"Signature dimension (depth={CONFIG['sig_depth']}): {sig_dim}")
print(f"Factorial normalization: {CONFIG['normalise_sig']}")

# 测试签名计算
test_path = returns[: CONFIG["n_lags"]]
test_augmented = augment_path_paper(test_path, CONFIG)
test_sig = compute_signature_with_factorial_norm(
    test_augmented, CONFIG["sig_depth"], normalise=CONFIG["normalise_sig"]
)

print(f"\nTest path shape: {test_path.shape}")
print(f"Augmented path shape: {test_augmented.shape}")
print(f"Signature dimension: {len(test_sig)}")
print(f"Expected signature dimension: {sig_dim}")

# 核验维度是否一致
assert len(test_sig) == sig_dim, f"Signature dim {len(test_sig)} != expected {sig_dim}"
print("[OK] Signature dimensions verified")

# %% [markdown]
# <a id="3-create-training-dataset"></a>
#
# ## 3. 构造训练数据集
#
# **论文方法**：论文训练的是无条件生成模型，即匹配完整路径的分布，而不是以历史信息为条件。
#
# 这里构造长度为 `n_lags` 的滚动窗口，用于计算签名。


# %%
def create_rolling_windows(data: np.ndarray, n_lags: int) -> np.ndarray:
    """构造固定长度的重叠窗口。

    论文以滚动窗口构造训练数据；每个窗口都是一条用于签名计算的完整路径。

    参数：
        data: 形状为 (n_days, n_assets) 的数据；
        n_lags: 窗口长度，论文取 16。

    返回：
        形状为 (n_windows, n_lags, n_assets) 的数组。
    """
    n_windows = len(data) - n_lags + 1
    windows = np.zeros((n_windows, n_lags, data.shape[1]), dtype=data.dtype)

    for i in range(n_windows):
        windows[i] = data[i : i + n_lags]

    return windows


# 构造训练窗口
n_lags = CONFIG["n_lags"]
train_windows = create_rolling_windows(returns, n_lags)
holdout_windows = create_rolling_windows(holdout_returns, n_lags)

print(f"Created {len(train_windows)} training windows of length {n_lags}")
print(f"Training windows shape: {train_windows.shape}")
print(f"Created {len(holdout_windows)} holdout windows for evaluation")
print(f"Holdout windows shape: {holdout_windows.shape}")

# %% [markdown]
# <a id="4-compute-expected-signature-of-real-data"></a>
#
# ## 4. 计算真实数据的期望签名
#
# **论文方法（无条件版本）**：Sig-W1 指标比较期望签名：
#
# ```
# Sig-W1(μ, ν) = ||E[Sig(X)]_μ - E[Sig(X)]_ν||_2
# ```
#
# 预先计算真实训练数据的期望签名。训练时，最小化生成数据与真实数据期望签名之间的距离。
#
# **阶乘归一化**：论文将第 k 阶签名项乘以 k!，使各阶量级
# 可比；未经缩放的高阶项数值较小。


# %%
def compute_signatures_batch_paper(
    paths: np.ndarray, depth: int, config: dict, normalise: bool = True, desc: str = "Computing"
) -> np.ndarray:
    """使用论文处理流程批量计算路径签名。

    参数：
        paths: 形状为 (n_paths, seq_len, n_assets) 的路径；
        depth: 签名截断阶数；
        config: 包含路径增广参数的配置字典；
        normalise: 是否应用阶乘归一化；
        desc: 进度条说明。

    返回：
        形状为 (n_paths, sig_dim) 的数组。
    """
    signatures = []
    for path in tqdm(paths, desc=desc, disable=not PROGRESS_BARS):
        sig = augment_and_signature_paper(path, depth, config, normalise=normalise)
        signatures.append(sig)
    return np.array(signatures)


# 计算真实训练数据的期望签名
print("Computing signatures of real training windows...")
print(f"Using factorial normalization: {CONFIG['normalise_sig']}")

real_signatures = compute_signatures_batch_paper(
    train_windows,
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Real signatures",
)

# 期望签名等于所有训练窗口的均值
expected_sig_real = real_signatures.mean(axis=0)

print(f"\nReal signatures shape: {real_signatures.shape}")
print(f"Expected signature shape: {expected_sig_real.shape}")
print(f"Expected signature norm: {np.linalg.norm(expected_sig_real):.4f}")

# =============================================================================
# 核验签名维度
# =============================================================================
expected_sig_dim = compute_sig_dim_paper(n_assets, CONFIG["sig_depth"])
actual_sig_dim = real_signatures.shape[1]

print("\n=== Signature Dimension Check ===")
print(f"  Input dimension (n_assets): {n_assets}")
print(f"  Path dim after paper augmentations: {compute_path_dim_paper(n_assets)}")
print(f"  Expected signature dim: {expected_sig_dim}")
print(f"  Actual signature dim: {actual_sig_dim}")

if actual_sig_dim != expected_sig_dim:
    print("  WARNING: Dimension mismatch! Check augmentations.")
else:
    print("  [OK] Dimensions match as expected")

# %% [markdown]
# <a id="5-generator-architecture-paper-lstmgenerator"></a>
#
# ## 5. 生成器架构（论文：LSTMGenerator）
#
# **关键区别**：论文使用以**布朗运动噪声**为输入的 **LSTMGenerator**，而不是输入独立
# 高斯噪声的 AR-FNN。
#
# 生成器抽取高斯增量，并乘以 `BROWNIAN_NOISE_SCALE`；再对增量求累积和以形成布朗运动路径，
# 将该路径输入 LSTM，最后通过线性映射得到输出维度。
#
# 布朗运动噪声为 LSTM 提供平滑、连续的输入路径，LSTM 再将其转换为符合实际特征的输出
# 路径。这是该架构的关键。

# %% [markdown]
# <a id="residual-feedforward-network"></a>
#
# ### 残差前馈网络
#
# 该辅助网络根据噪声输入初始化 LSTM 隐藏状态。


# %%
class ResFNN(nn.Module):
    """
    带残差连接和 Tanh 激活函数的前馈网络。

    用于按照论文实现初始化 LSTM 隐藏状态。
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int]):
        super().__init__()

        layers = []
        dims = [input_dim] + hidden_dims

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], output_dim))
        self.net = nn.Sequential(*layers)

        # 输入与输出维度不一致时学习残差投影
        if input_dim != output_dim:
            self.residual = nn.Linear(input_dim, output_dim)
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.residual(x)


# %% [markdown]
# <a id="lstm-generator"></a>
#
# ### LSTM 生成器
#
# 论文中的生成器通过 LSTM 处理布朗运动噪声，即高斯噪声的累积和，从而生成平滑的输出
# 路径。这与每一步使用独立噪声的 AR-FNN 不同。


# %%
class LSTMGenerator(nn.Module):
    """论文 lib/networks/generators.py 中的 LSTM 生成器。

    与 AR-FNN 的主要区别：
    1. 使用布朗运动作为输入噪声，即高斯噪声的累积和；
    2. LSTM 一次处理完整噪声序列；
    3. 通过线性投影映射到输出维度。

    该架构与论文完全一致。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 50,
        n_layers: int = 2,
        init_fixed: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.init_fixed = init_fixed

        # LSTM 处理布朗运动噪声
        self.rnn = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, batch_first=True
        )

        # 线性投影到输出维度；按论文设置不使用偏置项
        self.linear = nn.Linear(hidden_dim, output_dim, bias=False)

        # 可选：init_fixed=False 时，根据噪声用神经网络初始化 h0
        if not init_fixed:
            self.initial_nn = nn.Sequential(
                ResFNN(input_dim, hidden_dim * n_layers, [hidden_dim, hidden_dim]), nn.Tanh()
            )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """按论文约定初始化权重。"""
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, batch_size: int, n_lags: int, device: torch.device) -> torch.Tensor:
        """用 LSTM 处理布朗运动噪声并生成路径。

        参数：
            batch_size: 待生成的路径数量；
            n_lags: 每条路径的长度；
            device: PyTorch 计算设备。

        返回：
            形状为 (batch_size, n_lags, output_dim) 的生成路径。
        """
        # 按论文设置，使用从原点出发的布朗运动噪声，即高斯增量，
        # 并累积成一条路径。
        z = BROWNIAN_NOISE_SCALE * torch.randn(batch_size, n_lags, self.input_dim, device=device)
        z[:, 0, :] = 0  # 首个点固定在原点
        z = z.cumsum(dim=1)  # 累积和 → 布朗运动路径

        # 初始化隐藏状态
        if self.init_fixed:
            h0 = torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device)
        else:
            z0 = torch.randn(batch_size, self.input_dim, device=device)
            h0 = self.initial_nn(z0)
            h0 = h0.view(batch_size, self.n_layers, self.hidden_dim).permute(1, 0, 2).contiguous()

        c0 = torch.zeros_like(h0)

        # 使用 LSTM 处理布朗运动路径
        h1, _ = self.rnn(z, (h0, c0))

        # 投影到输出维度
        x = self.linear(h1)

        assert x.shape[1] == n_lags
        return x


# %% [markdown]
# <a id="initialize-generator"></a>
#
# ### 初始化生成器
#
# 使用论文超参数实例化 LSTM 生成器。

# %%
# 按论文架构初始化生成器
generator = LSTMGenerator(
    input_dim=CONFIG["noise_dim"],
    output_dim=n_assets,
    hidden_dim=CONFIG["lstm_hidden_dim"],
    n_layers=CONFIG["lstm_n_layers"],
    init_fixed=True,  # 论文默认值
).to(device)

print("\n=== LSTM Generator (Paper Architecture) ===")
print(f"Input dim (noise): {CONFIG['noise_dim']}")
print(f"Output dim (assets): {n_assets}")
print(f"Hidden dim: {CONFIG['lstm_hidden_dim']}")
print(f"LSTM layers: {CONFIG['lstm_n_layers']}")
print(f"Total parameters: {sum(p.numel() for p in generator.parameters()):,}")

# %% [markdown]
# <a id="6-sig-w1-loss-paper-implementation"></a>
#
# ## 6. Sig-W1 损失函数（论文实现）
#
# **论文中的损失函数**：Sig-W1 指标是期望签名之差的 L2 范数，而不是 MSE：
#
# ```
# Sig-W1(μ, ν) = ||E[Sig(X)]_μ - E[Sig(X)]_ν||_2
# ```
#
# 训练步骤：
# - 生成一个批次的合成路径；
# - 计算其期望签名，即对批次取均值；
# - 与预先计算的真实数据期望签名比较；
# - 损失等于两者之差的 L2 范数，形式类似 RMSE。
#
# **阶乘归一化**：训练时同样对路径签名应用该变换。


# %%
def scale_transform_gpu(paths: torch.Tensor, scale: float = 2.0, dim: int = 0) -> torch.Tensor:
    """在 GPU 上缩放指定维度；该操作可微。

    论文配置：{"name": "Scale", "scale": 2, "dim": 0}。
    """
    result = paths.clone()
    result[..., dim] = scale * result[..., dim]
    return result


# %%
def add_time_transform_gpu(paths: torch.Tensor) -> torch.Tensor:
    """在 GPU 上添加 [0,1] 时间坐标；该操作可微。

    论文配置：{"name": "AddTime"}。
    """
    batch_size, seq_len, dim = paths.shape
    time = torch.linspace(0, 1, seq_len, device=paths.device, dtype=paths.dtype)
    time = time.view(1, -1, 1).expand(batch_size, -1, 1)
    return torch.cat([time, paths], dim=-1)


# %% [markdown]
# <a id="gpu-lead-lag-and-visibility-transforms"></a>
#
# ### GPU 领先-滞后与可见性变换
#
# 这些结构变换的可微版本用于训练，使梯度能够反向穿过路径签名计算。


# %%
def lead_lag_transform_gpu(paths: torch.Tensor) -> torch.Tensor:
    """在 GPU 上执行可微的领先-滞后变换。

    论文配置：{"name": "LeadLag"}。

    lib/augmentations.py 中的实现：
        x_rep = repeat_interleave(x, repeats=2, dim=1)
        x_ll = cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)
    """
    # 沿序列维度将每个点重复两次
    x_rep = paths.repeat_interleave(2, dim=1)  # (batch, 2*seq_len, dim)

    # 构造 lead-lag：[x_rep[:-1], x_rep[1:]]
    x_ll = torch.cat([x_rep[:, :-1], x_rep[:, 1:]], dim=2)  # (batch, 2*seq_len-1, 2*dim)

    return x_ll


# %%
def visibility_transform_I_gpu(paths: torch.Tensor) -> torch.Tensor:
    """在 GPU 上执行可微的 I 型可见性变换。

    论文配置：{"name": "VisiTrans", "type": "I"}。

    lib/augmentations.py 中的实现：
        - 在开头增加 2 行，依次为全零行和首行副本；
        - 增加 1 列可见性标记：0,0,1,1,1,...,1。
    """
    batch_size, seq_len, dim = paths.shape
    device = paths.device
    dtype = paths.dtype

    # 第 0 行为全零，第 1 行复制原首行，第 2 行及以后为原路径
    init_zeros = torch.zeros(batch_size, 1, dim, device=device, dtype=dtype)
    init_copy = paths[:, :1, :]  # 原路径的首行
    main_path = torch.cat([init_zeros, init_copy, paths], dim=1)  # (batch, seq_len+2, dim)

    # 新增列：可见性标记 [0, 0, 1, 1, 1, ..., 1]
    vis_marker = torch.cat(
        [
            torch.zeros(2, device=device, dtype=dtype),
            torch.ones(seq_len, device=device, dtype=dtype),
        ]
    )
    vis_marker = vis_marker.view(1, -1, 1).expand(batch_size, -1, 1)

    return torch.cat([main_path, vis_marker], dim=2)  # (batch, seq_len+2, dim+1)


# %% [markdown]
# <a id="gpu-augmentation-pipeline-and-expected-signature"></a>
#
# ### GPU 路径增广流程与期望签名
#
# 完整可微流程为：路径增广 → 计算签名 → 取均值 → 归一化。训练时使用该流程计算
# Sig-W1 损失。


# %%
def augment_paths_gpu_paper(paths: torch.Tensor, config: dict) -> torch.Tensor:
    """
    对批量路径应用完整可微增广。

    顺序：
    1. Scale(2, dim=0)
    2. AddTime
    3. LeadLag
    4. VisiTrans("I")
    """
    result = paths

    # 1. Scale(2, dim=0)
    result = scale_transform_gpu(
        result, scale=config["scale_factor"], dim=config["scale_dim"]
    )

    # 2. AddTime
    result = add_time_transform_gpu(result)

    # 3. LeadLag
    result = lead_lag_transform_gpu(result)

    # 4. VisiTrans("I")
    result = visibility_transform_I_gpu(result)

    return result


# %% [markdown]
# <a id="expected-signature-with-factorial-normalization-gpu"></a>
#
# ### 采用阶乘归一化的期望签名（GPU）
#
# 对一个批次的增广路径计算签名均值，并逐阶乘以对应阶乘，使不同阶数的量级一致。


# %%
def compute_expected_signature_gpu(
    paths: torch.Tensor, depth: int, config: dict, normalise: bool = True
) -> torch.Tensor:
    """在 GPU 上计算采用阶乘归一化的可微期望签名。

    论文 lib/trainers/sig_wgan.py 中的实现：
        expected_signature = signatory.signature(x_path_augmented, depth).mean(0)
        if normalise:
            for i in range(depth):
                expected_signature[count:count + dim**(i+1)] *= math.factorial(i+1)

    参数：
        paths: 形状为 (batch, seq_len, dim) 的原始生成路径；
        depth: 签名截断阶数；
        config: 配置字典；
        normalise: 是否应用阶乘归一化。

    返回：
        形状为 (sig_dim,) 的期望签名向量。
    """
    # 对路径做增广
    augmented = augment_paths_gpu_paper(paths, config)

    # 计算签名
    sigs = compute_signature_gpu(augmented, depth)  # (batch, sig_dim)

    # 期望签名等于批次内的均值
    expected_sig = sigs.mean(dim=0)

    # 阶乘归一化
    if normalise:
        dim = augmented.shape[-1]  # 增广后的路径维度
        count = 0
        for level in range(depth):
            level_size = dim ** (level + 1)
            expected_sig[count : count + level_size] = expected_sig[
                count : count + level_size
            ] * math.factorial(level + 1)
            count += level_size

    return expected_sig


# %% [markdown]
# <a id="7-training-loop-paper-unconditional-sig-w1"></a>
#
# ## 7. 训练循环（论文：无条件 Sig-W1）
#
# **论文算法**（lib/trainers/sig_wgan.py）：
#
# ```python
# for step in range(n_gradient_steps):
#     x_fake = G(batch_size, n_lags, device)  # 生成一个批次
#     loss = sig_w1_metric(x_fake)            # 计算 Sig-W1 损失
#     loss.backward()
#     optimizer.step()
#     scheduler.step()
# ```
#
# **Sig-W1 损失函数**：
# ```
# loss = ||E[Sig(fake)] - E[Sig(real)]||_2  （RMSE，而不是 MSE）
# ```
#
# 生成器以无条件方式生成路径，不以历史信息为条件。


# %%
def train_sigwgan_paper(
    generator: nn.Module,
    expected_sig_real: np.ndarray,
    config: dict,
    device: torch.device,
) -> list[float]:
    """使用与论文一致的 Sig-W1 目标函数训练 Sig-WGAN 生成器。

    这是无条件生成：生成器学习生成期望签名与真实数据期望签名一致的路径。

    论文参考：lib/trainers/sig_wgan.py 中的 SigWGANTrainer.fit()。
    """
    # Adam 优化器，采用论文默认设置
    optimizer = optim.Adam(generator.parameters(), lr=config["learning_rate"])

    # 论文使用的 StepLR 学习率调度器：gamma=0.95、step_size=128
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["lr_scheduler_step"],
        gamma=config["lr_scheduler_gamma"],
    )

    # 将期望签名转为目标张量
    target_sig = torch.tensor(expected_sig_real, dtype=torch.float32, device=device)

    # 训练参数
    total_steps = config["total_steps"]
    batch_size = config["batch_size"]
    n_lags = config["n_lags"]
    sig_depth = config["sig_depth"]
    normalise = config["normalise_sig"]

    losses = []
    best_loss = None
    best_state = None

    pbar = tqdm(
        range(total_steps), desc=f"Training ({total_steps} steps)", disable=not PROGRESS_BARS
    )

    for step in pbar:
        optimizer.zero_grad()

    # 生成一批无条件合成路径。
        x_fake = generator(batch_size, n_lags, device)

        # 计算合成路径的期望签名，并做阶乘归一化
        expected_sig_fake = compute_expected_signature_gpu(
            x_fake, sig_depth, config, normalise=normalise
        )

        # Sig-W1 损失：RMSE，即 L2 范数，而不是 MSE
        loss = torch.sqrt(torch.sum((expected_sig_fake - target_sig) ** 2))

        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        # 记录最佳模型
        if best_loss is None or loss_val < best_loss:
            best_loss = loss_val
            best_state = {k: v.cpu().clone() for k, v in generator.state_dict().items()}

        # 每 100 步记录一次，与论文一致
        if (step + 1) % 100 == 0:
            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({"Sig-W1": f"{loss_val:.2e}", "LR": f"{current_lr:.2e}"})
            print(f"  Step {step + 1}: sig-w1 loss: {loss_val:.2e}", flush=True)

    # 加载最佳模型，沿用论文做法
    if best_state is not None:
        generator.load_state_dict(best_state)
        print(f"\nLoaded best model (loss: {best_loss:.2e})")

    return losses


# %% [markdown]
# <a id="run-training"></a>
#
# ### 执行训练
#
# 使用与论文一致的设置执行 Sig-W1 优化循环。

# %%
# 检查模型检查点是否存在且 RETRAIN 是否为 False
SKIP_TRAINING = CHECKPOINT_PATH.exists() and not RETRAIN

if SKIP_TRAINING:
    print("\n" + "=" * 70)
    print("LOADING CHECKPOINT (set RETRAIN=True to force retraining)")
    print("=" * 70)
    print(f"\nCheckpoint path: {CHECKPOINT_PATH}")

    # 加载模型检查点
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    expected_sig_real = checkpoint["expected_sig_real"]
    training_losses = checkpoint.get("training_history", [])

    print("Loaded generator weights from checkpoint")
    print(f"Training history: {len(training_losses)} steps")
    if training_losses:
        print(f"Final loss: {training_losses[-1]:.4f}")
        print(f"Best loss: {min(training_losses):.4f}")
else:
    # 训练生成器
    print("\n" + "=" * 70)
    print("TRAINING SIG-WGAN (PAPER-EXACT IMPLEMENTATION)")
    print("=" * 70)
    print("\nSettings from configs/STOCKS/SigWGAN.json:")
    print(f"  Total gradient steps: {CONFIG['total_steps']} (paper: 2500)")
    print(f"  Batch size: {CONFIG['batch_size']} (paper: 2000)")
    print(f"  Learning rate: {CONFIG['learning_rate']} (paper: 1e-3)")
    print(
        f"  LR scheduler: StepLR(step={CONFIG['lr_scheduler_step']}, gamma={CONFIG['lr_scheduler_gamma']})"
    )
    print(f"  Signature depth: {CONFIG['sig_depth']} (paper: 4)")
    print(f"  Factorial normalization: {CONFIG['normalise_sig']}")
    print(f"  Path length (n_lags): {CONFIG['n_lags']} (paper: 16)")
    print("\nAugmentation pipeline:")
    print("  Scale(2, dim=0) → AddTime → LeadLag → VisiTrans('I')")
    print("\nGenerator: LSTMGenerator with Brownian motion noise")
    print(f"  Device: {device}")

    training_losses = train_sigwgan_paper(generator, expected_sig_real, CONFIG, device)

# %%
# 训练后保存模型检查点；若已加载检查点则跳过
if not SKIP_TRAINING:
    print("\nSaving checkpoint...")
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "expected_sig_real": expected_sig_real,
        "training_history": training_losses,
        "config": CONFIG,
        "train_mean": train_mean.tolist(),
        "train_std": train_std.tolist(),
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")

# %% [markdown]
# <a id="8-training-progress-visualization"></a>
#
# ## 8. 训练过程可视化

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(y=training_losses, mode="lines", name="Sig-W1 Loss", line=dict(color=COLORS["blue"]))
)
fig.update_layout(
    title="Sig-W1 distance by generator update step",
    xaxis_title="Generator Update Step",
    yaxis_title="Sig-W1 Distance (RMSE)",
    template="ml4t",
)
show_plotly_with_alt(
    fig,
    "Sig-W1 distance against generator update step. The curve starts high, drops "
    "very steeply over roughly the first hundred steps, and then runs flat and noisy "
    "at a low level for the rest of training, with no further downward trend.",
)

print(f"\nFinal Sig-W1 loss: {training_losses[-1]:.4f}")
print(f"Best Sig-W1 loss: {min(training_losses):.4f}")
print(f"Paper reference (Ni et al. 2024): {PAPER_REFERENCE['sig_w1']}")
print("\nUsing paper-exact data source: S&P 500 index log returns")

# %% [markdown]
# **解读**：Sig-W1 损失衡量真实路径与生成路径的期望签名之间的 L2 距离。损失曲线下降，说明生成器正逐步学会生成
# 签名统计量与训练数据相符的路径。上方打印的 Sig-W1 绝对值**不能**直接与论文参考值比较，因为指标尺度取决于签名阶数、
# 路径增广方式和输入序列的量级（见后文“核心结论”中的说明）。这里应关注曲线形态：最初约 150 步快速下降，随后在低位
# 保持稳定。

# %% [markdown]
# <a id="9-generate-synthetic-paths"></a>
#
# ## 9. 生成合成路径
#
# LSTM 生成器以无条件方式生成路径，不使用历史条件。每次调用都从布朗运动噪声生成一个新的
# 路径批次。


# %%
def generate_paths(
    generator: nn.Module,
    n_samples: int,
    n_lags: int,
    device: torch.device,
) -> np.ndarray:
    """以无条件方式生成合成路径。

    生成器接收 batch_size、n_lags 和 device，不接收条件输入。

    参数：
        generator: 已训练的 LSTMGenerator；
        n_samples: 待生成的路径数量；
        n_lags: 每条路径的长度；
        device: PyTorch 计算设备。

    返回：
        形状为 (n_samples, n_lags, n_assets) 的数组。
    """
    generator.eval()

    with torch.no_grad():
        paths = generator(n_samples, n_lags, device)

    return paths.cpu().numpy()


# 生成合成路径
n_synthetic = len(train_windows)  # 与训练集规模一致
synthetic_paths = generate_paths(generator, n_synthetic, CONFIG["n_lags"], device)
print(f"Generated {n_synthetic} synthetic paths")
print(f"Synthetic paths shape: {synthetic_paths.shape}")

# 另生成一组路径，用于留出集对照
n_holdout_gen = len(holdout_windows)
synthetic_holdout = generate_paths(generator, n_holdout_gen, CONFIG["n_lags"], device)
print(f"Generated {n_holdout_gen} synthetic paths for holdout comparison")

# %% [markdown]
# <a id="10-evaluation"></a>
#
# ## 10. 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：PCA 与 t-SNE 可视化比较
#
# 将真实路径与合成路径投影到二维空间，判断生成器是否覆盖数据流形中的相同区域。

# %%
fig = plot_fidelity_comparison(
    holdout_windows,
    synthetic_holdout,
    title="Sig-CWGAN: Real vs Synthetic Distribution",
    n_samples=min(500, len(holdout_windows)),
    flatten_method="flatten",  # 展平完整路径后比较
)
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic paths. In the PCA projection "
    "both sets overlap in a dense cluster at the origin, but the real points also "
    "scatter far out along both axes and into all four quadrants while the "
    "synthetic points stay in the cluster. In the t-SNE projection the synthetic points spread over a wider area "
    "than the real ones, which concentrate toward the centre.",
)

# %% [markdown]
# **解读**：在数据密集的核心区域，合成点云与真实点云重叠，说明生成器复现了分布主体。PCA 面板也揭示了模型的主要弱点：
# 真实收益率存在分布很远的离群点（极端交易日），合成样本却无法到达这些位置。这从视觉上初步表明，生成器产生的肥尾不足；
# 下方典型统计事实表会对这一点进行量化。后续基于签名的指标比单靠视觉检查更严格。

# %% [markdown]
# <a id="comparing-signature-distributions"></a>
#
# ### 比较签名分布
#
# **论文评估方法**：比较真实路径与合成路径的期望签名。该指标与训练时使用的 Sig-W1 相同。


# %%
def evaluate_sig_w1(
    real_paths: np.ndarray,
    synthetic_paths: np.ndarray,
    depth: int,
    config: dict,
    normalise: bool = True,
) -> dict:
    """使用论文中的 Sig-W1 指标评估生成结果。

    计算内容：
    - Sig-W1 距离，即期望签名的 RMSE；
    - 逐坐标分析；
    - 边际统计量比较。
    """
    # 使用论文处理流程计算期望签名
    print("Computing real expected signature...")
    real_sigs = compute_signatures_batch_paper(
        real_paths, depth, config, normalise=normalise, desc="Real"
    )
    expected_sig_real = real_sigs.mean(axis=0)

    print("Computing synthetic expected signature...")
    syn_sigs = compute_signatures_batch_paper(
        synthetic_paths, depth, config, normalise=normalise, desc="Synthetic"
    )
    expected_sig_syn = syn_sigs.mean(axis=0)

    # Sig-W1 距离，即论文指标
    sig_w1 = np.sqrt(np.sum((expected_sig_real - expected_sig_syn) ** 2))

    # 逐坐标分析
    diff = expected_sig_real - expected_sig_syn
    per_coord_mae = np.abs(diff).mean()
    per_coord_max = np.abs(diff).max()

    # 边际统计量
    real_mean = real_paths.mean()
    syn_mean = synthetic_paths.mean()
    real_std = real_paths.std()
    syn_std = synthetic_paths.std()

    # 边际分布的 KS 统计量
    real_flat = real_paths.flatten()
    syn_flat = synthetic_paths.flatten()
    ks_stat, _ = stats.ks_2samp(real_flat, syn_flat)

    return {
        "sig_w1": sig_w1,
        "per_coord_mae": per_coord_mae,
        "per_coord_max": per_coord_max,
        "sig_dim": len(expected_sig_real),
        "ks_statistic": ks_stat,
        "real_mean": real_mean,
        "syn_mean": syn_mean,
        "real_std": real_std,
        "syn_std": syn_std,
    }


# %%
# 在留出集上评估
print("\n=== Sig-W1 Evaluation (Holdout Data) ===")
eval_results = evaluate_sig_w1(
    holdout_windows,
    synthetic_holdout,
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
)

print("\n--- Results ---")
print(f"Sig-W1 Distance: {eval_results['sig_w1']:.4f}")
print("  (Paper reference: ~2.76 on S&P 500 log returns)")
print(f"Signature dimension: {eval_results['sig_dim']}")
print(f"Per-coordinate MAE: {eval_results['per_coord_mae']:.6f}")
print(f"Per-coordinate Max Error: {eval_results['per_coord_max']:.6f}")
print("\nMarginal Statistics:")
print(f"  Real mean: {eval_results['real_mean']:.6f}, std: {eval_results['real_std']:.6f}")
print(f"  Synth mean: {eval_results['syn_mean']:.6f}, std: {eval_results['syn_std']:.6f}")
print(f"  KS statistic: {eval_results['ks_statistic']:.4f}")

# %% [markdown]
# <a id="signature-analysis-why-factorial-normalization-matters"></a>
#
# ### 路径签名分析：阶乘归一化的作用
#
# 未做阶乘归一化时，各阶签名的尺度差异很大：
# - 一阶：O(1)；
# - 二阶：O(1/2!)；
# - 三阶：O(1/3!)；
# - 四阶：O(1/4!)。
#
# 论文将第 k 阶乘以 k!，使各阶尺度可比。

# %%
# 诊断：逐阶分析签名
print("\n=== Signature Level Analysis ===")

# 获取期望签名；此前已计算
real_sigs_sample = compute_signatures_batch_paper(
    holdout_windows[:100],
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Sample",
)
syn_sigs_sample = compute_signatures_batch_paper(
    synthetic_holdout[:100],
    CONFIG["sig_depth"],
    CONFIG,
    normalise=CONFIG["normalise_sig"],
    desc="Sample",
)

# 按签名阶数分析
path_dim = compute_path_dim_paper(n_assets)
print(f"Path dimension after augmentations: {path_dim}")

count = 0
for level in range(1, CONFIG["sig_depth"] + 1):
    level_size = path_dim**level
    level_real = real_sigs_sample[:, count : count + level_size]
    level_syn = syn_sigs_sample[:, count : count + level_size]

    real_mag = np.abs(level_real).mean()
    syn_mag = np.abs(level_syn).mean()
    level_error = np.abs(level_real.mean(0) - level_syn.mean(0)).mean()

    print(f"\nLevel {level} ({level_size} dims):")
    print(f"  Real magnitude: {real_mag:.4f}")
    print(f"  Synth magnitude: {syn_mag:.4f}")
    print(f"  Mean error: {level_error:.4f}")
    print(f"  Factorial factor: {math.factorial(level)}")

    count += level_size

# %% [markdown]
# <a id="11-visualization-real-vs-synthetic-paths"></a>
#
# ## 11. 可视化：真实路径与合成路径
#
# 比较真实路径与合成路径的分布性质。


# %%
def plot_path_comparison_unconditional(
    real_paths: np.ndarray,
    synthetic_paths: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 20,
    asset_idx: int = 0,
) -> go.Figure:
    """比较真实路径与合成路径的分布。"""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Real Paths", "Synthetic Paths"],
        shared_yaxes=True,
    )

    # 转为累积和后可视化
    n_lags = real_paths.shape[1]

    # 真实窗口是相互重叠的滚动窗口，因此前 n 个窗口分别从连续日期开始：
    # 同一段历史被抽取 n 次，而非从整段历史中抽取 n 条独立路径。
    # 两组路径则都经过随机抽样。
    real_idx = rng.choice(len(real_paths), size=min(n_samples, len(real_paths)), replace=False)
    synth_idx = rng.choice(
        len(synthetic_paths), size=min(n_samples, len(synthetic_paths)), replace=False
    )
    real_cumsums = np.stack([real_paths[i, :, asset_idx].cumsum() for i in real_idx])
    synth_cumsums = np.stack([synthetic_paths[i, :, asset_idx].cumsum() for i in synth_idx])

    # 绘制真实路径
    for i, cumsum_path in enumerate(real_cumsums):
        fig.add_trace(
            go.Scatter(
                x=list(range(n_lags)),
                y=cumsum_path,
                mode="lines",
                line=dict(color=COLORS["blue"], width=0.5),
                opacity=0.3,
                showlegend=(i == 0),
                name="Real" if i == 0 else None,
            ),
            row=1,
            col=1,
        )

    # 绘制合成路径
    for i, cumsum_path in enumerate(synth_cumsums):
        fig.add_trace(
            go.Scatter(
                x=list(range(n_lags)),
                y=cumsum_path,
                mode="lines",
                line=dict(color=COLORS["copper"], width=0.5),
                opacity=0.3,
                showlegend=(i == 0),
                name="Synthetic" if i == 0 else None,
            ),
            row=1,
            col=2,
        )

    # 两个面板共用纵轴范围，使离散程度可直接比较
    y_lo = float(min(real_cumsums.min(), synth_cumsums.min()))
    y_hi = float(max(real_cumsums.max(), synth_cumsums.max()))
    pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else 1.0)
    shared_range = [y_lo - pad, y_hi + pad]

    fig.update_layout(
        title=f"Sig-WGAN: Path Comparison (Asset {asset_idx})",
        template="ml4t",
        height=400,
        yaxis=dict(range=shared_range),
        yaxis2=dict(range=shared_range),
    )
    # 关闭零线：右侧面板隐藏了 y 轴，因此两个面板中的图形都会显示在绘图区内；
    # y 轴零线与真实路径使用相同的藏蓝色，
    # 若保留，它会像一条被画进合成面板的真实路径。
    fig.update_xaxes(title_text="Day", zeroline=False, row=1, col=1)
    fig.update_xaxes(title_text="Day", zeroline=False, row=1, col=2)
    fig.update_yaxes(title_text="Cumulative Return", zeroline=False, row=1, col=1)
    fig.update_yaxes(zeroline=False, row=1, col=2)

    return fig


# %%
# 使用独立的生成器进行抽样，因此不会改变 Notebook 的随机状态。
fig = plot_path_comparison_unconditional(
    holdout_windows,
    synthetic_holdout,
    rng=np.random.default_rng(SEED),
    n_samples=30,
    asset_idx=0,
)
show_plotly_with_alt(
    fig,
    "Two panels of thirty cumulative return paths each over fifteen days, real on "
    "the left and synthetic on the right, drawn on a shared vertical scale so the "
    "two spreads can be compared directly. Each path starts at its window's first "
    "day's return, close enough to zero to be indistinguishable at this scale. The "
    "synthetic paths fan out more evenly and the highest path at day fifteen is a "
    "synthetic one, while the lowest path in either panel is real and falls below "
    "anything the synthetic panel reaches.",
)

# %% [markdown]
# **解读**：两组数据都关于零对称，因此生成器对准了位置；差异在于离散程度，且两个面板使用相同的纵轴尺度。
#
# 应将这一现象理解为这 60 个窗口的样本特征，而不是两个分布的特征。每组只有 30 个窗口，样本较少；并且真实窗口彼此重叠，
# 因而它们包含的独立信息少于 30 条互不重叠的路径。下方典型统计事实表提供总体层面的比较。
#
# 序列相关性可能解释累计离散程度的差异，因为 15 天收益率之和取决于窗口内各滞后期收益率之间的协方差，而非只取决于边际分布。
# 该表报告了两组序列的收益率一阶自相关：可以比较其正负号，但要记住，一阶滞后只是这一求和关系中的一项，并非全部。
#
# 前面的 PCA 面板是对这些相同窗口的另一种投影，并不代表另一项指标。它投影的是展平后的 15 天窗口，因此，投影中远离主体的点
# 表示某个窗口的若干天以某种组合方式显得异常，并不一定对应某一个极端交易日。表中的峰度行则单独反映日收益率尾部的厚度。

# %% [markdown]
# <a id="12-tstr-evaluation-train-synthetic-test-real"></a>
#
# ## 12. TSTR 评估：在合成数据上训练，在真实数据上测试
#
# TSTR（使用合成数据训练、真实数据测试）检验：使用合成数据训练的模型，在真实数据上的
# 预测能力是否接近使用真实数据训练的模型。
#
# 对无条件生成模型，采用下一期预测任务。


# %%
def tstr_evaluation_unconditional(
    real_train: np.ndarray,
    real_holdout: np.ndarray,
    synthetic_train: np.ndarray,
) -> dict:
    """对无条件生成模型执行 TSTR 评估。

    任务：根据路径特征预测下一期收益率的符号。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    # 特征工程：使用路径统计量作为特征
    def extract_features(paths):
        """从路径中提取统计特征。"""
        features = []
        for path in paths:
            # 滚动统计量
            feat = [
                path.mean(),
                path.std(),
                # 资产 0 的区间收益率
                path[-1, 0] - path[0, 0],
                path[-1, 1] - path[0, 1] if path.shape[1] > 1 else 0,  # 资产 1
                np.corrcoef(path[:, 0], path[:, 1])[0, 1] if path.shape[1] > 1 else 0,
            ]
            features.append(feat)
        return np.array(features)

    # 提取标签：最后一期收益率的符号
    def extract_labels(paths):
        """标签：最后一期收益率是否为正。"""
        return (paths[:, -1, 0] > 0).astype(int)

    # 准备数据
    X_real_train = extract_features(real_train)
    y_real_train = extract_labels(real_train)

    X_syn_train = extract_features(synthetic_train)
    y_syn_train = extract_labels(synthetic_train)

    X_test = extract_features(real_holdout)
    y_test = extract_labels(real_holdout)

    # 处理相关性特征中的 NaN
    X_real_train = np.nan_to_num(X_real_train, nan=0.0)
    X_syn_train = np.nan_to_num(X_syn_train, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)

    # 缩放特征
    scaler = StandardScaler()
    X_real_train_scaled = scaler.fit_transform(X_real_train)
    X_syn_train_scaled = scaler.transform(X_syn_train)
    X_test_scaled = scaler.transform(X_test)

    # 在真实数据上训练、留出集上测试，作为基准
    model_real = LogisticRegression(max_iter=1000)
    model_real.fit(X_real_train_scaled, y_real_train)
    acc_real = model_real.score(X_test_scaled, y_test)

    # 在合成数据上训练、留出集上测试，即 TSTR
    n_classes_syn = len(np.unique(y_syn_train))
    if n_classes_syn < 2:
        majority_class = int(y_syn_train.mean() > 0.5)
        acc_syn = (y_test == majority_class).mean()
        print(f"Warning: Synthetic data has only {n_classes_syn} class, using majority vote")
    else:
        model_syn = LogisticRegression(max_iter=1000)
        model_syn.fit(X_syn_train_scaled, y_syn_train)
        acc_syn = model_syn.score(X_test_scaled, y_test)

    return {
        "accuracy_train_real": acc_real,
        "accuracy_train_synthetic": acc_syn,
        "tstr_ratio": acc_syn / acc_real if acc_real > 0 else 0,
        "n_train_samples": len(y_real_train),
        "n_test_samples": len(y_test),
    }


# %%
tstr_results = tstr_evaluation_unconditional(train_windows, holdout_windows, synthetic_paths)

print("\n=== TSTR Evaluation (Holdout Test Set) ===")
print("Task: Predict sign of last return from path features")
print(f"Training samples: {tstr_results['n_train_samples']}")
print(f"Test samples: {tstr_results['n_test_samples']}")
print(f"Accuracy (trained on REAL): {tstr_results['accuracy_train_real']:.4f}")
print(f"Accuracy (trained on SYNTHETIC): {tstr_results['accuracy_train_synthetic']:.4f}")
print(f"TSTR Ratio: {tstr_results['tstr_ratio']:.4f}")
print(f"Paper reference (Ni et al. 2024): {PAPER_REFERENCE['tstr_ratio']}")
print("\n(a ratio near the paper's reference indicates preserved predictive utility)")

# %% [markdown]
# **解读**：TSTR 比率接近 1，表示使用合成数据训练的分类器在真实留出集上的表现，与使用真实数据训练的分类器相当。收益率符号
# 预测本身就接近抛硬币，因此即使生成质量一般，比率也可能接近 1。关键诊断是：使用合成数据训练的模型是否显著逊于真实数据
# 训练的基准模型。

# %% [markdown]
# <a id="13-summary-visualization"></a>
#
# ## 13. 汇总可视化

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Sig-W1 and Marginal Metrics", "TSTR Performance"],
)

# 左图：路径签名与边际分布指标
metrics = ["Sig-W1 (÷10)", "KS Statistic", "Mean Error"]
values = [
    eval_results["sig_w1"] / 10,  # 缩小数值，便于共同展示
    eval_results["ks_statistic"],
    abs(eval_results["real_mean"] - eval_results["syn_mean"]),
]

fig.add_trace(
    go.Bar(
        x=metrics,
        y=values,
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["slate"]],
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
    ),
    row=1,
    col=1,
)

# 右图：TSTR
methods = ["Train Real", "Train Synthetic"]
accuracies = [
    tstr_results["accuracy_train_real"],
    tstr_results["accuracy_train_synthetic"],
]

fig.add_trace(
    go.Bar(
        x=methods,
        y=accuracies,
        marker_color=[COLORS["blue"], COLORS["copper"]],
        text=[f"{a:.3f}" for a in accuracies],
        textposition="outside",
    ),
    row=1,
    col=2,
)

fig.update_yaxes(title_text="Metric value (lower is better)", row=1, col=1)
fig.update_yaxes(title_text="Classifier accuracy", row=1, col=2, range=[0, 1.05])
fig.update_layout(
    title_text="Fidelity metrics and TSTR classifier accuracy",
    showlegend=False,
    template="ml4t",
)

show_plotly_with_alt(
    fig,
    "Two bar panels. The left panel shows three fidelity metrics on a common axis "
    "where lower is better: the scaled Sig-W1 distance, a taller KS statistic, and a "
    "mean error bar so close to zero it is barely visible. The right panel shows "
    "classifier accuracy for training on real and on synthetic data, two bars of "
    "similar height with the real-trained one slightly taller.",
)

# %% [markdown]
# **解读**：左侧面板报告三项分布检查：签名阶数层面的 Sig-W1 距离（为便于同图展示缩小了 10 倍）、边际分布的
# Kolmogorov-Smirnov 统计量，以及真实样本与合成样本之间的绝对均值误差。均值误差柱接近零是好事，说明生成结果居中，
# 并非缺少数据；柱形较小，是因为生成器学到了边际位置。右侧面板报告 TSTR，即分别使用真实数据和合成数据训练时的分类准确率。
# 两根柱高度相近，说明效用得以保留；若真实数据训练的分类器明显更高，则说明合成数据缺少可供区分的结构。评估单元打印的
# TSTR 比率是用一个数值表示的同一项比较。

# %% [markdown]
# <a id="13b-additional-evaluation-metrics"></a>
#
# ## 13b. 其他评估指标
#
# 除 Sig-W1 外，还评估：
# - 自相关结构（ACF）；
# - 跨资产相关性；
# - 典型统计事实（峰度、偏度）。


# %%
def compute_stylized_facts(paths: np.ndarray) -> dict:
    """计算金融收益率的典型统计事实。"""
    # 展平后得到边际分布
    returns = paths.flatten()

    # 基本统计量
    mean = np.mean(returns)
    std = np.std(returns)
    skew = stats.skew(returns)
    kurt = stats.kurtosis(returns)

    # 收益率及收益率平方的 ACF
    def acf(x, nlags=10):
        """计算简化版 ACF。"""
        result = []
        x_centered = x - x.mean()
        var = np.var(x)
        for lag in range(nlags + 1):
            if lag == 0:
                result.append(1.0)
            else:
                result.append(np.corrcoef(x_centered[:-lag], x_centered[lag:])[0, 1])
        return np.array(result)

    acf_returns = acf(returns, nlags=5)
    acf_squared = acf(returns**2, nlags=5)

    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "kurtosis": kurt,
        "acf_returns_lag1": acf_returns[1] if len(acf_returns) > 1 else np.nan,
        "acf_squared_lag1": acf_squared[1] if len(acf_squared) > 1 else np.nan,
    }


print("=" * 70)
print("STYLIZED FACTS COMPARISON")
print("=" * 70)

real_facts = compute_stylized_facts(holdout_windows)
syn_facts = compute_stylized_facts(synthetic_holdout)

print("\n{:<25} {:>12} {:>12}".format("Metric", "Real", "Synthetic"))
print("-" * 50)
for key in real_facts:
    print(f"{key:<25} {real_facts[key]:>12.4f} {syn_facts[key]:>12.4f}")

# 比较跨资产相关性
if n_assets >= 2:
    real_corr = np.corrcoef(holdout_windows[:, :, 0].flatten(), holdout_windows[:, :, 1].flatten())[
        0, 1
    ]
    syn_corr = np.corrcoef(
        synthetic_holdout[:, :, 0].flatten(), synthetic_holdout[:, :, 1].flatten()
    )[0, 1]
    print(f"\nCross-asset correlation: Real={real_corr:.4f}, Synth={syn_corr:.4f}")

# %% [markdown]
# **解读**：典型统计事实使用的是*超额*峰度，因此高斯分布的得分为 0；这些指标揭示了无条件 Sig-WGAN 的局限。生成器较好地
# 匹配了边际**均值和标准差**，但上方打印的高阶矩却向高斯分布的数值靠近：超额峰度偏离真实序列的肥尾，真实收益率的负偏度
# （不对称的崩盘风险）没有被复现，而收益率平方的一阶 ACF——波动率聚集的特征——则趋近于零。具体数值见上表。这是本 Notebook
# 要传达的关键经验：匹配低阶期望签名可以确定位置和尺度，但仅靠单资产、四阶签名的设定，**无法**恢复收益率的高阶矩与时序依赖
# 结构。条件 Sig-CWGAN 和更丰富的增广方法正是为改善波动率聚集和肥尾而设计的。

# %% [markdown]
# <a id="14-save-outputs"></a>
#
# ## 14. 保存输出

# %%
# 输出目录
output_dir = get_output_dir(5, "sigcwgan")
checkpoint_subdir = "checkpoints"
checkpoint_dir = output_dir / checkpoint_subdir / "sigwgan_paper" / f"depth{CONFIG['sig_depth']}"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 保存模型检查点
checkpoint = {
    "generator": generator.state_dict(),
    "expected_sig_real": expected_sig_real,
    "train_mean": train_mean.tolist(),  # 仅供参考，未用于归一化
    "train_std": train_std.tolist(),  # 仅供参考，未用于归一化
}
torch.save(checkpoint, checkpoint_dir / "checkpoint.pt")

# %%
# 保存元数据的核心字段
metadata = {
    "version": "2.0",  # 与论文一致的实现
    "generator": {
        "name": "sigwgan_paper",
        "architecture": "LSTMGenerator",
        "paper": "Ni et al., Sig-Wasserstein GANs for Time Series Generation, Mathematical Finance 2024",
    },
    "training": {
        "created_at": datetime.now(UTC).isoformat(),
        "device": str(device),
        "random_seed": 42,
        "final_loss": float(training_losses[-1]),
        "best_loss": float(min(training_losses)),
    },
    "data": {
        "source": "sp500_index",
        "description": "S&P 500 daily log returns (paper-exact)",
        "start_date": CONFIG["start_date"],
        "end_date": CONFIG.get("end_date", "present"),
        "holdout_start": CONFIG["holdout_start"],
        "n_lags": int(CONFIG["n_lags"]),
        "n_features": int(n_assets),
        "n_total_days": int(n_total_days),
        "n_train_windows": int(len(train_windows)),
        "n_holdout_windows": int(len(holdout_windows)),
        "split_method": "temporal_at_date",
    },
    "normalization": {
        "method": "none",
        "note": "Paper uses raw log returns without normalization",
        "train_mean": train_mean.tolist(),
        "train_std": train_std.tolist(),
    },
}

# %%
# 保存超参数、增广规范与评估结果
metadata["hyperparameters"] = {
    "sig_depth": int(CONFIG["sig_depth"]),
    "lstm_hidden_dim": int(CONFIG["lstm_hidden_dim"]),
    "lstm_n_layers": int(CONFIG["lstm_n_layers"]),
    "noise_dim": int(CONFIG["noise_dim"]),
    "total_steps": int(CONFIG["total_steps"]),
    "batch_size": int(CONFIG["batch_size"]),
    "learning_rate": float(CONFIG["learning_rate"]),
    "lr_scheduler_step": int(CONFIG["lr_scheduler_step"]),
    "lr_scheduler_gamma": float(CONFIG["lr_scheduler_gamma"]),
    "normalise_sig": bool(CONFIG["normalise_sig"]),
}
metadata["augmentation_pipeline"] = [
    {"name": "Scale", "scale": CONFIG["scale_factor"], "dim": CONFIG["scale_dim"]},
    {"name": "AddTime"},
    {"name": "LeadLag"},
    {"name": "VisiTrans", "type": "I"},
]
metadata["signature_spec"] = {
    "depth": int(CONFIG["sig_depth"]),
    "path_dim": compute_path_dim_paper(n_assets),
    "sig_dim": compute_sig_dim_paper(n_assets, CONFIG["sig_depth"]),
    "factorial_normalization": bool(CONFIG["normalise_sig"]),
}
metadata["evaluation"] = {
    "sig_w1": float(eval_results["sig_w1"]),
    "ks_statistic": float(eval_results["ks_statistic"]),
    "tstr_ratio": float(tstr_results["tstr_ratio"]),
    "paper_reference_sig_w1": 2.76,  # 用于比较
}

with open(checkpoint_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# %%
# 保存预生成样本；数据已处于对数收益率尺度，无需还原量纲
np.save(checkpoint_dir / "samples.npy", synthetic_paths.astype(np.float32))

print("\nSample statistics (log returns scale):")
print(f"  Mean: {synthetic_paths.mean():.6f}, Std: {synthetic_paths.std():.6f}")
print(f"  Range: [{synthetic_paths.min():.6f}, {synthetic_paths.max():.6f}]")

# 保存留出集数据，供外部评估
np.save(checkpoint_dir / "holdout_returns.npy", holdout_returns_original)
np.save(checkpoint_dir / "train_returns.npy", returns_original)

print("\nSaved outputs to:")
print(f"  {checkpoint_dir}/")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# **Sig-WGAN 的主要特点**：
#
# 1. **无需对抗训练**：以期望签名作为“判别器”，避免模式崩溃与训练不稳定；
#
# 2. **定义严格的距离**：路径签名为比较时间序列分布提供数学上严格的方法；
#
# 3. **阶乘归一化**：将各阶签名缩放到可比量级，是稳定训练和解释损失数值的关键。
#
# **遵循论文设置**（Ni et al., Mathematical Finance 2024）。下方所有数值设置均在顶部附近的 `CONFIG` 单元中声明；
# 如需修改，应以此处为唯一修改位置：
#
# 1. **生成器**：使用布朗运动噪声驱动 LSTM，即将高斯增量乘以 `BROWNIAN_NOISE_SCALE` 后累积成路径。
#
# 2. **路径增广**：依次执行 Scale → AddTime → LeadLag → VisiTrans("I")。VisiTrans 会改变路径形状，
#    因此前面的维度检查会同时打印理论签名维度与实际签名维度。
#
# 3. **阶乘归一化**：第 *k* 阶项乘以 *k*!，使各阶的量级变得可比；若不进行归一化，高阶项会过小，无法影响损失。
#
# 4. **损失函数**：使用期望签名之差的 RMSE，即 L2 范数，而不是平方误差。
#
# **与论文一致的数据源**：
#
# 本实现使用与论文相同的数据：
# - S&P 500 指数日收盘价；论文使用现已停止服务的 Oxford MAN；
# - 对数收益率：`log(close_t) - log(close_{t-1})`；
# - 单资产，即论文中的 `.SPX`；
# - 区间为 2005-01-01 至 2020-06-01。
#
# **论文参考值**（Ni et al., 2024，S&P 500 对数收益率）：
#
# 配置单元中的 `PAPER_REFERENCE` 声明了论文参考值；评估单元会将这些数值与本次运行的 Sig-W1 和 TSTR 图表并列打印。
#
# Sig-W1 的尺度取决于签名阶数、增广方法与输入序列的量级。只有这些设置与论文一致时，
# 才适合直接比较数值。上方评估单元输出的是本 Notebook 当前运行得到的指标。
#
# **局限**：
#
# 1. **签名计算成本**：复杂度为 O(d^depth)，其中 d 是路径增广后的维度。
# 2. **资产规模较小**：四阶签名最多处理 1–5 个资产，维度会随之呈指数增长。
# 3. **单资产**：论文只在单资产时间序列上进行展示。
# 4. **高阶矩保真度**：匹配低阶期望签名可以复现边际均值与方差，但在此无条件四阶签名设定下，肥尾、偏度和波动率聚集仍会
#    再现不足（见第 13b 节的典型统计事实比较）。
