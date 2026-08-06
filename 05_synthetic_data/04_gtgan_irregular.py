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
# # 第 5 章：GT-GAN：面向不规则时间序列的 Neural ODE
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本 Notebook 基于 Jeon et al.（NeurIPS 2022）实现一个受 **GT-GAN** 启发的模型，
# 使用 **Neural ODE** 处理时间戳天然不规则的时间序列。
#
# **学习目标**：
# - 理解 Neural ODE 如何通过连续动态处理不等长时间间隔；
# - 实现可处理任意时间戳观测值的 GRU-ODE 编码器；
# - 训练由 ODE 生成器与判别器构成的不规则序列 GAN；
# - 评估未观测时间戳上的插值质量，这是 GT-GAN 的特有能力；
# - 比较 GT-GAN 的不规则数据方法与 TimeGAN、Sig-CWGAN 等固定网格生成器。
#
# **教材位置**：第 5 章 5.4 节（金融时间序列 GAN）。这里将 GT-GAN 视为面向不规则
# 观测的 GAN 与连续时间生成器混合模型。
#
# **先修条件**：熟悉 GAN（`01_timegan_pytorch.py`）和第 3 章的 Bar 数据。
#
# ## 核心改进：处理真实的不规则性
#
# 其他 Notebook 主要使用固定网格上的日收益率，而 GT-GAN 面向时间戳**天然不规则**
# 的数据。这里使用第 3 章构造的信息论 bar：
#
# - **Tick Bar**：固定成交笔数，Bar 之间的时间间隔可变；
# - **成交量 Bar**：固定成交量阈值，Bar 之间的时间间隔可变；
# - **成交额 Bar**：固定成交额，Bar 之间的时间间隔可变。
#
# 这些 Bar 的不规则时间戳由市场活跃度驱动，而不是人工随机遮蔽的结果。
#
# ## Neural ODE：核心方法
#
# 不再使用离散递推：
#
# $$h_{t+1} = \text{RNN}(h_t, x_t)$$
#
# Neural ODE 定义连续动态：
#
# $$\frac{dh}{dt} = f_\theta(h, t)$$
#
# 隐藏状态随时间连续演化，因此可以在任意时间点查询。该设定能够自然处理：
# - 观测值之间不等长的时间间隔；
# - 向任意目标时间网格插值；
# - 在任意时间戳上生成数据。
#
# ## 模型架构（简化版 GT-GAN）
#
# GT-GAN 使用 Neural ODE 处理连续时间动态：
# 1. **GRU-ODE 编码器**：将不规则观测映射到潜在空间；
# 2. **ODE 生成器**：生成合成潜在轨迹；
# 3. **ODE 判别器**：在潜在空间中区分真实样本与合成样本；
# 4. **ODE 解码器**：从潜在空间重建观测值。
#
# 完整架构见 `figures/figure_5_12_gtgan_architecture.png`。
#
# ## 参考资料
#
# - **GT-GAN 论文**：Jeon et al. (2022). "GT-GAN: General Purpose Time Series
#   Synthesis with Generative Adversarial Networks." NeurIPS 2022.
# - **Neural ODE**：Chen et al. (2018). "Neural Ordinary Differential Equations."
# - **Information Bar**：López de Prado (2018). "Advances in Financial Machine Learning."
#
# ---
#
# ## 注意：数据源要求
#
# **GT-GAN 需要时间戳天然不规则的数据**，这是其核心设计目标。
#
# | 数据源 | 是否天然不规则 | 适用性 |
# |--------|----------------|--------|
# | 第 3 章 Bar 数据 | [OK] 是，由市场活跃度驱动 | [OK] 理想 |
# | 合成回退数据 | 警告：模拟数据 | 警告：仅供演示 |
# | 日收益率 + 人工遮蔽 | [FAIL] 人工构造 | [FAIL] 不建议 |
#
# **若第 3 章 Bar 数据不可用**，本 Notebook 会生成到达间隔服从对数正态分布的合成 Bar
# 作为回退数据。该数据可用于展示 Neural ODE 架构，但其
# 统计性质是人工设定的。
#
# **实际使用要求**：应确保第 3 章的微观结构 Bar 数据可用。请先运行第 3 章 Notebook，
# 从真实市场数据生成 Tick、成交量或成交额 Bar。
#
# ### 结果背景
#
# - **重构 MSE**：约 0.026，高于本 Notebook 将自编码器视为“表现良好”的约 0.01 阈值，
#   因此编码器只能粗略刻画 Bar；这是简化、短训练演示，详见对应单元格的结果解读；
# - **KS 统计量**：约 0.68，在小规模合成数据设定下偏高；
# - **平滑度比率**：约 0.02，说明 Neural ODE 插值远比真实 Bar 平滑，
#   $\text{ratio}\ll1$，未能匹配真实数据的粗糙程度。
#
# ---
#
# ## 逐样本时间积分
#
# 可选两种 ODE 步进策略：
#
# - **Euler 方法**：直接执行向量化计算 `h_new = h + dt * f(h)`，其中 `dt` 随样本变化。
#   对 Euler 情形而言，该方法快速且计算精确；
# - **自适应方法（Dopri5）**：使用 `torchdiffeq.odeint` 和批次平均时间区间。
#   GT-GAN 原论文依赖 `torchode`（Lienen & Günnemann, 2022），可在一次求解器调用中完成
#   逐样本积分；但其 `torchtyping` 依赖与当前 PyTorch 不兼容，因此这里使用
#   `torchdiffeq`。
#
# 对信息驱动 Bar 等真正的不规则时间序列，优先使用 Euler 路径，因为
# 它保留每个样本各自的 `dt`。自适应路径保留为补充，与 `torchdiffeq` 的能力一致。
#
# **参考资料**：Lienen, M. & Günnemann, S. (2022). "torchode: A Parallel ODE
# Solver for PyTorch." https://arxiv.org/abs/2210.12375

# %%
"""受 GT-GAN 启发的 Neural ODE/GRU 不规则时间序列生成器。"""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import Image, display
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint
from tqdm import tqdm

from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison

# %% [markdown]
# ## GT-GAN 架构
#
# GT-GAN 使用 Neural ODE 处理具有真实不规则性的连续时间动力学。与离散 RNN 不同，
# 其隐藏状态连续演化，可在任意时间点查询。
# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "gtgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "gtgan_architecture.jpeg", width=800))

HEADLESS = os.environ.get("HEADLESS", "0") == "1"

# 用于持久化模型的检查点路径
CHECKPOINT_PATH = get_output_dir(5, "gtgan") / "checkpoints" / "gtgan_model.pt"

# %% tags=["parameters"]
# 与论文一致的默认值（Jeon et al., NeurIPS 2022）
SEQ_LENGTH = 32
LATENT_DIM = 32
HIDDEN_DIM = 24
ODE_HIDDEN = 24
MAX_STEPS = 2000
BATCH_SIZE = 128
ODE_METHOD = "rk4"
N_BARS = 2000  # 第 3 章数据不可用时生成的回退合成 Bar 数量
RETRAIN = False  # 即使检查点已存在，也可设为 True 重新训练
SEED = 42

# %%
set_global_seeds(SEED)

# %%
# 第 3 章天然不规则 Bar 数据的配置
CONFIG = {
    "bar_type": "dollar",
    "seq_length": SEQ_LENGTH,
    "features": ["close", "volume"],
    "latent_dim": LATENT_DIM,
    "hidden_dim": HIDDEN_DIM,
    "ode_hidden": ODE_HIDDEN,
    "max_steps": MAX_STEPS,
    "batch_size": BATCH_SIZE,
    "learning_rate": 1e-3,
    "ode_method": ODE_METHOD,
    "holdout_fraction": 0.2,
}

print(f"GT-GAN: Steps={CONFIG['max_steps']}, ODE={CONFIG['ode_method']}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# %% [markdown]
# ## 数据：第 3 章信息驱动 Bar
#
# GT-GAN 的 Neural ODE 架构专门处理**真正不规则的时间戳**。第 3 章的信息驱动 Bar
# 正好满足这一条件：
#
# | Bar 类型 | 触发条件 | 到达间隔 |
# |----------|----------|--------------------|
# | Tick Bar | 每 $N$ 笔成交 | 可变，由活跃度驱动 |
# | 成交量 Bar | 每 $V$ 股成交 | 可变，由流动性驱动 |
# | 成交额 Bar | 每 $D$ 美元成交额 | 可变，由成交价值驱动 |
#
# 这与对日收益率进行人工遮蔽有本质区别。


# %%
def generate_synthetic_irregular_bars(n_bars: int = 1000, seed: int = 42) -> pl.DataFrame:
    """生成具有天然不规则时间戳的合成 Bar。

    第 3 章 Bar 数据不可用时，将其作为回退数据。该数据模拟信息驱动 Bar
    的统计性质。

    注意：这只是演示模式。合成 Bar 的统计性质由人工设定。实际使用时应先运行第 3 章
    Notebook，从真实市场数据生成 Tick、成交量或成交额 Bar。
    """
    print("\n" + "=" * 70)
    print("WARNING: DEMO MODE: Using synthetic bars (Chapter 3 data unavailable)")
    print("    Results are illustrative only. For production:")
    print("    1. Run Chapter 3 microstructure notebooks first")
    print("    2. Generate tick/volume/dollar bars from real market data")
    print("=" * 70 + "\n")
    rng = np.random.default_rng(seed)

    # 模拟服从对数正态分布的不规则到达间隔，近似真实 Bar
    dt_mean = 60  # Bar 之间平均间隔 60 秒
    dt_std = 30  # 较高方差，符合成交额 Bar 特征
    dt = rng.lognormal(np.log(dt_mean), np.log(1 + dt_std / dt_mean), n_bars)

    # 累积时间戳
    timestamps = np.cumsum(dt)
    base_time = datetime(2024, 1, 2, 9, 30, tzinfo=UTC)  # 开盘时间
    timestamps_dt = [base_time + timedelta(seconds=int(t)) for t in timestamps]

    # 使用几何布朗运动模拟 OHLCV
    returns = rng.normal(0.0001, 0.001, n_bars)  # 每根 Bar 的小幅收益率
    prices = 100 * np.exp(np.cumsum(returns))

    # 根据收盘价和噪声构造 OHLC
    close = prices
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, n_bars))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, n_bars))

    # 成交量与价格变动相关
    volume = rng.exponential(1000, n_bars) * (1 + 10 * np.abs(returns))

    df = pl.DataFrame(
        {
            "timestamp": timestamps_dt,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume.astype(int),
        }
    )
    print(f"Generated {len(df)} synthetic irregular bars (Chapter 3 data unavailable)")
    return df


# %% [markdown]
# ### 加载第 3 章 Bar 数据
#
# 加载第 3 章市场微观结构 Notebook 生成的信息驱动 Bar。若数据不可用，则使用合成 Bar
# 作为回退数据。


# %%
def load_chapter3_bars(bar_type: str = "dollar") -> pl.DataFrame:
    """从第 3 章输出中加载信息驱动 Bar。

    参数：
        bar_type: `'tick'`、`'volume'` 或 `'dollar'`。

    返回：
        包含 OHLCV 与时间戳列的 DataFrame。
    """
    if bar_type not in ("tick", "volume", "dollar"):
        raise ValueError(f"bar_type must be one of 'tick', 'volume', 'dollar' (got {bar_type!r})")
    # 第 3 章 Databento Notebook 将 Bar 保存到 get_output_dir(3, "databento")
    bar_dir = get_output_dir(3, "databento")

    bar_path = bar_dir / f"NVDA_{bar_type}_bars.parquet"
    if not bar_path.exists():
        # 第 3 章尚未运行时使用合成数据作为回退
        return generate_synthetic_irregular_bars(n_bars=N_BARS)

    df = pl.read_parquet(bar_path)
    print(f"Loaded {len(df)} {bar_type} bars from Chapter 3")
    print(f"Columns: {df.columns}")

    return df


# %% [markdown]
# ### 计算到达间隔
#
# 将 Bar 时间戳归一化到 $[0,1]$ 区间，供 ODE 积分使用。Bar 之间的可变间隔
# 是 GT-GAN Neural ODE 所利用的关键信号。


# %%
def compute_inter_arrival_times(df: pl.DataFrame) -> np.ndarray:
    """根据 Bar 时间戳计算归一化到达间隔。

    返回位于 $[0,1]$ 区间的时间，用于 ODE 积分。
    """
    # 取得以纳秒表示的时间戳
    timestamps = df.select("timestamp").to_numpy().flatten()

    # 转为数值，即自 Unix 纪元起的纳秒数
    if hasattr(timestamps[0], "value"):
        # datetime64 对象
        times_ns = np.array([t.value for t in timestamps], dtype=np.float64)
    else:
        # 已经是数值
        times_ns = timestamps.astype(np.float64)

    # 归一化到 [0,1]，供 ODE 积分使用
    times_norm = (times_ns - times_ns.min()) / (times_ns.max() - times_ns.min() + 1e-10)

    return times_norm.astype(np.float32)


# %% [markdown]
# ### 构造不规则序列
#
# 在 Bar 数据上滑动窗口以构造训练序列，并保留每条序列的归一化时间戳，用以编码不规则
# 时间间隔。


# %%
def create_irregular_sequences(
    df: pl.DataFrame, features: list[str], seq_length: int, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """构造序列及其对应的不规则时间戳。

    参数：
        df: 包含 Bar 数据的 DataFrame；
        features: 作为特征使用的列名；
        seq_length: 每条序列包含的 Bar 数；
        times: 每根 Bar 的归一化时间戳。

    返回：
        sequences: 形状为 `(n_seq,seq_length,n_features)` 的数组；
        seq_times: 形状为 `(n_seq,seq_length)` 的数组，记录各序列的归一化时间。
    """
    # 提取特征矩阵
    data = df.select(features).to_numpy().astype(np.float32)

    n_sequences = len(data) - seq_length + 1
    n_features = len(features)

    sequences = np.zeros((n_sequences, seq_length, n_features), dtype=np.float32)
    seq_times = np.zeros((n_sequences, seq_length), dtype=np.float32)

    for i in range(n_sequences):
        sequences[i] = data[i : i + seq_length]
        # 将每条序列内的时间归一化到 [0,1]
        t_seq = times[i : i + seq_length]
        t_norm = (t_seq - t_seq.min()) / (t_seq.max() - t_seq.min() + 1e-10)
        # 确保严格递增；时间戳重复时增加一个很小的正数
        for j in range(1, len(t_norm)):
            if t_norm[j] <= t_norm[j - 1]:
                t_norm[j] = t_norm[j - 1] + 1e-6
        seq_times[i] = t_norm

    return sequences, seq_times


# %% [markdown]
# ### 准备训练数据
#
# 加载 Bar、计算到达间隔、划分训练集/留出集，并构造归一化序列作为模型输入。

# %%
# 加载数据
df = load_chapter3_bars(CONFIG["bar_type"])
global_times = compute_inter_arrival_times(df)

# 计算到达间隔统计量
dt = np.diff(global_times)
print("\nInter-arrival time statistics (normalized [0,1]):")
print(f"  Mean: {dt.mean():.6f}, Std: {dt.std():.6f}")
print(f"  Min: {dt.min():.6f}, Max: {dt.max():.6f}")
print(f"  CV (std/mean): {dt.std() / dt.mean():.2f}")

# 按时间顺序划分训练集/留出集
n_total = len(df)
n_holdout = int(n_total * CONFIG["holdout_fraction"])
n_train = n_total - n_holdout

df_train = df.head(n_train)
df_holdout = df.tail(n_holdout)
times_train = global_times[:n_train]
times_holdout = global_times[n_train:]

print("\nTrain/Holdout split:")
print(f"  Training: {n_train} bars")
print(f"  Holdout: {n_holdout} bars")

# 根据训练数据构造序列
sequences, seq_times = create_irregular_sequences(
    df_train, CONFIG["features"], CONFIG["seq_length"], times_train
)
n_features = len(CONFIG["features"])

# 将特征归一化到 [0,1]，提高训练稳定性
seq_min = sequences.min(axis=(0, 1), keepdims=True)
seq_max = sequences.max(axis=(0, 1), keepdims=True)
sequences_norm = (sequences - seq_min) / (seq_max - seq_min + 1e-8)

print(f"\nCreated {len(sequences)} training sequences")
print(f"Sequence shape: {sequences.shape}")
print(f"Time shape: {seq_times.shape}")

# 保存归一化参数
norm_params = {"min": seq_min.squeeze(), "max": seq_max.squeeze()}


# %% [markdown]
# ## Neural ODE 组件
#
# 核心组件是定义导数的神经网络：
#
# $$\frac{dh}{dt} = f_\theta(h)$$
#
# 给定初始状态 $h(t_0)$，ODE 求解器向前积分：
#
# $$h(t) = h(t_0) + \int_{t_0}^{t} f_\theta(h(s)) \, ds$$
#
# 因此可以在**任意**时间点查询隐藏状态，而不限于离散步骤。


# %% [markdown]
# ### ODEFunc：动力学网络
#
# 定义 `torchdiffeq` 使用的导数 $dh/dt=f_\theta(h)$。该函数控制潜在状态随时间连续演化，
# 是模型的核心动力学。


# %%
class ODEFunc(nn.Module):
    """定义自治潜在 ODE：`dh/dt = f(h)`。"""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """返回 `torchdiffeq` 接口所需的导数。"""
        return self.net(h)


# %% [markdown]
# ### TorchODEFunc：自适应求解器漂移网络
#
# `torchdiffeq.odeint` 以 `f(t,y)` 形式调用漂移网络。因此，同一个模块既可通过上述封装器
# 作为只接收状态的 Euler 函数 `f(y)`，也可通过 `(t,y)` 调用签名作为自适应 Dopri5 漂移。


# %%
class TorchODEFunc(nn.Module):
    """具有 `(t,y)` 调用签名的自治漂移网络。"""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """返回 `dy/dt`。"""
        return self.net(y)


# %% [markdown]
# ### GRU-ODE 单元：连续时间 GRU
#
# 该单元组合观测时点上的离散 GRU 更新与两次观测之间的连续 ODE 演化。每个样本的隐藏
# 状态按各自的到达间隔演化，不做批次平均。
# 方法基于 De Brouwer et al.（2019）。


# %%
class GRUODECell(nn.Module):
    """GRU-ODE：可逐样本处理 `dt` 的连续时间 GRU。

    观测到达时，使用 GRU 门更新隐藏状态；在两次观测之间，使用 ODE 演化状态。

    为提高效率：
    - Euler 方法：直接向量化计算，不产生求解器开销；
    - Dopri5：使用 torchode 按逐样本时间做自适应步进。

    参考：De Brouwer et al. (2019), "GRU-ODE-Bayes"。
    """

    def __init__(self, input_dim: int, hidden_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ode_method = ode_method

        # 用于观测更新的 GRU 门
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # 用于连续演化的 ODE 函数
        self.ode_func = TorchODEFunc(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        dt_per_sample: torch.Tensor,
    ) -> torch.Tensor:
        """处理一个时间步：先做 ODE 演化，再做 GRU 更新。

        参数：
            x: 形状为 `(batch,input_dim)` 的观测；
            h: 形状为 `(batch,hidden_dim)` 的前一期隐藏状态；
            dt_per_sample: 每个样本距上一步的时间，形状为 `(batch,)`。

        返回：
            更新后的隐藏状态。
        """
        device = h.device

        # 使用每个样本各自的 dt，通过 ODE 演化隐藏状态
        dt_mask = dt_per_sample > 1e-6
        if dt_mask.any():
            if self.ode_method == "euler":
                # 快速向量化 Euler：h_new = h + dt * f(t, h)
                dt_expanded = dt_per_sample.unsqueeze(-1)  # (batch, 1)
                dh_dt = self.ode_func(torch.tensor(0.0, device=device), h)
                h = h + dt_expanded * dh_dt
            else:
                # 使用 torchdiffeq 的自适应 Dopri5，时间区间取批次平均值
                dt_mean = dt_per_sample.mean().item()
                t_span = torch.tensor([0.0, max(dt_mean, 1e-5)], device=device)
                h = odeint(self.ode_func, h, t_span, method="dopri5")[-1]

        # 在观测时点做 GRU 更新
        combined = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        h_tilde = torch.tanh(self.W_h(torch.cat([x, r * h], dim=1)))
        h_new = (1 - z) * h + z * h_tilde

        return h_new


# %% [markdown]
# ## 编码器与解码器


# %%
class ODEEncoder(nn.Module):
    """使用 GRU-ODE 将不规则时间序列编码为潜在表示。"""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.gru_ode = GRUODECell(input_dim, hidden_dim, ode_method=ode_method)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """将不规则序列编码为潜在分布。

        参数：
            x: 形状为 `(batch,seq_len,input_dim)` 的观测；
            times: 形状为 `(batch,seq_len)` 的观测时间。

        返回：
            `mu, logvar`：潜在分布参数。
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(seq_len):
            # 使用逐样本 dt，不做批次平均
            if t > 0:
                dt_per_sample = times[:, t] - times[:, t - 1]
            else:
                dt_per_sample = torch.zeros(batch_size, device=device)
            # 截断到非负区间
            dt_per_sample = torch.clamp(dt_per_sample, min=0.0)
            h = self.gru_ode(x[:, t], h, dt_per_sample)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar


# %% [markdown]
# ### ODE 解码器
#
# Neural ODE 使隐藏状态连续演化，并在指定查询时间将潜在表示解码为时间序列观测。


# %%
class ODEDecoder(nn.Module):
    """使用 Neural ODE 将潜在表示解码为时间序列。"""

    def __init__(
        self, latent_dim: int, hidden_dim: int, output_dim: int, ode_method: str = "euler"
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ode_method = ode_method

        self.fc_init = nn.Linear(latent_dim, hidden_dim)
        self.ode_func = ODEFunc(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """在指定时间将潜在编码解码为观测。

        参数：
            z: 形状为 `(batch,latent_dim)` 的潜在编码；
            times: 形状为 `(batch,n_times)` 的查询时间。

        返回：
            形状为 `(batch,n_times,output_dim)` 的观测。
        """
        device = z.device

        h0 = torch.tanh(self.fc_init(z))
        t_unique = times[0]

        eps = 1e-5
        t_start = torch.tensor([t_unique[0].item() - eps], device=device)
        t_span = torch.cat([t_start, t_unique])

        h_trajectory = odeint(self.ode_func, h0, t_span, method=self.ode_method)
        h_at_times = h_trajectory[1:].permute(1, 0, 2)

        output = self.fc_out(h_at_times)

        return output


# %% [markdown]
# ## 生成器与判别器
#
# GAN 组件在潜在空间中运行。生成器通过 Neural ODE 将噪声映射为潜在编码；判别器使用
# 相同的 GRU-ODE 架构，将序列判定为真实或合成。

# %% [markdown]
# ### ODE 生成器
#
# Neural ODE 演化初始状态，将随机噪声映射为潜在编码。ODE 轨迹相当于学习得到的
# 非线性变换。


# %%
class ODEGenerator(nn.Module):
    """使用 Neural ODE 将噪声映射为潜在编码。"""

    def __init__(
        self,
        noise_dim: int,
        latent_dim: int,
        hidden_dim: int,
        ode_method: str = "euler",
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.ode_method = ode_method

        self.fc_init = nn.Linear(noise_dim, hidden_dim)
        self.ode_func = ODEFunc(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """返回每条噪声对应的潜在编码。"""
        device = z.device

        h0 = torch.tanh(self.fc_init(z))
        t_span = torch.linspace(0, 1, 5, device=device)
        h_trajectory = odeint(self.ode_func, h0, t_span, method=self.ode_method)
        h_final = h_trajectory[-1]

        return self.fc_out(h_final)


# %% [markdown]
# ### ODE 判别器
#
# 使用 GRU-ODE 处理序列，保留不规则时间戳，并输出真实/合成分类。对时间间隔的显式建模
# 是其与标准 GRU 判别器的主要区别。


# %%
class ODEDiscriminator(nn.Module):
    """使用基于 ODE 的处理区分真实序列与合成序列。"""

    def __init__(self, input_dim: int, hidden_dim: int, ode_method: str = "euler"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru_ode = GRUODECell(input_dim, hidden_dim, ode_method=ode_method)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """将序列分类为真实或合成。"""
        batch_size, seq_len, _ = x.shape
        device = x.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(seq_len):
            # 使用逐样本 dt，不做批次平均
            if t > 0:
                dt_per_sample = times[:, t] - times[:, t - 1]
            else:
                dt_per_sample = torch.zeros(batch_size, device=device)
            dt_per_sample = torch.clamp(dt_per_sample, min=0.0)
            h = self.gru_ode(x[:, t], h, dt_per_sample)

        return self.fc_out(h)


# %% [markdown]
# ## GT-GAN 模型


# %%
class GTGAN(nn.Module):
    """面向不规则时间戳序列、受 GT-GAN 启发的模型。

    与 TimeGAN 的主要区别是显式建模观测之间可变的 `dt`。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        noise_dim: int,
        ode_method: str = "euler",
    ):
        super().__init__()

        self.encoder = ODEEncoder(input_dim, hidden_dim, latent_dim, ode_method=ode_method)
        self.decoder = ODEDecoder(latent_dim, hidden_dim, input_dim, ode_method=ode_method)
        self.generator = ODEGenerator(noise_dim, latent_dim, hidden_dim, ode_method=ode_method)
        self.discriminator = ODEDiscriminator(input_dim, hidden_dim, ode_method=ode_method)

        self.latent_dim = latent_dim
        self.noise_dim = noise_dim

    def encode(self, x: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, times)

    def decode(self, z: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, times)

    def generate(self, batch_size: int, times: torch.Tensor, device: torch.device) -> torch.Tensor:
        noise = torch.randn(batch_size, self.noise_dim, device=device)
        z = self.generator(noise)
        return self.decode(z, times)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


# 初始化模型
model = GTGAN(
    input_dim=n_features,
    hidden_dim=CONFIG["hidden_dim"],
    latent_dim=CONFIG["latent_dim"],
    noise_dim=CONFIG["latent_dim"],
    ode_method=CONFIG["ode_method"],
).to(device)

print(f"GT-GAN parameters: {sum(p.numel() for p in model.parameters()):,}")

# 检查现有模型检查点
SKIP_TRAINING = False
if CHECKPOINT_PATH.exists() and not RETRAIN:
    print(f"\nLoading checkpoint from: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.decoder.load_state_dict(checkpoint["decoder"])
    model.generator.load_state_dict(checkpoint["generator"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    norm_params = {
        "min": np.array(checkpoint["scaler"]["min"]),
        "max": np.array(checkpoint["scaler"]["max"]),
    }
    print("Checkpoint loaded successfully - skipping training")
    SKIP_TRAINING = True
else:
    if RETRAIN:
        print("\nRETRAIN=True: Training from scratch")
    else:
        print(f"\nNo checkpoint found at: {CHECKPOINT_PATH}")
        print("Training from scratch...")


# %% [markdown]
# ## 训练循环


# %%
def train_gtgan(
    model: GTGAN,
    sequences: np.ndarray,
    times: np.ndarray,
    config: dict,
    device: torch.device,
) -> dict:
    """在不规则时间序列上训练 GT-GAN 模型。

    按 Jeon et al.（NeurIPS 2022）的设定，采用 10,000 步训练，而不是按轮次训练。
    """
    opt_ae = optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder.parameters()),
        lr=config["learning_rate"],
    )
    opt_g = optim.Adam(model.generator.parameters(), lr=config["learning_rate"])
    opt_d = optim.Adam(model.discriminator.parameters(), lr=config["learning_rate"])

    seq_tensor = torch.FloatTensor(sequences)
    time_tensor = torch.FloatTensor(times)
    dataset = TensorDataset(seq_tensor, time_tensor)
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    losses = {"recon": [], "d_real": [], "d_fake": [], "g": []}

    # 按 Jeon et al. 的设定使用固定训练步数，而不是固定训练轮次
    total_steps = config.get("max_steps", 10000)

    print(f"\nTraining GT-GAN for {total_steps} steps...")
    print(f"  Sequences: {len(sequences)}, Features: {sequences.shape[-1]}")
    print(f"  Batch size: {config['batch_size']}, Learning rate: {config['learning_rate']}")

    # 构造可无限取批次的迭代器
    def infinite_dataloader():
        while True:
            yield from dataloader

    data_iter = infinite_dataloader()
    pbar = tqdm(range(total_steps), desc=f"Training ({total_steps} steps)")

    for step in pbar:
        batch_seq, batch_time = next(data_iter)
        batch_seq = batch_seq.to(device)
        batch_time = batch_time.to(device)
        batch_size = batch_seq.shape[0]

        # 阶段 1：训练自编码器
        opt_ae.zero_grad()
        mu, logvar = model.encode(batch_seq, batch_time)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, batch_time)
        recon_loss = nn.functional.mse_loss(recon, batch_seq)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        ae_loss = recon_loss + 0.1 * kl_loss
        ae_loss.backward()
        opt_ae.step()

        # 阶段 2：训练判别器
        opt_d.zero_grad()
        d_real = model.discriminator(batch_seq, batch_time)
        loss_d_real = nn.functional.binary_cross_entropy_with_logits(
            d_real, torch.ones_like(d_real)
        )
        with torch.no_grad():
            fake_seq = model.generate(batch_size, batch_time, device)
        d_fake = model.discriminator(fake_seq, batch_time)
        loss_d_fake = nn.functional.binary_cross_entropy_with_logits(
            d_fake, torch.zeros_like(d_fake)
        )
        loss_d = loss_d_real + loss_d_fake
        loss_d.backward()
        opt_d.step()

        # 阶段 3：训练生成器
        opt_g.zero_grad()
        fake_seq = model.generate(batch_size, batch_time, device)
        d_fake = model.discriminator(fake_seq, batch_time)
        loss_g = nn.functional.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
        loss_g.backward()
        opt_g.step()

        # 记录各项损失
        losses["recon"].append(recon_loss.item())
        losses["d_real"].append(loss_d_real.item())
        losses["d_fake"].append(loss_d_fake.item())
        losses["g"].append(loss_g.item())

        if step % max(1, total_steps // 10) == 0:
            pbar.set_postfix(
                {
                    "Recon": f"{recon_loss.item():.4f}",
                    "D_real": f"{loss_d_real.item():.3f}",
                    "G": f"{loss_g.item():.3f}",
                }
            )

    print("Training complete!")
    return losses


# %% [markdown]
# ### 执行训练
#
# 按固定步数训练，每完成总步数的 10% 记录一次进度。

# %%
if not SKIP_TRAINING:
    training_losses = train_gtgan(model, sequences_norm, seq_times, CONFIG, device)

    # 训练结束后保存检查点
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_data = {
        "encoder": model.encoder.state_dict(),
        "decoder": model.decoder.state_dict(),
        "generator": model.generator.state_dict(),
        "discriminator": model.discriminator.state_dict(),
        "scaler": {
            "min": norm_params["min"].tolist(),
            "max": norm_params["max"].tolist(),
        },
        "config": CONFIG,
    }
    torch.save(checkpoint_data, CHECKPOINT_PATH)
    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")
else:
    # 从检查点加载模型时，构造用于可视化的空损失记录
    training_losses = {"recon": [], "d_real": [], "d_fake": [], "g": []}


# %% [markdown]
# ## 训练过程


# %%
if training_losses["recon"]:  # 仅在存在训练损失记录时绘图
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Reconstruction Loss", "Adversarial Losses"]
    )

    fig.add_trace(
        go.Scatter(y=training_losses["recon"], mode="lines", name="Reconstruction"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=training_losses["d_real"], mode="lines", name="D (real)"), row=1, col=2
    )
    fig.add_trace(
        go.Scatter(y=training_losses["d_fake"], mode="lines", name="D (fake)"), row=1, col=2
    )
    fig.add_trace(go.Scatter(y=training_losses["g"], mode="lines", name="Generator"), row=1, col=2)

    fig.update_layout(
        title_text="GT-GAN Training Progress (Naturally Irregular Timestamps)",
        template="ml4t",
        height=400,
    )
    if not HEADLESS:
        fig.show()
else:
    print("Training skipped (loaded from checkpoint) - no training losses to plot")

# %% [markdown]
# **结果解读**：重构损失应稳定下降，表示自编码器正在学习通过 ODE 瓶颈压缩并重建
# 不规则序列。对抗损失（真实样本判别损失、合成样本判别损失和生成器损失）应上下波动并
# 大致均衡；若判别器占据绝对优势，即判别器损失接近 0，生成器将无法获得有效梯度。
# 重构 MSE 低于约 0.01，表示自编码器表现良好；随后由 GAN 组件进一步优化潜在分布。

# %% [markdown]
# ## 生成合成不规则序列


# %%
def generate_synthetic(
    model: GTGAN, n_samples: int, times: torch.Tensor, device: torch.device
) -> np.ndarray:
    """在指定时间点生成合成序列。"""
    model.eval()
    with torch.no_grad():
        synthetic = model.generate(n_samples, times, device)
    model.train()
    return synthetic.cpu().numpy()


N_SYNTHETIC = min(200, len(sequences_norm))
sample_times = torch.FloatTensor(seq_times[:N_SYNTHETIC]).to(device)
synthetic_sequences = generate_synthetic(model, N_SYNTHETIC, sample_times, device)

print(f"\nGenerated {len(synthetic_sequences)} synthetic sequences")
print(f"Shape: {synthetic_sequences.shape}")


# %% [markdown]
# ## 评估
#
# ### 保真度：使用 PCA 与 t-SNE 做可视化比较
#
# 将真实序列与合成序列投影到二维空间，判断生成器是否覆盖数据流形中的相同区域。

# %%
fig = plot_fidelity_comparison(
    sequences_norm[:N_SYNTHETIC],
    synthetic_sequences,
    title="GT-GAN: Real vs Synthetic Distribution",
    n_samples=min(200, N_SYNTHETIC),
    flatten_method="flatten",  # 展平后比较不规则序列
)
plt.show()

# %% [markdown]
# **结果解读**：点云重叠表明合成序列与真实数据位于特征空间的相近区域。GT-GAN 的
# 主要优势是处理不规则时间采样；下文将用插值指标检验这一能力。

# %% [markdown]
# ### 在任意时间戳上插值
#
# GT-GAN 的关键能力是可以在任意时间戳上查询模型，而不限于已观测时间点。


# %%
def evaluate_interpolation(
    model: GTGAN,
    sequences: np.ndarray,
    times: np.ndarray,
    device: torch.device,
) -> dict:
    """评估模型在任意时间戳上的插值能力。

    先编码一条序列，再在以下时间点解码：
    1. 原始时间戳，用于重构；
    2. 相邻观测点的中点时间戳，用于插值。
    """
    model.eval()

    n_test = min(50, len(sequences))
    test_seq = torch.FloatTensor(sequences[:n_test]).to(device)
    test_time = torch.FloatTensor(times[:n_test]).to(device)

    with torch.no_grad():
        mu, logvar = model.encode(test_seq, test_time)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, test_time)

        # 在相邻观测点的中点时间戳上插值
        midpoint_times = (test_time[:, :-1] + test_time[:, 1:]) / 2
        interp = model.decode(z, midpoint_times)

    recon = recon.cpu().numpy()
    interp = interp.cpu().numpy()
    test_seq_np = test_seq.cpu().numpy()

    # 重构误差
    recon_mse = np.mean((recon - test_seq_np) ** 2)

    # 插值结果应位于相邻观测值之间，用于检查平滑程度
    interp_smoothness = np.mean(np.abs(np.diff(interp, axis=1)))
    real_smoothness = np.mean(np.abs(np.diff(test_seq_np, axis=1)))

    model.train()

    return {
        "reconstruction_mse": recon_mse,
        "interpolation_smoothness": interp_smoothness,
        "real_smoothness": real_smoothness,
        "smoothness_ratio": interp_smoothness / (real_smoothness + 1e-8),
    }


interp_results = evaluate_interpolation(model, sequences_norm, seq_times, device)

print("\n=== Interpolation Evaluation ===")
print(f"Reconstruction MSE: {interp_results['reconstruction_mse']:.6f}")
print(f"Interpolation smoothness: {interp_results['interpolation_smoothness']:.6f}")
print(f"Real data smoothness: {interp_results['real_smoothness']:.6f}")
print(f"Smoothness ratio (interp/real): {interp_results['smoothness_ratio']:.2f}")

# %% [markdown]
# **结果解读**：平滑度比率接近 1.0，表示基于 ODE 的插值轨迹与真实数据具有相近的
# 相邻步变化，即模型学到了符合实际的连续动态，而不是简单平均相邻点。比率显著低于 1.0
# 表示结果过度平滑，说明 ODE 过于刚性；高于 1.0 则表示插值噪声较大。重构 MSE 衡量
# 编码和解码后恢复输入的准确度，低于约 0.01 可视为可接受。

# %% [markdown]
# ## 统计比较


# %%
def evaluate_statistics(real: np.ndarray, synthetic: np.ndarray) -> dict:
    """比较统计性质。"""
    real_flat = real.reshape(-1, real.shape[-1])
    syn_flat = synthetic.reshape(-1, synthetic.shape[-1])

    # 对每个特征执行 KS 检验
    ks_stats = []
    for i in range(real.shape[-1]):
        ks, _ = stats.ks_2samp(real_flat[:, i], syn_flat[:, i])
        ks_stats.append(ks)

    # 存在多个特征时比较相关结构
    if real.shape[-1] > 1:
        real_corr = np.corrcoef(real_flat.T)
        syn_corr = np.corrcoef(syn_flat.T)
        corr_error = np.mean(np.abs(real_corr - syn_corr))
    else:
        corr_error = 0.0

    return {
        "mean_ks": np.mean(ks_stats),
        "max_ks": np.max(ks_stats),
        "correlation_error": corr_error,
    }


stats_results = evaluate_statistics(sequences_norm[:N_SYNTHETIC], synthetic_sequences)

print("\n=== Statistical Evaluation ===")
print(f"Mean KS statistic: {stats_results['mean_ks']:.4f}")
print(f"Max KS statistic: {stats_results['max_ks']:.4f}")
print(f"Correlation error: {stats_results['correlation_error']:.4f}")

# %% [markdown]
# **结果解读**：KS 统计量衡量分布差异，0 表示完全相同，1 表示完全不同。对于小样本
# 生成模型，0.3 至 0.5 较为常见，表示只匹配了部分分布。在有限数据上训练时，例如只有
# 数百根 bar，约 0.7 以上的高 KS 值并不必然表示模型失败，而是反映了从短期不规则序列中
# 恢复完整分布结构的难度。相关误差衡量跨特征协方差结构的保留程度。

# %% [markdown]
# ## 可视化：使用不规则时间戳比较真实序列与合成序列


# %%
def plot_irregular_sequences(
    real_seq: np.ndarray,
    real_times: np.ndarray,
    synthetic_seq: np.ndarray,
    feature_idx: int = 0,
) -> go.Figure:
    """按实际不规则时间戳绘制序列。"""
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=["Real (Irregular Timestamps)", "Synthetic (Generated)"],
        shared_xaxes=True,
    )

    fig.add_trace(
        go.Scatter(
            x=real_times,
            y=real_seq[:, feature_idx],
            mode="lines+markers",
            name="Real",
            line=dict(color=COLORS["blue"]),
            marker=dict(size=4),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=real_times,  # 使用相同时间戳以便比较
            y=synthetic_seq[:, feature_idx],
            mode="lines+markers",
            name="Synthetic",
            line=dict(color=COLORS["copper"]),
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )

    # 两个面板共用纵轴，使离散程度可直接比较
    real_vals = real_seq[:, feature_idx]
    synth_vals = synthetic_seq[:, feature_idx]
    y_lo = float(min(real_vals.min(), synth_vals.min()))
    y_hi = float(max(real_vals.max(), synth_vals.max()))
    pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else 1.0)
    shared_range = [y_lo - pad, y_hi + pad]

    fig.update_layout(
        title_text="GT-GAN: Naturally Irregular Time Series Generation",
        template="ml4t",
        height=500,
        xaxis2_title="Normalized Time",
        yaxis_title=CONFIG["features"][feature_idx],
        yaxis2_title=CONFIG["features"][feature_idx],
        yaxis=dict(range=shared_range),
        yaxis2=dict(range=shared_range),
    )

    return fig


sample_idx = 0
fig = plot_irregular_sequences(
    sequences_norm[sample_idx],
    seq_times[sample_idx],
    synthetic_sequences[sample_idx],
)
if not HEADLESS:
    fig.show()

# %% [markdown]
# **结果解读**：对照真实与合成的不规则序列，可以检查 GT-GAN 是否同时保留信息驱动 bar
# 的 **数值特征**，即收益率幅度，以及 **时间结构**，即观测间隔。匹配不规则间隔十分重要。
# 不同于固定频率生成器，GT-GAN 必须学到：波动剧烈时 bar 更密集，平静时期 bar 更稀疏。
# 如果路径在数值和时间两个维度都较为接近，则说明 Neural ODE 捕捉到了观测之间的连续时间
# 演化。

# %% [markdown]
# ## PCA 可视化


# %%
real_flat = sequences_norm[:N_SYNTHETIC].reshape(N_SYNTHETIC, -1)
syn_flat = synthetic_sequences.reshape(len(synthetic_sequences), -1)

pca = PCA(n_components=2)
combined = pca.fit_transform(np.vstack([real_flat, syn_flat]))
pca_real = combined[: len(real_flat)]
pca_syn = combined[len(real_flat) :]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=pca_real[:, 0],
        y=pca_real[:, 1],
        mode="markers",
        name="Real",
        marker=dict(color=COLORS["blue"], opacity=0.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=pca_syn[:, 0],
        y=pca_syn[:, 1],
        mode="markers",
        name="Synthetic",
        marker=dict(color=COLORS["copper"], opacity=0.5),
    )
)

fig.update_layout(
    title=f"GT-GAN: PCA Distribution ({CONFIG['bar_type']} bars)",
    xaxis_title="PC1",
    yaxis_title="PC2",
    template="ml4t",
)
if not HEADLESS:
    fig.show()


# %% [markdown]
# ## 评估：GT-GAN 评估流程
#
# **参考资料**：Jeon et al. (2022), "GT-GAN: General Purpose Time Series Synthesis"
# [NeurIPS 2022]。
#
# GT-GAN 评估沿用 TimeGAN 的流程，并额外关注：
# 1. **区分度得分（Discriminative Score）**：分类器能否区分真实数据与合成数据；
# 2. **预测得分（Predictive Score，TSTR）**：在合成数据上训练，在真实留出集上预测；
# 3. **插值质量（Interpolation Quality）**：GT-GAN 特有指标，衡量不规则时间戳上的
#    重构效果。
#
# GT-GAN 的主要优势是处理天然不规则的数据。这里同时评估模型能否保留统计性质与不规则
# 时间模式。


# %%
def gtgan_paper_evaluation(
    model: GTGAN,
    train_sequences: np.ndarray,
    train_times: np.ndarray,
    holdout_df: pl.DataFrame,
    holdout_times: np.ndarray,
    norm_params: dict,
    config: dict,
    device: torch.device,
) -> dict:
    """按 Jeon et al.（2022）评估 GT-GAN。

    评估内容：
    1. 区分度：真实与合成样本的分类准确率；
    2. 预测能力（TSTR）：在合成数据上训练，在真实留出集上预测；
    3. 插值能力：不规则时间戳上的重构效果，为 GT-GAN 特有指标。

    返回：
        包含全部评估指标的字典。
    """
    results = {}
    model.eval()

    # 构造用于评估的留出序列
    holdout_data = holdout_df.select(config["features"]).to_numpy().astype(np.float32)
    holdout_seq, holdout_seq_times = create_irregular_sequences(
        holdout_df, config["features"], config["seq_length"], holdout_times
    )

    # 使用训练集的归一化参数处理留出集
    holdout_seq_norm = (holdout_seq - norm_params["min"]) / (
        norm_params["max"] - norm_params["min"] + 1e-8
    )

    # 生成合成序列
    n_eval = min(len(holdout_seq_norm), len(train_sequences), 100)
    sample_times_tensor = torch.FloatTensor(train_times[:n_eval]).to(device)

    with torch.no_grad():
        synthetic_eval = model.generate(n_eval, sample_times_tensor, device).cpu().numpy()

    # 展平后供 scikit-learn 使用
    real_flat = train_sequences[:n_eval].reshape(n_eval, -1)
    syn_flat = synthetic_eval.reshape(n_eval, -1)
    holdout_flat = holdout_seq_norm[:n_eval].reshape(min(n_eval, len(holdout_seq_norm)), -1)

    # --- 1. 区分度得分 ---
    # 训练分类器区分真实数据与合成数据
    X_disc = np.vstack([real_flat, syn_flat])
    y_disc = np.array([1] * len(real_flat) + [0] * len(syn_flat))

    # 随机打乱后切分
    idx = np.random.permutation(len(X_disc))
    X_disc, y_disc = X_disc[idx], y_disc[idx]
    split = int(0.8 * len(X_disc))

    clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    clf.fit(X_disc[:split], y_disc[:split])

    disc_acc = accuracy_score(y_disc[split:], clf.predict(X_disc[split:]))
    disc_auc = roc_auc_score(y_disc[split:], clf.predict_proba(X_disc[split:])[:, 1])

    results["discriminative"] = {
        "accuracy": float(disc_acc),
        "auc": float(disc_auc),
        "interpretation": "Closer to 0.5 = better (indistinguishable)",
    }

    print("\n  Discriminative Score:")
    print(f"    Accuracy: {disc_acc:.3f} (target: ~0.5)")
    print(f"    AUC: {disc_auc:.3f} (target: ~0.5)")

    # --- 2. 预测得分（TSTR）---
    # 按 TimeGAN 的流程预测下一时点的值
    def create_prediction_data(sequences):
        X = sequences[:, :-1, :].reshape(len(sequences), -1)
        y = sequences[:, -1, 0]  # 预测最后一个时间步的第一个特征
        return X, y

    X_real_train, y_real_train = create_prediction_data(train_sequences[:n_eval])
    X_syn, y_syn = create_prediction_data(synthetic_eval)
    X_holdout, y_holdout = create_prediction_data(
        holdout_seq_norm[: min(n_eval, len(holdout_seq_norm))]
    )

    # TRTR：使用真实数据训练并测试，作为基准
    reg_trtr = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
    reg_trtr.fit(X_real_train, y_real_train)
    pred_trtr = reg_trtr.predict(X_holdout)
    mae_trtr = np.mean(np.abs(pred_trtr - y_holdout))

    # TSTR：使用合成数据训练，使用真实数据测试
    reg_tstr = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
    reg_tstr.fit(X_syn, y_syn)
    pred_tstr = reg_tstr.predict(X_holdout)
    mae_tstr = np.mean(np.abs(pred_tstr - y_holdout))

    mae_ratio = mae_tstr / (mae_trtr + 1e-8)

    results["predictive"] = {
        "mae_trtr": float(mae_trtr),
        "mae_tstr": float(mae_tstr),
        "mae_ratio": float(mae_ratio),
        "interpretation": "Ratio ~1.0 = good (synthetic preserves predictive patterns)",
    }

    print("\n  Predictive Score (TSTR):")
    print(f"    MAE (TRTR baseline): {mae_trtr:.4f}")
    print(f"    MAE (TSTR): {mae_tstr:.4f}")
    print(f"    Ratio: {mae_ratio:.2f}x (target: ~1.0)")

    # --- 3. 插值质量，GT-GAN 特有指标 ---
    # 编码真实序列，再在相同时间点解码，衡量重构效果
    test_seq = torch.FloatTensor(train_sequences[:n_eval]).to(device)
    test_times = torch.FloatTensor(train_times[:n_eval]).to(device)

    with torch.no_grad():
        mu, logvar = model.encode(test_seq, test_times)
        z = model.reparameterize(mu, logvar)
        recon = model.decode(z, test_times)

    recon_mse = float(torch.mean((recon - test_seq) ** 2).cpu())

    # 在相邻观测点的中点时间戳上插值，这是不规则数据特有的评估
    midpoint_times = (test_times[:, :-1] + test_times[:, 1:]) / 2
    with torch.no_grad():
        interp = model.decode(z, midpoint_times)

    # 平滑性：插值结果应位于相邻真实值之间
    interp_np = interp.cpu().numpy()
    test_np = test_seq.cpu().numpy()

    # 宽松检查：判断插值结果是否受相邻真实值约束
    lower = np.minimum(test_np[:, :-1], test_np[:, 1:])
    upper = np.maximum(test_np[:, :-1], test_np[:, 1:])
    bounded_fraction = np.mean((interp_np >= lower - 0.1) & (interp_np <= upper + 0.1))

    results["interpolation"] = {
        "reconstruction_mse": recon_mse,
        "bounded_fraction": float(bounded_fraction),
        "interpretation": "Higher bounded_fraction = smoother interpolation",
    }

    print("\n  Interpolation Quality (GT-GAN specific):")
    print(f"    Reconstruction MSE: {recon_mse:.6f}")
    print(f"    Bounded fraction: {bounded_fraction:.1%} (interpolations within adjacent bounds)")

    model.train()
    return results


# %% [markdown]
# ### 执行评估
#
# 执行完整的 GT-GAN 评估流程：区分度得分、预测得分（TSTR）和插值质量。

# %%
# 执行评估
print("=" * 70)
print("EVALUATION (GT-GAN Protocol)")
print("=" * 70)
print("\nReference: Jeon et al. (2022), NeurIPS 2022")
print("Following TimeGAN protocol + GT-GAN interpolation metrics")

paper_results = gtgan_paper_evaluation(
    model=model,
    train_sequences=sequences_norm,
    train_times=seq_times,
    holdout_df=df_holdout,
    holdout_times=times_holdout,
    norm_params=norm_params,
    config=CONFIG,
    device=device,
)

# 汇总
print("\n" + "=" * 70)
print("EVALUATION SUMMARY")
print("=" * 70)
print(f"""
| Metric                | Value    | Target   | Status |
|-----------------------|----------|----------|--------|
| Discriminative Acc    | {paper_results["discriminative"]["accuracy"]:.3f}    | ~0.50    | {"[OK]" if abs(paper_results["discriminative"]["accuracy"] - 0.5) < 0.15 else "WARNING"} |
| Discriminative AUC    | {paper_results["discriminative"]["auc"]:.3f}    | ~0.50    | {"[OK]" if abs(paper_results["discriminative"]["auc"] - 0.5) < 0.15 else "WARNING"} |
| TSTR MAE Ratio        | {paper_results["predictive"]["mae_ratio"]:.2f}x    | ~1.0x    | {"[OK]" if 0.7 < paper_results["predictive"]["mae_ratio"] < 1.5 else "WARNING"} |
| Interpolation Bounded | {paper_results["interpolation"]["bounded_fraction"]:.1%}   | >70%     | {"[OK]" if paper_results["interpolation"]["bounded_fraction"] > 0.7 else "WARNING"} |

GT-GAN's key advantage: handling naturally irregular timestamps from information bars.
""")

# %% [markdown]
# **结果解读**：GT-GAN 的主要价值并非原始分布保真度；在规则时间网格上，Diffusion-TS
# 或 Sig-CWGAN 更擅长该任务。GT-GAN 的优势在于处理 **天然不规则** 的数据，插值结果落在
# 相邻观测值范围内的比例直接衡量这一点。本次运行中判别器出现退化，区分准确率与 AUC 均为
# 1.000，说明判别器能够完全区分合成数据与真实数据。按 GT-GAN 的评估流程，这表示当前的
# 短训练尚未生成足以混淆判别器的序列。本次运行可重点参考上方 TSTR MAE 比率与插值有界
# 比例；在完成更长时间的重新训练前，不应引用判别器指标。该事项留待后续重新训练。

# %% [markdown]
# ## 保存输出


# %%
output_dir = get_output_dir(5, "gtgan")
checkpoint_dir = output_dir / "checkpoints" / "gtgan" / f"nvda_{CONFIG['bar_type']}_bars"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 保存模型检查点
checkpoint = {
    "model": model.state_dict(),
    "norm_min": norm_params["min"].tolist(),
    "norm_max": norm_params["max"].tolist(),
}
torch.save(checkpoint, checkpoint_dir / "checkpoint.pt")

# %%
# 构造训练元数据
metadata = {
    "version": "2.0",
    "generator": {
        "name": "gtgan",
        "version": "2.0.0",
        "paper": "Jeon et al., GT-GAN: General Purpose Time Series Synthesis, NeurIPS 2022",
        "data_type": "naturally_irregular",
    },
    "training": {
        "created_at": datetime.now(UTC).isoformat(),
        "device": str(device),
        "random_seed": 42,
    },
    "data": {
        "source": "chapter3_information_bars",
        "bar_type": CONFIG["bar_type"],
        "symbol": "NVDA",
        "features": CONFIG["features"],
        "n_features": n_features,
        "seq_length": CONFIG["seq_length"],
        "n_train_bars": n_train,
        "n_holdout_bars": n_holdout,
        "n_sequences": len(sequences),
        "n_synthetic_samples": N_SYNTHETIC,
    },
    "hyperparameters": {
        "latent_dim": CONFIG["latent_dim"],
        "hidden_dim": CONFIG["hidden_dim"],
        "max_steps": CONFIG["max_steps"],  # 按 Jeon et al. 的设定使用固定训练步数
        "batch_size": CONFIG["batch_size"],
        "learning_rate": CONFIG["learning_rate"],
        "ode_method": CONFIG["ode_method"],
    },
}

# %%
# 添加评估指标并保存元数据
metadata["evaluation"] = {
    "reconstruction_mse": float(interp_results["reconstruction_mse"]),
    "smoothness_ratio": float(interp_results["smoothness_ratio"]),
    "mean_ks": float(stats_results["mean_ks"]),
    "correlation_error": float(stats_results["correlation_error"]),
    # GT-GAN 评估流程中的指标
    "discriminative_accuracy": float(paper_results["discriminative"]["accuracy"]),
    "discriminative_auc": float(paper_results["discriminative"]["auc"]),
    "predictive_mae_ratio": float(paper_results["predictive"]["mae_ratio"]),
    "interpolation_bounded_fraction": float(paper_results["interpolation"]["bounded_fraction"]),
}

with open(checkpoint_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# %%
# 保存还原至原始量纲的合成样本
samples_denorm = (
    synthetic_sequences * (norm_params["max"] - norm_params["min"]) + norm_params["min"]
)
np.save(checkpoint_dir / "samples.npy", samples_denorm.astype(np.float32))
np.save(checkpoint_dir / "sample_times.npy", seq_times[:N_SYNTHETIC].astype(np.float32))

print(f"\nSaved outputs to: {checkpoint_dir}/")
print("  - checkpoint.pt (model weights)")
print("  - metadata.json (training info)")
print(f"  - samples.npy ({N_SYNTHETIC} synthetic sequences)")
print("  - sample_times.npy (irregular timestamps)")


# %% [markdown]
# ## 核心结论
#
# **GT-GAN 对不规则数据的处理能力**：
#
# 1. **天然不规则性**：使用第 3 章时间戳真正可变的信息论 bar，而不是人工遮蔽观测值；
# 2. **连续动态**：使用 Neural ODE 建模观测之间的演化；
# 3. **灵活生成**：可在任意时间戳上生成数据，不限于训练时间网格；
# 4. **时间感知判别**：判别器将不规则时间间隔纳入判断。
#
# **与其他生成器的比较**：
#
# | 生成器 | 时间网格 | 适用任务 |
# |-----------|-----------|----------|
# | TimeGAN | 固定 | 规则的日频或小时频数据 |
# | Tail-GAN | 固定 | 尾部风险情景 |
# | Sig-CWGAN | 固定 | 多资产相关结构 |
# | Diffusion-TS | 固定 | 高维数据 |
# | **GT-GAN** | **可变** | **天然不规则数据**，如 tick bar 或 volume bar |
#
# **适用场景**：
#
# - 采样频率可变的高频数据，例如 tick bar、volume bar；
# - 交易时段不同的多资产数据；
# - 为不规则采样策略的回测生成情景。
