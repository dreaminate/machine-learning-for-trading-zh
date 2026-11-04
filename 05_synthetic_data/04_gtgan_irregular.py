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
# <a id="chapter-5-gt-gan---neural-odes-for-irregular-time-series"></a>
#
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
# **书籍对应章节**：第 5 章第 5.5 节（金融时间序列生成对抗网络）将 GT-GAN 作为用于不规则观测的
# GAN 与连续时间生成器的混合方法。
#
# **先修条件**：熟悉 GAN（`01_timegan_pytorch.py`）和第 3 章的 Bar 数据。
#
# <a id="key-innovation-genuine-irregularity"></a>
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
# <a id="neural-odes-the-key-innovation"></a>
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
# <a id="model-architecture-simplified-gt-gan"></a>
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
# <a id="references"></a>
#
# ## 参考资料
#
# - **GT-GAN 论文**：Jeon et al. (2022). "GT-GAN: General Purpose Time Series
#   Synthesis with Generative Adversarial Networks." NeurIPS 2022.
# - **Neural ODE**：Chen et al. (2018). "Neural Ordinary Differential Equations."
# - **信息论 Bar**：López de Prado（2018）。"Advances in Financial Machine Learning."
#
# ---
#
# <a id="warning-important-data-source-requirement"></a>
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
# <a id="what-this-run-reports"></a>
#
# ### 本次运行报告的指标
#
# 下方评估单元会打印三个数值，反映本次运行情况：自编码器往返重构的 MSE、与真实边际分布比较的 KS 统计量，以及
# ODE 插值相对于真实 Bar 的平滑度比率。本次训练只在较小样本上短暂运行，因此应将这些数值视为模型架构的演示结果，
# 而不是模型可达到的质量水平。
#
# ---
#
# <a id="per-sample-time-integration"></a>
#
# ## 逐样本时间积分
#
# `ode_method` 从两种固定步长求解器中选择一种；二者都会按批次中每行自身的时间间隔推进该行：
#
# - **Euler**：每步求值一次，`h_new = h + dt * f(h)`。
# - **RK4**：每步求值四次，并按 `h + (dt / 6)(k1 + 2 k2 + 2 k3 + k4)` 合并。
#
# 两个漂移网络都不以时间作为输入，因此每一步只取决于时间间隔的长度；一列 `dt` 值就足以让每行采用自己的步长。下方的 `ode_evolve` 正是这样实现的。生成器的整个批次确实共用一个时间跨度，因此仍使用 `torchdiffeq.odeint`；它为批量初始状态接受单个时间网格，不能用于各行时间间隔不同的情形。
#
# 自适应求解器需要逐样本控制步长。GT-GAN 论文为此使用了 `torchode`（Lienen & Günnemann，2022），但它依赖的 `torchtyping` 与当前 PyTorch 不兼容，因此配置单元格会拒绝上述两种方法以外的任何方法。
#
# **参考资料**：Lienen, M. & Günnemann, S. (2022). "torchode: A Parallel ODE
# Solver for PyTorch." https://arxiv.org/abs/2210.12375

# %%
"""受 GT-GAN 启发的 Neural ODE/GRU 不规则时间序列生成器。"""

import hashlib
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchdiffeq import odeint
from tqdm import tqdm

from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% [markdown]
# <a id="gt-gan-architecture"></a>
#
# ## GT-GAN 架构
#
# GT-GAN 使用 Neural ODE 处理具有真实不规则性的连续时间动力学。与离散 RNN 不同，
# 其隐藏状态连续演化，可在任意时间点查询。
# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "gtgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "gtgan_architecture.jpeg", width=800))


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
ODE_METHOD = "rk4"  # "euler" 或 "rk4"；二者都按各样本自己的 dt 推进一步
N_BARS = 2000  # 第 3 章数据不可用时生成的合成 Bar 数量
RETRAIN = False  # 即使检查点存在也强制重新训练
SEED = 42

# 本 Notebook 用此值判断自编码器往返重构是否表现良好。
# 它用于解读打印出的数值，并非论文报告的指标。
GOOD_RECONSTRUCTION_MSE = 0.01

# 进度条会向 stderr 写入每次刷新内容，而 papermill 会记录所有刷新，因此默认关闭；
# 训练循环会改为按同一间隔向 stdout 打印数值。将其设为 True，
# 可在交互式运行时观察长任务进度。
PROGRESS_BARS = False

# %%
set_global_seeds(SEED)

# %%
# 第 3 章天然不规则 Bar 数据的配置
CONFIG = {
    "bar_type": "dollar",
    "seed": SEED,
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
    # 架构变更时递增此版本号：检查点中没有其他信息说明其权重对应的结构，
    # 因此，只要张量形状匹配，旧权重就会加载。
    # 2.1.0：解码器现在按每条序列自己的时间戳积分。
    "weights_version": "2.2.0",
}

if CONFIG["ode_method"] not in {"euler", "rk4"}:
    raise ValueError(
        f"ode_method must be 'euler' or 'rk4', got {CONFIG['ode_method']!r}. An "
        "adaptive solver would pick its step sizes from one grid for the whole "
        "batch, which is what the irregular timestamps here are meant to avoid."
    )

print(f"GT-GAN: Steps={CONFIG['max_steps']}, ODE={CONFIG['ode_method']}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# %% [markdown]
# <a id="data-chapter-3-information-theoretic-bars"></a>
#
# ## 数据：第 3 章信息驱动 Bar
#
# GT-GAN 的 Neural ODE 架构专门处理**真正不规则的时间戳**。第 3 章的信息驱动 Bar
# 正好满足这一条件：
#
# | Bar 类型 | 触发条件 | 到达间隔 |
# |----------|----------|--------------------|
# | Tick Bar | 每 N 笔成交 | 可变，由活跃度驱动 |
# | 成交量 Bar | 每 V 股成交 | 可变，由流动性驱动 |
# | 成交额 Bar | 每 $D 成交额 | 可变，由成交价值驱动 |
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
# <a id="load-chapter-3-bar-data"></a>
#
# ### 加载第 3 章 Bar 数据
#
# 加载第 3 章市场微观结构 Notebook 生成的信息驱动 Bar。若数据不可用，则使用合成 Bar
# 作为回退数据。


# %%
def load_chapter3_bars(bar_type: str = "dollar") -> pl.DataFrame:
    """从第 3 章输出中加载信息驱动 Bar。

    参数：
        bar_type: 'tick'、'volume' 或 'dollar'。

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
# <a id="compute-inter-arrival-times"></a>
#
# ### 计算到达间隔
#
# 将 Bar 时间戳归一化到 [0,1] 区间，供 ODE 积分使用。Bar 之间的可变间隔
# 是 GT-GAN Neural ODE 所利用的关键信号。


# %%
def compute_inter_arrival_times(df: pl.DataFrame) -> np.ndarray:
    """根据 Bar 时间戳计算归一化到达间隔。

    返回位于 [0,1] 区间的时间，用于 ODE 积分。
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
# <a id="create-irregular-sequences"></a>
#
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
        sequences: 形状为 (n_seq, seq_length, n_features) 的数组；
        seq_times: 形状为 (n_seq, seq_length) 的数组，记录各序列的归一化时间。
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
# <a id="prepare-training-data"></a>
#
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

# CONFIG 记录特征和窗口设置，但不记录这些窗口来自哪些 Bar；第 3 章运行后会使用真实 Bar，
# 未运行时则会使用合成回退数据。通过对 Bar 计算摘要，才能区分这两种运行情况。
_data_digest = hashlib.sha256(np.ascontiguousarray(sequences))
_data_digest.update(np.ascontiguousarray(seq_times))
CONFIG["data_digest"] = _data_digest.hexdigest()[:16]


# %% [markdown]
# <a id="neural-ode-components"></a>
#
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
# <a id="odefunc-dynamics-network"></a>
#
# ### ODEFunc：动力学网络
#
# 定义 `torchdiffeq` 使用的导数 $dh/dt = f_\theta(h)$。该函数控制潜在状态随时间连续演化，
# 是模型的核心动力学。


# %%
class ODEFunc(nn.Module):
    """定义 ODE 动态的神经网络：dh/dt = f(h, t)。

    这是潜在空间中的“物理规律”，决定状态如何随时间演化。
    """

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
        """计算导数 dh/dt，符合 torchdiffeq 接口。"""
        return self.net(h)


# %% [markdown]
# <a id="advancing-a-batch-by-its-own-inter-arrival-times"></a>
#
# ### 按各自的到达间隔推进批次
#
# `torchdiffeq.odeint` 为整个批次使用同一条时间网格，因此观测时间不同的序列必须先压缩到一条网格才能传入。
# 但这种压缩会丢掉不规则时间戳所承载的信息，所以这里改为为每行分别传入一个 `dt`。两个漂移网络都不接收时间 $t$，
# 因而可以明确定义逐行步长：在一个区间内，状态变化取决于区间宽度，而不取决于区间在时间轴上的位置。


# %%
def ode_evolve(func: nn.Module, h: torch.Tensor, dt: torch.Tensor, method: str) -> torch.Tensor:
    """
    按每行对应的 ``dt`` 推进 ``h``。

    参数：
        func: 签名为 ``(t, y)`` 的漂移网络；必须忽略 ``t``；
        h: 状态，形状为 (batch, hidden_dim)；
        dt: 每行的步长，形状为 (batch,)；
        method: "euler"（每步计算一次导数）或 "rk4"（每步计算四次）。

    返回：
        推进一步后的状态，形状与 ``h`` 相同。
    """
    dt = dt.unsqueeze(-1)
    zero = torch.zeros((), device=h.device)

    if method == "euler":
        return h + dt * func(zero, h)

    k1 = func(zero, h)
    k2 = func(zero, h + 0.5 * dt * k1)
    k3 = func(zero, h + 0.5 * dt * k2)
    k4 = func(zero, h + dt * k3)
    return h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# %% [markdown]
# <a id="gru-ode-cell-continuous-time-gru"></a>
#
# ### GRU-ODE 单元：连续时间 GRU
#
# 该单元组合观测时点上的离散 GRU 更新与两次观测之间的连续 ODE 演化。每个样本的隐藏
# 状态按各自的到达间隔演化，不做批次平均。
# 方法基于 De Brouwer et al.（2019）。


# %%
class GRUODECell(nn.Module):
    """GRU-ODE：可逐样本处理 dt 的连续时间 GRU。

    观测到达时，使用 GRU 门更新隐藏状态。两次观测之间，使用 ``ode_evolve`` 演化状态，
    使每个样本按自身的到达间隔推进。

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
        self.ode_func = ODEFunc(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        dt_per_sample: torch.Tensor,
    ) -> torch.Tensor:
        """处理一个时间步：先做 ODE 演化，再做 GRU 更新。

        参数：
            x: 形状为 (batch, input_dim) 的观测；
            h: 形状为 (batch, hidden_dim) 的前一期隐藏状态；
            dt_per_sample: 每个样本距上一步的时间，形状为 (batch,)。

        返回：
            更新后的隐藏状态。
        """
        # 若某行的 dt 为零，则该行保持原状，因为该步计算中的每一项
        # 都乘有 dt。
        h = ode_evolve(self.ode_func, h, dt_per_sample, self.ode_method)

        # 在观测时点做 GRU 更新
        combined = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.W_z(combined))
        r = torch.sigmoid(self.W_r(combined))
        h_tilde = torch.tanh(self.W_h(torch.cat([x, r * h], dim=1)))
        h_new = (1 - z) * h + z * h_tilde

        return h_new


# %% [markdown]
# <a id="encoder-and-decoder"></a>
#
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
            x: 形状为 (batch, seq_len, input_dim) 的观测；
            times: 形状为 (batch, seq_len) 的观测时间。

        返回：
            mu, logvar：潜在分布参数。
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
# <a id="ode-decoder"></a>
#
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
            z: 形状为 (batch, latent_dim) 的潜在编码；
            times: 形状为 (batch, n_times) 的查询时间。

        返回：
            形状为 (batch, n_times, output_dim) 的观测。
        """
        h = torch.tanh(self.fc_init(z))

        # 每行都从固定的 0 起点沿自己的查询时间积分；
        # create_irregular_sequences 将每个窗口的起始时间设在此处。若改用首个查询时刻作为锚点，
        # 在中点解码的结果就无法与观测值直接比较。
        prev = torch.zeros_like(times[:, 0])

        states = []
        for k in range(times.shape[1]):
            dt = torch.clamp(times[:, k] - prev, min=0.0)
            h = ode_evolve(self.ode_func, h, dt, self.ode_method)
            states.append(h)
            prev = times[:, k]

        return self.fc_out(torch.stack(states, dim=1))


# %% [markdown]
# <a id="generator-and-discriminator"></a>
#
# ## 生成器与判别器
#
# GAN 组件在潜在空间中运行。生成器通过 Neural ODE 将噪声映射为潜在编码；判别器使用
# 相同的 GRU-ODE 架构，将序列判定为真实或合成。

# %% [markdown]
# <a id="ode-generator"></a>
#
# ### ODE 生成器
#
# Neural ODE 演化初始状态，将随机噪声映射为潜在编码。ODE 轨迹相当于学习得到的
# 非线性变换。


# %%
class ODEGenerator(nn.Module):
    """使用 Neural ODE 从噪声生成潜在轨迹。"""

    def __init__(self, noise_dim: int, latent_dim: int, hidden_dim: int, ode_method: str = "euler"):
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
# <a id="ode-discriminator"></a>
#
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
# <a id="gt-gan-model"></a>
#
# ## GT-GAN 模型


# %%
class GTGAN(nn.Module):
    """面向不规则时间戳序列、受 GT-GAN 启发的模型。

    与 TimeGAN 的主要区别是显式建模观测之间可变的 dt。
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


# %% [markdown]
# <a id="reusing-a-checkpoint-and-when-not-to"></a>
#
# ### 复用检查点，以及何时不应复用
#
# 训练成本高，因此只有检查点与当前设置匹配时才加载。关键在于如何判定匹配。下方的 `CHECKPOINT_IDENTITY` 列出所有会改变
# 权重的设置，包括 `data_digest`，因为 `CONFIG` 记录了特征与窗口，却没有记录这些窗口取自哪些 Bar。
#
# 在读者最可能采用的运行路径中，数据摘要尤其重要。若没有第 3 章的输出，本 Notebook 会回退到合成 Bar：第一次运行在回退数据
# 上训练；第 3 章运行后再次启动，则会使用真实 Bar。若不检查数据摘要，第二次运行就会加载基于合成数据训练的权重，并沿用检查点中的
# 缩放器；但上方的 `sequences_norm` 已根据新 Bar 重新缩放，导致留出集对照与训练数据采用不同尺度。数据摘要不匹配时重新训练，
# 才能保持两者一致。


# %%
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
_saved = (
    torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    if CHECKPOINT_PATH.exists() and not RETRAIN
    else None
)
if _saved is not None and "history" not in _saved:
    print(
        f"\nCheckpoint at {CHECKPOINT_PATH} predates loss-history saving; retraining so "
        "the training-progress section has its figure."
    )
    _saved = None

# 以下每项配置都会改变权重，因此在不同设置下拟合的检查点不是本次运行的模型。
# 其中几项通过 papermill 暴露为参数；如果不做此检查，只要张量形状仍匹配，
# 使用第二组参数运行时就会加载第一组参数训练出的权重。
CHECKPOINT_IDENTITY = (
    "seq_length",
    "features",
    "latent_dim",
    "hidden_dim",
    "ode_hidden",
    "max_steps",
    "batch_size",
    "learning_rate",
    "ode_method",
    "holdout_fraction",
    "weights_version",
    "data_digest",
    "seed",
)
if _saved is not None:
    saved_config = _saved.get("config", {})
    mismatched = {
        key: (saved_config.get(key), CONFIG[key])
        for key in CHECKPOINT_IDENTITY
        if saved_config.get(key) != CONFIG[key]
    }
    if mismatched:
        print(f"\nCheckpoint at {CHECKPOINT_PATH} was fitted under different settings:")
        for key, (was, now) in mismatched.items():
            print(f"  {key}: checkpoint {was!r}, this run {now!r}")
        print("Retraining.")
        _saved = None
if _saved is not None:
    print(f"\nLoading checkpoint from: {CHECKPOINT_PATH}")
    checkpoint = _saved
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.decoder.load_state_dict(checkpoint["decoder"])
    model.generator.load_state_dict(checkpoint["generator"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    norm_params = {
        "min": np.array(checkpoint["scaler"]["min"]),
        "max": np.array(checkpoint["scaler"]["max"]),
    }
    training_losses = checkpoint["history"]
    print("Checkpoint loaded successfully - skipping training")
    SKIP_TRAINING = True
else:
    if RETRAIN:
        print("\nRETRAIN=True: Training from scratch")
    else:
        print(f"\nNo checkpoint found at: {CHECKPOINT_PATH}")
        print("Training from scratch...")


# %% [markdown]
# <a id="training-loop"></a>
#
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
    pbar = tqdm(
        range(total_steps), desc=f"Training ({total_steps} steps)", disable=not PROGRESS_BARS
    )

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
            report = {
                "Recon": f"{recon_loss.item():.4f}",
                "D_real": f"{loss_d_real.item():.3f}",
                "G": f"{loss_g.item():.3f}",
            }
            pbar.set_postfix(report)
            # set_postfix 只会显示在进度条中；因此关闭进度条时，
            # 同样的数值会改为输出到 stdout，并出现在渲染结果中。
            if not PROGRESS_BARS:
                fields = "  ".join(f"{k}: {v}" for k, v in report.items())
                print(f"  Step {step}/{total_steps}  {fields}", flush=True)

    print("Training complete!")
    return losses


# %% [markdown]
# <a id="run-training"></a>
#
# ### 执行训练
#
# 执行按更新步数进行的训练，并按固定间隔记录进度。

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
    # 训练进度图会绘制这些记录。若不保存，加载检查点时该部分就不会生成图。
        "history": training_losses,
    }
    torch.save(checkpoint_data, CHECKPOINT_PATH)
    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")


# %% [markdown]
# <a id="training-progress"></a>
#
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
    show_plotly_with_alt(
        fig,
        "Two panels of GT-GAN training curves against step. The left panel shows the "
        "reconstruction loss dropping steeply over the first few hundred steps and "
        "then running flat near zero. The right panel shows the discriminator's losses "
        "on real and on fake sequences together with the generator loss; all three "
        "spike against one another in bursts through roughly the first half of training "
        "and then settle onto a common flat level that holds to the end.",
    )

# %% [markdown]
# **解读**：重构损失应稳步下降，这表示自编码器学会了通过 ODE 瓶颈压缩并重构不规则序列。对抗损失（真实样本判别器、合成样本
# 判别器、生成器）应上下波动并大致平衡；如果判别器占优（判别器损失接近 0），生成器就得不到有效梯度。下方会将重构 MSE 与
# `GOOD_RECONSTRUCTION_MSE` 比较；若低于该阈值，说明 GAN 组件正在细化自编码器已经学会逆映射的潜在空间。

# %% [markdown]
# <a id="generate-synthetic-irregular-sequences"></a>
#
# ## 生成不规则合成序列
#
# 训练会抽取随机数，而加载检查点不会，因此两条路径到达此处时的 torch RNG 状态不同。这样，输入生成器的潜在噪声以及评估流程内的
# 初始化都会不同：即使模型、数据和随机种子相同，报告的分数也可能不同。这一点经过实际测量，并非假设：重新设定随机种子之前，
# 训练路径与加载路径使用同一组权重，却得到了不同的 TSTR 比率。此处重新设种可使它们一致。

# %%
set_global_seeds(SEED)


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


# %% [markdown]
# <a id="choosing-the-sequences-to-evaluate-against"></a>
#
# ### 选择评估时对照的序列
#
# 序列由步长为 1 的滚动窗口构成，因此前 N 个窗口从连续的 N 根 Bar 开始：这是同一段行情的重复窗口，而非 N 个独立样本；
# 一个平静周或剧烈波动周都可能因此代表整个时期。下方所有比较都以随机抽取的 `real_eval` 为基准，合成序列也在这些样本对应的
# 时间网格上生成，以保持配对关系。

# %%
N_SYNTHETIC = min(200, len(sequences_norm))
eval_rng = np.random.default_rng(SEED)
eval_idx = eval_rng.choice(len(sequences_norm), size=N_SYNTHETIC, replace=False)
real_eval = sequences_norm[eval_idx]
sample_times = torch.FloatTensor(seq_times[eval_idx]).to(device)
synthetic_sequences = generate_synthetic(model, N_SYNTHETIC, sample_times, device)

print(f"\nGenerated {len(synthetic_sequences)} synthetic sequences")
print(f"Shape: {synthetic_sequences.shape}")


# %% [markdown]
# <a id="evaluation"></a>
#
# ## 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：使用 PCA 与 t-SNE 做可视化比较
#
# 将真实序列与合成序列投影到二维空间，判断生成器是否覆盖数据流形中的相同区域。

# %%
fig = plot_fidelity_comparison(
    real_eval,
    synthetic_sequences,
    title="GT-GAN: Real vs Synthetic Distribution",
    n_samples=min(200, N_SYNTHETIC),
    flatten_method="flatten",  # 展平后比较不规则序列
)
show_with_alt(
    fig,
    "Two scatter panels of the same flattened sequences, PCA on the left and t-SNE on "
    "the right, each overlaying real points and synthetic ones. In both panels the "
    "synthetic points lie along a narrow band while the real points fall away from it. "
    "In the PCA panel the band is horizontal, at one height and covering part of the "
    "first component's range, with the real points scattered across the whole panel. In "
    "the t-SNE panel it is a diagonal band falling from left to right, and the real "
    "points form separate clusters above and to the left of it and one cluster above "
    "its right end; almost none sit below it.",
)

# %% [markdown]
# **解读**：两组点云覆盖的区域不同。在两个面板中，合成序列都投影成一条较窄的带状区域，而真实序列落在其他位置；
# 这正是生成器产生的一组相似序列在投影中的表现。两个面板都不是定量测量：二维投影可能把模型无法区分的集合分开，
# 也可能隐藏模型很容易发现的差异。Notebook 后续报告的区分度得分才是对同一问题的量化结果；紧接其后的插值部分回答的是另一个问题——
# 解码器能否在未提供的时间点返回合理数值。

# %% [markdown]
# <a id="interpolation-at-arbitrary-timestamps"></a>
#
# ### 在任意时间戳上插值
#
# GT-GAN 的关键能力是可以在任意时间戳上查询模型，而不限于已观测时间点。


# %%
def evaluate_interpolation(
    model: GTGAN,
    sequences: np.ndarray,
    times: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> dict:
    """评估模型在任意时间戳上的插值能力。

    先编码一条序列，再在以下时间点解码：
    1. 原始时间戳，用于重构；
    2. 相邻观测点的中点时间戳，用于插值。
    """
    model.eval()

    n_test = min(50, len(sequences))
    test_idx = rng.choice(len(sequences), size=n_test, replace=False)
    test_seq = torch.FloatTensor(sequences[test_idx]).to(device)
    test_time = torch.FloatTensor(times[test_idx]).to(device)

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


interp_results = evaluate_interpolation(model, sequences_norm, seq_times, device, eval_rng)

print("\n=== Interpolation Evaluation ===")
recon = interp_results["reconstruction_mse"]
print(f"Reconstruction MSE: {recon:.6f}")
print(
    f"  {'clears' if recon < GOOD_RECONSTRUCTION_MSE else 'above'} the "
    f"GOOD_RECONSTRUCTION_MSE bar of {GOOD_RECONSTRUCTION_MSE}"
)
print(f"Interpolation smoothness: {interp_results['interpolation_smoothness']:.6f}")
print(f"Real data smoothness: {interp_results['real_smoothness']:.6f}")
print(f"Smoothness ratio (interp/real): {interp_results['smoothness_ratio']:.2f}")

# %% [markdown]
# **解读**：平滑度比率接近 1，表示基于 ODE 的插值在相邻步骤之间的变化幅度与真实数据大致相当，说明模型学到了连续动态，
# 而不是简单平均相邻点。比率远低于 1 表示过度平滑，说明 ODE 过于僵硬，无法跟随数据；比率高于 1 则表示插值噪声较大。
# 重构 MSE 衡量编码再解码后对输入的还原程度；上方同时打印该值及其对照阈值。

# %% [markdown]
# <a id="statistical-comparison"></a>
#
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


stats_results = evaluate_statistics(real_eval, synthetic_sequences)

print("\n=== Statistical Evaluation ===")
print(f"Mean KS statistic: {stats_results['mean_ks']:.4f}")
print(f"Max KS statistic: {stats_results['max_ks']:.4f}")
print(f"Correlation error: {stats_results['correlation_error']:.4f}")

# %% [markdown]
# **解读**：KS 统计量衡量分布差异，取值从 0（分布相同）到 1（分布完全分离）。中等数值常见于小样本生成模型，
# 表示分布只得到部分匹配。只用几百根 Bar 训练时，较高的 KS 值并不单独说明模型失败；它也反映了较短的不规则序列所含的
# 分布结构有限。相关性误差则衡量跨特征协方差保留得如何。

# %% [markdown]
# <a id="visualization-real-vs-synthetic-with-irregular-timestamps"></a>
#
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
    # x 轴零线使用模板中的藏蓝色，与真实序列同色；若在绘图区内显示为竖线，
    # 容易被误读为数据。
    fig.update_xaxes(zeroline=False)

    return fig


    # `synthetic_sequences[i]` 是在 `eval_idx[i]` 对应的时间网格上生成的，因此必须用同一个索引
    # 同时选取真实窗口及其时间戳。
sample_idx = 0
fig = plot_irregular_sequences(
    real_eval[sample_idx],
    seq_times[eval_idx[sample_idx]],
    synthetic_sequences[sample_idx],
)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a time axis and a vertical scale, both plotted at the "
    "same irregular observation times so their markers line up column for column. The "
    "upper panel is one real window of the close feature, a walk that reverses "
    "direction repeatedly within a narrow band. The lower panel is the synthetic "
    "sequence decoded on that same grid, a smooth curve rising from the first "
    "observation to the last, steeply at first and then flattening, with none of the "
    "reversals above it and covering far more of the shared vertical scale.",
)

# %% [markdown]
# **解读**：两个面板使用相同的观测时间，因为时间网格是传给 `generate_synthetic` 的参数，而不是模型生成的结果。因此，
# 这张图不能说明 GT-GAN 是否复现了信息驱动 Bar 的到达过程：模型收到的是该过程，而不是被要求生成该过程。两个面板比较的是：
# 解码器在收到真实窗口的时间戳后返回的数值，与该窗口的实际取值；两个面板使用相同的纵轴尺度。
#
# 在这个窗口中，两者在路径取值上有所不同：真实序列保持在较窄范围内，并在观测点之间多次反转方向；合成序列则沿共享纵轴上升，
# 几乎贯穿整个尺度，期间没有反转。解码器输出的是 ODE 在查询点之间演化得到的状态；只要拟合的动态是平滑的，输出就会平滑。
# 因此，一个窗口只能提出这个问题，不能给出定论。Notebook 前面的插值部分提供了定量测量：它既在观测时刻解码，也在相邻观测点
# 的中点解码，并将两类结果的平滑度与真实序列并列报告。

# %% [markdown]
# <a id="evaluation-gt-gan-protocol"></a>
#
# ## 评估：GT-GAN 评估流程
#
# **参考资料**：Jeon et al. (2022), "GT-GAN: General Purpose Time Series Synthesis"
# [NeurIPS 2022]。
#
# GT-GAN 评估沿用 TimeGAN 的流程，并额外关注：
# 1. **区分度得分**：分类器能否区分真实数据与合成数据；
# 2. **预测得分（TSTR）**：在合成数据上训练，在真实留出集上预测；
# 3. **插值质量**：GT-GAN 特有指标，衡量不规则时间戳上的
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
    rng: np.random.Generator,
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
    # 为与上方相同的原因进行随机抽样：连续滚动窗口来自同一段行情，
    # 下方每项评分的真实组与合成组都会使用这些切片。
    n_eval = min(len(holdout_seq_norm), len(train_sequences), 100)
    train_idx = rng.choice(len(train_sequences), size=n_eval, replace=False)
    holdout_idx = rng.choice(len(holdout_seq_norm), size=n_eval, replace=False)
    sample_times_tensor = torch.FloatTensor(train_times[train_idx]).to(device)

    with torch.no_grad():
        synthetic_eval = model.generate(n_eval, sample_times_tensor, device).cpu().numpy()

    # 展平数据，供 sklearn 使用
    real_flat = train_sequences[train_idx].reshape(n_eval, -1)
    syn_flat = synthetic_eval.reshape(n_eval, -1)
    holdout_flat = holdout_seq_norm[holdout_idx].reshape(n_eval, -1)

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

    X_real_train, y_real_train = create_prediction_data(train_sequences[train_idx])
    X_syn, y_syn = create_prediction_data(synthetic_eval)
    X_holdout, y_holdout = create_prediction_data(holdout_seq_norm[holdout_idx])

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

    # --- 3. 插值质量（GT-GAN 特有）---
    # 编码真实数据，并在相同时间点解码，以衡量重构效果
    test_seq = torch.FloatTensor(train_sequences[train_idx]).to(device)
    test_times = torch.FloatTensor(train_times[train_idx]).to(device)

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
# <a id="run-evaluation"></a>
#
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
    rng=eval_rng,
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
""")

# %% [markdown]
# **解读**：应结合四行结果阅读，而不是从中挑选一项。区分准确率和 AUC 都达到最大值，说明分类器能够无误地区分合成数据与真实数据：
# 这些序列保留的信息不足以骗过正在寻找差异的模型。TSTR 比率超出评估流程允许的范围，表示在合成序列上训练的预测器在真实数据上的
# 误差，比在真实数据上训练的预测器更大，差距如上方比率所示。这两行表达的不是同一结论：分类器能完美区分两组数据，并不能说明后一组
# 合成数据保留了多少预测结构。
# 有界比例虽然超过阈值，但它检查的内容比名称暗示的更窄。它先编码一个真实窗口，在每对观测时刻的中点解码，再检查该值是否落在相邻两个
# 真实值之间，并在两侧各加入固定容差。该容差大于上方插值部分打印的相邻观测平均间隔，因此通过这个区间的大部分空间来自容差，而不是
# 数据本身。并且，待解码的潜在表示来自真实窗口的编码，所以这一行是这里唯一没有运行生成器的指标。通过的行与未通过的行并不矛盾：
# 它们回答的是不同问题；若为了保留通过的指标而舍弃未通过的指标，就是按照结果挑选指标。
#
# `MAX_STEPS` 设为 2000，这是一次较短的对抗训练；训练进度图显示，三项对抗损失在训练结束前很久就已趋于同一水平并保持平坦。
# 在将这些数值作为 GT-GAN 的性质引用之前，应先延长训练过程。

# %% [markdown]
# <a id="save-outputs"></a>
#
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
        "version": CONFIG["weights_version"],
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
np.save(checkpoint_dir / "sample_times.npy", seq_times[eval_idx].astype(np.float32))

print(f"\nSaved outputs to: {checkpoint_dir}/")
print("  - checkpoint.pt (model weights)")
print("  - metadata.json (training info)")
print(f"  - samples.npy ({N_SYNTHETIC} synthetic sequences)")
print("  - sample_times.npy (irregular timestamps)")


# %% [markdown]
# <a id="key-takeaways"></a>
#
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
