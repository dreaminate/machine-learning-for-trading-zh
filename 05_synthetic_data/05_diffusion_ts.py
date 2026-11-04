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
# <a id="diffusion-ts-interpretable-diffusion-with-conditional-generation"></a>
#
# # Diffusion-TS：可解释扩散模型与条件生成
#
# **第 5 章：合成数据生成**
# **章节对应**：第 5.6 节（金融时间序列扩散模型）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 notebook 使用 PyTorch/CUDA 训练模型。CPU 也可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/05_diffusion_ts.py
# > ```
#
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 notebook 实现 **Diffusion-TS**（Yuan & Qiao，ICLR 2024）。该扩散模型将去噪预测
# 分解为**趋势项**（多项式回归）与**季节项**（Fourier 基函数）两部分。这种可解释结构
# 促使模型将缓慢漂移与周期模式分离，思路类似经典 STL 分解，但整个过程在扩散框架内
# 端到端学习。
#
# 标准扩散模型预测噪声 $\varepsilon$，Diffusion-TS 则直接预测 $x_0$。此外，频域损失对
# 频谱保真度施加正则化，这是保留金融收益率自相关结构的关键。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你应能够：
# - 实现具有**可解释趋势-季节分解**的扩散模型；
# - 使用组合的**时域 + Fourier 频域**损失训练模型；
# - 使用 **DDIM** 快速采样，将生成过程从 500 个反向步骤缩短到 50 个；
# - 在加噪数据上构建**市场状态分类器**，并应用**分类器引导**生成特定市场状态下的合成收益；
# - 评估无条件生成与条件生成的质量。
#
# <a id="cross-references"></a>
#
# ## 前后关联
#
# - **上游**：ETF Universe 数据加载器（`data`）
# - **下游**：用于压力测试的市场状态条件合成数据（第 20 章）
# - **书籍**：第 5.6 节讨论扩散模型与条件生成
# - **相关方法**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)（GAN）、[`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)（GAN）
#
# ---
#
# <a id="from-gans-to-interpretable-diffusion"></a>
#
# ## 从 GAN 到可解释扩散模型
#
# GAN 面临训练不稳定、模式崩溃和可解释性有限等问题。扩散模型以简单的回归目标取代
# 对抗训练，解决前两个问题。Diffusion-TS 进一步将去噪网络的输出分解为含义明确的组件：
#
# $$\hat{x}_0 = \text{Trend}(z) + \text{Season}(z) + \text{Residual}(z)$$
#
# 其中，$z$ 是扩散步骤 $t$ 的潜在表示。趋势模块使用多项式回归，季节模块选择前 $k$ 个
# Fourier 模态，残差项捕捉其余部分。该分解使模型行为可以检查：研究者可以分别观察模型
# 归因于漂移与周期模式的内容。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - **论文**：Yuan, X. & Qiao, Y. (2024). "Diffusion-TS: Interpretable Diffusion
#   for General Time Series Generation." ICLR 2024.
# - **代码**：https://github.com/Y-debug-sys/Diffusion-TS
#
# <a id="key-adaptation-decisions"></a>
#
# ## 主要调整
#
# 1. **不使用 clamp(-1, 1)**：原始代码针对图像类数据，将预测的 $x_0$ 截断到
#    [-1, 1]。金融收益率经过 StandardScaler 归一化后没有固定边界，因此完全移除 clamp；
# 2. **预测 $x_0$ 而不是噪声**：模型先输出 $\hat{x}_0 = \text{trend} +
#    \text{season}$，再解析推导噪声。这与分解结构自然匹配；
# 3. **保留 Fourier 损失**：频域正则项用于匹配频谱性质，是保持收益率自相关保真度的关键；
# 4. **分类器引导**：另行训练 Transformer 分类器，在采样阶段实现市场状态条件生成。
#    该分类器在加噪序列上训练。

# %%
"""Diffusion-TS 教学实现：结构化去噪与市场状态条件生成。"""

import json
import math
import warnings
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

# 按警告类别和模块限定屏蔽范围，因此本 Notebook 自身代码发出的警告仍会显示给读者。
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from hmmlearn.hmm import GaussianHMM
from IPython.display import Image, display
from scipy import stats
from scipy.stats import kurtosis as calc_kurtosis
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data import load_etfs
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_with_alt

# %% [markdown]
# <a id="diffusion-process-overview"></a>
#
# ## 扩散过程概览
#
# 扩散模型先在前向过程中逐步加入噪声，再学习逆转该过程，即去噪。
# Diffusion-TS 在去噪器中加入可解释的趋势-季节分解。

# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "diffusion_forward_reverse.jpeg").exists():
    display(Image(ASSETS_DIR / "diffusion_forward_reverse.jpeg", width=800))

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# Diffusion-TS 原论文使用 seq_length=24、6 只股票和 10,000 个训练轮次。针对金融应用，
# 本 notebook 做如下调整：
#
# | 参数 | 论文 | 本实现 | 依据 |
# |-----------|-------|------|-----------|
# | seq_length | 24 | 60 | 约 3 个月的交易上下文 |
# | feature_size | 6 | 20 | 平衡多样性与复杂度 |
# | 训练轮数 | 10,000 | 10,000 | 与论文一致，以达到收敛 |
# | lr | 1e-5→8e-4 | 1e-5→8e-4 | 使用论文中的预热计划 |
#
# 每个样本包含 20 个资产 × 60 个时间步，共 1,200 个数值，而论文为 144 个。因此需要较长训练，才能刻画
# 更丰富的跨资产结构。

# %% tags=["parameters"]
# 生产默认值（Yuan & Qiao，ICLR 2024）
SEQ_LENGTH = 60  # 约 3 个月的交易上下文（论文使用 24）
FEATURE_SIZE = 20  # ETF 数量（论文使用 6）
N_LAYER_DEC = 4  # 解码器层数（论文使用 2；本实现用 4 增加容量）
TIMESTEPS = 500  # 前向扩散步数
SAMPLING_TIMESTEPS = 50  # DDIM 快速采样步数
EPOCHS = 10000  # 训练轮数（论文使用 10000）
BATCH_SIZE = 64  # 训练批次大小
WARMUP_STEPS = 500  # 学习率预热步数
GRADIENT_ACCUMULATE_EVERY = 2  # 梯度累积步数
CLASSIFIER_EPOCHS = 1500  # 市场状态分类器训练轮数
SCHEDULER_PATIENCE = 500  # ReduceLROnPlateau 的等待轮数
N_SYNTHETIC = 500  # 无条件合成序列数量
N_COND = 100  # 每个市场状态的条件样本数
SEED = 42

# %% [markdown]
# 引导参数按市场状态分别设置，而非对所有状态使用同一组值。相较占多数的状态，少数高波动状态需要*更温和*的引导；
# 这与“目标越少见，就越需要强力推动”的直觉相反：朝少数类方向的分类器梯度足以把所有样本推向极高波动率，
# 从而使引导原本要到达的模式发生坍塌。该状态使用更低的引导尺度并配合更高温度，以恢复多样性；更大的 eta 则使每个采样步骤保留更多噪声。

# %%
set_global_seeds(SEED)

# 配置
RETRAIN = False  # True 表示忽略兼容 checkpoint 并重新训练

CONFIG = {
    # 序列与架构：从论文的 24×6 设置调整到金融应用
    "seq_length": SEQ_LENGTH,
    "feature_size": FEATURE_SIZE,
    "d_model": 64,
    "n_heads": 4,
    "n_layer_enc": 2,
    "n_layer_dec": N_LAYER_DEC,
    # 扩散过程
    "timesteps": TIMESTEPS,
    "sampling_timesteps": SAMPLING_TIMESTEPS,
    "eta": 0.0,  # 确定性 DDIM（eta=1 会使方差变差，而非更好）
    "beta_schedule": "cosine",
    "loss_type": "l1",
    # 训练：与论文中的计划保持一致
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr": 1e-5,  # 论文的 base_lr（不是预热目标）
    "warmup_lr": 8e-4,  # 论文中的预热目标
    "warmup_steps": WARMUP_STEPS,
    "ema_decay": 0.995,
    "gradient_accumulate_every": GRADIENT_ACCUMULATE_EVERY,
    # 时间顺序切分
    "start_date": "2005-01-01",
    "holdout_start": "2024-01-01",
    # 市场状态条件分类器引导配置
    "classifier_epochs": CLASSIFIER_EPOCHS,
    "classifier_lr": 5e-4,
    # 各市场状态分别设置引导力度；少数类的引导强度低于多数类，
    # 原因见上方说明。
    "guidance_settings": {
        0: {"scale": 0.75, "temperature": 1.0, "eta": 0.5},  # Low-Vol
        1: {"scale": 0.3, "temperature": 2.0, "eta": 0.7},  # High-Vol：引导更温和
    },
    "n_regimes": 2,  # Low-Vol 与 High-Vol；数据不平衡，不宜分为 3 类
}

# %%
# 输出路径与可复现性
OUTPUT_DIR = get_output_dir(5, "diffusion_ts")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "diffusion_ts_model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %% [markdown]
# <a id="1-data-loading-and-preparation"></a>
#
# ## 1. 加载并准备数据
#
# 加载 ETF 日收益率并构造重叠序列。在 2024-01-01 按时间切分训练集与留出集，
# 以保证 TSTR 评估无偏。


# %%
def load_returns_data(start_date: str, n_assets: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """加载 ETF 日收益率，并按时间切分数据。"""
    df = load_etfs()
    start_dt = pl.lit(start_date).str.to_date()

    returns_df = (
        df.filter(pl.col("timestamp") >= start_dt)
        .sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
        .pivot(on="symbol", index="timestamp", values="return")
        .sort("timestamp")
        .drop_nulls()
    )

    data_cols = [c for c in returns_df.columns if c != "timestamp"][:n_assets]
    timestamps = returns_df.select("timestamp").to_numpy().flatten()
    returns = returns_df.select(data_cols).to_numpy().astype(np.float32)

    print(f"Loaded {len(returns)} days of returns for {len(data_cols)} assets")
    print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    return returns, timestamps, data_cols


# %% [markdown]
# <a id="create-overlapping-sequences"></a>
#
# ### 构造重叠序列
#
# 使用滑动窗口，尽量从有限的金融数据中取得更多样本。


# %%
def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    """根据时间序列数据构造重叠序列。"""
    n_seq = len(data) - seq_length + 1
    seqs = np.zeros((n_seq, seq_length, data.shape[1]), dtype=np.float32)
    for i in range(n_seq):
        seqs[i] = data[i : i + seq_length]
    return seqs


# %%
all_returns, all_timestamps, asset_names = load_returns_data(
    CONFIG["start_date"], CONFIG["feature_size"]
)
n_assets = all_returns.shape[1]

# 按时间切分
holdout_dt = np.datetime64(CONFIG["holdout_start"])
train_mask = all_timestamps < holdout_dt

returns = all_returns[train_mask]
holdout_returns = all_returns[~train_mask]

print(f"\nTrain: {len(returns):,} days | Holdout: {len(holdout_returns):,} days")

sequences = create_sequences(returns, CONFIG["seq_length"])
holdout_sequences = create_sequences(holdout_returns, CONFIG["seq_length"])
print(f"Train sequences: {sequences.shape} | Holdout: {holdout_sequences.shape}")

# %% [markdown]
# <a id="2-utility-modules"></a>
#
# ## 2. 工具模块
#
# 以下基础组件用于支持 Transformer 架构：正弦时间步嵌入、可学习位置编码，以及以扩散
# 时间步为条件的自适应层归一化。


# %%
# Diffusion-TS model_utils 模块使用的基础工具
def extract(a, t, x_shape):
    """从 `a` 中取出索引 `t` 对应的值，并重塑为可广播的形状。"""
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


# %%
class SinusoidalPosEmb(nn.Module):
    """扩散时间步的正弦嵌入。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


# %% [markdown]
# <a id="adaptive-layer-normalization"></a>
#
# ### 自适应层归一化
#
# AdaLayerNorm 根据扩散时间步嵌入导出的缩放与平移参数调节归一化后的
# 激活值，使每个 Transformer 层都能获知当前噪声水平。


# %%
class AdaLayerNorm(nn.Module):
    """通过缩放和平移参数，使层归一化以扩散时间步为条件。"""

    def __init__(self, n_embd):
        super().__init__()
        self.emb = SinusoidalPosEmb(n_embd)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(n_embd, n_embd * 2)
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)

    def forward(self, x, timestep, label_emb=None):
        emb = self.emb(timestep)
        if label_emb is not None:
            emb = emb + label_emb
        emb = self.linear(self.silu(emb)).unsqueeze(1)
        scale, shift = torch.chunk(emb, 2, dim=2)
        return self.layernorm(x) * (1 + scale) + shift


# %% [markdown]
# <a id="learnable-positional-encoding-and-conv-embedding"></a>
#
# ### 可学习位置编码与卷积嵌入
#
# LearnablePositionalEncoding 为每个时间步加入学习得到的位置向量。
# Conv_MLP 使用一维卷积将输入特征维度投影到模型维度，以捕捉特征轴上的
# 局部模式。


# %%
class LearnablePositionalEncoding(nn.Module):
    """为序列嵌入添加可学习的位置编码。"""

    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(1, max_len, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


# %%
class Transpose(nn.Module):
    """供 nn.Sequential 使用的转置包装模块。"""

    def __init__(self, shape: tuple):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.transpose(*self.shape)


# %%
class Conv_MLP(nn.Module):
    """使用一维卷积将特征维度投影到模型维度。"""

    def __init__(self, in_dim, out_dim, resid_pdrop=0.0):
        super().__init__()
        self.sequential = nn.Sequential(
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1),
            nn.Dropout(p=resid_pdrop),
        )

    def forward(self, x):
        return self.sequential(x).transpose(1, 2)


# %% [markdown]
# <a id="3-interpretable-decomposition"></a>
#
# ## 3. 可解释分解
#
# Diffusion-TS 的关键改进在于：每个解码器层都从中间表示中提取**趋势分量**与
# **季节分量**。
#
# - **TrendBlock**：通过一维卷积学习 3 阶多项式基，再与多项式空间
#   $[t, t^2, t^3]$ 相乘，生成平滑趋势；
# - **FourierLayer**：计算潜在表示的 DFT，按幅值选择前 $k$ 个频率，再通过逆 DFT 重建。
#   该方法无需预设固定周期，即可提取主要周期模式。
#
# 趋势项与季节性残差在各解码器层之间逐层累加，最终形成完整分解。


# %%
class TrendBlock(nn.Module):
    """在潜在表示上执行多项式回归，输出平滑趋势。"""

    def __init__(self, in_dim, out_dim, in_feat, out_feat, act):
        super().__init__()
        trend_poly = 3
        self.trend = nn.Sequential(
            nn.Conv1d(
                in_channels=in_dim, out_channels=trend_poly, kernel_size=3, padding=1
            ),
            act,
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_feat, out_feat, 3, stride=1, padding=1),
        )
        lin_space = torch.arange(1, out_dim + 1, 1) / (out_dim + 1)
        self.poly_space = torch.stack(
            [lin_space ** float(p + 1) for p in range(trend_poly)], dim=0
        )

    def forward(self, x):
        x = self.trend(x).transpose(1, 2)
        trend_vals = torch.matmul(x.transpose(1, 2), self.poly_space.to(x.device))
        return trend_vals.transpose(1, 2)


# %% [markdown]
# <a id="fourierlayer-top-k-frequency-selection"></a>
#
# ### FourierLayer：选择前 k 个频率
#
# 该层不使用全部 Fourier 系数，而是按幅值选择前 $k$ 个频率，并只重建这些分量。
# 其作用类似根据数据频谱内容自适应学习的带通滤波器。


# %%
class FourierLayer(nn.Module):
    """通过前 k 个 Fourier 系数与逆 DFT 提取季节分量。"""

    def __init__(self, d_model, low_freq=1, factor=1):
        super().__init__()
        self.d_model = d_model
        self.factor = factor
        self.low_freq = low_freq

    def forward(self, x):
        """x 的形状为 (b, t, d)。"""
        b, t, d = x.shape
        x_freq = torch.fft.rfft(x, dim=1)

        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq : -1]
            f = torch.fft.rfftfreq(t)[self.low_freq : -1]
        else:
            x_freq = x_freq[:, self.low_freq :]
            f = torch.fft.rfftfreq(t)[self.low_freq :]

        x_freq, index_tuple = self.topk_freq(x_freq)
        f = repeat(f, "f -> b f d", b=x_freq.size(0), d=x_freq.size(2)).to(
            x_freq.device
        )
        f = rearrange(f[index_tuple], "b f d -> b f () d").to(x_freq.device)
        return self.extrapolate(x_freq, f, t)

    def extrapolate(self, x_freq, f, t):
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)
        t_range = rearrange(torch.arange(t, dtype=torch.float), "t -> () () t ()").to(
            x_freq.device
        )
        amp = rearrange(x_freq.abs(), "b f d -> b f () d")
        phase = rearrange(x_freq.angle(), "b f d -> b f () d")
        x_time = amp * torch.cos(2 * math.pi * f * t_range + phase)
        return reduce(x_time, "b f t d -> b t d", "sum")

    def topk_freq(self, x_freq):
        length = x_freq.shape[1]
        top_k = int(self.factor * math.log(max(length, 2)))
        top_k = max(top_k, 1)
        values, indices = torch.topk(
            x_freq.abs(), top_k, dim=1, largest=True, sorted=True
        )
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(x_freq.size(0)), torch.arange(x_freq.size(2)), indexing="ij"
        )
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        return x_freq, index_tuple


# %% [markdown]
# <a id="4-transformer-architecture"></a>
#
# ## 4. Transformer 架构
#
# 编码器-解码器 Transformer 处理加噪序列。**编码器**构造以扩散时间步为条件的上下文
# 表示；**解码器**对编码器输出执行交叉注意力，并在每一层提取趋势与季节性残差，
# 再跨层累加。


# %%
class FullAttention(nn.Module):
    """实现多头自注意力。"""

    def __init__(self, n_embd, n_head, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, mask=None):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# %% [markdown]
# <a id="cross-attention"></a>
#
# ### 交叉注意力
#
# 解码器对编码器输出执行交叉注意力。查询向量来自解码器，键向量与值向量来自编码器，
# 因此每个解码器位置都能从完整编码序列中提取相关上下文。


# %%
class CrossAttention(nn.Module):
    """实现多头交叉注意力：解码器提供查询，编码器提供键和值。"""

    def __init__(self, n_embd, condition_embd, n_head, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.key = nn.Linear(condition_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(condition_embd, n_embd)
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, encoder_output, mask=None):
        B, T, C = x.size()
        B, T_E, _ = encoder_output.size()
        k = self.key(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# %% [markdown]
# <a id="encoder-and-decoder-blocks"></a>
#
# ### 编码器与解码器模块
#
# 每个编码器模块依次应用自适应层归一化 → 自注意力 → FFN。每个解码器模块先对编码器
# 输出增加交叉注意力，再将表示拆为两个分支：一个通过多项式回归提取趋势，另一个通过
# Fourier 层提取季节分量。


# %%
class EncoderBlock(nn.Module):
    """带时间步条件 AdaLayerNorm 的 Transformer 编码器模块。"""

    def __init__(
        self, n_embd=64, n_head=4, attn_pdrop=0.0, resid_pdrop=0.0, mlp_hidden_times=4
    ):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            nn.GELU(),
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x, timestep, mask=None):
        x = x + self.attn(self.ln1(x, timestep), mask=mask)
        x = x + self.mlp(self.ln2(x))
        return x


# %%
class Encoder(nn.Module):
    """堆叠多个编码器模块。"""

    def __init__(self, n_layer=2, n_embd=64, n_head=4, attn_pdrop=0.0, resid_pdrop=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(n_embd, n_head, attn_pdrop, resid_pdrop)
                for _ in range(n_layer)
            ]
        )

    def forward(self, x, t):
        for block in self.blocks:
            x = block(x, t)
        return x


# %%
class DecoderBlock(nn.Module):
    """组合自注意力、交叉注意力与趋势/季节提取的解码器模块。"""

    def __init__(
        self,
        n_channel,
        n_feat,
        n_embd=64,
        n_head=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        mlp_hidden_times=4,
        condition_dim=64,
    ):
        super().__init__()
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln1_1 = AdaLayerNorm(n_embd)

        self.attn1 = FullAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.attn2 = CrossAttention(
            n_embd, condition_dim, n_head, attn_pdrop, resid_pdrop
        )

        act = nn.GELU()
        self.trend = TrendBlock(n_channel, n_channel, n_embd, n_feat, act=act)
        self.seasonal = FourierLayer(d_model=n_embd)

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            nn.GELU(),
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )
        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1)
        self.linear = nn.Linear(n_embd, n_feat)

    def forward(self, x, encoder_output, timestep, mask=None):
        x = x + self.attn1(self.ln1(x, timestep), mask=mask)
        x = x + self.attn2(self.ln1_1(x, timestep), encoder_output, mask=mask)
        x1, x2 = self.proj(x).chunk(2, dim=1)
        trend, season = self.trend(x1), self.seasonal(x2)
        x = x + self.mlp(self.ln2(x))
        m = torch.mean(x, dim=1, keepdim=True)
        return x - m, self.linear(m), trend, season


# %%
class Decoder(nn.Module):
    """堆叠解码器模块，并累加趋势与季节分量。"""

    def __init__(
        self,
        n_channel,
        n_feat,
        n_embd=64,
        n_head=4,
        n_layer=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        condition_dim=64,
    ):
        super().__init__()
        self.d_model = n_embd
        self.n_feat = n_feat
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    n_feat=n_feat,
                    n_channel=n_channel,
                    n_embd=n_embd,
                    n_head=n_head,
                    attn_pdrop=attn_pdrop,
                    resid_pdrop=resid_pdrop,
                    condition_dim=condition_dim,
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, x, t, enc):
        b, c, _ = x.shape
        mean = []
        season = torch.zeros((b, c, self.d_model), device=x.device)
        trend = torch.zeros((b, c, self.n_feat), device=x.device)
        for block in self.blocks:
            x, residual_mean, residual_trend, residual_season = block(x, enc, t)
            season += residual_season
            trend += residual_trend
            mean.append(residual_mean)
        mean = torch.cat(mean, dim=1)
        return x, mean, trend, season


# %% [markdown]
# <a id="full-transformer"></a>
#
# ### 完整 Transformer
#
# Transformer 通过输入/输出投影层封装编码器与解码器。前向传播返回两个张量，其和为 $\hat{x}_0$：`trend` 是跨解码器层累积的
# 趋势加上残差均值；`season_error` 是投影回特征空间的季节分量，加上去除该均值后的残差。这样拆分残差可使趋势项承载水平值，
# 季节项承载其周围的变化。


# %%
class DiffusionTransformer(nn.Module):
    """带趋势/季节结构化分解的编码器-解码器 Transformer。"""

    def __init__(
        self,
        n_feat,
        n_channel,
        n_layer_enc=2,
        n_layer_dec=4,
        n_embd=64,
        n_heads=4,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        mlp_hidden_times=4,
        max_len=2048,
    ):
        super().__init__()
        self.emb = Conv_MLP(n_feat, n_embd, resid_pdrop=resid_pdrop)
        self.inverse = Conv_MLP(n_embd, n_feat, resid_pdrop=resid_pdrop)

        kernel_size, padding = (1, 0) if n_feat < 32 and n_channel < 64 else (5, 2)

        self.combine_s = nn.Conv1d(
            n_embd,
            n_feat,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        self.combine_m = nn.Conv1d(
            n_layer_dec,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            padding_mode="circular",
            bias=False,
        )

        self.encoder = Encoder(n_layer_enc, n_embd, n_heads, attn_pdrop, resid_pdrop)
        self.pos_enc = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)

        self.decoder = Decoder(
            n_channel,
            n_feat,
            n_embd,
            n_heads,
            n_layer_dec,
            attn_pdrop,
            resid_pdrop,
            condition_dim=n_embd,
        )
        self.pos_dec = LearnablePositionalEncoding(n_embd, dropout=resid_pdrop, max_len=max_len)

    def forward(self, x, t, return_res=False):
        emb = self.emb(x)
        inp_enc = self.pos_enc(emb)
        enc_cond = self.encoder(inp_enc, t)

        inp_dec = self.pos_dec(emb)
        output, mean, trend, season = self.decoder(inp_dec, t, enc_cond)

        res = self.inverse(output)
        res_m = torch.mean(res, dim=1, keepdim=True)
        season_error = self.combine_s(season.transpose(1, 2)).transpose(1, 2) + res - res_m
        trend = self.combine_m(mean) + res_m + trend

        if return_res:
            return trend, self.combine_s(season.transpose(1, 2)).transpose(1, 2), res - res_m

        return trend, season_error


# %% [markdown]
# <a id="5-diffusion-process"></a>
#
# ## 5. 扩散过程
#
# `DiffusionTS` 类实现了完整的 DDPM 框架，并预测 $x_0$。主要方法包括：
# - `q_sample`：前向过程，向干净数据中添加噪声；
# - `model_predictions`：获取模型的 $\hat{x}_0$ 预测值及由此推导出的噪声；
# - `p_mean_variance`：计算后验分布 $p(x_{t-1}|x_t)$，**不做截断**；
# - 内部计算的训练损失：时域 L1 项加上频域 Fourier 项；
# - `fast_sample`：采用 DDIM 风格的加速采样。
#
# **关键调整**：`clamp(-1, 1)` 截断操作已从 `p_mean_variance` 与 `model_predictions` 中移除。金融
# 收益率虽经 StandardScaler 归一化，但没有固定边界；截断会切掉分布尾部。


# %%
def cosine_beta_schedule(timesteps, s=0.008):
    """构造 Nichol 与 Dhariwal（2021）的余弦 beta 计划。"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


# %%
class DiffusionTS(nn.Module):
    """Diffusion-TS：使用 Fourier 损失并预测 x_0 的扩散模型。"""

    def __init__(
        self,
        seq_length,
        feature_size,
        n_layer_enc=2,
        n_layer_dec=4,
        d_model=64,
        timesteps=500,
        sampling_timesteps=None,
        loss_type="l1",
        n_heads=4,
        mlp_hidden_times=4,
        eta=0.0,
        reg_weight=None,
    ):
        super().__init__()
        self.eta = eta
        self.seq_length = seq_length
        self.feature_size = feature_size
        self.ff_weight = reg_weight if reg_weight is not None else math.sqrt(seq_length) / 5

        self.model = DiffusionTransformer(
            n_feat=feature_size,
            n_channel=seq_length,
            n_layer_enc=n_layer_enc,
            n_layer_dec=n_layer_dec,
            n_heads=n_heads,
            mlp_hidden_times=mlp_hidden_times,
            max_len=seq_length,
            n_embd=d_model,
        )

        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type
        self.sampling_timesteps = (
            sampling_timesteps if sampling_timesteps is not None else timesteps
        )
        self.fast_sampling = self.sampling_timesteps < timesteps

        def register(name, val):
            self.register_buffer(name, val.to(torch.float32))

        register("betas", betas)
        register("alphas_cumprod", alphas_cumprod)
        register("alphas_cumprod_prev", alphas_cumprod_prev)
        register("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        register("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        register("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        register("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        register("posterior_variance", posterior_variance)
        register("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        register(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )
        register(
            "loss_weight",
            torch.sqrt(alphas) * torch.sqrt(1.0 - alphas_cumprod) / betas / 100,
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance

    def output(self, x, t):
        """模型前向传播：以 trend + season 预测 x_0。"""
        trend, season = self.model(x, t)
        return trend + season

    def model_predictions(self, x, t):
        """预测 x_0 并推导噪声；收益率无界，因此不做截断。"""
        x_start = self.output(x, t)
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return pred_noise, x_start

    def p_mean_variance(self, x, t):
        """计算后验均值与方差；不对 x_start 做截断。"""
        _, x_start = self.model_predictions(x, t)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_start, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance, x_start

    def p_sample(self, x, t: int, cond_fn=None, model_kwargs=None):
        """执行单个 DDPM 反向步骤，可选分类器引导。"""
        batched_times = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(x=x, t=batched_times)
        noise = torch.randn_like(x) if t > 0 else 0.0
        if cond_fn is not None:
            model_mean = self.condition_mean(
                cond_fn,
                model_mean,
                model_log_variance,
                x,
                t=batched_times,
                model_kwargs=model_kwargs,
            )
        return model_mean + (0.5 * model_log_variance).exp() * noise, x_start

    @torch.no_grad()
    def sample(self, shape):
        """使用全部时间步执行完整 DDPM 反向采样。"""
        img = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.num_timesteps)):
            img, _ = self.p_sample(img, t)
        return img

    @torch.no_grad()
    def fast_sample(self, shape):
        """执行 DDIM 风格的加速采样。"""
        batch, total_timesteps = shape[0], self.num_timesteps
        sampling_timesteps, eta = self.sampling_timesteps, self.eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:], strict=False))

        img = torch.randn(shape, device=self.betas.device)

        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.betas.device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(img, time_cond)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma**2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return img

    @torch.no_grad()
    def fast_sample_cond(self, shape, cond_fn=None, model_kwargs=None, eta=None):
        """执行带分类器引导的 DDIM 风格采样。"""
        batch, total_timesteps = shape[0], self.num_timesteps
        sampling_timesteps = self.sampling_timesteps
        eta = eta if eta is not None else self.eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:], strict=False))

        img = torch.randn(shape, device=self.betas.device)

        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.betas.device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(img, time_cond)

            if cond_fn is not None:
                _, x_start = self.condition_score(
                    cond_fn, x_start, img, time_cond, model_kwargs=model_kwargs
                )
                pred_noise = self.predict_noise_from_start(img, time_cond, x_start)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma**2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

        return img

    @torch.no_grad()
    def sample_cond(self, shape, cond_fn=None, model_kwargs=None, eta=None):
        """执行带分类器引导的完整 DDPM 反向采样。

        注意：完整 DDPM 本身具有随机性，因此忽略 eta 参数。
        """
        img = torch.randn(shape, device=self.betas.device)
        for t in reversed(range(self.num_timesteps)):
            img, _ = self.p_sample(img, t, cond_fn=cond_fn, model_kwargs=model_kwargs)
        return img

    def generate_mts(self, batch_size=16, model_kwargs=None, cond_fn=None, eta=None):
        """生成多变量时间序列的入口。

        参数：
            eta: DDIM 采样的随机性。eta=0 表示确定性采样，eta=1 对应完整 DDPM。
                条件采样中，eta>0 可增加多样性并避免模式崩溃。
        """
        shape = (batch_size, self.seq_length, self.feature_size)
        if cond_fn is not None:
            sample_fn = self.fast_sample_cond if self.fast_sampling else self.sample_cond
            return sample_fn(shape, cond_fn=cond_fn, model_kwargs=model_kwargs, eta=eta)
        sample_fn = self.fast_sample if self.fast_sampling else self.sample
        return sample_fn(shape)

    @property
    def loss_fn(self):
        if self.loss_type == "l1":
            return F.l1_loss
        elif self.loss_type == "l2":
            return F.mse_loss
        raise ValueError(f"invalid loss type {self.loss_type}")

    def q_sample(self, x_start, t, noise=None):
        """前向过程：向 x_0 加入噪声。"""
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def _train_loss(self, x_start, t, target=None, noise=None):
        """组合时域 L1 损失与频域 Fourier 损失。"""
        if noise is None:
            noise = torch.randn_like(x_start)
        if target is None:
            target = x_start

        x = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.output(x, t)

        train_loss = self.loss_fn(model_out, target, reduction="none")

        # Fourier 损失：匹配频谱内容
        fft1 = torch.fft.fft(model_out.transpose(1, 2), norm="forward")
        fft2 = torch.fft.fft(target.transpose(1, 2), norm="forward")
        fft1, fft2 = fft1.transpose(1, 2), fft2.transpose(1, 2)
        fourier_loss = self.loss_fn(
            torch.real(fft1), torch.real(fft2), reduction="none"
        ) + self.loss_fn(torch.imag(fft1), torch.imag(fft2), reduction="none")
        train_loss = train_loss + self.ff_weight * fourier_loss

        train_loss = reduce(train_loss, "b ... -> b (...)", "mean")
        train_loss = train_loss * extract(self.loss_weight, t, train_loss.shape)
        return train_loss.mean()

    def forward(self, x, **kwargs):
        b, c, n, device = *x.shape, x.device
        assert n == self.feature_size, f"expected {self.feature_size} features, got {n}"
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self._train_loss(x_start=x, t=t, **kwargs)

    def return_components(self, x, t: int):
        """返回用于可视化的趋势、季节与残差分解。"""
        b, c, n, device = *x.shape, x.device
        t_tensor = torch.tensor([t]).repeat(b).to(device)
        x_noised = self.q_sample(x, t_tensor)
        trend, season, residual = self.model(x_noised, t_tensor, return_res=True)
        return trend, season, residual, x_noised

    def condition_mean(self, cond_fn, mean, log_variance, x, t, model_kwargs=None):
        """按 σ² · ∇_x log p(y|x) 移动均值，实现分类器引导。"""
        gradient = cond_fn(x=x, t=t, **(model_kwargs or {}))
        return mean.float() + torch.exp(log_variance) * gradient.float()

    def condition_score(self, cond_fn, x_start, x, t, model_kwargs=None):
        """执行基于得分的条件化（Song 等，2020）。"""
        alpha_bar = extract(self.alphas_cumprod, t, x.shape)
        eps = self.predict_noise_from_start(x, t, x_start)
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(x=x, t=t, **(model_kwargs or {}))
        pred_xstart = (
            extract(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x.shape) * eps
        )
        model_mean, _, _ = self.q_posterior(x_start=pred_xstart, x_t=x, t=t)
        return model_mean, pred_xstart


# %% [markdown]
# <a id="6-exponential-moving-average"></a>
#
# ## 6. 指数移动平均
#
# EMA 保存一份模型权重的影子副本，并按移动平均更新：
# $\theta_{\text{ema}} \leftarrow \beta \theta_{\text{ema}} + (1-\beta) \theta$。
# 从 EMA 模型采样通常可得到更平滑、质量更高的输出。


# %%
class EMA:
    """维护模型参数的指数移动平均。"""

    def __init__(self, model, decay=0.995, update_every=10):
        self.decay = decay
        self.update_every = update_every
        self.step = 0
        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update(self, model):
        self.step += 1
        if self.step % self.update_every != 0:
            return
        with torch.no_grad():
            for ema_p, model_p in zip(
                self.ema_model.parameters(), model.parameters(), strict=False
            ):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def to(self, device):
        self.ema_model = self.ema_model.to(device)
        return self


# %% [markdown]
# <a id="7-training"></a>
#
# ## 7. 训练
#
# 训练遵循标准扩散目标：抽取时间步 $t$，加入噪声得到 $x_t$，预测 $\hat{x}_0$，再最小化
# 时域 + Fourier 组合损失。使用梯度裁剪、预热学习率调度器、梯度累积与 EMA 提高收敛稳定性。

# %%
# 训练前对数据做归一化
scaler = StandardScaler()
scaler.fit(returns)  # 在原始收益率上拟合，而不是在序列上拟合

seq_shape = sequences.shape
sequences_flat = sequences.reshape(-1, seq_shape[-1])
sequences_norm = scaler.transform(sequences_flat).reshape(seq_shape).astype(np.float32)

print(f"Normalized: mean={sequences_norm.mean():.4f}, std={sequences_norm.std():.4f}")

# %%
# 初始化模型
diffusion_model = DiffusionTS(
    seq_length=CONFIG["seq_length"],
    feature_size=n_assets,
    n_layer_enc=CONFIG["n_layer_enc"],
    n_layer_dec=CONFIG["n_layer_dec"],
    d_model=CONFIG["d_model"],
    timesteps=CONFIG["timesteps"],
    sampling_timesteps=CONFIG["sampling_timesteps"],
    eta=CONFIG["eta"],
    loss_type=CONFIG["loss_type"],
    n_heads=CONFIG["n_heads"],
).to(device)

n_params = sum(p.numel() for p in diffusion_model.parameters())
print(f"Model parameters: {n_params:,}")
print(f"DDIM: {CONFIG['timesteps']} training steps → {CONFIG['sampling_timesteps']} sampling steps")

# %% [markdown]
# <a id="checkpoint-loading"></a>
#
# ### 加载模型检查点
#
# 若已存在训练模型且 `RETRAIN=False`，则跳过训练并加载已保存权重。这样无需重复训练，
# 即可反复调整评估与可视化。

# %%
# 检查现有模型检查点
checkpoint_exists = CHECKPOINT_PATH.exists()
training_losses = []

if checkpoint_exists and not RETRAIN:
    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    diffusion_model.load_state_dict(checkpoint["model_state"])
    scaler = StandardScaler()
    scaler.mean_ = np.array(checkpoint["scaler_mean"])
    scaler.scale_ = np.array(checkpoint["scaler_scale"])
    training_losses = checkpoint.get("training_losses", [])
    print(f"Loaded model trained for {len(training_losses)} epochs")

    # 使用已加载权重构造 EMA 封装器
    ema = EMA(diffusion_model, decay=CONFIG["ema_decay"]).to(device)
    ema.ema_model.load_state_dict(checkpoint["ema_state"])
    SKIP_TRAINING = True
else:
    if checkpoint_exists:
        print("RETRAIN=True: Ignoring existing checkpoint")
    else:
        print(f"No checkpoint found at {CHECKPOINT_PATH}")
    SKIP_TRAINING = False

# %%
# 即使从模型检查点加载，后续可视化与分类器训练仍需要这些 tensor 数据和工具
tensor_data = torch.FloatTensor(sequences_norm).to(device)
grad_accum = CONFIG["gradient_accumulate_every"]


def cycle(dl):
    """把 dataloader 包装为无限迭代器。"""
    while True:
        yield from dl


# %% [markdown]
# <a id="training-or-loading-from-checkpoint"></a>
#
# ### 训练或从模型检查点加载

# %%
# 训练设置：优化器、学习率调度器与数据加载器
if not SKIP_TRAINING:
    ema = EMA(diffusion_model, decay=CONFIG["ema_decay"]).to(device)

    optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=CONFIG["lr"], betas=(0.9, 0.96))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=SCHEDULER_PATIENCE, min_lr=1e-5, threshold=0.1
    )

    warmup_steps = CONFIG["warmup_steps"]
    warmup_lr = CONFIG["warmup_lr"]
    base_lr = CONFIG["lr"]

    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
    data_iter = cycle(dataloader)

    print(f"Training samples: {len(dataset):,}")
    print(f"Effective batch size: {CONFIG['batch_size'] * grad_accum}")

# %%
# 训练循环
if not SKIP_TRAINING:
    print(f"Training Diffusion-TS for {CONFIG['epochs']} epochs...")

    training_losses = []
    for step in range(CONFIG["epochs"]):
        diffusion_model.train()
        total_loss = 0.0

        # 对学习率做预热
        if step < warmup_steps:
            lr = base_lr + (warmup_lr - base_lr) * step / max(warmup_steps, 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # 梯度累积
        for _ in range(grad_accum):
            (batch,) = next(data_iter)
            loss = diffusion_model(batch, target=batch)
            loss = loss / grad_accum
            loss.backward()
            total_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), 1.0)
        optimizer.step()
        if step >= warmup_steps:
            scheduler.step(total_loss)
        optimizer.zero_grad()
        ema.update(diffusion_model)
        training_losses.append(total_loss)

        if (step + 1) % 100 == 0 or step == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch {step + 1}/{CONFIG['epochs']}: Loss = {total_loss:.6f}, LR = {current_lr:.2e}",
                flush=True,
            )

    print(f"Training complete. Final loss: {training_losses[-1]:.6f}")

# %%
# 保存模型检查点
if not SKIP_TRAINING:
    checkpoint = {
        "model_state": diffusion_model.state_dict(),
        "ema_state": ema.ema_model.state_dict(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "training_losses": training_losses,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")

# %% [markdown]
# <a id="training-progress"></a>
#
# ### 训练过程

# %%
if training_losses:
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(training_losses, linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (L1 + Fourier)")
    ax.set_title("Diffusion-TS training loss by epoch")
    show_with_alt(
        fig,
        "Training loss against epoch on a logarithmic vertical axis. The curve falls "
        "very steeply over the first few hundred epochs, then flattens into a narrow "
        "noisy band that drifts down slightly and stays there to the last epoch.",
    )
else:
    print("No training losses available (loaded from checkpoint)")


# %% [markdown]
# <a id="8-generate-synthetic-sequences"></a>
#
# ## 8. 生成合成序列
#
# 使用 EMA 模型与 DDIM 快速采样，将 500 个步骤缩短到 50 个。先在归一化空间中生成
# 样本，再反归一化回原始收益率尺度。

# %%
# N_SYNTHETIC 在上方参数单元格中设置

print(
    f"Generating {N_SYNTHETIC} synthetic sequences via DDIM ({CONFIG['sampling_timesteps']} steps)..."
)
synthetic_norm = ema.ema_model.generate_mts(batch_size=N_SYNTHETIC).detach().cpu().numpy()

# 诊断：比较归一化后的方差
print("\nNormalized space (before scaling):")
print(f"  Training std:  {sequences_norm.std():.4f}")
print(f"  Synthetic std: {synthetic_norm.std():.4f}")
variance_ratio = synthetic_norm.std() / sequences_norm.std()
print(f"  Ratio:         {variance_ratio:.2%}")

# 方差缩放：带趋势-季节分解的 Diffusion-TS 容易低估方差。这里缩放输出，使其匹配训练
# 分布的方差。下文的市场状态条件样本也使用同一个缩放系数。
if variance_ratio < 0.9:
    VARIANCE_SCALE_FACTOR = sequences_norm.std() / synthetic_norm.std()
    synthetic_norm = synthetic_norm * VARIANCE_SCALE_FACTOR
    print(f"\nApplied variance scaling: {VARIANCE_SCALE_FACTOR:.3f}x")
    print(f"  Scaled std:    {synthetic_norm.std():.4f}")
else:
    VARIANCE_SCALE_FACTOR = 1.0

# 反归一化
syn_shape = synthetic_norm.shape
synthetic_flat = synthetic_norm.reshape(-1, syn_shape[-1])
synthetic_sequences = scaler.inverse_transform(synthetic_flat).reshape(syn_shape).astype(np.float32)

print("\nDenormalized (return space):")
print(f"  Synthetic: mean={synthetic_sequences.mean():.6f}, std={synthetic_sequences.std():.6f}")
print(f"  Real:      mean={sequences.mean():.6f}, std={sequences.std():.6f}")


# %% [markdown]
# <a id="9-unconditional-evaluation"></a>
#
# ## 9. 无条件生成评估
#
# 从三个维度评估生成数据：
#
# <a id="statistical-tests"></a>
#
# ### 统计检验
#
# - **Kolmogorov-Smirnov（KS）检验**：衡量两条经验累积分布函数（CDF）之间的最大距离。分布相同时取值为 0，完全分离时取值为 1；
#   因此，数值较小表示边际分布较为接近。
#
# - **相关性误差**：真实数据与合成数据的跨资产相关矩阵之间的平均绝对差，用于判断模型
#   是否学到行业相关性等依赖结构；
#
# - **自相关误差**：比较一阶滞后自相关。收益率 AC 接近零，符合弱式有效，但平方收益率
#   通常具有正 AC，反映波动率聚集。表现良好的生成器应保留这些典型事实。
#
# <a id="visual-comparison"></a>
#
# ### 可视化比较
#
# - **PCA/t-SNE**：将高维序列投影到二维空间。若生成器捕捉到数据流形，真实分布与合成
#   分布应相互重叠。
#
# <a id="utility-tstr"></a>
#
# ### 效用评估（TSTR）
#
# - **TSTR**：在合成数据上训练分类器，再用真实数据测试。准确率越高，说明合成数据越
#   适合后续 ML 任务，这是最终的实际效用检验。


# %%
def evaluate_statistics(real_data: np.ndarray, synthetic_data: np.ndarray) -> dict:
    """比较真实数据与合成数据的分布性质。"""
    n_assets = real_data.shape[2]
    real_flat = real_data.reshape(-1, n_assets)
    syn_flat = synthetic_data.reshape(-1, n_assets)

    # 对每个资产执行 KS 检验
    ks_stats = [stats.ks_2samp(real_flat[:, i], syn_flat[:, i])[0] for i in range(n_assets)]

    # 比较相关矩阵
    real_corr = np.corrcoef(real_flat.T)
    syn_corr = np.corrcoef(syn_flat.T)
    corr_error = np.mean(np.abs(real_corr - syn_corr))

    # 计算每个资产的一阶滞后自相关
    def autocorr(x, lag=1):
        return np.corrcoef(x[:-lag], x[lag:])[0, 1]

    real_ac = [autocorr(real_flat[:, i]) for i in range(n_assets)]
    syn_ac = [autocorr(syn_flat[:, i]) for i in range(n_assets)]
    ac_error = np.mean(np.abs(np.array(real_ac) - np.array(syn_ac)))

    # 下方每张图都对资产取均值；同时保留分布范围，使均值掩盖拟合不佳资产时能够看出来（标准 C18）。
    return {
        "n_assets": n_assets,
        "mean_ks_statistic": np.mean(ks_stats),
        "worst_ks_statistic": np.max(ks_stats),
        "best_ks_statistic": np.min(ks_stats),
        "mean_error": np.mean(np.abs(real_flat.mean(0) - syn_flat.mean(0))),
        "std_error": np.mean(np.abs(real_flat.std(0) - syn_flat.std(0))),
        "correlation_error": corr_error,
        "autocorrelation_error": ac_error,
        "worst_autocorrelation_error": np.max(np.abs(np.array(real_ac) - np.array(syn_ac))),
    }


stats_results = evaluate_statistics(sequences, synthetic_sequences)

print("\n=== Statistical Evaluation ===")
for key, value in stats_results.items():
    print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

# %% [markdown]
# **解读**：KS 统计量较低，表示资产的边际分布匹配较好。相关性误差检验跨资产依赖结构是否得到保留；自相关误差则检验
# 日收益率的弱序列相关性是否得到保留。
#
# 解读均值时，要结合旁边打印的取值范围，而不是孤立地看均值。打印的九个数值中有五个是均值：其中 KS 统计量、均值误差、
# 标准差误差和自相关误差是跨资产平均值；相关性误差则是对真实与合成相关矩阵对应元素的绝对差取平均，也就是跨资产对平均。
# 其余四个数值不是均值：`n_assets` 是资产数量；KS 的最大值与最小值，以及最大的自相关误差，都分别来自单个资产。
#
# 所有误差都是绝对误差，因此较小的均值不可能来自正负大误差相互抵消；它可能是多数小误差稀释了少数大误差。逐资产 KS 的
# 极值可以说明是否发生了这种情况：最大值接近均值，表示各资产的拟合较均匀；若最大值远高于均值，均值描述的只是模型处理较好的
# 资产，并掩盖了拟合不好的资产。逐资产自相关误差的最大值也应按同样方式解读。


# %%
fig = plot_fidelity_comparison(
    sequences,
    synthetic_sequences,
    title="Diffusion-TS: Real vs Synthetic Distribution",
    n_samples=500,
    flatten_method="flatten",  # 展平全部时间步，比较完整序列
)
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic sequences. In the PCA projection "
    "both sets sit in one dense cluster at the origin, with scattered real outliers far "
    "from it in several directions and a few synthetic ones closer in. In the t-SNE "
    "projection the two sets are interleaved across the whole area with no region "
    "belonging to only one of them.",
)

# %% [markdown]
# **结果解读**：PCA/t-SNE 点云相互重叠，表明合成序列与真实数据位于特征空间的相同区域。
# 明显空缺或孤立簇表示可能遗漏了某些市场状态。

# %% [markdown]
# <a id="tstr-evaluation"></a>
#
# ### TSTR 评估
#
# 使用**极端波动分类**评估后续效用：预测下一日绝对收益率是否超过第 90 百分位。
#
# **重要背景**：这是一个类别严重不平衡的任务。阈值取自*训练集*绝对收益率的高分位数，因此按定义，只有训练窗口中的尾部比例
# 属于正类。将该阈值用于波动较平缓的留出期后，超过阈值的测试日会更少；即使分类器从不预测正类，也会因此得到很高的准确率。
# 下方会打印这两个比例。应查看**TSTR 比率**（合成数据模型与真实数据模型之比），而不是原始准确率。


# %%
def tstr_evaluation(train_data, holdout_data, synthetic_data):
    """对采用第 90 百分位阈值的极端波动分类执行 TSTR。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support

    train_returns = train_data[:, -1, 0]
    threshold = np.percentile(np.abs(train_returns), 90)

    X_train_real = train_data[:, :-1, :].reshape(len(train_data), -1)
    y_train_real = (np.abs(train_returns) > threshold).astype(int)

    X_train_syn = synthetic_data[:, :-1, :].reshape(len(synthetic_data), -1)
    y_train_syn = (np.abs(synthetic_data[:, -1, 0]) > threshold).astype(int)

    X_test = holdout_data[:, :-1, :].reshape(len(holdout_data), -1)
    y_test = (np.abs(holdout_data[:, -1, 0]) > threshold).astype(int)

    scaler_r = StandardScaler()
    X_tr_s = scaler_r.fit_transform(X_train_real)
    X_te_r = scaler_r.transform(X_test)

    scaler_s = StandardScaler()
    X_ts_s = scaler_s.fit_transform(X_train_syn)
    X_te_s = scaler_s.transform(X_test)

    model_r = LogisticRegression(max_iter=1000)
    model_r.fit(X_tr_s, y_train_real)
    acc_real = model_r.score(X_te_r, y_test)
    y_pred_real = model_r.predict(X_te_r)
    prec_r, rec_r, f1_r, _ = precision_recall_fscore_support(
        y_test, y_pred_real, average="binary", zero_division=0
    )

    if len(np.unique(y_train_syn)) < 2:
        acc_syn = (y_test == int(y_train_syn.mean() > 0.5)).mean()
        prec_s, rec_s, f1_s = 0, 0, 0
    else:
        model_s = LogisticRegression(max_iter=1000)
        model_s.fit(X_ts_s, y_train_syn)
        acc_syn = model_s.score(X_te_s, y_test)
        y_pred_syn = model_s.predict(X_te_s)
        prec_s, rec_s, f1_s, _ = precision_recall_fscore_support(
            y_test, y_pred_syn, average="binary", zero_division=0
        )

    return {
        "accuracy_real": acc_real,
        "accuracy_synthetic": acc_syn,
        "precision_real": prec_r,
        "precision_synthetic": prec_s,
        "recall_real": rec_r,
        "recall_synthetic": rec_s,
        "f1_real": f1_r,
        "f1_synthetic": f1_s,
        "tstr_ratio": acc_syn / acc_real if acc_real > 0 else 0,
        "positive_rate": y_test.mean(),
        "baseline_accuracy": 1 - y_test.mean(),
        "n_test_samples": len(y_test),
    }


tstr_results = tstr_evaluation(sequences, holdout_sequences, synthetic_sequences)

print("\n=== TSTR Evaluation: Extreme-Move Classification ===")
print("  Task: Predict |return| > 90th percentile")
print(
    f"  Test samples: {tstr_results['n_test_samples']:,} ({tstr_results['positive_rate']:.1%} positive)"
)
print(f"  Naive baseline: {tstr_results['baseline_accuracy']:.1%} (always predict 'normal')")
print()
print(f"  {'Metric':<12} {'Real-Trained':>14} {'Synth-Trained':>14}")
print(f"  {'-' * 42}")
print(
    f"  {'Accuracy':<12} {tstr_results['accuracy_real']:>14.1%} {tstr_results['accuracy_synthetic']:>14.1%}"
)
print(
    f"  {'Precision':<12} {tstr_results['precision_real']:>14.1%} {tstr_results['precision_synthetic']:>14.1%}"
)
print(
    f"  {'Recall':<12} {tstr_results['recall_real']:>14.1%} {tstr_results['recall_synthetic']:>14.1%}"
)
print(f"  {'F1':<12} {tstr_results['f1_real']:>14.1%} {tstr_results['f1_synthetic']:>14.1%}")
print()
print(f"  TSTR Ratio: {tstr_results['tstr_ratio']:.3f}")

# %% [markdown]
# **解读**：TSTR 比率是一个准确率除以另一个准确率，只说明两种模型的相对表现，并不能说明任一模型是否有效。两个模型都未达到
# 基准时，和两个模型都成功时一样，也可能得到 1；而且，上方打印的两种准确率都没有达到旁边的朴素基准。精确率和召回率可以区分
# 模型是否找到了罕见的大幅变动，还是始终预测负类；测试样本中的正类只有几个百分点，因此准确率无法作出这种区分。
#
# **交易背景**：极端波动预测依赖波动率聚集，因此本节原本要检验合成路径是否包含这一特征。该比率基于准确率；只有两个模型都超过
# 这一指标对应的朴素基准时，比率接近 1 才能回答这一问题。如果两个模型都未达到基准，比率就不能说明是否保留了波动率聚集。此时应
# 查看精确率和召回率：它们是在正类上计算的，能区分模型是否找到了部分极端变动，还是从未预测正类；在当前正类占比下，准确率无法
# 作出这种区分。前面报告的一阶自相关也不能回答该问题，因为它计算的是收益率而非收益率平方的自相关。

# %% [markdown]
# <a id="sample-sequences-and-decomposition"></a>
#
# ### 样本序列与分解结果
#
# 可视化合成路径示例及模型内部的趋势-季节分解。该分解展示在给定噪声水平下，模型分别
# 归因于缓慢漂移与周期模式的部分。

# %% [markdown]
# 左侧的日收益率显示瞬时变化；右侧的累计序列显出漂移，而收益率图会将其隐藏。
#
# 要绘制的窗口是随机抽取的，而不是从数组开头顺序取出。序列由相互重叠的滚动窗口组成，因此前 10 个窗口从连续日期开始：
# 它们只是同一小段历史以 9 天步长重复取样，并非 10 个独立样本；若这两周较为平静，真实数据面板看起来就会比其来源数据更平稳。

# %%
n_sample_paths = 10

# 使用独立的随机数生成器抽样，不会改变 Notebook 其余部分的随机状态。
path_rng = np.random.default_rng(SEED)
real_idx = path_rng.choice(len(sequences), size=n_sample_paths, replace=False)
synth_idx = path_rng.choice(len(synthetic_sequences), size=n_sample_paths, replace=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)

# 上排：真实数据
for i in real_idx:
    axes[0, 0].plot(sequences[i, :, 0], color=COLORS["blue"], alpha=0.4, linewidth=0.8)
    axes[0, 1].plot(sequences[i, :, 0].cumsum(), color=COLORS["blue"], alpha=0.4, linewidth=0.8)
axes[0, 0].set_ylabel("Daily Return")
axes[0, 0].set_title("Real - Daily Returns")
axes[0, 1].set_ylabel("Cumulative Return")
axes[0, 1].set_title("Real - Cumulative")
for ax in axes[0]:
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

# 下排：合成数据
for i in synth_idx:
    axes[1, 0].plot(synthetic_sequences[i, :, 0], color=COLORS["copper"], alpha=0.4, linewidth=0.8)
    axes[1, 1].plot(
        synthetic_sequences[i, :, 0].cumsum(), color=COLORS["copper"], alpha=0.4, linewidth=0.8
    )
axes[1, 0].set_ylabel("Daily Return")
axes[1, 0].set_xlabel("Time Step")
axes[1, 0].set_title("Synthetic - Daily Returns")
axes[1, 1].set_ylabel("Cumulative Return")
axes[1, 1].set_xlabel("Time Step")
axes[1, 1].set_title("Synthetic - Cumulative")
for ax in axes[1]:
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

# 统一 y 轴范围，保证比较公平
for col in range(2):
    ymin = min(axes[0, col].get_ylim()[0], axes[1, col].get_ylim()[0])
    ymax = max(axes[0, col].get_ylim()[1], axes[1, col].get_ylim()[1])
    axes[0, col].set_ylim(ymin, ymax)
    axes[1, col].set_ylim(ymin, ymax)

fig.suptitle("Real vs synthetic sample paths (asset 0)", fontsize=12)
show_with_alt(
    fig,
    "Four panels of ten overlaid paths each, sharing a vertical scale by column so the "
    "two rows can be compared directly: real daily returns on the top left with their "
    "cumulative sum on the top right, and the synthetic equivalents below them. Each "
    "panel has a dashed line at zero, and the right-hand panels plot the running sum "
    "of each window's returns across the window rather than the returns themselves.",
)

# %% [markdown]
# **解读**：每组随机抽取 10 个窗口，并按列共用尺度。应比较两行在日收益率及其累计值上的离散范围，而不是追踪某一条具体曲线。
#
# 不应依据这 10 条路径对总体作出任何方向的结论：10 个窗口样本很少，而且真实窗口彼此重叠，因此它们包含的独立信息少于
# 10 条互不重叠的路径所暗示的数量。上方统计检验中的 KS 统计量和相关性误差才是对这些无条件样本的总体比较。
#
# 下方的市场状态直方图不属于这组比较：它们绘制的是 `regime_samples`，这些样本是在分类器引导下单独生成的，而且没有应用此处的
# 方差缩放，因此衡量的是条件生成，与 `synthetic_sequences` 无关。

# %%
# 使用 Matplotlib 纵向排列趋势、季节与残差分解
with torch.no_grad():
    sample_batch = tensor_data[:4]
    # 在中等噪声水平（t=T/4）展示分解结果
    t_vis = CONFIG["timesteps"] // 4
    trend, season, residual, x_noised = ema.ema_model.return_components(sample_batch, t_vis)

asset_idx = 0
components = [
    (trend[0, :, asset_idx].cpu().numpy(), "Trend", COLORS["blue"]),
    (season[0, :, asset_idx].cpu().numpy(), "Seasonal", COLORS["amber"]),
    (residual[0, :, asset_idx].cpu().numpy(), "Residual", COLORS["copper"]),
]

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
for ax, (data, label, color) in zip(axes, components, strict=False):
    ax.plot(data, color=color, linewidth=1)
    ax.set_ylabel(label)
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)

axes[-1].set_xlabel("Time Step")
fig.suptitle("Trend, seasonal and residual components at one noise level", fontsize=12)
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis, each on its own vertical scale. The "
    "trend panel is one smooth curve, almost flat before bending downward in the last "
    "third. The seasonal panel oscillates rapidly around zero. The residual panel also "
    "oscillates around zero but on a scale more than an order of magnitude larger than "
    "either of the other two.",
)

# %% [markdown]
# **解读**：趋势分量承载缓慢漂移，季节分量承载周期振荡，残差分量则承载两者都无法解释的部分。该分解类似经典 STL，但它是在
# 扩散框架内端到端学习得到的，而不是预先规定的。
#
# 阅读形态之前，应先看纵轴尺度。在当前噪声水平下，残差远大于趋势与季节分量之和，因此模型在此重构的大部分内容都没有被
# 可解释分量说明。这是选择该噪声水平的结果：样本取自扩散进度的四分之一处，此时仍有大量噪声，对应地，可归因的结构较少。
# 当 $t$ 更大时，分解结果中的噪声会进一步增加。


# %% [markdown]
# <a id="10-regime-conditional-generation"></a>
#
# ## 10. 市场状态条件生成
#
# 本节为条件扩散模型实现**分类器引导**：
#
# 1. 在 SPY 收益率上拟合高斯 HMM，识别市场状态；
# 2. 在带市场状态标签的加噪序列上训练分类器；
# 3. 采样时计算 $\nabla_x \log p(\text{regime}|x_t)$，将去噪轨迹推向目标状态。
#
# <a id="hidden-markov-models-for-regime-detection"></a>
#
# ### 使用隐马尔可夫模型识别市场状态
#
# **隐马尔可夫模型（HMM）**假设市场在不可观测状态之间循环，每个状态对应不同的收益率分布。高斯 HMM 假设各状态
# 具有不同均值与方差。给定观测收益率后，Viterbi 算法推断最可能的状态序列。
#
# 这里使用简单的 2 状态 HMM，为条件生成提供标签。**第 9 章（基于模型的特征提取）**
# 将深入讨论 HMM，包括：
# - 用于波动率预测的多状态模型；
# - 状态切换策略；
# - 与马尔可夫切换 GARCH 的比较。

# %%
# 在训练期 SPY 收益率，即第一个资产上拟合 HMM
spy_returns = returns[:, 0].reshape(-1, 1)

hmm = GaussianHMM(
    n_components=CONFIG["n_regimes"], covariance_type="full", n_iter=200, random_state=42
)
hmm.fit(spy_returns)

regime_labels = hmm.predict(spy_returns)
regime_means = hmm.means_.flatten()
regime_vols = np.sqrt(hmm.covars_.flatten())

# 按波动率对市场状态排序（0=低波动，1=高波动）
sort_idx = np.argsort(regime_vols)
label_map = {old: new for new, old in enumerate(sort_idx)}
regime_labels = np.array([label_map[r] for r in regime_labels])

regime_names = ["Low-Vol", "High-Vol"]  # 使用 2 个市场状态，使区分更清晰
print("\nHMM Regime Detection (SPY):")
for i in range(CONFIG["n_regimes"]):
    mask = regime_labels == i
    print(
        f"  {regime_names[i]}: {mask.sum():,} days, "
        f"mean={regime_means[sort_idx[i]]:.4f}, vol={regime_vols[sort_idx[i]]:.4f}"
    )

# %% [markdown]
# <a id="label-training-sequences-by-majority-regime"></a>
#
# ### 按占多数的市场状态标记训练序列
#
# 每条长度为 $L$ 的训练序列跨越多个交易日。使用窗口内覆盖天数最多的市场状态作为标签。

# %%
seq_len = CONFIG["seq_length"]
n_seq = len(returns) - seq_len + 1

# 使用窗口最后一天的标签，比多数投票更能保留少数市场状态
seq_regime_labels = np.array([regime_labels[i + seq_len - 1] for i in range(n_seq)], dtype=np.int64)

# 检查样本不足的市场状态，必要时合并
MIN_SEQUENCES = 20
regime_counts = {i: (seq_regime_labels == i).sum() for i in range(CONFIG["n_regimes"])}
active_regimes = [i for i, c in regime_counts.items() if c >= MIN_SEQUENCES]

if len(active_regimes) < CONFIG["n_regimes"]:
    print(f"\nWarning: Only {len(active_regimes)} regimes have >= {MIN_SEQUENCES} sequences")
    # 将样本不足的市场状态合并到波动率最接近的活跃状态
    for i in range(CONFIG["n_regimes"]):
        if i not in active_regimes:
            # 按波动率合并到最近的活跃状态
            nearest = min(
                active_regimes,
                key=lambda a: abs(regime_vols[sort_idx[a]] - regime_vols[sort_idx[i]]),
            )
            seq_regime_labels[seq_regime_labels == i] = nearest
            print(
                f"  Merged {regime_names[i]} ({regime_counts[i]} seq) into {regime_names[nearest]}"
            )

    # 将标签重新映射到连续整数区间
    unique_labels = sorted(set(seq_regime_labels))
    label_remap = {old: new for new, old in enumerate(unique_labels)}
    seq_regime_labels = np.array([label_remap[l] for l in seq_regime_labels], dtype=np.int64)
    n_active_regimes = len(unique_labels)
    active_regime_names = [regime_names[l] for l in unique_labels]
else:
    n_active_regimes = CONFIG["n_regimes"]
    active_regime_names = regime_names

print(f"\nSequence regime distribution ({n_active_regimes} active regimes):")
for i in range(n_active_regimes):
    count = (seq_regime_labels == i).sum()
    print(f"  {active_regime_names[i]}: {count} sequences ({count / len(seq_regime_labels):.1%})")


# %% [markdown]
# <a id="regime-classifier-on-noised-data"></a>
#
# ### 在加噪数据上训练市场状态分类器
#
# 分类器必须处理加噪序列 $x_t$，而不是干净数据，因为采样时需要对部分去噪样本计算梯度。
# 这里复用 Diffusion-TS 的编码器架构，并增加注意力池化头执行分类。


# %%
class GroupNorm32(nn.GroupNorm):
    """用 float32 计算 GroupNorm，再转换回输入数据类型。"""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(input.float()).type(input.dtype)


# %%
class QKVAttention(nn.Module):
    """供注意力池化使用的 QKV 注意力。"""

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        bs, width, length = qkv.shape
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum(
            "bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length)
        )
        return a.reshape(bs, -1, length)


# %%
class AttentionPool(nn.Module):
    """通过注意力池化把序列聚合为单个向量。"""

    def __init__(self, embed_dim, num_heads_channels, output_dim=None):
        super().__init__()
        self.qkv_proj = nn.Conv1d(embed_dim, 3 * embed_dim, 1)
        self.c_proj = nn.Conv1d(embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_ = x.shape
        x = x.reshape(b, c, -1)
        x = torch.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


# %%
class RegimeClassifier(nn.Module):
    """用于加噪时间序列的 Transformer 分类器。"""

    def __init__(
        self,
        feature_size,
        seq_length,
        num_classes=3,
        n_layer_enc=2,
        n_embd=64,
        n_heads=4,
        num_head_channels=8,
    ):
        super().__init__()
        self.emb = Conv_MLP(feature_size, n_embd)
        self.encoder = Encoder(n_layer_enc, n_embd, n_heads)
        self.pos_enc = LearnablePositionalEncoding(n_embd, max_len=seq_length)

        # 编码器输出为 (B,seq,n_embd)，进入 Conv1d 前转为 (B,n_embd,seq)
        self.out = nn.Sequential(
            Transpose((1, 2)),
            GroupNorm32(32, n_embd),
            nn.SiLU(),
            AttentionPool(n_embd, num_head_channels, num_classes),
        )

    def forward(self, x, t):
        emb = self.emb(x)
        inp_enc = self.pos_enc(emb)
        output = self.encoder(inp_enc, t)
        return self.out(output)


# %% [markdown]
# <a id="train-the-classifier"></a>
#
# ### 训练分类器
#
# 训练时在随机时间步对序列加噪，再做分类。分类器必须学会在高噪声下识别市场状态特征，
# 才能在采样时提供有效梯度信号。

# %%
classifier = RegimeClassifier(
    feature_size=n_assets,
    seq_length=CONFIG["seq_length"],
    num_classes=n_active_regimes,
    n_layer_enc=CONFIG["n_layer_enc"],
    n_embd=CONFIG["d_model"],
    n_heads=CONFIG["n_heads"],
).to(device)

cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=CONFIG["classifier_lr"])

# 准备带标签的数据集
labels_tensor = torch.LongTensor(seq_regime_labels).to(device)
cls_dataset = TensorDataset(tensor_data, labels_tensor)
cls_loader = DataLoader(cls_dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)
cls_iter = cycle(cls_loader)

print(f"\nTraining regime classifier for {CONFIG['classifier_epochs']} epochs...")

for step in range(CONFIG["classifier_epochs"]):
    classifier.train()
    total_loss = 0.0

    for _ in range(grad_accum):
        batch_x, batch_y = next(cls_iter)

        # 对批次执行前向加噪
        t = torch.randint(
            0, diffusion_model.num_timesteps, (batch_x.shape[0],), device=device
        ).long()
        noise = torch.randn_like(batch_x)
        x_noised = diffusion_model.q_sample(batch_x, t, noise)

        logits = classifier(x_noised, t)
        loss = F.cross_entropy(logits, batch_y) / grad_accum
        loss.backward()
        total_loss += loss.item()

    cls_optimizer.step()
    cls_optimizer.zero_grad()

    if (step + 1) % 100 == 0 or step == 0:
        print(
            f"  Epoch {step + 1}/{CONFIG['classifier_epochs']}: Loss = {total_loss:.4f}", flush=True
        )

print("Classifier training complete.")


# %% [markdown]
# <a id="classifier-guidance-function"></a>
#
# ### 分类器引导函数
#
# `cond_fn` 计算 $\nabla_x \log p(y|x_t)$，即目标市场状态的分类器对数概率相对于
# 加噪输入的梯度。该梯度引导扩散采样，使生成序列更接近分类器识别出的目标状态。


# %%
def make_cond_fn(classifier, target_regime, scale=1.0, temperature=1.0):
    """构造分类器引导的条件函数。

    参数：
        classifier: 经过训练的市场状态分类器
        target_regime: 目标市场状态索引
        scale: 梯度尺度；值越高，越能将样本引向目标状态
        temperature: Softmax 温度；值越高，分类器越平滑，生成样本的多样性越高
    """

    def cond_fn(x, t, **kwargs):
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            logits = classifier(x_in, t)
            # 温度越高，概率分布越平滑，置信度越低
            log_probs = F.log_softmax(logits / temperature, dim=-1)
            target = torch.full(
                (x.shape[0],), target_regime, device=x.device, dtype=torch.long
            )
            selected = log_probs[range(len(logits)), target]
            return torch.autograd.grad(selected.sum(), x_in)[0] * scale

    return cond_fn


# %% [markdown]
# <a id="generate-regime-conditional-samples"></a>
#
# ### 生成市场状态条件样本
#
# 对每个市场状态，使用分类器引导生成合成序列，再将生成样本的波动率特征与该状态
# 的历史数据比较。

# %%
# N_COND 在上方参数单元格中设置

regime_samples = {}
for regime_id in range(n_active_regimes):
# 各市场状态专用的引导设置
    settings = CONFIG["guidance_settings"].get(
        regime_id, {"scale": 0.5, "temperature": 1.0, "eta": 0.5}
    )
    print(f"\nGenerating {N_COND} samples for regime: {active_regime_names[regime_id]}...")
    print(
        f"  Guidance: scale={settings['scale']}, temp={settings['temperature']}, eta={settings['eta']}"
    )

    cond_fn = make_cond_fn(
        classifier, regime_id, scale=settings["scale"], temperature=settings["temperature"]
    )

    with torch.no_grad():
        samples = (
            ema.ema_model.generate_mts(
                batch_size=N_COND,
                cond_fn=cond_fn,
                eta=settings["eta"],
            )
            .detach()
            .cpu()
            .numpy()
        )

    # 注意：此处不应用 VARIANCE_SCALE_FACTOR。分类器引导已经调整方差，且容易放大
    # 少数市场状态的方差。方差缩放只用于原始模型输出偏低的无条件样本。

    # 反归一化
    samples_flat = samples.reshape(-1, n_assets)
    samples_denorm = scaler.inverse_transform(samples_flat).reshape(samples.shape)
    regime_samples[regime_id] = samples_denorm.astype(np.float32)

    vol = np.std(samples_denorm[:, :, 0])
    print(f"  {active_regime_names[regime_id]}: generated vol = {vol:.4f}")


# %% [markdown]
# <a id="compare-regime-conditional-statistics"></a>
#
# ### 比较市场状态条件统计量
#
# 对每个市场状态，将生成样本的波动率与平均收益同带有相同状态标签的历史序列比较。

# %%
# 参考：无条件合成样本的波动率
uncond_vol = np.std(synthetic_sequences[:, :, 0])
real_vol = np.std(sequences[:, :, 0])

print("\n=== Regime-Conditional Evaluation ===")
print(f"Reference: Real vol={real_vol:.4f}, Unconditional synth vol={uncond_vol:.4f}")
print("Guidance settings: regime-specific (see above)")
print()
print(
    f"{'Regime':<12} {'Hist Vol':>10} {'Gen Vol':>10} {'Vol Ratio':>10} {'Hist Mean':>10} {'Gen Mean':>10}"
)
print("-" * 66)

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    hist_vol = np.std(hist_seqs[:, :, 0])
    gen_vol = np.std(gen_seqs[:, :, 0])
    vol_ratio = gen_vol / hist_vol
    hist_mean = np.mean(hist_seqs[:, :, 0])
    gen_mean = np.mean(gen_seqs[:, :, 0])

    print(
        f"{active_regime_names[regime_id]:<12} {hist_vol:>10.4f} {gen_vol:>10.4f} {vol_ratio:>10.2f}x "
        f"{hist_mean:>10.6f} {gen_mean:>10.6f}"
    )

# %%
# 诊断每条序列的波动率分布
print("\n=== Per-Sequence Volatility Distribution ===")
print(
    f"{'Regime':<12} {'Source':<10} {'Min':>8} {'25%':>8} {'50%':>8} {'75%':>8} {'Max':>8} {'Kurtosis':>10}"
)
print("-" * 80)

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_vols = np.std(sequences[mask][:, :, 0], axis=1)
    gen_vols = np.std(regime_samples[regime_id][:, :, 0], axis=1)

    for name, vols in [("Historical", hist_vols), ("Generated", gen_vols)]:
        pcts = np.percentile(vols, [0, 25, 50, 75, 100])
        kurt = calc_kurtosis(vols)
        print(
            f"{active_regime_names[regime_id]:<12} {name:<10} {pcts[0]:>8.4f} {pcts[1]:>8.4f} "
            f"{pcts[2]:>8.4f} {pcts[3]:>8.4f} {pcts[4]:>8.4f} {kurt:>10.2f}"
        )

# %% [markdown]
# **解读**：分类器引导区分了不同市场状态。解读上表时，应结合它同时呈现的三方面信息。
#
# 1. **方差缩放**：在归一化空间中，模型生成样本的方差小于真实序列。这对基于趋势和季节分解构建的扩散模型而言是预期现象，
#    因为平滑分量无法承载高频变化。因此，本 Notebook 事后对样本方差进行缩放，使其匹配训练分布。所需缩放比率已在上方打印。
#
# 2. **占多数的市场状态**：无条件样本本来就与低波动状态相似，因此只需温和引导，生成样本的波动率便接近历史水平。
#
# 3. **占少数的市场状态**：分类器梯度必须施加更强推动，才能让样本进入高波动状态；这种推动本身也会增加方差。上表中的波动率
#    比率正是用来衡量结果是否过冲。
#
# **引导尺度调节**：提高引导尺度能进一步拉开状态差异，但也会增加方差。各状态的设置保存在配置单元的 `guidance_settings` 中，
# 少数类特意采用比多数类更弱的引导，避免样本坍塌到极端波动率。

# %% [markdown]
# 真实序列与生成序列并排显示，每行对应一个市场状态。所有面板共用 y 轴，因此不同状态之间、以及真实与生成数据之间的波动率差异
# 来自图中数据本身，而不是坐标轴尺度不同。

# %%
sns.set_style("whitegrid")

fig, axes = plt.subplots(
    n_active_regimes,
    2,
    figsize=(10, 3 * n_active_regimes),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
if n_active_regimes == 1:
    axes = axes.reshape(1, 2)

regime_colors = {"hist": COLORS["blue"], "gen": COLORS["copper"]}
n_paths = 10

for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    # 左图：历史路径
    ax_hist = axes[regime_id, 0]
    for j in range(min(n_paths, len(hist_seqs))):
        ax_hist.plot(hist_seqs[j, :, 0], color=regime_colors["hist"], alpha=0.5, linewidth=0.8)
    ax_hist.set_ylabel(f"{active_regime_names[regime_id]}\nDaily Return")
    ax_hist.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)
    sns.despine(ax=ax_hist)

    # 右图：生成路径
    ax_gen = axes[regime_id, 1]
    for j in range(min(n_paths, len(gen_seqs))):
        ax_gen.plot(gen_seqs[j, :, 0], color=regime_colors["gen"], alpha=0.5, linewidth=0.8)
    ax_gen.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5, alpha=0.5)
    sns.despine(ax=ax_gen)

# 列标题不显示波动率数值：下下个单元会绘制完整的逐状态分布，这正是前两幅图所代表的总体信息。
axes[0, 0].set_title("Historical")
axes[0, 1].set_title("Generated")
axes[-1, 0].set_xlabel("Time Step")
axes[-1, 1].set_xlabel("Time Step")
fig.suptitle("Historical and generated daily returns by regime", fontsize=12)
show_with_alt(
    fig,
    "A two-by-two grid of daily return paths sharing one vertical scale: historical on "
    "the left, generated on the right, the low-volatility regime on the top row and the "
    "high-volatility regime on the bottom. The historical low-volatility panel stays in "
    "a much narrower band than the historical high-volatility one. Both generated "
    "panels swing wider than either historical panel, and they widen toward the right "
    "of the time axis.",
)

# %% [markdown]
# **解读**：两个历史面板呈现出与状态标签一致的差异：低波动状态明显比高波动状态平稳。生成数据的两个面板则很难用肉眼区分，
# 且二者的取值范围都宽于对应的历史数据。
#
# 每个面板只有 10 条路径，样本不足以据此下结论；因此下一张图会比较同一批市场状态条件样本的完整波动率分布，检验引导本应产生的
# 状态差异是否出现。判断这张图的含义之前，应先看下一张图。
#
# 这张图呈现了分布统计无法体现的一点：生成路径从左向右逐渐变宽，而历史路径没有这种现象。窗口位置越靠后、波动率越大的现象
# 是采样器造成的伪影，并非市场状态本身的性质。

# %%
# 汇总全部波动率，以设置共用分箱
all_hist_vols = []
all_gen_vols = []
for regime_id in range(n_active_regimes):
    mask = seq_regime_labels == regime_id
    all_hist_vols.extend(np.std(sequences[mask][:, :, 0], axis=1))
    all_gen_vols.extend(np.std(regime_samples[regime_id][:, :, 0], axis=1))

all_vols = np.concatenate([all_hist_vols, all_gen_vols])
bins = np.linspace(all_vols.min(), all_vols.max(), 31)

# %%
# 比较波动率分布；各市场状态共用 x 轴
fig, axes = plt.subplots(
    1,
    n_active_regimes,
    figsize=(5 * n_active_regimes, 4),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)
if n_active_regimes == 1:
    axes = [axes]

for regime_id, ax in enumerate(axes):
    mask = seq_regime_labels == regime_id
    hist_seqs = sequences[mask]
    gen_seqs = regime_samples[regime_id]

    hist_vols = np.std(hist_seqs[:, :, 0], axis=1)
    gen_vols = np.std(gen_seqs[:, :, 0], axis=1)

    ax.hist(
        hist_vols,
        bins=bins,
        alpha=0.6,
        label=f"Historical (μ={hist_vols.mean():.4f})",
        color=COLORS["blue"],
        density=True,
    )
    ax.hist(
        gen_vols,
        bins=bins,
        alpha=0.6,
        label=f"Generated (μ={gen_vols.mean():.4f})",
        color=COLORS["copper"],
        density=True,
    )
    ax.set_xlabel("Sequence Volatility (std)")
    ax.set_title(f"{active_regime_names[regime_id]}")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)

axes[0].set_ylabel("Density")
fig.suptitle("Sequence volatility distributions, historical and generated", fontsize=12)
show_with_alt(
    fig,
    "Two overlaid histograms of per-sequence volatility, one panel per regime, with "
    "each panel's legend giving the two means. In both panels the generated "
    "distribution covers the same range as the historical one and overlaps it "
    "substantially, while sitting further right, with more weight in the upper tail "
    "and a higher mean.",
)


# %% [markdown]
# <a id="11-save-samples-model-checkpoint-saved-after-training"></a>
#
# ## 11. 保存样本；模型检查点已在训练后保存

# %%
# 保存样本与元数据；模型检查点已在训练部分保存
samples_dir = OUTPUT_DIR / "samples"
samples_dir.mkdir(parents=True, exist_ok=True)

np.save(samples_dir / "synthetic_sequences.npy", synthetic_sequences)
np.save(samples_dir / "holdout_returns.npy", holdout_returns)
np.save(samples_dir / "train_returns.npy", returns)
np.save(samples_dir / "historical_sequences.npy", sequences)
np.save(samples_dir / "seq_regime_labels.npy", seq_regime_labels)

# 保存市场状态条件样本
for regime_id, samples in regime_samples.items():
    np.save(samples_dir / f"regime_{regime_id}_samples.npy", samples)
np.save(samples_dir / "active_regime_names.npy", np.array(active_regime_names))

# 保存评估元数据
metadata = {
    "created_at": datetime.now(UTC).isoformat(),
    "config": CONFIG,
    "n_samples": N_SYNTHETIC,
    "evaluation": {
        "mean_ks_statistic": stats_results["mean_ks_statistic"],
        "correlation_error": stats_results["correlation_error"],
        "autocorrelation_error": stats_results["autocorrelation_error"],
        "tstr_ratio": tstr_results["tstr_ratio"],
    },
}
with open(samples_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)

print(f"Saved samples to: {samples_dir}/")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. **可解释分解**：Diffusion-TS 将去噪预测分解为趋势（多项式）、季节（Fourier）与
#    残差分量，使生成器行为可检查；
#
# 2. **Fourier 损失保留频谱结构**：频域正则项促使模型匹配自相关与周期模式，这是生成
#    符合实际的金融时间序列的关键；
#
# 3. **分类器引导实现条件生成**：在加噪数据上单独训练分类器后，可将采样过程引导至特定市场状态（低波动或高波动），
#    从而使用合成数据针对不同状态开展压力测试。
#
# 4. **DDIM 快速采样**：将反向步骤从 500 减少到 50，在质量损失较小的情况下
#    提供约 10 倍加速，使生成过程更适合实际使用。
#
# **局限**：
# - 分类器引导的质量取决于市场状态标签的准确度，而此处使用的 HMM 较为简单；
# - 引导尺度需要针对具体应用调节；
# - 高维生成（此处有 20 个资产）计算成本较高，扩展到更大的资产范围会进一步增加成本。
#
# **下一步**：第 5.8 节将使用保真度、效用与隐私框架，系统评估各种合成数据生成器。
