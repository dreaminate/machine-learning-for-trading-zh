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
# # Tail-GAN：生成保留尾部风险的情景
#
# **第 5 章：合成数据生成**
# **对应小节**：5.4（时间序列 GAN）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/02_tailgan_tail_risk.py
# > ```
#
#
# ## 研究目的
#
# 本 Notebook 实现 Cont、Xu 与 Zhang（2022）的 **Tail-GAN**。该 GAN 架构使用可微排序，
# 在合成金融情景中保留 VaR、ES 等尾部风险特征。
#
# ## 学习目标
#
# - 理解可微排序如何让梯度穿过 VaR/ES 分位数计算；
# - 实现约束投影，强制满足 $W \cdot VaR \leq ES$；
# - 生成保留尾部风险结构的投资组合损益情景；
# - 使用 VaR/ES 相对误差评估生成质量。
#
# ## 教材位置
#
# 5.4 节讨论 Tail-GAN 如何直接针对特定风险指标，而不是做一般性的分布匹配，从而补充
# TimeGAN 未覆盖的目标。
#
# ## 先修条件
#
# 需要 ETF 数据。生成器将输出截断到 $[-1,1]$，因此收益率使用第 99 百分位归一化，并为
# 尾部留出空间。

# %%
"""Tail-GAN：生成保留尾部风险的情景（Cont et al., 2022）。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Image, display
from plotly.subplots import make_subplots

from data import load_etfs
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison

# %% tags=["parameters"]
N_EPOCHS = 3000
BATCH_SIZE = 1000
LATENT_DIM = 1000
N_COLS = 100  # 每个情景的时间步数
N_STRATEGIES = 32  # 静态投资组合数量
N_SCENARIO_MULTIPLIER = 10
RETRAIN = False  # 设为 True 可忽略本地模型检查点
SEED = 1

# %%
set_global_seeds(SEED)

# 路径
CHECKPOINT_PATH = get_output_dir(5, "tailgan") / "checkpoints" / "tailgan_model.pt"

# 计算设备
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

# %% [markdown]
# ## Tail-GAN 架构
#
# Tail-GAN 使用**可微排序**计算 VaR 和 ES，使梯度可以穿过分位数估计。生成器学习生成满足
# $W \cdot VaR \leq ES$ 的情景，以维持尾部风险结构。

# %%
ASSETS_DIR = get_chapter_dir(5) / "assets"
if (ASSETS_DIR / "tailgan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "tailgan_architecture.jpeg", width=800))

print(f"Device: {device}")

# %% [markdown]
# ## 1. 配置
#
# 超参数沿用 Zhang et al.（2022）：

# %%
CONFIG = {
    # 训练
    "n_epochs": N_EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr_D": 1e-7,
    "lr_G": 1e-6,
    "b1": 0.5,  # Adam beta1
    "b2": 0.999,  # Adam beta2
    # 架构
    "latent_dim": LATENT_DIM,
    "n_rows": 5,  # 每个情景的资产数
    "n_cols": N_COLS,  # 每个情景的时间步数
    # Tail-GAN 特有参数
    "temp": 0.01,  # Neural sort 温度参数
    "alphas": [0.05],  # VaR/ES 分位数
    "W": 10.0,  # 缩放参数
    "project": True,  # 投影到约束集合
    # 噪声分布
    "noise_name": "normal",  # "normal"；"t5" 表示 Student-t(5)
    # 策略
    "n_strategies": N_STRATEGIES,  # 投资组合策略数量
    "Cap": 10,  # 投资本金
}

# 派生形状
R_shape = (CONFIG["n_rows"], CONFIG["n_cols"])
print(f"Return matrix shape: {R_shape}")
print(f"Epochs: {CONFIG['n_epochs']}, Batch size: {CONFIG['batch_size']}")

# %% [markdown]
# ## 2. 加载数据
#
# 使用 ETF 收益率和投资组合策略生成损益情景。
#
# **重要**：收益率会缩放到生成器的 $[-1,1]$ 输出区间。这里使用较保守的缩放系数，使大多数
# 收益率位于边界以内，同时保留尾部结构。


# %%
def load_etf_returns() -> tuple[np.ndarray, float]:
    """加载用于生成情景的 ETF 收益率。

    返回：
        `(scaled_returns, scale_factor)`，其中：
        - `scaled_returns`：缩放到 `[-1,1]` 区间的收益率；
        - `scale_factor`：逆变换使用的乘数。
    """
    # 使用数据加载器，同时兼容 Docker 与本地路径
    df = load_etfs()

    # 计算收益率
    returns = (
        df.sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
        .filter(pl.col("return").is_not_null())
    )

    # 转为宽表格式
    pivot = (
        returns.pivot(values="return", index="timestamp", on="symbol")
        .drop("timestamp")
        .drop_nulls()
    )

    # 选择资产子集
    n_assets = CONFIG["n_rows"]
    data = pivot.select(pivot.columns[:n_assets]).to_numpy()

    # 将收益率缩放到生成器的 [-1,1] 输出区间
    # 使用绝对收益率的第 99 百分位作为缩放系数
    # 使约 99% 的收益率位于 [-0.5,0.5]，为尾部留出空间
    abs_returns = np.abs(data)
    scale_factor = np.percentile(abs_returns, 99) * 2  # 乘以 2，使目标区间为 [-0.5, 0.5]
    scaled_data = data / scale_factor

    print(f"Loaded returns: {data.shape} (days x assets)")
    print(f"Raw return range: [{data.min():.4f}, {data.max():.4f}]")
    print(f"Scale factor: {scale_factor:.4f}")
    print(f"Scaled return range: [{scaled_data.min():.4f}, {scaled_data.max():.4f}]")

    return scaled_data, scale_factor


returns_data, SCALE_FACTOR = load_etf_returns()

# %% [markdown]
# ## 3. 生成情景与策略
#
# 构造用于损益计算的收益率情景与投资组合策略。


# %%
def create_scenarios(returns: np.ndarray, n_scenarios: int, seq_len: int) -> np.ndarray:
    """从收益率构造滚动窗口情景。

    参数：
        returns: `(T,n_assets)` 日收益率；
        n_scenarios: 待构造的情景数；
        seq_len: 每个情景的长度。

    返回：
        scenarios: `(n_scenarios,n_assets,seq_len)` 收益率情景。
    """
    T, n_assets = returns.shape
    max_start = T - seq_len

    # 随机起点
    starts = np.random.randint(0, max_start, size=n_scenarios)

    scenarios = np.zeros((n_scenarios, n_assets, seq_len))
    for i, start in enumerate(starts):
        scenarios[i] = returns[start : start + seq_len].T

    return scenarios


# %% [markdown]
# ### 组合策略权重
#
# 构造随机多空投资组合，目标是保留其损益分布。


# %%
def create_strategies(n_strategies: int, n_assets: int) -> np.ndarray:
    """构造随机多空投资组合策略。

    随机权重按绝对值之和归一化为 1。

    参数：
        n_strategies: 投资组合策略数量；
        n_assets: 资产数量。

    返回：
        weights: `(n_strategies,n_assets)` 投资组合权重。
    """
    # 随机权重；空头仓位可取负值
    weights = np.random.randn(n_strategies, n_assets)
    # 对每个策略归一化
    weights = weights / np.abs(weights).sum(axis=1, keepdims=True)
    return weights


# 构造情景与策略
n_scenarios = CONFIG["batch_size"] * N_SCENARIO_MULTIPLIER
scenarios = create_scenarios(returns_data, n_scenarios, CONFIG["n_cols"])
strategies = create_strategies(CONFIG["n_strategies"], CONFIG["n_rows"])

print(f"Created {len(scenarios)} scenarios of shape {scenarios[0].shape}")
print(f"Created {len(strategies)} portfolio strategies")

# %% [markdown]
# ## 4. Neural Sort（可微排序）
#
# 可微排序使梯度能够穿过 VaR/ES 计算。


# %%
def deterministic_neural_sort(s: torch.Tensor, tau: float) -> torch.Tensor:
    """使用 Neural Sort 实现可微排序（Cont et al., 2022）。

    参数：
        s: 待排序输入，形状为 `(batch_size,n,1)`；
        tau: 松弛温度，值越小，排序越接近离散结果。

    返回：
        P_hat: 形状为 `(batch_size,n,n)` 的软置换矩阵。
    """
    n = s.size()[1]
    one = torch.ones((n, 1), device=s.device, dtype=s.dtype)

    # 两两绝对差
    A_s = torch.abs(s - s.permute(0, 2, 1))

    # 差值求和
    B = torch.matmul(A_s, torch.matmul(one, one.T))

    # 位置缩放
    scaling = n + 1 - 2 * (torch.arange(n, device=s.device, dtype=s.dtype) + 1)
    C = torch.matmul(s, scaling.unsqueeze(0))

    # 计算置换得分
    P_max = (C - B).permute(0, 2, 1)

    # 通过 Softmax 得到软置换矩阵
    P_hat = torch.nn.functional.softmax(P_max / tau, dim=-1)

    return P_hat


# %% [markdown]
# ## 5. 评分函数
#
# 以下评分函数用于施加 VaR/ES 约束。`S_quant` 相比通用 `S_stats`
# 具有更好的优化性质。


# %%
def G1_quant(v: torch.Tensor, W: float) -> torch.Tensor:
    """分位数得分中的 G1 项。"""
    return -W * v**2 / 2


def G2_quant(e: torch.Tensor, alpha: float) -> torch.Tensor:
    """分位数得分中的 G2 项。"""
    return alpha * e


def G2in_quant(e: torch.Tensor, alpha: float) -> torch.Tensor:
    """分位数得分中 G2 的积分项。"""
    return alpha * e**2 / 2


# %% [markdown]
# ### 分位数评分函数（Quantile Score Function）
#
# 核心评分函数将 VaR/ES 约束与指示函数结合。由于直接针对分位数风险，该形式比通用评分
# 规则更便于优化。


# %%
def S_quant(
    v: torch.Tensor, e: torch.Tensor, X: torch.Tensor, alpha: float, W: float
) -> torch.Tensor:
    """分位数专用评分函数（Cont et al., 2022）。

    该函数对 VaR 与 ES 施加约束，优化性质优于通用得分。

    参数：
        v: 形状为 `(n_strategies,)` 的 VaR estimate；
        e: 形状为 `(n_strategies,)` 的 ES estimate；
        X: 从 discriminator 转置得到的 PnL sample，形状为
           `(n_strategies,batch_size)`；
        alpha: Quantile level，例如 5% VaR 对应 0.05；
        W: 缩放参数。

    返回：
        score: scalar loss。
    """
    if alpha < 0.5:
        # 左尾，即损失
        indicator = (v.unsqueeze(1) >= X).float()
        rt = (
            (indicator - alpha) * (G1_quant(v.unsqueeze(1), W) - G1_quant(X, W))
            + (1.0 / alpha) * G2_quant(e.unsqueeze(1), alpha) * indicator * (v.unsqueeze(1) - X)
            + G2_quant(e.unsqueeze(1), alpha) * (e.unsqueeze(1) - v.unsqueeze(1))
            - G2in_quant(e.unsqueeze(1), alpha)
        )
    else:
        # 右尾，即收益
        alpha_inv = 1 - alpha
        indicator = (v.unsqueeze(1) <= X).float()
        rt = (
            (indicator - alpha_inv) * (G1_quant(v.unsqueeze(1), W) - G1_quant(X, W))
            + (1.0 / alpha_inv)
            * G2_quant(-e.unsqueeze(1), alpha_inv)
            * indicator
            * (X - v.unsqueeze(1))
            + G2_quant(-e.unsqueeze(1), alpha_inv) * (v.unsqueeze(1) - e.unsqueeze(1))
            - G2in_quant(-e.unsqueeze(1), alpha_inv)
        )

    return torch.mean(rt)


# %% [markdown]
# ## 6. 评分准则模块
#
# 封装 scoring function，供训练使用。


# %%
class ScoreCriterion(nn.Module):
    """汇总多个 tail probability 的 VaR/ES score。"""

    def __init__(self, alphas: list[float], W: float):
        super().__init__()
        self.alphas = alphas
        self.W = W

    def forward(self, PNL_validity: torch.Tensor, PNL: torch.Tensor) -> torch.Tensor:
        """计算所有配置 alpha 的 score 总和。

        参数
        ----
        PNL_validity
            `(n_strategies, 2*len(alphas))` VaR/ES estimate。
        PNL
            `(batch_size, n_strategies)` PnL。

        返回
        ----
        torch.Tensor
            scalar score；其绝对大小只在相同配置下可比。
        """
        loss = 0.0
        for i, alpha in enumerate(self.alphas):
            v = PNL_validity[:, 2 * i]
            e = PNL_validity[:, 2 * i + 1]
            loss = loss + S_quant(v, e, PNL.T, alpha, self.W)
        return loss


# %% [markdown]
# ## 7. PnL 计算
#
# 这是 `Transform.py` 的简化版本，用收益率计算投资组合损益。


# %%
def compute_pnl(R: torch.Tensor, strategies: torch.Tensor, Cap: float = 10.0) -> torch.Tensor:
    """从收益率情景计算投资组合损益。

    参数：
        R: `(batch_size,n_assets,n_cols)` 收益率情景；
        strategies: `(n_strategies,n_assets)` 投资组合权重；
        Cap: 投资本金。

    返回：
        PNL: `(batch_size,n_strategies)` 投资组合损益。
    """
    batch_size, n_assets, n_cols = R.shape

    # 将收益率转换为从 1 开始的价格
    ones = torch.ones(batch_size, n_assets, 1, device=R.device, dtype=R.dtype)
    prices = torch.cat([ones, R], dim=2)
    prices = torch.cumsum(prices, dim=2)

    # 每个策略的损益为权重 * 价格变动 * Cap 之和
    # 每个资产的价格变动等于终值减初值
    price_change = prices[:, :, -1] - prices[:, :, 0]  # (batch, n_assets)

    # 组合盈亏 = 各资产权重 × 价格变动 × Cap 之和
    # strategies: (n_strategies, n_assets)
    # price_change: (batch, n_assets)
    PNL = Cap * torch.matmul(price_change, strategies.T)  # (batch, n_strategies)

    return PNL


# %% [markdown]
# ## 8. 生成器架构
#
# 四层 MLP，使用 BatchNorm，并将输出截断到 $[-1,1]$。


# %%
class Generator(nn.Module):
    """Tail-GAN 教学版生成器。

    架构：`latent_dim -> 128 -> 256 -> 512 -> 1024 -> output`，使用 BatchNorm、
    LeakyReLU(0.2) 和 `[-1,1]` 截断。
    """

    def __init__(self, latent_dim: int, output_shape: tuple[int, int]):
        super().__init__()
        self.output_shape = output_shape
        output_dim = output_shape[0] * output_shape[1]

        def block(in_feat: int, out_feat: int, normalize: bool = True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """从噪声生成缩放空间中的收益率情景。

        参数
        ----
        z
            `(batch_size, latent_dim)` 噪声。

        返回
        ----
        torch.Tensor
            `(batch_size, n_assets, n_cols)`，元素位于 `[-1,1]`。
        """
        x = self.model(z)
        x = torch.clamp(x, min=-1, max=1)
        return x.view(x.shape[0], *self.output_shape)


# %% [markdown]
# ## 9. 判别器架构
#
# 输入排序后的损益，经过约束投影后输出 VaR/ES 估计值。


# %%
class Discriminator(nn.Module):
    """Tail-GAN 判别器（Cont et al., 2022）。

    架构为 `batch_size -> 256 -> 128 -> 2*len(alphas)`。使用 Neural Sort 实现可微排序，
    并把输出投影到约束集合 `W*v <= e`。
    """

    def __init__(
        self,
        batch_size: int,
        alphas: list[float],
        W: float,
        temp: float,
        project: bool,
        strategies: torch.Tensor,
        Cap: float,
    ):
        super().__init__()
        self.W = W
        self.alphas = alphas
        self.temp = temp
        self.do_project = project
        self.strategies = strategies
        self.Cap = Cap

        self.model = nn.Sequential(
            nn.Linear(batch_size, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 2 * len(alphas)),
        )

    def project_op(self, validity: torch.Tensor) -> torch.Tensor:
        """投影到约束集合 `W*v <= e`。"""
        for i, alpha in enumerate(self.alphas):
            v = validity[:, 2 * i].clone()
            e = validity[:, 2 * i + 1].clone()
            indicator = torch.sign(torch.tensor(0.5 - alpha, device=validity.device))

            # 检查是否违反 W*v < e 约束
            violated = self.W * v >= e

            # 违反时投影到边界
            v_proj = torch.where(violated, (v + self.W * e) / (1 + self.W**2), v)
            e_proj = torch.where(violated, self.W * (v + self.W * e) / (1 + self.W**2), e)

            validity[:, 2 * i] = indicator * v_proj
            validity[:, 2 * i + 1] = indicator * e_proj

        return validity

    def forward(self, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """把收益率情景转换为 VaR/ES 估计值。

        参数：
            R: `(batch_size,n_assets,n_cols)` 收益率情景。

        返回：
            PNL: `(batch_size,n_strategies)` 投资组合损益；
            validity: `(n_strategies,2*len(alphas))` VaR/ES 估计值。
        """
        # 计算投资组合损益
        PNL = compute_pnl(R, self.strategies, self.Cap)

        # 转置后逐策略处理
        PNL_T = PNL.T  # (n_strategies, batch_size)

        # 使用 Neural Sort 做可微排序
        PNL_s = PNL_T.unsqueeze(-1)  # (n_strategies, batch_size, 1)
        perm_matrix = deterministic_neural_sort(PNL_s, self.temp)
        PNL_sorted = torch.bmm(perm_matrix, PNL_s)  # (n_strategies, batch_size, 1)
        PNL_sorted = PNL_sorted.squeeze(-1)  # (n_strategies, batch_size)

        # 使用 MLP 预测 VaR/ES
        validity = self.model(PNL_sorted)  # (n_strategies, 2*len(alphas))

        # 投影到约束集合
        if self.do_project:
            validity = self.project_op(validity)

        return PNL, validity


# %% [markdown]
# ## 10. 初始化模型

# %%
# 将策略转为张量
strategies_tensor = torch.tensor(strategies, dtype=torch.float32, device=device)

# 初始化模型
generator = Generator(
    latent_dim=CONFIG["latent_dim"],
    output_shape=R_shape,
).to(device)

discriminator = Discriminator(
    batch_size=CONFIG["batch_size"],
    alphas=CONFIG["alphas"],
    W=CONFIG["W"],
    temp=CONFIG["temp"],
    project=CONFIG["project"],
    strategies=strategies_tensor,
    Cap=CONFIG["Cap"],
).to(device)

criterion = ScoreCriterion(CONFIG["alphas"], CONFIG["W"])

# 优化器
optimizer_G = torch.optim.Adam(
    generator.parameters(), lr=CONFIG["lr_G"], betas=(CONFIG["b1"], CONFIG["b2"])
)
optimizer_D = torch.optim.Adam(
    discriminator.parameters(), lr=CONFIG["lr_D"], betas=(CONFIG["b1"], CONFIG["b2"])
)

print(f"Generator params: {sum(p.numel() for p in generator.parameters()):,}")
print(f"Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}")

# %%
# 检查现有模型检查点
SKIP_TRAINING = False
if CHECKPOINT_PATH.exists() and not RETRAIN:
    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    SCALE_FACTOR = checkpoint["scale_factor"]
    history = checkpoint["history"]
    print(f"  Loaded model trained for {len(history['d_loss'])} epochs")
    print(f"  Final D loss: {history['d_loss'][-1]:.6f}, G loss: {history['g_loss'][-1]:.6f}")
    SKIP_TRAINING = True
else:
    if RETRAIN:
        print("RETRAIN=True, training from scratch")
    else:
        print("No checkpoint found, training from scratch")

# %% [markdown]
# ## 11. 创建 DataLoader

# %%
# 将情景转为张量数据集
scenarios_tensor = torch.tensor(scenarios, dtype=torch.float32)
dataloader = torch.utils.data.DataLoader(
    scenarios_tensor,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    drop_last=True,  # 判别器要求固定批次大小
)

print(f"DataLoader: {len(dataloader)} batches of size {CONFIG['batch_size']}")

# %% [markdown]
# ## 12. 训练循环


# %%
def sample_noise(batch_size: int, latent_dim: int, noise_name: str) -> torch.Tensor:
    """为生成器抽取噪声，支持高斯分布与 Student-t 分布。"""
    if noise_name.startswith("t"):
        df = int(noise_name[1:])
        z = np.random.standard_t(df, (batch_size, latent_dim))
    else:
        z = np.random.normal(0, 1, (batch_size, latent_dim))
    return torch.tensor(z, dtype=torch.float32, device=device)


# %%
if not SKIP_TRAINING:
    # 训练历史
    history = {"d_loss": [], "g_loss": []}

    print("=" * 60)
    print("TRAINING TAIL-GAN")
    print("=" * 60)
    print(f"Epochs: {CONFIG['n_epochs']}, Batch size: {CONFIG['batch_size']}")
    print(f"lr_D: {CONFIG['lr_D']}, lr_G: {CONFIG['lr_G']}, W: {CONFIG['W']}")
    print()

# %%
if not SKIP_TRAINING:
    for epoch in range(CONFIG["n_epochs"]):
        epoch_loss_D = []
        epoch_loss_G = []

        for i, R in enumerate(dataloader):
            R = R.to(device)

            # 抽取噪声
            z = sample_noise(R.shape[0], CONFIG["latent_dim"], CONFIG["noise_name"])

            # 生成合成收益率
            gen_R = generator(z)

            # ---------------------
            # 训练判别器
            # ---------------------
            optimizer_D.zero_grad()

            # 真实数据得分
            PNL_real, validity_real = discriminator(R)
            real_score = criterion(validity_real, PNL_real)

            # 合成数据得分；使用真实损益评价合成数据的有效性
            PNL_fake, validity_fake = discriminator(gen_R)
            fake_score = criterion(validity_fake, PNL_real)

            # 判别器损失：最大化 real_score - fake_score
            # 等价于最小化 fake_score - real_score
            loss_D = real_score - fake_score

            loss_D.backward(retain_graph=True)
            optimizer_D.step()

            epoch_loss_D.append(loss_D.item())

            # ---------------------
            # 训练生成器
            # ---------------------
            optimizer_G.zero_grad()

            # 生成器希望合成数据有效性在真实损益上取得较好得分
            PNL_fake, validity_fake = discriminator(gen_R)
            loss_G = criterion(validity_fake, PNL_real)

            loss_G.backward()
            optimizer_G.step()

            epoch_loss_G.append(loss_G.item())

        # 记录每轮损失
        d_loss = np.mean(epoch_loss_D)
        g_loss = np.mean(epoch_loss_G)
        history["d_loss"].append(d_loss)
        history["g_loss"].append(g_loss)

        # 输出进度
        if epoch % 100 == 0 or epoch == CONFIG["n_epochs"] - 1:
            print(
                f"[Epoch {epoch:4d}/{CONFIG['n_epochs']}] D loss: {d_loss:.6f}, G loss: {g_loss:.6f}",
                flush=True,
            )

    print("\nTraining complete!")

# %%
if not SKIP_TRAINING:
    # 保存模型检查点
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "scale_factor": SCALE_FACTOR,
        "history": history,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")
else:
    print("Skipping training (checkpoint loaded)")

# %% [markdown]
# ## 13. 生成合成情景


# %%
def generate_synthetic(
    generator: nn.Module,
    n_samples: int,
    latent_dim: int,
    noise_name: str,
) -> np.ndarray:
    """生成合成收益率情景。"""
    generator.eval()
    with torch.no_grad():
        z = sample_noise(n_samples, latent_dim, noise_name)
        synthetic = generator(z)
    return synthetic.cpu().numpy()


n_synthetic = len(scenarios)
synthetic_scenarios = generate_synthetic(
    generator, n_synthetic, CONFIG["latent_dim"], CONFIG["noise_name"]
)

print(f"Generated {n_synthetic} synthetic scenarios")
print(f"Shape: {synthetic_scenarios.shape}")

# %% [markdown]
# ## 14. 评估
#
# ### 14.1 保真度：PCA 与 t-SNE 可视化比较
#
# 将真实情景与合成情景投影到二维空间，检查生成器是否覆盖相同的数据流形区域。

# %%
fig = plot_fidelity_comparison(
    scenarios,
    synthetic_scenarios,
    title="Tail-GAN: Real vs Synthetic Distribution",
    n_samples=1000,
    flatten_method="mean",  # 对资产维度取平均后可视化
)
plt.show()

# %% [markdown]
# **结果解读**：点云重叠说明合成情景位于与真实数据相同的特征空间区域；明显空缺可能表示
# 遗漏了某些市场状态。不过，Tail-GAN 的主要目标是保留下文所示的尾部风险，
# 而不是一般性分布匹配；如果 VaR/ES 一致，轻微的视觉差异可以接受。

# %% [markdown]
# ### 14.2 尾部风险指标
#
# 真实情景与合成情景都位于缩放空间，因此可以比较相对误差。另报告未缩放的 VaR/ES，
# 便于解释。


# %%
def compute_portfolio_pnl_np(
    scenarios: np.ndarray, strategies: np.ndarray, Cap: float = 10.0
) -> np.ndarray:
    """计算投资组合损益，供评估使用的 NumPy 版本。"""
    batch_size, n_assets, n_cols = scenarios.shape

    # 转为价格
    ones = np.ones((batch_size, n_assets, 1))
    prices = np.concatenate([ones, scenarios], axis=2)
    prices = np.cumsum(prices, axis=2)

    # 价格变化
    price_change = prices[:, :, -1] - prices[:, :, 0]

    # 组合盈亏
    PNL = Cap * np.dot(price_change, strategies.T)
    return PNL


# %% [markdown]
# 从投资组合损益计算经验风险价值（VaR）与预期损失（ES）。


# %%
def empirical_var_es(pnl: np.ndarray, alpha: float) -> tuple[float, float]:
    """计算经验 VaR 与 ES。"""
    var = np.percentile(pnl, alpha * 100)
    es = pnl[pnl <= var].mean() if np.any(pnl <= var) else var
    return var, es


# %%
# 计算真实与合成损益
real_pnl = compute_portfolio_pnl_np(scenarios, strategies)
synth_pnl = compute_portfolio_pnl_np(synthetic_scenarios, strategies)

alpha = CONFIG["alphas"][0]

# 逐策略指标
real_vars, real_ess = [], []
synth_vars, synth_ess = [], []

for i in range(CONFIG["n_strategies"]):
    r_var, r_es = empirical_var_es(real_pnl[:, i], alpha)
    s_var, s_es = empirical_var_es(synth_pnl[:, i], alpha)
    real_vars.append(r_var)
    real_ess.append(r_es)
    synth_vars.append(s_var)
    synth_ess.append(s_es)

# 汇总指标
real_var_mean = np.mean(real_vars)
synth_var_mean = np.mean(synth_vars)
real_es_mean = np.mean(real_ess)
synth_es_mean = np.mean(synth_ess)

var_re = abs(synth_var_mean - real_var_mean) / abs(real_var_mean) * 100
es_re = abs(synth_es_mean - real_es_mean) / abs(real_es_mean) * 100

print("=" * 60)
print(f"TAIL RISK COMPARISON (α = {alpha})")
print("=" * 60)
print(f"\nValue at Risk ({int(alpha * 100)}% quantile):")
print(f"  Real mean:      {real_var_mean:.6f}")
print(f"  Synthetic mean: {synth_var_mean:.6f}")
print(f"  Relative error: {var_re:.1f}%")

print("\nExpected Shortfall (mean below VaR):")
print(f"  Real mean:      {real_es_mean:.6f}")
print(f"  Synthetic mean: {synth_es_mean:.6f}")
print(f"  Relative error: {es_re:.1f}%")

# %% [markdown]
# **结果解读**：约 13% 的 VaR 相对误差和约 11% 的 ES 误差表明生成器能够较好但并不
# 完美地刻画尾部结构。由于预期损失取决于 VaR 以下的条件均值，ES 误差通常与 VaR 误差
# 接近。下方散点图中接近 45 度线的点反映逐策略的准确度，而不仅是平均准确度。

# %% [markdown]
# ## 15. 可视化

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=["Discriminator Loss", "Generator Loss", "VaR Comparison", "ES Comparison"],
)

# 损失曲线
fig.add_trace(
    go.Scatter(y=history["d_loss"], name="D Loss", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(y=history["g_loss"], name="G Loss", line=dict(color=COLORS["amber"])),
    row=1,
    col=2,
)

# VaR 比较
fig.add_trace(
    go.Scatter(
        x=real_vars, y=synth_vars, mode="markers", name="VaR", marker=dict(color=COLORS["blue"])
    ),
    row=2,
    col=1,
)
var_range = [min(real_vars + synth_vars), max(real_vars + synth_vars)]
fig.add_trace(
    go.Scatter(
        x=var_range,
        y=var_range,
        mode="lines",
        name="y=x",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=2,
    col=1,
)

# ES 比较
fig.add_trace(
    go.Scatter(
        x=real_ess, y=synth_ess, mode="markers", name="ES", marker=dict(color=COLORS["copper"])
    ),
    row=2,
    col=2,
)
es_range = [min(real_ess + synth_ess), max(real_ess + synth_ess)]
fig.add_trace(
    go.Scatter(
        x=es_range,
        y=es_range,
        mode="lines",
        name="y=x",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=2,
    col=2,
)

fig.update_layout(
    title="Tail-GAN Training and Evaluation",
    template="ml4t",
    height=600,
    showlegend=False,
)
fig.update_xaxes(title_text="Epoch", row=1, col=1)
fig.update_xaxes(title_text="Epoch", row=1, col=2)
fig.update_xaxes(title_text="Real VaR", row=2, col=1)
fig.update_xaxes(title_text="Real ES", row=2, col=2)
fig.update_yaxes(title_text="Loss", row=1, col=1)
fig.update_yaxes(title_text="Loss", row=1, col=2)
fig.update_yaxes(title_text="Synthetic VaR", row=2, col=1)
fig.update_yaxes(title_text="Synthetic ES", row=2, col=2)

fig.show()

# %% [markdown]
# ## 16. 结果总结

# %%
print("=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Training epochs: {len(history['d_loss'])}")
print(f"Final D loss: {history['d_loss'][-1]:.6f}")
print(f"Final G loss: {history['g_loss'][-1]:.6f}")
print(f"VaR relative error: {var_re:.1f}%")
print(f"ES relative error: {es_re:.1f}%")

# %% [markdown]
# ## 核心结论
#
# 1. **可微排序**：Neural Sort 使梯度能够穿过 VaR/ES 计算，从而把尾部风险指标作为可训练
#    的损失组成部分；
# 2. **约束投影**：对 $W \cdot v \leq e$ 做硬投影，保证判别器的 VaR/ES 估计值在经济含义上
#    保持一致；
# 3. **保留尾部风险**：生成器学习匹配真实尾部分布，而不只是边际统计量；
# 4. **缩放很重要**：生成器的输出截断在 $[-1,1]$，需要谨慎缩放输入，才能在避免饱和的
#    同时保留尾部结构。
#
# **下一步**：`03_sigcwgan_signatures` 将介绍一种基于路径签名、完全取消对抗判别器的方法。
#
# **教材**：5.4 节比较 Tail-GAN 的定向风险方法与通用分布匹配方法。
