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
# <a id="tail-gan-learning-to-generate-tail-risk-preserving-scenarios"></a>
#
# # Tail-GAN：学习生成保留尾部风险的情景
#
# **第 5 章：合成数据生成**
# **章节对应**：第 5.5 节（金融时间序列生成对抗网络）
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
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 Notebook 实现 Cont、Xu 与 Zhang（2022）的 **Tail-GAN**。该 GAN 架构使用可微排序，
# 在合成金融情景中保留 VaR、ES 等尾部风险特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 理解可微排序如何让梯度穿过 VaR/ES 分位数计算；
# - 实现约束投影，强制满足 $W \cdot VaR \leq ES$；
# - 生成保留尾部风险结构的投资组合损益情景；
# - 使用 VaR/ES 相对误差评估生成质量。
#
# <a id="book-reference"></a>
#
# ## 书籍对应章节
#
# 第 5.5 节讨论 Tail-GAN 如何针对特定风险指标，而非一般的分布匹配，从而填补 TimeGAN 留下的空缺。
#
# <a id="prerequisites"></a>
#
# ## 先修条件
#
# 需要 ETF 数据。生成器会将输出截断到 [-1, 1]，因此要将收益率除以其最大绝对值，使完整尾部保持在
# 截断范围内且不会达到饱和。

# %%
"""Tail-GAN：生成保留尾部风险的情景（Cont et al., 2022）。"""

import warnings
from pathlib import Path

# 两个库会针对本 Notebook 无法控制的导入路径发出警告。抑制范围按类别和模块限定，
# 因此，本 Notebook 自身代码产生的警告仍会显示。
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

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
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
N_EPOCHS = 3000
BATCH_SIZE = 1000
LATENT_DIM = 1000
N_COLS = 100  # 每个情景的时间步数
N_STRATEGIES = 32  # 投资组合策略数量
N_SCENARIO_MULTIPLIER = 10  # 情景数量的倍数（batch_size * 此值）
RETRAIN = False  # 设为 True 可强制重新训练，即使检查点已存在
SEED = 1  # 固定该随机种子，以保留 §5.5 正文中的数值（VaR 22.5% / ES 21.0%）

# 生成器会将输出截断到 [-1, 1]；最大绝对收益率映射到此值，并留有少量余量，
# 使极值仍可生成，而不会在截断边界处达到饱和。
MAX_SCALED_RETURN = 0.95

# %%
set_global_seeds(SEED)

# 路径
CHECKPOINT_PATH = get_output_dir(5, "tailgan") / "checkpoints" / "tailgan_model.pt"

# 计算设备
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

# %% [markdown]
# <a id="tail-gan-architecture"></a>
#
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
# <a id="1-configuration"></a>
#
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
    "b1": 0.5,  # Adam 的 beta1
    "b2": 0.999,  # Adam 的 beta2
    # 架构
    "latent_dim": LATENT_DIM,
    "n_rows": 5,  # 每个情景的资产数
    "n_cols": N_COLS,  # 每个情景的时间步数
    # Tail-GAN 特有参数
    "temp": 0.01,  # Neural Sort 温度参数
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
# <a id="2-data-loading"></a>
#
# ## 2. 加载数据
#
# 使用 ETF 收益率和投资组合策略生成损益情景。
#
# **重要**：生成器会将输出截断到 [-1, 1]，因此任何超出该范围的缩放输入都无法重现；对于一个全部目标就是
# 匹配极端值的*尾部*模型来说，这会造成致命问题。缩放时将收益率除以最大绝对值，使最大值落在截断边界内侧、
# 且紧邻边界。这样，包含两侧尾部在内的整个经验支持集都仍可达。大部分收益率会落在范围内部，为模型要学习的
# 尾部留出范围最外侧的区域。


# %%
def load_etf_returns() -> tuple[np.ndarray, float]:
    """加载用于生成情景的 ETF 收益率。

    返回：
        元组 (scaled_returns, scale_factor)，其中：
        - scaled_returns：缩放到 [-1, 1] 区间的收益率；
        - scale_factor：逆变换使用的乘数。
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

    # 将绝对值最大的收益率映射到 MAX_SCALED_RETURN，使整个经验支持集都落在生成器的截断范围内，
    # 详见上方 Markdown。
    scale_factor = np.abs(data).max() / MAX_SCALED_RETURN
    scaled_data = data / scale_factor

    print(f"Loaded returns: {data.shape} (days x assets)")
    print(f"Raw return range: [{data.min():.4f}, {data.max():.4f}]")
    print(f"Scale factor: {scale_factor:.4f}")
    print(f"Scaled return range: [{scaled_data.min():.4f}, {scaled_data.max():.4f}]")

    return scaled_data, scale_factor


returns_data, SCALE_FACTOR = load_etf_returns()

# %% [markdown]
# <a id="3-scenario-and-strategy-generation"></a>
#
# ## 3. 生成情景与策略
#
# 构造用于损益计算的收益率情景与投资组合策略。


# %%
def create_scenarios(returns: np.ndarray, n_scenarios: int, seq_len: int) -> np.ndarray:
    """从收益率构造滚动窗口情景。

    参数：
        returns: (T, n_assets) 日收益率；
        n_scenarios: 待构造的情景数；
        seq_len: 每个情景的长度。

    返回：
        scenarios: (n_scenarios, n_assets, seq_len) 收益率情景。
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
# <a id="portfolio-strategy-weights"></a>
#
# ### 组合策略权重
#
# 构造随机多空投资组合，目标是保留其损益分布。


# %%
def create_strategies(n_strategies: int, n_assets: int) -> np.ndarray:
    """构造随机多空投资组合策略。

    随机权重归一化后总和为 1。

    参数：
        n_strategies: 投资组合策略数量；
        n_assets: 资产数量。

    返回：
        weights: (n_strategies, n_assets) 投资组合权重。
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
# <a id="4-neural-sort-differentiable-sorting"></a>
#
# ## 4. Neural Sort（可微排序）
#
# 可微排序使梯度能够穿过 VaR/ES 计算。


# %%
def deterministic_neural_sort(s: torch.Tensor, tau: float) -> torch.Tensor:
    """使用 Neural Sort 实现可微排序（Cont et al., 2022）。

    参数：
        s: 待排序输入，形状为 (batch_size, n, 1)；
        tau: 松弛温度，值越小，排序结果越尖锐。

    返回：
        P_hat: 形状为 (batch_size, n, n) 的软置换矩阵。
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
# <a id="5-score-functions"></a>
#
# ## 5. 评分函数
#
# 以下评分函数用于施加 VaR/ES 约束。S_quant 相比通用 S_stats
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
# <a id="quantile-score-function"></a>
#
# ### 分位数评分函数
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
        v: VaR 估计值，形状为 (n_strategies,)；
        e: ES 估计值，形状为 (n_strategies,)；
        X: PnL 样本，形状为 (n_strategies, batch_size)，
           由判别器转置得到；
        alpha: 分位数水平，例如 5% VaR 对应 0.05；
        W: 缩放参数。

    返回：
        score: 标量损失值。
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
# <a id="6-score-criterion-module"></a>
#
# ## 6. 评分准则模块
#
# 将评分函数封装起来，供训练使用。


# %%
class ScoreCriterion(nn.Module):
    """用于尾部风险约束的评分准则。"""

    def __init__(self, alphas: list[float], W: float):
        super().__init__()
        self.alphas = alphas
        self.W = W

    def forward(self, PNL_validity: torch.Tensor, PNL: torch.Tensor) -> torch.Tensor:
        """计算所有分位数上的得分。

        参数：
            PNL_validity: (n_strategies, 2*len(alphas)) VaR/ES 估计值。
            PNL: (batch_size, n_strategies) PnL 数值。

        返回：
            总得分（使用真实数据时，数值越低越好）。
        """
        loss = 0.0
        for i, alpha in enumerate(self.alphas):
            v = PNL_validity[:, 2 * i]
            e = PNL_validity[:, 2 * i + 1]
            loss = loss + S_quant(v, e, PNL.T, alpha, self.W)
        return loss


# %% [markdown]
# <a id="7-pnl-computation"></a>
#
# ## 7. PnL 计算
#
# 这是 Transform.py 的简化版本，用收益率计算投资组合损益。


# %%
def compute_pnl(R: torch.Tensor, strategies: torch.Tensor, Cap: float = 10.0) -> torch.Tensor:
    """从收益率情景计算投资组合损益。

    参数：
        R: (batch_size, n_assets, n_cols) 收益率情景；
        strategies: (n_strategies, n_assets) 投资组合权重；
        Cap: 投资本金。

    返回：
        PNL: (batch_size, n_strategies) 投资组合损益。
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
# <a id="8-generator-architecture"></a>
#
# ## 8. 生成器架构
#
# 四层 MLP，使用 BatchNorm，并将输出截断到 [-1, 1]。


# %%
class Generator(nn.Module):
    """Tail-GAN 生成器（Cont et al., 2022）。

    架构：latent_dim -> 128 -> 256 -> 512 -> 1024 -> output
    使用 BatchNorm 和 LeakyReLU(0.2)。
    输出截断到 [-1, 1]。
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
        """从噪声生成收益率情景。

        参数：
            z: (batch_size, latent_dim) 噪声。

        返回：
            R: (batch_size, n_assets, n_cols) 收益率情景，截断到 [-1, 1]。
        """
        x = self.model(z)
        x = torch.clamp(x, min=-1, max=1)
        return x.view(x.shape[0], *self.output_shape)


# %% [markdown]
# <a id="9-discriminator-architecture"></a>
#
# ## 9. 判别器架构
#
# 输入排序后的损益，经过约束投影后输出 VaR/ES 估计值。


# %%
class Discriminator(nn.Module):
    """Tail-GAN 判别器（Cont et al., 2022）。

    架构：batch_size -> 256 -> 128 -> 2*len(alphas)
    使用 Neural Sort 实现可微排序。
    将输出投影到约束集合 W*v <= e。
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
        """投影到约束集合 W*v <= e。"""
        for i, alpha in enumerate(self.alphas):
            v = validity[:, 2 * i].clone()
            e = validity[:, 2 * i + 1].clone()
            indicator = torch.sign(torch.tensor(0.5 - alpha, device=validity.device))

            # 检查约束是否被违反：W*v >= e。
            violated = self.W * v >= e

            # 违反时投影到边界
            v_proj = torch.where(violated, (v + self.W * e) / (1 + self.W**2), v)
            e_proj = torch.where(violated, self.W * (v + self.W * e) / (1 + self.W**2), e)

            validity[:, 2 * i] = indicator * v_proj
            validity[:, 2 * i + 1] = indicator * e_proj

        return validity

    def forward(self, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """将收益率情景处理为 VaR/ES 估计值。

        参数：
            R: (batch_size, n_assets, n_cols) 收益率情景。

        返回：
            PNL: (batch_size, n_strategies) 投资组合损益；
            validity: (n_strategies, 2*len(alphas)) VaR/ES 估计值。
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
# <a id="10-initialize-models"></a>
#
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
# <a id="11-create-dataloader"></a>
#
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
# <a id="12-training-loop"></a>
#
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
# <a id="13-generate-synthetic-scenarios"></a>
#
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


# 训练过程会消耗全局 RNG，因此采样前要重新设置随机种子；否则，
# 对于训练模型后阅读的读者和重新加载模型的读者，尾部风险数值会有所不同。
set_global_seeds(SEED)

n_synthetic = len(scenarios)
synthetic_scenarios = generate_synthetic(
    generator, n_synthetic, CONFIG["latent_dim"], CONFIG["noise_name"]
)

print(f"Generated {n_synthetic} synthetic scenarios")
print(f"Shape: {synthetic_scenarios.shape}")

# %% [markdown]
# <a id="14-evaluation"></a>
#
# ## 14. 评估
#
# <a id="fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ### 保真度：PCA 与 t-SNE 可视化比较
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
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic scenarios after averaging across "
    "assets. In the PCA projection the synthetic points form a small dense cluster at "
    "the origin while the real points spread much further in both components, with "
    "several real outliers far to the left. In the t-SNE projection the synthetic "
    "points again concentrate near the centre and the real points form a much wider "
    "surrounding cloud. The synthetic cloud is contained within the real one rather "
    "than covering it.",
)

# %% [markdown]
# **解读**：合成情景的云团位于真实情景云团*内部*，而不是与之重叠。在两个投影中，生成器产生的情景都集中在
# 中心附近，而真实情景则远远散布在外围。因此，在这一经过平均的视图中，生成器的离散程度不足，无法覆盖产生真实极端点的状态。
#
# 不过，解读这张图时也要注意其局限：`flatten_method="mean"` 会在投影前对每个情景跨资产取平均，从而丢弃
# 资产间结构，并压缩图中显示的分布。这只是对覆盖范围的粗略观察，并非 Tail-GAN 优化的量。下方尾部风险指标基于
# 投资组合 PnL，反映的是模型的实际目标；因此，生成器在这里看起来离散程度不足，在那里仍可能高估尾部严重程度。

# %% [markdown]
# <a id="tail-risk-metrics"></a>
#
# ### 尾部风险指标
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
# 上述两个误差比较的是各策略的*平均值*，因此生成器高估一个策略的误差，可能会被低估另一个策略的误差抵消。汇总结果
# 是书中引用的数值，但它不能证明任何单个策略都得到了匹配。阅读下方散点图之前，应先单独衡量逐策略的一致程度。

# %%
real_vars_arr = np.asarray(real_vars)
synth_vars_arr = np.asarray(synth_vars)
real_ess_arr = np.asarray(real_ess)
synth_ess_arr = np.asarray(synth_ess)

var_per_strategy_re = np.abs(synth_vars_arr - real_vars_arr) / np.abs(real_vars_arr) * 100
es_per_strategy_re = np.abs(synth_ess_arr - real_ess_arr) / np.abs(real_ess_arr) * 100

print("=" * 60)
print("PER-STRATEGY AGREEMENT")
print("=" * 60)
print(f"\nStrategies: {CONFIG['n_strategies']}")
print(
    f"\nVaR  correlation (real vs synthetic): {np.corrcoef(real_vars_arr, synth_vars_arr)[0, 1]:.3f}"
)
print(f"ES   correlation (real vs synthetic): {np.corrcoef(real_ess_arr, synth_ess_arr)[0, 1]:.3f}")
print(f"\nVaR  median |relative error| per strategy: {np.median(var_per_strategy_re):.1f}%")
print(f"ES   median |relative error| per strategy: {np.median(es_per_strategy_re):.1f}%")
print(
    f"\nStrategies where synthetic VaR is more negative than real: "
    f"{(synth_vars_arr < real_vars_arr).mean():.0%}"
)
print(
    f"Strategies where synthetic ES  is more negative than real: "
    f"{(synth_ess_arr < real_ess_arr).mean():.0%}"
)

# %% [markdown]
# **解读**：上方打印的两个合成均值都比相应的真实均值更负，因此生成器捕捉到了尾部的大致形态，却高估了其严重程度——
# 对紧凑的教学模型而言尚可接受，但还达不到生产级。由于缩放会将最大绝对收益率映射到截断边界内侧，完整的经验尾部仍可达；
# 因此，剩余误差是真实的分布不匹配，而非截断操作切掉了尾部。两个相对误差接近，是因为 ES
# 是 VaR 以下的条件均值，所以 VaR 的偏移也会带动 ES 偏移。下方散点图将显示这种差距是在各策略中普遍存在，还是由少数离群值造成。

# %% [markdown]
# <a id="15-visualization"></a>
#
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

show_plotly_with_alt(
    fig,
    "Four panels. Top left, discriminator loss oscillates sharply for the first "
    "thousand epochs, then damps and settles slightly below zero. Top right, "
    "generator loss spikes early, then flattens and stays nearly constant for the "
    "remaining epochs. Bottom left and bottom right plot synthetic against real VaR "
    "and ES per strategy with a dashed 45-degree reference line; in both panels the "
    "points scatter widely on both sides of the line rather than clustering along "
    "it, so individual strategies are matched loosely in both directions.",
)

# %% [markdown]
# **解读**：两项损失都在最后一个训练轮次之前很久便进入平台期。在对抗博弈中，平台期并不意味着任一网络停止变化——
# 两个网络相互评分，因此即使损失保持平稳，权重和生成分布仍可能继续变化。要确认这一点，需要比较参数或检查点输出，
# 而本 Notebook 并未进行这些比较。
#
# 平台期无法告诉你的情况，上方逐策略的数值可以说明；应重点阅读这些数值。逐策略相对误差的中位数是汇总误差的数倍，
# 因此，单个策略的匹配效果远不如汇总结果所暗示的那样好。模型高估的策略占比接近一半，这也解释了两种结果为何相符：
# 汇总误差较小，是因为高估和低估的策略在平均时相互抵消，而不是因为各策略本身都匹配得很好。
#
# 随文打印的相关系数接近零。应按其实际含义解读：Pearson 相关系数衡量该样本中的线性关联，因此数值接近零表示，
# 各策略的合成尾部风险与真实尾部风险并未呈现线性地同步升降。这并不能证明两者不存在任何形式的关系；若要确认，
# 需要使用本 Notebook 未计算的秩相关或依赖度量。现有证据支持的主张是两者的一致程度，而中位误差是支撑这一主张的指标。
# 散点图也呈现出相同情况：点分布在 45 度线两侧，而不是沿着该线排列。
#
# 这是本 Notebook 中最具普适性的经验，并非 Tail-GAN 独有。跨单位汇总得到的准确度，不能证明任何单个单位都准确。
# 如果实际用途是逐策略的——例如为单个组合确定规模，或对单个交易台进行压力测试——那么汇总数值就不是足以让人放心的指标。

# %% [markdown]
# <a id="16-results-summary"></a>
#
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
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. **可微排序**：Neural Sort 使梯度能够穿过 VaR/ES 计算，因此尾部风险指标可以作为可训练的损失项。
# 2. **约束投影**：将判别器输出硬投影到 $W \cdot v \leq e$，可确保其 VaR/ES 估计在经济含义上保持一致。
# 3. **尾部风险保留**：以尾部风险为目标进行训练，可以使汇总后的 VaR 和 ES 进入合理范围。Tail-GAN 直接优化这些指标；
#    通用分布目标只有在匹配联合分布时才会顺带得到这些指标，而且不会优先保证其准确性。本 Notebook 没有训练这种基准模型，
#    因此它展示的是针对性目标能实现什么，而不是证明替代方法会失败。
# 4. **汇总值可能掩盖被平均掉的分歧**：各策略的平均 VaR 和 ES 比任何单个策略的结果都更一致，因为生成器高估的策略
#    会抵消其低估的策略。引用汇总结果之前，应先查看逐策略相关性和中位误差。
# 5. **缩放方式很重要**：生成器的输出被截断在 [-1, 1]，因此必须仔细缩放输入，才能在不造成饱和的情况下保留尾部结构。
#
# **下一步**：`03_sigcwgan_signatures` 将介绍一种基于路径签名、完全取消对抗判别器的方法。
#
# **书籍**：第 5.5 节比较 Tail-GAN 的定向风险方法与通用分布匹配。
