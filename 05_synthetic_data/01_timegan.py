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
# # TimeGAN：时间序列生成对抗网络
#
# **Docker 镜像**：`ml4t-gpu`
#
# **教材位置**：第 5 章 5.4 节（金融时间序列 GAN）
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/01_timegan.py
# > ```
#
#
# 本 Notebook 实现 Yoon、Jarrett 与 van der Schaar 在 NeurIPS 2019 提出的 **TimeGAN**，
# 这是合成金融时间序列生成的基础架构之一。
#
# ## 学习目标
#
# - 理解 TimeGAN 的五组件架构，以及潜在空间训练的作用；
# - 实现三阶段训练流程（嵌入器 -> 监督器 -> 联合 GAN）；
# - 使用保真度、效用与隐私框架评估合成数据；
# - 采用正确的时间切分执行“合成数据训练、真实数据测试”（TSTR）验证。
#
# ## TimeGAN 的主要贡献
#
# TimeGAN 引入两项关键设计，用于应对标准 GAN 的局限：
#
# 1. **逐步监督损失**：标准 GAN 只学习整体分布；TimeGAN 对 $t\to t+1$ 的时间转移加入
#    显式监督。
#
# 2. **学习得到的嵌入空间**：TimeGAN 不直接在原始数据上操作，而是学习潜在表示，并在
#    该空间中进行对抗训练。
#
# TimeGAN 仍是后续方法经常使用的比较基准。
#
# ## 数据格式
#
# 这里使用 6 只股票（BA、CAT、DIS、GE、IBM、KO）的 adjusted close，沿用第 2 版基准格式。
# 与单只股票 OHLCV 相比，多股票面板覆盖更广的波动率与趋势状态。
#
# ## 参考资料
#
# - **论文**：Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
#   "Time-series Generative Adversarial Networks." NeurIPS 2019.
# - **官方代码**：https://github.com/jsyoon0823/TimeGAN

# %%
"""TimeGAN 的 PyTorch 教学实现与时间留出评估。"""

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import Image, display
from sklearn.preprocessing import MinMaxScaler
from timegan_metrics import run_timegan_evaluation
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data import load_us_equities
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison

# %% tags=["parameters"]
TRAIN_STEPS = 10000  # 每个训练阶段的更新步数，与官方仓库一致
RETRAIN = True  # True 表示即使存在模型检查点也重新训练
SEED = 42

# %%
set_global_seeds(SEED)

# 输出与模型检查点路径
ASSETS_DIR = get_chapter_dir(5) / "assets"
OUTPUT_DIR = get_output_dir(5, "timegan")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints" / "timegan" / "multi_stock"

# %%
# 配置，与第 2 版基准一致
#
# 数据选择依据：六股票面板跨越不同的波动率和趋势状态，相比单只股票的四个 OHLCV 字段，
# 可为嵌入器提供更广的特征分布。
TICKERS = ["BA", "CAT", "DIS", "GE", "IBM", "KO"]
SEQ_LEN = 24
HIDDEN_DIM = 24
NUM_LAYERS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %% [markdown]
# ## TimeGAN 架构
#
# TimeGAN 由五个相互连接、在共享潜在空间中运行的模块组成：
#
# | 模块 | 作用 | 训练阶段 |
# |------|------|----------|
# | **嵌入器（Embedder）** | 原始数据 -> 潜在空间 | 阶段 1（自编码器） |
# | **恢复器（Recovery）** | 潜在表示 -> 原始数据重建 | 阶段 1（自编码器） |
# | **监督器（Supervisor）** | 预测下一潜在时间步 | 阶段 2（时间监督） |
# | **生成器（Generator）** | 从噪声生成潜在序列 | 阶段 3（联合 GAN） |
# | **判别器（Discriminator）** | 判别真实与合成潜在序列 | 阶段 3（联合 GAN） |

# %%
if (ASSETS_DIR / "timegan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "timegan_architecture.jpeg", width=700))

# %% [markdown]
# ## 1. 加载数据
#
# 使用 6 只股票的复权收盘价，具有以下特点：
# - **动态多样**：各股票具有不同的波动率与趋势；
# - **尺度一致**：全部归一化到 $[0,1]$；
# - **可学习模式**：包含跨资产关系。


# %%
def load_multi_stock_data(
    tickers: list[str], start_year: str = "2000"
) -> tuple[np.ndarray, np.ndarray]:
    """加载多只股票的复权收盘价。"""
    df_pl = load_us_equities()
    df_pl = df_pl.filter(pl.col("symbol").is_in(tickers))

    # 只保留数据中实际存在的股票代码
    available = df_pl["symbol"].unique().to_list()
    tickers = [t for t in tickers if t in available]
    if not tickers:
        raise ValueError(
            f"None of the requested tickers found in data. Available: {available[:10]}"
        )

    # 转为宽表格式
    df = (
        df_pl.select(["timestamp", "symbol", "adj_close"])
        .pivot(on="symbol", index="timestamp", values="adj_close")
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
        .loc[start_year:, tickers]  # 保证列顺序与 tickers 一致
        .dropna()
    )

    timestamps = df.index.to_numpy()
    data = df.values.astype(np.float32)

    print(f"Loaded {len(df)} rows, {len(tickers)} stocks")
    print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    print(f"Stocks: {', '.join(tickers)}")

    return data, timestamps


# %%
all_data, all_timestamps = load_multi_stock_data(TICKERS)
n_features = all_data.shape[1]  # 实际找到的股票数可能与 TICKERS 不同
print(f"Shape: {all_data.shape} (days × stocks)")

# %% [markdown]
# ### 按时间顺序划分训练集与留出集
#
# 使用时间顺序切分进行 TSTR 评估；生成器在训练期间不会看到留出集数据。

# %%
# 最后 20% 作为留出集
n_train = int(len(all_data) * 0.8)
train_data = all_data[:n_train]
holdout_data = all_data[n_train:]
train_timestamps = all_timestamps[:n_train]
holdout_timestamps = all_timestamps[n_train:]

print(f"Training:  {len(train_data):,} days ({train_timestamps[0]} to {train_timestamps[-1]})")
print(
    f"Holdout:   {len(holdout_data):,} days ({holdout_timestamps[0]} to {holdout_timestamps[-1]})"
)

# %% [markdown]
# ## 2. 归一化并构造序列

# %%
# 使用 MinMaxScaler 归一化到 [0,1]，与第 2 版一致
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data).astype(np.float32)
holdout_scaled = scaler.transform(holdout_data).astype(np.float32)

print(f"Scaled data range: [{train_scaled.min():.4f}, {train_scaled.max():.4f}]")


# %%
def create_sequences(data: np.ndarray, seq_length: int) -> np.ndarray:
    """从时间序列数据构造重叠序列。"""
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i : i + seq_length])
    return np.array(sequences, dtype=np.float32)


# %%
sequences = create_sequences(train_scaled, SEQ_LEN)
holdout_sequences = create_sequences(holdout_scaled, SEQ_LEN)

print(f"Created {len(sequences)} training sequences of length {SEQ_LEN}")
print(f"Created {len(holdout_sequences)} holdout sequences for TSTR")

# DataLoader
dataset = TensorDataset(torch.from_numpy(sequences))
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# %% [markdown]
# ## 3. 模型组件
#
# 使用 `ModuleList` 保存独立 GRU layer，以匹配 TensorFlow 的逐层构造方式，并与官方实现
# 保持一致。


# %%
class Embedder(nn.Module):
    """使用 stacked GRU 将观测序列映射到 latent space。"""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        # 显式堆叠 GRU，便于逐层检查输出
        self.gru_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.gru_layers.append(nn.GRU(in_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for gru in self.gru_layers:
            h, _ = gru(h)
        return torch.sigmoid(self.fc(h))


# %%
class Recovery(nn.Module):
    """从 latent sequence 重建归一化观测序列。"""

    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h
        for gru in self.gru_layers:
            x, _ = gru(x)
        return torch.sigmoid(self.fc(x))


# %%
class Supervisor(nn.Module):
    """使用 `num_layers - 1` 层 GRU 预测下一 latent step。"""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        supervisor_layers = max(1, num_layers - 1)
        self.gru_layers = nn.ModuleList()
        for _ in range(supervisor_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = h
        for gru in self.gru_layers:
            s, _ = gru(s)
        return torch.sigmoid(self.fc(s))


# %%
class Generator(nn.Module):
    """将均匀 noise sequence 映射为 synthetic latent sequence。"""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.gru_layers.append(nn.GRU(in_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e = z
        for gru in self.gru_layers:
            e, _ = gru(e)
        return torch.sigmoid(self.fc(e))


# %%
class Discriminator(nn.Module):
    """逐时间步判别 real 与 synthetic latent sequence。"""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.gru_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gru_layers.append(nn.GRU(hidden_dim, hidden_dim, batch_first=True))
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = h
        for gru in self.gru_layers:
            y, _ = gru(y)
        return torch.sigmoid(self.fc(y))


# %% [markdown]
# ## 4. 初始化模型

# %%
embedder = Embedder(n_features, HIDDEN_DIM, NUM_LAYERS).to(device)
recovery = Recovery(HIDDEN_DIM, n_features, NUM_LAYERS).to(device)
supervisor = Supervisor(HIDDEN_DIM, NUM_LAYERS).to(device)
generator = Generator(n_features, HIDDEN_DIM, NUM_LAYERS).to(device)
discriminator = Discriminator(HIDDEN_DIM, NUM_LAYERS).to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


print("Model Parameters:")
print(f"  Embedder:      {count_params(embedder):,}")
print(f"  Recovery:      {count_params(recovery):,}")
print(f"  Supervisor:    {count_params(supervisor):,}")
print(f"  Generator:     {count_params(generator):,}")
print(f"  Discriminator: {count_params(discriminator):,}")
total_params = sum(
    count_params(m) for m in [embedder, recovery, supervisor, generator, discriminator]
)
print(f"  Total:         {total_params:,}")

# %%
# 检查现有模型检查点
CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoint.pt"
SKIP_TRAINING = False

if CHECKPOINT_PATH.exists() and not RETRAIN:
    print(f"Loading checkpoint from {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    embedder.load_state_dict(checkpoint["embedder"])
    recovery.load_state_dict(checkpoint["recovery"])
    supervisor.load_state_dict(checkpoint["supervisor"])
    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])
    print("Checkpoint loaded - skipping training")
    SKIP_TRAINING = True

# %% [markdown]
# ## 三阶段训练
#
# TimeGAN 采用按更新步数迭代的顺序训练流程，与官方实现一致：
#
# 1. **嵌入阶段**：把嵌入器与恢复器训练为自编码器；
# 2. **监督阶段**：训练监督器预测下一潜在时间步；
# 3. **联合阶段**：对生成器与判别器进行对抗训练。

# %%
if (ASSETS_DIR / "timegan_training.jpeg").exists():
    display(Image(ASSETS_DIR / "timegan_training.jpeg", width=800))

# %% [markdown]
# ## 5. 阶段 1：嵌入器训练
#
# 使用 $10 \cdot \sqrt{\text{MSE}}$ 作为损失，将嵌入器与恢复器训练为自编码器。

# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    print("PHASE 1: Autoencoder Training")
    print("=" * 60)

    opt_autoencoder = optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()),
        lr=LEARNING_RATE,
    )
    mse_loss = nn.MSELoss()

    # 用于按更新步数训练的无限迭代器
    def infinite_dataloader():
        while True:
            yield from dataloader

    data_iter = infinite_dataloader()
    embedding_losses = []

    for step in tqdm(range(TRAIN_STEPS), desc="Phase 1"):
        (batch,) = next(data_iter)
        batch = batch.to(device)

        h = embedder(batch)
        x_tilde = recovery(h)

        # 损失为 10 * sqrt(MSE)，与第 2 版一致
        embedding_loss = mse_loss(x_tilde, batch)
        e_loss = 10.0 * torch.sqrt(embedding_loss)

        opt_autoencoder.zero_grad()
        e_loss.backward()
        opt_autoencoder.step()

        if step % 1000 == 0:
            embedding_losses.append(torch.sqrt(embedding_loss).item())
            print(f"  Step {step}: loss = {embedding_losses[-1]:.6f}", flush=True)

    print(f"Phase 1 complete. Final loss: {embedding_losses[-1]:.6f}")

# %% [markdown]
# ## 6. 阶段 2：监督器训练
#
# 训练监督器预测下一潜在时间步：
# $\mathcal{L}_S = ||h_{t+1} - \hat{s}_t||_2$。

# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    print("PHASE 2: Supervisor Training")
    print("=" * 60)

    opt_supervisor = optim.Adam(supervisor.parameters(), lr=LEARNING_RATE)
    supervisor_losses = []

    for step in tqdm(range(TRAIN_STEPS), desc="Phase 2"):
        (batch,) = next(data_iter)
        batch = batch.to(device)

        with torch.no_grad():
            h = embedder(batch)

        h_hat = supervisor(h)
        g_loss_s = mse_loss(h[:, 1:, :], h_hat[:, :-1, :])

        opt_supervisor.zero_grad()
        g_loss_s.backward()
        opt_supervisor.step()

        if step % 1000 == 0:
            supervisor_losses.append(g_loss_s.item())
            print(f"  Step {step}: loss = {g_loss_s.item():.6f}", flush=True)

    print(f"Phase 2 complete. Final loss: {supervisor_losses[-1]:.6f}")

# %% [markdown]
# ## 7. 阶段 3：联合对抗训练
#
# 对生成器与判别器进行对抗训练，同时保留重构损失与监督损失。关键细节：
# - 每更新一次判别器，更新两次生成器与嵌入器；
# - 判别器门控：仅当损失 > 0.15 时训练。


# %%
def get_moment_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """计算真实与合成数据在批次维度上的均值与标准差差异。"""
    y_true_mean = y_true.mean(dim=0)
    y_pred_mean = y_pred.mean(dim=0)
    y_true_var = y_true.var(dim=0)
    y_pred_var = y_pred.var(dim=0)

    loss_mean = torch.abs(y_true_mean - y_pred_mean).mean()
    loss_var = torch.abs(
        torch.sqrt(y_true_var + 1e-6) - torch.sqrt(y_pred_var + 1e-6)
    ).mean()

    return loss_mean + loss_var


# %%
if not SKIP_TRAINING:
    print("\n" + "=" * 60)
    print("PHASE 3: Joint Adversarial Training")
    print("=" * 60)

    opt_generator = optim.Adam(
        list(generator.parameters()) + list(supervisor.parameters()),
        lr=LEARNING_RATE,
    )
    opt_discriminator = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)
    opt_embedder = optim.Adam(
        list(embedder.parameters()) + list(recovery.parameters()),
        lr=LEARNING_RATE,
    )

    bce_loss = nn.BCELoss()
    gamma = 1.0
    g_losses, d_losses = [], []

# %%
if not SKIP_TRAINING:
    for step in range(TRAIN_STEPS):
        # 每次判别器更新对应两次生成器与嵌入器更新
        for _ in range(2):
            (batch,) = next(data_iter)
            batch = batch.to(device)
            batch_size_actual = batch.shape[0]

            z = torch.rand(batch_size_actual, SEQ_LEN, n_features, device=device)

            # 生成器更新步骤
            opt_generator.zero_grad()

            # 生成合成潜在序列
            e_hat = generator(z)
            h_hat = supervisor(e_hat)

            # 合成数据的监督损失：让生成器学习时间一致性
            # 用 e_hat[t] 预测 e_hat[t+1]，因此对齐 e_hat[1:] 与 h_hat[:-1]
            g_loss_s = mse_loss(e_hat[:, 1:, :], h_hat[:, :-1, :])

            y_fake = discriminator(h_hat)
            y_fake_e = discriminator(e_hat)

            g_loss_u = bce_loss(y_fake, torch.ones_like(y_fake))
            g_loss_u_e = bce_loss(y_fake_e, torch.ones_like(y_fake_e))

            x_hat = recovery(h_hat)
            g_loss_v = get_moment_loss(batch, x_hat)

            g_loss = g_loss_u + g_loss_u_e + 100.0 * torch.sqrt(g_loss_s) + 100.0 * g_loss_v
            g_loss.backward()
            opt_generator.step()

            # 嵌入器更新步骤
            opt_embedder.zero_grad()

            h = embedder(batch)
            h_hat_sup = supervisor(h)
            # 监督损失：用 h[t] 预测 h[t+1]，对齐 h[1:] 与 h_hat_sup[:-1]
            g_loss_s = mse_loss(h[:, 1:, :], h_hat_sup[:, :-1, :])

            x_tilde = recovery(h)
            e_loss_t0 = mse_loss(x_tilde, batch)

            e_loss = 10.0 * torch.sqrt(e_loss_t0) + 0.1 * g_loss_s
            e_loss.backward()
            opt_embedder.step()

        # 带门控的判别器更新
        (batch,) = next(data_iter)
        batch = batch.to(device)
        batch_size_actual = batch.shape[0]
        z = torch.rand(batch_size_actual, SEQ_LEN, n_features, device=device)

        with torch.no_grad():
            h = embedder(batch)
            e_hat = generator(z)
            h_hat = supervisor(e_hat)

        y_real = discriminator(h)
        y_fake = discriminator(h_hat)
        y_fake_e = discriminator(e_hat)

        d_loss_real = bce_loss(y_real, torch.ones_like(y_real))
        d_loss_fake = bce_loss(y_fake, torch.zeros_like(y_fake))
        d_loss_fake_e = bce_loss(y_fake_e, torch.zeros_like(y_fake_e))

        d_loss = d_loss_real + d_loss_fake + gamma * d_loss_fake_e

        # 仅当损失 > 0.15 时训练判别器
        if d_loss.item() > 0.15:
            opt_discriminator.zero_grad()
            d_loss.backward()
            opt_discriminator.step()

        if step % 1000 == 0:
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            print(
                f"  Step {step:6,}: D={d_loss.item():.4f}, G={g_loss.item():.4f}, "
                f"g_s={g_loss_s.item():.4f}, g_v={g_loss_v.item():.4f}",
                flush=True,
            )

    print(f"Phase 3 complete. Final D={d_losses[-1]:.4f}, G={g_losses[-1]:.4f}")

# %% [markdown]
# ## 8. 生成合成数据

# %%
print("\n=== Generating Synthetic Data ===")

generator.eval()
supervisor.eval()
recovery.eval()

n_synthetic = len(sequences)
generated_batches = []

with torch.no_grad():
    for i in range(0, n_synthetic, BATCH_SIZE):
        batch_size = min(BATCH_SIZE, n_synthetic - i)
        z = torch.rand(batch_size, SEQ_LEN, n_features, device=device)
        e_hat = generator(z)
        h_hat = supervisor(e_hat)
        x_hat = recovery(h_hat)
        generated_batches.append(x_hat.cpu().numpy())

synthetic = np.vstack(generated_batches)
print(f"Generated {len(synthetic)} synthetic sequences")
print(f"Synthetic mean: {synthetic.mean():.4f} (real: {sequences.mean():.4f})")
print(f"Synthetic std:  {synthetic.std():.4f} (real: {sequences.std():.4f})")

# %% [markdown]
# ## 9. 评估
#
# 使用保真度、效用与隐私框架，并采用与原论文一致的 LSTM 评估方法。

# %% [markdown]
# ### 9.1 多样性：PCA 与 t-SNE 可视化

# %%
fig = plot_fidelity_comparison(
    sequences, synthetic, title="TimeGAN: Real vs Synthetic Distribution", n_samples=1000
)
plt.show()

# %% [markdown]
# ### 9.2 论文评估套件（基于 LSTM）
#
# 按 Yoon et al.（2019）运行完整评估，使用 LSTM 预测器和判别器，而不是树模型。

# %%
print("=" * 70)
print("TIMEGAN EVALUATION SUITE")
print("=" * 70)

# `EXPERIMENTS.md` 中的评估设置：
# - `hidden_dim=input_dim`，使用小型分类器减少过拟合；
# - `epochs_disc=250`，与基准一致。
eval_results = run_timegan_evaluation(
    synthetic=synthetic,
    real_train=sequences,
    real_holdout=holdout_sequences,
    hidden_dim=n_features,  # 为公平评估，必须与 input_dim 一致
    epochs_disc=250,  # 沿用 benchmark 实验设置
    quick_test=(TRAIN_STEPS < 1000),
    verbose=True,
    include_yoon=True,
)

disc_accuracy = eval_results["discriminative"]["accuracy"]
tstr_ratio = eval_results["predictive"]["ratio"]

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Discriminative Accuracy: {disc_accuracy:.1%} (target: ~50%)")
print(f"TSTR Ratio: {tstr_ratio:.3f} (target: ~1.0)")

# %% [markdown]
# ### 9.3 训练曲线

# %%
if not SKIP_TRAINING and embedding_losses:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(embedding_losses, color=COLORS["blue"], linewidth=1.5)
    axes[0].set_title("Phase 1: Embedding")
    axes[0].set_xlabel("Step (×1000)")
    axes[0].set_ylabel("Loss")

    axes[1].plot(supervisor_losses, color=COLORS["blue"], linewidth=1.5)
    axes[1].set_title("Phase 2: Supervisor")
    axes[1].set_xlabel("Step (×1000)")

    axes[2].plot(g_losses, label="Generator", color=COLORS["blue"], linewidth=1.5)
    axes[2].plot(d_losses, label="Discriminator", color=COLORS["amber"], linewidth=1.5)
    axes[2].set_title("Phase 3: Joint")
    axes[2].set_xlabel("Step (×1000)")
    axes[2].legend()

    fig.suptitle("TimeGAN Training Progress", fontsize=14, fontweight="semibold")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 10. 保存输出

# %%
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# 保存模型参数与训练配置
checkpoint = {
    "embedder": embedder.state_dict(),
    "recovery": recovery.state_dict(),
    "supervisor": supervisor.state_dict(),
    "generator": generator.state_dict(),
    "discriminator": discriminator.state_dict(),
    "config": {
        "tickers": TICKERS,
        "seq_len": SEQ_LEN,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "train_steps": TRAIN_STEPS,
    },
}
torch.save(checkpoint, CHECKPOINT_PATH)

# 保存仅在训练集上拟合的缩放器，供逆变换使用
joblib.dump(scaler, CHECKPOINT_DIR / "scaler.pkl")

# %%
# 保存评估摘要元数据
metadata = {
    "generator": "timegan",
    "paper": "Yoon et al., NeurIPS 2019",
    "created_at": datetime.now(UTC).isoformat(),
    "data_format": "multi_stock_adj_close",
    "tickers": TICKERS,
    "config": {
        "seq_len": SEQ_LEN,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "train_steps": TRAIN_STEPS,
    },
    "evaluation": {
        "discriminative_accuracy": float(disc_accuracy),
        "tstr_ratio": float(tstr_ratio),
    },
}
with open(CHECKPOINT_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# 保存真实与合成序列数组
np.save(CHECKPOINT_DIR / "synthetic.npy", synthetic)
np.save(CHECKPOINT_DIR / "real_train.npy", sequences)
np.save(CHECKPOINT_DIR / "real_holdout.npy", holdout_sequences)

# %%
# 保存 PCA 与 t-SNE 二维坐标，使书稿脚本
# `figures/scripts/generate_figure_5_04_timegan_fidelity.py` 无需重新训练即可渲染出版图。
# 这里使用与 `plot_fidelity_comparison()` 内部相同的参数，保证行内图与保存数组描述同一
# 投影。继续使用旧式全局随机数生成器（`np.random.seed` + `np.random.choice`），使子样本
# 索引对应辅助函数的 MT19937 序列，而不是 `np.random.default_rng` 的 PCG64 序列。
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

_n_viz = min(1000, len(sequences), len(synthetic))
np.random.seed(42)
_idx_real = np.random.choice(len(sequences), _n_viz, replace=False)
_idx_synth = np.random.choice(len(synthetic), _n_viz, replace=False)
_real_flat = sequences[_idx_real].mean(axis=1)
_synth_flat = synthetic[_idx_synth].mean(axis=1)

_pca = PCA(n_components=min(2, _real_flat.shape[1], _n_viz))
_pca.fit(_real_flat)
_real_pca = _pca.transform(_real_flat)
_synth_pca = _pca.transform(_synth_flat)

_combined = np.vstack([_real_flat, _synth_flat])
_tsne = TSNE(
    n_components=min(2, _real_flat.shape[1]),
    perplexity=min(40, max(2, _n_viz // 4)),
    max_iter=1000,
    random_state=42,
)
_combined_tsne = _tsne.fit_transform(_combined)
_real_tsne = _combined_tsne[:_n_viz]
_synth_tsne = _combined_tsne[_n_viz:]

np.save(CHECKPOINT_DIR / "fidelity_real_pca.npy", _real_pca)
np.save(CHECKPOINT_DIR / "fidelity_synth_pca.npy", _synth_pca)
np.save(CHECKPOINT_DIR / "fidelity_real_tsne.npy", _real_tsne)
np.save(CHECKPOINT_DIR / "fidelity_synth_tsne.npy", _synth_tsne)

print(f"\nSaved to {CHECKPOINT_DIR}/")

# %% [markdown]
# ## 总结
#
# 本 Notebook 实现了 Yoon et al.（NeurIPS 2019）的 **TimeGAN**：
#
# 1. **数据**：6 只股票（BA、CAT、DIS、GE、IBM、KO）的复权收盘价；
# 2. **架构**：使用 `ModuleList` GRU 的五组件系统，与 TensorFlow 实现匹配；
# 3. **训练**：三阶段、按更新步数训练，每阶段 10,000 步；
# 4. **评估**：基于 LSTM 的区分度得分与预测得分。
#
# ### 主要结果
#
# 在这里使用的六股票收盘价面板上，训练后的区分准确率为 67.9%；Yoon et al. 的目标约为
# 50%，此时判别器无法区分真实数据与合成数据。TSTR/TRTR MAE 比为 1.76，目标约为 1.0。
# 合成序列的分布矩与真实数据接近，均值为 0.376 对 0.366，标准差为 0.253 对 0.250；
# 但判别器与 TSTR 诊断显示，本次运行只保留了部分时间结构。
#
# ### 局限
#
# TimeGAN 侧重匹配整体分布，而不是尾部风险。其他方法见：
# - **尾部风险**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)；
# - **路径签名**：[`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)；
# - **扩散模型**：[`05_diffusion_ts`](05_diffusion_ts.ipynb)。
