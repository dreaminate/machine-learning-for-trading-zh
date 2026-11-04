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
# <a id="timegan-time-series-generative-adversarial-networks"></a>
#
# # TimeGAN：时间序列生成对抗网络
#
# **Docker 镜像**：`ml4t-gpu`
#
# **书籍对应章节**：第 5 章第 5.5 节（金融时间序列生成对抗网络）
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/01_timegan.py
# > ```
#
#
# 本 Notebook 实现 Yoon、Jarrett 与 van der Schaar 在 NeurIPS 2019 提出的 **TimeGAN**，
# 这是合成金融时间序列生成领域的基础架构。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 理解 TimeGAN 的五组件架构，以及潜在空间训练的作用；
# - 实现三阶段训练流程（嵌入器 → 监督器 → 联合 GAN）；
# - 使用保真度、效用与隐私框架评估合成数据；
# - 采用正确的时间切分执行“合成数据训练、真实数据测试”（TSTR）验证。
#
# <a id="why-timegan-matters"></a>
#
# ## TimeGAN 的重要性
#
# TimeGAN 引入两项关键设计，用于应对标准 GAN 的局限：
#
# 1. **逐步监督损失**：标准 GAN 只学习整体分布；TimeGAN 对 t → t+1 的时间转移加入
#    显式监督。
#
# 2. **学习得到的嵌入空间**：TimeGAN 不直接在原始数据上操作，而是学习潜在表示，并在
#    该空间中进行对抗训练。
#
# TimeGAN 仍是比较新方法时常用的基准模型。
#
# <a id="data-format"></a>
#
# ## 数据格式
#
# 本 Notebook 使用六只股票（BA、CAT、DIS、GE、IBM、KO），建模其**日对数收益率**。与单只股票的 OHLCV 相比，多股票
# 面板能让模型接触到更广泛的波动率和趋势状态分布。
#
# 选择收益率而非价格水平是评估要求所决定的，不是风格偏好。这里每个模块的输出端都是 sigmoid，因此生成器只能输出 $[0, 1]$ 内的
# 数值；输入也根据训练期拟合的统计量做 min-max 缩放到该范围。价格水平带有趋势，因此后续留出期会超出缩放器在训练期拟合的
# 范围。若用这种留出集计算 TSTR 得分，衡量的就会是在数据支持范围严重偏移下的预测效用：合成训练数据无法超过 1，而大多数
# 留出目标都高于 1。这会让人无法判断得分反映的是时间保真度，还是范围偏移。对数收益率足够平稳，留出集仍处于拟合范围
# 内，从而消除这一混杂因素。下方会测量上述两方面，而不是直接断言。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - **论文**：Yoon, J., Jarrett, D., & van der Schaar, M. (2019).
#   "Time-series Generative Adversarial Networks." NeurIPS 2019.
# - **官方代码**：https://github.com/jsyoon0823/TimeGAN

# %%
"""TimeGAN——时间序列生成对抗网络。"""

import hashlib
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

from data import load_us_equities
from utils.paths import get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_with_alt

# %% tags=["parameters"]
TRAIN_STEPS = 10000  # 每个训练阶段的更新步数（与官方仓库一致）
RETRAIN = False  # 即使检查点存在，设为 True 也会重新训练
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
# 数据选择依据：六只股票面板覆盖不同的波动率和趋势状态，
# 因此，相比单只股票的四个 OHLCV 字段，
# 这一面板能为嵌入器提供更广泛的特征分布。
TICKERS = ["BA", "CAT", "DIS", "GE", "IBM", "KO"]
SEQ_LEN = 24
HIDDEN_DIM = 24
NUM_LAYERS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
D_GATING_THRESHOLD = 0.15  # 判别器损失低于此值时跳过该步更新

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %% [markdown]
# <a id="timegan-architecture"></a>
#
# ## TimeGAN 架构
#
# TimeGAN 由五个相互连接、在共享潜在空间中运行的模块组成：
#
# | 模块 | 作用 | 训练阶段 |
# |------|------|----------|
# | **Embedder** | 原始数据 → 潜在空间 | 阶段 1（自编码器） |
# | **Recovery** | 潜在表示 → 原始数据重建 | 阶段 1（自编码器） |
# | **Supervisor** | 预测下一潜在时间步 | 阶段 2（时序） |
# | **Generator** | 从噪声生成潜在序列 | 阶段 3（联合 GAN） |
# | **Discriminator** | 判别真实与合成潜在序列 | 阶段 3（联合 GAN） |

# %%
if (ASSETS_DIR / "timegan_architecture.jpeg").exists():
    display(Image(ASSETS_DIR / "timegan_architecture.jpeg", width=700))

# %% [markdown]
# <a id="1-load-data"></a>
#
# ## 1. 加载数据
#
# 选取波动率和趋势状态各异的六只股票，并将其转换为日对数收益率。返回的数组比价格面板少一行，
# 每个收益率的时间戳取其对应两天中的*较晚一天*。


# %%
def load_price_panel(tickers: list[str], start_year: str = "2000"):
    """返回 tickers 对应的无缺口复权收盘价宽表。"""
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

    return df


def load_multi_stock_data(
    tickers: list[str], start_year: str = "2000"
) -> tuple[np.ndarray, np.ndarray]:
    """加载多只股票复权收盘价的日对数收益率。"""
    df = load_price_panel(tickers, start_year)
    prices = df.values.astype(np.float32)
    assert (prices > 0).all(), "adjusted close must be positive to take logs"

    # 收益率以覆盖区间中较晚的一天作为日期，因此第一天价格没有对应收益率，
    # 并会从两个数组中一起剔除。
    data = np.diff(np.log(prices), axis=0).astype(np.float32)
    timestamps = df.index.to_numpy()[1:]

    print(f"Loaded {len(df)} price rows -> {len(data)} return rows, {len(tickers)} stocks")
    print(f"Return date range: {timestamps[0]} to {timestamps[-1]}")
    print(f"Stocks: {', '.join(tickers)}")

    return data, timestamps


# %% [markdown]
# <a id="why-not-price-levels"></a>
#
# ### 为什么不用价格水平
#
# 在加载收益率之前，先衡量使用价格水平会带来什么问题。对价格面板采用相同的训练集比例拟合
# min-max 缩放器，再转换留出集，并统计生成器永远无法生成的单元格数量。

# %%
_levels = load_price_panel(TICKERS).values.astype(np.float32)
_split = int(len(_levels) * 0.8)
_level_holdout = MinMaxScaler().fit(_levels[:_split]).transform(_levels[_split:])
_level_seqs = np.array(
    [_level_holdout[i : i + SEQ_LEN] for i in range(len(_level_holdout) - SEQ_LEN)]
)
_usable = ((_level_seqs >= 0) & (_level_seqs <= 1)).all(axis=(1, 2))

print("If the model were trained on price levels:")
print(f"  holdout scaled range: [{_level_holdout.min():.2f}, {_level_holdout.max():.2f}]")
print(f"  holdout cells outside [0, 1]: {((_level_holdout < 0) | (_level_holdout > 1)).mean():.1%}")
print(f"  holdout sequences fully inside [0, 1]: {_usable.sum()} of {len(_level_seqs)}")

# %%
all_data, all_timestamps = load_multi_stock_data(TICKERS)
n_features = all_data.shape[1]  # 实际找到的股票数可能与 TICKERS 不同
print(f"Shape: {all_data.shape} (days × stocks)")

# %% [markdown]
# <a id="temporal-trainholdout-split"></a>
#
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
# <a id="2-normalize-and-create-sequences"></a>
#
# ## 2. 归一化并构造序列

# %% [markdown]
# 缩放器只在训练期拟合，因此留出集的任何信息都不会传入模型。这样，留出集的缩放后范围取决于
# 数据本身，而不是由代码刻意安排；选择收益率而非价格水平，关键也在于这个范围：每个模块都以
# sigmoid 结尾，因此，落在 $[0, 1]$ 之外的留出单元格对应生成器无法生成的数值，不能据此公平地
# 进行 TSTR 比较。

# %%
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data).astype(np.float32)
holdout_scaled = scaler.transform(holdout_data).astype(np.float32)

out_of_range = float(((holdout_scaled < 0) | (holdout_scaled > 1)).mean())
print(f"Train scaled range:   [{train_scaled.min():.4f}, {train_scaled.max():.4f}]")
print(f"Holdout scaled range: [{holdout_scaled.min():.4f}, {holdout_scaled.max():.4f}]")
print(f"Holdout cells outside the generator's [0, 1] range: {out_of_range:.2%}")

# 留出集超出该范围正是这种数据表示要避免的问题，
# 因此此处会停止 Notebook，而不让它继续计算 TSTR 得分，
# 以免该得分被误读为对生成器的评价。
assert out_of_range < 0.01, (
    f"{out_of_range:.1%} of holdout cells fall outside [0, 1]; a sigmoid-bounded "
    "generator cannot reach them and the TSTR comparison would measure the scaling"
)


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
# <a id="3-model-components"></a>
#
# ## 3. 模型组件
#
# 使用 ModuleList 保存独立的 GRU 层，以匹配 TensorFlow 的逐层构造方式，并与官方实现
# 保持一致。


# %%
class Embedder(nn.Module):
    """使用堆叠 GRU 层和带 sigmoid 激活的全连接层，将原始序列映射到潜在空间。"""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        # 手动堆叠 GRU 层，以准确匹配 TensorFlow 的行为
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
    """从潜在空间重建序列。"""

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
    """预测下一个潜在时间步，使用 num_layers-1 层。"""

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
    """从噪声生成潜在序列。"""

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
    """判别潜在序列是真实还是合成的。"""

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
# <a id="4-initialize-models"></a>
#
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

# %% [markdown]
# <a id="reusing-a-checkpoint"></a>
#
# ### 复用检查点
#
# 只有在训练对象相同的情况下，检查点才可以与重新运行互换。仅凭权重无法判断它们是针对什么数据拟合的，
# 因此程序会逐项比较随权重保存的配置；如果发现不匹配，就重新训练而不加载检查点。若没有这项检查，
# 针对价格水平训练的检查点就可能被悄悄加载到这个使用收益率的 Notebook 中，下面所有数值描述的都将是
# 一个针对不同目标拟合的模型。
#
# 比较范围必须涵盖所有会改变权重的因素，而不只是描述数据的因素。相同输入下，不同随机种子、批次大小、
# 学习率和判别器门控阈值都会产生不同模型，因此这四项也会一并比较。较早保存、未记录这些配置的检查点
# 会被视为不匹配并触发重新训练——这是更安全的处理方式。
#
# `TICKERS` 标识列名，却不能标识列中的数据内容；股票数据也会在本 Notebook 之外更新。数据更新会改变训练行，
# 从而改变据此拟合的缩放器。若不检查，运行时就会用一种归一化方式处理数据，却评估在另一种归一化方式下拟合的
# 权重，并用后者覆盖 `scaler.pkl`。对训练行计算摘要值可以避免这种情况。

# %%
CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoint.pt"
SKIP_TRAINING = False

RUN_CONFIG = {
    "tickers": TICKERS,
    "representation": "log_returns",
    "train_data_digest": hashlib.sha256(np.ascontiguousarray(train_data)).hexdigest()[:16],
    "seq_len": SEQ_LEN,
    "hidden_dim": HIDDEN_DIM,
    "num_layers": NUM_LAYERS,
    "train_steps": TRAIN_STEPS,
    # 这些配置都会改变权重，因此在不同配置下拟合的检查点并不是本次运行的模型。
    # SEED 是 papermill 参数，因此也必须纳入配置；
    # 否则，改用另一随机种子时就会加载前一次随机种子对应的权重。
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "d_gating_threshold": D_GATING_THRESHOLD,
}

if CHECKPOINT_PATH.exists() and not RETRAIN:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", {})
    mismatched = {
        key: (saved_config.get(key), value)
        for key, value in RUN_CONFIG.items()
        if saved_config.get(key) != value
    }
    if "history" not in checkpoint:
        print(
            f"Checkpoint at {CHECKPOINT_PATH} predates loss-history saving; retraining so "
            "the training section has its figure."
        )
    elif mismatched:
        print(f"Checkpoint at {CHECKPOINT_PATH} does not match this run; retraining.")
        for key, (was, now) in mismatched.items():
            print(f"  {key}: checkpoint has {was!r}, this run needs {now!r}")
    else:
        print(f"Loading checkpoint from {CHECKPOINT_PATH}")
        embedder.load_state_dict(checkpoint["embedder"])
        recovery.load_state_dict(checkpoint["recovery"])
        supervisor.load_state_dict(checkpoint["supervisor"])
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        history = checkpoint["history"]
        embedding_losses = history["embedding"]
        supervisor_losses = history["supervisor"]
        g_losses = history["generator"]
        d_losses = history["discriminator"]
        print("Checkpoint loaded - skipping training")
        SKIP_TRAINING = True

# %% [markdown]
# <a id="three-phase-training"></a>
#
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
# <a id="5-phase-1-embedding-training"></a>
#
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

    for step in range(TRAIN_STEPS):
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
# <a id="6-phase-2-supervisor-training"></a>
#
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

    for step in range(TRAIN_STEPS):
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
# <a id="7-phase-3-joint-adversarial-training"></a>
#
# ## 7. 阶段 3：联合对抗训练
#
# 在保持重建损失和监督损失的同时，对生成器与判别器进行对抗训练。关键细节：
# - 每更新一次判别器，就更新两次生成器与嵌入器；
# - 判别器门控：只有判别器损失超过 `D_GATING_THRESHOLD` 时才执行更新，以免已经占优的判别器
#   压制生成器。


# %%
def get_moment_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """匹配真实数据与合成数据的前两个矩。"""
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

        if d_loss.item() > D_GATING_THRESHOLD:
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
# <a id="8-generate-synthetic-data"></a>
#
# ## 8. 生成合成数据
#
# 训练过程会抽取数百万个随机数，而加载检查点不会，因此两条路径到达这里时的 RNG 状态不同。这样一来，
# 后续所有随机过程——包括输入生成器的噪声，以及评估流程内部的初始化——都会因路径不同而产生差异，
# 即使两次运行使用的是同一组权重。此处重新设定随机种子，可以让两条路径生成相同的合成序列。

# %%
set_global_seeds(SEED)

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
# <a id="9-evaluation"></a>
#
# ## 9. 评估
#
# 使用保真度、效用与隐私框架，并采用与原论文一致的 LSTM 评估方法。

# %% [markdown]
# <a id="diversity-pca-and-t-sne-projections"></a>
#
# ### 多样性：PCA 与 t-SNE 投影

# %%
fig = plot_fidelity_comparison(
    sequences, synthetic, title="Real and synthetic sequences in two projections", n_samples=1000
)
show_with_alt(
    fig,
    "Two scatter panels of the same real and synthetic sequences. In the PCA "
    "projection the real points form a broad cloud around the origin while the "
    "synthetic points sit in a short horizontal sliver at its centre. In the t-SNE "
    "projection the two occupy separate regions of the plane, synthetic to the left "
    "and real to the right, with almost no interleaving.",
)

# %% [markdown]
# **读图。** 两个面板都没有显示两组数据彼此重叠。在 PCA 投影中，合成序列只占据真实数据云团中心的一条
# 狭长区域，因此沿着承载真实数据大部分方差的方向，其变化远小于真实序列。在 t-SNE 投影中，两组数据落在
# 不同区域。下方评估流程打印的区分准确率为图中现象提供了量化指标。
#
# 应将这些图与上方生成单元打印的均值和标准差一并阅读；后两者与真实数据的数值接近。这两种观察并不矛盾，
# Notebook 末尾的部分将解释原因：合并后数据的矩只是一个较弱的要求，而这些面板展示了它没有约束的方面。

# %% [markdown]
# <a id="paper-evaluation-suite-lstm-based"></a>
#
# ### 论文评估方案（基于 LSTM）
#
# 按 Yoon et al.（2019）运行完整评估，使用 LSTM 预测器和判别器，而不是树模型。

# %%
print("=" * 70)
print("TIMEGAN EVALUATION SUITE")
print("=" * 70)

# EXPERIMENTS.md 中的评估设置：
# - `hidden_dim=input_dim`，使用小型分类器减少过拟合；
# - `epochs_disc=250`，与基准一致。
eval_results = run_timegan_evaluation(
    synthetic=synthetic,
    real_train=sequences,
    real_holdout=holdout_sequences,
    hidden_dim=n_features,  # 为公平评估，必须与 input_dim 一致
    epochs_disc=250,  # 沿用基准实验设置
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
# <a id="training-curves"></a>
#
# ### 训练曲线

# %%
if embedding_losses:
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

    fig.suptitle("Loss curves for the three training phases", fontsize=14, fontweight="semibold")
    show_with_alt(
        fig,
        "Three panels, each against training step in thousands and each on its own "
        "vertical scale. The embedding autoencoder loss declines unevenly across the "
        "whole run; the supervisor loss drops sharply inside the first thousand steps "
        "and is flat after that; the third panel plots the generator and discriminator "
        "losses of the joint phase together, the generator falling steeply inside the "
        "first thousand steps and then running flat, and the discriminator flat across "
        "the whole run at a level a little below where the generator settles.",
    )

# %% [markdown]
# <a id="10-save-outputs"></a>
#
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
    "config": RUN_CONFIG,
    # 训练部分会绘制这些记录。若不保存它们，加载检查点时该部分就不会生成图，
    # 因此它们要与所描述的权重一同保存。
    "history": {
        "embedding": embedding_losses,
        "supervisor": supervisor_losses,
        "generator": g_losses,
        "discriminator": d_losses,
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
    "data_format": "multi_stock_adj_close_log_returns",
    "tickers": TICKERS,
    "config": RUN_CONFIG,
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

# %% [markdown]
# <a id="persisting-the-projection-coordinates"></a>
#
# ### 保存投影坐标
#
# 书籍仓库的 Hard Rule 15 脚本
# `05_synthetic_data/figures/scripts/generate_figure_5_04_timegan_fidelity.py`
# 无需重新训练即可重新生成出版用图。该脚本读取
# `05_synthetic_data/figures/data/timegan_fidelity/` 下随仓库提供的副本，因此在有人重新将这些数组纳入仓库之前，
# 它不会跟踪当前保存的数组。
#
# 投影使用 `plot_fidelity_comparison()` 内部采用的参数计算，因此 Notebook 内嵌显示的图和持久化数组描述的是同一
# 投影。这也包括旧式的全局 RNG 设种方式：先调用 `np.random.seed`，再调用 `np.random.choice`。因此，子样本索引
# 遵循该辅助函数使用的 MT19937 序列，而不是 `np.random.default_rng` 生成的 PCG64 序列。

# %%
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
# <a id="summary"></a>
#
# ## 总结
#
# 本 Notebook 实现了 Yoon et al.（NeurIPS 2019）的 **TimeGAN**：
#
# 1. **数据**：6 只不同的股票（BA、CAT、DIS、GE、IBM、KO）的复权收盘价；
# 2. **架构**：使用 ModuleList GRU 的五组件系统，与 TensorFlow 实现匹配；
# 3. **训练**：三阶段、按更新步数训练，每阶段 10,000 步；
# 4. **评估**：基于 LSTM 的区分度得分与预测得分。
#
# <a id="reading-the-two-scores"></a>
#
# ### 如何解读这两个得分
#
# 上方打印了这两项诊断结果，这里不直接引用具体数值，因为它们会随运行而变化；把数值写进说明文字后，文字就无法
# 持续对应产生该数值的代码。固定不变的是解读这些数值的方法。
#
# **区分准确率**通过训练分类器区分真实序列与合成序列，并报告其在留出集上的准确率。基准是随机猜测水平，即二分之一，
# 而不是零：数值接近二分之一表示分类器无法区分两者，数值越高则表示它越能区分。留出集准确率并不以下限为随机猜测水平，
# 因此远低于二分之一也可能出现，但这不代表结果更好——它可能反映抽样波动、分类器未能泛化，或两组数据之间存在偏移。
# 无论朝哪个方向大幅偏离，都应进一步调查，而不应直接作为结果报告。
#
# **TSTR/TRTR 比率**将使用合成数据训练的预测器误差，除以使用真实数据训练的同一预测器误差；两者都在真实留出集上评分。
# 该比率的目标值为 1，表示合成数据可以无损替代真实数据；高于 1 则表示效果较差。
#
# 预测器的输出层是线性的、没有取值范围限制，因此它可以预测生成器范围之外的值；即使留出集超出该范围，比率也不会因此
# 失去意义，但会受到混杂因素影响。对于价格水平，合成训练数据被限制在 $[0, 1]$，而大多数留出目标值都大于 1，正如数据
# 加载前的单元所示。跨越这一差距计算的比率，无法区分究竟是生成器没有捕捉到时间结构，还是目标值超出了合成数据覆盖范围。
# 使用收益率时，留出集保持在拟合范围内；归一化部分的断言会对此进行约束，因此该比率回答的是一个问题，而不是两个问题。
#
# <a id="when-the-moments-agree-and-the-discriminator-does-not"></a>
#
# ### 矩相符、判别器却能区分时
#
# 生成单元会打印合成数据与真实数据的均值和标准差；在本次运行中，两者精确到小数点后约两位时相符。尽管如此，上方打印的
# 区分准确率仍远离随机猜测水平。这两点并不矛盾；本章专门讨论评估的部分，正是要将它们放在一起考察。
#
# 匹配合并后分布的前两个矩是一项较弱的要求。它没有说明序列内部数值的顺序、波动率如何聚集，也没有说明六只股票在同一天的
# 依赖关系。读取完整序列的分类器可以利用其中任何一种信息；准确率高，说明它找到了可利用的信息。但仅凭准确率无法判断生成器
# 漏掉了其中哪一种——准确率只是一个数值；若要诊断，还需结合本章与该得分一同介绍的风格化事实和依赖关系检查。
#
# 这也是同时报告两项诊断，而不是只选其一的原因。比率接近 1 表示，在这个特定任务中，使用合成数据训练的下游预测器能够
# 迁移到真实数据；这是关于效用的结论。它并不表示合成序列与真实序列无法区分，而后者才是判别器所检验的内容。
#
# <a id="limitations"></a>
#
# ### 局限
#
# TimeGAN 侧重匹配整体分布，而非尾部风险。其他方法参见：
# - **尾部风险**：参见 [`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)；
# - **路径签名**：参见 [`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)；
# - **扩散模型**：参见 [`05_diffusion_ts`](05_diffusion_ts.ipynb)。
