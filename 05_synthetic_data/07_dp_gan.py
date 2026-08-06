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
# # 第 5 章：生成模型的差分隐私
#
# **第 5 章：合成数据生成**
# **对应小节**：5.7（验证：保真度、效用与隐私框架）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 也可以运行，但训练速度
# > 可能很慢。GPU 运行命令：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/07_dp_gan.py
# > ```
#
#
# ## 研究目的
#
# 本 Notebook 使用 PyTorch 官方差分隐私工具库 **Opacus**，展示如何在生成模型训练中应用
# **差分隐私（Differential Privacy，DP）**。训练得到的 GAN 具有形式化隐私保证，可限制
# 单条记录的信息泄露。
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 理解差分隐私框架与隐私预算（$\varepsilon$）；
# - 使用 Opacus 实现基于正确逐样本梯度的 DP-SGD 训练；
# - 观察 $\varepsilon$ 变化时的隐私与效用权衡；
# - 在隐私约束下评估合成数据质量。
#
# ## 前后关联
#
# - **上游**：ETF 资产池加载器（`data`）；
# - **教材**：5.7 节在 FUP 框架中讨论差分隐私。
#
# ---
#
# ## 核心概念
#
# 1. **差分隐私**：提供隐私保证的数学框架；
# 2. **DP-SGD**：逐样本梯度裁剪并加入噪声，而不是在批次层面裁剪；
# 3. **隐私预算（$\varepsilon$）**：衡量隐私与效用的权衡；
# 4. **隐私会计器**：跟踪训练期间累计的隐私成本。
#
# ## 为什么使用 Opacus？
#
# 正确实现 DP-SGD 需要：
# - **逐样本梯度**：标准 PyTorch 不直接提供；
# - **正确裁剪**：在聚合之前，而不是之后；
# - **隐私会计**：通过矩会计器准确计算 $\varepsilon$。
#
# Opacus 正确处理以上步骤。手工实现容易出错。
#
# ## 参考资料
#
# - Abadi et al. (2016). "Deep Learning with Differential Privacy"
# - [Opacus Documentation](https://opacus.ai/)
# - Yousefpour et al. (2021). "Opacus: User-Friendly Differential Privacy Library in PyTorch"

# %%
"""使用 Opacus 提供的隐私保证训练 DP-GAN。"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from plotly.subplots import make_subplots
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison

# %% tags=["parameters"]
# DP-GAN 参数（Abadi et al., 2016）
HIDDEN_DIM = 128  # 生成器与判别器的隐藏层维度
LATENT_DIM = 32  # 噪声向量维度
EPOCHS = 20  # 训练轮数
MAX_SYMBOLS = 0  # 0 表示使用默认列表；大于 0 时限制股票数量
SEED = 42

# %%
set_global_seeds(SEED)

# %%
# 配置
CONFIG = {
    # 数据
    "start_date": "2020-01-01",
    "n_features": 6,  # 使用的特征数
    # 模型
    "hidden_dim": HIDDEN_DIM,
    "latent_dim": LATENT_DIM,
    # 训练
    "epochs": EPOCHS,
    "batch_size": 64,
    "learning_rate": 1e-3,
    # 隐私参数
    "epsilon": 10.0,  # 目标隐私预算
    "delta": 1e-5,  # 隐私失效概率
    "max_grad_norm": 1.0,  # 逐样本梯度裁剪阈值
}

# 模型检查点配置
RETRAIN = False  # 即使检查点已存在，也可设为 True 重新训练
CHECKPOINT_PATH = get_output_dir(5, "dp_gan") / "checkpoints" / "dp_gan_model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Target privacy: (ε={CONFIG['epsilon']}, δ={CONFIG['delta']})")

# %% [markdown]
# ## 1. 差分隐私背景
#
# 若对任意只相差一条记录的相邻数据集 $D$、$D'$ 以及任意输出 $S$，随机算法
# $\mathcal{M}$ 满足：
#
# $$P[\mathcal{M}(D) \in S] \leq e^\varepsilon \cdot P[\mathcal{M}(D') \in S] + \delta$$
#
# 则称该算法满足 $(\varepsilon,\delta)$-差分隐私。
#
# - **$\varepsilon$（epsilon）**：隐私预算。值越低，隐私越强、效用越低；
# - **$\delta$（delta）**：隐私失效概率，应远小于 $1/n$。
#
# ### 常见的 $\varepsilon$ 取值
#
# | $\varepsilon$ 范围 | 隐私强度 | 适用场景 |
# |--------------------|--------------|----------|
# | $\varepsilon<1$ | 很强 | 医疗数据、金融 PII 等高度敏感数据 |
# | $1\leq\varepsilon\leq10$ | 中等 | 多数实际应用 |
# | $\varepsilon>10$ | 较弱 | 效用优先的场景 |
#
# ### DP-SGD 为什么需要逐样本梯度
#
# 标准梯度裁剪截断的是梯度**之和**，无法限制单个样本的贡献。DP-SGD 独立截断**每个
# 样本的梯度**，再加入与裁剪阈值成比例的噪声。

# %% [markdown]
# ## 2. 加载真实金融数据

# %%
# 加载 ETF 数据
print("Loading ETF data...")
df = load_etfs()

start_dt = date.fromisoformat(CONFIG["start_date"])

# 筛选近期数据与高成交量 ETF
_DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "XLF", "XLE", "XLK", "XLV"]
SYMBOLS = _DEFAULT_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else _DEFAULT_SYMBOLS

df = df.filter((pl.col("timestamp") >= start_dt) & pl.col("symbol").is_in(SYMBOLS))

print(f"Loaded {len(df)} rows for {len(SYMBOLS)} ETFs")

# %% [markdown]
# ## 3. 为 GAN 训练构造特征

# %%
# 按股票构造特征
features_list = []

for symbol in SYMBOLS:
    sym_df = df.filter(pl.col("symbol") == symbol).sort("timestamp")

    if len(sym_df) < 100:
        continue

    # 计算收益率与指标
    sym_df = sym_df.with_columns(
        [
            # 收益率
            (pl.col("close").pct_change() * 100).alias("ret_1d"),
            (pl.col("close").pct_change(5) * 100).alias("ret_5d"),
            # 波动率：收益率的 20 日滚动标准差
            (pl.col("close").pct_change().rolling_std(20) * 100 * np.sqrt(252)).alias("volatility"),
            # 成交量比率
            (pl.col("volume") / pl.col("volume").rolling_mean(20)).alias("volume_ratio"),
            # 归一化后的价格动量
            (
                (pl.col("close") - pl.col("close").rolling_mean(20))
                / pl.col("close").rolling_std(20)
            ).alias("momentum_z"),
            # 归一化后的最高价与最低价振幅
            ((pl.col("high") - pl.col("low")) / pl.col("close") * 100).alias("range_pct"),
        ]
    )

    # 删除 null 并选择特征
    feature_cols = ["ret_1d", "ret_5d", "volatility", "volume_ratio", "momentum_z", "range_pct"]
    sym_features = sym_df.select(feature_cols).drop_nulls()

    features_list.append(sym_features)

# 合并全部股票
all_features = pl.concat(features_list)
print(f"Total feature samples: {len(all_features)}")

# %%
# 转为 NumPy
feature_names = all_features.columns
real_data = all_features.to_numpy().astype(np.float32)

# 处理剩余无穷值
real_data = np.nan_to_num(real_data, nan=0.0, posinf=3.0, neginf=-3.0)

# 为 GAN 训练做归一化
data_mean = real_data.mean(axis=0)
data_std = real_data.std(axis=0) + 1e-8
data_normalized = (real_data - data_mean) / data_std

# 截断极端值
data_normalized = np.clip(data_normalized, -3, 3)

print(f"Feature matrix shape: {data_normalized.shape}")
print(f"Features: {feature_names}")

# 构造 DataLoader
dataset = TensorDataset(torch.FloatTensor(data_normalized))
# 注意：Opacus 最适合使用固定批次大小
train_loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True)

# %% [markdown]
# ## 4. 兼容 Opacus 的 GAN 架构
#
# Opacus 对模型架构有明确要求：
# - 不使用原地操作；
# - 使用 `nn.GroupNorm`，而不是 `nn.BatchNorm`，因为 BatchNorm 会破坏 DP；
# - 模型必须通过 `ModuleValidator.validate()`。


# %% [markdown]
# ### 生成器
#
# 生成器将随机噪声映射为合成特征向量，并将 `Tanh` 输出缩放到 $[-3,3]$，与归一化后的
# 数据范围一致。生成器不直接接触真实数据，因此无需做差分隐私调整。


# %%
class Generator(nn.Module):
    """用于表格数据的生成器网络。"""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),  # 输出位于 [-1,1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z) * 3  # 缩放到 [-3,3]，与归一化数据一致


# %% [markdown]
# ### 兼容 DP 的判别器
#
# 判别器处理真实数据，因此必须兼容差分隐私。关键架构约束是：**用 GroupNorm 替换
# BatchNorm**。BatchNorm 跨批次计算统计量，会泄露其他样本的信息，违反逐样本隐私保证；
# GroupNorm 则在每个样本内部独立计算。


# %%
class Discriminator(nn.Module):
    """判别器网络。

    使用 GroupNorm 替代 BatchNorm，因为 BatchNorm 会泄露其他样本的信息，从而违反
    差分隐私要求。
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GroupNorm(1, hidden_dim),  # 满足 DP 要求的归一化
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GroupNorm(1, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# %% [markdown]
# ### 初始化并验证模型
#
# Opacus 提供 `ModuleValidator`，用于检查模型是否兼容 DP-SGD，并自动修复常见问题，例如
# 替换剩余 BatchNorm 层。

# %%
# 初始化模型
input_dim = data_normalized.shape[1]
generator = Generator(CONFIG["latent_dim"], CONFIG["hidden_dim"], input_dim).to(device)
discriminator = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)

# 验证判别器是否兼容 Opacus
errors = ModuleValidator.validate(discriminator, strict=False)
if errors:
    print("Opacus compatibility issues:")
    for e in errors:
        print(f"  - {e}")
    # 自动修复
    discriminator = ModuleValidator.fix(discriminator)
    print("Fixed automatically.")
else:
    print("Discriminator is Opacus-compatible")

discriminator = discriminator.to(device)

# %% [markdown]
# ## 5. 使用 Opacus 与 DP-SGD 训练
#
# Opacus 包装模型、优化器与数据加载器，执行以下步骤：
# 1. 通过 `functorch` 计算逐样本梯度；
# 2. 将每个样本的梯度截断到 `max_grad_norm`；
# 3. 加入经过校准的高斯噪声；
# 4. 通过矩会计器跟踪隐私预算。


# %%
def train_dp_gan(
    generator: nn.Module,
    discriminator: nn.Module,
    train_loader: DataLoader,
    epochs: int,
    target_epsilon: float,
    target_delta: float,
    max_grad_norm: float,
) -> dict:
    """使用 Opacus 与 DP-SGD 训练 GAN。

    判别器接触真实数据，因此使用差分隐私训练。生成器训练时使用单独的判别器副本，避免
    反向传播触发 Opacus 钩子。

    这是 DP-GAN 的标准方法：
    1. 使用差分隐私训练判别器区分真实数据与合成数据；
    2. 将权重复制到无差分隐私钩子的判别器，供生成器训练；
    3. 生成器通过该副本反向传播，不产生额外隐私影响。
    """
    # 构造不带差分隐私钩子的判别器副本，供生成器训练
    discriminator_for_g = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)

    # 优化器
    opt_g = torch.optim.Adam(generator.parameters(), lr=CONFIG["learning_rate"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(
        discriminator.parameters(), lr=CONFIG["learning_rate"], betas=(0.5, 0.999)
    )

    # 使用 Opacus PrivacyEngine 包装判别器
    # 对小型数据集使用 RDP 会计器，提高数值稳定性
    privacy_engine = PrivacyEngine(accountant="rdp")

    discriminator_private, opt_d, train_loader_private = privacy_engine.make_private_with_epsilon(
        module=discriminator,
        optimizer=opt_d,
        data_loader=train_loader,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        epochs=epochs,
        max_grad_norm=max_grad_norm,
    )

    print("\nOpacus privacy parameters:")
    print(f"  Noise multiplier: {opt_d.noise_multiplier:.4f}")
    print(f"  Max grad norm: {max_grad_norm}")
    print(f"  Target: (ε={target_epsilon}, δ={target_delta})")

    history = {"g_loss": [], "d_loss": [], "epsilon": []}

    for epoch in tqdm(range(epochs), desc="Training DP-GAN"):
        epoch_g_loss = []
        epoch_d_loss = []

        for batch in train_loader_private:
            real_data = batch[0].to(device)
            batch_size = real_data.shape[0]

            # === 使用差分隐私训练判别器 ===
            # 生成合成数据并与计算图分离，不计算生成器梯度
            z = torch.randn(batch_size, CONFIG["latent_dim"], device=device)
            with torch.no_grad():
                fake_data = generator(z)

            # 判别器预测
            d_real = discriminator_private(real_data)
            d_fake = discriminator_private(fake_data)

            # Wasserstein 形式的损失对 GAN 而言比 BCE 更稳定
            # WGAN 需要施加 Lipschitz 约束。这里使用权重裁剪，而不是梯度惩罚，因为梯度惩罚
            # 需要梯度穿过插值样本，可能泄露隐私信息。权重裁剪与差分隐私兼容。
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()  # Opacus 在内部处理梯度裁剪与噪声注入

            # WGAN 要求使用权重裁剪施加 Lipschitz 约束
            # 在优化器更新之后应用，以约束更新后的权重
            clip_value = 0.01
            with torch.no_grad():
                for p in discriminator_private._module.parameters():
                    p.data.clamp_(-clip_value, clip_value)

            epoch_d_loss.append(d_loss.item())

            # 每个批次后将判别器权重同步到无钩子副本
            # 确保生成器面对的是最新判别器
            discriminator_for_g.load_state_dict(discriminator_private._module.state_dict())

            # === 训练生成器，不使用差分隐私 ===
            # 使用不带差分隐私钩子的判别器副本
            z = torch.randn(batch_size, CONFIG["latent_dim"], device=device)
            fake_data = generator(z)

            # 通过判别器副本反向传播
            d_fake = discriminator_for_g(fake_data)
            g_loss = -torch.mean(d_fake)  # 生成器希望 D(fake) 较高

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            epoch_g_loss.append(g_loss.item())

        # 跟踪已消耗的隐私预算
        epsilon_spent = privacy_engine.get_epsilon(target_delta)
        history["epsilon"].append(epsilon_spent)
        history["g_loss"].append(np.mean(epoch_g_loss))
        history["d_loss"].append(np.mean(epoch_d_loss))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | G: {history['g_loss'][-1]:.4f} | "
                f"D: {history['d_loss'][-1]:.4f} | ε: {epsilon_spent:.2f}"
            )

    final_epsilon = privacy_engine.get_epsilon(target_delta)
    print(f"\nFinal privacy guarantee: (ε={final_epsilon:.2f}, δ={target_delta})")

    return history, discriminator_private


# %% [markdown]
# ### 执行训练
#
# 使用配置的隐私预算训练 DP-GAN。Opacus 自动校准噪声乘数，使指定训练轮数内累计消耗的
# epsilon 恰好达到目标值。

# %%
# 检查现有模型检查点
checkpoint_exists = CHECKPOINT_PATH.exists()

if checkpoint_exists and not RETRAIN:
    print(f"\nLoading DP-GAN from checkpoint: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])
    history = checkpoint["history"]

    # 恢复归一化参数
    data_mean = checkpoint["data_mean"]
    data_std = checkpoint["data_std"]

    print(f"Checkpoint loaded! Final ε={history['epsilon'][-1]:.2f}")
    discriminator_trained = None  # 生成时不需要
else:
    if RETRAIN and checkpoint_exists:
        print("\nRETRAIN=True, retraining despite existing checkpoint...")
    else:
        print("\nNo checkpoint found, training from scratch...")

    history, discriminator_trained = train_dp_gan(
        generator=generator,
        discriminator=discriminator,
        train_loader=train_loader,
        epochs=CONFIG["epochs"],
        target_epsilon=CONFIG["epsilon"],
        target_delta=CONFIG["delta"],
        max_grad_norm=CONFIG["max_grad_norm"],
    )

    # 保存模型检查点
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator": generator.state_dict(),
        "discriminator": discriminator_trained._module.state_dict(),
        "history": history,
        "data_mean": data_mean,
        "data_std": data_std,
        "config": CONFIG,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")

# %% [markdown]
# ## 6. 生成合成数据


# %%
@torch.no_grad()
def generate_samples(generator: nn.Module, n_samples: int) -> np.ndarray:
    """生成合成样本，并还原至原始量纲。"""
    generator.eval()

    samples = []
    batch_size = 256

    for i in range(0, n_samples, batch_size):
        n = min(batch_size, n_samples - i)
        z = torch.randn(n, CONFIG["latent_dim"], device=device)
        batch = generator(z).cpu().numpy()
        samples.append(batch)

    synthetic_normalized = np.vstack(samples)

    # 还原至原始量纲
    synthetic = synthetic_normalized * data_std + data_mean

    return synthetic


# %%
N_GENERATE = min(len(real_data), 5000)
synthetic_data = generate_samples(generator, N_GENERATE)
print(f"Generated {len(synthetic_data)} synthetic samples with DP guarantees")

# %% [markdown]
# ## 7. 保真度：使用 PCA 与 t-SNE 做可视化比较
#
# 将真实数据与满足差分隐私的合成数据投影到二维空间，判断加入隐私噪声后生成器是否仍覆盖
# 数据流形中的相同区域。

# %%
fig = plot_fidelity_comparison(
    real_data[:N_GENERATE],
    synthetic_data,
    title=f"DP-GAN: Real vs Synthetic (ε={history['epsilon'][-1]:.1f})",
    n_samples=min(1000, N_GENERATE),
)
plt.show()

# %% [markdown]
# **结果解读**：差分隐私通过加入经过校准的噪声保护单条训练记录。与不采用差分隐私的 GAN
# 相比，真实与合成分布的重叠通常会减少。这种权衡符合预期：隐私保证越强，即
# $\varepsilon$ 越低，噪声越多，保真度越低。
# 下文使用量化指标衡量该权衡。

# %% [markdown]
# ## 8. 评估合成数据质量


# %%
def evaluate_quality(real: np.ndarray, synthetic: np.ndarray) -> dict:
    """评估合成数据质量。"""
    results = {}

    # 逐特征做统计比较
    print("\n" + "=" * 70)
    print("REAL vs DP-SYNTHETIC COMPARISON")
    print("=" * 70)
    print(
        f"{'Feature':<15} {'Real Mean':>12} {'Synth Mean':>12} {'Real Std':>12} {'Synth Std':>12}"
    )
    print("-" * 70)

    for i, name in enumerate(feature_names):
        real_mean = real[:, i].mean()
        synth_mean = synthetic[:, i].mean()
        real_std = real[:, i].std()
        synth_std = synthetic[:, i].std()
        print(
            f"{name:<15} {real_mean:>12.4f} {synth_mean:>12.4f} {real_std:>12.4f} {synth_std:>12.4f}"
        )

    # 整体指标
    results["mean_diff"] = np.mean(np.abs(real.mean(axis=0) - synthetic.mean(axis=0)))
    results["std_diff"] = np.mean(np.abs(real.std(axis=0) - synthetic.std(axis=0)))

    # 检查相关结构保留程度，并处理零方差特征产生的 NaN
    corr_real = np.corrcoef(real, rowvar=False)
    corr_synth = np.corrcoef(synthetic, rowvar=False)
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_synth = np.nan_to_num(corr_synth, nan=0.0)
    results["corr_diff"] = np.linalg.norm(corr_real - corr_synth, "fro") / corr_real.size

    print("-" * 70)
    print(f"Mean absolute difference: {results['mean_diff']:.4f}")
    print(f"Std absolute difference: {results['std_diff']:.4f}")
    print(f"Correlation distance (Frobenius): {results['corr_diff']:.4f}")

    return results


# %% [markdown]
# ### 执行质量评估

# %%
quality = evaluate_quality(real_data[:N_GENERATE], synthetic_data)

# %% [markdown]
# ## 8. 可视化训练过程与结果

# %%
# 同时跟踪隐私预算的训练曲线
fig = make_subplots(
    rows=1, cols=3, subplot_titles=["Generator Loss", "Discriminator Loss", "Privacy Budget (ε)"]
)

fig.add_trace(
    go.Scatter(y=history["g_loss"], mode="lines", name="G Loss", line_color=COLORS["amber"]),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(y=history["d_loss"], mode="lines", name="D Loss", line_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(y=history["epsilon"], mode="lines", name="ε spent", line_color=COLORS["copper"]),
    row=1,
    col=3,
)

fig.update_xaxes(title_text="Epoch")
fig.update_layout(
    title="DP-GAN Training with Opacus", height=350, showlegend=False, template="ml4t"
)
fig.show()

# %% [markdown]
# **结果解读**：损失曲线反映对抗训练与隐私噪声之间的张力。标准 GAN 的损失通常会趋于
# 稳定，而 DP-GAN 的损失更嘈杂，因为 Opacus 在每次梯度更新中加入经过校准的高斯噪声。
# 右图的 epsilon 轨迹展示隐私预算的消耗过程；由于每次训练更新都消耗一部分总预算，该值
# 单调增加。Epsilon 增长越快，表示每次更新从真实数据中提取的信息越多。

# %%
# 分布比较
n_features_to_plot = min(6, len(feature_names))
fig = make_subplots(
    rows=2, cols=3, subplot_titles=[feature_names[i] for i in range(n_features_to_plot)]
)

positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
for i, (row, col) in enumerate(positions[:n_features_to_plot]):
    fig.add_trace(
        go.Histogram(
            x=real_data[:, i],
            name="Real",
            opacity=0.6,
            marker_color=COLORS["blue"],
            nbinsx=30,
            legendgroup="real",
            showlegend=(i == 0),
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Histogram(
            x=synthetic_data[:, i],
            name="DP Synthetic",
            opacity=0.6,
            marker_color=COLORS["amber"],
            nbinsx=30,
            legendgroup="synthetic",
            showlegend=(i == 0),
        ),
        row=row,
        col=col,
    )

fig.update_layout(
    title=f"Real vs DP-Synthetic Distributions (ε={history['epsilon'][-1]:.2f})",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    barmode="overlay",
    template="ml4t",
)
fig.show()

# %%
# 相关系数热力图
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Real Data Correlations", "DP-Synthetic Correlations"]
)

corr_real = np.corrcoef(real_data, rowvar=False)
corr_synth = np.corrcoef(synthetic_data, rowvar=False)

fig.add_trace(
    go.Heatmap(z=corr_real, x=feature_names, y=feature_names, colorscale="RdBu", zmid=0),
    row=1,
    col=1,
)
fig.add_trace(
    go.Heatmap(z=corr_synth, x=feature_names, y=feature_names, colorscale="RdBu", zmid=0),
    row=1,
    col=2,
)

fig.update_layout(title="Correlation Structure Preservation", height=400, template="ml4t")
fig.show()

# %% [markdown]
# **结果解读**：相关系数热力图展示差分隐私训练对跨特征依赖关系的保留程度。如果差异呈现
# 明显的对角占优，说明边际分布已被捕捉，但联合结构丢失；当隐私噪声淹没较弱的特征间信号
# 时，这是常见失效模式。在中等 epsilon 值，即 5 至 10 下，生成器通常可以捕捉最强的
# 相关关系，例如收益率与动量；但成交量比率与波动率等细微关系需要更多训练信号，可能超出
# 隐私预算允许的范围。

# %% [markdown]
# ## 9. 隐私-效用权衡分析
#
# 比较不同隐私预算对合成数据质量的影响。

# %%
# 执行权衡分析
epsilon_values = [1.0, 5.0, 10.0, 50.0]
tradeoff_results = []

print("\n" + "=" * 60)
print("PRIVACY-UTILITY TRADE-OFF ANALYSIS")
print("=" * 60)

for eps in epsilon_values:
    print(f"\n--- Testing ε = {eps} ---")

    # 全新模型
    gen = Generator(CONFIG["latent_dim"], CONFIG["hidden_dim"], input_dim).to(device)
    disc = Discriminator(input_dim, CONFIG["hidden_dim"]).to(device)
    disc = ModuleValidator.fix(disc).to(device)

    # 使用较少训练轮数快速训练
    _, _ = train_dp_gan(
        generator=gen,
        discriminator=disc,
        train_loader=train_loader,
        epochs=10,
        target_epsilon=eps,
        target_delta=CONFIG["delta"],
        max_grad_norm=CONFIG["max_grad_norm"],
    )

    # 评估
    synth = generate_samples(gen, 1000)
    q = evaluate_quality(real_data[:1000], synth)
    tradeoff_results.append({"epsilon": eps, **q})

# %%
# 绘制权衡曲线
results_df = pl.DataFrame(tradeoff_results)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Mean Difference vs Privacy", "Correlation Distance vs Privacy"],
)

fig.add_trace(
    go.Scatter(
        x=results_df["epsilon"].to_list(),
        y=results_df["mean_diff"].to_list(),
        mode="lines+markers",
        marker=dict(size=10),
        line_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=results_df["epsilon"].to_list(),
        y=results_df["corr_diff"].to_list(),
        mode="lines+markers",
        marker=dict(size=10),
        line_color=COLORS["amber"],
    ),
    row=1,
    col=2,
)

fig.update_xaxes(
    title_text="Privacy Budget (ε)",
    type="log",
    tickvals=[1, 5, 10, 50],
    ticktext=["1", "5", "10", "50"],
)
fig.update_yaxes(title_text="Error (lower is better)")
fig.update_layout(
    title="Privacy-Utility Trade-off: Lower ε = More Privacy, Higher Error",
    height=400,
    showlegend=False,
    template="ml4t",
)
fig.show()

# %% [markdown]
# **结果解读**：权衡曲线量化差分隐私的根本矛盾：隐私保证越强，即 epsilon 越低，每次
# 梯度更新需要加入的噪声越多，生成器学习分布结构的能力越弱。对数横轴表明质量提升与
# epsilon 大致呈对数关系；隐私预算从 5 增加到 10 的改善，远小于从 1 增加到 2。对金融
# 应用而言，需要判断 `epsilon=50` 相比 `epsilon=10` 的边际质量收益是否值得牺牲隐私保证。
# 在共享客户交易数据等受监管场景中，epsilon 通常不应超过 10。

# %% [markdown]
# ## 核心结论
#
# 1. **隐私与效用的权衡是基本约束**：隐私保证越强，即 epsilon 越低，梯度中加入的噪声
#    越多，合成数据质量越低。该权衡大致呈对数关系：epsilon 从 1 增加到 10 时质量提升
#    较快，之后趋于平缓。对金融应用，epsilon 取 5 至 10 通常能提供实用折中；
#
# 2. **关键在于 Opacus 的逐样本梯度**：标准 PyTorch 截断的是批次梯度，无法限制单个样本
#    的贡献。Opacus 使用 `functorch` 计算逐样本梯度，分别截断到 `max_grad_norm`，再加入
#    经过校准的噪声。手工实现该流程很容易出错，Opacus 则从机制上保证实现正确；
#
# 3. **Epsilon 衡量累计信息泄露**：每次训练更新都消耗一部分隐私预算，隐私会计器
#    （Rényi DP）对此进行精确跟踪。Epsilon 耗尽后，若不削弱隐私保证，就不能继续训练。
#    因此 `make_private_with_epsilon` 会校准噪声，使预算在各训练轮次之间均匀分配；
#
# 4. **架构约束会影响差分隐私**：BatchNorm 跨批次计算统计量，会泄露其他样本信息，
#    因而违反差分隐私。GroupNorm 与 LayerNorm 是兼容差分隐私的替代方案。训练前应使用
#    `ModuleValidator` 检查兼容性。
#
# **下一步**：5.7 节介绍完整的保真度、效用与隐私评估框架，将 DP-GAN 与前述不采用
# 差分隐私的生成器对照。
#
# **教材**：第 5 章 5.7 节在更完整的 FUP 框架中讨论差分隐私，包括成员推断攻击与最近邻
# 隐私指标；这些指标是形式化 epsilon 保证的补充。

# %%
# 保存满足差分隐私的合成数据，与其他生成器保持一致
output_dir = get_output_dir(5, "dp_gan")
output_dir.mkdir(parents=True, exist_ok=True)

# 使用特征名保存为 Parquet
synthetic_df = pl.DataFrame(synthetic_data, schema=feature_names)
output_path = output_dir / "dp_gan_samples.parquet"
synthetic_df.write_parquet(output_path)
print(f"\nSaved DP synthetic data to {output_path}")

# 同时保存元数据
metadata = {
    "epsilon": float(history["epsilon"][-1]),
    "delta": CONFIG["delta"],
    "n_samples": len(synthetic_data),
    "features": feature_names,
    "quality": quality,
}
print(f"Final privacy guarantee: (ε={metadata['epsilon']:.2f}, δ={metadata['delta']})")

print("\nDP-GAN notebook complete!")
