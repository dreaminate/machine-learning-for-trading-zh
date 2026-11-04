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
# <a id="chapter-5-differential-privacy-for-generative-models"></a>
#
# # 第 5 章：生成模型的差分隐私
#
# **第 5 章：合成数据生成**
# **章节对应**：第 5.8 节（应用 Fidelity-Utility-Privacy 框架）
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
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 Notebook 使用 PyTorch 官方差分隐私工具库 **Opacus**，展示如何在生成模型训练中应用
# **差分隐私（Differential Privacy，DP）**。训练得到的 GAN 具有形式化隐私保证，可限制
# 单条记录的信息泄露。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 理解差分隐私框架与隐私预算（ε）；
# - 使用 Opacus 实现基于正确逐样本梯度的 DP-SGD 训练；
# - 观察 ε 变化时的隐私与效用权衡；
# - 在隐私约束下评估合成数据质量。
#
# <a id="cross-references"></a>
#
# ## 前后关联
#
# - **上游**：ETF Universe 数据加载器（`data`）
# - **书籍**：第 5.8 节讨论 FUP 框架中的差分隐私
#
# ---
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# 1. **差分隐私**：提供隐私保证的数学框架；
# 2. **DP-SGD**：逐样本梯度裁剪并加入噪声，而不是在批次层面裁剪；
# 3. **隐私预算（ε）**：衡量隐私与效用的权衡；
# 4. **隐私会计器**：跟踪训练期间累计的隐私成本。
#
# <a id="why-opacus"></a>
#
# ## 为什么使用 Opacus？
#
# 正确实现 DP-SGD 需要：
# - **逐样本梯度**：标准 PyTorch 不直接提供；
# - **正确裁剪**：在聚合之前，而不是之后；
# - **隐私会计**：通过矩会计器准确计算 ε。
#
# Opacus 正确处理以上步骤。手工实现容易出错。
#
# <a id="references"></a>
#
# ## 参考资料
#
# - Abadi et al. (2016). "Deep Learning with Differential Privacy"
# - [Opacus Documentation](https://opacus.ai/)
# - Yousefpour et al. (2021). "Opacus: User-Friendly Differential Privacy Library in PyTorch"

# %%
"""使用 Opacus 提供的隐私保证训练 DP-GAN。"""

import logging
import warnings
from datetime import date

# 按警告类别和模块限定屏蔽范围，使本 Notebook 自身代码发出的警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="opacus")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
# 这个钩子警告由 C 层触发，因此归因于 `sys` 而非 torch，上方的模块过滤器看不到它。该警告会出现，是因为 opacus 在判别器第一层注册了反向
# 钩子；该层的输入是数据，不需要梯度。
warnings.filterwarnings("ignore", message="Full backward hook is firing")
# Opacus 会通过自己的 logger 而非 warnings 报告它忽略了 drop_last。
# DPDataLoader 使用泊松抽样，因此批次大小会变化，drop_last 没有意义。
logging.getLogger("opacus").setLevel(logging.ERROR)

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
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
# DP-GAN 参数（Abadi et al. 2016）
HIDDEN_DIM = 128  # 生成器与判别器的隐藏维度
LATENT_DIM = 32  # 噪声向量维度
EPOCHS = 20  # 训练轮数
# 0 使用默认列表；大于 0 时限制代码数量
MAX_SYMBOLS = 0
SEED = 42

# 进度条会写入 stderr，papermill 会记录每次重绘。训练循环每隔几轮打印一次损失和已消耗的预算，因此关闭进度条不会丢失这些信息。
PROGRESS_BARS = False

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
# <a id="1-differential-privacy-background"></a>
#
# ## 1. 差分隐私背景
#
# 若随机算法 $\mathcal{M}$ 满足 $(\varepsilon, \delta)$-差分隐私，则对任意只相差一条记录的相邻数据集 $D$、$D'$ 以及任意输出 $S$：
#
# $$P[\mathcal{M}(D) \in S] \leq e^\varepsilon \cdot P[\mathcal{M}(D') \in S] + \delta$$
#
# - **ε（epsilon）**：隐私预算。值越低，隐私越强、效用越低；
# - **δ（delta）**：隐私失效概率，应远小于 1/n。
#
# <a id="common-ε-values"></a>
#
# ### 常见的 ε 取值
#
# | ε 范围 | 隐私强度 | 适用场景 |
# |---------|---------------|----------|
# | ε < 1 | 很强 | 医疗数据、金融 PII 等高度敏感数据 |
# | 1 ≤ ε ≤ 10 | 中等 | 多数生产环境应用 |
# | ε > 10 | 较弱 | 效用优先的场景 |
#
# <a id="why-dp-sgd-requires-per-sample-gradients"></a>
#
# ### DP-SGD 为什么需要逐样本梯度
#
# 标准梯度裁剪截断的是梯度**之和**，无法限制单个样本的贡献。DP-SGD 独立截断**每个
# 样本的梯度**，再加入与裁剪阈值成比例的噪声。

# %% [markdown]
# <a id="2-load-real-financial-data"></a>
#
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
# <a id="3-engineer-features-for-gan-training"></a>
#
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
# <a id="4-gan-architecture-opacus-compatible"></a>
#
# ## 4. 兼容 Opacus 的 GAN 架构
#
# Opacus 对模型架构有明确要求：
# - 不使用原地操作；
# - 使用 `nn.GroupNorm`，而不是 `nn.BatchNorm`，因为 BatchNorm 会破坏 DP；
# - 模型必须通过 `ModuleValidator.validate()`。


# %% [markdown]
# <a id="generator"></a>
#
# ### 生成器
#
# 生成器将随机噪声映射为合成特征向量，并将 `Tanh` 输出缩放到 [-3, 3]，与归一化后的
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
# <a id="discriminator-dp-compatible"></a>
#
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
# <a id="initialize-and-validate-models"></a>
#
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
# <a id="5-train-with-dp-sgd-using-opacus"></a>
#
# ## 5. 使用 Opacus 与 DP-SGD 训练
#
# Opacus 封装模型、优化器和数据加载器，以便：
# 1. 通过 `functorch` 计算逐样本梯度；
# 2. 将每个样本的梯度裁剪到 `max_grad_norm`；
# 3. 加入经过校准的高斯噪声；
# 4. 通过矩会计器跟踪隐私预算。
#
# WGAN 目标函数所需的 Lipschitz 约束通过裁剪判别器权重来实现，而不是使用梯度惩罚。这是出于隐私考虑，而非建模偏好：梯度惩罚会对真实样本与
# 合成样本之间的插值求导，这会把真实记录纳入 Opacus 未计入隐私开销的项中。权重裁剪只作用于参数，因此隐私会计仍然可靠。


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

    for epoch in tqdm(range(epochs), desc="Training DP-GAN", disable=not PROGRESS_BARS):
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

            # Wasserstein 风格的损失（对 GAN 而言比 BCE 更稳定）
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()  # Opacus 在内部处理梯度裁剪与噪声注入

            # 在更新后执行，以确保更新后的权重仍满足该约束。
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
# <a id="run-training"></a>
#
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
# <a id="6-generate-synthetic-data"></a>
#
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


# %% [markdown]
# <a id="choosing-the-rows-to-compare-against"></a>
#
# ### 选择用于比较的行
#
# `real_data` 中的行对应连续交易日，因此前 N 行是一段连续历史，而不是从生成器训练期间随机抽取的 N 个样本。下方比较使用 `real_eval`，
# 参数扫描使用 `sweep_eval`；两者都是从全部数据中随机抽取的。

# %%
eval_rng = np.random.default_rng(SEED)
N_GENERATE = min(len(real_data), 5000)
real_eval = real_data[eval_rng.choice(len(real_data), size=N_GENERATE, replace=False)]

SWEEP_EVAL_ROWS = min(1000, len(real_data))
sweep_eval = real_data[eval_rng.choice(len(real_data), size=SWEEP_EVAL_ROWS, replace=False)]

synthetic_data = generate_samples(generator, N_GENERATE)
print(f"Generated {len(synthetic_data)} synthetic samples with DP guarantees")

# %% [markdown]
# <a id="7-fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ## 7. 保真度：使用 PCA 与 t-SNE 做可视化比较
#
# 将真实数据与满足差分隐私的合成数据投影到二维空间，判断加入隐私噪声后生成器是否仍覆盖
# 数据流形中的相同区域。

# %%
fig = plot_fidelity_comparison(
    real_eval,
    synthetic_data,
    title="DP-GAN: real against synthetic at the spent privacy budget",
    n_samples=min(1000, N_GENERATE),
)
show_with_alt(
    fig,
    "Two scatter panels comparing real and synthetic rows. In both, the real points "
    "form a diffuse cloud while the synthetic points lie along thin, sharply defined "
    "bands: a narrow horizontal streak in the PCA projection and smooth continuous "
    "arcs in the t-SNE projection, with very little of the area the real points fill.",
)

# %% [markdown]
# **结果解读**：差分隐私通过加入经过校准的噪声保护单条训练记录。与不采用差分隐私的 GAN
# 相比，真实与合成分布的重叠通常会减少。这种权衡符合预期：隐私保证越强（ε 越低），噪声越多，保真度越低。
# 下文使用量化指标衡量该权衡。

# %% [markdown]
# <a id="8-evaluate-synthetic-data-quality"></a>
#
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

    # 差值都取绝对值，因此均值较小是因为多数特征差距都小，而不是正负抵消。对每个平均值还同时报告其最大值，以区分这两种情况。
    mean_gaps = np.abs(real.mean(axis=0) - synthetic.mean(axis=0))
    std_gaps = np.abs(real.std(axis=0) - synthetic.std(axis=0))
    results["mean_diff"] = np.mean(mean_gaps)
    results["worst_feature_mean_diff"] = np.max(mean_gaps)
    results["std_diff"] = np.mean(std_gaps)
    results["worst_feature_std_diff"] = np.max(std_gaps)

    # 检查相关结构保留程度，并处理零方差特征产生的 NaN
    corr_real = np.corrcoef(real, rowvar=False)
    corr_synth = np.corrcoef(synthetic, rowvar=False)
    corr_real = np.nan_to_num(corr_real, nan=0.0)
    corr_synth = np.nan_to_num(corr_synth, nan=0.0)
    results["corr_diff"] = np.linalg.norm(corr_real - corr_synth, "fro") / corr_real.size

    print("-" * 70)
    print(
        f"Mean absolute difference: {results['mean_diff']:.4f}"
        f"   (worst single feature: {results['worst_feature_mean_diff']:.4f})"
    )
    print(
        f"Std absolute difference: {results['std_diff']:.4f}"
        f"   (worst single feature: {results['worst_feature_std_diff']:.4f})"
    )
    print(f"Correlation distance (Frobenius): {results['corr_diff']:.4f}")

    return results


# %% [markdown]
# <a id="run-quality-evaluation"></a>
#
# ### 执行质量评估

# %%
quality = evaluate_quality(real_eval, synthetic_data)

# %% [markdown]
# <a id="9-visualize-training-and-results"></a>
#
# ## 9. 可视化训练过程与结果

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
    title="Generator loss, discriminator loss and spent budget by epoch",
    height=350,
    showlegend=False,
    template="ml4t",
)
show_plotly_with_alt(
    fig,
    "Three panels against epoch. Generator loss swings up and down across zero for the "
    "whole run without settling. Discriminator loss drops from its starting value "
    "within the first epoch and stays flat near zero after that. The spent privacy "
    "budget climbs across the whole run, steeply at first and then more gently, "
    "reaching its target at the last epoch.",
)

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
    title="Real against DP-synthetic distributions at the spent budget",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    barmode="overlay",
    template="ml4t",
)
show_plotly_with_alt(
    fig,
    "Six overlaid histogram panels, one per feature. In each, the real distribution is "
    "a tall concentrated peak and the DP-synthetic distribution is much lower and "
    "flatter; on several features it also spreads over a wider range than the real "
    "one. On volatility the synthetic mass sits away from the real peak, and on "
    "momentum the two follow each other most closely.",
)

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

fig.update_layout(
    title="Feature correlation matrices, real and DP-synthetic", height=400, template="ml4t"
)
show_plotly_with_alt(
    fig,
    "Two correlation matrices side by side on a shared red-to-blue scale from minus "
    "one to one. The real matrix is mostly pale, with weak correlations off the "
    "diagonal. The DP-synthetic matrix is saturated: nearly every off-diagonal cell is "
    "at the extreme red or extreme blue end of the scale.",
)

# %% [markdown]
# **解读**：这张图展示的是上方训练的生成器在本 Notebook 实际使用的隐私预算下得到的结果。阅读两张矩阵时应使用相同的颜色刻度。真实数据
# 矩阵大多颜色较浅，因为这些特征之间仅存在弱相关。合成数据矩阵除对角线外几乎处处颜色饱和，每一对特征都落在刻度的一端或另一端。
#
# 这并非真实结构的弱化版本，而是完全不同的结构。相关系数为正负 1，意味着每个特征几乎都是其他特征的确定性函数；生成器坍塌到低维集合、
# 而非生成分布时，就会产生这种结果。上方的保真度图从几何角度展示了同一问题：合成点沿细带和弧线分布，而没有填满真实点所在的空间。
#
# 因此，这里的失败并不是隐私噪声淹没了较弱的相关性、而强相关性得以保留。在当前预算和训练量下，生成器已经不再产生分散的样本；报告的每个
# 相关系数都是这种坍塌造成的伪影。阅读下方参数扫描时应记住这一点：两个相关矩阵之间的汇总距离可能处于狭窄范围内，但其中一个矩阵仍可能
# 是退化的。

# %% [markdown]
# <a id="10-privacy-utility-trade-off-analysis"></a>
#
# ## 10. 隐私-效用权衡分析
#
# 比较不同隐私预算对合成数据质量的影响。

# %%
# 执行权衡分析
epsilon_values = [1.0, 5.0, 10.0, 50.0]
tradeoff_results = []


def collapse_diagnostics(sample: np.ndarray, scale: np.ndarray) -> dict:
    """用两个数值区分分散样本与坍塌样本。

    生成器坍塌到低维集合后，每个特征会接近其他特征的确定性函数，这会表现为非对角相关性接近 1，以及少数几个奇异值承载全部方差。这两点
    都无法通过两个相关矩阵之间的距离看出来。

    参数：
        sample: 以特征单位表示的行，形状为 (n_rows, n_features)
        scale: 真实数据中每个特征的标准差，形状为 (n_features,)

    方差谱并非尺度无关，而且这些特征的量纲并不统一：年化波动率、日收益率与无量纲比率之间可能相差数个数量级。若直接使用原始单位，无论
    样本是否坍塌，取值范围最大的特征都会承载几乎全部方差。因此，先用同一组真实数据的标准差分别缩放两个样本；相关系数则不需要这种处理。
    """
    corr = np.corrcoef(sample, rowvar=False)
    off_diagonal = ~np.eye(corr.shape[0], dtype=bool)
    standardized = (sample - sample.mean(axis=0)) / scale
    variance = np.linalg.svd(standardized, compute_uv=False) ** 2
    share = np.cumsum(variance) / variance.sum()
    return {
        "mean_abs_offdiag_corr": float(np.abs(corr[off_diagonal]).mean()),
        "dims_for_99pct_variance": int(np.searchsorted(share, 0.99) + 1),
    }


# 真实数据中恒定不变的特征没有方差可供分配，因此将其尺度设为 1，而不是除以 0。
real_feature_scale = np.where(sweep_eval.std(axis=0) > 0, sweep_eval.std(axis=0), 1.0)


print("\n" + "=" * 60)
print("PRIVACY-UTILITY TRADE-OFF ANALYSIS")
print("=" * 60)
_real_collapse = collapse_diagnostics(sweep_eval, real_feature_scale)
print(
    f"Real data, for reference: mean |off-diagonal corr| "
    f"{_real_collapse['mean_abs_offdiag_corr']:.3f}, "
    f"dims for 99% of variance {_real_collapse['dims_for_99pct_variance']}"
)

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
    synth = generate_samples(gen, SWEEP_EVAL_ROWS)
    q = evaluate_quality(sweep_eval, synth)
    collapse = collapse_diagnostics(synth, real_feature_scale)
    tradeoff_results.append({"epsilon": eps, **q, **collapse})
    print(
        f"  mean |off-diagonal corr|: {collapse['mean_abs_offdiag_corr']:.3f}"
        f"   dims for 99% of variance: {collapse['dims_for_99pct_variance']}"
    )

# %%
results_df = pl.DataFrame(tradeoff_results)

# 将整个参数扫描放在一张表里，以便把坍塌诊断和最大的单特征差距与图中绘制的距离并列查看。
print(
    results_df.select(
        "epsilon",
        "mean_diff",
        "worst_feature_mean_diff",
        "corr_diff",
        "mean_abs_offdiag_corr",
        "dims_for_99pct_variance",
    )
)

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
    title="Mean difference and correlation distance by privacy budget",
    height=400,
    showlegend=False,
    template="ml4t",
)
show_plotly_with_alt(
    fig,
    "Two line panels against the privacy budget on a logarithmic axis. Mean difference "
    "starts high at the tightest budget, falls sharply to the next one, and then moves "
    "up and down within a much smaller range across the looser budgets, without "
    "returning near its starting height. Correlation distance moves within a narrow "
    "range and is not monotonic: it rises, drops to its lowest point, then rises again.",
)

# %% [markdown]
# **解读**：差分隐私以效用换取隐私保证：预算越紧，每步梯度加入的噪声越多，最终生成的分布也越粗糙。本次扫描显示一个显著影响，此外还有
# 大量噪声。
#
# 显著影响出现在最严格的预算下，此时平均绝对差是其他任何设置下数值的数倍。左图清楚地显示了这一点，也是最值得记住的结果。
#
# 在较宽松的预算下，同一指标集中在狭窄区间内，没有清晰排序；右图的相关性距离甚至不是单调变化：先上升，再降至最低，随后再次上升。具体
# 数值见打印的表格。每个预算只训练一次且训练时间较短，这些差异落在单次运行的波动范围内，因此扫描无法判断是否存在单调曲线；若据此画出一条
# 平滑的“epsilon 越高，质量越好”曲线，就是把噪声当成信号。要区分中等预算，需要每个设置进行多次独立运行并取平均。
#
# 还要记住相关矩阵揭示的问题：这里两项指标都只是差异的汇总值，而两个相关矩阵之间的差异无法说明其中任何一个是否反映了真实的分布离散程度。
# 因此，参数扫描还会按预算打印 `mean_abs_offdiag_corr` 和 `dims_for_99pct_variance`，并在其上方列出真实数据的数值供参考。两个样本都会
# 先转换到真实数据的特征尺度，因此维数计数反映的是样本形状，而非哪个特征的计量单位最大。将每个预算对应的两项指标与真实数据比较：若非对角
# 相关性接近 1，或者真实数据分散在许多方向上的方差集中到少数几个方向，就说明生成器发生了坍塌，而不只是噪声较大。若数值显示如此，相关性
# 距离曲线平坦只说明该指标无法区分这些设置，并不表示它们同样好。
#
# 在受监管场景中（例如共享客户交易数据），隐私预算上限往往会被设定，而不考虑效用最优值落在哪里。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. **隐私与效用的权衡确实存在，但主要体现在严格隐私预算区间**：预算越紧，加入梯度的噪声越多，合成数据也越粗糙。本次扫描中，最严格预算
#    下的代价显著且明确；较宽松的预算则落在一个没有清晰排序的狭窄区间内。每个预算只运行一次短训练，无法判断是否存在单调曲线。因此，稳妥
#    的结论是：非常严格的预算代价较高，而本次结果无法区分中等预算；要区分它们，需要每个设置运行多次并取平均。
#
# 2. **通过 Opacus 计算逐样本梯度至关重要**：标准 PyTorch 裁剪的是**批次梯度**，无法限制任何单个样本的贡献。Opacus 使用 `functorch` 计算
#    逐样本梯度，再分别裁剪到 `max_grad_norm`，然后加入经过校准的噪声。这类手工实现极易出错，而 Opacus 能让实现从结构上符合要求。
#
# 3. **epsilon 衡量累计信息泄露**：每次训练更新都会消耗一部分隐私预算。隐私会计器（Renyi DP）会精确跟踪这一过程。预算耗尽后，若不削弱
#    隐私保证，就无法继续训练。因此，`make_private_with_epsilon` 会校准噪声，使预算在各训练轮次间均匀分配。
#
# 4. **架构约束很重要**：BatchNorm 会跨批次计算统计量，泄露其他样本的信息，因此违反 DP。GroupNorm 和 LayerNorm 是满足 DP 要求的替代方案。
#    训练前可使用 `ModuleValidator` 检查兼容性。
#
# **书籍**：第 5.8 节将本 Notebook 放在完整的 Fidelity-Utility-Privacy 框架中，说明 DP-GAN 与前面 Notebook 中非私有生成器之间的关系。
#
# **书籍**：第 5 章第 5.7 节在更广泛的 FUP 框架下讨论差分隐私，包括成员推断攻击和最近邻隐私指标；这些指标可以补充形式化的 epsilon 保证。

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
