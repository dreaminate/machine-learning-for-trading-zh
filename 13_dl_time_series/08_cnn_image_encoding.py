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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="turning-a-window-into-a-picture-gaf-and-mtf-encodings"></a>
#
# # 将时间窗口转为图像：GAF 与 MTF 编码
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本节此前的所有架构都将窗口保留为序列，并探讨如何关联其中的位置——注意力、扩张卷积、混合或循环状态。本 notebook 采用另一条路线：将每个窗口转换为双通道图像，再交给普通图像 CNN，使整套为图像设计的处理机制可以直接使用。
#
# 关键在于编码方式。**格拉米角场**（GAF）先将窗口缩放到 $[-1, 1]$，把每个数值视为一个角度，再用两个角度的函数填充单元格 $(i, j)$。因此，图像就是所有位置对的表格；在该图像上进行卷积，读取的是位置对之间的关系，而非数值之间的关系。**马尔可夫转移场**（MTF）则将窗口按分位数分箱，并以序列在位置 $i$ 和 $j$ 所属分箱之间转移的频率填充单元格 $(i, j)$。
#
# 变换丢弃了什么，与它构造了什么同样重要；下方两种编码都会丢弃相同信息：它们在每个窗口内部归一化，因此 CNN 看到数据之前，收益率的水平和范围已经被移除。形状相同但波动率不同的两个窗口会变成同一幅图像。
#
# **学习目标**：
# - 根据定义构造两种编码，并说明结果矩阵中每个单元格的含义。
# - 说明窗口内归一化丢弃了什么信息，以及这为何会影响以收益率为尺度的标签。
# - 理解重采样步骤：一个 `LOOKBACK` 天窗口会变成 `IMAGE_SIZE` × `IMAGE_SIZE` 图像；将像素视为数据之前，先检查这是插值放大还是下采样汇总。
# - 将 CNN 与基于相同展平像素的惩罚线性映射进行比较，使比较隔离出 CNN 的影响，而非编码方式的影响。
#
# **书中对应内容**：第 13 章第 13.6 节（替代架构与基础模型）。
#
# **预备条件**：ETF 特征（`case_studies/etfs/`）。

# %%
"""用于时间序列图像编码的 CNN：将时间序列转换为 GAF/MTF 图像，以回归预测远期收益率。"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 20
IMAGE_SIZE = 32
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-4
DROPOUT = 0.5
MAX_TRAIN_SAMPLES = 40_000
MAX_VAL_SAMPLES = 10_000
MAX_TEST_SAMPLES = 10_000
INFER_BATCH_SIZE = 1_024
LABEL_HORIZON = 21

# %%

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 数据加载
#
# 使用案例研究流程中的 ETF 五日收益率。两个模型接收完全相同的单特征窗口。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = ["ret_5d"]
TARGET_COL = mds.label_col

missing_features = sorted(set(FEATURE_COLS) - set(mds.feature_names))
if missing_features:
    raise ValueError(f"Missing required ETF return features: {missing_features}")

print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"Target: {TARGET_COL}")

# %% [markdown]
# <a id="sequence-creation-and-temporal-split"></a>
#
# ## 序列构造与时间切分

# %%
df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
print(f"Rows after dropping nulls: {len(df):,}")
per_date = df.group_by(mds.date_col).len().sort(mds.date_col)
print(
    f"{df[mds.date_col].min()} to {df[mds.date_col].max()}, "
    f"{df[mds.entity_cols[0]].n_unique()} funds; funds per date "
    f"{per_date['len'].min()} to {per_date['len'].max()}, median {per_date['len'].median():.0f}"
)
print(
    f"Label {TARGET_COL}: mean {df[TARGET_COL].mean():+.5f}, "
    f"standard deviation {df[TARGET_COL].std():.5f}"
)

X, y, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
print(f"Sequences: {X.shape[0]:,}, shape: {X.shape}")

sequence_order = np.lexsort((symbols.astype(str), timestamps))
X = np.nan_to_num(X[sequence_order], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
y = np.nan_to_num(y[sequence_order], nan=0.0).astype(np.float32)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]

# %% [markdown]
# <a id="splitting-by-date-with-a-gap-for-the-label-horizon"></a>
#
# ### 按日期划分，并为标签期限留出间隔
#
# 数据按日期划分，边界位于交易日的固定比例位置；每个样本根据其携带的日期归类。标签是未来 `LABEL_HORIZON` 天收益率，因此日期距离边界不到该期限的样本，其结果会在边界另一侧才确定；这类样本会被丢弃。输入窗口仍可以回溯到边界之前，这样做是正确的——在决策时，模型可以使用所有过去观测值。

# %%
unique_dates = np.sort(np.unique(timestamps))
train_boundary_idx = int(len(unique_dates) * 0.6)
val_boundary_idx = int(len(unique_dates) * 0.8)
train_end_date = unique_dates[train_boundary_idx]
val_end_date = unique_dates[val_boundary_idx]
train_label_cutoff = unique_dates[train_boundary_idx - LABEL_HORIZON]
val_label_cutoff = unique_dates[val_boundary_idx - LABEL_HORIZON]

train_mask = timestamps < train_label_cutoff
val_mask = (timestamps >= train_end_date) & (timestamps < val_label_cutoff)
test_mask = timestamps >= val_end_date

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
test_dates, test_symbols = timestamps[test_mask], symbols[test_mask]

print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary before complete-date subsampling: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="pedagogical-subsampling"></a>
#
# ### 教学用途的子采样
#
# GAF/MTF 编码循环会为每个样本生成一个 (image_size × image_size × 2) 张量，因此对完整 ETF 面板进行编码需要较长时间。为使运行时间可控，每个数据分区最多保留数万条序列。关键是按**完整日期**而非行数采样：序列数组可能从某个日期的中间开始或结束，直接按行切片会留下不完整的横截面。改为保留最近的完整日期，就能得到完整、稳定且可跨运行复现的横截面。


# %%
def _trim_by_complete_dates(X_arr, y_arr, ts_arr, sym_arr, max_samples):
    """保留最近的完整日期，使总行数不超过 `max_samples`。"""
    if len(X_arr) <= max_samples:
        return X_arr, y_arr, ts_arr, sym_arr
    unique_ts = np.sort(np.unique(ts_arr))[::-1]
    cumulative = 0
    keep_dates: list = []
    for ts in unique_ts:
        n = int((ts_arr == ts).sum())
        if cumulative + n > max_samples and keep_dates:
            break
        cumulative += n
        keep_dates.append(ts)
    keep_mask = np.isin(ts_arr, np.array(keep_dates))
    return X_arr[keep_mask], y_arr[keep_mask], ts_arr[keep_mask], sym_arr[keep_mask]


X_train, y_train, _train_ts, _train_sym = _trim_by_complete_dates(
    X_train, y_train, timestamps[train_mask], symbols[train_mask], MAX_TRAIN_SAMPLES
)
X_val, y_val, _val_ts, _val_sym = _trim_by_complete_dates(
    X_val, y_val, timestamps[val_mask], symbols[val_mask], MAX_VAL_SAMPLES
)
X_test, y_test, test_dates, test_symbols = _trim_by_complete_dates(
    X_test, y_test, test_dates, test_symbols, MAX_TEST_SAMPLES
)

print(f"Capped split: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 横截面 IC 辅助函数
#
# 按日期计算平均横截面 Spearman IC。本节各处使用相同指标，因此图像 CNN 与序列模型的评分方式一致。
#
# 若模型在某个日期对所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无法计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 与 null 视为不同值，因此仅调用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者，并在均值旁打印实际纳入计算的日期数。这一点在此处尤为重要，因为上方的子采样使得可用于平均的日期远少于基于完整面板评分的 notebook。


# %%
def cross_sectional_ic_mean(y_true, y_pred, dates, syms):
    """计算有定义日期上的平均横截面 Spearman IC。

    返回均值以及有定义日期数/总日期数。由于 polars 的 `drop_nulls` 会保留 NaN，这里同时过滤 null 和 NaN。
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": syms, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    mean_ic = float(defined["ic"].mean()) if defined.height else float("nan")
    return {"ic": mean_ic, "n_defined": defined.height, "n_total": ic_per_date.height}


# %% [markdown]
# <a id="gramian-angular-summation-field-gasf"></a>
#
# ## 格拉米角求和场（GASF）
#
# GASF 将时间序列编码为三角函数求和矩阵。给定归一化序列 $\tilde{x}_i \in [-1, 1]$，先计算角度 $\phi_i = \arccos(\tilde{x}_i)$，再构造：
#
# $$\text{GASF}_{i,j} = \cos(\phi_i + \phi_j)$$
#
# 该表示保留了时间顺序。对角线的值为 $\cos(2\phi_i) = 2\tilde{x}_i^2 - 1$，即归一化值的确定性函数，而非数值本身；非对角线元素则捕捉时间步 $i$ 与 $j$ 之间成对的角度关系。


# %%
def gramian_angular_field(series: np.ndarray, image_size: int) -> np.ndarray:
    """计算格拉米角求和场（GASF）。

    参数：
        series：形状为 (T,) 的一维数组，表示一个窗口的原始特征值。
        image_size：输出图像的维度（image_size × image_size）。

    返回：
        形状为 (image_size, image_size)、数值范围为 [-1, 1] 的 GASF 矩阵。
    """
# 通过线性插值重采样到 image_size
    target_positions = np.linspace(0, len(series) - 1, image_size)
    source_positions = np.arange(len(series))
    resampled = np.interp(target_positions, source_positions, series)

# 通过 min-max 缩放到 [-1, 1]
    s_min, s_max = resampled.min(), resampled.max()
    if s_max - s_min < 1e-8:
        return np.zeros((image_size, image_size), dtype=np.float32)
    scaled = 2.0 * (resampled - s_min) / (s_max - s_min) - 1.0
    scaled = np.clip(scaled, -1.0, 1.0)

# 计算角度表示
    phi = np.arccos(scaled)

# GASF：cos(phi_i + phi_j)
    gasf = np.cos(phi[:, None] + phi[None, :])
    return gasf.astype(np.float32)


# %% [markdown]
# <a id="markov-transition-field-mtf"></a>
#
# ## 马尔可夫转移场（MTF）
#
# MTF 将时间序列离散为 $Q$ 个分位数分箱，并构建转移矩阵 $W$，其中 $W_{q_i, q_j}$ 表示从分箱 $q_i$ 转移到分箱 $q_j$ 的概率。完整的 MTF 矩阵为：
#
# $$\text{MTF}_{i,j} = W_{q_i, q_j}$$
#
# 其中 $q_i$ 是第 $i$ 个时间步所属的分位数分箱。该矩阵捕捉序列的动态转移结构。


# %%
def markov_transition_field(series: np.ndarray, image_size: int, n_bins: int = 8) -> np.ndarray:
    """计算马尔可夫转移场（MTF）。

    参数：
        series：形状为 (T,) 的一维数组，表示一个窗口的原始特征值。
        image_size：输出图像的维度（image_size × image_size）。
        n_bins：离散化所用的分位数分箱数。

    返回：
        形状为 (image_size, image_size)、数值范围为 [0, 1] 的 MTF 矩阵。
    """
    # 通过线性插值重采样到 image_size
    target_positions = np.linspace(0, len(series) - 1, image_size)
    source_positions = np.arange(len(series))
    resampled = np.interp(target_positions, source_positions, series)

# 离散为分位数分箱
    bin_edges = np.percentile(resampled, np.linspace(0, 100, n_bins + 1))
    bin_edges[-1] += 1e-8  # 确保包含最大值
    bin_ids = np.digitize(resampled, bin_edges[1:-1])

# 构造转移矩阵（n_bins × n_bins）
    transition = np.zeros((n_bins, n_bins), dtype=np.float32)
    for t in range(len(bin_ids) - 1):
        transition[bin_ids[t], bin_ids[t + 1]] += 1

# 对各行归一化以获得概率
    row_sums = transition.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition /= row_sums

# 构造 MTF：元素 (i, j) 表示从时间 i 所属分箱到时间 j 所属分箱的转移概率
# 使用高级索引进行向量化（结果等同于嵌套循环，但速度约快 100 倍）
    mtf = transition[np.ix_(bin_ids, bin_ids)]

    return mtf.astype(np.float32)


# %% [markdown]
# <a id="create-multi-channel-image-dataset"></a>
#
# ## 构建多通道图像数据集
#
# 对每个单特征序列，将历史收益率编码为 GASF 和 MTF，再将二者叠加为双通道图像。这样，CNN 就能同时使用互补视角：角度结构（GASF）和转移动态（MTF）。
#
# > **简化处理**：本示例只编码五日收益率历史。生产系统会编码所有特征，并为每个特征叠加 GASF 和 MTF，生成 $(2 \times F)$ 通道图像。此处只使用一个
# > 特征，以控制编码时间并聚焦于方法本身。


# %%
def create_image_dataset(X_sequences: np.ndarray, image_size: int) -> np.ndarray:
    """将特征序列转换为叠加 GAF 与 MTF 的图像张量。

    对每个样本取收益率特征，分别计算 GASF 和 MTF 编码，并返回形状为 (N, 2, H, W) 的张量。

    参数：
        X_sequences：形状为 (N, lookback, n_features) 的数组。
        image_size：目标图像维度（H = W = image_size）。

    返回：
        形状为 (N, 2, image_size, image_size) 的图像张量。
    """
    n_samples = X_sequences.shape[0]
    images = np.zeros((n_samples, 2, image_size, image_size), dtype=np.float32)

    for i in range(n_samples):
        series = X_sequences[i, :, 0]
        images[i, 0] = gramian_angular_field(series, image_size)
        images[i, 1] = markov_transition_field(series, image_size)

        if (i + 1) % 10000 == 0 or i == n_samples - 1:
            print(f"  Encoded {i + 1:,}/{n_samples:,} samples")

    return images


# %% [markdown]
# <a id="encode-training-validation-and-test-sets"></a>
#
# ## 编码训练集、验证集和测试集

# %%
print("Encoding training images...")
X_train_img = create_image_dataset(X_train, IMAGE_SIZE)
print(f"Train images: {X_train_img.shape}")

print("Encoding validation images...")
X_val_img = create_image_dataset(X_val, IMAGE_SIZE)
print(f"Val images: {X_val_img.shape}")

print("Encoding test images...")
X_test_img = create_image_dataset(X_test, IMAGE_SIZE)
print(f"Test images: {X_test_img.shape}")

# %% [markdown]
# <a id="visualize-sample-encodings"></a>
#
# ## 可视化编码样本
#
# 检查若干训练样本的 GASF 和 MTF 通道，确认编码会生成视觉上不同的模式。

# %%
fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)

for row in range(3):
    idx = row * 1000  # 让样本分散覆盖整个数据集
    if idx >= len(X_train_img):
        idx = row

    # 原始特征序列
    axes[row, 0].plot(X_train[idx, :, 0], linewidth=0.8)
    axes[row, 0].set_title(f"Sample {idx}: Raw Series" if row == 0 else f"Sample {idx}")
    axes[row, 0].set_xlabel("Timestep")

    # GASF 通道
    im1 = axes[row, 1].imshow(X_train_img[idx, 0], cmap="RdBu_r", aspect="auto")
    axes[row, 1].set_title("GASF" if row == 0 else "")
    plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)

    # MTF 通道
    im2 = axes[row, 2].imshow(X_train_img[idx, 1], cmap="YlOrRd", aspect="auto")
    axes[row, 2].set_title("MTF" if row == 0 else "")
    plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)

fig.suptitle("Three training windows, each as a series, a GASF and an MTF")
show_with_alt(
    fig,
    "A three-by-three grid, one row per training window. The left panel of each row "
    "plots the window as a line against timestep; the middle shows its GASF matrix on "
    "a blue-to-red diverging scale from minus one to one; the right shows its MTF "
    "matrix on a yellow-to-red scale from zero. Both matrices are square with one row "
    "and column per resampled position, and each carries its own colour bar.",
)

# %% [markdown]
# <a id="cnn-architecture"></a>
#
# ## CNN 架构
#
# 三个卷积块（Conv2d $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool）后接自适应平均池化和线性回归头。该架构有意保持简单，以便将图像编码的作用与模型复杂度区分开来。


# %%
class CNNBlock(nn.Module):
    """CNN 基本模块：Conv2d → BatchNorm → ReLU → MaxPool。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


# %% [markdown]
# <a id="full-image-cnn"></a>
#
# ### 完整图像 CNN
#
# 三个 CNN 块各自以 $2\times$ 的倍率对空间维度下采样，随后通过自适应平均池化生成固定大小的向量，不受输入图像尺寸影响。最终线性层之前的 dropout 用于正则化。


# %%
class ImageCNN(nn.Module):
    """对经过 GAF+MTF 编码的时间序列图像进行回归的 CNN。

    架构：
        输入 (N, 2, H, W)
        -> CNNBlock(2, 32)   -> (N, 32, H/2, W/2)
        -> CNNBlock(32, 64)  -> (N, 64, H/4, W/4)
        -> CNNBlock(64, 128) -> (N, 128, H/8, W/8)
        -> AdaptiveAvgPool2d(1, 1) -> (N, 128)
        -> Dropout -> Linear -> (N, 1)
    """

    def __init__(self, n_channels: int = 2, dropout: float = 0.5):
        super().__init__()
        self.block1 = CNNBlock(n_channels, 32)
        self.block2 = CNNBlock(32, 64)
        self.block3 = CNNBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # 展平为 (N, 128)
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)  # (N,)


# %% [markdown]
# <a id="train-the-image-cnn"></a>
#
# ## 训练图像 CNN

# %%
set_global_seeds(SEED)
model = ImageCNN(n_channels=2, dropout=DROPOUT).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"ImageCNN parameters: {n_params:,}")
print(
    f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}, channels: 2 (GASF + MTF), "
    f"from a {LOOKBACK}-day window: {'interpolated up' if IMAGE_SIZE > LOOKBACK else 'summarised down'}"
)

history = train_model(model, X_train_img, y_train, X_val_img, y_val, EPOCHS, LR, BATCH_SIZE, DEVICE)

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# 两条曲线可以区分学习和记忆：仅看训练曲线无法区分二者，因为它们看起来都像取得了进展。如果训练曲线持续下降而验证曲线保持平坦或开始上升，就说明 CNN 正在拟合这些图像中的某些内容，但这些内容无法推广到后续日期区间。

# %%
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
epochs_axis = range(1, len(history["train_loss"]) + 1)
ax.plot(epochs_axis, history["train_loss"], marker="o", color=COLORS["blue"], label="Train")
ax.plot(epochs_axis, history["val_loss"], marker="o", color=COLORS["amber"], label="Validation")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE loss")
ax.legend()
add_message_title(
    ax,
    "Training and validation error per epoch",
    subtitle="GASF and MTF channels, forward 21-day return target",
)
show_with_alt(
    fig,
    "A line chart of mean squared error against epoch, with one line for the training "
    "set and one for the validation set, marked at each epoch.",
)

# %% [markdown]
# <a id="evaluate-on-test-set"></a>
#
# ## 在测试集上评估

# %%
model.eval()
with torch.no_grad():
    preds = []
    for i in range(0, len(X_test_img), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test_img[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        preds.append(model(X_test_t).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)

test_mse = np.mean((y_pred - y_test) ** 2)
cnn_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = cnn_ic["ic"]

print("\nImage CNN Test Results:")
print(f"  MSE: {test_mse:.6f}")
print(f"  Spearman IC: {test_ic:.4f}", end="")
print(f"  (defined on {cnn_ic['n_defined']} of {cnn_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge--pca-baseline"></a>
#
# ## Ridge + PCA 基线
#
# 将双通道图像展平为向量，通过 PCA 降维（100 个主成分），再拟合 Ridge 回归。这样可以检验 CNN 是否从相同像素表示中学到了线性模型无法提取的空间结构。

# %%
X_train_flat = X_train_img.reshape(len(X_train_img), -1)
X_test_flat = X_test_img.reshape(len(X_test_img), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

n_components = min(100, X_train_scaled.shape[1], X_train_scaled.shape[0])
pca = PCA(n_components=n_components, random_state=SEED)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_pca, y_train)
y_ridge_pred = ridge.predict(X_test_pca)

ridge_mse = np.mean((y_ridge_pred - y_test) ** 2)
ridge_ic_result = cross_sectional_ic_mean(y_test, y_ridge_pred, test_dates, test_symbols)
ridge_ic = ridge_ic_result["ic"]
zero_mse = float(np.mean(y_test**2))

print(f"\nRidge + PCA ({n_components} components) Baseline:")
print(f"  MSE: {ridge_mse:.6f}")
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
print(f"  (defined on {ridge_ic_result['n_defined']} of {ridge_ic_result['n_total']} test dates)")

# %% [markdown]
# <a id="the-image-cnn-against-the-linear-baseline"></a>
#
# ## 图像 CNN 与线性基线的比较
#
# 两个面板回答两个问题。左侧检验模型在各日期对基金排序是否有用；右侧检验模型预测的收益率数值是否比预测为零更接近实际值。模型可能在一项上表现更好、另一项上更差，因此两者都要报告：依据预测采取行动时看重的是排序，而拟合时最小化的是平方误差。
#
# 基线从*相同像素*出发，将其降为 `n_components` 个主成分，再线性映射到标签。两侧固定同一种编码，才使比较具有可比性，但这并未隔离出卷积的作用：两个流程还在输入数量、映射是否线性，以及拟合和惩罚方式上有所不同。应将柱形解读为基于同一编码的两个流程之间的比较，而非卷积贡献的测量。
#
# 两个柱形都无法说明编码本身是否值得采用。要回答这一问题，需要在原始窗口上拟合模型；本节前面的 notebook 提供了这种比较。

# %%
model_names = ["Image CNN", "Ridge + PCA"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"Image CNN": COLORS["blue"], "Ridge + PCA": COLORS["slate"]}

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Mean cross-sectional Spearman IC", "MSE relative to zero-return forecast"),
)
for model_name, ic_value, mse_ratio in zip(model_names, ic_values, mse_ratios, strict=True):
    fig.add_trace(
        go.Bar(
            x=[model_name],
            y=[ic_value],
            name=model_name,
            marker_color=bar_palette[model_name],
            text=[f"{ic_value:.3f}"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[model_name],
            y=[mse_ratio],
            name=model_name,
            marker_color=bar_palette[model_name],
            text=[f"{mse_ratio:.2f}x"],
            # 虚线参考值为 1。
            # 将标签放在柱内，避免接近 1 的柱子外侧标签被虚线穿过。
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color=COLORS["bg_light"]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
fig.update_layout(
    title="The image CNN and ridge on the same pixels, ranked and levelled",
    height=480,
)
fig.update_yaxes(title_text="Spearman IC", row=1, col=1)
fig.update_yaxes(title_text="MSE / zero-return MSE", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two bar panels, one bar per model. The left panel gives each model's mean "
    "cross-sectional Spearman IC against a line at zero; the right gives its test MSE "
    "as a multiple of the zero forecast's, against a dotted line at one.",
)

# %% [markdown]
# <a id="what-this-setup-can-and-cannot-be-asked"></a>
#
# ## 这套设置能够和不能够回答什么
#
# 此处的输入只有一个特征——`FEATURE_COLS` 仅包含一列——而本节其他架构都读取八个特征。这不是以后要修正的遗漏，而是为了让编码保持易读：单条序列的 GASF 是一幅可以查看的图，八条序列的 GASF 则会堆叠成难以辨读的内容。这也意味着上方的柱形比较基于有意简化的表示。
#
# 样本上限设置与 `07_mamba_ssm` 相同，因此两个得分都只对打印出的日期数取平均，而非覆盖整个测试区间。由于这里只用单一特征且日期数量受限，本 notebook 旨在演示编码；若要评价 GAF 和 MTF 作为表示方式的价值，还需编码所有特征，并与原生序列模型进行比较。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **两种编码都会在窗口内部归一化，因此数值尺度会丢失。** GASF 先通过 min-max 缩放将数值映射到 $[-1, 1]$，再计算角度；MTF 则根据窗口本身计算分位数分箱。形状相同、波动率不同的两个窗口会产生同一幅图像，而标签是收益率，其尺度恰好被移除了。因此，任何横截面排序都必须来自形状。
# 2. **每个单元格表示一对位置，而非单个位置。** GASF 单元格保存位置 $i$ 和 $j$ 处角度的函数；MTF 单元格则保存序列在这两个位置所属分箱之间转移的频率。因此，图像卷积读取的是位置*对*的邻域，与一维卷积读取的时间步邻域不同。
# 3. **重采样可能增加并非真实数据的像素。** 编码前会将窗口插值到 `IMAGE_SIZE` 网格上；当 `IMAGE_SIZE` 大于 `LOOKBACK` 时，多出的行和列是插值结果，图像尺寸大于其中的信息量。将图像尺寸视为容量参数之前，应先比较这两个常数。
# 4. **编码是在训练前逐样本完成的工作。** 图像通过遍历窗口逐一构建，并全部物化，因此会产生预处理和内存成本；直接将原始序列输入循环模型或注意力模型则没有这项成本。
# 5. **同一编码、两个流程——比较仅限于此。** 两个模型都从相同图像开始，因此具有可比性；但差异不只在于卷积：Ridge 使用 `n_components` 个主成分而非所有像素，拟合线性映射，惩罚和求解方式也不同。将差距归因于其中任一单独差异，都会超出实验所支持的结论。编码本身是否值得采用是另一个问题，需要在原始窗口上拟合模型来回答。
#
# **已知局限。** 此处只有一个特征、一次按时间顺序的切分、一个标签预测期限和一个随机种子；样本量还受到编码成本的限制。确定性 PyTorch 算法、固定 cuBLAS 工作区和显式设置的 PCA 随机状态，使相同软件和 GPU 上的重复执行可复现；更换环境后最终小数位会有所不同。
#
# **下一步**：`09_foundation_models` 将完全停止在此面板上训练，并考察在其他序列上预训练的模型能为该任务带来什么。
