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
# <a id="tsmixer-mixing-one-axis-at-a-time"></a>
#
# # TSMixer：一次混合一个轴
#
# **Docker 镜像**：`ml4t-gpu`
#
# `04_transformers` 通过注意力机制让窗口中的一个位置依赖另一个位置，`05_tcn` 则通过扩张卷积实现同样的效果。二者都是建立位置间关系的方式。全连接层本来就会让每个输入与其他输入建立联系，因此 TSMixer（Chen 等，2023）提出的问题不是要不要使用全连接层，而是沿哪个轴应用它。
#
# 它的答案是交替混合两个轴，且不在同一层同时混合两个轴。**时间混合**层跨 `LOOKBACK` 天应用一个共享线性映射，对所有特征使用相同映射；**特征混合**层则在每一天单独跨特征应用一个小型 MLP。将两者堆叠后，表示就能同时依赖两个轴，时间混合需要 $T^2$ 个权重，特征混合需要 $2FH$ 个权重；而对展平窗口应用一个稠密层则需要 $(TF)^2$ 个权重。模型会在下方打印参数量，因此可以核验计算过程。
#
# **学习目标**：
# - 理解张量各轴的含义，并说明 `Linear` 层之前的维度置换如何改变参与组合的数值。
# - 构建两种混合层，并说明各自能够和不能够表示什么：所有特征共用同一个时间混合映射，所有日期共用同一个特征混合 MLP。
# - 说明在没有循环结构和卷积结构稳定训练的堆栈中，残差连接和前置归一化发挥什么作用。
# - 将结果与基于相同展平窗口的惩罚线性映射进行比较，以此判断混合结构是否带来了收益。
#
# **书中对应内容**：第 13 章第 13.6 节（替代架构与基础模型）。
#
# **预备条件**：ETF 特征（`case_studies/etfs/`）。

# %%
"""构建通过交替进行时间混合和特征混合来预测收益率的 TSMixer。"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
D_MODEL = 32
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 30
BATCH_SIZE = 128
LR = 1e-3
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
# 使用 ETF 案例研究流程中固定的八种动量预测期限。

# %%
mds = load_dl_dataset("etfs")

FEATURE_COLS = [
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "ret_42d",
    "ret_63d",
    "ret_126d",
    "ret_189d",
    "ret_252d",
]
TARGET_COL = mds.label_col

missing_features = sorted(set(FEATURE_COLS) - set(mds.feature_names))
if missing_features:
    raise ValueError(f"Missing required ETF momentum features: {missing_features}")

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
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 横截面 IC 辅助函数
#
# 按日期计算平均横截面 Spearman IC。这里采用的指标与 `01_core_architectures`、`04_transformers` 和 `05_tcn` 相同，因此本章各架构的比较都以逐日排名相关性为基础。
#
# 若模型在某个日期对所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无法计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 与 null 视为不同值，因此仅调用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者，并在均值旁打印实际纳入计算的日期数，使经常产生并列排名的模型能够显现，而非只在幸存日期上取平均值。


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
# <a id="tsmixer-architecture"></a>
#
# ## TSMixer 架构
#
# TSMixer 在两种 MLP 块之间交替：
#
# 1. **时间混合**：转置为 `(batch, features, time)`，并对每个特征通道应用相同的时间投影。
# 2. **特征混合**：沿特征轴应用 MLP，使每个时间步都能学习跨变量交互。
#
# 两者都使用前置归一化和残差连接。概念上，这与适用于时间序列的视觉架构 MLP-Mixer 相似。下方模块遵循作者提供的基础 TSMixer 实现：先进行一次时间投影，再应用两层特征 MLP。
#
# 两种混合操作可表示为：
#
# $$\mathbf{X}' = \mathbf{X} + \sigma\bigl(W_t \cdot \operatorname{Norm}(\mathbf{X})^\top\bigr)^\top$$
#
# 这是时间混合的公式；特征混合使用类似公式，但不进行转置。


# %%
class TimeMixingMLP(nn.Module):
    """沿时间维度混合信息。

    将输入转置为 (batch, features, time)，应用共享的时间投影，然后再转置回原布局。
    """

    def __init__(self, seq_len: int, n_features: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm((seq_len, n_features))
        self.temporal = nn.Linear(seq_len, seq_len)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)
        x = self.relu(self.temporal(x))
        x = x.permute(0, 2, 1)  # (batch, seq_len, features)
        return self.dropout(x) + residual


# %% [markdown]
# <a id="feature-mixing-mlp"></a>
#
# ### 特征混合 MLP
#
# 在每个时间步直接沿特征维度操作，无需转置即可学习跨变量交互。


# %%
class FeatureMixingMLP(nn.Module):
    """沿特征维度混合信息。

    在每个时间步沿特征轴应用 MLP，以学习跨变量交互。
    """

    def __init__(self, seq_len: int, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm((seq_len, n_features))
        self.fc1 = nn.Linear(n_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.fc2(x))
        return x + residual


# %% [markdown]
# <a id="mixer-block"></a>
#
# ### 混合器模块
#
# 将一个时间混合步骤与一个特征混合步骤配对，构成 TSMixer 的基本模块。


# %%
class MixerBlock(nn.Module):
    """TSMixer 的一个模块：先进行时间混合，再进行特征混合。"""

    def __init__(self, seq_len: int, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.time_mix = TimeMixingMLP(seq_len, n_features, dropout)
        self.feature_mix = FeatureMixingMLP(seq_len, n_features, hidden_dim, dropout)

    def forward(self, x):
        x = self.time_mix(x)
        x = self.feature_mix(x)
        return x


# %% [markdown]
# <a id="tsmixer-regressor"></a>
#
# ### TSMixer 回归器
#
# 堆叠多个混合器模块，并按照论文中的时间预测投影生成长度为 1 的输出。随后由一个小型特征适配器将各特征的预测映射为单个横截面收益标签。


# %%
class TSMixerRegressor(nn.Module):
    """由 TSMixer 模块、单步时间预测头和标量特征适配器组成的回归器。"""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        n_blocks: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *[MixerBlock(seq_len, n_features, hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.temporal_head = nn.Linear(seq_len, 1)
        self.feature_head = nn.Linear(n_features, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        x = self.blocks(x)
        x = self.temporal_head(x.permute(0, 2, 1)).squeeze(-1)
        return self.feature_head(x).squeeze(-1)


# %%
set_global_seeds(SEED)
model = TSMixerRegressor(
    seq_len=LOOKBACK,
    n_features=len(FEATURE_COLS),
    n_blocks=N_LAYERS,
    hidden_dim=D_MODEL,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"TSMixer parameters: {n_params:,}")
print(f"Architecture: {N_LAYERS} mixer blocks, hidden_dim={D_MODEL}")
print(f"Input: ({LOOKBACK} timesteps, {len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="train-tsmixer"></a>
#
# ## 训练 TSMixer

# %%
print("Training TSMixer...")
history = train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    EPOCHS,
    LR,
    BATCH_SIZE,
    DEVICE,
    weight_decay=0.01,
)

# %%
epochs_axis = list(range(1, len(history["train_loss"]) + 1))
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=epochs_axis,
        y=history["train_loss"],
        mode="lines+markers",
        name="Train",
        line_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Scatter(
        x=epochs_axis,
        y=history["val_loss"],
        mode="lines+markers",
        name="Validation",
        line_color=COLORS["amber"],
    )
)
fig.update_layout(
    title="Training and validation error per epoch",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error",
    height=470,
)
show_plotly_with_alt(
    fig,
    "A line chart of mean squared error against epoch, with one line for the training "
    "set and one for the validation set. Training stops when the validation line has "
    "gone the required number of epochs without a new minimum.",
)

# %% [markdown]
# <a id="evaluate-on-test-set"></a>
#
# ## 在测试集上评估

# %%
model.eval()
with torch.no_grad():
    X_test_t = torch.FloatTensor(X_test).to(DEVICE)
    y_pred = model(X_test_t).cpu().numpy()

test_mse = np.mean((y_pred - y_test) ** 2)
mixer_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = mixer_ic["ic"]

print("\nTSMixer Test Results:")
print(f"  MSE: {test_mse:.6f}")
print(f"  Spearman IC: {test_ic:.4f}", end="")
print(f"  (defined on {mixer_ic['n_defined']} of {mixer_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与 Ridge 基线比较
#
# 将三维输入展平为二维并拟合 Ridge 回归，可提供一个简单线性基线，用来衡量 TSMixer 学到的混合结构是否有价值。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_ridge_pred = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_ridge_pred - y_test) ** 2)
ridge_ic_result = cross_sectional_ic_mean(y_test, y_ridge_pred, test_dates, test_symbols)
ridge_ic = ridge_ic_result["ic"]
zero_mse = float(np.mean(y_test**2))

print("\nRidge Baseline Results:")
print(f"  MSE: {ridge_mse:.6f}")
print(f"  Spearman IC: {ridge_ic:.4f}", end="")
print(f"  (defined on {ridge_ic_result['n_defined']} of {ridge_ic_result['n_total']} test dates)")

# %% [markdown]
# <a id="the-mixer-against-the-linear-baseline"></a>
#
# ## 混合器与线性基线的比较
#
# 两个面板回答两个问题。左侧检验模型在各日期对基金排序是否有用；右侧检验模型预测的收益率数值是否比预测为零更接近实际值。模型可能在一项上表现更好、另一项上更差，因此两者都要报告：依据预测采取行动时看重的是排序，而拟合时最小化的是平方误差。
#
# Ridge 回归才是能够判断模型是否带来收益的比较对象。它接收相同窗口，将其展平为一个向量，并直接拟合到标签的惩罚线性映射：共 $TF$ 个系数，没有隐藏表示，也不区分时间轴和特征轴。交替混合结构的价值，必须体现在与 Ridge 的差异上。

# %%
model_names = ["TSMixer", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"TSMixer": COLORS["blue"], "Ridge": COLORS["slate"]}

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
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
fig.update_layout(
    title="TSMixer and ridge on the same test split, ranked and levelled",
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
# 左侧面板衡量横截面排序，右侧面板检验任一拟合模型的平方误差是否优于零预测。这是两个不同的问题。经过 purge 的单次切分只能演示该架构，不能据此建立稳定的模型排名。第 13.9 节提供跨数据集的 walk-forward 比较。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **`Linear` 层之前的维度置换决定哪些数值会被组合。** 两种混合层采用相同类型的对象——稠密矩阵——区别只在于沿哪个轴应用它。查看置换方式，就能判断模块可以表示什么；将该架构适配到不同张量布局时，也应首先检查这一点。
# 2. **每种混合层都会沿其不负责混合的轴共享。** 一个时间映射用于所有特征，一个特征 MLP 用于所有日期。正是这种共享，使混合权重数量保持为 $T^2 + 2FH$，而非对展平窗口应用稠密层所需的 $(TF)^2$；但它也是首先值得质疑的假设，因为这意味着每个特征都适用相同的时间模式。
# 3. **残差连接和前置归一化是关键组成部分。** 没有循环结构或卷积结构时，沿 60 天时间轴堆叠的稠密层没有其他机制来维持数值尺度；这里每个混合层都同时使用这两种机制。
# 4. **预测头是适配部分，并非论文原设计。** TSMixer 的时间预测头会为每个特征输出一个数值，因为论文要预测每个通道。本 notebook 的标签是单个横截面收益，因此额外使用一个小型特征头将各特征预测映射为标量。这是本 notebook 的建模选择，读者应当注意。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序切分、一个标签预测期限、一个随机种子和一种模块数量。这里只与一个基线比较，单次切分不足以排列架构优劣；这些模型家族在多个案例研究中的 walk-forward 验证见 `12_case_study_insights`。该处拟合的 TSMixer 并非此处的架构：它使用 Darts 的 `TSMixerModel`，预测未来 21 个日收益率并将其复合为 21 天标签，而非将单个窗口映射为单个横截面收益。确定性 PyTorch 算法和固定 cuBLAS 工作区，使相同软件和 GPU 上的重复执行可复现；更换环境后最终小数位会有所不同。
#
# **下一步**：`07_mamba_ssm` 将重新引入循环状态，这是混合和注意力机制都舍弃的结构，并使计算量随序列长度线性增长；相比之下，此处混合器的 `Linear(T, T)` 对每个特征需要 $T^2$，注意力本身也需要 $T^2$。
