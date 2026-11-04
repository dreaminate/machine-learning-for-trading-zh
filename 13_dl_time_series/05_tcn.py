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
# <a id="temporal-convolutional-network"></a>
#
# # 时间卷积网络
#
# **Docker 镜像**：`ml4t-gpu`
#
# `01_core_architectures` 测量了逐日扫描窗口的计算代价，`04_transformers` 则用注意力机制作出回应。本 notebook 采用第三条路线：卷积。它像全连接网络一样并行读取整个窗口，但与全连接网络不同的是，它保留了日期顺序。
#
# 普通卷积用于预测有两个问题。滤波器会从每个位置向两个方向读取数据，因此第 $t$ 天的输出会混入 $t$ 之后的日期；而且其感受范围只有滤波器宽度，若要覆盖 60 天，就必须使用很宽的滤波器或堆叠许多层。**时间卷积网络**（TCN）同时解决这两个问题。它采用*因果*卷积——第 $t$ 天的输出只依赖 $t$ 及之前的日期——因此每个位置都可以作为其对应日期的有效预测。它还在每一层将滤波器读取位置之间的间隔扩大一倍，即采用*扩张*，使感受范围随深度呈几何增长，而非线性增长。
#
# **学习目标**：
# - 构建因果卷积，并检查每个输出实际能看到哪些输入，而非只相信类名中的“因果”一词。
# - 堆叠扩张卷积块，使感受野——一个输出所依赖的输入范围——覆盖整个窗口，并实际计算该范围，而不是想当然。
# - 说明残差连接在如此深的堆栈中发挥什么作用，以及卷积块为何对权重而非激活值进行归一化。
# - 将结果与基于相同窗口的惩罚线性映射进行比较，以此判断卷积结构是否带来了收益。
#
# **书中对应内容**：第 13 章第 13.6 节（替代架构与基础模型）。
#
# **预备条件**：`04_transformers`；`case_studies/etfs/` 中的 ETF 特征。

# %%
"""构建用于收益率预测的扩张因果卷积 TCN。"""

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
from torch.nn.utils.parametrizations import weight_norm

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
EPOCHS = 30
LOOKBACK = 60
BATCH_SIZE = 128
N_CHANNELS = 32
KERNEL_SIZE = 3
DROPOUT = 0.1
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
# <a id="the-data"></a>
#
# ## 数据
#
# 使用与 `04_transformers` 相同的 ETF 案例研究面板：每只基金、每个日期有八个历史收益率特征，标签为未来 21 天收益率。只有本章各架构 notebook 使用相同数据，结果才可以互相比较；这也是 `12_case_study_insights` 能够汇总它们的原因。
#
# 在拟合任何模型之前，值得先打印面板的覆盖范围，因为评分指标会基于每个日期实际存在的基金计算，而基金数量会随着新基金上市而变化。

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
# 按日期计算平均横截面 Spearman IC。TCN 评估的是跨资产排序，而非合并样本后的点误差，因此使用与 `01_core_architectures` 和 `04_transformers` 相同、考虑日期和实体的指标作为比较基准。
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
# > **注意**：固定的 60/20/20 切分是教学上的简化处理。21 天的 purge 能确保远期标签窗口互不重叠，但用于生产部署时仍需采用第 6 章介绍的扩展式 walk-forward 流程。

# %% [markdown]
# <a id="tcn-architecture"></a>
#
# ## TCN 架构
#
# TCN 由多个因果卷积块堆叠而成，各块的扩张系数呈指数递增。每个块使用：
#
# 1. **因果填充**：在两端填充 $(k-1)d$，再丢弃右侧超出的部分；这等效于仅在左侧填充，因此 $t$ 时刻的输出只依赖 $t$ 及之前的输入，同时保持序列长度不变。
# 2. **扩张卷积**：扩张系数为 1、2、4、8，使感受野呈指数增长。
# 3. **残差连接**：使更深网络的训练成为可能。
# 4. **权重归一化和通道 dropout**：与参考 TCN 残差块一致，且不会在不同批次成员间混合信息。
#
# 感受野按以下方式增长：
#
# $$R = 1 + \sum_{i=0}^{L-1} 2 \cdot (k-1) \cdot d_i$$
#
# 其中 $k$ 为卷积核大小，$d_i = 2^i$ 为第 $i$ 层的扩张系数，$L$ 为层数。


# %%
class CausalConv1d(nn.Module):
    """输出时间 $t$ 仅依赖 $t$ 及之前输入的一维卷积。

    ``nn.Conv1d`` 会在两端填充，因此需要丢弃右侧超出部分；这等同于仅在左侧填充，同时保持序列长度不变。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.causal_padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=self.causal_padding,
                dilation=dilation,
            )
        )

    def forward(self, x):
        out = self.conv(x)
        # 裁掉右侧，以保证因果性
        if self.causal_padding > 0:
            out = out[:, :, : -self.causal_padding]
        return out


# %% [markdown]
# <a id="tcn-block"></a>
#
# ### TCN 卷积块
#
# 每个卷积块遵循 Bai、Kolter 和 Koltun（2018）的设计：两层经过权重归一化的因果卷积、ReLU 激活、按通道 dropout，以及残差连接。必要时会使用 1×1 卷积对齐通道维度。


# %%
class TCNBlock(nn.Module):
    """包含两层扩张因果卷积的残差块。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout1d(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        res = self.residual(x)
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        return self.relu(out + res)


# %% [markdown]
# <a id="full-tcn-regressor"></a>
#
# ### 完整 TCN 回归器
#
# 堆叠扩张系数为 [1, 2, 4, 8] 的卷积块，并在最后一个因果状态上接入线性预测头。最终状态能够利用完整感受野；若对中间状态求平均，就会混合有效历史长度较短的状态。


# %%
class TCNRegressor(nn.Module):
    """用于回归的时间卷积网络。

    架构：输入 → [因果卷积（d=2^i）+ ReLU + Dropout] × 4
          → 最终因果状态 → 线性层 → 标量输出。
    """

    def __init__(
        self,
        n_features: int,
        n_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.1,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
        blocks = []
        for i, d in enumerate(dilations):
            in_ch = n_features if i == 0 else n_channels
            blocks.append(TCNBlock(in_ch, n_channels, kernel_size, d, dropout))

        self.tcn = nn.Sequential(*blocks)
        self.fc = nn.Linear(n_channels, 1)

    def forward(self, x):
        # x 输入：(batch, seq_len, n_features) → 转置为 (batch, n_features, seq_len)
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        x = x[:, :, -1]  # 最终因果状态：(batch, n_channels)
        return self.fc(x).squeeze(-1)  # (batch,)


# %%
# 计算感受野
dilations = (1, 2, 4, 8)
receptive_field = 1 + sum(2 * (KERNEL_SIZE - 1) * d for d in dilations)
print(f"TCN receptive field: {receptive_field} timesteps")
print(f"Lookback window: {LOOKBACK} timesteps")
if receptive_field >= LOOKBACK:
    print("Receptive field covers the full lookback window")

# %% [markdown]
# <a id="train-the-tcn"></a>
#
# ## 训练 TCN

# %%
set_global_seeds(SEED)
model = TCNRegressor(
    n_features=len(FEATURE_COLS),
    n_channels=N_CHANNELS,
    kernel_size=KERNEL_SIZE,
    dropout=DROPOUT,
    dilations=dilations,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"TCN parameters: {n_params:,}")
print(
    f"Architecture: 4 blocks (dilations={list(dilations)}), {N_CHANNELS} channels, kernel={KERNEL_SIZE}"
)

history = train_model(model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE, DEVICE)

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
    "Two lines plotting the temporal convolutional network's training and validation "
    "mean squared error against epoch. The lines stop where early stopping halted "
    "training.",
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
tcn_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = tcn_ic["ic"]

print("\nTCN Test Results:")
print(f"  MSE: {test_mse:.6f}")
print(f"  Spearman IC: {test_ic:.4f}", end="")
print(f"  (defined on {tcn_ic['n_defined']} of {tcn_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与 Ridge 基线比较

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
# <a id="the-convolutional-network-against-the-linear-baseline"></a>
#
# ## 卷积网络与线性基线的比较
#
# 两个面板回答两个问题。左侧检验模型在各日期对基金排序是否有用；右侧检验模型预测的收益率数值是否比预测为零更接近实际值。模型可能在一项上表现更好、另一项上更差，因此两者都要报告：依据预测采取行动时看重的是排序，而拟合时最小化的是平方误差。
#
# Ridge 回归才是能够判断模型是否带来收益的比较对象。它接收相同窗口，将其展平为一个向量，并拟合带惩罚项的线性映射——没有因果约束、没有扩张，也不考虑各列在时间上的顺序。扩张因果结构的价值，必须体现在与 Ridge 的差异上。

# %%
model_names = ["TCN", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"TCN": COLORS["blue"], "Ridge": COLORS["slate"]}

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
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="bottom right",
    row=1,
    col=2,
)
fig.update_layout(
    title="The convolutional network against a penalised linear map",
    height=480,
)
fig.update_yaxes(title_text="Mean daily Spearman IC", row=1, col=1)
fig.update_yaxes(title_text="Test MSE relative to the zero forecast", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two bar charts comparing the temporal convolutional network with the ridge "
    "baseline. The left gives each one's mean daily cross-sectional rank correlation "
    "against a line at zero; the right gives its test mean squared error as a multiple "
    "of the zero forecast's, against a dotted line at one.",
)

# %% [markdown]
# 左侧面板衡量横截面排序，右侧面板检验任一拟合模型的平方误差是否优于零预测。这是两个不同的问题。经过 purge 的单次切分只能演示该架构，不能据此建立稳定的模型排名。第 13.9 节提供跨数据集的 walk-forward 比较。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **因果性来自裁剪操作，而且可以验证。** `nn.Conv1d` 会在两端填充，因此丢弃最后 $(k-1)d$ 个输出，才能使第 $t$ 天的输出只依赖 $t$ 及之前的日期；可以对输出位置关于输入求导来验证，而不是只相信参数名称。防止目标进入输入的不是因果性，而是窗口本身：窗口中的每一天都早于目标日期，且预测头只读取最后一个位置。因果性使每个中间位置都可以作为其自身日期的预测，而本 notebook 只使用最后一个位置。
# 2. **每层将扩张系数加倍，感受范围就会几何增长。** 堆叠扩张系数逐层翻倍的卷积块，能使感受野按 $2^{\text{layers}}$ 增长，而非线性增长，因此四个卷积块就能覆盖整个窗口。上方已经打印了具体计算结果，此处不再重述；若 `KERNEL_SIZE` 或扩张计划发生变化，结果也会随之更新。
# 3. **可完全并行化**：与 LSTM 不同，训练和推理时所有时间步都可以同时处理。
# 4. **感受野固定**：最大回看范围在设计时由扩张计划决定；注意力机制则能够动态调整。
# 5. **参考架构很重要**：权重归一化、按通道 dropout 和最终因果状态，保留了 TCN 卷积块预期的归纳偏置，同时避免混合批次统计量。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序切分、一个标签预测期限、一个随机种子和一套扩张计划；感受野是按覆盖窗口的目标设计的，而非搜索得到。这里只与一个基线比较，单次切分也不足以排列架构优劣；这些模型家族在多个案例研究中的 walk-forward 验证见 `12_case_study_insights`。该处拟合的 TCN 与这里使用的卷积块不同：每次卷积后进行批次归一化，使用普通 dropout，并对整个窗口取平均而非使用最终因果状态（`case_studies/config/tcn/tcn.py`）。在相同软件和 GPU 上重复运行可以复现，更换环境后最终小数位会有所不同。
#
# **下一步**：`06_tsmixer` 也将舍弃卷积，只通过沿一个轴逐次应用全连接层来捕捉同样的结构。
