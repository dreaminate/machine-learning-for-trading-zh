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
# <a id="a-selective-state-space-model-written-out-step-by-step"></a>
#
# # 逐步展开的选择性状态空间模型
#
# **Docker 镜像**：`ml4t-gpu`
#
# `06_tsmixer` 用一个稠密的 $T \times T$ 映射建立窗口中各日期之间的关系，`04_transformers` 则通过注意力机制让每一天与其他所有日期建立联系。两者的计算成本都是 $T^2$，也都放弃了这样一种思路：沿序列扫描一次并携带状态。`01_core_architectures` 测量过这种思路的代价，因为逐日更新的状态无法在不同日期间并行计算。
#
# **状态空间模型**重新引入循环结构，但改变了状态所携带的内容。状态大小固定，每一步的计算量有上限，因此遍历一次的计算量是 $O(T)$——LSTM 也能做到这一点。*线性*状态更新带来的额外特性是各步骤可以复合：循环关系是仿射的，每一步的系数都可以在不知道上一状态的情况下计算，因此整个遍历可以作为关联扫描在序列上并行执行，而非等待自身输出的循环。**Mamba**（Gu 和 Dao，2023）进一步加入了使这种方法具有竞争力的机制：将输入写入状态、将状态映射到输出的矩阵，以及步长本身，都由*该步的输入*计算得到。模型会在处理过程中决定保留什么，这是固定参数 SSM 无法做到的。
#
# **学习目标**：
# - 从代码中读出离散循环关系，并说明其中哪些项在整个序列中保持不变，哪些项取决于当前输入。
# - 从状态可以主动遗忘什么的角度，说明“选择性”相对于固定参数 SSM 带来了什么。
# - 列出本实现相较论文作出的简化，并在代码中逐项找到对应位置，而非只凭列表判断。
# - 将结果与基于相同窗口的惩罚线性映射进行比较，并依据受限训练预算判断比较结果能够说明什么。
#
# **书中对应内容**：第 13 章第 13.6 节（替代架构与基础模型）。
#
# **本实现是什么。** 这是用纯 PyTorch 编写的教学版选择性 SSM，优先让循环逻辑易读，而非运行速度。它保留了 Mamba 的核心机制——根据第 $t$ 步输入计算 $B_t$、$C_t$ 和 $\Delta_t$——但与参考程序库 `mamba_ssm` 有四处不同，均可在下方代码中找到：
#
# - 扫描过程使用 Python `for` 循环逐时间步执行，而非在 CUDA 内核中进行并行关联扫描。计算量同为 $O(T)$，但常数项约差 100 倍，因此下方会限制样本数量。
# - 每个时间步只有一个 $\Delta_t$ 标量，并由所有通道共享：`x_proj` 输出 `d_state * 2 + 1` 个值，最后一个即为步长。Mamba 则为每个通道单独设置步长。
# - 输入离散化近似为 $\bar B_t \approx \Delta_t B_t$，而非使用完整的零阶保持表达式。
# - SSM 分支之前没有论文中模块所包含的逐通道因果卷积。
#
# 应将其视为选择性状态空间思想的示意，而非可直接替换的实现。
#
# **预备条件**：ETF 特征（`case_studies/etfs/`）。

# %%
"""简化的选择性状态空间模型：用于收益率预测的教学版 Mamba 实现。"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from dl_sequences import create_sequences_multi_asset, load_dl_dataset, train_model
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时通过 COLORS 启用 ml4t Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
D_MODEL = 32
D_STATE = 16
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 10
BATCH_SIZE = 128
LR = 1e-3
MAX_TRAIN_SAMPLES = 50_000
MAX_VAL_SAMPLES = 15_000
MAX_TEST_SAMPLES = 15_000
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

# %% [markdown]
# <a id="pedagogical-subsampling"></a>
#
# ### 教学用途的子采样
#
# 纯 Python 的选择性扫描比生产版 CUDA 内核慢约 100 倍，因此每个数据分区最多保留几千个序列，以便将运行时间控制在可接受范围内。关键是按**完整日期**而非行数进行子采样：直接使用 `[-MAX_SAMPLES:]` 切片会从某个日期的中间开始，留下不完整横截面，从而使逐日 Spearman IC 产生偏差。这里改为保留最近的日期，直到总行数达到上限。


# %%
def _trim_by_complete_dates(X_arr, y_arr, ts_arr, sym_arr, max_samples):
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


# %% [markdown]
# <a id="cross-sectional-ic-helper"></a>
#
# ### 横截面 IC 辅助函数
#
# 使用本节各处相同的逐日排名相关性，因此各架构以同一指标进行比较。
#
# 若模型在某个日期对所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无法计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 与 null 视为不同值，因此仅调用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者，并在均值旁打印实际纳入计算的日期数。这一点在此处尤为重要，因为下方的子采样使得可用于计算平均值的日期远少于本章其他 notebook。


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


print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary before complete-date subsampling: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)

# %% [markdown]
# <a id="selective-state-space---what-the-code-computes"></a>
#
# ## 选择性状态空间：代码计算内容
#
# 在每个时间步 $t$，我们使用零阶保持法将连续时间 SSM 离散化，并对隐藏状态 $h_t$ 执行依赖输入的递推。在 Mamba 中，矩阵 $B_t$、$C_t$ 和步长 $\Delta_t$ 都是输入 $u_t$ 的函数（这就是**选择性**所在），而 $A$ 是学得的对角矩阵，且不随时间变化。状态更新和输出为：
#
# $$h_t = \exp(\Delta_t A)\, h_{t-1} + (\Delta_t B_t)\, u_t$$
# $$y_t = C_t^\top h_t + D \cdot u_t$$
#
# 完整的连续时间形式和 ZOH 推导见第 13.6 节；本 notebook 聚焦于 `selective_scan` 中实现的离散递推。

# %% [markdown]
# <a id="selective-ssm-block"></a>
#
# ## 选择性 SSM 模块
#
# 将该模块分为三个部分阅读：递推本身、构造函数设定的张量形状，以及带门控的前向传播，使每部分都能独立理解。
#
# > **运行时间提示**：`selective_scan` 使用 Python `for` 循环遍历 `seq_len`，速度比生产版 Mamba CUDA 内核慢约 100 倍。在完整 ETF 数据集上预计需要数分钟。这是有意的：循环能展示硬件优化内核隐藏起来的递推机制。


# %% [markdown]
# <a id="selective-scan-recurrence"></a>
#
# ### 选择性扫描递推
#
# 这是离散选择性扫描的纯 Python 实现：每一步使用该步的 `dt_t` 通过零阶保持法离散化 `A`，然后更新隐藏状态，并通过依赖输入的 `C_t` 读取输出。遵循 Mamba 论文的处理方式，我们将输入离散化近似为 $\bar B_t \approx \Delta_t \cdot B_t$，而非使用完整的 ZOH 形式。


# %%
def selective_scan(
    log_A: torch.Tensor,
    D: torch.Tensor,
    x_branch: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """使用纯 PyTorch 执行依赖输入的 SSM 递推。"""
    A = -torch.exp(log_A)
    batch, seq_len, _ = x_branch.shape
    d_inner, _ = log_A.shape
    state = torch.zeros(batch, d_inner, log_A.shape[1], device=x_branch.device)
    outputs = []
    for t in range(seq_len):
        u_t = x_branch[:, t, :]
        B_t = B[:, t, :]
        C_t = C[:, t, :]
        dt_t = dt[:, t].unsqueeze(-1)
        A_bar = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
        input_term = dt_t.unsqueeze(-1) * B_t.unsqueeze(1) * u_t.unsqueeze(-1)
        state = state * A_bar + input_term
        outputs.append(torch.einsum("bds,bs->bd", state, C_t) + u_t * D)
    return torch.stack(outputs, dim=1)


# %% [markdown]
# <a id="block-parameter-geometry"></a>
#
# ### 模块参数结构
#
# `in_proj` 将通道数加倍，以同时容纳 SSM 分支和门控分支。`x_proj` 从 SSM 分支本身生成随时间变化的 `B_t`、`C_t` 和原始 `Δ_t`。`log_A` 是可学习的对角矩阵；求指数之前会对其取负，使递推具有收缩性。`D` 是从输入直连到输出的跳跃连接。


# %%
class SelectiveSSMBlock(nn.Module):
    """Mamba 风格模块：依赖输入的 B/C/Δ 参数传入 `selective_scan`。"""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.x_proj = nn.Linear(d_inner, d_state * 2 + 1)
        self.log_A = nn.Parameter(torch.randn(d_inner, d_state) * 0.5)
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x_branch, z = self.in_proj(x).chunk(2, dim=-1)
        x_ssm = self.x_proj(x_branch)
        d_state = self.log_A.shape[1]
        B, C, dt_raw = x_ssm.split([d_state, d_state, 1], dim=-1)
        dt = F.softplus(dt_raw.squeeze(-1) + 1.0)
        y = selective_scan(self.log_A, self.D, x_branch, B, C, dt)
        y = self.out_proj(y * F.silu(z))
        return self.dropout(self.norm(y + residual))


# %% [markdown]
# <a id="mamba-regressor"></a>
#
# ## Mamba 回归器
#
# 堆叠多个 `SelectiveSSMBlock` 层，并配备输入投影和读取最后一个时间步的线性预测头。这与 LSTM 使用最终隐藏状态进行预测的方式相似。


# %%
class MambaRegressor(nn.Module):
    """用于回归的 Mamba/SSM：输入投影、SSM 层和线性预测头。"""

    def __init__(
        self,
        n_features: int,
        d_model: int = 32,
        d_state: int = 16,
        n_layers: int = 2,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(n_features, d_model)

        self.layers = nn.ModuleList(
            [SelectiveSSMBlock(d_model, d_state, expand, dropout) for _ in range(n_layers)]
        )

        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = self.input_proj(x)

        for layer in self.layers:
            x = layer(x)

        # 使用最后一个时间步
        x = x[:, -1, :]
        return self.fc(x).squeeze(-1)


# %%
set_global_seeds(SEED)
model = MambaRegressor(
    n_features=len(FEATURE_COLS),
    d_model=D_MODEL,
    d_state=D_STATE,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"MambaRegressor parameters: {n_params:,}")
print(f"Architecture: {N_LAYERS} SSM layers, d_model={D_MODEL}, d_state={D_STATE}")
print(f"Input: ({LOOKBACK} timesteps, {len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="train-mamba"></a>
#
# ## 训练 Mamba

# %%
print("Training MambaRegressor...")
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

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# patience 规则依据的正是这两条曲线。仅凭训练误差无法区分模型是在学习还是在记忆，因为两者看起来都像取得了进展；当训练曲线继续下降而验证曲线开始上升时，就会停止运行。它是否在 epoch 上限之前触发，应从图中读取，而非预先假定。

# %%
fig = go.Figure()
for label, key, color in [
    ("Train", "train_loss", COLORS["blue"]),
    ("Validation", "val_loss", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(history[key]) + 1)),
            y=history[key],
            mode="lines+markers",
            name=label,
            line={"color": color},
        )
    )
fig.update_layout(
    title="Training and validation error per epoch",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error",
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
    y_pred_batches = []
    for i in range(0, len(X_test), INFER_BATCH_SIZE):
        X_test_t = torch.FloatTensor(X_test[i : i + INFER_BATCH_SIZE]).to(DEVICE)
        y_pred_batches.append(model(X_test_t).cpu().numpy())
    y_pred = np.concatenate(y_pred_batches)

test_mse = np.mean((y_pred - y_test) ** 2)
mamba_ic = cross_sectional_ic_mean(y_test, y_pred, test_dates, test_symbols)
test_ic = mamba_ic["ic"]

print("\nMamba Test Results:")
print(f"  MSE: {test_mse:.6f}")
print(f"  Spearman IC: {test_ic:.4f}", end="")
print(f"  (defined on {mamba_ic['n_defined']} of {mamba_ic['n_total']} test dates)")

# %% [markdown]
# <a id="ridge-baseline-comparison"></a>
#
# ## 与 Ridge 基线比较
#
# 将窗口展平为一个向量并拟合带惩罚项的线性映射，构成选择性扫描必须胜过的基线。
#
# 展平后的设计矩阵包含 `LOOKBACK` × `len(FEATURE_COLS)` 列相互重叠的历史收益率，因此存在严重共线性：在当前受限样本中，Gram 矩阵的条件数约为 $8 \times 10^6$。scikit-learn 默认求解器会构造并分解该矩阵，并发出矩阵条件数过高的警告，因此此处改用 `svd`。它无需构造正规方程也能计算同一个 Ridge 估计量；两种方法的测试集 MSE 在四位有效数字内一致。这里通过解决问题消除了警告，而不是将其屏蔽。
#
# 还需注意，`alpha` 固定为 1，没有经过调优。这样可以使本节各 notebook 的基线完全一致；但这也意味着下方比较的是未经调优的线性映射和训练不足的网络。两者都没有发挥最佳表现。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0, solver="svd")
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
# <a id="the-selective-ssm-against-the-linear-baseline"></a>
#
# ## 选择性 SSM 与线性基线的比较
#
# 两个面板回答两个问题。左侧检验模型在各日期对基金排序是否有用；右侧检验模型预测的收益率数值是否比预测为零更接近实际值。模型可能在一项上表现更好、另一项上更差，因此两者都要报告：依据预测采取行动时看重的是排序，而拟合时最小化的是平方误差。
#
# Ridge 回归接收相同窗口，将其展平为一个向量，并直接拟合带惩罚项的线性映射——没有状态、没有选择性，也不考虑各列在时间上的顺序。递推结构的价值必须体现在与 Ridge 的差异上，同时还要考虑下一段所述的预算限制。

# %%
model_names = ["Mamba SSM", "Ridge"]
ic_values = [test_ic, ridge_ic]
mse_ratios = [test_mse / zero_mse, ridge_mse / zero_mse]
bar_palette = {"Mamba SSM": COLORS["blue"], "Ridge": COLORS["slate"]}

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
    title="The selective SSM and ridge on the same test split, ranked and levelled",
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
# <a id="what-the-budget-lets-this-comparison-say"></a>
#
# ## 预算允许这项比较说明什么
#
# 两种模型看到的数据相同：在拟合任何模型之前就完成了上述子采样，因此 Ridge 与 SSM 使用完全相同的序列。不同之处在于拟合方式。Ridge 有闭式解，并且在给定惩罚强度下已完全收敛；SSM 最多进行 `EPOCHS` 个 epoch 的梯度下降，并采用提前停止。由于纯 Python 扫描比生产内核慢几个数量级，样本首先就被限制在 `MAX_TRAIN_SAMPLES` 以内。两种模型都没有经过超参数搜索。
#
# 因此，这张图记录的是两种模型在该预算下的表现。最重要的限制来自子采样：两项得分都根据符合上限的最近完整日期计算，而非整个测试区间。每个 IC 旁边打印的覆盖数表示其平均值涵盖了多少个日期，仅占本节其他 notebook 评分日期的一小部分。解读柱形前应先查看这些数量。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **区分关于计算代价的两项主张。** 固定大小的状态和每步有上限的计算量，使总计算量为 $O(T)$；循环网络已经具备这一点，而注意力机制让每一步都查看其他所有步骤，因此放弃了线性复杂度。线性是另一项性质，它带来的是并行性：由于更新是仿射的，且每一步的系数只取决于该步输入，整个扫描可以复合成关联扫描，无需等待前一步的输出。
# 2. **“选择性”表示三个量随输入变化。** $B_t$、$C_t$ 和 $\Delta_t$ 都由 `x_proj` 作用于当前输入后得到，而 $A$ 是在整个序列中保持固定的可学习对角矩阵。S4 等固定参数 SSM 中的四项都保持常数，因此状态按训练时设定的时间表衰减，输入无法改变该时间表。
# 3. **$\Delta_t$ 控制遗忘。** 它以 $\exp(\Delta_t A)$ 的形式进入更新，其中 $A$ 为负值，因此较大的步长会显著缩小先前状态，较小的步长则会保留它。查看这一行，就能理解模型可以学会遗忘什么。
# 4. **门控提供第二条乘法路径。** `in_proj` 将输入分为 SSM 分支和门控分支；在输出投影之前，SSM 输出会乘以 `silu(z)`。这与 LSTM 门控所提供的交互形式相同，但门控自身不包含递推。
# 5. **此处的比较受训练预算限制，而不只受架构限制。** 基于循环的扫描迫使我们限制样本量和 epoch 数，因此图表反映的是模型在该预算下的表现。若将其解读为选择性 SSM 用于收益预测的一般性结果，就超出了本次实际运行所能支持的范围。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序切分、一个标签预测期限和一个随机种子；样本量还受到教学版扫描速度的限制。这里只与一个基线比较，单次切分也不足以排列架构优劣；这些模型家族在多个案例研究中的 walk-forward 验证见 `12_case_study_insights`。确定性 PyTorch 算法和固定 cuBLAS 工作区，使相同软件和 GPU 上的重复执行可复现；更换环境后最终小数位会有所不同。
#
# **下一步**：`08_cnn_image_encoding` 将彻底放弃序列建模，把每个窗口转换为图像并交给图像分类器。
