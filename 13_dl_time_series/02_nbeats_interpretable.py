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
# <a id="interpretable-forecasting-with-n-beats"></a>
#
# # 使用 N-BEATS 进行可解释预测
#
# **Docker 镜像**：`ml4t-gpu`
#
# `01_core_architectures` 最后指出了一项代价：逐步扫描窗口的网络必须为这种扫描付出计算成本，但在那组数据上并未因此获得任何收益。N-BEATS 是本章给出的第一个答案。它不逐步扫描窗口，而是通过堆叠全连接模块一次读取整个窗口，并限制每个模块可以表达的内容，因此预测结果一开始就被分解为缓慢变化的趋势和重复出现的周期，而不是一个难以解释的数值。
#
# 本 notebook 从零件开始搭建该架构，并在 SPY 收盘价上拟合，然后展示架构本身带来的两项分析。首先，分别从拟合后的模型中读取趋势和周期，这正是约束各模块所换来的结果。其次，将预测与最简单的基准规则——重复今天的价格——进行比较。灵活架构必须先胜过这项基准，其结构才算体现出价值。
#
# **学习目标**：
# - 构建 N-BEATS 模块：一个全连接网络堆栈输出两个向量，分别用于重构输入和预测未来；理解为何从输入中减去第一个向量是多个模块能够堆叠工作的关键。
# - 将模块输出限制为多项式或正弦波之和，并将预测拆解为可分别绘制的趋势部分和周期部分。
# - 在同一数据上拟合受约束与不受约束的变体，说明约束带来的代价和收益。
# - 将两种模型都与重复最后一个价格的基准进行比较，并衡量趋势性价格序列使待预测日期落在训练范围之外多远。
#
# **书中对应内容**：第 13 章第 13.2 节（N-BEATS 与显式分解）。基于 Oreshkin 等（2020），*N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting*。
#
# **预备条件**：`01_core_architectures`；通过标准加载器 `load_etfs()` 获取 ETF 价格数据。

# %%
"""使用 N-BEATS 进行可解释预测：分解趋势与季节性。"""

import os
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 10
HIDDEN_SIZE = 256
N_BLOCKS = 3
N_LAYERS = 4
EPOCHS = 50
BATCH_SIZE = 32
START_DATE = "2015-01-01"

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# **可复现性。** 固定随机种子控制随机初始化和小批次顺序。严格模式下的 PyTorch 内核和固定的 cuBLAS 工作区，使这条训练流程在指定环境中可复现；更换 PyTorch、CUDA 或硬件版本仍可能造成最终小数位变化。

# %% [markdown]
# <a id="data-preparation"></a>
#
# ## 数据准备
#
# N-BEATS 一次预测一条序列，因此本 notebook 只使用一条序列：追踪标普 500 指数的交易所交易基金 SPY 的收盘价。这里使用价格而非收益率，因为趋势和季节性周期是价格水平的属性，序列差分后大多会消失；而趋势正是可解释配置旨在揭示的两部分之一。
#
# 这一选择会带来代价，notebook 会测量它，而不是假定它不存在。网络权重是针对特定数值尺度的输入拟合的，因此需要对价格进行标准化——减去均值并除以标准差，使训练窗口的均值为零、标准差为一。偏移量和尺度仅根据训练窗口计算，因此网络所见的缩放参数只依赖训练开始时可用的数据。若使用整条序列的统计量，就会把价格最终涨到多高的信息编码到网络读取的每个输入中，包括保留区间的输入。

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)

spy_data = (
    etf_df.filter((pl.col("symbol") == "SPY") & (pl.col("timestamp") >= start_dt))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

prices = spy_data["close"].to_numpy().astype(np.float32)
timestamps = spy_data["timestamp"].to_numpy()

# 划分边界是价格序列中的位置，因此下方所有回看窗口都在相同的日历日期上评分。序列归入其目标值所在的数据分区。
n_sequences = len(prices) - LOOKBACK - HORIZON + 1
train_target_cutoff = LOOKBACK + int(n_sequences * 0.70)
val_target_cutoff = LOOKBACK + int(n_sequences * 0.85)

# 每个训练目标都严格早于 train_target_cutoff，因此该边界也是标准化计算允许读取的最后一个观测值。
price_mean = prices[:train_target_cutoff].mean()
price_std = prices[:train_target_cutoff].std()
prices_norm = (prices - price_mean) / price_std

print(f"SPY: {len(prices)} closes, {timestamps[0]} to {timestamps[-1]}")
print(
    f"Standardized on the first {train_target_cutoff} closes, "
    f"which end {timestamps[train_target_cutoff - 1]}"
)

# %% [markdown]
# <a id="where-the-three-partitions-sit-on-the-standardized-scale"></a>
#
# ### 三个数据分区在标准化尺度上的位置
#
# 阅读本 notebook 中的任何结果之前，应先看下图。图中绘制了标准化价格，用不同底色标出三个数据分区，并标记训练窗口曾达到的最高值。
#
# 对于平稳序列，各分区中的数值通常都会在这条线两侧波动；但这里并非如此：SPY 存在趋势，因此在根据较早区间拟合的尺度上，较晚区间整体高于较早区间。打印的汇总给出了具体范围。它说明网络需要基于从未见过的输入进行预测——并非少见的输入，而是完全超出其观察区间的数值；全连接网络遇到训练范围之外的输入时，会按照最后一层恰好具有的斜率进行外推。
#
# 这不是 N-BEATS 的缺陷，也不会因网络变大而消失；问题出在用一个偏移量和一个尺度对具有趋势的价格水平序列整体标准化。本章其他地方展示了两种常见补救方法：在每个窗口内部而非全局进行归一化，这正是 `03_great_debate` 中 N-Linear 的做法；或者将序列差分为收益率，这也是本章其他 notebook 预测的对象。解读下方误差时应记住这一点；它也解释了为何要用延续当前价格水平的规则作为基准，而不是直接预测价格。

# %%
partitions = {
    "Training": (0, train_target_cutoff),
    "Validation": (train_target_cutoff, val_target_cutoff),
    "Held back": (val_target_cutoff, len(prices)),
}
train_max_z = float(prices_norm[:train_target_cutoff].max())
for name, (lo, hi) in partitions.items():
    z = prices_norm[lo:hi]
    print(
        f"{name:11s} ${prices[lo:hi].min():6.0f}-${prices[lo:hi].max():6.0f}  "
        f"standardized {z.min():+5.2f} to {z.max():+5.2f}"
    )
print(f"\nTraining window never exceeded {train_max_z:+.2f} on the standardized scale.")

# %%
fig_scale = go.Figure()
for (name, (lo, hi)), shade in zip(partitions.items(), [0.0, 0.06, 0.12], strict=True):
    fig_scale.add_vrect(
        x0=timestamps[lo],
        x1=timestamps[hi - 1],
        fillcolor=COLORS["neutral"],
        opacity=shade,
        line_width=0,
        annotation_text=name,
        annotation_position="top left",
    )
fig_scale.add_trace(
    go.Scatter(
        x=timestamps,
        y=prices_norm,
        name="SPY, standardized",
        line=dict(color=COLORS["blue"]),
    )
)
fig_scale.add_hline(
    y=train_max_z,
    line_dash="dash",
    line_color=COLORS["copper"],
    annotation_text="highest value seen in training",
    annotation_position="bottom right",
)
fig_scale.update_layout(
    title="Every held-back day lies above anything the network was fitted on",
    xaxis_title="Date",
    yaxis_title="SPY close, training-window standard deviations",
    showlegend=False,
)
show_plotly_with_alt(
    fig_scale,
    "A line chart of SPY's closing price expressed in training-window standard "
    "deviations, running the length of the sample. Three shaded bands mark the "
    "training, validation and held-back stretches in date order, and a horizontal "
    "dashed line marks the highest value reached during training.",
)

# %% [markdown]
# <a id="building-the-training-examples"></a>
#
# ## 构造训练样本
#
# 一个样本由一段 `LOOKBACK` 天的标准化价格窗口及其后 `HORIZON` 天的价格组成。与 `01_core_architectures` 中单日目标不同，这里的目标是一整段未来路径：N-BEATS 一次输出 `HORIZON` 个数值，而非重复调用模型；这样多项式或正弦波才能将预测表示为一种形状。


# %%
def create_univariate_sequences(data, lookback, horizon):
    """为单变量预测构造（输入，目标）样本对。"""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


X, y = create_univariate_sequences(prices_norm, LOOKBACK, HORIZON)
print(f"Sequences: X={X.shape}, y={y.shape}")

target_start = np.arange(LOOKBACK, len(prices) - HORIZON + 1)
target_end = target_start + HORIZON - 1

train_mask = target_end < train_target_cutoff
val_mask = (target_start >= train_target_cutoff) & (target_end < val_target_cutoff)
test_mask = target_start >= val_target_cutoff

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
train_val_overlap = max(0, int(target_end[train_mask].max() - target_start[val_mask].min() + 1))
val_test_overlap = max(0, int(target_end[val_mask].max() - target_start[test_mask].min() + 1))
print(
    "Target overlap at train/validation and validation/test boundaries: "
    f"{train_val_overlap}/{val_test_overlap} observations"
)


# %% [markdown]
# <a id="n-beats-block"></a>
#
# ## N-BEATS 模块
#
# 每个模块以回看窗口为输入，并产生两个输出：
# - **回溯（Backcast）**：重构输入，用于残差连接
# - **预测（Forecast）**：对未来预测期限的预测
#
# 可解释版本使用受约束的基函数：
# - **趋势堆栈**：多项式基（2–3 阶）
# - **季节性堆栈**：傅里叶基
#
# <a id="basis-expansion-formula"></a>
#
# ### 基展开公式
#
# 预测通过基展开生成（第 13.2 节）：
#
# $$\hat{y} = \sum_{i=1}^{|\theta_f|} \theta_{f,i} \cdot g_{f,i}$$
#
# 在下方代码中：
# - `theta_f`（由 `self.theta_f(h)` 生成）= 学得的展开系数
# - `T_fore` / `S_fore` = 预计算的基矩阵（$g_f$ 向量）
# - `torch.einsum("bp,tp->bt", theta_f, T_fore)` = 上述加权求和
#
# 趋势项的 $g_f = [1, t, t^2, t^3]$（多项式）；季节性项的 $g_f = [\sin(2\pi ft), \cos(2\pi ft)]$（傅里叶谐波）。


# %%
class NBEATSBlock(nn.Module):
    """单个 N-BEATS 模块，共用全连接网络堆栈，并分别投影到不同基函数。"""

    def __init__(self, lookback, horizon, hidden_size, n_layers, basis_type="generic"):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.basis_type = basis_type

        # 共用的全连接网络堆栈
        layers = [nn.Linear(lookback, hidden_size), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        self.fc_stack = nn.Sequential(*layers)

        if basis_type == "trend":
            # 多项式基：系数 → 多项式求值
            self.poly_degree = 3
            self.theta_b = nn.Linear(hidden_size, self.poly_degree + 1)
            self.theta_f = nn.Linear(hidden_size, self.poly_degree + 1)
            # 预计算时间向量
            t_back = torch.linspace(0, 1, lookback).unsqueeze(0)
            t_fore = torch.linspace(0, 1, horizon).unsqueeze(0)
            self.register_buffer(
                "T_back",
                torch.stack([t_back**i for i in range(self.poly_degree + 1)], dim=-1).squeeze(0),
            )
            self.register_buffer(
                "T_fore",
                torch.stack([t_fore**i for i in range(self.poly_degree + 1)], dim=-1).squeeze(0),
            )

        elif basis_type == "seasonality":
            # 傅里叶基：系数 → 谐波求值
            self.n_harmonics = 5
            n_coeffs = 2 * self.n_harmonics
            self.theta_b = nn.Linear(hidden_size, n_coeffs)
            self.theta_f = nn.Linear(hidden_size, n_coeffs)
            # 预计算傅里叶基
            t_back = torch.linspace(0, 1, lookback).unsqueeze(0)
            t_fore = torch.linspace(0, 1, horizon).unsqueeze(0)
            freqs = torch.arange(1, self.n_harmonics + 1).float()
            self.register_buffer("S_back", self._fourier_basis(t_back, freqs))
            self.register_buffer("S_fore", self._fourier_basis(t_fore, freqs))

        else:  # 通用
            self.theta_b = nn.Linear(hidden_size, lookback)
            self.theta_f = nn.Linear(hidden_size, horizon)

    @staticmethod
    def _fourier_basis(t, freqs):
        """构造傅里叶基矩阵 [sin(2pi*f*t), cos(2pi*f*t)]。"""
        # t: (1, T), freqs: (H,) → output: (T, 2H)
        t = t.squeeze(0).unsqueeze(-1)  # (T, 1)
        angles = 2 * np.pi * t * freqs.unsqueeze(0)  # (T, H)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (T, 2H)

    def forward(self, x):
        h = self.fc_stack(x)

        if self.basis_type == "trend":
            theta_b = self.theta_b(h)  # (batch, poly_degree+1)
            theta_f = self.theta_f(h)
            backcast = torch.einsum("bp,tp->bt", theta_b, self.T_back)
            forecast = torch.einsum("bp,tp->bt", theta_f, self.T_fore)

        elif self.basis_type == "seasonality":
            theta_b = self.theta_b(h)  # (batch, 2*n_harmonics)
            theta_f = self.theta_f(h)
            backcast = torch.einsum("bh,th->bt", theta_b, self.S_back)
            forecast = torch.einsum("bh,th->bt", theta_f, self.S_fore)

        else:  # 通用
            backcast = self.theta_b(h)
            forecast = self.theta_f(h)

        return backcast, forecast


# %% [markdown]
# <a id="n-beats-model"></a>
#
# ## N-BEATS 模型
#
# 完整模型通过**双重残差**连接堆叠多个模块：每个模块处理前序模块留下的残差（输入减去回溯值）。


# %%
class NBEATS(nn.Module):
    """采用可配置堆栈（可解释或通用）的 N-BEATS。"""

    def __init__(self, lookback, horizon, hidden_size, n_blocks, n_layers, interpretable=True):
        super().__init__()
        self.blocks = nn.ModuleList()

        if interpretable:
            # 趋势堆栈 + 季节性堆栈（N-BEATS-I）
            for _ in range(n_blocks):
                self.blocks.append(NBEATSBlock(lookback, horizon, hidden_size, n_layers, "trend"))
            for _ in range(n_blocks):
                self.blocks.append(
                    NBEATSBlock(lookback, horizon, hidden_size, n_layers, "seasonality")
                )
        else:
            # 所有模块均采用通用形式（N-BEATS-G）
            for _ in range(n_blocks * 2):
                self.blocks.append(NBEATSBlock(lookback, horizon, hidden_size, n_layers, "generic"))

    def forward(self, x):
        residual = x
        forecast = torch.zeros(x.shape[0], self.blocks[0].horizon, device=x.device)

        block_forecasts = []
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast  # 双重残差：更新输入
            forecast = forecast + block_forecast  # 累加预测结果
            block_forecasts.append(block_forecast)

        return forecast, block_forecasts


# %% [markdown]
# <a id="training"></a>
#
# ## 训练


# %%
def train_nbeats(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr=1e-3):
    """使用提前停止训练 N-BEATS。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    y_tr = torch.FloatTensor(y_train).to(DEVICE)
    X_v = torch.FloatTensor(X_val).to(DEVICE)
    y_v = torch.FloatTensor(y_val).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience = 7
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            forecast, _ = model(X_tr[batch_idx])
            loss = criterion(forecast, y_tr[batch_idx])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防止梯度爆炸
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_forecast, _ = model(X_v)
            val_loss = criterion(val_forecast, y_v).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1}/{epochs}: train={epoch_loss / n_batches:.6f}, val={val_loss:.6f}"
            )

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# %% [markdown]
# <a id="fitting-the-two-variants"></a>
#
# ## 拟合两个变体
#
# 两个变体采用相同方式构建和训练，每次都在**构建前立即重新设置随机种子**。这一步容易遗漏，加入它的理由也不明显：网络初始权重来自全局随机序列，因此在另一个模型训练后再构建的模型，会从该训练结束时的序列位置开始。这样，第二个模型的初始化就取决于第一个模型在提前停止前实际训练了多少个 epoch；只要第一个模型发生变化，第二个模型的起点也会变化。每次构建前重置随机种子可以打破这种耦合，使每个变体的起点只取决于 `SEED`。
#
# 这样并不会让两个变体拥有相同的权重，在此也不可能做到：可解释变体的模块输出少量基系数，而通用变体输出完整长度的向量，因此两者的参数数量都不相同。重置种子所保证的是，初始状态由随机种子决定，而非由前一个运行决定。

# %%
set_global_seeds(SEED)
nbeats_i = NBEATS(LOOKBACK, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=True).to(DEVICE)
print(f"N-BEATS-I: {sum(p.numel() for p in nbeats_i.parameters()):,} parameters")
nbeats_i = train_nbeats(nbeats_i, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)

# %%
set_global_seeds(SEED)
nbeats_g = NBEATS(LOOKBACK, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=False).to(
    DEVICE
)
print(f"N-BEATS-G: {sum(p.numel() for p in nbeats_g.parameters()):,} parameters")
nbeats_g = train_nbeats(nbeats_g, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)

# %% [markdown]
# <a id="scoring-against-the-crudest-rule-available"></a>
#
# ## 与最简单的基准规则比较
#
# **持久性预测（Persistence）**假设明天以及预测期限内每一天的价格都等于今天的价格。它没有参数，只读取最后一个观测值。在价格序列上，这一基准也很难超越，因为价格单日变化远小于十年间的变化；灵活架构必须先胜过它，才能证明其结构带来了实际收益。
#
# 报告两项指标。均方根误差以训练窗口标准差为单位，也就是网络实际使用的尺度。第二列用每个模型的平均绝对误差除以持久性基准的误差，因此基准值为 1；高于 1 表示模型不如重复最后一个已知数值。

# %%
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

nbeats_i.eval()
nbeats_g.eval()

with torch.no_grad():
    pred_i, block_forecasts_i = nbeats_i(X_test_t)
    pred_g, _ = nbeats_g(X_test_t)

pred_i = pred_i.cpu().numpy()
pred_g = pred_g.cpu().numpy()

# %%
persistence_pred = np.repeat(X_test[:, -1:], HORIZON, axis=1)
persistence_mae = float(np.mean(np.abs(persistence_pred - y_test)))

comparison_df = pl.DataFrame(
    {
        "Model": ["Persistence", "N-BEATS-I", "N-BEATS-G"],
        "RMSE (z)": [
            float(np.sqrt(np.mean((pred - y_test) ** 2)))
            for pred in [persistence_pred, pred_i, pred_g]
        ],
        "MAE / persistence": [
            float(np.mean(np.abs(pred - y_test)) / persistence_mae)
            for pred in [persistence_pred, pred_i, pred_g]
        ],
    }
)

comparison_df

# %%
fig_benchmark = go.Figure(
    go.Bar(
        x=comparison_df["Model"].to_list(),
        y=comparison_df["MAE / persistence"].to_list(),
        marker_color=[COLORS["neutral"], COLORS["blue"], COLORS["amber"]],
        text=[f"{value:.2f}x" for value in comparison_df["MAE / persistence"]],
        textposition="outside",
    )
)
fig_benchmark.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="persistence",
    annotation_position="right",
)
fig_benchmark.update_layout(
    title="A forecast with no parameters sets the line to clear",
    xaxis_title="Forecast",
    yaxis_title="Mean absolute error relative to persistence",
    showlegend=False,
)
fig_benchmark.update_yaxes(rangemode="tozero")
show_plotly_with_alt(
    fig_benchmark,
    "A bar chart of three forecasts - persistence and the two N-BEATS variants - "
    "with each bar giving its mean absolute error as a multiple of persistence's, "
    "and a dashed line at one marking persistence itself.",
)

# %% [markdown]
# 虚线表示持久性基准，高于它的柱形表示模型不如直接预测价格不变。应结合上方的标准化尺度图来解读：待预测日期落在网络拟合范围之外，因此网络对这些日期全部进行外推；而持久性基准只是延续最后观测到的价格水平，不受该水平所在位置影响。
#
# 这项结果允许得出什么结论、又不能得出什么结论。它不能说明哪种架构普遍更擅长预测价格——此处只有一条序列、一次切分、一个预测期限，而且上文已指出这种标准化方式不适用于趋势性价格水平。它所支持的是一种比较原则：每次比较都应包含无需成本的基准，因为缺少基准时，看似合理的误差值无法解释。此处 N-BEATS 有趣之处不在于准确度，而在于下一节能够从模型中读取什么。

# %% [markdown]
# <a id="reading-the-forecast-apart"></a>
#
# ## 拆解预测结果
#
# 这正是使用受约束基函数的目的。模型预测是所有模块预测的总和；前 `N_BLOCKS` 个模块只能输出多项式，其余模块只能输出正弦波之和。分别累加两组结果，就能将预测拆分为缓慢变化的分量和重复出现的分量；两者都可以绘图观察，而不是只能面对网络层的激活值。
#
# 通用变体无法这样拆分。它的模块会输出任意向量，因此总和构成一个预测，但各部分没有特定含义。可解释配置所换来的正是这一差异，而非上方误差列中的表现。
#
# 图中只展示一个窗口。任何窗口都能说明这一机制；此处选择保留区间中部的窗口，以便明确给出日期，而不是根据图形效果挑选。

# %%
sample_idx = len(X_test) // 2
sample_date = timestamps[val_target_cutoff + sample_idx]
block_preds = [bf[sample_idx].cpu().numpy() for bf in block_forecasts_i]

    # 模块按趋势优先的顺序添加，因此拆分顺序与构建顺序一致。
trend_forecast = sum(block_preds[:N_BLOCKS])
seasonal_forecast = sum(block_preds[N_BLOCKS:])
print(f"Window forecasting the {HORIZON} days from {sample_date}")

# %% [markdown]
# 将两个分量还原到美元价格尺度时需要谨慎，因为它们含义不同。趋势分量包含价格水平，因此反标准化需要同时使用尺度和偏移量。季节性分量表示围绕该水平的偏差，其中心已是零，因此只需乘以尺度；若再加上训练均值，几美元的波动就会被抬升到 SPY 的价格水平，使面板难以辨读。

# %%
trend_denorm = trend_forecast * price_std + price_mean
seasonal_denorm = seasonal_forecast * price_std  # 以零为中心
total_denorm = pred_i[sample_idx] * price_std + price_mean
actual_denorm = y_test[sample_idx] * price_std + price_mean

x_axis = list(range(1, HORIZON + 1))

fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=["Trend Component", "Seasonality Component", "Total Forecast vs Actual"],
    shared_xaxes=True,
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(x=x_axis, y=trend_denorm, name="Trend", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=seasonal_denorm,
        name="Seasonality",
        line=dict(color=COLORS["amber"]),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=actual_denorm,
        name="Actual",
        line=dict(color=COLORS["neutral"], width=2),
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_axis,
        y=total_denorm,
        name="N-BEATS-I",
        line=dict(color=COLORS["blue"], dash="dash"),
    ),
    row=3,
    col=1,
)

fig.update_layout(
    title="N-BEATS-I exposes the trend and seasonal terms behind its forecast",
    height=650,
)
fig.update_xaxes(title_text="Forecast Step", row=3, col=1)
fig.update_yaxes(title_text="Trend contribution ($)", row=1, col=1)
fig.update_yaxes(title_text="Seasonal contribution ($)", row=2, col=1)
fig.update_yaxes(title_text="SPY price ($)", row=3, col=1)
show_plotly_with_alt(
    fig,
    "Three stacked panels over the forecast horizon in days. The top panel plots the "
    "summed trend blocks, the middle the summed seasonality blocks, and the bottom "
    "the realised prices against the model's combined forecast.",
)

# %% [markdown]
# <a id="what-the-blocks-left-behind"></a>
#
# ## 模块留下了什么
#
# 每个模块在输出预测的同时也会输出回溯值，堆栈会先将其从输入中减去，再把剩余部分交给下一个模块。逐个模块传递一个窗口并保留每步的剩余部分，可以显示这一连串减法对窗口做了什么。
#
# 看图之前需要说明剩余部分的两点性质，因为图形容易引发两种误读，而其原因都能从上方的 `forward` 方法看出。
#
# **回溯值从未按重构目标进行拟合。** 损失是*预测*的平方误差，其中没有重构项。回溯值只会通过影响后续模块收到的输入来获得梯度，因此它的作用是改善预测，而非解释输入。因此，剩余部分并不代表多项式和五个正弦波无法表示的窗口内容，而是这些为其他目的训练的特定回溯值恰好留下的结果。没有任何保证能使它很小，其中的模式也不能作为基函数有效性的证据。
#
# **最后一个模块的回溯输出头完全没有经过训练。** 沿着数据流看：第六个模块的回溯值被减入 `residual`，但最后一次迭代后的 `residual` 不会返回给任何对象，也不会被读取。它与损失之间没有计算路径，因此该输出头的权重在整个训练过程中都保持初始随机值，所做的减法也是任意的。这是仅以预测为目标来堆叠模块所带来的性质，并非此实现中的错误。因此，下图中的最后一次减法应视为噪声，而非堆栈的最终细化结果。

# %%
sample_input = torch.FloatTensor(X_test[sample_idx : sample_idx + 1]).to(DEVICE)
nbeats_i.eval()

with torch.no_grad():
    residual = sample_input.clone()
    backcasts = []
    for block in nbeats_i.blocks:
        backcast, _ = block(residual)
        backcasts.append(backcast.cpu().numpy().flatten())
        residual = residual - backcast

# 输入恢复为美元价格；剩余部分仍保留在标准化尺度上，因为它不是价格，若加上训练均值，就会被放到价格坐标轴上。
input_denorm = X_test[sample_idx] * price_std + price_mean
residual_z = residual.cpu().numpy().flatten()

x_back = list(range(LOOKBACK))

fig_bc = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=[
        "The window the stack was given",
        "What is left after each block subtracts its backcast",
    ],
    shared_xaxes=True,
    vertical_spacing=0.12,
)
fig_bc.add_trace(
    go.Scatter(x=x_back, y=input_denorm, name="Original input", line=dict(width=2)), row=1, col=1
)
fig_bc.add_trace(
    go.Scatter(x=x_back, y=residual_z, name="Final residual", line=dict(dash="dot")), row=2, col=1
)
fig_bc.update_xaxes(title_text="Day of the input window", row=2, col=1)
fig_bc.update_yaxes(title_text="SPY close ($)", row=1, col=1)
fig_bc.update_yaxes(title_text="Leftover, standardized", row=2, col=1)
fig_bc.update_layout(
    title="One window before the blocks, and what they left of it",
    height=500,
)
show_plotly_with_alt(
    fig_bc,
    "Two stacked panels sharing a horizontal axis of position within the input "
    "window. The upper panel plots the window of SPY closes the stack was given, in "
    "dollars; the lower plots what remains after every block has subtracted its "
    "backcast, on a standardized scale.",
)

# %% [markdown]
# 只从尺度和形状角度阅读两个面板。两者的纵轴不同，因此图形支持的比较是这些减法如何改变窗口，而非窗口有多少内容得到解释；最后一个回溯输出头未经训练，图中一部分内容还是随机输出头所产生的随机投影。
#
# 仍然查看该图，是为了约束对上方分解图的解读方式。趋势面板展示的是模型的趋势，具体含义由多项式约束限定：这是模块在帮助预测时*允许*表达的内容。它并不意味着 SPY 价格确实包含三次趋势和十日周期。这里的“可解释”是指输出由有名称且可绘制的部分组成，这是通用模块无法提供的；这并不表示这些部分就是市场本身的组成。

# %% [markdown]
# <a id="how-much-history-to-give-it"></a>
#
# ## 输入多少历史数据
#
# `LOOKBACK` 和 `HORIZON` 是决定问题形态的两个设置，关键在于它们的比值：模型每预测一天能使用多少天历史数据。历史太少，多项式几乎没有足够数据拟合曲率；历史太多，窗口的大部分内容与目标无关，但基函数仍会尝试拟合它们。
#
# 无法仅凭推理得出正确比值，因此需要进行测量。四种取值都在**验证窗口**上拟合并评分；验证集正是为此而保留的。此处不会触及最终保留区间，也不能触及它：如果根据该区间选择比值，后续所有数值就都成了基于同一数据作出选择后的报告。
#
# 为确保比较针对的是这个比值，有两项内容保持固定。所有候选配置的目标日期相同，因为切分边界是在价格序列上固定的，而非根据各自的序列样本数按比例确定。所有候选配置还会从最长窗口首次能够覆盖的日期开始构造训练样本，因此误差差异不会来自模型见过的样本数量不同。

# %%
lookback_values = [20, 40, 60, 120]
sweep_first_target = max(lookback_values) + HORIZON - 1
sensitivity_results = []

for lb in lookback_values:
    X_s, y_s = create_univariate_sequences(prices_norm, lb, HORIZON)
    target_start_s = np.arange(lb, len(prices) - HORIZON + 1)
    target_end_s = target_start_s + HORIZON - 1
    train_mask_s = (target_start_s >= sweep_first_target) & (target_end_s < train_target_cutoff)
    val_mask_s = (target_start_s >= train_target_cutoff) & (target_end_s < val_target_cutoff)

    set_global_seeds(SEED)
    model_s = NBEATS(lb, HORIZON, HIDDEN_SIZE, N_BLOCKS, N_LAYERS, interpretable=True).to(DEVICE)
    model_s = train_nbeats(
        model_s,
        X_s[train_mask_s],
        y_s[train_mask_s],
        X_s[val_mask_s],
        y_s[val_mask_s],
        EPOCHS,
        BATCH_SIZE,
    )

    model_s.eval()
    with torch.no_grad():
        pred_s, _ = model_s(torch.FloatTensor(X_s[val_mask_s]).to(DEVICE))
    pred_s = pred_s.cpu().numpy()
    y_s_val = y_s[val_mask_s]
    persistence_s = np.repeat(X_s[val_mask_s, -1:], HORIZON, axis=1)

    rmse_s = float(np.sqrt(np.mean((pred_s - y_s_val) ** 2)))
    mae_ratio_s = float(
        np.mean(np.abs(pred_s - y_s_val)) / np.mean(np.abs(persistence_s - y_s_val))
    )
    sensitivity_results.append(
        {
            "Lookback": lb,
            "Ratio": lb / HORIZON,
            "Validation RMSE (z)": rmse_s,
            "Validation MAE / persistence": mae_ratio_s,
        }
    )
    print(
        f"  {lb} days of history per {HORIZON}-day forecast "
        f"({lb / HORIZON:.0f} to 1), {train_mask_s.sum()} training windows: "
        f"validation RMSE {rmse_s:.4f}, {mae_ratio_s:.2f}x persistence"
    )

sensitivity_df = pl.DataFrame(sensitivity_results)

# %%
fig_sensitivity = go.Figure(
    go.Scatter(
        x=sensitivity_df["Ratio"].to_list(),
        y=sensitivity_df["Validation MAE / persistence"].to_list(),
        mode="lines+markers+text",
        line=dict(color=COLORS["blue"], width=3),
        marker=dict(size=9),
        text=[f"{value:.2f}x" for value in sensitivity_df["Validation MAE / persistence"]],
        textposition="top center",
    )
)
fig_sensitivity.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="persistence",
    annotation_position="right",
)
fig_sensitivity.update_layout(
    title="How much history per forecast day changes the error",
    xaxis_title="Days of history per forecast day",
    yaxis_title="Validation error relative to persistence",
    showlegend=False,
)
show_plotly_with_alt(
    fig_sensitivity,
    "A line with four markers, plotting validation error as a multiple of "
    "persistence against the number of history days supplied per forecast day. A "
    "dashed line at one marks persistence.",
)

# %% [markdown]
# 曲线确实会变化，这正说明比值是一个实质性设置，而非无关紧要的细节；不经测量就选定数值只是猜测。但这条曲线不是性能估计，而是对候选配置的比较，评分数据正是为比较候选配置而保留的窗口。由于共拟合了四个模型且所有得分都展示在图中，每个数值都会略显乐观。保留最终区间正是为了评估这种乐观程度，因此本节不会读取该区间。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **回溯值使模块堆栈不只是更宽的网络。** 每个模块都会先减去自己对输入的回溯，再将剩余部分传递下去，因此后续模块处理的是不同内容，而非反复拟合同一窗口。不过，这个减法只会通过它对预测的影响来训练——损失中没有重构项，而且最后一个模块的回溯值根本没有后续用途，因此会保留初始权重。在解读某个组成部分之前，应先检查它是否与损失函数相连。
# 2. **限制模块的输出形式，才能获得可解释性。** 只能输出多项式的模块产生的内容可以称为趋势，且这个名称有明确依据；可以输出任意向量的模块只会产生预测，其各部分没有独立含义。约束是一种有代价的选择，拟合此处两个变体可以看到这项代价。
# 3. **这些组成部分属于模型，而非市场。** 趋势和周期面板展示的是模块在帮助预测时被允许表达的内容，训练损失只评价预测本身。应将它们理解为输出中有名称且可绘制的部分——这是通用模块无法提供的——而不要据此断言序列由三次趋势和十日周期组成。
# 4. **对趋势性价格水平进行标准化，会使预测值超出训练范围。** Notebook 顶部的测量显示，这里的每个保留日期都高于网络拟合时的所有日期。网络在范围外外推时，只能依赖最后一层恰好具有的斜率。可以像 `03_great_debate` 中的 N-Linear 那样在窗口内归一化，也可以像本章其他部分那样预测收益率；若采用此处的设置，误差更多反映设置本身，而非架构。
# 5. **每次比较都应包含无需参数的基准。** 持久性预测没有计算成本，它能让原本难以解释的误差变成可供判断的误差。
#
# **已知局限。** 此处只有一条序列、一个预测期限、一次按时间顺序的切分和一个随机种子；除窗口比例扫描外，也未进行超参数搜索。傅里叶基在整个预测窗口中固定使用五个谐波，因此只能表示能容纳在窗口内的周期；日度股票价格也没有明显周期性可供模型发现。窗口比例扫描属于验证集证据，并带有从四个候选配置中择优所产生的乐观偏差。
#
# **下一步**：`03_great_debate` 将此类架构与一次矩阵运算即可拟合的线性基线进行比较，展示那场重新塑造领域预期的对比。
