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
# <a id="from-a-point-forecast-to-an-interval-mc-dropout-deep-ensembles-conformal"></a>
#
# # 从点预测到区间：MC Dropout、深度集成与 conformal
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本章中的每个模型都会为每只基金、每个日期返回一个数值，所有比较都根据这些数值排序。但仓位大小不能只由预测值决定：两只预期收益相同、预测置信度不同的基金，不应配置相同敞口。本 notebook 探讨网络能够如何表达其预测把握度，以及这种表达是否有意义。
#
# 整个过程分为三步，第三步最为关键。
#
# **MC Dropout**（Gal 和 Ghahramani，2016）在推理时保留 dropout，并将相同输入多次送入网络，把多次输出的离散程度视为不确定性估计。它不增加训练成本。
#
# **深度集成**（Lakshminarayanan 等，2017）训练多个网络，各成员仅在初始化和数据顺序上不同，并将成员间的分歧视为不确定性估计。每个成员都需要完整训练一次。
#
# 两种方法都能产生以收益率为单位的数值，但都无法保证区间覆盖率；这一点会在下方的实证覆盖率表中体现。**Split-conformal 校准**会把离散程度转换为带有覆盖率声明的区间——不过该设置并未完全满足其可交换性假设，因此我们会在影响结果处明确说明，而不是将它藏在脚注中。
#
# **学习目标**：
# - 实现两种方法，并准确说明各自的离散程度衡量的是什么。
# - 解读实证覆盖率表，并说明覆盖不足的区间对基于它制定的仓位规则意味着什么。
# - 应用普通和归一化两种 split-conformal 校准，并指出其中哪一种实际使用了模型的不确定性估计。
# - 指出 conformal 所需的可交换性假设，以及本 notebook 违反该假设的两个方面。
#
# **书中对应内容**：第 13 章第 13.8 节（量化预测不确定性）。
#
# **预备条件**：ETF 特征（`case_studies/etfs/`）。

# %%
"""预测不确定性：实现 MC Dropout 和深度集成以估计置信度。"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import create_sequences_multi_asset, load_dl_dataset
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时通过 COLORS 启用 ml4t Plotly 模板
    COLORS,
    show_plotly_with_alt,
    style_subplot_titles,
)

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
LOOKBACK = 60
LABEL_HORIZON = 21
HIDDEN_SIZE = 32
DROPOUT = 0.2
MC_SAMPLES = 50
N_ENSEMBLE = 5
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.001

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 数据加载
#
# 两种方法使用完全相同的数据：案例研究流程生成的 ETF 特征和远期收益标签。只加载一次数据，避免在不同 notebook 中重复加载。

# %%
mds = load_dl_dataset("etfs", max_symbols=MAX_SYMBOLS)

FEATURE_COLS = mds.feature_names[:8]
TARGET_COL = mds.label_col

df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"Target: {TARGET_COL}")
print(f"Rows after dropna: {len(df):,}")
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

# %% [markdown]
# <a id="sequence-creation-and-temporal-split"></a>
#
# ## 序列构造与时间切分
#
# 切分前有两个预处理步骤，都会影响模型看到的数据。
#
# 将 NaN 和无穷特征值替换为零。特征已经是标准化收益率，此处出现 NaN 表示序列边界处缺少观测，因此零对应标准化均值，而非编造出来的数值。另一种做法是在每只标的内部向前填充，这不会造成泄漏——它只读取此前观测值——但会把过时值当作当前值。对于历史收益特征，这相当于声称收益保持不变，而非表示未知。代码会打印替换数量，避免大量缺失悄然被忽略。
#
# 随后按照日期、再按照标的代码，将各行排为唯一的规范顺序。序列构造器会按照数据框当前顺序合并各资产，而该顺序在不同运行中并不固定；这会改变各样本进入哪个小批次，进而影响下方所有数值，即使随机种子相同也如此。

# %%
X, y, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)

n_nan = np.isnan(X).sum() + np.isinf(X).sum()

# 按日期、再按标的代码使用唯一的规范行顺序，避免小批次组成取决于序列构造器合并资产时的顺序。
sequence_order = np.lexsort((symbols.astype(str), timestamps))
X = np.nan_to_num(X[sequence_order], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
y = np.nan_to_num(y[sequence_order], nan=0.0).astype(np.float32)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]

print(f"Sequences: {X.shape[0]:,}, shape: {X.shape}")
print(f"NaN/inf values replaced with 0: {n_nan:,}")

# %% [markdown]
# <a id="splitting-by-date-with-a-gap-for-the-label-horizon"></a>
#
# ### 按日期划分，并为标签期限留出间隔
#
# 数据按日期划分，边界位于交易日的固定比例位置；每个样本根据其携带的日期归类。标签是未来 `LABEL_HORIZON` 个交易时段的收益率，因此日期距离边界不到该时段数的样本，其结果会在边界另一侧才确定；这类样本会被丢弃。
#
# 此处的间隔比前面的 notebook 更重要。验证集不仅用于提前停止训练，还是下方 conformal 区间的校准集；conformal 保证要求校准残差与测试残差可交换，而结果落在测试期间的验证样本并不满足这一条件。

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
# **横截面 IC 辅助函数**：下方所有方法均使用相同指标评分，即预测值与远期收益之间的日度 Spearman 相关系数，并在测试区间内取平均。统一定义该函数可以保证比较一致。
#
# 若模型在某个日期对所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无法计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 与 null 视为不同值，因此仅调用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者，并一并返回均值所涵盖的日期数。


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
# <a id="ridge-baseline"></a>
#
# ## Ridge 基线
#
# 两种不确定性方法都需要一个点预测基线作为比较对象。我们只拟合一次 Ridge，并在后续分析中重复使用。

# %%
X_train_flat = X_train.reshape(len(X_train), -1)
X_val_flat = X_val.reshape(len(X_val), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_ridge = ridge.predict(X_test_scaled)

ridge_mse = np.mean((y_ridge - y_test) ** 2)
ridge_result = cross_sectional_ic_mean(y_test, y_ridge, test_dates, test_symbols)
ridge_ic = ridge_result["ic"]

print(f"Ridge baseline - MSE: {ridge_mse:.6f}, IC: {ridge_ic:+.4f}")
print(f"IC defined on {ridge_result['n_defined']} of {ridge_result['n_total']} test dates")

# %% [markdown]
# ---
# <a id="part-a-monte-carlo-dropout"></a>
#
# ## A 部分：蒙特卡洛 Dropout
#
# MC Dropout 将 dropout 视为近似贝叶斯推断。通过在**测试时保持 dropout 激活**并执行多次前向传播，可以得到一组预测值，并用其离散程度估计模型不确定性。
#
# Gal 和 Ghahramani（2016）的核心观点是：在每个权重层之前应用 dropout 的神经网络，在数学上等价于深度高斯过程的一种近似。

# %% [markdown]
# <a id="lstm-with-mc-dropout"></a>
#
# ### 使用 MC Dropout 的 LSTM
#
# 该模型在两个位置使用 dropout：
# 1. LSTM 层之间（通过 `dropout` 参数）。
# 2. 输出头之前（显式使用 `nn.Dropout`）。
#
# 推理时，调用 `model.train()` 使两处 dropout 都保持激活状态，然后执行 `MC_SAMPLES` 次前向传播以生成预测分布。


# %%
class LSTMWithDropout(nn.Module):
    """带 dropout 的 LSTM，推理时保持 dropout 激活以进行 MC 估计。"""

    def __init__(self, input_size, hidden_size=32, n_layers=2, dropout=0.2):
        super().__init__()
        self.dropout_rate = dropout
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.head(lstm_out[:, -1, :]).squeeze(-1)


# %% [markdown]
# <a id="training"></a>
#
# ### 训练


# %%
def train_lstm(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_v: np.ndarray,
    y_v: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
) -> float:
    """使用小批次 SGD 和提前停止训练 LSTM，并返回最佳验证损失。"""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_v_t = torch.FloatTensor(X_v).to(DEVICE)
    y_v_t = torch.FloatTensor(y_v).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr_t))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            preds = model(X_tr_t[batch_idx])
            loss = criterion(preds, y_tr_t[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = torch.cat(
                [model(X_v_t[i : i + batch_size]) for i in range(0, len(X_v_t), batch_size)]
            )
            val_loss = criterion(val_preds, y_v_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: val_loss={val_loss:.6f}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_loss


# %%
mc_model = LSTMWithDropout(
    input_size=len(FEATURE_COLS),
    hidden_size=HIDDEN_SIZE,
    n_layers=2,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in mc_model.parameters())
print(f"MC Dropout LSTM parameters: {n_params:,}")

mc_val_loss = train_lstm(mc_model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE)
print(f"Best validation loss: {mc_val_loss:.6f}")

# %% [markdown]
# <a id="mc-inference"></a>
#
# ### MC 推理
#
# 关键步骤是切换到 `model.train()` 以保持 dropout 激活，再执行 `MC_SAMPLES` 次随机前向传播。每次传播都会抽取不同的神经元子集，近似从模型权重的后验分布中取样。

# %%
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

mc_model.train()  # 保持 dropout 激活
mc_preds = np.zeros((MC_SAMPLES, len(X_test)))

with torch.no_grad():
    for i in range(MC_SAMPLES):
        batches = [
            mc_model(X_test_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_test_t), BATCH_SIZE)
        ]
        mc_preds[i] = np.concatenate(batches)

mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0)

mc_mse = np.mean((mc_mean - y_test) ** 2)
mc_result = cross_sectional_ic_mean(y_test, mc_mean, test_dates, test_symbols)
mc_ic = mc_result["ic"]

print(f"MC Dropout ({MC_SAMPLES} samples) - MSE: {mc_mse:.6f}, IC: {mc_ic:+.4f}")
print(f"IC defined on {mc_result['n_defined']} of {mc_result['n_total']} test dates")
print(f"Mean uncertainty (std): {mc_std.mean():.6f}")
print(f"Ridge baseline IC for reference: {ridge_ic:+.4f}")

# %% [markdown]
# **解读**：对 `MC_SAMPLES` 次随机前向传播取平均，即得到上方的 MC Dropout 点估计。两层 LSTM 在 `DROPOUT` 比例下会产生高度相关的前向传播，因此所得分布的绝对离散程度较小——应将打印的平均标准差与数据部分打印的标签标准差比较。在该面板上，MC 均值与 Ridge 基线孰高孰低会随运行变化；但 dropout 离散程度相对于收益尺度的大小并不会变化。下方的校准检查关注的是后一个现象。

# %% [markdown]
# <a id="calibration-helper"></a>
#
# ### 校准辅助函数
#
# MC Dropout 和深度集成都需要相同的校准诊断：按不确定性的四分位数对预测分组，并检查误差是否随不确定性变化。我们将其提取为可复用函数。


# %%
def compute_calibration_table(std: np.ndarray, abs_error: np.ndarray) -> tuple[pl.DataFrame, float]:
    """按四分位组计算不确定性校准，并返回（表格、Spearman 相关系数）。"""
    quartile_bounds = np.percentile(std, [25, 50, 75])
    bins = np.digitize(std, quartile_bounds)
    labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]

    rows = []
    for i in range(4):
        mask = bins == i
        if mask.sum() > 0:
            rows.append(
                {
                    "Quartile": labels[i],
                    "Mean Std": round(float(std[mask].mean()), 6),
                    "Mean |Error|": round(float(abs_error[mask].mean()), 6),
                    "Samples": int(mask.sum()),
                }
            )

    corr, _ = spearmanr(std, abs_error)
    table = pl.DataFrame(rows)
    return table, float(corr)


# %% [markdown]
# <a id="calibration-analysis"></a>
#
# ### 校准分析
#
# 不确定性校准良好意味着：当模型表示“我对此预测不确定”时，实际误差也应相应更大。我们按不确定性的四分位数对预测分组，并检查误差是否随不确定性变化。

# %%
mc_abs_error = np.abs(mc_mean - y_test)
mc_cal_table, unc_err_corr_mc = compute_calibration_table(mc_std, mc_abs_error)

print(f"MC Dropout - Uncertainty-Error correlation (Spearman): {unc_err_corr_mc:+.3f}")
mc_cal_table

# %% [markdown]
# **解读**：上方打印的 Spearman 相关系数是主要校准诊断——它检验模型预测标准差能否对绝对误差进行排序。四分位表将同一问题具体化：从低标准差四分位组（Q1）到高标准差四分位组（Q4），平均 |误差| 是否单调上升？由于 dropout 仅在两层 LSTM 中激活，标准差的绝对跨度较小；此处相关性接近零，意味着该小幅变化几乎不能说明哪些预测会出错。表中从 Q1 到 Q4 的 |误差| 梯度，是这一诊断的直观体现。

# %% [markdown]
# <a id="mc-dropout-visualization"></a>
#
# ### MC Dropout 可视化

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Uncertainty vs Absolute Error",
        "Confidence Interval (100-sample slice)",
    ),
    horizontal_spacing=0.15,
)

# 散点图：不确定性与误差的关系（通过子采样提升可读性）
n_scatter = min(2000, len(mc_std))
idx = np.random.choice(len(mc_std), n_scatter, replace=False)
fig.add_trace(
    go.Scattergl(
        x=mc_std[idx],
        y=mc_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3),
        name="Predictions",
    ),
    row=1,
    col=1,
)
fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=1)
fig.update_yaxes(title_text="Absolute Error", row=1, col=1)

# 时间片段：100 个测试点及其置信区间
slice_idx = slice(0, 100)
x_range = np.arange(100)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=mc_mean[slice_idx],
        mode="lines",
        name="MC Mean",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=np.concatenate([x_range, x_range[::-1]]),
        y=np.concatenate(
            [
                mc_mean[slice_idx] + 2 * mc_std[slice_idx],
                (mc_mean[slice_idx] - 2 * mc_std[slice_idx])[::-1],
            ]
        ),
        fill="toself",
        fillcolor=COLORS["blue_light"],
        line=dict(width=0),
        name="95% CI",
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=y_test[slice_idx],
        mode="markers",
        marker=dict(size=3, color=COLORS["copper"]),
        name="Actual",
    ),
    row=1,
    col=2,
)
fig.update_xaxes(title_text="Test Sample Index", row=1, col=2)
fig.update_yaxes(title_text="Forward Return", row=1, col=2)
fig.update_layout(
    height=400,
    title_text="MC Dropout: predicted spread against error, and against the return scale",
    showlegend=True,
)
style_subplot_titles(fig)
show_plotly_with_alt(
    fig,
    "Two panels. The left scatters absolute prediction error against the predicted "
    "standard deviation, one point per test example. The right plots 100 consecutive "
    "test points: the MC Dropout mean as a line, a shaded 95 percent band around it, "
    "and the actual forward returns as markers. The band is far narrower than the "
    "scatter of actual returns around it.",
)

# %% [markdown]
# ---
# <a id="part-b-deep-ensembles"></a>
#
# ## B 部分：深度集成
#
# 深度集成会独立初始化并训练 $M$ 个模型，将成员间的分歧用作不确定性估计。与在单个模型内部近似权重不确定性的 MC Dropout 不同，集成捕捉的是不同损失曲线极小值所形成的**函数多样性**。

# %% [markdown]
# <a id="ensemble-member-architecture"></a>
#
# ### 集成成员架构
#
# 每个成员使用的 LSTM 比 MC Dropout 版本更简单：仅在 LSTM 层内部使用 dropout，不额外设置 dropout 输出头。多样性来自随机初始化，而非随机正则化。


# %%
class LSTMRegressor(nn.Module):
    """供集成成员使用的标准 LSTM 回归器。"""

    def __init__(self, input_size, hidden_size=32, n_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.head(lstm_out[:, -1, :]).squeeze(-1)


# %% [markdown]
# <a id="training-ensemble-members"></a>
#
# ### 训练集成成员
#
# 每个成员使用不同的随机种子初始化权重。训练流程完全相同，只有初始状态不同。


# %%
def train_member(
    seed: int,
    member_id: int,
) -> nn.Module:
    """使用给定随机种子训练单个集成成员。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LSTMRegressor(
        input_size=len(FEATURE_COLS),
        hidden_size=HIDDEN_SIZE,
        n_layers=2,
        dropout=0.1,
    ).to(DEVICE)

    val_loss = train_lstm(model, X_train, y_train, X_val, y_val, EPOCHS, LR, BATCH_SIZE)
    print(f"  Member {member_id}: val_loss={val_loss:.6f}")
    return model


# %%
print(f"Training {N_ENSEMBLE} ensemble members...")
ensemble = []
for m in range(N_ENSEMBLE):
    seed = SEED + m * 1000
    member = train_member(seed, m)
    ensemble.append(member)

print(f"\nTrained {len(ensemble)} members successfully")

# %% [markdown]
# <a id="ensemble-predictions"></a>
#
# ### 集成预测
#
# 每个成员分别产生点预测。集成均值作为预测结果；集成标准差作为不确定性估计。

# %%
member_preds = np.zeros((N_ENSEMBLE, len(X_test)))

for i, model in enumerate(ensemble):
    model.eval()
    with torch.no_grad():
        batches = [
            model(X_test_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_test_t), BATCH_SIZE)
        ]
        member_preds[i] = np.concatenate(batches)

ens_mean = member_preds.mean(axis=0)
ens_std = member_preds.std(axis=0)

ens_mse = np.mean((ens_mean - y_test) ** 2)
ens_result = cross_sectional_ic_mean(y_test, ens_mean, test_dates, test_symbols)
ens_ic = ens_result["ic"]

print(f"Deep Ensemble ({N_ENSEMBLE} members) - MSE: {ens_mse:.6f}, IC: {ens_ic:+.4f}")
print(f"IC defined on {ens_result['n_defined']} of {ens_result['n_total']} test dates")
print(f"Mean uncertainty (std): {ens_std.mean():.6f}")

# 报告各成员 IC 作为参考
for i in range(N_ENSEMBLE):
    m_ic = cross_sectional_ic_mean(y_test, member_preds[i], test_dates, test_symbols)["ic"]
    print(f"  Member {i} IC: {m_ic:+.4f}")

# %% [markdown]
# **解读**：上方打印的成员 IC 用于比较各成员对基金排序的表现；集成均值的 IC 与成员分布范围的对照，则用于判断平均操作带来了多少帮助——当成员的误差能够部分抵消时，平均操作才会有益。
#
# 但这并不能说明不确定性估计是否有效。IC 是秩统计量，因此两个成员的得分可能相同，预测幅度却大不相同。集成不确定性由 `ens_std` 表示，即各成员在每个样本上的预测标准差；上方打印了其均值，下方则绘制其直方图。该数值是否包含有效信息，是校准问题，应由不确定性与误差诊断回答，而非由 IC 的分散程度判断。

# %% [markdown]
# <a id="calibration-analysis-1"></a>
#
# ### 校准分析

# %%
ens_abs_error = np.abs(ens_mean - y_test)
ens_cal_table, unc_err_corr_ens = compute_calibration_table(ens_std, ens_abs_error)

print(f"Deep Ensemble - Uncertainty-Error correlation (Spearman): {unc_err_corr_ens:+.3f}")
print(f"  vs MC Dropout above: {unc_err_corr_mc:+.3f}")
ens_cal_table

# %% [markdown]
# **解读**：上方并列打印了两个相关系数，应将它们放在一起阅读。预期集成相关性更高的理由是：集成成员经过独立优化，可能收敛到不同位置；而 MC Dropout 从同一个已训练模型中抽取子网络，变化来源更有限。本次运行会显示这一预期是否成立。
#
# 这两个数值都不是校准保证。预测离散程度与绝对误差之间的秩相关系数，说明排序中包含一些信息；但它不能说明给定宽度的区间是否如其声明的那样频繁覆盖实际结果。这由覆盖率表衡量，也是 split-conformal 部分要处理的问题。

# %% [markdown]
# <a id="epistemic-vs-aleatoric-decomposition"></a>
#
# ### 认知不确定性与偶然不确定性的分解
#
# 深度集成可以自然地将总预测不确定性分解为两个组成部分：
#
# $$\underbrace{\text{Var}[\hat{y}]}_{\text{total}} = \underbrace{\text{Var}_{\theta}[\mathbb{E}[y \mid x, \theta]]}_{\text{epistemic}} + \underbrace{\mathbb{E}_{\theta}[\text{Var}[y \mid x, \theta]]}_{\text{aleatoric}}$$
#
# - **认知不确定性**（模型不确定性）：集成成员预测均值的方差。可通过增加数据减少——成员之间存在分歧，是因为它们根据有限数据学到了不同函数。
# - **偶然不确定性**（数据不确定性）：各成员内部方差的平均值。不可约——它来自数据生成过程中的固有噪声。
#
# 对于使用 MSE 损失的回归任务（不包含成员级方差预测头），我们以集成成员间的分歧近似认知不确定性；偶然不确定性则需要异方差输出才能估计。

# %%
# 认知不确定性：成员均值之间的方差（可估计的部分）
epistemic = ens_std**2

# 预测值的总方差
total_var = member_preds.var(axis=0)

print(f"Mean epistemic variance: {epistemic.mean():.8f}")
print(f"Mean total variance:     {total_var.mean():.8f}")

# %% [markdown]
# **注意**：若没有异方差输出头（即每个成员同时预测 $\mu$ 和 $\sigma^2$），总方差就等于认知不确定性。生产模型会为每个成员增加方差预测头，以区分偶然噪声——数据生成过程中不可约的不确定性。完整的方差分解公式见第 13.8 节。

# %% [markdown]
# <a id="ensemble-member-agreement-visualization"></a>
#
# ### 集成成员一致性可视化

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Member Predictions (50-sample slice)",
        "Ensemble Uncertainty Distribution",
    ),
    horizontal_spacing=0.15,
)

# 集成成员预测切片
slice_range = np.arange(50)
for i in range(N_ENSEMBLE):
    fig.add_trace(
        go.Scatter(
            x=slice_range,
            y=member_preds[i, :50],
            mode="lines",
            name=f"Member {i}",
            opacity=0.5,
            line=dict(width=1),
        ),
        row=1,
        col=1,
    )

fig.add_trace(
    go.Scatter(
        x=slice_range,
        y=ens_mean[:50],
        mode="lines",
        name="Ensemble Mean",
        line=dict(color=COLORS["slate"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=slice_range,
        y=y_test[:50],
        mode="markers",
        name="Actual",
        marker=dict(size=4, color=COLORS["copper"]),
    ),
    row=1,
    col=1,
)
fig.update_xaxes(title_text="Test Sample Index", row=1, col=1)
fig.update_yaxes(title_text="Forward Return", row=1, col=1)

# 不确定性分布
fig.add_trace(
    go.Histogram(
        x=ens_std, nbinsx=40, name="Ensemble Std", marker_color=COLORS["blue"], showlegend=False
    ),
    row=1,
    col=2,
)
fig.update_xaxes(title_text="Ensemble Std Dev", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
fig.update_layout(
    height=400,
    title_text="Individual ensemble members, and the distribution of their disagreement",
)
style_subplot_titles(fig)
show_plotly_with_alt(
    fig,
    "Two panels. The left plots each ensemble member's predictions over a slice of "
    "test points, with the ensemble mean drawn over them. The right is a histogram of "
    "the per-example standard deviation across members.",
)

# %% [markdown]
# ---
# <a id="part-c-mc-dropout-vs-deep-ensembles"></a>
#
# ## C 部分：MC Dropout 与深度集成比较
#
# 现在，我们在同一测试集上直接比较两种不确定性方法，并同时纳入不提供不确定性估计的 Ridge 基线。

# %%
results = pl.DataFrame(
    {
        "Method": ["Ridge (baseline)", "MC Dropout", "Deep Ensemble"],
        "MSE": [ridge_mse, mc_mse, ens_mse],
        "Spearman IC": [ridge_ic, mc_ic, ens_ic],
        "Mean Uncertainty": [float("nan"), mc_std.mean(), ens_std.mean()],
        "Unc-Error Corr": [float("nan"), unc_err_corr_mc, unc_err_corr_ens],
        "Forward Passes": [1, MC_SAMPLES, N_ENSEMBLE],
    }
)
results

# %% [markdown]
# <a id="side-by-side-calibration"></a>
#
# ### 并列比较校准结果

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "MC Dropout: Uncertainty vs Error",
        "Deep Ensemble: Uncertainty vs Error",
    ),
    horizontal_spacing=0.15,
)

n_scatter = min(2000, len(mc_std))
idx = np.random.choice(len(mc_std), n_scatter, replace=False)

fig.add_trace(
    go.Scattergl(
        x=mc_std[idx],
        y=mc_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3, color=COLORS["blue"]),
        name="MC Dropout",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scattergl(
        x=ens_std[idx],
        y=ens_abs_error[idx],
        mode="markers",
        marker=dict(size=2, opacity=0.3, color=COLORS["amber"]),
        name="Deep Ensemble",
    ),
    row=1,
    col=2,
)

fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=1)
fig.update_xaxes(title_text="Predicted Uncertainty (std)", row=1, col=2)
fig.update_yaxes(title_text="Absolute Error", row=1, col=1)
fig.update_yaxes(title_text="Absolute Error", row=1, col=2)
fig.update_layout(
    height=400,
    title_text="Predicted uncertainty against absolute error, for both methods",
)
style_subplot_titles(fig)
show_plotly_with_alt(
    fig,
    "Two scatter panels on matching axes, absolute error against predicted standard "
    "deviation. The left panel is MC Dropout, the right the deep ensemble. The "
    "horizontal spread of each cloud shows how much uncertainty each method reports.",
)

# %% [markdown]
# <a id="coverage-probability"></a>
#
# ### 覆盖概率
#
# 另一项校准诊断是：实际值中有多少比例落在预测置信区间内？对于两种方法，我们都使用高斯假设（$\mu \pm z_\alpha \cdot \sigma$），在下方所列的 `nominal_levels` 上计算实证覆盖率。

# %%
nominal_levels = [0.50, 0.80, 0.95]
coverage_rows = []

for level in nominal_levels:
    z = norm.ppf(0.5 + level / 2)

# MC Dropout 覆盖率
    mc_lower = mc_mean - z * mc_std
    mc_upper = mc_mean + z * mc_std
    mc_cov = np.mean((y_test >= mc_lower) & (y_test <= mc_upper))

# 深度集成覆盖率
    ens_lower = ens_mean - z * ens_std
    ens_upper = ens_mean + z * ens_std
    ens_cov = np.mean((y_test >= ens_lower) & (y_test <= ens_upper))

    coverage_rows.append(
        {
            "Nominal": f"{level:.0%}",
            "MC Dropout": f"{mc_cov:.1%}",
            "Deep Ensemble": f"{ens_cov:.1%}",
        }
    )

coverage_df = pl.DataFrame(coverage_rows)
coverage_df

# %% [markdown]
# **解读**：在高斯假设下，两种方法都严重低估了不确定性。dropout 离散程度的绝对值极小，因此 MC Dropout 区间几乎没有宽度，基本无法覆盖实际收益率。集成表现更好——其成员确实存在分歧——但在所有名义水平上，所得区间仍然窄得多。重复运行中这一模式保持一致：若没有事后校准，原始 LSTM 不确定性估计**无法用于风险管理**。下一节将使用 split-conformal 预测，把这些原始离散程度转换为具有可控实证覆盖率的区间。

# %% [markdown]
# <a id="split-conformal-calibration"></a>
#
# ### Split-Conformal 校准
#
# Split-conformal 预测（Vovk 等）可以将任意点预测器转换为无分布假设的区间估计器：若验证残差与测试残差可交换，则有限样本下生成的测试区间具有至少 $1-\alpha$ 的边际覆盖率。
#
# 我们在保留的验证集上实现两个变体：
#
# - **普通 conformal**：$q_\alpha = \mathrm{Quantile}_{1-\alpha}\big(|y_{\text{val}} - \hat\mu_{\text{val}}|\big)$，
#   测试区间为 $[\hat\mu_{\text{test}} - q_\alpha,\ \hat\mu_{\text{test}} + q_\alpha]$。
#   所有测试点的区间宽度相同。
# - **归一化（局部自适应）conformal**：$q_\alpha = \mathrm{Quantile}_{1-\alpha}\big(|y_{\text{val}} - \hat\mu_{\text{val}}| / \hat\sigma_{\text{val}}\big)$，
#   测试区间为 $[\hat\mu_{\text{test}} - q_\alpha\,\hat\sigma_{\text{test}},\ \hat\mu_{\text{test}} + q_\alpha\,\hat\sigma_{\text{test}}]$。
#   区间宽度随模型自身的不确定性估计变化，因此若 $\hat\sigma$ 校准良好，模型有把握时区间就会更窄。
#
# 我们需要 MC Dropout 和集成模型的验证集预测值，因此会在验证集切分上重新运行推理。
#
# **此处无法严格保证覆盖率的两个原因。** 二者都与可交换性有关，而可交换性是 split-conformal 的唯一假设。
#
# 第一，校准集与提前停止使用的是同一数据集。下方分位数来自 `train_lstm` 用于提前停止的同一个 `X_val` 切分，因此模型经过选择，恰好倾向于使这些残差较小。这会使 $|y_{\text{val}} - \hat\mu_{\text{val}}|$ 偏低，并让区间略显乐观。生产流程会在训练前划出第三个专用校准集；本 notebook 为了保留单一训练/验证/测试划分，重复使用验证集。
#
# 第二，标签彼此重叠。一个 `LABEL_HORIZON` 时段的远期收益率与相邻标签共享日期，因此同一数据分区内的残差高度相关，而非可交换样本；每个分位数背后的有效样本量远低于行数。上方的切分会清理边界，避免校准残差在测试区间内才确定，但无法消除各分区内部的依赖性。
#
# 因此，下方覆盖率应解读为这些区间在该测试集上实际达到的表现，而非它们在有限样本下的覆盖保证。

# %%
X_val_t = torch.FloatTensor(X_val).to(DEVICE)

mc_model.train()  # 在 MC 推理期间保持 dropout 激活
mc_preds_val = np.zeros((MC_SAMPLES, len(X_val)))

with torch.no_grad():
    for i in range(MC_SAMPLES):
        batches = [
            mc_model(X_val_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_val_t), BATCH_SIZE)
        ]
        mc_preds_val[i] = np.concatenate(batches)

mc_mean_val = mc_preds_val.mean(axis=0)
mc_std_val = mc_preds_val.std(axis=0)
mc_resid_val = np.abs(mc_mean_val - y_val)

member_preds_val = np.zeros((N_ENSEMBLE, len(X_val)))
for i, model in enumerate(ensemble):
    model.eval()
    with torch.no_grad():
        batches = [
            model(X_val_t[j : j + BATCH_SIZE]).cpu().numpy()
            for j in range(0, len(X_val_t), BATCH_SIZE)
        ]
        member_preds_val[i] = np.concatenate(batches)

ens_mean_val = member_preds_val.mean(axis=0)
ens_std_val = member_preds_val.std(axis=0)
ens_resid_val = np.abs(ens_mean_val - y_val)

print(
    f"Val residuals - MC: mean |error| = {mc_resid_val.mean():.5f}, "
    f"Ensemble: mean |error| = {ens_resid_val.mean():.5f}"
)


# %% [markdown]
# <a id="calibration-plain-and-normalized-conformal-quantiles"></a>
#
# #### 校准：普通和归一化 conformal 分位数
#
# 当模型在验证集上报告的预测标准差接近零时，`eps` 用于避免归一化变体出现除以零。


# %%
def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """计算 |y − μ| 的有限样本 (1-α)·(n+1)/n 分位数，即 split-conformal 区间宽度。"""
    n = len(residuals)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    k = min(k, n)
    return float(np.sort(residuals)[k - 1])


EPS = 1e-8
nominal_levels_conf = [0.50, 0.80, 0.95]
conf_rows = []

# 归一化 conformal 对 sigma 的常数倍缩放不变，因此它与普通 conformal 的差异取决于 sigma 的变化幅度，而非 sigma 的数值大小。解读区间宽度前，先打印其变化幅度及 sigma 接近 EPS 的程度。
for _name, _sd in [("MC Dropout", mc_std_val), ("Deep Ensemble", ens_std_val)]:
    print(
        f"{_name} validation sigma: mean {_sd.mean():.3e}, "
        f"coefficient of variation {_sd.std() / _sd.mean():.3f}, "
        f"minimum {_sd.min():.3e} (EPS is {EPS:.0e})"
    )

for level in nominal_levels_conf:
    alpha = 1 - level

    # 普通 conformal：宽度固定的区间
    q_mc_plain = conformal_quantile(mc_resid_val, alpha)
    q_ens_plain = conformal_quantile(ens_resid_val, alpha)

    mc_cov_plain = np.mean((y_test >= mc_mean - q_mc_plain) & (y_test <= mc_mean + q_mc_plain))
    ens_cov_plain = np.mean((y_test >= ens_mean - q_ens_plain) & (y_test <= ens_mean + q_ens_plain))

    # 归一化 conformal：区间宽度随预测标准差变化
    q_mc_norm = conformal_quantile(mc_resid_val / (mc_std_val + EPS), alpha)
    q_ens_norm = conformal_quantile(ens_resid_val / (ens_std_val + EPS), alpha)

    mc_lo = mc_mean - q_mc_norm * mc_std
    mc_hi = mc_mean + q_mc_norm * mc_std
    ens_lo = ens_mean - q_ens_norm * ens_std
    ens_hi = ens_mean + q_ens_norm * ens_std

    mc_cov_norm = np.mean((y_test >= mc_lo) & (y_test <= mc_hi))
    ens_cov_norm = np.mean((y_test >= ens_lo) & (y_test <= ens_hi))

    mc_width_norm = float((mc_hi - mc_lo).mean())
    ens_width_norm = float((ens_hi - ens_lo).mean())

    conf_rows.append(
        {
            "Nominal": f"{level:.0%}",
            "MC plain cov": f"{mc_cov_plain:.1%}",
            "MC plain width": f"{2 * q_mc_plain:.5f}",
            "MC norm cov": f"{mc_cov_norm:.1%}",
            "MC norm width": f"{mc_width_norm:.5f}",
            "Ens plain cov": f"{ens_cov_plain:.1%}",
            "Ens plain width": f"{2 * q_ens_plain:.5f}",
            "Ens norm cov": f"{ens_cov_norm:.1%}",
            "Ens norm width": f"{ens_width_norm:.5f}",
        }
    )

conformal_df = pl.DataFrame(conf_rows)
conformal_df

# %% [markdown]
# **如何解读表格。** 将实证覆盖率列与名义水平比较，并在相同名义水平下比较两个变体。
#
# 普通变体完全不使用 $\hat\sigma$：它对保留集上的绝对残差计算分位数，并为每个测试点赋予相同半宽。因此，它的覆盖率反映的是校准流程，而非任一不确定性方法。归一化变体在计算分位数前先将每个残差除以模型自身的 $\hat\sigma$，测试时再乘回来；这是本 notebook 中 MC Dropout 或集成模型的离散程度唯一发挥作用的地方。
#
# $\hat\sigma$ 较小本身并不是问题。将每个 $\hat\sigma$ 乘以常数，会使分位数除以该常数，再在区间宽度中乘回来，因此区间保持不变——归一化变体具有尺度不变性，标准差为 $10^{-5}$ 和 $10^{-1}$ 的方法处于同等条件。若 $\hat\sigma$ 完全恒定，则会得到与普通变体相同的区间宽度。
#
# 决定结果的是 $\hat\sigma$ 的变化幅度，以及它是否在误差较大之处发生变化。首先应查看上方打印的变异系数。若 $\hat\sigma$ 几乎不变，归一化变体的行为就与普通 conformal 相同。若 $\hat\sigma$ 虽有变化，却与误差无关，区间宽度仍会重新分配——部分测试点区间变窄，另一些则变宽——但这种分配依据的不是模型实际出错的位置。边际覆盖率仍然成立，因为分位数正是为达到该覆盖率而选择的；退化的是*逐点覆盖率*，而基于这些区间制定仓位的规则会依赖这一性质。表中的区间宽度和覆盖率才是证据，而非 $\hat\sigma$ 的大小。
#
# 当 $\hat\sigma$ 接近 `EPS` 时，上述尺度不变性会在数值下限处失效。打印的最小值可以说明是否出现这种情况。
#
# 边际覆盖率保证不依赖于数据分布（Vovk 等，2005），但并非没有假设：它要求校准残差与测试残差可交换，而校准集上方的两个段落已经说明，此处并不满足该条件。

# %% [markdown]
# <a id="uncertainty-based-prediction-filtering"></a>
#
# ### 基于不确定性的预测筛选
#
# 实际用途是：移除不确定性最高的预测后，预测质量是否会提升？我们剔除不确定性最高的四分位组，并将筛选子集上的 IC 与完整测试集进行比较。

# %%
q75_mc = np.percentile(mc_std, 75)
q75_ens = np.percentile(ens_std, 75)

mc_keep = mc_std <= q75_mc
ens_keep = ens_std <= q75_ens

mc_full_result = cross_sectional_ic_mean(y_test, mc_mean, test_dates, test_symbols)
mc_filtered_result = cross_sectional_ic_mean(
    y_test[mc_keep], mc_mean[mc_keep], test_dates[mc_keep], test_symbols[mc_keep]
)
ens_full_result = cross_sectional_ic_mean(y_test, ens_mean, test_dates, test_symbols)
ens_filtered_result = cross_sectional_ic_mean(
    y_test[ens_keep], ens_mean[ens_keep], test_dates[ens_keep], test_symbols[ens_keep]
)

mc_ic_full, ens_ic_full = mc_full_result["ic"], ens_full_result["ic"]
mc_ic_filtered, ens_ic_filtered = mc_filtered_result["ic"], ens_filtered_result["ic"]
print(
    f"Dates the IC is defined on - MC {mc_full_result['n_defined']} full, "
    f"{mc_filtered_result['n_defined']} filtered; ensemble "
    f"{ens_full_result['n_defined']} full, {ens_filtered_result['n_defined']} filtered"
)

filter_rows = [
    {
        "Method": "MC Dropout",
        "IC (full)": f"{mc_ic_full:+.4f}",
        "IC (filtered Q1-Q3)": f"{mc_ic_filtered:+.4f}",
        "Samples removed": f"{(~mc_keep).sum():,}",
    },
    {
        "Method": "Deep Ensemble",
        "IC (full)": f"{ens_ic_full:+.4f}",
        "IC (filtered Q1-Q3)": f"{ens_ic_filtered:+.4f}",
        "Samples removed": f"{(~ens_keep).sum():,}",
    },
]

filter_df = pl.DataFrame(filter_rows)
filter_df

# %% [markdown]
# **解读**：上面的筛选表回答了一个具体问题：剔除不确定性最高的四分之一后，IC 会提高吗？对校准良好的方法，预期答案是肯定的。不过在当前信噪比下，重跑得到的变化方向和幅度都可能不同。反复运行仍能观察到的是不确定性与误差之间的相关关系：与 MC Dropout 各次采样的离散程度相比，集成成员间的分歧更可靠地反映了预测误差。第 19 章的仓位管理可以利用这一排序，使敞口与集成不确定性成反比。依据来自不确定性与误差的相关关系。

# %% [markdown]
# <a id="where-this-connects"></a>
#
# ### 相关内容
#
# - **通用框架**见第 11.5 节“量化预测不确定性”，其中除介绍此处使用的无分布假设区间构造外，还介绍分类任务的校准方法——Platt 缩放和等距回归。
# - **Conformal 资产配置**是这些区间宽度的实际用途。`case_studies/utils/allocation.py` 中的 `conformal_weighted` 资产配置器会读取由 `case_studies/utils/conformal.py` 生成的逐预测宽度：采用与本节相同的构造，但基于注册表中存储的预测结果按标的和折分层，而非只使用单次切分。
# - **基于不确定性估计进行仓位管理**属于第 17 章的内容，其中资产配置器会将分数转换为权重；第 19.7 节“无泄漏的自适应风险控制”则讨论时序问题——若敞口规则读取了由未来信息计算出的量，缺陷就与使用泄漏特征相同。
# - **封装其他架构**：这里的方法并非 LSTM 专属。`01_core_architectures` 和 `04_transformers` 都使用 dropout，也可以采用同样的集成方式。`09_foundation_models` 中的基础模型更难处理，因为其校准依赖无法检查的预训练分布。
# - **保存集成成员**：对每个成员调用 `torch.save(model.state_dict(), path)` 保存，并在对应架构中重新加载。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **MC Dropout 成本低**：对一个训练完成的模型运行 $T$ 次前向传播即可。无需额外训练，只需在推理时通过 `model.train()` 保持 dropout 激活。
#
# 2. **深度集成需要训练 $M$ 次，换来函数多样性。** 成员只在初始化和数据顺序上有所不同，因此它们之间的分歧衡量了拟合结果的不确定程度。成员分歧是否比 dropout 离散程度更能跟踪误差，已通过上方两个散点面板和旁边打印的相关系数进行了测量；应依据测量结果判断，而非预设优劣。
#
# 3. **离散程度经过校准后才能成为区间。** 两种方法都能产生与标签同单位的数值，但都不能直接保证覆盖率。实证覆盖率表展示了这一差距，也是本节引入 conformal 方法的原因。
#
# 4. **Split-conformal 能将离散程度转换为覆盖率声明，但依赖一项假设。** 使用保留残差进行校准，要求这些残差与测试残差可交换。此处有两方面不满足该条件：校准分区同时用于提前停止；相互重叠的远期收益标签使各数据分区内部的残差存在依赖。测得的覆盖率仅表示这些区间实际达到的结果，并非它们得到保证的结果。
#
# 5. **归一化变体才真正用上了不确定性估计。** 普通 conformal 为所有测试点设置相同宽度，完全不需要 $\hat\sigma$。只有归一化变体使用模型自身的离散程度，因此比较这两个变体才能判断 MC Dropout 或集成是否提供了超出常数区间的额外信息。
#
# 6. **分离偶然不确定性与认知不确定性需要不同的预测头。** 若要将数据噪声与模型不确定性分开，输出层需同时预测 $\mu$ 和 $\sigma^2$；此处两种方法都没有这样的预测头，因此下方的分解受到点预测头表达能力的限制。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序的切分、一个标签预测期限、一个随机种子和一种架构；校准集与提前停止集也是同一数据集。每个覆盖率数值都只是一次测试集测量，而非保证。
#
# **下一步**：`11_library_landscape` 将这些架构接入预测程序库提供的接口，使得替换模型不再需要重写流程。
