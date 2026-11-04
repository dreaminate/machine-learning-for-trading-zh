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
# <a id="transformer-architectures-for-time-series"></a>
#
# # 时间序列的 Transformer 架构
#
# **Docker 镜像**：`ml4t-gpu`
#
# `03_great_debate` 测量发现，打乱每个输入窗口中的日期后，Transformer 的预测几乎不变，而线性模型的预测变化幅度甚至超过其自身大小——在该测试集上，Transformer 并未利用时间顺序。注意力机制会比较每个 token 与其他所有 token，且本身没有顺序概念，因此 token *是什么*决定了注意力能够发现什么。基础设计将一天作为一个 token，使注意力需要关联 60 个几乎可以互换的标量。
#
# 这里的两种架构都通过改变 token 的定义来回应这一问题。**PatchTST** 将一小段连续日期作为一个 token，使每个 token 携带一段局部形态，而非单个数值。**iTransformer** 则更进一步，将一个特征的完整历史作为一个 token，使注意力在完整变量之间建立关系，时间顺序也位于 token 内部，而非 token 之间。它们都不是规模更大的 Transformer，而是对“应当比较什么”给出的不同答案。
#
# **学习目标**：
# - 对每次输入的一个特征构建基于 patch 的 Transformer，并说明窗口变长时 patch 如何降低注意力计算成本。
# - 构建以特征为 token 的倒置 Transformer，并解释为何它不需要位置编码，而基础设计需要。
# - 将两种模型与基于相同展平窗口的 Ridge 回归和零预测进行比较，从而依据模型相对于无信息基线的差异来解读架构之间的差异。
# - 按注意力头阅读注意力矩阵，并说明矩阵能够或不能够证明哪些输入重要。
#
# **书中对应内容**：第 13 章第 13.5 节（现代 Transformer 变体）。PatchTST：Nie 等（2023）；iTransformer：Liu 等（2024）。
#
# **预备条件**：`03_great_debate`；`case_studies/etfs/` 中的 ETF 特征。

# %%
"""比较 PatchTST 与 iTransformer 在 ETF 收益率上的表现。"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from dl_sequences import (
    create_sequences_multi_asset,
    load_dl_dataset,
)
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from case_studies.config.patchtst.patchtst import PatchTST
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
PATCH_SIZE = 6
D_MODEL = 32
N_HEADS = 2
N_LAYERS = 2
DROPOUT = 0.1
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.0005
LABEL_HORIZON = 21

# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 这是本章第一个使用 ETF **案例研究**而非原始价格的 notebook：数据包括动量特征面板和远期收益标签，由 `case_studies/etfs/` 中的流程生成，并与第 11、12 章中针对相同目标拟合表格模型的 notebook 共用。使用这套数据，就可以将此处的比较与那些结果对照。
#
# 八个特征是从一周到一年的不同期限的历史收益率。它们正是 Transformer 试图建立彼此关系的那类输入，这也是倒置设计能够应用于此的原因——token 必须是值得相互比较的对象，而“这只基金过去 252 天的动量”正是这样的对象。标签是未来 21 天收益率，因此这是一个以日频网格计算的月度期限问题。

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

df = mds.dataset.drop_nulls(subset=FEATURE_COLS + [TARGET_COL])
print(f"Features: {FEATURE_COLS}")
print(f"Target: {TARGET_COL}")
print(f"Rows after dropna: {len(df):,}")

# %% [markdown]
# <a id="what-is-in-the-panel"></a>
#
# ### 面板包含什么
#
# 每只基金在每个日期占一行，因此在拟合之前需要了解面板的两个范围：历史延伸到何时，以及每个日期有多少只基金有报价。后者会变化——基金会上市——这在此处很重要，因为排序指标按每个日期实际存在的基金计算。六只基金和九十只基金的日期对平均值贡献相同，而仅基于六只基金计算的秩相关系数要嘈杂得多。
#
# 表格列出了每个输入特征对应的交易日预测期限及覆盖范围，以及标签的分布跨度。不同期限从一周到一年，都基于同一窗口；这让注意力机制能够建立特征之间的关系。

# %%
horizon_days = {c: int(c.removeprefix("ret_").removesuffix("d")) for c in FEATURE_COLS}
profile = pl.DataFrame(
    {
        "Feature": FEATURE_COLS,
        "Trailing horizon (days)": [horizon_days[c] for c in FEATURE_COLS],
        "Standard deviation": [round(float(df[c].std()), 4) for c in FEATURE_COLS],
    }
)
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
profile

# %% [markdown]
# <a id="sequence-creation"></a>
#
# ## 序列构造
#
# 两种模型都接收标准的 `(batch, lookback, n_features)` 张量。PatchTST 会在内部完成 patch 化——包括重叠步幅、通道独立嵌入和 RevIN——无需预先构造 patch 输入。iTransformer 则转置同一张量，将每个特征作为一个 token。

# %%
X_reg, y_reg, timestamps, symbols = create_sequences_multi_asset(
    df,
    FEATURE_COLS,
    TARGET_COL,
    LOOKBACK,
    timestamp_col=mds.date_col,
    symbol_col=mds.entity_cols[0],
)
sequence_order = np.lexsort((symbols.astype(str), timestamps))
X_reg = np.nan_to_num(X_reg[sequence_order], nan=0.0, posinf=0.0, neginf=0.0)
y_reg = np.nan_to_num(y_reg[sequence_order], nan=0.0)
timestamps = timestamps[sequence_order]
symbols = symbols[sequence_order]
print(f"Sequences: {X_reg.shape}")

# %% [markdown]
# 数据按**日期**划分，边界位于交易日的固定比例位置；每个样本根据其携带的日期归类。标签是未来 21 天收益率，因此若样本距某个边界不足 `LABEL_HORIZON` 天，标签就会在边界另一侧确定；这类样本会被丢弃。输入窗口仍可以回溯到边界之前，而且理应如此——在决策时，模型可以使用所有过去信息。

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

X_train, y_train = X_reg[train_mask], y_reg[train_mask]
X_val, y_val = X_reg[val_mask], y_reg[val_mask]
X_test, y_test = X_reg[test_mask], y_reg[test_mask]
test_dates, test_symbols = timestamps[test_mask], symbols[test_mask]

print(f"Train: {len(y_train):,}, Val: {len(y_val):,}, Test: {len(y_test):,}")
print(
    f"Purged {LABEL_HORIZON} target dates before each boundary: "
    f"validation starts {train_end_date}, test starts {val_end_date}"
)


# %% [markdown]
# <a id="scoring-the-information-coefficient"></a>
#
# ### 评分：信息系数
#
# 所有模型都采用相同的评分方式。对每个日期，先按预测值对基金排序，再按实际收益率排序，然后计算两组排名的相关性——即 Spearman 秩相关系数，并对日期取平均。它衡量排序是否有用，而横截面策略正是依据排序采取行动。这与预测收益率数值是否接近是不同的问题，后者由平方误差衡量。下方会同时报告两项指标，因为模型可能在一项上表现好、在另一项上表现差。
#
# 辅助函数接收一维数组，使 Transformer 和 Ridge 基线经过完全相同的评分流程。
#
# 若模型对某个日期的所有基金都预测同一数值，该日期的 IC 就没有定义：预测排名全部并列，无从计算相关性。程序库会对这类日期返回 `NaN`，而 polars 将 `NaN` 和 null 视为不同值，因此仅使用 `drop_nulls` 会保留前者，其中一个就会令整个均值变成 `NaN`。此处会同时过滤二者；下表还会报告各均值涵盖的日期数，使经常产生并列排名的模型能够显现，而非被仅在幸存日期上计算的平均值掩盖。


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
# 标签是未来 21 个交易日收益率，因此日期距边界不足 21 个交易日的样本，其结果会落在边界另一侧。这些样本会被丢弃（上方打印的 purging 数量），避免训练标签在验证集所评估的日期才确定。输入窗口仍可以回溯到边界之前，而且理应如此：在决策时，模型可以使用所有过去数据。
#
# 一次按时间顺序切分只是简化处理。第 6 章介绍了得到部署估计所需的扩展式 walk-forward 流程。

# %% [markdown]
# ## PatchTST
#
# 论文中的 PatchTST 有三项必须保留的结构特性，否则模型就会失去其区别于通用 token Transformer 的结构：
#
# 1. **通道独立的 patch 化。** 每个特征通道都作为独立单变量序列处理，并使用共享的 Transformer 权重。编码器内部不混合不同通道。这是核心正则化方式。
# 2. **重叠 patch。** 步幅小于 patch 长度（通常为 `stride = patch_len / 2`），因此相邻 patch 会共享时间步。这能保留跨越 patch 边界的局部时间上下文。
# 3. **RevIN（可逆实例归一化）。** 在主干网络之前，移除每个样本、每个通道的均值和标准差，并在预测头之后加回，使模型能够适应分布变化。
#
# 我们直接使用论文作者的参考实现（`case_studies.config.patchtst.PatchTST`），并通过一个轻量的标量回归头连接起来。这与案例研究流程保持一致，因此本章和第 13.9 节的发现基于同一模型。


# %% [markdown]
# ## iTransformer
#
# 关于 token 定义的另一种答案是：将整个**特征**作为一个 token，而非一天或一段日期。八个动量预测期限中的每一个都成为一个 token，携带其完整的 `LOOKBACK` 天历史；注意力机制随后在不同预测期限之间建立联系，而非在不同时间点之间建立联系。
#
# 这一选择带来两个结果。它无需位置编码，因为特征没有自然顺序可供编码——时间顺序位于 token 内部，由将历史映射为向量的投影层处理。注意力现在只有八个 token，而非 60 个，因此注意力矩阵小得多，也更容易解释，因为每一行和每一列都对应读者能识别的特征。


# %%
class iTransformer(nn.Module):
    """配备标量回归适配头、适用于教学规模的 iTransformer。"""

    def __init__(self, lookback, n_features, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.n_features = n_features
        # 每个特征的完整历史构成一个变量 token。论文有意省略位置嵌入：时间顺序保存在该投影层的神经元中，而非 token 的顺序中。
        self.input_proj = nn.Linear(lookback, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.token_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.feature_head = nn.Linear(n_features, 1)

    def forward(self, x):
        # x: (batch, lookback, n_features)
        means = x.mean(dim=1, keepdim=True).detach()
        variances = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - means) / torch.sqrt(variances + 1e-5)
        x = x.permute(0, 2, 1)  # (batch, n_features, lookback)
        x = self.input_proj(x)  # (batch, n_features, d_model)
        x = self.encoder(x)
        per_feature = self.token_head(x).squeeze(-1)
        return self.feature_head(per_feature).squeeze(-1)


# %% [markdown]
# <a id="training"></a>
#
# ## 训练
#
# 分块执行验证集前向传播，避免一次处理整个验证张量时 full-channel PatchTST 特别容易发生 OOM；测试阶段也会复用同一辅助函数。


# %%
def _chunked_forward(model, X_t, batch_size):
    """按批次将 `X_t` 输入 `model`，并拼接模型输出。"""
    out = []
    for i in range(0, len(X_t), batch_size):
        out.append(model(X_t[i : i + batch_size]))
    return torch.cat(out, dim=0)


# %% [markdown]
# <a id="training-loop"></a>
#
# ### 训练循环
#
# 使用 AdamW、余弦调度和梯度裁剪。验证损失连续五个 epoch 未改善时提前停止，并在返回前恢复评分最低 epoch 的权重。训练结束后释放 GPU 内存，避免下一个模型的内存分配叠加在已失效张量上。


# %%
def train_model(model, X_tr, y_tr, X_v, y_v, epochs, batch_size, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_v_t = torch.FloatTensor(X_v).to(DEVICE)
    y_v_t = torch.FloatTensor(y_v).to(DEVICE)
    best_val, best_state, patience_counter = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr_t))
        epoch_loss, n_seen = 0.0, 0
        for i in range(0, len(indices), batch_size):
            idx = indices[i : i + batch_size]
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
            n_seen += len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(_chunked_forward(model, X_v_t, batch_size), y_v_t).item()
        avg_train = epoch_loss / n_seen
        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val, patience_counter = val_loss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}: train={avg_train:.6f}, val={val_loss:.6f}")
        if patience_counter >= 5:
            break
    if best_state:
        model.load_state_dict(best_state)
    del X_tr_t, y_tr_t, X_v_t, y_v_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, history


# %% [markdown]
# <a id="train-patchtst"></a>
#
# ## 训练 PatchTST

# %%
set_global_seeds(SEED)
patchtst = PatchTST(
    n_features=len(FEATURE_COLS),
    lookback=LOOKBACK,
    patch_size=PATCH_SIZE,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    revin=True,
).to(DEVICE)
n_params = sum(p.numel() for p in patchtst.parameters())
print(f"PatchTST: lookback={LOOKBACK}, patch_size={PATCH_SIZE}, stride={PATCH_SIZE // 2}")
print(f"Parameters: {n_params:,}")

patchtst, hist_patch = train_model(patchtst, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE, LR)

# %% [markdown]
# <a id="train-itransformer"></a>
#
# ## 训练 iTransformer

# %%
print(f"\niTransformer: {len(FEATURE_COLS)} feature tokens, lookback={LOOKBACK}")

set_global_seeds(SEED)
itrans = iTransformer(LOOKBACK, len(FEATURE_COLS), D_MODEL, N_HEADS, N_LAYERS, DROPOUT).to(DEVICE)
n_params_i = sum(p.numel() for p in itrans.parameters())
print(f"Parameters: {n_params_i:,}")

itrans, hist_itrans = train_model(itrans, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE, LR)

# %% [markdown]
# <a id="training-convergence"></a>
#
# ### 训练收敛情况
#
# 比较验证损失曲线可以看出各架构从相同数据中学习的速度。PatchTST 将完整回看窗口压缩为 patch 序列，这种较短的序列长度可能影响收敛速度。

# %%
fig = go.Figure()
for name, hist in [("PatchTST", hist_patch), ("iTransformer", hist_itrans)]:
    fig.add_trace(
        go.Scatter(
            y=hist["val_loss"], mode="lines", name=f"{name} ({len(hist['val_loss'])} epochs)"
        )
    )

fig.update_layout(
    title="Validation error per epoch, with early stopping deciding the length",
    xaxis_title="Epoch",
    yaxis_title="Mean squared error on the validation windows",
)
show_plotly_with_alt(
    fig,
    "Two lines, one per architecture, plotting validation mean squared error against "
    "training epoch. Each line ends where early stopping halted that architecture, so "
    "the lines are of different lengths and the legend names each one's epoch count.",
)

# %% [markdown]
# <a id="evaluation"></a>
#
# ## 评估
#
# 我们将两个 Transformer 变体与 Ridge 回归基线进行比较；该基线会将回看窗口展平为一个特征向量。

# %%
# Transformer 预测
patchtst.eval()
itrans.eval()


def _predict_chunked(model, X, batch_size=BATCH_SIZE):
    """供测试阶段评估器使用的 `_chunked_forward` NumPy 数组版本。"""
    model.eval()
    X_t = torch.FloatTensor(X).to(DEVICE)
    with torch.no_grad():
        pred = _chunked_forward(model, X_t, batch_size).cpu().numpy()
    del X_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred


pred_patch = _predict_chunked(patchtst, X_test)
pred_itrans = _predict_chunked(itrans, X_test)

# %% [markdown]
# Ridge 基线将每个窗口展平为一个长向量，并拟合一个带惩罚项的线性映射。Ridge 通过对系数大小施加惩罚，将系数向零收缩，因此对每个输入的尺度敏感。流程会先进行标准化：标准化参数只根据训练输入拟合，再原样应用于保留数据，不会让任何测试统计量进入变换过程。

# %%
X_flat_train = X_train.reshape(len(X_train), -1)
X_flat_test = X_test.reshape(len(X_test), -1)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
ridge.fit(X_flat_train, y_train)
pred_ridge = ridge.predict(X_flat_test)

# %%
# 计算指标
results = {}
for name, pred in [("PatchTST", pred_patch), ("iTransformer", pred_itrans), ("Ridge", pred_ridge)]:
    mse = np.mean((pred - y_test) ** 2)
    ic = cross_sectional_ic_mean(y_test, pred, test_dates, test_symbols)
    results[name] = {"mse": mse, **ic}

zero_mse = float(np.mean(y_test**2))
for result in results.values():
    result["mse_ratio"] = result["mse"] / zero_mse

summary_df = pl.DataFrame(
    [
        {
            "Model": name,
            "Mean daily rank IC": round(r["ic"], 4),
            "Dates IC defined on": f"{r['n_defined']} of {r['n_total']}",
            "Test MSE": round(float(r["mse"]), 6),
            "MSE / zero forecast": round(float(r["mse_ratio"]), 3),
        }
        for name, r in results.items()
    ]
)
summary_df

# %% [markdown]
# **解读**：横截面 IC 衡量模型在每个决策日期对 ETF 排序是否准确；MSE 衡量收益率数值的校准程度。因此两个面板的结果可能不一致。应将这次经过 purge 的单次切分视为架构演示，而非架构排名。权威比较见第 13.9 节的 walk-forward 评估。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Cross-sectional rank skill", "Squared error versus zero return"),
)
bar_palette = {
    "PatchTST": COLORS["blue"],
    "iTransformer": COLORS["amber"],
    "Ridge": COLORS["slate"],
}
for name, r in results.items():
    fig.add_trace(
        go.Bar(
            x=[name],
            y=[r["ic"]],
            name=name,
            marker_color=bar_palette.get(name, COLORS["blue"]),
            text=[f"{r['ic']:.3f}"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[name],
            y=[r["mse_ratio"]],
            marker_color=bar_palette.get(name, COLORS["blue"]),
            text=[f"{r['mse_ratio']:.2f}x"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    title="Ranking skill and calibration are scored separately",
)
fig.update_yaxes(title_text="Mean daily Spearman IC", row=1, col=1)
fig.update_yaxes(title_text="Test MSE relative to zero forecast", row=1, col=2)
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
show_plotly_with_alt(
    fig,
    "Two bar charts over PatchTST, iTransformer and the ridge baseline. The left gives "
    "each one's mean daily cross-sectional rank correlation with a line at zero; the "
    "right gives its test mean squared error as a multiple of the zero forecast's, "
    "with a dotted line at one.",
)

# %% [markdown]
# 两个面板分别回答两个问题，结论可能不一致：在每个日期正确排列基金，与预测出正确的收益率水平并非同一项成就；模型将预测值向零收缩，可能改善其中一项，却对另一项毫无帮助。
#
# Ridge 回归才是重要的参照模型。它接收完全相同的窗口，将其展平为一个长向量，并拟合一个带惩罚项的线性映射——没有注意力、patch 或 token。两个 Transformer 无论做了什么不同，都必须体现在与 Ridge 的差异上，而不只是彼此之间的差异。右侧面板中的零预测对误差列起到相同的参照作用。

# %% [markdown]
# <a id="what-the-itransformers-attention-looks-like"></a>
#
# ### iTransformer 的注意力矩阵
#
# 由于这里的 token 是一个完整特征，注意力矩阵也按特征排列：第 $i$ 行、第 $j$ 列表示模型生成特征 $i$ 的输出时赋予特征 $j$ 的权重。每一行经过 softmax，因此行和为 1；参考值不是零，而是 $1/N$——若某一行不偏好任何列，它就会赋予每列的权重。下方热力图以百分点表示各权重与这一均匀参考值的差距。
#
# **每个注意力头对应一个矩阵。** 一个包含 `N_HEADS` 个头的层会计算相应数量的独立注意力模式，并拼接各头的输出；PyTorch 在 `need_weights=True` 时*默认*返回各头的平均值。该平均矩阵并不代表任何一个头的实际行为：如果两个头分别关注特征集合中互补的两半，它们的平均结果会比任一头都更平坦；因此，即使没有任何一个头呈现均匀分布，头间平均矩阵仍可能接近均匀。`average_attn_weights=False` 会分别返回各个头，这也是此处的绘制方式。

# %% [markdown]
# 传给编码器的是模型实际看到的输入：先进行实例归一化，再转置以将特征变成 token，随后进行投影。这些层的 `norm_first` 设为 False，因此 `self_attn` 接收未归一化的投影结果，单元格也据此传入输入。

# %%
itrans.eval()
sample_idx = np.linspace(0, len(X_test) - 1, num=min(512, len(X_test)), dtype=int)
X_sample = torch.FloatTensor(X_test[sample_idx]).to(DEVICE)
with torch.no_grad():
    means = X_sample.mean(dim=1, keepdim=True)
    variances = X_sample.var(dim=1, keepdim=True, unbiased=False)
    x_normalized = (X_sample - means) / torch.sqrt(variances + 1e-5)
    x_proj = itrans.input_proj(x_normalized.permute(0, 2, 1))
    first_layer = itrans.encoder.layers[0]
    _, attn = first_layer.self_attn(
        x_proj, x_proj, x_proj, need_weights=True, average_attn_weights=False
    )
# (batch, heads, features, features) → 仅对抽取的窗口取平均。
per_head_attn = attn.mean(dim=0).cpu().numpy()
uniform_attention = 1 / len(FEATURE_COLS)
head_deviation_pp = 100 * (per_head_attn - uniform_attention)
span = float(np.max(np.abs(head_deviation_pp)))
print(
    f"{head_deviation_pp.shape[0]} heads, {len(FEATURE_COLS)} feature tokens; "
    f"uniform weight is {100 * uniform_attention:.1f}%"
)

# %%
fig = make_subplots(
    rows=1,
    cols=head_deviation_pp.shape[0],
    subplot_titles=[f"Head {h + 1}" for h in range(head_deviation_pp.shape[0])],
    shared_yaxes=True,
)
for h in range(head_deviation_pp.shape[0]):
    fig.add_trace(
        go.Heatmap(
            z=head_deviation_pp[h],
            x=FEATURE_COLS,
            y=FEATURE_COLS,
            zmid=0,
            zmin=-span,
            zmax=span,
            colorscale=[
                [0, COLORS["negative"]],
                [0.5, COLORS["silver"]],
                [1, COLORS["positive"]],
            ],
            showscale=h == head_deviation_pp.shape[0] - 1,
            colorbar_title="Deviation<br>from uniform<br>(pp)",
            hovertemplate=(
                "Query: %{y}<br>Key: %{x}<br>Deviation from uniform: %{z:.2f} pp<extra></extra>"
            ),
        ),
        row=1,
        col=h + 1,
    )
fig.update_layout(
    title="Each head's attention over the momentum horizons, against uniform",
    height=460,
)
fig.update_xaxes(title_text="Key feature")
fig.update_yaxes(title_text="Query feature", row=1, col=1)
show_plotly_with_alt(
    fig,
    "One heatmap per attention head of the iTransformer's first encoder layer, on a "
    "shared colour scale. Each cell is how far that query-key feature pair's attention "
    "weight sits from the uniform weight, in percentage points, with the momentum "
    "horizons on both axes.",
)

# %% [markdown]
# 应分别查看各个头并比较其模式，结论只限于这些模式。若不同头将权重集中在不同特征对上，说明它们关注的内容不同；若某个头接近均匀分布，则说明它将权重平均分配到各 token 上。这些都是对当前窗口上这些矩阵的观察，不能据此判断各头对模型输出的贡献。
#
# 看到两个相似矩阵时，容易认为其中一个头是冗余的，但不能据此得出这个结论：每个头都会将注意力权重作用于其**各自**学得的值投影，因此两个具有相同注意力模式的头仍可能向输出中写入互补内容。要证明某个头贡献很小，需要移除该头并测量预测变化；本 notebook 并未进行此项检验。
#
# 还需注意三项局限。这里展示的是两层编码器的**第一层**，并非模型对特征的整体处理情况。矩阵对抽取的留出窗口取了平均，因此同一个头在不同市场条件下行为不同时，此处只体现其平均行为。注意力权重也不等同于重要性：某个特征即使获得很少注意力，仍可能通过绕过注意力模块的残差路径主导输出。因此，这些矩阵只描述一次内部计算，不能作为因果或非因果的特征重要性排名。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **token 的定义决定了注意力能做什么。** 自注意力在 token 之间建立关系，除 token 本身携带的信息外没有顺序概念。因此，基础设计将一天作为一个 token，就给注意力提供了 60 个可互换的标量。Patch 化将局部形态放进 token；倒置设计则将完整变量放进一个 token。两种架构都源于这一个设计选择，而非单纯扩大模型规模。
# 2. **patch 化会按 patch 尺寸的平方降低注意力成本。** 注意力计算量相对于 token 数量为 $O(L^2)$；若窗口长度为 $L$，每个 token 覆盖 `PATCH_SIZE` 天，计算量就会降为 $O((L/P)^2)$。这使长窗口变得可行，也是优先尝试 patch 化而非缩短窗口的原因。
# 3. **倒置设计无需位置编码，这是设计结果而非节省。** 它以特征作为 token，而特征没有自然顺序可供编码；时间顺序位于 token 内部，由投影处理。在判断模型如何处理位置信息之前，先弄清设计中的 token 是什么。
# 4. **逐头阅读注意力矩阵，并将其视为一种描述。** PyTorch 默认会对各头取平均，而平均矩阵并非任何一个头的实际行为。即使逐头查看，注意力权重也不等同于重要性——残差路径会绕过注意力模块——因此这些矩阵描述的是一次内部计算，而不是哪些输入发挥了作用。
# 5. **分别评估排序和校准，并将二者都与非 Transformer 模型比较。** 基于相同展平窗口的 Ridge 回归，才能判断这种架构是否带来实际收益；仅比较两个 Transformer 无法回答这一问题。
#
# **已知局限。** 此处只有一个 ETF 面板的一次按时间顺序切分、一个标签预测期限和一个随机种子；两种模型均采用教学级尺寸，几分钟即可训练完成，也都不是论文使用的规模。这里不会对架构进行排名；相同模型家族在多个案例研究中的 walk-forward 比较见 `12_case_study_insights`。注意力输出取自两层编码器的第一层，并对抽取的留出窗口求了平均。
#
# **下一步**：`05_tcn` 完全舍弃注意力机制，改用扩张因果卷积获得较长的感受野。
