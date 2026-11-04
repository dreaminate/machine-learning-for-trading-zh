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
# <a id="vlstm-variable-selection--lstm-for-end-to-end-portfolio-learning"></a>
#
# # VLSTM：用于端到端组合学习的变量选择与 LSTM
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 notebook 使用 PyTorch/CUDA 训练模型。也可以在 CPU 上运行，
# > 但训练可能会很慢。若需使用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 17_portfolio_construction/12_vlstm_portfolio.py
# > ```
#
# 本 notebook 在 LSTM 编码器前加入 TFT 风格的变量选择模块。
#
# **学习目标**：
# - 构建 TFT 风格的门控残差网络（GRN）和变量选择网络（VSN）。
# - 将 VSN 接在 LSTM 前，构成 VLSTM 编码器。
# - 通过 tanh 输出标量信号 $p_{i,t} \in (-1,1)$，并将其转换为波动率目标多空头寸。
# - 基于实际组合收益，使用考虑成本的汇总 Sharpe 损失进行训练。
# - 将 VLSTM 与普通 LSTM 基线（`11_dl_portfolio_allocation`）及启发式配置方法进行比较。
#
# **书中对应内容**：第17章第17.8节（用于组合构建的深度学习）
#
# **前置条件**：`11_dl_portfolio_allocation`

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""采用 TFT 风格变量选择和波动率目标的 VLSTM 配置器。"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 0 表示使用完整 ETF 投资范围。
MAX_SYMBOLS = 0
N_EPOCHS = 200
SEQ_LEN = 63  # 回看约3个月，与 notebook 11 一致。
D_MODEL = 32  # GRN / VSN 隐藏维度。
SEED = 42
LSTM_HIDDEN = 64
DROPOUT = 0.0  # 要精确计算汇总损失的两轮梯度，必须确定性地重新计算各数据块。
LR = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 32
VOL_TARGET_ANN = 0.15  # 组合目标年化波动率。
VOL_LOOKBACK = 63  # 估计各资产波动率所用的滚动窗口。
TURNOVER_COST_BPS = 5.0  # 损失函数中的单边成本（基点）。
COST_WEIGHT = 1.0  # 损失函数中换手惩罚的缩放系数。


# %% [markdown]
# <a id="determinism"></a>
#
# ### 确定性
#
# 只有固定所有随机来源，相同代码运行两次才会得到相同权重。`set_global_seeds` 会固定 Python、NumPy 和 Torch 的随机状态；下方的 cuDNN 设置和 cuBLAS 工作区变量用于固定 GPU 内核，否则内核会按运行耗时选择算法，导致不同运行之间的结果变化。出于同样原因，Dropout 设为0：汇总损失会在第二轮计算中重新计算每个数据块，若使用随机层，两轮计算结果就会不一致。

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# %% [markdown]
# <a id="2-data-etf-universe"></a>
#
# ## 2. 数据：ETF 投资范围
#
# 使用与 `11_dl_portfolio_allocation` 相同的投资范围，从而在相同测试期内对架构进行同口径比较。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]
UNIVERSE = [*US_EQUITY, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]

# %%
etf_data = load_etfs()
prices = (
    etf_data.filter(pl.col("symbol").is_in(UNIVERSE))
    .select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
prices = prices[[c for c in UNIVERSE if c in prices.columns]]
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
prices = prices.ffill()
prices = prices.dropna()
UNIVERSE = list(prices.columns)
N_ASSETS = len(UNIVERSE)

print(f"Price panel: {prices.shape[0]} dates × {N_ASSETS} assets")
print(f"Date range:  {prices.index[0]:%Y-%m-%d} → {prices.index[-1]:%Y-%m-%d}")

# %% [markdown]
# <a id="3-feature-engineering-and-volatility-estimate"></a>
#
# ## 3. 特征工程与波动率估计
#
# 为保证与 notebook 11 同口径比较，特征与其一致：多周期收益和21日实现波动率。波动率目标层使用更长的滚动估计，并将其用于头寸规模计算，而非作为模型输入。

# %%
returns = prices.pct_change(fill_method=None).fillna(0.0)

HORIZONS = [1, 5, 21, 63]
features_list = [(prices / prices.shift(h) - 1.0).fillna(0.0).values for h in HORIZONS]
features_list.append(returns.rolling(21, min_periods=5).std().fillna(0.0).values)
features = np.stack(features_list, axis=-1).astype(np.float32)
N_FEATURES = features.shape[-1]

# 头寸层使用的波动率估计（用于波动率目标）。
vol_estimate_frame = returns.rolling(VOL_LOOKBACK, min_periods=21).std().ffill()
assert not vol_estimate_frame.iloc[SEQ_LEN - 1 : -1].isna().any().any()
vol_estimate = vol_estimate_frame.fillna(0.0).clip(lower=1e-4).values.astype(np.float32)

fwd_returns = returns.shift(-1).fillna(0.0).values.astype(np.float32)

print(f"Feature tensor: {features.shape} (T, N, F)")
print(f"Vol estimate:   {vol_estimate.shape}")

# %% [markdown]
# <a id="4-train--validation--test-split"></a>
#
# ## 4. 训练集 / 验证集 / 测试集划分
#
# 向前滚动划分：60/20/20。划分规则与 notebook 11 相同。

# %%
dates = prices.index
n_dates = len(dates)
train_end = int(n_dates * 0.6)
val_end = int(n_dates * 0.8)

print(f"Train: {dates[0]:%Y-%m-%d} → {dates[train_end - 1]:%Y-%m-%d} ({train_end} days)")
print(
    f"Val:   {dates[train_end]:%Y-%m-%d} → {dates[val_end - 1]:%Y-%m-%d} ({val_end - train_end} days)"
)
print(
    f"Test decisions: {dates[val_end]:%Y-%m-%d} → {dates[-2]:%Y-%m-%d} "
    f"({n_dates - val_end - 1} days)"
)
print(f"Last realized-return date: {dates[-1]:%Y-%m-%d} (not a decision origin)")

# %% [markdown]
# <a id="5-dataset"></a>
#
# ## 5. 数据集
#
# 每个样本包含一个特征历史窗口和且仅有一个远期收益终点。验证集和测试集窗口可以使用此前的特征历史，但参与评分的标签严格限制在各自的数据分区内。


# %%
class VLSTMDataset(Dataset):
    """每个样本包含一个特征历史窗口和一个决策终点。"""

    def __init__(self, features, fwd_ret, vol_est, start_idx, end_idx, seq_len):
        self.features = features
        self.fwd_ret = fwd_ret
        self.vol_est = vol_est
        self.seq_len = seq_len
        self.indices = np.arange(
            max(start_idx, seq_len - 1),
            min(end_idx, len(features) - 1),
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        sl = slice(t - self.seq_len + 1, t + 1)
        return (
            torch.from_numpy(self.features[sl]),
            torch.from_numpy(self.fwd_ret[t]),
            torch.from_numpy(self.vol_est[t]),
        )


# %% [markdown]
# 创建终点互不重叠的数据集和按时间顺序排列的数据加载器。


# %%
train_ds = VLSTMDataset(features, fwd_returns, vol_estimate, 0, train_end, SEQ_LEN)
val_ds = VLSTMDataset(features, fwd_returns, vol_estimate, train_end, val_end, SEQ_LEN)
test_ds = VLSTMDataset(features, fwd_returns, vol_estimate, val_end, n_dates, SEQ_LEN)

print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
assert dates[train_end - 1] < dates[train_end] <= dates[val_end - 1] < dates[val_end]
assert train_ds.indices[-1] == train_end - 1
assert val_ds.indices[0] == train_end and val_ds.indices[-1] == val_end - 1
assert test_ds.indices[0] == val_end and test_ds.indices[-1] == n_dates - 2
assert len(set(train_ds.indices) & set(val_ds.indices)) == 0
assert len(set(val_ds.indices) & set(test_ds.indices)) == 0

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-gated-residual-network-grn"></a>
#
# ## 6. 门控残差网络（GRN）
#
# GRN 是 TFT 的基本模块（Lim 等，2021）。它先进行非线性变换，再由 GLU 门控，并通过带 LayerNorm 的残差连接包裹：
#
# $$\eta_2 = W_2 \cdot \text{ELU}(W_1 x + b_1) + b_2, \quad \text{GRN}(x) = \text{LayerNorm}(x + \text{GLU}(\eta_2)).$$
#
# GLU 门控让网络能够抑制贡献主要是噪声的特征；这在多数输入预测能力较弱的金融场景中至关重要。


# %%
class GatedResidualNetwork(nn.Module):
    """TFT 风格的门控残差网络，可选择使用跳跃投影。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.skip = nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(output_dim, 2 * output_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip(x)
        h = F.elu(self.dense1(x))
        h = self.dense2(h)
        h = self.dropout(h)
        a, b = self.gate(h).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return self.norm(skip + gated)


# %% [markdown]
# <a id="7-variable-selection-network-vsn"></a>
#
# ## 7. 变量选择网络（VSN）
#
# 对每个（资产、时间）位置，VSN 将每个标量特征分别通过其专属 GRN 映射为 $d$ 维嵌入；再根据展平后的特征向量计算 softmax 选择权重，并返回按选择权重加权的嵌入和。
#
# $$v_{i,t} = \text{softmax}_f \big(\text{GRN}_{\text{sel}}(x_{i,t})\big), \qquad
# h_{i,t} = \sum_f v_{i,t,f} \cdot \text{GRN}_f(x_{i,t,f}).$$
#
# 这是 VLSTM 区别于普通 LSTM 编码器的核心：模型会学习在窗口的每个位置应关注哪些特征。


# %%
class VariableSelectionNetwork(nn.Module):
    """对逐特征 GRN 嵌入进行变量选择的 TFT 风格网络。"""

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.feature_grns = nn.ModuleList(
            [GatedResidualNetwork(1, d_model, d_model, dropout) for _ in range(n_features)]
        )
        self.selector = GatedResidualNetwork(n_features, d_model, n_features, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, N, F)，每项特征均为标量输入。
        sel_logits = self.selector(x)  # (B, T, N, F)
        sel_weights = torch.softmax(sel_logits, dim=-1)

        embeddings = []
        for f_idx, grn in enumerate(self.feature_grns):
            e = grn(x[..., f_idx : f_idx + 1])  # (B, T, N, d_model)
            embeddings.append(e)
        embeddings = torch.stack(embeddings, dim=-2)  # (B, T, N, F, d_model)

        gated = sel_weights.unsqueeze(-1) * embeddings
        return gated.sum(dim=-2), sel_weights


# %% [markdown]
# <a id="8-vlstm-variable-selection--shared-weight-lstm--scalar-head"></a>
#
# ## 8. VLSTM：变量选择 + 共享权重 LSTM + 标量输出层
#
# 所有资产都由同一个 LSTM 处理（共享权重，但每项资产保留各自的状态），这符合此类模型的常见做法：架构提供归纳偏置，资产身份只通过其特征序列体现。LSTM 的输出再经过最终 GRN 和线性标量输出层。`tanh` 激活将原始信号限制在 $(-1, 1)$ 内。


# %%
class VLSTM(nn.Module):
    """由 VSN、各资产共享的 LSTM 和标量信号输出层组成。"""

    def __init__(
        self,
        n_features: int,
        d_model: int,
        lstm_hidden: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_features, d_model, dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.post_grn = GatedResidualNetwork(lstm_hidden, lstm_hidden, lstm_hidden, dropout)
        self.head = nn.Linear(lstm_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, N, F) -> h_vsn: (B, T, N, d_model)
        h_vsn, sel_weights = self.vsn(x)

        b, t, n, d = h_vsn.shape
        # 将 (B*N) 个长度为 T 的序列组成批次，使用共享 LSTM 分别处理各项资产。
        seq = h_vsn.permute(0, 2, 1, 3).reshape(b * n, t, d)
        out, _ = self.lstm(seq)
        out = self.post_grn(out)
        signal = torch.tanh(self.head(out)).squeeze(-1)  # (B*N, T)
        signal = signal.reshape(b, n, t).permute(0, 2, 1).contiguous()  # (B, T, N)

        return signal, sel_weights


# %%
model = VLSTM(
    n_features=N_FEATURES,
    d_model=D_MODEL,
    lstm_hidden=LSTM_HIDDEN,
    dropout=DROPOUT,
).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")


# %% [markdown]
# <a id="9-volatility-targeted-long-short-position-layer"></a>
#
# ## 9. 波动率目标多空头寸层
#
# 标量信号 $p_{i,t} \in (-1,1)$ 通过波动率目标机制转换为头寸规模：
#
# $$w_{i,t} = \frac{\sigma^{\*}}{\sqrt{252} \cdot \hat{\sigma}_{i,t}} \cdot p_{i,t}.$$
#
# 年化目标波动率 $\sigma^{\*}$ 除以资产层面的年化波动率估计 $\sqrt{252} \hat{\sigma}_{i,t}$，因此在信号将头寸倾斜为多头或空头之前，每项资产的名义敞口都经过缩放，使其事前风险贡献相同。组合收益是包含 N 项资产的组合收益的平均值；换手成本在计算图内部扣除，使模型在训练过程中能够感知实施摩擦。


# %%
def vol_scaled_positions(signal: torch.Tensor, vol_est: torch.Tensor) -> torch.Tensor:
    """将决策终点信号从 (-1, 1) 映射为波动率目标头寸。

    各资产敞口按 1/N 缩放，使组合层面的各资产风险贡献之和达到目标波动率水平，
    而不是目标值的 sqrt(N) 倍。
    """
    daily_vol = vol_est.clamp(min=1e-4)
    ann_vol = daily_vol * (252.0**0.5)
    n_assets = signal.shape[-1]
    return (VOL_TARGET_ANN / (ann_vol * n_assets)) * signal


# %% [markdown]
# 将信号转换为组合净收益，并显式计入换手成本。


# %%
def portfolio_returns_and_cost(
    signal: torch.Tensor,
    fwd_ret: torch.Tensor,
    vol_est: torch.Tensor,
    *,
    has_predecessor: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """为每个决策窗口计算一个连续的净收益终点。"""
    w = vol_scaled_positions(signal, vol_est)
    if has_predecessor:
        current, previous = w[1:], w[:-1]
        current_returns = fwd_ret[1:]
    else:
        current = w
        previous = torch.cat([torch.zeros_like(w[:1]), w[:-1]], dim=0)
        current_returns = fwd_ret
    gross = (current * current_returns).sum(dim=-1)
    turnover = torch.abs(current - previous).sum(dim=-1)
    cost = turnover * (TURNOVER_COST_BPS / 10_000.0)
    return gross - cost * COST_WEIGHT, turnover


# %% [markdown]
# 将所有收益观测汇总，用于计算可微的训练 Sharpe。


# %%
def pooled_sharpe(
    returns: torch.Tensor, ann_factor: float = 252.0, eps: float = 1e-6
) -> torch.Tensor:
    """可微的汇总年化 Sharpe 比率。"""
    r = returns.reshape(-1)
    mu = r.mean()
    var = r.var(unbiased=False)
    return (ann_factor**0.5) * mu / torch.sqrt(var + eps)


# %% [markdown]
# <a id="10-training-loop"></a>
#
# ## 10. 训练循环

# %%
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)


# %% [markdown]
# 在每个数据块边界重新计算一个前序终点，使成本及其梯度保持连续，同时不必将完整训练计算图保留在 GPU 内存中。


# %%
def prepend_predecessor(dataset, start, x_batch, r_batch, v_batch):
    """在每个非初始时间序列数据块前添加前一个终点。"""
    if start == 0:
        return x_batch, r_batch, v_batch, False
    x_prev, r_prev, v_prev = dataset[start - 1]
    return (
        torch.cat([x_prev.unsqueeze(0), x_batch]),
        torch.cat([r_prev.unsqueeze(0), r_batch]),
        torch.cat([v_prev.unsqueeze(0), v_batch]),
        True,
    )


# %% [markdown]
# 在保留数据块时间顺序边界的同时，收集连续的终点序列。


# %%
@torch.no_grad()
def collect_endpoint_returns(loader, dataset) -> torch.Tensor:
    """每个决策只返回一次，并计入一次初始建仓成本。"""
    chunks = []
    start = 0
    for x_batch, r_batch, v_batch in loader:
        x_batch, r_batch, v_batch, has_previous = prepend_predecessor(
            dataset, start, x_batch, r_batch, v_batch
        )
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        net_r, _ = portfolio_returns_and_cost(
            signal[:, -1, :], r_batch, v_batch, has_predecessor=has_previous
        )
        chunks.append(net_r)
        start += len(net_r)
    return torch.cat(chunks)


# %% [markdown]
# 执行一个精确的汇总 Sharpe 训练轮次。第一轮无梯度计算用于求得全局收益梯度；第二轮分块计算则将该梯度准确应用到模型参数上。


# %%
def train_one_epoch() -> float:
    model.train()
    reference_returns = collect_endpoint_returns(train_loader, train_ds)
    reference_variable = reference_returns.detach().requires_grad_(True)
    reference_loss = -pooled_sharpe(reference_variable)
    return_gradient = torch.autograd.grad(reference_loss, reference_variable)[0].detach()

    optimizer.zero_grad(set_to_none=True)
    start = 0
    for x_batch, r_batch, v_batch in train_loader:
        x_batch, r_batch, v_batch, has_previous = prepend_predecessor(
            train_ds, start, x_batch, r_batch, v_batch
        )
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        net_r, _ = portfolio_returns_and_cost(
            signal[:, -1, :], r_batch, v_batch, has_predecessor=has_previous
        )
        stop = start + len(net_r)
        torch.sum(net_r * return_gradient[start:stop]).backward()
        start = stop

    assert start == len(reference_returns)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(pooled_sharpe(reference_returns))


# %% [markdown]
# 在留出数据加载器上评估模型，并在无梯度上下文中返回汇总 Sharpe。


# %%
@torch.no_grad()
def evaluate_pooled_sharpe(loader) -> float:
    model.eval()
    dataset = loader.dataset
    return float(pooled_sharpe(collect_endpoint_returns(loader, dataset)))


# %%
train_sharpes: list[float] = []
val_sharpes: list[float] = []
best_val = -float("inf")
best_state: dict | None = None

print(f"Training for {N_EPOCHS} epochs...")
for epoch in range(1, N_EPOCHS + 1):
    tr = train_one_epoch()
    scheduler.step()
    va = evaluate_pooled_sharpe(val_loader)
    train_sharpes.append(tr)
    val_sharpes.append(va)

    if va > best_val:
        best_val = va
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 25 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Train SR: {tr:+.3f} | Val SR: {va:+.3f}")

if best_state is None:
    raise RuntimeError("Training produced no model state to evaluate.")

print(f"Best validation Sharpe: {best_val:.3f}")

# %% [markdown]
# <a id="11-training-diagnostics"></a>
#
# ## 11. 训练诊断
#
# 损失函数对应经济目标，因此验证集 Sharpe 是模型选择标准。在这种设置下，训练曲线上升而验证集 Sharpe 持平或下降，通常表示出现过拟合。

# %%
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(train_sharpes, label="Train", color=COLORS["blue"], alpha=0.8)
ax.plot(val_sharpes, label="Validation", color=COLORS["amber"], alpha=0.8)
ax.legend()
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Pooled Sharpe")
ax.set_title("The training curve keeps rising after validation Sharpe stops")
show_with_alt(
    fig,
    "Training and validation pooled Sharpe against epoch, the training curve continuing to rise after the validation curve flattens, with a reference line at zero.",
)

# %% [markdown]
# <a id="12-out-of-sample-evaluation"></a>
#
# ## 12. 样本外评估
#
# 比较中固定数据和测试窗口，因此 Sharpe 的任何差异都反映配置方法的作用，而非投资范围或时间区间的不同。

# %%
model.load_state_dict(best_state)
model.eval()


# %% [markdown]
# 在不计算梯度的情况下，收集留出期信号、收益和波动率估计。


# %%
@torch.no_grad()
def collect_test_arrays():
    sig_last, ret_last, vol_last = [], [], []
    for x_batch, r_batch, v_batch in test_loader:
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)
        v_batch = v_batch.to(DEVICE)
        signal, _ = model(x_batch)
        sig_last.append(signal[:, -1, :].cpu().numpy())
        ret_last.append(r_batch.cpu().numpy())
        vol_last.append(v_batch.cpu().numpy())
    return (
        np.concatenate(sig_last, axis=0),
        np.concatenate(ret_last, axis=0),
        np.concatenate(vol_last, axis=0),
    )


test_signal, test_fwd, test_vol = collect_test_arrays()


# %% [markdown]
# 将学习得到的标量信号转换为波动率目标头寸权重（`vol_scaled_positions` 的 NumPy 对应实现）。


# %%
def positions_from_signal(signal: np.ndarray, vol_est: np.ndarray) -> np.ndarray:
    ann_vol = np.maximum(vol_est, 1e-4) * (252.0**0.5)
    n_assets = signal.shape[-1]
    return (VOL_TARGET_ANN / (ann_vol * n_assets)) * signal


# %% [markdown]
# 根据权重矩阵和远期收益计算扣除成本后的组合收益，并按换手收取 `cost_bps`。


# %%
def strategy_returns(weights: np.ndarray, fwd: np.ndarray, cost_bps: float) -> np.ndarray:
    prev = np.vstack([np.zeros_like(weights[:1]), weights[:-1]])
    gross = (weights * fwd).sum(axis=1)
    turnover = np.abs(weights - prev).sum(axis=1)
    cost = turnover * (cost_bps / 10_000.0)
    return gross - cost


# %%
# VLSTM 权重。
vlstm_weights = positions_from_signal(test_signal, test_vol)
vlstm_ret = strategy_returns(vlstm_weights, test_fwd, TURNOVER_COST_BPS)

# 等权仅做多基准（权重之和为1）。
eq_weights = np.ones_like(test_fwd) / N_ASSETS
eq_ret = strategy_returns(eq_weights, test_fwd, cost_bps=TURNOVER_COST_BPS)

# 逆波动率仅做多基准。
inv_vol = 1.0 / np.maximum(test_vol, 1e-4)
iv_weights = inv_vol / inv_vol.sum(axis=1, keepdims=True)
iv_ret = strategy_returns(iv_weights, test_fwd, cost_bps=TURNOVER_COST_BPS)

# %% [markdown]
# <a id="performance-metrics"></a>
#
# ### 表现指标


# %%
def metrics(returns: np.ndarray, name: str) -> dict:
    r = pd.Series(returns)
    mu = r.mean() * 252.0
    sigma = r.std() * (252.0**0.5)
    sharpe = mu / (sigma + 1e-8)
    cum = (1 + r).cumprod()
    dd = float((cum / cum.cummax() - 1).min())
    return {
        "Method": name,
        "Ann. Return": f"{mu:.1%}",
        "Ann. Vol": f"{sigma:.1%}",
        "Sharpe": f"{sharpe:+.2f}",
        "Max DD": f"{dd:.1%}",
    }


results = pd.DataFrame(
    [
        metrics(vlstm_ret, "VLSTM (long-short, vol-targeted)"),
        metrics(eq_ret, "Equal Weight"),
        metrics(iv_ret, "Inverse Volatility"),
    ]
)
results


# %% [markdown]
# 在统一的年化尺度上比较扣除成本后的留出期 Sharpe 比率。


# %%
def _sharpe(r):
    return float(pd.Series(r).mean() * 252.0 / (pd.Series(r).std() * (252.0**0.5) + 1e-8))


vlstm_sharpe = _sharpe(vlstm_ret)
ew_sharpe = _sharpe(eq_ret)
iv_sharpe = _sharpe(iv_ret)
print(f"Held-out Sharpe at the {TURNOVER_COST_BPS:.0f} bp one-way cost charged in the loss:")
print(f"  VLSTM              {vlstm_sharpe:+.2f}")
print(f"  Equal weight       {ew_sharpe:+.2f}")
print(f"  Inverse volatility {iv_sharpe:+.2f}")

# %% [markdown]
# <a id="equity-curves"></a>
#
# ### 净值曲线

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for arr, label, color in [
    (vlstm_ret, "VLSTM", COLORS["blue"]),
    (eq_ret, "Equal Weight", COLORS["amber"]),
    (iv_ret, "Inverse Volatility", COLORS["positive"]),
]:
    ax.plot(np.cumprod(1 + arr), label=label, color=color)
ax.set_xlabel("Test Window Index")
ax.set_ylabel("Cumulative Return")
ax.set_title("Held-out growth paths, net of the cost charged in the loss")
ax.legend()
show_with_alt(
    fig,
    "Three cumulative return paths over the test windows for the VLSTM, equal weight and inverse volatility, net of the cost charged in the loss.",
)

# %% [markdown]
# **交易层面的含义**：如果扣除损失函数中计入的成本后，VLSTM 曲线仍未超过两种启发式基线，那么在当前投资范围和成本状态下，额外的复杂度尚未体现出价值。

# %% [markdown]
# <a id="13-signal-and-position-diagnostics"></a>
#
# ## 13. 信号与头寸诊断
#
# 标量信号的取值范围为 $(-1, 1)$，波动率目标层会将其转换为带方向的头寸。表现良好的学习型配置器应当产生：（a）充分使用 tanh 整个取值范围、而非收缩到零的信号分布；（b）反映真实状态变化、而非围绕中性值进行高频随机游走的换手率。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

signal_at_bounds = float(np.mean(np.abs(test_signal) > 0.9))
axes[0].hist(test_signal.reshape(-1), bins=50, color=COLORS["blue"], alpha=0.8)
axes[0].set_xlabel("VLSTM scalar signal $p_{i,t}$")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Where the learned signal sits inside the tanh range")

mean_position_change = np.abs(np.diff(vlstm_weights, axis=0)).mean(axis=1)
axes[1].plot(
    mean_position_change,
    color=COLORS["amber"],
    alpha=0.8,
)
axes[1].set_xlabel("Test Window Index")
axes[1].set_ylabel("Mean Abs Position Change")
axes[1].set_title("Position changes cluster low with occasional rebalancing spikes")
axes[0].legend(["Signal"], loc="upper right")
axes[1].legend(["Mean abs change"], loc="upper right")

show_with_alt(
    fig,
    "Two panels: a histogram of the VLSTM's scalar signal across the tanh range on the left, and the mean absolute position change per test window on the right, low most of the time with occasional spikes.",
)

# %% [markdown]
# 先看左侧面板。`positions_from_signal` 将逆波动率缩放乘以信号，因此信号决定组合实际投入多少头寸。信号分布集中在零附近，表示网络选择不持仓，最终组合会接近空仓；这并不等于逆波动率基准，只有各资产的信号相同且非零时，该头寸层才会复现这一基准。远离零的信号会按其大小产生敞口，因此直方图应看网络使用了多大范围，而不是看它是否达到饱和：由约为上限一半的信号构成的组合，规模是由边界信号构成的组合的一半，但两者都属于配置结果。
#
# 组合内部的相对头寸规模同时取决于这两个因素：信号相同的两项资产按波动率的倒数比例持有；波动率相同的两项资产则按信号比例持有。
#
# 右侧面板反映成本来源，因此需要准确说明其中哪一项在变化。头寸等于逆波动率缩放乘以信号，任一项变化都会带动头寸变化。波动率估计是基于 `VOL_LOOKBACK` 个时段计算的滚动标准差，通常会缓慢变化；但滚动窗口并非平滑的：较大的收益进入或离开窗口时，会立即改变估计值，头寸也随之变化。因此，该面板出现尖峰，可能是网络改变了信号，也可能是波动率估计突然跳变，仅凭此面板无法判断是哪一种。要区分两者，需要将这两个序列分别绘出。若该面板持续处于高位，说明无论是哪一项在变化，头寸每天都在频繁调整；第15节将为这种变化计价。

# %% [markdown]
# <a id="14-variable-selection-weights"></a>
#
# ## 14. 变量选择权重
#
# 使用 VSN 的一个理由是可解释性。对测试期的选择权重取平均，可以看出模型依赖哪些输入。

# %%
model.eval()
vsn_weights: list[np.ndarray] = []
with torch.no_grad():
    for x_batch, _, _ in test_loader:
        x_batch = x_batch.to(DEVICE)
        _, sel = model(x_batch)
        vsn_weights.append(sel[:, -1, :, :].cpu().numpy())
vsn_mean = np.concatenate(vsn_weights, axis=0).mean(axis=(0, 1))

feature_names = [f"ret_{h}d" for h in HORIZONS] + ["vol_21d"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(feature_names, vsn_mean, color=COLORS["blue"])
ax.legend(["Average VSN weight"], loc="upper right")
ax.set_ylabel("Average VSN weight")
top_feature = int(np.argmax(vsn_mean))
print(
    f"Largest average selection weight: {feature_names[top_feature]} at "
    f"{vsn_mean[top_feature]:.1%}, against {1 / len(feature_names):.1%} under uniform selection."
)
ax.set_title("Average variable-selection weight per input feature")
ax.set_ylim(0, max(vsn_mean.max() * 1.2, 1.0 / len(feature_names) * 2))
show_with_alt(
    fig,
    "Bars of the average variable-selection weight for each of the five input features, against a uniform reference implied by the feature count.",
)

# %% [markdown]
# **发现**：VSN 权重分布较集中，表示模型缩小了有效特征集；分布接近均匀，则说明相较普通编码器，变量选择带来的增益有限。这本身就是一项有用诊断，可判断在当前投资范围下，变量选择机制是否值得其成本。

# %% [markdown]
# <a id="15-cost-sensitivity"></a>
#
# ## 15. 成本敏感性
#
# 训练损失已经扣除了5个基点的单边换手成本。本压力测试在留出期权重上事后改变这一假设，以展示各配置方法的 Sharpe 会多快衰减。

# %%
cost_grid = [0, 5, 10, 20, 50]
cost_rows = []
for cost_bps in cost_grid:
    row = {"One-way cost (bps)": cost_bps}
    for name, w, fwd in [
        ("VLSTM", vlstm_weights, test_fwd),
        ("Equal Weight", eq_weights, test_fwd),
        ("Inverse Vol", iv_weights, test_fwd),
    ]:
        r = strategy_returns(w, fwd, cost_bps=cost_bps)
        row[name] = _sharpe(r)
    cost_rows.append(row)

cost_df = pd.DataFrame(cost_rows).set_index("One-way cost (bps)")
cost_df.round(2)

# %% [markdown]
# **交易层面的含义**：成本网格仅报告本 notebook 中计算的这些假设。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 一张留出期指标表、一张成本网格，以及两项用于诊断网络所学内容的图表。
#
# 此表将 VLSTM 与等权和逆波动率方法进行比较，所用投资范围和测试期与 `11_dl_portfolio_allocation` 相同。两点原因使两个 notebook 的 Sharpe 列不能直接对照：`11` 报告的是毛收益，不扣除任何成本；而这里的所有收益都已扣除损失函数训练时采用的单边成本，下面成本网格中的零成本行可以消除这项差异。此外，两个 notebook 的逆波动率基线也不同，因为各自使用不同的波动率估计——前者使用21个时段，后者使用 `VOL_LOOKBACK` 个时段——因此即使成本为零，两者也不是同一个组合。
#
# 阅读表格前，应先看成本网格。它使用已经生成的权重，在五个成本水平下重新计算每种配置方法的 Sharpe，因此可以看出优势有多少来自配置本身，又有多少取决于所假设的成本。若某一行的排名在0至20个基点之间发生变化，就不能说明优势稳健；这表明优势取决于成本水平。
#
# 信号直方图和选择权重柱状图展示的是网络在做什么，而非其评分如何。若信号始终停留在零附近，且选择权重接近均匀，就说明无论 Sharpe 列如何，这个 notebook 增加的两项机制都没有真正发挥作用。

# %% [markdown]
# <a id="16-key-takeaways"></a>
#
# ## 16. 要点总结
#
# 1. **架构创新在于变量选择。** VSN 是作用于 TFT 风格逐特征 GRN 嵌入上的软门控，使 LSTM 接收去噪后的表示，而非原始特征堆叠。
# 2. **组合头寸层与编码器同样重要。** 本节评估的正是将标量信号转换为波动率目标多空权重的这一层。
# 3. **换手成本纳入训练损失，而非事后追加。** 模型在训练时优化扣除成本后的收益，而不是在评估时再事后调整成本。本 notebook 并未检验将成本纳入损失，是否确实比事后扣除成本更能提升实际净 Sharpe。
# 4. **VLSTM 是普通 LSTM 的变量选择扩展。** 与其他架构比较时，需要为它们各自提供匹配的实现和评估。
#
# **下一步**：`13_deepm_regime_robust` 将在此基础上加入状态感知结构。
#
# **书中对应内容**：第17.8节将此实现与相关组合编码器一并讨论。
