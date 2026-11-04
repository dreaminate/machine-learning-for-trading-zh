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
# <a id="deep-learning-for-portfolio-optimization"></a>
#
# # 深度学习组合优化
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 notebook 使用 PyTorch/CUDA 训练模型。也可以在 CPU 上运行，
# > 但训练可能会非常慢。若需使用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 17_portfolio_construction/11_dl_portfolio_allocation.py
# > ```
#
#
# 本 notebook 使用神经网络直接最大化组合 Sharpe 比率，实现端到端的组合配置，绕过“先预测、再优化”的流程。该方法遵循 Zhang、Zohren 和 Roberts（2020）。
#
# **学习目标**：
# - 构建通过 softmax 输出资产权重的 LSTM 组合网络
# - 实现可微的 Sharpe 比率损失函数
# - 在滚动窗口上训练并进行样本外评估
# - 与等权和逆波动率基线进行比较
# - 评估学习型配置器对成本的敏感性
#
# **书中对应内容**：第17章第17.8节（用于组合构建的深度学习）
#
# **前置条件**：`02_mean_variance_optimization`、`09_allocator_comparison`

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""使用深度学习进行组合优化，训练可微且以 Sharpe 最大化为目标的神经网络配置器。"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试覆盖这些值。
MAX_SYMBOLS = 0  # 0 表示全部（使用下方完整 ETF 投资范围）
N_EPOCHS = 200
SEQ_LEN = 63  # 回看约3个月
HIDDEN_DIM = 64
SEED = 42

# %% [markdown]
# 对于总权重为1的组合，单边换手率按权重绝对变化总和的一半计算：如果完全卖出一个持仓并将资金全部投入另一个资产，权重绝对变化总和为2，对应一次完整交易。


# %%
def one_way_turnover(delta):
    return 0.5 * np.abs(delta).sum(axis=-1)


# %% [markdown]
# <a id="determinism"></a>
#
# ### 确定性
#
# 只有固定所有随机来源，在相同数据上重复训练网络才会得到相同权重。`set_global_seeds` 会固定 Python、NumPy 和 Torch 的随机状态；下方的两项 cuDNN 设置及 cuBLAS 工作区变量用于固定 GPU 内核，否则内核会按运行耗时选择算法，导致不同运行之间结果变化。

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # cuBLAS 确定性设置所需。
os.environ["PYTHONHASHSEED"] = str(SEED)

# %% [markdown]
# <a id="2-data-etf-universe"></a>
#
# ## 2. 数据：ETF 投资范围
#
# 本 notebook 使用规模较小、适合深度学习的 ETF 子集（应用下方覆盖筛选后为29项资产），而非 `09_allocator_comparison` 中的36只 ETF 方案。缩小横截面可控制 LSTM 的参数数量，使训练在单块 GPU 上仍可完成，同时覆盖股票、固定收益、行业轮动和另类资产。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]
UNIVERSE = [*US_EQUITY, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]

N_ASSETS = len(UNIVERSE)
print(f"Universe: {N_ASSETS} ETFs")

# %% [markdown]
# <a id="load-the-price-panel"></a>
#
# ### 加载价格面板
#
# 数据读写边界使用 Polars，之后切换到 pandas，完成本 notebook 后续所需的滚动特征工程和 PyTorch 张量组装。

# %%
etf_data = load_etfs()
etf_filtered = etf_data.filter(pl.col("symbol").is_in(UNIVERSE))

prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
prices = prices[[c for c in UNIVERSE if c in prices.columns]]

# 移除大多数资产尚未上市的日期，再对较小的数据缺口向前填充。
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
prices = prices.ffill()
prices = prices.dropna()
N_ASSETS = prices.shape[1]
UNIVERSE = list(prices.columns)

print(f"Price panel: {prices.shape[0]} dates × {prices.shape[1]} assets")
print(f"Date range: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")

# %% [markdown]
# **解读**：覆盖筛选使网络在共同的可投资面板上运行，避免上市较晚的 ETF 造成虚假的权重变化。

# %% [markdown]
# <a id="3-feature-engineering"></a>
#
# ## 3. 特征工程
#
# 使用简单特征：多周期对数收益和滚动波动率。Zhang 与 Zohren 的关键观点是，网络可以直接从原始收益特征中学习配置，无需预测 alpha。

# %%
returns = prices.pct_change().fillna(0.0)

# 多周期收益（1日、5日、21日、63日）。
HORIZONS = [1, 5, 21, 63]
features_list = []
for h in HORIZONS:
    feat = prices / prices.shift(h) - 1.0
    feat = feat.fillna(0.0)
    features_list.append(feat.values)

# 滚动波动率（21日）。
vol_21 = returns.rolling(21, min_periods=5).std().fillna(0.0)
features_list.append(vol_21.values)

# 堆叠后的形状：(T, N, F)。
features = np.stack(features_list, axis=-1).astype(np.float32)
N_FEATURES = features.shape[-1]

print(
    f"Feature tensor: {features.shape} (T={features.shape[0]}, N={features.shape[1]}, F={features.shape[2]})"
)

# %% [markdown]
# <a id="4-trainvalidationtest-split"></a>
#
# ## 4. 训练/验证/测试集划分
#
# 采用向前滚动方式：在前段数据上训练，通过验证集选择最佳轮次，并在最后一段未见数据上测试。

# %%
dates = prices.index
n_dates = len(dates)

# 训练集占60%，验证集占20%，测试集占20%。
train_end = int(n_dates * 0.6)
val_end = int(n_dates * 0.8)

print(f"Train: {dates[0]:%Y-%m-%d} to {dates[train_end - 1]:%Y-%m-%d} ({train_end} days)")
print(
    f"Val:   {dates[train_end]:%Y-%m-%d} to {dates[val_end - 1]:%Y-%m-%d} ({val_end - train_end} days)"
)
print(
    f"Test decision dates: {dates[val_end]:%Y-%m-%d} to {dates[-2]:%Y-%m-%d} ({n_dates - val_end - 1} days)"
)
print(f"Last realized-return date: {dates[-1]:%Y-%m-%d} (not a decision origin)")

# %% [markdown]
# **解读**：该划分严格遵循向前滚动约定：模型拟合和轮次选择期间均不使用测试期数据。

# %% [markdown]
# <a id="5-dataset-and-dataloader"></a>
#
# ## 5. 数据集与 DataLoader
#
# 每个滑动窗口的长度为 `SEQ_LEN`，并生成用于损失计算的特征和远期收益。

# %%
fwd_returns = returns.shift(-1).fillna(0.0).values.astype(np.float32)


class PortfolioDataset(Dataset):
    """用于组合优化的滑动窗口数据集。"""

    def __init__(self, features, fwd_returns, start_idx, end_idx, seq_len):
        self.features = features
        self.fwd_returns = fwd_returns
        self.seq_len = seq_len
        # 有效起始位置：需包含 seq_len 天，并额外留出1天计算远期收益。
        self.indices = np.arange(
            max(start_idx, seq_len - 1),
            min(end_idx, len(features) - 1),
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x = self.features[t - self.seq_len + 1 : t + 1]  # 特征形状：(L, N, F)
        r = self.fwd_returns[t - self.seq_len + 1 : t + 1]  # 收益形状：(L, N)
        return torch.from_numpy(x), torch.from_numpy(r)


train_ds = PortfolioDataset(features, fwd_returns, 0, train_end, SEQ_LEN)
val_ds = PortfolioDataset(features, fwd_returns, train_end, val_end, SEQ_LEN)
test_ds = PortfolioDataset(features, fwd_returns, val_end, n_dates, SEQ_LEN)

print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
assert train_ds.indices[-1] == train_end - 1
assert val_ds.indices[0] == train_end and val_ds.indices[-1] == val_end - 1
assert test_ds.indices[0] == val_end and test_ds.indices[-1] == n_dates - 2
assert all(test_ds.indices < n_dates - 1)

train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False, drop_last=False)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-lstm-portfolio-network"></a>
#
# ## 6. LSTM 组合网络
#
# 网络结构精简：特征经过 LSTM 后，由线性输出层和 softmax 生成仅做多的组合权重。softmax 约束可确保权重非负且总和为1。


# %%
class LSTMPortfolioNet(nn.Module):
    """通过 softmax 输出仅做多组合权重的 LSTM。"""

    def __init__(self, n_features, n_assets, hidden_dim):
        super().__init__()
        self.n_assets = n_assets
        self.lstm = nn.LSTM(
            input_size=n_features * n_assets,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, n_assets)

    def forward(self, x):
        # x: (B, T, N, F) -> 展平资产×特征维度
        b, t, n, f = x.shape
        x_flat = x.reshape(b, t, n * f)
        h, _ = self.lstm(x_flat)
        logits = self.head(h)  # (B, T, N)
        weights = torch.softmax(logits, dim=-1)
        return weights


model = LSTMPortfolioNet(N_FEATURES, N_ASSETS, HIDDEN_DIM).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")

# %% [markdown]
# <a id="7-differentiable-sharpe-ratio-loss"></a>
#
# ## 7. 可微 Sharpe 比率损失
#
# 核心创新在于：不再先预测收益再进行优化，而是通过反向传播直接最大化组合 Sharpe 比率。
#
# $$\mathcal{L} = -\frac{\sqrt{252} \cdot \bar{r}_p}{\sqrt{\text{Var}(r_p) + \epsilon}}$$
#
# 其中，$r_p = \sum_i w_i \cdot r_i$ 表示每一步的组合收益。


# %%
def differentiable_sharpe_loss(weights, fwd_returns, annualization=252.0, eps=1e-8):
    """组合收益序列的负 Sharpe 比率。

    参数
    ----------
    weights : (B, T, N) 组合权重（每个时间步的权重之和为1）
    fwd_returns : (B, T, N) 资产远期收益

    返回值
    -------
    标量损失（负 Sharpe 比率）。
    """
    # 组合收益：按权重对各资产收益加权求和。
    port_returns = (weights[:, -1, :] * fwd_returns[:, -1, :]).sum(dim=-1)  # 每个决策日对应一个收益值

    # 在批次中汇总每个窗口最后一个决策时点的收益。
    r = port_returns.reshape(-1)
    mu = r.mean()
    var = r.var(unbiased=False)
    sharpe = (annualization**0.5) * mu / torch.sqrt(var + eps)
    return -sharpe


# %% [markdown]
# <a id="8-training-loop"></a>
#
# ## 8. 训练循环

# %%
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

# %% [markdown]
# <a id="sharpe-utility"></a>
#
# ### Sharpe 工具函数


# %%
def annualized_sharpe(returns_tensor, annualization=252.0):
    """计算一维收益张量的年化 Sharpe 比率。"""
    return float((annualization**0.5) * returns_tensor.mean() / (returns_tensor.std() + 1e-8))


# %% [markdown]
# <a id="one-epoch-update"></a>
#
# ### 单轮更新


# %%
def train_one_epoch(train_loader, model, optimizer):
    """运行一个训练轮次并返回年化 Sharpe 比率。"""
    model.train()
    epoch_returns = []
    for x_batch, r_batch in train_loader:
        x_batch = x_batch.to(DEVICE)
        r_batch = r_batch.to(DEVICE)

        optimizer.zero_grad()
        weights = model(x_batch)
        loss = differentiable_sharpe_loss(weights, r_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            port_r = (weights[:, -1, :] * r_batch[:, -1, :]).sum(dim=-1)
            epoch_returns.append(port_r.cpu())

    all_returns = torch.cat(epoch_returns)
    return annualized_sharpe(all_returns)


# %% [markdown]
# <a id="validation-pass"></a>
#
# ### 验证集评估


# %%
def evaluate_sharpe(loader, model):
    """在验证窗口或测试窗口上评估年化 Sharpe 比率。"""
    model.eval()
    eval_returns = []
    with torch.no_grad():
        for x_batch, r_batch in loader:
            x_batch = x_batch.to(DEVICE)
            r_batch = r_batch.to(DEVICE)
            weights = model(x_batch)
            port_r = (weights[:, -1, :] * r_batch[:, -1, :]).sum(dim=-1)
            eval_returns.append(port_r.cpu())
    all_returns = torch.cat(eval_returns)
    return annualized_sharpe(all_returns)


# %%
train_sharpes = []
val_sharpes = []
best_val_sharpe = -np.inf
best_state = None

print(f"Training for {N_EPOCHS} epochs...")
for epoch in range(1, N_EPOCHS + 1):
    train_sr = train_one_epoch(train_loader, model, optimizer)
    train_sharpes.append(train_sr)
    scheduler.step()

    val_sr = evaluate_sharpe(val_loader, model)
    val_sharpes.append(val_sr)

    if val_sr > best_val_sharpe:
        best_val_sharpe = val_sr
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 25 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Train SR: {train_sr:+.3f} | Val SR: {val_sr:+.3f}")

if best_state is None:
    raise RuntimeError("Training produced no model state to evaluate.")

print(f"Best validation Sharpe: {best_val_sharpe:.3f}")

# %% [markdown]
# <a id="9-training-diagnostics"></a>
#
# ## 9. 训练诊断

# %%
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(train_sharpes, label="Train", color=COLORS["blue"], alpha=0.7)
ax.plot(val_sharpes, label="Validation", color=COLORS["amber"], alpha=0.7)
ax.legend()
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Sharpe Ratio")
ax.set_title("Training Sharpe rises past validation Sharpe as the fit tightens")
show_with_alt(
    fig,
    "Training and validation annualized Sharpe against epoch, the training curve rising steadily and the validation curve flatter and noisier, with a reference line at zero.",
)

# %% [markdown]
# 在解读两条曲线的差距前，需要了解它们的测量方式不同。`train_one_epoch` 将整个训练窗口作为一个批次运行，记录前向计算得到的组合收益，然后执行优化器更新；因此，每轮绘制的训练 Sharpe 使用的是该轮更新前的权重，并在训练窗口上计算。`evaluate_sharpe` 则在更新之后使用固定权重，在验证窗口上计算。两条曲线之间同时存在窗口和一次更新这两项差异，所以曲线差距本身并不能单独、准确地衡量泛化能力。
#
# 这两条曲线主要用于观察随训练轮次变化的形态。如果训练曲线持续上升，而验证曲线趋平或回落，通常说明后续训练仍在拟合训练窗口；此时应保留验证表现达到峰值时的检查点，而不是最后一轮的检查点。

# %% [markdown]
# <a id="10-out-of-sample-evaluation"></a>
#
# ## 10. 样本外评估
#
# 加载最佳模型并计算测试期组合收益。
# 与等权和逆波动率基线进行比较。

# %%
model.load_state_dict(best_state)
model.eval()

# %% [markdown]
# <a id="daily-return-extraction-helper"></a>
#
# ### 提取日收益的辅助函数
#
# 从每个滑动序列中提取最后一步收益，使各方法在相同测试窗口上接受评估。


# %%
def compute_portfolio_returns(loader, model_fn):
    """根据数据加载器计算每日组合收益。"""
    all_returns = []
    with torch.no_grad():
        for x_batch, r_batch in loader:
            x_batch = x_batch.to(DEVICE)
            r_batch = r_batch.to(DEVICE)
            w = model_fn(x_batch)
            port_r = (w * r_batch).sum(dim=-1)
            # 取每个窗口的最后一个时间步（收益不重叠）。
            all_returns.append(port_r[:, -1].cpu().numpy())
    return np.concatenate(all_returns)


# LSTM 组合收益。
lstm_returns = compute_portfolio_returns(test_loader, model)

# %% [markdown]
# <a id="equal-weight-baseline"></a>
#
# ### 等权基线


# %%
def equal_weight_fn(x):
    b, t, n, f = x.shape
    return torch.ones(b, t, n, device=x.device) / n


ew_returns = compute_portfolio_returns(test_loader, equal_weight_fn)

# %% [markdown]
# <a id="inverse-volatility-baseline"></a>
#
# ### 逆波动率基线


# %%
def inv_vol_fn(x):
    # 使用最后一个特征通道中的滚动波动率。
    vol = x[:, :, :, -1].clamp(min=1e-6)  # (B, T, N)
    inv_vol = 1.0 / vol
    return inv_vol / inv_vol.sum(dim=-1, keepdim=True)


iv_returns = compute_portfolio_returns(test_loader, inv_vol_fn)

# %% [markdown]
# <a id="performance-comparison"></a>
#
# ### 表现比较


# %%
def compute_metrics(returns, name, ann_factor=252.0):
    """计算组合表现指标。"""
    r = pd.Series(returns)
    mu = r.mean() * ann_factor
    vol = r.std() * np.sqrt(ann_factor)
    sharpe = mu / (vol + 1e-8)
    cum = (1 + r).cumprod()
    max_dd = float((cum / cum.cummax() - 1).min())
    return {
        "Method": name,
        "Ann. Return": f"{mu:.1%}",
        "Ann. Vol": f"{vol:.1%}",
        "Sharpe": f"{sharpe:.2f}",
        "Max DD": f"{max_dd:.1%}",
    }


results = pd.DataFrame(
    [
        compute_metrics(lstm_returns, "LSTM Portfolio"),
        compute_metrics(ew_returns, "Equal Weight"),
        compute_metrics(iv_returns, "Inverse Volatility"),
    ]
)
results

# %% [markdown]
# 应结合四列指标一并解读，不要只按 Sharpe 列排名。网络最小化的损失是其训练窗口上的负 Sharpe 比率，因此训练目标与评估指标是同一度量在不同日期上的结果；两者之间的差距只反映泛化表现。
#
# 更重要的比较对象是两个基线，因为它们需要估计的内容很少。等权方法不需要估计任何参数。逆波动率方法为每项资产估计一个数值，即滚动21个交易时段的标准差，不估计预期收益或相关性；因此它会受到抽样误差影响，但误差只涉及最容易测量的输入。学习型配置器则根据相同历史数据估计一整套策略；只有胜过这两个基线，才算证明这种复杂度有所回报。表格展示了它在这些日期上的结果。

# %% [markdown]
# <a id="equity-curves"></a>
#
# ### 净值曲线

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for returns_arr, label, color in [
    (lstm_returns, "LSTM Portfolio", COLORS["blue"]),
    (ew_returns, "Equal Weight", COLORS["amber"]),
    (iv_returns, "Inverse Volatility", COLORS["positive"]),
]:
    cum = np.cumprod(1 + returns_arr)
    ax.plot(cum, label=label, color=color)
ax.set_xlabel("Test Window Index")
ax.set_ylabel("Cumulative Return")
ax.set_title("Simple allocators finish ahead of the held-out LSTM portfolio")
ax.legend()
show_with_alt(
    fig,
    "Three cumulative return paths over the test windows for the LSTM portfolio, equal weight and inverse volatility.",
)

# %% [markdown]
# **交易层面的含义**：如果 LSTM 曲线只是跟随启发式基线，更简单的配置方法更可取，因为其实现和监控风险较低。

# %% [markdown]
# <a id="11-weight-analysis"></a>
#
# ## 11. 权重分析
#
# 检查学习得到的配置：持仓有多集中，哪些资产占主导？

# %%
# 收集测试集上的权重。
all_weights = []
model.eval()
with torch.no_grad():
    for x_batch, _ in test_loader:
        x_batch = x_batch.to(DEVICE)
        w = model(x_batch)
        all_weights.append(w[:, -1, :].cpu().numpy())

test_weights = np.concatenate(all_weights, axis=0)

# 平均配置权重。
avg_weights = pd.Series(test_weights.mean(axis=0), index=UNIVERSE).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 5))
avg_weights.plot(kind="bar", ax=ax, color=COLORS["blue"])
ax.set_ylabel("Average Weight")
ax.set_title("The learned allocation is far from equal weight")
ax.axhline(
    1.0 / N_ASSETS,
    color=COLORS["positive"],
    linestyle="--",
    label=f"Equal weight ({1 / N_ASSETS:.1%})",
)
ax.legend()
show_with_alt(
    fig,
    "Bars of the LSTM's average test-period weight per ETF, sorted from largest to smallest, with a dashed line at the equal-weight level.",
)

# %% [markdown]
# **发现**：如果模型持续集中持有少数 ETF，说明它学到的是结构性的配置偏向，而不只是随时间变化的战术倾斜。

# %% [markdown]
# <a id="weight-concentration-over-time"></a>
#
# ### 权重集中度随时间的变化

# %%
# 赫芬达尔指数（集中度指标）。
hhi = (test_weights**2).sum(axis=1)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hhi, label="LSTM HHI", color=COLORS["blue"], alpha=0.7)
ax.axhline(
    1.0 / N_ASSETS,
    color=COLORS["neutral"],
    linestyle="--",
    label=f"Equal weight HHI ({1 / N_ASSETS:.4f})",
)
ax.set_xlabel("Test Window Index")
ax.set_ylabel("Herfindahl Index")
ax.set_title("Learned concentration stays above the equal-weight floor")
ax.legend()
show_with_alt(
    fig,
    "The Herfindahl index of the LSTM's weights against test window index, with a dashed line at the equal-weight index below it throughout.",
)

# %% [markdown]
# **交易层面的含义**：较高的集中度（HHI 高于等权基线）会增加特质性回撤风险，在实际部署中应配合敞口约束。

# %% [markdown]
# <a id="12-realized-turnover-sanity-check"></a>
#
# ## 12. 实际换手率（合理性检查）
#
# 训练目标是纯 Sharpe 损失，没有换手惩罚（参见要点3），因此实际换手率是损失函数无法控制的涌现属性。完整的成本网格敏感性分析留待第18章；本 notebook 只报告实际换手率，用于检查模型所隐含交易规模是否合理。

# %%
# 对测试期相邻权重向量之间的每次再平衡，计算 Σ|Δw| 的平均值。
turnover = np.abs(np.diff(test_weights, axis=0)).sum(axis=1)
avg_turnover = float(one_way_turnover(np.diff(test_weights, axis=0)).mean())
print(f"Realized one-way turnover (0.5 × mean Σ|Δw|): {avg_turnover:.4f}")
print(f"Realized one-way turnover (bps-equivalent): {avg_turnover * 10_000:.1f} bps")

# %% [markdown]
# **解读**：换手率连接了表面上的模型优势与实盘可部署性。上方数值以权重变化的原始单位和等价的单边交易基点表示；第18章将加入明确的成本模型，并比较该配置器与较简单基线的可部署 Sharpe。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 三行结果、一个测试窗口、三种配置方法；它们使用相同日期和相同基金。LSTM 这一行是网络产生的结果；另外两种方法完全无需拟合，网络增加的复杂机制必须胜过它们。
#
# 表格下方的两个数值为结果补充了背景。集中度序列显示网络选择的权重偏离等权配置的程度，这种偏离换来了相应的收益和波动率；实际换手率则显示这些权重意味着多少交易。训练损失和此表都没有计入这些交易成本，第18章会计入；在计入成本之前，Sharpe 列只是纸面结果。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **端到端优化省去一个步骤，却没有消除估计问题。** 网络不预测收益，因此不存在预测错误；它改为直接从同一段含噪历史数据中估计配置。与等权和逆波动率方法的比较，才会说明在这一投资范围中这种取舍是否值得。
# 2. **方法的关键在损失函数，而非网络结构。** 只有一层 LSTM 和线性输出层的网络，是能够处理序列的最小结构，因此这里刻意保持精简。该方法得以成立，是因为 Sharpe 比率关于权重可微，反向传播因而可以直接对其优化。
# 3. **实际换手率按权重绝对变化的一半计算**：成本压力测试安排在第18章；但未使用显式成本感知损失训练的 LSTM 可能产生大量换手。本节未提供与之可比的基线换手率数据。
# 4. **可解释性方面的取舍**：与“先预测、再优化”的方法不同，这里无法分别诊断信号失效和配置失效。
#
# **下一步**：`12_vlstm_portfolio` 会在 LSTM 编码器前加入 TFT 风格的变量选择模块；随后 `13_deepm_regime_robust` 会在此流程上加入 SoftMin 状态稳健损失和宏观图先验。
#
# **书中对应内容**：第17.8节讨论两阶段方法与端到端方法之间的取舍。
