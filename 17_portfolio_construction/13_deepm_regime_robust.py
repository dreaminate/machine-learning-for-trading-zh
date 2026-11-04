# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="deepm-regime-robust-deep-portfolio-management"></a>
#
# # DeePM：状态稳健的深度组合管理
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本 notebook 实现 DeePM 框架（Wood、Roberts 与 Zohren，2026），训练一个在不同市场状态下都具有稳健性的端到端组合策略。其核心创新是 SoftMin 目标：它惩罚任一滚动窗口中的差表现，而不只关注平均表现。
#
# **学习目标**：
# - 构建 DeePM 风格的策略，包含 FiLM 条件调制、变量选择和 LSTM 主干。
# - 根据资产类别分组构建宏观图先验。
# - 实现 SoftMin 稳健 Sharpe 目标函数。
# - 使用向前滚动验证和提前停止进行训练。
# - 将完整 DeePM 与去除 SoftMin 的消融版本及两个非深度学习基线进行比较
#   （等权、逆波动率）。
# - 评估危机状态与平稳状态下的表现。
#
# **书中对应内容**：第17章第17.8节（用于组合构建的深度学习）
#
# **前置条件**：`11_dl_portfolio_allocation`（可微 Sharpe 的概念）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""DeePM：通过按时间顺序评估实现状态稳健的组合管理。"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
from deepm.configs import FeatureConfig, ModelConfig, TrainingConfig
from deepm.dataset import DeepmWindowDataset, build_static_metadata
from deepm.features import build_feature_panel
from deepm.graph import adjacency_to_attn_mask, build_macro_adjacency
from deepm.inference import infer_risk_weights_rolling
from deepm.model import DeepmPolicy
from deepm.train import train_model
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from ml4t.diagnostic.evaluation.portfolio_analysis import annual_volatility, max_drawdown
from ml4t.diagnostic.metrics import sharpe_ratio
from torch.utils.data import DataLoader

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试覆盖这些值。
MAX_SYMBOLS = 0
MAX_ITERS = 500
SEQ_LEN = 84
D_MODEL = 64
SEED = 42
DEVICE = "auto"
TRADING_DAYS = 252  # 每年的交易时段数；下方年化指标均按此数值换算。

# %% [markdown]
# <a id="determinism"></a>
#
# ### 确定性
#
# 只有固定所有随机来源，相同代码运行两次才会得到相同权重。`set_global_seeds` 会固定 Python、NumPy 和 Torch 的随机状态；下方的 cuDNN 设置和 cuBLAS 工作区变量用于固定 GPU 内核，否则内核会按运行耗时选择算法，导致不同运行之间的结果变化。

# %%
if DEVICE == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# %% [markdown]
# <a id="2-etf-universe-with-asset-class-groups"></a>
#
# ## 2. 按资产类别分组的 ETF 投资范围
#
# DeePM 使用**宏观图先验**：同一资产类别内的资产彼此建立注意力连接，而不同类别之间的注意力受到限制。这样可将经济结构嵌入模型，无需模型从数据中自行学习分组。

# %%
US_EQUITY = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY"]
INTL_EQUITY = ["EFA", "EEM", "VEA", "VWO"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "IEF"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY"]

# %%
# 附带分组标签的资产投资范围。
ASSET_GROUPS = {}
ASSET_GROUPS.update({symbol: "us_equity" for symbol in US_EQUITY})
ASSET_GROUPS.update({symbol: "intl_equity" for symbol in INTL_EQUITY})
ASSET_GROUPS.update({symbol: "fixed_income" for symbol in FIXED_INCOME})
ASSET_GROUPS.update({symbol: "alternatives" for symbol in ALTERNATIVES})
ASSET_GROUPS.update({symbol: "sectors" for symbol in SECTORS})

UNIVERSE = list(ASSET_GROUPS.keys())
if MAX_SYMBOLS > 0:
    UNIVERSE = UNIVERSE[:MAX_SYMBOLS]
    ASSET_GROUPS = {k: v for k, v in ASSET_GROUPS.items() if k in UNIVERSE}

N_ASSETS = len(UNIVERSE)
N_GROUPS = len(set(ASSET_GROUPS.values()))
print(f"Universe: {N_ASSETS} ETFs across {N_GROUPS} asset-class groups")

# %% [markdown]
# <a id="3-load-prices-and-build-feature-panel"></a>
#
# ## 3. 加载价格并构建特征面板
#
# DeePM 特征仅根据每日收盘价计算：
# - 多周期的波动率标准化收益
# - 经过重新标准化的多尺度 MACD 信号
# - 对数价格的 z 分数
# - 使用滚动中位数和 MAD 进行稳健截尾

# %%
# 加载 ETF（数据读写边界使用 Polars，后续处理使用 pandas）。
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
prices.index = pd.to_datetime(prices.index)

# 要求每个日期的资产覆盖率至少达到80%。
coverage_threshold = max(1, int(prices.shape[1] * 0.8))
prices = prices.dropna(thresh=coverage_threshold)
N_ASSETS = prices.shape[1]
UNIVERSE = list(prices.columns)
ASSET_GROUPS = {k: v for k, v in ASSET_GROUPS.items() if k in UNIVERSE}

print(f"Price panel: {prices.shape[0]} dates × {prices.shape[1]} assets")

# %%
feat_cfg = FeatureConfig(
    vol_span=63,
    ret_horizons=(1, 21, 63, 252),
    macd_pairs=((8, 24), (16, 48), (32, 96)),
    zscore_windows=(21, 252),
    clip_window=252,
    include_existence=True,
)

panel = build_feature_panel(prices, feat_cfg)
print(f"Feature panel: T={len(panel.dates)}, N={len(panel.assets)}, F={len(panel.feature_names)}")
print(f"Features: {panel.feature_names}")

# %% [markdown]
# <a id="4-macro-graph-prior"></a>
#
# ## 4. 宏观图先验
#
# 同一资产类别组内的资产彼此相连，构成组内完全图。我们还基于经济关系添加跨组边：
# - 美国股票 ↔ 行业（行业是美国股票的子集）
# - 固定收益 ↔ 另类资产（避险资金流向优质资产的联系）

# %%
cross_edges = [
    ("us_equity", "sectors"),
    ("fixed_income", "alternatives"),
]

macro_graph = build_macro_adjacency(
    assets=panel.assets,
    asset_to_group=ASSET_GROUPS,
    cross_group_edges=cross_edges,
)

attn_mask = adjacency_to_attn_mask(macro_graph.adjacency)
attn_mask_tensor = torch.from_numpy(attn_mask)

print(f"Graph: {macro_graph.adjacency.sum()} edges (of {N_ASSETS**2} possible)")
print(f"Groups: {sorted(set(macro_graph.groups))}")

# %%
# 可视化邻接矩阵。
fig, ax = plt.subplots(figsize=(8, 7))
graph_density = float(macro_graph.adjacency.mean())
im = ax.imshow(
    macro_graph.adjacency.astype(float),
    cmap=ListedColormap([COLORS["silver_muted"], COLORS["blue"]]),
    aspect="equal",
)
ax.set_xticks(range(N_ASSETS))
ax.set_xticklabels(panel.assets, rotation=90, fontsize=7)
ax.set_yticks(range(N_ASSETS))
ax.set_yticklabels(panel.assets, fontsize=7)
print(f"The macro prior keeps {graph_density:.0%} of the possible attention links.")
ax.set_title("Attention links the macro prior permits, asset by asset")
show_with_alt(
    fig,
    "Binary matrix of the macro attention prior, assets on both axes, filled where an attention link is permitted and blank where the prior blocks it, with filled blocks along the asset-class groupings.",
)

# %% [markdown]
# <a id="5-trainvalidationtest-split-and-datasets"></a>
#
# ## 5. 训练/验证/测试集划分与数据集

# %%
dates = panel.dates
n_dates = len(dates)

train_end_date = dates[int(n_dates * 0.6)]
val_end_date = dates[int(n_dates * 0.8)]

print(f"Train: before {train_end_date:%Y-%m-%d}")
print(f"Val:   {train_end_date:%Y-%m-%d} to before {val_end_date:%Y-%m-%d}")
print(f"Test:  {val_end_date:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")

# %%
train_ds = DeepmWindowDataset(panel, seq_len=SEQ_LEN, end_date=train_end_date)
val_ds = DeepmWindowDataset(
    panel, seq_len=SEQ_LEN, start_date=train_end_date, end_date=val_end_date
)
test_ds = DeepmWindowDataset(panel, seq_len=SEQ_LEN, start_date=val_end_date)

assert train_ds.start_indices[-1] + SEQ_LEN <= val_ds.start_indices[0]
assert val_ds.start_indices[-1] + SEQ_LEN <= test_ds.start_indices[0]

train_endpoints = train_ds.start_indices + SEQ_LEN - 1
val_endpoints = val_ds.start_indices + SEQ_LEN - 1
test_endpoints = test_ds.start_indices + SEQ_LEN - 1
assert dates[train_endpoints].max() < train_end_date
assert dates[val_endpoints].min() >= train_end_date
assert dates[val_endpoints].max() < val_end_date
assert dates[test_endpoints].min() >= val_end_date
assert dates[test_endpoints].max() < dates[-1]

print(f"Train windows: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
print(
    f"Unique validation endpoints: {len(val_endpoints)} "
    f"({dates[val_endpoints[0]]:%Y-%m-%d} to {dates[val_endpoints[-1]]:%Y-%m-%d})"
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# %% [markdown]
# <a id="6-static-metadata"></a>
#
# ## 6. 静态元数据
#
# 为上下文编码器准备的各资产元数据：资产 ID、分组 ID 和估计交易成本。

# %%
# 按资产类别粗略估计的单边成本（基点）。
COST_BPS = {a: 5.0 for a in UNIVERSE}  # 高流动性 ETF：约5个基点
for a in ["SLV", "DBC", "EEM", "VWO", "HYG", "EMB"]:
    if a in COST_BPS:
        COST_BPS[a] = 10.0  # 流动性较低：约10个基点

static_meta = build_static_metadata(
    panel.assets,
    asset_to_group=ASSET_GROUPS,
    asset_to_cost_bps=COST_BPS,
)

print(f"Asset IDs: {static_meta.asset_ids.shape}")
print(f"Group IDs: {static_meta.group_ids.shape}")
print(f"Costs: {static_meta.costs.shape}")

# %% [markdown]
# <a id="7-model-configuration"></a>
#
# ## 7. 模型配置
#
# 本教学 notebook 使用较小规模的模型（`d_model=64`，论文中为128）。架构包含 DeePM 的全部组件：FiLM 条件调制、V-VSN 变量选择、LSTM 主干、带 Directed Delay 的横截面注意力，以及宏观图注意力。

# %%
model_cfg = ModelConfig(
    d_model=D_MODEL,
    n_heads=4,
    dropout=0.3,
    lstm_layers=1,
    temporal_mha_layers=1,
    cross_attention_heads=4,
    cross_attention_lag=1,
    macro_gnn_heads=4,
    asset_embedding_dim=16,
    group_embedding_dim=8,
    use_group_embedding=True,
    use_cost_in_context=True,
    vvsn_hidden_dim=64,
    adapter_hidden_mult=2,
)

model = DeepmPolicy(
    n_assets=N_ASSETS,
    n_features=len(panel.feature_names),
    n_groups=N_GROUPS,
    adjacency_mask=attn_mask_tensor,
    cfg=model_cfg,
)
model.to(DEVICE)

# 保留初始权重。第9节中的消融版本是在该模型训练完成后才构建的；
# 此时随机数流已经推进，若重新构建权重就会得到不同的初始值，
# 这样比较中就会同时出现两项差异，而不是一项。
initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

n_params = sum(p.numel() for p in model.parameters())
print(f"DeePM parameters: {n_params:,}")

# %% [markdown]
# <a id="8-training-with-softmin-robust-objective"></a>
#
# ## 8. 使用 SoftMin 稳健目标训练
#
# 核心损失函数通过 SoftMin 最大化汇总 Sharpe，同时惩罚最差滚动窗口的 Sharpe：
#
# $$\mathcal{L}(\theta) = -\text{SR}_{\text{pool}} - \lambda \cdot \text{SoftMin}_\tau(\{SR_b\})$$
#
# 该方法无需显式检测或标注市场状态，即可学习状态稳健性。


# %%
train_cfg = TrainingConfig(
    seq_len=SEQ_LEN,
    burn_in=21,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=1e-4,
    max_grad_norm=1.0,
    gamma_cost=0.5,
    softmin_tau=0.2,
    softmin_lambda=0.1,
    max_iters=MAX_ITERS,
    eval_every=25,
    metric_ema_alpha=0.45,
    metric_min_delta=0.001,
    early_stopping_patience=50,
    early_stopping_burn_in_iters=50,
    device=DEVICE,
)

print(f"Training for up to {MAX_ITERS} iterations...")
print(
    f"SoftMin temperature tau={train_cfg.softmin_tau} sets how sharply the penalty focuses on "
    "the weakest rolling window; a smaller value concentrates it on fewer windows."
)
print(
    f"SoftMin weight lambda={train_cfg.softmin_lambda} sets how much that penalty counts "
    "against the pooled Sharpe ratio the loss also maximizes."
)
print(
    f"Turnover weight gamma_cost={train_cfg.gamma_cost} scales the per-asset cost schedule "
    "the loss charges for changing weights."
)

# %%
best_state, history = train_model(
    model,
    train_loader=train_loader,
    val_loader=val_loader,
    static_meta=static_meta,
    cfg=train_cfg,
)

history_steps = list(history.steps)
history_train_objective = list(history.train_objective)
history_train_sharpe = list(history.train_sharpe_pool)
history_val_sharpe = list(history.val_sharpe_pool)

print(f"Training complete: {len(history_steps)} evaluation points")
if not best_state:
    raise RuntimeError("Training kept no checkpoint; every evaluation produced a NaN objective.")
valid_sharpes = [s for s in history_val_sharpe if not np.isnan(s)]
if valid_sharpes:
    print(f"Best validation Sharpe: {max(valid_sharpes):.3f}")

# %% [markdown]
# <a id="training-diagnostics"></a>
#
# ### 训练诊断

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.plot(
    history_steps,
    history_train_objective,
    label="Train objective",
    color=COLORS["blue"],
    alpha=0.8,
)
ax.set_xlabel("Iteration")
ax.set_ylabel("Objective (higher = better)")
ax.set_title("Training objective by iteration")
ax.legend()

ax = axes[1]
ax.plot(
    history_steps,
    history_train_sharpe,
    label="Train Sharpe",
    color=COLORS["blue"],
    alpha=0.8,
)
ax.plot(
    history_steps,
    history_val_sharpe,
    label="Validation Sharpe",
    color=COLORS["amber"],
    alpha=0.8,
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Pooled Sharpe")
ax.set_title("Training and validation pooled Sharpe by iteration")
ax.legend()

show_with_alt(
    fig,
    "Two panels against training iteration: the training objective on the left and the training and validation pooled Sharpe on the right, with a reference line at zero.",
)

# %% [markdown]
# 左侧面板显示的是损失函数取负后的目标值，因此越高越好，训练过程中预期会呈上升趋势。该值按每个评估小批次记录，而非在整个训练窗口上计算，所以不同记录点之间会有波动；应关注整体趋势，单次下跌并不代表趋势。
#
# 右侧面板用于决定何时停止训练。训练 Sharpe 可能继续上升，而验证 Sharpe 已趋于平稳；应保留验证 Sharpe 达到峰值时的检查点，而非最后一次迭代的检查点。

# %% [markdown]
# <a id="9-ablation-study"></a>
#
# ## 9. 消融研究
#
# 我们通过一次架构消融单独考察 SoftMin 惩罚项的作用，然后将两种 DeePM 配置与两个非深度学习基线进行比较：
#
# 1. **完整 DeePM** - SoftMin + 宏观图 + 全部组件
# 2. **无 SoftMin** - 架构相同，但使用普通 Sharpe 损失训练（$\lambda = 0$）
# 3. **等权** - $w_i = 1/N$，每日再平衡
# 4. **逆波动率** - $w_i \propto 1/\sigma_i^{21d}$，每日再平衡
#
# 本 notebook 未对 DeePM 架构中的各个组件（FiLM、V-VSN、Directed Delay）分别进行消融；本章引用 Wood、Roberts 与 Zohren（2026）的研究结果。

# %% [markdown]
# <a id="train-the-no-softmin-ablation"></a>
#
# ### 训练无 SoftMin 消融版本

# %%
model_no_softmin = DeepmPolicy(
    n_assets=N_ASSETS,
    n_features=len(panel.feature_names),
    n_groups=N_GROUPS,
    adjacency_mask=attn_mask_tensor,
    cfg=model_cfg,
)
# 从完整模型相同的初始权重开始，
# 确保两次运行之间唯一差异是损失函数中的 SoftMin 项。
model_no_softmin.load_state_dict(initial_state)
model_no_softmin.to(DEVICE)

nosm_cfg = TrainingConfig(
    seq_len=SEQ_LEN,
    burn_in=21,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=1e-4,
    max_grad_norm=1.0,
    gamma_cost=0.5,
    softmin_tau=0.2,
    softmin_lambda=0.0,  # 不使用 SoftMin 惩罚
    max_iters=MAX_ITERS,
    eval_every=25,
    early_stopping_patience=50,
    early_stopping_burn_in_iters=50,
    device=DEVICE,
)

# %%
print("Training the no-SoftMin ablation...")
best_state_nosm, history_nosm = train_model(
    model_no_softmin,
    train_loader=train_loader,
    val_loader=val_loader,
    static_meta=static_meta,
    cfg=nosm_cfg,
)
if not best_state_nosm:
    raise RuntimeError(
        "The ablation kept no checkpoint; every evaluation produced a NaN objective."
    )

# %% [markdown]
# <a id="compute-test-period-returns-for-all-models"></a>
#
# ### 计算所有模型的测试期收益

# %%
# 加载最佳模型状态。
model.load_state_dict(best_state)
model_no_softmin.load_state_dict(best_state_nosm)

# 在完整面板上进行滚动窗口推断（稍后再提取测试期）。
risk_signals_deepm = infer_risk_weights_rolling(
    model,
    panel,
    static_meta=static_meta,
    seq_len=SEQ_LEN,
    batch_size=256,
    device=DEVICE,
)

risk_signals_nosm = infer_risk_weights_rolling(
    model_no_softmin,
    panel,
    static_meta=static_meta,
    seq_len=SEQ_LEN,
    batch_size=256,
    device=DEVICE,
)

# %% [markdown]
# <a id="compute-net-returns-and-baselines"></a>
#
# ### 计算净收益和基线

# %%
# 远期原始收益。
raw_returns = prices.pct_change(fill_method=None).shift(-1)

# 将策略输出转换为损失函数所用的波动率缩放目标权重。
vol_scale = pd.DataFrame(panel.vol_scale, index=panel.dates, columns=panel.assets)
risk_weights_deepm = risk_signals_deepm * vol_scale
risk_weights_nosm = risk_signals_nosm * vol_scale

# 测试期掩码。
test_start = val_end_date
test_mask = (raw_returns.index >= test_start) & (raw_returns.index < raw_returns.index[-1])

# %% [markdown]
# <a id="common-net-return-function"></a>
#
# ### 通用净收益函数
#
# 对每个目标权重向量进行归一化，计算对应的远期收益，并对每种配置方法应用相同的单资产单边成本安排。


# %%
# DeePM 收益（按风险加权，并在资产之间等权）。
def portfolio_returns_from_weights(weights_df, returns_df, mask, cost_bps):
    """根据目标权重和各资产的单边成本计算净收益。"""
    w = weights_df.loc[mask]
    r = returns_df.loc[mask]
    # 对齐列。
    common = w.columns.intersection(r.columns)
    w, r = w[common], r[common]
    w = w.where(r.notna(), 0.0).fillna(0.0)
    r = r.fillna(0.0)
    # 对每个时间步的权重进行归一化（绝对值之和为1）。
    w_abs = w.abs()
    w_norm = w.div(w_abs.sum(axis=1).clip(lower=1e-8), axis=0)
    gross = (w_norm * r).sum(axis=1)
    prior = w_norm.shift(1).fillna(0.0)
    turnover = (w_norm - prior).abs()
    cost_rates = pd.Series(cost_bps, dtype=float).reindex(common).fillna(0.0) / 10_000.0
    costs = turnover.mul(cost_rates, axis=1).sum(axis=1)
    return gross - costs


# %% [markdown]
# <a id="held-out-allocator-returns"></a>
#
# ### 配置方法的留出期收益
#
# 对两个学习型策略和两个启发式基线应用通用函数。

# %%
deepm_returns = portfolio_returns_from_weights(risk_weights_deepm, raw_returns, test_mask, COST_BPS)
nosm_returns = portfolio_returns_from_weights(risk_weights_nosm, raw_returns, test_mask, COST_BPS)

# 等权基线。
ew_weights = pd.DataFrame(
    1.0 / len(raw_returns.columns), index=raw_returns.index, columns=raw_returns.columns
)
ew_returns = portfolio_returns_from_weights(ew_weights, raw_returns, test_mask, COST_BPS)
ew_returns.name = "EqualWeight"

# 逆波动率基线。
vol_21 = prices.pct_change().rolling(21, min_periods=5).std()
inv_vol = 1.0 / vol_21.clip(lower=1e-6)
iv_weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)
iv_returns = portfolio_returns_from_weights(iv_weights, raw_returns, test_mask, COST_BPS)
iv_returns.name = "InvVol"

# %% [markdown]
# <a id="10-performance-comparison"></a>
#
# ## 10. 表现比较


# %%
def compute_perf_metrics(r, name):
    """根据收益序列计算表现指标。

    收益列是日收益算术平均值的年化结果，而非复利增长率：它是旁边 Sharpe 比率的分子，
    因此两者需要结合解读。
    """
    r = r.dropna()
    if len(r) < 10:
        return {"Method": name, "Ann. Mean Return": "N/A", "Sharpe": "N/A", "Max DD": "N/A"}
    return {
        "Method": name,
        "Ann. Mean Return": f"{r.mean() * TRADING_DAYS:.1%}",
        "Ann. Vol": f"{annual_volatility(r.to_numpy(), TRADING_DAYS):.1%}",
        "Sharpe": f"{sharpe_ratio(r.to_numpy(), periods_per_year=TRADING_DAYS):.2f}",
        "Max DD": f"{max_drawdown(r.to_numpy()):.1%}",
    }


results = pd.DataFrame(
    [
        compute_perf_metrics(deepm_returns, "DeePM (full)"),
        compute_perf_metrics(nosm_returns, "DeePM (no SoftMin)"),
        compute_perf_metrics(ew_returns, "Equal Weight"),
        compute_perf_metrics(iv_returns, "Inverse Volatility"),
    ]
)
results

# %% [markdown]
# **发现**：该表是主要的留出期比较结果。验证阶段按每个窗口一个时间顺序终点进行检查点选择，留出期评估则对每个日期仅使用一次。由于这只是一次固定随机种子的 SoftMin 与无 SoftMin 消融，观测到的差距只能作为本次运行的证据，而不是 SoftMin 效应的总体估计。

# %%
fig, ax = plt.subplots(figsize=(10, 5))
method_returns = {
    "DeePM (full)": deepm_returns,
    "DeePM (no SoftMin)": nosm_returns,
    "Equal Weight": ew_returns,
    "Inverse Volatility": iv_returns,
}
method_colors = {
    "DeePM (full)": COLORS["blue"],
    "DeePM (no SoftMin)": COLORS["copper"],
    "Equal Weight": COLORS["amber"],
    "Inverse Volatility": COLORS["positive"],
}
for label, r in method_returns.items():
    cum = (1 + r.dropna()).cumprod()
    ax.plot(cum.index, cum.values, label=label, color=method_colors[label])

ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return")
ax.set_title("Held-out growth of four allocators, net of the cost schedule")
ax.legend()
show_with_alt(
    fig,
    "Four cumulative return paths over the holdout for the full DeePM policy, the no-SoftMin ablation, equal weight and inverse volatility, net of the per-asset cost schedule.",
)

# %% [markdown]
# **交易层面的含义**：应结合 Sharpe 和回撤解读期末财富。单个固定随机种子的路径可以启发稳健性假设，但不足以证明 SoftMin 项在不同随机种子或市场样本中都占优。

# %% [markdown]
# <a id="11-regime-sliced-evaluation"></a>
#
# ## 11. 按市场状态切片评估
#
# SoftMin 目标旨在缩小危机期与平稳期表现之间的差距。我们按实现波动率划分测试期，以评估状态稳健性。

# %%
# 使用 SPY 的21日滚动实现波动率作为市场状态指标。
spy_vol = prices["SPY"].pct_change().rolling(21).std() * np.sqrt(TRADING_DAYS)
spy_vol_test = spy_vol.loc[test_mask].dropna()
vol_median = spy_vol_test.median()

calm_mask = spy_vol_test <= vol_median
crisis_mask = spy_vol_test > vol_median

print(f"Regime split: {calm_mask.sum()} calm days, {crisis_mask.sum()} crisis days")
print(f"Volatility threshold (SPY 21d annualized): {vol_median:.1%}")


def regime_sharpe(r, mask):
    """在掩码指定的日期上计算年化 Sharpe 比率。"""
    rm = r.reindex(mask.index)[mask]
    if len(rm) < 10:
        return float("nan")
    return sharpe_ratio(rm.to_numpy(), periods_per_year=TRADING_DAYS)


regime_results = pd.DataFrame(
    [
        {
            "Method": name,
            "Calm Sharpe": f"{regime_sharpe(r, calm_mask):.2f}",
            "Crisis Sharpe": f"{regime_sharpe(r, crisis_mask):.2f}",
            "Gap": f"{regime_sharpe(r, calm_mask) - regime_sharpe(r, crisis_mask):.2f}",
        }
        for name, r in method_returns.items()
    ]
)
regime_results

# %% [markdown]
# 解读差距列时，要结合 SoftMin 实际优化的目标。该惩罚项提高表现最弱的*训练*窗口的 Sharpe 比率；这些窗口是训练期内连续的数据块，与 SPY 的波动率无关。这里的划分是在训练之后对留出期进行的诊断。因此，两种版本之间的差距无论朝哪个方向变化，都不与目标相矛盾；而且，单次固定随机种子的运行中差距的变化方向并不能估计 SoftMin 的效果。该列实际检验的是：在最弱训练窗口中表现得到改善的策略，在留出期波动较高的一半中是否也取得了相应的 Sharpe。

# %% [markdown]
# <a id="12-drawdown-analysis"></a>
#
# ## 12. 回撤分析

# %% [markdown]
# <a id="drawdown-helper"></a>
#
# ### 回撤辅助函数
#
# 将收益序列转换为回撤序列（峰值到谷值的比率减一）。


# %%
def _drawdown_series(r):
    cum = (1 + r.dropna()).cumprod()
    return cum / cum.cummax() - 1


# %% [markdown]
# <a id="persist-drawdown-panel"></a>
#
# ### 持久化回撤面板
#
# 持久化图表源数据，以便书籍仓库中的发布脚本
# (`~/ml4t/book/17_portfolio_construction/figures/scripts/generate_figure_17_9_deepm_drawdowns.py`)
# 无需重新运行此 notebook 即可生成图17.9。

# %%
dd_deepm = _drawdown_series(deepm_returns)
dd_nosm = _drawdown_series(nosm_returns)
dd_ew = _drawdown_series(ew_returns)

drawdowns_index = dd_deepm.index.union(dd_nosm.index).union(dd_ew.index).union(spy_vol_test.index)
drawdowns_panel = pd.DataFrame(
    {
        "deepm_full_dd": dd_deepm.reindex(drawdowns_index),
        "no_softmin_dd": dd_nosm.reindex(drawdowns_index),
        "equal_weight_dd": dd_ew.reindex(drawdowns_index),
        "spy_vol_21d_ann": spy_vol_test.reindex(drawdowns_index),
    },
    index=drawdowns_index,
)
drawdowns_panel.index.name = "timestamp"
drawdowns_panel = drawdowns_panel.reset_index()
drawdowns_panel["vol_median"] = float(vol_median)

drawdowns_path = get_output_dir(17, "deepm_regime_robust") / "drawdowns.parquet"
pl.from_pandas(drawdowns_panel).write_parquet(drawdowns_path)
print(
    f"Wrote {drawdowns_panel.shape[0]:,} rows to {drawdowns_path.parent.name}/{drawdowns_path.name}"
)

# %% [markdown]
# <a id="drawdown-and-volatility-plot"></a>
#
# ### 回撤与波动率图

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
plt.close(fig)

ax = axes[0]
for dd, label, linestyle, linewidth in [
    (dd_deepm, "DeePM (full)", "-", 1.6),
    (dd_nosm, "DeePM (no SoftMin)", "--", 1.4),
    (dd_ew, "Equal Weight", ":", 1.6),
]:
    ax.plot(
        dd.index,
        dd.values,
        label=label,
        color=method_colors[label],
        linestyle=linestyle,
        linewidth=linewidth,
    )
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
ax.set_ylabel("Drawdown")
print(
    f"Deepest held-out drawdown: full DeePM {dd_deepm.min():.1%}, "
    f"no-SoftMin ablation {dd_nosm.min():.1%}, equal weight {dd_ew.min():.1%}"
)
ax.set_title("Underwater paths of the two DeePM variants and equal weight")
ax.legend()

# %%
ax = axes[1]
ax.fill_between(
    spy_vol_test.index,
    0,
    spy_vol_test.values,
    color=COLORS["blue"],
    alpha=0.3,
    label="SPY Vol (21d ann.)",
)
ax.axhline(
    vol_median,
    color=COLORS["amber"],
    linestyle="--",
    linewidth=0.8,
    label=f"Median: {vol_median:.0%}",
)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
ax.set_ylabel("Volatility")
ax.set_xlabel("Date")
ax.set_title("SPY trailing annualized volatility, with its holdout median")
ax.legend()

# 创建图表后先将其关闭，以免内联后端在填充两个面板的两个单元格之间提前渲染；
# 显式显示后，图表才会出现在页面上。
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis: underwater curves for the two DeePM variants and equal weight on top, and SPY's trailing annualized volatility below, filled, with a dashed line at its median.",
)

# %% [markdown]
# **交易层面的含义**：当配置规模受到投资者承受能力和风险预算约束时，回撤形态与期末 Sharpe 同样重要。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 一个留出期上的四种配置方法：完整 DeePM 策略、采用相同架构但未使用 SoftMin 项训练的策略，以及两个无需拟合的配置方法。结果由三张表展示。
#
# 留出期表是汇总比较结果，已扣除损失函数训练时采用的逐资产成本安排。状态表则按 SPY 过去波动率的中位数划分相同收益，并分别报告两侧的 Sharpe 比率。
#
# 应将差距列视为诊断指标，而非目标函数本身的得分。SoftMin 奖励在训练窗口中 Sharpe 最低时提高该比率；它作用的窗口是训练期中连续的数据块，既看不到 SPY 的波动率，也不会惩罚这两种市场状态之间的表现差异。因此，即使策略改进了目标函数，也可能扩大此处的差距。该列检验的是：提高最弱训练窗口的表现，是否碰巧也产生了一个在留出期波动较高的一半中依然稳健的策略；这正是该方法值得研究的主张，但并非它直接优化的目标。回撤面板展示了支撑这两张表的收益路径。
#
# 以上结果均来自单一随机种子下的一次训练运行。两个网络即使只在一个损失项上不同，也可能因与该损失项无关的原因而产生差异；要区分这些因素，需要跨多个随机种子重复运行。本 notebook 展示的是该机制对一个已拟合策略的影响，而不是其效应大小。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **SoftMin 针对表现较弱的窗口路径**：在留出期表和状态切片表中比较完整版本与无 SoftMin 版本。这个单一随机种子的消融实验只能用于诊断，不能估计跨随机种子的效应。
# 2. **宏观图先验将跨资产注意力限制在资产类别内部，以及具有经济动因的跨类别连接上。** 这会将结构嵌入模型，而不是要求模型从数据中恢复分组；本 notebook 未检验该先验是否真正形成约束，也未将其与完全可学习的注意力矩阵进行比较。
# 3. **成本意识通过可微换手惩罚纳入训练**（$\gamma_{\text{cost}}$ 与其他训练设置一并打印，用于加权各资产的成本安排）。留出期评估随后会对归一化后的目标权重变化应用完整的单边基点成本安排，其中包括初始建仓交易。
# 4. **一次消融只隔离一种机制。** 固定架构、数据和随机种子，只关闭 SoftMin 惩罚项，才能将两行结果的差异归因于该惩罚项。若要用同样方法检验 FiLM、变量选择模块或 Directed Delay，则每个组件都需要单独进行一次训练；Wood、Roberts 和 Zohren（2026）报告了这些实验。
#
# **下一步**：第18章将用会随订单规模、价差和市场冲击而变化的成本模型，替代此处按资产统一收取的成本安排，以判断此类换手水平是否可承受。跨案例研究的配置方法比较见第20章
# ([`05_portfolio_allocation`](../20_strategy_synthesis/05_portfolio_allocation.ipynb)).
#
# **书中对应内容**：第17.8节详细讨论 DeePM 框架，包括 SoftMin 稳健目标及其与状态适应的联系。
