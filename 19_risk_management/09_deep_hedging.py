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
# <a id="deep-hedging-from-rules-to-learned-risk-controls"></a>
#
# # 深度对冲：从规则到学习式风险控制
# **Docker 镜像**：`ml4t-gpu`
#
# **第 19 章：风险管理**
# **章节对应**：第 19.7 节（自适应风险控制）
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示深度对冲（Buehler 等，2019）：神经网络在交易成本下学习对冲仓位，使终端损失的 CVaR 最小化。第 19.7 节根据规则（波动率目标控制、市场状态上限、止损）构建自适应风险控制；本笔记本则使用神经网络端到端优化相关的尾部风险目标，将风险度量（第 19.3 节）与学习式控制联系起来，但并不声称两种方法等价。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 模拟 GBM 路径，并计算 Black-Scholes delta，作为规则型基准
# - 构建输出对冲仓位的半循环神经网络
# - 使用可微的 CVaR 损失目标训练对冲模型
# - 在交易成本下比较学习式对冲与 delta 对冲
# - 根据与 delta 基准的距离分析模型学到的观望行为
#
# <a id="prerequisites"></a>
#
# ## 前置要求
# - 熟悉期权收益和 Black-Scholes delta 对冲
# - 已学习第 19.3 节中的 CVaR
# - 使用上文声明的固定 CUDA 环境
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：VaR/CVaR 度量（第 19.3 节，[`01_var_cvar`](01_var_cvar.ipynb)）
# - **本章内容**：自适应控制（第 19.7 节）、SHAP 诊断（[`05_trade_shap_diagnostics`](05_trade_shap_diagnostics.ipynb)）
# - **后续内容**：完整的强化学习介绍（第 21 章）、生产环境集成（[`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb)）
# - **参考文献**：Buehler 等（2019），《Deep Hedging》

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""在交易成本和尾部风险目标下进行深度对冲。"""

import os
import random

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from scipy.stats import norm

import utils.style  # noqa: F401
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值
N_PATHS = 50_000
N_STEPS = 30
S0 = 100.0
STRIKE = 100.0
MU = 0.05
SIGMA = 0.20
R = 0.0
DT = 1 / 252
COST_RATE = 0.001
CVAR_TAIL_PROBABILITY = 0.05
HIDDEN_SIZE = 32
N_EPOCHS = 100
LR = 5e-3
BATCH_SIZE = 2048
SEED = 42
SWEEP_SEED = 7_042
COST_SWEEP_EPOCHS = 10
COST_SWEEP_MAX_TRAIN_PATHS = 10_000
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
SIGNIFICANT_TRADE_THRESHOLD = 0.01

# %% [markdown]
# 发布流程要求 CUDA 必须可用，否则直接失败，并启用 PyTorch 严格确定性模式。
# 固定运行器会在 Python 启动前设置进程级 cuBLAS 和哈希参数。

# %%
if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
    raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 is required")
if os.environ.get("PYTHONHASHSEED") != str(SEED):
    raise RuntimeError(f"PYTHONHASHSEED={SEED} is required")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required; CPU fallback is disabled")
if torch.cuda.device_count() != 1:
    raise RuntimeError(f"Expected one visible CUDA device, found {torch.cuda.device_count()}")

torch.cuda.set_device(0)
torch.use_deterministic_algorithms(True, warn_only=False)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
set_global_seeds(SEED)
device = torch.device("cuda:0")

print(
    "GPU_DEVICE_PROOF "
    f"device_index={torch.cuda.current_device()} device_name={torch.cuda.get_device_name(0)!r} "
    "deterministic_algorithms=True cpu_fallback=False"
)

# %% [markdown]
# <a id="the-hedging-problem"></a>
#
# ## 对冲问题
#
# 第 19.7 节介绍了规则型自适应控制：波动率目标控制根据估计波动率调整仓位，市场状态上限在压力时期降低敞口，止损则在预设阈值处退出。每条规则都体现了人为判断，即仓位应如何响应市场条件。
#
# 深度对冲提出的问题是：如果直接优化仓位调整函数，会怎样？我们不再设计规则，而是定义目标——最小化终端损失的 CVaR——并让神经网络学习从市场信息到仓位的映射。
#
# <a id="formalization"></a>
#
# ### 形式化定义
#
# 做市商卖出一份欧式看涨期权，收取权利金 $p_0$，并在离散时点 $t_0, \ldots, t_{n-1}$ 交易标的资产进行对冲。终端 PnL 为：
#
# $$PL_T = p_0 - Z + \sum_{k=0}^{n-1} \delta_k (S_{k+1} - S_k) - C_T(\delta)$$
#
# 其中，$Z = \max(S_T - K, 0)$ 是期权收益，$\delta_k$ 是对冲仓位，$C_T(\delta)$ 则计入初始交易、每次再平衡，以及在 $S_T$ 处平掉最终标的仓位的成本。该看涨期权以现金结算，因此必须平掉对冲库存。在离散再平衡且存在交易成本的条件下，不可能实现完美对冲（每条路径都满足 $PL_T = 0$）。目标是控制终端 PnL 的左尾。

# %% [markdown]
# <a id="simulate-gbm-paths"></a>
#
# ### 模拟 GBM 路径


# %%
def simulate_gbm_paths(s0, mu, sigma, n_paths, n_steps, dt, seed=None):
    """模拟几何布朗运动价格路径。

    返回形状为 (n_paths, n_steps + 1) 的张量。
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=(n_paths, n_steps)).astype(np.float32)

    drift = (mu - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    log_returns = drift + vol * z
    log_prices = np.concatenate(
        [np.zeros((n_paths, 1), dtype=np.float32), np.cumsum(log_returns, axis=1)],
        axis=1,
    )
    return torch.tensor(s0 * np.exp(log_prices), device=device)


# %%
paths = simulate_gbm_paths(S0, MU, SIGMA, N_PATHS, N_STEPS, DT, seed=SEED)
print(f"Simulated {N_PATHS:,} paths, {N_STEPS} steps: shape {tuple(paths.shape)}")

# %% [markdown]
# <a id="black-scholes-pricing-and-delta"></a>
#
# ### Black-Scholes 定价与 delta


# %%
def bs_price_delta(spot, strike, tau, sigma, r=0.0):
    """向量化计算 Black-Scholes 看涨期权价格和 delta。

    所有输入均为 numpy 数组或标量。以 numpy 数组形式返回 (price, delta)。
    """
    spot = np.asarray(spot, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)

    eps = 1e-12
    sqrt_tau = np.sqrt(np.maximum(tau, eps))
    d1 = (np.log(np.maximum(spot, eps) / strike) + (r + 0.5 * sigma**2) * tau) / (
        sigma * sqrt_tau + eps
    )
    d2 = d1 - sigma * sqrt_tau

    price = spot * norm.cdf(d1) - strike * np.exp(-r * tau) * norm.cdf(d2)
    delta = norm.cdf(d1)

    return price.astype(np.float32), delta.astype(np.float32)


# %% [markdown]
# 为所有路径计算每个再平衡时点的 Black-Scholes delta。

# %%
# 每个时间步的剩余到期时间（逐步减少）
tau_grid = np.array([(N_STEPS - k) * DT for k in range(N_STEPS)], dtype=np.float32)

# 每条路径和每个时间步的 BS delta：shape (n_paths, n_steps)
spot_np = paths[:, :-1].cpu().numpy()
tau_broadcast = np.broadcast_to(tau_grid, spot_np.shape)
_, bs_delta = bs_price_delta(spot_np, STRIKE, tau_broadcast, SIGMA, R)
bs_delta_t = torch.tensor(bs_delta, device=device)

# 期权权利金（t=0 时的 BS 价格）
premium_scalar, _ = bs_price_delta(S0, STRIKE, N_STEPS * DT, SIGMA, R)
premium = torch.full((N_PATHS,), float(premium_scalar), device=device)

print(f"BS premium (t=0): {premium_scalar:.4f}")
print(f"BS delta range: [{bs_delta.min():.4f}, {bs_delta.max():.4f}]")

# %% [markdown]
# <a id="visualize-sample-paths-with-delta-overlay"></a>
#
# ### 可视化样本路径及其 delta 曲线

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=["Simulated underlying paths", "Black-Scholes delta"],
)

n_show = 5
path_colors = [
    COLORS["blue"],
    COLORS["copper"],
    COLORS["amber"],
    COLORS["positive"],
    COLORS["negative"],
]

# %% [markdown]
# 使用匹配颜色将每条实线价格路径与对应的虚线 delta 路径关联起来。

# %%
for i in range(n_show):
    fig.add_trace(
        go.Scatter(
            y=paths[i].cpu().numpy(),
            mode="lines",
            name=f"Path {i + 1}",
            legendgroup=f"path-{i}",
            line=dict(color=path_colors[i]),
            opacity=0.7,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            y=bs_delta[i],
            mode="lines",
            legendgroup=f"path-{i}",
            line=dict(color=path_colors[i], dash="dot"),
            opacity=0.7,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

# %% [markdown]
# 行权价参考线和坐标轴单位补全了双面板诊断图。

# %%
fig.add_hline(y=STRIKE, line_dash="dash", line_color=COLORS["silver_muted"], row=1, col=1)
fig.update_yaxes(title_text="Underlying price (currency units)", row=1, col=1)
fig.update_yaxes(title_text="Hedge ratio (shares per call)", range=[0, 1], row=2, col=1)
fig.update_xaxes(title_text="Rebalancing step", row=2, col=1)
fig.update_layout(
    title="Matched price and Black-Scholes delta trajectories",
    height=540,
    margin=dict(t=90, b=50),
)
show_plotly_with_alt(
    fig,
    "Sample simulated price paths with the Black-Scholes delta for each overlaid on a second axis, showing delta rising toward one as a path finishes in the money and falling toward zero when it does not.",
)

# %% [markdown]
# <a id="baseline-black-scholes-delta-hedging"></a>
#
# ## 基准：Black-Scholes delta 对冲
#
# 解析 delta 公式来自连续、无摩擦且波动率恒定的模型。这里实现的基准在本笔记本的离散网格上应用该公式，并计入与学习式对冲相同的开仓、再平衡和平仓成本。


# %%
def compute_hedge_pnl(positions, paths, payoff, premium, cost_rate=0.0):
    """计算对冲策略的终端 PnL。

    positions: (n_paths, n_steps)，各区间持有的股份
    paths: (n_paths, n_steps + 1)，包含终端价格
    payoff: (n_paths,)，到期时以现金结算的期权收益
    premium: (n_paths,)，收到的权利金
    cost_rate: 按比例收取的交易成本率
    """
    price_changes = paths[:, 1:] - paths[:, :-1]
    hedging_gains = (positions * price_changes).sum(dim=1)

    # 计入开仓、每次再平衡以及到期平仓成本。
    position_changes = torch.diff(
        torch.cat(
            [
                torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype),
                positions,
                torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype),
            ],
            dim=1,
        ),
        dim=1,
    )
    costs = (cost_rate * position_changes.abs() * paths).sum(dim=1)

    return premium - payoff + hedging_gains - costs


# %%
payoff = torch.relu(paths[:, -1] - STRIKE)

# %% [markdown]
# <a id="reporting-helpers"></a>
#
# ### 汇报辅助函数


# %%
def compute_cvar(pnl, tail_probability=0.05):
    """计算损失（等于 -PnL）的样本 CVaR（预期短缺）。"""
    losses = -pnl
    k = max(int(round(tail_probability * len(losses))), 1)
    worst, _ = torch.topk(losses, k=k, largest=True)
    return float(worst.mean().item())


# %% [markdown]
# 这些汇总辅助函数使未对冲、delta 对冲和学习式策略之间的结果保持可比。


# %%
def pnl_stats(pnl, label=""):
    """返回 PnL 统计量字典。"""
    return {
        "strategy": label,
        "mean": float(pnl.mean()),
        "std": float(pnl.std()),
        "cvar_95": compute_cvar(pnl, 0.05),
        "cvar_99": compute_cvar(pnl, 0.01),
        "min": float(pnl.min()),
    }


# 策略比较会等到最后使用测试集时再进行。

# %% [markdown]
# <a id="the-deep-hedger"></a>
#
# ## 深度对冲模型
#
# 根据 Buehler 等（2019）的做法，我们将每一步的对冲仓位参数化为：
#
# $$\delta_k = F_k(I_k, \delta_{k-1})$$
#
# 其中，$I_k$ 是信息集（价内外程度、距到期时间、隐含波动率、对数收益），$\delta_{k-1}$ 是前一步的仓位。每个时间步都有自己的 MLP $F_k$，因此该架构是*半循环*的：仓位向前传递，但除仓位变量外，没有共享隐藏状态，也没有通过时间反向传播。

# %% [markdown]
# 每个再平衡步骤采用相同的紧凑网络结构，但保留各自独立的权重。


# %%
def make_step_network(input_size, hidden_size):
    """构建一个时间步的仓位网络。"""
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, 1),
    )


# %% [markdown]
# 对冲模型会将前一步仓位向前传递，因此交易摩擦成为状态的一部分。


# %%
class DeepHedger(nn.Module):
    """半循环深度对冲网络。"""

    def __init__(self, n_steps, n_features, hidden_size=32, max_position=1.5):
        super().__init__()
        self.n_steps = n_steps
        input_size = n_features + 1
        self.nets = nn.ModuleList(
            [make_step_network(input_size, hidden_size) for _ in range(n_steps)]
        )
        self.max_position = max_position

    def forward(self, info):
        """将市场信息映射为区间对冲仓位。"""
        batch = info.shape[0]
        positions = []
        prev_pos = torch.zeros(batch, 1, device=info.device)
        for k in range(self.n_steps):
            x = torch.cat([info[:, k, :], prev_pos], dim=1)
            pos = self.nets[k](x)
            if self.max_position is not None:
                pos = torch.tanh(pos) * self.max_position
            positions.append(pos)
            prev_pos = pos
        return torch.cat(positions, dim=1)


# %% [markdown]
# <a id="cvar-as-differentiable-training-objective"></a>
#
# ## 将 CVaR 作为可微训练目标
#
# 第 19.3 节将 CVaR 定义为评估尾部损失的一致性风险度量。现在我们将它作为训练的*损失函数*。关键是 Rockafellar-Uryasev 表示：
#
# $$\text{CVaR}_{1-q}(L) = \min_w \left[ w + \frac{1}{q} \mathbb{E}\left[(L - w)_+\right] \right]$$
#
# 其中，$L = -PL_T$，$q$ 是由 `CVAR_TAIL_PROBABILITY` 设置的尾部概率。阈值 $w$ 与对冲策略联合学习，而不是通过分位数计算；正是这一点使目标函数可微，因而可以训练。
#
# 该表达式所最小化的数值，并不等同于验证集和测试路径上报告的样本 CVaR。优化过程求得的是使期望值最优的 $w$；报告值则是实际观测到的最差结果的均值。随着样本增大，两者会趋于一致，但在任何有限样本下都不能互换。


# %%
class CVaRLoss(nn.Module):
    """通过 OCE 表示构建可微 CVaR 损失。

    在最小化解处，可学习阈值 w 对应一个 VaR 分位数。
    """

    def __init__(self, tail_probability=0.05):
        super().__init__()
        self.tail_probability = tail_probability
        self.w = nn.Parameter(torch.tensor(0.0))

    def forward(self, pnl):
        """计算损失（等于 -pnl）的 CVaR。"""
        losses = -pnl
        excess = torch.relu(losses - self.w)
        return self.w + excess.mean() / self.tail_probability


# %% [markdown]
# <a id="prepare-training-data"></a>
#
# ## 准备训练数据
#
# 每一步的信息集 $I_k$ 包括：
# - **对数价内外程度**：$\log(S_k / K)$，表示期权价格相对于行权价的位置
# - **距到期时间**：$\tau_k$，归一化后的剩余时间
# - **隐含波动率代理**：GBM 下为常数 $\sigma$（真实数据应使用市场 IV）
# - **对数收益**：$\log(S_k / S_{k-1})$，表示近期价格变动


# %%
def prepare_info(paths, strike, sigma, n_steps, dt):
    """为深度对冲模型构建信息张量。

    返回形状为 (n_paths, n_steps, 4) 的张量。
    """
    spot = paths[:, :-1]  # (n_paths, n_steps)

    log_moneyness = torch.log(spot / strike)
    tau = (
        torch.tensor(
            [(n_steps - k) * dt for k in range(n_steps)], device=paths.device, dtype=paths.dtype
        )
        .unsqueeze(0)
        .expand(spot.shape[0], -1)
    )
    vol = torch.full_like(spot, sigma)
    log_ret = torch.zeros_like(spot)
    log_ret[:, 1:] = torch.log(paths[:, 1:-1] / paths[:, :-2])

    return torch.stack([log_moneyness, tau, vol, log_ret], dim=2).float()


# %%
info = prepare_info(paths, STRIKE, SIGMA, N_STEPS, DT)
print(f"Information tensor: {tuple(info.shape)} [log_moneyness, tau, vol, log_return]")

# %% [markdown]
# 模拟器生成彼此独立的路径，因此三个数据划分的区别只在于各自用途不同。训练集用于拟合策略；验证集用于监控优化过程并进行探索性的成本扫描。主策略固定之前不会触碰测试路径，固定之后也只使用一次。
#
# 这里无需设置隔离期，原因需要明确：隔离期用于阻止前瞻标签跨越时间边界。这里的路径是相互独立的抽样，而非从同一序列切分而来，因此不存在这种重叠；真实数据中则会存在。

# %%
n_train = int(TRAIN_FRACTION * N_PATHS)
n_validation = int(VALIDATION_FRACTION * N_PATHS)
n_test = N_PATHS - n_train - n_validation
train_idx = slice(0, n_train)
validation_idx = slice(n_train, n_train + n_validation)
test_idx = slice(n_train + n_validation, N_PATHS)

info_train, info_validation, info_test = info[train_idx], info[validation_idx], info[test_idx]
paths_train, paths_validation, paths_test = paths[train_idx], paths[validation_idx], paths[test_idx]
payoff_train = payoff[train_idx]
payoff_validation, payoff_test = payoff[validation_idx], payoff[test_idx]
premium_train = premium[train_idx]
premium_validation, premium_test = premium[validation_idx], premium[test_idx]

print(f"Train: {n_train:,} | Validation: {n_validation:,} | Test: {n_test:,} paths")

# %% [markdown]
# <a id="training"></a>
#
# ## 训练
#
# 每次发布运行都会从头训练。笔记本没有缓存或检查点分支。Adam 会同时更新策略和 OCE 阈值；梯度裁剪用于限制极端批次的影响。

# %% [markdown]
# 重置所有模型状态和打乱状态，使不同成本扫描处理之间具有可比性。


# %%
def reset_torch_training_state(seed):
    """在构建模型前重置 CPU 和 CUDA 生成器。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# %% [markdown]
# 每个训练轮次都使用显式 CUDA 生成器，以便可复现地确定路径顺序。


# %%
def train_one_epoch(model, criterion, optimizer, tensors, cost_rate, generator):
    """运行一个随机打乱数据的训练轮次，并返回平均 OCE 损失。"""
    info_set, paths_set, payoff_set, premium_set = tensors
    model.train()
    permutation = torch.randperm(len(info_set), device=device, generator=generator)
    weighted_loss = 0.0
    observations = 0
    for start in range(0, len(info_set), BATCH_SIZE):
        idx = permutation[start : start + BATCH_SIZE]
        positions = model(info_set[idx])
        pnl = compute_hedge_pnl(
            positions, paths_set[idx], payoff_set[idx], premium_set[idx], cost_rate
        )
        loss = criterion(pnl)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        batch_size = len(idx)
        weighted_loss += loss.item() * batch_size
        observations += batch_size
    return weighted_loss / observations


# %% [markdown]
# 评估报告经验样本 CVaR，而不是重复使用学习得到的 OCE 阈值。


# %%
def evaluate_hedger(model, info_set, paths_set, payoff_set, premium_set, cost_rate):
    """返回仓位和终端 PnL，不更新模型状态。"""
    model.eval()
    with torch.no_grad():
        positions = model(info_set)
        pnl = compute_hedge_pnl(positions, paths_set, payoff_set, premium_set, cost_rate)
    return positions, pnl


# %%
N_FEATURES = info.shape[2]
reset_torch_training_state(SEED)
main_generator = torch.Generator(device="cuda").manual_seed(SEED)
model = DeepHedger(N_STEPS, N_FEATURES, hidden_size=HIDDEN_SIZE).to(device)
criterion = CVaRLoss(tail_probability=CVAR_TAIL_PROBABILITY).to(device)
optimizer = torch.optim.Adam(list(model.parameters()) + list(criterion.parameters()), lr=LR)
training_tensors = (info_train, paths_train, payoff_train, premium_train)
train_oce_losses = []
validation_cvar_losses = []

if next(model.parameters()).device != device or info_train.device != device:
    raise RuntimeError("Model and training tensors must reside on cuda:0")
print(f"TORCH_MODEL_DEVICE_PROOF model={next(model.parameters()).device} data={info_train.device}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Architecture: {N_STEPS} MLPs, each ({N_FEATURES}+1) -> {HIDDEN_SIZE} -> {HIDDEN_SIZE} -> 1")

# %% [markdown]
# 验证集只用于监控已固定的训练计划，不用于选择训练轮次。

# %%
for epoch in range(N_EPOCHS):
    train_loss = train_one_epoch(
        model, criterion, optimizer, training_tensors, COST_RATE, main_generator
    )
    _, validation_pnl = evaluate_hedger(
        model,
        info_validation,
        paths_validation,
        payoff_validation,
        premium_validation,
        COST_RATE,
    )
    validation_cvar = compute_cvar(validation_pnl, CVAR_TAIL_PROBABILITY)
    train_oce_losses.append(train_loss)
    validation_cvar_losses.append(validation_cvar)
    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(
            f"Epoch {epoch + 1:3d}/{N_EPOCHS} | Train OCE: {train_loss:.4f} | "
            f"Validation sample CVaR: {validation_cvar:.4f}"
        )

print(f"MAIN_TRAINING_COMPUTE_PROOF epochs={N_EPOCHS} cache_used=False device={device}")

# %% [markdown]
# <a id="learning-curves"></a>
#
# ### 学习曲线
#
# 对数尺度展示优化过程中的比例变化。两条曲线度量的是相关但不同的量：拟合期间的小批次 OCE 和验证集上的样本 CVaR。

# %%
all_curve_losses = np.array(train_oce_losses + validation_cvar_losses)
if np.any(all_curve_losses <= 0):
    raise RuntimeError("Learning-curve log scale requires positive tail losses")
fig = go.Figure()
fig.add_trace(
    go.Scatter(y=train_oce_losses, name="Train OCE", mode="lines", line=dict(color=COLORS["blue"]))
)
fig.add_trace(
    go.Scatter(
        y=validation_cvar_losses,
        name="Validation sample CVaR",
        mode="lines",
        line=dict(color=COLORS["copper"]),
    )
)
fig.update_layout(
    title="Tail loss falls quickly and then flattens",
    xaxis_title="Training epoch",
    yaxis_title="Tail loss (PnL units, log scale)",
    yaxis_type="log",
    height=380,
    margin=dict(t=90, b=55),
)
show_plotly_with_alt(
    fig,
    "Training and validation tail loss against epoch on a log scale. The training curve starts several times higher than the validation curve, both fall steeply over the first twenty epochs, and from there the two run together and flat.",
)

# %% [markdown]
# 显著交易次数统计包括开仓、每次再平衡以及到期清算。


# %%
def mean_significant_trades(positions, threshold):
    """统计整个生命周期内绝对规模超过阈值的平均交易次数。"""
    zeros = torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
    lifecycle = torch.cat([zeros, positions, zeros], dim=1)
    return float((torch.diff(lifecycle, dim=1).abs() > threshold).float().sum(dim=1).mean())


# %% [markdown]
# <a id="transaction-cost-sensitivity"></a>
#
# ## 交易成本敏感性
#
# 每个成本水平都会使用相同训练路径重新训练一项策略，并在验证路径上评分。每次拟合前都会重置初始化和小批次顺序，因此不同成本水平间的差异来自成本，而非随机数流的状态。这里不会使用测试路径。

# %%
cost_levels = [0.0, 0.0001, 0.0005, 0.001, 0.005]
sweep_n_train = min(COST_SWEEP_MAX_TRAIN_PATHS, n_train)
sweep_training_tensors = (
    info_train[:sweep_n_train],
    paths_train[:sweep_n_train],
    payoff_train[:sweep_n_train],
    premium_train[:sweep_n_train],
)
print(f"Cost sweep training: {sweep_n_train:,} paths, {COST_SWEEP_EPOCHS} epochs per cost")

# %% [markdown]
# 每个处理都返回尾部损失，以及匹配的 delta 对冲交易次数基准。


# %%
def train_cost_level(cost_rate):
    """使用匹配的随机种子训练一个成本处理方案，并在验证路径上评估。"""
    reset_torch_training_state(SWEEP_SEED)
    generator = torch.Generator(device="cuda").manual_seed(SWEEP_SEED)
    sweep_model = DeepHedger(N_STEPS, N_FEATURES, hidden_size=HIDDEN_SIZE).to(device)
    sweep_loss = CVaRLoss(tail_probability=CVAR_TAIL_PROBABILITY).to(device)
    sweep_optimizer = torch.optim.Adam(
        list(sweep_model.parameters()) + list(sweep_loss.parameters()), lr=LR
    )
    sweep_training_args = (sweep_model, sweep_loss, sweep_optimizer, sweep_training_tensors)
    for _ in range(COST_SWEEP_EPOCHS):
        train_one_epoch(*sweep_training_args, cost_rate, generator)
    positions, deep_pnl = evaluate_hedger(
        sweep_model,
        info_validation,
        paths_validation,
        payoff_validation,
        premium_validation,
        cost_rate,
    )
    delta_pnl = compute_hedge_pnl(
        bs_delta_t[validation_idx],
        paths_validation,
        payoff_validation,
        premium_validation,
        cost_rate,
    )
    return {
        "cost": cost_rate,
        "delta_cvar": compute_cvar(delta_pnl, CVAR_TAIL_PROBABILITY),
        "deep_cvar": compute_cvar(deep_pnl, CVAR_TAIL_PROBABILITY),
        "delta_mean_trades": mean_significant_trades(
            bs_delta_t[validation_idx], SIGNIFICANT_TRADE_THRESHOLD
        ),
        "deep_mean_trades": mean_significant_trades(positions, SIGNIFICANT_TRADE_THRESHOLD),
    }


# %%
cost_results = []
for cost in cost_levels:
    print(f"COST_SWEEP_MODEL_START cost={cost:.4f} seed={SWEEP_SEED}")
    result = train_cost_level(cost)
    cost_results.append(result)
    print(
        f"COST_SWEEP_MODEL_COMPUTE_PROOF cost={cost:.4f} seed={SWEEP_SEED} "
        f"deep_cvar={result['deep_cvar']:.4f} deep_trades={result['deep_mean_trades']:.2f}"
    )
print(f"COST_SWEEP_COMPUTE_PROOF models={len(cost_results)} cache_used=False")

# %% [markdown]
# 成本水平是以基点表示的分类处理，而非拟合出的连续曲线。这个简短、预算匹配的扫描用于诊断对成本的响应，而不是给收敛后的策略排序。

# %%
cost_labels = [f"{10_000 * row['cost']:.0f}" for row in cost_results]
deep_cvars = [row["deep_cvar"] for row in cost_results]
delta_cvars = [row["delta_cvar"] for row in cost_results]
deep_trades_by_cost = [row["deep_mean_trades"] for row in cost_results]
delta_trades_by_cost = [row["delta_mean_trades"] for row in cost_results]
fig = make_subplots(rows=1, cols=2, subplot_titles=["Validation tail loss", "Trading activity"])
fig.add_trace(
    go.Scatter(x=cost_labels, y=delta_cvars, name="Delta Hedge", line=dict(color=COLORS["blue"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=cost_labels, y=deep_cvars, name="Deep Hedge", line=dict(color=COLORS["copper"])),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(x=cost_labels, y=delta_trades_by_cost, name="Delta trades", marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(x=cost_labels, y=deep_trades_by_cost, name="Deep trades", marker_color=COLORS["copper"]),
    row=1,
    col=2,
)
fig.update_xaxes(title_text="Transaction cost (basis points)", type="category")
fig.update_yaxes(title_text="95% CVaR loss (PnL units)", row=1, col=1)
fig.update_yaxes(title_text="Significant lifecycle trades per path", row=1, col=2)
fig.update_layout(
    title="Matched initialization and batch order isolate the cost treatment",
    barmode="group",
    height=430,
    margin=dict(t=95, b=60),
)
show_plotly_with_alt(
    fig,
    "Tail loss against cost level for freshly trained policies, rising as costs rise, with the learned policy's advantage over the delta hedge widening at the higher cost levels.",
)

# %% [markdown]
# 自动生成的扫描解读会区分观测到的端点变化与单调变化。

# %% tags=["results"]
trade_differences = np.diff(deep_trades_by_cost)
monotone_text = "monotone" if np.all(trade_differences <= 0) else "not monotone"
display(
    Markdown(
        f"Across this short matched-seed validation sweep, deep-policy activity changes from "
        f"**{deep_trades_by_cost[0]:.1f}** to **{deep_trades_by_cost[-1]:.1f}** significant "
        f"lifecycle trades per path and is **{monotone_text}** across intermediate costs. "
        "The limited training budget makes this a sensitivity diagnostic, not evidence of robust "
        "performance dominance."
    )
)

# %% [markdown]
# <a id="results-the-three-way-comparison"></a>
#
# ## 结果：三方比较
#
# 模型拟合和探索已经结束，策略也已固定。现在只在测试路径上评估一次，并与未对冲期权和承担相同成本的 Black-Scholes delta 对冲进行比较。
#
# 这项比较能够说明三者在 delta 对冲所假设模型生成的路径上的表现。这是对基准最公平的比较条件，却最不能代表真实市场：几何布朗运动没有跳跃、波动率聚类或波动率漂移，而学习式对冲最可能在这些条件下与公式对冲产生差异。

# %%
deep_positions, pnl_deep = evaluate_hedger(
    model, info_test, paths_test, payoff_test, premium_test, COST_RATE
)
pnl_delta_test = compute_hedge_pnl(
    bs_delta_t[test_idx], paths_test, payoff_test, premium_test, COST_RATE
)
pnl_no_hedge_test = premium_test - payoff_test
results = [
    pnl_stats(pnl_no_hedge_test, "No Hedge"),
    pnl_stats(pnl_delta_test, f"Delta Hedge (cost={COST_RATE})"),
    pnl_stats(pnl_deep, f"Deep Hedge (cost={COST_RATE})"),
]
print(f"SEALED_TEST_OPEN_PROOF paths={n_test} evaluations=1 post_selection=True")

# %% [markdown]
# 测试指标由结果对象生成，因此重新运行后不会与结果脱节。

# %% tags=["results"]
result_lines = [
    "| Strategy | Mean PnL | PnL std. dev. | 95% CVaR loss |",
    "|:--|--:|--:|--:|",
]
for row in results:
    result_lines.append(
        f"| {row['strategy']} | {row['mean']:.4f} | {row['std']:.4f} | {row['cvar_95']:.4f} |"
    )
display(Markdown("\n".join(result_lines)))

# %% [markdown]
# 经验 CDF 可避免未对冲策略中大量相同结果点掩盖两种对冲策略的分布。右侧子图放大了对冲策略最差的十分位区间，这正是 CVaR 差异发挥作用之处。

# %% [markdown]
# 对终端 PnL 排序后，可得到经验分布函数的坐标。


# %%
def empirical_cdf(values):
    """返回排序后的观测值及其经验累计概率。"""
    x = np.sort(values.detach().cpu().numpy())
    return x, np.arange(1, len(x) + 1) / len(x)


# %%
distribution_series = [
    (pnl_no_hedge_test, "No Hedge", COLORS["negative"]),
    (pnl_delta_test, "Delta Hedge", COLORS["blue"]),
    (pnl_deep, "Deep Hedge", COLORS["copper"]),
]
figure_winner = min(results, key=lambda row: row["cvar_95"])["strategy"].split(" (")[0]
fig = make_subplots(rows=1, cols=2, subplot_titles=["Full distribution", "Worst-decile detail"])
for pnl_data, name, color in distribution_series:
    x, y = empirical_cdf(pnl_data)
    fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color)), row=1, col=1)
    if name != "No Hedge":
        mask = y <= 0.10
        fig.add_trace(
            go.Scatter(x=x[mask], y=y[mask], name=name, line=dict(color=color), showlegend=False),
            row=1,
            col=2,
        )

# %% [markdown]
# 虚线竖线区分收益与亏损；点线标示 CVaR 目标所计算的尾部区间。

# %%
for column in (1, 2):
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["silver_muted"], row=1, col=column)
fig.add_hline(y=0.05, line_dash="dot", line_color=COLORS["silver_muted"], row=1, col=2)
fig.update_xaxes(title_text="Terminal PnL (currency units)")
fig.update_yaxes(title_text="Cumulative probability", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="Cumulative probability", range=[0, 0.10], row=1, col=2)
fig.update_layout(
    title="The lower tail is where the three strategies differ most",
    height=420,
    margin=dict(t=95, b=60),
)
show_plotly_with_alt(
    fig,
    "Cumulative distributions of terminal profit and loss for the unhedged option, the delta hedge and the deep hedge, with the lower tail magnified in a second panel. The unhedged curve is far wider; the two hedged curves separate mainly in the tail.",
)

# %% [markdown]
# 下方解读根据测试结果自动计算，而非手工输入，因此不会与上方数值脱节。

# %% tags=["results"]
deep_result = results[2]
delta_result = results[1]
mean_relation = "higher" if deep_result["mean"] > delta_result["mean"] else "lower"
dispersion_relation = "wider" if deep_result["std"] > delta_result["std"] else "narrower"
tail_relation = "lower" if deep_result["cvar_95"] < delta_result["cvar_95"] else "higher"
display(
    Markdown(
        f"On the test paths, the deep hedge has **{mean_relation} mean PnL**, a "
        f"**{dispersion_relation} standard deviation**, and **{tail_relation} expected shortfall** "
        "than delta hedging. Those three can move independently: a policy trained to minimize the "
        "tail is free to accept more dispersion elsewhere, and reporting only one of them would "
        "hide the trade it made."
    )
)

# %% [markdown]
# <a id="conditional-inaction-diagnostic"></a>
#
# ## 条件观望诊断
#
# 比例成本可能使不交易在经济上更有利。这里 Black-Scholes delta 只是一个基准，并非学习式策略未观测到的无摩擦目标。按与该基准的距离分析仓位调整幅度，只能描述相关性，不能确定最优不交易区间。

# %% [markdown]
# 固定的基准差距分箱使不同运行之间的条件汇总具有可比性。


# %%
def conditional_inaction_diagnostic(positions, benchmark_delta, threshold):
    """根据与 delta 基准的差距，汇总模型学到的仓位调整和观望行为。"""
    zeros = torch.zeros(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
    previous = torch.cat([zeros, positions[:, :-1]], dim=1)
    gap = (benchmark_delta - previous).abs().detach().cpu().numpy().ravel()
    adjustment = (positions - previous).abs().detach().cpu().numpy().ravel()
    edges = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.50, np.inf])
    labels = ["0-.02", ".02-.05", ".05-.10", ".10-.20", ".20-.50", ".50+"]
    bin_index = np.digitize(gap, edges[1:-1], right=False)
    rows = []
    for index, label in enumerate(labels):
        selected = adjustment[bin_index == index]
        rows.append(
            {
                "benchmark_gap": label,
                "mean_adjustment": None if len(selected) == 0 else float(selected.mean()),
                "inaction_share": None
                if len(selected) == 0
                else float((selected <= threshold).mean()),
                "observations": len(selected),
            }
        )
    return pl.DataFrame(rows)


# %%
delta_test = bs_delta_t[test_idx]
inaction_df = conditional_inaction_diagnostic(
    deep_positions, delta_test, SIGNIFICANT_TRADE_THRESHOLD
)
empty_bins = inaction_df.filter(pl.col("observations") == 0)["benchmark_gap"].to_list()
if empty_bins:
    raise RuntimeError(f"Conditional inaction diagnostic has empty bins: {empty_bins}")
deep_mean_trades = mean_significant_trades(deep_positions, SIGNIFICANT_TRADE_THRESHOLD)
delta_mean_trades = mean_significant_trades(delta_test, SIGNIFICANT_TRADE_THRESHOLD)
small_gap_inaction = inaction_df[0, "inaction_share"]
large_gap_inaction = inaction_df[-1, "inaction_share"]
if np.isclose(small_gap_inaction, large_gap_inaction):
    inaction_title = "Inaction is similar at small and large delta-benchmark gaps"
elif small_gap_inaction > large_gap_inaction:
    inaction_title = "Inaction is higher for small than large delta-benchmark gaps"
else:
    inaction_title = "Inaction is lower for small than large delta-benchmark gaps"

# %%
observation_counts = inaction_df["observations"].to_numpy().reshape(-1, 1)
fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean learned adjustment", "Inaction share"])
fig.add_trace(
    go.Bar(
        x=inaction_df["benchmark_gap"],
        y=inaction_df["mean_adjustment"],
        customdata=observation_counts,
        hovertemplate="Gap %{x}<br>Adjustment %{y:.3f}<br>n=%{customdata[0]}<extra></extra>",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Bar(
        x=inaction_df["benchmark_gap"],
        y=inaction_df["inaction_share"],
        customdata=observation_counts,
        hovertemplate="Gap %{x}<br>Inaction %{y:.1%}<br>n=%{customdata[0]}<extra></extra>",
        marker_color=COLORS["copper"],
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 比例纵轴和标题会注明设定的阈值以及两端的比较结果。

# %%
fig.update_xaxes(title_text="Absolute pre-trade gap from delta benchmark")
fig.update_yaxes(title_text="Adjustment (shares per call)", row=1, col=1)
fig.update_yaxes(
    title_text=f"Share with adjustment <= {SIGNIFICANT_TRADE_THRESHOLD:.2f}",
    tickformat=".0%",
    range=[0, 1],
    row=1,
    col=2,
)
fig.update_layout(
    title=inaction_title,
    height=410,
    showlegend=False,
    margin=dict(t=95, b=60),
)
show_plotly_with_alt(
    fig,
    "Share of steps with no significant position change, bucketed by distance from the delta benchmark. Inaction is highest when the policy sits close to the benchmark and falls as the gap widens.",
)

# %% [markdown]
# 下方说明报告计算得到的相关性、样本量及其识别局限。

# %% tags=["results"]
display(
    Markdown(
        f"At the disclosed **{SIGNIFICANT_TRADE_THRESHOLD:.2f}-share threshold**, inaction is "
        f"**{small_gap_inaction:.1%}** in the narrowest gap bucket "
        f"(n={inaction_df[0, 'observations']:,}) and **{large_gap_inaction:.1%}** in the widest "
        f"(n={inaction_df[-1, 'observations']:,}). This conditional association does not "
        "identify a no-transaction region. Across the full lifecycle, the deep and delta policies "
        f"average **{deep_mean_trades:.1f}** and **{delta_mean_trades:.1f}** significant trades."
    )
)

# %% [markdown]
# <a id="deployment-notes"></a>
#
# ### 部署说明
#
# 目前有两点使其还不能部署。策略是在与其对比的同一个模型生成的路径上训练的，因此这里没有检验它面对真实价格行为时的表现，例如跳跃、波动率聚类，或对冲需要交易时点差恰好扩大。此外，学习式策略在训练未见状态下没有任何保证：面对与训练数据完全不同的输入，它仍会输出一个仓位；若网络外部没有约束，该仓位就不受限制。
#
# 因此，生产环境封装应记录每项输入和每个输出仓位；使用时间严格晚于训练数据的市场数据进行验证；只在明确定义的触发条件下再拟合，而非按固定计划执行；并通过硬性敞口、止损和单日亏损限额约束策略，不依赖网络自身是否遵守。第 19.8 节介绍了这一框架。

# %%
print(f"Paths: {N_PATHS:,} | Steps: {N_STEPS} | Cost rate: {COST_RATE}")
print(f"Training epochs: {N_EPOCHS} | Model params: {sum(p.numel() for p in model.parameters()):,}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **风险度量必须可微，网络才能以其为目标训练。** 通常计算的 CVaR 是最差结果的均值，需要使用分位数，因此没有梯度。优化确定性等价形式用优化器求得的阈值替代分位数，从而将同一量转化为目标函数。正是这种改写使本笔记本的整个方法成为可能。
#
# 2. **报告经验度量，而非目标函数的数值。** 被最小化的数值是基于学习所得阈值的期望；值得报告的数值是实际观测到的最差结果均值。两者只会在极限情况下收敛，若把前者当作后者报告，就会夸大实际效果。
#
# 3. **对整个生命周期计入成本，包括最终平仓。** 如果不计入到期时平仓的成本，对冲策略就会因持有仓位而获得不应有的奖励；与实际平仓的基准比较时，也会在不知不觉中偏袒该策略。
#
# 4. **在同一个生成模型上训练和比较，会让比较结果最缺乏信息量。** 这些路径来自推导 delta 对冲所依据的模型，这是对基准最公平的条件。学习式策略原本最可能体现差异的情形——跳跃、波动率聚类以及对冲必须交易时点差扩大——在该模型构造中都不存在。
#
# 5. **同时查看均值、离散程度和尾部。** 为了降低尾部风险而训练的策略，可能会接受其他部分更大的方差。这正是它被要求作出的权衡，单独报告三者中的任何一个都会掩盖这一点。
#
# 6. **在得到识别之前，涌现行为只能视为相关性。** 当学习式策略接近 delta 基准时，交易会减少，这与理论预测的无交易区间相似。但相似并不等于就是该区间，这里没有任何分析能够将两者区分开来。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 每条路径均由几何布朗运动模拟生成。真实收益的尾部更厚，波动率会聚类并出现跳跃，而该策略从未见过这些现象。
# - 成本采用固定比例费率。真实成本会随交易规模和波动率上升，而对冲恰恰会在这时交易最多；因此，当前成本模型在最该体现成本影响的情况下反而最宽松。
# - 这里只涉及一种期权、一个行权价、一个到期日和一个波动率。对于其中任意条件变化时策略如何表现，这里都没有说明。
# - 成本扫描使用较少的训练轮数和路径数量，因此其水平只能表示变化方向，不能与主策略直接比较。
# - 比较只基于一次测试抽样。样本量虽大，但仍只是来自单一生成模型的一次抽样。
#
# **下一步**：第 21 章将进一步介绍本笔记本借鉴的策略优化方法，以及单次目标函数不需要的探索和信用分配机制。
#
# **教材对应内容**：第 19 章第 19.7 节；Buehler、H.、Gonon、L.、Teichmann、J. 和 Wood、B.，《Deep Hedging》，*Quantitative Finance* 19(8)，1271-1291。
