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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="continuous-and-time-series-causal-discovery"></a>
#
# # 连续型与时间序列因果发现
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
#
# **教材参考**：第 15 章 §15.6（从观测数据中进行因果发现）。
#
# 本 notebook 在一个包含七只 ETF 的面板上比较连续型 DAG 学习和时间序列发现方法，重点展示最终图结构对假设的依赖程度。
#
# **为什么要比较不同的发现方法？**
#
# PC、FCI 和 PCMCI 等基于约束的方法通过检验条件独立性来恢复图结构或等价类，具体取决于各自的假设。它们存在以下局限：
# 1. **组合爆炸**：检验所有可能的边计算成本很高。
# 2. **离散决策**：不能使用基于梯度的优化。
# 3. **可扩展性有限**：难以处理大量变量。
#
# 比较的方法包括：
# - **NOTEARS**：学习同期线性 DAG。
# - **VAR-LiNGAM**：学习滞后和瞬时线性结构。
# - **PCMCI**：进行多变量条件独立性发现。
# - **Granger 检验**：作为成对预测筛查。
#
# **学习目标**：
# - LO1：理解 NOTEARS 的 DAG 学习形式。
# - LO2：将同期和滞后发现方法应用于金融时间序列。
# - LO3：在正确进行多重检验的前提下比较基于评分和基于约束的方法。
# - LO4：通过 bootstrap 分析评估边的稳定性。
#
# **预备条件**：通过 [`07_tigramite_time_series`](07_tigramite_time_series.ipynb) 了解基于约束的发现方法；准备第 2 章数据流程生成的 ETF OHLCV 数据。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 设置与配置

# %%
"""比较连续型 DAG 学习与时间序列因果发现。"""

import io
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from causallearn.search.FCMBased.lingam import VARLiNGAM
from IPython.display import display
from scipy import linalg, optimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
N_SAMPLES = 2000
MAX_LAG = 3
N_BOOTSTRAP = 100
SEED = 42
BLOCK_SIZE = 20
SYNTHETIC_SAMPLE_SIZE = 0
RETURN_SAMPLE_LIMIT = 0
NOTEARS_LAMBDA1 = 0.05
NOTEARS_MAX_ITER = 100
BOOTSTRAP_MAX_ITER = 30
GRANGER_MAX_LAG = 5
START_DATE = "2015-01-01"
END_DATE = "2024-06-01"

# %%

set_global_seeds(SEED)

print("Continuous and Time-Series Causal Discovery")
print(f"Bootstrap iterations: {N_BOOTSTRAP}")

# %% [markdown]
# <a id="2-the-notears-algorithm"></a>
#
# ## 2. NOTEARS 算法
#
# 下方实现由本 notebook 自行编写；其余方法均从外部导入：VAR-LiNGAM 来自 `causal-learn`，PCMCI 及其偏相关检验来自 `tigramite`，Granger 检验来自 `statsmodels`。读者可能会预期 `causal-learn` 提供 NOTEARS，但该库并未包含 NOTEARS，因此需要自行实现一个连续优化基准。这也适合教学：增广拉格朗日循环足够简短，便于阅读，而无环约束正是该方法的核心思想。
#
# **NOTEARS**（Zheng 等，2018）将 DAG 学习重新表述为：
#
# $$\min_W \frac{1}{2n} \|X - XW\|_F^2 + \lambda \|W\|_1$$
# $$\text{subject to } h(W) = \text{tr}(e^{W \circ W}) - d = 0$$
#
# 其中：
# - $W$ 是加权邻接矩阵（W[i,j] = 边 i→j）。
# - $h(W) = 0$ 是**无环约束**（利用矩阵指数的迹技巧）。
# - $\ell_1$ 惩罚项会产生稀疏性。
#
# 关键在于：$h(W) = 0$ 当且仅当 $W$ 表示 DAG。这样就将组合优化问题转化为连续且可微的问题。


# %%
def _notears_objectives(X, n, d):
    """构建 NOTEARS 最小二乘损失和无环约束。

    两者均返回 ``(value, gradient)``，以便将增广拉格朗日子问题交给平滑优化器求解（Zheng 等，2018）。
    """

    def loss(W):
        R = X - X @ W
        value = 0.5 / n * np.sum(R**2)
        grad = -1.0 / n * X.T @ R
        return value, grad

    def h(W):
        # h(W) = tr(exp(W∘W)) - d；当且仅当 W 编码一个 DAG 时，该值为零。
        E = linalg.expm(W * W)
        value = np.trace(E) - d
        grad = E.T * W * 2
        return value, grad

    return loss, h


# %% [markdown]
# 每个增广拉格朗日步骤都会在邻接矩阵的正部分和负部分上求解一个平滑且有界的优化问题。


# %%
def _solve_notears_subproblem(w_est, d, loss, h, rho, alpha, lambda1):
    """求解一个 NOTEARS 增广拉格朗日子问题。"""

    def adjacency(w):
        return (w[: d * d] - w[d * d :]).reshape(d, d)

    def objective(w):
        W = adjacency(w)
        loss_val, g_loss = loss(W)
        h_cur, g_h = h(W)
        value = loss_val + 0.5 * rho * h_cur**2 + alpha * h_cur + lambda1 * w.sum()
        g_smooth = g_loss + (rho * h_cur + alpha) * g_h
        gradient = np.concatenate((g_smooth + lambda1, -g_smooth + lambda1), axis=None)
        return value, gradient

    bounds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    solution = optimize.minimize(objective, w_est, method="L-BFGS-B", jac=True, bounds=bounds)
    W_new = adjacency(solution.x)
    return solution.x, W_new, h(W_new)[0]


# %% [markdown]
# 外层循环会逐步增大无环惩罚，直到图满足平滑 DAG 约束；随后对较小系数应用阈值，以得到便于阅读的稀疏图。


# %%
def notears_linear(
    X: np.ndarray,
    lambda1: float = 0.1,
    max_iter: int = 100,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
    w_threshold: float = 0.3,
) -> np.ndarray:
    """通过增广拉格朗日方法进行 NOTEARS 线性 DAG 学习（Zheng 等，2018）。

    在平滑无环约束 ``h(W) = 0`` 下最小化带 L1 惩罚项的最小二乘目标。每个子问题都使用 L-BFGS-B 求解，并通过 ``(W+, W-)`` 正负部分拆分使 L1 项可微；随后逐步增大 ``rho``，直到满足约束。
    """
    n, d = X.shape
    loss, h = _notears_objectives(X, n, d)
    rho, alpha, h_val = 1.0, 0.0, np.inf
    w_est = np.zeros(2 * d * d)
    W_est = np.zeros((d, d))

    for _ in range(max_iter):
        while rho < rho_max:
            w_new, W_new, h_new = _solve_notears_subproblem(w_est, d, loss, h, rho, alpha, lambda1)
            if h_new > 0.25 * h_val:
                rho *= 10
            else:
                break
        w_est, W_est, h_val = w_new, W_new, h_new
        alpha += rho * h_val
        if h_val <= h_tol or rho >= rho_max:
            break

    W_est[np.abs(W_est) < w_threshold] = 0
    return W_est


# %% [markdown]
# <a id="3-var-lingam-combining-var-with-non-gaussianity"></a>
#
# ## 3. VAR-LiNGAM：结合 VAR 与非高斯性
#
# **VAR-LiNGAM** 将线性非高斯无环模型扩展到时间序列：
# 1. 拟合 VAR 模型以捕捉滞后关系。
# 2. 对残差应用 ICA，以识别瞬时因果顺序。
# 3. 利用非高斯性进行识别（不同于高斯方法）。
#
# 我们先拟合一个显式的 ridge-VAR 筛查，展示滞后回归步骤；再使用 `causal-learn` 中完整的 VAR-LiNGAM 实现进行结构发现。

# %% [markdown]
# <a id="explicit-var-screen"></a>
#
# ### 显式 VAR 筛查
#
# 单滞后 ridge VAR 提供了一个有意保持简单的参照。它估计滞后预测系数，但并不声称解决 LiNGAM 中 ICA 的排列与尺度问题。


# %%
def ridge_var_screen(
    X: np.ndarray,
    threshold: float = 0.1,
) -> np.ndarray:
    """估计单滞后 ridge VAR 系数矩阵，用于比较。"""
    _, d = X.shape
    Y = X[1:]
    X_lagged = X[:-1]

    B_lag = np.zeros((d, d))
    for j in range(d):
        model = Ridge(alpha=1.0)
        model.fit(X_lagged, Y[:, j])
        B_lag[j, :] = model.coef_

    B_lag[np.abs(B_lag) < threshold] = 0
    return B_lag


# %% [markdown]
# <a id="library-implementation-causal-learn"></a>
#
# ### causal-learn 库的实现
#
# `causal-learn` 库提供可用于实际工作的 `VARLiNGAM` 实现，可拟合指定的单滞后 VAR、对创新项应用 DirectLiNGAM 以确定瞬时顺序，并可选择剪枝；全部只需三行代码。


# %%
def var_lingam_library(
    X: np.ndarray,
    lags: int = 1,
    threshold: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """通过 causal-learn 执行 VAR-LiNGAM：先拟合完整 VAR，再对残差应用 DirectLiNGAM。"""
    model = VARLiNGAM(lags=lags, criterion=None, prune=True, random_state=SEED)
    model.fit(X)

    B0 = model.adjacency_matrices_[0].copy()
    B_lag = model.adjacency_matrices_[1].copy()

    B0[np.abs(B0) < threshold] = 0
    B_lag[np.abs(B_lag) < threshold] = 0
    return B0, B_lag


# %% [markdown]
# <a id="4-block-bootstrap-for-stability-analysis"></a>
#
# ## 4. 使用区块 Bootstrap 分析稳定性
#
# 连续型 DAG 估计容易受到噪声影响。我们通过区块 bootstrap（保留自相关）评估边的稳定性，查看每条边出现的频率。


# %%
def block_bootstrap_indices(n: int, block_size: int = 20) -> np.ndarray:
    """生成保留时间依赖性的区块 bootstrap 索引。

    参数：
        n：时间序列长度。
        block_size：连续区块的大小。

    返回：
        Bootstrap 重采样索引。
    """
    n_blocks = n // block_size + 1
    # 有放回地抽取区块。
    block_starts = np.random.randint(0, n - block_size + 1, size=n_blocks)
    # 拼接各区块。
    indices = np.concatenate([np.arange(start, start + block_size) for start in block_starts])
    return indices[:n]  # 截取到原始长度。


# %% [markdown]
# 将加权邻接矩阵转换为边集合，用于评估和稳定性计数。


# %%
def extract_edges(W: np.ndarray, labels: list, threshold: float = 0.0) -> set:
    """将邻接矩阵中的边提取为元组集合。"""
    edges = set()
    for i in range(len(labels)):
        for j in range(len(labels)):
            if abs(W[i, j]) > threshold:
                edges.add((labels[i], labels[j]))
    return edges


# %% [markdown]
# <a id="5-synthetic-validation-with-known-ground-truth"></a>
#
# ## 5. 使用已知真实结构进行合成验证
#
# 在应用于真实数据之前，我们先在已知因果结构的合成数据上验证这些方法，衡量其精确率和灵敏度。

# %% [markdown]
# 数据生成器采用 NOTEARS 所针对的线性 SEM（Zheng 等，2018）：噪声方差相等且尺度为 1，系数沿已知 DAG 累积传递：X0 -> X1 -> X2、X0 -> X2、X2 -> X3 -> X4。下游变量继承父节点的方差，因此方差排序与因果顺序一致，仅凭观测数据即可识别边的方向。

# %%
print("\n=== SYNTHETIC VALIDATION ===\n")

n_synthetic = SYNTHETIC_SAMPLE_SIZE if SYNTHETIC_SAMPLE_SIZE > 0 else N_SAMPLES
TRUE_EDGES = {(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)}

np.random.seed(SEED)
X_syn = np.zeros((n_synthetic, 5))
X_syn[:, 0] = np.random.randn(n_synthetic)
X_syn[:, 1] = 0.8 * X_syn[:, 0] + np.random.randn(n_synthetic)
X_syn[:, 2] = 0.7 * X_syn[:, 0] + 0.8 * X_syn[:, 1] + np.random.randn(n_synthetic)
X_syn[:, 3] = 0.9 * X_syn[:, 2] + np.random.randn(n_synthetic)
X_syn[:, 4] = 0.8 * X_syn[:, 3] + np.random.randn(n_synthetic)

# %%
# 运行 NOTEARS，并根据已知真实结构计算精确率和灵敏度。
W_syn = notears_linear(X_syn, lambda1=0.05, max_iter=50)
discovered_edges = extract_edges(W_syn, list(range(5)))

tp = len(discovered_edges & TRUE_EDGES)
fp = len(discovered_edges - TRUE_EDGES)
fn = len(TRUE_EDGES - discovered_edges)
precision = tp / max(len(discovered_edges), 1)
sensitivity = tp / len(TRUE_EDGES)
f1_score = 2 * precision * sensitivity / max(precision + sensitivity, 1e-6)

print(f"  Discovered: {discovered_edges}")
print(f"  TP={tp}, FP={fp}, FN={fn}")
print(f"  Precision: {precision:.1%}, Sensitivity: {sensitivity:.1%}, F1: {f1_score:.2f}")

SYNTHETIC_RESULTS = {"precision": precision, "sensitivity": sensitivity, "f1": f1_score}

# %% [markdown]
# <a id="6-load-financial-time-series-data"></a>
#
# ## 6. 加载金融时间序列数据
#
# 使用多资产 ETF 收益率发现因果结构。

# %%
print("\n=== LOADING DATA ===\n")

# 配置。
ASSETS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM", "XLF"]

# 加载 ETF 数据。
etf_data = load_etfs()

# 筛选资产和日期范围。
start_dt = datetime.fromisoformat(START_DATE)
end_dt = datetime.fromisoformat(END_DATE)

etf_data = etf_data.filter(
    (pl.col("symbol").is_in(ASSETS))
    & (pl.col("timestamp") >= start_dt)
    & (pl.col("timestamp") <= end_dt)
)


# %%
# 透视为宽格式。
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
)

# 常规表格转换保留在 Polars 中。只有在下方估计器和显示接口处才转换为 NumPy 或 pandas。
ASSETS = [asset for asset in ASSETS if asset in prices.columns]
returns = prices.select(
    "timestamp",
    *[(pl.col(asset) / pl.col(asset).shift(1) - 1).alias(asset) for asset in ASSETS],
).drop_nulls()

if RETURN_SAMPLE_LIMIT > 0:
    returns = returns.tail(RETURN_SAMPLE_LIMIT)

print(f"Assets: {ASSETS}")
sample_start = datetime.fromisoformat(str(returns["timestamp"].min()))
sample_end = datetime.fromisoformat(str(returns["timestamp"].max()))
print(f"Sample period: {sample_start} to {sample_end}")
print(f"Observations: {len(returns)}")

# 保留原始收益率，使每个 bootstrap 重采样都能重新拟合自己的缩放器。下方的全样本变换仅用于描述整个时期的估计结果。
X_raw = returns.select(ASSETS).to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

print(f"\nData shape: {X.shape}")

# %% [markdown]
# <a id="7-apply-notears-with-bootstrap-stability"></a>
#
# ## 7. 应用 NOTEARS 并分析 Bootstrap 稳定性

# %%
print("\n=== NOTEARS CAUSAL DISCOVERY WITH STABILITY ===\n")

# 在全量数据上应用 NOTEARS。
lambda1 = NOTEARS_LAMBDA1
W_notears = notears_linear(X, lambda1=lambda1, max_iter=NOTEARS_MAX_ITER)

# 创建邻接 DataFrame。
adj_df = pd.DataFrame(W_notears, index=ASSETS, columns=ASSETS)

print("Discovered Adjacency Matrix (NOTEARS):")
display(adj_df.round(3))

# 统计全样本中的边数。
full_sample_edges = extract_edges(W_notears, ASSETS)
n_edges = len(full_sample_edges)
print(f"\nTotal edges discovered: {n_edges}")

# Bootstrap 稳定性分析。
print(f"\nBootstrap stability ({N_BOOTSTRAP} iterations)...")
edge_counts = defaultdict(int)
progress_step = max(N_BOOTSTRAP // 10, 1)
for b in range(N_BOOTSTRAP):
    boot_indices = block_bootstrap_indices(len(X), BLOCK_SIZE)
    X_boot = StandardScaler().fit_transform(X_raw[boot_indices])
    W_boot = notears_linear(X_boot, lambda1=lambda1, max_iter=BOOTSTRAP_MAX_ITER)
    for i, source in enumerate(ASSETS):
        for j, target in enumerate(ASSETS):
            if abs(W_boot[i, j]) > 0:
                edge_counts[(source, target)] += 1
    if (b + 1) % progress_step == 0 or b + 1 == N_BOOTSTRAP:
        print(f"  completed {b + 1}/{N_BOOTSTRAP} bootstrap fits")

# %%
# 报告边的稳定性。
bootstrap_edges = []
for edge, count in sorted(edge_counts.items(), key=lambda x: -x[1]):
    freq = count / N_BOOTSTRAP
    if freq >= 0.3:
        in_full_sample = edge in full_sample_edges
        print(
            f"  {edge[0]} → {edge[1]}: {freq:.0%} "
            f"({'CONSENSUS' if freq >= 0.5 else 'sample-sensitive'}, "
            f"{'full graph' if in_full_sample else 'bootstrap only'})"
        )
        bootstrap_edges.append(
            {
                "Source": edge[0],
                "Target": edge[1],
                "Frequency": freq,
                "Consensus": freq >= 0.5,
                "In_Full_Sample": in_full_sample,
            }
        )

n_consensus = sum(1 for e in bootstrap_edges if e["Consensus"])
n_confirmed = sum(1 for e in bootstrap_edges if e["Consensus"] and e["In_Full_Sample"])
print(f"\nBootstrap-consensus edges (>=50%): {n_consensus}")
print(f"Full-sample edges confirmed by bootstrap: {n_confirmed} / {n_edges}")

# %% [markdown]
# <a id="8-apply-var-lingam-for-time-series-structure"></a>
#
# ## 8. 使用 VAR-LiNGAM 发现时间序列结构
#
# 我们在相同数据上比较显式 ridge-VAR 筛查与 `causal-learn` 的结构估计。只有库实现的估计使用了 DirectLiNGAM，因此两者重叠的边表明预测筛查与结构设定之间存在一致性。

# %%
print("\n=== RIDGE-VAR LAGGED SCREEN ===\n")

B_lag_screen = ridge_var_screen(X, threshold=0.1)

print("Lagged Predictive Coefficients (B1, lag-1):")
display(pd.DataFrame(B_lag_screen, index=ASSETS, columns=ASSETS).round(3))

# %%
print("\n=== VAR-LiNGAM: CAUSAL-LEARN LIBRARY ===\n")

B0, B_lag = var_lingam_library(X, lags=1, threshold=0.1)

inst_df = pd.DataFrame(B0, index=ASSETS, columns=ASSETS)
lag_df = pd.DataFrame(B_lag, index=ASSETS, columns=ASSETS)

print("Instantaneous Effects (B0):")
display(inst_df.round(3))
print("\nLagged Effects (B1, lag-1):")
display(lag_df.round(3))

# %% [markdown]
# 比较不同实现发现的边是否一致。

# %%
screen_lag_edges = set()
for i in range(len(ASSETS)):
    for j in range(len(ASSETS)):
        if abs(B_lag_screen[j, i]) > 0:
            screen_lag_edges.add((ASSETS[i], ASSETS[j]))

library_lag_edges = set()
for i in range(len(ASSETS)):
    for j in range(len(ASSETS)):
        if abs(B_lag[j, i]) > 0:
            library_lag_edges.add((ASSETS[i], ASSETS[j]))

shared = screen_lag_edges & library_lag_edges
print(f"Ridge-screen-only edges: {len(screen_lag_edges - library_lag_edges)}")
print(f"VAR-LiNGAM-only edges: {len(library_lag_edges - screen_lag_edges)}")
print(f"Shared edges: {len(shared)}")

# %%
# 识别滞后因果边（来自库实现）。
lag_edges = []
for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        if abs(B_lag[j, i]) > 0:  # B_lag[j,i] 表示 t-1 时刻的 i → t 时刻的 j。
            lag_edges.append(
                {
                    "Source": f"{source}(t-1)",
                    "Target": f"{target}(t)",
                    "Weight": B_lag[j, i],
                }
            )

if lag_edges:
    lag_edges_df = pd.DataFrame(lag_edges).sort_values("Weight", key=abs, ascending=False)
    print("\nDiscovered Lagged Causal Edges (causal-learn VARLiNGAM):")
    display(lag_edges_df.head(10))

# %% [markdown]
# <a id="9-pcmci-on-the-same-universe"></a>
#
# ## 9. 在相同资产集合上运行 PCMCI
#
# `07_tigramite_time_series` 在 4 种资产（SPY、IEF、GLD、VIX）上运行 PCMCI。为公平比较，这里使用与上方 NOTEARS、VAR-LiNGAM 和 Granger 方法相同的 7 资产面板运行 PCMCI。

# %%
print("\n=== PCMCI ON 7-ASSET PANEL ===\n")

dataframe = pp.DataFrame(X, var_names=ASSETS)
parcorr = ParCorr(significance="analytic")
pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr)
pcmci_results = pcmci.run_pcmci(tau_max=MAX_LAG, pc_alpha=0.05)

# 对所有源变量-目标变量-滞后假设统一进行校正。7 × 7 × 3 的检验族包含 147 项检验，其中也包括每条序列自身的滞后项。
p_matrix = pcmci_results["p_matrix"]
val_matrix = pcmci_results["val_matrix"]
n_vars = len(ASSETS)
total_possible = n_vars * n_vars * MAX_LAG
lagged_p = p_matrix[:, :, 1 : MAX_LAG + 1]
_, pcmci_q_flat, _, _ = multipletests(lagged_p.reshape(-1), alpha=0.05, method="fdr_bh")
pcmci_q_matrix = pcmci_q_flat.reshape(lagged_p.shape)

# %% [markdown]
# 仅保留经 FDR 校正后显著的滞后连边，再汇总其条件关联强度。这些仍是候选连边，而非已识别的因果效应。

# %%
pcmci_sig_links = 0
pcmci_link_details = []
effect_sizes = []

for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        for tau in range(1, MAX_LAG + 1):
            q_value = pcmci_q_matrix[i, j, tau - 1]
            if q_value < 0.05:
                pcmci_sig_links += 1
                effect_sizes.append(abs(val_matrix[i, j, tau]))
                pcmci_link_details.append(
                    f"  {source}(t-{tau}) → {target}: "
                    f"val={val_matrix[i, j, tau]:.3f}, q={q_value:.4f}"
                )

# %% [markdown]
# 比较校正前后的发现数量，并报告校正后仍保留的效应大小。

# %%
pcmci_raw_links = int((lagged_p < 0.05).sum())
print(f"Raw significant lagged links at 5%: {pcmci_raw_links}/{total_possible}")
print(f"FDR-significant lagged links at 5%: {pcmci_sig_links}/{total_possible}")
for detail in sorted(pcmci_link_details):
    print(detail)

if effect_sizes:
    effect_sizes = np.array(effect_sizes)
    print(
        f"\nEffect sizes (|partial corr|): min={effect_sizes.min():.3f}, "
        f"median={np.median(effect_sizes):.3f}, max={effect_sizes.max():.3f}"
    )
    print(f"Links with |val| > 0.10: {(effect_sizes > 0.10).sum()}")

# %% [markdown]
# <a id="10-compare-with-granger-causality-fdr-corrected"></a>
#
# ## 10. 与 Granger 因果检验比较（经过 FDR 校正）
#
# **多重检验校正**：
# - 7 种资产对应 42 个有向变量对（$i \rightarrow j$，其中 $i \neq j$）。
# - 每一对都对截至滞后阶数 5 的所有系数进行一次联合检验。
# - Benjamini-Hochberg 校正控制这 42 项变量对检验的 FDR。

# %%
# 成对 Granger 因果检验。
print("\n=== GRANGER CAUSALITY WITH FDR CORRECTION ===\n")

all_granger_tests = []
max_lag_granger = GRANGER_MAX_LAG
n_pairs = len(ASSETS) * (len(ASSETS) - 1)

for i, source in enumerate(ASSETS):
    for j, target in enumerate(ASSETS):
        if i != j:
            data = returns.select([target, source]).to_numpy()
            with redirect_stdout(io.StringIO()):
                result = grangercausalitytests(data, maxlag=max_lag_granger)
            joint_p = result[max_lag_granger][0]["ssr_ftest"][1]
            all_granger_tests.append(
                {
                    "Source": source,
                    "Target": target,
                    "P_value_raw": joint_p,
                }
            )

print(f"Computed {len(all_granger_tests)} pairwise Granger tests")
assert len(all_granger_tests) == n_pairs

# %%
# 应用 FDR 校正（Benjamini-Hochberg）。
granger_edges = []
if all_granger_tests:
    granger_df = pd.DataFrame(all_granger_tests)
    rejected, p_corrected, _, _ = multipletests(
        granger_df["P_value_raw"].values, method="fdr_bh", alpha=0.05
    )
    granger_df["P_value_FDR"] = p_corrected
    granger_df["Significant_FDR"] = rejected

    n_raw = sum(granger_df["P_value_raw"] < 0.05)
    n_fdr = sum(rejected)
    print(f"  Uncorrected significant: {n_raw}, FDR-corrected: {n_fdr}")

    significant_edges = granger_df[granger_df["Significant_FDR"]].sort_values("P_value_FDR")
    if len(significant_edges) > 0:
        print("\nFDR-Significant Granger Edges:")
        display(significant_edges[["Source", "Target", "P_value_raw", "P_value_FDR"]])
        granger_edges = significant_edges.to_dict("records")
    else:
        print("\nNo edges survive FDR correction.")

# %% [markdown]
# <a id="11-method-summary-and-comparison"></a>
#
# ## 11. 方法总结与比较

# %%
print("\n=== METHOD SUMMARY ===\n")

methods_summary = {
    "Method": ["NOTEARS", "VAR-LiNGAM", "Granger (FDR)", "PCMCI"],
    "Type": ["Continuous DAG", "ICA-based", "Predictive test", "Constraint-based"],
    "Edges_Found": [
        n_edges,
        int(np.sum(np.abs(B_lag) > 0)),
        len(granger_edges) if "granger_edges" in dir() else "N/A",
        pcmci_sig_links,
    ],
    "Key_Assumption": [
        "Linear equal-error SEM, acyclicity",
        "Linear non-Gaussian SEM, no latent confounding",
        "Stationarity, correctly specified lag order",
        "Stationarity, causal sufficiency, faithfulness",
    ],
    "Strengths": [
        "Differentiable, scalable",
        "ICA identification",
        "Simple, well-understood",
        "Rigorous CI tests",
    ],
}

summary_df = pd.DataFrame(methods_summary)
display(summary_df)

# %% [markdown]
# 这些数量不能直接互换：NOTEARS 报告同期边，VAR-LiNGAM 报告滞后结构边，Granger 报告有向变量对，PCMCI 报告源变量-目标变量-滞后连边。但它们之间的差异仍然展示了结论如何依赖估计目标和识别假设。

# %%
fig_counts = go.Figure(
    go.Bar(
        x=summary_df["Method"],
        y=summary_df["Edges_Found"],
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]],
        text=summary_df["Edges_Found"],
        textposition="outside",
        hovertemplate="%{x}: %{y}<extra></extra>",
    )
)
fig_counts.update_layout(
    title=dict(
        text="Edges selected by each discovery method",
        x=0.02,
        xanchor="left",
    ),
    xaxis_title="Discovery method",
    yaxis_title="Selected edges, pairs, or lagged links (count)",
    showlegend=False,
)
fig_counts.update_yaxes(rangemode="tozero")
show_plotly_with_alt(
    fig_counts,
    "Bar chart with one bar per discovery method - NOTEARS, VAR-LiNGAM, Granger and PCMCI - "
    "showing how many edges, directed pairs or lagged links each selected, with the count "
    "printed above each bar. The four quantities are counts of different objects and are not "
    "interchangeable.",
)

# %% [markdown]
# <a id="12-visualize-discovered-causal-graph"></a>
#
# ## 12. 可视化发现的因果图


# %%
def _add_directed_edge(fig, x0, y0, x1, y1, mid_x, mid_y, color, width, hover):
    """用弧线和箭头标注绘制一条有向边。"""
    dx, dy = x1 - x0, y1 - y0
    distance = np.hypot(dx, dy)
    node_padding = 0.14
    start_x = x0 + node_padding * dx / distance
    start_y = y0 + node_padding * dy / distance
    end_x = x1 - node_padding * dx / distance
    end_y = y1 - node_padding * dy / distance
    fig.add_trace(
        go.Scatter(
            x=[start_x, mid_x, end_x],
            y=[start_y, mid_y, end_y],
            mode="lines",
            line=dict(color=color, width=width),
            hoverinfo="text",
            hovertext=hover,
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=end_x,
        y=end_y,
        ax=mid_x,
        ay=mid_y,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.0,
        arrowwidth=width,
        arrowcolor=color,
    )


# %% [markdown]
# 遍历邻接矩阵，仅绘制非零的有向边。


# %%
def _add_graph_edges(fig, W, labels, x_nodes, y_nodes, stability=None):
    """添加有向边，并可选择按稳定性着色。"""
    for i in range(len(labels)):
        for j in range(len(labels)):
            if abs(W[i, j]) <= 0:
                continue
            weight = W[i, j]
            edge_key = (labels[i], labels[j])
            has_stability = stability and edge_key in stability
            if has_stability:
                stability_value = stability[edge_key]
                color = COLORS["positive"] if stability_value >= 0.5 else COLORS["amber"]
            else:
                stability_value = None
                color = COLORS["positive"] if weight > 0 else COLORS["negative"]
            width = min(max(abs(weight) * 3, 1.5), 4)
            mid_x = (x_nodes[i] + x_nodes[j]) / 2 + 0.1 * (y_nodes[j] - y_nodes[i])
            mid_y = (y_nodes[i] + y_nodes[j]) / 2 - 0.1 * (x_nodes[j] - x_nodes[i])
            hover = f"{labels[i]} → {labels[j]}: {weight:.3f}"
            if stability_value is not None:
                hover += f" ({stability_value:.0%})"
            _add_directed_edge(
                fig,
                x_nodes[i],
                y_nodes[i],
                x_nodes[j],
                y_nodes[j],
                mid_x,
                mid_y,
                color,
                width,
                hover,
            )


# %% [markdown]
# 根据发现的加权邻接矩阵构建圆形网络图。


# %%
def create_causal_graph_viz(
    W: np.ndarray,
    labels: list,
    title: str,
    stability: dict = None,
) -> go.Figure:
    """创建因果图的圆形网络可视化。"""
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    x_nodes, y_nodes = np.cos(angles), np.sin(angles)

    fig = go.Figure()
    _add_graph_edges(fig, W, labels, x_nodes, y_nodes, stability)

    fig.add_trace(
        go.Scatter(
            x=x_nodes,
            y=y_nodes,
            mode="markers+text",
            marker=dict(size=40, color=COLORS["blue"]),
            text=labels,
            textposition="middle center",
            textfont=dict(size=10, color=COLORS["silver"]),
            hoverinfo="text",
            hovertext=labels,
            showlegend=False,
        )
    )
    # 稳定性或正负号仅通过边的颜色表示，因此图表必须提供图例：没有图例时，两种颜色的箭头无法向读者传达含义。
    key = (
        [("Recovered in most resamples", "positive"), ("Recovered in few", "amber")]
        if stability
        else [("Positive weight", "positive"), ("Negative weight", "negative")]
    )
    for name, color in key:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=COLORS[color], width=3),
                name=name,
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="left", x=0),
        height=520,
        width=720,
        margin=dict(l=40, r=40, t=80, b=60),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


# %% [markdown]
# 第一个网络展示 NOTEARS 保留的同期边，悬停标签中包含 bootstrap 频率。第二个网络展示结构型 VAR-LiNGAM 保留的滞后边。

# %%
edge_stability_dict = {edge: edge_counts.get(edge, 0) / N_BOOTSTRAP for edge in full_sample_edges}

fig1 = create_causal_graph_viz(
    W_notears,
    ASSETS,
    "Contemporaneous edges NOTEARS retains, coloured by bootstrap frequency",
    stability=edge_stability_dict,
)
show_plotly_with_alt(
    fig1,
    "Network diagram with the assets placed around an ellipse, one labelled disc each, and "
    "an arrow for every contemporaneous edge the NOTEARS fit retains on the full sample. "
    "Arrow thickness follows the edge weight and arrow colour separates edges recovered in "
    "most block-bootstrap resamples from the rest, as the legend below the plot states. Each "
    "arrow's hover label carries its weight and its bootstrap frequency, and an asset the "
    "fit gives no retained edge sits on the ellipse unconnected.",
)

# 来自 causal-learn VAR-LiNGAM 拟合的滞后效应。
n_var_lagged = int(np.sum(np.abs(B_lag) > 0))
fig2 = create_causal_graph_viz(
    B_lag.T,
    ASSETS,
    "Lagged edges VAR-LiNGAM retains after pruning",
)
show_plotly_with_alt(
    fig2,
    "Network diagram with the same assets in the same positions, and an arrow for every "
    "lagged edge the pruned VAR-LiNGAM fit retains. Arrow colour separates positive from "
    "negative coefficients, as the legend below the plot states, thickness follows the "
    "coefficient's size, and the hover label carries its value. An asset the pruned fit "
    "leaves with no lagged edge sits on the ellipse unconnected.",
)

# %% [markdown]
# <a id="13-interpretation-hypotheses-for-further-investigation"></a>
#
# ## 13. 解读：供进一步研究的假设
#
# **重要提醒**：发现的边是**假设**，不是已证明的因果关系。
#
# <a id="validation-steps-before-any-trading-use"></a>
#
# ### 用于交易前的验证步骤
#
# 1. **样本外检验**：按时间划分数据，在训练集上发现关系，在测试集上验证。
# 2. **Bootstrap 稳定性**：只考虑在多数 bootstrap 重采样中重新发现的边。
# 3. **多种方法的一致性**：检查是否有 NOTEARS、VAR-LiNGAM 和 Granger 同时确认的边。
# 4. **经济依据**：这种关系在经济意义上是否合理？
# 5. **DML/BSTS 验证**：使用适当的因果推断方法估计效应大小。
#
# <a id="why-edges-may-be-spurious"></a>
#
# ### 边可能是伪关系的原因
#
# - **遗漏混杂因素**：共同的宏观因素驱动两种资产。
# - **非平稳性**：市场状态变化会使恒定边权失效。
# - **样本依赖性**：结果对时间区间敏感。
# - **超参数敏感性**：不同的 λ 会产生不同的图。

# %%
print("\n=== INTERPRETATION: HYPOTHESES FOR INVESTIGATION ===\n")

# 识别最稳健的关系。
print("Most Robust Findings:")

# 只报告同时存在于全样本图中、且至少在一半 bootstrap 样本中再次出现的边。
robust_edges = []
for e in bootstrap_edges:
    if e["Consensus"] and e["In_Full_Sample"]:
        source, target = e["Source"], e["Target"]
        i, j = ASSETS.index(source), ASSETS.index(target)
        weight = W_notears[i, j]
        robust_edges.append(
            {
                "Edge": f"{source} → {target}",
                "Weight": weight,
                "Bootstrap_Freq": e["Frequency"],
            }
        )

if robust_edges:
    robust_df = pd.DataFrame(robust_edges).sort_values("Bootstrap_Freq", ascending=False)
    display(robust_df)
else:
    print("No edges meet stability threshold (≥50% bootstrap frequency).")
    print("This suggests high sensitivity to sample - proceed with caution.")


# %% [markdown]
# <a id="14-key-takeaways"></a>
#
# ## 14. 主要结论
#
# - **方法选择会改变所选择的对象。**NOTEARS 估计同期结构，而时间序列方法选择的是滞后连边或预测关系。
# - **多重检验校正会显著减少图中的边。**FDR 校正应用于 PCMCI 的所有源变量-目标变量-滞后假设，也应用于固定滞后阶数下的 Granger 成对检验。
# - **仅看 bootstrap 频率还不够。**要稳健地声称 NOTEARS 发现了某条边，现在要求该边既出现在全样本图中，也出现在至少一半重新拟合的 bootstrap 图中。
# - **每条发现的边仍然只是一项假设。**潜在混杂、非平稳性、阈值敏感性，以及缺少任何样本外检验，都不支持将结果用于交易解释。
#
# 接下来，使用 `09_adia_causal_benchmark`，考察在拥有大量带标签合成图的情况下，监督式发现方法能够学到什么。另见第 15 章第 15.6 节。
