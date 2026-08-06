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
# # 使用 Hidden Markov Model 识别市场状态
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 从基本原理到生产应用，系统介绍如何使用 HMM 识别金融市场状态。
#
# **学习目标**：
# - 理解基于 VIX、移动均线交叉等可观测阈值的基准方法
# - 在简化示例上实现前向算法
# - 比较滤波概率与平滑概率，并识别前视偏差
# - 处理 EM 估计中的局部最优、初始化和模型选择问题
# - 防止不同估计窗口之间发生标签切换
# - 拟合 Markov-Switching AR，并与 HMM 比较
#
# **教材对应章节**：第 9 章第 9.5 节（市场状态特征）
#
# **前置内容**：`01_visual_diagnostics` 中的平稳性概念，以及基础概率与矩阵运算。

# %%
"""使用 Hidden Markov Model 识别市场状态。"""

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from hmmlearn.hmm import GaussianHMM
from ml4t.engineer.features.regime import (
    choppiness_index,
    fractal_efficiency,
    hurst_exponent,
    market_regime_classifier,
    trend_intensity_index,
)
from scipy import stats
from sklearn.cluster import KMeans
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from data import load_etfs, load_macro
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
N_INITS = 10
N_ITER = 200
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 加载数据

# %%
CASE_DIR = get_case_study_dir("etfs")

etfs = load_etfs(symbols=["SPY"])
spy = (
    etfs.select(["timestamp", "open", "high", "low", "close", "volume"])
    .sort("timestamp")
    .with_columns(
        returns=pl.col("close").log().diff() * 100,
        volatility=pl.col("close").log().diff().rolling_std(window_size=21) * 100 * np.sqrt(252),
    )
    .drop_nulls()
)

spy_pd = spy.to_pandas().set_index("timestamp")
spy_pd.index = pd.DatetimeIndex(spy_pd.index)

print(
    f"SPY: {len(spy_pd):,} observations ({spy_pd.index.min().date()} to {spy_pd.index.max().date()})"
)

# %% [markdown]
# # 第一部分：可观测阈值基准
#
# 拟合潜变量模型前，先使用可观测量建立简单基准。这类方法透明、确定且没有参数估计风险，
# 因而在实际交易中应用广泛。

# %% [markdown]
# ### 基准一：VIX 阈值
#
# VIX > 20 是经典的“恐慌阈值”。该方法无需估计，且可以从 CBOE 实时获得数据。

# %%
macro = load_macro()
vix = macro.select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "vix"}).sort("timestamp")

# 将 VIX 合并到 SPY 数据
vix_pd = vix.to_pandas().set_index("timestamp")
vix_pd.index = pd.DatetimeIndex(vix_pd.index)
spy_pd = spy_pd.join(vix_pd, how="left").ffill()

spy_pd["vix_regime"] = np.where(spy_pd["vix"] > 20, 1, 0)

pct_high = spy_pd["vix_regime"].mean()
print(f"VIX > 20: {pct_high:.1%} of trading days classified as high-vol")

# %% [markdown]
# ### 基准二：200 日移动均线交叉
#
# 价格高于 200 日移动均线表示上升趋势，低于该均线表示下降趋势。这是 CTA 与系统化
# 宏观基金常用的趋势/动量状态指标。

# %%
spy_pd["ma_200"] = spy_pd["close"].rolling(200).mean()
spy_pd["trend_regime"] = np.where(spy_pd["close"] > spy_pd["ma_200"], 0, 1)

pct_downtrend = spy_pd["trend_regime"].dropna().mean()
print(f"Below 200-day MA: {pct_downtrend:.1%} of trading days classified as downtrend")

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

ax = axes[0]
ax.plot(spy_pd.index, spy_pd["close"], linewidth=0.8)
ax.plot(spy_pd.index, spy_pd["ma_200"], linewidth=1, color="orange", label="200-day MA")
ax.fill_between(
    spy_pd.index,
    spy_pd["close"].min(),
    spy_pd["close"].max(),
    where=spy_pd["trend_regime"] == 1,
    alpha=0.1,
    color="red",
    label="Downtrend",
)
ax.set_title("SPY with 200-Day MA Regime")
ax.set_ylabel("Price")
ax.legend(loc="upper left")

ax = axes[1]
ax.fill_between(spy_pd.index, 0, spy_pd["vix"], alpha=0.3, color="purple")
ax.axhline(20, color="red", linestyle="--", linewidth=0.5, label="VIX = 20")
ax.set_title("VIX with Threshold Regime")
ax.set_ylabel("VIX")
ax.legend()

ax = axes[2]
combined = spy_pd["vix_regime"] + spy_pd["trend_regime"]
ax.fill_between(spy_pd.index, 0, combined.fillna(0), alpha=0.5, color="red")
ax.set_title("Combined Stress (VIX>20 + Below 200-MA)")
ax.set_ylabel("Stress Count (0-2)")
ax.set_yticks([0, 1, 2])

plt.tight_layout()
plt.show()

# %% [markdown]
# **结论**：可观测基准透明且无需估计。任何统计模型都应先与这类基准比较。

# %% [markdown]
# # 第二部分：HMM 教程，前向算法
#
# 在金融数据上拟合 HMM 前，先通过一个简化示例梳理计算过程，理解模型实际在计算什么。

# %% [markdown]
# ### HMM 设定
#
# HMM 包含：
# - $K$ 个隐藏状态，例如牛市/熊市
# - 转移矩阵 $A$，其中 $A_{ij} = P(\text{state}_t = j \mid \text{state}_{t-1} = i)$
# - 发射参数：$P(\text{observation} \mid \text{state})$
# - 初始状态分布 $\pi$
#
# **前向算法**计算 $P(\text{state}_t \mid \text{observations}_{1:t})$，即只使用*过去与
# 当前*观测得到的滤波概率。

# %%
# 简化 HMM：2 个状态，10 个观测
# 状态 0：“平静”，低波动、正均值
# 状态 1：“压力”，高波动、负均值
K = 2
T_toy = 10

# 转移矩阵：状态具有持续性
A = np.array(
    [
        [0.95, 0.05],  # 平静 → 平静：95%，平静 → 压力：5%
        [0.10, 0.90],
    ]
)  # 压力 → 平静：10%，压力 → 压力：90%

# 发射参数，采用 Gaussian 分布
means = np.array([0.05, -0.10])  # 平静：+5 bps，压力：-10 bps
stds = np.array([0.01, 0.03])  # 平静：低波动，压力：高波动

# 初始分布
pi = np.array([0.8, 0.2])

# 根据真实 HMM 生成观测；随机种子已在开头全局设置
true_states = np.zeros(T_toy, dtype=int)
observations = np.zeros(T_toy)

true_states[0] = np.random.choice(K, p=pi)
observations[0] = np.random.normal(means[true_states[0]], stds[true_states[0]])

for t in range(1, T_toy):
    true_states[t] = np.random.choice(K, p=A[true_states[t - 1]])
    observations[t] = np.random.normal(means[true_states[t]], stds[true_states[t]])

print("True states: ", true_states)
print("Observations:", np.round(observations, 4))

# %% [markdown]
# ### 实现前向算法
#
# 前向变量 $\alpha_t(k) = P(\text{obs}_{1:t}, \text{state}_t = k)$ 通过递推计算：
#
# $$\alpha_1(k) = \pi_k \cdot b_k(o_1)$$
# $$\alpha_t(k) = b_k(o_t) \sum_{j=1}^{K} \alpha_{t-1}(j) \cdot A_{jk}$$
#
# 其中，$b_k(o_t) = P(o_t \mid \text{state} = k)$ 为发射概率。


# %%
def forward_algorithm(
    obs: np.ndarray, A: np.ndarray, means: np.ndarray, stds: np.ndarray, pi: np.ndarray
) -> np.ndarray:
    """计算 Gaussian HMM 的前向概率，即滤波概率。

    返回 alpha[t, k] = P(obs_{1:t}, state_t = k)。
    """
    T = len(obs)
    K = len(pi)
    alpha = np.zeros((T, K))

    # 初始化
    for k in range(K):
        alpha[0, k] = pi[k] * stats.norm.pdf(obs[0], means[k], stds[k])

    # 递推
    for t in range(1, T):
        for k in range(K):
            emission = stats.norm.pdf(obs[t], means[k], stds[k])
            alpha[t, k] = emission * np.sum(alpha[t - 1, :] * A[:, k])

    return alpha


alpha = forward_algorithm(observations, A, means, stds, pi)

# 归一化，得到滤波概率 P(state_t | obs_{1:t})
filtered_probs = alpha / alpha.sum(axis=1, keepdims=True)

print("=== Forward Algorithm Results ===")
print(f"{'t':>3} {'Obs':>8} {'True':>5} {'P(Calm)':>10} {'P(Stress)':>10} {'Pred':>5}")
print("-" * 45)
for t in range(T_toy):
    pred = np.argmax(filtered_probs[t])
    print(
        f"{t:>3} {observations[t]:>8.4f} {true_states[t]:>5} "
        f"{filtered_probs[t, 0]:>10.4f} {filtered_probs[t, 1]:>10.4f} {pred:>5}"
    )

accuracy = (np.argmax(filtered_probs, axis=1) == true_states).mean()
print(f"\nFiltered accuracy: {accuracy:.1%}")

# %% [markdown]
# ### 滤波概率与平滑概率
#
# **滤波概率** $P(\text{state}_t \mid \text{obs}_{1:t})$ 只使用过去与当前数据，满足
# **因果性**要求，可用于交易。
#
# **平滑概率** $P(\text{state}_t \mid \text{obs}_{1:T})$ 使用包含*未来*数据的完整样本，
# 因而存在**前视偏差**。
#
# 在回测中将平滑概率作为特征，是一种常见错误，会夸大策略表现。

# %%
# 使用 hmmlearn 计算平滑概率，作为比较
toy_hmm = GaussianHMM(n_components=2, covariance_type="diag", n_iter=1)
# 手工设置参数，使其与简化模型一致
toy_hmm.startprob_ = pi
toy_hmm.transmat_ = A
toy_hmm.means_ = means.reshape(-1, 1)
toy_hmm.covars_ = (stds**2).reshape(-1, 1)

# hmmlearn 的 predict_proba 默认返回平滑概率
obs_2d = observations.reshape(-1, 1)
smoothed_probs = toy_hmm.predict_proba(obs_2d)

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

t_range = np.arange(T_toy)

ax = axes[0]
ax.plot(t_range, filtered_probs[:, 0], "b-o", label="Filtered P(Calm)", markersize=6)
ax.plot(t_range, smoothed_probs[:, 0], "r--s", label="Smoothed P(Calm)", markersize=6)
ax.set_title("Filtered vs Smoothed Probabilities — Toy Example")
ax.set_ylabel("P(Calm)")
# 将纵轴固定在 [0, 1]，并关闭 matplotlib 在两条序列均接近 1.0 时自动采用的科学计数
# 偏移；+1 偏移会让概率差看起来只有约 1e-5 的噪声
ax.set_ylim(-0.05, 1.05)
ax.ticklabel_format(useOffset=False, axis="y")
ax.legend()

# 突出显示前视偏差
ax = axes[1]
bias = smoothed_probs[:, 0] - filtered_probs[:, 0]
ax.bar(t_range, bias, color=["red" if b > 0.01 else "green" if b < -0.01 else "gray" for b in bias])
ax.axhline(0, color="black", linewidth=0.5)
ax.set_title("Look-Ahead Bias (Smoothed - Filtered)")
ax.set_ylabel("Probability Difference")
ax.set_xlabel("Time Step")

plt.tight_layout()
plt.show()

print(f"Mean absolute bias: {np.mean(np.abs(bias)):.4f}")
print("Smoothed probabilities use future data → look-ahead bias in backtests!")

# %% [markdown]
# # 第三部分：在金融数据上应用 HMM
#
# 下面将 HMM 应用于 SPY 收益率，并处理初始化、模型选择与标签切换等实际问题。

# %% [markdown]
# ### 多次随机初始化
#
# EM 对初始化较敏感。运行多个起点并选择对数似然最高的结果，可以降低陷入局部最优的
# 风险。

# %%
X = spy_pd[["returns", "volatility"]].dropna().values

n_inits = N_INITS
best_ll = -np.inf
best_model = None
log_likelihoods = []

for seed in range(n_inits):
    model = GaussianHMM(
        n_components=2,
        covariance_type="full",
        n_iter=N_ITER,
        random_state=seed,
        tol=1e-4,
    )
    model.fit(X)
    ll = model.score(X)
    log_likelihoods.append(ll)
    if ll > best_ll:
        best_ll = ll
        best_model = model

print(f"=== EM Initialization: {n_inits} Random Starts ===")
print(f"Log-likelihoods: {[f'{ll:.1f}' for ll in log_likelihoods]}")
print(f"Range: {max(log_likelihoods) - min(log_likelihoods):.1f}")
print(f"Best: {best_ll:.1f} (seed {np.argmax(log_likelihoods)})")

# %% [markdown]
# ### 使用 K-Means 设置初值
#
# 不采用随机初始化，而是使用 K-Means 聚类为发射参数提供更合理的初值。


# %%
def fit_hmm_kmeans_init(X: np.ndarray, n_states: int, random_state: int = 42) -> GaussianHMM:
    """使用 K-Means 初值拟合 HMM。"""
    # 使用 K-Means 生成发射参数初值
    kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
    kmeans.fit(X)

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=N_ITER,
        random_state=random_state,
        init_params="st",  # 只初始化 startprob 与 transmat
    )

    # 根据 K-Means 结果设置发射参数
    model.means_ = kmeans.cluster_centers_
    model.covars_ = np.array(
        [np.cov(X[kmeans.labels_ == k].T) + np.eye(X.shape[1]) * 1e-6 for k in range(n_states)]
    )

    model.fit(X)
    return model


hmm_kmeans = fit_hmm_kmeans_init(X, n_states=2)
ll_kmeans = hmm_kmeans.score(X)
print(f"K-means init log-likelihood: {ll_kmeans:.1f}")
print(f"Best random init log-likelihood: {best_ll:.1f}")
print(f"K-means {'better' if ll_kmeans > best_ll else 'worse'} by {abs(ll_kmeans - best_ll):.1f}")

# 使用表现更好的模型
hmm2 = hmm_kmeans if ll_kmeans > best_ll else best_model
assert hmm2 is not None

# %% [markdown]
# ### 使用 BIC 选择状态数
#
# 使用 BIC（Bayesian Information Criterion）比较 2、3、4 个状态。增加状态数通常能
# 提高对数似然，但也可能过拟合。

# %%
bic_results = []
models = {}

for k in [2, 3, 4]:
    model = fit_hmm_kmeans_init(X, n_states=k)
    ll = model.score(X)

    # BIC = -2*LL + n_params * log(n_obs)
    # model.score(X) 返回总对数似然，而不是单样本对数似然
    n_obs = len(X)
    d = X.shape[1]
    # 参数数：(k-1) 个初始概率 + k*(k-1) 个转移参数 + k*d 个均值
    # + k*d*(d+1)/2 个协方差参数
    n_params = (k - 1) + k * (k - 1) + k * d + k * d * (d + 1) // 2
    bic = -2 * ll + n_params * np.log(n_obs)

    bic_results.append({"K": k, "LL": ll, "n_params": n_params, "BIC": bic})
    models[k] = model
    print(f"K={k}: LL={ll:.1f}, params={n_params}, BIC={bic:.0f}")

# 按 BIC 选择最佳状态数
best_k = min(bic_results, key=lambda x: x["BIC"])["K"]
print(f"\nBest K by BIC: {best_k}")

# %% [markdown]
# BIC 随 K 增至 4 单调下降，说明样本内数据支持两个以上状态。然而，在较长金融序列的
# HMM 中，BIC 已知可能选择过多状态。增加状态数总能拟合更多波动率聚集模式，但这些
# 额外状态经常无法在样本外保持稳定。为兼顾可解释性与稳健性，后续采用 **K=2**，即
# 平静/压力两种状态；这也符合股票收益率通常可以由两种波动率状态较好描述的经验。

# %% [markdown]
# ### 防止标签切换
#
# HMM 状态没有天然顺序：“状态 0”可能在一次估计中表示高波动，在另一次估计中表示
# 低波动。应按方差等一致属性排序，防止标签切换。


# %%
def sort_states_by_variance(model: GaussianHMM) -> np.ndarray:
    """按方差升序排列 HMM 状态，以保持标签一致。

    返回 (sorted_means, sorted_covars, state_order)。
    """
    # 计算各状态的总方差
    variances = np.array([np.trace(model.covars_[k]) for k in range(model.n_components)])
    order = np.argsort(variances)  # 低波动状态在前

    return order


# %%
def relabel_states(states: np.ndarray, probs: np.ndarray, order: np.ndarray) -> tuple:
    """按给定顺序重新标记状态。"""
    inv_order = np.argsort(order)
    new_states = inv_order[states]
    new_probs = probs[:, order]
    return new_states, new_probs


# 应用于两状态模型
order_2 = sort_states_by_variance(hmm2)
states_2 = hmm2.predict(X)
probs_2 = hmm2.predict_proba(X)

states_sorted, probs_sorted = relabel_states(states_2, probs_2, order_2)

# 验证：状态 0 应具有较低波动率
for k in range(2):
    mask = states_sorted == k
    label = "Low-Vol" if k == 0 else "High-Vol"
    mean_vol = spy_pd.loc[spy_pd.index[: len(mask)][mask], "volatility"].mean()
    mean_ret = spy_pd.loc[spy_pd.index[: len(mask)][mask], "returns"].mean()
    pct = mask.mean()
    print(f"State {k} ({label}): {pct:.1%} of time, mean ret={mean_ret:.3f}%, vol={mean_vol:.1f}%")

# %% [markdown]
# ### 生产环境使用滤波概率
#
# 生产环境应使用**滤波概率**而非平滑概率，以避免前视偏差。hmmlearn 的
# `predict_proba` 默认返回平滑概率。这里直接实现前向算法，并通过 hmmlearn 内部的
# `_compute_log_likelihood` 获取逐观测发射概率。这是私有 API；即使不同版本的接口
# 发生变化，下方前向计算逻辑仍可与其他发射概率来源配合使用。


# %%
def compute_filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """计算滤波概率 P(state_t | obs_{1:t})。

    内部运行前向算法后进行归一化。
    """
    # hmmlearn 通过 _compute_log_likelihood 提供发射概率
    framelogprob = model._compute_log_likelihood(X)

    n_samples = X.shape[0]
    n_components = model.n_components

    log_startprob = np.log(model.startprob_ + 1e-300)
    log_transmat = np.log(model.transmat_ + 1e-300)

    # 前向计算；在对数域中运行以提高数值稳定性
    fwdlattice = np.zeros((n_samples, n_components))

    # 初始化
    fwdlattice[0] = log_startprob + framelogprob[0]

    # 递推
    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )

    # 归一化得到概率
    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    filtered = np.exp(fwdlattice - log_normalizer)

    return filtered


filtered = compute_filtered_probs(hmm2, X)
smoothed = hmm2.predict_proba(X)

# 应用标签排序
filtered_sorted = filtered[:, order_2]
smoothed_sorted = smoothed[:, order_2]

# %% [markdown]
# ### 真实数据上的滤波概率与平滑概率
#
# 两者在市场状态切换附近的差异最明显：平滑概率会在切换实际发生之前“知道”它即将到来。

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

dates = spy_pd.index[: len(filtered)]

ax = axes[0]
ax.plot(dates, spy_pd["close"].values[: len(filtered)], linewidth=0.5)
ax.set_title("SPY Price")
ax.set_ylabel("Price")

ax = axes[1]
ax.plot(dates, filtered_sorted[:, 1], linewidth=0.8, label="Filtered P(High-Vol)", alpha=0.7)
ax.plot(dates, smoothed_sorted[:, 1], linewidth=0.8, label="Smoothed P(High-Vol)", alpha=0.7)
ax.set_title("High-Vol State Probability: Filtered vs Smoothed")
ax.set_ylabel("Probability")
ax.legend()

# 在 COVID 前后的局部窗口中展示偏差
ax = axes[2]
covid_mask = (dates >= "2019-06-01") & (dates <= "2020-12-31")
if covid_mask.sum() > 0:
    ax.plot(
        dates[covid_mask], filtered_sorted[covid_mask, 1], linewidth=1.5, label="Filtered (causal)"
    )
    ax.plot(
        dates[covid_mask],
        smoothed_sorted[covid_mask, 1],
        linewidth=1.5,
        label="Smoothed (look-ahead)",
    )
    ax.set_title("COVID Period: Smoothed Anticipates Transition")
    ax.set_ylabel("P(High-Vol)")
    ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# # 第四部分：市场状态特征
#
# 从拟合后的 HMM 提取特征，供下游机器学习模型使用。

# %%
spy_pd["hmm_state"] = states_sorted[: len(spy_pd)]
spy_pd["regime_prob_high"] = filtered_sorted[: len(spy_pd), 1]
spy_pd["regime_prob_low"] = filtered_sorted[: len(spy_pd), 0]

# 将转移概率作为特征
transmat = hmm2.transmat_[order_2][:, order_2]
spy_pd["transition_low_to_high"] = transmat[0, 1]
spy_pd["transition_high_to_low"] = transmat[1, 0]

# 当前状态的预期持续时间
# E[状态 k 的持续时间] = 1 / (1 - A_{kk})
spy_pd["expected_duration"] = np.where(
    spy_pd["hmm_state"] == 0,
    1 / (1 - transmat[0, 0]),
    1 / (1 - transmat[1, 1]),
)

# 状态熵：当前状态的不确定程度
# 高熵表示不确定，低熵表示置信度较高
eps = 1e-10
p = filtered_sorted[: len(spy_pd)]
spy_pd["regime_entropy"] = -np.sum(p * np.log(p + eps), axis=1)

print("=== Regime Feature Summary ===")
print("Transition matrix (sorted):")
print(f"  P(Low→Low):  {transmat[0, 0]:.4f}  P(Low→High):  {transmat[0, 1]:.4f}")
print(f"  P(High→Low): {transmat[1, 0]:.4f}  P(High→High): {transmat[1, 1]:.4f}")
print("\nExpected durations:")
print(f"  Low-vol regime:  {1 / (1 - transmat[0, 0]):.0f} days")
print(f"  High-vol regime: {1 / (1 - transmat[1, 1]):.0f} days")

# %% [markdown]
# # 第五部分：Markov-Switching AR（Hamilton）
#
# MS-AR 是一种互补方法，具有以下特点：
# - 显式建模每种状态内部的 AR 动态
# - 使用解析梯度进行最大似然估计
# - 包含状态特定的 AR 系数和方差

# %%
returns_clean = spy_pd["returns"].dropna()

msar = MarkovAutoregression(
    returns_clean,
    k_regimes=2,
    order=1,
    switching_ar=False,
    switching_variance=True,
)
msar_result = msar.fit(disp=False)

print("=== MS-AR(1) Model ===")
print(f"Regime 0 variance: {msar_result.params['sigma2[0]']:.4f}")
print(f"Regime 1 variance: {msar_result.params['sigma2[1]']:.4f}")

# 同时提取滤波概率与平滑概率
# 滤波概率：满足时点一致性，可用于生产
# 平滑概率：使用完整样本，只用于诊断与比较
msar_filtered_0 = msar_result.filtered_marginal_probabilities[0]
msar_filtered_1 = msar_result.filtered_marginal_probabilities[1]
msar_smoothed_0 = msar_result.smoothed_marginal_probabilities[0]
msar_smoothed_1 = msar_result.smoothed_marginal_probabilities[1]

# 对齐索引；MS-AR 会因 AR 滞后丢弃部分观测
spy_pd["msar_filtered_0"] = np.nan
spy_pd["msar_filtered_1"] = np.nan
spy_pd["msar_smoothed_0"] = np.nan
spy_pd["msar_smoothed_1"] = np.nan

common_idx = spy_pd.index.intersection(msar_filtered_0.index)
spy_pd.loc[common_idx, "msar_filtered_0"] = msar_filtered_0.loc[common_idx].values
spy_pd.loc[common_idx, "msar_filtered_1"] = msar_filtered_1.loc[common_idx].values
spy_pd.loc[common_idx, "msar_smoothed_0"] = msar_smoothed_0.loc[common_idx].values
spy_pd.loc[common_idx, "msar_smoothed_1"] = msar_smoothed_1.loc[common_idx].values

# 识别 MS-AR 中的高波动状态
var_0 = msar_result.params["sigma2[0]"]
var_1 = msar_result.params["sigma2[1]"]
high_vol_regime = 0 if var_0 > var_1 else 1
print(f"High-vol regime: {high_vol_regime} (σ²={max(var_0, var_1):.4f})")

# %% [markdown]
# **MS-AR 的滤波概率与平滑概率**：与 HMM 一样，MS-AR 同时提供两类边际概率。滤波
# 概率只使用过去与当前观测，可作为生产特征；平滑概率使用完整样本，只适合历史分析。

# %% [markdown]
# ### 方法比较

# %%
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

ax = axes[0]
ax.plot(spy_pd.index, spy_pd["close"], linewidth=0.5, color="black")
ax.set_title("SPY Price")
ax.set_ylabel("Price")

ax = axes[1]
ax.fill_between(spy_pd.index, 0, spy_pd["vix_regime"], alpha=0.5, color="orange", label="VIX > 20")
ax.set_title("Baseline: VIX Threshold")
ax.set_ylabel("Regime")
ax.legend()

ax = axes[2]
ax.fill_between(spy_pd.index, 0, spy_pd["regime_prob_high"], alpha=0.7, color="red")
ax.set_title("HMM: Filtered P(High-Vol)")
ax.set_ylabel("Probability")

ax = axes[3]
msar_high = spy_pd[f"msar_filtered_{high_vol_regime}"].fillna(0)
ax.fill_between(spy_pd.index, 0, msar_high, alpha=0.7, color="purple")
ax.set_title("MS-AR: Filtered P(High-Vol)")
ax.set_ylabel("Probability")

plt.tight_layout()
plt.show()

# %%
# 一致性分析
valid = spy_pd[["vix_regime", "regime_prob_high"]].dropna()
hmm_high = (valid["regime_prob_high"] > 0.5).astype(int)
vix_high = valid["vix_regime"]

agreement = (hmm_high == vix_high).mean()
print(f"HMM vs VIX agreement: {agreement:.1%}")

# 混淆分析
tp = ((hmm_high == 1) & (vix_high == 1)).sum()
fp = ((hmm_high == 1) & (vix_high == 0)).sum()
fn = ((hmm_high == 0) & (vix_high == 1)).sum()
tn = ((hmm_high == 0) & (vix_high == 0)).sum()

print("\nHMM vs VIX Confusion (VIX as 'truth'):")
print(f"  True Positive:  {tp:>5}  False Positive: {fp:>5}")
print(f"  False Negative: {fn:>5}  True Negative:  {tn:>5}")

# %% [markdown]
# **解释**：HMM 与基于 VIX 的状态在多数交易日一致，但在转换期会出现明显差异。假阳性
# （HMM 识别到压力而 VIX 未识别）经常对应 VIX 上升前已实现波动率已经升高的阶段。
# 假阴性（VIX 升高但 HMM 仍为平静）可能反映事件驱动冲击中 VIX 的过度上升。两者都
# 不能视为唯一“正确”标准，它们衡量的是波动率状态的不同方面。

# %% [markdown]
# # 第六部分：基于指标的状态识别（ml4t-engineer）
#
# HMM 属于概率化、数据驱动方法，从数据中学习状态结构。另一种方法使用技术分析中的
# **确定性指标**，按应用于价格动态的固定规则分类市场状态。
#
# `ml4t-engineer` 提供五种以 Polars 表达式实现的状态指标，以及组合这些指标的
# `market_regime_classifier`。

# %%
spy_indicators = spy.with_columns(
    chop=choppiness_index("high", "low", "close", period=14),
    hurst=hurst_exponent("close", period=100),
    fractal_eff=fractal_efficiency("close", period=20),
    trend_intensity=trend_intensity_index("close", period=30),
    regime=market_regime_classifier("high", "low", "close", "volume"),
).drop_nulls(subset=["chop"])

print("=== Indicator-Based Regime Features ===")
for col in ["chop", "hurst", "fractal_eff", "trend_intensity", "regime"]:
    vals = spy_indicators[col].drop_nulls()
    print(f"  {col:<18}: mean={vals.mean():.3f}, std={vals.std():.3f}")

# %% [markdown]
# ### HMM 与指标方法比较
#
# 比较 HMM 高波动状态与基于指标的状态。两者刻画的是**不同概念**：HMM 根据收益率动态
# 识别波动率状态（平静/压力）；`market_regime_classifier` 根据价格结构识别趋势状态
# （看跌或区间震荡 = -1，中性 = 0，看涨 = 1）。市场下跌时，高波动与看跌趋势往往
# 同时出现，但两者也会分离：修复性反弹可能是高波动加看涨，缓慢下行可能是低波动加
# 看跌。因此，这里的比较衡量重合程度，不表示两者等价。

# %%
# 将指标状态与 HMM 时期对齐
ind_pd = (
    spy_indicators.select(
        ["timestamp", "chop", "hurst", "fractal_eff", "trend_intensity", "regime"]
    )
    .to_pandas()
    .set_index("timestamp")
)
ind_pd.index = pd.DatetimeIndex(ind_pd.index)

# 对齐共同日期
common = spy_pd.index.intersection(ind_pd.index)
hmm_high_vol = (spy_pd.loc[common, "regime_prob_high"] > 0.5).astype(int)
ind_bearish = (ind_pd.loc[common, "regime"] == -1).astype(int)  # -1 表示看跌或区间震荡

agreement = (hmm_high_vol == ind_bearish).mean()
print(f"HMM high-vol vs Indicator bearish overlap: {agreement:.1%}")
print("(These are different regime definitions — overlap, not equivalence)")

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(common, spy_pd.loc[common, "close"], linewidth=0.5, color="black")
ax.set_title("SPY Price")
ax.set_ylabel("Price")

ax = axes[1]
ax.fill_between(common, 0, spy_pd.loc[common, "regime_prob_high"], alpha=0.7, color="red")
ax.set_title("HMM: Filtered P(High-Vol) — Probabilistic")
ax.set_ylabel("Probability")

ax = axes[2]
ax.fill_between(
    common,
    0,
    ind_pd.loc[common, "chop"] / 100,
    alpha=0.5,
    color="blue",
    label="Choppiness Index / 100",
)
ax.plot(common, ind_pd.loc[common, "hurst"], linewidth=0.8, color="green", label="Hurst")
ax.axhline(0.5, color="red", linestyle="--", linewidth=0.5)
ax.set_title("Indicator Regime Features — Deterministic")
ax.set_ylabel("Value")
ax.legend(loc="upper right")

plt.tight_layout()
plt.show()

# %% [markdown]
# **比较**：HMM 通过潜在状态推断识别状态切换，能够适应数据，但需要估计且对初始化敏感。
# 基于指标的状态透明、确定，却依赖固定规则，可能无法适应结构变化。实际应用通常组合
# 两者，例如把技术指标作为 HMM 的额外特征。

# %% [markdown]
# ## 保存市场状态特征
#
# 保存市场状态供后续章节使用，包括第 12 章 GBM 与第 18 章投资组合。下方 cross join
# 将根据 SPY 得到的市场状态广播至案例标的池中的全部标的；作为市场层面状态特征，
# 这种简化可以接受。若需要资产特定状态，则必须为每项资产单独拟合 HMM。

# %%
MODEL_DIR = CASE_DIR / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 使用三状态 HMM 提供更丰富的状态信息
hmm3 = fit_hmm_kmeans_init(X, n_states=3)
order_3 = sort_states_by_variance(hmm3)
states_3 = hmm3.predict(X)
probs_3 = hmm3.predict_proba(X)
states_3_sorted, probs_3_sorted = relabel_states(states_3, probs_3, order_3)

# 计算三状态模型的滤波概率
filtered_3 = compute_filtered_probs(hmm3, X)
filtered_3_sorted = filtered_3[:, order_3]

# %%
# 构造包含全部标的的输出
all_symbols = load_etfs().select("symbol").unique().sort("symbol").get_column("symbol")

vol_regime_map = {0: "low", 1: "normal", 2: "high"}

base_df = pl.DataFrame(
    {
        "timestamp": spy_pd.index[: len(states_3_sorted)].values,
        "regime_hmm": states_3_sorted,
        "regime_prob_0": filtered_3_sorted[:, 0],
        "regime_prob_1": filtered_3_sorted[:, 1],
        "regime_prob_2": filtered_3_sorted[:, 2],
        "vol_regime": [vol_regime_map[s] for s in states_3_sorted],
        "trend_regime": spy_pd["trend_regime"].values[: len(states_3_sorted)],
    }
)

symbols_df = pl.DataFrame({"symbol": all_symbols})
regime_df = base_df.join(symbols_df, how="cross")
regime_df = regime_df.select(
    [
        "timestamp",
        "symbol",
        "regime_hmm",
        "regime_prob_0",
        "regime_prob_1",
        "regime_prob_2",
        "vol_regime",
        "trend_regime",
    ]
)

output_path = MODEL_DIR / "regime_states.parquet"
regime_df.write_parquet(output_path)
print(f"Saved regime states: {regime_df.shape}")

# %% [markdown]
# ## 要点
#
# 1. **可观测基准**（VIX > 20、200 日均线）透明且无需估计，是统计模型首先需要超过的
#    基准
# 2. **前向算法**只使用历史数据计算滤波概率，是交易中避免前视偏差的关键
# 3. **平滑概率使用未来数据**，不得作为回测或实盘交易系统的特征
# 4. **EM 对初始化敏感**，应使用多个随机起点或 K-Means 初值寻找更优解
# 5. **BIC 用于选择状态数**；更多状态总能改善样本内拟合，却会提高过拟合风险，
#    金融数据通常使用 2-3 个状态即可
# 6. **按方差排序状态**，防止不同估计窗口之间的标签切换
# 7. **状态概率通常优于硬分类特征**，因为它保留不确定性，错误时也能平缓退化
# 8. **ml4t-engineer 的指标状态识别**，包括 choppiness、Hurst 与 fractal efficiency，
#    为 HMM 提供透明、确定的替代；组合两类方法可构造更稳健的状态特征
#
# **下一步**：`12_wasserstein_regimes` 介绍基于分布的聚类，
# `13_regime_as_feature` 介绍如何将市场状态特征接入机器学习流水线。
