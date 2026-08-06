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
# # 使用 Wasserstein 距离聚类市场状态
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 实现 Horvath 等（2021）在 **“Clustering Market Regimes Using the
# Wasserstein Distance”** 中提出的方法。它不依据均值、方差、偏度等矩特征聚类，而是
# 将每个时间窗口视为经验分布，并使用最优传输进行聚类。
#
# **学习目标**：
# - 理解 Wasserstein 距离作为分布相似度指标的含义
# - 实现 stream lift 分段与经验测度构造
# - 使用以 barycenter 为质心的 Wasserstein K-Means
# - 提取 `wasserstein_cluster`、`cluster_distance`、`tail_divergence` 等状态特征
#
# **教材对应章节**：第 9 章第 9.5 节（市场状态特征）
#
# **前置内容**：`11_hmm_regimes` 介绍参数化状态识别方法 HMM；本 notebook 提供
# 非参数替代方案。

# %%
"""Wasserstein 市场状态聚类：使用最优传输距离识别市场状态。"""

import warnings

warnings.filterwarnings("ignore")

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from ml4t.diagnostic.evaluation.drift import compute_psi, compute_wasserstein_distance
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from data import load_sp500_index
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
WINDOW_LEN = 21
OVERLAP = 5
N_STEPS = 2000
MMD_BOOTSTRAPS = 200
SEED = 42

# %%
set_global_seeds(SEED)
RANDOM_STATE = SEED

# %% [markdown]
# ## 配置

# %%
# 聚类
N_CLUSTERS = 2  # Risk-on 与 Risk-off

# Wasserstein 指数；p=1 对应 L1，p=2 对应 L2
WASSERSTEIN_P = 1.0

# MMD 验证
MMD_SIGMA = 0.1

# %% [markdown]
# ## 第一部分：核心实现
#
# ### Stream Lift 函数
#
# Stream lift 将收益率序列转换为重叠窗口。每个窗口对应一个可供聚类的经验分布。

# %%
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class LiftedStream:
    """Lift 后收益率流的表示。"""

    segments: FloatArray  # 原始窗口收益率，形状为 (n_segments, window_len)
    sorted_segments: FloatArray  # 每个窗口内排序后的收益率
    starts: IntArray  # 在原数组中的起始索引
    window_len: int
    step: int


# %% [markdown]
# 将收益率序列转换为重叠窗口，供分布聚类使用。


# %%
def lift_stream(
    returns: FloatArray,
    window_len: int,
    overlap: int,
) -> LiftedStream:
    """
    将一维收益率流 lift 为重叠窗口。

    这是论文中 stream lift 的计算实现：窗口长度为 h1，重叠量为 h2，
    因而 step = h1 - h2。
    """
    if returns.ndim != 1:
        raise ValueError("returns must be a 1D array.")
    if window_len < 2:
        raise ValueError("window_len must be at least 2.")
    if overlap < 0 or overlap >= window_len:
        raise ValueError("overlap must satisfy 0 <= overlap < window_len.")

    step = window_len - overlap
    if returns.shape[0] < window_len:
        raise ValueError("returns length must be >= window_len.")

    # 先构造零拷贝滑动窗口视图，再按 step 取样
    windows_view = np.lib.stride_tricks.sliding_window_view(returns, window_shape=window_len)
    windows_view = windows_view[::step]
    segments = np.ascontiguousarray(windows_view, dtype=np.float64)

    sorted_segments = np.sort(segments, axis=1)
    starts = np.arange(0, (segments.shape[0] * step), step, dtype=np.int64)

    return LiftedStream(
        segments=segments,
        sorted_segments=sorted_segments,
        starts=starts,
        window_len=window_len,
        step=step,
    )


# %% [markdown]
# ### Wasserstein 距离与 Barycenter
#
# 对等权重的一维经验测度，p-Wasserstein 距离可化为排序分位数之间的比较。Barycenter
# （质心）是排序后原子逐分量的中位数（p=1）或均值（p=2）。


# %%
def wasserstein_distance_1d(
    sorted_a: FloatArray,
    sorted_b: FloatArray,
    p: float = 1.0,
) -> float:
    """
    计算两个经验测度之间的一维 p-Wasserstein 距离。

    对等权重测度，在对齐分位数上有 W_p^p = mean(|a_i - b_i|^p)。
    """
    if sorted_a.shape != sorted_b.shape:
        raise ValueError("sorted_a and sorted_b must have the same shape.")
    diff_p = np.abs(sorted_a - sorted_b) ** p
    return float(diff_p.mean() ** (1.0 / p))


# %% [markdown]
# 批量计算各分段到单个质心的距离。


# %%
def _wasserstein_distance_to_centroid(
    sorted_segments: FloatArray,
    centroid: FloatArray,
    p: float,
) -> FloatArray:
    """计算各分段到指定质心的 Wasserstein 距离。"""
    diff_p = np.abs(sorted_segments - centroid[None, :]) ** p
    return (diff_p.mean(axis=1)) ** (1.0 / p)


# %% [markdown]
# 为一组排序后的分布计算 Wasserstein barycenter，即质心。


# %%
def wasserstein_barycenter_1d(
    sorted_cluster_members: FloatArray,
    p: float = 1.0,
) -> FloatArray:
    """
    计算簇成员的一维 Wasserstein barycenter。

    p=1：逐分量中位数，为闭式解
    p=2：逐分量均值，为闭式解
    """
    if sorted_cluster_members.ndim != 2:
        raise ValueError("sorted_cluster_members must be a 2D array.")
    if sorted_cluster_members.shape[0] == 0:
        raise ValueError("Cannot compute barycenter of an empty cluster.")

    if p == 1.0:
        return np.median(sorted_cluster_members, axis=0).astype(np.float64)
    if p == 2.0:
        return sorted_cluster_members.mean(axis=0).astype(np.float64)

    # 一般 p>1 情况使用二分求解，实际很少需要
    low = sorted_cluster_members.min(axis=0)
    high = sorted_cluster_members.max(axis=0)
    bary = 0.5 * (low + high)

    for _ in range(40):
        mid = 0.5 * (low + high)
        diff = mid[None, :] - sorted_cluster_members
        g = np.sum(diff * (np.abs(diff) ** (p - 2.0)), axis=0)
        high = np.where(g > 0.0, mid, high)
        low = np.where(g <= 0.0, mid, low)
        bary = mid

    return bary.astype(np.float64)


# %% [markdown]
# ### Wasserstein K-Means 算法


# %%
@dataclass
class WKMeansResult:
    """WassersteinKMeans1D 的结果容器。"""

    labels: IntArray
    centroids: FloatArray
    inertia: float
    loss_history: list[float]
    n_iter: int
    converged: bool


# %%
class WassersteinKMeans1D:
    """
    面向一维经验测度的 Wasserstein K-Means。

    算法结构与标准 K-Means 一致：
    - 分派步骤使用 W_p 距离
    - 更新步骤使用 Wasserstein barycenter
    """

    def __init__(
        self,
        n_clusters: int,
        p: float = 1.0,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_init: int = 10,
        init: str = "kmeans++",
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.p = float(p)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.init = init
        self.random_state = random_state

    def fit(self, sorted_segments: FloatArray) -> WKMeansResult:
        """拟合 WK-Means。"""
        n_samples, window_len = sorted_segments.shape
        if n_samples < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters.")

        rng = np.random.default_rng(self.random_state)

        best: WKMeansResult | None = None
        best_inertia = float("inf")

        for _ in range(self.n_init):
            centroids = self._init_centroids(sorted_segments, rng)
            result = self._run_lloyd(sorted_segments, centroids, rng)

            if result.inertia < best_inertia:
                best_inertia = result.inertia
                best = result

        if best is None:
            raise RuntimeError("WK-means failed to produce a result.")
        return best

    def _init_centroids(self, sorted_segments: FloatArray, rng: np.random.Generator) -> FloatArray:
        n_samples = sorted_segments.shape[0]
        k = self.n_clusters

        if self.init == "random":
            idx = rng.choice(n_samples, size=k, replace=False)
            return np.ascontiguousarray(sorted_segments[idx], dtype=np.float64)

        # 适配 Wasserstein 距离的 K-Means++
        centroids = np.empty((k, sorted_segments.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = sorted_segments[first_idx]

        closest_dist_sq = (
            _wasserstein_distance_to_centroid(sorted_segments, centroids[0], self.p) ** 2
        )

        for c in range(1, k):
            probs = closest_dist_sq / float(closest_dist_sq.sum())
            next_idx = int(rng.choice(n_samples, p=probs))
            centroids[c] = sorted_segments[next_idx]

            dist_sq = _wasserstein_distance_to_centroid(sorted_segments, centroids[c], self.p) ** 2
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)

        return centroids

    def _run_lloyd(
        self,
        sorted_segments: FloatArray,
        centroids_init: FloatArray,
        rng: np.random.Generator,
    ) -> WKMeansResult:
        centroids = centroids_init.copy()
        k = self.n_clusters
        loss_history: list[float] = []

        labels = np.zeros(sorted_segments.shape[0], dtype=np.int64)
        converged = False

        for it in range(self.max_iter):
            # 分派步骤
            distances = np.empty((sorted_segments.shape[0], k), dtype=np.float64)
            for j in range(k):
                distances[:, j] = _wasserstein_distance_to_centroid(
                    sorted_segments, centroids[j], self.p
                )

            labels = distances.argmin(axis=1)

            # 更新步骤
            old_centroids = centroids.copy()
            for j in range(k):
                members = sorted_segments[labels == j]
                if members.shape[0] == 0:
                    # 为空簇重新设置种子
                    min_d = distances.min(axis=1)
                    farthest = int(np.argmax(min_d))
                    centroids[j] = sorted_segments[farthest]
                else:
                    centroids[j] = wasserstein_barycenter_1d(members, p=self.p)

            # 损失：各质心移动距离之和
            loss = sum(
                wasserstein_distance_1d(old_centroids[j], centroids[j], p=self.p) for j in range(k)
            )
            loss_history.append(loss)

            if loss < self.tol:
                converged = True
                break

        # Inertia：簇内距离之和
        final_distances = np.empty((sorted_segments.shape[0], k), dtype=np.float64)
        for j in range(k):
            final_distances[:, j] = _wasserstein_distance_to_centroid(
                sorted_segments, centroids[j], self.p
            )
        min_d = final_distances.min(axis=1)
        inertia = float(min_d.sum())

        return WKMeansResult(
            labels=labels,
            centroids=centroids,
            inertia=inertia,
            loss_history=loss_history,
            n_iter=(it + 1),
            converged=converged,
        )


# %% [markdown]
# ## 第二部分：比较基准
#
# 论文将 WK-Means 与使用矩特征的传统方法进行比较。


# %%
def moment_features(segments: FloatArray, n_moments: int) -> FloatArray:
    """
    计算各分段的截断原始矩特征。

    第 n 阶原始矩为 E[x^n] = mean(x^n)，并按论文除以 1/n! 进行缩放。
    """
    feats = np.empty((segments.shape[0], n_moments), dtype=np.float64)
    for m in range(1, n_moments + 1):
        feats[:, m - 1] = (segments**m).mean(axis=1) / math.factorial(m)
    return feats


# %% [markdown]
# 矩特征 K-Means 的结果容器与拟合函数。


# %%
@dataclass
class MomentKMeansResult:
    labels: IntArray
    centroids: FloatArray
    inertia: float


# %% [markdown]
# 对标准化矩特征执行 K-Means 聚类，作为论文基准。


# %%
def fit_moment_kmeans(
    segments: FloatArray,
    n_clusters: int,
    n_moments: int = 4,
    random_state: int | None = None,
) -> MomentKMeansResult:
    """在标准化矩特征上运行 K-Means，作为论文基准。"""
    feats = moment_features(segments, n_moments=n_moments)
    scaler = StandardScaler()
    feats_z = scaler.fit_transform(feats)

    model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    labels = model.fit_predict(feats_z).astype(np.int64)
    return MomentKMeansResult(
        labels=labels,
        centroids=model.cluster_centers_.astype(np.float64),
        inertia=float(model.inertia_),
    )


# %% [markdown]
# 矩特征 GMM 的结果容器与拟合函数。


# %%
@dataclass
class GMMResult:
    labels: IntArray
    responsibilities: FloatArray
    means: FloatArray
    lower_bound: float


# %% [markdown]
# 对标准化矩特征执行 GMM 聚类，作为论文基准。


# %%
def fit_gmm_on_moments(
    segments: FloatArray,
    n_components: int,
    n_moments: int = 4,
    random_state: int | None = None,
) -> GMMResult:
    """在标准化矩特征上运行 GMM，作为论文基准。"""
    feats = moment_features(segments, n_moments=n_moments)
    scaler = StandardScaler()
    feats_z = scaler.fit_transform(feats)

    model = GaussianMixture(n_components=n_components, random_state=random_state, reg_covar=1e-6)
    model.fit(feats_z)
    responsibilities = model.predict_proba(feats_z).astype(np.float64)
    labels = responsibilities.argmax(axis=1).astype(np.int64)

    return GMMResult(
        labels=labels,
        responsibilities=responsibilities,
        means=model.means_.astype(np.float64),
        lower_bound=float(model.lower_bound_),
    )


# %% [markdown]
# ## 第三部分：基于 MMD 的验证
#
# 论文使用 Maximum Mean Discrepancy（MMD）验证聚类质量。较好的聚类应具有较低的
# 簇内 MMD 和较高的簇间 MMD。


# %%
def gaussian_rbf_kernel(x: FloatArray, y: FloatArray, sigma: float) -> FloatArray:
    """计算 Gaussian RBF 核矩阵 k(x_i, y_j) = exp(-||x_i-y_j||^2/(2*sigma^2))。"""
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T
    sq_dists = x_norm + y_norm - 2.0 * (x @ y.T)
    return np.exp(-sq_dists / (2.0 * sigma * sigma))


# %%
def mmd_biased(x: FloatArray, y: FloatArray, sigma: float) -> float:
    """计算有偏经验 MMD 估计量。"""
    k_xx = gaussian_rbf_kernel(x, x, sigma=sigma)
    k_yy = gaussian_rbf_kernel(y, y, sigma=sigma)
    k_xy = gaussian_rbf_kernel(x, y, sigma=sigma)

    mmd2 = float(k_xx.mean() - 2.0 * k_xy.mean() + k_yy.mean())
    return math.sqrt(max(mmd2, 0.0))


# %% [markdown]
# 使用 Bootstrap MMD 相似度分数验证聚类质量。


# %%
def similarity_score_mmd(
    data_a: FloatArray,
    data_b: FloatArray | None,
    sigma: float,
    n_bootstrap: int = 500,
    sample_size: int = 200,
    random_state: int | None = None,
) -> float:
    """
    Bootstrap MMD 相似度分数的中位数。

    如果 data_b 为 None，则从 data_a 抽取两批样本，计算集合内部相似度。
    """
    rng = np.random.default_rng(random_state)
    n_a = data_a.shape[0]

    if data_b is None:
        n_b = n_a
        data_b = data_a
    else:
        n_b = data_b.shape[0]

    mmd_vals = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx_a = rng.choice(n_a, size=sample_size, replace=(n_a < sample_size))
        idx_b = rng.choice(n_b, size=sample_size, replace=(n_b < sample_size))
        x = data_a[idx_a]
        y = data_b[idx_b]
        mmd_vals[i] = mmd_biased(x, y, sigma=sigma)

    return float(np.median(mmd_vals))


# %% [markdown]
# ## 第四部分：生成合成数据
#
# 构造市场状态切换已知的受控实验，用于比较各方法。


# %%
def simulate_gbm_log_returns(
    n_steps: int,
    mu: float,
    sigma: float,
    dt: float = 1.0,
    random_state: int | None = None,
) -> FloatArray:
    """根据 geometric Brownian motion 模拟对数收益率。"""
    rng = np.random.default_rng(random_state)
    z = rng.standard_normal(n_steps).astype(np.float64)
    return (mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z


# %% [markdown]
# 使用 Merton jump-diffusion 对数收益率测试市场状态识别。


# %%
def simulate_merton_jump_log_returns(
    n_steps: int,
    mu: float,
    sigma: float,
    dt: float = 1.0,
    jump_intensity: float = 0.0,
    jump_mean: float = 0.0,
    jump_std: float = 0.0,
    random_state: int | None = None,
) -> FloatArray:
    """根据 Merton jump diffusion 模拟对数收益率。"""
    rng = np.random.default_rng(random_state)

    # 扩散部分
    z = rng.standard_normal(n_steps).astype(np.float64)
    diffusion = (mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z

    # 跳跃部分
    n_jumps = rng.poisson(lam=jump_intensity * dt, size=n_steps).astype(np.int64)
    jumps = np.zeros(n_steps, dtype=np.float64)
    for t in range(n_steps):
        if n_jumps[t] > 0:
            jumps[t] = rng.normal(loc=jump_mean, scale=jump_std, size=n_jumps[t]).sum()

    return diffusion + jumps


# %% [markdown]
# 构造切换点已知的分段两状态收益率流，供基准测试使用。


# %%
def simulate_two_regime_stream(
    n_steps: int,
    regime0_params: Mapping[str, float],
    regime1_params: Mapping[str, float],
    switch_points: Sequence[int],
    model: str = "gbm",
    random_state: int | None = None,
) -> tuple[FloatArray, IntArray]:
    """
    构造分段两状态收益率流。

    返回 (returns, true_regime) 数组。
    """
    rng = np.random.default_rng(random_state)
    switch_points = list(sorted(set(int(x) for x in switch_points if 0 < x < n_steps)))
    boundaries = [0] + switch_points + [n_steps]

    returns = np.empty(n_steps, dtype=np.float64)
    true_regime = np.empty(n_steps, dtype=np.int64)

    regime = 0
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        params = regime0_params if regime == 0 else regime1_params

        if model == "gbm":
            seg = simulate_gbm_log_returns(
                n_steps=end - start,
                mu=float(params["mu"]),
                sigma=float(params["sigma"]),
                random_state=int(rng.integers(0, 2**32 - 1)),
            )
        elif model == "merton":
            seg = simulate_merton_jump_log_returns(
                n_steps=end - start,
                mu=float(params["mu"]),
                sigma=float(params["sigma"]),
                jump_intensity=float(params.get("jump_intensity", 0)),
                jump_mean=float(params.get("jump_mean", 0)),
                jump_std=float(params.get("jump_std", 0)),
                random_state=int(rng.integers(0, 2**32 - 1)),
            )
        else:
            raise ValueError("model must be 'gbm' or 'merton'.")

        returns[start:end] = seg
        true_regime[start:end] = regime
        regime = 1 - regime

    return returns, true_regime


# %% [markdown]
# ## 第五部分：合成数据基准测试

# %%
# 状态参数：低波动牛市与高波动熊市
regime0_params = {"mu": 0.0005, "sigma": 0.01}  # 牛市
regime1_params = {"mu": -0.0003, "sigma": 0.025}  # 熊市

# 构造状态切换
n_regimes = 6
switch_points = [int(N_STEPS * (i + 1) / (n_regimes + 1)) for i in range(n_regimes)]

print(f"Simulating {N_STEPS:,} steps with {len(switch_points)} regime switches...")
returns, true_regime = simulate_two_regime_stream(
    n_steps=N_STEPS,
    regime0_params=regime0_params,
    regime1_params=regime1_params,
    switch_points=switch_points,
    model="gbm",
    random_state=RANDOM_STATE,
)

print(f"Regime distribution: 0={np.sum(true_regime == 0):,}, 1={np.sum(true_regime == 1):,}")

# %%
# 对收益率流执行 lift
lifted = lift_stream(returns, window_len=WINDOW_LEN, overlap=OVERLAP)
print(f"Created {lifted.segments.shape[0]} segments of length {lifted.window_len}")

# %% [markdown]
# ### 运行全部方法

# %%
results = {}

# Wasserstein K-Means
print("\nFitting Wasserstein K-Means...")
start = time.perf_counter()
wk = WassersteinKMeans1D(
    n_clusters=N_CLUSTERS,
    p=WASSERSTEIN_P,
    n_init=10,
    max_iter=100,
    random_state=RANDOM_STATE,
)
wk_result = wk.fit(lifted.sorted_segments)
wk_time = time.perf_counter() - start
results["WK-means"] = {
    "labels": wk_result.labels,
    "time": wk_time,
    "converged": wk_result.converged,
    "n_iter": wk_result.n_iter,
    "inertia": wk_result.inertia,
}
print(f"  Converged: {wk_result.converged} in {wk_result.n_iter} iterations")
print(f"  Inertia: {wk_result.inertia:.4f}")
print(f"  Cluster sizes: {np.bincount(wk_result.labels)}")

# %%
# 矩特征 K-Means
print("\nFitting Moment K-Means...")
start = time.perf_counter()
mk_result = fit_moment_kmeans(
    lifted.segments, n_clusters=N_CLUSTERS, n_moments=4, random_state=RANDOM_STATE
)
mk_time = time.perf_counter() - start
results["Moment K-means"] = {
    "labels": mk_result.labels,
    "time": mk_time,
    "inertia": mk_result.inertia,
}
print(f"  Cluster sizes: {np.bincount(mk_result.labels)}")

# 矩特征 GMM
print("\nFitting GMM on Moments...")
start = time.perf_counter()
gmm_result = fit_gmm_on_moments(
    lifted.segments, n_components=N_CLUSTERS, n_moments=4, random_state=RANDOM_STATE
)
gmm_time = time.perf_counter() - start
results["GMM Moments"] = {
    "labels": gmm_result.labels,
    "time": gmm_time,
    "lower_bound": gmm_result.lower_bound,
}
print(f"  Cluster sizes: {np.bincount(gmm_result.labels)}")

# %% [markdown]
# ### 与真实标签比较
#
# 计算相对于真实状态的 Adjusted Rand Index（ARI），并考虑分段标签需要从重叠窗口聚合。


# %%
def aggregate_segment_labels(
    starts: IntArray, window_len: int, labels: IntArray, n_timestamps: int
) -> IntArray:
    """通过投票将分段标签转换为时点标签。"""
    n_clusters = int(labels.max() + 1)
    counts = np.zeros((n_timestamps, n_clusters), dtype=np.float64)

    for start, lab in zip(starts.tolist(), labels.tolist(), strict=False):
        end = min(start + window_len, n_timestamps)
        counts[start:end, lab] += 1.0

    return counts.argmax(axis=1).astype(np.int64)


# 获取分段层面的真实标签，即各窗口内 true_regime 的众数
segment_true_labels = np.array(
    [true_regime[s : s + WINDOW_LEN].mean() > 0.5 for s in lifted.starts], dtype=np.int64
)

benchmark_rows = []
for name, data in results.items():
    labels = data["labels"]
    ari = adjusted_rand_score(segment_true_labels, labels)
    mv_proj = np.column_stack([lifted.segments.mean(axis=1), lifted.segments.std(axis=1)])
    sil = silhouette_score(mv_proj, labels) if len(np.unique(labels)) > 1 else 0.0
    benchmark_rows.append(
        {"method": name, "ari_vs_true": ari, "silhouette": sil, "time_s": data["time"]}
    )

display(pd.DataFrame(benchmark_rows))

# %% [markdown]
# **解释**：ARI 衡量聚类与已知真实标签的一致程度，1.0 表示完全一致。在该合成数据上，
# WK-Means 通常达到或超过矩方法，因为状态切换包含影响完整分布形态的方差变化，这正是
# Wasserstein 距离能够捕捉的内容。如果状态变化只涉及均值而不改变分布形态，矩方法的
# 表现可能相近。

# %% [markdown]
# ### MMD 验证
#
# 论文建议使用 MMD 作为不依赖模型的验证指标。

# %%
mmd_rows = []
for name, data in results.items():
    labels = data["labels"]
    c0_data = lifted.sorted_segments[labels == 0]
    c1_data = lifted.sorted_segments[labels == 1]

    within_0 = similarity_score_mmd(
        c0_data, None, sigma=MMD_SIGMA, n_bootstrap=MMD_BOOTSTRAPS, random_state=RANDOM_STATE
    )
    within_1 = similarity_score_mmd(
        c1_data, None, sigma=MMD_SIGMA, n_bootstrap=MMD_BOOTSTRAPS, random_state=RANDOM_STATE
    )
    between = similarity_score_mmd(
        c0_data, c1_data, sigma=MMD_SIGMA, n_bootstrap=MMD_BOOTSTRAPS, random_state=RANDOM_STATE
    )
    mmd_rows.append(
        {"method": name, "within_0": within_0, "within_1": within_1, "between": between}
    )

display(pd.DataFrame(mmd_rows))
print(
    "Lower within-cluster MMD = more homogeneous clusters; higher between-cluster MMD = better separation."
)

# %% [markdown]
# **解释**：较低的簇内 MMD 表示同一簇成员的分布彼此相似；较高的簇间 MMD 表示两种
# 市场状态在分布上明显不同。簇间/簇内比值可视为分布版本的 ANOVA F 统计量，比值越高，
# 聚类分离越清晰。

# %% [markdown]
# ## 第六部分：合成数据可视化

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 图 1：按真实市场状态为收益率着色
ax = axes[0, 0]
colors = np.where(true_regime == 0, "#2ecc71", "#e74c3c")
ax.scatter(range(len(returns)), returns, c=colors, s=1, alpha=0.5)
ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Time")
ax.set_ylabel("Log Return")
ax.set_title("Simulated Returns (True Regimes)")
ax.legend(
    handles=[
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="#2ecc71", label="Regime 0 (Bull)"
        ),
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="#e74c3c", label="Regime 1 (Bear)"
        ),
    ],
    loc="upper right",
)

# 图 2：带 WK-Means 标签的均值—方差投影
ax = axes[0, 1]
means = lifted.segments.mean(axis=1)
stds = lifted.segments.std(axis=1)
wk_labels = results["WK-means"]["labels"]
colors = np.where(wk_labels == 0, "#3498db", "#9b59b6")
ax.scatter(stds, means, c=colors, s=10, alpha=0.6)
ax.set_xlabel("Volatility (std)")
ax.set_ylabel("Mean Return")
ax.set_title("WK-means Clusters (Mean-Vol Space)")

# 图 3：使用 imshow 以泳道形式比较市场状态时间线
ax = axes[1, 0]
ts_labels = aggregate_segment_labels(lifted.starts, WINDOW_LEN, wk_labels, len(returns))

# 堆叠真实标签与预测标签，进行泳道比较
regime_stack = np.vstack([true_regime.reshape(1, -1), ts_labels.reshape(1, -1)])
cmap_regime = ListedColormap(["#d0d0d0", "#404040"])  # 浅灰为 0，深灰为 1
ax.imshow(regime_stack, aspect="auto", cmap=cmap_regime, vmin=0, vmax=1)
ax.set_yticks([0, 1])
ax.set_yticklabels(["True", "WK-means"])
ax.set_xlabel("Time")
ax.set_title("Regime Timeline: True vs WK-means")

# 图 4：质心比较，即分位数函数
ax = axes[1, 1]
quantiles = np.linspace(0, 1, WINDOW_LEN)
ax.plot(quantiles, wk_result.centroids[0], "b-", linewidth=2, label="Cluster 0 centroid")
ax.plot(quantiles, wk_result.centroids[1], "r-", linewidth=2, label="Cluster 1 centroid")
ax.set_xlabel("Quantile")
ax.set_ylabel("Return")
ax.set_title("Wasserstein Barycenters (Cluster Centroids)")
ax.legend()
ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 第七部分：应用于真实数据
#
# 将 WK-Means 应用于 1980-2025 年 S&P 500 收益率。

# %%
# 加载仓库内置的 S&P 500 指数数据
sp500_df = load_sp500_index().sort("timestamp")

# 计算对数收益率
prices = sp500_df["close"].to_numpy()
sp500_returns = np.log(prices[1:] / prices[:-1])
sp500_dates = sp500_df["timestamp"].to_numpy()[1:]

print(f"Loaded {len(sp500_returns):,} daily S&P 500 returns")
print(f"Date range: {sp500_dates[0]} to {sp500_dates[-1]}")

# 执行 lift 并聚类
real_lifted = lift_stream(sp500_returns, window_len=WINDOW_LEN, overlap=OVERLAP)
print(f"Created {real_lifted.segments.shape[0]} segments of length {WINDOW_LEN}")

real_wk = WassersteinKMeans1D(n_clusters=2, p=1.0, n_init=10, random_state=RANDOM_STATE)
real_result = real_wk.fit(real_lifted.sorted_segments)

print(f"Cluster sizes: {np.bincount(real_result.labels)}")

# 识别高波动簇
cluster_vols = [real_lifted.segments[real_result.labels == i].std() for i in range(2)]
high_vol_cluster = int(np.argmax(cluster_vols))
low_vol_cluster = 1 - high_vol_cluster
print(f"High-volatility cluster: {high_vol_cluster} (vol={cluster_vols[high_vol_cluster]:.4f})")
print(f"Low-volatility cluster: {low_vol_cluster} (vol={cluster_vols[low_vol_cluster]:.4f})")

# %% [markdown]
# ### 市场状态统计
#
# 检查各簇是否代表具有实质差异的市场环境。

# %%
# 计算各状态的统计量
ts_labels = aggregate_segment_labels(
    real_lifted.starts, WINDOW_LEN, real_result.labels, len(sp500_returns)
)

regime_stats = []
for regime in [low_vol_cluster, high_vol_cluster]:
    mask = ts_labels == regime
    regime_returns = sp500_returns[mask]
    n_days = mask.sum()
    pct_time = 100 * n_days / len(sp500_returns)

    # 年化指标，按 252 个交易日
    ann_return = 252 * regime_returns.mean() * 100
    ann_vol = np.sqrt(252) * regime_returns.std() * 100
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    # 只复合当前状态收益率得到的回撤，下限为 -100%
    cum = np.cumprod(1 + regime_returns)
    peak = np.maximum.accumulate(cum)
    dd = ((cum - peak) / peak).min() * 100

    regime_name = "Low-Vol" if regime == low_vol_cluster else "High-Vol"
    regime_stats.append(
        {
            "Regime": regime_name,
            "Days": n_days,
            "% Time": f"{pct_time:.1f}%",
            "Ann. Return": f"{ann_return:+.1f}%",
            "Ann. Vol": f"{ann_vol:.1f}%",
            "Sharpe": f"{sharpe:.2f}",
            "Max DD": f"{dd:.1f}%",
        }
    )

stats_df = pl.DataFrame(regime_stats)
stats_df

# %% [markdown]
# **解释**：低波动状态具有更高的年化收益与显著更低的波动率，因此 Sharpe Ratio 更高，
# 体现经典的“波动率拖累”效应。高波动期回撤更深，平均收益率也可能为负。正是这种状态
# 非对称性，使按状态调整头寸规模（高波动时降低敞口）能够获得市场状态识别对投资组合的
# 大部分价值。

# %% [markdown]
# ### ml4t-diagnostic：比较分布距离
#
# 上述自定义 Wasserstein 实现在窗口收益率分布的排序分位数上运行。`ml4t-diagnostic`
# 提供 `compute_wasserstein_distance()` 与 `compute_psi()`（Population Stability
# Index），用于比较两个样本。这里使用它们衡量簇间差异，作为验证指标。

# %%
# 从各簇抽取收益率
c0_returns = sp500_returns[ts_labels == low_vol_cluster]
c1_returns = sp500_returns[ts_labels == high_vol_cluster]

w_result = compute_wasserstein_distance(c0_returns, c1_returns)
psi_result = compute_psi(c0_returns, c1_returns)

print("=== ml4t-diagnostic: Inter-Cluster Divergence ===")
print(f"Wasserstein distance: {w_result.distance:.6f}")
print(f"Drifted: {w_result.drifted}")
print(f"PSI: {psi_result.psi:.4f} (alert level: {psi_result.alert_level})")
print()
print("PSI interpretation: <0.1 = stable, 0.1-0.2 = moderate shift, >0.2 = significant shift")

# %% [markdown]
# **解释**：簇收益率分布之间的 Wasserstein 距离，以最优传输成本衡量两种状态的差异。
# PSI 则提供基于分箱的互补指标，常用于生产模型监控。两项指标共同确认 WK-Means 得到的
# 各簇对应实质不同的市场环境。

# %% [markdown]
# ### 泳道可视化
#
# 四个面板依次展示市场状态时间线、累积收益率、滚动波动率和质心。

# %%
import matplotlib.dates as mdates

# 转换日期供 matplotlib 使用
dates_num = mdates.date2num(pd.to_datetime(sp500_dates))

fig, axes = plt.subplots(4, 1, figsize=(14, 10), height_ratios=[1, 3, 2, 2])
fig.subplots_adjust(hspace=0.05)

# 面板 1：市场状态泳道图（imshow）
ax1 = axes[0]
labels_2d = ts_labels.reshape(1, -1)
# 映射：低波动为浅灰，高波动为深灰
label_colors = np.where(labels_2d == high_vol_cluster, 1, 0)
cmap_regime = ListedColormap(["#d0d0d0", "#404040"])
ax1.imshow(
    label_colors, aspect="auto", cmap=cmap_regime, extent=[dates_num[0], dates_num[-1], 0, 1]
)
ax1.set_yticks([0.5])
ax1.set_yticklabels(["Regime"])
ax1.set_xlim(dates_num[0], dates_num[-1])
ax1.xaxis.set_visible(False)
ax1.set_title("S&P 500 Regime Detection via Wasserstein K-Means (1980-2025)")

# 添加图例
legend_elements = [
    Patch(facecolor="#d0d0d0", edgecolor="black", label="Low Volatility"),
    Patch(facecolor="#404040", edgecolor="black", label="High Volatility"),
]
ax1.legend(handles=legend_elements, loc="upper right", ncol=2, fontsize=8)

# 面板 2：累积收益率，对数尺度
ax2 = axes[1]
cum_returns = np.exp(np.cumsum(sp500_returns))
ax2.semilogy(dates_num, cum_returns, "k-", linewidth=0.5)
ax2.set_ylabel("Cumulative Return\n(log scale)")
ax2.set_xlim(dates_num[0], dates_num[-1])
ax2.xaxis.set_visible(False)
ax2.grid(True, alpha=0.3)

# 为高波动期添加阴影
high_vol_mask = ts_labels == high_vol_cluster
ax2.fill_between(
    dates_num,
    cum_returns.min(),
    cum_returns.max(),
    where=high_vol_mask,
    alpha=0.2,
    color="#404040",
)

# 面板 3：21 日滚动波动率
ax3 = axes[2]
roll_vol = pd.Series(sp500_returns).rolling(21).std() * np.sqrt(252) * 100
ax3.plot(dates_num, roll_vol.values, "b-", linewidth=0.5, alpha=0.7)
ax3.axhline(
    roll_vol.median(),
    color="gray",
    linestyle="--",
    alpha=0.5,
    label=f"Median: {roll_vol.median():.1f}%",
)
ax3.set_ylabel("21-day Vol\n(ann. %)")
ax3.set_xlim(dates_num[0], dates_num[-1])
ax3.xaxis.set_visible(False)
ax3.legend(loc="upper right", fontsize=8)
ax3.grid(True, alpha=0.3)

# 为高波动期添加阴影
ax3.fill_between(dates_num, 0, roll_vol.max(), where=high_vol_mask, alpha=0.2, color="#404040")

# 面板 4：Wasserstein 质心，即分位数函数
ax4 = axes[3]
quantiles = np.linspace(0, 1, WINDOW_LEN)
ax4.plot(
    quantiles,
    real_result.centroids[low_vol_cluster] * 100,
    "#3498db",
    linewidth=2,
    label="Low-Vol Centroid",
)
ax4.plot(
    quantiles,
    real_result.centroids[high_vol_cluster] * 100,
    "#e74c3c",
    linewidth=2,
    label="High-Vol Centroid",
)
ax4.axhline(0, color="gray", linestyle="--", alpha=0.5)
ax4.set_xlabel("Quantile")
ax4.set_ylabel("Return (%)")
ax4.legend(loc="upper left", fontsize=8)
ax4.set_title("Wasserstein Barycenters (Cluster Centroids)", fontsize=10)
ax4.grid(True, alpha=0.3)

# 设置日期面板的横轴格式
for ax in [ax1, ax2, ax3]:
    ax.xaxis_date()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 特征提取
#
# 构造本章特征目录中的三项特征：`wasserstein_cluster`、`cluster_distance` 与
# `tail_divergence`。

# %%
# 1. wasserstein_cluster：各时点的簇分派
wasserstein_cluster = ts_labels.copy()

# 2. cluster_distance：各窗口到所属质心的 Wasserstein 距离
segment_distances = np.zeros(real_lifted.sorted_segments.shape[0])
for i, (seg, lab) in enumerate(zip(real_lifted.sorted_segments, real_result.labels, strict=False)):
    segment_distances[i] = wasserstein_distance_1d(seg, real_result.centroids[lab], p=1.0)

# 将分段层面的距离聚合到时点层面，采用等权平均。每个时点可能被多个重叠窗口覆盖，
# 因此先累计距离和计数，再相除得到正确均值
ts_distance_sum = np.zeros(len(sp500_returns))
ts_distance_count = np.zeros(len(sp500_returns))
for start, dist in zip(real_lifted.starts, segment_distances, strict=False):
    end = min(start + WINDOW_LEN, len(sp500_returns))
    ts_distance_sum[start:end] += dist
    ts_distance_count[start:end] += 1

ts_cluster_distance = np.where(ts_distance_count > 0, ts_distance_sum / ts_distance_count, np.nan)

# %%
# 3. tail_divergence：Wasserstein 与矩方法簇分派的差异
# 矩方法聚类只使用均值与方差
mk_real = fit_moment_kmeans(
    real_lifted.segments, n_clusters=2, n_moments=2, random_state=RANDOM_STATE
)
moment_ts_labels = aggregate_segment_labels(
    real_lifted.starts, WINDOW_LEN, mk_real.labels, len(sp500_returns)
)
# 对齐标签，确保两种方法均以高波动 = 1 为约定
moment_vols = [sp500_returns[moment_ts_labels == i].std() for i in range(2)]
moment_high_vol = int(np.argmax(moment_vols))
if moment_high_vol != high_vol_cluster:
    moment_ts_labels = 1 - moment_ts_labels

# 两种方法不一致时 tail_divergence = 1，说明分布形态产生影响
tail_divergence = (wasserstein_cluster != moment_ts_labels).astype(np.float64)

# 合并为特征 DataFrame
feature_df = pl.DataFrame(
    {
        "timestamp": sp500_dates,
        "wasserstein_cluster": wasserstein_cluster,
        "cluster_distance": ts_cluster_distance,
        "tail_divergence": tail_divergence,
    }
)

print(f"Cluster distribution: {np.bincount(wasserstein_cluster)}")
print(f"Mean cluster distance: {np.nanmean(ts_cluster_distance):.6f}")
print(f"Tail divergence rate: {tail_divergence.mean():.1%} of days")
feature_df.tail(5)

# %% [markdown]
# `tail_divergence` 标记 Wasserstein 与矩方法不一致的时期，说明市场状态分类由尾部、
# 偏度等分布形态驱动，而不只是均值与方差。较高的尾部分歧可能意味着潜在对冲需求。

# %% [markdown]
# ## 小结
#
# **本 notebook 的主要结论：**
#
# 1. **Wasserstein K-Means** 能够刻画完整分布形态，而不只依赖矩
# 2. **Stream lift** 将时间序列转换为分布聚类问题
# 3. **MMD 验证**提供不依赖模型的聚类质量评估
# 4. 当分布在尾部、偏度等形态上存在差异时，WK-Means 通常取得**更高的 ARI**
# 5. 对于简单的均值—方差状态变化，矩方法可能取得相近表现
#
# **更适合使用 WK-Means 的情况：**
# - 市场状态变化涉及尾部行为或高阶矩
# - 需要对完整分布敏感的距离指标
# - 希望将质心解释为收益率分位数函数
#
# **参考文献**：Horvath 等（2021），"Clustering Market Regimes Using the Wasserstein Distance"
#
# **前序内容**：`11_hmm_regimes` 介绍 HMM、MS-AR 等参数化状态识别方法。
# **下一步**：`13_regime_as_feature` 介绍如何将状态特征接入机器学习流水线。
