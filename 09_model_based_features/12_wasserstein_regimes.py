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
# <a id="wasserstein-regime-clustering"></a>
#
# # 使用 Wasserstein 距离聚类市场状态
#
# **第 9 章 | 第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# 上一个 Notebook 拟合了一个模型，用于判断每个收益来自两个状态中的哪一个。本 Notebook 针对相同数据提出
# 了不同的问题：将收益序列切分为窗口，把每个窗口视为一个独立分布，再将相似的窗口分组。这里不假设市场
# 状态如何变化或如何切换，只假设存在一种衡量两个分布之间距离的方法。
#
# 这种度量就是 **Wasserstein 距离**；在一维情况下，它衡量的是两个分位数函数之间的距离。它考察的是整个
# 分布形状，而非均值和方差；额外的计算复杂度正是为此而付出：两个窗口的这两个矩可能相同，但亏损值的
# 分布位置可能不同。
#
# **学习目标**
#
# - 将收益序列切分为窗口，并把每个窗口视为经验分布。
# - 计算一维 Wasserstein 距离及其对应的重心分布，并理解为什么两者都可简化为对收益排序后的操作。
# - 使用该距离对窗口进行聚类，并依据真实标签衡量相同窗口的双矩概括遗漏了哪些信息。
# - 将结果转化为可由对应交易时段自身历史信息计算出的特征列；这要求在第一个数据块上拟合质心，再向前
#   为后续数据分配标签。
#
# **书中对应内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **前置条件**
#
# 先阅读 `11_hmm_regimes`，了解滤波与平滑之间的区别；这决定了下方特征的构造方式。并熟悉分位数和 k-means。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""使用 Wasserstein 距离将收益窗口视为分布并进行市场状态聚类。"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from matplotlib.patches import Patch
from ml4t.diagnostic.evaluation.drift import compute_psi, compute_wasserstein_distance
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from data import load_sp500_index
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "1980-01-01"
END_DATE = "2024-12-31"
WINDOW_LEN = 21
OVERLAP = 5
N_CLUSTERS = 2
WASSERSTEIN_P = 1.0
N_MOMENTS = 4
N_INIT = 10
MAX_ITER = 100
TRAIN_FRACTION = 0.6
N_STEPS = 2000
N_SWITCHES = 6
MMD_BOOTSTRAPS = 200
MMD_SAMPLE_SIZE = 200
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="cutting-the-series-into-distributions"></a>
#
# ## 将序列切分为多个分布
#
# **序列提升**将单个序列转化为多个分布。长度为 `WINDOW_LEN` 个交易时段的窗口沿收益序列滑动，每次移动
# `WINDOW_LEN - OVERLAP` 个交易时段；窗口的每个位置都对应一组同样长度的收益样本。对窗口内的收益排序会
# 丢弃其先后顺序，这正是目的：保留下来的是窗口所抽取的分布，因此来自相同分布、但顺序不同的两个窗口应
# 被视为相同。
#
# 窗口长度和重叠长度之间存在取舍。窗口越长，分布估计越准确，但对变化的反应越迟。重叠让同一份数据生成
# 更多窗口，却不会带来更多信息，因为相邻窗口共享 `OVERLAP` 个交易时段。

# %%
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class LiftedStream:
    """收益序列的窗口及其排序结果，并记录每个窗口的起始索引。"""

    segments: FloatArray
    sorted_segments: FloatArray
    starts: IntArray
    window_len: int
    step: int


def lift_stream(returns: FloatArray, window_len: int, overlap: int) -> LiftedStream:
    """将收益序列切分为长度为 `window_len` 的重叠窗口。"""
    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if window_len < 2:
        raise ValueError("window_len must be at least 2")
    if not 0 <= overlap < window_len:
        raise ValueError("overlap must be at least 0 and less than window_len")
    if returns.shape[0] < window_len:
        raise ValueError("returns must be at least window_len long")

    step = window_len - overlap
    windows = np.lib.stride_tricks.sliding_window_view(returns, window_shape=window_len)[::step]
    segments = np.ascontiguousarray(windows, dtype=np.float64)

    return LiftedStream(
        segments=segments,
        sorted_segments=np.sort(segments, axis=1),
        starts=np.arange(0, segments.shape[0] * step, step, dtype=np.int64),
        window_len=window_len,
        step=step,
    )


# %% [markdown]
# <a id="the-distance-and-the-average-it-implies"></a>
#
# ## 距离及其对应的平均分布
#
# 对于两个样本量相同的样本，$p$ 阶 Wasserstein 距离是匹配分位数之间距离的平均值：
#
# $$W_p(a, b) = \left(\frac{1}{n}\sum_{i=1}^{n} |a_{(i)} - b_{(i)}|^p\right)^{1/p}$$
#
# 其中，$a_{(i)}$ 是第 $i$ 小的值。对于两个样本量相同的一维样本，最优传输方案会按顺序匹配样本，因此
# 排序就完成了全部计算。每个分位数都会产生贡献，因此仅存在于少数最差收益中的差异也能在此体现，而不会
# 被方差所反映。
#
# 聚类除了距离还需要计算平均分布；与该距离相对应的平均分布称为**重心分布**，即令其到组内各样本的
# $W_p^p$ 之和最小的样本。由于该距离可拆分为各匹配分位数上的距离之和，最小化问题也可以逐分位数拆分，
# 因此有闭式解：$p = 1$ 时，重心分布是组内样本各分位数的中位数；$p = 2$ 时，则是各分位数的均值。


# %%
def wasserstein_distance_1d(sorted_a: FloatArray, sorted_b: FloatArray, p: float) -> float:
    """计算两个已排序且样本量相同的样本之间的 p 阶 Wasserstein 距离。"""
    if sorted_a.shape != sorted_b.shape:
        raise ValueError("both samples must have the same shape")
    return float((np.abs(sorted_a - sorted_b) ** p).mean() ** (1.0 / p))


def distances_to_centroid(
    sorted_segments: FloatArray, centroid: FloatArray, p: float
) -> FloatArray:
    """计算每个窗口到一个质心的距离。"""
    return (np.abs(sorted_segments - centroid[None, :]) ** p).mean(axis=1) ** (1.0 / p)


def wasserstein_barycenter_1d(sorted_members: FloatArray, p: float) -> FloatArray:
    """计算组内样本逐分位数的中位数（p 为 1）或均值（p 为 2）。"""
    if sorted_members.ndim != 2:
        raise ValueError("sorted_members must be two-dimensional")
    if sorted_members.shape[0] == 0:
        raise ValueError("a barycenter needs at least one member")
    if p == 1.0:
        return np.median(sorted_members, axis=0).astype(np.float64)
    if p == 2.0:
        return sorted_members.mean(axis=0).astype(np.float64)
    raise ValueError("p must be 1 or 2, the two exponents with a closed-form barycenter")


# %% [markdown]
# <a id="lloyds-algorithm-with-a-different-distance"></a>
#
# ## 使用不同距离的 Lloyd 算法
#
# 有了距离和平均分布，k-means 就不需要其他机制。将每个窗口分配给最近的质心，以组内成员的重心分布替换
# 质心，然后重复这一过程，直到质心不再移动。初始化采用 k-means++ 规则，但以 Wasserstein 距离替代欧氏
# 距离；整个拟合过程重复 `N_INIT` 次，因为 Lloyd 算法只能找到局部最优解，而且结果取决于初始位置。


# %%
@dataclass(frozen=True)
class ClusteringResult:
    """一次拟合得到的标签、质心，以及拟合过程的相关信息。"""

    labels: IntArray
    centroids: FloatArray
    inertia: float
    n_iter: int
    converged: bool


class WassersteinKMeans1D:
    """使用 p 阶 Wasserstein 距离对一维样本执行 k-means。"""

    def __init__(
        self,
        n_clusters: int,
        p: float,
        n_init: int,
        max_iter: int,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.p = p
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, sorted_segments: FloatArray) -> ClusteringResult:
        """运行 `n_init` 次 Lloyd 算法，并保留惯性值最低的拟合结果。"""
        if sorted_segments.shape[0] < self.n_clusters:
            raise ValueError("there must be at least as many windows as clusters")

        rng = np.random.default_rng(self.random_state)
        best = min(
            (
                self._lloyd(sorted_segments, self._seed_centroids(sorted_segments, rng))
                for _ in range(self.n_init)
            ),
            key=lambda result: result.inertia,
        )
        return best

    def predict(self, sorted_segments: FloatArray, centroids: FloatArray) -> IntArray:
        """将窗口分配给在其他数据上拟合出的最近质心。"""
        return self._distance_matrix(sorted_segments, centroids).argmin(axis=1).astype(np.int64)

    def _distance_matrix(self, sorted_segments: FloatArray, centroids: FloatArray) -> FloatArray:
        return np.column_stack(
            [distances_to_centroid(sorted_segments, centroid, self.p) for centroid in centroids]
        )

    def _seed_centroids(self, sorted_segments: FloatArray, rng: np.random.Generator) -> FloatArray:
        n_samples = sorted_segments.shape[0]
        centroids = np.empty((self.n_clusters, sorted_segments.shape[1]), dtype=np.float64)
        centroids[0] = sorted_segments[int(rng.integers(0, n_samples))]

        closest = distances_to_centroid(sorted_segments, centroids[0], self.p) ** 2
        for index in range(1, self.n_clusters):
            centroids[index] = sorted_segments[
                int(rng.choice(n_samples, p=closest / closest.sum()))
            ]
            closest = np.minimum(
                closest, distances_to_centroid(sorted_segments, centroids[index], self.p) ** 2
            )
        return centroids

    def _lloyd(self, sorted_segments: FloatArray, centroids: FloatArray) -> ClusteringResult:
        centroids = centroids.copy()
        converged = False
        iteration = 0

        for iteration in range(1, self.max_iter + 1):
            distances = self._distance_matrix(sorted_segments, centroids)
            labels = distances.argmin(axis=1)
            previous = centroids.copy()

            for index in range(self.n_clusters):
                members = sorted_segments[labels == index]
                if members.shape[0] == 0:
                    centroids[index] = sorted_segments[int(distances.min(axis=1).argmax())]
                else:
                    centroids[index] = wasserstein_barycenter_1d(members, p=self.p)

            movement = sum(
                wasserstein_distance_1d(previous[index], centroids[index], p=self.p)
                for index in range(self.n_clusters)
            )
            if movement < self.tol:
                converged = True
                break

        distances = self._distance_matrix(sorted_segments, centroids)
        return ClusteringResult(
            labels=distances.argmin(axis=1).astype(np.int64),
            centroids=centroids,
            inertia=float(distances.min(axis=1).sum()),
            n_iter=iteration,
            converged=converged,
        )


# %% [markdown]
# <a id="what-a-two-moment-summary-of-the-same-windows-can-do"></a>
#
# ## 相同窗口的双矩概括能做到什么
#
# 本节的核心比较方法是用一组简短的矩替代分布，并据此进行聚类。每个窗口都表示为前 `n_moments` 阶原始矩，
# 并乘以阶乘的倒数；这样得到的是截断级数展开，而不是一组尺度不可比的数值。之后对这些矩进行标准化，因为
# 欧氏空间中的 k-means 并不具备尺度不变性。
#
# 这是分布方法需要超越的基准，并非故意设定的弱基准：前两个矩就是均值和方差，大多数市场状态模型正是
# 依据这两个量来区分状态；使用 `N_MOMENTS` 阶矩，还能纳入偏度和峰度。
#
# 这里在这些特征上拟合两个模型而非一个，否则比较结果会混淆特征与算法的影响。在该空间中，k-means 将窗口
# 分配给最近的中心，因而得到大小相同的球形聚类；高斯混合模型则为每个成分拟合协方差，因此可以得到
# 拉长的聚类。由于两者读取的特征相同，它们结果之间的差异来自几何形状。


# %%
def moment_features(segments: FloatArray, n_moments: int) -> FloatArray:
    """计算每个窗口的前 `n_moments` 阶原始矩，并乘以阶乘的倒数。"""
    return np.column_stack(
        [
            (segments**order).mean(axis=1) / math.factorial(order)
            for order in range(1, n_moments + 1)
        ]
    )


@dataclass(frozen=True)
class MomentClustering:
    """在矩特征上拟合的模型，并保留其为新窗口分配标签所需的信息。"""

    labels: IntArray
    scaler: StandardScaler
    model: KMeans | GaussianMixture

    def predict(self, segments: FloatArray, n_moments: int) -> IntArray:
        """为拟合时未见过的窗口分配标签，并采用相同方式进行标准化。"""
        features = self.scaler.transform(moment_features(segments, n_moments))
        return self.model.predict(features).astype(np.int64)


def fit_moment_kmeans(
    segments: FloatArray, n_clusters: int, n_moments: int, random_state: int | None
) -> MomentClustering:
    """在标准化后的矩特征上执行 k-means。"""
    scaler = StandardScaler()
    features = scaler.fit_transform(moment_features(segments, n_moments))
    model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    return MomentClustering(
        labels=model.fit_predict(features).astype(np.int64), scaler=scaler, model=model
    )


def fit_moment_mixture(
    segments: FloatArray, n_components: int, n_moments: int, random_state: int | None
) -> MomentClustering:
    """在相同的标准化矩特征上拟合高斯混合模型。"""
    scaler = StandardScaler()
    features = scaler.fit_transform(moment_features(segments, n_moments))
    model = GaussianMixture(n_components=n_components, random_state=random_state, reg_covar=1e-6)
    model.fit(features)
    return MomentClustering(
        labels=model.predict(features).astype(np.int64), scaler=scaler, model=model
    )


# %% [markdown]
# <a id="reordering-the-clusters-so-the-labels-mean-something"></a>
#
# ## 重新排列聚类，使标签具有明确含义
#
# k-means 按照初始化产生的顺序返回聚类编号，而且一次拟合中的聚类 0 与另一次拟合中的聚类 0 并无关联。下方
# 要比较两次拟合，并将其标签作为特征，因此需要依据数据使用一条固定编号规则。此处采用与 `11_hmm_regimes`
# 相同的规则：根据分配到各聚类的窗口离散程度进行排序，确保编号较大的聚类始终具有更高波动率。


# %%
def order_by_dispersion(segments: FloatArray, labels: IntArray, n_clusters: int) -> IntArray:
    """重新标记聚类，使其按照成员的离散程度递增排序。"""
    spreads = [
        segments[labels == index].std() if np.any(labels == index) else np.inf
        for index in range(n_clusters)
    ]
    order = np.argsort(spreads)
    mapping = np.empty(n_clusters, dtype=np.int64)
    mapping[order] = np.arange(n_clusters, dtype=np.int64)
    return mapping


# %% [markdown]
# <a id="a-second-opinion-that-does-not-depend-on-the-distance-used-to-cluster"></a>
#
# ## 使用与聚类距离无关的另一种评估
#
# 惯性值无法比较两种方法，因为两者在各自的几何空间中计算这一数值。**最大均值差异**则给出一个任何一种
# 方法都未优化的数值：它通过核函数嵌入两个样本，并衡量其均值嵌入之间的距离；数值较小意味着两个样本看起来
# 像是从同一分布中抽取的。
#
# 此处对每种方法计算三次：分别衡量各聚类成员之间的差异，以及两个聚类之间的差异。采用自助法重抽样，
# 因为样本量较小时该估计量存在向上偏差，而自助法多次重抽样结果的中位数比单次结果更稳定。
#
# 核函数需要设置宽度，但这个值不能固定：若宽度远离数据尺度，所有核值都会接近 1 或 0，使差异度量失去意义。
# 中位数启发式根据数据确定宽度，取窗口两两距离的中位数；程序会打印所选数值，避免这一选择被隐藏。


# %%
def gaussian_kernel(x: FloatArray, y: FloatArray, sigma: float) -> FloatArray:
    """计算两组向量之间的高斯核矩阵。"""
    squared = np.sum(x * x, axis=1, keepdims=True) + np.sum(y * y, axis=1) - 2.0 * (x @ y.T)
    return np.exp(-np.maximum(squared, 0.0) / (2.0 * sigma * sigma))


def median_kernel_width(sample: FloatArray, rng: np.random.Generator, n_pairs: int = 2000) -> float:
    """采用中位数启发式，以随机样本对平方距离中位数的一半开平方作为宽度。"""
    left = rng.integers(0, sample.shape[0], size=n_pairs)
    right = rng.integers(0, sample.shape[0], size=n_pairs)
    squared = np.sum((sample[left] - sample[right]) ** 2, axis=1)
    return float(np.sqrt(np.median(squared[squared > 0.0]) / 2.0))


def maximum_mean_discrepancy(x: FloatArray, y: FloatArray, sigma: float) -> float:
    """计算高斯核下最大均值差异的有偏估计量。"""
    squared = (
        gaussian_kernel(x, x, sigma).mean()
        - 2.0 * gaussian_kernel(x, y, sigma).mean()
        + gaussian_kernel(y, y, sigma).mean()
    )
    return math.sqrt(max(float(squared), 0.0))


def bootstrap_discrepancy(
    first: FloatArray,
    second: FloatArray | None,
    sigma: float,
    n_bootstrap: int,
    sample_size: int,
    random_state: int | None,
) -> float:
    """计算重抽样差异的中位数；若未指定 `second`，则两组样本都从 `first` 中抽取。"""
    rng = np.random.default_rng(random_state)
    other = first if second is None else second
    values = [
        maximum_mean_discrepancy(
            first[rng.choice(first.shape[0], size=sample_size, replace=True)],
            other[rng.choice(other.shape[0], size=sample_size, replace=True)],
            sigma,
        )
        for _ in range(n_bootstrap)
    ]
    return float(np.median(values))


# %% [markdown]
# <a id="a-series-whose-regimes-are-known"></a>
#
# ## 市场状态已知的序列
#
# 基准比较需要真实标签，因此首先使用模拟数据。两组参数在固定位置交替出现：一组具有较小的正漂移和较低
# 波动率，另一组具有较小的负漂移，波动率则高出一倍以上。每个数据块都来自几何布朗运动，因此块内收益是
# 从同一正态分布中独立抽取的；发生切换时，变化的只有所采用的正态分布。
#
# 这使实验有利于任何能读取方差的方法。运行实验的目的不是证明分布方法有效，而是在真实情况完全由两个矩
# 决定时，观察双矩概括能恢复多少真实信息。


# %%
def simulate_gbm_log_returns(
    n_steps: int, mu: float, sigma: float, random_state: int
) -> FloatArray:
    """生成几何布朗运动在 `n_steps` 个单位区间上的对数收益。"""
    rng = np.random.default_rng(random_state)
    return (mu - 0.5 * sigma * sigma) + sigma * rng.standard_normal(n_steps)


def simulate_two_regime_stream(
    n_steps: int,
    calm: Mapping[str, float],
    stressed: Mapping[str, float],
    switch_points: Sequence[int],
    random_state: int,
) -> tuple[FloatArray, IntArray]:
    """生成一个收益序列，使其在给定索引处切换两组参数。"""
    rng = np.random.default_rng(random_state)
    cuts = sorted({int(point) for point in switch_points if 0 < point < n_steps})
    boundaries = [0, *cuts, n_steps]
    returns = np.empty(n_steps, dtype=np.float64)
    regimes = np.empty(n_steps, dtype=np.int64)

    for block, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        regime = block % 2
        parameters = calm if regime == 0 else stressed
        returns[start:end] = simulate_gbm_log_returns(
            end - start,
            mu=parameters["mu"],
            sigma=parameters["sigma"],
            random_state=int(rng.integers(0, 2**32 - 1)),
        )
        regimes[start:end] = regime

    return returns, regimes


# %%
CALM = {"mu": 0.0005, "sigma": 0.01}
STRESSED = {"mu": -0.0003, "sigma": 0.025}

switch_points = [int(N_STEPS * (index + 1) / (N_SWITCHES + 1)) for index in range(N_SWITCHES)]
simulated_returns, true_regime = simulate_two_regime_stream(
    N_STEPS, CALM, STRESSED, switch_points, random_state=SEED
)

simulated = lift_stream(simulated_returns, window_len=WINDOW_LEN, overlap=OVERLAP)
window_truth = np.array(
    [
        int(true_regime[start : start + WINDOW_LEN].mean() > 0.5)
        for start in simulated.starts.tolist()
    ],
    dtype=np.int64,
)

print(f"Simulated sessions: {N_STEPS:,}, switches: {len(switch_points)}")
print(f"Sessions in the calm regime: {int((true_regime == 0).sum()):,}")
print(f"Windows: {simulated.segments.shape[0]}, each {WINDOW_LEN} sessions, step {simulated.step}")
print(f"Windows whose majority regime is the stressed one: {int(window_truth.sum())}")

# %% [markdown]
# 跨越切换点的窗口包含来自两种市场状态的收益，因此以所含交易时段较多的状态作为其真实标签。该约定能为
# 每个窗口指定唯一标签，也使完美评分仍有可能；但混合窗口最难分类，因为其收益来自两个分布，而在两边占比
# 接近时，多数规则得到的正确标签带有任意性。

# %%
simulated_wasserstein = WassersteinKMeans1D(
    n_clusters=N_CLUSTERS,
    p=WASSERSTEIN_P,
    n_init=N_INIT,
    max_iter=MAX_ITER,
    random_state=SEED,
).fit(simulated.sorted_segments)

simulated_moments = fit_moment_kmeans(
    simulated.segments, n_clusters=N_CLUSTERS, n_moments=N_MOMENTS, random_state=SEED
)
simulated_mixture = fit_moment_mixture(
    simulated.segments, n_components=N_CLUSTERS, n_moments=N_MOMENTS, random_state=SEED
)


def relabelled(labels: IntArray) -> IntArray:
    """重新编号同一组分配结果，使波动率更高的聚类编号更大。"""
    return order_by_dispersion(simulated.segments, labels, N_CLUSTERS)[labels]


methods = {
    "Wasserstein k-means": relabelled(simulated_wasserstein.labels),
    "k-means on moments": relabelled(simulated_moments.labels),
    "Gaussian mixture on moments": relabelled(simulated_mixture.labels),
}

print(f"Wasserstein k-means converged: {simulated_wasserstein.converged}")
print(f"Iterations of the best of {N_INIT} initializations: {simulated_wasserstein.n_iter}")
for name, labels in methods.items():
    print(f"Windows per cluster, {name}: {np.bincount(labels).tolist()}")

# %% [markdown]
# **调整兰德指数**将聚类结果与真实标签进行比较，不受聚类编号影响：它统计两种划分都归入同组或分到不同组的
# 窗口对数量，并扣除具有相同聚类规模的随机划分预期得到的一致性。取值为 1 表示完全匹配，取值为 0 表示
# 与随机结果相当。
#
# 表格同时报告该指数、各聚类内部的差异，以及两个聚类之间的差异。此处不报告轮廓系数：该系数必须在选定的
# 空间中计算，而这几种方法使用不同的空间进行聚类，因此无论选择哪个空间，都会偏袒在该空间中优化的方法。

# %%
sigma = median_kernel_width(simulated.sorted_segments, np.random.default_rng(SEED))
print(f"Kernel width from the median heuristic: {sigma:.4f}")

comparison_rows = []
for name, labels in methods.items():
    members = [simulated.sorted_segments[labels == index] for index in range(N_CLUSTERS)]
    comparison_rows.append(
        {
            "method": name,
            "adjusted Rand index against the truth": adjusted_rand_score(window_truth, labels),
            "discrepancy within the calmer cluster": bootstrap_discrepancy(
                members[0], None, sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
            "discrepancy within the more volatile cluster": bootstrap_discrepancy(
                members[1], None, sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
            "discrepancy between the clusters": bootstrap_discrepancy(
                members[0], members[1], sigma, MMD_BOOTSTRAPS, MMD_SAMPLE_SIZE, SEED
            ),
        }
    )

display(pd.DataFrame(comparison_rows).set_index("method"))

# %% [markdown]
# 应将三行结果彼此比较，而非只比较第一行与真实标签。模拟数据的变化仅涉及漂移和波动率，因此矩特征已包含
# 所有相关信息；然而，基于这些特征的两种拟合结果仍相差很大，而混合模型的结果接近 Wasserstein 方法。
# 两种矩拟合结果的差异并非来自可用信息，而是来自它们能够构造的聚类形状。因此，第一行与第二行之间的大部分
# 差距源于 k-means 对标准化矩施加的等规模球形几何约束，而非矩方法本身的局限。
#
# 差异度量揭示了兰德指数无法说明的内容。每种方法形成的聚类，其内部成员都比与其他聚类的成员更加相似，
# 因此三种方法都找到了真实划分；但只有与真实标签的比较才能说明哪种划分正确。这反映了问题的一般特点：
# 无监督方法总能报告清晰的分离结果，而在真实数据中没有真实标签列可供核对。

# %% [markdown]
# <a id="which-session-carries-a-windows-label"></a>
#
# ## 窗口标签应标记在哪个交易时段
#
# 覆盖从 $t$ 到 $t + h - 1$ 个交易时段的窗口，只有在 $t + h - 1$ 时段收盘后才完整，因此该时段才是
# 首个可以标记此窗口标签的时点。显而易见的替代做法，是将标签回填到窗口覆盖的每个交易时段；这样一来，
# 时段 $t$ 上的标签就会使用截至 $t + h - 1$ 的收益计算，读取该标签的模型也就读取了自身未来信息。
#
# 因此，下方函数会将每个标签标记在其窗口的最后一个交易时段，并一直保留到下一个窗口闭合。由此产生两个
# 实际后果：第一个窗口闭合前的交易时段完全没有标签；市场状态变化只有在足够多的新状态观测进入窗口并令其
# 跨过分类边界后才会显现，因此最多会延迟一个窗口长度加一个步长。


# %%
def label_at_window_close(
    starts: IntArray, window_len: int, labels: IntArray, n_sessions: int
) -> FloatArray:
    """将每个窗口的标签标记在其闭合的交易时段，并保留至下一个窗口闭合。"""
    closes = starts + window_len - 1
    inside = closes < n_sessions
    stamped = pd.Series(np.nan, index=np.arange(n_sessions))
    stamped.iloc[closes[inside]] = labels[inside]
    return stamped.ffill().to_numpy()


# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"])
sessions = np.arange(N_STEPS)

ax = axes[0, 0]
for regime, color, name in ((0, COLORS["blue"], "calm"), (1, COLORS["copper"], "stressed")):
    mask = true_regime == regime
    ax.scatter(sessions[mask], simulated_returns[mask], s=1, alpha=0.5, color=color, label=name)
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.6)
ax.set_xlabel("Session")
ax.set_ylabel("Log return")
ax.set_title("The simulated series, colored by the regime that drew it", fontsize=9)
ax.legend(fontsize=7, markerscale=4)

ax = axes[0, 1]
window_means = simulated.segments.mean(axis=1)
window_spreads = simulated.segments.std(axis=1)
for regime, color in ((0, COLORS["blue"]), (1, COLORS["copper"])):
    mask = methods["Wasserstein k-means"] == regime
    ax.scatter(window_spreads[mask], window_means[mask], s=10, alpha=0.7, color=color)
ax.set_xlabel("Standard deviation within the window")
ax.set_ylabel("Mean within the window")
ax.set_title("The clusters divide the windows along the spread", fontsize=9)

ax = axes[1, 0]
inferred = label_at_window_close(
    simulated.starts, WINDOW_LEN, methods["Wasserstein k-means"], N_STEPS
)
ax.step(sessions, true_regime, where="post", linewidth=1, color=COLORS["neutral"], label="drawn")
ax.step(sessions, inferred, where="post", linewidth=1.2, color=COLORS["blue"], label="assigned")
ax.set_yticks([0, 1])
ax.set_yticklabels(["calm", "stressed"])
ax.set_xlabel("Session")
ax.set_title("The assignment follows the switch a window late", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1, 1]
quantiles = np.linspace(0, 1, WINDOW_LEN)
ordered = simulated_wasserstein.centroids[
    np.argsort(order_by_dispersion(simulated.segments, simulated_wasserstein.labels, N_CLUSTERS))
]
for position, color, name in (
    (0, COLORS["blue"], "calmer"),
    (1, COLORS["copper"], "more volatile"),
):
    ax.plot(quantiles, ordered[position], linewidth=1.6, color=color, label=name)
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.6)
ax.set_xlabel("Quantile")
ax.set_ylabel("Log return")
ax.set_title("The two barycenters differ at every quantile", fontsize=9)
ax.legend(fontsize=7)

fig.suptitle("What the clustering recovers from a series whose regimes are known")
show_with_alt(
    fig,
    "Four panels on simulated data. The top left scatters returns against session with the "
    "two regimes in different colors, the stressed blocks visibly wider. The top right plots "
    "each window's mean against its standard deviation, colored by cluster, and the split "
    "runs vertically along the standard deviation with the means overlapping. The bottom left "
    "steps the drawn regime and the assigned one against session; they agree except for a "
    "short lag after each switch. The bottom right draws the two cluster barycenters as "
    "quantile functions, one flatter and one steeper, separated across the whole range.",
)

# %% [markdown]
# 反过来看，右上方面板说明了该方法为何值得付出计算成本。聚类沿离散程度方向分开，而均值相互重叠，说明
# 窗口是按波动率而非漂移进行划分的。在本次模拟中，这是正确的划分，双矩概括本来也能发现这一点。右下方面板
# 则展示了算法实际操作的对象如何体现相同划分：两个分位数函数在整个范围内都彼此分离，而非只由某个概括数值
# 体现差异。

# %% [markdown]
# <a id="the-same-construction-on-the-index-fitted-forward"></a>
#
# ## 对指数数据采用相同构造，并向前拟合
#
# 上述内容均在整个样本上拟合，这是将结果与已知真实标签比较所需的做法，却不是特征可以采用的做法。真实数据
# 部分按时间切分窗口：在最前面的 `TRAIN_FRACTION` 比例窗口上拟合质心，然后将每个窗口分配给最近的固定质心。
# 切分点之后的窗口会与未使用其内部任何交易时段拟合出的质心进行比较。
#
# 此处只进行一次切分，而不是滚动重拟合，这是一个值得明确说明的简化。滚动重拟合会遇到 `11_hmm_regimes`
# 中描述的问题：聚类编号会随拟合而变化，因此必须根据成员的某种特征固定编号；上文的排序规则可用于此目的。

# %%
index_prices = (
    load_sp500_index()
    .select(["timestamp", "close"])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
)

index_returns = np.log(index_prices["close"].to_numpy()[1:] / index_prices["close"].to_numpy()[:-1])
index_dates = pd.DatetimeIndex(index_prices["timestamp"].to_list()[1:])

index_windows = lift_stream(index_returns, window_len=WINDOW_LEN, overlap=OVERLAP)
n_train_windows = int(index_windows.segments.shape[0] * TRAIN_FRACTION)
train_windows = index_windows.sorted_segments[:n_train_windows]

print(
    f"S&P 500 index: {len(index_returns):,} daily returns, {index_dates[0].date()} to {index_dates[-1].date()}"
)
print(f"Windows: {index_windows.segments.shape[0]}, of which fitted on: {n_train_windows}")
print(
    f"First session the centroids may be used on: {index_dates[n_train_windows * index_windows.step + WINDOW_LEN - 1].date()}"
)

# %%
estimator = WassersteinKMeans1D(
    n_clusters=N_CLUSTERS, p=WASSERSTEIN_P, n_init=N_INIT, max_iter=MAX_ITER, random_state=SEED
)
index_fit = estimator.fit(train_windows)
index_order = order_by_dispersion(
    index_windows.segments[:n_train_windows], index_fit.labels, N_CLUSTERS
)
index_centroids = index_fit.centroids[np.argsort(index_order)]
index_labels = estimator.predict(index_windows.sorted_segments, index_centroids)

STRESSED_CLUSTER = N_CLUSTERS - 1

print(f"Converged: {index_fit.converged} in {index_fit.n_iter} iterations")
print(f"Windows per cluster over the whole sample: {np.bincount(index_labels).tolist()}")
print(
    f"Windows per cluster over the fitted block: {np.bincount(index_labels[:n_train_windows]).tolist()}"
)
print(f"Windows per cluster after it: {np.bincount(index_labels[n_train_windows:]).tolist()}")

# %% [markdown]
# 两个数据块中，更高波动率聚类所占窗口比例不同；这是信息而非缺陷：质心保持固定，因此切分点之后的比例说明
# 后续样本有多少次呈现出早期样本中承压窗口的特征。

# %% [markdown]
# <a id="what-the-two-clusters-were-and-what-holding-through-one-would-have-been"></a>
#
# ## 两个聚类代表什么，以及在其中持仓会是什么结果
#
# 标签在标记时段收盘后才能得知，因此它能用于交易的是下一时段的收益。下方只考察切分点之后的数据块，并将
# 每个标签保持一个交易时段，再读取后续收益。
#
# 下表报告两种不同的收益序列，并按各列所属的序列命名，因为它们回答的问题不同；若将两者混为一谈，就会
# 夸大市场状态研究的结论。
#
# - 标为**处于该市场状态时**的列，仅描述标签所选交易时段的收益，是指数的条件统计量。
# - 标为**仅在该市场状态下持仓**的列，描述一条规则：在评估数据块的每个交易时段中，标签指向该状态时持有
#   指数，否则持有现金。现金时段的收益为零，净值曲线保持平坦，因此均值会从原有方向趋近于零；回撤则是
#   实际可能承受的回撤。这里未计入交易成本和滑点。
#
# 只对处于某市场状态的交易时段进行复利计算更容易实现，但会剪掉时段之间的空档。无论采用哪种计算方式，
# 最深回撤都相同：相同收益按相同顺序累积，区别仅在于是否保留净值不变的区段。按单位时间计算的量则会
# 变化。均值和波动率是按少于该规则实际暴露时段数的样本进行年化，而历时两年才恢复的回撤会被报告为历时
# 一年。

# %%
SESSIONS_PER_YEAR = 252

index_label_series = pd.Series(
    label_at_window_close(index_windows.starts, WINDOW_LEN, index_labels, len(index_returns)),
    index=index_dates,
)
held = index_label_series.shift(1)
test_start = index_dates[n_train_windows * index_windows.step + WINDOW_LEN - 1]
evaluated = index_dates > test_start
returns_series = pd.Series(index_returns, index=index_dates)

regime_rows = []
for cluster, name in ((0, "calmer"), (STRESSED_CLUSTER, "more volatile")):
    inside = evaluated & (held == cluster).to_numpy()
    while_inside = returns_series[inside]
    rule = np.where(inside, index_returns, 0.0)[evaluated]
    curve = np.exp(np.cumsum(rule))
    regime_rows.append(
        {
            "regime": name,
            "sessions": int(inside.sum()),
            "share of the evaluated block": inside.sum() / int(evaluated.sum()),
            "annualized mean, in this regime": SESSIONS_PER_YEAR * while_inside.mean(),
            "annualized volatility, in this regime": np.sqrt(SESSIONS_PER_YEAR)
            * while_inside.std(),
            "worst single session, in this regime": while_inside.min(),
            "annualized mean, holding only here": SESSIONS_PER_YEAR * rule.mean(),
            "annualized volatility, holding only here": np.sqrt(SESSIONS_PER_YEAR) * rule.std(),
            "deepest drawdown, holding only here": float(
                (curve / np.maximum.accumulate(curve) - 1.0).min()
            ),
        }
    )

display(pd.DataFrame(regime_rows).set_index("regime").T)

# %% [markdown]
# 条件波动率不同是构造时就决定的，因为聚类正是按照波动率排序的；因此，这一行用于检查排序是否如预期生效，
# 而非作为研究结果。条件平均收益才是结果，也是本章后续 Notebook 使用的不对称性依据：两种市场状态并非来自
# 一个只在离散程度上有所区别的共同分布。
#
# 读者实际需要选择的是这两条规则，而它们都不是直接持有指数。每条规则都会在数据块的部分时段持有指数，
# 其余时段持有现金；因此，规则的均值等于条件均值乘以持仓时段比例，会更接近零，但不一定更小，且负的
# 条件均值会变得更高。规则的波动率并非简单缩放后的条件波动率，因为在持仓时段和现金时段之间切换本身就会
# 产生变化；表中的变化方向取决于本样本。
#
# 两条规则之间的差异，是此处唯一能在双方都使用相同时段进行的比较。

# %% [markdown]
# <a id="the-distance-between-the-two-clusters-returns"></a>
#
# ## 两个聚类的收益分布之间的距离
#
# 聚类处理的是窗口。另一个问题是两个聚类中各个收益值的分布相差多远；`ml4t-diagnostic` 提供了两个用于
# 生产环境模型监控的度量。`compute_wasserstein_distance` 通过置换校准阈值，因此距离会与“来自同一分布”
# 的零假设进行比较，而非与某个固定数值比较。`compute_psi` 会对两个样本分箱，并将每箱的对称相对差异求和；
# 它的阈值属于惯例，而非统计检验。

# %%
calmer_returns = returns_series[evaluated & (held == 0).to_numpy()].to_numpy()
stressed_returns = returns_series[evaluated & (held == STRESSED_CLUSTER).to_numpy()].to_numpy()

distance = compute_wasserstein_distance(calmer_returns, stressed_returns, random_state=SEED)
stability = compute_psi(calmer_returns, stressed_returns)

print(f"Wasserstein distance between the two clusters' returns: {distance.distance:.6f}")
print(f"Permutation threshold at the default level: {distance.threshold:.6f}")
print(
    f"Population stability index: {stability.psi:.4f}, which the library calls {stability.alert_level}"
)

# %% [markdown]
# 两个数值都很大，这并不意外：两个样本正是通过读取其分布的程序分开的。置换阈值提供了一个比较尺度；否则，
# 以每日对数收益为单位表示的距离难以解读。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)
stressed_mask = (held == STRESSED_CLUSTER).to_numpy() & evaluated

ax = axes[0]
cumulative = np.exp(np.cumsum(index_returns))
ax.semilogy(index_dates, cumulative, linewidth=0.6, color=COLORS["blue"])
ax.fill_between(
    index_dates,
    cumulative.min(),
    cumulative.max(),
    where=stressed_mask,
    alpha=0.2,
    color=COLORS["copper"],
)
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_ylabel("Index, log scale")
ax.set_title("The shaded windows fall on the declines, not around them", fontsize=9)
ax.legend(
    handles=[
        Patch(facecolor=COLORS["copper"], alpha=0.3, label="assigned to the volatile cluster")
    ],
    fontsize=7,
    loc="upper left",
)

ax = axes[1]
rolling = pd.Series(index_returns, index=index_dates).rolling(WINDOW_LEN).std() * np.sqrt(
    SESSIONS_PER_YEAR
)
ax.plot(index_dates, rolling, linewidth=0.6, color=COLORS["blue"])
ax.fill_between(
    index_dates, 0, float(rolling.max()), where=stressed_mask, alpha=0.2, color=COLORS["copper"]
)
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_ylabel("Annualized")
ax.set_title(f"Realized volatility over the same {WINDOW_LEN} sessions", fontsize=9)

ax = axes[2]
ax.plot(index_dates, index_label_series, linewidth=0.6, color=COLORS["neutral"])
ax.axvline(test_start, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_yticks([0, 1])
ax.set_yticklabels(["calmer", "volatile"])
ax.set_xlabel("Session")
ax.set_title("The label itself, held between window closes", fontsize=9)

fig.suptitle("Centroids fitted before the dashed line, assigned forward after it")
show_with_alt(
    fig,
    "Three stacked panels over the index history with a dashed vertical line at the end of "
    "the fitted block. The top plots the cumulative index on a log scale with shaded bands "
    "where the label is the volatile cluster; the bands sit on the sharp declines. The middle "
    "plots rolling realized volatility with the same shading, and the shaded stretches line "
    "up with the peaks. The bottom draws the label as a two-level line, flat for long "
    "stretches and switching in short bursts.",
)

# %% [markdown]
# 中间面板最需要审慎解读。标签与相同窗口的滚动标准差高度一致，因此需要追问：与直接对该标准差设阈值相比，
# 聚类究竟带来了什么？对于此序列和两类聚类，答案并不多：两者仅在边界附近的交易时段出现分歧，后续 Notebook
# 需要证明这种分歧具有价值。
#
# 聚类的优势在于其构造方式易于扩展。改为三类、更长窗口，或改为识别偏度不同而非离散程度不同的分布，都只需
# 为同一段代码提供不同参数，而且这些方法都无须选择阈值。

# %% [markdown]
# <a id="the-three-columns"></a>
#
# ## 三个特征列
#
# 本章的特征目录要求生成三列；每一列都会在窗口闭合时标记并保持不变，因此每个值都只取决于截至其所在时段
# （含该时段）的收益。
#
# - `wasserstein_cluster` 表示分配结果；聚类已排序，因此编号越大，波动率越高。
# - `cluster_distance` 表示窗口到其所属质心的距离。无论窗口是否与质心相似，它都会被分配给最近的质心；
#   因此，这一列可用于判断分配是否有意义：数值较大意味着该环境未出现在拟合数据块中。
# - `tail_divergence` 在 Wasserstein 分配结果与相同窗口的双矩分配结果不一致时取 1。两种方法读取的信息
#   差异在于均值和方差遗漏的所有内容，因此出现分歧，意味着窗口分布形状与其前两个矩指向不同结论。但此列
#   不会记录具体是哪一部分形状造成了差异。

# %%
N_MOMENT_BASELINE = 2

moment_fit = fit_moment_kmeans(
    index_windows.segments[:n_train_windows],
    n_clusters=N_CLUSTERS,
    n_moments=N_MOMENT_BASELINE,
    random_state=SEED,
)
moment_order = order_by_dispersion(
    index_windows.segments[:n_train_windows], moment_fit.labels, N_CLUSTERS
)
moment_labels_index = moment_order[
    moment_fit.predict(index_windows.segments, n_moments=N_MOMENT_BASELINE)
]

window_distances = np.array(
    [
        wasserstein_distance_1d(window, index_centroids[label], p=WASSERSTEIN_P)
        for window, label in zip(index_windows.sorted_segments, index_labels.tolist(), strict=True)
    ]
)
disagreement = (index_labels != moment_labels_index).astype(np.int64)

features = (
    pl.DataFrame(
        {
            "timestamp": index_dates,
            "wasserstein_cluster": label_at_window_close(
                index_windows.starts, WINDOW_LEN, index_labels, len(index_returns)
            ),
            "cluster_distance": label_at_window_close(
                index_windows.starts, WINDOW_LEN, window_distances, len(index_returns)
            ),
            "tail_divergence": label_at_window_close(
                index_windows.starts, WINDOW_LEN, disagreement, len(index_returns)
            ),
        }
    )
    .with_columns(pl.exclude("timestamp").fill_nan(None))
    .filter(pl.Series(evaluated))
    .drop_nulls()
)

forward_disagreement = disagreement[n_train_windows:]

print(f"Feature rows: {features.height:,} of {len(index_returns):,} sessions")
print(f"First session carrying a feature: {features['timestamp'][0].date()}")
print(
    "Forward windows where the two assignments disagree: "
    f"{int(forward_disagreement.sum())} of {forward_disagreement.size}"
)
display(features.describe())
display(features.tail(3))

# %% [markdown]
# 特征行数远少于交易时段数，且这是出于两个有意为之的原因。第一个窗口闭合前没有可保留的值；拟合数据块也
# 全部舍弃，因为两组质心和聚类编号都由这些窗口计算得出：无论如何标记窗口，在这些时段上生成的特征都会是
# 用输入本身描述拟合结果。若要保留这些年份，需要按时间顺序每个数据块重拟合一次；案例研究采用的正是这种构造。
#
# 分歧率是传递给 `13_regime_as_feature` 的关键数值。若分歧率接近零，说明该列近乎恒定、没有价值；若接近
# 一半，则说明两种方法几乎毫无关联，其中一种可能有误。此处的分歧率介于两者之间，只有在这种情况下，该列
# 才可能包含有效信息。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# 1. **序列提升将一个序列变成多个样本，排序则构成全部计算。** 两个等长样本之间的一维 Wasserstein 距离
#    是匹配分位数距离的平均值，其重心分布则是逐分位数计算的中位数或均值；因此，k-means 无须采用新优化器。
# 2. **读取完整分布的方法优于仅读取四个矩的方法，差异来自几何形状。** 基于相同四个矩的高斯混合模型
#    接近分布方法的结果，而 k-means 则没有；这说明大部分差异来自 k-means 可构造的聚类形状，而非矩方法
#    遗漏的信息。
# 3. **窗口标签应标记在窗口闭合时。** 将其回填到窗口覆盖的所有交易时段是很自然的写法，但会把某个时段的
#    未来信息放进其特征。正确做法的代价是序列开始处需要预热，每次切换后还会有最长一个窗口加一个步长的延迟。
# 4. **基于全样本拟合的质心同样不能直接用作特征。** 应在第一个数据块上拟合质心，只保留其后的特征列；
#    后续窗口落入各聚类的比例才有意义，因为聚类并非为了容纳这些窗口而构造。之后再标记标签无法恢复被用于
#    拟合的年份，只有按时间顺序重拟合才能做到。
# 5. **无监督方法总会报告清晰的分离。** 此处每种方法的聚类在最大均值差异上都相距很远，包括最无法恢复
#    真实状态的方法。若没有真实标签列可供核对，分离统计量只能说明算法运行了，并不能说明划分是否重要。
#
# **参考文献**：Horvath、Issa 和 Muguruza（2021），"Clustering Market Regimes Using the Wasserstein Distance"。
#
# **上一节**：`11_hmm_regimes` 拟合市场状态切换模型，而非对窗口进行聚类。**下一节**：`13_regime_as_feature`
# 将市场状态特征列用于下游模型。
