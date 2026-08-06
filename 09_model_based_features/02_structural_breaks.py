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
# # 结构突变检测
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍金融时间序列结构突变检测的经典统计方法与机器学习方法。
#
# **学习目标**：
# - 使用 Zivot-Andrews 与 Bai-Perron 检验识别结构突变
# - 实现 CUSUM 与 MOSUM 监控统计量，用于在线断点检测
# - 将断点检测表述为二分类问题，即 ADIA Lab 方法
# - 为断点分类构造位置、尺度、分布与依赖结构变化等统计特征
# - 使用 Fisher 聚合合并不同窗口长度下的检验证据
#
# **教材对应章节**：第 9 章第 9.1 节（诊断与平稳性特征）
#
# **前置内容**：先完成 `01_visual_diagnostics`，掌握平稳性检验基础；同时需要了解
# 假设检验。

# %%
"""结构突变检测：经典统计检验与机器学习分类。"""

import warnings
from typing import Any

warnings.filterwarnings("ignore")

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import ruptures as rpt
from arch.unitroot import ZivotAndrews
from IPython.display import display
from lightgbm import LGBMClassifier
from ml4t.engineer.features.statistics import (
    coefficient_of_variation,
    rolling_drift,
    rolling_kl_divergence,
    rolling_wasserstein,
)
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict, cross_val_score

from data import load_etfs
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 加载数据
#
# 使用 SPY 演示真实金融数据上的断点检测，并使用合成序列演示 ADIA Lab 的分类表述。

# %%
etfs = load_etfs(symbols=["SPY"])

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")

spy = (
    etfs.filter((pl.col("timestamp") >= START.date()) & (pl.col("timestamp") <= END.date()))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

spy_pd = spy.to_pandas().set_index("timestamp")
spy_pd.index = pd.DatetimeIndex(spy_pd.index)
spy_pd["returns"] = np.log(spy_pd["close"]).diff() * 100

print(
    f"SPY: {len(spy_pd):,} observations ({spy_pd.index.min().date()} to {spy_pd.index.max().date()})"
)

# %% [markdown]
# # 第一部分：经典结构突变检验
#
# 这些检验用于识别序列水平、趋势或波动率中的断点，并据此生成
# `za_break_detected`、`days_since_break`、`pre_break_mean` 与
# `post_break_mean` 等特征。

# %% [markdown]
# ### Zivot-Andrews 检验
#
# 该检验允许存在一个内生确定的结构断点，并在此条件下检验单位根。与标准 ADF 不同，
# 它不要求整个样本期的数据生成过程保持不变。


# %%
def run_zivot_andrews(series: pd.Series, name: str) -> dict:
    """运行 Zivot-Andrews 检验，并返回包含断点位置的结果。"""
    series = series.dropna()
    za = ZivotAndrews(series, lags=12, trend="ct", trim=0.15)

    return {
        "series": name,
        "za_stat": za.stat,
        "za_pval": za.pvalue,
        "critical_1pct": za.critical_values["1%"],
        "critical_5pct": za.critical_values["5%"],
        "reject_h0": za.pvalue < 0.05,
    }


za_result = run_zivot_andrews(spy_pd["close"], "SPY Levels")
print("=== Zivot-Andrews Test: SPY Levels ===")
print(f"Statistic: {za_result['za_stat']:.4f}")
print(f"P-value: {za_result['za_pval']:.4f}")
print(f"5% critical: {za_result['critical_5pct']:.4f}")
print(f"Reject H0: {za_result['reject_h0']}")

# %% [markdown]
# ### Bai-Perron：使用 `ruptures` 识别多个断点
#
# Zivot-Andrews 最多识别一个断点。对于跨度数十年的数据，出现多个结构断点很常见，
# 如 2008 年金融危机与 COVID 冲击。`ruptures` 库实现了 Bai-Perron 风格的分段。


# %%
def detect_multiple_breaks(series: np.ndarray, n_breaks: int = 3, model: str = "l2") -> dict:
    """使用 PELT 或动态规划检测多个断点。

    参数：
        series：一维数值数组
        n_breaks：预期断点数
        model：成本模型；`l2` 用于均值变化，`rbf` 用于分布变化
    """
    # 带惩罚项的 PELT，自动确定断点数
    algo_pelt = rpt.Pelt(model=model, min_size=60).fit(series)
    breaks_pelt = algo_pelt.predict(pen=np.log(len(series)) * series.var())

    # 二元分割，使用固定断点数
    algo_binseg = rpt.Binseg(model=model, min_size=60).fit(series)
    breaks_binseg = algo_binseg.predict(n_bkps=n_breaks)

    return {
        "pelt_breaks": breaks_pelt[:-1],  # 移除等于序列长度的最后一项
        "binseg_breaks": breaks_binseg[:-1],
    }


prices = spy_pd["close"].dropna().values
breaks = detect_multiple_breaks(prices, n_breaks=4)

print(f"PELT breaks: {len(breaks['pelt_breaks'])} detected")
print(f"BinSeg breaks: {len(breaks['binseg_breaks'])} detected (requested 4)")

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

dates = spy_pd["close"].dropna().index

# PELT 结果
ax = axes[0]
ax.plot(dates, prices, linewidth=0.8)
for bp in breaks["pelt_breaks"]:
    if bp < len(dates):
        ax.axvline(dates[bp], color="red", linestyle="--", alpha=0.7)
        ax.text(
            dates[bp],
            prices.max() * 0.95,
            dates[bp].strftime("%Y-%m"),
            rotation=45,
            fontsize=8,
            color="red",
        )
ax.set_title(f"PELT: {len(breaks['pelt_breaks'])} Break Points Detected")
ax.set_ylabel("Price")

# BinSeg 结果
ax = axes[1]
ax.plot(dates, prices, linewidth=0.8)
for bp in breaks["binseg_breaks"]:
    if bp < len(dates):
        ax.axvline(dates[bp], color="red", linestyle="--", alpha=0.7)
        ax.text(
            dates[bp],
            prices.max() * 0.95,
            dates[bp].strftime("%Y-%m"),
            rotation=45,
            fontsize=8,
            color="red",
        )
ax.set_title("Binary Segmentation: 4 Break Points")
ax.set_ylabel("Price")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 由断点派生特征
#
# 将识别出的断点转换为可供下游机器学习模型使用的特征。


# %%
def compute_break_features(
    series: np.ndarray, breaks: list, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """将断点转换为时变特征。"""
    n = len(series)
    features = pd.DataFrame(index=dates[:n])

    # 二元特征：该时点之前是否已识别到断点
    features["za_break_detected"] = 0
    for bp in breaks:
        if bp < n:
            features.iloc[bp:, features.columns.get_loc("za_break_detected")] = 1

    # 距最近一次断点的天数
    features["days_since_break"] = n  # 默认表示尚无断点
    for i in range(n):
        past_breaks = [bp for bp in breaks if bp <= i]
        if past_breaks:
            features.iloc[i, features.columns.get_loc("days_since_break")] = i - max(past_breaks)

    # 断点前后均值，使用最近一次断点
    features["pre_break_mean"] = np.nan
    features["post_break_mean"] = np.nan
    for bp in sorted(breaks):
        if bp < n and bp > 50:
            pre_mean = series[max(0, bp - 252) : bp].mean()
            post_end = min(bp + 252, n)
            post_mean = series[bp:post_end].mean()
            features.iloc[bp:, features.columns.get_loc("pre_break_mean")] = pre_mean
            features.iloc[bp:, features.columns.get_loc("post_break_mean")] = post_mean

    return features


break_features = compute_break_features(prices, breaks["pelt_breaks"], dates)
display(break_features.dropna().head(10))

# %% [markdown]
# ### CUSUM 监控
#
# 累积和（CUSUM）统计量用于识别过程均值变化。与回溯检验不同，CUSUM 可用于在线
# 监控：它按顺序累积证据，并在统计量超过阈值时触发信号。


# %%
def cusum_statistic(series: np.ndarray, target: float | None = None) -> np.ndarray:
    """计算单侧 CUSUM 统计量。

    CUSUM 累积相对于目标均值的偏差。持续为正表示均值上移，持续为负表示均值下移。
    """
    if target is None:
        target = series.mean()
    return np.cumsum(series - target)


returns = spy_pd["returns"].dropna()
cusum = cusum_statistic(returns.values)

fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.values, linewidth=0.3, alpha=0.5)
ax.set_title("SPY Returns (%)")
ax.set_ylabel("Return (%)")

ax = axes[1]
ax.plot(returns.index, cusum, linewidth=0.8)
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("CUSUM of Returns (Cumulative Deviation from Mean)")
ax.set_ylabel("Cumulative Sum")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### MOSUM 监控
#
# 移动和（MOSUM）统计量使用**固定宽度滑动窗口**，而不是从序列起点持续累积，因此可
# 补充 CUSUM。CUSUM 更适合识别缓慢漂移；MOSUM 更适合识别突然、局部的变化，其信号
# 在断点处达到峰值，并随着窗口越过断点而衰减。
#
# 带宽为 $h$ 时，时点 $t$ 的 MOSUM 是区间 $[t-h,t]$ 内观测相对于全样本均值的
# 标准化偏差：
#
# $$M_t = \frac{1}{\hat{\sigma}\sqrt{h}} \sum_{i=t-h+1}^{t} (x_i - \bar{x})$$
#
# 较大的 $|M_t|$ 表示局部均值明显偏离整体均值。


# %%
def mosum_statistic(
    series: np.ndarray, bandwidth: int = 50, target: float | None = None
) -> np.ndarray:
    """计算 MOSUM（移动和）监控统计量。

    CUSUM 从序列起点持续累积；MOSUM 则使用固定宽度滑动窗口，更适合识别突然且局部的
    变化。

    Parameters
    ----------
    series : array
        输入时间序列。
    bandwidth : int
        窗口宽度 h。h 越大，结果越平滑，对短期断点越不敏感。
    target : float, optional
        参考均值，默认为全样本均值。

    Returns
    -------
    mosum : array
        标准化 MOSUM 统计量，长度与输入序列相同，前段使用 NaN 填充。
    """
    if target is None:
        target = series.mean()
    sigma = series.std()
    n = len(series)
    mosum = np.full(n, np.nan)
    for t in range(bandwidth, n):
        window_sum = np.sum(series[t - bandwidth + 1 : t + 1] - target)
        mosum[t] = window_sum / (sigma * np.sqrt(bandwidth))
    return mosum


# %%
# 在同一收益率序列上比较 CUSUM 与 MOSUM
mosum_50 = mosum_statistic(returns.values, bandwidth=50)
mosum_20 = mosum_statistic(returns.values, bandwidth=20)

fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.values, linewidth=0.3, alpha=0.5)
ax.set_title("SPY Returns (%)")
ax.set_ylabel("Return (%)")

ax = axes[1]
ax.plot(returns.index, cusum, linewidth=0.8, label="CUSUM")
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("CUSUM — Accumulates Drift from Start")
ax.set_ylabel("Cumulative Sum")
ax.legend(loc="upper left")

ax = axes[2]
ax.plot(returns.index, mosum_50, linewidth=0.8, label="MOSUM (h=50)")
ax.plot(returns.index, mosum_20, linewidth=0.8, alpha=0.6, label="MOSUM (h=20)")
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("MOSUM — Detects Localized Shifts")
ax.set_ylabel("Standardized MOSUM")
ax.legend(loc="upper left")

plt.tight_layout()
plt.show()

# %% [markdown]
# **CUSUM 与 MOSUM**：CUSUM 属于累积统计量，一旦识别到变化，统计量可能长期维持在
# 较高水平。MOSUM 则具有局部性，在断点处达到峰值，并随窗口越过断点而衰减，因此更
# 便于准确确定断点日期。带宽 $h$ 控制灵敏度：较小的 $h$ 能识别更短的变化，但噪声
# 更大；较大的 $h$ 更平滑，却可能遗漏短暂的状态切换。两者提供互补证据：CUSUM 用于
# 持续漂移，MOSUM 用于突发变化。

# %% [markdown]
# # 第二部分：将断点检测表述为二分类问题（ADIA Lab）
#
# ADIA Lab 结构突变竞赛将断点检测重新表述为监督分类问题：给定在候选边界 $\tau$
# 处切分的时间序列，预测该位置是否发生结构突变。
#
# Alphabot 方案构造了 58 项统计特征，用于比较边界前后的窗口。它组合多种检验，分别
# 探测分布变化的不同方面，再将结果交给下游分类器。
#
# 下文实现其中的核心特征族。这些特征不只适用于竞赛，也为金融数据中的市场状态变化
# 检测提供了一套结构化工具。

# %% [markdown]
# ### 生成合成数据
#
# 构造断点结构已知的训练样本，用于演示。


# %%
def generate_break_series(
    n: int = 500, break_type: str = "mean_shift", magnitude: float = 1.0, seed: int | None = None
) -> tuple[np.ndarray, bool, int]:
    """生成在中点存在或不存在结构断点的时间序列。

    返回 (series, has_break, break_idx)。
    """
    rng = np.random.RandomState(seed)
    mid = n // 2

    if break_type == "none":
        series = rng.randn(n)
        return series, False, mid

    elif break_type == "mean_shift":
        pre = rng.randn(mid)
        post = rng.randn(n - mid) + magnitude
        return np.concatenate([pre, post]), True, mid

    elif break_type == "var_shift":
        pre = rng.randn(mid)
        post = rng.randn(n - mid) * (1 + magnitude)
        return np.concatenate([pre, post]), True, mid

    elif break_type == "trend_shift":
        t = np.arange(n, dtype=float)
        pre_trend = 0.001 * t[:mid]
        post_trend = 0.001 * t[:mid][-1] + magnitude * 0.01 * (t[mid:] - t[mid])
        noise = rng.randn(n) * 0.5
        return np.concatenate([pre_trend, post_trend]) + noise, True, mid

    elif break_type == "autocorr_shift":
        pre = np.zeros(mid)
        for i in range(1, mid):
            pre[i] = 0.2 * pre[i - 1] + rng.randn()
        post = np.zeros(n - mid)
        for i in range(1, n - mid):
            post[i] = (0.2 + magnitude * 0.5) * post[i - 1] + rng.randn()
        return np.concatenate([pre, post]), True, mid

    msg = f"Unknown break_type: {break_type}"
    raise ValueError(msg)


# 生成样本
rng = np.random.RandomState(42)
n_samples = 200
series_list = []
labels = []

for i in range(n_samples):
    if i < n_samples // 2:
        # 无断点
        s, has_break, mid = generate_break_series(500, "none", seed=i)
    else:
        # 随机断点类型
        break_types = ["mean_shift", "var_shift", "trend_shift", "autocorr_shift"]
        bt = break_types[(i - n_samples // 2) % len(break_types)]
        mag = rng.uniform(0.3, 2.0)
        s, has_break, mid = generate_break_series(500, bt, magnitude=mag, seed=i)
    series_list.append(s)
    labels.append(int(has_break))

labels = np.array(labels)
print(
    f"Generated {n_samples} series: {(labels == 0).sum()} no-break, {(labels == 1).sum()} with break"
)

# %%
# 样本可视化
fig, axes = plt.subplots(2, 4, figsize=(16, 6))

types = ["none", "mean_shift", "var_shift", "trend_shift"]
for i, bt in enumerate(types):
    s, _, mid = generate_break_series(500, bt, magnitude=1.0, seed=99)
    ax = axes[0, i]
    ax.plot(s, linewidth=0.5)
    ax.axvline(mid, color="red", linestyle="--", alpha=0.7)
    ax.set_title(bt.replace("_", " ").title())

    # 展示断点前后分布
    ax = axes[1, i]
    ax.hist(s[:mid], bins=30, alpha=0.5, density=True, label="Pre")
    ax.hist(s[mid:], bins=30, alpha=0.5, density=True, label="Post")
    ax.legend(fontsize=8)
    ax.set_title("Pre vs Post Distribution")

plt.suptitle("Structural Break Types", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 特征族一：位置变化
#
# 比较候选边界前后窗口的均值与中位数。核心方法是对绝对值进行 Welch t 检验，对尺度
# 差异更稳健。


# %%
def location_shift_features(series: np.ndarray, boundary: int) -> dict:
    """比较候选边界前后窗口，计算位置变化特征。

    参考 Alphabot 特征 f01-f02：在多个窗口长度上对绝对值进行 Welch t 检验，
    再使用 Fisher 聚合。
    """
    features = {}
    pre = series[:boundary]
    post = series[boundary:]

    # 对原始值进行 Welch t 检验
    t_stat, p_val = stats.ttest_ind(pre, post, equal_var=False)
    features["welch_t_pval"] = p_val
    features["welch_t_stat"] = abs(t_stat)

    # 对绝对值进行 Welch t 检验，同时反映尺度与位置变化
    for window in [50, 100, 250]:
        w = min(window, len(pre), len(post))
        if w < 10:
            features[f"local_t_abs_{window}"] = 0.5
            continue
        pre_w = np.abs(pre[-w:])
        post_w = np.abs(post[:w])
        _, p = stats.ttest_ind(pre_w, post_w, equal_var=False)
        features[f"local_t_abs_{window}"] = p

    # 跨窗口长度进行 Fisher 聚合，即 Alphabot f02
    p_values = [features.get(f"local_t_abs_{w}", 0.5) for w in [50, 100]]
    p_values = [max(p, 1e-300) for p in p_values]  # 避免 log(0)
    fisher_stat = -2 * sum(np.log(p) for p in p_values)
    features["fisher_location"] = 1 - stats.chi2.cdf(fisher_stat, df=2 * len(p_values))

    # 标准化均值差
    pooled_std = np.sqrt((pre.var() + post.var()) / 2)
    if pooled_std > 0:
        features["mean_diff_std"] = abs(pre.mean() - post.mean()) / pooled_std
    else:
        features["mean_diff_std"] = 0.0

    return features


# %% [markdown]
# ### 特征族二：尺度变化
#
# 使用 F 检验、Levene 检验和 Fligner-Killeen 检验识别方差或离散程度变化。


# %%
def scale_shift_features(series: np.ndarray, boundary: int) -> dict:
    """计算尺度变化特征：方差比、Levene 与 Fligner-Killeen。"""
    features = {}
    pre = series[:boundary]
    post = series[boundary:]

    # F 检验方差比
    var_ratio = post.var(ddof=1) / max(pre.var(ddof=1), 1e-10)
    features["var_ratio"] = var_ratio
    features["log_var_ratio"] = abs(np.log(max(var_ratio, 1e-10)))

    # F 检验 p 值，即 Alphabot f09
    f_stat = max(var_ratio, 1.0 / max(var_ratio, 1e-10))
    df1 = len(post) - 1
    df2 = len(pre) - 1
    f_pval = 2 * (1 - stats.f.cdf(f_stat, df1, df2))
    features["f_test_pval"] = f_pval
    features["neg_log10_f_pval"] = -np.log10(max(f_pval, 1e-300))

    # Fligner-Killeen 检验，对非正态性较稳健，即 Alphabot f05
    _, fk_pval = stats.fligner(pre, post)
    features["fligner_pval"] = fk_pval

    # Levene 检验
    _, levene_pval = stats.levene(pre, post)
    features["levene_pval"] = levene_pval

    return features


# %% [markdown]
# ### 特征族三：分布变化
#
# 使用 KS 检验、JSD、Hellinger 距离与 Wasserstein 距离识别完整分布变化。这些指标能够
# 捕捉均值和方差之外的变化。


# %%
def distribution_shift_features(series: np.ndarray, boundary: int, n_bins: int = 50) -> dict:
    """计算分布变化特征：KS、JSD、Hellinger 与 Wasserstein。"""
    features = {}
    pre = series[:boundary]
    post = series[boundary:]

    # Kolmogorov-Smirnov 检验
    ks_stat, ks_pval = stats.ks_2samp(pre, post)
    features["ks_stat"] = ks_stat
    features["ks_pval"] = ks_pval

    # Jensen-Shannon 散度，即 Alphabot f08
    # 基于直方图计算
    all_data = np.concatenate([pre, post])
    bins = np.linspace(all_data.min() - 0.1, all_data.max() + 0.1, n_bins + 1)
    pre_hist, _ = np.histogram(pre, bins=bins, density=True)
    post_hist, _ = np.histogram(post, bins=bins, density=True)
    # 加入较小的 epsilon，避免零值
    pre_hist = pre_hist + 1e-10
    post_hist = post_hist + 1e-10
    pre_hist = pre_hist / pre_hist.sum()
    post_hist = post_hist / post_hist.sum()
    features["jsd"] = jensenshannon(pre_hist, post_hist) ** 2  # JSD 平方

    # Hellinger 距离，即 Alphabot f11
    hellinger = np.sqrt(1 - np.sum(np.sqrt(pre_hist * post_hist)))
    features["hellinger"] = hellinger

    # Wasserstein 距离，即 Earth Mover's Distance
    features["wasserstein"] = stats.wasserstein_distance(pre, post)

    return features


# %% [markdown]
# ### 特征族四：依赖结构变化
#
# 识别自相关结构变化。结构突变经常改变时间依赖模式，例如波动率聚集的出现或消失。


# %%
def dependence_shift_features(series: np.ndarray, boundary: int) -> dict:
    """计算依赖结构变化特征：自相关变化与 BDS 代理指标。"""
    features = {}
    pre = series[:boundary]
    post = series[boundary:]

    # 一阶滞后自相关之差
    if len(pre) > 2 and len(post) > 2:
        ac_pre = np.corrcoef(pre[:-1], pre[1:])[0, 1]
        ac_post = np.corrcoef(post[:-1], post[1:])[0, 1]
        features["autocorr_diff"] = abs(ac_post - ac_pre)
        features["autocorr_pre"] = ac_pre
        features["autocorr_post"] = ac_post
    else:
        features["autocorr_diff"] = 0.0
        features["autocorr_pre"] = 0.0
        features["autocorr_post"] = 0.0

    # 平方值的方差，作为波动率聚集变化的代理
    sq_pre = pre**2
    sq_post = post**2
    if len(sq_pre) > 2 and len(sq_post) > 2:
        ac_sq_pre = np.corrcoef(sq_pre[:-1], sq_pre[1:])[0, 1]
        ac_sq_post = np.corrcoef(sq_post[:-1], sq_post[1:])[0, 1]
        features["sq_autocorr_diff"] = abs(ac_sq_post - ac_sq_pre)
    else:
        features["sq_autocorr_diff"] = 0.0

    return features


# %% [markdown]
# ### 特征族五：变化点对齐
#
# 使用数据驱动的变化点检测方法 CUSUM，并衡量估计断点与候选边界的对齐程度。


# %%
def alignment_features(series: np.ndarray, boundary: int) -> dict:
    """计算变化点对齐特征，即 Alphabot f03。"""
    features = {}
    n = len(series)

    # 基于 CUSUM 的变化点
    cusum = np.cumsum(series - series.mean())
    cusum_cp = np.argmax(np.abs(cusum))
    features["cusum_dist_to_boundary"] = abs(cusum_cp - boundary) / n
    features["cusum_max"] = abs(cusum[cusum_cp]) / (series.std() * np.sqrt(n))

    # 使用 ruptures PELT 识别变化点。PELT/优化在较短、接近常数的序列上偶尔会失败；
    # 此时退回“未识别到断点”，将距离设为 1
    try:
        algo = rpt.Pelt(model="l2", min_size=20).fit(series)
        bkps = algo.predict(pen=np.log(n) * series.var())
        bkps = [b for b in bkps if b < n]
        if bkps:
            closest = min(bkps, key=lambda b: abs(b - boundary))
            features["ruptures_dist_to_boundary"] = abs(closest - boundary) / n
        else:
            features["ruptures_dist_to_boundary"] = 1.0
    except (ValueError, RuntimeError):
        features["ruptures_dist_to_boundary"] = 1.0

    return features


# %% [markdown]
# ### 合并全部特征
#
# 合并所有特征族，构造完整特征矩阵并演示分类。


# %%
def compute_all_break_features(series: np.ndarray, boundary: int) -> dict:
    """计算单条序列的全部结构突变特征。"""
    features = {}
    features.update(location_shift_features(series, boundary))
    features.update(scale_shift_features(series, boundary))
    features.update(distribution_shift_features(series, boundary))
    features.update(dependence_shift_features(series, boundary))
    features.update(alignment_features(series, boundary))
    return features


# 构造特征矩阵
feature_rows = []
for i, series in enumerate(series_list):
    mid = len(series) // 2
    feat = compute_all_break_features(series, mid)
    feature_rows.append(feat)

X = pd.DataFrame(feature_rows)
y = labels

print(f"Feature matrix: {X.shape}")
print(f"Features: {list(X.columns)}")
X.head()

# %% [markdown]
# ### 使用 Gradient Boosting 分类
#
# 参考 ADIA Lab 获奖方案，使用 LightGBM 组合统计特征。第二名方案通过 z-score、cumsum、
# 排名、移动均值/标准差等时间序列变换生成 2,408 项特征，再基于 SHAP 选取排名最高的
# 200-500 项。

# %%
# 处理 NaN 与无穷值
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# 交叉验证 AUC
clf = LGBMClassifier(n_estimators=100, max_depth=3, random_state=42, verbose=-1)
cv_scores = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")

print("=== Structural Break Classification ===")
print(f"5-Fold CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 在全数据上拟合，以计算特征重要性
clf.fit(X, y)
importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)

print("\nTop 10 Features by Importance:")
for feat, imp in importances.head(10).items():
    print(f"  {feat:<30} {imp:.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 特征重要性
ax = axes[0]
importances.head(15).plot.barh(ax=ax)
ax.set_title("Feature Importance (GBM)")
ax.set_xlabel("Importance")

# 使用交叉验证预测绘制 ROC 曲线
y_prob = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(y, y_prob)
ax = axes[1]
ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc_score(y, y_prob):.3f}")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.5)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Break Detection")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 特征族贡献分析
#
# 哪一类特征对断点检测的贡献最高？

# %%
family_map = {
    "location": [
        "welch_t_pval",
        "welch_t_stat",
        "local_t_abs_50",
        "local_t_abs_100",
        "local_t_abs_250",
        "fisher_location",
        "mean_diff_std",
    ],
    "scale": [
        "var_ratio",
        "log_var_ratio",
        "f_test_pval",
        "neg_log10_f_pval",
        "fligner_pval",
        "levene_pval",
    ],
    "distribution": ["ks_stat", "ks_pval", "jsd", "hellinger", "wasserstein"],
    "dependence": ["autocorr_diff", "autocorr_pre", "autocorr_post", "sq_autocorr_diff"],
    "alignment": ["cusum_dist_to_boundary", "cusum_max", "ruptures_dist_to_boundary"],
}

family_importance = {}
for family, feats in family_map.items():
    existing = [f for f in feats if f in importances.index]
    family_importance[family] = importances[existing].sum()

family_series = pd.Series(family_importance).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
family_series.plot.barh(ax=ax, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
ax.set_title("Feature Family Contribution to Break Detection")
ax.set_xlabel("Total Importance")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 应用于金融数据
#
# 将断点分类特征应用于已知危机期附近的 SPY 收益率，检验这些统计特征能否识别真实的
# 结构突变。


# %%
def analyze_period(
    returns: pd.Series, center_date: str, window: int = 250, label: str = ""
) -> dict[str, Any] | None:
    """计算指定日期前后的断点特征。"""
    center = pd.Timestamp(center_date)
    mask = (returns.index >= center - pd.Timedelta(days=window * 2)) & (
        returns.index <= center + pd.Timedelta(days=window * 2)
    )
    period_returns = returns[mask].dropna().values

    if len(period_returns) < 100:
        return None

    mid = len(period_returns) // 2
    features = compute_all_break_features(period_returns, mid)
    features["period"] = label
    features["center_date"] = center_date
    features["n_obs"] = len(period_returns)
    return features


spy_returns = spy_pd["returns"].dropna()

periods = [
    ("2008-09-15", "2008 Financial Crisis"),
    ("2020-03-11", "COVID-19 Crash"),
    ("2011-08-05", "US Debt Downgrade"),
    ("2015-06-15", "Mid-2015 (Quiet)"),
    ("2017-06-15", "Mid-2017 (Quiet)"),
    ("2019-06-15", "Mid-2019 (Quiet)"),
]

period_results = []
for date, label in periods:
    result = analyze_period(spy_returns, date, label=label)
    if result is not None:
        period_results.append(result)

period_df = pd.DataFrame(period_results)

# 关键指标比较
key_cols = [
    "period",
    "ks_stat",
    "jsd",
    "wasserstein",
    "mean_diff_std",
    "var_ratio",
    "fisher_location",
]
display(period_df[key_cols])

# %%
# 预测各时期的断点概率
period_X = period_df[[c for c in X.columns if c in period_df.columns]]
period_X = period_X.replace([np.inf, -np.inf], np.nan).fillna(0)
period_df["break_probability"] = clf.predict_proba(period_X)[:, 1]

display(
    period_df[["period", "break_probability"]].sort_values("break_probability", ascending=False)
)

fig, ax = plt.subplots(figsize=(10, 5))
colors = [
    "red" if "Crisis" in p or "COVID" in p or "Downgrade" in p else "blue"
    for p in period_df["period"]
]
ax.barh(period_df["period"], period_df["break_probability"], color=colors, alpha=0.7)
ax.axvline(0.5, color="black", linestyle="--", linewidth=0.5)
ax.set_xlabel("Break Probability")
ax.set_title("Structural Break Detection — SPY Around Key Dates")
plt.tight_layout()
plt.show()

# %% [markdown]
# **结论**：分类器对所有危机期，以及三个“平静期”中的两个时期（2015 年中与 2019 年中）
# 都给出接近 1 的断点概率。只有 2017 年中这一没有嵌入波动率变化的窗口获得较低概率。
# 这并不说明特征无效；从上表各时期的 `wasserstein` 与 `var_ratio` 可以看到，它们确实
# 正确排序了分布变化幅度。真正的问题在于：分类器是在 500 步合成窗口、均值/方差变化
# 幅度为 1 的样本上训练的，不能直接作为 1,000 日 SPY 窗口上的校准检测器。几乎任何
# 真实市场窗口都包含超过训练阈值的变化。

# %% [markdown]
# **限制**：生产环境应使用带市场状态变化标签的历史断点训练，例如 NBER 衰退日期、
# 央行政策转折点，或长样本中的 Bai-Perron 断点日期。另一种做法是把特征值直接作为
# 下游模型的连续输入，而不依赖分类概率的校准结果。

# %% [markdown]
# ## ml4t-engineer：用 Polars 表达式实现断点检测
#
# 上述手工特征工程使用 NumPy 计算统计检验。`ml4t-engineer` 参考 ADIA Lab 竞赛方法，
# 将变异系数、KL 散度、Wasserstein 距离和漂移等滚动断点特征实现为 Polars 表达式。

# %%
# 加载 SPY，演示 ml4t-engineer
spy_break = (
    etfs.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "close"])
    .sort("timestamp")
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
)

spy_break = spy_break.with_columns(
    cv=coefficient_of_variation("returns", window=50),
    kl_div=rolling_kl_divergence("returns", window=100),
    w_dist=rolling_wasserstein("returns", window=100),
    drift=rolling_drift("returns", window=100),
)

print("=== ml4t-engineer: Break Detection Features ===")
for col in ["cv", "kl_div", "w_dist", "drift"]:
    vals = spy_break[col].drop_nulls()
    print(f"  {col:<10}: mean={vals.mean():.4f}, std={vals.std():.4f}")

# %% [markdown]
# 这些特征可以与上述 CUSUM/MOSUM 统计量组合，作为第 5 节分类器的输入；也可以直接
# 作为下游机器学习流水线中的市场状态变化指标。

# %% [markdown]
# ## 要点
#
# 1. **经典检验**（Zivot-Andrews、Bai-Perron）可以识别水平或趋势断点，但受限于特定
#    原假设
# 2. **CUSUM/MOSUM** 支持在线监控，可用于实时识别市场状态变化
# 3. **基于机器学习的分类**（ADIA Lab 方法）将多项统计特征组合到一个分类器中；本节
#    合成基准上的五折 CV AUC 为 0.998，反映的是可控且断点已知的数据结构，并不代表
#    真实数据表现
# 4. **五类特征族**分别刻画位置、尺度、分布形态、依赖结构与断点对齐等分布变化
# 5. **Fisher 聚合**合并不同窗口长度的 p 值，形成更稳健的多尺度证据
# 6. **第二名方案**使用时间序列变换生成 2,408 项特征，再结合 LightGBM，说明大规模
#    特征构造配合特征选择，可以达到与领域专用特征相近的表现
#
# **前序内容**：`01_visual_diagnostics` 介绍平稳性检验基础。
# **下一步**：`03_fractional_differencing` 介绍保留记忆性的平稳化变换。
