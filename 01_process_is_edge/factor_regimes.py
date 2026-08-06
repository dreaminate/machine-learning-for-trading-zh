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
# # 基于因子的市场状态识别
#
# **第 1 章 · §1.4 市场状态：变化才是常态**
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 使用 AQR Century of Factor Premia 数据集的因子收益率，通过高斯混合模型（GMM）
# 进行无监督市场状态识别。
#
# ## 学习目标
#
# - 对因子收益率时间序列应用 GMM 聚类。
# - 使用 BIC、AIC 与轮廓系数评估聚类数量。
# - 绘制市场状态时间轴，并标注重要历史事件。
# - 比较不同市场状态下的因子表现。
#
# ## 对应章节
#
# 第 1 章 §1.4“市场状态：变化才是常态”。本 notebook 先从风格因子识别市场状态，
# `macro_regimes.py` 随后改用宏观变量进行分析。
#
# ## 前置知识与数据
#
# - 熟悉月度收益率序列以及 `StandardScaler` 一类的标准化预处理。
# - 了解混合模型与信息准则的基本概念。
# - `data/aqr_factors/` 中已存在 AQR Century of Factor Premia 的 Parquet 数据；若缺失，
#   执行 `uv run python data/factors/aqr_download.py` 下载。
#
# ## 背景
#
# [Two Sigma 2021 年的研究](https://www.twosigma.com/articles/a-machine-learning-approach-to-regime-modeling/)
# 使用 GMM 对 18 因子的“Factor Lens”进行建模，并识别出四种市场状态。本例改用 AQR
# 自 1927 年起的长历史数据，覆盖多个资产类别中的 Value、Momentum、Carry 和 Defensive
# 因子。市场状态数量没有唯一的客观答案，因此这里遍历 2 至 6 个聚类，观察划分粒度如何
# 改变状态图谱。
#
# ### 分析边界：只作描述，不作预测
#
# 本 notebook 使用**完整的因子收益率历史**拟合 GMM 与 `StandardScaler`，随后再把状态标签
# 回填到同一段历史。因此，结果只是对因子空间划分的*事后描述*，适合解释市场阶段，并观察
# 宏观事件落在哪些状态中。它**不是**可直接用于预测的状态分类器。若把这些标签直接作为交易
# 策略特征，就会产生前视偏差，因为聚类边界在估计时已经使用了未来数据。第 6 章起将介绍
# 避免前视的标签构造方法，包括 walk-forward 拟合、point-in-time 信息集和带 embargo 的
# 交叉验证；第 16 至 20 章的案例研究会进一步说明如何构造并评估可用于预测的状态特征。

# %% [markdown]
# ## 导入依赖

# %%
"""基于因子的市场状态识别：对 AQR 因子收益率使用 GMM 进行无监督状态划分。"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from ml4t.data.providers import AQRFactorProvider
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；测试时由 Papermill 覆盖
SEED = 42

# %% [markdown]
# ## 参数配置

# %%
OUTPUT_DIR = get_output_dir(1, "factor_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)


# %% [markdown]
# ## 辅助函数
#
# 定义 GMM 拟合诊断结果的数据容器，以及遍历多个聚类数量并报告 BIC、AIC
# 与轮廓系数的网格搜索函数。


# %%
@dataclass(frozen=True)
class GmmFitResult:
    """高斯混合模型的拟合结果。"""

    model: GaussianMixture
    labels: np.ndarray
    probabilities: np.ndarray
    bic: float
    aic: float
    silhouette: float


# %% [markdown]
# ### 搜索合适的聚类数量
# 对多个聚类数量拟合 GMM，并使用 BIC、AIC 与轮廓系数进行评估。


# %%
def fit_gmm_grid(
    x: np.ndarray,
    n_components_list: Iterable[int],
    random_state: int = SEED,
) -> dict[int, GmmFitResult]:
    """
    对一组聚类数量拟合 GaussianMixture，并返回诊断指标。

    对混合模型而言，BIC 和 AIC 比轮廓系数更合适；轮廓系数仍可用于粗略检查
    各聚类之间的分离程度。
    """
    results: dict[int, GmmFitResult] = {}
    for n in n_components_list:
        model = GaussianMixture(
            n_components=n,
            covariance_type="full",
            random_state=random_state,
            n_init=10,
            reg_covar=1e-6,
        )
        model.fit(x)
        labels = model.predict(x)
        probs = model.predict_proba(x)
        bic = float(model.bic(x))
        aic = float(model.aic(x))
        sil = float(silhouette_score(x, labels)) if n >= 2 else float("nan")
        results[n] = GmmFitResult(
            model=model,
            labels=labels,
            probabilities=probs,
            bic=bic,
            aic=aic,
            silhouette=sil,
        )
    return results


# %% [markdown]
# ## 读取因子数据

# %%
aqr_raw_pl = AQRFactorProvider().fetch("century_premia")

print(f"AQR Century of Factor Premia: {aqr_raw_pl.height} months, {aqr_raw_pl.width - 1} factors")
date_range = aqr_raw_pl.select(
    pl.col("timestamp").min().alias("min"), pl.col("timestamp").max().alias("max")
)
print(f"Date range: {date_range['min'][0]} to {date_range['max'][0]}")

# %% [markdown]
# ## 数据说明
#
# AQR “Century of Factor Premia”数据集收录了多个资产类别中不同因子策略的月度收益率。
# 本例使用的主要字段如下：
#
# | 因子 | 含义 |
# |--------|-------------|
# | **Equity indices Market** | 全球发达市场股票收益率（市值加权） |
# | **All asset classes Value** | 跨资产 Value 因子（做多低估资产、做空高估资产） |
# | **All asset classes Momentum** | 跨资产 Momentum 因子（做多历史收益率最高分位、做空最低分位） |
# | **All asset classes Carry** | 跨资产 Carry 因子（做多高收益资产、做空低收益资产） |
# | **All asset classes Defensive** | 跨资产低风险异象 |
#
# `Equity indices Market` 可理解为投资全球股票指数获得的收益，本质上是持有发达市场
# 股票组合的总体回报。

# %% [markdown]
# ## 选择因子

# %%
factor_cols = [
    "All asset classes Value",
    "All asset classes Momentum",
    "All asset classes Carry",
    "All asset classes Defensive",
    "US Stock Selection Value",
    "US Stock Selection Momentum",
    "Equity indices Market",
    "Fixed income Market",
    "Commodities Market",
]

available_cols = [c for c in factor_cols if c in aqr_raw_pl.columns]
print(f"Selected {len(available_cols)} factors for regime detection:")
for col in available_cols:
    na_count = aqr_raw_pl.select(pl.col(col).is_null().sum()).item()
    na_pct = na_count / aqr_raw_pl.height * 100
    print(f"  {col}: {na_pct:.1f}% missing")

# %% [markdown]
# ## 准备聚类数据

# %%
factors_pl = (
    aqr_raw_pl.select(["timestamp"] + available_cols)
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)

factors_df = factors_pl.select(available_cols).to_pandas()
factors_df.index = factors_pl["timestamp"].to_pandas()

scaler = StandardScaler()
factors_scaled = scaler.fit_transform(factors_df)

print(
    f"Factor data: {len(factors_df)} months ({factors_df.index.min().year} to {factors_df.index.max().year})"
)

# %% [markdown]
# ## 使用 GMM 识别市场状态

# %%
n_regimes_list = [2, 3, 4, 5, 6]

# 遍历聚类数量并拟合 GMM
gmm_grid = fit_gmm_grid(factors_scaled, n_regimes_list)

# 同时拟合 K-Means，作为对照
kmeans_results = {}
for n in n_regimes_list:
    kmeans = KMeans(n_clusters=n, random_state=SEED, n_init=10)
    labels = kmeans.fit_predict(factors_scaled)
    kmeans_results[n] = (kmeans, labels)

# 用 DataFrame 汇总模型选择指标：BIC/AIC 越低越好，轮廓系数越高越好。
selection_df = pd.DataFrame(
    {
        "n": n_regimes_list,
        "BIC": [gmm_grid[n].bic for n in n_regimes_list],
        "AIC": [gmm_grid[n].aic for n in n_regimes_list],
        "Silhouette (GMM)": [gmm_grid[n].silhouette for n in n_regimes_list],
        "Silhouette (K-Means)": [
            silhouette_score(factors_scaled, kmeans_results[n][1]) for n in n_regimes_list
        ],
    }
).set_index("n")
selection_df.style.format(
    {
        "BIC": "{:.1f}",
        "AIC": "{:.1f}",
        "Silhouette (GMM)": "{:.3f}",
        "Silhouette (K-Means)": "{:.3f}",
    }
)

# %% [markdown]
# **结果解读**：K=2 时 BIC 最低（26,170），轮廓系数最高（0.27）；AIC 则持续下降，
# 到 K=6 时为 24,930。BIC 对模型复杂度的惩罚强于 AIC，因此当目标是可解释性而非单纯
# 最大化似然时，通常优先参考 BIC。后续采用 K=2，将样本划分为 Risk-On 与 Risk-Off；
# 对 1927—2024 年的面板数据，BIC 和轮廓系数均支持这一选择。
#
# 当 K≥4 时，轮廓系数转为负值（K=4 时为 −0.02，K=5 和 K=6 时接近 0），说明增加
# 聚类数量后，各状态重叠较多，分离度较差。

# %% [markdown]
# ## 模型选择可视化
#
# 下图比较不同聚类数量对应的 BIC、AIC 与轮廓系数。纵轴经过缩放，以便观察模型之间的差异。

# %%
metrics = {
    "BIC": [gmm_grid[n].bic for n in n_regimes_list],
    "AIC": [gmm_grid[n].aic for n in n_regimes_list],
    "Silhouette": [gmm_grid[n].silhouette for n in n_regimes_list],
}

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# BIC 越低越好；缩放纵轴以突出差异
ax = axes[0]
bars = ax.bar(n_regimes_list, metrics["BIC"], color="steelblue", edgecolor="black")
best_idx = np.argmin(metrics["BIC"])
bars[best_idx].set_color("#D4A84B")
ax.set_xlabel("Number of Clusters", fontsize=11)
ax.set_ylabel("BIC (lower is better)", fontsize=11)
ax.set_title("Bayesian Information Criterion", fontsize=12)
ax.set_xticks(n_regimes_list)
# 缩放纵轴，使差异更清晰
bic_min, bic_max = min(metrics["BIC"]), max(metrics["BIC"])
bic_range = bic_max - bic_min
ax.set_ylim(bic_min - 0.1 * bic_range, bic_max + 0.1 * bic_range)

# AIC 越低越好；缩放纵轴以突出差异
ax = axes[1]
bars = ax.bar(n_regimes_list, metrics["AIC"], color="steelblue", edgecolor="black")
best_idx = np.argmin(metrics["AIC"])
bars[best_idx].set_color("#D4A84B")
ax.set_xlabel("Number of Clusters", fontsize=11)
ax.set_ylabel("AIC (lower is better)", fontsize=11)
ax.set_title("Akaike Information Criterion", fontsize=12)
ax.set_xticks(n_regimes_list)
# 缩放纵轴，使差异更清晰
aic_min, aic_max = min(metrics["AIC"]), max(metrics["AIC"])
aic_range = aic_max - aic_min
ax.set_ylim(aic_min - 0.1 * aic_range, aic_max + 0.1 * aic_range)

# 轮廓系数越高越好
ax = axes[2]
bars = ax.bar(n_regimes_list, metrics["Silhouette"], color="steelblue", edgecolor="black")
best_idx = np.argmax(metrics["Silhouette"])
bars[best_idx].set_color("#D4A84B")
ax.set_xlabel("Number of Clusters", fontsize=11)
ax.set_ylabel("Silhouette (higher is better)", fontsize=11)
ax.set_title("Silhouette Score", fontsize=12)
ax.set_xticks(n_regimes_list)

fig.suptitle(
    "GMM Model Selection: BIC and Silhouette Agree on K=2; AIC Prefers K=6",
    fontsize=14,
    y=1.02,
)
plt.show()


# %% [markdown]
# ## 市场状态时间轴
# %%
def plot_regime_timeline(
    labels: np.ndarray,
    dates: pd.Index,
    n_regimes: int,
    title: str,
    ax: Axes | None = None,
) -> Axes:
    """将市场状态绘制为时间轴热力图，每种状态占一行。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(16, 0.8 * n_regimes + 1))

    years = [pd.Timestamp(ts).year for ts in dates]

    # 构造形状为 n_regimes × n_months 的二元矩阵
    regime_matrix = np.zeros((n_regimes, len(labels)))
    for i, label in enumerate(labels):
        regime_matrix[label, i] = 1

    # 将每种状态绘制为一条泳道。origin='lower' 使第 k 行数据锚定在 y=k，
    # 与下方的“Regime k+1”纵轴标签一致。
    ax.imshow(
        regime_matrix,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1,
        extent=(0, len(labels), -0.5, n_regimes - 0.5),
        interpolation="nearest",
        origin="lower",
    )

    # 纵轴：市场状态标签
    ax.set_yticks(range(n_regimes))
    ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_regimes)], fontsize=10)

    # 横轴：每十年一个刻度
    year_ticks = []
    year_labels_list = []
    for j, year in enumerate(years):
        if j == 0 or years[j - 1] != year:
            if year % 10 == 0:
                year_ticks.append(j)
                year_labels_list.append(str(year))

    ax.set_xticks(year_ticks)
    ax.set_xticklabels(year_labels_list, fontsize=9)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_title(title, fontsize=12)

    # 在不同状态之间添加水平分隔线
    for i in range(1, n_regimes):
        ax.axhline(y=i - 0.5, color="white", linewidth=2)

    return ax


# %%
# 为每一种聚类数量绘制泳道图
start_year = factors_df.index.min().year
end_year = factors_df.index.max().year

for n in n_regimes_list:
    fig, ax = plt.subplots(figsize=(16, 0.8 * n + 1.5))
    labels = gmm_grid[n].labels

    plot_regime_timeline(
        labels=labels,
        dates=factors_df.index,
        n_regimes=n,
        title=f"GMM Factor Regimes (n={n}) - {start_year} to {end_year}",
        ax=ax,
    )

    # 标注模型诊断指标
    bic = gmm_grid[n].bic
    aic = gmm_grid[n].aic
    sil = gmm_grid[n].silhouette
    ax.text(
        0.02,
        0.98,
        f"BIC: {bic:.0f}  |  AIC: {aic:.0f}  |  Silhouette: {sil:.3f}",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.show()

# %% [markdown]
# ## 两状态视角：Risk-On 与 Risk-Off
#
# 两状态模型把多数因子整体表现较强和整体表现较弱的时期分开。上文的 BIC 与轮廓系数
# 均选择了该模型；下文从数据出发刻画这两种状态。

# %%
# 用于图中标注的历史事件
historical_events = {
    1929: ("Great Crash", "top"),
    1937: ("Recession", "bottom"),
    1973: ("Oil Crisis", "top"),
    1987: ("Black Monday", "bottom"),
    2000: ("Dot-com", "top"),
    2008: ("GFC", "bottom"),
    2020: ("COVID", "top"),
}

# 使用 n=2，以获得更清晰、稳定的状态划分
n_regimes_book = 2
labels_2 = gmm_grid[n_regimes_book].labels

# 为便于解释进行事后命名；这些标签不能用于预测
regime_equity_returns = factors_df["Equity indices Market"].groupby(labels_2).mean()
good_regime = regime_equity_returns.idxmax()
bad_regime = 1 - good_regime


# %% [markdown]
# ### Risk-On 与 Risk-Off 状态时间轴
# 使用泳道图展示状态归属，并与股票累计收益率对照。


# %%
def plot_two_regime_view():
    """为两状态模型绘制泳道图和累计收益率图。"""
    # 图中上半部分为状态泳道，下半部分为累计收益率
    fig, axes = plt.subplots(2, 1, figsize=(14, 5.5), height_ratios=[1, 2], sharex=True)

    # 面板 1：市场状态泳道
    ax1 = axes[0]

    # 构造二元矩阵：第 0 行为 Risk-Off，第 1 行为 Risk-On
    regime_matrix = np.zeros((2, len(labels_2)))
    for i, label in enumerate(labels_2):
        if label == good_regime:
            regime_matrix[1, i] = 1  # Risk-On 行
        else:
            regime_matrix[0, i] = 1  # Risk-Off 行

    # 泳道图使用适合灰度显示的配色。origin='lower' 使第 0 行（Risk-Off）位于纵轴底部，
    # 第 1 行（Risk-On）位于顶部，与下方纵轴标签的顺序一致。
    cmap_swim = ListedColormap(["white", "#2d2d2d"])
    ax1.imshow(
        regime_matrix,
        aspect="auto",
        cmap=cmap_swim,
        vmin=0,
        vmax=1,
        extent=[0, len(labels_2), -0.5, 1.5],
        interpolation="nearest",
        origin="lower",
    )

    # 纵轴：市场状态标签
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Risk-Off", "Risk-On"], fontsize=10)
    ax1.axhline(y=0.5, color="gray", linewidth=1.5)

    # 设置横轴
    years = [pd.Timestamp(ts).year for ts in factors_df.index]
    decade_ticks = []
    decade_labels = []
    for j, year in enumerate(years):
        if j == 0 or years[j - 1] != year:
            if year % 10 == 0:
                decade_ticks.append(j)
                decade_labels.append(str(year))

    # 标注历史事件；标签使用黑色而非红色
    for event_year, (event_label, pos) in historical_events.items():
        try:
            idx = next(j for j, y in enumerate(years) if y == event_year)
            ax1.axvline(x=idx, color="black", linestyle="-", alpha=0.6, linewidth=1.5)
            y_pos = 1.7 if pos == "top" else -0.7
            va = "bottom" if pos == "top" else "top"
            ax1.annotate(
                event_label,
                xy=(idx, y_pos),
                xycoords=("data", "data"),
                ha="center",
                va=va,
                fontsize=8,
                color="black",
                fontweight="bold",
            )
        except StopIteration:
            pass

    ax1.set_xlim(0, len(labels_2))
    ax1.set_ylim(-0.5, 1.5)

    # 面板 2：按市场状态着色的股票累计收益率
    ax2 = axes[1]
    equity_returns = factors_df["Equity indices Market"]
    cum_returns = (1 + equity_returns).cumprod()

    # 根据市场状态分段着色
    for i in range(len(cum_returns) - 1):
        color = "#d0d0d0" if labels_2[i] == good_regime else "#2d2d2d"
        ax2.plot(
            [i, i + 1], [cum_returns.iloc[i], cum_returns.iloc[i + 1]], color=color, linewidth=1.2
        )

    ax2.set_yscale("log")
    ax2.set_ylabel("Cumulative Return (log scale)", fontsize=10)
    ax2.set_xlabel("Year", fontsize=10)
    ax2.set_xticks(decade_ticks)
    ax2.set_xticklabels(decade_labels, fontsize=9)
    ax2.grid(True, alpha=0.3)

    # 图中注释
    ax2.annotate(
        f"${cum_returns.iloc[-1]:.0f}",
        xy=(len(cum_returns) - 1, cum_returns.iloc[-1]),
        xytext=(10, 0),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
    )
    ax2.annotate(
        "$1 invested in 1927",
        xy=(0, 1),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
        style="italic",
    )

    fig.suptitle(
        f"Market Regimes: Risk-On vs Risk-Off ({start_year}-{end_year})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    plt.show()


plot_two_regime_view()
# %% [markdown]
# ## 不同市场状态下的波动率
#
# 需要检验的核心问题是：不同状态下的波动率是否存在实质差异？如果 Risk-Off 时期的
# 波动率显著更高，说明状态识别对风险管理具有参考价值。

# %%
# 计算 12 个月滚动年化波动率
equity_returns = factors_df["Equity indices Market"]
rolling_vol = equity_returns.rolling(12).std() * np.sqrt(12)

# 构造市场状态指示序列
regime_indicator = pd.Series(labels_2, index=factors_df.index)

# 按市场状态计算波动率统计量
vol_by_regime = []
for regime, name in [(good_regime, "Risk-On"), (bad_regime, "Risk-Off")]:
    mask = regime_indicator == regime
    vol_in_regime = rolling_vol[mask].dropna()
    vol_by_regime.append(
        {
            "Regime": name,
            "Mean Vol": vol_in_regime.mean(),
            "Median Vol": vol_in_regime.median(),
            "Max Vol": vol_in_regime.max(),
        }
    )

vol_df = pd.DataFrame(vol_by_regime).set_index("Regime")


# %% [markdown]
# ### 市场状态与波动率图
# 将状态区间与滚动波动率放在同一张图中，比较不同风险环境。


# %%
def plot_volatility_by_regime():
    """绘制市场状态区间、滚动波动率及其对比统计量。"""
    # 上半部分显示状态区间，下半部分显示波动率
    fig, axes = plt.subplots(2, 1, figsize=(14, 5), height_ratios=[1, 3], sharex=True)

    # 面板 1：市场状态区间，与累计收益率图保持一致
    ax1 = axes[0]
    regime_matrix = np.zeros((2, len(labels_2)))
    for i, label in enumerate(labels_2):
        if label == good_regime:
            regime_matrix[1, i] = 1  # Risk-On 行
        else:
            regime_matrix[0, i] = 1  # Risk-Off 行

    cmap_regime = ListedColormap(["white", "#2d2d2d"])
    ax1.imshow(
        regime_matrix,
        aspect="auto",
        cmap=cmap_regime,
        vmin=0,
        vmax=1,
        extent=[0, len(labels_2), -0.5, 1.5],
        interpolation="nearest",
        origin="lower",
    )
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Risk-Off", "Risk-On"], fontsize=9)
    ax1.axhline(y=0.5, color="gray", linewidth=1)
    ax1.set_title("Regime Classification", fontsize=10)

    # 面板 2：波动率时间序列
    ax2 = axes[1]

    # 按市场状态为滚动波动率分段着色
    for i in range(len(rolling_vol) - 1):
        if pd.notna(rolling_vol.iloc[i]):
            color = "#d0d0d0" if labels_2[i] == good_regime else "#2d2d2d"
            ax2.plot(
                [i, i + 1],
                [rolling_vol.iloc[i] * 100, rolling_vol.iloc[i + 1] * 100],
                color=color,
                linewidth=1.2,
            )

    # 添加各状态平均波动率的水平线
    ax2.axhline(
        vol_df.loc["Risk-On", "Mean Vol"] * 100,
        color="#4a7c59",
        linestyle="--",
        linewidth=2,
        label=f"Risk-On avg: {vol_df.loc['Risk-On', 'Mean Vol'] * 100:.1f}%",
    )
    ax2.axhline(
        vol_df.loc["Risk-Off", "Mean Vol"] * 100,
        color="#8b4513",
        linestyle="--",
        linewidth=2,
        label=f"Risk-Off avg: {vol_df.loc['Risk-Off', 'Mean Vol'] * 100:.1f}%",
    )

    # 设置横轴
    years = [pd.Timestamp(ts).year for ts in factors_df.index]
    decade_ticks = []
    decade_labels = []
    for j, year in enumerate(years):
        if j == 0 or years[j - 1] != year:
            if year % 10 == 0:
                decade_ticks.append(j)
                decade_labels.append(str(year))

    ax2.set_xticks(decade_ticks)
    ax2.set_xticklabels(decade_labels, fontsize=9)
    ax2.set_xlabel("Year", fontsize=10)
    ax2.set_ylabel("Rolling 12-Month Volatility (%)", fontsize=10)
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"Equity Market Volatility by Regime ({start_year}-{end_year})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    plt.show()

    vol_ratio = vol_df.loc["Risk-Off", "Mean Vol"] / vol_df.loc["Risk-On", "Mean Vol"]
    print(
        f"Risk-Off / Risk-On rolling-volatility ratio: {vol_ratio:.2f}x "
        f"({(vol_ratio - 1) * 100:.0f}% higher volatility in Risk-Off)."
    )
    return (
        (vol_df * 100)
        .round(1)
        .rename(columns={"Mean Vol": "Mean (%)", "Median Vol": "Median (%)", "Max Vol": "Max (%)"})
    )


vol_summary = plot_volatility_by_regime()
vol_summary

# %% [markdown]
# ### 保存图 1.5 的输入数据
#
# 图 1.5 的出版版本由
# `book/01_process_is_edge/figures/scripts/generate_figure_1_5_factor_regimes_volatility.py`
# 渲染。该脚本直接读取下方保存的数组，因此在构建图书时无需重新拟合 GMM。

# %%
ARTIFACT_DIR = OUTPUT_DIR / "figure_1_5"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    ARTIFACT_DIR / "inputs.npz",
    dates=factors_df.index.astype("datetime64[ns]").astype("int64"),
    labels_2=np.asarray(labels_2, dtype=np.int64),
    good_regime=np.int64(good_regime),
    rolling_vol=rolling_vol.to_numpy(dtype=float),
    risk_on_mean_vol=float(vol_df.loc["Risk-On", "Mean Vol"]),
    risk_off_mean_vol=float(vol_df.loc["Risk-Off", "Mean Vol"]),
    start_year=np.int64(start_year),
    end_year=np.int64(end_year),
)

# %% [markdown]
# ## 不同市场状态下的因子表现


# %%
def plot_factor_returns_by_regime():
    """比较 Risk-On 与 Risk-Off 状态下的因子年化收益率。"""
    # 按市场状态计算因子平均收益率
    regime_labels_2 = pd.Series(labels_2, index=factors_df.index, name="regime")
    factor_by_regime = factors_df.copy()
    factor_by_regime["regime"] = regime_labels_2

    # 按市场状态计算年化平均收益率
    regime_means = factor_by_regime.groupby("regime").mean() * 12
    regime_means.index = ["Risk-Off" if i == bad_regime else "Risk-On" for i in regime_means.index]

    # 简化列名，便于阅读
    col_renames = {
        "All asset classes Value": "Value",
        "All asset classes Momentum": "Momentum",
        "All asset classes Carry": "Carry",
        "All asset classes Defensive": "Defensive",
        "US Stock Selection Value": "US Value",
        "US Stock Selection Momentum": "US Mom",
        "Equity indices Market": "Equity",
        "Fixed income Market": "Bonds",
        "Commodities Market": "Cmdty",
    }
    regime_means_display = regime_means.rename(columns=col_renames)

    # 绘制柱状图，比较两种状态
    fig, ax = plt.subplots(figsize=(12, 5))

    x = np.arange(len(regime_means_display.columns))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        regime_means_display.loc["Risk-On"].values * 100,
        width,
        label="Risk-On",
        color="#4a7c59",
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x + width / 2,
        regime_means_display.loc["Risk-Off"].values * 100,
        width,
        label="Risk-Off",
        color="#8b4513",
        edgecolor="black",
        linewidth=0.5,
    )

    # 标注柱体数值
    for bar, val in zip(bars1, regime_means_display.loc["Risk-On"].values, strict=False):
        height = bar.get_height()
        ax.annotate(
            f"{val * 100:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3 if height >= 0 else -10),
            textcoords="offset points",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    for bar, val in zip(bars2, regime_means_display.loc["Risk-Off"].values, strict=False):
        height = bar.get_height()
        ax.annotate(
            f"{val * 100:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3 if height >= 0 else -10),
            textcoords="offset points",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=8,
        )

    ax.set_ylabel("Annualized Return (%)", fontsize=11)
    ax.set_xlabel("Factor", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_means_display.columns, fontsize=10)
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    n_on = (labels_2 == good_regime).sum()
    n_off = (labels_2 == bad_regime).sum()
    ax.set_title(
        f"Factor Returns by Market Regime\nRisk-On: {n_on} months ({n_on / len(labels_2) * 100:.0f}%) | Risk-Off: {n_off} months ({n_off / len(labels_2) * 100:.0f}%)",
        fontsize=12,
        fontweight="bold",
    )

    plt.show()

    # 使用 DataFrame 展示各因子收益率，便于横向比较。
    period_label = (
        f"{factors_df.index.min().year}-{factors_df.index.max().year} ({len(factors_df)} months)"
    )
    print(f"Period: {period_label}")
    print(
        f"Regime distribution: Risk-On {n_on} ({n_on / len(labels_2) * 100:.1f}%), "
        f"Risk-Off {n_off} ({n_off / len(labels_2) * 100:.1f}%)"
    )
    key_factors = [
        c
        for c in ["Value", "Momentum", "Equity", "Bonds", "Carry", "Defensive"]
        if c in regime_means_display.columns
    ]
    factor_summary = (regime_means_display[key_factors].T * 100).round(1)
    factor_summary.columns = [f"{c} (%)" for c in factor_summary.columns]
    return factor_summary


factor_summary = plot_factor_returns_by_regime()
factor_summary
# %% [markdown]
# **结果解读**：两种市场状态下的因子表现存在明显差异：
#
# - **Value 具有逆周期特征**：Risk-Off 期间收益率反而上升（+5.3%，Risk-On 为 +1.6%），
#   与价值溢价补偿困境风险的解释一致。
# - **Momentum 具有顺周期特征**：Risk-Off 期间明显走弱（+0.4%，Risk-On 为 +4.5%），
#   反映了动量策略容易受到价格急剧反转的影响。
# - **Carry 与 Defensive 在 Risk-Off 时转为负收益**（分别为 −0.6% 和 −0.5%）。这两类
#   在平稳市场中看似稳健的策略，会在市场环境恶化时亏损。
# - **债券在 Risk-Off 时表现更好**（+4.2%，Risk-On 为 +0.8%），符合典型的
#   避险资金流动效应。
#
# 对组合构建而言，结果表明 Value 和债券能在压力期提供有效分散，而 Carry 与 Defensive
# 并没有体现出同样的保护作用。

# %% [markdown]
# ## 市场状态统计
#
# 比较 Risk-On 与 Risk-Off 时期的主要指标。


# %%
def compute_regime_statistics():
    """计算并展示市场状态的综合统计量。"""
    # 计算各市场状态的综合统计量
    equity_returns = factors_df["Equity indices Market"]
    regime_series = pd.Series(labels_2, index=factors_df.index)

    regime_stats_list = []
    for regime, name in [(good_regime, "Risk-On"), (bad_regime, "Risk-Off")]:
        mask = regime_series == regime
        returns = equity_returns[mask]

        # 样本数量与时间占比
        n_months = mask.sum()
        pct_time = n_months / len(mask) * 100

        # 年化收益风险统计量
        mean_ret = returns.mean() * 12
        vol = returns.std() * np.sqrt(12)
        sharpe = mean_ret / vol if vol > 0 else 0

        # 回撤
        cum_ret = (1 + returns).cumprod()
        peak = cum_ret.cummax()
        drawdown = (cum_ret - peak) / peak
        max_dd = drawdown.min()

        regime_stats_list.append(
            {
                "Regime": name,
                "Months": n_months,
                "% of Time": pct_time,
                "Ann. Return": mean_ret,
                "Ann. Volatility": vol,
                "Sharpe Ratio": sharpe,
                "Max Drawdown": max_dd,
            }
        )

    regime_stats_df = pd.DataFrame(regime_stats_list).set_index("Regime")

    # 打印波动率比值；完整统计表在下方显示。
    vol_on = regime_stats_df.loc["Risk-On", "Ann. Volatility"]
    vol_off = regime_stats_df.loc["Risk-Off", "Ann. Volatility"]
    print(f"Volatility ratio (Risk-Off / Risk-On): {vol_off / vol_on:.2f}x")
    return regime_stats_df.style.format(
        {
            "% of Time": "{:.1f}%",
            "Ann. Return": "{:+.1%}",
            "Ann. Volatility": "{:.1%}",
            "Sharpe Ratio": "{:.2f}",
            "Max Drawdown": "{:.1%}",
        }
    )


compute_regime_statistics()
# %% [markdown]
# **结果解读**：两种状态的差异很大。Risk-On 的 Sharpe 为 1.11，Risk-Off 则降至 0.12，
# 说明 Risk-Off 期间承担股票风险几乎得不到补偿。Risk-Off 的最大回撤为 −76.9%，其中包含
# 大萧条时期，显然不能视为一般幅度的市场调整。
#
# 此处直接计算得到的波动率比值为 2.2 倍，明显高于前文滚动窗口均值的 1.3 倍。滚动指标
# 会平滑极端月份，而这里的计算保留了每种状态内部的全部方差，因此更接近组合在 Risk-Off
# 期间实际承受的波动。

# %% [markdown]
# ## 市场状态持续时间分析

# %%
# 计算每种状态的平均持续时间
durations = {}
for regime, name in [(bad_regime, "Risk-Off"), (good_regime, "Risk-On")]:
    regime_mask = labels_2 == regime
    runs = []
    current_run = 0
    for val in regime_mask:
        if val:
            current_run += 1
        elif current_run > 0:
            runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)
    durations[name] = (np.mean(runs), np.max(runs), len(runs))

transitions = int(np.sum(np.diff(labels_2) != 0))

duration_df = pd.DataFrame(
    [
        {
            "Regime": name,
            "Avg duration (months)": durations[name][0],
            "Max duration (months)": durations[name][1],
            "Episodes": durations[name][2],
        }
        for name in ["Risk-On", "Risk-Off"]
    ]
).set_index("Regime")

print(
    f"Total regime transitions: {transitions} "
    f"(avg {len(labels_2) / transitions:.1f} months between switches)"
)
duration_df.style.format({"Avg duration (months)": "{:.1f}"})

# %% [markdown]
# **结果解读**：98 年内共发生 267 次状态切换，平均约每 4 个月切换一次。Risk-Off 阶段
# 通常很短，平均约 2 个月；模型捕捉的是急性压力期，而不是持续很久的熊市。频繁切换会带来
# 直接的实务问题：若策略据此反复调整配置，交易成本可能抵消择时收益。因此，这类状态模型
# 更适合*解释*市场动态，而不是用于高频战术配置。

# %% [markdown]
# ## 要点
#
# - **BIC 支持两状态模型**：K=2 的 BIC 最低、轮廓系数最高，尽管 AIC 更偏好较多聚类。
#   两状态模型给出了最容易解释、也最稳定的划分。
# - **两种状态对应不同的风险环境**：Risk-Off 的波动率高 2.2 倍，Sharpe 为 0.12
#   （Risk-On 为 1.11），最大回撤约为 −77%。
# - **Value 具有逆周期特征**：Risk-Off 期间年化收益率为 +5.3%，Risk-On 为 +1.6%。
#   Carry 和 Defensive 虽然名称带有稳健含义，但在 Risk-Off 时均转为负收益。
# - **Momentum 具有顺周期特征**：Risk-On 期间为 +4.5%，Risk-Off 期间仅 +0.4%，
#   是市场压力期表现最弱的因子。
# - **状态信号噪声较大**：模型平均约每 4 个月切换一次，更适合研究因子动态，
#   不宜直接用于战术配置。
#
# **下一步**：`macro_regimes.py` 将输入从风格因子收益率改为宏观指标（UNRATE、DFF、
# T10Y2Y、CPIAUCSL），并使用 S&P 500 的波动率和回撤验证聚类结果。完整工作流见第 1 章 §1.4。
