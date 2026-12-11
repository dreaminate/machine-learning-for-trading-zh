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
# **第 1 章 · §1.4 跟踪变化中的市场状态**
#
# **Docker 镜像**：`ml4t`
#
# 市场并非每年都以相同方式运行。同一种价值策略在长期扩张期可能持续获得溢价，却也可能连续十年亏损；同一种
# 动量策略也可能在一个季度内吐回多年的收益。**市场状态**是指收益的联合行为相对稳定、可视为同一环境的一段
# 时期：均值、波动率和相关性在该时期内大致保持不变，并在其结束时发生变化。
#
# 没有人会发布市场状态标签。本 Notebook 使用**高斯混合模型**（GMM）从数据中估计状态。该模型将每个月的
# 因子收益向量视为从少数几个多元正态分布之一抽取的样本，同时推断这些分布本身，以及每个月最可能来自哪个
# 分布。输入数据来自 AQR Century of Factor Premia 数据集，包含九种因子策略的月收益，时间始于 1927 年。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 在月度因子收益面板上拟合高斯混合模型，并查看模型为每个月分配的聚类。
# - 比较衡量不同属性的三种准则，选择保留多少个聚类，并说明每种准则奖励什么。
# - 将市场状态时间线与有明确日期的市场事件对照，判断聚类是否对应读者熟悉的时期。
# - 衡量各因子在每个聚类中的收益，并说明市场环境恶化时哪些因子能够相互分散风险。
# - 解释为什么在全样本上拟合得到的标签不能用作交易信号。
#
# ## 书中对应内容
#
# 第 1 章第 1.4 节“跟踪变化中的市场状态”。配套 Notebook `macro_regimes` 则根据宏观经济指标估计市场状态。
#
# ## 前置条件
#
# - 高斯混合模型，以及这里比较的两类不同标准：BIC、AIC 根据参数数量惩罚拟合似然，轮廓系数衡量簇之间的几何分离程度。下文解释各项标准偏好什么，以及结论不一致意味着什么。此处假定读者了解 `GaussianMixture.fit` 使用的 EM 算法。可在本仓库 `second-edition` 分支的 `13_unsupervised_learning/03_clustering_algorithms/` 中学习：`06_gaussian_mixture_models.ipynb` 先演示期望与最大化步骤，再拟合这里使用的模型，旁边的 `02_kmeans_implementation.ipynb` 手工实现 k-means。相关统计概念见 https://ml4trading.io/primer/。
# - 月收益序列及标准化，即减去均值并除以标准差，使不同尺度的序列对距离有可比的贡献。
# - AQR Century of Factor Premia 数据集。`AQRFactorProvider` 从 `ML4T_DATA_PATH` 下的 `data/factors/aqr` 读取，缺失时运行 `uv run python data/factors/aqr_download.py` 下载。
#
# ## 本 Notebook 能说明什么、不能说明什么
#
# 模型在全部历史数据上拟合，随后将标签分配回同一段历史。得到的结果描述因子空间如何划分，并显示带日期的事件
# 落在何种市场状态中。每个月的标签都会受到其他所有月份（包括未来月份）的影响，因此这些标签描述的是样本，
# 并非预测结果。若要构造策略当时能够使用的市场状态标签，就必须基于各日期可得的信息进行滚动前推拟合；第 6 章
# 起会介绍相关方法，案例研究章节则会加以应用。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# AQR 数据提供器通过 `structlog` 记录下载和缓存决策，并将日志写入 Notebook，而非 Python 标准 logging 模块。
# 将日志级别提高到 `WARNING`，可以使数据加载单元格保持简洁，同时仍显示问题提示。

# %%
"""基于因子的市场状态识别：对 AQR 因子收益拟合高斯混合模型。"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import structlog
from IPython.display import Markdown, display
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from ml4t.data.providers import AQRFactorProvider
from ml4t.diagnostic.metrics import sharpe_ratio
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import utils.style as style
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))

COLORS = style.COLORS

# %% tags=["parameters"]
# 生产环境默认值（测试套件运行 Notebook 时由 Papermill 覆盖）
SEED = 42

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ### 参数设置及其作用
#
# `SEED` 固定下方所有估计器的初始化状态。高斯混合模型通过期望最大化算法从随机初始值开始拟合，因此不同的
# 初始值可能收敛到不同局部最优解，还可能交换聚类编号 0 所代表的状态；固定随机种子才能复现本 Notebook 的图表。
#
# `N_REGIMES_GRID` 是要拟合和比较的聚类数量集合。两个聚类是形成划分的最小数量；搜索在六个聚类处结束，因为
# 扫描的目的是观察增加聚类数量时各项准则如何变化，而到六个时这些准则已经出现分化。
#
# `MONTHS_PER_YEAR` 用于将月度统计量年化：月平均收益乘以该值，月标准差则乘以其平方根。
#
# `ROLLING_VOL_MONTHS` 是绘制波动率序列时使用的滚动窗口宽度。十二个月既足够短，可以呈现某个市场状态内部的
# 变化；也足够长，不会让单个月份主导估计结果。

# %%
N_REGIMES_GRID = [2, 3, 4, 5, 6]
MONTHS_PER_YEAR = 12
ROLLING_VOL_MONTHS = 12

OUTPUT_DIR = get_output_dir(1, "factor_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)

# %% [markdown]
# <a id="load-the-factor-panel"></a>
#
# ## 加载因子面板
#
# AQR Century of Factor Premia 数据集包含多个资产类别内构造的多空因子策略月收益，以及直接持有各资产类别的
# 月收益。数据提供器按月返回一行，每种策略对应一列。

# %%
aqr_raw = AQRFactorProvider().fetch("century_premia")

date_range = aqr_raw.select(
    pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last")
)
print(f"AQR Century of Factor Premia: {aqr_raw.height} months, {aqr_raw.width - 1} series")
print(f"Covering {date_range['first'][0]:%Y-%m} to {date_range['last'][0]:%Y-%m}")

# %% [markdown]
# <a id="the-nine-series-used-here"></a>
#
# ### 此处使用的九个序列
#
# 其中四个是跨资产多空策略，同时应用于股票指数、债券、货币和商品：
#
# - **价值**：买入相对于基本面基准价格偏低的资产，卖出偏高的资产。
# - **动量**：买入过去一年上涨的资产，卖出下跌的资产。
# - **套利收益**：买入收益率较高的资产，卖出收益率较低的资产。
# - **防御**：买入低风险资产，卖出高风险资产。
#
# 另有两个序列只在美国股票市场内部应用价值和动量定义。最后三个序列则分别代表直接持有股票指数、固定收益和
# 商品资产类别的收益，而非多空策略；它们有助于将月份划入风险环境，而非投资风格环境。

# %%
FACTOR_COLUMNS = [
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
EQUITY_COLUMN = "Equity indices Market"

missing = [c for c in FACTOR_COLUMNS if c not in aqr_raw.columns]
if missing:
    raise ValueError(
        f"The AQR file is missing {missing}. Re-fetch it with "
        "`uv run python data/factors/aqr_download.py`."
    )

# 下方图表使用的简称；完整的 AQR 列名太长，无法放入坐标轴。
SHORT_NAMES = {
    "All asset classes Value": "Value",
    "All asset classes Momentum": "Momentum",
    "All asset classes Carry": "Carry",
    "All asset classes Defensive": "Defensive",
    "US Stock Selection Value": "US Value",
    "US Stock Selection Momentum": "US Momentum",
    "Equity indices Market": "Equity",
    "Fixed income Market": "Bonds",
    "Commodities Market": "Commodities",
}

# %% [markdown]
# <a id="what-is-actually-in-the-panel"></a>
#
# ### 面板中实际包含的内容
#
# 聚类将每个月视为九维空间中的一个点，因此只有九个序列均有数值的月份才可使用。下表报告各序列开始记录的
# 月份、观测数量，以及原始文件中的均值和标准差。应先查看此表，再分析面板中的其他计算结果：它说明哪个序列
# 缩短了可用历史，以及各序列的尺度差异有多大；这也是计算距离前需要标准化的原因。

# %%
coverage = pd.DataFrame(
    [
        {
            "Series": SHORT_NAMES[column],
            "First month": aqr_raw.filter(pl.col(column).is_not_null())["timestamp"].min(),
            "Months quoted": aqr_raw.select(pl.col(column).is_not_null().sum()).item(),
            "Mean (% / month)": aqr_raw.select(pl.col(column).mean()).item() * 100,
            "Std (% / month)": aqr_raw.select(pl.col(column).std()).item() * 100,
        }
        for column in FACTOR_COLUMNS
    ]
).set_index("Series")
coverage["First month"] = pd.to_datetime(coverage["First month"]).dt.strftime("%Y-%m")
coverage.style.format({"Mean (% / month)": "{:.2f}", "Std (% / month)": "{:.2f}"})

# %% [markdown]
# <a id="prepare-the-panel-for-clustering"></a>
#
# ## 准备聚类面板
#
# 九个序列中任何一个缺失的月份都会被删除，而不是填补。向前填充会重复上个月的收益；这不是找回了缺失观测，
# 而是捏造了一个观测，混合模型会将其当成支持某个聚类的证据。
#
# 随后将九个序列标准化为均值为 0、方差为 1。上方覆盖情况表解释了原因：面板中波动最大的序列，其月标准差
# 是波动最小序列的数倍；欧氏距离会被变化幅度最大的维度主导。标准化让所有序列处于相同尺度，因此聚类反映
# 面板的变化方向，而非某一列恰好以更大尺度进行度量。

# %%
factors_pl = aqr_raw.select(["timestamp", *FACTOR_COLUMNS]).sort("timestamp").drop_nulls()

factors_df = factors_pl.select(FACTOR_COLUMNS).to_pandas()
factors_df.index = pd.DatetimeIndex(factors_pl["timestamp"].to_pandas())

factors_scaled = StandardScaler().fit_transform(factors_df)

start_year = factors_df.index.min().year
end_year = factors_df.index.max().year
print(f"Complete months: {len(factors_df)} ({start_year} to {end_year})")

# %% [markdown]
# <a id="fit-a-grid-of-mixture-models"></a>
#
# ## 拟合一组混合模型
#
# 没有任何检验能够给出真实的市场状态数量，因此需要通过比较候选模型来选择聚类数。下方辅助函数会针对每个
# 候选数量拟合一个混合模型，并记录三个指标。
#
# **BIC**（贝叶斯信息准则）是在拟合对数似然上，根据自由参数数量乘以样本量的对数进行惩罚。**AIC**（赤池
# 信息准则）思路相同，但对每个参数施加固定的 2 分惩罚。两者的数值都越低越好；BIC 的惩罚随样本量增长，
# 因此在长面板上，相比 AIC，它更不愿意增加聚类。完整协方差混合模型会快速增加参数数量——每增加一个聚类，
# 就要为九个维度各拟合一个均值向量和协方差矩阵——这正是两种准则对复杂度成本的定价不同之处。
#
# **轮廓系数**衡量的是完全不同的性质。对每个月，它会比较该月到同聚类其他月份的平均距离，与到最近其他聚类
# 月份的平均距离，并报告标准化差异；最终分数为所有月份的平均值。取值范围为 -1 到 1，越高越好；负值说明
# 典型月份离其他聚类更近，而非本聚类。它描述的是几何分离程度，与似然无关。
#
# 同时对相同聚类数量拟合 k-means。它依据到质心的距离进行划分，不使用协方差或概率，因此将它的轮廓系数与
# 混合模型的结果并列，可以了解分离效果有多少来自混合模型能够拟合的聚类形状。
#
# 最后两列统计的是上述三种准则都不考察的内容：相邻月份标签发生变化的次数，以及最小聚类包含的月份数量。
# 准则只能说明某种划分拟合得如何；该划分是否足够稳定，能够称为市场状态，以及每个聚类是否包含足够月份、
# 可供进一步分析，都是另外的问题。这两项计数是检验它们的最简便方式。


# %%
@dataclass(frozen=True)
class GmmFitResult:
    """一个已拟合的混合模型，以及用于与其他模型比较的三项指标。"""

    model: GaussianMixture
    labels: np.ndarray
    probabilities: np.ndarray
    bic: float
    aic: float
    silhouette: float


# %%
def fit_gmm_grid(
    x: np.ndarray,
    n_components_list: Iterable[int],
    random_state: int = SEED,
) -> dict[int, GmmFitResult]:
    """对指定的每个聚类数量拟合一个完整协方差混合模型。"""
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
        results[n] = GmmFitResult(
            model=model,
            labels=labels,
            probabilities=model.predict_proba(x),
            bic=float(model.bic(x)),
            aic=float(model.aic(x)),
            silhouette=float(silhouette_score(x, labels)),
        )
    return results


# %%
gmm_grid = fit_gmm_grid(factors_scaled, N_REGIMES_GRID)

kmeans_labels = {
    n: KMeans(n_clusters=n, random_state=SEED, n_init=10).fit_predict(factors_scaled)
    for n in N_REGIMES_GRID
}


def switch_count(labels: np.ndarray) -> int:
    """统计相邻月份标签不同的次数。"""
    return int(np.sum(np.diff(labels) != 0))


selection = pd.DataFrame(
    {
        "Clusters": N_REGIMES_GRID,
        "BIC": [gmm_grid[n].bic for n in N_REGIMES_GRID],
        "AIC": [gmm_grid[n].aic for n in N_REGIMES_GRID],
        "Silhouette (mixture)": [gmm_grid[n].silhouette for n in N_REGIMES_GRID],
        "Silhouette (k-means)": [
            silhouette_score(factors_scaled, kmeans_labels[n]) for n in N_REGIMES_GRID
        ],
        "Switches": [switch_count(gmm_grid[n].labels) for n in N_REGIMES_GRID],
        "Smallest cluster (months)": [
            int(np.bincount(gmm_grid[n].labels).min()) for n in N_REGIMES_GRID
        ],
    }
).set_index("Clusters")
selection.style.format(
    {
        "BIC": "{:,.0f}",
        "AIC": "{:,.0f}",
        "Silhouette (mixture)": "{:.3f}",
        "Silhouette (k-means)": "{:.3f}",
    }
)

# %% [markdown]
# <a id="reading-the-three-criteria-against-each-other"></a>
#
# ### 对照解读三种准则
#
# 下方柱状图展示表格中的三列。两种信息准则使用放大的纵轴，因为候选模型之间的差异相对于其数值水平很小；
# 若纵轴从零开始，这些差异就难以看清。轮廓系数面板则使用其自然尺度，其中包括零。


# %%
def plot_selection_criterion(ax: Axes, values: list[float], label: str, best: str) -> None:
    """将一个准则绘制成柱状图，并突出该准则偏好的数量。"""
    bars = ax.bar(N_REGIMES_GRID, values, color=COLORS["recede"])
    chosen = int(np.argmin(values)) if best == "min" else int(np.argmax(values))
    bars[chosen].set_color(COLORS["amber"])
    ax.set_xlabel("Clusters")
    ax.set_ylabel(label)
    ax.set_xticks(N_REGIMES_GRID)


# %%
fig, axes = plt.subplots(1, 3, figsize=style.FIGSIZE["triple_h_tall"])

plot_selection_criterion(axes[0], selection["BIC"].tolist(), "BIC (lower is better)", "min")
plot_selection_criterion(axes[1], selection["AIC"].tolist(), "AIC (lower is better)", "min")
plot_selection_criterion(
    axes[2], selection["Silhouette (mixture)"].tolist(), "Silhouette (higher is better)", "max"
)
for ax, values in ((axes[0], selection["BIC"]), (axes[1], selection["AIC"])):
    span = values.max() - values.min()
    ax.set_ylim(values.min() - 0.15 * span, values.max() + 0.15 * span)

style.add_message_title(
    axes[0],
    "BIC, AIC and silhouette do not pick the same number of regimes",
    subtitle="Highlighted bar is the count each criterion favours; note the zoomed axes on BIC and AIC",
)
style.show_with_alt(
    fig,
    "Three bar charts over cluster counts two to six. BIC rises with the count, AIC falls "
    "with it, and the silhouette score falls sharply after the smallest count and hovers "
    "near zero at the larger ones.",
)

# %%
bic_choice = int(selection["BIC"].idxmin())
aic_choice = int(selection["AIC"].idxmin())
silhouette_choice = int(selection["Silhouette (mixture)"].idxmax())
display(
    Markdown(
        f"BIC is lowest at **{bic_choice} clusters** and the silhouette score is highest at "
        f"**{silhouette_choice}**, while AIC keeps falling out to **{aic_choice}**, the "
        "largest count fitted."
    )
)

# %% [markdown]
# 当准则结果不一致时，应根据模型用途作出选择。AIC 旨在提高预测似然，只要增加聚类能提高似然，它就会继续
# 增加聚类数。最后两列展示了更大聚类数所换来的结果：标签切换更加频繁的划分，并且至少有一个聚类所含月份
# 太少，无法进行描述。某个极小样本片段拥有自己的协方差矩阵，虽然能提升拟合效果，却不能称为任何人能够识别的
# 市场状态。
#
# BIC 会根据样本量调整惩罚项，轮廓系数则检验聚类分离程度；二者都要求聚类足够明确，能够经得起解释，而这也
# 是市场状态进入风险报告时必须满足的条件。基于此，Notebook 后续采用两类模型；下一节的时间线会展示更高聚类
# 数量所增加的类别产生了什么结果。

# %%
N_REGIMES_SELECTED = 2
# `fit_gmm_grid` 仅拟合 `N_REGIMES_GRID` 中列出的聚类数量，下方时间线和标签单元格会读取
# `gmm_grid[N_REGIMES_SELECTED]`。若缩小网格却不修改此常量，就会在后续代码中触发 KeyError。
assert N_REGIMES_SELECTED in N_REGIMES_GRID, (
    f"N_REGIMES_SELECTED={N_REGIMES_SELECTED} was never fitted; N_REGIMES_GRID={N_REGIMES_GRID}"
)

# %% [markdown]
# <a id="what-each-cluster-count-partitions"></a>
#
# ## 不同聚类数量如何划分样本
#
# 下方每条色带对应一个拟合模型。某个月会在其所属聚类对应的行中着色；连续水平色带表示模型在一段时期内保持
# 同一状态，斑点状色带则表示标签频繁切换。对比各条色带，可以看出增加聚类带来了什么：新增聚类究竟勾勒出一个
# 可识别的时期，还是散布在整个世纪中。


# %%
def decade_ticks(dates: pd.DatetimeIndex) -> tuple[list[int], list[str]]:
    """为月度索引中每十年的首月生成刻度位置和标签。"""
    years = dates.year.tolist()
    ticks = [
        j for j, year in enumerate(years) if year % 10 == 0 and (j == 0 or years[j - 1] != year)
    ]
    return ticks, [str(years[j]) for j in ticks]


# %%
def draw_swimlanes(ax: Axes, rows: np.ndarray, n_rows: int, cmap: ListedColormap) -> None:
    """按 *rows* 指定的行对每个月着色，每行代表一个市场状态。"""
    matrix = np.zeros((n_rows, len(rows)))
    matrix[rows, np.arange(len(rows))] = 1
    ax.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1,
        extent=(0, len(rows), -0.5, n_rows - 0.5),
        interpolation="nearest",
        origin="lower",
    )
    for boundary in range(1, n_rows):
        ax.axhline(y=boundary - 0.5, color=COLORS["bg_light"], linewidth=1.5)


# %%
lane_cmap = ListedColormap([COLORS["bg_light"], COLORS["blue"]])
ticks, tick_labels = decade_ticks(factors_df.index)

fig, axes = plt.subplots(
    len(N_REGIMES_GRID),
    1,
    figsize=(style.PAGE_WIDTH, 1.0 * len(N_REGIMES_GRID) + 1.0),
    sharex=True,
)
for ax, n in zip(axes, N_REGIMES_GRID):
    draw_swimlanes(ax, gmm_grid[n].labels, n, lane_cmap)
    ax.set_yticks([])
    ax.set_ylabel(f"K = {n}", rotation=0, ha="right", va="center")

axes[-1].set_xticks(ticks)
axes[-1].set_xticklabels(tick_labels)
axes[-1].set_xlabel("Year")
style.add_message_title(
    axes[0],
    "Adding clusters makes the timeline switch more often, not cleaner",
    subtitle="One panel per fitted model; a month is shaded in the row of the cluster it was assigned",
)
style.show_with_alt(
    fig,
    "Five stacked panels, one per cluster count. The two-cluster panel shows one row "
    "occupied most of the time and the other taking short scattered stretches. Each panel "
    "below it is more finely speckled than the one above, with no row holding a long "
    "uninterrupted stretch by the largest count.",
)

# %% [markdown]
# 增加聚类数量后，没有任何色带变得稳定。新增聚类并未从先前模型合并的时期中勾勒出某个时代，而是从整个世纪
# 各处抽取月份，因此每个面板都比上方的面板更加零碎。混合模型没有时间概念，也不会倾向于让某个月保留前一个
# 月份的标签，因此它没有机制让更多聚类形成更长的连续时期。正因为缺少这一机制，本章关于市场状态持续时间的
# 最后一节才会引出隐马尔可夫模型；该模型恰好具备混合模型缺少的机制。

# %% [markdown]
# <a id="the-two-cluster-model-risk-on-and-risk-off"></a>
#
# ## 两类模型：风险偏好与风险规避
#
# 混合模型返回的是聚类编号，而非名称；编号本身没有含义，不同随机种子可能会交换编号。要描述这两个聚类，必须
# 根据模型外部的信息进行识别。最自然的依据是能反映整体市场表现的序列：各聚类中持有股票指数的平均收益。
# **风险偏好**和**风险规避**是描述所得环境的常用术语，分别指投资者增加或减少风险资产敞口的时期。
#
# 以这种方式命名聚类使用了全样本，与拟合模型时相同。这是在描述最终得到的划分，而不是一条能够在 1929 年
# 实际应用的规则。

# %%
labels_2 = gmm_grid[N_REGIMES_SELECTED].labels
equity_returns = factors_df[EQUITY_COLUMN]

mean_equity_by_cluster = equity_returns.groupby(labels_2).mean()
risk_on_cluster = int(mean_equity_by_cluster.idxmax())
risk_off_cluster = int(mean_equity_by_cluster.idxmin())

regime_name = pd.Series(
    np.where(labels_2 == risk_on_cluster, "Risk-on", "Risk-off"),
    index=factors_df.index,
    name="regime",
)

# %% [markdown]
# <a id="the-timeline-against-dated-events"></a>
#
# ### 将时间线与有日期的事件对照
#
# 上方面板与前文的泳道图相同，但仅显示两类模型，并标出七个有明确日期的事件。下方面板以对数尺度绘制股票
# 指数收益的累积乘积，并根据每个月所属的市场状态着色。对数尺度使 20 世纪 30 年代和 2010 年代可以比较：
# 相同的垂直距离表示相同百分比变化，因此无论发生在世纪中的哪个时期，同等幅度的下跌在坐标轴上都会占据
# 相同空间。

# %%
HISTORICAL_EVENTS = {
    1929: ("Great Crash", "top"),
    1937: ("Recession", "bottom"),
    1973: ("Oil crisis", "top"),
    1987: ("Black Monday", "bottom"),
    2000: ("Dot-com peak", "top"),
    2008: ("Global financial crisis", "bottom"),
    2020: ("COVID-19", "top"),
}


# %%
def mark_events(ax: Axes, years: list[int]) -> None:
    """在每个有日期事件对应的首月绘制参考线和标签。"""
    for event_year, (event_label, side) in HISTORICAL_EVENTS.items():
        position = next((j for j, year in enumerate(years) if year == event_year), None)
        if position is None:
            continue
        ax.axvline(x=position, color=COLORS["neutral"], alpha=0.6, linewidth=1.0)
        ax.annotate(
            event_label,
            xy=(position, 1.7 if side == "top" else -0.7),
            ha="center",
            va="bottom" if side == "top" else "top",
            fontsize=7,
            color=COLORS["neutral"],
        )


# %%
def plot_by_regime(ax: Axes, values: np.ndarray, in_risk_on: np.ndarray) -> None:
    """绘制一条折线，并按每段终点月份所属的状态着色。

    从月份 t-1 到月份 t 的线段表示月份 t 的变动，因此应使用月份 t 所属的市场状态着色。如果改为将各状态
    分别掩码后绘制成单独曲线，就会丢掉所有跨越状态转换的线段；而此处大部分状态都只持续一个月，这种方法会
    完全无法显示这些短暂状态。
    """
    y = np.asarray(values, dtype=float)
    points = np.column_stack([np.arange(len(y)), y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    drawable = np.isfinite(segments[:, :, 1]).all(axis=1)
    colours = np.where(in_risk_on[1:], COLORS["recede"], COLORS["blue"])
    ax.add_collection(LineCollection(segments[drawable], colors=colours[drawable], linewidths=1.2))
    finite = y[np.isfinite(y)]
    ax.set_xlim(0, len(y) - 1)
    ax.set_ylim(finite.min() * 0.9, finite.max() * 1.1)


# %%
fig, (ax_band, ax_equity) = plt.subplots(
    2, 1, figsize=style.FIGSIZE["dual_v"], height_ratios=[1, 2], sharex=True
)

rows = np.where(labels_2 == risk_on_cluster, 1, 0)
draw_swimlanes(ax_band, rows, 2, lane_cmap)
ax_band.set_yticks([0, 1])
ax_band.set_yticklabels(["Risk-off", "Risk-on"])
ax_band.set_ylim(-0.5, 1.5)
mark_events(ax_band, factors_df.index.year.tolist())

cumulative = (1 + equity_returns).cumprod()
in_risk_on = labels_2 == risk_on_cluster
plot_by_regime(ax_equity, cumulative.to_numpy(), in_risk_on)
ax_equity.set_yscale("log")
ax_equity.set_ylabel("Growth of 1 unit invested (log scale)")
ax_equity.set_xlabel("Year")
ax_equity.set_xticks(ticks)
ax_equity.set_xticklabels(tick_labels)
ax_equity.grid(True, alpha=0.3)

style.add_message_title(
    ax_band,
    "Risk-off months come in short bursts, not in long bear markets",
    subtitle="Upper: assigned regime. Lower: cumulative equity index return, coloured by regime",
)
style.show_with_alt(
    fig,
    "A two-row regime band above a rising cumulative return curve on a log scale. The "
    "risk-off row is occupied in many short bursts spread across the whole century rather "
    "than in a few long blocks, and the curve is drawn dark through those same stretches.",
)

# %% [markdown]
# <a id="volatility-inside-each-regime"></a>
#
# ## 各市场状态内的波动率
#
# 只有当市场状态标签对应风险管理者会采取行动的差异时，保留它才有价值；首先要检查的是两种环境下的市场变动
# 幅度是否不同。下方序列为股票指数收益过去 12 个月窗口内的标准差，乘以 12 的平方根进行年化，并按照各月
# 所属状态着色。虚线表示各状态下该滚动序列的平均值。

# %%
rolling_vol = equity_returns.rolling(ROLLING_VOL_MONTHS).std() * np.sqrt(MONTHS_PER_YEAR)

rolling_vol_by_regime = (
    rolling_vol.groupby(regime_name)
    .agg(["mean", "median", "max"])
    .rename(columns={"mean": "Mean (%)", "median": "Median (%)", "max": "Max (%)"})
    .mul(100)
    .loc[["Risk-on", "Risk-off"]]
)
rolling_vol_by_regime.index.name = "Regime"
rolling_vol_by_regime.style.format("{:.1f}")

# %%
fig, (ax_band, ax_vol) = plt.subplots(
    2, 1, figsize=style.FIGSIZE["dual_v"], height_ratios=[1, 3], sharex=True
)

draw_swimlanes(ax_band, rows, 2, lane_cmap)
ax_band.set_yticks([0, 1])
ax_band.set_yticklabels(["Risk-off", "Risk-on"])
ax_band.set_ylim(-0.5, 1.5)

plot_by_regime(ax_vol, rolling_vol.to_numpy() * 100, in_risk_on)
for regime, colour in (("Risk-on", COLORS["copper"]), ("Risk-off", COLORS["amber"])):
    ax_vol.axhline(
        rolling_vol_by_regime.loc[regime, "Mean (%)"],
        color=colour,
        linestyle="--",
        linewidth=1.2,
        label=f"{regime} average",
    )
ax_vol.set_ylabel(f"Trailing {ROLLING_VOL_MONTHS}-month volatility, annualized (%)")
ax_vol.set_xlabel("Year")
ax_vol.set_xticks(ticks)
ax_vol.set_xticklabels(tick_labels)
ax_vol.legend(loc="upper right")
ax_vol.grid(True, alpha=0.3)

style.add_message_title(
    ax_band,
    "The risk-off cluster sits on the higher-volatility stretches of the century",
    subtitle=f"Trailing {ROLLING_VOL_MONTHS}-month standard deviation of the equity index, "
    f"annualized by the square root of {MONTHS_PER_YEAR}",
)
style.show_with_alt(
    fig,
    "A two-row regime band above a rolling volatility series in percent. The dark risk-off "
    "segments concentrate on the peaks of the volatility series, and the risk-off average "
    "rule sits above the risk-on one.",
)

# %% [markdown]
# <a id="figure-15-inputs"></a>
#
# ### 图 1.5 的输入数据
#
# 书中版本的图 1.5 由教材代码库中的
# `book/01_process_is_edge/figures/scripts/generate_figure_1_5_factor_regimes_volatility.py` 绘制。
# 该脚本读取下方写出的数组，因此教材构建会直接使用本 Notebook 的拟合结果生成图形，而不会重新估计混合模型。

# %%
ARTIFACT_DIR = OUTPUT_DIR / "figure_1_5"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    ARTIFACT_DIR / "inputs.npz",
    dates=factors_df.index.astype("datetime64[ns]").astype("int64"),
    labels_2=np.asarray(labels_2, dtype=np.int64),
    good_regime=np.int64(risk_on_cluster),
    rolling_vol=rolling_vol.to_numpy(dtype=float),
    risk_on_mean_vol=float(rolling_vol_by_regime.loc["Risk-on", "Mean (%)"]) / 100,
    risk_off_mean_vol=float(rolling_vol_by_regime.loc["Risk-off", "Mean (%)"]) / 100,
    start_year=np.int64(start_year),
    end_year=np.int64(end_year),
)

# %% [markdown]
# <a id="what-each-factor-earned-in-each-regime"></a>
#
# ## 各因子在不同市场状态下的收益
#
# 波动率检查说明两种环境中的市场变动幅度不同。对投资组合构建来说，更有用的问题是各策略在这两种环境中是否
# 表现不同：在两种环境下都能获得溢价的策略具有分散化作用，而只在平静环境中获得溢价的策略实际上是伪装成
# 独立策略的市场杠杆。
#
# 下方每根柱表示某个序列在一个市场状态所含月份中的平均月收益，再乘以 12 进行年化。这是某组月份内部的平均值，
# 并非在两个市场状态间切换的策略收益——在实时交易中不存在能够生成这一划分的规则。

# %%
annualized_by_regime = (
    factors_df.groupby(regime_name).mean().mul(MONTHS_PER_YEAR * 100).rename(columns=SHORT_NAMES)
).loc[["Risk-on", "Risk-off"]]

# %%
fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])

x = np.arange(annualized_by_regime.shape[1])
width = 0.38
ax.bar(
    x - width / 2,
    annualized_by_regime.loc["Risk-on"],
    width,
    label="Risk-on",
    color=COLORS["recede"],
)
ax.bar(
    x + width / 2,
    annualized_by_regime.loc["Risk-off"],
    width,
    label="Risk-off",
    color=COLORS["blue"],
)
ax.set_xticks(x)
ax.set_xticklabels(annualized_by_regime.columns, rotation=30, ha="right")
ax.set_ylabel("Mean return within the regime, annualized (%)")
style.zero_line(ax)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)

style.add_message_title(
    ax,
    "Value and bonds hold up in the risk-off months; carry and defensive do not",
    subtitle="Mean monthly return within each regime times twelve, by series",
)
style.show_with_alt(
    fig,
    "Paired bars per factor. Value and bonds have taller risk-off bars than risk-on bars; "
    "momentum, equity, carry and defensive have taller risk-on bars, with carry and "
    "defensive falling below zero in the risk-off months.",
)

# %%
annualized_by_regime.T.style.format("{:+.1f}")

# %% [markdown]
# 在平静市场中被视为安全收益来源的两种策略——获取收益率利差的套利收益策略，以及做多低风险资产的防御策略——
# 恰恰在环境恶化时停止提供收益。价值和债券则相反，在风险规避状态下收益更高。
#
# 因此，策略的全样本平均收益并不能说明它能否在投资组合需要时发挥作用。要回答这一问题，必须按市场环境进行
# 条件化分析；这正是即使无法据此直接交易，估计市场状态标签仍有价值的原因。

# %% [markdown]
# <a id="regime-statistics"></a>
#
# ## 市场状态统计量
#
# 下表仅根据股票指数对各市场状态进行描述。所有统计量都基于同一类序列计算：按日期排序后，将模型分配到某一
# 状态的月份收益连接起来，同时去掉另一种状态下的月份。
#
# 均值、标准差和 Sharpe 比率都是普通的条件统计量——一组月份的均值不受其顺序影响。**最大回撤**则是路径统计量：
# 它对序列进行复利，跟踪滚动历史峰值，并报告从峰值到后续某时点的最大百分比跌幅。将月份间的空档删除后再
# 对序列复利，不等同于对股票指数进行复利；因此，下方数值描述的是只在某一市场状态中持有股票、其他状态下
# 不持仓的投资者。下表之后的小节会展示这两种读数相差多远。


# %%
def drawdown_path(returns: pd.Series) -> pd.Series:
    """计算复利序列相对于滚动历史峰值的跌幅比例。"""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


# %%
regime_statistics = pd.DataFrame(
    [
        {
            "Regime": regime,
            "Months": int(len(returns)),
            "Share of sample": len(returns) / len(equity_returns),
            "Return, annualized": returns.mean() * MONTHS_PER_YEAR,
            "Volatility, annualized": returns.std() * np.sqrt(MONTHS_PER_YEAR),
            "Sharpe ratio": sharpe_ratio(returns, periods_per_year=MONTHS_PER_YEAR),
            "Max drawdown": float(drawdown_path(returns).min()),
        }
        for regime, returns in (
            (name, equity_returns[regime_name == name]) for name in ("Risk-on", "Risk-off")
        )
    ]
).set_index("Regime")
regime_statistics.style.format(
    {
        "Share of sample": "{:.1%}",
        "Return, annualized": "{:+.1%}",
        "Volatility, annualized": "{:.1%}",
        "Sharpe ratio": "{:.2f}",
        "Max drawdown": "{:.1%}",
    }
)

# %%
pooled_vol_ratio = (
    regime_statistics.loc["Risk-off", "Volatility, annualized"]
    / regime_statistics.loc["Risk-on", "Volatility, annualized"]
)
rolling_vol_ratio = (
    rolling_vol_by_regime.loc["Risk-off", "Mean (%)"]
    / rolling_vol_by_regime.loc["Risk-on", "Mean (%)"]
)
display(
    Markdown(
        f"Risk-off volatility is **{pooled_vol_ratio:.2f}x** risk-on volatility measured on "
        f"the pooled monthly returns, against **{rolling_vol_ratio:.2f}x** measured as the "
        "average of the trailing twelve-month series."
    )
)

# %% [markdown]
# 这两个比率回答的问题不同，理应有所差异。滚动序列会用前后月份平滑每个月的数值，因此单个极端月份会使 12 个
# 窗口都略微上升；合并样本标准差则只让该月份以完整幅度计入一次。合并后的数值描述的是投资组合在该市场状态
# 持仓时的体验，而滚动波动率则是监控面板会显示的指标。单独报告其中任一项都可以，但将其称为唯一的“波动率
# 比率”则不恰当。

# %% [markdown]
# <a id="what-the-restricted-drawdown-actually-measures"></a>
#
# ### 限定状态内回撤的实际含义
#
# 风险规避状态下报告的回撤很大；引用之前，应先了解它是如何产生的。下方单元格会找出限定状态序列的历史峰值
# 及其后跌幅最大的月份，并同时列出股票指数在同一时期的回撤。

# %%
risk_off_returns = equity_returns[regime_name == "Risk-off"]
risk_off_drawdown = drawdown_path(risk_off_returns)
trough_month = risk_off_drawdown.idxmin()
peak_month = (1 + risk_off_returns).cumprod().loc[:trough_month].idxmax()

restricted_drawdown = float(risk_off_drawdown.min())
index_over_span = equity_returns.loc[peak_month:trough_month]
index_drawdown = float(drawdown_path(index_over_span).min())
display(
    Markdown(
        f"The restricted stream peaks in **{peak_month:%B %Y}** and reaches its low in "
        f"**{trough_month:%B %Y}**, a fall of "
        f"**{abs(restricted_drawdown):.1%}** spread over "
        f"**{trough_month.year - peak_month.year} years**. Over the same span the equity "
        f"index itself fell at most **{abs(index_drawdown):.1%}** from its own high-water "
        "mark."
    )
)

# %% [markdown]
# 没有投资者实际经历过这两个数值中的第一个。风险规避月份由混合模型的分类结果选出，而非根据股票收益的正负
# 选择，因此该序列中既有盈利也有亏损，平均月收益为正。它删除了两段状态之间的月份；连接这些空档后，一个
# 十年的亏损会紧接着下一个十年的亏损，而中间的恢复过程完全消失。复利计算后，几十年中彼此分离的事件看起来
# 像一次连续下跌。
#
# 这一统计量并没有算错；对于它所基于的对象来说，回撤计算是正确的。但这个对象是本 Notebook 构造出来的，
# 如果读者将它当作真实市场崩盘经历，就会被一张没有说明统计对象的表格误导。
#
# 这揭示了一般规律：条件统计量会继承其条件划分所作的假设。均值不受顺序影响，因此仍然成立；但凡是依赖路径
# 的统计量——回撤、连续时期长度、恢复时间或止损——在路径被切分后都会变成不同的统计量。若报告时不说明这一点，
# 一个数值就会被误解为另一种含义。

# %% [markdown]
# <a id="how-long-the-regimes-last"></a>
#
# ## 市场状态持续多久
#
# 只有当市场状态持续足够长、策略能够据此采取行动时，该标签才有用。下方的**状态期**指连续多个具有相同标签
# 月份所构成的最长区间；表格报告每种状态出现了多少个状态期及其持续时间。

# %%
episode_id = (labels_2 != np.roll(labels_2, 1)).cumsum()
episode_lengths = (
    pd.DataFrame({"regime": regime_name.to_numpy(), "episode": episode_id})
    .groupby(["regime", "episode"])
    .size()
    .rename("months")
    .reset_index()
)

duration = (
    episode_lengths.groupby("regime")["months"]
    .agg(["mean", "max", "count"])
    .rename(
        columns={"mean": "Mean length (months)", "max": "Longest (months)", "count": "Episodes"}
    )
    .loc[["Risk-on", "Risk-off"]]
)
duration.index.name = "Regime"
duration.style.format({"Mean length (months)": "{:.1f}"})

# %%
switches = int(np.sum(np.diff(labels_2) != 0))
months_between_switches = len(labels_2) / switches
display(
    Markdown(
        f"The two-cluster model changes regime **{switches}** times over "
        f"{end_year - start_year} years, about once every "
        f"**{months_between_switches:.1f} months**."
    )
)

# %% [markdown]
# 这一发现决定了模型的用途。标签一年变化数次，无法用来驱动资产重新配置：每次切换都要承担换手成本，包括
# 模型在一个月后又反向切换的情况；无论状态判断是否正确，交易成本都会产生。相同标签可用于回顾历史，也可作为
# 风险报告的输入，这正是第 1.4 节所主张的用途。
#
# 若要构造可供策略采取行动的模型，方法就应有所不同。模型需要包含状态转移结构，使留在当前状态的概率高于
# 离开状态的概率；隐马尔可夫模型是常用选择。模型还应按时间向前拟合，确保每个月的标签只使用此前月份的信息。
# `09_model_based_features/11_hmm_regimes` 实现了第一步，而 `09_model_based_features/13_regime_as_feature`
# 则将结果转化为下游模型可读取的特征。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **聚类数量是决策，不是估计结果。** BIC、AIC 和轮廓系数各自奖励不同属性，因此结果可能不一致；应选择目标
#   与标签用途相符的准则，并说明选择了哪一种及其原因。
# - **聚类编号在模型之外赋予含义之前没有意义。** 此处依据各聚类中的平均股票收益命名；改变随机种子可能改变
#   编号，但不会改变划分本身。
# - **解读因子均值前，先按市场环境进行条件化分析。** 某项策略的全样本溢价可能完全来自某一种环境，这一点在
#   合并后的数值中不可见，却决定了它能否分散投资组合风险。
# - **说明条件统计量的构造方式。** 将收益序列限制在某个状态中的月份并连接起来，会产生一个没有投资者真正
#   经历过的回撤，除非投资者只在该状态下持仓。是否说明这一构造方式，决定了同一数值是有信息价值还是会造成误导。
# - **在全样本上拟合得到的是描述，而非预测。** 此处每个标签都使用了其后的月份信息，因此不能直接作为特征。
#   按时间滚动前推拟合才能使其可用，第 6 章起会介绍这一方法。
#
# **已知局限。** 混合模型没有时间概念：它可以将 1932 年 1 月与 2019 年 1 月分到同一聚类，也没有任何机制
# 倾向于保留上个月的标签，因此状态期较短。AQR 数据是月度频率，因此此处无法识别短于一个月的变化。此外，
# 面板覆盖一个世纪，其间资产类别构成和市场微观结构发生了显著变化；模型却将 1927 年和 2024 年视为来自同一
# 组分布的样本。
#
# **下一节**：`macro_regimes` 将同一问题应用于宏观经济指标，而非因子收益，并根据实际股票波动率检验聚类结果。
