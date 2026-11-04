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
# <a id="macro-based-regime-detection"></a>
#
# # 基于宏观指标识别市场状态
#
# **第 1 章 · §1.4 跟踪变化中的市场状态**
#
# **Docker 镜像**：`ml4t`
#
# `factor_regimes` 根据因子自身的收益估计市场状态。本 Notebook 则使用圣路易斯联邦储备银行通过 FRED 数据库
# 发布的宏观经济序列，检验能否从市场之外恢复相同的划分：失业率、政策利率、收益率曲线形态和通胀。
#
# 宏观输入的优势在于它们不是收益。根据收益估计的市场状态可能只是在复述拟合时观察到的波动率；而根据就业
# 市场和利率环境估计的市场状态描述的是经济状况，可以再用股票市场的实际表现进行检验。本 Notebook 后半部分
# 就会进行这项检验，它能区分真正发现了有意义结构的市场状态模型与仅仅划分了日历时期的模型。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 将发布频率不规则的经济序列转为对齐的月度面板，同时避免用较晚发布的信息更新较早月份的数据。
# - 解释具有趋势的序列为何应以变化率而非水平值参与聚类，并识别忽视这一点会导致什么失效。
# - 根据明确规则为无名称的聚类赋予经济含义，并说明规则可能对哪些情况标错名称。
# - 将估计出的市场状态与实际股票波动率和回撤进行比较——这些是聚类从未见过的证据——并说明哪些检验通过。
# - 根据聚类能否恢复反复出现的市场环境来评估模型，而非只看分离度；并展示两种评价为何可能得出相反结论。
# - 衡量更换随机初始值或略微缩短样本后，划分结果有多少保持不变；并将稳定性结果与模型结果一并报告。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 1 章第 1.4 节“跟踪变化中的市场状态”。书中的图 1.6 就是下方绘制的市场状态与波动率面板。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读 `factor_regimes`，了解高斯混合模型、轮廓系数，以及全样本拟合为何只能描述而不能预测。
# - 准备好 `load_macro` 读取的 FRED 面板。这需要 `FRED_API_KEY`，并运行一次
#   `uv run python data/macro/download.py`；具体说明见 `data/macro/README.md`。
# - `load_sp500_index` 读取的 S&P 500 日收盘价数据随仓库提供，无需下载。
#
# <a id="a-caveat-that-applies-to-every-number-below"></a>
#
# ## 下方所有数值都适用的注意事项
#
# FRED 提供的是每条序列最新修订值。失业率、工业生产和价格指数在首次发布后都会被修订，有时修订幅度很大；
# 因此，本 Notebook 读取的 2008 年某月数值，并非当年任何人实际能够看到的数值。
# 2008. 这一点在此处可以接受，因为标签仅用于描述，没有据此采取任何操作。策略必须读取
# `load_macro_initial_release` 提供的各时点历史版本，并等待数据发布延迟结束——某月失业率要到次月初才会公布。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""基于宏观指标识别市场状态：对 FRED 指标聚类并使用 S&P 500 进行验证。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from IPython.display import Markdown, display
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, scale

import utils.style as style
from data import load_macro, load_macro_metadata, load_sp500_index
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

COLORS = style.COLORS

# %% tags=["parameters"]
# 生产环境默认值（测试套件运行 Notebook 时由 Papermill 覆盖）
SEED = 42

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ### 参数设置及其作用
#
# `SEED` 固定所有估计器的随机初始状态，从而复现聚类编号和图表。
#
# `N_REGIMES` 是本 Notebook 始终使用的聚类数量。此处采用 4，是因为所参考的 Two Sigma 研究使用 18 个因子
# 面板并报告了四种市场状态。这是一个选择，而非研究结果：`factor_regimes` 展示了如何在决定聚类数量时比较
# 模型选择准则，而不是直接沿用既有选择。
#
# `PANEL_START` 是面板允许包含的首个月份。FRED 文件从 2000 年开始，而此处所用序列也都从该年开始有数据，
# 因此将起始时间设为两年后。这与滚动统计量丢弃预热期的原因相同：同比通胀率需要此前至少 12 个月的数据。
#
# `MAX_MISSING_SHARE` 规定序列在扩展面板中允许的最大缺失比例，超过后会被删除。`MIN_COPHENETIC` 是通常认为
# 树状图能够忠实概括其距离矩阵的共表型相关系数下限；这是一个惯例，在此列出以便为 Notebook 计算出的数值
# 提供参考。

# %%
N_REGIMES = 4
PANEL_START = pl.datetime(2002, 1, 1)
MAX_MISSING_SHARE = 0.5
MIN_COPHENETIC = 0.7
MONTHS_PER_YEAR = 12
ROLLING_VOL_MONTHS = 12
DATE_COL = "timestamp"

OUTPUT_DIR = get_output_dir(1, "macro_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)

# %% [markdown]
# <a id="the-fred-panel"></a>
#
# ## FRED 面板
#
# 加载器返回一个宽表，每个日期对应一行，每个序列对应一列。对于非日频发布的序列，会向前填充最近的值，因此
# 文件中没有需要插值的缺口；序列的实际观测频率必须从元数据读取，而不能从列本身判断。

# %%
macro_raw = load_macro()
if macro_raw[DATE_COL].dtype == pl.Date:
    macro_raw = macro_raw.with_columns(pl.col(DATE_COL).cast(pl.Datetime))

print(f"FRED panel: {macro_raw.height} rows, {macro_raw.width - 1} series")
print(f"Covering {macro_raw[DATE_COL].min():%Y-%m-%d} to {macro_raw[DATE_COL].max():%Y-%m-%d}")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板包含什么
#
# 元数据文件说明各列含义、数据源的发布频率，以及该列是直接观测序列还是由仓库中的其他序列推导而来。这些信息
# 对下游分析都很重要：按季度发布的序列进入月度聚类后，每个值会重复三个月；派生列也可能与面板中已有的序列重复。

# %%
metadata = load_macro_metadata().to_pandas().set_index("series")

# 使用 reindex 而非 select：元数据文件与数据文件并列维护，可能未能及时更新；若某列没有对应说明，应在表中
# 显示这一情况，而不是终止 Notebook 或将该列悄然略过。
inventory = (
    metadata.reindex([c for c in macro_raw.columns if c != DATE_COL])[
        ["description", "native_frequency", "formula"]
    ]
    .rename(
        columns={
            "description": "Series",
            "native_frequency": "Published",
            "formula": "Derived as",
        }
    )
    .fillna({"Series": "not described in the metadata file", "Published": "unknown"})
)
inventory["Derived as"] = inventory["Derived as"].fillna("-")
inventory.index.name = "Column"
inventory

# %% [markdown]
# <a id="four-indicators-that-describe-conditions"></a>
#
# ## 描述经济状况的四项指标
#
# 核心模型使用四个序列，分别代表读者能够明确指出的经济状况：
#
# - **UNRATE**：失业率，反映劳动力市场状况。
# - **DFF**：联邦基金有效利率，反映货币政策立场。
# - **T10Y2Y**：十年期美国国债收益率减去两年期收益率，反映收益率曲线形态。负值表示短期债券收益率高于长期
#   债券收益率，即收益率曲线倒挂；战后美国多数经济衰退之前都出现过这一现象。
# - **CPIAUCSL**：消费者价格指数，反映通胀。按照下文说明，使用其变化率而非指数水平。
#
# 四个指标的数量足够少，因此每个聚类都可以用一句话描述，这正是市场状态标签的用途。Notebook 后续会使用扩展
# 面板进行对照实验。

# %%
CORE_SERIES = ["unrate", "dff", "t10y2y", "cpiaucsl"]

missing = [c for c in CORE_SERIES if c not in macro_raw.columns]
if missing:
    raise ValueError(
        f"The FRED panel is missing {missing}, which the core model is built on. "
        "Re-run data/macro/download.py; data/macro/README.md lists what it fetches."
    )

# %% [markdown]
# <a id="from-daily-rows-to-a-monthly-panel"></a>
#
# ### 将日频数据整理为月度面板
#
# `group_by_dynamic` 将日频数据切分到各日历月中，`last()` 则选取每个月的最后一次观测。使用窗口右边界作为
# 标签，才能保证面板的时点正确：覆盖 1 月的窗口会标记为 2 月 1 日，因此该行只会包含 1 月观测，不会纳入
# 任何日期更晚的数据。
#
# 随后将该标签向前调整一天，使其落在该行所描述月份的最后一天。若不进行调整，Notebook 中的所有日期都会晚
# 一个月——包含 4 月失业率的行会显示为 5 月；图表坐标轴、打印日期以及传给教材构建流程的数组都会继承此错误。


# %%
def to_monthly(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """返回每个日历月的最后一次观测，并标记在其描述月份的末日。"""
    return (
        frame.select([DATE_COL, *columns])
        .sort(DATE_COL)
        .group_by_dynamic(DATE_COL, every="1mo", label="right")
        .agg([pl.col(c).last() for c in columns])
        .with_columns(pl.col(DATE_COL).dt.offset_by("-1d"))
    )


# %%
macro_monthly = (
    to_monthly(macro_raw, CORE_SERIES)
    .drop_nulls(subset=CORE_SERIES)
    .filter(pl.col(DATE_COL) >= PANEL_START)
)

print(f"Monthly rows: {macro_monthly.height}")
print(f"Covering {macro_monthly[DATE_COL].min():%Y-%m} to {macro_monthly[DATE_COL].max():%Y-%m}")

# %% [markdown]
# <a id="why-the-price-index-enters-as-a-rate-not-a-level"></a>
#
# ### 价格指数为何以变化率而非水平值进入模型
#
# 消费者价格指数在样本中几乎每个月都在上升。若按其水平进行聚类，早期月份会被分到一类，晚期月份则被分到
# 另一类，因为时间趋势是该列方差的最大来源；这样得到的划分描述的是日历时间，而非通胀。同比变化率会移除
# 趋势，保留读者通常所说的通胀：过去 12 个月价格上涨了多少。计算同比变化率需要丢弃面板最初 12 个月，因此
# 面板起始时间设为 `PANEL_START` 一年之后。
#
# 其余三个序列已经是变化率，无需进行上述处理。然后对四个序列统一标准化。它们虽然都以百分点为单位，取值
# 范围却不同：失业率在一个周期中可能变化数个百分点，而收益率利差的变化不足一个百分点；若不标准化，距离
# 计算就会主要受失业率主导。

# %%
macro_df = macro_monthly.select(CORE_SERIES).to_pandas()
macro_df.index = pd.DatetimeIndex(macro_monthly[DATE_COL].to_pandas())
macro_df["cpi_yoy"] = macro_df["cpiaucsl"].pct_change(MONTHS_PER_YEAR) * 100
macro_df = macro_df.drop(columns=["cpiaucsl"]).dropna()

macro_scaled = StandardScaler().fit_transform(macro_df)

PANEL_FIRST_YEAR = macro_df.index.min().year
PANEL_LAST_YEAR = macro_df.index.max().year
print(f"Clustering panel: {len(macro_df)} months, {PANEL_FIRST_YEAR} to {PANEL_LAST_YEAR}")

# %% [markdown]
# <a id="the-four-series-before-anything-is-fitted"></a>
#
# ### 拟合前的四个序列
#
# 下表以各自单位报告聚类面板中每个序列的分布。结合各序列的最小值和最大值解读四分位间距：政策利率涵盖了
# 从零利率下限到加息周期峰值的全部范围；失业率则集中在中位数附近，随后出现一次远高于常态的跃升。混合模型
# 即将划分的正是这些分布形态；失业率的极端变化也解释了为什么最终有一个聚类只包含很少的月份。

# %%
UNITS = {
    "unrate": "Unemployment rate (%)",
    "dff": "Fed funds rate (%)",
    "t10y2y": "10Y minus 2Y Treasury (percentage points)",
    "cpi_yoy": "CPI, change over 12 months (%)",
}
macro_df.rename(columns=UNITS).describe().T.style.format("{:.2f}")

# %% [markdown]
# <a id="fit-the-mixture"></a>
#
# ## 拟合混合模型
#
# 此处使用与 `factor_regimes` 相同的估计器：完整协方差高斯混合模型从不同初始值启动十次，并保留似然最高的
# 拟合结果。

# %%
gmm_core = GaussianMixture(
    n_components=N_REGIMES,
    covariance_type="full",
    random_state=SEED,
    n_init=10,
    reg_covar=1e-6,
)
gmm_core.fit(macro_scaled)
core_labels = gmm_core.predict(macro_scaled)
core_probabilities = gmm_core.predict_proba(macro_scaled)
core_silhouette = float(silhouette_score(macro_scaled, core_labels))

print(f"Core model silhouette: {core_silhouette:.3f}")

# %% [markdown]
# <a id="what-the-clusters-contain"></a>
#
# ### 各聚类包含哪些月份
#
# 混合模型返回的是数字标签。下表解释了这些标签的含义：以原始单位统计每个聚类所含月份中各指标的平均值。

# %%
cluster_means = macro_df.groupby(core_labels).mean()
cluster_means.index.name = "Cluster"
cluster_means.rename(columns=UNITS).style.format("{:.2f}")

# %% [markdown]
# <a id="naming-the-clusters"></a>
#
# ### 为聚类命名
#
# 聚类编号不等于市场状态名称；名称必须依据模型本身无法提供的信息确定。下方规则读取各聚类的指标均值，并按
# 固定顺序匹配第一个符合条件的描述。规则顺序和阈值都是针对 2002 年后的美国经济作出的判断，旨在使每个名称
# 符合读者预期：无论利率环境如何，失业率超过 10% 都属于危机；失业率高且政策利率处于下限时，属于危机后的
# 恢复期，而非危机本身；政策利率较高且收益率曲线趋平时，则属于加息周期。
#
# 规则中的每个分支未必都会触发。最终得到哪些名称取决于混合模型找到了哪些聚类；应查看下表了解本次拟合的
# 实际结果，而非规则理论上可能产生的所有结果。
#
# 将命名规则集中写在一处，是为了便于审视和讨论。不同读者可能会设置不同阈值，并对相同划分给出不同名称；
# 如实说明这一点很重要：聚类是估计得到的，名称则是人为赋予的。


# %%
def name_clusters(means: pd.DataFrame) -> dict[int, str]:
    """根据各聚类的指标均值，为其赋予经济含义描述。"""
    names: dict[int, str] = {}
    for cluster in means.index:
        row = means.loc[cluster]
        if row["unrate"] > 10:
            names[cluster] = "Crisis"
        elif row["unrate"] > 6 and row["dff"] < 0.5:
            names[cluster] = "Recovery"
        elif row["dff"] > 3 and row["t10y2y"] < 0.5:
            names[cluster] = "Tightening"
        elif row["cpi_yoy"] > 4:
            names[cluster] = "Inflation"
        elif row["unrate"] < 5 and row["dff"] < 2:
            names[cluster] = "Expansion"
        else:
            names[cluster] = "Transition"
    return names


# %%
cluster_names = name_clusters(cluster_means)
if len(set(cluster_names.values())) != len(cluster_names):
    raise ValueError(f"Two clusters received the same name: {cluster_names}")

regime_name = pd.Series(
    [cluster_names[label] for label in core_labels], index=macro_df.index, name="regime"
)
ordered_names = [cluster_names[cluster] for cluster in cluster_means.index]
pd.DataFrame(
    {"Name": ordered_names, "Months": regime_name.value_counts()[ordered_names].to_numpy()},
    index=cluster_means.index,
)

# %% [markdown]
# <a id="do-the-regimes-correspond-to-anything-the-market-did"></a>
#
# ## 市场状态是否对应市场实际表现？
#
# 聚类过程完全没有使用市场数据。如果这四组捕捉到的是真实经济状况，而不是对四维点云的任意切分，那么股票
# 收益在不同组内就应表现不同，而且差异方向应符合经济推理。
#
# 将 S&P 500 日频序列重采样为月末收盘价，再按日期与宏观面板连接。两者现在都标记为所描述月份的最后一天，
# 因此能够精确连接，每行宏观数据都对应其反映经济状况月份的收盘价。

# %%
sp500 = load_sp500_index().to_pandas()
sp500[DATE_COL] = pd.to_datetime(sp500[DATE_COL])
sp500 = sp500.set_index(DATE_COL)

sp500_monthly = sp500["close"].resample("ME").last().to_frame()
sp500_monthly["returns"] = sp500_monthly["close"].pct_change()

aligned = sp500_monthly.reindex(macro_df.index)
if aligned["close"].isna().any():
    raise ValueError("A macro month found no S&P 500 close on the same month-end")

print(f"Aligned {len(aligned)} months of S&P 500 closes to the macro panel")

# %% [markdown]
# <a id="two-statistics-per-regime-and-what-each-one-is"></a>
#
# ### 每种市场状态的两项统计量及其含义
#
# **年化波动率**是某一市场状态所含月份的月收益标准差乘以 12 的平方根。它只描述该状态中的月份，不代表其他内容。
#
# **最大回撤**的计算方式不同，这一区别十分重要。先按照日历顺序，在完整指数序列中计算滚动历史峰值，再衡量
# 每个月相对于该峰值的跌幅；每种市场状态报告的数值，是该状态某个月份出现的最大跌幅。因此，它表示市场处于
# 该状态时指数曾到达的最低点，而非只在该状态期间持仓的投资组合回撤。最深回撤落在哪种状态，反映的是指数
# 触底时所处的环境；这才是表格中值得关注的信息。

# %%
aligned["regime"] = regime_name.to_numpy()
aligned["drawdown"] = aligned["close"] / aligned["close"].cummax() - 1

regime_stats = aligned.groupby("regime").agg(
    months=("returns", "count"),
    monthly_std=("returns", "std"),
    worst_drawdown=("drawdown", "min"),
)
regime_stats["annual_vol"] = regime_stats["monthly_std"] * np.sqrt(MONTHS_PER_YEAR) * 100
regime_stats["max_dd_pct"] = -regime_stats["worst_drawdown"] * 100
regime_stats = regime_stats.sort_values("annual_vol")
regime_order = regime_stats.index.tolist()

regime_stats[["months", "annual_vol", "max_dd_pct"]].rename(
    columns={
        "months": "Months",
        "annual_vol": "Annualized volatility (%)",
        "max_dd_pct": "Deepest index drawdown reached (%)",
    }
).style.format(
    {"Annualized volatility (%)": "{:.1f}", "Deepest index drawdown reached (%)": "{:.1f}"}
)

# %% [markdown]
# <a id="the-regime-panel"></a>
#
# ### 市场状态面板
#
# 每种状态占一行，并按所含月份的波动率排序。左侧面板展示各状态的出现时间，并标出三个有明确日期的事件；
# 右侧两个面板展示上方的统计量，因此可以结合色带模式解读柱形图顺序。本面板对应书中图 1.6。

# %%
EVENTS = {2008: "Global financial crisis", 2020: "COVID-19", 2022: "Inflation"}
REGIME_SHADES = [COLORS["recede"], COLORS["copper"], COLORS["amber"], COLORS["blue"]]


# %%
def year_ticks(dates: pd.DatetimeIndex, every: int) -> tuple[list[int], list[str]]:
    """返回每隔 *every* 年第一个月份的刻度位置和标签。"""
    years = dates.year.tolist()
    ticks = [j for j, y in enumerate(years) if y % every == 0 and (j == 0 or years[j - 1] != y)]
    return ticks, [str(years[j]) for j in ticks]


# %%
def draw_regime_row(ax, occupied: np.ndarray, colour: str, label: str) -> None:
    """在一整行中为市场状态生效的月份着色。"""
    for j in np.flatnonzero(occupied):
        ax.axvspan(j, j + 1, color=colour)
    ax.set_xlim(0, len(occupied))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha="right", va="center")


# %%
def draw_stat_bar(ax, value: float, colour: str, limit: float, heading: str | None) -> None:
    """绘制一根水平柱形，并在末端标注数值。"""
    ax.barh([0], [value], color=colour, height=0.6)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.text(value + limit * 0.02, 0, f"{value:.0f}%", ha="left", va="center", fontsize=8)
    if heading:
        ax.set_title(heading, fontsize=8)


# %%
def mark_events(ax, dates: pd.DatetimeIndex, label_them: bool) -> None:
    """在每个有日期事件对应的首月绘制参考线，并在顶行添加标签。"""
    for event_year, event_label in EVENTS.items():
        position = next((j for j, y in enumerate(dates.year) if y == event_year), None)
        if position is None:
            continue
        ax.axvline(x=position, color=COLORS["neutral"], alpha=0.35, linewidth=0.8)
        if label_them:
            ax.annotate(
                event_label,
                xy=(position, 1.3),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=6,
                color=COLORS["neutral"],
            )


# %%
def draw_panel_row(fig, grid, i: int, regime: str, first: bool, last: bool) -> None:
    """绘制一种市场状态的时间线行及其两项统计柱形。"""
    shade = REGIME_SHADES[i]
    ax_band = fig.add_subplot(grid[i, 0])
    draw_regime_row(ax_band, regime_name.to_numpy() == regime, shade, regime)
    mark_events(ax_band, macro_df.index, label_them=first)
    if last:
        ax_band.set_xticks(ticks)
        ax_band.set_xticklabels(tick_labels, fontsize=7)
        ax_band.set_xlabel("Year")
    else:
        ax_band.set_xticks([])

    stats = regime_stats.loc[regime]
    heading = ("Annualized\nvolatility", "Deepest index\ndrawdown") if first else (None, None)
    draw_stat_bar(fig.add_subplot(grid[i, 1]), stats["annual_vol"], shade, 25, heading[0])
    draw_stat_bar(fig.add_subplot(grid[i, 2]), stats["max_dd_pct"], shade, 70, heading[1])


# %%
ticks, tick_labels = year_ticks(macro_df.index, every=4)
n_rows = len(regime_order)

fig = plt.figure(figsize=(style.PAGE_WIDTH, 0.85 * n_rows + 1.4))
grid = GridSpec(n_rows, 3, figure=fig, width_ratios=[3.5, 1, 1], wspace=0.15, hspace=0.15)

for i, regime in enumerate(regime_order):
    draw_panel_row(fig, grid, i, regime, first=(i == 0), last=(i == n_rows - 1))

fig.suptitle(
    "Ordering the macro regimes by volatility does not order them by drawdown",
    fontsize=10,
    ha="left",
    x=0.02,
)
fig.text(
    0.5,
    0.0,
    "Regimes from unemployment, the fed funds rate, the 10Y-2Y spread and 12-month CPI change",
    ha="center",
    fontsize=7,
    color=COLORS["neutral"],
)
style.show_with_alt(
    fig,
    "Four stacked timeline rows, one per regime, beside two columns of horizontal bars for "
    "annualized volatility and the deepest index drawdown. The volatility bars grow "
    "steadily down the rows while the drawdown bars do not follow the same order.",
)

# %% [markdown]
# <a id="reading-the-panel-honestly"></a>
#
# ### 如实解读面板
#
# 面板按波动率排序，因此波动率排序本身单调是构造所致，并不能说明其他问题。真正有信息量的是回撤列，因为
# 没有任何因素强制回撤顺序与波动率一致，而实际结果也并不一致。

# %%
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


def rank_by_volatility(regime: str) -> str:
    """某个状态在面板绘图所采用的波动率排序中的位置。"""
    return ORDINALS[regime_order.index(regime)]


calmest_regime = str(regime_stats["annual_vol"].idxmin())
loudest_regime = str(regime_stats["annual_vol"].idxmax())
vol_spread = float(regime_stats["annual_vol"].max() - regime_stats["annual_vol"].min())
deepest_month = aligned["drawdown"].idxmin()
deepest_regime = str(aligned.loc[deepest_month, "regime"])
shallowest_regime = str(regime_stats["max_dd_pct"].idxmin())
display(
    Markdown(
        f"Annualized volatility runs from **{calmest_regime}** to **{loudest_regime}**, a "
        f"span of **{vol_spread:.0f} percentage points**. The deepest decline of the whole "
        f"panel, **{regime_stats['max_dd_pct'].max():.0f}%**, falls in "
        f"**{deepest_month:%B %Y}**, which the naming rule calls **{deepest_regime}** - the "
        f"**{rank_by_volatility(deepest_regime)}** of the four by volatility. The shallowest "
        f"decline belongs to **{shallowest_regime}**, the "
        f"**{rank_by_volatility(shallowest_regime)}**."
    )
)

# %% [markdown]
# 波动率排序具有经济含义：加息周期对应市场平静、政策利率较高的环境；而物价水平或失业率异常的两种状态波动率
# 较高。这部分检验通过了；聚类过程本身并未强制产生这种结果，因为拟合时没有读取任何收益数据。
#
# 回撤列揭示了检验的另一面：它并未遵循波动率排序。持有最深跌幅的市场状态，被规则命名为危机后的恢复期，
# 其特征是失业率较高、政策利率处于下限。这种组合正是央行应对市场崩盘时形成的，因此标签会在危机发生后才
# 出现，而非提前预警。风险报告最希望得到预警的状态，恰恰是该模型只能在损失发生后才能确认的状态。
#
# 这说明了宏观市场状态指标的用途，而其局限也由输入数据决定。失业率按月统计、次月发布；政策利率则会响应
# 市场已经反映的经济状况。由这些指标构造的标签描述的是投资组合所处环境。第 1.4 节主张的正是这一用途：
# 将已识别环境连接到预先定义的风险操作，而不是将其解读为预测。

# %% [markdown]
# <a id="how-much-of-this-partition-would-survive-a-small-change"></a>
#
# ### 轻微改动后，这种划分还能保留多少？
#
# 上述内容都基于一次模型拟合。在写下结论之前，应先确认其中多少来自数据本身，多少只是本次运行的特性。
#
# 这里采用两种扰动方式，均不会改变数据本身的含义。第一种是改变随机初始值重新拟合；由于期望最大化算法会
# 收敛到局部最优解，混合模型可能因此给出不同结果。第二种是删除面板最初的几个月份。这类起始日期选择通常
# 只会做一次、之后不再调整；它反映的是数据覆盖范围判断，而非测量结果。
#
# 使用**调整兰德指数**衡量两个划分的一致性：统计两种划分都将同一对月份归为一组或分开的比例，并进行缩放，
# 使随机重新标记的分数为 0、完全一致的划分分数为 1。该指数不受聚类编号顺序影响，因此适用于此处。


# %%
def refit(data: np.ndarray, seed: int) -> np.ndarray:
    """从一个随机初始值开始，在 *data* 上拟合核心混合模型并返回标签。"""
    return (
        GaussianMixture(
            n_components=N_REGIMES,
            covariance_type="full",
            random_state=seed,
            n_init=10,
            reg_covar=1e-6,
        )
        .fit(data)
        .predict(data)
    )


# %%
perturbations = []
for seed in (0, 7, 123, 2024):
    labels = refit(macro_scaled, seed)
    perturbations.append(
        {
            "Change": f"random start {seed}",
            "Agreement with the fit above": adjusted_rand_score(core_labels, labels),
            "Silhouette": silhouette_score(macro_scaled, labels),
            "Smallest cluster (months)": int(np.bincount(labels).min()),
        }
    )
for dropped in (1, 3, 6, 12):
    labels = refit(macro_scaled[dropped:], SEED)
    perturbations.append(
        {
            "Change": f"drop first {dropped} months",
            "Agreement with the fit above": adjusted_rand_score(core_labels[dropped:], labels),
            "Silhouette": silhouette_score(macro_scaled[dropped:], labels),
            "Smallest cluster (months)": int(np.bincount(labels).min()),
        }
    )
stability = pd.DataFrame(perturbations).set_index("Change")
stability.style.format({"Agreement with the fit above": "{:.2f}", "Silhouette": "{:.3f}"})

# %%
worst_agreement = float(stability["Agreement with the fit above"].min())
smallest_ever = int(stability["Smallest cluster (months)"].min())
display(
    Markdown(
        f"The least agreement any perturbation reaches is **{worst_agreement:.2f}**, and the "
        f"smallest cluster any of them produces holds **{smallest_ever} months** against "
        f"**{int(np.bincount(core_labels).min())}** in the fit above."
    )
)

# %% [markdown]
# 这些划分都没有错。它们是在数据无法区分的初始条件下，对同一个问题作出的回答；但它们对相当一部分月份的
# 归属意见不同。有些划分还会拆出一个很小的聚类，导致命名规则进入不同分支；因此，同一面板会得到另一组市场
# 状态名称。
#
# 正确做法不是挑选名称看起来最合理的拟合结果，而是说明拟合对象、样本窗口和初始条件，并将扰动表与主结果
# 并列展示，让读者判断结论中有多少是稳健的。若下游分析对这种程度的分歧很敏感，那么无论图表看起来如何，
# 本模型都不足以支撑该分析。
#
# 本表汇总了本章的核心论点。模型本身很普通，只需几行代码即可拟合；让结果从轶事变得可用的，是后续检验，
# 以及即使检验结果不理想，也如实报告的纪律。

# %% [markdown]
# <a id="figure-16-inputs"></a>
#
# ### 图 1.6 的输入数据
#
# 书中版本的图 1.6 由教材代码库中的
# `book/01_process_is_edge/figures/scripts/generate_figure_1_6_macro_regimes_volatility.py` 绘制。该脚本会
# 读取下方写出的数组，而非重新拟合聚类模型。

# %%
ARTIFACT_DIR = OUTPUT_DIR / "figure_1_6"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    ARTIFACT_DIR / "inputs.npz",
    dates=macro_df.index.astype("datetime64[ns]").astype("int64"),
    macro_labels=np.asarray(core_labels, dtype=np.int64),
    regime_order=np.asarray(regime_order, dtype=object),
    raw_regime_for_order=np.asarray(
        [next(c for c, name in cluster_names.items() if name == regime) for regime in regime_order],
        dtype=np.int64,
    ),
    annual_vol=regime_stats.loc[regime_order, "annual_vol"].to_numpy(dtype=float),
    max_dd_pct=regime_stats.loc[regime_order, "max_dd_pct"].to_numpy(dtype=float),
    event_years=np.asarray(list(EVENTS), dtype=np.int64),
    event_labels=np.asarray(list(EVENTS.values()), dtype=object),
    start_year=np.int64(PANEL_FIRST_YEAR),
    end_year=np.int64(PANEL_LAST_YEAR),
)

# %% [markdown]
# <a id="how-the-four-indicators-move-together"></a>
#
# ## 四项指标如何共同变化
#
# 基于四个相关输入进行聚类，并不等于在四个独立方向上聚类，因此在扩展面板中进一步考察更多变量前，应先查看
# 它们之间的相关性。图中只绘制了矩阵的一侧，因为相关矩阵对称，另一半没有额外信息。颜色范围固定为相关系数
# 的完整取值范围，因此此处的颜色含义与其他相关性图一致。本图也收录在教材中。

# %%
correlations = macro_df.rename(columns=UNITS).corr()

fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])
sns.heatmap(
    correlations,
    mask=style.upper_triangle_mask(correlations),
    annot=True,
    fmt=".2f",
    cmap=style.ml4t_diverging(),
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.7, "label": "Correlation"},
    ax=ax,
)
ax.set_xlabel("")
ax.set_ylabel("")
style.add_message_title(
    ax,
    "No pair of the four indicators is close to independent",
    subtitle="Pearson correlation over the clustering panel",
)
style.show_with_alt(
    fig,
    "A lower-triangular correlation heatmap of four macro indicators on a red-to-blue scale "
    "fixed between minus one and one. The unemployment rate and the yield spread are "
    "strongly positive, the fed funds rate is strongly negative against the yield spread, "
    "and inflation is moderately negative against unemployment.",
)

# %% [markdown]
# 失业率与收益率利差同向变动，联邦基金利率则与利差反向变动。这是同一机制的两个侧面：劳动力市场走弱时，
# 美联储会下调短期利率，压低收益率曲线前端并扩大利差；经济过热时，美联储会提高短期利率，使曲线趋平甚至倒挂。
# 在四项指标中，通胀与其他指标的关联最弱，但仍非独立。
#
# 这正是联合聚类而非逐个序列设阈值的理由。任一指标都包含与相邻指标相同的信息，并叠加自身噪声；联合模型
# 同时读取四项指标的位置，因此能够区分加息周期与经济复苏，即使两者都伴随着异常的短期利率。

# %% [markdown]
# <a id="the-counter-experiment-every-series-in-the-panel"></a>
#
# ## 对照实验：使用面板中的全部序列
#
# 核心模型使用了四个根据经济含义挑选的序列。一个显而易见的问题是，加入文件中的其他序列是否会更好；最直接
# 的回答方式，就是对全部序列拟合同样的混合模型，并比较其分离度分数。
#
# 本节就是为了揭示这种比较中的陷阱。扩展面板除覆盖率筛选外，没有经过任何判断；这恰恰是构建此类面板的常见方式。

# %%
value_columns = [c for c in macro_raw.columns if c != DATE_COL]
monthly_full = to_monthly(macro_raw, value_columns).filter(pl.col(DATE_COL) >= PANEL_START)

missing_share = {
    column: monthly_full.select(pl.col(column).is_null().sum()).item() / monthly_full.height
    for column in value_columns
}
kept_columns = [c for c, share in missing_share.items() if share <= MAX_MISSING_SHARE]

extended_pl = monthly_full.select([DATE_COL, *kept_columns]).drop_nulls()
extended_df = extended_pl.select(kept_columns).to_pandas()
extended_df.index = pd.DatetimeIndex(extended_pl[DATE_COL].to_pandas())

# 让两个模型使用相同月份。若不做对齐，两个面板的起始月份会相差一个月：核心面板因计算同比变化率而等待十二
# 个月，扩展面板则要等待美联储资产负债表数据开始发布。这样下方所有比较都会受到样本窗口差异的影响。
extended_df = extended_df.loc[extended_df.index.intersection(macro_df.index)].apply(scale)
if not extended_df.index.equals(macro_df.index):
    raise ValueError("The extended panel does not cover the same months as the core panel")

display(
    Markdown(
        f"The coverage filter keeps **{len(kept_columns)} of {len(value_columns)}** series, "
        f"and holding them to the core panel's months leaves **{len(extended_df)} months** "
        "across both models."
    )
)

# %% [markdown]
# <a id="what-the-filter-let-through"></a>
#
# ### 筛选后保留了什么
#
# 这一组装过程并未检查各列的含义，而 Notebook 顶部的元数据表则说明了哪些列被保留：期限从一年到三十年的
# 美国国债收益率，它们的走势几乎像同一条序列；一列由十年期收益率减去两年期收益率计算得到，而这正是面板
# 中已有序列的定义；按季度发布的名义 GDP 和实际 GDP，因此各自每三个月重复一次；以及作为水平值输入的三个
# 价格指数，而核心面板已拒绝对其中一个指数采用这种处理方式。
#
# 其中两项无需查看元数据即可核验。内容相同的列在整个面板中没有任何差异；按季度发布并向前填充到月度网格的
# 序列，在三个月中的两个月与前一个月完全相同。


# %%
def duplicate_pairs(frame: pd.DataFrame, tolerance: float = 1e-9) -> list[tuple[str, str]]:
    """返回标准化后差异不超过 *tolerance* 的序列列对。"""
    columns = list(frame.columns)
    return [
        (a, b)
        for i, a in enumerate(columns)
        for b in columns[i + 1 :]
        if float((frame[a] - frame[b]).abs().max()) < tolerance
    ]


# %%
duplicates = duplicate_pairs(extended_df)
carried_forward = (extended_df.diff() == 0).mean().sort_values(ascending=False)
stalest = str(carried_forward.index[0])
display(
    Markdown(
        f"Comparing every pair of columns finds **{len(duplicates)}** holding the same "
        f"standardized series: {', '.join(f'`{a}` and `{b}`' for a, b in duplicates) or 'none'}. "
        f"The column that repeats itself most is `{stalest}`, unchanged from the month before "
        f"in **{carried_forward.iloc[0]:.0%}** of the panel."
    )
)

# %% [markdown]
# <a id="the-series-drawn"></a>
#
# ### 绘制各序列
#
# 将每个保留列标准化后绘制在共用坐标轴上。小图阵列关注的是各面板的形态，而非数值水平：有多少条线其实相同？

# %%
n_columns = 5
n_rows_grid = int(np.ceil(len(extended_df.columns) / n_columns))
fig, axes = plt.subplots(
    n_rows_grid,
    n_columns,
    figsize=(style.PAGE_WIDTH, 0.85 * n_rows_grid + 0.6),
    sharex=True,
    sharey=True,
)
for ax, column in zip(axes.flat, extended_df.columns):
    ax.plot(extended_df.index, extended_df[column], color=COLORS["blue"], linewidth=0.7)
    ax.set_title(column, fontsize=6)
    ax.tick_params(labelsize=5)
for ax in axes.flat[len(extended_df.columns) :]:
    ax.set_visible(False)

fig.suptitle(
    "Slow trends dominate the panel; only the VIX and claims spike",
    fontsize=10,
    ha="left",
    x=0.02,
)
style.show_with_alt(
    fig,
    "A grid of small standardized time-series panels sharing their axes. Several rise "
    "steadily from one end of the window to the other, the Treasury yields move together "
    "in broad waves, and only the VIX and initial jobless claims show sharp isolated "
    "spikes against an otherwise flat line.",
)

# %% [markdown]
# <a id="how-much-independent-variation-is-left"></a>
#
# ### 还剩多少独立变化
#
# 主成分分析为图中展示的冗余提供了量化结果。每个主成分都指向剩余方差最大的方向；累计占比则说明前几个方向
# 能解释面板总变化量的多少。

# %%
pca = PCA(n_components=min(10, extended_df.shape[1]))
reduced = pca.fit_transform(extended_df)

explained = pd.DataFrame(
    {
        "Component": [f"PC{i + 1}" for i in range(pca.n_components_)],
        "Share of variance": pca.explained_variance_ratio_,
        "Cumulative": np.cumsum(pca.explained_variance_ratio_),
    }
).set_index("Component")
explained.style.format("{:.1%}")

# %%
two_component_share = float(explained["Cumulative"].iloc[1])
display(
    Markdown(
        f"Two directions account for **{two_component_share:.0%}** of the variance across "
        f"**{extended_df.shape[1]} columns**."
    )
)

# %% [markdown]
# <a id="which-columns-each-direction-is-made-of"></a>
#
# ### 各个方向由哪些列构成
#
# 方差占比表示某个方向携带了多少变化；载荷则说明该方向具体代表什么。下方每列按绝对权重从大到小列出该主成分
# 中权重最大的四个序列。

# %%
loadings = pd.DataFrame(pca.components_.T, index=extended_df.columns, columns=explained.index)
pd.DataFrame(
    {
        component: loadings[component].abs().sort_values(ascending=False).index[:4].tolist()
        for component in explained.index[:4]
    },
    index=[f"Heaviest {i + 1}" for i in range(4)],
)

# %% [markdown]
# 第一主成分对应小图中展示的趋势，第二主成分对应美国国债收益率曲线长端的水平；二者都不是市场状态。经济
# 环境发生变化时会变动的序列——VIX 和首次申请失业救济人数——直到第三和第四主成分才出现，且两者合计解释
# 的方差比例很低。因此，在此面板上拟合的混合模型主要依据某个月在样本中的时间位置进行划分；下方的状态期
# 计数会展示这一点。

# %% [markdown]
# <a id="fit-the-same-models-to-the-extended-panel"></a>
#
# ## 在扩展面板上拟合相同模型
#
# 在扩展面板上拟合高斯混合模型和 k-means，二者使用与核心模型相同的聚类数量；此外，还在前十个主成分上拟合
# 一个混合模型，以检验减少冗余后结果是否改变。

# %%
gmm_extended = GaussianMixture(
    n_components=N_REGIMES, covariance_type="full", random_state=SEED, n_init=10, reg_covar=1e-6
).fit(extended_df)
extended_labels = gmm_extended.predict(extended_df)
extended_probabilities = gmm_extended.predict_proba(extended_df)

kmeans_labels = KMeans(n_clusters=N_REGIMES, random_state=SEED, n_init=10).fit_predict(extended_df)

gmm_pca = GaussianMixture(
    n_components=N_REGIMES, covariance_type="full", random_state=SEED, n_init=10, reg_covar=1e-6
).fit(reduced)
pca_labels = gmm_pca.predict(reduced)

comparison = pd.DataFrame(
    {
        "Model": [
            f"Core, {len(CORE_SERIES)} chosen series",
            f"Extended, {extended_df.shape[1]} series",
            "Extended, 10 principal components",
            f"Extended, {extended_df.shape[1]} series, k-means",
        ],
        "Silhouette": [
            core_silhouette,
            silhouette_score(extended_df, extended_labels),
            silhouette_score(reduced, pca_labels),
            silhouette_score(extended_df, kmeans_labels),
        ],
    }
).set_index("Model")
comparison.style.format("{:.3f}")

# %% [markdown]
# <a id="the-score-says-the-extended-panel-is-better-look-at-what-it-bought"></a>
#
# ### 分数显示扩展面板更好，但需要看它带来了什么
#
# **状态期**是连续多个具有相同标签月份所构成的最长区间。统计状态期数量，可以区分两类模型：一类恢复了
# 反复出现的经济环境，另一类则把样本切成连续区块。若某种环境会反复出现，就会形成多个状态期，并再次回到
# 先前的标签；按时间顺序切分的模型则只会产生与聚类数量相等的状态期，之后也不会返回任何状态。


# %%
def episode_count(labels: np.ndarray) -> int:
    """统计连续月份标签相同的最长区间数量。"""
    return int(np.sum(np.diff(labels) != 0)) + 1


def revisited_clusters(labels: np.ndarray) -> int:
    """统计模型离开某个聚类后又重新返回该聚类的数量。"""
    starts = [labels[0], *labels[1:][np.diff(labels) != 0]]
    return sum(1 for cluster in set(starts) if starts.count(cluster) > 1)


episodes = pd.DataFrame(
    {
        "Model": [
            f"Core, {len(CORE_SERIES)} chosen series",
            f"Extended, {extended_df.shape[1]} series",
        ],
        "Clusters": [N_REGIMES, N_REGIMES],
        "Episodes": [episode_count(core_labels), episode_count(extended_labels)],
        "Clusters revisited": [
            revisited_clusters(core_labels),
            revisited_clusters(extended_labels),
        ],
    }
).set_index("Model")
episodes

# %%
extended_episodes = episode_count(extended_labels)
core_episodes = episode_count(core_labels)
display(
    Markdown(
        f"The extended model splits {len(extended_df)} months into **{extended_episodes} "
        f"episodes** from **{N_REGIMES} clusters**, returning to "
        f"**{revisited_clusters(extended_labels)}** of them, against "
        f"**{core_episodes} episodes** and "
        f"**{revisited_clusters(core_labels)}** revisited for the core model."
    )
)

# %% [markdown]
# 如果某模型的状态期数量与聚类数量相同，且从未重新访问任何聚类，就说明它将每个月都分配到相邻月份所属的
# 聚类，并且再也没有返回之前离开的环境；换言之，它按时间把日历切成了连续时期。核心模型会重新回到先前状态，
# 因此能够将 2008 年和 2020 年的危机后时期视为相同环境。扩展面板中的趋势水平值——三个价格指数、两个 GDP
# 序列、货币供应量和就业人数——造成了上述时间切分，这正是核心面板通过使用变化率而非水平值所避免的问题。
# 轮廓系数却会奖励这种划分，因为趋势面板中的连续时期在用于计算距离的空间里彼此相距很远。
#
# 这一教训并不限于本数据集。分离度分数回答的是“这些组彼此相距多远”，而市场状态模型需要回答“下次类似
# 环境出现时，这个标签能否提供有用信息”。两种问题的答案并不必然相同；在未经判断就组装的面板上，它们之间
# 的差异尤其明显。

# %% [markdown]
# <a id="the-two-partitions-drawn"></a>
#
# ### 绘制两种划分
#
# 在相同月份上展示两个混合模型的聚类归属概率。颜色越深，表示模型越确信该月份属于相应聚类。


# %%
def plot_assignment_heatmap(probabilities: np.ndarray, dates: pd.DatetimeIndex, claim: str) -> None:
    """以热力图展示每个月的聚类归属概率。"""
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_wide"])
    image = ax.imshow(probabilities.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    positions, labels = year_ticks(dates, every=4)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(probabilities.shape[1]))
    ax.set_yticklabels([f"Cluster {i}" for i in range(probabilities.shape[1])])
    ax.set_xlabel("Year")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Assignment probability")
    style.add_message_title(ax, claim)
    style.show_with_alt(
        fig,
        "A heatmap with one row per cluster and one column per month, shaded by assignment "
        "probability.",
    )


# %%
plot_assignment_heatmap(
    core_probabilities, macro_df.index, "The core model returns to conditions it has seen before"
)

# %%
plot_assignment_heatmap(
    extended_probabilities, extended_df.index, "The extended model never returns to a cluster"
)

# %% [markdown]
# <a id="clustering-the-indicators-rather-than-the-months"></a>
#
# ## 对指标聚类，而非对月份聚类
#
# 到目前为止，所有聚类都是按月份分组。同一套方法也可用于对列分组，从而回答另一个问题：哪些指标包含相同的
# 信息？Ward 连接法通过反复合并两个能使组内方差增量最小的组来建立树状图。
#
# **共表型相关系数**衡量树状图保留原始距离关系的程度。对每一对对象，它读取树中首次将二者合并时的高度，
# 并计算这些高度与原始成对距离之间的相关性。分数接近 1，表示树状图能忠实概括距离矩阵；分数较低，则说明
# 树状图强加了数据本身并不具有的层次结构。
#
# 下方会构造两棵树，分别回答不同问题，因此它们的共表型相关系数不能互换。第一棵树按列聚类，对应图中的区块
# 结构；第二棵树则按月份聚类。

# %%
column_distances = pdist(extended_df.T)
column_linkage = linkage(column_distances, method="ward")
column_cophenetic, _ = cophenet(column_linkage, column_distances)

month_distances = pdist(extended_df)
month_linkage = linkage(month_distances, method="ward")
month_cophenetic, _ = cophenet(month_linkage, month_distances)

display(
    Markdown(
        f"Cophenetic correlation is **{column_cophenetic:.2f}** for the tree over the "
        f"indicators and **{month_cophenetic:.2f}** for the tree over the months, against a "
        f"conventional bar of {MIN_COPHENETIC}."
    )
)

# %%
fig, ax = plt.subplots(figsize=style.FIGSIZE["single_tall"])
dendrogram(
    column_linkage,
    labels=extended_df.columns.tolist(),
    orientation="right",
    ax=ax,
    color_threshold=0,
    link_color_func=lambda _: COLORS["neutral"],
)
ax.set_xlabel("Ward linkage distance")
ax.tick_params(axis="y", labelsize=6)
style.add_message_title(
    ax,
    "The two names for the same spread merge first, at zero distance",
    subtitle="Ward linkage over the standardized indicator columns",
)
style.show_with_alt(
    fig,
    "A horizontal dendrogram of the panel's columns. One pair joins at the left edge with "
    "no visible branch length; the Treasury maturities and the trending level series form "
    "two further groups, and the VIX and initial claims stand apart until the last merge.",
)

# %%
first_merge_distance = float(column_linkage[0, 2])
merged_first = [extended_df.columns[int(i)] for i in column_linkage[0, :2]]
display(
    Markdown(
        f"The first merge the tree makes is `{merged_first[0]}` with `{merged_first[1]}`, at "
        f"a distance of **{first_merge_distance:.1e}**."
    )
)

# %% [markdown]
# 距离为零的合并表示两列完全相同，树状图会最先找到它。除此之外，面板还呈现出读者可以识别的分组：只有趋势
# 的序列、短期和中期国债收益率、与失业率相邻的收益率曲线形态序列，以及最后在最大距离处才合并的 VIX 和首次
# 申请失业救济人数。最后这对是面板中唯一能以危机发生速度变化的序列，因此主成分分析将它们排在第三和第四位；
# 前两个主成分则被趋势和长期利率水平占据。
#
# 这棵树并不会替我们选择面板。它只能指出哪些列互相重复；重复列中该保留哪一列，需要依据数据本身无法提供
# 的信息作出判断——列的经济含义，以及该数据是否能在决策时及时发布。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **选用水平值还是变化率是首要决策，而非预处理细节。** 将有趋势的列用于聚类，会让经过的时间成为方差的
#   主导方向，最终得到的划分只是在日历时期上贴了经济名称。
# - **分离度分数不等于验证。** 轮廓系数回答的是各组在拟合空间中相距多远；各组是否具有实际含义则是另一个问题。
#   统计状态期数量——模型是否会重新返回某个聚类？——是检验这一点的简便方法。
# - **序列更多不代表信息更多。** 九个国债期限、重复存储的利差以及两种 GDP 指标，最终只构成少数几个信息方向；
#   主成分和连接树都会直接展示这一点。
# - **为聚类赋予名称是一种判断。** 混合模型只提供划分；此处每个经济名称都来自手工编写的阈值规则。更换规则，
#   同一划分就会得到不同名称。
# - **使用模型从未见过的数据验证市场状态模型。** 这些状态未使用任何市场数据拟合，因此股票波动率和回撤构成
#   独立检验。部分结果通过：波动率排序具有经济含义；但回撤检验未通过，最大回撤出现在已开始发生的危机所
# 对应的状态中。
# - **写出结论前先扰动拟合。** 更换随机初始值，或将样本缩短三个月，都可能改变划分，并使命名规则给出不同名称。
#   应将扰动结果与主结果一并报告；若扰动表推翻了某种叙述，该叙述就没有得到数据支持。
#
# **已知局限。** FRED 提供修订后的数据，因此此处没有任何数值是在其对应日期实际可得的。混合模型没有状态转移
# 结构，也没有时间概念，不会倾向于让某个月保留相邻月份的标签；这里的长状态期来自指标变化缓慢，而非模型
# 本身的机制。面板从 2002 年开始，只包含一次严重衰退、一次疫情和一次通胀事件；每种环境重复次数太少，无法
# 判断其复发频率，这也是扰动表中不稳定性的直接原因。命名规则的阈值是针对 2002 年后的美国经济设置的，不
# 适用于其他国家或其他时期。
#
# **下一节**：第 1 章最后将讨论研究流程需要具备哪些条件，才能适应此类变化。第 6 章起会介绍滚动前推估计，
# 它能将描述性的市场状态标签转化为策略可采取行动的信号。
