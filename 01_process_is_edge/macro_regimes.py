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
# # 基于宏观指标的市场状态识别
#
# **第 1 章 · §1.4 市场状态：变化才是常态**
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 使用 FRED 宏观经济指标进行无监督市场状态识别，并结合 S&P 500 的波动率和回撤
# 检验聚类结果。
#
# ## 学习目标
#
# - 使用 GMM、K-Means 和层次聚类处理月度宏观指标。
# - 根据股票已实现波动率与回撤检验宏观状态划分。
# - 比较四指标核心模型与扩展 FRED 指标面板。
# - 在聚类前使用 PCA 预处理过滤噪声。
#
# ## 对应章节
#
# 第 1 章 §1.4“市场状态：变化才是常态”。本 notebook 延续 `factor_regimes.py`，
# 把分析对象改为宏观状态，并生成书中的图 1.6。
#
# ## 前置知识与数据
#
# - 熟悉月度时间序列重采样与标准化。
# - 了解混合模型、K-Means 与树状图的基本概念。
# - 已通过 `data/macro/` 和 `data/equities/sp500/` 中的 loader 准备好 FRED 指标面板
#   与 S&P 500 日频序列。
#
# ## 分析结构
#
# 1. **核心分析（4 个指标）**：UNRATE、DFF、T10Y2Y，以及由 CPIAUCSL 计算的 CPI 同比。
# 2. **扩展分析**：对覆盖率筛选后的完整 FRED 面板建模，获得信息更丰富但噪声也更高的
#    经济状态视图。
# 3. **模型比较**：比较核心模型、扩展模型与 PCA 降维模型的轮廓系数。
#
# ## 核心结论
#
# 宏观状态与不同的*波动率*环境有较清晰的对应关系，但与平均收益率的关系较弱。因此，
# 宏观指标更适合用于风险管理，例如预判波动率状态切换，而不是直接预测收益率。

# %% [markdown]
# ## 导入依赖

# %%
"""基于宏观指标的市场状态识别：使用 FRED 指标进行无监督聚类。"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, scale

from data import load_macro, load_sp500_index
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；测试时由 Papermill 覆盖
SEED = 42

# %% [markdown]
# ## 参数配置

# %%
OUTPUT_DIR = get_output_dir(1, "macro_regimes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

set_global_seeds(SEED)

DATE_COL = "timestamp"

# %% [markdown]
# ## 辅助函数
#
# 定义可复用的市场状态可视化函数。GMM 与 K-Means 的结果使用相同的热力图格式，
# 便于直接比较。


# %%
def plot_regime_heatmap(
    assignments: np.ndarray,
    dates: pd.DatetimeIndex,
    title: str,
    n_regimes: int = 4,
    is_probability: bool = True,
    figsize: tuple = (14, 4),
) -> None:
    """
    将市场状态归属绘制为热力图。

    参数
    ----------
    assignments : np.ndarray
        GMM 的概率矩阵（n_samples, n_regimes），或 K-Means 的硬标签（n_samples,）
    dates : pd.DatetimeIndex
        每个样本对应的日期
    title : str
        图表标题
    n_regimes : int
        市场状态数量
    is_probability : bool
        概率归属传入 True，硬标签传入 False
    figsize : tuple
        图表尺寸
    """
    fig, ax = plt.subplots(figsize=figsize, layout="tight")

    # 如有需要，将硬标签转换为 one-hot 矩阵
    if not is_probability:
        one_hot = np.zeros((len(assignments), n_regimes))
        one_hot[np.arange(len(assignments)), assignments] = 1
        data = one_hot
    else:
        data = assignments

    im = ax.imshow(data.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)

    # 横轴：年份
    years = [pd.Timestamp(ts).year for ts in dates]
    year_ticks = [j for j, y in enumerate(years) if j == 0 or years[j - 1] != y]
    year_labels = [str(years[j]) for j in year_ticks]
    ax.set_xticks(year_ticks[::2])
    ax.set_xticklabels(year_labels[::2], fontsize=9)

    # 纵轴：市场状态
    ax.set_yticks(range(n_regimes))
    ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_regimes)])
    ax.set_ylabel("Regime")
    ax.set_xlabel("Year")
    ax.set_title(title, fontsize=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Probability" if is_probability else "Assignment")
    plt.show()


# %% [markdown]
# ---
#
# # 读取 FRED 宏观数据
#
# 一次性读取所有可用的 FRED 宏观指标，再按分析需要选择子集。经过数据质量筛选后，
# 数据集大约包含 17 条序列。

# %% [markdown]
# ## 读取完整数据集

# %%
macro_raw = load_macro()

# `group_by_dynamic` 要求时间列为 Datetime，而不是 Date
if macro_raw["timestamp"].dtype == pl.Date:
    macro_raw = macro_raw.with_columns(pl.col("timestamp").cast(pl.Datetime))

print(f"Loaded FRED macro data: {macro_raw.shape}")
print(f"Date range: {macro_raw['timestamp'].min()} to {macro_raw['timestamp'].max()}")
print(f"Available series: {[c for c in macro_raw.columns if c != 'timestamp']}")

# %% [markdown]
# ## 可用指标
#
# | 类别 | 序列 | 含义 |
# |----------|--------|-------------|
# | **劳动力市场** | UNRATE | 失业率（%） |
# | **利率** | DFF | 联邦基金有效利率（%） |
# | | T10Y2Y | 10 年期与 2 年期美国国债利差（收益率曲线） |
# | | T10YIE | 10 年期盈亏平衡通胀率 |
# | **价格** | CPIAUCSL | 居民消费价格指数 |
# | | CPILFESL | 核心 CPI（不含食品和能源） |
# | **波动率** | VIXCLS | VIX 波动率指数 |
# | **信用** | BAMLHE00EHYIEY | 高收益债利差 |
# | **房地产** | CSUSHPISA | Case-Shiller 房价指数 |
# | **货币** | M2SL | M2 货币供应量 |
#
# **核心分析**只使用其中 4 个基础宏观指标。

# %% [markdown]
# ---
#
# # 核心分析：4 个宏观指标
#
# 选取四个反映实际经济状况的指标：
#
# - **UNRATE**：失业率，反映劳动力市场状况。
# - **DFF**：联邦基金利率，反映货币政策立场。
# - **T10Y2Y**：收益率曲线斜率，可作为衰退信号。
# - **CPIAUCSL → cpi_yoy**：CPI 同比通胀率；不直接使用具有上升趋势的指数水平。

# %% [markdown]
# ## 选择核心指标

# %%
# 四个核心指标；匹配时不区分大小写
CORE_INDICATORS = ["unrate", "dff", "t10y2y", "cpiaucsl"]

macro_columns = macro_raw.columns
core_cols = []
col_name_map = {}

for indicator in CORE_INDICATORS:
    for col in macro_columns:
        if col.lower() == indicator:
            core_cols.append(col)
            col_name_map[col] = indicator
            break

print(f"Core indicators selected: {len(core_cols)}/{len(CORE_INDICATORS)}")
for col in core_cols:
    print(f"  {col} -> {col_name_map[col]}")

# %% [markdown]
# ## 重采样为月频

# %%
macro_monthly = (
    macro_raw.select([DATE_COL] + core_cols)
    .sort(DATE_COL)
    .group_by_dynamic(DATE_COL, every="1mo", label="right")
    .agg([pl.col(c).last() for c in core_cols])
    # 前向填充用于处理指标发布滞后，将最近一次观测延续到下一次发布；少量后向填充只处理
    # 样本起点处的空值。后者会在面板边界引入一期前视，因此只适用于状态识别演示，
    # 不能用于回测策略。
    .fill_null(strategy="forward")
    .fill_null(strategy="backward")
    .drop_nulls(subset=core_cols)
)

# 截取 2002 年以后的样本，此后多数 FRED 序列的覆盖率较好
if macro_monthly.height > 0:
    min_date = macro_monthly[DATE_COL].min()
    if min_date is not None and str(min_date) < "2002-01-01":
        macro_monthly = macro_monthly.filter(pl.col(DATE_COL) >= pl.datetime(2002, 1, 1))

print(f"Monthly data: {macro_monthly.height} months")
if macro_monthly.height > 0:
    print(f"Date range: {macro_monthly[DATE_COL].min()} to {macro_monthly[DATE_COL].max()}")

# %% [markdown]
# ## 聚类前标准化

# %%
if macro_monthly.height > 0:
    macro_df = macro_monthly.select(core_cols).to_pandas()
    macro_df.columns = [col_name_map.get(c, c) for c in macro_df.columns]
    macro_df.index = macro_monthly[DATE_COL].to_pandas()

    # 将 CPI 指数水平转换为同比变化率。指数水平非平稳，直接聚类只会区分“早期与近期”，
    # 而不是“通胀与非通胀”环境。
    macro_df["cpi_yoy"] = macro_df["cpiaucsl"].pct_change(12) * 100
    macro_df = macro_df.drop(columns=["cpiaucsl"]).dropna()

    macro_scaled = StandardScaler().fit_transform(macro_df)

    print("Core Indicator Statistics (raw):")
    print(macro_df.describe().round(2))
else:
    macro_df = pd.DataFrame()
    macro_scaled = np.array([])

# %% [markdown]
# ## 拟合四状态 GMM

# %%
if len(macro_df) > 0:
    n_macro_regimes = 4
    gmm_macro = GaussianMixture(
        n_components=n_macro_regimes,
        covariance_type="full",
        random_state=SEED,
        n_init=10,
        reg_covar=1e-6,
    )
    gmm_macro.fit(macro_scaled)
    macro_labels = gmm_macro.predict(macro_scaled)
    macro_probs = gmm_macro.predict_proba(macro_scaled)

    macro_silhouette = silhouette_score(macro_scaled, macro_labels)
    print(f"Macro regime silhouette score (n={n_macro_regimes}): {macro_silhouette:.3f}")
else:
    macro_labels = np.array([])
    macro_probs = np.array([])

# %% [markdown]
# 为了与 Two Sigma 的方法保持一致，这里采用四种状态。轮廓系数衡量聚类之间的分离程度，
# 数值越高越好；高于 0.25 通常说明存在可辨识的结构。与 `factor_regimes.py` 不同，
# 此处不使用 BIC/AIC 选择模型，因为目标是与已知经济阶段对应并保持可解释性，而不是追求
# 统计意义上的最优值。

# %% [markdown]
# ## 市场状态特征

# %%
if len(macro_df) > 0:
    regime_chars = macro_df.copy()
    regime_chars["regime"] = macro_labels
    regime_means = regime_chars.groupby("regime").mean()

    print("Regime Characteristics (mean values):")
    print(regime_means.round(2))
else:
    regime_means = pd.DataFrame()

# %% [markdown]
# ## 赋予便于解释的标签


# %%
def create_regime_labels(chars: pd.DataFrame) -> dict[int, str]:
    """根据各聚类的经济特征生成简短标签。

    按聚类均值依次判断标签。阈值为近似值，并针对 2002—2025 年美国宏观环境设定。
    """
    labels = {}
    for regime in chars.index:
        c = chars.loc[regime]
        if c["unrate"] > 10:
            labels[regime] = "Crisis"
        elif c["unrate"] > 6 and c["dff"] < 0.5:
            labels[regime] = "Recovery"
        elif c["dff"] > 3 and c["t10y2y"] < 0.5:
            labels[regime] = "Tightening"
        elif c["cpi_yoy"] > 4:
            labels[regime] = "Inflation"
        elif c["unrate"] < 5 and c["dff"] < 2:
            labels[regime] = "Expansion"
        else:
            labels[regime] = "Transition"

    # 保证标签唯一
    seen = {}
    for r, label in list(labels.items()):
        if label in seen:
            if chars.loc[r, "unrate"] > chars.loc[seen[label], "unrate"]:
                labels[r] = f"{label} (High Unemp.)"
            else:
                labels[seen[label]] = f"{label} (High Unemp.)"
        seen[label] = r
    return labels


# %%
if len(regime_means) > 0:
    regime_labels_map = create_regime_labels(regime_means)
    print("Assigned Regime Labels:")
    for regime, label in sorted(regime_labels_map.items()):
        print(f"  Cluster {regime}: {label}")
else:
    regime_labels_map = {}

# %% [markdown]
# ## 宏观状态与市场波动率
#
# **核心结论**：即使收益率模式不够清晰，宏观状态仍与不同的**波动率**环境相对应。
#
# **实务含义**：宏观状态指标更适合用于**风险管理**，例如预判波动率切换，
# 而不是直接进行**收益率预测**。

# %% [markdown]
# ### 读取 S&P 500 数据用于检验

# %%
sp500_raw = load_sp500_index().to_pandas()
sp500_raw["timestamp"] = pd.to_datetime(sp500_raw["timestamp"])
sp500_raw = sp500_raw.set_index("timestamp")

sp500_monthly = sp500_raw["close"].resample("ME").last().to_frame()
sp500_monthly["returns"] = sp500_monthly["close"].pct_change()
sp500_df = sp500_monthly

print(
    f"Loaded S&P 500 for validation: {len(sp500_df)} months, "
    f"{sp500_df.index.min().date()} to {sp500_df.index.max().date()}"
)

# %% [markdown]
# ### 计算市场状态统计量

# %%
if len(macro_df) > 0 and sp500_df is not None:
    events = {2008: "GFC", 2020: "COVID", 2022: "Inflation"}

    sp500_aligned = sp500_df.reindex(macro_df.index, method="nearest", tolerance=pd.Timedelta("5D"))
    sp500_aligned["regime"] = macro_labels
    sp500_aligned["regime_label"] = [regime_labels_map[r] for r in macro_labels]
    sp500_aligned["peak"] = sp500_aligned["close"].cummax()
    sp500_aligned["drawdown"] = (sp500_aligned["close"] - sp500_aligned["peak"]) / sp500_aligned[
        "peak"
    ]
    sp500_aligned["volatility"] = sp500_aligned["returns"].rolling(12).std() * np.sqrt(12)

    regime_stats_fig = sp500_aligned.groupby("regime_label").agg(
        {"returns": ["mean", "std", "count"], "drawdown": "min", "volatility": "mean"}
    )
    regime_stats_fig.columns = ["mean_ret", "std_ret", "months", "max_dd", "avg_vol"]
    regime_stats_fig["annual_vol"] = regime_stats_fig["std_ret"] * np.sqrt(12) * 100
    regime_stats_fig["max_dd_pct"] = -regime_stats_fig["max_dd"] * 100

    regime_stats_fig = regime_stats_fig.sort_values("annual_vol", ascending=True)
    regime_order = regime_stats_fig.index.tolist()
    n_regimes_fig = len(regime_order)

    print("Regime Statistics (sorted by volatility):")
    print(regime_stats_fig[["months", "annual_vol", "max_dd_pct"]].round(1))

# %% [markdown]
# ### 结合市场数据检验状态时间轴


# %%
def plot_regime_timeline_validation():
    """绘制市场状态泳道，并用波动率和回撤柱状图进行对照。"""
    if len(macro_df) > 0 and sp500_df is not None:
        years = [pd.Timestamp(ts).year for ts in macro_df.index]
        n_months = len(macro_df)

        year_ticks = []
        year_labels_fig = []
        for j, year in enumerate(years):
            if j == 0 or years[j - 1] != year:
                if year % 4 == 0:
                    year_ticks.append(j)
                    year_labels_fig.append(str(year))

        fig = plt.figure(figsize=(14, 6))
        gs = GridSpec(
            n_regimes_fig, 4, figure=fig, width_ratios=[3.5, 1, 1, 0.05], wspace=0.12, hspace=0.08
        )

        swimlane_axes = [fig.add_subplot(gs[i, 0]) for i in range(n_regimes_fig)]
        vol_axes = [fig.add_subplot(gs[i, 1]) for i in range(n_regimes_fig)]
        dd_axes = [fig.add_subplot(gs[i, 2]) for i in range(n_regimes_fig)]

        # 使用适合灰度印刷的配色，并按波动率从低到高由浅至深排列
        REGIME_COLORS = ["#e0e0e0", "#a0a0a0", "#606060", "#202020"]
        colors = REGIME_COLORS[:n_regimes_fig]

        for i, regime_label in enumerate(regime_order):
            raw_regime = [r for r, lbl in regime_labels_map.items() if lbl == regime_label][0]
            mask = macro_labels == raw_regime
            stats = regime_stats_fig.loc[regime_label]
            color = colors[i]

            ax_swim = swimlane_axes[i]
            for j in range(n_months - 1):
                if mask[j]:
                    ax_swim.axvspan(j, j + 1, color=color, alpha=0.85)

            ax_swim.set_xlim(0, n_months)
            ax_swim.set_ylim(0, 1)
            ax_swim.set_yticks([])
            ax_swim.set_ylabel(regime_label, fontsize=9, rotation=0, ha="right", va="center")

            if i < n_regimes_fig - 1:
                ax_swim.set_xticks([])
            else:
                ax_swim.set_xticks(year_ticks)
                ax_swim.set_xticklabels(year_labels_fig, fontsize=8)
                ax_swim.set_xlabel("Year", fontsize=9)

            for event_year, event_label in events.items():
                try:
                    idx = next(j for j, y in enumerate(years) if y == event_year)
                    ax_swim.axvline(x=idx, color="black", linestyle="-", alpha=0.3, linewidth=0.8)
                    if i == 0:
                        ax_swim.annotate(
                            event_label,
                            xy=(idx, 1.25),
                            xycoords=("data", "axes fraction"),
                            ha="center",
                            fontsize=7,
                            color="black",
                            fontweight="bold",
                        )
                except StopIteration:
                    pass

            ax_vol = vol_axes[i]
            vol_val = stats["annual_vol"]
            ax_vol.barh([0], [vol_val], color=color, height=0.6, edgecolor="black", linewidth=0.5)
            ax_vol.set_xlim(0, 22)
            ax_vol.set_ylim(-0.5, 0.5)
            ax_vol.set_yticks([])
            ax_vol.text(
                vol_val + 0.3,
                0,
                f"{vol_val:.0f}%",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

            if i == 0:
                ax_vol.set_title("Volatility\n(ann. %)", fontsize=9, fontweight="bold")
            if i < n_regimes_fig - 1:
                ax_vol.set_xticks([])
            else:
                ax_vol.set_xticks([0, 10, 20])
                ax_vol.tick_params(labelsize=7)

            ax_dd = dd_axes[i]
            dd_val = stats["max_dd_pct"]
            ax_dd.barh([0], [dd_val], color=color, height=0.6, edgecolor="black", linewidth=0.5)
            ax_dd.set_xlim(0, 60)
            ax_dd.set_ylim(-0.5, 0.5)
            ax_dd.set_yticks([])
            ax_dd.text(
                dd_val + 1,
                0,
                f"{dd_val:.0f}%",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

            if i == 0:
                ax_dd.set_title("Max\nDrawdown", fontsize=9, fontweight="bold")
            if i < n_regimes_fig - 1:
                ax_dd.set_xticks([])
            else:
                ax_dd.set_xticks([0, 20, 40, 60])
                ax_dd.tick_params(labelsize=7)

        start_year = macro_df.index.min().year
        end_year = macro_df.index.max().year
        fig.suptitle(
            f"Macro Regimes and Market Volatility ({start_year}-{end_year})",
            fontsize=11,
            fontweight="bold",
            y=0.98,
        )

        fig.text(
            0.5,
            0.02,
            "Regimes from: Unemployment, Fed Funds Rate, Yield Curve (10Y-2Y), CPI  |  Sorted by volatility",
            ha="center",
            fontsize=8,
            style="italic",
            color="#505050",
        )

        plt.show()


plot_regime_timeline_validation()

# %% [markdown]
# ### 保存图 1.6 的输入数据
#
# 图 1.6 的出版版本由
# `book/01_process_is_edge/figures/scripts/generate_figure_1_6_macro_regimes_volatility.py`.
# 渲染。该脚本直接读取下方保存的数组，因此构建图书时无需重新拟合聚类流程。

# %%
if len(macro_df) > 0 and sp500_df is not None:
    ARTIFACT_DIR = OUTPUT_DIR / "figure_1_6"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    annual_vol_by_regime = regime_stats_fig.loc[regime_order, "annual_vol"].to_numpy(dtype=float)
    max_dd_by_regime = regime_stats_fig.loc[regime_order, "max_dd_pct"].to_numpy(dtype=float)
    np.savez(
        ARTIFACT_DIR / "inputs.npz",
        dates=macro_df.index.astype("datetime64[ns]").astype("int64"),
        macro_labels=np.asarray(macro_labels, dtype=np.int64),
        regime_order=np.asarray(regime_order, dtype=object),
        raw_regime_for_order=np.asarray(
            [
                next(r for r, lbl in regime_labels_map.items() if lbl == label)
                for label in regime_order
            ],
            dtype=np.int64,
        ),
        annual_vol=annual_vol_by_regime,
        max_dd_pct=max_dd_by_regime,
        event_years=np.asarray(list(events.keys()), dtype=np.int64),
        event_labels=np.asarray(list(events.values()), dtype=object),
        start_year=np.int64(macro_df.index.min().year),
        end_year=np.int64(macro_df.index.max().year),
    )

# %% [markdown]
# ### 核心结论汇总

# %%
insight_table = (
    regime_stats_fig.loc[regime_order, ["months", "annual_vol", "max_dd_pct"]]
    .rename(
        columns={
            "months": "Months",
            "annual_vol": "Annual vol (%)",
            "max_dd_pct": "Max drawdown (%)",
        }
    )
    .round(1)
)
insight_table

# %% [markdown]
# ## 相关系数热力图

# %%
if len(macro_df) > 0:
    fig, ax = plt.subplots(figsize=(8, 6), layout="tight")
    sns.heatmap(
        macro_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
        square=True,
    )
    ax.set_title("Macro Indicator Correlations", fontsize=12)
    plt.show()

# %% [markdown]
# **结果解读**：失业率与 10 年期—2 年期国债利差同向变动，相关系数约为 0.70。
# 劳动力市场恶化时，美联储通常下调短端利率，收益率曲线随之变陡。联邦基金利率与该利差
# 反向变动，相关系数约为 −0.73；加息周期会使曲线趋平甚至倒挂。CPI 同比与其余三个指标
# 基本正交，说明通胀状态既可能与衰退并存，也可能出现在扩张期。这些两两相关关系解释了
# 为什么单一指标的状态信号噪声较大，也说明联合聚类更有必要。

# %% [markdown]
# ---
#
# # 扩展分析：全部 FRED 指标
#
# 接下来不再局限于四个核心指标，而是使用所有可用的 FRED 序列。经过质量筛选后大约保留
# 17 个指标，经济状态信息更丰富，但噪声也更高。

# %% [markdown]
# ## 准备完整数据集
#
# 继续使用开头读取的数据，选择缺失率低于 50%、覆盖率足够的全部序列。

# %%
# 复用已经读取的 `macro_raw`
value_cols_full = [c for c in macro_raw.columns if c != DATE_COL]

macro_monthly_full = (
    macro_raw.sort(DATE_COL)
    .group_by_dynamic(DATE_COL, every="1mo", label="right")
    .agg([pl.col(c).last() for c in value_cols_full])
    .filter(pl.col(DATE_COL) >= pl.datetime(2002, 1, 1))
)

# 识别缺失率超过 50% 的列，并排除市场价格列
total_rows = macro_monthly_full.height
null_fractions = {
    col: macro_monthly_full.select(pl.col(col).is_null().sum()).item() / total_rows
    for col in value_cols_full
}
# 排除缺失过多的列和市场价格列（SP500）
exclude_cols = {"sp500", "SP500"}
good_cols = [col for col, frac in null_fractions.items() if frac < 0.5 and col not in exclude_cols]

macro_clean_full = (
    macro_monthly_full.select([DATE_COL] + good_cols).fill_null(strategy="forward").drop_nulls()
)

macro_data_full = macro_clean_full.select(good_cols).to_pandas()
macro_data_full.index = macro_clean_full[DATE_COL].to_pandas()
macro_data_full = macro_data_full.apply(scale)

print(f"Extended dataset: {macro_data_full.shape[0]} months, {macro_data_full.shape[1]} series")
print(f"Series used: {list(macro_data_full.columns)}")

# %% [markdown]
# ## 可视化全部序列

# %%
n_cols = min(len(macro_data_full.columns), 20)
n_rows = (n_cols + 4) // 5
n_plot_cols = min(5, n_cols)

fig, axes = plt.subplots(
    nrows=n_rows, ncols=n_plot_cols, figsize=(16, 2 * n_rows), sharex=True, sharey=True
)
axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

for i, ax in enumerate(axes[:n_cols]):
    if i < len(macro_data_full.columns):
        macro_data_full.iloc[:, i].plot(ax=ax, color="steelblue", linewidth=0.8)
        ax.set_title(macro_data_full.columns[i], fontsize=9)
        ax.tick_params(axis="both", labelsize=7)
    else:
        ax.set_visible(False)

for i in range(n_cols, len(axes)):
    axes[i].set_visible(False)

sns.despine()
start_yr = macro_data_full.index.min().year
end_yr = macro_data_full.index.max().year
fig.suptitle(f"FRED Macro Series - Standardized ({start_yr}-{end_yr})", fontsize=12, y=1.02)
plt.show()

# %% [markdown]
# **结果解读**：状态特征最明显的序列包括 VIX（2008 年与 2020 年急升）、首次申领失业金人数
# ICSA（在同一危机阶段见顶）、DFF（加息周期中发生状态切换），以及收益率曲线利差 T10Y2Y
# （在 2008 年和 2020 年前发出衰退信号）。房地产、货币总量等慢变量包含的状态信息较少。
# 因此，聚类结果会更多地受高方差指标影响。

# %% [markdown]
# ## 层次聚类
#
# 对相关系数矩阵进行聚类，识别指标分组。

# %%
# `clustermap` 会自行管理 gridspec。关闭 `constrained_layout`，避免非交互后端下
# Matplotlib 的 colorbar 或布局引擎切换报错。
with plt.rc_context({"figure.constrained_layout.use": False}):
    fig = sns.clustermap(macro_data_full.corr(), cmap="RdBu_r", center=0, figsize=(10, 10))
    fig.fig.suptitle("FRED Indicator Correlations (Hierarchical Clustering)", y=1.02)
    plt.show()

# %% [markdown]
# **结果解读**：可以识别出四个指标组：劳动力市场与收益率曲线组（CIVPART、UNRATE、
# T10Y2Y）、压力指标组（VIX、ICSA、高收益债利差）、增长与价格水平组（INDPRO、CPI、M2），
# 以及短端利率组（DFF、T10YIE）。多数非对角相关系数的绝对值不高，而树状图较高的
# cophenetic correlation 表明，这种分组确实具有层次结构。

# %% [markdown]
# ## 比较 GMM 与 K-Means
#
# 两种方法均识别四种状态，主要区别如下：
# - **GMM**：给出带概率的软归属，可以量化状态不确定性。
# - **K-Means**：给出硬归属，每个月只属于一种状态。

# %% [markdown]
# ### 拟合两种模型

# %%
n_regimes_full = 4

# GMM 模型
gmm_full = GaussianMixture(
    n_components=n_regimes_full,
    covariance_type="full",
    random_state=SEED,
    n_init=10,
    reg_covar=1e-6,
)
gmm_full.fit(macro_data_full)
gmm_probs_full = gmm_full.predict_proba(macro_data_full)
gmm_labels_full = gmm_full.predict(macro_data_full)

# K-Means 模型
kmeans_full = KMeans(n_clusters=n_regimes_full, random_state=SEED, n_init=10)
kmeans_labels_full = kmeans_full.fit_predict(macro_data_full)

print(f"GMM silhouette: {silhouette_score(macro_data_full, gmm_labels_full):.3f}")
print(f"K-Means silhouette: {silhouette_score(macro_data_full, kmeans_labels_full):.3f}")

# %% [markdown]
# ### GMM 状态概率

# %%
plot_regime_heatmap(
    gmm_probs_full,
    macro_data_full.index,
    f"GMM Regime Probabilities ({start_yr}-{end_yr})",
    n_regimes=n_regimes_full,
    is_probability=True,
)

# %% [markdown]
# ### K-Means 状态归属

# %%
plot_regime_heatmap(
    kmeans_labels_full,
    macro_data_full.index,
    f"K-Means Regime Assignments ({start_yr}-{end_yr})",
    n_regimes=n_regimes_full,
    is_probability=False,
)

# %% [markdown]
# ## 凝聚层次聚类
#
# 对观测而非特征进行层次聚类，观察不同月份如何形成分组。

# %% [markdown]
# ### Linkage 矩阵

# %%
Z_full = linkage(macro_data_full, "ward")
pairwise_dist = pdist(macro_data_full)
c, _ = cophenet(Z_full, pairwise_dist)

print(f"Cophenetic correlation: {c:.3f}")

# %% [markdown]
# **说明**：cophenetic correlation 衡量树状图保留原始两两距离的程度；质量较好的树状图
# 通常高于 0.7。本例为 0.71，因此 Ward linkage 树能够较可靠地概括指标距离结构。
# 上述分组反映了数据中的真实层次关系，而不是 linkage 方法选择造成的假象。

# %% [markdown]
# ### 树状图

# %%
fig, ax = plt.subplots(figsize=(16, 5))
# 本图关注标题中的 cophenetic correlation，而非每个观测的具体身份，因此设置
# `no_labels=True`。
dendrogram(Z_full, orientation="top", no_labels=True, ax=ax)
ax.set_title(f"Ward Linkage Dendrogram | Cophenetic Correlation: {c:.2f}", fontsize=12)
ax.set_ylabel("Distance")
sns.despine()
plt.show()

# %% [markdown]
# ## PCA 预处理
#
# 聚类前先降维，以过滤噪声。

# %% [markdown]
# ### 拟合 PCA

# %%
n_pca = min(10, macro_data_full.shape[1])
pca = PCA(n_components=n_pca)
reduced = pca.fit_transform(macro_data_full)

print("Cumulative Explained Variance:")
cumvar = pd.Series(pca.explained_variance_ratio_).cumsum()
for i, v in enumerate(cumvar):
    print(f"  PC{i + 1}: {v:.1%}")

# %% [markdown]
# ### 对 PCA 降维后的数据拟合 GMM

# %%
gmm_pca = GaussianMixture(
    n_components=n_regimes_full,
    covariance_type="full",
    random_state=SEED,
    n_init=10,
    reg_covar=1e-6,
)
gmm_pca.fit(reduced)
pca_probs = gmm_pca.predict_proba(reduced)
pca_labels = gmm_pca.predict(reduced)

print(f"GMM on PCA silhouette: {silhouette_score(reduced, pca_labels):.3f}")

# %%
plot_regime_heatmap(
    pca_probs,
    macro_data_full.index,
    f"GMM Regime Probabilities (PCA-reduced, {start_yr}-{end_yr})",
    n_regimes=n_regimes_full,
    is_probability=True,
)

# %% [markdown]
# ---
#
# # 比较：四指标模型与扩展数据集
#
# 简化的四指标模型与扩展模型有何差异？

# %% [markdown]
# ## 图形比较
#
# 将两种方法的状态概率热力图并列展示。

# %%
# 若两组数据均可用，则绘制并列对比图
if len(macro_probs) > 0 and len(gmm_probs_full) > 0:
    fig, axes = plt.subplots(2, 1, figsize=(14, 6))

    # 面板 1：四个核心指标
    ax1 = axes[0]
    im1 = ax1.imshow(macro_probs.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    years_core = [pd.Timestamp(ts).year for ts in macro_df.index]
    year_ticks_core = [j for j, y in enumerate(years_core) if j == 0 or years_core[j - 1] != y]
    year_labels_core = [str(years_core[j]) for j in year_ticks_core]
    ax1.set_xticks(year_ticks_core[::2])
    ax1.set_xticklabels(year_labels_core[::2], fontsize=8)
    ax1.set_yticks(range(n_macro_regimes))
    ax1.set_yticklabels([f"Regime {i + 1}" for i in range(n_macro_regimes)])
    ax1.set_title(f"Core 4 Indicators (Silhouette: {macro_silhouette:.3f})", fontsize=11)

    # 面板 2：扩展数据集
    ax2 = axes[1]
    im2 = ax2.imshow(gmm_probs_full.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    years_ext = macro_data_full.index.year.tolist()
    year_ticks_ext = [j for j, y in enumerate(years_ext) if j == 0 or years_ext[j - 1] != y]
    year_labels_ext = [str(years_ext[j]) for j in year_ticks_ext]
    ax2.set_xticks(year_ticks_ext[::2])
    ax2.set_xticklabels(year_labels_ext[::2], fontsize=8)
    ax2.set_yticks(range(n_regimes_full))
    ax2.set_yticklabels([f"Regime {i + 1}" for i in range(n_regimes_full)])
    ax2.set_xlabel("Year")
    ext_sil = silhouette_score(macro_data_full, gmm_labels_full)
    ax2.set_title(
        f"Extended {macro_data_full.shape[1]} Indicators (Silhouette: {ext_sil:.3f})", fontsize=11
    )

    fig.suptitle(
        "GMM Regime Comparison: Core vs Extended Indicators", fontsize=12, fontweight="bold"
    )
    plt.show()
else:
    print("Comparison visualization skipped - insufficient data")

# %% [markdown]
# ## 定量比较

# %%
core_sil = macro_silhouette if len(macro_df) > 0 else float("nan")
extended_sil = silhouette_score(macro_data_full, gmm_labels_full)
pca_sil = silhouette_score(reduced, pca_labels)

silhouette_compare = pd.DataFrame(
    {
        "Model": [
            "Core (4 indicators)",
            f"Extended ({macro_data_full.shape[1]} indicators)",
            "Extended + PCA",
        ],
        "Silhouette": [core_sil, extended_sil, pca_sil],
    }
).set_index("Model")

if core_sil > extended_sil:
    interpretation = "Core 4 indicators provide cleaner separation; additional series add noise."
else:
    interpretation = (
        "Extended indicators provide better separation; the broader panel captures "
        "meaningful economic variation despite added noise."
    )
print(interpretation)
silhouette_compare.style.format("{:.3f}")

# %% [markdown]
# ## 要点
#
# - **宏观指标与已实现波动率相对应**：四种状态的平均年化波动率从 Expansion 的 12.0%
#   （77 个月）到 Crisis 的 16.0%（4 个月）不等；Tightening 为 15.0%，Recovery 为 15.2%。
#   2002—2024 年样本中 Crisis 只有 4 个月，因此 16.0% 更适合作为个案上界，不能视为稳健的
#   状态统计量。
# - **扩展指标改善聚类质量**：25 指标模型的轮廓系数为 0.42，高于四指标模型的 0.25；
#   但核心模型更容易解释，应根据实际用途权衡。
# - **层次结构有数据支持**：cophenetic correlation 为 0.71，高于 0.7 的参考线，说明
#   树状图较好地保留了指标距离结构，并非人为强加的树结构。
# - **使用变化率，而非指数水平**：这里使用 CPI 同比变化，而不是 CPI 水平。对趋势水平
#   直接聚类只会区分“早期与后期”，无法识别“通胀与非通胀”状态。
# - **GMM 与 K-Means**：两者表现接近，轮廓系数分别为 0.42 和 0.45；GMM 还提供状态
#   归属概率，可用于量化状态不确定性。
#
# **对应章节**：第 1 章 §1.4 将这些状态作为风险管理输入，用于敞口上限、对冲触发条件和
# 降风险规则，而不是把它们当作收益率预测。上图即书中图 1.6 的宏观状态面板。
