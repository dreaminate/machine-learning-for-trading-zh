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
# <a id="pca-on-sector-etfs-with-bootstrap-loading-stability"></a>
#
# # 对行业 ETF 进行 PCA，并通过 Bootstrap 衡量载荷稳定性
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子**
# **章节参考**：PCA 理论见第 14.2 节，特征投资组合见第 14.3 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 对行业 ETF 应用 PCA 以提取潜在风险因子，并通过 Bootstrap 重采样量化载荷稳定性。我们将展示 PCA 如何捕捉市场因子和行业轮动因子，以及如何评估因子载荷在统计意义上是否可靠。
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## 在整体框架中的位置
#
# PCA 是两步潜在因子框架（图 14.9）中**阶段 1**最简单的一种实现：它通过 SVD 将 $(T \times N)$ 收益面板压缩为 $(T \times K)$ 因子历史。本 notebook 聚焦阶段 1 的输出——方差分解、载荷、Bootstrap 稳定性——以及主成分的结构解释。完整的阶段 1+2+3 流程（由阶段 2 预测器将因子历史转换为资产信号）将在 [`04_ipca`](04_ipca.ipynb) 和 [`05_rp_pca`](05_rp_pca.ipynb) 中演示。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1：对行业 ETF 收益率应用 PCA，并解读方差分解。
# - LO2：使用 Bootstrap 置信区间量化载荷稳定性。
# - LO3：解读行业因子敞口（市场因子与轮动因子）。
# - LO4：通过滚动 PCA 分析因子结构的时间稳定性。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：第 3 章（ETF 数据加载）。
# - **后续内容**：第 16 章（因子投资）、第 18 章（基于因子的回测）。
# - **相关内容**：[`02_eigenportfolios`](02_eigenportfolios.ipynb)（股票层面的 PCA）、第 9.5 节（市场状态特征）。
#
# <a id="data-source"></a>
#
# ## 数据来源
# ETF Universe parquet（标准数据，不调用 API）。
#
# **预备条件**：需要 ETF Universe 数据（见第 3 章）。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""行业 ETF 的 PCA：方差分解与 Bootstrap 载荷稳定性。"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from matplotlib.ticker import PercentFormatter
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_plotly_with_alt,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
# 生产默认值（Papermill 会在 CI 测试时覆盖）
START_DATE = "2010-01-01"
END_DATE = "2024-12-01"
N_BOOTSTRAP = 100
BLOCK_LENGTH = 20
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

SECTOR_ETFS = {
    "XLB": "Materials",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLK": "Technology",
    "XLP": "Staples",
    "XLU": "Utilities",
    "XLV": "Healthcare",
    "XLY": "Discretionary",
}

print(
    f"PCA Sector: {len(SECTOR_ETFS)} ETFs, {START_DATE} to {END_DATE}, {N_BOOTSTRAP} bootstrap samples"
)

# %% [markdown]
# <a id="2-load-sector-etf-data"></a>
#
# ## 2. 加载行业 ETF 数据
#
# 从标准 ETF Universe parquet 文件中加载行业 ETF。

# %%
etf_data = load_etfs()

# 筛选行业 ETF 和日期范围
tickers = list(SECTOR_ETFS.keys())
start_dt = date.fromisoformat(START_DATE)
end_dt = date.fromisoformat(END_DATE)
sector_data = (
    etf_data.filter(pl.col("symbol").is_in(tickers))
    .filter(pl.col("timestamp") >= start_dt)
    .filter(pl.col("timestamp") <= end_dt)
    .select(["timestamp", "symbol", "close"])
    .sort(["timestamp", "symbol"])
)

# 转换为宽格式
prices = (
    sector_data.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)

# 确保列顺序与 SECTOR_ETFS 一致
prices = prices[[t for t in tickers if t in prices.columns]]

# 清理数据
prices = prices.dropna(how="all").ffill()

# 计算收益率
returns = prices.pct_change().dropna()
print(
    f"Loaded: {prices.shape[0]} days, {prices.shape[1]} sectors, {returns.shape[0]} return observations"
)

# %% [markdown]
# 日收益率分布可以显示少数高波动行业是否会在协方差 PCA 中占据主导。通过四分位距和须线即可看出尺度差异，无需打印 `describe()` 表格。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"], constrained_layout=True)
ax.boxplot(
    (returns * 100).to_numpy(),
    tick_labels=returns.columns,
    showfliers=False,
    boxprops={"color": COLORS["blue"]},
    medianprops={"color": COLORS["amber"], "linewidth": 1.5},
    whiskerprops={"color": COLORS["neutral"]},
    capprops={"color": COLORS["neutral"]},
)
zero_line(ax)
ax.set_xlabel("Sector ETF")
ax.set_ylabel("Daily return (%)")
add_message_title(
    ax,
    "Daily return distribution by sector ETF",
    subtitle="Outliers hidden so the central ranges are comparable",
)
show_with_alt(
    fig,
    "A vertical box plot with one box per sector ETF along the horizontal axis and "
    "daily return in percent on the vertical, with outliers hidden and a dashed line "
    "at zero. The height of each box is that sector's interquartile range and the "
    "whiskers give its wider central spread, so the boxes can be compared against each "
    "other for scale.",
)

# %% [markdown]
# <a id="3-pca-on-sector-returns"></a>
#
# ## 3. 对行业收益率应用 PCA
#
# 我们使用**相关系数 PCA**（标准化后的收益率），而非协方差 PCA。将各行业标准化到单位方差，可以避免高波动行业（如能源）主导第一主成分。对于横截面股票分析，这是常用选择；尺度敏感性讨论见第 14.2 节。
#
# PCA 将协方差矩阵分解为：
#
# $$\Sigma = V \Lambda V^T$$
#
# 其中 $V$ 包含特征向量（载荷），$\Lambda$ 为特征值构成的对角矩阵。

# %%
# 标准化收益率（相关系数 PCA）
scaler = StandardScaler()
returns_scaled = scaler.fit_transform(returns)

# 拟合 PCA：默认求解器适用于较小的 N（9 个行业）；
# 当 N > 500 时，使用 svd_solver='randomized'
n_components = min(len(SECTOR_ETFS), 5)
pca = PCA(n_components=n_components, svd_solver="full")
factors = pca.fit_transform(returns_scaled)

# 构造因子 DataFrame
factor_cols = [f"PC{i + 1}" for i in range(n_components)]
factors_df = pd.DataFrame(factors, index=returns.index, columns=factor_cols)

# %% [markdown]
# <a id="variance-decomposition"></a>
#
# ### 方差分解
#
# 第 $k$ 个主成分解释的总方差占比为：
#
# $$\text{VE}_k = \frac{\lambda_k}{\sum_{i=1}^{N} \lambda_i}$$

# %%
cum_var = np.cumsum(pca.explained_variance_ratio_)
for i, (share, cumulative) in enumerate(
    zip(pca.explained_variance_ratio_, cum_var, strict=True), 1
):
    print(f"PC{i}: {share:6.1%} of variance, {cumulative:6.1%} cumulative")

# %% [markdown]
# <a id="scree-plot"></a>
#
# ### 碎石图
#
# 碎石图（正文图 14.2）按降序显示特征值。解释方差趋于平缓的位置即“肘部”，可用于判断保留多少个主成分。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)

# 单个主成分方差占比的柱状图
ax.bar(
    range(1, n_components + 1),
    pca.explained_variance_ratio_,
    alpha=0.7,
    color=COLORS["blue"],
    label="Individual",
)

# 在同一坐标轴上绘制累计占比曲线
ax.plot(
    range(1, n_components + 1),
    cum_var,
    "o-",
    color=COLORS["amber"],
    label="Cumulative",
)

ax.set_xlabel("Principal Component")
ax.set_ylabel("Variance Explained")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xticks(range(1, n_components + 1))
ax.legend()
add_message_title(
    ax,
    "Variance explained per principal component",
    subtitle="Correlation-PCA on the sector ETF panel",
)
show_with_alt(
    fig,
    "A bar chart with component number on the horizontal axis and share of variance "
    "explained, in percent, on the vertical. Each bar is one component's own share, "
    "ordered from largest to smallest, and a line over the bars gives the running "
    "cumulative share.",
)

# %% [markdown]
# **如何解读**：关键在于第一根柱形相对于其他柱形有多高。行业面板中，若一个主成分承载了大部分方差，就呈现出市场因子的典型形态——各行业共同变动，而第一根柱形表示这种共同变动的程度。
#
# 累计曲线趋平后，每增加一个主成分，能够解释的方差都会减少；“肘部”就是基于这一现象制定的保留规则。但它只是启发式方法，并非研究发现：解释方差较少的主成分仍可能包含系统性结构，而且解释方差无法说明某个方向是否被定价或具有预测能力。本 notebook 不会检验这两点。图上方打印的占比才是数值结果，图形则用于观察曲线形态。

# %% [markdown]
# <a id="4-loadings-interpretation"></a>
#
# ## 4. 载荷解读
#
# 每个特征向量都将主成分定义为行业收益率的线性组合。载荷可以解释为投资组合权重。

# %%
loadings = pd.DataFrame(
    pca.components_.T,
    index=returns.columns,
    columns=factor_cols,
)
loadings["Sector"] = loadings.index.map(SECTOR_ETFS)

# %% [markdown]
# **解读**：PC1 的载荷全部为正，呈现典型“市场因子”形态，即所有行业共同变动。PC2 则将防御性行业（正载荷：公用事业、必需消费品）与周期性行业（负载荷：能源、金融、非必需消费品）分开，捕捉行业轮动维度。

# %% [markdown]
# <a id="5-bootstrap-loading-stability"></a>
#
# ## 5. Bootstrap 载荷稳定性
#
# 载荷在统计上是否可靠，还是可能只是估计噪声？我们使用移动区块 Bootstrap，在保留收益率短期依赖性的同时构造 95% 置信区间。默认 `N_BOOTSTRAP=100` 仅为教学用途；正式推断时应增加该值。


# %% [markdown]
# <a id="component-matching"></a>
#
# ### 主成分匹配
#
# PCA 的符号方向本身是任意的，且特征值接近的主成分可能在重采样中互换顺序。我们使用载荷绝对相似度最大化的方法，将每个 Bootstrap 主成分与全样本基底匹配，再对齐符号。


# %%
def align_components(loadings_new: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """将主成分的顺序和符号与参考载荷基底对齐。"""
    if loadings_new.shape != reference.shape:
        raise ValueError("Candidate and reference loading bases must have the same shape")
    similarity = np.abs(reference.T @ loadings_new)
    reference_idx, new_idx = linear_sum_assignment(-similarity)
    aligned = np.zeros_like(loadings_new)
    for ref_col, candidate_col in zip(reference_idx, new_idx, strict=True):
        candidate = loadings_new[:, candidate_col]
        sign = np.sign(reference[:, ref_col] @ candidate) or 1.0
        aligned[:, ref_col] = sign * candidate
    return aligned


# %% [markdown]
# <a id="moving-block-resamples"></a>
#
# ### 移动区块重采样
#
# 通过对历史序列重采样并使用 20 日区块，保留局部依赖性。每次抽样都会拼接随机的连续区块，直到达到原始样本长度。


# %%
def moving_block_indices(n_obs: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """抽取一个长度为 `n_obs` 的移动区块 Bootstrap 索引。"""
    n_blocks = int(np.ceil(n_obs / block_length))
    starts = rng.integers(0, n_obs - block_length + 1, size=n_blocks)
    return np.concatenate([np.arange(start, start + block_length) for start in starts])[:n_obs]


# %% [markdown]
# <a id="bootstrap-confidence-intervals"></a>
#
# ### Bootstrap 置信区间
#
# 每个重采样样本都单独拟合一个缩放器和 PCA。主成分匹配步骤可避免将 PC2/PC3 顺序互换误判为载荷不确定性。


# %%
def bootstrap_pca(
    returns_df: pd.DataFrame,
    reference_components: np.ndarray,
    n_bootstrap: int = 100,
    n_components: int = 2,
    block_length: int = 20,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """使用移动区块 Bootstrap 估计载荷不确定性。"""
    if rng is None:
        rng = np.random.default_rng()
    n_obs = len(returns_df)
    n_features = returns_df.shape[1]
    bootstrap_loadings = np.zeros((n_bootstrap, n_features, n_components))

    for b in range(n_bootstrap):
        idx = moving_block_indices(n_obs, block_length, rng)
        sample = returns_df.iloc[idx]

        sample_scaled = StandardScaler().fit_transform(sample)
        pca_boot = PCA(n_components=n_components, svd_solver="full")
        pca_boot.fit(sample_scaled)

        loadings_boot = pca_boot.components_.T
        reference_loadings = reference_components[:n_components].T
        bootstrap_loadings[b] = align_components(loadings_boot, reference_loadings)

    return bootstrap_loadings


# %%
bootstrap_results = bootstrap_pca(
    returns,
    reference_components=pca.components_,
    n_bootstrap=N_BOOTSTRAP,
    n_components=2,
    block_length=BLOCK_LENGTH,
    rng=rng,
)

# 置信区间
loading_mean = bootstrap_results.mean(axis=0)
loading_lower = np.percentile(bootstrap_results, 2.5, axis=0)
loading_upper = np.percentile(bootstrap_results, 97.5, axis=0)

# %% [markdown]
# <a id="6-visualization-loading-confidence-intervals"></a>
#
# ## 6. 可视化：载荷置信区间

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=("PC1: market", "PC2: sector rotation"))
for component_idx, color in enumerate((COLORS["blue"], COLORS["copper"])):
    order = loading_mean[:, component_idx].argsort()
    sector_names = [SECTOR_ETFS.get(returns.columns[i], returns.columns[i]) for i in order]
    fig.add_trace(
        go.Scatter(
            x=loading_mean[order, component_idx],
            y=sector_names,
            mode="markers",
            marker={"size": 10, "color": color},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": loading_upper[order, component_idx] - loading_mean[order, component_idx],
                "arrayminus": loading_mean[order, component_idx]
                - loading_lower[order, component_idx],
                "color": COLORS["neutral"],
                "thickness": 1.5,
            },
            showlegend=False,
        ),
        row=1,
        col=component_idx + 1,
    )
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLORS["neutral"],
        row=1,
        col=component_idx + 1,
    )

# %% [markdown]
# 两个面板使用相同的载荷范围，因此区间宽度在两图中含义相同，可以直接目视比较两个主成分。

# %%
fig.update_layout(
    title="Bootstrap loading intervals for the first two components",
    height=500,
)
loading_limit = 1.1 * max(abs(loading_lower.min()), abs(loading_upper.max()))
fig.update_xaxes(title_text="Loading", range=[-loading_limit, loading_limit])
fig.update_yaxes(title_text="Sector")
show_plotly_with_alt(
    fig,
    "Two panels, one per component, sharing a loading axis. Each row is a sector, "
    "drawn as its bootstrap point estimate with a horizontal confidence interval, "
    "sorted by loading, against a dashed vertical line at zero. The width of an "
    "interval is how much the resamples disagreed about that sector's loading.",
)

# %% [markdown]
# **如何解读**：图中同时呈现两方面信息。各行业在某主成分上的载荷是否都处于零的同一侧，说明该主成分代表共同方向还是组间对比；处于对比两端的行业则揭示了对比双方。另一方面，区间宽度反映重采样之间的分歧程度——若载荷区间跨越零，说明数据无法确定其方向；若据此构建投资组合，相当于依赖 Bootstrap 无法与零敞口区分的估计值。

# %% [markdown]
# <a id="7-temporal-stability-rolling-pca"></a>
#
# ## 7. 时间稳定性：滚动 PCA
#
# 因子结构并非恒定不变。压力时期相关性通常上升，PC1 占比随之增大；平静市场中相关性则会回落。下方每个点都使用绘图日期之前最近的 252 个观测值，重新拟合一次相关系数 PCA。

# %%
window = 252

rolling_var_explained = []

for i in range(window, len(returns)):
    window_returns = returns.iloc[i - window : i]

    scaled = StandardScaler().fit_transform(window_returns)
    pca_roll = PCA(n_components=2, svd_solver="full")
    pca_roll.fit(scaled)
    rolling_var_explained.append(pca_roll.explained_variance_ratio_)

rolling_var_explained = np.array(rolling_var_explained)

roll_dates = returns.index[window:]

# %% [markdown]
# 将前两个主成分的方差占比绘制在相同尺度上，使整个样本期间的相对重要性保持直观可比。

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=roll_dates, y=rolling_var_explained[:, 0], name="PC1", line=dict(color=COLORS["blue"])
    )
)
fig.add_trace(
    go.Scatter(
        x=roll_dates, y=rolling_var_explained[:, 1], name="PC2", line=dict(color=COLORS["copper"])
    )
)
fig.update_layout(
    title="Variance explained by the first two components, rolling window",
    xaxis_title="Date",
    yaxis_title="Variance Explained",
    yaxis_tickformat=".0%",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Two lines against date, one per component, giving the share of variance each "
    "explains within a trailing window. The vertical axis is in percent. The first "
    "component's line moves over a wide range across the sample while the second's "
    "stays much lower.",
)
print(
    f"PC1 rolling variance explained: {rolling_var_explained[:, 0].min():.1%} to "
    f"{rolling_var_explained[:, 0].max():.1%}; PC2: "
    f"{rolling_var_explained[:, 1].min():.1%} to {rolling_var_explained[:, 1].max():.1%}"
)

# %% [markdown]
# **如何解读**：第一主成分的占比表示面板中有多少方差集中在一个线性方向上，因此该曲线反映的是随时间变化的集中程度，而非表现。集中程度与行业是否同向变动并不相同。若一组行业上涨时另一组行业下跌，这仍然是一个方向，只是载荷符号相反，占比仍然较高；只有当方差分散到多个独立方向时，占比才会下降。要区分这两种情形，需要查看相应窗口的载荷；但此循环只保留方差占比，第 4 节的载荷是在全样本上拟合的，无法解释任何单独窗口的状况。因此，应将占比上升理解为集中程度提高，而非共同变动增强；还需注意，此处压力情形并无唯一特征：同步抛售和行业轮动可能产生相同占比。
#
# 每个点都根据截至该日期的窗口计算，因此曲线描述的是已经发生的情况。这里并未预测下一个窗口的数值。

# %% [markdown]
# <a id="8-factor-score-analysis"></a>
#
# ## 8. 因子得分分析
#
# 相关系数 PCA 得到的主成分得分是均值为零的标准化投影——由于 PCA 会对输入中心化，它们不能像投资组合收益率那样进行复合。它们可以用于揭示各主成分捕捉到的横截面结构。我们用同一个常数缩放所有主成分得分，使 PC1 的日标准差与等权行业投资组合一致；这既保留特征值层级关系（$\sigma_{\text{PC2}}/\sigma_{\text{PC1}} = \sqrt{\lambda_2/\lambda_1}$），又使 PC1 与大盘处于相同的日度尺度。

# %%
ew_daily_std = returns.mean(axis=1).std()
score_scale = ew_daily_std / factors_df["PC1"].std()
factor_returns = factors_df * score_scale

# %% [markdown]
# 主成分的日波动率为 $\sqrt{\lambda_k}$，因此 $\sqrt{\lambda_k / \lambda_1}$ 表示后续各主成分相对于第一主成分的大小。具体数值会根据特征值和样本变化，因此会在下方打印，而不在此处写定。

# %%
volatility_ratio = np.sqrt(pca.explained_variance_ / pca.explained_variance_[0])
for i, ratio in enumerate(volatility_ratio, 1):
    print(f"PC{i} daily volatility as a share of PC1's: {ratio:.0%}")

# %% [markdown]
# 准备两条诊断序列：PC1 与等权市场的比较（两者都标准化为单位方差，因此散点图斜率即相关系数），以及 PC1 与 PC2 的滚动 63 日相关性（由于样本内两者正交，其长期均值按构造即为零）。

# %%
ew_returns = returns.mean(axis=1)
pc1_z = (factor_returns["PC1"] - factor_returns["PC1"].mean()) / factor_returns["PC1"].std()
ew_z = (ew_returns - ew_returns.mean()) / ew_returns.std()
roll_corr = factor_returns["PC1"].rolling(63).corr(factor_returns["PC2"])
pc1_market_corr = factor_returns["PC1"].corr(ew_returns)
scatter_min = min(ew_z.min(), pc1_z.min())
scatter_max = max(ew_z.max(), pc1_z.max())

# %% [markdown]
# 构造双面板子图：左侧绘制散点图，右侧绘制时间序列。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "PC1 vs Equal-Weight Market (standardized)",
        "Rolling 63d PC1-PC2 Correlation",
    ),
    column_widths=[0.45, 0.55],
    horizontal_spacing=0.15,
)

# %% [markdown]
# 在图中添加散点、45° 参考线和滚动相关性曲线。

# %%
fig.add_trace(
    go.Scatter(
        x=ew_z,
        y=pc1_z,
        mode="markers",
        marker=dict(size=3, color=COLORS["blue"], opacity=0.4),
        name="Daily",
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[scatter_min, scatter_max],
        y=[scatter_min, scatter_max],
        mode="lines",
        line=dict(color=COLORS["neutral"], dash="dash"),
        name="45°",
        showlegend=False,
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Scatter(
        x=roll_corr.index,
        y=roll_corr,
        line=dict(color=COLORS["slate"]),
        name="PC1-PC2",
        showlegend=False,
    ),
    row=1,
    col=2,
)

# %% [markdown]
# 渲染前设置坐标轴标签和真实有效的相关系数范围。

# %%
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)
fig.update_xaxes(
    title_text="Equal-weight return (z)", range=[scatter_min, scatter_max], row=1, col=1
)
fig.update_yaxes(title_text="PC1 score (z)", range=[scatter_min, scatter_max], row=1, col=1)
fig.update_xaxes(title_text="Date", row=1, col=2)
fig.update_yaxes(title_text="63-day correlation", range=[-1, 1], row=1, col=2)
fig.update_layout(
    height=420,
    title_text="PC1 against the equal-weight market, and PC1-PC2 correlation over time",
)
show_plotly_with_alt(
    fig,
    "Two panels. The left scatters the first component's daily score against the "
    "equal-weight sector return, both standardized, on equal axes with a dashed "
    "diagonal; a cloud lying on that diagonal means the two are the same series up to "
    "scale. The right plots the rolling correlation between the first two components "
    "against date, on an axis from minus one to one with a line at zero.",
)
print(
    f"PC1 against equal-weight market: correlation {pc1_market_corr:.3f}. "
    f"Rolling PC1-PC2 correlation: mean {roll_corr.mean():+.3f}, "
    f"range {roll_corr.min():+.2f} to {roll_corr.max():+.2f}"
)

# %% [markdown]
# **如何解读**：左侧面板询问第一主成分*是什么*。若其得分与等权收益率几乎一致，就表示 PCA 提取并命名了市场，而非发现了等权投资组合尚未捕捉到的内容。打印的相关系数是数值结果；对角线则让这一关系更直观。
#
# 右侧面板展示一个容易被过度信任的性质。PCA 只保证主成分在*拟合样本整体上*正交，这一结论适用于整个期间，而非其中每个窗口。滚动相关性显示短窗口中的相关程度偏离零有多远。凡是依赖主成分互不相关的做法——例如风险分解，或以一个主成分对冲另一个主成分——都需要在实际使用的窗口上重新拟合，因为单次样本内分解无法保证该窗口内正交。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **先标准化再进行分解，否则波动最大的行业会占据主导。** 相关系数 PCA 会先将所有行业调整为单位方差，因此主成分反映的是共同变动，而非哪个行业碰巧最为波动。顶部的箱线图说明了原因：各行业的分布跨度差异足以改变分析结果。
# 2. **载荷是估计值，Bootstrap 区间反映估计有多可靠。** 投资组合决策应参考区间，而非单个点估计。区间跨越零，表示数据无法确认该敞口。
# 3. **第一主成分占比衡量单一方向上的集中程度，而且这种集中会变化。** 单个全样本数值会掩盖变化，滚动窗口才能将其显示出来。占比本身不说明方向：同步抛售和行业轮动（不同行业组走势相反）都可能让大部分方差集中在一个主成分上；要区分两者，需要查看每个窗口自己的载荷，而本 notebook 并未保留这些载荷。二者都不能被视为“压力期特征”。
# 4. **正交性是拟合样本整体的性质，并不适用于其中每个窗口。** 前两个主成分的滚动相关性显示短窗口偏离零的程度，任何依赖二者独立性的分析都必须考虑这一点。
# 5. **这是描述性分析，而非预测。** 对全样本进行 PCA，只能说明协方差结构曾经如何。若要据此预测收益率，还需要第二阶段；这正是 `04_ipca` 和 `05_rp_pca` 探讨的内容。
#
# <a id="pca-in-the-two-step-framework"></a>
#
# ### 两步框架中的 PCA
#
# 以上内容全部属于**阶段 1**。若要将其转换为收益率预测，还需要阶段 2 因子溢价预测器（完整列表见图 14.10）。若阶段 2 仅采用样本均值，PCA 最终会退化为每项资产各自的历史均值预测器——这是有用的合理性检查基线，但很难称为有实际意义的预测器。只有当阶段 2 根据因子路径进行条件预测（AR(1)、EWMA 或更复杂的机器学习预测器）时，才会形成非平凡的横截面排名。IPCA notebook 将端到端演示完整流程。
#
# **下一步**：
# - 若要在更广泛的股票范围内构建特征投资组合，请参阅 [`02_eigenportfolios`](02_eigenportfolios.ipynb)。
# - 若要端到端演示由特征决定载荷的阶段 1+2+3，请参阅 [`04_ipca`](04_ipca.ipynb)。
# - 若要查看在 ETF 上采用 walk-forward CV 的生产级 PCA，请参阅 [`11_latent_factors`](../case_studies/etfs/11_latent_factors.ipynb)。
