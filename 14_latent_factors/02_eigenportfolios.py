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
# <a id="eigenportfolios-from-us-equities"></a>
#
# # 从美国股票中提取特征投资组合
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子**
# **章节参考**：第 14.3 节（股票策略中的特征投资组合）。
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 对美国股票数据集中流动性较高的子集应用 PCA，以提取潜在风险因子并构造总敞口归一化的特征投资组合。内容包括标准 PCA、行业载荷分析、层次 PCA（HPCA）、残差诊断、风险分解、载荷稳定性，以及基于截至期末信息的双速协方差估计。
#
# <a id="where-this-fits-in-the-framework"></a>
#
# ## 在研究框架中的位置
#
# 本 notebook 限于两步潜在因子框架（图 14.9）的**阶段 1**。PCA 分解会产生因子 $F$（特征投资组合）和载荷 $B$（因子敞口）；后续 notebook 会将这些阶段 1 输出与阶段 2 预测器结合，生成收益率预测。特征投资组合本身也是自然的风险模型输入；详见统计套利和风险分解部分。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1：对大规模横截面股票数据应用 PCA，并解读方差分解。
# - LO2：通过行业载荷分析，从经济含义角度解读特征投资组合。
# - LO3：实现层次 PCA（HPCA），提高因子的可解释性。
# - LO4：诊断残差持续性并分解投资组合风险，但不据此作出交易结论。
# - LO5：区分滚动 PCA 中的符号不确定性与子空间漂移。
#
# **预备条件**：完成 [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)；需要美国股票数据。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：[`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb)（行业 ETF 的 PCA 和 Bootstrap 稳定性）。
# - **后续内容**：第 18 章（基于因子的投资组合构建）。
# - **相关内容**：第 9.5 节（市场状态特征）。
#
# <a id="data-source"></a>
#
# ## 数据来源
# 美国股票（NASDAQ Data Link）；行业 ETF 收益仅用于描述性标注。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""特征投资组合：从美国股票中大规模提取 PCA 因子。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from data import load_etfs, load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
# 生产默认值（Papermill 会在 CI 测试时覆盖）
N_COMPONENTS = 10
MIN_OBSERVATIONS = 252
TOP_N_STOCKS = 500
START_DATE = "2006-01-01"
END_DATE = "2018-03-27"
ROLL_WINDOW = 252
ROLL_STEP = 21
N_ROLL_PCS = 5
FAST_HALFLIFE = 20
SLOW_HALFLIFE = 120
N_PROD_FACTORS = 5
DIAGONAL_SHRINKAGE = 0.10
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

print(f"Eigenportfolios: top {TOP_N_STOCKS} stocks, {START_DATE} to {END_DATE}, {N_COMPONENTS} PCs")

# %% [markdown]
# <a id="2-load-us-equities-data"></a>
#
# ## 2. 加载美国股票数据
#
# 美国股票数据集包含 1962–2018 年 3,199 只股票的复权 OHLCV 数据。

# %%
equities = load_us_equities(start_date=START_DATE, end_date=END_DATE)

print(f"Raw data: {len(equities):,} rows, {equities['symbol'].n_unique():,} assets")
print(f"Date range: {equities['timestamp'].min()} to {equities['timestamp'].max()}")

# %% [markdown]
# <a id="3-universe-selection-top-n-by-dollar-volume"></a>
#
# ## 3. 股票范围选择：按成交金额选取前 N 只
#
# 我们根据声明样本期内的平均成交金额选择流动性最高的股票。这是基于完整样本的描述性股票范围定义。不能将其用作点时交易股票池，因为后续观测会影响哪些股票符合条件。

# %%
dollar_volume = (
    equities.group_by("symbol")
    .agg(
        pl.col("adj_close").mean().alias("avg_price"),
        pl.col("volume").mean().alias("avg_volume"),
        pl.col("timestamp").count().alias("n_days"),
    )
    .with_columns((pl.col("avg_price") * pl.col("avg_volume")).alias("dollar_volume"))
    .filter(pl.col("n_days") >= MIN_OBSERVATIONS)
    .sort("dollar_volume", descending=True)
)

selected_assets = dollar_volume.head(TOP_N_STOCKS)["symbol"].to_list()
equities_universe = equities.filter(pl.col("symbol").is_in(selected_assets))
print(
    f"Selected {len(selected_assets)} assets (min {MIN_OBSERVATIONS} days), {len(equities_universe):,} rows"
)

# %% [markdown]
# <a id="4-compute-returns-and-create-return-matrix"></a>
#
# ## 4. 计算收益率并构造收益率矩阵

# %%
returns_long = (
    equities_universe.sort(["symbol", "timestamp"])
    .with_columns(pl.col("adj_close").pct_change().over("symbol").alias("return"))
    .drop_nulls(subset=["return"])
    .select(["timestamp", "symbol", "return"])
)

all_dates = returns_long.select("timestamp").unique().sort("timestamp")
n_total_days = len(all_dates)

# 要求覆盖率至少达到 90%
min_coverage = int(n_total_days * 0.9)
stock_coverage = (
    returns_long.group_by("symbol")
    .agg(pl.len().alias("n_days"))
    .filter(pl.col("n_days") >= min_coverage)
)
well_covered = stock_coverage["symbol"].to_list()

returns_filtered = returns_long.filter(pl.col("symbol").is_in(well_covered))
returns_wide = returns_filtered.pivot(on="symbol", index="timestamp", values="return").sort(
    "timestamp"
)

dates = returns_wide["timestamp"].to_pandas()
symbol_cols = [c for c in returns_wide.columns if c != "timestamp"]
returns_matrix = returns_wide.select(symbol_cols).to_pandas()

# 记录剩余缺失情况，并明确采用零填充作为协方差估计约定。
# 对存在缺口的股票以零填充可能会压低协方差；不能假定该影响可以忽略。
missing_share = returns_matrix.isna().to_numpy().mean()
returns_matrix = returns_matrix.fillna(0)
final_symbols = returns_matrix.columns.tolist()

print(
    f"Return matrix: {returns_matrix.shape[0]:,} days x {returns_matrix.shape[1]} stocks; "
    f"zero-filled cells: {missing_share:.2%}"
)

# %% [markdown]
# **NaN 处理**：通过 90% 覆盖率筛选后，缺失收益率以零填充。这会压低存在缺口股票的协方差，因此打印出的缺失单元格比例也是结果的一部分。生产级估计应将此处理约定与完整案例分析或缺失数据协方差估计器进行比较。

# %% [markdown]
# <a id="5-pca-extract-eigenportfolios"></a>
#
# ## 5. PCA：提取特征投资组合

# %%
scaler = StandardScaler()
returns_scaled = scaler.fit_transform(returns_matrix)

pca = PCA(n_components=N_COMPONENTS, random_state=SEED)
pca.fit(returns_scaled)
factor_scores = pca.transform(returns_scaled)

# 标准化空间中的特征向量 v 转换为原始收益率空间的权重时，需计算 v / sigma。按总敞口而非带符号的权重和进行归一化，并使 PC1 的方向与等权市场一致。
raw_weights = pca.components_ / scaler.scale_[None, :]
if raw_weights[0].sum() < 0:
    pca.components_[0] *= -1
    factor_scores[:, 0] *= -1
    raw_weights[0] *= -1
eigenweights = raw_weights / np.abs(raw_weights).sum(axis=1, keepdims=True)
factor_returns = returns_matrix.to_numpy() @ eigenweights.T

# %% [markdown]
# <a id="variance-decomposition"></a>
#
# ### 方差分解

# %%
explained_var = pca.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

print(
    f"Variance explained: PC1={explained_var[0]:.2%}; "
    f"first 5={cumulative_var[4]:.2%}; first 10={cumulative_var[-1]:.2%}"
)

# %% [markdown]
# **发现**：作为主导市场因子，PC1 单独就能解释总方差中相当大的比例。前 5 个主成分合计解释了约一半的横截面变异；超过 PC5 后，新增解释能力逐渐减弱。

# %% [markdown]
# <a id="6-scree-plot"></a>
#
# ## 6. 碎石图

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
bars = ax.bar(range(1, N_COMPONENTS + 1), explained_var * 100, color=COLORS["blue"], alpha=0.8)
ax_cumulative = ax.twinx()
(cumulative_line,) = ax_cumulative.plot(
    range(1, N_COMPONENTS + 1),
    cumulative_var * 100,
    "o-",
    color=COLORS["amber"],
    linewidth=2,
)
ax.set_xlabel("Principal component")
ax.set_ylabel("Individual variance explained (%)")
ax_cumulative.set_ylabel("Cumulative variance explained (%)")
ax_cumulative.set_ylim(0, 100)
ax.legend([bars, cumulative_line], ["Individual", "Cumulative"], loc="center right")
add_message_title(
    ax,
    "Variance explained per principal component",
    subtitle="Individual share on the left axis, cumulative on the right",
)
show_with_alt(
    fig,
    "A bar chart with component number on the horizontal axis. Each bar is that "
    "component's own share of standardized-return variance, read against the left "
    "vertical axis in percent, and a line over the bars gives the running cumulative "
    "share against a separate right axis, also in percent. The first bar is far taller "
    "than the rest.",
)
print(
    f"Variance explained: PC1 {explained_var[0]:.1%}, "
    f"first five cumulatively {cumulative_var[4]:.1%}"
)

# %% [markdown]
# <a id="7-eigenportfolio-loadings"></a>
#
# ## 7. 特征投资组合载荷
#
# PCA 特征向量定义投资组合权重。正负载荷共同构成多空因子组合。

# %%
loadings = pca.components_  # 标准化空间的特征向量，形状为 (components, stocks)
loadings_df = pd.DataFrame(
    loadings[:5].T, index=final_symbols, columns=[f"PC{i + 1}" for i in range(5)]
)

# %% [markdown]
# 每个特征向量都定义一组投资组合权重。第 $k$ 个特征投资组合的权重向量为：
#
# $$w_k = \frac{v_k}{\|v_k\|_1}$$
#
# 其中 $v_k$ 从标准化空间转换回原始收益率空间，$\|w_k\|_1=1$ 用于固定总敞口。L1 归一化并不会令带符号权重之和等于 1。

# %% [markdown]
# <a id="pc1-market-factor-top-and-bottom-weights"></a>
#
# ### PC1（市场因子）：权重最高与最低的股票

# %%
pc1_weights = pd.Series(eigenweights[0], index=final_symbols).sort_values()
weight_extremes = pd.concat([pc1_weights.head(10), pc1_weights.tail(10)]) * 100
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
bar_colors = [COLORS["negative"] if value < 0 else COLORS["blue"] for value in weight_extremes]
ax.barh(weight_extremes.index, weight_extremes.values, color=bar_colors, alpha=0.85)
zero_line(ax, axis="x")
ax.set_xlabel("Gross-normalized portfolio weight (%)")
add_message_title(
    ax,
    "Largest and smallest PC1 eigenportfolio weights",
    subtitle="Ten of each, in raw-return space, gross exposure normalised to one",
)
show_with_alt(
    fig,
    "A horizontal bar chart of twenty stock tickers, the ten with the smallest PC1 "
    "weight and the ten with the largest, ordered from smallest at the bottom. The "
    "horizontal axis is the gross-normalised portfolio weight in percent, with a line "
    "at zero; bars are coloured red where the weight is negative and navy where it is "
    "positive.",
)

# %% [markdown]
# **解读**：PC1 权重大多为正，符合其作为广泛市场模式的定位。权重大小表示 PCA 投资组合权重，并非 CAPM beta；若要赋予经济含义，需要另行使用公司特征或预先指定市场回归。

# %% [markdown]
# <a id="8-sector-loading-heatmap-figure-143"></a>
#
# ## 8. 行业载荷热力图（图 14.3）
#
# 为了从经济含义角度解读特征投资组合，我们根据股票与行业 ETF 的相关性，将股票映射到近似的 GICS 行业。此数据驱动方法无需外部行业查询表。

# %%
# 加载相同期间的行业 ETF 收益率
sector_etfs = {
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

etf_data = load_etfs(
    symbols=list(sector_etfs.keys()), start_date=START_DATE, end_date=END_DATE
).select(["timestamp", "symbol", "close"])

etf_prices = (
    etf_data.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)
etf_returns = etf_prices.pct_change().dropna()

# %% [markdown]
# <a id="map-stocks-to-sectors-via-correlation"></a>
#
# ### 根据相关性映射股票所属行业
#
# 根据重叠收益日期上的相关性，将每只股票分配给相关性最高的行业 ETF，从而得到数据驱动的行业分类。

# %%
# 对齐股票与 ETF 收益率的日期
equities_returns_pd = returns_matrix.copy()
equities_returns_pd.index = dates.values[: len(equities_returns_pd)]

overlap_dates = sorted(set(equities_returns_pd.index) & set(etf_returns.index))
equities_aligned = equities_returns_pd.loc[overlap_dates]
etf_aligned = etf_returns.loc[overlap_dates]

# 向量化相关性计算：corrwith 一次即可计算各列相关性
sector_corr = pd.DataFrame(
    {
        etf: equities_aligned.corrwith(etf_aligned[etf])
        for etf in sector_etfs
        if etf in etf_aligned.columns
    }
)

sector_assignment = sector_corr.idxmax(axis=1).map(sector_etfs)
sector_assignment.name = "Sector"

print(
    f"Sector proxy labels: {sector_assignment.notna().sum()} stocks across "
    f"{sector_assignment.nunique()} sectors and {len(overlap_dates)} overlapping dates"
)

# %% [markdown]
# <a id="compute-mean-loadings-by-sector"></a>
#
# ### 按行业计算平均载荷

# %%
# 在载荷数据中加入行业，并按行业计算均值
loadings_with_sector = loadings_df.copy()
loadings_with_sector["Sector"] = sector_assignment.reindex(loadings_with_sector.index)

sector_loadings = loadings_with_sector.groupby("Sector")[["PC1", "PC2", "PC3", "PC4", "PC5"]].mean()

# 按 PC1 载荷排序行业，以便清晰展示
sector_loadings = sector_loadings.sort_values("PC1", ascending=False)

# %%
# 图 14.3：行业载荷热力图
loading_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
limit = float(np.abs(sector_loadings.to_numpy()).max())
image = ax.imshow(
    sector_loadings.to_numpy(), cmap=loading_cmap, vmin=-limit, vmax=limit, aspect="auto"
)
ax.set_xticks(range(sector_loadings.shape[1]), sector_loadings.columns)
ax.set_yticks(range(sector_loadings.shape[0]), sector_loadings.index)
for row in range(sector_loadings.shape[0]):
    for col in range(sector_loadings.shape[1]):
        value = sector_loadings.iloc[row, col]
        text_color = COLORS["silver"] if abs(value) > 0.55 * limit else COLORS["neutral"]
        ax.text(
            col,
            row,
            f"{value:+.3f}",
            ha="center",
            va="center",
            fontsize=8,
            color=text_color,
        )
fig.colorbar(image, ax=ax, label="Mean standardized-space loading")
add_message_title(
    ax,
    "Mean component loading by sector",
    subtitle="Full-sample ETF-correlation sector proxies",
)
show_with_alt(
    fig,
    "A heatmap with sector on the vertical axis and component on the horizontal, each cell the "
    "mean loading of that sector's stocks on that component, printed in the cell as well as "
    "shaded on a diverging scale centred at zero. A colour bar gives the scale.",
)

# %% [markdown]
# **如何解读**：每次查看一列，并回答两个问题：所有行业的载荷是否都位于零的同一侧，还是被该列分成两组？符号相同的一列表示共同方向；符号相反的一列表示对比，而载荷位于两端的行业说明了对比双方。
#
# 此处第一主成分表示共同方向，单元格中也打印了数值，因此可以核查聚类结果，而非只能听取结论。后续主成分代表不同对比；具体哪种对比落在某个主成分上并不固定——主成分按方差排序，因此在该样本中数值较大的对比会排在较小的对比之前。本节要避免的错误，正是把熟悉的经济标签强行赋给固定的主成分编号。这一排序取决于股票范围和样本期间：在 2006–2018 年美国成交额前 500 只股票面板中，商品敞口主导 PC2，因为能源和材料行业收益存在广泛市场之外的共同驱动因素。更高阶的主成分则捕捉更加细致的行业倾斜。

# %% [markdown]
# <a id="9-eigenportfolio-score-trajectories"></a>
#
# ## 9. 特征投资组合得分轨迹
#
# 标准化 PCA 得分不能像收益率那样进行复合。因此，我们将第 7 节得到的总敞口归一化原始收益率空间权重，应用于每日股票收益率。这些结果是实际的样本内投资组合收益。PC2 及之后主成分的符号仍是约定的，因此这些轨迹仅供描述，不是样本外表现估计。

# %%
factor_returns_df = pd.DataFrame(
    {f"PC{i + 1}": factor_returns[:, i] for i in range(N_COMPONENTS)},
    index=dates.values[: len(factor_scores)],
)

cum_factors = (1 + factor_returns_df[["PC1", "PC2", "PC3", "PC4", "PC5"]]).cumprod()

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
for i, col in enumerate(cum_factors.columns):
    ax.plot(
        cum_factors.index,
        cum_factors[col],
        label=f"{col} ({explained_var[i]:.1%})",
        linewidth=1.5 if i < 2 else 1,
        color=[
            COLORS["blue"],
            COLORS["amber"],
            COLORS["copper"],
            COLORS["slate"],
            COLORS["positive"],
        ][i],
    )

ax.set_xlabel("Date")
ax.set_ylabel("Growth of $1")
ax.legend(loc="upper left")
ax.axhline(y=1, color=COLORS["neutral"], linestyle="--", alpha=0.5)
add_message_title(
    ax,
    "Cumulative return of each eigenportfolio",
    subtitle="In-sample gross-normalized eigenportfolio returns, 2006-2018",
)
show_with_alt(
    fig,
    "A line chart of the growth of one dollar against date, one line per component, on a shared "
    "axis with a dashed line at one. The legend names each component with its share of variance "
    "explained.",
)

# %% [markdown]
# **发现**：PC1 在原始收益率空间中的权重大多为正，因此跟踪广泛股票市场。PC2 到 PC5 是多空组合，其收益路径取决于主成分的任意符号方向，因而不代表经济预测方向。因子历史上的市场状态切换模型见第 9.4 节（HMM）。

# %% [markdown]
# <a id="10-factor-characteristics"></a>
#
# ## 10. 因子特征

# %%
factor_stats = pd.DataFrame(
    {
        "Annualized volatility": factor_returns_df.iloc[:, :5].std() * np.sqrt(252),
        "Skew": factor_returns_df.iloc[:, :5].skew(),
        "Excess kurtosis": factor_returns_df.iloc[:, :5].kurtosis(),
    }
)
print(
    "Eigenportfolio annualized volatility: "
    + ", ".join(f"{idx}={value:.1%}" for idx, value in factor_stats.iloc[:, 0].items())
)

# %% [markdown]
# **解读**：总敞口归一化后的组合是有效的收益率序列，但各主成分的归一化尺度不同，因此其波动率排名未必与标准化得分的特征值排名一致。样本内平均收益或 Sharpe 不是预测。风险溢价需要单独指定阶段 2 因子溢价预测器，并进行点时评估。

# %% [markdown]
# <a id="11-market-factor-validation"></a>
#
# ## 11. 市场因子验证

# %%
market_return = returns_matrix.mean(axis=1).values
pc1_return = factor_returns[:, 0]
market_corr = np.corrcoef(pc1_return, market_return)[0, 1]

print(f"Correlation(PC1, Equal-Weight Market): {market_corr:.4f}")
print(f"PC1 variance explained: {explained_var[0]:.1%}")

# %% [markdown]
# 上方打印的相关系数就是本节关注的全部内容：它衡量第一特征投资组合的收益率序列与等权市场的共同变动程度。这是线性关联度量，而非分解——它不会把特征投资组合拆分为市场部分和剩余部分；将其平方得到的则是单预测变量回归中的共同方差占比，是另一个不同的量。解读 notebook 其他位置对 PC1 的说明前，应先查看该数值。
#
# 无论相关系数是多少，PCA 载荷表示共同因子敞口，而非 CAPM beta。Beta 是相对于预先指定的市场组合定义并通过回归估计的；这里的载荷则是样本协方差矩阵的特征向量。二者都不意味着该敞口已被定价。

# %% [markdown]
# <a id="12-hierarchical-pca-hpca"></a>
#
# ## 12. 层次 PCA（HPCA）
#
# 标准 PCA 会在全局范围内提取方差最大的因子，但高阶主成分在经济意义上可能难以解释。Avellaneda（2019）提出的层次 PCA 通过引入已知的经济结构来解决这一问题。
#
# **步骤 1**：在每个行业内部进行 PCA，分别识别科技股、金融股等行业的主导因子。
#
# **步骤 2**：对行业层面的因子再次进行 PCA，以捕捉跨行业动态。
#
# > **HPCA ≠ HRP。** 层次 PCA 用于发现因子；层次风险平价（第 19 章）用于构建投资组合。二者名称相似，目的不同。

# %%
# 步骤 1：行业内部 PCA
sector_factors = {}
sectors_with_data = sector_assignment.dropna().unique()
# 每个行业至少需要 10 只股票，PCA 结果才有意义
valid_sectors = [s for s in sectors_with_data if (sector_assignment == s).sum() >= 10]

for sector in sorted(valid_sectors):
    sector_stocks = sector_assignment[sector_assignment == sector].index.tolist()
    sector_stocks = [s for s in sector_stocks if s in returns_matrix.columns]
    if len(sector_stocks) < 10:
        continue

    sector_returns = returns_matrix[sector_stocks]
    sector_scaled = StandardScaler().fit_transform(sector_returns)

    # 提取各行业的第一因子
    sector_pca = PCA(n_components=1, random_state=SEED)
    sector_factor = sector_pca.fit_transform(sector_scaled)
    sector_factors[sector] = sector_factor.flatten()

print(f"HPCA Step 1: Extracted intra-sector factors for {len(sector_factors)} sectors")
print(
    "Sector counts: "
    + ", ".join(
        f"{sector}={(sector_assignment == sector).sum()}" for sector in sorted(valid_sectors)
    )
)

# %%
# 步骤 2：跨行业 PCA
sector_factor_matrix = pd.DataFrame(sector_factors)

# 标准化行业因子
sector_scaler = StandardScaler()
sector_scaled = sector_scaler.fit_transform(sector_factor_matrix)

# 对行业层面的因子进行 PCA
n_cross = min(5, len(sector_factors))
hpca = PCA(n_components=n_cross, random_state=SEED)
hpca.fit(sector_scaled)

# 显示跨行业载荷
hpca_loadings = pd.DataFrame(
    hpca.components_.T,
    index=sector_factor_matrix.columns,
    columns=[f"HPCA{i + 1}" for i in range(n_cross)],
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
hpca_limit = float(np.abs(hpca_loadings.to_numpy()).max())
image = ax.imshow(
    hpca_loadings.to_numpy(), cmap=loading_cmap, vmin=-hpca_limit, vmax=hpca_limit, aspect="auto"
)
ax.set_xticks(range(n_cross), hpca_loadings.columns)
ax.set_yticks(range(len(hpca_loadings)), hpca_loadings.index)
for row in range(hpca_loadings.shape[0]):
    for col in range(hpca_loadings.shape[1]):
        value = hpca_loadings.iloc[row, col]
        text_color = COLORS["silver"] if abs(value) > 0.55 * hpca_limit else COLORS["neutral"]
        ax.text(col, row, f"{value:+.2f}", ha="center", va="center", color=text_color)
fig.colorbar(image, ax=ax, label="Cross-sector loading")
add_message_title(
    ax,
    "Cross-sector HPCA loadings by sector",
    subtitle="Step 2 components over the Step 1 sector factors on the vertical axis",
)
show_with_alt(
    fig,
    "A heatmap with sector on the vertical axis and cross-sector HPCA component on the horizontal. "
    "Each cell is the loading of that sector's first-stage factor on that component, printed in the "
    "cell and shaded on a diverging scale centred at zero, with a colour bar.",
)

# %% [markdown]
# **如何解读**：每行表示一个行业的阶段 1 因子，每列表示一个阶段 2 主成分，因此应按列向下阅读。若一列载荷符号相同，表示各行业沿共同方向变动；若一列同时包含正负载荷，则表示一组行业与另一组相对，具体分组可从单元格数值看出。与普通 PCA 相比，HPCA 在此处带来的优势是命名：行对应有名称的行业，而非匿名股票，因此可以直接从图中读出行业间对比，而不必根据成分推断。

# %% [markdown]
# <a id="13-statistical-arbitrage-residual-analysis"></a>
#
# ## 13. 统计套利：残差分析
#
# 将个股收益率对前 K 个特征投资组合进行回归，可分离出被假设为均值回归的残差。我们估计 Ornstein–Uhlenbeck 过程的半衰期：
#
# $$t_{1/2} = -\frac{\ln 2}{\ln |\phi|}$$
#
# 其中 $\phi$ 为 AR(1) 斜率。若 $0 < \phi < 1$，可转换为 OU 过程的半衰期；负斜率意味着符号交替，因此只报告斜率，不计算 OU 半衰期。
#
# **注意**：均值回归参数在样本外并不稳定，交易成本通常会超过任何理论优势。

# %%
# 选取少量股票作为示例
sample_stocks = rng.choice(final_symbols, size=min(5, len(final_symbols)), replace=False).tolist()
n_factors_regress = 5

# 将各股票收益率对前 K 个特征投资组合进行回归
residuals_dict = {}
for stock in sample_stocks:
    y = returns_matrix[stock].values
    X = factor_scores[:, :n_factors_regress]
    reg = LinearRegression().fit(X, y)
    residuals_dict[stock] = y - reg.predict(X)

residuals_df = pd.DataFrame(residuals_dict, index=dates.values[: len(factor_scores)])

# %%
# 根据残差自相关估计 OU 半衰期
halflife_results = []
for stock in sample_stocks:
    resid = residuals_df[stock].values
    # 使用含截距的 OLS 估计 AR(1) 斜率
    resid_lag = resid[:-1]
    resid_cur = resid[1:]
    phi = float(LinearRegression().fit(resid_lag[:, None], resid_cur).coef_[0])
    halflife = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
    halflife_results.append({"Stock": stock, "AR(1) Coeff": phi, "Half-Life (days)": halflife})

halflife_df = pd.DataFrame(halflife_results).set_index("Stock")
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
colors = [
    COLORS["blue"] if value > 0 else COLORS["negative"] for value in halflife_df["AR(1) Coeff"]
]
ax.barh(halflife_df.index, halflife_df["AR(1) Coeff"], color=colors, alpha=0.85)
zero_line(ax, axis="x")
ax.set_xlabel("AR(1) slope")
add_message_title(
    ax,
    "One-day AR(1) slope of each seeded stock's residual",
    subtitle="Five seeded stocks; full-sample diagnostic, not a tradable mean-reversion estimate",
)
show_with_alt(
    fig,
    "A horizontal bar chart with one bar per seeded stock, its length the AR(1) slope of that "
    "stock's residual series, against a dashed line at zero. Bars are red where the slope is "
    "negative and navy where it is positive.",
)

# %% [markdown]
# **解读**：在该随机种子对应的样本中，斜率接近零表示残差几乎没有一日持续性。负斜率不满足正 $\phi$ 的 OU 半衰期公式。由于模型在全样本上拟合、股票随机选择，且没有考虑交易成本进行样本外评估，因此无法据此得出交易结论。

# %% [markdown]
# <a id="14-risk-decomposition"></a>
#
# ## 14. 风险分解
#
# 任一投资组合的总风险都可以分解为其对正交特征投资组合的敞口（beta），从而以数据驱动的方式观察潜在风险驱动因素。

# %%
# 示例：由 20 只随机选取股票构成的等权投资组合
portfolio_stocks = rng.choice(
    final_symbols, size=min(20, len(final_symbols)), replace=False
).tolist()
portfolio_returns = returns_matrix[portfolio_stocks].mean(axis=1).values

# 对五个实际的总敞口归一化特征投资组合收益率序列进行回归。
X_factors = factor_returns[:, :5]
reg_portfolio = LinearRegression().fit(X_factors, portfolio_returns)

factor_var = np.var(X_factors * reg_portfolio.coef_[None, :], axis=0)
residual_var = np.var(portfolio_returns - reg_portfolio.predict(X_factors))
total_var = np.var(portfolio_returns)

decomp = pd.DataFrame(
    {
        "Beta": reg_portfolio.coef_,
        "Factor Variance Contrib (1e-5)": factor_var * 1e5,
        "% of Total Var": factor_var / total_var * 100,
    },
    index=[f"PC{i + 1}" for i in range(5)],
)
decomp.loc["Residual"] = [np.nan, residual_var * 1e5, residual_var / total_var * 100]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.bar(
    decomp.index,
    decomp["% of Total Var"],
    color=[COLORS["blue"]] * 5 + [COLORS["neutral"]],
    alpha=0.85,
)
ax.set_ylabel("Share of total variance (%)")
ax.set_xlabel("Risk component")
add_message_title(
    ax,
    "Share of the seeded portfolio's variance by risk component",
    subtitle="In-sample decomposition of an equal-weight 20-stock portfolio",
)
show_with_alt(
    fig,
    "A bar chart with one bar per risk component and a final bar for the residual, each bar the "
    "share of the seeded portfolio's total variance in percent.",
)

# %% [markdown]
# **发现**：在该随机种子下的投资组合中，市场因子（PC1）占据主导风险，解释了总方差中最大的部分。这是样本内归因，并非通用的 80–90% 范围，也不是对冲建议。残差表示前五个拟合主成分未能覆盖的变异。

# %% [markdown]
# <a id="15-eigenvector-stability-cosine-similarity-and-procrustes-rotation"></a>
#
# ## 15. 特征向量稳定性：余弦相似度与 Procrustes 旋转
#
# 当相邻窗口的特征值大小接近时，滚动 PCA 的载荷可能会“翻转”。这是数学上的不稳定现象，而非结构变化，会导致下游资产配置出现虚假的换手率。我们先通过余弦相似度诊断，再使用 Procrustes 旋转进行修正（第 14.3 节）。

# %%
# 滚动 PCA 并按月重新估计；每个窗口都在其显示月份之前结束。
loading_history = []
loading_dates = []
for end_idx in range(ROLL_WINDOW, len(returns_matrix), ROLL_STEP):
    window = returns_matrix.iloc[end_idx - ROLL_WINDOW : end_idx].values
    valid_cols = ~np.isnan(window).any(axis=0)
    if valid_cols.sum() < N_ROLL_PCS + 5:
        continue
    window_clean = window[:, valid_cols]
    roll_scaler = StandardScaler()
    window_scaled = roll_scaler.fit_transform(window_clean)
    roll_pca = PCA(n_components=N_ROLL_PCS, random_state=SEED)
    roll_pca.fit(window_scaled)
    loading_history.append(roll_pca.components_)
    loading_dates.append(dates.iloc[end_idx])

print(f"Rolling PCA: {len(loading_history)} windows, {N_ROLL_PCS} components each")

# %%
# 连续窗口中编号相同特征向量之间的带符号和绝对余弦相似度。
signed_cosine = np.zeros((len(loading_history) - 1, N_ROLL_PCS))
for t in range(len(loading_history) - 1):
    for k in range(N_ROLL_PCS):
        v1 = loading_history[t][k]
        v2 = loading_history[t + 1][k]
        signed_cosine[t, k] = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

absolute_cosine = np.abs(signed_cosine)
sign_flip_counts = (signed_cosine < 0).sum(axis=0)
low_stability_counts = (absolute_cosine < 0.8).sum(axis=0)
print(
    "Raw rolling diagnostics: "
    + ", ".join(
        f"PC{k + 1} flips={sign_flip_counts[k]}, |cos|<0.8={low_stability_counts[k]}"
        for k in range(N_ROLL_PCS)
    )
)

# %% [markdown]
# **发现**：带符号的诊断指标可以区分任意符号翻转与真正的载荷不稳定。绝对值诊断将 $v$ 和 $-v$ 视为等价；若其值低于 0.8，则表示存在单纯符号修正无法解决的旋转或主成分互换。

# %% [markdown]
# <a id="aligning-each-windows-basis-to-the-one-before-it"></a>
#
# ### 将每个窗口的基底与前一窗口对齐
#
# Procrustes 旋转可消除坐标歧义。每个 `loading_history[t]` 的形状为 (K, N)，表示主成分 × 资产；因此因子基底是其转置 $B_t$，形状为 (N, K)。在因子空间中，对齐操作求解：
#
# $$\min_{R:\; R^\top R = I_K} \; \lVert B_t R - B_{t-1} \rVert_F$$
#
# 其闭式解为对 $B_t^\top B_{t-1}$ 进行 SVD 后得到的 $R = UV^\top$。注意 $R$ 的形状：它是 $K \times K$，表示 K 维因子空间中的旋转，而非资产空间中的 $N \times N$ 旋转。

# %%
#
# 在下游使用前，还必须对因子得分和因子协方差应用相同坐标旋转；此处旋转仅用于诊断载荷稳定性。

aligned_bases = [loading_history[0].T]
procrustes_sim = np.zeros((len(loading_history) - 1, N_ROLL_PCS))

for t in range(1, len(loading_history)):
    prev_basis = aligned_bases[-1]
    curr_basis = loading_history[t].T  # (N, K)
    # 将当前因子基底映射到前一已对齐坐标系中的 K × K 旋转矩阵
    U, _, Vt = np.linalg.svd(curr_basis.T @ prev_basis)
    rotation = U @ Vt  # (K, K)，正交矩阵
    aligned_basis = curr_basis @ rotation  # (N, K)
    aligned_bases.append(aligned_basis)
    for k in range(N_ROLL_PCS):
        v1 = prev_basis[:, k]
        v2 = aligned_basis[:, k]
        procrustes_sim[t - 1, k] = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# %%
# 比较对齐前后的结果
fig, axes = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharex=True, sharey=True, constrained_layout=True
)
palette = [
    COLORS["blue"],
    COLORS["amber"],
    COLORS["negative"],
    COLORS["positive"],
    COLORS["copper"],
]
for k in range(N_ROLL_PCS):
    axes[0].plot(loading_dates[1:], signed_cosine[:, k], label=f"PC{k + 1}", color=palette[k])
    axes[1].plot(loading_dates[1:], procrustes_sim[:, k], label=f"PC{k + 1}", color=palette[k])
for ax in axes:
    ax.axhline(0.8, color=COLORS["neutral"], linestyle="--", alpha=0.6)
    zero_line(ax)
    ax.legend(fontsize=8, loc="lower left", ncol=5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Signed cosine")
axes[1].set_xlabel("Window end date")
add_message_title(
    axes[0],
    "Signed cosine between adjacent windows, raw eigenvectors",
    subtitle="Trailing 252-day windows, re-estimated every 21 observations",
)
add_message_title(
    axes[1],
    "Signed cosine between adjacent windows, after Procrustes alignment",
    subtitle="Remaining departures from 1 reflect changes in the top-five factor subspace",
)
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis of window end dates. Each plots the signed cosine "
    "between a component's eigenvector in adjacent windows, one line per component, on a vertical "
    "axis from minus one to one with reference lines at zero and at the agreement threshold. The "
    "upper panel uses the raw eigenvectors and the lower the Procrustes-aligned ones.",
)

# %% [markdown]
# **如何解读图形**：Procrustes 旋转是因子空间中的 $K \times K$ 正交变换，而非资产空间中的 $N \times N$ 旋转。将相邻窗口对齐，可以消除保留子空间内部任意的符号变化和旋转；但这既不能证明有名称的主成分稳定，也不能单独定义生产级投资组合权重。下游协方差模型必须对得分和因子协方差进行一致旋转，同时继续监控子空间漂移。

# %% [markdown]
# <a id="16-two-stage-production-pca"></a>
#
# ## 16. 生产级 PCA 的双阶段估计
#
# 生产级风险模型会区分快慢两种动态：波动率在较短时间尺度（天）内迅速变化，而相关结构在较长时间尺度（月）上缓慢变化。Paleologo（2025，第 7 章）提出的双阶段流程用于分离二者：阶段 1 捕捉短期波动率，阶段 2 估计稳定的相关性因子结构。

# %%
# 这是截至 END_DATE 时点的估计，并非历史回测。
ret_np = returns_matrix.values
T_full, N_full = ret_np.shape


def exp_weights(length, half_life):
    ages = np.arange(length)[::-1]
    weights = np.exp(-np.log(2) * ages / half_life)
    return weights / weights.sum()


def weighted_covariance(values, weights):
    mean = np.average(values, axis=0, weights=weights)
    centered = values - mean
    covariance = (centered * np.sqrt(weights[:, None])).T @ (centered * np.sqrt(weights[:, None]))
    return covariance, mean


# 阶段 1：估计快速协方差，再移除五个共同成分并计算残差波动率。
fast_weights = exp_weights(T_full, FAST_HALFLIFE)
fast_cov, _ = weighted_covariance(ret_np, fast_weights)
fast_eigenvalues, fast_eigenvectors = np.linalg.eigh(fast_cov)
fast_order = np.argsort(fast_eigenvalues)[::-1]
fast_eigenvalues = fast_eigenvalues[fast_order]
fast_eigenvectors = fast_eigenvectors[:, fast_order]
fast_common = (
    fast_eigenvectors[:, :N_PROD_FACTORS]
    @ np.diag(fast_eigenvalues[:N_PROD_FACTORS])
    @ fast_eigenvectors[:, :N_PROD_FACTORS].T
)
fast_residual_raw = np.clip(np.diag(fast_cov - fast_common), 1e-10, None)
fast_residual_var = (1 - DIAGONAL_SHRINKAGE) * fast_residual_raw + DIAGONAL_SHRINKAGE * np.median(
    fast_residual_raw
)
idio_vol = np.sqrt(fast_residual_var)

print(
    f"Stage 1: {FAST_HALFLIFE}-day half-life; median residual volatility={np.median(idio_vol):.4%}"
)

# %%
# 阶段 2：基于快速残差波动率归一化后的收益率，估计慢速协方差。
slow_weights = exp_weights(T_full, SLOW_HALFLIFE)
ret_normalized = ret_np / idio_vol[None, :]
slow_cov, _ = weighted_covariance(ret_normalized, slow_weights)
slow_eigenvalues, slow_eigenvectors = np.linalg.eigh(slow_cov)
slow_order = np.argsort(slow_eigenvalues)[::-1]
slow_eigenvalues = slow_eigenvalues[slow_order]
slow_eigenvectors = slow_eigenvectors[:, slow_order]

# 指数加权样本的有效观测数较少。使用该有效样本量计算受 BBP 启发的阈值，随后仅保留超过估计噪声尺度的特征值超额。
effective_t = 1 / np.square(slow_weights).sum()
noise_scale = float(np.median(np.diag(slow_cov)))
mp_upper = noise_scale * (1 + np.sqrt(N_full / effective_t)) ** 2
n_above_edge = int((slow_eigenvalues > mp_upper).sum())
n_signal = max(1, min(N_PROD_FACTORS, n_above_edge))
signal_eigenvalues = np.clip(slow_eigenvalues[:n_signal] - noise_scale, 0, None)

print(
    f"Stage 2: {n_above_edge} components clear the edge; {n_signal} retained; "
    f"BBP-informed upper edge={mp_upper:.2f}, effective T={effective_t:.1f}, N={N_full}"
)

# %%
# 重构协方差：Ω = D_σ (B Ω_f B^T + Ω_ε) D_σ
B = slow_eigenvectors[:, :n_signal]
Omega_f = np.diag(signal_eigenvalues)
common_cov = B @ Omega_f @ B.T
omega_eps_raw = np.clip(np.diag(slow_cov - common_cov), 1e-10, None)
omega_eps = (1 - DIAGONAL_SHRINKAGE) * omega_eps_raw + DIAGONAL_SHRINKAGE * np.median(omega_eps_raw)

cov_prod = np.diag(idio_vol) @ (B @ Omega_f @ B.T + np.diag(omega_eps)) @ np.diag(idio_vol)
std_cov = np.cov(ret_np.T)
standard_condition = np.linalg.cond(std_cov)
two_stage_condition = np.linalg.cond(cov_prod)

print(
    f"Condition number: standard={standard_condition:.0f}, two-stage={two_stage_condition:.0f}; "
    f"ratio={standard_condition / two_stage_condition:.1f}x"
)

shown = min(20, len(slow_eigenvalues))
spectrum_colors = [
    COLORS["blue"]
    if i < n_signal
    else COLORS["amber"]
    if slow_eigenvalues[i] > mp_upper
    else COLORS["silver_muted"]
    for i in range(shown)
]

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
axes[0].bar(
    np.arange(1, shown + 1),
    slow_eigenvalues[:shown],
    color=spectrum_colors,
)
axes[0].axhline(mp_upper, color=COLORS["amber"], linestyle="--", label="BBP-informed edge")
axes[0].set_xlabel("Slow-covariance component")
axes[0].set_xlim(0.5, shown + 0.5)
axes[0].set_xticks([1, 5, 10, 15, 20])
axes[0].set_yscale("log")
axes[0].set_ylabel("Eigenvalue (log scale)")
axes[0].legend()
add_message_title(
    axes[0],
    "Eigenvalue spectrum against the BBP-informed noise edge",
    subtitle="Top 20 eigenvalues; blue retained, amber above edge but beyond the five-factor cap",
)
# 使用从零开始的线性坐标轴，而非上方面板的对数尺度。若两个柱子的比值较小，在不从零开始的对数轴上会呈现出很大的视觉差异，读者无法仅从柱形看出这一点。
axes[1].bar(
    ["Sample", "Two-stage"],
    [standard_condition, two_stage_condition],
    color=[COLORS["neutral"], COLORS["blue"]],
)
axes[1].set_ylim(0, 1.15 * max(standard_condition, two_stage_condition))
axes[1].set_ylabel("Covariance condition number")
for x, value in enumerate([standard_condition, two_stage_condition]):
    axes[1].text(x, value, f"{value:,.0f}", ha="center", va="bottom")
add_message_title(
    axes[1],
    "Covariance condition number, sample against two-stage",
    subtitle="Numerical conditioning is a diagnostic, not out-of-sample validation",
)
show_with_alt(
    fig,
    "Two stacked panels. The upper is a bar chart of the leading eigenvalues on a logarithmic "
    "axis against component number, coloured by whether the component is retained, with a dashed "
    "horizontal line at the informed edge. The lower is a two-bar chart comparing the covariance "
    "condition number of the sample estimate against the two-stage estimate, on a linear "
    "axis from zero with each bar labelled with its value, so the bars' relative heights "
    "are the ratio between them.",
)

# %% [markdown]
# **发现**：截至期末的估计将快速变化的残差波动率与缓慢加权的因子结构分开，保留高于依据 BBP 确定的噪声边界的特征值超额，并将剩余方差放在对角线上。其条件数与等权重的样本协方差不同。但该数值诊断并不能证明实际投资组合风险更低；这需要在第 17 章进行点时 walk-forward 比较。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **第一特征投资组合代表市场模式，上方相关系数显示其接近程度。** 这是对协方差结构的描述，不是 CAPM beta，也不意味着该方向已被定价；本 notebook 不检验这些内容。
# 2. **某种对比落在哪个主成分上取决于样本。** 主成分按方差排序，因此在当前股票范围和期间中偶然较大的对比会排在较小对比前面；给主成分命名前，应先查看上方热力图，确认每列实际包含哪些行业。在本面板上，常见的防御性与周期性行业轮动并未出现在读者可能预期的位置（公用事业、必需消费品和医疗保健为正，金融、能源和材料为负）。去除市场因子后，哪些共同驱动因素占主导，会影响标签解释。
# 3. **HPCA 改善了因子命名**：两步层次 PCA 揭示了有行业名称的对比，而基于全样本 ETF 相关性进行的标签仍是代理分类，并非点时 GICS 数据。
# 4. **特征向量稳定性**：带符号余弦相似度揭示任意翻转，绝对余弦相似度揭示旋转和互换。相邻窗口间的 $K \times K$ Procrustes 对齐可以消除坐标歧义，但下游使用时仍须一致地旋转得分和因子协方差。
# 5. **双速协方差估计**：可以将快速残差波动率与缓慢变化的归一化协方差结合，并使用依据 BBP 确定的噪声阈值。条件数改善本身并不能证明样本外投资组合风险更低。
# 6. **风险分解**：在固定随机种子的 20 只股票示例中，PC1 是方差最大的成分，但其拟合占比取决于样本和投资组合。
#
# <a id="stage-1-outputs-feed-stage-2"></a>
#
# ### 阶段 1 输出传递给阶段 2
#
# 全样本 PCA、HPCA、残差和风险分析都属于阶段 1 的描述性分析。最后的截至期末协方差示例是一种风险估计适配器，仍然不是收益率预测。双阶段框架（图 14.9）将拟合后的因子和载荷作为阶段 2 预测器的输入，以预测因子溢价；之后阶段 3 映射器再将预测转换为各资产的信号。若阶段 2 采用最简单的样本均值，PCA 就会退化为每项资产的历史均值预测——可用作基线，但不能算有意义的预测器。更进一步的阶段 2 预测器（AR(1)、EWMA、机器学习）见 [`04_ipca`](04_ipca.ipynb)。
#
# **下一步**：
# - 若要端到端演示由特征决定载荷的阶段 1+2+3，请参阅 [`04_ipca`](04_ipca.ipynb)。
# - 若要在公司特征上应用 IPCA 和 CAE，请参阅 [`08_latent_factors`](../case_studies/us_firm_characteristics/08_latent_factors.ipynb)。
# - 若要在期货上进行跨资产 PCA，请参阅 [`10_latent_factors`](../case_studies/cme_futures/10_latent_factors.ipynb)。
