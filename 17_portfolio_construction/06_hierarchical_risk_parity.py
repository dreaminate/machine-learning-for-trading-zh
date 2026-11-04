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
# <a id="hierarchical-risk-parity-hrp"></a>
#
# # 层次风险平价（HRP）
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 演示层次风险平价。这是一种由 Marcos López de Prado 提出的现代组合构建方法，通过聚类、准对角化和递归二分降低对噪声协方差估计的敏感性。
#
# **学习目标**：
# - 理解经典 MVO 在实践中为何可能不稳定（“Markowitz 魔咒”）。
# - 实现 HRP 的三个步骤：聚类、准对角化和递归二分。
# - 使用树状图可视化资产层次结构。
# - 运行向前滚动回测，将 HRP 与收缩 MVO 及启发式配置器进行比较，并结合资产数与观测数之比解读排名；该比例会影响 HRP 在何种情况下更有帮助。
#
# **书中对应内容**：第17章第17.6节（使用层次风险平价优化稳定性）。
#
# **前置条件**：`02_mean_variance_optimization`、ETF 价格数据。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""层次风险平价：对资产进行聚类，并按方差倒数配置。"""

import hashlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import HTML, display
from ml4t.backtest import (
    BacktestConfig,
    CommissionType,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.config import SlippageType
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.visualization import create_portfolio_dashboard
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from case_studies.utils.backtest_loaders import compute_allocator_metrics
from case_studies.utils.registry.queries import load_prediction_index
from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试覆盖这些数值
START_DATE = "2010-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

# 在向前滚动回测中跟踪配置器回退次数。
fallback_count: dict[str, int] = {}

# %% [markdown]
# <a id="2-where-mean-variance-optimization-is-fragile"></a>
#
# ## 2. 均值-方差优化为何不稳定
#
# 均值-方差优化需要对估计协方差矩阵求逆。求逆会放大最小的特征值，而样本对这些特征值的估计最差，因此输入的微小误差都可能引起权重的巨大变化。资产数与观测数之比越大，不稳定性越严重：有 $N$ 项资产、$T$ 个时期时，只要 $N > T$，样本协方差矩阵就会奇异；而在此之前，矩阵条件数往往已经很差。
#
# HRP 是一种应对方法——完全不求逆。收缩估计是另一种——继续求逆，但先将估计矩阵向条件较好的目标矩阵拉近。本 notebook 会运行两种方法，并在第12节结合 $N/T$ 比率进行比较。该比率只是影响估计难度的因素之一，并不能单独决定应使用哪种方法：条件数还取决于资产如何共同变动；在高度相关资产上，较低的 $N/T$ 也可能比独立资产下较高时具有更差的条件数。单一投资范围上的一个窗口无法确定哪种配置器普遍更有效；第12节展示的是它们在此处的表现。参见第17.6节。

# %% [markdown]
# <a id="3-data-acquisition"></a>
#
# ## 3. 获取数据
#
# 这15只指定 ETF 构成一个固定的教学范围。该范围并非按历史时点重建成分，因此静态示例和向前滚动比较都以这个事后确定的投资范围为条件，不能视为无偏的投资范围选择检验。

# %%
# 分散化 ETF 投资范围
ETF_UNIVERSE = {
    # 美国股票
    "SPY": "S&P 500",
    "QQQ": "NASDAQ 100",
    "IWM": "Russell 2000",
    # 国际股票
    "EFA": "EAFE Developed",
    "EEM": "Emerging Markets",
    # 固定收益
    "AGG": "US Aggregate Bond",
    "TLT": "Long Treasury",
    "HYG": "High Yield",
    # 另类资产
    "GLD": "Gold",
    "VNQ": "Real Estate",
    "DBC": "Commodities",
    # 行业板块
    "XLF": "Financials",
    "XLE": "Energy",
    "XLK": "Technology",
    "XLV": "Healthcare",
}

SYMBOLS = list(ETF_UNIVERSE.keys())
END_DATE = "2024-01-01"

# %%
# 从规范 ETF 数据中加载。
print("Loading ETF data...")
etf_data = load_etfs()
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_datetime())
)

close_prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
    .ffill()
    .dropna()
)
returns = close_prices.pct_change().dropna()
print(f"Loaded {len(returns):,} days for {close_prices.shape[1]} ETFs")

# %% [markdown]
# <a id="4-the-hrp-algorithm"></a>
#
# ## 4. HRP 算法
#
# HRP 分为三个步骤：
#
# <a id="step-1-tree-clustering"></a>
#
# ### 步骤1：树状聚类
# 使用凝聚型聚类，根据资产间的相关结构构建层次关系。
#
# $$d_{ij} = \sqrt{\frac{1-\rho_{ij}}{2}}$$
#
# <a id="step-2-quasi-diagonalization"></a>
#
# ### 步骤2：准对角化
# 根据聚类层次重新排列协方差矩阵，将相似资产分组到一起。
#
# <a id="step-3-recursive-bisection"></a>
#
# ### 步骤3：递归二分
# 通过递归地将组合对半拆分来配置风险，权重与聚类方差成反比。


# %%
def correlation_distance(corr_matrix: np.ndarray) -> np.ndarray:
    """将相关矩阵转换为有界距离矩阵。"""
    return np.sqrt(np.clip(0.5 * (1 - corr_matrix), 0.0, 1.0))


# %% [markdown]
# <a id="step-1-hierarchical-clustering"></a>
#
# #### 步骤1：层次聚类


# %%
def cluster_assets(returns: pd.DataFrame, method: str = "ward") -> np.ndarray:
    """
    根据相关距离对资产进行层次聚类。

    参数：
        returns：资产收益 DataFrame。
        method：连接方法（'ward'、'single'、'complete'、'average'）。

    返回：
        连接矩阵。
    """
    corr = returns.corr().values
    dist = correlation_distance(corr)
    # 转换为压缩距离矩阵（上三角）。
    dist_condensed = squareform(dist, checks=False)
    return linkage(dist_condensed, method=method)


# %% [markdown]
# <a id="step-2-leaf-ordering"></a>
#
# #### 步骤2：叶节点排序


# %%
def get_quasi_diagonal_order(link: np.ndarray) -> list[int]:
    """
    根据连接矩阵获取准对角排序。

    该排序会重新排列资产，使相似资产彼此相邻。
    """
    return list(leaves_list(link))


# %% [markdown]
# 以方差倒数为权重构成的子组合方差；每次二分都会比较左右两部分的这个数值。


# %%
def cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    """在给定子集中使用方差倒数权重计算聚类方差。"""
    if len(indices) == 1:
        return float(cov[indices[0], indices[0]])
    c = cov[np.ix_(indices, indices)]
    ivp = 1 / np.diag(c)
    ivp /= ivp.sum()
    return float(np.dot(ivp, np.dot(c, ivp)))


# %% [markdown]
# <a id="step-3-recursive-bisection-allocation"></a>
#
# #### 步骤3：递归二分配置


# %%
def recursive_bisection(
    cov: np.ndarray,
    sorted_idx: list[int],
) -> np.ndarray:
    """通过递归拆分已排序的聚类来分配权重。"""
    n = len(sorted_idx)
    weights = np.ones(n)
    sorted_position = {original: position for position, original in enumerate(sorted_idx)}
    clusters = [sorted_idx]

    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue

            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]

            left_var = cluster_variance(cov, left)
            right_var = cluster_variance(cov, right)

            alpha = 1 - left_var / (left_var + right_var)
            weights[[sorted_position[i] for i in left]] *= alpha
            weights[[sorted_position[i] for i in right]] *= 1 - alpha

            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)

        clusters = new_clusters

    final_weights = np.zeros(n)
    final_weights[np.asarray(sorted_idx)] = weights

    return final_weights / final_weights.sum()


# %% [markdown]
# 依次执行上述三个步骤，从协方差矩阵得到权重向量。


# %%
def hrp_portfolio(returns: pd.DataFrame) -> np.ndarray:
    """
    计算 HRP 组合权重。

    参数：
        returns：资产收益 DataFrame。

    返回：
        组合权重数组。
    """
    # 步骤1：聚类。
    link = cluster_assets(returns)

    # 步骤2：准对角化。
    sorted_idx = get_quasi_diagonal_order(link)

    # 步骤3：递归二分。
    cov = returns.cov().values
    weights = recursive_bisection(cov, sorted_idx)

    return weights


# %% [markdown]
# <a id="5-visualizing-the-asset-hierarchy"></a>
#
# ## 5. 可视化资产层次结构

# %%
# 计算用于可视化的连接矩阵。
link = cluster_assets(returns)
branch_colors = [COLORS["blue"], COLORS["copper"], COLORS["positive"], COLORS["neutral"]]

# 创建树状图。
fig, ax = plt.subplots(figsize=(14, 8))
dendrogram(
    link,
    labels=[ETF_UNIVERSE.get(s, s) for s in returns.columns],
    leaf_rotation=45,
    leaf_font_size=10,
    link_color_func=lambda node_id: branch_colors[(node_id - len(returns.columns)) % 4],
    ax=ax,
)
ax.set_ylabel("Distance (based on correlation)")
ax.set_xlabel("ETF")
add_message_title(
    ax,
    "Hierarchical clustering of fifteen ETFs on correlation distance",
    subtitle="Ward linkage, fixed teaching universe",
)
show_with_alt(
    fig,
    "Dendrogram of fifteen ETFs on correlation distance, with the bond and gold funds joining low on one branch and the equity and sector funds on another.",
)

# %% [markdown]
# 从叶节点向上阅读树状图。在较低位置合并的两只 ETF 在这段历史中走势相近。合并高度是 SciPy 的 Ward 距离，它是合并造成的簇内平方和增量的单调变换，因此待合并的两组越不相似，高度就越高。合并高度并不是两组之间的相关距离；叶节点才是按相关距离衡量的。
#
# 只有叶节点顺序会传递到资产配置中。步骤2按树状图从左到右隐含的顺序重新排列协方差矩阵；步骤3之后在每一层都按数量对半拆分这一序列，不再参考树高。因此，拆出的两半未必与树状图中的聚类一致；第7节会追踪前两次拆分来说明这一点。

# %% [markdown]
# <a id="6-quasi-diagonal-covariance-matrix"></a>
#
# ## 6. 准对角化协方差矩阵
#
# 聚类后，我们重新排列协方差矩阵，以显示其中的块结构。

# %%
# 获取准对角顺序。
sorted_idx = get_quasi_diagonal_order(link)
sorted_symbols = [returns.columns[i] for i in sorted_idx]
sorted_labels = [ETF_UNIVERSE.get(s, s) for s in sorted_symbols]

# 重新排列协方差矩阵。
cov_original = returns.cov()
cov_reordered = cov_original.iloc[sorted_idx, sorted_idx]
cov_colorscale = [
    [0.0, COLORS["negative"]],
    [0.5, COLORS["silver"]],
    [1.0, COLORS["blue"]],
]

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Original Covariance Matrix", "Quasi-Diagonal (Reordered)"]
)
fig.add_trace(
    go.Heatmap(
        z=cov_original.values,
        x=cov_original.columns,
        y=cov_original.index,
        colorscale=cov_colorscale,
        zmid=0,
        showscale=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Heatmap(
        z=cov_reordered.values,
        x=sorted_symbols,
        y=sorted_symbols,
        colorscale=cov_colorscale,
        zmid=0,
        showscale=True,
    ),
    row=1,
    col=2,
)
fig.update_layout(
    title="Covariance matrix in the original and the quasi-diagonal ordering",
    height=560,
    width=1100,
    margin=dict(l=90, r=90, b=110, t=100),
)
fig.update_xaxes(tickangle=45, tickfont_size=10, automargin=True)
fig.update_yaxes(tickfont_size=10, automargin=True)
fig.update_xaxes(title_text="ETF ticker", row=1, col=1)
fig.update_xaxes(title_text="ETF ticker", row=1, col=2)
fig.update_yaxes(title_text="ETF ticker", row=1, col=1)
show_plotly_with_alt(
    fig,
    "Two covariance heatmaps side by side, the original ordering on the left and the quasi-diagonal reordering on the right, in which the large values group into blocks along the diagonal.",
)

# %% [markdown]
# <a id="7-compute-hrp-weights"></a>
#
# ## 7. 计算 HRP 权重

# %%
# 计算 HRP 权重。
hrp_weights = hrp_portfolio(returns)

# 创建权重 DataFrame。
weights_df = pd.DataFrame(
    {
        "Symbol": returns.columns,
        "Name": [ETF_UNIVERSE.get(s, s) for s in returns.columns],
        "HRP Weight": hrp_weights,
    }
)
weights_df = weights_df.sort_values("HRP Weight", ascending=False)

# %%
# 可视化。
fig = px.bar(
    weights_df,
    x="Name",
    y="HRP Weight",
    title="HRP weight per ETF, largest first",
    color="HRP Weight",
    color_continuous_scale=[COLORS["silver_muted"], COLORS["blue"]],
)
fig.update_layout(
    height=400,
    xaxis_tickangle=45,
    xaxis_title="ETF",
    yaxis_title="Portfolio weight",
    yaxis_tickformat=".0%",
)
show_plotly_with_alt(
    fig,
    "Bars of HRP weight per ETF, sorted from largest to smallest, with one bond fund holding the majority of the portfolio and the rest falling away sharply.",
)

# %% [markdown]
# <a id="where-that-concentration-comes-from"></a>
#
# ### 集中现象从何而来
#
# HRP 被提出是为了解决均值-方差优化产生的组合集中问题，因此出现单个占主导地位的权重时，应当解释原因，而非简单归因于偶然。该现象是算法按定义运行所得。
#
# 递归二分会在每一层将*已排序列表*按数量对半拆分。它不会沿连接关系所形成的聚类边界切分树状图，因此拆分出的两半未必就是图中显示的聚类。然后，两个部分按各自聚类方差的倒数配置资金。只需观察两次拆分就能看出这一影响。


# %%
def trace_bisection(cov: np.ndarray, sorted_idx: list[int], columns, levels: int = 2) -> None:
    """打印各拆分部分、年化聚类方差，以及由此得到的权重份额。"""
    clusters, depth = [sorted_idx], 0
    while clusters and depth < levels:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            left_var, right_var = cluster_variance(cov, left), cluster_variance(cov, right)
            alpha = 1 - left_var / (left_var + right_var)
            print(f"  split at depth {depth}:")
            print(
                f"    {[columns[i] for i in left]}\n"
                f"      annualized cluster variance {left_var * 252:.4f} -> {alpha:.1%} of the branch"
            )
            print(
                f"    {[columns[i] for i in right]}\n"
                f"      annualized cluster variance {right_var * 252:.4f} -> {1 - alpha:.1%} of the branch"
            )
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
        depth += 1


print("First two levels of the recursive bisection:")
trace_bisection(returns.cov().values, get_quasi_diagonal_order(link), list(returns.columns))
print()
print(f"Weight in the single largest holding: {weights_df['HRP Weight'].max():.1%}")
print(f"Weight in the three largest: {weights_df['HRP Weight'].nlargest(3).sum():.1%}")

# %% [markdown]
# 在两次拆分中，方差较低的一半都获得了大部分资金，而且各层份额会相乘。最终组合的大部分资金由债券和黄金持有；在这些资产中，波动率最低的资产又获得了剩余资金的大部分。
#
# 这正是按方差倒数进行配置的预期结果，并非程序错误。但这说明 HRP 并非没有集中现象：它集中配置于*低方差*资产，而非协方差逆矩阵偶然偏好的资产。它是否有所改进，取决于估计窗口中较低的已实现方差能否比逆协方差更好地预测未来——下方的向前滚动比较可以回答这一问题，而本静态示例不能。

# %% [markdown]
# <a id="8-comparison-hrp-vs-other-methods"></a>
#
# ## 8. 比较：HRP 与其他方法


# %%
def inverse_volatility_weights(returns: pd.DataFrame) -> np.ndarray:
    """计算逆波动率（风险平价）权重。"""
    vols = returns.std().values
    inv_vols = 1 / vols
    return inv_vols / inv_vols.sum()


# %% [markdown]
# <a id="equal-weight-baseline"></a>
#
# #### 等权基线


# %%
def equal_weights(n: int) -> np.ndarray:
    """计算等权重。"""
    return np.ones(n) / n


# %% [markdown]
# <a id="minimum-variance-baseline"></a>
#
# #### 最小方差基线
#
# 仅做多投影从下式开始：
# $w = \Sigma^{-1}\mathbf{1}/(\mathbf{1}^{\top}\Sigma^{-1}\mathbf{1})$,
# 将负权重截为零，并重新归一化剩余资金。


# %%
def minimum_variance_weights(returns: pd.DataFrame) -> np.ndarray:
    """计算最小方差组合（不需要预期收益输入）。"""
    cov = returns.cov().values
    n = len(returns.columns)

    try:
        cov_inv = np.linalg.inv(cov)
        ones = np.ones(n)
        weights = cov_inv @ ones
        weights /= weights.sum()
        # 仅做多投影：将负权重截为零，再归一化至权重总和为1。
        weights = np.clip(weights, 0, None)
        total = weights.sum()
        return weights / total if total > 0 else equal_weights(n)
    except np.linalg.LinAlgError:
        return equal_weights(n)


# %% [markdown]
# <a id="ledoit-wolf-shrinkage-baseline"></a>
#
# #### Ledoit-Wolf 收缩基线


# %%
def mvo_shrinkage_weights(returns: pd.DataFrame) -> np.ndarray:
    """使用 Ledoit-Wolf 收缩估计的 MVO。"""
    # 使用 Ledoit-Wolf 估计稳健协方差。
    lw = LedoitWolf().fit(returns)
    cov_shrunk = lw.covariance_

    # 使用收缩协方差求解最小方差组合。
    n = len(returns.columns)
    try:
        cov_inv = np.linalg.inv(cov_shrunk)
        ones = np.ones(n)
        weights = cov_inv @ ones
        weights /= weights.sum()
        # 仅做多投影：将负权重截为零，再归一化至权重总和为1。
        weights = np.clip(weights, 0, None)
        total = weights.sum()
        return weights / total if total > 0 else equal_weights(n)
    except np.linalg.LinAlgError:
        return equal_weights(n)


# %%
# 计算所有权重。
n_assets = len(returns.columns)

all_weights = pd.DataFrame(
    {
        "Symbol": returns.columns,
        "Name": [ETF_UNIVERSE.get(s, s) for s in returns.columns],
        "Equal": equal_weights(n_assets),
        "Inv Vol": inverse_volatility_weights(returns),
        "Min Var (LW)": mvo_shrinkage_weights(returns),
        "HRP": hrp_weights,
    }
)

# %%
# 可视化：权重比较。
fig = go.Figure()

# 每个配置器使用一种颜色，并保持四种配置器始终采用相同顺序。等权法作为基准使用中性灰；HRP 是本 notebook 的主题，使用主色。第9节的权益曲线也复用这四种颜色。
methods = ["Equal", "Inv Vol", "Min Var (LW)", "HRP"]
ALLOCATOR_COLORS = [COLORS["neutral"], COLORS["amber"], COLORS["copper"], COLORS["blue"]]

for method, color in zip(methods, ALLOCATOR_COLORS, strict=True):
    fig.add_trace(
        go.Bar(
            name=method,
            x=all_weights["Name"],
            y=all_weights[method],
            marker_color=color,
        )
    )

fig.update_layout(
    title="Portfolio weight per ETF under four allocators",
    barmode="group",
    xaxis_tickangle=45,
    xaxis_title="ETF",
    yaxis_title="Portfolio weight",
    yaxis_tickformat=".0%",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
show_plotly_with_alt(
    fig,
    "Grouped bars of portfolio weight per ETF for equal weight, inverse volatility, shrinkage "
    "minimum variance and HRP. The two variance-based allocators put the bulk of the "
    "portfolio in the aggregate bond fund, while the equal-weight bars sit at the same "
    "height across the universe.",
)

# %% [markdown]
# <a id="9-walk-forward-backtest-with-ml-predictions"></a>
#
# ## 9. 使用 ML 预测的向前滚动回测
#
# 前几节演示了给定协方差矩阵时 HRP *如何*配置资金。现在我们将其应用于更贴近实际的交易策略：
#
# 1. 加载 ETF 案例研究中的 GBM 向前滚动预测（第12章）。
# 2. 每个再平衡日期都使用最新可用预测来*选择*排名前 $N$ 的资产。
# 3. 在所选资产子集上应用 HRP（以及其他方法），并且只使用历史收益估计协方差。
#
# 资产选择由向前滚动验证信号驱动，而配置器只使用再平衡日期可获得的信息。目标权重在下一根柱生效。

# %% [markdown]
# 资产选择使用 ETF 案例研究中 IC 最高的 GBM 向前滚动验证预测。HRP 本身只需要协方差矩阵，因此预测并非配置器的输入；预测决定每个配置器对*哪些*资产配置权重，而所有配置器看到相同的选择结果。
#
# 运行时从 `case_studies/etfs/run_log/registry.db` 解析验证集 IC 最高的 GBM 检查点。这里没有写死 `prediction_hash`，因此重新运行 GBM 扫描后，输入比较的预测结果会随之变化，无需修改本 notebook。
#
# 注册表使用验证集进行排名和评估，因此下文展示的是在选择步骤已经见过的样本上的配置行为，并非样本外估计。

# %%
etf_case_dir = get_case_study_dir("etfs")
etf_registry_path = etf_case_dir / "run_log" / "registry.db"
etf_registry_sha256 = hashlib.sha256(etf_registry_path.read_bytes()).hexdigest()
prediction_index = load_prediction_index(
    "etfs",
    label="fwd_ret_21d",
    split="validation",
    family="gbm",
    case_dir=etf_case_dir,
)
if prediction_index.is_empty():
    raise RuntimeError("No registered ETF GBM validation predictions are available")
best_ic = prediction_index["ic_mean"][0]
if best_ic is None or not np.isfinite(best_ic):
    raise RuntimeError("The leading ETF GBM validation prediction has no finite IC")
leaders = prediction_index.filter((pl.col("ic_mean") - best_ic).abs() <= 1e-12)
if leaders.height != 1:
    hashes = leaders["prediction_hash"].to_list()
    raise RuntimeError(f"Ambiguous best-IC ETF GBM predictions: {hashes}")
best_gbm = leaders.row(0, named=True)
ETF_GBM_PRED_HASH = best_gbm["prediction_hash"]

# %% [markdown]
# 验证所选预测 parquet 文件，并记录不可变的输入哈希。

# %%
PRED_PATH = etf_case_dir / "run_log" / "predictions" / ETF_GBM_PRED_HASH / "predictions.parquet"
if not PRED_PATH.exists():
    raise FileNotFoundError(
        f"Resolved best-IC GBM hash {ETF_GBM_PRED_HASH} (config={best_gbm['config_name']}) "
        f"has no predictions parquet at {PRED_PATH}. Re-run case_studies/etfs/07_gbm.py."
    )
print(
    f"Resolved best-IC GBM: hash={ETF_GBM_PRED_HASH}, config={best_gbm['config_name']}, "
    f"IC={best_gbm['ic_mean']:.4f}"
)
print(f"ETF registry SHA-256: {etf_registry_sha256}")
print(f"Prediction parquet SHA-256: {hashlib.sha256(PRED_PATH.read_bytes()).hexdigest()}")

upstream_preds = pl.read_parquet(PRED_PATH).select("timestamp", "symbol", "prediction")
print(
    f"Loaded ETF GBM predictions: {upstream_preds.height:,} rows, "
    f"{upstream_preds['symbol'].n_unique()} symbols, "
    f"{upstream_preds['timestamp'].min()} to {upstream_preds['timestamp'].max()}"
)


# %% [markdown]
# <a id="asset-selection-rule"></a>
#
# ### 资产选择规则
#
# 每个再平衡日期都为每个资产代码获取最新可用预测（as-of 连接），将排序范围限制在固定教学样本中，然后选择前 $N$ 项。如果该日期尚无可用预测（例如，早于首个向前滚动折），就返回空列表并跳过本次再平衡。


# %%
def select_top_assets(
    date: pd.Timestamp,
    full_returns: pd.DataFrame,
    predictions: pl.DataFrame,
    top_n: int,
) -> list[str]:
    """根据 `date` 当时最新可用的 GBM 预测选择前 N 项资产。

    Polars `group_by` 不保证行顺序，因此若前 N 名的分界处出现并列，不同运行中的选择可能不确定。我们再按资产代码进行排序，以确保结果可复现。
    """
    as_of = predictions.filter(pl.col("timestamp") <= date)
    if as_of.is_empty():
        return []
    latest = (
        as_of.sort("timestamp")
        .group_by("symbol")
        .agg(pl.col("prediction").last())
        .filter(pl.col("symbol").is_in(full_returns.columns.to_list()))
        .filter(pl.col("prediction").is_finite())
        .sort(["prediction", "symbol"], descending=[True, False])
    )
    return latest.head(top_n)["symbol"].to_list()


# %% [markdown]
# <a id="guarding-against-a-covariance-the-allocator-cannot-use"></a>
#
# ### 防止配置器遇到无法使用的协方差矩阵
#
# 在将权重映射到完整资产范围前，先验证各配置器生成的仅做多权重。若协方差矩阵奇异或权重向量无效，就显式回退到等权配置，并增加该方法的回退计数。


# %%
def allocate_selected_assets(
    full_columns: pd.Index,
    top_assets: list[str],
    selected_returns: pd.DataFrame,
    allocation_fn,
    method: str = "allocator",
    date: pd.Timestamp | None = None,
) -> pd.Series:
    """将有效的入选资产权重映射到完整投资范围；回退到等权时会明确报告。"""
    weights = pd.Series(0.0, index=full_columns)
    try:
        alloc_weights = np.asarray(allocation_fn(selected_returns), dtype=float)
        if alloc_weights.shape != (len(top_assets),):
            raise ValueError(
                f"allocator returned shape {alloc_weights.shape}, expected {(len(top_assets),)}"
            )
        if not np.isfinite(alloc_weights).all() or (alloc_weights < 0).any():
            raise ValueError("allocator returned non-finite or negative weights")
        total = alloc_weights.sum()
        if total <= 0:
            raise ValueError("allocator returned non-positive total weight")
        alloc_weights = alloc_weights / total
        for asset, weight in zip(top_assets, alloc_weights, strict=False):
            weights[asset] = weight
    except (np.linalg.LinAlgError, ValueError) as exc:
        warnings.warn(
            f"{method} singular/invalid for {len(top_assets)} assets at {date}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        fallback_count[method] = fallback_count.get(method, 0) + 1
        for asset in top_assets:
            weights[asset] = 1.0 / len(top_assets)
    return weights


# %% [markdown]
# <a id="rebalance-decision"></a>
#
# ### 再平衡决策
#
# 根据过去收益和最新的已登记预测构建目标权重。返回 `None` 表示保持之前的目标不变，并避免在产生信号前让基线权重进入结果。


# %%
def rebalance_target(
    returns: pd.DataFrame,
    predictions: pl.DataFrame,
    date: pd.Timestamp,
    allocation_fn,
    top_n: int,
    lookback: int,
    method: str,
    min_history: int,
) -> pd.Series | None:
    """返回 `date` 对应的目标；若历史数据或信号不可用，则返回 None。"""
    loc = returns.index.get_loc(date)
    hist_returns = returns.iloc[max(0, loc - lookback) : loc]
    if len(hist_returns) < min_history:
        return None
    top_assets = select_top_assets(date, returns, predictions, top_n)
    if len(top_assets) < 2:
        return None
    return allocate_selected_assets(
        returns.columns,
        top_assets,
        hist_returns[top_assets],
        allocation_fn,
        method=method,
        date=date,
    )


# %% [markdown]
# <a id="walk-forward-backtest-engine"></a>
#
# ### 向前滚动回测引擎


# %%
def walk_forward_backtest(
    returns: pd.DataFrame,
    allocation_fn,
    predictions: pl.DataFrame,
    lookback: int,
    rebalance_freq: str,
    top_n: int,
    min_history: int,
    method: str = "allocator",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在月末决策之间持有头寸，并让权重随收益自然漂移。"""
    rebalance_dates = set(returns.groupby(returns.index.to_period(rebalance_freq)).tail(1).index)
    portfolio_returns, target_history = [], []
    current_weights = pending_target = None
    for date in returns.index:
        # 前一日收盘后决定的目标权重，在下一交易时段开盘时生效。
        if pending_target is not None:
            current_weights = pending_target
            pending_target = None
        if current_weights is not None:
            asset_returns = returns.loc[date]
            daily_ret = float((asset_returns * current_weights).sum())
            portfolio_returns.append({"date": date, "return": daily_ret})
            end_values = current_weights * (1.0 + asset_returns)
            current_weights = end_values / end_values.sum()
        if date in rebalance_dates:
            target = rebalance_target(
                returns, predictions, date, allocation_fn, top_n, lookback, method, min_history
            )
            if target is not None:
                pending_target = target
                target_history.append(
                    {"date": date, **{f"w_{s}": target[s] for s in returns.columns}}
                )

    return (
        pd.DataFrame(portfolio_returns).set_index("date"),
        pd.DataFrame(target_history).set_index("date"),
    )


# %% [markdown]
# 四项设置决定回测行为，所有配置方法使用相同设置。`LOOKBACK` 是估计每个协方差矩阵时使用的回溯历史长度，即一年的交易时段；在每月选择五只资产的情况下，这能让样本协方差拥有充足观测值。`TOP_N` 是预测每月从15只资产中选出的数量，也决定了资产数与观测数之比是否接近 HRP 所针对的情形。`REBALANCE_FREQ` 设为月末，因此每年决定目标权重12次，并在两次决定之间持有。`MIN_HISTORY` 是配置器获准用于确定头寸的最短回溯窗口；若历史数据少于该值，就跳过再平衡，而不是基于过少的行数进行估计。

# %%
LOOKBACK = 252
TOP_N = 5
REBALANCE_FREQ = "M"
MIN_HISTORY = 60

allocation_methods = {
    "Equal Weight": lambda r: equal_weights(len(r.columns)),
    "Inverse Volatility": inverse_volatility_weights,
    "Min Variance (LW)": mvo_shrinkage_weights,
    "HRP": hrp_portfolio,
}

results = {}
weights_all = {}

print("Running walk-forward backtests...")
for name, alloc_fn in allocation_methods.items():
    print(f"  {name}...")
    ret_df, w_df = walk_forward_backtest(
        returns=returns,
        allocation_fn=alloc_fn,
        predictions=upstream_preds,
        lookback=LOOKBACK,
        rebalance_freq=REBALANCE_FREQ,
        top_n=TOP_N,
        method=name,
        min_history=MIN_HISTORY,
    )
    results[name] = ret_df["return"]
    weights_all[name] = w_df

print("All backtests complete")

# 合并为 DataFrame。
portfolio_returns = pd.DataFrame(results)


# %% [markdown]
# <a id="gross-backtest-metrics"></a>
#
# ### 毛收益回测指标
#
# 向量化比较用于隔离配置效果，未扣除实施成本。绩效指标旁边还会报告换手率。下方考虑执行过程的对照桥则会按照声明的佣金和滑点假设，并使用下一根柱成交。


# %%
def _weights_wide_to_long(weights_df: pd.DataFrame) -> pl.DataFrame:
    """将稠密目标权重转换为规范的 timestamp/symbol/weight 格式。"""
    wide = weights_df.reset_index()
    ts_col = wide.columns[0]
    wide = wide.rename(columns={ts_col: "timestamp"})
    long = wide.melt(id_vars=["timestamp"], var_name="symbol", value_name="weight")
    long["symbol"] = long["symbol"].str.replace("w_", "", regex=False)
    return pl.from_pandas(long[["timestamp", "symbol", "weight"]]).sort(["timestamp", "symbol"])


# %% [markdown]
# 计算每种方法的配置指标。稠密的月末目标状态会保留新建头寸和显式的零权重平仓目标，再计算各资产代码的换手差异。

# %%
allocator_metrics: dict[str, dict] = {}
metrics_list = []
for name in portfolio_returns.columns:
    returns_arr = portfolio_returns[name].to_numpy()
    monthly_targets = weights_all[name]
    weights_long = _weights_wide_to_long(monthly_targets)
    m = compute_allocator_metrics(
        pl.Series("returns", returns_arr),
        weights_df=weights_long,
        ann_factor=np.sqrt(252),
    )
    allocator_metrics[name] = m
    finite = returns_arr[np.isfinite(returns_arr)]
    annual_vol = float(np.nanstd(finite, ddof=1) * np.sqrt(252)) if finite.size > 1 else 0.0
    metrics_list.append(
        {
            "Method": name,
            "Annual Return": m["annual_return"],
            "Annual Vol": annual_vol,
            "Sharpe Ratio": m["sharpe"],
            "Max Drawdown": m["max_drawdown"],
            "Calmar Ratio": m["calmar"],
            "Avg Turnover": m["avg_turnover"],
        }
    )

# %%
metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df[
    [
        "Method",
        "Annual Return",
        "Annual Vol",
        "Sharpe Ratio",
        "Max Drawdown",
        "Calmar Ratio",
        "Avg Turnover",
    ]
]
metrics_df.round(4)

# %% [markdown]
# <a id="scheduled-weight-strategy"></a>
#
# ### 计划权重策略
#
# 此适配器会将 notebook 的目标权重计划转换为 `ml4t-backtest` 所需的事件驱动策略接口。


# %%
class ScheduledWeightStrategy(Strategy):
    def __init__(self, weights_long: pl.DataFrame, allow_short: bool):
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.001,
                allow_fractional=True,
                allow_short=allow_short,
            )
        )
        self._targets_by_ts: dict[pd.Timestamp, dict[str, float]] = {}
        for row in weights_long.iter_rows(named=True):
            ts = pd.Timestamp(row["timestamp"]).tz_localize(None)
            self._targets_by_ts.setdefault(ts, {})
            self._targets_by_ts[ts][str(row["symbol"])] = float(row["weight"])

    def on_data(self, timestamp, data, context, broker):
        ts = pd.Timestamp(timestamp).tz_localize(None)
        targets = self._targets_by_ts.get(ts)
        if not targets:
            return
        targets = {asset: weight for asset, weight in targets.items() if asset in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %% [markdown]
# <a id="restating-the-schedule-in-the-form-the-engine-reads"></a>
#
# ### 将计划转换为引擎读取的形式
#
# 将宽格式的月度目标权重计划转换为执行引擎所需的长格式价格表和目标表。零权重目标仍予以保留，以便明确表示平仓操作。

# %%
bridge_method = "HRP" if "HRP" in weights_all else next(iter(weights_all))
weights_long = _weights_wide_to_long(weights_all[bridge_method]).with_columns(
    pl.col("timestamp").cast(pl.Datetime("us"))
)
allow_short_engine = (
    weights_long.filter(pl.col("weight") < 0).height > 0 if not weights_long.is_empty() else False
)

prices_panel = pl.from_pandas(close_prices.reset_index())
ts_col = prices_panel.columns[0]
if ts_col != "timestamp":
    prices_panel = prices_panel.rename({ts_col: "timestamp"})
prices_long = (
    prices_panel.unpivot(index="timestamp", variable_name="symbol", value_name="close")
    .with_columns(
        [
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("close").alias("open"),
            pl.col("close").alias("high"),
            pl.col("close").alias("low"),
            pl.lit(1_000_000).alias("volume"),
        ]
    )
    .sort(["timestamp", "symbol"])
)

# %% [markdown]
# <a id="run-the-execution-aware-backtest"></a>
#
# ### 运行考虑执行过程的回测
#
# 使用相同目标权重重放回测，并计入佣金、滑点和下一根柱成交。合成 OHLC 字段均等于日收盘价，因此这是用于对账和核对时序的桥接测试，而非日内成交质量模型。

# %%
engine = Engine(
    feed=DataFeed(prices_df=prices_long),
    strategy=ScheduledWeightStrategy(weights_long, allow_short=allow_short_engine),
    config=BacktestConfig(
        initial_cash=100_000.0,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=0.0005,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=0.0005,
        allow_short_selling=allow_short_engine,
    ),
)

# %% [markdown]
# <a id="compare-engine-and-vectorized-returns"></a>
#
# ### 比较引擎收益与向量化收益
#
# 对照桥用于检查事件驱动回测能否保留向前滚动向量化模拟所体现的排名和风险特征。

# %%
engine_daily = (
    engine.run()
    .to_daily_pnl()
    .select(
        pl.col("date").cast(pl.Datetime("us")).alias("date"),
        pl.col("return_pct").alias("engine_return"),
    )
)
vectorized_daily = pl.DataFrame(
    {
        "date": pl.Series(portfolio_returns.index.to_list()).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_method].to_numpy(),
    }
)

bridge = (
    vectorized_daily.join(engine_daily, on="date", how="inner")
    .drop_nulls(["vectorized_return", "engine_return"])
    .sort("date")
)

vec_summary = PortfolioAnalysis(returns=bridge["vectorized_return"], periods_per_year=252)
eng_summary = PortfolioAnalysis(returns=bridge["engine_return"], periods_per_year=252)
vec_stats = vec_summary.compute_summary_stats()
eng_stats = eng_summary.compute_summary_stats()

print(f"\nExecution bridge ({bridge_method} walk-forward):")
print(
    f"  Vectorized Sharpe={vec_stats.sharpe_ratio:.3f}, Engine Sharpe={eng_stats.sharpe_ratio:.3f}"
)
print(f"  Vectorized MaxDD={vec_stats.max_drawdown:.2%}, Engine MaxDD={eng_stats.max_drawdown:.2%}")

# %%
# 权益曲线。
cumulative = (1 + portfolio_returns).cumprod()

fig = go.Figure()

for col, color in zip(cumulative.columns, ALLOCATOR_COLORS, strict=True):
    fig.add_trace(
        go.Scatter(
            x=cumulative.index,
            y=cumulative[col],
            mode="lines",
            name=col,
            line=dict(color=color, width=2 if col == "HRP" else 1.5),
        )
    )

fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"])

fig.update_layout(
    title="Four allocators over the same monthly selection, gross of costs",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
)
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths from the walk-forward backtest, one per allocation "
    "method. They track each other until about 2018 and then separate into two pairs, equal "
    "weight and inverse volatility above, shrinkage minimum variance and HRP below, each "
    "falling sharply in early 2020.",
)

# %% [markdown]
# <a id="10-the-hrp-series-on-its-own-terms"></a>
#
# ## 10. 单独考察 HRP 序列
#
# 上表比较的是各配置方法之间的表现。下方仪表板则从投资者的视角单独考察其中一种——HRP：包括相对于 SPY 的累计增长、水下曲线、滚动 Sharpe 和月收益网格。仪表板指标与表格采用同一收益序列，因此四舍五入后两者一致；仪表板额外展示的是汇总统计量背后的路径。

# %%
hrp_returns_series = portfolio_returns["HRP"].dropna()
spy_returns_series = returns["SPY"].reindex(hrp_returns_series.index).dropna()
common_idx = hrp_returns_series.index.intersection(spy_returns_series.index)

hrp_analysis = PortfolioAnalysis(
    returns=hrp_returns_series.loc[common_idx].to_numpy(),
    benchmark=spy_returns_series.loc[common_idx].to_numpy(),
    dates=common_idx,
    risk_free=0.0,
    periods_per_year=252,
)

hrp_tear_sheet = create_portfolio_dashboard(hrp_analysis)

for dashboard_figure in hrp_tear_sheet.figures.values():
    dashboard_figure.update_layout(
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
        font_color=COLORS["neutral"],
    )

rolling_beta_figure = hrp_tear_sheet.figures["Rolling Beta"]
rolling_beta_figure.update_layout(margin=dict(l=60, r=90, t=40, b=40))
_ = rolling_beta_figure.update_annotations(x=0.995, xanchor="right")

# %% [markdown]
# `hrp_tear_sheet.show()` 会先渲染指标区块，再对九张图循环调用 `fig.show()`；这样发布的每张 PNG 都没有替代文本，屏幕阅读器也无法获取图表信息。逐张显示相同内容，才能为每张图添加相应的图表描述。

# %%
DASHBOARD_ALT = {
    "Cumulative Returns": (
        "Cumulative return of the HRP portfolio and of the SPY benchmark against date, the "
        "benchmark drawn dashed and finishing well above the portfolio."
    ),
    "Drawdown": (
        "The HRP portfolio's underwater curve against date, filled to zero, showing the "
        "percentage below its own running peak, with the deepest point marked in March 2020."
    ),
    "Rolling Sharpe Ratio": (
        "Two lines of rolling Sharpe ratio against date, over sixty-three and two hundred and "
        "fifty-two sessions, the shorter window swinging more widely than the longer one."
    ),
    "Rolling Volatility": (
        "Three lines of annualized rolling volatility against date, over twenty-one, "
        "sixty-three and two hundred and fifty-two sessions."
    ),
    "Rolling Beta": (
        "Rolling beta of the HRP portfolio against SPY, plotted against date and shaded down "
        "to zero, with a dashed reference line at the market's own beta."
    ),
    "Annual Returns": (
        "Bars of the HRP portfolio's annual return by calendar year, with the benchmark's "
        "annual return marked as points and a line at zero."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months across "
        "with a compounded annual column at the right, each cell labelled with its return and "
        "coloured from red for losses to green for gains."
    ),
    "Returns Distribution": (
        "Histogram of the HRP portfolio's daily returns with a fitted normal density drawn "
        "over it and vertical reference lines in the left tail."
    ),
    "Top Drawdowns": (
        "Horizontal bars of drawdown depth for the five deepest episodes, one bar per episode, "
        "ordered deepest at the top and annotated with the depth reached."
    ),
}

display(HTML(f"<pre>{hrp_tear_sheet.metrics.summary()}</pre>"))
for figure_name, dashboard_figure in hrp_tear_sheet.figures.items():
    show_plotly_with_alt(dashboard_figure, DASHBOARD_ALT[figure_name])

# %%
# HTML 交付：将相同内容保存为一个可独立打开的文件。
output_dir = get_output_dir(17, "hrp")
output_dir.mkdir(parents=True, exist_ok=True)
hrp_tear_sheet_path = output_dir / "hrp_tear_sheet.html"
hrp_tear_sheet.save_html(hrp_tear_sheet_path, include_plotlyjs="cdn")
print(f"HRP tear sheet saved: {output_dir.name}/{hrp_tear_sheet_path.name}")
print(f"  Figures embedded: {list(hrp_tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="11-weight-evolution-in-strategy-context"></a>
#
# ## 11. 策略中的权重演变
#
# 分析 HRP 提交的目标权重在向前滚动回测中的变化情况。组合会一直持有每次配置结果，直至下一个月末决策，因此实际权重会在两个目标之间漂移。

# %%
# 绘制实际回测中的 HRP 权重演变。
hrp_weights_hist = weights_all.get("HRP", pd.DataFrame())

if not hrp_weights_hist.empty:
    # 获取权重列。
    weight_cols = [c for c in hrp_weights_hist.columns if c.startswith("w_")]

    fig = go.Figure()

    # 显示平均权重最高的资产。
    avg_weights = hrp_weights_hist[weight_cols].mean().sort_values(ascending=False)
    top_cols = avg_weights.head(6).index.tolist()

    for col in top_cols:
        symbol = col.replace("w_", "")
        fig.add_trace(
            go.Scatter(
                x=hrp_weights_hist.index,
                y=hrp_weights_hist[col],
                mode="lines",
                name=ETF_UNIVERSE.get(symbol, symbol),
                line_shape="hv",
            )
        )

    fig.update_layout(
        title="Monthly HRP target weight for the six largest average holdings",
        xaxis_title="Date",
        yaxis_title="Weight",
        height=450,
    )
    show_plotly_with_alt(
        fig,
        "Step lines of the six largest average HRP target weights against date, each holding flat between month-end decisions and jumping when the selected set changes.",
    )
else:
    print("No HRP weights available")

# %% [markdown]
# 阶梯线只显示已提交的目标权重。月末决策之间，实际组合权重会随资产收益漂移；向量化路径和执行引擎都不会在月内将权重重置为目标。

# %% [markdown]
# <a id="12-reading-the-result"></a>
#
# ## 12. 解读结果
#
# 上面的比较就是本 notebook 的证据。下文将据此进行解读，而非重复 HRP 理论上应该达到什么效果；解读时会同时查看两列，而不是只看一列：配置方法排名所依据的 Sharpe 比率，以及各方法为获得该比率而付出的换手率。

# %%
ranked = metrics_df.sort_values("Sharpe Ratio", ascending=False).reset_index(drop=True)
ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="Rank by Sharpe")

print(f"Assets in the teaching universe: {n_assets}")
print(f"Estimation window each allocator sizes from: {LOOKBACK} sessions")
print(f"Assets selected each month: {TOP_N}")
ranked[["Method", "Sharpe Ratio", "Annual Vol", "Avg Turnover"]].round(4)

# %% [markdown] tags=["results"]
# 解读排名时，应结合每种配置方法需要估计的输入，因为这是四种方法的主要区别。等权法不估计任何参数；逆波动率法为每项资产估计一个方差。HRP 根据相关性构建树并排列资产，然后在每次拆分时比较两部分的聚类方差；`cluster_variance` 根据每个数据块内的 $w^\top \Sigma w$ 计算聚类方差，因此协方差矩阵的非对角元素会影响权重。采用 Ledoit-Wolf 收缩的最小方差方法则读取整个协方差矩阵并对其求逆。
#
# 多估计一些参数是否有收益，取决于估计值的质量；而决定这一点的资产数/观测数比例，在此处并不利于复杂方法。HRP 的论据是：对有噪声的协方差矩阵求逆会放大估计误差；当估计严重欠定——资产数量接近或超过观测数——这一论据才有力。此处的比较正好相反：根据252个日观测值估计5项入选资产的协方差矩阵，其条件数良好，逆矩阵也不受噪声主导。HRP 旨在解决的情形并非本次测试的情形，因此不论它在此表中的排名如何，该表都不能作为有关那种情形的证据。
#
# HRP 从不对矩阵求逆，这正是选择它的原因之一：无论矩阵条件如何，它都能返回权重；而当资产数超过观测数时，矩阵求逆根本不存在唯一解。
#
# 换手率列还提供了第二种解读，并且这是更换样本后仍然适用的解读。聚类常被认为能产生更稳定的配置，这一说法可以通过该列检验，但该列同时衡量两种因素。每种方法都要承担每月从15项资产中重新选择5项的成本，还要承担其自身定规模规则对保留资产进行配置的成本。等权一行展示了完全不决定头寸规模的配置方法仅因月度选择计划而产生的成本，它是一个参照值，而不是其他三种方法所处的下限或上限：替换资产的成本取决于被替换资产的权重，因此集中型配置器的重新选择成本与等权配置不同，不能简单视为等权成本加上一个余量。
#
# <a id="what-is-true-regardless-of-the-ranking"></a>
#
# ### 无论排名如何都成立的结论
#
# 以下是该算法的固有属性，无论它在特定样本中排名如何都成立：
#
# - 它从不对协方差矩阵求逆，因此对任意 $N$ 和 $T$ 都能返回权重，包括 $N > T$ 的情形；此时最小方差优化甚至没有唯一解。
# - 它不需要预期收益预测，所有输入都属于二阶矩。
# - 权重由相关性层次结构和方差决定，因此可以追溯到具体的拆分过程，正如第7节所展示的那样。
#
# <a id="what-this-notebook-cannot-tell-you"></a>
#
# ### 本 notebook 无法说明什么
#
# 一个投资范围、一个样本、一个估计窗口，且策略选择步骤使用验证集数据进行评估。这些条件下的排名只是本次运行的结果。HRP 原本用于处理资产数相对于观测数较多的情况，而该情形并未在此处测试，因此本结果同样不能作为反对 HRP 在该情形下使用的证据。


# %% [markdown]
# <a id="how-often-an-allocator-had-to-fall-back"></a>
#
# ### 配置器回退的频率
#
# 如果配置函数引发错误（例如协方差矩阵奇异），向前滚动回测就会回退到等权配置，并将回退次数加一。

# %%
print(f"Assets in universe: {n_assets}")
print(
    f"Invested backtest period: {portfolio_returns.index[0].date()} "
    f"to {portfolio_returns.index[-1].date()}"
)
print(f"Asset selection: ETF GBM walk-forward predictions (hash {ETF_GBM_PRED_HASH})")
if fallback_count:
    print("Allocator fallbacks (singular/invalid covariance):")
    for method_name, count in sorted(fallback_count.items()):
        print(f"  {method_name}: {count}")
else:
    print("Allocator fallbacks: none triggered")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **HRP 用排序和递归拆分代替矩阵求逆。** 但它仍依赖估计的相关性和方差，因此只能降低、不能消除估计误差的影响。
# 2. **在估计问题欠定时，避免求逆才有优势。** 此处使用5项资产和252个观测值，估计并不欠定，因此本次比较没有检验 HRP 被选用时所依赖的这一特性。当资产数接近或超过样本长度时，HRP 的优势才最明显；该情形并未在此处测试。
# 3. **HRP 也会集中配置，只是集中在低方差资产上。** 第7节追踪了单只债券基金的多数权重，显示它来自连续两次方差倒数拆分。基于风险配置不等同于分散化。
# 4. **换手率同时衡量重新选择和定规模，表中没有将二者分开。** 每种配置方法都要支付月度信号剔除资产时的替换成本，还要支付其自身定规模规则对保留资产产生的成本。等权法展示了不执行任何定规模决策时该计划的成本，这是一个参照值，但并非其他方法的上限或下限：替换成本取决于被替换资产的权重。因此，HRP 与等权法的换手率对比只能提示稳定性差异，而不能直接测量稳定性。
# 5. **本次比较受三个条件限制。** 固定的15只 ETF 是事后确定的投资范围；向量化路径未计成本；资产选择信号按验证集排名。结果展示的是配置行为，而非样本外估计。
# 6. **时序影响和成本需要分别提供证据。** 目标权重使用各决策日及之前的收益，并在下一根柱生效；执行对照桥会展示佣金和滑点如何改变向量化结果。
#
# **下一步**：[`07_conformal_position_sizing`](07_conformal_position_sizing.ipynb) 将根据预测区间的宽度，而非协方差矩阵，确定头寸规模。
