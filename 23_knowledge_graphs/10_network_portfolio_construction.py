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
# <a id="financial-networks-for-portfolio-construction"></a>
#
# # 用于投资组合构建的金融网络
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# 本 Notebook 演示如何将**网络理论**用于投资组合构建和风险诊断。它先确定可投资股票池，并在
# 独立评估窗口开始前估计相关网络。
#
# **学习目标**：
# - 根据真实价格数据构建相关网络并提取最小生成树。
# - 计算描述最小生成树结构的中心性指标。
# - 构建降低中心节点权重的网络分散化投资组合。
# - 运行一个简化的、与处理顺序无关的冲击传播敏感性分析。
#
# **书中对应内容**：第 23 章第 23.5 节（金融网络中的相关性与投资组合）
#
# **前置条件**：了解相关矩阵和投资组合构建。需要美国股票数据集（包含 3,199 只当前及已退市证券）。
#
# 基于：Konstantinov 等人（2023）《金融网络》

# %%
"""用于投资组合构建和冲击敏感性分析的金融网络。"""

from __future__ import annotations

from logging import getLogger

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse.csgraph import minimum_spanning_tree

from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    format_pct_axis,
    ml4t_palette,
    show_with_alt,
)

# %% tags=["parameters"]
# 生产环境默认值；测试时由 Papermill 覆盖
N_ASSETS = 100
ESTIMATION_DAYS = 504
EVALUATION_DAYS = 252
# 求倒数前加到度中心性上，因此度数为零的节点也会得到有限分数。第 6 节会衡量它对权重的影响。
CENTRALITY_FLOOR = 0.01
MAX_WEIGHT = 0.10
# 达到此数量的股票代码在某日有记录时，该日才被视为市场交易日。第 2 节用它排除日期落在假日的
# 异常供应商记录；若面板经过抽样，则需要设置更低的阈值。
MIN_SYMBOLS_PER_DATE = 1_000
SEED = 42

# %%
set_global_seeds(SEED)
getLogger("matplotlib.font_manager").setLevel("ERROR")

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置

# %%
# 配置
MIN_DATE = "2015-01-01"

# 若权重上限低于 1/N，则约束不可行：N 项资产的权重不可能在总和为 1 的同时全部低于该上限；
# 等权组合最先违反这一限制。
if MAX_WEIGHT * N_ASSETS < 1:
    raise ValueError(f"MAX_WEIGHT={MAX_WEIGHT} cannot hold {N_ASSETS} assets summing to one")
print(f"Assets: {N_ASSETS}")
print(f"Estimation days: {ESTIMATION_DAYS}")
print(f"Evaluation days: {EVALUATION_DAYS}")
print(f"Min date: {MIN_DATE}")

# %% [markdown]
# <a id="2-load-real-market-data"></a>
#
# ## 2. 加载真实市场数据
#
# 加载美国股票数据，确定覆盖较广的市场日历，并且只根据估计窗口确定股票池。

# %%
# 标准加载器返回 `symbol` 和 `timestamp`。
df = load_us_equities(start_date=MIN_DATE)
df = df.with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))

print(f"Loaded {len(df):,} rows")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Unique symbols: {df['symbol'].n_unique()}")


# %%
# 少数供应商记录对应非交易日。要求当天有足够广的股票覆盖率即可移除这些记录，而无需查看未来
# 收益来决定股票池成员。
market_dates = (
    df.group_by("timestamp")
    .agg(pl.col("symbol").n_unique().alias("symbols_observed"))
    .filter(pl.col("symbols_observed") >= MIN_SYMBOLS_PER_DATE)
    .sort("timestamp")["timestamp"]
)
required_dates = ESTIMATION_DAYS + EVALUATION_DAYS
if len(market_dates) < required_dates + 1:
    raise ValueError(
        f"Need {required_dates + 1} dates carrying {MIN_SYMBOLS_PER_DATE} symbols or more, "
        f"found {len(market_dates)}"
    )

return_dates = market_dates.tail(required_dates + 1)
analysis_dates = return_dates.tail(required_dates)
estimation_dates = analysis_dates.head(ESTIMATION_DAYS)
evaluation_dates = analysis_dates.tail(EVALUATION_DAYS)
estimation_start, estimation_end = estimation_dates.min(), estimation_dates.max()
evaluation_start, evaluation_end = evaluation_dates.min(), evaluation_dates.max()

print(f"Estimation: {estimation_start} to {estimation_end}")
print(f"Evaluation: {evaluation_start} to {evaluation_end}")

# %%
# 只根据估计期边界之前可获得的观测值进行排名。要求估计历史完整，是一项事前资格规则。
avg_dollar_volume = (
    df.filter(pl.col("timestamp").is_in(estimation_dates.implode()))
    .group_by("symbol")
    .agg(pl.col("dollar_volume").mean().alias("avg_dv"), pl.len().alias("n_obs"))
    .filter(pl.col("n_obs") == ESTIMATION_DAYS)
    .sort(["avg_dv", "symbol"], descending=[True, False])
    .head(N_ASSETS)
)
if avg_dollar_volume.height != N_ASSETS:
    raise ValueError(f"Need {N_ASSETS} eligible symbols, found {avg_dollar_volume.height}")

selected_symbols = avg_dollar_volume["symbol"].to_list()
df_filtered = df.filter(
    pl.col("symbol").is_in(selected_symbols) & pl.col("timestamp").is_in(return_dates.implode())
)

print(f"\nSelected {len(selected_symbols)} symbols using estimation-only dollar volume")
print(f"Sample symbols: {selected_symbols[:10]}")

# %% [markdown]
# <a id="3-compute-returns-and-correlation-network"></a>
#
# ## 3. 计算收益和相关网络
#
# 将两两收益相关系数映射为距离指标
# $$d_{ij}=\sqrt{2\,(1-\rho_{ij})}$$
# 该指标的取值范围为 $[0, 2]$，且满足三角不等式，因此可以据此明确定义最小生成树。

# %%
# 在划分窗口前计算日收益。
df_filtered = df_filtered.sort(["symbol", "timestamp"])
df_filtered = df_filtered.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias("returns")
)

# 透视后按照在估计期确定的固定列顺序排列。
returns_wide = (
    df_filtered.pivot(
        on="symbol",
        index="timestamp",
        values="returns",
    )
    .select(["timestamp", *selected_symbols])
    .sort("timestamp")
)

# %% [markdown]
# 固定股票池中可能包含之后退市的股票，也可能有个别报价缺失；将收益设为零相当于假定该日资产
# 按最近一次估值持有不变。下方诊断会明确展示这一现金和陈旧估值假设，且只统计分析日期。收益是
# 两个收盘价之差，因此整个数据框的第一行按构造对所有股票都为 null：若统计整个数据框，就会把
# 每只股票都计为一条缺失值，尽管这些缺失并非退市或报价缺失所致，而且分析也不会读取这些行。

# %%
analysis_frame = returns_wide.filter(pl.col("timestamp").is_in(analysis_dates.implode()))
missing_by_window = analysis_frame.select(pl.exclude("timestamp").is_null().sum()).sum_horizontal()[
    0
]
evaluation_missing = (
    returns_wide.filter(pl.col("timestamp").is_in(evaluation_dates.implode()))
    .select(pl.exclude("timestamp").is_null().sum())
    .sum_horizontal()[0]
)
returns_wide = returns_wide.fill_null(0.0)

estimation_frame = returns_wide.filter(pl.col("timestamp").is_in(estimation_dates.implode()))
evaluation_frame = returns_wide.filter(pl.col("timestamp").is_in(evaluation_dates.implode()))
estimation_returns = estimation_frame.drop("timestamp").to_numpy()
evaluation_returns = evaluation_frame.drop("timestamp").to_numpy()
evaluation_index = evaluation_frame["timestamp"].to_list()

asset_names = selected_symbols
n_assets = len(asset_names)

print(f"Estimation returns: {estimation_returns.shape}")
print(f"Evaluation returns: {evaluation_returns.shape}")
print(
    f"Missing symbol-date returns set to 0 within the analysis window: {missing_by_window} "
    f"of {analysis_frame.height * N_ASSETS:,}"
)
print(f"Missing returns within evaluation: {evaluation_missing}")
print(f"Sample symbols: {asset_names[:5]}")

# %%
assert estimation_returns.shape == (ESTIMATION_DAYS, N_ASSETS)
assert evaluation_returns.shape == (EVALUATION_DAYS, N_ASSETS)
assert np.isfinite(estimation_returns).all()
assert np.isfinite(evaluation_returns).all()
assert estimation_end < evaluation_start

# %%
# 仅根据估计期收益计算相关矩阵。
corr_matrix = np.corrcoef(estimation_returns.T)

# 将相关系数映射为最小生成树距离（公式见上方 Markdown）。
distance_matrix = np.sqrt(2 * (1 - np.clip(corr_matrix, -1, 1)))
np.fill_diagonal(distance_matrix, 0)

print(f"Correlation matrix shape: {corr_matrix.shape}")
print(f"Correlation range: [{corr_matrix.min():.3f}, {corr_matrix.max():.3f}]")
print(f"Distance range: [{distance_matrix.min():.3f}, {distance_matrix.max():.3f}]")

# 分析相关结构
corr_values = corr_matrix[np.triu_indices(n_assets, k=1)]
print(f"\nAverage correlation: {corr_values.mean():.3f}")
print(f"Median correlation: {np.median(corr_values):.3f}")

# %% [markdown]
# <a id="4-minimum-spanning-tree"></a>
#
# ## 4. 最小生成树
#
# 从相关网络中提取层次结构。


# %%
def compute_mst(distance_matrix: np.ndarray) -> tuple[np.ndarray, list]:
    """根据距离矩阵计算最小生成树。"""
    # scipy.sparse.csgraph.minimum_spanning_tree
    mst = minimum_spanning_tree(distance_matrix).toarray()

    # 转换为对称矩阵
    mst = mst + mst.T

    # 提取边
    edges = []
    for i in range(len(mst)):
        for j in range(i + 1, len(mst)):
            if mst[i, j] > 0:
                edges.append((i, j, mst[i, j]))

    return mst, edges


# %%
mst_matrix, mst_edges = compute_mst(distance_matrix)

print(f"MST edges: {len(mst_edges)}")
print(f"Expected edges (N-1): {n_assets - 1}")

# 验证最小生成树属性
total_distance = sum(e[2] for e in mst_edges)
print(f"Total MST distance: {total_distance:.3f}")

# 展示部分最小生成树连接（相关性最高的股票对）
sorted_edges = sorted(mst_edges, key=lambda e: e[2])
print("\nMost connected pairs (lowest distance = highest correlation):")
for i, j, d in sorted_edges[:5]:
    rho = 1 - d**2 / 2  # 转换回相关系数
    print(f"  {asset_names[i]} - {asset_names[j]}: ρ={rho:.3f}")

# %% [markdown]
# <a id="5-network-centrality-metrics"></a>
#
# ## 5. 网络中心性指标
#
# 计算描述估计所得最小生成树结构的中心性指标。


# %% [markdown]
# <a id="degree-centrality"></a>
#
# ### 度中心性
#
# 统计每项资产与其他节点相连的比例。高连接度节点是估计相关树中的结构枢纽。


# %%
def compute_degree_centrality(adjacency: np.ndarray) -> np.ndarray:
    """计算度中心性（归一化）。"""
    binary_adj = (adjacency > 0).astype(float)
    degrees = binary_adj.sum(axis=1)
    return degrees / (len(degrees) - 1)


# %% [markdown]
# <a id="betweenness-centrality"></a>
#
# ### 介数中心性
#
# 经过每个节点的最小生成树最短路径占比。连接原本分离簇的桥接节点得分最高。使用 NetworkX
# 根据最小生成树边距离计算。


# %%
def build_mst_graph(mst_matrix: np.ndarray, n: int) -> nx.Graph:
    """根据对称最小生成树距离矩阵构建加权 NetworkX 图。"""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(len(mst_matrix)):
        for j in range(i + 1, len(mst_matrix)):
            if mst_matrix[i, j] > 0:
                graph.add_edge(i, j, weight=mst_matrix[i, j])
    return graph


# %% [markdown]
# <a id="closeness-centrality"></a>
#
# ### 接近中心性
#
# 到所有其他节点的最小生成树最短路径距离均值的倒数。靠近树中心的资产到其他资产的相关距离较短。


# %%
# 在最小生成树邻接矩阵上计算度中心性；使用最小生成树边距离，通过 NetworkX 最短路径计算介数
# 中心性和接近中心性。
mst_graph = build_mst_graph(mst_matrix, n_assets)
degree_centrality = compute_degree_centrality(mst_matrix)
betweenness_dict = nx.betweenness_centrality(mst_graph, weight="weight")
closeness_dict = nx.closeness_centrality(mst_graph, distance="weight")
betweenness_centrality = np.array([betweenness_dict[i] for i in range(n_assets)])
closeness_centrality = np.array([closeness_dict[i] for i in range(n_assets)])

# 创建中心性 DataFrame
centrality_df = pl.DataFrame(
    {
        "symbol": asset_names,
        "degree": degree_centrality,
        "betweenness": betweenness_centrality,
        "closeness": closeness_centrality,
    }
)

print("TOP 10 ASSETS BY CENTRALITY (MST)")

# 按综合得分排序
centrality_df = centrality_df.with_columns(
    ((pl.col("degree") + pl.col("betweenness") + pl.col("closeness")) / 3).alias("composite")
)

top_central = centrality_df.sort("composite", descending=True).head(10)
print(top_central)

# %% [markdown]
# **解读**：高中心性资产是估计所得最小生成树中的枢纽。中心性描述相关网络结构，但不能证明因果
# 影响或系统重要性。

# %% [markdown]
# <a id="6-network-based-portfolio-construction"></a>
#
# ## 6. 基于网络的投资组合构建
#
# 使用中心性指标构建分散化投资组合。


# %% [markdown]
# <a id="network-diversified-weights"></a>
#
# ### 网络分散化权重
#
# 使用中心性的倒数加权：降低估计所得最小生成树枢纽的权重。


# %%
def project_capped_weights(raw_weights: np.ndarray, max_weight: float) -> np.ndarray:
    """将非负分数投影为总和为 1 且不违反权重上限的权重。"""
    if max_weight <= 0 or max_weight * len(raw_weights) < 1:
        raise ValueError("max_weight is infeasible for this portfolio size")
    scores = np.asarray(raw_weights, dtype=float)
    if (scores < 0).any() or not np.isfinite(scores).all() or scores.sum() <= 0:
        raise ValueError("raw_weights must be finite, nonnegative, and nonzero")

    weights = np.zeros_like(scores)
    free = np.ones(len(scores), dtype=bool)
    remaining = 1.0
    while free.any():
        free_scores = scores[free]
        if free_scores.sum() > 0:
            proposal = free_scores / free_scores.sum() * remaining
        else:
            proposal = np.full(free.sum(), remaining / free.sum())
        capped = proposal > max_weight
        if not capped.any():
            weights[free] = proposal
            break
        free_idx = np.flatnonzero(free)
        weights[free_idx[capped]] = max_weight
        free[free_idx[capped]] = False
        remaining = 1.0 - weights.sum()
    return weights


# %% [markdown]
# 上述带上限单纯形投影会将投资组合规则得到的中心性倒数分数转换为可行权重。


# %%
def network_diversified_weights(
    centrality: np.ndarray,
    max_weight: float = MAX_WEIGHT,
    floor: float = CENTRALITY_FLOOR,
) -> np.ndarray:
    """
    使用中心性的倒数构造投资组合权重。

    高中心性资产是估计所得最小生成树枢纽，因此该规则按构造会降低其权重。
    """
    inverse_cent = 1 / (centrality + floor)
    return project_capped_weights(inverse_cent, max_weight)


# %% [markdown]
# <a id="benchmark-portfolios"></a>
#
# ### 基准投资组合
#
# 使用等权组合和波动率倒数加权组合作为比较基线。


# %%
def equal_weight_portfolio(n: int) -> np.ndarray:
    """简单的等权投资组合。"""
    return np.ones(n) / n


# %% [markdown]
# <a id="inverse-volatility-weights"></a>
#
# ### 波动率倒数权重
#
# 按每项资产波动率的倒数加权，作为一种简单的风险基准。（约束最小方差优化器还会使用完整协方差
# 结构；本 Notebook 使用计算更轻量的波动率倒数规则。）


# %%
def inverse_volatility_weights(returns: np.ndarray, max_weight: float = MAX_WEIGHT) -> np.ndarray:
    """按估计窗口波动率的倒数为资产加权。"""
    cov = np.cov(returns.T)
    vols = np.sqrt(np.diag(cov))
    inv_vol = 1 / (vols + 1e-8)
    return project_capped_weights(inv_vol, max_weight)


# %%
# 构造不同的投资组合
w_equal = equal_weight_portfolio(n_assets)
w_inv_vol = inverse_volatility_weights(estimation_returns)
w_network_div = network_diversified_weights(degree_centrality)

# 投资组合统计量
portfolios = {
    "Equal Weight": w_equal,
    "Inverse Volatility": w_inv_vol,
    "Network Diversified": w_network_div,
}

print("PORTFOLIO CONCENTRATION ANALYSIS")

# %%
concentration_rows = []
for name, weights in portfolios.items():
    hhi = np.sum(weights**2)
    effective_n = 1 / hhi
    max_weight = weights.max()
    concentration_rows.append(
        {
            "portfolio": name,
            "hhi": hhi,
            "effective_names": effective_n,
            "max_weight": max_weight,
        }
    )
    assert np.isclose(weights.sum(), 1.0)
    assert weights.min() >= 0
    assert weights.max() <= MAX_WEIGHT + 1e-12

concentration = pl.DataFrame(concentration_rows)
print(concentration)

# %% [markdown]
# <a id="concentration-finding"></a>
#
# ### 集中度发现
#
# 在这里，等权组合不是用于比较的对象，而是上限。有效持仓数是赫芬达尔指数的倒数；对 N 项资产
# 的任意权重向量而言，所有资产各占 1/N 时该指标达到最大值。因此等权组合的得分恰好为 N，任何
# 规则都无法超过。其最大持仓也是 1/N，在当前股票池中也远未达到权重上限。若用此指标报告网络
# 组合“相对于等权组合”的结果，只能说明它距上限还差多少。
#
# 有信息量的是与上限的差距；合适的比较规则应当也有所取舍，例如上方已经计算的波动率倒数规则。

# %%
equal_concentration = concentration.filter(pl.col("portfolio") == "Equal Weight").row(0, named=True)
concentration = concentration.with_columns(
    (pl.col("effective_names") / float(n_assets)).alias("share_of_ceiling")
)
if not np.isclose(equal_concentration["effective_names"], n_assets):
    raise RuntimeError(
        f"equal weight scored {equal_concentration['effective_names']:.4f} effective names "
        f"rather than the {n_assets} its construction guarantees"
    )
print(concentration)

network_concentration = concentration.filter(pl.col("portfolio") == "Network Diversified").row(
    0, named=True
)
inv_vol_concentration = concentration.filter(pl.col("portfolio") == "Inverse Volatility").row(
    0, named=True
)
display(
    Markdown(
        f"**Finding:** equal weight reaches the ceiling of {n_assets} effective names "
        f"by construction. Network diversification holds "
        f"{network_concentration['effective_names']:.1f}, "
        f"{network_concentration['share_of_ceiling']:.0%} of it, against "
        f"{inv_vol_concentration['effective_names']:.1f} "
        f"({inv_vol_concentration['share_of_ceiling']:.0%}) for inverse volatility. "
        f"The largest network position is {network_concentration['max_weight']:.1%} "
        f"against a {MAX_WEIGHT:.0%} cap."
    )
)

# %% [markdown]
# 集中度表完全由估计期边界时确定的权重决定。它展示了各规则为了实现目标而放弃了多少分散度，
# 而不是它是否比一个不追求其他目标的规则更能分散资金。

# %% [markdown]
# <a id="what-the-centrality-floor-does"></a>
#
# ### 中心性下限的作用
#
# 对中心性取倒数前，会为每个值加上 `CENTRALITY_FLOOR`，因此该参数决定了规则能在连接度最低的
# 资产之间拉开多大差距。此树中叶节点的中心性为 1/(N-1)，与下限处于同一数量级，因此下限会在
# 投影前大致将叶节点的原始分数减半。完全移除下限会使任何孤立节点产生除零错误；逐渐减小下限会
# 使规则更敏感，直至权重上限吸收这种差异。

# %%
floor_rows = []
for candidate_floor in (CENTRALITY_FLOOR / 10, CENTRALITY_FLOOR, CENTRALITY_FLOOR * 10):
    candidate_weights = network_diversified_weights(degree_centrality, floor=candidate_floor)
    floor_rows.append(
        {
            "floor": candidate_floor,
            "effective_names": 1 / np.sum(candidate_weights**2),
            "max_weight": candidate_weights.max(),
            "weight_ratio_leaf_to_hub": float(
                candidate_weights.max() / candidate_weights[int(np.argmax(degree_centrality))]
            ),
        }
    )
floor_sensitivity = pl.DataFrame(floor_rows)
print("Sensitivity of the weights to CENTRALITY_FLOOR:")
print(floor_sensitivity)

# %% [markdown]
# <a id="7-stylized-shock-propagation-sensitivity"></a>
#
# ## 7. 简化的冲击传播敏感性分析
#
# 这一确定性练习会沿超过阈值的相关关系传播冲击。它既不是因果传染模型，也不估算投资组合损失。


# %%
def simulate_shock_diffusion(
    corr_matrix: np.ndarray,
    shock_asset: int,
    shock_magnitude: float = -0.10,
    contagion_threshold: float = 0.5,
    attenuation: float = 0.5,
    max_rounds: int = 5,
) -> dict:
    """在经过阈值筛选的相关图中同步传播冲击。"""
    n = len(corr_matrix)
    impacted = np.zeros(n, dtype=bool)
    impacts = np.zeros(n)
    impacted[shock_asset] = True
    impacts[shock_asset] = shock_magnitude
    frontier = np.array([shock_asset])
    rounds = 0

    while len(frontier) and rounds < max_rounds:
        proposals = np.zeros(n)
        for source in frontier:
            eligible = (~impacted) & (corr_matrix[source] > contagion_threshold)
            propagated = impacts[source] * corr_matrix[source] * attenuation
            proposals[eligible] = np.minimum(proposals[eligible], propagated[eligible])
        frontier = np.flatnonzero(proposals < 0)
        impacts[frontier] = proposals[frontier]
        impacted[frontier] = True
        rounds += 1

    return {
        "shocked_asset": shock_asset,
        "n_impacted": int(impacted.sum()),
        "impacts": impacts,
        "propagation_rounds": rounds,
    }


# %% [markdown]
# 情景根据最小生成树的度数为资产排序，扩散则沿超过阈值的相关关系进行；而最小生成树本身也由
# 同一组相关系数构建。因此，除非该阈值筛除了树中没有的连接，否则“高连接度节点触及更多资产”
# 只是在重述树的构造方式。下方计数会说明究竟有多少股票对超过了阈值。

# %%
CONTAGION_THRESHOLD = 0.5
pairs_above_threshold = int((corr_values > CONTAGION_THRESHOLD).sum())
print(
    f"Pairs with correlation above {CONTAGION_THRESHOLD}: {pairs_above_threshold:,} of "
    f"{len(corr_values):,} ({pairs_above_threshold / len(corr_values):.1%})"
)

# %%
# 比较来自最小生成树高、低度数节点的冲击。
print("STYLIZED SHOCK-DIFFUSION SENSITIVITY")

# 找出中心性最高和最低的资产。argmin 只在度数为正的节点中运行，然后映射回资产的原始索引。
high_central_idx = int(np.argmax(degree_centrality))
positive_degree_idx = np.where(degree_centrality > 0)[0]
low_central_idx = int(positive_degree_idx[np.argmin(degree_centrality[positive_degree_idx])])

# 生成树中的所有叶节点度数都最低，因此选中的低中心性资产只是多个并列资产之一，并无特殊之处。
# 此处会报告并列资产的数量。
min_centrality = degree_centrality[low_central_idx]
tied_at_minimum = int(np.isclose(degree_centrality, min_centrality).sum())
print(
    f"Least connected asset: {asset_names[low_central_idx]}, one of {tied_at_minimum} "
    f"tied at centrality {min_centrality:.4f}"
)

scenarios = [
    ("High centrality shock", high_central_idx),
    ("Low centrality shock", low_central_idx),
]

shock_rows = []
for name, idx in scenarios:
    result = simulate_shock_diffusion(corr_matrix, idx, contagion_threshold=CONTAGION_THRESHOLD)
    shock_rows.append(
        {
            "scenario": name,
            "symbol": asset_names[idx],
            "assets_reached": result["n_impacted"],
            "rounds": result["propagation_rounds"],
            "equal_weight_sensitivity": float(result["impacts"] @ w_equal),
            "network_weight_sensitivity": float(result["impacts"] @ w_network_div),
        }
    )

shock_summary = pl.DataFrame(shock_rows)
print(shock_summary)

# %% [markdown]
# <a id="shock-sensitivity-finding"></a>
#
# ### 冲击敏感性发现
#
# 下方比较仅针对实际运行的情景，并明确限定于这一简化扩散规则。

# %%
high_shock, low_shock = shock_rows
same_reach = high_shock["assets_reached"] == low_shock["assets_reached"]
display(
    Markdown(
        f"**Finding:** the high-degree {high_shock['symbol']} shock and the "
        f"low-degree {low_shock['symbol']} shock reach "
        + (
            f"the same {high_shock['assets_reached']} assets"
            if same_reach
            else f"{high_shock['assets_reached']} and {low_shock['assets_reached']} assets"
        )
        + f". Their sensitivities still differ, "
        f"{high_shock['equal_weight_sensitivity']:.1%} against "
        f"{low_shock['equal_weight_sensitivity']:.1%} under equal weights, so the "
        f"difference is in how large an impact each asset receives rather than in "
        f"how many receive one. Holding the scenario fixed and changing the weight "
        f"vector is the separate comparison: the {high_shock['symbol']} shock moves "
        f"from {high_shock['equal_weight_sensitivity']:.1%} to "
        f"{high_shock['network_weight_sensitivity']:.1%} on the network weights."
    )
)

# %% [markdown]
# 触及范围无法区分这两个情景。扩散在上方统计的阈值图上运行五轮；该图足够稠密，以至于从其任意
# 连通部分开始的冲击都会覆盖相同的资产。起始节点改变的是传播路径，而路径决定了每项影响的大小：
# 某项影响等于初始冲击乘以到达该资产路径上的相关系数，再乘以每一跳的衰减系数。因此，两个冲击
# 即使触及相同资产，传递给这些资产的影响幅度也可能迥异。
#
# 因此，情景差异说明的是固定权重向量下的影响幅度，而不是权重本身。另一项比较才涉及权重，且
# 在同一情景内进行：分别使用等权和网络权重评估同一个冲击。即使观察到触及范围差异，也不能据此
# 认为最小生成树中心性识别出了系统重要资产；那只是在构建树所用的相关矩阵中反读树的构造方式。
#
# 表格报告的是按投资组合权重加权的敏感性，而不是假设资产损失的总和。同步更新使结果不受循环
# 顺序影响。

# %% [markdown]
# <a id="8-performance-backtest"></a>
#
# ## 8. 绩效回测
#
# 将估计期边界时确定的权重应用于之后的评估窗口。`returns @ weights` 表示每天都维持目标权重，
# 即每日再平衡，而非买入并持有：持仓组合累计的权重漂移会在每个交易日通过交易消除。收益未扣除
# 交易成本和融资成本，而每日向固定目标再平衡正是这些成本会发生的环节。


# %%
def backtest_portfolio(returns: np.ndarray, weights: np.ndarray) -> dict:
    """返回每日按固定权重再平衡的投资组合未扣成本评估指标。"""
    portfolio_returns = returns @ weights

    # 年化指标
    ann_return = portfolio_returns.mean() * 252
    ann_vol = portfolio_returns.std() * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    # 回撤
    cumulative = (1 + portfolio_returns).cumprod()
    running_max = np.maximum.accumulate(np.concatenate(([1.0], cumulative)))[1:]
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "ann_return": ann_return,
        "ann_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "portfolio_returns": portfolio_returns,
        "growth": cumulative,
        "drawdown": drawdown,
    }


# %%
print("BACKTEST RESULTS")

results = {}
result_rows = []
for name, weights in portfolios.items():
    metrics = backtest_portfolio(evaluation_returns, weights)
    results[name] = metrics
    result_rows.append(
        {
            "portfolio": name,
            "annualized_return": metrics["ann_return"],
            "annualized_volatility": metrics["ann_volatility"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "max_drawdown": metrics["max_drawdown"],
        }
    )
    assert all(np.isfinite(value) for key, value in result_rows[-1].items() if key != "portfolio")

performance = pl.DataFrame(result_rows)
print(performance)

# %% [markdown]
# <a id="evaluation-finding"></a>
#
# ### 评估结果
#
# 根据输出得出的此项比较报告了之后窗口的表现，不会将一个历史切分结果上升为一般性绩效结论。

# %%
best_result = performance.sort("sharpe_ratio", descending=True).row(0, named=True)
network_result = performance.filter(pl.col("portfolio") == "Network Diversified").row(0, named=True)
equal_result = performance.filter(pl.col("portfolio") == "Equal Weight").row(0, named=True)
display(
    Markdown(
        f"**Finding:** {best_result['portfolio']} has the highest evaluation Sharpe "
        f"({best_result['sharpe_ratio']:.2f}). Network diversified records "
        f"{network_result['sharpe_ratio']:.2f} with a {network_result['max_drawdown']:.1%} "
        f"maximum drawdown, versus {equal_result['sharpe_ratio']:.2f} and "
        f"{equal_result['max_drawdown']:.1%} for equal weight."
    )
)

# %% [markdown]
# **解读**：这是一个之后的 252 个交易日评估窗口，并非模型选择实验。此项比较仅用于描述，不能
# 证明某种加权规则在其他时期也会表现更好。

# %% [markdown]
# <a id="growth-and-drawdown-comparison"></a>
#
# ### 增长与回撤比较
#
# 比较 1 美元的未扣成本增长情况及相应的回撤路径。

# %%
leader = performance.sort("sharpe_ratio", descending=True)["portfolio"][0]
strategy_colors = dict(zip(portfolios, ml4t_palette(3, categorical=True), strict=True))
fig, (ax_growth, ax_drawdown) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)
for name, metrics in results.items():
    ax_growth.plot(evaluation_index, metrics["growth"], label=name, color=strategy_colors[name])
    ax_drawdown.plot(evaluation_index, metrics["drawdown"], color=strategy_colors[name])
    ax_drawdown.fill_between(
        evaluation_index, metrics["drawdown"], 0, color=strategy_colors[name], alpha=0.08
    )
ax_growth.set_ylabel("Growth of $1")
ax_drawdown.set_ylabel("Drawdown (%)")
ax_drawdown.set_xlabel("Evaluation date")
ax_drawdown.set_ylim(top=0)
format_pct_axis(ax_drawdown)
ax_growth.legend(loc="upper left")
add_message_title(
    ax_growth,
    "Growth of a dollar and drawdown, three weighting rules",
    subtitle=(
        f"{evaluation_start} to {evaluation_end}; gross returns, rebalanced daily to "
        "weights fixed at the estimation boundary"
    ),
)
show_with_alt(
    fig,
    f"Two stacked panels sharing a date axis over the evaluation window. The upper "
    f"panel plots growth of one dollar for {', '.join(portfolios)}, ending at "
    + ", ".join(f"{results[name]['growth'][-1]:.2f} for {name.lower()}" for name in portfolios)
    + f". The lower panel plots their drawdown paths below zero, with a maximum "
    f"drawdown across the three of "
    f"{abs(min(results[name]['max_drawdown'] for name in portfolios)) * 100:.1f} "
    "percent, in the final weeks of the window.",
)

# %% [markdown]
# <a id="centrality-vs-portfolio-weight"></a>
#
# ### 中心性与投资组合权重
#
# 网络分散化规则会按机制降低最小生成树高连接度节点的权重。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.scatter(
    degree_centrality,
    w_network_div * 100,
    alpha=0.6,
    color=COLORS["blue"],
    s=30,
    label="Network Diversified",
)
ax.scatter(
    degree_centrality,
    np.full(n_assets, 100 / n_assets),
    alpha=0.4,
    color=COLORS["copper"],
    s=20,
    marker="x",
    label="Equal Weight",
)
# 只标注度数最高的枢纽，以免标签重叠并保留图形模式。
hub_idx = int(np.argmax(degree_centrality))
ax.annotate(
    asset_names[hub_idx],
    (degree_centrality[hub_idx], w_network_div[hub_idx] * 100),
    xytext=(-4, 8),
    textcoords="offset points",
    fontsize=8,
    ha="right",
)
ax.set_xlabel("Degree Centrality")
ax.set_ylabel("Portfolio Weight (%)")
add_message_title(
    ax,
    "Portfolio weight against MST degree centrality",
    subtitle=f"weights estimated through {estimation_end}; cap verified at {MAX_WEIGHT:.0%}",
)
ax.legend()
show_with_alt(
    fig,
    f"A scatter of portfolio weight in percent against MST degree centrality for "
    f"{n_assets} assets. The network-diversified points trace a hyperbola: the "
    f"least connected assets sit at a weight of "
    f"{w_network_div.max() * 100:.1f} percent and the labelled hub "
    f"{asset_names[hub_idx]} at {w_network_div[hub_idx] * 100:.1f} percent. The "
    f"equal-weight crosses sit on a flat line at {100 / n_assets:.1f} percent.",
)

# %% [markdown]
# 这种反向关系直接来自 $w_i \propto 1/(c_i + 0.01)$。该图展示的是规则本身，并非中心性能够预测
# 未来收益或损失的独立证据。

# %% [markdown]
# <a id="9-summary-statistics"></a>
#
# ## 9. 汇总统计

# %%
summary_stats = {
    "Data source": "Wiki Prices (real data)",
    "Assets analyzed": n_assets,
    "Estimation range": f"{estimation_start} to {estimation_end}",
    "Evaluation range": f"{evaluation_start} to {evaluation_end}",
    "Estimation days": ESTIMATION_DAYS,
    "Evaluation days": EVALUATION_DAYS,
    "MST edges": len(mst_edges),
    "Avg correlation": f"{corr_values.mean():.3f}",
    "Median correlation": f"{np.median(corr_values):.3f}",
    "Network portfolio HHI": f"{np.sum(w_network_div**2):.4f}",
    "Network portfolio Sharpe": f"{results['Network Diversified']['sharpe_ratio']:.2f}",
    "Equal weight Sharpe": f"{results['Equal Weight']['sharpe_ratio']:.2f}",
}

print("NOTEBOOK RESULTS FOR CHAPTER 23.5")

for key, value in summary_stats.items():
    print(f"  {key:35s}: {value}")

# %% [markdown]
# <a id="10-visualization-estimated-mst"></a>
#
# ## 10. 可视化：估计所得最小生成树
#
# 对估计窗口中的树进行可视化，只标注中心性最高的节点，以保持拓扑结构清晰可读。

# %%
# 带随机种子的弹簧布局和单个枢纽标签可以展示结构，同时避免标签过于密集。
positions = nx.spring_layout(mst_graph, seed=SEED, weight="weight")

centrality_cmap = LinearSegmentedColormap.from_list(
    "ml4t_centrality", [COLORS["silver_muted"], COLORS["blue"]]
)
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
nx.draw_networkx_edges(mst_graph, positions, ax=ax, edge_color=COLORS["silver_muted"], width=0.8)
nodes = nx.draw_networkx_nodes(
    mst_graph,
    positions,
    ax=ax,
    node_size=70 + 1_500 * degree_centrality,
    node_color=degree_centrality,
    cmap=centrality_cmap,
    edgecolors=COLORS["blue"],
    linewidths=0.4,
)
hub_x, hub_y = positions[hub_idx]
ax.annotate(
    asset_names[hub_idx],
    (hub_x, hub_y),
    xytext=(6, 6),
    textcoords="offset points",
    fontsize=8,
)
fig.colorbar(nodes, ax=ax, shrink=0.75, label="MST degree centrality")
add_message_title(
    ax,
    "The estimation-window minimum spanning tree",
    subtitle="node size and colour encode degree centrality; only the top hub is labelled",
)
ax.set_axis_off()
show_with_alt(
    fig,
    f"A spring-layout network diagram of the {n_assets}-asset minimum spanning tree "
    f"with {len(mst_edges)} edges. Node size and colour encode degree centrality, "
    f"which runs from {degree_centrality.min():.3f} to {degree_centrality.max():.3f}. "
    f"The largest and darkest node, labelled {asset_names[hub_idx]}, sits among "
    f"chains of small pale leaf nodes.",
)

# %% [markdown]
# 节点大小和颜色表示估计窗口最小生成树中的度中心性。较大的节点是中心性倒数规则会按机制降低
# 权重的枢纽节点。

# %% [markdown]
# <a id="11-verification"></a>
#
# ## 11. 验证

# %%
print("NOTEBOOK EXECUTION COMPLETE")
print("Data: Wiki Prices (real market data)")
print(f"Assets: {n_assets}")
print(f"MST edges: {len(mst_edges)}")
print(f"Centrality range: [{degree_centrality.min():.3f}, {degree_centrality.max():.3f}]")
print(f"Estimation end: {estimation_end}")
print(f"Evaluation start: {evaluation_start}")
print(f"Network portfolio Sharpe: {results['Network Diversified']['sharpe_ratio']:.2f}")
print("Network-based portfolio evaluation complete.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **相关距离**：通过 $d = \sqrt{2(1 - \rho)}$ 将相关系数转换为距离后满足三角不等式，可据此
#    构建最小生成树，揭示市场层次结构。
# 2. **中心性是图属性**：度中心性、介数中心性和接近中心性描述各资产在估计所得最小生成树中的
#    连接程度，但不能证明因果影响或系统重要性。
# 3. **分离评估**：在之后的 252 个交易日未扣成本评估开始之前，股票池成员、网络、波动率和三种
#    权重向量都已固定。输出表格报告由此得到的集中度和风险。
# 4. **冲击敏感性**：同步扩散使简化情景不受处理顺序影响；按投资组合权重计算的敏感性避免将
#    假设的资产影响总和呈现为投资组合损失。
# 5. **最小生成树可视化**：最小生成树将稠密相关矩阵投影为一棵树，使簇结构和桥接节点可以通过
#    图形直观检查。这个单窗口比较仅作描述，未扣成本，也不构成未来表现更好的主张。
#
# **下一步**：参阅 `06_gnn_feature_engineering.py`，了解如何将这些网络衍生出的 GNN 嵌入用作
# 机器学习模型的特征。
# **书中对应内容**：第 23.5 节详细讨论金融网络理论及其在投资组合中的应用。
