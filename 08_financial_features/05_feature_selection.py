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

# %% [markdown] tags=[]
# <a id="feature-selection-and-deduplication"></a>
#
# # 特征筛选与去重
#
# **第 8 章：特征工程**
# **对应正文**：8.6，特征组合与搜索控制
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 特征工程流水线会产生许多候选特征，包括不同回看期、变换和交互形式。本 notebook 展示如何通过系统筛选与去重，
# 将它们缩减为一组精简、可用于生产的特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算横截面 IC，并按预测力排列特征
# 2. 使用相关性过滤删除冗余特征
# 3. 对近似重复特征聚类，并选择代表特征
# 4. 使用 Benjamini-Hochberg FDR 控制多重检验误发现
# 5. 通过 bootstrap IC 评估特征稳定性
# 6. 比较基于 IC 与基于 ML（LightGBM）的重要性排名
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 运行 [`03_financial_features`](../case_studies/etfs/03_financial_features.ipynb)
#   生成 `financial.parquet`
# - 需要 `ml4t-diagnostic` 和 `ml4t-engineer` 库
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Harvey、Liu 和 Zhu（2016）：讨论因子研究中的多重检验
# - Meinshausen 和 Bühlmann（2010）：讨论稳定性筛选
#
# **输出**：供第 9 章后续流程使用的已选特征列表

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 设置

# %% tags=[]
"""特征筛选与去重：将候选特征缩减为一组精简的生产特征。"""

import warnings
from datetime import date

# 在 scikit-learn 之前导入，使 LightGBM 的 OpenMP 运行时先加载；下方的 ML 重要性步骤会延迟导入，
# 到那里再导入就太晚了。
import lightgbm  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import statsmodels.api as sm
import yaml
from ml4t.diagnostic.metrics import pooled_ic
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

# 置换重要性使用裸数组进行预测，而 LightGBM 总会记录特征名，因此每次预测都会发出警告。
# 按消息过滤这条警告；其他 sklearn 警告仍会显示。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)

from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
START_DATE = "2006-01-01"
N_BOOTSTRAP = 50
MAX_SYMBOLS = 0
SEED = 42
# 下方步骤使用的阈值在此声明，使图表、打印表格和正文引用相同数值。
CORR_THRESHOLD = 0.9  # 两个特征被视为冗余时的 |r| 阈值
IC_THRESHOLD = 0.01  # 特征被视为没有预测优势时的 |IC| 下限
FDR_ALPHA = 0.05  # Benjamini-Hochberg 错误发现率
BOOTSTRAP_SAMPLE_FRAC = 0.8  # 每个 bootstrap 样本有放回抽取的行数
STABILITY_MIN_SIGN_CONSISTENCY_PCT = 80.0  # IC 符号保持一致的 bootstrap 样本占比

# %% tags=[]
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-from-etf-case-study"></a>
#
# ## 从 ETF 案例研究加载特征
#
# ETF 案例研究生成的特征位于 `case_studies/etfs/features/`。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"

if not FEATURES_PATH.exists():
    raise FileNotFoundError(
        f"Features file not found at {FEATURES_PATH}. "
        "Please run case_studies/etfs/03_financial_features.py first."
    )

features_df = pl.read_parquet(FEATURES_PATH)
prices_df = load_etfs()

# %% [markdown] tags=[]
# 特征筛选属于开发阶段的决策，因此不能查看留出集。边界取自案例研究自身 `setup.yaml` 中的
# `evaluation.holdout_start`；其遵循的规则见 `06_strategy_definition/02_cv_foundations`。
# 下方所有步骤都只读取留出期之前的行，包括 IC 排名、多重检验校正、稳定性筛选和模型重要性。
# 前瞻收益标签基于已经过滤的价格计算，因此标签也不会跨越这一边界。

# %% tags=[]
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

# 应用日期过滤：仅保留开发窗口（[START_DATE, HOLDOUT_START)）
features_df = features_df.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") < HOLDOUT_START)
)
prices_df = prices_df.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") < HOLDOUT_START)
)

if MAX_SYMBOLS > 0:
    top_symbols = (
        features_df.group_by("symbol")
        .len()
        .sort("len", descending=True)
        .head(MAX_SYMBOLS)["symbol"]
    )
    features_df = features_df.filter(pl.col("symbol").is_in(top_symbols))
    prices_df = prices_df.filter(pl.col("symbol").is_in(top_symbols))

# 按需计算前瞻收益
labels_df = (
    prices_df.sort(["symbol", "timestamp"])
    .with_columns(
        (pl.col("close").shift(-21).over("symbol") / pl.col("close") - 1).alias("fwd_return_1m")
    )
    .select(["timestamp", "symbol", "fwd_return_1m"])
    .drop_nulls()
)

print(f"Features: {features_df.shape}")
print(f"Labels: {labels_df.shape}")
print(f"Development window: {START_DATE} to {HOLDOUT_START}; the holdout is not read here")

# %% tags=[]
all_feature_cols = [c for c in features_df.columns if c not in ["timestamp", "symbol"]]

# %% [markdown] tags=[]
# 非有限特征值（例如短窗口 Sharpe 比率产生的 0/0）会替换为 null。若保留为 NaN，它们会直接通过只删除 null 的
# `drop_nulls`，随后经 `pl.corr` 传播到面板相关矩阵，既污染这些特征的相关性，也会导致聚类错误分组。

# %% tags=[]
features_df = features_df.with_columns(
    [
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
        for c in all_feature_cols
    ]
)

print(f"Available features: {len(all_feature_cols)}")
for i, col in enumerate(all_feature_cols, 1):
    print(f"  {i:2d}. {col}")

# %% [markdown] tags=[]
# <a id="compute-information-coefficient-ic"></a>
#
# ## 计算信息系数（IC）
#
# IC 衡量特征与前瞻收益之间的 Spearman 秩相关。
# 这里按**横截面**计算 IC，即逐日计算后取平均。
# 合并样本计算的 IC 会混淆时间序列漂移与横截面预测力。

# %% tags=[]
# 合并特征与前瞻收益
analysis = features_df.join(
    labels_df.select(["timestamp", "symbol", "fwd_return_1m"]),
    on=["timestamp", "symbol"],
    how="inner",
).drop_nulls(subset=["fwd_return_1m"])

print(f"Analysis dataset: {analysis.shape}")

# %% [markdown] tags=[]
# 横截面 IC 按日期逐日计算，然后按时间戳排序。排序很重要：`group_by` 不会保留顺序；下方的 Newey-West t 统计量
# 通过带自协方差校正的常数回归，计算每个特征的日度 IC 序列。只有按时间顺序排列的序列才适用于这种计算。

# %% tags=[]
ic_by_date = (
    analysis.group_by("timestamp")
    .agg([pl.corr(col, "fwd_return_1m", method="spearman").alias(col) for col in all_feature_cols])
    .sort("timestamp")
)

# %% [markdown] tags=[]
# 日度 IC 序列会因信息集重叠和缓慢变化的共同因子而存在序列相关，因此下方同时报告 i.i.d. t 统计量，
# 以及通过对 IC 序列做常数回归得到的 Newey-West t 统计量。多重检验校正使用的是 Newey-West 统计量。
#
# 如果某个特征在某个日期的所有标的间都为常量，`pl.corr` 会返回浮点 NaN 而非 null，因此每条日度 IC 序列都按有限值
# 筛选，而不是只过滤 null。若某特征在大多数日期的横截面 IC 无定义，或其有定义的 IC 没有方差，那么它的日期级序列
# 不包含横截面信号；该特征会从排名及后续所有步骤中剔除。

# %% tags=[]
NW_MAXLAGS = 12
MIN_IC_OBS = 20
MIN_DEFINED_FRAC = 0.5


def finite_daily_ics(col: str) -> np.ndarray | None:
    """返回特征的有限日度横截面 IC；若不存在可用的横截面变化，则返回 ``None``。"""
    ics = ic_by_date[col].to_numpy()
    ics = ics[np.isfinite(ics)]
    if len(ics) < MIN_IC_OBS or len(ics) / ic_by_date.height < MIN_DEFINED_FRAC:
        return None
    if np.std(ics, ddof=1) == 0:
        return None
    return ics


ic_results = {}
excluded_features = []
for col in all_feature_cols:
    daily_ics = finite_daily_ics(col)
    if daily_ics is None:
        excluded_features.append(col)
        continue

    mean_ic = np.mean(daily_ics)
    std_ic = np.std(daily_ics, ddof=1)
    t_stat_iid = mean_ic / (std_ic / np.sqrt(len(daily_ics)))
    nw = sm.OLS(daily_ics, np.ones(len(daily_ics))).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_MAXLAGS}
    )
    ic_results[col] = {
        "ic": mean_ic,
        "ic_std": std_ic,
        "t_stat_iid": t_stat_iid,
        "t_stat_NW": float(nw.tvalues[0]),
        "n": len(daily_ics),
    }

ic_df = (
    pl.DataFrame(
        [
            {
                "feature": k,
                "ic": v["ic"],
                "t_stat_iid": v.get("t_stat_iid"),
                "t_stat_NW": v.get("t_stat_NW"),
                "n_obs": v["n"],
            }
            for k, v in ic_results.items()
        ]
    )
    .with_columns(pl.col("ic").abs().alias("ic_abs"))
    .sort("ic_abs", descending=True)
)

if excluded_features:
    print(
        f"Excluded {len(excluded_features)} features with no cross-sectional "
        f"variation (date-level series): {excluded_features}"
    )
print(f"\nFeature IC Rankings (top 15), Newey-West with {NW_MAXLAGS} lags:")
ic_df.head(15)

# %% tags=[]
# IC 柱状图
fig, ax = plt.subplots(figsize=(10, 8))
ic_pd = ic_df.to_pandas().sort_values("ic_abs", ascending=True)
colors = [COLORS["positive"] if ic > 0 else COLORS["negative"] for ic in ic_pd["ic"]]
ax.barh(ic_pd["feature"], ic_pd["ic"], color=colors)
ax.axvline(0, color="black", linewidth=0.5)
# 基准线使用筛选步骤采用的相同 |IC| 阈值，使图表和筛选规则保持一致：保留的特征会落在该线位置或更外侧。
ax.axvline(
    IC_THRESHOLD, color="orange", linestyle="--", alpha=0.7, label=f"IC threshold ({IC_THRESHOLD})"
)
ax.axvline(-IC_THRESHOLD, color="orange", linestyle="--", alpha=0.7)
ax.set_xlabel("Information Coefficient (Spearman)")
ax.set_title("Feature IC Ranking")
ax.legend()
show_with_alt(
    fig,
    (
        "A horizontal bar chart ranking the candidate features by the size of their "
        "cross-sectional information coefficient, ordered by absolute value so the "
        "strongest sit at the top whichever way they point and the near-zero ones at the "
        "bottom, with feature names down the left edge. Bar direction carries the sign: "
        "bars "
        "extending right from a solid zero line are green and those extending left are "
        "red. Two dashed orange vertical lines mark the IC threshold either side of "
        "zero, and a legend names them. The longest green bar belongs to the distance "
        "from the fifty-two week low, followed by a normalised true range and a group "
        "of volatility measures. Two momentum acceleration features carry the longest "
        "red bars and sit high in the ordering because their coefficients are large and "
        "negative. Bars in the lower half fall inside the dashed lines, so those "
        "candidates carry an IC smaller than the threshold in absolute terms."
    ),
)

# %% [markdown] tags=[]
# <a id="correlation-filtering"></a>
#
# ## 相关性过滤
#
# 高度相关的特征提供了重叠信息。我们在完整面板（所有日期与标的）上计算相关性，随后从每组冗余特征中剔除绝对相关性
# 超过 `CORR_THRESHOLD` 且 IC 较低的特征。阈值在参数单元格中声明，打印出的表头会显示其当前设定值。

# %% tags=[]
feature_matrix = features_df.select(all_feature_cols).drop_nulls()
corr_np = feature_matrix.corr().to_numpy()

print(f"Correlation matrix: {corr_np.shape[0]} × {corr_np.shape[1]} features")


# %% [markdown] tags=[]
# <a id="remove-redundant-features"></a>
#
# ### 删除冗余特征
# 对每一对高度相关的特征，逐步剔除其中较弱的一个。


# %% tags=[]
def filter_correlated_features(
    corr_matrix: np.ndarray,
    feature_names: list[str],
    ic_scores: dict[str, float] | None = None,
    threshold: float = CORR_THRESHOLD,
) -> tuple[list[str], list[str]]:
    """删除高度相关特征，并保留 IC 较高者。"""
    removed = set()
    n = len(feature_names)

    for i in range(n):
        if feature_names[i] in removed:
            continue
        for j in range(i + 1, n):
            if feature_names[j] in removed:
                continue
            if abs(corr_matrix[i, j]) > threshold:
                if ic_scores:
                    ic_i = abs(ic_scores.get(feature_names[i], 0))
                    ic_j = abs(ic_scores.get(feature_names[j], 0))
                    to_remove = feature_names[j] if ic_i >= ic_j else feature_names[i]
                else:
                    to_remove = feature_names[j]
                removed.add(to_remove)

    kept = [f for f in feature_names if f not in removed]
    return kept, list(removed)


# %% tags=[]
ic_scores = {row["feature"]: row["ic"] for row in ic_df.to_dicts()}

kept_after_corr, removed_by_corr = filter_correlated_features(
    corr_matrix=corr_np,
    feature_names=all_feature_cols,
    ic_scores=ic_scores,
    threshold=CORR_THRESHOLD,
)

print(f"Correlation Filtering (threshold={CORR_THRESHOLD}):")
print(f"  Before: {len(all_feature_cols)} features")
print(f"  After:  {len(kept_after_corr)} features")
print(f"  Removed: {removed_by_corr}")

# %% [markdown] tags=[]
# <a id="clustering-and-deduplication"></a>
#
# ## 聚类与去重
#
# 即使删除了超过该阈值的特征对，仍会留下许多近似重复特征。层次聚类将相似特征分组，
# 以便每个簇选出一个代表特征；这样既保留不同特征家族之间的多样性，也消除家族内部的冗余。
#
# **连接方法的选择**：我们使用**完全连接法**，而不是 Ward 法，因为 Ward 法假设距离为欧氏距离，
# 而相关性距离不满足这一假设。在这个面板中，许多特征之间存在中等相关性；完全连接法也能避免平均连接法产生的
# 链式效应，形成紧凑的簇，使簇内成员彼此近似重复。

# %% [markdown] tags=[]
# 只有具有横截面 IC 的特征才参与聚类；上方剔除的日期级序列没有横截面相关结构可供分组。

# %% tags=[]
cluster_features = [f for f in kept_after_corr if f in ic_scores]

# 为参与聚类的特征构建相关矩阵
surv_idx = [all_feature_cols.index(f) for f in cluster_features]
surv_corr = corr_np[np.ix_(surv_idx, surv_idx)]

# 距离 = 1 - |ρ|；NaN 相关按不相关处理，距离设为 1.0
dist_matrix = 1 - np.abs(np.nan_to_num(surv_corr, nan=0.0))
np.fill_diagonal(dist_matrix, 0)
dist_matrix = (dist_matrix + dist_matrix.T) / 2
dist_matrix = np.clip(dist_matrix, 0, 2)

dist_condensed = squareform(dist_matrix, checks=False)
link = linkage(dist_condensed, method="complete")

# %% tags=[]
# 聚类热图
leaves = leaves_list(link)
reordered_names = [cluster_features[i] for i in leaves]
reordered_corr = surv_corr[np.ix_(leaves, leaves)]

fig, ax = plt.subplots(figsize=(14, 12))
n_feats = len(reordered_names)
sns.heatmap(
    reordered_corr,
    annot=(n_feats <= 25),
    fmt=".2f",
    annot_kws={"size": 6},
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
    xticklabels=reordered_names,
    yticklabels=reordered_names,
    cbar_kws={"label": "Correlation"},
)
ax.set_title("Feature Correlation (Clustered, Complete Linkage)")
ax.tick_params(axis="both", labelsize=8)
plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
show_with_alt(
    fig,
    (
        "A large square correlation heatmap of the surviving features, rows and columns "
        "in the same clustered order, with a dark red diagonal where each feature "
        "meets itself and a colour bar running from dark blue at minus one through "
        "white at zero to dark red at plus one. Several red blocks sit along the "
        "diagonal where groups of related features correlate strongly with one "
        "another: a block of longer-horizon Sharpe ratios and return ranks at the top "
        "left, a larger block of short-horizon returns and oscillators through the "
        "middle, and a smaller group of drawdown and volatility measures at the bottom "
        "right. Between the blocks the field is mostly pale, and a few features such "
        "as the Hurst exponent and the choppiness index sit in near-white rows and "
        "columns, correlating little with anything else."
    ),
)

# %% [markdown] tags=[]
# 块状结构显示了哪些特征本质上测量的是同一件事。每个块内部的相关性都很高，说明每个簇选一个代表就能保留共享信号；
# 不同块之间的相关性较低，体现了真正的分散化。

# %% tags=[]
# 为特征分配簇，并在每个簇中选择 |IC| 最高的代表
N_CLUSTERS = 10
clusters = fcluster(link, N_CLUSTERS, criterion="maxclust")

print(f"\n=== Factor Clusters ({N_CLUSTERS} groups) ===\n")
representatives = []

for c in range(1, N_CLUSTERS + 1):
    cluster_factors = [cluster_features[i] for i, clust in enumerate(clusters) if clust == c]
    if not cluster_factors:
        continue
    best = max(cluster_factors, key=lambda f: abs(ic_scores[f]))
    representatives.append(best)

    print(f"Cluster {c}:")
    for f in cluster_factors:
        marker = "  →" if f == best else "   "
        print(f"  {marker} {f}: IC = {ic_scores[f]:.4f}")

print(f"\nRepresentatives: {representatives}")

# %% [markdown] tags=[]
# <a id="multiple-testing-correction-bh-fdr"></a>
#
# ## 多重检验校正（BH-FDR）
#
# 测试大量特征时，部分结果会偶然显著。
# Benjamini-Hochberg FDR 用于控制期望误发现率。
#
# **推断口径**：输入 BH-FDR 的 p 值来自各特征日度 IC 序列的
# **Newey-West HAC** t 统计量，与上表和 `06_robustness_sensitivity.py`
# 的主要指标一致。日度 IC 共享慢变共同因子与重叠信息集，
# 使用 i.i.d. t 统计量会夸大显著性。

# %% tags=[]
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

ic_pvalues = []
ic_feature_names = []
for col in all_feature_cols:
# 复用 IC 排名中的有限性/方差检查，避免退化序列产生 NaN p 值；这类值会增大 BH 的分母，
# 并收紧所有有效特征的逐名次阈值。
    daily_ics = finite_daily_ics(col)
    if daily_ics is None:
        continue
    nw = sm.OLS(daily_ics, np.ones(len(daily_ics))).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_MAXLAGS}
    )
    p_val = float(nw.pvalues[0])
    if not np.isfinite(p_val):
        continue
    ic_pvalues.append(p_val)
    ic_feature_names.append(col)

if ic_pvalues:
    bh_result = benjamini_hochberg_fdr(ic_pvalues, alpha=FDR_ALPHA, return_details=True)

    n_significant_raw = sum(p < FDR_ALPHA for p in ic_pvalues)
    n_significant_fdr = sum(bh_result["rejected"])

    print(f"Features tested:                 {len(ic_pvalues)}")
    print(f"Significant at p<{FDR_ALPHA} (raw):     {n_significant_raw}")
    print(f"Significant after BH-FDR:        {n_significant_fdr}")
    print(f"False discoveries prevented:     {n_significant_raw - n_significant_fdr}")

    survivors = [ic_feature_names[i] for i, r in enumerate(bh_result["rejected"]) if r]
    if survivors:
        print("\nFeatures surviving FDR correction:")
        for f in survivors:
            print(f"  - {f}")

# %% [markdown] tags=[]
# <a id="selection-pipeline"></a>
#
# ## 筛选流水线
#
# 按顺序应用这些步骤：相关性过滤去除明显冗余，聚类将每个近似重复特征家族缩减为一个代表，
# 再通过 IC 阈值保留具有预测力的代表特征。

# %% tags=[]
# 对第 4 节筛选出的聚类代表应用 IC 过滤
kept_after_ic = [f for f in representatives if abs(ic_scores[f]) >= IC_THRESHOLD]

print(f"IC Filtering of representatives (|IC| >= {IC_THRESHOLD}):")
print(f"  Representatives: {len(representatives)} features")
print(f"  After IC filter: {len(kept_after_ic)} features")

# %% tags=[]
# 按 |IC| 对保留的代表排序，并限制最多保留 top-K 个
TOP_K = 10
final_features = sorted(kept_after_ic, key=lambda f: abs(ic_scores[f]), reverse=True)[:TOP_K]

print(f"\nSelected Features ({len(final_features)}):")
for i, f in enumerate(final_features, 1):
    print(f"  {i:2d}. {f} (IC={ic_scores[f]:.4f})")

# %% [markdown] tags=[]
# <a id="stability-selection-via-bootstrap-ic"></a>
#
# ## 通过 Bootstrap IC 进行稳定性筛选
#
# 稳定性筛选关注重采样后特征的 IC 是否保持同一符号，还是只依赖少数几个时期。每个 bootstrap 样本都会有放回抽取行，
# 并重新计算合并样本 IC。表中逐个特征报告样本间平均 IC、标准差、二者之比（信息比率）、IC 为正的样本占比，
# 以及符号与该特征主要倾向一致的样本占比。
#
# 最后一项决定实际筛选规则，与前一项的区别很重要。前面的步骤都按 IC 的**绝对值**排名：每个簇选出 |IC| 最大的代表，
# IC 过滤也按 |IC| 保留特征。稳定的负向预测关系仍是有效特征，反转符号也不需要额外代价。若按 IC 为正的样本占比
# 设阈值，就会恰好误删这类特征，与生成当前列表的筛选规则矛盾。因此阈值应依据符号一致性：分别统计严格为正和
# 严格为负的样本，取二者中较大的占比。表中报告的符号也由这两项计数决定，而非平均 IC：少数幅度较大的样本可能
# 把均值拉成负值，即使大多数样本为正；若按均值判断符号，就会把一个只在少数样本中为负的特征标成多数样本为负。
# `STABILITY_MIN_SIGN_CONSISTENCY_PCT` 在参数单元格中声明，并在下方实际应用，因此 notebook 会打印哪些特征达到阈值，
# 而不是只描述一个从未执行的筛选线。通过筛选的特征会替换 `final_features`，因此模型拟合、重要性分析、相关性检查、
# 汇总计数和两个导出的 parquet 文件都会使用缩小后的集合。若阈值只改变打印表格，那只是装饰，也会导致导出结果与
# 生成它的 notebook 中的筛选结果不一致。
#
# > **注意**：下方 bootstrap 对单行（date × symbol）抽样，并跨日期合并。
# > 更严格的方法应按*日期*执行 block bootstrap，以保留横截面结构。
# > 此处合并样本版本只作快速过滤；生产系统应使用时间感知重采样。


# %% tags=[]
def bootstrap_ic(
    df: pl.DataFrame,
    feature_cols: list[str],
    return_col: str = "fwd_return_1m",
    n_bootstrap: int = 50,
    sample_frac: float = BOOTSTRAP_SAMPLE_FRAC,
) -> pl.DataFrame:
    """在 bootstrap 样本上计算 IC，以评估稳定性。

    使用序言中通过 ``set_global_seeds(SEED)`` 设置的全局 NumPy 随机种子。
    """
    n_samples = len(df)
    sample_size = int(n_samples * sample_frac)

    results = {f: [] for f in feature_cols}

    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, size=sample_size, replace=True)
        sample = df[indices.tolist()]
        y = sample[return_col].to_numpy()

        for col in feature_cols:
            x = sample[col].to_numpy()
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 30:
                results[col].append(np.nan)
                continue
            ic = pooled_ic(x[mask], y[mask])
            results[col].append(ic)

    stability_data = []
    for col in feature_cols:
        ics = np.array(results[col])
        valid = ics[~np.isnan(ics)]
        if len(valid) == 0:
            continue
# 同一对计数同时决定报告的符号和符号一致率；为何不能用均值决定符号，见本单元上方的说明。
        share_positive = float(np.mean(valid > 0))
        share_negative = float(np.mean(valid < 0))
        stability_data.append(
            {
                "feature": col,
                "ic_mean": np.mean(valid),
                "ic_std": np.std(valid),
                "ic_ir": np.mean(valid) / (np.std(valid) + 1e-8),
                "positive_pct": share_positive * 100,
                "sign_consistency_pct": max(share_positive, share_negative) * 100,
                "reference_sign": "positive" if share_positive >= share_negative else "negative",
            }
        )

    if not stability_data:
        return pl.DataFrame(
            {
                "feature": [],
                "ic_mean": [],
                "ic_std": [],
                "ic_ir": [],
                "positive_pct": [],
                "sign_consistency_pct": [],
                "reference_sign": [],
            }
        )
    return pl.DataFrame(stability_data).sort("ic_ir", descending=True)


# %% tags=[]
stability = bootstrap_ic(df=analysis, feature_cols=final_features, n_bootstrap=N_BOOTSTRAP)
print(f"Stability Selection ({N_BOOTSTRAP} bootstrap samples):")
print(stability)

# 实际应用已声明的阈值，而不只是把它写在说明中。
stable_features = stability.filter(
    pl.col("sign_consistency_pct") >= STABILITY_MIN_SIGN_CONSISTENCY_PCT
)
print()
print(
    f"features holding one sign in at least {STABILITY_MIN_SIGN_CONSISTENCY_PCT:.0f}% of "
    f"samples: {len(stable_features)} of {len(stability)}"
)
for _row in stable_features.iter_rows(named=True):
    print(
        f"  {_row['feature']:<32} {_row['reference_sign']:>8} in "
        f"{_row['sign_consistency_pct']:5.1f}% of samples"
    )

# 筛选会缩小后续步骤使用的特征集；原因见本单元上方的说明。
_dropped = [f for f in final_features if f not in set(stable_features["feature"].to_list())]
if not len(stable_features):
    raise ValueError(
        "no feature holds one sign in "
        f"{STABILITY_MIN_SIGN_CONSISTENCY_PCT:.0f}% of bootstrap samples; nothing survives "
        "selection, so there is no feature set to carry forward"
    )
final_features = [f for f in final_features if f in set(stable_features["feature"].to_list())]
print()
print(f"carried forward after the stability cut: {len(final_features)}")
if _dropped:
    print(f"dropped here: {', '.join(_dropped)}")

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 6))
stab_pd = stability.to_pandas()
ax.errorbar(
    stab_pd["feature"],
    stab_pd["ic_mean"],
    yerr=stab_pd["ic_std"],
    fmt="o",
    capsize=5,
    capthick=2,
    markersize=8,
)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_xlabel("Feature")
ax.set_ylabel("Mean IC ± Std")
ax.set_title("Feature IC Stability (Bootstrap)")
plt.xticks(rotation=45, ha="right")
show_with_alt(
    fig,
    (
        "An error-bar chart with the eight selected features along the horizontal axis, "
        "their names angled, and mean bootstrap information coefficient on the "
        "vertical axis against a solid line at zero. Each feature is a filled marker "
        "with a short vertical bar for one standard deviation across bootstrap "
        "samples; the bars are small enough that the ordering is unambiguous. The "
        "features are sorted left to right from the highest mean to the lowest. The "
        "leftmost four sit clearly above zero, led by the normalised true range, and "
        "the rightmost four sit below it, ending with a Bollinger percent-b measure."
    ),
)

# %% [markdown] tags=[]
# <a id="ml-based-feature-importance"></a>
#
# ## 基于 ML 的特征重要性
#
# 除 IC 排名外，ML 模型还可识别具有非线性预测力的特征。
# 这里快速拟合 LightGBM，并将其特征重要性与上述 IC 排名比较。

# %% tags=[]
from ml4t.diagnostic.metrics import analyze_ml_importance

ml_data = analysis.select(["timestamp", "symbol"] + final_features + ["fwd_return_1m"]).drop_nulls()
# 使用带列名的数据框进行拟合，而不是使用裸数组。这样 LightGBM 会记录真实特征名，置换重要性也会使用相同名称
# 重新预测，最终的重要性结果便按特征标注，而不是按列位置标注。
X = ml_data.select(final_features).to_pandas()
y = ml_data["fwd_return_1m"].to_numpy()

if len(X) > 100:
    from lightgbm import LGBMRegressor

    lgbm = LGBMRegressor(n_estimators=100, max_depth=5, verbose=-1, random_state=SEED)
    lgbm.fit(X, y)

    importance_result = analyze_ml_importance(
        model=lgbm,
        X=X,
        y=y,
        feature_names=final_features,
        methods=["mdi", "pfi"],
    )

    print("=== ML Feature Importance (LightGBM) ===\n")
    print(f"Consensus top features: {importance_result['consensus_ranking'][:10]}")
    print(f"Methods run: {importance_result['methods_run']}")
    if importance_result.get("method_agreement"):
        print(f"Method agreement: {importance_result['method_agreement']}")
    print(f"\n{importance_result['interpretation']}")

# %% [markdown] tags=[]
# **解读**：MDI（不纯度平均下降）衡量每个特征使树集成模型预测误差降低了多少。PFI（置换特征重要性）衡量
# 打乱某个特征后预测性能下降了多少。在 IC 和 ML 重要性两项排名中都靠前的特征，是最有希望用于生产的候选项。

# %% [markdown] tags=[]
# <a id="post-selection-verification"></a>
#
# ## 筛选后验证

# %% [markdown] tags=[]
# 筛选后应留下彼此并非近似重复的特征。是否做到这一点可以用数值检验，而不是假设：下方热图显示所选特征之间的
# 两两相关性，单元格还会打印其中的最大值。将它与 `CORR_THRESHOLD` 比较；这是过滤步骤实际使用的唯一阈值。
# 最大值远低于阈值，说明聚类比单独的两两相关性过滤去除了更多冗余；最大值接近阈值，则说明保留的特征中仍有一对
# 特征处于过滤步骤允许保留的边界附近。

# %% tags=[]
selected_matrix = features_df.select(final_features).drop_nulls()
corr_after = selected_matrix.corr().to_numpy()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_after, dtype=bool), k=1)
sns.heatmap(
    corr_after,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
    xticklabels=final_features,
    yticklabels=final_features,
    cbar_kws={"label": "Correlation"},
)
ax.set_title("Selected features: residual correlation")
show_with_alt(
    fig,
    (
        "A lower-triangular correlation heatmap of the eight selected features, each "
        "cell annotated with its correlation to two decimal places and shaded from "
        "blue through white to red by a colour bar spanning minus one to plus one. "
        "The diagonal is dark red at one. Off the diagonal the shading is pale, with "
        "the strongest pair being the two skip-recent momentum features, followed by "
        "each of those against the distance from the fifty-two week low. The "
        "remaining pairs sit near white, and several are mildly negative, including "
        "the normalised true range against each momentum feature."
    ),
)

np.fill_diagonal(corr_after, 0)
max_corr = np.abs(corr_after).max()
_i, _j = np.unravel_index(np.abs(corr_after).argmax(), corr_after.shape)
print(f"Max remaining correlation: {max_corr:.3f} (threshold was {CORR_THRESHOLD})")
print(f"  between {final_features[_i]} and {final_features[_j]}")

# %% [markdown] tags=[]
# <a id="selection-summary-and-output"></a>
#
# ## 筛选结果汇总与输出

# %% tags=[]
print("=" * 60)
print("FEATURE SELECTION REPORT")
print("=" * 60)
print(f"\nInitial Features:           {len(all_feature_cols)}")
print(f"After Correlation Filter:   {len(kept_after_corr)}")
print(f"Cluster Representatives:    {len(representatives)}")
print(f"After IC Filter:            {len(kept_after_ic)}")
print(f"Final Selected:             {len(final_features)}")
print(f"Removal Rate:               {100 * (1 - len(final_features) / len(all_feature_cols)):.1f}%")
print("\n" + "-" * 60)
print("SELECTED FEATURES FOR CHAPTER 9")
print("-" * 60)

for i, f in enumerate(final_features, 1):
    ic = ic_scores[f]
    stab_row = stability.filter(pl.col("feature") == f)
    ic_ir = stab_row["ic_ir"][0] if len(stab_row) > 0 else np.nan
    print(f"{i:2d}. {f:30s} IC={ic:+.4f}  IC_IR={ic_ir:.2f}")

print("=" * 60)

# %% tags=[]
# 保存供第 9 章使用的已选特征
OUTPUT_DIR = get_output_dir(8, "feature_selection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

selected_df = pl.DataFrame(
    {"feature": final_features, "ic": [ic_scores[f] for f in final_features]}
)
selected_df.write_parquet(OUTPUT_DIR / "selected_features.parquet")

filtered_features = features_df.select(["timestamp", "symbol"] + final_features)
filtered_features.write_parquet(OUTPUT_DIR / "features_selected.parquet")

print(f"Saved selected features to {OUTPUT_DIR}")
print(f"  - selected_features.parquet: {len(final_features)} features")
print(f"  - features_selected.parquet: {filtered_features.shape}")

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **横截面 IC** 是正确的因子评估方法，因为合并样本 IC 会混淆时间序列漂移与预测力。
# 2. `CORR_THRESHOLD` 相关性过滤会删除明显冗余；**聚类**则能发现特征家族内更细微的近似重复项。
# 3. 对相关性距离使用**平均连接法或完全连接法**（而非 Ward 法），因为 Ward 法假设欧氏几何结构。
# 4. **使用 HAC 调整后 p 值的 BH-FDR** 可在筛选大量候选项时控制错误发现。输入 BH-FDR 的 p 值来自各特征日度 IC
#    序列的 Newey-West t 统计量，而非 i.i.d. t 统计量，因为日度 IC 存在序列相关。若不进行多重检验校正，
#    与所选水平相同占比的零假设特征会仅因随机机会而达到该显著性水平；FDR_ALPHA 正是设定并校正这一水平的参数。
# 5. **Bootstrap 稳定性**能区分重采样后仍保持同一 IC 符号的特征，以及依赖少数时期的特征。稳定的符号不一定为正：
#    整个筛选过程都按 |IC| 排名。
# 6. 同时在 IC 和 ML 重要性排名中靠前的特征，是最有希望用于生产的候选项。
#
# **下一步**：参见 `06_robustness_sensitivity`，了解参数敏感性和按市场状态条件化的分析。
