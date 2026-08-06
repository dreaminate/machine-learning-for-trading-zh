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
# # 特征选择与去重
#
# **第 8 章：特征工程**
# **对应正文**：第 8.6 节 - 组合特征并控制搜索
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 特征工程流水线会产生大量候选，包括不同 lookback、变换和交互变体。
# 本 notebook 演示如何通过系统化选择和去重，
# 将候选缩减为聚焦、可用于生产的特征集合。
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
# ## 前置条件
#
# - 运行 [`03_financial_features`](../case_studies/etfs/03_financial_features.ipynb)
#   生成 `financial.parquet`
# - 需要 `ml4t-diagnostic` 和 `ml4t-engineer` 库
#
# ## 参考文献
#
# - Harvey, Liu, and Zhu (2016) — Multiple testing in factor research
# - Meinshausen and Bühlmann (2010) — Stability selection
#
# **输出**：供第 9 章后续流程使用的已选特征列表

# %% [markdown]
# ## 设置

# %%
"""特征选择与去重：将候选缩减为聚焦、可用于生产的集合。"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import statsmodels.api as sm
from ml4t.diagnostic.metrics import pooled_ic
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")

from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS

# %% tags=["parameters"]
START_DATE = "2006-01-01"
N_BOOTSTRAP = 50
MAX_SYMBOLS = 0
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 1. 加载 ETF 案例特征
#
# ETF 案例生成的特征位于 `case_studies/etfs/features/`。

# %%
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"

if not FEATURES_PATH.exists():
    raise FileNotFoundError(
        f"Features file not found at {FEATURES_PATH}. "
        "Please run case_studies/etfs/03_financial_features.py first."
    )

features_df = pl.read_parquet(FEATURES_PATH)
prices_df = load_etfs()

# 应用日期过滤
features_df = features_df.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
prices_df = prices_df.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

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

# %%
all_feature_cols = [c for c in features_df.columns if c not in ["timestamp", "symbol"]]
print(f"Available features: {len(all_feature_cols)}")
for i, col in enumerate(all_feature_cols, 1):
    print(f"  {i:2d}. {col}")

# %% [markdown]
# ## 2. 计算 Information Coefficient（IC）
#
# IC 衡量特征与前瞻收益之间的 Spearman 秩相关。
# 这里按**横截面**计算 IC，即逐日计算后取平均。
# Pooled IC 会混合时间序列漂移与横截面预测力。

# %%
# 合并特征与前瞻收益
analysis = features_df.join(
    labels_df.select(["timestamp", "symbol", "fwd_return_1m"]),
    on=["timestamp", "symbol"],
    how="inner",
).drop_nulls(subset=["fwd_return_1m"])

print(f"Analysis dataset: {analysis.shape}")

# %%
# 逐日计算横截面 IC
ic_by_date = analysis.group_by("timestamp").agg(
    [pl.corr(col, "fwd_return_1m", method="spearman").alias(col) for col in all_feature_cols]
)

# 汇总统计。日度 IC 序列存在序列相关，原因包括信息集重叠和慢变共同因子。
# 同时报告 iid t-stat，以及将 IC 时间序列对常数回归所得的 Newey-West HAC t-stat。
# 第 5 节 BH-FDR 使用 HAC 作为主要推断结果。
NW_MAXLAGS = 12
ic_results = {}
for col in all_feature_cols:
    daily_ics = ic_by_date[col].drop_nulls().to_numpy()
    if len(daily_ics) < 10:
        ic_results[col] = {"ic": np.nan, "n": len(daily_ics)}
        continue

    mean_ic = np.mean(daily_ics)
    std_ic = np.std(daily_ics, ddof=1)
    # 当 std_ic == 0 时，两条分支均返回 NaN，
    # 保证退化序列的 iid 与 HAC 输出内部一致
    if std_ic > 0:
        t_stat_iid = mean_ic / (std_ic / np.sqrt(len(daily_ics)))
        nw = sm.OLS(daily_ics, np.ones(len(daily_ics))).fit(
            cov_type="HAC", cov_kwds={"maxlags": NW_MAXLAGS}
        )
        t_stat_nw = float(nw.tvalues[0])
    else:
        t_stat_iid = np.nan
        t_stat_nw = np.nan
    ic_results[col] = {
        "ic": mean_ic,
        "ic_std": std_ic,
        "t_stat_iid": t_stat_iid,
        "t_stat_NW": t_stat_nw,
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

print(f"\nFeature IC Rankings (top 15) — Newey-West with {NW_MAXLAGS} lags:")
ic_df.head(15)

# %%
# IC 条形图
fig, ax = plt.subplots(figsize=(10, 8))
ic_pd = ic_df.to_pandas().sort_values("ic_abs", ascending=True)
colors = [COLORS["positive"] if ic > 0 else COLORS["negative"] for ic in ic_pd["ic"]]
ax.barh(ic_pd["feature"], ic_pd["ic"], color=colors)
ax.axvline(0, color="black", linewidth=0.5)
ax.axvline(0.02, color="orange", linestyle="--", alpha=0.7, label="IC threshold (0.02)")
ax.axvline(-0.02, color="orange", linestyle="--", alpha=0.7)
ax.set_xlabel("Information Coefficient (Spearman)")
ax.set_title("Feature IC Ranking")
ax.legend()
plt.show()

# %% [markdown]
# ## 3. 相关性过滤
#
# 高度相关特征提供重叠信息。先在完整面板，即全部日期 × 标的上计算相关性，
# 再删除 |r| > 0.9 的特征；每组冗余特征保留 IC 较高者。

# %%
feature_matrix = features_df.select(all_feature_cols).drop_nulls()
corr_np = feature_matrix.corr().to_numpy()

print(f"Correlation matrix: {corr_np.shape[0]} × {corr_np.shape[1]} features")


# %% [markdown]
# ### 删除冗余特征
# 对每组高度相关特征，贪心删除较弱者。


# %%
def filter_correlated_features(
    corr_matrix: np.ndarray,
    feature_names: list[str],
    ic_scores: dict[str, float] | None = None,
    threshold: float = 0.9,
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


# %%
ic_scores = {row["feature"]: row["ic"] for row in ic_df.to_dicts()}

kept_after_corr, removed_by_corr = filter_correlated_features(
    corr_matrix=corr_np,
    feature_names=all_feature_cols,
    ic_scores=ic_scores,
    threshold=0.9,
)

print("Correlation Filtering (threshold=0.9):")
print(f"  Before: {len(all_feature_cols)} features")
print(f"  After:  {len(kept_after_corr)} features")
print(f"  Removed: {removed_by_corr}")

# %% [markdown]
# ## 4. 聚类与去重
#
# 即使已删除相关性超过 0.9 的特征对，仍会存在大量近似重复特征。
# 层次聚类把相似特征归为一组，每个 cluster 选择一个代表，
# 从而在删除家族内冗余的同时保留跨家族多样性。
#
# **Linkage 选择**：使用 **average linkage** 而不是 Ward，
# 因为 Ward 假设欧氏距离，相关性距离不满足该假设；
# average 和 complete linkage 可用于任意距离。

# %%
# 为保留特征构建相关矩阵
surv_idx = [all_feature_cols.index(f) for f in kept_after_corr]
surv_corr = corr_np[np.ix_(surv_idx, surv_idx)]

# 距离 = 1 - |ρ|；NaN 相关按不相关处理，距离设为 1.0
dist_matrix = 1 - np.abs(np.nan_to_num(surv_corr, nan=0.0))
np.fill_diagonal(dist_matrix, 0)
dist_matrix = (dist_matrix + dist_matrix.T) / 2
dist_matrix = np.clip(dist_matrix, 0, 2)

dist_condensed = squareform(dist_matrix, checks=False)
link = linkage(dist_condensed, method="average")

# %%
# 聚类热力图
leaves = leaves_list(link)
reordered_names = [kept_after_corr[i] for i in leaves]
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
ax.set_title("Feature Correlation (Clustered, Average Linkage)")
ax.tick_params(axis="both", labelsize=8)
plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
plt.show()

# %% [markdown]
# 区块结构可以识别本质上衡量同一对象的特征。
# 每个区块内部相关性较高（>0.7），说明每个 cluster 保留一个代表即可；
# 区块之间相关性较低，代表真实多样化。

# %%
# 分配 cluster，并按最高 |IC| 选择代表
N_CLUSTERS = 5
clusters = fcluster(link, N_CLUSTERS, criterion="maxclust")

print(f"\n=== Factor Clusters ({N_CLUSTERS} groups) ===\n")
representatives = []

for c in range(1, N_CLUSTERS + 1):
    cluster_factors = [kept_after_corr[i] for i, clust in enumerate(clusters) if clust == c]
    best = max(cluster_factors, key=lambda f: abs(ic_scores.get(f, 0)))
    representatives.append(best)

    print(f"Cluster {c}:")
    for f in cluster_factors:
        marker = "  →" if f == best else "   "
        print(f"  {marker} {f}: IC = {ic_scores.get(f, 0):.4f}")

print(f"\nRepresentatives: {representatives}")

# %% [markdown]
# ## 5. 多重检验校正（BH-FDR）
#
# 测试大量特征时，部分结果会偶然显著。
# Benjamini-Hochberg FDR 用于控制期望误发现率。
#
# **推断口径**：输入 BH-FDR 的 p-value 来自各特征日度 IC 序列的
# **Newey-West HAC** t-statistic，与上表和 `06_robustness_sensitivity.py`
# 的主要指标一致。日度 IC 共享慢变共同因子与重叠信息集，
# 使用 iid t-stat 会夸大显著性。

# %%
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

ic_pvalues = []
ic_feature_names = []
for col in all_feature_cols:
    daily_ics = ic_by_date[col].drop_nulls().to_numpy()
    # 排除常数或非有限值退化序列，避免其产生 NaN p-value；
    # NaN 仍会扩大 BH 分母，并收紧每个有效特征的逐排名阈值。
    # 使用与上方 IC 排名循环相同的 std_ic > 0 保护条件
    if len(daily_ics) < 20 or np.std(daily_ics, ddof=1) == 0 or not np.isfinite(daily_ics).all():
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
    bh_result = benjamini_hochberg_fdr(ic_pvalues, alpha=0.05, return_details=True)

    n_significant_raw = sum(p < 0.05 for p in ic_pvalues)
    n_significant_fdr = sum(bh_result["rejected"])

    print(f"Features tested:                 {len(ic_pvalues)}")
    print(f"Significant at p<0.05 (raw):     {n_significant_raw}")
    print(f"Significant after BH-FDR:        {n_significant_fdr}")
    print(f"False discoveries prevented:     {n_significant_raw - n_significant_fdr}")

    survivors = [ic_feature_names[i] for i, r in enumerate(bh_result["rejected"]) if r]
    if survivors:
        print("\nFeatures surviving FDR correction:")
        for f in survivors:
            print(f"  - {f}")

# %% [markdown]
# ## 6. 选择流水线
#
# 依次应用过滤：相关性过滤 → IC 过滤 → top-K 选择。

# %%
# IC 过滤
IC_THRESHOLD = 0.01
kept_after_ic = [f for f in kept_after_corr if abs(ic_scores.get(f, 0)) >= IC_THRESHOLD]

print(f"IC Filtering (|IC| >= {IC_THRESHOLD}):")
print(f"  Before: {len(kept_after_corr)} features")
print(f"  After:  {len(kept_after_ic)} features")

# %%
# Top-K 选择
TOP_K = 10
ic_ranked = sorted(kept_after_ic, key=lambda f: abs(ic_scores.get(f, 0)), reverse=True)
final_features = ic_ranked[:TOP_K]

print(f"\nTop-{TOP_K} Selected Features:")
for i, f in enumerate(final_features, 1):
    print(f"  {i:2d}. {f} (IC={ic_scores[f]:.4f})")

# %% [markdown]
# ## 7. 通过 Bootstrap IC 进行稳定性选择
#
# 稳定性选择检验特征是否在不同 bootstrap 样本中保持重要。
# 在超过 80% 样本中排名较高的特征视为稳定。
#
# > **注意**：下方 bootstrap 对单行（date × symbol）抽样，并跨日期 pooled。
# > 更严格的方法应按*日期*执行 block bootstrap，以保留横截面结构。
# > 此处 pooled 版本只作快速过滤；生产系统应使用时间感知重采样。


# %%
def bootstrap_ic(
    df: pl.DataFrame,
    feature_cols: list[str],
    return_col: str = "fwd_return_1m",
    n_bootstrap: int = 50,
    sample_frac: float = 0.8,
) -> pl.DataFrame:
    """在 bootstrap 样本上计算 IC，以评估稳定性。

    使用开头通过 ``set_global_seeds(SEED)`` 设置的全局 numpy seed。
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
        stability_data.append(
            {
                "feature": col,
                "ic_mean": np.mean(valid),
                "ic_std": np.std(valid),
                "ic_ir": np.mean(valid) / (np.std(valid) + 1e-8),
                "positive_pct": np.mean(valid > 0) * 100,
            }
        )

    if not stability_data:
        return pl.DataFrame(
            {"feature": [], "ic_mean": [], "ic_std": [], "ic_ir": [], "positive_pct": []}
        )
    return pl.DataFrame(stability_data).sort("ic_ir", descending=True)


# %%
stability = bootstrap_ic(df=analysis, feature_cols=final_features, n_bootstrap=N_BOOTSTRAP)
print(f"Stability Selection ({N_BOOTSTRAP} bootstrap samples):")
stability

# %%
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
plt.show()

# %% [markdown]
# ## 8. 基于 ML 的特征重要性
#
# 除 IC 排名外，ML 模型还可识别具有非线性预测力的特征。
# 这里快速拟合 LightGBM，并将其特征重要性与上述 IC 排名比较。

# %%
from ml4t.diagnostic.metrics import analyze_ml_importance

ml_data = analysis.select(["timestamp", "symbol"] + final_features + ["fwd_return_1m"]).drop_nulls()
X = ml_data.select(final_features).to_numpy()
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

# %% [markdown]
# **结果解读**：MDI（Mean Decrease in Impurity）衡量各特征在树集成中
# 降低预测误差的程度。PFI（Permutation Feature Importance）衡量
# 打乱某特征后预测退化的程度。同时在 IC 和 ML importance 中排名较高的特征，
# 是最有力的生产候选。

# %% [markdown]
# ## 9. 选择后验证

# %%
# 验证已选特征之间相关性较低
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
ax.set_title("Selected Features — Residual Correlation")
plt.show()

np.fill_diagonal(corr_after, 0)
max_corr = np.abs(corr_after).max()
print(f"Max remaining correlation: {max_corr:.3f}")

# %% [markdown]
# ## 10. 选择摘要与输出

# %%
print("=" * 60)
print("FEATURE SELECTION REPORT")
print("=" * 60)
print(f"\nInitial Features:           {len(all_feature_cols)}")
print(f"After Correlation Filter:   {len(kept_after_corr)}")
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

# %%
# 保存已选特征，供第 9 章使用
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

# %% [markdown]
# ## 要点
#
# 1. **横截面 IC** 是正确的因子评估方法；pooled IC 会混合时间序列漂移与预测力
# 2. **相关性过滤**（|r| > 0.9）删除明显冗余；**聚类**识别特征家族内更隐蔽的近似重复
# 3. 相关性距离应使用 **average 或 complete linkage**，而不是 Ward；
#    Ward 假设欧氏几何
# 4. 筛选大量候选时，使用**带 HAC 调整 p-value 的 BH-FDR**控制误发现。
#    输入 BH-FDR 的 p-value 来自各特征日度 IC 序列的 Newey-West t-statistic，
#    而不是 iid t-stat，因为日度 IC 存在序列相关。若不做多重检验校正，
#    约 5% 的零假设特征会仅凭偶然性在 5% 水平显著
# 5. **Bootstrap 稳定性**区分 IC 稳健的特征与依赖少数异常时期的特征
# 6. 同时在 IC 与 ML importance 中排名较高的特征，是最有力的生产候选
#
# **下一步**：`06_robustness_sensitivity` - 参数敏感性与按 regime 条件分析
