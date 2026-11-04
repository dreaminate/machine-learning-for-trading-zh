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
# <a id="shap-analysis-model-explainability-and-drift-detection"></a>
#
# # SHAP 分析：模型可解释性与漂移检测
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.5 节**：使用 SHAP 解释模型
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 演示如何使用 SHAP（SHapley Additive exPlanations）解释金融数据上的 GBM 预测。TreeSHAP 可在多项式时间内提供精确的 Shapley 值，以便进行常规模型诊断。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 计算 LightGBM 模型的全局和局部 SHAP 解释
# - 使用 SHAP 交互值分析特征交互
# - 比较 SHAP、PFI 和 MDI 重要性排名，以寻找共识
# - 检测各 walk-forward 折之间的特征漂移
# - 使用基于 SHAP 的特征选择进行剪枝和重新训练
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.5 节**：SHAP 理论、交互分解、漂移监控
# - **第 11.4 节**：SHAP 简介、依赖图
# - **第 23 章**：生产监控系统
# - **相关内容**：`09_xai_limitations`（解释不稳定性）、`11_conformal_gbm`（不确定性量化）
#
# <a id="references"></a>
#
# ## 参考文献
# - Lundberg & Lee (2017). "A Unified Approach to Interpreting Model Predictions"
# - Lundberg et al. (2020). "From Local Explanations to Global Understanding with Explainable AI for Trees"

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %%
"""SHAP 分析：GBM 的模型可解释性与特征漂移检测。"""

import warnings
from pathlib import Path

# lightgbm 必须在 scikit-learn 之前加载：进程会使用最先加载的 OpenMP runtime，
# 否则 sklearn 所加载的 runtime 会导致 LightGBM 在 macOS ARM64 上下一次多线程拟合时崩溃。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from sklearn.inspection import permutation_importance

from case_studies.utils.analytics import PRIMARY_LABELS, SHORT_NAMES
from utils.modeling import load_modeling_dataset
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# LightGBM 在带 eval_set 的数组上拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。仅屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


def cross_sectional_ic_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
) -> float:
    """计算某折内跨日期的平均横截面 Spearman IC。"""
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


# %% tags=["parameters"]
# 0 表示完整资产范围。该上限影响本 notebook 的 ETF 折及出版用 beeswarm 的两个面板，后两者会加载各自的案例研究数据。说明文字必须放在变量声明之前：若行尾注释包含 `=`，papermill 检查器将无法解析该行，参数覆盖也就无法生效。
MAX_SYMBOLS = 0
SEED = 42
# 以仓库根目录为锚点，无论内核的工作目录是什么，产物都会保存到本章输出目录。
OUTPUT_DIR = get_output_dir(12, "shap_analysis")


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="2-load-data"></a>
#
# ## 2. 加载数据

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d", max_symbols=MAX_SYMBOLS)
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

# 使用第一个 walk-forward 折
split = mds.splits[0]
train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
test_mask = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values

# 删除 NaN 标签
train_valid = np.isfinite(y_train)
test_valid = np.isfinite(y_test)
X_train, y_train = X_train[train_valid], y_train[train_valid]
X_test, y_test = X_test[test_valid], y_test[test_valid]

# 保留测试日期和标的，用于漂移分析和横截面 IC 计算
test_entity_col = mds.entity_cols[0]
dates_test = df.loc[test_mask, date_col].values[test_valid]
symbols_test = df.loc[test_mask, test_entity_col].values[test_valid]

print(f"ETFs: {len(X_train):,} train / {len(X_test):,} test ({len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="3-train-lightgbm-model"></a>
#
# ## 3. 训练 LightGBM 模型

# %%
lgb_params = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "num_leaves": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbose": -1,
}

model = lgb.LGBMRegressor(**lgb_params)
model.fit(X_train, y_train)

# %% [markdown]
# <a id="4-shap-value-computation"></a>
#
# ## 4. 计算 SHAP 值
#
# TreeSHAP 在 $O(TLD^2)$ 时间内计算精确的 Shapley 值，其中 $T$ 为树的数量，$L$ 为叶节点数量，$D$ 为树的深度。

# %%
explainer = shap.TreeExplainer(model)
shap_values_test = explainer.shap_values(X_test)

# %% [markdown]
# <a id="5-shap-beeswarm-plot"></a>
#
# ## 5. SHAP Beeswarm 图
#
# Beeswarm 图展示各特征的 SHAP 值在测试集上的分布。每个点代表一个样本；横向位置表示 SHAP 值，颜色表示原始特征值。

# %%
explanation = shap.Explanation(
    values=shap_values_test,
    base_values=np.full(len(shap_values_test), explainer.expected_value),
    data=X_test,
    feature_names=FEATURE_COLS,
)

shap.plots.beeswarm(explanation, max_display=15, show=False)
show_with_alt(
    plt.gcf(),
    "SHAP beeswarm: one row per feature ordered by mean absolute attribution, one dot "
    "per observation positioned by its SHAP value and coloured by that feature's own "
    "value.",
)

# %% [markdown]
# **解读**：位于顶部的特征平均而言对预测贡献最大。颜色梯度揭示非线性关系：如果较高特征值（红点）聚集在一侧、较低值（蓝点）聚集在另一侧，则该特征与预测值呈单调关系。

# %% [markdown]
# <a id="6-global-feature-importance"></a>
#
# ## 6. 全局特征重要性
#
# 平均 |SHAP| 根据各特征对所有预测的平均贡献幅度进行排序。

# %%
mean_abs_shap = np.abs(shap_values_test).mean(axis=0)
importance_df = pl.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_abs_shap}).sort(
    "mean_abs_shap", descending=True
)
importance_df

# %%
fig, ax = plt.subplots(figsize=(8, 6))
top_n_display = min(15, len(importance_df))
plot_df = importance_df.head(top_n_display)
ax.barh(
    range(top_n_display),
    plot_df["mean_abs_shap"].reverse().to_list(),
    color=COLORS["slate"],
)
ax.set_yticks(range(top_n_display))
ax.set_yticklabels(plot_df["feature"].reverse().to_list())
ax.set_xlabel("Mean |SHAP Value|")
ax.set_title("Mean absolute SHAP value by feature")
show_with_alt(
    fig,
    "Horizontal bars of mean absolute SHAP value, one per feature, ordered from the largest down.",
)

# %% [markdown]
# <a id="7-feature-importance-consensus"></a>
#
# ## 7. 特征重要性共识
#
# 将 SHAP 与置换特征重要性（PFI）和平均不纯度下降（MDI）进行比较，可识别在不同方法下都保持重要的特征。
#
# | 方法 | 思路 | 优势 |
# |--------|----------|-----------|
# | **MDI** | 树划分 | 速度快，但偏向高基数特征 |
# | **PFI** | 打乱特征 | 与模型无关，可衡量特征真实重要性 |
# | **SHAP** | 博弈论方法 | 定义一致，可解释单次预测 |

# %%
# MDI：模型内置特征重要性
mdi_importance = model.feature_importances_

# PFI：置换特征重要性
pfi_result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED)
pfi_importance = pfi_result.importances_mean

# %%
# 构建排名
rankings = {}
for method_name, values in [
    ("MDI", mdi_importance),
    ("PFI", pfi_importance),
    ("SHAP", mean_abs_shap),
]:
    order = np.argsort(values)[::-1]
    rankings[method_name] = [FEATURE_COLS[i] for i in order]

consensus_df = pl.DataFrame(
    {
        "rank": list(range(1, min(15, len(FEATURE_COLS)) + 1)),
        "MDI": rankings["MDI"][:15],
        "PFI": rankings["PFI"][:15],
        "SHAP": rankings["SHAP"][:15],
    }
)
consensus_df

# %% [markdown]
# **解读**：在三种方法中都排名靠前的特征，其重要性更稳健。MDI 独自给出的高排名往往反映特征基数较高；PFI 可捕捉树划分遗漏的交互；SHAP 则能捕捉非线性效应。

# %% [markdown]
# <a id="8-local-explanation"></a>
#
# ## 8. 局部解释
#
# SHAP 通过展示每个特征如何使预测偏离期望值（基线），来解释单次预测。

# %%
idx = 0
prediction = model.predict(X_test[idx : idx + 1])[0]
expected_value = explainer.expected_value
shap_vals = shap_values_test[idx]

local_df = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "shap_value": shap_vals,
        "feature_value": X_test[idx],
    }
).sort("shap_value", descending=True)

# %% [markdown]
# 下方瀑布图显示了特征贡献如何从基线累积到最终预测值。

# %%
local_df

# %%
print(f"Baseline: {expected_value:.4f} → Prediction: {prediction:.4f} (Actual: {y_test[idx]:.4f})")

# %% [markdown]
# <a id="9-dependence-plot"></a>
#
# ## 9. 依赖图
#
# 展示某个特征值与其 SHAP 值之间的关系，以揭示非线性和交互作用。

# %%
top_feat = importance_df["feature"][0]
second_feat = importance_df["feature"][1]
top_idx = FEATURE_COLS.index(top_feat)
second_idx = FEATURE_COLS.index(second_feat)

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(
    X_test[:, top_idx],
    shap_values_test[:, top_idx],
    c=X_test[:, second_idx],
    cmap="RdBu_r",
    s=8,
    alpha=0.6,
)
ax.set_xlabel(top_feat)
ax.set_ylabel("SHAP Value")
ax.set_title(f"SHAP value against {top_feat}")
plt.colorbar(scatter, ax=ax, label=second_feat)
show_with_alt(
    fig,
    f"Scatter of the SHAP value for {top_feat} against that feature's own value, one "
    f"point per observation, coloured by {second_feat}.",
)

# %% [markdown]
# **解读**：颜色梯度揭示第二个特征的交互作用如何调节 SHAP 贡献。在某个特征值处，如果点的颜色在垂直方向分离，就表示交互作用正在发挥影响。

# %% [markdown]
# <a id="10-shap-interaction-values"></a>
#
# ## 10. SHAP 交互值
#
# TreeSHAP 将预测分解为主效应和两两交互效应：
#
# $$f(x) = E[f(X)] + \sum_{j} \phi_j^{\text{main}} + \sum_{j < k} \phi_{jk}^{\text{interaction}}$$

# %%
# 使用子样本计算完整模型的交互值
sample_size = min(200, len(X_test))
TOP_N = min(10, len(FEATURE_COLS))
top_feature_names = importance_df["feature"][:TOP_N].to_list()
top_feature_idxs = [FEATURE_COLS.index(f) for f in top_feature_names]

shap_interaction = explainer.shap_interaction_values(X_test[:sample_size])

# 仅保留排名靠前的特征以供展示
interaction_top = shap_interaction[:, top_feature_idxs, :][:, :, top_feature_idxs]
mean_interaction = np.abs(interaction_top).mean(axis=0)

# %%
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(mean_interaction, cmap="YlOrRd", aspect="equal")
ax.set_xticks(range(TOP_N))
ax.set_xticklabels(top_feature_names, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(TOP_N))
ax.set_yticklabels(top_feature_names, fontsize=9)
ax.set_title("Mean absolute SHAP interaction between the leading features")
plt.colorbar(im, ax=ax, label="Mean |Interaction|", shrink=0.8)
show_with_alt(
    fig,
    "Square heatmap of mean absolute SHAP interaction, the leading features on both "
    "axes, with each feature's main effect on the diagonal.",
)

# %% [markdown]
# **解读**：对角线元素表示主效应，非对角线元素量化两两交互。较强的非对角单元表示特征 SHAP 贡献会依赖其他特征的取值，说明底层关系受到市场状态影响。

# %% [markdown]
# <a id="approximate-friedman-h-statistic"></a>
#
# ### 近似 Friedman H-统计量
#
# H-统计量（Friedman 和 Popescu，2008）将交互强度衡量为一对特征的联合效应中归因于交互部分、而非两个主效应的比例。其取值范围为 0 到 1；对某一特征库而言，什么数值具有实际意义属于约定，并非本 notebook 测量得出的阈值。

# %%
main_effects = np.diag(mean_interaction)

# 根据 SHAP 交互项近似计算 H；基于 PD 的定义见 Friedman 和 Popescu（2008）
h_approx_matrix = np.zeros((TOP_N, TOP_N))
for i in range(TOP_N):
    for j in range(i + 1, TOP_N):
        interaction_ij = mean_interaction[i, j] + mean_interaction[j, i]
        total_ij = main_effects[i] + main_effects[j] + interaction_ij
        h_approx_matrix[i, j] = interaction_ij / total_ij if total_ij > 0 else 0
        h_approx_matrix[j, i] = h_approx_matrix[i, j]

# 显示最强的交互项
strong_pairs = []
for i in range(TOP_N):
    for j in range(i + 1, TOP_N):
        if h_approx_matrix[i, j] > 0.05:
            strong_pairs.append(
                {
                    "feature_1": top_feature_names[i],
                    "feature_2": top_feature_names[j],
                    "H_approx": round(h_approx_matrix[i, j], 3),
                }
            )

if strong_pairs:
    h_strong_df = pl.DataFrame(strong_pairs).sort("H_approx", descending=True)
else:
    h_strong_df = pl.DataFrame(schema={"feature_1": str, "feature_2": str, "H_approx": float})
h_strong_df

# %% [markdown]
# <a id="11-drift-detection-across-walk-forward-folds"></a>
#
# ## 11. 检测 Walk-Forward 各折之间的漂移
#
# 跨 walk-forward 折追踪各特征的平均 SHAP 绝对值，可以在绩效指标变化之前发现机制变化。`DRIFT_THRESHOLD` 是本 notebook 设定为值得关注的百分比变化，它属于约定值，而非测量得出的截断点。

# %%
DRIFT_THRESHOLD = 50  # 漂移百分比阈值

fold_importances = []
for fold_idx, split in enumerate(mds.splits):
    fold_train = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    fold_test = (df[date_col] >= split["val_start"]) & (df[date_col] <= split["val_end"])

    Xtr = df.loc[fold_train, FEATURE_COLS].values
    ytr = df.loc[fold_train, mds.label_col].values
    Xte = df.loc[fold_test, FEATURE_COLS].values

    valid_tr = np.isfinite(ytr)
    Xtr, ytr = Xtr[valid_tr], ytr[valid_tr]

    if len(Xtr) < 100 or len(Xte) < 50:
        continue

    fold_model = lgb.LGBMRegressor(**lgb_params)
    fold_model.fit(Xtr, ytr)

    fold_explainer = shap.TreeExplainer(fold_model)
    fold_shap = fold_explainer.shap_values(Xte)
    fold_importance = np.abs(fold_shap).mean(axis=0)

    fold_importances.append(
        {"fold": fold_idx, **dict(zip(FEATURE_COLS, fold_importance, strict=False))}
    )

fold_imp_df = pl.DataFrame(fold_importances)

# %% [markdown]
# 漂移分析将各折的重要性与第一折作比较。百分比变化只有在分母有意义时才可解释；若某特征的基线平均 SHAP 绝对值接近零，轻微的绝对变化也会变成极大的百分比。因此，仅对基线重要性超过最大特征一定比例的特征进行漂移排名。

# %%
if len(fold_importances) >= 2:
    baseline = {k: v for k, v in fold_importances[0].items() if k != "fold"}
    importance_floor = 0.05 * max(baseline.values())

    drift_records = []
    for feat in FEATURE_COLS:
        base_val = baseline[feat]
        if base_val < importance_floor:
            continue
        values = fold_imp_df[feat].to_list()
        max_change = max(abs(v - base_val) / base_val * 100 for v in values[1:])
        drift_records.append(
            {
                "feature": feat,
                "baseline_shap": round(base_val, 5),
                "max_change_pct": round(max_change, 1),
            }
        )

    drift_df = pl.DataFrame(drift_records).sort("max_change_pct", descending=True)
    drifted_features = drift_df.filter(pl.col("max_change_pct") > DRIFT_THRESHOLD)

# %% [markdown]
# <a id="features-whose-importance-shifts-more-than-drift_threshold-across-folds"></a>
#
# ### 各折间重要性变化超过 `DRIFT_THRESHOLD` 的特征

# %%
if len(fold_importances) < 2:
    drifted_features = pl.DataFrame(
        schema={"feature": str, "baseline_shap": float, "max_change_pct": float}
    )
drifted_features

# %%
# 可视化排名靠前特征在各折中的重要性
if len(fold_importances) >= 2:
    top_drift = drift_df["feature"][:6].to_list()
    fig, ax = plt.subplots(figsize=(10, 5))
    folds = fold_imp_df["fold"].to_list()
    drift_palette = [
        COLORS["blue"],
        COLORS["amber"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["slate"],
        COLORS["negative"],
    ]
    for i, feat in enumerate(top_drift):
        ax.plot(
            folds,
            fold_imp_df[feat].to_list(),
            marker="o",
            color=drift_palette[i % len(drift_palette)],
            label=feat,
            linewidth=1.5,
        )
    lead_feat = drift_df["feature"][0]
    lead_change = drift_df["max_change_pct"][0]
    ax.set_xlabel("Walk-Forward Fold")
    ax.set_ylabel("Mean |SHAP|")
    ax.set_title("Mean absolute SHAP by walk-forward fold, one line per feature")
    ax.legend(fontsize=8, ncol=2)
    show_with_alt(
        fig,
        "Mean absolute SHAP value against walk-forward fold, one line per leading "
        "feature, showing how each feature's attribution moves from fold to fold.",
    )

# %% [markdown]
# **解读**：重要性在不同折间大幅变化的特征，可能表示信号依赖市场状态。重要性稳定意味着关系较稳健；重要性下降则是概念漂移的早期警报，应在表现退化之前调查。

# %% [markdown]
# <a id="12-shap-based-feature-selection"></a>
#
# ## 12. 基于 SHAP 的特征选择
#
# 按平均 |SHAP| 对特征排序，使用前 $k$ 个特征重新训练，并在该折的**验证**窗口评估横截面 IC；上方的模型选择已经使用过这一窗口。删去噪声特征可以减少模型需要拟合的内容，从而可能提升表现；本例是否如此，以曲线为准。


# %%
ranked_features = importance_df["feature"].to_list()
k_values = [5, 10, 15, len(FEATURE_COLS)]

selection_results = []
for k in k_values:
    top_k = ranked_features[:k]
    top_k_idxs = [FEATURE_COLS.index(f) for f in top_k]

    m = lgb.LGBMRegressor(**lgb_params)
    m.fit(X_train[:, top_k_idxs], y_train)
    pred = m.predict(X_test[:, top_k_idxs])
    ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
    selection_results.append({"top_k": k, "ic": round(ic, 4), "features_used": len(top_k)})

selection_df = pl.DataFrame(selection_results)
selection_df

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(
    selection_df["top_k"],
    selection_df["ic"],
    "o-",
    color=COLORS["slate"],
    linewidth=2,
    markersize=8,
)
# NaN 是浮点值而非 null，因此需要显式过滤（若 top-k 特征全部为市场层面特征，则横截面 IC 未定义；见下文）。
defined_ic = selection_df.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
best_row = defined_ic.sort("ic", descending=True).row(0, named=True)
ax.set_xlabel("Number of Features (Top-k by SHAP)")
ax.set_ylabel("Validation IC")
ax.set_title("Validation IC against the number of SHAP-ranked features kept")
show_with_alt(
    fig,
    "Validation IC against the number of top-ranked features retained, one point per subset size.",
)

# %% [markdown]
# **结果解读**：上方的 `selection_df` 表列出了准确数值；在此折上，所有 SHAP 排序子集的验证 IC 都接近零，而且 IC 不会随 $k$ 单调变化。五特征子集是一个特殊情况：其平均 |SHAP| 排名前五的特征全部为市场层面序列（收益率曲线斜率和 z-score、市场状态持续时间，以及经过分数差分的 QQQ/VNQ 价格），这些特征在**同一日期的所有标的上取值相同**。只使用这些特征的模型每天都会对横截面所有标的给出相同预测，因此横截面 IC 未定义（报告为 `NaN`）。这说明横截面信号必须来自*跨资产*变化的特征，不能仅依赖宏观状态。在能够计算 IC 的子集中，没有一个 IC 显著异于零：在全特征验证 IC 本身都无法与零区分的状态下，按 SHAP 排名进行剪枝没有可恢复的信号，因此既不能挽救也不会损害表现。SHAP 剪枝是否有效，需在全特征 IC 为正的折上检验；`04_optuna_tuning` 采用 walk-forward HPO，并通过交叉验证证据而非单一数据折回答这一问题。

# %% [markdown]
# <a id="publication-figure-artifact"></a>
#
# ### 出版图表产物
#
# 书中的 beeswarm 图从冻结产物中读取 ETF 和 SP500 期权的精简 SHAP 数组，因此修改格式时无需重新训练 GBM。

# %%
BEESWARM_CASE_STUDIES = ["etfs", "sp500_options"]
MAX_BEESWARM_SAMPLES = 5000


def _build_beeswarm_panel(cs_id: str, label: str) -> dict[str, np.ndarray | str | int]:
    mds_panel = load_modeling_dataset(cs_id, label, max_symbols=MAX_SYMBOLS)
    df_panel = mds_panel.dataset.to_pandas()
    features_panel = mds_panel.feature_names
    split_panel = mds_panel.splits[0]

    train_mask_panel = (df_panel[mds_panel.date_col] >= split_panel["train_start"]) & (
        df_panel[mds_panel.date_col] <= split_panel["train_end"]
    )
    test_mask_panel = (df_panel[mds_panel.date_col] >= split_panel["val_start"]) & (
        df_panel[mds_panel.date_col] <= split_panel["val_end"]
    )

    X_train_panel = df_panel.loc[train_mask_panel, features_panel].values
    y_train_panel = df_panel.loc[train_mask_panel, mds_panel.label_col].values
    X_test_panel = df_panel.loc[test_mask_panel, features_panel].values
    y_test_panel = df_panel.loc[test_mask_panel, mds_panel.label_col].values

    valid_train = np.isfinite(y_train_panel)
    X_train_panel, y_train_panel = X_train_panel[valid_train], y_train_panel[valid_train]
    valid_test = np.isfinite(y_test_panel)
    X_test_panel = X_test_panel[valid_test]

    if len(X_test_panel) > MAX_BEESWARM_SAMPLES:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X_test_panel), MAX_BEESWARM_SAMPLES, replace=False)
        X_test_panel = X_test_panel[idx]

    panel_model = lgb.LGBMRegressor(**lgb_params)
    panel_model.fit(X_train_panel, y_train_panel)
    panel_explainer = shap.TreeExplainer(panel_model)
    panel_shap_values = panel_explainer.shap_values(X_test_panel)

    return {
        "display_name": SHORT_NAMES.get(cs_id, cs_id),
        "feature_names": np.array(features_panel),
        "x_test": X_test_panel.astype(np.float32),
        "shap_values": panel_shap_values.astype(np.float32),
        "n_samples": len(X_test_panel),
    }


def write_figure_12_7_artifact() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = {}
    panel_ids = []
    skipped = []
    for cs_id in BEESWARM_CASE_STUDIES:
        label = PRIMARY_LABELS.get(cs_id)
        if label is None:
            continue
        try:
            panels[cs_id] = _build_beeswarm_panel(cs_id, label)
        except FileNotFoundError as exc:
            # 书中图表需要包含所有面板，但仅有一个案例研究产物的读者也应能获得本 notebook 自身的分析。记录缺失的面板，而非因此终止整个运行。
            skipped.append(f"{cs_id} ({exc})")
            continue
        panel_ids.append(cs_id)

    if skipped:
        print("Beeswarm panels skipped for want of artifacts: " + "; ".join(skipped))

    artifact = OUTPUT_DIR / "figure_12_7_shap_beeswarm.npz"
    payload: dict[str, np.ndarray | str | int] = {"panel_ids": np.array(panel_ids)}
    for cs_id, panel in panels.items():
        for key, value in panel.items():
            payload[f"{cs_id}__{key}"] = value
    np.savez(artifact, **payload)
    return artifact


figure_12_7_artifact = write_figure_12_7_artifact()
print(f"Wrote publication figure artifact: {figure_12_7_artifact}")

# %% [markdown]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点总结
#
# **全局重要性**：在本折上，SHAP、PFI 和 MDI 的结果只有部分一致。三种排序均将某些特征列为重要时，解释对方法的选择具有稳健性；若结果不一致，则解释依赖具体方法，因此在报告模型理由时应注明采用的方法。
#
# **交互作用**：SHAP 交互矩阵可显示预测是由近似主效应构成（对角线占主导），还是由条件于市场状态的特征组合承载信号（非对角单元较强）。在此折上，交互矩阵只是诊断工具；若要得出结论，需与相邻折上的同类矩阵比较，而非依据预设期望。
#
# **漂移检测**：观察指标是各特征在每折上的平均 |SHAP|，跨 walk-forward 折追踪，并汇总为相对第 0 折基线的最大百分比变化。只有基线时具有实际重要性的特征才会报告该百分比：重要性接近零的特征将被排除，否则分母接近零会把极小的绝对变化放大成虚假的“漂移”。观测到的变化是否值得采取行动取决于阈值；`DRIFT_THRESHOLD` 是本 notebook 采用的约定，不能直接推广到其他资产范围或特征库。
#
# **特征选择**：在本折上，所有按 SHAP 排序的子集验证 IC 均接近零，且 IC 不随 $k$ 单调变化，因此没有任何子集可与全特征基线或零值明确区分。这里无法展示“$k < N$ 时 IC 达峰值”这一模式；`04_optuna_tuning` 在全特征 IC 为正的折上会检验该模式。
#
# **下一步**：解释不稳定性分析见 `09_xai_limitations`；利用预测区间量化不确定性见 `11_conformal_gbm`。
