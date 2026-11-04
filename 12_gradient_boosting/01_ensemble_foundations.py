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
# <a id="ensemble-foundations-random-forests-vs-gradient-boosting"></a>
#
# # 集成模型基础：Random Forest 与梯度提升的比较
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 在 Chen-Pelger-Zhu（2020）公司特征数据集上比较 bagging（Random Forest）与 boosting（XGBoost、LightGBM、CatBoost）。该数据集由股票-月份观测组成，包含匿名化特征和预设的时间切分。下方加载步骤会打印每个切分包含的行数和特征数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 在大型金融横截面数据集上比较 Random Forest（bagging）与 XGBoost、LightGBM 和 CatBoost（boosting）
# - 使用时间留出切分上的 rank IC 评估模型
# - 分析不同集成方法的特征重要性差异
# - 衡量该基准中 Random Forest 与三种 GBM 程序库之间的 IC 差距
#
# **书中对应内容**：第 12.1 节讨论从平均集成（RF）到逐步误差校正（boosting）的发展。本 notebook 将这一比较落实为实证分析。
#
# **预备条件**：Chen-Pelger-Zhu 公司特征数据集（通过 `load_firm_characteristics` 加载）
#
# **跨章节比较**：这些结果将供第 14 章（潜在因子模型）和第 20 章（模型综合）使用，以便在同一基准上比较不同方法。

# %%
"""集成模型基础：在金融收益预测任务上对比 bagging 与 boosting。"""

import warnings

import catboost as cb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb
from IPython.display import Markdown, display
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from data import load_firm_characteristics
from utils.paths import display_path, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, COLORS, show_with_alt

# 在带 eval_set 的数组上拟合时，LightGBM 会记录合成特征名；之后使用不含特征名的数组预测时，sklearn 每次都会发出警告。仅屏蔽这一条具体消息，而非整个警告类别：拟合和预测结果不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

OUTPUT_DIR = get_output_dir(12, "us_firm_characteristics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% tags=["parameters"]
SEED = 42


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="1-load-firm-characteristics-dataset"></a>
#
# ## 1. 加载公司特征数据集
#
# Chen-Pelger-Zhu 数据集提供了清晰的基准：公司特征经过匿名化，且预先设定了时间切分。因此，切分边界由数据集本身确定，而非在此处人为选择。

# %%
train_df = load_firm_characteristics(split="train")
valid_df = load_firm_characteristics(split="valid")
test_df = load_firm_characteristics(split="test")

feature_cols = [c for c in train_df.columns if c not in ["timestamp", "ret", "split", "stock_id"]]

X_train = train_df.select(feature_cols).to_numpy()
y_train = train_df["ret"].to_numpy()
X_valid = valid_df.select(feature_cols).to_numpy()
y_valid = valid_df["ret"].to_numpy()
X_test = test_df.select(feature_cols).to_numpy()
y_test = test_df["ret"].to_numpy()


def _span(frame: pl.DataFrame) -> str:
    """报告数据切分的首末年份，使边界由数据本身确定。"""
    return f"{frame['timestamp'].min():%Y}-{frame['timestamp'].max():%Y}"


for _name, _frame, _X in [
    ("Train", train_df, X_train),
    ("Valid", valid_df, X_valid),
    ("Test", test_df, X_test),
]:
    print(f"{_name}: {len(_X):,} observations, {_span(_frame)}")
print(f"Features: {len(feature_cols)} characteristics")

# %% [markdown]
# <a id="2-evaluation-framework"></a>
#
# ## 2. 评估框架
#
# 我们以 Spearman 秩 IC 作为主要指标（衡量横截面排序质量），并辅以 $R^2$ 和 MSE。


# %%
def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算 IC（Spearman）、R² 和 MSE。"""
    ic, ic_pvalue = stats.spearmanr(y_true, y_pred)
    return {
        "ic": ic,
        "ic_pvalue": ic_pvalue,
        "r2": r2_score(y_true, y_pred),
        "mse": mean_squared_error(y_true, y_pred),
    }


# %% [markdown]
# <a id="3-model-comparison"></a>
#
# ## 3. 模型比较
#
# 我们根据 Gu、Kelly 和 Xiu（2020）的资产定价指南设置超参数，并训练四个模型。Random Forest 作为 bagging 基线；按照 §12.1 的论述，GBM 必须胜过该基线，才足以证明其顺序建模的复杂度有价值。

# %%
results = []
predictions = {}

# %% [markdown]
# <a id="random-forest-the-bagging-baseline"></a>
#
# ### Random Forest：bagging 基线
#
# Random Forest 对独立树的结果取平均，从而降低方差；但系统性偏差仍然存在（§12.1）。

# %%
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=100,
    max_features=0.3,
    n_jobs=-1,
    random_state=SEED,
    verbose=0,
)
rf_model.fit(X_train, y_train)

rf_metrics = {
    "valid": evaluate_model(y_valid, rf_model.predict(X_valid)),
    "test": evaluate_model(y_test, rf_model.predict(X_test)),
}
predictions["RandomForest"] = rf_model.predict(X_test)
results.append(
    {
        "model": "Random Forest",
        **{f"{s}_{k}": v for s, m in rf_metrics.items() for k, v in m.items()},
    }
)

print(
    f"Random Forest, valid IC: {rf_metrics['valid']['ic']:.4f}, test IC: {rf_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# ### XGBoost
#
# XGBoost 对叶节点权重加入 L1/L2 正则化，并使用二阶梯度近似。通过提前停止选择迭代次数：验证损失趋于平稳时模型停止训练。

# %%
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,  # 作为迭代上限；通过提前停止选择实际迭代次数
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    early_stopping_rounds=50,
    random_state=SEED,
    verbosity=0,
)
xgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

xgb_metrics = {
    "valid": evaluate_model(y_valid, xgb_model.predict(X_valid)),
    "test": evaluate_model(y_test, xgb_model.predict(X_test)),
}
predictions["XGBoost"] = xgb_model.predict(X_test)
results.append(
    {"model": "XGBoost", **{f"{s}_{k}": v for s, m in xgb_metrics.items() for k, v in m.items()}}
)

print(
    f"XGBoost, valid IC: {xgb_metrics['valid']['ic']:.4f}, test IC: {xgb_metrics['test']['ic']:.4f}"
)
print(f"  Early stopping at {xgb_model.best_iteration} / 1000 rounds")

# %% [markdown]
# ### LightGBM
#
# LightGBM 采用按叶节点生长和直方图分箱，在大型数据集上速度最快。主要复杂度控制参数是 `num_leaves`，而非 `max_depth`。

# %%
lgb_model = lgb.LGBMRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=100,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=SEED,
    verbose=-1,
)
lgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])

lgb_metrics = {
    "valid": evaluate_model(y_valid, lgb_model.predict(X_valid)),
    "test": evaluate_model(y_test, lgb_model.predict(X_test)),
}
predictions["LightGBM"] = lgb_model.predict(X_test)
results.append(
    {"model": "LightGBM", **{f"{s}_{k}": v for s, m in lgb_metrics.items() for k, v in m.items()}}
)

print(
    f"LightGBM, valid IC: {lgb_metrics['valid']['ic']:.4f}, test IC: {lgb_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# ### CatBoost
#
# CatBoost 使用对称（oblivious）树：同一深度的所有节点都采用相同划分，因此推理可以转化为位运算。注意其 API 差异：
# 使用 `iterations`（而非 `n_estimators`）、`depth`（而非 `max_depth`）、`l2_leaf_reg`
# （而非 `reg_lambda`），以及 `colsample_bylevel`（逐层采样；XGBoost/LightGBM 则按树采样）。

# %%
cb_model = cb.CatBoostRegressor(
    iterations=300,
    depth=4,
    learning_rate=0.05,
    l2_leaf_reg=3.0,
    subsample=0.8,
    colsample_bylevel=0.8,
    min_data_in_leaf=100,
    random_seed=SEED,
    verbose=False,
    train_dir=str(OUTPUT_DIR / "catboost_info"),
)
cb_model.fit(X_train, y_train, eval_set=(X_valid, y_valid), verbose=False)

cb_metrics = {
    "valid": evaluate_model(y_valid, cb_model.predict(X_valid)),
    "test": evaluate_model(y_test, cb_model.predict(X_test)),
}
predictions["CatBoost"] = cb_model.predict(X_test)
results.append(
    {"model": "CatBoost", **{f"{s}_{k}": v for s, m in cb_metrics.items() for k, v in m.items()}}
)

print(
    f"CatBoost, valid IC: {cb_metrics['valid']['ic']:.4f}, test IC: {cb_metrics['test']['ic']:.4f}"
)

# %% [markdown]
# <a id="4-results-comparison"></a>
#
# ## 4. 结果比较

# %%
results_df = pl.DataFrame(results).sort("test_ic", descending=True)
results_df.select("model", "valid_ic", "test_ic", "valid_r2", "test_r2")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = results_df["model"].to_list()
x = np.arange(len(models))

# 验证集用于模型选择，因此使用中性色绘制；未触碰的测试切分则突出显示。
valid_color, test_color = COLORS["neutral"], COLORS["blue"]

# IC 比较
axes[0].bar(x - 0.15, results_df["valid_ic"].to_list(), 0.3, label="Validation", color=valid_color)
axes[0].bar(x + 0.15, results_df["test_ic"].to_list(), 0.3, label="Test", color=test_color)
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=15)
axes[0].set_ylabel("Spearman rank IC")
axes[0].set_title("Information coefficient")
axes[0].legend()

# R² 比较
axes[1].bar(x - 0.15, results_df["valid_r2"].to_list(), 0.3, label="Validation", color=valid_color)
axes[1].bar(x + 0.15, results_df["test_r2"].to_list(), 0.3, label="Test", color=test_color)
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, rotation=15)
axes[1].set_ylabel("Out-of-sample $R^2$")
axes[1].set_title("Out-of-sample $R^2$")
axes[1].legend()

fig.suptitle("Rank IC and out-of-sample $R^2$ by model, validation and test")
show_with_alt(
    fig,
    "Two panels of grouped bars, one bar pair per model. Left: Spearman rank IC on the "
    "validation split beside the test split. Right: out-of-sample $R^2$ for the same "
    "splits. The models are ordered by test IC.",
)

# %% tags=["results"]
_rf_ic = results_df.filter(pl.col("model") == "Random Forest")["test_ic"].item()
_gbm = results_df.filter(pl.col("model") != "Random Forest")
_drop = (results_df["valid_ic"] - results_df["test_ic"]).max()
display(
    Markdown(
        "- Test IC, high to low: "
        + ", ".join(
            f"{row['model']} {row['test_ic']:.4f}"
            for row in results_df.sort("test_ic", descending=True).iter_rows(named=True)
        )
        + "\n- Test $R^2$, high to low: "
        + ", ".join(
            f"{row['model']} {row['test_r2']:.4f}"
            for row in results_df.sort("test_r2", descending=True).iter_rows(named=True)
        )
        + f"\n- Widest test-IC gap between a boosted model and the Random Forest: "
        f"{_gbm['test_ic'].max() - _rf_ic:+.4f}. Spread across the three boosted "
        f"models: {_gbm['test_ic'].max() - _gbm['test_ic'].min():.4f}. Largest "
        f"validation-to-test drop within one model: {_drop:.4f}."
    )
)

# %% [markdown]
# **解读要点。** 这些柱形来自单次数据切分，且没有附带区间，因此排序反映的是本次运行的结果，而非对这类数据上各方法优劣的测量。结果单元打印了两个可供比较的数值：模型在测试集上的差距，以及同一模型从验证集到测试集的变化幅度。如果第二个数值更大，那么模型之间的排名差异，小于同一模型跨切分的表现波动；此时对排名的解读其实是在解读这种波动。
#
# 两个面板也不必对模型给出相同排序。Rank IC 衡量模型排列横截面的能力，$R^2$ 衡量预测值与实际收益的接近程度；一个模型可能在某项指标上表现较好，在另一项上较差。结论仅在其中一个面板成立时，该结论只适用于该面板对应的指标。

# %% [markdown]
# <a id="5-feature-importance"></a>
#
# ## 5. 特征重要性
#
# 各程序库以各自原生尺度报告重要性：sklearn RF 和 XGBoost 返回归一化增益（总和为 1），CatBoost 返回预测值变化量（总和为 100），LightGBM 默认返回原始划分计数（总和为划分总数）。若直接对这些原始向量取平均，LightGBM 的计数会占主导。因此，我们先将各程序库的重要性缩放为其**自身总重要性的占比**，再进行比较。原生重要性排序速度快，但偏向基数较高的特征（§12.2）；稳健归因见 §12.5 的 SHAP 分析。

# %%
_libs = ["rf", "xgb", "lgb", "cb"]
importances = (
    pl.DataFrame(
        {
            "feature": feature_cols,
            "rf": rf_model.feature_importances_,
            "xgb": xgb_model.feature_importances_,
            "lgb": lgb_model.feature_importances_,
            "cb": cb_model.feature_importances_,
        }
    )
    .with_columns(
        # 将每个程序库的重要性缩放为自身总和的占比，使数值尺度可比。
        [(pl.col(c) / pl.col(c).sum()).alias(c) for c in _libs]
    )
    .with_columns(avg=(pl.col("rf") + pl.col("xgb") + pl.col("lgb") + pl.col("cb")) / 4)
)

top10 = importances.sort("avg", descending=True).head(10)

# %%
fig, ax = plt.subplots(figsize=(10, 5))

features = top10["feature"].to_list()[::-1]
y_pos = np.arange(len(features))
width = 0.2

lib_colors = COLOR_CYCLER[:4]  # 蓝色、琥珀色、铜色和绿色 - 四种不同的类别颜色
for i, (lib, label) in enumerate([("rf", "RF"), ("xgb", "XGB"), ("lgb", "LGB"), ("cb", "Cat")]):
    vals = top10[lib].to_list()[::-1]
    ax.barh(y_pos + i * width, vals, width, label=label, color=lib_colors[i])

ax.set_yticks(y_pos + 1.5 * width)
ax.set_yticklabels(features)
ax.set_xlabel("Share of total importance (each library rescaled to sum to 1)")
ax.set_ylabel("Firm characteristic")
ax.set_title("Top firm characteristics by importance share, four libraries")
ax.legend(loc="lower right")
show_with_alt(
    fig,
    "Grouped horizontal bars, one group per firm characteristic and one bar per "
    "library, showing each library's share of its own total importance. The "
    "characteristics are ordered by the average share across the four libraries.",
)

# %% tags=["results"]
_shares = {
    label: importances.select(pl.col(lib).sort(descending=True))[lib]
    for lib, label in [("rf", "RF"), ("xgb", "XGB"), ("lgb", "LGB"), ("cb", "Cat")]
}
_largest = {label: float(share[0]) for label, share in _shares.items()}
_top_five = {label: float(share.head(5).sum()) for label, share in _shares.items()}
display(
    Markdown(
        "- Share of a library's own importance carried by its single largest "
        "characteristic: "
        + ", ".join(f"{label} {value:.0%}" for label, value in _largest.items())
        + "\n- Share carried by its top five: "
        + ", ".join(f"{label} {value:.0%}" for label, value in _top_five.items())
    )
)

# %% [markdown]
# **解读要点。** 该图涉及两个问题，但在此处只能回答其中一个。各程序库的重要性分布是否集中，以及集中于哪些特征，都可以从图中观察；但若不同程序库的结果有分歧，是否源于数据或指标定义，则无法判断。每个程序库都以自己的原生尺度（纯度下降、增益、划分频率、预测值变化）衡量重要性；上方的缩放使占比在数值上可比，却没有统一指标定义。因此，某个特征在一种排序中居首、在另一种中居中，尚不能说明其预测作用。
#
# §12.2 解释了原生重要性排序为何不稳定：增益指标偏向候选划分较多的特征，划分计数偏向连续特征；此外，更换随机种子可能会重排彼此相关、能够相互替代的特征。这正是 §12.5 采用 SHAP 归因的原因，因为 SHAP 对所有模型都使用相同定义。

# %% [markdown]
# <a id="6-save-outputs"></a>
#
# ## 6. 保存结果

# %%
test_dates = test_df["timestamp"].to_list()

# 每个模型生成一个数据框，然后合并。
pred_frames = []
for model_name, preds in predictions.items():
    pred_frames.append(
        pl.DataFrame(
            {
                "timestamp": test_dates,
                "y_true": y_test.astype(np.float64),
                "y_pred": np.asarray(preds, dtype=np.float64),
                "model": model_name,
            }
        )
    )

predictions_df = pl.concat(pred_frames)
predictions_df.write_parquet(OUTPUT_DIR / "gbm_predictions.parquet")

results_df.write_csv(OUTPUT_DIR / "gbm_results.csv")
importances.write_parquet(OUTPUT_DIR / "gbm_feature_importances.parquet")

print(
    f"Saved {len(predictions_df):,} predictions, results summary, and feature importances to {display_path(OUTPUT_DIR)}"
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **提升模型与 bagging 基线之间的差距，小于验证集到测试集的表现下降。** 上方结果单元打印了这两个数值。在单次切分、没有置信区间的情况下，这么小的差距只是本次运行的观察结果；它属于 §12.1 理论预期的证据类型，而非对理论本身的检验。
#
# 2. **Rank IC 和 $R^2$ 对同一组模型的排序可能不同。** 前者衡量预测在横截面上的排序，后者衡量预测值与实际收益之间的距离。哪一项更重要取决于预测将用于何种策略，必须在查看比较结果之前作出判断。
#
# 3. **提前停止根据数据选择模型复杂度，而非依靠猜测。** XGBoost 在其最大迭代上限之前很早就停止了；打印的迭代轮数给出了具体位置。对于信号如此微弱的目标，这就是自动正则化与人工选择超参数之间的区别。
#
# 4. **即使经过缩放，不同程序库的原生重要性排序也无法直接比较。** 上方占比可以放在同一坐标轴上，是因为各自都除以其总值，而非因为四个程序库衡量的是同一概念。§12.5 的 SHAP 归因对所有模型使用统一定义，可用于回答这一问题。
#
# **下一步**：第 14 章将在相同基准上拟合潜在因子模型（IPCA、RP-PCA、CAE、SDF-GAN），使跨章节的方法比较基于同一数据基准。
