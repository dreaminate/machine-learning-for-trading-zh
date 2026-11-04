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
# <a id="xai-limitations-explanation-instability"></a>
#
# # XAI 的局限：解释不稳定性
#
# **第 12 章，第 12.5 节**：使用 SHAP 解释模型
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 展示模型解释中的关键局限。若要将 SHAP 用于下游决策（特征剪枝、风险配置、报告），从业者必须先了解这些限制。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 识别解释不稳定性：相似预测可能对应不同的 SHAP 分布
# - 演示不同模型家族间的 Rashomon 效应（GBM 与 Random Forest）
# - 理解 SHAP 归因何时反映的是模型特定的拟合结果，而非数据真相
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.5 节**：Rashomon 效应、解释多样性
# - **相关内容**：`08_shap_analysis`（SHAP 基础）、`11_conformal_gbm`（不确定性量化）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %%
"""XAI 的局限：不同随机种子和模型家族下的解释不稳定性。"""

import warnings

# lightgbm 必须先于任何会导入 scikit-learn 的库加载，包括 ml4t.diagnostic：
# 进程会使用最先加载的 OpenMP runtime；在 macOS ARM64 上，加载顺序错误会导致程序崩溃。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

# LightGBM 在带 eval_set 的数组上拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。仅屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

import shap
from sklearn.ensemble import RandomForestRegressor

from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLOR_CYCLER, show_with_alt

# %% tags=["parameters"]
# 将解释放在变量声明之前：如果参数行的行尾注释包含 `=`，papermill 会丢弃该参数行。
MAX_SYMBOLS = 0  # 使用完整资产范围
SEED = 42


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

# 保留测试日期和标的，用于计算横截面 IC
test_entity_col = mds.entity_cols[0]
dates_test = df.loc[test_mask, date_col].values[test_valid]
symbols_test = df.loc[test_mask, test_entity_col].values[test_valid]


def cross_sectional_ic_mean(y_true, y_pred, dates, symbols):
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
    ic_clean = ic_per_date.drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


print(f"ETFs: {len(X_train):,} train / {len(X_test):,} test ({len(FEATURE_COLS)} features)")

# %% [markdown]
# <a id="3-demonstration-1-similar-predictions-different-explanations"></a>
#
# ## 3. 演示 1：预测相似，解释不同
#
# 两个预测结果几乎相同的样本，可能具有完全不同的 SHAP 分布：模型可能通过不同的推理路径得到了相同答案。

# %%
model = lgb.LGBMRegressor(n_estimators=100, max_depth=4, random_state=SEED, verbose=-1)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
predictions = model.predict(X_test)

# %%
# 查找预测相似、但 SHAP 解释不同的样本对
n_samples = min(500, len(predictions))
prediction_diffs = np.abs(predictions[:n_samples, None] - predictions[None, :n_samples])
shap_diffs = np.sqrt(
    ((shap_values[:n_samples, None, :] - shap_values[None, :n_samples, :]) ** 2).sum(axis=2)
)

# 使用宽松阈值：预测差异位于最低 25%，SHAP 差异位于最高 75%
pred_threshold = np.percentile(prediction_diffs[prediction_diffs > 0], 25)
shap_threshold = np.percentile(shap_diffs[shap_diffs > 0], 75)

mask = (prediction_diffs < pred_threshold) & (shap_diffs > shap_threshold) & (prediction_diffs > 0)
pairs = np.argwhere(mask)

# %%
print(f"Searched {n_samples} samples: {len(pairs)} instability pairs found")
print(f"  Prediction threshold: {pred_threshold:.6f}")
print(f"  SHAP distance threshold: {shap_threshold:.4f}")

if len(pairs) > 0:
    i, j = pairs[0]
    instability_df = pl.DataFrame(
        {
            "feature": FEATURE_COLS,
            f"SHAP (sample {i})": shap_values[i].round(4),
            f"SHAP (sample {j})": shap_values[j].round(4),
            "abs_diff": np.abs(shap_values[i] - shap_values[j]).round(4),
        }
    ).sort("abs_diff", descending=True)

    print(f"\nExample: samples {i} and {j}")
    print(f"  Prediction diff: {abs(predictions[i] - predictions[j]):.6f}")
    print(f"  SHAP Euclidean distance: {shap_diffs[i, j]:.4f}")
else:
    instability_df = pl.DataFrame(
        schema={
            "feature": str,
            "SHAP (sample a)": float,
            "SHAP (sample b)": float,
            "abs_diff": float,
        }
    )
    print("\nNo pairs met both thresholds; predictions and SHAP are tightly coupled")
    print("in this dataset. This is informative: it means the model's explanation")
    print("space is relatively stable for the ETF feature set.")
instability_df.head(10)

# %% [markdown]
# **解读**：SHAP 解释并非唯一。同一个预测可以通过不同的特征贡献路径得出。在不稳定样本对中，即使预测值相差不到百分之几，SHAP 贡献排名前三的特征也可能完全不同。面向生产部署时，应报告特征重要性的置信区间，而非点估计。

# %% [markdown]
# <a id="4-demonstration-2-rashomon-effect-across-model-families"></a>
#
# ## 4. 演示 2：不同模型家族之间的 Rashomon 效应
#
# 预测表现相似的模型，可能将预测归因于不同特征。我们比较三个不同随机种子的 LightGBM 模型和一个 Random Forest，以展示不同架构间的分歧。

# %%
# 训练具有随机性，因此不同随机种子会得到不同模型。
_lgb_kw = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    verbose=-1,
)
model_configs = [
    ("LightGBM (seed=42)", lgb.LGBMRegressor(**_lgb_kw, random_state=42)),
    ("LightGBM (seed=123)", lgb.LGBMRegressor(**_lgb_kw, random_state=123)),
    ("LightGBM (seed=456)", lgb.LGBMRegressor(**_lgb_kw, random_state=456)),
    (
        "RandomForest",
        RandomForestRegressor(n_estimators=200, max_depth=6, random_state=SEED, n_jobs=-1),
    ),
]

# %%
model_results = []
importance_arrays = []

for name, m in model_configs:
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)

    exp = shap.TreeExplainer(m)
    sv = exp.shap_values(X_test)
    mean_abs = np.abs(sv).mean(axis=0)

    model_results.append({"model": name, "ic": round(ic, 4)})
    importance_arrays.append(mean_abs)

# %%
rashomon_df = pl.DataFrame(model_results)
rashomon_df

# %% [markdown]
# 解读表格时应关注数值分布，而非单个数值。三个 LightGBM 模型仅随机种子不同；它们之间的范围大于它们与 Random Forest 的差距，而后者的结果也落在这一范围内。因此，在本例中，仅改变随机种子造成的验证 IC 变化，大于改变模型家族造成的变化。Rashomon 效应可从两个方向表述：预测表现相似，特征归因不同。

# %%
# 显示各模型的重要性排名前 5 的特征
for i, (name, _) in enumerate(model_configs):
    order = np.argsort(importance_arrays[i])[::-1][:5]
    top5 = [(FEATURE_COLS[idx], round(importance_arrays[i][idx], 4)) for idx in order]
    print(f"{name}: {', '.join(f'{f} ({v})' for f, v in top5)}")

# %%
# 使用分组柱状图比较 SHAP 重要性分布
fig, ax = plt.subplots(figsize=(12, 5))
n_feat = min(10, len(FEATURE_COLS))
top_feats_idx = np.argsort(importance_arrays[0])[::-1][:n_feat]
feat_names = [FEATURE_COLS[idx] for idx in top_feats_idx]

x = np.arange(n_feat)
width = 0.2
colors = COLOR_CYCLER[:4]  # 四种可区分的类别色（蓝色、琥珀色、铜色、绿色）

for i, (name, _) in enumerate(model_configs):
    vals = [importance_arrays[i][idx] for idx in top_feats_idx]
    ax.bar(x + i * width, vals, width, label=name, color=colors[i])

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(feat_names, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Mean |SHAP|")
ax.set_title("Mean absolute SHAP by feature, across seeds and model families")
ax.legend(fontsize=8)
show_with_alt(
    fig,
    "Grouped bars of mean absolute SHAP value, one group per feature and one bar per "
    "model, comparing three LightGBM seeds against a Random Forest.",
)

# %% [markdown]
# **解读**：在全部四个模型（GBM 和 Random Forest）中都排名靠前的特征，更可能反映了真实的数据结构。仅被一个模型家族强调的特征，可能反映了架构特定的拟合模式。当 SHAP 归因用于下游决策时，应在不同模型设定间进行验证。

# %% [markdown]
# <a id="5-stakeholder-guidance"></a>
#
# ## 5. 面向不同利益相关方的建议
#
# | 对象 | 建议采用的解释 | 主要注意事项 |
# |----------|------------------------|------------|
# | 风险经理 | SHAP 汇总图 | 相关 $\neq$ 因果 |
# | 交易员 | 特征重要性排名 | 可能随重新训练而变化 |
# | 监管者 | 模型文档 | 应包含置信区间 |
# | 量化研究员 | 完整 SHAP 及交互分析 | 检查不同随机种子下的稳定性 |

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 要点总结
#
# 1. **解释不稳定性**：预测相似的样本可能有不同的 SHAP 主要贡献特征；同一输出可以通过不同的特征贡献路径得出。
#
# 2. **Rashomon 效应**：架构或随机种子不同的模型可能将预测归因于不同特征；因此 SHAP 解释反映的是模型特定的拟合模式，而非数据的真实规律。
#
# 3. **最佳实践**：报告特征重要性的置信区间，检查不同随机种子和模型架构间的稳定性，且切勿声称 SHAP 可以证明因果关系。
#
# **下一步**：SHAP 基础和漂移检测见 `08_shap_analysis`；理论框架见本章正文第 12.5 节。
