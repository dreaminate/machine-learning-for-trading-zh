# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="shap-interpretability-for-linear-models"></a>
#
# # 用 SHAP 解释线性模型
#
# **Docker 镜像**：`ml4t`
#
# **目的**：使用 SHAP（SHapley Additive exPlanations）解释在 ETF 面板上训练的 Ridge 回归模型。对于线性模型，SHAP 值可精确分解为 $\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$，使归因结果透明且可验证。
#
# 本 notebook 演示四个层次的解释：
#
# 1. **全局特征重要性**——哪些特征对所有预测的总体影响最大。
# 2. **单次预测解释**——各特征如何组合成一项预测。
# 3. **决策相关分析**——高幅度预测中，*正确*与*错误*样本的 SHAP 特征分布。
# 4. **稳定性**——跨折重要性轨迹，以及折内针对排名靠前特征平均 $|\phi_j|$ 计算的 bootstrap 置信区间。
#
# **学习目标**
#
# - 计算并验证 Ridge 的线性 SHAP 精确值
# - 通过 SHAP 瀑布分解解释一次预测
# - 比较高置信度预测中，正确与错误结果背后的特征驱动因素
# - 绘制 SHAP 稳定性图，并为单折数据计算 bootstrap 置信区间
#
# **书中对应内容**：第 11.4 节：使用 SHAP 解释模型。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（Ridge/LASSO 背景）
#
# **后续内容**：第 12 章通过 `TreeExplainer` 将解释扩展到树模型；第 13 章则将 KernelSHAP 应用于深度学习。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 配置

# %% tags=[]
"""使用 SHAP 解释线性模型：将 Ridge 预测分解为逐特征归因。"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
MAX_CV_FOLDS = 0
RETRAIN = False
ARTIFACT_TAG = ""

# %% tags=[]
RANDOM_SEED = SEED
LABEL_HORIZON_SESSIONS = (
    21  # 标签的前瞻窗口长度，以及 t 统计量必须吸收的重叠期
)
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 加载特征和标签
#
# 我们使用 `02_regularization_paths` 中相同的 ETF 特征（第 8 章）和 21 日前瞻收益（第 7 章），涵盖动量、波动率、成交量和跨资产类别。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), (
    f"Features not found: {FEATURES_PATH}\nRun the Ch8 ETF features notebook first."
)
assert LABELS_PATH.exists(), (
    f"Labels not found: {LABELS_PATH}\nRun the Ch7 ETF labels notebook first."
)

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# %% tags=[]
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner")

META_COLS = {"timestamp", ASSET_COL, TARGET_COL}
FEATURE_COLS = sorted(c for c in df.columns if c not in META_COLS)

# 删除完全为空的特征（缩减测试资产范围时可能会出现）
all_null = [c for c in FEATURE_COLS if df[c].null_count() == df.height]
if all_null:
    print(f"Dropping {len(all_null)} all-null features: {all_null}")
    df = df.drop(all_null)
    FEATURE_COLS = [c for c in FEATURE_COLS if c not in all_null]

# 将 inf/NaN 替换为空值，再删除所有空值
df = df.with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in FEATURE_COLS
    ]
)
df = df.drop_nulls(subset=FEATURE_COLS + [TARGET_COL]).sort(["timestamp", ASSET_COL])

if MAX_SYMBOLS > 0:
    assets = df[ASSET_COL].unique().sort().head(MAX_SYMBOLS).to_list()
    df = df.filter(pl.col(ASSET_COL).is_in(assets))

print(f"Shape: {df.height:,} rows x {len(FEATURE_COLS)} features")
print(f"Assets: {df[ASSET_COL].n_unique()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown] tags=[]
# <a id="walk-forward-cv-select-last-fold"></a>
#
# ## Walk-Forward CV：选择最后一折
#
# SHAP 分析需要一个训练好的模型及其对应的测试集。我们使用 walk-forward 协议中的**最后一折**（即最近的测试期）；对应模型使用了最多的训练数据，并且该折提供最贴近现实的样本外评估。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()
assets_np = df[ASSET_COL].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    cv_splits.append((train_idx, test_idx))

if MAX_CV_FOLDS > 0 and len(cv_splits) > MAX_CV_FOLDS:
    cv_splits = cv_splits[:MAX_CV_FOLDS]
    splits = splits[:MAX_CV_FOLDS]

# 使用最后一折
train_idx, test_idx = cv_splits[-1]
last_split = splits[-1]

print(f"Last fold (fold {len(cv_splits)}):")
print(
    f"  Train: {last_split['train_start']} to {last_split['train_end']} ({len(train_idx):,} samples)"
)
print(f"  Test:  {last_split['val_start']} to {last_split['val_end']} ({len(test_idx):,} samples)")

# %% [markdown] tags=[]
# <a id="train-ridge-model-and-compute-shap-values"></a>
#
# ## 训练 Ridge 模型并计算 SHAP 值
#
# 我们在训练折上拟合 Ridge，并在测试集上计算 SHAP 值。下方单元将惩罚强度有意设得较低：本 notebook 关注的是归因机制，较轻的惩罚能将权重分散到更多特征，使分解结果更容易解读。这不是 `02_regularization_paths` 根据该面板预测表现选出的最佳惩罚强度；下文归因的是本 notebook 中实际拟合的模型，而非将用于交易的模型。
# 对线性模型，`shap.LinearExplainer` 可给出**精确** SHAP 值，无需近似或抽样。
#
# **SHAP API 模式**（v0.50+）：创建 masker 描述背景分布，将其传给解释器，再对测试数据调用解释器，即可得到一个 `Explanation` 对象，其中在同一结构中包含 `.values`、`.base_values` 和 `.data`。

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "05_shap_analysis"
is_reduced_run = MAX_SYMBOLS > 0 or MAX_CV_FOLDS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

RESULTS_PATH = MODELS_DIR / f"shap_results{ARTIFACT_TAG}.joblib"
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

# %% tags=[]
if NEED_TRAINING:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(features_array[train_idx])
    X_test = scaler.transform(features_array[test_idx])
    y_train = target_array[train_idx]
    y_test = target_array[test_idx]

    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Ridge trained on {len(y_train):,} samples, predicting {len(y_test):,}.")

# %% [markdown] tags=[]
# <a id="shap-computation-last-fold"></a>
#
# ### 计算 SHAP（最后一折）

# %% tags=[]
if NEED_TRAINING:
    # 使用完整训练集作为背景，而非默认的 100 行：当背景期望值正确时，线性 SHAP 结果是精确的；若使用子样本，下面的闭式检验在小数点后第二位就会不一致，而本节的核心正是展示两者一致。
    masker = shap.maskers.Independent(X_train, max_samples=len(X_train))
    explainer = shap.LinearExplainer(model, masker)
    explanation = explainer(X_test)
    shap_values = explanation.values
    expected_value = float(explanation.base_values[0])
    print(f"SHAP values computed: {shap_values.shape}")

# %% [markdown] tags=[]
# <a id="shap-stability-all-folds"></a>
#
# ### SHAP 稳定性：所有数据折
#
# 在每一折上训练 Ridge，并计算各特征的平均 |SHAP|。据此可观察模型在不同时间段中是否学到了稳定一致的特征重要性。

# %% tags=[]
if NEED_TRAINING:
    fold_importance = {}
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        sc_f = StandardScaler()
        X_tr_f = sc_f.fit_transform(features_array[tr_idx])
        X_te_f = sc_f.transform(features_array[te_idx])
        m_f = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        m_f.fit(X_tr_f, target_array[tr_idx])
        # 与主解释器使用同一完整背景。如果采用默认的 100 行，那么在同一切分、模型和缩放条件下，此图的第 8 折点位将与重要性表中的该特征 mean_abs_shap 不一致。
        exp_f = shap.LinearExplainer(m_f, shap.maskers.Independent(X_tr_f, max_samples=len(X_tr_f)))
        fold_importance[fold_i + 1] = np.mean(np.abs(exp_f(X_te_f).values), axis=0)
    print(f"Computed SHAP stability across {len(fold_importance)} folds.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
            "shap_values": shap_values,
            "expected_value": expected_value,
            # 记录这些归因所用的背景。下方的过期检测只比较折数和行数，因此使用背景子样本生成的缓存仍可能通过检测，但归因值会与闭式结果相差 0.01。
            "background": "full",
            "fold_importance": fold_importance,
        },
        RESULTS_PATH,
    )
    print("Cached results saved.")

# %% [markdown] tags=[]
# <a id="load-cached-results"></a>
#
# ### 加载缓存结果
#
# 若已存在预先计算的产物，就还原所有数组并重建 SHAP `Explanation` 对象（joblib 缓存的是原始数组，而非 SHAP 对象）。

# %% tags=[]
if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    model = _cached["model"]
    scaler = _cached["scaler"]
    X_train = _cached["X_train"]
    X_test = _cached["X_test"]
    y_train = _cached["y_train"]
    y_test = _cached["y_test"]
    y_pred = _cached["y_pred"]
    shap_values = _cached["shap_values"]
    expected_value = _cached["expected_value"]
    fold_importance = _cached.get("fold_importance")
    # 在字典离开作用域前读取：下方过期检查单元无法访问 _cached。
    _cached_background = _cached.get("background")
    del _cached

    # 重建 Explanation 对象——joblib 缓存的是数组，而非 SHAP 对象。
    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(shap_values), expected_value),
        data=X_test,
        feature_names=FEATURE_COLS,
    )

# %% [markdown] tags=[]
# <a id="recompute-stale-artifacts"></a>
#
# ### 重新计算过期产物
#
# 如果缓存生成时使用的数据折较少（例如 TEST 运行），或采用了不同版本的数据，则缓存会过期。重新生成特征/标签表后，测试折的行数可能变化，导致缓存中的 `y_pred` 不再与当前 `test_idx` 对齐。任一情况都会触发在完整切分集上重新拟合，并重新计算各折的 SHAP 重要性。

# %% tags=[]
_cache_fold_stale = fold_importance is not None and len(fold_importance) < len(cv_splits)
_cache_data_stale = len(y_pred) != len(test_idx) or X_test.shape[0] != len(test_idx)
_cache_background_stale = not NEED_TRAINING and _cached_background != "full"
if not NEED_TRAINING and (_cache_fold_stale or _cache_data_stale or _cache_background_stale):
    print(
        "Cached SHAP artifacts are stale (fold count, data vintage or background "
        "changed); recomputing full artifacts."
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(features_array[train_idx])
    X_test = scaler.transform(features_array[test_idx])
    y_train = target_array[train_idx]
    y_test = target_array[test_idx]

    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 与上方 NEED_TRAINING 代码块使用相同背景：若使用程序库默认的 100 行，本分支的归因会与验证单元检查的闭式结果相差 0.01；此外，本分支还会写入 shap_arrays.npz。
    masker = shap.maskers.Independent(X_train, max_samples=len(X_train))
    explainer = shap.LinearExplainer(model, masker)
    explanation = explainer(X_test)
    shap_values = explanation.values
    expected_value = float(explanation.base_values[0])

    fold_importance = {}
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        sc_f = StandardScaler()
        X_tr_f = sc_f.fit_transform(features_array[tr_idx])
        X_te_f = sc_f.transform(features_array[te_idx])
        m_f = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        m_f.fit(X_tr_f, target_array[tr_idx])
        # 与主解释器使用同一完整背景。如果采用默认的 100 行，那么在同一切分、模型和缩放条件下，此图的第 8 折点位将与重要性表中的该特征 mean_abs_shap 不一致。
        exp_f = shap.LinearExplainer(m_f, shap.maskers.Independent(X_tr_f, max_samples=len(X_tr_f)))
        fold_importance[fold_i + 1] = np.mean(np.abs(exp_f(X_te_f).values), axis=0)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
            "shap_values": shap_values,
            "expected_value": expected_value,
            # 记录这些归因所用的背景。下方的过期检测只比较折数和行数，因此使用背景子样本生成的缓存仍可能通过检测，但归因值会与闭式结果相差 0.01。
            "background": "full",
            "fold_importance": fold_importance,
        },
        RESULTS_PATH,
    )
    print("Cached results updated.")

# %% [markdown] tags=[]
# <a id="persist-shap-arrays-for-downstream-figures"></a>
#
# ### 保存 SHAP 数组供后续绘图使用
#
# 将上方图表所用数组写入 `output/05_shap_analysis/shap_arrays.npz`：包括 SHAP 值、测试矩阵、预测值和结果、基准值、特征名称，以及逐折重要性矩阵。书中的图 11.3 由此文件生成，因此将其保存为普通 `.npz` 文件，读者无需安装 SHAP 工具链即可使用 `np.load` 打开。

# %% tags=[]
SHAP_ARRAYS_PATH = get_output_dir(11, "05_shap_analysis") / "shap_arrays.npz"
fold_ids_sorted = sorted(fold_importance) if fold_importance is not None else []
fold_importance_matrix = (
    np.array([fold_importance[k] for k in fold_ids_sorted], dtype=np.float32)
    if fold_ids_sorted
    else np.zeros((0, len(FEATURE_COLS)), dtype=np.float32)
)
np.savez(
    SHAP_ARRAYS_PATH,
    shap_values=shap_values.astype(np.float32),
    X_test=X_test.astype(np.float32),
    y_pred=y_pred.astype(np.float32),
    y_test=y_test.astype(np.float32),
    expected_value=np.float32(expected_value),
    feature_names=np.asarray(FEATURE_COLS, dtype=np.str_),
    fold_ids=np.array(fold_ids_sorted, dtype=np.int32),
    fold_importance=fold_importance_matrix,
)
print(f"Persisted SHAP arrays to {display_path(SHAP_ARRAYS_PATH)}")

# %% tags=[]
dates_test = dates_np[test_idx]
symbols_test = assets_np[test_idx]

pred_df = pl.DataFrame({"timestamp": dates_test, "symbol": symbols_test, "prediction": y_pred})
ret_df = pl.DataFrame({"timestamp": dates_test, "symbol": symbols_test, "forward_return": y_test})
ic_per_date = cross_sectional_ic_series(
    pred_df,
    ret_df,
    pred_col="prediction",
    ret_col="forward_return",
    date_col="timestamp",
    entity_col="symbol",
)
ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic").sort("timestamp")
ic = float(ic_clean["ic"].mean())
n_periods = ic_clean.height
ic_stats = compute_ic_hac_stats(ic_clean, ic_col="ic", label_horizon=LABEL_HORIZON_SESSIONS)

print(f"Test set: {len(y_test):,} samples ({n_periods} dates)")
print(f"IC (cross-sectional Spearman, mean across dates): {ic:.4f}")
print(f"IC t-stat, HAC:   {ic_stats['t_stat']:.2f}  (p = {ic_stats['p_value']:.3f})")
print(f"IC t-stat, naive: {ic_stats['naive_t_stat']:.2f}  (treats dates as independent)")
print(f"SHAP values shape: {shap_values.shape}")

# %% [markdown] tags=[]
# <a id="verify-shap-matches-coefficient-attribution"></a>
#
# ## 验证：SHAP 与系数归因一致
#
# 对线性模型而言，每个 SHAP 值都精确等于相应系数乘以特征与背景均值之间的偏差：
#
# $$\phi_j^{(i)} = \beta_j \cdot \bigl(x_j^{(i)} - \bar{x}_j\bigr)$$
#
# 线性模型的 SHAP 归因是透明的——每项归因都可手动核对，下方单元也确认两种计算结果在浮点精度范围内一致。本恒等式成立是因为这里将完整训练集作为背景，因此公式中的 $\bar{x}_j$ 正是程序库进行积分时所用的均值。若背景数据经过抽样，两者才会出现差距：`shap.maskers.Independent` 默认使用 100 行数据，在该默认设置下，两种计算结果会在小数点后第二位就产生差异。第 12 章将讨论 SHAP 用于树模型的情况，此时需要采用算法计算。

# %% tags=[]
coef_attribution = model.coef_ * (X_test - X_train.mean(axis=0))

corr = np.corrcoef(shap_values.ravel(), coef_attribution.ravel())[0, 1]
max_diff = np.max(np.abs(shap_values - coef_attribution))
mean_abs_diff = np.mean(np.abs(shap_values - coef_attribution))

print(f"Correlation (SHAP vs coef*deviation): {corr:.6f}")
print(f"Mean |difference|: {mean_abs_diff:.2e}")
print(f"Max |difference|:  {max_diff:.2e}")
print("\nLinear SHAP is transparent: attributions match the closed-form solution.")

# %% [markdown] tags=[]
# <a id="global-feature-importance"></a>
#
# ## 全局特征重要性
#
# beeswarm 图按照所有测试样本中的平均 $|\phi_j|$ 对特征排序。每个点代表一次预测：横轴位置表示 SHAP 值（对预测收益的影响），颜色表示特征值（红色较高、蓝色较低）。由此既可看出哪些特征重要，也可看出它们如何影响预测。

# %% tags=[]
# 确保设置了特征名称（numpy 数组不携带列名）
explanation.feature_names = FEATURE_COLS

# %% tags=[]
shap.plots.beeswarm(explanation, max_display=20, show=False)
plt.title("A handful of features carry most of the attribution")
show_with_alt(
    plt.gcf(),
    "SHAP beeswarm: one row per feature ordered by mean absolute attribution, one "
    "dot per prediction, positioned by its SHAP value and coloured by feature value.",
)

# %% [markdown] tags=[]
# <a id="mean-shap-by-feature"></a>
#
# ### 各特征的平均 |SHAP|
#
# 柱状图提供了更简单的汇总：各特征的平均 SHAP 绝对值，即各特征对预测贡献的平均*幅度*。

# %% tags=[]
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
importance = pl.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_abs_shap}).sort(
    "mean_abs_shap", descending=True
)
importance.head(15)

# %% [markdown] tags=[]
# <a id="sign-consistency-check"></a>
#
# ### 符号一致性检查
#
# 这是构建经济解释的第一步：模型学习到的系数符号是否符合预期？如果模型给动量特征赋予负系数，或给波动率赋予正系数，它可能拟合了噪声。

# %% tags=[]
# 根据因子理论确定主要特征的预期符号
EXPECTED_SIGNS = {
    "ret_21d": "+",  # 短期动量
    "ret_63d": "+",  # 中期动量
    "ret_126d": "+",  # 长期动量
    "vol_21d": "-",  # 短期波动率（风险）
    "vol_63d": "-",  # 中期波动率
    "obv_zscore_63d": "+",  # 成交量确认趋势
}

coefs = dict(zip(FEATURE_COLS, model.coef_, strict=False))
sign_check = pl.DataFrame(
    [
        {
            "feature": feat,
            "expected": sign,
            "actual": "+" if coefs.get(feat, 0) >= 0 else "-",
            "coefficient": coefs.get(feat, 0),
            "consistent": (sign == "+") == (coefs.get(feat, 0) >= 0),
        }
        for feat, sign in EXPECTED_SIGNS.items()
        if feat in coefs
    ]
)
sign_check

# %% [markdown] tags=[]
# 符号不符合预期不一定就是错误。Ridge 会在相关特征之间分摊贡献，因此如果某个相关特征吸收了其影响，该特征的系数符号就可能反转。不过，如果各折中持续出现符号反转，就应进一步调查。

# %% [markdown] tags=[]
# <a id="feature-dependence"></a>
#
# ### 特征依赖关系
#
# 对线性模型而言，SHAP 依赖图根据构造呈线性（$\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$）。这里展示该图是为了说明这一模式；第 12 章将其扩展到树模型，在那里依赖关系可以揭示阈值效应和非线性交互。
#
# 图中展示的是在该测试折内确实存在变化的最高重要性特征。如果某个特征在此窗口内接近常量，其归因值也会接近常量，因此依赖图将退化为单个点。

# %% tags=[]
dep_feature = None
for feat in importance["feature"].to_list():
    idx = FEATURE_COLS.index(feat)
    if np.std(X_test[:, idx]) > 1e-8 and np.std(shap_values[:, idx]) > 1e-12:
        dep_feature = feat
        break

if dep_feature is None:
    dep_feature = importance["feature"][0]

top_idx_dep = FEATURE_COLS.index(dep_feature)
color_feature = importance["feature"][1] if len(importance) > 1 else dep_feature
color_idx = FEATURE_COLS.index(color_feature)

shap.plots.scatter(
    explanation[:, top_idx_dep],
    color=explanation[:, color_idx],
    show=False,
)
ax = plt.gca()
ax.set_title("SHAP value against feature value, for one feature")
show_with_alt(
    plt.gcf(),
    "Scatter of one feature's SHAP value against its own value, coloured by a "
    "second feature, forming a straight line.",
)

# %% [markdown] tags=[]
# <a id="individual-forecast-explanation"></a>
#
# ## 解释单次预测
#
# SHAP 瀑布图将*单次*预测分解为各特征的贡献。从期望值（总体平均预测）出发，每个特征都根据其 SHAP 值将预测推高（红色）或压低（蓝色）。
#
# 我们展示两个例子：一个是模型作出较大正向预测且结果正确，另一个则是模型作出较大预测但结果错误。

# %% tags=[]
# 查找一项高置信度且预测正确的样本
signed_error = y_pred - y_test
correct_sign = np.sign(y_pred) == np.sign(y_test)

# 正向预测值较高且预测正确
candidates_right = np.where(correct_sign & (y_pred > np.percentile(y_pred, 95)))[0]
example_right = candidates_right[0]

# 正向预测值较高但预测错误
candidates_wrong = np.where(~correct_sign & (y_pred > np.percentile(y_pred, 95)))[0]
example_wrong = candidates_wrong[0] if len(candidates_wrong) > 0 else np.where(~correct_sign)[0][0]

# %% tags=[]
print("--- Correct high-conviction prediction ---")
print(f"  Predicted: {y_pred[example_right]:+.4f}  Actual: {y_test[example_right]:+.4f}")
print(f"  Date: {dates_np[test_idx[example_right]]}  Asset: {assets_np[test_idx[example_right]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[example_right], max_display=12, show=False)
plt.title("A confident call the model got right, feature by feature")
show_with_alt(
    plt.gcf(),
    "A waterfall for a single prediction: one horizontal bar per feature, ordered by the "
    "size of its contribution and labeled with that feature's standardized value, each "
    "pointing left or right according to whether it lowers or raises the prediction. The "
    "bars run from the model's base value at the bottom to the predicted return at the top, "
    "and the features below the largest few are pooled into one bar labelled with how many "
    "they are.",
)

# %% tags=[]
print("--- Incorrect high-conviction prediction ---")
print(f"  Predicted: {y_pred[example_wrong]:+.4f}  Actual: {y_test[example_wrong]:+.4f}")
print(f"  Date: {dates_np[test_idx[example_wrong]]}  Asset: {assets_np[test_idx[example_wrong]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[example_wrong], max_display=12, show=False)
plt.title("A confident call the model got wrong, decomposed the same way")
show_with_alt(
    plt.gcf(),
    "Waterfall of one prediction: bars for each feature's contribution, running "
    "from the base value to the predicted return.",
)

# %% [markdown] tags=[]
# 瀑布图显示，同一模型作出高置信度预测的依据各不相同。比较特征归因可初步了解正确和错误预测之间的区别；下文将进行系统分析，以严谨检验这一发现。

# %% [markdown] tags=[]
# <a id="decision-relevant-predictions-right-vs-wrong"></a>
#
# ## 与决策相关的预测：正确与错误
#
# 并非所有预测都同样重要。在投资组合中，预测收益幅度会直接映射为仓位规模（$w_i \propto \hat{y}_i$），因此 $|\hat{y}|$ 较大的预测**与决策相关**——它们对应最大的下注，对盈亏影响也最大。
#
# 我们按照下方单元设定的 $|\hat{y}|$ 排名前列区间，筛出置信度最高的预测，并将其分为：
#
# - **正确**：$\text{sign}(\hat{y}) = \text{sign}(y)$——模型有把握且预测正确
# - **错误**：$\text{sign}(\hat{y}) \neq \text{sign}(y)$——模型有把握但预测错误
#
# 比较这些预测的 SHAP 分布，可以揭示在最重要的时刻，哪些特征*会系统性地*误导模型。

# %% tags=[]
conviction = np.abs(y_pred)
threshold = np.percentile(conviction, 80)
high_mag_mask = conviction >= threshold

correct_mask = np.sign(y_pred) == np.sign(y_test)
right_mask = high_mag_mask & correct_mask
wrong_mask = high_mag_mask & ~correct_mask

n_high = high_mag_mask.sum()
n_right = right_mask.sum()
n_wrong = wrong_mask.sum()

print(f"High-magnitude predictions (top 20%): {n_high:,}")
print(f"  Right (correct sign): {n_right:,} ({n_right / n_high:.0%})")
print(f"  Wrong (incorrect sign): {n_wrong:,} ({n_wrong / n_high:.0%})")
print("\nMean |predicted return|:")
print(f"  Right: {np.mean(np.abs(y_pred[right_mask])):.4f}")
print(f"  Wrong: {np.mean(np.abs(y_pred[wrong_mask])):.4f}")
print("Mean actual return:")
print(f"  Right: {np.mean(y_test[right_mask]):+.4f}")
print(f"  Wrong: {np.mean(y_test[wrong_mask]):+.4f}")

# %% [markdown] tags=[]
# 阅读下方分析前，先看正确/错误样本的划分。如果模型在自己最大的半数以上下注中都预测错误，后续 SHAP 比较揭示的是误导模型的因素，而非模型最有信心时具备预测能力的证据。归因解释了模型做出了什么预测，却无法说明模型是否预测正确；有把握但错误的预测，与有把握且正确的预测一样，都可以被清楚分解。

# %% [markdown] tags=[]
# <a id="shap-profiles-right-vs-wrong"></a>
#
# ### 正确与错误预测的 SHAP 分布
#
# 我们分别计算两组样本中各特征的平均 |SHAP|。“错误”组中 SHAP 值显著偏高的特征值得改进：模型在预测时高度依赖这些特征，但它们却导致了误判。

# %% tags=[]
shap_right = shap_values[right_mask]
shap_wrong = shap_values[wrong_mask]

mean_shap_right = np.mean(np.abs(shap_right), axis=0)
mean_shap_wrong = np.mean(np.abs(shap_wrong), axis=0)

comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "shap_all": mean_abs_shap,  # 复用上方全局重要性结果
        "shap_right": mean_shap_right,
        "shap_wrong": mean_shap_wrong,
        "wrong_vs_right": mean_shap_wrong / np.maximum(mean_shap_right, 1e-10),
    }
).sort("wrong_vs_right", descending=True)

print(
    "Features ranked by wrong/right SHAP ratio (high ratio = feature drives more of the wrong predictions):"
)
comparison.head(15)

# %% [markdown] tags=[]
# 比值大于 1 表示该特征对错误预测的贡献大于对正确预测的贡献：模型预测错误时最依赖该特征。如果成交量或跨资产特征占据了列表前列，它们单独作为预测因子时可能不够可靠，可尝试在第 12 章中介绍的交互项或非线性建模。

# %% [markdown] tags=[]
# <a id="visualizing-the-difference"></a>
#
# ### 将差异可视化
#
# 柱状图并列比较高幅度预测中正确与错误样本的前列特征平均 |SHAP|。

# %% tags=[]
top_features = comparison.head(15)["feature"].to_list()
top_idx = [FEATURE_COLS.index(f) for f in top_features]

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(top_features))
width = 0.35

right_vals = [mean_shap_right[i] for i in top_idx]
wrong_vals = [mean_shap_wrong[i] for i in top_idx]

ax.barh(x + width / 2, right_vals, width, label="Right (correct)", alpha=0.8)
ax.barh(x - width / 2, wrong_vals, width, label="Wrong (incorrect)", alpha=0.8)

ax.set_yticks(x)
ax.set_yticklabels(top_features, fontsize=9)
ax.set_xlabel("Mean |SHAP value|")
ax.set_title("Mean absolute SHAP per feature, correct against incorrect calls")
ax.legend(loc="lower right")
ax.invert_yaxis()
show_with_alt(
    fig,
    "Paired horizontal bars of mean absolute SHAP per feature, one bar for the "
    "correct high-conviction predictions and one for the incorrect ones.",
)

# %% [markdown] tags=[]
# **解读**：“错误”柱显著高于“正确”柱的特征，是模型在高置信度预测下的弱点——模型在犯下最大错误时严重依赖这些特征。这些特征值得重新设计（例如加入交互项），或使用第 12 章中的非线性建模方法。

# %% [markdown] tags=[]
# <a id="signed-shap-direction-of-influence"></a>
#
# ### 有符号 SHAP：影响方向
#
# 平均 |SHAP| 显示的是*幅度*，但*符号*同样重要。某个特征若持续将预测推向错误方向，比它对预测对称地增加噪声更值得关注。
#
# 我们计算两组样本各自的平均有符号 SHAP，以观察方向性偏差。

# %% tags=[]
mean_signed_right = np.mean(shap_right, axis=0)
mean_signed_wrong = np.mean(shap_wrong, axis=0)

signed_comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "signed_shap_right": mean_signed_right,
        "signed_shap_wrong": mean_signed_wrong,
        "direction_diff": mean_signed_wrong - mean_signed_right,
    }
).sort("direction_diff", descending=True)

print("Signed SHAP: features with largest direction difference (wrong - right):")
print(
    "Positive = feature pushed wrong predictions UP more than right ones; negative = the reverse."
)
signed_comparison.head(10)

# %% tags=[]
signed_comparison.tail(10)

# %% [markdown] tags=[]
# **解读**：较大的正向差异意味着该特征更多地推高了错误预测，而非正确预测，显示它在最关键的时刻造成了系统性方向偏差。较大的负向差异则意味着相反模式。无论方向如何，这都表明在高置信度预测中，该特征的信号并不可靠。

# %% [markdown] tags=[]
# <a id="concentration-risk"></a>
#
# ### 集中度风险
#
# 如果单个特征主导了总 SHAP 归因，预测就会取决于单个输入，这是脆弱的交易依据。下方单元会标记某个特征占比超过所设集中度阈值的预测。

# %% tags=[]
total_abs = np.abs(shap_values).sum(axis=1)
max_abs = np.abs(shap_values).max(axis=1)
max_frac = max_abs / np.maximum(total_abs, 1e-10)
concentrated = max_frac > 0.60

print(
    f"Predictions with >60% concentration: {concentrated.sum():,} / {len(max_frac):,} ({concentrated.mean():.1%})"
)
print(f"Mean max-feature fraction: {max_frac.mean():.1%}")
print(f"95th percentile: {np.percentile(max_frac, 95):.1%}")

# %% [markdown] tags=[]
# 阅读标记数量时，应结合上方打印的平均份额和第 95 百分位份额。若没有任何结果被标记，说明该阈值可能不适用于此模型，而非风险不存在：如果最大单项特征份额从未接近阈值，无论模型表现如何，都不会触发标记。
#
# 这是当前数据和系数的特性，并非正则化惩罚所能保证。Ridge 会收缩每个系数，且系数均不为零，因此归因会分散开来；但这并不能限制某一特征在单行预测中的份额——单个较大的系数仍可能主导预测。
#
# 因此，如果标记数量为空，可将汇总对象从排名第一的特征扩展到前几个特征，或与另一个模型的分布比较，而非使用固定阈值。此外还应逐折检查：在受市场状态变化主导的一折中，同一诊断可能反转，并标记大量预测。因此这应成为常规工作流的一部分，而非一次性练习。

# %% [markdown] tags=[]
# <a id="example-waterfall-typical-right-vs-typical-wrong"></a>
#
# ### 瀑布图示例：典型正确预测与典型错误预测
#
# 为了具体展示这一比较，我们从每组中选取幅度居中的*中位数*高幅度预测，并显示其 SHAP 瀑布图。

# %% tags=[]
# 在每组内按预测收益绝对值取中位数
right_indices = np.where(right_mask)[0]
wrong_indices = np.where(wrong_mask)[0]

right_by_mag = right_indices[np.argsort(np.abs(y_pred[right_indices]))]
wrong_by_mag = wrong_indices[np.argsort(np.abs(y_pred[wrong_indices]))]

median_right = right_by_mag[len(right_by_mag) // 2]
median_wrong = wrong_by_mag[len(wrong_by_mag) // 2]

# %% tags=[]
print("--- Median high-magnitude RIGHT prediction ---")
print(f"  Predicted: {y_pred[median_right]:+.4f}  Actual: {y_test[median_right]:+.4f}")
print(f"  Asset: {assets_np[test_idx[median_right]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[median_right], max_display=12, show=False)
plt.title("SHAP contributions, median correct high-conviction prediction")
show_with_alt(
    plt.gcf(),
    "A waterfall running from the model's base value at the bottom axis to this "
    "prediction at the top. One horizontal bar per feature, ordered by the size of its "
    "contribution, each labeled with the feature's standardized value and pointing left for "
    "a contribution that lowers the prediction or right for one that raises it. The largest "
    "few bars are several times the length of the rest, and the remaining features are "
    "pooled into a single bar at the bottom.",
)

# %% tags=[]
print("--- Median high-magnitude WRONG prediction ---")
print(f"  Predicted: {y_pred[median_wrong]:+.4f}  Actual: {y_test[median_wrong]:+.4f}")
print(f"  Asset: {assets_np[test_idx[median_wrong]]}")

fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.waterfall(explanation[median_wrong], max_display=12, show=False)
plt.title("SHAP contributions, median incorrect high-conviction prediction")
show_with_alt(
    plt.gcf(),
    "The same waterfall for the median incorrect prediction: one bar per feature from the "
    "base value to the prediction, ordered by contribution size, pointing left or right by "
    "sign, with the remaining features pooled into one bar at the bottom. As in the correct "
    "case, a handful of features account for most of the distance travelled.",
)

# %% [markdown] tags=[]
# <a id="shap-stability-across-folds"></a>
#
# ## 各折间的 SHAP 稳定性
#
# 如果模型在每一折学到的特征排名都不同，那么它就不如重要性稳定的模型可信。我们在全部 8 个 walk-forward 折上训练 Ridge，并追踪排名靠前特征的平均 |SHAP|，将其作为一项关键验证诊断。

# %% tags=[]
if fold_importance is not None:
    top_stab = importance["feature"].head(10).to_list()
    top_stab_idx = [FEATURE_COLS.index(f) for f in top_stab]
    # 5 种可区分颜色 × 2 种线型 → 10 种独特组合，
    # 通过线型维度确保灰度打印时仍清晰可读。
    stab_palette = [
        COLORS["blue"],
        COLORS["amber"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["slate"],
    ]
    linestyles = ["-", "--"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (feat, fi) in enumerate(zip(top_stab, top_stab_idx, strict=True)):
        vals = [fold_importance[k][fi] for k in sorted(fold_importance)]
        ax.plot(
            range(1, len(vals) + 1),
            vals,
            marker="o",
            color=stab_palette[i % len(stab_palette)],
            linestyle=linestyles[i // len(stab_palette)],
            label=feat,
            markersize=4,
        )

    ax.set_xlabel("Fold")
    ax.set_ylabel("Mean |SHAP value| on test fold")
    ax.set_title("Mean absolute SHAP per feature, by fold")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    show_with_alt(
        fig,
        "One line per leading feature, tracking its mean absolute SHAP value across "
        "the walk-forward folds.",
    )
else:
    print("Fold importance not available (run with RETRAIN=True)")

# %% [markdown] tags=[]
# **解读**：在各折间保持重要性的特征代表稳定信号。如果某个特征只在一折中突然变得重要、下一折又消失，那么它可能拟合的是特定折的噪声，而非持续存在的 alpha 来源。
#
# > **程序库说明**：在生产环境中，`ml4t.diagnostic.evaluation.compute_shap_importance()`
# > 可自动汇总各折的 SHAP 结果。
#
# > **扩展**：在第 7 章提供市场状态标签的跨数据集评估 notebook 中，演示了状态条件下的 SHAP 分析：按波动率三分位划分测试数据，并在各分区内汇总 SHAP。这补充了本章正文所述的第四层经济解释。

# %% [markdown] tags=[]
# <a id="bootstrap-confidence-bands-within-fold"></a>
#
# ## Bootstrap 置信区间（折内）
#
# 跨折变化将*时间上的市场状态转换*（具有研究意义）与*有限样本估计噪声*（非研究重点）混在一起。对 SHAP 值进行*折内* bootstrap 可以单独识别第二种来源：我们对测试集行进行有放回重采样，重新计算排名靠前特征的平均 $|\phi_j|$，并报告百分位区间。若某特征跨折排名较高，但其区间仍很宽，则表示它在*当前*这一折中的平均 $|\phi_j|$ 本身也不确定。

# %% tags=[]
N_BOOT = 200
TOP_K_BOOT = 10
top_boot = importance["feature"].head(TOP_K_BOOT).to_list()
top_boot_idx = [FEATURE_COLS.index(f) for f in top_boot]
n_test = shap_values.shape[0]

# 重抽样单位应为日期，而非行：同一日期的整个横截面会共同变化，且相邻日期共享重叠的特征窗口。若将各行独立抽样，就会把同一日期重复计作多个独立观测，导致区间过窄。
boot_sessions = np.unique(dates_test)
session_rows = [np.flatnonzero(dates_test == d) for d in boot_sessions]
n_sessions = len(boot_sessions)

rng = np.random.default_rng(RANDOM_SEED)
boot_means = np.empty((N_BOOT, TOP_K_BOOT), dtype=float)
for b in range(N_BOOT):
    drawn = rng.integers(0, n_sessions, n_sessions)
    sample = np.concatenate([session_rows[i] for i in drawn])
    boot_means[b] = np.mean(np.abs(shap_values[sample][:, top_boot_idx]), axis=0)

boot_lo = np.percentile(boot_means, 2.5, axis=0)
boot_hi = np.percentile(boot_means, 97.5, axis=0)
boot_med = np.median(boot_means, axis=0)
point_estimate = np.mean(np.abs(shap_values[:, top_boot_idx]), axis=0)

bootstrap_ci = pl.DataFrame(
    {
        "feature": top_boot,
        "mean_abs_shap": point_estimate,
        "boot_p2.5": boot_lo,
        "boot_median": boot_med,
        "boot_p97.5": boot_hi,
        "ci_width": boot_hi - boot_lo,
    }
)
bootstrap_ci

# %% tags=[]
fig, ax = plt.subplots(figsize=(9, 5))
ypos = np.arange(TOP_K_BOOT)
ax.errorbar(
    point_estimate,
    ypos,
    xerr=[point_estimate - boot_lo, boot_hi - point_estimate],
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["amber"],
    elinewidth=2,
    capsize=4,
)
ax.set_yticks(ypos)
ax.set_yticklabels(top_boot)
ax.invert_yaxis()
ax.set_xlabel("Mean |SHAP value| (with 95% bootstrap CI)")
ax.set_title("Feature ranking across bootstrap resamples of one fold")
show_with_alt(
    fig,
    "Mean absolute SHAP per leading feature with a 95 percent bootstrap interval "
    "drawn as a horizontal error bar.",
)

# %% tags=[]
lead_col = 0
diff_draws = boot_means[:, lead_col][:, None] - boot_means[:, 1:]
diff_lo = np.percentile(diff_draws, 2.5, axis=0)
diff_hi = np.percentile(diff_draws, 97.5, axis=0)

ranking = pl.DataFrame(
    {
        "against": top_boot[1:],
        "mean_gap": point_estimate[lead_col] - point_estimate[1:],
        "gap_p2.5": diff_lo,
        "gap_p97.5": diff_hi,
        "outranks": diff_lo > 0,
    }
)
print(
    f"{top_boot[lead_col]} outranks {int(ranking['outranks'].sum())} of "
    f"{ranking.height} other leading features on this fold, at 95%."
)
ranking

# %% [markdown] tags=[]
# **解读**：各区间表示重新抽取交易时段时，该特征自身的平均 $|\phi_j|$ 会如何变化；但它不表示某个特征是否比另一个更重要。将一个特征的区间与另一个特征的点估计比较，是在对照两个不同量；而二者在重复抽样中会共同变化——某个交易时段提升其一时也会提升另一项——因此这种比较忽略了决定该问题的相关性。
#
# 下方单元通过在相同的重抽样交易时段上计算排名首位特征与其他各特征平均 $|\phi_j|$ 的*差值*，直接检验这一问题。仅当差值区间不包含零时，才据此主张存在排序关系。这是对上方跨折稳定性图的折内补充。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **线性模型的 SHAP 值是精确的。** 对 Ridge 回归而言，SHAP 值等于
#    $\beta_j \cdot (x_j - \bar{x}_j)$，无须近似或抽样。因此线性模型适合用来掌握这套方法；每当工具链、masker 或程序库版本变化时，都应运行上方的闭式结果比较作为检查。
#
# 2. **应将全局重要性解读为影响幅度，而非有效性的证据。** 平均 $|\phi_j|$
#    说明一个特征在多大程度上改变了预测，却不说明这种改变是否有帮助。某特征可能排名第一，却对样本外表现毫无贡献；因此后续还要检查符号，并比较正确与错误预测。
#
# 3. **比较模型预测正确与错误时的归因。** 单看归因无法区分两者：有把握但错误的预测，与有把握且正确的预测一样，都可以被清楚地分解。按结果拆分高置信度预测区间，并根据错误/正确比率对特征排序，才能将描述转化为诊断。
#
# 4. **区分两种不稳定性，并逐折检查。** 跨折变化的重要性与市场状态有关；折内不确定的重要性则与样本量有关。前者由跨折轨迹检验，后者由折内 bootstrap 区间检验；某个特征可能在一项检查中表现稳健，却未能通过另一项。
#
# **下一步**：`06_conformal_prediction` 将量化每次预测的*不确定程度*，自然补充“是什么驱动了这次预测”的解释。
# 第 12 章将通过 `TreeExplainer` 把 SHAP 扩展到梯度提升模型；在该类模型中，归因可以捕捉系数表无法呈现的非线性交互。
