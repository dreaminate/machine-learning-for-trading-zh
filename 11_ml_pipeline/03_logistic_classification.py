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
# <a id="logistic-regression-for-return-direction-prediction"></a>
#
# # 使用逻辑回归预测收益方向
#
# **Docker 镜像**：`ml4t`
#
# **目的**：使用与 `02_regularization_paths` 相同的 walk-forward 折，通过逻辑回归预测 ETF 面板的 21 日前瞻收益方向。
#
# **学习目标**
#
# - 将连续收益标签转换为二元分类目标
# - 在 walk-forward 折上拟合采用 L2 和 L1 正则化的逻辑回归
# - 使用分类指标进行评估：准确率、AUC-ROC、精确率、召回率
# - 评估概率校准及其对仓位规模的重要性
# - 比较 L1 逻辑回归系数所反映的特征重要性
#
# **书中对应内容**：第 11.3 节：使用逻辑回归预测方向。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `case_studies/etfs/config/setup.yaml` 中的 walk-forward CV 配置
#
# **后续内容**：`04_nested_cv_hpo`（使用嵌套 CV 进行 HPO）、`06_conformal_prediction`
# （不确定性量化），以及第 12 章（针对同一任务使用梯度提升）。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 配置

# %% tags=[]
"""使用逻辑回归预测收益方向：进行方向分类和概率校准。"""

import hashlib
import inspect
from importlib.metadata import version

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import sklearn
from IPython.display import Markdown, display
from matplotlib.patches import Patch
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.modeling import array_sha256, canonical_sha256, file_sha256
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
RETRAIN = False

# %% tags=[]
RANDOM_SEED = SEED
LABEL_HORIZON_SESSIONS = 21
OUTER_LABEL_BUFFER = "21D"
L2_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
L1_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
MODEL_MAX_ITER = 1000
CACHE_SCHEMA_VERSION = 2
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 加载特征和标签
#
# 我们重复使用 `02_regularization_paths` 中的预先计算特征（第 8 章）和 21 日前瞻收益标签（第 7 章）。唯一的变化是将连续收益转换为二元方向目标。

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

# %% [markdown] tags=[]
# <a id="create-binary-direction-target"></a>
#
# ### 创建二元方向目标
#
# 我们将连续的 21 日前瞻收益转换为二元标签：收益为正（上涨）时为 1，否则（下跌）为 0。这样就将 NB02 中的回归问题转换为分类问题。

# %% tags=[]
RETURN_COL = "fwd_ret_21d"
TARGET_COL = "direction"
ASSET_COL = "symbol"

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner").with_columns(
    (pl.col(RETURN_COL) > 0).cast(pl.Int32).alias(TARGET_COL),
)

META_COLS = {"timestamp", ASSET_COL, RETURN_COL, TARGET_COL}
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
# <a id="class-balance"></a>
#
# ### 类别平衡
#
# 若类别严重不平衡，就需要分层抽样或重新加权。考虑到这里使用的是长期牛市中多元化 ETF 的 21 日收益，我们预期正类会适度偏多。

# %% tags=[]
up_count = df.filter(pl.col(TARGET_COL) == 1).height
down_count = df.filter(pl.col(TARGET_COL) == 0).height
print(f"Up (1):   {up_count:>8,}  ({up_count / df.height:.1%})")
print(f"Down (0): {down_count:>8,}  ({down_count / df.height:.1%})")

# %% [markdown] tags=[]
# <a id="walk-forward-cross-validation-setup"></a>
#
# ## 设置 Walk-Forward 交叉验证
#
# 我们沿用 `02_regularization_paths` 使用的 `setup.yaml` 中的 walk-forward 切分：滚动训练/验证窗口之间带有清理间隔。

# %% tags=[]
splits = sorted(
    generate_cv_splits(
        df,
        case_study_id="etfs",
        label_buffer=OUTER_LABEL_BUFFER,
        date_col="timestamp",
    ),
    key=lambda split: split["val_start"],
)

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
return_array = df[RETURN_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    cv_splits.append((train_idx, test_idx))

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    print(
        f"{len(cv_splits)} walk-forward folds - train size "
        f"{min(train_sizes):,}-{max(train_sizes):,}, validation size "
        f"{min(test_sizes):,}-{max(test_sizes):,}"
    )
else:
    print("0 walk-forward folds - every candidate split failed the train/validation size gate")

# %% [markdown] tags=[]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# <a id="solver-selection"></a>
#
# ### 选择求解器
#
# sklearn 的 `LogisticRegression` 提供了多个求解器，适用于不同的惩罚结构：
#
# | 求解器 | L1 | L2 | ElasticNet | 多项分类 | 适用场景 |
# |------------|----|----|------------|-------------|----------------------------------------------|
# | `lbfgs` | 否 | 是 | 否 | 是 | 默认 L2；快速拟牛顿法 |
# | `liblinear` | 是 | 是 | 否 | 否 | 纯 L1 二元分类；坐标下降 |
# | `saga` | 是 | 是 | 是 | 是 | ElasticNet、大样本 $n$、`sample_weight` |
#
# L2 使用 `lbfgs`（速度快、数值稳定），纯 L1 二元分类使用 `liblinear`，只有在需要 ElasticNet 混合时才用 `saga`。


# %% tags=[]
def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """计算分类指标：准确率、精确率、召回率、F1、AUC-ROC 和 log-loss。"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # 若某折中的标签全都属于同一类别，就无法计算 ROC 曲线，也没有可参照的 log-loss。
        # 用 NaN 表示这一情况；若填入 0.5，则会错误暗示模型已经过评估，且不比随机猜测好。
        "auc_roc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "log_loss": log_loss(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


# %% [markdown] tags=[]
# <a id="logistic-estimator"></a>
#
# ### 逻辑回归估计器
#
# 不同惩罚项对应的求解器选择集中在一个构造函数中，使缓存签名和每一折共用同一套训练约定。


# %% tags=[]
def build_logistic_model(l1_ratio: float, C: float) -> LogisticRegression:
    """构造与惩罚项对应的逻辑回归估计器。"""
    if l1_ratio == 0.0:
        penalty, solver = "l2", "lbfgs"
        model_kwargs = {}
    elif l1_ratio == 1.0:
        penalty, solver = "l1", "liblinear"
        model_kwargs = {}
    else:
        penalty, solver = "elasticnet", "saga"
        model_kwargs = {"l1_ratio": l1_ratio}
    return LogisticRegression(
        penalty=penalty,
        C=C,
        solver=solver,
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
        **model_kwargs,
    )


# %% [markdown] tags=[]
# <a id="one-walk-forward-fold"></a>
#
# ### 单个 Walk-Forward 折
#
# 每一折的预处理和模型状态只从该折的训练行中学习。


# %% tags=[]
def fit_logistic_fold(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    l1_ratio: float,
    C: float,
) -> tuple[dict, np.ndarray, dict, dict]:
    """拟合并评估一个按时间排列的数据折。"""
    X_tr, X_te = features_array[train_idx], features_array[test_idx]
    y_tr, y_te = target_array[train_idx], target_array[test_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    model = build_logistic_model(l1_ratio, C)
    model.fit(X_tr_s, y_tr)
    y_pred = model.predict(X_te_s)
    y_prob = model.predict_proba(X_te_s)[:, 1]
    metrics = evaluate_classification(y_te, y_pred, y_prob)
    prediction = {
        "y_true": y_te,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "returns": return_array[test_idx],
    }
    return metrics, model.coef_.ravel().copy(), prediction, {"model": model, "scaler": scaler}


# %% [markdown] tags=[]
# <a id="walk-forward-logistic-cv"></a>
#
# ### Walk-Forward 逻辑回归交叉验证
#
# 此封装收集每折指标、预测值、系数和拟合状态。


# %% tags=[]
def cross_validate_logistic(
    l1_ratio: float = 0.0,
    C: float = 1.0,
) -> tuple[list[dict], list[np.ndarray], list[dict], list[dict]]:
    """在所有 walk-forward 折上运行逻辑回归。"""
    results, coefficients, predictions, fold_models = [], [], [], []

    for i, (train_idx, test_idx) in enumerate(cv_splits):
        metrics, coefficient, prediction, fold_model = fit_logistic_fold(
            train_idx,
            test_idx,
            l1_ratio,
            C,
        )
        metrics["fold"] = i + 1
        results.append(metrics)
        coefficients.append(coefficient)
        predictions.append(prediction)
        fold_models.append(fold_model)

    return results, coefficients, predictions, fold_models


# %% [markdown] tags=[]
# <a id="model-cache"></a>
#
# ## 模型缓存
#
# 训练结果缓存到磁盘，以便后续运行跳过模型拟合。缓存签名与清理后的数组、切分状态、模型配置、源代码实现及相关程序库版本绑定。因此，任何语义变化都会触发真正的重新训练，而非悄悄复用过时的预测结果。即使哈希相同，设置 `RETRAIN = True` 也会强制重新训练。


# %% [markdown] tags=[]
# 该约定包含三项摘要，并与 `utils.modeling` 中其他会缓存拟合结果的 notebook 共用：每个输入文件的内容哈希；同时覆盖筛选、标的上限、行顺序、特征顺序和清理语义的数组哈希；以及嵌套约定本身的规范哈希。


# %% tags=[]
def assess_cache(cached: dict, expected_signature: dict) -> tuple[list[str], bool]:
    """返回缺失的结果键，以及训练签名是否匹配。"""
    required = {"l2_all", "l2_summary", "best_l2_C", "l1_all", "l1_summary", "best_l1_C"}
    return sorted(required - set(cached)), cached.get("input_signature") == expected_signature


# %% [markdown] tags=[]
# 训练约定记录了所有可能改变拟合预测的选择。使用规范摘要可使缓存比较保持精简且确定。


# %% tags=[]
RESULTS_DIR = get_output_dir(11, "03_logistic_classification")
RESULTS_PATH = RESULTS_DIR / "cv_results.joblib"
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
cv_indices = np.concatenate(
    [np.concatenate([train_idx, [-1], test_idx, [-2]]) for train_idx, test_idx in cv_splits]
).astype(np.int64)


# %% [markdown] tags=[]
# 数据和切分约定既包含声明的配置，也包含最终解析得到的行。这样可以捕获清理方式、标的上限、日历映射或折顺序的变化。


# %% tags=[]
DATA_CONTRACT = {
    "case_study_id": "etfs",
    "date_column": "timestamp",
    "symbol_column": ASSET_COL,
    "return_column": RETURN_COL,
    "target_column": TARGET_COL,
    "target_rule": "direction = int(fwd_ret_21d > 0)",
    "feature_columns": FEATURE_COLS,
    "cleaning": "inner join; drop all-null features; finite-only; drop nulls; sort date-symbol",
    "scaling": "fold-local StandardScaler fit on training rows only",
    "max_symbols": MAX_SYMBOLS,
    "symbol_subset": "sorted unique symbols, first max_symbols; zero means all",
}
SPLIT_CONTRACT = {
    "source_config_sha256": file_sha256(SETUP_PATH),
    "label_buffer": OUTER_LABEL_BUFFER,
    "label_horizon_sessions": LABEL_HORIZON_SESSIONS,
    "direction": "chronological ascending after sort by val_start",
    "resolved_windows": splits,
    "resolved_indices_sha256": array_sha256(cv_indices),
}


# %% [markdown] tags=[]
# 模型约定将优化方式、确定性选择、实现源码和相关依赖版本绑定在一起。


# %% tags=[]
MODEL_CONTRACT = {
    "l2": {"C": L2_C_VALUES, "l1_ratio": 0.0, "penalty": "l2", "solver": "lbfgs"},
    "l1": {"C": L1_C_VALUES, "l1_ratio": 1.0, "penalty": "l1", "solver": "liblinear"},
    "max_iter": MODEL_MAX_ITER,
    "random_seed": RANDOM_SEED,
    "selection": {
        "metric": "mean fold AUC-ROC",
        "aggregation": "unweighted arithmetic mean across folds",
        "direction": "maximize",
        "tie_break": "smallest C",
    },
}


# %% tags=[]
TRAINING_CONTRACT = {
    "schema_version": CACHE_SCHEMA_VERSION,
    "data": DATA_CONTRACT,
    "splits": SPLIT_CONTRACT,
    "models": MODEL_CONTRACT,
    "implementation": {
        "notebook_source_sha256": file_sha256(
            get_chapter_dir(11) / "03_logistic_classification.py"
        ),
        "splitter_source_sha256": hashlib.sha256(
            inspect.getsource(generate_cv_splits).encode()
        ).hexdigest(),
    },
    "versions": {
        "numpy": np.__version__,
        "polars": pl.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "ml4t_diagnostic": version("ml4t-diagnostic"),
        "exchange_calendars": version("exchange-calendars"),
        "pandas_market_calendars": version("pandas-market-calendars"),
    },
}


# %% [markdown] tags=[]
# 输入哈希将该约定绑定到清理后的确切数组。完整约定保留在缓存中，以供核验者查看每项结果的生成依据。


# %% tags=[]
TRAINING_CONTRACT_SHA256 = canonical_sha256(TRAINING_CONTRACT)
INPUT_SIGNATURE = {
    "training_contract_sha256": TRAINING_CONTRACT_SHA256,
    "features_sha256": file_sha256(FEATURES_PATH),
    "labels_sha256": file_sha256(LABELS_PATH),
    "features_array_sha256": array_sha256(features_array),
    "target_array_sha256": array_sha256(target_array),
    "return_array_sha256": array_sha256(return_array),
    "dates_sha256": array_sha256(dates_np),
    "training_contract": TRAINING_CONTRACT,
}


# %% tags=[]
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    missing_keys, signature_matches = assess_cache(_cached, INPUT_SIGNATURE)
    NEED_TRAINING = bool(missing_keys or not signature_matches)
    if NEED_TRAINING:
        reason = f"missing keys {missing_keys}" if missing_keys else "training signature changed"
        print(f"Ignoring stale model cache: {reason}.")
    else:
        l2_all = _cached["l2_all"]
        l2_summary = _cached["l2_summary"]
        best_l2_C = _cached["best_l2_C"]
        l1_all = _cached["l1_all"]
        l1_summary = _cached["l1_summary"]
        best_l1_C = _cached["best_l1_C"]
        print(f"  L2: {len(l2_all)} C values | L1: {len(l1_all)} C values")
    del _cached
if NEED_TRAINING:
    print("Training models (RETRAIN=True or no cache found)...")

# %% [markdown] tags=[]
# <a id="l2-regularized-logistic-regression-ridge"></a>
#
# ## L2 正则化逻辑回归（Ridge）
#
# 正则化参数 $C$ 与惩罚强度呈*反比*：$C$ 较小意味着惩罚较强、模型收缩较多；$C$ 较大则意味着惩罚较弱、模型近乎未正则化。下方扫描范围覆盖多个数量级，因为合适的取值范围取决于数据，不能直接从其他数据集沿用。

# %% tags=[]
if NEED_TRAINING:
    l2_all = {}
    for C in L2_C_VALUES:
        res, coeffs, preds, models = cross_validate_logistic(l1_ratio=0.0, C=C)
        l2_all[C] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "predictions": preds,
            "models": models,
        }

    l2_summary = pl.DataFrame(
        [
            {
                "C": C,
                "mean_acc": d["results"]["accuracy"].mean(),
                "mean_auc": d["results"]["auc_roc"].mean(),
                "mean_f1": d["results"]["f1"].mean(),
            }
            for C, d in l2_all.items()
        ]
    ).sort(["mean_auc", "C"], descending=[True, False])

    best_l2_C = l2_summary.row(0, named=True)["C"]

# %% tags=[]
print(
    f"Best L2 C: {best_l2_C}  AUC: {l2_summary.filter(pl.col('C') == best_l2_C)['mean_auc'].item():.4f}"
)
l2_summary

# %% [markdown] tags=[]
# <a id="effect-of-class-weighting"></a>
#
# ### 类别加权的影响
#
# `class_weight='balanced'` 按类别频率的倒数缩放各类别对损失函数的贡献。我们在最近一折 walk-forward 数据上评估未加权和均衡加权的目标函数。该比较固定训练窗口、正则化和决策阈值，从而单独考察加权的影响。

# %% tags=[]
train_idx_cw, test_idx_cw = cv_splits[-1]
scaler_cw = StandardScaler()
X_tr_cw = scaler_cw.fit_transform(features_array[train_idx_cw])
X_te_cw = scaler_cw.transform(features_array[test_idx_cw])
y_tr_cw, y_te_cw = target_array[train_idx_cw], target_array[test_idx_cw]

rows_cw = []
for cw_label, cw_val in [("None", None), ("Balanced", "balanced")]:
    m = LogisticRegression(
        C=best_l2_C,
        solver="lbfgs",
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
        class_weight=cw_val,
    )
    m.fit(X_tr_cw, y_tr_cw)
    yp = m.predict_proba(X_te_cw)[:, 1]
    rows_cw.append(
        {
            "class_weight": cw_label,
            **evaluate_classification(y_te_cw, (yp >= 0.5).astype(int), yp),
        }
    )

cw_df = pl.DataFrame(rows_cw)
cw_df

# %% [markdown] tags=[]
# 应结合解读这三项指标。召回率和 F1 描述的是固定阈值下的决策规则，因此类别重新加权会改变它们。AUC 则描述底层排序，而加权通常不会明显改变排序：各观测的先后次序仍相同。

# %% tags=["results"]
cw_default, cw_balanced = cw_df.iter_rows(named=True)
display(
    Markdown(
        f"The balanced objective changes majority-class recall from "
        f"**{cw_default['recall']:.3f}** to **{cw_balanced['recall']:.3f}** and F1 from "
        f"**{cw_default['f1']:.3f}** to **{cw_balanced['f1']:.3f}**, while AUC moves only "
        f"from **{cw_default['auc_roc']:.3f}** to **{cw_balanced['auc_roc']:.3f}**. "
        "Class weighting therefore changes the fitted decision rule materially even when "
        "rank discrimination changes little."
    )
)

# %% [markdown] tags=[]
# <a id="l1-regularized-logistic-regression-lasso"></a>
#
# ## L1 正则化逻辑回归（LASSO）
#
# L1 正则化会将部分系数精确压到零，从而自动进行特征选择，这与 NB02 中 LASSO 回归呈现的稀疏性效果相同。

# %% tags=[]
if NEED_TRAINING:
    l1_all = {}
    for C in L1_C_VALUES:
        res, coeffs, preds, models = cross_validate_logistic(l1_ratio=1.0, C=C)
        l1_all[C] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "predictions": preds,
            "models": models,
        }

    l1_summary = pl.DataFrame(
        [
            {
                "C": C,
                "mean_acc": d["results"]["accuracy"].mean(),
                "mean_auc": d["results"]["auc_roc"].mean(),
                "mean_f1": d["results"]["f1"].mean(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum()),
            }
            for C, d in l1_all.items()
        ]
    ).sort(["mean_auc", "C"], descending=[True, False])

    best_l1_C = l1_summary.row(0, named=True)["C"]

# %% tags=[]
print(
    f"Best L1 C: {best_l1_C}  AUC: {l1_summary.filter(pl.col('C') == best_l1_C)['mean_auc'].item():.4f}"
)
l1_summary

# %% [markdown] tags=[]
# <a id="save--load-cache"></a>
#
# ### 保存/加载缓存

# %% tags=[]
if NEED_TRAINING:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "input_signature": INPUT_SIGNATURE,
            "l2_all": l2_all,
            "l2_summary": l2_summary,
            "best_l2_C": best_l2_C,
            "l1_all": l1_all,
            "l1_summary": l1_summary,
            "best_l1_C": best_l1_C,
        },
        RESULTS_PATH,
    )
    print(f"Saved results to {display_path(RESULTS_PATH)}")

# %% [markdown] tags=[]
# <a id="model-comparison"></a>
#
# ## 模型比较
#
# 我们将选定的 L2 和 L1 配置与朴素基线比较；该基线始终预测其训练折中的多数类。

# %% tags=[]
rows = []
for label, res_df in [
    (f"Logistic L2 (C={best_l2_C})", l2_all[best_l2_C]["results"]),
    (f"Logistic L1 (C={best_l1_C})", l1_all[best_l1_C]["results"]),
]:
    rows.append(
        {
            "Model": label,
            "Accuracy": round(res_df["accuracy"].mean(), 4),
            "AUC-ROC": round(res_df["auc_roc"].mean(), 4),
            "Precision": round(res_df["precision"].mean(), 4),
            "Recall": round(res_df["recall"].mean(), 4),
            "F1": round(res_df["f1"].mean(), 4),
            "Log-Loss": round(res_df["log_loss"].mean(), 4),
        }
    )


# %% [markdown] tags=[]
# 必须像拟合模型一样逐折拟合基线。其预测类别和预测概率都只根据该折的训练行得出，因此不会接触用于评分的验证窗口。


# %% tags=[]
baseline_folds = []
for fold, (train_idx, test_idx) in enumerate(cv_splits, start=1):
    train_rate = float(target_array[train_idx].mean())
    majority_class = int(train_rate >= 0.5)
    baseline_pred = np.full(len(test_idx), majority_class, dtype=np.int32)
    baseline_prob = np.full(len(test_idx), train_rate)
    baseline_folds.append(
        {
            "fold": fold,
            **evaluate_classification(target_array[test_idx], baseline_pred, baseline_prob),
        }
    )

baseline_summary = pl.DataFrame(baseline_folds).select(pl.exclude("fold")).mean().row(0, named=True)
rows.append(
    {
        "Model": "Naive (majority class)",
        "Accuracy": round(baseline_summary["accuracy"], 4),
        "AUC-ROC": round(baseline_summary["auc_roc"], 4),
        "Precision": round(baseline_summary["precision"], 4),
        "Recall": round(baseline_summary["recall"], 4),
        "F1": round(baseline_summary["f1"], 4),
        "Log-Loss": round(baseline_summary["log_loss"], 4),
    }
)

comparison = pl.DataFrame(rows)
comparison


# %% [markdown] tags=[]
# 每个面板中的虚线表示多数类基线在相应指标上的得分。只有 AUC 具有固定的无信息基准；准确率和 F1 的基准取决于标签为 Up 的频率。


# %% tags=[]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

model_names = comparison["Model"].to_list()[:2]
x = np.arange(len(model_names))
bar_colors = [COLORS["blue"], COLORS["amber"]]
for ax, metric, title in zip(
    axes,
    ["Accuracy", "AUC-ROC", "F1"],
    ["Accuracy", "AUC-ROC", "F1 Score"],
    strict=False,
):
    vals = comparison[metric].to_list()[:2]
    bars = ax.barh(x, vals, color=bar_colors)
    for bar, val in zip(bars, vals, strict=False):
        ax.text(
            val + max(vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(x)
    ax.set_yticklabels(model_names)
    ax.set_xlabel(metric)
    ax.set_title(title)
    baseline_value = comparison.filter(pl.col("Model") == "Naive (majority class)")[metric].item()
    ax.axvline(
        baseline_value,
        ls="--",
        color=COLORS["neutral"],
        alpha=0.7,
        label="Naive baseline",
    )
    ax.set_xlim(0, max(max(vals), baseline_value) * 1.18)
    ax.legend(loc="lower right", fontsize=8)

fig.suptitle("Validation metrics by penalty, against the majority-class baseline")
show_with_alt(
    fig,
    "Three horizontal bar panels - accuracy, AUC-ROC and F1 - each showing the L2 "
    "and L1 models against a dashed line for the majority-class baseline.",
)

# %% [markdown] tags=[]
# 此处有两个重要参考值，且两者不同。AUC 的无信息基准是 0.5，即恒定排序的得分；准确率的基准则是多数类比率。对经历长期扩张期的 ETF 面板而言，多数类比率远高于 0.5。因此，模型可能同时高于前者、低于后者，这就是为什么不应只用准确率评价方向预测模型。

# %% tags=["results"]
l2_row, l1_row, naive_row = comparison.iter_rows(named=True)
display(
    Markdown(
        f"L2 and L1 reach validation AUCs of **{l2_row['AUC-ROC']:.3f}** and "
        f"**{l1_row['AUC-ROC']:.3f}**, respectively, versus **0.500** for a constant "
        f"score. Their accuracies of **{l2_row['Accuracy']:.3f}** and "
        f"**{l1_row['Accuracy']:.3f}** remain below the majority-class baseline of "
        f"**{naive_row['Accuracy']:.3f}**. The features add little directional ranking "
        "power, and changing the penalty does not create a meaningfully different operating point."
    )
)

# %% [markdown] tags=[]
# <a id="detailed-classification-analysis"></a>
#
# ## 分类详细分析
#
# 我们汇总所选 L2 模型在所有 walk-forward 折上的验证预测，以分析混淆矩阵、ROC 曲线和精确率-召回率权衡。这样汇总是合理的，因为每项预测都是在其所属折的样本外数据上生成的。

# %% tags=[]
best_preds = l2_all[best_l2_C]["predictions"]

all_y_true = np.concatenate([p["y_true"] for p in best_preds])
all_y_prob = np.concatenate([p["y_prob"] for p in best_preds])
all_y_pred = (all_y_prob >= 0.5).astype(int)

# %% [markdown] tags=[]
# <a id="confusion-matrix"></a>
#
# ### 混淆矩阵

# %% tags=[]
cm = confusion_matrix(all_y_true, all_y_pred)
# sklearn 按行表示实际类别、按列表示预测类别：cm[i, j] = count(y_true=i, y_pred=j)。
pl.DataFrame(
    {
        "Actual": ["Down", "Up"],
        "Predicted Down": [cm[0, 0], cm[1, 0]],
        "Predicted Up": [cm[0, 1], cm[1, 1]],
    }
)

# %% tags=[]
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Down", "Up"])
ax.set_yticklabels(["Down", "Up"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Validation confusion matrix at the default threshold")

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
show_with_alt(
    fig,
    "Two-by-two confusion matrix of actual against predicted direction, each cell "
    "labelled with its count and shaded by size.",
)
# %% [markdown] tags=[]
# 默认的 0.5 阈值只是惯例，而非经过决策得出的选择。对于预测概率集中在基准类别比例附近的模型，使用该阈值几乎会将所有样本都判给多数类，因此混淆矩阵呈现不平衡。阈值体现了对不同错误成本的取舍，保持默认值其实也是一种选择，只不过没有明确作出判断。
# %% [markdown] tags=[]
# 混淆矩阵对应一条特定决策规则：估计概率超过 0.5 时就预测 Up。阈值需要人为选择，同时还会受到标签中 Up 类频率的影响。

# %% tags=["results"]
actual_up_rate = all_y_true.mean()
predicted_up_rate = all_y_pred.mean()
display(
    Markdown(
        f"The model predicts Up on **{predicted_up_rate:.1%}** of validation observations "
        f"versus a realized Up rate of **{actual_up_rate:.1%}**. This imbalance explains why "
        "false positives outnumber false negatives. Section 11.3 discusses choosing a trading "
        "threshold separately from estimating probabilities."
    )
)

# %% [markdown] tags=[]
# <a id="roc-curve"></a>
#
# ### ROC 曲线
#
# 决策阈值从一个极端变化到另一个极端时，ROC 曲线绘制真正率与假正率之间的关系，因此描述的是排序质量，而非某一个特定阈值下的表现。曲线下面积表示随机抽取的一个 Up 观测得分高于随机抽取的一个 Down 观测的概率；随机猜测的得分为 0.5。

# %% tags=[]
auc_val = roc_auc_score(all_y_true, all_y_prob)
fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, linewidth=2, label=f"Logistic L2 (AUC = {auc_val:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curve on the validation folds")
ax.legend(loc="lower right")
show_with_alt(
    fig,
    "ROC curve of true positive rate against false positive rate, drawn against "
    "the diagonal that a random ranking would trace.",
)
# %% [markdown] tags=[]
# 曲线全程仅略高于对角线，曲线下面积也仅略高于 0.5。对于二分类问题，这说明模型对验证样本的排序几乎不比随机猜测好；后续所有指标都应结合这一点解读。
# %% [markdown] tags=[]
# <a id="precision-recall-curve"></a>
#
# ### 精确率-召回率曲线
#
# 当类别不平衡或假正例的代价很高时，精确率-召回率曲线比 ROC 曲线更有信息量。

# %% tags=[]
prec, rec, _ = precision_recall_curve(all_y_true, all_y_prob)
baseline = all_y_true.mean()

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(rec, prec, linewidth=2, label="Logistic L2")
ax.axhline(baseline, ls="--", color=COLORS["neutral"], label=f"Baseline ({baseline:.2f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision against recall on the validation folds")
ax.legend()
show_with_alt(
    fig,
    "Precision against recall, with a dashed horizontal line at the share of "
    "observations whose realized direction is up.",
)

# %% [markdown] tags=[]
# <a id="l1-feature-importance"></a>
#
# ## L1 特征重要性
#
# L1 逻辑回归会将不重要的特征系数压到零。将保留下来的特征与 NB02 中 LASSO 回归的结果进行比较，可以观察哪些信号对方向预测同样重要。

# %% tags=[]
l1_coeffs = l1_all[best_l1_C]["coeffs"]  # (n_folds, n_features)
mean_abs = np.abs(l1_coeffs).mean(axis=0)
mean_signed = l1_coeffs.mean(axis=0)

importance = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "mean_abs_coeff": mean_abs,
        "mean_signed_coeff": mean_signed,
    }
).sort("mean_abs_coeff", descending=True)

nonzero = importance.filter(pl.col("mean_abs_coeff") > 1e-8)
print(f"Non-zero features: {nonzero.height}/{len(FEATURE_COLS)} at C={best_l1_C}")
nonzero.head(15)

# %% tags=[]
top15 = importance.head(15)

fig, ax = plt.subplots(figsize=(8, 5))
colors = [
    COLORS["blue"] if v >= 0 else COLORS["copper"] for v in top15["mean_signed_coeff"].to_list()
]
ax.barh(range(len(top15)), top15["mean_abs_coeff"].to_list(), color=colors)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15["feature"].to_list())
ax.invert_yaxis()
ax.set_xlabel("Mean |Coefficient|")
ax.set_title("Mean absolute L1 coefficient by feature, colored by sign")
ax.legend(
    handles=[
        Patch(color=COLORS["blue"], label="Positive mean coefficient"),
        Patch(color=COLORS["copper"], label="Negative mean coefficient"),
    ],
    loc="lower right",
)
show_with_alt(
    fig,
    "Horizontal bars of mean absolute coefficient for the leading features, "
    "coloured by the sign of the mean coefficient.",
)

# %% [markdown] tags=[]
# <a id="probability-calibration"></a>
#
# ## 概率校准
#
# 当分类器给出的概率与实测频率相符时，模型就实现了校准：在预测某些观测上涨概率为某个水平的样本中，实际上涨比例应接近该概率。区分能力与校准能力是不同的属性。模型可能排序正确，却整体过度自信；一旦使用预测概率决定仓位而非仅用于排序，这种问题就会产生影响。


# %% tags=[]
cal_fracs, cal_means = calibration_curve(all_y_true, all_y_prob, n_bins=10)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Perfect calibration")
ax.plot(cal_means, cal_fracs, "o-", linewidth=2, markersize=6, label="Model")
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Fraction Positive")
ax.set_title("Observed frequency against predicted probability")
ax.legend()
show_with_alt(
    fig,
    "Reliability diagram: observed fraction of up outcomes against mean predicted "
    "probability, in ten bins, against the diagonal of perfect calibration.",
)
# %% [markdown] tags=[]
# 校准良好的模型应沿着对角线变化。但此模型的曲线接近平坦：在整个预测概率区间内，实测频率都集中在很窄的范围，因此将预测从低值提高到高值，实际结果几乎没有变化。
#
# 这是对 ROC 曲线结论的另一种解读。校准曲线平坦和 AUC 接近 0.5，都是模型概率无法区分类别的表现。两张图都值得查看，因为模型可能校准良好但没有区分信息，也可能区分能力强却校准较差；两种图分别揭示不同问题。
# %% [markdown] tags=[]
# **解读**：曲线位于对角线上方表示模型置信度不足（实际正类比例高于预测概率），位于下方则表示过度自信。尽管 logistic loss 直接优化概率估计，校准曲线仍可能偏离对角线。是否可以依据置信度确定仓位，取决于实际曲线，而非模型家族。

# %% [markdown] tags=[]
# <a id="platt-scaling-correction"></a>
#
# ### Platt Scaling 校正
#
# `CalibratedClassifierCV(method='sigmoid')` 会对模型原始输出拟合一个逻辑函数，这就是 Platt scaling。其内部折也必须遵守时间顺序。因此，我们使用按日期递增的分块，并设置 21 个交易时段的标签清理区，再在最新的外层折上比较原始曲线和校正后的曲线。


# %% [markdown] tags=[]
# 内层校准切分器会将相同时间戳的记录保留在同一组。对于 21 个交易时段的前瞻标签，训练集中最后一个标签必须在首个校准时间戳之前完全成熟。


# %% tags=[]
def expanding_calibration_splits(
    dates: np.ndarray,
    n_splits: int = 3,
    gap_sessions: int = LABEL_HORIZON_SESSIONS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """为 Platt 校准构建递增的按时间切分。"""
    unique_dates = np.unique(dates)
    block_size = max(1, len(unique_dates) // 10)
    starts = np.linspace(int(0.55 * len(unique_dates)), int(0.85 * len(unique_dates)), n_splits)
    splits_out = []
    for start in starts.astype(int):
        validation_dates = unique_dates[start : min(start + block_size, len(unique_dates))]
        train_end = start - gap_sessions
        if train_end <= 0 or not len(validation_dates):
            continue
        train_dates = unique_dates[:train_end]
        label_end = unique_dates[train_end - 1 + gap_sessions]
        if label_end >= validation_dates[0]:
            raise ValueError("Calibration training labels overlap the validation block")
        train_local = np.flatnonzero(np.isin(dates, train_dates))
        validation_local = np.flatnonzero(np.isin(dates, validation_dates))
        splits_out.append((train_local, validation_local))
    return splits_out


# %% tags=[]
tr_last, te_last = cv_splits[-1]
y_te_platt = target_array[te_last]

calibration_cv = expanding_calibration_splits(dates_np[tr_last])
base_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=best_l2_C,
        solver="lbfgs",
        max_iter=MODEL_MAX_ITER,
        random_state=RANDOM_SEED,
    ),
)
cal_model = CalibratedClassifierCV(base_model, method="sigmoid", cv=calibration_cv)
cal_model.fit(features_array[tr_last], target_array[tr_last])
y_prob_platt = cal_model.predict_proba(features_array[te_last])[:, 1]

# %% [markdown] tags=[]
# 比较中使用的未校准模型，完全基于相同的行和同一折内的缩放器拟合；两者的唯一差异是后者未对模型输出应用 sigmoid。


# %% tags=[]
scaler_platt = StandardScaler()
X_tr_platt = scaler_platt.fit_transform(features_array[tr_last])
X_te_platt = scaler_platt.transform(features_array[te_last])
orig_model = LogisticRegression(
    C=best_l2_C,
    solver="lbfgs",
    max_iter=MODEL_MAX_ITER,
    random_state=RANDOM_SEED,
)
orig_model.fit(X_tr_platt, target_array[tr_last])
y_prob_orig = orig_model.predict_proba(X_te_platt)[:, 1]

frac_orig, mean_orig = calibration_curve(y_te_platt, y_prob_orig, n_bins=10)
frac_platt, mean_platt = calibration_curve(y_te_platt, y_prob_platt, n_bins=10)

# %% [markdown] tags=[]
# 两条曲线都基于同一折绘制，确保比较口径一致。校准修正参数也是通过拟合得到，因此它也可能拟合噪声。该图要回答的是校正后的曲线是否更接近对角线，而非校正后理应如此。


# %% tags=[]
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], ls="--", color=COLORS["neutral"], label="Perfect")
ax.plot(mean_orig, frac_orig, "o-", label="Original", markersize=5)
ax.plot(mean_platt, frac_platt, "s-", label="Platt-scaled", markersize=5)
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Fraction Positive")
ax.set_title("Observed frequency against predicted probability, after Platt scaling")
ax.legend()
show_with_alt(
    fig,
    "Two reliability curves on the same fold, one from the raw model and one after "
    "sigmoid calibration, against the diagonal of perfect calibration.",
)

# %% tags=["results"]
orig_log_loss = log_loss(y_te_platt, y_prob_orig)
platt_log_loss = log_loss(y_te_platt, y_prob_platt)
calibration_direction = "improves" if platt_log_loss < orig_log_loss else "worsens"
display(
    Markdown(
        f"On the latest outer fold, sigmoid calibration **{calibration_direction}** "
        f"log-loss from **{orig_log_loss:.4f}** to **{platt_log_loss:.4f}**. The curve "
        "still decides whether the revised probabilities support confidence-based sizing."
    )
)

# %% [markdown] tags=[]
# <a id="hit-rate-by-confidence"></a>
#
# ### 按置信度分组的命中率
#
# 如果分类器包含有效信息，准确率应随置信度提高而上升。置信度以预测概率和中点之间的距离衡量。我们将汇总后的验证集预测按置信度划分为五分位组，并检查准确率是否随之提高。

# %% tags=[]
confidence = np.abs(all_y_prob - 0.5)
bin_edges = np.quantile(confidence, np.linspace(0, 1, 6))
bin_edges[0] = -0.001  # 纳入零值
bin_labels = np.clip(np.digitize(confidence, bin_edges) - 1, 0, 4)

hit_rows = []
for b in range(5):
    mask = bin_labels == b
    if mask.sum() > 0:
        acc = (all_y_pred[mask] == all_y_true[mask]).mean()
        hit_rows.append(
            {
                "quintile": b + 1,
                "confidence": f"{bin_edges[b]:.3f}-{bin_edges[b + 1]:.3f}",
                "n_samples": int(mask.sum()),
                "accuracy": round(acc, 4),
            }
        )

hit_table = pl.DataFrame(hit_rows)
hit_table

# %% [markdown] tags=[]
# 需要关注的是：准确率是否从最低五分位到最高五分位单调上升。只有如此，与 0.5 的距离才可用作信号强度指标。如果中间位置出现波动，则表示只有在预测值最极端时排序才可靠。

# %% tags=["results"]
hit_rows_named = list(hit_table.iter_rows(named=True))
lower_accuracies = [row["accuracy"] for row in hit_rows_named[:4]]
top_hit = hit_rows_named[-1]
top_share = top_hit["n_samples"] / hit_table["n_samples"].sum()
display(
    Markdown(
        f"Accuracy spans **{min(lower_accuracies):.1%}-{max(lower_accuracies):.1%}** across "
        f"the lower four confidence quintiles and reaches **{top_hit['accuracy']:.1%}** in "
        f"the highest-confidence quintile. Restricting decisions to that bucket retains "
        f"**{top_share:.1%}** of observations. The threshold therefore trades breadth for a "
        "higher observed hit rate, but the irregular lower buckets warn against treating raw "
        "probability distance as a perfectly ordered strength signal."
    )
)

# %% [markdown] tags=[]
# <a id="from-probabilities-to-trading-signals"></a>
#
# ### 从概率到交易信号
#
# 同一个模型产生的概率，可因转换仓位的方式不同而形成不同投资组合。我们在最后一折演示三种常见方法：基于阈值、按概率加权，以及基于排序。

# %% tags=[]
last_prob = l2_all[best_l2_C]["predictions"][-1]["y_prob"]
n_sig = len(last_prob)

# 三种转换方法
thresh_long = last_prob > 0.55
thresh_short = last_prob < 0.45
prob_signal = last_prob - 0.5
ranks = np.argsort(np.argsort(last_prob)) / n_sig
rank_long = ranks >= 0.8
rank_short = ranks < 0.2

print(f"Last fold: {n_sig:,} predictions\n")
print(
    f"Threshold (0.45/0.55): {thresh_long.sum():,} long, {thresh_short.sum():,} short, {(~thresh_long & ~thresh_short).sum():,} flat"
)
print(f"Rank-based (20/20):    {rank_long.sum():,} long, {rank_short.sum():,} short")
print(f"Prob-weighted:         all {n_sig:,} have non-zero weight (mean: {prob_signal.mean():.4f})")
overlap = (thresh_long & rank_long).sum()
print(
    f"\nThreshold-long ∩ rank-long overlap: {overlap}/{thresh_long.sum()} ({overlap / max(thresh_long.sum(), 1):.0%})"
)

# %% [markdown] tags=[]
# 基于相同预测，三种方法生成的投资组合差异显著。具体选择取决于策略约束（仓位上限、换手目标、流动性）。第 17 章将完整介绍相应框架。

# %% [markdown] tags=[]
# <a id="multinomial-extension-ternary-direction"></a>
#
# ## 多项式扩展：三分类方向预测
#
# 上涨/下跌二分类会丢弃收益幅度信息。包含三个类别（最低/中间/最高三分位）的多项逻辑回归保留了顺序结构，并自然对应第 11.3 节的 softmax 形式。

# %% tags=[]
tr_last, te_last = cv_splits[-1]
y_ret_train = return_array[tr_last]
y_ret_test = return_array[te_last]

tercile_edges = np.quantile(y_ret_train, [1 / 3, 2 / 3])
y_tern_train = np.digitize(y_ret_train, tercile_edges)  # 0=低三分位，1=中间三分位，2=高三分位
y_tern_test = np.digitize(y_ret_test, tercile_edges)

scaler_mn = StandardScaler()
X_tr_mn = scaler_mn.fit_transform(features_array[tr_last])
X_te_mn = scaler_mn.transform(features_array[te_last])

model_mn = LogisticRegression(
    solver="lbfgs",
    C=best_l2_C,
    max_iter=MODEL_MAX_ITER,
    random_state=RANDOM_SEED,
)
model_mn.fit(X_tr_mn, y_tern_train)
y_pred_mn = model_mn.predict(X_te_mn)

ternary_report = classification_report(
    y_tern_test,
    y_pred_mn,
    target_names=["Bottom", "Middle", "Top"],
    output_dict=True,
    zero_division=0,
)
pl.DataFrame(
    [
        {"class": name, **ternary_report[name]}
        for name in ["Bottom", "Middle", "Top", "macro avg", "weighted avg"]
    ]
)

# %% [markdown] tags=[]
# 比起总体准确率，更应比较各类别的召回率。若三个三分位类别的召回率相近，说明模型识别极端类别与中间类别的能力相当；若召回率不同，则表示模型对收益分布一端的识别系统性优于另一端。

# %% tags=["results"]
top_metrics = ternary_report["Top"]
bottom_metrics = ternary_report["Bottom"]
display(
    Markdown(
        f"Latest-fold ternary accuracy is **{ternary_report['accuracy']:.1%}** versus a "
        f"one-third random reference. Top-tercile recall is **{top_metrics['recall']:.1%}** "
        f"and Bottom-tercile recall is **{bottom_metrics['recall']:.1%}**. The asymmetric "
        "errors show that a vanilla multinomial loss does not recover return extremes evenly; "
        "class reweighting, an ordinal objective, or a cross-sectional rank mapping would encode "
        "that trading objective more directly."
    )
)

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **方向预测**将收益预测问题重新设定为二元分类。由于 ETF 的 21 日收益为正更常见，多数类基线仍然是准确率方面的严格参照。
#
# 2. **L2 逻辑回归**会保留所有特征，适用于许多相关信号各自贡献较小的情况。加强正则化后，L1 可以产生稀疏模型，但 AUC 最优的拟合仍会保留大多数特征。
#
# 3. **AUC-ROC**比原始准确率提供更多信息，因为它在所有概率阈值上评估区分能力。这里 AUC 仍接近恒定评分基准，因此该练习演示的是工作流，而非可部署的方向性优势。
#
# 4. **概率校准**会影响仓位规模。可靠性图显示了预测概率与实测频率之间的差距。按时间顺序进行的 Platt scaling 会改变概率分布，但不保证校准一定改善；因此，应使用每个拟合步骤之后的数据评估校准。
#
# 5. **Walk-forward 验证并非最终留出集。** 这些数据折用于模型比较和诊断。要主张策略能够获得何种收益，需要留出一段未用于任何选择的数据，包括 $C$ 的取值选择。
#
# **下一步**：`04_nested_cv_hpo` 将引入基于 Optuna 的超参数优化，并使用恰当的嵌套交叉验证控制选择偏差。
