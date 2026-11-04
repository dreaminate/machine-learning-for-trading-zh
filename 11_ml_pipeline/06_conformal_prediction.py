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
# <a id="conformal-prediction-for-uncertainty-aware-trading"></a>
#
# # 用 Conformal Prediction 支持不确定性管理下的交易
#
# **Docker 镜像**：`ml4t`
#
# **目的**：在 ETF 面板上构造具有有限样本覆盖保证的预测区间。传统置信区间假设残差服从高斯分布，而 conformal prediction 仅需满足可交换性即可成立；自适应变体还能进一步放宽这一假设。
#
# **学习目标**
#
# - 在 Ridge 回归基础上实现 split-conformal prediction（SC）
# - 构建 Conformalized Quantile Regression（CQR）以生成自适应区间
# - 在 SC 基线之上应用 Adaptive Conformal Inference（ACI），在线适应漂移
# - 按 walk-forward 折和实际波动率三分位分层检查覆盖率
# - 将区间宽度映射为仓位规模，连接到*第 19 章*
#
# **书中对应内容**：第 11.5 节：量化预测不确定性。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（Ridge）和 `05_shap_analysis`（模型可解释性）
#
# **后续内容**：*第 19 章*会利用这些区间，根据不确定性确定仓位规模。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 配置

# %% tags=[]
"""使用 Conformal Prediction 支持不确定性管理下的交易：生成具有覆盖保证的预测区间。"""

import hashlib
import inspect

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import sklearn
from IPython.display import Markdown, display
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from data import load_macro
from utils.cv_splits import generate_cv_splits
from utils.modeling import (
    array_sha256,
    conformal_quantile,
    file_sha256,
    notebook_cache_signature,
)
from utils.paths import display_path, get_case_study_dir, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
TRAIN_SUBSAMPLE = 0.25
RETRAIN = False
RIDGE_ALPHA = 1.0
TARGET_COVERAGE = 0.90
MAX_CV_FOLDS = 0
MAX_QR_SAMPLES = 20_000
ARTIFACT_TAG = ""

# %% tags=[]
RANDOM_SEED = SEED
set_global_seeds(SEED)

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "06_conformal_prediction"
is_reduced_run = MAX_SYMBOLS > 0 or MAX_CV_FOLDS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

RESULTS_PATH = MODELS_DIR / f"conformal_results{ARTIFACT_TAG}.joblib"

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 加载特征和标签
#
# 我们加载第 8 章预先计算的 ETF 特征和第 7 章的 21 日前瞻收益标签，与 NB01-04 共用相同的数据基础。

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

features_df = pl.read_parquet(FEATURES_PATH)
labels_df = pl.read_parquet(LABELS_PATH)

# %% tags=[]
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"

# 从决策日期到标签结果确定之间的交易时段数。ACI 的在线反馈会滞后这么多个决策日期。
LABEL_HORIZON_SESSIONS = 21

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
# <a id="walk-forward-cross-validation-setup"></a>
#
# ## 设置 Walk-Forward 交叉验证
#
# 我们从 `setup.yaml` 加载标准 walk-forward 切分。对于 conformal prediction，每折训练集还会进一步按 80/20 划分为模型训练子集和校准子集。
#
# <a id="subsampled-training-history-train_subsample"></a>
#
# ### 对训练历史抽样（`TRAIN_SUBSAMPLE`）
#
# 在拟合三种 conformal 方法（split-conformal、CQR、ACI）之前，会按照 `TRAIN_SUBSAMPLE` 参数所指定的比例，以日期为单位对每折训练历史抽样。本次运行所用的参数值见 notebook 顶部的参数单元。
#
# **为何抽样？** Conformalized Quantile Regression 步骤需要求解一个线性规划问题，其运行时间相对于训练集大小为 $O(n^3)$。如果不按日期缩减样本，在每个 walk-forward 折上对完整 ETF 训练面板拟合 CQR 将占据大部分运行时间。为保证比较公平，split-conformal 和 ACI 也使用相同比例抽样，使三种方法看到的训练集大小一致。
#
# **保留完整训练历史会有什么影响？** 根据构造，边际覆盖率对训练样本量具有稳健性：覆盖有效性取决于校准集的可交换性，而非训练集大小。训练历史更完整后，预计**区间宽度**会有所收紧；随着基础 Ridge 和分位数回归拟合更准确，下文报告的**按三分位条件化的覆盖差距**也可能缩小。可使用 `papermill -p TRAIN_SUBSAMPLE 1` 重新运行本 notebook 以比较。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()

dated_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    dated_splits.append((te_start, train_idx, test_idx))

# `generate_cv_splits` 从留出集边界向后构造切分，并按时间由新到旧返回。ACI 的 alpha 轨迹描述的是时间变化，因此这里将各折按时间顺序排序，而不沿用切分器返回的顺序。
cv_splits = [(tr, te) for _, tr, te in sorted(dated_splits, key=lambda s: s[0])]

if MAX_CV_FOLDS > 0 and len(cv_splits) > MAX_CV_FOLDS:
    cv_splits = cv_splits[:MAX_CV_FOLDS]

# 在每折内部按日期抽取训练样本。随机数生成器使用该折在时间序列中的位置作为种子，因此每折抽样都可单独复现，也不依赖之前运行了多少折。
if TRAIN_SUBSAMPLE < 1.0:
    subsampled = []
    for fold_i, (tr_idx, te_idx) in enumerate(cv_splits):
        rng = np.random.RandomState(RANDOM_SEED + fold_i)
        train_dates = np.unique(dates_np[tr_idx])
        keep = rng.choice(train_dates, size=int(len(train_dates) * TRAIN_SUBSAMPLE), replace=False)
        tr_idx = tr_idx[np.isin(dates_np[tr_idx], keep)]
        subsampled.append((tr_idx, te_idx))
    cv_splits = subsampled

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    print(
        f"{len(cv_splits)} walk-forward folds, train size "
        f"{min(train_sizes):,}–{max(train_sizes):,}, test size "
        f"{min(test_sizes):,}–{max(test_sizes):,}"
    )
else:
    print("0 walk-forward folds: every candidate split failed the train/test size gate")

# %% [markdown] tags=[]
# <a id="split-conformal-prediction"></a>
#
# ## Split-Conformal 预测
#
# split-conformal 方法将数据分为三部分：
# 1. **训练集**：拟合基础模型
# 2. **校准集**：计算非一致性分数（残差）
# 3. **测试集**：生成预测区间
#
# 对于回归任务，非一致性分数为绝对残差：$s_i = |y_i - \hat{y}_i|$。覆盖率为 $1 - \alpha$ 的预测区间使用校准分数中第 $\lceil (n+1)(1-\alpha) \rceil$ 小的值。
#
# 取整操作是覆盖保证的来源，因此必须严格执行。区间宽度必须取自真实的校准分数，即排序列表中对应排名的分数。如果分位数函数在相邻两个分数之间插值，结果会略窄，而这个差异正是取整操作用于提供的有限样本裕度。因此，下方通过 `utils.modeling.conformal_quantile` 直接选择相应排名；当排名超过校准集大小时，该函数还会返回无界区间：校准分数太少就无法保证高覆盖率，明确报告这一点比随手引用手头最大的分数更诚实。


# %% tags=[]
def fit_split_conformal(X_train, y_train, X_cal, y_cal, ridge_alpha=RIDGE_ALPHA):
    """拟合 Ridge 模型，并在留出的校准集上计算校准分数。

    返回包含模型、缩放器和 calibration_scores 的字典。
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cal_scaled = scaler.transform(X_cal)

    model = Ridge(alpha=ridge_alpha, random_state=RANDOM_SEED)
    model.fit(X_train_scaled, y_train)

    y_cal_pred = model.predict(X_cal_scaled)
    cal_scores = np.abs(y_cal - y_cal_pred)
    return {"model": model, "scaler": scaler, "cal_scores": cal_scores}


# %% tags=[]
def predict_split_conformal(state, X, coverage=TARGET_COVERAGE):
    """使用已拟合的 split-conformal 状态生成预测区间。

    返回 (y_pred, lower, upper)。
    """
    X_scaled = state["scaler"].transform(X)
    y_pred = state["model"].predict(X_scaled)

    q = conformal_quantile(state["cal_scores"], coverage)

    return y_pred, y_pred - q, y_pred + q


# %% [markdown] tags=[]
# <a id="conformalized-quantile-regression-cqr"></a>
#
# ## 保形化分位数回归（CQR）
#
# CQR 会生成**自适应区间**，在高波动时期变宽。该方法训练下界和上界分位数回归模型，再通过 conformal 校准修正校准误差。
#
# CQR 的非一致性分数为：
# $s_i = \max(\hat{q}_{\alpha/2}(x_i) - y_i, \; y_i - \hat{q}_{1-\alpha/2}(x_i))$
#
# QuantileRegressor 的抽样上限（线性规划求解器的运行复杂度为 O(n^3)）

# %% tags=[]
def fit_cqr(X_train, y_train, X_cal, y_cal, coverage=TARGET_COVERAGE):
    """拟合 CQR 分位数模型并计算校准修正值。

    返回包含 model_lo、model_hi、scaler 和 cal_adj 的字典。
    """
    alpha = (1 - coverage) / 2

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cal_scaled = scaler.transform(X_cal)

    # 为 QuantileRegressor 抽样（线性规划求解器的运行复杂度为 O(n^3)）
    if len(X_train_scaled) > MAX_QR_SAMPLES:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_train_scaled), MAX_QR_SAMPLES, replace=False)
        X_qr, y_qr = X_train_scaled[idx], y_train[idx]
    else:
        X_qr, y_qr = X_train_scaled, y_train

    model_lo = QuantileRegressor(quantile=alpha, alpha=0.01, solver="highs")
    model_hi = QuantileRegressor(quantile=1 - alpha, alpha=0.01, solver="highs")
    model_lo.fit(X_qr, y_qr)
    model_hi.fit(X_qr, y_qr)

    # 计算校准集上的 CQR 非一致性分数
    q_lower_cal = model_lo.predict(X_cal_scaled)
    q_upper_cal = model_hi.predict(X_cal_scaled)
    scores = np.maximum(q_lower_cal - y_cal, y_cal - q_upper_cal)

    cal_adj = conformal_quantile(scores, coverage)

    return {"model_lo": model_lo, "model_hi": model_hi, "scaler": scaler, "cal_adj": cal_adj}


# %% tags=[]
def predict_cqr(state, X):
    """生成经过校准的 CQR 预测区间。

    返回 (y_pred, lower, upper)。
    """
    X_scaled = state["scaler"].transform(X)
    q_lower = state["model_lo"].predict(X_scaled)
    q_upper = state["model_hi"].predict(X_scaled)
    y_pred = (q_lower + q_upper) / 2
    return y_pred, q_lower - state["cal_adj"], q_upper + state["cal_adj"]


# %% [markdown] tags=[]
# <a id="adaptive-conformal-inference-aci"></a>
#
# ## 自适应保形推断（ACI）
#
# 标准 conformal prediction 假设数据可交换，但当数据分布随时间变化时（例如金融市场），该假设就不成立。ACI 通过**在线更新**失覆盖率来应对这一问题：
#
# $$\hat{\alpha}_{t+1} = \hat{\alpha}_t + \gamma \cdot (\alpha_{\text{target}} - \mathbf{1}\{y_t \notin C_t\})$$
#
# 其中，$\gamma$ 控制适应速度：步长越大，越快跟踪分布变化，但更新之间的覆盖率也会更嘈杂；$\hat{\alpha}_t$ 是自适应失覆盖率，并被限制在零和一之间以确保区间宽度有限；$\alpha_{\text{target}}$ 是名义失覆盖率，即 `1 - TARGET_COVERAGE`。下方的 `predict_aci_adaptive` 将 $\gamma$ 作为参数，并声明其默认值。
# 若发生未覆盖情况，指示变量取值为 1，因此 $\hat{\alpha}_t$ **会下降**；失覆盖率降低会提高残差分位数，并扩大下一个区间。若成功覆盖，指示变量为 0，$\hat{\alpha}_t$ 会升高，区间则收窄。覆盖不足时加宽，持续过度覆盖时收窄。
#
# ACI 与 split-conformal 使用相同的基础模型和校准分数（通过 `fit_split_conformal` 获得），因此两者仅预测步骤不同。
#
# <a id="what-online-means-on-a-cross-sectional-panel"></a>
#
# ### 在横截面面板数据中，“在线”意味着什么
#
# 上述更新公式针对标量序列定义：观察 $y_t$，再进入 $t+1$。我们的测试集是一个**面板**：每个决策日同时对全部 99 只 ETF 排序，标签则是**21 日前瞻收益**。因此有两条规则约束循环可访问的信息：
#
# 1. **同一个决策日的所有资产共用一个 $\hat{\alpha}_t$。** 我们必须在日期 $d$ 所有 ETF 的结果尚未出现时，对它们全部进行预测。如果在同一日期的不同资产之间更新 alpha，就会让某只 ETF 的实际收益影响相同时间戳下另一只 ETF 的预测区间。
# 2. **结果只有在决策日之后 21 个交易时段才可观测。** 日期 $d$ 所标记的收益，直到 $d + 21$ 才能得知。无论循环看起来多么“在线”，提前反馈结果都会构成前视偏差。
#
# 因此反馈是*延迟的*：在决策日 $d_i$，我们使用当前 alpha 构造区间，然后仅根据日期 $d_{i-21}$ 的失覆盖率更新 alpha，因为该日期的结果此时才刚刚确定。每个日期算作一轮在线更新；指示变量扩展为该日期的横截面失覆盖率。每折的前 21 个日期都使用目标 alpha，因为此时尚无结果确定。这个预热期是该方法的真实属性，而非实现上的捷径。

# %% tags=[]
def predict_aci_adaptive(
    state,
    X,
    y_true,
    dates,
    coverage=TARGET_COVERAGE,
    gamma=0.01,
    delay_sessions=LABEL_HORIZON_SESSIONS,
):
    """生成带延迟的 ACI 区间，并按时间戳进行在线 alpha 更新。

    使用 fit_split_conformal() 得到的校准分数。每个决策时间戳共用一个 alpha：该时间戳的所有资产均使用结果尚未产生前的同一状态计算区间；只有更早 `delay_sessions` 个时段、且标签已确定的时间戳，才会用于更新 alpha。

    返回 (y_pred, lower, upper, alpha_history)。
    """
    target_alpha = 1 - coverage
    X_scaled = state["scaler"].transform(X)
    y_pred = state["model"].predict(X_scaled)

    lower = np.zeros(len(y_pred))
    upper = np.zeros(len(y_pred))

    decision_dates = np.unique(dates)
    rows_on_date = [np.where(dates == d)[0] for d in decision_dates]

    alpha_t = target_alpha
    alpha_history = [alpha_t]

    for i, rows in enumerate(rows_on_date):
        # 使用当前、结果尚未产生前的 alpha，为整个横截面生成区间。
        q = conformal_quantile(state["cal_scores"], 1 - alpha_t)
        lower[rows] = y_pred[rows] - q
        upper[rows] = y_pred[rows] + q

        # 使用其 21 时段标签今日刚刚确定的决策日期进行反馈更新。
        resolved = i - delay_sessions
        if resolved >= 0:
            r = rows_on_date[resolved]
            miss_rate = float(np.mean((y_true[r] < lower[r]) | (y_true[r] > upper[r])))
            alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - miss_rate), 0.001, 0.999))
        alpha_history.append(alpha_t)

    return y_pred, lower, upper, alpha_history


# %% [markdown] tags=[]
# <a id="run-conformal-evaluation"></a>
#
# ## 运行 Conformal 评估
#
# 我们在各个 walk-forward 折上评估三种方法（SC、CQR、ACI）。每折训练集按 80/20 划分为模型训练子集和校准子集。


# %% tags=[]
def run_conformal_evaluation(features, targets, cv_splits, dates, coverage=TARGET_COVERAGE):
    """在所有 walk-forward 折上评估 SC、CQR 和 ACI。"""
    results = {
        "sc": {"covered": [], "widths": [], "fold_coverage": []},
        "cqr": {"covered": [], "widths": [], "fold_coverage": []},
        "aci": {"covered": [], "widths": [], "fold_coverage": [], "alpha_histories": []},
        # 每项预测的 |realized return| 与 `covered` 在同一遍处理中记录，保证条件覆盖分析与其按构造逐项对齐；若之后从 cv_splits 重新构造，折顺序变化时可能造成不易察觉的错位。
        "vol_proxy": [],
        "fold_stats": [],
    }

    for fold_i, (train_idx, test_idx) in enumerate(cv_splits):
        X_all_train = features[train_idx]
        y_all_train = targets[train_idx]
        X_test = features[test_idx]
        y_test = targets[test_idx]

        # 删除含 NaN 的行
        valid_train = ~np.isnan(X_all_train).any(axis=1) & ~np.isnan(y_all_train)
        valid_test = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test)
        X_all_train, y_all_train = X_all_train[valid_train], y_all_train[valid_train]
        X_test, y_test = X_test[valid_test], y_test[valid_test]

        if len(X_all_train) < 100 or len(X_test) < 20:
            continue

        # 将训练集按 80/20 划分为训练子集和校准子集
        n_train = int(len(X_all_train) * 0.8)
        X_train, X_cal = X_all_train[:n_train], X_all_train[n_train:]
        y_train, y_cal = y_all_train[:n_train], y_all_train[n_train:]

        # Split-Conformal
        sc_state = fit_split_conformal(X_train, y_train, X_cal, y_cal)
        _, sc_lo, sc_hi = predict_split_conformal(sc_state, X_test, coverage=coverage)
        sc_covered = (y_test >= sc_lo) & (y_test <= sc_hi)
        results["sc"]["covered"].extend(sc_covered.tolist())
        results["sc"]["widths"].extend((sc_hi - sc_lo).tolist())
        results["sc"]["fold_coverage"].append(np.mean(sc_covered))

        # CQR
        cqr_state = fit_cqr(X_train, y_train, X_cal, y_cal, coverage=coverage)
        _, cqr_lo, cqr_hi = predict_cqr(cqr_state, X_test)
        cqr_covered = (y_test >= cqr_lo) & (y_test <= cqr_hi)
        results["cqr"]["covered"].extend(cqr_covered.tolist())
        results["cqr"]["widths"].extend((cqr_hi - cqr_lo).tolist())
        results["cqr"]["fold_coverage"].append(np.mean(cqr_covered))

        # ACI（复用 split-conformal 拟合结果）
        fold_dates = dates[test_idx][valid_test]
        aci_state = fit_split_conformal(X_train, y_train, X_cal, y_cal)
        _, aci_lo, aci_hi, alpha_hist = predict_aci_adaptive(
            aci_state, X_test, y_test, fold_dates, coverage=coverage
        )
        aci_covered = (y_test >= aci_lo) & (y_test <= aci_hi)
        results["aci"]["covered"].extend(aci_covered.tolist())
        results["aci"]["widths"].extend((aci_hi - aci_lo).tolist())
        results["aci"]["fold_coverage"].append(np.mean(aci_covered))
        results["aci"]["alpha_histories"].append(alpha_hist)
        results["vol_proxy"].extend(np.abs(y_test).tolist())
        results["fold_stats"].append(
            {
                "fold": fold_i + 1,
                "start": np.datetime_as_string(fold_dates.min(), unit="D"),
                "end": np.datetime_as_string(fold_dates.max(), unit="D"),
                "sc_width_mean": float(np.mean(sc_hi - sc_lo)),
                "cqr_width_mean": float(np.mean(cqr_hi - cqr_lo)),
                "aci_width_mean": float(np.mean(aci_hi - aci_lo)),
            }
        )

        print(
            f"Fold {fold_i + 1}: SC={np.mean(sc_covered):.1%}, "
            f"CQR={np.mean(cqr_covered):.1%}, ACI={np.mean(aci_covered):.1%}"
        )

    return results


# %% [markdown] tags=[]
# 拟合结果会缓存，使重新打开 notebook 时无需在每一折重新拟合三种 conformal 方法。缓存依据决定了这种做法究竟是便利还是隐患。若只检查文件是否存在，那么只要修改下方任意代码，页面仍会显示旧运行数值，而新源码却不会触发下游检查：provenance 标记只会确认 `.py` 与 `.ipynb` 相对应；修改并重新运行后，二者都会是当前版本。因此，缓存中会记录 notebook 源码、两个输入文件、精确的清理后数组，以及所有会影响拟合结果的设置的签名；签名不匹配时会重新运行。


# %% tags=[]
CACHE_SIGNATURE = notebook_cache_signature(
    get_chapter_dir(11) / "06_conformal_prediction.py",
    inputs={
        "features_file": file_sha256(FEATURES_PATH),
        "labels_file": file_sha256(LABELS_PATH),
        "features_array": array_sha256(features_array),
        "target_array": array_sha256(target_array),
        "dates": array_sha256(dates_np),
        "cv_splits": array_sha256(
            np.concatenate([np.concatenate([tr, [-1], te, [-2]]) for tr, te in cv_splits]).astype(
                np.int64
            )
        ),
    },
    settings={
        "seed": SEED,
        "ridge_alpha": RIDGE_ALPHA,
        "target_coverage": TARGET_COVERAGE,
        "max_qr_samples": MAX_QR_SAMPLES,
        # 上述源码摘要仅覆盖本 notebook，不包含其导入的模块。因此，如果共用的排名选择方法或估计器发生变化，缓存签名仍会保持不变，页面上会留下旧运行结果。
        "conformal_quantile_source": hashlib.sha256(
            inspect.getsource(conformal_quantile).encode()
        ).hexdigest(),
        "splitter_source": hashlib.sha256(
            inspect.getsource(generate_cv_splits).encode()
        ).hexdigest(),
        "versions": {
            "numpy": np.__version__,
            "polars": pl.__version__,
            "scikit_learn": sklearn.__version__,
        },
    },
)


# %% tags=[]
def _cache_is_usable(cached: dict) -> tuple[bool, str]:
    """检查加载的缓存是否由当前代码针对这些输入和规模生成。"""
    if cached.get("cache_signature") != CACHE_SIGNATURE:
        return False, "the notebook source, its inputs or its settings changed"
    if len(cached.get("fold_stats", [])) < len(cv_splits):
        return False, "it holds fewer folds than this run evaluates"
    return True, ""


NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()
if not NEED_TRAINING:
    conformal_results = joblib.load(RESULTS_PATH)
    usable, reason = _cache_is_usable(conformal_results)
    if not usable:
        print(f"Refitting: cached results at {display_path(RESULTS_PATH)} are stale - {reason}.")
        NEED_TRAINING = True

if NEED_TRAINING:
    conformal_results = run_conformal_evaluation(
        features_array, target_array, cv_splits, dates_np, coverage=TARGET_COVERAGE
    )
    conformal_results["cache_signature"] = CACHE_SIGNATURE

# %% [markdown] tags=[]
# <a id="calibration-analysis"></a>
#
# ## 校准分析
#
# 校准良好的 conformal 预测器，其实际覆盖率应接近目标值。我们跨各折比较这三种方法。


# %% tags=[]
def compute_calibration_metrics(results: dict) -> pl.DataFrame:
    """计算各方法的校准指标。"""
    rows = []
    for method in ["sc", "cqr", "aci"]:
        data = results[method]
        if not data["covered"]:
            continue
        actual = np.mean(data["covered"])
        fold_coverages = data["fold_coverage"]
        rows.append(
            {
                "method": {"sc": "Split-Conformal", "cqr": "CQR", "aci": "ACI"}[method],
                "actual_coverage": actual,
                # 与配置的目标值比较，而非固定使用 0.9：否则以其他覆盖率水平运行时，会错误地报告其与 90% 之间的差距。
                "coverage_gap": actual - TARGET_COVERAGE,
                "mean_width": np.mean(data["widths"]),
                "std_width": np.std(data["widths"]),
                "fold_std": np.std(fold_coverages),
                "n_folds": len(fold_coverages),
                "n_predictions": len(data["covered"]),
            }
        )
    return pl.DataFrame(rows)


calibration_metrics = compute_calibration_metrics(conformal_results)

# %% [markdown] tags=[]
# <a id="calibration-metrics-at-the-target-coverage-level"></a>
#
# ### 目标覆盖率下的校准指标

# %% tags=[]
calibration_metrics

# %% [markdown] tags=[]
# **如何解读此表。** 四列分别回答不同问题，三种方法在这四项指标上的表现并非都遵循同一排序。
#
# `coverage_gap` 是实际覆盖率与目标值之间的差距。可交换性假设遭到违反时，预期方向就是覆盖不足：在非平稳收益上进行 walk-forward 评估，恰好违背了边际覆盖保证所需、但未能满足的假设。
#
# `mean_width` 表示达到目标覆盖率所需的平均区间宽度。Split conformal 为每折设定统一宽度，因此无论某条观测的不确定性是否需要这么宽的区间，它都要支付相同代价。CQR 针对每条观测单独确定宽度，因此可以以更低代价获得覆盖率。ACI 则根据前几个日期的实际情况，在每个决策日为整个横截面调整一个统一宽度。
#
# `std_width` 表示方法允许区间宽度变化多少，`fold_std` 表示覆盖率在各折之间有多稳定。这体现了两者之间的权衡：区间宽度保持恒定的方法没有调整空间来吸收市场状态变化，因此会由覆盖率发生变化来承担影响。
#
# 按构造，ACI 的反馈始终滞后 21 个交易时段，因为标签只有这时才会确定。它只能追踪速度慢于标签期限的漂移，调整步长无法消除这一限制；这是交易问题本身的时滞，而非方法的缺陷。
#
# 在相信这三项边际覆盖率之前，应先查看下方的条件覆盖率表。它揭示的问题比三种方法之间的差异更重要。


# %% tags=["results"]
_cal = {row["method"]: row for row in calibration_metrics.iter_rows(named=True)}
_closest = min(_cal.values(), key=lambda r: abs(r["coverage_gap"]))["method"]
_steadiest = min(_cal.values(), key=lambda r: r["fold_std"])["method"]
_widest = max(_cal.values(), key=lambda r: r["mean_width"])["method"]
_cqr, _sc = _cal["CQR"], _cal["Split-Conformal"]
_lines = [
    f"- Closest to the {TARGET_COVERAGE:.0%} target on pooled coverage: **{_closest}**",
    f"- Steadiest coverage from fold to fold: **{_steadiest}**",
    f"- Widest intervals on average: **{_widest}**",
]
if _closest == _steadiest == _widest:
    _lines.append(
        f"- All three are **{_closest}**, which is the trade in one method: it holds "
        "coverage nearest and steadiest by keeping its intervals open."
    )
_covers_more = _cqr["actual_coverage"] > _sc["actual_coverage"]
_is_narrower = _cqr["mean_width"] < _sc["mean_width"]
_verdict = {
    (True, True): "Higher coverage and narrower intervals at once, which is what setting "
    "the width per observation can buy.",
    (True, False): "Higher coverage, but paid for in width, so on this run the per-"
    "observation width is not free.",
    (False, True): "Narrower intervals, but at lower coverage, so on this run the "
    "adaptivity trades coverage away rather than buying it.",
    (False, False): "Lower coverage and wider intervals, so on this run the per-"
    "observation width bought nothing.",
}[(_covers_more, _is_narrower)]
_lines.append(
    f"- CQR reaches {_cqr['actual_coverage']:.1%} coverage at mean width "
    f"{_cqr['mean_width']:.3f}, against split conformal's {_sc['actual_coverage']:.1%} at "
    f"{_sc['mean_width']:.3f}. {_verdict}"
)
display(Markdown("\n".join(_lines)))

# %% [markdown] tags=[]
# <a id="calibration-and-rolling-coverage-figure"></a>
#
# ## 校准和滚动覆盖率图
#
# 图中有两个面板：各方法汇总后的覆盖率与目标水平的比较，以及同三种方法逐折的覆盖率。

# %% tags=[]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 面板 (a)：校准柱状图
methods = calibration_metrics["method"].to_list()
coverages = calibration_metrics["actual_coverage"].to_list()
colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

ax = axes[0]
bars = ax.bar(methods, coverages, color=colors, width=0.5, edgecolor="white")
ax.axhline(
    y=TARGET_COVERAGE,
    color="gray",
    linestyle="--",
    linewidth=1,
    label=f"Target ({TARGET_COVERAGE:.0%})",
)
ax.set_ylabel("Actual Coverage")
ax.set_ylim(0.8, 1.0)
ax.set_title("Pooled coverage by method")
# 图例放在任一底角时都会与柱形重叠，难以阅读。
ax.legend(loc="upper left")

for bar, cov in zip(bars, coverages, strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, cov + 0.003, f"{cov:.1%}", ha="center", fontsize=9)

# 面板 (b)：逐折滚动覆盖率
ax = axes[1]
linestyles = ["-", "--", "-."]
for (method, label, color), ls in zip(
    [
        ("sc", "Split-Conformal", colors[0]),
        ("cqr", "CQR", colors[1]),
        ("aci", "ACI", colors[2]),
    ],
    linestyles,
    strict=True,
):
    fold_cov = conformal_results[method]["fold_coverage"]
    ax.plot(
        range(1, len(fold_cov) + 1),
        fold_cov,
        "o",
        label=label,
        color=color,
        markersize=4,
        linestyle=ls,
    )

ax.axhline(y=TARGET_COVERAGE, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Fold")
ax.set_ylabel("Coverage")
ax.set_ylim(0.5, 1.0)
ax.set_title("Coverage by fold")
ax.legend(loc="lower right", fontsize=8)

fig.suptitle("Conformal coverage against the target, pooled and by fold")
show_with_alt(
    fig,
    "Two panels. Left: pooled coverage as a bar per method, labelled with its value, "
    "against a dashed line at the target level. Right: coverage per walk-forward fold "
    "for the same three methods, against the same target line.",
)

# %% [markdown] tags=[]
# <a id="multi-level-calibration"></a>
#
# ## 多水平校准
#
# 对 `target_levels` 中均匀分布于 0 到 1 区间的九个目标水平，我们绘制目标水平与实际水平之间的关系。校准良好的方法应沿对角线分布。

# %% tags=[]
target_levels = np.arange(0.1, 1.0, 0.1)
empirical_coverage = {lvl: [] for lvl in target_levels}

for train_idx, test_idx in cv_splits:
    X_tr_all, y_tr_all = features_array[train_idx], target_array[train_idx]
    X_te, y_te = features_array[test_idx], target_array[test_idx]
    valid_tr = ~np.isnan(X_tr_all).any(axis=1) & ~np.isnan(y_tr_all)
    valid_te = ~np.isnan(X_te).any(axis=1) & ~np.isnan(y_te)
    X_tr_all, y_tr_all = X_tr_all[valid_tr], y_tr_all[valid_tr]
    X_te, y_te = X_te[valid_te], y_te[valid_te]
    if len(X_tr_all) < 100 or len(X_te) < 20:
        continue
    n_tr = int(len(X_tr_all) * 0.8)
    sc_state = fit_split_conformal(
        X_tr_all[:n_tr], y_tr_all[:n_tr], X_tr_all[n_tr:], y_tr_all[n_tr:]
    )
    for lvl in target_levels:
        _, lo, hi = predict_split_conformal(sc_state, X_te, coverage=lvl)
        empirical_coverage[lvl].append(((y_te >= lo) & (y_te <= hi)).mean())

mean_emp = [np.mean(empirical_coverage[lvl]) for lvl in target_levels]

# %% [markdown] tags=[]
# 将多水平校准曲线保存到磁盘，供下游分析读取，避免重新运行 walk-forward 扫描。

# %% tags=[]
CALIB_OUTPUT_PATH = get_output_dir(11, "06_conformal_prediction") / "calibration.parquet"
pl.DataFrame(
    {
        "target_coverage": np.asarray(target_levels, dtype=float),
        "empirical_coverage": np.asarray(mean_emp, dtype=float),
    }
).write_parquet(CALIB_OUTPUT_PATH)
print(f"Saved calibration curve to {display_path(CALIB_OUTPUT_PATH)}")

# %% tags=[]
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], ls="--", color="grey", label="Perfect calibration")
ax.plot(target_levels, mean_emp, "o-", markersize=6, lw=2, label="Split-Conformal")
ax.set_xlabel("Target Coverage Level")
ax.set_ylabel("Empirical Coverage")
ax.set_title("Empirical against target coverage, across nine levels")
ax.legend()
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
show_with_alt(
    fig,
    "Empirical coverage against the requested target level for split conformal, over "
    "nine levels, drawn against the diagonal of perfect calibration.",
)

# %% [markdown] tags=[]
# **解读要点。** 点位于对角线上方表示覆盖较为保守，区间比目标水平要求的更宽；点位于下方则表示覆盖不足。这里的曲线位于对角线下方，而非线上或上方，这是预期结果：有限样本保证假设可交换性，而对非平稳收益进行 walk-forward 评估会违反这一假设。CQR 和 ACI 用于应对此类违反；它们的代价体现在上方表格中。

# %% [markdown] tags=[]
# <a id="aci-adaptation-dynamics"></a>
#
# ## ACI 的自适应过程
#
# ACI 会在每个决策日调整一次 $\alpha_t$，但必须等 21 个交易时段前的标签确定后才能更新。如果当时的区间覆盖不足，$\alpha_t$ 会**下降**，使残差分位数上升、后续区间变宽。如果覆盖过度，$\alpha_t$ 则会上升，区间随之收窄。因此，下方轨迹反映了滞后 21 个交易时段的覆盖情况；这就是该方法实际能够利用的信息。

# %% tags=[]
# 显示最后一折的 ACI alpha 历史
if conformal_results["aci"]["alpha_histories"]:
    last_alpha = conformal_results["aci"]["alpha_histories"][-1]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(last_alpha, linewidth=0.8, color=COLORS["copper"])
    target_alpha = 1 - TARGET_COVERAGE
    ax.axhline(
        y=target_alpha,
        color="gray",
        linestyle="--",
        label=f"Target alpha ({target_alpha:.2f})",
    )
    ax.set_xlabel("Decision date (index within fold)")
    ax.set_ylabel("Alpha (miscoverage rate)")
    ax.set_title("Adaptive alpha across one fold's decision dates")
    ax.legend()
    show_with_alt(
        fig,
        "The ACI miscoverage rate alpha over the decision dates of the most recent fold, "
        "against a dashed line at the target miscoverage rate.",
    )

    print(f"Alpha range: [{min(last_alpha):.4f}, {max(last_alpha):.4f}]")
    print(f"Mean alpha: {np.mean(last_alpha):.4f} (target: {target_alpha:.2f})")

# %% [markdown] tags=[]
# **解读要点。** 仅当标签已确定的日期覆盖过度时，轨迹才会上升；仅当覆盖不足过多时，轨迹才会下降。因此，它记录了该折实际覆盖率随时间的变化，并滞后了标签期限。轨迹的水平和变化方向含义不同。Alpha 会稳定在一个位置，使其对应的校准分位数能够达到目标失覆盖率；该位置不一定等于名义 alpha。若轨迹离开目标线后一直偏离，说明汇总校准分数需要这么大的调整才能达到预定覆盖率，而非区间仍持续失覆盖。

# %% [markdown] tags=[]
# <a id="interval-width-comparison"></a>
#
# ## 比较区间宽度
#
# CQR 应生成**自适应**区间（高波动时期更宽，平静时期更窄），而 split-conformal 生成固定宽度的区间。

# %% tags=[]
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for ax, (method, label, color) in zip(
    axes,
    [
        ("sc", "Split-Conformal", COLORS["blue"]),
        ("cqr", "CQR", COLORS["amber"]),
        ("aci", "ACI", COLORS["copper"]),
    ],
    strict=True,
):
    widths = conformal_results[method]["widths"]
    edges = np.linspace(min(widths), max(widths), 31)
    ax.hist(widths, bins=edges, color=color, alpha=0.7, edgecolor="white")
    ax.axvline(np.mean(widths), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Interval Width")
    # 平均宽度和离散程度已在上方宽度表及下方虚线中体现；若标题重复列出这些数值，读者还得与图表核对。
    ax.set_title(label)

axes[0].set_ylabel("Frequency")
fig.suptitle("Interval width distribution by method")
show_with_alt(
    fig,
    "Three histograms of prediction-interval width, one per method, on a shared "
    "vertical scale but each on its own width axis, each with a dashed line at its own "
    "mean width.",
)

# %% [markdown] tags=[]
# **解读要点。** Split conformal 为每折固定一个宽度，因此图中仅出现少数几个尖峰，分布变化仅来自折间差异。CQR 和 ACI 则为每条观测设定区间宽度，因此数据会连续展开。三个面板的宽度轴并不共用；应比较各面板的形状，并通过上方宽度表读取具体数值。

# %% [markdown] tags=[]
# <a id="figure-interval-width-dynamics-with-vix-overlay"></a>
#
# ## 图：叠加 VIX 的区间宽度变化
#
# CQR 的主要优势是区间宽度具有自适应性。我们比较随时间变化的折级平均区间宽度，并叠加 VIX 以展示压力时期区间如何加宽。

# %% tags=[]
# 将绘图放在同一个单元内：如果稍后再生成双坐标轴，inline 后端会先输出不完整图形。
fold_stats = conformal_results.get("fold_stats", [])
if fold_stats:
    width_df = pl.DataFrame(fold_stats).sort("fold")
    plot_dates = pd.to_datetime(width_df["end"].to_list())
    sc_width_bps = width_df["sc_width_mean"].to_numpy() * 1e4
    cqr_width_bps = width_df["cqr_width_mean"].to_numpy() * 1e4

    fig, ax1 = plt.subplots(figsize=(11, 5))
    # 每折都绘制两条序列。以前 split conformal 只绘制跨折总均值对应的一条水平线，但要检验的恰是它是否保持稳定；原图无法显示这一点，读者只能相信图注的说法。
    ax1.plot(
        plot_dates, cqr_width_bps, "o-", color=COLORS["amber"], lw=2, label="CQR width (fold mean)"
    )
    ax1.plot(
        plot_dates,
        sc_width_bps,
        "s-",
        color=COLORS["blue"],
        lw=1.5,
        label="Split-conformal width (fold mean)",
    )
    ax1.set_xlabel("Fold End Date")
    ax1.set_ylabel("Interval Width (bps)")

    # 获取 VIX 叠加数据（如果 FRED 不可用，则退回使用 |return| 代理指标）。
    vol_label = "VIX"
    try:
        vix_df = load_macro(series=["vixcls"]).filter(pl.col("vixcls").is_not_null())
        vix_close = vix_df.to_pandas().set_index("timestamp")["vixcls"]
        vix_close.index = pd.to_datetime(vix_close.index).tz_localize(None)
        if vix_close.empty:
            raise ValueError("no VIX observations in FRED macro panel")
        vol_series = vix_close.reindex(plot_dates, method="ffill")
    except Exception as exc:
        proxy = (
            df.group_by("timestamp")
            .agg(pl.col(TARGET_COL).abs().mean().alias("vol_proxy"))
            .sort("timestamp")
            .to_pandas()
            .set_index("timestamp")["vol_proxy"]
        )
        proxy.index = pd.to_datetime(proxy.index).tz_localize(None)
        vol_series = proxy.reindex(plot_dates, method="ffill")
        vol_label = "Volatility Proxy"
        print(f"VIX unavailable ({exc}); using |return| volatility proxy.")

    # 在双坐标轴上叠加 VIX，并完成绘图。
    ax2 = ax1.twinx()
    ax2.plot(
        plot_dates, vol_series.values, color=COLORS["neutral"], lw=1.6, alpha=0.75, label=vol_label
    )
    high_vol = vol_series >= vol_series.quantile(0.75)
    ax2.fill_between(
        plot_dates,
        0,
        vol_series.values,
        where=high_vol.values,
        color=COLORS["neutral"],
        alpha=0.12,
        step="mid",
    )
    ax2.set_ylabel(vol_label)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)

    ax1.set_title("Fold-to-fold interval width against the volatility overlay")
    show_with_alt(
        fig,
        "Fold-mean interval width for CQR and for split conformal against fold end date "
        "on the left axis, with a volatility series on a right axis and its top quartile "
        "shaded.",
    )

# %% [markdown] tags=[]
# **解读要点。** CQR 为每条观测单独确定宽度，因此折级均值可随波动指标变化；split conformal 则根据同一 Ridge 模型的校准残差，为每折固定一个宽度，所以其曲线变化空间较小。该图用于观察两条曲线是否按文字所述的方向分离。区间宽度随波动率上升，才使区间可用于确定仓位规模；若宽度不随之变化，就可能出现边际覆盖率看似正常、但在关键时期区间失效的情况。

# %% [markdown] tags=[]
# <a id="conditional-coverage-volatility-stratification"></a>
#
# ## 条件覆盖率：按波动率分层
#
# 边际覆盖率可能会掩盖条件性的失败。如果波动时期的区间过窄，模型偏偏会在不确定性最重要时覆盖不足。我们按实际波动率（|return|）三分位分层，并检查每层的覆盖率。

# %% tags=[]
# `|return|` 在折循环内记录，因此与 `covered` 逐行对齐。
vol_arr = np.array(conformal_results["vol_proxy"])
n_covered = len(conformal_results["sc"]["covered"])
assert len(vol_arr) == n_covered, (
    f"vol_proxy ({len(vol_arr):,}) and covered ({n_covered:,}) disagree, so the two were "
    "not recorded in the same pass over the folds. The cache signature above should have "
    f"caught that; if this fires, delete {display_path(RESULTS_PATH)} and re-run."
)

# %% tags=[]
tercile_edges = np.quantile(vol_arr, [1 / 3, 2 / 3])
tercile = np.digitize(vol_arr, tercile_edges)  # 0=低，1=中，2=高

rows = []
for method in ["sc", "cqr", "aci"]:
    cov_arr = np.array(conformal_results[method]["covered"])
    label = {"sc": "Split-Conformal", "cqr": "CQR", "aci": "ACI"}[method]
    row = {"Method": label, "Marginal": f"{cov_arr.mean():.1%}"}
    for t, name in enumerate(["Low", "Mid", "High"]):
        mask = tercile == t
        row[name] = f"{cov_arr[mask].mean():.1%}" if mask.sum() > 0 else "N/A"
    rows.append(row)

print("Coverage by volatility tercile (|return| proxy):\n")
tercile_table = pl.DataFrame(rows)
tercile_table

# %% [markdown] tags=[]
# **解读**：这是本 notebook 中最重要的表格，它推翻了对边际数值的乐观解读。
#
# 每种方法的边际覆盖率都接近目标值。但按三分位拆分后，三者在同一位置都出现了问题：在两个较平静的三分位中几乎完全覆盖，在高波动三分位中则严重不足。因此，边际数值反映的是“不重要时期过度覆盖”与“风险最重时期覆盖不足”的平均，而非各三分位之间的折中。
#
# 自适应方法缩小了覆盖缺口，却未能将其消除。与 split conformal 相比，CQR 的分位数模型和 ACI 的在线反馈都改善了高波动三分位中的覆盖率，但代价是其他时期的区间变宽；而在高波动时期，三种方法都未能达到目标覆盖率。原因相同：三者都依据汇总了不同状态的校准集进行修正，因此波动飙升时的预测区间主要受校准样本中占多数的平静日期决定。
#
# 第 11.5 节将此情况列为警示信号之一：波动飙升时覆盖率远低于目标，说明校准分布已经过时，或分层不充分。建议采用**按市场状态进行条件校准**：根据事前可知的市场状态对校准分数分组，并在各组内分别计算修正值。
#
# 对第 19 章而言，这一结论有直接影响且令人不安：按区间宽度缩放仓位的策略，会在区间最不诚实时依赖它的诚实度。若据此类区间确定仓位，那么在真实不确定性最高的高波动状态下，策略反而会持有最大的相对仓位。
#
# **方法说明**：`|return|` 是较粗糙的市场状态代理指标，且存在信息污染：它由区间试图覆盖的实际结果构成，因此最高三分位在构造上会部分筛选出较大的残差。这里使用它是因为无需额外数据。生产诊断应按决策时已知的*事前*状态分层（例如历史实现波动率、VIX 水平）。这一问题的方向不受该限制影响，但具体数值会受影响。

# %% tags=[]
# 保存结果
if NEED_TRAINING:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(conformal_results, RESULTS_PATH)
    print(f"Saved results to {display_path(RESULTS_PATH)}")

# %% [markdown] tags=[]
# <a id="bridge-to-position-sizing"></a>
#
# ## 衔接仓位规模
#
# Conformal 区间可直接映射到仓位规模：区间越宽表示不确定性越高，因此仓位应更小。这一简单反向关系预览了第 19 章将完整介绍的框架。

# %% tags=[]
# 使用最后一折的 CQR 区间，按区间宽度反向确定仓位
cqr_widths = np.array(conformal_results["cqr"]["widths"])
# 避免除以零，并将宽度中位数作为参照
median_width = np.median(cqr_widths)
position_weight = median_width / np.maximum(cqr_widths, 1e-10)
position_weight = np.clip(position_weight, 0, 3)  # 上限设为中位数宽度对应权重的 3 倍

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(cqr_widths * 1e4, position_weight, alpha=0.1, s=5)
ax.set_xlabel("CQR Interval Width (bps)")
ax.set_ylabel("Relative Position Weight")
ax.set_title("Inverse-width position weight against CQR interval width")
ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1, label="Baseline weight")
ax.legend()
show_with_alt(
    fig,
    "Scatter of relative position weight against CQR interval width in basis points, "
    "with a dashed line at the baseline weight of one.",
)

# %% [markdown] tags=[]
# 权重等于区间宽度中位数除以该观测自身的区间宽度，并设置上限，避免区间过窄的预测产生无限大仓位：图左侧的平坦区段就是上限生效的位置。区间较窄时仓位较大，区间较宽时则减少敞口。第 19 章将把这一方法与波动率预测和相关性估计结合起来，用于完整的投资组合构建。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **Split-conformal** 只需少量假设即可提供有效覆盖，且实现简单：拟合模型，在留出的校准集上计算残差，并将相应分位数作为区间半宽。它只要求校准集和测试集可交换，比高斯分布假设更弱。
#
# 2. **CQR** 会生成自适应区间，在高波动时期加宽，因此更适合按不确定性确定仓位规模（第 19 章）。其代价是需要拟合两个分位数回归模型，计算量高于拟合一个模型。
#
# 3. **ACI** 通过在线更新失覆盖率 $\hat{\alpha}_t$ 应对分布漂移；这里的“在线”必须遵守交易问题允许的信息范围。对于面板数据，同一决策时间戳的所有资产共用一个 $\hat{\alpha}_t$，而反馈要等标签确定后才能使用（此处为 21 个交易时段）。这是根据区间生成时可用信息得出的规则：在同一时间戳上，尚无资产的结果可知，而 21 时段期限的标签要等三周后才会产生。若逐行更新，就会用一只 ETF 的实际收益生成另一只 ETF 的区间，使覆盖率依赖于该方法当时并不具备的信息。
#
# 4. 三种方法的边际覆盖率都接近目标值，但也都存在覆盖不足，因为 walk-forward 评估破坏了边际保证所需的可交换性。**此处最不值得关注的正是边际数值。** 按波动率三分位分层后，每种方法在平静日期几乎全部覆盖，在高波动日期却严重漏报。方法可能达到边际目标，却仍会在区间宽度决定仓位的市场状态下以同一方向失效。应始终检查分层覆盖率；解决方法是按市场状态条件校准，而非更换另一种 conformal 变体。
#
# 5. **与投资组合构建的联系**：通过区间宽度的反向关系，预测区间可直接映射为仓位规模。区间越宽 → 仓位越小 → 模型不确定时自动降低风险。第 19 章会将此方法与波动率预测结合起来，实现完整的 Kelly 式仓位配置。还需牢记第 4 点：该规则会继承条件覆盖缺口，因此恰好在仓位规模最重要时最不可靠。
#
# **下一步**：`07_case_study_insights` 比较九个案例研究中的线性模型表现。
# **书中内容**：第 11.5 节讨论 conformal prediction 理论及其实践部署。
