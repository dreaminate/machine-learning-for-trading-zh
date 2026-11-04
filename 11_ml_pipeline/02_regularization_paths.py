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
# <a id="regularized-regression-for-return-prediction"></a>
#
# # 用正则化回归预测收益
#
# **第 11 章 | 第 11.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 比较 OLS、Ridge（L2）、LASSO（L1）和 Elastic Net 回归对 ETF 范围内 21 日前瞻收益的预测效果。所有模型都使用相同的 walk-forward 折；折由 `setup.yaml` 统一定义，再通过 `generate_cv_splits` 加载，从而确保模型差异来自惩罚项，而非数据切分。
#
# **学习目标**
#
# - 理解正则化回归中的偏差-方差权衡
# - 使用真实金融特征比较 Ridge、LASSO 和 Elastic Net
# - 分析正则化路径和 LASSO 特征选择
# - 使用信息系数（IC）评估预测表现
#
# **书中对应内容**
#
# 第 11.2 节（“正则化回归”）。下一个 notebook `03_logistic_classification` 将使用相同的正则化工具处理方向预测任务；`04_nested_cv_hpo` 则会将 alpha 扫描扩展到嵌套交叉验证。
#
# **预备知识**
#
# - 熟悉 OLS 和偏差-方差权衡。
# - 了解 L1、L2 和 Elastic Net 惩罚项的基本概念。
# - ETF 案例的特征文件 `case_studies/etfs/features/financial.parquet`
#   （第 8 章）和标签文件 `case_studies/etfs/labels/fwd_ret_21d.parquet`（第 7 章）。
#
# **后续章节**：第 12 章（梯度提升），第 16 至 17 章（回测与投资组合）。

# %% [markdown] tags=[]
# <a id="setup"></a>
#
# ## 配置

# %% tags=[]
"""正则化回归预测收益：通过 walk-forward CV 比较 Ridge、LASSO 和 Elastic Net。"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap
from scipy.stats import spearmanr
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
    SGDRegressor,
    lasso_path,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from utils.cv_splits import generate_cv_splits
from utils.modeling import cross_sectional_ic_mean
from utils.paths import get_case_study_dir, get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
RETRAIN = False

# %% tags=[]
RANDOM_SEED = SEED
set_global_seeds(SEED)

# %% [markdown] tags=[]
# <a id="load-features-and-labels"></a>
#
# ## 加载特征和标签
#
# 我们加载第 8 章预先计算的 ETF 特征，以及第 7 章的 21 日前瞻收益标签。没有合成数据兜底；若文件缺失，请先运行上游 notebook。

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
# <a id="walk-forward-cross-validation-setup"></a>
#
# ## 设置 Walk-Forward 交叉验证
#
# 我们通过 `generate_cv_splits` 从 `setup.yaml` 加载标准 walk-forward 切分：滚动的训练/验证窗口之间带有清理间隔。这保证了第 11 章所有 notebook 和案例研究使用一致的切分方式。

# %% tags=[]
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

features_array = df.select(FEATURE_COLS).to_numpy()
target_array = df[TARGET_COL].to_numpy()
dates_np = df["timestamp"].to_numpy()
symbols_np = df[ASSET_COL].to_numpy()

cv_splits = []
for s in splits:
    tr_start, tr_end = np.datetime64(s["train_start"]), np.datetime64(s["train_end"])
    te_start, te_end = np.datetime64(s["val_start"]), np.datetime64(s["val_end"])
    train_idx = np.where((dates_np >= tr_start) & (dates_np <= tr_end))[0]
    test_idx = np.where((dates_np >= te_start) & (dates_np <= te_end))[0]
    if len(train_idx) > 0 and len(test_idx) > 0:
        cv_splits.append((train_idx, test_idx))

train_sizes = [len(tr) for tr, _ in cv_splits]
test_sizes = [len(te) for _, te in cv_splits]
if cv_splits:
    print(
        f"{len(cv_splits)} walk-forward folds - train size "
        f"{min(train_sizes):,}–{max(train_sizes):,}, test size "
        f"{min(test_sizes):,}–{max(test_sizes):,}"
    )
else:
    print("0 walk-forward folds - every candidate split failed the train/test size gate")

# %% [markdown] tags=[]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# 下文所有模型均用相同方法评分：在每个验证日期对横截面排序，再将该排序与实际前瞻收益相关联，并对相关性有定义的日期求平均。有两种日期无法评分：报价标的少于最小横截面要求的日期不会参与评分；模型对所有标的给出相同预测的日期不存在可相关的排序，因此 Spearman 系数未定义。强正则化正会导致后一种情况：alpha 足够高时，所有系数均为零，模型对每个观测都给出相同预测值。
#
# `utils.modeling.cross_sectional_ic_mean` 是共用实现。值得注意的是，必须删除这些无法评分的日期：若序列中残留一个未定义日期，整个序列的平均值都会变成 NaN。


# %% tags=[]
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
) -> dict:
    """计算测试折的横截面平均 IC、RMSE 和 R 平方。"""
    ic = cross_sectional_ic_mean(y_true, y_pred, dates, symbols)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"ic": ic, "rmse": rmse, "r2": r2}


# %% [markdown] tags=[]
# <a id="winsorization"></a>
#
# ### 缩尾处理
#
# 将特征裁剪到第 1 和第 99 百分位数（仅根据训练数据计算），可以限制极端观测对标准化的影响。如果不进行缩尾处理，一个异常值可能会抬高 $\sigma_j$，将其他观测都压缩到接近零。百分位边界只根据训练数据拟合，以避免前视偏差。


# %% tags=[]
def winsorize_train_test(
    X_train: np.ndarray, X_test: np.ndarray, lower: float = 1.0, upper: float = 99.0
) -> tuple[np.ndarray, np.ndarray]:
    """将特征裁剪到训练集百分位范围，以限制异常值影响。"""
    lo = np.percentile(X_train, lower, axis=0)
    hi = np.percentile(X_train, upper, axis=0)
    return np.clip(X_train, lo, hi), np.clip(X_test, lo, hi)


# %% [markdown] tags=[]
# <a id="walk-forward-cross-validation"></a>
#
# ### Walk-Forward 交叉验证
# 执行 walk-forward CV，并在每折内单独进行缩尾处理和标准化。


# %% tags=[]
def cross_validate(
    model_class, model_params: dict
) -> tuple[list[dict], list[np.ndarray], list[dict]]:
    """在预先计算的切分上执行 walk-forward CV。

    每折分别进行预处理：缩尾（采用训练集第 1/99 百分位数）→ 标准化。
    返回各折指标、系数数组，以及 (model, scaler) 配对列表。
    """
    results, coefficients, fold_models = [], [], []

    for i, (train_idx, test_idx) in enumerate(cv_splits):
        X_tr, X_te = features_array[train_idx], features_array[test_idx]
        y_tr, y_te = target_array[train_idx], target_array[test_idx]

        # 先缩尾，再标准化（百分位数仅在训练数据上拟合）
        X_tr, X_te = winsorize_train_test(X_tr, X_te)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = model_class(**model_params)
        model.fit(X_tr_s, y_tr)

        y_pred = model.predict(X_te_s)
        metrics = evaluate_predictions(y_te, y_pred, dates_np[test_idx], symbols_np[test_idx])
        metrics["fold"] = i + 1
        metrics["train_size"] = len(X_tr)
        metrics["test_size"] = len(X_te)
        results.append(metrics)

        if hasattr(model, "coef_"):
            coefficients.append(model.coef_.ravel().copy())
        fold_models.append({"model": model, "scaler": scaler})

    return results, coefficients, fold_models


# %% [markdown] tags=[]
# <a id="model-cache"></a>
#
# ## 模型缓存
#
# 训练结果（包括已拟合的模型和缩放器）会缓存到磁盘。设置 `RETRAIN = True` 可强制重新训练。

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "02_regularization_paths"
RESULTS_PATH = MODELS_DIR / "cv_results.joblib"
NEED_TRAINING = RETRAIN or not RESULTS_PATH.exists()

if not NEED_TRAINING:
    _cached = joblib.load(RESULTS_PATH)
    ols_df = _cached["ols_df"]
    ols_coeffs = _cached["ols_coeffs"]
    ols_models = _cached["ols_models"]
    ridge_all = _cached["ridge_all"]
    ridge_summary = _cached["ridge_summary"]
    best_ridge_alpha = _cached["best_ridge_alpha"]
    RIDGE_ALPHAS = _cached["RIDGE_ALPHAS"]
    lasso_all = _cached["lasso_all"]
    lasso_summary = _cached["lasso_summary"]
    best_lasso_alpha = _cached["best_lasso_alpha"]
    alpha_max = _cached["alpha_max"]
    LASSO_ALPHAS = _cached["LASSO_ALPHAS"]
    en_all = _cached["en_all"]
    en_summary = _cached["en_summary"]
    best_en_key = _cached.get("best_en_key", en_summary.row(0, named=True)["params"])
    path_alphas = _cached["path_alphas"]
    path_coefs = _cached["path_coefs"]
    loss_comparison = _cached.get("loss_comparison")
    del _cached
    print(
        f"  Ridge: {len(ridge_all)} alphas | LASSO: {len(lasso_all)} alphas | EN: {len(en_all)} ratios"
    )
else:
    print("Training models (RETRAIN=True or no cache found)...")

# %% [markdown] tags=[]
# <a id="ols-baseline"></a>
#
# ## OLS 基线
#
# 普通最小二乘回归提供了未正则化的参照点，供下文比较各类惩罚项。它在训练折上最小化平方误差，对系数没有任何约束；当特征如此之多、彼此相关且信号微弱时，这正是过拟合所需要的条件。

# %% tags=[]
if NEED_TRAINING:
    res, coeffs, models = cross_validate(LinearRegression, {})
    ols_df = pl.DataFrame(res)
    ols_coeffs = coeffs
    ols_models = models

# %% tags=[]
print(f"OLS - Mean IC: {ols_df['ic'].mean():.4f} (std: {ols_df['ic'].std():.4f})")
ols_df.select("fold", "ic", "rmse", "r2", "train_size", "test_size")

# %% [markdown] tags=[]
# <a id="ridge-regression-l2"></a>
#
# ## Ridge 回归（L2）
#
# Ridge 将所有系数向零收缩，但不会把其中任何一个精确设为零。我们对 23 个按对数间距排列的 $\alpha$ 值进行扫描，范围从 $10^{-2}$ 到 $10^{9}$，覆盖完整变化过程：从正则化不足（与 OLS 无法区分），经过最优区间，到正则化过强（系数被压到接近零）。

# %% tags=[]
if NEED_TRAINING:
    RIDGE_ALPHAS = np.logspace(-2, 9, 23)
    ridge_all = {}

    for alpha in RIDGE_ALPHAS:
        res, coeffs, models = cross_validate(Ridge, {"alpha": alpha, "random_state": RANDOM_SEED})
        ridge_all[alpha] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
        }

    ridge_summary = pl.DataFrame(
        [
            {"alpha": a, "mean_ic": d["results"]["ic"].mean(), "std_ic": d["results"]["ic"].std()}
            for a, d in ridge_all.items()
        ]
    ).sort("mean_ic", descending=True)

    best_ridge_alpha = ridge_summary.row(0, named=True)["alpha"]

# %% tags=[]
print(
    f"Best Ridge alpha: {best_ridge_alpha:.2f}  IC: {ridge_summary.filter(pl.col('alpha') == best_ridge_alpha)['mean_ic'].item():.4f}"
)
ridge_summary

# %% [markdown] tags=[]
# 解读扫描曲线时应关注它的形状，而不是只看最高点。平坦区间表示惩罚作用很小；曲线上升表示收缩带来的方差降低超过了偏差增加的代价；最右端下降表示系数被压缩过度，模型已无法对观测排序。转折点取决于特征所包含信号的强弱，因此换用新数据集时值得进行如此宽范围的扫描，而非沿用旧数据集的 alpha。

# %% [markdown] tags=[]
# <a id="sample-weighting-recency-via-exponential-decay"></a>
#
# ### 样本加权：通过指数衰减强调近期数据
#
# 第 11.2 节将样本加权作为强调近期数据、而不丢弃较早观测的一种方法。权重按样本时长指数衰减，$w_t = e^{-\lambda(T - t)}$；最新观测的权重为 1，较早观测的权重逐步平滑下降，而不是在某个截止日期突然归零。
#
# 样本时长必须按交易时段而非行数衡量。这是面板数据：每个时段中的每个标的各占一行，因此每个日期约有一百行。若按行数计算时长，权重衰减速度大约会比预期快一百倍，并让同一天报价的两个标的得到不同权重。为此，每行都根据所属交易时段计算样本时长。
#
# 下方将衰减率设为半衰期：经过若干交易时段后，一条观测的权重减为最新观测的一半。有效样本量将该衰减率转化为一个关键量，用来判断这项取舍是否值得：拟合实际上相当于保留了多少行数据。我们使用 Kish 的定义：
#
# $$N_{\text{eff}} = \frac{\bigl(\sum w_t\bigr)^2}{\sum w_t^2}$$
#
# 而非 $\sum w_t$，因为只有这一形式在所有权重乘以同一个常数时保持不变。这一点在此处很重要：拟合前会将权重缩放到均值为 1，因此 $\sum w_t$ 对应的权重向量与拟合所用的向量不同，每次都会报告完整样本量。我们在最后一折上比较有权重和无权重的单次 Ridge 拟合。

# %% tags=[]
if NEED_TRAINING:
    # 使用最后一折进行演示
    tr_last, te_last = cv_splits[-1]
    X_tr_raw, X_te_raw = features_array[tr_last], features_array[te_last]
    X_tr_raw, X_te_raw = winsorize_train_test(X_tr_raw, X_te_raw)
    scaler_sw = StandardScaler()
    X_tr_sw = scaler_sw.fit_transform(X_tr_raw)
    X_te_sw = scaler_sw.transform(X_te_raw)
    y_tr_sw = target_array[tr_last]
    y_te_sw = target_array[te_last]

    # 根据交易时段计算指数近期权重：w_t = exp(-lambda * (T - t))，
    # 因而同一时段内所有标的的行使用相同权重。
    HALF_LIFE_SESSIONS = 252  # 一个交易年；该时间以前的观测权重减半
    n_train_sw = len(y_tr_sw)
    train_dates_sw = dates_np[tr_last]
    train_sessions_sw = np.unique(train_dates_sw)
    age_in_sessions = (len(train_sessions_sw) - 1) - np.searchsorted(
        train_sessions_sw, train_dates_sw
    )
    lam = np.log(2.0) / HALF_LIFE_SESSIONS
    weights = np.exp(-lam * age_in_sessions)
    # 使用 Kish 有效样本量，而非 weights.sum()：下方缩放会将所有权重乘以一个
    # 常数，Kish 结果保持不变，而权重总和则会变成 n_train。
    n_eff_sw = float(weights.sum() ** 2 / (weights**2).sum())
    # 拟合前将权重归一化至均值为 1。sklearn 按 sqrt(w) 缩放行且不会重新归一化，
    # 因此若权重均值远低于 1，alpha 相对于数据项的作用就会增强，下方 IC 差异
    # 衡量的将是这一变化，而非近期加权本身。
    weights = weights * (n_train_sw / weights.sum())

    dates_te_sw = dates_np[te_last]
    symbols_te_sw = symbols_np[te_last]

    # 未加权 Ridge
    ridge_uw = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_SEED)
    ridge_uw.fit(X_tr_sw, y_tr_sw)
    ic_uw = cross_sectional_ic_mean(y_te_sw, ridge_uw.predict(X_te_sw), dates_te_sw, symbols_te_sw)

    # 加权 Ridge
    ridge_w = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_SEED)
    ridge_w.fit(X_tr_sw, y_tr_sw, sample_weight=weights)
    ic_w = cross_sectional_ic_mean(y_te_sw, ridge_w.predict(X_te_sw), dates_te_sw, symbols_te_sw)

    # 保存到缓存
    sample_weight_results = {
        "n_train": n_train_sw,
        "n_sessions": len(train_sessions_sw),
        "half_life": HALF_LIFE_SESSIONS,
        "n_eff": n_eff_sw,
        "ic_uw": ic_uw,
        "ic_w": ic_w,
        # 标明 n_eff 使用的公式。Kish 修正之前写入的缓存也包含其他所有键，但 n_eff
        # 使用权重简单求和计算，因此仅检查键是否存在无法区分两者，旧缓存会被误当成本 notebook 的缓存。
        "n_eff_kind": "kish",
    }

# %% tags=[]
if not NEED_TRAINING:
    sample_weight_results = joblib.load(RESULTS_PATH).get("sample_weight_results", {})
    # 在记录 n_sessions 和 half_life 之前写入的缓存会在下方触发 KeyError。
    # 将此缓存视作不存在，使读者能看到 RETRAIN 提示。
    if (
        not sample_weight_results.keys()
        >= {"n_train", "n_sessions", "half_life", "n_eff", "ic_uw", "ic_w"}
        or sample_weight_results.get("n_eff_kind") != "kish"
    ):
        sample_weight_results = {}

if sample_weight_results:
    print(f"Training rows: {sample_weight_results['n_train']:,}")
    print(f"Training sessions: {sample_weight_results['n_sessions']:,}")
    print(f"Weight half-life: {sample_weight_results['half_life']} sessions")
    print(
        f"Effective sample size: {sample_weight_results['n_eff']:,.0f} rows "
        f"({sample_weight_results['n_eff'] / sample_weight_results['n_train']:.0%} of the fold)"
    )
    print(f"IC unweighted: {sample_weight_results['ic_uw']:.4f}")
    print(f"IC weighted:   {sample_weight_results['ic_w']:.4f}")
else:
    print("Sample weighting results not available - set RETRAIN=True to generate them.")

# %% [markdown] tags=[]
# 比较上方打印的两个 IC。近期加权的假设是：近历史相比远历史更能代表近期未来；有效样本量则显示这项取舍的代价：衰减使模型拟合所剩的有效数据相当于原训练行数的一部分。如果没有收益，模型就白白牺牲了数据。单独一折无法决定这一点——效果会随折和市场状态变化，而且发生结构突变后，近期加权有助于模型及时响应。本单元应关注其机制和样本量代价，而非一个窗口上的差异正负。所有 sklearn 估计器均支持 `sample_weight` 参数，包括 `03_logistic_classification` 中的逻辑回归模型和第 12 章的梯度提升模型。
#
# > **关于唯一性加权的说明**：书中还介绍了用于修正标签重叠问题的 $\bar{H}$-bar 唯一性加权。计算唯一性权重需要第 7 章三重障碍标签中的并发结构；ETF 案例没有采用该标签，而是使用简单的前瞻收益。适用时，各案例的运行 notebook（`06_linear.py`）会采用唯一性加权。

# %% [markdown] tags=[]
# <a id="lasso-regression-l1"></a>
#
# ## LASSO 回归（L1）
#
# LASSO 会将部分系数精确压到零，从而自动进行特征选择。为确定有意义的 alpha 网格，我们先使用第一折训练数据计算 `alpha_max`，即能将所有系数设为零的最小 alpha。高于该值后无需再看，因为所有模型都相当于空模型。之后，网格以对数间距从该值向下延伸到它的一小部分，使模型逐渐接近未惩罚状态。

# %% tags=[]
if NEED_TRAINING:
    # 根据第一折计算 alpha_max
    tr0 = cv_splits[0][0]
    scaler_tmp = StandardScaler()
    X0 = scaler_tmp.fit_transform(features_array[tr0])
    y0 = target_array[tr0]
    alpha_max = float(np.max(np.abs(X0.T @ y0)) / len(y0))
    LASSO_ALPHAS = np.logspace(np.log10(alpha_max), np.log10(0.01 * alpha_max), 10)

    lasso_all = {}
    for alpha in LASSO_ALPHAS:
        res, coeffs, models = cross_validate(
            Lasso, {"alpha": alpha, "random_state": RANDOM_SEED, "max_iter": 5000}
        )
        lasso_all[alpha] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
        }

    lasso_summary = pl.DataFrame(
        [
            {
                "alpha": a,
                "mean_ic": d["results"]["ic"].mean(),
                "std_ic": d["results"]["ic"].std(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum())
                if d["coeffs"].size > 0
                else 0,
            }
            for a, d in lasso_all.items()
        ]
    ).sort("mean_ic", descending=True)

    # 如果某个 alpha 将所有系数都变为零，其评分为 NaN：此时模型不产生任何排序，无法据此选择。
    best_lasso_alpha = lasso_summary.filter(pl.col("mean_ic").is_not_nan()).row(0, named=True)[
        "alpha"
    ]

# %% tags=[]
print(
    f"Best LASSO alpha: {best_lasso_alpha:.6f}  IC: {lasso_summary.filter(pl.col('alpha') == best_lasso_alpha)['mean_ic'].item():.4f}"
)
lasso_summary

# %% [markdown] tags=[]
# LASSO 在将相当一部分特征的系数压至零的同时，达到了与 Ridge 相当的 IC。`n_nonzero` 列展示了稀疏度与表现之间的权衡：特征过少（$\alpha$ 较高）会丢失信号，特征过多（$\alpha$ 较低）则接近 OLS 的过拟合状态。正如正文所述，特征之间相关时 LASSO 的选择并不稳定，因此不同折中保留下来的特征会有所不同。

# %% [markdown] tags=[]
# <a id="lasso-feature-selection-stability"></a>
#
# ### LASSO 特征选择的稳定性
#
# 各折中保留的特征并不相同，二值热图可以揭示这种不稳定性。特征列时有时无，说明特征相关时 LASSO 对训练窗口十分敏感。

# %% tags=[]
best_lasso_coeffs = lasso_all[best_lasso_alpha]["coeffs"]  # (n_folds, n_features)
nonzero_mask = (np.abs(best_lasso_coeffs) > 1e-8).astype(int)

# 仅显示至少在两折中非零的特征（减少输出内容）
fold_count = nonzero_mask.sum(axis=0)
show_mask = fold_count >= 2
mask_subset = nonzero_mask[:, show_mask]
names_subset = [FEATURE_COLS[i] for i in range(len(FEATURE_COLS)) if show_mask[i]]

cmap_binary = ListedColormap(["white", COLORS["blue"]])  # 白色 / 深海军蓝

fig, ax = plt.subplots(figsize=(12, max(4, len(names_subset) * 0.35)))
ax.imshow(mask_subset.T, aspect="auto", cmap=cmap_binary, interpolation="nearest")
ax.set_xticks(range(mask_subset.shape[0]))
ax.set_xticklabels([f"Fold {i + 1}" for i in range(mask_subset.shape[0])])
ax.set_yticks(range(len(names_subset)))
ax.set_yticklabels(names_subset, fontsize=9)
ax.set_title("Features LASSO retains, by fold")

# 在单元之间添加网格线
for i in range(mask_subset.shape[1] + 1):
    ax.axhline(i - 0.5, color="lightgray", lw=0.5)
for j in range(mask_subset.shape[0] + 1):
    ax.axvline(j - 0.5, color="lightgray", lw=0.5)
show_with_alt(
    fig,
    "Grid with one row per feature and one column per fold, filled where LASSO "
    "gave that feature a non-zero coefficient on that fold.",
)

# %% [markdown] tags=[]
# 在所有折中都出现的特征，是 LASSO 较稳健的选择。时有时无的特征则不稳定，其是否入选取决于模型所用的训练窗口。这促使我们考虑 Elastic Net：它会保留相关特征组，而非任意挑选其中一个。

# %% [markdown] tags=[]
# <a id="elastic-net-l1--l2"></a>
#
# ## 弹性网（L1 + L2）
#
# Elastic Net 将两种惩罚结合起来，由 `l1_ratio` 设置组合比例：取值为 1 时等同于 LASSO，取值为 0 时等同于 Ridge。将 alpha 固定在 LASSO 扫描选出的值，只改变该比例，便能单独观察组合比例如何决定给定总惩罚下的稀疏度。

# %% tags=[]
if NEED_TRAINING:
    EN_RATIOS = [0.25, 0.50, 0.75]
    en_all = {}

    for ratio in EN_RATIOS:
        key = f"l1={ratio:.2f}"
        res, coeffs, models = cross_validate(
            ElasticNet,
            {
                "alpha": best_lasso_alpha,
                "l1_ratio": ratio,
                "random_state": RANDOM_SEED,
                "max_iter": 5000,
            },
        )
        en_all[key] = {
            "results": pl.DataFrame(res),
            "coeffs": np.array(coeffs),
            "models": models,
            "alpha": best_lasso_alpha,
            "l1_ratio": ratio,
        }

# %% tags=[]
if NEED_TRAINING:
    en_summary = pl.DataFrame(
        [
            {
                "params": k,
                "mean_ic": d["results"]["ic"].mean(),
                "std_ic": d["results"]["ic"].std(),
                "n_nonzero": int((np.abs(d["coeffs"]).mean(axis=0) > 1e-8).sum())
                if d["coeffs"].size > 0
                else 0,
            }
            for k, d in en_all.items()
        ]
    ).sort("mean_ic", descending=True)

    # 选择最佳 Elastic Net 配置之前过滤 NaN
    _en_valid = en_summary.filter(pl.col("mean_ic").is_not_nan())
    best_en_key = (
        _en_valid.row(0, named=True)["params"]
        if _en_valid.height > 0
        else en_summary.row(0, named=True)["params"]
    )

# %% tags=[]
print("Elastic Net Summary:")
en_summary

# %% [markdown] tags=[]
# `l1_ratio` 较高时会得到更稀疏的模型，接近 LASSO；取值较低则会保留更多特征，接近 Ridge。固定 alpha 才能读懂各行之间的差异；这也意味着组合比例没有针对 alpha 进行调优。`04_nested_cv_hpo` 会演示如何联合优化 $\alpha$ 和 `l1_ratio`。

# %% [markdown] tags=[]
# <a id="loss-function-comparison"></a>
#
# ## 比较损失函数
#
# 本节讨论 MSE、MAE 和 Huber 损失。`SGDRegressor` 提供统一接口，三种损失都支持 L2 惩罚和 `sample_weight`。使用同一个 alpha 和同一组数据折进行拟合，可以将损失函数作为唯一变化因素单独比较。

# %% tags=[]
if NEED_TRAINING:
    # SGDRegressor 的 alpha 定义不同：除以 n_samples，使正则化强度可比
    n_sgd = len(cv_splits[0][0])
    sgd_alpha = best_ridge_alpha / n_sgd

    loss_configs = {
        "MSE (squared)": {"loss": "squared_error", "penalty": "l2", "alpha": sgd_alpha},
        "Huber": {"loss": "huber", "penalty": "l2", "alpha": sgd_alpha},
        "MAE (ε-insensitive)": {"loss": "epsilon_insensitive", "penalty": "l2", "alpha": sgd_alpha},
    }
    loss_results = {}
    for name, params in loss_configs.items():
        res, _, _ = cross_validate(
            SGDRegressor, {**params, "max_iter": 5000, "random_state": RANDOM_SEED}
        )
        loss_results[name] = pl.DataFrame(res)

    loss_comparison = pl.DataFrame(
        [
            {"Loss": name, "Mean IC": df["ic"].mean(), "Std IC": df["ic"].std()}
            for name, df in loss_results.items()
        ]
    ).sort("Mean IC", descending=True)

# %% tags=[]
print("Loss Function Comparison (L2 penalty, same α):")
loss_comparison

# %% [markdown] tags=[]
# 三种损失函数对大残差的权重不同。平方误差随残差平方增长，因此一个极端收益对模型拟合的影响可能超过一百个普通观测的总和。Huber 损失在小残差区域采用二次函数，超过阈值后变为线性，因此仍考虑异常值，但不会让它主导拟合。
# epsilon-insensitive 损失则会完全忽略小于 epsilon 的残差，只在该范围之外按线性方式惩罚。收益分布具有肥尾，这一差异会反映在排序指标中；因此第 12 章的案例研究管道会采用 LightGBM 的 Huber 目标函数。
#
# 解读此表时应关注相对顺序，而非绝对水平。`SGDRegressor` 按学习率计划使用随机梯度下降进行优化，因此即使 alpha 相同，其 IC 也不能与上方的闭式 Ridge 解直接比较。这里只有三种损失函数之间的比较有意义，因为它们在同一批折上使用相同方式拟合。

# %% [markdown] tags=[]
# <a id="lasso-coefficient-path"></a>
#
# ### LASSO 系数路径
#
# 我们在第一折上使用 `sklearn.linear_model.lasso_path` 高效地计算系数路径，并通过 warm start 复用前次拟合结果（比针对每个 alpha 重新拟合快得多）。

# %% tags=[]
if NEED_TRAINING:
    tr0 = cv_splits[0][0]
    scaler_path = StandardScaler()
    X_path = scaler_path.fit_transform(features_array[tr0])
    y_path = target_array[tr0]
    path_alphas, path_coefs, _ = lasso_path(X_path, y_path, n_alphas=80, random_state=RANDOM_SEED)

# %% [markdown] tags=[]
# <a id="save-cache"></a>
#
# ### 保存缓存

# %% tags=[]
if NEED_TRAINING:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ols_df": ols_df,
            "ols_coeffs": ols_coeffs,
            "ols_models": ols_models,
            "ridge_all": ridge_all,
            "ridge_summary": ridge_summary,
            "best_ridge_alpha": best_ridge_alpha,
            "RIDGE_ALPHAS": RIDGE_ALPHAS,
            "lasso_all": lasso_all,
            "lasso_summary": lasso_summary,
            "best_lasso_alpha": best_lasso_alpha,
            "alpha_max": alpha_max,
            "LASSO_ALPHAS": LASSO_ALPHAS,
            "en_all": en_all,
            "en_summary": en_summary,
            "best_en_key": best_en_key,
            "path_alphas": path_alphas,
            "path_coefs": path_coefs,
            "sample_weight_results": sample_weight_results,
            "loss_comparison": loss_comparison,
        },
        RESULTS_PATH,
    )
    print(f"Saved results to {RESULTS_PATH}")

# %% [markdown] tags=[]
# <a id="model-comparison"></a>
#
# ## 模型比较
#
# 各方法均按 walk-forward 各折的平均 IC 和 IC 标准差进行汇总；标准差反映该指标受具体折影响的程度。
#
# 整个比较有一项重要限制，这正是设置 `04_nested_cv_hpo` 的原因。每个惩罚模型的 alpha 都是根据同一批验证折上的最高平均 IC 选出的，而这里报告的分数正是这个最高平均 IC。选取扫描中的最大值会造成向上偏差：一部分来自惩罚项本身的帮助，另一部分则来自某个 alpha 恰好适配这些折的偶然性。这里没有留出数据来测量这种差别，因此应将该图视为给定调参预算下的方法比较，而非模型在未经选择的数据上的预期分数。`04_nested_cv_hpo` 中的嵌套交叉验证会将两者区分开来。

# %% tags=[]
selected = {
    "OLS": ols_df,
    "Ridge": ridge_all[best_ridge_alpha]["results"],
    "LASSO": lasso_all[best_lasso_alpha]["results"],
    "Elastic Net": en_all[best_en_key]["results"],
}
model_ics = [frame["ic"].mean() for frame in selected.values()]
model_stds = [frame["ic"].std() for frame in selected.values()]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(
    np.arange(len(selected)),
    model_ics,
    yerr=model_stds,
    capsize=4,
    color=[COLORS["slate"], COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(np.arange(len(selected)))
ax.set_xticklabels(list(selected))
ax.set_ylabel("Mean IC across folds, ±1 standard deviation")
ax.set_title("Mean IC across folds by method, with one standard deviation")
show_with_alt(
    fig,
    "Bar chart of mean information coefficient for OLS, Ridge, LASSO and Elastic "
    "Net, each with an error bar one standard deviation wide.",
)
# %% [markdown] tags=[]
# 误差条比柱子之间的间距更宽，这一点值得注意，但含义不像表面看起来那么直接。所有方法都在相同的折上评分，所以分数会随各折内容共同升降；一种方法可能始终领先另一种方法，但两者的边际分布都很宽。不同方法的误差条重叠，无法判定两者谁更好。
#
# 应比较配对差异：逐折相减两种方法的 IC，再观察差值序列的分布。这会抵消误差条所反映的大部分折间影响。本图展示差值分布；它本身并未比较这些方法。
# %% [markdown] tags=[]
# <a id="prediction-rank-stability"></a>
#
# ### 预测排序的稳定性
#
# 模型在相邻两折之间的横截面排序变化有多大？我们将两个模型（第 $t$ 折和第 $t+1$ 折）应用于同一个测试集，并计算 Spearman 秩相关。相关性高表示排序稳定；相关性低表示模型学到的是特定折的模式。

# %% tags=[]
best_ridge_data = ridge_all[best_ridge_alpha]
rank_corrs = []

for i in range(len(cv_splits) - 1):
    _, te_next = cv_splits[i + 1]
    X_te = features_array[te_next]
    m_curr = best_ridge_data["models"][i]
    m_next = best_ridge_data["models"][i + 1]
    pred_curr = m_curr["model"].predict(m_curr["scaler"].transform(X_te))
    pred_next = m_next["model"].predict(m_next["scaler"].transform(X_te))
    rc, _ = spearmanr(pred_curr, pred_next)
    rank_corrs.append(rc)

rank_corr_df = pl.DataFrame(
    {
        "Fold pair": [f"{i + 1}→{i + 2}" for i in range(len(rank_corrs))],
        "Spearman ρ": [round(rc, 4) for rc in rank_corrs],
    }
)
print(f"Mean rank correlation: {np.mean(rank_corrs):.4f}")
rank_corr_df

# %% [markdown] tags=[]
# 较高的秩相关确认 Ridge 在不同折上产生稳定的横截面排序：无论训练窗口如何变化，相同特征都在各折中排位靠前。若相关性较低，则意味着排序不稳定，并隐含较高换手率。
#
# > **换手率**：排序稳定性是信号换手率的代理指标，即再平衡日期之间投资组合发生变化的比例。各案例的运行 notebook（`06_linear.py`）会在计算 IC 的同时计算明确的换手率；第 17 章将全面介绍经换手率调整的评估框架。生产实现见 `ml4t.diagnostic.signal.compute_turnover()`。

# %% [markdown] tags=[]
# <a id="regularization-paths"></a>
#
# ## 正则化路径
#
# <a id="what-lasso-gives-up-as-the-penalty-rises"></a>
#
# ### 惩罚增强时 LASSO 会放弃什么
#
# 随着 $\alpha$ 增大，有两个方面会同步变化：模型保留的特征变少，排序准确性也随之变化。将二者绘制在同一坐标轴上，可以看出何时删除特征开始产生代价。左右纵轴表示不同指标，因此轴标签的颜色与相应数据系列一致。

# %% tags=[]
alphas_sorted = sorted(ridge_all.keys())
alphas_l = sorted(lasso_all.keys(), reverse=True)
ics_lasso = [lasso_all[a]["results"]["ic"].mean() for a in alphas_l]
nz_lasso = [int((np.abs(lasso_all[a]["coeffs"]).mean(axis=0) > 1e-8).sum()) for a in alphas_l]

fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogx(alphas_l, ics_lasso, "s-", color=COLORS["blue"], lw=2, label="Mean IC")
ax.set_xlabel("α (regularization strength)")
ax.set_ylabel("Mean IC across folds", color=COLORS["blue"])
ax.tick_params(axis="y", labelcolor=COLORS["blue"])

ax_nz = ax.twinx()
ax_nz.semilogx(alphas_l, nz_lasso, "^--", color=COLORS["amber"], lw=1.5, label="Non-zero features")
ax_nz.set_ylabel("Features with a non-zero coefficient", color=COLORS["amber"])
ax_nz.tick_params(axis="y", labelcolor=COLORS["amber"])

lines, labels = ax.get_legend_handles_labels()
lines_nz, labels_nz = ax_nz.get_legend_handles_labels()
ax.legend(lines + lines_nz, labels + labels_nz, loc="lower left", frameon=False)
ax.set_title("Mean IC and surviving feature count against LASSO penalty")
show_with_alt(
    fig,
    "Two series against regularization strength on a log axis: mean information "
    "coefficient on the left scale and the count of non-zero coefficients on the right.",
)
# %% [markdown] tags=[]
# 两条数据系列会逐渐分离，这一分离点正是关键。在一定区间内，特征数量减少，而验证集平均 IC 未下降；在此区间，LASSO 得到更稀疏的模型，且观察到的排序准确性没有损失。
#
# 这并不意味着被删除的特征毫无贡献。它们原本的系数并非零，也确实有所贡献；重新拟合时，这部分贡献由相关特征接替。图中展示了这一权衡的可能性，但并不意味着它没有代价。
# %% [markdown] tags=[]
# <a id="lasso-coefficient-path-top-10-features"></a>
#
# ### LASSO 系数路径（排名前 10 的特征）
#
# `lasso_path` 的系数路径显示，随着 $\alpha$ 减小，各特征如何进入模型。为保持图表可读，我们只突出显示峰值绝对值最大的 10 个特征。

# %% tags=[]
peak_coef = np.max(np.abs(path_coefs), axis=1)
top10_idx = np.argsort(peak_coef)[-10:]
top10_names = [FEATURE_COLS[i] for i in top10_idx]

fig, ax = plt.subplots(figsize=(12, 6))

for i in top10_idx:
    ax.semilogx(path_alphas, path_coefs[i], lw=2, label=FEATURE_COLS[i])

for i in range(path_coefs.shape[0]):
    if i not in top10_idx:
        ax.semilogx(path_alphas, path_coefs[i], lw=0.5, color="lightgray", alpha=0.5)

ax.axhline(0, color="gray", lw=0.5)
ax.axvline(
    best_lasso_alpha, ls="--", color="red", alpha=0.5, label=f"Best α={best_lasso_alpha:.4f}"
)
ax.set_xlabel("α (LASSO regularization)")
ax.set_ylabel("Coefficient value (standardized)")
ax.set_title("LASSO coefficient paths against penalty")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
show_with_alt(
    fig,
    "Coefficient values against the LASSO penalty on a log axis. The ten largest paths "
    "are drawn in colour and the rest in grey, with a vertical marker at the selected "
    "alpha. The coloured paths reach zero at different penalties rather than together.",
)

# %% [markdown] tags=[]
# <a id="ridge-ic-and-icir-vs-alpha"></a>
#
# ### Ridge 的 IC 与 ICIR 随 Alpha 的变化
#
# 扩展后的 alpha 网格展示了完整的正则化状态：在平坦区间，Ridge 与 OLS 表现相同；在改善区间，收缩带来帮助；在过度正则化区间，系数被压缩得过多。

# %% tags=[]
alphas_sorted_full = sorted(ridge_all.keys())
ics_full = np.array([ridge_all[a]["results"]["ic"].mean() for a in alphas_sorted_full])
stds_full = np.array([ridge_all[a]["results"]["ic"].std() for a in alphas_sorted_full])
icirs_full = ics_full / np.where(stds_full > 0, stds_full, np.nan)

ols_ic = ols_df["ic"].mean()
ols_std = ols_df["ic"].std()
ols_icir = ols_ic / ols_std if ols_std > 0 else 0

# %% tags=[]
fig, ax1 = plt.subplots(figsize=(10, 5))

# IC 及 ±1σ 区间
ax1.semilogx(alphas_sorted_full, ics_full, "o-", color=COLORS["blue"], lw=2, ms=4, label="Mean IC")
ax1.fill_between(
    alphas_sorted_full,
    ics_full - stds_full,
    ics_full + stds_full,
    alpha=0.2,
    color=COLORS["blue"],
    label="±1σ",
)
ax1.axhline(ols_ic, ls="--", color="gray", lw=1, label=f"OLS IC ({ols_ic:.4f})")
ax1.set_xlabel("α (Ridge regularization strength)")
ax1.set_ylabel("Mean IC (8 folds)", color=COLORS["blue"])
ax1.tick_params(axis="y", labelcolor=COLORS["blue"])

# 在次坐标轴上绘制 ICIR
ax2 = ax1.twinx()
ax2.semilogx(
    alphas_sorted_full, icirs_full, "s--", color=COLORS["amber"], lw=1.5, ms=4, label="ICIR"
)
ax2.axhline(
    ols_icir, ls=":", color=COLORS["amber"], lw=1, alpha=0.7, label=f"OLS ICIR ({ols_icir:.2f})"
)
ax2.set_ylabel("ICIR (IC / σ_IC)", color=COLORS["amber"])
ax2.tick_params(axis="y", labelcolor=COLORS["amber"])

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)

ax1.set_title("Mean IC and ICIR against Ridge penalty")
show_with_alt(
    fig,
    "Mean information coefficient with a one-standard-deviation band and the "
    "IC information ratio, both against Ridge regularization strength on a log axis.",
)

# %% [markdown] tags=[]
# <a id="ridge-icicir-statistics"></a>
#
# ### Ridge 的 IC/ICIR 统计
#
# 正则化扫描中的关键统计指标。

# %% tags=[]
best_idx = np.argmax(icirs_full)
best_alpha = alphas_sorted_full[best_idx]
best_icir = icirs_full[best_idx]
best_ic = ics_full[best_idx]
best_std = stds_full[best_idx]
n_samples = sum(len(tr) + len(te) for tr, te in cv_splits)

print("=== Ridge IC/ICIR Statistics ===")
print(
    f"Alpha range: {alphas_sorted_full[0]:.0e} to {alphas_sorted_full[-1]:.0e} ({len(alphas_sorted_full)} values)"
)
print(f"Total sample size: {df.height:,}")
print(f"Features: {len(FEATURE_COLS)}")
print(f"OLS baseline: IC={ols_ic:.4f}, std={ols_std:.4f}, ICIR={ols_icir:.2f}")
print(f"Best ICIR: {best_icir:.2f} at α={best_alpha:.0e}")
print(f"  Mean IC: {best_ic:.4f}, Std IC: {best_std:.4f}")
print(f"  IC improvement: {(best_ic - ols_ic) / abs(ols_ic) * 100:.0f}%")
print(f"  Std reduction: {(1 - best_std / ols_std) * 100:.0f}%")
print(f"  ICIR improvement: {best_icir / ols_icir:.1f}x over OLS ({ols_icir:.2f})")

# %% [markdown] tags=[]
# <a id="ridge-coefficient-path"></a>
#
# ### Ridge 系数路径
#
# 不看评分，而从系数角度解读同一轮扫描。在每个 alpha 下，所有特征的权重都不为零；随着惩罚增大，这些权重一同向零收缩。这与上方的 LASSO 路径不同：LASSO 中的特征会逐个离开模型，且不会重新进入。

# %% tags=[]
fig, ax = plt.subplots(figsize=(10, 6))
for j, feat in enumerate(FEATURE_COLS):
    coefs_by_alpha = [ridge_all[a]["coeffs"].mean(axis=0)[j] for a in alphas_sorted]
    if feat in top10_names:
        ax.semilogx(alphas_sorted, coefs_by_alpha, lw=2, label=feat)
    else:
        ax.semilogx(alphas_sorted, coefs_by_alpha, lw=0.4, color="lightgray", alpha=0.5)
ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("α (Ridge regularization strength)")
ax.set_ylabel("Coefficient value (standardized feature)")
ax.set_title("Ridge coefficient paths against penalty")
ax.legend(fontsize=7, loc="lower left", ncol=2, frameon=False)
show_with_alt(
    fig,
    "Coefficient values against regularization strength on a log axis, one line "
    "per feature, all converging towards zero as the penalty rises.",
)
# %% [markdown] tags=[]
# 将其与上方的 LASSO 路径比较。Ridge 将所有系数向零收缩，但不把它们精确设为零；LASSO 则一次将一个系数设为零。这正是两种方法各自的用途：LASSO 回答保留哪些特征，Ridge 回答对所有特征分别赋予多大权重。
# %% [markdown] tags=[]
# 这两种系数路径在一张图中概括了两种惩罚的全部差异。Ridge 缩小所有权重，但保留所有特征；LASSO 逐个删除特征，而具体删除哪些特征取决于训练窗口。Elastic Net 介于两者之间：它可以将某个系数设为零，但 L2 部分会将相关特征作为一组保留，而非任意挑选其中一个。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **收缩以引入偏差换取方差降低。** Ridge 将每个系数向零收缩，这会降低训练折上的准确性，却可能在下一折得到回报。当特征众多、相互相关且与目标的关系较弱时，这种权衡通常值得尝试。通过 alpha 扫描可以确定何时收益不再增加。
#
# 2. **LASSO 会进行特征选择**：在选定的 alpha 下，部分系数会精确等于零，相应特征因此移出模型。系数路径显示惩罚减弱时其余特征进入模型的顺序，折间热图则显示训练窗口变化后有多少选择可以重复出现。
#
# 3. **Elastic Net** 将两种惩罚结合起来。L1 比例越高，模型越稀疏；如何选择取决于你更重视可解释性，还是希望保留相关特征。
#
# 4. **带清理区的 walk-forward CV** 使这些结果具有意义。标准 K-fold 会在测试窗口之后的数据上训练，并用模型已见过的结果进行评分；对于 21 日前瞻标签，必须按标签期限扩大折的边界，才能确保两边真正分离。
#
# **下一步**：方向预测见 `03_logistic_classification`，使用 Optuna 进行超参数优化见 `04_nested_cv_hpo`。
