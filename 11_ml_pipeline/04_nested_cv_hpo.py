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
# <a id="hyperparameter-selection-and-validation-bias"></a>
#
# # 超参数选择与验证偏差
#
# **Docker 镜像**：`ml4t`
#
# **目的**：建立一套针对正则化模型的系统性超参数选择方法。本 notebook 回答两个问题：
#
# 1. 正则化如何影响 Ridge 在 ETF 面板上的表现？（alpha 网格分析）
# 2. 与嵌套 CV 相比，HPO 产生的选择偏差会在多大程度上抬高单层循环 CV 估计？（Cawley 和 Talbot，2010）
#
# **学习目标**
#
# - 绘制较宽正则化范围内的表现稳定性
# - 区分稳健的 alpha 平台区间和嘈杂的表现分布
# - 实现具备适当内外层清理区和隔离期的嵌套 walk-forward CV
# - 量化在同一批数据上优化超参数并报告结果造成的估计膨胀
# - 对超参数搜索应用 3σ 过拟合诊断
#
# **书中对应内容**：第 11.2 节——正则化回归（嵌套 CV 与选择偏差）。
#
# **预备知识**
#
# - 第 7 章的 21 日前瞻收益标签，位于 `case_studies/etfs/labels/fwd_ret_21d.parquet`
# - 第 8 章的 ETF 特征，位于 `case_studies/etfs/features/financial.parquet`
# - `02_regularization_paths`（Ridge 系数路径背景）
#
# **后续内容**：第 12 章会将相同的嵌套 CV 方法扩展到梯度提升模型中维度更高的超参数空间。

# %% [markdown] tags=[]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %% tags=[]
"""超参数选择与验证偏差：使用嵌套 CV 无偏地评估模型表现。"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from ml4t.diagnostic.splitters import WalkForwardCV
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from utils.modeling import cross_sectional_ic_mean
from utils.paths import display_path, get_case_study_dir, get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
SEED = 42
RETRAIN = False
MAX_SYMBOLS = 0
N_SPLITS = 5
N_TRIALS = 20
CV_MAX_SPLITS = 0
CV_MAX_TRIALS = 0
ALPHA_GRID_POINTS = 23
TEST_SIZE = 200
ARTIFACT_TAG = ""

# %% tags=[]
# 配置
RANDOM_SEED = SEED
set_global_seeds(SEED)
N_SPLITS_EFFECTIVE = N_SPLITS if CV_MAX_SPLITS <= 0 else min(N_SPLITS, CV_MAX_SPLITS)
N_TRIALS_EFFECTIVE = N_TRIALS if CV_MAX_TRIALS <= 0 else min(N_TRIALS, CV_MAX_TRIALS)

# %% [markdown] tags=[]
# <a id="2-load-etf-features"></a>
#
# ## 2. 加载 ETF 特征
#
# 我们使用第 8 章预先计算的 ETF 特征和第 7 章的标签。

# %% tags=[]
CASE_DIR = get_case_study_dir("etfs")
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), (
    f"Features not found: {FEATURES_PATH}\nRun Ch8 feature engineering first."
)
assert LABELS_PATH.exists(), f"Labels not found: {LABELS_PATH}\nRun Ch7 label engineering first."

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# 合并特征与标签
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"
dataset = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner").drop_nulls(
    subset=[TARGET_COL]
)
dataset = dataset.sort(["timestamp", ASSET_COL])

if MAX_SYMBOLS > 0:
    assets = sorted(dataset[ASSET_COL].unique().to_list())[:MAX_SYMBOLS]
    dataset = dataset.filter(pl.col(ASSET_COL).is_in(assets))

print(f"Dataset: {len(dataset):,} rows")
print(f"Assets: {dataset[ASSET_COL].n_unique()}")
print(f"Date range: {dataset['timestamp'].min()} to {dataset['timestamp'].max()}")

# %% [markdown] tags=[]
# <a id="3-prepare-features-and-target"></a>
#
# ## 3. 准备特征和目标变量
#
# 无法计算的特征会以 null 表示，包含 null 的行均会删除。对这些列而言，0 并非中性填充值：它可能代表 252 日收益为零、波动率为零或震荡指标处于中间值；用 0 填充会在训练集中引入虚构观测。被删除的行来自少数标的的早期历史数据，此时长窗口特征尚未度过预热期。

# %% tags=[]
meta_cols = {"timestamp", ASSET_COL}
label_cols = {c for c in dataset.columns if c.startswith("fwd_ret")}
feature_cols = [c for c in dataset.columns if c not in meta_cols and c not in label_cols]

df = dataset.select(feature_cols + [TARGET_COL, "timestamp", ASSET_COL]).with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in feature_cols
    ]
)
rows_before = df.height
df = df.drop_nulls(subset=feature_cols)
print(f"Dropped {rows_before - df.height:,} rows with an incomplete feature vector")

X = df.select(feature_cols).to_numpy()
y = df[TARGET_COL].to_numpy()

# 创建带日期时间索引的 DataFrame，供 WalkForwardCV 使用
dates = df["timestamp"].to_list()
dates_arr = df["timestamp"].to_numpy()
symbols_arr = df[ASSET_COL].to_numpy()
df_for_cv = pd.DataFrame(X, columns=feature_cols)
df_for_cv.index = pd.DatetimeIndex(dates).tz_localize("UTC")


print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Target: {TARGET_COL}")

# %% [markdown] tags=[]
# ---
# <a id="part-a-alpha-grid-analysis"></a>
#
# # A 部分：Alpha 网格分析
#
# 优化超参数之前，我们应先了解不同正则化强度下的**表现分布**，从中判断：
#
# - 是否存在表现稳健的稳定平台区间？
# - 还是表现很嘈杂、对 alpha 选择很敏感？
# - 应使用单个 alpha 还是集成？
#
# 在运行 Optuna 之前，这项分析会为 HPO 策略提供依据。

# %% [markdown] tags=[]
# <a id="4-define-alpha-grid-and-evaluation-function"></a>
#
# ## 4. 定义 Alpha 网格和评估函数

# %% tags=[]
ALPHAS = np.logspace(-2, 9, ALPHA_GRID_POINTS)
LABEL_HORIZON = 21  # 标签的前瞻交易时段数；每次切分所需清理间隔也按此设置

# %% [markdown] tags=[]
# <a id="evaluate-alpha-grid"></a>
#
# ### 评估 Alpha 网格
#
# 在完整的 alpha 范围内运行 walk-forward CV，并返回每个 alpha 在各折上的 IC。


# %% tags=[]
def evaluate_alpha_grid(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    alphas: np.ndarray,
    n_splits: int,
    test_size: int,
    label_horizon: int,
) -> pd.DataFrame:
    """在各 CV 折上，使用一系列 alpha 值评估 Ridge 回归。

    返回包含 fold、alpha、ic 列的 DataFrame。
    """
    results = []

    cv = WalkForwardCV(
        n_splits=n_splits,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(df_cv)):
        if len(train_idx) < 10:
            continue

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 在折内进行缩放
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        dates_test = dates_arr[test_idx]
        symbols_test = symbols_arr[test_idx]

        # 逐一评估 alpha
        for alpha in alphas:
            model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
            results.append({"fold": fold_idx + 1, "alpha": alpha, "ic": ic})

    return pd.DataFrame(results)


# %% [markdown] tags=[]
# <a id="5-run-alpha-grid-analysis"></a>
#
# ## 5. 运行 Alpha 网格分析

# %% tags=[]
MODELS_DIR = get_chapter_dir(11) / "models" / "04_nested_cv_hpo"
is_reduced_run = CV_MAX_SPLITS > 0 or CV_MAX_TRIALS > 0 or ALPHA_GRID_POINTS < 23 or MAX_SYMBOLS > 0
if is_reduced_run and not ARTIFACT_TAG:
    ARTIFACT_TAG = "_fast"

GRID_PATH = MODELS_DIR / f"grid_results{ARTIFACT_TAG}.joblib"
CV_PATH = MODELS_DIR / f"cv_results{ARTIFACT_TAG}.joblib"

NEED_GRID = RETRAIN or not GRID_PATH.exists()

if not NEED_GRID:
    grid_results = joblib.load(GRID_PATH)
    cached_alphas = np.sort(grid_results["alpha"].unique())
    if (
        cached_alphas.min() > ALPHAS.min()
        or cached_alphas.max() < ALPHAS.max()
        or len(cached_alphas) < len(ALPHAS)
    ):
        print("Cached grid uses a narrower alpha range; recomputing with expanded sweep.")
        NEED_GRID = True

if NEED_GRID:
    print("Evaluating alpha grid across CV folds...")
    grid_results = evaluate_alpha_grid(
        X, y, df_for_cv, ALPHAS, N_SPLITS_EFFECTIVE, TEST_SIZE, LABEL_HORIZON
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(grid_results, GRID_PATH)

# 透视数据以生成“折 × alpha”矩阵
ic_matrix = grid_results.pivot(index="fold", columns="alpha", values="ic")
print(f"\nGrid shape: {ic_matrix.shape[0]} folds × {ic_matrix.shape[1]} alphas")

# %% [markdown] tags=[]
# <a id="6-visualize-alpha-landscape"></a>
#
# ## 6. 可视化 Alpha 分布

# %% [markdown] tags=[]
# 色阶以零为中心发散，因为零是 IC 的有效分界：它区分了有帮助和有害的排序。色阶设置为对称，因此零值两侧相同的距离代表相同幅度。

# %% tags=[]
ml4t_div = LinearSegmentedColormap.from_list("ml4t_div", ml4t_diverging())
fig, ax = plt.subplots(figsize=(12, 4))
ic_limit = float(np.nanmax(np.abs(ic_matrix.values)))
im = ax.imshow(
    ic_matrix.values,
    aspect="auto",
    cmap=ml4t_div,
    vmin=-ic_limit,
    vmax=ic_limit,
)
# 使用精简的科学计数标签（每隔一个刻度标注一次），以保持 alpha 网格清晰可读。
tick_idx = list(range(0, len(ic_matrix.columns), 2))
ax.set_xticks(tick_idx)
ax.set_xticklabels(
    [f"{ic_matrix.columns[i]:.0e}" for i in tick_idx], rotation=45, ha="right", fontsize=8
)
ax.set_yticks(range(len(ic_matrix.index)))
ax.set_yticklabels([f"Fold {i}" for i in ic_matrix.index])
ax.set_xlabel(r"Alpha (log spacing, $10^{-2}$ to $10^{9}$)")
ax.set_title("IC by alpha and fold")
fig.colorbar(im, ax=ax, label="IC", shrink=0.8)
show_with_alt(
    fig,
    "Heatmap of information coefficient with one row per fold and one column per "
    "alpha, on a scale diverging around zero.",
)

# %% tags=[]
alpha_stats = (
    grid_results.groupby("alpha")
    .agg(
        mean_ic=("ic", "mean"),
        std_ic=("ic", "std"),
        min_ic=("ic", "min"),
        max_ic=("ic", "max"),
    )
    .reset_index()
)

# 绘制平均 IC 和误差带
fig, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(
    alpha_stats["alpha"],
    alpha_stats["mean_ic"] - alpha_stats["std_ic"],
    alpha_stats["mean_ic"] + alpha_stats["std_ic"],
    alpha=0.2,
    color=COLORS["amber"],
)
ax.semilogx(
    alpha_stats["alpha"],
    alpha_stats["mean_ic"],
    "o-",
    color=COLORS["amber"],
    lw=2,
    markersize=6,
)
ax.set_xlabel("Alpha (log scale)")
ax.set_ylabel("Information Coefficient")
ax.set_title("Mean IC against alpha, with the spread across folds")
show_with_alt(
    fig,
    "Mean information coefficient against alpha on a log axis, with a shaded band "
    "one standard deviation wide either side.",
)

# %% [markdown] tags=[]
# <a id="7-stability-analysis"></a>
#
# ## 7. 稳定性分析

# %% tags=[]
alpha_stats["cv"] = alpha_stats["std_ic"] / alpha_stats["mean_ic"].abs()

# 寻找最稳定的区域
best_alpha_idx = alpha_stats["mean_ic"].idxmax()
best_alpha = alpha_stats.loc[best_alpha_idx, "alpha"]
best_ic = alpha_stats.loc[best_alpha_idx, "mean_ic"]
best_std = alpha_stats.loc[best_alpha_idx, "std_ic"]

# 寻找稳定平台（表现达到最佳值 90% 以上的 alpha）
threshold = best_ic * 0.9 if best_ic > 0 else best_ic * 1.1
stable_alphas = alpha_stats[alpha_stats["mean_ic"] >= threshold]["alpha"]

# 评估稳定性
overall_cv = alpha_stats["cv"].median()
if overall_cv < 0.5:
    stability_label = "stable"
elif overall_cv < 1.0:
    stability_label = "moderate"
else:
    stability_label = "unstable"

# %% tags=[]
stability_df = pl.DataFrame(
    {
        "Metric": [
            "Best alpha",
            "Mean IC",
            "Std IC",
            "Plateau size",
            "Plateau range",
            "Median CV",
            "Stability",
        ],
        "Value": [
            f"{best_alpha:.3f}",
            f"{best_ic:.4f}",
            f"{best_std:.4f}",
            f"{len(stable_alphas)} alphas",
            f"[{stable_alphas.min():.3f}, {stable_alphas.max():.3f}]",
            f"{overall_cv:.2f}",
            stability_label,
        ],
    }
)
stability_df

# %% [markdown] tags=[]
# **如何解读此表。** 其中三行描述表现分布，一行描述应当对其有多大信心。
#
# 平台的大小和范围用于判断 IC 最高的 alpha 是否确实优于相邻值，还是只以微弱差距领先。平台跨度若达多个数量级，说明在该区间内具体选择几乎无关紧要；挑选精确的最高点，就等于在挑噪声。
#
# 各 alpha 的变异系数中位数，等于 IC 在折间的离散程度除以其均值的大小。若该值高于 1，则某个 alpha 的 IC 在各折间波动超过其平均 IC 的量级，基于这些折得到的 alpha 排名都不可靠。
#
# 这个比率说明了 B 部分的必要性。如果折级噪声远大于均值，那么按每折最高分选 alpha，实际上是在挑选最适应该折噪声的 alpha；将相应分数报告为模型表现，衡量的就成了搜索过程，而非模型。

# %% [markdown] tags=[]
# ---
# <a id="part-b-nested-vs-single-loop-cross-validation"></a>
#
# # B 部分：嵌套与单层循环交叉验证
#
# 了解 alpha 分布后，我们来讨论**测量问题**：若在同一批数据上选择超参数并进行评估，选择偏差会使估计过于乐观。
#
# **关键洞察**：单层循环 CV（选择最佳 alpha，并报告相应表现）会高估模型表现，因为我们测量的是“在 HPO 阶段对测试集拟合得有多好”，而非“模型的泛化能力有多强”。

# %% [markdown] tags=[]
# 某一折可能没有可供选择的参数。如果该折中没有任何一个验证日期能得到定义良好的 IC（例如某日有价格的实体过少），所有试验都会被剪枝，Optuna 便没有已完成的试验可用于报告最佳参数。这表示协议无法评估该折，而非该折得分很差。因此两个运行器都会将其记录为缺失，而非删除：两种协议需逐折比较，若只从其中一个协议删除某折，配对就会错位。


# %% tags=[]
def _selected_alpha(study) -> float:
    """返回已完成试验中表现最佳的 alpha；该折没有试验完成时返回 NaN。"""
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    return float(study.best_params["alpha"]) if completed else float("nan")


# %% [markdown] tags=[]
# <a id="8-single-loop-cv-biased"></a>
#
# ## 8. 单层循环 CV（有偏）
#
# 该方法在同一组数据切分上进行 HPO 和评估。所选超参数针对测试集进行了优化，因此会得到过于乐观的结果。


# %% tags=[]
def _make_single_loop_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dates_test: np.ndarray,
    symbols_test: np.ndarray,
):
    """创建在测试集上优化的目标函数（存在偏差！）。"""

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.01, 1e9, log=True)
        model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)
        if np.isnan(ic):
            raise optuna.TrialPruned("no validation date carried a defined IC")
        return ic

    return objective


# %% [markdown] tags=[]
# <a id="single-loop-cv-runner"></a>
#
# ### 单层循环 CV 运行器
#
# 在同一组数据切分上运行 HPO 并进行评估，作为有偏基线。


# %% tags=[]
def single_loop_cv(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    n_splits: int = 5,
    n_trials: int = 15,
    label_horizon: int = 21,
    test_size: int = 200,
) -> dict:
    """
    单层 CV：在同一组切分上进行 HPO 和评估（有偏）。

    这是错误的做法，超参数选择和最终评估使用了同一个测试集。
    """
    results = {"ic": [], "best_alpha": []}

    cv = WalkForwardCV(
        n_splits=n_splits,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(df_cv)):
        if len(train_idx) < 10:
            continue

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        dates_test = dates_arr[test_idx]
        symbols_test = symbols_arr[test_idx]

        # 在折内进行缩放
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        # 在测试集上进行 HPO（这就是偏差来源！）
        objective = _make_single_loop_objective(
            X_train, y_train, X_test, y_test, dates_test, symbols_test
        )
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # 使用最佳参数在同一个测试集上评估
        best_alpha = _selected_alpha(study)
        if np.isnan(best_alpha):
            results["ic"].append(float("nan"))
            results["best_alpha"].append(best_alpha)
            continue
        model = Ridge(alpha=best_alpha, random_state=RANDOM_SEED)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        ic = cross_sectional_ic_mean(y_test, pred, dates_test, symbols_test)

        results["ic"].append(ic)
        results["best_alpha"].append(best_alpha)

    return results


# %% [markdown] tags=[]
# <a id="9-nested-cv-unbiased"></a>
#
# ## 9. 嵌套 CV（无偏）
#
# 该方法使用**内层循环**进行 HPO，使用**外层循环**进行评估。选择超参数时不会接触测试集。
#
# **两个循环均使用 WalkForwardCV**，并通过清理和隔离维持正确的时间结构。


# %% tags=[]
def _make_nested_objective(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    dates_outer_train: np.ndarray,
    symbols_outer_train: np.ndarray,
    df_inner: pd.DataFrame,
    n_inner: int,
    label_horizon: int,
):
    """创建嵌套 CV 内层循环的目标函数。

    内层使用 WalkForwardCV，并通过清理和隔离维持正确的时间结构。
    """
    # WalkForwardCV 按交易时段确定窗口大小；面板中每个时段包含多行，因此内层测试集规模也按时段计数。
    inner_sessions = int(pd.DatetimeIndex(df_inner.index).nunique())
    inner_cv = WalkForwardCV(
        n_splits=n_inner,
        test_size=max(label_horizon, inner_sessions // (n_inner + 2)),
        label_horizon=label_horizon,
        embargo_size=label_horizon,  # 内层隔离也必须符合标签期限要求
        expanding=True,
    )

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.01, 1e9, log=True)
        inner_scores = []

        for inner_train_idx, inner_val_idx in inner_cv.split(df_inner):
            if len(inner_train_idx) < 10:
                continue

            X_inner_train = X_outer_train[inner_train_idx]
            X_inner_val = X_outer_train[inner_val_idx]
            y_inner_train = y_outer_train[inner_train_idx]
            y_inner_val = y_outer_train[inner_val_idx]
            dates_inner_val = dates_outer_train[inner_val_idx]
            symbols_inner_val = symbols_outer_train[inner_val_idx]

            # 在内层折中进行缩放
            inner_scaler = StandardScaler()
            X_inner_train_scaled = inner_scaler.fit_transform(X_inner_train)
            X_inner_val_scaled = inner_scaler.transform(X_inner_val)

            model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
            model.fit(X_inner_train_scaled, y_inner_train)
            pred = model.predict(X_inner_val_scaled)
            ic = cross_sectional_ic_mean(y_inner_val, pred, dates_inner_val, symbols_inner_val)
            if not np.isnan(ic):
                inner_scores.append(ic)

        if not inner_scores:
            raise optuna.TrialPruned("no inner fold carried a defined IC")
        return float(np.mean(inner_scores))

    return objective


# %% [markdown] tags=[]
# <a id="nested-cv-runner"></a>
#
# ### 嵌套 CV 运行器
#
# 使用内层 WalkForwardCV 循环进行 HPO，使外层测试集在超参数选择期间完全不可见。


# %% tags=[]
def nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    df_cv: pd.DataFrame,
    n_outer: int = 5,
    n_inner: int = 3,
    n_trials: int = 15,
    label_horizon: int = 21,
    test_size: int = 200,
) -> dict:
    """嵌套 CV：将 HPO 与评估隔离开来（无偏）。

    外层循环：使用 WalkForwardCV 进行时间验证
    内层循环：仅在训练数据内使用 WalkForwardCV 进行 HPO

    这是正确的方法：仅使用训练数据选择超参数，并在真正留出的测试数据上进行最终评估。
    """
    results = {"ic": [], "best_alpha": []}

    outer_cv = WalkForwardCV(
        n_splits=n_outer,
        test_size=test_size,
        label_horizon=label_horizon,
        embargo_size=10,
        expanding=True,
    )

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(df_cv)):
        if len(outer_train_idx) < 10:
            continue

        X_outer_train_raw = X[outer_train_idx]
        X_outer_test_raw = X[outer_test_idx]
        y_outer_train = y[outer_train_idx]
        y_outer_test = y[outer_test_idx]
        dates_outer_train = dates_arr[outer_train_idx]
        symbols_outer_train = symbols_arr[outer_train_idx]
        dates_outer_test = dates_arr[outer_test_idx]
        symbols_outer_test = symbols_arr[outer_test_idx]

        # 为 WalkForwardCV 创建内层 DataFrame
        df_inner = df_cv.iloc[outer_train_idx].copy()

        # 内层循环：仅使用外层训练数据进行 HPO
        objective = _make_nested_objective(
            X_outer_train_raw,
            y_outer_train,
            dates_outer_train,
            symbols_outer_train,
            df_inner,
            n_inner,
            label_horizon,
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # 使用最佳参数进行外层评估（无偏）
        best_alpha = _selected_alpha(study)
        if np.isnan(best_alpha):
            results["ic"].append(float("nan"))
            results["best_alpha"].append(best_alpha)
            continue

        # 缩放外层折，用于最终评估
        outer_scaler = StandardScaler()
        X_outer_train = outer_scaler.fit_transform(X_outer_train_raw)
        X_outer_test = outer_scaler.transform(X_outer_test_raw)

        model = Ridge(alpha=best_alpha, random_state=RANDOM_SEED)
        model.fit(X_outer_train, y_outer_train)
        pred = model.predict(X_outer_test)
        ic = cross_sectional_ic_mean(y_outer_test, pred, dates_outer_test, symbols_outer_test)

        results["ic"].append(ic)
        results["best_alpha"].append(best_alpha)

    return results


# %% [markdown] tags=[]
# <a id="10-run-comparison"></a>
#
# ## 10. 运行比较

# %% tags=[]
N_INNER = 3

NEED_CV = RETRAIN or not CV_PATH.exists()

if NEED_CV:
    print("=" * 60)
    print("Running Single-Loop CV (BIASED)...")
    print("=" * 60)
    single_results = single_loop_cv(
        X,
        y,
        df_for_cv,
        n_splits=N_SPLITS_EFFECTIVE,
        n_trials=N_TRIALS_EFFECTIVE,
        label_horizon=LABEL_HORIZON,
        test_size=TEST_SIZE,
    )

    print("\n" + "=" * 60)
    print("Running Nested CV (UNBIASED)...")
    print("=" * 60)
    nested_results = nested_cv(
        X,
        y,
        df_for_cv,
        n_outer=N_SPLITS_EFFECTIVE,
        n_inner=N_INNER,
        n_trials=N_TRIALS_EFFECTIVE,
        label_horizon=LABEL_HORIZON,
        test_size=TEST_SIZE,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"single_results": single_results, "nested_results": nested_results}, CV_PATH)
    print(f"Saved results to {display_path(CV_PATH)}")

# %% [markdown] tags=[]
# <a id="load-cached-results"></a>
#
# ### 加载缓存结果
#
# 如果已缓存 CV 结果，就加载并检查其完整性。

# %% tags=[]
if not NEED_CV:
    _cached = joblib.load(CV_PATH)
    single_results = _cached["single_results"]
    nested_results = _cached["nested_results"]
    del _cached
    if (
        len(single_results["ic"]) < N_SPLITS_EFFECTIVE
        or len(nested_results["ic"]) < N_SPLITS_EFFECTIVE
    ):
        print("Cached CV results appear incomplete; recomputing.")
        single_results = single_loop_cv(
            X,
            y,
            df_for_cv,
            n_splits=N_SPLITS_EFFECTIVE,
            n_trials=N_TRIALS_EFFECTIVE,
            label_horizon=LABEL_HORIZON,
            test_size=TEST_SIZE,
        )
        nested_results = nested_cv(
            X,
            y,
            df_for_cv,
            n_outer=N_SPLITS_EFFECTIVE,
            n_inner=N_INNER,
            n_trials=N_TRIALS_EFFECTIVE,
            label_horizon=LABEL_HORIZON,
            test_size=TEST_SIZE,
        )
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"single_results": single_results, "nested_results": nested_results}, CV_PATH)

# %% [markdown] tags=[]
# <a id="11-results-analysis"></a>
#
# ## 11. 结果分析


# %% tags=[]
def _alpha_range(results: dict) -> str:
    """返回实际选取的 alpha 范围；没有可用选择时返回说明。"""
    chosen = np.asarray(results["best_alpha"], dtype=float)
    if not np.isfinite(chosen).any():
        return "no fold selected one"
    return f"[{np.nanmin(chosen):.2f}, {np.nanmax(chosen):.2f}]"


single_mean_ic = np.nanmean(single_results["ic"])
single_std_ic = np.nanstd(single_results["ic"])
nested_mean_ic = np.nanmean(nested_results["ic"])
nested_std_ic = np.nanstd(nested_results["ic"])

# 计算表现膨胀幅度
if nested_mean_ic != 0:
    inflation_pct = (single_mean_ic - nested_mean_ic) / abs(nested_mean_ic) * 100
else:
    inflation_pct = 0.0

comparison_df = pl.DataFrame(
    {
        "Method": ["Single-Loop (Biased)", "Nested (Unbiased)", "Inflation"],
        "Mean IC": [f"{single_mean_ic:.4f}", f"{nested_mean_ic:.4f}", f"{inflation_pct:+.1f}%"],
        "Std IC": [f"{single_std_ic:.4f}", f"{nested_std_ic:.4f}", ""],
        "Alpha Range": [_alpha_range(single_results), _alpha_range(nested_results), ""],
    }
)
comparison_df

# %% [markdown] tags=[]
# **如何解读此表。** 两种协议使用完全相同的外层切分，只有 alpha 的来源不同。单层循环 CV 在用于报告结果的同一批数据上最大化 IC，以此选择 alpha，因此它回答的是“如何让该模型尽量适配这个测试折”。嵌套 CV 则在训练窗口内选择 alpha，搜索过程从未见过外层测试折，因此它回答的是“该流程的泛化能力如何”。两者之间的差距就是选择偏差，这是搜索流程的属性，而非 Ridge 的属性。
#
# alpha 列提供了更直接的证据。如果所选值在各折间跨越多个数量级，说明搜索追随的是各折噪声，而非数据中的稳定属性。如果选择集中在相近区域，则说明内层循环的平均结果找到了各折共同反映的规律。比较两列的离散程度后，再解读任一列的平均 IC。

# %% [markdown] tags=[]
# <a id="validation-overfitting-diagnostic-3σ-heuristic"></a>
#
# ### 验证集过拟合诊断（3σ 启发式规则）
#
# 正文提出了一项具体诊断：如果排名第一的配置比中位数高出超过 3 倍配置间标准差，那么搜索很可能拟合了验证集噪声。我们将此方法应用于 A 部分的 alpha 网格，其中每个 alpha 跨折平均 IC 都作为一次“试验”结果。

# %% tags=[]
trial_ics = alpha_stats["mean_ic"].values
best_trial_ic = trial_ics.max()
median_trial_ic = np.median(trial_ics)
std_trial_ic = np.std(trial_ics)

gap_sigma = (best_trial_ic - median_trial_ic) / std_trial_ic if std_trial_ic > 0 else 0.0
overfitting_flag = "WARNING: likely overfitting" if gap_sigma > 3.0 else "OK"

diagnostic_df = pl.DataFrame(
    {
        "Metric": ["Best IC", "Median IC", "Std IC", "Gap (σ)", "Overfit flag"],
        "Value": [
            f"{best_trial_ic:.4f}",
            f"{median_trial_ic:.4f}",
            f"{std_trial_ic:.4f}",
            f"{gap_sigma:.1f}σ",
            overfitting_flag,
        ],
    }
)
diagnostic_df

# %% [markdown] tags=[]
# 这一诊断与上方的稳定性分类分别从两个方向衡量离散程度，两者结果可能不同，但并不意味着哪一种有误。稳定性是在给定 alpha 的情况下，观察不同折之间的表现：它询问同一设定在不同时间段是否持续有效。三西格玛差距则跨越不同 alpha 比较各折平均得分：它询问排名最高的设定是否明显优于其他选项。
#
# 同一表现分布可能在不同 alpha 间较为平滑，却在各折间十分嘈杂；应重点留意这种组合。这意味着 alpha 曲线看起来井然有序、似乎足以支持自信选择，但曲线上各点背后的证据仍然薄弱。

# %% [markdown] tags=[]
# <a id="12-visualization"></a>
#
# ## 12. 可视化

# %% tags=[]
folds = list(range(1, len(single_results["ic"]) + 1))
x = np.arange(len(folds))
bar_w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# (a) IC 比较
axes[0].bar(
    x - bar_w / 2, single_results["ic"], bar_w, label="Single-Loop (Biased)", color=COLORS["blue"]
)
axes[0].bar(
    x + bar_w / 2, nested_results["ic"], bar_w, label="Nested (Unbiased)", color=COLORS["amber"]
)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"Fold {f}" for f in folds])
axes[0].set_ylabel("Information Coefficient")
axes[0].set_title("IC by fold, single-loop against nested")
axes[0].legend(frameon=False)

# (b) Alpha 选择
axes[1].semilogy(
    folds, single_results["best_alpha"], "o-", color=COLORS["blue"], label="Single-Loop"
)
axes[1].semilogy(folds, nested_results["best_alpha"], "s-", color=COLORS["amber"], label="Nested")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("Best Alpha (log)")
axes[1].set_title("Alpha chosen in each fold, by procedure")
axes[1].legend(frameon=False)

fig.suptitle("Single-loop and nested selection, fold by fold", fontsize=13)
show_with_alt(
    fig,
    "Two panels: paired bars of information coefficient per fold for the single-loop "
    "and nested protocols, and the alpha each protocol selected per fold on a log axis.",
)
# %% [markdown] tags=[]
# 左图展示在同一批数据上进行选择和评分所付出的代价。当两根柱子不同时，单层循环的得分更有利——在负值折上没那么负，在正值折上则更高；嵌套 CV 的得分则反映在看不到被评分外层折的前提下选定 alpha 后，该流程的实际表现。柱子相等时，两种流程恰好选择了同一个 alpha。
#
# 两者的差距只有一个原因，不在右图：单层循环流程在同一折上选择 alpha 并进行评分，因此部分得分反映了所选参数对该折的拟合程度。嵌套选择则在内层切分上挑选参数，并在选择过程从未见过的数据上评分；因此它估计的是整个流程，而非单个折的表现。
#
# 右图适合结合左图阅读，但不能单独证明选择偏差。它显示在这五折中，单层循环选择的 alpha 跨越多个数量级，而嵌套 CV 的选择则平稳得多。针对不同训练数据选择不同 alpha 是自适应流程的正常行为，本身并非缺陷——无论参数选择是否稳定，嵌套 CV 都会如实评估该流程；而若某流程每次都选择相同 alpha，只要是在评估折上选出的，依然会暴露于选择偏差之中。


# %% [markdown] tags=[]
# <a id="13-key-takeaways"></a>
#
# ## 13. 要点总结
#
# 1. **报告评估协议真正能支持的数值。** 在一组数据行上选择超参数后，再使用同一批数据计算得分，衡量的就是搜索过程。嵌套 CV 将外层测试折完全排除在选择之外，从而把两者分开。上方两个平均 IC 的差异，反映了这种分离在数值上的代价，以及它带来的可信度提升。
#
# 2. **所选参数的离散程度是关键信号。** 当搜索追随噪声时，各折的选择会不断变化，而数据中并无稳定规律支撑。像图 (b) 一样绘制每折选出的 alpha，比比较得分更容易发现这个问题。
#
# 3. **沿不同方向观察的两种离散诊断。** 固定 alpha 后比较折间变化，与比较不同 alpha 的折平均变化，回答的是不同问题。一个维度上平滑的表现分布，在另一个维度上仍可能主要由噪声决定。
#
# 4. **昂贵搜索前先进行宽范围网格扫描，是一种低成本保障。** 跨多个数量级扫描 alpha 只需一次运行，却能告诉我们该分布中是否存在值得继续搜索的平台区间。
#
# 5. **内外两层都需要清理区。** 内层切分的标签也会重叠，因此需要与外层相同的间隔；如果内层循环没有悄然生成任何数据折，搜索便无从优化，只能返回采样器首先尝试的参数。
#
# **参考**：Cawley 和 Talbot（2010）在多个数据集和模型类别上记录了相同的偏差机制。

# %% tags=[]
print("Hyperparameter selection analysis complete")
print(
    f"  Alpha grid: {len(ALPHAS)} levels evaluated, mean IC range "
    f"{alpha_stats['mean_ic'].min():.4f} to {alpha_stats['mean_ic'].max():.4f}"
)
print(f"  Single-loop mean IC: {single_mean_ic:+.4f}  |  Nested mean IC: {nested_mean_ic:+.4f}")
print(f"  HPO inflation:       {inflation_pct:+.1f}%")
print(f"  Stability label:     {stability_label}   |  Cross-alpha gap: {gap_sigma:.1f}σ")
