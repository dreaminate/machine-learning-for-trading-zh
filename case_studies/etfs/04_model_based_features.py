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
# # ETF：基于模型的特征（逐 Fold 时序模型）
#
# 本 notebook 拟合时序模型，并提取刻画市场潜在动态的特征。所有模型都**按 CV fold**
# 单独拟合，且只使用训练数据，从参数估计层面消除前视偏差。这里构建三类模型特征：
#
# 1. **HMM 状态识别**：对代表整体市场的 SPY 拟合二状态 Gaussian HMM，生成 filtered
#    （因果）概率、状态转换指标和状态持续时间特征。
# 2. **分数阶差分**：对覆盖主要资产类别的 10 只参考 ETF 执行保留记忆的平稳化变换。
# 3. **GARCH(1,1) 条件波动率**：逐 ETF 预测波动率，刻画各资产自身的风险动态。
#
# 输出的每一行都包含 `fold` 列，用于标识生成该特征的模型属于哪个 fold。
# 后续 CV 因此可以为每个 fold 使用对应且未泄漏的特征。
#
# ## 学习目标
#
# - 按 CV fold 拟合时序模型，避免参数估计层面的前视偏差
# - 使用 k-means 初始化和多次重启拟合二状态 HMM
# - 计算可用于生产的 filtered probability，而不是 smoothed probability
# - 根据 filtered probability 构建状态转换与持续时间特征
# - 按资产类别使用固定 $d$ 值执行分数阶差分
# - 使用冻结参数过滤方法，逐资产拟合 GARCH(1,1)
# - 将日期级和资产级特征合并为逐 fold 面板
#
# ## 教材对应内容
#
# 第 9 章第 9.1 节（分数阶差分）、第 9.3 节（GARCH）和第 9.5 节（状态特征）
#
# ## 前置条件
#
# - [`02_labels`](02_labels.ipynb)（生成标签 parquet 文件）
# - `03_financial_features.py`（生成 `features/financial.parquet`）

# %%
"""ETF 案例研究：逐 fold 计算 HMM、FFD 与 GARCH 模型特征。"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from ml4t.diagnostic.evaluation.stats import robust_ic
from ml4t.engineer.features.fdiff import ffdiff
from sklearn.cluster import KMeans

from data import load_etfs
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.paths import get_case_study_dir

warnings.filterwarnings("ignore")


# %% tags=["parameters"]
# 生产环境默认值：CI 运行时由 Papermill 注入覆盖参数。
START_DATE = None  # None 表示使用完整数据集。
N_RESTARTS = 10
GARCH_MIN_OBS = 504  # GARCH 拟合的最少观测数，约为 2 年。
MAX_SYMBOLS = 0  # 0 表示生产环境使用全部标的。

# %%
CASE_DIR = get_case_study_dir("etfs")

prices = load_etfs()
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} assets")

# %% [markdown]
# ## CV Fold 设置
#
# 从 `setup.yaml` 加载 walk-forward CV 划分，并增加一个 holdout fold。
# 所有时序模型都按 fold 单独拟合，且只使用训练数据。

# %%
# 生成 CV 划分。
cv_splits = generate_cv_splits(prices, case_study_id="etfs", label_buffer="21D")
eval_config = load_evaluation_config("etfs")

# 增加 holdout fold：使用 holdout 之前的全部数据拟合，并为 holdout 期间提取特征。
holdout_start = str(eval_config["holdout_start"])
holdout_end = str(eval_config.get("holdout_end", prices["timestamp"].max()))

# 最后一个 CV fold 的 val_end 是 holdout 之前的边界。
# 对 holdout fold，使用 holdout_start 之前的全部数据训练。
holdout_fold = {
    "fold": len(cv_splits),
    "train_start": cv_splits[0]["train_start"],
    "train_end": holdout_start,
    "val_start": holdout_start,
    "val_end": str(holdout_end),
}
all_folds = cv_splits + [holdout_fold]

n_cv = len(cv_splits)
n_total = len(all_folds)
print(f"CV folds: {n_cv}, plus holdout fold (fold {n_cv})")
for fold in all_folds:
    label = "HOLDOUT" if fold["fold"] == n_cv else f"Fold {fold['fold']}"
    print(
        f"  {label}: train {fold['train_start']}..{fold['train_end']}, "
        f"val {fold['val_start']}..{fold['val_end']}"
    )

# %% [markdown]
# ## 第 1 部分：HMM 状态识别
#
# 在每个 fold 内，使用 SPY 的收益率与波动率拟合二状态 Gaussian HMM。
# 状态分类由整体市场驱动，单只 ETF 继承同一市场状态。
#
# ### 为什么只使用 SPY
#
# 使用单一整体市场代理 SPY，而不是为每项资产单独拟合 HMM，原因如下：
# - 避免同时拟合 100 个独立 HMM 造成过拟合
# - 市场状态本身是市场层面现象，即 risk-on/risk-off
# - 所有 ETF 继承同一状态，保证截面一致性

# %%
spy_full = (
    prices.filter(pl.col("symbol") == "SPY")
    .sort("timestamp")
    .with_columns(
        log_ret=(pl.col("close").log().diff() * 100),
        vol_21d=(pl.col("close").log().diff().rolling_std(window_size=21) * 100 * np.sqrt(252)),
    )
    .drop_nulls()
)

print(
    f"SPY: {len(spy_full):,} observations ({spy_full['timestamp'].min()} to {spy_full['timestamp'].max()})"
)

# %% [markdown]
# ### 使用 K-Means 初始化 HMM
#
# 与随机初始化相比，k-means 聚类能够提供更合适的初始发射参数，
# 从而降低模型对局部最优解的敏感性。


# %%
def fit_hmm_kmeans_init(X: np.ndarray, n_states: int, random_state: int = 42) -> GaussianHMM:
    """使用 k-means 结果初始化并拟合 HMM。"""
    kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
    kmeans.fit(X)

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=200,
        random_state=random_state,
        init_params="st",  # 只初始化 startprob 与 transmat。
    )

    model.means_ = kmeans.cluster_centers_
    model.covars_ = np.array(
        [np.cov(X[kmeans.labels_ == k].T) + np.eye(X.shape[1]) * 1e-6 for k in range(n_states)]
    )

    model.fit(X)
    return model


# %% [markdown]
# ### 防止 Label Switching
#
# 按方差升序排列状态，使 State 0 始终表示低波动的平稳状态，
# State 1 始终表示高波动的压力状态。


# %%
def sort_states_by_variance(model: GaussianHMM) -> np.ndarray:
    """按方差升序排列 HMM 状态，保证标签含义一致。"""
    variances = np.array([np.trace(model.covars_[k]) for k in range(model.n_components)])
    return np.argsort(variances)  # 低波动状态在前。


def relabel_states(states: np.ndarray, probs: np.ndarray, order: np.ndarray) -> tuple:
    """按照给定顺序重新标记状态。"""
    inv_order = np.argsort(order)
    new_states = inv_order[states]
    new_probs = probs[:, order]
    return new_states, new_probs


# %% [markdown]
# ### Filtered Probability（无前视）
#
# 生产环境必须使用 **filtered probability** $P(z_t | x_{1:t})$，其条件只包含历史
# 与当前观测。hmmlearn 的 `predict_proba()` 返回 **smoothed probability**
# $P(z_t | x_{1:T})$，会使用未来数据并引入前视偏差。


# %%
def compute_filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """计算 filtered probability P(state_t | obs_{1:t})。

    使用 forward algorithm 计算后再进行归一化。
    """
    framelogprob = model._compute_log_likelihood(X)

    n_samples = X.shape[0]
    n_components = model.n_components

    log_startprob = np.log(model.startprob_ + 1e-300)
    log_transmat = np.log(model.transmat_ + 1e-300)

    # 在 log-domain 执行 forward pass，以提高数值稳定性。
    fwdlattice = np.zeros((n_samples, n_components))
    fwdlattice[0] = log_startprob + framelogprob[0]

    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )

    # 归一化后得到概率。
    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    filtered = np.exp(fwdlattice - log_normalizer)

    return filtered


# %% [markdown]
# ### 根据 Filtered Probability 构建状态特征
#
# 根据 filtered probability 构建三类特征：
# 1. **regime_prob_stress**：处于高波动状态的 filtered probability
# 2. **regime_transition**：压力状态概率的绝对变化，用于识别状态切换
# 3. **regime_duration**：距离上次状态变化的天数，用于刻画持续性


# %%
def derive_regime_features(
    timestamps: pl.Series,
    filtered_probs: np.ndarray,
    states: np.ndarray,
    order: np.ndarray,
) -> pl.DataFrame:
    """根据单个 fold 窗口的 HMM 输出构建状态特征。"""
    states_sorted, filtered_sorted = relabel_states(states, filtered_probs, order)

    regime_prob_stress = filtered_sorted[:, 1]  # P(高波动状态)。

    # 状态转换：压力状态概率的 1 日绝对变化。
    regime_transition = np.abs(np.diff(regime_prob_stress, prepend=regime_prob_stress[0]))

    # 状态持续时间：距离上次状态变化的天数。
    regime_duration = np.zeros(len(states_sorted))
    current_run = 0
    for i in range(len(states_sorted)):
        if i == 0 or states_sorted[i] != states_sorted[i - 1]:
            current_run = 1
        else:
            current_run += 1
        regime_duration[i] = current_run

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "regime_prob_stress": regime_prob_stress,
            "regime_transition": regime_transition,
            "regime_log_duration": np.log1p(regime_duration),
        }
    )


# %% [markdown]
# ### 用于说明的全样本 HMM 拟合
#
# 进入逐 fold 循环前，先拟合一个全样本 HMM，仅用于可视化。该模型展示 SPY 上的
# 状态叠加效果，并帮助检查方法是否合理。**这些特征不会写入最终输出。**

# %%
N_STATES = 2
X_full = spy_full.select(["log_ret", "vol_21d"]).to_numpy()

best_model_illustrative = None
best_ll = -np.inf

for seed in range(N_RESTARTS):
    try:
        model = fit_hmm_kmeans_init(X_full, n_states=N_STATES, random_state=seed)
        ll = model.score(X_full)
        if ll > best_ll:
            best_ll = ll
            best_model_illustrative = model
    except Exception:
        continue

print(f"Illustrative full-sample HMM: best log-likelihood = {best_ll:.1f}")

order_illustrative = sort_states_by_variance(best_model_illustrative)
filtered_illustrative = compute_filtered_probs(best_model_illustrative, X_full)
states_illustrative = best_model_illustrative.predict(X_full)
states_sorted_ill, _ = relabel_states(
    states_illustrative, filtered_illustrative, order_illustrative
)

for k in range(N_STATES):
    mask = states_sorted_ill == k
    label = "Low-Vol" if k == 0 else "High-Vol"
    mean_ret = X_full[mask, 0].mean()
    mean_vol = X_full[mask, 1].mean()
    pct = mask.mean()
    print(f"State {k} ({label}): {pct:.1%} of time, mean ret={mean_ret:.3f}%, vol={mean_vol:.1f}%")

# %% [markdown]
# ### SPY 状态叠加图（仅作说明）
#
# 在 SPY 累计收益率上标出压力期，用于检查 HMM 是否识别出 GFC、COVID 和
# 2022 年利率冲击等已知市场阶段。

# %%
spy_cum = spy_full.with_columns(cum_ret=(pl.col("close") / pl.col("close").first() - 1) * 100)

fig_regime, ax = plt.subplots(figsize=(12, 5))
dates = spy_cum["timestamp"].to_numpy()
cum_ret = spy_cum["cum_ret"].to_numpy()
ax.plot(dates, cum_ret, linewidth=0.8, color="0.3")

# 标出压力状态区间。
stressed = states_sorted_ill == 1
in_stress = False
start = None
for i in range(len(stressed)):
    if stressed[i] and not in_stress:
        start = dates[i]
        in_stress = True
    elif not stressed[i] and in_stress:
        ax.axvspan(start, dates[i], alpha=0.15, color="red", linewidth=0)
        in_stress = False
if in_stress:
    ax.axvspan(start, dates[-1], alpha=0.15, color="red", linewidth=0)

ax.set_ylabel("Cumulative Return (%)")
ax.set_title("SPY with HMM Stress Regimes (full-sample illustrative)")
fig_regime.tight_layout()
plt.show()

# %% [markdown]
# ### 逐 Fold 拟合 HMM
#
# 对每个 fold，只使用**训练数据**拟合 HMM，再对完整 fold 窗口（从 train_start 到
# val_end）应用 forward algorithm，计算 filtered probability。模型参数 $\theta$
# 完全由训练观测估计，从而消除参数层面的前视偏差。

# %%
hmm_fold_results = []

for fold in all_folds:
    fold_idx = fold["fold"]
    train_start, train_end = fold["train_start"], fold["train_end"]
    val_end = fold["val_end"]

    # 使用训练数据拟合 HMM 参数。
    spy_train = spy_full.filter(
        (pl.col("timestamp") >= pl.lit(train_start).cast(pl.Date))
        & (pl.col("timestamp") < pl.lit(train_end).cast(pl.Date))
    )
    X_train = spy_train.select(["log_ret", "vol_21d"]).to_numpy()

    if len(X_train) < 252:
        print(
            f"  Fold {fold_idx}: insufficient SPY training data ({len(X_train)} obs), skipping HMM"
        )
        continue

    # 在训练数据上通过多次重启拟合 HMM。
    best_fold_model = None
    best_fold_ll = -np.inf
    for seed in range(N_RESTARTS):
        try:
            m = fit_hmm_kmeans_init(X_train, n_states=N_STATES, random_state=seed)
            ll = m.score(X_train)
            if ll > best_fold_ll:
                best_fold_ll = ll
                best_fold_model = m
        except Exception:
            continue

    if best_fold_model is None:
        print(f"  Fold {fold_idx}: HMM fitting failed")
        continue

    order = sort_states_by_variance(best_fold_model)

    # 在完整 fold 窗口（train_start 至 val_end）上计算 filtered probability。
    spy_fold = spy_full.filter(
        (pl.col("timestamp") >= pl.lit(train_start).cast(pl.Date))
        & (pl.col("timestamp") <= pl.lit(val_end).cast(pl.Date))
    )
    X_fold = spy_fold.select(["log_ret", "vol_21d"]).to_numpy()

    filtered = compute_filtered_probs(best_fold_model, X_fold)
    states = best_fold_model.predict(X_fold)

    regime_df = derive_regime_features(spy_fold["timestamp"], filtered, states, order)
    regime_df = regime_df.with_columns(pl.lit(fold_idx).alias("fold"))

    hmm_fold_results.append(regime_df)
    print(
        f"  Fold {fold_idx}: HMM LL={best_fold_ll:.1f}, {len(regime_df)} dates, "
        f"stress={regime_df['regime_prob_stress'].mean():.3f}"
    )

hmm_features = (
    pl.concat(hmm_fold_results)
    if hmm_fold_results
    else pl.DataFrame(schema={"timestamp": pl.Date, "fold": pl.Int64})
)
n_hmm_folds = hmm_features["fold"].n_unique() if len(hmm_features) > 0 else 0
print(f"\nHMM features: {len(hmm_features):,} rows across {n_hmm_folds} folds")

# %% [markdown]
# ## 第 2 部分：分数阶差分（逐 Fold）
#
# 分数阶差分在实现平稳性的同时保留长期记忆。这里按资产类别为 $d$ 指定固定值，
# 并应用于覆盖投资范围内主要资产类别的 10 只参考 ETF。
#
# **为什么固定 $d$？** 预先指定 $d$ 可以完全避免参数估计中的前视问题，因为不存在
# 依赖数据的优化，变换过程完全机械。仍然按 fold 单独计算，是为了让每个 fold 窗口
# 都从自己的 `train_start` 开始形成干净序列。
#
# | 资产类别 | 参考 ETF | $d$ |
# |----------|----------|-----|
# | 美国股票 | SPY, QQQ, IWM | 0.4 |
# | 国际股票 | EFA, EEM | 0.4 |
# | 固定收益 | TLT | 0.5 |
# | 黄金 | GLD | 0.4 |
# | 房地产 | VNQ | 0.4 |
# | 高收益债 | HYG | 0.5 |
# | 投资级债 | LQD | 0.5 |

# %%
REFERENCE_ETFS = {
    "SPY": 0.4,  # 美国大盘股
    "QQQ": 0.4,  # 美国科技股
    "IWM": 0.4,  # 美国小盘股
    "EFA": 0.4,  # 国际发达市场
    "EEM": 0.4,  # 新兴市场
    "TLT": 0.5,  # 长期美国国债
    "GLD": 0.4,  # 黄金
    "VNQ": 0.4,  # 房地产
    "HYG": 0.5,  # 高收益债
    "LQD": 0.5,  # 投资级债
}

# %% [markdown]
# ### 逐 Fold 应用 FFD
#
# 对每个 fold，在 train_start 至 val_end 的窗口内应用分数阶差分。FFD 滤波器使用
# 固定宽度的历史权重窗口，因此只需要起始预热期，不涉及拟合。逐 fold 计算可以防止
# 预热期样本损失跨越 fold 边界并造成信息泄漏。

# %%
ffd_fold_results = []

for fold in all_folds:
    fold_idx = fold["fold"]
    train_start = fold["train_start"]
    val_end = fold["val_end"]

    fold_frames = []
    for symbol, d in REFERENCE_ETFS.items():
        etf = (
            prices.filter(
                (pl.col("symbol") == symbol)
                & (pl.col("timestamp") >= pl.lit(train_start).cast(pl.Date))
                & (pl.col("timestamp") <= pl.lit(val_end).cast(pl.Date))
            )
            .sort("timestamp")
            .select(["timestamp", "close"])
        )

        if len(etf) == 0:
            continue

        log_close = etf["close"].log()
        ffd_series = ffdiff(log_close, d=d)

        ffd_df = pl.DataFrame(
            {
                "timestamp": etf["timestamp"],
                f"ffd_{symbol.lower()}": ffd_series,
            }
        ).drop_nulls()

        fold_frames.append(ffd_df)

    if fold_frames:
        ffd_fold = fold_frames[0]
        for df in fold_frames[1:]:
            ffd_fold = ffd_fold.join(df, on="timestamp", how="outer_coalesce")
        ffd_fold = ffd_fold.sort("timestamp").with_columns(pl.lit(fold_idx).alias("fold"))
        ffd_fold_results.append(ffd_fold)
        ffd_cols = [c for c in ffd_fold.columns if c.startswith("ffd_")]
        print(f"  Fold {fold_idx}: FFD {len(ffd_cols)} series, {len(ffd_fold):,} dates")
    else:
        print(f"  Fold {fold_idx}: no FFD series produced (no qualifying ETFs)")

ffd_features = pl.concat(ffd_fold_results) if ffd_fold_results else pl.DataFrame()
ffd_col_names = [c for c in ffd_features.columns if c.startswith("ffd_")]
print(f"\nFFD features: {len(ffd_col_names)} series, {len(ffd_features):,} rows across folds")

# %% [markdown]
# ## 第 3 部分：逐 ETF 的 GARCH(1,1)（逐 Fold）
#
# 对每个 fold，使用各 ETF 的**训练期收益率**拟合 GARCH(1,1)，再通过
# `model.fix(params)` 在完整 fold 窗口（训练期至 val_end）运行方差递推，
# 且不重新估计参数。这属于 **fit-then-filter** 范式：参数只来自训练数据，
# 但条件波动率会覆盖窗口中的每个日期。
#
# `fix()` 将冻结参数应用于新数据序列。在参数固定的条件下，得到的因果条件波动率路径
# $\sigma_t$ 只依赖历史收益率。

# %%
all_symbols = sorted(prices["symbol"].unique().to_list())
if MAX_SYMBOLS > 0:
    all_symbols = all_symbols[:MAX_SYMBOLS]

print(f"Fitting GARCH(1,1) on {len(all_symbols)} ETFs across {len(all_folds)} folds...")


# %%
def fit_garch_fold(
    prices_df: pl.DataFrame,
    symbols: list[str],
    fold: dict,
    min_obs: int,
) -> pl.DataFrame:
    """在单个 fold 内逐标的拟合 GARCH(1,1)。

    参数
    ----
    prices_df : pl.DataFrame
        包含 timestamp、symbol 和 close 列的完整价格面板。
    symbols : list[str]
        待拟合标的列表。
    fold : dict
        包含 train_start、train_end 和 val_end 键的 fold 字典。
    min_obs : int
        GARCH 拟合所需的最少训练观测数。

    返回
    ----
    pl.DataFrame
        完整 fold 窗口的条件波动率，并包含 fold 列。
    """
    fold_idx = fold["fold"]
    train_start = fold["train_start"]
    train_end = fold["train_end"]
    val_end = fold["val_end"]

    results = []
    n_success = 0
    n_fail = 0

    for sym in symbols:
        # 获取完整 fold 窗口数据（train_start 至 val_end）。
        sym_data = (
            prices_df.filter(
                (pl.col("symbol") == sym)
                & (pl.col("timestamp") >= pl.lit(train_start).cast(pl.Date))
                & (pl.col("timestamp") <= pl.lit(val_end).cast(pl.Date))
            )
            .sort("timestamp")
            .with_columns(ret=pl.col("close").pct_change())
            .drop_nulls(subset=["ret"])
        )

        # 仅保留训练期收益率。
        train_data = sym_data.filter(pl.col("timestamp") < pl.lit(train_end).cast(pl.Date))

        if len(train_data) < min_obs:
            n_fail += 1
            continue

        train_returns_pct = (train_data["ret"] * 100).to_numpy()

        try:
            # 在训练数据上拟合。
            train_model = arch_model(
                train_returns_pct,
                mean="Constant",
                vol="GARCH",
                p=1,
                q=1,
                dist="Normal",
            )
            train_result = train_model.fit(disp="off", show_warning=False)

            # 将冻结参数应用于完整 fold 窗口。
            full_returns_pct = (sym_data["ret"] * 100).to_numpy()
            full_model = arch_model(
                full_returns_pct,
                mean="Constant",
                vol="GARCH",
                p=1,
                q=1,
                dist="Normal",
            )
            filtered = full_model.fix(train_result.params)

            # 计算年化条件波动率，输入为百分数形式的日收益率。
            cond_vol_ann = filtered.conditional_volatility * np.sqrt(252) / 100

            sym_result = pl.DataFrame(
                {
                    "timestamp": sym_data["timestamp"].to_list(),
                    "symbol": [sym] * len(sym_data),
                    "garch_cond_vol": cond_vol_ann,
                    "fold": [fold_idx] * len(sym_data),
                }
            ).drop_nulls()

            if len(sym_result) > 0:
                results.append(sym_result)
                n_success += 1
        except Exception:
            n_fail += 1

    print(f"  Fold {fold_idx} GARCH: {n_success}/{len(symbols)} fitted, {n_fail} failed/skipped")
    return pl.concat(results) if results else pl.DataFrame()


# %%
garch_fold_results = []

for fold in all_folds:
    garch_fold = fit_garch_fold(prices, all_symbols, fold, GARCH_MIN_OBS)
    if len(garch_fold) > 0:
        garch_fold_results.append(garch_fold)

garch_df = pl.concat(garch_fold_results) if garch_fold_results else pl.DataFrame()
garch_cols = ["garch_cond_vol"]

if len(garch_df) > 0:
    n_syms = garch_df["symbol"].n_unique()
    print(
        f"\nGARCH features: {len(garch_df):,} rows, {n_syms} assets, {garch_df['fold'].n_unique()} folds"
    )
    print(
        f"  Conditional vol: mean={garch_df['garch_cond_vol'].mean():.3f}, "
        f"std={garch_df['garch_cond_vol'].std():.3f}"
    )

# %% [markdown]
# ## 第 4 部分：合并并扩展为逐 Fold 面板
#
# HMM 状态特征与 FFD 特征属于日期级特征，即每个日期只有一个值、由全部 ETF 共享；
# GARCH 特征则属于资产级特征。对每个 fold，将日期级特征扩展至全部标的，再与逐资产
# GARCH 特征连接，生成 `(fold, timestamp, symbol)` 面板。

# %%
fold_panels = []

for fold in all_folds:
    fold_idx = fold["fold"]
    train_start = fold["train_start"]
    val_end = fold["val_end"]

    # 获取该 fold 日期范围内的面板骨架。
    fold_skeleton = (
        prices.filter(
            (pl.col("timestamp") >= pl.lit(train_start).cast(pl.Date))
            & (pl.col("timestamp") <= pl.lit(val_end).cast(pl.Date))
        )
        .select(["timestamp", "symbol"])
        .unique()
        .sort(["timestamp", "symbol"])
        .with_columns(pl.lit(fold_idx).alias("fold"))
    )

    # 获取该 fold 的日期级特征。
    fold_hmm = (
        hmm_features.filter(pl.col("fold") == fold_idx).drop("fold")
        if len(hmm_features) > 0
        else pl.DataFrame()
    )
    fold_ffd = (
        ffd_features.filter(pl.col("fold") == fold_idx).drop("fold")
        if len(ffd_features) > 0
        else pl.DataFrame()
    )

    # 合并日期级特征。
    if len(fold_hmm) > 0 and len(fold_ffd) > 0:
        date_level = fold_hmm.join(fold_ffd, on="timestamp", how="outer_coalesce")
    elif len(fold_hmm) > 0:
        date_level = fold_hmm
    elif len(fold_ffd) > 0:
        date_level = fold_ffd
    else:
        date_level = pl.DataFrame()

    # 将日期级特征扩展至全部资产。
    if len(date_level) > 0:
        panel = fold_skeleton.join(date_level, on="timestamp", how="left")
    else:
        panel = fold_skeleton

    # 连接逐资产 GARCH 特征。
    if len(garch_df) > 0:
        fold_garch = garch_df.filter(pl.col("fold") == fold_idx).drop("fold")
        panel = panel.join(fold_garch, on=["timestamp", "symbol"], how="left")

    fold_panels.append(panel)

temporal = pl.concat(fold_panels).sort(["fold", "timestamp", "symbol"])

temporal_cols = [c for c in temporal.columns if c not in ("timestamp", "symbol", "fold")]
print(f"Combined model-based features: {len(temporal_cols)} columns, {len(temporal):,} rows")
print(f"  Assets: {temporal['symbol'].n_unique()}, Folds: {temporal['fold'].n_unique()}")

# %% [markdown]
# ### 质量检查
#
# 检查时序特征的覆盖率和分布是否合理。

# %%
for col in temporal_cols:
    valid = temporal[col].drop_nulls().len()
    total = len(temporal)
    mean = temporal[col].drop_nulls().mean()
    std = temporal[col].drop_nulls().std()
    print(f"  {col:30s}: {valid:,}/{total:,} valid, mean={mean:.4f}, std={std:.4f}")

# %% [markdown]
# ### 逐 Fold 特征稳定性
#
# 检查 HMM 与 GARCH 特征在不同 folds 间是否稳定。训练窗口彼此重叠时，
# 模型参数不应出现剧烈漂移。

# %%
print("\nPer-fold feature means:")
fold_summary = (
    temporal.group_by("fold")
    .agg([pl.col(c).mean().alias(f"mean_{c}") for c in temporal_cols])
    .sort("fold")
)
print(fold_summary)

# %% [markdown]
# ## 保存研究产物

# %%
FEATURES_DIR = CASE_DIR / "features"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
temporal.write_parquet(FEATURES_DIR / "model_based.parquet")
print(
    f"Saved: {FEATURES_DIR / 'model_based.parquet'} "
    f"({len(temporal):,} rows, {len(temporal_cols)} features + fold column)"
)

# %% [markdown]
# ## 增量评估
#
# 每个 fold 只使用**验证期数据**评估特征质量。资产级特征计算截面 Spearman IC，
# 日期级特征计算时间序列 IC。

# %%
labels = pl.read_parquet(CASE_DIR / "labels" / "fwd_ret_21d.parquet")
label_col = "fwd_ret_21d"

# 只在验证期评估，不使用训练期。
val_rows = []
for fold in all_folds:
    fold_idx = fold["fold"]
    val_start = fold["val_start"]
    val_end = fold["val_end"]
    fold_val = temporal.filter(
        (pl.col("fold") == fold_idx)
        & (pl.col("timestamp") >= pl.lit(val_start).cast(pl.Date))
        & (pl.col("timestamp") <= pl.lit(val_end).cast(pl.Date))
    )
    val_rows.append(fold_val)

val_temporal = pl.concat(val_rows) if val_rows else temporal

eval_df = val_temporal.join(labels, on=["timestamp", "symbol"], how="inner").drop_nulls(
    subset=[label_col]
)
print(
    f"Evaluation panel (val periods only): {len(eval_df):,} rows, {eval_df['symbol'].n_unique()} assets"
)

# %% [markdown]
# ### 资产级特征的截面 IC

# %%
temporal_ic = {}

# 资产级特征：计算每个日期的截面秩相关 IC。
per_asset_features = [c for c in temporal_cols if c in garch_cols]
date_level_features = [c for c in temporal_cols if c not in garch_cols]

for feat in per_asset_features:
    ic_series = (
        eval_df.filter(pl.col(feat).is_not_null())
        .with_columns(
            pl.col(feat).rank(method="average").over("timestamp").alias("_feat_rank"),
            pl.col(label_col).rank(method="average").over("timestamp").alias("_label_rank"),
        )
        .group_by("timestamp")
        .agg(pl.corr("_feat_rank", "_label_rank").alias("ic"))
        .sort("timestamp")
    )
    ics = ic_series["ic"].drop_nulls().to_numpy()
    if len(ics) > 50:
        temporal_ic[feat] = {
            "ic": float(np.nanmean(ics)),
            "t_stat": float(np.nanmean(ics) / (np.nanstd(ics) / np.sqrt(len(ics)))),
            "p_value": None,
            "bootstrap_std": float(np.nanstd(ics)),
        }

# %% [markdown]
# ### 日期级特征的时间序列 IC
#
# HMM、FFD 等日期级特征在同一日期对全部标的取值相同，因此截面 IC 按定义为 0。
# 这里使用它们与截面平均收益率之间的时间序列相关性进行评估。

# %%
avg_ret = (
    eval_df.group_by("timestamp")
    .agg(pl.col(label_col).mean().alias("avg_fwd_ret"))
    .sort("timestamp")
)

date_features = (
    val_temporal.select(["timestamp"] + date_level_features)
    .unique(subset=["timestamp"])
    .sort("timestamp")
)
eval_ts = date_features.join(avg_ret, on="timestamp", how="inner").drop_nulls()

for feat in date_level_features:
    x = eval_ts[feat].to_numpy()
    y = eval_ts["avg_fwd_ret"].to_numpy()
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < 50:
        continue
    result = robust_ic(x[valid], y[valid], return_details=True)
    temporal_ic[feat] = result

# %%
temporal_eval = pl.DataFrame(
    [
        {
            "feature": feat,
            "ic": stats["ic"],
            "t_stat": stats.get("t_stat", 0.0),
            "p_value": stats.get("p_value"),
            "bootstrap_se": stats.get("bootstrap_std", stats.get("bootstrap_se", 0.0)),
        }
        for feat, stats in temporal_ic.items()
    ]
).sort("ic", descending=True)

print("\nModel-Based Feature Evaluation (validation periods only):")
print(temporal_eval)

# %% [markdown]
# **结果解读**：GARCH 条件波动率使用截面 IC 评估，即检验预测波动率越高是否对应
# 越低的后续收益。HMM、FFD 等日期级特征则使用相对于市场平均收益的时间序列 IC。
# 两类特征通过不同渠道提供信息：GARCH 可以区分不同资产，状态特征则支持条件策略，
# 例如在压力状态下降低风险敞口。
#
# 由于全部特征均按 fold 计算，参数也只来自训练数据，因此这些 IC 反映的是实际样本外
# 信号强度，而不是样本内拟合质量。

# %% [markdown]
# ## 主要结论
#
# 1. **逐 fold 拟合消除参数前视**：HMM 与 GARCH 参数只使用各 fold 的训练窗口估计。
#    输出中的 `fold` 列使后续模型能够为每个 CV fold 使用对应特征。
# 2. **整体市场 HMM**：SPY 的二状态 Gaussian HMM 用于识别全市场 risk-on/risk-off
#    状态，全部 ETF 继承同一状态。
# 3. **Filtered probability**：只使用 forward algorithm；smoothed probability
#    会使用未来数据，引入观测层面的前视偏差。
# 4. **防止 label switching**：按方差对状态排序，保证所有 folds 中
#    State 0 表示平稳状态、State 1 表示压力状态。
# 5. **GARCH fit-then-filter**：`model.fix(params)` 将冻结的训练参数应用于完整 fold
#    窗口，无需重新估计即可生成因果条件波动率。
# 6. **分数阶差分**：按资产类别固定 $d$，股票为 0.4、固定收益为 0.5，不需要拟合；
#    仍按 fold 窗口计算，以正确处理预热期。
# 7. **逐 ETF GARCH**：条件波动率刻画资产自身的风险动态，因而具备截面区分能力；
#    日期级特征则由全部 ETF 共享。
# 8. **Holdout fold**：专用 holdout fold 使用 holdout 之前的全部数据拟合，
#    为最终样本外评估生成特征。
#
# **下一步**：第 11 章模型将连接第 8 章金融特征与第 9 章模型特征，并使用 `fold` 列
# 确保每个 CV fold 只使用基于训练数据拟合的时序特征。
