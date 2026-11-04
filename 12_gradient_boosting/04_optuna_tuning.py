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
# <a id="hyperparameter-tuning-with-optuna"></a>
#
# # 使用 Optuna 调优超参数
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.4 节**：使用 Optuna 进行高级超参数调优
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 使用 Optuna 的贝叶斯优化框架和 TPE，在 ETF 案例中演示高效的超参数优化。内容涵盖带剪枝与提前停止的单折调优，并进一步扩展到平均 walk-forward HPO；第 12.4 节推荐金融数据使用这一方法。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 使用 Optuna 的 define-by-run API 调优 LightGBM 超参数
# - 使用提前停止和 MedianPruner 减少无效计算
# - 使用平均 walk-forward 评估实施考虑时间序列结构的调优
# - 解读超参数重要性排名
# - 在留出数据上比较默认模型与调优模型的表现
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.4 节**：TPE、剪枝、GBM 调优策略、考虑时间序列结构的调优
# - **相关内容**：`07_hpo_comparison`（网格搜索与 Optuna 比较）、`06_optuna_multi_asset`（多目标优化）

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %%
"""使用 Optuna 调优超参数：通过 TPE 和剪枝优化 GBM。"""

import time
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# LightGBM 在带 eval_set 的数组上拟合时会记录合成特征名；之后对不含可比较特征名的数组进行 predict 时，sklearn 会反复发出警告。仅屏蔽这条具体消息，不屏蔽整个警告类别，因为模型拟合和预测不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

import lightgbm as lgb
import optuna
from lightgbm import LGBMRegressor
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler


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


from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% tags=["parameters"]
N_TRIALS = 50
# 0 = 对 walk-forward HPO 使用全部数据折
MAX_FOLDS = 0
SEED = 42


# %%
set_global_seeds(SEED)
# %% [markdown]
# <a id="2-load-etf-features"></a>
#
# ## 2. 加载 ETF 特征

# %%
mds = load_modeling_dataset("etfs", "fwd_ret_21d")
df = mds.dataset.to_pandas()
date_col = mds.date_col
FEATURE_COLS = mds.feature_names

n_folds = len(mds.splits)
if MAX_FOLDS > 0:
    n_folds = min(n_folds, MAX_FOLDS)

# 测试集是 `setup.yaml` 中声明的案例留出集；每个 walk-forward 折都在其开始前结束，因此搜索过程不会接触测试集。
eval_cfg = load_evaluation_config("etfs")
holdout_start = pd.Timestamp(eval_cfg["holdout_start"])
holdout_end = pd.Timestamp(eval_cfg["holdout_end"])
LABEL_HORIZON = 21  # 与 fwd_ret_21d 相符的交易日数

# 隔离期：日期 d 的标签在 LABEL_HORIZON 个交易日后才确定，因此验证集最后一个可用日期必须比留出集开始日期提前相同的交易日数。索引 -(LABEL_HORIZON + 1) 对应该日期；索引 -LABEL_HORIZON 则会落在留出集首日。
pre_holdout_dates = np.sort(df.loc[df[date_col] < holdout_start, date_col].unique())
val_embargo_cutoff = pd.Timestamp(pre_holdout_dates[-(LABEL_HORIZON + 1)])

# 单折示例使用最近的 walk-forward 折（折 0）；验证集取折 0 的验证窗口，并根据上方隔离截止日期进行裁剪。
split0 = mds.splits[0]

train_mask = (df[date_col] >= split0["train_start"]) & (df[date_col] <= split0["train_end"])
val_end = min(pd.Timestamp(split0["val_end"]), val_embargo_cutoff)
val_mask = (df[date_col] >= split0["val_start"]) & (df[date_col] <= val_end)
test_mask = (df[date_col] >= holdout_start) & (df[date_col] <= holdout_end)

primary_entity_col = mds.entity_cols[0]

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_val = df.loc[val_mask, FEATURE_COLS].values
y_val = df.loc[val_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values
dates_val = df.loc[val_mask, date_col].values
symbols_val = df.loc[val_mask, primary_entity_col].values
dates_test = df.loc[test_mask, date_col].values
symbols_test = df.loc[test_mask, primary_entity_col].values

# 删除 NaN 标签
valid = np.isfinite(y_train)
X_train, y_train = X_train[valid], y_train[valid]
valid = np.isfinite(y_val)
X_val, y_val = X_val[valid], y_val[valid]
dates_val, symbols_val = dates_val[valid], symbols_val[valid]
valid = np.isfinite(y_test)
X_test, y_test = X_test[valid], y_test[valid]
dates_test, symbols_test = dates_test[valid], symbols_test[valid]

print(f"ETFs: {len(FEATURE_COLS)} features, N_TRIALS: {N_TRIALS}")
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test (holdout): {len(X_test):,}")
print(f"Holdout window: {holdout_start.date()} → {holdout_end.date()}")
print(f"Walk-forward folds available: {len(mds.splits)} (using {n_folds})")


# %% [markdown]
# <a id="3-lightgbm-hyperparameters-what-to-tune"></a>
#
# ## 3. LightGBM 超参数：调优哪些参数
#
# 参数类别及其影响的详细讨论见第 12.4 节。关键在于：在信噪比较低的情况下，**正则化参数对样本外表现的影响往往最大**。
#
# 下方目标函数中的 `suggest_*` 调用定义了参数范围，因此本表说明每个参数的作用，而不重复可能与代码不一致的边界值。
#
# <a id="structure"></a>
#
# ### 结构参数
#
# | 参数 | 作用 |
# |-----------|--------|
# | `num_leaves` | 树复杂度：叶节点越多，可拟合内容越多，也越容易过拟合 |
# | `learning_rate` | 步长；保持较低，并通过提前停止确定迭代轮数 |
# | `max_depth` | 对按叶节点生长施加的第二项约束 |
# | `min_child_samples` | 叶节点所需的最少行数；取值越大，拟合越平滑 |
#
# <a id="regularization"></a>
#
# ### 正则化参数
#
# | 参数 | 作用 |
# |-----------|--------|
# | `reg_alpha`（L1） | 对叶节点权重施加 Lasso 惩罚 |
# | `reg_lambda`（L2） | 对叶节点权重施加 Ridge 惩罚 |
# | `subsample` | 每棵树的行抽样比例 |
# | `colsample_bytree` | 每棵树的列抽样比例 |

# %% [markdown]
# <a id="4-define-objective-with-early-stopping-and-pruning"></a>
#
# ## 4. 定义带提前停止和剪枝的目标函数
#
# Optuna 的 **define-by-run** API 会在目标函数中动态定义搜索空间。我们另外加入两种效率机制：
#
# - **提前停止**：LightGBM 监控验证损失，表现趋于平稳时停止增加树的数量。因此我们将 `n_estimators` 设得较高，再由回调函数确定实际树数。
# - **剪枝**：若某试验在相同 boosting 步骤上的验证 IC 低于中位数，Optuna 的 `MedianPruner` 会终止该试验。现成的 `optuna_integration.LightGBMPruningCallback` 只支持损失类指标（即最小化目标），因此我们编写了一个小型自定义回调，每隔 `report_every` 轮 boosting 报告一次横截面 IC。


# %%
class ICPruningCallback:
    """向 Optuna 试验报告验证集 IC 的 LightGBM 回调函数。

    每隔 `report_every` 轮报告一次（每轮预测的开销较高）。遵循研究中 MAXIMIZE 的方向：当该试验报告的 IC 低于当前中位数时，`should_prune()` 将触发。
    """

    def __init__(self, trial, X_eval, y_eval, dates_eval, symbols_eval, report_every=20):
        self.trial = trial
        self.X_eval = X_eval
        self.y_eval = y_eval
        self.dates_eval = dates_eval
        self.symbols_eval = symbols_eval
        self.report_every = report_every

    def __call__(self, env):
        if (env.iteration + 1) % self.report_every != 0:
            return
        y_pred = env.model.predict(self.X_eval)
        ic = cross_sectional_ic_mean(self.y_eval, y_pred, self.dates_eval, self.symbols_eval)
        if not np.isfinite(ic):
            return
        self.trial.report(ic, step=env.iteration)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


# %%
def objective(trial: optuna.Trial) -> float:
    """带提前停止和基于 IC 剪枝的 Optuna 目标函数。"""
    params: dict[str, Any] = {
        "n_estimators": 500,  # 作为上限；通过提前停止确定实际树数
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    callbacks = [
        lgb.early_stopping(50, verbose=False),
        lgb.log_evaluation(period=0),
        ICPruningCallback(trial, X_val, y_val, dates_val, symbols_val, report_every=20),
    ]

    model = LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
    )

    y_pred = model.predict(X_val)
    ic = cross_sectional_ic_mean(y_val, y_pred, dates_val, symbols_val)
    if not np.isfinite(ic):
        # IC 未定义不应视作 -1 分；该分值代表完美的反向排序，会成为强烈的错误信号。
        # IC 未定义表示没有任何验证日期包含足够不同的预测值以进行排序，因此该试验没有有效结果，应予剪枝。
        raise optuna.TrialPruned
    return ic


# %% [markdown]
# <a id="5-run-optimization-study"></a>
#
# ## 5. 运行优化研究
#
# TPE（Tree-structured Parzen Estimator）分别为表现良好和较差的超参数建立密度估计，并将评估集中在有希望的区域。`MedianPruner` 会在每个 boosting 步骤终止表现低于中位数的试验。

# %%
study = optuna.create_study(
    direction="maximize",
    sampler=TPESampler(seed=SEED),
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
)

start_time = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
study_time = time.time() - start_time

n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])

print(f"Best trial: #{study.best_trial.number}, IC: {study.best_value:.4f}")
print(f"Completed: {n_complete}, Pruned: {n_pruned} ({100 * n_pruned / N_TRIALS:.0f}%)")
print(f"Wall time: {study_time:.1f}s")

# %% [markdown]
# **剪枝效果**：提前终止的试验可释放计算预算，用于更有希望的配置。剪枝比例和节省的实际运行时间取决于信噪比：目标越嘈杂，剪枝就越积极。

# %% [markdown]
# <a id="6-best-hyperparameters"></a>
#
# ## 6. 最佳超参数

# %%
best_params_df = pl.DataFrame(
    [
        {"parameter": k, "value": f"{v:.4f}" if isinstance(v, float) else str(v)}
        for k, v in study.best_params.items()
    ]
)
best_params_df

# %% [markdown]
# <a id="7-compare-default-vs-tuned-model"></a>
#
# ## 7. 比较默认模型和调优模型

# %%
# 默认 LightGBM
default_model = LGBMRegressor(
    n_estimators=100, max_depth=4, learning_rate=0.1, random_state=SEED, verbose=-1
)
default_model.fit(X_train, y_train)

# 调优后的模型（在验证集上启用提前停止重新训练）
tuned_params: dict[str, Any] = {
    **study.best_params,
    "n_estimators": 500,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": -1,
}
tuned_model = LGBMRegressor(**tuned_params)
tuned_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
)

# %%
comparison = pl.DataFrame(
    {
        "model": ["Default", "Tuned (Optuna)"],
        "val_ic": [
            round(
                cross_sectional_ic_mean(
                    y_val, default_model.predict(X_val), dates_val, symbols_val
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(y_val, tuned_model.predict(X_val), dates_val, symbols_val),
                4,
            ),
        ],
        "test_ic": [
            round(
                cross_sectional_ic_mean(
                    y_test, default_model.predict(X_test), dates_test, symbols_test
                ),
                4,
            ),
            round(
                cross_sectional_ic_mean(
                    y_test, tuned_model.predict(X_test), dates_test, symbols_test
                ),
                4,
            ),
        ],
        "n_trees": [default_model.n_estimators, tuned_model.best_iteration_],
    }
)
comparison

# %% [markdown]
# **解读**：比较见上表，其中最关键的列是 `n_trees`。若调优后的配置只经过一轮 boosting 就提前停止，其预测几乎为常数；即使验证 IC 不为零，也只是微小排序差异带来的结果，缺乏实质意义。无论留出集上的数值如何，这种模型的结果都不能作为调优成功的证据。
#
# 这正是第 12.4 节“验证集过拟合”框中的情形。仅一个验证窗口几乎无法约束对八个超参数的搜索，因此选出的配置部分拟合了该窗口噪声，留出集结果则可能随机地偏高或偏低。第 10 节将在 walk-forward 各折上对目标取平均后重新进行搜索，这是改变答案最简单的做法。

# %% [markdown]
# <a id="8-optimization-history"></a>
#
# ## 8. 优化历史

# %%
trials_df = study.trials_dataframe()
completed = trials_df[trials_df["state"] == "COMPLETE"].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：试验散点和迄今为止的最佳值
ax1 = axes[0]
ax1.scatter(
    completed["number"], completed["value"], s=20, alpha=0.5, color=COLORS["slate"], label="Trials"
)
best_so_far = completed["value"].cummax()
ax1.plot(completed["number"], best_so_far, color=COLORS["amber"], linewidth=2, label="Best so far")
ax1.set_xlabel("Trial Number")
ax1.set_ylabel("Validation IC")
ax1.set_title("Validation IC by trial, with the best so far")
ax1.legend()

# 右图：被剪枝与已完成的试验
ax2 = axes[1]
states = ["Completed", "Pruned"]
counts = [n_complete, n_pruned]
colors = [COLORS["slate"], COLORS["silver_muted"]]
ax2.bar(states, counts, color=colors)
ax2.set_ylabel("Count")
ax2.set_title("Trials completed and pruned")
for i, c in enumerate(counts):
    ax2.text(i, c + 0.5, str(c), ha="center", fontweight="bold")

show_with_alt(
    fig,
    "Two panels. Left: each trial's validation IC against its trial number, with a line "
    "tracing the best value reached so far. Right: two bars, the number of trials that "
    "completed and the number pruned, each labelled with its count.",
)

# %% [markdown]
# <a id="9-hyperparameter-importance"></a>
#
# ## 9. 超参数重要性

# %%
importance = optuna.importance.get_param_importances(study)

fig, ax = plt.subplots(figsize=(8, 5))
params_sorted = list(importance.keys())
values_sorted = list(importance.values())
ax.barh(params_sorted, values_sorted, color=COLORS["slate"])
ax.set_xlabel("Importance (fANOVA)")
ax.set_title("Hyperparameter importance for the validation objective")
ax.invert_yaxis()
show_with_alt(
    fig,
    "Horizontal bars of fANOVA importance, one per tuned hyperparameter, ordered from "
    "the largest share of the objective's variance down.",
)

# %% [markdown]
# **解读**：fANOVA 重要性将验证目标方差分解到各个超参数上；上图展示了此处这种分解的集中程度。如果几乎所有方差都归于某一个参数，那么其他参数之间的排序只是噪声。此处结果表明，大多数配置会提前停止，因此叶权重惩罚项或抽样比例尚未产生影响。这只是本研究的结果，并非普遍定律：信号如此微弱时，重要性面本身也会很嘈杂，但第 12.4 节的一般建议仍然适用。将学习率固定在较低水平，并让 Optuna 在树结构和正则化之间进行权衡。

# %% [markdown]
# <a id="10-time-series-aware-tuning-averaged-walk-forward-hpo"></a>
#
# ## 10. 考虑时间序列结构的调优：平均 Walk-Forward HPO
#
# 上方的单折研究可能会对某一个市场时期过拟合。**平均 walk-forward HPO** 会在多个时间窗口上评估每项试验，并以平均 IC 作为目标函数。这是第 12.4 节建议金融数据默认采用的方法。
#
# 计算成本与折数成正比，但 Optuna 的剪枝可以提前终止表现较差的试验，部分抵消这项成本。


# %%
def prepare_fold_data(fold_idx):
    """为一个 walk-forward 折准备训练/验证数组。"""
    split = mds.splits[fold_idx]
    v_end = min(pd.Timestamp(split["val_end"]), val_embargo_cutoff)
    train_m = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
    val_m = (df[date_col] >= split["val_start"]) & (df[date_col] <= v_end)

    X_tr = df.loc[train_m, FEATURE_COLS].values
    y_tr = df.loc[train_m, mds.label_col].values
    X_va = df.loc[val_m, FEATURE_COLS].values
    y_va = df.loc[val_m, mds.label_col].values
    dates_va = df.loc[val_m, date_col].values
    symbols_va = df.loc[val_m, primary_entity_col].values

    v = np.isfinite(y_tr)
    X_tr, y_tr = X_tr[v], y_tr[v]
    v = np.isfinite(y_va)
    X_va, y_va = X_va[v], y_va[v]
    dates_va, symbols_va = dates_va[v], symbols_va[v]
    return X_tr, y_tr, X_va, y_va, dates_va, symbols_va


# 预加载所有折的数据，避免重复 I/O
# %% [markdown]
# 只有当某日的有价标的至少达到 `IC_MIN_OBS` 个时，才会对该日评分。因此，如果某折的验证窗口中始终没有达到该数量，那么任何配置都无法对该折评分。此类折会在搜索前予以剔除，使参与评分的折集合由数据决定。随后，每项试验都在相同的折上评分，由此才能比较试验得分；如果某个配置无法对其中一折进行排序，就不给它部分得分，而是将其视为无效。

# %%
IC_MIN_OBS = 10


def fold_is_scorable(dates_va, min_obs=IC_MIN_OBS):
    """检查该折是否存在包含足够标的、可计算排序的验证日期。"""
    per_date = pl.DataFrame({"timestamp": dates_va}).group_by("timestamp").len()
    return bool((per_date["len"] >= min_obs).any())


def widest_cross_section(dates_va, y_hat):
    """计算单个验证日期内预测值的最大离散跨度。

    结果为零表示模型在该日期对所有标的都给出同一个预测值，因此横截面没有排序，Spearman 系数也无从计算。
    """
    per_date = (
        pl.DataFrame({"timestamp": dates_va, "prediction": y_hat})
        .group_by("timestamp")
        .agg((pl.col("prediction").max() - pl.col("prediction").min()).alias("spread"))
    )
    return float(per_date["spread"].max())


all_folds = [prepare_fold_data(i) for i in range(n_folds)]
fold_data = [fold for fold in all_folds if fold_is_scorable(fold[4])]
if len(fold_data) < len(all_folds):
    print(
        f"Dropped {len(all_folds) - len(fold_data)} of {len(all_folds)} folds: no "
        f"validation date carries {IC_MIN_OBS} names, so no configuration could be "
        "scored on them."
    )
print(f"Scoring the averaged objective on {len(fold_data)} walk-forward folds")


# %%
def walkforward_objective(trial: optuna.Trial) -> float:
    """平均 walk-forward 目标函数：各时间折的平均 IC。"""
    params: dict[str, Any] = {
        "n_estimators": 500,
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    ics = []
    for fold_idx, (X_tr, y_tr, X_va, y_va, dates_va, symbols_va) in enumerate(fold_data):
        model = LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
        )
        y_hat = model.predict(X_va)
        ic = cross_sectional_ic_mean(y_va, y_hat, dates_va, symbols_va)
        if not np.isfinite(ic):
            # 所有试验必须使用相同的折，否则就不应有有效值：仅对配置能够排序的折求平均，会使各试验使用不同的评分集。
            # 记录最宽的横截面跨度，以便解释为何该试验没有结果。
            trial.set_user_attr("unranked_fold", fold_idx)
            trial.set_user_attr("widest_cross_section", widest_cross_section(dates_va, y_hat))
            raise optuna.TrialPruned
        ics.append(ic)

    return float(np.mean(ics))


# %%
wf_study = optuna.create_study(
    direction="maximize",
    sampler=TPESampler(seed=SEED),
)

start_time = time.time()
wf_study.optimize(walkforward_objective, n_trials=N_TRIALS, show_progress_bar=True)
wf_time = time.time() - start_time

# 若试验无法对其中一折排序，该试验便会被剪枝；因此若可评估折数太少、某个困难折占据大部分证据，所有试验都可能被剪枝。应将其解读为关于这些折的数据情况，而非程序错误。
wf_completed = [
    trial for trial in wf_study.trials if trial.state == optuna.trial.TrialState.COMPLETE
]
unranked = sorted(
    {
        trial.user_attrs["unranked_fold"]
        for trial in wf_study.trials
        if "unranked_fold" in trial.user_attrs
    }
)
print(f"Walk-forward HPO: {len(wf_completed)} of {len(wf_study.trials)} trials scored")
if wf_completed:
    print(f"Best mean IC across folds: {wf_study.best_value:.4f}")
else:
    widest = max(
        (
            trial.user_attrs["widest_cross_section"]
            for trial in wf_study.trials
            if "widest_cross_section" in trial.user_attrs
        ),
        default=float("nan"),
    )
    print(
        f"No configuration ranked fold(s) {unranked}, so every trial was pruned and the "
        f"averaged search selected nothing. Widest spread within a date there: {widest:.2e}. "
        "The comparison below reports the single-fold search alone."
    )
print(f"Wall time: {wf_time:.1f}s ({wf_time / study_time:.1f}x single-fold)")

# %% [markdown]
# <a id="compare-single-fold-vs-walk-forward-tuning"></a>
#
# ### 比较单折调优与 Walk-Forward 调优
#
# 最严格的检验是：在留出测试折上评估两套调优得到的超参数，看看哪一种泛化得更好。

# %%
single_test_ic = cross_sectional_ic_mean(
    y_test, tuned_model.predict(X_test), dates_test, symbols_test
)

rows = {
    "method": ["Single-fold HPO"],
    "best_val_ic": [round(study.best_value, 4)],
    "test_ic": [round(single_test_ic, 4)],
    "wall_time_s": [round(study_time, 1)],
}
if wf_completed:
    wf_params: dict[str, Any] = {
        **wf_study.best_params,
        "n_estimators": 500,
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }
    wf_model = LGBMRegressor(**wf_params)
    wf_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=0)],
    )
    wf_test_ic = cross_sectional_ic_mean(y_test, wf_model.predict(X_test), dates_test, symbols_test)
    rows["method"].append("Walk-forward HPO")
    rows["best_val_ic"].append(round(wf_study.best_value, 4))
    rows["test_ic"].append(round(wf_test_ic, 4))
    rows["wall_time_s"].append(round(wf_time, 1))

tuning_comparison = pl.DataFrame(rows)
tuning_comparison

# %% [markdown]
# **解读**：两个目标函数和两项留出集结果并未呈现相同结论；差异原因比任何一个数值更值得关注。如果某折的横截面 IC 未定义，那么它无法提供有关产生该结果的超参数的信息：接近常数的预测没有可用于计算相关性的排序。这里需区分两种情况。若某折窗口过窄，导致任何配置都无法排序，这是数据本身的属性，应在搜索前剔除，使所有试验都使用相同的折；若某个配置无法在该折上排序，这是试验本身的属性，因此该试验无效，应予剪枝。对这两种情况都赋予 -1 分，会在平均值中加入完美的反向排序；对于四折平均而言，这会令均值偏移四分之一。
#
# 拒绝给某一折评分，会带来值得留意的后果。若验证集所有日期的有价标的都少于 `IC_MIN_OBS`，该折 IC 就未定义；上方的筛选会在搜索前剔除这种折。此外，若预测在每个日期都出现并列，IC 同样未定义。提前停止可能导致后一种情况：如果某折的验证损失在第一轮迭代后便停止改善，模型可能只有一棵浅树，且同一日期的所有标的都落在同一叶节点，因此横截面无法排序。能否避免这种情况，取决于搜索运行了多少配置。在全部八折、且 `N_TRIALS` 保持默认值时，至少有某个配置能够为每一折排序；如果同时减少折数和试验数，则所有试验都可能被剪枝，随后上方单元会指出无法排序的折，下方比较也会只保留一行而非两行。
#
# 剩余结果呈现了第 12.4 节所警示的模式：留出集上的调优与未调优差距很小，而 walk-forward 搜索的成本是单折搜索的多倍；上方耗时行给出了具体倍数。跨折取平均是合理的做法，因为它可避免由某一个窗口的噪声决定配置；但当目标信号如此微弱时，取平均并不能凭空创造信号。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **由数据确定树的数量，并让剪枝机制分配预算。** 较大的 `n_estimators` 配合 `lgb.early_stopping`，可为每个配置选出树数量；此处 `MedianPruner` 由自定义 IC 回调驱动，会终止中间检查点表现落后的试验。上图报告了被终止的试验数。
#
# 2. **用不同数据对搜索和搜索结果评分。** 测试集是案例声明的留出集，每个 walk-forward 折都在它开始前结束，因此任何试验都不会见到该数据。只有这样，留出集列的数值才有解读意义；其差距很小，更应仔细解读。
#
# 3. **单个验证窗口可能使退化模型占优。** 单折搜索选出一个只训练一棵树就提前停止的配置，其预测几乎为常数。该目标函数的数值确实算出来了，但并无实际意义。换到不同折时，同一模型家族在某些折上会产生未定义 IC，从另一面说明了同一问题。
#
# 4. **未定义分数既不是低分，也不代表样本更少。** 搜索如何处理无法评分的折，会影响它最终选择什么。将该折赋为最差分数，会使采样器基于从未测量过的理由避开某个区域。仅对配置能够排序的折求平均，则会导致每个试验在不同数据集上评分；这会奖励只在一个容易的折上排序、在其他折都输出常数的配置。应让所有试验在同一组折上评分；无法评分的试验则不计有效得分。
#
# 5. **试验预算本身也是一个参数，第 12.4 节给出了其取值范围。** 书中建议从数百次试验起步，并提醒读者：超过这个范围后，边际收益会下降，而验证集过拟合风险会上升。参数单元中的 `N_TRIALS` 记录了本次运行使用的次数；为确保 notebook 可运行，此处设置得更小。
#
# **下一步**：网格搜索与 Optuna 的效率比较见 `07_hpo_comparison`；IC 与换手率的多目标优化见 `06_optuna_multi_asset`。
