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
# <a id="grid-search-vs-optuna-hpo-method-comparison"></a>
#
# # 网格搜索与 Optuna：HPO 方法比较
#
# **Docker 镜像**：`ml4t`
#
# **第 12 章，第 12.4 节**：使用 Optuna 进行高级超参数调优
#
# <a id="purpose"></a>
#
# ## 目的
# 本 notebook 在相同参数预算下比较网格搜索与 Optuna 贝叶斯优化：先在网格可穷举的参数空间中比较，再在网格无法表达的连续空间中比较。它还衡量验证集过拟合：随着试验数增加，测试 IC 与验证 IC 如何分化。
#
# <a id="key-insight"></a>
#
# ## 关键洞察
# 比较结果取决于搜索空间，而非采样器。在足以穷举的小网格上，搜索算法无从利用采样策略，而穷举法按定义能够遍历全部组合；连续空间中的采样则可以触及离散网格无法表示的配置。下方报告的运行时间来自未受控的单次运行，不能用于成本比较。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
# - **第 12.4 节**：TPE、剪枝以及验证集过拟合讨论框
# - **相关内容**：`04_optuna_tuning`（完整工作流）、`06_optuna_multi_asset`（多目标优化）
#
# <a id="references"></a>
#
# ## 参考文献
# - Bergstra & Bengio (2012). "Random Search for Hyper-Parameter Optimization"
# - Akiba et al. (2019). "Optuna: A Next-generation HPO Framework"

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 配置

# %%
"""网格搜索与 Optuna 比较：评估 HPO 方法的收敛过程和最终得分。"""

import time
import warnings

# lightgbm 必须在任何会导入 scikit-learn 的库（包括 ml4t.diagnostic）之前加载：进程会使用最先加载的 OpenMP runtime；否则，sklearn 加载的运行时会导致 macOS ARM64 上 LightGBM 后续的多线程拟合崩溃。本 notebook 使用 n_jobs=-1 进行拟合。
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from optuna.samplers import TPESampler
from sklearn.model_selection import ParameterGrid

# LightGBM 在数组和 eval_set 上拟合时会记录合成特征名，之后 sklearn 对没有可供比较的特征名的数组每次执行 predict 都会发出警告。这里只屏蔽这一条消息，而非整个警告类别：拟合与预测均不受影响。
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)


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
    ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic")
    return float(ic_clean["ic"].mean()) if ic_clean.height else float("nan")


from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `PARAM_GRID` 定义搜索空间，也是唯一决定两种搜索成本的设置。网格搜索会穷举全部组合，因此搜索空间大小为 `len(ParameterGrid(PARAM_GRID))`；第 5 节中 Optuna 的试验数也设置为相同数量，以固定比较预算。这里有意不另外设置试验数，否则调用者可能设置与网格规模不一致的预算，破坏比较而不自知。缩小参数空间，两种搜索的规模也会随之缩小。
#
# `TRIAL_BUDGETS` 是第 8 节过拟合扫描中的预算梯级，该节在连续空间中搜索。网格无法约束该空间，因此这里直接声明试验梯级，而不根据网格规模推导。
#
# `MAX_SYMBOLS` 限制每次拟合使用的资产范围，也是缩减运行规模时需要设置的参数。设为零表示使用完整资产范围。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "num_leaves": [15, 31],
}
TRIAL_BUDGETS = [10, 25, 50, 75]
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

# 测试集是 `setup.yaml` 中声明的案例留出集；每个 walk-forward 折都在其开始前结束，因此此处的搜索不会接触测试集。
eval_cfg = load_evaluation_config("etfs")
holdout_start = pd.Timestamp(eval_cfg["holdout_start"])
holdout_end = pd.Timestamp(eval_cfg["holdout_end"])
LABEL_HORIZON = 21  # 与 fwd_ret_21d 相符的交易日数

# 隔离期：日期 d 的标签在 LABEL_HORIZON 个交易日后才确定，因此验证集最后一个可用日期必须比留出集开始日期提前相同的交易日数。索引 -(LABEL_HORIZON + 1) 对应该日期；索引 -LABEL_HORIZON 则会落在留出集首日。
pre_holdout_dates = np.sort(df.loc[df[date_col] < holdout_start, date_col].unique())
val_embargo_cutoff = pd.Timestamp(pre_holdout_dates[-(LABEL_HORIZON + 1)])

# 使用第 0 折的训练集和验证集，并按隔离截止日期裁剪验证集。
split0 = mds.splits[0]

train_mask = (df[date_col] >= split0["train_start"]) & (df[date_col] <= split0["train_end"])
val_end = min(pd.Timestamp(split0["val_end"]), val_embargo_cutoff)
val_mask = (df[date_col] >= split0["val_start"]) & (df[date_col] <= val_end)
test_mask = (df[date_col] >= holdout_start) & (df[date_col] <= holdout_end)

X_train = df.loc[train_mask, FEATURE_COLS].values
y_train = df.loc[train_mask, mds.label_col].values
X_val = df.loc[val_mask, FEATURE_COLS].values
y_val = df.loc[val_mask, mds.label_col].values
X_test = df.loc[test_mask, FEATURE_COLS].values
y_test = df.loc[test_mask, mds.label_col].values

primary_entity_col = mds.entity_cols[0]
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

print(f"ETFs: {len(FEATURE_COLS)} features")
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}, Test (holdout): {len(X_test):,}")
print(f"Holdout window: {holdout_start.date()} → {holdout_end.date()}")


# %% [markdown]
# <a id="3-evaluation-functions"></a>
#
# ## 3. 评估函数


# %%
def evaluate_params(params):
    """训练模型并返回验证集 IC。"""
    model = lgb.LGBMRegressor(**params, random_state=SEED, verbose=-1, n_jobs=-1)
    model.fit(X_train, y_train)
    return cross_sectional_ic_mean(y_val, model.predict(X_val), dates_val, symbols_val)


# %% [markdown]
# <a id="4-grid-search"></a>
#
# ## 4. 网格搜索
#
# 设置单元中的 `PARAM_GRID` 包含四个参数，每个参数只有少量取值，因此可通过穷举完成搜索。两种方法使用相同的组合数量。

# %%
grid = list(ParameterGrid(PARAM_GRID))
N_GRID = len(grid)
print(f"Grid Search: {N_GRID} combinations")

grid_start = time.time()
grid_results = []
for i, params in enumerate(grid):
    ic = evaluate_params(params)
    grid_results.append({"params": params, "ic": ic})
    if (i + 1) % 18 == 0:
        print(f"  {i + 1}/{N_GRID} completed...")

grid_time = time.time() - grid_start
# 只在有限 IC 中选择最佳值。`max()` 使用 `<` 进行比较，而所有与 NaN 的比较结果均为 false，因此只要列表中含有 NaN，就会静默返回第一个元素，而非最佳元素，且不会发出警告。
scored = [r for r in grid_results if np.isfinite(r["ic"])]
if not scored:
    raise RuntimeError("No grid configuration produced a finite IC.")
best_grid = max(scored, key=lambda x: x["ic"])
print(f"Done in {grid_time:.1f}s, best IC {best_grid['ic']:.4f}")

# %% [markdown]
# <a id="5-optuna-same-budget-same-space"></a>
#
# ## 5. Optuna（相同预算、相同空间）
#
# 让 Optuna 的试验次数与网格组合数相同，并在同一类别型参数空间内进行搜索。


# %%
def optuna_objective(trial):
    # 直接从 `PARAM_GRID` 提取候选值，而非维护第二份列表；这样可从构造上保证“相同搜索空间”，而不依赖两份列表恰好一致。
    params = {name: trial.suggest_categorical(name, values) for name, values in PARAM_GRID.items()}
    return evaluate_params(params)


optuna_start = time.time()
study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
study.optimize(optuna_objective, n_trials=N_GRID, show_progress_bar=True)
optuna_time = time.time() - optuna_start

print(f"Done in {optuna_time:.1f}s, best IC {study.best_value:.4f}")

# %% [markdown]
# <a id="same-budget-comparison"></a>
#
# ### 相同预算下的比较

# %%
comparison_df = pl.DataFrame(
    {
        "method": ["Grid Search", "Optuna (Grid Space)"],
        "time_s": [round(grid_time, 1), round(optuna_time, 1)],
        "best_val_ic": [round(best_grid["ic"], 4), round(study.best_value, 4)],
    }
)
comparison_df

# %% [markdown]
# **如何解读本比较。** 网格搜索会评估 `PARAM_GRID` 中的所有组合，因此按构造必然返回该空间中的最大值。Optuna 在相同类别型空间中获得相同数量的试验，且 TPE 会有放回抽样，所以这些试验覆盖的不同点不会同样多。在此它无法胜过穷举法，只可能因为碰巧采到最大值而打平；这并不说明两个采样器孰优孰劣。在足以穷举的小空间里，采样器并无优化余地，放弃遍历所有组合并无收益；只有空间大到无法穷举时，搜索才值得使用，第 6 节将对此进行测试。
#
# 运行时间列来自共享机器上的一次未受控测量；两种搜索拟合的配置不同，训练成本也不同。因此该数值既不能作为基准测试，也不能证明哪种方法更便宜。
#
# 无论结果如何，本章的建议仍然成立：每个参数不超过 3 个取值、参数数不超过 4 个时，网格搜索即可满足需要。连续空间带来的是搜索能力，可以触及离散网格完全无法表示的配置；这是空间的属性，不是采样器优劣的测量。

# %% [markdown]
# <a id="6-optuna-with-continuous-space"></a>
#
# ## 6. 在连续空间中使用 Optuna
#
# 贝叶斯优化的真正优势在于搜索连续超参数空间，而网格搜索无法表示此类空间。


# %%
def optuna_continuous_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
    return evaluate_params(params)


cont_start = time.time()
study_cont = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
study_cont.optimize(optuna_continuous_objective, n_trials=N_GRID, show_progress_bar=True)
cont_time = time.time() - cont_start

print(f"Done in {cont_time:.1f}s, best IC {study_cont.best_value:.4f}")

# %% [markdown]
# <a id="7-efficiency-how-many-trials-reach-most-of-the-searchs-final-value"></a>
#
# ## 7. 效率：需多少试验才能达到搜索最终值的大部分

# %%
trials_df = study_cont.trials_dataframe()
best_ic = trials_df["value"].max()
threshold = 0.95 * best_ic if best_ic > 0 else best_ic * 1.05

cummax = trials_df["value"].cummax()
trials_to_95 = int((cummax >= threshold).idxmax()) + 1

print(f"Best IC: {best_ic:.4f}")
print(f"95% threshold: {threshold:.4f}")
print(f"Trials to reach 95% of best: {trials_to_95}")

# %% [markdown]
# <a id="8-validation-overfitting-ic-divergence"></a>
#
# ## 8. 验证集过拟合：IC 差异
#
# 第 12.4 节的验证集过拟合讨论指出，长时间搜索会拟合验证窗口中的噪声。本节衡量这一效应：随着试验预算增加，将搜索得到的最高验证 IC 与该预算下选出的配置在留出集上的 IC 比较。

# %%
overfit_results = []

for budget in TRIAL_BUDGETS:
    sub_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    sub_study.optimize(optuna_continuous_objective, n_trials=budget, show_progress_bar=False)

    # 当前预算下的最佳验证 IC
    best_val_ic = sub_study.best_value

    # 训练最佳模型并在测试集上评估
    best_p = {**sub_study.best_params, "random_state": SEED, "verbose": -1, "n_jobs": -1}
    model = lgb.LGBMRegressor(**best_p)
    model.fit(X_train, y_train)
    test_ic = cross_sectional_ic_mean(y_test, model.predict(X_test), dates_test, symbols_test)

    overfit_results.append(
        {"trials": budget, "val_ic": round(best_val_ic, 4), "test_ic": round(test_ic, 4)}
    )
    print(f"  Budget={budget:>3d}: Val IC={best_val_ic:.4f}, Test IC={test_ic:.4f}")

overfit_df = pl.DataFrame(overfit_results)
overfit_df

# %%
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    overfit_df["trials"],
    overfit_df["val_ic"],
    "o-",
    color=COLORS["slate"],
    label="Validation IC",
    linewidth=2,
)
ax.plot(
    overfit_df["trials"],
    overfit_df["test_ic"],
    "s--",
    color=COLORS["amber"],
    label="Test IC",
    linewidth=2,
)
ax.set_xlabel("Number of Optuna Trials")
ax.set_ylabel("Cross-sectional IC")
ax.set_title("Validation and holdout IC against the trial budget")
ax.legend()
show_with_alt(
    fig,
    "Two lines against the number of trials in the search: the validation IC the search "
    "reached at each budget, and the holdout IC of the configuration it selected there.",
)

# %% [markdown]
# **如何解读这两列，以及为何只有一列能提供信息。** 验证集一列不可能下降：每种预算都使用相同种子新建研究，因此较大预算会按相同顺序重复较小预算中的试验，然后再追加自己的试验，其记录值是目前为止的最高值。该列的变化只是算术结果。留出集一列则没有此约束——它显示搜索在该预算下选定配置的样本外 IC，且可朝任一方向变化——因此只有这一列能提供预算相关信息。
#
# 搜索机制的预期是：超过某一预算后，额外试验会开始拟合验证窗口中的噪声，并在样本外表现中付出代价。这正是第 12.4 节验证集过拟合讨论所描述的效应，也是试验预算需要谨慎选择、而非一味加大的原因。
#
# 该预算梯级用于诊断而非选择，并且只有上限，没有低于最短预算的观察。它也未改变种子或数据折，因此只能显示方向，无法估计区间。两条曲线的相对水平是留出窗口的特性，不代表调优有所帮助。第 10 节要回答的是另一个问题：将训练集和验证集合并后重新拟合，比较两项所选配置。对同一空间进行预算扫描，与比较从不同空间选出的两个配置，并非同一种测量。

# %% [markdown] tags=["results"]
# 在本次扫描的最小预算下，留出 IC 已达到最高值，因此本节希望呈现的转折点位于预算梯级范围之外（或其下方），而非梯级内部。应将该图视为两个评估标准存在分化的证据，而不是定位转折点的工具。

# %% [markdown]
# <a id="9-visualization"></a>
#
# ## 9. 可视化

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：方法比较
methods = ["Grid Search", "Optuna\n(Grid Space)", "Optuna\n(Continuous)"]
ics = [best_grid["ic"], study.best_value, study_cont.best_value]
colors = [COLORS["slate"], COLORS["copper"], COLORS["amber"]]

ax1 = axes[0]
bars = ax1.bar(methods, ics, color=colors)
for bar, ic in zip(bars, ics, strict=False):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{ic:.4f}",
        ha="center",
        fontsize=10,
    )
ax1.set_ylabel("Validation IC")
ax1.set_title("Validation IC of each search's selected configuration")

# 右图：收敛过程
ax2 = axes[1]
ax2.scatter(trials_df["number"], trials_df["value"], s=15, alpha=0.5, color=COLORS["slate"])
ax2.plot(trials_df["number"], cummax, color=COLORS["amber"], linewidth=2, label="Best so far")
ax2.axhline(threshold, linestyle="--", color="gray", linewidth=0.8, label="95% threshold")
ax2.set_xlabel("Trial Number")
ax2.set_ylabel("Validation IC")
ax2.set_title("Validation IC by trial, against the threshold")
ax2.legend(fontsize=9)

show_with_alt(
    fig,
    "Two panels. Left: one bar per search method, the validation IC of the "
    "configuration it selected, each labelled with its value. Right: every trial's "
    "validation IC against its trial number, with a line tracing the best so far and a "
    "dashed line at the threshold used to count trials.",
)

# %% [markdown]
# <a id="10-final-test-set-evaluation"></a>
#
# ## 10. 最终测试集评估

# %%
X_trainval = np.vstack([X_train, X_val])
y_trainval = np.concatenate([y_train, y_val])

# 网格搜索最佳配置
grid_model = lgb.LGBMRegressor(**best_grid["params"], random_state=SEED, verbose=-1)
grid_model.fit(X_trainval, y_trainval)
grid_test_ic = cross_sectional_ic_mean(y_test, grid_model.predict(X_test), dates_test, symbols_test)

# Optuna 连续空间搜索的最佳配置
cont_params = {**study_cont.best_params, "random_state": SEED, "verbose": -1}
cont_model = lgb.LGBMRegressor(**cont_params)
cont_model.fit(X_trainval, y_trainval)
cont_test_ic = cross_sectional_ic_mean(y_test, cont_model.predict(X_test), dates_test, symbols_test)

# %%
final_df = pl.DataFrame(
    {
        "method": ["Grid Search", "Optuna (Continuous)"],
        "test_ic": [round(grid_test_ic, 4), round(cont_test_ic, 4)],
    }
)
final_df

# %% [markdown]
# **解读**：这是本 notebook 中最关键的比较，使用案例留出集进行评估，而两种搜索都无法接触该数据。这里只比较两个配置：分别是两种搜索根据验证集选出的配置。无论哪个配置的样本外得分更高，该结论都只适用于这两个配置，而非其所属的整个搜索空间，因为网格中的其余配置从未在留出集上评分。
#
# 应结合上方的预算扫描解读，而非单独查看。预算扫描回答的问题不同：在一个空间中搜索*多久*；此处则比较选出配置所属的两个空间。两项结果都不足以支持单独相信验证分数：在该 ETF 目标上，IC 信号较弱。

# %% [markdown] tags=["results"]
# **本 notebook 的单次运行不足以判定网格搜索与 Optuna 的优劣。** 该代码的早期版本在旧一代 ETF 产物上运行时，得到的两者排序正好相反。这种不稳定性本身就是发现：验证 IC 较低且噪声较大时，搜索方法不会决定最终结果。唯一可靠的防护是使用搜索过程无法接触的留出集，并采用 `04_optuna_tuning` 所演示的 walk-forward HPO。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="grid-search"></a>
#
# ### 网格搜索
#
# | 优点 | 缺点 |
# |------|------|
# | 简单且可复现 | 随参数维度呈指数增长 |
# | 穷举覆盖所有组合 | 仅支持固定的离散取值 |
# | 易于并行化 | 在较差区域浪费评估次数 |
#
# <a id="optuna-bayesian"></a>
#
# ### Optuna（贝叶斯优化）
#
# | 优点 | 缺点 |
# |------|------|
# | 智能采样（TPE） | 设置较复杂 |
# | 支持连续搜索空间 | 结果随随机种子而变 |
# | 搜索过程中会自适应 | 稳定结果需要更多试验 |
#
# <a id="practical-recommendations"></a>
#
# ### 实用建议
#
# 1. **网格搜索**：每个参数不超过 3 个取值且参数总数不超过 4 个时，使用网格搜索即可。
# 2. **Optuna**：参数超过 4 个或需要搜索连续取值时，优先使用 Optuna。
# 3. **预算**：GBM 调优常用 50–100 次试验，但这属于需要选择的参数，而非固定默认值。应结合嵌套验证或 walk-forward 验证选择预算，然后只对留出集评分一次。第 8 节跨不同预算查看留出结果，是为了*展示*两种标准的分化，属于事后诊断，而非选择预算的方法。
# 4. **始终**：留出一组在优化过程中完全未触碰的测试数据。
#
# **下一步**：带剪枝和 walk-forward HPO 的完整 Optuna 工作流见 `04_optuna_tuning`；多目标优化见 `06_optuna_multi_asset`。
