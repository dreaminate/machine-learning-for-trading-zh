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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="regime-as-feature"></a>
#
# # 将市场状态作为特征
#
# **第 9 章 | 第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# 前三个 Notebook 构造了市场状态标签和概率。本 Notebook 将它们用于建模；需要回答的问题不是市场状态是否
# 真实存在，而是预测模型应如何使用它们。这里有两种设计，两者的区别在于市场状态判断错误时会发生什么。
#
# 若将市场状态概率作为额外列提供给模型，仍然只需拟合一个模型，并使用全部交易时段；模型可以选择使用或
# 忽略这一列。若按市场状态切分训练数据、为每种状态拟合一个模型，则每个模型只会看到本状态下的交易时段；
# 预测时若状态分类错误，该交易时段就会被送入一个从未见过类似样本的模型。
#
# 只有按照生产环境的方式构造市场状态特征，这种比较才有意义；这也决定了整个 Notebook 的实现约束：每一折
# 都只用训练数据块重拟合隐马尔可夫模型，并通过以过去观测为条件的前向递推生成概率。
#
# **学习目标**
#
# - 在滚动前推循环中构造市场状态特征，确保每一折的特征都未使用该折的测试数据拟合。
# - 为同一预测模型分别加入和不加入该特征，并结合各折结果的离散程度解读差异，而非只看一个数值。
# - 构造专家混合模型作为另一种方案，并观察切分训练数据所付出的代价。
# - 解读接近零的特征重要性，并说明它能说明和不能说明什么。
#
# **书中对应内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **前置条件**
#
# 先阅读 `11_hmm_regimes`，了解隐马尔可夫模型以及滤波与平滑之间的区别；再阅读
# `12_wasserstein_regimes`，了解聚类方案；还需阅读 `06_strategy_definition/02_cv_foundations`，了解下方各折
# 之间设置间隔的原因。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""将市场状态概率作为滚动前推预测模型的特征。"""

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.ml import regime_conditional_features, rolling_entropy
from ml4t.engineer.features.regime import (
    choppiness_index,
    hurst_exponent,
    market_regime_classifier,
)
from ml4t.engineer.features.volatility import (
    garch_forecast,
    realized_volatility,
    volatility_regime_probability,
)
from ml4t.engineer.logging import setup_logging
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_restarts,
    relabel_states,
    sort_states_by_variance,
)
from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

setup_logging(level=logging.ERROR)  # 屏蔽指标程序库每次调用时输出的耗时提示

# %% tags=["parameters"]
START_DATE = "2005-01-01"
END_DATE = "2024-06-30"
FORECAST_HORIZON = 5
VOLATILITY_WINDOW = 21
MOMENTUM_WINDOWS = (21, 63)
N_STATES = 2
N_RESTARTS = 3
N_SPLITS = 5
MINIMUM_REGIME_SESSIONS = 20
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data-and-the-target"></a>
#
# ## 数据与目标
#
# 按交易时段连接 SPY 日收盘价和波动率指数。特征沿用前文介绍过的量：收益、收益的滚动标准差、两个不同
# 长度的动量累计值，以及相对于近期水平标准化的波动率指数；这样，在指数均值发生变化的二十年间，该列仍可
# 进行比较。
#
# 目标是未来 `FORECAST_HORIZON` 个收益之和。它向未来延伸这么多个交易时段，因此下方各折之间必须留出间隔：
# 若训练数据块结束于时段 $t$，其中的目标值已经使用截至 $t + 5$ 的收益（将 $t+5$ 时段的滚动和向前移动
# 对应期限后，得到 $r_{t+1}+\ldots+r_{t+5}$）；因此，若测试块从 $t+1$ 开始预测，就会预测训练标签已经
# 读取过的交易时段。

# %%
SESSIONS_PER_YEAR = 252

prices = load_etfs(symbols=["SPY"]).select(["timestamp", "close"]).sort("timestamp")
volatility_index = (
    load_macro().select(["timestamp", "vixcls"]).rename({"vixcls": "volatility_index"})
)

panel = (
    prices.join(volatility_index, on="timestamp", how="inner")
    .drop_nulls()
    .sort("timestamp")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .with_columns(returns=pl.col("close").log().diff() * 100)
    .with_columns(
        volatility=pl.col("returns").rolling_std(VOLATILITY_WINDOW) * np.sqrt(SESSIONS_PER_YEAR),
        momentum_short=pl.col("returns").rolling_sum(MOMENTUM_WINDOWS[0]),
        momentum_long=pl.col("returns").rolling_sum(MOMENTUM_WINDOWS[1]),
        index_level=pl.col("volatility_index").rolling_mean(VOLATILITY_WINDOW),
    )
    .with_columns(
        index_deviation=(pl.col("volatility_index") - pl.col("index_level"))
        / pl.col("volatility_index").rolling_std(MOMENTUM_WINDOWS[1])
    )
    .with_columns(target=pl.col("returns").rolling_sum(FORECAST_HORIZON).shift(-FORECAST_HORIZON))
    .drop_nulls()
)

frame = panel.to_pandas().set_index("timestamp")
frame.index = pd.DatetimeIndex(frame.index)

BASE_FEATURES = ["returns", "volatility", "momentum_short", "momentum_long", "index_deviation"]
REGIME_FEATURE = "probability_of_the_volatile_state"

print(f"Sessions: {len(frame):,}, {frame.index.min().date()} to {frame.index.max().date()}")
print(f"Target: sum of the next {FORECAST_HORIZON} returns, in percent")
print(f"Target mean {frame['target'].mean():.4f}, standard deviation {frame['target'].std():.4f}")
display(frame[[*BASE_FEATURES, "target"]].tail(3))

# %% [markdown]
# <a id="the-regime-feature-built-one-fold-at-a-time"></a>
#
# ## 逐折构造市场状态特征
#
# 本 Notebook 的核心就在此单元格。`TimeSeriesSplit` 生成五个逐渐扩大的训练数据块，每个数据块后接一个测试块；
# 两者之间留出 `FORECAST_HORIZON` 个交易时段的间隔，确保训练目标不与测试时段重叠。每一折中：
#
# 1. 使用训练数据块中的收益和波动率拟合隐马尔可夫模型，从多个初始位置启动，并保留训练似然最高的结果。
#    测试数据块不会参与拟合。
# 2. 按拟合得到的方差重新排列状态，使每一折中的状态 1 都代表波动率较高的状态。期望最大化算法返回的状态
#    顺序是任意的；若不执行这一步，按状态命名的特征在不同折中就会有不同含义。
# 3. 通过前向递推，计算截至测试数据块末尾的每个交易时段的滤波概率。时段 $t$ 的递推仅以截至 $t$ 的观测
#    为条件；所用参数又是在训练数据块上拟合的，因此测试数据块中的每个值都能在对应交易日计算得到。
#
# 这样做的代价是，该特征不是一列，而是每折一列，共五列；对于各折共享的交易时段，各列结果可能不同。这是
# 符合实际情况的结果：市场状态概率取决于当时已拟合的模型，因此某个交易时段显示的数值会因其所属的折不同
# 而有所变化。

# %%
splits = list(TimeSeriesSplit(n_splits=N_SPLITS, gap=FORECAST_HORIZON).split(frame))
observations = frame[["returns", "volatility"]].to_numpy()

VOLATILE_STATE = N_STATES - 1

fold_probability: list[np.ndarray] = []
fold_state: list[np.ndarray] = []
fold_rows = []

for fold, (train_index, test_index) in enumerate(splits, start=1):
    fitted = fit_hmm_restarts(
        observations[train_index], n_states=N_STATES, random_state=SEED, n_restarts=N_RESTARTS
    )
    prefix = observations[: test_index[-1] + 1]
    raw = filtered_state_probs(fitted.model, prefix)
    states, probabilities = relabel_states(
        raw.argmax(axis=1), raw, sort_states_by_variance(fitted.model)
    )
    fold_probability.append(probabilities[:, VOLATILE_STATE])
    fold_state.append(states)

    volatile = probabilities[test_index, VOLATILE_STATE]
    fold_rows.append(
        {
            "fold": fold,
            "training sessions": len(train_index),
            "test sessions": len(test_index),
            "test block starts": frame.index[test_index[0]].date(),
            "training log likelihood": fitted.log_likelihood,
            "restarts rejected or failed": fitted.n_rejected + fitted.n_failed,
            "mean probability of the volatile state, test block": float(volatile.mean()),
            "test sessions called volatile": int((volatile > 0.5).sum()),
        }
    )

display(pd.DataFrame(fold_rows).set_index("fold").T)

# %% [markdown]
# 各测试数据块中，较高波动率状态的平均概率有所不同；市场状态特征本就应当随环境而变化，可以重点查看覆盖
# 2020 年的那一折。还应查看重新启动次数一列：若某折的多次启动拟合失败，其特征采用的初始位置就少于其他折。

# %% [markdown]
# <a id="three-designs-one-loop"></a>
#
# ## 三种方案，同一循环
#
# 每种方案使用相同的折、相同的基础特征，以及逐折构造的市场状态特征；它们的唯一区别是如何使用该特征。
#
# - **基准方案**仅使用 `BASE_FEATURES` 拟合一个模型，不提供市场状态信息。
# - **将市场状态作为特征**：使用 `BASE_FEATURES` 和较高波动率状态的滤波概率拟合一个模型。
# - **专家混合模型**：仅使用 `BASE_FEATURES`，依据训练数据块的离散状态标签拆分训练样本，并为每种状态分别
#   拟合一个模型；每个测试时段会被送入其对应状态的模型。若某种状态的训练样本少于
#   `MINIMUM_REGIME_SESSIONS`，就不为其单独拟合模型，该状态的测试时段改由另一个模型处理。
#
# 每一折都会在训练数据块上重新拟合缩放器，再将其应用于测试数据块。这一点比表面看起来更重要：若在整个
# 样本上拟合缩放器，测试数据块的均值和方差就会悄然进入训练数据。


# %%
def evaluate_single_model(estimator, features: list[str], regime_column: bool) -> pd.DataFrame:
    """每折使用 `features` 拟合一个模型，并可选择加入该折的市场状态概率。"""
    rows = []
    for fold, ((train_index, test_index), probability) in enumerate(
        zip(splits, fold_probability, strict=True), start=1
    ):
        design = frame[features].to_numpy()
        if regime_column:
            # 该折的递推在测试数据块末尾停止，因此此列只定义到该时点；循环中使用的所有索引都在此范围内。
            column = np.full(len(frame), np.nan)
            column[: len(probability)] = probability
            design = np.column_stack([design, column])

        scaler = StandardScaler()
        model = clone(estimator)
        model.fit(
            scaler.fit_transform(design[train_index]), frame["target"].to_numpy()[train_index]
        )
        predicted = model.predict(scaler.transform(design[test_index]))
        actual = frame["target"].to_numpy()[test_index]
        rows.append(
            {
                "fold": fold,
                "root mean squared error": float(np.sqrt(mean_squared_error(actual, predicted))),
                "r squared": float(r2_score(actual, predicted)),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


def evaluate_mixture_of_experts(estimator, features: list[str]) -> pd.DataFrame:
    """为每种状态分别拟合一个模型，并根据状态将测试样本送入相应模型。"""
    rows = []
    for fold, ((train_index, test_index), states) in enumerate(
        zip(splits, fold_state, strict=True), start=1
    ):
        design = frame[features].to_numpy()
        target = frame["target"].to_numpy()

        scaler = StandardScaler()
        train_design = scaler.fit_transform(design[train_index])
        test_design = scaler.transform(design[test_index])

        experts = {}
        for state in range(N_STATES):
            inside = states[train_index] == state
            if inside.sum() < MINIMUM_REGIME_SESSIONS:
                continue
            expert = clone(estimator)
            expert.fit(train_design[inside], target[train_index][inside])
            experts[state] = expert

        predicted = np.empty(len(test_index))
        fallback = next(iter(experts.values()))
        routed = states[test_index]
        for state in range(N_STATES):
            selected = routed == state
            if selected.any():
                predicted[selected] = experts.get(state, fallback).predict(test_design[selected])

        actual = target[test_index]
        rows.append(
            {
                "fold": fold,
                "root mean squared error": float(np.sqrt(mean_squared_error(actual, predicted))),
                "r squared": float(r2_score(actual, predicted)),
                "experts fitted": len(experts),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


# %%
ESTIMATORS = {
    "ridge": Ridge(alpha=1.0),
    "gradient boosting": GradientBoostingRegressor(
        n_estimators=100, max_depth=3, random_state=SEED
    ),
}

per_fold = {}
for name, estimator in ESTIMATORS.items():
    per_fold[(name, "baseline")] = evaluate_single_model(estimator, BASE_FEATURES, False)
    per_fold[(name, "regime as feature")] = evaluate_single_model(estimator, BASE_FEATURES, True)
    per_fold[(name, "mixture of experts")] = evaluate_mixture_of_experts(estimator, BASE_FEATURES)

summary = pd.DataFrame(
    [
        {
            "estimator": name,
            "design": design,
            "mean error across folds": table["root mean squared error"].mean(),
            "spread of the error across folds": table["root mean squared error"].std(),
            "worst fold's error": table["root mean squared error"].max(),
            "mean r squared": table["r squared"].mean(),
        }
        for (name, design), table in per_fold.items()
    ]
).set_index(["estimator", "design"])

display(summary)

# %% [markdown]
# 先看离散程度列，再看均值。五折覆盖了不同的市场环境，各折之间的误差变化大约比不同方案之间的变化高一个
# 数量级。这是表格首先展示的信息，也说明只报告平均值、不报告离散程度会造成误导。
#
# 另一个需要查看的是决定系数列，其结果始终为负或接近零。决定系数为负，意味着模型对测试数据块的预测还不如
# 直接使用该数据块自身的均值。对使用五个特征预测未来五个交易时段的收益来说，这是常见结果；因此，本章将
# 市场状态信息视为条件信息，而非交易信号。

# %% [markdown]
# <a id="the-paired-difference-and-what-five-folds-can-support"></a>
#
# ## 配对差异及五折结果所能支持的结论
#
# 不同方案使用相同的折，因此逐折计算差异可以消除各折难度不同带来的影响。这样做有价值，但并非统计检验。
# 配对差异的方差为 $\mathrm{Var}(A) + \mathrm{Var}(B) - 2\,\mathrm{Cov}(A, B)$，配对的帮助程度取决于
# 协方差；而五折彼此嵌套，仅凭五个数值无法估计该协方差。下方一列只能说明差异方向和幅度，不能据此声称
# 差异具有统计显著性。

# %%
paired = pd.DataFrame(
    {
        f"{name}: {design} minus baseline": (
            per_fold[(name, design)]["root mean squared error"]
            - per_fold[(name, "baseline")]["root mean squared error"]
        )
        for name in ESTIMATORS
        for design in ("regime as feature", "mixture of experts")
    }
)
display(paired.T.assign(mean=paired.mean(), folds_improved=(paired < 0).sum()))

# %% [markdown]
# <a id="the-last-fold-drawn"></a>
#
# ## 绘制最后一折
#
# 下方每个面板都取自最后一折；该折的训练数据块最长，测试数据块也最新。模型采用梯度提升，并将市场状态作为
# 特征；此处重新拟合模型，以便查看预测结果，而非只报告评分。

# %%
final_train, final_test = splits[-1]
final_probability = fold_probability[-1]
final_state = fold_state[-1]

regime_column = np.full(len(frame), np.nan)
regime_column[: len(final_probability)] = final_probability
final_design = np.column_stack([frame[BASE_FEATURES].to_numpy(), regime_column])

final_scaler = StandardScaler()
final_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED)
final_model.fit(
    final_scaler.fit_transform(final_design[final_train]),
    frame["target"].to_numpy()[final_train],
)
final_predicted = final_model.predict(final_scaler.transform(final_design[final_test]))

test_dates = frame.index[final_test]
test_actual = frame["target"].to_numpy()[final_test]
test_probability = final_probability[final_test]
test_state = final_state[final_test]

print(f"Final fold test block: {test_dates[0].date()} to {test_dates[-1].date()}")
print(
    f"Test sessions in the volatile state: {int((test_state == VOLATILE_STATE).sum())} of {len(test_state)}"
)

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(test_dates, frame["close"].to_numpy()[final_test], linewidth=0.9, color=COLORS["blue"])
ax.fill_between(
    test_dates,
    frame["close"].to_numpy()[final_test].min(),
    frame["close"].to_numpy()[final_test].max(),
    where=test_state == VOLATILE_STATE,
    alpha=0.2,
    color=COLORS["copper"],
)
ax.set_ylabel("US dollars")
ax.set_title("The volatile state falls on the drawdowns of the test block", fontsize=9)

ax = axes[1]
ax.fill_between(test_dates, 0, test_probability, alpha=0.6, color=COLORS["copper"])
ax.axhline(0.5, color=COLORS["recede"], linestyle="--", linewidth=0.7)
ax.set_ylabel("Probability")
ax.set_title("The filtered probability is continuous, not a switch", fontsize=9)

ax = axes[2]
for state, color, name in (
    (0, COLORS["blue"], "calm"),
    (VOLATILE_STATE, COLORS["copper"], "volatile"),
):
    selected = test_state == state
    ax.scatter(
        test_dates[selected],
        (final_predicted - test_actual)[selected],
        s=5,
        alpha=0.6,
        color=color,
        label=name,
    )
ax.axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
ax.set_ylabel("Percent")
ax.set_xlabel("Session")
ax.set_title("The errors are wider in the volatile state", fontsize=9)
ax.legend(fontsize=7)

fig.suptitle("The final fold: where the regime feature was high and what it bought")
show_with_alt(
    fig,
    "Three stacked panels over the final fold's test block. The top plots the closing price "
    "with shaded bands where the hard state is the volatile one, and the bands cover the "
    "declines. The middle fills the filtered probability of that state against a dashed line "
    "at one half; it rises and falls smoothly rather than stepping. The bottom scatters the "
    "prediction error colored by state, and the volatile points spread further from zero "
    "than the calm ones.",
)

# %%
errors = pd.DataFrame(
    [
        {
            "state": name,
            "sessions": int((test_state == state).sum()),
            "root mean squared error": float(
                np.sqrt(
                    mean_squared_error(
                        test_actual[test_state == state], final_predicted[test_state == state]
                    )
                )
            ),
            "standard deviation of the target": float(test_actual[test_state == state].std()),
        }
        for state, name in ((0, "calm"), (VOLATILE_STATE, "volatile"))
    ]
).set_index("state")

display(errors)

# %% [markdown]
# 高波动状态下的误差更大，而最后一列阻止我们将其直接解读为模型效果的差异：该状态下的目标本身也以相近
# 幅度更加分散，因此大部分差异来自所预测的问题，而非模型给出的答案。
#
# 完成上述比较后，剩下的部分才值得关注。在高波动状态下，误差略高于目标自身的标准差；这正是单个状态下
# 决定系数为负的表现：如果预测该状态的均值，模型的效果会更好。在平静状态下，误差则略小。只报告误差本身
# 无法展示这两点。

# %% [markdown]
# <a id="what-the-importance-says-and-what-it-does-not"></a>
#
# ## 特征重要性说明了什么、没有说明什么
#
# 下方的重要性采用基于不纯度的计算方式：对每个特征，统计使用该特征的各次分裂所带来的平方误差总降幅。
# 它衡量的是拟合树模型实际采用了哪些特征；这比读者通常希望它代表的含义更窄。

# %%
importance = (
    pd.DataFrame(
        {
            "feature": [*BASE_FEATURES, REGIME_FEATURE],
            "importance": final_model.feature_importances_,
        }
    )
    .sort_values("importance")
    .set_index("feature")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(importance.index, importance["importance"], color=COLORS["blue"])
ax.set_xlabel("Reduction in squared error over the splits that used it")
ax.set_title("Volatility carries the regime information the probability would add", fontsize=9)
show_with_alt(
    fig,
    "A horizontal bar chart of six features ordered by impurity-based importance. The "
    "rolling volatility and the two momentum sums take the largest bars, and the regime "
    "probability takes one of the smallest.",
)

display(importance.T)

# %% [markdown]
# 此处重要性接近零，并不表示市场状态信息没有价值；它表示对于这些特征，此模型几乎找不到
# `volatility` 尚未提供的分裂依据，而 `volatility` 正是拟合隐马尔可夫模型所使用的两个序列之一。市场状态
# 概率是对相同信息的非线性概括，并附带持久性假设；而已能直接按原始序列分裂的树模型，已经获取了其中大部分
# 信息。
#
# 由此可以得出两点。在基础特征不包含市场状态模型所读取的信息时，同一列的重要性可能高得多；第 16 章的
# 案例研究会将市场状态特征与本身不包含波动率信息的横截面信号结合使用。此外，两个相关特征之间的重要性
# 分配具有任意性，因此相关特征对中某一个特征的重要性较低，并不能说明任一特征的价值。

# %% [markdown]
# <a id="the-same-idea-as-a-feature-catalog"></a>
#
# ## 特征目录中的同类方法
#
# 上方的市场状态特征是从拟合模型中手动构造的。`ml4t-engineer` 则以 Polars 表达式的形式提供一组市场状态
# 和波动率特征，可组合在一次 `with_columns()` 调用中；第 11 章和第 12 章的下游流水线使用的就是这些特征。
#
# 有必要说明各表达式的参数约定，因为参数传错时不会报错，而是会生成看似合理的错误列。这些表达式所需的输入
# 各不相同：`realized_volatility`、`garch_forecast` 和 `rolling_entropy` 读取**收益**列；而
# `hurst_exponent`、`choppiness_index`、`market_regime_classifier` 和
# `volatility_regime_probability` 读取**价格**，并在内部计算差分。若将收益传给价格表达式，生成的列形状
# 正确，含义却不对。

# %%
CATALOG_WINDOW = 20
HURST_WINDOW = 100
CHOPPINESS_WINDOW = 14
ENTROPY_WINDOW = 50

catalog = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close", "volume"])
    .sort("timestamp")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
    .with_columns(
        hurst=hurst_exponent("close", period=HURST_WINDOW),
        choppiness=choppiness_index("high", "low", "close", period=CHOPPINESS_WINDOW),
        trend_regime=market_regime_classifier("high", "low", "close", "volume"),
        realized=realized_volatility("returns", period=CATALOG_WINDOW),
        garch=garch_forecast("returns", horizon=1, alpha=0.1, beta=0.85),
        entropy=rolling_entropy("returns", window=ENTROPY_WINDOW, n_bins=10),
    )
    .with_columns(**volatility_regime_probability("close", period=CATALOG_WINDOW))
)

print(f"Catalog: {catalog.height:,} sessions, {catalog.width} columns")
display(
    catalog.select(
        ["timestamp", "hurst", "choppiness", "trend_regime", "realized", "garch", "entropy"]
    ).tail(3)
)

# %% [markdown]
# <a id="interactions-without-writing-them-out"></a>
#
# ### 无须显式展开的交互项
#
# `regime_conditional_features` 将一个特征分别乘以市场状态列各取值对应的指示变量，因此每个输出列只在一种
# 市场状态中保留该特征的值，在其他状态中均为零。这样，线性模型无须分支就可以为每种状态拟合单独的系数；
# 对树模型而言，该列直接提供了原本需要通过两次分裂才能发现的交互项。
#
# 下方的市场状态值是 `market_regime_classifier` 输出的三种取值，它们均不代表方向：1 表示趋势市场，0 表示
# 过渡状态，-1 表示区间震荡或波动状态。该分类器读取趋势强度指标和震荡指标，两者都没有正负方向，因此，
# 强烈下跌趋势和强烈上涨趋势都会被标为 1。
#
# `regime_conditional_features` 会根据 -1、0、1 这三个取值，将输出列分别命名为 `feat_bear`、
# `feat_neutral` 和 `feat_bull`；这套名称适用于状态具有方向性的分类器。对于此处的分类器，这些名称并不
# 准确，只有数值本身有意义，因此下方会列出并检查取值与含义的对应关系。

# %%
REGIME_VALUES = [-1, 0, 1]  # 分类器的输出值；下方会说明其含义
REGIME_COLUMNS = ["feat_bear", "feat_neutral", "feat_bull"]
REGIME_MEANING = ["range-bound", "transitional", "trending"]

conditional = regime_conditional_features("returns", "trend_regime", regime_values=REGIME_VALUES)
assert sorted(conditional) == sorted(REGIME_COLUMNS), sorted(conditional)
with_interactions = catalog.with_columns(**conditional)

display(
    pl.DataFrame(
        [
            {
                "regime": regime,
                "what the value means": meaning,
                "column the helper named it": name,
                "sessions in this regime": int((with_interactions["trend_regime"] == regime).sum()),
                "sessions where the column is not zero": int((with_interactions[name] != 0).sum()),
            }
            for regime, name, meaning in zip(
                REGIME_VALUES, REGIME_COLUMNS, REGIME_MEANING, strict=True
            )
        ]
    )
)

# %% [markdown]
# 此处有两点值得关注。交易时段数将样本完整划分，因为每个时段都只属于一种市场状态；分类器将其中绝大多数
# 交易时段判为过渡状态，因此中间列几乎包含全部数据，而趋势和区间震荡两列都较稀疏。针对这两种状态估计的
# 系数只能使用各自几百个交易时段，这相当于较轻微的专家混合模型样本不足问题。
#
# 每行的两个计数也并不相同。若某个市场状态中的某一时段收益恰好为零，该时段在对应列中的值也会是零，因此
# 统计非零值会低估该状态的时段数。这不会影响模型，因为模型读取的是数值而非计数；但这正是需要并列展示两列、
# 而不能用其中一列代替另一列的原因。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# 1. **市场状态特征必须在使用它的那一折内重新拟合。** 若先在整个样本上拟合隐马尔可夫模型、再拆分各折，
#    每一折的测试数据都会进入该折特征所用模型的参数。正确做法的代价是每折拟合一次，而且不同折在共享时段
#    上的特征值可能不一致。
# 2. **使用滤波概率，不使用平滑概率。** `predict_proba` 和 Viterbi 解码都以整个序列为条件。前向递推则
#    以过去信息为条件，这才是当日能够计算得到的值。
# 3. **先看各折的离散程度，再看均值。** 此处的误差在各折之间的变化大于不同方案之间的变化；若只报告平均值，
#    不报告离散程度，就会掩盖这一点。无论如何配对，五个彼此嵌套的折都不足以支撑差异显著性的结论。
# 4. **专家混合模型以样本量换取区分度。** 每个专家只能看到本状态下的训练样本；若测试时段被分错，就会进入
#    一个从未见过类似样本的模型。将市场状态作为特征的单模型会逐渐调整，而非在模型之间切换。
# 5. **市场状态列的不纯度重要性低，说明其他列已包含相关信息。** 若 `volatility` 已经是特征，由波动率拟合
#    得到的概率很难再提供树模型无法直接获取的信息。当基础特征本身不含波动率信息时，同一列的重要性就会更高。
# 6. **检查每个程序库表达式需要什么输入。** 上方特征目录中的一半表达式读取价格并在内部计算差分；若将收益列
#    传给它们，虽然会生成看似合理的数值，却不会报错。
#
# **上一节**：`11_hmm_regimes` 拟合本 Notebook 使用其概率的模型，`12_wasserstein_regimes` 介绍聚类方案。
# **下一节**：`14_panel_features` 从单个序列转向横截面。
