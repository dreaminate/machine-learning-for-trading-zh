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
# <a id="regime-detection-with-hidden-markov-models"></a>
#
# # 使用隐马尔可夫模型识别市场状态
#
# **第 9 章 | 第 9.5 节**
#
# **Docker 镜像**：`ml4t`
#
# **市场状态**是指市场以某种方式运行的一段时期，例如平静或承压、趋势或反转。它无法被直接观测。市场
# 状态模型根据可观测信息，推断市场当前可能处于少数几个不可观测状态中的哪一个，以及明天转入其他状态的
# 可能性。
#
# 比模型本身更重要的区别，是只使用截至某个交易时段已发生信息的推断，与使用整个样本的推断之间的区别。
# 后者在各方面都更好，除了最重要的一点。
#
# **学习目标**
#
# - 仅用可观测量构造两个市场状态指标，并将其作为任何估计模型都必须超越的基准。
# - 通过一个足够小、可以手工核验的示例，逐步推导如何根据逐次到来的观测递推隐状态。
# - 说明该递推的结果与读取整个样本得到的结果有何不同，并在真实数据上衡量这种差异。
# - 用收益拟合模型，处理拟合时会遇到的三个问题，并将结果转为特征列。
#
# **书中对应内容**
#
# 第 9 章第 9.5 节（市场状态特征）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics`，了解平稳性；并熟悉概率和矩阵乘法。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""使用隐马尔可夫模型检测市场状态，进行滤波推断并生成特征。"""

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from hmmlearn.hmm import GaussianHMM
from IPython.display import display
from ml4t.engineer.features.regime import (
    choppiness_index,
    fractal_efficiency,
    hurst_exponent,
    market_regime_classifier,
    trend_intensity_index,
)
from ml4t.engineer.logging import setup_logging
from scipy import stats
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_kmeans_init,
    relabel_states,
    sort_states_by_variance,
)
from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 切换模型按位置索引，并会在每次拟合时警告一次：传入的日期索引未声明频率。交易日历本就没有固定频率。
warnings.filterwarnings("ignore", category=ValueWarning, module="statsmodels.tsa.base.tsa_model")
setup_logging(level=logging.ERROR)  # 屏蔽指标程序库每次调用时输出的耗时提示

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
N_INITS = 10
N_ITER = 200
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# SPY 日线数据及其三个派生序列：对数收益、对数收益的滚动标准差，以及价格的长期移动平均。模型读取前两项；
# 移动平均则是第 1 部分两条规则之一。
#
# 仅读取收益的高斯模型，也能区分方差不同的状态，因为均值相同、方差不同的两个发射分布仍是不同分布。
# 因此，这里加入波动率列并非为了让模型具备这种区分能力，而是因为它概括了最近一个月，而非单个交易时段；
# 这样，每个交易时段推断出的状态反映的是近期历史，而非最新一笔收益。
#
# 数据框仅保留三个序列都有定义的交易时段，因此第一个交易时段出现在数据开始一个移动平均窗口之后。这是
# 第 1 部分规则所需付出的代价：在此前的交易时段中，移动平均值缺失；与缺失值比较会得到 False，而非缺失，
# 因此若保留这些交易时段，数据框会错误地将其报告为价格未低于移动平均值。

# %%
VOLATILITY_WINDOW = 21
TREND_WINDOW = 200  # 长期移动平均所用的交易时段数，约为十个月
SESSIONS_PER_YEAR = 252

spy = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close", "volume"])
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .with_columns(
        returns=pl.col("close").log().diff() * 100,
        volatility=pl.col("close").log().diff().rolling_std(VOLATILITY_WINDOW)
        * 100
        * np.sqrt(SESSIONS_PER_YEAR),
        moving_average=pl.col("close").rolling_mean(TREND_WINDOW),
    )
    .drop_nulls()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
)

frame = spy.to_pandas().set_index("timestamp")
frame.index = pd.DatetimeIndex(frame.index)

print(f"SPY: {len(frame):,} sessions, {frame.index.min().date()} to {frame.index.max().date()}")
print(f"Sessions with a missing derived value: {int(frame.isna().sum().sum())}")

# %% [markdown]
# <a id="part-1-what-a-rule-can-do-without-estimating-anything"></a>
#
# # 第 1 部分：无需估计的规则能做到什么
#
# 两个指标都能手工计算，也都能在数据可用时立即得到。它们不是热身示例：如果估计模型无法超越这两条规则，
# 就不值得承担估计风险；先说明这两条规则，才能让 Notebook 后续内容成为比较，而非演示。
#
# **波动率指数**达到某个水平时，是经典的市场承压规则。该指数反映期权市场对近期波动率的预期，因此是一个
# 无须拟合、具有前瞻性的量；数十年来，约 20 一直是区分平静与承压状态的惯用阈值。
#
# 价格与自身的**长期移动平均**比较，是经典的趋势规则。高于移动平均代表上升趋势，低于移动平均代表下降
# 趋势，唯一需要选择的是窗口长度。

# %%
VOLATILITY_INDEX_THRESHOLD = 20  # 区分平静与承压状态的惯用阈值

macro = load_macro().select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "vix"})
vix = macro.to_pandas().set_index("timestamp")
vix.index = pd.DatetimeIndex(vix.index)

frame = frame.join(vix, how="left").ffill()
frame["stressed_by_index"] = (frame["vix"] > VOLATILITY_INDEX_THRESHOLD).astype(int)
frame["below_average"] = (frame["close"] < frame["moving_average"]).astype(int)

print(
    f"Sessions with the index above {VOLATILITY_INDEX_THRESHOLD}: {frame['stressed_by_index'].mean():.1%}"
)
print(f"Sessions below the {TREND_WINDOW}-session average: {frame['below_average'].mean():.1%}")
print(
    f"Sessions flagged by both: {(frame['stressed_by_index'] & frame['below_average']).mean():.1%}"
)

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(frame.index, frame["close"], linewidth=0.7, color=COLORS["blue"], label="Close")
ax.plot(
    frame.index,
    frame["moving_average"],
    linewidth=1,
    color=COLORS["amber"],
    label=f"{TREND_WINDOW}-session average",
)
ax.fill_between(
    frame.index,
    frame["close"].min(),
    frame["close"].max(),
    where=frame["below_average"] == 1,
    alpha=0.12,
    color=COLORS["negative"],
)
ax.set_ylabel("US dollars")
ax.set_title("Price against its own long average, shaded where it is below")
ax.legend(fontsize=7)

ax = axes[1]
ax.fill_between(frame.index, 0, frame["vix"], alpha=0.35, color=COLORS["amber"])
ax.axhline(VOLATILITY_INDEX_THRESHOLD, color=COLORS["negative"], linestyle="--", linewidth=0.7)
ax.set_ylabel("Index level")
ax.set_title("The volatility index against the conventional threshold")

ax = axes[2]
ax.fill_between(
    frame.index,
    0,
    frame["stressed_by_index"] + frame["below_average"],
    alpha=0.5,
    color=COLORS["copper"],
)
ax.set_yticks([0, 1, 2])
ax.set_ylabel("Rules firing")
ax.set_xlabel("Session")
ax.set_title("How many of the two rules fire at once")

fig.suptitle("Two rules that need no fitting, and how often they agree")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The upper panel draws the SPY close with "
    "its 200-session average and shades the periods below it, which cluster around 2008, "
    "2020 and 2022. The middle draws the volatility index against a dashed line at twenty, "
    "which it exceeds in the same periods. The bottom is a step series counting how many "
    "of the two rules fire, reaching two during the same episodes.",
)

# %% [markdown]
# <a id="part-2-inferring-a-state-you-cannot-see"></a>
#
# # 第 2 部分：推断不可见的状态
#
# **隐马尔可夫模型**由三部分组成：少数几个隐状态；表示从每个状态转移到其他状态概率的**转移矩阵**；以及
# 每个状态对应的**发射分布**，描述该状态通常会产生哪些观测。状态本身永远不可见；可观测到的是一串数值，
# 模型的任务是判断每个数值最可能来自哪个状态。
#
# **前向算法**逐个处理观测。它维护各状态的概率，通过转移矩阵推进这些概率，再乘以每个状态下新观测出现的
# 可能性，并重新归一化。每一步得到的都是 $P(\text{state}_t \mid \text{observations up to } t)$，
# 称为**滤波概率**；特征应使用的正是这个量。
#
# 下方示例来自一个参数已知的两状态模型，共有十个观测；规模足够小，可以直接查看打印的表格并核验结果。

# %%
N_STATES_TOY = 2
TOY_LENGTH = 10

transition = np.array([[0.95, 0.05], [0.10, 0.90]])  # 两种状态都具有持续性
state_means = np.array([0.05, -0.10])  # 平静状态向上漂移，承压状态向下漂移
state_deviations = np.array([0.06, 0.08])  # 承压状态的波动率也更高
initial = np.array([0.8, 0.2])


def sample_toy_path(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """生成一条隐状态路径及其发射的观测。"""
    states = np.zeros(TOY_LENGTH, dtype=int)
    observations = np.zeros(TOY_LENGTH)
    states[0] = rng.choice(N_STATES_TOY, p=initial)
    observations[0] = rng.normal(state_means[states[0]], state_deviations[states[0]])
    for step in range(1, TOY_LENGTH):
        states[step] = rng.choice(N_STATES_TOY, p=transition[states[step - 1]])
        observations[step] = rng.normal(state_means[states[step]], state_deviations[states[step]])
    return states, observations


# 如果状态从未切换，这条路径就没有演示意义，因此选取第一条访问了两种状态的随机种子。随机数生成器是局部的，
# 不会改变 Notebook 中其他随机数的结果。
for toy_seed in range(500):
    true_states, observations = sample_toy_path(np.random.default_rng(toy_seed))
    if true_states.min() == 0 and true_states.max() == 1:
        break

print(f"Hidden states: {true_states}")
print(f"Observations:  {np.round(observations, 4)}")


# %% [markdown]
# 两行公式写出递推过程。首先，将初始分布乘以首个观测在各状态下的似然：
#
# $$\alpha_1(k) = \pi_k\, b_k(o_1)$$
#
# 然后向前递推：
#
# $$\alpha_t(k) = b_k(o_t) \sum_{j} \alpha_{t-1}(j)\, A_{jk}$$
#
# 对 $\alpha_t$ 在各状态间进行归一化，就得到滤波概率。递推中不包含 $t$ 之后的任何信息，这正是关键所在。


# %%
def forward_algorithm(
    observations: np.ndarray,
    transition: np.ndarray,
    means: np.ndarray,
    deviations: np.ndarray,
    initial: np.ndarray,
) -> np.ndarray:
    """计算各观测对应的滤波状态概率，每行对应一个观测。"""
    n_states = len(initial)
    alpha = np.zeros((len(observations), n_states))
    alpha[0] = initial * stats.norm.pdf(observations[0], means, deviations)
    for step in range(1, len(observations)):
        emission = stats.norm.pdf(observations[step], means, deviations)
        alpha[step] = emission * (alpha[step - 1] @ transition)
    return alpha / alpha.sum(axis=1, keepdims=True)


toy_filtered = forward_algorithm(observations, transition, state_means, state_deviations, initial)

display(
    pd.DataFrame(
        {
            "observation": np.round(observations, 4),
            "true state": true_states,
            "P(calm)": toy_filtered[:, 0].round(4),
            "P(stressed)": toy_filtered[:, 1].round(4),
            "most likely": toy_filtered.argmax(axis=1),
        }
    )
)
print(
    f"Sessions where the most likely state is the true one: {(toy_filtered.argmax(axis=1) == true_states).mean():.0%}"
)

# %% [markdown]
# <a id="filtered-against-smoothed"></a>
#
# ## 滤波与平滑
#
# **平滑概率** $P(\text{state}_t \mid \text{all observations})$ 回答的是另一个问题：已知后来发生的一切，
# 市场在 $t$ 时刻处于什么状态？它对过去状态的估计更准确，但不能作为特征，因为在 $t$ 时刻，它所依据的
# 后续观测尚未发生。
#
# 两者之间的差异并非技术细节。平滑概率会在状态转换发生前上升，因为转换之后的观测告诉模型转换即将到来。
# 如果用这一列训练模型，它学到的就是用一个已经知道事件发生的特征来预测该事件。

# %%
toy_hmm = GaussianHMM(n_components=N_STATES_TOY, covariance_type="diag", n_iter=1)
toy_hmm.startprob_ = initial
toy_hmm.transmat_ = transition
toy_hmm.means_ = state_means.reshape(-1, 1)
toy_hmm.covars_ = (state_deviations**2).reshape(-1, 1)

toy_smoothed = toy_hmm.predict_proba(observations.reshape(-1, 1))
toy_difference = toy_smoothed[:, 0] - toy_filtered[:, 0]

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

steps = np.arange(TOY_LENGTH)
ax = axes[0]
ax.plot(steps, toy_filtered[:, 0], marker="o", markersize=5, color=COLORS["blue"], label="Filtered")
ax.plot(
    steps,
    toy_smoothed[:, 0],
    marker="s",
    markersize=5,
    linestyle="--",
    color=COLORS["copper"],
    label="Smoothed",
)
ax.set_ylim(-0.05, 1.05)
ax.ticklabel_format(useOffset=False, axis="y")
ax.set_ylabel("Probability of the calm state")
ax.set_title("The same ten observations, read two ways")
ax.legend(fontsize=7)

ax = axes[1]
ax.bar(steps, toy_difference, color=COLORS["copper"])
ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
ax.set_ylabel("Smoothed minus filtered")
ax.set_xlabel("Step")
ax.set_title("What the future adds, step by step")

fig.suptitle("The smoothed reading knows how the sequence ends")
show_with_alt(
    fig,
    "Two stacked panels over ten steps. The top plots the filtered and smoothed probability "
    "of the calm state; the two agree at most steps and separate around the transition, "
    "where the smoothed series has already moved and the filtered one has not. The bottom "
    "is a bar chart of the difference between them, near zero at most steps with a few "
    "large bars at and just before the transition.",
)

# %%
print(f"Mean absolute difference across the ten steps: {np.abs(toy_difference).mean():.4f}")
print(
    f"Largest at a single step: {np.abs(toy_difference).max():.4f}, at step {np.abs(toy_difference).argmax()}"
)

# %% [markdown]
# <a id="part-3-fitting-it-to-returns"></a>
#
# # 第 3 部分：用收益拟合模型
#
# 不再给定模型参数、而是对模型进行估计时，会遇到三个问题；每个问题都有常见的解决方法。
#
# **优化器会找到局部极大值。** 期望最大化算法从初始位置开始不断上升，并在遇到的第一个峰值处停止，因此
# 不同的初始位置会得到不同模型。解决方法是采用多个初始位置并保留似然最高的模型，或者选择合理的初始位置：
# 对观测值进行聚类，可以让发射分布的初始参数接近最终结果。
#
# **状态数量需要选择。** 状态越多，拟合效果总会更好，因此评价准则必须对增加状态数进行惩罚。
#
# **状态没有固定顺序。** 模型本身并未规定哪个状态对应哪种情况，因此同一模型的两次拟合可能返回顺序相反的
# 状态；由状态标签构造的特征在不同窗口中也可能含义相反。解决方法是按照模型能够确定的属性对状态排序，
# 此处使用的是各状态方差的大小。
#
# 下方四个辅助函数位于 `case_studies.utils.temporal`，而非本 Notebook 中。尤其是滤波推断需要调用 hmmlearn
# 的私有方法，因此值得集中维护：`predict_proba` 返回平滑后验，而该程序库没有公开方法返回前向递推所需的
# 发射概率。

# %%
observations_matrix = frame[["returns", "volatility"]].to_numpy()
print(
    f"Observations: {observations_matrix.shape[0]:,} sessions, {observations_matrix.shape[1]} series"
)

# %%
restart_scores = []
for seed in range(N_INITS):
    restart = GaussianHMM(
        n_components=2, covariance_type="full", n_iter=N_ITER, random_state=seed, tol=1e-4
    ).fit(observations_matrix)
    restart_scores.append(restart.score(observations_matrix))

seeded = fit_hmm_kmeans_init(observations_matrix, n_states=2, random_state=SEED, n_iter=N_ITER)
seeded_score = seeded.score(observations_matrix)

display(
    pd.DataFrame(
        [
            {
                "start": f"{N_INITS} random starts",
                "best log-likelihood": max(restart_scores),
                "worst": min(restart_scores),
                "spread": max(restart_scores) - min(restart_scores),
            },
            {
                "start": "seeded from a clustering",
                "best log-likelihood": seeded_score,
                "worst": seeded_score,
                "spread": 0.0,
            },
        ]
    )
)

# %% [markdown]
# 多个随机初始位置之间的离散程度，反映了问题的严重性：拟合后的对数似然有多大程度取决于优化器恰好从何处
# 开始，而非由数据决定。固定种子的初始位置只会给出一次结果，但一次得到结果不等于得到了更好的结果；并列
# 展示的两个数值说明了此处属于哪种情况。

# %% [markdown]
# <a id="how-many-states"></a>
#
# ## 状态数量
#
# **贝叶斯信息准则**会对每个参数施加随样本量增长的惩罚，并选择准则值最小的模型。对于包含 $d$ 个序列、
# 具有 $K$ 个状态的高斯模型，参数数量包括初始分布、转移矩阵、均值和协方差。

# %%
STATE_COUNTS = [2, 3, 4]


def parameter_count(n_states: int, n_series: int) -> int:
    """计算采用完整协方差矩阵的高斯隐马尔可夫模型的自由参数数量。"""
    return (
        (n_states - 1)
        + n_states * (n_states - 1)
        + n_states * n_series
        + n_states * n_series * (n_series + 1) // 2
    )


n_sessions, n_series = observations_matrix.shape
fitted_models = {}
selection_rows = []
for n_states in STATE_COUNTS:
    candidate = fit_hmm_kmeans_init(
        observations_matrix, n_states=n_states, random_state=SEED, n_iter=N_ITER
    )
    fitted_models[n_states] = candidate
    parameters = parameter_count(n_states, n_series)
    selection_rows.append(
        {
            "states": n_states,
            "log-likelihood": candidate.score(observations_matrix),
            "parameters": parameters,
            "BIC": -2 * candidate.score(observations_matrix) + parameters * np.log(n_sessions),
        }
    )

selection = pd.DataFrame(selection_rows)
display(selection)
print(f"Lowest BIC at {selection.loc[selection['BIC'].idxmin(), 'states']} states")

# %% [markdown]
# 准则选出的状态数量与此处采用的状态数量并不相同；应说明其中原因，而不是回避。样本内计算的准则会奖励模型
# 能够拟合的任何结构；对于较长的收益序列，更多状态总能找到更多波动率聚集现象加以描述。但这些额外状态
# 是否构成可供人采取行动的市场状态，是准则不会回答的另一个问题。
#
# 本 Notebook 后续采用两个状态，因为这些特征用于区分平静与承压，而且两状态模型在重拟合时更容易保持标签
# 可解释。这是依据特征用途作出的判断；明确说明这一点，读者才能对此提出不同看法。

# %%
N_STATES = 2
# 上方网格决定拟合了哪些状态数量；此行决定 Notebook 后续读取哪个拟合结果。两者没有其他关联，因此若编辑
# `STATE_COUNTS` 并移除 2，下面访问 `fitted_models[N_STATES]` 时就会直接触发 KeyError。
assert N_STATES in STATE_COUNTS, (
    f"N_STATES={N_STATES} was never fitted; STATE_COUNTS={STATE_COUNTS}"
)

spy_hmm = fitted_models[N_STATES]
order = sort_states_by_variance(spy_hmm)
filtered = filtered_state_probs(spy_hmm, observations_matrix)[:, order]
smoothed = spy_hmm.predict_proba(observations_matrix)[:, order]
states, _ = relabel_states(spy_hmm.predict(observations_matrix), smoothed, order)

frame["filtered_stressed"] = filtered[:, -1]
frame["smoothed_stressed"] = smoothed[:, -1]
frame["state"] = filtered.argmax(axis=1)

display(
    frame.groupby("state").agg(
        sessions=("returns", "size"),
        share=("returns", lambda column: len(column) / len(frame)),
        mean_return=("returns", "mean"),
        mean_volatility=("volatility", "mean"),
    )
)

# %% [markdown]
# 按方差排序让上表变得可读，但这一步也最容易被跳过。若不排序，标为 0 的行就对应优化器恰好先编号的状态；
# 因此在两个窗口中计算的同一列可能含义相反，模型跨重拟合读取它时也就学不到任何规律。
#
# 上方的离散状态取**滤波**概率中的最大值，而不是使用模型自身的 `predict`；后者会在整个序列上运行 Viterbi
# 算法，因此会读取未来信息。这是对同一组交易时段的两种标记方式，但只有其中一种能作为特征。

# %% [markdown]
# <a id="the-same-difference-on-real-data"></a>
#
# ## 在真实数据上观察同样的差异

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(frame.index, frame["close"], linewidth=0.6, color=COLORS["blue"])
ax.set_ylabel("US dollars")
ax.set_title("SPY close")

ax = axes[1]
ax.plot(
    frame.index, frame["filtered_stressed"], linewidth=0.6, color=COLORS["blue"], label="Filtered"
)
ax.plot(
    frame.index,
    frame["smoothed_stressed"],
    linewidth=0.6,
    alpha=0.75,
    color=COLORS["copper"],
    label="Smoothed",
)
ax.set_ylabel("Probability")
ax.set_title("Probability of the higher-variance state, both readings")
ax.legend(fontsize=7)

ax = axes[2]
ax.plot(
    frame.index,
    frame["smoothed_stressed"] - frame["filtered_stressed"],
    linewidth=0.5,
    color=COLORS["copper"],
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
ax.set_ylabel("Smoothed minus filtered")
ax.set_xlabel("Session")
ax.set_title("What reading the whole sample buys, session by session")

fig.suptitle("Two readings of one fit, and the gap between them")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws the SPY close. The middle "
    "draws the filtered and smoothed probability of the higher-variance state, which agree "
    "for long stretches near zero and near one and separate at the edges of each stressed "
    "period. The bottom draws their difference, near zero most of the time with sharp "
    "excursions in both directions clustered at those edges.",
)

# %%
difference = frame["smoothed_stressed"] - frame["filtered_stressed"]
print(f"Mean absolute difference: {difference.abs().mean():.4f}")
print(f"Sessions where it exceeds a tenth: {(difference.abs() > 0.1).mean():.1%}")
print(
    "Sessions where the two disagree about which state is more likely: "
    f"{((frame['smoothed_stressed'] > 0.5) != (frame['filtered_stressed'] > 0.5)).mean():.1%}"
)

# %% [markdown]
# 在样本的大部分时段，两者结果一致；但恰恰在特征最有用的地方，也就是承压时期的边缘，两者会出现分歧：
# 平滑结果已经转变，而滤波结果尚未转变。最后一行是值得关注的数值：在相应比例的交易时段中，两种读数会将
# 市场划分为不同状态；基于平滑列构建的回测等于免费获得了这些时段的正确答案。

# %% [markdown]
# <a id="part-4-the-columns"></a>
#
# # 第 4 部分：特征列
#
# 拟合模型会生成四种不同类型的特征。状态概率每个交易时段都会变化；转移概率及其对应的预期持续时间是
# 拟合结果的属性，因此只会在模型重拟合时变化。状态分布的熵是模型对自身确定程度的描述，也就是
# `10_uncertainty_features` 所讨论的不确定性特征，在这里无需额外计算即可得到。

# %%
transition_matrix = spy_hmm.transmat_[order][:, order]
expected_duration = 1 / (1 - np.diag(transition_matrix))

display(
    pd.DataFrame(
        transition_matrix,
        index=[f"from state {k}" for k in range(N_STATES)],
        columns=[f"to state {k}" for k in range(N_STATES)],
    )
)
print(
    "Expected sessions in each state before leaving: "
    + ", ".join(f"state {k} {duration:.0f}" for k, duration in enumerate(expected_duration))
)

# %%
frame["expected_duration"] = expected_duration[frame["state"].to_numpy()]
frame["state_entropy"] = -(filtered * np.log(np.clip(filtered, 1e-12, None))).sum(axis=1)

display(
    frame[["filtered_stressed", "state_entropy", "expected_duration"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(4)
)

# %% [markdown]
# 预期持续时间完全由转移矩阵的对角线决定：若模型在每个交易时段以概率 $p$ 离开某状态，则该状态平均
# 持续 $1/p$ 个交易时段。该特征的不同取值数量恰好等于状态数，因此它本质上是带有单位的状态标签；只有在
# 模型重拟合足够频繁、转移矩阵对角线会随之变化时，才值得保留这一列。
#
# 熵这一列包含的信息最多。当滤波概率接近 0 或 1 时，熵接近零；模型无法区分状态时，熵达到最大值，因此它
# 能标出不应信任市场状态特征的交易时段。若模型同时获得状态概率和熵，就能在熵较高时学会忽略概率特征。

# %% [markdown]
# <a id="part-5-a-second-model-of-the-same-idea"></a>
#
# # 第 5 部分：用另一种模型表达相同思路
#
# **马尔可夫切换自回归模型**用另一种机制描述同一现象。它不假设状态会发射观测，而是拟合一个方差（以及可选的
# 系数）会在不同市场状态间切换的自回归模型。它通过最大似然而非期望最大化进行估计，并产生同样的两种读数。
#
# 同时拟合这两种模型是值得的，因为模型设定不同而结果一致，比任何一个模型对自身结果的信心更能说明数据中
# 确实存在市场状态。

# %%
switching = MarkovAutoregression(
    frame["returns"], k_regimes=N_STATES, order=1, switching_ar=False, switching_variance=True
).fit(disp=False)

variances = np.array([switching.params[f"sigma2[{k}]"] for k in range(N_STATES)])
higher_variance_regime = int(np.argmax(variances))
print(f"Fitted variance by regime: {np.round(variances, 4)}")
print(f"The higher-variance regime is regime {higher_variance_regime}")

switching_filtered = switching.filtered_marginal_probabilities[higher_variance_regime]
frame["switching_stressed"] = switching_filtered.reindex(frame.index)

# %% [markdown]
# <a id="where-the-four-readings-agree"></a>
#
# ## 四种读数的一致之处
#
# 四种读数描述相同的交易时段：第 1 部分的两条规则、隐马尔可夫模型的滤波概率，以及切换模型的读数。它们
# 衡量的并非同一事物。指数阈值读取期权市场的预期，移动平均读取趋势，两种拟合模型读取近期价格变动幅度。
# 它们的一致具有信息价值，而出现分歧并不说明任何一种方法出错。

# %%
comparison = frame[
    ["stressed_by_index", "below_average", "filtered_stressed", "switching_stressed"]
].dropna()
indicators = pd.DataFrame(
    {
        "volatility index above the threshold": comparison["stressed_by_index"].astype(bool),
        "price below its long average": comparison["below_average"].astype(bool),
        "hidden Markov model, filtered": comparison["filtered_stressed"] > 0.5,
        "switching model, filtered": comparison["switching_stressed"] > 0.5,
    }
)

display(
    pd.DataFrame(
        {
            "share of sessions flagged": indicators.mean(),
            "agreement with the hidden Markov model": indicators.apply(
                lambda column: (column == indicators["hidden Markov model, filtered"]).mean()
            ),
        }
    ).round(3)
)
print(f"Sessions flagged by all four: {indicators.all(axis=1).mean():.1%}")
print(f"Sessions flagged by none: {(~indicators).all(axis=1).mean():.1%}")

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(frame.index, frame["close"], linewidth=0.6, color=COLORS["blue"])
ax.set_ylabel("US dollars")
ax.set_title("SPY close")

for ax, column, color, title in [
    (axes[1], "stressed_by_index", COLORS["amber"], "Volatility index above the threshold"),
    (axes[2], "filtered_stressed", COLORS["blue"], "Hidden Markov model, filtered probability"),
    (axes[3], "switching_stressed", COLORS["copper"], "Switching model, filtered probability"),
]:
    ax.fill_between(frame.index, 0, frame[column].fillna(0), alpha=0.7, color=color)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Flag" if column == "stressed_by_index" else "Probability")
    ax.set_title(title)
axes[-1].set_xlabel("Session")

fig.suptitle("Three readings of stress, on the same sessions")
show_with_alt(
    fig,
    "Four stacked panels sharing a time axis. The top draws the SPY close. Below it, three "
    "filled series: a binary flag from the volatility index, and the filtered probabilities "
    "from the hidden Markov model and the switching model. All three fill in during 2008, "
    "2011, 2020 and 2022, with the switching model changing state far more often than "
    "either of the others and the hidden Markov model holding a state for long blocks "
    "while the index flag flickers within them.",
)

# %% [markdown]
# <a id="part-6-regime-without-a-model"></a>
#
# # 第 6 部分：不使用模型的市场状态指标
#
# `ml4t.engineer.features.regime` 提供了一组仅依据价格结构、通过固定规则划分市场状态的指标。它们是确定性的，
# 无须拟合，也可在同一交易时段获得。它们划分的是趋势状态，而非波动率状态，因此回答的问题与上方模型不同；
# 两者之间的重合程度是一项度量，而非验证。

# %%
INDICATOR_WINDOWS = {"choppiness": 14, "hurst": 100, "efficiency": 20, "trend": 30}

indicator_frame = (
    spy.with_columns(
        choppiness=choppiness_index("high", "low", "close", period=INDICATOR_WINDOWS["choppiness"]),
        hurst=hurst_exponent("close", period=INDICATOR_WINDOWS["hurst"]),
        efficiency=fractal_efficiency("close", period=INDICATOR_WINDOWS["efficiency"]),
        trend_intensity=trend_intensity_index("close", period=INDICATOR_WINDOWS["trend"]),
        classification=market_regime_classifier("high", "low", "close", "volume"),
    )
    .drop_nulls()
    .to_pandas()
    .set_index("timestamp")
)
indicator_frame.index = pd.DatetimeIndex(indicator_frame.index)

display(
    indicator_frame[["choppiness", "hurst", "efficiency", "trend_intensity"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(3)
)
print(
    "Share of sessions in each classification: "
    + ", ".join(
        f"{value} {share:.1%}"
        for value, share in indicator_frame["classification"].value_counts(normalize=True).items()
    )
)

# %%
shared = frame.index.intersection(indicator_frame.index)
model_stressed = frame.loc[shared, "filtered_stressed"] > 0.5
classifier_range_bound = indicator_frame.loc[shared, "classification"] == -1

print(f"Sessions the model calls stressed: {model_stressed.mean():.1%}")
print(f"Sessions the classifier calls range-bound: {classifier_range_bound.mean():.1%}")
print(f"Sessions where the two agree: {(model_stressed == classifier_range_bound).mean():.1%}")
joint = float((model_stressed & classifier_range_bound).mean())
independent = float(model_stressed.mean() * classifier_range_bound.mean())
print(f"Stressed and range-bound together: {joint:.1%}")
print(f"What independence would give: {independent:.1%}")
print(f"Ratio of the two: {joint / independent:.2f}")

# %% [markdown]
# 一致率并不值得关注。两个标签标记的样本比例相差很大，因此它们大多是在同时报告否；此处超过一半的一致率
# 几乎没有意义。
#
# 最后三行才包含实质信息，值得仔细解读。两个标签同时出现的频率，*低于*它们相互独立时的预期频率。
#
# 解读该数值前，应准确说明分类器输出 -1 的含义：它代表区间震荡状态，即 ADX 和震荡指标规则都判断价格
# 没有趋势时触发。它既不表示方向，也不表示价格变动幅度；震荡市场也可能出现大幅变动。因此，这两个标签
# 衡量的是不同属性；它们的重合程度低于独立情形的幅度，是本样本呈现的结果，而非定义本身决定的。在其他
# 样本中，结果可能相反。
#
# 这正是应同时保留两个指标、而不是二选一的原因。一个指标说明价格变动幅度，另一个说明是否存在趋势；
# 条件规则通常需要分别使用两者，应避免将它们合并成一个标签。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 含义 | 是否具有因果性 |
# |---|---|---|
# | `filtered_stressed` | 前向递推得到的高方差状态概率 | 推断过程具有因果性，参数不具有因果性 |
# | `state` | 概率较高的状态 | 同上 |
# | `state_entropy` | 模型在不同状态之间的犹豫程度 | 同上 |
# | `expected_duration` | 模型对当前状态持续时间的预期 | 拟合结果的属性 |
# | `switching_stressed` | 切换模型得到的相同概率 | 同上 |
# | `stressed_by_index`, `below_average` | 第 1 部分的两条规则 | 完全具有因果性，因为无须估计 |
#
# 表中“是否具有因果性”一列需要结合限定条件来阅读。此处所有概率都是滤波概率，因此其**推断过程**仅使用
# 截至该交易时段的观测。但模型的**参数**是在整个样本上拟合得到的，因此某个交易时段的概率来自一个已经
# 读取了所有后续交易时段的转移矩阵。严格符合时点要求的流水线，会在每个折的训练区间内重新拟合模型，并
# 提取该折内的滤波概率；`case_studies/etfs/04_model_based_features.py` 正是这样做的，回测也应读取这样的结果。
#
# 本 Notebook 只进行一次拟合，因为此处要讲解的是滤波推断和平滑推断之间的区别；若逐折重拟合，同一幅图中
# 就会同时展示另一个问题。本 Notebook 不会将结果写入磁盘，因此下游不会读取到参数已看到自身未来信息的列。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **两条无须拟合的规则构成基准。** 指数阈值和长期移动平均透明、及时，也不存在估计风险。拟合模型只有
#    在某方面超越它们，才值得采用。
# 2. **使用滤波结果，不使用平滑结果。** 前向递推以过去信息为条件；平滑后验则使用所有信息。两者恰好在
#    市场状态特征旨在捕捉的状态转换处出现分歧，Notebook 也衡量了这种分歧所覆盖的交易时段比例。
# 3. **离散标签与概率一样需要谨慎处理。** 模型自身的 `predict` 会对整个序列进行解码，因此从中提取的状态
#    标签会读取未来，即使其旁边的概率没有读取未来。
# 4. **拟合市场状态模型会遇到三个问题，每个都有对应的处理方法。** 局部最优可通过固定种子或多次随机
#    启动来应对；状态数量可通过包含复杂度惩罚的准则，再结合特征用途来判断；状态顺序任意的问题，则可根据
#    模型能够确定的属性对状态排序。
# 5. **滤波推断不等于符合时点要求的特征。** 模型参数也需要拟合；在整个样本上拟合会让每个较晚的交易时段
#    都进入较早时段的概率中。逐折重拟合可以消除这一问题，代价是每折都要拟合一次；
#    `case_studies/etfs/04_model_based_features.py` 展示了这一做法。
#
# **已知局限。** 此处只使用一个标的、一次拟合和一个样本。选择两状态模型的依据并非准则结果，而是上文
# 已说明、读者可能不同意的判断。模型与指标之间的比较度量的是两种市场状态定义的重合程度，并不能验证其中
# 任何一种方法。此外，此处没有评估市场状态特征是否能改进下游模型；这才是决定是否值得使用这些特征的唯一
# 问题，`13_regime_as_feature` 将对此进行检验。
#
# **下一节**：`12_wasserstein_regimes` 对完整分布进行聚类，而非拟合状态模型；`13_regime_as_feature` 将
# 市场状态概率作为模型特征，并衡量其作用。
