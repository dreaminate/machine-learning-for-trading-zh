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
# <a id="kalman-filters-for-financial-feature-extraction"></a>
#
# # 用 Kalman Filter 提取金融特征
#
# **第 9 章 | 第 9.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 移动平均通过固定数量、固定权重的历史观测，回答“忽略噪声时价格是多少”。**Kalman 滤波器**使用
# 显式模型描述价格如何变化、观测噪声有多大，从而回答同一问题；它根据这两项而不是窗口长度，决定
# 每个新观测值得信任多少。移动平均只有一个参数，而滤波器包含一个模型；每个新观测都会同时更新估计值
# 及其不确定性。
#
# **学习目标**
#
# - 写出价格序列的两部分模型：一部分描述基础水平及其变化速率如何演变，另一部分描述价格观测中的噪声；
#   并实现观测到来时同时更新二者的递推过程。
# - 将递推生成的四项量作为特征来解读：估计水平、水平变化速率、每个新观测带来的意外程度，以及估计值
#   的不确定性。
# - 使用最大似然估计数据中的两项噪声参数，而非手动指定；并沿样本时间向前重拟合参数，避免特征读取
#   根据其未来数据估计出的设置。
# - 估计随时间变化的双资产对冲比率，并说明 Kalman 滤波器能完成哪些滚动回归无法做到的事情。
#
# **书中对应内容**
#
# 第 9 章第 9.2 节（转换信号以揭示隐藏结构）。
#
# **前置条件**
#
# 矩阵乘法与求逆。先阅读 `01_visual_diagnostics`，了解平稳序列的含义；下方的创新项应满足平稳性。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""Kalman 滤波器：交易系统中的状态空间特征提取。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from scipy.optimize import minimize
from scipy.stats import linregress

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2018-01-01"
END_DATE = "2023-12-31"

# %% [markdown]
# <a id="the-series"></a>
#
# ## 序列
#
# 使用六年的 SPY 日收盘价，之后还会使用相同时间区间的 QQQ 进行配对分析。滤波器作用于价格水平，
# 而非收益，因为它要估计的是缓慢变化的水平，而观测价格则会上下跳动。

# %%
etfs = load_etfs()

spy = (
    etfs.filter(pl.col("symbol") == "SPY")
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
)

prices = spy["close"].to_numpy()
sessions = spy["timestamp"].to_list()
print(f"SPY: {len(prices):,} sessions ({sessions[0]} to {sessions[-1]})")

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# 滤波器需要两条模型假设：第一条描述在没有观测时待估量如何变化；第二条描述观测值与待估量之间的关系。
#
# **状态**是我们追踪的对象，此处包含两部分：价格水平，以及该水平每个交易时段的变化量。
#
# $$\mathbf{x}_t = [\text{level}_t, \; \text{slope}_t]^\top$$
#
# **状态转移方程**表示价格水平按自身斜率前进，而斜率保持不变；二者都会受到噪声扰动。这是*局部线性
# 趋势*模型：水平会漂移，漂移速率本身也会发生变化。
#
# $$\mathbf{x}_t = \mathbf{F}\mathbf{x}_{t-1} + \mathbf{w}_t, \qquad
# \mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad
# \mathbf{w}_t \sim N(\mathbf{0}, \mathbf{Q})$$
#
# **观测方程**表示收盘价等于价格水平加上噪声。斜率无法直接观测，只能根据价格水平的变化推断。
#
# $$y_t = \mathbf{H}\mathbf{x}_t + v_t, \qquad \mathbf{H} = [1, \; 0], \qquad
# v_t \sim N(0, R)$$
#
# $\mathbf{Q}$ 和 $R$ 是决定滤波器行为的两个参数。$\mathbf{Q}$ 表示状态本身允许变化多少；$R$ 表示
# 观测中噪声的大小。二者的比例决定滤波器的主要行为：若 $R$ 相较于 $\mathbf{Q}$ 较大，说明观测噪声
# 较多而状态较稳定，因此估计值几乎不动；反之则说明观测值接近真实状态，估计值会跟随观测。

# %% [markdown]
# <a id="the-recursion"></a>
#
# ## 递推过程
#
# 每个交易时段执行三个步骤。
#
# **预测。** 根据状态转移方程推进状态及其协方差，得到下一期估计值并增加其不确定性，因为
# $\mathbf{Q}$ 会加到协方差中。
#
# **计算创新。** **创新项**是新观测中无法由预测解释的部分，记为 $y_t - \mathbf{H}\hat{\mathbf{x}}_{t|t-1}$。
# 若模型设定正确，该项应为不可预测的噪声，因此既是滤波器自身的诊断量，也可作为特征：创新项较大
# 表示该交易时段令模型意外。
#
# **更新。** **Kalman 增益** $\mathbf{K}$ 决定采纳多少创新项。它反映状态不确定性相对于预测总不确定性
# 的比例：状态估计越不确定，增益越大；观测噪声越大，增益越小。估计值会按“增益乘以创新项”移动，
# 协方差则随之收缩。
#
# 该函数还会累计这些参数设定下观测值的**对数似然**，供下一节最大化。似然最初几项主要由刻意设得
# 宽松的初始协方差决定，而非由噪声参数决定，因此使用 `burn_in` 丢弃这些初始项。


# %%
def kalman_local_linear(
    prices: np.ndarray,
    observation_noise: float | np.ndarray,
    level_noise: float | np.ndarray,
    slope_noise: float | np.ndarray,
    burn_in: int = 0,
) -> dict:
    """局部线性趋势滤波器。噪声参数可以是标量，也可以是逐交易时段的数组。"""
    n = len(prices)
    obs_noise = np.broadcast_to(np.asarray(observation_noise, dtype=float), (n,))
    lvl_noise = np.broadcast_to(np.asarray(level_noise, dtype=float), (n,))
    slp_noise = np.broadcast_to(np.asarray(slope_noise, dtype=float), (n,))

    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])

    state = np.array([prices[0], 0.0])
    covariance = np.eye(2) * 10.0

    out = {name: np.zeros(n) for name in ("level", "slope", "innovation", "uncertainty")}
    log_likelihood = 0.0

    for t in range(n):
        state_pred = transition @ state
        cov_pred = transition @ covariance @ transition.T + np.diag([lvl_noise[t], slp_noise[t]])

        innovation = prices[t] - observation @ state_pred
        innovation_var = observation @ cov_pred @ observation.T + obs_noise[t]

        if t >= burn_in:
            log_likelihood += -0.5 * (
                np.log(2 * np.pi * innovation_var[0, 0]) + innovation[0] ** 2 / innovation_var[0, 0]
            )

        gain = cov_pred @ observation.T @ np.linalg.inv(innovation_var)
        state = state_pred + gain @ innovation
        covariance = (np.eye(2) - gain @ observation) @ cov_pred

        out["level"][t], out["slope"][t] = state
        out["innovation"][t] = innovation[0]
        out["uncertainty"][t] = covariance[0, 0]

    out["log_likelihood"] = log_likelihood
    return out


# %% [markdown]
# <a id="what-the-filter-produces"></a>
#
# ## 滤波器的输出
#
# 先手动设定参数运行一次，并刻意设置为平滑方向：观测方差远大于水平方差，使滤波器认为每个收盘价都
# 含较多噪声，因此估计值变化较慢。四个面板分别展示四项特征。

# %%
HAND_SET = {"observation_noise": 1.0, "level_noise": 0.01, "slope_noise": 0.001}
LIKELIHOOD_BURN_IN = 20  # 初始协方差影响较大的交易时段数

kf_hand = kalman_local_linear(prices, **HAND_SET, burn_in=LIKELIHOOD_BURN_IN)

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(sessions, prices, linewidth=0.5, alpha=0.5, color=COLORS["neutral"], label="Close")
ax.plot(sessions, kf_hand["level"], linewidth=1, color=COLORS["blue"], label="Estimated level")
ax.set_ylabel("US dollars")
ax.set_title("Close and estimated level")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(sessions, kf_hand["slope"], linewidth=0.8, color=COLORS["amber"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Dollars per session")
ax.set_title("Slope: how fast the level is moving")

ax = axes[2]
ax.plot(sessions, kf_hand["innovation"], linewidth=0.5, alpha=0.8, color=COLORS["copper"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("US dollars")
ax.set_title("Innovation: what each close did that the prediction did not expect")

ax = axes[3]
ax.plot(sessions, kf_hand["uncertainty"], linewidth=0.8, color=COLORS["slate"])
ax.set_ylabel("Variance")
ax.set_xlabel("Session")
ax.set_title("Uncertainty settles once the filter has seen enough")

fig.suptitle("One pass of the filter produces four series")
show_with_alt(
    fig,
    "Four stacked panels sharing a time axis. The first draws the SPY close in grey with "
    "the estimated level over it; the two are indistinguishable at this vertical scale. "
    "The second is "
    "the slope, oscillating around zero and turning negative through 2022. The third is "
    "the innovation, a band of noise around zero with the widest excursions in early 2020. "
    "The fourth is the level variance, which falls steeply over the first few sessions and "
    "is then flat for the rest of the sample.",
)

# %% [markdown]
# 顶部面板的垂直范围为数百美元，而估计值始终在收盘价数美元范围内，因此两条线几乎重叠。参数决定
# 两者相距多远；下一节会测量这一差距，而不让读者仅凭图形判断。
#
# 底部面板也值得留意。初始协方差表示滤波器一开始一无所知，因此初始估计不确定；数个交易时段后，
# 不确定性趋于稳定。这个稳定值由参数而非数据决定：当 $\mathbf{Q}$ 和 $R$ 固定时，协方差递推会
# 收敛至一个固定点，Kalman 增益也随之收敛。收敛之后，滤波器成为固定线性滤波器；除非参数发生改变，
# 不确定性特征不再携带新的信息。

# %% [markdown]
# <a id="fitting-the-two-settings-instead-of-choosing-them"></a>
#
# ## 拟合两个参数，而非手动选择
#
# 上方展示了手动设定参数带来的后果：水平估计存在滞后，因为手动设定的观测噪声是水平噪声的 100 倍，
# 但这一关于 SPY 的假设并未验证。**最大似然**可以用估计取代猜测。滤波器已能计算给定噪声方差时观测
# 价格的似然，因此对噪声方差进行最大化，就能选择使数据最可能出现的参数。
#
# 优化器在方差的对数空间中搜索，以保证尝试的方差始终为正。此处只使用**训练集切分**进行优化，而非
# 全样本，因为这些参数是拟合得到的；下方对参数的每次使用，都应作用于未参与其拟合的数据。

# %%
TRAIN_FRACTION = 0.6
train_end = int(len(prices) * TRAIN_FRACTION)
LOG_START = np.log([1.0, 0.01, 0.001])


def negative_log_likelihood(log_params: np.ndarray, series: np.ndarray) -> float:
    """将滤波器的对数似然取负，并表示为对数噪声方差的函数。"""
    result = kalman_local_linear(series, *np.exp(log_params), burn_in=LIKELIHOOD_BURN_IN)
    return -result["log_likelihood"]


fit = minimize(
    negative_log_likelihood,
    LOG_START,
    args=(prices[:train_end],),
    method="Nelder-Mead",
    options={"maxiter": 500},
)
fitted = np.exp(fit.x)

display(
    pd.DataFrame(
        [
            {
                "setting": "observation variance R",
                "hand set": HAND_SET["observation_noise"],
                "fitted": fitted[0],
            },
            {
                "setting": "level variance, Q",
                "hand set": HAND_SET["level_noise"],
                "fitted": fitted[1],
            },
            {
                "setting": "slope variance, Q",
                "hand set": HAND_SET["slope_noise"],
                "fitted": fitted[2],
            },
        ]
    )
)

# %% [markdown]
# 方差本身难以直接相互比较，因此观察两组参数分别会让滤波器如何运行。水平估计与收盘价之间的差距，
# 以美元为单位体现滤波器是在平滑还是跟踪；对数似然则反映数据偏好哪组参数。

# %%
behaviour = []
for label, params in [("hand set", tuple(HAND_SET.values())), ("fitted", tuple(fitted))]:
    run = kalman_local_linear(prices, *params, burn_in=LIKELIHOOD_BURN_IN)
    behaviour.append(
        {
            "settings": label,
            "mean gap to the close, dollars": np.abs(run["level"] - prices).mean(),
            "log-likelihood": run["log_likelihood"],
        }
    )
display(pd.DataFrame(behaviour))

# %% [markdown]
# 拟合结果明显偏离平滑方向。对数似然和收盘价差距都表明，手动为 SPY 设定参数的方向有误：在日频下，
# 收盘价几乎是自身变化幅度很大的水平值的精确观测；换言之，该序列看起来像随机游走。使用拟合参数后，
# 滤波器会跟踪收盘价，其斜率接近上一交易时段的价格变化，而非持续数周的趋势。
#
# 这一变化由哪一个状态方差吸收，远没有“必须由其中一项吸收”这一点确定。水平变化可能来自水平自身的
# 噪声，也可能来自斜率噪声拖动水平；由于二者都不可直接观测，数据无法区分这两种解释。因此，似然曲面
# 沿这一权衡方向几乎是平坦的，从其他起点开始的无界搜索会收敛到不同边界，但似然相近。由于参数识别较弱，
# 下方的 walk-forward 拟合使用有界优化器。

# %% [markdown]
# <a id="refitting-forward"></a>
#
# ## 沿时间前向重拟合
#
# 只在一份训练切分上拟合，仍会将同一组参数应用于其从未见过的年份。在滚动窗口上重拟合，能让样本的
# 每个部分都使用在此前结束的窗口上估计的参数。`REFIT_WINDOW` 表示每次拟合读取多少历史数据，
# `REFIT_STEP` 表示重拟合的频率；参数边界则避免优化器落入无界搜索曾到达的平坦区域。

# %%
REFIT_WINDOW = 504  # 每次拟合读取的交易时段数：约两年
REFIT_STEP = 63  # 两次拟合之间的交易时段数：约一个季度
LOG_BOUNDS = [(-5, 5), (-5, 5), (-15, 5)]  # 对数方差范围；第三项允许取小得多的值

refits = []
for start in range(0, len(prices) - REFIT_WINDOW, REFIT_STEP):
    window = prices[start : start + REFIT_WINDOW]
    fit_window = minimize(
        negative_log_likelihood,
        LOG_START,
        args=(window,),
        method="L-BFGS-B",
        bounds=LOG_BOUNDS,
        options={"maxiter": 200},
    )
    obs, level, slope = np.exp(fit_window.x)
    refits.append(
        {
            "effective_from": sessions[start + REFIT_WINDOW],
            "observation_variance": obs,
            "level_variance": level,
            "slope_variance": slope,
            "level_over_observation": level / obs,
        }
    )

refit_df = pd.DataFrame(refits).set_index("effective_from")
display(refit_df.head())

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
ax.plot(
    refit_df.index, refit_df["observation_variance"], linewidth=1, color=COLORS["blue"], label="R"
)
ax.plot(
    refit_df.index,
    refit_df["level_variance"],
    linewidth=1,
    color=COLORS["amber"],
    label="Q for the level",
)
ax.set_yscale("log")
ax.set_ylabel("Variance, log scale")
ax.set_title("Both variances move with the window")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(refit_df.index, refit_df["level_over_observation"], linewidth=1, color=COLORS["copper"])
ax.axhline(1, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_yscale("log")
ax.set_ylabel("Ratio, log scale")
ax.set_xlabel("Session the settings take effect")
ax.set_title("Above the line the filter tracks; below it the filter smooths")

fig.suptitle(f"Settings refitted every {REFIT_STEP} sessions, on {REFIT_WINDOW} sessions")
show_with_alt(
    fig,
    "Two stacked panels over the refit dates. The top panel plots the observation variance "
    "and the level variance on a log scale: the level variance rises steadily while the "
    "observation variance falls away to a floor in the last few windows. The bottom panel "
    "plots their ratio, also on a log scale, against a dashed reference at one; it stays "
    "above the line throughout and climbs by three orders of magnitude at the end.",
)

# %% [markdown]
# 这个比率最易解读：高于 1 时，滤波器更相信观测值，因此会跟踪价格；低于 1 时，它更相信模型，因此
# 会进行平滑。该比率在样本期内变化了多个数量级，这正是需要重新拟合的原因。将同一组参数应用于六年，
# 等于假设水平变化幅度与观测噪声之间的平衡保持不变，而图中结果表明该平衡实际发生了变化。
#
# 在样本后段，参数边界也开始发挥作用。统计有多少次重拟合的观测方差落在边界下限上：这表示似然还
# 会继续缩小该方差，相当于模型认为收盘价测量没有误差，滤波器应直接复制观测值。边界是避免滤波器退化
# 为恒等映射的唯一约束；这是建模选择，而非数据结论。

# %%
at_lower_bound = np.isclose(np.log(refit_df["observation_variance"]), LOG_BOUNDS[0][0])
print(
    f"Refits with the observation variance on its lower bound: {at_lower_bound.sum()} of {len(refit_df)}"
)

# %% [markdown]
# <a id="features-from-settings-the-feature-did-not-see"></a>
#
# ## 使用特征未见过的拟合参数生成特征
#
# 将最近一次拟合得到的参数向前延用，并据此运行滤波器，即可将重拟合结果转为特征；每个交易时段使用的
# 都是在其之前结束的窗口上估计的参数。第一次重拟合之前没有已拟合的参数，因此下方分析将这些时段排除，
# 而不是使用猜测值进行滤波。


# %%
def schedule_from_refits(refit_frame: pd.DataFrame, index: list, column: str) -> np.ndarray:
    """为每个交易时段返回一个数值，并沿用最近一次生效的重拟合结果。"""
    series = pd.Series(refit_frame[column].to_numpy(), index=refit_frame.index)
    return series.reindex(pd.DatetimeIndex(index), method="ffill").to_numpy()


schedule = {
    name: schedule_from_refits(refit_df, sessions, column)
    for name, column in [
        ("observation_noise", "observation_variance"),
        ("level_noise", "level_variance"),
        ("slope_noise", "slope_variance"),
    ]
}
fitted_from = ~np.isnan(schedule["observation_noise"])
filled = {name: np.nan_to_num(values, nan=1.0) for name, values in schedule.items()}

kf_walk = kalman_local_linear(prices, **filled)
print(
    f"Sessions filtered with settings fitted before them: {fitted_from.sum():,} of {len(prices):,}"
)

# %% [markdown]
# <a id="against-a-moving-average-and-a-rolling-regression"></a>
#
# ## 与移动平均和滚动回归对照
#
# 两种基准方法都使用固定窗口。指数移动平均通过固定衰减率平滑水平；滚动普通最小二乘斜率则对最近
# `BASELINE_WINDOW` 个收盘价拟合直线，以估计趋势。两种方法在所有市场中均采用相同权重，也都不提供
# 结果不确定性信息。滤波器的权重取决于参数，而参数取决于其拟合窗口。
#
# 下方图表只展示重拟合覆盖的交易时段，原因与后续评分相同：首次重拟合前没有已拟合的参数可用于滤波。

# %%
BASELINE_WINDOW = 20

ema = pd.Series(prices).ewm(span=BASELINE_WINDOW, adjust=False).mean().to_numpy()

rolling_slope = np.full(len(prices), np.nan)
steps = np.arange(BASELINE_WINDOW)
for t in range(BASELINE_WINDOW, len(prices)):
    rolling_slope[t] = linregress(steps, prices[t - BASELINE_WINDOW : t]).slope

# %%
shown = np.where(fitted_from, 1.0, np.nan)  # 将未覆盖到的交易时段置空

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
ax.plot(
    sessions,
    (kf_walk["level"] - prices) * shown,
    linewidth=0.8,
    color=COLORS["blue"],
    label="Filter level",
)
ax.plot(
    sessions,
    (ema - prices) * shown,
    linewidth=0.8,
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{BASELINE_WINDOW}-session EMA",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("US dollars")
ax.set_title("Distance from the close: how much each estimate smooths")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(
    sessions,
    kf_walk["slope"] * shown / np.nanstd(kf_walk["slope"][fitted_from]),
    linewidth=0.8,
    color=COLORS["blue"],
    label="Filter slope",
)
ax.plot(
    sessions,
    rolling_slope * shown / np.nanstd(rolling_slope[fitted_from]),
    linewidth=0.8,
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{BASELINE_WINDOW}-session OLS slope",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
ax.set_title("The two trend estimates are not equally smooth")
ax.legend(fontsize=7)

fig.suptitle("Adaptive weights against fixed weights")
show_with_alt(
    fig,
    "Two stacked panels covering the sessions the refits reach. The top plots how far each "
    "level estimate sits from the close: the filter stays within a few dollars of zero "
    "throughout while the moving average swings much further either side, its largest "
    "single excursion at the start of 2020 and its widest run of them through 2022. The "
    "bottom plots the two trend estimates in standard-deviation units: "
    "the rolling regression slope crosses zero repeatedly while the filter slope is much "
    "smoother and stays on one side for long stretches.",
)

# %% [markdown]
# <a id="do-they-predict-anything"></a>
#
# ## 这些特征是否具有预测力？
#
# **信息系数**是某个交易时段读取的特征与其后若干交易时段收益之间的相关性。它回答该特征是否包含
# 未来信息，其正负号则表示预测方向。
#
# 评分只使用参数在此前拟合的交易时段；前向收益是该特征无法看到的信息。

# %%
FORWARD_SESSIONS = 5

forward_return = np.full(len(prices), np.nan)
forward_return[:-FORWARD_SESSIONS] = (
    prices[FORWARD_SESSIONS:] - prices[:-FORWARD_SESSIONS]
) / prices[:-FORWARD_SESSIONS]

candidates = {
    "filter slope": kf_walk["slope"],
    "filter innovation": kf_walk["innovation"],
    f"{BASELINE_WINDOW}-session OLS slope": rolling_slope,
}

ic_rows = []
for name, feature in candidates.items():
    scored = fitted_from & ~np.isnan(feature) & ~np.isnan(forward_return)
    ic_rows.append(
        {
            "feature": name,
            "sessions scored": int(scored.sum()),
            "information coefficient": np.corrcoef(feature[scored], forward_return[scored])[0, 1],
        }
    )

display(pd.DataFrame(ic_rows))

# %% [markdown]
# 先看正负号，再看数值大小。负信息系数表示估计值上升后价格下跌，即短期反转而非动量；对宽基指数而言，
# 这也是该期限下预期的符号。
#
# 不要将任一结果解读为显著性检验。前向窗口彼此重叠：相邻交易时段的五日窗口中有四日相同，因此评分
# 样本远非相互独立。若假定其相互独立来计算标准误，标准误会小数倍。`01_visual_diagnostics` 中的
# 滚动平稳性特征也存在相同问题，因为它们基于重叠窗口拟合，因此彼此相关。
#
# 数值大小容易让人进行上一幅图已指出并不成立的比较。有界拟合将状态的几乎所有变化都归于水平，斜率
# 几乎不变，因此滤波器斜率比四周回归线变化慢得多：上方两个面板显示，一个估计值反复穿越零，另一个
# 则数月保持同一符号。二者是不同期限上的趋势估计，却都用五日收益评分；无论哪个数值较高，比较的都是
# 不同预测期限，而非不同估计方法。
#
# 若要比较估计方法，必须先固定预测期限：要么约束滤波器参数，使其水平估计具有与滚动窗口相同的平滑度；
# 要么根据各估计方法对应的预测期限，分别使用相应的前向窗口评分。两种做法都比直接读取表中两个数值
# 更费工夫，这正是此处需要说明的重点。

# %% [markdown]
# <a id="a-hedge-ratio-that-is-allowed-to-move"></a>
#
# ## 允许变化的对冲比率
#
# 配对交易以一个资产对冲另一个资产的一定倍数，该倍数称为**对冲比率**。通过固定窗口回归估计它，
# 必须面对一个难以两全的选择：窗口短则噪声大，窗口长则变化慢，而对冲比率本身也并非常数。
#
# 同一个滤波器也能估计对冲比率，只需重新解释相同方程。状态为一对回归系数，转移方程假设它们遵循
# 随机游走，观测行中包含解释变量资产的价格，因此模型为
# $y_t = \beta_t x_t + \alpha_t + \varepsilon_t$ with both coefficients free to drift.
#
# 两个参数控制该模型。`DELTA` 通过 $\mathbf{Q} = \frac{\delta}{1-\delta}\mathbf{I}$ 设置系数
# 每个交易时段可变化的程度：本例取值下，系数每日变化很小，但一年下来变化明显。`PAIR_OBS_VAR` 是
# 定价误差方差，单位为美元平方；它依据固定回归残差设定，而非凭空假定。该回归只在起始预热期拟合，
# 且本节不会报告预热期内的结果，因为从全样本估计方差会将后续价格信息引入此前对冲比率的 Kalman 增益。


# %%
def kalman_hedge_ratio(x: np.ndarray, y: np.ndarray, delta: float, obs_var: float) -> dict:
    """使用随机游走系数，对 *y* 关于 *x* 做时变回归。"""
    n = len(x)
    state = np.array([0.0, 0.0])
    covariance = np.eye(2)
    drift = delta / (1 - delta) * np.eye(2)

    out = {name: np.zeros(n) for name in ("beta", "alpha", "innovation", "uncertainty")}
    for t in range(n):
        observation = np.array([[x[t], 1.0]])
        cov_pred = covariance + drift

        innovation = y[t] - (observation @ state)[0]
        innovation_var = (observation @ cov_pred @ observation.T)[0, 0] + obs_var

        gain = (cov_pred @ observation.T / innovation_var).flatten()
        state = state + gain * innovation
        covariance = (np.eye(2) - np.outer(gain, observation)) @ cov_pred

        out["beta"][t], out["alpha"][t] = state
        out["innovation"][t] = innovation
        out["uncertainty"][t] = covariance[0, 0]
    return out


# %%
PAIR_SYMBOL = "QQQ"
DELTA = 1e-3
HEDGE_WINDOW = 60  # 与滤波器对比的滚动回归窗口交易时段数
HEDGE_BURN_IN = 252  # 用于设定观测方差的交易时段数；不报告预热期结果

pair = (
    etfs.filter(pl.col("symbol") == PAIR_SYMBOL)
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .select(["timestamp", "close"])
    .rename({"close": "pair_close"})
)
paired = (
    spy.select(["timestamp", "close"]).join(pair, on="timestamp", how="inner").sort("timestamp")
)

spy_px = paired["close"].to_numpy()
pair_px = paired["pair_close"].to_numpy()
pair_sessions = paired["timestamp"].to_list()

# 观测方差为固定回归的残差方差，该回归仅在预热期拟合。若根据整组配对数据计算该值，后续价格便会进入
# 生成此前每个对冲比率的 Kalman 增益。
burn_in = slice(0, HEDGE_BURN_IN)
static = linregress(pair_px[burn_in], spy_px[burn_in])
PAIR_OBS_VAR = float(np.var(spy_px[burn_in] - (static.slope * pair_px[burn_in] + static.intercept)))

hedge = kalman_hedge_ratio(pair_px, spy_px, delta=DELTA, obs_var=PAIR_OBS_VAR)

rolling_hedge = np.full(len(spy_px), np.nan)
for t in range(HEDGE_WINDOW, len(spy_px)):
    rolling_hedge[t] = linregress(pair_px[t - HEDGE_WINDOW : t], spy_px[t - HEDGE_WINDOW : t]).slope

# 预热期即训练期，因此其中的计算结果不会展示或使用。
after_burn_in = np.where(np.arange(len(spy_px)) >= HEDGE_BURN_IN, 1.0, np.nan)

print(f"Burn-in regression slope, fitted on {HEDGE_BURN_IN} sessions: {static.slope:.3f}")
print(f"Observation variance set from its residual: {PAIR_OBS_VAR:,.1f} squared dollars")
print(f"Sessions the pair section reports: {len(spy_px) - HEDGE_BURN_IN:,} of {len(spy_px):,}")

# %% [markdown]
# 价差是对冲后剩余的部分：一个资产的价格减去另一资产价格乘以估计对冲比率。图中带宽使用**扩展窗口**
# 标准差计算，因此任一交易时段的带宽只依据当时及此前的数据；被标记为极端的价差，确实是相对于当时
# 可用历史而言的极端值。

# %%
spread = (spy_px - hedge["beta"] * pair_px - hedge["alpha"]) * after_burn_in
expanding_std = pd.Series(spread).expanding(min_periods=HEDGE_WINDOW).std().to_numpy()

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(
    pair_sessions, hedge["beta"] * after_burn_in, linewidth=1, color=COLORS["blue"], label="Filter"
)
ax.plot(
    pair_sessions,
    rolling_hedge * after_burn_in,
    linewidth=1,
    linestyle="--",
    color=COLORS["amber"],
    alpha=0.8,
    label=f"{HEDGE_WINDOW}-session regression",
)
ax.set_ylabel("Hedge ratio")
ax.set_title(f"SPY against {PAIR_SYMBOL}, two ways of letting the ratio move")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(pair_sessions, spread, linewidth=0.8, color=COLORS["blue"])
ax.plot(pair_sessions, 2 * expanding_std, linewidth=0.6, linestyle=":", color=COLORS["negative"])
ax.plot(pair_sessions, -2 * expanding_std, linewidth=0.6, linestyle=":", color=COLORS["negative"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("US dollars")
ax.set_title("Spread, against two expanding standard deviations")

ax = axes[2]
ax.plot(
    pair_sessions,
    np.sqrt(hedge["uncertainty"]) * after_burn_in,
    linewidth=0.8,
    color=COLORS["slate"],
)
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
ax.set_title("How uncertain the hedge ratio is")

fig.suptitle("A hedge ratio the filter revises as the pair moves")
show_with_alt(
    fig,
    "Three stacked panels covering the sessions after the burn-in. The top compares the "
    "filter's hedge ratio with a sixty-session rolling regression estimate: both drift "
    "over the sample and the regression estimate swings far more widely. The middle draws "
    "the residual spread against dotted bands at plus and minus two expanding standard "
    "deviations, which settle within a few months. The bottom draws the standard deviation "
    "of the hedge-ratio estimate, which narrows sharply at first, widens again through "
    "2022, and is at its narrowest at the end of the sample.",
)

# %% [markdown]
# 两种估计值以不同方式变化。大观测值进入或离开滚动窗口时，回归结果会跳变，因此其变化可能与资产对本身
# 无关；滤波器没有滚动窗口，只有当创新项表明旧对冲比率无法解释新价格时才会变化。但滤波器并不能让参数
# 设置变得毫无代价：`DELTA` 承担了滚动窗口长度的作用，估计值的响应速度也由该参数决定。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 含义 | 用途 |
# |---|---|---|
# | `level` | 价格水平的滤波估计 | 平滑程度随数据变化的价格估计 |
# | `slope` | 变化速率的滤波估计 | 不依赖窗口长度的趋势估计 |
# | `innovation` | 预测未能解释的收盘价部分 | 判断某个交易时段有多意外 |
# | `uncertainty` | 水平估计的方差 | 判断对其他三项应有多大信任 |
# | `beta` | 两项资产之间的滤波对冲比率 | 确定多空配置及其价差 |
#
# 所有结果都经过**滤波**而非平滑处理：每个交易时段的特征只使用截至该时段的观测。平滑器会利用之后的
# 观测修订过去的状态，虽然能得到更好的历史估计，但完全不能用作特征。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **参数构成模型，而参数比率决定滤波行为。** 状态允许变化多少、相对观测噪声有多大，共同决定滤波器
#    的全部行为；固定权重方法对应的设定则是窗口长度。
# 2. **通过最大似然拟合参数，才能使其成为估计值；** 使用滚动窗口沿时间向前拟合，则能避免参数读取自身
#    未来信息。在本样本中，拟合结果完全推翻了手动设置时的假设。
# 3. **无窗口的斜率估计仍有期限**，其期限由拟合参数决定。若不先统一期限，将其与固定窗口斜率比较，
#    实际上是在比较两种不同期限。
# 4. **只使用滤波结果，不使用平滑结果。** 此处所有数值只使用截至自身交易时段的观测。平滑结果虽然
#    是更好的历史估计，但不能用作特征。
# 5. **时变对冲比率会随资产对变化，** 而滚动回归在旧观测离开窗口时也会变化。
#
# **已知局限。** 局部线性趋势模型假定每个重拟合窗口内的噪声服从方差恒定的正态分布，但创新项面板
# 显示其方差并不恒定。自然的改进方法是使用时变观测噪声的滤波器，这也是本章后续波动率模型所估计的
# 内容。此处的信息系数只针对一个标的和一个期限计算，且没有置信区间。固定参数下，不确定性特征会
# 收敛到常数，因此只在不同重拟合之间包含信息。
#
# **下一步**：阅读 `05_spectral_features`，按频率描述序列；阅读 `06_path_signatures`，提取路径而非
# 水平的特征。
