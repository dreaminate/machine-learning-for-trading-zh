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
# # 用 Kalman Filter 提取金融特征
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 将 Kalman Filter 用作生产级特征提取器，涵盖水平估计、趋势识别、
# 新息（意外）信号和动态对冲比率估计。
#
# **学习目标**：
# - 从零实现局部线性趋势 Kalman Filter
# - 提取四类生产特征：水平、斜率、新息和不确定性
# - 为配对交易估计时变对冲比率
# - 将 Kalman 特征与 EMA、滚动 OLS 基准进行比较
# - 理解基于 MLE 的噪声协方差估计
#
# **教材对应章节**：第 9 章第 9.2 节（信号变换：状态、频率、尺度与路径特征）
#
# **前置知识**：基础线性代数，包括矩阵乘法与求逆。

# %%
"""Kalman Filter：为交易系统提取状态空间特征。"""

import warnings
from typing import Any

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import linregress

from data import load_etfs

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2018-01-01"
END_DATE = "2023-12-31"

# %% [markdown]
# ## 加载数据

# %%
etfs = load_etfs()

spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")
spy_filtered = spy.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)

prices = spy_filtered["close"].to_numpy()
timestamps = spy_filtered["timestamp"].to_list()

print(f"SPY: {len(prices):,} observations ({timestamps[0]} to {timestamps[-1]})")

# %% [markdown]
# ## 局部线性趋势模型
#
# 状态空间表示如下：
#
# **状态**：$\mathbf{x}_t = [\text{level}_t, \text{slope}_t]^\top$
#
# **转移方程**：$\mathbf{x}_t = \mathbf{F} \mathbf{x}_{t-1} + \mathbf{w}_t$，
# 其中 $\mathbf{F} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$
#
# **观测方程**：$y_t = \mathbf{H} \mathbf{x}_t + v_t$，
# 其中 $\mathbf{H} = [1, 0]$
#
# **预测—更新**循环：
# 1. **预测**：向前推演状态及其协方差
# 2. **新息**：计算预测误差 $y_t - \hat{y}_t$
# 3. **更新**：使用 Kalman 增益 $\mathbf{K}$ 修正状态


# %%
def kalman_local_linear(
    prices: np.ndarray,
    observation_noise: float = 1.0,
    level_noise: float = 0.01,
    slope_noise: float = 0.001,
) -> dict[str, Any]:
    """运行局部线性趋势 Kalman Filter，并输出完整特征。

    状态：[水平, 斜率]
    观测：价格 = 水平 + 噪声

    返回包含水平、斜率、新息、不确定性和对数似然的字典。
    """
    n = len(prices)

    # 状态转移：level_t = level_{t-1} + slope_{t-1}，slope_t = slope_{t-1}
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])

    Q = np.array([[level_noise, 0.0], [0.0, slope_noise]])
    R = np.array([[observation_noise]])

    # 初始化
    x = np.array([prices[0], 0.0])
    P = np.eye(2) * 10.0

    levels = np.zeros(n)
    slopes = np.zeros(n)
    innovations = np.zeros(n)
    uncertainties = np.zeros(n)
    log_likelihood = 0.0

    for t in range(n):
        # 预测
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # 新息
        y = prices[t] - H @ x_pred
        S = H @ P_pred @ H.T + R

        # 当前观测对对数似然的贡献
        log_likelihood += -0.5 * (np.log(2 * np.pi * S[0, 0]) + y[0] ** 2 / S[0, 0])

        # Kalman 增益
        K = P_pred @ H.T @ np.linalg.inv(S)

        # 更新
        x = x_pred + K @ y
        P = (np.eye(2) - K @ H) @ P_pred

        levels[t] = x[0]
        slopes[t] = x[1]
        innovations[t] = y[0]
        uncertainties[t] = P[0, 0]

    return {
        "level": levels,
        "slope": slopes,
        "innovation": innovations,
        "uncertainty": uncertainties,
        "log_likelihood": log_likelihood,
    }


kf = kalman_local_linear(prices, observation_noise=1.0, level_noise=0.01, slope_noise=0.001)
print(f"Log-likelihood: {kf['log_likelihood']:.2f}")

# %% [markdown]
# ### Kalman 特征可视化

# %%
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

ax = axes[0]
ax.plot(timestamps, prices, linewidth=0.5, alpha=0.7, label="Price")
ax.plot(timestamps, kf["level"], linewidth=1, label="Kalman Level", color="blue")
ax.set_title("Price vs Kalman Level Estimate")
ax.set_ylabel("Price")
ax.legend()

ax = axes[1]
ax.plot(timestamps, kf["slope"], linewidth=0.8, color="green")
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("Kalman Slope (Trend Direction)")
ax.set_ylabel("Slope")

ax = axes[2]
ax.plot(timestamps, kf["innovation"], linewidth=0.5, alpha=0.7, color="red")
ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
ax.set_title("Innovation (Prediction Surprise)")
ax.set_ylabel("Innovation")

ax = axes[3]
ax.plot(timestamps, kf["uncertainty"], linewidth=0.8, color="purple")
ax.set_title("State Uncertainty (Level Variance)")
ax.set_ylabel("Uncertainty")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 用 MLE 估计噪声协方差
#
# 噪声参数 $(R, Q)$ 决定滤波器对新观测的响应速度。这里不凭经验指定参数，
# 而是通过最大似然估计进行优化。


# %%
def neg_log_likelihood(params: np.ndarray, prices: np.ndarray) -> float:
    """计算 Kalman Filter 参数优化所需的负对数似然。"""
    obs_noise = np.exp(params[0])  # 确保参数为正
    level_noise = np.exp(params[1])
    slope_noise = np.exp(params[2])

    result = kalman_local_linear(prices, obs_noise, level_noise, slope_noise)
    return -result["log_likelihood"]


# 优化
x0 = np.log([1.0, 0.01, 0.001])  # 对数参数初值
opt = minimize(
    neg_log_likelihood, x0, args=(prices,), method="Nelder-Mead", options={"maxiter": 500}
)

opt_params = np.exp(opt.x)
print("=== MLE Noise Parameters ===")
print(f"Observation noise (R): {opt_params[0]:.4f}")
print(f"Level noise (Q_level): {opt_params[1]:.6f}")
print(f"Slope noise (Q_slope): {opt_params[2]:.6f}")
print(f"Optimized log-lik: {-opt.fun:.2f} (vs default: {kf['log_likelihood']:.2f})")

# 使用优化后的参数重新运行
kf_opt = kalman_local_linear(prices, *opt_params)

# %% [markdown]
# MLE 结果表明，水平噪声（$Q_\text{level}$）高于观测噪声（$R$），因此滤波器会
# 紧随价格变化，而不是进行强平滑。无约束的 Nelder-Mead 优化器还会将斜率噪声
# （$Q_\text{slope}$）推至数值下限。这是一个已知的退化边界：观测中没有明确的
# 斜率信息时，$Q_\text{slope}$ 趋近于零的过程中，似然曲面近似平坦。后文的
# 滚动前推重估使用 `L-BFGS-B` 边界为斜率噪声设置下限，以免生产环境受到该数值
# 现象影响。

# %% [markdown]
# ## 与 EMA 和滚动 OLS 比较
#
# 与固定窗口方法不同，Kalman Filter 会根据信噪比调整实际增益。

# %%
window = 20

# EMA
ema = np.zeros(len(prices))
alpha = 2 / (window + 1)
ema[0] = prices[0]
for t in range(1, len(prices)):
    ema[t] = alpha * prices[t] + (1 - alpha) * ema[t - 1]

# 滚动 OLS 斜率
roll_slopes = np.full(len(prices), np.nan)
for t in range(window, len(prices)):
    x = np.arange(window)
    y = prices[t - window : t]
    slope, _, _, _, _ = linregress(x, y)
    roll_slopes[t] = slope

# 比较平滑效果
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(timestamps, prices, linewidth=0.5, alpha=0.5, label="Price")
ax.plot(timestamps, kf_opt["level"], linewidth=1, label="Kalman (MLE)", color="blue")
ax.plot(timestamps, ema, linewidth=1, label="EMA(20)", linestyle="--", color="orange")
ax.set_title("Price Smoothing: Kalman vs EMA")
ax.set_ylabel("Price")
ax.legend()

# 比较斜率
kf_slope_z = kf_opt["slope"] / np.nanstd(kf_opt["slope"])
roll_slope_z = roll_slopes / np.nanstd(roll_slopes[~np.isnan(roll_slopes)])

ax = axes[1]
ax.plot(timestamps, kf_slope_z, linewidth=0.8, label="Kalman Slope (z)", color="blue")
ax.plot(timestamps, roll_slope_z, linewidth=0.8, label="OLS Slope (z)", color="green", alpha=0.7)
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("Trend Estimates (Standardized)")
ax.set_ylabel("Z-Score")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 信息系数比较
#
# 哪一种趋势估计对未来收益率具有更高的预测价值？

# %%
fwd_ret_5d = np.full(len(prices), np.nan)
fwd_ret_5d[:-5] = (prices[5:] - prices[:-5]) / prices[:-5]

features = {
    "kf_slope": kf_opt["slope"],
    "kf_innovation": kf_opt["innovation"],
    "roll_slope_20": roll_slopes,
}

print("=== IC: Correlation with 5-Day Forward Returns ===")
for name, feat in features.items():
    valid = ~np.isnan(feat) & ~np.isnan(fwd_ret_5d) & (np.arange(len(feat)) >= 20)
    if valid.sum() > 50:
        ic = np.corrcoef(feat[valid], fwd_ret_5d[valid])[0, 1]
        print(f"  {name:<20s}: IC = {ic:+.4f}")

# %% [markdown]
# 三项特征的 IC 均为负，说明正向趋势估计对应未来 5 日的负收益，这与 SPY 的短期
# 均值回归特征一致。Kalman 斜率的 IC（-0.16）绝对值约为 20 日滚动 OLS 斜率
# （-0.02）的 5 倍，因此在 5 日预测期内，Kalman 趋势给出的反转信号强于固定窗口
# 方法。新息特征也呈现较小的负 IC，符合意外型均值回归输入的预期：正预测误差之后，
# 后续收益率倾向于为负。

# %% [markdown]
# ## 动态对冲比率估计
#
# 对于配对交易，使用状态按随机游走演化的 Kalman Filter，估计
# $y_t = \alpha_t + \beta_t x_t + \varepsilon_t$ 中的时变 $\beta$。


# %%
def kalman_hedge_ratio(x: np.ndarray, y: np.ndarray, delta: float = 1e-3) -> dict:
    """使用 Kalman Filter 估计时变对冲比率。

    模型：y_t = beta_t * x_t + alpha_t + noise
    状态：[beta, alpha] 服从随机游走。
    """
    n = len(x)
    F = np.eye(2)
    Q = delta / (1 - delta) * np.eye(2)
    R = 1.0

    state = np.array([0.0, 0.0])
    P = np.eye(2)

    betas = np.zeros(n)
    alphas = np.zeros(n)
    innovations = np.zeros(n)
    uncertainties = np.zeros(n)

    for t in range(n):
        H = np.array([[x[t], 1.0]])

        state_pred = F @ state
        P_pred = F @ P @ F.T + Q

        y_pred = H @ state_pred
        innovation = y[t] - y_pred[0]
        S = H @ P_pred @ H.T + R

        K = P_pred @ H.T / S
        state = state_pred + K.flatten() * innovation
        P = (np.eye(2) - K @ H) @ P_pred

        betas[t] = state[0]
        alphas[t] = state[1]
        innovations[t] = innovation
        uncertainties[t] = P[0, 0]

    return {
        "beta": betas,
        "alpha": alphas,
        "innovation": innovations,
        "uncertainty": uncertainties,
    }


# %% [markdown]
# ### SPY 与 QQQ 的对冲比率
#
# 对 SPY-QQQ 组合估计动态对冲比率，并与 60 日滚动 OLS 估计比较。

# %%
qqq = etfs.filter(pl.col("symbol") == "QQQ").sort("timestamp")
spy_df = spy_filtered.select(["timestamp", "close"]).rename({"close": "spy"})
qqq_df = qqq.select(["timestamp", "close"]).rename({"close": "qqq"})
paired = spy_df.join(qqq_df, on="timestamp", how="inner")

spy_px = paired["spy"].to_numpy()
qqq_px = paired["qqq"].to_numpy()
pair_dates = paired["timestamp"].to_list()

hedge = kalman_hedge_ratio(qqq_px, spy_px, delta=1e-3)

# 计算滚动 OLS 作为对照
roll_beta = np.full(len(spy_px), np.nan)
for t in range(60, len(spy_px)):
    slope, _, _, _, _ = linregress(qqq_px[t - 60 : t], spy_px[t - 60 : t])
    roll_beta[t] = slope

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

ax = axes[0]
ax.plot(pair_dates, hedge["beta"], linewidth=1, label="Kalman β", color="blue")
ax.plot(
    pair_dates,
    roll_beta,
    linewidth=1,
    label="Rolling OLS β (60d)",
    color="gray",
    linestyle="--",
    alpha=0.7,
)
ax.set_title("Dynamic Hedge Ratio: SPY vs QQQ")
ax.set_ylabel("β")
ax.legend()

ax = axes[1]
# 价差 = SPY - β * QQQ - α
spread = spy_px - hedge["beta"] * qqq_px - hedge["alpha"]
ax.plot(pair_dates, spread, linewidth=0.8, color="green")
ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
spread_std = np.std(spread[60:])
ax.axhline(2 * spread_std, color="red", linestyle=":", linewidth=0.5, label="±2σ")
ax.axhline(-2 * spread_std, color="red", linestyle=":", linewidth=0.5)
ax.set_title("Pairs Trading Spread")
ax.set_ylabel("Spread")
ax.legend()

ax = axes[2]
ax.fill_between(pair_dates, 0, np.sqrt(hedge["uncertainty"]), alpha=0.3, color="purple")
ax.plot(pair_dates, np.sqrt(hedge["uncertainty"]), linewidth=0.8, color="purple")
ax.set_title("Hedge Ratio Uncertainty (√P)")
ax.set_ylabel("Uncertainty")

plt.tight_layout()
plt.show()

# %% [markdown]
# Kalman 对冲比率会连续调整，而滚动 OLS 估计受 60 日回看窗口影响，响应相对滞后。
# 价差（SPY 减去 $\hat{\beta} \cdot$ QQQ，再减去 $\hat{\alpha}$）围绕零轴波动，
# 偶尔越过 $\pm 2\sigma$，形成潜在的均值回归交易信号。样本早期尚未收敛时，
# 不确定性最高；随着滤波器积累更多观测，不确定性逐步下降。

# %% [markdown]
# ### 滚动前推参数重估
#
# 生产环境不应长期使用固定参数，而应定期重估噪声协方差，以适应市场动态的变化。

# %%
REFIT_WINDOW = 504  # 约 2 年
REFIT_STEP = 63  # 每季度重估一次

# 使用带边界的 L-BFGS-B，防止出现退化解
LOG_PARAM_BOUNDS = [
    (-5, 5),
    (-5, 5),
    (-15, 5),
]  # 前两项设置下限以避免噪声接近零；第三项允许很小的斜率噪声

refit_results = []

for start in range(0, len(prices) - REFIT_WINDOW, REFIT_STEP):
    window_prices = prices[start : start + REFIT_WINDOW]

    x0 = np.log([1.0, 0.01, 0.001])
    opt = minimize(
        neg_log_likelihood,
        x0,
        args=(window_prices,),
        method="L-BFGS-B",
        bounds=LOG_PARAM_BOUNDS,
        options={"maxiter": 200},
    )
    params = np.exp(opt.x)

    refit_results.append(
        {
            "timestamp": timestamps[start + REFIT_WINDOW],
            "obs_noise": params[0],
            "level_noise": params[1],
            "slope_noise": params[2],
            "smoothing_ratio": params[0] / params[1],
        }
    )

refit_df = pl.DataFrame(refit_results)

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

refit_pd = refit_df.to_pandas().set_index("timestamp")

ax = axes[0]
ax.plot(refit_pd.index, refit_pd["obs_noise"], label="R (obs noise)", linewidth=1)
ax.plot(refit_pd.index, refit_pd["level_noise"], label="Q_level", linewidth=1)
ax.set_title("Walk-Forward Noise Parameters")
ax.set_ylabel("Noise Variance")
ax.legend()
ax.set_yscale("log")

ax = axes[1]
ax.plot(refit_pd.index, refit_pd["smoothing_ratio"], linewidth=1, color="purple")
ax.set_title("Smoothing Ratio (R / Q_level)")
ax.set_ylabel("R / Q_level")

plt.tight_layout()
plt.show()

# %% [markdown]
# **结论**：平滑比率 $R / Q_\text{level}$ 在不同窗口之间变化明显。该比率较高时，
# 滤波器更信任状态模型而非观测，因此平滑力度更强；比率较低时，滤波结果会更紧密地
# 跟随价格。滚动前推重估能够捕捉这种依赖市场状态的动态，而固定参数无法反映这些变化。

# %% [markdown]
# ## Kalman Filter 特征目录
#
# | 特征 | 含义 | 用途 |
# |------|------|------|
# | `kalman_level` | 平滑后的价格估计 | 价格趋势 |
# | `kalman_trend` | 斜率，即趋势方向 | 动量信号 |
# | `kalman_innovation` | 预测意外 | 均值回归 |
# | `kalman_uncertainty` | 状态方差 | 头寸规模控制 |
# | `hedge_ratio` | 时变 β | 配对交易 |

# %% [markdown]
# ## 要点
#
# 1. **四类生产特征**：水平、斜率、新息与不确定性，均为因果特征，可用于实盘交易
# 2. **噪声参数的 MLE 估计**：无需手工调参，并能适应信噪比变化
# 3. **Kalman 斜率与滚动 OLS**：Kalman 不依赖固定窗口，因此能更快适应状态变化
# 4. **动态对冲比率**：能够捕捉静态 OLS 忽略的时变关系，是配对交易的重要输入
# 5. **滚动前推重估**：使噪声参数适应市场环境变化；按季度重估是可行的频率
#
# **下一步**：`05_spectral_features` 介绍基于 FFT 和小波的特征，
# `06_path_signatures` 介绍序列层面的特征。
