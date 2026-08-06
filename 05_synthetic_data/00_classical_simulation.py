# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# # 第 5 章：经典模拟方法
#
# **Docker 镜像**：`ml4t`
#
# **目的**：实现并比较生成合成金融数据的经典 Monte Carlo 方法，为后续的学习型生成模型
# 奠定基础。
#
# 本 Notebook 讲解经典 Monte Carlo 方法生成合成金融数据的**运作机制**，
# 同时介绍数学原理、实际实现和对应的库接口。
#
# ## 为什么需要模拟
#
# 历史市场数据只呈现无限可能路径中的**一条路径**。模拟可生成替代情景，用于：
#
# 1. **风险管理**：VaR、压力测试和尾部风险评估；
# 2. **回测**：在历史样本之外检验策略；
# 3. **数据增强**：为机器学习模型提供更大的训练集；
# 4. **隐私**：在不暴露专有信号的情况下共享合成数据。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# 1. 从头**实现**各类经典随机模型；
# 2. **解释**每种模型的假设与局限；
# 3. 根据研究场景**选择**合适的模型；
# 4. **使用**库中的现成实现。
#
# **教材位置**：第 5 章 5.2 节（经典模拟基准）
#
# **先修知识**：概率论、随机过程和 NumPy 数组操作；还需要第 2 章的 ETF 数据
# （`load_etfs()`）。
#
# ## Notebook 结构
#
# 1. **第 1 部分**：连续时间价格模型（GBM、Jump-Diffusion、OU、Heston）；
# 2. **第 2 部分**：离散时间波动率模型（含校准的 GARCH）；
# 3. **第 3 部分**：Bootstrap 方法（IID、区块、平稳）；
# 4. **第 4 部分**：模型比较。
#
# ## 统计口径
#
# 为与连续时间 SDE 保持一致，全文使用**对数收益率（log return）**：
# - 对数收益率：$r_t = \ln(S_t / S_{t-1})$；
# - 峰度采用 **Fisher 超额峰度**，高斯分布对应 0。
#
# ## 参考资料
#
# - Glasserman, P. (2003). "Monte Carlo Methods in Financial Engineering"
# - Politis, D. & Romano, J. (1994). "The Stationary Bootstrap"
# - Cont, R. (2001). "Empirical Properties of Asset Returns: Stylized Facts"
# - Heston, S. (1993). "A Closed-Form Solution for Options with Stochastic Volatility"

# %%
"""经典随机模型与 bootstrap 的可复现实现。"""

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import seaborn as sns
from arch import arch_model
from arch.bootstrap import IIDBootstrap, MovingBlockBootstrap, StationaryBootstrap
from ml4t.data.providers import SyntheticProvider
from plotly.subplots import make_subplots
from scipy.stats import kurtosis, skew
from statsmodels.tsa.stattools import acf

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS

# %% tags=["parameters"]
# 默认参数；测试可由 Papermill 注入覆盖值
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ---
# # 第 1 部分：连续时间价格模型
#
# 以下模型通过随机微分方程（SDE）描述价格动态，各自刻画不同的市场现象：
#
# | 模型 | 核心特征 | 常见用途 |
# |------|----------|----------|
# | **GBM** | 对数正态价格、恒定波动率 | 期权定价、基准模型 |
# | **Jump-Diffusion** | 偶发极端跳跃 | 暴跌情景、尾部风险 |
# | **Mean-Reversion** | 价格向均衡水平回归 | 价差、商品、利率 |
# | **Heston** | 随机波动率 | 波动率曲面、杠杆效应 |
#
# 我们先使用局部 RNG 从头实现各模型，再给出对应的库调用方式。

# %% [markdown]
# ## 1.1 几何布朗运动（Geometric Brownian Motion, GBM）
#
# GBM 是量化金融的基础模型。价格 $S$ 满足以下随机微分方程：
#
# $$dS = \mu S \, dt + \sigma S \, dW$$
#
# 其中：
# - $\mu$：漂移项，即预期年化收益率；
# - $\sigma$：年化波动率；
# - $dW$：Wiener 过程（布朗运动）的增量。
#
# ### 主要性质
#
# - **对数收益率服从高斯分布**：$\ln(S_{t+1}/S_t) \sim N((\mu - \sigma^2/2)\Delta t, \sigma^2 \Delta t)$；
# - **价格服从对数正态分布**：价格始终为正，不会跌到零以下；
# - **无记忆性**：未来收益与过去收益独立，不存在自相关；
# - **波动率恒定**：每日波动率相同。
#
# ### 离散化（Euler-Maruyama）
#
# $$S_{t+\Delta t} = S_t \exp\left((\mu - \frac{\sigma^2}{2}) \Delta t + \sigma \sqrt{\Delta t} \, Z\right)$$
#
# 其中 $Z \sim N(0,1)$。


# %%
def simulate_gbm(
    n_steps: int,
    mu: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    生成一条 Geometric Brownian Motion 价格路径。

    参数
    ----------
    n_steps : int
        仿真步数。
    mu : float
        年化漂移率。
    sigma : float
        年化波动率。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数；日频通常取 `1/252`。
    rng : np.random.Generator, optional
        显式随机数生成器。

    返回
    -------
    np.ndarray
        长度为 `n_steps + 1` 的价格路径。
    """
    if rng is None:
        rng = np.random.default_rng()

    # 每一步的标准正态冲击
    Z = rng.standard_normal(n_steps)

    # GBM 的精确单步对数收益率
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    # 累计对数收益率后还原价格水平
    log_prices = np.cumsum(log_returns)
    prices = S0 * np.exp(log_prices)

    # 将初始价格放在路径首位
    return np.insert(prices, 0, S0)


# %% [markdown]
# ### GBM 模拟
#
# 生成两年的日频数据，并检查收益分布。

# %%
# 示例：两年日频数据
gbm_rng = np.random.default_rng(42)
gbm_prices = simulate_gbm(n_steps=504, mu=0.08, sigma=0.20, rng=gbm_rng)
gbm_returns = np.diff(np.log(gbm_prices))

print(f"GBM simulation: {len(gbm_prices)} prices")
print(f"Annualized return: {gbm_returns.mean() * 252:.2%}")
print(f"Annualized volatility: {gbm_returns.std() * np.sqrt(252):.2%}")
print(f"Skewness: {skew(gbm_returns):.4f} (Gaussian: 0)")
print(f"Excess kurtosis: {kurtosis(gbm_returns, fisher=True, bias=False):.4f} (Gaussian: 0)")

# %% [markdown]
# ### 使用库实现 GBM
#
# `ml4t-data` 软件包通过 `SyntheticProvider` 提供现成实现：

# %%
provider = SyntheticProvider(model="gbm", annual_return=0.08, annual_volatility=0.20, seed=42)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
print(f"SyntheticProvider GBM: {len(df)} bars, final close={float(df['close'][-1]):.2f}")

# %% [markdown]
# ### GBM 的局限
#
# GBM 假设收益率服从**独立同分布高斯分布**，这与金融收益率中观察到的典型统计事实不符：
#
# 1. **厚尾**：真实收益率存在超额峰度，极端值多于高斯分布；
# 2. **波动率聚集**：高波动日之后更容易继续出现高波动；
# 3. **杠杆效应**：负收益往往伴随未来波动率上升。
#
# 尽管存在这些局限，GBM 由于便于解析求解，仍是 Black-Scholes 等期权定价框架的基础模型。

# %% [markdown]
# ## 1.2 跳跃扩散模型（Jump-Diffusion，Merton Model）
#
# Jump-Diffusion 通过复合 Poisson 过程为 GBM 加入偶发的极端跳跃：
#
# $$dS = \mu S \, dt + \sigma S \, dW + S(e^Y - 1) \, dN$$
#
# 其中：
# - $dN$：强度为 $\lambda$ 的 Poisson 过程，$\lambda$ 表示每年的跳跃次数；
# - $Y \sim N(\mu_J, \sigma_J^2)$：对数跳跃幅度。
#
# ### 漂移补偿项
#
# 为使 $\mu$ 表示包含跳跃在内的*总预期收益率*，需要减去跳跃的期望贡献：
#
# $$k = \mathbb{E}[e^Y - 1] = \exp(\mu_J + \tfrac{1}{2}\sigma_J^2) - 1$$
#
# ### 离散化
#
# $$S_{t+\Delta t} = S_t \exp\left((\mu - \lambda k - \frac{\sigma^2}{2}) \Delta t
#   + \sigma \sqrt{\Delta t} Z + \sum_{i=1}^{N_t} Y_i\right)$$
#
# 其中 $N_t \sim \text{Poisson}(\lambda \Delta t)$。


# %%
def simulate_jump_diffusion(
    n_steps: int,
    mu: float,
    sigma: float,
    lambda_: float,
    mu_jump: float,
    sigma_jump: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    使用 compensated drift 生成 Merton Jump-Diffusion 价格路径。

    参数
    ----------
    n_steps : int
        仿真步数。
    mu : float
        包含 jump 贡献的总年化 drift。
    sigma : float
        diffusion 部分的年化波动率。
    lambda_ : float
        jump intensity，即每年的期望 jump 次数。
    mu_jump : float
        log jump size 的均值。
    sigma_jump : float
        log jump size 的标准差。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
    rng : np.random.Generator, optional
        显式随机数生成器。

    返回
    -------
    np.ndarray
        长度为 `n_steps + 1` 的价格路径。
    """
    if rng is None:
        rng = np.random.default_rng()

    # jump compensator：保持 mu 为包含 jump 的总期望收益率
    k = np.exp(mu_jump + 0.5 * sigma_jump**2) - 1

    # 带补偿 drift 的 diffusion 部分
    Z = rng.standard_normal(n_steps)
    drift_compensated = mu - lambda_ * k - 0.5 * sigma**2
    diffusion = drift_compensated * dt + sigma * np.sqrt(dt) * Z

    # compound Poisson jump 部分
    N_jumps = rng.poisson(lambda_ * dt, n_steps)
    jump_component = np.zeros(n_steps)

    # 只对发生 jump 的步抽样，并汇总同一步内的多个 log jump
    steps_with_jumps = np.where(N_jumps > 0)[0]
    for t in steps_with_jumps:
        jump_sizes = rng.normal(mu_jump, sigma_jump, N_jumps[t])
        jump_component[t] = np.sum(jump_sizes)

    # 合并 diffusion 与 jump，累计得到价格路径
    log_returns = diffusion + jump_component
    log_prices = np.cumsum(log_returns)
    prices = S0 * np.exp(log_prices)

    return np.insert(prices, 0, S0)


# %% [markdown]
# ### Jump-Diffusion 模拟
#
# 使用负 jump 模拟暴跌情景。`lambda_=5` 表示平均每年约 5 次 jump；
# `mu_jump=-0.03` 表示单次 jump 的平均幅度约为下跌 3%。

# %%
# 示例：负 jump（暴跌情景）
# lambda=5 表示平均每年约 5 次 jump；mu_jump=-0.03 表示平均下跳 3%
jd_rng = np.random.default_rng(43)
jd_prices = simulate_jump_diffusion(
    n_steps=504,
    mu=0.08,  # 总预期收益率
    sigma=0.15,  # Diffusion 波动率
    lambda_=5.0,
    mu_jump=-0.03,  # Log jump 均值，负值表示下跳
    sigma_jump=0.04,
    rng=jd_rng,
)
jd_returns = np.diff(np.log(jd_prices))

# 显示 jump compensator
k = np.exp(-0.03 + 0.5 * 0.04**2) - 1
print(f"Jump-Diffusion simulation: {len(jd_prices)} prices")
print(f"Jump compensator k: {k:.4f} (subtracted from drift)")
print(f"Annualized return: {jd_returns.mean() * 252:.2%}")
print(f"Annualized volatility: {jd_returns.std() * np.sqrt(252):.2%}")
print(f"Skewness: {skew(jd_returns):.4f}")
print(f"Excess kurtosis: {kurtosis(jd_returns, fisher=True, bias=False):.4f} (> 0 from jumps)")

# %% [markdown]
# ### 使用库实现 Jump-Diffusion

# %%
provider = SyntheticProvider(model="gbm_jump", annual_return=0.08, annual_volatility=0.15, seed=43)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
print(f"SyntheticProvider Jump-Diffusion: {len(df)} bars, final close={float(df['close'][-1]):.2f}")

# %% [markdown]
# ## 1.3 均值回归（Mean-Reversion, Ornstein-Uhlenbeck）
#
# 价格向长期均衡水平 $\theta$ 回归：
#
# $$d(\log S) = \kappa(\theta - \log S) \, dt + \sigma \, dW$$
#
# 其中：
# - $\kappa$：mean-reversion speed；
# - $\theta$：长期均值，即 log-price level；
# - Half-life：$t_{1/2} = \ln(2) / \kappa$。
#
# ### 主要性质
#
# - **Stationary**：价格围绕均衡水平波动；
# - **无趋势**：无法刻画持续的牛市或熊市；
# - **负自相关**：当期价格变化会在下一期部分反转。
#
# ### 离散化方法
#
# **Euler-Maruyama**（近似）：
# $$X_{t+\Delta t} = X_t + \kappa(\theta - X_t)\Delta t + \sigma\sqrt{\Delta t} Z$$
#
# **Exact transition**（OU 的闭式解）：
# $$X_{t+\Delta t} = \theta + (X_t - \theta)e^{-\kappa\Delta t}
#   + \sigma\sqrt{\frac{1 - e^{-2\kappa\Delta t}}{2\kappa}} Z$$
#
# 下面同时实现两种方法，以比较离散化误差。


# %%
def simulate_mean_reversion_euler(
    n_steps: int,
    kappa: float,
    theta: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    使用 Euler-Maruyama 离散生成 log-price OU 路径。

    参数
    ----------
    n_steps : int
        仿真步数。
    kappa : float
        年化 mean-reversion speed。
    theta : float
        长期 log-price 均值。
    sigma : float
        年化 diffusion volatility。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
    rng : np.random.Generator, optional
        显式随机数生成器。

    返回
    -------
    np.ndarray
        由 log-price 指数变换得到的正价格路径。
    """
    if rng is None:
        rng = np.random.default_rng()

    log_prices = np.zeros(n_steps + 1)
    log_prices[0] = np.log(S0)

    Z = rng.standard_normal(n_steps)

    for t in range(n_steps):
        log_prices[t + 1] = (
            log_prices[t]
            + kappa * (theta - log_prices[t]) * dt
            + sigma * np.sqrt(dt) * Z[t]
        )

    return np.exp(log_prices)


# %% [markdown]
# ### 精确转移密度（Exact Transition Density）
#
# OU process 具有闭式 transition density，因此可消除时间离散化误差。下面同时实现两种方法，
# 以比较精度。


# %%
def simulate_mean_reversion_exact(
    n_steps: int,
    kappa: float,
    theta: float,
    sigma: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    使用 exact transition density 生成 log-price OU 路径。

    该更新式不包含 Euler 时间离散误差。
    """
    if rng is None:
        rng = np.random.default_rng()

    log_prices = np.zeros(n_steps + 1)
    log_prices[0] = np.log(S0)

    # 预先计算每一步固定不变的系数
    exp_neg_kappa_dt = np.exp(-kappa * dt)
    std_dev = sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))

    Z = rng.standard_normal(n_steps)

    for t in range(n_steps):
        log_prices[t + 1] = (
            theta + (log_prices[t] - theta) * exp_neg_kappa_dt + std_dev * Z[t]
        )

    return np.exp(log_prices)


# %% [markdown]
# ### Mean-Reversion 模拟
#
# 比较 exact transition 与 Euler 离散化。`kappa=2` 时，half-life 为
# $\ln(2)/2 \approx 0.35$ 年，即 87 个交易日。

# %%
# 示例：使用 exact discretization 模拟围绕 100 均值回归的价格
# kappa=2 对应约 0.35 年（87 个交易日）的 half-life
mr_rng = np.random.default_rng(44)
mr_prices = simulate_mean_reversion_exact(
    n_steps=504,
    kappa=2.0,
    theta=np.log(100),  # 长期均值为 100
    sigma=0.15,
    rng=mr_rng,
)
mr_returns = np.diff(np.log(mr_prices))

half_life_days = np.log(2) / 2.0 * 252
print(f"Mean-Reversion (exact) simulation: {len(mr_prices)} prices")
print(f"Half-life: {half_life_days:.0f} trading days")
print(f"Final price: {mr_prices[-1]:.2f} (equilibrium: 100)")
print(f"Return autocorr(1): {np.corrcoef(mr_returns[:-1], mr_returns[1:])[0, 1]:.4f}")

# 比较 Euler 与 exact discretization
mr_rng_euler = np.random.default_rng(44)  # 使用相同 seed
mr_euler = simulate_mean_reversion_euler(
    n_steps=504, kappa=2.0, theta=np.log(100), sigma=0.15, rng=mr_rng_euler
)
max_diff = np.max(np.abs(mr_prices - mr_euler))
print(f"Euler vs Exact max difference: {max_diff:.6f}")

# %% [markdown]
# ### 使用库实现 Mean-Reversion

# %%
provider = SyntheticProvider(model="mean_revert", annual_volatility=0.15, seed=44)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
print(f"SyntheticProvider Mean-Revert: {len(df)} bars, final close={float(df['close'][-1]):.2f}")

# %% [markdown]
# ## 1.4 Heston 随机波动率模型
#
# Heston 模型中的波动率本身也是随机变量，并服从独立的 mean-reverting process：
#
# $$dS = \mu S \, dt + \sqrt{v} S \, dW_S$$
# $$dv = \kappa(\theta - v) \, dt + \xi \sqrt{v} \, dW_v$$
# $$\text{Corr}(dW_S, dW_v) = \rho$$
#
# 其中：
# - $v$：瞬时方差；
# - $\kappa$：方差的 mean-reversion speed；
# - $\theta$：长期方差；
# - $\xi$：volatility of volatility，即 vol of vol；
# - $\rho$：价格冲击与方差冲击的相关系数，用于刻画 leverage effect。
#
# ### 主要性质
#
# - **Stochastic volatility**：波动率随机变化；
# - **Leverage effect**：$\rho < 0$ 表示价格下跌会提高波动率；
# - **Fat tails**：来自波动率的随机变化；
# - **Volatility clustering**：来自方差的 mean reversion；
# - **Feller condition**：$2\kappa\theta > \xi^2$ 可防止方差触及零。
#
# ### 离散化：Full Truncation Euler
#
# 为处理可能出现的负方差，采用 **full truncation**：在 drift 和 diffusion 项中都使用
# $\max(v, 0)$。


# %%
def simulate_heston(
    n_steps: int,
    mu: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    S0: float = 100.0,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    使用 full-truncation Euler 生成 Heston 价格与方差路径。

    当前方差先取 `max(v, 0)`，再计算 drift 与 diffusion。

    参数
    ----------
    n_steps : int
        仿真步数。
    mu : float
        年化价格 drift。
    v0 : float
        初始方差。
    kappa : float
        方差 mean-reversion speed。
    theta : float
        长期方差。
    xi : float
        volatility of variance。
    rho : float
        价格与方差冲击相关系数。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
    rng : np.random.Generator, optional
        显式随机数生成器。

    返回
    -------
    tuple[np.ndarray, np.ndarray]
        价格路径与方差路径。

    说明
    ----
    边界附近的离散偏差需要通过时间步敏感度或 Andersen QE 等方法另行评估。
    """
    if rng is None:
        rng = np.random.default_rng()

    prices = np.zeros(n_steps + 1)
    variance = np.zeros(n_steps + 1)
    prices[0] = S0
    variance[0] = v0

    sqrt_dt = np.sqrt(dt)

    for t in range(n_steps):
        # 在计算本步系数前对当前方差截断
        v_t = max(variance[t], 0)
        sqrt_v_t = np.sqrt(v_t)

        # 构造相关的 Gaussian 增量
        Z1 = rng.standard_normal()
        Z2 = rng.standard_normal()
        W_v = Z1
        W_S = rho * Z1 + np.sqrt(1 - rho**2) * Z2

        # 方差更新
        variance[t + 1] = (
            v_t + kappa * (theta - v_t) * dt + xi * sqrt_v_t * sqrt_dt * W_v
        )
        # 下一步使用非负方差
        variance[t + 1] = max(variance[t + 1], 0)

        # 使用 log-Euler 形式更新价格
        prices[t + 1] = prices[t] * np.exp(
            (mu - 0.5 * v_t) * dt + sqrt_v_t * sqrt_dt * W_S
        )

    return prices, variance


# %% [markdown]
# ### Heston 模拟
#
# 使用一组典型参数进行模拟，并检查 Feller 条件（Feller condition）
# （$2\kappa\theta > \xi^2$）以确认方差保持为正。

# %%
# 示例：典型 Heston 参数
# Feller 条件：2*5*0.04 = 0.4 > 0.3^2 = 0.09
heston_rng = np.random.default_rng(45)
heston_prices, heston_var = simulate_heston(
    n_steps=504,
    mu=0.05,
    v0=0.04,  # 初始波动率为 20%
    kappa=5.0,  # 较快的 mean reversion
    theta=0.04,  # 长期波动率为 20%
    xi=0.3,  # Vol of vol 为 30%
    rho=-0.7,  # 较强的 leverage effect
    rng=heston_rng,
)
heston_returns = np.diff(np.log(heston_prices))

# 检查 Feller condition
feller_lhs = 2 * 5.0 * 0.04
feller_rhs = 0.3**2
print(f"Heston simulation: {len(heston_prices)} prices")
print(
    f"Feller condition: 2*kappa*theta = {feller_lhs:.2f} > xi^2 = {feller_rhs:.2f}: "
    f"{'OK' if feller_lhs > feller_rhs else 'VIOLATED'}"
)
print(f"Initial vol: {np.sqrt(heston_var[0]) * 100:.1f}%")
print(f"Final vol: {np.sqrt(heston_var[-1]) * 100:.1f}%")
print(f"Min variance (should be >= 0): {heston_var.min():.6f}")
print(f"Excess kurtosis: {kurtosis(heston_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# ### 使用库实现 Heston

# %%
provider = SyntheticProvider(model="heston", annual_volatility=0.20, heston_xi=0.3, seed=45)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
print(f"SyntheticProvider Heston: {len(df)} bars, final close={float(df['close'][-1]):.2f}")

# %% [markdown]
# ---
# # 第 2 部分：离散时间波动率模型（GARCH）
#
# 与前面的连续时间 SDE 不同，GARCH 是描述条件方差的**离散时间模型**，
# 用于刻画收益率波动如何随过去冲击演化。
#
# ## GARCH(1,1)
#
# $$r_t = \mu + \sigma_t \varepsilon_t, \quad \varepsilon_t \sim N(0,1)$$
# $$\sigma^2_t = \omega + \alpha (r_{t-1} - \mu)^2 + \beta \sigma^2_{t-1}$$
#
# 其中：
# - $\mu$：无条件平均收益率，即漂移项；
# - $\omega$：基础方差，即截距项；
# - $\alpha$：对近期冲击的反应，即新信息影响；
# - $\beta$：过去方差的持续性，即记忆；
# - 平稳性要求 $\alpha + \beta < 1$。
#
# ### 主要性质
#
# - **波动率聚集**：$\beta > 0$ 表示波动率具有持续性；
# - **厚尾**：来自时变波动率；
# - **均值回归波动率**：无条件方差为
#   $\omega / (1 - \alpha - \beta)$；
# - **杠杆效应**：需要 GJR-GARCH、EGARCH 等非对称扩展。
#
# ### GARCH 与 Heston 对比
#
# | 维度 | GARCH | Heston |
# |------|-------|--------|
# | 时间 | 离散 | 连续 |
# | 杠杆效应 | 需要扩展 | 由 $\rho$ 内置 |
# | 校准 | 基于数据的 MLE | 期权曲面 |
# | 解析性质 | 有限 | 半闭式解 |
#
# ## 校准：用数据拟合 GARCH
#
# SDE 中常直接**指定**漂移率和波动率等参数；GARCH 通常通过最大似然估计在历史数据上
# **拟合**参数。

# %%
# 加载 SPY 收益率，用于 GARCH 校准
etf_data = load_etfs()
spy_close = (
    etf_data.filter(pl.col("symbol") == "SPY")
    .sort("timestamp")
    .select("close")
    .to_series()
    .to_numpy()
)

# 按 `arch` 库惯例，以百分数计算对数收益率；该单位与后面的 `exp(cumsum)` 还原相匹配
spy_log_returns_pct = np.diff(np.log(spy_close)) * 100

print(f"SPY log-returns: {len(spy_log_returns_pct)} observations")
print(f"Mean: {spy_log_returns_pct.mean():.4f}% daily")
print(f"Std: {spy_log_returns_pct.std():.4f}%")

# %% [markdown]
# ### 在 SPY 上拟合 GARCH(1,1)

# %%
# 拟合 GARCH(1,1)
am = arch_model(spy_log_returns_pct, mean="Constant", vol="GARCH", p=1, q=1)
res = am.fit(disp="off")

# 提取校准参数
mu_fit = res.params["mu"]
omega_fit = res.params["omega"]
alpha_fit = res.params["alpha[1]"]
beta_fit = res.params["beta[1]"]

print("Calibrated GARCH(1,1) parameters:")
print(f"  mu (mean):     {mu_fit:.6f}% daily")
print(f"  omega:         {omega_fit:.6f}")
print(f"  alpha (news):  {alpha_fit:.4f}")
print(f"  beta (memory): {beta_fit:.4f}")
print(f"  persistence:   {alpha_fit + beta_fit:.4f}")
print(f"  unconditional vol: {np.sqrt(omega_fit / (1 - alpha_fit - beta_fit)):.4f}% daily")

# %% [markdown]
# ### 使用校准参数进行模拟
#
# 现在可以使用拟合参数模拟新路径。


# %%
def simulate_garch(
    n_steps: int,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    sigma0: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成带均值项的 GARCH(1,1) 收益率序列。

    参数
    ----------
    n_steps : int
        时间步数。
    mu : float
        平均收益率，与 `omega` 使用一致单位。
    omega : float
        基础方差，即截距项。
    alpha : float
        冲击系数，即新信息影响。
    beta : float
        持续性系数。
    sigma0 : float, optional
        初始波动率；为 `None` 时使用无条件波动率。
    rng : np.random.Generator, optional
        随机数生成器。

    返回
    -------
    tuple[np.ndarray, np.ndarray]
        收益率路径与波动率路径。
    """
    if rng is None:
        rng = np.random.default_rng()

    # 无条件方差
    uncond_var = omega / (1 - alpha - beta)
    if sigma0 is None:
        sigma0 = np.sqrt(uncond_var)

    returns = np.zeros(n_steps)
    sigma = np.zeros(n_steps)
    sigma[0] = sigma0

    for t in range(n_steps):
        # 生成带均值项的收益率
        eps = rng.standard_normal()
        returns[t] = mu + sigma[t] * eps

        # 更新下一期波动率
        if t < n_steps - 1:
            shock = returns[t] - mu  # 相对均值的偏离
            sigma[t + 1] = np.sqrt(omega + alpha * shock**2 + beta * sigma[t] ** 2)

    return returns, sigma


# %% [markdown]
# ### 使用校准参数进行 GARCH 模拟
#
# 使用拟合得到的 SPY 参数生成合成路径，并比较模拟矩与校准值。

# %%
# 使用校准参数模拟
garch_rng = np.random.default_rng(46)
garch_log_returns_pct, garch_vol = simulate_garch(
    n_steps=504,
    mu=mu_fit,
    omega=omega_fit,
    alpha=alpha_fit,
    beta=beta_fit,
    rng=garch_rng,
)

# 从百分数对数收益率还原价格
garch_log_returns = garch_log_returns_pct / 100  # 转为小数形式的对数收益率
garch_prices = 100 * np.exp(np.cumsum(np.insert(garch_log_returns, 0, 0)))

print(f"GARCH simulation (calibrated to SPY): {len(garch_prices)} prices")
print(f"Simulated annual return: {garch_log_returns.mean() * 252:.2%}")
print(f"Simulated annual vol: {garch_log_returns.std() * np.sqrt(252):.1%}")
print(f"Excess kurtosis: {kurtosis(garch_log_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# ### 使用库实现 GARCH

# %%
provider = SyntheticProvider(
    model="garch",
    garch_omega=omega_fit,
    garch_alpha=alpha_fit,
    garch_beta=beta_fit,
    seed=46,
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
print(f"SyntheticProvider GARCH: {len(df)} bars, final close={float(df['close'][-1]):.2f}")

# %% [markdown]
# ---
# ## 可视化全部参数模型

# %%
# 汇总前面生成的单条路径
all_models = {
    "GBM": gbm_prices,
    "Jump-Diffusion": jd_prices,
    "Mean-Reversion": mr_prices,
    "Heston": heston_prices,
    "GARCH": garch_prices,
}

# %%
# 创建比较图
fig = make_subplots(
    rows=2,
    cols=3,
    subplot_titles=list(all_models.keys()) + ["Combined (Normalized)"],
    vertical_spacing=0.12,
)

colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"], COLORS["positive"]]

# 单模型子图不显示图例，由 subplot title 标识
for idx, (name, prices) in enumerate(all_models.items()):
    row, col = (idx // 3) + 1, (idx % 3) + 1
    fig.add_trace(
        go.Scatter(
            y=prices, mode="lines", name=name, line=dict(color=colors[idx]), showlegend=False
        ),
        row=row,
        col=col,
    )

# 归一化合并图保留图例，便于比较
for idx, (name, prices) in enumerate(all_models.items()):
    normalized = 100 * prices / prices[0]
    fig.add_trace(
        go.Scatter(y=normalized, mode="lines", name=name, line=dict(color=colors[idx])),
        row=2,
        col=3,
    )

fig.update_layout(
    title_text="Stochastic Models: Price Paths",
    height=600,
    width=950,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# ### 归一化价格路径（兼容灰度打印）
#
# 下面使用 Matplotlib 绘制与上方 Plotly 网格对应的图形，并采用在灰度打印中仍可区分的线型。

# %%
# 使用不同灰度与线型，确保灰度打印时仍可区分
LINE_STYLES = [
    {"linestyle": "-", "linewidth": 1.8, "color": "black"},  # GBM：黑色实线
    {"linestyle": "--", "linewidth": 1.8, "color": "#404040"},  # Jump-Diffusion：深灰虚线
    {
        "linestyle": "-.",
        "linewidth": 1.8,
        "color": "#606060",
    },  # Mean-Reversion：中灰点划线
    {"linestyle": ":", "linewidth": 2.2, "color": "#202020"},  # Heston：较粗的近黑色点线
    {
        "linestyle": (0, (5, 2, 1, 2)),
        "linewidth": 1.8,
        "color": "#808080",
    },  # GARCH：灰色长点划线
]

# 创建宽幅图形，宽高比至少为 2:1。绘图与样式设置放在同一 cell，避免 inline backend
# 在标题、坐标标签和图例设置前提前输出图形
# (feedback_split_cell_figure_bug).
fig, ax = plt.subplots(figsize=(12, 4.5))

# 将每个模型的起点归一化为 100
for idx, (name, prices) in enumerate(all_models.items()):
    normalized = 100 * prices / prices[0]
    ax.plot(normalized, label=name, **LINE_STYLES[idx])

# 样式设置
ax.set_xlabel("Trading Days")
ax.set_ylabel("Normalized Price (Start = 100)")
ax.set_title("Classical Simulation Models: Normalized Price Paths")

# 图例放在绘图区边缘，避免遮挡
ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),
    frameon=True,
    fancybox=False,
    edgecolor="lightgray",
    fontsize=9,
)

# 添加 100 水平参考线
ax.axhline(y=100, color="gray", linewidth=0.5, linestyle="-", alpha=0.4)

# 使用 seaborn 风格去除边框
sns.despine(ax=ax)

# 紧凑布局
fig.tight_layout()
fig.show()

# %% [markdown]
# **结果解读**：GBM 的路径最平滑，这是恒定波动率连续 diffusion 的直接结果。
# Jump-Diffusion 会产生突发的不连续跳跃，可模拟 flash crash 或业绩意外。Heston 的随机波动率
# 会形成 volatility clustering，即平静期之间夹杂剧烈波动。GARCH 在离散时间中刻画类似的
# 聚集现象，而 mean-reversion 会把价格拉回均衡水平。右下角的归一化比较显示，各模型在
# 高波动 regime 中分歧最大，而这正是风险估计最依赖模型选择的阶段。

# %% [markdown]
# ## 模型统计量比较
#
# 对全部参数模型计算统一指标，量化各模型对经验 stylized facts 的刻画能力，包括 fat tails
# （excess kurtosis）、不对称性（skewness）和 drawdown 行为。


# %%
def compute_model_stats(prices: np.ndarray, name: str) -> dict:
    """使用 log return 计算单条价格路径的描述性统计。"""
    log_returns = np.diff(np.log(prices))
    return {
        "model": name,
        "annual_return": log_returns.mean() * 252,
        "annual_volatility": log_returns.std() * np.sqrt(252),
        "skewness": skew(log_returns),
        "excess_kurtosis": kurtosis(log_returns, fisher=True, bias=False),
        "max_drawdown": np.min(prices / np.maximum.accumulate(prices) - 1),
    }


stats_rows = [compute_model_stats(prices, name) for name, prices in all_models.items()]
stats_df = pl.DataFrame(stats_rows)
stats_df

# %%
# 比较收益分布
fig = go.Figure()

for idx, (name, prices) in enumerate(all_models.items()):
    log_returns = np.diff(np.log(prices))
    fig.add_trace(
        go.Histogram(
            x=log_returns,
            name=name,
            opacity=0.6,
            nbinsx=50,
            histnorm="probability density",
            marker_color=colors[idx],
        )
    )

fig.update_layout(
    title="Return Distributions by Model (Log-Returns)",
    xaxis_title="Daily Log-Return",
    yaxis_title="Density",
    barmode="overlay",
    template="plotly_white",
)
fig.show()

# %% [markdown]
# **结果解读**：按模型构造，GBM 收益率接近高斯分布，超额峰度接近 0。Jump-Diffusion 和
# GARCH 产生最厚的尾部，更接近真实市场中观察到的尖峰厚尾。Heston 通过随机波动率产生
# 中等程度的尾部权重。均值回归模型由于价格受到均衡水平牵引，分布更为集中。在 VaR、ES
# 等风险管理场景中，普通 GBM 这类低估峰度的模型会系统性低估尾部损失。

# %% [markdown]
# ---
# # 第 3 部分：Bootstrap 方法
#
# Bootstrap 不设定参数模型，而是对历史数据重新采样，因此会原样保留包括厚尾在内的
# **经验分布**。
#
# | 方法 | 区块长度 | 是否保留自相关 | 常见用途 |
# |------|------------|----------------|----------|
# | **IID Bootstrap** | 1 | 否 | i.i.d. 假设成立时 |
# | **Block Bootstrap** | 固定 | 是，仅限区块内 | 时间序列 |
# | **Stationary Bootstrap** | 随机 | 是，过渡更平滑 | 金融收益率 |
#
# ### 主要权衡
#
# - **参数方法**：可以生成超出历史范围的情景；
# - **Bootstrap**：完整保留经验分布，但极端值受限于历史观测。
#
# ### 口径说明
#
# 为与上面的参数模型一致，这里对**对数收益率**做 bootstrap。

# %% [markdown]
# ## 加载 Bootstrap 使用的真实数据

# %%
# 计算对数收益率，与参数模型保持一致
spy_log_returns = np.diff(np.log(spy_close))

print(f"SPY log-returns: {len(spy_log_returns)} observations")
print(f"Mean: {spy_log_returns.mean():.6f}")
print(f"Std: {spy_log_returns.std():.4f}")
print(f"Skewness: {skew(spy_log_returns):.4f}")
print(
    f"Excess kurtosis: {kurtosis(spy_log_returns, fisher=True, bias=False):.4f} (Fisher, Gaussian=0)"
)

# %% [markdown]
# ## 3.1 IID Bootstrap（独立同分布自助法）
#
# 最简单的重采样方法：对单期收益率进行**有放回抽样**。
#
# ### 算法
#
# ```
# 对每个长度为 T 的 Bootstrap 样本：
#     对 t = 1, ..., T：
#         从 {1, ..., N} 均匀抽取索引 i
#         令 r*_t = r_i，即第 i 个原始收益率
#     返回 r* = (r*_1, ..., r*_T)
# ```
#
# ### 性质
#
# - **保留边际分布**：直方图与原样本相同；
# - **破坏自相关**：每次抽样相互独立；
# - **快速简单**：没有调参参数。


# %%
def iid_bootstrap(
    data: np.ndarray,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    生成 IID Bootstrap 样本。

    参数
    ----------
    data : np.ndarray
        原始数据。
    n_samples : int
        Bootstrap 样本长度。
    rng : np.random.Generator, optional
        随机数生成器。

    返回
    -------
    np.ndarray
        Bootstrap 样本。
    """
    if rng is None:
        rng = np.random.default_rng()
    indices = rng.choice(len(data), size=n_samples, replace=True)
    return data[indices]


# 生成一条 Bootstrap 样本
iid_rng = np.random.default_rng(50)
iid_sample = iid_bootstrap(spy_log_returns, len(spy_log_returns), rng=iid_rng)

print("IID Bootstrap vs Original (log-returns):")
print(f"  Mean: {iid_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {iid_sample.std():.4f} vs {spy_log_returns.std():.4f}")
print(f"  Skew: {skew(iid_sample):.4f} vs {skew(spy_log_returns):.4f}")

# %% [markdown]
# ### 使用库实现 IID Bootstrap

# %%
bs = IIDBootstrap(spy_log_returns, seed=50)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch IIDBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# ## 3.2 Block Bootstrap（分块自助法）
#
# 对固定长度的**连续区块**重采样，以保留局部依赖关系。
#
# ### 算法（Moving Block Bootstrap）
#
# ```
# 选择区块长度 b
# 对每个长度为 T 的 Bootstrap 样本：
#     当样本长度小于 T 时：
#         从 {1, ..., N-b+1} 均匀抽取起点 i
#         追加区块 (r_i, r_{i+1}, ..., r_{i+b-1})
#     截取为长度 T
# ```
#
# ### 区块长度的选择
#
# - 经验规则：$b \approx T^{1/3}$；
# - 金融数据常用约 22 日，即一个月；
# - 最优值可根据样本外统计量做交叉验证。


# %%
def block_bootstrap(
    data: np.ndarray,
    block_size: int,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    生成移动区块 Bootstrap 样本。

    参数
    ----------
    data : np.ndarray
        原始数据。
    block_size : int
        固定区块长度。
    n_samples : int
        Bootstrap 样本长度。
    rng : np.random.Generator, optional
        随机数生成器。

    返回
    -------
    np.ndarray
        Bootstrap 样本。
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(data)
    result = []

    while len(result) < n_samples:
        start = rng.integers(0, n - block_size + 1)
        block = data[start : start + block_size]
        result.extend(block)

    return np.array(result[:n_samples])


# 生成区块 Bootstrap 样本，区块长度为 22 日
block_size = 22
block_rng = np.random.default_rng(51)
block_sample = block_bootstrap(spy_log_returns, block_size, len(spy_log_returns), rng=block_rng)

print(f"Block Bootstrap (block_size={block_size}) vs Original:")
print(f"  Mean: {block_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {block_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# ### 使用库实现 Block Bootstrap

# %%
bs = MovingBlockBootstrap(block_size, spy_log_returns, seed=51)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch MovingBlockBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# ## 3.3 Stationary Bootstrap（平稳自助法）
#
# 使用服从几何分布的**随机区块长度**，减少人为区块边界。
#
# ### 算法（Politis 与 Romano，1994）
#
# ```
# 选择期望区块长度 b
# 对每个长度为 T 的 Bootstrap 样本：
#     令 t = 0
#     当 t < T 时：
#         从 {1, ..., N} 均匀抽取起点 i
#         从 Geometric(1/b) 抽取区块长度 L
#         以循环方式追加 (r_i, r_{i+1}, ..., r_{i+L-1})
#         t = t + L
#     截取为长度 T
# ```
#
# ### 为什么称为 Stationary
#
# 使用随机区块长度后，Bootstrap 分布具有**平稳性**，即样本中
# 每个位置具有相同的边际分布。


# %%
def stationary_bootstrap(
    data: np.ndarray,
    expected_block_size: float,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    生成平稳 Bootstrap 样本。

    参数
    ----------
    data : np.ndarray
        原始数据。
    expected_block_size : float
        期望区块长度，即几何分布参数。
    n_samples : int
        Bootstrap 样本长度。
    rng : np.random.Generator, optional
        随机数生成器。

    返回
    -------
    np.ndarray
        Bootstrap 样本。
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(data)
    p = 1.0 / expected_block_size  # 结束当前区块的概率
    result = []

    while len(result) < n_samples:
        pos = rng.integers(0, n)

        while len(result) < n_samples:
            result.append(data[pos])
            pos = (pos + 1) % n  # 循环回到序列开头

            if rng.random() < p:
                break

    return np.array(result[:n_samples])


# 生成平稳 Bootstrap 样本
stat_rng = np.random.default_rng(52)
stat_sample = stationary_bootstrap(spy_log_returns, block_size, len(spy_log_returns), rng=stat_rng)

print(f"Stationary Bootstrap (expected block={block_size}) vs Original:")
print(f"  Mean: {stat_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {stat_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# ### 使用库实现 Stationary Bootstrap

# %%
bs = StationaryBootstrap(block_size, spy_log_returns, seed=52)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch StationaryBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# ## Bootstrap 方法比较

# %%
# 汇总原样本和三种重采样结果
bootstrap_samples = {
    "Original": spy_log_returns,
    "IID": iid_sample,
    "Block": block_sample,
    "Stationary": stat_sample,
}

# 计算同一组样本矩
bootstrap_stats = []
for name, sample in bootstrap_samples.items():
    bootstrap_stats.append(
        {
            "method": name,
            "mean": sample.mean(),
            "std": sample.std(),
            "skew": skew(sample),
            "excess_kurtosis": kurtosis(sample, fisher=True, bias=False),
        }
    )

pl.DataFrame(bootstrap_stats)

# %% [markdown]
# ## 自相关保留情况
#
# 各类 bootstrap 的主要区别在于如何处理**时间依赖**。这里使用**平方收益率**的自相关衡量，
# 它是 volatility clustering 的典型特征。

# %%
# 计算平方收益率的 ACF
n_lags = 20
fig = go.Figure()

bootstrap_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]

for idx, (name, sample) in enumerate(bootstrap_samples.items()):
    squared = sample**2
    acf_values = acf(squared, nlags=n_lags, fft=True)
    fig.add_trace(
        go.Scatter(
            x=list(range(n_lags + 1)),
            y=acf_values,
            mode="lines+markers",
            name=name,
            line=dict(color=bootstrap_colors[idx]),
        )
    )

fig.update_layout(
    title="ACF of Squared Returns: Bootstrap Method Comparison",
    xaxis_title="Lag (days)",
    yaxis_title="Autocorrelation",
    template="plotly_white",
)
fig.show()

# %% [markdown]
# ### Bootstrap 小结
#
# 1. **IID Bootstrap**：简单快速，但会**破坏**时间依赖；
# 2. **Block Bootstrap**：保留 block **内部**自相关，但存在边界伪影；
# 3. **Stationary Bootstrap**：随机 block 可更**平滑**地保留依赖关系。
#
# 对存在 volatility clustering 的金融收益率，通常优先考虑 **Block** 或 **Stationary**
# bootstrap。平方收益率 ACF 可用于观察依赖关系的保留程度。

# %% [markdown]
# ---
# # 第 4 部分：模型比较总结
#
# ## 各方法可刻画的特征
#
# | 方法 | 厚尾 | 波动率聚集 | 超出历史范围 |
# |------|-----------|-----------------------|--------------|
# | GBM | 否 | 否 | 是 |
# | Jump-Diffusion | 是 | 否 | 是 |
# | Mean-Reversion | 否 | 负自相关 | 是 |
# | Heston | 是 | 是 | 是 |
# | GARCH | 是 | 是 | 是 |
# | IID Bootstrap | 是 | 否 | 否 |
# | Block Bootstrap | 是 | 部分 | 否 |
# | Stationary Bootstrap | 是 | 是 | 否 |
#
# ## 核心结论
#
# 1. **参数模型**（GBM、Jump-Diffusion、Heston、GARCH）可以生成超出历史经验的情景，
#    但需要选择或校准参数；
# 2. **Bootstrap 方法**（IID、区块、平稳）完整保留经验分布，但无法生成原始数据中
#    未出现过的极端值；
# 3. **没有一种经典模型能刻画全部典型统计事实**：Heston 和 GARCH 同时具备厚尾与
#    波动率聚集，但仍会遗漏高阶依赖；
# 4. Jump-Diffusion 的**漂移补偿**和 Heston 的**完全截断**是影响模拟正确性的关键
#    实现细节；
# 5. 通过 MLE 做 **GARCH 校准**，可连接假设动态与观测动态，并生成比固定参数模型更接近
#    数据的波动率路径。
#
# **下一步**：[`01_timegan`](01_timegan.ipynb) 将介绍第一个学习型生成模型，使用对抗训练
# 捕捉经典模型遗漏的时间动态。
#
# **教材**：第 5 章 5.2 节介绍生成模型分类，并说明学习型模型为何是经典模拟的补充，而非替代。
