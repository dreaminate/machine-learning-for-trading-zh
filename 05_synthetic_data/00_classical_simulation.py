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
# <a id="chapter-5-classical-simulation-methods"></a>
#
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
# <a id="why-simulate"></a>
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
# <a id="learning-objectives"></a>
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
# **书籍对应章节**：第 5 章第 5.3 节（经典模拟基线）
#
# **先修知识**：基础概率论、随机过程和 NumPy 数组操作；还需要第 2 章的 ETF 数据
# （`load_etfs()`）。
#
# <a id="notebook-structure"></a>
#
# ## Notebook 结构
#
# 1. **第 1 部分**：连续时间价格模型（GBM、Jump-Diffusion、OU、Heston）；
# 2. **第 2 部分**：离散时间波动率模型（含校准的 GARCH）；
# 3. **第 3 部分**：Bootstrap 方法（IID、区块、平稳）；
# 4. **第 4 部分**：模型比较。
#
# <a id="statistical-note"></a>
#
# ## 统计口径
#
# 为与连续时间 SDE 保持一致，全文使用**对数收益率**：
# - 对数收益率：$r_t = \ln(S_t / S_{t-1})$；
# - 峰度采用 **Fisher 超额峰度**，高斯分布对应 0。
#
# <a id="references"></a>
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
from scipy.stats import kurtosis, norm, skew
from statsmodels.tsa.stattools import acf

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
N_PATHS = 200
N_BOOTSTRAP_REPLICATES = 200

# %% [markdown]
# 下方所有生成器都由 `SEED` 派生，因此覆盖该参数会影响 Notebook 中的每次模拟，
# 而不只是恰好读取全局变量的模拟。`STREAMS` 为每种用途指定独立流，
# `stream()` 则返回相应的生成器。

# %%
set_global_seeds(SEED)

STREAMS = (
    "gbm",
    "jump_diffusion",
    "mean_reversion",
    "heston",
    "garch",
    "model_paths",
    "iid_bootstrap",
    "block_bootstrap",
    "stationary_bootstrap",
    "bootstrap_replicates",
)
_SEED_SEQUENCES = dict(zip(STREAMS, np.random.SeedSequence(SEED).spawn(len(STREAMS)), strict=True))


def stream(name: str) -> np.random.Generator:
    """返回为 *name* 保留的独立随机数生成器。"""
    return np.random.default_rng(_SEED_SEQUENCES[name])


# %% [markdown]
# ---
# <a id="part-1-continuous-time-price-models"></a>
#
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
# <a id="geometric-brownian-motion"></a>
#
# ## 几何布朗运动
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
# <a id="key-properties"></a>
#
# ### 主要性质
#
# - **对数收益率服从高斯分布**：$\ln(S_{t+1}/S_t) \sim N((\mu - \sigma^2/2)\Delta t, \sigma^2 \Delta t)$；
# - **价格服从对数正态分布**：价格始终为正，不会跌到零以下；
# - **无记忆性**：未来收益与过去收益独立，不存在自相关；
# - **波动率恒定**：每日波动率相同（不现实）。
#
# <a id="discretization-euler-maruyama"></a>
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
    生成一条几何布朗运动价格路径。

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
    rng : np.random.Generator, 可选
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
# <a id="gbm-simulation"></a>
#
# ### GBM 模拟
#
# 生成两年日度数据（504 个交易日），并检查收益率分布。超额峰度应接近零：GBM 的对数收益率按构造服从高斯分布；
# 任何偏离都来自单条路径的抽样噪声。

# %%
GBM_MU, GBM_SIGMA = 0.08, 0.20
N_STEPS = 504

gbm_prices = simulate_gbm(n_steps=N_STEPS, mu=GBM_MU, sigma=GBM_SIGMA, rng=stream("gbm"))
gbm_returns = np.diff(np.log(gbm_prices))

print(f"GBM simulation: {len(gbm_prices)} prices")
print(f"Annualized return: {gbm_returns.mean() * 252:.2%}")
print(f"Annualized volatility: {gbm_returns.std() * np.sqrt(252):.2%}")
print(f"Skewness: {skew(gbm_returns):.4f} (Gaussian: 0)")
print(f"Excess kurtosis: {kurtosis(gbm_returns, fisher=True, bias=False):.4f} (Gaussian: 0)")

# %% [markdown]
# <a id="library-usage-gbm"></a>
#
# ### 使用库实现 GBM
#
# `SyntheticProvider` 是 `ml4t-data` 包中通过 OHLCV 接口生成同类过程的工具。它使用自己的生成器，因此库生成的路径不会与
# 从头实现的路径逐步相同；二者应一致的是所抽取的分布。GBM 是唯一一个库实现公开完整参数集（`annual_return`、
# `annual_volatility`）的模型，因此这是两种方式模拟相同过程、可以比较实际矩的唯一情形。

# %%
provider = SyntheticProvider(
    model="gbm", annual_return=GBM_MU, annual_volatility=GBM_SIGMA, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_gbm_returns = np.diff(np.log(df["close"].to_numpy()))

print(f"SyntheticProvider GBM: {len(df)} bars")
print(f"  realized annual volatility: {provider_gbm_returns.std() * np.sqrt(252):.3f}")
print(f"  from-scratch, same parameters: {gbm_returns.std() * np.sqrt(252):.3f}")
print(f"  requested: {GBM_SIGMA:.3f}")

# %% [markdown]
# <a id="gbm-limitations"></a>
#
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
# <a id="jump-diffusion-merton"></a>
#
# ## 跳跃扩散（Merton）
#
# Jump-Diffusion 通过复合 Poisson 过程为 GBM 加入偶发的极端跳跃：
#
# $$dS = \mu S \, dt + \sigma S \, dW + S(e^Y - 1) \, dN$$
#
# 其中：
# - $dN$：强度为 $\lambda$ 的 Poisson 过程，表示每年的跳跃次数；
# - $Y \sim N(\mu_J, \sigma_J^2)$：对数跳跃幅度。
#
# <a id="drift-compensator"></a>
#
# ### 漂移补偿项
#
# 为使 $\mu$ 表示包含跳跃在内的*总预期收益率*，需要减去跳跃的期望贡献：
#
# $$k = \mathbb{E}[e^Y - 1] = \exp(\mu_J + \tfrac{1}{2}\sigma_J^2) - 1$$
#
# <a id="discretization"></a>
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
    使用带补偿漂移的 Merton 跳扩散模型生成价格路径。

    参数
    ----------
    n_steps : int
        仿真步数。
    mu : float
        包含跳跃贡献的总年化漂移率。
    sigma : float
        扩散部分的年化波动率。
    lambda_ : float
        跳跃强度，即每年的期望跳跃次数。
    mu_jump : float
        对数跳跃幅度的均值。
    sigma_jump : float
        对数跳跃幅度的标准差。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
        rng : np.random.Generator, 可选
        显式随机数生成器。

    返回
    -------
    np.ndarray
        长度为 `n_steps + 1` 的价格路径。
    """
    if rng is None:
        rng = np.random.default_rng()

    # 跳跃补偿项：确保 mu 表示包含跳跃在内的总期望收益率
    k = np.exp(mu_jump + 0.5 * sigma_jump**2) - 1

    # 加入补偿漂移后的扩散项
    Z = rng.standard_normal(n_steps)
    drift_compensated = mu - lambda_ * k - 0.5 * sigma**2
    diffusion = drift_compensated * dt + sigma * np.sqrt(dt) * Z

    # 复合 Poisson 跳跃项
    N_jumps = rng.poisson(lambda_ * dt, n_steps)
    jump_component = np.zeros(n_steps)

    # 只在发生跳跃的时间步抽样，并汇总同一步内的多个对数跳幅
    steps_with_jumps = np.where(N_jumps > 0)[0]
    for t in steps_with_jumps:
        jump_sizes = rng.normal(mu_jump, sigma_jump, N_jumps[t])
        jump_component[t] = np.sum(jump_sizes)

    # 合并扩散项与跳跃项，累计得到价格路径
    log_returns = diffusion + jump_component
    log_prices = np.cumsum(log_returns)
    prices = S0 * np.exp(log_prices)

    return np.insert(prices, 0, S0)


# %% [markdown]
# <a id="jump-diffusion-simulation"></a>
#
# ### Jump-Diffusion 模拟
#
# 以负的平均对数跳幅模拟跳跃，因此跳跃分布整体偏向下行，但并非单向：对数跳幅服从高斯分布，仍有少数跳跃向上。单元会直接
# 打印这一比例，而不让读者自行推断。补偿项由同一组参数计算，而非手动重写；这样修改参数时，打印的诊断不会描述另一个模型。

# %%
JD_MU, JD_SIGMA = 0.08, 0.15
JD_LAMBDA, JD_MU_JUMP, JD_SIGMA_JUMP = 5.0, -0.03, 0.04

jd_prices = simulate_jump_diffusion(
    n_steps=N_STEPS,
    mu=JD_MU,
    sigma=JD_SIGMA,
    lambda_=JD_LAMBDA,
    mu_jump=JD_MU_JUMP,
    sigma_jump=JD_SIGMA_JUMP,
    rng=stream("jump_diffusion"),
)
jd_returns = np.diff(np.log(jd_prices))

k = np.exp(JD_MU_JUMP + 0.5 * JD_SIGMA_JUMP**2) - 1
print(f"Jump-Diffusion simulation: {len(jd_prices)} prices")
upward_jump_share = norm.sf(0, loc=JD_MU_JUMP, scale=JD_SIGMA_JUMP)
print(f"Mean jump size: {k:.2%} (median {np.exp(JD_MU_JUMP) - 1:.2%})")
print(f"Upward jumps: {upward_jump_share:.1%}; intensity {JD_LAMBDA:.0f} per year")
print(f"Jump compensator k: {k:.4f} (subtracted from drift)")
print(f"Annualized return: {jd_returns.mean() * 252:.2%}")
print(f"Annualized volatility: {jd_returns.std() * np.sqrt(252):.2%}")
print(f"Skewness: {skew(jd_returns):.4f}")
print(f"Excess kurtosis: {kurtosis(jd_returns, fisher=True, bias=False):.4f} (> 0 from jumps)")

# %% [markdown]
# <a id="library-usage-jump-diffusion"></a>
#
# ### 使用库实现 Jump-Diffusion
#
# 库中的 `gbm_jump` **不是**上面的模型。它只公开 `annual_return` 和 `annual_volatility`；跳跃过程固定为每年 5 次，且跳幅
# 均值为**零**。对称跳跃会产生厚尾但不产生偏度，而上面的下行倾斜跳跃两者都会产生。打印的偏度体现了这一差异；若研究重点
# 是这种非对称性，就需要自行实现跳跃过程。

# %%
provider = SyntheticProvider(
    model="gbm_jump", annual_return=JD_MU, annual_volatility=JD_SIGMA, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_jd_returns = np.diff(np.log(df["close"].to_numpy()))

print(f"SyntheticProvider gbm_jump: {len(df)} bars")
print(f"  skewness, provider (zero-mean jumps):  {skew(provider_jd_returns):+.3f}")
print(f"  skewness, from scratch (negative mean): {skew(jd_returns):+.3f}")

# %% [markdown]
# <a id="mean-reversion-ornstein-uhlenbeck"></a>
#
# ## 均值回归（Ornstein-Uhlenbeck）
#
# 价格向长期均衡水平 $\theta$ 回归：
#
# $$d(\log S) = \kappa(\theta - \log S) \, dt + \sigma \, dW$$
#
# 其中：
# - $\kappa$：均值回归速度；
# - $\theta$：长期均值，即对数价格水平；
# - 半衰期：$t_{1/2} = \ln(2) / \kappa$。
#
# <a id="key-properties-1"></a>
#
# ### 主要性质
#
# - **平稳性**：价格围绕均衡水平波动；
# - **无趋势**：无法刻画持续的牛市或熊市；
# - **负自相关**：当期价格变化会在下一期部分反转。
#
# <a id="discretization-options"></a>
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
    使用 Euler-Maruyama 方法离散生成对数价格 OU 路径。

    参数
    ----------
    n_steps : int
        仿真步数。
    kappa : float
        年化均值回归速度。
    theta : float
        长期对数价格均值。
    sigma : float
        年化扩散波动率。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
    rng : np.random.Generator, 可选
        显式随机数生成器。

    返回
    -------
    np.ndarray
        将对数价格指数变换后得到的正价格路径。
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
# <a id="exact-transition-density"></a>
#
# ### 精确转移密度
#
# OU 过程具有闭式转移密度，可彻底消除离散化误差。下面实现两种方法进行精度比较。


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
    使用精确转移密度生成对数价格 OU 路径。

    该更新式不含 Euler 时间离散误差。
    """
    if rng is None:
        rng = np.random.default_rng()

    log_prices = np.zeros(n_steps + 1)
    log_prices[0] = np.log(S0)

    # 预先计算每个时间步都相同的系数
    exp_neg_kappa_dt = np.exp(-kappa * dt)
    std_dev = sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))

    Z = rng.standard_normal(n_steps)

    for t in range(n_steps):
        log_prices[t + 1] = theta + (log_prices[t] - theta) * exp_neg_kappa_dt + std_dev * Z[t]

    return np.exp(log_prices)


# %% [markdown]
# <a id="mean-reversion-simulation"></a>
#
# ### Mean-Reversion 模拟
#
# 半衰期由回归速度推导，而非手动输入，因此会随该参数变化而更新。Euler 和精确转移方法随后使用**同一**随机冲击流：两者
# 每一步都按相同顺序各消耗一个标准正态随机数，所以路径差异只来自离散化误差，二者间距正好衡量该误差。

# %%
MR_KAPPA, MR_SIGMA = 2.0, 0.15
MR_EQUILIBRIUM = 100.0

mr_prices = simulate_mean_reversion_exact(
    n_steps=N_STEPS,
    kappa=MR_KAPPA,
    theta=np.log(MR_EQUILIBRIUM),
    sigma=MR_SIGMA,
    rng=stream("mean_reversion"),
)
mr_returns = np.diff(np.log(mr_prices))

half_life_days = np.log(2) / MR_KAPPA * 252
print(f"Mean-Reversion (exact) simulation: {len(mr_prices)} prices")
print(f"Half-life: {half_life_days:.0f} trading days")
print(f"Final price: {mr_prices[-1]:.2f} (equilibrium: {MR_EQUILIBRIUM:.0f})")
print(f"Return autocorr(1): {np.corrcoef(mr_returns[:-1], mr_returns[1:])[0, 1]:.4f}")

mr_euler = simulate_mean_reversion_euler(
    n_steps=N_STEPS,
    kappa=MR_KAPPA,
    theta=np.log(MR_EQUILIBRIUM),
    sigma=MR_SIGMA,
    rng=stream("mean_reversion"),
)
max_diff = np.max(np.abs(mr_prices - mr_euler))
print(f"Euler vs exact, same shocks, max price difference: {max_diff:.4f}")

# %% [markdown]
# <a id="library-usage-mean-reversion"></a>
#
# ### 使用库实现均值回归
#
# provider 的 `mean_revert` 模型将对数价格拉回 `log(base_price)`，因此均衡水平可以设定；下方调用将其设为与手工实现中
# 相同的 `MR_EQUILIBRIUM`。回归速度则无法设置：它在包内部固定，恰好等于上方的 `MR_KAPPA`，所以两条路径在这里一致纯属
# 巧合，而非构造使然。价差或利率模型通常需要拟合回归速度，因此手工实现仍然有用。

# %%
provider = SyntheticProvider(
    model="mean_revert", annual_volatility=MR_SIGMA, base_price=MR_EQUILIBRIUM, seed=SEED
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_mr_close = df["close"].to_numpy()

print(f"SyntheticProvider mean_revert: {len(df)} bars")
print(f"  mean price: {provider_mr_close.mean():.2f} (equilibrium {MR_EQUILIBRIUM:.0f})")
print(f"  from-scratch mean price: {mr_prices.mean():.2f}")

# %% [markdown]
# <a id="heston-stochastic-volatility"></a>
#
# ## Heston（随机波动率）
#
# Heston 模型中的波动率本身也是随机变量，并服从独立的均值回归过程：
#
# $$dS = \mu S \, dt + \sqrt{v} S \, dW_S$$
# $$dv = \kappa(\theta - v) \, dt + \xi \sqrt{v} \, dW_v$$
# $$\text{Corr}(dW_S, dW_v) = \rho$$
#
# 其中：
# - $v$：瞬时方差；
# - $\kappa$：方差的均值回归速度；
# - $\theta$：长期方差；
# - $\xi$：波动率的波动率（vol of vol）；
# - $\rho$：价格冲击与方差冲击的相关系数，用于刻画杠杆效应。
#
# <a id="key-properties-2"></a>
#
# ### 主要性质
#
# - **随机波动率**：波动率随机变化；
# - **杠杆效应**：$\rho < 0$ 表示价格下跌会提高波动率；
# - **厚尾**：来自波动率的随机变化；
# - **波动率聚集**：来自方差的均值回归；
# - **Feller 条件**：$2\kappa\theta > \xi^2$ 可防止方差触及零。
#
# <a id="discretization-full-truncation-euler"></a>
#
# ### 离散化：Full Truncation Euler
#
# 为处理可能出现的负方差，采用 **full truncation**：在漂移项和扩散项中都使用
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
    使用全截断 Euler 方法生成 Heston 价格与方差路径。

    先将当前方差限制为 `max(v, 0)`，再计算漂移项与扩散项。

    参数
    ----------
    n_steps : int
        仿真步数。
    mu : float
        年化价格漂移率。
    v0 : float
        初始方差。
    kappa : float
        方差均值回归速度。
    theta : float
        长期方差。
    xi : float
        方差的波动率。
    rho : float
        价格与方差冲击相关系数。
    S0 : float
        初始价格。
    dt : float
        每步对应的年数。
        rng : np.random.Generator, 可选
        显式随机数生成器。

    返回
    -------
    tuple[np.ndarray, np.ndarray]
        价格路径与方差路径。

    说明
    ----
    边界附近的离散化偏差需要通过时间步敏感度或 Andersen QE 等方法另行评估。
    """
    if rng is None:
        rng = np.random.default_rng()

    prices = np.zeros(n_steps + 1)
    variance = np.zeros(n_steps + 1)
    prices[0] = S0
    variance[0] = v0

    sqrt_dt = np.sqrt(dt)

    for t in range(n_steps):
    # 计算本步系数前，先截断当前方差
        v_t = max(variance[t], 0)
        sqrt_v_t = np.sqrt(v_t)

    # 构造相关的高斯增量
        Z1 = rng.standard_normal()
        Z2 = rng.standard_normal()
        W_v = Z1
        W_S = rho * Z1 + np.sqrt(1 - rho**2) * Z2

        # 更新方差
        variance[t + 1] = v_t + kappa * (theta - v_t) * dt + xi * sqrt_v_t * sqrt_dt * W_v
        # 下一步继续使用非负方差
        variance[t + 1] = max(variance[t + 1], 0)

        # 使用 log-Euler 形式更新价格
        prices[t + 1] = prices[t] * np.exp(
            (mu - 0.5 * v_t) * dt + sqrt_v_t * sqrt_dt * W_S
        )

    return prices, variance


# %% [markdown]
# <a id="heston-simulation"></a>
#
# ### Heston 模拟
#
# 方差从长期水平开始，因此长期波动率是 `HESTON_THETA` 的平方根。
#
# Feller 条件 $2\kappa\theta > \xi^2$ 决定方差是否可能到达零。若条件不满足，方差有正概率降到零，但不会停留在零：此时
# 漂移项 $\kappa(\theta - v)$ 为正，会推动方差回升。这是同一模型的另一种状态，并非模型无效；不少拟合得到的 Heston 参数
# 都处于该状态。本例参数满足 Feller 条件，因此连续时间过程始终严格为正。断言直接读取驱动模拟的同一组参数，所以若参数修改后
# 落入另一种状态，这里会明确失败，而不是悄悄改变图表含义。
#
# 满足该条件只说明连续过程的性质，并不意味着离散化过程也满足它。无论参数如何，Euler 步进都可能得到负方差，因此
# `simulate_heston` 无论如何都会在零处截断。

# %%
HESTON_MU = 0.05
HESTON_KAPPA, HESTON_THETA, HESTON_XI, HESTON_RHO = 5.0, 0.04, 0.3, -0.7

feller_lhs = 2 * HESTON_KAPPA * HESTON_THETA
feller_rhs = HESTON_XI**2
assert feller_lhs > feller_rhs, (
    f"Feller condition violated: 2*kappa*theta={feller_lhs:.3f} <= xi^2={feller_rhs:.3f}"
)

heston_prices, heston_var = simulate_heston(
    n_steps=N_STEPS,
    mu=HESTON_MU,
    v0=HESTON_THETA,
    kappa=HESTON_KAPPA,
    theta=HESTON_THETA,
    xi=HESTON_XI,
    rho=HESTON_RHO,
    rng=stream("heston"),
)
heston_returns = np.diff(np.log(heston_prices))

print(f"Heston simulation: {len(heston_prices)} prices")
print(f"Long-run volatility: {np.sqrt(HESTON_THETA):.1%}")
print(f"Feller: 2*kappa*theta = {feller_lhs:.2f} > xi^2 = {feller_rhs:.2f}")
print(f"Realized vol range: {np.sqrt(heston_var).min():.1%} to {np.sqrt(heston_var).max():.1%}")
assert heston_var.min() >= 0, "full truncation should keep variance non-negative"
print(f"Excess kurtosis: {kurtosis(heston_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# <a id="library-usage-heston"></a>
#
# ### 使用库实现 Heston
#
# 库实现公开了完整的 Heston 参数集，只有初始方差例外；它始终从长期水平 `heston_theta` 开始，与上文设定相同。传入全部四个
# 参数后，库实现运行的是同一过程，因此两条路径的实际波动率应只存在抽样噪声造成的差异。若将 `heston_kappa` 留为默认值，
# 就会悄悄模拟一个回归速度更慢的方差过程。

# %%
provider = SyntheticProvider(
    model="heston",
    annual_return=HESTON_MU,
    heston_kappa=HESTON_KAPPA,
    heston_theta=HESTON_THETA,
    heston_xi=HESTON_XI,
    heston_rho=HESTON_RHO,
    seed=SEED,
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_heston_returns = np.diff(np.log(df["close"].to_numpy()))

print(f"SyntheticProvider heston: {len(df)} bars")
print(f"  realized annual volatility: {provider_heston_returns.std() * np.sqrt(252):.3f}")
print(f"  from-scratch, same parameters: {heston_returns.std() * np.sqrt(252):.3f}")
print(f"  long-run level sqrt(theta): {np.sqrt(HESTON_THETA):.3f}")

# %% [markdown]
# ---
# <a id="part-2-discrete-time-volatility-model-garch"></a>
#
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
# <a id="key-properties-3"></a>
#
# ### 主要性质
#
# - **波动率聚集**：$\beta > 0$ 表示波动率具有持续性；
# - **厚尾**：来自时变波动率；
# - **均值回归波动率**：无条件方差为
#   $\omega / (1 - \alpha - \beta)$；
# - **杠杆效应**：需要 GJR-GARCH、EGARCH 等非对称扩展。
#
# <a id="garch-vs-heston"></a>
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
# <a id="calibration-fitting-garch-to-data"></a>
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
# <a id="fit-garch11-to-spy"></a>
#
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
# <a id="simulate-from-calibrated-parameters"></a>
#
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
    sigma0 : float, 可选
        初始波动率；为 `None` 时使用无条件波动率。
    rng : np.random.Generator, 可选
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
# <a id="garch-simulation-from-calibrated-parameters"></a>
#
# ### 使用校准参数进行 GARCH 模拟
#
# 使用拟合得到的 SPY 参数生成合成路径，并比较模拟矩与校准值。

# %%
garch_log_returns_pct, garch_vol = simulate_garch(
    n_steps=N_STEPS,
    mu=mu_fit,
    omega=omega_fit,
    alpha=alpha_fit,
    beta=beta_fit,
    rng=stream("garch"),
)

garch_log_returns = garch_log_returns_pct / 100
garch_prices = 100 * np.exp(np.cumsum(np.insert(garch_log_returns, 0, 0)))

print(f"GARCH simulation (calibrated to SPY): {len(garch_prices)} prices")
print(f"Simulated annual return: {garch_log_returns.mean() * 252:.2%}")
print(f"Simulated annual vol: {garch_log_returns.std() * np.sqrt(252):.1%}")
print(f"Excess kurtosis: {kurtosis(garch_log_returns, fisher=True, bias=False):.4f}")

# %% [markdown]
# <a id="library-usage-garch"></a>
#
# ### 使用库实现 GARCH
#
# 库实现接收 `garch_alpha` 和 `garch_beta`，但**不接收** omega：它会根据 `annual_volatility` 和所请求的频率推导
# omega。传入 `garch_omega` 参数也会被接受后忽略，并触发警告。因此传入拟合得到的 omega 不起作用，生成序列的持续性与 SPY 拟合
# 一致，但水平值不一致。
#
# 若要保留校准结果，应将拟合出的无条件方差换算成年化波动率，并传入该值。由于 `arch` 使用百分数收益率拟合，换算前必须先
# 除以 100，再进行年化。

# %%
uncond_var_pct = omega_fit / (1 - alpha_fit - beta_fit)
fitted_annual_vol = np.sqrt(uncond_var_pct) / 100 * np.sqrt(252)

provider = SyntheticProvider(
    model="garch",
    annual_volatility=fitted_annual_vol,
    garch_alpha=alpha_fit,
    garch_beta=beta_fit,
    seed=SEED,
)
df = provider.fetch_ohlcv("SYNTH", "2022-01-01", "2023-12-31", "daily")
provider_garch_returns = np.diff(np.log(df["close"].to_numpy()))

print(f"SyntheticProvider garch: {len(df)} bars")
print(f"  fitted unconditional annual volatility: {fitted_annual_vol:.3f}")
print(f"  realized, provider:    {provider_garch_returns.std() * np.sqrt(252):.3f}")
print(f"  realized, from scratch: {garch_log_returns.std() * np.sqrt(252):.3f}")

# %% [markdown]
# ---
# <a id="visualize-all-parametric-models"></a>
#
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
    title_text="One simulated path per model, and the five overlaid",
    height=600,
    width=950,
)
show_plotly_with_alt(
    fig,
    "Six panels: one simulated price path for each of GBM, jump-diffusion, "
    "mean-reversion, Heston and GARCH, and a sixth panel overlaying all five "
    "rebased to 100 at the start.",
)

# %% [markdown]
# <a id="normalized-price-paths-grayscale-compatible"></a>
#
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

# 图表在同一个单元中构建并设置样式，避免 inline 后端刷新出
# 尚未构建完成的图表。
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

show_with_alt(
    fig,
    "Five simulated price paths rebased to 100, drawn in distinct line styles "
    "so they stay separable in grayscale, with a reference line at the starting "
    "level of 100.",
)

# %% [markdown]
# 这里展示五条单次模拟路径，每个模型一条；只看五条路径无法区分模型自身的性质和生成它们的随机抽样结果。这也包括最容易被
# 误认为结构性特征的两点。跳扩散图中看不到不连续性：序列按日采样，图上每个时间步本来就有间隔，而 GBM 的高斯对数增量
# 本身也会偶尔产生大幅波动。均值回归图中也看不到明显区间，因为这里的 log-OU 过程具有无界的高斯创新，只会缓慢漂回均衡。
# 真正区分这些模型的是：跳扩散在连续时间中不连续，均值回归具有恢复性漂移，而这张图都无法显示。哪条路径看起来最平稳、哪
# 条出现最深回撤，都是抽样结果的属性。下一节会在大量抽样中衡量模型性质。

# %% [markdown]
# <a id="model-statistics-comparison"></a>
#
# ## 模型统计量比较
#
# 每个模型都模拟 `N_PATHS` 次，这样比较反映的是**模型**而非单条路径。长度为 `N_STEPS` 的高斯序列，其样本超额峰度的标准误为
# $\sqrt{24/T}$。在当前路径长度下，这个标准误相较于若干模型间的差距很大，因此根据每个模型的一条路径得出的排序大多只是
# 噪声。下方单元会同时打印该标准误与 GBM 的实测波动范围。
#
# 各模型的**波动率也不相同**：`GBM_SIGMA` 和 $\sqrt{\texttt{HESTON\_THETA}}$ 设定一档，`MR_SIGMA` 与 `JD_SIGMA` 设定
# 另一档，GARCH 则沿用 SPY 拟合出的参数。因此波动率列报告的是输入而非发现；出于同样原因，各行回撤深度也不能直接比较。
# 超额峰度和偏度才描述了模型本身，因为没有任何参数直接设定它们。


# %%
def compute_model_stats(prices: np.ndarray, name: str) -> dict:
    """使用对数收益率计算单条价格路径的描述性统计。"""
    log_returns = np.diff(np.log(prices))
    return {
        "model": name,
        "annual_return": log_returns.mean() * 252,
        "annual_volatility": log_returns.std() * np.sqrt(252),
        "skewness": skew(log_returns),
        "excess_kurtosis": kurtosis(log_returns, fisher=True, bias=False),
        "max_drawdown": np.min(prices / np.maximum.accumulate(prices) - 1),
    }


# %% [markdown]
# <a id="simulating-a-population-of-paths"></a>
#
# ### 模拟一组路径
#
# `simulate_path_population` 会对每个生成器运行 `N_PATHS` 次；随机数来自 `model_paths` 种子派生的独立子流，因此路径彼此独立，
# 也独立于上方绘制的示例路径。


# %%
def simulate_path_population(n_paths: int) -> dict[str, list[np.ndarray]]:
    """为每个参数模型模拟 *n_paths* 条相互独立的价格路径。"""
    seeds = _SEED_SEQUENCES["model_paths"].spawn(5)
    draw = {
        name: [np.random.default_rng(c) for c in seq.spawn(n_paths)]
        for name, seq in zip(all_models, seeds, strict=True)
    }

    populations: dict[str, list[np.ndarray]] = {}
    populations["GBM"] = [
        simulate_gbm(n_steps=N_STEPS, mu=GBM_MU, sigma=GBM_SIGMA, rng=r) for r in draw["GBM"]
    ]
    populations["Jump-Diffusion"] = [
        simulate_jump_diffusion(
            n_steps=N_STEPS,
            mu=JD_MU,
            sigma=JD_SIGMA,
            lambda_=JD_LAMBDA,
            mu_jump=JD_MU_JUMP,
            sigma_jump=JD_SIGMA_JUMP,
            rng=r,
        )
        for r in draw["Jump-Diffusion"]
    ]
    populations["Mean-Reversion"] = [
        simulate_mean_reversion_exact(
            n_steps=N_STEPS,
            kappa=MR_KAPPA,
            theta=np.log(MR_EQUILIBRIUM),
            sigma=MR_SIGMA,
            rng=r,
        )
        for r in draw["Mean-Reversion"]
    ]
    populations["Heston"] = [
        simulate_heston(
            n_steps=N_STEPS,
            mu=HESTON_MU,
            v0=HESTON_THETA,
            kappa=HESTON_KAPPA,
            theta=HESTON_THETA,
            xi=HESTON_XI,
            rho=HESTON_RHO,
            rng=r,
        )[0]
        for r in draw["Heston"]
    ]
    populations["GARCH"] = [
        100
        * np.exp(
            np.cumsum(
                np.insert(
                    simulate_garch(
                        n_steps=N_STEPS,
                        mu=mu_fit,
                        omega=omega_fit,
                        alpha=alpha_fit,
                        beta=beta_fit,
                        rng=r,
                    )[0]
                    / 100,
                    0,
                    0,
                )
            )
        )
        for r in draw["GARCH"]
    ]
    return populations


path_populations = simulate_path_population(N_PATHS)
assert all(len(v) == N_PATHS for v in path_populations.values())

stats_df = pl.DataFrame(
    [compute_model_stats(path, name) for name, paths in path_populations.items() for path in paths]
)


def summarize(column: str) -> pl.DataFrame:
    """按模型汇总 *column* 的中位数及第 5 至第 95 百分位范围。"""
    return stats_df.group_by("model", maintain_order=True).agg(
        pl.col(column).median().alias("median"),
        pl.col(column).quantile(0.05).alias("p05"),
        pl.col(column).quantile(0.95).alias("p95"),
    )


print(f"Gaussian excess-kurtosis standard error at T={N_STEPS}: {np.sqrt(24 / N_STEPS):.3f}")
print("Volatility each model was parameterized at (annualized):")
print(
    f"  GBM {GBM_SIGMA:.2f}, Heston {np.sqrt(HESTON_THETA):.2f}, "
    f"mean-reversion {MR_SIGMA:.2f}, jump-diffusion diffusion part {JD_SIGMA:.2f}"
)

print(f"\nExcess kurtosis across {N_PATHS} paths per model:")
print(summarize("excess_kurtosis"))
print(f"\nSkewness across {N_PATHS} paths per model:")
print(summarize("skewness"))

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
    title="Daily log-return densities from the five simulated paths",
    xaxis_title="Daily Log-Return",
    yaxis_title="Density",
    barmode="overlay",
)
show_plotly_with_alt(
    fig,
    "Overlaid density histograms of daily log-returns from the five simulated "
    "paths; the bodies largely coincide while the jump-diffusion series extends "
    "furthest into the negative tail.",
)

# %% [markdown]
# <a id="which-models-separate"></a>
#
# ### 哪些模型能够区分开
#
# 不要只根据中位数排序，而应将各模型的超额峰度与 GBM 比较。这里以 GBM 为零假设：它的对数收益率按构造服从高斯分布，因此
# 其 `N_PATHS` 条路径的统计量分布范围，代表当前路径长度下的抽样噪声。只有其他模型的分布范围与之明显分开，才能认为模型
# 之间存在差异。

# %%
kurt_by_model = {
    name: stats_df.filter(pl.col("model") == name)["excess_kurtosis"].to_numpy()
    for name in path_populations
}
gbm_p95 = np.percentile(kurt_by_model["GBM"], 95)

print(f"GBM excess kurtosis, 5th-95th percentile over {N_PATHS} paths: ")
print(f"  [{np.percentile(kurt_by_model['GBM'], 5):.3f}, {gbm_p95:.3f}]")
print("\nShare of paths above the GBM 95th percentile:")
for name, values in kurt_by_model.items():
    share = float((values > gbm_p95).mean())
    print(f"  {name:15s} median {np.median(values):7.3f}   above GBM p95: {share:6.1%}")


def dominance(a: str, b: str) -> float:
    """在 (a, b) 路径配对中，*a* 的超额峰度较高的比例。"""
    return float((kurt_by_model[a][:, None] > kurt_by_model[b][None, :]).mean())


print("\nPairwise dominance, P(row path exceeds column path):")
fat_tailed = ["Jump-Diffusion", "GARCH", "Heston"]
for a in fat_tailed:
    row = "  ".join(f"{dominance(a, b):.2f}" if a != b else "  - " for b in fat_tailed)
    print(f"  {a:15s} {row}")

# %% [markdown]
# <a id="volatility-clustering-in-the-same-populations"></a>
#
# ### 同一批路径中的波动率聚集
#
# 厚尾和波动率聚集是不同的性质，目前只测量了前者。沿用 Bootstrap 部分的方式概括波动率聚集——将前 `n_lags` 阶平方收益率
# 自相关系数求和——并与 GBM 对比。GBM 的收益率按构造相互独立，因此其分布范围就是零假设。

# %%
CLUSTER_LAGS = 20


def clustering_statistic(prices: np.ndarray) -> float:
    """前若干阶平方对数收益率自相关系数之和。"""
    return float(acf(np.diff(np.log(prices)) ** 2, nlags=CLUSTER_LAGS, fft=True)[1:].sum())


clustering = {
    name: np.array([clustering_statistic(path) for path in paths])
    for name, paths in path_populations.items()
}
clustering_gbm_p95 = np.percentile(clustering["GBM"], 95)

# SPY 和模拟路径必须使用相同的窗口长度。该统计量是 20 个自相关估计值之和，
# 每个估计值的偏差和噪声都与 1/T 成正比，因此用 5030 个 SPY 收益计算的
# 结果不能与用 N_STEPS 长度的模拟路径计算的结果相比。
spy_windows = np.array(
    [
        clustering_statistic(spy_close[i : i + N_STEPS + 1])
        for i in range(0, len(spy_close) - N_STEPS, N_STEPS)
    ]
)
spy_clustering_median = float(np.median(spy_windows))

print(f"Summed ACF of squared returns over lags 1-{CLUSTER_LAGS}, {N_PATHS} paths per model")
print(f"SPY, whole history ({len(spy_close) - 1} returns): {clustering_statistic(spy_close):.2f}")
print(
    f"SPY, {len(spy_windows)} non-overlapping {N_STEPS}-day windows: "
    f"median {spy_clustering_median:.2f}, "
    f"range {spy_windows.min():.2f} to {spy_windows.max():.2f}\n"
)
for name, values in clustering.items():
    above_null = float((values > clustering_gbm_p95).mean())
    above_spy = float((values > spy_clustering_median).mean())
    print(
        f"  {name:15s} median {np.median(values):6.3f}   "
        f"above GBM p95: {above_null:6.1%}   above SPY median: {above_spy:6.1%}"
    )

# %% [markdown]
# **比较结果说明了什么。**三种模型都产生了超额峰度，且两两比较的排序始终一致：Jump-Diffusion 高于 GARCH，GARCH 高于
# Heston。Jump-Diffusion 的差异最明显，几乎每条路径的峰度都超过 GBM 的第 95 百分位，这正是显式加入跳跃项要实现的效果。
# GARCH 在近四分之三的路径配对中峰度高于 Heston；因此即使两者分布范围重叠，这一排序仍然成立，单看各一条路径则看不出来。
#
# 均值回归模型在峰度上无法与 GBM 区分：它超过 GBM 第 95 百分位的频率，与随机抽样本身产生的频率大致相同。其价格范围明显更
# 窄，是因为输入波动率较低且存在均值回归；二者都不是尾部特征。
#
# 波动率聚集方面的排序不同，且差异更清楚。GBM、均值回归和 Jump-Diffusion 都处在 GBM 的零假设水平：跳跃独立发生，因此
# 加入跳跃会增厚尾部，却不会让某个高波动日预测下一天。Heston 和 GARCH 在绝大多数路径上都明显超过零假设，这正是均值回归
# 方差过程和方差递归的作用；GARCH 则在每条路径上都超过，而且其中位数约为 Heston 的三倍。
#
# 与 SPY 比较时，双方必须使用相同的窗口长度。统计量是前 20 阶自相关估计值之和，而每阶估计的偏差和方差都取决于样本长度。因此，
# 用 SPY 全部历史计算的数值，与模拟路径 `N_STEPS` 步算出的数值并非同一量的两种测量。等长窗口能让它们可比，但不会让任一
# 估计变得更准确。
#
# 按这种方式测量，GARCH 的分布中心略**高于** SPY 中位数，而非低于它；Heston 则低于 SPY。将其解读为稳定排序前，应先查看
# SPY 的 9 个窗口：它们覆盖了模型大部分取值范围，而且包含的波动率状态不同，也存在抽样噪声。因此，窗口间差异或与全历史值
# 之间的差距都不能归因于本 Notebook 已确认的单一原因。
#
# 因此，这两项性质对模型的排序不同。Jump-Diffusion 的尾部最厚，但完全没有波动率聚集；GARCH 的波动率聚集最强，尾部
# 第二厚；Heston 两种特征都有，但都弱于 GARCH。
#
# 在风险分析中，GBM 和均值回归模型的尾部权重不高于高斯分布，因此基于它们计算的 VaR 和 ES 按构造会低估尾部损失。其余三种
# 模型之间的差异大到足以影响选择——跳跃模型的超额峰度中位数比另外两种高一个数量级——因此模型选择绝非舍入误差般的细节。

# %% [markdown]
# ---
# <a id="part-3-bootstrap-methods"></a>
#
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
# <a id="key-trade-off"></a>
#
# ### 主要权衡
#
# - **参数方法**：可以生成超出历史范围的情景；
# - **Bootstrap**：完整保留经验分布，但极端值受限于历史观测。
#
# <a id="consistency-note"></a>
#
# ### 口径说明
#
# 为与上面的参数模型一致，这里对**对数收益率**做 bootstrap。

# %% [markdown]
# <a id="load-real-data-for-bootstrap"></a>
#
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
# <a id="iid-bootstrap"></a>
#
# ## IID 自助法
#
# 最简单的重采样方法：对单期收益率进行**有放回抽样**。
#
# <a id="algorithm"></a>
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
# <a id="properties"></a>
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
    rng : np.random.Generator, 可选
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


# %% [markdown]
# 抽取一组与原始序列等长的 IID Bootstrap 样本，并比较两者的矩。

# %%
iid_sample = iid_bootstrap(spy_log_returns, len(spy_log_returns), rng=stream("iid_bootstrap"))

print("IID Bootstrap vs Original (log-returns):")
print(f"  Mean: {iid_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {iid_sample.std():.4f} vs {spy_log_returns.std():.4f}")
print(f"  Skew: {skew(iid_sample):.4f} vs {skew(spy_log_returns):.4f}")

# %% [markdown]
# <a id="library-usage-iid-bootstrap"></a>
#
# ### 使用库实现 IID Bootstrap

# %%
bs = IIDBootstrap(spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch IIDBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="block-bootstrap"></a>
#
# ## 区块自助法
#
# 对固定长度的**连续区块**重采样，以保留局部依赖关系。
#
# <a id="algorithm-moving-block-bootstrap"></a>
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
# <a id="block-length-selection"></a>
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
    rng : np.random.Generator, 可选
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


# %% [markdown]
# 使用长度为 22 天的区块，约等于一个交易月。

# %%
block_size = 22
block_sample = block_bootstrap(
    spy_log_returns, block_size, len(spy_log_returns), rng=stream("block_bootstrap")
)

print(f"Block Bootstrap (block_size={block_size}) vs Original:")
print(f"  Mean: {block_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {block_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# <a id="library-usage-block-bootstrap"></a>
#
# ### 使用库实现 Block Bootstrap

# %%
bs = MovingBlockBootstrap(block_size, spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch MovingBlockBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="stationary-bootstrap"></a>
#
# ## 平稳自助法
#
# 使用服从几何分布的**随机区块长度**，减少人为区块边界。
#
# <a id="algorithm-politis--romano-1994"></a>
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
# <a id="why-stationary"></a>
#
# ### 为什么称为平稳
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
    rng : np.random.Generator, 可选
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


# %% [markdown]
# 两种区块方法使用相同的期望区块长度，因此差别只在于区块长度固定还是随机。

# %%
stat_sample = stationary_bootstrap(
    spy_log_returns, block_size, len(spy_log_returns), rng=stream("stationary_bootstrap")
)

print(f"Stationary Bootstrap (expected block={block_size}) vs Original:")
print(f"  Mean: {stat_sample.mean():.6f} vs {spy_log_returns.mean():.6f}")
print(f"  Std: {stat_sample.std():.4f} vs {spy_log_returns.std():.4f}")

# %% [markdown]
# <a id="library-usage-stationary-bootstrap"></a>
#
# ### 使用库实现 Stationary Bootstrap

# %%
bs = StationaryBootstrap(block_size, spy_log_returns, seed=SEED)
means = [data[0].mean() for data, _ in bs.bootstrap(100)]
print(f"arch StationaryBootstrap (100 samples): mean of means = {np.mean(means):.6f}")

# %% [markdown]
# <a id="bootstrap-method-comparison"></a>
#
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
# <a id="autocorrelation-preservation"></a>
#
# ## 自相关保留情况
#
# 各类 bootstrap 的主要区别在于如何处理**时间依赖**。这里使用**平方收益率**的自相关衡量，
# 它是波动率聚集的典型特征。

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
    title="Squared-return autocorrelation, SPY and three bootstrap resamples",
    xaxis_title="Lag (days)",
    yaxis_title="Autocorrelation",
)
show_plotly_with_alt(
    fig,
    "Autocorrelation of squared returns against lag for the original SPY series "
    "and three bootstrap resamples; all four start at one by definition at lag "
    "zero, after which the IID resample drops to zero while the block and "
    "stationary resamples stay close to the original.",
)

# %% [markdown]
# <a id="how-much-dependence-each-method-retains"></a>
#
# ### 各方法保留了多少依赖关系
#
# 上方的 ACF 曲线各来自一次重采样；仅凭一次重采样，无法比较区块长度固定与随机的两种方法。对每次重采样，计算前 `n_lags` 阶
# 平方收益率自相关系数之和，并除以原始序列对应的总和；每种方法重复 `N_BOOTSTRAP_REPLICATES` 次。结果为 1 表示重采样
# 保留的波动率聚集程度与 SPY 相同，0 则表示完全没有保留。

# %%
original_dependence = acf(spy_log_returns**2, nlags=n_lags, fft=True)[1:].sum()

resamplers = {
    "IID": lambda rng: iid_bootstrap(spy_log_returns, len(spy_log_returns), rng=rng),
    "Block": lambda rng: block_bootstrap(
        spy_log_returns, block_size, len(spy_log_returns), rng=rng
    ),
    "Stationary": lambda rng: stationary_bootstrap(
        spy_log_returns, block_size, len(spy_log_returns), rng=rng
    ),
}

method_seeds = dict(
    zip(resamplers, _SEED_SEQUENCES["bootstrap_replicates"].spawn(len(resamplers)), strict=True)
)

retention = {}
for method, resample in resamplers.items():
    generators = [
        np.random.default_rng(child) for child in method_seeds[method].spawn(N_BOOTSTRAP_REPLICATES)
    ]
    retention[method] = np.array(
        [
            acf(resample(rng) ** 2, nlags=n_lags, fft=True)[1:].sum() / original_dependence
            for rng in generators
        ]
    )

print(f"Dependence retained, {N_BOOTSTRAP_REPLICATES} replicates per method")
print(f"(sum of ACF of squared returns over lags 1-{n_lags}, as a share of SPY's)")
for method, values in retention.items():
    print(
        f"  {method:11s} median {np.median(values):6.3f}  "
        f"[{np.percentile(values, 5):6.3f}, {np.percentile(values, 95):6.3f}]"
    )

stationary_beats_block = float(
    (retention["Stationary"][:, None] > retention["Block"][None, :]).mean()
)
print(
    f"\nP(a stationary replicate retains more than a block replicate) = "
    f"{stationary_beats_block:.2f}"
)

# %% [markdown]
# <a id="bootstrap-key-takeaways"></a>
#
# ### Bootstrap 要点总结
#
# 1. **IID bootstrap** 会重现边际分布——直方图相同，厚尾也保留——但几乎完全无法保留波动率聚集，这是逐个观测值重采样必然
#    导致的结果。
# 2. **Block Bootstrap 和 Stationary Bootstrap** 在区块长度为 22 天时，都保留了约三分之二的 SPY 平方收益率依赖性。但两者
#    都无法全部保留：跨越区块边界的依赖无论区块多长都会被破坏；增大区块以保留更多依赖，又会减少可供重采样的不同区块数。
# 3. **随机区块长度有一定帮助，但幅度有限。**在多数成对抽样中，Stationary Bootstrap 保留的依赖性多于 Moving Block Bootstrap；
#    但两者分布高度重叠，因此这种优势只会在多次重复中显现，单次重采样无法证明。
#
# 对存在波动率聚集的金融收益率，任一种区块方法都可以作为合理默认选择；区块长度比选择哪种方法更重要。

# %% [markdown]
# ---
# <a id="part-4-model-comparison-summary"></a>
#
# # 第 4 部分：模型比较总结
#
# <a id="what-each-method-captures"></a>
#
# ## 各方法能够刻画什么
#
# 厚尾与波动率聚集是两种不同性质，上文分别进行了测量：参数模型在 `N_PATHS` 条路径上计算超额峰度，重采样方法则在
# `N_BOOTSTRAP_REPLICATES` 次重复中测量保留下来的平方收益率自相关。“超出历史范围”一栏表示该方法能否生成大于所有输入
# 观测值的新取值。
#
# | 方法 | 超额峰度是否高于高斯分布 | 波动率聚集 | 能否超出历史范围 |
# |--------|-------------------------------|-----------------------|----------------|
# | GBM | 否，按模型构造如此 | 无；本行是两列检验所依据的零假设 | 是 |
# | Jump-Diffusion | 是，本次测量中最厚尾 | 无；跳跃独立发生 | 是 |
# | Mean-Reversion | 否 | 无；依赖表现为收益率负自相关，而非平方收益率自相关 | 是 |
# | Heston | 是，弱于 GARCH | 是，大多数路径上都有，由方差均值回归产生 | 是 |
# | GARCH | 是，强于 Heston | 是，每条路径都有，且测得最强 | 是 |
# | IID Bootstrap | 承接样本分布 | 不保留 | 否 |
# | Block Bootstrap | 承接样本分布 | 约保留三分之二 | 否 |
# | Stationary Bootstrap | 承接样本分布 | 约保留三分之二，略高于固定区块 | 否 |
#
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **参数模型**可以生成超出历史样本范围的取值，因此适用于压力情景分析；但它们表现出的每种性质都是预先选择或拟合出来的。
# 2. **Bootstrap 方法**无需分布假设即可重现经验边际分布，包括厚尾；但无法生成超过历史观测最大值的收益。
# 3. **Heston 和 GARCH 能同时刻画两种典型特征，跳扩散模型只能刻画其中一种。**以 GBM 为零假设进行比较，跳扩散模型尾部
#    最厚，且完全没有波动率聚集；Heston 与 GARCH 在两种性质上都超过零假设，且 GARCH 的幅度更强。与等长窗口的 SPY 比较
#    聚集性时，GARCH 并不低于实证水平，其中位数反而高于 SPY。匹配一个统计量不等于匹配整条序列，这也是本章后续验证流程
#    要解决的问题。
# 4. **漂移补偿**（jump-diffusion）和**全截断**（Heston）都是会改变模拟结果的实现细节，而非风格选择；没有补偿项时，指定
#    漂移率就不等于实际漂移率；不做截断则方差递归可能变成负值。
# 5. **通过最大似然拟合 GARCH**，是用估计值替换两个预先指定的数值；这与生成更真实路径是不同的主张。持续性由数据决定，
#    方差水平仍需显式传入，正如上方的库实现对比所示。
#
# **下一步**：查看 [`01_timegan`](01_timegan.ipynb)，了解第一个学习型生成模型，以及它如何通过对抗训练捕捉经典模型无法刻画的
# 时间动态。
#
# **书籍对应内容**：第 5 章第 5.4 节介绍生成模型分类，并说明学习型模型为何是对经典模拟的补充，而非替代。
