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
# <a id="options-greeks-from-theory-to-computation"></a>
#
# # 期权 Greeks：从理论到计算
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 从基本原理推导 Black-Scholes 定价与 Greeks，使用求根法计算隐含波动率，并以 AlgoSeek
# 期权数据集中供应商提供的数值检验本地计算结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 实现 Black-Scholes call/put 定价并验证 put-call parity。
# - 使用 Brent 方法数值求解隐含波动率。
# - 实现 Delta、Gamma、Vega、Theta、Rho 五个 Greeks，并可视化它们随 moneyness
#   和到期期限的变化。
# - 量化本地与供应商 Greeks 之间的残差，并解释误差来源。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §2.2，“The asset-class market data landscape”中的衍生品部分。
#
# <a id="prerequisites"></a>
#
# ## 前置知识与数据
#
# - 微积分基础，包括偏导数，以及标准正态分布。
# - 熟悉 `07_sp500_options_eda` 中的期权术语。
# - `$ML4T_DATA_PATH/equities/market/sp500/options_eda/` 中已有 AlgoSeek S&P 500
#   期权 EDA Parquet。

# %%
"""期权 Greeks：Black-Scholes 定价、IV 计算与 Greeks 检验。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import brentq

from data import load_macro, load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 验证部分会随机抽样，而不是读取恰好排在最前面的行，因此随机种子与样本量在此一并声明。对该文件调用
# `head(n)` 会返回同一个交易日的数据；下文会说明这会带来什么影响。
#
# 这里不使用固定无风险利率。2020 年一年期国债收益率下降了一个百分点以上，因此任何单一数值对当年大多数时间
# 都不准确。验证部分会按日期读取利率，并打印其变动范围。

# %% tags=["parameters"]
N_GREEKS_VALIDATE = 2000  # 用于比较 Greeks 的期权样本数
N_IV_VALIDATE = 200  # 用于验证 IV 反推结果的期权样本数
SAMPLE_SEED = 42

# 第 2 至第 4 节 Greeks 行为图使用的标的价格示例。这些图展示的是公式而非数据，因此选择一个便于阅读的整数。
DEMO_SPOT = 100.0

# 仅保留一个固定利率，以便验证部分量化使用固定利率造成的影响。
FLAT_RATE_FOR_COMPARISON = 0.015

# %% [markdown]
# <a id="1-the-black-scholes-framework"></a>
#
# ## 1. Black-Scholes 框架
#
# Black-Scholes 模型（1973）在一组特定假设下给出欧式期权价格的闭式解。实务研究必须
# 理解这些假设，因为模型局限能够解释许多现实定价现象。
#
# <a id="model-assumptions"></a>
#
# ### 模型假设
#
# | 假设 | 现实情况 | 影响 |
# |------------|---------|-------------|
# | 收益率服从对数正态分布 | 实际分布存在厚尾 | 低估尾部风险 |
# | 波动率恒定 | 波动率随时间变化 | 需要重新估计 σ |
# | 不分红 | 股票会支付分红 | 使用分红调整模型 |
# | 没有交易成本 | 实际存在成本 | Greeks 对小头寸的实用性下降 |
# | 连续交易 | 市场会休市 | 存在周末与隔夜跳空 |
# | 欧式行权 | 许多期权为美式 | 忽略提前行权溢价 |
# | 无风险利率恒定 | 利率会变化 | 使用期限匹配的利率 |
#
# 尽管存在这些局限，Black-Scholes 仍是波动率报价和 Greeks 计算的行业标准。对多数实务
# 场景而言，其可计算性带来的价值超过理论假设上的不足。

# %% [markdown]
# <a id="the-black-scholes-formula"></a>
#
# ### Black-Scholes 公式
#
# 欧式 call 价格为：
#
# $$C = S \cdot N(d_1) - K \cdot e^{-rT} \cdot N(d_2)$$
#
# 欧式 put 价格为：
#
# $$P = K \cdot e^{-rT} \cdot N(-d_2) - S \cdot N(-d_1)$$
#
# 其中：
# - $S$：当前股票价格；
# - $K$：行权价；
# - $T$：距离到期的时间，以年计；
# - $r$：无风险利率；
# - $\sigma$：波动率，即对数收益率年化标准差；
# - $N(\cdot)$：标准正态分布累积分布函数。
#
# $d_1$ 与 $d_2$ 定义如下：
#
# $$d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}$$
#
# $$d_2 = d_1 - \sigma\sqrt{T}$$


# %%
# `d1` 与 `d2` 的小型辅助函数；两者紧密相关，各不超过五行
def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """计算 Black-Scholes 公式中的 d1。"""
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """计算 d2，即 d1 - sigma * sqrt(T)。"""
    return d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


# %% [markdown]
# <a id="call-pricing"></a>
#
# ### Call 定价


# %%
def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """计算欧式 call 的 Black-Scholes 价格。"""
    if T <= 0:
        return max(S - K, 0)  # 到期时的内在价值
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return S * stats.norm.cdf(d_1) - K * np.exp(-r * T) * stats.norm.cdf(d_2)


# %% [markdown]
# <a id="put-pricing"></a>
#
# ### Put 定价


# %%
def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """计算欧式 put 的 Black-Scholes 价格。"""
    if T <= 0:
        return max(K - S, 0)  # 到期时的内在价值
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * stats.norm.cdf(-d_2) - S * stats.norm.cdf(-d_1)


# %% [markdown]
# <a id="unified-pricing-function"></a>
#
# ### 统一定价函数


# %%
def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """计算 call 或 put 的 Black-Scholes 价格。"""
    if option_type.lower() == "call":
        return bs_call_price(S, K, T, r, sigma)
    else:
        return bs_put_price(S, K, T, r, sigma)


# %% [markdown]
# <a id="verify-put-call-parity"></a>
#
# ### 验证 Put-Call Parity
#
# 欧式期权必须满足以下基本关系：
#
# $$C - P = S - K \cdot e^{-rT}$$
#
# 该关系可用于检查实现是否存在明显错误。

# %%
# 测试参数
S, K, T, r, sigma = 100, 100, 0.25, 0.05, 0.20

call_price = bs_call_price(S, K, T, r, sigma)
put_price = bs_put_price(S, K, T, r, sigma)

# 检查 put-call parity
lhs = call_price - put_price
rhs = S - K * np.exp(-r * T)

print("=== Black-Scholes Implementation Test ===")
print(f"Parameters: S={S}, K={K}, T={T}, r={r}, σ={sigma}")
print(f"\nCall price: ${call_price:.4f}")
print(f"Put price:  ${put_price:.4f}")
print("\nPut-Call Parity Check:")
print(f"  C - P = {lhs:.6f}")
print(f"  S - Ke^(-rT) = {rhs:.6f}")
print(f"  Difference: {abs(lhs - rhs):.2e}")

# %% [markdown]
# <a id="2-implied-volatility-computation"></a>
#
# ## 2. 隐含波动率计算
#
# 隐含波动率（IV）是使 Black-Scholes 理论价格等于观测市场价格的波动率。该问题没有闭式解，
# 必须通过数值方法求解：
#
# $$\text{Find } \sigma^* \text{ such that } BS(S, K, T, r, \sigma^*) = P_{market}$$
#
# 这里使用稳健的求根算法 Brent 方法。


# %%
def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    bounds: tuple = (0.001, 5.0),
) -> float | None:
    """使用 Brent 方法计算隐含波动率。

    返回使 BS 理论价格等于 `market_price` 的波动率；无解时返回 None。
    """
    if T <= 0:
        return None

    # 目标方程：BS_price(sigma) - market_price = 0
    def objective(sigma):
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        # 检查给定区间内是否存在解
        f_low = objective(bounds[0])
        f_high = objective(bounds[1])

        if f_low * f_high > 0:
            # 函数值没有变号，区间内无解
            return None

        # 使用 Brent 方法求根
        iv = brentq(objective, bounds[0], bounds[1], xtol=1e-8)
        return iv

    except (ValueError, RuntimeError):
        return None


# %%
# 测试 IV 计算
test_vol = 0.25
test_call_price = bs_call_price(S, K, T, r, test_vol)

recovered_iv = implied_volatility(test_call_price, S, K, T, r, "call")

print("=== Implied Volatility Test ===")
print(f"Original volatility: {test_vol:.4f}")
print(f"Generated call price: ${test_call_price:.4f}")
print(f"Recovered IV: {recovered_iv:.4f}")
print(f"Error: {abs(test_vol - recovered_iv):.2e}")

# %% [markdown]
# <a id="3-the-greeks-measuring-option-sensitivities"></a>
#
# ## 3. Greeks：衡量期权敏感度
#
# Greeks 衡量期权价格对不同输入变量的变化敏感度，主要用途包括：
# - **对冲**：中和不需要的风险敞口；
# - **风险管理**：理解组合的局部敏感度；
# - **交易**：识别相对误定价的期权。
#
# <a id="summary-of-greeks"></a>
#
# ### Greeks 概览
#
# | Greek | 符号 | 衡量对象 | 定义 |
# |-------|--------|----------|---------|
# | Delta | $\Delta$ | ∂V/∂S | 期权价格对标的价格的敏感度 |
# | Gamma | $\Gamma$ | ∂²V/∂S² | Delta 对标的价格的敏感度 |
# | Vega | $\mathcal{V}$ | ∂V/∂σ | 期权价格对波动率的敏感度 |
# | Theta | $\Theta$ | ∂V/∂t | 期权价格对时间流逝的敏感度 |
# | Rho | $\rho$ | ∂V/∂r | 期权价格对利率的敏感度 |

# %% [markdown]
# ### Delta ($\Delta$)
#
# Delta 衡量期权价格相对标的价格的变化率：
#
# $$\Delta_{call} = N(d_1)$$
# $$\Delta_{put} = N(d_1) - 1 = -N(-d_1)$$
#
# **解释**：
# - 看涨期权的 delta 范围为 0 到 1。
# - 看跌期权的 delta 范围为 -1 到 0。
# - 平值期权的 delta 绝对值接近 0.5。
# - Delta 也近似表示期权最终处于价内状态的概率。


# %%
def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    """计算 Black-Scholes delta。"""
    if T <= 0:
        if option_type.lower() == "call":
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    d_1 = d1(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return stats.norm.cdf(d_1)
    else:
        return stats.norm.cdf(d_1) - 1


# %% [markdown]
# ### Gamma ($\Gamma$)
#
# Gamma 衡量 delta 的变化率，可理解为期权价格对标的价格的“加速度”：
#
# $$\Gamma = \frac{N'(d_1)}{S \sigma \sqrt{T}}$$
#
# 其中 $N'(x)$ 为标准正态分布概率密度函数。
#
# **解释**：
# - 临近到期的 ATM 期权 Gamma 最高；
# - 根据 put-call parity，call 与 put 的 Gamma 相同；
# - Gamma 越高，delta 变化越快，对冲难度越大。


# %%
def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    计算 Black-Scholes gamma；call 与 put 的 gamma 相同。
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    return stats.norm.pdf(d_1) / (S * sigma * np.sqrt(T))


# %% [markdown]
# ### Vega ($\mathcal{V}$)
#
# Vega 衡量期权价格对隐含波动率的敏感度：
#
# $$\mathcal{V} = S \sqrt{T} \cdot N'(d_1)$$
#
# **解释**：
# - 通常按波动率每变动一个百分点报价（将数值除以 100）。
# - 对于剩余期限较长的平值期权，vega 最高。
# - 看涨期权和看跌期权的 vega 相同。


# %%
def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    计算 Black-Scholes vega。
    返回波动率变动 1，即 100% 时的 vega；除以 100 可得到波动率变动 1% 时的 vega。
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    return S * np.sqrt(T) * stats.norm.pdf(d_1)


# %% [markdown]
# ### Theta ($\Theta$)
#
# Theta 衡量时间衰减，即期权价值如何随时间流逝而减少：
#
# $$\Theta_{call} = -\frac{S \sigma N'(d_1)}{2\sqrt{T}} - rKe^{-rT}N(d_2)$$
#
# $$\Theta_{put} = -\frac{S \sigma N'(d_1)}{2\sqrt{T}} + rKe^{-rT}N(-d_2)$$
#
# **解释**：
# - Theta 通常为负，因为期权价值会随时间下降；
# - 越临近到期，时间衰减越快；
# - 深度 ITM put 的 theta 可能为正。


# %%
def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    """
    计算 Black-Scholes 年度 theta；除以 365 可得到日度 theta。
    """
    if T <= 0:
        return 0.0

    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)

    term1 = -S * sigma * stats.norm.pdf(d_1) / (2 * np.sqrt(T))

    if option_type.lower() == "call":
        term2 = -r * K * np.exp(-r * T) * stats.norm.cdf(d_2)
    else:
        term2 = r * K * np.exp(-r * T) * stats.norm.cdf(-d_2)

    return term1 + term2


# %% [markdown]
# ### Rho ($\rho$)
#
# Rho 衡量期权价格对利率的敏感度：
#
# $$\rho_{call} = KTe^{-rT}N(d_2)$$
# $$\rho_{put} = -KTe^{-rT}N(-d_2)$$
#
# **解释**：
# - 对短期限期权影响较小；
# - 利率上升通常有利于 call、不利于 put；
# - Rho 往往是监控最少的 Greek。


# %%
def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    """
    计算利率变动 1，即 100% 时的 Black-Scholes rho；除以 100 可得到利率变动 1% 时的 rho。
    """
    if T <= 0:
        return 0.0

    d_2 = d2(S, K, T, r, sigma)

    if option_type.lower() == "call":
        return K * T * np.exp(-r * T) * stats.norm.cdf(d_2)
    else:
        return -K * T * np.exp(-r * T) * stats.norm.cdf(-d_2)


# %% [markdown]
# <a id="all-greeks-summary-function"></a>
#
# ### Greeks 汇总函数


# %%
def compute_all_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> dict:
    """计算单个期权的全部 Greeks。"""
    return {
        "delta": delta(S, K, T, r, sigma, option_type),
        "gamma": gamma(S, K, T, r, sigma),
        "vega": vega(S, K, T, r, sigma) / 100,  # 波动率变动 1% 时的敏感度
        "theta": theta(S, K, T, r, sigma, option_type) / 365,  # 日度 theta
        "rho": rho(S, K, T, r, sigma, option_type) / 100,  # 利率变动 1% 时的敏感度
    }


# 测试 Greeks 计算
test_greeks = compute_all_greeks(S=100, K=100, T=0.25, r=0.05, sigma=0.20)

print("=== Greeks for ATM Call (S=K=100, T=0.25yr, σ=20%) ===")
for greek, value in test_greeks.items():
    print(f"{greek.capitalize():>6}: {value:>10.6f}")

# %% [markdown]
# <a id="4-greeks-visualization"></a>
#
# ## 4. Greeks 可视化
#
# 理解 Greeks 如何随行权价和剩余期限变化，是期权交易与风险管理的基础。

# %%
# 生成可视化数据
strikes = np.linspace(80, 120, 41)
S_0 = DEMO_SPOT
r_0 = 0.05
sigma_0 = 0.20
times = [0.25, 0.5, 1.0]  # 3 个月、6 个月、1 年

# 计算不同期限下 Greeks 随行权价的变化
greeks_data = []
for T_val in times:
    for K_val in strikes:
        greeks = compute_all_greeks(S_0, K_val, T_val, r_0, sigma_0, "call")
        greeks_data.append(
            {
                "strike": K_val,
                "moneyness": S_0 / K_val,
                "time_to_exp": f"{int(T_val * 12)}M",
                "T": T_val,
                **greeks,
            }
        )

greeks_df = pl.DataFrame(greeks_data)

# %% [markdown]
# <a id="delta-vs-moneyness"></a>
#
# ### Delta 与价内外状态
#
# Delta 从深度 OTM 时的 0 过渡到深度 ITM 时的 1，在 ATM 附近斜率最大；期限越短，
# 过渡越陡。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="delta",
    color="time_to_exp",
    title="Call delta against strike",
    labels={"strike": "Strike Price ($)", "delta": "Delta", "time_to_exp": "Expiration"},
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
show_plotly_with_alt(
    fig,
    "A curve of call delta against strike price, with a dashed vertical line at the spot. It runs from near one at the lowest strikes down to near zero at the highest, falling most steeply where it crosses the spot line at around one half.",
)

# %% [markdown]
# <a id="gamma-concentration-near-atm"></a>
#
# ### Gamma 集中在 ATM 附近
#
# Gamma 在 ATM 处达到峰值，并在临近到期时急剧上升。这正是短期限 ATM 期权难以对冲的原因。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="gamma",
    color="time_to_exp",
    title="Gamma against strike",
    labels={"strike": "Strike Price ($)", "gamma": "Gamma", "time_to_exp": "Expiration"},
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
show_plotly_with_alt(
    fig,
    "A curve of gamma against strike price, with a dashed vertical line at the spot. It is a single hump peaking at the spot line and falling away towards zero on both sides.",
)

# %% [markdown]
# <a id="theta-decay-acceleration"></a>
#
# ### Theta 衰减加速
#
# 临近到期时，Theta 所反映的时间衰减会加速，期权在最后数周损失时间价值的速度更快。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="theta",
    color="time_to_exp",
    title="Daily call theta against strike, by time to expiration",
    labels={
        "strike": "Strike Price ($)",
        "theta": "Theta ($/day)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
show_plotly_with_alt(
    fig,
    "Curves of daily call theta against strike price, one per time to expiration, with a dashed "
    "vertical line at the spot. All lie below zero and reach their most negative value near the "
    "spot line, the shortest-dated curve dipping furthest.",
)

# %% [markdown]
# <a id="vega-term-structure"></a>
#
# ### Vega 期限结构
#
# 长期限期权的 Vega 更高，对波动率变化更敏感。剩余时间越长，波动率影响最终收益的机会越多。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="vega",
    color="time_to_exp",
    title="Vega against strike, by time to expiration",
    labels={
        "strike": "Strike Price ($)",
        "vega": "Vega ($/1% vol)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=DEMO_SPOT, line_dash="dash", line_color=COLORS["neutral"], annotation_text="ATM")
fig.update_layout(height=400)
show_plotly_with_alt(
    fig,
    "Curves of vega against strike price for several times to expiration, with a dashed vertical line at the spot. Each is a hump peaking at the spot line, and the humps are taller for longer times to expiration.",
)

# %% [markdown]
# <a id="5-validation-against-algoseek-data"></a>
#
# ## 5. 与 AlgoSeek 数据对照
#
# 将上方计算的 Greeks 与供应商为相同合约预先计算的数值进行比较。两个选择决定该比较是否有意义，而且两者都很
# 容易出错，并可能让结果显得更好。
#
# **利率必须随时间变化。** Black-Scholes 模型需要无风险利率，而 2020 年并不适合用一个固定数值：一年期国债收益率
# 在这十二个月里下降了一个百分点以上，下方单元会打印其年初和年末的数值。若使用样本起点的利率，它在 1 月大致
# 正确，但在之后的大部分时期都没有反映利率下降。这里改为从宏观数据面板读取每日利率，并量化使用固定利率的影响，
# 而不是假设其影响。
#
# 该面板最短期限为一年，而这些期权的剩余期限为 20 至 90 天，因此使用的是最接近的可用利率，并非期限完全匹配的
# 利率。这是真实存在的局限，在此明确说明，而不加以掩饰。
#
# **抽样必须具有代表性。** 筛选后的数据框已排序，因此最前面的行都来自最早日期。若只读取表头行，就只用少数交易日
# 验证模型，却把结果说成覆盖了全年。下方会随机抽样，并打印每种取样实际覆盖的日期数量。

# %%
rates = (
    load_macro()
    .select(pl.col("timestamp").cast(pl.Date).alias("date"), pl.col("dgs1"))
    .drop_nulls()
    .with_columns((pl.col("dgs1") / 100).alias("risk_free_rate"))
    .select("date", "risk_free_rate")
    .sort("date")
)
_span = rates.filter(pl.col("date").dt.year() == 2020)
print(
    f"One-year Treasury yield in 2020: {_span['risk_free_rate'].min():.3%} to "
    f"{_span['risk_free_rate'].max():.3%}"
)
print(
    f"  first five trading days {_span.head(5)['risk_free_rate'].mean():.3%}, "
    f"last five {_span.tail(5)['risk_free_rate'].mean():.3%}"
)

# %%
options = load_sp500_options_eda(
    symbols=["AAPL"],
    start_date="2020-01-01",
    end_date="2020-12-31",
)

print(f"Loaded {len(options):,} option records")
print(f"Columns: {options.columns}")

# %% [markdown]
# 筛选条件保留剩余期限约一至两个月、且隐含波动率已成功求解的合约；供应商 Greeks 只有对这类样本才具有可比性。

# %%
options_filtered = (
    options.filter(
        (pl.col("days_to_maturity").is_between(20, 90))
        & (pl.col("implied_vol").is_not_null())
        & (pl.col("implied_vol") > 0.05)
        & (pl.col("implied_vol") < 2.0)
        & (pl.col("delta").is_not_null())
    )
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("date"))
    .join(rates, on="date", how="left")
    .with_columns(pl.col("risk_free_rate").forward_fill())
)

print(f"Filtered to {len(options_filtered):,} options")
print(
    f"  covering {options_filtered['date'].n_unique()} trading days and "
    f"{options_filtered['expiration'].n_unique()} expirations"
)

_head = options_filtered.head(N_GREEKS_VALIDATE)
print(
    f"The first {N_GREEKS_VALIDATE:,} rows cover {_head['date'].n_unique()} trading day(s): "
    f"{_head['date'].min()} to {_head['date'].max()}"
)

greeks_sample = options_filtered.sample(N_GREEKS_VALIDATE, seed=SAMPLE_SEED)
print(f"A random sample of the same size covers {greeks_sample['date'].n_unique()} trading days")
options_filtered.head(5)

# %%
# 逐个期权计算本地 Greeks
validation_results = []

for row in greeks_sample.iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    sigma = row["implied_vol"]
    r = row["risk_free_rate"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    our_delta = delta(S, K, T, r, sigma, opt_type)
    our_gamma = gamma(S, K, T, r, sigma)
    our_vega = vega(S, K, T, r, sigma) / 100
    our_theta = theta(S, K, T, r, sigma, opt_type) / 365
    flat_delta = delta(S, K, T, FLAT_RATE_FOR_COMPARISON, sigma, opt_type)

    # AlgoSeek 提供的数值
    algoseek_delta = row["delta"]
    algoseek_gamma = row["gamma"]
    algoseek_vega = row["vega"]
    algoseek_theta = row["theta"]

    validation_results.append(
        {
            "symbol": row["symbol"],
            "date": row["date"],
            "strike": K,
            "spot": S,
            "moneyness": K / S,
            "days_to_exp": row["days_to_maturity"],
            "option_type": opt_type,
            "iv": sigma,
            "flat_delta": flat_delta,
            "our_delta": our_delta,
            "algoseek_delta": algoseek_delta,
            "our_gamma": our_gamma,
            "algoseek_gamma": algoseek_gamma,
            "our_vega": our_vega,
            "algoseek_vega": algoseek_vega,
            "our_theta": our_theta,
            "algoseek_theta": algoseek_theta,
        }
    )

validation_df = pl.DataFrame(validation_results)

# %%
# 计算与供应商数值的误差
validation_df = validation_df.with_columns(
    delta_error=(pl.col("our_delta") - pl.col("algoseek_delta")).abs(),
    gamma_error=(pl.col("our_gamma") - pl.col("algoseek_gamma")).abs(),
    vega_error=(pl.col("our_vega") - pl.col("algoseek_vega")).abs(),
    theta_error=(pl.col("our_theta") - pl.col("algoseek_theta")).abs(),
)

# 汇总统计量
print("=== Greeks Validation Summary ===")
print(f"Options validated: {len(validation_df)}")
print()

for greek in ["delta", "gamma", "vega", "theta"]:
    error_col = f"{greek}_error"
    stats_row = validation_df.select(
        pl.col(error_col).mean().alias("mean"),
        pl.col(error_col).median().alias("median"),
        pl.col(error_col).max().alias("max"),
    )
    print(f"{greek.capitalize()}:")
    print(f"  Mean error: {stats_row['mean'][0]:.6f}")
    print(f"  Median error: {stats_row['median'][0]:.6f}")
    print(f"  Max error: {stats_row['max'][0]:.6f}")
    print()

# %% [markdown]
# <a id="validation-scatter-plots"></a>
#
# ### 对照散点图

# %% [markdown]
# 四个面板在同一个单元中构建。若将绘图代码拆到多个单元，Papermill 可能会在绘制到一半时刷新内嵌绘图后端，
# 把 Delta 和 Gamma 面板单独保存为一张图，导致最终发布的图中 Vega 和 Theta 面板为空。

# %%
fig = make_subplots(rows=2, cols=2, subplot_titles=["Delta", "Gamma", "Vega", "Theta"])


# 辅助函数：在单个面板中绘制散点与 45 度参考线
def _add_validation_panel(row: int, col: int, x_col: str, y_col: str, name: str) -> None:
    x_vals = validation_df[x_col].to_list()
    y_vals = validation_df[y_col].to_list()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers",
            marker=dict(size=4, opacity=0.5),
            name=name,
        ),
        row=row,
        col=col,
    )
    lo = min(min(x_vals), min(y_vals))
    hi = max(max(x_vals), max(y_vals))
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(dash="dash", color=COLORS["negative"]),
            showlegend=False,
        ),
        row=row,
        col=col,
    )


_add_validation_panel(1, 1, "algoseek_delta", "our_delta", "Delta")
_add_validation_panel(1, 2, "algoseek_gamma", "our_gamma", "Gamma")
_add_validation_panel(2, 1, "algoseek_vega", "our_vega", "Vega")
_add_validation_panel(2, 2, "algoseek_theta", "our_theta", "Theta")

fig.update_layout(
    height=600,
    title_text="Our Greeks against the vendor's, with the identity line",
    showlegend=False,
)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=1)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=2)
fig.update_yaxes(title_text="Our Calculation", row=1, col=1)
fig.update_yaxes(title_text="Our Calculation", row=2, col=1)

show_plotly_with_alt(
    fig,
    "Four scatter panels, one each for delta, gamma, vega and theta, plotting our computed value against the vendor's with a dashed identity line through each. In every panel the points lie along that line closely enough to obscure it.",
)

# %% [markdown]
# <a id="sources-of-discrepancy"></a>
#
# ### 差异来源
#
# 同一合约的两种 Black-Scholes 实现可能因多种因素产生差异：利率、分红、行权方式、求根器，以及双方记录标的价格
# 的时点。列出这些因素并不困难，但仅仅列出并不能解决问题。其中有两项可以根据这份数据提出预测并加以检验。
#
# **利率。** 如果固定利率确实造成影响，那么改用逐日利率后，残差应当缩小。样本中每份期权都已分别用这两种利率
# 计算，因此可以直接比较，而不只是进行推测。

# %%
_flat_err = (validation_df["flat_delta"] - validation_df["algoseek_delta"]).abs()
_dated_err = validation_df["delta_error"]
print(
    f"Delta residual with a flat {FLAT_RATE_FOR_COMPARISON:.1%} rate: "
    f"mean {_flat_err.mean():.5f}, max {_flat_err.max():.4f}"
)
print(
    f"Delta residual with the per-date rate:      "
    f"mean {_dated_err.mean():.5f}, max {_dated_err.max():.4f}"
)
print(f"Reduction in the mean: {1 - _dated_err.mean() / _flat_err.mean():.0%}")

# %% [markdown]
# 利率差异解释了残差中的很大一部分；固定利率使残差显著增大。这一点值得注意，因为固定利率看起来也可能没有问题：
# 文件开头几行都来自 1 月初，用 1 月初的利率验证，自然会得到近乎正确的结果。两个捷径彼此掩盖，是这类错误通常
# 长期存在的原因。
#
# **行权方式。** `option_style` 列显示，文件中的所有合约都是美式期权，而这里使用的公式针对欧式期权。提前行权
# 对深度价内看跌期权最有价值，因为持有人可以立即收到行权价，而不必等待。因此，如果行权方式导致残差，深度价内
# 看跌期权应当是误差最大的样本。

# %%
print(f"option_style values in the file: {options['option_style'].unique().to_list()}")
_by_side = (
    validation_df.with_columns(
        pl.when(pl.col("moneyness") < 0.9)
        .then(pl.lit("K below 0.9 S"))
        .when(pl.col("moneyness") <= 1.1)
        .then(pl.lit("near the money"))
        .otherwise(pl.lit("K above 1.1 S"))
        .alias("bucket")
    )
    .group_by("option_type", "bucket")
    .agg(pl.col("delta_error").mean().alias("mean_error"), pl.len().alias("n"))
    .sort("option_type", "bucket")
)
_by_side

# %% [markdown]
# 这一预测并未得到支持：看涨期权和看跌期权的残差都在**平值附近**最大；在六个分组中，深度价内看跌期权的残差
# 最小。
#
# **这并不能排除行权方式的影响，而且需要准确说明原因。** 提前行权首先会影响期权的*价格*。在深度价内区域，它对
# delta 的影响较弱，因为深度价内的美式和欧式看跌期权 delta 都接近 -1。因此，这项检验是在 delta 最难体现行权
# 方式影响的位置寻找该影响；该处残差较小只能算弱证据。表格能够确认的是残差集中在哪里；无论原因是什么，这都
# 是关于数据的事实。
#
# 残差在平值附近最大，而此处 gamma 也最高；gamma 会将输入差异转化为 delta 差异。因此，输入值差异可能是一个
# 原因，也可以将残差换算成读者更容易判断的单位：用残差除以 gamma，得到产生同等 delta 差异所需的标的价格变动。

# %%
_implied = validation_df.filter(pl.col("our_gamma") > 0).with_columns(
    (pl.col("delta_error") / pl.col("our_gamma")).alias("implied_spot_gap")
)
print(
    f"Correlation of the delta residual with gamma: "
    f"{validation_df.select(pl.corr('delta_error', 'our_gamma'))[0, 0]:.2f}"
)
print(
    f"Spot difference that would explain the residual: median "
    f"${_implied['implied_spot_gap'].median():.2f} on a median underlying of "
    f"${_implied['spot'].median():.2f}"
)
print(
    f"  as a fraction of the underlying: "
    f"{(_implied['implied_spot_gap'] / _implied['spot']).median():.2%}"
)

# %% [markdown]
# 标的价格变动不到百分之一，就足以解释剩余误差。这只是对残差的另一种表达，并非对其原因的归因：这样的现货价格
# 差异与观测结果*相符*，其他一些因素也可能造成相同结果，包括上一项检验未能排除的行权方式影响。图表的作用是将
# 残差换算到可判断大小的尺度；在这一尺度上，残差较小。
#
# 本节的结论是：有一个来源已被测量并确认，剩余误差有界但尚未解释。利率是我们可以设错的输入，而我们确实设错了；
# 修正利率能够解释残差中的很大一部分。若要归因其余部分，需要固定定价模型和所有其他输入，每次只改变一个因素进行
# 比较；但该文件没有记录供应商使用的参数，因此无法完成这种检验。坦诚说明这一点，才是分析应有的结束方式；这比
# 列出五种可能原因、仿佛说出原因就等于完成检验，更严谨。

# %% [markdown]
# <a id="6-computing-iv-from-market-prices"></a>
#
# ## 6. 根据市场价格计算 IV
#
# 根据观测期权价格估计隐含波动率，并与数据集提供的 IV 进行比较。

# %% [markdown]
# 要让比较有意义，必须再添加一项筛选。`options_filtered` 保留所有隐含波动率可用的行，而 Notebook 07 显示，该
# 文件中只有约 70% 的波动率是根据报价直接求解的；其余数值来自外推、插值，或看跌看涨配对的另一侧。若将我们的
# 求解结果与供应商并未直接求解的数值比较，测量到的只是供应商的回退规则，而不是任一求解器的表现。

# %%
iv_candidates = options_filtered.filter(pl.col("iv_convergence") == "Converged")
print(
    f"Rows with a vendor volatility solved from the quote: {len(iv_candidates):,} of "
    f"{len(options_filtered):,}"
)
iv_sample = iv_candidates.sample(N_IV_VALIDATE, seed=SAMPLE_SEED)
iv_validation = []

for row in iv_sample.iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    market_price = row["mid_price"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    intrinsic = max(0.0, S - K) if opt_type == "call" else max(0.0, K - S)

    if market_price is not None and market_price > 0:
        computed_iv = implied_volatility(market_price, S, K, T, row["risk_free_rate"], opt_type)

        iv_validation.append(
            {
                "symbol": row["symbol"],
                "strike": K,
                "days_to_exp": row["days_to_maturity"],
                "option_type": opt_type,
                "market_price": market_price,
                "time_value": market_price - intrinsic,
                "computed_iv": computed_iv,
                "algoseek_iv": row["implied_vol"],
            }
        )

iv_df = pl.DataFrame(iv_validation)
iv_solved = iv_df.drop_nulls("computed_iv")
print(f"Options attempted: {len(iv_df)}")
print(f"  solver returned a volatility: {len(iv_solved)}")
print(f"  solver failed:                {len(iv_df) - len(iv_solved)}")

# %% [markdown]
# 失败的求解会计数，而不会被丢弃。若求解器静默删除无法处理的案例，再对剩余样本取平均，报告的就只是简单样本
# 子集上的准确度。

# %%
iv_df = iv_solved.with_columns(
    iv_diff=(pl.col("computed_iv") - pl.col("algoseek_iv")).abs(),
)

print(f"Absolute difference from the vendor's implied volatility, over {len(iv_df)} options:")
print(f"  median {iv_df['iv_diff'].median():.4f}")
print(f"  mean   {iv_df['iv_diff'].mean():.4f}")
print(f"  90th percentile {iv_df['iv_diff'].quantile(0.9):.4f}")
print(
    f"  within 0.01 of the vendor: {iv_df.filter(pl.col('iv_diff') < 0.01).height} of {len(iv_df)}"
)

# %% [markdown]
# 每份期权都成功求解，且结果接近：中位数差异为 0.2 个波动率百分点，大多数行与供应商数值相差不到一个百分点。
#
# 这一点值得注意，因为如果不使用 `iv_convergence` 筛选，同一比较会呈现完全不同的结果：出现求解失败，且平均误差
# 远大于中位数。这些现象都与求解器无关，而是因为比较使用了供应商通过外推而非求解得到的波动率，并将其差异误当成
# 两种相同计算方法的实现分歧。
#
# 下一张表按时间价值拆分剩余差异，检验是否存在这种分组差别。

# %%
iv_by_time_value = (
    iv_df.with_columns(
        pl.when(pl.col("time_value") < 0.05)
        .then(pl.lit("under 5 cents"))
        .when(pl.col("time_value") < 1.0)
        .then(pl.lit("5 cents to a dollar"))
        .otherwise(pl.lit("over a dollar"))
        .alias("time_value_bucket")
    )
    .group_by("time_value_bucket")
    .agg(
        pl.len().alias("n"),
        pl.col("iv_diff").median().alias("median_diff"),
        pl.col("iv_diff").max().alias("max_diff"),
    )
    .sort("median_diff")
)
iv_by_time_value

# %% [markdown]
# 各组结果相近，但有一个分组几乎没有数据：供应商直接求解的行中，时间价值低于 5 美分的期权几乎不存在。
#
# 这种缺失本身就是一个发现，也指出了未筛选比较为何表现如此糟糕。隐含波动率通过反解价格得到，vega 则表示价格
# 对波动率的敏感度。vega 接近零时，极小的价格变化就会导致隐含波动率大幅变化。这不是关于求解器的结论——给定
# 相同价格，两个收敛的求解器会找到相同根；这是关于价格的结论：报价只能精确到最小跳动单位，而 vega 较小时，
# 一个跳动单位对应的波动率范围很宽。
#
# 下一个单元会直接测量这个范围。每份期权分别以高于和低于中间价半个跳动单位的价格重新求解，两者之间的波动率
# 差值就是仅凭报价无法确定的波动率范围。这里使用未筛选数据框，因为关注的是这些流动性稀薄的期权，而供应商的
# 筛选已经将它们排除。

# %%
TICK = 0.01


def with_time_value(frame: pl.DataFrame) -> pl.DataFrame:
    """添加价格中超出内在价值的部分。"""
    intrinsic = (
        pl.when(pl.col("call_put") == "C")
        .then(pl.max_horizontal(pl.lit(0.0), pl.col("underlying_price") - pl.col("strike")))
        .otherwise(pl.max_horizontal(pl.lit(0.0), pl.col("strike") - pl.col("underlying_price")))
    )
    return frame.with_columns((pl.col("mid_price") - intrinsic).alias("time_value"))


def iv_interval_width(row: dict) -> float | None:
    """将价格上下调整半个跳动单位后，隐含波动率覆盖的区间宽度。"""
    args = (row["strike"], row["years_to_maturity"], row["risk_free_rate"])
    opt = "call" if row["call_put"] == "C" else "put"
    lo = implied_volatility(row["mid_price"] - TICK / 2, row["underlying_price"], *args, opt)
    hi = implied_volatility(row["mid_price"] + TICK / 2, row["underlying_price"], *args, opt)
    return None if lo is None or hi is None else abs(hi - lo)


_tick_sample = with_time_value(options_filtered).sample(N_IV_VALIDATE, seed=SAMPLE_SEED)
tick_sensitivity = _tick_sample.select("mid_price", "time_value").with_columns(
    pl.Series("tick_iv_width", [iv_interval_width(r) for r in _tick_sample.iter_rows(named=True)])
)

tick_by_time_value = (
    tick_sensitivity.with_columns(
        pl.when(pl.col("time_value") < 0.05)
        .then(pl.lit("under 5 cents"))
        .when(pl.col("time_value") < 1.0)
        .then(pl.lit("5 cents to a dollar"))
        .otherwise(pl.lit("over a dollar"))
        .alias("time_value_bucket")
    )
    .group_by("time_value_bucket")
    .agg(
        pl.len().alias("attempted"),
        pl.col("tick_iv_width").is_null().sum().alias("no_solve_at_one_end"),
        pl.col("tick_iv_width").median().alias("median_iv_span_of_one_tick"),
    )
    .sort("median_iv_span_of_one_tick", nulls_last=True)
)
print("Volatility spanned by one tick of price uncertainty.")
print("`no_solve_at_one_end` counts options where a perturbed price could not be inverted at")
print("all: below intrinsic value, or outside the solver's bracket. Each median is")
print("conditional on both endpoints solving; the excluded rows have no width to average.")
tick_by_time_value

# %% [markdown]
# 在流动性稀薄的期权中，一个跳动单位对应的波动率范围比其他期权大几个数量级。每个中位数都以价格扰动两端均能
# 反解为条件；仅有一端无法求解的行会在单独的列中计数，并且集中在同一分组。这些行没有可计算的区间宽度：低于
# 内在价值的价格对应不存在的波动率，而落在求解器区间之外的根未被找到，因此不能将它们纳入平均，也无法判断它们
# 会落在已报告中位数的哪一侧。此处没有测量这种排除偏向的方向，因此中位数应按其本意解读——成功求解样本的波动率
# 区间宽度——并结合旁边的计数查看。
#
# 两列结果共同说明：对流动性稀薄的分组，报价无法以任何实用精度确定波动率。两种实现若在此出现差异，并不是对
# 同一个问题给出不同答案，而是在回答一个价格本身尚未确定的问题。
#
# 下一个单元会测量供应商数据行中是否存在相关模式。

# %%
_by_code = (
    with_time_value(options_filtered)
    .with_columns((pl.col("iv_convergence") == "Converged").alias("solved_from_quote"))
    .group_by("solved_from_quote")
    .agg(
        pl.len().alias("rows"),
        (pl.col("time_value") < 0.05).mean().alias("share_under_5_cents"),
    )
    .sort("solved_from_quote")
)
_by_code

# %% [markdown]
# 在供应商直接求解的行中，几乎没有时间价值的期权远少于其他行。这说明两种筛选条件之间存在强关联，但它们并不
# 等同：`07_sp500_options_eda` 中的代码覆盖了多种不同回退情形——买价接近零、价格等于内在价值、求解未收敛——
# 时间价值较薄只是其中一种情况。此处无法确定某一行具体属于哪种情形，也无法说明供应商对此的意图。
#
# 因此，这两种筛选不可互换，本 Notebook 也不会将其视作可以互换。它使用 `iv_convergence`，即供应商对每个数值
# 生成方式的自身记录，并将时间价值关联报告为一项实测模式，以说明为何需要这样的记录。
#
# 实务上的做法是筛选，而非修复。对于几乎没有价值的期权，反推出的隐含波动率并非有效测量，不应成为特征。像本节
# 和 `07_sp500_options_eda` 建议的那样按 `iv_convergence` 筛选，就是应用这一判断；这也解释了为何上方的比较在
# 开始测量前就限制在已求解的行内。

# %%
# 散点图
fig = px.scatter(
    iv_df.to_pandas(),
    x="algoseek_iv",
    y="computed_iv",
    color="option_type",
    title="Recovered implied volatility against the vendor's",
    labels={
        "algoseek_iv": "AlgoSeek IV",
        "computed_iv": "Our Computed IV",
        "option_type": "Type",
    },
    opacity=0.6,
)
fig.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="Perfect Match",
    )
)
fig.update_layout(height=500)
show_plotly_with_alt(
    fig,
    "A scatter of the implied volatility recovered by our root-finder against the vendor's, with a dashed identity line. The points lie tightly along the line.",
)

# %% [markdown]
# <a id="7-practical-considerations"></a>
#
# ## 7. 实务注意事项
#
# <a id="when-black-scholes-breaks-down"></a>
#
# ### Black-Scholes 容易失效的情形
#
# | 情形 | 问题 | 替代方法 |
# |----------|---------|---------------------|
# | 深度 OTM 期权 | 对数正态假设低估尾部 | 使用 jump-diffusion 或 local volatility |
# | 短期限 ATM 期权 | Gamma 急剧上升 | 使用已实现波动率，而非只看 IV |
# | 分红股票 | 远期价格计算错误 | 使用分红调整模型 |
# | 美式期权 | 存在提前行权价值 | 使用二叉树或近似方法 |
# | 波动率聚集 | 恒定波动率假设不成立 | 使用 GARCH 或随机波动率模型 |
#
# <a id="the-greeks-in-practice"></a>
#
# ### Greeks 的实务用法
#
# **对冲**：
# - 交易标的股票进行 delta hedge；
# - 根据 Gamma 判断再平衡频率；
# - 波动率变化带来的 Vega 敞口往往占主导。
#
# **交易**：
# - 使用 Greeks 识别相对价值；
# - 高 Gamma 与低权利金的组合可能表示误定价；
# - Theta/Vega 比值可用于波动率交易。
#
# **风险管理**：
# - 汇总组合层面的 Greeks；
# - 在极端情景下执行压力测试；
# - Greeks 只是局部近似，价格大幅变动时需要完整重定价。

# %% [markdown]
# <a id="8-key-takeaways"></a>
#
# ## 8. 要点总结
#
# 1. **在可用自洽关系检验的范围内，实现结果是精确的。** 看跌看涨平价关系在数值精度范围内成立，Brent 求解器
#    也能以同一数量级精度还原给定波动率。这些检查证明代码实现了相应公式，却完全不能证明这些公式描述了当前合约。
#
# 2. **固定无风险利率不适用于 2020 年，本 Notebook 量化了其影响。** 一年期国债收益率在这一年下降了一个百分点
#    以上；具体范围在验证部分打印，而不在此重复。按日期读取利率而非固定使用一个数值，能够显著减小与供应商结果
#    之间的 delta 残差；上方已打印下降幅度，此处不再引用。
#
# 3. **两个捷径相互掩盖。** 利率选择了适用于 1 月初的数值，而验证读取了文件的前几行——它们全部来自 1 月 2 日。
#    如果恰好在利率适用的那一天进行验证，固定利率就会显得合理。现在改为从全年随机抽样，Notebook 还会打印文件
#    开头实际覆盖的日期数量，让读者直接看到这个陷阱，而不是只听到提醒。
#
# 4. **行权方式检验结果为负面证据，但不能据此排除其影响。** 这里的合约都是美式期权，而公式针对欧式期权。提前
#    行权对深度价内看跌期权最有价值，因此这些行的残差本应最大，实际却最小。但提前行权会改变期权价格，而其对
#    delta 的影响在深度价内时恰好较弱，因为美式和欧式看跌期权的 delta 都接近边界值。若在目标效应最难显现的区域
#    进行检验，无论结果如何都只能算弱证据；Notebook 会明确指出这一点，而不会将结果当作定论。
#
# 5. **剩余误差有界，但尚未解释。** 残差集中在 gamma 最高的区域，而该区域的 delta 对输入最敏感。将残差除以
#    gamma，可以换算成产生相同差值所需的现货价格变化——不到标的价格的百分之一。该尺度便于判断差异大小，也表明
#    残差较小，但并未识别其成因。要进行归因，必须固定模型和所有输入并逐一比较；而该文件没有记录供应商使用的参数。
#
# 6. **验证质量取决于参与比较的样本。** 最初的隐含波动率检查使用了所有波动率可用的行，其中约三分之一是供应商
#    外推而非根据报价求解的结果。这造成了求解失败，平均差异也远大于中位数；这些比较针对的数值实际上都没有经过
#    求解。先按 `iv_convergence` 筛选后，每一行的结果都非常接近。
#
# 7. **时间价值较薄与供应商回退代码相关，但二者不是同一项检验。** 在直接求解的样本中，时间价值几乎为零的期权
#    比其他样本少两个数量级；对这类期权，价格一个跳动单位的不确定性会对应大几十倍的波动率范围。两者关联明显，
#    机制也清楚，但代码涵盖多种不同情况，无法据此说明某一行具体适用哪种情况。应使用 `iv_convergence` 这一供应商
#    对生成过程的记录，而非以时间价值阈值替代它。
#
# 8. **Greeks 是局部敏感度。** 图表显示，随着到期日临近，平值附近的 delta 曲线变陡、gamma 达到峰值；这也是
#    Black-Scholes 假设承受最大压力的情形。
#

# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - 第 8 章：基于期权数据构造特征（IV 信号、偏斜指标）。
# - 第 9 章：评估基于 IV 的股票收益预测信号。
# - 第 12 章及之后：使用期权衍生特征构建机器学习模型。
# - 第 16 章：使用 `sp500_options` 短跨式案例和 `sp500_equity_option_analytics` IV 特征案例进行回测。
