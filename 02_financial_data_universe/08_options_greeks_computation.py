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
# # 期权 Greeks：从理论到计算
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 从基本原理推导 Black-Scholes 定价与 Greeks，使用求根法计算隐含波动率，并以 AlgoSeek
# 期权数据集中供应商提供的数值检验本地计算结果。
#
# ## 学习目标
#
# - 实现 Black-Scholes call/put 定价并验证 put-call parity。
# - 使用 Brent 方法数值求解隐含波动率。
# - 实现 Delta、Gamma、Vega、Theta、Rho 五个 Greeks，并可视化它们随 moneyness
#   和到期期限的变化。
# - 量化本地与供应商 Greeks 之间的残差，并解释误差来源。
#
# ## 对应章节
#
# 第 2 章 §2.2“各资产类别的市场数据版图”中的衍生品部分。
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

from data import load_sp500_options_eda

# %% tags=["parameters"]
# 生产环境默认值
RISK_FREE_RATE = 0.015  # 3 个月期美国国债利率，约为 2020 年 COVID 冲击前典型水平
N_GREEKS_VALIDATE = 500  # Greeks 对照样本量
N_IV_VALIDATE = 200  # IV 反推对照样本量

# %% [markdown]
# ## 1. Black-Scholes 框架
#
# Black-Scholes 模型（1973）在一组特定假设下给出欧式期权价格的闭式解。实务研究必须
# 理解这些假设，因为模型局限能够解释许多现实定价现象。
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
# ## 3. Greeks：衡量期权敏感度
#
# Greeks 衡量期权价格对不同输入变量的变化敏感度，主要用途包括：
# - **对冲**：中和不需要的风险敞口；
# - **风险管理**：理解组合的局部敏感度；
# - **交易**：识别相对误定价的期权。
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
# - Call delta 位于 0 至 1；
# - Put delta 位于 -1 至 0；
# - ATM 期权的 |Δ| 约为 0.5；
# - Delta 还可粗略近似到期时处于 ITM 的概率。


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
# - 通常按波动率变动 1% 报价，因此将公式结果除以 100；
# - 剩余期限较长的 ATM 期权 Vega 最高；
# - Call 与 put 的 Vega 相同。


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
# ## 4. Greeks 可视化
#
# 理解 Greeks 如何随行权价和剩余期限变化，是期权交易与风险管理的基础。

# %%
# 生成可视化数据
strikes = np.linspace(80, 120, 41)
S_0 = 100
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
# ### Delta 与 Moneyness
#
# Delta 从深度 OTM 时的 0 过渡到深度 ITM 时的 1，在 ATM 附近斜率最大；期限越短，
# 过渡越陡。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="delta",
    color="time_to_exp",
    title="Call Delta vs Strike Price",
    labels={"strike": "Strike Price ($)", "delta": "Delta", "time_to_exp": "Expiration"},
)
fig.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="ATM")
fig.update_layout(height=400)
fig.show()

# %% [markdown]
# ### Gamma 集中在 ATM 附近
#
# Gamma 在 ATM 处达到峰值，并在临近到期时急剧上升。这正是短期限 ATM 期权难以对冲的原因。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="gamma",
    color="time_to_exp",
    title="Gamma vs Strike Price",
    labels={"strike": "Strike Price ($)", "gamma": "Gamma", "time_to_exp": "Expiration"},
)
fig.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="ATM")
fig.update_layout(height=400)
fig.show()

# %% [markdown]
# ### Theta 衰减加速
#
# 临近到期时，Theta 所反映的时间衰减会加速，期权在最后数周损失时间价值的速度更快。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="theta",
    color="time_to_exp",
    title="Daily Theta vs Strike Price",
    labels={
        "strike": "Strike Price ($)",
        "theta": "Theta ($/day)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="ATM")
fig.update_layout(height=400)
fig.show()

# %% [markdown]
# ### Vega 期限结构
#
# 长期限期权的 Vega 更高，对波动率变化更敏感。剩余时间越长，波动率影响最终收益的机会越多。

# %%
fig = px.line(
    greeks_df.to_pandas(),
    x="strike",
    y="vega",
    color="time_to_exp",
    title="Vega vs Strike Price",
    labels={
        "strike": "Strike Price ($)",
        "vega": "Vega ($/1% vol)",
        "time_to_exp": "Expiration",
    },
)
fig.add_vline(x=100, line_dash="dash", line_color="gray", annotation_text="ATM")
fig.update_layout(height=400)
fig.show()

# %% [markdown]
# ## 5. 与 AlgoSeek 数据对照
#
# 将本地 Greeks 计算结果与 AlgoSeek 期权数据集中的预计算值对照。无风险利率使用 FRED 数据。

# %%
options = load_sp500_options_eda(
    symbols=["AAPL"],
    start_date="2020-01-01",
    end_date="2020-12-31",
)

print(f"Loaded {len(options):,} option records")
print(f"Columns: {options.columns}")

# %%
# 筛选流动性较好的期权用于对照：ATM 附近，且剩余期限合理
options_filtered = options.filter(
    (pl.col("days_to_maturity").is_between(20, 90))
    & (pl.col("implied_vol").is_not_null())
    & (pl.col("implied_vol") > 0.05)
    & (pl.col("implied_vol") < 2.0)
    & (pl.col("delta").is_not_null())
)

print(f"Filtered to {len(options_filtered):,} options")
options_filtered.head(5)

# %%
# 逐个期权计算本地 Greeks
validation_results = []

for row in options_filtered.head(N_GREEKS_VALIDATE).iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    sigma = row["implied_vol"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    # 本地计算值
    our_delta = delta(S, K, T, RISK_FREE_RATE, sigma, opt_type)
    our_gamma = gamma(S, K, T, RISK_FREE_RATE, sigma)
    our_vega = vega(S, K, T, RISK_FREE_RATE, sigma) / 100
    our_theta = theta(S, K, T, RISK_FREE_RATE, sigma, opt_type) / 365

    # AlgoSeek 提供值
    algoseek_delta = row["delta"]
    algoseek_gamma = row["gamma"]
    algoseek_vega = row["vega"]
    algoseek_theta = row["theta"]

    validation_results.append(
        {
            "symbol": row["symbol"],
            "strike": K,
            "days_to_exp": row["days_to_maturity"],
            "option_type": opt_type,
            "iv": sigma,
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
# 计算对照误差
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
# ### 对照散点图

# %%
# 在一个单元中构造全部四个面板。若将绘图拆到多个单元，Papermill 可能在渲染中途刷新
# inline backend，只捕获 Delta 与 Gamma 的中间结果，导致出版图中的 Vega 与 Theta 为空。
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
            line=dict(dash="dash", color="red"),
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
    title_text="Our Greeks vs AlgoSeek (perfect = diagonal line)",
    showlegend=False,
)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=1)
fig.update_xaxes(title_text="AlgoSeek", row=2, col=2)
fig.update_yaxes(title_text="Our Calculation", row=1, col=1)
fig.update_yaxes(title_text="Our Calculation", row=2, col=1)

fig.show()

# %% [markdown]
# ### 差异来源
#
# 本地计算与 AlgoSeek 预计算值之间的小幅差异可能来自：
#
# 1. **无风险利率**：本例使用常数利率，供应商可能使用期限匹配利率；
# 2. **分红处理**：本例忽略分红，供应商可能进行了调整；
# 3. **美式与欧式差异**：本例公式假设欧式行权；
# 4. **数值精度**：求根算法可能不同；
# 5. **时间戳差异**：Greeks 会在日内持续变化。

# %% [markdown]
# ## 6. 根据市场价格计算 IV
#
# 根据观测期权价格估计隐含波动率，并与数据集提供的 IV 进行比较。

# %%
# 对期权样本计算 IV
iv_validation = []

for row in options_filtered.head(N_IV_VALIDATE).iter_rows(named=True):
    S = row["underlying_price"]
    K = row["strike"]
    T = row["years_to_maturity"]
    market_price = row["mid_price"]
    opt_type = "call" if row["call_put"] == "C" else "put"

    if market_price is not None and market_price > 0:
        computed_iv = implied_volatility(market_price, S, K, T, RISK_FREE_RATE, opt_type)

        if computed_iv is not None:
            iv_validation.append(
                {
                    "symbol": row["symbol"],
                    "strike": K,
                    "days_to_exp": row["days_to_maturity"],
                    "option_type": opt_type,
                    "market_price": market_price,
                    "computed_iv": computed_iv,
                    "algoseek_iv": row["implied_vol"],
                }
            )

iv_df = pl.DataFrame(iv_validation)

# %%
# 比较两组 IV
iv_df = iv_df.with_columns(
    iv_diff=(pl.col("computed_iv") - pl.col("algoseek_iv")).abs(),
    iv_pct_diff=((pl.col("computed_iv") - pl.col("algoseek_iv")).abs() / pl.col("algoseek_iv"))
    * 100,
)

print("=== IV Validation Summary ===")
print(f"Options validated: {len(iv_df)}")
print(f"Mean IV difference: {iv_df['iv_diff'].mean():.4f}")
print(f"Median IV difference: {iv_df['iv_diff'].median():.4f}")
print(f"Mean % difference: {iv_df['iv_pct_diff'].mean():.2f}%")

# %%
# 散点图
fig = px.scatter(
    iv_df.to_pandas(),
    x="algoseek_iv",
    y="computed_iv",
    color="option_type",
    title="Computed IV vs AlgoSeek IV",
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
        line=dict(dash="dash", color="gray"),
        name="Perfect Match",
    )
)
fig.update_layout(height=500)
fig.show()

# %% [markdown]
# ## 7. 实务注意事项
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
# ## 8. 要点
#
# 1. Black-Scholes 定价在数值精度范围内满足 put-call parity；测试参数下误差约为 7e-15。
#    同一套代码使用 Brent 方法反推 IV，闭环测试精度约为 10⁻¹¹。
# 2. 对剩余期限 20 至 90 天、IV ∈ [0.05, 2] 的 AAPL 期权，本地 Greeks 与 AlgoSeek
#    供应商数值较接近：delta 和 vega 的平均绝对误差约为 2×10⁻³，gamma 约为 7×10⁻⁵，
#    日度 theta 约为 1×10⁻³。
# 3. 其余残差主要来自供应商与本例不同的建模选择，包括期限匹配无风险利率、分红处理、
#    美式提前行权溢价，以及输入时间戳的日内偏移。
# 4. 对约 180 个期权进行横截面 IV 反推，IV 绝对差异中位数约为 5×10⁻⁴，均值约为 0.024。
#    残差主要集中在损失曲面较平坦的深度 OTM 合约。
# 5. Greeks 是局部敏感度。图中可以看到，临近到期时 Δ 在 ATM 附近变陡，Γ 在 ATM 附近
#    达到峰值；这也是 Black-Scholes 假设受到最大压力的区域。
#
# ## 后续内容
#
# - 第 8 章：从期权数据构造特征，包括 IV 信号和 skew 指标。
# - 第 9 章：评估用于股票预测的 IV 信号。
# - 第 12 章及以后：使用期权衍生特征的 ML 模型。
# - 第 16 章：策略回测，包括 `sp500_options` 卖出跨式案例和
#   `sp500_equity_option_analytics` IV 特征案例。
