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
# <a id="garch-volatility-features"></a>
#
# # GARCH 波动率特征
#
# **第 9 章 | 第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# 前一 Notebook 对收益均值拟合模型，发现几乎没有可预测的内容。方差则不同：大幅变动会成簇出现，因此
# 今天的变动幅度对明天的变动幅度包含大量信息。**GARCH** 专门对这种现象建模，每个交易时段生成一个值，
# 估计下一时段的预期波动率，恰好可以作为特征列。
#
# **学习目标**
#
# - 拟合波动率模型前，检验序列是否具有模型所假设的性质。
# - 解读两个 GARCH 参数各自决定的内容：新变动会对估计值产生多大影响，以及估计值会保留多久的历史信息。
# - 提取条件波动率作为特征列，并检验模型是否捕捉到了预期现象。
# - 扩展模型，使下跌对估计值的提升大于同幅上涨，并衡量是否值得增加相应参数。
# - 将估计值转成风险数字，并根据实际结果检验该数字。
#
# **书中对应内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics`，了解 ARCH-LM 检验和波动率聚集的图形特征；阅读 `07_arima_features`，
# 了解预测值与特征列的区别。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""GARCH 波动率特征：条件波动率、持久性与非对称性。"""

import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from arch import arch_model
from arch.univariate.base import DataScaleWarning
from IPython.display import display
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from ml4t.engineer.features.volatility import (
    ewma_volatility,
    garch_forecast,
    realized_volatility,
    volatility_of_volatility,
    volatility_percentile_rank,
)
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf

from case_studies.utils.temporal import garch11_conditional_volatility
from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0  # 设为 0 时读取面板内的全部标的
SEED = 42

# %% [markdown]
# <a id="returns-and-the-scale-they-are-measured-in"></a>
#
# ## 收益及其计量尺度
#
# 一个设定会影响下方多个数值，因此拟合前需要说明。`arch` 通过最大似然估计方差；以小数表示的日收益
# 方差约为百分之一，数值太小会使优化器处于病态区域并发出警告。将收益乘以 100，改用百分比表示，
# 即可消除这一问题，且不改变模型本身：两个关键参数都是比率，不会变化；常数项则按缩放因子的平方变化。
#
# 因此，本 Notebook 中所有收益均以**百分比**表示；模型估计出的波动率是每交易时段的标准差，以百分比
# 为单位。若显示年化数值，则乘以一年交易时段数的平方根。

# %%
RETURN_SCALE = 100  # 将收益换算为百分比，这是 `arch` 所适配的尺度
SESSIONS_PER_YEAR = 252
DEMONSTRATION_SYMBOL = "SPY"
MINIMUM_SESSIONS = 500

start, end = (datetime.strptime(value, "%Y-%m-%d").date() for value in (START_DATE, END_DATE))
etfs = (
    load_etfs()
    .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
    .sort("timestamp")
)

symbols = etfs["symbol"].unique().sort().to_list()
if MAX_SYMBOLS > 0:
    symbols = symbols[:MAX_SYMBOLS]


def symbol_returns(symbol: str) -> pd.Series | None:
    """返回单个标的的百分比对数收益；历史过短时返回 None。"""
    frame = (
        etfs.filter(pl.col("symbol") == symbol)
        .select(["timestamp", "close"])
        .with_columns(returns=pl.col("close").log().diff() * RETURN_SCALE)
        .drop_nulls()
    )
    if frame.height < MINIMUM_SESSIONS:
        return None
    series = frame.to_pandas().set_index("timestamp")["returns"]
    series.index = pd.DatetimeIndex(series.index)
    return series


returns = symbol_returns(DEMONSTRATION_SYMBOL)
assert returns is not None, f"{DEMONSTRATION_SYMBOL} has fewer than {MINIMUM_SESSIONS} sessions"

print(f"Panel: {len(symbols)} symbols over {START_DATE} to {END_DATE}")
print(
    f"{DEMONSTRATION_SYMBOL}: {len(returns):,} sessions, "
    f"{returns.index.min().date()} to {returns.index.max().date()}"
)
print(f"Daily return: mean {returns.mean():.4f} percent, standard deviation {returns.std():.4f}")

# %% [markdown]
# <a id="the-property-the-model-assumes"></a>
#
# ## 模型的前提假设
#
# 只有当序列方差随时间变化、且变化依赖于自身历史时，拟合 GARCH 才有意义。**ARCH-LM 检验**正是
# 用于检验这一点：将平方收益对其自身滞后项进行回归，再检验这些滞后项是否具有联合解释力。其原假设为
# 滞后项没有解释力；若拒绝原假设，说明近期变动幅度能够预测下一期变动幅度。
#
# 下方三个面板以三种方式呈现同一现象，值得在检验前先行查看：原始收益、收益平方，以及滚动标准差。

# %%
ROLLING_WINDOW = 21  # 滚动标准差使用的交易时段数：约一个月

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.to_numpy(), linewidth=0.4, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Percent")
ax.set_title("Daily log returns")

ax = axes[1]
ax.plot(returns.index, returns.to_numpy() ** 2, linewidth=0.4, color=COLORS["copper"])
ax.set_ylabel("Percent squared")
ax.set_title("Squared returns: the same series with the sign removed")

rolling = returns.rolling(ROLLING_WINDOW).std() * np.sqrt(SESSIONS_PER_YEAR)
ax = axes[2]
ax.fill_between(rolling.index, 0, rolling.to_numpy(), alpha=0.3, color=COLORS["blue"])
ax.plot(rolling.index, rolling.to_numpy(), linewidth=0.8, color=COLORS["blue"])
ax.axhline(rolling.median(), color=COLORS["negative"], linestyle="--", linewidth=0.7)
ax.annotate(
    "Median over the sample",
    xy=(0.005, rolling.median()),
    xycoords=("axes fraction", "data"),
    xytext=(0, 4),
    textcoords="offset points",
    fontsize=7,
    color=COLORS["negative"],
)
ax.set_ylabel("Percent, annualized")
ax.set_xlabel("Session")
ax.set_title(f"{ROLLING_WINDOW}-session rolling standard deviation")

fig.suptitle("Large moves arrive next to other large moves")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws daily log returns, whose "
    "amplitude visibly widens and narrows in blocks rather than staying constant. The "
    "middle draws the squared returns, where those blocks become tall spikes clustered in "
    "2011, 2018, 2020 and 2022. The bottom draws a rolling annualized standard deviation "
    "against its median, spending long stretches on one side of it at a time.",
)

# %%
arch_test = arch_lm_test(returns.dropna().to_numpy())
print(f"ARCH-LM statistic: {arch_test.test_statistic:.2f}")
print(f"P-value:           {arch_test.p_value:.2e}")
print(f"ARCH effects:      {arch_test.has_arch_effects}")

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# GARCH(1,1) 假设下一交易时段的方差是三项加权之和：一个常数、上一期变动幅度，以及上一期的方差估计值。
#
# $$\sigma^2_t = \omega + \alpha\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}$$
#
# 这两个权重定义了模型。$\alpha$ 表示新变动对估计值的影响程度；$\alpha$ 较大时，估计序列会更跳动。
# $\beta$ 表示昨天的估计值有多少延续至今天；$\beta$ 较大时，估计值更平滑，回落也更慢。两者之和为
# **持久性**。只有持久性小于 1，方差才具有长期均值；恰好等于 1 时，冲击不会衰减。
#
# 将递推展开后可见，该估计是过去平方收益的指数加权平均，衰减率由 $\beta$ 控制，并加上 $\omega$ 设定
# 的下限。这能帮助明确模型的能力边界：它可以追踪近期历史波动情况，但无法预测历史中尚未出现的现象。

# %%
garch = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")

omega, alpha, beta = (garch.params[name] for name in ("omega", "alpha[1]", "beta[1]"))
persistence = alpha + beta
half_life = np.log(0.5) / np.log(persistence)
long_run_volatility = np.sqrt(omega / (1 - persistence)) * np.sqrt(SESSIONS_PER_YEAR)

display(
    pd.DataFrame(
        [
            {
                "quantity": "omega, the constant",
                "value": omega,
                "what it sets": "the floor under the variance",
            },
            {
                "quantity": "alpha",
                "value": alpha,
                "what it sets": "how much a new move moves the estimate",
            },
            {
                "quantity": "beta",
                "value": beta,
                "what it sets": "how much of yesterday's estimate carries over",
            },
            {
                "quantity": "persistence, alpha + beta",
                "value": persistence,
                "what it sets": "how slowly a shock decays",
            },
            {
                "quantity": "half-life, sessions",
                "value": half_life,
                "what it sets": "when half a shock has decayed",
            },
            {
                "quantity": "long-run volatility, annualized percent",
                "value": long_run_volatility,
                "what it sets": "where the estimate returns to",
            },
        ]
    )
)

# %% [markdown]
# 将表格连起来读。持久性接近 1，使波动率估计有用，但也令其变化缓慢：表中的半衰期表示一个冲击需要
# 多少个交易时段才衰减一半，在此之前估计值仍会保留上次危机的影响。这是两个参数之间的权衡，与本章前面
# 各种滚动统计量所涉及的窗口长度权衡相同；区别在于此处的参数由数据估计，而非手动选择。

# %% [markdown]
# <a id="asymmetry"></a>
#
# ## 非对称性
#
# 上述模型对同幅度的上涨和下跌一视同仁，因为模型只包含 $\varepsilon^2$。但股票市场中二者并不相同：
# 同幅度下跌对后续波动率的提升大于上涨。**EGARCH** 通过对方差取对数并加入一项、读取上一期变动符号，
# 以允许这种非对称性；新增参数即非对称程度。

# %%
egarch = arch_model(returns, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal").fit(
    disp="off"
)

display(
    pd.DataFrame(
        [
            {
                "model": "GARCH(1,1)",
                "parameters": len(garch.params),
                "AIC": garch.aic,
                "BIC": garch.bic,
            },
            {
                "model": "EGARCH(1,1,1)",
                "parameters": len(egarch.params),
                "AIC": egarch.aic,
                "BIC": egarch.bic,
            },
        ]
    )
)
print(f"Asymmetry parameter: {egarch.params['gamma[1]']:+.4f}")
print("A negative value means a fall raises the volatility estimate more than a rise")

# %% [markdown]
# <a id="did-the-model-capture-what-it-was-fitted-to-capture"></a>
#
# ## 模型是否捕捉到了预期现象？
#
# 检验波动率模型时，要查看其**标准化残差**：各期收益除以模型赋予该期的波动率。若模型正确刻画了方差，
# 标准化残差的方差应为 1，且不再出现聚集；因此其平方值应无自相关。残差中剩余的特征即为模型遗漏的部分。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

annualize = np.sqrt(SESSIONS_PER_YEAR)
ax = axes[0, 0]
ax.plot(
    garch.conditional_volatility.index,
    garch.conditional_volatility.to_numpy() * annualize,
    linewidth=0.7,
    color=COLORS["blue"],
    label="GARCH",
)
ax.plot(
    egarch.conditional_volatility.index,
    egarch.conditional_volatility.to_numpy() * annualize,
    linewidth=0.7,
    color=COLORS["amber"],
    alpha=0.8,
    label="EGARCH",
)
ax.set_ylabel("Percent, annualized")
ax.set_title("The two conditional volatilities")
ax.legend(fontsize=7)

standardized = garch.std_resid.dropna()
ax = axes[0, 1]
ax.plot(standardized.index, standardized.to_numpy(), linewidth=0.3, color=COLORS["blue"])
for level in (-2, 0, 2):
    ax.axhline(level, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Standard deviations")
ax.set_title("Standardized residuals")

ax = axes[1, 0]
probplot(standardized, dist="norm", plot=ax)
ax.get_lines()[0].set(color=COLORS["blue"], markerfacecolor=COLORS["blue"], markersize=2)
ax.get_lines()[1].set_color(COLORS["negative"])
ax.set_title("Against a normal")
ax.set_xlabel("Normal quantile")
ax.set_ylabel("Sample quantile")

ax = axes[1, 1]
plot_acf(standardized**2, lags=40, zero=False, ax=ax)
ax.set_title("Squared residuals, ACF")
ax.set_xlabel("Lag, sessions")
ax.set_ylabel("Correlation")

fig.suptitle("The clustering is gone; the tails are not")
show_with_alt(
    fig,
    "Four panels. Top left overlays the GARCH and EGARCH annualized conditional volatility, "
    "which track each other closely and separate during the sharpest falls. Top right draws "
    "the standardized residuals against dashed lines at plus and minus two, with excursions "
    "well beyond them. Bottom left is a quantile plot of those residuals against a normal, "
    "bending well away from the line in the lower tail and only slightly above it in the "
    "upper. Bottom right is the autocorrelation of the "
    "squared residuals, whose bars sit close to zero at every lag.",
)

# %%
print(f"Standardized residuals: standard deviation {standardized.std():.4f}, target 1")
print(f"Excess kurtosis: {standardized.kurtosis():.3f}, target 0 for a normal")
beyond_three = float((standardized.abs() > 3).mean())
print(
    f"Beyond three standard deviations: {beyond_three:.2%}, against {2 * norm.sf(3):.2%} for a normal"
)

# %% [markdown]
# 三项检验中两项通过、一项未通过，这很常见，也是下一节内容重要的原因。平方残差已无自相关，模型要消除
# 的聚集特征已经消失。但残差仍明显偏离正态分布：超出三个标准差的频率远高于正态分布所允许的频率，
# 这正是分位数面板所显示的现象。
#
# 该结果反映了创新项所假设的**分布**，而不是方差模型。GARCH 对方差的建模正确，但对分布形态的设定
# 有误。可将创新项分布换成尾部更厚的形式，通常选择 Student-t；这对下一节的风险计算尤为重要。

# %% [markdown]
# <a id="from-a-volatility-estimate-to-a-risk-number"></a>
#
# ## 将波动率估计转化为风险数值
#
# 给定置信水平时，**风险价值**（VaR）表示仅以剩余概率才会超出的损失。在正态分布假设下，它等于预测
# 均值加上预测波动率乘以对应分位数；有了波动率估计后，计算只需一行。
#
# 这也是最容易受到上一节所发现的肥尾影响的计算，因此验证不能只报告 VaR 数值。下方对样本中的每个
# 交易时段应用相同规则，并使用该时段自身的条件波动率，再将实际超越次数与置信水平所承诺的比例比较。

# %%
CONFIDENCE_LEVELS = [0.95, 0.99]

conditional = garch.conditional_volatility
mean_return = garch.params["mu"]

# 历史超越次数使用各交易时段自身的条件波动率。风险系统今天使用的数值则是下一交易时段的预测值，这是
# 不同的量：最后一个条件值估计的是已经结束的交易时段。
next_session = garch.forecast(horizon=1, reindex=False)
forecast_mean = float(next_session.mean.iloc[-1, 0])
forecast_volatility = float(np.sqrt(next_session.variance.iloc[-1, 0]))

backtest = pd.DataFrame(
    [
        {
            "confidence": level,
            "promised exceedance rate": 1 - level,
            "observed exceedance rate": float(
                (
                    returns.loc[conditional.index] < mean_return + conditional * norm.ppf(1 - level)
                ).mean()
            ),
            "next-session value at risk, percent": forecast_mean
            + forecast_volatility * norm.ppf(1 - level),
        }
        for level in CONFIDENCE_LEVELS
    ]
)
display(backtest)
print(f"Conditional volatility of the session just ended: {conditional.iloc[-1]:.4f} percent")
print(f"One-step forecast for the next session:           {forecast_volatility:.4f} percent")

# %% [markdown]
# 实际超越率高于两个置信水平各自承诺的比例，而且置信水平越高，差距越大。这正是正态分布假设用于
# 肥尾序列时的结果：越是计算尾部损失，低估就越严重。问题不在波动率模型，更换创新项分布、而非方差
# 方程，才能弥补这一差距。
#
# 最后一列是风险系统今天会使用的数值。与相邻列一起解读可见，历史上实际超过该损失水平的频率高于其
# 标注的频率。

# %% [markdown]
# <a id="the-same-estimate-as-a-column-across-the-panel"></a>
#
# ## 将同一波动率估计用作面板特征列
#
# `arch` 用于拟合模型。要在整个面板上构造特征，需了解以下两种实现方式。
#
# `case_studies.utils.temporal.garch11_conditional_volatility` 使用给定参数向前运行递推过程，适用于
# walk-forward 特征：先在训练数据块上拟合，再滤波处理后续数据，确保后续收益不进入较早的估计值。它是
# `07_arima_features` 中 ARIMA 滤波器对应的波动率版本。
#
# `ml4t.engineer.features.volatility` 提供了在 `with_columns` 调用中计算波动率特征的 Polars 表达式。
# 其中有两点会决定这些特征列是否有实际意义，但调用本身看不出这些设定。
#
# **每个表达式都要求输入价格列或收益列之一，并自行计算另一种类型。** `realized_volatility` 和
# `garch_forecast` 接收收益；`ewma_volatility`、`volatility_of_volatility` 和
# `volatility_percentile_rank` 接收价格，并在内部做差分。若将收益序列传给要求价格的表达式，依然会
# 生成一个特征列：表达式会先对收益做差分再继续计算，结果是一个跨零序列的百分比变化。该数值看起来
# 像波动率排名，但实际上并非如此。
#
# **参数有默认值，但默认值并不等于针对该标的拟合出的参数。** `garch_forecast` 使用 $\omega$，
# 默认值为固定小数；由于 $\omega$ 的单位为收益的平方，直接使用默认值会让特征水平取决于一个与数据无关
# 的数值。下方将传入实际拟合得到的参数。

# %%
TRAIN_FRACTION = 0.7

split = int(len(returns) * TRAIN_FRACTION)
train_returns = returns.iloc[:split]
train_fit = arch_model(train_returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
    disp="off"
)

filtered = garch11_conditional_volatility(
    returns.to_numpy(),
    mu=train_fit.params["mu"],
    omega=train_fit.params["omega"],
    alpha=train_fit.params["alpha[1]"],
    beta=train_fit.params["beta[1]"],
    backcast=float(np.mean(train_returns.to_numpy() ** 2)),
)

walk_forward = pd.Series(filtered, index=returns.index)
print(f"Fitted on {split:,} sessions, filtered across all {len(returns):,}")
print(
    "Correlation with the whole-sample fit over the held-out block: "
    f"{np.corrcoef(walk_forward.iloc[split:], conditional.iloc[split:])[0, 1]:.4f}"
)

# %% [markdown]
# 两种结果在留出数据块上高度一致，这正是支持滤波版本的证据，而非反对理由。递推结果主要由读取的数据
# 决定，而非参数本身，因此重新拟合带来的收益有限；滤波版本的优势在于没有任何估计依赖尚未发生的收益。
# 该项核验成本低，且这是能够取得这一保证的唯一方式。

# %%
EWMA_SPAN = 120
PERCENTILE_WINDOW = 60  # 用于计算百分位排名的波动率窗口交易时段数
PERCENTILE_LOOKBACK = 252  # 百分位排名的回看交易时段数，即表达式的默认值

features = (
    etfs.filter(pl.col("symbol") == DEMONSTRATION_SYMBOL)
    .select(["timestamp", "close"])
    .with_columns(returns=pl.col("close").log().diff() * RETURN_SCALE)
    .drop_nulls()
    .with_columns(
        realized=realized_volatility("returns", period=ROLLING_WINDOW),
        ewma=ewma_volatility("close", span=EWMA_SPAN),
        garch=garch_forecast("returns", horizon=1, omega=omega, alpha=alpha, beta=beta),
        vol_of_vol=volatility_of_volatility("close", vol_period=ROLLING_WINDOW),
        percentile=volatility_percentile_rank(
            "close", period=PERCENTILE_WINDOW, lookback=PERCENTILE_LOOKBACK
        ),
    )
)
display(features.select(["timestamp", "realized", "garch", "vol_of_vol", "percentile"]).tail(5))

# %%
frame = features.to_pandas().set_index("timestamp")

fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(
    frame.index,
    frame["garch"] * annualize,
    linewidth=0.6,
    color=COLORS["recede"],
    label="GARCH",
)
ax.plot(
    frame.index,
    frame["realized"],
    linewidth=0.9,
    color=COLORS["blue"],
    label=f"Realized, {ROLLING_WINDOW} sessions",
)
ax.plot(
    frame.index,
    frame["ewma"] * annualize * RETURN_SCALE,
    linewidth=0.7,
    color=COLORS["amber"],
    label=f"EWMA, span {EWMA_SPAN}",
)
ax.set_ylabel("Percent, annualized")
ax.set_title("Three estimates of the same quantity")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(frame.index, frame["vol_of_vol"], linewidth=0.7, color=COLORS["copper"])
ax.set_ylabel("Ratio")
ax.set_title("How unstable the volatility estimate itself is")

ax = axes[2]
ax.fill_between(frame.index, 0, frame["percentile"], alpha=0.4, color=COLORS["blue"])
ax.set_ylim(0, 100)
ax.set_ylabel("Percentile")
ax.set_xlabel("Session")
ax.set_title(f"{PERCENTILE_WINDOW}-session volatility ranked over {PERCENTILE_LOOKBACK}")

fig.suptitle("One quantity, three estimators, and two ways of conditioning on it")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top overlays a GARCH, a realized and an "
    "exponentially weighted volatility estimate: all three rise and fall together, the "
    "GARCH one updates daily and is the most jagged, the realized one is smoothed over its "
    "own window, and the exponentially weighted one is the smoothest and comes down from a "
    "spike most slowly. The middle shows the volatility of volatility, which spikes often "
    "and reaches its highest points on dates the top panel does not. The bottom is a "
    "filled percentile rank, blank for the first year while its ranking window fills and "
    "then cycling between zero and one hundred, reaching both ends repeatedly.",
)

# %% [markdown]
# 上方面板有两点值得注意。三个估计方法都能识别高波动时期，但对波动何时回落的响应速度不同：GARCH
# 每个交易时段更新一次；已实现波动率是其窗口内的平均值；跨度较长的指数加权波动率则需要数月才能从峰值
# 回落。哪种更合适，取决于决策需要多快作出反应。
#
# 底部面板中的百分位排名才是值得关注的特征。其他序列都是年化百分比，在样本期内变化超过一个数量级，
# 因此模型需要自行学习什么水平算高。排名则有界，在 2012 年和 2020 年含义相同，并能回答条件特征通常
# 需要回答的问题：当前状态对该资产而言是否异常。

# %% [markdown]
# <a id="across-the-panel"></a>
#
# ## 面板整体表现
#
# 单个标的只能得到一个持久性数值。对整个面板拟合可以得到分布；该分布能说明 SPY 的数值是股票收益的
# 普遍特征，还是 SPY 这一标的的个例。

# %%
panel_rows = []
for symbol in symbols:
    series = symbol_returns(symbol)
    if series is None:
        panel_rows.append({"symbol": symbol, "status": "too short"})
        continue
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always", DataScaleWarning)
        try:
            fit = arch_model(series, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
                disp="off", show_warning=False
            )
        except (ValueError, np.linalg.LinAlgError) as failure:
            panel_rows.append({"symbol": symbol, "status": type(failure).__name__})
            continue
    panel_rows.append(
        {
            "symbol": symbol,
            "status": "fitted",
            "alpha": fit.params["alpha[1]"],
            "beta": fit.params["beta[1]"],
            "persistence": fit.params["alpha[1]"] + fit.params["beta[1]"],
            "rescaled": any(issubclass(entry.category, DataScaleWarning) for entry in raised),
        }
    )

panel = pd.DataFrame(panel_rows)
fitted_panel = panel[panel["status"] == "fitted"]

print(f"Symbols fitted: {len(fitted_panel)} of {len(panel)}")
print(
    "Persistence across the panel: "
    f"median {fitted_panel['persistence'].median():.4f}, "
    f"range {fitted_panel['persistence'].min():.4f} to {fitted_panel['persistence'].max():.4f}"
)
print(f"Fits above 0.99: {(fitted_panel['persistence'] > 0.99).sum()}")
print(
    f"Fits at or above 1, where the variance has no long-run average: {(fitted_panel['persistence'] >= 1.0).sum()}"
)
print(f"Symbols whose returns `arch` considered badly scaled: {fitted_panel['rescaled'].sum()}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(fitted_panel["persistence"], bins=30, color=COLORS["blue"])
ax.axvline(1.0, color=COLORS["negative"], linestyle="--", linewidth=0.8)
ax.annotate(
    "One: a shock that never decays",
    xy=(1.0, 0.98),
    xycoords=("data", "axes fraction"),
    xytext=(-4, 0),
    textcoords="offset points",
    ha="right",
    va="top",
    fontsize=7,
    color=COLORS["negative"],
)
ax.set_xlabel("Persistence, alpha plus beta")
ax.set_ylabel("Symbols")
ax.set_title("Volatility persistence clusters just below one, and one fit reaches it")
show_with_alt(
    fig,
    "A histogram of the persistence parameter across every fitted symbol in the panel, with "
    "a dashed line at one. The mass sits in a narrow band just below the line, with a short "
    "tail reaching down, a single symbol in the bin that touches the line, and nothing "
    "past it.",
)

# %% [markdown]
# 持久性集中在略低于 1 的区间，这说明它通常不值得作为横截面特征使用：各标的的数值几乎相同，作为特征列
# 几乎不能区分标的。真正随标的和时间变化的是条件波动率的*水平*，应保留该特征列。
#
# 持久性恰好等于 1 是另一种情况，而面板中确实出现了这一边界。需准确说明此时失效的性质，其范围比
# 表面看起来更窄。无论持久性取何值，条件方差递推都定义良好：给定初始值后，每个交易时段都可计算一个
# 数值，且任何有限步数 $h$ 的预测值都是有限的。$\omega/(1-\alpha-\beta)$ 表示预测期限增长时预测值
# 趋近的极限，而只有持久性小于 1 时该极限才存在。当持久性恰好为 1，期望预测会持续增长而不会收敛，
# 因为每一步都加上 $\omega$，却没有因素使其回落。
#
# 因此，拟合值落在该边界，并不会使条件波动率列或一步预测失效。失效的是所有关于长期水平的陈述，包括
# 本 Notebook 中的长期波动率估计和半衰期，以及任何足够长、依赖均值回复机制的预测。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 含义 | 时点保证成立的范围 |
# |---|---|---|
# | 滤波后的条件波动率 | 用训练数据块拟合的参数向前递推 | 仅在留出数据块内成立 |
# | 标准化残差 | 收益除以该时段对应的估计值 | 在生成分母估计的时点之后成立 |
# | 波动率百分位排名 | 当前估计值在后向窗口中的位置 | 全期成立 |
# | 波动率的波动率 | 估计值本身的不稳定程度 | 全期成立 |
# | 持久性 | 每个标的各一个拟合参数，并非逐时段特征列 | 仅在拟合数据块之后成立 |
#
# 应重点查看右侧一列，因为“因果性”取决于某个值在时间上的位置，而非产生该值的计算方式。滤波序列只在
# 参数先于该序列估计的时段内具有时点保证，即训练切分后的数据块；在训练数据块内，这些数值所用的参数
# 也部分由自身估计。此前绘制的标准化残差来自全样本拟合，只是诊断量而非特征；面板持久性也是按每个
# 标的的完整历史估计，具有相同的描述性属性。下方单元格标出滤波序列中具有时点保证的部分。

# %%
held_out = np.zeros(len(returns), dtype=bool)
held_out[split:] = True
print(f"Filtered sessions with the timing guarantee: {held_out.sum():,} of {len(returns):,}")
print(f"Their conditional volatility: mean {walk_forward[held_out].mean():.4f} percent per session")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **收益序列中可预测的部分是波动率。** GARCH 拟合是将波动率转为逐时段数值的常用方法；前一
#    Notebook 的结果显示，收益均值并不具备这种可预测性。
# 2. **模型由两个参数定义。** 它们分别决定新变动对估计值的影响程度，以及旧估计值有多少延续至下一期。
#    二者之和决定冲击衰减所需时间；对几乎所有流动性较高的资产，该值都略小于 1。
# 3. **检查标准化残差，并预期会得到两种不同结论。** 聚集消失说明方差模型有效；尾部仍然较厚，说明
#    创新项分布设定有误，需要另外修正。
# 4. **风险数值是一项可以通过统计检验的主张。** 每个时段都应用 VaR 规则，再统计实际超越次数，即可
#    进行检验。在正态分布假设应用于肥尾数据时，实际超越次数会偏高。
# 5. **特征应采用滤波方式生成，而非原位拟合。** 在训练数据块上估计参数，再向前运行递推过程，可得到
#    一列不受后续收益影响的特征；本例中它与样本内版本仍高度一致。
#
# **已知局限。** 所有拟合都假设创新项服从正态分布，而残差诊断拒绝这一假设；改用 Student-t 拟合会
# 改变 VaR 数值，其他结果变化不大。全样本拟合的超越次数仍是样本内结果。面板中各标的持仓范围高度重叠，
# 因此持久性分布中的一百个标的并非一百次独立抽样。此外，本 Notebook 只进行一步预测；预测期限更长时，
# 方差向长期水平的均值回复效应会逐渐占主导。
#
# **前一篇**：`07_arima_features`，对收益均值建模。
# **下一篇**：阅读 `09_har_rough_volatility`，了解能够描述单一衰减率无法表达的长记忆波动率模型。
