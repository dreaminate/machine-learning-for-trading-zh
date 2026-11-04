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
# <a id="visual-diagnostics-and-stationarity-testing"></a>
#
# # 可视化诊断与平稳性检验
#
# **第 9 章 | 第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 对序列建模前，必须先了解它的特性。本 Notebook 依次介绍用于判断价格序列属于哪类
# 时间序列对象的诊断方法：先观察序列图形，检验统计特性是否稳定，再衡量今天的信息
# 对明天的预测能力，最后将这些检验结果转成随样本窗口前移而重新计算的特征。
#
# **学习目标**
#
# - 阅读价格序列的四面板诊断图，并判断各面板支持或排除哪些特征：趋势、波动率聚集，
#   或比正态分布更厚的尾部。
# - 运行两个原假设方向相反的检验并结合结果，判断序列能否直接用于建模。
# - 衡量序列的过去能否预测其未来，以及序列*平方值*的过去能否预测未来变动的幅度。
# - 在滚动窗口上重新计算这些检验，使“该序列的统计性质是否稳定”成为一个随时间变化的
#   特征列，而不是整个样本只有一个答案。
#
# **书中对应内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **前置条件**
#
# 无。这是第 9 章的起点。根据这些诊断结果进行的变换见 `02_structural_breaks` 和
# `03_fractional_differencing`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""可视化诊断与平稳性检验：诊断流程。"""

import warnings
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.distribution import analyze_distribution
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from ml4t.diagnostic.logging import LogLevel, configure_logging
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from data import load_etfs, load_macro
from utils.style import COLORS, FIGSIZE, show_with_alt

# KPSS 的 p 值根据已发表的表格查得。统计量超出该表格范围时，每次调用都会触发此警告。
# 检验返回的 p 值已经反映了这一饱和边界，下文也会据此解读，因此仅按警告名称屏蔽此项。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)
# 导入 ml4t.diagnostic 会安装 INFO 级别的日志处理器；这里将日志限制为结果输出。
configure_logging(LogLevel.WARNING)

# %% tags=["parameters"]
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
ROLLING_WINDOW = 252
ROLLING_STEP = 5

# %% [markdown]
# <a id="the-two-series-and-why-these-two"></a>
#
# ## 两条序列及其选择原因
#
# 诊断需要一条有趋势和一条无趋势的序列，以便观察检验能否区分两者。跟踪 S&P 500 的
# 交易所交易基金 SPY 是前者：其价格在过去二十年持续上行，因此某一年的平均水平对
# 下一年的平均水平说明不多。芝加哥期权交易所波动率指数（VIX）是后者：它衡量期权市场
# 对近期波动率的预期，在危机期间会急剧上升，之后回落至十几左右，因此长期均值可供模型使用。
#
# `START_DATE` 和 `END_DATE` 规定了本 Notebook 中每项检验可读取的交易时段范围。ETF 面板中
# SPY 的历史数据始于 2006 年，因此设定的开始日期只会约束 VIX 序列；两者使用不同样本进行检验。
# 下表分别列出每条序列的覆盖区间，每项检验结果也会注明对应的观测数。

# %%
etfs = load_etfs(symbols=["SPY"])
spy = etfs.select(["timestamp", "close"]).rename({"close": "value"}).sort("timestamp")

macro = load_macro()
vix = (
    macro.select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "value"}).sort("timestamp")
)

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")
spy = spy.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))
vix = vix.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))

spy = spy.with_columns(returns=pl.col("value").pct_change() * 100).drop_nulls()

spy_pd = spy.to_pandas().set_index("timestamp")
vix_pd = vix.to_pandas().set_index("timestamp")
returns = spy_pd["returns"]

# %%
coverage = pd.DataFrame(
    [
        {
            "series": name,
            "unit": unit,
            "observations": len(series),
            "first session": series.index.min().date(),
            "last session": series.index.max().date(),
        }
        for name, unit, series in [
            ("SPY close", "US dollars", spy_pd["value"]),
            ("SPY daily return", "percent", returns),
            ("VIX level", "annualized percent", vix_pd["value"]),
        ]
    ]
)
display(coverage)

# %% [markdown]
# <a id="four-panels-before-any-test"></a>
#
# ## 检验前先看四个面板
#
# 下方每项正式检验，都是为回答这四个面板提出的问题。价格面板显示价格水平是否游走；
# 收益面板显示大幅变动是否成簇出现，而非彼此独立；VIX 面板显示序列是否反复回到同一区间；
# 直方图则展示收益分布与同均值、同标准差正态分布曲线之间的差异。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

ax = axes[0, 0]
ax.plot(spy_pd.index, spy_pd["value"].values, linewidth=0.8)
ax.set_title("SPY close")
ax.set_ylabel("US dollars")

ax = axes[0, 1]
ax.plot(returns.index, returns.values, linewidth=0.5, alpha=0.8)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_title("SPY daily return")
ax.set_ylabel("Percent")

ax = axes[1, 0]
ax.plot(vix_pd.index, vix_pd["value"].values, linewidth=0.8, color=COLORS["amber"])
ax.set_title("VIX level")
ax.set_ylabel("Annualized percent")

ax = axes[1, 1]
ax.hist(returns.values, bins=100, density=True, alpha=0.7, edgecolor="white")
grid = np.linspace(returns.min(), returns.max(), 200)
ax.plot(
    grid,
    norm.pdf(grid, returns.mean(), returns.std()),
    color=COLORS["copper"],
    linewidth=2,
    label="Fitted normal",
)
ax.set_title("Daily return distribution")
ax.set_xlabel("Percent")
ax.set_ylabel("Density")
ax.legend(fontsize=7)

fig.suptitle("Prices wander, returns cluster, and the tails are too heavy for a normal")
show_with_alt(
    fig,
    "Four panels. Top left: the SPY closing price drifts upward with deep drawdowns. "
    "Top right: daily returns oscillate around zero with visible bursts of large moves. "
    "Bottom left: the VIX spikes and returns to the teens. Bottom right: a histogram of "
    "daily returns is more peaked than the fitted normal curve and has heavier tails.",
)

# %% [markdown]
# <a id="stationarity-two-tests-opposite-nulls"></a>
#
# ## 平稳性：两个原假设相反的检验
#
# 如果序列的统计特性不随样本区间而变，就称其为**平稳序列**：前半段和后半段的均值、方差
# 和自相关相同。若此条件成立，在一个时期拟合的模型才可能适用于另一个时期，因此首先要检验平稳性。
#
# 价格序列需要特别检验是否存在**单位根**：今天的数值等于昨天的数值加上一个永不衰减的冲击，
# 因此其水平没有可回归的长期均值，冲击会不断累积。随机游走是典型例子。
#
# 这两个检验的原假设不同，因此要结合使用。检验只能提供反对其原假设的证据：
#
# | 检验 | 原假设 | 拒绝原假设意味着 |
# |:--|:--|:--|
# | Augmented Dickey-Fuller (ADF) | 序列存在单位根 | 序列不存在单位根 |
# | Kwiatkowski-Phillips-Schmidt-Shin (KPSS) | 序列围绕一个常数水平平稳 | 序列水平不是常数 |
#
# 结合两个检验，可以区分单独使用任意一项时仍无法判断的情形：
#
# | ADF | KPSS | 解读 |
# |:--|:--|:--|
# | 拒绝 | 不拒绝 | 平稳；两个检验结论一致 |
# | 不拒绝 | 拒绝 | 存在单位根；两个检验结论一致 |
# | 拒绝 | 拒绝 | 两个检验不一致；变换前先诊断 |
# | 不拒绝 | 不拒绝 | 当前样本无法确定 |
#
# 两个检验均按通常采用的 5% 显著性水平解读。
#
# 第三行需要特别谨慎。本例中，两个检验均包含常数项、不包含趋势项，因此同时拒绝两个原假设
# 本身并不能证明存在趋势；这只表示两个检验指向不同结论，可能由三种情况造成。序列可能围绕
# 确定性趋势平稳，但两个检验设定均未包含趋势项；此时在两项检验中加入趋势项重新拟合即可判断。
# 序列也可能存在结构突变，导致水平发生变化但没有趋势；`02_structural_breaks` 会定位这种突变。
# 另一种可能是，序列持久性很强但不存在单位根，导致两个检验在该样本中的实际尺寸偏离名义尺寸。
# 应先诊断原因，再进行任何变换。


# %%
def run_stationarity_tests(series: pd.Series, name: str) -> dict:
    """对单条序列运行 ADF 和 KPSS，并将结果合并解读。"""
    series = series.dropna()

    adf_stat, adf_pval, _lags, nobs, _crit, _icbest = adfuller(series, autolag="AIC")
    kpss_stat, kpss_pval, _kpss_lags, _kpss_crit = kpss(series, regression="c", nlags="auto")

    adf_rejects = adf_pval < 0.05
    kpss_rejects = kpss_pval < 0.05
    if adf_rejects and not kpss_rejects:
        reading = "stationary (both agree)"
    elif not adf_rejects and kpss_rejects:
        reading = "unit root (both agree)"
    elif adf_rejects and kpss_rejects:
        reading = "the two tests disagree"
    else:
        reading = "sample does not settle it"

    return {
        "series": name,
        "nobs": nobs,
        "adf_stat": round(adf_stat, 4),
        "adf_pval": round(adf_pval, 4),
        "kpss_stat": round(kpss_stat, 4),
        "kpss_pval": round(kpss_pval, 4),
        "reading": reading,
    }


stationarity = pd.DataFrame(
    [
        run_stationarity_tests(spy_pd["value"], "SPY close"),
        run_stationarity_tests(returns, "SPY daily return"),
        run_stationarity_tests(vix_pd["value"], "VIX level"),
    ]
)
display(stationarity)

# %% [markdown]
# 关于此表有两点是检验本身的性质，而非这些序列的特性；每次解读时都应留意。
#
# KPSS 的 p 值由已发表的表格插值得到，该表格范围为 1% 至 10%；超出任一边界的统计量都会
# 返回边界值。KPSS p 值恰好显示为 1%，表示“不高于 1%”；恰好显示为 10%，表示“不低于 10%”。
# 两者都不能衡量统计量超出边界的具体程度。
#
# `nobs` 并非序列长度。ADF 会用差分后的序列回归其滞后项，而 `autolag="AIC"` 会选择滞后阶数；
# 每个滞后阶都会减少一个观测，因此表中报告的是回归后剩余的观测数。

# %% [markdown]
# <a id="the-same-decision-from-the-library"></a>
#
# ### 使用程序库得到同样的判断
#
# 手动完成一次这项判断很有价值：上方的判断矩阵概括了检验的核心内容，逐项读取能帮助理解两种
# 检验各自能排除什么。此后，调用一次 `analyze_stationarity` 即可完成相同工作。该函数还增加
# Phillips-Perron 检验。它与 ADF 一样，以单位根为原假设，但使用不同方法校正残差的自相关和
# 异方差；并将三种检验结果汇总为一致性标签和一致性评分。

# %%
consensus_rows = []
for name, series in [
    ("SPY close", spy_pd["value"]),
    ("SPY daily return", returns),
    ("VIX level", vix_pd["value"]),
]:
    result = analyze_stationarity(series.dropna().to_numpy())
    consensus_rows.append(
        {
            "series": name,
            "tests run": result.n_tests_run,
            "consensus": result.consensus,
            "agreement": round(result.agreement_score, 2),
        }
    )

display(pd.DataFrame(consensus_rows))

# %% [markdown]
# 一致性标签根据投票结果生成：三项检验一致时为 `strong_`，其中两项一致时为 `likely_`，
# 投票平分时为 `inconclusive`。一致性评分是支持多数结论的检验所占比例。三项检验全票一致时
# 评分为 1；一项检验不同意时，评分为三分之二。由于三项检验总会有至少两项构成多数，该评分
# 不会低于三分之二。
#
# 两张表对同一序列给出不同结论时，它们采用了不同方式统计同一组投票，并非测量不同内容。联合
# 判断矩阵会保留不一致结果，供后续诊断；一致性标签则没有“不一致”这一类别，只报告多数结论。
# 标签使用更方便，但信息较少，因此应与上方 `stationarity` 表中的各项检验统计量一起阅读，
# 而不是用它取代这些统计量。

# %% [markdown]
# <a id="autocorrelation-what-the-past-says-about-the-future"></a>
#
# ## 自相关：过去对未来的预测信息
#
# 滞后 $k$ 阶的**自相关函数**（ACF），是序列与其向后移动 $k$ 个时期版本之间的相关性。它回答：
# “如果知道 $k$ 天前的数值，对今天的数值能缩小多少不确定性？”**偏**自相关函数（PACF）提出
# 相同问题，但会控制中间各阶滞后项，从而把对滞后 $k$ 阶的直接依赖与通过滞后 $1$ 至 $k-1$
# 阶传递的依赖区分开来。
#
# 阅读由两张图组成的**自相关图**时，以下三种模式最有参考价值：
#
# - 自相关缓慢衰减，并在多个滞后阶中保持为正，说明序列水平可能游走；这正是 ADF 检验要识别的单位根。
# - PACF 在滞后 $p$ 阶后骤降至零，说明可能存在 $p$ 阶自回归过程：数值取决于自身最近 $p$ 期的取值。
# - ACF 在滞后 $q$ 阶后骤降至零，说明可能存在 $q$ 阶移动平均过程：数值取决于最近 $q$ 个冲击。
#
# 每张图中的阴影区域表示在 5% 显著性水平下无法将自相关与零区分开的范围，因此落在其中的柱子
# 不构成存在依赖关系的证据。


# %%
def plot_correlogram(series: pd.Series, claim: str, lags: int = 40):
    """绘制四面板自相关图：序列及滚动均值、Q-Q 图、ACF 和 PACF。"""
    series = series.dropna()
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])

    ax = axes[0, 0]
    ax.plot(series.index, series.values, linewidth=0.5, alpha=0.45, label="Daily")
    ax.plot(
        series.index,
        series.rolling(21).mean().values,
        linewidth=1.5,
        color=COLORS["copper"],
        label="21-session mean",
    )
    ax.set_title("Series and its rolling mean")
    ax.set_ylabel("Percent")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    probplot(series, dist="norm", plot=ax)
    ax.get_lines()[0].set(color=COLORS["blue"], markerfacecolor=COLORS["blue"], markersize=3)
    ax.get_lines()[1].set_color(COLORS["negative"])
    ax.set_title("Quantiles against a normal")
    ax.set_xlabel("Normal quantile")
    ax.set_ylabel("Sample quantile (percent)")

    plot_acf(series, lags=lags, zero=False, ax=axes[1, 0])
    axes[1, 0].set_title("ACF")

    plot_pacf(series, lags=lags, zero=False, ax=axes[1, 1], method="ywm")
    axes[1, 1].set_title("PACF")

    # 两个面板回答同一问题，需要相互对照，因此使用两者中出现的最大相关系数设置共同色阶上限。
    largest = max(
        np.abs(acf(series, nlags=lags)[1:]).max(),
        np.abs(pacf(series, nlags=lags, method="ywm")[1:]).max(),
    )
    for ax in axes[1]:
        ax.set_ylim(-1.4 * largest, 1.4 * largest)
        ax.set_xlabel("Lag (sessions)")
        ax.set_ylabel("Correlation")

    fig.suptitle(claim)
    return fig


fig = plot_correlogram(returns, "Small autocorrelations, heavy tails: daily equity returns")
show_with_alt(
    fig,
    "Four panels for SPY daily returns. Upper left: the daily series with a 21-session "
    "rolling mean that stays close to zero. Upper right: a quantile-quantile plot against "
    "the normal that bends away from the reference line at both ends. Lower left and "
    "right: the ACF and PACF, whose bars sit near zero at every lag with a handful "
    "reaching just past the confidence band.",
)

# %% [markdown]
# 滚动均值面板表明收益水平没有游走：它始终接近零，这正是平稳序列的表现。分位数图的两端均
# 偏离参考线，意味着两个方向上观测到的最大变动，都远大于具有相同标准差的正态分布所能产生
# 的变动。ACF 和 PACF 柱在每个滞后阶都接近零，说明单个滞后阶对下一期收益的预测信息有限；
# 这些小值整体上能否与零区分，将由下方的 Ljung-Box 检验判断。

# %% [markdown]
# <a id="order-suggestion-from-the-library"></a>
#
# ### 由程序库建议模型阶数
#
# `analyze_autocorrelation` 根据相同的 ACF 和 PACF 模式，建议自相关图所暗示的 ARIMA 阶数；
# `07_arima_features` 将以该阶数作为起点进行拟合。

# %%
acf_result = analyze_autocorrelation(returns.dropna().to_numpy())
print(f"Suggested ARIMA order (p, d, q): {acf_result.suggested_arima_order}")

# %% [markdown]
# <a id="ljung-box-are-the-autocorrelations-jointly-zero"></a>
#
# ## Ljung-Box：自相关是否联合为零？
#
# 将单个 ACF 柱与置信区间对照，一次只能检验一个滞后阶；检验四十个滞后阶时，部分柱子可能只是
# 偶然越过置信区间。**Ljung-Box** 检验将前 $m$ 阶自相关合并为一个统计量并进行联合检验，
# 因而能够回答自相关图提出的问题，而无需进行四十次独立检验。
#
# 检验四种期限，覆盖日频策略通常关心的范围：一周、两周、一个月和两个月的交易时段。
#
# 随后对**收益平方值**重复检验。平方会去掉符号、保留幅度，因此平方收益存在自相关，意味着
# 大幅变动之后往往还会出现大幅变动，而不论涨跌方向。这就是波动率聚集，也是 `08_garch_volatility`
# 中 GARCH 模型要描述的现象。

# %%
LJUNG_BOX_LAGS = [5, 10, 20, 40]

lb_returns = acorr_ljungbox(returns, lags=LJUNG_BOX_LAGS, return_df=True)
print(
    "Returns:",
    "autocorrelation detected"
    if (lb_returns["lb_pvalue"] < 0.05).any()
    else "no autocorrelation detected",
)
display(lb_returns)

lb_squared = acorr_ljungbox(returns**2, lags=LJUNG_BOX_LAGS, return_df=True)
print(
    "Squared returns:",
    "autocorrelation detected"
    if (lb_squared["lb_pvalue"] < 0.05).any()
    else "no autocorrelation detected",
)
display(lb_squared)

# %% [markdown]
# 两项结果回答不同问题，应分别解读。原始收益检验拒绝原假设，表示下一次变动的方向与最近几期
# 并非完全独立；但它无法说明依赖程度有多大。在如此长的样本中，非常小的自相关也足以导致拒绝。
# 平方收益检验拒绝原假设，则表示下一次变动的*幅度*可由近期变动幅度预测，而波动率模型就是
# 用来刻画这种依赖的。

# %% [markdown]
# <a id="turning-the-tests-into-features"></a>
#
# ## 将检验结果转化为特征
#
# 平稳性并非序列的固定属性；如果只对整个样本进行一次检验，就会忽略它随时间变化的情况。在前移
# 的窗口上重新拟合这两个检验，可将各自的结果转换为特征列：序列经过多年检验后不再平稳，正是
# 模型需要捕捉的变化；同样的方法也能在价差停止均值回复之前，检测协整关系何时开始减弱。
#
# `ROLLING_WINDOW` 设置每项检验读取的交易时段数。取值 252 时约为一个交易年，既能让两项检验
# 保持足够的检验力，又能在几季度长度的市场状态变化中及时反映，而不是把变化平均掉。
# `ROLLING_STEP` 设置重新拟合检验的频率：设为 5 个交易时段时，即每周一次，与每周调仓模型
# 更新特征的频率一致。
#
# 每个窗口都在结果所标时间戳之前的一个交易时段结束，因此标记在某日的数值仅依赖上一交易日
# 收盘前已获得的数据，可作为该日特征而不产生前视偏差。临界值取自各检验的实际输出，不手动
# 写入固定值，因为它们都取决于样本量，ADF 的临界值还取决于 `autolag` 选出的滞后阶数。

# %%
rolling_rows = []
skipped = 0

for end in range(ROLLING_WINDOW, len(returns), ROLLING_STEP):
    window = returns.iloc[end - ROLLING_WINDOW : end]
    try:
        adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(window, autolag="AIC")
        kpss_stat, kpss_pval, _, kpss_crit = kpss(window, regression="c", nlags="auto")
    except ValueError:
        skipped += 1
        continue
    rolling_rows.append(
        {
            "timestamp": returns.index[end],
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pval,
            "adf_critical_5pct": adf_crit["5%"],
            "kpss_statistic": kpss_stat,
            "kpss_pvalue": kpss_pval,
            "kpss_critical_5pct": kpss_crit["5%"],
            "stationarity_regime": int(adf_pval < 0.05 and kpss_pval >= 0.05),
        }
    )

rolling_df = pd.DataFrame(rolling_rows).set_index("timestamp")
print(f"Windows computed: {len(rolling_df)}; windows a test refused: {skipped}")

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

for ax, column, critical, color, title in [
    (
        axes[0],
        "adf_statistic",
        "adf_critical_5pct",
        COLORS["blue"],
        "ADF statistic, below the critical value means no unit root",
    ),
    (
        axes[1],
        "kpss_statistic",
        "kpss_critical_5pct",
        COLORS["amber"],
        "KPSS statistic, above the critical value means the level moves",
    ),
]:
    ax.plot(rolling_df.index, rolling_df[column], linewidth=0.8, color=color)
    ax.plot(
        rolling_df.index,
        rolling_df[critical],
        color=COLORS["negative"],
        linestyle="--",
        linewidth=0.8,
    )
# 临界值标注在线上而非图例中；无论放在这些面板的哪个角落，图例都会覆盖数据。
    ax.annotate(
        "Five percent critical value",
        xy=(0.005, rolling_df[critical].median()),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["negative"],
    )
    ax.set_title(title)
    ax.set_ylabel("Statistic")

ax = axes[2]
ax.fill_between(
    rolling_df.index, 0, rolling_df["stationarity_regime"], alpha=0.5, color=COLORS["positive"]
)
ax.set_title("Windows where both tests agree the series is stationary")
ax.set_ylabel("Agree")
ax.set_yticks([0, 1])
ax.set_xlabel("Window end")

fig.suptitle(f"Stationarity is a property of the {ROLLING_WINDOW}-session window")
show_with_alt(
    fig,
    f"Three stacked panels over the sample, one point per {ROLLING_STEP} sessions. Top: "
    "the rolling ADF statistic against its five percent critical value, staying well "
    "below it for most of the sample. Middle: the rolling KPSS statistic against its "
    "five percent critical value, crossing above it in places. Bottom: a filled band "
    "marking the windows in which both tests agree the returns are stationary, with gaps "
    "where they disagree.",
)

# %% [markdown]
# <a id="distribution-what-shape-are-the-returns"></a>
#
# ## 分布：收益的形态如何
#
# 平稳性和自相关描述序列如何随时间变化。某一时点的分布形态则是另一个问题，决定了不同事项：
# 风险度量需要覆盖多深的尾部、方向性押注是否对称，以及假定误差服从正态分布的模型是否会低估极端值。
#
# `analyze_distribution` 报告前四阶矩，并使用 **Jarque-Bera** 检验；该检验将偏度和峰度合并，
# 用于检验正态性。需注意其约定：**超额**峰度以正态分布为基准，因此正态分布的超额峰度为零，
# 而正值表示其尾部概率比相同标准差的正态分布更高。

# %%
dist_result = analyze_distribution(returns.dropna().to_numpy())
moments = dist_result.moments_result
print(f"Mean daily return (percent):     {moments.mean:.4f}")
print(f"Standard deviation (percent):    {moments.std:.4f}")
print(f"Skewness:                        {moments.skewness:.4f}")
print(f"Excess kurtosis (normal is 0):   {moments.excess_kurtosis:.4f}")
print(f"Jarque-Bera p-value:             {dist_result.jarque_bera_result.p_value:.6f}")
print(f"Consistent with a normal:        {dist_result.is_normal}")

# %% [markdown]
# 超额峰度远高于零，说明假定误差服从正态分布的模型会低估大幅变动发生的频率，因此不能直接
# 使用正态分位数计算 VaR。对波动率建模也无法消除这一问题：`08_garch_volatility` 用正态创新项
# 拟合 GARCH，再将标准化残差与正态分布对比，残差尾部仍然较厚。采用 Student-t 等尾部更厚的
# 创新项分布，才能处理剩余问题。

# %% [markdown]
# <a id="arch-effects-the-formal-test"></a>
#
# ## ARCH 效应：正式检验
#
# 平方收益的 Ljung-Box 检验结果指向波动率聚集。ARCH-LM 检验以回归方式提出同一问题：将平方收益
# 对其滞后项进行回归，并检验这些滞后项是否具有联合解释力。其原假设为滞后项没有解释力，因此
# 拒绝原假设说明下一期收益的方差取决于近期的平方收益。这正是 GARCH 等**条件异方差**模型的
# 依据，假定方差恒定的模型无法描述这一现象。

# %%
arch_result = arch_lm_test(returns.dropna().to_numpy())
print(f"ARCH-LM statistic:  {arch_result.test_statistic:.4f}")
print(f"P-value:            {arch_result.p_value:.6f}")
print(f"ARCH effects:       {arch_result.has_arch_effects}")

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 计算依据 | 重新计算频率 |
# |---|---|---|
# | `adf_statistic` | 在过去窗口上计算的 ADF | 每隔 `ROLLING_STEP` 个交易时段 |
# | `adf_pvalue` | 在过去窗口上计算的 ADF | 每隔 `ROLLING_STEP` 个交易时段 |
# | `kpss_statistic` | 在过去窗口上计算的 KPSS | 每隔 `ROLLING_STEP` 个交易时段 |
# | `kpss_pvalue` | 在过去窗口上计算的 KPSS | 每隔 `ROLLING_STEP` 个交易时段 |
# | `stationarity_regime` | 联合解读两项检验 | 每隔 `ROLLING_STEP` 个交易时段 |
#
# 这些结果均保存在 `rolling_df` 中，时间戳设为窗口结束后的下一个交易时段，因此模型在该日期
# 读取特征时，使用的只是此前已经可用的信息。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先观察，再检验。** 四面板视图提出了检验要回答的问题，只需一个单元格即可查看。
# 2. **结合两个原假设相反的检验。** ADF 单独使用时无法区分“平稳”和“样本尚无法确定”，KPSS
#    也一样。联合解读时，两项检验可以区分四种情况；`analyze_stationarity` 还会增加第三项检验，
#    并给出同样的综合判断。
# 3. **差分是常见方法，但会带来信息损失。** 价格通常非平稳，而收益通常平稳，但一阶差分会完全
#    丢弃水平信息；`03_fractional_differencing` 会在满足平稳性的同时尽量保留这些信息。
# 4. **检验平方收益，而不只检验序列本身。** 平方收益的自相关使波动率成为收益序列中最容易预测的
#    部分，也是 `08_garch_volatility` 的建模对象。
# 5. **滚动重算的诊断结果可以作为特征。** 对全样本只计算一次的两项检验，也可以在每个窗口结束
#    后及时标记结果，生成一个能随序列变化的特征列。
#
# **已知局限。** 两项检验都假设所读取的窗口内由同一生成过程产生数据，因此窗口内部发生的结构
# 突变只会表现为检验被拒绝，而不会指出突变位置；`02_structural_breaks` 可用于定位突变。滚动循环
# 在彼此重叠的窗口上重新拟合，因此上表每列的相邻取值存在较强依赖，其变化不能视为独立抽样证据。
# 窗口长度还涉及检验力与响应速度之间的权衡：窗口越短，越能及时发现变化，但若序列确实已不再平稳，
# 短窗口下拒绝原假设的频率也会降低。
#
# **后续阅读**：使用 `02_structural_breaks` 定位突变；使用 `03_fractional_differencing` 在达到
# 平稳性的同时保留水平信息。
