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
# # 可视化诊断与平稳性检验
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 演示金融时间序列的完整诊断流程：可视化检查、平稳性检验、
# 自相关分析与滚动诊断特征。
#
# **学习目标**：
# - 执行时间序列图、ACF/PACF、Q-Q 图等可视化诊断
# - 使用 ADF、KPSS 与联合决策矩阵检验平稳性
# - 使用 Ljung-Box test 检验残差自相关
# - 将滚动 ADF/KPSS 统计量构建为时变特征
#
# **对应正文**：第 9 章第 9.1 节（诊断与平稳性特征）
#
# **前置条件**：无；本 notebook 是第 9 章起点。

# %%
"""可视化诊断与平稳性检验流程。"""

import warnings

warnings.filterwarnings("ignore")

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.distribution import analyze_distribution
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

from data import load_etfs, load_macro

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
ROLLING_WINDOW = 252

# %% [markdown]
# ## 加载数据
#
# 使用 SPY（S&P 500 ETF）代表带趋势的价格序列，使用 VIX 代表均值回归的波动率序列，
# 对比两类不同平稳性表现。

# %%
etfs = load_etfs(symbols=["SPY"])
sp500 = etfs.select(["timestamp", "close"]).rename({"close": "value"}).sort("timestamp")

macro = load_macro()
vix = (
    macro.select(["timestamp", "vixcls"]).drop_nulls().rename({"vixcls": "value"}).sort("timestamp")
)

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")
sp500 = sp500.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))
vix = vix.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))

# 添加收益率
sp500 = sp500.with_columns(returns=pl.col("value").pct_change() * 100).drop_nulls()

sp500_pd = sp500.to_pandas().set_index("timestamp")
vix_pd = vix.to_pandas().set_index("timestamp")
returns = sp500_pd["returns"]

print(
    f"S&P 500: {len(sp500_pd):,} obs ({sp500_pd.index.min().date()} to {sp500_pd.index.max().date()})"
)
print(f"VIX: {len(vix_pd):,} obs ({vix_pd.index.min().date()} to {vix_pd.index.max().date()})")

# %% [markdown]
# ## 可视化检查
#
# 先用四张图快速观察趋势、波动聚集与分布性质。

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

ax = axes[0, 0]
ax.plot(sp500_pd.index, sp500_pd["value"].values, linewidth=0.8)
ax.set_title("S&P 500 Index (Levels)")
ax.set_ylabel("Index Value")

ax = axes[0, 1]
ax.plot(returns.index, returns.values, linewidth=0.5, alpha=0.8)
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("S&P 500 Daily Returns (%)")
ax.set_ylabel("Return (%)")

ax = axes[1, 0]
ax.plot(vix_pd.index, vix_pd["value"].values, linewidth=0.8, color="orange")
ax.axhline(20, color="red", linestyle="--", linewidth=0.5, label="VIX=20 threshold")
ax.set_title("VIX Index")
ax.set_ylabel("VIX Level")
ax.legend()

ax = axes[1, 1]
ax.hist(returns.values, bins=100, density=True, alpha=0.7, edgecolor="white")
x = np.linspace(returns.min(), returns.max(), 100)
ax.plot(x, norm.pdf(x, returns.mean(), returns.std()), "r-", linewidth=2, label="Normal")
ax.set_title("Return Distribution (Fat Tails)")
ax.set_xlabel("Daily Return (%)")
ax.set_ylabel("Density")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 平稳性检验：ADF + KPSS 决策矩阵
#
# 结合两个零假设相反的检验，可以得到更稳健结论：
#
# | ADF 结果 | KPSS 结果 | 结论 |
# |:-----------|:------------|:-----------|
# | 拒绝 H0 | 不拒绝 H0 | 平稳；两项检验一致 |
# | 不拒绝 H0 | 拒绝 H0 | 非平稳；两项检验一致 |
# | 拒绝 H0 | 拒绝 H0 | 趋势平稳 |
# | 不拒绝 H0 | 不拒绝 H0 | 无法判断 |


# %%
def run_stationarity_tests(series: pd.Series, name: str) -> dict:
    """运行 ADF 与 KPSS 检验，并联合解读。"""
    series = series.dropna()

    adf_stat, adf_pval, adf_lags, nobs, _, _ = adfuller(series, autolag="AIC")
    kpss_stat, kpss_pval, _, _ = kpss(series, regression="c", nlags="auto")

    if adf_pval < 0.05 and kpss_pval > 0.05:
        conclusion = "Stationary (both agree)"
    elif adf_pval > 0.05 and kpss_pval < 0.05:
        conclusion = "Non-stationary (both agree)"
    elif adf_pval < 0.05 and kpss_pval < 0.05:
        conclusion = "Trend-stationary"
    else:
        conclusion = "Inconclusive"

    return {
        "series": name,
        "nobs": nobs,
        "adf_stat": round(adf_stat, 4),
        "adf_pval": round(adf_pval, 4),
        "kpss_stat": round(kpss_stat, 4),
        "kpss_pval": round(kpss_pval, 4),
        "conclusion": conclusion,
    }


results = [
    run_stationarity_tests(sp500_pd["value"], "S&P 500 Levels"),
    run_stationarity_tests(returns, "S&P 500 Returns"),
    run_stationarity_tests(vix_pd["value"], "VIX Levels"),
]

results_df = pd.DataFrame(results)
display(results_df)

# %% [markdown]
# **结果**：价格存在单位根、非平稳；收益率平稳。
# VIX 具有均值回归，但结构变化可能使其表现为趋势平稳。

# %% [markdown]
# ### ml4t-diagnostic：平稳性共识分析
#
# 上述手工方法需要分别运行两个检验并解读决策矩阵。
# `analyze_stationarity()` 一次调用运行 ADF、KPSS 和 Phillips-Perron，
# 返回共识分类与一致性评分。

# %%
for name, series in [
    ("S&P 500 Levels", sp500_pd["value"]),
    ("S&P 500 Returns", returns),
    ("VIX Levels", vix_pd["value"]),
]:
    result = analyze_stationarity(series.dropna().values)
    print(f"{name:20s}: consensus={result.consensus}, agreement={result.agreement_score:.2f}")

# %% [markdown]
# 三项检验共识比两项检验决策矩阵更稳健。一致性评分衡量检验结论吻合程度：
# 1.0 表示完全一致，低于 0.5 表示无法判断。

# %% [markdown]
# ## 自相关分析
#
# ACF/PACF 图揭示 lag 结构，主要形态包括：
# - ACF 缓慢衰减：非平稳
# - PACF 突然截尾：AR 过程，截尾位置为 lag $p$
# - ACF 突然截尾：MA 过程，截尾位置为 lag $q$


# %%
def plot_correlogram(series: pd.Series, title: str, lags: int = 40):
    """绘制包含时间序列、Q-Q、ACF、PACF 的诊断图。"""
    series = series.dropna()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    ax = axes[0, 0]
    ax.plot(series.index, series.values, linewidth=0.5, alpha=0.7, label="Series")
    rolling_mean = series.rolling(21).mean()
    ax.plot(series.index, rolling_mean.values, linewidth=1.5, color="red", label="21-day MA")
    ax.set_title("Time Series with Rolling Mean")
    ax.legend()

    # 统计量标注
    adf_pval = adfuller(series, autolag="AIC")[1]
    ljung = acorr_ljungbox(series, lags=[10], return_df=True)
    lb_pval = ljung["lb_pvalue"].values[0]
    ax.text(
        0.02,
        0.95,
        f"ADF p={adf_pval:.4f}\nLjung-Box(10) p={lb_pval:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    ax = axes[0, 1]
    probplot(series, dist="norm", plot=ax)
    ax.set_title("Q-Q Plot (Normal)")
    skew_val = series.skew()
    kurt_val = series.kurtosis()
    ax.text(
        0.02,
        0.95,
        f"Skew: {skew_val:.2f}\nKurtosis: {kurt_val:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    ax = axes[1, 0]
    plot_acf(series, lags=lags, zero=False, ax=ax)
    ax.set_title("ACF")

    ax = axes[1, 1]
    plot_pacf(series, lags=lags, zero=False, ax=ax, method="ywm")
    ax.set_title("PACF")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


fig = plot_correlogram(returns, "S&P 500 Daily Returns — Correlogram")
plt.show()

# %% [markdown]
# **观察结果**：ACF 和 PACF 在各 lag 均接近零，因此原始收益中的线性依赖幅度很小；
# 即使长样本使下方正式检验能够识别，经济幅度仍有限。
# Q-Q 图两端向外展开，符合厚尾和明显高于高斯基准的超额峰度。

# %% [markdown]
# ### ml4t-diagnostic：自相关分析与 ARIMA 阶数建议
#
# `analyze_autocorrelation()` 检查 ACF/PACF 形态并建议 ARIMA 阶数，
# 适合在 NB07 拟合时间序列模型前使用。

# %%
acf_result = analyze_autocorrelation(returns.dropna().values)
print("=== ml4t-diagnostic: Autocorrelation Analysis ===")
print(f"Suggested ARIMA order: {acf_result.suggested_arima_order}")

# %% [markdown]
# ## Ljung-Box 检验
#
# 正式检验前 $m$ 阶自相关是否联合为零，适合检查模型残差。

# %%
lb_results = acorr_ljungbox(returns, lags=[5, 10, 20, 40], return_df=True)
lb_returns_reject = (lb_results["lb_pvalue"] < 0.05).any()
print(
    f"Returns: {'autocorrelation detected' if lb_returns_reject else 'no significant autocorrelation'}"
)
display(lb_results)

# 检查平方收益率，即波动聚集
lb_sq = acorr_ljungbox(returns**2, lags=[5, 10, 20, 40], return_df=True)
lb_sq_reject = (lb_sq["lb_pvalue"] < 0.05).any()
print(f"Squared returns: {'ARCH effects present' if lb_sq_reject else 'no ARCH effects'}")
display(lb_sq)

# %% [markdown]
# **结果**：平方收益率的 Ljung-Box 统计高度显著，确认存在 ARCH 效应，
# 即波动率在时间上聚集。这为 `08_garch_volatility` 的 GARCH 模型提供依据。

# %% [markdown]
# ## 滚动平稳性特征
#
# 平稳性不是固定属性，会随时间变化。滚动 ADF/KPSS 统计量可作为时变特征，
# 用于识别关系何时失效，例如 cointegration 减弱。

# %%
WINDOW = ROLLING_WINDOW  # 取自参数单元格
STEP = 5  # 每 5 天计算一次

rolling_stats = []

for end in range(WINDOW, len(returns), STEP):
    window_data = returns.iloc[end - WINDOW : end]
    try:
        adf_result = adfuller(window_data, autolag="AIC")
        kpss_result = kpss(window_data, regression="c", nlags="auto")
        adf_stat = adf_result[0]
        kpss_stat = kpss_result[0]

        # 决策：两项检验是否都认为平稳？
        adf_reject = adf_result[1] < 0.05
        kpss_not_reject = kpss_result[1] > 0.05
        stationary = int(adf_reject and kpss_not_reject)

        rolling_stats.append(
            {
                "timestamp": returns.index[end],
                "adf_statistic": adf_stat,
                "kpss_statistic": kpss_stat,
                "stationarity_regime": stationary,
            }
        )
    except Exception:
        continue

rolling_df = pd.DataFrame(rolling_stats).set_index("timestamp")

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

ax = axes[0]
ax.plot(rolling_df.index, rolling_df["adf_statistic"], linewidth=0.8)
ax.axhline(-2.86, color="red", linestyle="--", linewidth=0.5, label="5% critical")
ax.set_title("Rolling ADF Statistic (252-Day Window)")
ax.set_ylabel("ADF Statistic")
ax.legend()

ax = axes[1]
ax.plot(rolling_df.index, rolling_df["kpss_statistic"], linewidth=0.8, color="orange")
ax.axhline(0.463, color="red", linestyle="--", linewidth=0.5, label="5% critical")
ax.set_title("Rolling KPSS Statistic (252-Day Window)")
ax.set_ylabel("KPSS Statistic")
ax.legend()

ax = axes[2]
ax.fill_between(rolling_df.index, 0, rolling_df["stationarity_regime"], alpha=0.5, color="green")
ax.set_title("Stationarity Regime (1 = Stationary by Both Tests)")
ax.set_ylabel("Regime")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 分布分析
#
# 除平稳性与自相关外，收益分布也会影响模型选择：
# 厚尾影响 VaR，偏度影响方向下注，ARCH 效应支持使用 GARCH 模型（NB08）。

# %%
dist_result = analyze_distribution(returns.dropna().values)
print("=== ml4t-diagnostic: Distribution Analysis ===")
m = dist_result.moments_result
print(f"Mean: {m.mean:.4f}")
print(f"Std: {m.std:.4f}")
print(f"Skewness: {m.skewness:.4f}")
print(f"Excess kurtosis: {m.excess_kurtosis:.4f}")
print(f"Jarque-Bera p-value: {dist_result.jarque_bera_result.p_value:.6f}")
print(f"Normal: {dist_result.is_normal}")

# %% [markdown]
# **结果解读**：超额峰度远高于 3，确认存在厚尾，即极端收益比正态分布更频繁；
# Jarque-Bera test 强烈拒绝正态性。这支持在 GARCH 模型中使用 Student-t
# 等厚尾分布，并使用非参数方法估计 VaR。

# %% [markdown]
# ## ARCH 效应：衔接 GARCH（NB08）
#
# 平方收益率 Ljung-Box test 已提示波动聚集。
# 正式 ARCH-LM test 确认是否存在条件异方差，
# 这是 GARCH 建模的关键前提。

# %%
arch_result = arch_lm_test(returns.dropna().values)
print("=== ml4t-diagnostic: ARCH-LM Test ===")
print(f"Test statistic: {arch_result.test_statistic:.4f}")
print(f"P-value: {arch_result.p_value:.6f}")
print(f"ARCH effects: {arch_result.has_arch_effects}")

# %% [markdown]
# **衔接 NB08**：显著 ARCH 效应说明常方差模型不足。
# 下一步自然是 GARCH(1,1)；拟合、诊断与特征提取见 `08_garch_volatility`。

# %% [markdown]
# ## 特征目录：诊断特征
#
# | 特征 | 来源 | 计算方式 | 更新频率 |
# |---------|--------|-------------|--------|
# | `adf_statistic` | 单位根检验 | 滚动 252 日 ADF | 周频 |
# | `adf_pvalue` | 单位根检验 | ADF p-value | 周频 |
# | `kpss_statistic` | 单位根检验 | 滚动 252 日 KPSS | 周频 |
# | `stationarity_regime` | 组合结果 | 联合决策矩阵 | 周频 |

# %% [markdown]
# ## 要点
#
# 1. **先做可视化检查**：时间序列图、ACF/PACF、Q-Q 图可快速揭示趋势、依赖与分布性质
# 2. **同时使用 ADF 与 KPSS**：零假设相反，可通过决策矩阵得到稳健结论
# 3. **收益率平稳，价格不平稳**：一阶差分是标准处理，但 fractional differencing
#    可以保留记忆性，见 NB03
# 4. **平方收益率存在 ARCH 效应**：波动聚集支持使用 GARCH 模型，见 NB08
# 5. **滚动平稳性统计量**可作为时变特征，实时识别 regime 变化
# 6. **ml4t-diagnostic 集中提供诊断**：`analyze_stationarity()` 提供三检验共识，
#    `analyze_autocorrelation()` 建议 ARIMA 阶数，`analyze_distribution()` 与
#    `arch_lm_test()` 完成建模前诊断流程
#
# **下一步**：`02_structural_breaks` 介绍断点检测，
# `03_fractional_differencing` 介绍保留记忆性的平稳化变换。
