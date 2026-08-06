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
# # GARCH 波动率特征
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 从 GARCH 族模型中提取波动率特征，包括条件波动率、持续性参数和杠杆效应。
#
# **学习目标**：
# - 使用 Engle LM 检验识别 ARCH 效应
# - 拟合 GARCH(1,1) 与 EGARCH(1,1,1) 模型
# - 提取条件波动率和持续性特征
# - 解释平稳性约束 $\alpha + \beta < 1$
#
# **教材对应章节**：第 9 章第 9.3 节（波动率特征）
#
# **前置内容**：`07_arima_features` 中向 GARCH 估计提供输入的 ARIMA 残差流程。

# %%
"""GARCH 波动率特征：从 GARCH 族模型中提取条件波动率与持续性。"""

import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ARCH 库
from arch import arch_model
from IPython.display import display

# ml4t 库
from ml4t.diagnostic.evaluation.volatility import arch_lm_test
from ml4t.diagnostic.evaluation.volatility import fit_garch as ml4t_fit_garch
from ml4t.engineer.features.volatility import (
    ewma_volatility,
    garch_forecast,
    realized_volatility,
    volatility_of_volatility,
    volatility_percentile_rank,
    volatility_regime_probability,
)
from scipy.stats import probplot

# 统计检验
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import het_arch

warnings.filterwarnings("ignore", category=FutureWarning)

from data import load_etfs
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
MAX_SYMBOLS = 0  # 0 表示使用全部标的
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"

# %% [markdown]
# ## 加载数据
#
# ETF 标的池的收益率具有典型的波动率聚集特征。详细演示使用 SPY，最终输出则处理
# 多个标的。

# %%
# 配置
etf_data = load_etfs()
ALL_SYMBOLS = etf_data["symbol"].unique().sort().to_list()

SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS
start_date = datetime.strptime(START_DATE, "%Y-%m-%d")

end_date = datetime.strptime(END_DATE, "%Y-%m-%d")

# 详细演示所用的主要标的
SYMBOL = "SPY"

print("GARCH Volatility Configuration:")
print(f"  Symbols: {len(SYMBOLS)} ({', '.join(SYMBOLS[:5])}{'...' if len(SYMBOLS) > 5 else ''})")
print(f"  Date range: {start_date.date()} to {end_date.date()}")

# 按日期范围过滤；演示部分使用主要标的
etf_filtered = etf_data.filter(
    (pl.col("timestamp") >= start_date.date()) & (pl.col("timestamp") <= end_date.date())
).sort("timestamp")


def load_symbol_returns(symbol: str) -> pd.Series | None:
    """从 ETF 标的池加载单个标的的收益率。"""
    symbol_data = (
        etf_filtered.filter(pl.col("symbol") == symbol)
        .select(["timestamp", "close"])
        .with_columns(returns=pl.col("close").log().diff() * 100)  # 按 GARCH 惯例缩放
        .drop_nulls()
    )

    if len(symbol_data) < 252:
        return None

    df = symbol_data.to_pandas().set_index("timestamp")
    df.index = pd.DatetimeIndex(df.index)
    return df["returns"]


# 加载主要标的作为演示样本
returns = load_symbol_returns(SYMBOL)
assert returns is not None, f"Missing sufficient data for {SYMBOL}"
print(f"\n{SYMBOL} Returns: {len(returns)} observations")
print(f"Date range: {returns.index.min()} to {returns.index.max()}")
print(f"Mean: {returns.mean():.4f}%, Std: {returns.std():.4f}%")

# %% [markdown]
# ## 检验 ARCH 效应
#
# 拟合 GARCH 前，先检验残差平方是否存在序列相关，即 ARCH 效应，从而判断是否需要
# 专门的波动率模型。

# %%
# 目视检查：收益率平方呈现聚集性
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# 收益率
ax = axes[0]
ax.plot(returns.index, returns.values, linewidth=0.5)
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("S&P 500 Log Returns (%)")
ax.set_ylabel("Return (%)")

# 收益率平方，作为波动率代理
squared_returns = returns**2
ax = axes[1]
ax.plot(squared_returns.index, squared_returns.values, linewidth=0.5, color="orange")
ax.set_title("Squared Returns (Volatility Proxy)")
ax.set_ylabel("Squared Return")

# 滚动波动率
rolling_vol = returns.rolling(21).std() * np.sqrt(252)
ax = axes[2]
ax.fill_between(rolling_vol.index, 0, rolling_vol.values, alpha=0.3)
ax.plot(rolling_vol.index, rolling_vol.values, linewidth=0.8)
ax.axhline(
    rolling_vol.median(), color="red", linestyle="--", label=f"Median: {rolling_vol.median():.1f}%"
)
ax.set_title("21-Day Rolling Volatility (Annualized)")
ax.set_ylabel("Volatility (%)")
ax.legend()

plt.tight_layout()
plt.show()

# %%
# 正式检验 ARCH 效应：Engle LM 检验
arch_test = het_arch(returns.dropna())
print("=== ARCH Effect Test (Engle's LM Test) ===")
print(f"LM Statistic: {arch_test[0]:.4f}")
print(f"P-value: {arch_test[1]:.6f}")
print(f"F-Statistic: {arch_test[2]:.4f}")
print(f"F P-value: {arch_test[3]:.6f}")
print(f"\nConclusion: {'ARCH effects present' if arch_test[1] < 0.05 else 'No ARCH effects'}")

# %% [markdown]
# LM 统计量高度显著，说明收益率平方存在序列相关，即波动率在时间上聚集。因此，相比
# 假设方差恒定，拟合 GARCH 更合理。上方收益率平方图也反映了同一现象：大幅波动之后
# 往往仍伴随大幅波动。

# %% [markdown]
# ### ml4t-diagnostic：简化 ARCH 检验
#
# 上述手工检验需要解析元组索引并解释原始统计量。`arch_lm_test()` 将其封装为一次
# 调用，并提供布尔属性 `has_arch_effects` 和便于阅读的结果解释。

# %%
arch_result = arch_lm_test(returns.dropna().values)
print("=== ml4t-diagnostic: ARCH-LM Test ===")
print(f"Test statistic: {arch_result.test_statistic:.4f}")
print(f"P-value: {arch_result.p_value:.6f}")
print(f"ARCH effects: {arch_result.has_arch_effects}")

# %% [markdown]
# ## 拟合 GARCH(1,1) 模型
#
# GARCH(1,1) 是最常用的基础设定：
# σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1}
#
# - α：近期冲击（信息）对波动率的影响
# - β：波动率持续性
# - 平稳性要求 α + β < 1

# %%
# 拟合常数均值 GARCH(1,1)
garch_model = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
garch_result = garch_model.fit(disp="off")

print("=== GARCH(1,1) Model Summary ===")
print(garch_result.summary())

# 提取关键参数
omega = garch_result.params["omega"]
alpha = garch_result.params["alpha[1]"]
beta = garch_result.params["beta[1]"]

print("\n=== Key Parameters ===")
print(f"ω (constant): {omega:.6f}")
print(f"α (ARCH): {alpha:.4f}")
print(f"β (GARCH): {beta:.4f}")
print(f"α + β (persistence): {alpha + beta:.4f}")
print(
    f"Unconditional volatility: {np.sqrt(omega / (1 - alpha - beta)) * np.sqrt(252):.2f}% (annualized)"
)

# %% [markdown]
# **解释**：当 $\alpha \approx 0.17$、$\beta \approx 0.80$ 时，持续性
# $\alpha + \beta \approx 0.97$，表示波动率冲击的半衰期约为 21 日。$\alpha$ 意味着
# 每一期新收益率对下一期方差估计的贡献约为 17%；较大的 $\beta$ 表示当期估计约有
# 80% 延续至下一期。因此，GARCH 波动率变化相对平滑：它相当于对收益率平方进行带
# 衰减的指数滤波。

# %% [markdown]
# ### ml4t-diagnostic：简化 GARCH 拟合
#
# 上述手工方法需要按名称从 `arch` 结果对象中提取参数。`fit_garch()` 返回带命名属性的
# 结构化结果，适合批量拟合多个标的。

# %%
garch_diag = ml4t_fit_garch(returns.dropna().values, p=1, q=1)
print("=== ml4t-diagnostic: GARCH(1,1) ===")
print(f"Alpha: {garch_diag.alpha:.4f}")
print(f"Beta: {garch_diag.beta:.4f}")
print(f"Persistence: {garch_diag.persistence:.4f}")
print(f"AIC: {garch_diag.aic:.2f}")
print(f"BIC: {garch_diag.bic:.2f}")

# %% [markdown]
# ## 用 EGARCH 刻画杠杆效应
#
# 标准 GARCH 对正负冲击采用对称处理。EGARCH 允许波动率非对称响应，即杠杆效应：
# - 负收益对波动率的推升作用通常强于正收益
# - 这一现象在股票市场中较为常见，可理解为恐惧与贪婪的非对称反应

# %%
# 拟合 EGARCH(1,1,1)。非对称阶数 o=1 会加入 Gamma 杠杆项，使负冲击能够比正冲击
# 更显著地推升波动率
egarch_model = arch_model(returns, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal")
egarch_result = egarch_model.fit(disp="off")

print("=== EGARCH(1,1,1) Model Summary ===")
print(egarch_result.summary())

# 比较 AIC/BIC
print("\n=== Model Comparison ===")
print(f"GARCH(1,1) - AIC: {garch_result.aic:.2f}, BIC: {garch_result.bic:.2f}")
print(f"EGARCH(1,1,1) - AIC: {egarch_result.aic:.2f}, BIC: {egarch_result.bic:.2f}")
print(f"\nBetter model: {'EGARCH' if egarch_result.aic < garch_result.aic else 'GARCH'} (by AIC)")

# %% [markdown]
# ## 拟合波动率与残差诊断

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 两种模型的条件波动率
ax = axes[0, 0]
garch_vol = garch_result.conditional_volatility * np.sqrt(252)  # 年化
egarch_vol = egarch_result.conditional_volatility * np.sqrt(252)
ax.plot(garch_vol.index, garch_vol.values, label="GARCH(1,1)", linewidth=0.8, alpha=0.8)
ax.plot(egarch_vol.index, egarch_vol.values, label="EGARCH(1,1,1)", linewidth=0.8, alpha=0.8)
ax.set_title("Conditional Volatility Comparison (Annualized)")
ax.set_ylabel("Volatility (%)")
ax.legend()

# 标准化残差
ax = axes[0, 1]
std_resid = garch_result.std_resid
ax.plot(std_resid.index, std_resid.values, linewidth=0.3, alpha=0.7)
ax.axhline(0, color="red", linestyle="--", linewidth=0.5)
ax.axhline(2, color="orange", linestyle="--", linewidth=0.5, alpha=0.5)
ax.axhline(-2, color="orange", linestyle="--", linewidth=0.5, alpha=0.5)
ax.set_title("GARCH Standardized Residuals")
ax.set_ylabel("Std Residual")

# 标准化残差 Q-Q 图
ax = axes[1, 0]
probplot(std_resid.dropna(), dist="norm", plot=ax)
ax.set_title("Q-Q Plot of Standardized Residuals")

# 标准化残差平方的 ACF，理想情况下应为白噪声
ax = axes[1, 1]
plot_acf(std_resid.dropna() ** 2, lags=40, zero=False, ax=ax)
ax.set_title("ACF of Squared Standardized Residuals")
ax.set_xlabel("Lag")

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：（a）平静期内，GARCH 与 EGARCH 条件波动率较为接近；回撤期则出现分化，
# EGARCH 对负冲击反应更强，这就是杠杆效应。（b）标准化残差应近似单位方差白噪声；
# 若持续越过 ±2，可能存在模型设定偏误。（c）Q-Q 图显示肥尾，说明正态分布 GARCH
# 会低估极端波动，生产环境可考虑 Student-t 或偏态分布。（d）若模型已经解释全部
# 波动率聚集，标准化残差平方的 ACF 应不显著；若短期滞后仍显著，可考虑更高阶设定。

# %% [markdown]
# ## 滚动波动率预测
#
# 实际应用中，使用扩展窗口或滚动窗口生成样本外波动率预测，供风险管理使用。

# %%
# 滚动单步预测；为控制运行时间，采用简化实现
forecast_start = len(returns) - 252

forecast_vol = []
actual_vol = []
forecast_dates = []

for t in range(forecast_start, len(returns) - 1):
    train_data = returns.iloc[: t + 1]

    # 在训练数据上拟合 GARCH
    model = arch_model(train_data, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
    result = model.fit(disp="off", show_warning=False)

    # 单步预测
    forecast = result.forecast(horizon=1)
    forecast_variance = forecast.variance.iloc[-1, 0]
    forecast_vol.append(np.sqrt(forecast_variance))

    # 实际已实现波动率；以次日收益率绝对值作为代理
    actual_vol.append(np.abs(returns.iloc[t + 1]))
    forecast_dates.append(returns.index[t + 1])

forecast_df = pd.DataFrame(
    {"forecast_vol": forecast_vol, "actual_vol": actual_vol}, index=pd.Index(forecast_dates)
)

print(f"Generated {len(forecast_df)} rolling forecasts")

# %%
# 预测表现可视化
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

ax = axes[0]
ax.plot(forecast_df.index, forecast_df["forecast_vol"], label="Forecast Vol", linewidth=1)
ax.plot(
    forecast_df.index,
    forecast_df["actual_vol"].rolling(5).mean(),
    label="Actual |Return| (5-day MA)",
    linewidth=1,
    alpha=0.7,
)
ax.set_title("GARCH Volatility Forecast vs Realized")
ax.set_ylabel("Volatility (%)")
ax.legend()

# 散点图
ax = axes[1]
ax.scatter(forecast_df["forecast_vol"], forecast_df["actual_vol"], alpha=0.3, s=10)
ax.plot(
    [0, forecast_df["forecast_vol"].max()],
    [0, forecast_df["forecast_vol"].max()],
    "r--",
    label="45° line",
)
ax.set_xlabel("Forecast Volatility")
ax.set_ylabel("Actual |Return|")
ax.set_title("Forecast vs Actual Volatility")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 风险管理应用：风险价值（VaR）
#
# GARCH 波动率预测可以直接用于计算 VaR：
# VaR_α = μ + σ_t * z_α
#
# 其中，z_α 为所假设分布的分位数。

# %%
# 使用 GARCH 预测计算 1 日 95% 与 99% VaR
confidence_levels = [0.95, 0.99]
z_scores = {0.95: -1.645, 0.99: -2.326}  # 正态分布分位数

# 使用最后一期 GARCH 预测
last_forecast = garch_result.forecast(horizon=1)
forecast_mean = last_forecast.mean.iloc[-1, 0]
forecast_vol = np.sqrt(last_forecast.variance.iloc[-1, 0])

print("=== Value at Risk Calculation ===")
print(f"Forecast mean: {forecast_mean:.4f}%")
print(f"Forecast volatility: {forecast_vol:.4f}%")
print()

for conf in confidence_levels:
    var = forecast_mean + forecast_vol * z_scores[conf]
    print(f"1-day {int(conf * 100)}% VaR: {var:.2f}%")
    print(
        f"  → A $1M portfolio could lose more than ${-var * 10000:.0f} with {int((1 - conf) * 100)}% probability"
    )
    print()

# %% [markdown]
# ## 本节汇总统计

# %%
summary = {
    "Data observations": len(returns),
    "Date range": f"{returns.index.min().date()} to {returns.index.max().date()}",
    "Return mean (daily %)": f"{returns.mean():.4f}",
    "Return std (daily %)": f"{returns.std():.4f}",
    "ARCH test p-value": f"{arch_test[1]:.6f}",
    "GARCH(1,1) alpha": f"{alpha:.4f}",
    "GARCH(1,1) beta": f"{beta:.4f}",
    "Persistence (alpha+beta)": f"{alpha + beta:.4f}",
    "Unconditional vol (ann)": f"{np.sqrt(omega / (1 - alpha - beta)) * np.sqrt(252):.2f}%",
    "GARCH AIC": f"{garch_result.aic:.2f}",
    "EGARCH AIC": f"{egarch_result.aic:.2f}",
}

print("\n=== Summary for Chapter ===")
for key, value in summary.items():
    print(f"{key}: {value}")

# %% [markdown]
# ## 使用 ml4t-engineer 构造波动率特征
#
# `arch` 库面向计量经济估计，包括模型拟合、诊断和预测。若要在 Polars DataFrame 中
# 跨多个标的开展大规模**特征工程**，`ml4t-engineer` 提供可直接在 `with_columns()`
# 内运行的波动率 Polars 表达式。
#
# 本节展示完整的波动率特征工具，包括 GARCH 预测、EWMA、已实现波动率、波动率的
# 波动率、分位数排名和状态指标。

# %% [markdown]
# ### TA-lib 与 ml4t-engineer 对比
#
# TA-lib 提供 ATR、Bollinger Bands、RSI 等传统指标，但不支持：
# - GARCH 条件波动率预测
# - 基于价格区间的估计量，如 Parkinson、Garman-Klass；参见 NB09
# - 波动率状态分类
# - 波动率的波动率，即波动率聚集度量
#
# `ml4t-engineer` 提供原生 Polars 实现来补足这些功能，可直接接入 DataFrame 流水线，
# 且不依赖 C 扩展。

# %%
# 为 ml4t-engineer 构造包含收益率的 Polars DataFrame
spy_returns = (
    etf_filtered.filter(pl.col("symbol") == SYMBOL)
    .select(["timestamp", "close"])
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
)

# 在一次 with_columns 调用中构造全部波动率特征
spy_vol_features = spy_returns.with_columns(
    rv_21=realized_volatility("returns", period=21),
    ewma_vol=ewma_volatility("close", span=120),
    garch_vol=garch_forecast("returns", horizon=1, alpha=alpha, beta=beta),
    vol_of_vol=volatility_of_volatility("close", vol_period=21),
    vol_pctile=volatility_percentile_rank("returns", period=60),
)

# volatility_regime_probability 返回表达式字典
vol_regime_exprs = volatility_regime_probability("returns")
spy_vol_features = spy_vol_features.with_columns(**vol_regime_exprs)

print(f"Volatility features: {spy_vol_features.shape}")
spy_vol_features.select(
    ["timestamp", "rv_21", "ewma_vol", "garch_vol", "vol_of_vol", "vol_pctile"]
).tail(5)

# %%
# 波动率特征组可视化
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

vf_pd = spy_vol_features.to_pandas().set_index("timestamp")

ax = axes[0]
# realized_volatility() 默认乘以 √252 进行年化；ewma_volatility() 与
# garch_forecast() 返回日频尺度数值。绘图时将后两者年化，使三项指标共用同一纵轴
ann = np.sqrt(252)
ax.plot(vf_pd.index, vf_pd["rv_21"], label="Realized Vol (21d, ann.)", linewidth=0.8, alpha=0.7)
ax.plot(
    vf_pd.index,
    vf_pd["ewma_vol"] * ann,
    label="EWMA Vol (span=120, ann.)",
    linewidth=0.8,
    alpha=0.8,
)
ax.plot(
    vf_pd.index,
    vf_pd["garch_vol"] * ann,
    label="GARCH Forecast (ann.)",
    linewidth=0.8,
    alpha=0.8,
)
ax.set_title("Volatility Estimators Comparison")
ax.set_ylabel("Annualized Volatility")
ax.legend()

ax = axes[1]
ax.plot(vf_pd.index, vf_pd["vol_of_vol"], label="Vol-of-Vol", linewidth=0.8, color="purple")
ax.set_title("Volatility of Volatility (Clustering Measure)")
ax.set_ylabel("Vol-of-Vol")
ax.legend()

ax = axes[2]
ax.fill_between(vf_pd.index, 0, vf_pd["vol_pctile"], alpha=0.4, label="Vol Percentile Rank")
ax.axhline(0.8, color="red", linestyle="--", linewidth=0.5, label="80th percentile")
ax.set_title("Volatility Percentile Rank (60-Day Window)")
ax.set_ylabel("Percentile")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：三种波动率估计量刻画不同动态。已实现波动率噪声较大但无偏；EWMA 提供
# 平滑的指数衰减；GARCH 能够适应持续性结构。市场状态转换期，如 COVID 冲击与 2022 年
# 加息阶段，波动率的波动率会明显上升；分位数排名则把波动率映射至平稳的 [0, 1]
# 区间，可直接作为机器学习特征。

# %% [markdown]
# ## 保存波动率预测供后续章节使用
#
# GARCH 波动率预测将用于：
# - 第 7 章：特征工程，构造波动率调整特征
# - 第 18 章：策略模拟，确定头寸规模
# - 第 21 章：风险管理，计算 VaR 与头寸限额

# %%
# 处理全部标的并保存多标的波动率预测
MODEL_DIR = get_case_study_dir("etfs") / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 60)
print("MULTI-SYMBOL GARCH VOLATILITY FORECASTING")
print("=" * 60)


def fit_garch_for_symbol(symbol: str) -> tuple[pl.DataFrame | None, dict]:
    """拟合 GARCH，并返回预测 DataFrame 或 None，以及摘要字典。"""
    summary = {
        "symbol": symbol,
        "n_obs": 0,
        "alpha": float("nan"),
        "beta": float("nan"),
        "persistence": float("nan"),
        "status": "ok",
    }
    symbol_returns = load_symbol_returns(symbol)
    if symbol_returns is None or len(symbol_returns) < 500:
        summary["status"] = "insufficient_data"
        return None, summary

    try:
        model = arch_model(symbol_returns, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
        result = model.fit(disp="off", show_warning=False)
    except (ValueError, np.linalg.LinAlgError) as exc:
        summary["status"] = f"fit_failed: {type(exc).__name__}"
        return None, summary

    cond_vol = result.conditional_volatility
    alpha_s = result.params.get("alpha[1]", 0)
    beta_s = result.params.get("beta[1]", 0)
    summary.update(n_obs=len(cond_vol), alpha=alpha_s, beta=beta_s, persistence=alpha_s + beta_s)

    pred_df = pl.DataFrame(
        {
            "timestamp": cond_vol.index.values,
            "symbol": symbol,
            "realized_vol": (symbol_returns.rolling(21).std() * np.sqrt(252)).values,
            "garch_forecast": (cond_vol * np.sqrt(252)).values,  # 年化
        }
    ).drop_nulls()
    return pred_df, summary


# 处理全部标的
all_vol = []
fit_summaries = []
print(f"Processing {len(SYMBOLS)} symbols...")

for symbol in SYMBOLS:
    pred_df, summary = fit_garch_for_symbol(symbol)
    fit_summaries.append(summary)
    if pred_df is not None:
        all_vol.append(pred_df)

fit_summary_df = pd.DataFrame(fit_summaries)
display(fit_summary_df.sort_values("persistence", ascending=False, na_position="last"))

# 合并并保存
if all_vol:
    vol_df = pl.concat(all_vol)
    output_path = MODEL_DIR / "garch_volatility.parquet"
    vol_df.write_parquet(output_path)

    print(f"Saved multi-symbol volatility forecasts to {output_path}")
    print(f"  Shape: {vol_df.shape}")
    print(f"  Assets: {vol_df['symbol'].n_unique()}")
    print(f"  Date range: {vol_df['timestamp'].min()} to {vol_df['timestamp'].max()}")
    print(
        f"  Mean persistence: {fit_summary_df['persistence'].mean():.4f}; "
        f"min: {fit_summary_df['persistence'].min():.4f}; "
        f"max: {fit_summary_df['persistence'].max():.4f}"
    )
else:
    print("WARNING: No volatility forecasts generated")

# %% [markdown]
# ## 要点
#
# 1. **GARCH 预测波动率而非收益率**，主要用于风险管理，而非直接提取 Alpha
# 2. **GARCH(1,1) 能够解释大部分波动率动态**，更高阶模型通常增益有限
# 3. **EGARCH 刻画杠杆效应**，即负冲击对波动率的推升作用更强
# 4. **持续性 α+β 接近 1** 是金融数据的常见特征，表明波动率具有较强延续性
# 5. **VaR 是直接应用**，用预测 σ 乘以对应的 z 分数即可计算
# 6. **模型残差应为白噪声**，需要检查标准化残差平方
# 7. **ml4t-diagnostic 简化检验**：`arch_lm_test()` 与 `fit_garch()` 可替代
#    多标的流水线中重复的 statsmodels/arch 样板代码
# 8. **ml4t-engineer 提供原生 Polars 波动率特征**：`garch_forecast()`、
#    `realized_volatility()`、`ewma_volatility()`、`volatility_regime_probability()`
#    均可组合到一次 `with_columns()` 调用中
