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
# # HAR 模型与粗糙波动率
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍多周期波动率建模，以及如何把 Hurst exponent 作为机器学习交易系统的
# 特征。
#
# **学习目标**：
# - 根据日内分钟收益率计算真正的已实现波动率
# - 在只有日频数据时，使用 Parkinson、Garman-Klass 等区间估计量作为替代
# - 构建并估计 HAR 模型，分解不同周期的波动率
# - 实现用于估计 Hurst exponent 的重标极差（R/S）分析与 DFA
# - 解释粗糙波动率（$H \approx 0.1$）以及趋势/均值回归状态
#
# **教材对应章节**：第 9 章第 9.3 节（波动率特征）
#
# **前置内容**：熟悉 `08_garch_volatility` 中的 GARCH 模型，以及第 8 章介绍的
# 区间估计量。

# %%
"""HAR 模型与粗糙波动率：多周期波动率特征与 Hurst exponent。"""

import warnings

warnings.filterwarnings("ignore")

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.regime import hurst_exponent
from ml4t.engineer.features.volatility import (
    garman_klass_volatility,
    parkinson_volatility,
    realized_volatility,
    rogers_satchell_volatility,
    yang_zhang_volatility,
)
from scipy import stats

from data import load_etfs, load_nasdaq100_bars

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
INTRADAY_SYMBOL = "AAPL"
MIN_BARS_PER_DAY = 360  # 完整交易日约有 390 根 1 分钟 bar

# %% [markdown]
# ## 加载数据
#
# 使用两类数据：用 **NASDAQ-100 分钟 bar**（AAPL，2020-2021）计算真正的日内已实现
# 波动率；用 **SPY 日频 OHLCV**（2006-2024）提供 HAR 模型及区间替代估计量所需的
# 更长历史。

# %%
etf_data = load_etfs()

START = date.fromisoformat(START_DATE)
END = date.fromisoformat(END_DATE)
SYMBOL = "SPY"

spy = (
    etf_data.filter(
        (pl.col("symbol") == SYMBOL) & (pl.col("timestamp") >= START) & (pl.col("timestamp") <= END)
    )
    .sort("timestamp")
    .select(["timestamp", "open", "high", "low", "close", "volume"])
)

print(
    f"SPY OHLCV: {len(spy):,} trading days ({spy['timestamp'].min()} to {spy['timestamp'].max()})"
)

# %% [markdown]
# # 第一部分：异质自回归（HAR）模型
#
# HAR 模型（Corsi，2009）将已实现波动率分解为日度、周度和月度分量，用于刻画不同
# 交易周期市场参与者的异质行为：
#
# $$RV_{t+1}^{(d)} = c + \beta_d \, RV_t^{(d)} + \beta_w \, RV_t^{(w)} + \beta_m \, RV_t^{(m)} + \varepsilon_{t+1}$$
#
# 其中，$RV^{(d)}$、$RV^{(w)}$、$RV^{(m)}$ 分别为 1 日、5 日和 22 日平均已实现
# 波动率。

# %% [markdown]
# ### 根据日内收益率计算已实现波动率
#
# 经典 RV 指标是日内收益率平方和。这里使用 NASDAQ-100 案例中的分钟 bar 计算
# **真正的已实现波动率**，而不是依赖日频代理指标。这是学术研究中的标准方法
# （Andersen 与 Bollerslev，1998）。
#
# $$RV_t = \sum_{i=1}^{M} r_{t,i}^2$$
#
# 其中，$r_{t,i}$ 是交易日 $t$ 的第 $i$ 个日内收益率，$M$ 是日内区间数量；本例使用
# 正常交易时段的 1 分钟 bar。

# %%
# 加载分钟 bar，仅保留正常交易时段 09:30-16:00

intraday = (
    load_nasdaq100_bars(
        symbols=[INTRADAY_SYMBOL],
        include_microstructure=True,
        lazy=True,
    )
    .filter((pl.col("time") >= "09:30") & (pl.col("time") < "16:00"))
    .select(["date", "symbol", "time", "vwap", "volume"])
    .collect()
    .sort(["date", "time"])
)

print(f"{INTRADAY_SYMBOL} minute bars: {len(intraday):,} observations")
print(f"Date range: {intraday['date'].min()} to {intraday['date'].max()}")
print(f"Trading days: {intraday['date'].n_unique()}")

# %%
# 计算真正的已实现波动率：每日 1 分钟对数收益率平方和
intraday_rv = (
    intraday.with_columns(
        log_ret=pl.col("vwap").log().diff().over("date"),
    )
    .drop_nulls(subset=["log_ret"])
    .group_by("date")
    .agg(
        # 日 RV 为日内收益率平方和，并进行年化
        rv_intraday=(pl.col("log_ret").pow(2).sum() * 252).sqrt(),
        n_bars=pl.col("log_ret").count(),
    )
    .sort("date")
    .filter(pl.col("n_bars") >= MIN_BARS_PER_DAY)
)

print(f"Intraday RV computed: {len(intraday_rv):,} trading days")
rv_mean = intraday_rv["rv_intraday"].mean()
print(f"Mean annualized RV: {rv_mean:.4f}" if rv_mean is not None else "No full trading days")

# %%
# 日内 RV 可视化
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

rv_pd = intraday_rv.to_pandas().set_index("date")

ax = axes[0]
ax.plot(rv_pd.index, rv_pd["rv_intraday"], linewidth=0.6)
ax.set_title(f"True Realized Volatility — {INTRADAY_SYMBOL} (Sum of Squared 1-Min Returns)")
ax.set_ylabel("Annualized RV")

# 使用 21 日移动均值提高可读性
ax = axes[1]
rv_smooth = rv_pd["rv_intraday"].rolling(21).mean()
ax.plot(rv_pd.index, rv_smooth, linewidth=1.0)
ax.set_title("21-Day Moving Average of Realized Volatility")
ax.set_ylabel("Annualized RV")
ax.set_xlabel("Date")

plt.tight_layout()
plt.show()

# %% [markdown]
# 日内 RV 序列呈现典型的波动率聚集与均值回归，这正是 HAR 模型要刻画的现象。下方
# HAR 演示将其作为主要 RV 输入。
#
# 估计 SPY 的 HAR 模型需要比 2020-2021 日内窗口更长的历史，因此使用基于价格区间的
# 估计量作为替代。

# %% [markdown]
# ### 替代方案：基于价格区间的已实现波动率
#
# 无法获得日内数据时，例如需要更长历史或标的流动性较低，可根据日频 OHLC 使用区间
# 估计量近似 RV。相比单独使用收盘价到收盘价收益率，这类方法提取的方差信息更多，
# 见第 8 章第 8.2 节。


# %%
def compute_range_rv(df: pl.DataFrame) -> pl.DataFrame:
    """根据 OHLCV 数据计算基于价格区间的已实现波动率估计量。

    返回包含 Parkinson、Garman-Klass 与收盘价到收盘价 RV 的 DataFrame。
    """
    return df.with_columns(
        # 收盘价到收盘价的对数收益率
        log_return=pl.col("close").log().diff(),
        # Parkinson（1980）：使用最高价与最低价区间
        # Var = (1 / 4*ln(2)) * (ln(H/L))^2
        rv_parkinson=((pl.col("high") / pl.col("low")).log().pow(2) / (4.0 * np.log(2))).sqrt()
        * np.sqrt(252),
        # Garman-Klass（1980）：使用 OHLC
        # Var = 0.5 * (ln(H/L))^2 - (2*ln(2) - 1) * (ln(C/O))^2
        rv_garman_klass=(
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - (2.0 * np.log(2) - 1.0) * (pl.col("close") / pl.col("open")).log().pow(2)
        )
        .clip(lower_bound=0)
        .sqrt()
        * np.sqrt(252),
        # 收盘价到收盘价收益率平方，作为年化波动率代理
        rv_cc=(pl.col("close").log().diff().pow(2)).sqrt() * np.sqrt(252),
    )


spy_rv = compute_range_rv(spy).drop_nulls(subset=["log_return"])
print(f"Range-based RV computed: {len(spy_rv):,} observations")
spy_rv.select(["timestamp", "rv_parkinson", "rv_garman_klass", "rv_cc"]).head(5)

# %% [markdown]
# ### 比较估计量性质
#
# Parkinson 与 Garman-Klass 利用了日内价格区间信息，估计效率高于收盘价到收盘价方法，
# 因而波动率估计更平滑。

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# 转换为 pandas 以便绘图
rv_pd = spy_rv.select(["timestamp", "rv_parkinson", "rv_garman_klass", "rv_cc"]).to_pandas()
rv_pd.set_index("timestamp", inplace=True)

# 使用 21 日滚动均值平滑日频噪声
rv_smooth = rv_pd.rolling(21).mean()

ax = axes[0]
ax.plot(rv_smooth.index, rv_smooth["rv_cc"], label="Close-to-Close", alpha=0.7, linewidth=0.8)
ax.plot(rv_smooth.index, rv_smooth["rv_parkinson"], label="Parkinson", alpha=0.8, linewidth=0.8)
ax.plot(
    rv_smooth.index, rv_smooth["rv_garman_klass"], label="Garman-Klass", alpha=0.8, linewidth=0.8
)
ax.set_title("Range-Based RV Estimators (21-Day Average, Annualized)")
ax.set_ylabel("Volatility")
ax.legend()

# 效率比：Parkinson 相对于收盘价到收盘价估计
ax = axes[1]
efficiency = rv_smooth["rv_parkinson"] / rv_smooth["rv_cc"]
ax.plot(rv_smooth.index, efficiency, linewidth=0.8, color="purple")
ax.axhline(1.0, color="red", linestyle="--", linewidth=0.5)
ax.set_title("Parkinson / Close-to-Close Ratio")
ax.set_ylabel("Ratio")
ax.set_xlabel("Date")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### ml4t-engineer：一次调用五种估计量
#
# 上述手工实现展示 Parkinson 与 Garman-Klass 的内部计算。对于跨多个标的的生产应用，
# `ml4t-engineer` 将五种标准区间估计量实现为 Polars 表达式，其中包括不受漂移影响的
# Rogers-Satchell，以及结合隔夜与日内分量的 Yang-Zhang。

# %%
# realized_volatility() 需要收益率列而不是价格列，因此先计算对数收益率
spy_rv_ml4t = spy.with_columns(
    log_ret=(pl.col("close") / pl.col("close").shift(1)).log(),
).with_columns(
    rv_close=realized_volatility("log_ret", period=20),
    rv_parkinson=parkinson_volatility("high", "low", period=20),
    rv_gk=garman_klass_volatility("open", "high", "low", "close", period=20),
    rv_rs=rogers_satchell_volatility("open", "high", "low", "close", period=20),
    rv_yz=yang_zhang_volatility("open", "high", "low", "close", period=20),
)

# 比较全部估计量
rv_cols = ["rv_close", "rv_parkinson", "rv_gk", "rv_rs", "rv_yz"]
print("=== Range-Based Volatility Estimators (ml4t-engineer) ===")
for col in rv_cols:
    vals = spy_rv_ml4t[col].drop_nulls()
    print(f"  {col:<16}: mean={vals.mean():.4f}, std={vals.std():.4f}")

# %%
fig, ax = plt.subplots(figsize=(14, 5))

rv_pd = spy_rv_ml4t.select(["timestamp"] + rv_cols).drop_nulls().to_pandas().set_index("timestamp")
# 使用滚动平滑提高可读性
rv_smooth = rv_pd.rolling(21).mean()

for col in rv_cols:
    label = col.replace("rv_", "").replace("_", "-").title()
    ax.plot(rv_smooth.index, rv_smooth[col], linewidth=0.8, alpha=0.8, label=label)

ax.set_title("Five Range-Based Volatility Estimators (21-Day Average)")
ax.set_ylabel("Annualized Volatility")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：Yang-Zhang 与 Rogers-Satchell 分别考虑了隔夜跳空和漂移，因此估计效率
# 最高。收盘价到收盘价方法的噪声最大。当数据经常出现隔夜跳空，或标的存在非零漂移时，
# 估计量的选择影响最明显。

# %% [markdown]
# ### 构造 HAR 回归变量
#
# HAR 模型使用三个周期的平均 RV 作为预测变量：
# - $RV^{(d)}_t$：日度（1 日），反映日内交易者行为
# - $RV^{(w)}_t$：周度平均（5 日），反映中期投资者行为
# - $RV^{(m)}_t$：月度平均（22 日），反映机构再平衡行为


# %%
def build_har_features(rv_series: pl.Series, timestamps: pl.Series) -> pl.DataFrame:
    """根据日频 RV 序列构造 HAR 回归变量。

    返回包含日度、周度、月度 RV 及次日目标值的 DataFrame。
    """
    df = pl.DataFrame({"timestamp": timestamps, "rv": rv_series})

    har = df.with_columns(
        # 日度 RV，滞后 1 日以避免前视偏差
        rv_daily=pl.col("rv").shift(1),
        # 周度平均：此前 5 日的滞后均值
        rv_weekly=pl.col("rv").shift(1).rolling_mean(5),
        # 月度平均：此前 22 日的滞后均值
        rv_monthly=pl.col("rv").shift(1).rolling_mean(22),
        # 目标值：次日 RV
        rv_target=pl.col("rv"),
    ).drop_nulls()

    return har


# 使用 Garman-Klass 作为主要 RV 估计量
har_data = build_har_features(spy_rv["rv_garman_klass"], spy_rv["timestamp"])
print(f"HAR dataset: {len(har_data):,} observations")
har_data.head(5)

# %% [markdown]
# ### 使用 OLS 估计 HAR
#
# HAR 虽然源于时间序列建模，但本质上是简单的 OLS 回归。$\beta$ 系数反映当前波动率
# 主要由哪个时间周期主导。


# %%
def fit_har(df: pl.DataFrame) -> dict:
    """使用 OLS 拟合 HAR 模型，并返回系数与诊断信息。"""
    y = df["rv_target"].to_numpy()
    X = np.column_stack(
        [
            np.ones(len(df)),
            df["rv_daily"].to_numpy(),
            df["rv_weekly"].to_numpy(),
            df["rv_monthly"].to_numpy(),
        ]
    )

    # OLS：beta = (X'X)^{-1} X'y
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ beta
    residuals = y - y_hat
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot

    # 标准误
    n, k = X.shape
    mse = ss_res / (n - k)
    se = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
    t_stats = beta / se

    return {
        "intercept": beta[0],
        "beta_daily": beta[1],
        "beta_weekly": beta[2],
        "beta_monthly": beta[3],
        "r_squared": r_squared,
        "se": se,
        "t_stats": t_stats,
        "y_hat": y_hat,
        "residuals": residuals,
    }


har_result = fit_har(har_data)

names = ["Intercept", "beta_daily", "beta_weekly", "beta_monthly"]
horizons = ["daily", "weekly", "monthly"]
har_param_rows = []
for i, name in enumerate(names):
    coef = har_result["intercept"] if i == 0 else har_result[f"beta_{horizons[i - 1]}"]
    har_param_rows.append(
        {
            "parameter": name,
            "estimate": coef,
            "std_err": har_result["se"][i],
            "t_stat": har_result["t_stats"][i],
        }
    )
display(pd.DataFrame(har_param_rows))

print(f"R²: {har_result['r_squared']:.4f}")
print(f"Daily contribution: {har_result['beta_daily']:.3f}")
print(f"Weekly contribution: {har_result['beta_weekly']:.3f}")
print(f"Monthly contribution: {har_result['beta_monthly']:.3f}")

# %% [markdown]
# **解释**：$\beta$ 系数用于分解波动率持续性的来源。较大的 $\beta_m$ 表明长期机构
# 动态占主导；较大的 $\beta_d$ 表明波动率主要由短期冲击驱动。这种分解使 HAR 在解释
# 波动率*为何*处于当前水平时，比 GARCH 更直观。

# %% [markdown]
# ### HAR 与 GARCH 比较
#
# HAR 使用多周期分解，GARCH(1,1) 使用单一指数衰减。下文比较两者的样本外预测精度。

# %%
from arch import arch_model

# 切分训练集与测试集
n = len(har_data)
train_frac = 0.7
n_train = int(n * train_frac)

train_data = har_data.head(n_train)
test_data = har_data.tail(n - n_train)

# 在测试集上进行 HAR 预测；系数只使用训练窗口拟合
har_fit = fit_har(train_data)
X_test = np.column_stack(
    [
        np.ones(len(test_data)),
        test_data["rv_daily"].to_numpy(),
        test_data["rv_weekly"].to_numpy(),
        test_data["rv_monthly"].to_numpy(),
    ]
)
har_forecast = X_test @ np.array(
    [
        har_fit["intercept"],
        har_fit["beta_daily"],
        har_fit["beta_weekly"],
        har_fit["beta_monthly"],
    ]
)

# %%
# GARCH(1,1) 预测
returns_pct = spy_rv["log_return"].to_numpy() * 100  # 按 GARCH 惯例缩放
returns_pd = pd.Series(
    returns_pct,
    index=pd.DatetimeIndex(spy_rv["timestamp"].to_list()),
    name="returns",
)

garch_model = arch_model(returns_pd.iloc[: n_train + 22], mean="Constant", vol="GARCH", p=1, q=1)
garch_fit = garch_model.fit(disp="off")
garch_cond_vol = garch_fit.conditional_volatility * np.sqrt(252) / 100  # 年化并还原尺度

# 对齐长度以便比较
test_rv = test_data["rv_target"].to_numpy()
test_dates = test_data["timestamp"].to_list()

# GARCH 预测取自同一时期
garch_test = garch_cond_vol.values[-len(test_rv) :]
if len(garch_test) < len(test_rv):
    # 如有需要，使用最后一个值填充
    garch_test = np.pad(garch_test, (len(test_rv) - len(garch_test), 0), mode="edge")
garch_test = garch_test[: len(test_rv)]

# 计算 RMSE
rmse_har = np.sqrt(np.mean((har_forecast - test_rv) ** 2))
rmse_garch = np.sqrt(np.mean((garch_test - test_rv) ** 2))
mae_har = np.mean(np.abs(har_forecast - test_rv))
mae_garch = np.mean(np.abs(garch_test - test_rv))

# %%
display(
    pd.DataFrame(
        {
            "metric": ["RMSE", "MAE"],
            "HAR": [rmse_har, mae_har],
            "GARCH": [rmse_garch, mae_garch],
        }
    )
)

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(test_dates, test_rv, label="Actual RV", alpha=0.5, linewidth=0.5)
ax.plot(test_dates, har_forecast, label="HAR", linewidth=1)
ax.plot(test_dates, garch_test, label="GARCH", linewidth=1, alpha=0.8)
ax.set_title("HAR vs GARCH: Out-of-Sample Volatility Forecasts")
ax.set_ylabel("Realized Volatility (ann.)")
ax.legend()

# 预测误差
ax = axes[1]
ax.plot(test_dates, har_forecast - test_rv, label="HAR Error", linewidth=0.5, alpha=0.7)
ax.plot(test_dates, garch_test - test_rv, label="GARCH Error", linewidth=0.5, alpha=0.7)
ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
ax.set_title("Forecast Errors")
ax.set_ylabel("Error")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 滚动估计 HAR
#
# 生产环境应在滚动窗口上定期重估 HAR 系数。$\beta$ 系数本身也可以作为缓慢变化的特征，
# 用于判断当前波动率动态由哪个周期主导。

# %%
WINDOW = 504  # 约 2 年训练数据
STEP = 22  # 每月重估

rolling_betas = []
rolling_dates = []

for start in range(0, len(har_data) - WINDOW, STEP):
    window_data = har_data.slice(start, WINDOW)
    result = fit_har(window_data)
    mid_date = window_data["timestamp"][WINDOW // 2]
    rolling_betas.append(
        {
            "timestamp": window_data["timestamp"][-1],
            "beta_daily": result["beta_daily"],
            "beta_weekly": result["beta_weekly"],
            "beta_monthly": result["beta_monthly"],
            "r_squared": result["r_squared"],
        }
    )

rolling_df = pl.DataFrame(rolling_betas)

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

roll_pd = rolling_df.to_pandas().set_index("timestamp")

ax = axes[0]
ax.plot(roll_pd.index, roll_pd["beta_daily"], label="β_daily", linewidth=1)
ax.plot(roll_pd.index, roll_pd["beta_weekly"], label="β_weekly", linewidth=1)
ax.plot(roll_pd.index, roll_pd["beta_monthly"], label="β_monthly", linewidth=1)
ax.set_title("Rolling HAR Coefficients (2-Year Window)")
ax.set_ylabel("β Coefficient")
ax.legend()

ax = axes[1]
ax.fill_between(roll_pd.index, 0, roll_pd["r_squared"], alpha=0.3)
ax.plot(roll_pd.index, roll_pd["r_squared"], linewidth=1)
ax.set_title("Rolling HAR R²")
ax.set_ylabel("R²")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 波动率期限结构特征
#
# 短期 RV 与长期 RV 的比值反映波动率期限结构，可用于判断波动率预期是上升
# （backwardation）还是下降（contango）。

# %%
vol_term = (
    spy_rv.with_columns(
        rv_d=pl.col("rv_garman_klass"),
        rv_w=pl.col("rv_garman_klass").rolling_mean(5),
        rv_m=pl.col("rv_garman_klass").rolling_mean(22),
    )
    .with_columns(
        # 期限结构：日度/月度比值
        vol_term_structure=pl.col("rv_d") / pl.col("rv_m"),
    )
    .drop_nulls(subset=["vol_term_structure"])
)

vt_pd = vol_term.select(["timestamp", "vol_term_structure"]).to_pandas().set_index("timestamp")

# %%
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(vt_pd.index, vt_pd["vol_term_structure"], linewidth=0.5, alpha=0.5)
ax.plot(vt_pd.index, vt_pd["vol_term_structure"].rolling(21).mean(), linewidth=1, color="red")
ax.axhline(1.0, color="black", linestyle="--", linewidth=0.5)
ax.set_title("Volatility Term Structure (Daily / Monthly RV)")
ax.set_ylabel("Ratio")
ax.set_xlabel("Date")
ax.fill_between(
    vt_pd.index,
    1.0,
    vt_pd["vol_term_structure"].rolling(21).mean(),
    where=vt_pd["vol_term_structure"].rolling(21).mean() > 1.0,
    alpha=0.2,
    color="red",
    label="Backwardation (short > long)",
)
ax.fill_between(
    vt_pd.index,
    1.0,
    vt_pd["vol_term_structure"].rolling(21).mean(),
    where=vt_pd["vol_term_structure"].rolling(21).mean() <= 1.0,
    alpha=0.2,
    color="blue",
    label="Contango (short < long)",
)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# %% [markdown]
# # 第二部分：Hurst Exponent 与粗糙波动率
#
# Hurst exponent $H \in (0, 1)$ 用于衡量增量的尺度行为：
#
# - $H < 0.5$：反持续（粗糙），增量负相关
# - $H = 0.5$：Brownian motion，增量不相关
# - $H > 0.5$：持续（趋势），增量正相关
#
# 对**收益率**计算 $H$，可以区分趋势与均值回归状态；对**对数波动率**计算时，
# $H \approx 0.1$ 反映“粗糙波动率”现象（Gatheral、Jaisson 与 Rosenbaum，2018）。

# %% [markdown]
# ### 重标极差（R/S）分析
#
# 这是估计 $H$ 的经典方法。对于长度为 $n$ 的时间序列：
# 1. 切分为长度为 $s$ 的窗口
# 2. 在每个窗口内，计算相对均值的累积偏差极差 $R$
# 3. 使用标准差 $S$ 标准化
# 4. 根据尺度关系 $\mathbb{E}[R/S] \sim s^H$ 得到 Hurst exponent


# %%
def rescaled_range(series: np.ndarray, min_window: int = 20, max_window: int = None) -> tuple:
    """在多个窗口长度上计算 R/S 统计量。

    返回 (log_sizes, log_rs, H, intercept)，其中 H 为 Hurst exponent。
    """
    n = len(series)
    if max_window is None:
        max_window = n // 4

    # 窗口长度：2 的幂及中间取值
    sizes = []
    s = min_window
    while s <= max_window:
        sizes.append(s)
        s = int(s * 1.5)  # 每次约增加 50%，覆盖更多尺度
    sizes = sorted(set(sizes))

    log_sizes = []
    log_rs = []

    for s in sizes:
        n_windows = n // s
        if n_windows < 2:
            continue

        rs_values = []
        for i in range(n_windows):
            window = series[i * s : (i + 1) * s]
            mean = window.mean()
            deviations = np.cumsum(window - mean)
            R = deviations.max() - deviations.min()
            S = window.std(ddof=1)
            if S > 0:
                rs_values.append(R / S)

        if rs_values:
            log_sizes.append(np.log(s))
            log_rs.append(np.log(np.mean(rs_values)))

    log_sizes = np.array(log_sizes)
    log_rs = np.array(log_rs)

    # 线性回归：log(R/S) = H * log(s) + c
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_sizes, log_rs)

    return log_sizes, log_rs, slope, intercept, r_value**2


# %% [markdown]
# ### 去趋势波动分析（DFA）
#
# 对非平稳序列而言，DFA 通常比 R/S 更稳健。它先移除局部趋势，再计算波动：
# 1. 对中心化后的序列计算累积和，即 profile
# 2. 切分窗口，并在每个窗口内拟合局部多项式趋势
# 3. 计算残差均方根，即波动函数 $F(s)$
# 4. 根据尺度关系 $F(s) \sim s^\alpha$ 得到 DFA exponent，$\alpha \approx H$


# %%
def dfa(series: np.ndarray, min_window: int = 10, max_window: int = None, order: int = 1) -> tuple:
    """执行去趋势波动分析。

    返回 (log_sizes, log_F, alpha)，其中 alpha 约等于 H。
    """
    n = len(series)
    if max_window is None:
        max_window = n // 4

    # 累积和，即 profile
    profile = np.cumsum(series - series.mean())

    sizes = []
    s = min_window
    while s <= max_window:
        sizes.append(s)
        s = int(s * 1.5)
    sizes = sorted(set(sizes))

    log_sizes = []
    log_F = []

    for s in sizes:
        n_windows = n // s
        if n_windows < 2:
            continue

        fluctuations = []
        for i in range(n_windows):
            segment = profile[i * s : (i + 1) * s]
            x = np.arange(s)
            # 拟合多项式趋势
            coeffs = np.polyfit(x, segment, order)
            trend = np.polyval(coeffs, x)
            residual = segment - trend
            fluctuations.append(np.sqrt(np.mean(residual**2)))

        if fluctuations:
            log_sizes.append(np.log(s))
            log_F.append(np.log(np.mean(fluctuations)))

    log_sizes = np.array(log_sizes)
    log_F = np.array(log_F)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_sizes, log_F)

    return log_sizes, log_F, slope, intercept, r_value**2


# %% [markdown]
# ### 收益率与对数波动率的 Hurst Exponent
#
# 在两类序列上计算 $H$，比较其不同行为：
# - **收益率**：通常 $H \approx 0.5$，接近随机游走；偏离 0.5 表示趋势状态
#   （$H > 0.5$）或均值回归状态（$H < 0.5$）
# - **对数波动率**：通常 $H \approx 0.1$，表现粗糙，即波动率冲击突然出现并快速衰减

# %%
returns_np = spy_rv["log_return"].to_numpy()
# 根据 Garman-Klass 得到对数波动率，并使用其增量衡量粗糙度
log_vol_level = np.log(spy_rv["rv_garman_klass"].to_numpy().clip(min=1e-10))
log_vol_incr = np.diff(log_vol_level)  # 对数波动率增量

# 对收益率进行 R/S 分析
rs_sizes_ret, rs_rs_ret, H_rs_ret, _, r2_rs_ret = rescaled_range(returns_np)
# 对对数波动率增量进行 R/S 分析，衡量粗糙度
rs_sizes_vol, rs_rs_vol, H_rs_vol, _, r2_rs_vol = rescaled_range(log_vol_incr)

# 对收益率进行 DFA
dfa_sizes_ret, dfa_F_ret, H_dfa_ret, _, r2_dfa_ret = dfa(returns_np)
# 对对数波动率增量进行 DFA
dfa_sizes_vol, dfa_F_vol, H_dfa_vol, _, r2_dfa_vol = dfa(log_vol_incr)

display(
    pd.DataFrame(
        [
            {
                "series": "Returns",
                "H_RS": H_rs_ret,
                "R²_RS": r2_rs_ret,
                "H_DFA": H_dfa_ret,
                "R²_DFA": r2_dfa_ret,
            },
            {
                "series": "Log-Vol Increments",
                "H_RS": H_rs_vol,
                "R²_RS": r2_rs_vol,
                "H_DFA": H_dfa_vol,
                "R²_DFA": r2_dfa_vol,
            },
        ]
    )
)
print("Returns H ≈ 0.5 confirms near-random-walk behavior.")
print("Log-vol increments H < 0.5 confirms rough volatility (anti-persistent increments).")

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# R/S：收益率
ax = axes[0, 0]
ax.scatter(rs_sizes_ret, rs_rs_ret, s=20, zorder=5)
ax.plot(
    rs_sizes_ret,
    H_rs_ret * rs_sizes_ret + (rs_rs_ret[0] - H_rs_ret * rs_sizes_ret[0]),
    "r--",
    label=f"H = {H_rs_ret:.3f}",
)
ax.set_title("R/S Analysis — Returns")
ax.set_xlabel("log(window size)")
ax.set_ylabel("log(R/S)")
ax.legend()

# R/S：对数波动率
ax = axes[0, 1]
ax.scatter(rs_sizes_vol, rs_rs_vol, s=20, zorder=5)
ax.plot(
    rs_sizes_vol,
    H_rs_vol * rs_sizes_vol + (rs_rs_vol[0] - H_rs_vol * rs_sizes_vol[0]),
    "r--",
    label=f"H = {H_rs_vol:.3f}",
)
ax.set_title("R/S Analysis — Log-Volatility")
ax.set_xlabel("log(window size)")
ax.set_ylabel("log(R/S)")
ax.legend()

# DFA：收益率
ax = axes[1, 0]
ax.scatter(dfa_sizes_ret, dfa_F_ret, s=20, zorder=5)
ax.plot(
    dfa_sizes_ret,
    H_dfa_ret * dfa_sizes_ret + (dfa_F_ret[0] - H_dfa_ret * dfa_sizes_ret[0]),
    "r--",
    label=f"α = {H_dfa_ret:.3f}",
)
ax.set_title("DFA — Returns")
ax.set_xlabel("log(window size)")
ax.set_ylabel("log(F(s))")
ax.legend()

# DFA：对数波动率
ax = axes[1, 1]
ax.scatter(dfa_sizes_vol, dfa_F_vol, s=20, zorder=5)
ax.plot(
    dfa_sizes_vol,
    H_dfa_vol * dfa_sizes_vol + (dfa_F_vol[0] - H_dfa_vol * dfa_sizes_vol[0]),
    "r--",
    label=f"α = {H_dfa_vol:.3f}",
)
ax.set_title("DFA — Log-Volatility")
ax.set_xlabel("log(window size)")
ax.set_ylabel("log(F(s))")
ax.legend()

plt.suptitle("Hurst Exponent: Returns (H ≈ 0.5) vs Log-Vol (H ≈ 0.1)", y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 滚动 Hurst Exponent
#
# Hurst exponent 会随时间变化。在 252 日滚动窗口上计算，可得到反映市场状态切换的
# 缓慢变化特征：
# - **收益率 H > 0.5**：趋势状态，更有利于动量策略
# - **收益率 H < 0.5**：均值回归状态，更有利于反转策略
# - **对数波动率 H 下降**：粗糙度上升，波动率冲击衰减更快

# %%
HURST_WINDOW = 252
HURST_STEP = 5  # 每 5 日计算一次，以降低成本

rolling_hurst = []

for end in range(HURST_WINDOW, len(returns_np), HURST_STEP):
    window_ret = returns_np[end - HURST_WINDOW : end]
    window_vol = log_vol_incr[max(0, end - HURST_WINDOW - 1) : end - 1]

    # 对较短窗口而言，DFA 比 R/S 更稳健
    _, _, h_ret, _, _ = dfa(window_ret, min_window=10, max_window=HURST_WINDOW // 4)
    _, _, h_vol, _, _ = dfa(window_vol, min_window=10, max_window=HURST_WINDOW // 4)

    rolling_hurst.append(
        {
            "timestamp": spy_rv["timestamp"][end],
            "hurst_returns": h_ret,
            "roughness_h": h_vol,
        }
    )

hurst_df = pl.DataFrame(rolling_hurst)
hurst_pd = hurst_df.to_pandas().set_index("timestamp")

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(hurst_pd.index, hurst_pd["hurst_returns"], linewidth=0.8)
ax.axhline(0.5, color="red", linestyle="--", linewidth=0.5, label="H = 0.5 (random walk)")
ax.fill_between(
    hurst_pd.index,
    0.5,
    hurst_pd["hurst_returns"],
    where=hurst_pd["hurst_returns"] > 0.5,
    alpha=0.2,
    color="green",
    label="Trending",
)
ax.fill_between(
    hurst_pd.index,
    0.5,
    hurst_pd["hurst_returns"],
    where=hurst_pd["hurst_returns"] <= 0.5,
    alpha=0.2,
    color="orange",
    label="Mean-reverting",
)
ax.set_title("Rolling Hurst Exponent — Returns (DFA, 252-Day Window)")
ax.set_ylabel("H")
ax.legend(loc="upper right")

ax = axes[1]
ax.plot(hurst_pd.index, hurst_pd["roughness_h"], linewidth=0.8, color="purple")
ax.axhline(0.5, color="red", linestyle="--", linewidth=0.5, label="H = 0.5")
ax.axhline(0.1, color="blue", linestyle=":", linewidth=0.5, label="H = 0.1 (rough)")
ax.set_title("Rolling Roughness — Log-Volatility (DFA, 252-Day Window)")
ax.set_ylabel("H")
ax.set_xlabel("Date")
ax.legend(loc="upper right")

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：收益率的 Hurst exponent 围绕 0.5 波动，持续偏离 0.5 表示市场状态变化。
# 对数波动率的 Hurst 长期明显低于 0.5，从经验上印证了粗糙波动率现象。当粗糙度 $H$
# 进一步降至 0.05-0.1 附近时，波动率冲击更为突发；假设动态平滑的 GARCH 预测可能
# 低估冲击后的波动率衰减速度。

# %% [markdown]
# ### ml4t-engineer：以 Polars 表达式计算 Hurst Exponent
#
# 上述 R/S 与 DFA 手工实现共约 100 行 NumPy 代码。生产流水线可使用
# `hurst_exponent()`，以单个 Polars 表达式计算滚动 Hurst 估计，适合在多个标的上通过
# `with_columns()` 运行。

# %%
spy_hurst = spy.with_columns(
    hurst=hurst_exponent("close", period=252),
)

hurst_vals = spy_hurst["hurst"].drop_nulls()
print(
    f"ml4t-engineer Hurst: mean={hurst_vals.mean():.3f}, "
    f"std={hurst_vals.std():.3f}, "
    f"min={hurst_vals.min():.3f}, max={hurst_vals.max():.3f}"
)

# %% [markdown]
# **说明**：上述库函数对**收盘价**进行 R/S 分析，而前面的手工 DFA 使用**收益率**与
# **对数波动率增量**。输入不同，Hurst 估计自然不同：收盘价版本衡量水平值的持续性，
# 收益率版本衡量变化量的持续性。学习方法与选择适当序列时使用手工实现；当“对价格做
# R/S”的近似可以接受时，在多标的流水线中使用库表达式。

# %% [markdown]
# ## HAR 与 Hurst 特征目录
#
# | 特征 | 来源 | 计算方式 | 更新频率 |
# |------|------|----------|----------|
# | `rv_daily` | 区间估计量 | 日度 Garman-Klass | 每日 |
# | `rv_weekly` | 区间估计量 | 5 日平均 | 每日 |
# | `rv_monthly` | 区间估计量 | 22 日平均 | 每日 |
# | `daily_contribution` | HAR | β_d 系数 | 每周/每月 |
# | `monthly_contribution` | HAR | β_m 系数 | 每周/每月 |
# | `vol_term_structure` | RV 比值 | rv_daily / rv_monthly | 每日 |
# | `hurst_exponent` | 收益率 DFA | 252 日滚动 | 每周 |
# | `roughness_h` | 对数波动率 DFA | 252 日滚动 | 每周 |

# %% [markdown]
# ## 多资产应用
#
# 为多只 ETF 计算 HAR 特征与 Hurst exponent，观察波动率动态的截面差异。


# %%
def compute_features_for_symbol(symbol: str, etf_df: pl.DataFrame) -> dict | None:
    """计算单个标的的 HAR 与 Hurst 特征。"""
    sym_data = etf_df.filter(pl.col("symbol") == symbol).sort("timestamp")
    if len(sym_data) < 600:
        return None

    # 基于价格区间的 RV
    sym_rv = compute_range_rv(sym_data).drop_nulls(subset=["log_return"])
    if len(sym_rv) < 300:
        return None

    # HAR 估计
    har = build_har_features(sym_rv["rv_garman_klass"], sym_rv["timestamp"])
    if len(har) < 100:
        return None

    try:
        har_fit = fit_har(har)
    except Exception:
        return None

    # 全样本 Hurst
    returns = sym_rv["log_return"].to_numpy()
    log_v = np.log(sym_rv["rv_garman_klass"].to_numpy().clip(min=1e-10))
    log_v_incr = np.diff(log_v)

    try:
        _, _, h_ret, _, _ = dfa(returns, min_window=10)
        _, _, h_vol, _, _ = dfa(log_v_incr, min_window=10)
    except Exception:
        h_ret, h_vol = np.nan, np.nan

    return {
        "symbol": symbol,
        "n_obs": len(sym_rv),
        "beta_daily": har_fit["beta_daily"],
        "beta_weekly": har_fit["beta_weekly"],
        "beta_monthly": har_fit["beta_monthly"],
        "har_r2": har_fit["r_squared"],
        "hurst_returns": h_ret,
        "roughness_h": h_vol,
    }


# 处理全部标的
etf_filtered = etf_data.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END)).sort(
    "timestamp"
)

symbols = etf_filtered["symbol"].unique().sort().to_list()

results = []
for sym in symbols:
    r = compute_features_for_symbol(sym, etf_filtered)
    if r is not None:
        results.append(r)

multi_df = pl.DataFrame(results)
print(f"\nComputed features for {len(multi_df)} / {len(symbols)} symbols")

# %%
# 为提高可读性，按 HAR R² 取前 N 个标的。约 100 只 ETF 的水平柱状图会使纵轴标签相互
# 重叠；选取两端样本仍能保留截面模式
TOP_N = 20
multi_pd_full = multi_df.to_pandas().set_index("symbol")
top_by_r2 = multi_pd_full.nlargest(TOP_N, "har_r2").sort_values("har_r2")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# HAR R²
ax = axes[0, 0]
top_by_r2["har_r2"].plot.barh(ax=ax)
ax.set_title(f"HAR R² — Top {TOP_N} Symbols")
ax.set_xlabel("R²")

# Beta 分解，使用相同子样本与顺序
ax = axes[0, 1]
top_by_r2[["beta_daily", "beta_weekly", "beta_monthly"]].plot.barh(stacked=True, ax=ax)
ax.set_title(f"HAR β Decomposition — Top {TOP_N} Symbols")
ax.set_xlabel("β Coefficient")
ax.legend(loc="lower right")

# 收益率 Hurst：以直方图展示完整标的池分布
ax = axes[1, 0]
ax.hist(multi_pd_full["hurst_returns"].dropna(), bins=20, color="green", alpha=0.75)
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.0, label="Random walk (H=0.5)")
ax.set_title(f"Hurst Exponent — Returns ({len(multi_pd_full)} symbols)")
ax.set_xlabel("H")
ax.set_ylabel("count")
ax.legend()

# 对数波动率粗糙度：分布视图
ax = axes[1, 1]
ax.hist(multi_pd_full["roughness_h"].dropna(), bins=20, color="purple", alpha=0.75)
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.0, label="Random walk")
ax.axvline(0.1, color="blue", linestyle=":", linewidth=1.0, label="Rough vol (H≈0.1)")
ax.set_title(f"Roughness — Log-Volatility ({len(multi_pd_full)} symbols)")
ax.set_xlabel("H")
ax.set_ylabel("count")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 保存 HAR 与 Hurst 特征供后续章节使用
#
# 多资产 HAR 系数与 Hurst exponent 将用于：
# - 第 12 章：Gradient Boosting 使用波动率状态特征
# - 第 18 章：根据波动率周期分解确定头寸规模

# %%
from utils.paths import REPO_ROOT, get_case_study_dir

MODEL_DIR = get_case_study_dir("etfs") / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

output_path = MODEL_DIR / "har_hurst_features.parquet"
multi_df.write_parquet(output_path)

print(f"Saved HAR/Hurst features to {output_path}")
print(f"  Shape: {multi_df.shape}")
print(f"  Symbols: {len(multi_df)}")

# %% [markdown]
# ## 要点
#
# 1. **HAR 按周期分解波动率**：日度、周度与月度分量说明当前环境由哪个时间尺度驱动，
#    比 GARCH 的单一指数衰减更易解释
# 2. **区间估计量**（Parkinson、Garman-Klass、Rogers-Satchell、Yang-Zhang）
#    从 OHLC 数据中提取的方差信息多于单独使用收盘价到收盘价收益率
# 3. **收益率的 Hurst exponent** 区分趋势状态（$H > 0.5$）与均值回归状态
#    （$H < 0.5$），可作为策略选择中的缓慢变化特征
# 4. **粗糙波动率**，即对数波动率上 $H \approx 0.1$，表示波动率冲击突然出现，
#    且衰减速度快于平滑波动率模型的预测
# 5. **滚动估计** HAR $\beta$ 与 Hurst 可以生成时变特征；建议按周重估以减少噪声
# 6. **ml4t-engineer** 以 Polars 表达式提供全部五种区间估计量和
#    `hurst_exponent()`；学习时使用手工实现，多标的流水线使用库函数
#
# **前序内容**：`08_garch_volatility` 介绍 GARCH/EGARCH 条件波动率特征。
# **下一步**：`10_uncertainty_features` 介绍 Bayesian 不确定性量化。
