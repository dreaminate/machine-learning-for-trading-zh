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
# # 不确定性特征
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 分别使用 Bayesian 与频率学派方法提取**不确定性特征**。后验分布和预测
# 区间不再只是诊断结果，而是作为机器学习模型的输入。
#
# **学习目标**：
# - 理解“将不确定性作为特征”的原则
# - 实现带滤波后验的滚动前推随机波动率（SV）模型
# - 提取 `vol_posterior_std`、`vol_ci_width`、`vol_of_vol` 与 `vol_persistence`
# - 在对数波动率上计算 ARIMA 预测不确定性，并正确反变换
#
# **教材对应章节**：第 9 章第 9.4 节（不确定性特征）
#
# **前置内容**：`08_garch_volatility` 中的频率学派波动率建模；GARCH 给出点估计，
# 本 notebook 在此基础上加入不确定性量化。已实现波动率估计量见
# `09_har_rough_volatility`。

# %%
"""不确定性特征：滚动前推 SV 后验与 ARIMA 预测区间。"""

from datetime import datetime

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.engineer.features.volatility import garman_klass_volatility
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from data import load_etfs
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
N_DRAWS = 1000
N_TUNE = 2000
N_CHAINS = 2
REFIT_INTERVAL = 63  # 每季度一次，约为 252/4 个交易日
ARIMA_WINDOW = 252
TRAIN_DAYS = 252
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 加载数据

# %%
etfs = load_etfs(symbols=["SPY"])
sp500 = etfs.select(["timestamp", "open", "high", "low", "close"]).sort("timestamp")

start_date = datetime(2015, 1, 1)
end_date = datetime(2024, 12, 31)

sp500 = sp500.filter((pl.col("timestamp") >= start_date) & (pl.col("timestamp") <= end_date))

sp500 = sp500.with_columns(
    returns=pl.col("close").pct_change() * 100,
).drop_nulls()

returns = sp500.to_pandas().set_index("timestamp")["returns"]

print(f"Returns: {len(returns)} observations")
print(f"Date range: {returns.index.min()} to {returns.index.max()}")
print(f"Sample mean: {returns.mean():.4f}%, Sample std: {returns.std():.4f}%")

# %% [markdown]
# ## Garman-Klass 已实现波动率
#
# ARIMA 不确定性预测需要一条波动率目标序列。这里使用 Garman-Klass 估计量
# （Garman 与 Klass，1980），而不是收盘价到收盘价的滚动标准差。GK 同时利用开盘价、
# 最高价、最低价和收盘价，估计效率更高。基于价格区间的估计量完整比较见
# `09_har_rough_volatility`。

# %%
sp500_gk = sp500.with_columns(
    rv_gk_21=garman_klass_volatility("open", "high", "low", "close", period=21),
).drop_nulls(subset=["rv_gk_21"])

rv_gk = sp500_gk.select(["timestamp", "rv_gk_21"]).to_pandas().set_index("timestamp")["rv_gk_21"]

print(f"Garman-Klass RV (21-day): {len(rv_gk)} observations")
print(f"Mean: {rv_gk.mean():.4f}, Std: {rv_gk.std():.4f}")

# %%
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(rv_gk.index, rv_gk.values, linewidth=0.5, alpha=0.8)
ax.set_title("21-Day Garman-Klass Realized Volatility (SPY)")
ax.set_ylabel("Annualized Volatility")
ax.set_xlabel("Date")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 将不确定性作为特征
#
# 在 Bayesian 推断下，任何点估计都可以扩展为分布特征。以 Sharpe Ratio 为例，
# 频率学派估计只给出一个数值，Bayesian 后验则同时反映该数值的不确定程度。同一原则
# 适用于波动率、对冲比率及其他模型参数：后验分布宽度本身就是特征。第 17 章完整介绍
# Bayesian Sharpe 估计；这里将该原则用于波动率与预测。

# %%
freq_sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
print(f"Frequentist Sharpe (annualized): {freq_sharpe:.3f}")
print("A single number with no uncertainty quantification.")
print("The Bayesian version (Chapter 17) produces a full posterior distribution,")
print("yielding credible intervals and probability statements like P(SR > 0).")

# %% [markdown]
# ## 随机波动率模型：滚动前推
#
# 经典 SV 模型将对数波动率设为 AR(1) 过程：
#
# $$\log(\sigma_t) = \mu_h + \phi \cdot (\log(\sigma_{t-1}) - \mu_h) + \sigma_\eta \cdot \eta_t$$
#
# 这里使用 `pm.AR` 和中心化参数形式实现：
# $\tilde{h}_t = \phi \cdot \tilde{h}_{t-1} + \sigma_\eta \cdot \eta_t$
# 其中 $\tilde{h}_t = h_t - \mu_h$。观测模型采用 Student-t 分布而非 Gaussian 分布，
# 以处理金融收益率的肥尾。
#
# ### 滚动前推规程
#
# 为保持时点一致性，在每个季度边界上使用后向训练窗口重新拟合 SV 模型。每次重估时，
# 提取**滤波后的最终状态**，即只以截至该时点的数据为条件、最后一个时间步的后验。
# 两次重估之间沿用最近的后验状态。该流程与 `08_garch_volatility` 中的 GARCH 滚动
# 前推一致，但考虑到 MCMC 成本，重估频率设为季度。

# %% [markdown]
# ### SV 模型设定
#
# 将模型定义为函数，以便在各滚动前推折中复用。


# %%
def fit_sv_model(returns_array, n_draws, n_tune, n_chains):
    """拟合采用 Student-t 观测分布的 AR(1) 随机波动率模型。

    返回 MCMC 轨迹，即 InferenceData 对象。
    """
    with pm.Model() as sv_model:
        mu_h = pm.Normal("mu_h", mu=0, sigma=5)
        phi = pm.Uniform("phi", lower=0, upper=1)
        sigma_eta = pm.Exponential("sigma_eta", lam=2)
        nu = pm.Deterministic("nu", pm.Gamma("nu_minus2", alpha=2, beta=0.1) + 2)

        h_centered = pm.AR(
            "h_centered",
            rho=[phi],
            sigma=sigma_eta,
            init_dist=pm.Normal.dist(0, 1),
            shape=len(returns_array),
        )
        h = pm.Deterministic("h", h_centered + mu_h)
        volatility = pm.Deterministic("volatility", pm.math.exp(h / 2))

        pm.StudentT("obs", nu=nu, mu=0, sigma=volatility, observed=returns_array)

    with sv_model:
        trace = pm.sample(
            n_draws,
            tune=n_tune,
            chains=n_chains,
            cores=1,
            progressbar=False,
            random_seed=SEED,
            target_accept=0.99,
        )
    return trace


# %% [markdown]
# ### 执行滚动前推
#
# 每隔 `REFIT_INTERVAL` 个交易日重估一次，约为每季度一次。每次使用此前
# `TRAIN_DAYS` 个观测训练；两次重估之间沿用训练窗口最终状态的滤波后验。

# %%
forecast_start = len(returns) - TRAIN_DAYS
refit_points = list(range(forecast_start, len(returns), REFIT_INTERVAL))
n_refits = len(refit_points)

print(f"Walk-forward: {n_refits} refits, interval={REFIT_INTERVAL} days")
print(f"Training window: {TRAIN_DAYS} days, forecast horizon: {len(returns) - forecast_start} days")

sv_features_list = []
last_trace = None

# %%
for refit_idx, t in enumerate(refit_points):
    train_start = max(0, t - TRAIN_DAYS)
    train_data = returns.iloc[train_start:t].values

    carry_end = min(t + REFIT_INTERVAL, len(returns))
    carry_dates = returns.index[t:carry_end]

    print(
        f"  Refit {refit_idx + 1}/{n_refits}: train [{train_start}:{t}] ({len(train_data)} obs), "
        f"carry [{t}:{carry_end}] ({len(carry_dates)} days)"
    )

    trace = fit_sv_model(train_data, N_DRAWS, N_TUNE, N_CHAINS)
    last_trace = trace

    # 提取滤波后的最终状态，即训练期最后一个时间步的后验
    vol_final = trace.posterior["volatility"].values[:, :, -1].flatten()
    phi_post = trace.posterior["phi"].values.flatten()
    sigma_eta_post = trace.posterior["sigma_eta"].values.flatten()
    nu_post = trace.posterior["nu"].values.flatten()

    features = {
        "vol_posterior_mean": vol_final.mean(),
        "vol_posterior_std": vol_final.std(),
        "vol_ci_width": np.percentile(vol_final, 97.5) - np.percentile(vol_final, 2.5),
        "vol_of_vol": sigma_eta_post.mean(),
        "vol_persistence": phi_post.mean(),
    }

    # 沿用至下一次重估前的每个交易日
    for dt in carry_dates:
        row = {"timestamp": dt, **features}
        sv_features_list.append(row)

    # 每次重估的诊断信息
    n_div = int(trace.sample_stats["diverging"].values.sum())
    print(
        f"    phi={phi_post.mean():.3f}, sigma_eta={sigma_eta_post.mean():.3f}, "
        f"nu={nu_post.mean():.1f}, divergences={n_div}"
    )

sv_features_df = pd.DataFrame(sv_features_list).set_index("timestamp")
print(f"\nSV features: {len(sv_features_df)} daily observations ({n_refits} refit points)")

# %% [markdown]
# ### MCMC 诊断
#
# 除发散次数外，还需要检查 $\hat{R}$（不同链之间的收敛情况）和有效样本量（ESS）。
# $\hat{R} > 1.05$ 或 ESS 低于 100，说明采样器尚未充分探索后验分布。
#
# SV 模型对 NUTS 一向较难，因为潜在 AR(1) 路径会在 $\phi$、$\sigma_\eta$ 与 252 个
# 潜在状态之间形成漏斗形几何结构。因此，这些参数的 ESS 通常低于识别更充分的
# $\mu_h$ 和 $\nu$。这也是实际运行时必须考虑的问题：生产级 SV 实现经常采用粒子
# MCMC 或 Sequential Monte Carlo，而不是 NUTS，以处理这种几何结构。

# %%
# 最近一次重估的诊断
diag_vars = ["phi", "sigma_eta", "mu_h", "nu"]
summary = az.summary(last_trace, var_names=diag_vars)
display(summary)

n_divergences = int(last_trace.sample_stats["diverging"].values.sum())
print(f"\nDivergences: {n_divergences}")

# %% [markdown]
# ### 滚动前推 SV 特征
#
# 图中为分段常数特征，每季度重估时更新一次。这与生产规程一致：两次重估之间，
# 特征沿用最近一次滤波状态。

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
wf_dates = sv_features_df.index
ax.plot(
    returns.loc[wf_dates].index,
    returns.loc[wf_dates].values,
    linewidth=0.4,
    alpha=0.6,
    label="Returns",
)
ax.fill_between(
    wf_dates,
    -2 * sv_features_df["vol_posterior_mean"],
    2 * sv_features_df["vol_posterior_mean"],
    alpha=0.3,
    color="red",
    label="±2σ (filtered)",
)
ax.set_title("Returns with Walk-Forward Volatility Bands")
ax.set_ylabel("Return (%)")
ax.legend()

ax = axes[1]
ax.plot(
    wf_dates,
    sv_features_df["vol_posterior_mean"],
    linewidth=1.5,
    label="Posterior mean (filtered)",
    drawstyle="steps-post",
)
ax.fill_between(
    wf_dates,
    sv_features_df["vol_posterior_mean"] - sv_features_df["vol_ci_width"] / 2,
    sv_features_df["vol_posterior_mean"] + sv_features_df["vol_ci_width"] / 2,
    alpha=0.3,
    label="95% CI width",
)
for rp in refit_points:
    if rp < len(returns):
        ax.axvline(returns.index[rp], color="gray", linestyle=":", linewidth=0.5)
ax.set_title("Filtered Posterior Volatility (Step-Function at Refit Points)")
ax.set_ylabel("Volatility (%)")
ax.set_xlabel("Date")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：阶梯函数反映 SV 特征在季度重估时的变化。由于每日运行 MCMC 的成本过高，
# 两次重估之间特征保持不变。置信区间宽度随重估时点变化，在不确定性较高的时期扩大。

# %% [markdown]
# ### 参数后验（最近一次重估）

# %%
phi_samples = last_trace.posterior["phi"].values.flatten()
sigma_eta_samples = last_trace.posterior["sigma_eta"].values.flatten()
mu_h_samples = last_trace.posterior["mu_h"].values.flatten()
nu_samples = last_trace.posterior["nu"].values.flatten()

print("=== SV Parameter Posteriors (Last Refit) ===")
print(f"phi (persistence):     mean={phi_samples.mean():.3f}, std={phi_samples.std():.3f}")
print(
    f"sigma_eta (vol-of-vol): mean={sigma_eta_samples.mean():.3f}, std={sigma_eta_samples.std():.3f}"
)
print(f"mu_h (mean log-vol):   mean={mu_h_samples.mean():.3f}, std={mu_h_samples.std():.3f}")
print(f"nu (Student-t df):     mean={nu_samples.mean():.1f}, std={nu_samples.std():.1f}")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, samples, label, title in zip(
    axes,
    [phi_samples, sigma_eta_samples, mu_h_samples, nu_samples],
    ["φ (persistence)", "σ_η (vol-of-vol)", "μ_h (mean log-vol)", "ν (Student-t df)"],
    ["Volatility Persistence", "Volatility of Volatility", "Mean Log-Volatility", "Tail Thickness"],
    strict=False,
):
    ax.hist(samples, bins=30, density=True, alpha=0.7, edgecolor="white")
    ax.axvline(samples.mean(), color="red", linestyle="--", label=f"Mean: {samples.mean():.2f}")
    ax.set_xlabel(label)
    ax.set_title(title)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：$\phi$ 的后验反映波动率持续性。取值接近 1 表示冲击衰减缓慢、聚集性强；
# 较低的取值表示均值回归更快。$\nu$ 的后验反映尾部厚度：取值约为 4-6 时，Student-t
# 通常明显优于 Gaussian（$\nu \to \infty$）；取值高于 30 则说明 Gaussian 已较为充分。
# $\sigma_\eta$（波动率的波动率）与 $\phi$ 均按季度重估，作为缓慢变化的特征。

# %% [markdown]
# ### 可扩展性
#
# 基于完整 MCMC 的 SV 适用于几十只资产的小型标的池。对于 1,000 只以上资产的大型
# 面板，可采用以下替代方案：
# - **行业汇总**：在行业 ETF 上运行 SV，再将不确定性特征映射到行业成分
# - **变分推断**：`pm.fit()` 速度更快，但后验精度较低
# - **GARCH 基准叠加 SV**：只在投资组合层面的风险估计中使用 SV
#
# 不同标的池规模的建议见教材第 9.4 节。

# %% [markdown]
# ## 对数波动率上的 ARIMA 预测不确定性
#
# ARIMA 除点预测外，还能给出预测区间。这里对**对数波动率**而非原始波动率建模，
# 原因有二：
#
# 1. 对数变换保证反变换后的预测为正，因为波动率不能为负
# 2. 对数波动率上的 ARIMA 残差更接近 Gaussian，有助于提高区间覆盖率
#
# 反变换利用对数正态分布性质：$\exp(\mu_f)$ 给出原尺度上的预测**中位数**，而不是
# 均值 $\exp(\mu_f + \sigma_f^2/2)$。预测区间为
# $[\exp(\mu_f - z \cdot \sigma_f),\; \exp(\mu_f + z \cdot \sigma_f)]$.
# 该中位数和区间均为精确变换，并非近似值。

# %% [markdown]
# ### ARIMA 拟合前诊断
#
# 拟合前先确认对数波动率平稳，即 d=0，并检查自相关结构。

# %%
log_rv = np.log(rv_gk.clip(lower=1e-8))

stat_check = analyze_stationarity(log_rv.dropna().values)
acf_analysis = analyze_autocorrelation(log_rv.dropna().values)

print("=== Pre-ARIMA Diagnostics (log Garman-Klass RV) ===")
print(f"Stationarity: {stat_check.consensus} (agreement: {stat_check.agreement_score:.2f})")
print(f"Suggested ARIMA order: {acf_analysis.suggested_arima_order}")

# %% [markdown]
# ### 使用 Nixtla 选择阶数并进行滚动预测
#
# 首先在第一个训练窗口上使用 Nixtla 的 `AutoARIMA`（C 编译实现，按 AIC 选择阶数）
# 选择 (p, d, q)，随后为提高速度，使用 Nixtla `ARIMA` 以固定阶数滚动预测。模型在
# $\log(\text{RV}_{GK})$ 上运行，预测完成后再反变换至原尺度。
#
# $\exp(\hat{\mu}_f)$ 给出原尺度上的预测**中位数**，而不是均值
# $\exp(\hat{\mu}_f + \hat{\sigma}_f^2/2)$；用于头寸规模控制时，中位数更稳健。

# %%
from statsforecast.models import ARIMA as NixtlaARIMA

log_rv_clean = log_rv.dropna()

# 第一步：在首个训练窗口上使用 AutoARIMA 选择阶数
first_window_df = pd.DataFrame(
    {
        "unique_id": "SPY",
        "ds": log_rv_clean.index[:ARIMA_WINDOW],
        "y": log_rv_clean.values[:ARIMA_WINDOW],
    }
)

sf_auto = StatsForecast(models=[AutoARIMA(season_length=1)], freq="B", n_jobs=1)
sf_auto.fit(first_window_df)
selected_order = sf_auto.fitted_[0, 0].model_["arma"]
p, q, P, Q, s, d, D = selected_order
print(f"AutoARIMA selected: ARIMA({p},{d},{q})")

# %%
# 第二步：使用固定阶数进行滚动预测，以提高速度
n_total = len(log_rv_clean)
n_windows = n_total - ARIMA_WINDOW

arima_input = pd.DataFrame(
    {
        "unique_id": "SPY",
        "ds": log_rv_clean.index,
        "y": log_rv_clean.values,
    }
)

sf = StatsForecast(
    models=[NixtlaARIMA(order=(p, d, q), season_length=1)],
    freq="B",
    n_jobs=1,
)
cv_result = sf.cross_validation(
    df=arima_input,
    h=1,
    step_size=1,
    n_windows=n_windows,
    level=[95],
)

# 从对数尺度反变换至原尺度
col = "ARIMA"
arima_df = pd.DataFrame(
    {
        "timestamp": cv_result["ds"].values,
        "arima_forecast": np.exp(cv_result[col].values),
        "arima_lo_95": np.exp(cv_result[f"{col}-lo-95"].values),
        "arima_hi_95": np.exp(cv_result[f"{col}-hi-95"].values),
        "actual": np.exp(cv_result["y"].values),
    }
)
arima_df["arima_ci_width"] = arima_df["arima_hi_95"] - arima_df["arima_lo_95"]
arima_df["forecast_uncertainty_ratio"] = arima_df["arima_ci_width"] / arima_df["arima_forecast"]

# 根据原尺度置信区间宽度计算预测标准差，可稳健处理对数尺度下的负区间端点
arima_df["arima_forecast_std"] = arima_df["arima_ci_width"] / (2 * 1.96)

arima_df = arima_df.set_index("timestamp")

print(f"ARIMA({p},{d},{q}) forecast features: {len(arima_df)} observations")

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

ax = axes[0]
ax.plot(
    arima_df.index,
    arima_df["arima_forecast"],
    linewidth=0.8,
    label=f"ARIMA({p},{d},{q}) forecast (median)",
)
ax.plot(arima_df.index, arima_df["actual"], linewidth=0.5, alpha=0.5, label="Actual GK RV")
ax.fill_between(
    arima_df.index,
    arima_df["arima_forecast"] - 1.96 * arima_df["arima_forecast_std"],
    arima_df["arima_forecast"] + 1.96 * arima_df["arima_forecast_std"],
    alpha=0.2,
    label="95% PI",
)
ax.set_title(f"ARIMA({p},{d},{q}) Forecast on Garman-Klass RV (Log-Normal Back-Transform)")
ax.set_ylabel("Annualized Volatility")
ax.legend()

ax = axes[1]
ax.plot(arima_df.index, arima_df["arima_forecast_std"], linewidth=0.8, color="orange")
ax.set_title("Forecast Standard Error on Log Scale (arima_forecast_std)")
ax.set_ylabel("Log-Scale Std Error")

ax = axes[2]
ax.plot(arima_df.index, arima_df["forecast_uncertainty_ratio"], linewidth=0.8, color="purple")
ax.axhline(
    arima_df["forecast_uncertainty_ratio"].median(),
    color="red",
    linestyle="--",
    linewidth=0.5,
    label=f"Median: {arima_df['forecast_uncertainty_ratio'].median():.2f}",
)
ax.set_title("Forecast Uncertainty Ratio (CI Width / Forecast Level)")
ax.set_ylabel("Ratio")
ax.set_xlabel("Date")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：COVID 冲击、2022 年加息等高波动期，预测标准误会明显上升，这正是模型
# 置信度最低的阶段。对数正态反变换在原尺度上产生非对称预测区间：上侧更宽，因为
# 波动率上升没有上限，而下限为零。当前阶数由 AutoARIMA 在首个窗口上选择；定期
# 重新选择阶数有助于应对结构变化。

# %% [markdown]
# ## 特征汇总

# %%
print("SV Uncertainty Features (Walk-Forward):")
display(sv_features_df.describe().round(4))

print("ARIMA Uncertainty Features (AutoARIMA on Log-Vol):")
display(
    arima_df[["arima_forecast_std", "arima_ci_width", "forecast_uncertainty_ratio"]]
    .describe()
    .round(4)
)

# %% [markdown]
# ### 生产应用说明
#
# 上述滚动前推规程符合生产应用模式：SV 特征在定期边界上重估，并在两次重估之间沿用。
# ARIMA 特征的日更成本很低，只需在滚动窗口上重估并调用 `get_forecast()`。
#
# 进一步用于生产环境时，可考虑：
# - **粒子滤波**：无需完整重跑 MCMC 即可在线更新后验，适合在季度重估之间每日更新 SV
# - AutoARIMA 可以在每个窗口自动重新选择阶数；若需进一步提高滚动预测速度，可在首次
#   选择后固定阶数

# %% [markdown]
# ## 保存不确定性特征

# %%
MODEL_DIR = get_case_study_dir("etfs") / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

arima_save_cols = [
    "arima_forecast",
    "arima_forecast_std",
    "arima_ci_width",
    "forecast_uncertainty_ratio",
]
arima_output = pl.from_pandas(arima_df[arima_save_cols].reset_index())
arima_path = MODEL_DIR / "arima_uncertainty.parquet"
arima_output.write_parquet(arima_path)
print(f"Saved ARIMA uncertainty features to {arima_path}")
print(f"  Shape: {arima_output.shape}")

sv_output = pl.from_pandas(sv_features_df.reset_index())
sv_path = MODEL_DIR / "sv_uncertainty.parquet"
sv_output.write_parquet(sv_path)
print(f"Saved SV uncertainty features to {sv_path}")
print(f"  Shape: {sv_output.shape}")

# %% [markdown]
# ## 要点
#
# 1. **滚动前推 SV 保持时点一致性**：每个训练窗口的滤波最终状态只以历史数据为条件，
#    不同于使用全样本的平滑后验
# 2. **Student-t 观测模型处理肥尾**：估计得到的 $\nu$ 后验可判断 Gaussian 是否充分；
#    取值约为 4-6 时，Student-t 通常能显著改善拟合
# 3. **波动率持续性 $\phi$ 与波动率的波动率 $\sigma_\eta$ 互为补充**：$\phi$ 接近 1
#    表示冲击衰减缓慢，$\sigma_\eta$ 较高表示波动率过程本身不稳定
# 4. **对数波动率 ARIMA 保证预测为正**：对数正态反变换在原尺度上产生精确、非对称的
#    预测区间
# 5. **MCMC 诊断不止发散次数**：$\hat{R}$、ESS 与 $\nu$ 后验都能反映后验可靠性
# 6. **计算成本随标的池规模增长**：完整 MCMC 适合几十只资产；大型面板需要使用
#    变分推断或行业汇总
#
# **前序内容**：`09_har_rough_volatility` 介绍多周期波动率分解。
# **下一步**：`11_hmm_regimes` 使用 Hidden Markov Model 识别市场状态。
