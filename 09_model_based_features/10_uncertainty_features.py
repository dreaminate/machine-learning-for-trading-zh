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
# <a id="uncertainty-features"></a>
#
# # 不确定性特征
#
# **第 9 章 | 第 9.4 节**
#
# **Docker 镜像**：`ml4t`
#
# 本章中的每个模型都会生成一个估计值。若模型还能说明对该估计值有多大把握，就会产生两个特征，其中
# 第二个往往更有用：模型确定的信号与猜测的信号不应按相同仓位交易，只有第二个特征能将两者区分开来。
#
# **学习目标**
#
# - 拟合一个能够输出估计值分布而非单一数值的波动率模型，并将该分布的宽度提取为特征列。
# - 沿样本时间向前重拟合模型，确保后验结果不读取其自身未来数据，并说明当每次拟合需要数分钟时，
#   这一做法的计算成本。
# - 核验生成后验样本的采样器确实收敛，而非想当然地认为其收敛，并了解用于判断的两个数值。
# - 将预测区间转为特征，并识别区间宽度何时反映数据特征、何时反映模型特性。
#
# **书中对应内容**
#
# 第 9 章第 9.4 节（不确定性特征）。
#
# **前置条件**
#
# 先阅读 `08_garch_volatility`，了解点估计波动率模型，以及本 Notebook 因计算成本限制而需采用的前向
# 滤波近似方法；再阅读 `09_har_rough_volatility`，了解此处作为预测目标的 Garman-Klass 估计量。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""不确定性特征：将后验宽度和预测区间作为特征列。"""

import logging
import warnings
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
from ml4t.diagnostic.logging import LogLevel, configure_logging
from ml4t.engineer.features.volatility import garman_klass_volatility
from statsforecast import StatsForecast
from statsforecast.models import ARIMA, AutoARIMA
from statsmodels.tools.sm_exceptions import InterpolationWarning

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# KPSS p 值从已发表的表格中查得，超出范围时会在边界饱和。检验返回的 p 值已体现这一点，下方会据此
# 解读结果。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)
configure_logging(LogLevel.WARNING)  # 诊断程序库会以 INFO 级别记录每项检验
# 线搜索是优化器的一个步骤，并非对后验分布的描述；每次拟合时，它会重复数千次报告未收敛。此处只屏蔽
# 两条指定提示，因此溢出、除零和无效值警告仍会显示。
warnings.filterwarnings(
    "ignore", message="The line search algorithm did not converge", category=RuntimeWarning
)
warnings.filterwarnings(
    "ignore",
    message="Rounding errors prevent the line search from converging",
    category=RuntimeWarning,
)
# PyTensor 在导入时会提示是否找到 BLAS 程序库。这只是机器环境信息，每次运行都会重复出现，与模型无关。
warnings.filterwarnings("ignore", message="PyTensor could not link to a BLAS", category=UserWarning)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
N_DRAWS = 1000
N_TUNE = 2000
N_CHAINS = 2
REFIT_INTERVAL = 63  # 两次重拟合间隔的交易时段数：约一个季度
TRAIN_DAYS = 252  # 每次拟合读取的交易时段数：约一年
ARIMA_WINDOW = 252
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# SPY 日线数据，收益以百分比表示；下半部分的预测目标为 Garman-Klass 波动率。`09_har_rough_volatility`
# 中会将该估计量与其他方法比较；此处使用它，是因为它利用完整日线，而非只使用收盘价。

# %%
SESSIONS_PER_YEAR = 252
VOLATILITY_WINDOW = 21

spy = (
    load_etfs(symbols=["SPY"])
    .select(["timestamp", "open", "high", "low", "close"])
    .filter(pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d").date())
    .filter(pl.col("timestamp") <= datetime.strptime(END_DATE, "%Y-%m-%d").date())
    .sort("timestamp")
    .with_columns(
        returns=pl.col("close").pct_change() * 100,
        volatility=garman_klass_volatility(
            "open", "high", "low", "close", period=VOLATILITY_WINDOW
        ),
    )
    .drop_nulls()
)

frame = spy.to_pandas().set_index("timestamp")
returns = frame["returns"]
realized_volatility = frame["volatility"]

print(f"SPY: {len(frame):,} sessions, {frame.index.min().date()} to {frame.index.max().date()}")
print(f"Daily return: mean {returns.mean():.4f} percent, standard deviation {returns.std():.4f}")
print(
    f"Garman-Klass volatility over {VOLATILITY_WINDOW} sessions: mean {realized_volatility.mean():.4f}"
)

# %% [markdown]
# <a id="what-an-uncertainty-feature-is"></a>
#
# ## 不确定性特征的含义
#
# 模型可以生成多种统计量。通过最大似然法估计时，结果是一个数值；通过后验采样估计时，结果是一个分布。
# 分布宽度就是第二个量，它会随着时间变化，且变化原因可能不同于点估计。一百个交易时段计算出的 Sharpe
# 比率，即使数值与一千个交易时段计算的一样，含义也可能完全不同。
#
# 下方示例是最简单的情况：整个样本只有一个 Sharpe 比率数值，没有任何信息说明它可能偏离真实值多远。
# 第 17 章将完整介绍贝叶斯方法。本 Notebook 将相同思路应用于波动率；由于估计量本身会变化，此处获取
# 不确定性信息的价值更高。

# %%
sharpe = returns.mean() / returns.std() * np.sqrt(SESSIONS_PER_YEAR)
print(f"Sharpe ratio over the whole sample: {sharpe:.3f}")
print(f"Sessions it was computed from: {len(returns):,}")

# %% [markdown]
# <a id="a-volatility-model-that-returns-a-distribution"></a>
#
# ## 输出分布的波动率模型
#
# **随机波动率**模型将对数波动率视为遵循自身自回归过程的隐变量序列，并将收益视为以该隐序列为尺度
# 抽取的样本：
#
# $$\log \sigma_t = \mu_h + \phi\,(\log \sigma_{t-1} - \mu_h) + \sigma_\eta\,\eta_t$$
#
# 该模型与 GARCH 的区别在于未知量不同。GARCH 将方差表示为过去收益的确定性函数，因此给定参数后，
# 方差路径也随之确定。随机波动率模型则认为方差本身含噪声，因此即使参数已知，方差路径仍存在不确定性；
# 拟合后每个交易时段都会得到一个分布，而非单一数值。
#
# 三个参数构成该模型。$\phi$ 表示波动率的持久性；$\sigma_\eta$ 表示波动率过程本身的变动幅度；
# 观测分布采用 Student-t 而非正态分布，并估计其自由度 $\nu$：较小的 $\nu$ 表示收益尾部比正态分布
# 更厚，较大的 $\nu$ 则表示正态分布已足够。


# %%
def fit_stochastic_volatility(observations: np.ndarray):
    """对自回归随机波动率模型的后验分布进行采样。"""
    with pm.Model():
        mu_h = pm.Normal("mu_h", mu=0, sigma=5)
        phi = pm.Uniform("phi", lower=0, upper=1)
        sigma_eta = pm.Exponential("sigma_eta", lam=2)
        nu = pm.Deterministic("nu", pm.Gamma("nu_minus_two", alpha=2, beta=0.1) + 2)

        centered = pm.AR(
            "centered",
            rho=[phi],
            sigma=sigma_eta,
            init_dist=pm.Normal.dist(0, 1),
            shape=len(observations),
        )
        volatility = pm.Deterministic("volatility", pm.math.exp((centered + mu_h) / 2))
        pm.StudentT("observed_returns", nu=nu, mu=0, sigma=volatility, observed=observations)

        return pm.sample(
            N_DRAWS,
            tune=N_TUNE,
            chains=N_CHAINS,
            cores=1,
            progressbar=False,
            random_seed=SEED,
            target_accept=0.99,
        )


# %% [markdown]
# <a id="refitting-forward-and-what-it-costs"></a>
#
# ## 沿时间前向重拟合及其成本
#
# 每次拟合都需要数分钟，因此下方处理方式受这一耗时制约。模型每季度使用此前一年的收益重新拟合，
# 并从每次拟合中提取两类特征。
#
# **参数**在每次拟合中只对应一个数值：波动率的持久性以及波动率过程本身的变动幅度是窗口的属性，而非
# 单个交易时段的属性。因此，以参数构造的特征列在两次重拟合之间确实保持常数，不会损失信息。
#
# **水平值**则不同。此处提取的是训练窗口最后一个交易时段的后验结果；该滤波量仅以该时点及以前的数据
# 为条件，因此具有因果性。将其沿用一个季度后，它就不再是当前波动率估计：到季度末时，它描述的是三个
# 月前的交易时段。参数特征列可按此方法使用；水平值则参阅 `08_garch_volatility`，该方法可以低成本地
# 在两次重拟合之间向前滤波。要在此处实现同样功能，需要使用粒子滤波器；该标准方法不在本 Notebook
# 的范围内。

# %%
forecast_start = len(returns) - TRAIN_DAYS
refit_points = list(range(forecast_start, len(returns), REFIT_INTERVAL))

print(f"Refits: {len(refit_points)}, one every {REFIT_INTERVAL} sessions")
print(f"Each reads the preceding {TRAIN_DAYS} sessions")
print(f"Sessions covered: {len(returns) - forecast_start}")

# %%
posterior_rows = []
traces = []

for index, cut in enumerate(refit_points, start=1):
    training = returns.iloc[max(0, cut - TRAIN_DAYS) : cut].to_numpy()
    trace = fit_stochastic_volatility(training)
    traces.append(trace)

    final_volatility = trace.posterior["volatility"].values[:, :, -1].flatten()
    features = {
        "posterior_mean": float(final_volatility.mean()),
        "posterior_std": float(final_volatility.std()),
        "interval_width": float(np.diff(np.percentile(final_volatility, [2.5, 97.5]))[0]),
        "vol_of_vol": float(trace.posterior["sigma_eta"].values.mean()),
        "persistence": float(trace.posterior["phi"].values.mean()),
        "tail_parameter": float(trace.posterior["nu"].values.mean()),
        "divergences": int(trace.sample_stats["diverging"].values.sum()),
    }
    for stamp in returns.index[cut : min(cut + REFIT_INTERVAL, len(returns))]:
        posterior_rows.append({"timestamp": stamp, "refit": index, **features})

posteriors = pd.DataFrame(posterior_rows).set_index("timestamp")
per_refit = posteriors.groupby("refit").first()
display(per_refit)

# %% [markdown]
# <a id="did-the-sampler-converge"></a>
#
# ## 采样器是否收敛
#
# 只有采样器充分探索了后验分布，该分布才值得解读；有三个数值可用于判断。上方统计的**发散数**表示
# 采样器无法完成的步骤；只要大于零便是警告。$\hat{R}$ 比较链间方差与链内方差，应等于或非常接近 1。
# **有效样本量**表示相关样本相当于多少个独立抽样；为确保后验均值稳定，通常至少需要数百个有效样本。
#
# 该模型对采样器而言较难，原因来自模型结构而非调参：数据无法分别识别持久性、波动率的波动率和隐路径，
# 因此后验中存在一条狭窄的弯曲区域需要采样器沿其采样。与收益能够直接确定的参数相比，预期这两个参数
# 的有效样本量会更低。

# %%
R_HAT_CEILING = 1.01
EFFECTIVE_SAMPLE_FLOOR = 200
DIAGNOSTIC_PARAMETERS = ["phi", "sigma_eta", "mu_h", "nu"]

diagnostics = (
    pd.concat(
        az.summary(trace, var_names=DIAGNOSTIC_PARAMETERS)[
            ["mean", "sd", "r_hat", "ess_bulk", "mcse_mean"]
        ]
        .rename_axis("parameter")
        .assign(refit=index)
        for index, trace in enumerate(traces, start=1)
    )
    .set_index("refit", append=True)
    .reorder_levels(["refit", "parameter"])
    .sort_index()
)
display(diagnostics)

print(f"Parameter fits in total: {len(diagnostics)}")
print(f"Above the r_hat ceiling: {(diagnostics['r_hat'] > R_HAT_CEILING).sum()}")
print(
    f"Below the effective sample floor: {(diagnostics['ess_bulk'] < EFFECTIVE_SAMPLE_FLOOR).sum()}"
)
print(f"Divergences in the worst refit: {posteriors['divergences'].max()}")

# %% [markdown]
# <a id="whether-the-sampler-noise-is-large-enough-to-matter"></a>
#
# ## 采样器噪声是否大到足以影响结果
#
# 这几个参数中的两个会作为特征，因此诊断失败不是关于拟合效果的学术细节，而是决定这一列是否包含有效信息。
# 可以用两个量来界定这个问题。**蒙特卡洛标准误**表示由于抽样次数有限，一次拟合得到的后验均值可能偏离
# 采样器所估计均值的程度；上方按每次重拟合分别报告，因为各次结果不同。**重拟合之间的离散程度**表示
# 特征从一个季度到下一个季度变化多少，也就是模型实际会读取的变化。
#
# 将最大的误差与这一离散程度并列，就能看出抽样误差是否大到足以产生影响。这并不能把变化拆分为信号和
# 噪声：每次拟合的误差是单独的量，而诊断失败的拟合，其误差估计本身也不可靠。

# %%
FEATURE_PARAMETERS = {"phi": "persistence", "sigma_eta": "vol_of_vol"}


def sampling_error_row(name: str, column: str) -> dict:
    """比较噪声最大的拟合所产生的蒙特卡洛误差与所有拟合之间的离散程度。"""
    errors = diagnostics.xs(name, level="parameter")["mcse_mean"]
    spread = per_refit[column].std()
    return {
        "parameter": column,
        "smallest Monte Carlo error across refits": errors.min(),
        "largest Monte Carlo error across refits": errors.max(),
        "spread across refits": spread,
        "ratio of the largest error to the spread": errors.max() / spread,
    }


display(
    pd.DataFrame([sampling_error_row(name, column) for name, column in FEATURE_PARAMETERS.items()])
)

# %% [markdown]
# 将任一参数用作特征前，先查看最后一列。若该比值占 1 的较大一部分，说明仅采样器本身就可能令这一列
# 变化到与季度间变化相当的程度；在这样的分辨率下，季度间的变化路径已不可靠。该比值并未说明路径中有
# 多少是抽样误差；要确定这一点，需要增加抽样次数重新拟合，并观察离散程度是否保持不变。所需抽样次数
# 与误差还需缩小的倍数的平方成正比。
#
# 这是模型本身的性质，而非数据的性质；了解哪些模型具有这一特点很有价值。似然函数中狭窄而弯曲的区域
# 无论采用哪种采样方式，都需要大量抽样才能探索。通常的应对方法包括：对隐路径采用非中心化参数化、显著
# 延长采样链，或改用专为状态空间模型设计而非通用的采样器。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

covered = posteriors.index
ax = axes[0]
ax.plot(
    covered, returns.loc[covered], linewidth=0.5, alpha=0.7, color=COLORS["neutral"], label="Return"
)
ax.fill_between(
    covered,
    -2 * posteriors["posterior_mean"],
    2 * posteriors["posterior_mean"],
    alpha=0.2,
    color=COLORS["blue"],
    label="Twice the carried-forward posterior mean scale",
)
ax.set_ylabel("Percent")
ax.set_title("Returns against twice the scale the model carries for them")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(
    covered,
    posteriors["posterior_mean"],
    linewidth=1.4,
    drawstyle="steps-post",
    color=COLORS["blue"],
    label="Posterior mean",
)
ax.fill_between(
    covered,
    posteriors["posterior_mean"] - posteriors["interval_width"] / 2,
    posteriors["posterior_mean"] + posteriors["interval_width"] / 2,
    step="post",
    alpha=0.3,
    color=COLORS["blue"],
    label="Credible interval width",
)
for cut in refit_points:
    ax.axvline(returns.index[cut], color=COLORS["recede"], linestyle=":", linewidth=0.6)
ax.set_ylabel("Percent per session")
ax.set_xlabel("Session")
ax.set_title("The level is a step function, and each step is a quarter wide")
ax.legend(fontsize=7)

fig.suptitle("What a quarterly refit can and cannot give you")
show_with_alt(
    fig,
    "Two stacked panels over the last year of the sample. The top draws daily returns "
    "against a shaded band at twice the posterior mean of the scale parameter, which steps "
    "to a new level at each refit and does not follow the returns within a quarter. The "
    "bottom draws the "
    "posterior mean as a step function with its credible interval shaded around it and "
    "dotted vertical lines at the refit dates; the steps differ in level and the interval "
    "differs in width between them.",
)

# %% [markdown]
# 下方面板将上一节的论点绘制出来。水平值每季度跳变一次，然后保持不变，因此在一个季度内，它无法说明
# 哪些交易时段波动较大。在这一频率下仍包含信息的是区间宽度相对于水平值的比例，以及参数在各次拟合之间
# 的变化。

# %%
posteriors["relative_width"] = posteriors["interval_width"] / posteriors["posterior_mean"]
display(
    per_refit.assign(relative_width=per_refit["interval_width"] / per_refit["posterior_mean"])[
        ["posterior_mean", "interval_width", "relative_width", "persistence", "vol_of_vol"]
    ]
)

# %% [markdown]
# <a id="the-parameter-posteriors"></a>
#
# ## 参数的后验分布
#
# 四个直方图展示了模型对各参数确定程度的判断。后验分布较窄，说明数据确定了该参数；若后验分布很宽、
# 覆盖了先验分布的大部分范围，则说明数据对该参数提供的信息很少。此时将后验均值当作估计值，实际上只
# 是读出了先验分布。

# %%
POSTERIOR_LABELS = {
    "phi": "Persistence of volatility",
    "sigma_eta": "Volatility of volatility",
    "mu_h": "Mean log-volatility",
    "nu": "Student-t degrees of freedom",
}

fig, axes = plt.subplots(1, len(POSTERIOR_LABELS), figsize=FIGSIZE["dashboard_2x3"])

for ax, (name, label) in zip(axes, POSTERIOR_LABELS.items()):
    samples = traces[-1].posterior[name].values.flatten()
    ax.hist(samples, bins=30, density=True, color=COLORS["blue"])
    ax.axvline(samples.mean(), color=COLORS["negative"], linestyle="--", linewidth=1)
    ax.set_xlabel(label, fontsize=7)
    ax.tick_params(labelsize=6)
axes[0].set_ylabel("Density")

fig.suptitle("How much the data determined each parameter")
show_with_alt(
    fig,
    "Four histograms of the posterior draws from the most recent fit, one per parameter, "
    "each with a dashed line at its mean. The persistence and the mean log-volatility are "
    "concentrated; the volatility of volatility is narrower still; the Student-t degrees of "
    "freedom is broad and skewed to the right, spanning a wide range of values.",
)

# %% [markdown]
# 自由度的后验分布尤其需要仔细解读。自由度下界为 2，上界则不受限制；取值很大时，Student-t 分布会
# 趋近正态分布。因此，右侧长尾较宽意味着数据不能排除正态分布，而不意味着收益尾部较厚；对于这种形状
# 的分布，均值不是一个好的概括指标。

# %% [markdown]
# <a id="forecast-intervals-as-a-feature"></a>
#
# ## 将预测区间作为特征
#
# 本 Notebook 中的第二种不确定性来源，计算成本更低，性质也不同。ARIMA 预测会给出预测区间；模型对近期
# 历史数据拟合得越差，区间就越宽。几乎不增加成本，每个交易时段都能得到该区间，这与上面的采样器形成
# 了相反的取舍。
#
# 模型拟合的是波动率的**对数**，原因有二：对数尺度上的预测经过指数变换后必为正数，而波动率必须为正；
# 此外，对数波动率模型的残差比波动率模型的残差更接近正态分布，而预测区间的构造正是基于这一假设。
#
# 这里的反变换是精确的，而非近似；应明确它的含义。若对数尺度上的预测服从均值为 $\mu$、标准差为 $s$
# 的正态分布，则原始尺度上的 $e^{\mu}$ 是**中位数**，而 $e^{\mu + s^2/2}$ 是均值。将对数尺度区间
# 的端点分别取指数，就能得到原始尺度上覆盖率完全等于所声明值的区间。该区间以中位数为中心并不对称，
# 上侧比下侧宽；对于下界为零、上界无限的量，这种形状是恰当的。

# %%
log_volatility = np.log(realized_volatility.clip(lower=1e-8))

stationarity = analyze_stationarity(log_volatility.dropna().to_numpy())
autocorrelation = analyze_autocorrelation(log_volatility.dropna().to_numpy())

display(stationarity.summary_df)
print(f"Consensus: {stationarity.consensus}, agreement {stationarity.agreement_score:.2f}")
print(f"Order suggested from the correlogram: {autocorrelation.suggested_arima_order}")

# %% [markdown]
# 三种检验结果并不一致；这在此处是有用的结果，而非障碍。它们的分歧恰好在于差分阶数，因此这里不选用
# 某个检验的结果，而是根据第一个训练窗口上的信息准则确定阶数，并在之后保持固定。下方会打印所选阶数。

# %%
NIXTLA_FREQUENCY = "B"
CONFIDENCE = 95
Z_SCORE = 1.959964

series = pd.DataFrame(
    {
        "unique_id": "SPY",
        "ds": log_volatility.dropna().index,
        "y": log_volatility.dropna().to_numpy(),
    }
)

selector = StatsForecast(models=[AutoARIMA(season_length=1)], freq=NIXTLA_FREQUENCY, n_jobs=1)
selector.fit(series.head(ARIMA_WINDOW))
p, q, _seasonal_p, _seasonal_q, _season, d, _seasonal_d = selector.fitted_[0, 0].model_["arma"]
print(f"Order selected on the first {ARIMA_WINDOW} sessions: ARIMA({p}, {d}, {q})")

# %%
rolling = StatsForecast(
    models=[ARIMA(order=(p, d, q), season_length=1)], freq=NIXTLA_FREQUENCY, n_jobs=1
).cross_validation(
    df=series, h=1, step_size=1, n_windows=len(series) - ARIMA_WINDOW, level=[CONFIDENCE]
)

forecasts = pd.DataFrame(
    {
        "timestamp": rolling["ds"].to_numpy(),
        # 对数尺度上的区间是对称的，因此区间宽度的一半除以 z 分数就是预测标准差。反变换后，这个量不再保留。
        "log_forecast_std": (
            rolling[f"ARIMA-hi-{CONFIDENCE}"].to_numpy()
            - rolling[f"ARIMA-lo-{CONFIDENCE}"].to_numpy()
        )
        / (2 * Z_SCORE),
        "median_forecast": np.exp(rolling["ARIMA"].to_numpy()),
        "lower": np.exp(rolling[f"ARIMA-lo-{CONFIDENCE}"].to_numpy()),
        "upper": np.exp(rolling[f"ARIMA-hi-{CONFIDENCE}"].to_numpy()),
        "actual": np.exp(rolling["y"].to_numpy()),
    }
).set_index("timestamp")

forecasts["interval_ratio"] = forecasts["upper"] / forecasts["lower"]
forecasts["interval_width"] = forecasts["upper"] - forecasts["lower"]

print(f"One-step forecasts: {len(forecasts):,}")
print(
    "Coverage of the stated interval: "
    f"{((forecasts['actual'] >= forecasts['lower']) & (forecasts['actual'] <= forecasts['upper'])).mean():.1%}"
    f", against the {CONFIDENCE}% claimed"
)

# %% [markdown]
# 覆盖率一行检验了预测区间本来应满足的条件，也是本节唯一能说明不确定性估计是否可靠的数值。若区间包含
# 实际结果的频率远高于其声称的覆盖率，区间就太宽；若包含频率更低，区间就太窄。无论哪种情况，区间宽度
# 都不能代表它声称的量。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.fill_between(
    forecasts.index,
    forecasts["lower"],
    forecasts["upper"],
    alpha=0.25,
    color=COLORS["blue"],
    label=f"{CONFIDENCE} percent interval",
)
ax.plot(
    forecasts.index,
    forecasts["actual"],
    linewidth=0.5,
    alpha=0.7,
    color=COLORS["neutral"],
    label="Realized",
)
ax.plot(
    forecasts.index,
    forecasts["median_forecast"],
    linewidth=0.8,
    color=COLORS["blue"],
    label="Median forecast",
)
ax.set_ylabel("Annualized volatility")
ax.set_title("Forecast and interval, back-transformed from the log scale")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(forecasts.index, forecasts["log_forecast_std"], linewidth=0.8, color=COLORS["amber"])
ax.set_ylabel("Log points")
ax.set_title("Forecast standard deviation, on the scale where it is one")

ax = axes[2]
ax.plot(forecasts.index, forecasts["interval_ratio"], linewidth=0.8, color=COLORS["copper"])
ax.set_ylabel("Upper over lower")
ax.set_xlabel("Session")
ax.set_title("The interval as a multiple, which is what a log-normal interval is")

fig.suptitle("Uncertainty that moves, and uncertainty that does not")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top draws the realized volatility and "
    "the median forecast inside a shaded interval that widens where volatility is high. "
    "The middle draws the forecast standard deviation on the log scale, which drifts down "
    "across the sample with a small step up at each refit rather than rises "
    "and falls over the sample. The bottom draws the ratio of the interval's upper end to "
    "its lower end, which stays within a narrow band throughout.",
)

# %%
display(
    forecasts[["log_forecast_std", "interval_width", "interval_ratio"]]
    .describe()
    .loc[["mean", "std", "min", "max"]]
    .round(4)
)

# %% [markdown]
# 这三列并不代表三个特征。对于对数正态区间，端点之比等于预测标准差乘以两倍 z 分数后再取指数；它只取决于
# 该标准差，因此携带的信息与中间面板完全相同，并未增加任何信息。原始单位下的区间宽度则是同一个量再乘以
# 水平值，所以它主要是一个冠以不确定性之名的波动率特征。
#
# describe 表展示了端点比值的变化空间有多小：它在整个样本中的离散程度只是均值的一小部分，因为固定阶数
# 模型的预测标准差几乎不变。**该模型的不确定性几乎是恒定的。** 高波动时期区间会变宽，是因为水平值上升，
# 而非模型变得不那么确定；基于区间宽度构造的特征仍会是波动率特征。
#
# 这是本 Notebook 后半部分有用的负面结果，也清楚地区分了两种不确定性来源。上方采样器的后验宽度会变化，
# 是因为数据改变了可知的信息；固定阶数 ARIMA 的区间宽度几乎完全随其中心水平值变化。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 含义 | 频率 |
# |---|---|---|
# | `persistence`, `vol_of_vol` | 两个波动率过程参数的后验均值 | 每次重拟合一个值；仅在蒙特卡洛误差相较于其离散程度较小时使用 |
# | `posterior_std`, `interval_width` | 滤波波动率的后验分布宽度 | 每次重拟合一个值 |
# | `relative_width` | 区间宽度与水平值之比，可用于跨重拟合比较 | 每次重拟合一个值 |
# | `log_forecast_std` | 对数尺度上的预测标准差 | 每个交易时段 |
# | `median_forecast` | 反变换后的点预测 | 每个交易时段 |
#
# 此处有意省略了 `interval_ratio` 和原始尺度上的 `interval_width`。前者只取决于 `log_forecast_std`，
# 后者则是前者所表示的量乘以水平值；若与上表中的列一同提供给模型，两者都不会带来新信息。
#
# 后验列具有因果性：每一列都来自某个训练窗口最后一个交易时段的后验分布，而该窗口结束时间早于列所标记的
# 交易时段。水平值列同样具有因果性，但会因上一节所述原因而过时。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **后验宽度是随点估计一同免费得到的第二个特征。** 通过抽样拟合的模型会在每个交易时段产生一个分布，
#    分布宽度传达了点估计无法提供的信息。
# 2. **成本决定更新频率，更新频率决定哪些特征还能保留。** 拟合需要数分钟的模型每季度重拟合一次；这
#    适用于描述一个窗口的参数，却不适用于描述单个交易时段的水平值。
# 3. **先检查采样器是否收敛，再检查这是否影响特征。** 发散、链间方差与链内方差之比，以及有效样本量，
#    可用于判断采样器是否探索了后验分布。参数能否用作特征，还要比较其蒙特卡洛标准误与它在重拟合之间的
#    变化幅度。该模型的几何结构使这两个数值对原本可作为特征的两个参数都不理想。
# 4. **对数尺度上的预测标准差确实是标准差；反变换后则不再如此。** 不确定性应保留在估计它的尺度上，
#    仅对区间端点取指数，这样做是精确的。
# 5. **检查不确定性特征是否会变化。** 固定阶数模型的区间宽度随其中心水平值变化，因此它实际上是一个
#    名不副实的波动率特征；覆盖率检验和端点比值的离散程度可以揭示这一点。
#
# **已知局限。** 一年中只有四次重拟合，不足以判断后验宽度在不同市场状态下的表现。持久性和波动率的
# 波动率这两个参数的有效样本量偏低，因此其后验均值确实带有蒙特卡洛误差；这里将误差如实列出，而未加以
# 修正。ARIMA 阶数仅在第一个窗口上选择一次，并在整个样本中保持不变。此外，覆盖率检验只涉及一个标的，
# 且窗口存在重叠，因此它只能确定覆盖率水平，不能确定其标准误。
#
# **上一节**：`09_har_rough_volatility`，介绍此处所用的波动率目标。
# **下一节**：`11_hmm_regimes`，推断隐含状态，而非隐含水平值。
