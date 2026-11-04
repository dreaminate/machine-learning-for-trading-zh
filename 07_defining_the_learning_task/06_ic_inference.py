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
# <a id="ic-inference-hac-adjustment-and-block-bootstrap"></a>
#
# # IC 推断：HAC 调整与分块自助法
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.3 节 - 以特征和标签评估开展候选筛选
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 讨论 **IC 的统计推断**：我们有多大把握认为信号 IC 不只是噪声？
# 内容包括对自相关 IC 序列进行 HAC 调整，以及使用分块自助法
# 构建稳健置信区间。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解为什么直接使用 t 统计量不适合进行 IC 推断
# 2. 应用 HAC（Newey-West）调整，得到正确标准误
# 3. 使用分块自助法构建不依赖分布假设的置信区间
# 4. 区分实际显著性与统计显著性
# 5. 根据 HAC 调整后的有效样本量规划历史记录长度
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 示例使用案例研究存储中的**真实 ETF 数据**。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `05_signal_evaluation`：提供 IC 时间序列，本 notebook 将对其进行推断。
# - 熟悉自相关、Newey-West HAC 估计量和分块自助法。

# %%
"""IC 推断：信息系数的统计检验与置信区间。"""

from __future__ import annotations

import json
import logging
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from arch.bootstrap import StationaryBootstrap
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from ml4t.diagnostic.signal import analyze_signal
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 时会激活 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# 静默 ml4t 库的 INFO 级日志。子日志记录器会设置自己的级别，因此仅提高父级日志级别无法静默它们；
# 必须显式调整所有已经创建的 ml4t 日志记录器。
for _lg in list(logging.root.manager.loggerDict):
    if _lg.startswith("ml4t"):
        logging.getLogger(_lg).setLevel(logging.WARNING)

# %% tags=["parameters"]
SEED = 42
START_DATE = ""
N_BOOT = 2000
# 前瞻收益期限，以交易日计。本 notebook 中所有考虑依赖性的选择都由此推导：动量回看期、IC 评估期、HAC 滞后截断长度和自助法区块长度。
LABEL_HORIZON = 21

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="the-autocorrelation-problem"></a>
#
# ## 自相关问题
#
# IC 时间序列会因以下原因表现出**自相关**：
#
# 1. 较长期限的**前瞻收益相互重叠**
# 2. **信号取值具有持续性**，例如动量不会每天翻转
# 3. **市场状态具有持续性**，市场会在趋势或区间状态中停留
#
# 直接计算的 t 统计量假设观测值独立同分布（iid），因而会**低估标准误**、夸大显著性。

# %%
# 加载真实 ETF 数据并计算动量信号
etfs = load_etfs()

if START_DATE:
    etfs = etfs.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

# 按标签期限计算动量
factor_df = (
    etfs.sort(["symbol", "timestamp"])
    .with_columns(
        [
            (pl.col("close") / pl.col("close").shift(LABEL_HORIZON).over("symbol") - 1).alias(
                "factor"
            )
        ]
    )
    .filter(pl.col("factor").is_not_null())
    .select(["timestamp", "symbol", "factor"])
)

prices_df = etfs.select(["timestamp", "symbol", "close"]).rename({"close": "price"})

# 运行信号分析，取得 IC 序列
result = analyze_signal(
    factor_df,
    prices_df,
    periods=(LABEL_HORIZON,),
    quantiles=5,
    ic_method="spearman",
    date_col="timestamp",
    asset_col="symbol",
)

ic_series = np.array(result.ic_series.get(f"{LABEL_HORIZON}D", []))
print(f"IC series length: {len(ic_series)}")
print(f"Mean IC: {np.mean(ic_series):.4f}")

# %% [markdown]
# <a id="autocorrelation-in-ic-series"></a>
#
# ### IC 序列的自相关
#
# 直接检查自相关结构。


# %%
# 计算自相关函数
def compute_acf(series, nlags=20):
    """计算自相关函数。"""
    n = len(series)
    series = series - np.mean(series)
    acf = []
    for lag in range(nlags + 1):
        if lag == 0:
            acf.append(1.0)
        else:
            acf.append(np.corrcoef(series[lag:], series[:-lag])[0, 1])
    return np.array(acf)


n_acf_lags = LABEL_HORIZON - 1
acf_values = compute_acf(ic_series, nlags=n_acf_lags)

# 白噪声显著性边界
n = len(ic_series)
sig_bound = 1.96 / np.sqrt(n)

fig = go.Figure()

n_significant_lags = sum(abs(acf_values[1:]) > sig_bound)

fig.add_trace(
    go.Bar(
        x=list(range(1, n_acf_lags + 1)),
        y=acf_values[1:],
        name="ACF",
        marker_color=[
            COLORS["amber"] if abs(v) > sig_bound else COLORS["blue"] for v in acf_values[1:]
        ],
    )
)

fig.add_hline(
    y=sig_bound, line_dash="dash", line_color=COLORS["negative"], annotation_text="95% band"
)
fig.add_hline(y=-sig_bound, line_dash="dash", line_color=COLORS["negative"])
fig.add_hline(y=0, line_color=COLORS["neutral"])

fig.update_layout(
    title=f"Autocorrelation of the daily IC series, lags 1 to {LABEL_HORIZON - 1}",
    xaxis_title="Lag (days)",
    yaxis_title="Autocorrelation",
    template="ml4t",
    height=350,
)
show_plotly_with_alt(
    fig,
    alt=(
        "A bar chart of the autocorrelation of the daily IC series against lag, from one "
        "day out to one day short of the label horizon, with dashed red lines marking the "
        "white-noise band either side of zero. The bars start just above 0.8 at lag one "
        "and fall away in a smooth, almost linear decline, reaching the band around lag "
        "sixteen. Every bar up to that point is amber, marking it outside the band; only "
        "the last few lags are inside it and drawn in navy."
    ),
)
print(f"\nSignificant autocorrelation lags: {n_significant_lags}/{n_acf_lags}")

# %% [markdown]
# 曲线平滑下降，并在标签期限附近进入白噪声区间，这与收益重叠造成的自相关相符：间隔 $k$ 天计算的两个 IC 值共享 $h - k$
# 天收益，因此随着 $k$ 增大，共享窗口逐渐缩小。它也与信号排名持续相符；这里无法区分两种来源。该图也无法说明期限*之后*的情况——图只绘制到 $h-1$，
# 而市场状态持续或信号缓慢变化都可能使秩相关在收益重叠消失后仍保持依赖。对本节而言，图已经足以证明：朴素 t 统计量把这些值当作独立抽样，但它们并不独立。

# %% [markdown]
# <a id="library-autocorrelation-analysis"></a>
#
# ### 库提供的自相关分析
#
# 库版本还包括 PACF 和 **Ljung-Box 综合检验**。
# 后者联合检验截至滞后 $L$ 的全部自相关系数是否为零。

# %%
acf_analysis = analyze_autocorrelation(ic_series, max_lags=LABEL_HORIZON - 1, alpha=0.05)

print("=== ml4t-diagnostic Autocorrelation Analysis ===\n")
print(f"Significant ACF lags:  {acf_analysis.significant_acf_lags}")
print(f"Significant PACF lags: {acf_analysis.significant_pacf_lags}")
print(f"Is white noise:        {acf_analysis.is_white_noise}")
print(f"Suggested ARIMA order: {acf_analysis.suggested_arima_order}")

# %% [markdown]
# <a id="hac-newey-west-adjustment"></a>
#
# ## HAC（Newey-West）调整
#
# HAC（异方差与自相关稳健）标准误会计入 IC 序列的序列相关。
#
# Newey-West 估计量使用自协方差的加权和：
#
# $$\hat{\sigma}^2_{HAC} = \hat{\gamma}_0 + 2\sum_{j=1}^{L} w_j \hat{\gamma}_j$$
#
# 其中 $w_j = 1 - j/(L+1)$ 为 Bartlett 核，$L$ 为滞后截断长度。
#
# **不能在这里让 $L$ 只由样本量决定。** 常用自动规则 $L = \lfloor 4(T/100)^{2/9} \rfloor$ 只读取 $T$；在这组序列上，它
# 返回 9。标签是 $h$ 天期的*重叠*前瞻收益，因此日期 $t$ 和日期 $t+j$ 的结果窗口会在 $j < h$ 时部分重叠；信号则是 21 日动量，
# 其横截面排名变化缓慢。以持续性排名衡量重叠结果，会使 IC 在大致一个标签期限内共同变化。
#
# **句子的两个部分都重要，仅有收益重叠还不够。** IC 是秩相关而非收益：如果信号排名每天独立重新生成，那么无论收益窗口重叠多少，IC 都可能在时间上不相关。
# 因此，$h-1$ 并不是关于重叠标签的定理，而是针对持续性信号、考虑期限后的**保守带宽**。上方图中实测的 ACF 直到滞后约 16 时仍在白噪声区间之外，
# 这为该带宽处于合适量级提供了依据。
#
# 根据一个从未检查标签或信号的规则选择 $L = 9$，缺乏依据。传入 `label_horizon` 后，库会采用 $L = \max(h-1, \text{auto rule})$；
# ACF 为这一选择提供了依据，下节将衡量它带来的影响。

# %% [markdown]
# <a id="what-the-bandwidth-is-worth"></a>
#
# ### 带宽选择的影响
#
# 这项影响应当测量，而非断言，因此下方单元会在同一 IC 序列上以两种方式运行估计量。下方的分块自助法按长度为 $h$ 的连续区块重新抽样，
# 因此已考虑收益重叠。如果 HAC 使用的带宽没有考虑这一点，两种结果就不会一致；此时差距反映的是带宽选择，而不是两类估计方法本身的差异。
# 并列展示正是为了说明这一点。自助法部分会显示，在两种方法都考虑期限后，结果能够一致。
#
# 不传入 `label_horizon` 调用估计器时，会触发 `UserWarning`，提示自动带宽对重叠标签可能不够保守。这个警告说明库在正常工作；下方有意触发该警告，
# 并只对这一次调用将其屏蔽，避免被误读为运行缺陷。

# %%
# 计算 HAC 调整后的统计量
hac_result = compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)

# 使用相同的估计量，但让带宽沿用样本量规则。此处有意不传入 label_horizon，库会正确发出警告；仅对这次调用按类别和消息屏蔽该警告，避免将其误读为运行缺陷。
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message="label_horizon was not provided.*",
    )
    hac_auto = compute_ic_hac_stats(ic_series)
print("=== Bandwidth: sample-size rule vs label-horizon aware ===\n")
print(
    f"  auto rule            L={hac_auto['effective_lags']:>3}  "
    f"SE={hac_auto['hac_se']:.6f}  t={hac_auto['t_stat']:.4f}  p={hac_auto['p_value']:.4f}"
)
print(
    f"  label_horizon={LABEL_HORIZON:<8} L={hac_result['effective_lags']:>3}  "
    f"SE={hac_result['hac_se']:.6f}  t={hac_result['t_stat']:.4f}  p={hac_result['p_value']:.4f}"
)
print(f"\n  SE ratio (horizon-aware / auto): {hac_result['hac_se'] / hac_auto['hac_se']:.3f}x")

# 比较直接估计与 HAC 调整结果
naive_se = np.std(ic_series, ddof=1) / np.sqrt(len(ic_series))
naive_t = np.mean(ic_series) / naive_se

print("=== Naive vs HAC Inference ===\n")
print(
    f"HAC lag truncation: {hac_result['effective_lags']} "
    f"(horizon-aware choice: label horizon {LABEL_HORIZON} -> L = {LABEL_HORIZON - 1}, "
    f"consistent with the measured ACF above)"
)
print(f"Mean IC: {hac_result['mean_ic']:.4f}")
print("\nStandard Errors:")
print(f"  Naive SE:    {naive_se:.4f}")
print(f"  HAC SE:      {hac_result['hac_se']:.4f}")
print(f"  Inflation:   {hac_result['hac_se'] / naive_se:.2f}x")

print("\nt-Statistics:")
print(f"  Naive t:     {naive_t:.2f}")
print(f"  HAC t:       {hac_result['t_stat']:.2f}")

print("\np-Values:")
print(f"  Naive p:     {2 * stats.t.sf(abs(naive_t), len(ic_series) - 1):.4f}")
print(f"  HAC p:       {hac_result['p_value']:.4f}")

# 显著性结论
alpha = 0.05
naive_sig = "Yes" if abs(naive_t) > stats.t.ppf(1 - alpha / 2, len(ic_series) - 1) else "No"
hac_sig = "Yes" if hac_result["p_value"] < alpha else "No"

print("\nSignificant at α=0.05?")
print(f"  Naive:       {naive_sig}")
print(f"  HAC:         {hac_sig}")

if naive_sig == "Yes" and hac_sig == "No":
    print("\n  WARNING: Naive test finds significance that HAC adjustment removes!")

# %% [markdown]
# <a id="effective-sample-size"></a>
#
# ### 有效样本量
#
# HAC 标准误膨胀因子反映自相关将有效样本量压缩了多少：
#
# $$T_{eff} = T \times \left(\frac{\sigma_{naive}}{\sigma_{HAC}}\right)^2$$

# %%
# 计算有效样本量
inflation_factor = hac_result["hac_se"] / naive_se
effective_n = len(ic_series) / (inflation_factor**2)

print("=== Effective Sample Size ===\n")
print(f"Actual observations: {len(ic_series)}")
print(f"HAC inflation factor: {inflation_factor:.2f}x")
print(f"Effective sample size: {effective_n:.0f}")
print(f"Efficiency loss: {(1 - effective_n / len(ic_series)) * 100:.0f}%")

# %% [markdown]
# <a id="block-bootstrap-for-robust-ci"></a>
#
# ## 使用分块自助法构建稳健置信区间
#
# 当 IC 序列存在自相关时，**独立同分布自助法不再有效**。这里使用
# **分块自助法**，通过对连续观测区块重新抽样来保留依赖结构。
#
# 常见方法有两种：
# 1. **移动区块自助法（MBB）**：区块长度固定
# 2. **平稳自助法**：区块长度随机，服从几何分布
#
# 这里使用 `arch` 库的 `StationaryBootstrap` 进行稳健推断。


# %%
# 分块自助法实现
def block_bootstrap_ic_ci(
    ic_series: np.ndarray,
    n_bootstrap: int = 1000,
    block_length: int = 21,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict:
    """
    使用分块自助法计算平均 IC 的置信区间。

    使用 `arch.bootstrap` 中的 Politis-Romano 平稳自助法：
    随机区块长度服从几何分布，期望长度等于 ``block_length``。

    参数
    ----------
    ic_series : array
        IC 取值的时间序列
    n_bootstrap : int
        自助抽样重复次数
    block_length : int
        预期区块长度，即几何分布均值
    alpha : float
        显著性水平，默认 0.05，对应 95% 置信区间
    random_state : int
        用于复现结果的随机种子

    返回
    -------
    包含均值、置信区间边界与自助抽样分布的字典
    """
    ic_series = np.array(ic_series)

    bs = StationaryBootstrap(block_length, ic_series, seed=random_state)
    bootstrap_means = np.array([np.mean(data[0][0]) for data in bs.bootstrap(n_bootstrap)])

    # 分位数置信区间
    ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))

    return {
        "mean": np.mean(ic_series),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "bootstrap_std": np.std(bootstrap_means),
        "bootstrap_means": bootstrap_means,
        "method": "Stationary Bootstrap",
        "block_length": block_length,
    }


# %%
# 运行分块自助法
n_boot = N_BOOT
block_result = block_bootstrap_ic_ci(
    ic_series, n_bootstrap=n_boot, block_length=LABEL_HORIZON, random_state=SEED
)

# 与 HAC CI 比较
hac_ci_lower = hac_result["mean_ic"] - 1.96 * hac_result["hac_se"]
hac_ci_upper = hac_result["mean_ic"] + 1.96 * hac_result["hac_se"]

print("=== Block Bootstrap vs HAC Confidence Intervals ===\n")
print(f"Method: {block_result['method']} (block length={block_result['block_length']})")
print(f"Bootstrap replications: {n_boot}")
print(f"\nMean IC: {block_result['mean']:.4f}")
print("\n95% Confidence Intervals:")
print(f"  Block Bootstrap: [{block_result['ci_lower']:.4f}, {block_result['ci_upper']:.4f}]")
print(f"  HAC (Newey-West): [{hac_ci_lower:.4f}, {hac_ci_upper:.4f}]")
print("\nStandard Errors:")
print(f"  Block Bootstrap: {block_result['bootstrap_std']:.4f}")
print(f"  HAC:             {hac_result['hac_se']:.4f}")

# CI 是否包含零？
ci_includes_zero = block_result["ci_lower"] <= 0 <= block_result["ci_upper"]
print(f"\nBlock Bootstrap CI includes zero: {'Yes' if ci_includes_zero else 'No'}")

# %% [markdown]
# <a id="library-vs-manual-bootstrap-when-to-use-each"></a>
#
# ### 库实现与手工实现：各自的适用场景
#
# `ml4t-diagnostic` 提供用于**横截面自助法**的
# `stationary_bootstrap_ic()`：给定单个日期的预测和收益数组，
# 对资产组合重新抽样并计算 Spearman IC。该方法适合估计单个横截面 IC 的置信区间。
#
# 对 IC 序列本身进行**时间序列推断**——“多个日期的平均 IC 是否显著异于零？”——应使用上方的分块自助法，因为它能保留时间依赖性。
#
# ```python
# # 横截面自助法（库函数）：某一个日期 IC 的置信区间
# from ml4t.diagnostic.evaluation.stats.hac_standard_errors import stationary_bootstrap_ic
# result = stationary_bootstrap_ic(signals_t, returns_t, n_samples=1000)
#
# # 时间序列自助法（手工实现）：跨日期平均 IC 的置信区间
# block_bootstrap_ic_ci(ic_series, n_bootstrap=2000, block_length=21)
# ```
#
# 本 notebook 使用手工分块自助法，因为目标是检验*时间平均* IC 是否显著为正。

# %%
print("=== Block Bootstrap Summary (recommended for IC time series) ===\n")
print(f"  IC: {block_result['mean']:.4f}")
print(f"  Bootstrap SE: {block_result['bootstrap_std']:.4f}")
print(f"  95% CI: [{block_result['ci_lower']:.4f}, {block_result['ci_upper']:.4f}]")
print(f"  HAC CI: [{hac_ci_lower:.4f}, {hac_ci_upper:.4f}]")

# %%
# 绘制自助法分布
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Bootstrap distribution of mean IC", "95% CI: block bootstrap vs HAC"],
)

# 自助法分布
fig.add_trace(
    go.Histogram(
        x=block_result["bootstrap_means"],
        nbinsx=50,
        name="Bootstrap means",
        marker_color=COLORS["blue"],
        opacity=0.7,
    ),
    row=1,
    col=1,
)

# 标记 CI
fig.add_vline(
    x=block_result["ci_lower"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="2.5%",
    row=1,
    col=1,
)
fig.add_vline(
    x=block_result["ci_upper"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="97.5%",
    row=1,
    col=1,
)
fig.add_vline(
    x=0, line_dash="dot", line_color=COLORS["neutral"], annotation_text="Null", row=1, col=1
)

# CI 比较
methods = ["Block Bootstrap", "HAC"]
ci_lowers = [block_result["ci_lower"], hac_ci_lower]
ci_uppers = [block_result["ci_upper"], hac_ci_upper]
means = [block_result["mean"], hac_result["mean_ic"]]

for i, method in enumerate(methods):
    # 使用误差条表示 CI
    fig.add_trace(
        go.Scatter(
            x=[method],
            y=[means[i]],
            error_y=dict(
                type="data",
                symmetric=False,
                array=[ci_uppers[i] - means[i]],
                arrayminus=[means[i] - ci_lowers[i]],
            ),
            mode="markers",
            marker=dict(size=12, color=[COLORS["blue"], COLORS["amber"]][i]),
            name=method,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)

fig.update_layout(
    title="Mean IC: block-bootstrap distribution and the two interval estimates",
    height=400,
    template="ml4t",
    showlegend=False,
)
fig.update_xaxes(title_text="Mean IC", row=1, col=1)
fig.update_yaxes(title_text="Frequency", row=1, col=1)
fig.update_yaxes(title_text="Mean IC", row=1, col=2)

show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel is a histogram of the block-bootstrap distribution of "
        "the mean IC, a symmetric bell centred on zero and running out to roughly plus and "
        "minus 0.045, with dashed red lines marking the 2.5th and 97.5th percentiles and a "
        "dotted line at the null, which falls on the mode. "
        "The right panel plots the two interval estimates side by side as a point with "
        "error bars: the block bootstrap in navy and HAC in amber. Both point estimates "
        "sit on the dotted zero line and both intervals span it, reaching roughly the "
        "same distance above and below, so the two methods are hard to tell apart."
    ),
)

# %% [markdown]
# 两个区间足够接近，可以叠加显示；这正是带宽部分的预期结果：当 HAC 的滞后截断长度与标签期限匹配时，它会与按同一长度区块抽样的自助法结果一致。
# 两者给出的结论也相同——两个区间都包含零，因此在当前样本量下，无论采用哪种考虑依赖性的办法，平均 IC 都无法与无预测能力区分开。

# %% [markdown]
# <a id="practical-vs-statistical-significance"></a>
#
# ## 实际显著性与统计显著性
#
# IC 时间序列均值在统计上是否显著，与信号在经济上是否可交易是两个独立问题。
#
# 不存在一个固定的 IC 大小可作为“能够检测到”的标准。可检测性由标准误决定；本 notebook 已经估计了适用于此处的标准误，即当前样本量和标签期限下该序列的
# HAC 标准误。下方单元直接使用这一数值，而非查阅惯例表格：先报告在给定置信度下，该序列能够与零区分开的最小平均 IC，再用同一检验评估一系列候选幅度。
#
# 扣除成本后的净损益需要另行计算，见 `05_signal_evaluation` 中的盈亏平衡分析，以及第 16 至 18 章的案例成本模型。一个因子即使通过下方检验，仍可能亏损。

# %% tags=["results"]
IC_CANDIDATES = (0.01, 0.02, 0.03, 0.05, 0.10)
CONFIDENCE = 0.95

z_crit = stats.norm.ppf(0.5 + CONFIDENCE / 2)
hac_se = hac_result["hac_se"]
min_detectable_ic = z_crit * hac_se

print(f"Sample: {len(ic_series):,} daily IC values, label horizon {LABEL_HORIZON}")
print(f"HAC standard error: {hac_se:.4f}  (lag truncation {hac_result['effective_lags']})")
print(f"Smallest |mean IC| separable from zero at {CONFIDENCE:.0%}: {min_detectable_ic:.4f}")
print()
print(f"{'candidate IC':>13}{'t vs 0':>9}{'separable':>11}")
print("-" * 33)
for candidate in IC_CANDIDATES:
    t_stat = candidate / hac_se
    print(f"{candidate:>13.2f}{t_stat:>9.2f}{'yes' if t_stat > z_crit else 'no':>11}")
print()
print(f"This series' observed mean IC: {hac_result['mean_ic']:.4f} (t={hac_result['t_stat']:.2f})")

# %%
# 实际显著性分析
print("=== Practical Significance Analysis ===\n")

observed_ic = np.mean(ic_series)
print(f"Observed IC: {observed_ic:.4f}")
print(f"HAC t-stat: {hac_result['t_stat']:.2f}")
print(f"HAC p-value: {hac_result['p_value']:.4f}")

# 成本调整后的结果解读
# 简化模型：净 IC ≈ IC - cost_factor × turnover
# 假设月换手率约为 50%，双边成本为 10 个基点
turnover_assumption = 0.5  # 月度换手率 50%
cost_per_trade = 0.001  # 10 个基点
cost_impact = turnover_assumption * cost_per_trade * 12  # 年化

print("\nCost assumptions:")
print(f"  Monthly turnover: {turnover_assumption:.0%}")
print(f"  Round-trip cost: {cost_per_trade * 10000:.0f} bps")
print(f"  Annual cost drag: {cost_impact:.2%}")

# 粗略 IR 近似：IR ≈ IC × √(252) × 某个乘数
# 这是简化的 Grinold 近似
ir_approx = observed_ic * np.sqrt(252)
print(f"\nGrinold IR approximation (raw): {ir_approx:.2f}")
print("  (This is a raw, pre-cost upper bound - net IR depends on turnover and costs;")
print("   the break-even cost analysis in `05_signal_evaluation` evaluates feasibility.)")

# %% [markdown]
# <a id="track-record-planning"></a>
#
# ## 规划历史记录长度
#
# 需要多少观测，才能对 IC 估计有足够把握？
#
# 使用 HAC 调整后的有效样本量：
#
# $$T_{required} = \left(\frac{z_{\alpha/2} \times \sigma_{IC}}{IC_{target}}\right)^2 \times \text{HAC inflation}^2$$


# %%
def min_track_record_ic(
    target_ic: float,
    ic_std: float,
    confidence: float = 0.95,
    hac_inflation: float = 1.5,
) -> int:
    """
    在给定置信度下确认 IC 所需的最短历史记录期。

    使用 HAC 调整后的有效样本量。

    参数
    ----------
    target_ic : float
        希望识别的最低 IC
    ic_std : float
        IC 序列标准差
    confidence : float
        要求的置信水平
    hac_inflation : float
        HAC 标准误膨胀因子；在当前 IC 序列上按 ``hac_se / naive_se`` 测量，而不是假设得到

    返回
    -------
    int：所需最少实际期数，而不是有效期数
    """
    z = stats.norm.ppf((1 + confidence) / 2)

    # 不含 HAC 调整的基础公式
    base_n = (z * ic_std / target_ic) ** 2

    # 根据自相关进行调整
    actual_n = base_n * (hac_inflation**2)

    return int(np.ceil(actual_n))


# %%
# 所需历史记录期
ic_std_observed = np.std(ic_series)
hac_inflation = hac_result["hac_se"] / naive_se

print("=== Minimum Track Record for IC Detection ===\n")
print(f"Observed IC std: {ic_std_observed:.4f}")
print(f"HAC inflation factor: {hac_inflation:.2f}x")
print()

target_ics = [0.01, 0.02, 0.03, 0.05]
track_record_rows = []
for target in target_ics:
    min_90 = min_track_record_ic(target, ic_std_observed, 0.90, hac_inflation)
    min_95 = min_track_record_ic(target, ic_std_observed, 0.95, hac_inflation)
    min_99 = min_track_record_ic(target, ic_std_observed, 0.99, hac_inflation)
    track_record_rows.append(
        {
            "target_ic": target,
            "days_90pct": min_90,
            "years_90pct": round(min_90 / 252, 1),
            "days_95pct": min_95,
            "years_95pct": round(min_95 / 252, 1),
            "days_99pct": min_99,
            "years_99pct": round(min_99 / 252, 1),
        }
    )

track_record_df = pl.DataFrame(track_record_rows)
print("Days of cross-sectional IC observations needed at each confidence level:")
display(track_record_df)

# %% [markdown]
# <a id="interpretation"></a>
#
# ### 结果解读
#
# 所需历史记录期较长，原因包括：
#
# 1. **IC 噪声较大**：每日横截面 IC 的方差较高。
# 2. **自相关会缩小有效样本量**：前瞻收益重叠会按上方打印的因子放大标准误。
# 3. **微弱效应需要大样本**：上方打印的、该序列能够区分的最小平均 IC 就是当前样本所能达到的门槛；它会随样本量和依赖性变化，而不是固定在某个惯例数值上。
#
# **启示**：仅凭一两年的数据就宣称因子“具有预测力”，值得怀疑。应采用的检验标准是该因子自身的标准误，而不是查表得到的阈值；上方单元正是用这条序列展示了这一点。

# %% [markdown]
# <a id="ic-inference-report"></a>
#
# ## IC 推断报告
#
# 导出供后续流程使用的结构化报告。

# %%
# 构建 IC 推断报告
inference_report = {
    "signal_name": f"momentum_{LABEL_HORIZON}d",
    "n_observations": len(ic_series),
    "mean_ic": round(float(np.mean(ic_series)), 4),
    "ic_std": round(float(np.std(ic_series)), 4),
    "inference": {
        "naive": {
            "se": round(float(naive_se), 4),
            "t_stat": round(float(naive_t), 2),
            "p_value": round(float(2 * stats.t.sf(abs(naive_t), len(ic_series) - 1)), 4),
        },
        "hac": {
            "se": round(float(hac_result["hac_se"]), 4),
            "t_stat": round(float(hac_result["t_stat"]), 2),
            "p_value": round(float(hac_result["p_value"]), 4),
            "inflation_factor": round(float(hac_inflation), 2),
        },
        "block_bootstrap": {
            "method": block_result["method"],
            "block_length": block_result["block_length"],
            "n_replications": n_boot,
            "se": round(float(block_result["bootstrap_std"]), 4),
            "ci_95_lower": round(float(block_result["ci_lower"]), 4),
            "ci_95_upper": round(float(block_result["ci_upper"]), 4),
        },
    },
    "effective_sample_size": round(float(effective_n), 0),
    "ci_includes_zero": bool(ci_includes_zero),
    "autocorrelation_lags_significant": int(n_significant_lags),
}

print("=== IC Inference Report ===\n")
print(json.dumps(inference_report, indent=2))

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="key-concepts"></a>
#
# ### 核心概念
#
# | 概念 | 含义 |
# |---------|-------------|
# | **HAC 标准误** | 对自相关 IC 进行 Newey-West 调整 |
# | **分块自助法** | 通过区块重采样保留依赖结构 |
# | **有效样本量** | 计入自相关后的实际有效样本量 |
# | **历史记录期** | 识别指定 IC 所需的最少观测数 |
#
# <a id="best-practices"></a>
#
# ### 实务提示
#
# 1. **始终使用 HAC 调整后的 t 统计量**：直接计算的 t 统计量会夸大显著性
# 2. **报告分块自助法置信区间**：不依赖分布假设，且更稳健
# 3. **同时考虑实际显著性**：IC 必须覆盖成本拖累
# 4. **规划足够长的历史记录期**：对较小 IC，1-2 年通常不够
# 5. **检查有效样本量**：可能远小于实际观测数
#
# <a id="api-reference"></a>
#
# ### API 参考
#
# ```python
# from ml4t.diagnostic.metrics import compute_ic_hac_stats
#
# # HAC 调整后的统计量
# hac = compute_ic_hac_stats(ic_series, label_horizon=21)
# print(f"HAC t-stat: {hac['t_stat']:.2f}")
# print(f"HAC p-value: {hac['p_value']:.4f}")
#
# # 分块自助法，需要 arch 库
# from arch.bootstrap import StationaryBootstrap
# bs = StationaryBootstrap(21, ic_series)  # 21 日区块
# ci = bs.conf_int(np.mean, 1000, method='percentile')
# ```
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：评估大量因子时进行 FDR 控制
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验
