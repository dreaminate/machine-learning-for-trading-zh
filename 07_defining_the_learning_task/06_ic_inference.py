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
# # IC 推断：HAC 调整与 Block Bootstrap
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.3 节 - 以特征和标签评估开展候选筛选
#
# ## 目的
#
# 本 notebook 讨论 **IC 的统计推断**：我们有多大把握认为信号 IC 不只是噪声？
# 内容包括对自相关 IC 序列进行 HAC 调整，以及使用 block bootstrap
# 构建稳健置信区间。
#
# ## 学习目标
#
# 1. 理解直接使用 t-statistic 为什么不适合 IC 推断
# 2. 应用 HAC（Newey-West）调整，得到正确标准误
# 3. 使用 block bootstrap 构建不依赖分布假设的置信区间
# 4. 区分实际显著性与统计显著性
# 5. 根据 HAC 调整后的有效样本量规划 track record
#
# ## 数据使用原则
#
# 示例使用案例研究存储中的**真实 ETF 数据**。
#
# ## 前置知识
#
# - `05_signal_evaluation`：生成本 notebook 用于正式推断的 IC 时间序列
# - 熟悉自相关、Newey-West HAC 估计量与 block bootstrap

# %%
"""IC 推断：Information Coefficient 的统计检验与置信区间。"""

from __future__ import annotations

import json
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

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
START_DATE = ""
N_BOOT = 2000

# %%
set_global_seeds(SEED)


# %% [markdown]
# ## 1. 自相关问题
#
# IC 时间序列会因以下原因表现出**自相关**：
#
# 1. 较长期限的**前瞻收益相互重叠**
# 2. **信号取值具有持续性**，例如动量不会每天翻转
# 3. **Regime 具有持续性**，市场会在趋势或区间状态中停留
#
# 直接计算的 t-statistic 假设观测 iid，因而会**低估标准误**、夸大显著性。

# %%
# 加载真实 ETF 数据并计算动量信号
etfs = load_etfs()

if START_DATE:
    etfs = etfs.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

# 计算 21 日动量
factor_df = (
    etfs.sort(["symbol", "timestamp"])
    .with_columns(
        [(pl.col("close") / pl.col("close").shift(21).over("symbol") - 1).alias("factor")]
    )
    .filter(pl.col("factor").is_not_null())
    .select(["timestamp", "symbol", "factor"])
)

prices_df = etfs.select(["timestamp", "symbol", "close"]).rename({"close": "price"})

# 运行信号分析，取得 IC 序列
result = analyze_signal(
    factor_df,
    prices_df,
    periods=(21,),
    quantiles=5,
    ic_method="spearman",
    date_col="timestamp",
    asset_col="symbol",
)

ic_series = np.array(result.ic_series.get("21D", []))
print(f"IC series length: {len(ic_series)}")
print(f"Mean IC: {np.mean(ic_series):.4f}")

# %% [markdown]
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


acf_values = compute_acf(ic_series, nlags=20)

# 白噪声显著性边界
n = len(ic_series)
sig_bound = 1.96 / np.sqrt(n)

# 展示 ACF
fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=list(range(1, 21)),
        y=acf_values[1:],
        name="ACF",
        marker_color=["#d62728" if abs(v) > sig_bound else "#1f77b4" for v in acf_values[1:]],
    )
)

fig.add_hline(y=sig_bound, line_dash="dash", line_color="red", annotation_text="95% CI")
fig.add_hline(y=-sig_bound, line_dash="dash", line_color="red")
fig.add_hline(y=0, line_color="gray")

fig.update_layout(
    title="IC Autocorrelation Function",
    xaxis_title="Lag",
    yaxis_title="Autocorrelation",
    template="plotly_white",
    height=350,
)
fig.show()

# 统计显著滞后阶数
n_significant_lags = sum(abs(acf_values[1:]) > sig_bound)
print(f"\nSignificant autocorrelation lags: {n_significant_lags}/20")
print("\nThis means naive t-statistics will overstate significance!")

# %% [markdown]
# ### 1.1 库实现的自相关分析
#
# 库版本还包括 PACF 和 **Ljung-Box portmanteau test**。
# 后者联合检验截至滞后 $L$ 的全部自相关系数是否为零。

# %%
acf_analysis = analyze_autocorrelation(ic_series, max_lags=20, alpha=0.05)

print("=== ml4t-diagnostic Autocorrelation Analysis ===\n")
print(f"Significant ACF lags:  {acf_analysis.significant_acf_lags}")
print(f"Significant PACF lags: {acf_analysis.significant_pacf_lags}")
print(f"Is white noise:        {acf_analysis.is_white_noise}")
print(f"Suggested ARIMA order: {acf_analysis.suggested_arima_order}")

# %% [markdown]
# ## 2. HAC（Newey-West）调整
#
# HAC（Heteroskedasticity and Autocorrelation Consistent）标准误
# 会计入 IC 序列的序列相关。
#
# Newey-West 估计量使用自协方差的加权和：
#
# $$\hat{\sigma}^2_{HAC} = \hat{\gamma}_0 + 2\sum_{j=1}^{L} w_j \hat{\gamma}_j$$
#
# 其中 $w_j = 1 - j/(L+1)$ 为 Bartlett kernel，$L$ 为截断滞后阶数。

# %%
# 计算 HAC 调整后的统计量
hac_result = compute_ic_hac_stats(ic_series)

# 比较直接估计与 HAC 调整结果
naive_se = np.std(ic_series, ddof=1) / np.sqrt(len(ic_series))
naive_t = np.mean(ic_series) / naive_se

print("=== Naive vs HAC Inference ===\n")
print(f"Mean IC: {hac_result['mean_ic']:.4f}")
print("\nStandard Errors:")
print(f"  Naive SE:    {naive_se:.4f}")
print(f"  HAC SE:      {hac_result['hac_se']:.4f}")
print(f"  Inflation:   {hac_result['hac_se'] / naive_se:.2f}x")

print("\nt-Statistics:")
print(f"  Naive t:     {naive_t:.2f}")
print(f"  HAC t:       {hac_result['t_stat']:.2f}")

print("\np-Values:")
print(f"  Naive p:     {2 * (1 - stats.t.cdf(abs(naive_t), len(ic_series) - 1)):.4f}")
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
# ## 3. 使用 Block Bootstrap 构建稳健置信区间
#
# 当 IC 序列存在自相关时，**iid bootstrap 不再有效**。这里使用
# **block bootstrap**，通过对连续观测区块重新抽样来保留依赖结构。
#
# 常见方法有两种：
# 1. **Moving Block Bootstrap（MBB）**：区块长度固定
# 2. **Stationary Bootstrap**：区块长度随机，服从几何分布
#
# 这里使用 `arch` 库的 `StationaryBootstrap` 进行稳健推断。


# %%
# Block bootstrap 实现
def block_bootstrap_ic_ci(
    ic_series: np.ndarray,
    n_bootstrap: int = 1000,
    block_length: int = 21,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict:
    """
    使用 block bootstrap 计算平均 IC 的置信区间。

    使用 `arch.bootstrap` 中的 Politis-Romano stationary bootstrap：
    随机区块长度服从几何分布，期望长度等于 ``block_length``。

    参数
    ----------
    ic_series : array
        IC 取值的时间序列
    n_bootstrap : int
        Bootstrap 重复次数
    block_length : int
        预期区块长度，即几何分布均值
    alpha : float
        显著性水平，默认 0.05，对应 95% CI
    random_state : int
        用于复现结果的随机 seed

    返回
    -------
    包含均值、CI 边界与 bootstrap 分布的字典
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
# 运行 block bootstrap
n_boot = N_BOOT
block_result = block_bootstrap_ic_ci(
    ic_series, n_bootstrap=n_boot, block_length=21, random_state=SEED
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
# ### 3.1 库实现与手工 Bootstrap：各自适用场景
#
# `ml4t-diagnostic` 提供用于**横截面** bootstrap 的
# `stationary_bootstrap_ic()`：给定单个日期的预测和收益数组，
# 对资产组合重新抽样并计算 Spearman IC。该方法适合估计单个横截面 IC 的置信区间。
#
# 如果要对 IC 序列本身进行**时间序列**推断，即判断跨多个日期的平均 IC
# 是否显著异于零，则应使用上文第 3 节的 block bootstrap，以保留时间依赖。
#
# ```python
# # 横截面 bootstrap（库实现）：单个日期 IC 的 CI
# from ml4t.diagnostic.evaluation.stats.hac_standard_errors import stationary_bootstrap_ic
# result = stationary_bootstrap_ic(signals_t, returns_t, n_samples=1000)
#
# # 时间序列 bootstrap（手工实现）：跨日期平均 IC 的 CI
# block_bootstrap_ic_ci(ic_series, n_bootstrap=2000, block_length=21)
# ```
#
# 本 notebook 使用手工 block bootstrap，因为目标是检验*时间平均* IC 是否显著为正。

# %%
print("=== Block Bootstrap Summary (recommended for IC time series) ===\n")
print(f"  IC: {block_result['mean']:.4f}")
print(f"  Bootstrap SE: {block_result['bootstrap_std']:.4f}")
print(f"  95% CI: [{block_result['ci_lower']:.4f}, {block_result['ci_upper']:.4f}]")
print(f"  HAC CI: [{hac_ci_lower:.4f}, {hac_ci_upper:.4f}]")

# %%
# 展示 bootstrap 分布
fig = make_subplots(rows=1, cols=2, subplot_titles=["Bootstrap Distribution", "CI Comparison"])

# Bootstrap 分布
fig.add_trace(
    go.Histogram(
        x=block_result["bootstrap_means"],
        nbinsx=50,
        name="Bootstrap means",
        marker_color="#1f77b4",
        opacity=0.7,
    ),
    row=1,
    col=1,
)

# 标记 CI
fig.add_vline(
    x=block_result["ci_lower"],
    line_dash="dash",
    line_color="red",
    annotation_text="2.5%",
    row=1,
    col=1,
)
fig.add_vline(
    x=block_result["ci_upper"],
    line_dash="dash",
    line_color="red",
    annotation_text="97.5%",
    row=1,
    col=1,
)
fig.add_vline(x=0, line_dash="dot", line_color="gray", annotation_text="Null", row=1, col=1)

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
            marker=dict(size=12, color=["#1f77b4", "#ff7f0e"][i]),
            name=method,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=2)

fig.update_layout(height=350, template="plotly_white", showlegend=False)
fig.update_xaxes(title_text="Mean IC", row=1, col=1)
fig.update_yaxes(title_text="Mean IC", row=1, col=2)

fig.show()

# %% [markdown]
# ## 4. 实际显著性与统计显著性
#
# IC 时间序列均值是否具有统计显著性，与信号在经济上是否可交易是两个问题。
# 下表汇总不同平均 IC 幅度通常能否被统计识别；扣除成本后的净 P&L
# 需要通过 `05_signal_evaluation` 的盈亏平衡成本分析和第 16-18 章
# 案例成本模型另行计算。
#
# | $\bar{\text{IC}}$ | 在多年日频样本上的统计可识别性 |
# |----|------------------------------------|
# | 0.02 | 接近 HAC 可识别边界，需要较大的 $T$ |
# | 0.03 | 采用 HAC 调整推断时通常可以识别 |
# | 0.05 | 在已发表股票因子研究中明显高于 HAC 标准误 |
# | 0.10 | 超出已发表横截面研究的常见范围；排除前应优先怀疑泄漏 |
#
# 这些幅度能否覆盖交易成本，取决于再平衡频率、turnover 和容量。
# 详见 `05_signal_evaluation` 的盈亏平衡分析。

# %%
# 实际显著性分析
print("=== Practical Significance Analysis ===\n")

observed_ic = np.mean(ic_series)
print(f"Observed IC: {observed_ic:.4f}")
print(f"HAC t-stat: {hac_result['t_stat']:.2f}")
print(f"HAC p-value: {hac_result['p_value']:.4f}")

# 成本调整后的结果解读
# 简化模型：Net IC ≈ IC - cost_factor × turnover
# 假设月 turnover 约 50%，双边成本为 10 bps
turnover_assumption = 0.5  # 月度换手率 50%
cost_per_trade = 0.001  # 10 bps
cost_impact = turnover_assumption * cost_per_trade * 12  # 年化

print("\nCost assumptions:")
print(f"  Monthly turnover: {turnover_assumption:.0%}")
print(f"  Round-trip cost: {cost_per_trade * 10000:.0f} bps")
print(f"  Annual cost drag: {cost_impact:.2%}")

# 粗略 IR 近似：IR ≈ IC × √(252) × 某个乘数
# 这是简化的 Grinold 近似
ir_approx = observed_ic * np.sqrt(252)
print(f"\nGrinold IR approximation (raw): {ir_approx:.2f}")
print("  (This is a raw, pre-cost upper bound — net IR depends on turnover and costs;")
print("   the break-even cost analysis in `05_signal_evaluation` evaluates feasibility.)")

# %% [markdown]
# ## 5. Track Record 规划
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
    在给定置信度下确认 IC 所需的最短 track record。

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
        HAC 标准误膨胀因子；日度 IC 通常为 1.5-2.5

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
# Track record 要求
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
# ### 结果解读
#
# Track record 要求较长，原因包括：
#
# 1. **IC 噪声较大**：日度横截面 IC 方差较高
# 2. **自相关降低有效样本量**：HAC 膨胀因子通常为 1.5-2.5 倍
# 3. **小效应需要大样本**：0.02 的 IC 很难与零区分
#
# **含义**：仅根据 1-2 年数据声称因子具有预测力，应保持审慎，
# 尤其是在 IC 低于 0.03 时。

# %% [markdown]
# ## 6. IC 推断报告
#
# 导出供后续流程使用的结构化报告。

# %%
# 构建 IC 推断报告
inference_report = {
    "signal_name": "momentum_21d",
    "n_observations": len(ic_series),
    "mean_ic": round(float(np.mean(ic_series)), 4),
    "ic_std": round(float(np.std(ic_series)), 4),
    "inference": {
        "naive": {
            "se": round(float(naive_se), 4),
            "t_stat": round(float(naive_t), 2),
            "p_value": round(float(2 * (1 - stats.t.cdf(abs(naive_t), len(ic_series) - 1))), 4),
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
# ## 总结
#
# ### 核心概念
#
# | 概念 | 含义 |
# |---------|-------------|
# | **HAC SE** | 对自相关 IC 进行 Newey-West 调整 |
# | **Block Bootstrap** | 通过区块重采样保留依赖结构 |
# | **Effective N** | 计入自相关后的实际有效样本量 |
# | **Track Record** | 识别指定 IC 所需的最少观测数 |
#
# ### 实务提示
#
# 1. **始终使用 HAC 调整后的 t-statistic**：直接计算的 t-stat 会夸大显著性
# 2. **报告 block bootstrap CI**：不依赖分布假设，且更稳健
# 3. **同时考虑实际显著性**：IC 必须覆盖成本拖累
# 4. **规划足够长的 track record**：对较小 IC，1-2 年通常不够
# 5. **检查有效样本量**：可能远小于实际观测数
#
# ### API 参考
#
# ```python
# from ml4t.diagnostic.metrics import compute_ic_hac_stats
#
# # HAC 调整后的统计量
# hac = compute_ic_hac_stats(ic_series)
# print(f"HAC t-stat: {hac['t_stat']:.2f}")
# print(f"HAC p-value: {hac['p_value']:.4f}")
#
# # Block bootstrap，需要 arch 库
# from arch.bootstrap import StationaryBootstrap
# bs = StationaryBootstrap(21, ic_series)  # 21 日区块
# ci = bs.conf_int(np.mean, 1000, method='percentile')
# ```
#
# ### 后续 Notebooks
#
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：评估大量因子时进行 FDR 控制
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验
