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
# <a id="data-quality-framework-validation-anomalies-and-remediation"></a>
#
# # 数据质量框架：验证、异常与修复
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 展示如何将生产级数据质量流水线的四个支柱应用于美国股票日频 OHLCV 数据：结构验证（OHLC 不变量、空值、重复值）、
# 异常检测（收益离群值、成交量尖峰、价格陈旧）、分布漂移（PSI）和数据接入卫生检查（缺口、重复值、公司行动检测）。
# 所有检查均来自 `ml4t.data.validation` 和 `ml4t.data.anomaly` 模块。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 运行 `OHLCVValidator` 并阅读问题报告，包括对注入错误的数据进行验证。
# - 理解为何在相同阈值下，MAD、Z-score 和 IQR 标记出的事件数量不同。
# - 计算总体稳定性指数（PSI），并了解分箱过程中丢失了哪些信息。
# - 使用同一文件中的拆股和分红列评估公司行动检测器。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 2 章 §2.3（数据质量框架）。使用清洗后面板的后续章节包括：`14_point_in_time_validation`（双时态数据卫生）、
# `15_survivorship_bias_detection` 和 `17_complete_pipeline`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已生成 Quandl/Wiki 美国股票 Parquet 文件（旧版数据集，截至 2018-03-27）。
# - 数据加载器 `data.load_us_equities`。
# - 已安装 `ml4t.data.validation` 和 `ml4t.data.anomaly` 程序包。

# %%
"""数据质量框架：验证、异常检测与修复。"""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import structlog
from ml4t.data.anomaly import (
    AnomalyManager,
    PriceStalenessDetector,
    ReturnOutlierDetector,
    VolumeSpikeDetector,
)
from ml4t.data.anomaly.config import (
    AnomalyConfig,
    PriceStalenessConfig,
    ReturnOutlierConfig,
    VolumeSpikeConfig,
)
from ml4t.data.validation import OHLCVValidator

from data import load_us_equities
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="quieting-the-library-not-the-interpreter"></a>
#
# ### 降低程序库日志，而非屏蔽解释器警告
#
# 异常检测和验证程序库通过 structlog 对每个标的、每个检测器记录一行日志，该日志绕过了标准库 logging；因此下方
# 单元会打印程序库的调试信息流，而不是自身结果。将 structlog 过滤级别设为 WARNING 可以解决这一问题，同时保留
# Python 自身的警告。直接调用 `warnings.filterwarnings("ignore")` 也能达到目的，但会屏蔽本 Notebook 需要看到的
# 警告：绘图调用若丢失替代文本会发出警告，而在 Papermill 环境下，该警告是唯一能发现此问题的信号。

# %%
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


def _to_date(value: object) -> object:
    """将 Polars 时间戳标量标准化为 `datetime.date`，便于打印。"""
    return value.date() if hasattr(value, "date") else value


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 每个检测器使用的阈值都在此处声明，而不是直接写入调用代码。使用它们的章节之前，值得先了解其中两个参数。
#
# `OUTLIER_THRESHOLD` 原样传给三个检测器；它们分别将该值乘以不同的尺度估计，因此相同阈值会在收益空间中产生
# 三种不同的截断点。第 2 节会测量这些截断点，而不是让差异停留在隐含状态。
#
# `SYMBOLS` 中包含五个大盘股代码，沿用旧版 Wiki/Quandl 数据集中的写法，因此使用 FB 而非 META。
#
# `CORPORATE_ACTION_THRESHOLD` 是隔夜收益阈值；超过该值的价格变动会被视为潜在公司行动。Wiki/Quandl 面板自身
# 提供了拆股比例和除息金额列，因此第 4 节可以根据这些字段评估阈值，而不是凭目测判断标记日期。

# %% tags=["parameters"]
SYMBOLS = ["AAPL", "MSFT", "GOOGL", "NVDA", "FB"]
DEMO_SYMBOL = "AAPL"

# 结构验证。
MAX_RETURN_THRESHOLD = 0.5  # 标记超过该幅度的日收益变动
STALENESS_DAYS_VALIDATOR = 5  # 连续出现该数量相同价格时标记

# 异常检测。
OUTLIER_THRESHOLD = 3.0  # 乘以各方法的尺度估计
OUTLIER_MIN_SAMPLES = 20
MAD_NORMAL_SCALE = 0.6745  # 标准正态分布的 MAD；将 MAD 换算到类似 sigma 的单位
VOLUME_WINDOW = 20
VOLUME_THRESHOLD = 3.0
STALENESS_DAYS_DETECTOR = 3

# 漂移检测。
PSI_BINS = 10
PSI_MODERATE = 0.1  # 低于此值表示无实质变化
PSI_SIGNIFICANT = 0.25  # 高于此值应采取行动

# 数据卫生检查。
MAX_GAP_DAYS = 5  # 比任何节假日周末间隔都长的阈值
CORPORATE_ACTION_THRESHOLD = 0.25  # 隔夜收益超过该值时视为潜在公司行动

# %%
OUTPUT_DIR = get_output_dir(2, "quality")

# %% [markdown]
# <a id="load-sample-data"></a>
#
# ## 读取样本数据
#
# 这是 2018 年之前的 Wiki/Quandl 美国股票面板。验证器和异常检测器可以处理任何包含
# `timestamp / open / high / low / close / volume` 的 DataFrame。

# %%
wiki_df = load_us_equities()
print(
    f"US equities loaded: {len(wiki_df):,} rows; "
    f"{wiki_df['timestamp'].min()} to {wiki_df['timestamp'].max()}"
)

datasets = {
    symbol: (
        wiki_df.lazy()
        .filter(pl.col("symbol") == symbol)
        .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .collect()
    )
    for symbol in SYMBOLS
}
missing = [s for s, df in datasets.items() if df.is_empty()]
if missing:
    raise RuntimeError(f"Symbols missing from Wiki/Quandl dataset: {missing}")

per_symbol_rows = pl.DataFrame(
    {
        "symbol": list(datasets),
        "rows": [len(df) for df in datasets.values()],
        "first": [_to_date(df["timestamp"].min()) for df in datasets.values()],
        "last": [_to_date(df["timestamp"].max()) for df in datasets.values()],
    }
)
per_symbol_rows

# %% [markdown]
# ---
#
# <a id="part-1-ohlc-invariant-validation"></a>
#
# ## 第 1 部分：OHLC 不变量验证
#
# **OHLC 不变量**是由四个字段定义决定的关系：
#
# | 不变量 | 成立原因 |
# |--------------------|---------------------|
# | High >= Low | 定义如此 |
# | High >= Open, Close | high 是最大值 |
# | Low <= Open, Close | low 是最小值 |
# | Prices > 0 | 价格不会为负 |
# | Volume >= 0 | 成交量不会为负 |
#
# 若违反这些关系，原因可能是供应商错误、传输损坏，或只对部分字段应用了价格调整。

# %%
validator = OHLCVValidator(
    check_nulls=True,
    check_price_consistency=True,
    negative_price_policy="forbid",
    check_negative_volume=True,
    check_duplicate_timestamps=True,
    check_chronological_order=True,
    check_price_staleness=True,
    check_extreme_returns=True,
    max_return_threshold=MAX_RETURN_THRESHOLD,
    staleness_threshold=STALENESS_DAYS_VALIDATOR,
)

validation_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "passed": (r := validator.validate(df)).passed,
            "issues": len(r.issues),
            "critical": r.critical_count,
            "errors": r.error_count,
        }
        for sym, df in datasets.items()
    ]
)
validation_summary

# %% [markdown]
# <a id="a-check-that-passes-has-not-been-tested"></a>
#
# ### 检查通过并不代表检查有效
#
# 所有标的都通过了检查，这既可能说明面板干净，也可能说明验证器失效。要区分这两种情况，需要给验证器提供已知的
# 错误数据：下方会为示例标的注入三种错误，每种都是验证器声称能够发现的类型，然后检查报告是否将三者全部识别。

# %%
clean_df = datasets[DEMO_SYMBOL]
highs = clean_df["high"].to_numpy().copy()
lows = clean_df["low"].to_numpy().copy()
volumes = clean_df["volume"].to_numpy().copy()

FAULT_ROWS = slice(10, 13)
FAULT_VOLUME_ROW = 20
FAULT_NULL_ROW = 30

highs[FAULT_ROWS] = lows[FAULT_ROWS] - 1.0
volumes[FAULT_VOLUME_ROW] = -1000
# 这里注入真正的 null，而非 NumPy NaN：Polars 会将 np.nan 存储为浮点 NaN，空值检查会忽略它；只有真正的 null
# 才能检验 OHLCVValidator 的 `check_nulls`。
close_col = pl.Series("close", clean_df["close"].to_numpy()).scatter(FAULT_NULL_ROW, None)

dirty_df = pl.DataFrame(
    {
        "timestamp": clean_df["timestamp"],
        "symbol": clean_df["symbol"],
        "open": clean_df["open"],
        "high": highs,
        "low": lows,
        "close": close_col,
        "volume": volumes,
    }
)

dirty_result = validator.validate(dirty_df)
print(f"Validation passed: {dirty_result.passed}")
print(f"Critical: {dirty_result.critical_count}, Errors: {dirty_result.error_count}")

_checks_fired = {issue.check for issue in dirty_result.issues}
for fault, check in [
    ("high below low", "price_consistency"),
    ("negative volume", "negative_volume"),
    ("null close", "null_values"),
]:
    print(f"  {fault:16s} -> {check:18s} {'fired' if check in _checks_fired else 'NOT FIRED'}")

dirty_issues = pl.DataFrame(
    [
        {
            "severity": issue.severity.name,
            "check": issue.check,
            "rows": issue.row_count or 0,
            "message": issue.message,
        }
        for issue in dirty_result.issues
    ]
)
dirty_issues

# %% [markdown]
# ---
#
# <a id="part-2-anomaly-detection"></a>
#
# ## 第 2 部分：异常检测
#
# 验证检查数据在结构上是否可能；异常检测则判断结构有效的数据是否异常：
#
# | 检测器 | 检测内容 | 方法 |
# |------------------------|--------------------------------|-----------------------|
# | ReturnOutlierDetector | 闪崩、拆股、价格暴涨 | MAD、Z-score、IQR |
# | VolumeSpikeDetector | 异常交易活动 | 滚动 Z-score |
# | PriceStalenessDetector | 数据缺口、流动性差的证券 | 连续价格不变 |

# %% [markdown]
# <a id="the-same-threshold-is-three-different-cutoffs"></a>
#
# ### 相同阈值会产生三个不同的截断点
#
# 三种收益离群值检测方法都使用阈值，将经过尺度调整的偏差与阈值比较，但它们采用的尺度并不相同：
#
# - **MAD**：当 $|r - \mathrm{median}|$ 超过 $\tau \cdot \mathrm{MAD} / c$ 时标记该收益。其中 MAD 是相对
#   中位数的绝对偏差中位数；$c$ 在 `MAD_NORMAL_SCALE` 中声明，等于标准正态分布的 MAD，用于将结果调整到与
#   标准差相同的尺度。
# - **Z-score**：当 $|r - \mathrm{mean}|$ 超过 $\tau \cdot \sigma$ 时标记。
# - **IQR**：当 $r$ 落在 $[Q_1 - \tau \cdot \mathrm{IQR},\ Q_3 + \tau \cdot \mathrm{IQR}]$ 范围之外时标记。
#
# 因此，在同一个阈值下运行三种方法，比较的是三个不同截断点，而不是同一个截断点的三种应用方式。下一个单元会
# 打印共享阈值在收益空间中对应的截断点，便于根据产生计数的实际边界解读结果。

# %%
sample_df = datasets[DEMO_SYMBOL]
_returns = sample_df.select(pl.col("close").pct_change().alias("r"))["r"].drop_nulls()

_median = _returns.median()
_mad = (_returns - _median).abs().median()
_mean, _sd = _returns.mean(), _returns.std()
_q1, _q3 = _returns.quantile(0.25), _returns.quantile(0.75)
_iqr = _q3 - _q1

cutoffs = pl.DataFrame(
    {
        "method": ["mad", "zscore", "iqr"],
        "scale_estimate": [_mad, _sd, _iqr],
        "lower_cutoff": [
            _median - OUTLIER_THRESHOLD * _mad / MAD_NORMAL_SCALE,
            _mean - OUTLIER_THRESHOLD * _sd,
            _q1 - OUTLIER_THRESHOLD * _iqr,
        ],
        "upper_cutoff": [
            _median + OUTLIER_THRESHOLD * _mad / MAD_NORMAL_SCALE,
            _mean + OUTLIER_THRESHOLD * _sd,
            _q3 + OUTLIER_THRESHOLD * _iqr,
        ],
    }
)
print(f"{DEMO_SYMBOL} daily returns, cutoffs implied by threshold {OUTLIER_THRESHOLD}:")
cutoffs

# %%
methods = ["mad", "zscore", "iqr"]

method_summary = pl.DataFrame(
    [
        {
            "method": m,
            "anomalies": len(
                ReturnOutlierDetector(
                    config=ReturnOutlierConfig(
                        method=m,
                        threshold=OUTLIER_THRESHOLD,
                        min_samples=OUTLIER_MIN_SAMPLES,
                    )
                ).detect(sample_df, symbol=DEMO_SYMBOL)
            ),
        }
        for m in methods
    ]
).join(cutoffs, on="method")
method_summary

# %% [markdown]
# 计数结果与截断范围一致：区间最窄的方法标记数量最多，计数排序与区间宽窄排序相同。
#
# MAD 区间最窄的原因需要仔细说明，因为直觉往往会得出相反结论。MAD 是稳健尺度估计，极端收益几乎不会改变它：
# 它是绝对偏差的中位数，少数极端交易日无法显著移动中位数。标准差没有这种保护，会被同一批极端值抬高。因此，
# 对厚尾收益序列而言，MAD 会远小于 σ；据此构造的截断区间更紧，更多收益会落在区间之外。MAD 标记更多，是因为
# 它在估计尺度时*忽略*了尾部，而不是因为它对尾部更敏感。

# %%
fig = go.Figure(
    go.Bar(
        x=[m.upper() for m in method_summary["method"].to_list()],
        y=method_summary["anomalies"].to_list(),
        marker_color=COLORS["slate"],
        text=method_summary["anomalies"].to_list(),
        textposition="outside",
    )
)
fig.update_layout(
    title=f"{DEMO_SYMBOL} return outliers flagged, by method",
    xaxis_title="Method",
    yaxis_title="Events flagged",
    height=400,
)
show_plotly_with_alt(
    fig,
    "A bar chart of three bars labelled MAD, ZSCORE and IQR, each showing how many return "
    "outliers that method flagged. The MAD bar is several times taller than the other two, "
    "which are of similar height to each other, with the IQR bar the shortest.",
)

# %% [markdown]
# <a id="what-the-detector-cannot-tell-you"></a>
#
# ### 检测器无法告诉你的内容
#
# 该序列中最大的标记变动并非数据故障，而是未复权价格面板中的拆股和财报暴跌。收益离群值检测器只能定位大幅变动，
# 无法解释其成因，因此下表是待调查清单，而非缺陷列表；第 4 节会展示如何判断其中一种情况。

# %%
mad_anomalies = ReturnOutlierDetector(
    config=ReturnOutlierConfig(
        method="mad", threshold=OUTLIER_THRESHOLD, min_samples=OUTLIER_MIN_SAMPLES
    )
).detect(sample_df, symbol=DEMO_SYMBOL)

top_mad = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "return_pct": float(a.value),  # `value` 已经是百分数
        }
        for a in sorted(mad_anomalies, key=lambda x: abs(x.value), reverse=True)[:5]
    ]
)
top_mad

# %%
returns_df = sample_df.with_columns((pl.col("close").pct_change() * 100).alias("return_pct"))
anomaly_dates = {_to_date(a.timestamp) for a in mad_anomalies}
flagged = returns_df.with_columns(
    pl.col("timestamp")
    .map_elements(lambda t: _to_date(t) in anomaly_dates, return_dtype=pl.Boolean)
    .alias("flagged")
)
flagged_pts = flagged.filter(pl.col("flagged"))

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=returns_df["timestamp"].to_list(),
        y=returns_df["return_pct"].to_list(),
        mode="lines",
        line=dict(color=COLORS["slate"], width=0.6),
        name="Daily return (%)",
    )
)
fig.add_trace(
    go.Scatter(
        x=flagged_pts["timestamp"].to_list(),
        y=flagged_pts["return_pct"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["copper"], size=5),
        name="MAD-flagged",
    )
)
fig.update_layout(
    title=f"{DEMO_SYMBOL} daily returns, with MAD-flagged days marked",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A line chart of daily percentage returns across nearly four decades, with flagged days "
    "marked as separate points. The line is a dense band a few percent wide with occasional "
    "long excursions, one of them reaching far below the rest of the series. The marked "
    "points sit on the outer edges of the band throughout, and are denser in the earlier and "
    "more volatile stretches than in the later years.",
)

# %% [markdown]
# ### VolumeSpikeDetector
#
# 标记滚动窗口成交量 Z-score 超过阈值的观测。

# %%
volume_anomalies = VolumeSpikeDetector(
    config=VolumeSpikeConfig(
        window=VOLUME_WINDOW,
        threshold=VOLUME_THRESHOLD,
        min_volume=0,
        min_samples=OUTLIER_MIN_SAMPLES,
    )
).detect(sample_df, symbol=DEMO_SYMBOL)

top_volume = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "volume": int(a.value),
            "ratio_vs_avg": (
                a.value / a.metadata["average_volume"] if a.metadata.get("average_volume") else None
            ),
        }
        for a in sorted(volume_anomalies, key=lambda x: x.value, reverse=True)[:5]
    ]
)
print(f"{DEMO_SYMBOL} volume spikes: {len(volume_anomalies)}")
top_volume

# %% [markdown]
# ### PriceStalenessDetector
#
# 标记连续多个相同价格的情况；从文件内部看，数据源中断和证券没有交易都会呈现为这种形态。

# %%
stale_anomalies = PriceStalenessDetector(
    config=PriceStalenessConfig(max_unchanged_days=STALENESS_DAYS_DETECTOR, check_close_only=False)
).detect(sample_df, symbol=DEMO_SYMBOL)
print(
    f"{DEMO_SYMBOL} stale-price runs longer than {STALENESS_DAYS_DETECTOR} days: "
    f"{len(stale_anomalies)}"
)

# %% [markdown]
# <a id="anomalymanager-running-all-three-across-the-universe"></a>
#
# ### AnomalyManager：对整个资产池运行三种检测器
#
# `AnomalyManager` 会协调三个检测器并按标的报告结果。它会直接合并各检测器返回的记录，而不对其进行去重；因此，
# 同一天若既是收益离群值又是成交量尖峰，就会出现两条记录。下方的每行事件数统计的是每行对应的事件数，而非至少
# 包含一个事件的行占比，因此可能大于 1。

# %%
anomaly_config = AnomalyConfig(
    enabled=True,
    report_severity_threshold="warning",
    return_outliers=ReturnOutlierConfig(method="mad", threshold=OUTLIER_THRESHOLD),
    volume_spikes=VolumeSpikeConfig(window=VOLUME_WINDOW, threshold=VOLUME_THRESHOLD),
    price_staleness=PriceStalenessConfig(max_unchanged_days=STALENESS_DAYS_VALIDATOR),
)
manager = AnomalyManager(config=anomaly_config)
reports = manager.analyze_batch(datasets)

batch_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "rows": len(datasets[sym]),
            "total_anomalies": len(rep.anomalies),
            "critical": len(rep.get_critical_anomalies()),
        }
        for sym, rep in reports.items()
    ]
).with_columns((pl.col("total_anomalies") / pl.col("rows")).alias("anomalies_per_row"))
batch_summary

# %% [markdown]
# ---
#
# <a id="part-3-population-stability-index-psi"></a>
#
# ## 第 3 部分：Population Stability Index（PSI）
#
# PSI 用于衡量分布漂移，即近期数据是否仍遵循历史基准分布。将基准分布按分位数分箱，统计当前序列落入各箱的比例，
# 再计算下式总和：
#
# $$\mathrm{PSI} = \sum_i (p_i^{\text{current}} - p_i^{\text{baseline}})
# \log \frac{p_i^{\text{current}}}{p_i^{\text{baseline}}}$$
#
# 常见解读阈值在参数单元中声明，并在下方打印，而不在此段落中写死，以免代码和文字描述发生偏离。

# %%
print("PSI reading thresholds, as declared:")
print(f"  below {PSI_MODERATE:<12} no material change")
print(f"  {f'{PSI_MODERATE} to {PSI_SIGNIFICANT}':<18} moderate shift, investigate")
print(f"  above {PSI_SIGNIFICANT:<12} significant shift, act")

# %% [markdown]
# <a id="the-binning-decides-what-the-measure-can-see"></a>
#
# ### 分箱方式决定该指标能够看到什么
#
# 分箱边界由基准分布的分位数确定，因此最外侧边界就是基准数据自身的最小值和最大值。当前观测值若超出任一边界，
# 就会落在所有分箱之外，并被直方图静默丢弃。
#
# 这恰好会影响 PSI 想要检测的对象。比基准数据中任何值都更极端的观测，是分布发生漂移的最强证据，而封闭边界会将
# 这些观测直接丢弃。下方实现将最外侧分箱扩展到无穷，并报告因此重新纳入多少观测，使封闭分箱造成的影响清晰可见，
# 而非假设它很小。


# %%
def calculate_psi(
    baseline: pl.Series,
    current: pl.Series,
    n_bins: int = PSI_BINS,
    epsilon: float = 1e-6,
    open_outer_bins: bool = True,
) -> tuple[float, pl.DataFrame]:
    """计算基准分布与当前分布之间的总体稳定性指数（PSI）。

    ``open_outer_bins`` 为真时，首尾分箱边界分别扩展到负无穷和正无穷，因此所有当前观测都会被计入；为假时，
    外侧边界使用基准数据本身的极值，超出边界的观测会被丢弃，这与普通直方图的行为相同。
    """
    baseline_clean = baseline.drop_nulls()
    current_clean = current.drop_nulls()

    percentiles = [i / n_bins for i in range(n_bins + 1)]
    bin_edges = [baseline_clean.quantile(p) for p in percentiles]

    unique_edges = [bin_edges[0]]
    for edge in bin_edges[1:]:
        if edge <= unique_edges[-1]:
            edge = unique_edges[-1] + epsilon
        unique_edges.append(edge)
    if open_outer_bins:
        unique_edges = [-np.inf, *unique_edges[1:-1], np.inf]

    baseline_counts = np.histogram(baseline_clean.to_numpy(), bins=unique_edges)[0]
    current_counts = np.histogram(current_clean.to_numpy(), bins=unique_edges)[0]
    baseline_pct = np.maximum(baseline_counts / len(baseline_clean), epsilon)
    current_pct = np.maximum(current_counts / len(current_clean), epsilon)

    psi_values = (current_pct - baseline_pct) * np.log(current_pct / baseline_pct)
    breakdown = pl.DataFrame(
        {
            "bin": list(range(1, n_bins + 1)),
            "baseline_pct": baseline_pct.round(4),
            "current_pct": current_pct.round(4),
            "psi_contribution": psi_values.round(4),
            "baseline_counted": baseline_counts,
            "current_counted": current_counts,
        }
    )
    return float(np.sum(psi_values)), breakdown


# %%
df = datasets[DEMO_SYMBOL].with_columns((pl.col("close").pct_change() * 100).alias("return_pct"))
midpoint = len(df) // 2
baseline_returns = df["return_pct"][:midpoint]
current_returns = df["return_pct"][midpoint:]

psi_value, psi_breakdown = calculate_psi(baseline_returns, current_returns)
psi_closed, closed_breakdown = calculate_psi(
    baseline_returns, current_returns, open_outer_bins=False
)

_current_n = current_returns.drop_nulls().len()
_dropped = _current_n - int(closed_breakdown["current_counted"].sum())
psi_severity = (
    "no material change"
    if psi_value < PSI_MODERATE
    else "moderate shift"
    if psi_value < PSI_SIGNIFICANT
    else "significant shift"
)
print(
    f"{DEMO_SYMBOL} daily-return PSI: {psi_value:.4f} ({psi_severity})\n"
    f"Baseline: {_to_date(df['timestamp'][0])} to {_to_date(df['timestamp'][midpoint])}\n"
    f"Current:  {_to_date(df['timestamp'][midpoint])} to {_to_date(df['timestamp'][-1])}"
)
print(
    f"\nWith the outer bins closed at the baseline's own range: PSI {psi_closed:.4f}, "
    f"and {_dropped} of {_current_n:,} current observations counted in no bin at all."
)
print(
    "  Those observations lie outside everything the baseline contained, which is the case "
    "the measure is for."
)
psi_breakdown

# %% [markdown]
# <a id="the-baseline-bins-are-not-equal-and-the-largest-one-drives-the-result"></a>
#
# ### 基准分箱并不均等，最大分箱主导结果
#
# 每个分位数分箱本应包含相同比例的基准数据，但上表显示有两个分箱并非如此。分位数边界无法拆分点质量：如果某个
# 数值出现频率足以跨越边界，该值的所有副本都会落在同一侧，导致相邻分箱不均衡。日收益在零点恰好存在这样的点
# 质量；下一个单元会分别测量前后两段样本中的零收益比例。
#
# 这不是单纯的记账问题。逐箱贡献可以说明统计量来自哪里。

# %%
_zero_baseline = (baseline_returns.drop_nulls() == 0).sum()
_zero_current = (current_returns.drop_nulls() == 0).sum()
_n_baseline = baseline_returns.drop_nulls().len()
_n_current = current_returns.drop_nulls().len()
print(
    f"Returns of exactly zero: baseline {_zero_baseline:,} of {_n_baseline:,} "
    f"({100 * _zero_baseline / _n_baseline:.2f}%), current {_zero_current:,} of "
    f"{_n_current:,} ({100 * _zero_current / _n_current:.2f}%)"
)

_top = psi_breakdown.sort("psi_contribution", descending=True).row(0, named=True)
print(
    f"Largest single contribution: bin {_top['bin']}, "
    f"{_top['psi_contribution']:.4f} of the total {psi_value:.4f} "
    f"({100 * _top['psi_contribution'] / psi_value:.0f}%)"
)
print(
    f"  its baseline share is {psi_breakdown['baseline_pct'][_top['bin'] - 1]:.1%}, "
    f"not the {1 / PSI_BINS:.0%} an equal split would give"
)

# %% [markdown]
# 前半段样本中的零收益并列组规模很大，后半段则几乎消失；与其相邻的分箱贡献了整个统计量的大部分。接下来很自然
# 会尝试解释这一并列组，首先想到的原因是最小报价单位：美国股票在 2001 年转为十进制报价之前使用分数报价，因此
# 小幅变动可能被舍入成零。该文件可以检验这一解释，因为它对并列组*应在何时*消失作出了预测。

# %%
zeros_by_year = (
    df.drop_nulls("return_pct")
    .group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg((pl.col("return_pct") == 0).mean().alias("zero_share"), pl.len().alias("days"))
    .sort("year")
)
print(f"Share of {DEMO_SYMBOL} days with a return of exactly zero, by year:")
with pl.Config(tbl_rows=-1):
    print(zeros_by_year)

# %% [markdown]
# 预测未能成立。并列组并非在改用十进制报价时才缩小，而是在更早的 20 世纪 90 年代末开始变小；到 2001 年之前，
# 其比例已经降至百分之几。无论原因是更早从八分之一美元改为十六分之一美元的报价单位、这只股票在该时期价格和
# 成交量的上升，还是其他因素，某个已知日期发生的报价单位变化都与时间不符；当前计算也无法区分这些可能原因。
#
# 因此，本节的结论止于证据所能支持的范围：分布确实发生了变化；统计量的大部分来自一个分箱，而该分箱的基准占比
# 受到零值并列组的影响；并列组在 20 世纪 90 年代末变小，但该文件无法确定原因。汇总数值容易让人得出“收益变得
# 更平稳”的结论，但这一解读依赖于外侧分箱；它们确实失去了质量，却只贡献了统计量的一小部分。
#
# 一般性结论是：**漂移分数能够定位变化，却不能解释变化原因。** 阅读逐箱贡献可以提出值得追问的问题；要回答这个
# 问题，需要该序列之外的证据。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=psi_breakdown["bin"].to_list(),
        y=(psi_breakdown["baseline_pct"] * 100).to_list(),
        name="Baseline %",
        marker_color=COLORS["slate"],
    )
)
fig.add_trace(
    go.Bar(
        x=psi_breakdown["bin"].to_list(),
        y=(psi_breakdown["current_pct"] * 100).to_list(),
        name="Current %",
        marker_color=COLORS["copper"],
    )
)
fig.add_hline(y=100 / PSI_BINS, line_dash="dash", line_color=COLORS["amber"], line_width=1)
fig.update_layout(
    title=f"{DEMO_SYMBOL} return-decile membership, baseline against current",
    xaxis_title="Baseline decile bin",
    yaxis_title="Share of observations (%)",
    barmode="group",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A grouped bar chart with ten baseline decile bins on the horizontal axis and two bars "
    "per bin, one for the baseline share and one for the current share, against a dashed "
    "reference line at ten percent. Most baseline bars sit on the reference line, but the "
    "fifth is well below it and the sixth well above. The current bars fall below the line in "
    "the outermost bins on both sides and rise above it through the middle, most sharply in "
    "the fifth bin, where the current bar is more than twice the baseline one.",
)

# %% [markdown]
# ---
#
# <a id="part-4-data-hygiene"></a>
#
# ## 第 4 部分：数据卫生
#
# 缺口检测、重复数据去除和公司行动提示。

# %% [markdown]
# <a id="gap-detection"></a>
#
# ### 缺口检测
#
# 周末会使相邻行之间相隔三个自然日；周末相邻的一天节假日会产生四天间隔；如果周末两侧都是节假日，则会相隔五天。
# 阈值必须高于日历本身可能产生的间隔，因此要先打印间隔长度分布，再据此设定阈值。关键在于分布中是否存在断层：
# 如果正常情况集中在一个取值，而下一个出现的取值远大于它，那么取两者之间的阈值即可区分日历休市和数据故障；
# 如果两者之间没有明显间隔，任何阈值都无法做到这一点。


# %%
def detect_gaps(df: pl.DataFrame, max_gap_days: int = MAX_GAP_DAYS) -> pl.DataFrame:
    """返回与前一时间戳间隔超过 `max_gap_days` 的数据行。"""
    return (
        df.sort("timestamp")
        .with_columns(
            pl.col("timestamp").diff().dt.total_days().alias("days_since_prev"),
            pl.col("timestamp").shift(1).alias("prev_timestamp"),
        )
        .filter(pl.col("days_since_prev") > max_gap_days)
        .select(["prev_timestamp", "timestamp", "days_since_prev"])
    )


# %%
gap_sizes = (
    pl.concat(
        [
            df.sort("timestamp")
            .with_columns(pl.col("timestamp").diff().dt.total_days().alias("days"))
            .select("days")
            .drop_nulls()
            for df in datasets.values()
        ]
    )
    .group_by("days")
    .len()
    .sort("days")
)
print("Calendar days between consecutive rows, pooled across the universe:")
print(gap_sizes)

gap_rows = []
for symbol, df in datasets.items():
    for row in detect_gaps(df).iter_rows(named=True):
        gap_rows.append(
            {
                "symbol": symbol,
                "prev_date": _to_date(row["prev_timestamp"]),
                "next_date": _to_date(row["timestamp"]),
                "days": int(row["days_since_prev"]),
            }
        )
gap_table = (
    pl.DataFrame(gap_rows)
    if gap_rows
    else pl.DataFrame({"symbol": [], "prev_date": [], "next_date": [], "days": []})
)
print(f"\nGaps longer than {MAX_GAP_DAYS} days: {gap_table.height}")
gap_table

# %% [markdown]
# 有一个日期的缺口出现在当时所有已上市标的中：2001 年 9 月 11 日之后的 NYSE 休市。缺口中没有这一天的两个标的
# 当时尚未上市，Notebook 顶部的覆盖表可以确认这一点。如果一个缺口同时出现在当时所有交易标的中，那是市场事件；
# 若只有一个标的出现缺口，而其他标的继续报价，才值得进一步调查。

# %% [markdown]
# <a id="deduplication"></a>
#
# ### 重复数据去除
#
# 数据供应商在增量更新时重新发送重叠日期范围，就会产生重复记录。保留第一份还是最后一份，取决于原始数据流还是
# 修订数据更可信；仅凭行数无法回答这个问题。

# %%
sample = datasets[DEMO_SYMBOL].head(100)
df_with_dups = pl.concat([sample, sample.head(10)]).sort("timestamp")
print(
    f"Original: {len(df_with_dups)} rows; keep first: "
    f"{df_with_dups.unique(subset=['timestamp'], keep='first').shape[0]} rows; "
    f"keep last: {df_with_dups.unique(subset=['timestamp'], keep='last').shape[0]} rows"
)

# %% [markdown]
# <a id="corporate-action-detection-scored-against-the-files-own-answer"></a>
#
# ### 公司行动检测，并以文件自身记录作为标准评估
#
# 拆股和大额特别分红会产生远超正常范围的隔夜收益，因此基于隔夜收益的阈值能够发现这些事件；但它也会捕捉所有
# 幅度较大的真实市场变动，仅凭收益无法区分两者。
#
# 该面板无需猜测，因为它在价格数据旁提供了 `split_ratio` 和 `ex-dividend` 两列，因此可以评估阈值输出：每个
# 拆股比例不等于 1 的日期都属于公司行动；阈值标记却未匹配到这些日期的记录，就是使用该阈值所付出的代价。


# %%
def detect_corporate_actions(
    df: pl.DataFrame, threshold: float = CORPORATE_ACTION_THRESHOLD
) -> pl.DataFrame:
    """标记幅度超过 `threshold` 的隔夜收益。"""
    return (
        df.with_columns(pl.col("close").shift(1).alias("prev_close"))
        .with_columns(((pl.col("open") / pl.col("prev_close")) - 1).alias("overnight_return"))
        .filter(pl.col("overnight_return").abs() > threshold)
        .select(["timestamp", "prev_close", "open", "overnight_return"])
    )


# %%
truth = (
    wiki_df.lazy()
    .filter(pl.col("symbol").is_in(SYMBOLS) & (pl.col("split_ratio") != 1.0))
    .select("symbol", "timestamp", "split_ratio")
    .collect()
)

events_rows = []
for symbol, df in datasets.items():
    for row in detect_corporate_actions(df).iter_rows(named=True):
        events_rows.append(
            {
                "symbol": symbol,
                "timestamp": row["timestamp"],
                "date": _to_date(row["timestamp"]),
                "prev_close": round(row["prev_close"], 2),
                "open": round(row["open"], 2),
                "overnight_pct": round(row["overnight_return"] * 100, 1),
            }
        )
events_table = pl.DataFrame(events_rows)

scored = events_table.join(truth, on=["symbol", "timestamp"], how="left")
_caught = truth.join(
    events_table.select("symbol", "timestamp").with_columns(pl.lit(True).alias("flagged")),
    on=["symbol", "timestamp"],
    how="left",
)
_recall_num = _caught.filter(pl.col("flagged").is_not_null()).height
_not_splits = scored.filter(pl.col("split_ratio").is_null())

print(f"Recorded splits in this universe: {truth.height}")
print(f"  flagged by the {CORPORATE_ACTION_THRESHOLD:.0%} overnight threshold: {_recall_num}")
print(f"Flags raised in total: {events_table.height}")
print(
    f"  of which match no recorded split: {_not_splits.height} "
    f"({100 * _not_splits.height / events_table.height:.0f}%)"
)
_not_splits.select("symbol", "date", "prev_close", "open", "overnight_pct").sort("date")

# %% [markdown]
# 该阈值没有漏掉资产池中的任何拆股，但约三分之一的标记日期并无拆股记录。其中一个仍然属于公司行动，只是记录在
# 同一文件的其他字段中：2014 年 4 月 GOOGL C 类股的分配记在 `ex-dividend` 列，而非拆股比例列。这提醒我们，
# “公司行动”可能分布在多个字段，而不是一个字段。其余标记都是正常的大幅变动，其中包括一次财报发布后的暴跌。
#
# 因此，检测器输出的是候选列表；只有该文件本身包含标准答案时，才能计算其误报率。若数据流中没有这些字段，同一
# 阈值仍会产生同样的候选列表，但无法评估其准确性。两种情况的区别在于公司行动数据是否可用，而非检测代码本身。

# %%
fig = go.Figure()
for label, frame, color in [
    ("Matches a recorded split", scored.filter(pl.col("split_ratio").is_not_null()), "slate"),
    ("No recorded split", _not_splits, "copper"),
]:
    fig.add_trace(
        go.Scatter(
            x=frame["date"].to_list(),
            y=frame["overnight_pct"].to_list(),
            mode="markers",
            marker=dict(color=COLORS[color], size=8),
            text=frame["symbol"].to_list(),
            hovertemplate="%{text}<br>%{x|%Y-%m-%d}: %{y:.1f}%<extra></extra>",
            name=label,
        )
    )
for sign in (1, -1):
    fig.add_hline(
        y=sign * CORPORATE_ACTION_THRESHOLD * 100,
        line_dash="dash",
        line_color=COLORS["amber"],
        line_width=1,
    )
fig.update_layout(
    title="Flagged overnight returns, split-matched and not",
    xaxis_title="Date",
    yaxis_title="Overnight return (%)",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A scatter plot of flagged overnight returns against date, in two colours for whether the "
    "date matches a recorded split. Dashed reference lines mark the plus and minus threshold. "
    "Most points sit near minus fifty percent and are split-matched, with one far lower. The "
    "unmatched points are spread on both sides, mostly just outside the threshold lines.",
)

# %% [markdown]
# ---
#
# <a id="part-5-production-quality-pipeline"></a>
#
# ## 第 5 部分：生产数据质量流程
#
# 将验证、异常检测和重复数据去除整合在一起，并对严重错误执行隔离处理。


# %%
def quality_check_pipeline(
    df: pl.DataFrame,
    symbol: str,
    quarantine_dir: Path,
    anomaly_cfg: AnomalyConfig | None = None,
) -> tuple[pl.DataFrame, dict]:
    """依次执行验证、异常检测和去重；发现严重问题时将数据隔离。"""
    results: dict = {
        "symbol": symbol,
        "timestamp": datetime.now().isoformat(),
        "input_rows": len(df),
        "actions": [],
    }

    validation = OHLCVValidator().validate(df)
    results["validation_issues"] = len(validation.issues)
    results["actions"].append(
        f"{'PASS' if validation.passed else 'FAIL'} Validation: {len(validation.issues)} issues"
    )

    if not validation.passed:
        critical = [i for i in validation.issues if i.severity.value == "critical"]
        if critical:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            path = quarantine_dir / f"{symbol}_{datetime.now():%Y%m%d_%H%M%S}.parquet"
            df.write_parquet(path)
            results["actions"].append(f"QUARANTINED: {path.name}")

    mgr = AnomalyManager(config=anomaly_cfg) if anomaly_cfg else AnomalyManager()
    report = mgr.analyze(df, symbol)
    results["anomaly_count"] = len(report.anomalies)
    results["actions"].append(f"Anomalies: {len(report.anomalies)}")

    duplicates = len(df) - df["timestamp"].n_unique()
    if duplicates > 0:
        df = df.unique(subset=["timestamp"], keep="last")
        results["actions"].append(f"Removed {duplicates} duplicates")

    results["output_rows"] = len(df)
    results["status"] = (
        "PASS" if validation.passed and not report.get_critical_anomalies() else "REVIEW"
    )
    return df, results


# %%
quarantine_dir = OUTPUT_DIR / "quarantine"
pipeline_rows = []
for symbol, df in datasets.items():
    _, result = quality_check_pipeline(df, symbol, quarantine_dir, anomaly_config)
    pipeline_rows.append(
        {
            "symbol": symbol,
            "status": result["status"],
            "input_rows": result["input_rows"],
            "output_rows": result["output_rows"],
            "validation_issues": result["validation_issues"],
            "anomalies": result["anomaly_count"],
        }
    )
pipeline_summary = pl.DataFrame(pipeline_rows)
pipeline_summary

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **验证器通过检查，并不能说明任何问题，除非先给它展示一个故障。** 这里所有标的都通过了；即使验证器关闭了
#    所有检查，也会得到同样结果。要区分两者，只需注入各类故障并确认哪些检查会触发，准备工作只需三行代码。
#
# 2. **三个方法使用同一个阈值，实际上对应三个不同截断点。** MAD、Z-score 和 IQR 分别将阈值乘以各自的尺度估计，
#    因此在将截断点转换为数据单位并打印之前，不能直接比较它们标记的数量。上方已经打印截断点；标记数量的排序与
#    截断范围的宽窄顺序一致。
#
# 3. **MAD 标记更多，是因为它估计尺度时忽略尾部，而非因为它能看到尾部。** 它的尺度估计是偏差的中位数，极端
#    日期无法显著改变该数值；因此在厚尾序列中，MAD 会远小于标准差，基于 MAD 构造的区间也相应更窄。直觉上的
#    解释往往恰好相反，误解了其机制。
#
# 4. **PSI 的大部分数值可能来自一个并非十分位的分箱。** 分位数边界无法拆分点质量，而日收益在零点存在点质量，
#    因此相邻两个分箱会不均衡；较大的偏差也会出现在并列组旁边，而非尾部。逐箱贡献可以显示这一点，单独的 PSI
#    总值则不能。并列组为何缩小是另一个问题；上方年度计数排除了一个显而易见的解释，但没有给出替代解释。
#
# 5. **PSI 的分箱也会丢弃 PSI 本要发现的观测。** 根据基准分位数设置的分箱边界止于基准数据自身的极值，因此当前
#    观测若比历史上任何值都极端，就不会落入任何分箱，并被直方图丢弃。上方打印了丢弃数量。将外侧分箱开放不会
#    增加成本，却能消除一个正对最强漂移证据的盲点。
#
# 6. **异常检测器生成待调查队列，而无法自行判定异常原因。** 隔夜收益阈值没有漏掉资产池中的任何拆股记录，但超过
#    三分之一的标记与拆股无关：其中一个公司行动记录在同一文件的另一列，另一些则是正常的大幅变动。只有因为该文件
#    包含拆股和分红列，才能评估检测结果；如果数据流不包含这些字段，就无法评价同一份候选列表。
#
# 7. **未复权面板会使正确的检测器在真实市场事件上触发。** 应在上游完成复权，或在流水线隔离数据前提供可查询的
#    公司行动数据源；否则就会把市场真实发生变动的日期隔离掉。
#
# **下一步**：`14_point_in_time_validation` 会在此处展示的结构检查基础上，加入时间维度和双时态查询。
