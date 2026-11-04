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
# **Docker 镜像**：`ml4t`

# %% [markdown]
# <a id="label-engineering-methods"></a>
#
# # 标签工程方法
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.2 节 - 标签工程
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 使用真实 ETF 数据，为基于机器学习的交易策略演示**全部主要标签方法**，
# 并作为后续建模章节选择和配置标签的统一参考。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解固定期限标签与路径依赖标签的区别
# 2. 比较时间序列分位数方法与**横截面**分位数方法
# 3. 使用固定阈值和 ATR 阈值实现三重障碍标签
# 4. 通过价格路径实例观察障碍的触发机制
# 5. 理解锚点对齐，即 close-to-close 与 next-open 的区别
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `01_data_quality_diagnostics`：建立本 notebook 使用的 ETF 覆盖率基准。
# - 熟悉避免数据泄漏的数据切分（第 6 章，*数据泄漏与估计偏差*）以及前瞻收益的定义。
# - 掌握 Polars DataFrame 操作和基础统计方法（t 统计量、分位数）。
#
# <a id="data-contract"></a>
#
# ## 数据契约
#
# - **输入**：数据加载器提供的真实 ETF OHLCV 数据（单资产示例使用 SPY，横截面示例使用完整资产池）
# - **输出**：仅供教学演示的标签示例。各案例研究会在自己的 `02_labels` notebook 中生成正式标签，并从该案例的
#   `config/setup.yaml` 读取期限，再通过 `utils.artifact_specs.resolve_label_horizon` 获取。

# %%
"""标签方法：用于监督学习的固定期限、横截面和事件驱动标签。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.engineer.config.labeling import LabelingConfig
from ml4t.engineer.labeling import (
    atr_triple_barrier_labels,
    calculate_label_uniqueness,
    compute_bet_size,
    fixed_time_horizon_labels,
    meta_labels,
    rolling_percentile_binary_labels,
    sequential_bootstrap,
    trend_scanning_labels,
    triple_barrier_labels,
)
from plotly.subplots import make_subplots
from scipy import stats as sp_stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时也会注册 ML4T 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# 稳健识别标签字段，避免依赖脆弱的硬编码字段名。


# %%
def first_col_matching_any(df: pl.DataFrame, needles: Sequence[str]) -> str:
    """
    返回名称中包含 needles 任一子字符串的首个字段。
    如果没有匹配字段，则抛出 ValueError。
    """
    lowered = [(c, c.lower()) for c in df.columns]
    for c, c_low in lowered:
        for n in needles:
            if n.lower() in c_low:
                return c
    raise ValueError(f"No column found matching: {needles}")


# %% [markdown]
# <a id="load-sample-data"></a>
#
# ## 加载示例数据
#
# 示例使用 ETF 资产池。单资产示例使用 SPY，横截面分析使用完整资产池。

# %%
# 加载 ETF 资产池
etf = load_etfs()

# 筛选日期范围
date_filter = (pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d")) & (
    pl.col("timestamp") <= datetime.strptime(END_DATE, "%Y-%m-%d")
)

etf_filtered = (
    etf.filter(date_filter)
    .sort(["symbol", "timestamp"])
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
)

# 单资产示例使用 SPY
spy = etf_filtered.filter(pl.col("symbol") == "SPY").sort("timestamp")

print(f"ETF universe: {etf_filtered['symbol'].n_unique()} symbols")
print(f"SPY data: {len(spy):,} days from {spy['timestamp'].min()} to {spy['timestamp'].max()}")
spy.head()

# %% [markdown]
# <a id="fixed-time-horizon-labels"></a>
#
# ## 固定期限标签
#
# 最简单的方法是在固定窗口上计算前瞻收益，
# 也是基于因子的 ML 策略最常使用的标签形式。
#
# <a id="methods"></a>
#
# ### 方法
#
# | 方法 | 含义 | 适用任务 |
# |--------|-------------|----------|
# | `"returns"` | 原始百分比收益率 | 回归目标 |
# | `"binary"` | 收益率 > 0 时为 +1，否则为 -1 | 分类目标 |
# | `"log_returns"` | 对数收益率 | 统计性质更适合回归的目标 |

# %%
# 在日频数据中，21 个交易日通常作为“一个月”的近似期限
HORIZON = 21

labels_returns = fixed_time_horizon_labels(
    spy,
    horizon=HORIZON,
    method="returns",
    price_col="close",
)

# 稳健地识别生成的标签列
fh_label_col = first_col_matching_any(labels_returns, ["label_return", "label"])
print(f"Fixed Horizon Labels (horizon={HORIZON}):")
print(f"  Column added: {fh_label_col}")
labels_returns.select(["timestamp", "close", fh_label_col]).head(10)

# %% [markdown]
# <a id="return-vs-binary-comparison"></a>
#
# ### 收益率标签与二元标签比较
#
# 两种方法使用相同的前瞻窗口，但目标类型不同：
# 连续收益率用于回归，二元方向用于分类。

# %%
labels_binary = fixed_time_horizon_labels(
    spy,
    horizon=HORIZON,
    method="binary",
    price_col="close",
)

binary_label_col = first_col_matching_any(labels_binary, ["direction", "label"])

print("Return distribution:")
display(labels_returns[fh_label_col].describe())
print("Binary label distribution:")
display(labels_binary.group_by(binary_label_col).len().sort(binary_label_col))

# %% [markdown]
# <a id="anchor-alignment"></a>
#
# ## 锚点对齐
#
# **关键概念**：锚点决定从哪个时点开始计量收益率。即使期限相同，不同锚点也会生成不同标签。
#
# - **Close-to-close**：收盘时决策，计量从当日收盘到第 H 日收盘的收益
# - **Next-open-to-open**：收盘时决策，下一开盘价执行，并从该价格开始计量收益
#
# 锚点错位是隐蔽前视偏差最常见的来源之一。

# %%
# 计算两种锚点对齐方式
spy_anchors = spy.with_columns(
    [
        # Close-to-close：标准做法
        (pl.col("close").shift(-HORIZON) / pl.col("close") - 1).alias("ret_close_to_close"),
        # Next-open-to-open：在 close(t) 时决策，在 open(t+1) 执行，并在 open(t+horizon+1) 退出
        # 持有 `horizon` 个交易日意味着从决策时点到退出点相隔 horizon+1 根 K 线
        (pl.col("open").shift(-(HORIZON + 1)) / pl.col("open").shift(-1) - 1).alias(
            "ret_next_open_to_open"
        ),
    ]
).drop_nulls()

# 计算两种标签的差值
spy_anchors = spy_anchors.with_columns(
    [(pl.col("ret_close_to_close") - pl.col("ret_next_open_to_open")).alias("anchor_diff")]
)

print(f"Mean close-to-close return:    {spy_anchors['ret_close_to_close'].mean():.4f}")
print(f"Mean next-open-to-open return: {spy_anchors['ret_next_open_to_open'].mean():.4f}")
print(f"Mean difference:               {spy_anchors['anchor_diff'].mean():.4f}")
print(f"Std difference:                {spy_anchors['anchor_diff'].std():.4f}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=[
        "Anchor Difference Over Time",
        "Distribution of Anchor Differences",
    ],
    row_heights=[0.6, 0.4],
    vertical_spacing=0.22,
)

# 浅色线为原始日度差值，叠加 63 日滚动均值
fig.add_trace(
    go.Scatter(
        x=spy_anchors["timestamp"].to_list(),
        y=spy_anchors["anchor_diff"].to_numpy(),
        mode="lines",
        name="Daily",
        line=dict(width=0.3, color="rgba(100,100,100,0.3)"),
    ),
    row=1,
    col=1,
)

# 使用滚动均值观察结构性形态
rolling_mean = spy_anchors["anchor_diff"].rolling_mean(63)
fig.add_trace(
    go.Scatter(
        x=spy_anchors["timestamp"].to_list(),
        y=rolling_mean.to_numpy(),
        mode="lines",
        name="63-day MA",
        line=dict(width=1.5, color=COLORS["amber"]),
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=0.8, row=1, col=1)

# 差值直方图
fig.add_trace(
    go.Histogram(
        x=spy_anchors["anchor_diff"].to_numpy(),
        nbinsx=50,
        name="Distribution",
        showlegend=False,
        marker_color=COLORS["blue"],
    ),
    row=2,
    col=1,
)

fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_yaxes(title_text="Return difference", row=1, col=1)
fig.update_xaxes(title_text="Return difference", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)
fig.update_layout(
    height=550,
    title_text=f"Close-to-close minus next-open-to-open return ({HORIZON}-day)",
    font=dict(size=12),
    showlegend=True,
    legend=dict(x=0.02, y=0.98),
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two stacked panels of the difference between the close-to-close and "
        "next-open-to-open 21-day SPY return, 2015 to 2024. The top panel plots the "
        "daily difference as a thin grey line that oscillates within roughly plus or "
        "minus two percent, widening to plus or minus ten percent around the March 2020 "
        "crash, with an amber 63-day moving average that stays close to the zero line, "
        "its largest excursion in either direction too shallow to reach one percent. The "
        "bottom panel is a histogram of the same differences: a tall "
        "narrow peak centred on zero, roughly symmetric, with most observations inside "
        "plus or minus two percent and thin tails reaching eight percent."
    ),
)

# %%
# 展示锚点偏移的时间戳示例
spy_anchors.select(
    ["timestamp", "close", "open", "ret_close_to_close", "ret_next_open_to_open", "anchor_diff"]
).head(10)

# %% [markdown]
# 两种锚点的平均结果一致，但每笔交易的结果都不同。上方打印的平均差异与零无法区分，而其标准差与典型的日度变动同量级。因此，锚点选择在
# 汇总统计中不可见，却会决定每个单独标签。使用 close-to-close 标签训练的模型，会在策略无法实际成交的价格上接受评估。
#
# 如果日终信号在下一交易日开盘执行，标签锚点就应设为下一交易日开盘。

# %% [markdown]
# <a id="time-series-percentile-labels"></a>
#
# ## 时间序列分位数标签
#
# 标签相对于**单一标的**的近期历史确定，因此能够适应不同波动率状态。

# %%
# 二元分位数标签：收益率是否位于前 25%？
labels_ts_pct = rolling_percentile_binary_labels(
    spy,
    horizon=HORIZON,
    percentile=75,  # 前 25%
    direction="long",
    lookback_window=252,  # 1 年滚动窗口
    price_col="close",
)

# 稳健识别标签字段
ts_pct_label_col = first_col_matching_any(labels_ts_pct, ["label"])
print("Time-Series Percentile Labels (p75):")
print(f"  Column added: {ts_pct_label_col}")

# 展示分布
print("Label Distribution:")
display(labels_ts_pct.group_by(ts_pct_label_col).len().sort(ts_pct_label_col))

# %%
threshold_col = [c for c in labels_ts_pct.columns if "threshold" in c.lower()]
if threshold_col:
    fig = px.line(
        labels_ts_pct.to_pandas(),
        x="timestamp",
        y=threshold_col[0],
        title=f"Rolling 75th percentile of trailing {HORIZON}-day SPY returns",
    )
    fig.update_layout(height=350, xaxis_title="Date", yaxis_title="Return threshold")
    show_plotly_with_alt(
        fig,
        alt=(
            "A single navy line of the rolling 75th-percentile threshold for SPY 21-day "
            "returns from 2015 to 2024, computed over a 252-day lookback. The line starts "
            "near four percent, falls to below two percent through 2016, drifts up through "
            "2018 and 2019, and peaks near five and a half percent in early 2021. It falls "
            "back to below three percent in mid-2022 before rising again to around five "
            "percent in 2023 and easing to four percent by the end of 2024."
        ),
    )

# %% [markdown]
# 下方单元将标签器实际生成的阈值（而非重新推导出的阈值）与两个只根据各日期之前的数据计算的量进行相关性比较，因此比较过程不会看到该阈值
# 试图预测的未来信息。

# %% tags=["results"]
if threshold_col:
    _diag = (
        labels_ts_pct.select("timestamp", "close", threshold_col[0])
        .with_columns(
            daily=(pl.col("close") / pl.col("close").shift(1) - 1),
            completed=(pl.col("close") / pl.col("close").shift(HORIZON) - 1),
        )
        .with_columns(
            trailing_vol=pl.col("daily").rolling_std(252) * np.sqrt(252),
            trailing_drift=pl.col("completed").rolling_mean(252),
        )
        .drop_nulls()
    )
    print(f"Rolling threshold ({threshold_col[0]}), correlation against:")
    print(
        "  trailing 1-year realized volatility:          "
        f"{_diag.select(pl.corr(threshold_col[0], 'trailing_vol')).item():.2f}"
    )
    print(
        f"  trailing 1-year mean completed {HORIZON}-day return: "
        f"{_diag.select(pl.corr(threshold_col[0], 'trailing_drift')).item():.2f}"
    )

# %% [markdown]
# 阈值不是固定收益率，而是过去一年收益率的最高四分位值。它主要随历史窗口内的波动率变化，这是该方法通常强调的性质；但上方相关系数明显低于 1，
# 因为阈值也会随历史窗口内的漂移变化：即使离散程度不变，一年持续上涨也会抬高“最高四分位”的门槛。两种效应都会抬高阈值，仅凭曲线无法将它们区分。

# %% [markdown]
# <a id="cross-sectional-percentile-labels"></a>
#
# ## 横截面分位数标签
#
# **分位数标签最自然的用法**：在每个决策时点对资产池内的资产排序，
# 再标记最高和最低分位组。
#
# 这是股票和 ETF 轮动策略的标准做法。

# %%
# 为完整 ETF 资产池计算前瞻收益与横截面排名
etf_with_fwd = etf_filtered.with_columns(
    [(pl.col("close").shift(-HORIZON) / pl.col("close") - 1).over("symbol").alias("fwd_return")]
).drop_nulls(subset=["fwd_return"])

etf_cs = etf_with_fwd.with_columns(
    [
        pl.col("fwd_return").rank(method="average").over("timestamp").alias("rank"),
        pl.col("fwd_return").count().over("timestamp").alias("n_symbols"),
    ]
).with_columns(
    [
        # 分位数排名使用 0-100 标度，并处理单标的日期
        pl.when(pl.col("n_symbols") > 1)
        .then((pl.col("rank") - 1) / (pl.col("n_symbols") - 1) * 100)
        .otherwise(None)
        .alias("pct_rank")
    ]
)

print(f"Cross-sectional ranking: {len(etf_cs):,} asset-date observations")

# %% [markdown]
# 横截面分位数标签在每个决策时点 $t$ 对资产排序。
# 该过程天然符合时点正确性：时点 $t$ 的排名只使用截至时点 $t$ 已实现的收益，
# 不会把未来信息泄漏到标签构造中。

# %%
# 分配标签：最高五分位为 +1，最低五分位为 -1，其余为 0
QUINTILE_THRESHOLD = 20  # 最高/最低五分位
etf_cs = etf_cs.with_columns(
    [
        pl.when(pl.col("pct_rank") >= (100 - QUINTILE_THRESHOLD))
        .then(pl.lit(1))
        .when(pl.col("pct_rank") <= QUINTILE_THRESHOLD)
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("cs_label")
    ]
)

print(f"Cross-Sectional Labels ({HORIZON}d horizon, {QUINTILE_THRESHOLD}th percentile cutoffs):")
print(f"  Total observations: {len(etf_cs):,}")
display(etf_cs.group_by("cs_label").len().sort("cs_label"))

# %% [markdown]
# 每个类别的计数会随每日资产池规模而变化；比例不会，因为切分依据是排名。绘图前将计数转换为比例，才能看清标签的构造方式，而不是数据覆盖情况。

# %%
label_by_date = (
    etf_cs.group_by(["timestamp", "cs_label"])
    .len()
    .pivot(on="cs_label", index="timestamp", values="len")
    .sort("timestamp")
)

# 将样本数转换为占比
count_cols = [c for c in label_by_date.columns if c != "timestamp"]
if count_cols:
    label_by_date = label_by_date.with_columns([pl.col(c).fill_null(0) for c in count_cols])
    label_by_date = label_by_date.with_columns(
        pl.sum_horizontal([pl.col(c) for c in count_cols]).alias("_total")
    )
    label_by_date = label_by_date.with_columns(
        [
            pl.when(pl.col("_total") > 0)
            .then(pl.col(c) / pl.col("_total"))
            .otherwise(None)
            .alias(c)
            for c in count_cols
        ]
    )

# %%
# 展示类别占比随时间的变化
fig = go.Figure()
for label in [-1, 0, 1]:
    col_name = str(label)
    if col_name in label_by_date.columns:
        fig.add_trace(
            go.Scatter(
                x=label_by_date["timestamp"].to_list(),
                y=label_by_date[col_name].to_numpy(),
                mode="lines",
                name=f"Label {label}",
            )
        )

fig.update_layout(
    height=400,
    title=f"Cross-sectional label proportions by date (top/bottom {QUINTILE_THRESHOLD}%)",
    xaxis_title="Date",
    yaxis_title="Proportion",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Three flat lines across 2015 to 2024 showing the share of ETFs in each "
        "cross-sectional label class on each date. The neutral class sits just under "
        "0.6 and the two extreme classes sit just above 0.2, where they coincide exactly "
        "and plot as one line. The lines are horizontal apart from a few one-pixel steps "
        "around 2016, 2018 and 2019 where the number of ETFs with a forward return "
        "changes and the quintile cut lands on a different count."
    ),
)

# %%
# 展示横截面阈值随时间的变化
cs_thresholds = (
    etf_with_fwd.group_by("timestamp")
    .agg(
        [
            pl.col("fwd_return").quantile(QUINTILE_THRESHOLD / 100).alias("bottom_threshold"),
            pl.col("fwd_return").quantile(1 - QUINTILE_THRESHOLD / 100).alias("top_threshold"),
        ]
    )
    .sort("timestamp")
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=cs_thresholds["timestamp"].to_list(),
        y=cs_thresholds["top_threshold"].to_numpy(),
        mode="lines",
        name="Top 20% Threshold",
        line=dict(color=COLORS["positive"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=cs_thresholds["timestamp"].to_list(),
        y=cs_thresholds["bottom_threshold"].to_numpy(),
        mode="lines",
        name="Bottom 20% Threshold",
        line=dict(color=COLORS["negative"]),
    )
)
fig.update_layout(
    height=400,
    title=f"Cross-sectional cut points for the top and bottom {QUINTILE_THRESHOLD}%",
    xaxis_title="Date",
    yaxis_title=f"{HORIZON}-day return threshold",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two lines from 2015 to 2024 tracing the cross-sectional cut points that define "
        "the top and bottom ETF quintiles on each date. The green top-quintile line sits "
        "mostly between zero and plus ten percent and the red bottom-quintile line mostly "
        "between zero and minus ten percent, so the band between them is usually about "
        "ten percentage points wide. The band narrows to a few percentage points in the "
        "calm stretches of 2017 and 2024, and blows out in March 2020 to a single spike "
        "reaching plus twenty-six percent above and minus forty percent below."
    ),
)

# %% [markdown]
# 两幅图从相反角度表达同一点。各类别比例由构造方式固定，因此第一幅图按设计呈平坦状态，且不包含市场信息；其中的小台阶反映 ETF 数量变化，
# 而非收益率变化。所有波动都体现在第二幅图中：在平静月份，基金进入最高五分位所需的收益率只有几个百分点；在市场失序时则达到数十个百分点。
# 使用这些标签训练的模型会看到类别比例恒定，但目标的经济含义却在不断变化。

# %% [markdown]
# <a id="triple-barrier-labels"></a>
#
# ## 三重障碍标签
#
# 三重障碍法是一种路径依赖标签方法，用于描述更真实的交易结果：
# - **上界**：触及止盈，标签为 +1
# - **下界**：触及止损，标签为 -1
# - **时间障碍**：止盈和止损均未触及，按最终收益分配标签
#
# 该方法出自 De Prado 的 *Advances in Financial Machine Learning*。
#
# **障碍与什么价格比较。** `triple_barrier_labels` 接受 `high_col`、`low_col` 和 `open_col`，并与 `price_col` 一同使用。提供这些字段时，它会检测价格
# 是否触及 K 线范围，并在开盘价处处理跳空穿越。像这里这样省略它们、只为清楚展示机制时，K 线就简化为收盘价：只有收盘价越过障碍时才算
# 触及，成交价记为障碍价格，而不是越过障碍的收盘价。这两种简化都会使标签结果更有利，下文将量化其影响。

# %%
# 固定百分比障碍：止盈 2%，止损 1%
config = LabelingConfig.triple_barrier(
    upper_barrier=0.02,  # 2% 止盈
    lower_barrier=0.01,  # 1% 止损
    max_holding_period=20,  # 最长持有 20 天
    side=1,  # 仅限多头头寸
)

labels_tb = triple_barrier_labels(
    spy,
    config=config,
    price_col="close",
    timestamp_col="timestamp",
    calculate_uniqueness=True,  # 计算样本权重
)

print("Triple-Barrier Labels (Fixed %):")
print("Label Distribution:")
display(labels_tb.group_by("label").len().sort("label"))

print("Barrier Hit Distribution:")
display(labels_tb.group_by("barrier_hit").len().sort("barrier_hit"))

# %% [markdown]
# <a id="triple-barrier-path-visualization"></a>
#
# ### 三重障碍路径可视化
#
# 下方每幅图都表示一笔交易。深蓝线段是持仓窗口，铜色叉号表示标签判定时所在的 K 线及其成交价格，灰色虚线表示 20 日窗口剩余部分——画出它是
# 为了让读者看到标签刻意忽略了哪些信息。最值得查看的是触及下界的例子：标签记录了 1% 的亏损，但这条路径随后又下跌了 28%。这正是止损的
# 意义，也说明若把标签当成市场走势的描述，而不是交易结果的描述，会带来怎样的风险。

# %%
# 查找各类障碍触发示例
tb_with_price = labels_tb.join(
    spy.select(["timestamp", "close"]), on="timestamp", how="left"
).with_row_index("row_idx")


def plot_triple_barrier_example(
    df: pl.DataFrame, entry_idx: int, config: LabelingConfig, title: str
) -> go.Figure:
    """绘制一笔三重障碍交易示例，并叠加障碍位和退出点。"""
    # 获取入场点
    entry_row = df.row(entry_idx, named=True)
    entry_price = entry_row["close"]
    entry_time = entry_row["timestamp"]
    exit_bars = entry_row["label_bars"]

    # 计算障碍水平
    upper_level = entry_price * (1 + config.upper_barrier)
    lower_level = entry_price * (1 - config.lower_barrier)

    # 获取前瞻价格路径
    forward_rows = df.filter(pl.col("timestamp") >= entry_time).head(config.max_holding_period + 1)
    times = forward_rows["timestamp"].to_list()
    prices = forward_rows["close"].to_numpy()

    fig = go.Figure()

    # 退出后的 K 线不属于该笔交易；只作为背景绘制，而非价格路径的一部分。
    if exit_bars is not None and exit_bars < len(times) - 1:
        fig.add_trace(
            go.Scatter(
                x=times[int(exit_bars) :],
                y=prices[int(exit_bars) :],
                mode="lines",
                name="After exit",
                line=dict(color=COLORS["neutral"], width=1, dash="dot"),
                opacity=0.5,
            )
        )
    held = int(exit_bars) + 1 if exit_bars is not None else len(times)

    # 持仓期间的价格路径
    fig.add_trace(
        go.Scatter(
            x=times[:held],
            y=prices[:held],
            mode="lines+markers",
            name="Price (position open)",
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=4),
        )
    )

    # 退出点
    if exit_bars is not None and int(exit_bars) < len(times):
        fig.add_trace(
            go.Scatter(
                x=[times[int(exit_bars)]],
                y=[entry_row["label_price"]],
                mode="markers",
                name="Exit (booked)",
                marker=dict(color=COLORS["copper"], size=12, symbol="x"),
            )
        )

    # 入场点
    fig.add_trace(
        go.Scatter(
            x=[entry_time],
            y=[entry_price],
            mode="markers",
            name="Entry",
            marker=dict(color=COLORS["amber"], size=12, symbol="star"),
        )
    )

    # 上界水平线：标签放在左侧，避免与时间障碍文字重叠
    fig.add_hline(
        y=upper_level,
        line_dash="dash",
        line_color=COLORS["positive"],
        annotation_text=f"TP: {upper_level:.2f} (+{config.upper_barrier:.1%})",
        annotation_position="top left",
    )

    # 下界水平线
    fig.add_hline(
        y=lower_level,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text=f"SL: {lower_level:.2f} (-{config.lower_barrier:.1%})",
        annotation_position="bottom left",
    )

    # 时间障碍：期限末端的垂直线
    # 注意：使用 add_shape 而不是带 annotation 的 add_vline，以规避 Plotly 日期时间问题
    time_barrier = forward_rows["timestamp"].to_list()[-1] if len(forward_rows) > 0 else entry_time
    fig.add_shape(
        type="line",
        x0=time_barrier,
        x1=time_barrier,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color=COLORS["neutral"], dash="dot"),
    )
    fig.add_annotation(
        x=time_barrier,
        y=1,
        yref="paper",
        text="Time Barrier",
        showarrow=False,
        yshift=10,
    )

    fig.update_layout(
        height=350,
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        showlegend=True,
    )
    return fig


# 查找各类障碍的示例
if "barrier_hit" in labels_tb.columns:
    # 获取不同障碍触发类型的索引
    examples = []

    for barrier_type in ["upper", "lower", "time"]:
        matches = tb_with_price.filter(
            (pl.col("barrier_hit") == barrier_type) & (pl.col("close").is_not_null())
        )
        if len(matches) > 10:
            # 从数据集的中部选择示例
            idx = len(matches) // 2
            row_idx = matches["row_idx"][idx]
            examples.append((barrier_type, row_idx))

    alts = {
        "upper": (
            "One SPY trade entered at the close of 27 April 2020 near 264, with a dashed "
            "green take-profit line at 269.15 and a dashed red stop line at 261.23. The "
            "navy price line rises across two bars to the take-profit, where a copper cross "
            "marks the booked exit at 269.15. The remaining eighteen bars of the holding "
            "window are drawn as a faint dotted grey line that falls below the stop level "
            "in early May, recovers, and ends near 275 - none of it part of the trade, "
            "though a position still open would have been stopped out on the way."
        ),
        "lower": (
            "One SPY trade entered at the close of 25 February 2020 near 286, with a dashed "
            "green take-profit line at 291.44 and a dashed red stop line at 282.86. The navy "
            "price line falls across two bars through the stop, where a copper cross marks "
            "the booked exit at the barrier price. The rest of the holding window is a faint "
            "dotted grey line collapsing to about 205 by late March, a twenty-eight percent "
            "decline that the label does not see because the position closed on the second bar."
        ),
        "time": (
            "One SPY trade entered at the close of 1 June 2017 near 211, with a dashed green "
            "take-profit line at 215.25 well above the path and a dashed red stop line at "
            "208.92 well below it. The navy price line wanders between 210 and 213.2 for the "
            "whole twenty-bar window without touching either barrier, and a copper cross "
            "marks the exit at the final bar, where the vertical dotted time barrier sits. "
            "The closest approach is to the stop, roughly a point away near the end."
        ),
    }

# 绘制示例
    for barrier_type, idx in examples[:3]:  # 最多显示 3 个示例
        if idx < len(tb_with_price):
            fig = plot_triple_barrier_example(
                tb_with_price,
                idx,
                config,
                f"SPY triple-barrier trade closed by the {barrier_type} barrier",
            )
            show_plotly_with_alt(fig, alt=alts[barrier_type])

# %% [markdown]
# <a id="atr-based-barriers"></a>
#
# ### 基于 ATR 的障碍
#
# 经波动率调整的障碍可适应市场状态：
# - 低波动时缩窄障碍，以捕捉较小的价格变动；
# - 高波动时加宽障碍，以减少反复触发。

# %%
# 计算 ATR，并转换为相对于价格的百分比障碍
atr_period = 14
atr_tp_multiple = 1.0  # 1 倍 ATR 止盈
atr_sl_multiple = 0.5  # 0.5 倍 ATR 止损（非对称且更严格）

spy_atr = (
    spy.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1)).abs(),
            (pl.col("low") - pl.col("close").shift(1)).abs(),
        ).alias("true_range")
    )
    .with_columns(pl.col("true_range").rolling_mean(atr_period).alias("atr_dollar"))
    .with_columns(
        # 将障碍表示为入场价格的比例，使其与基于收益率的引擎一致
        (atr_tp_multiple * pl.col("atr_dollar") / pl.col("close")).alias("upper_barrier_pct"),
        (atr_sl_multiple * pl.col("atr_dollar") / pl.col("close")).alias("lower_barrier_pct"),
    )
    .drop_nulls()
)

# %%
# 调用 triple_barrier_labels，并为每条记录传入动态百分比障碍
atr_config = LabelingConfig.triple_barrier(
    upper_barrier="upper_barrier_pct",
    lower_barrier="lower_barrier_pct",
    max_holding_period=20,
    side=1,
)
labels_atr = triple_barrier_labels(
    spy_atr,
    config=atr_config,
    price_col="close",
    timestamp_col="timestamp",
)

print("ATR Triple-Barrier Labels:")
print(f"  ATR period: {atr_period}, TP: {atr_tp_multiple}x ATR, SL: {atr_sl_multiple}x ATR")
print("Label Distribution:")
display(labels_atr.group_by("label").len().sort("label"))

if "barrier_hit" in labels_atr.columns:
    print("Barrier Hit Distribution:")
    display(labels_atr.group_by("barrier_hit").len().sort("barrier_hit"))

print("ATR as % of Close:")
display(spy_atr["upper_barrier_pct"].describe())

# %% [markdown]
# <a id="sample-weights-from-uniqueness"></a>
#
# ### 基于唯一性的样本权重
#
# 标签重叠会产生机械依赖，使并发度高的时期主导训练损失。按样本唯一性加权可防止这些时期压制模型。De Prado 提出的**基于唯一性的样本权重**，
# 会给重叠较少、唯一性较高的样本更大权重。

# %%
if "sample_weight" in labels_tb.columns:
    print("Sample Weight Statistics:")
    display(labels_tb["sample_weight"].describe())

    fig = px.histogram(
        labels_tb.filter(pl.col("sample_weight").is_not_null()).to_pandas(),
        x="sample_weight",
        nbins=50,
        title="Uniqueness-based sample weights, SPY triple-barrier labels",
    )
    fig.update_layout(height=350, xaxis_title="Sample weight", yaxis_title="Count")
    show_plotly_with_alt(
        fig,
        alt=(
            "A right-skewed histogram of uniqueness-based sample weights for the SPY "
            "triple-barrier labels. The weights are normalised to average one. The bulk "
            "sits between zero and one and a half with a mode near 0.4, and a long thin "
            "tail runs out past four. A minority of near-isolated labels therefore carry "
            "several times the weight of a label drawn from a crowded stretch."
        ),
    )

# %% [markdown]
# <a id="rich-triple-barrier-output"></a>
#
# ### 丰富的三重障碍输出
#
# 与简单的前瞻收益标签不同，三重障碍法的输出包含**完整交易结果**。
# 这些信息是 MFE/MAE 分析（NB04）和持仓规模确定（第 20 章）的基础。

# %%
# 展示 triple_barrier_labels 的全部输出字段
output_cols = [
    c for c in labels_tb.columns if c.startswith("label") or c in ("barrier_hit", "sample_weight")
]
print("Triple-Barrier Output Columns:")
for col in output_cols:
    dtype = labels_tb[col].dtype
    print(f"  {col:<20} {str(dtype):<12} - {labels_tb[col].drop_nulls().head(1).to_list()}")

# %%
# 汇总表：按障碍类型统计平均收益率和持有期限中位数
barrier_summary = (
    labels_tb.filter(pl.col("barrier_hit").is_not_null())
    .group_by("barrier_hit")
    .agg(
        count=pl.len(),
        mean_return=pl.col("label_return").mean(),
        median_bars=pl.col("label_bars").median(),
    )
    .sort("barrier_hit")
)
print("Trade Outcomes by Barrier Type:")
display(barrier_summary)

# %%
fig = px.histogram(
    labels_tb.filter(pl.col("label_return").is_not_null()).to_pandas(),
    x="label_return",
    color="barrier_hit",
    nbins=50,
    barmode="overlay",
    opacity=0.7,
    title="Booked label return by barrier type, SPY",
)
fig.update_layout(height=350, xaxis_title="Booked label return", yaxis_title="Count")
show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the booked label return for every SPY triple-barrier trade, "
        "coloured by which barrier closed it. Almost all the mass is two narrow spikes: "
        "about 1,250 lower-barrier trades at exactly minus one percent and about 1,100 "
        "upper-barrier trades at exactly plus two percent. Between them the axis is empty "
        "apart from a sliver of roughly 160 time-barrier trades scattered near plus one "
        "percent. Nothing lies beyond either barrier."
    ),
)

# %% [markdown]
# 两个尖峰恰好落在障碍价上，因为仅用收盘价判断时，成交价按障碍价记录，而不是越界收盘价。这是一项可量化的假设：下方单元会比较每笔交易的
# 记录成交价与实际触发它的收盘价。

# %% tags=["results"]
_triggered = (
    labels_tb.filter(pl.col("barrier_hit").is_in(["upper", "lower"]))
    .join(
        spy.select(pl.col("timestamp").alias("label_time"), pl.col("close").alias("exit_close")),
        on="label_time",
        how="left",
    )
    .with_columns(realized=(pl.col("exit_close") / pl.col("close") - 1))
)
print("Booked at the barrier vs realized at the close that crossed it:")
for hit in ("upper", "lower"):
    part = _triggered.filter(pl.col("barrier_hit") == hit)
    print(
        f"  {hit:<6} n={len(part):>5}  booked {part['label_return'].mean():+.4f}"
        f"   realized {part['realized'].mean():+.4f}"
        f"   gap {(part['realized'] - part['label_return']).mean():+.4f}"
    )
print(
    f"  all barrier exits: booked {_triggered['label_return'].mean():+.4f}"
    f"   realized {_triggered['realized'].mean():+.4f}"
)

# %% [markdown]
# 两侧的差异方向都相反，而且下界一侧的差异比上界更大。上界退出时，触发它的收盘价已经高于止盈价，却按止盈价成交，因此标签少记了一部分
# 收益；下界退出时，触发它的收盘价已远低于止损价，却按止损价成交，因此标签少记了一部分亏损。对所有障碍退出取平均后，标签记录的结果比按
# 实际收盘价成交更好；这种偏差是不对称的，不会相互抵消。
#
# 应将其解读为：在固定退出集合下，对比障碍价与触发收盘价的记账结果，仅此而已。这**不是** OHLC 检测价值的测量：提供 `high_col`、`low_col` 和
# `open_col` 会改变哪根 K 线触发退出以及触及哪个障碍，而不只是改变退出成交价；即使盘中触及但未跳空，成交价仍是障碍价。要评估这一设置，
# 需要再运行一遍标签生成并与当前结果比较，而不是对本次结果重新定价。

# %% [markdown]
# <a id="sequential-bootstrap"></a>
#
# ### 序贯自助法
#
# 标签重叠会导致样本依赖。**序贯自助法**（De Prado，《AFML》第 4 章）会生成尊重标签唯一性的自助抽样索引，偏向并发重叠较少的样本。

# %%
# 将标签存续期提取为索引区间，用于计算唯一性
tb_valid = labels_tb.filter(pl.col("label_bars").is_not_null()).with_row_index("idx")

starts = tb_valid["idx"].to_numpy().astype(np.int64)
ends = (starts + tb_valid["label_bars"].to_numpy().astype(np.int64)).clip(max=len(tb_valid) - 1)

# 根据索引计算唯一性
uniqueness = calculate_label_uniqueness(starts, ends, n_bars=len(tb_valid))

print(f"Label Uniqueness: mean={uniqueness.mean():.3f}, std={uniqueness.std():.3f}")
print(f"  Range: [{uniqueness.min():.3f}, {uniqueness.max():.3f}]")

# %%
# 比较序贯自助法与朴素随机抽样
n_draws = min(len(starts), 500)
seq_indices = sequential_bootstrap(starts, ends, n_draws=n_draws, random_state=SEED)
naive_indices = np.random.default_rng(SEED).choice(len(starts), size=n_draws, replace=True)

# 比较所选样本的唯一性
seq_uniqueness = uniqueness[seq_indices]
naive_uniqueness = uniqueness[naive_indices]

print("Bootstrap Comparison:")
print(f"  Sequential mean uniqueness: {seq_uniqueness.mean():.3f}")
print(f"  Naive mean uniqueness:      {naive_uniqueness.mean():.3f}")
print(f"  Improvement:                {(seq_uniqueness.mean() / naive_uniqueness.mean() - 1):.1%}")

# %% [markdown]
# 将两种分布叠加在同一坐标轴和分箱上。并排面板会独立缩放，可能让两种几乎相同的分布看起来像是存在差异。

# %%
bins = dict(start=0.0, end=float(uniqueness.max()), size=float(uniqueness.max()) / 30)
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=naive_uniqueness,
        xbins=bins,
        name="Naive",
        marker_color=COLORS["neutral"],
        opacity=0.6,
    )
)
fig.add_trace(
    go.Histogram(
        x=seq_uniqueness,
        xbins=bins,
        name="Sequential",
        marker_color=COLORS["amber"],
        opacity=0.6,
    )
)
for values, color in ((naive_uniqueness, COLORS["neutral"]), (seq_uniqueness, COLORS["amber"])):
    fig.add_vline(x=float(values.mean()), line_dash="dash", line_color=color, line_width=1.5)
fig.update_layout(
    height=320,
    barmode="overlay",
    title=f"Uniqueness of {n_draws} draws, naive vs sequential bootstrap",
    xaxis_title="Average uniqueness of the drawn label",
    yaxis_title="Count",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two overlaid histograms on one axis of the average uniqueness of the labels "
        "drawn by naive random sampling in slate and by sequential bootstrap in amber, "
        "with a dashed vertical line at each mean. Both are right-skewed over the same "
        "range from about 0.04 to 0.52 with a mode near 0.09, and they overlap almost "
        "everywhere. The naive histogram stands above the sequential one through the "
        "crowded low end below 0.15, and the sequential one is the taller of the two from "
        "about 0.25 outward. The two mean lines sit close together between 0.15 and 0.20, "
        "a separation far smaller than the spread of either distribution."
    ),
)

# %% [markdown]
# 两个直方图的形状几乎相同，上方打印的比较结果则显示它们的均值相差多少。这个偏移确实存在，但幅度很小：序贯抽样只是偏向重叠较少的标签，
# 并不会只选择这些标签。它无法凭空生成原抽样方案中不存在的独立观测——对跨度较长的每根 K 线都生成标签，本身就会产生重叠；下一节将衡量
# 重叠带来的影响。

# %% [markdown]
# <a id="effective-sample-size"></a>
#
# ### 有效样本量
#
# 本节定义 $N_{\text{eff}} = \sum_{t,a} w_{t,a}$，并指出对每根 K 线都采样的固定期限标签，$N_{\text{eff}} \approx N / H$。
#
# 这只是近似值。下方会直接*测量* $N_{\text{eff}}$：计算每个标签的平均唯一性 $w_{t,a}$。由于并发性沿时间轴累积，而非横截面累积，因此按标的
# 分别计算，并与 $N/H$ 近似值比较。这里同时报告单资产（SPY）和完整面板的结果，因为它们回答的是不同问题：*单条*序列包含多少独立观测，整个
# *面板*又包含多少独立观测。

# %% [markdown]
# 唯一性只取决于标签索引的几何关系，与价格无关：标签 $i$ 在 K 线区间 $[i, i+H]$ 内有效，$w_i$ 是该区间内 $1/c(u)$ 的平均值。并发度按标的计算，
# 因为不同 ETF 的标签不会按该权重定义的方式相互重叠；因此，面板结果是各标的结果之和，而不是在堆叠后的数据框上一次性计算。

# %%
N_nominal = len(etf_with_fwd)
n_symbols = etf_with_fwd["symbol"].n_unique()

# 对每根 K 线都采样的固定期限标签，唯一性约为 1/H，因此 N_eff 约为 N/H。
# 本节正文引用的就是这个近似值；保留它是为了与实测结果比较。
N_eff_approx = N_nominal / HORIZON


def measure_n_eff(n_labels: int, h: int) -> tuple[float, float]:
    """返回 (平均标签唯一性, N_eff)，对应 n_labels 个连续且期限为 H 根 K 线的标签。"""
    starts = np.arange(n_labels)
    w = calculate_label_uniqueness(starts, starts + h, n_bars=n_labels + h)
    return float(w.mean()), float(w.sum())


# 单资产：SPY。这是单序列研究中引用的数值。
spy_labels = etf_with_fwd.filter(pl.col("symbol") == "SPY").height
spy_mean_u, spy_n_eff = measure_n_eff(spy_labels, HORIZON)

# 完整面板：将各标的的 N_eff 相加（每个标的的序列长度不同）。
panel_n_eff = 0.0
for (_sym,), grp in etf_with_fwd.group_by("symbol"):
    if grp.height > HORIZON:
        panel_n_eff += measure_n_eff(grp.height, HORIZON)[1]

panel_mean_u = panel_n_eff / N_nominal
se_inflation = np.sqrt(N_nominal / panel_n_eff)

print(f"Fixed-horizon ETF labels (H={HORIZON}):")
print(f"  Symbols:              {n_symbols}")
print(f"  Nominal N (panel):    {N_nominal:,}")
print()
print(f"  SPY: labels           {spy_labels:,}")
print(f"       avg uniqueness   {spy_mean_u:.4f}   (≈ 1/(H+1) = {1 / (HORIZON + 1):.4f})")
print(f"       N_eff (measured) {spy_n_eff:,.0f}")
print()
print(f"  Panel: avg uniqueness {panel_mean_u:.4f}")
print(f"         N_eff measured {panel_n_eff:,.0f}")
print(
    f"         N_eff ≈ N/H    {N_eff_approx:,.0f}   (the shortcut, off by "
    f"{100 * (N_eff_approx / panel_n_eff - 1):.1f}%)"
)
print(
    f"  SE inflation:         √(N/N_eff) = {se_inflation:.2f}× "
    f"(confidence intervals based on N are this much too narrow)"
)
print()
print("  Note: a label spans H+1 bars inclusive of both endpoints, so maximal")
print(f"  overlap gives w = 1/(H+1) = {1 / (HORIZON + 1):.4f}, not 1/H = {1 / HORIZON:.4f}.")
print("  That is why the measured N_eff sits slightly below the N/H shortcut.")

# %% [markdown]
# <a id="trend-scanning-labels"></a>
#
# ## 趋势扫描标签
#
# 这是 De Prado 提出的自适应趋势识别方法，使用 t 统计量衡量趋势。
# 方法向前扫描多个不同长度的窗口，并选择统计显著性最高的窗口。

# %%
labels_trend = trend_scanning_labels(
    spy,
    min_window=5,  # 最少 5 天
    max_window=20,  # 最多 20 天
    step=1,  # 检查每个窗口长度
    price_col="close",
)

print("Trend Scanning Labels:")
print("Label Distribution:")
display(labels_trend.group_by("label").len().sort("label"))

if "t_value" in labels_trend.columns:
    print("T-Value Statistics:")
    display(labels_trend["t_value"].describe())

# %% [markdown]
# <a id="what-the-trend-scanning-t-statistic-measures"></a>
#
# ### 趋势扫描 t 统计量的含义
#
# 对每根 K 线，方法会在 5 到 20 根 K 线构成的每个窗口内，将**价格水平**对时间索引回归，并保留绝对 t 统计量最大的窗口。该统计量会被两种
# 因素抬高，其中只有一种属于多重比较问题：
#
# 1. **选择偏差**：报告的 t 统计量是 16 个候选值中的最大值，而不是一次独立抽取的结果。
# 2. **依赖性**：价格接近随机游走，因此对价格水平回归后的残差具有很强的自相关。普通最小二乘法的标准误假设残差不相关，因而远远偏小。
#
# 常见的修正针对第一种问题：将临界值提高到 $\alpha/k$。下方单元会应用这一修正，然后在完全不含趋势结构的价格路径上执行同样的扫描，以检验
# 多重比较是否是限制因素。

# %%
if "optimal_window" in labels_trend.columns:
    horizon_col = "optimal_window"
elif "best_window" in labels_trend.columns:
    horizon_col = "best_window"
else:
    horizon_col = None

N_CANDIDATES = 20 - 5 + 1  # max_window - min_window + 1
ALPHA = 0.05
bonferroni_crit = sp_stats.norm.ppf(1 - ALPHA / (2 * N_CANDIDATES))

# %% [markdown]
# t 统计量所比较的原假设是“不存在趋势”。与其假定原假设分布的形状，不如直接构造它：从 SPY 日对数收益率中减去样本均值，再打乱剩余值。结果
# 保留 SPY 自身收益率的离散程度和分布形状，但没有漂移，也没有时间顺序，因此任一窗口都不包含可供检测的趋势。去均值很重要——如果只打乱数据，
# 十年累计涨幅仍会保留，每个窗口中都会出现真实斜率。该路径上的扫描结果，就是方法在实际不存在趋势时会报告的结果。

# %%
_log_returns = np.diff(np.log(spy["close"].to_numpy()))
_driftless = np.random.default_rng(SEED).permutation(_log_returns - _log_returns.mean())
_shuffled = np.log(spy["close"][0]) + np.concatenate([[0.0], np.cumsum(_driftless)])
spy_permuted = spy.with_columns(pl.Series("close", np.exp(_shuffled)))

labels_permuted = trend_scanning_labels(
    spy_permuted,
    min_window=5,
    max_window=20,
    step=1,
    price_col="close",
)

raw_t = labels_trend["t_value"].drop_nulls()
null_t = labels_permuted["t_value"].drop_nulls()

# %%
if horizon_col is not None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Selected window", "|t|: SPY vs driftless"],
    )

    selected_horizons = labels_trend[horizon_col].drop_nulls().cast(pl.Int32, strict=False)
    fig.add_trace(
        go.Histogram(
            x=selected_horizons.to_numpy(),
            xbins=dict(start=4.5, end=20.5, size=1),
            name="Selected window",
            marker_color=COLORS["blue"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    T_AXIS_MAX = 45  # 少数近乎完美的拟合值会远超此上限，并在坐标轴上单独说明
    t_bins = dict(start=0, end=T_AXIS_MAX, size=1)
    n_clipped = int((raw_t.abs() > T_AXIS_MAX).sum() + (null_t.abs() > T_AXIS_MAX).sum())
    fig.add_trace(
        go.Histogram(
            x=raw_t.abs().to_numpy(),
            xbins=t_bins,
            name="SPY",
            marker_color=COLORS["blue"],
            opacity=0.6,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=null_t.abs().to_numpy(),
            xbins=t_bins,
            name="Driftless path",
            marker_color=COLORS["amber"],
            opacity=0.6,
        ),
        row=1,
        col=2,
    )
    fig.add_vline(
        x=1.96,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text="t=1.96",
        annotation_position="bottom right",
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Window (bars)", row=1, col=1)
    fig.update_xaxes(
        title_text=f"|t| of the selected window ({n_clipped} beyond {T_AXIS_MAX} not shown)",
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    fig.update_layout(
        height=360,
        barmode="overlay",
        font=dict(size=12),
        title_text="Trend scanning: selected window, and |t| against a driftless path",
    )
    show_plotly_with_alt(
        fig,
        alt=(
            "Two panels. The left panel is a histogram of the window length the scan "
            "selects for each SPY bar, from five to twenty. The bars are near-level across "
            "the windows from six to nineteen, a little taller at five, and dwarfed by a "
            "single dominant spike at twenty, the longest window offered. "
            "The right panel overlays the absolute t-statistic of the selected window for "
            "SPY in navy and for a driftless random walk built from SPY's own demeaned "
            "returns in amber. The two distributions sit almost on top of each other: both "
            "climb steeply from the left edge of the axis, peak between five and seven, "
            "and trail off past twenty. The dashed red critical-value line stands at that "
            "left edge with almost no mass to its left. A single observation from the "
            "driftless path falls beyond the plotted range and is noted on the axis."
        ),
    )

# %% tags=["results"]
raw_significant = int((raw_t.abs() > 1.96).sum())
corrected_significant = int((raw_t.abs() > bonferroni_crit).sum())
null_significant = int((null_t.abs() > 1.96).sum())
at_max_window = int((selected_horizons == 20).sum())

print(f"Candidate windows scanned per bar:   {N_CANDIDATES}")
print(f"Bonferroni critical value:           {bonferroni_crit:.2f} (vs 1.96 uncorrected)")
print(
    f"  longest window selected:           {at_max_window:,} / {len(selected_horizons):,}"
    f" ({at_max_window / len(selected_horizons):.1%})"
)
print()
print(
    f"SPY, significant at 5% raw:          {raw_significant:,} / {len(raw_t):,}"
    f" ({raw_significant / len(raw_t):.1%})"
)
print(
    f"SPY, significant after Bonferroni:   {corrected_significant:,} / {len(raw_t):,}"
    f" ({corrected_significant / len(raw_t):.1%})"
)
print(
    f"Driftless path, significant at 5%:   {null_significant:,} / {len(null_t):,}"
    f" ({null_significant / len(null_t):.1%})   <- a 5% test should reject 5% here"
)
print()
print(f"Median |t|, SPY:                     {float(raw_t.abs().median()):.2f}")
print(f"Median |t|, driftless path:          {float(null_t.abs().median()):.2f}")

# %% [markdown]
# 按构造，这条无漂移路径完全没有趋势，但扫描仍将几乎每根 K 线判为显著：拒绝率与 SPY 无法区分，绝对 t 统计量的中位数大小相近，尾部分布也
# 一致。若一个检验在它本应接受的原假设下仍频繁拒绝，它衡量的就不是趋势是否存在，而是价格水平回归残差存在自相关；无论价格如何变化，这种自相关
# 都会出现。
#
# 与此相对，Bonferroni 修正只让拒绝率变动了几个百分点。修正本身按预期工作——报告的 t 确实是 16 个候选值中的最大值——因此问题不在这里。
# 选中窗口的面板从另一侧展示了同一现象：扫描落在最长窗口的频率远高于其他窗口，因为窗口越长，观测值越多，在任意方向的漂移下 t 值也会越大；
# 因此这 16 个候选值既不独立，也不可交换。
#
# 趋势扫描仍能生成有用标签：拟合斜率的**符号**描述价格路径，`label` 记录的就是这一点。但无论修正前后，都不应把伴随的 t 统计量解读为显著性。
# 若要使用该统计量，应像上方那样通过置换原假设进行校准，而不是查 Student-t 表。

# %% [markdown]
# <a id="meta-labeling"></a>
#
# ## 元标签法
#
# **Meta-labeling** 将方向信号与仓位规模决策分开：
#
# 1. 主模型生成方向信号，+1 表示做多，-1 表示做空
# 2. 三重障碍标签判断每个信号是否盈利
# 3. 次级（meta）模型学习*何时交易*以及*配置多大仓位*
#
# 这样可把问题拆为两部分：主模型负责*方向*，次级模型负责*置信度*。
# 下文用 SPY 演示具体构造。全书案例并未采用 Meta-labeling，
# 而是在单一标签期限上训练一个模型，再通过仓位分配器确定仓位；
# 但该方法可直接应用于已有的任意方向模型。

# %%
# 简单主信号：20 日动量为正时买入
spy_meta = spy.with_columns(
    signal=pl.when(pl.col("close") > pl.col("close").shift(20)).then(1).otherwise(-1),
    fwd_return=(pl.col("close").shift(-HORIZON) / pl.col("close") - 1),
).drop_nulls()

# 创建 meta-label：该信号是否盈利？
spy_meta = meta_labels(spy_meta, signal_col="signal", return_col="fwd_return")

print("Meta-Label Distribution:")
display(spy_meta.group_by("meta_label").len().sort("meta_label"))

# %% [markdown]
# Meta-labeling 的后半部分是将次级模型给出的概率转换为仓位规模。`compute_bet_size` 提供三种映射方式；下图展示整个概率区间上的映射曲线，
# 这一部分可迁移到任何模型。

# %%
BET_SCALE = 5.0
prob_grid = pl.DataFrame({"p": np.linspace(0.0, 1.0, 201)})
curves = prob_grid.with_columns(
    linear=compute_bet_size("p", method="linear"),
    sigmoid=compute_bet_size("p", method="sigmoid", scale=BET_SCALE),
    discrete=compute_bet_size("p", method="discrete", threshold=0.5),
)

fig = go.Figure()
for name, color, dash in (
    ("linear", COLORS["neutral"], "dot"),
    ("sigmoid", COLORS["blue"], "solid"),
    ("discrete", COLORS["amber"], "solid"),
):
    fig.add_trace(
        go.Scatter(
            x=curves["p"].to_numpy(),
            y=curves[name].to_numpy(),
            mode="lines",
            name=name,
            line=dict(color=color, width=2, dash=dash),
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=0.8)
fig.update_layout(
    height=360,
    title=f"Bet size against meta-model probability (sigmoid scale {BET_SCALE:g})",
    xaxis_title="Meta-model probability of success",
    yaxis_title="Bet size",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Three curves mapping a meta-model probability on the horizontal axis, from zero "
        "to one, to a bet size on the vertical axis. The dotted slate linear mapping is a "
        "straight line from minus one to plus one crossing zero at a probability of 0.5. "
        "The navy sigmoid at scale five is an S through the same crossing point: steeper "
        "than the straight line through the middle and flatter at the ends, where it stops "
        "short of the full range the linear mapping reaches. The amber discrete mapping is "
        "a step that "
        "sits at zero below 0.5 and jumps to one above it."
    ),
)

# %%
spy_meta = spy_meta.with_columns(
    # 用两个置信度水平模拟训练好的次级模型；这些数值不是校准后的得分。
    pseudo_prob=pl.col("meta_label").cast(pl.Float64) * 0.3 + 0.5,
).with_columns(
    bet_size=compute_bet_size("pseudo_prob", method="sigmoid", scale=BET_SCALE),
)

print("Bet Size Statistics (sigmoid method):")
display(spy_meta["bet_size"].describe())

# %% [markdown]
# 上方统计量只有最小值和最大值，没有明显的中间分布，因为占位概率只有两个取值，因此只会落在曲线的两个位置。这是占位值造成的，并非
# Meta-labeling 本身的性质：训练好的分类器会输出连续得分，曲线上的所有位置都会发挥作用。
#
# 这也是 Meta-labeling 发挥作用、同时可能误导人的地方。按概率配置仓位的效果取决于概率是否经过校准；默认情况下，以准确率或 AUC 为目标优化的
# 分类器并未校准。排序能力强与概率频率预测准确是不同性质，而只有后者适合用于确定仓位。

# %% [markdown]
# <a id="label-diagnostics"></a>
#
# ## 标签诊断
#
# 下方函数提供可复用的诊断模板。对任意标签列运行它，都可检查分布稳定性和类别均衡情况；这两项性质决定标签是否可学习。


# %%
def label_diagnostics(
    df: pl.DataFrame,
    label_col: str,
    timestamp_col: str = "timestamp",
    title_prefix: str = "",
) -> None:
    """
    为任意标签字段生成诊断图。

    同时支持连续收益率标签和离散分类标签。
    """
    labels = df[label_col].drop_nulls()
    n_unique = labels.n_unique()
    is_discrete = n_unique <= 10  # 启发式规则：唯一值较少时视为离散标签

    if is_discrete:
        # 离散标签诊断
        print(f"\n{'=' * 60}")
        print(f"{title_prefix} Discrete Label Diagnostics")
        print(f"{'=' * 60}")
        print(f"Unique values: {labels.unique().sort().to_list()}")

        # 统计取值数量时排除空值
        df_non_null = df.drop_nulls(subset=[label_col])
        print("Value Counts:")
        display(df_non_null.group_by(label_col).len().sort(label_col))

        counts = df_non_null.group_by(label_col).len().sort(label_col)
        fig = px.bar(
            counts.to_pandas(),
            x=label_col,
            y="len",
            title=f"{title_prefix} label counts by class",
        )
        fig.update_layout(
            height=300,
            xaxis_title=f"{label_col} value",
            yaxis_title="Count",
            xaxis=dict(type="category"),
        )
        show_plotly_with_alt(
            fig,
            alt=(
                f"A bar chart of how many observations carry each value of {label_col}. "
                f"The classes and their counts are "
                + ", ".join(
                    f"{v}: {n:,}"
                    for v, n in zip(
                        counts[label_col].to_list(), counts["len"].to_list(), strict=True
                    )
                )
                + "."
            ),
        )

        # 类别平衡随时间的变化
        if timestamp_col in df.columns:
            by_date = (
                df.group_by([timestamp_col, label_col])
                .len()
                .pivot(on=label_col, index=timestamp_col, values="len")
                .sort(timestamp_col)
            )
            # 计算类别占比，并处理某日期缺少特定类别的情况
            count_cols = [c for c in by_date.columns if c != timestamp_col]
            if count_cols:
                by_date = by_date.with_columns([pl.col(c).fill_null(0) for c in count_cols])
                by_date = by_date.with_columns(
                    pl.sum_horizontal([pl.col(c) for c in count_cols]).alias("_total")
                )
                by_date = by_date.with_columns(
                    [
                        pl.when(pl.col("_total") > 0)
                        .then(pl.col(c) / pl.col("_total"))
                        .otherwise(None)
                        .alias(f"{c}_pct")
                        for c in count_cols
                    ]
                )

            # 绘制类别占比
            fig = go.Figure()
            for col in by_date.columns:
                if col.endswith("_pct"):
                    fig.add_trace(
                        go.Scatter(
                            x=by_date[timestamp_col].to_list(),
                            y=by_date[col].to_numpy(),
                            mode="lines",
                            name=col.replace("_pct", ""),
                        )
                    )
            fig.update_layout(
                height=300,
                title=f"{title_prefix} class proportions by date",
                xaxis_title="Date",
                yaxis_title="Proportion",
            )
            show_plotly_with_alt(
                fig,
                alt=(
                    f"One line per class showing the share of observations carrying each "
                    f"value of {label_col} on each date, over "
                    f"{by_date[timestamp_col].min()} to {by_date[timestamp_col].max()}. "
                    f"The classes plotted are "
                    + ", ".join(
                        str(c).replace("_pct", "")
                        for c in by_date.columns
                        if str(c).endswith("_pct")
                    )
                    + "."
                ),
            )
    else:
        # 连续标签诊断
        print(f"\n{'=' * 60}")
        print(f"{title_prefix} Continuous Label Diagnostics")
        print(f"{'=' * 60}")
        display(labels.describe())

        fig = px.histogram(
            x=labels.to_numpy(),
            nbins=50,
            title=f"{title_prefix} label distribution",
        )
        fig.update_layout(height=300, xaxis_title="Label value", yaxis_title="Count")
        show_plotly_with_alt(
            fig,
            alt=(
                f"A histogram of {len(labels):,} values of {label_col}. The distribution "
                f"runs from {labels.min():.3f} to {labels.max():.3f} with a median of "
                f"{labels.median():.3f} and a standard deviation of {labels.std():.3f}, "
                f"so the plotted range is roughly "
                f"{(labels.max() - labels.min()) / labels.std():.0f} standard deviations "
                f"wide and the mass is concentrated near the median."
            ),
        )

        # 如果存在时间字段，则绘制时间序列
        if timestamp_col in df.columns:
            fig = px.line(
                df.select([timestamp_col, label_col]).drop_nulls().to_pandas(),
                x=timestamp_col,
                y=label_col,
                title=f"{title_prefix} label value by date",
            )
            fig.update_layout(height=300, xaxis_title="Date", yaxis_title="Label value")
            show_plotly_with_alt(
                fig,
                alt=(
                    f"A single line of {label_col} plotted against {timestamp_col}, "
                    f"oscillating around a median of {labels.median():.3f} within a range "
                    f"of {labels.min():.3f} to {labels.max():.3f}. Because the label is a "
                    f"forward return, neighbouring points share most of their window and "
                    f"the line is far smoother than a series of independent draws."
                ),
            )


# 示例：对固定期限标签运行诊断
label_diagnostics(labels_returns, fh_label_col, title_prefix=f"Fixed Horizon ({HORIZON}d)")

# %% [markdown]
# <a id="label-method-comparison"></a>
#
# ## 标签方法比较
#
# 连续目标和离散目标使用不同坐标轴：二者是不同量纲，放在同一坐标轴上属于类别错误。每张图中的面板共用坐标轴，因此分布范围的差异来自标签
# 本身，而不是各面板分别选择坐标范围造成的假象。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[f"Fixed horizon, {HORIZON}-day", "Triple-barrier, booked return"],
    horizontal_spacing=0.1,
    shared_xaxes=True,
    shared_yaxes=True,
)

fh_values = labels_returns[fh_label_col].drop_nulls().to_numpy()
tb_values = labels_tb["label_return"].drop_nulls().to_numpy()
span = float(max(np.abs(fh_values).max(), np.abs(tb_values).max()))
ret_bins = dict(start=-span, end=span, size=2 * span / 60)

fig.add_trace(
    go.Histogram(
        x=fh_values,
        xbins=ret_bins,
        name="Fixed Horizon",
        marker_color=COLORS["blue"],
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=tb_values,
        xbins=ret_bins,
        name="TB Label Return",
        marker_color=COLORS["amber"],
        showlegend=False,
    ),
    row=1,
    col=2,
)

for col in (1, 2):
    fig.update_xaxes(title_text="Return", range=[-span, span], row=1, col=col)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_layout(height=360, title_text="Continuous targets on a shared return axis")
show_plotly_with_alt(
    fig,
    alt=(
        "Two histograms of SPY label values on the same return axis running from about "
        "minus 0.33 to plus 0.33. The left panel, fixed-horizon 21-day returns, is a broad "
        "bell centred slightly above zero with visible tails on both sides. The right "
        "panel, the booked triple-barrier return, is two thin spikes crowded together near "
        "the middle at minus one and plus two percent, with the small remainder of "
        "time-barrier exits spread too thinly between them to see at this scale. "
        "The barrier target occupies a small fraction of the range the fixed-horizon "
        "target spans."
    ),
)

# %% [markdown]
# 在同一坐标轴上，障碍标签不再像前瞻收益的变体，而显出其本来面目：大部分标签结果集中在两个相隔几个百分点的取值上，只有触及时间障碍的交易
# 保留了自身的最终收益。
# 固定期限标签所包含的变动幅度信息在此被舍弃，换来的是“哪个阈值先触发”的判断。如果策略确实会在这些阈值退出，这种取舍是合理的；若模型
# 的目标是预测变动幅度，这种做法就不合适。

# %%
discrete_sets = [
    ("Fixed horizon binary", labels_binary[binary_label_col], COLORS["blue"]),
    ("Triple barrier", labels_tb["label"], COLORS["amber"]),
    ("ATR barrier", labels_atr["label"], COLORS["copper"]),
]

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[name for name, _, _ in discrete_sets],
    horizontal_spacing=0.08,
    shared_yaxes=True,
)

for i, (name, series, color) in enumerate(discrete_sets, start=1):
    counts = series.drop_nulls().value_counts().sort(series.name).rename({series.name: "value"})
    fig.add_trace(
        go.Bar(
            x=[str(v) for v in counts["value"].to_list()],
            y=counts["count"].to_numpy(),
            name=name,
            marker_color=color,
            showlegend=False,
        ),
        row=1,
        col=i,
    )
    fig.update_xaxes(title_text="Class", type="category", row=1, col=i)

fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_layout(height=360, title_text="Discrete targets, shared count axis")
show_plotly_with_alt(
    fig,
    alt=(
        "Three bar charts of class counts on a shared vertical axis. Fixed-horizon binary "
        "labels are lopsided: about 780 bars at minus one against about 1,710 at plus one. "
        "The triple-barrier labels are close to balanced, roughly 1,250 at minus one and "
        "1,100 at plus one, with a short bar near 160 at zero for trades that reached the "
        "time barrier. The ATR-barrier labels are balanced in the same way, about 1,270 "
        "and 1,230, with the zero class almost invisible because volatility-scaled "
        "barriers are nearly always reached inside the holding window."
    ),
)

# %% [markdown]
# 三种标签对“正收益月份”的定义并不一致。固定期限二元标签继承了样本的漂移：在 SPY 大多上涨的十年里，“上涨”本就更常见，因此只预测多数类
# 的分类器也能在完全没有学习的情况下取得远高于 0.5 的得分。两种障碍标签则接近平衡，因为止损设得比止盈更近，因此更容易触发；这种平衡来自
# 障碍的几何结构，并不说明障碍标签包含更多信息。ATR 版本几乎不会触及时间障碍，因为按近期波动率缩放的障碍位于价格 20 个交易日内的活动范围内。

# %% [markdown]
# <a id="choosing-a-method"></a>
#
# ## 选择标签方法
#
# | 策略类型 | 推荐方法 | 理由 |
# |--------------|-------------------|-----------|
# | 因子择时（月度） | 固定期限 | 目标简单且平稳 |
# | 统计套利（日内） | 固定期限二元标签 | 速度至关重要 |
# | 横截面排序 | **横截面分位数** | 类别比例稳定 |
# | 主动交易 | 三重障碍（ATR） | 与交易机制相符 |
# | 趋势跟踪 | 趋势扫描，仅使用符号 | 期限自适应；忽略其 t 统计量 |
#
# **主要考虑因素**：
#
# 1. **锚点对齐**：标签计算时点应与执行时点一致。
# 2. **横截面与时间序列**：多数股票和 ETF 策略需要横截面标签。
# 3. **路径依赖**：策略包含止损时使用三重障碍法。
# 4. **K 线分辨率**：生产环境应向障碍引擎提供 `high_col`、`low_col` 和 `open_col`；仅用收盘价的测试会把每次退出都记在障碍价格上。
# 5. **波动率适应**：市场条件变化时采用基于 ATR 的障碍。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="key-takeaways"></a>
#
# ### 要点
#
# 1. **固定期限**适用于简单的回归和分类目标。
# 2. **滚动分位数**阈值会适应近期收益分布；该分布同时随历史窗口内的波动率和漂移变化。
# 3. **横截面分位数**通过构造固定类别比例，将变化集中到切分点上；因此切分点本身容易被忽略。
# 4. **三重障碍**描述交易而非市场。交易触及障碍后按障碍价格成交，因此大多数目标集中在两个取值上；只有少数触及时间障碍的交易保留最终收益，
#    其余路径都会被舍弃。
# 5. **趋势扫描**提供有用的自适应期限和方向符号。其 t 统计量来自对价格水平的回归，即使在自身原假设下也几乎会在任意阈值被判为显著。
# 6. **锚点对齐**的平均影响为零，却会改变每一个单独标签。
# 7. **标签重叠**会使有效样本量大约按标签期限缩减；样本权重和序贯自助法会降低重叠影响，但不会消除重叠。
#
# <a id="production-usage"></a>
#
# ### 生产环境用法
#
# 每个案例研究都在自己的 `02_labels` notebook 中计算标签，从该案例的 `config/setup.yaml` 读取期限和标签集合，而不是使用写在单元格中的常量。
# 读取期限的函数是 `utils.artifact_specs.resolve_label_horizon`。
#
# <a id="references"></a>
#
# ### 参考文献
#
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
#   - 第 3 章：标签方法（三重障碍、Meta-Labeling）
#   - 第 4 章：样本权重（唯一性）
# - 经验性障碍校准见 [`04_maximum_favorable_adverse_excursion`](04_maximum_favorable_adverse_excursion.ipynb)
