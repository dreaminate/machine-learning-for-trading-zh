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
# # 标签工程方法
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.2 节 - 标签工程
#
# ## 目的
#
# 本 notebook 使用真实 ETF 数据演示 ML 交易策略的**主要标签方法**，
# 并作为后续建模章节选择和配置标签的统一参考。
#
# ## 学习目标
#
# 1. 理解 fixed-horizon 标签与 path-dependent 标签的区别
# 2. 比较时间序列分位数方法与**横截面**分位数方法
# 3. 使用固定阈值和 ATR 阈值实现 triple-barrier
# 4. 通过价格路径实例观察 barrier 的触发机制
# 5. 理解 anchor alignment，即 close-to-close 与 next-open 的区别
#
# ## 前置知识
#
# - `01_data_quality_diagnostics`：给出本 notebook 使用的 ETF 覆盖假设
# - 熟悉第 6 章第 6.3 节的泄漏感知切分与前瞻收益定义
# - 掌握 Polars DataFrame 操作及 t-statistic、分位数等基础统计概念
#
# ## 数据契约
#
# - **输入**：data loader 提供的真实 ETF OHLCV；单资产示例使用 SPY，横截面示例使用完整 universe
# - **输出**：教学用标签示例；生产环境应使用 `compute_labels()`

# %%
"""监督学习标签方法：fixed-horizon、横截面与事件驱动标签。"""

from __future__ import annotations

import warnings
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

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %%
set_global_seeds(SEED)


# %% [markdown]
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
# ## 1. 加载示例数据
#
# 示例使用 ETF universe。单资产分析使用 SPY，
# 横截面分析使用完整 universe。

# %%
# 加载 ETF universe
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
# ## 2. 固定时间期限标签
#
# 最简单的方法是在固定窗口上计算前瞻收益，
# 也是基于因子的 ML 策略最常使用的标签形式。
#
# ### 方法
#
# | 方法 | 含义 | 适用任务 |
# |--------|-------------|----------|
# | `"returns"` | 原始百分比收益率 | 回归目标 |
# | `"binary"` | 收益率 > 0 时为 +1，否则为 -1 | 分类目标 |
# | `"log_returns"` | 对数收益率 | 统计性质更适合回归的目标 |

# %%
# 日频数据通常用 21 个交易日表示一个月
horizon = 21

labels_returns = fixed_time_horizon_labels(
    spy,
    horizon=horizon,
    method="returns",
    price_col="close",
)

# 稳健识别生成的标签字段
fh_label_col = first_col_matching_any(labels_returns, [f"{horizon}", "label_return", "label"])
print(f"Fixed Horizon Labels (horizon={horizon}):")
print(f"  Column added: {fh_label_col}")
labels_returns.select(["timestamp", "close", fh_label_col]).head(10)

# %% [markdown]
# ### 收益率标签与二元标签比较
#
# 两种方法使用相同的前瞻窗口，但目标类型不同：
# 连续收益率用于回归，二元方向用于分类。

# %%
labels_binary = fixed_time_horizon_labels(
    spy,
    horizon=horizon,
    method="binary",
    price_col="close",
)

binary_label_col = first_col_matching_any(labels_binary, ["direction", "label"])

print("Return distribution:")
display(labels_returns[fh_label_col].describe())
print("Binary label distribution:")
display(labels_binary.group_by(binary_label_col).len().sort(binary_label_col))

# %% [markdown]
# ## 3. Anchor Alignment 演示
#
# **关键概念**：anchor point 决定从哪个时点开始计量收益率。
# 即使期限相同，不同 anchor 也会生成不同标签。
#
# - **Close-to-close**：收盘时决策，计量从当日收盘到第 H 日收盘的收益
# - **Next-open-to-open**：收盘时决策，下一开盘价执行，并从该价格开始计量收益
#
# Anchor 错位是隐蔽前视偏差最常见的来源之一。

# %%
# 计算两种 anchor alignment
spy_anchors = spy.with_columns(
    [
        # Close-to-close：标准方法
        (pl.col("close").shift(-horizon) / pl.col("close") - 1).alias("ret_close_to_close"),
        # Next-open-to-open：close(t) 决策，open(t+1) 执行，open(t+horizon+1) 退出
        # 持有 `horizon` 个交易日，意味着退出点距决策时点 horizon+1 个 bars
        (pl.col("open").shift(-(horizon + 1)) / pl.col("open").shift(-1) - 1).alias(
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
# 展示差值随时间的变化
fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=[
        "Anchor Difference Over Time",
        "Distribution of Anchor Differences",
    ],
    row_heights=[0.6, 0.4],
    vertical_spacing=0.15,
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
        line=dict(width=1.5, color="#2166ac"),
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=0.8, row=1, col=1)

# 差值直方图
fig.add_trace(
    go.Histogram(
        x=spy_anchors["anchor_diff"].to_numpy(),
        nbinsx=50,
        name="Distribution",
        showlegend=False,
        marker_color="#2166ac",
    ),
    row=2,
    col=1,
)

fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_yaxes(title_text="Return Difference", row=1, col=1)
fig.update_xaxes(title_text="Return Difference", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)
fig.update_layout(
    height=550,
    title_text=f"Anchor Alignment Impact — Close-to-Close minus Open-to-Open ({horizon}-day horizon)",
    font=dict(size=12),
    showlegend=True,
    legend=dict(x=0.02, y=0.98),
)
fig.show()

# %%
# 展示 anchor 偏移的时间戳示例
spy_anchors.select(
    ["timestamp", "close", "open", "ret_close_to_close", "ret_next_open_to_open", "anchor_diff"]
).head(10)

# %% [markdown]
# **主要结论**：虽然 anchor 差值的均值接近零，但单笔交易层面的噪声很大，
# SPY 的标准差约为 100 bps。因此，同一观测在两种 anchor 下的标签可能明显不同，
# 并影响模型训练。对于收盘后生成、次日开盘执行的信号，标签应使用 next-open anchor，
# 使收益起点与实际执行价格一致。

# %% [markdown]
# ## 4. 时间序列分位数标签
#
# 标签相对于**单一标的**近期历史确定，因此可随波动率 regime 调整。

# %%
# 二元分位数标签：收益率是否位于前 25%？
labels_ts_pct = rolling_percentile_binary_labels(
    spy,
    horizon=horizon,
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
# 展示阈值的自适应变化
threshold_col = [c for c in labels_ts_pct.columns if "threshold" in c.lower()]
if threshold_col:
    fig = px.line(
        labels_ts_pct.to_pandas(),
        x="timestamp",
        y=threshold_col[0],
        title=f"Rolling 75th Percentile Threshold ({horizon}-day returns)",
    )
    fig.update_layout(height=350, yaxis_title="Return Threshold")
    fig.show()

# %% [markdown]
# ## 5. 横截面分位数标签
#
# **分位数标签最自然的用法**：在每个决策时点对 universe 内的资产排序，
# 再标记最高和最低分位组。
#
# 这是股票和 ETF 轮动策略的标准做法。

# %%
# 为完整 ETF universe 计算前瞻收益与横截面排名
etf_with_fwd = etf_filtered.with_columns(
    [(pl.col("close").shift(-horizon) / pl.col("close") - 1).over("symbol").alias("fwd_return")]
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
# 该过程天然符合 point-in-time 原则：时点 $t$ 的排名只使用该时点已实现的收益，
# 不会把未来信息泄漏到标签构造中。

# %%
# 分配标签：最高五分位组为 +1，最低五分位组为 -1，其余为 0
quintile_threshold = 20  # 最高/最低 20%
etf_cs = etf_cs.with_columns(
    [
        pl.when(pl.col("pct_rank") >= (100 - quintile_threshold))
        .then(pl.lit(1))
        .when(pl.col("pct_rank") <= quintile_threshold)
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("cs_label")
    ]
)

print(f"Cross-Sectional Labels ({horizon}d horizon, {quintile_threshold}th percentile cutoffs):")
print(f"  Total observations: {len(etf_cs):,}")
display(etf_cs.group_by("cs_label").len().sort("cs_label"))

# %%
# 检查类别占比随时间是否稳定
# 注意：universe 规模变化会改变样本数，但类别占比按构造保持稳定。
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
    title="Cross-Sectional Label Proportions Over Time (Stable by Construction)",
    xaxis_title="Date",
    yaxis_title="Proportion",
)
fig.show()

# %%
# 展示横截面阈值随时间的变化
cs_thresholds = (
    etf_with_fwd.group_by("timestamp")
    .agg(
        [
            pl.col("fwd_return").quantile(quintile_threshold / 100).alias("bottom_threshold"),
            pl.col("fwd_return").quantile(1 - quintile_threshold / 100).alias("top_threshold"),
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
        line=dict(color="green"),
    )
)
fig.add_trace(
    go.Scatter(
        x=cs_thresholds["timestamp"].to_list(),
        y=cs_thresholds["bottom_threshold"].to_numpy(),
        mode="lines",
        name="Bottom 20% Threshold",
        line=dict(color="red"),
    )
)
fig.update_layout(
    height=400,
    title="Cross-Sectional Threshold Values Over Time",
    xaxis_title="Date",
    yaxis_title=f"{horizon}-day Return Threshold",
)
fig.show()

# %% [markdown]
# **主要结论**：横截面分位数标签按构造保持稳定的类别分布，
# 但绝对收益阈值会随市场状态变化。高波动时期需要更高的绝对收益，
# 才能进入最高五分位组。

# %% [markdown]
# ## 6. Triple-Barrier 标签
#
# Triple-barrier 是 path-dependent 标签方法，用于表示更真实的交易结果：
# - **Upper barrier**：触发止盈，标签为 +1
# - **Lower barrier**：触发止损，标签为 -1
# - **Time barrier**：止盈和止损均未触发，按最终收益分配标签
#
# 该方法出自 De Prado 的 *Advances in Financial Machine Learning*。

# %%
# 固定百分比 barrier：止盈 2%，止损 1%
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
# ### 6.1 Triple-Barrier 路径可视化
#
# **理解 triple-barrier 需要直接观察价格路径**。
# 下文绘制若干交易示例，展示不同 barrier 如何被触发。

# %%
# 查找各类 barrier 触发示例
tb_with_price = labels_tb.join(
    spy.select(["timestamp", "close"]), on="timestamp", how="left"
).with_row_index("row_idx")


def plot_triple_barrier_example(
    df: pl.DataFrame, entry_idx: int, config: LabelingConfig, title: str
) -> go.Figure:
    """绘制单笔 triple-barrier 交易，并叠加各条 barrier。"""
    # 获取入场点
    entry_row = df.row(entry_idx, named=True)
    entry_price = entry_row["close"]
    entry_time = entry_row["timestamp"]

    # 计算 barrier 水平
    upper_level = entry_price * (1 + config.upper_barrier)
    lower_level = entry_price * (1 - config.lower_barrier)

    # 获取前瞻价格路径
    forward_rows = df.filter(pl.col("timestamp") >= entry_time).head(config.max_holding_period + 1)

    fig = go.Figure()

    # 价格路径
    fig.add_trace(
        go.Scatter(
            x=forward_rows["timestamp"].to_list(),
            y=forward_rows["close"].to_numpy(),
            mode="lines+markers",
            name="Price",
            line=dict(color="blue", width=2),
            marker=dict(size=4),
        )
    )

    # 入场点
    fig.add_trace(
        go.Scatter(
            x=[entry_time],
            y=[entry_price],
            mode="markers",
            name="Entry",
            marker=dict(color="black", size=12, symbol="star"),
        )
    )

    # Upper barrier，水平线
    fig.add_hline(
        y=upper_level,
        line_dash="dash",
        line_color="green",
        annotation_text=f"TP: {upper_level:.2f} (+{config.upper_barrier:.1%})",
    )

    # Lower barrier，水平线
    fig.add_hline(
        y=lower_level,
        line_dash="dash",
        line_color="red",
        annotation_text=f"SL: {lower_level:.2f} (-{config.lower_barrier:.1%})",
    )

    # Time barrier，位于期限末端的竖线
    # 注意：使用 add_shape 而不是带 annotation 的 add_vline，以规避 Plotly 日期时间问题
    time_barrier = forward_rows["timestamp"].to_list()[-1] if len(forward_rows) > 0 else entry_time
    fig.add_shape(
        type="line",
        x0=time_barrier,
        x1=time_barrier,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="gray", dash="dot"),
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


# 查找各类 barrier 的示例
if "barrier_hit" in labels_tb.columns:
    # 获取不同 barrier 触发类型的索引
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

    # 绘制示例
    for barrier_type, idx in examples[:3]:  # 最多展示 3 个示例
        if idx < len(tb_with_price):
            fig = plot_triple_barrier_example(
                tb_with_price,
                idx,
                config,
                f"Triple-Barrier Example: {barrier_type.upper()} barrier hit",
            )
            fig.show()

# %% [markdown]
# ### 6.2 基于 ATR 的 Barriers
#
# 经波动率调整的 barriers 可适应市场状态：
# - 低波动：barrier 更窄，以捕捉较小价格变动
# - 高波动：barrier 更宽，以减少反复触发

# %%
# 计算 ATR，并转换为相对于价格的百分比 barrier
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
        # 将 barrier 表示为入场价格的比例，使其与基于收益率的引擎一致
        (atr_tp_multiple * pl.col("atr_dollar") / pl.col("close")).alias("upper_barrier_pct"),
        (atr_sl_multiple * pl.col("atr_dollar") / pl.col("close")).alias("lower_barrier_pct"),
    )
    .drop_nulls()
)

# %%
# 调用 triple_barrier_labels，并为每条记录传入动态百分比 barrier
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
# ### 6.3 基于 Uniqueness 的样本权重
#
# 标签重叠会产生机械相关性，使并发度高的时期主导训练损失。
# 按 uniqueness 加权可以防止这些时期对模型产生过度影响。De Prado 提出的
# **uniqueness-based sample weights** 会给重叠较少、独立性更高的样本更大权重。

# %%
if "sample_weight" in labels_tb.columns:
    print("Sample Weight Statistics:")
    display(labels_tb["sample_weight"].describe())

    # 展示权重分布
    fig = px.histogram(
        labels_tb.filter(pl.col("sample_weight").is_not_null()).to_pandas(),
        x="sample_weight",
        nbins=50,
        title="Triple-Barrier Sample Weight Distribution",
    )
    fig.update_layout(height=350)
    fig.show()

# %% [markdown]
# ### 6.4 信息更完整的 Triple-Barrier 输出
#
# 与简单前瞻收益标签不同，triple-barrier 输出包含**完整交易结果**。
# 这些信息是 MFE/MAE 分析（NB04）和持仓规模确定（第 20 章）的基础。

# %%
# 展示 triple_barrier_labels 的全部输出字段
output_cols = [
    c for c in labels_tb.columns if c.startswith("label") or c in ("barrier_hit", "sample_weight")
]
print("Triple-Barrier Output Columns:")
for col in output_cols:
    dtype = labels_tb[col].dtype
    print(f"  {col:<20} {str(dtype):<12} — {labels_tb[col].drop_nulls().head(1).to_list()}")

# %%
# 汇总表：按 barrier 类型统计平均收益率和持有期中位数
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
# 按 barrier 触发类型着色的收益率分布
fig = px.histogram(
    labels_tb.filter(pl.col("label_return").is_not_null()).to_pandas(),
    x="label_return",
    color="barrier_hit",
    nbins=50,
    barmode="overlay",
    opacity=0.7,
    title="Label Return Distribution by Barrier Hit Type",
)
fig.update_layout(height=350, xaxis_title="Label Return", yaxis_title="Count")
fig.show()

# %% [markdown]
# ### 6.5 序贯 Bootstrap（Sequential Bootstrap）
#
# 标签重叠会造成样本依赖。**Sequential bootstrap**（De Prado，AFML 第 4 章）
# 在生成 bootstrap 索引时考虑标签 uniqueness，优先抽取并发重叠较少的样本。

# %%
# 将标签存续期提取为索引区间，用于计算 uniqueness
tb_valid = labels_tb.filter(pl.col("label_bars").is_not_null()).with_row_index("idx")

starts = tb_valid["idx"].to_numpy().astype(np.int64)
ends = (starts + tb_valid["label_bars"].to_numpy().astype(np.int64)).clip(max=len(tb_valid) - 1)

# 根据索引计算 uniqueness
uniqueness = calculate_label_uniqueness(starts, ends, n_bars=len(tb_valid))

print(f"Label Uniqueness: mean={uniqueness.mean():.3f}, std={uniqueness.std():.3f}")
print(f"  Range: [{uniqueness.min():.3f}, {uniqueness.max():.3f}]")

# %%
# Sequential bootstrap 与直接随机抽样比较
n_draws = min(len(starts), 500)
seq_indices = sequential_bootstrap(starts, ends, n_draws=n_draws, random_state=SEED)
naive_indices = np.random.default_rng(SEED).choice(len(starts), size=n_draws, replace=True)

# 比较所选样本的 uniqueness
seq_uniqueness = uniqueness[seq_indices]
naive_uniqueness = uniqueness[naive_indices]

print("Bootstrap Comparison:")
print(f"  Sequential mean uniqueness: {seq_uniqueness.mean():.3f}")
print(f"  Naive mean uniqueness:      {naive_uniqueness.mean():.3f}")
print(f"  Improvement:                {(seq_uniqueness.mean() / naive_uniqueness.mean() - 1):.1%}")

# %%
# 展示两者差异
fig = make_subplots(rows=1, cols=2, subplot_titles=["Naive Bootstrap", "Sequential Bootstrap"])

fig.add_trace(
    go.Histogram(x=naive_uniqueness, nbinsx=30, name="Naive", marker_color="gray", opacity=0.7),
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=seq_uniqueness, nbinsx=30, name="Sequential", marker_color="#2ca02c", opacity=0.7
    ),
    row=1,
    col=2,
)
fig.update_xaxes(title_text="Uniqueness", row=1, col=1)
fig.update_xaxes(title_text="Uniqueness", row=1, col=2)
fig.update_layout(height=300, title_text="Sequential Bootstrap Favors Higher-Uniqueness Samples")
fig.show()

# %% [markdown]
# Sequential bootstrap 生成的训练集中，每个样本贡献的独立信息更多。
# 这种方法会降低有效样本量，但可改善模型在重叠标签数据上的泛化能力。

# %% [markdown]
# ### 6.6 有效样本量
#
# 正文将有效样本量定义为 $N_{\text{eff}} = \sum_{t,a} w_{t,a}$，并给出示例：
# 100 只 ETF $\times$ 20 年 $\times$ 250 天 $= 500{,}000$ 个名义标签；
# 当 $H=5$ 时，$N_{\text{eff}} \approx 100{,}000$。
# 下面使用 fixed-horizon ETF 标签进行经验验证。

# %%
# 计算 ETF universe 中 fixed-horizon 标签的有效样本量
N_nominal = len(etf_with_fwd)
n_symbols = etf_with_fwd["symbol"].n_unique()

# 对每个 bar 都采样的 fixed-horizon 标签，uniqueness ≈ 1/H，
# 因而忽略横截面相关性时，N_eff ≈ N / H
N_eff_approx = N_nominal / horizon

# Fixed-horizon 标签的精确 uniqueness：每个标签存续 H 个 bars，
# 每个 bar 约有 n_symbols 个标签同时存续，即每个资产一个。
# 对横截面面板，concurrency c(u) ≈ n_symbols × H；但 uniqueness 按资产计算，
# 因此时间序列维度上 w ≈ 1/H。
print(f"Fixed-horizon ETF labels (H={horizon}):")
print(f"  Symbols:         {n_symbols}")
print(f"  Nominal N:       {N_nominal:,}")
print(f"  N_eff ≈ N/H:     {N_eff_approx:,.0f}")
print(
    f"  SE inflation:    √{horizon} ≈ {np.sqrt(horizon):.1f}× (confidence intervals based on N are this much too narrow)"
)

# %% [markdown]
# ## 7. Trend Scanning 标签
#
# 这是 De Prado 提出的自适应趋势识别方法，使用 t-statistic 衡量趋势。
# 方法向前扫描多个长度不同的窗口，并选择统计显著性最高的窗口。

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
# ### 7.1 Trend Scanning 中的选择偏差
#
# Trend scanning 为每条观测选择 t-statistic 最大的期限。最大化过程会引入
# **选择偏差**，系统性抬高报告的 t-statistic。Bonferroni 校正根据测试的期限数量
# 提高临界值，要求 t-statistic 达到更高门槛才可判定为显著。

# %%
# 所选期限的分布
if "optimal_window" in labels_trend.columns:
    horizon_col = "optimal_window"
elif "best_window" in labels_trend.columns:
    horizon_col = "best_window"
else:
    horizon_col = None

# %%
if horizon_col is not None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Selected Horizon Distribution", "Raw t-statistics (with critical values)"],
    )

    # (a) 所选期限直方图
    selected_horizons = labels_trend[horizon_col].drop_nulls().cast(pl.Int32, strict=False)
    fig.add_trace(
        go.Histogram(
            x=selected_horizons.to_numpy(),
            nbinsx=16,
            name="Selected horizon",
            marker_color="#2166ac",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # (b) 原始 t-statistic 与 Bonferroni 调整后临界值
    if "t_value" in labels_trend.columns:
        n_candidates = 20 - 5 + 1  # max_window - min_window + 1
        raw_t = labels_trend["t_value"].drop_nulls()

        # Bonferroni：将 alpha 除以候选数量，从而提高临界值
        alpha = 0.05
        bonferroni_crit = sp_stats.norm.ppf(1 - alpha / (2 * n_candidates))

        fig.add_trace(
            go.Histogram(
                x=raw_t.to_numpy(),
                nbinsx=50,
                name="Raw t",
                marker_color="rgba(33,102,172,0.5)",
                opacity=0.7,
            ),
            row=1,
            col=2,
        )

        # 标记两个临界值
        fig.add_vline(
            x=1.96, line_dash="dash", line_color="blue", annotation_text="t=1.96", row=1, col=2
        )
        fig.add_vline(x=-1.96, line_dash="dash", line_color="blue", row=1, col=2)
        fig.add_vline(
            x=bonferroni_crit,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Bonf={bonferroni_crit:.2f}",
            row=1,
            col=2,
        )
        fig.add_vline(x=-bonferroni_crit, line_dash="dash", line_color="red", row=1, col=2)

        # 显著结果数量
        raw_significant = (raw_t.abs() > 1.96).sum()
        corrected_significant = (raw_t.abs() > bonferroni_crit).sum()

    fig.update_xaxes(title_text="Horizon (bars)", row=1, col=1)
    fig.update_xaxes(title_text="t-statistic", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_layout(height=350, font=dict(size=12))
    fig.show()

# %% [markdown]
# Bonferroni 校正较为保守，但可以说明选择效应的量级。校正后，许多在原始检验中
# 看似显著的趋势不再显著。这验证了正文的提醒：不能直接按表面数值解读
# 未校正的 trend scanning t-statistic。

# %%
if horizon_col is not None and "t_value" in labels_trend.columns:
    sign_change_frac = 1 - corrected_significant / max(raw_significant, 1)
    print(f"Candidate horizons tested: {n_candidates}")
    print(f"Bonferroni critical value: {bonferroni_crit:.2f} (vs 1.96 uncorrected)")
    print(
        f"Significant at 5% (raw):        {raw_significant:,} / {len(raw_t):,} ({raw_significant / len(raw_t):.1%})"
    )
    print(
        f"Significant at 5% (Bonferroni): {corrected_significant:,} / {len(raw_t):,} ({corrected_significant / len(raw_t):.1%})"
    )
    print(f"Fraction losing significance:    {sign_change_frac:.1%}")

# %% [markdown]
# ## 7.5 Meta-Labeling 概念
#
# **Meta-labeling** 将方向信号与规模决策分开：
#
# 1. 主模型生成方向信号，+1 表示做多，-1 表示做空
# 2. Triple-barrier 标签判断每个信号是否盈利
# 3. 次级 meta 模型学习*何时交易*以及*配置多大仓位*
#
# 这样可把问题拆为两部分：主模型负责*方向*，meta-model 负责*置信度*。
# 下文用 SPY 演示具体构造。全书案例并未采用 meta-labeling，
# 而是在单一标签期限上训练一个模型，再通过 allocator 确定仓位；
# 但该方法可直接应用于已有的任意方向模型。

# %%
# 简单主信号：20 日动量为正时买入
spy_meta = spy.with_columns(
    signal=pl.when(pl.col("close") > pl.col("close").shift(20)).then(1).otherwise(-1),
    fwd_return=(pl.col("close").shift(-horizon) / pl.col("close") - 1),
).drop_nulls()

# 创建 meta-label：该信号是否盈利？
spy_meta = meta_labels(spy_meta, signal_col="signal", return_col="fwd_return")

print("Meta-Label Distribution:")
display(spy_meta.group_by("meta_label").len().sort("meta_label"))

# %%
# 仓位规模：把 meta-model 概率转换为持仓规模
# 此处直接使用 meta_label 作为概率代理
spy_meta = spy_meta.with_columns(
    # 模拟 meta-model 概率；实际应用中该概率来自训练后的分类器
    pseudo_prob=pl.col("meta_label").cast(pl.Float64) * 0.3 + 0.5,
).with_columns(
    bet_size=compute_bet_size("pseudo_prob", method="sigmoid", scale=5.0),
)

print("Bet Size Statistics (sigmoid method):")
display(spy_meta["bet_size"].describe())

# %% [markdown]
# **主要结论**：Meta-labeling 将方向分类问题转换为置信度概率校准问题，
# 从而支持根据 ML 预测按 Kelly criterion 思路确定仓位规模。

# %% [markdown]
# ## 8. 标签诊断
#
# 下列函数提供可复用的诊断模板。对任意标签字段运行该函数，
# 可以检查分布稳定性和类别平衡；这两个性质决定标签是否具备可学习性。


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

        # 标签分布条形图
        fig = px.bar(
            df_non_null.group_by(label_col).len().sort(label_col).to_pandas(),
            x=label_col,
            y="len",
            title=f"{title_prefix} Label Distribution",
        )
        fig.update_layout(height=300)
        fig.show()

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
                title=f"{title_prefix} Class Proportions Over Time",
                yaxis_title="Proportion",
            )
            fig.show()
    else:
        # 连续标签诊断
        print(f"\n{'=' * 60}")
        print(f"{title_prefix} Continuous Label Diagnostics")
        print(f"{'=' * 60}")
        display(labels.describe())

        # 直方图
        fig = px.histogram(
            x=labels.to_numpy(),
            nbins=50,
            title=f"{title_prefix} Label Distribution",
        )
        fig.update_layout(height=300)
        fig.show()

        # 如果存在时间字段，则绘制时间序列
        if timestamp_col in df.columns:
            fig = px.line(
                df.select([timestamp_col, label_col]).drop_nulls().to_pandas(),
                x=timestamp_col,
                y=label_col,
                title=f"{title_prefix} Labels Over Time",
            )
            fig.update_layout(height=300)
            fig.show()


# 示例：对 fixed-horizon 标签运行诊断
label_diagnostics(labels_returns, fh_label_col, title_prefix="Fixed Horizon (20d)")

# %% [markdown]
# ## 9. 标签方法比较
#
# **注意**：连续标签与离散标签必须分别比较。
# 将二者放在同一坐标轴上会造成概念混淆。

# %%
# 连续目标比较
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Fixed Horizon Returns", "Label Return (from Triple-Barrier)"],
    horizontal_spacing=0.1,
)

# Fixed-horizon 收益率
fig.add_trace(
    go.Histogram(
        x=labels_returns[fh_label_col].drop_nulls().to_numpy(),
        nbinsx=50,
        name="Fixed Horizon",
        showlegend=False,
    ),
    row=1,
    col=1,
)

# Triple-barrier 最终收益率，离散化前
if "label_return" in labels_tb.columns:
    fig.add_trace(
        go.Histogram(
            x=labels_tb["label_return"].drop_nulls().to_numpy(),
            nbinsx=50,
            name="TB Label Return",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    height=350,
    title_text="Continuous Targets Comparison",
)
fig.show()

# %%
# 离散目标比较
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["Fixed Horizon Binary", "Triple-Barrier Label", "ATR-Barrier Label"],
    horizontal_spacing=0.08,
)

# Fixed-horizon 二元标签
fig.add_trace(
    go.Histogram(
        x=labels_binary[binary_label_col].drop_nulls().to_numpy(),
        name="Binary",
        showlegend=False,
    ),
    row=1,
    col=1,
)

# Triple-barrier 离散标签
fig.add_trace(
    go.Histogram(
        x=labels_tb.filter(pl.col("label").is_not_null())["label"].to_numpy(),
        name="Triple Barrier",
        showlegend=False,
    ),
    row=1,
    col=2,
)

# ATR barrier 离散标签
fig.add_trace(
    go.Histogram(
        x=labels_atr.filter(pl.col("label").is_not_null())["label"].to_numpy(),
        name="ATR Barrier",
        showlegend=False,
    ),
    row=1,
    col=3,
)

# %%
fig.update_layout(
    height=350,
    title_text="Discrete Targets Comparison",
)
fig.show()

# %% [markdown]
# ## 10. 方法比较：决策指南
#
# | 策略类型 | 推荐方法 | 理由 |
# |--------------|-------------------|-----------|
# | 因子择时（月频） | Fixed horizon | 目标简单且相对平稳 |
# | 统计套利（日内） | Fixed-horizon binary | 对计算速度要求较高 |
# | 横截面排序 | **横截面分位数** | 类别占比稳定 |
# | 主动交易 | Triple barrier（ATR） | 与实际交易机制一致 |
# | 趋势跟踪 | Trend scanning | 由数据识别趋势 |
#
# **主要考虑因素**：
#
# 1. **Anchor alignment**：标签计算必须与执行时点一致
# 2. **横截面或时间序列**：多数股票和 ETF 策略需要横截面方法
# 3. **Path dependence**：策略包含止损机制时使用 triple-barrier
# 4. **波动率自适应**：使用基于 ATR 的 barriers 适应市场状态变化

# %% [markdown]
# ## 总结
#
# ### 要点
#
# 1. **Fixed horizon**：适用于简单回归或分类目标
# 2. **Rolling percentile**：适用于单一标的的时间序列自适应阈值
# 3. **Cross-sectional percentile**：适用于 universe 内的相对排名
# 4. **Triple barrier（ATR）**：适用于包含止损机制的真实交易模拟
# 5. **Trend scanning**：适用于由数据识别趋势
# 6. **Anchor alignment**：必须区分 close-to-close 与 next-open
#
# ### 生产环境用法
#
# 生产环境应使用实验配置模块计算标签。该模块集中管理每个案例研究的
# 方法、期限和阈值选择。案例标签 notebooks（NB09-NB17）演示了这套流程。
#
# ### 参考文献
#
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
#   - 第 3 章：Labeling（Triple-Barrier、Meta-Labeling）
#   - 第 4 章：Sample Weights（Uniqueness）
# - Barrier 的经验校准见 [`04_minimum_favorable_adverse_excursion`](04_minimum_favorable_adverse_excursion.ipynb)
