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
# <a id="cross-validation-for-financial-machine-learning"></a>
#
# # 金融机器学习中的交叉验证
#
# **ML4T Third Edition——第 6 章：策略研究框架**
#
# **Docker 镜像**：`ml4t`
#
# 本 Notebook 从基本原理出发，为时间序列构建交叉验证方案：
#
# 1. **决策时点可用性**——核心设计约束
# 2. **数据集的三种用途**——训练集、验证集和留出测试集
# 3. **K 折交叉验证**——随机打乱为何不适用于时间序列
# 4. **滚动前推交叉验证**——扩展窗口与滚动窗口
# 5. **标签缓冲区（清除）**——防止前视标签泄漏
# 6. **特征缓冲区（隔离）**——防止回溯特征泄漏
# 7. **考虑日历的交叉验证**——交易日与自然日
# 8. **嵌套滚动前推**——跨多个测试年份重新调参
# 9. **组合式清除交叉验证（CPCV）**——生成多条回测路径
# 10. **整合流程**——从配置到验证方案
#
# **书中对应内容**：第 6.5 节（时间序列的评估方案）
#
# **参考文献**：
# - López de Prado (2018). *Advances in Financial Machine Learning*, Ch. 7
# - Bailey, Borwein, López de Prado, and Zhu (2014). "The Probability of Backtest Overfitting"

# %%
"""第 6 章交叉验证基础。"""

from math import comb

import exchange_calendars as xcals
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.patches import Patch, Rectangle
from ml4t.diagnostic.splitters import CombinatorialCV, WalkForwardCV
from ml4t.diagnostic.splitters.config import WalkForwardConfig
from plotly.subplots import make_subplots
from sklearn.model_selection import KFold

from utils.modeling import get_cv_config
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% [markdown]
# 交叉验证示意图统一使用三种配色：训练集使用主序列颜色，验证折使用琥珀色高亮，缓冲区使用浅中性色。

# %%
TRAIN_C, TRAIN_EDGE = COLORS["slate"], COLORS["blue"]
VAL_C, VAL_EDGE = COLORS["amber"], COLORS["copper"]
BUFFER_C, BUFFER_EDGE = COLORS["silver_muted"], COLORS["neutral"]

# %% tags=["parameters"]
N_VIZ = 504
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# ---
#
# <a id="data-setup"></a>
#
# ## 数据准备
#
# 全文使用 12 年的 NYSE 交易日数据（2014–2025）。

# %%
nyse = xcals.get_calendar("XNYS")
sessions = nyse.sessions_in_range("2014-01-01", "2025-12-31")
dates = pd.DatetimeIndex(sessions, tz="UTC")
df_dates = pd.DataFrame({"idx": np.arange(len(dates))}, index=dates)

print(f"NYSE sessions 2014–2025: {len(dates):,}")


# %% [markdown]
# <a id="visualization-helper"></a>
#
# ### 可视化辅助函数


# %%
def plot_splits(splits, dates, *, title="", figsize=(12, 3.5)):
    """用横条和实际日期绘制滚动前推拆分。"""
    n_folds = len(splits)
    fig, ax = plt.subplots(figsize=figsize)

    for i, (tr, va) in enumerate(splits):
        y = n_folds - i
        tr_start, tr_end = dates[tr[0]], dates[tr[-1]]
        va_start, va_end = dates[va[0]], dates[va[-1]]

        # 检测清除间隔（训练集结束与验证集开始之间相隔超过 1 个索引）
        gap = va[0] - tr[-1]

        ax.barh(
            y, tr_end - tr_start, left=tr_start, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE
        )
        ax.barh(y, va_end - va_start, left=va_start, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)

        if gap > 2:
            ax.barh(
                y,
                va_start - tr_end,
                left=tr_end,
                height=0.6,
                color=BUFFER_C,
                edgecolor=BUFFER_EDGE,
                hatch="//",
                linewidth=0.5,
            )

    ax.set_yticks(range(1, n_folds + 1))
    ax.set_yticklabels([f"Fold {n_folds - i}" for i in range(n_folds)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.set_title(title)

    handles = [
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
    ]
    if any(va[0] - tr[-1] > 2 for tr, va in splits):
        handles.insert(
            1, Patch(facecolor=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="//", label="Label buffer")
        )
    ax.legend(handles=handles, loc="upper right")
    return fig


# %% [markdown]
# ---
#
# <a id="1-decision-time-admissibility"></a>
#
# ## 1. 决策时点可用性
#
# 每项交叉验证设计决策都围绕一个核心问题：
#
# > **在决策时点 $t$，哪些带标签的样本已经实际可用？**
#
# 如果某个样本的标签、特征或筛选条件依赖于时点 $t$ 尚不可用的信息，就必须将其排除在训练集之外。
# 第 6.5 节指出了未来信息泄漏到过去决策中的五种途径：
#
# | 泄漏途径 | 示例 | 防范方法 |
# |---|---|---|
# | **标签泄漏** | 21 日未来收益与验证集时间段重叠 | 标签缓冲区（清除） |
# | **标准化泄漏** | 使用全样本均值和标准差进行 Z 分数标准化 | 扩展窗口变换 |
# | **阈值泄漏** | 使用全样本分位数构造标签 | 滚动分位数阈值 |
# | **幸存者偏差泄漏** | 只使用存续公司训练 | 按时期重新平衡资产池 |
# | **时点信息泄漏** | 基本面数据在决策时点之后才披露 | 保守设置披露滞后期 |
#
# 本 Notebook 中的交叉验证方案会落实对第一种途径的防范（通过**标签缓冲区**避免标签泄漏），并指出其他泄漏
# 途径分别会在哪些地方出现。

# %% [markdown]
# ---
#
# <a id="2-three-dataset-roles"></a>
#
# ## 2. 数据集的三种用途
#
# 开始任何实验之前，应将数据划分为互不重叠的三个集合：
#
# | 数据集 | 用途 | 使用时机 |
# |---|---|---|
# | **训练集** | 拟合模型参数 | 训练期间 |
# | **验证集** | 选择超参数、比较模型 | 开发期间 |
# | **留出测试集** | 最终无偏的性能估计 | 仅在最后使用一次 |
#
# **留出测试集在开始时就应单独保留**，之后不再查看。任何开发决策只要使用了测试集，就会污染最终估计。

# %%
# 划分：训练集 5 年 | 验证集 5 年 | 留出测试集 2 年
train_end = pd.Timestamp("2018-12-31", tz="UTC")
val_end = pd.Timestamp("2023-12-31", tz="UTC")

train_mask = dates <= train_end
val_mask = (dates > train_end) & (dates <= val_end)
test_mask = dates > val_end

partition_df = pd.DataFrame(
    {
        "Period": ["Training", "Validation", "Holdout Test"],
        "Start": [
            dates[0].date(),
            dates[train_mask.sum()].date(),
            dates[train_mask.sum() + val_mask.sum()].date(),
        ],
        "End": [train_end.date(), val_end.date(), dates[-1].date()],
        "Trading Days": [train_mask.sum(), val_mask.sum(), test_mask.sum()],
    }
)
partition_df

# %% [markdown]
# **规则**：留出测试集绝不能用于模型选择、超参数调优或任何开发决策。

# %% [markdown]
# ---
#
# <a id="3-k-fold-cross-validation"></a>
#
# ## 3. K 折交叉验证
#
# 标准 K 折交叉验证会随机打乱样本，并轮流留出其中一折。对于独立同分布（i.i.d.）数据，这种方法有效；但在
# 时间序列中，它会**破坏时间结构**：模型用未来数据训练，再去预测过去。

# %%
n_samples = 100
sample_indices = np.arange(n_samples)

kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)

fig, axes = plt.subplots(5, 1, figsize=(12, 5), sharex=True)

for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(sample_indices)):
    ax = axes[fold_idx]
    colors = np.zeros(n_samples)
    colors[val_idx] = 1

    for i in range(n_samples):
        color = VAL_C if colors[i] == 1 else TRAIN_C
        ax.bar(i, 1, width=1, color=color, edgecolor="none")

    ax.set_ylabel(f"Fold {fold_idx + 1}", rotation=0, labelpad=30, va="center")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(-0.5, n_samples - 0.5)

axes[-1].set_xlabel("Sample Index (Time)")
axes[0].set_title("K-Fold CV: Random Train/Validation Distribution")
axes[0].legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Training"),
        Patch(facecolor=VAL_C, label="Validation"),
    ],
    loc="upper right",
    fontsize=8,
    frameon=True,
    facecolor="white",
    framealpha=0.9,
    edgecolor=COLORS["silver_muted"],
)
show_with_alt(
    fig,
    "Five stacked strip panels, one per k-fold, each running left to right over the "
    "sample index in time order. Every sample is a thin bar coloured slate for "
    "training or amber for validation. In no panel do the amber bars form one "
    "contiguous block: four of the five scatter them from one edge of the panel to "
    "the other, and the fourth panel puts none in its first third and scatters the "
    "rest across the remainder.",
)

# %% [markdown]
# 在第 1 折中，模型用未来样本（索引 80–100）训练，再预测过去。这违反了决策时点可用性要求。

# %% [markdown]
# ---
#
# <a id="4-walk-forward-cross-validation"></a>
#
# ## 4. 滚动前推交叉验证
#
# **滚动前推交叉验证**遵守时间顺序：训练数据始终**早于**验证数据。它有两种形式：**扩展窗口**和**滚动窗口**。
#
# 我们使用 `ml4t.diagnostic.splitters` 中的 `WalkForwardCV`，基于 NYSE 交易日生成实际的数据折。

# %% [markdown]
# <a id="expanding-window"></a>
#
# ### 扩展窗口
#
# 随着每一折推进，训练集逐渐扩大，并使用所有可用的历史数据。

# %%
cv_exp = WalkForwardCV(n_splits=5, test_size=252, expanding=True)
splits_exp = list(cv_exp.split(df_dates))

fig = plot_splits(splits_exp, dates, title="Expanding Window Walk-Forward CV")
show_with_alt(
    fig,
    "Five horizontal bars, one per fold, on a calendar axis from 2014 to 2025. Each "
    "fold shows a slate training bar starting at the same left edge and ending where "
    "an amber validation bar of one year begins, and the training bar is longer in "
    "each successive fold.",
)

# %% [markdown]
# **优点**：使用所有可用数据。**缺点**：训练集大小会变化，可能影响模型表现。

# %% [markdown]
# <a id="rolling-window"></a>
#
# ### 滚动窗口
#
# 训练窗口大小固定；随着时间推进，较早的数据会移出窗口。

# %%
cv_roll = WalkForwardCV(n_splits=5, test_size=252, train_size=1260, expanding=False)
splits_roll = list(cv_roll.split(df_dates))

fig = plot_splits(splits_roll, dates, title="Rolling Window Walk-Forward CV")
show_with_alt(
    fig,
    "Five horizontal bars, one per fold, on a calendar axis from 2014 to 2025. Each "
    "fold shows a slate training bar followed by an amber validation bar of one year. "
    "The first two training bars start at the left edge of the axis and grow, and the "
    "last three are the same length and slide to the right with their validation bars.",
)

# %% [markdown]
# **优点**：训练集大小一致；过时数据不会影响模型。**缺点**：会丢弃部分数据。如果认为较早的数据仍然相关，
# 就选择扩展窗口；如果认为市场状态会变化，则选择滚动窗口。
#
# 图表展示了训练集大小从何时开始保持一致。`train_size` 要求使用五年的交易日数据，但前两折无法回溯这么久，
# 因此其训练窗口会被截断在样本起点处，与扩展窗口图完全一致。只有第 3 至第 5 折才符合指定的窗口大小。
# 滚动方案从第一个能够完整容纳指定窗口的数据折开始，保证训练集大小固定，而不是从第一折就开始固定。

# %% [markdown]
# ---
#
# <a id="5-label-buffer-purging"></a>
#
# ## 5. 标签缓冲区（清除）
#
# 滚动前推交叉验证遵守了时间顺序，但还存在一个更隐蔽的问题：**标签需要一段时间才能确定**。在时点 $t$
# 计算的 21 日未来收益标签需要使用 $t$ 到 $t+21$ 的价格。如果验证集从 $t+10$ 开始，那么训练标签已经
# “看到了”验证期内的 11 个价格。
#
# 这就是**标签泄漏**，也是最常见的一种前视偏差。

# %% [markdown]
# <a id="visualizing-the-overlap-problem"></a>
#
# ### 可视化重叠问题

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=[52],
        y=[0.5],
        mode="markers",
        marker=dict(size=20, color=COLORS["slate"]),
        name="Training sample",
    )
)
fig.add_trace(
    go.Scatter(
        x=[52, 57],
        y=[0.4, 0.4],
        mode="lines+markers",
        line=dict(color=COLORS["slate"], width=3),
        marker=dict(size=10),
        name="Label horizon (5 days)",
    )
)
fig.add_vrect(x0=53, x1=60, fillcolor=COLORS["amber"], opacity=0.2, line_width=0)
fig.add_annotation(x=56.5, y=0.7, text="Validation Set", showarrow=False, font=dict(size=12))

fig.add_vrect(x0=53, x1=57, fillcolor=COLORS["negative"], opacity=0.25, line_width=0)
fig.add_annotation(
    x=55,
    y=0.25,
    text="Overlap",
    showarrow=False,
    font=dict(color=COLORS["negative"], size=14),
)

fig.update_layout(
    title="A training label's horizon reaching into the validation window",
    xaxis_title="Day",
    yaxis_visible=False,
    height=300,
    showlegend=True,
)
show_plotly_with_alt(
    fig,
    "A single day axis. One training sample sits at day 52 with a five-day label "
    "horizon drawn as a short line to day 57. An amber band marks the validation set "
    "from day 53 onward, and the days where the label horizon and the validation band "
    "cover the same range are shaded red and labelled Overlap.",
)

# %% [markdown]
# <a id="the-solution-label-buffer-purge-gap"></a>
#
# ### 解决方案：标签缓冲区（清除间隔）
#
# 在验证集开始前至少 $h$ 个样本处结束训练，其中 $h$ 是标签期限。López de Prado（2018）将此方法称为
# **清除（purging）**。
#
# $$\text{Training End} \leq \text{Validation Start} - h$$

# %%
fig = go.Figure()

fig.add_vrect(x0=30, x1=47, fillcolor=COLORS["slate"], opacity=0.3, line_width=0)
fig.add_annotation(
    x=38.5, y=0.8, text="Training", showarrow=False, font=dict(size=12, color=COLORS["slate"])
)

fig.add_vrect(x0=48, x1=52, fillcolor=COLORS["neutral"], opacity=0.2, line_width=0)
fig.add_annotation(
    x=50,
    y=0.5,
    text="Label Buffer\n(5 days)",
    showarrow=False,
    font=dict(size=10, color=COLORS["neutral"]),
)

fig.add_vrect(x0=53, x1=70, fillcolor=COLORS["amber"], opacity=0.3, line_width=0)
fig.add_annotation(
    x=61.5, y=0.8, text="Validation", showarrow=False, font=dict(size=12, color=COLORS["copper"])
)

fig.add_trace(
    go.Scatter(
        x=[47],
        y=[0.3],
        mode="markers+text",
        marker=dict(size=15, color=COLORS["slate"]),
        text=["Last train sample"],
        textposition="middle left",
        name="Training",
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=[47, 52],
        y=[0.3, 0.3],
        mode="lines+markers",
        line=dict(color=COLORS["slate"], width=2, dash="dot"),
        marker=dict(size=8),
        name="Label (safe)",
    )
)

fig.update_layout(
    title="Training, label buffer and validation on one day axis",
    xaxis_title="Day",
    yaxis_visible=False,
    height=300,
    showlegend=True,
)
show_plotly_with_alt(
    fig,
    "A single day axis carrying three shaded bands in order: a slate training band, a "
    "grey label buffer band of five days, and an amber validation band. The last "
    "training sample is marked at the right edge of the training band and its "
    "five-day label horizon is drawn as a dotted line that ends inside the buffer, "
    "short of the validation band.",
)

# %% [markdown]
# <a id="walk-forward-cv-with-label-buffer"></a>
#
# ### 带标签缓冲区的滚动前推交叉验证
#
# `WalkForwardCV` 通过 `label_horizon` 参数实现标签缓冲区。如果使用 `calendar='XNYS'`，间隔将按
# **NYSE 交易日**计数。

# %%
# 使用 21 日标签缓冲区的扩展窗口
cv_purge_exp = WalkForwardCV(
    n_splits=5,
    test_size=252,
    expanding=True,
    label_horizon=21,
    calendar="XNYS",
)
splits_purge_exp = list(cv_purge_exp.split(df_dates))

fig = plot_splits(
    splits_purge_exp, dates, title="Expanding Window with Label Buffer (21 trading days)"
)
show_with_alt(
    fig,
    "The expanding-window fold chart again, with a hatched grey band inserted between "
    "the end of each slate training bar and the start of its amber validation bar.",
)

# %%
# 使用 21 日标签缓冲区的滚动窗口
cv_purge_roll = WalkForwardCV(
    n_splits=5,
    test_size=252,
    train_size=1260,
    expanding=False,
    label_horizon=21,
    calendar="XNYS",
)
splits_purge_roll = list(cv_purge_roll.split(df_dates))

fig = plot_splits(
    splits_purge_roll, dates, title="Rolling Window with Label Buffer (21 trading days)"
)
show_with_alt(
    fig,
    "The rolling-window fold chart again, with a hatched grey band inserted between "
    "the end of each slate training bar and the start of its amber validation bar.",
)

# %% [markdown]
# 带斜线的区域是**标签缓冲区间隔**：这 21 个 NYSE 交易日内的训练标签会与验证集重叠。这些样本不会用于训练，
# 也不会用于验证，而是直接丢弃。

# %% [markdown]
# ---
#
# <a id="6-feature-buffer-embargo"></a>
#
# ## 6. 特征缓冲区（隔离）
#
# 标签缓冲区用于防止**前视**泄漏，即训练标签窥视验证期数据。除此之外，还有第二种泄漏途径：利用验证集数据
# 计算出的**回溯特征**可能会渗入训练集。
#
# 在 **CPCV** 和 **K 折**方案中，训练区块可能在日历时间上位于验证区块*之后*，因此这一点尤其重要。对验证
# 区块之后的首个训练样本计算 60 日滚动特征时，会用到验证期内 60 天的价格。
#
# López de Prado（2018）将此方法称为**隔离（embargo）**。
#
# | 缓冲区 | 信息方向 | 防范的问题 | 适用场景 |
# |---|---|---|---|
# | **标签缓冲区**（清除） | 前视 | 训练标签窥视验证集数据 | 始终适用 |
# | **特征缓冲区**（隔离） | 回溯 | 训练特征使用验证集数据 | CPCV、K 折交叉验证 |
#
# 在纯滚动前推交叉验证中（训练集始终位于验证集之前），特征缓冲区为**零**，因为验证区块之后没有训练样本。

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

# 面板（a）：标签缓冲区——前视
ax = axes[0]
ax.barh(1, 5, left=0, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE)
ax.barh(
    1, 1.5, left=5, height=0.6, color=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="//", linewidth=0.5
)
ax.barh(1, 3, left=6.5, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)
ax.annotate(
    "",
    xy=(6.3, 0.55),
    xytext=(5.2, 0.55),
    arrowprops=dict(arrowstyle="->", color=COLORS["neutral"], lw=1.5),
)
ax.text(5.75, 0.45, "label horizon", ha="center", va="center", fontsize=8, color=COLORS["neutral"])
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
ax.set_title("(a) Label Buffer (Purge)")
ax.legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Train"),
        Patch(facecolor=BUFFER_C, hatch="//", label="Buffer"),
        Patch(facecolor=VAL_C, label="Validation"),
    ],
    fontsize=7,
    loc="upper right",
)

# 面板（b）：特征缓冲区——回溯（CPCV 场景）
ax = axes[1]
ax.barh(1, 3, left=0, height=0.6, color=VAL_C, edgecolor=VAL_EDGE)
ax.barh(
    1, 1.5, left=3, height=0.6, color=BUFFER_C, edgecolor=BUFFER_EDGE, hatch="\\\\", linewidth=0.5
)
ax.barh(1, 5, left=4.5, height=0.6, color=TRAIN_C, edgecolor=TRAIN_EDGE)
ax.annotate(
    "",
    xy=(3.2, 0.55),
    xytext=(4.3, 0.55),
    arrowprops=dict(arrowstyle="->", color=COLORS["neutral"], lw=1.5),
)
ax.text(
    3.75, 0.45, "feature lookback", ha="center", va="center", fontsize=8, color=COLORS["neutral"]
)
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
ax.set_title("(b) Feature Buffer (Embargo)")
ax.legend(
    handles=[
        Patch(facecolor=VAL_C, label="Validation"),
        Patch(facecolor=BUFFER_C, hatch="\\\\", label="Buffer"),
        Patch(facecolor=TRAIN_C, label="Train"),
    ],
    fontsize=7,
    loc="upper right",
)

show_with_alt(
    fig,
    "Two single-bar schematics side by side. Panel (a) runs slate training, then a "
    "forward-hatched buffer, then amber validation, with an arrow pointing right from "
    "the training block labelled label horizon. Panel (b) reverses the order: amber "
    "validation, a back-hatched buffer, then slate training, with an arrow pointing "
    "left from the training block labelled feature lookback.",
)

# %% [markdown]
# **（a）** 在滚动前推验证中，训练集位于验证集之前。标签缓冲区会移除标签期限延伸至验证期内的训练样本。
#
# **（b）** 在 CPCV 中，训练区块可能位于验证区块之后。特征缓冲区会移除其回溯特征使用了验证集数据的训练样本。

# %% [markdown]
# ---
#
# <a id="7-calendar-aware-cross-validation"></a>
#
# ## 7. 考虑日历的交叉验证
#
# 有一个**关键细节**：金融市场并非每个自然日都开市。NYSE 每年约有 252 个交易日，而非 365 天。为月度未来
# 收益指定 21 天标签期限时，指的是**21 个交易日**。

# %% [markdown]
# <a id="the-problem-naive-calendar-day-purging"></a>
#
# ### 问题：简单按自然日清除
#
# 2024 年 1 月有 31 个自然日，但只有 21 个 NYSE 交易日。在 2 月 1 日之前简单清除 21 个自然日
# （1 月 11 日至 31 日），只会移除 14 个交易日，因此还会留下 7 个交易日的泄漏。

# %%
fig, ax = plt.subplots(figsize=(12, 4))

jan_dates = pd.date_range("2024-01-01", "2024-01-31", freq="D")
holidays = pd.to_datetime(["2024-01-01", "2024-01-15"])  # 元旦、马丁·路德·金纪念日

for i, d in enumerate(jan_dates):
    is_weekend = d.dayofweek >= 5
    is_holiday = d in holidays
    is_non_trading = is_weekend or is_holiday

    color = BUFFER_C if is_non_trading else "white"
    edge = BUFFER_EDGE if is_non_trading else COLORS["silver_muted"]
    rect = Rectangle((i, 0), 0.9, 0.9, facecolor=color, edgecolor=edge, linewidth=0.5)
    ax.add_patch(rect)
    ax.text(i + 0.45, 0.45, str(d.day), ha="center", va="center", fontsize=7)

# 简单清除的范围（1 月 11 日至 31 日，即 2 月 1 日前的 21 个自然日）
for i in range(10, 31):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor=VAL_C,
        edgecolor=VAL_EDGE,
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

# 需要额外清除的范围（1 月 2 日至 10 日）
for i in range(1, 10):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor=TRAIN_C,
        edgecolor=TRAIN_EDGE,
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

ax.text(
    15.5,
    1.4,
    "Naive: 21 calendar days is only 14 trading days",
    ha="center",
    fontsize=9,
    fontweight="bold",
)
ax.text(5, -1.2, "Correct: extend the purge to\n21 trading days", ha="center", fontsize=8)

ax.set_xlim(-0.5, 31.5)
ax.set_ylim(-1.6, 1.9)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("January 2024: Naive vs Trading-Day-Aware Purging", pad=14)
ax.legend(
    handles=[
        Rectangle((0, 0), 1, 1, facecolor=VAL_C, edgecolor=VAL_EDGE, label="Naive purge only"),
        Rectangle(
            (0, 0), 1, 1, facecolor=TRAIN_C, edgecolor=TRAIN_EDGE, label="Additional correct purge"
        ),
        Rectangle((0, 0), 1, 1, facecolor=BUFFER_C, edgecolor=BUFFER_EDGE, label="Non-trading day"),
    ],
    loc="lower right",
    bbox_to_anchor=(1.0, -0.05),
    fontsize=7,
    ncol=3,
)
show_with_alt(
    fig,
    "A single row of 31 numbered squares for the days of January 2024. The squares a "
    "naive calendar-day purge would remove are filled amber and run from the 11th to "
    "the end of the month; the earlier squares it would miss are filled slate and run "
    "from the 2nd to the 10th. The 1st is left pale because it is a holiday, and "
    "weekends and holidays inside a filled group show as a darker shade of that "
    "group's colour. The two groups are annotated above and below the row.",
)

# %% [markdown]
# **规则**：清除间隔始终按**交易日**而非自然日计数。为 `WalkForwardCV` 提供 `calendar` 参数后，
# 它会自动处理这一点。

# %% [markdown]
# <a id="calendar-aware-splits-in-practice"></a>
#
# ### 实际应用中的日历感知拆分
#
# 传入 `calendar='XNYS'` 后，`WalkForwardCV` 会按 NYSE 交易日计算标签缓冲区，并跳过周末和节假日。

# %%
# 日历感知拆分：21 个交易日的标签缓冲区
cv_nyse = WalkForwardCV(
    n_splits=3, test_size=252, expanding=True, label_horizon=21, calendar="XNYS"
)
splits_nyse = list(cv_nyse.split(df_dates))

print("Walk-forward with 21 trading-day label buffer (NYSE calendar):\n")
for i, (tr, va) in enumerate(splits_nyse):
    # va[0] - tr[-1] 是*索引*差：两个区块之间清除 21 个交易日后，索引相差 22。此处报告实际留出的交易日数，
    # 这正是 `label_horizon=21` 所要求的数量。
    purged_sessions = va[0] - tr[-1] - 1
    train_end_date = dates[tr[-1]]
    val_start_date = dates[va[0]]
    gap_calendar = (val_start_date - train_end_date).days
    print(f"  Fold {i + 1}: train ends {train_end_date.date()}, val starts {val_start_date.date()}")
    print(f"          purged = {purged_sessions} trading sessions ({gap_calendar} calendar days)")

# %% [markdown]
# 每一折会留出 21 个交易日，即标签期限；计入周末和节假日后，这 21 个交易日约跨越 30 个自然日。如果简单
# 清除 21 个*自然日*（例如 2024 年 1 月 11 日至 31 日），就只会移除 14 个交易日，并留下 7 天的标签泄漏。
# `calendar='XNYS'` 参数确保缓冲区按交易日计数。
#
# 这里有一点容易误读的计算细节：训练集最后一行与验证集第一行之间的*索引*距离是 22，而不是 21。清除
# 21 个交易日后，中间会留下 21 行，因此两端索引相差 22。缓冲区长度是 21；把 22 当成缓冲区长度，就是
# 一个容易被误引的差一错误。

# %% [markdown]
# ---
#
# <a id="8-nested-walk-forward"></a>
#
# ## 8. 嵌套滚动前推验证
#
# 标准滚动前推交叉验证会在一个验证期（例如 2019–2023）上调优超参数，然后在留出集（2024–2025）上测试
# 一次。到 2025 年时，这些超参数可能已经过时。
#
# **嵌套滚动前推验证**会增加一个**外层循环**，逐步向前滚动测试窗口，并在每一步重新调优超参数。
#
# - **内层循环**：滚动前推交叉验证选择超参数 $\lambda^*$。
# - **外层循环**：推进测试窗口，并重新运行内层循环。
#
# 这样会产生**多个测试点**，每个测试点都使用重新调优的超参数，从而反映调参效果随时间变化的不稳定性。

# %%
# 两个外层折：在 2024 年测试（使用 2019–2023 年调参），在 2025 年测试（使用 2020–2024 年调参）
nested_folds = []

for fold in range(5):
    val_year = 2019 + fold
    nested_folds.append(
        {
            "Outer": 1,
            "Inner Fold": fold + 1,
            "Train": f"2014–{val_year - 1}",
            "Validation": str(val_year),
            "Test": 2024,
        }
    )

for fold in range(5):
    val_year = 2020 + fold
    nested_folds.append(
        {
            "Outer": 2,
            "Inner Fold": fold + 1,
            "Train": f"2014–{val_year - 1}",
            "Validation": str(val_year),
            "Test": 2025,
        }
    )

pd.DataFrame(nested_folds)

# %% [markdown]
# <a id="nested-walk-forward-timeline"></a>
#
# ### 嵌套滚动前推时间线
#
# 每个外层折都会完整运行一次内层滚动前推交叉验证，以选择 $\lambda^*$，然后在对应的测试年份评估。

# %%
fig, ax = plt.subplots(figsize=(13, 4.5))

outer_folds = [
    {"test_year": 2024, "val_years": list(range(2019, 2024))},
    {"test_year": 2025, "val_years": list(range(2020, 2025))},
]

y = 0
outer_boundaries = []
for oi, outer in enumerate(outer_folds):
    # 内层折
    for fi, val_yr in enumerate(outer["val_years"]):
        y += 1
        train_s = pd.Timestamp("2014-01-02", tz="UTC")
        train_e = pd.Timestamp(f"{val_yr - 1}-12-31", tz="UTC")
        val_s = pd.Timestamp(f"{val_yr}-01-02", tz="UTC")
        val_e = pd.Timestamp(f"{val_yr}-12-31", tz="UTC")

        ax.barh(y, train_e - train_s, left=train_s, height=0.5, color=TRAIN_C, edgecolor=TRAIN_EDGE)
        ax.barh(y, val_e - val_s, left=val_s, height=0.5, color=VAL_C, edgecolor=VAL_EDGE)

    # 测试条（在图中横跨所有内层折）
    test_s = pd.Timestamp(f"{outer['test_year']}-01-02", tz="UTC")
    test_e = pd.Timestamp(f"{outer['test_year']}-12-31", tz="UTC")
    y_mid = y - len(outer["val_years"]) / 2 + 0.5
    ax.barh(
        y_mid,
        test_e - test_s,
        left=test_s,
        height=len(outer["val_years"]) * 0.55,
        color=COLORS["neutral"],
        edgecolor=COLORS["blue"],
        alpha=0.3,
    )
    ax.text(
        test_s + (test_e - test_s) / 2,
        y_mid,
        f"Test {outer['test_year']}",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=COLORS["blue"],
    )

    # 外层折组标签（位于训练条左侧）
    ax.text(
        pd.Timestamp("2013-04-01", tz="UTC"),
        y_mid,
        f"Outer\nfold {oi + 1}",
        ha="right",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLORS["neutral"],
    )

    outer_boundaries.append(y + 0.5)
    # 外层折之间的分隔线
    if oi < len(outer_folds) - 1:
        y += 1.0

# 绘制外层折之间的水平分隔线
for boundary in outer_boundaries[:-1]:
    ax.axhline(boundary + 0.5, color=COLORS["neutral"], linestyle="--", linewidth=0.8, alpha=0.7)

ax.set_yticks([])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.set_title("Nested Walk-Forward: 2 Outer Folds × 5 Inner Folds")
ax.legend(
    handles=[
        Patch(facecolor=TRAIN_C, label="Train (inner)"),
        Patch(facecolor=VAL_C, label="Validation (inner)"),
        Patch(facecolor=COLORS["neutral"], alpha=0.3, label="Test (outer)"),
    ],
    loc="lower left",
    bbox_to_anchor=(0.0, -0.22),
    ncol=3,
    frameon=True,
    facecolor="white",
    framealpha=0.9,
    edgecolor=COLORS["silver_muted"],
)
show_with_alt(
    fig,
    "Ten horizontal bars on a calendar axis running from 2014 to 2026, in two groups "
    "of five separated by a dashed divider and labelled Outer fold 1 and Outer fold 2. "
    "Each bar is a slate training span starting at the left edge, followed by a "
    "one-year amber validation span that steps back a year with each bar down the "
    "group, so the top bar in each group is the longest. To the right of each group, "
    "past the end of its longest bar, a translucent grey block one year wide and as "
    "tall as three of the five bars marks that outer fold's test year.",
)

# %% [markdown]
# 每个外层折都会使用刚选出的 $\lambda^*$ 生成测试预测。如果 $\lambda^*_1 \neq \lambda^*_2$，说明
# 所选超参数在两个调参时期之间不稳定；不能仅凭其中一个时期的结果，就把单个调优值带入生产环境。

# %% [markdown]
# ---
#
# <a id="9-combinatorial-purged-cv-cpcv"></a>
#
# ## 9. 组合式清除交叉验证（CPCV）
#
# 滚动前推交叉验证会生成**一条回测路径**，即一串样本外预测。单条路径可能只是运气使然。
#
# **CPCV** 将时间划分为 $N$ 个连续区块，留出其中 $k$ 个区块用于验证，在其余 $N - k$ 个区块上训练
# （并在边界处进行清除），然后遍历全部 $\binom{N}{k}$ 种组合。之后将验证预测组装为**多条完整回测路径**，
# 每条路径都恰好覆盖每个时间区块一次。
#
# 每条路径都是一份完整的样本外回测——每个区块对应一个预测。这些预测来自不同拆分，因此任何区块的预测都不
# 依赖该区块自身的训练数据。

# %%
N, K = 6, 2
n_splits = comb(N, K)  # C(6,2) = 15
n_paths = (K * n_splits) // N  # = 5

print(f"N={N} blocks, k={K} held out → {n_splits} splits, {n_paths} backtest paths")

# %% [markdown]
# 下图展示了每种拆分中各区块的归属：y 轴表示拆分，x 轴表示样本索引。这里不会将数值映射到颜色上，因为
# 拆分本身没有数值；它只是一个分区，唯一包含的信息是每个样本属于哪个区块。

# %%
set_global_seeds(SEED)
X_viz = np.random.randn(N_VIZ, 5)

cv_cpcv = CombinatorialCV(n_groups=6, n_test_groups=2, label_horizon=5, embargo_size=2)
splits_cpcv = list(cv_cpcv.split(X_viz))

# 0 = 已清除或已隔离，1 = 训练，2 = 验证
occupancy = np.zeros((len(splits_cpcv), N_VIZ))
for r, (train_idx, val_idx) in enumerate(splits_cpcv):
    occupancy[r, train_idx] = 1
    occupancy[r, val_idx] = 2

fig = go.Figure(
    go.Heatmap(
        z=occupancy,
        x=np.arange(N_VIZ),
        y=[f"Split {i + 1}" for i in range(len(splits_cpcv))],
        colorscale=[
            [0.0, COLORS["neutral"]],
            [0.33, COLORS["neutral"]],
            [0.34, COLORS["slate"]],
            [0.66, COLORS["slate"]],
            [0.67, COLORS["amber"]],
            [1.0, COLORS["amber"]],
        ],
        zmin=0,
        zmax=2,
        showscale=False,
        hovertemplate="Sample %{x}<br>%{y}<extra></extra>",
    )
)
fig.update_layout(
    title="Training, validation and buffer samples in each CPCV split",
    xaxis_title="Sample index",
    height=460,
    width=900,
    yaxis=dict(autorange="reversed"),
)
show_plotly_with_alt(
    fig,
    "A heatmap with fifteen rows, one per CPCV split, and the sample index across the "
    "columns. Each cell is slate for training, amber for validation, or grey for a "
    "purged or embargoed sample; the grey cells are a few columns wide at each block "
    "boundary and are not separable from their neighbours at this size. Each row holds "
    "out two of the six blocks, which read as two amber bands where the two blocks are "
    "apart and as one wide band where they are adjacent, and no two rows hold out the "
    "same pair.",
)

# %% [markdown]
# 琥珀色表示验证集，石板色表示训练集。清除或隔离的样本显示为灰色，但在当前比例下，区块边界处的缓冲区只有
# 几个像素宽——每个包含 84 个样本的区块边界共设置 5 + 2 个缓冲样本——因此下方会直接打印数量，而不是只
# 凭肉眼判断。沿着琥珀色位置查看：没有两种拆分验证相同的区块组合，这就是此处“组合式”的含义。
#
# <a id="assembling-the-paths"></a>
#
# ### 组装回测路径
#
# 本节要说明的是，$C(6,2) = 15$ 种拆分会产生 **5** 条回测路径。与其直接给出结论，不如展示推导过程。
# 一条*路径*由若干拆分组成，这些拆分的验证区块合在一起恰好覆盖整个时间线一次；因此，每条路径需要 $6/2 = 3$
# 种拆分，因此有 $15/3 = 5$ 条路径。每个区块会在 $C(5,1) = 5$ 种不同拆分中作为验证集，每条路径中
# 恰好一次。
#
# 构造路径时使用赛程编排中的循环配对法：固定一个区块，轮换其余区块，再读取配对结果。

# %%
# 将 6 个区块通过循环 1-因子分解为 5 条路径，每条路径包含 3 对互不重叠的区块
blocks = list(range(N))
fixed, rotating = blocks[0], blocks[1:]
paths = []
for round_i in range(N - 1):
    order = rotating[round_i:] + rotating[:round_i]
    pairs = [(fixed, order[0])]
    pairs += [(order[j], order[len(order) - j]) for j in range(1, N // 2)]
    paths.append(sorted(tuple(sorted(pr)) for pr in pairs))

# 将每种拆分映射到它所验证的区块组合，以便按拆分为路径命名
block_bounds = np.array_split(np.arange(N_VIZ), N)
split_pair = {}
for r, (_, val_idx) in enumerate(splits_cpcv):
    val_blocks = tuple(
        sorted({b for b, idx in enumerate(block_bounds) if len(np.intersect1d(idx, val_idx))})
    )
    split_pair[r] = val_blocks

n_purged = (occupancy == 0).sum(axis=1)
print(
    f"Purged/embargoed per split: {n_purged.min()} to {n_purged.max()} samples "
    f"of {N_VIZ} (median {int(np.median(n_purged))})"
)
print(f"{len(splits_cpcv)} splits, each validating {K} of {N} blocks")
print(f"Each block is validated {sum(1 for v in split_pair.values() if 0 in v)} times")
print(f"\nPaths (each tiles all {N} blocks exactly once):\n")
for i, pth in enumerate(paths):
    members = [str(r + 1) for pr in pth for r, v in split_pair.items() if v == pr]
    covered = sorted(b for pr in pth for b in pr)
    print(f"  Path {i + 1}: validation pairs {pth} -> blocks {covered}, splits {members}")
print(f"\n{len(paths)} paths, as C(N,k)*k/N = {n_splits}*{K}/{N} = {n_paths} predicts")

# %% [markdown]
# 灰色区域表示在区块边界处由标签缓冲区（清除）和特征缓冲区（隔离）移除的样本。在 $N=6$、$k=2$ 时，
# 15 种拆分会生成 5 条相互独立的回测路径。
#
# 如果所有路径的夏普比率都相近，说明结果较稳健；如果差异很大，则说明结果依赖路径（可能过拟合）。Bailey 等
# （2014）将其形式化为**回测过拟合概率（PBO）**，即样本内排名未能在样本外保持的路径所占比例。第 17 章
# 汇总完整回测结果时会再次讨论 PBO。

# %% [markdown]
# ---
#
# <a id="10-putting-it-together"></a>
#
# ## 10. 整合流程
#
# <a id="cv-method-comparison"></a>
#
# ### 交叉验证方法比较
#
# | 方法 | 路径数 | 标签缓冲区 | 特征缓冲区 | 适用场景 |
# |---|---|---|---|---|
# | 滚动前推 | 1 | 是 | 否（训练早于验证） | 标准评估 |
# | 嵌套滚动前推 | 每个测试年份 1 条 | 是 | 否 | 多年测试并重新调参 |
# | CPCV | 多条 | 是 | 是 | 稳健性检验（第 17 章） |

# %% [markdown]
# <a id="from-config-to-protocol"></a>
#
# ### 从配置到验证方案
#
# `WalkForwardConfig` 用一个对象编码所有交叉验证设计决策。每个案例研究都会在
# `config/setup.yaml` 中保存这些约定，后续 Notebook 通过 `get_cv_config()` 加载配置。

# %%
config = WalkForwardConfig(
    n_splits=5,
    test_size=252,
    train_size=1260,
    label_horizon=21,
    fold_direction="forward",
    calendar_id="NYSE",
)

config_table = pd.DataFrame(
    {
        "Parameter": list(config.model_dump().keys()),
        "Value": [str(v) for v in config.model_dump().values()],
    }
)
config_table

# %% [markdown]
# <a id="loading-a-case-study-protocol"></a>
#
# ### 加载案例研究验证方案
#
# 每个案例研究都会将交叉验证方案保存在 `case_studies/{id}/config/setup.yaml` 中。`get_cv_config()` 函数会将
# 配置加载为 `WalkForwardConfig`。

# %%
etf_config = get_cv_config("etfs")

print("ETF case study CV protocol:")
for k, v in etf_config.model_dump().items():
    print(f"  {k}: {v}")

# %% [markdown]
# 该方案指定 8 个滚动前推拆分，训练窗口为 10 年滚动窗口，测试窗口为 1 年，并设置 21 个交易日的标签缓冲区
# （与 1 个月未来收益标签期限一致）。留出期（2024–2025）会单独保留，用于最终确认。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="decision-time-admissibility"></a>
#
# ### 决策时点可用性
# - 核心约束：只有在决策时点 $t$ 已可用的信息，才能用于训练时点 $t$ 的预测模型。
# - 五种泄漏途径：标签、标准化、阈值、幸存者偏差和时点信息。
#
# <a id="walk-forward-cv"></a>
#
# ### 滚动前推交叉验证
# - 训练集始终位于验证集之前（遵守时间顺序）。
# - 扩展窗口（使用全部历史）与滚动窗口（固定窗口）的选择取决于对市场状态的判断。
#
# <a id="label-buffer-purging"></a>
#
# ### 标签缓冲区（清除）
# - 前视标签可能将验证集信息泄漏到训练集中。
# - 移除距验证集起点不超过一个标签期限的训练样本。
# - 使用正确的市场日历，按**交易日**计数。
#
# <a id="feature-buffer-embargo"></a>
#
# ### 特征缓冲区（隔离）
# - 回溯特征可能将验证集信息泄漏到训练集中。
# - 在 CPCV 或 K 折交叉验证中，训练集可能位于验证集之后，因此需要设置特征缓冲区。
# - 纯滚动前推验证中的特征缓冲区为零（训练集始终位于验证集之前）。
#
# <a id="nested-walk-forward"></a>
#
# ### 嵌套滚动前推验证
# - 外层循环推进测试窗口；内层循环重新调优超参数。
# - 用于观察调参结果是否稳定——$\lambda^*$ 应在不同时间段保持稳定。
#
# <a id="combinatorial-purged-cv"></a>
#
# ### 组合式清除交叉验证
# - 对同一数据生成多条回测路径，以检验结果稳健性。
# - 与回测过拟合概率有关（Bailey 等，2014）。
# - 第 17 章将对此作完整讨论。
#
# **下一步**：参见 `case_studies/*/01_feasibility_analysis.py`，了解如何将这些概念应用于实际交易策略。
