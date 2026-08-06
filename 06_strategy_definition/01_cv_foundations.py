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
# # 金融机器学习中的交叉验证
#
# **ML4T 第三版 - 第 6 章：策略定义**
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 从一阶原理出发，构建适用于时间序列的交叉验证方法：
#
# 1. **决策时点可用性**：最核心的设计约束
# 2. **数据集的三种角色**：训练集、验证集与留出测试集
# 3. **K-fold CV**：为什么随机打乱不适用于时间序列
# 4. **Walk-forward CV**：扩展窗口与滚动窗口
# 5. **Label buffer（purging）**：防止前瞻标签泄漏
# 6. **Feature buffer（embargo）**：防止回看特征泄漏
# 7. **日历感知 CV**：交易日与自然日的区别
# 8. **Nested walk-forward**：跨多个测试年度重新调参
# 9. **Combinatorial purged CV（CPCV）**：生成多条回测路径
# 10. **整合应用**：从配置到评估协议
#
# **对应正文**：第 6.5 节（时间序列评估协议）
#
# **参考文献**：
# - López de Prado (2018). *Advances in Financial Machine Learning*, Ch. 7
# - Bailey, Borwein, López de Prado, and Zhu (2014). "The Probability of Backtest Overfitting"

# %%
"""第 6 章交叉验证基础。"""

import warnings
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

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
N_VIZ = 504
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# ---
#
# ## 数据准备
#
# 下文统一使用 2014-2025 年共 12 年的 NYSE 交易时段。

# %%
nyse = xcals.get_calendar("XNYS")
sessions = nyse.sessions_in_range("2014-01-01", "2025-12-31")
dates = pd.DatetimeIndex(sessions, tz="UTC")
df_dates = pd.DataFrame({"idx": np.arange(len(dates))}, index=dates)

print(f"NYSE sessions 2014–2025: {len(dates):,}")


# %% [markdown]
# ### 可视化辅助函数


# %%
def plot_splits(splits, dates, *, title="", figsize=(12, 3.5)):
    """按真实日期将 walk-forward 切分绘制为水平条形图。"""
    n_folds = len(splits)
    fig, ax = plt.subplots(figsize=figsize)

    for i, (tr, va) in enumerate(splits):
        y = n_folds - i
        tr_start, tr_end = dates[tr[0]], dates[tr[-1]]
        va_start, va_end = dates[va[0]], dates[va[-1]]

        # 检测 purge gap（训练集末端与验证集起点之间相隔不止一个索引）
        gap = va[0] - tr[-1]

        ax.barh(y, tr_end - tr_start, left=tr_start, height=0.6, color="0.75", edgecolor="0.5")
        ax.barh(y, va_end - va_start, left=va_start, height=0.6, color="0.35", edgecolor="0.2")

        if gap > 2:
            ax.barh(
                y,
                va_start - tr_end,
                left=tr_end,
                height=0.6,
                color="0.9",
                edgecolor="0.7",
                hatch="//",
                linewidth=0.5,
            )

    ax.set_yticks(range(1, n_folds + 1))
    ax.set_yticklabels([f"Fold {n_folds - i}" for i in range(n_folds)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.set_title(title)

    handles = [
        Patch(facecolor="0.75", label="Training"),
        Patch(facecolor="0.35", label="Validation"),
    ]
    if any(va[0] - tr[-1] > 2 for tr, va in splits):
        handles.insert(1, Patch(facecolor="0.9", edgecolor="0.7", hatch="//", label="Label buffer"))
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    return fig


# %% [markdown]
# ---
#
# ## 1. 决策时点可用性
#
# 设计任何 CV 方案时都要先回答一个核心问题：
#
# > **在决策时点 $t$，哪些带标签样本当时确实已经可用？**
#
# 如果样本的标签、特征或筛选标准依赖时点 $t$ 尚不可得的信息，就必须将其排除在训练集之外。
# 第 6.5 节列出未来信息泄漏到历史决策中的五条渠道：
#
# | 泄漏渠道 | 示例 | 防范方法 |
# |---|---|---|
# | **标签泄漏** | 21 日前瞻收益与验证期重叠 | Label buffer（purging） |
# | **标准化泄漏** | 使用全样本均值和标准差计算 Z-score | 扩展窗口变换 |
# | **阈值泄漏** | 按全样本分位数生成标签 | 滚动分位数阈值 |
# | **幸存者偏差** | 只使用最终存续的公司训练 | 每期重新确定 universe |
# | **时点数据泄漏** | 使用决策后才公布的基本面数据 | 采用保守的发布时间滞后 |
#
# 本 notebook 的 CV 方案具体处理第一类风险，即通过 **label buffer** 防止标签泄漏；
# 同时会指出其余风险可能出现的位置。

# %% [markdown]
# ---
#
# ## 2. 数据集的三种角色
#
# 开始实验前，应先把数据划分为三个互不重叠的集合：
#
# | 数据集 | 作用 | 使用阶段 |
# |---|---|---|
# | **训练集** | 拟合模型参数 | 训练阶段 |
# | **验证集** | 选择超参数、比较模型 | 研发阶段 |
# | **留出测试集** | 最终无偏表现估计 | 全部研发结束后使用一次 |
#
# **留出测试集从一开始就应封存**。任何研发决策一旦使用该数据，最终估计便会受到污染。

# %%
# 划分方案：训练 5 年 | 验证 5 年 | 留出测试 2 年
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
# **规则**：绝不使用留出测试集进行模型选择、超参数调优或其他研发决策。

# %% [markdown]
# ---
#
# ## 3. K-Fold 交叉验证
#
# 标准 k-fold CV 会随机打乱样本，并轮换留出的 fold。该方法适用于 i.i.d. 数据，
# 但会**破坏时间序列结构**：模型会用未来数据训练，再预测过去。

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
        color = "0.3" if colors[i] == 1 else "0.8"
        ax.bar(i, 1, width=1, color=color, edgecolor="none")

    ax.set_ylabel(f"Fold {fold_idx + 1}", rotation=0, labelpad=30, va="center")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(-0.5, n_samples - 0.5)

axes[-1].set_xlabel("Sample Index (Time)")
axes[0].set_title("K-Fold CV: Random Train/Validation Distribution")
axes[0].legend(
    handles=[Patch(facecolor="0.8", label="Training"), Patch(facecolor="0.3", label="Validation")],
    loc="upper right",
    fontsize=8,
)
fig.tight_layout()
fig.show()

# %% [markdown]
# 在 Fold 1 中，模型使用未来样本（索引 80-100）训练，再预测过去，
# 因而违反决策时点可用性原则。

# %% [markdown]
# ---
#
# ## 4. Walk-Forward 交叉验证
#
# **Walk-forward CV** 保持时间顺序：训练期始终位于验证期**之前**。
# 常用形式有**扩展窗口**和**滚动窗口**两种。
#
# 这里使用 `ml4t.diagnostic.splitters` 中的 `WalkForwardCV`，
# 按 NYSE 交易时段生成实际 folds。

# %% [markdown]
# ### 扩展窗口
#
# 训练集随 fold 逐步扩大，始终使用当时全部可用历史。

# %%
cv_exp = WalkForwardCV(n_splits=5, test_size=252, expanding=True)
splits_exp = list(cv_exp.split(df_dates))

fig = plot_splits(splits_exp, dates, title="Expanding Window Walk-Forward CV")
fig.show()

# %% [markdown]
# **优点**：充分使用全部历史数据。**缺点**：各 fold 的训练集规模不同，
# 可能影响模型行为。

# %% [markdown]
# ### 滚动窗口
#
# 训练窗口长度固定；窗口向前推进时，最早的数据随之退出。

# %%
cv_roll = WalkForwardCV(n_splits=5, test_size=252, train_size=1260, expanding=False)
splits_roll = list(cv_roll.split(df_dates))

fig = plot_splits(splits_roll, dates, title="Rolling Window Walk-Forward CV")
fig.show()

# %% [markdown]
# **优点**：训练集规模一致，陈旧数据不会持续影响模型。
# **缺点**：会丢弃历史样本。如果早期数据仍有代表性，应采用扩展窗口；
# 如果认为市场 regime 会变化，则更适合滚动窗口。

# %% [markdown]
# ---
#
# ## 5. 标签缓冲区（Label Buffer / Purging）
#
# Walk-forward CV 虽然保持了时间顺序，但还存在一个更隐蔽的问题：
# **标签需要经过一段时间才能完全实现**。时点 $t$ 的 21 日前瞻收益标签会使用
# $t$ 至 $t+21$ 的价格。如果验证期从 $t+10$ 开始，该训练标签实际已经使用了
# 验证期内 11 天的价格。
#
# 这就是**标签泄漏**，也是最常见的前视偏差形式。

# %% [markdown]
# ### 标签重叠问题的可视化

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=[52],
        y=[0.5],
        mode="markers",
        marker=dict(size=20, color="steelblue"),
        name="Training sample",
    )
)
fig.add_trace(
    go.Scatter(
        x=[52, 57],
        y=[0.4, 0.4],
        mode="lines+markers",
        line=dict(color="steelblue", width=3),
        marker=dict(size=10),
        name="Label horizon (5 days)",
    )
)
fig.add_vrect(x0=53, x1=60, fillcolor="coral", opacity=0.2, line_width=0)
fig.add_annotation(x=56.5, y=0.7, text="Validation Set", showarrow=False, font=dict(size=12))

fig.add_vrect(x0=53, x1=55, fillcolor="yellow", opacity=0.5, line_width=0)
fig.add_annotation(
    x=54,
    y=0.25,
    text="LEAKAGE!",
    showarrow=False,
    font=dict(color="red", size=16, family="Arial Black"),
)

fig.update_layout(
    title="Label Overlap Creates Information Leakage",
    xaxis_title="Day",
    yaxis_visible=False,
    template="plotly_white",
    height=300,
    showlegend=True,
)
fig.show()

# %% [markdown]
# ### 解决办法：标签缓冲区（Label Buffer / Purge Gap）
#
# 设标签期限为 $h$，训练期至少应在验证期开始前 $h$ 个样本处结束。
# López de Prado（2018）将这一处理称为 **purging**。
#
# $$\text{Training End} \leq \text{Validation Start} - h$$

# %%
fig = go.Figure()

fig.add_vrect(x0=30, x1=47, fillcolor="steelblue", opacity=0.3, line_width=0)
fig.add_annotation(
    x=38.5, y=0.8, text="Training", showarrow=False, font=dict(size=12, color="steelblue")
)

fig.add_vrect(x0=48, x1=52, fillcolor="gray", opacity=0.2, line_width=0)
fig.add_annotation(
    x=50, y=0.5, text="Label Buffer\n(5 days)", showarrow=False, font=dict(size=10, color="gray")
)

fig.add_vrect(x0=53, x1=70, fillcolor="coral", opacity=0.3, line_width=0)
fig.add_annotation(
    x=61.5, y=0.8, text="Validation", showarrow=False, font=dict(size=12, color="coral")
)

fig.add_trace(
    go.Scatter(
        x=[47],
        y=[0.3],
        mode="markers+text",
        marker=dict(size=15, color="steelblue"),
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
        line=dict(color="steelblue", width=2, dash="dot"),
        marker=dict(size=8),
        name="Label (safe)",
    )
)

fig.update_layout(
    title="Label Buffer Prevents Leakage",
    xaxis_title="Day",
    yaxis_visible=False,
    template="plotly_white",
    height=300,
    showlegend=True,
)
fig.show()

# %% [markdown]
# ### 带标签缓冲区的 Walk-Forward CV
#
# `WalkForwardCV` 通过 `label_horizon` 参数实现 label buffer。
# 设置 `calendar='XNYS'` 后，间隔按 **NYSE 交易日**计算。

# %%
# 扩展窗口，设置 21 日 label buffer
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
fig.show()

# %%
# 滚动窗口，设置 21 日 label buffer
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
fig.show()

# %% [markdown]
# 阴影区域为 **label buffer gap**：这 21 个 NYSE 交易日内的训练标签会与验证期重叠。
# 这些样本既不进入训练集，也不用于验证，而是直接剔除。

# %% [markdown]
# ---
#
# ## 6. 特征缓冲区（Feature Buffer / Embargo）
#
# Label buffer 用来防止**前瞻**泄漏，即训练标签使用验证期信息。
# 另一条泄漏渠道来自**回看型特征**：特征计算使用了验证期数据，
# 随后又进入训练集。
#
# 这个问题在 **CPCV** 和 **k-fold** 方案中尤为重要，因为按日历顺序看，
# 训练区块可能位于验证区块*之后*。例如，验证区块之后首个训练样本的 60 日滚动特征，
# 会使用验证期内 60 天的价格。
#
# López de Prado（2018）将这一处理称为 **embargo**。
#
# | Buffer | 信息方向 | 防范对象 | 适用场景 |
# |---|---|---|---|
# | **Label buffer**（purge） | 前瞻 | 训练标签使用验证期信息 | 始终适用 |
# | **Feature buffer**（embargo） | 回看 | 训练特征使用验证期数据 | CPCV、k-fold |
#
# 在纯 walk-forward CV 中，训练期始终位于验证期之前，因此不存在验证区块之后的训练样本，
# feature buffer 可以设为**零**。

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))

# 面板 (a)：Label buffer，处理前瞻泄漏
ax = axes[0]
ax.barh(1, 5, left=0, height=0.6, color="0.75", edgecolor="0.5")
ax.barh(1, 1.5, left=5, height=0.6, color="0.9", edgecolor="0.7", hatch="//", linewidth=0.5)
ax.barh(1, 3, left=6.5, height=0.6, color="0.35", edgecolor="0.2")
ax.annotate(
    "", xy=(6.3, 0.55), xytext=(5.2, 0.55), arrowprops=dict(arrowstyle="->", color="0.4", lw=1.5)
)
ax.text(5.75, 0.45, "label horizon", ha="center", va="center", fontsize=8, color="0.4")
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
ax.set_title("(a) Label Buffer (Purge)")
ax.legend(
    handles=[
        Patch(facecolor="0.75", label="Train"),
        Patch(facecolor="0.9", hatch="//", label="Buffer"),
        Patch(facecolor="0.35", label="Validation"),
    ],
    fontsize=7,
    loc="upper right",
)

# 面板 (b)：Feature buffer，处理回看泄漏（CPCV 场景）
ax = axes[1]
ax.barh(1, 3, left=0, height=0.6, color="0.35", edgecolor="0.2")
ax.barh(1, 1.5, left=3, height=0.6, color="0.9", edgecolor="0.7", hatch="\\\\", linewidth=0.5)
ax.barh(1, 5, left=4.5, height=0.6, color="0.75", edgecolor="0.5")
ax.annotate(
    "", xy=(3.2, 0.55), xytext=(4.3, 0.55), arrowprops=dict(arrowstyle="->", color="0.4", lw=1.5)
)
ax.text(3.75, 0.45, "feature lookback", ha="center", va="center", fontsize=8, color="0.4")
ax.set_xlim(-0.5, 10)
ax.set_ylim(0.3, 1.7)
ax.set_yticks([])
ax.set_title("(b) Feature Buffer (Embargo)")
ax.legend(
    handles=[
        Patch(facecolor="0.35", label="Validation"),
        Patch(facecolor="0.9", hatch="\\\\", label="Buffer"),
        Patch(facecolor="0.75", label="Train"),
    ],
    fontsize=7,
    loc="upper right",
)

fig.tight_layout()
fig.show()

# %% [markdown]
# **(a)** 在 walk-forward 中，训练期位于验证期之前。Label buffer 会剔除
# 标签期限延伸到验证期内的训练样本。
#
# **(b)** 在 CPCV 中，训练区块可能位于验证区块之后。Feature buffer 会剔除
# 回看型特征使用了验证期数据的训练样本。

# %% [markdown]
# ---
#
# ## 7. 日历感知交叉验证
#
# 一个容易被忽略但非常关键的问题是：金融市场并非每个自然日都交易。
# NYSE 每年约有 252 个交易日，而不是 365 天。月度前瞻收益的标签期限设为 21 天时，
# 指的是 **21 个交易日**。

# %% [markdown]
# ### 问题：按自然日直接执行 Purging
#
# 2024 年 1 月有 31 个自然日，但只有 21 个 NYSE 交易日。
# 如果在 2 月 1 日前仅按 21 个自然日执行 purge，实际只会剔除 15 个交易日，
# 仍留下 6 个交易日的泄漏窗口。

# %%
fig, ax = plt.subplots(figsize=(12, 4))

jan_dates = pd.date_range("2024-01-01", "2024-01-31", freq="D")
holidays = pd.to_datetime(["2024-01-01", "2024-01-15"])  # 元旦、马丁·路德·金纪念日

for i, d in enumerate(jan_dates):
    is_weekend = d.dayofweek >= 5
    is_holiday = d in holidays
    is_non_trading = is_weekend or is_holiday

    color = "0.9" if is_non_trading else "white"
    edge = "0.7" if is_non_trading else "0.4"
    rect = Rectangle((i, 0), 0.9, 0.9, facecolor=color, edgecolor=edge, linewidth=0.5)
    ax.add_patch(rect)
    ax.text(i + 0.45, 0.45, str(d.day), ha="center", va="center", fontsize=7)

# 直接按自然日计算的 purge 区域（1 月 11-31 日，即 2 月 1 日前 21 个自然日）
for i in range(10, 31):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor="0.55",
        edgecolor="0.3",
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

# 正确方法还需额外剔除 1 月 2-10 日
for i in range(1, 10):
    rect = Rectangle(
        (i, 0),
        0.9,
        0.9,
        facecolor="0.8",
        edgecolor="0.5",
        linewidth=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax.add_patch(rect)

ax.text(
    15.5,
    1.4,
    "Naive: 21 calendar days (only 15 trading days!)",
    ha="center",
    fontsize=9,
    fontweight="bold",
)
ax.text(5, -1.2, "Correct: extend purge to get\n21 TRADING days", ha="center", fontsize=8)

ax.set_xlim(-0.5, 31.5)
ax.set_ylim(-1.6, 1.9)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("January 2024: Naive vs Trading-Day-Aware Purging", pad=14)
ax.legend(
    handles=[
        Rectangle((0, 0), 1, 1, facecolor="0.55", edgecolor="0.3", label="Naive purge only"),
        Rectangle((0, 0), 1, 1, facecolor="0.8", edgecolor="0.5", label="Additional correct purge"),
        Rectangle((0, 0), 1, 1, facecolor="0.9", edgecolor="0.7", label="Non-trading day"),
    ],
    loc="lower right",
    bbox_to_anchor=(1.0, -0.05),
    fontsize=7,
    ncol=3,
)
fig.show()

# %% [markdown]
# **规则**：purge gap 必须按**交易日**而非自然日计算。
# 为 `WalkForwardCV` 提供 `calendar` 参数后，程序会自动完成这一处理。

# %% [markdown]
# ### 日历感知切分的实际应用
#
# 传入 `calendar='XNYS'` 后，`WalkForwardCV` 会跳过周末和休市日，
# 按 NYSE 交易日计算 label buffer。

# %%
# 日历感知切分：21 个交易日的 label buffer
cv_nyse = WalkForwardCV(
    n_splits=3, test_size=252, expanding=True, label_horizon=21, calendar="XNYS"
)
splits_nyse = list(cv_nyse.split(df_dates))

print("Walk-forward with 21 trading-day label buffer (NYSE calendar):\n")
for i, (tr, va) in enumerate(splits_nyse):
    gap_sessions = va[0] - tr[-1]
    train_end_date = dates[tr[-1]]
    val_start_date = dates[va[0]]
    gap_calendar = (val_start_date - train_end_date).days
    print(f"  Fold {i + 1}: train ends {train_end_date.date()}, val starts {val_start_date.date()}")
    print(f"          gap = {gap_sessions} trading days ({gap_calendar} calendar days)")

# %% [markdown]
# 每个 fold 的 label buffer 跨越 22 个交易时段；计入周末和休市日后，
# 对应约 30 个自然日。若直接按 21 个*自然日*计算，只能剔除约 15 个交易日，
# 留下 6 个交易日的标签泄漏。`calendar='XNYS'` 可确保间隔按实际交易日计量。

# %% [markdown]
# ---
#
# ## 8. 嵌套 Walk-Forward
#
# 标准 walk-forward CV 在一个验证期（如 2019-2023 年）调优超参数，
# 随后在留出期（2024-2025 年）进行一次测试。到 2025 年时，
# 这组超参数可能已经失效。
#
# **Nested walk-forward** 增加一层向前滚动测试窗口的**外层循环**，
# 每次推进时都重新调优超参数。
#
# - **内层循环**：通过 walk-forward CV 选择超参数 $\lambda^*$
# - **外层循环**：向前推进测试窗口，并重新运行内层循环
#
# 由此可得到**多个测试时点**，每个时点都使用最新调优的超参数，
# 从而观察调参结果随时间变化的不稳定性。

# %%
# 两个外层 fold：2019-2023 年调参、2024 年测试；2020-2024 年调参、2025 年测试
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
# ### 嵌套 Walk-Forward 时间线
#
# 每个外层 fold 都先运行完整的内层 walk-forward CV 来选择
# $\lambda^*$，再在对应测试年度进行评估。

# %%
fig, ax = plt.subplots(figsize=(13, 4.5))

outer_folds = [
    {"test_year": 2024, "val_years": list(range(2019, 2024)), "color_test": "0.2"},
    {"test_year": 2025, "val_years": list(range(2020, 2025)), "color_test": "0.2"},
]

y = 0
outer_boundaries = []
for oi, outer in enumerate(outer_folds):
    # 内层 folds
    for fi, val_yr in enumerate(outer["val_years"]):
        y += 1
        train_s = pd.Timestamp("2014-01-02", tz="UTC")
        train_e = pd.Timestamp(f"{val_yr - 1}-12-31", tz="UTC")
        val_s = pd.Timestamp(f"{val_yr}-01-02", tz="UTC")
        val_e = pd.Timestamp(f"{val_yr}-12-31", tz="UTC")

        ax.barh(y, train_e - train_s, left=train_s, height=0.5, color="0.8", edgecolor="0.6")
        ax.barh(y, val_e - val_s, left=val_s, height=0.5, color="0.5", edgecolor="0.3")

    # 测试区间条（在图中覆盖全部内层 folds）
    test_s = pd.Timestamp(f"{outer['test_year']}-01-02", tz="UTC")
    test_e = pd.Timestamp(f"{outer['test_year']}-12-31", tz="UTC")
    y_mid = y - len(outer["val_years"]) / 2 + 0.5
    ax.barh(
        y_mid,
        test_e - test_s,
        left=test_s,
        height=len(outer["val_years"]) * 0.55,
        color="0.2",
        edgecolor="0.1",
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
        color="white",
    )

    # 外层 fold 分组标签（位于训练区间条左侧）
    ax.text(
        pd.Timestamp("2013-04-01", tz="UTC"),
        y_mid,
        f"Outer\nfold {oi + 1}",
        ha="right",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="0.3",
    )

    outer_boundaries.append(y + 0.5)
    # 外层 folds 之间的分隔
    if oi < len(outer_folds) - 1:
        y += 1.0

# 绘制外层 folds 之间的水平分隔线
for boundary in outer_boundaries[:-1]:
    ax.axhline(boundary + 0.5, color="0.5", linestyle="--", linewidth=0.8, alpha=0.7)

ax.set_yticks([])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.set_title("Nested Walk-Forward: 2 Outer Folds × 5 Inner Folds")
ax.legend(
    handles=[
        Patch(facecolor="0.8", label="Train (inner)"),
        Patch(facecolor="0.5", label="Validation (inner)"),
        Patch(facecolor="0.2", alpha=0.3, label="Test (outer)"),
    ],
    loc="upper left",
)
fig.tight_layout()
fig.show()

# %% [markdown]
# 每个外层 fold 都使用新选择的 $\lambda^*$ 生成测试预测。
# 如果 $\lambda^*_1 \neq \lambda^*_2$，说明超参数存在不稳定性，
# 实盘部署时应将其视为风险信号。

# %% [markdown]
# ---
#
# ## 9. 组合式净化交叉验证（Combinatorial Purged CV，CPCV）
#
# Walk-forward CV 只生成**一条回测路径**，即一组连续的样本外预测，
# 该路径的结果可能受到偶然性影响。
#
# **CPCV** 把时间划分为 $N$ 个连续区块，每次留出 $k$ 个区块用于验证，
# 使用其余 $N-k$ 个区块训练（并在边界执行 purging），遍历全部
# $\binom{N}{k}$ 种组合。随后把验证预测重新组合为**多条完整回测路径**，
# 每条路径都恰好覆盖每个时间区块一次。
#
# 每条路径都是完整的样本外回测，每个区块对应一个预测；预测来自不同切分，
# 因此任何区块的预测都不依赖以该区块自身为训练数据的模型。

# %%
N, K = 6, 2
n_splits = comb(N, K)  # C(6,2) = 15
n_paths = (K * n_splits) // N  # = 5

print(f"N={N} blocks, k={K} held out → {n_splits} splits, {n_paths} backtest paths")

# %%
# 可视化前 4 个 splits
set_global_seeds(SEED)
X_viz = np.random.randn(N_VIZ, 5)
y_viz = np.random.randn(N_VIZ)

cv_cpcv = CombinatorialCV(n_groups=6, n_test_groups=2, label_horizon=5, embargo_size=2)
splits_cpcv = list(cv_cpcv.split(X_viz))

fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.08)

for split_idx in range(min(4, len(splits_cpcv))):
    train_idx, val_idx = splits_cpcv[split_idx]
    split_type = np.zeros(N_VIZ)
    split_type[train_idx] = 1
    split_type[val_idx] = 2

    for stype, (color, label) in enumerate(
        [("gray", "Purged"), ("steelblue", "Training"), ("coral", "Validation")]
    ):
        mask = split_type == stype
        if np.any(mask):
            fig.add_trace(
                go.Scatter(
                    x=np.arange(N_VIZ)[mask],
                    y=y_viz[mask],
                    mode="markers",
                    marker=dict(color=color, size=6),
                    name=label if split_idx == 0 else None,
                    showlegend=(split_idx == 0),
                ),
                row=split_idx + 1,
                col=1,
            )
    fig.update_yaxes(title_text=f"Split {split_idx + 1}", row=split_idx + 1, col=1)

fig.update_layout(
    title=f"CPCV: First 4 of {n_splits} Splits (N={N}, k={K})",
    height=500,
    width=900,
    template="plotly_white",
    showlegend=True,
    margin=dict(l=80),
)
fig.update_xaxes(title_text="Sample Index", row=4, col=1)
fig.update_yaxes(title_standoff=8)
fig.show()

# %% [markdown]
# 灰色区域是在区块边界处由 label buffer（purge）和 feature buffer（embargo）
# 剔除的样本。当 $N=6$、$k=2$ 时，15 个 splits 可组成 5 条独立回测路径。
#
# 如果各路径的 Sharpe ratio 接近，说明结果较稳健；如果差异很大，
# 说明结果依赖特定路径，可能存在过拟合。Bailey 等（2014）据此提出
# **回测过拟合概率（Probability of Backtest Overfitting, PBO）**，
# 衡量样本内排名无法延续到样本外的路径占比。第 17 章汇总完整回测结果时
# 会进一步讨论 PBO。

# %% [markdown]
# ---
#
# ## 10. 综合应用
#
# ### CV 方法比较
#
# | 方法 | 路径数 | Label Buffer | Feature Buffer | 适用场景 |
# |---|---|---|---|---|
# | Walk-Forward | 1 | 是 | 否（train < val） | 标准评估 |
# | Nested Walk-Forward | 每个测试年度 1 条 | 是 | 否 | 逐年重新调参的多年测试 |
# | CPCV | 多条 | 是 | 是 | 稳健性检验（第 17 章） |

# %% [markdown]
# ### 从配置生成评估协议
#
# `WalkForwardConfig` 将全部 CV 设计决策集中编码在一个对象中。
# 每个案例研究的 `config/setup.yaml` 保存这些约定，后续 notebooks
# 通过 `get_cv_config()` 加载。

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
# ### 加载案例研究的评估协议
#
# 每个案例研究都在 `case_studies/{id}/config/setup.yaml` 中保存 CV 协议。
# `get_cv_config()` 函数会将其加载为 `WalkForwardConfig`。

# %%
etf_config = get_cv_config("etfs")

print("ETF case study CV protocol:")
for k, v in etf_config.model_dump().items():
    print(f"  {k}: {v}")

# %% [markdown]
# 该协议包含 8 个 walk-forward splits，使用 10 年滚动训练窗口、1 年测试窗口，
# 并设置 21 个交易日的 label buffer（与 1 个月前瞻收益标签一致）。
# 2024-2025 年留出期保持封存，只用于最终确认。

# %% [markdown]
# ---
#
# ## 要点
#
# ### 决策时点可用性
# - 核心约束：预测时点 $t$ 时，只有当时已经可得的信息才能进入训练过程
# - 五类泄漏渠道：标签、标准化、阈值、幸存者偏差与时点数据
#
# ### Walk-Forward 交叉验证
# - 训练期始终位于验证期之前，保持时间顺序
# - 扩展窗口使用全部历史，滚动窗口固定长度；选择取决于对市场 regime 的判断
#
# ### 标签缓冲区（Label Buffer / Purging）
# - 前瞻标签可能把验证期数据泄漏到训练过程
# - 剔除距离验证期起点不足一个标签期限的训练样本
# - 使用正确的市场日历，按**交易日**计算间隔
#
# ### 特征缓冲区（Feature Buffer / Embargo）
# - 回看型特征可能把验证期数据泄漏到训练过程
# - 适用于训练区块在时间上位于验证区块之后的 CPCV / k-fold
# - 纯 walk-forward 中训练期始终早于验证期，因此可设为零
#
# ### 嵌套 Walk-Forward
# - 外层循环推进测试窗口，内层循环重新调优超参数
# - 用于识别调参不稳定性，$\lambda^*$ 应在不同时期保持相对稳定
#
# ### 组合式净化交叉验证（Combinatorial Purged CV）
# - 用同一数据生成多条回测路径，以检验结果稳健性
# - 与 Bailey 等（2014）提出的回测过拟合概率相联系
# - 第 17 章将完整讨论
#
# **下一步**：阅读 `case_studies/*/01_feasibility_analysis.py`，了解这些方法
# 如何用于实际交易策略。
