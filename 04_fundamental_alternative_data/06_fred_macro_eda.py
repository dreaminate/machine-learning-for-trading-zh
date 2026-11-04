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
# <a id="macro-data-loading-fred-economic-series"></a>
#
# # 宏观数据加载：FRED 经济时间序列
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节（跨资产类别的基本面数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 圣路易斯联邦储备银行通过名为 FRED 的服务发布数十万条经济时间序列；批量获取快照免费且无需注册。其中少数几条描述了本书
# 每种策略所处的经济条件：资金的成本、市场为对冲下跌而支付的价格，以及就业人数。
#
# 工程上的难点在于，这些序列按照不同的时间节奏发布。国债收益率每个工作日发布，失业救济申请数据每周四发布，失业率每月
# 在一个周五发布，GDP 每季度发布一次，之后还会修订两次。每天读取这些数据的模型必须决定：在月度数据两次发布之间的二十天
# 里，该序列的值应当是多少。这个决定一旦出错，就是宏观特征发生未来信息泄漏的最常见原因。
#
# 本 Notebook 读取随书提供的面板数据，确认其中实际包含的内容，并展示如何从已将所有序列展平到同一网格的文件中，恢复每条
# 序列的真实发布节奏。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 加载随书提供的宏观面板，并说明其行所处的日期网格。
# - 阅读元数据表，了解各序列的名称、描述以及来源发布该序列的频率。
# - 通过统计数值变化的频率恢复序列的真实发布节奏，而不是相信前向填充已经统一过的行数。
# - 绘制收益率曲线、波动率指数和曲线利差，并标出推动它们变化的政策事件。
# - 根据元数据声明的公式检查派生列。
# - 说明为什么只有向前承接最近一次已发布数值的填充方式适用于回测，以及这样做的代价。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 随书提供的面板以 Parquet 文件形式交付，无需 API 密钥。若文件缺失，`load_macro` 会抛出 `DataNotFoundError`，并指出下载命令。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：`macro/fred_macro.parquet`（位于 `DATA_DIR` 下）
# - **下游**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（将这些序列按发布滞后对齐到交易日历）
# - **相关内容**：`08_financial_features/04_fundamentals_macro_calendar.py`（宏观状态特征）

# %%
"""宏观数据加载：读取并探索 FRED 经济时间序列。"""

import statistics

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_macro, load_macro_metadata
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 除第一张图外，后续每张图都只展示近期窗口，而非完整历史；值得标注的事件都发生在近年，二十六年的横轴会让它们难以辨认。
# 窗口从 2020 年初开始，因此新冠疫情冲击、随后开始的紧缩周期以及之后的宽松阶段都能显示在同一张图中。

# %% tags=["parameters"]
RECENT_START = "2020-01-01"  # 下方所有窗口图表的左边界

# %% [markdown]
# <a id="1-the-panel-and-its-grid"></a>
#
# ## 1. 面板及其网格
#
# 分析任何面板时，首先要确认每一行代表什么。这里每行代表一个日历日期，包括周末和节假日。这是随书文件采用的设计，而不是
# FRED 的做法：这些日期市场休市，也没有任何序列发布。

# %%
macro = load_macro().sort("timestamp")

first_date, last_date = macro["timestamp"].min(), macro["timestamp"].max()
print(f"Rows: {len(macro):,}")
print(f"Columns: {len(macro.columns) - 1} series")
print(f"Span: {first_date} to {last_date}")
print(f"Calendar days in that span: {(last_date - first_date).days + 1:,}")

# %% [markdown]
# 行数等于日历天数，说明网格包含每个日期，而不是每个交易时段。这会产生两方面影响：周末行承接的是周五的数值，并非新观测；
# 按行计算的统计量（例如日收益率）每周还会计入两个从未发生交易、数值不变的日期。

# %% [markdown]
# <a id="2-what-each-series-is"></a>
#
# ## 2. 各序列的含义
#
# 面板附带一张元数据表，阅读它比猜测一个八字符小写列名代表什么更省事。`native_frequency` 表示来源的发布频率；`kind` 区分
# FRED 发布的序列和本仓库计算的序列；若序列由公式计算，`formula` 会给出相应运算。

# %%
meta = load_macro_metadata()
meta.select("series", "description", "native_frequency", "kind", "formula")

# %% [markdown]
# 按发布频率对元数据分组，就能把面板中的不同发布节奏和派生列区分开来。把这些内容放在同一张表中，正是处理宏观数据的全部
# 难点。

# %%
meta.group_by("native_frequency").agg(
    pl.len().alias("n_series"), pl.col("series").sort().alias("series")
).sort("n_series", descending=True)

# %% [markdown]
# <a id="3-treasury-yields"></a>
#
# ## 3. 国债收益率
#
# 国债收益率是美国政府为特定期限借款支付的利率，以年化百分比表示。两年期和十年期是最常一起观察的一组：两年期随市场对
# 美联储未来几年政策行动的预期而变化，十年期则反映远超当前政策周期的增长和通胀预期。第 5 部分讨论二者之间的差值。

# %%
yields = macro.select("timestamp", "dgs2", "dgs10").drop_nulls()
print(f"Observations with both yields: {len(yields):,}")
print(f"Last date in this snapshot: {yields['timestamp'].max()}")
yields.tail(3)

# %% [markdown]
# 下图只展示近期窗口，而非整个面板，因为本 Notebook 后续讨论的就是这段紧缩周期。标注标出限定该周期的政策决定，即周期中
# 第一次和最后一次加息。若窗口起始日期晚于某项决定的日期，图中便无处标注，因此只有当日期落在窗口内时才会显示。图后的
# 单元会打印这两个日期的各项收益率；若窗口未包含其中一个日期，也会说明原因，让缺失的标注旁边就有解释。

# %%
yields_recent = yields.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
yields_pd = yields_recent.to_pandas()

fig = go.Figure()
for column, label, color in [
    ("dgs2", "2-year Treasury", COLORS["copper"]),
    ("dgs10", "10-year Treasury", COLORS["blue"]),
]:
    fig.add_trace(
        go.Scatter(
            x=yields_pd["timestamp"],
            y=yields_pd[column],
            mode="lines",
            name=label,
            line=dict(color=color, width=1.5),
        )
    )
for date, label in [
    ("2022-03-16", "First increase of the cycle"),
    ("2023-07-26", "Last increase of the cycle"),
]:
    # 若事件日期不在该图表的时间窗口内，图中就没有位置可以标注它。
    at_date = yields_pd.loc[yields_pd["timestamp"].astype(str) == date, "dgs2"]
    if at_date.empty:
        continue
    fig.add_annotation(
        x=date,
        y=float(at_date.iloc[0]),
        text=label,
        showarrow=True,
        arrowhead=2,
        ax=30,
        ay=-40,
    )
fig.update_layout(
    title="Two- and ten-year Treasury yields, with the tightening cycle marked",
    xaxis_title="Date",
    yaxis_title="Yield (% per year)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
show_plotly_with_alt(
    fig,
    "Line chart of the two-year and ten-year Treasury yields over the recent window, in percent "
    "per year, against a shared date axis. The first and last policy increases of the tightening "
    "cycle are annotated where the window contains them.",
)

# %%
# 对于窗口未包含的日期，会报告出来，不会悄悄略过。
for _label, _at in (("first increase", "2022-03-16"), ("last increase", "2023-07-26")):
    _row = yields_recent.filter(pl.col("timestamp") == pl.lit(_at).str.to_date())
    if len(_row):
        print(
            f"{_label:<16} {_at}   2-year {_row['dgs2'][0]:.2f}%   10-year {_row['dgs10'][0]:.2f}%"
        )
    else:
        print(f"{_label:<16} {_at}   outside the plotted window, so it carries no annotation")

# %% [markdown]
# 若窗口同时包含两个日期，上方打印的行就分别列出周期开始日和结束日的各项收益率。应将它们放在一起看，因为两条期限的收益率
# 不一定同步变化：政策利率是被设定的对象，两年期反映的政策预期期限较短，因而更受该预期主导；十年期还包含更多因素。第 5
# 部分将讨论二者的差值。若某行报告日期被排除，则说明窗口起始日晚于周期的那一端，无法同时比较；将 `RECENT_START` 调早
# 即可扩大窗口。

# %% [markdown]
# <a id="4-the-vix"></a>
#
# ## 4. VIX
#
# VIX 是标普 500 期权市场为未来 30 天的波动率定价所得的指标，以年化百分比表示。它不是任何人作出的预测，而是要使观测到的
# 期权价格合理时必须对未来波动率作出的假设。保护性需求上升时，VIX 也会升高；因此它衡量的是市场有多恐慌，而不是市场过去
# 有多波动。

# %% [markdown]
# 下方的水平线是市场惯常用来划分平静、动荡和恐慌状态的界线。它们只定义一次：图表据此绘制界线，每个标签根据其标示的水平
# 生成数值，图后的计数也使用相同的两个水平，因此各处结果不会互相矛盾。

# %%
VIX_BANDS = [
    (20, "Unsettled", COLORS["neutral"]),
    (30, "Frightened", COLORS["slate"]),
]

vix = macro.select("timestamp", "vixcls").drop_nulls()
print(f"Observations: {len(vix):,}")
print(f"Mean over the full history: {vix['vixcls'].mean():.1f}")
print(f"Highest value in the history: {vix['vixcls'].max():.1f}")
print(f"Date it was reached: {vix.filter(pl.col('vixcls') == vix['vixcls'].max())['timestamp'][0]}")

# %% [markdown]
# 两条参考线标出了市场惯常用于划分平静、动荡和恐慌状态的水平。它们只是行业惯例，并非任何计算所用的阈值。绘出它们是因为，
# 否则“平静”和“恐慌”就只是对某条线的主观判断。

# %%
vix_recent = vix.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
vix_pd = vix_recent.to_pandas()

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=vix_pd["timestamp"],
        y=vix_pd["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(212, 168, 75, 0.15)",  # 半透明的 COLORS["amber"]
    )
)
for level, reading, color in VIX_BANDS:
    # 标签数值直接从水平值生成，因此即使阈值改变，
    # 标签也不会继续显示旧数值。
    label = f"{reading} above {level:g}"
    fig.add_hline(
        y=level,
        line_dash="dash",
        line_color=color,
        annotation_text=label,
        annotation_position="right",
    )
for date, label in [
    ("2020-03-16", "COVID crash"),
    ("2023-03-13", "Silicon Valley Bank fails"),
]:
    at_date = vix_pd.loc[vix_pd["timestamp"].astype(str) == date, "vixcls"]
    if at_date.empty:
        continue
    fig.add_annotation(
        x=date, y=float(at_date.iloc[0]), text=label, showarrow=True, arrowhead=2, ax=0, ay=-30
    )
fig.update_layout(
    title="VIX with conventional bands and annotated market episodes",
    xaxis_title="Date",
    yaxis_title="VIX (annualized % volatility)",
    height=400,
    showlegend=False,
    margin=dict(r=140),
)
show_plotly_with_alt(
    fig,
    "Filled line chart of the VIX over the recent window, in annualized percent volatility, "
    "with dashed horizontal rules at the conventional band levels. Named market episodes are "
    "annotated where the window contains their dates.",
)

# %% [markdown]
# 对该序列的通常概括是：它大部分时间都处在下方区间之下，处于上方区间之上的时间通常只有数天。可以用相同的两个水平，在
# 图示窗口和完整历史上分别统计这两种情况，因此下方单元会进行计数。

# %%
_below, _above = VIX_BANDS[0][0], VIX_BANDS[1][0]


def spells_above(values: list[float], level: float) -> list[int]:
    """计算 *values* 中连续高于 *level* 的区间长度。

    按行数计数；本面板每行代表一个日历日。VIX 在周末和节假日不发布，但这些日期会向前填充，而不是缺失；因此连续 `n` 行
    就是 `n` 个日历日，但交易时段更少。无法从面板判断哪些行是填充值，因为收盘值与前一日相同的交易时段看起来也是如此。
    """
    runs, run = [], 0
    for x in values:
        if x > level:
            run += 1
        else:
            if run:
                runs.append(run)
            run = 0
    return runs + ([run] if run else [])


for _label, _frame in (("full history", vix), ("plotted window", vix_recent)):
    _v = _frame["vixcls"]
    _runs = spells_above(_v.to_list(), _above)
    _spells = (
        f"spells above {_above:g}: none"
        if not _runs
        else (
            f"spells above {_above:g}: {len(_runs)}, "
            f"median {statistics.median(_runs):g}, longest {max(_runs)} calendar days"
        )
    )
    print(
        f"{_label:<15} below {_below:g}: {(_v < _below).mean():>6.1%}   "
        f"above {_above:g}: {(_v > _above).mean():>6.1%}   {_spells}"
    )

# %% [markdown]
# 持续区间的长度以日历天计，因为这就是面板中一行所代表的单位。上文“面板及其网格”已经说明这一点；这是第一次因此改变
# 数值，其他以行数表示的窗口也会受到同样影响。

# %% [markdown]
# 应把中位数和最长持续区间一起看，而不是只看其中一个。中位数描述典型事件，却不能说明最糟糕的一次；风险模型正是为应对
# 后者而建立的。两行数据分别给出完整历史和图示窗口的这两项统计量；对比它们就能判断图表是否包含尾部事件：若窗口内的
# 最长持续区间比完整历史的更短，记录中的最糟糕事件就不在图中，无论读者怎样查看图表都无法看出这一点。

# %% [markdown]
# <a id="5-the-yield-curve-spread-and-checking-a-derived-column"></a>
#
# ## 5. 收益率曲线利差及派生列校验
#
# 用十年期收益率减去两年期收益率，就得到曲线的斜率。它通常为正，因为借出资金的期限越长，通常收益越高。斜率为负时，曲线
# 就是**倒挂**：市场借出资金两年获得的利率高于十年期；这通常发生在市场预期政策利率会在十年期结束前大幅下调时。1970 年
# 以来，美国每次经济衰退之前都出现过曲线倒挂，因此即使倒挂与衰退之间的领先时间从数月到数年不等，市场仍会关注这一利差。
#
# 面板中这个量有两列。`t10y2y` 是 FRED 自行发布的利差序列；`YIELD_CURVE_SLOPE` 则由本仓库根据元数据声明的公式计算。
# 同一个量出现两列，值得实际校验，而不只是提一句；派生列的公式若与说明不一致，在基于它的内容出错之前很难被发现。

# %%
declared_formula = meta.filter(pl.col("series") == "YIELD_CURVE_SLOPE")["formula"][0]
print(f"YIELD_CURVE_SLOPE is declared as: {declared_formula}")

agreement = macro.select(
    (pl.col("t10y2y") - (pl.col("dgs10") - pl.col("dgs2"))).abs().alias("gap_to_recomputed"),
    (pl.col("t10y2y") - pl.col("YIELD_CURVE_SLOPE")).abs().alias("gap_to_derived_column"),
).drop_nulls()
print(
    f"Largest gap between FRED's spread and 10Y minus 2Y: {agreement['gap_to_recomputed'].max():.2e}"
)
print(
    f"Largest gap between FRED's spread and the derived column: {agreement['gap_to_derived_column'].max():.2e}"
)

# %% [markdown]
# 上方打印的差值就是校验结果：如果差值仅在浮点精度范围内，说明两列表示同一数值，可以任选其一。若二者不一致，应信任根据
# `dgs10` 和 `dgs2` 重新计算的结果，因为它使用的输入就在面板中，可以直接检查。

# %%
spread = macro.select("timestamp", "t10y2y").drop_nulls()
inverted_days = spread.filter(pl.col("t10y2y") < 0).height
print(f"Days in the full history with an inverted curve: {inverted_days:,} of {len(spread):,}")
print(f"Share of the history inverted: {inverted_days / len(spread):.1%}")

# %%
spread_recent = spread.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date())
spread_pd = spread_recent.to_pandas()
inverted = spread_pd[spread_pd["t10y2y"] < 0]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spread_pd["timestamp"],
        y=spread_pd["t10y2y"],
        mode="lines",
        name="10-year minus 2-year",
        line=dict(color=COLORS["blue"], width=1.5),
    )
)
if len(inverted) > 0:
    fig.add_trace(
        go.Scatter(
            x=inverted["timestamp"],
            y=inverted["t10y2y"],
            mode="none",
            fill="tozeroy",
            fillcolor="rgba(200, 117, 51, 0.3)",  # 半透明的 COLORS["copper"]
            name="Inverted",
        )
    )
fig.add_hline(y=0, line_color=COLORS["negative"], line_width=2)
fig.update_layout(
    title="Ten-year minus two-year spread, with inversions shaded",
    xaxis_title="Date",
    yaxis_title="Spread (percentage points)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
show_plotly_with_alt(
    fig,
    "Line chart of the ten-year minus two-year Treasury spread over the recent window, in "
    "percentage points, with a zero line and the region below it shaded.",
)

# %% [markdown]
# <a id="6-mixed-frequencies-and-why-the-row-counts-do-not-show-them"></a>
#
# ## 6. 混合频率，以及行数为何无法反映频率
#
# 统计非空行数是判断序列发布频率最直观的办法，但在这个面板上，它对所有序列都会给出错误答案。月度失业率在面板的每个日历
# 日期都有数值，季度 GDP 也一样：文件构建时将每条序列最近一次发布的数值向前填充到了每日网格，因此原本可以揭示发布节奏
# 的空值已经消失。
#
# 填充后仍保留的信息，是数值*发生变化*的频率。无论采用什么网格，向前填充的月度序列都会在每个月内保持同一个值，因此统计
# 数值变化就能恢复发布节奏。严格来说，恢复出来的是发布频率的下界：连续两次发布若公布相同数值，看起来就像只发布了一次。
# 这对取值经过粗略舍入的序列有影响，对价格则没有。

# %%
cadence = pl.DataFrame(
    {
        "series": [c for c in macro.columns if c != "timestamp"],
        "rows_with_a_value": [
            int(macro[c].is_not_null().sum()) for c in macro.columns if c != "timestamp"
        ],
        "value_changes": [
            int((macro[c] != macro[c].shift(1)).sum()) for c in macro.columns if c != "timestamp"
        ],
    }
).join(meta.select(pl.col("series"), "native_frequency", "description"), on="series", how="left")

years = (last_date - first_date).days / 365.25
cadence = cadence.with_columns(changes_per_year=(pl.col("value_changes") / years).round(1)).sort(
    "changes_per_year", descending=True
)
cadence.select("series", "description", "native_frequency", "rows_with_a_value", "changes_per_year")

# %%
fig = px.bar(
    cadence.drop_nulls("native_frequency").to_pandas(),
    x="changes_per_year",
    y="series",
    color="native_frequency",
    orientation="h",
    hover_name="description",
    title="How often each series changes value per year, by publication frequency",
    labels={
        "changes_per_year": "Times the value changes per year (a lower bound on releases)",
        "series": "",
        "native_frequency": "Published",
    },
    log_x=True,
)
fig.update_layout(
    height=620,
    yaxis=dict(categoryorder="total ascending"),
    margin=dict(l=150),  # 默认左边距会裁切 `YIELD_CURVE_SLOPE` 和 `YIELD_CURVE_5_10`
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart, on a logarithmic axis, of how often each series in the panel changes "
    "value per year, one bar per series, coloured by the publication frequency recorded in the "
    "FRED metadata.",
)

# %% [markdown]
# 柱形图仅根据面板数据恢复各序列的发布频率，没有把频率信息提供给计算过程：颜色表示 FRED 元数据记录的频率，并未用于计数。
# 对同一面板统计行数，则会让每条序列看起来都是每日发布。
#
# 失业率是下界确实会产生影响的例子，值得亲自查看，而不是直接相信。它按月发布，并舍入到 0.1 个百分点；因此一年中的多次
# 发布会重复出现相同数值，使变化次数低于发布次数。下方单元会统计某一年的这两个数值。
#
# <a id="why-forward-fill-and-what-it-costs"></a>
#
# ### 为什么使用前向填充，以及它的代价
#
# 判断一种填充是否安全，关键不在于采用哪种方法，而在于某个日期上的数值使用了哪些观测。向前承接最近一次已发布的数值符合
# 要求，因为它只读取当时已经发布的数据。基于已发布观测值的回看计算也符合要求，例如最近三次发布的均值、指数加权
# 均值，或仅基于历史数据拟合的预测。
#
# 会出问题的是任何向未来取值的方法。在两个按月发布的读数之间做插值，会在当月 10 日填入一个部分根据 30 日才发布的读数
# 计算出的数值。反向填充则直接使用未来数据。居中移动平均会从未来取用一半窗口；基于整个样本估计的季节调整，则会使用其中
# 每一年的因子，包括待调整日期之后的年份。
#
# 前向填充的代价是，面板没有记录承接的数值*何时*才为人所知。3 月失业率在 4 月初发布，因此，一行日期为 3 月 15 日却带有
# 3 月失业率的记录，展示的是当时无人掌握的数值。这个时间差就是发布滞后，如何处理它是 [`07_macro_data_alignment`](07_macro_data_alignment.ipynb) 的主题。

# %%
unrate_2024 = macro.select("timestamp", "unrate").filter(pl.col("timestamp").dt.year() == 2024)
by_month = (
    unrate_2024.group_by(pl.col("timestamp").dt.month().alias("month"))
    .agg(
        pl.col("timestamp").min().alias("first_day"),
        pl.col("unrate").n_unique().alias("distinct_values_in_month"),
        pl.col("unrate").first().alias("rate"),
    )
    .sort("month")
)
changes = int((unrate_2024["unrate"] != unrate_2024["unrate"].shift(1)).sum())
print(f"Rows in 2024: {len(unrate_2024)}")
print(f"Months, and so releases, in 2024: {len(by_month)}")
print(f"Days on which the printed rate changed: {changes}")
by_month

# %% [markdown]
# <a id="7-three-series-together"></a>
#
# ## 7. 三条序列合并观察
#
# 上方三张图分别展示了单一市场的数据。将它们放在共享的日期轴上，才能同时观察同一段时间内三条序列的变化。本书其余部分
# 也会采用这种做法，以便在利率、收益率曲线和波动率都发生变化时，将它们归因于同一事件，而不是三个巧合。

# %%
recent = macro.filter(pl.col("timestamp") >= pl.lit(RECENT_START).str.to_date()).to_pandas()

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=(
        "Treasury yields",
        "Curve spread, 10-year minus 2-year",
        "VIX",
    ),
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["dgs2"],
        mode="lines",
        name="2-year",
        line=dict(color=COLORS["copper"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["dgs10"],
        mode="lines",
        name="10-year",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["t10y2y"],
        mode="lines",
        name="10-year minus 2-year",
        line=dict(color=COLORS["blue"]),
        fill="tozeroy",
        fillcolor="rgba(26, 45, 74, 0.12)",  # 半透明的 COLORS["slate"]
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["negative"], row=2, col=1)
fig.add_trace(
    go.Scatter(
        x=recent["timestamp"],
        y=recent["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"]),
        fill="tozeroy",
        fillcolor="rgba(212, 168, 75, 0.15)",  # 半透明的 COLORS["amber"]
    ),
    row=3,
    col=1,
)
fig.add_hline(y=20, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
fig.update_yaxes(title_text="% per year", row=1, col=1)
fig.update_yaxes(title_text="Percentage points", row=2, col=1)
fig.update_yaxes(title_text="Index", row=3, col=1)
fig.update_layout(
    height=650,
    title_text="Yields, curve spread and volatility on one time axis",
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    # 图例位于绘图区上方、图表总标题与第一个子图标题之间；
    # 默认上边距会让这三者彼此挤压。
    margin=dict(t=130),
)
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing one date axis over the recent window: the two- and ten-year "
    "Treasury yields in percent per year, the ten-year minus two-year spread in percentage "
    "points with a dashed zero line, and the VIX in annualized percent volatility with a dashed "
    "rule at the lower band level.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 在根据面板计算任何内容之前，先确认一行代表什么。本面板采用日历日网格，包括周末；它与各数据源实际发布数据的日期网格
#    并不相同。
# 2. 面板经过前向填充后，行数无法说明某个序列的发布频率。统计数值变化次数可以恢复来源发布节奏的下界，足以区分每日、每周
#    和每月发布；若连续发布的数值经舍入后相同，统计结果仍会低于真实发布次数。
# 3. 如果某日期的数值只根据该日期之前已经发布的观测计算，填充就是安全的。前向填充、任何基于已发布数据计算的滚动均值和因果预测都符合
#    要求。插值、反向填充、居中窗口和基于整个样本的季节调整都会使用未来数据，而且都不会提示自己这样做了。
# 4. 前向填充仍未处理发布滞后：某个日期承接的数值，市场往往还没有收到。那需要单独校正，也是下一 Notebook 的起点。
# 5. 面板若同时包含一个指标的发布值和派生值，应根据元数据声明的公式检查派生列，而不要只相信列名。
#
# <a id="optional-keeping-the-panel-current"></a>
#
# ## 可选：保持面板更新
#
# 随书提供的 Parquet 文件是一个快照，足以运行本书中的所有 Notebook。若要构建实时流程，`ml4t-data` 封装了 FRED API：
# `MacroDataManager` 下载并重新加载国债收益率曲线，再据此计算曲线斜率和状态标签；`FREDProvider` 则通过 FRED 标识符获取
# 任意序列。两者都需要从 [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) 免费申请 API 密钥。
#
# ```python
# from ml4t.data.macro import MacroDataManager
# from ml4t.data.providers.fred import FREDProvider
#
# manager = MacroDataManager()
# manager.download_treasury_yields()   # 获取收益率曲线
# manager.get_yield_curve_slope()      # 十年期减去两年期
# manager.get_regime()                 # 根据斜率计算出的状态标签
#
# provider = FREDProvider()
# provider.fetch_ohlcv("UMCSENT", start="2020-01-01")   # 消费者信心
# ```
