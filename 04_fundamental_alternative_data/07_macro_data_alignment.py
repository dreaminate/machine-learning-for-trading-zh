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
# <a id="macro-data-alignment-multi-frequency-integration"></a>
#
# # 宏观数据对齐：多频率整合
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节（跨资产类别的基本面数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 上一个 Notebook 已说明，随书提供的宏观面板采用日历日网格，所有序列都从其标记日期开始向前填充。这个网格很方便，但若直接
# 用于回测就是错误的，因为宏观观测标记的是它*衡量*的时期，而不是它*发布*的日期。一月失业率标记在 1 月 1 日，却要到
# 2 月初才公开。若直接读取网格，日期为 1 月 15 日的模型就会使用一个再过三周才有人知道的数值。
#
# 本 Notebook 会补上这一时间差：为每条观测添加发布日期，重建每日面板，使每个日期只承载当时已经发布的信息；测量两个版本
# 之间的差异，并在修正后的面板上构建特征。最后还会讨论同一错误的第二个来源：最初发布的数值往往不是今天数据库中的数值。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 根据序列的发布频率，从观测的标记日期推回它所衡量的时期。
# - 根据时期结束日和发布滞后，计算观测公开的日期，并说明该滞后从何而来。
# - 使用向后 as-of 连接重建每日面板，使每个日期只承载当时已经发布的信息，并衡量朴素版本提前使用了多少天的数据。
# - 在与窗口名称相符的网格上计数，构建平稳特征：变化量、z-score 和状态。
# - 比较序列的首次发布值与修订后的当前值，并说明这种差异会怎样影响回测。
# - 将宏观面板连接到价格序列，同时避免宏观网格生成并不存在的交易日。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 通过 [`06_fred_macro_eda`](06_fred_macro_eda.ipynb) 了解随书面板包含的内容。
# - 使用 `python data/macro/download.py` 获取面板；使用 `python data/macro/download_alfred.py` 获取第 6 部分所需的初始发布面板。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：[`06_fred_macro_eda`](06_fred_macro_eda.ipynb)、`data/macro/download.py`
# - **下游**：`08_financial_features/04_fundamentals_macro_calendar.py`（宏观状态特征）
# - **相关内容**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb)（加密资产基本面）

# %%
"""宏观数据对齐：为日频交易模型整合多频率宏观数据，确保时点数据正确。"""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs, load_macro, load_macro_metadata
from data.macro.loader import load_macro_initial_release

# 导入 utils.style 会注册并启用 ML4T Plotly 模板，
#（调色板、字体、背景），并将其设为整个仓库的默认样式。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 两项设置决定 Notebook 展示什么，而不改变计算方式。图表从 2020 年开始，以同时显示新冠疫情冲击和紧缩周期；结尾的价格连接
# 使用流动性最高的美国股票 ETF，作为宏观特征所连接的对象。

# %% tags=["parameters"]
VIZ_START = "2020-01-01"  # 所有窗口图表的左边界
PRICE_SYMBOL = "SPY"  # 第 7 部分中宏观特征所连接的价格序列

# %% [markdown]
# <a id="1-two-dates-and-why-only-one-of-them-is-usable"></a>
#
# ## 1. 两个日期，但只有一个可用于回测
#
# 每条宏观观测都有一个**参考期**，即它衡量的时间段；还有一个**发布日期**，即统计机构发布它的日期。FRED 将观测标记为
# 参考期的第一天，这样便于对齐序列，但那并不是任何人得知该数值的日期。
#
# 两个日期之间的间隔就是**发布滞后**，它由两部分构成：参考期必须结束，随后统计机构还需要时间收集并发布数据。两部分时间
# 都必须计入。

# %% [markdown]
# 下方的滞后以参考期**结束日**之后的日历天数计，这与各机构公布自身日程的方式一致。下一节会根据序列的发布频率，另行加上
# 参考期的长度。将滞后定义为从期末开始计算，而不是从标记日期开始计算，可以避免月度序列提前四周出现：美国劳工统计局在
# 次月第一个周五发布某月的就业报告，最多晚于参考期末 7 天，却比 FRED 标记的日期晚约 36 天。
#
# **这些是发布日程的边界，并非记录下来的实际发布日期。**如果日程写的是“次月第一个周五”或“月中左右”，它给出的是一个
# 范围，因此下方的滞后均取该范围的较晚端：这样面板会保守几天，而不会偶尔提前一天；提前一天正是需要避免的错误。若要完全
# 消除近似，可以使用档案中附在每条观测上的版本日期，第 6 部分会使用该日期；当前面板没有提供它。

# %%
RELEASE_LAGS = {
    "icsa": 5,  # 失业救济申请数据每周四发布，对应上周六结束的一周；发布日期固定。
    "walcl": 2,  # 美联储 H.4.1：周三资产负债表在周四下午发布
    "unrate": 7,  # 就业报告在次月第一个周五发布，因此滞后为 1 至 7 天
    "payems": 7,
    "civpart": 7,
    "cpiaucsl": 18,  # CPI：次月 10 日至 15 日之间发布
    "cpilfesl": 18,
    "indpro": 18,  # 工业生产指数 G.17：大约在次月 15 日至 17 日发布
    "m2sl": 28,  # 货币存量 H.6：每月第四个周二发布
    "pcepi": 31,  # 个人收入与支出数据：大约在次月月底发布
    "gdp": 31,  # GDP 初值：季度结束后次月最后一周发布
    "gdpc1": 31,
}
# 日度市场序列没有发布滞后：某日的数值会在当晚发布。
DAILY_SERIES = [
    "dff",
    "dgs1",
    "dgs2",
    "dgs3",
    "dgs5",
    "dgs7",
    "dgs10",
    "dgs20",
    "dgs30",
    "t10y2y",
    "vixcls",
]

meta = load_macro_metadata()
lag_table = (
    meta.select("series", "description", "native_frequency")
    .filter(pl.col("series").is_in(list(RELEASE_LAGS)))
    .with_columns(
        lag_after_period_end=pl.col("series").replace_strict(RELEASE_LAGS, return_dtype=pl.Int32)
    )
    .sort("native_frequency", "lag_after_period_end")
)
lag_table

# %% [markdown]
# <a id="2-the-panel-as-shipped"></a>
#
# ## 2. 随附面板
#
# 第 3 部分要修正的就是每日面板，因此在修改前值得再次查看它的形状和标记约定。月度序列在每月第一天改变数值，这是上文所述
# 的标记约定，而不是数据本身的属性。

# %%
macro = load_macro().sort("timestamp")
print(f"Rows: {len(macro):,}   Series: {len(macro.columns) - 1}")
print(f"Span: {macro['timestamp'].min()} to {macro['timestamp'].max()}")

first_changes = (
    macro.select("timestamp", "cpiaucsl")
    .with_columns(changed=pl.col("cpiaucsl") != pl.col("cpiaucsl").shift(1))
    .filter(pl.col("changed") & (pl.col("timestamp").dt.year() == 2024))
    .select("timestamp", "cpiaucsl")
    .head(4)
)
print("The dates CPI takes a new value in 2024:")
first_changes

# %% [markdown]
# <a id="3-re-dating-an-observation-to-the-day-it-was-published"></a>
#
# ## 3. 将观测日期改为实际发布日期
#
# 修正分三步完成，不需要面板中原本没有的信息。先确定每条观测所属的参考期；加上该时期的长度，得到期末；再加上发布滞后，
# 得到发布日期。此后，只有发布日期不晚于该日期，日面板中的某个日期才能承载该观测。
#
# 最后一步是**向后 as-of 连接**：对日网格的每一行，取发布日期不晚于该日期的最新观测。`join_asof` 正是这样做的，而且
# 一次遍历即可完成；这里强调这一点只是为了说明清楚——另一种做法是嵌套循环，很容易在参考期边界处出现不易察觉的错误。


# %% [markdown]
# 恢复观测值，意味着要找出前向填充开始承接每个新数值的日期；这两类频率需要不同的处理路径。
#
# 月度或季度序列标记在其参考期的第一天，因此按月或季度分组并取第一行，就能恢复每次发布，包括重复上一次读数的发布。
#
# 周度序列标记在机构选择的星期几——失业救济申请数据是周六，美联储资产负债表是周三——没有任何日历库能替我们确定这个
# 边界。识别它要依靠数据本身：某列数值变化最频繁的星期几，就是它的标记日期。接着筛选面板中落在该星期几的所有行，就会
# 得到每周一行，重复读数也包括在内。这一点很重要，因为本 Notebook 后面的四周均值是四周数据的平均，而不是四个不同读数的
# 平均。


# %%
def stamp_weekday(values: pl.Series, dates: pl.Series) -> int:
    """周度序列的标记星期：其数值变化最频繁的星期几。"""
    changed = dates.filter(values.ne_missing(values.shift(1)))
    return int(changed.dt.weekday().mode().item())


def published_observations(panel: pl.DataFrame, series: str, frequency: str, lag: int):
    """每次发布的 `series` 占一行，记录其参考期和发布日期。"""
    rows = panel.select(
        pl.col("timestamp").alias("stamped_on"), pl.col(series).alias("value")
    ).drop_nulls()
    period_length = {"monthly": "1mo", "quarterly": "1q"}.get(frequency)
    if period_length is None:
        # 周度序列：取标记日期对应星期几的每一行，因此即使某周重复上一读数，
        # 它仍是一条观测。标记日期所在的一周已经结束。
        weekday = stamp_weekday(rows["value"], rows["stamped_on"])
        return (
            rows.filter(pl.col("stamped_on").dt.weekday() == weekday)
            .with_columns(period_end=pl.col("stamped_on"))
            .with_columns(published_on=pl.col("period_end").dt.offset_by(f"{lag}d"))
        )
    # 月度或季度序列：标记在时期第一天；
    # 该时期持续到下一个时期开始的前一天。
    return (
        rows.group_by(pl.col("stamped_on").dt.truncate(period_length).alias("period"))
        .agg(pl.col("stamped_on").min(), pl.col("value").first())
        .drop("period")
        .sort("stamped_on")
        .with_columns(
            period_end=pl.col("stamped_on").dt.offset_by(period_length).dt.offset_by("-1d")
        )
        .with_columns(published_on=pl.col("period_end").dt.offset_by(f"{lag}d"))
    )


# %% [markdown]
# 应用于 CPI 时，这三列就把整个过程说明清楚了：标记在月初的数值描述该月的数据，在该月结束时才完整，并在次月月中左右
# 公布。

# %%
cpi_releases = published_observations(macro, "cpiaucsl", "monthly", RELEASE_LAGS["cpiaucsl"])
cpi_releases.filter(pl.col("stamped_on").dt.year() == 2024).head(4)

# %% [markdown]
# 接下来用 as-of 连接重建每日列。所有具有发布滞后的序列都按此方式重建；每日市场序列则保持不变，因为对它们而言，参考期和
# 发布日期是同一天。


# %%
def point_in_time_panel(panel: pl.DataFrame, metadata: pl.DataFrame) -> pl.DataFrame:
    """重建 `panel`，使每个日期只承载截至当日已经发布的信息。"""
    frequency_of = dict(zip(metadata["series"], metadata["native_frequency"], strict=True))
    result = panel.select("timestamp", *DAILY_SERIES)

    for series, lag in RELEASE_LAGS.items():
        releases = published_observations(panel, series, frequency_of[series], lag).select(
            "published_on", pl.col("value").alias(series)
        )
        result = result.join_asof(
            releases.sort("published_on"),
            left_on="timestamp",
            right_on="published_on",
            strategy="backward",
        ).drop("published_on")
    return result


pit = point_in_time_panel(macro, meta)
print(f"Point-in-time panel: {pit.shape[0]:,} rows x {pit.shape[1]} columns")
pit.select("timestamp", "cpiaucsl", "unrate", "gdp").tail(5)

# %% [markdown]
# <a id="how-much-look-ahead-the-shipped-panel-carried"></a>
#
# ### 随附面板提前使用了多少信息
#
# 可以直接比较两个面板：在任意日期，它们各自提供的最新观测有多旧？朴素面板提供的是标记在当前参考期开始日的观测；时点
# 面板提供的则是当时实际已经发布的最新观测。

# %%
comparison = (
    macro.select("timestamp", pl.col("cpiaucsl").alias("as_shipped"))
    .join(pit.select("timestamp", pl.col("cpiaucsl").alias("as_published")), on="timestamp")
    .drop_nulls()
    .with_columns(same=pl.col("as_shipped") == pl.col("as_published"))
)
print(f"Dates where the two panels agree on the CPI level: {comparison['same'].mean():.1%}")

lead = (
    comparison.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date())
    .select("timestamp", "as_shipped", "as_published")
    .unpivot(index="timestamp", variable_name="panel", value_name="cpi")
)
fig = px.line(
    lead.to_pandas(),
    x="timestamp",
    y="cpi",
    color="panel",
    color_discrete_map={"as_shipped": COLORS["copper"], "as_published": COLORS["blue"]},
    title="The shipped panel steps up seven weeks before the release it reports",
    labels={"timestamp": "Date", "cpi": "CPI index level", "panel": ""},
)
fig.update_layout(height=420, legend=dict(orientation="h", y=1.02, yanchor="bottom"))
show_plotly_with_alt(
    fig,
    "Two staircase lines of the CPI index level from 2020, one from the panel as shipped and one re-dated to publication. They have the same shape and the published line steps up about seven weeks later at every step.",
)

# %% [markdown]
# 两条线呈相同的阶梯形，只是在水平方向上错开；这个偏移正是重点。模型从较早的那条线上读取的所有数值，都是在这些数值尚未
# 产生时读取的。GDP 的参考期为一个季度，因此偏移最大；周度失业救济申请数据的偏移最小。

# %%
staleness = []
for series, lag in RELEASE_LAGS.items():
    frequency = meta.filter(pl.col("series") == series)["native_frequency"][0]
    releases = published_observations(macro, series, frequency, lag)
    staleness.append(
        {
            "series": series,
            "frequency": frequency,
            "median_days_stamp_to_publication": int(
                (releases["published_on"] - releases["stamped_on"]).dt.total_days().median()
            ),
        }
    )
pl.DataFrame(staleness).sort("median_days_stamp_to_publication", descending=True)

# %% [markdown]
# <a id="4-features-with-windows-counted-on-the-grid-they-name"></a>
#
# ## 4. 特征：按窗口名称对应的网格计数
#
# 宏观原始水平本身带有趋势，用它拟合模型，模型也会拟合到这一趋势。常见的修正方式包括窗口变化量、相对于滚动窗口计算的
# z-score，以及依据阈值划分状态。
#
# 唯一需要特别注意的是这里的窗口究竟代表什么。这个面板每天历日有一行，因此 252 行就是 252 个日历日，约八个月，并非这个
# 数字通常所指的一年交易日。所以下方所有窗口都以日历日命名并计数：一年 365 天，一个季度 90 天，一个月 30 天。

# %%
CALENDAR_YEAR, CALENDAR_QUARTER, CALENDAR_MONTH = 365, 90, 30

features = pit.with_columns(
    # 收益率曲线：水平值、一个季度内的动量，以及该值在自身年度区间中的位置。
    yield_curve_change_90d=pl.col("t10y2y") - pl.col("t10y2y").shift(CALENDAR_QUARTER),
    yield_curve_zscore_365d=(pl.col("t10y2y") - pl.col("t10y2y").rolling_mean(CALENDAR_YEAR))
    / pl.col("t10y2y").rolling_std(CALENDAR_YEAR),
    yield_curve_regime=pl.when(pl.col("t10y2y") < 0)
    .then(pl.lit("inverted"))
    .when(pl.col("t10y2y") < 0.5)
    .then(pl.lit("flat"))
    .when(pl.col("t10y2y") < 1.5)
    .then(pl.lit("normal"))
    .otherwise(pl.lit("steep"))
    .alias("yield_curve_regime"),
    # 波动率：记忆窗口更短，因为 VIX 会在数周内而不是数年内均值回归。
    vix_change_30d=pl.col("vixcls") - pl.col("vixcls").shift(CALENDAR_MONTH),
    vix_zscore_90d=(pl.col("vixcls") - pl.col("vixcls").rolling_mean(CALENDAR_QUARTER))
    / pl.col("vixcls").rolling_std(CALENDAR_QUARTER),
    volatility_regime=pl.when(pl.col("vixcls") < 15)
    .then(pl.lit("calm"))
    .when(pl.col("vixcls") < 25)
    .then(pl.lit("normal"))
    .when(pl.col("vixcls") < 35)
    .then(pl.lit("unsettled"))
    .otherwise(pl.lit("frightened"))
    .alias("volatility_regime"),
    # 劳动力市场：一年来的变化，这是经济衰退判定所依据的指标。
    unemployment_change_365d=pl.col("unrate") - pl.col("unrate").shift(CALENDAR_YEAR),
    labor_market_regime=pl.when(pl.col("unrate") < 4.0)
    .then(pl.lit("tight"))
    .when(pl.col("unrate") < 6.0)
    .then(pl.lit("normal"))
    .otherwise(pl.lit("slack"))
    .alias("labor_market_regime"),
    # 通胀：在日历日网格上，根据指数水平计算同比变化率。
    inflation_yoy=pl.col("cpiaucsl") / pl.col("cpiaucsl").shift(CALENDAR_YEAR) - 1,
)
features.select(
    "timestamp",
    "yield_curve_regime",
    "volatility_regime",
    "labor_market_regime",
    "inflation_yoy",
).tail(5)

# %% [markdown]
# <a id="the-four-week-claims-average-computed-on-weekly-observations"></a>
#
# ### 基于周度观测计算的四周失业救济申请均值
#
# 美国劳工部在每周初请失业金人数旁还会公布其四周移动平均值，因为周度序列噪声较大。该均值取四周的周度观测，因此应先在
# 周度观测上计算，再连接回每日网格。直接对前向填充后的日面板计算滚动均值，是另一种统计量：它平均的是向前承接的日数，
# 因而每周的权重取决于它恰好在窗口中占了多少天。

# %%
claims_releases = published_observations(
    macro, "icsa", "weekly", RELEASE_LAGS["icsa"]
).with_columns(claims_4wk_average=pl.col("value").rolling_mean(4))
features = features.join_asof(
    claims_releases.select("published_on", "claims_4wk_average").sort("published_on"),
    left_on="timestamp",
    right_on="published_on",
    strategy="backward",
).drop("published_on")
features.select("timestamp", "icsa", "claims_4wk_average").tail(5)

# %% [markdown]
# <a id="5-what-the-regimes-look-like"></a>
#
# ## 5. 状态划分的实际效果
#
# 四种状态划分中有三种值得与生成它们的序列放在一起查看，因为从定义本身看不出阈值是否从未触发或持续触发，而这两种情况都
# 毫无用处。

# %%
viz = features.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date()).to_pandas()

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=(
        "Yield curve spread, 10-year minus 2-year",
        "Unemployment rate, as published",
        "VIX",
    ),
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["t10y2y"], mode="lines", line={"color": COLORS["blue"]}),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["negative"], row=1, col=1)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["unrate"], mode="lines", line={"color": COLORS["slate"]}),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(x=viz["timestamp"], y=viz["vixcls"], mode="lines", line={"color": COLORS["copper"]}),
    row=3,
    col=1,
)
fig.add_hline(y=20, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
fig.update_yaxes(title_text="Percentage points", row=1, col=1)
fig.update_yaxes(title_text="% of labour force", row=2, col=1)
fig.update_yaxes(title_text="Index", row=3, col=1)
fig.update_layout(
    height=700,
    title_text="The three series the regime classifications are cut from",
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a time axis from 2020: the ten-year minus two-year Treasury spread with a zero line, the unemployment rate as published, and the VIX with a rule at twenty.",
)

# %%
regime_columns = [c for c in features.columns if c.endswith("_regime")]
shares = pl.concat(
    [
        features.filter(pl.col("timestamp") >= pl.lit(VIZ_START).str.to_date())
        .drop_nulls(column)
        .group_by(column)
        .len()
        .rename({column: "regime"})
        .with_columns(classification=pl.lit(column), share=pl.col("len") / pl.col("len").sum())
        for column in regime_columns
    ]
)
fig = px.bar(
    shares.to_pandas(),
    x="share",
    y="classification",
    color="regime",
    orientation="h",
    title="Every regime label is reached, and none covers the whole window",
    labels={"share": "Share of days since the window opened", "classification": ""},
)
fig.update_layout(height=320, xaxis_tickformat=".0%")
show_plotly_with_alt(
    fig,
    "Horizontal stacked bars, one per regime classification, showing the share of days each regime label held. Every classification is split across several labels and none is filled by a single one.",
)

# %% [markdown]
# <a id="6-the-second-look-ahead-revisions"></a>
#
# ## 6. 第二种前视偏差：修订
#
# 将观测日期改为发布日期，解决的是数值*何时*可见的问题，却没有解决数值*是什么*的问题。统计机构发布估算值后还会修订，
# 有时会持续数年；今天数据库中的数值就是修订后的数值。回测若读取今天的数据库，就会读取一个在其交易日期尚不存在的数值。
#
# ALFRED 档案保存了 FRED 曾发布的每个数据版本，可用于处理这个问题。`data/macro/download_alfred.py` 提取了其中一部分：
# 对每个观测日期保存首次发布的数值。将它与当前面板比较，就能直接用真实数据衡量修订，而不是只描述修订。

# %%
initial = load_macro_initial_release()
revisable = [c for c in initial.columns if c != "timestamp" and c in macro.columns]

vintages = initial.select("timestamp", *revisable).join(
    macro.select("timestamp", *revisable), on="timestamp", how="inner", suffix="_current"
)


def revision_episodes(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """从两个前向填充的面板中提取 `column` 的不同修订，每条修订占一行。

    两个面板都会在周末和节假日向前填充值，因此周五的一次修订会显示为三个日期上的面板值不同。连续的差异日期若携带相同的
    两个数值，就属于同一次修订，本函数会将它们合并。
    """
    differing = (
        frame.select(
            "timestamp",
            first_published=pl.col(column),
            current=pl.col(f"{column}_current"),
        )
        .with_columns(revision=pl.col("first_published") - pl.col("current"))
        .filter(pl.col("revision").abs() > 1e-9)
        .sort("timestamp")
    )
    if differing.is_empty():
        return differing.with_columns(episode=pl.lit(None, dtype=pl.Int64))
    # 如果日期不连续，或任一侧出现新数值，就开始新的事件；
    # 仅比较差值会把恰好差值相同的连续区间合并。
    breaks = (
        ((pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_days() > 1)
        | pl.col("first_published").ne_missing(pl.col("first_published").shift(1))
        | pl.col("current").ne_missing(pl.col("current").shift(1))
    )
    return (
        differing.with_columns(episode=breaks.fill_null(True).cum_sum())
        .group_by("episode")
        .agg(
            pl.col("timestamp").min().alias("observation_date"),
            pl.col("first_published").first(),
            pl.col("current").first(),
            pl.col("revision").first(),
        )
        .sort("observation_date")
    )


revision_summary = pl.DataFrame(
    [
        {
            "series": column,
            "panel_dates_compared": len(vintages),
            "revisions": len(revision_episodes(vintages, column)),
            "largest_revision": float(
                (vintages[column] - vintages[f"{column}_current"]).abs().max()
            ),
        }
        for column in revisable
    ]
).sort("largest_revision", descending=True)
revision_summary

# %% [markdown]
# 这些是每日市场利率，本来是最不可能被修订的序列，但它们仍然会修订：每条序列中只有少数观测被修订，修订幅度相对于利率水平
# 很小，相对于一天的变动却很大。基于调查的序列变动幅度要大得多。国内生产总值在季度结束约四周后以初步估算值发布，在三
# 个月内修订两次，之后还会在接下来每年的年度更新中再次修订。
#
# 对策略的影响不只是数值略有不同，而是带阈值的规则可能在修订序列上触发、在初次发布序列上却不触发；读取修订序列的回测
# 就会报告一笔当时不可能执行的交易。下图展示十年期收益率的两个版本实际从何处分道扬镳。

# %%
gap = revision_episodes(vintages, "dgs10")
print(f"Times the 10-year yield has been revised since the archive begins: {len(gap)}")
gap

# %% [markdown]
# <a id="7-joining-macro-onto-prices"></a>
#
# ## 7. 将宏观数据连接到价格
#
# 连接方向是最后一个可能出错的地方。价格只在交易日存在，宏观面板则包含每个日历日；若将价格序列连接到宏观面板上，就会为
# 每个周末和节假日虚构一行，价格为空，随后还可能被前向填充悄悄补上。应将价格放在连接左侧，再把宏观列附加到实际发生交易
# 的日期上。

# %%
prices = (
    load_etfs(symbols=[PRICE_SYMBOL], start_date=VIZ_START)
    .sort("timestamp")
    .select("timestamp", close="close")
    .with_columns(daily_return=pl.col("close").pct_change())
)
combined = prices.join(features, on="timestamp", how="left")

print(f"Trading days: {len(prices):,}")
print(f"Rows after the join: {len(combined):,}")
print(f"Rows with no macro attached: {combined['yield_curve_regime'].is_null().sum()}")
combined.select(
    "timestamp", "close", "daily_return", "yield_curve_regime", "volatility_regime"
).tail(5)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 宏观观测标记的是它所衡量的时期，而非发布日期。二者之间的间隔等于时期长度加上机构的发布滞后；回测读取该数值前，必须
#    扣除这两部分时长。
# 2. 按发布日期做向后 as-of 连接，才能强制执行这一规则：对每个日期，选取此前已经发布的最新观测。一次调用即可完成；手写的
#    替代实现容易在参考期边界处出错。
# 3. 窗口按行计数，因此含义取决于网格。在日历日面板上，252 行是八个月，而不是通常所说的一个交易年。应按窗口所在的网格为
#    窗口命名，或改用该名称所假设的网格。
# 4. 输入经过向前填充后计算出的统计量，未必是名称所指的统计量。周度序列的四周平均应基于周度观测计算；对前向填充后的每日
#    面板做滚动平均，会按每周在窗口中占据的天数为其赋予不同权重。
# 5. 发布日期和数据版本需要分别校正，完成第一项并不代表完成第二项。即使每日市场利率也会事后修订，任何带阈值的规则都可能
#    在修订序列上触发，却不在首次发布值上触发。
# 6. 将价格序列放在连接左侧，并把宏观列附加到价格上。宏观面板包含每个日历日，因此若宏观面板处于连接左侧，就会产生从未
#    发生交易的周末和节假日行。
