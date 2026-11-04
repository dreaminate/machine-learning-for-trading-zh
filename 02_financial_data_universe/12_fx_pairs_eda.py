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
# <a id="fx-pairs-exploratory-data-analysis"></a>
#
# # 外汇货币对：探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 概览支撑外汇案例研究的 OANDA 20 组货币对、4 小时频率数据集。外汇市场属于 OTC 场外市场：没有集中行情记录，
# 因此报价和报告成交量都具有交易场所特定性；交易日也只是约定，而非自然发生的事件。本 Notebook 会检查数据覆盖
# 范围、报价惯例、OHLC 完整性、24/5 交易日历的间隔结构，以及下游章节使用的日频聚合方式。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 加载并检查 20 组货币对的 4 小时 OHLC 与指示性成交量面板。
# - 区分直接报价（USD 为计价货币）、间接报价（USD 为基准货币）和交叉盘。
# - 将外汇成交量视为 OANDA 的指示性指标，而非权威行情记录。
# - 还原文件时间戳所依据的交易时段网格，并据此聚合为日频 bar。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 2 章 §2.2（资产类别市场数据：外汇）。基于该数据集的外汇案例研究位于 `case_studies/fx_pairs/`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 OANDA 4 小时外汇 Parquet 文件。
# - 可使用数据加载器 `data.load_fx_pairs`。

# %%
"""外汇货币对：OANDA 货币对数据探索性分析。"""

import plotly.graph_objects as go
import polars as pl

from data import load_fx_pairs
from utils.data_quality import check_ohlc_invariants, per_asset_stats
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# `SESSION_TIMEZONE` 和 `SESSION_ROLLOVER_HOUR` 是有实际依据的设置，而非个人偏好。第 5 节会说明，该文件的 bar
# 时间戳以纽约时间下午 5 点为边界；银行间市场将该时刻视为新起息日的开始。日频聚合也以这一边界为准，而非 UTC
# 午夜。两项参数在此处统一声明，使完整惯例一目了然，也便于 CI 覆盖。
#
# `MAX_PAIRS` 会直接传给加载器，因此 CI 运行可以缩小资产池，而无需修改下游单元。

# %% tags=["parameters"]
FREQUENCY = "4h"
MAX_PAIRS = 0  # 0 表示加载全部 20 组货币对

SESSION_TIMEZONE = "America/New_York"
SESSION_ROLLOVER_HOUR = 17  # 纽约时间下午 5 点开启新的起息日

DEMO_PAIR = "EURUSD"
LONG_GAP_HOURS = 24  # 达到此时长的间隔并非普通的相邻 bar 间隔
GAP_HIST_MAX_HOURS = 80
GAP_HIST_BIN_HOURS = 2

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 读取并检查数据

# %%
fx_4h = load_fx_pairs(frequency=FREQUENCY, max_symbols=MAX_PAIRS)

print("=== FX Dataset ===")
print(f"Shape: {fx_4h.shape}")
print(f"Columns: {fx_4h.columns}")
print(f"Date range: {fx_4h['timestamp'].min()} to {fx_4h['timestamp'].max()}")

# %% [markdown]
# <a id="the-volume-column-is-not-traded-volume"></a>
#
# ### 成交量列并非实际成交量
#
# 外汇是没有集中行情记录的 OTC 市场，因此该文件无法报告某种货币的实际成交量。该列记录的含义更窄，需要准确说明：
# `data/fx/README.md` 将其定义为**tick 成交量**，即交易场所在一个 bar 内更新报价的次数。它统计的是报价更新次数，
# 而非成交规模总和。
#
# 因此，它不适用于任何按货币金额计量的分析，但仍能反映市场活跃度，因为市场出现变化时，交易场所会重新报价。第 2 节
# 会展示实际成交量与报价更新活动之间可能存在的差距。

# %%
fx_4h.head()

# %% [markdown]
# <a id="symbol-normalization"></a>
#
# ### 代码规范化
#
# 文件中的货币对代码使用下划线（`EUR_USD`），下游统一使用无分隔符的规范形式（`EURUSD`），以确保连接键一致。

# %%
fx = fx_4h.with_columns(pl.col("symbol").str.replace_all("_", "").alias("symbol"))
pairs = fx["symbol"].unique().sort().to_list()

print(f"Currency pairs ({len(pairs)}): {', '.join(pairs)}")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 数据覆盖概览

# %%
pair_stats = per_asset_stats(
    fx,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

pair_stats.sort("avg_volume", descending=True)

# %% [markdown]
# <a id="the-ranking-is-a-ranking-of-quote-updates"></a>
#
# ### 排名反映的是报价更新次数
#
# 按平均 tick 成交量对货币对排序，会使全球主要货币对排在表格较下方；下一个单元会打印它们的具体名次，而不只是
# 留下一个印象。
#
# 这容易被误读为流动性排名，但它并不是。该列统计的是单个交易场所的报价更新次数，因此排序反映的是该场所为各货币对
# 重新报价的频率；某货币对报价频繁的原因，可能与其在所有市场中的实际成交量无关。该文件能够支持、且有用的结论是：
# 根据此列构造的排名并不代表市场规模，主要货币对位于表格中部就是证据。若要解释*为何*出现这种排序，需要该文件
# 不包含的实际交易数据。

# %%
vol_rank = (
    fx.group_by("symbol")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("avg_volume", descending=True)
    .with_row_index("rank", offset=1)
)

_majors = ["EURUSD", "USDJPY", "GBPUSD"]
print(f"Rank by average indicative volume, of {vol_rank.height}:")
for row in vol_rank.filter(pl.col("symbol").is_in(_majors)).iter_rows(named=True):
    print(f"  {row['symbol']}: rank {row['rank']}, {row['avg_volume']:,.0f} per bar")
print(f"  top of the table: {vol_rank['symbol'][0]}, {vol_rank['avg_volume'][0]:,.0f} per bar")

fig = go.Figure(
    go.Bar(
        x=vol_rank["avg_volume"].to_list(),
        y=vol_rank["symbol"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
    )
)
fig.update_layout(
    title="Average indicative volume per 4h bar, by pair",
    xaxis_title="Indicative volume per 4h bar",
    yaxis=dict(autorange="reversed"),
    height=520,
)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of twenty currency pairs ranked by average indicative volume per "
    "four-hour bar. GBPAUD is the longest bar at roughly twenty-eight thousand and the bars "
    "shorten steadily down to USDCHF at roughly five thousand. USDJPY, GBPUSD and EURUSD sit "
    "in the lower half of the ranking rather than near the top.",
)

# %% [markdown]
# <a id="3-quote-conventions"></a>
#
# ## 3. 报价惯例
#
# 外汇货币对采用 **BASE/QUOTE** 惯例：价格表示购买一单位 BASE 需要多少单位 QUOTE。EURUSD 表示每欧元兑换多少
# 美元，因此美元走强时该汇率下跌。USDJPY 表示每美元兑换多少日元，因此美元走强时该汇率上升。EURGBP 则完全不
# 包含美元。
#
# 因此，美元方向取决于美元在货币对代码中的位置；对多个货币对构造综合指标时，必须先对其中一组取倒数再求平均。与其
# 手工标记一部分，不如按规则对全部货币对分类：USD 是计价货币时为*直接报价*，USD 是基准货币时为*间接报价*，
# 不含 USD 时为*交叉盘*。


# %%
def classify_pair(sym: str) -> tuple[str, str]:
    """根据美元在规范外汇货币对代码（例如 `EURUSD`）中的角色进行分类。"""
    base, quote = sym[:3], sym[3:]
    if quote == "USD":
        return "Direct", "invert for USD strength"
    if base == "USD":
        return "Indirect", "reads as USD strength already"
    return "Cross", "no USD leg"


quote_conventions = pl.DataFrame(
    [
        {
            "symbol": p,
            "convention": classify_pair(p)[0],
            "meaning": f"{p[3:]} per {p[:3]}",
            "usd_strength": classify_pair(p)[1],
        }
        for p in pairs
    ]
).sort("convention", "symbol")

print(f"Pairs classified: {quote_conventions.height} of {len(pairs)}")
print(quote_conventions["convention"].value_counts().sort("convention"))
quote_conventions

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量
#
# <a id="a-percentage-cannot-show-you-one-bad-bar"></a>
#
# ### 百分比看不出单个错误 bar
#
# `check_ohlc_invariants` 会报告每项不变量的通过行比例。在如此大的面板中，单个违规对比例的影响小于显示精度，
# 会被四舍五入掉；因此显示为百分之百，既可能对应干净文件，也可能对应少数损坏 bar。旁边还会打印具体数量，
# 因为“违规数量为零”和“百分比四舍五入为百分之百”是不同的结论。

# %%
invariants = check_ohlc_invariants(fx)

_conditions = {
    "high_gte_low": pl.col("high") >= pl.col("low"),
    "high_gte_open": pl.col("high") >= pl.col("open"),
    "high_gte_close": pl.col("high") >= pl.col("close"),
    "low_lte_open": pl.col("low") <= pl.col("open"),
    "low_lte_close": pl.col("low") <= pl.col("close"),
    "volume_non_negative": pl.col("volume") >= 0,
}
breaches = pl.DataFrame(
    {
        "check": list(_conditions),
        "breaches": [fx.filter(~cond).height for cond in _conditions.values()],
    }
)
print(f"Rows checked: {fx.height:,}")
invariants.join(breaches, on="check", how="left")

# %% [markdown]
# <a id="the-gap-between-bars-is-the-calendar"></a>
#
# ### bar 间隔反映交易日历
#
# 外汇市场从周日晚间持续交易到周五晚间，因此相邻 bar 之间的间隔并不总是等于 bar 周期。检查会覆盖所有货币对，
# 而非仅使用一个参考品种：缺口是文件自身的特征；如果选择流动性最高的货币对进行检查，就会抽到最不可能出现缺口
# 的样本。
#
# 这里将情况分为三类，而非两类。间隔恰好等于一个 bar 周期属于正常情况。周五到周日的间隔是周末休市，属于正常
# 日历安排，并非数据缺口。其余情况既不是正常间隔，也不是周末休市；下一个单元会展示这些间隔实际对应什么情况。

# %%
BAR_HOURS = int(FREQUENCY.rstrip("h"))

stepped = (
    fx.sort("symbol", "timestamp")
    .with_columns(
        pl.col("timestamp").diff().dt.total_hours().over("symbol").alias("gap_hours"),
        pl.col("timestamp").shift(1).over("symbol").alias("previous_timestamp"),
    )
    .drop_nulls("gap_hours")
)

_is_weekend = (pl.col("previous_timestamp").dt.weekday() == 5) & (
    pl.col("timestamp").dt.weekday() == 7
)
stepped = stepped.with_columns(
    pl.when(pl.col("gap_hours") == BAR_HOURS)
    .then(pl.lit("one bar"))
    .when(_is_weekend)
    .then(pl.lit("weekend close"))
    .otherwise(pl.lit("neither"))
    .alias("step_kind")
)

print(f"Intervals between consecutive bars: {stepped.height:,}")
print(stepped.group_by("step_kind").len().sort("len", descending=True))

# %%
_neither = stepped.filter(pl.col("step_kind") == "neither").with_columns(
    pl.col("previous_timestamp").dt.date().alias("date"),
    pl.col("previous_timestamp").dt.strftime("%m-%d").alias("month_day"),
)
print(f"Steps that are neither one bar nor a weekend: {_neither.height:,}")

_per_date = _neither.group_by("date").agg(pl.col("symbol").n_unique().alias("pairs"))
_universe = fx["symbol"].n_unique()
_universe_wide = _per_date.filter(pl.col("pairs") == _universe)
_wide_steps = _neither.join(_universe_wide.select("date"), on="date").height
print(
    f"Distinct dates they start from: {_per_date.height}, of which "
    f"{_universe_wide.height} take out all {_universe} pairs at once. Those dates account "
    f"for {_wide_steps:,} of the {_neither.height:,} steps "
    f"({100 * _wide_steps / _neither.height:.0f}%)."
)

print("\nBy day of the year:")
print(
    _neither.group_by("month_day")
    .agg(pl.len().alias("steps"), pl.col("date").n_unique().alias("years"))
    .sort("steps", descending=True)
    .head(8)
)

# %% [markdown]
# 第三类间隔来自节假日日历，其中圣诞前夕和新年前夕占主导，在样本中大多数年份都会出现；这两天前后的日期也构成了
# 其余大部分间隔。
#
# 关键是区分市场休市和数据故障，受影响的货币对数量可以帮助判断。约有一半日期会同时影响整个资产池；由于这些
# 日期反复出现，它们构成了绝大多数间隔。若是下载故障，就意味着 20 个独立报价的货币对同时中断，而且故障恰好
# 发生在 12 月 24 日。其余日期只影响部分货币对，才是值得作为潜在故障调查的对象；相比检查文件中的每个长间隔，
# 调查范围要小得多。
#
# 因此，尽管按数量看大致如此，“只有周末间隔”仍是错误的总结。剩余间隔数量不多，具有系统性，并且可以根据日历
# 预测；若流水线把每个长间隔都视为周末，就会年复一年地将年末节假日误判为数据缺失。

# %%
gap_hours = stepped.filter(pl.col("gap_hours") <= GAP_HIST_MAX_HOURS)["gap_hours"].to_list()

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=gap_hours,
        xbins=dict(start=0, end=GAP_HIST_MAX_HOURS, size=GAP_HIST_BIN_HOURS),
        marker_color=COLORS["slate"],
    )
)
fig.add_vline(x=BAR_HOURS, line_color=COLORS["amber"], line_width=1)
fig.add_annotation(
    x=BAR_HOURS,
    y=1,
    xref="x",
    yref="paper",
    xshift=8,
    yshift=-6,
    text="one bar",
    showarrow=False,
    xanchor="left",
    yanchor="top",
    font=dict(color=COLORS["amber"]),
)
fig.update_layout(
    title="Hours between consecutive bars, all pairs",
    xaxis_title="Hours since previous bar",
    yaxis_title="Intervals (log scale)",
    yaxis_type="log",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A histogram of the hours between consecutive bars, counted on a logarithmic axis. A "
    "single bar at four hours towers over everything else at more than a hundred thousand "
    "intervals. A second cluster spans roughly forty-four to fifty-four hours and peaks near "
    "twelve thousand. Between and beyond those two, isolated bars of ten to several hundred "
    "intervals appear at scattered values from eight hours out to seventy-six.",
)

# %% [markdown]
# <a id="5-the-session-grid-and-daily-aggregation-on-it"></a>
#
# ## 5. 交易时段网格及其日频聚合
#
# 聚合为日频 bar 需要设定日界线，最直观的选择是 UTC 午夜。但在采用这一边界前，应先检查时间戳当前依据什么网格；
# 文件本身就能直接回答这个问题。

# %%
_stamps = fx.select("timestamp").unique().sort("timestamp")
_utc_hours = sorted(_stamps.select(pl.col("timestamp").dt.hour().unique()).to_series().to_list())
_local = _stamps.with_columns(
    pl.col("timestamp")
    .dt.replace_time_zone("UTC")
    .dt.convert_time_zone(SESSION_TIMEZONE)
    .alias("local")
)
_local_hours = sorted(_local.select(pl.col("local").dt.hour().unique()).to_series().to_list())

print(f"Distinct hours-of-day the bars are stamped on, in UTC: {_utc_hours}")
print(f"Same timestamps in {SESSION_TIMEZONE}:                  {_local_hours}")

# %% [markdown]
# UTC 时间有 12 个小时取值，纽约时间只有 6 个。bar 根本不在 UTC 网格上，而是在纽约时间的 6 个时段网格上，其中
# 包含下午 5 点；夏令时每年两次将整个网格移动一小时，因此每个本地时段会对应两种 UTC 小时。
#
# 这就确定了日界线。文件时间戳已经按银行间市场采用的换日时点记录，因此一个交易时段从纽约时间下午 5 点持续到
# 次日下午 5 点，下午 5 点后记录的 bar 计入下一个交易日。案例研究的
# [`01_feasibility_analysis`](../case_studies/fx_pairs/01_feasibility_analysis.ipynb) 正是使用这样的交易时段日历，
# 并在其 `setup.yaml` 中通过 `decision.session_calendar` 声明。
#
# 下方会构建两种聚合结果，因为便捷方案造成的影响值得观察。

# %%
sessioned = fx.with_columns(
    pl.col("timestamp")
    .dt.replace_time_zone("UTC")
    .dt.convert_time_zone(SESSION_TIMEZONE)
    .alias("local_time")
).with_columns(
    (pl.col("local_time") + pl.duration(hours=24 - SESSION_ROLLOVER_HOUR))
    .dt.date()
    .alias("session")
)

_agg = [
    pl.col("open").first(),
    pl.col("high").max(),
    pl.col("low").min(),
    pl.col("close").last(),
    pl.col("volume").sum(),
    pl.len().alias("bars"),
]

session_daily = (
    sessioned.sort("symbol", "local_time")
    .group_by("symbol", "session")
    .agg(_agg)
    .sort("symbol", "session")
)
utc_daily = (
    fx.sort("symbol", "timestamp")
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(_agg)
)

_bars_per_day = 24 // BAR_HOURS
for label, frame in [("UTC calendar day", utc_daily), ("5PM New York session", session_daily)]:
    _full = frame.filter(pl.col("bars") == _bars_per_day).height
    print(
        f"{label:22s} {frame.height:,} daily rows, "
        f"{_full:,} of them complete ({100 * _full / frame.height:.1f}%), "
        f"{frame.filter(pl.col('bars') == 1).height:,} containing a single 4h bar"
    )

# %% [markdown]
# 按 UTC 日历日聚合会制造出数千个只有一根 bar 的“日”。纽约时间周日晚间开盘，根据季节不同，对应 UTC 周日夜间
# 或周一早晨；因此，UTC 周日只收集到一根 bar，周一则收集其余 bar。数据并没有缺失；只是日界线设错了位置，每周
# 会将同一交易时段切开两次。
#
# 即便在两种口径都覆盖的日期，它们对当日收盘价的定义也不一致。

# %%
_compare = utc_daily.with_columns(pl.col("timestamp").dt.date().alias("day")).join(
    session_daily.rename({"session": "day"}), on=["symbol", "day"], suffix="_session"
)
_diff = (pl.col("close") - pl.col("close_session")).abs()
_differs = _compare.filter(_diff > 0)

print(f"Days both conventions cover: {_compare.height:,}")
print(
    f"  days where the close differs: {_differs.height:,} ({100 * _differs.height / _compare.height:.1f}%)"
)
print(
    "  size of that difference, in basis points: mean "
    f"{_compare.select((_diff / pl.col('close_session') * 1e4).mean()).item():.1f}, "
    f"max {_compare.select((_diff / pl.col('close_session') * 1e4).max()).item():.0f}"
)

session_daily.filter(pl.col("symbol") == DEMO_PAIR).tail(5)

# %% [markdown]
# 如果大多数日期的日收盘价都相差几个基点，这就不是舍入问题。在波动平静的货币对上，几个基点相当于一整日的
# 汇率变动；因此，基于 UTC 收盘价构造的标签与基于交易时段收盘价构造的标签是两个不同标签，而非同一标签的两种估计。
#
# 一般性结论是：**聚合边界是一种建模选择，而数据通常会告诉你它是按哪种边界构建的。** 文件中的 12 个 UTC 小时
# 和 6 个本地小时取值正说明了这一点。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **成交量列统计的是报价更新次数，而非实际成交规模。** 仓库自身的数据结构将其定义为 tick 成交量；按此列排序后，
#    全球主要货币对位于表格中部。这足以说明该列不代表市场规模，却不足以解释具体排序；解释排序需要该文件不包含的
#    实际交易数据。
#
# 2. **美元方向取决于美元在货币对代码中的位置。** 直接报价表示每单位外币可兑换多少美元，构造美元强度综合指标前
#    必须取倒数；间接报价本身就表示美元强度；交叉盘不含美元。上方使用规则对所有货币对进行分类，而非手工标记部分
#    货币对。
#
# 3. **通过率不等于违规行数。** 对于如此大的面板，单根损坏 bar 不会让通过率出现可见变化，因此不变量表旁边还
#    列出了违规计数。
#
# 4. **长间隔来自交易日历，而日历间隔分为三类，不是两类。** 几乎所有相邻 bar 间隔都等于一个 bar 周期；其余
#    大多数是周五至周日的周末休市；剩下的属于节假日，主要集中在圣诞节和新年前后，并在相同日期影响整个资产池。
#    若将所有长间隔都当成周末，就会年复一年地把年末节假日误判为数据缺失。
#
# 5. **文件时间戳依据纽约交易时段网格，而非 UTC 网格。** 时间戳覆盖 UTC 的 12 个小时取值和纽约时间的 6 个小时
#    取值，因为夏令时会移动网格。按 UTC 午夜聚合会在错误位置切分每个交易时段，产生数千个单 bar 日；在大多数日期，
#    聚合收盘价与交易时段收盘价的差异可达到一整日汇率变动的幅度。上方日频 bar 按文件采用且案例研究声明的纽约时间
#    下午 5 点换日边界构建。
#
# **下一步**：`13_data_quality_framework` 将概览适用于该面板及前面各数据集的跨资产数据质量检查。
