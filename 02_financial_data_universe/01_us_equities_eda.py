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

# %% [markdown] tags=[]
# <a id="us-equities--exploratory-data-analysis"></a>
#
# # 美国股票——探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 概览**美国股票面板**：检查其数据结构、价格口径，以及决定其能否用于回测的关键因素——覆盖范围随时间
# 如何变化。
#
# 该面板来自旧版 Quandl WIKI 日终文件：由社区维护、免费提供，并于 2018 年 3 月停止更新。这个来源信息并非
# 无关紧要，它决定了面板能告诉我们什么、不能告诉我们什么；本 Notebook 就是要弄清这一点。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 通过 `data.load_us_equities` 加载面板，并检查其规范数据结构。
# - 区分原始价格列与经过拆股/股息调整的价格列。
# - 绘制面板每年覆盖的代码数量，以及各代码进入和退出面板的时间。
# - 将覆盖图解读为关于*数据采集过程*的证据，而非关于市场本身的证据。
# - 检查整个面板的 OHLC 不变量和空值率。
#
# <a id="how-this-notebook-relates-to-15_survivorship_bias_detection"></a>
#
# ## 本 Notebook 与 `15_survivorship_bias_detection` 的关系
#
# 本 Notebook 用于确认**文件中实际包含什么**。结尾会揭示覆盖记录中的一个异常，但有意不在此处解释。
#
# `15_survivorship_bias_detection` 会进一步研究这一异常，并提出后续问题：*根据面板记录的退出代码信息，忽略
# 这些代码的回测会偏离多少？* 建议先读本 Notebook；它篇幅较短，也为后续问题作了铺垫。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §2.2，“The asset-class market data landscape”中的股票部分。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 将 `data` 包加入 `PYTHONPATH`；面板 Parquet 文件应位于
# `ML4T_DATA_PATH/equities/market/us_equities/`。如果缺少该文件，运行
# `python data/equities/market/us_equities/download.py` 下载。

# %% tags=[]
"""美国股票——美国股票面板探索性数据分析。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from data import load_us_equities
from utils.data_quality import check_ohlc_invariants
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部代码；正数表示抽取部分代码以加快执行

# %% [markdown] tags=[]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查

# %% tags=[]
wiki = load_us_equities()

if MAX_SYMBOLS:
    keep = sorted(wiki["symbol"].unique().to_list())[:MAX_SYMBOLS]
    wiki = wiki.filter(pl.col("symbol").is_in(keep))

print("=== US equities panel ===")
print(f"Shape: {wiki.shape}")
print(f"Columns: {wiki.columns}")

# %% tags=[]
print("Schema:")
for col, dtype in wiki.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown] tags=[]
# <a id="raw-versus-adjusted-prices"></a>
#
# ### 原始价格与调整后价格
#
# 该面板同时提供**两种**价格口径。选择哪种口径并非风格偏好之别——它会改变计算结果。
#
# | 列类型 | 列 | 用途 |
# |---|---|---|
# | 原始 | `open`、`high`、`low`、`close`、`volume` | 按实际成交价格水平进行分析 |
# | 调整后 | `adj_open`、`adj_high`、`adj_low`、`adj_close`、`adj_volume` | 收益计算与回测 |
#
# 调整后价格列用于吸收拆股和股息的影响，使跨越公司行动计算出的收益等于投资者实际可能获得的收益。计算收益时
# 使用 `adj_*`；需要交易实际成交价格时，则使用原始价格列。
#
# 面板还提供两项公司行动原始数据：`ex-dividend` 和 `split_ratio`。因此，`02_corporate_actions` 可以用
# 一个具体案例验证调整结果，而不是直接假定其正确。AAPL 通过了该检查，但并非所有股票都通过——参见
# `15_survivorship_bias_detection` §3。

# %% [markdown] tags=[]
# <a id="2-coverage-the-cross-section"></a>
#
# ## 2. 覆盖范围：横截面

# %% tags=[]
print("=== Coverage ===")
print(f"Unique symbols: {wiki['symbol'].n_unique():,}")
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
print(f"Total rows: {len(wiki):,}")

# %% tags=[]
# 每个代码一行：记录其进入面板、离开面板的时间，以及持续交易的时长。
dataset_end = wiki.select(pl.col("timestamp").max()).item()

lifespans = (
    wiki.group_by("symbol")
    .agg(
        [
            pl.len().alias("days"),
            pl.col("timestamp").min().alias("first_date"),
            pl.col("timestamp").max().alias("last_date"),
            pl.col("adj_close").mean().alias("avg_price"),
        ]
    )
    .with_columns(
        [
            pl.col("first_date").dt.year().alias("entry_year"),
            pl.col("last_date").dt.year().alias("exit_year"),
            (pl.col("last_date") < dataset_end).alias("leaves_early"),
        ]
    )
)

# %% [markdown] tags=[]
# 各代码的覆盖分布——交易日数量和调整后价格均值。

# %% tags=[]
lifespans.select(["days", "avg_price"]).describe()

# %% [markdown] tags=[]
# <a id="3-coverage-through-time"></a>
#
# ## 3. 覆盖范围随时间的变化
#
# 上述横截面统计说明面板*总共*包含多少代码，却没有说明**这些代码何时出现**。相同的总数可能意味着每个代码
# 每年都有报价，也可能意味着资产池会随着公司上市和退市而增减。这代表两种不同的数据集，只有其中一种适合用于
# 回测。
#
# 可以从两个角度回答这个问题：
#
# - **资产池规模**——每个日历年有多少不同代码获得报价。
# - **进入和退出**——每年有多少代码记录了*首次*观测，以及有多少代码记录了*最后一次*观测。
#
# 对于追踪真实股票市场的面板，这两种流动都应持续发生：每年都有公司 IPO，也有公司被收购或倒闭。

# %% tags=[]
active_by_year = (
    wiki.select(pl.col("timestamp").dt.year().alias("year"), "symbol")
    .group_by("year")
    .agg(pl.col("symbol").n_unique().alias("active"))
    .sort("year")
)

peak = active_by_year.sort("active", descending=True).head(1)
peak_year, peak_active = peak["year"][0], peak["active"][0]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=active_by_year["year"].to_list(),
        y=active_by_year["active"].to_list(),
        mode="lines",
        name="Symbols quoted",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_annotation(
    x=peak_year,
    y=peak_active,
    text=f"Peak: {peak_active:,} symbols ({peak_year})",
    showarrow=True,
    arrowhead=2,
    ax=-70,
    ay=-30,
    font=dict(color=COLORS["copper"]),
)
fig.update_layout(
    title="Distinct symbols quoted per year",
    xaxis_title="Year",
    yaxis_title="Distinct symbols",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A line of the number of distinct symbols quoted each year. It rises steadily from the "
    "early 1960s, reaches its highest point a few years before the panel ends, and falls "
    "away sharply after that.",
)

# %% [markdown] tags=[]
# 资产池持续扩大五十年，达到峰值后再缩小。市场本身不会这样变化，*数据采集过程*却可能如此。先记住这一点；
# 下一张图会指出背后的机制。

# %% tags=[]
entries = (
    lifespans.group_by("entry_year").agg(pl.len().alias("entries")).rename({"entry_year": "year"})
)
# 如果某个代码的最后一次观测日期与面板的最后日期相同，它就尚未退出——该代码仍在报价。
exits = (
    lifespans.filter(pl.col("leaves_early"))
    .group_by("exit_year")
    .agg(pl.len().alias("exits"))
    .rename({"exit_year": "year"})
)

years = pl.DataFrame(
    {"year": list(range(lifespans["entry_year"].min(), lifespans["exit_year"].max() + 1))}
)
flows = (
    years.join(entries, on="year", how="left")
    .join(exits, on="year", how="left")
    .with_columns([pl.col("entries").fill_null(0), pl.col("exits").fill_null(0)])
    .sort("year")
)

first_exit_year = flows.filter(pl.col("exits") > 0)["year"].min()

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=flows["year"].to_list(),
        y=flows["entries"].to_list(),
        name="Entries (first observation)",
        marker_color=COLORS["slate"],
    )
)
fig.add_trace(
    go.Bar(
        x=flows["year"].to_list(),
        y=[-n for n in flows["exits"].to_list()],
        name="Exits (last observation)",
        marker_color=COLORS["copper"],
    )
)
fig.add_vline(x=first_exit_year - 0.5, line_dash="dash", line_color=COLORS["amber"])
fig.add_annotation(
    x=first_exit_year - 0.5,
    y=max(flows["entries"].to_list()),
    text=f"First exit on record: {first_exit_year}",
    showarrow=False,
    xanchor="right",
    font=dict(color=COLORS["amber"]),
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)
fig.update_layout(
    title="First and last observations per year",
    xaxis_title="Year",
    yaxis_title="Symbols",
    barmode="relative",
    height=420,
)
show_plotly_with_alt(
    fig,
    "Bars above the axis count symbols recording their first observation in each year and "
    "bars below it count those recording their last. The upper bars run through the whole "
    "span, sparse and intermittent in the earliest years and growing steadily after that; "
    "the lower bars are absent entirely until a dashed rule near the right edge, after "
    "which they appear in every remaining year.",
)

# %% [markdown] tags=[]
# <a id="4-what-the-exit-record-actually-shows"></a>
#
# ## 4. 退出记录实际说明了什么
#
# 进入记录从 1962 年起持续出现，退出记录却并非如此：**面板没有记录任何 2014 年之前退出的代码。**
#
# 公司显然在 2014 年之前也有退出——它们被收购、破产或私有化。安然在 2002 年退市。因此，图表显示的并非
# 股票市场本身的事实，而是文件的特征：**退出信息直到约 2014 年才开始被采集。**
#
# 这是免费社区维护数据需要付出的代价。该面板根据项目运行时仍存在的代码构建，并将每个代码的历史回溯至其 IPO。
# 已经消失的代码从未被加入，因此其退出也从未被记录。自 2014 年起，面板开始实时维护，代码退出*会*被记录。
# 随着贡献者逐渐离开，进入和退出两类记录都随之减少，直到数据源于 2018 年 3 月停止更新。
#
# 对回测而言，这意味着：
#
# - 2014 年之前，面板中**只有存续到 2014 年的公司**。用它进行 20 世纪 90 年代的回测时，不会看到任何失败
#   公司，因为面板里没有这些记录。
# - 从 2014 年起，面板会记录退出事件，因此可以用于考虑幸存者偏差的研究。
# - 2014 年之前没有退出记录，代表**缺乏证据**，而不是没有公司退出的证据。我们不知道哪些公司退出过，面板
#   无法告诉我们。

# %% tags=[]
exit_summary = (
    lifespans.filter(pl.col("leaves_early"))
    .group_by("exit_year")
    .agg(pl.len().alias("symbols"))
    .sort("exit_year")
    .rename({"exit_year": "year"})
)
exit_summary

# %% tags=[]
n_total = lifespans.height
n_left = lifespans.filter(pl.col("leaves_early")).height
n_still = n_total - n_left
first_year, last_year = lifespans["entry_year"].min(), flows["year"].max()

longest_run = lifespans["days"].max()
display(
    Markdown(
        f"**Coverage summary.** The panel holds **{n_total:,} symbols** over "
        f"**{first_year}-{last_year}**, and its longest single-symbol history runs "
        f"**{longest_run:,} trading days**. **{n_still:,}** ({n_still / n_total:.1%}) are "
        f"still quoted on the final date ({dataset_end}); **{n_left:,}** "
        f"({n_left / n_total:.1%}) leave earlier. Every one of those exits falls in "
        f"**{first_exit_year} or later**, so the panel records no exit across its first "
        f"**{first_exit_year - first_year} years**."
    )
)

# %% [markdown] tags=[]
# <a id="5-data-quality"></a>
#
# ## 5. 数据质量

# %% tags=[]
null_counts = wiki.null_count()
total_nulls = null_counts.sum_horizontal()[0]
print("=== Nulls ===")
print(f"Total null values: {total_nulls:,}")
for col in null_counts.columns:
    val = null_counts[col][0]
    if val > 0:
        print(f"  {col}: {val:,} ({val / len(wiki) * 100:.4f}%)")
print(f"\nNull rate: {total_nulls / (len(wiki) * len(wiki.columns)) * 100:.4f}% of values")

# %% tags=[]
invariants = check_ohlc_invariants(
    wiki,
    open_col="adj_open",
    high_col="adj_high",
    low_col="adj_low",
    close_col="adj_close",
    volume_col="adj_volume",
)

print("OHLC invariants (adjusted prices):")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown] tags=[]
# 两项检查都通过了，但它们都无法发现 §4 中的覆盖缺口。空值和 OHLC 不变量属于*行内*检查：它们判断每条观测
# 内部是否一致。幸存者偏差取决于**究竟有哪些数据行存在**，无论进行多少行级验证，都无法找出从未写入文件的代码。

# %% [markdown] tags=[]
# <a id="6-example-a-single-symbol"></a>
#
# ## 6. 示例：单个代码

# %% tags=[]
aapl = wiki.filter(pl.col("symbol") == "AAPL").sort("timestamp")

print("=== AAPL ===")
print(f"Trading days: {len(aapl):,}")
print(f"Date range: {aapl['timestamp'].min()} to {aapl['timestamp'].max()}")

# %% [markdown] tags=[]
# AAPL 最近五个交易日的调整后价格。

# %% tags=[]
aapl.select(["timestamp", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]).tail(5)

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **先检查覆盖范围，再检查数据行。** 空值和 OHLC 不变量用于判断每条观测内部是否一致。幸存者偏差取决于
#   究竟有哪些数据行存在；行内检查无法发现从未写入文件的代码。
# - **绘制进入和退出两种流动，而不只看总量。** 每年代码数量与每年首次、最后观测数量回答的是不同问题；
#   正是后者揭示了样本中途才开始记录退出事件。总量数据与这两种不同情况都相容。
# - **数据采集记录中的断点不是市场事件。** 在这段历史中，公司一直在被收购，也一直有公司倒闭；只是面板直到
#   数据采集开始实时运行后才记录这些事件。首先应将覆盖范围的断点视为文件本身的特征，再寻找造成这一现象的
#   采集机制。
# - **没有退出记录，只能说明缺乏证据。** 对于退出记录开始之前的年份，该面板无法说明哪些代码曾退出，因此也
#   无法说明基于它运行的回测会错多少。这比“偏差很小”更有力，却又没有任何具体数值那么确定。
# - **说明数值采用了哪种价格口径。** 原始价格对应实际成交价；调整后价格列用于计算收益。面板同时提供两种
#   价格口径，而拆股和股息都会使两者产生差异。
#
# **已知局限。** 面板来自已停止维护的 Quandl WIKI 文件，因此数据截至 2018 年，本 Notebook 中的内容不会
# 延伸到该日期之后。代码使用 ticker 标识，而 ticker 在退市后可能被复用；因此，同一 ticker 下的长时间历史并不
# 能证明它属于同一家连续经营的公司。此外，本 Notebook 没有全面核验调整后价格列：`02_corporate_actions` 会用
# 一个具体案例进行检查，`15_survivorship_bias_detection` 则会指出检查在哪些地方未能通过。
#
# **下一步**：`02_corporate_actions` 会用一个具体案例验证 `adj_*` 列背后的调整因子；
# `15_survivorship_bias_detection` 则基于覆盖范围的发现，研究忽略退出代码的回测会偏离多少。
# **书中对应内容**：§2.2。
