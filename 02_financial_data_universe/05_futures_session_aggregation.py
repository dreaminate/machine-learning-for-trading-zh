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
# # 期货交易时段聚合：从小时频到日频
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：把 Databento 的 UTC 小时频连续期货 bar 转换为按交易时段划分的日频 bar，
# 以美国中部时间下午 4 点作为 CME 交易日边界，并使用比例回溯调整消除换月造成的价格跳空。
#
# **学习目标**：
#
# - 理解 CME 交易时段日期与 UTC 自然日的区别，以及周日晚间的 bar 为什么计入周一。
# - 对连续合约应用比率（乘法）后复权，使换月前后的百分比收益保持一致。
# - 将全部 30 个品种及各自成交最活跃的三个合约的小时 bar，按正确交易时段聚合为日 OHLCV，并记录每根 bar 对应的挂牌合约及合约月份。
#
# **书中对应内容**：§2.2，“The asset-class market data landscape”中的期货部分。`06_futures_continuous` 会
# 比较不同复权方法。
#
# **前置条件**：`data` 包在 `PYTHONPATH` 中，`ML4T_DATA_PATH/futures/market/continuous/` 下已有小时连续合约 parquet 和 `contract_symbols.parquet` 合约代码表，均由 `data/futures/market/download.py` 写入。比率复权与 Panama 复权的教学说明见 [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
"""按 CME 交易时段将小时频期货数据聚合为日频 bar。"""

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_cme_futures
from data.futures.contracts import attach_contracts, load_contract_symbols
from data.futures.roll import roll_factors
from utils import ML4T_DATA_PATH
from utils.paths import REPO_ROOT, get_chapter_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt


def _rel(path):
    """相对于仓库的显示路径，避免在输出中出现机器的绝对路径。"""
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


# %% [markdown]
# <a id="where-the-aggregated-bars-are-written"></a>
#
# ### 聚合后的 bar 写入位置
#
# `WRITE_TO_DATA=1` 会将规范日频 Parquet 文件写入 `ML4T_DATA_PATH`，供后续章节和案例研究读取。默认情况下，
# 文件会写入本章专属的输出目录，因此运行本 Notebook 以了解其工作方式时，不会覆盖所有下游流程依赖的数据。

# %% tags=["parameters"]
WRITE_TO_DATA = os.environ.get("WRITE_TO_DATA", "0") == "1"

# %%
OUTPUT_DIR = (
    ML4T_DATA_PATH / "futures" / "market" / "continuous" / "daily"
    if WRITE_TO_DATA
    else get_chapter_dir(2) / "output" / "futures_daily"
)

# %% [markdown]
# <a id="1-cme-session-boundaries"></a>
#
# ## 1. CME 交易时段边界
#
# <a id="session-definition"></a>
#
# ### 交易时段定义
#
# CME Globex 采用以下时间安排：
# - **开盘**：美国中部时间周日下午 5 点，对应周一交易时段；
# - **收盘**：美国中部时间下午 4 点，以收盘日确定交易时段日期；
# - **每日维护**：美国中部时间下午 4 至 5 点，休市 1 小时。
#
# <a id="why-this-matters"></a>
#
# ### 为什么不能按 UTC 日历日聚合
#
# 若按 UTC 午夜划分日历日，同一个交易时段会被拆到两天，生成错误的日频 bar：
#
# | 聚合方式 | 周日 23:00 UTC | 周一 15:00 UTC |
# |----------|------------------|-----------------|
# | **日历日（错误）** | 周日 | 周一 |
# | **CME 交易时段（正确）** | 周一 | 周一 |
#
# 两根 bar 都属于周一交易时段，该时段于周一下午 4 点（CT）结束。

# %%
# 时区常量
CT = ZoneInfo("America/Chicago")
UTC = ZoneInfo("UTC")

# CME 交易时段在美国中部时间下午 4 点结束
SESSION_END_HOUR_CT = 16  # 16:00


def assign_cme_session_date(ts: datetime) -> datetime:
    """
    为 UTC 时间戳分配 CME 交易时段日期。

    交易时段日期取该时段结束时的日期，即美国中部时间下午 4 点所在日期。
    周日 23:00 UTC 的 bar 属于周一交易时段。

    CME 在周五美国中部时间下午 4 点收盘，周日下午 5 点重新开盘。
    周五下午 4 点后的 bar 仍归入周五，不能滚入周六。

    参数：
        ts：UTC 时间戳

    返回：
        交易时段日期，类型为不含时间部分的 date
    """
    # 转换为美国中部时间
    ts_ct = ts.astimezone(CT)

    # 下午 4 点后通常归入下一交易日
    if ts_ct.hour >= SESSION_END_HOUR_CT:
        candidate = ts_ct.date() + timedelta(days=1)
        # 周五下午 4 点后仍保留为周五，因为不存在周六交易时段
        # isoweekday：周一=1，周五=5，周六=6
        if candidate.isoweekday() == 6:  # 周六
            candidate = ts_ct.date()  # 保留为周五
        session_date = candidate
    else:
        session_date = ts_ct.date()

    return session_date


# %%
# 快速检查
test_times = [
    datetime(2024, 1, 7, 23, 0, tzinfo=UTC),  # 周日 23:00 UTC = 周日 17:00 CT -> 周一
    datetime(2024, 1, 8, 15, 0, tzinfo=UTC),  # 周一 15:00 UTC = 周一 09:00 CT -> 周一
    datetime(2024, 1, 8, 22, 0, tzinfo=UTC),  # 周一 22:00 UTC = 周一 16:00 CT -> 周二
    datetime(2024, 1, 12, 22, 0, tzinfo=UTC),  # 周五 22:00 UTC = 周五 16:00 CT -> 周五，而非周六
]

print("Session Assignment Examples:")
for ts in test_times:
    ts_ct = ts.astimezone(CT)
    session = assign_cme_session_date(ts)
    print(f"  {ts} ({ts_ct.strftime('%a %I:%M %p CT')}) -> Session: {session}")

# %% [markdown]
# <a id="2-load-hourly-continuous-data"></a>
#
# ## 2. 读取小时频连续合约数据
#
# 从 Databento 小时频数据中读取全部品种与期限。

# %%
hourly = load_cme_futures(continuous=True, frequency="hourly")
products = sorted(hourly["product"].unique().to_list())

print(f"Loaded {len(hourly):,} hourly bars")
print(f"Products: {hourly['product'].n_unique()}")
print(f"Tenors: {sorted(hourly['tenor'].unique().to_list())}")
print(f"Date range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}")
print(f"Available products: {', '.join(products)}")

# %% [markdown]
# ### 每根 bar 对应哪个合约
#
# Databento 的 `ES.v.0`、`ES.v.1`、`ES.v.2` 按每日成交量为挂牌合约排序。因此 `tenor` 表示成交量排名。临近换月时，即将到期的合约通常已失去成交量首位，`tenor` 1 可能比 `tenor` 0 更早到期。计算 carry、两期限的斜率及时间间隔时，都需要知道具体合约。
#
# 每根 bar 携带来源合约的 `instrument_id`。Databento 会跨时期复用编号，因此映射表在指定日期区间内将编号映射到交易所代码，再由代码的月份和年份标记确定合约月份。例如 2011 年 bar 上的 `ESH1` 表示 2011 年 3 月合约。

# %%
hourly = attach_contracts(hourly, load_contract_symbols())
hourly.filter(pl.col("product") == "ES").select(
    "timestamp", "product", "tenor", "raw_symbol", "contract_month", "close", "volume"
).head(9)

# %%
# 统计成交量排序将远月放在近月前面的频率。
rank_order = (
    hourly.group_by("product", pl.col("timestamp").dt.date().alias("date"), "tenor")
    .agg(pl.col("contract_month").last())
    .pivot(on="tenor", index=["product", "date"], values="contract_month")
    .drop_nulls(["0", "1"])
)
inverted = (rank_order["1"] < rank_order["0"]).mean()
print(f"Product-days with tenors 0 and 1: {len(rank_order):,}")
print(f"  tenor 1 expires before tenor 0 on {inverted:.1%} of them")

# %% [markdown]
# <a id="3-assign-session-dates"></a>
#
# ## 3. 分配交易时段日期
#
# 使用 Polars 表达式高效生成 `session_date` 列。


# %%
def add_session_date(df: pl.DataFrame) -> pl.DataFrame:
    """根据 CME 交易时段边界添加 `session_date` 列。

    周五美国中部时间下午 4 点后的 bar 仍归入周五，因为 CME 没有周六交易时段。
    """
    return (
        df.with_columns(pl.col("timestamp").dt.convert_time_zone("America/Chicago").alias("ts_ct"))
        .with_columns(
            pl.col("ts_ct").dt.date().alias("_ct_date"),
            (pl.col("ts_ct").dt.hour() >= SESSION_END_HOUR_CT).alias("_after_close"),
            # isoweekday：周一=1，周五=5，周六=6，周日=7
            (pl.col("ts_ct").dt.weekday() == 5).alias("_is_friday"),
        )
        .with_columns(
            # 下午 4 点后归入下一日；周五例外，因为没有周六交易时段
            pl.when(pl.col("_after_close") & ~pl.col("_is_friday"))
            .then(pl.col("_ct_date") + pl.duration(days=1))
            .otherwise(pl.col("_ct_date"))
            .alias("session_date")
        )
        .drop("ts_ct", "_ct_date", "_after_close", "_is_friday")
    )


# %%
hourly_with_sessions = add_session_date(hourly)

print("Session dates assigned (ES sample):")
hourly_with_sessions.filter(pl.col("product") == "ES").select(
    "timestamp", "session_date", "product", "tenor", "close", "volume"
).head(15)

# %% [markdown]
# 检查 ES 近月合约的一个日历日：`timestamp < 2024-01-08 22:00 UTC` 的 bar 对应
# session_date 2024-01-08；22:00 UTC，即 16:00 CT 收盘时刻及之后的 bar，对应
# session_date 2024-01-09。

# %%
(
    hourly_with_sessions.filter(
        (pl.col("product") == "ES")
        & (pl.col("tenor") == 0)
        & (pl.col("timestamp").dt.date() == pl.lit("2024-01-08").str.to_date())
    )
    .sort("timestamp")
    .select("timestamp", "session_date", "close", "volume")
)

# %% [markdown]
# 从逐笔时间序列上更容易看清这一点。下图展示了 ES 近月合约连续四天的小时收盘价，并根据每根 bar 所属的
# 美国中部时间交易时段着色。周五交易时段于 16:00 CT 结束；周六没有交易时段；周日 17:00 CT 重新开市——
# 周日晚间的 bar 使用的是**周一**的颜色，而不是周日的颜色。每逢周末，日历日期与交易时段日期都会分开。

# %%
_boundary_window = (
    hourly_with_sessions.filter(
        (pl.col("product") == "ES")
        & (pl.col("tenor") == 0)
        & (pl.col("timestamp").dt.date() >= pl.lit("2024-01-05").str.to_date())
        & (pl.col("timestamp").dt.date() <= pl.lit("2024-01-09").str.to_date())
    )
    .with_columns(pl.col("timestamp").dt.convert_time_zone("America/Chicago").alias("ts_ct"))
    .sort("timestamp")
)

_sessions = _boundary_window["session_date"].unique().sort().to_list()
_session_colors = dict(zip(_sessions, ml4t_palette(len(_sessions), categorical=True)))

fig = go.Figure()
for sess in _sessions:
    seg = _boundary_window.filter(pl.col("session_date") == sess)
    fig.add_trace(
        go.Scatter(
            x=seg["ts_ct"].to_list(),
            y=seg["close"].to_list(),
            mode="lines+markers",
            line=dict(color=_session_colors[sess], width=1.5),
            marker=dict(size=5),
            name=str(sess),
        )
    )
fig.update_layout(
    title="Hourly bars coloured by CME session date",
    xaxis_title="Timestamp (Central Time)",
    yaxis_title="ES front-month close",
    height=420,
    legend_title="Session date",
)
show_plotly_with_alt(
    fig,
    "A close-price line over several days in Central Time, coloured by the session each bar "
    "is assigned to. The colour changes at 4 PM rather than at midnight, so a Sunday evening "
    "and the Monday after it carry one colour between them.",
)

# %% [markdown]
# 颜色使交易时段边界清晰可见：周日晚间交易的 bar 使用周一的颜色，因为对应的 CME 交易时段会持续到周一下午。
# 若按日历日期划分，这些 bar 会被单独拆成一个只有几小时夜间交易、其余时间均无数据的日期。

# %% [markdown]
# <a id="3b-ratio-back-adjustment"></a>
#
# ## 3b. 比例回溯调整
#
# Databento 提供的连续合约**未经复权**，因此每次换月时价格都会跳变，跨越该跳变计算出的收益反映的是两份合约
# 之间的价差，而非市场变动。下方的换月表会报告跳变幅度。我们使用 `instrument_id` 检测换月点，并应用
# **比例（乘法）**回溯调整：
#
# 1. 检测序列中相邻行之间 `instrument_id` 发生变化的位置。
# 2. 在**同一小时**计算比例：新合约收盘价 / 旧合约收盘价。
# 3. 向历史方向累乘比例（最近价格保持不变）。
# 4. 将所有 OHLC 价格乘以累计比例。
#
# 第 2 步最容易出错。相邻行不一定代表相邻小时：ES 近月合约可能从旧合约周五上午的最后一根 bar，换到 57 小时后
# 新合约周日晚间的开盘价。如果用新合约开盘价除以旧合约收盘价，比较的就是两个不同日期的价格；复权因子会吸收
# 周末的价格变动，使持仓者实际获得收益的时段在调整后序列中不再显示收益。发生换月时，旧合约最后一个小时对应的
# 下一期限通常也有报价；`data.futures.roll` 会优先使用该时点的价格对，如果不可用则退回到新合约的首小时价格，
# 若两个时点都没有同时报价的合约对，则会明确标记该换月，而不会悄悄混用不同时间的价格。
#
# 比例复权会保留**百分比收益**（这对 IC、动量特征和回测至关重要）。Panama 加法复权则会扭曲较早历史数据的
# 收益，并可能使累计调整幅度较大的商品价格变为负数。
#
# 各复权方法的教学说明见 [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
# 按 `(product, tenor)` 排序并识别换月
hourly_sorted = hourly_with_sessions.sort(["product", "tenor", "timestamp"])

roll_table = roll_factors(hourly_sorted)
roll_ratios = roll_table.select("product", "tenor", "timestamp", "ratio")

print(roll_table.group_by("tenor", "basis").len().sort("tenor", "basis"))

print(f"Roll transitions detected: {len(roll_ratios)}")
print(f"Products with rolls: {roll_ratios['product'].n_unique()}")

# 仅看近月：远月期限换月更频繁，因为成交量较低会让成交量领先合约反复切换；混合不同期限会高估近月换月次数。
es_rolls = roll_ratios.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0)).sort(
    "timestamp"
)
print(f"ES front-month roll ratios ({len(es_rolls)} rolls):")
es_rolls.select("timestamp", "ratio").head(10)

# %% [markdown]
# <a id="ratio-back-adjustment-function"></a>
#
# ### 比例回溯调整函数
#
# 对每个 `(product, tenor)` 组向历史方向递推并累乘换月比例，得到全部 OHLC 价格的累计乘数。


# %%
def ratio_adjust(group: pl.DataFrame) -> pl.DataFrame:
    """对单个 `(product, tenor)` 组应用比例回溯调整。"""
    group = group.sort("timestamp")

    # 取得当前组的换月比例
    group_rolls = roll_ratios.filter(
        (pl.col("product") == group["product"][0]) & (pl.col("tenor") == group["tenor"][0])
    ).select("timestamp", "ratio")

    if len(group_rolls) == 0:
        return group.with_columns(pl.lit(1.0).alias("_cumulative_ratio"))

    # 合并换月比例
    group = group.join(group_rolls, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 累计比例为全部未来换月比例的乘积，即反向 cumprod。
    # 换月前的 bar 需要乘以该比例；换月当期及之后不调整。
    n = len(group)
    ratios = group["ratio"].to_numpy()
    adj = np.ones(n)
    cumulative = 1.0
    for i in range(n - 1, -1, -1):
        adj[i] = cumulative
        if ratios[i] != 1.0:
            cumulative *= ratios[i]

    return group.with_columns(pl.Series("_cumulative_ratio", adj)).drop("ratio")


# %%
# 逐组应用复权
adjusted_groups = []
products_tenors = hourly_sorted.select("product", "tenor").unique().sort("product", "tenor")
n_groups = len(products_tenors)

for i, row in enumerate(products_tenors.iter_rows(named=True)):
    group = hourly_sorted.filter(
        (pl.col("product") == row["product"]) & (pl.col("tenor") == row["tenor"])
    )
    adjusted = ratio_adjust(group)
    adjusted_groups.append(adjusted)
    if (i + 1) % 30 == 0 or i == n_groups - 1:
        print(f"  Adjusted {i + 1}/{n_groups} groups")

hourly_adjusted = pl.concat(adjusted_groups)

# %% [markdown]
# <a id="two-price-series-and-no-unlabelled-one"></a>
#
# ### 两种价格序列，不提供未标注的价格列
#
# 比例复权会保留同一期限内的收益率，但会改变价格水平。因此，读者可能希望从该数据框中获得的两类信息不能放在
# 同一个价格列中。
#
# - `adj_*` 是换月连续的价格序列，用于计算收益、动量、波动率和标签。
# - `raw_*` 是实际报价价格，用于计算持有收益、期限结构、换月收益、名义金额和成本，因为这些量都要比较同一
#   时点的不同合约。
#
# 对调整后的近月和远月价格水平求差，得到的是累积换月历史，而不是期限曲线形状；结果看起来仍然像一个合理数值，
# 但含义已经错误。因此，该数据框同时提供两种价格序列，并保留 `cum_ratio`，使它们满足
# `adj_close == raw_close * cum_ratio`。数据框不提供未加前缀的 `open`/`high`/`low`/`close` 列，
# 使用者必须明确选择所需口径。

# %%
hourly_adjusted = hourly_adjusted.with_columns(
    pl.col("open").alias("raw_open"),
    pl.col("high").alias("raw_high"),
    pl.col("low").alias("raw_low"),
    pl.col("close").alias("raw_close"),
)

# 调整后的 OHLC（乘以累计比例，不做加法调整）。
hourly_adjusted = hourly_adjusted.with_columns(
    (pl.col("open") * pl.col("_cumulative_ratio")).alias("adj_open"),
    (pl.col("high") * pl.col("_cumulative_ratio")).alias("adj_high"),
    (pl.col("low") * pl.col("_cumulative_ratio")).alias("adj_low"),
    (pl.col("close") * pl.col("_cumulative_ratio")).alias("adj_close"),
).drop("open", "high", "low", "close")

print(f"\nRatio adjustment applied to {len(hourly_adjusted):,} hourly bars")

# 查看 ES 近月合约的复权幅度
es_adj = hourly_adjusted.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0)).sort(
    "timestamp"
)
print(
    f"ES front month cumulative ratio range: "
    f"{es_adj['_cumulative_ratio'].min():.4f} to {es_adj['_cumulative_ratio'].max():.4f}"
)

# %% [markdown]
# 并排比较最容易观察复权效果。上方面板绘制 ES 近月合约原始（未复权）收盘价和比例复权序列；两者在右侧重合
# （近期价格是锚点），向历史方向回溯时则随着每次换月比例累积而逐渐分开。下面的面板显示累计乘数——每个向下
# 的台阶都代表同一小时内新合约的交易价格低于旧合约。原始价格会将这些换月价差体现为虚假收益；调整后序列不会。

# %%
es_adj_daily = (
    es_adj.group_by("session_date")
    .agg(
        pl.col("raw_close").last(),
        pl.col("adj_close").last(),
        pl.col("_cumulative_ratio").last().alias("cum_ratio"),
    )
    .sort("session_date")
)
_x = es_adj_daily["session_date"].to_list()

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    row_heights=[0.68, 0.32],
    vertical_spacing=0.06,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["raw_close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["copper"], width=1),
        name="Raw (unadjusted)",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["adj_close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1),
        name="Ratio-adjusted",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=_x,
        y=es_adj_daily["cum_ratio"].to_list(),
        mode="lines",
        line=dict(color=COLORS["slate"], width=1),
        name="Cumulative ratio",
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_hline(y=1.0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
fig.update_layout(
    title="ES front month, raw and ratio-adjusted close",
    height=560,
    legend_title="Price series",
)
fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="Cumulative ratio", row=2, col=1)
fig.update_xaxes(title_text="Session date", row=2, col=1)
show_plotly_with_alt(
    fig,
    "Above, the unadjusted and ratio-adjusted front-month price series over the full "
    "history. The unadjusted line steps at each roll while the adjusted one runs through the "
    "same dates without a break. Below, the cumulative adjustment ratio: a staircase that "
    "changes only on roll dates and stays close to one.",
)

# %% [markdown]
# 下方聚合将使用调整后的小时数据框，并保留 `cum_ratio`，以便原始价格和调整后价格能够相互核对。

# %%
hourly_with_sessions = hourly_adjusted.rename({"_cumulative_ratio": "cum_ratio"})

# %% [markdown]
# ## 4. 聚合为日频 OHLCV
#
# 按交易时段边界将小时 bar 聚合为日频。调整后序列（`adj_*`）和原始序列（`raw_*`）使用相同方法聚合：
# - **开盘价**：第一根 bar 的开盘价。
# - **最高价**：所有 bar 最高价的最大值。
# - **最低价**：所有 bar 最低价的最小值。
# - **收盘价**：最后一根 bar 的收盘价。
# - **成交量**：所有 bar 的成交量之和。
#
# 合约列（`instrument_id`、`raw_symbol`、`contract_month`）取最后一根 bar 的值，因此切换合约的当天，它们对应 `raw_close` 所属的合约。
# in.

# %%
# 按 session_date、product、tenor 聚合为日频。
daily = (
    hourly_with_sessions.sort(["product", "tenor", "timestamp"])
    .group_by(["session_date", "product", "tenor"])
    .agg(
        [
            pl.col("adj_open").first(),
            pl.col("adj_high").max(),
            pl.col("adj_low").min(),
            pl.col("adj_close").last(),
            pl.col("raw_open").first(),
            pl.col("raw_high").max(),
            pl.col("raw_low").min(),
            pl.col("raw_close").last(),
            pl.col("cum_ratio").last(),
            pl.col("instrument_id").last(),
            pl.col("raw_symbol").last(),
            pl.col("contract_month").last(),
            pl.col("volume").sum(),
            pl.len().alias("bar_count"),
            pl.col("timestamp").min().alias("session_start"),
            pl.col("timestamp").max().alias("session_end"),
        ]
    )
    .sort(["product", "tenor", "session_date"])
)

print(f"Daily bars: {len(daily):,}")
print(f"Products: {daily['product'].n_unique()}")
print(f"Session date range: {daily['session_date'].min()} to {daily['session_date'].max()}")

# %%
es_daily = daily.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0))
print("ES front month daily bars (first 20 sessions):")
es_daily.select(
    "session_date", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "bar_count"
).head(20)

# %% [markdown]
# <a id="5-validate-aggregation"></a>
#
# ## 5. 检验聚合结果
#
# 日频数据框上有两项值得测量的内容，它们验证的是不同方面。
#
# **每个交易时段的 bar 数量**确实能提供有用信息：它表示生成每根日频 bar 时用了多少小时 bar，其分布可以说明
# 哪些时段较短以及原因。
#
# **OHLC 不变量**则不是这样。这里的每个日频价格都是从一根小时 bar 中选出的，而不是由多根 bar 计算得出：
# 开盘价取时段内第一根 bar 的开盘价，收盘价取最后一根 bar 的收盘价，最高价取小时最高价的最大值，最低价取小时
# 最低价的最小值。因此，只要每根小时 bar 都满足 low ≤ open、close ≤ high，日频 bar 就会继承这一性质——
# 时段内最低价不高于第一根 bar 的最低价，而后者不高于其开盘价。下方检查无法发现错误的聚合方式；它能发现的是
# 输入小时 bar 已经损坏，或后续编辑将选取值改成了算术计算。由于这些关系是精确关系而非近似关系，任何越界都是
# 一个发现。

# %%
bar_counts = daily.group_by("bar_count").len().sort("bar_count")
typical_sessions = daily.filter(pl.col("bar_count").is_between(20, 24))
print(f"Typical sessions (20-24 bars): {len(typical_sessions):,} / {len(daily):,}")

# 高亮众数（最常见）分组；完整的 23 小时交易时段占主导。
_modal_bars = bar_counts.sort("len", descending=True)["bar_count"][0]
fig = go.Figure(
    go.Bar(
        x=bar_counts["bar_count"].to_list(),
        y=bar_counts["len"].to_list(),
        marker_color=[
            COLORS["amber"] if bc == _modal_bars else COLORS["slate"]
            for bc in bar_counts["bar_count"].to_list()
        ],
    )
)
fig.add_annotation(
    x=_modal_bars,
    y=bar_counts.filter(pl.col("bar_count") == _modal_bars)["len"][0],
    text=f"{_modal_bars}-hour session",
    showarrow=True,
    arrowhead=2,
    yshift=6,
)
fig.update_layout(
    title="Hourly bars per session",
    xaxis_title="Hourly bars in the session",
    yaxis_title="Number of daily bars",
    height=420,
    showlegend=False,
    xaxis=dict(dtick=2),
)
show_plotly_with_alt(
    fig,
    "A histogram of how many hourly bars each daily session contains. One column towers over "
    "the rest at the full-length session, with a thin tail of shorter sessions to its left.",
)

# %% [markdown]
# 一个分组占据主导：完整长度的交易时段是最常见情况，其左侧的每个较短时段都有原因——节假日、半日市，或成交
# 太稀疏、一天中有部分时间没有成交的远月期限。尾部数量虽少，但仍值得显示，因为只有少数 bar 的时段所生成的
# 日频 bar，其最高价和最低价信息量远低于其他时段。

# %%
# 检查 OHLC 不变量
ohlc_check = daily.with_columns(
    [
        (pl.col("adj_low") <= pl.col("adj_open")).alias("low_le_open"),
        (pl.col("adj_low") <= pl.col("adj_close")).alias("low_le_close"),
        (pl.col("adj_high") >= pl.col("adj_open")).alias("high_ge_open"),
        (pl.col("adj_high") >= pl.col("adj_close")).alias("high_ge_close"),
    ]
)

print(f"OHLC invariants over {len(ohlc_check):,} daily bars:")
for col in ["low_le_open", "low_le_close", "high_ge_open", "high_ge_close"]:
    breaches = int((~ohlc_check[col]).sum())
    status = "[OK]" if breaches == 0 else "[FAIL]"
    print(f"  {status} {col}: {breaches} breaches")

# %% [markdown]
# <a id="6-coverage-summary"></a>
#
# ## 6. 数据覆盖概览
#
# 按品种汇总日频数据覆盖情况。

# %%
# 按品种统计覆盖情况
coverage = (
    daily.group_by("product")
    .agg(
        [
            pl.col("session_date").min().alias("start_date"),
            pl.col("session_date").max().alias("end_date"),
            pl.len().alias("total_bars"),
            pl.col("tenor").n_unique().alias("tenors"),
        ]
    )
    .sort("product")
)

print("Daily data coverage by product:")
coverage

# %%
tenor_coverage = (
    daily.group_by("tenor")
    .agg(
        pl.col("product").n_unique().alias("products"),
        pl.len().alias("total_bars"),
    )
    .sort("tenor")
)
print("Coverage by tenor:")
tenor_coverage

# %% [markdown]
# <a id="7-save-daily-data"></a>
#
# ## 7. 保存日频数据
#
# 保存按交易时段聚合的日频数据，供后续使用。

# %%
# 创建输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存合并后的日频文件
output_path = OUTPUT_DIR / "continuous_daily.parquet"
daily.write_parquet(output_path)
roll_table.write_parquet(OUTPUT_DIR / "roll_factors.parquet")
print(f"Saved: {_rel(output_path)}")
print(f"Size: {output_path.stat().st_size / 1e6:.1f} MB")

# %%
# 同时按品种分别保存，便于读取
per_product_dir = OUTPUT_DIR / "by_product"
per_product_dir.mkdir(exist_ok=True)

for product in products:
    product_df = daily.filter(pl.col("product") == product)
    product_path = per_product_dir / f"{product}.parquet"
    product_df.write_parquet(product_path)

print(f"\nSaved per-product files to: {_rel(per_product_dir)}/")
print(f"Products: {len(products)}")

# %% [markdown]
# <a id="8-using-the-daily-data"></a>
#
# ## 8. 使用日频数据
#
# 日频数据现在可通过 `load_cme_futures()` 读取；`daily` 是默认频率。该 loader 定义在
# `data/__init__.py`，后续章节可直接调用。

# %%
es_nq_2024 = (
    pl.read_parquet(OUTPUT_DIR / "continuous_daily.parquet")
    .filter(
        pl.col("product").is_in(["ES", "NQ"])
        & (pl.col("tenor") == 0)
        & (pl.col("session_date") >= pl.lit("2024-01-01").str.to_date())
        & (pl.col("session_date") <= pl.lit("2024-12-31").str.to_date())
    )
    .sort("session_date", "product")
)
print(f"ES + NQ front month, 2024: {len(es_nq_2024)} daily bars")
es_nq_2024.head(10)

# %% [markdown]
# ## 要点
#
# 1. **CME 时段于中部时间下午 4 点结束**。日期取时段结束日，因此周日晚间交易计入周一。
# 2. **按交易时段聚合。** 按 UTC 日期分组会将一个时段拆到两行，使日 OHLC 来自两个时段。结果表面正常，下游却无法恢复原本的时段。
# 3. **先按品种和 tenor 做比率后复权，再聚合。** 若顺序相反，日最高价和最低价可能来自换月两侧。此段历史的累计比率接近一，符合流动合约按季度换月的特征。
# 4. **时段长度的众数代表完整交易日，其余情况需要解释。** 短时段可能来自节假日、半日交易或成交稀少的远月合约。绘制分布能保留需要解释的尾部。
# 5. **应明确检查能发现什么。** 日 OHLC 的不变量来自四次取值操作，对合法小时输入自然成立。这些检查能发现异常输入 bar，或今后误将取值改成计算的修改。
# 6. **`tenor` 按成交量排名，期限曲线按合约月份排序。** 日面板保存每行价格所属合约，使期限特征能确定两个价格的到期顺序和时间间隔。
#
# ## 后续内容
#
# - [`06_futures_continuous`](06_futures_continuous.ipynb)：换月识别，以及 Panama、
#   日历等其他调整方法。
# - **第 8 章**：基于日频期货数据进行特征工程。
# - **第 16 章**：使用交易时段正确的收益率进行回测。
