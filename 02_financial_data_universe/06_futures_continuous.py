# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 构造期货连续合约
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：从逐个到期的单合约构造期货连续价格序列，包括识别换月、比较原始价格、
# Panama 加法回溯调整和比例乘法回溯调整，并与供应商构造的连续合约序列进行对照。
#
# **学习目标**：
#
# - 根据成交量识别近月合约和换月日期，并使用禁止回切约束避免虚假切换。
# - 应用 Panama 加法回溯调整，保持换月前后以美元计量的 P&L 连续。
# - 应用比例乘法回溯调整，保持换月前后百分比收益率连续。
# - 将自建连续价格与 Databento 预构建序列对照，并量化差异。
#
# **书中对应内容**：§2.2，“The asset-class market data landscape”中的期货部分。本节的方法比较为其中的工程决策
# 提供依据：同时保存原始合约历史和一种或多种连续合约变体。
#
# **前置条件**：`data` 包在 `PYTHONPATH` 中，单独 ES 合约位于 `ML4T_DATA_PATH/futures/market/individual/ES/data.parquet`，合约定义位于 `ML4T_DATA_PATH/futures/market/contract_definitions.parquet`。两者都由 `data/futures/market/databento_individual.py` 下载，定义使用 `--definitions`。

# %%
"""构造期货连续合约。"""

import re
from datetime import UTC, datetime, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_cme_futures
from utils import ML4T_DATA_PATH
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="two-declared-parameters"></a>
#
# ### 两个已声明参数
#
# `MIN_OUTRIGHT_PRICE` 用于区分单边合约与日历价差。CME 同时挂牌这两类合约；价差合约按月份之间的价格差交易，
# 而非按指数点位交易，因此可以通过最低价格阈值将两者区分，无需额外的合约类型字段。对于价格较高的指数，应
# 提高阈值；对于价格较低的指数，则应降低阈值。
#
# `CALENDAR_ROLL_SESSIONS_BEFORE` 指日历换月法提前多少个交易时段切换到下一合约，按**交易时段**而非自然日
# 计数。对股指期货而言，五个交易时段是较保守的提前量；计数单位在这里很重要：每份 ES 合约都在周五到期，
# 因此到期前五个自然日会落在前一个周日，并将切换时间推迟到周一。
#
# 这两个参数都在此处声明，以便 Papermill 在 CI 中覆盖它们，也避免下文再次重复设置默认值。

# %% tags=["parameters"]
MIN_OUTRIGHT_PRICE = 500.0
CALENDAR_ROLL_SESSIONS_BEFORE = 5

# %% [markdown]
# <a id="1-understanding-the-data"></a>
#
# ## 1. 理解数据结构
#
# <a id="loading-the-individual-contracts"></a>
#
# ### 加载单个合约

# %%
es_individual = load_cme_futures(products=["ES"], frequency="hourly", continuous=False)

print(f"Individual contracts: {es_individual.shape}")
print(f"Unique contracts (by instrument_id): {es_individual['instrument_id'].n_unique()}")
print(f"Date range: {es_individual['timestamp'].min()} to {es_individual['timestamp'].max()}")
print("Sample:")
es_individual.head()

# %% [markdown]
# <a id="the-bar-length-is-in-the-data-not-in-the-argument-name"></a>
#
# ### bar 周期由数据决定，而非由参数名称决定
#
# `frequency="hourly"` 会选择按单合约保存的原始数据，而不是 `05_futures_session_aggregation` 写出的按
# 交易时段聚合的日频文件。这个参数并不保证返回小时 bar；对于单个合约，实际返回的也不是小时 bar：Databento
# 以日频采集了这条数据流。采集文件会通过 `rtype` 记录 bar 周期——34 表示小时 bar，35 表示日 bar——因此可以
# 直接检查数据框，而不是根据参数名称作假设；相邻时间戳之间的众数间隔也能独立确认结果。
#
# 这会影响本 Notebook 后续内容。验证部分会将我们构建的序列与供应商连续合约比较，而供应商的序列*确实是小时频*。
# 如果没有注意到这一点，仅按时间戳进行连接，就会悄悄将一整天的数据与其中一个小时的数据配对。

# %%
_RTYPE_BAR = {32: "1 second", 33: "1 minute", 34: "1 hour", 35: "1 day"}


def describe_bars(frame: pl.DataFrame, label: str) -> None:
    """报告数据框声明的 bar 周期和实际观测到的时间间隔。"""
    codes = frame["rtype"].unique().to_list()
    declared = ", ".join(_RTYPE_BAR.get(c, f"rtype {c}") for c in sorted(codes))
    stamps = frame.select("timestamp").unique().sort("timestamp")["timestamp"]
    modal_gap = stamps.diff().drop_nulls().value_counts().sort("count", descending=True)[0, 0]
    print(f"{label}: declared {declared}; most common gap between timestamps {modal_gap}")


describe_bars(es_individual, "individual ES contracts")

# %%
contract_stats = (
    es_individual.group_by("instrument_id")
    .agg(
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("trading_days"),
    )
    .sort("first_trade", "instrument_id")
)

print(f"Contracts: {len(contract_stats)} (sorted by first trade)")
contract_stats.head(10)

# %% [markdown]
# <a id="reading-a-contract-symbol"></a>
#
# ### 解读合约代码
#
# CME 合约代码依次由品种代码、月份代码和年份代码组成：
#
# - H = 3 月，M = 6 月，U = 9 月，Z = 12 月（标准季度周期）
# - F = 1 月，G = 2 月，J = 4 月，K = 5 月，N = 7 月，Q = 8 月，V = 10 月，X = 11 月
#
# 月份代码没有歧义。**年份代码则有歧义**；本 Notebook 读取的合约定义文件只用一位数字表示年份代码。`ESM1`
# 表示年份以 1 结尾的某一年的 6 月合约；如果历史跨度足够长，该年份可能是 2001、2011、2021 或 2031。代码本身
# 没有说明具体是哪一年。若解析器假定年份代码只有两位，并在前面补位，就会将 `ESM1` 误读为 2001 年 6 月合约。
#
# 下一个单元会在当前文件上量化这一假设造成的影响，而不是只断言它有问题。

# %%
_MONTH_CODES = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}
_SYMBOL_RE = re.compile(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d+)$")


def parse_contract_symbol(symbol: str) -> dict:
    """将合约代码拆分为代码本身能够确定的组成部分。

    品种代码和交割月份都可以由代码完全确定。年份则无法确定，因此这里只返回原始数字，年代需要从其他地方获取。
    """
    match = _SYMBOL_RE.match(symbol)
    if not match:
        raise ValueError(f"Cannot parse symbol: {symbol}")
    product, month_code, year_code = match.groups()
    return {
        "product": product,
        "month_code": month_code,
        "month": _MONTH_CODES[month_code],
        "year_code": year_code,
    }


def naive_year(year_code: str) -> int:
    """两位数年份的假设，仅用于在下文量化其影响。"""
    year = int(year_code)
    return year + 2000 if year < 50 else year + 1900


# %%
defn_path = ML4T_DATA_PATH / "futures" / "market" / "contract_definitions.parquet"
contract_defs = pl.read_parquet(defn_path).filter(pl.col("product") == "ES")
contract_df = (
    pl.DataFrame([parse_contract_symbol(s) for s in contract_defs["symbol"]])
    .hstack(contract_defs.select("symbol", "expiration"))
    .with_columns(
        pl.col("expiration").dt.year().alias("year"),
        pl.col("year_code").map_elements(naive_year, return_dtype=pl.Int64).alias("naive_year"),
    )
    .sort("expiration")
)

_year_code_widths = sorted({len(c) for c in contract_df["year_code"]})
_wrong = contract_df.filter(pl.col("naive_year") != pl.col("year"))
_reused = contract_df.group_by("symbol").len().filter(pl.col("len") > 1).height
print(f"ES contract definitions: {contract_df.height} contracts")
print(f"Symbols that name two different contracts in this file: {_reused}")
print(f"Year codes in this file are {_year_code_widths} digit(s) wide")
print(
    f"Contracts the two-digit-year assumption dates to the wrong decade: "
    f"{_wrong.height} of {contract_df.height}"
)
print("The delivery month it reads off the symbol is right for every one of them.")
contract_df.select("symbol", "month_code", "month", "naive_year", "year", "expiration").head(10)

# %% [markdown]
# 对文件中的每份合约而言，这个假设都不正确。打印出的表格展示了这种错误为何容易被忽略：`naive_year` 和
# `expiration` 位于同一行，却彼此矛盾；而数据框表面上并没有缺失或为空。
#
# 单位年份代码没有十年位，仅凭代码无法消除歧义。到期日期跨度超过十年的文件会让两个不同合约使用同一代码。这里以 `expiration` 为准，并从中读取 `year`；合约由代码与到期日期共同标识。没有定义文件时，下一节从价格历史恢复相同信息。

# %% [markdown]
# <a id="recovering-expiration-from-the-price-history"></a>
#
# ### 从价格历史中恢复到期日期
#
# 合约定义文件按代码提供到期日期，价格 bar 则以 `instrument_id` 为键。两个文件都不包含对方的键，因此无法
# 将它们连接起来；而下方的日历换月法需要为 bar 中的*每份合约*提供到期日期。
#
# 即使没有合约定义文件，也可以恢复到期日期。期货合约终止后便不再产生报价，因此合约最后一次交易的日期就是其
# 最后交易日。这是观测结果，而非规则本身；因此值得将它与规则预测进行核验：ES 在交割月第三个星期五到期，所以
# 每份合约的最后交易日都应为 15 日至 21 日之间的一个星期五。

# %%
contract_life = (
    es_individual.filter(pl.col("close") >= MIN_OUTRIGHT_PRICE)
    .with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("instrument_id")
    .agg(
        pl.col("date").min().alias("first_trade"),
        pl.col("date").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("sessions"),
    )
    .sort("last_trade")
)

_liquid = contract_life.filter(pl.col("total_volume") >= pl.col("total_volume").median())
_third_friday = _liquid.filter(
    (pl.col("last_trade").dt.weekday() == 5) & (pl.col("last_trade").dt.day().is_between(15, 21))
)
# ES 在交割月第三个星期五到期。最后一次报价落在这一天的合约，其观测结束日期才是真正的到期日；其他合约只是
# 停止了交易。
scheduled_contracts = contract_life.filter(
    (pl.col("last_trade").dt.weekday() == 5) & (pl.col("last_trade").dt.day().is_between(15, 21))
)
_all_third_friday = scheduled_contracts
print(f"Outright contracts with a price history: {contract_life.height}")
print(
    f"Ending on the third Friday of their month: {_all_third_friday.height} of "
    f"{contract_life.height} overall, {_third_friday.height} of {_liquid.height} among those "
    f"with above-median volume"
)
contract_life.filter(pl.col("total_volume") >= pl.col("total_volume").quantile(0.9)).sort(
    "last_trade"
).head(10)

# %% [markdown]
# 对有实际成交量的合约，该规则无一例外地成立；换月逻辑关注的正是这一类合约。它并不适用于所有合约，这也在
# 预期之中：不符合规则的合约是成交稀疏的远月挂牌合约，其最后报价日期只是最后一位参与者失去兴趣的那一天，
# 根本不是到期日。
#
# 因此，结果应按两个样本群体分别报告计数，而不应将其表述为一条普遍规则。若说“最后交易日就是到期日”，对于
# 整个文件而言是错误的，但对 Notebook 实际使用的那部分数据而言又是正确的；两者之间的差异正是需要分组计数的
# 原因。

# %% [markdown]
# <a id="2-roll-detection"></a>
#
# ## 2. 换月识别
#
# “换月”是指从近月合约切换到下一合约。常用方法包括：
#
# 1. **基于成交量**：次月合约日成交量超过近月时换月；
# 2. **基于持仓量**：次月合约持仓量超过近月时换月；
# 3. **固定日程**：到期前 N 天换月，例如到期月第一个星期四。
#
# 我们先实现基于成交量的换月，再实现按日历换月，并比较两者。
#
# 全文使用的标识符是 `instrument_id`，而不是上文 `ESH24` 这样的合约代码。价格文件以合约 ID 为键，且没有字段
# 能将其与合约代码表连接起来，因此下方的列按其实际内容命名。


# %%
def identify_front_month(
    individual_df: pl.DataFrame, min_outright_price: float = MIN_OUTRIGHT_PRICE
) -> pl.DataFrame:
    """每天按成交量选取近月合约，并且不再返回已经退出近月序列的合约。"""
    # 日历价差按月份间价格差交易，而非按指数点位交易，因此可以用价格下限将其与单边合约区分开。
    outrights = individual_df.filter(pl.col("close") >= min_outright_price)

    daily_volume = (
        outrights.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["date", "instrument_id"])
        .agg(pl.col("volume").sum().alias("daily_volume"))
    )

    daily_leader = (
        daily_volume.group_by("date")
        .agg(pl.col("instrument_id").sort_by("daily_volume").last().alias("volume_leader"))
        .sort("date")
    )

    # 禁止回切约束：采用新的成交量领先合约后，不再切回已经退出的合约。
    leader_ids = daily_leader["volume_leader"].to_list()
    dates = daily_leader["date"].to_list()
    retired = {leader_ids[0]}
    current_front = leader_ids[0]
    front = [current_front]

    for i in range(1, len(leader_ids)):
        if leader_ids[i] != current_front and leader_ids[i] not in retired:
            current_front = leader_ids[i]
            retired.add(current_front)
        front.append(current_front)

    daily_front = pl.DataFrame(
        {"date": dates, "volume_leader": leader_ids, "front_instrument_id": front}
    )

    bars = individual_df.select("timestamp").unique().sort("timestamp")
    bars = bars.with_columns(pl.col("timestamp").dt.date().alias("date"))
    front_month = bars.join(daily_front, on="date", how="left").drop("date")

    front_month = front_month.with_columns(
        pl.col("front_instrument_id").shift(1).alias("prev_front"),
    ).with_columns(
        (pl.col("front_instrument_id") != pl.col("prev_front")).alias("is_roll"),
    )
    return front_month


# %%
front_months = identify_front_month(es_individual, min_outright_price=MIN_OUTRIGHT_PRICE)
print("Front month identification (2024 sample):")
front_months.filter(pl.col("timestamp") >= datetime(2024, 1, 1, tzinfo=UTC)).head(20)

# %%
roll_dates = front_months.filter(pl.col("is_roll"))
print(f"Roll events detected: {len(roll_dates)}")
print("Most recent 10 rolls:")
roll_dates.tail(10).select("timestamp", "prev_front", "front_instrument_id")

# %% [markdown]
# <a id="what-the-no-rollback-constraint-is-worth"></a>
#
# ### 禁止回切约束的作用
#
# 上方循环用于防止两个合约的日成交量接近时，序列在它们之间来回切换。这是一种可能出现的失效模式，设置防护
# 的代价也很低；同时，这也是一个可以针对当前数据验证的主张：只有在原始成交量领先合约与约束所保持的合约不同
# 的日期，约束才会改变结果。
#
# 这项约束值得通过检查来验证，而不应直接假设其有效，因为它也可能带来反方向的风险。该约束不可逆：一旦错误地
# 采用某个成交量领先合约，序列就会永久跟随它，无法再切回真正的近月合约。

# %%
_disagree = front_months.filter(pl.col("volume_leader") != pl.col("front_instrument_id")).select(
    "timestamp", "volume_leader", "front_instrument_id"
)
print(
    f"Days where the raw volume leader differs from the no-rollback front: "
    f"{_disagree.height} of {front_months.height}"
)
if _disagree.height:
    print(_disagree.head(10))
else:
    print("On this history the constraint never changes the contract selected.")

# %% [markdown]
# 在这段 ES 样本中，约束从未触发：原始成交量领先合约本身已经单调变化，因此启用和不启用约束得到的序列完全
# 相同。该约束仍应保留——实现成本为零，而且在流动性较差的品种上确实能防止来回切换——但本 Notebook 不应声称
# 它在这里使换月日期变得正确，因为在这份数据上它完全没有影响。上方报告的换月日期来自成交量规则本身。

# %% [markdown]
# <a id="rolling-on-the-calendar-instead"></a>
#
# ### 改用日历换月
#
# 另一种方法是忽略成交量，在合约停止交易前固定若干天换月。这种方法可预测、可复现——换月日期可以提前一年
# 发布——而且不依赖供应商可能修订的成交量字段。
#
# 每份合约的最后交易日都是从其自身价格历史中恢复的，因此日历换月法和成交量换月法使用相同的数据框；可以直接
# 比较两者的结果，而不只是比较文字描述。


# %% [markdown]
# 要按交易时段计数，还需要多做一步；这与本 Notebook 前面两次说明的是同一问题。这些日频 bar 以 UTC 日历日期
# 为键，而一个 CME 交易时段会横跨两个 UTC 日期：周一下午结束的交易时段在周日晚间开盘，因此文件中会有一根日期
# 标为周日、包含这几小时开盘交易的 bar。
#
# 如果把每个日期都当作一个交易时段，就会把周日算作交易日；从周五到期日向前数五个“交易时段”，会落在前一个
# 周日而非前一个周五——这与按自然日计数造成的错误完全相同，只是由另一条路径得出。周日 bar 会并入它所属的
# 周一交易时段；下方单元会展示成交量证据，说明它确实属于该时段。


# %%
def session_grid(individual_df: pl.DataFrame) -> pl.DataFrame:
    """为文件中的交易时段编号，并将每个 UTC 日期映射到所属时段。

    日期标为周日的 bar 包含周一交易时段的开盘时段，因此应使用周一的时段编号，而不是单独编号。
    """
    dates = individual_df.select(pl.col("timestamp").dt.date().alias("date")).unique().sort("date")
    dates = dates.with_columns(
        pl.when(pl.col("date").dt.weekday() == 7)
        .then(pl.col("date").dt.offset_by("1d"))
        .otherwise(pl.col("date"))
        .alias("session_date")
    )
    numbering = (
        dates.select("session_date")
        .unique()
        .sort("session_date")
        .with_columns(pl.int_range(pl.len()).alias("session_no"))
    )
    return dates.join(numbering, on="session_date", how="left").select(
        "date", "session_date", "session_no"
    )


# %%
_grid = session_grid(es_individual)
_by_weekday = (
    es_individual.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(pl.col("volume").sum().alias("volume"))
    .with_columns(pl.col("date").dt.weekday().alias("weekday"))
    .group_by("weekday")
    .agg(pl.col("volume").median().alias("median_volume"), pl.len().alias("dates"))
    .sort("weekday")
)
print(f"UTC dates in the file: {_grid.height}")
print(f"Trading sessions once Sunday folds onto Monday: {_grid['session_no'].n_unique()}")
print("Median volume per UTC date, by weekday (1 = Monday):")
_by_weekday

# %% [markdown]
# 日期标为周日的 bar，其成交量只有完整工作日交易量的一小部分，这正是少数夜间交易小时相较于完整交易时段的
# 表现。它不是一个交易清淡的独立交易日，而是下一个交易时段的一部分。


# %%
def identify_front_month_calendar(
    individual_df: pl.DataFrame,
    scheduled_df: pl.DataFrame,
    roll_sessions_before: int = CALENDAR_ROLL_SESSIONS_BEFORE,
    min_outright_price: float = MIN_OUTRIGHT_PRICE,
) -> pl.DataFrame:
    """每天选取距到期仍超过 N 个交易时段的最近合约作为近月合约。

    ``scheduled_df`` 只能包含最后交易日确实为到期日的合约。否则，仅仅停止产生报价的冷门合约也会被当成即将到期的近月合约，使连续序列在几天内错误切换到它。

    偏移量按数据中的交易时段计算，而不是按日历日计算，因为 ES 到期日总在周五，按日历日回数会落在周末。
    """
    sessions = session_grid(individual_df)

    last_day = (
        scheduled_df.select("instrument_id", "last_trade")
        .join(sessions, left_on="last_trade", right_on="date", how="inner")
        .with_columns((pl.col("session_no") - roll_sessions_before).alias("roll_out_session"))
        .select("instrument_id", "last_trade", "roll_out_session")
    )

    candidates = (
        individual_df.filter(pl.col("close") >= min_outright_price)
        .with_columns(pl.col("timestamp").dt.date().alias("date"))
        .join(sessions, on="date", how="inner")
        .join(last_day, on="instrument_id", how="inner")
        .filter(pl.col("session_no") < pl.col("roll_out_session"))
    )

    front = (
        candidates.sort(["date", "last_trade", "instrument_id"])
        .group_by("date")
        .first()
        .select("date", pl.col("instrument_id").alias("front_instrument_id"))
        .sort("date")
    )

    return front.with_columns(
        pl.col("front_instrument_id").shift(1).alias("prev_front")
    ).with_columns((pl.col("front_instrument_id") != pl.col("prev_front")).alias("is_roll"))


# %%
calendar_front = identify_front_month_calendar(es_individual, scheduled_contracts)
calendar_rolls = calendar_front.filter(pl.col("is_roll"))

volume_front_daily = (
    front_months.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(pl.col("front_instrument_id").last())
    .sort("date")
)

both = volume_front_daily.join(
    calendar_front.select("date", pl.col("front_instrument_id").alias("calendar_front")),
    on="date",
    how="inner",
)
agree = both.filter(pl.col("front_instrument_id") == pl.col("calendar_front"))

_uncovered = volume_front_daily.join(calendar_front.select("date"), on="date", how="anti")

print(f"Volume-based rolls:   {len(roll_dates)}")
print(f"Calendar-based rolls: {calendar_rolls.height}")
print(
    f"Days the two methods hold the same contract: {agree.height} of {both.height} "
    f"({100 * agree.height / both.height:.1f}%)"
)
if _uncovered.height:
    print(
        f"Days the calendar method cannot cover: {_uncovered.height} "
        f"({_uncovered['date'].min()} to {_uncovered['date'].max()})"
    )

# %% [markdown]
# <a id="volume-against-calendar"></a>
#
# ### 比较成交量换月与日历换月
#
# 两种方法几乎每天都会选择相同的合约，只在换月前后出现差异。选择哪种方法，关键在于每次差异持续多久；因此，
# 这里会测量这些差异区间，而不是只作文字描述。
#
# 比较也无法覆盖样本末尾的一段时间，上方的计数说明了具体范围。数据下载结束时，最近的合约尚未到期，因此它的
# 最后观测日是数据停止的日期，而非到期日，也不符合构建计划集合所依据的“第三个星期五”检验。生产流水线会从
# 交易所日历读取到期日期，因此不存在这个缺口。仅依据价格历史的 Notebook 无法知道仍在交易中的合约何时到期；
# 诚实的做法是报告被排除的日期，而不是任由内连接将它们悄悄吞掉。

# %% [markdown]
# 差异区间的编号基于完整排序后的比较数据框，而非只基于不一致的行。如果根据不一致日期之间的间隔编号，任何跨越
# 周末或节假日的区间都会被拆成两段，报告出的换月分歧时长也会只有实际长度的一半。

# %%
_flagged = both.sort("date").with_columns(
    (pl.col("front_instrument_id") != pl.col("calendar_front")).alias("differs")
)
_flagged = _flagged.with_columns(
    (pl.col("differs") & ~pl.col("differs").shift(1).fill_null(False)).cum_sum().alias("episode")
)
_disagreements = _flagged.filter(pl.col("differs"))
if _disagreements.height:
    _episode_lengths = (
        _disagreements.join(_grid.select("date", "session_date"), on="date", how="left")
        .group_by("episode")
        .agg(
            pl.col("date").min().alias("from"),
            pl.col("date").max().alias("to"),
            pl.col("session_date").n_unique().alias("sessions"),
        )
        .sort("from")
    )
    print(f"Disagreement episodes: {_episode_lengths.height}")
    print(
        f"Length in trading sessions: median {_episode_lengths['sessions'].median():.0f}, "
        f"max {_episode_lengths['sessions'].max()}"
    )
    _episode_lengths.tail(10)
else:
    print("The two methods never disagree on this history.")

# %% [markdown]
# **选择的实际影响。** 对 ES 而言，两种方法的切换时间只相差一两个交易时段，因此选择其中一种的代价是每年有
# 几次需要多持有另一份合约一两天。这是针对流动性很高、成交量领先关系切换迅速的股指期货得出的结论，并非普遍
# 规律：对于流动性逐渐转移的品种，成交量规则偏离固定日程的时间可能会长得多。
#
# 其余取舍与常见情况相同。按成交量换月会跟随流动性，因此序列始终对应大多数参与者实际交易的合约；但换月日期
# 只能事后确定，并会随市场变化。按日历换月则能提前固定日期，任何人都可以根据到期日程复现；代价是有一段时间
# 仍持有的合约流动性已经低于下一份合约。
#
# 本 Notebook 其余部分使用基于成交量的检测，因为验证章节会将我们构造的序列与供应商以相同方式构造的序列比较；
# 该章节的目的正是比较口径一致的序列。

# %% [markdown]
# <a id="3-adjustment-methods"></a>
#
# ## 3. 连续合约复权方法
#
# 从合约 A 换到合约 B 时通常存在价差。若不复权，时间序列会出现人为跳变。
#
# <a id="no-adjustment-raw"></a>
#
# ### 不复权（原始价格）
#
# 直接拼接原始价格；换月日计算出的收益率无效。


# %%
def create_continuous_raw(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """使用未复权原始价格构造连续合约序列。"""
    # 将单合约价格与近月合约标识合并
    continuous = (
        individual_df.join(
            front_months.select(["timestamp", "front_instrument_id"]), on="timestamp", how="inner"
        )
        .filter(pl.col("instrument_id") == pl.col("front_instrument_id"))
        .select(["timestamp", "open", "high", "low", "close", "volume", "instrument_id"])
        .sort("timestamp")
    )

    return continuous


# %%
es_continuous_raw = create_continuous_raw(es_individual, front_months)
print(
    f"Raw continuous series: {len(es_continuous_raw)} daily bars, one per session on the front contract"
)
es_continuous_raw.head(10)

# %% [markdown]
# <a id="panama-or-additive-back-adjustment"></a>
#
# ### Panama（加法回溯调整）
#
# 将换月价差加到全部历史价格上。这能保持美元 P&L 连续，但会扭曲较早数据的百分比收益率。
#
# Gap = Close_new_contract - Close_old_contract
# Adjusted_price = Price + cumulative_gap
#
# 注意：这里使用加法而不是减法，是为了把历史价格抬升到当前合约的价位，消除换月断点。


# %%
def _compute_roll_gaps(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """计算各换月日的新旧合约收盘价差。"""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_instrument_id").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .with_columns((pl.col("new_close") - pl.col("old_close")).alias("gap"))
        .select(["timestamp", "gap"])
        .drop_nulls()
    )


# %% [markdown]
# <a id="panama-adjustment"></a>
#
# ### 应用 Panama 复权
#
# 从当前向历史方向累计应用已计算的价差。


# %%
def create_continuous_panama(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    """使用 Panama 加法回溯调整构造连续合约序列。

    使用 Polars 向量化 join 代替逐行迭代，时间复杂度为 O(n)。
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    gaps_df = _compute_roll_gaps(individual_df, front_months)

    if len(gaps_df) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    # 复权只应用于每个换月日之前的日期，不包含换月日
    raw_with_gaps = raw.join(gaps_df, on="timestamp", how="left").with_columns(
        pl.col("gap").fill_null(0.0)
    )

    # 反向累计求和，并位移一期以排除换月日
    raw_with_gaps = raw_with_gaps.with_columns(
        pl.col("gap")
        .reverse()
        .cum_sum()
        .shift(1)
        .fill_null(0.0)
        .reverse()
        .alias("cumulative_adjustment")
    )

    adjusted = raw_with_gaps.with_columns(
        [
            (pl.col("open") + pl.col("cumulative_adjustment")).alias("adj_open"),
            (pl.col("high") + pl.col("cumulative_adjustment")).alias("adj_high"),
            (pl.col("low") + pl.col("cumulative_adjustment")).alias("adj_low"),
            (pl.col("close") + pl.col("cumulative_adjustment")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_panama = create_continuous_panama(es_individual, front_months)
panama_first = es_continuous_panama["cumulative_adjustment"][0]
panama_first_close = es_continuous_panama["close"][0]
print(
    f"Panama: the adjustment carried back to the start of the series is {panama_first:+.2f} "
    f"index points"
)
print(
    f"  applied to the earliest close of {panama_first_close:,.2f}, that is a shift of "
    f"{100 * panama_first / panama_first_close:+.1f}%"
)
print("  every historical price moves by the same number of points, so dollar P&L is preserved")
es_continuous_panama.select(
    "timestamp", "close", "adj_close", "cumulative_adjustment", "instrument_id"
).head(10)

# %% [markdown]
# <a id="ratio-or-multiplicative-back-adjustment"></a>
#
# ### 比例（乘法回溯调整）
#
# 将历史价格乘以新旧合约价格比。这能保持百分比收益率，但会改变以美元计量的金额。
#
# Ratio = Close_new_contract / Close_old_contract
# Adjusted_price = Price * cumulative_ratio


# %%
def _compute_roll_ratios(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """计算各换月日的新旧合约价格比。"""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_instrument_id").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .filter(pl.col("old_close") != 0)
        .with_columns((pl.col("new_close") / pl.col("old_close")).alias("ratio"))
        .select(["timestamp", "ratio"])
        .drop_nulls()
    )


# %% [markdown]
# <a id="ratio-adjustment"></a>
#
# ### 应用比例复权
#
# 从当前向历史方向累计应用已计算的价格比。


# %%
def create_continuous_ratio(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    """使用比例乘法复权构造连续合约序列。

    使用 Polars 向量化 join 代替逐行迭代，时间复杂度为 O(n)。
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    ratios_df = _compute_roll_ratios(individual_df, front_months)

    if len(ratios_df) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    # 复权只应用于每个换月日之前的日期，不包含换月日
    raw_with_ratios = raw.join(ratios_df, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 反向累计求积，并位移一期以排除换月日
    raw_with_ratios = raw_with_ratios.with_columns(
        pl.col("ratio")
        .reverse()
        .cum_prod()
        .shift(1)
        .fill_null(1.0)
        .reverse()
        .alias("cumulative_ratio")
    )

    adjusted = raw_with_ratios.with_columns(
        [
            (pl.col("open") * pl.col("cumulative_ratio")).alias("adj_open"),
            (pl.col("high") * pl.col("cumulative_ratio")).alias("adj_high"),
            (pl.col("low") * pl.col("cumulative_ratio")).alias("adj_low"),
            (pl.col("close") * pl.col("cumulative_ratio")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_ratio = create_continuous_ratio(es_individual, front_months)
ratio_first = es_continuous_ratio["cumulative_ratio"][0]
print(f"Ratio: the factor carried back to the start of the series is {ratio_first:.4f}")
print(f"  that is a shift of {100 * (ratio_first - 1):+.1f}% at the earliest close")
print("  every historical price moves by the same proportion, so percentage returns are preserved")

# %% [markdown]
# 两种方法得到的最早期价格不同，而差异幅度正是选择方法时需要考虑的因素。Panama 会将历史起点平移固定数量的
# 指数点；这在 2016 年相当于指数的较大比例，放到今天则只占较小比例。比例复权按固定比例调整，因此无论何时
# 应用都会改变相同的百分比。两种方法并非互相纠正——它们保留的是不同特征；Notebook 末尾的表格会说明各自的
# 适用场景。

# %%
es_continuous_ratio.select(
    "timestamp", "close", "adj_close", "cumulative_ratio", "instrument_id"
).head(10)

# %% [markdown]
# <a id="4-validation"></a>
#
# ## 4. 对照检验
#
# 判断一种构造方法是否有效，要看它能否复现独立构建的序列。Databento 提供了一条预先构造的 ES 连续序列，也按
# 成交量换月，因此可以将我们的结果与之比较。
#
# **两个数据框的 bar 周期不同。** 加载部分已经测量过：单合约数据以 UTC 午夜时间戳标记日频 bar，供应商的连续
# 序列则是小时 bar。如果按 `timestamp` 直接连接，就会把我们的一整天与供应商午夜时的一小时相匹配。比较仍会
# 正常运行并打印一个看起来合理的差异，但测量的对象是错误的。
#
# 因此，先将供应商的小时数据压缩到日频网格。**该网格是 UTC 日历日**，与单合约日频 bar 使用的网格相同；需要
# 明确这一点，因为它并不是 CME 交易时段。
#
# CME 股指期货交易时段于芝加哥时间 17:00 开盘，并在次日下午收盘，因此一个 UTC 日历日包含前一交易时段的尾部
# 和下一交易时段的开头。芝加哥冬季比 UTC 晚 6 小时，夏季晚 5 小时，因此 17:00 开盘在中部标准时间对应 UTC
# 23:00，在夏令时对应 UTC 22:00。UTC 日内最后一根小时 bar 是 23:00 的 bar；冬季它是下一交易时段的第一小时，
# 夏季则是第二小时。
#
# 无论冬夏，该 bar 都属于当晚开始的交易时段，而非当天下午结束的交易时段，因此更准确的名称是 UTC 日收盘 bar。
# 下方单元会测量它落在哪个小时，而不是直接假定这一点。
#
# 与供应商保持相同的日频口径，才能使比较有效：此时双方处理的是同一种对象，任何差异都来自换月逻辑。这也正是
# `05_futures_session_aggregation` 要替换该口径的原因，因为 UTC 日历日会在交易时段中间将其切开，不适合作为
# 下游分析所用的网格。

# %%
es_databento = load_cme_futures(products=["ES"], tenors=[0], frequency="hourly", continuous=True)
print(f"Databento continuous: {es_databento.shape}")
describe_bars(es_databento, "vendor continuous ES")
es_databento.head()

# %%
_day_edges = (
    es_databento.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .sort("timestamp")
    .group_by("date")
    .agg(pl.col("timestamp").last().alias("last_bar"))
)
_modal_last_hour = (
    _day_edges.select(pl.col("last_bar").dt.time().alias("hour"))
    .group_by("hour")
    .agg(pl.len().alias("days"))
    .sort("days", descending=True)
)
print("Last hourly bar inside a UTC calendar day, by hour of day:")
print(_modal_last_hour.head(4))
print(
    "The 23:00 bar belongs to the session starting that evening, not to the one that closed \n"
    "that afternoon, so it is a UTC day close rather than a session close."
)

# %%
databento_daily = (
    es_databento.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(
        pl.col("close").sort_by("timestamp").first().alias("first_hour_close"),
        pl.col("close").sort_by("timestamp").last().alias("utc_day_close"),
        pl.len().alias("hours"),
    )
    .sort("date")
)

ours_daily = es_continuous_raw.select(
    pl.col("timestamp").dt.date().alias("date"),
    pl.col("close").alias("our_close"),
    "instrument_id",
)

comparison = ours_daily.join(databento_daily, on="date", how="inner").with_columns(
    (pl.col("our_close") - pl.col("utc_day_close")).alias("diff"),
    (pl.col("our_close") - pl.col("first_hour_close")).alias("diff_vs_first_hour"),
)

print(f"Days compared: {len(comparison):,}")
for label, col in [
    ("against the vendor's first hour", "diff_vs_first_hour"),
    ("against the vendor's UTC day close", "diff"),
]:
    series = comparison[col]
    print(
        f"  {label:36s} mean abs ${series.abs().mean():7.2f}   "
        f"median ${series.median():+6.2f}   max abs ${series.abs().max():7.2f}"
    )

# %% [markdown]
# 两行结果相差一个数量级以上，而且只有第二行反映了构造差异。这里对齐 bar 并非图表呈现细节，而是决定验证结果
# 的关键：未对齐时会得出我们的换月逻辑处处都与供应商不同；对齐之后则发现两者几乎处处一致。
#
# <a id="where-the-remaining-disagreement-lives"></a>
#
# ### 剩余差异出现在哪里
#
# bar 对齐后，剩余差异便可以归因。我们的成交量规则会在下一份合约成交量超过当前合约时退出即将到期的合约；
# 供应商则采用自己的换月时点。从我们的换月日到旧合约停止交易日，两条序列可能对应不同合约，读者看到的差异就是
# 两者之间的日历价差。
#
# 这段区间就是事先推导出的预测范围，而非人为选择：从每次换月延续到刚退出合约的最后交易日。在此区间之外，两条
# 序列应持有同一合约并保持一致。该窗口不是调参得到的常数，因此检查结果确实可能失败。

# %%
_rolls = (
    es_continuous_raw.select(pl.col("timestamp").dt.date().alias("date"), "instrument_id")
    .sort("date")
    .with_columns(pl.col("instrument_id").shift(1).alias("left_behind"))
    .filter(pl.col("instrument_id") != pl.col("left_behind"))
    .join(
        contract_life.select("instrument_id", pl.col("last_trade").alias("old_last_trade")),
        left_on="left_behind",
        right_on="instrument_id",
        how="inner",
    )
)

_handover = set()
for _roll_date, _old_last in zip(
    _rolls["date"].to_list(), _rolls["old_last_trade"].to_list(), strict=True
):
    _day = _roll_date
    while _day <= _old_last:
        _handover.add(_day)
        _day += timedelta(days=1)

inside = comparison.filter(pl.col("date").is_in(list(_handover)))
outside = comparison.filter(~pl.col("date").is_in(list(_handover)))
_total_abs = comparison["diff"].abs().sum()
_span_days = [
    (o - r).days
    for r, o in zip(_rolls["date"].to_list(), _rolls["old_last_trade"].to_list(), strict=True)
]

print(f"Rolls in the constructed series: {_rolls.height}")
print(
    f"Handover spans roll to old contract's last trade: median "
    f"{sorted(_span_days)[len(_span_days) // 2]} calendar days, max {max(_span_days)}"
)
print(
    f"  inside the handover: {inside.height:5,} days, mean abs ${inside['diff'].abs().mean():7.2f}, "
    f"max ${inside['diff'].abs().max():7.2f}"
)
print(
    f"  outside it:          {outside.height:5,} days, mean abs ${outside['diff'].abs().mean():7.2f}, "
    f"max ${outside['diff'].abs().max():7.2f}"
)
print(
    f"  share of all absolute difference inside the handover: "
    f"{100 * inside['diff'].abs().sum() / _total_abs:.1f}%"
)

# %% [markdown]
# 预测完全成立。在换月交接区间之外，两条序列并非只是接近，而是每天都精确到美分地完全一致；全部差异都落在
# 根据机制推导、而非根据残差拟合出来的时间窗口内。
#
# 这一结果比本 Notebook 原计划报告的结论更强，而只有先对齐 bar 才能发现这一点。在未对齐的比较中，每一天看起来
# 都不同，因此不存在能够区分差异日和相同日的时间窗口：信号本来就存在，只是被大一个数量级的伪影掩盖了。
#
# 剩下的只有一个已解释的效应：一旦下一份合约成交量超过当前合约，我们的成交量规则就会退出即将到期的合约；
# 供应商则会继续持有约一周，直到旧合约的最后交易日。在这段区间内，两条序列对应不同合约，差异来自两份合约到期
# 日之间的日历价差。该价差大多数时候较小，但期限结构变化时会变大；因此最大的差距出现在 2020 年 3 月和 6 月
# 合约到期时。

# %%
comparison.with_columns(pl.col("diff").abs().alias("abs_diff")).sort(
    "abs_diff", descending=True
).head(10).select("date", "instrument_id", "our_close", "utc_day_close", "diff")

# %% [markdown]
# <a id="the-size-of-the-handover-gap-is-not-constant"></a>
#
# ### 换月交接区间的价差并非常数
#
# 换月交接期间两条序列之间的差异，是两个到期月份合约之间的价差；该价差属于 carry，约等于指数水平乘以融资利率
# 与股息率之差，再乘以两个交割日期之间的时间长度。这三个因素都不是固定值，因此融资利率接近股息率时价差应较小，
# 两者差距较大时价差也应扩大。
#
# 用指数点位的基点表示价差，可以剔除指数水平本身的影响，留下由利率差异造成的部分。

# %%
gap_by_year = (
    comparison.filter(pl.col("diff") != 0)
    .with_columns(pl.col("date").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("days_apart"),
        pl.col("diff").abs().mean().alias("mean_gap_points"),
        pl.col("diff").abs().max().alias("max_gap_points"),
        pl.col("utc_day_close").mean().alias("index_level"),
    )
    .with_columns(
        (10_000 * pl.col("mean_gap_points") / pl.col("index_level")).alias("mean_gap_bps")
    )
    .sort("year")
    .select("year", "days_apart", "mean_gap_points", "max_gap_points", "mean_gap_bps")
)
print("Handover gap by year (days on which the two series differ at all):")
gap_by_year

# %% [markdown]
# 样本最初四年与最后三年之间的价差扩大了约一个数量级；即使以基点衡量也会扩大，而不只是指数点位变大造成的。
# 利率接近零时，相邻到期月份之间几乎没有价差；一旦融资成本比股息率高出几个百分点，一个季度的 carry 就相当于
# 数十个指数点，双方对持有哪份合约存在一周分歧便会显现出来。
#
# 差异日期数量也因同一原因而变化。换月交接窗口的长度始终相同，但在样本早期，价差足够小，以至于两份合约经常
# 报出相同收盘价，差异精确为零。
#
# 对读者而言，这说明上一节介绍的复权方法具有实际意义，而非仅仅是有趣现象：在最常用于原型开发的历史时期，换月
# 规则的影响恰恰最小；到了当前时期，其影响则最大。

# %% [markdown]
# <a id="seeing-the-difference"></a>
#
# ### 观察差异

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    row_heights=[0.62, 0.38],
    vertical_spacing=0.08,
    subplot_titles=("ES continuous close", "Difference, ours minus vendor"),
)

comp_pd = comparison.sort("date").to_pandas()

fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["our_close"],
        name="Our construction",
        line=dict(color=COLORS["blue"], width=1.2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["utc_day_close"],
        name="Databento",
        line=dict(color=COLORS["amber"], width=1.2, dash="dot"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["diff"],
        name="Difference",
        line=dict(color=COLORS["slate"], width=0.9),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.update_yaxes(title_text="ES index points", row=1, col=1)
fig.update_yaxes(title_text="Index points", row=2, col=1)
fig.update_layout(
    height=620,
    title="ES continuous: two volume-rolled constructions and their difference",
    legend=dict(orientation="h", yanchor="bottom", y=-0.14, x=0),
)
show_plotly_with_alt(
    fig,
    "Two panels sharing a date axis from 2016 to 2025. The upper panel draws our constructed "
    "ES close and Databento's over each other; at this scale they read as a single rising "
    "line, from roughly two thousand index points to close to seven thousand. The lower panel "
    "draws the difference between them, which lies exactly on zero for long stretches and "
    "breaks into narrow isolated spikes in both directions. The spikes are barely visible "
    "before 2020, appear as a cluster of downward spikes in 2020 reaching below minus one "
    "hundred and fifty, and from 2022 onward become a regular quarterly comb of upward spikes "
    "that grows steadily taller, the largest reaching about one hundred and fifty index "
    "points.",
)

# %% [markdown]
# <a id="5-construct--validate-helper"></a>
#
# ## 5. 构造与检验辅助函数
#
# 该构造逻辑适用于不同品种，因此值得封装。封装时必须保留验证部分建立的日频对齐方式：如果辅助函数再次直接按
# 原始时间戳连接，就会在每个调用品种上重新引入同一错误。
#
# 该方法仅应用于 ES，因为只有 ES 品种的单合约数据保存在本地。本书附带的 Databento 订阅中，其余 29 个品种只
# 提供预先构建的连续序列，因此没有可用于重建这些品种的数据。


# %%
def construct_and_validate(product: str, min_outright_price: float = MIN_OUTRIGHT_PRICE) -> dict:
    """为一个品种构建原始连续序列，并与供应商序列比较评分。"""
    individual = load_cme_futures(products=[product], frequency="hourly", continuous=False)
    fronts = identify_front_month(individual, min_outright_price=min_outright_price)
    continuous_raw = create_continuous_raw(individual, fronts)

    vendor = load_cme_futures(products=[product], tenors=[0], frequency="hourly", continuous=True)
    vendor_daily = (
        vendor.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("close").sort_by("timestamp").last().alias("vendor_close"))
    )
    ours_daily = continuous_raw.select(
        pl.col("timestamp").dt.date().alias("date"), pl.col("close").alias("our_close")
    )

    paired = ours_daily.join(vendor_daily, on="date", how="inner")
    diff = (paired["our_close"] - paired["vendor_close"]).abs()
    return {
        "product": product,
        "rows": len(continuous_raw),
        "contracts_used": continuous_raw["instrument_id"].n_unique(),
        "validation_days": len(paired),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff_bps": float((diff / paired["vendor_close"]).mean() * 10_000),
    }


# %%
validation_summary = pl.DataFrame([construct_and_validate("ES", MIN_OUTRIGHT_PRICE)])
print("Construction-vs-vendor validation (ES):")
validation_summary

# %% [markdown]
# <a id="6-production-pipeline"></a>
#
# ## 6. 生产数据流程
#
# 上述教学示例以单个品种说明换月识别与复权方法。生产流程如下：
#
# 1. **下载**：Databento 提供近月、次近月和第三近月期限的预换月连续合约（小时频 OHLCV），保存至
#    `data/futures/market/continuous/hourly/`。
# 2. **交易时段聚合**：[`05_futures_session_aggregation`](05_futures_session_aggregation.ipynb) 分配 CME 交易时段日期，
#    并将小时 bar 聚合为日频 OHLCV，保存至 `data/futures/market/continuous/daily/continuous_daily.parquet`。
# 3. **加载**：`load_cme_futures()` 读取日频 Parquet 文件供下游分析使用。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **代码并不包含完整年份。** 合约定义文件用一位数字表示年份，因此 `ESM1` 只能说明它是年份末位为 1 的某年
#    6 月合约，代码本身无法确定具体年代。若解析器将年份补成两位数，文件中每份合约都会被标记到错误的年份，
#    同一行中就会出现错误年份和正确到期日。交割月份可以从代码中还原；年份则必须来自到期日期列，或者像本 Notebook
#    这样从价格历史中恢复。
#
# 2. **参数名称不能保证 bar 周期。** `frequency="hourly"` 选择的是按单合约采集的原始数据；对单个合约而言，
#    该数据实际为日频。数据框通过 `rtype` 声明自身的 bar 周期，时间戳之间的间隔也能确认这一点。Notebook 会
#    实际检查，而不作假设，因为验证结果取决于周期是否一致。
#
# 3. **对齐 bar 本身就是验证的一部分。** 若仅按时间戳将我们的日频序列与供应商小时序列连接，就会把完整交易日
#    与供应商的午夜小时匹配，产生的差异会比实际研究的差异大一个数量级。页面上的结果仍可能看起来合理：指数为
#    数千点时，数十点的平均绝对差异像是普通的构造差别。只有先将供应商小时数据聚合到 UTC 日收盘，比较才有意义。
#
# 4. **对齐之后，两种构造只在换月交接区间内不同。** 在我们的换月日与旧合约最后交易日之间的区间外，整个样本
#    中两条序列每天都精确到美分地一致；在区间内，它们对应不同合约，差异等于日历价差。所有不一致都位于该区间。
#    这个区间根据机制推导而非拟合，因此检查本可以失败；如果使用未对齐的比较，就会得到失败结果，因为当时每一天
#    都不一致，换月日并不比普通日期差得更多。
#
# 5. **禁止回切约束在这段历史中从未触发。** Notebook 统计了该约束改变所选合约的日期数量，结果为零：整个样本
#    中原始成交量领先合约已呈单调变化。该防护成本很低，且确实能避免流动性较弱品种的来回切换，因此仍予以保留；
#    但它并非 ES 换月日期整洁的原因，Notebook 也不再这样声称。
#
# 6. **日历价差会污染单合约原始数据。** CME 将其与单边合约一同挂牌；它们按月份间价差交易，而非按指数点位交易。
#    `MIN_OUTRIGHT_PRICE` 下限可防止成交量很大的价差合约被选为近月合约；样本中确实包含报价为个位数负值的价差行。
#
# 7. **Panama 保持美元盈亏连续，比例复权保持百分比收益连续；在 ES 十年历史中，两种方法对早期价格的调整结果
#    差异显著。** 两种方法的具体数值会随着历史延长而变化，因此由复权部分直接打印，而不在此处描述。
#
# <a id="adjustment-method-selection"></a>
#
# ### 复权方法选择
# | 使用场景 | 推荐方法 | 原因 |
# |----------|-------------------|--------|
# | 回测 P&L | Panama 加法复权 | 保持换月前后的美元盈亏连续 |
# | 统计分析 | 比例复权 | 准确保留百分比收益率 |
# | 实盘交易 | 原始价格 + 头寸管理 | 在执行层处理移仓换月 |
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **第 8 章**：基于连续合约构造 Carry 和动量特征。
# - **第 16 章**：使用复权 P&L 进行回测。
