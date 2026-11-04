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
# <a id="nasdaq-100-microstructure-feature-engineering"></a>
#
# # NASDAQ-100 微观结构：特征工程
#
# AlgoSeek 的一分钟 bar 包含日线 bar 无法提供的信息：bar 收盘时的订单簿状态，以及该交易时段的成交跨越了订单簿哪一侧。本笔记本将这两类信息
# 转化为特征矩阵，涵盖流动性成本、订单流倾向、订单流对价格的影响，以及 bar 在交易时段中的位置；同时说明各类特征采用的窗口和发布延迟，
# 并证明其中没有任何特征读取时间戳不早于决策时点的报价。
#
# 本案例研究与日线案例不同，关键在于每项统计量采用的窗口。每个截至当前的过去窗口都以**标的和交易时段的组合**为边界，而不是只按标的分组，
# 因此任何统计量都不会跨越隔夜间隔；每项横截面统计都只在**同一分钟**内有报价的标的之间计算，这才是实际作出决策时面对的横截面。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 从原始微观结构 schema 构造报价、订单流、价格冲击和交易时段状态特征，并指出哪些是信号、哪些描述信号所处的状态
# - 为每个过去窗口设置交易时段边界，确保窗口不会跨夜
# - 按交易所**计划收盘时间**衡量交易时段，而不是按该时段结束后才知道的实际 bar 数
# - 对延迟发布的输入施加延迟，而不是假定一分钟 bar 足以吸收这段延迟
# - 证明截去后续日期后每个特征值都不变，以此区分截至当前的过去统计量与对全样本拟合的统计量
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书籍对应内容、前置要求和产物
#
# 第 8 章第 8.1–8.6 节。通过 `load_nasdaq100_bars()` 读取 AlgoSeek 纳斯达克 100 指数分钟 bar 及完整的 NBBO 和成交位置 schema；其数据覆盖情况由
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认；同时读取 `config/setup.yaml`，其中声明了特征规格、所有窗口、日历和留出边界。
# 写出 `features/financial.parquet` 及其 `.digest.json` 侧车文件。[`05_evaluation`](05_evaluation.ipynb) 读取这些特征值，并逐折检验其预测能力；
# [`04_model_based_features`](04_model_based_features.ipynb) 使用相同的分钟 bar 构造另一份矩阵，只读取此矩阵以确认两者具有相同的 `symbol` 和 `timestamp` 键。
# 本笔记本不筛选预测能力：这项工作由 `05_evaluation` 负责，并按折进行。

# %%
"""NASDAQ-100 微观结构：特征工程。"""

import warnings
from datetime import date

import polars as pl
import yaml
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.microstructure import amihud_illiquidity

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from data import load_nasdaq100_bars
from utils.paths import display_path, get_case_study_dir

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 下方会读取这三个参数；它们都会缩短运行时间，但也会使面板更稀疏。`MAX_SYMBOLS` 按随机种子确定性地抽取候选范围的子集，两个日期参数则截短历史。
# C 节的每项横截面统计都在单分钟内对整个候选范围进行排序，因此设置上限后的运行计算的是不同的量，而不是规模较小的同一量——这也是 CI 只检查矩阵形状、
# 从不依据其中数值的原因。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 特征规格、所有窗口、日历和留出边界都在 `config/setup.yaml` 中声明，并在此处绑定。若在代码单元中重新填写窗口，就会为相关决策创建第二个事实来源；
# 特征规格、预热断言和时序图都必须与窗口保持一致，而两个副本在任一处首次修改时就会开始偏离。
#
# 下方将设置打印为说明文字而不是单纯的数值，因为只有知道窗口用于决定什么，它才有意义。这些设置分为三组：决策频率、各个截至当前的过去统计量向前回看的长度，
# 以及数据策略划定的边界。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
W = FEATURES["windows"]
PRIMARY_SIGNAL = FEATURES["carrier"]
PRIMARY_LABEL = setup["labels"]["primary"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
DECISION_MINUTES = int(setup["decision"]["bar_frequency"].removesuffix("_minute"))
CALENDAR = setup["evaluation"]["calendar"]
UNIVERSE = sorted(setup["universe"]["symbols"])

# 面板键；每个截至当前的过去窗口所采用的实体边界；以及各横截面统计所采用的分组。
PANEL_KEY = ["symbol", "timestamp"]
ENTITY = ["symbol", "session_date"]
WITHIN_MINUTE = "timestamp"

# %%
print(
    f"A decision is taken every {DECISION_MINUTES} minutes on the {CALENDAR} calendar, and it "
    f"is what the persistence figure measures a feature's ordering against. The label those "
    f"decisions are scored on is {PRIMARY_LABEL}, whose execution convention - which bar the "
    f"position is entered on and which one it is closed on - `02_labels` defines."
)
print(
    f"Trailing windows, in minute bars: {W['fast']} for the fastest aggregates, "
    f"{W['decision']} for one decision bar, {W['slow']} for realized volatility and for the "
    f"average of price impact per dollar traded, {W['hour']} for the impact regression and "
    f"the off-exchange share."
)
print(
    f"The {W['hour']}-bar window is the longest, so it sets the warmup every session pays "
    f"before its first row can enter the matrix."
)
print(
    f"Volatility is also carried as an exponentially weighted average with a half-life of "
    f"{W['ewma_half_life']} bars, which keeps a long window responsive to the last half hour."
)
print(
    f"Data policy: the closing bid and ask, and the size on each, are nulled once the national "
    f"best bid and offer has failed to update for more than {W['stale_cap']} consecutive bars. "
    f"The session-clock flags mark the first and last {W['edge_block']} bars of the scheduled "
    f"session."
)
print(
    f"{len(FAMILIES)} feature families are declared; the quantity the thesis puts forward is "
    f"{PRIMARY_SIGNAL}, and Sections F2, F3 and F6 read it."
)
print(
    f"The holdout begins {HOLDOUT_START}. The matrix is built across it, because the stages "
    f"that read this file need features there too, but no value on an earlier row is allowed "
    f"to depend on one inside it - Section D rebuilds the matrix from the earlier rows alone "
    f"and checks that every one of them is unchanged."
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设认为哪些信息具有预测力
#
# 该假设关注短期价格压力而非价值：在接下来的十五分钟里，纳斯达克 100 指数成分股会沿着最近几分钟主动成交量推动的方向漂移；而这一漂移幅度较小，
# 交易成本将决定最终是否还有收益留下。由此得到三点。
#
# 假设提出的**核心量**是一个决策 bar 内的订单流失衡：主动买入、即跨越价差买入的成交量，减去主动卖出、即跨越价差卖出的成交量，再除以该 bar 的总成交量。
# 除以成交量后，该指标不受规模影响，因此超大市值股和中型股可以放在同一排序中。由于主动订单流会持续多久是一个需要从数据中回答的问题，而不是建模假设，
# 同一失衡指标采用四种窗口长度；其单 bar 版本也是 `12_causal_dml` 估计处理效应时使用的处理变量。
#
# **条件变量**描述读取该失衡指标时所处的环境：往返交易成本、订单簿深度、一定订单流会使价格移动多远、交易时段内有多少成交发生在交易所之外，
# 以及 bar 在交易时段中的位置。预期这些变量都不会单独对标的排序；下方的 `role` 列记录了这一点，任何断言都无法仅从数值中还原该信息。
#
# **各项统计量采用的窗口**：所有截至当前的过去统计量都按标的和交易时段的组合分组，所有横截面统计量都按单分钟分组。1 美分的价差对股价 100 美元的标的而言较宽，
# 对股价 500 美元的标的而言则较窄，因此每个原始水平值都与其分钟内 z 分数并列；下方同一行同时登记二者，因为它们是同一假设的两种尺度表达。
#
# 下表是**特征登记表**：每类特征占一行，说明它读取什么、回看多远、延迟多久，以及可能如何失效。登记表在 `config/setup.yaml` 中声明，而非在此处重写，
# 以便预热断言、时序图和后续阶段读取同一组数值。各行按**可观测性**而非经济含义拆分：三个读取报价流的特征族没有发布延迟，三个由成交记录构造的特征族延迟一根 bar，
# 原因见 B 节。因此，波动率和价格冲击虽然描述同一类市场现象，仍分属不同行：基于报价的方差在其时间戳对应的 bar 上即可获知，按成交金额计算的统计量则不行，
# 一行登记也无法同时表达两种延迟。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入与可观测性
#
# 每一行对应一个交易时段内某个标的一分钟的数据。AlgoSeek 原始 schema 很宽：每根 bar 都包含订单簿买卖两侧的开、高、低、收价格、在这些报价上成交的交易，
# 以及各项数据对应的时间；本笔记本只读取其中一部分，并分为两组。**报价**列描述全国最佳买价和卖价，即某一时刻全美所有交易所中可买入和卖出的最优价格。
# **成交记录**列描述实际发生的交易，按其相对报价的位置以及成交价是上涨还是下跌分组。下方代码会打印实际读取的各类列数；在扫描时就投影这些列，
# 而不是扫描后再筛选，可将全候选范围运行的内存占用控制在数 GB 以内。
#
# 这里只使用常规交易时段——盘前和盘后盘口过薄，其报价描述的是另一个市场。
#
# **有两类输入在其标注时间对应的 bar 上尚不可得，本笔记本会分别处理，而不把处理留到下游阶段。**
#
# 当 `nbbo_quote_count == 0` 时，表示该 bar 内 NBBO 从未更新，因此其中的价格沿用上次更新时的报价。单根这样的 bar 无妨；连续出现时，陈旧价差会看起来仍在实时更新，
# 使盘口恰好在停止更新时显得平静。连续陈旧 bar 数超过配置上限后，**收盘**买价和卖价以及各自挂出的数量都会置为 null。这是本笔记本其余部分沿用的那项报价数据策略，
# 其影响也超出它直接涉及的四列：中点价由收盘报价计算，所有收益都是中点价之差，E 节只保留收益存在的行——因此被上限触及的 bar 会从矩阵中整体移除，
# 不会出现部分列有值、部分列为空的情况。
#
# FINRA/TRF 成交记录的报告延迟最长可达十秒。因此，在 bar 最后几秒执行的成交可能被归入该 bar，却直到 bar 收盘时仍未发布。
#
# 这项延迟影响的不只是场外成交占比，这一点尤其需要谨慎处理。成交位置和 tick 分桶都包含 TRF 记录，因此**所有**基于成交记录构造的特征——订单流占比、成交金额、
# Amihud 指标和成交区间——都包含同样尚未发布的成交。数据契约没有说明供应商按成交执行时间还是按记录到达成交带的时间标记 TRF 成交，因此此处采用保守解释。
#
# 这些特征仍先在其描述的 bar 上**计算**，然后才按登记表中声明的发布延迟后移。顺序很重要：Amihud 和 Kyle lambda 将收益与推动该收益的订单流关联起来；
# 若使用延迟后的成交记录搭配未延迟的报价收益，就会把当前 bar 的价格变动与上一根 bar 的订单流配对，得不到有意义的量。应先计算同一 bar 上的指标，再延迟发布。

# %%
OPEN_HOUR, OPEN_MINUTE, CLOSE_HOUR = 9, 30, 16
_hour, _minute = pl.col("timestamp").dt.hour(), pl.col("timestamp").dt.minute()
REGULAR_HOURS = ((_hour > OPEN_HOUR) | ((_hour == OPEN_HOUR) & (_minute >= OPEN_MINUTE))) & (
    _hour < CLOSE_HOUR
)
QUOTE_INPUTS = [
    "close_bid_price",
    "close_ask_price",
    "close_bid_size",
    "close_ask_size",
    "high_ask_price",
    "low_bid_price",
    "nbbo_quote_count",
]
# 六个成交位置分桶按每笔交易相对于当时有效报价的位置拆分 bar 成交量；五个 tick 分桶则按成交方向拆分同一成交量。C.2 节会将两组分桶分别与两个成交量列核对。
LOCATION_BUCKETS = [
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
]
TICK_BUCKETS = [
    "uptick_volume",
    "downtick_volume",
    "repeat_uptick_volume",
    "repeat_downtick_volume",
    "unknown_tick_volume",
]
TAPE_INPUTS = [
    "high_trade_price",
    "low_trade_price",
    "vwap",
    "volume",
    "total_trades",
    "finra_volume",
    "finra_vwap",
    "trade_to_mid_vol_weight_rel",
    *LOCATION_BUCKETS,
    *TICK_BUCKETS,
]
READ = ["timestamp", "symbol", *QUOTE_INPUTS, *TAPE_INPUTS]

_archive = load_nasdaq100_bars(
    start_date=START_DATE,
    end_date=END_DATE,
    include_microstructure=True,
    max_symbols=MAX_SYMBOLS,
    symbols=UNIVERSE,
    lazy=True,
)
ARCHIVE_COLUMNS = _archive.collect_schema().names()
bars = (
    _archive.select(READ)
    .filter(REGULAR_HOURS)
    .with_columns(pl.col("timestamp").dt.date().alias("session_date"))
    .collect()
    .sort([*ENTITY, "timestamp"])
)

LOADER_COLS = {*READ, "session_date"}
print(
    f"{len(READ)} of the archive's {len(ARCHIVE_COLUMNS)} columns are read: "
    f"{len(QUOTE_INPUTS)} from the quote feed, {len(TAPE_INPUTS)} from the trade tape, "
    f"and the two that key the panel."
)
print(f"{bars.height:,} regular-hours bars, {bars['symbol'].n_unique()} symbols")
print(
    f"{bars['session_date'].n_unique():,} sessions, {bars['timestamp'].min()} to {bars['timestamp'].max()}"
)


# %%
QUOTE_COLS = ["close_bid_price", "close_ask_price", "close_bid_size", "close_ask_size"]


def cap_stale_quotes(df: pl.DataFrame) -> pl.DataFrame:
    """当 NBBO 连续多根 bar 未更新时，将买卖两侧报价置为 null。

    连续长度是按标的和交易时段分组、截至当前 bar 的连续计数，因此判断某根 bar 时只看此前的 bar，不会读取其后的 bar。
    """
    cap = W["stale_cap"]
    run = (pl.col("nbbo_quote_count") == 0).cast(pl.Int32).rolling_sum(cap + 1).over(ENTITY)
    return df.with_columns(run.alias("_stale_run")).with_columns(
        pl.when(pl.col("_stale_run") > cap).then(None).otherwise(pl.col(c)).alias(c)
        for c in QUOTE_COLS
    )


# %%
_capped = cap_stale_quotes(bars)["_stale_run"]
print(
    f"Staleness cap: {(_capped > W['stale_cap']).sum():,} bars "
    f"({(_capped > W['stale_cap']).mean():.3%}) ran more than {W['stale_cap']} stale quotes"
)

# %% [markdown]
# 交易时段长度取自交易所日历，而不是 bar 数据。完整交易时段下两种计算结果一致，提前收盘日则不一致：供应商每天都输出填充到 390 根 bar 的网格，
# 因此半日交易时段的实际 bar 数显示为 390，而交易所实际在 210 根 bar 后收盘。按日程计算，也是交易者在开盘时唯一可得的该数量形式；D.1 节所依赖的正是这一性质。
#
# 交易日程决定哪些 bar 实际存在，因此必须在构造任何内容前应用。供应商在交易所收盘后输出的 bar 并非安静交易的 bar：其报价沿用收盘前的价格，
# 也不可能在该 bar 上开仓。这里直接删除这些 bar，而不是保留并打标，因为根据这些 bar 计算的特征对应的是一个不存在决策的时点。
#
# 这些 bar 是三个交易时段末尾连续的一段，而不是时段内部的缺口，因此删除它们只会缩短相应时段，不会制造间断：每个截至当前的过去窗口仍读取连续分钟，
# `04_model_based_features` 也会读取相同的连续序列。

# %%
_schedule = TradingCalendar(CALENDAR).calendar.schedule(start_date=START_DATE, end_date=END_DATE)
sessions = pl.DataFrame(
    {
        "session_date": [d.date() for d in _schedule.index],
        "session_bars": (
            (_schedule["market_close"] - _schedule["market_open"]).dt.total_seconds() // 60
        ).astype("int32"),
    }
)
SHORT = sessions.filter(pl.col("session_bars") < sessions["session_bars"].max())
# 下方使用内连接，因此若面板包含某个交易时段而日历中没有，该时段会被静默删除并计作填充数据。这里明确检查这一方向。
_unscheduled = set(bars["session_date"].unique()) - set(sessions["session_date"])
assert not _unscheduled, f"{len(_unscheduled)} session dates are not on the {CALENDAR} calendar"
print(f"{sessions.height} scheduled sessions, {SHORT.height} of them early closes")
print(f"scheduled lengths in bars: {sorted(sessions['session_bars'].unique().to_list())}")
_early = ", ".join(str(d) for d in SHORT["session_date"].to_list())
print(f"early closes: {_early or 'none in this window'}")
print(f"every one of the panel's {bars['session_date'].n_unique()} sessions is on the calendar")

# %%
_minute_of_day = (
    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute().cast(pl.Int32)
    - (OPEN_HOUR * 60 + OPEN_MINUTE)
)
_padded = bars.height
bars = (
    bars.join(sessions, on="session_date", how="inner")
    .filter(_minute_of_day < pl.col("session_bars"))
    .drop("session_bars")
    .sort([*ENTITY, "timestamp"])
)
print(
    f"{_padded - bars.height:,} bars dropped past the scheduled close on {SHORT.height} early closes"
)
print(f"{bars.height:,} bars inside scheduled hours")

# %% [markdown]
# <a id="c-feature-construction"></a>
#
# ## C. 特征构造
#
# <a id="c1-quote-liquidity-and-the-microprice"></a>
#
# ### C.1 报价流动性与 microprice
#
# 收盘时 NBBO 的中点价是计算收益所依据的公允价格；相对于它的价差是信号必须超过的往返成本；按深度加权的价格——microprice——则偏向订单簿较薄的一侧。
# microprice 相对于中点价的**偏离量**比其水平值更有信息含量（Stoikov，2018）：水平值是价格，会随股票价格变动；偏离量表示压力，不随之变动。
#
# 此处所有比率都用同一个小常数设置分母下限，因此买卖两侧盘口都为空的 bar 会得到有界数值，而不是无穷大；后者会支配其下游的所有统计量。


# %%
def quote_features(df: pl.DataFrame) -> pl.DataFrame:
    """读取每根 bar 收盘时的 NBBO，计算成本、深度和压力。"""
    bid, ask = pl.col("close_bid_price"), pl.col("close_ask_price")
    bid_size, ask_size = pl.col("close_bid_size"), pl.col("close_ask_size")
    mid = (bid + ask) / 2
    depth = (bid_size + ask_size).clip(lower_bound=EPS)
    micro = (ask * bid_size + bid * ask_size) / depth
    return df.with_columns(
        mid.alias("mid_close"),
        ((ask - bid) / mid.clip(lower_bound=EPS)).alias("rel_spread_close"),
        (micro - mid).alias("microprice_dev"),
        ((bid_size - ask_size) / depth).alias("depth_imb"),
        pl.col("nbbo_quote_count").cast(pl.Float64).alias("quote_rate"),
    )


# %% [markdown]
# <a id="c2-order-flow"></a>
#
# ### C.2 订单流
#
# AlgoSeek 按交易相对于当时有效报价的位置拆分每根 bar 的成交量，因此无需 tick rule 即可构造带符号的成交量。在中点价及其上方成交的量视为买方发起，
# 在中点价及其下方成交的量视为卖方发起；两者之差是主动净需求，再除以计算该差值所用窗口内的成交量，就得到可在候选范围内排序的占比。
# tick 失衡以连续成交的方向而非其相对报价的位置，回答同一个问题。
#
# **结果是否真是占比，完全取决于分母选用哪种成交量。** 成交位置和 tick 分桶涵盖 bar 内的所有交易，包括报告给 FINRA 成交报告设施而非交易所的交易；
# 而 `volume` 只统计交易所成交。因此若除以 `volume`，就会变成用总量除以其一部分，结果会超出 $[-1, 1]$——这就不再是有意义的尺度。`total_trades`
# 也按相同口径计数：即使某根 bar 没有交易所成交量，只要有一笔场外成交，仍会报告有交易。
#
# 下方代码会将分桶分别与两个候选分母核对，而不是要求读者直接相信所选口径。它会报告各组分桶超过交易所成交量的幅度，以及它们与两个市场的成交量之和有多接近。

# %%
_location = sum(pl.col(c) for c in LOCATION_BUCKETS)
_tick = sum(pl.col(c) for c in TICK_BUCKETS)
_both_venues = pl.col("volume") + pl.col("finra_volume")
_reconciliation = bars.select(
    (_location - pl.col("volume")).max().alias("location_over_exchange"),
    (_tick - pl.col("volume")).max().alias("tick_over_exchange"),
    (_location - _both_venues).abs().max().alias("location_vs_both"),
    ((_location - _both_venues) != 0).sum().alias("location_disagreeing"),
    (_tick - _both_venues).abs().max().alias("tick_vs_both"),
)
_r = _reconciliation.row(0, named=True)
print(
    f"Against the exchange prints alone, the buckets over-count by up to "
    f"{_r['location_over_exchange']:,} shares by location and "
    f"{_r['tick_over_exchange']:,} by tick direction."
)
print(
    f"Against both venues added together, the tick buckets differ by at most "
    f"{_r['tick_vs_both']:,} shares. Of {bars.height:,} bars the location buckets disagree "
    f"on {_r['location_disagreeing']:,}, and the largest gap in shares is "
    f"{_r['location_vs_both']:,}."
)

# %% [markdown]
# 因此，本特征族中所有占比指标的分母都应是交易所成交量与场外成交量之和；这些分桶本身也是按该总量统计的。

# %% [markdown]
# `DOLLAR_VOLUME` 表示这两个市场的成交量所对应的成交金额。某一侧没有成交时，该侧 VWAP 恰好为 null，因此该侧乘积按零处理；只有两个市场都没有成交时，
# 整根 bar 才为 null——此时“成交金额”没有定义，而非金额较小。

# %%
TRADED_VOLUME = (pl.col("volume") + pl.col("finra_volume")).clip(lower_bound=1)
DOLLAR_VOLUME = (
    pl.when((pl.col("volume") + pl.col("finra_volume")) > 0)
    .then(
        pl.col("vwap").fill_null(0.0) * pl.col("volume")
        + pl.col("finra_vwap").fill_null(0.0) * pl.col("finra_volume")
    )
    .otherwise(None)
)


def order_flow_features(df: pl.DataFrame) -> pl.DataFrame:
    """按该 bar 的总成交量计算哪一侧支付了价差。"""
    signed = (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")) - (
        pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")
    )
    ticked = (pl.col("uptick_volume") + pl.col("repeat_uptick_volume")) - (
        pl.col("downtick_volume") + pl.col("repeat_downtick_volume")
    )
    return df.with_columns(
        signed.alias("signed_vol"),
        ticked.alias("tick_imb_vol"),
        (signed / TRADED_VOLUME).alias("signed_vol_share"),
        (ticked / TRADED_VOLUME).alias("tick_imb_share"),
        pl.col("trade_to_mid_vol_weight_rel").alias("trade_to_mid_rel"),
        (pl.col("total_trades") / TRADED_VOLUME * 1000).alias("trades_per_1k_shares"),
        (pl.col("trade_at_cross") / TRADED_VOLUME).alias("cross_locked_share"),
    )


# %% [markdown]
# <a id="c3-volatility-range-and-price-impact"></a>
#
# ### C.3 波动率、区间与价格冲击
#
# 收益取自报价中点之间，而非成交价之间，因为买卖双方交替成交会使成交价格在 bid 和 ask 之间来回切换；跨越这种切换计算的收益会带入不含信息的反弹
# （Hasbrouck，2007）。该序列在三个期限上的已实现波动率以及其 EWMA，描述读取信号时所面对的不确定性。
#
# 两种价格冲击指标使用不同数据回答同一个问题。**Amihud 非流动性**
# （Amihud，2002）是截至当前的过去窗口内，单位成交金额绝对收益的*平均值*；此处由库的估计器计算。求平均后，指标描述的是某个标的的市场深度，
# 而非单根 bar：单根 bar 的收益与成交金额之比会被恰好成交最稀少的 bar 主导，且尺度不同。若某根 bar 没有成交，该比率本身未定义，
# 因为没有成交时单位成交金额的价格冲击毫无意义；估计器会将该 bar 从参与平均的窗口中排除，而不会使整个窗口变空，因此只有窗口内所有 bar 都没有成交时，
# 该特征才为 null。**Kyle lambda** 在过去一小时的滚动窗口内用带符号的订单流占比回归收益，并在此处本地实现：下面的恒等式形式预热恰好需要一个窗口，
# 而两步协方差计算则需要两倍窗口长度。
#
# **成交金额也统计两个市场的成交，这与订单流分母采用相同口径。** `vwap` 和 `volume` 只描述交易所成交；否则，若某根 bar 的交易全部发生在 TRF，
# 就会报告没有成交金额和价格冲击——这不表示该 bar 没有交易，而是本笔记本只看了一个市场。此处将两个市场的成交金额相加，并将 Amihud 所用价格设为两者的成交量加权平均，
# 使每个市场的成交量都按其实际成交均价计价。


# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    """在交易时段边界内的窗口上计算不确定性和价格冲击。"""
    ret = pl.col("mid_close").log().diff().over(ENTITY)
    df = df.with_columns(ret.alias("r1m"))
    return df.with_columns(
        *[
            pl.col("r1m").rolling_std(w).over(ENTITY).alias(f"rv_{w}m")
            for w in (W["fast"], W["decision"], W["slow"])
        ],
        pl.col("r1m")
        .pow(2)
        .ewm_mean(half_life=W["ewma_half_life"])
        .over(ENTITY)
        .sqrt()
        .alias(f"rv_ewma_{W['ewma_half_life']}m"),
        (pl.col("high_trade_price").log() - pl.col("low_trade_price").log()).alias("trade_range"),
        (pl.col("high_ask_price").log() - pl.col("low_bid_price").log()).alias("quote_range"),
        DOLLAR_VOLUME.alias("dollar_vol"),
        amihud_illiquidity(
            returns=pl.col("r1m"),
            volume=TRADED_VOLUME,
            price=DOLLAR_VOLUME / TRADED_VOLUME,
            period=W["slow"],
        )
        .over(ENTITY)
        .alias("illiq"),
    )


# %%
def kyle_lambda(df: pl.DataFrame) -> pl.DataFrame:
    """计算过去一小时滚动窗口内单位带符号订单流的价格冲击（Kyle，1985）。

    使用单次遍历恒等式 cov(r, s) = E[rs] - E[r]E[s] 和
    var(s) = E[s^2] - E[s]^2 构造，因此预热长度恰为一个窗口，而非两倍窗口长度。
    """
    window = W["hour"]
    r, s = pl.col("r1m"), pl.col("signed_vol_share")
    return (
        df.with_columns(
            r.rolling_mean(window).over(ENTITY).alias("_r"),
            s.rolling_mean(window).over(ENTITY).alias("_s"),
            (r * s).rolling_mean(window).over(ENTITY).alias("_rs"),
            s.pow(2).rolling_mean(window).over(ENTITY).alias("_ss"),
        )
        .with_columns(
            (
                (pl.col("_rs") - pl.col("_r") * pl.col("_s"))
                / (pl.col("_ss") - pl.col("_s").pow(2)).clip(lower_bound=EPS)
            ).alias("kyle_lambda")
        )
        .drop("_r", "_s", "_rs", "_ss")
    )


# %% [markdown]
# <a id="c4-hidden-liquidity-and-the-session-clock"></a>
#
# ### C.4 隐藏流动性与交易时段时钟
#
# FINRA 占比表示一根 bar 的成交量中有多少发生在交易所之外。它和其他特征一样，先在自身对应的 bar 上计算，再与另外两个基于成交记录的特征族一起通过
# `publish_with_lag` 延迟发布。
#
# 交易时段时钟以该 bar 在当日的位置占整个交易时段的比例表示。该比例的分子来自时钟，分母来自交易所公布的日程，因此两者在开盘前都已知。
# 一个看似直接的替代办法是除以该时段最终实际包含的 bar 数，但这会静默引入错误：该数是针对整个标的与交易时段组合汇总得到的，直到时段结束后才可得，
# 因此基于它构造的特征在决策作出时尚不存在。区块标记表示计划交易时段首尾配置的窗口，因此供应商在提前收盘后输出的 bar 不会落入任一区块。


# %%
def regime_and_clock_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算较慢变化的场外交易状态，以及 bar 在计划交易时段中的位置。"""
    finra = pl.col("finra_volume") / TRADED_VOLUME
    # `dt.hour()` 和 `dt.minute()` 返回 Int8，Int8 算术会发生回绕而非报错：9 * 60 得到 28，而不是 540。因此在乘法前先将两者扩宽。
    hour = pl.col("timestamp").dt.hour().cast(pl.Int32)
    minute = pl.col("timestamp").dt.minute().cast(pl.Int32)
    bar = hour * 60 + minute - (OPEN_HOUR * 60 + OPEN_MINUTE)
    length = pl.col("session_bars")
    edge = W["edge_block"]
    return df.with_columns(
        finra.rolling_mean(W["hour"]).over(ENTITY).alias("finra_share_60m"),
        bar.alias("bar_of_day"),
        (bar / length).clip(0.0, 1.0).alias("time_since_open"),
        (1.0 - bar / length).clip(0.0, 1.0).alias("time_to_close"),
        (bar < edge).cast(pl.Float64).alias("is_first_30m"),
        ((bar >= length - edge) & (bar < length)).cast(pl.Float64).alias("is_last_30m"),
    )


# %% [markdown]
# <a id="c5-multi-resolution-aggregates-and-the-cross-section"></a>
#
# ### C.5 多分辨率聚合与横截面
#
# 微观结构信号的衰减速度不同——订单流失衡可能在数分钟内回归，而价差偏离可能持续更久——因此快速特征族分别按快速、决策和小时窗口计算，
# 由模型学习哪个期限包含有效信息。聚合结果采用总和之比，而不是比率的平均值：对五根 bar 来说，问题是这五分钟**总成交量**中有多少属于主动成交；
# 只有五根 bar 的成交量相等时，五个逐 bar 占比的平均值才回答同一个问题。
#
# 横截面 z 分数在**单分钟内**针对其中有报价的标的计算。这既是作出决策时所面对的横截面，也是唯一能够消除市场整体变动而不跨越时间的分组方式。
# 它表达的是同一假设，而不是另一项新假设，因此特征登记表在同一行中同时登记原始水平值和 z 分数。

# %% [markdown]
# 下方每项分别列出一个源列、其聚合列使用的名称前缀，以及窗口。`SHARES` 用总和除以同一窗口内的成交量；`MEANS` 则对已经是比率的量取平均。

# %%
SHARES = {
    "signed_vol": ("signed_vol_share", (W["fast"], W["decision"], W["hour"])),
    "tick_imb_vol": ("tick_imb_share", (W["fast"], W["decision"])),
}
MEANS = {
    "rel_spread_close": ("rel_spread", (W["fast"], W["decision"], W["hour"])),
    "trade_to_mid_rel": ("trade_to_mid", (W["fast"],)),
    "microprice_dev": ("microprice_dev", (W["fast"], W["decision"])),
}


def multi_resolution(df: pl.DataFrame) -> pl.DataFrame:
    """再次计算快速特征族，分别采用快速、决策和小时窗口。"""
    return df.with_columns(
        [
            (
                pl.col(source).rolling_sum(w).over(ENTITY)
                / TRADED_VOLUME.rolling_sum(w).over(ENTITY)
            ).alias(f"{stem}_{w}m")
            for source, (stem, windows) in SHARES.items()
            for w in windows
        ]
        + [
            pl.col(source).rolling_mean(w).over(ENTITY).alias(f"{stem}_{w}m")
            for source, (stem, windows) in MEANS.items()
            for w in windows
        ]
    )


# %% [markdown]
# z 分数只按分钟分组。哪些列需要计算 z 分数由特征登记表推导，而不在此处再次列举：每个特征族登记的水平值都要排序，交易时段时钟除外；
# 该时钟在横截面上的值按构造本来就相同，因此其 z 分数会成为用零作分母的一列零值。
#
# 下列中间量用于组装各特征族，任何模型都不得读取：若将同期价格或未归一化成交量与同一中点价序列构造的标签并列交给模型，模型就等于读到了自己的答案。

# %%
INTERMEDIATE = {
    "mid_close",
    "signed_vol",
    "tick_imb_vol",
    "bar_of_day",
    "session_bars",
    "_stale_run",
}
RANKED_FAMILIES = [f.name for f in FAMILIES if f.name != "session_clock"]
LAGGED_FAMILIES = {f.name for f in FAMILIES if f.lag > 0}


def publish_with_lag(df: pl.DataFrame) -> pl.DataFrame:
    """按特征登记表声明的延迟，后移各特征族的水平值。

    每个特征都在其所描述的 bar 上计算，因此价格冲击估计器将收益与推动它的订单流关联，而非与上一根 bar 的订单流关联。
    随后再后移最终计算出的量；这就是“延迟发布”的含义：该值描述 bar t，但直到 t + lag 才可读取。

    对于同一实体上的过去窗口，后移最终特征与后移其输入是等价的；对于读取两个数据源的特征，两种做法则不等价。这就是该函数存在的全部理由。
    """
    levels = [c for c in df.columns if c not in LOADER_COLS and c not in INTERMEDIATE]
    claimed = assign_families(levels, FAMILIES)
    lag = {f.name: f.lag for f in FAMILIES}
    return df.with_columns(
        pl.col(c).shift(lag[family]).over(ENTITY)
        for c, family in claimed.items()
        if family in LAGGED_FAMILIES
    )


def cross_sectional(df: pl.DataFrame) -> pl.DataFrame:
    """在每分钟内、对有报价的候选范围计算各水平值的 z 分数。"""
    levels = [c for c in df.columns if c not in LOADER_COLS and c not in INTERMEDIATE]
    claimed = assign_families(levels, FAMILIES)
    columns = sorted(c for c, family in claimed.items() if family in RANKED_FAMILIES)
    return df.with_columns(
        (
            (pl.col(c) - pl.col(c).mean().over(WITHIN_MINUTE))
            / pl.col(c).std().over(WITHIN_MINUTE).clip(lower_bound=EPS)
        ).alias(f"{c}_xs")
        for c in columns
    )


# %% [markdown]
# 六个小节组合成一个函数，因此 D.3 可以在较短面板上重新运行整套构造并进行比较。构造时钟特征族之前先关联计划交易时段长度，
# 因为该特征描述的是交易所的交易日，而不是面板中的行数。


# %%
def build_features(bars: pl.DataFrame) -> pl.DataFrame:
    """在按标的、交易时段和时间排序的面板上，按依赖顺序构造每个特征族。"""
    return (
        bars.join(sessions, on="session_date", how="left")
        .pipe(cap_stale_quotes)
        .pipe(quote_features)
        .pipe(order_flow_features)
        .pipe(volatility_features)
        .pipe(kyle_lambda)
        .pipe(regime_and_clock_features)
        .pipe(multi_resolution)
        .pipe(publish_with_lag)
        .pipe(cross_sectional)
        .drop("_stale_run")
    )


# %%
built = build_features(bars)
feature_cols = sorted(c for c in built.columns if c not in LOADER_COLS and c not in INTERMEDIATE)
assignment = assign_families(feature_cols, FAMILIES)
print(f"{built.height:,} rows carrying {len(feature_cols)} features in {len(FAMILIES)} families")

# %% [markdown]
# 无论采用四种窗口中的哪一种，成交量占比都不可能超过总成交量。此前使用错误分母时，这条断言无法通过；运行断言也比后来绘图才发现问题成本更低。

# %%
SHARE_COLUMNS = [
    c
    for c in feature_cols
    if c.startswith(("signed_vol_share", "tick_imb_share")) and not c.endswith("_xs")
]
_worst = built.select(pl.max_horizontal([pl.col(c).abs().max() for c in SHARE_COLUMNS])).item()
assert _worst <= 1.0, f"an order-flow share reached {_worst:.1f}, so its denominator is a part"
print(f"{len(SHARE_COLUMNS)} order-flow shares, largest magnitude {_worst:.4f}")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构造读取什么
#
# 上文涉及四类运算。**滚动窗口**——所有已实现波动率、多分辨率聚合、Amihud 平均值以及构造 Kyle lambda 所用的四个矩——都在当前 bar 结束，向前读取固定数量的 bar，
# 且始终**处于同一标的、同一交易时段内**，因此不会跨夜。**偏移**有两种用途：在特征构造中用于计算序列差分；在 `publish_with_lag` 中则将已计算出的值延迟到
# 实际可读取该值的 bar。**同期关系**——价差、深度失衡、microprice 偏离和报价区间——只读取当前 bar 自身的报价，不读取其他 bar。**横截面统计量**——z 分数——
# 使用 `.over("timestamp")`，读取该分钟内所有有报价的标的，而不读取任何更早或更晚时间的数据；它在发布延迟之后计算，因此该分钟的横截面排序依据的是当时已可读取的信息。
#
# **三个特征族延迟发布，另外三个不延迟；登记表规定了这一划分。** 报价流动性、microprice 和波动率读取报价流，报价一更新便会传输出来。
# 订单流、价格冲击和隐藏流动性读取成交记录，其中可能含有尚未发布的场外成交——因此成交区间也要延迟发布；在两个区间特征中，它是唯一一个非同期特征。
#
# 交易时段时钟是第五类运算。它读取交易所公布的日程，在交易时段开盘前即可获知，不依赖面板中的任何一行。这五类运算都不涉及拟合——此处没有任何边界、缩放器或编码器
# 需要估计一次参数后再应用于每一行。D.2 检查窗口；D.3 同时检查这五类运算。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热
#
# 截至当前的过去窗口必须有足够的 bar 才能产生数值；由于实体按标的和交易时段划分，每个窗口每天早晨都会重新预热。审计会检查所需长度，而不只作文字描述：
# 若某列在窗口尚未填满时就有数值，便意味着它读取了不存在的 bar，断言会对此报错。若窗口输入本身是差分序列，下方计数会比窗口长度多一，
# 因为交易时段的第一根 bar 没有前一根 bar 可供计算差分。

# %%
warmup_audit(
    built,
    {
        "kyle_lambda": W["hour"] + 1,
        "finra_share_60m": W["hour"] + 1,
        "signed_vol_share_60m": W["hour"],
        "rel_spread_60m": W["hour"],
        "illiq": W["slow"] + 1,
        f"rv_{W['slow']}m": W["slow"] + 1,
        f"rv_{W['decision']}m": W["decision"] + 1,
        "microprice_dev_15m": W["decision"],
        f"rv_{W['fast']}m": W["fast"] + 1,
        "r1m": 2,
    },
    entity=ENTITY,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 截去留出期后数值不变
#
# 截至当前的过去统计量、同期统计量和分钟内统计量有一个值得直接检验的性质：在留出期之前截断的面板上重新计算后，两份面板共有行上的数值应保持不变。
# 对整列拟合的参数则不具备这一性质，因为截短数据列会改变参数，也会改变应用该参数的每一行。对比两次构造结果可以一次检查所有输出列，
# 不依赖任何人是否事先标记了拟合变换。一边有数值、另一边为 null，也算作差异。
#
# 这项检查尤其适用于横截面 z 分数。它在单分钟内计算，因此按日期截短面板会移除完整的分钟，保留下来的分钟仍有相同的成分股。此检查旨在捕获对全样本计算的 z 分数：
# 截短面板会改变均值和标准差，进而改变每一行的数值。

# %%
_before = pl.col("timestamp").dt.date() < HOLDOUT_START
_emitted = [*PANEL_KEY, *feature_cols]
pre_holdout = built.filter(_before).select(_emitted)
# 只有确实截去了一些行，截去行的检查才有意义。若面板在留出边界之前就已结束，两次构造包含相同的行；即使没有任何数据被截去，下方比较也会通过。
assert pre_holdout.height < built.height, (
    "no row falls on or after the holdout, so this comparison withholds nothing"
)
agreement = assert_values_agree(
    pre_holdout,
    build_features(bars.filter(_before)).select(_emitted),
    columns=feature_cols,
    keys=PANEL_KEY,
)
agreement.filter(pl.col("column").is_in(["kyle_lambda", f"{PRIMARY_SIGNAL}_xs", "finra_share_60m"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖情况
#
# 面板键为 `symbol` + `timestamp`。加载器提供的所有原始列都被排除，包括买卖报价及其数量、成交位置分桶、成交量、VWAP 和报价计数；
# 如果模型同时读到同期价格和由同一中点价序列构造的标签，就等于读到了自己的答案。组装特征族所用的五个中间量也一并排除。
#
# 统一应用一次 null 策略：只有一分钟收益、已实现波动率和 Kyle lambda 这三列都已完成预热时才保留该行；价格冲击和波动率特征族以这三列为筛选条件，
# 其中一小时窗口的 Kyle lambda 是限制条件。要求该窗口就覆盖了同一特征族的所有较短窗口；C.5 节较长窗口的特征也会在同一根 bar 上产生数值，F1 展示了这一点。
#
# 策略保留的面板并非处处稠密，所有缺口都来自同一原因。两个市场都没有成交的 bar 没有成交金额、Amihud 值，也没有成交价到中点价的成交量加权距离；
# 而且只要窗口内有一个 bar 缺失，Amihud 平均值就会将整个窗口置为 null，因此这类 bar 占比虽小，造成的行数损失却大得多。下方结果单元会分别报告二者。
# 这些行保留 null，而不是填入伪造的数值；F1 显示了这造成的两个成交记录特征族覆盖缺口。
#
# 该策略还会直接损失一个特征；下方通过计算明确指出这一点，而不等待读者自行发现。Kyle lambda 需要一小时的 bar，因此矩阵从每个交易时段开始后一小时才有数据；
# 而 `is_first_30m` 标记交易时段的前半小时，所以所有可能令该标记为真的 bar 都已被删除，该列最终恒为零。仍保留该列，是因为它属于交易时段时钟特征族定义的四个标记和比例之一；
# 下方断言会记录它在此处没有信息，而不让读者从模型结果中才发现这一点。

# %% [markdown]
# 输出特征使用 Float32，而非 Float64。一个包含 1,690 万行、66 个特征列的分钟面板，Float64 格式占 8.9 GB，Float32 格式占 4.5 GB；
# 每个使用方在拟合前都要将整个矩阵载入内存。Float32 约有七位十进制有效数字，超过此处各种量所能达到的精度：这些量是比率、经秩归一化的横截面统计量，
# 以及以美分报价的价格滚动矩。真正关键的精度在更早的特征构造阶段就已用于滚动求和，而这些计算仍使用 Float64——只有最终输出才降精度。
# 需要 Float64 的估计器会自行一次性升精度，不必让每个使用方在磁盘和面板中都为此付出代价。

# %%
WARMUP_GATE = ["r1m", f"rv_{W['slow']}m", "kyle_lambda"]
features = (
    built.select([*PANEL_KEY, *feature_cols])
    .drop_nulls(subset=WARMUP_GATE)
    .sort(PANEL_KEY)
    .with_columns(pl.col(feature_cols).cast(pl.Float32))
)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assert {features.schema[c] for c in feature_cols} == {pl.Float32}, "features must emit Float32"

# %% [markdown]
# 任何输出特征若为常数，本笔记本都必须说明原因。只有一个取值的列无法排序，也无法提供条件信息；而裁剪表达式最容易掩盖这种问题：`.clip(0, 1)` 会将上游任意算术错误
# 变成看似合理的常数，而不是报错。其他检查也无法发现它——常数列会按时完成预热、在截去后续日期后仍完全一致，而且没有 null——因此这里明确进行检查。

# %%
DEAD_BY_WARMUP = ["is_first_30m"]
assert W["hour"] >= W["edge_block"], "the open block is inside the warmup only if it is shorter"
assert features["is_first_30m"].max() == 0, "the open block survived a 60-bar warmup"
_variety = features.select(pl.col(c).n_unique().alias(c) for c in feature_cols)
_flat = [c for c in feature_cols if _variety[c][0] <= 1 and c not in DEAD_BY_WARMUP]
assert not _flat, f"features that take a single value across the emitted matrix: {_flat}"
print(f"{len(feature_cols) - len(DEAD_BY_WARMUP)} features vary; {DEAD_BY_WARMUP} dead by warmup")
# 这是策略调仓所依据的决策网格，F3 和 F6 会读取它。若按每分钟绘图，呈现的将是一种实际决策并未采用的频率。
DECISION_TIMES = (
    features.filter(pl.col("timestamp").dt.minute() % DECISION_MINUTES == 0)["timestamp"]
    .unique()
    .sort()
)
decisions = features.filter(pl.col("timestamp").is_in(DECISION_TIMES))
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %%
WARMUP_BARS = max(f.lookback for f in FAMILIES)
coverage = family_coverage(features, assignment, every="1mo")
dropped = built.height - features.height
print(
    f"{len(feature_cols)} features, {features.height:,} rows, {features['symbol'].n_unique()} symbols"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup {WARMUP_BARS} bars")
print(f"{dropped:,} rows dropped by the null policy ({dropped / built.height:.1%})")
print(f"thinnest family-month {min(coverage[c].min() for c in set(assignment.values())):.3f}")
print(f"{len(DECISION_TIMES):,} decision minutes carrying {decisions.height:,} rows")
# 两个市场都没有成交的 bar 会造成什么影响：该 bar 自身没有成交金额，并会使包含它的整个 Amihud 窗口置为 null。
_untraded = features["dollar_vol"].null_count() / features.height
print(
    f"bars with no prints {_untraded:.2%} of rows, but illiq null on {features['illiq'].null_count() / features.height:.2%}"
)

# %% [markdown] tags=["results"]
# 矩阵包含 **66 个特征**，覆盖 **115 个标的**、**505 个交易时段**，共 **16,871,167 行**，时间范围为 **2020-01-02 10:31** 至 **2021-12-31 15:59**。
# null 策略删除了 **3,153,863 行**，占 **15.7%**：其中包括每个交易时段中 Kyle lambda 生成前的一小时预热，以及发布延迟导致的额外一根 bar；
# 因此面板从 10:31 开始，而非开盘时。价格冲击特征族覆盖率最低的月份为 **0.996**。其中，**1,076,821** 行落在 15 分钟决策网格的 **10,562 个**分钟上，
# 这是 F3 和 F6 读取的子集。
#
# 两个市场都没有成交的 bar 占矩阵的 **0.05%**，但其中没有 Amihud 值的行只占 **0.00%**。Amihud（2002）对有成交的时段内比率取平均，
# 因此没有成交的 bar 会从窗口计算中跳过，而不会使整个窗口结果为空；简单滚动平均则会将该缺口传播到窗口包含它的全部 30 根 bar。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖情况随时间的变化
#
# 此处的预热发生在日内，而不是历史样本初期——每天早晨都要重新经历，并且一行数据进入矩阵前就已经完成——因此边界位于面板的第一个月，而不是一年之后；
# 任何特征族的覆盖率都不会逐渐爬升到满值。纵轴使用数据实际覆盖的范围，而非 0 到 1，因为本图展示的差异都集中在纵轴顶部很窄的一段内。
#
# 图中的分组与特征登记表一致。七个特征族中有五个在每一行都完整：三个读取报价流的特征族、交易时段时钟，以及平滑后的场外成交占比；后者是两个不会同时缺失的成交量之比。
# 另两个读取成交记录的特征族则不完整，因为两个市场都没有成交的 bar 无法定义其中任何一个特征。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=features["timestamp"].min(),
    title="Only what a trade defines is ever missing",
    subtitle="Monthly non-null share per feature family, after the null policy",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis spanning "
        "roughly 0.990 to 1.0. Five families - quote liquidity, microprice, volatility, hidden "
        "liquidity and session clock - lie exactly on one for the whole sample, drawn on top "
        "of each other as a single flat line at the top. The order flow family runs below it "
        "between about 0.9957 and 0.9990, and the price impact family is the lowest and most "
        "ragged, between about 0.9913 and 0.9993, dipping hardest in the first month and "
        "again in mid-2020. The two lower lines track each other closely and both fall away "
        "in the final month."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="minute bars",
    title="Everything read off the trade tape waits a bar; the quotes do not",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback: 60 minute bars for quote liquidity, volatility, "
        "order flow, price impact and hidden liquidity, 15 for the microprice family, and "
        "none for the session clock. The quote liquidity, volatility and microprice bars run "
        "flush to the decision line. The order flow, price impact and hidden liquidity bars "
        "each stop one bar short of it, and the gap is hatched - the delay with which a "
        "TRF print becomes public."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的表现
#
# 四项性质决定这份矩阵是否可用：各特征的取值尺度、横截面分化是否足以排序、多少列只是同一排序的不同名称，以及特征值能持续多久。
# 它们是否具有预测力由 `05_evaluation` 回答，并在那里逐折检验，而不是在此处基于全样本检验。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 订单流特征族按便于判断的尺度展示：逐 bar 失衡、同一指标在快速、决策和小时窗口上的值，以及决策窗口版本的横截面形式。
# 聚合的 bar 越多，占比越趋近于零；z 分数则把一个有界且大量取值并列的量变为无界量——同时保留两者正是为了呈现这种差别。

# %%
plot_feature_distributions(
    features,
    [
        "signed_vol_share",
        "signed_vol_share_5m",
        PRIMARY_SIGNAL,
        "signed_vol_share_60m",
        f"{PRIMARY_SIGNAL}_xs",
        "tick_imb_share_15m",
    ],
    title="Aggregating order flow over more bars concentrates it toward zero",
    subtitle="Order-flow family across all symbol-minutes, display tails clipped",
    alt=(
        "Six histograms in two rows. The per-bar signed volume share fills its full range "
        "from minus one to one, a broad symmetric peak at zero with tails that reach the "
        "bounds. The five-minute, fifteen-minute and sixty-minute aggregates are the same "
        "shape over progressively narrower ranges - about plus or minus 0.75, 0.5 and 0.3 - "
        "so each is a taller, tighter bell than the one before it. The cross-sectional "
        "z-score of the fifteen-minute share spans about minus three to three, and the "
        "fifteen-minute tick imbalance is close to its signed-volume twin."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略需要标的之间存在差异。若某分钟的区间收窄至零，那么无论订单流的平均水平如何，都没有可排序的差异。此图只读取决策网格：
# 若按每一分钟绘制区间，呈现的将是一种实际决策并未采用的频率。

# %%
plot_cross_sectional_dispersion(
    decisions,
    PRIMARY_SIGNAL,
    every="1mo",
    title="The cross-section of order flow never collapses to one view",
    subtitle=f"Interdecile band of {PRIMARY_SIGNAL} on the decision grid, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of the fifteen-minute signed volume "
        "share across the universe, by month, with the median drawn through it. The median "
        "runs flat along zero for the whole sample. The band is roughly symmetric about it "
        "at plus or minus 0.18, holds that width from the start of 2020 to the end of 2021 "
        "with a slight bulge around late 2020, and never narrows toward the median."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 使用距离 $1 - |\rho|$ 进行聚类，会将排序关系相同或相反的特征归在一起。在切分线以上，两项特征相近到线性模型无法区分它们的贡献。
# 本图只呈现聚类结果。接下来 `05_evaluation` 的工作比从每组中选出一项更窄：它会统计超过同一阈值的特征对，并独立评估每个特征；
# 保留哪一项属于建模决策，由第 11 章作出。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="Each level and its z-score are one ordering under two names",
    subtitle=rf"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = {CUT}$",
    alt=(
        "Dendrogram of all 66 features, leaves labelled on the right. The dominant structure "
        "is that almost every level joins its own cross-sectional z-score at a distance near "
        "zero, so the tree reads as a column of tight pairs. Those pairs then group by "
        "family: the four spread windows with the quote rate and the quote range, the "
        "signed-volume and tick imbalance horizons together, the three nested realized "
        "volatilities with the EWMA, and the microprice deviations with the depth imbalance. "
        "The trade range and the impact regression join the volatility group well above the "
        "cut, and the off-exchange share pairs with its z-score and joins the dollar-volume "
        "and Amihud pair only far above the cut. At the foot, time "
        "since open and time to close form one pair at distance zero, because each is one "
        "minus the other; the last-30-minutes flag joins them around 0.5; and the "
        "first-30-minutes flag stands alone against the root, sharing an ordering with "
        "nothing because it is constant in this matrix."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处截断冗余树后，66 列特征分为 **28 个簇**，因此矩阵中远超一半的列重复了其他列已有的排序关系。
# 其中几乎全部来自水平值与 z 分数的配对，这是有意为之：二者是在两种尺度上表达同一假设，模型可以自行选择使用哪一种。此处和 `05_evaluation` 都不会删除簇内成员；
# 下一阶段会报告相关特征对并独立评估每个特征，保留哪一项由第 11 章决定。

# %%
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 左图展示特征本身的自相关，计算到 15 分钟决策频率的十次调仓为止。它按标的和交易时段分别估计，因为矩阵中的每个窗口每天早晨都会重启；
# 隔夜前后的两根 bar 之间不存在可解释的滞后关系。右图则在相邻决策时点之间，对排序而非水平值提出同一个问题。
#
# 两幅图共同展示决策不断推进时特征还剩下多少信息——左图看其自身数值，右图看它为标的给出的排序；这有助于理解换手，但并不直接测量换手。
# 策略实际交易哪些标的，还取决于每侧选择多少标的、如何配置权重，以及候选范围如何变化；这些都不由此处决定。这里能判断的是方向：
# 若特征排序保持稳定，下次决策时排在前后的大致仍是相同标的，读取该特征的策略就没有太多交易理由；若排序关系消失，则会排出一组新的标的，并承担第 18 章评估的成本。
# 这两种情况都不能说明特征是否有预测力；那是 `05_evaluation` 要回答的问题。
#
# 排序决定选中哪些标的，而排序与水平值可能表现不同：下方相对价差的自身水平在几次调仓后几乎不再保留，但标的排序仍与上一次决策时几乎相同。
# 因此两项指标都要绘出，订单流失衡也要按四种窗口计算，而不是只用一种窗口。

# %%
plot_persistence(
    decisions.with_columns(pl.col("timestamp").dt.date().alias("session_date")),
    ["signed_vol_share", PRIMARY_SIGNAL, "rel_spread_close", f"rv_{W['slow']}m", "kyle_lambda"],
    entity=ENTITY,
    max_lag=10,
    decision_dates=DECISION_TIMES.to_list(),
    title="Order flow is spent by the first rebalance; the state variables are not",
    subtitle=f"Within symbol-session, to 10 rebalances of the {DECISION_MINUTES}-minute schedule",
    alt=(
        "Two panels. On the left, autocorrelation against lag in decision bars, one to ten. "
        "Kyle's lambda and the thirty-minute realized volatility start near 0.8 at the first "
        "lag and fall steeply, reaching zero by about the seventh. The relative spread starts "
        "near 0.2 and decays gently to zero. Both order-flow series start below 0.1 and stay "
        "flat along zero for every lag. The bootstrap ribbons are too narrow to "
        "read. On the right, the cross-sectional rank correlation between consecutive "
        "rebalances: Kyle's lambda, the realized volatility and the relative spread form a "
        "tight group between about 0.75 and 0.85, the fifteen-minute signed volume share "
        "reaches about 0.3, and the per-bar one is close to zero."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# Parquet 文件旁会写入侧车记录，记载特征值摘要、行数、键列，以及生成该文件所依据数据的摘要。本阶段不读取上游案例研究的其他产物——标签由
# `05_evaluation` 关联，而非在此处关联——因此侧车记录的只是加载的分钟面板，并且仅限本阶段实际使用的列和窗口。摘要基于内容而非文件字节计算，
# 所以行顺序和 Parquet 元数据不会改变摘要，而任何特征值变化都会改变它。这正是注册表自身哈希所缺少的性质：注册表记录特征集的*名称*，却不记录特征集的*值*。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/nasdaq100_microstructure/03_financial_features.py",
    inputs={"load_nasdaq100_bars": value_digest(bars.select(READ))},
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **每个窗口都按交易时段截断，而不只是按标的分组。** 跨夜的日内统计量会测量到隔夜跳空；在分钟网格上，这一跳空比特征本来要捕捉的任何变动都大。
#   将“标的与交易时段”组合设为实体，才能确保 D.2 的预热断言对每一行含义一致。
# - **按交易日程衡量时段，而不是按实际到达的 bar 数。** 实际 bar 数是整个交易时段的汇总量，因此基于它构造的特征在时段结束前无人可得；
#   提前收盘时，供应商填充的网格还会让这个数值既不可得又不正确。
# - **输入若延迟发布，就需要施加延迟，无论这段延迟看起来多短。** 十秒相对于一分钟 bar 虽短，但并非零；将一个六十分钟平均值延迟一根 bar 的代价微不足道。
# - **已发布的特征名称就是一项规格。** Amihud 非流动性是在一个窗口内对单位成交金额绝对收益取平均。单根 bar 的两者之比是另一种统计量，尺度也不同；
#   若仍使用同一名称，就无法与该名称的其他用法比较。应调用库的估计器，或者为该列另取名称。
# - **直接验证截去后续日期后数值不变，而不是只凭推理认定如此。** 在较短面板上重建矩阵并比较数值，可以捕获跨样本拟合的变换，包括无人想到要标记的那些变换。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 矩阵按一分钟采样，而决策网格为十五分钟，因此在每行上训练的模型会将每个 15 分钟标签重复看到十五次。重叠问题由 `05_evaluation` 定价，并由下游模型加权处理；
#   此处不抽样，因为稀疏化矩阵会丢掉它本来要承载的快速特征族。
# - 输出矩阵中的 `is_first_30m` 恒为零。价格冲击回归所需的一小时预热会删除该标记所涉及的所有 bar，因此开盘时段——当天交易最繁忙的部分——
#   完全无法在此矩阵中表示。E 节通过断言标明该列没有信息，而非留待读者发现；但矩阵仍无法纳入开盘时段的信息。
# - 提前收盘日中，供应商仍会输出带有交易所收盘后时间戳的 bar，因此这里的半日交易时段数据会被填充到完整交易日。B 节按公布的日程删除这些 bar，
#   所以恰好在这些日期，矩阵会比原始面板短。
# - 成交位置根据当时有效报价分配，因此报价陈旧的 bar 仍会将成交量归入某一侧，而非两侧都不归入。陈旧报价上限限制了这种情况持续的时间，
#   但不会纠正上限范围内那些 bar 的分类。
# - 此处的每个特征都是预先写定的规则。`04_model_based_features` 会增加由模型输出构成的特征，其规则由数据估计得到。
