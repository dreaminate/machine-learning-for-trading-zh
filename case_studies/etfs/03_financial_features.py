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
# <a id="etfs-feature-engineering"></a>
#
# # ETF：特征工程
#
# 这里的每个模型都通过该矩阵观察市场，因此当前可计算的内容限定了之后能够学到什么。每个特征都回答一个问题：作出持仓决策时，哪些观测已经可用，特征又如何利用这些观测？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在编写特征计算代码前，明确其时间约定——回看窗口和信息滞后。
# - 计算不读取决策时间戳之后观测值的滚动统计量和横截面统计量；若输入在决策时点尚不可用，则声明相应滞后。
# - 通过扣留较晚日期并验证所有特征值保持不变，区分滚动统计量与在全样本上拟合的统计量。
# - 在模型使用特征集前，检查其尺度、离散程度、冗余性和衰减情况。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中位置、前置条件和产物
#
# 第 8 章第 8.1–8.6 节。通过 `load_etfs()` 读取拆股和分红调整后的日线，通过 `load_macro()` 读取美国国债恒定期限利率序列，并读取 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 生成的可交易资格门槛 `eligibility.csv`，以及 `config/setup.yaml`。输出 `features/financial.parquet` 和旁侧的 `.digest.json`，供 [`05_evaluation`](05_evaluation.ipynb) 读取，并逐折检验其中是否包含预测信息。[`04_model_based_features`](04_model_based_features.ipynb) 会基于相同价格构建第二个特征矩阵，其中的特征本身由模型输出；`05_evaluation` 会对两者一起评估。

# %%
"""ETF：特征工程。"""

import logging
from datetime import date

import polars as pl
import yaml
from ml4t.engineer.features.momentum import adx, aroon, cci, macd, rsi, stochastic
from ml4t.engineer.features.regime import choppiness_index, hurst_exponent
from ml4t.engineer.features.trend import ema, sma
from ml4t.engineer.features.volatility import bollinger_bands, natr
from ml4t.engineer.features.volume import obv

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    clip_within_date,
    cross_sectional_percentile,
    drawdown_block,
    families_from_config,
    family_coverage,
    momentum_volatility_block,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    rolling_zscore,
    trailing_volume_ratio,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs, load_macro
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()
logging.disable(logging.INFO)

CASE_DIR = get_case_study_dir("etfs")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 样本起始日期是一个参数，因此无需编辑 Notebook 就能在较短时间窗口内重建矩阵；若不设置，则读取完整历史。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、参与排序的特征列表、市场状态阈值、决策周期和留出边界都在 `config/setup.yaml` 中声明，并在此处绑定。若 Notebook 自行创建数值，就会为流水线中其他环节从单一位置读取的决策引入第二个事实来源。预测周期决定持久性图需要观察多远，因为特征的排序至少要持续一个决策周期，才能适用于该决策频率。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOWS = setup["features"]["windows"]
OSCILLATORS = setup["features"]["oscillators"]
STATE = setup["features"]["state"]
RANKED = setup["features"]["ranked"]
REGIME_THRESHOLD = setup["features"]["regime_threshold"]
MACRO_LAG_DAYS = setup["modeling"]["latent_factors"]["macro_context"]["availability_lag_days"]
DECISION_CYCLE = int(resolve_label_horizon("etfs", setup["labels"]["primary"], setup).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

print(f"{len(FAMILIES)} feature families are declared, each with its own lookback and lag")
print(
    f"Positions are re-decided every {DECISION_CYCLE} sessions, so a feature has to hold its "
    f"ordering that long to be usable at this cadence"
)
print(
    f"Dates from {HOLDOUT_START} onward are the holdout; D.3 rebuilds the matrix without them "
    f"and compares the two builds value by value"
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设认为哪些信息应当有效
#
# 该假设是横截面的，关注的是持续性：在覆盖股票、债券、商品和货币的高流动性 ETF 中，相对其他基金上涨的基金，在接下来的一个月是否会继续表现较好。由此推出三点。
#
# 排名依据是过去的相对表现，因此矩阵包含八种周期的收益和风险调整收益，而非只用一种周期——该效应出现在哪个周期应由实证决定，而非作为建模假设。跳过近期的构造会从六个月和十二个月窗口中排除最近一个月，因为最近一个月的反转倾向与此前月份的延续效应相反。
#
# **条件变量**是市场状态：只有资产表现存在分化时，跨资产轮动才有效，因此矩阵还包含波动率、回撤、趋势强度、股债相关性和收益率曲线形态。这些特征不会彼此排序，而是说明排序是在何种环境下形成的；注册表的 `role` 列记录了这一点，任何断言都无法仅从数值中推断出来。
#
# **表示方式**与指标本身同样重要。原始收益的分布会随时期波动率变化，因此 `config/setup.yaml` 中列为排序特征的三项——六个月收益、其风险调整版本以及三个月波动率——除了保留原值，还会转换为横截面百分位，从而在构造上实现跨日期比较。
#
# 特征注册表在 `config/setup.yaml` 中声明，每个特征族占一行，说明它读取什么数据、回看多远、滞后多久。`lag` 为零表示决策时点即可获得输入；此处所有基于价格的特征族均如此，因为决策在收盘时作出，下一开盘时执行。收益率曲线是唯一例外，滞后一个交易时段：日期为 $t$ 的国债序列被视为从 $t+1$ 收盘时起可用，这是 `config/setup.yaml` 声明的案例研究宏观数据政策。正因存在这一滞后，它单独成为一个特征族，而不与读取价格数据的跨资产相关性共用特征族。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测时间
#
# 有三类输入。日线已按拆股和分红调整，因此滚动收益跨越公司行动时不会产生跳变。可交易资格门槛是 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 写出的基金—年份表；根据基金前一年的平均成交额决定其当年是否纳入，因此成员资格只由已知信息决定，2019 年才上市的基金不可能出现在 2011 年的排序中。第三类输入是 10 年期减 2 年期国债利差，也是唯一在决策时点尚未可用的输入；C.4 节说明如何处理。

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
if START_DATE is not None:
    prices = prices.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

eligibility = pl.read_csv(CASE_DIR / "eligibility.csv")
yield_curve = (
    load_macro()
    .select("timestamp", ((pl.col("dgs10") - pl.col("dgs2")) / 100).alias("slope"))
    .drop_nulls()
    .sort("timestamp")
)
print(
    f"{len(prices):,} daily bars covering {prices['symbol'].n_unique()} of the "
    f"{len(setup['universe']['assets'])} declared funds, {prices['timestamp'].min()} to "
    f"{prices['timestamp'].max()}"
)
print(f"The tradability gate admits {len(eligibility):,} fund-years")
print(
    f"The Treasury spread carries {len(yield_curve):,} rows, one per calendar day from "
    f"{yield_curve['timestamp'].min()} to {yield_curve['timestamp'].max()}, repeating the last "
    f"published value on weekends and holidays"
)

# %% [markdown]
# 下方最长窗口包含 252 个交易时段，约为一个交易年，因此基金拥有多少历史数据，决定了何时才能开始计算某项特征。按各基金首根 K 线所在年份分组，可以看出这一限制具体影响哪些基金。表格应关注两类基金的差别：一类从样本开始就存在，第一年内即可填满所有窗口，之后不再掉出；另一类陆续上市，每只基金在上市后的第一年内，其长窗口特征都会产生空值。前一类构成 F1 中覆盖率下降的尾部，并由 E 节的空值策略移除；这也解释了为何特征矩阵比价格历史晚一年开始。

# %%
prices.group_by("symbol").agg(
    pl.col("timestamp").min().alias("first"), pl.len().alias("sessions")
).with_columns(pl.col("first").dt.year().alias("first traded")).group_by("first traded").agg(
    pl.len().alias("funds"),
    pl.col("sessions").min().alias("fewest sessions"),
    pl.col("sessions").median().cast(pl.Int32).alias("median sessions"),
).sort("first traded")

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构造：每个特征族单独成节
#
# <a id="c1-momentum-volatility-and-their-differences"></a>
#
# ### C.1 动量、波动率及其差分
#
# 滚动收益、波动率和风险调整收益这一组特征来自与其他面板案例共用的 `case_studies/utils`，因此 `ret_126d` 无论在哪里使用，都采用相同构造和分母保护逻辑。此处保留的是针对本标的范围的特征：跳过近期的窗口、不同周期之间的差分，以及短期与长期波动率之比。跳过近期的成对窗口会依据 `config/setup.yaml` 声明的月度交易时段数，同时计算起始位置和被跳过区间，因此被跳过的月份与窗口之间不会发生错位。


# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    """共用的滚动特征组，以及本案例研究在其基础上构建的差分特征。"""
    df = momentum_volatility_block(
        df,
        entity="symbol",
        return_windows=WINDOWS["momentum"],
        volatility_windows=WINDOWS["volatility"],
    )
    month = WINDOWS["skip_recent"]
    held = pl.col("close").shift(month).over("symbol")
    return df.with_columns(
        (held / pl.col("close").shift(12 * month).over("symbol").clip(lower_bound=EPS) - 1).alias(
            "skip_recent_12_1"
        ),
        (held / pl.col("close").shift(6 * month).over("symbol").clip(lower_bound=EPS) - 1).alias(
            "skip_recent_6_1"
        ),
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("mom_accel_short"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("mom_accel_medium"),
        (pl.col("ret_126d") - pl.col("ret_252d")).alias("mom_accel_long"),
        (pl.col("vol_21d") / pl.col("vol_63d").clip(lower_bound=EPS)).alias("vol_ratio_short"),
        (pl.col("vol_63d") / pl.col("vol_126d").clip(lower_bound=EPS)).alias("vol_ratio_medium"),
    )


# %% [markdown]
# <a id="c2-oscillators-trend-ratios-and-range"></a>
#
# ### C.2 振荡指标、趋势比率与价格区间
#
# 本组所有特征都将单只基金的价格与其近期路径进行比较。它们分为四组；读者需要先了解各组的测量对象，才能解读该矩阵。
#
# **价格在近期区间内的位置。** 相对强弱指数在其窗口内比较收盘上涨的交易时段与收盘下跌的交易时段，并将结果限定在 0 到 100 之间；因此 50 表示上涨与下跌幅度相当。随机指标也使用这一尺度，表示收盘价在窗口最低价和最高价之间的位置。商品通道指数衡量相同概念，但没有上下界：交易时段的最高价、最低价和收盘价均值，距离该均值在整个窗口平均偏差中有多远。第四项是布林带 %B；Notebook 根据上下轨计算它，而非直接调用现成值：0 表示比窗口收盘均值低两个标准差，1 表示高两个标准差，该值表示收盘价处于两者之间的位置。
#
# **价格趋势的强度。** 平均趋向指数汇总每个交易时段之间的变动中，单向移动相对于来回波动占了多少，但不指明方向，因此可以区分趋势与区间震荡，而不押注任何一侧。Aroon 衡量窗口高点和低点分别出现得有多近；两个计数相减得到一个数值，若高点出现得更近则为正。移动平均收敛发散指标是收盘价的快速与慢速指数移动平均之间的差；价格变动加速时差值扩大，趋势转向时则穿越零线。
#
# **价格变动幅度以及变动过程中走过的路程。** 标准化平均真实波幅表示典型交易时段内最高价到最低价的跨度（计入隔夜跳空）占价格的百分比；按价格标准化后，才能比较报价水平不同的基金。混沌指数将逐时段累加的跨度除以整个窗口的跨度：市场大幅来回波动、最终收在接近起点的位置时，该指数较高；若价格沿直线方向运行，则指数较低。Hurst 指数考察随着区间长度增加，价格变动幅度的增长速度相对于独立增量是更快还是更慢。高于二分之一时，价格变动后倾向于沿同方向继续；低于二分之一时，倾向于反转；等于二分之一则符合随机游走。它通过同时比较多个区间长度下累计变动的范围与离散程度进行估计，因此需要远长于本组其他指标的窗口。
#
# **价格相对于自身均线的位置。** 收盘价分别除以 50 和 200 个交易时段的简单移动平均，以及 26 个交易时段的指数移动平均。比值大于 1 表示基金交易价格高于相应均线。采用除法而非减法，使这三项指标能够跨基金比较，原理与以价格标准化区间相同。
#
# 这些指标都来自 `ml4t.engineer.features`，而非在此自行编写。同一振荡指标的不同实现可能因平滑约定而得出不同数值——例如，Wilder 递归平均与对相同上涨幅度使用简单移动平均会产生不同结果。共享实现可确保 `rsi_14` 在九个案例研究中含义一致。


# %%
def oscillator_features(df: pl.DataFrame) -> pl.DataFrame:
    """有界振荡指标、移动平均比率、标准化区间和状态指数。"""
    adx_p, stoch_p, aroon_p = OSCILLATORS["adx"], OSCILLATORS["stochastic"], OSCILLATORS["aroon"]
    natr_p, chop_p, hurst_p = OSCILLATORS["natr"], OSCILLATORS["choppiness"], OSCILLATORS["hurst"]
    ema_p, bb_p = OSCILLATORS["ema"], OSCILLATORS["bollinger"]
    df = df.with_columns(
        *[rsi("close", period=p).over("symbol").alias(f"rsi_{p}") for p in OSCILLATORS["rsi"]],
        macd("close", fast_period=OSCILLATORS["macd_fast"], slow_period=OSCILLATORS["macd_slow"])
        .over("symbol")
        .alias("macd_line"),
        adx("high", "low", "close", period=adx_p).over("symbol").alias(f"adx_{adx_p}"),
        *[
            cci("high", "low", "close", period=p).over("symbol").alias(f"cci_{p}")
            for p in OSCILLATORS["cci"]
        ],
        stochastic("high", "low", "close", fastk_period=stoch_p).over("symbol").alias("stoch_k"),
        aroon("high", "low", timeperiod=aroon_p).over("symbol").alias("_aroon"),
        natr("high", "low", "close", period=natr_p).over("symbol").alias(f"natr_{natr_p}"),
        choppiness_index("high", "low", "close", period=chop_p)
        .over("symbol")
        .alias(f"chop_{chop_p}"),
        hurst_exponent("close", period=hurst_p).over("symbol").alias(f"hurst_{hurst_p}"),
        *[
            (pl.col("close") / sma("close", period=p).over("symbol")).alias(f"sma_ratio_{p}")
            for p in OSCILLATORS["sma"]
        ],
        (pl.col("close") / ema("close", period=ema_p).over("symbol")).alias(f"ema_ratio_{ema_p}"),
        bollinger_bands("close", period=bb_p).over("symbol").alias("_bb"),
    )
    band = pl.col("_bb").struct.field("upper") - pl.col("_bb").struct.field("lower")
    return df.with_columns(
        (pl.col("_aroon").struct.field("up") - pl.col("_aroon").struct.field("down")).alias(
            "aroon_diff"
        ),
        pl.when(band > 0)
        .then((pl.col("close") - pl.col("_bb").struct.field("lower")) / band)
        .alias(f"bb_pctb_{bb_p}"),
    ).drop(["_aroon", "_bb"])


# %% [markdown]
# <a id="c3-drawdown-volume-and-distance-from-extremes"></a>
#
# ### C.3 回撤、成交量与极值距离
#
# `max_dd_63d` 表示当前价格低于过去一季度最高收盘价的比例，因此创新高时为零，否则为负值；它表示*当前*回撤，而非窗口内最大跌幅，后者是另一项统计量。
#
# 能量潮指标是一个累计值：基金上涨收盘时加上当日成交量，下跌收盘时则减去当日成交量，因此买压占主导时该值上升，卖压占主导时则下降。累计值本身的水平没有独立意义，因为它取决于基金交易历史长度和成交量；此处使用的是该值偏离自身滚动均值多少个滚动标准差，因此可以跨基金、跨时间比较。
#
# 最后两项直接使用 52 周极值。收盘价除以过去一年的最高收盘价，在创新高时为 1，低于新高时小于 1；收盘价除以过去一年的最低收盘价，在创新低时为 1，随后逐步升高。旁边还列出过去一季度上涨收盘时段的比例，用不依赖极值的方式衡量相同问题。
#
# 相对成交量——当日成交量除以自身滚动均值——也在同一逐基金处理组中计算；C.7 节会说明为何其极端值要在日期内截尾，而非在此处处理。


# %%
def drawdown_and_extremes(df: pl.DataFrame) -> pl.DataFrame:
    """回撤、能量潮指标以及价格在 52 周区间中的位置。"""
    obv_w, share_w, range_w = STATE["obv_zscore"], STATE["positive_share"], STATE["extremes"]
    df = drawdown_block(df, entity="symbol", windows=WINDOWS["drawdown"])
    df = df.with_columns(obv("close", "volume").over("symbol").alias("_obv"))
    return df.with_columns(
        rolling_zscore("_obv", obv_w, "symbol").alias(f"obv_zscore_{obv_w}d"),
        (pl.col("log_return") > 0)
        .cast(pl.Float64)
        .rolling_mean(share_w)
        .over("symbol")
        .alias(f"pct_positive_{share_w}d"),
        (
            pl.col("close")
            / pl.col("close").rolling_max(range_w).over("symbol").clip(lower_bound=EPS)
        ).alias("dist_52w_high"),
        (
            pl.col("close")
            / pl.col("close").rolling_min(range_w).over("symbol").clip(lower_bound=EPS)
        ).alias("dist_52w_low"),
    ).drop("_obv")


# %% [markdown]
# <a id="c4-cross-asset-state-and-macro-state"></a>
#
# ### C.4 跨资产状态和宏观状态
#
# SPY–TLT 相关性和收益率曲线斜率在每个日期各有一个值，由所有 ETF 共享。滚动窗口按行顺序而非时间戳列读取数据，因此构建相关性时的连接完成后会重新排序；收益率曲线则采用向后连接，使市场假期沿用上一交易时段的利差，而不会使用未来值。


# %%
def equity_bond_correlation(df: pl.DataFrame) -> pl.DataFrame:
    """滚动 SPY–TLT 收益相关性，每个日期一行。"""
    corr_w = STATE["correlation"]
    return (
        df.filter(pl.col("symbol") == "SPY")
        .select("timestamp", pl.col("log_return").alias("_spy"))
        .join(
            df.filter(pl.col("symbol") == "TLT").select(
                "timestamp", pl.col("log_return").alias("_tlt")
            ),
            on="timestamp",
            how="inner",
        )
        .sort("timestamp")
        .select(
            "timestamp",
            pl.rolling_corr(pl.col("_spy"), pl.col("_tlt"), window_size=corr_w).alias(
                f"corr_spy_tlt_{corr_w}d"
            ),
        )
    )


# %% [markdown]
# 国债利差是唯一在决策时点尚不可用的输入：描述某日的数值要等该日结束后才发布，因此收盘时作出的决策无法读取它。`config/setup.yaml` 声明了宏观数据政策 `alfred_initial_release_close_lagged`，包括发布值需等待多久才能用于决策；每个值也会重新标记为其可读取日期，而非其描述日期。F4 展示这一滞后；这是注册表中唯一具有该延迟的特征族。
#
# 在计算 z-score 窗口前，会将重新标记日期后的序列缩减到交易日历。注册表中每个特征族的回看窗口都按交易时段计，而国债数据框每天都有一行；若不先缩减到交易日历，窗口就会把周末也计入。


# %%
def yield_curve_state(df: pl.DataFrame) -> pl.DataFrame:
    """按交易时段日历记录的曲线水平、状态标记和滚动 z-score。"""
    zscore_w = STATE["curve_zscore"]
    available = yield_curve.select(
        pl.col("timestamp").dt.offset_by(f"{MACRO_LAG_DAYS}d"), "slope"
    ).sort("timestamp")
    return (
        df.select("timestamp")
        .unique()
        .sort("timestamp")
        .join_asof(available, on="timestamp", strategy="backward")
        .select(
            "timestamp",
            pl.when(pl.col("slope") > REGIME_THRESHOLD).then(1).otherwise(0).alias("regime"),
            pl.col("slope").alias("yield_curve_slope"),
            (
                (pl.col("slope") - pl.col("slope").rolling_mean(zscore_w))
                / pl.col("slope").rolling_std(zscore_w).clip(lower_bound=EPS)
            ).alias("yield_curve_zscore"),
        )
    )


# %% [markdown]
# 两个状态数据框每天各有一行，因此左连接会将其扩展到当日交易的每只 ETF，而不会改变面板总行数。


# %%
def regime_and_state(df: pl.DataFrame) -> pl.DataFrame:
    """将股债相关性和收益率曲线状态广播到每一行。"""
    return (
        df.join(equity_bond_correlation(df), on="timestamp", how="left")
        .join(yield_curve_state(df), on="timestamp", how="left")
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="c5-the-tradability-gate"></a>
#
# ### C.5 可交易资格门槛
#
# `01_feasibility_analysis` 按基金—年份判定哪些 ETF 的成交量足以纳入排序。此处按照每行自身的日历年份执行半连接，以筛选数据且不复制行。


# %%
def gate_to_eligible(df: pl.DataFrame) -> pl.DataFrame:
    """在进行任何排序前，移除年度可交易资格门槛排除的行。"""
    return (
        df.with_columns(pl.col("timestamp").dt.year().alias("_year"))
        .join(
            eligibility.select("symbol", pl.col("eligible_year").alias("_year")),
            on=["symbol", "_year"],
            how="semi",
        )
        .drop("_year")
    )


# %% [markdown]
# <a id="c6-what-is-computable-before-the-gate"></a>
#
# ### C.6 资格筛选前可以计算的内容
#
# 上述四组特征都不依赖筛选后的横截面：其中三组读取单只基金自身的历史，第四组读取两个指定基金和国债序列，并将每个日期的单一数值广播到所有标的。因此，这些特征会在资格筛选前对 ETF 交易过的每根 K 线计算。相对成交量比率也在这一组计算，原因相同：它的滚动均值必须读取每根 K 线；否则，今年新获准进入标的范围的基金，其分母只会是最初几个合格交易日的均值；从数据缺口后重新纳入的基金，也会将缺口前后的数据一起平均。


# %%
def per_entity_features(df: pl.DataFrame) -> pl.DataFrame:
    """门槛前可计算的所有内容：逐基金历史特征以及广播到各行的状态特征。"""
    return (
        df.pipe(momentum_features)
        .pipe(oscillator_features)
        .pipe(drawdown_and_extremes)
        .pipe(regime_and_state)
        .pipe(trailing_volume_ratio, entity="symbol", windows=WINDOWS["volume"])
    )


# %% [markdown]
# <a id="c7-the-two-steps-taken-within-a-date"></a>
#
# ### C.7 在每个日期内执行的两个步骤
#
# 百分位和截尾都取决于所使用的横截面，因此必须在资格筛选后计算：将某只 ETF 与策略无法交易的 ETF 排序，会改变所有可交易 ETF 的结果。哪些特征既保留原值又在日期内转换为百分位，由 `config/setup.yaml` 的 `ranked` 列表指定，因此所有读取注册表的阶段都会对相同特征排序。
#
# 截尾会将相对成交量限制在当日分布的第 1 和第 99 百分位之间。指数再平衡可能导致某只基金单个交易时段的成交量比其滚动均值高出几个数量级；若不截尾，这一行就会决定所有模型所见的整列尺度。在日期内截尾而非对整列截尾，可以避免在整个样本上拟合边界；D.3 节会检查这一性质。


# %%
def clip_and_rank(df: pl.DataFrame) -> pl.DataFrame:
    """仅在合格横截面内执行的两项日期内操作。"""
    clipped = clip_within_date(
        df, columns=[f"vol_ratio_{w}d" for w in WINDOWS["volume"]], time="timestamp"
    )
    return clipped.with_columns(
        cross_sectional_percentile(col, "timestamp").alias(f"{col}_rank") for col in RANKED
    )


# %% [markdown]
# <a id="c8-the-construction-as-one-function"></a>
#
# ### C.8 将构造过程封装为一个函数
#
# 三组操作按此顺序执行：先按实体处理，再应用资格门槛，最后在日期内处理。将它们封装在一个函数中，D.3 才能在较短面板上重新运行完全相同的构造，并逐值比较结果。


# %%
def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """将整个构造过程封装为一个函数，使 D 节可以在较短面板上重新运行。"""
    return df.pipe(per_entity_features).pipe(gate_to_eligible).pipe(clip_and_rank)


# %% [markdown]
# 此处将面板构建过程拆为两个阶段，因为 D.2 要在尚未应用资格筛选的框架上审计预热期；资格门槛会丢弃组成预热区间的早期行。


# %%
EXCLUDED = {"symbol", "timestamp", "open", "high", "low", "close", "volume", "log_return"}
per_entity = per_entity_features(prices)
built = per_entity.pipe(gate_to_eligible).pipe(clip_and_rank)
feature_cols = [c for c in built.columns if c not in EXCLUDED]
print(f"{len(built):,} eligible bars carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时间约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各项构造读取什么数据
#
# 上述特征构造涉及三种操作。**滚动**窗口以当前行为终点，向前读取固定数量的 K 线。**横截面**统计量——三个百分位特征和成交量截尾——通过 `.over("timestamp")` 计算，因此只读取当日全部 ETF 的数据。**as-of 连接**沿用行时间戳之前或恰好当时的最新宏观值。D.2 和 D.3 将分别证明这三种操作都不会读取未来数据。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 滚动窗口必须积累足够的 K 线后才能生成数值，因此每个特征族开头都会有一段与其回看窗口等长的空值。审计会检查这段长度，而非仅作描述：若某列在窗口尚未填满前就有值，说明它读取了并不存在的 K 线，这就是要触发的错误。审计在应用资格门槛前的面板上运行，因为门槛会丢弃构成预热区间的早期行。检查长度直接使用声明的窗口，因此每列都按其自身构造使用的窗口长度审计。

# %%
longest_return = max(WINDOWS["momentum"])
longest_vol = max(WINDOWS["volatility"])
longest_drawdown = max(WINDOWS["drawdown"])
trend_slow, hurst_p, obv_w = max(OSCILLATORS["sma"]), OSCILLATORS["hurst"], STATE["obv_zscore"]
warmup_audit(
    per_entity,
    {
        f"ret_{longest_return}d": longest_return,
        "skip_recent_12_1": 12 * WINDOWS["skip_recent"],
        f"sharpe_{longest_return}d": longest_return,
        f"vol_{longest_vol}d": longest_vol,
        "dist_52w_high": STATE["extremes"],
        f"sma_ratio_{trend_slow}": trend_slow,
        f"max_dd_{longest_drawdown}d": longest_drawdown,
        f"hurst_{hurst_p}": hurst_p,
        f"obv_zscore_{obv_w}d": obv_w,
    },
    entity="symbol",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 扣留留出集不应改变任何结果
#
# 滚动统计和日期内统计有一项值得直接检查的性质：在留出集之前截断面板后重新计算，两份面板共有行的特征值应保持不变。对整列拟合的参数——如缩尾边界、缩放器或编码器——则不会保持不变，因为截断整列会改变参数，进而改变应用该参数的每一行。构建两次面板并进行比较，可以一次测试完整构造过程中的所有输出列，而非抽样检查；也无需预先有人标记出哪些变换会拟合参数。一侧为数值、另一侧为空值，也应计为差异，因为跳过空值的比较会掩盖这种故障。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(prices.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["ret_126d", "ret_126d_rank", "yield_curve_zscore"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 组装矩阵并检查覆盖率
#
# 面板键为 `symbol` + `timestamp`。原始 OHLC、成交量和中间对数收益都不纳入特征矩阵：它们是构造特征的输入；若将同期对数收益与由相同价格计算的标签一起交给模型，就相当于让模型直接读取答案。空值策略只应用一次：六个月风险调整收益完成预热后保留该行。此时大部分预热区间已被资格门槛去除，因为基金从第二年起才可获准纳入；因此剩余空值主要来自 252 交易时段的特征族，F1 展示了其分布位置。

# %%
features = (
    built.select(["timestamp", "symbol", *feature_cols])
    .drop_nulls(subset=["sharpe_126d"])
    .sort(["timestamp", "symbol"])
)
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 随时间变化的覆盖率
#
# 坐标轴范围根据数据设定，而非固定从零开始：该矩阵各处都很稠密；若坐标轴从零开始，每个特征族都会显示为贴近顶部的一条平线。需要观察的是剩余空值比例出现在哪里；它集中在回看窗口最长的特征族，因为某只 ETF 在年中通过资格门槛时，尚未积累足够数据填满 252 交易时段的回看窗口。

# %%
plot_coverage_through_time(
    family_coverage(features, assignment, every="1mo"),
    warmup_boundary=features["timestamp"].min(),
    title="Only the longest-window families are ever thin, and only early",
    subtitle="Monthly non-null share per feature family, on an axis scaled to the data",
    alt=(
        "Line chart of non-null share by feature family on a y-axis that starts at about 0.985 "
        "and ends just above one. Six of the ten families sit exactly at one throughout. The "
        "four that do not - "
        "extremes and consistency, momentum, volatility, risk-adjusted momentum, all built on "
        "252-session windows - dip in three or four months before 2012 and nowhere else, the "
        "deepest to about 0.987, and no family is ever materially incomplete."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时间约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Only the yield curve waits for its input to publish",
    subtitle="Register lookback per family; a gap at the right edge is an information lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback, from 63 sessions for volume and the cross-asset "
        "correlation to 252 for momentum and the yield curve. Every bar reaches the decision "
        "line except the yield curve, which stops one session short of it."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的表现
#
# 四项性质决定该矩阵是否可用：各特征的数值尺度、横截面差异是否足以排序、多个特征是否表达相同排序信息，以及特征值能持续多久。`05_evaluation` 会逐折检验矩阵中的特征是否具有预测能力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布

# %%
plot_feature_distributions(
    features,
    ["ret_21d", "ret_126d", "ret_252d", "sharpe_21d", "sharpe_126d", "sharpe_252d"],
    title="A longer window widens the return and narrows the ratio",
    subtitle="Trailing return and risk-adjusted return, display tails clipped at 0.5%",
    alt=(
        "Six histograms in two rows. Along the top the trailing returns broaden from a narrow "
        "spike spanning about minus 0.22 to 0.21 at 21 sessions to a wide body running from "
        "about minus 0.55 to 0.88 at 252, every one of them sharply peaked with long tails "
        "either side. Below, the annualized risk-adjusted returns move the other way, from "
        "roughly minus eight to eleven at 21 sessions in to about minus two to four at 252, "
        "and all three are broad single-peaked bells rather than spikes."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 随时间变化的横截面离散程度
#
# 横截面策略需要各标的之间存在差异。若某日的分布范围收窄至零，无论特征平均水平如何，当日都没有可供排序的差别。

# %%
plot_cross_sectional_dispersion(
    features,
    "ret_126d",
    every="1mo",
    title="The gap between leading and lagging ETFs widens in stress",
    subtitle="10th-90th percentile of the six-month trailing return across the eligible universe",
    alt=(
        "Shaded band of the 10th to 90th percentile of six-month trailing return by month, with "
        "the median drawn through it. In most months the band is between about 0.15 and 0.30 "
        "wide. It is widest through 2008 and 2009, reaching about 0.62, when the median also "
        "falls to about minus 0.4, and it widens again to about 0.44 in 2020. The 2022 widening "
        "is smaller, about 0.34, and more than a tenth of all months are at least that wide."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 使用距离 $1 - |\rho|$ 进行聚类，可将携带相同排序信息的特征归为一组，不受相关方向影响。切割阈值以上的两个特征足够相似，以至于线性模型无法区分它们各自的贡献。本节只报告聚类结果，到此为止：`05_evaluation` 会逐折测量每个特征的预测信息，并指出哪些特征对属于同一份证据的重复计数；保留哪些特征由建模 Notebook 决定。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=0.7,
    title="Adjacent horizons pair off; short and long momentum stay apart",
    subtitle=r"Average linkage on rank-correlation distance, cut drawn at $|\rho| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. Neighbouring horizons join at very small "
        "distances - the five- and ten-day returns with their risk-adjusted twins, the six-month "
        "return with its risk-adjusted twin, its skip-recent version and the 200-day trend ratio "
        "- and the bounded oscillators join that shortest-horizon block rather than standing "
        "apart from it. The nine- and twelve-month returns form a block of their own that stays "
        "separate from the six-month one at the cut and joins it only further out; the "
        "short-horizon and long-horizon blocks join later still. Volatility and the macro "
        "features attach as separate branches."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 右侧面板比较相邻两次**再平衡**之间的排序，`config/setup.yaml` 将其声明为 `monthly_month_end`；两次再平衡之间的交易时段数不固定，因此固定滞后会将策略从不并排比较的日期相关起来。
#
# 左侧自相关针对的是特征本身，而非收益，并覆盖完整决策周期以上的时段。如果某项特征在一个周期内就已衰减，无论其计算当日的预测效果多好，都无法支持该再平衡频率。它按 ETF 在恰好相隔一个滞后时段的日期配对估计，再对 ETF 取中位数，并通过 ETF 重采样给出 bootstrap 区间：若将所有 ETF—日期对合并计算相关性，只要不同 ETF 处于不同数值水平，相关性就可能很高，无论单只 ETF 的特征是否具有持续性。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1mo"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    features,
    ["ret_21d", "ret_126d", "sharpe_126d", "vol_63d", "rsi_14"],
    entity="symbol",
    max_lag=2 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="Six-month features hold their ordering a month out; one-month ones do not",
    subtitle=(
        f"Median over ETFs to {2 * DECISION_CYCLE} sessions; rank correlation across rebalances"
    ),
    alt=(
        "Two panels. On the left, autocorrelation against lag: the six-month return, the "
        "three-month volatility and the six-month risk-adjusted return decay slowly and are all "
        "still above 0.6 at 42 sessions, while the one-month return reaches zero at about 21 "
        "sessions - the length of its own window - and the 14-day oscillator falls below 0.1. The "
        "bootstrap ribbon around each curve is only a few hundredths wide. On the right, the "
        "cross-sectional rank correlation between consecutive rebalances separates the features "
        "sharply: about 0.98 for the three-month volatility and 0.83 for the two six-month "
        "features, against 0.2 for the oscillator and almost nothing for the one-month return, "
        "whose window is about one rebalance long."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 特征矩阵写入 parquet 文件，旁边的小型 JSON 文件记录写入内容。这样后续阶段无需重新读取整个文件，就能判断当前读取的矩阵是否与经过测试的矩阵一致：记录中包含数值摘要、行数、键列，以及本 Notebook 读取的每项输入数据的摘要。
#
# 摘要是根据内容计算出的短字符串：数值相同的两个文件得到相同字符串，任何数值变化都会生成不同字符串。这里对数值而非文件字节计算摘要，因此即使以不同的行顺序或压缩方式重写 parquet，摘要也保持不变；只要修正一个特征值，摘要就会变化。同时记录输入摘要，可以形成可追溯链条：下游阶段不仅能发现矩阵变化，还能判断它是否由输入变化所致。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/etfs/03_financial_features.py",
    inputs={
        "eligibility.csv": value_digest(eligibility),
        "load_etfs": value_digest(prices),
        "load_macro:dgs10-dgs2": value_digest(yield_curve),
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}")

# %% [markdown] tags=["results"]
# 该矩阵包含 **57 个特征**，覆盖 **99 只 ETF 的 404,500 行**，日期范围为 **2007-01-03** 至 **2025-12-31**，内容摘要为 **9c02a41ef4364257**。冗余树切割后得到 **22 个聚类**，因此超过一半的列重复表达了其他列已有的排序信息。

# %%
print(f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} ETFs")
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, digest {record['digest']}")
print(f"{len(set(clusters.values()))} redundancy clusters")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，以及它应覆盖什么
#
# 对本阶段刚写出的文件有两个问题。第一个是每列包含什么：空值、恰为零的比例、极值与主体分布的距离，以及是否存在常数列。某项指标越过阈值时，需要给出解释，但阈值本身不会自动得出结论：价格列空值占 45% 是缺陷，而对只有三年历史、需要 252 个交易时段的特征族而言，这却是预期情况。
#
# 第二个问题无法通过统计空值回答。**覆盖率应以标签声明的键为基准，而非以矩阵实际包含的行数为基准。** 如果应有一百万行的矩阵只输出一千行，且没有空值，它仍然是错误的；矩阵本身也无法说明这一点，因为缺失行根本不在其中供统计。标签是合适的参照，因为带有标签却没有特征行的 `(symbol, timestamp)` 键，任何模型都无法评分；在模型拟合之前，它就已从所有特征族中同时丢失。
#
# 相对于标签的覆盖缺口本身并不一定是缺陷，因此矩阵会在打印数值前声明哪些缺失是合理的。缺失由两种机制造成，只有一种与窗口有关。空值策略在六个月风险调整收益完成预热后保留该行，这会损失 `sharpe_126d` 对应的窗口。**资格门槛造成的缺口要大得多，而且每只基金损失不同**：门槛按年执行，只在基金通过筛选的年份纳入，因此早期上市但流动性增长缓慢的基金会缺少最前面的年份；生命周期中途失去流动性的基金会缺少中间一段；始终未达标的基金则全部缺失。这些都不是固定交易时段数，因此下方声明说明了机制，但不假装能给出上限；之后的检查会将每个缺失键与门槛实际允许的基金—年份逐一核对，这才是声明的价值所在。

# %%
LEADING_BUDGET = WINDOWS["volatility"][2]
print(f"warmup budget {LEADING_BUDGET} sessions = the sharpe_126d window the null policy keeps on")

report = quality_report(
    features,
    name="financial features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (
            None,
            "the eligibility gate's first admitted year, then the 126-session warmup",
        ),
        "interior": (None, "a year the eligibility gate did not admit"),
        "trailing": (None, "a year the eligibility gate did not admit"),
        "absent": (None, "a fund the eligibility gate never admitted"),
    },
)
render_quality_report(report)

# %% [markdown]
# 四项声明、一种机制，以及针对四项声明的一项检查。只有资格门槛允许该基金进入该年份，*且*该基金在该年内已完成预热时，矩阵才应为该键提供特征行；其他所有缺失键都应归因于资格门槛，不论缺口出现在基金生命周期的哪个位置。与门槛自身的表进行核对正是关键：缺失表面上像四种不同问题，实际都由同一机制造成。

# %%
admitted = eligibility.select("symbol", pl.col("eligible_year").alias("_year"))
missing = report["missing_classified"].with_columns(pl.col("timestamp").dt.year().alias("_year"))
outside = missing.join(admitted, on=["symbol", "_year"], how="anti")
print(
    f"of {missing.height:,} missing keys, {outside.height:,} "
    f"({outside.height / missing.height:.2%}) fall in a fund-year the gate did not admit"
)
inside = missing.join(admitted, on=["symbol", "_year"], how="semi")
if inside.height:
    per_fund = inside.group_by("symbol").len().sort("len", descending=True)
    print(
        f"  {inside.height:,} key(s) across {per_fund.height} fund(s) sit in an admitted year; "
        f"worst fund short {per_fund['len'].max()} session(s), median {int(per_fund['len'].median())}"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收
#
# **覆盖率为 85.93%——标签声明的 470,162 个键中有 404,500 个获得覆盖；所有 66,132 个缺失键都属于资格门槛未准入的基金—年份。** 不是大多数，也不是扣除预热期后大多数，而是全部缺失键。资格门槛按年执行，因此基金在首个达标年份进入矩阵，在未达标年份退出；由此产生的缺失看起来像四种问题，直到与门槛表核对后才发现都来自同一机制：基金首个特征行之前有 46,795 个键，11 只基金有效区间内有 10,319 个键缺失，5 只基金最后一行之后有 3,992 个键缺失，还有 1 只基金完全没有行。一个机制、四个位置，仅此而已。
#
# 空值策略要求的 126 个交易时段预热期确实存在，但在此处几乎看不出来，因为资格门槛已移除了预热所需的那段历史：基金从其已具备流动性的年份开始准入，此时六个月窗口早已填满。因此这里打印了预热预算，却无需进一步扣除。将其展示出来而非直接假设是有价值的——若预热期确实造成影响，缺失键应出现在已准入年份内，但实际没有。
#
# **另有 470 个键有特征行却没有标签**，这是相反方向的情况，占矩阵的 0.1%。没有标签的特征行不会参与连接，因此会保留下来，而不是被丢弃。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **编写特征前先明确时间约定。** 配置注册表会固定每个特征族的回看窗口和滞后时间，所有构造也都会读取这些设置，因此时间图和预热断言引用的是这些声明，而非代码中重复填写的数字。
# - **通过重建而非检查代码，验证没有读取未来日期。** 扣留留出集后再次构建面板，并逐值比较，可以发现任何跨全样本拟合的变换，包括那些没人想到要标记出来的变换。
# - **在日期内排序。** 同一时间戳内计算的百分位可以跨日期比较；原始数值的分布会随该时期的波动率漂移，无法做到这一点。
# - **建模前先审阅矩阵。** 分布、离散度、冗余性和衰减情况都可能排除某项用途：没有横截面差异的特征无法用于排序；排序信息在再平衡周期内衰减的特征也不适合按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知限制
#
# - 跨资产市场状态特征只使用 SPY 与 TLT 这一对标的。它描述股债关系，却不能说明标的范围中的商品和货币基金。
# - 资格门槛按年执行，因此在 6 月失去流动性的 ETF 仍会保留在横截面中，直至 12 月。
# - 收益率曲线特征带有已配置的一个交易时段可用性滞后，但读取的是修订后的国债历史数据，而非首次发布值。无论时间戳如何标记，后来修订的数值都不是决策时点实际可见的数值。
# - 此处每个特征都使用预先写定的规则。`04_model_based_features` 会加入由模型本身输出的特征，其规则将根据数据估计。
