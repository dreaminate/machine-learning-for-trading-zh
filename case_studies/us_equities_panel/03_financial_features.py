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
# <a id="us-equities-panel-feature-engineering"></a>
#
# # 美国股票面板：特征构造
#
# 该面板是本书中横截面最宽的一组数据，因此这里的特征需要对数千只股票进行横向排序，而不是择时交易某一只股票。本笔记本在该面板上构造八类价格衍生特征，在不改变保留行窗口的前提下应用资格筛选，按特征测量所在的横截面进行截尾，并且仅在开发期内用主标签评估每项特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 安排好逐股票窗口、资格筛选和横截面排名的先后顺序，使每一项计算都基于能赋予它实际含义的数据框
# - 依据特征参与排名的横截面进行缩尾，而不是依据策略尚未经历过的样本
# - 按标签的结束日期限制特征评估，确保留出期不参与此处评分
# - 区分多重检验校正与自相关校正，并将主动管理基本定律的两个输入视为其实际边界
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 教材对应内容、先修要求与产物
#
# 第 8 章第 8.2 节。通过 `load_us_equities()` 读取复权后的日频面板，从 `config/setup.yaml` 读取留出期边界，并读取 `labels/fwd_ret_1d.parquet`（由 [`02_labels`](02_labels.ipynb) 写出）。写入 `features/financial.parquet`。
# [`04_model_based_features`](04_model_based_features.ipynb) 会在旁边写出第二个特征矩阵，而不会读取本文件；模型阶段加载数据集时，`utils/modeling.py::load_modeling_dataset` 会合并这两个矩阵。

# %%
"""美国股票面板：特征构造。"""

import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.momentum import adx, cci, macd, rsi, stochastic
from ml4t.engineer.features.trend import ema, kama, sma
from ml4t.engineer.features.volatility import natr

from case_studies.utils.artifact_digest import read_digest, value_digest, write_artifact
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.feature_engineering import contiguous_run
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    show_plotly_with_alt,
    show_with_alt,
)

CASE_DIR = get_case_study_dir("us_equities_panel")
FEATURES_DIR = CASE_DIR / "features"

# 特征周期以交易日计。这些周期定义特征而非策略，因此在此声明；策略的其余配置则从下方的 setup.yaml 读取。
MOMENTUM_HORIZONS = [5, 10, 21, 42, 63, 126, 189, 252]
VOLATILITY_HORIZONS = [21, 63, 126, 252]
MA_HORIZONS = [10, 20, 50, 100, 200]
# 12-1 动量是案例研究声明的处理变量。`02_labels` 的 G 节使用相同的两个回溯值，并将此构造作为基准评分。
MOMENTUM_LOOKBACK, MOMENTUM_SKIP = 252, 21

# 可交易性筛选在第 1 节声明，并在第 6 节应用。
# `02_labels` 使用相同的三个常量重新构建筛选。
MIN_PRICE, MIN_ADV_USD, ADV_WINDOW = 5.0, 1_000_000, 21

# 缩尾和冗余阈值只在此命名一次，避免说明文字与代码出现偏差。
WINSOR_LOWER, WINSOR_UPPER = 0.01, 0.99
REDUNDANT_CORR = 0.7
FDR_ALPHA = 0.05

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 留出期边界和主标签取自 `config/setup.yaml`；[`02_labels`](02_labels.ipynb) 也读取该文件以写出本笔记本用于评分的标签文件。决策频率决定主动管理基本定律中广度所乘的调仓次数：主标签是未来一个交易日收益，因此交易该标签的策略每天收盘时都会作出决策。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
# 主标签覆盖的预测周期以交易日计，取自 `02_labels` 读取它的同一配置位置。第 9 节据此确定评估终点并校正 IC 标准误；若主标签发生变化，此处硬编码 1 就会悄然错误地改变二者。
PRIMARY_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(SETUP["evaluation"]["holdout_start"])
END_DATE = str(SETUP["evaluation"]["holdout_end"])
REBALANCES_PER_YEAR = SETUP["evaluation"]["periods_per_year"]
CALENDAR = SETUP["evaluation"]["calendar"]

print(f"Primary label {PRIMARY_LABEL}, holdout opens {HOLDOUT_START}, panel ends {END_DATE}")
print(
    f"Screen: printed close over ${MIN_PRICE:.0f}, {ADV_WINDOW}-session ADV over ${MIN_ADV_USD:,}"
)

# %% [markdown]
# <a id="connecting-to-the-edge-hypothesis"></a>
#
# ## 与优势假设的联系
#
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 没有在面板中发现值得交易的时间序列信号：只有滞后一期越出其范围，而且表现为微弱反转。因此，若存在优势，它必须来自横截面。下方特征将这一假设转化为可操作的指标：信息在数千只股票之间缓慢扩散，应通过排序来读取，而不是预测某一只股票。
#
# 主动管理基本定律 $IR = IC \cdot \sqrt{BR}$ 解释了为什么值得构造单只股票相关性很弱、无法单独用于交易的特征：横截面广度会放大这种优势。第 9 节会计算该定律的两个输入，并报告它们实际构成的边界。

# %% [markdown]
# <a id="1-load-data"></a>
#
# ## 1. 加载数据
#
# 从规范数据加载器读取数据，并声明与 [`02_labels`](02_labels.ipynb) 相同的资格筛选条件：实际收盘价高于 \\$5，21 个交易日的平均美元成交额 `close * volume` 高于 \\$1M。两个条件都读取当日市场记录中的数值，因此不依赖尚未发生的公司行动。[`02_labels`](02_labels.ipynb) 的 B 节说明了为什么不能在此使用复权收盘价。两个笔记本都用相同的三个常量和相同的列重建筛选，因此可训练面板与标签文件中的股票池一致。
#
# **先给交易日编号，与 [`02_labels`](02_labels.ipynb) 和 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 一样。** 档案中包含交易所未开市日期上的零散报价，`get_sessions` 可以识别这些报价：日期若映射到自身就是交易日，零散报价则映射到相邻日期。删除这些报价并为剩余日期编号后，两行之间的编号差就表示相隔的交易日数。本笔记本有两处需要该计数器。成交额筛选必须基于连续窗口才有意义，因此股票不能在停牌后凭停牌前的成交量通过筛选。第 9 节还会将本阶段的索引与标签索引核对；标签索引使用同一个计数器构建，否则某个标签文件无法包含的日期若出现在特征行中，就会表现为两个阶段不一致。
#
# **此处声明，在第 6 节应用。** 筛选会删除整行；若在此之后再计算逐股票移位或滚动窗口，计数的就是筛选后保留的行，而非交易日。第 6 节会说明这一做法的代价，并将筛选放在逐股票特征与横截面特征之间；只有按此顺序处理，两类特征才能保持各自的含义。筛选的第三项 `adv_covered` 是 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 和 [`02_labels`](02_labels.ipynb) 也采用的覆盖条件：均值所用的 21 行必须对应截至该行连续的 21 个交易日，否则均值描述的日历区间中包含股票未交易的时段。
#
# 下方打印的摘要基于本阶段读取的面板，并使用与 [`02_labels`](02_labels.ipynb) 相同的五列。两个阶段只有读取同一份下载数据，才能筛选出相同的股票池；打印摘要后即可核验这一点：它必须等于标签文件旁的摘要文件中的 `market_data` 摘要，这样第 9 节的断言核对的才是两个文件，而不是将一个文件与另一文件的过期副本比较。
#
# 下方的收益和所有价格衍生特征仍读取 `adj_close`：收益必须剔除拆股和分红的影响才有意义。
#
# **对齐检查**：两个索引不应完全一致——股票序列的最后一个交易日没有足够的后续窗口来生成标签，而最初几个交易日缺少特征预热所需的数据。第 9 节会把两侧的每一行都归因于其中一种原因，并**断言剩余行为空**；这样，两个阶段的筛选若发生偏移，就会在此失败，而不会只打印一个较大的差异数后继续通过。这项检查的可靠性取决于两个阶段是否采用相同的交易日定义，因此下方会以相同方式构建计数器。

# %%
raw_df = load_us_equities(start_date=START_DATE, end_date=END_DATE)

# 统一数据类型
if raw_df.schema["timestamp"] == pl.Datetime:
    raw_df = raw_df.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))

raw_df = raw_df.sort(["symbol", "timestamp"])

MARKET_DATA_DIGEST = value_digest(raw_df, ["symbol", "timestamp", "close", "volume", "adj_close"])
LABEL_INPUT_DIGEST = read_digest(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")["inputs"][
    "market_data"
]
print(f"market_data digest: {MARKET_DATA_DIGEST}")
assert MARKET_DATA_DIGEST == LABEL_INPUT_DIGEST, (
    f"the labels were written against market_data {LABEL_INPUT_DIGEST} and this stage read "
    f"{MARKET_DATA_DIGEST}. Re-run 02_labels before scoring features against its output."
)

# 交易日计数器按 `02_labels` 的构造方式生成：在交易所日历下映射到自身的日期按顺序编号。连接操作会删除零散报价，因此这里不会留下标签文件无法包含的日期行。
dates = raw_df.select("timestamp").unique().sort("timestamp")
settling_session = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
sessions = (
    dates.filter(settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)
_archive_rows = raw_df.height
raw_df = (
    raw_df.join(sessions, on="timestamp", how="inner")
    .with_columns(contiguous_run("session", "symbol").alias("_run"))
    .sort(["symbol", "timestamp"])
)
# 下方所有逐股票移位和窗口都只在单只股票的连续交易日区段内计算；原因见第 2 节。
SERIES = ["symbol", "_run"]
print(
    f"{sessions.height:,} of {dates.height:,} dates in the archive are {CALENDAR} sessions; "
    f"the other {dates.height - sessions.height} carry stray prints and take "
    f"{_archive_rows - raw_df.height:,} rows with them"
)

# %% [markdown]
# 上一步筛选只能识别档案中交易所没有开市、但仍有报价记录的日期。反过来，若交易所**确实**开市、档案却没有记录报价，就没有一行可供检查：不会抛出异常，查询仍会成功，只是少了该日数据。下游滚动窗口按输入顺序处理数据，并将相邻元素当作连续交易日，因此这样的缺失会让跨越该日的价格变动被记作一天的变动。
#
# 该档案恰好缺少一个交易日：`2017-11-08`，星期三。缺失发生在上游，原始档案没有这一天的行；在整个档案的 1962-01-02 至 2018-03-27 期间，这是 14,156 个 NYSE 交易日中唯一缺失的一天。在此声明后，这一缺失会被明确放行；若再缺少一天，笔记本会在写入任何内容前报错。

# %%
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_session_dates = sessions["timestamp"]
_declared = assert_sessions_complete(
    _session_dates.to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="03_financial_features session index",
)
print(
    f"Every {CALENDAR} session between {_session_dates.min()} and {_session_dates.max()} is in "
    f"the archive except {_declared}, which is declared above"
)

# 计算基础列
raw_df = raw_df.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over(SERIES) - 1).alias("returns"),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
)

raw_df = raw_df.with_columns(
    pl.col("dollar_volume").rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    (pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1)
    .over("symbol")
    .alias("adv_covered"),
)

# 此处声明，在第 6 节应用。
ELIGIBLE = pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)

print(f"Loaded {len(raw_df):,} rows, {raw_df['symbol'].n_unique()} symbols")
print(f"Date range: {raw_df['timestamp'].min()} to {raw_df['timestamp'].max()}")

# %% [markdown]
# <a id="2-momentum-and-volatility-features"></a>
#
# ## 2. 动量与波动率特征
#
# 多周期原始收益、跳过最近一个月的动量、夏普比率类指标和波动率特征。这些是横截面股票预测的核心信号类别。
#
# **跳过最近一个月的动量**遵循 Jegadeesh 和 Titman（1993）：计算从 12 个月前到 1 个月前的收益，
# $P_{t-21}/P_{t-252} - 1$。排除最近一个月，是为了避开原始 12 个月收益中混入的短期反转。注意，收益会复合，因此应通过价格相除来移除最近一个月，而不是将 $r_{1M}$ 从 $r_{12M}$ 中减去；两个简单收益相减只是一阶近似，并不代表任何窗口期的实际收益。
#
# 该特征的两个回溯点按**交易日计数器**查找，而不是按股票自身的行数查找；本文件只有这一项特征采用这种方式。`setup.yaml` 将其声明为案例研究的因果处理变量；[`02_labels`](02_labels.ipynb) 的 G 节会衡量它的收益，作为下方所有特征必须超过的基准。若按行数回溯，只要股票漏过一个交易日，12 个月窗口就会向更早日期延伸，因此模型使用的列就不再是基准评分的同一个指标；二者必须是同一个信号，比较才有意义。
#
# 本页其余窗口——单日收益、原始多周期收益、滚动波动率、技术指标振荡器和移动平均线——都按行数计数；一只股票的行只有在没有漏掉交易日时，才对应连续的交易日。档案中有 1,425 行的同一代码上一行与当前行相隔超过一个交易日：多数只漏一两个交易日，但有些间隔达数月甚至数年；这类长间隔中，交易所已将该代码重新分配给另一家公司。仅按股票代码排序时，WPP 在此类间隔后的首行会被读成单日收益 +742%，任何跨越该间隔的 252 行窗口也会混合两家公司的价格。档案没有证券标识符，无法区分代码重用和长期停牌；因此，适用于这两种情况的唯一定义，就是交易日计数器已经表达的含义：每个窗口都在 `SERIES` 上运行，即按股票代码和连续交易日区段构成的序列（`_run` 按上方交易日计数器编号）。若前一行不对应前一交易日，收益置为空值；若窗口跨越间隔，则不返回结果；间隔之后的每个窗口都重新预热。


# %%
def close_sessions_back(data: pl.DataFrame, lag: int, name: str) -> pl.DataFrame:
    """每只股票向前第 `lag` 个交易日的收盘价，并将其键改为读取该价格的交易日。"""
    return data.select(
        "symbol", (pl.col("session") + lag).alias("session"), pl.col("adj_close").alias(name)
    )


def compute_momentum_returns(data: pl.DataFrame) -> pl.DataFrame:
    """多周期原始收益和跳过最近一个月的动量。"""
    data = data.sort(["symbol", "timestamp"])
    for h in MOMENTUM_HORIZONS:
        data = data.with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(h).over(SERIES) - 1).alias(f"ret_{h}d")
        )
    # 12-1 动量：遵循 Jegadeesh-Titman（1993）的构造，计算 t-252 到 t-21 的收益；两个时点都按市场交易日清单计数，与 `02_labels` 一致。
    data = (
        data.join(
            close_sessions_back(data, MOMENTUM_SKIP, "_skip_close"),
            on=["symbol", "session"],
            how="left",
        )
        .join(
            close_sessions_back(data, MOMENTUM_LOOKBACK, "_start_close"),
            on=["symbol", "session"],
            how="left",
        )
        .with_columns(
            (pl.col("_skip_close") / pl.col("_start_close").clip(lower_bound=1e-8) - 1).alias(
                "ret_12m_skip"
            )
        )
        .drop("_skip_close", "_start_close")
        .sort(["symbol", "timestamp"])
    )
    return data


# %% [markdown]
# <a id="volatility-and-risk-adjusted-returns"></a>
#
# ### 波动率与风险调整收益
#
# 多周期年化波动率、波动率比值（短周期与长周期之比），以及截断在 ±10 的夏普比率类收益/波动率比值。


# %%
def compute_volatility_sharpe(data: pl.DataFrame) -> pl.DataFrame:
    """波动率、波动率比值、夏普比率和动量加速度。"""
    for h in VOLATILITY_HORIZONS:
        data = data.with_columns(
            (pl.col("returns").rolling_std(h).over(SERIES) * np.sqrt(252)).alias(f"vol_{h}d")
        )
    data = data.with_columns(
        (pl.col("vol_21d") / pl.col("vol_63d").clip(lower_bound=1e-6))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_short"),
        (pl.col("vol_63d") / pl.col("vol_126d").clip(lower_bound=1e-6))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_medium"),
    )
    # 夏普比率类指标（收益/波动率，并作截断）
    for h in MOMENTUM_HORIZONS:
        if h >= 21:
            vol_h = min(
                [v for v in VOLATILITY_HORIZONS if v <= h],
                default=21,
                key=lambda x: abs(x - h),
            )
            data = data.with_columns(
                (pl.col(f"ret_{h}d") / pl.col(f"vol_{vol_h}d").clip(lower_bound=0.01))
                .clip(lower_bound=-10.0, upper_bound=10.0)
                .alias(f"sharpe_{h}d")
            )
    # 动量加速度
    data = data.with_columns(
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("mom_accel_short"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("mom_accel_medium"),
        (pl.col("ret_126d") - pl.col("ret_252d")).alias("mom_accel_long"),
    )
    return data


# %% [markdown]
# <a id="3-technical-indicators"></a>
#
# ## 3. 技术指标
#
# 由软件库计算的振荡指标（RSI、MACD、ADX、CCI、Stochastic、NATR），用于捕捉动量和波动率状态信号。


# %%
def compute_oscillators(data: pl.DataFrame) -> pl.DataFrame:
    """技术振荡指标：RSI、MACD、ADX、CCI、Stochastic、NATR。"""
    data = data.with_columns(
        rsi("adj_close", period=7).over(SERIES).alias("rsi_7"),
        rsi("adj_close", period=14).over(SERIES).alias("rsi_14"),
    )
    data = data.with_columns(
        (macd("adj_close", fast_period=12, slow_period=26).over(SERIES) / pl.col("adj_close") * 100)
        .clip(lower_bound=-50.0, upper_bound=50.0)
        .alias("macd_pct")
    )
    data = data.with_columns(
        adx("adj_high", "adj_low", "adj_close", period=14).over(SERIES).alias("adx_14"),
        cci("adj_high", "adj_low", "adj_close", period=20).over(SERIES).alias("cci_20"),
        stochastic("adj_high", "adj_low", "adj_close", fastk_period=14)
        .over(SERIES)
        .alias("stoch_k_14"),
        natr("adj_high", "adj_low", "adj_close", period=14)
        .over(SERIES)
        .clip(upper_bound=100.0)
        .alias("natr_14"),
    )
    return data


# %% [markdown]
# <a id="trend-and-distance-features"></a>
#
# ### 趋势与距离特征
#
# 多个周期的价格/均线比值（SMA、EMA、KAMA），以及价格与 52 周高点/低点的距离。这些特征用于捕捉均值回归和趋势跟随信号。


# %%
def compute_trend_distance(data: pl.DataFrame) -> pl.DataFrame:
    """均线比值和极值距离特征。"""
    for period in MA_HORIZONS:
        data = data.with_columns(
            (pl.col("adj_close") / sma("adj_close", period=period).over(SERIES)).alias(
                f"sma_ratio_{period}"
            )
        )
    data = data.with_columns(
        (pl.col("adj_close") / ema("adj_close", period=12).over(SERIES)).alias("ema_ratio_12"),
        (pl.col("adj_close") / ema("adj_close", period=26).over(SERIES)).alias("ema_ratio_26"),
        (pl.col("adj_close") / kama("adj_close", timeperiod=10).over(SERIES)).alias(
            "kama_ratio_10"
        ),
    )
    # 对分母应用 clip(1e-8)，可避免除以零后得到 inf。
    data = data.with_columns(
        (
            pl.col("adj_close")
            / pl.col("adj_high").rolling_max(252).over(SERIES).clip(lower_bound=1e-8)
        )
        .clip(lower_bound=0.1, upper_bound=1.0)
        .alias("dist_from_52w_high"),
        (
            pl.col("adj_close")
            / pl.col("adj_low").rolling_min(252).over(SERIES).clip(lower_bound=1e-8)
        )
        .clip(lower_bound=1.0, upper_bound=10.0)
        .alias("dist_from_52w_low"),
    )
    return data


# %% [markdown]
# <a id="4-cross-sectional-ranks-liquidity-and-composites"></a>
#
# ## 4. 横截面排名、流动性与复合特征
#
# 原始特征值会包含面板当天整体波动的信息，因此其分布会随市场状态变化；而特征在当日横截面中的排名始终落在单位区间内，不受市场状态影响，所以同一个模型系数在 1997 年和 2009 年可以表示相同的含义。
#
# Amihud（2002）非流动性指标衡量单位交易量对应的价格冲击：
#
# $$\text{ILLIQ}_{i,t} = \frac{1}{D} \sum_{d=1}^{D} \frac{|r_{i,d}|}{\text{DVOL}_{i,d}}$$
#
# 其中，$D = 21$ 天，$r_{i,d}$ 是日收益，$\text{DVOL}_{i,d}$ 是美元成交额。数值越高，股票流动性越低。Amihud（2002）发现，预期非流动性能够正向预测横截面收益。


# %%
def compute_xs_ranks(data: pl.DataFrame) -> pl.DataFrame:
    """动量、波动率和夏普比率的横截面排名与 z 分数。"""
    # 动量排名
    for h in [21, 63, 126, 252]:
        data = data.with_columns(
            (
                pl.col(f"ret_{h}d").rank().over("timestamp")
                / pl.col(f"ret_{h}d").count().over("timestamp")
            ).alias(f"mom_rank_{h}d")
        )
    # 夏普比率排名
    for h in [63, 126, 252]:
        data = data.with_columns(
            (
                pl.col(f"sharpe_{h}d").rank().over("timestamp")
                / pl.col(f"sharpe_{h}d").count().over("timestamp")
            ).alias(f"sharpe_rank_{h}d")
        )
    # 波动率排名
    data = data.with_columns(
        (
            pl.col("vol_63d").rank().over("timestamp") / pl.col("vol_63d").count().over("timestamp")
        ).alias("vol_rank")
    )
    # z 分数
    data = data.with_columns(
        (
            (pl.col("ret_126d") - pl.col("ret_126d").mean().over("timestamp"))
            / (pl.col("ret_126d").std().over("timestamp") + 1e-8)
        ).alias("mom_zscore_6m"),
        (
            (pl.col("vol_63d") - pl.col("vol_63d").mean().over("timestamp"))
            / (pl.col("vol_63d").std().over("timestamp") + 1e-8)
        ).alias("vol_zscore"),
    )
    return data


# %% [markdown]
# <a id="liquidity-and-reversion-features"></a>
#
# ### 流动性与反转特征
#
# Amihud 非流动性指标衡量成交量对价格的冲击，是重要的横截面预测因子（Amihud，2002）。均值回归信号通过 5 日收益和 RSI 排名捕捉短期反转。


# %%
def compute_rolling_liquidity(data: pl.DataFrame) -> pl.DataFrame:
    """逐股票流动性指标。指标采用滚动计算，因此需要完整序列。"""
    data = data.with_columns((pl.col("dollar_volume") / pl.col("adv_21d")).alias("volume_ratio"))
    # Amihud 非流动性：|收益| / 美元成交额（21 个交易日滚动均值）
    data = data.with_columns(
        (pl.col("returns").abs() / (pl.col("dollar_volume") + 1))
        .rolling_mean(21)
        .over(SERIES)
        .alias("amihud_illiq")
    )
    return data


# %% [markdown]
# 下方的排名是同一组特征中的横截面部分，基于合格数据框计算：只有相对于策略当日实际能够排序的股票，排名才有意义。


# %%
def compute_xs_liquidity_reversion(data: pl.DataFrame) -> pl.DataFrame:
    """流动性、反转和规模信号的横截面排名。"""
    return data.with_columns(
        (
            pl.col("adv_21d").rank().over("timestamp") / pl.col("adv_21d").count().over("timestamp")
        ).alias("liq_rank"),
        (
            pl.col("amihud_illiq").rank().over("timestamp")
            / pl.col("amihud_illiq").count().over("timestamp")
        ).alias("illiq_rank"),
        (
            pl.col("ret_5d").rank().over("timestamp") / pl.col("ret_5d").count().over("timestamp")
        ).alias("reversal_rank"),
        (
            pl.col("rsi_14").rank().over("timestamp") / pl.col("rsi_14").count().over("timestamp")
        ).alias("rsi_rank"),
    )


# %% [markdown]
# <a id="composite-and-interaction-features"></a>
#
# ### 复合特征与交互特征
#
# 复合特征将相关排名合成为单一信号。动量-反转差值利用趋势信号与反转信号之间的负相关。交互特征将动量排名乘以美元成交额排名，使模型能够对成交活跃和几乎不交易的股票赋予不同的动量作用。
#
# 面板包含价格和成交股数，却没有流通股数，因此无法计算市值；这里构造的是流动性交互项，而非 Fama 和 French（1992）的规模条件动量。排序前对美元成交额取对数也不会得到新的指标：排名对任何单调递增变换都保持不变，因此 `rank(log(ADV))` 和 `rank(ADV)` 在数值上完全相同。


# %%
def compute_composites(data: pl.DataFrame) -> pl.DataFrame:
    """复合因子和规模条件交互特征。"""
    data = data.with_columns(
        ((pl.col("mom_rank_63d") + pl.col("mom_rank_126d") + pl.col("mom_rank_252d")) / 3).alias(
            "momentum_composite"
        ),
        ((1 - pl.col("vol_rank")) * 0.5 + pl.col("liq_rank") * 0.5).alias("quality_composite"),
        ((1 - pl.col("reversal_rank")) * 0.5 + (1 - pl.col("rsi_rank")) * 0.5).alias(
            "contrarian_composite"
        ),
    )
    # 动量-反转差值：高动量 + 低反转 = 强趋势
    data = data.with_columns(
        (pl.col("momentum_composite") - pl.col("contrarian_composite")).alias("mom_rev_spread")
    )
    # 流动性条件动量
    data = data.with_columns(
        (pl.col("mom_rank_126d") * pl.col("liq_rank")).alias("mom_x_liq"),
        (pl.col("mom_rank_252d") * pl.col("liq_rank")).alias("mom12m_x_liq"),
    )
    return data


# %% [markdown]
# <a id="5-winsorization"></a>
#
# ## 5. 缩尾处理
#
# 供应商未调整的拆股，或仅值几分之一美分的价格，进入收益特征后可能表现为数千个百分点的变动。将每项特征截断在第 1 和第 99 百分位，可以保留这些行，同时避免它们决定其他数值的衡量尺度。
#
# **百分位数按每个横截面单独计算，而不是基于整个样本。** 对所有日期估计同一组界限，会部分利用策略尚未经历的日期，包括留出期；随后再把界限应用于更早的行——股票在 1994 年受到的截断，就会取决于面板在 2017 年的表现。这样的界限本身也不合适：每日横截面的宽度并非整个面板恒定不变的属性。[`02_labels`](02_labels.ipynb) 直接衡量了这一点：最平静与最动荡年份的横截面离散度之比超过两倍。因此，同一组界限在危机期间几乎不会截断数据，却会在平静年代切入分布主体。下图展示这一问题在主动量特征上的第二种影响。
#
# 图仅展示开发期。图中的固定界限是反事实对照；真正基于全样本估计界限，恰好会读取留出期边界所禁止的数据。因此，这组反事实界限只用开发期行估计——这会低估问题，而不是夸大问题，因为全样本界限还会受到留出期两年表现的影响。实际截断仍会作用于文件中的每一行：逐日期计算的分位数只读取所应用的当天数据，不会跨越时间边界。
#
# 按日期分别计算百分位数，既可消除泄漏，也可避免尺度失配；而且它与计算横截面排名时使用的是同一个数据框。


# %%
def winsorize_features(
    data: pl.DataFrame,
    feature_cols: list[str],
    lower: float = WINSOR_LOWER,
    upper: float = WINSOR_UPPER,
) -> pl.DataFrame:
    """按日期分位数截断各项特征，避免界限跨越决策日期。"""
    present = [c for c in feature_cols if c in data.columns]
    return data.with_columns(
        pl.col(col)
        .clip(
            pl.col(col).quantile(lower).over("timestamp"),
            pl.col(col).quantile(upper).over("timestamp"),
        )
        .alias(col)
        for col in present
    )


# %% [markdown]
# <a id="6-run-feature-pipeline"></a>
#
# ## 6. 运行特征管道
#
# 每项逐股票特征都是对 `SERIES` 进行移位或滚动窗口计算，因此按行数计数。若在筛选后的数据框上计算，计数的就会是*符合条件的*行，而非交易日；股票跌破阈值后恢复时，窗口就会跨越整个期间：跳过最近一个月的动量可能向前跨越 252 个合格行，也就是数年。因此，逐股票特征在完整序列上计算，之后再应用筛选。[`02_labels`](02_labels.ipynb) 的 B 节对未来窗口作了同样论证；这里是向后看的对应部分，两者必须对交易日采用同一界定。
#
# 随后，横截面排名在筛选后的数据框上计算，因为排名只有相对于策略当日能够排序的股票才有意义。

# %%
print("Computing features...")

raw_df = raw_df.pipe(compute_momentum_returns).pipe(compute_volatility_sharpe)
print("  Momentum and volatility done")

raw_df = raw_df.pipe(compute_oscillators).pipe(compute_trend_distance)
print("  Technical indicators done")

raw_df = raw_df.pipe(compute_rolling_liquidity)
print("  Rolling liquidity done")

# 在此应用筛选，位置位于两类特征之间。
df = raw_df.filter(ELIGIBLE)
print(f"  Eligible: {df.height:,} of {raw_df.height:,} rows, {df['symbol'].n_unique()} stocks")
print(
    f"  {raw_df.filter(~pl.col('adv_covered').fill_null(False)).height:,} of those rows carry no "
    f"unbroken {ADV_WINDOW}-session volume window and cannot be screened on turnover at all"
)

df = df.pipe(compute_xs_ranks).pipe(compute_xs_liquidity_reversion).pipe(compute_composites)
print("  Cross-sectional ranks and composites done")

# %% [markdown]
# <a id="7-select-and-clean-features"></a>
#
# ## 7. 筛选并清理特征
#
# 这里会处理两种单看行数无法发现的情况。
#
# **缺失值可以是 null，而若干软件库振荡指标返回的是浮点型 NaN。**例如，平坦窗口会导致效率比率除以零，真实波幅也会出现同样情况。Polars 将两者视为不同类型：`drop_nulls` 会保留 NaN，此后每项汇总都会返回 NaN，而不是跳过该行。后果不是删除一行，而是丢弃一个*日期*：`spearmanr` 会传播 NaN，因此某只股票的一个 NaN 就会污染其所在横截面的整项特征相关性，最终该特征只能在碰巧剩下的日期上评分。在此将 NaN 一次性转换为 null，后续的空值处理才能一并覆盖它们。
#
# **缩尾界限在实际截断前计算**，因此下图可以展示将一组固定界限应用于每个横截面时会产生什么结果。两项界限都仅基于开发期行计算；反事实界限为何不等于真正的全样本界限，见下方小节说明。

# %%
# 从特征中排除的元数据列
metadata_cols = {
    "symbol",
    "timestamp",
# 原始价格（非平稳）
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adj_close",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_volume",
# 派生辅助列
    "dollar_volume",
    "returns",
    "adv_21d",
    "adv_covered",
    "session",
    "_run",
    "amihud_illiq",
# 公司行动
    "split_ratio",
    "ex-dividend",
}

feature_cols = [c for c in df.columns if c not in metadata_cols]

# 删除必需的短回溯特征中含空值的行
essential_cols = ["symbol", "timestamp", "ret_5d", "ret_21d", "vol_21d"]
essential_cols = [c for c in essential_cols if c in df.columns]

output_cols = ["symbol", "timestamp"] + feature_cols
available_cols = [c for c in output_cols if c in df.columns]
output_df = df.select(available_cols).drop_nulls(subset=essential_cols)

# `df` 曾将价格列和辅助列与特征放在一起；此处用新的数据框取代它。在完整面板上它约占 8 GB；第 9 节按日期划分评估数据框时，所有仍被引用的数据框都驻留内存，因此这里达到本笔记本的内存峰值。
del df

_nan_counts = {
    c: int(output_df[c].is_nan().sum())
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64)
}
_nan_columns = {c: n for c, n in _nan_counts.items() if n}
output_df = output_df.with_columns(
    pl.col(c).fill_nan(None)
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64)
)
print(
    f"NaN converted to null in {len(_nan_columns)} of {len(_nan_counts)} float features, "
    f"{sum(_nan_columns.values()):,} values: {sorted(_nan_columns)}"
)

WINSOR_EXAMPLE = "ret_21d"
_winsor_dev = output_df.filter(pl.col("timestamp") < HOLDOUT_START)
per_date_bounds = (
    _winsor_dev.group_by("timestamp")
    .agg(
        pl.col(WINSOR_EXAMPLE).quantile(WINSOR_LOWER).alias("lower"),
        pl.col(WINSOR_EXAMPLE).quantile(WINSOR_UPPER).alias("upper"),
    )
    .sort("timestamp")
)
flat_lower = _winsor_dev[WINSOR_EXAMPLE].quantile(WINSOR_LOWER)
flat_upper = _winsor_dev[WINSOR_EXAMPLE].quantile(WINSOR_UPPER)

print("Winsorizing each feature against its own cross-section...")
output_df = winsorize_features(output_df, feature_cols)

# %% [markdown]
# 两条动态曲线表示截断在每个日期使用的百分位数；固定界限则表示用所有日期估计一组界限后应用于每一天的结果。若固定界限落在当日区间之外，就不会截断任何值；若落在区间内，就会切入当天横截面分布的主体。两者的差距反映市场状态变化，而非噪声：它随危机出现波动；下方打印了动态界限最窄和最宽的日期，并与固定界限对比。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(per_date_bounds["timestamp"], per_date_bounds["upper"], color=COLORS["blue"], lw=0.7)
ax.plot(per_date_bounds["timestamp"], per_date_bounds["lower"], color=COLORS["blue"], lw=0.7)
ax.fill_between(
    per_date_bounds["timestamp"],
    per_date_bounds["lower"],
    per_date_bounds["upper"],
    color=COLORS["blue"],
    alpha=0.15,
)
for bound in (flat_lower, flat_upper):
    ax.axhline(bound, color=COLORS["copper"], ls="--", lw=1.4)
ax.axhline(0, color=COLORS["neutral"], lw=0.6)
ax.set_xlabel("Date")
ax.set_ylabel(f"Clip bounds on {WINSOR_EXAMPLE}")
add_message_title(
    ax,
    "One flat clip bound is too wide in calm years and too tight in crises",
    subtitle="Per-date first and ninety-ninth percentile against a single flat pair (dashed), "
    "development window",
)
show_with_alt(
    fig,
    "Two ragged lines run across the development window, one above zero and one below, "
    "tracing the per-date upper and lower percentile of the example return. Both widen "
    "sharply around the 2000 and 2008 crises and narrow in the calm stretches between. A "
    "shaded band between them marks the region a single flat pair of clip bounds would "
    "keep, and two dashed horizontal lines draw those flat bounds; the ragged lines spend "
    "long periods well inside them and spike far outside them in the crises.",
)

print(
    f"{WINSOR_EXAMPLE}: flat bounds {flat_lower:.4f} to {flat_upper:.4f} | per-date "
    f"width from {(per_date_bounds['upper'] - per_date_bounds['lower']).min():.4f} to "
    f"{(per_date_bounds['upper'] - per_date_bounds['lower']).max():.4f}, median "
    f"{(per_date_bounds['upper'] - per_date_bounds['lower']).median():.4f} against the "
    f"flat {flat_upper - flat_lower:.4f}"
)

# 重命名回看收益，避免与未来标签名称冲突。
# 标签中的 ret_1d/ret_5d/ret_21d 表示*未来*收益；特征中的 ret_5d/ret_21d 表示*过去*收益。若直接连接，会悄然混淆二者。
ret_renames = {c: f"past_{c}" for c in feature_cols if c.startswith("ret_")}
if ret_renames:
    output_df = output_df.rename(ret_renames)
    feature_cols = [ret_renames.get(c, c) for c in feature_cols]
    print(f"  Renamed {len(ret_renames)} backward-looking return columns (ret_* -> past_ret_*)")

n_features = len(feature_cols)
print(
    f"\nFeatures: {n_features} ({len(output_df):,} rows, {output_df['symbol'].n_unique()} symbols)"
)
print(f"Date range: {output_df['timestamp'].min()} to {output_df['timestamp'].max()}")

# 特征类别统计
momentum_feats = [c for c in feature_cols if c.startswith("past_ret_") or c.startswith("mom_")]
vol_feats = [c for c in feature_cols if c.startswith("vol_")]
sharpe_feats = [c for c in feature_cols if c.startswith("sharpe_")]
tech_feats = [
    c
    for c in feature_cols
    if any(c.startswith(p) for p in ["rsi_", "macd", "adx_", "cci_", "stoch_", "natr_"])
]
trend_feats = [
    c
    for c in feature_cols
    if any(c.startswith(p) for p in ["sma_", "ema_", "kama_", "dist_from_52w"])
]
rank_feats = [c for c in feature_cols if "rank" in c]
composite_feats = [c for c in feature_cols if "composite" in c or "spread" in c or "x_liq" in c]
liquidity_feats = [c for c in feature_cols if "liq" in c or "illiq" in c or "volume_ratio" in c]

print("\nFeature breakdown:")
for _family, _members in (
    ("Momentum/returns", momentum_feats),
    ("Volatility", vol_feats),
    ("Sharpe", sharpe_feats),
    ("Technical", tech_feats),
    ("Trend/MA", trend_feats),
    ("Ranks", rank_feats),
    ("Composites/interactions", composite_feats),
    ("Liquidity", liquidity_feats),
):
    print(f"  {_family}: {len(_members)}")

# 矩阵中的每项特征都属于本笔记本能够命名的类别；若有列不符合上方任何前缀，下游便无法解释该特征。
_unfamilied = sorted(
    set(feature_cols)
    - set(momentum_feats + vol_feats + sharpe_feats + tech_feats)
    - set(trend_feats + rank_feats + composite_feats + liquidity_feats)
)
assert not _unfamilied, f"features in no family: {_unfamilied}"

# %% [markdown]
# <a id="what-the-matrix-is-made-of"></a>
#
# ### 矩阵的组成
#
# 八类特征旨在承载不同来源的横截面变化；上方的数量统计显示矩阵主要由哪些类别构成。这些类别是分组而非互斥划分，因此各组数量之和不等于列数：一个动量排名同时计入“动量/收益”和“排名”，因为它兼具两类属性。
#
# - **动量与收益**占比最高，这符合优势假设：Jegadeesh 和 Titman（1993）的跳月构造，将中期延续与最近一个月内的短期反转分离开来。
# - **排名与复合特征**是第二大组。1997 年的某个原始动量水平与 2009 年的同一水平含义不同，但它在当日横截面中的排名含义相同，因此排名特征可以用于长达 28 年的样本。
# - **Amihud 非流动性**体现了收益优势与可交易性之间的矛盾：每美元成交额对应价格变动最大的股票，建立仓位后，交易本身也会对该仓位产生不利价格冲击。将动量排名乘以美元成交额排名，模型就能对面板中可交易的部分采用不同的动量系数。
# - **技术振荡指标**在构造上与动量重叠。第 9 节会衡量这种重叠，而不是假设它不存在。

# %% [markdown]
# <a id="8-save-features"></a>
#
# ## 8. 保存特征
#
# 除 Parquet 文件外，`write_artifact` 还会写入一个同名的小型 JSON 文件，后缀为 `.digest.json`；[`02_labels`](02_labels.ipynb) 写出的标签文件也采用相同方式。该文件让矩阵能够自我描述，使后续读者可以查明结果使用了哪个版本的特征。
#
# JSON 记录文件内容值的哈希、行数、用于标识每行的列（此处为股票代码和时间戳）、写出这些值的笔记本，以及构造特征值所用每项输入的哈希。价格是唯一输入——标签会在本文件写出之后的第 9 节读取，用于评估特征，而不是参与特征构造。

# %%
output_path = FEATURES_DIR / "financial.parquet"
# 产物中不能保留 NaN。否则含 NaN 的列会在与其他列不同的日期集合上评分，而下游不会提示这种差异。
_still_nan = [
    c
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64) and output_df[c].is_nan().any()
]
assert not _still_nan, f"features reaching the artifact with NaN: {_still_nan}"

record = write_artifact(
    output_df,
    output_path,
    keys=["symbol", "timestamp"],
    written_by="03_financial_features",
    inputs={"market_data": MARKET_DATA_DIGEST},
)
print(f"Saved {n_features} features to {display_path(output_path)}")
print(f"financial.parquet: {record['n_rows']:,} rows, digest {record['digest']}")
# %% [markdown]
# <a id="9-feature-evaluation"></a>
#
# ## 9. 特征评估
#
# 每项特征都会相对于主标签计算四个指标；每个指标回答的问题不同，彼此不能替代：
#
# - **信息系数**：计算各日期上的横截面 Spearman 相关，再对日期求平均；这是排序模型的评分指标。
# - **HAC 标准误**：采用 Newey-West 方法，因为即使标签窗口不重叠，IC 序列本身仍可能存在自相关。
# - **Benjamini-Hochberg 校正**：面板会同时评估数十项特征，因此按构造就会有一部分特征越过未经校正的显著性阈值。
# - **成对相关性**：判断哪些特征彼此接近到可以视为同一项特征。
#
# **评估截止于标签的结束日期**，而非观测日期。留出期开始前一个交易日观测的行，其收益可能在留出期内才确定；若按观测日期筛选，看似没有使用留出期，实际却读取了其中的价格——[`02_labels`](02_labels.ipynb) 的 E 节推导了这一边界。上方写出的特征文件保留所有合格行，包括留出期行，因为边界限制的是本笔记本可以读取的内容，而非写出内容：模型阶段需要留出期特征来评估留出期，但本笔记本不能查看这些数据。


# %%
def assign_feature_family(feature_name: str) -> str:
    """将美国股票面板中的特征名称映射到所属类别。

    首先匹配复合特征和交互特征，因此由动量排名组合而成的特征归入复合类，而不是动量类。其余特征按构造方式归类，这样相关矩阵中的对角线区块才有含义：某个排名及其所依据的原始水平属于同一类。分类覆盖全部特征，下方单元会对此作断言。
    """
    family_map = [
        (["composite", "quality_", "spread", "_x_liq"], "composite"),
        (["mom_", "ret_", "skip_recent", "cumret"], "momentum"),
        (["rev_", "reversal", "str_"], "reversal"),
        (["vol_", "rv_", "realized", "natr", "range_", "mdd_"], "volatility"),
        (["sharpe_", "risk_adj"], "sharpe"),
        (["rsi", "macd", "adx", "cci", "stoch", "bb_", "aroon"], "technical"),
        (["sma_", "ema_", "kama_", "dist_from_52w", "trend"], "trend"),
        (["liq", "turnover", "volume", "amihud"], "liquidity"),
    ]
    for prefixes, family in family_map:
        if any(p in feature_name.lower() for p in prefixes):
            return family
    return "other"


# 若有特征被归入“other”，它就会落在相关性热力图中一个没有共同构造依据的区块里，也会在类别图中形成一个毫无意义的条形。
_unfamilied_eval = sorted(f for f in feature_cols if assign_feature_family(f) == "other")
assert not _unfamilied_eval, f"features in no evaluation family: {_unfamilied_eval}"


# %% [markdown]
# <a id="load-labels-join-and-stop-on-the-label-endpoint"></a>
#
# ### 加载标签、连接数据并截止于标签终点
#
# 标签终点是在股票自身序列中查找的、编号比起点大 `PRIMARY_HORIZON` 的交易日——[`02_labels`](02_labels.ipynb) 写标签时也采用完全相同的构造。因此，本笔记本按每个标签实际结束的日期截止，而不是使用近似日期。若从下一*行*读取终点，股票漏过交易日时就会得到更晚的日期；若从筛选后的数据框读取，就会得到下一个*符合条件的*交易日，而它取决于决策之后发生的情况。后一原因也决定了终点必须从完整价格数据框中推导。

# %%
_label_col = PRIMARY_LABEL
_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_label_col}.parquet")


def rows_sessions_ahead(data: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """每只股票向后第 `horizon` 个交易日对应的行，并将其键改为窗口起始交易日。"""
    return data.select(
        "symbol",
        (pl.col("session") - horizon).alias("session"),
        pl.col("session").alias("_end_session"),
        pl.col("timestamp").alias("_label_end"),
        pl.col("adj_close").alias("_end_close"),
    )


_panel_ends = (
    raw_df.select("symbol", "timestamp", "session", "adj_close")
    .with_columns((pl.col("session").max().over("symbol") - pl.col("session")).alias("_from_end"))
    .join(rows_sessions_ahead(raw_df, PRIMARY_HORIZON), on=["symbol", "session"], how="left")
)

_joined = output_df.join(_label_df, on=["timestamp", "symbol"], how="inner")
eval_df = (
    _joined.join(
        _panel_ends.select("symbol", "timestamp", "_label_end"),
        on=["symbol", "timestamp"],
        how="left",
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop("_label_end")
)
assert eval_df["timestamp"].max() < HOLDOUT_START, "a scored row resolves inside the holdout"

_n_joined = _joined.height
del _joined  # 已由 eval_df 取代；说明见第 7 节末尾。

print(f"Feature rows joined to a label: {_n_joined:,}, label column {_label_col}")
print(
    f"Evaluation set after the endpoint restriction: {eval_df.height:,} rows through "
    f"{eval_df['timestamp'].max()}, holdout opens {HOLDOUT_START}"
)

# %% [markdown]
# <a id="reconciling-the-feature-index-against-the-label-index"></a>
#
# ### 核对特征索引与标签索引
#
# 第 1 节承诺了这项检查。两侧残差都必须归因于明确原因，并在两个方向上断言未解释的差异为空。只统计不匹配的行数并打印出来不算检查：两个阶段若按不同价格进行筛选，只会打印出较大的数量然后照常通过；这正是本检查要防止的两类缺陷分别通过审查的原因。
#
# 特征行缺少标签，只可能是因为 [`02_labels`](02_labels.ipynb) 没有写出该标签；其 D 节明确列出三种原因：窗口超出股票的最后一个交易日；股票在窗口结束的交易日没有观测；或窗口任一端缺少价格。下方会使用该笔记本相同的交易日计数器重现这三类情况，因为遗漏一种原因就无法区分是该原因还是两个阶段的筛选发生偏移；若按日历天而非交易日描述原因，也只是在近似规则，而不是复现规则。
#
# 标签行缺少特征行，只可能是因为筛选所需的特征仍为空值，即股票序列开头的预热期。`essential_cols` 列出了决定筛选结果的字段，因此被删除行会按同一条件重新计算，而非凭猜测确定。

# %%
_feature_orphans = output_df.join(_label_df, on=["timestamp", "symbol"], how="anti").join(
    _panel_ends, on=["symbol", "timestamp"], how="left"
)
_past_last_session = pl.col("_from_end") < PRIMARY_HORIZON
_missed_the_closing_session = ~_past_last_session & pl.col("_end_session").is_null()
_no_price_at_an_end = (
    ~_past_last_session
    & ~_missed_the_closing_session
    & (pl.col("adj_close").is_null() | pl.col("_end_close").is_null())
)
_unexplained_features = _feature_orphans.filter(
    ~(_past_last_session | _missed_the_closing_session | _no_price_at_an_end)
)

_essential_features = [c for c in essential_cols if c not in ("symbol", "timestamp")]
_warmup = raw_df.filter(ELIGIBLE).filter(
    pl.any_horizontal(pl.col(c).is_null() for c in _essential_features)
)
_label_orphans = _label_df.join(output_df, on=["timestamp", "symbol"], how="anti")
_unexplained_labels = _label_orphans.join(
    _warmup.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
)

print(
    f"  features with no label: {_feature_orphans.height:,} — "
    f"{_feature_orphans.filter(_past_last_session).height:,} within {PRIMARY_HORIZON} session(s) "
    f"of the end of a stock's series, "
    f"{_feature_orphans.filter(_missed_the_closing_session).height:,} whose stock did not trade "
    f"on the session that closes the window, "
    f"{_feature_orphans.filter(_no_price_at_an_end).height:,} with no price at an end of it"
)
print(
    f"  labels with no feature: {_label_orphans.height:,} — "
    f"{_label_orphans.height - _unexplained_labels.height:,} still inside the feature warm-up"
)

assert _unexplained_features.height == 0, (
    f"{_unexplained_features.height} feature rows have no label, and none of the three causes "
    "02_labels enumerates explains them. The two stages are screening different universes."
)
assert _unexplained_labels.height == 0, (
    f"{_unexplained_labels.height} label rows have no feature row and are not explained by "
    "the feature warm-up. The two stages are screening different universes."
)
print("  reconciled: no unexplained rows on either side")

# 这次核对是最后一个读取完整价格面板及其派生数据框的步骤。下方 IC 循环按日期分区评估数据框；此处仍被引用的对象决定本笔记本的峰值内存占用。
del raw_df, _panel_ends, _feature_orphans, _label_orphans, _warmup

# %% [markdown]
# <a id="per-feature-ic-with-a-hac-standard-error"></a>
#
# ### 各特征的 IC 与 HAC 标准误
#
# 该循环的两项属性决定标准误是否有意义。
#
# **按时间顺序遍历日期。** Newey-West 校正会读取输入序列的自协方差；若按分区返回的任意顺序拼接序列，时间就会被打乱，滞后结构也会成为该乱序的产物。`partition_by` 不保证顺序，因此循环前会先对键排序。
#
# **最低横截面规模设为中位数的一半**，与 [`02_labels`](02_labels.ipynb) G 节相同，而不是固定股票数。少数股票上的秩相关大多是噪声；若只设固定数量，在含一百只股票的面板和含三千只股票的面板上代表的要求不同。

# %%
ic_results = {}

    # 顺序来自沿时间轴排序，而非分区扫描返回的顺序。
_partitions = eval_df.partition_by("timestamp", as_dict=True)
_dates_in_order = [
    (d,) for d in eval_df.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
]
assert set(_dates_in_order) == set(_partitions), "the scored dates and the partitions disagree"
_min_cross_section = int(eval_df.group_by("timestamp").len()["len"].median() // 2)
print(
    f"Scoring {len(_dates_in_order):,} dates, minimum cross-section {_min_cross_section:,} stocks"
)

ic_series = {}  # 逐特征保存 IC 序列，供下方稳定性图读取。

for feat in feature_cols:
    ic_vals, ic_dates = [], []
    for _key in _dates_in_order:
        vals = _partitions[_key].select([feat, _label_col]).drop_nulls()
        if len(vals) >= _min_cross_section:
            ic, _ = spearmanr(vals[feat].to_numpy(), vals[_label_col].to_numpy())
            if not np.isnan(ic):
                ic_vals.append(ic)
                ic_dates.append(_key[0])
    if len(ic_vals) >= 20:
        ic_results[feat] = compute_ic_hac_stats(np.array(ic_vals), label_horizon=PRIMARY_HORIZON)
        ic_series[feat] = pl.DataFrame({"timestamp": ic_dates, "ic": ic_vals})

print(f"IC computed for {len(ic_results)} of {len(feature_cols)} features")
assert ic_results, "no feature carried enough scored dates to compute an IC"

# %% [markdown]
# <a id="bh-fdr-correction-the-hac-effect-and-the-fundamental-laws-two-inputs"></a>
#
# ### BH-FDR 校正、HAC 效应与主动管理基本定律的两个输入
#
# 这三个量很容易混淆，因此分别计算并命名。**FDR 发现比**比较 Benjamini-Hochberg 校正前后通过显著性阈值的特征数量，两边都使用同一组经过 HAC 校正的 p 值；它只衡量多重检验校正的影响。**HAC 效应**比较 HAC t 统计量与朴素 t 统计量，衡量自相关校正的影响。二者不可互相替代。
#
# **主动管理基本定律** $IR = IC \cdot \sqrt{BR}$ 的两个输入也容易被高估，因此分别按其实际含义报告；这里不会把二者的乘积报告为可实现的信息比率。
#
# *广度*不是面板中的股票代码数。股票分布在 28 年间，并非同一时点全部可交易；$BR$ 统计的是**每年**的**独立**下注数。同期合格股票横截面是诚实的起点；只有当每笔下注都相互独立时，乘以调仓频率才是总下注数，而这里并不满足独立性——同一横截面中的股票共享因子暴露，连续日期还会重复押注变化缓慢的信号。本笔记本没有估计这种依赖关系，因此打印的是一个上界之上的上界。
#
# *技能*不能用上方所有特征中最大的 $|IC|$ 表示。该最大值是在被评估的同一批样本中挑选出来的，因此属于选择偏差，会高估特征在样本外的可重复表现。典型特征的 $|IC|$ 是更站得住脚的概括值；打印最大值只是为了展示二者之间的差距。
#
# 发现比率的分子和分母都从同一组 HAC p 值中计算，因此该比率只衡量多重检验影响。「名义」指尚未进行多重检验校正，并非尚未进行自相关校正——两侧比率中的 p 值都已包含后一项校正；若 HAC 与朴素 $|t|$ 之比小于 1，表示 HAC 扩大了标准误。
#
# 有一条断言用于保护排序结果。特征之间要相互比较，因此评分日期范围必须足够接近：若某特征只在部分日期上评分，它代表的是不同样本，而非较弱信号，其排名也就失去意义。每个特征的 IC 序列都从自身滚动窗口填满后开始，因此评分日期范围之差受所用最长窗口限制；这里按窗口声明的交易日数设置限制，而不是按样本占比。在本面板上，实际日期差远低于该限制，因为股票历经数十年逐步加入，样本早期对所有特征而言都达不到最低横截面规模。若面板中的股票都从同一天开始，最长窗口特征只会少掉最初的预热期；两种情况都没有问题。该限制仍能拦截本来要防止的缺陷：NaN 转为空值之前，某个特征可能仅在一小部分日期上评分；相比之下，少掉数千个交易日远超少掉一个窗口。

# %%
if ic_results:
    _feat_names = list(ic_results.keys())
    _p_values = [ic_results[f]["p_value"] for f in _feat_names]

    fdr_result = benjamini_hochberg_fdr(_p_values, alpha=FDR_ALPHA, return_details=True)

    eval_summary = pl.DataFrame(
        {
            "feature": _feat_names,
            "family": [assign_feature_family(f) for f in _feat_names],
            "n_dates": [ic_series[f].height for f in _feat_names],
            "ic_mean": [ic_results[f]["mean_ic"] for f in _feat_names],
            "hac_se": [ic_results[f]["hac_se"] for f in _feat_names],
            "hac_tstat": [ic_results[f]["t_stat"] for f in _feat_names],
            "p_value": _p_values,
            "adjusted_p": list(fdr_result["adjusted_p_values"]),
            "significant_fdr05": list(fdr_result["rejected"]),
            "naive_tstat": [ic_results[f]["naive_t_stat"] for f in _feat_names],
        }
    ).sort("ic_mean", descending=True)

    n_significant = int(fdr_result["n_rejected"])
    n_nominal_sig = sum(1 for p in _p_values if p < FDR_ALPHA)
    fdr_discovery_ratio = n_nominal_sig / max(n_significant, 1)
    _t_ratio = (eval_summary["hac_tstat"].abs() / eval_summary["naive_tstat"].abs()).drop_nans()
    hac_t_ratio_median = float(_t_ratio.median())
    n_t_grew = int((_t_ratio > 1).sum())

    _max_warmup = max(*MOMENTUM_HORIZONS, *VOLATILITY_HORIZONS, *MA_HORIZONS)
    _date_floor, _date_ceiling = eval_summary["n_dates"].min(), eval_summary["n_dates"].max()
    _short = (
        eval_summary.filter(pl.col("n_dates") < _date_ceiling - _max_warmup)
        .sort("n_dates")
        .select("feature", "n_dates")
    )
    assert _date_floor >= _date_ceiling - _max_warmup, (
        f"features were scored on {_date_floor:,} to {_date_ceiling:,} dates, a spread the "
        f"{_max_warmup}-session longest window cannot explain, so their ICs are not measured "
        f"on comparable samples. Short of it: {_short.rows()}"
    )

    print(f"Features tested: {len(_feat_names)}")
    print(
        f"Support per feature: {_date_floor:,} to {_date_ceiling:,} dates of the "
        f"{len(_dates_in_order):,} scored"
    )
    print(f"Nominally significant (p < {FDR_ALPHA}, no multiplicity correction): {n_nominal_sig}")
    print(f"FDR-corrected significant: {n_significant}")
    print(f"FDR discovery ratio: {fdr_discovery_ratio:.2f}x (multiple testing, not HAC)")
    print(
        f"HAC effect on |t|: median ratio {hac_t_ratio_median:.3f}, "
        f"range {_t_ratio.min():.3f} to {_t_ratio.max():.3f}; "
        f"{n_t_grew} of {len(_t_ratio)} features have a larger |t| under HAC"
    )
    print(eval_summary.select("feature", "family", "ic_mean", "hac_tstat", "significant_fdr05"))

    xs_per_date = eval_df.group_by("timestamp").len()["len"]
    breadth_date = int(xs_per_date.median())
    br_independent = breadth_date * REBALANCES_PER_YEAR
    typical_ic = float(eval_summary["ic_mean"].abs().mean())
    best = eval_summary.sort(pl.col("ic_mean").abs(), descending=True).row(0, named=True)

    print("\nFundamental Law inputs, IR = IC x sqrt(BR)")
    print(
        f"  cross-section per decision date: median {breadth_date:,} eligible stocks "
        f"(the panel holds {output_df['symbol'].n_unique():,} across the whole sample)"
    )
    print(f"  typical feature |IC|: {typical_ic:.4f} over {len(eval_summary)} features")
    print(
        f"  largest |IC| in sample: {abs(best['ic_mean']):.4f} ({best['feature']}) "
        f"- a maximum over {len(eval_summary)}, not a signal's skill"
    )
    print(
        f"  if all {breadth_date:,} names x {REBALANCES_PER_YEAR} rebalances were independent "
        f"bets, BR would be {br_independent:,} and the typical feature would imply "
        f"IR {typical_ic * np.sqrt(br_independent):.1f}."
    )
    print(
        "  They are not independent, and this notebook does not estimate the discount, "
        "so that figure is an upper bound on an upper bound and no IR is claimed here."
    )

# %% [markdown]
# <a id="the-twenty-strongest-features-and-which-of-them-clear-the-correction"></a>
#
# ### 最强的 20 项特征，以及通过校正的特征
#
# 条形图保留正负号，因为符号本身就是要检验的主张：面板将股票排向一个方向的特征，与将它们排向相反方向的特征，是不同的信号；只按绝对值排序会掩盖这一点。每个条形上的标签是 HAC t 统计量，颜色表示 Benjamini-Hochberg 校正后是否仍拒绝原假设。排名靠前的这 20 项特征全部通过，因此区分它们的是方向，而非显著性。数量差异则标在图上方。

# %%
top_20 = eval_summary.sort(pl.col("ic_mean").abs(), descending=True).head(20)

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=top_20["feature"].to_list(),
        y=top_20["ic_mean"].to_list(),
        marker_color=[
            COLORS["blue"] if sig else COLORS["silver_muted"]
            for sig in top_20["significant_fdr05"].to_list()
        ],
        marker_line=dict(color=COLORS["neutral"], width=0.6),
        text=[f"{t:.1f}" for t in top_20["hac_tstat"].to_list()],
        textposition="outside",
    )
)
fig.update_layout(
    title="The strongest features point in both directions, and none is large",
    xaxis_title="Feature, ordered by the size of its information coefficient",
    yaxis_title="Mean IC (Spearman)",
    xaxis_tickangle=-45,
    height=620,
    margin=dict(b=190),
)
show_plotly_with_alt(
    fig,
    "A bar chart of the mean rank correlation of each of the twenty strongest features "
    "against the next session's return, ordered by the size of that correlation and "
    "labelled with each feature's name. Most bars hang below the zero line and only three "
    "rise above it. Every bar is short against the axis, and the largest in each direction "
    "are of similar length, so the strongest features disagree on sign without any of them "
    "being large.",
)

# %% [markdown]
# <a id="pairwise-feature-correlation"></a>
#
# ### 特征间的两两相关性
#
# 从同一价格序列构造出的六十多项特征，并不代表六十多个信号。热力图按特征类别排序，因此对角线上的区块对应同一构造的不同周期，非对角线区块则显示两个类别是否衡量了相同内容。图中每隔 20 个日期取样一次：在开发面板的每一行上计算 Spearman 矩阵需要数小时，却不会改变此处的结论，因为图表只需展示区块结构。

# %%
_sample_dates = eval_df["timestamp"].unique().sort().gather_every(20)
_corr_order = [
    f
    for f, _ in sorted(
        ((c, assign_feature_family(c)) for c in feature_cols), key=lambda p: (p[1], p[0])
    )
]
_corr_data = (
    eval_df.filter(pl.col("timestamp").is_in(_sample_dates))
    .select(_corr_order)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = [
    (f1, f2, float(_corr_data.iloc[i, j]))
    for i, f1 in enumerate(_corr_data.columns)
    for j, f2 in enumerate(_corr_data.columns)
    if i < j and abs(_corr_data.iloc[i, j]) > REDUNDANT_CORR
]
print(
    f"Sampled {len(_sample_dates):,} of {eval_df['timestamp'].n_unique():,} dates | feature pairs "
    f"correlated above {REDUNDANT_CORR}: {len(high_corr_pairs):,} of "
    f"{len(feature_cols) * (len(feature_cols) - 1) // 2:,}"
)

fig = go.Figure(
    data=go.Heatmap(
        z=_corr_data.values,
        x=_corr_data.columns.tolist(),
        y=_corr_data.columns.tolist(),
        colorscale=ml4t_diverging(),
        zmid=0,
        zmin=-1,
        zmax=1,
    )
)
fig.update_layout(
    title="The features cluster into blocks, so they carry fewer signals than columns",
    height=900,
    width=1000,
    xaxis=dict(tickfont=dict(size=8)),
    yaxis=dict(tickfont=dict(size=8)),
    margin=dict(l=170, b=170),
)
show_plotly_with_alt(
    fig,
    "A square correlation heat map over the feature set, with the features on both axes "
    "ordered so that related ones sit together, and a diverging green-to-red colour scale "
    "running from one to minus one. Solid green squares stand along the diagonal: a large "
    "block covering the moving-average, oscillator, Sharpe and past-return columns, a "
    "smaller one over the volatility columns, and a two-column one over the liquidity "
    "ranks. Away from those blocks most of the map is pale, and a few narrow red stripes "
    "mark the columns that move opposite to a block.",
)

# %% [markdown]
# <a id="the-hac-correction-against-the-naive-one"></a>
#
# ### HAC 校正与朴素统计量的比较

# %%
fig = go.Figure()
_max_t = max(abs(eval_summary["naive_tstat"]).max(), abs(eval_summary["hac_tstat"]).max()) * 1.1
fig.add_trace(
    go.Scatter(
        x=[-_max_t, _max_t],
        y=[-_max_t, _max_t],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"], width=1),
        name="no correction",
        hoverinfo="skip",
    )
)
fig.add_trace(
    go.Scatter(
        x=eval_summary["naive_tstat"].to_list(),
        y=eval_summary["hac_tstat"].to_list(),
        mode="markers",
        text=eval_summary["feature"].to_list(),
        name="feature",
        marker=dict(
            color=[
                COLORS["blue"] if s else COLORS["copper"]
                for s in eval_summary["significant_fdr05"].to_list()
            ],
            size=8,
        ),
    )
)
fig.update_layout(
    title="The autocorrelation correction pulls almost every feature toward zero",
    xaxis_title="t-statistic under the naive standard error",
    yaxis_title="t-statistic under the HAC standard error",
    height=500,
)
show_plotly_with_alt(
    fig,
    "A scatter of each feature's t-statistic computed with the naive standard error "
    "against the same statistic computed with the autocorrelation-consistent one, with a "
    "dashed diagonal marking where the two would agree and reference lines at zero on both "
    "axes, with points shaded by whether the feature survives the false-discovery "
    "correction. The points lie close to the diagonal and span both signs, thinning out "
    "away from the origin. Most sit just inside it, where allowing for serial correlation "
    "has shrunk the statistic; a small number sit just outside, where it has grown "
    "instead. The line above the chart reports how many go each way.",
)

# %% [markdown]
# **解读**：
# - 散点图中几乎所有特征都落在对角线与横轴之间：朴素统计量为负时，点位于对角线上方；为正时，点位于其下方；无论哪种情况，校正后都更接近零。这正是自相关校正发挥作用的结果：日度 IC 序列的持续性足以让朴素标准误过窄。这里的调整幅度不大，因为单交易日、非重叠收益留下的持续性有限；上方打印了 HAC/朴素统计量的中位数比值，以及统计量增大的特征数。旁边的 FDR 发现比衡量的是多重检验校正，二者含义不同，不能相互替代。
# - 前 20 项特征的条形朝向两个方向，且幅度都不大，这是横截面优势应有的形态。因此，颜色比高度更重要：要检验的是能否通过 Benjamini-Hochberg 校正，而按绝对值排序本身并不是结论。
# - 热力图的对角线区块很宽，旁边打印的数量表示超过冗余阈值的特征对数。矩阵列数多于其中的独立信号数；执行筛选是下游阶段的工作，本处只衡量相关性。
#
# **主动管理基本定律在此能说明什么、不能说明什么**：这是本书中横截面广度最高的案例研究，$IR = IC \cdot \sqrt{BR}$ 说明了为何值得构造 IC 如此微弱的信号。但上方的计算只得到一个上界之上的上界，而且有意止步于此：广度统计的是*独立*下注，每年横截面股票共享因子暴露，连续日期也会重复押注变化缓慢的信号；本笔记本没有估计这种依赖关系。因此，上方图表展示的是该定律所允许的范围，而不是策略将获得的收益。下面的图呈现的是该定律的算术无法说明的内容：各特征类别将面板排向相反方向，因此尚未作出选择的模型继承的是这种分歧，而不是最强特征的强度；最强特征本身在不同年份间也相差一个数量级以上。广度可以放大一个方向，却不会提供方向，也无法让它保持稳定。

# %% [markdown]
# <a id="what-the-families-are-worth-signed"></a>
#
# ### 各特征类别的有符号收益
#
# 上述解读依赖一项前 20 名图无法判定的主张，因为该图按绝对值排序：面板中的特征并未就作用方向达成一致。直接检验方法是对每个类别内的有符号 IC 求平均。类别均值接近零，不代表该类别没有信号，而是其成员方向不一致；若模型尚未选定方向，它继承的就是这种分歧，而非其中最强成员的优势。

# %%
family_ic = {}
for feat, stats in ic_results.items():
    family_ic.setdefault(assign_feature_family(feat), []).append(stats["mean_ic"])
family_summary = pl.DataFrame(
    {
        "family": list(family_ic),
        "mean_ic": [float(np.mean(v)) for v in family_ic.values()],
        "n_features": [len(v) for v in family_ic.values()],
    }
).sort("mean_ic")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(
    family_summary["family"],
    family_summary["mean_ic"],
    color=[
        COLORS["blue"] if v > 0 else COLORS["copper"] for v in family_summary["mean_ic"].to_list()
    ],
)
ax.axvline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel(f"Mean signed IC against {_label_col}")
add_message_title(
    ax,
    "The families split on direction, and the negative side is the larger",
    subtitle="Mean of the signed information coefficients of each family's members",
)
show_with_alt(
    fig,
    "A horizontal bar for each feature family, giving the mean signed information "
    "coefficient of its members against the one-day forward return, with a vertical line "
    "at zero. Three families - composite, liquidity and sharpe - extend to the right of "
    "zero and are shaded dark; the remaining five, led by reversal and volatility, extend "
    "to the left and are shaded copper. The longest bars on the negative side reach "
    "further from zero than the longest on the positive side.",
)

print(family_summary)
print(
    f"  signed mean across all {len(ic_results)} features "
    f"{float(np.mean([s['mean_ic'] for s in ic_results.values()])):+.5f}, against a mean "
    f"absolute IC of {typical_ic:.5f}"
)

# %% [markdown]
# <a id="how-stable-the-strongest-feature-is"></a>
#
# ### 最强特征的稳定性
#
# 用一个数概括 26 年样本，无法说明特征在其中任何具体时期是否值得交易。用上方统计所依据的同一组日度 IC 序列计算年度均值，是检验这一点最直接的方法；它能区分单一平均值无法区分的两件事：效应方向是否保持一致，以及效应大小是否保持稳定。二者可能分别失效，而“符号稳定”只指第一项。
#
# 图中的柱形晚于面板起点：只有当日期上的合格横截面达到上方设定的最低规模时，才会对该日期评分；样本最初几年未达到这一要求。

# %%
_strongest = best["feature"]
annual_ic = (
    ic_series[_strongest]
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("ic").mean())
    .sort("year")
)
_full_sample = float(ic_series[_strongest]["ic"].mean())

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(
    annual_ic["year"],
    annual_ic["ic"],
    color=[COLORS["blue"] if v > 0 else COLORS["copper"] for v in annual_ic["ic"].to_list()],
    width=0.7,
)
ax.axhline(_full_sample, color=COLORS["amber"], ls="--", lw=1.4, label="full-sample mean")
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xticks(annual_ic["year"].to_list()[::4])
ax.set_xlabel("Year")
ax.set_ylabel(f"Mean IC of {_strongest}")
ax.legend(frameon=False, fontsize=8, loc="lower right")
add_message_title(
    ax,
    "The strongest feature holds its sign between years but not its size",
    subtitle="Annual mean of the daily information coefficient behind its full-sample average",
)
show_with_alt(
    fig,
    "One bar per year giving the mean daily information coefficient of the strongest "
    "feature. Every bar hangs below the zero line, so the sign never changes, but their "
    "lengths vary by more than an order of magnitude: the earliest years reach far down "
    "the axis and the later ones are short. A dashed horizontal line marks the "
    "full-sample mean, and the bars sit on both sides of it.",
)

_negative_years = int((annual_ic["ic"] < 0).sum())
_by_size = annual_ic["ic"].abs()
print(
    f"{_strongest}: full-sample mean IC {_full_sample:+.5f} | annual means from "
    f"{annual_ic['ic'].min():+.4f} to {annual_ic['ic'].max():+.4f}, negative in "
    f"{_negative_years} of {annual_ic.height} years, and the largest year is "
    f"{_by_size.max() / _by_size.min():.0f}x the smallest"
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **让筛选顺序与窗口计算相匹配。** 逐股票移位和滚动窗口按行计数，因此要在完整价格序列上运行；横截面排名只有相对于策略当日可排序的股票才有意义，因此要在筛选后的数据上运行。筛选应位于两者之间；[`02_labels`](02_labels.ipynb) 基于同一原因采用相同顺序。
# 2. **按横截面缩尾，而不是按整个样本缩尾。** 基于所有日期估计的界限会部分利用尚未发生的日期；而且面板横截面离散度会随市场状态变化，在不同状态间可扩大到两倍以上，因此同一界限对大多数日期都不合适。
# 3. **特征评估应截止于标签终点。** 开发期最后一个交易日的标签要到留出期开始后才确定，因此按观测日期筛选会在看似排除了留出期的同时读取其中价格。
# 4. **先按时间排序 IC 序列，再进行校正。** Newey-West 标准误需要读取输入序列的自协方差，而 `partition_by` 返回的分组没有固定顺序；若不排序，校正所用的时间序列就会被打乱。
# 5. **多重检验校正与自相关校正是不同指标。** 前者说明有多少特征按构造会越过显著性阈值；后者说明计入单个特征自身的持续性后，其统计量还剩多少。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 所有特征都来自价格，不包含基本面、持仓所有权或文本数据。
# - 各特征类别在构造上高度相关；本笔记本衡量这种相关性，但不据此采取筛选操作，特征选择留在下游进行。
# - 此处的主动管理基本定律计算只是一个上界之上的上界，因为没有估计各项下注之间的依赖程度。
#
# **后续**：[`04_model_based_features`](04_model_based_features.ipynb) 将拟合数值取决于数据估计参数的特征，并按固定频率重新估计参数，而非使用闭式公式计算。它会将这些特征写入独立矩阵，而不并入本文件；模型阶段加载数据集时再合并两个矩阵。
