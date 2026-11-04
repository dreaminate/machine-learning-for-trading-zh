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
# <a id="us-equities-panel-model-based-features"></a>
#
# # 美国股票面板：基于模型的特征
#
# [`03_financial_features`](03_financial_features.ipynb) 中的每项特征都是过去价格柱线的函数：输入某行的历史数据，无论面板还包含什么内容，它都会返回相同的值。本页的特征则取决于*从价格数据估计出的参数*；因此，估计窗口也属于特征所使用的信息，而在全样本上拟合一次参数，会让它接触到所有样本，包括模型之后要评分的行。
#
# 用来避免这种泄漏的约束是**估计计划**。每个模型先消耗一段历史作为预热期，在即将处理的区块开始前用全部历史拟合，再在该区块输出数值，并在下一区块开始前用截至当时的全部数据重新估计。因此，每个日期上的特征值都只依赖该日期之前的历史和更早估计出的参数，而不是只在某个窗口结束后才确保这一点。这里约束估计过程的是计划；交叉验证折只选择行，并不约束估计过程。因此，无论之后哪个折读取该产物，它都为每个股票-日期观测保存一个值。
#
# 本页按各变换首次使用的位置说明三种变换：
#
# 1. **状态距离。** 将市场整体收益的近期月份与历史中估计出的两个参考月份比较，并计算每个日期与较近参考月份相距多远。见第 2 节。
# 2. **分数阶差分价格。** 对价格水平进行分数阶差分，在保留部分价格水平信息的同时生成差分；普通收益则不会保留这些水平信息。权重仅由阶数决定，因此这里没有估计步骤，也无需为其安排计划。见第 3 节。
# 3. **条件波动率。** 对历史足够长的每只股票分别拟合波动率模型，按计划重新估计，并在估计之间向前递推；历史太短、不足以支付预热期的股票则使用市场级拟合结果。见第 4 节。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 区分拟合特征涉及的两段日期：参数的估计区间和特征值的生成区间，并确保第一段完全早于第二段
# - 在时间线上读取估计计划：预热期需要多少历史数据、参数多久刷新一次，以及在哪个位置停止重估以避免用留出期拟合
# - 绘制参数随计划推进的变化，并据此判断模型是否值得更频繁地重新估计
# - 衡量差分阶数舍弃了多少记忆、换来了多少平稳性，而不是直接采用软件库的默认值
# - 只用测试行评估单列特征对后续收益的排序能力，并校正时间序列持续性造成的标准误以及尝试多列特征带来的阈值影响
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 教材对应内容、先修要求与产物
#
# 第 9 章第 9.1 节（平稳性）、第 9.3 节（波动率）和第 9.5 节（市场状态）。假设已运行 [`02_labels`](02_labels.ipynb) 和 [`03_financial_features`](03_financial_features.ipynb)。
#
# 通过 `load_us_equities()` 读取复权日频面板，从 `config/setup.yaml` 读取估计计划、折设计和留出期边界，并读取 [`02_labels`](02_labels.ipynb) 写出的主标签文件，供第 7 节的排序检验使用。写入 `features/model_based.parquet`。模型阶段会将该矩阵与第三阶段的矩阵按 `(symbol, timestamp)` 合并，并写出一个记录产物内容的小型配套文件；其摘要旁置文件见第 6 节。

# %%
"""美国股票面板：基于模型的特征。"""

import gc
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from arch import arch_model
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.fdiff import ffdiff, get_ffd_weights
from numpy.typing import NDArray
from statsmodels.tsa.stattools import adfuller

from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.feature_engineering import contiguous_run
from case_studies.utils.temporal import (
    fit_wasserstein_kmeans,
    garch11_conditional_volatility,
    lift_stream,
    refit_boundaries,
    walk_forward_feature,
    wasserstein_distance_1d,
    write_model_based,
)
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.cv_splits import select_folds
from utils.data_quality import top_entities
from utils.paths import display_path, get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

CASE_DIR = get_case_study_dir("us_equities_panel")
FEATURES_DIR = CASE_DIR / "features"

# 资格筛选沿用 02_labels 和 03_financial_features 中相同的三个常量和相同的数据列，因此三个阶段筛选的是同一个股票池。
MIN_ADV_USD = 1_000_000
MIN_PRICE = 5.0
ADV_WINDOW = 21

# 变换参数。这些参数定义变换而非策略，因此在此声明；策略的其余配置则从下方的 setup.yaml 读取。
FFD_D = 0.4  # 股票类别默认值；第 3 节衡量它舍弃了什么、换来了什么
FFD_D_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
FFD_THRESHOLD = 1e-5

FDR_ALPHA = 0.05

FloatArray = NDArray[np.float64]

# %% [markdown]
# <a id="the-values-a-run-can-be-given"></a>
#
# ### 调用运行时可提供的参数
#
# 调用者只会覆盖以下参数，因此将其放在独立单元中供 Papermill 读取；下文不会重新赋值。各参数的作用如下：
#
# - **`START_DATE`** 是读取价格面板的第一个交易日。它必须与 `02_labels` 的起始日期一致，因为第 1 节会断言本笔记本读取的面板摘要与第 7 节评分所用标签文件记录的摘要相同。
# - **`MAX_FOLDS`** 只保留最早的 *n* 个交叉验证折。默认值 0 表示保留全部折。折只选择第 7 节的评分行，不限定估计范围；缩短运行只会在更短的时间跨度上测量相同特征。
# - **`MAX_SYMBOLS`** 限制单独拟合波动率模型的股票数，并通过 `top_entities` 选取收益历史最长的股票。默认值 0 表示拟合所有通过预热期的股票。它**不会**缩小面板，这是有意为之：市场状态和市场波动率特征由横截面中位数计算，而五只股票的中位数并不能代表市场。设置上限后，本笔记本和设置相同上限的 `05_evaluation` 可能会按不同数据框排序——前者使用完整收益历史，后者使用经资格筛选、折窗口及标签连接后保留的行——因此入选股票可能不同；若某只股票被 05 评分却未在 04 单独拟合，它会通过第 5 节的空值合并使用市场级波动率。本笔记本不会检测这种情况：第 7 节的变化表只有在某日*所有*股票都使用广播值时，才会将 `garch_cond_vol` 报告为市场级；若仅部分股票使用替代值，拟合值与替代值会混在同一列中，该列在横截面上仍有变化。只有确认两个上限选出相同股票后，才应将其设为同一数值；否则应将此处保持为 0。
# - **`XS_MIN_STOCKS`** 是汇总单日收益分布时要求的最小横截面规模。第 2 节的聚类会读取该分布的中位数，而少数股票的中位数并不代表市场。该参数属于面板设置，而非上方变换常量：股票数较少的运行必须调低阈值，否则所有日期都会被删除，聚类也没有可拟合的数据。
# - **`GARCH_MIN_OBS`** 和 **`REGIME_MIN_OBS`** 覆盖 `setup.yaml` 中声明的两项预热期：拟合单只股票的方差模型前需要 504 个交易日收益；首次聚类前需要 756 个市场历史交易日。默认值 0 表示使用声明值。历史较短的运行必须调低预热期，否则没有序列能通过预热，所有区块都会为空。
#
# `SEED` 固定本笔记本中唯一的随机步骤：第 2 节 Wasserstein 聚类的初始化。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"
MAX_FOLDS = 0
MAX_SYMBOLS = 0
XS_MIN_STOCKS = 50
GARCH_MIN_OBS = 0
REGIME_MIN_OBS = 0
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 估计计划、折设计、留出期边界和主标签都来自 `config/setup.yaml`。第 7 节的边界由标签预测周期决定：对未来一个交易日收益计算的 IC 序列，其 Newey-West 滞后阶数必须根据该周期确定；可用于评分的验证窗口则在留出期开始前一个交易日结束，而不延伸到留出期日期。
#
# 预测周期以交易日表示，缓冲区以日历天表示，因为划分器以这种形式接收它们。一天的缓冲区表示走步设计在某折最后一个训练交易日与其开始评分的第一个交易日之间留出的间隔，从而确保验证窗口开始时，最后一个训练决策的结果已经可知。
#
# 每个模型的计划由两个数值组成：首次估计前需要多少历史数据，以及一次估计在被下次估计替换前适用多少个交易日。二者都预先声明而不搜索；第 4b 节会衡量该频率带来的效果。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
LABEL_BUFFER = SETUP["labels"]["buffer"]
HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
END_DATE = str(SETUP["evaluation"]["holdout_end"])
CALENDAR = SETUP["evaluation"]["calendar"]

_REGIME = SETUP["model_based"]["regime"]
_GARCH = SETUP["model_based"]["garch"]
N_CLUSTERS = int(_REGIME["n_clusters"])
WASSERSTEIN_WINDOW = int(_REGIME["window"])
WASSERSTEIN_OVERLAP = int(_REGIME["overlap"])
REGIME_BURNIN = REGIME_MIN_OBS or int(_REGIME["burnin"])
REGIME_REFIT_EVERY = int(_REGIME["refit_every"])
GARCH_BURNIN = GARCH_MIN_OBS or int(_GARCH["burnin"])
GARCH_REFIT_EVERY = int(_GARCH["refit_every"])

print(
    f"Regime model: {N_CLUSTERS} states clustered from {WASSERSTEIN_WINDOW}-session windows "
    f"overlapping by {WASSERSTEIN_OVERLAP}, after a {REGIME_BURNIN}-session burn-in and "
    f"re-estimated every {REGIME_REFIT_EVERY} sessions."
)
print(
    f"Volatility model: one GARCH(1,1) per stock after a {GARCH_BURNIN}-session burn-in, "
    f"re-estimated every {GARCH_REFIT_EVERY} sessions."
)
print(
    f"Section 7 scores against {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} "
    f"session(s), so its Newey-West lag is set from {LABEL_HORIZON}."
)
print(
    f"The walk-forward design leaves {LABEL_BUFFER} between a fold's last training session "
    "and the first session it is scored on."
)
print(
    f"Everything from {HOLDOUT_START} to {END_DATE} is held out: no parameter here is "
    "estimated from it, and no number here is measured on it."
)
print(
    f"A stock is eligible on a date when its printed close is above ${MIN_PRICE:.0f} and its "
    f"dollar volume has averaged above ${MIN_ADV_USD:,} over the previous {ADV_WINDOW} "
    "sessions - the screen 02_labels and 03_financial_features apply."
)

# %% [markdown]
# <a id="why-this-panel-is-given-regime-and-volatility-features"></a>
#
# ## 为什么要为该面板构造市场状态和波动率特征
#
# 本案例研究构建的策略对股票进行横截面排序，并做多排名靠前的股票、做空排名靠后的股票。这样的排序可能在很长一段时间持续获利，却又在几周内吐回数年的收益；这种回吐常发生在市场下跌后急剧反弹时。Daniel 和 Moskowitz（2016）将其称为动量崩盘，并指出它们集中在波动率高、市场反弹的时期。只观察每只股票自身价格历史的模型无法将这些时期与其他时期区分开。
#
# 因此，下方拟合的三种变换分别提供了逐股票价格特征无法提供的信息：
#
# - **整个横截面当前所处的位置。** 第 2 节的 Wasserstein 聚类将市场整体收益的最近一个月与训练窗口中学习出的两个参考月份比较，并报告匹配程度。更有用的输出是*距离*而非状态，因为市场发生崩盘时可能正处于不同状态的过渡阶段。
# - **每只股票当前的波动程度。** 第 4 节的 GARCH 拟合为每只股票提供条件波动率，并让它响应自身近期价格变动；动量崩盘研究所依据的正是这一指标。
# - **仍可作为回归变量使用的价格水平。** 第 3 节的分数阶差分保留价格水平携带的信息，而普通收益会将这些信息全部丢弃。
#
# 这三种变换都不是交易规则，而是后续模型可以据以作条件判断的输入。使用它们能否带来改进，要由 `05_evaluation` 和各模型笔记本检验，而不是由本节回答。

# %% [markdown]
# <a id="1-load-the-panel-and-screen-it"></a>
#
# ## 1. 加载面板并筛选股票
#
# 本节会重建 [`02_labels`](02_labels.ipynb) 和 [`03_financial_features`](03_financial_features.ipynb) 使用的两项筛选；三阶段都使用相同的常量和数据列，因此采用同一个股票池。
#
# **先给交易日编号。** 档案中包含交易所未开市日期上的少数零散报价。交易所未开市的日期不能用于建仓，而 `get_sessions` 可以识别这些日期：日期若映射到自身，就是一个交易日；零散报价则映射到相邻交易日。删除零散报价并为剩余日期编号后，两个行号之间的差就表示相隔的交易日数，而非行数。本页所有窗口都需要这个计数器——方差递推、分数阶差分卷积和成交额滚动均值都会按顺序读取输入，并将相邻元素视为连续交易日。
#
# **然后应用资格条件**，共有三项：实际收盘价高于 \\$5；`close * volume` 在过去一个月的均值高于 \\$1M；该月必须是连续的交易日区段，而不是股票碰巧有的任意 21 行。前两项读取当天行情记录中的值，因此不依赖尚未发生的公司行动；[`02_labels`](02_labels.ipynb) 的 B 节说明了为什么这两项都不能使用复权收盘价。第三项防止股票停牌后凭停牌前的成交量通过筛选。
#
# **只对输出应用资格筛选，不用于变换的输入。** 筛选后的数据框中，逐股票移位和滚动窗口会按*符合条件的*行计数，而不是交易日；若股票跌破阈值后又恢复，窗口便会跨过整段退出期。因此，所有变换都在完整交易日面板上计算；只有输出行是否保留才由资格条件决定。
#
# 下方读取面板的摘要，按与 [`02_labels`](02_labels.ipynb) 记录相同的五列计算。两个阶段只有读取同一份下载数据，筛选出的股票池才一致；在此打印摘要后即可核验：它必须与标签文件旁置摘要记录的面板摘要一致，这样断言比较的是两个文件，而不是将当前结果与另一文件的过期副本比较。

# %%
# 本笔记本只读取六列，并使用 `lazy=True` 让列投影下推至 Parquet 扫描阶段，而不是先读取整个数据框。档案共有 14 列、1,450 万行；此处未列出的八列——未复权开盘价、最高价、最低价及其复权对应列、分红和拆股比例——本页均不会读取。若先急切加载再筛选，仍会物化全部八列：内存占用从 0.53 GB 增至 1.40 GB，峰值从 1.66 GB 升至 2.88 GB；数据测于 2026-09-10。
#
# 下方摘要使得这项断言有据可依，而非仅仅基于可能性。`value_digest` 只对传入的列计算哈希；传入的五列都包含在上述六列中。2026-09-10 分别采用两种加载方式时都得到 81db7d7920165013，与 `02_labels` 记录在标签文件旁的摘要一致。
READ_COLS = ["symbol", "timestamp", "close", "volume", "adj_close", "adj_volume"]

raw_df = (
    load_us_equities(start_date=START_DATE, end_date=END_DATE, lazy=True)
    .select(READ_COLS)
    .collect()
)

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

# %%
# 交易日计数器与 02_labels 和 03_financial_features 完全采用相同的构造方式。
_dates = raw_df.select("timestamp").unique().sort("timestamp")
_settling_session = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(_dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
_sessions = (
    _dates.filter(_settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)
_archive_rows = raw_df.height
raw_df = (
    raw_df.join(_sessions, on="timestamp", how="inner")
    .with_columns(contiguous_run("session", "symbol").alias("_run"))
    .sort(["symbol", "timestamp"])
)
print(
    f"{_sessions.height:,} of {_dates.height:,} dates in the archive are {CALENDAR} sessions; "
    f"the other {_dates.height - _sessions.height} carry stray prints and take "
    f"{_archive_rows - raw_df.height:,} rows with them"
)

# 档案缺少一个交易所曾开市的日期：`2017-11-08`，星期三。缺失发生在上游，原始档案中没有该日行，因此本案例研究的任何阶段都不会删掉它。在整个档案覆盖的 1962-01-02 至 2018-03-27 期间，这是 14,156 个 NYSE 交易日中唯一缺失的一天。此处将其列为已知缺口，使它被明确放行；若再缺少一天，则会报错。
#
# 上方筛选只找出了档案中交易所未开市却仍有报价记录的日期。另一种缺失是交易所确实开市、档案却没有任何报价行：没有行可触发检查，不会抛错，查询照常完成，而当天的数据就这样消失了。直到两个无关指标的计数相差 1，这个缺口才被发现。
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_declared = assert_sessions_complete(
    _sessions["timestamp"].to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="04_model_based_features session index",
)
print(
    f"Every {CALENDAR} session between {_sessions['timestamp'].min()} and "
    f"{_sessions['timestamp'].max()} is in the archive except {_declared}, which is declared "
    "above"
)

# %%
# 与 `03_financial_features` 一样，收益只在单只股票的连续交易日区段内计算：若前一行不是前一交易日——可能是缺少报价，也可能是交易所将代码重新分配给另一家公司——就不计算单日收益；否则，下方横截面中位数和方差模型都会将跨数月的价格变动当作单日变动。
raw_df = raw_df.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol", "_run") - 1).alias(
        "returns"
    ),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
)
raw_df = raw_df.with_columns(
    pl.col("dollar_volume").rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    (pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1)
    .over("symbol")
    .alias("adv_covered"),
)

ELIGIBLE = pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)
df = raw_df.filter(ELIGIBLE)

print(
    f"{len(raw_df):,} session rows on {raw_df['symbol'].n_unique():,} symbols, "
    f"{raw_df['timestamp'].min()} to {raw_df['timestamp'].max()}"
)
print(
    f"{len(df):,} of them on {df['symbol'].n_unique():,} symbols pass all three conditions and "
    "are eligible to be emitted"
)

# %% [markdown]
# 以上两个总数覆盖 28 年，而下方各变换实际处理的是面板在单个交易日上的切片。图中按时间展示这些切片：每个交易日有多少只股票符合条件，并将筛选使用的两个阈值画在图上。
#
# 在拟合任何模型之前值得先看这张图，因为本页有两项决策取决于该数量。第 2 节的聚类会计算切片的中位数，并跳过少于 `XS_MIN_STOCKS` 只股票的日期；阈值线相对于曲线的位置可以显示该阈值是否会起作用。股票数量在样本大部分时期持续增长，之后才下降，因此两个长度相同的交易日窗口所包含的股票数并不相同。

# %%
_coverage = df.group_by("timestamp").len().sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(
    _coverage["timestamp"],
    _coverage["len"],
    color=COLORS["blue"],
    lw=0.8,
    label="eligible on the session",
)
ax.axhline(
    XS_MIN_STOCKS,
    color=COLORS["neutral"],
    ls=":",
    lw=1.0,
    label=f"{XS_MIN_STOCKS}: below this a date is not summarized",
)
ax.set_ylim(0, None)
ax.set_xlabel("Date")
ax.set_ylabel("Eligible stocks")
ax.legend(frameon=False, fontsize=7, loc="upper left")
add_message_title(
    ax,
    "The panel these transforms fit on grows for two decades, then turns down",
    subtitle="Stocks passing the price and dollar-volume screen on each session",
)
show_with_alt(
    fig,
    "A single line counts the stocks eligible on each session across the sample. It climbs "
    "for about two decades, drops sharply in the 2008 crisis, recovers to its highest point "
    "and then declines over the final years. One flat reference line sits far below it, "
    "marking the count below which a date is not summarized; the eligible-stock line stays "
    "above it throughout.",
)

# %% [markdown]
# <a id="1b-what-bounds-an-estimate-and-what-selects-a-row"></a>
#
# ## 1b. 什么约束参数估计，什么选择数据行
#
# **估计计划约束参数估计。** 下方每个模型都会先使用一段历史作为预热期，在即将处理的区块开始前用全部历史拟合，再为该区块输出数值，并在下一区块开始前用截至当时的全部数据重新估计。序列中任何日期都不会用于拟合描述该日期的模型，而不是只在某个窗口结束后才遵守这一约束。超过 `holdout_start` 后不再重新估计：开发期内的最后一组参数会沿用至后续时段，因为即使递推过程看起来具有因果性，在留出期内重新拟合的系数仍是根据留出期估计的参数。
#
# **折选择数据行。** 此处解析走步式折，因为第 7 节会在各折的验证交易日上评估每一列，而且下方图表值得在拟合前查看。折不参与任何拟合，也不是产物的键：无论之后哪个折读取它，每个股票-日期都只有一个值。
#
# **通过与模型阶段相同的调用，从标签文件解析折。** 走步式划分器会根据传入数据框的行，从留出期边界向前计数；每个验证窗口的结束位置则由所预测标签的周期决定。这两项都由标签文件决定，而非价格面板；`modeling_fold_boundaries` 会读取标签文件自身的日期索引、配置的缓冲区和预测周期。连接数据后，另一侧的 `load_modeling_dataset` 也会调用它，因此本笔记本评分所用的交易日与模型验证所用的交易日完全一致，而不是另建一套数值碰巧相同的划分。
#
# **窗口两端均包含在内**：`train_end` 是该折最后一个训练交易日；`val_end` 是该折最后一个评分交易日。

# %%
holdout_start = date.fromisoformat(HOLDOUT_START)
holdout_end = date.fromisoformat(END_DATE)

# 折所用的交易日历直接取自标签文件。
SESSIONS = sorted(
    pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")["timestamp"]
    .unique()
    .to_list()
)

# 按评分交易日排序，因此下方输出按时间顺序展示。后续 `MAX_FOLDS` 限制会明确列出保留的折编号，而不是从排序结果中简单截取前几行；仅有数量无法说明具体保留了哪些窗口。
folds = sorted(
    (
        {
            "fold": split["fold"],
            "train_start": split["train_start"],
            "train_end": split["train_end"],
            "test_start": split["val_start"],
            "test_end": split["val_end"],
        }
        for split in modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
    ),
    key=lambda f: f["test_start"],
)
if MAX_FOLDS > 0:
    folds = select_folds(folds, range(MAX_FOLDS))

print(f"{len(folds)} cross-validation folds, which select rows and bound no estimate:")
for f in folds:
    print(
        f"  Fold {f['fold']}: trained on {f['train_start']} to {f['train_end']}, "
        f"scored on {f['test_start']} to {f['test_end']}"
    )

# 第 7 节依赖的唯一条件，以断言检查而非文字说明：若验证窗口越过边界，它仍会被评分并输出表格。
for f in folds:
    assert f["train_end"] < f["test_start"], f"fold {f['fold']} trains into its own validation"
    assert f["test_end"] < holdout_start, (
        f"fold {f['fold']} is scored through {f['test_end']}, past the holdout opening "
        f"{holdout_start}"
    )
print(f"  every validation window closes before {holdout_start}")


# %%
def in_validation_windows(column: str = "timestamp") -> pl.Expr:
    """判断当前交易日是否落在任一交叉验证折的验证窗口内。"""
    spans = [
        (pl.col(column) >= pl.lit(f["test_start"]).cast(pl.Date))
        & (pl.col(column) <= pl.lit(f["test_end"]).cast(pl.Date))
        for f in folds
    ]
    expr = spans[0]
    for span in spans[1:]:
        expr = expr | span
    return expr


# %% [markdown]
# 图中每一行代表一个折：实心条表示训练区间，空心条表示评分区间，虚线表示留出期开始日期。各窗口每次向前回退一年，且没有空心条越过虚线，因此第 7 节对所有列的评分都使用开发期交易日。
#
# 图中没有估计窗口，因为折并不包含估计窗口。第 4b 节展示的是约束参数估计的计划。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for row, f in enumerate(folds):
    tr0, tr1 = f["train_start"], f["train_end"]
    te0, te1 = f["test_start"], f["test_end"]
    ax.barh(row, (tr1 - tr0).days, left=tr0, height=0.62, color=COLORS["blue"], alpha=0.85)
    ax.barh(
        row,
        (te1 - te0).days,
        left=te0,
        height=0.62,
        facecolor="none",
        edgecolor=COLORS["neutral"],
        linewidth=1.2,
    )
ax.axvline(holdout_start, color=COLORS["copper"], ls="--", lw=1.4)
ax.set_yticks(range(len(folds)))
ax.set_yticklabels([str(f["fold"]) for f in folds], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Date")
ax.set_ylabel("Fold")
add_message_title(
    ax,
    "Every session a column is scored on lies before the date the holdout opens",
    subtitle="Filled: the fold's training span. Outlined: the span it is scored on",
)
show_with_alt(
    fig,
    "One horizontal row per cross-validation fold. Each row is a long filled bar for the "
    "window the fold trains on, followed by a short outlined bar for the window it is scored "
    "on. The pairs step later in time down the rows. A dashed vertical line marks the date "
    "the holdout opens, and no bar of either kind crosses it.",
)

# %% [markdown]
# <a id="2-wasserstein-regime-distance"></a>
#
# ## 2. Wasserstein 市场状态距离
#
# 每个交易日都会计算当日所有合格股票收益的中位数。这个数值描述整个横截面中心如何移动，也是本节后续计算所使用的时间序列。
#
# 该方法将最近一个月的市场整体收益与训练窗口中学习出的参考月份比较，因此需要衡量两个区间之间的距离。两个收益月份都是由 21 个数构成的集合，自然的比较方式不是按日期逐一对齐——同一月份重新排序后仍表示同一个市场——而是比较两个分布。**Wasserstein 距离**正是衡量这一点：分别将两个集合排序，按顺序配对，再计算每一对之间所需移动的距离并取平均。它回答的是：“要把一个月变成另一个月，需要移动多少收益、移动多远？”
#
# 有了距离后，就可以应用普通 k-means。**k-means** 会反复将每个窗口分配给最近的 $k$ 个参考窗口之一，再把每个参考窗口更新为所分配窗口的中心，直至参考值不再移动。这些参考值称为**质心**。当 $k=2$ 时，两个质心会把平静、温和上涨的月份与下跌且动荡的月份区分开来。两个状态是表达这一差异所需的最粗划分，也正是动量崩盘研究所采用的划分。
#
# 质心按估计计划重新估计：先拟合截至某个边界的市场历史，在之后一个季度的窗口评分期间保持不变，再用截至下一边界的全部数据重新拟合。因为聚类序列是市场整体序列，所以同一交易日每只股票得到的值都相同。
#
# 整个估计器——提升、距离、重心和围绕它们的 k-means——分别由 `lift_stream`、`wasserstein_distance_1d`、`wasserstein_barycenter_1d` 和 `fit_wasserstein_kmeans` 在 `case_studies/utils/temporal.py` 中实现；该文件还包含其他案例研究使用的 HMM 辅助函数。本笔记本按下方计划组合这些函数。[`09_model_based_features/12_wasserstein_regimes`](../../09_model_based_features/12_wasserstein_regimes.ipynb) 则从零构造同样的四个对象，供希望了解算法而非直接调用的读者参考。


# %% [markdown]
# <a id="the-series-the-clustering-reads"></a>
#
# ### 聚类使用的序列
#
# 每个交易日计算当日有交易的合格股票收益中位数。横截面少于 `XS_MIN_STOCKS` 只股票的日期会直接删除，而不作汇总，因为少数股票的中位数描述的是这些股票，而非市场。

# %%
xs_stats = (
    df.filter(pl.col("returns").is_not_null())
    .group_by("timestamp")
    .agg(
        pl.col("returns").median().alias("xs_median_ret"),
        pl.col("returns").count().alias("n_stocks"),
    )
    .sort("timestamp")
    .filter(pl.col("n_stocks") >= XS_MIN_STOCKS)
)

market_ret = xs_stats["xs_median_ret"].to_numpy()
dates = xs_stats["timestamp"].to_list()

print(
    f"{len(xs_stats):,} dates carry a cross-section of at least {XS_MIN_STOCKS} eligible "
    f"stocks and are summarized; the median date carries "
    f"{int(xs_stats['n_stocks'].median()):,}"
)

# %% [markdown]
# <a id="fitting-the-centroids-on-the-schedule"></a>
#
# ### 按计划拟合质心
#
# 聚类沿市场序列进行一次完整走步。首次拟合前先经过 `REGIME_BURNIN` 个交易日；随后用拟合得到的质心对接下来的 `REGIME_REFIT_EVERY` 个交易日评分，再用截至下一数据区块开始前的全部历史重新估计。因此，每个窗口比较所用的参考值，都是在窗口开始前已结束的交易日上学习得到的；这一约束适用于每个交易日，而非仅限于折内数据。
#
# 每个日期输出所属簇、到较近和较远质心的距离、二者之比，以及该窗口收益最高和最低的日期相对于匹配质心的偏离程度。
#
# k-means 的类别标签本身没有固定含义——算法将哪种状态标为 0 取决于初始化——因此每次拟合后都会按均值重新排序，让状态 0 始终代表收益较低的一类。否则，同一种市场状态在重新拟合前后可能被下游模型读作不同编号。


# %%
def fit_regime_centroids(train: FloatArray) -> FloatArray:
    """将训练前缀聚类为 `N_CLUSTERS` 个参考窗口，并按均值从低到高排序。"""
    lifted = lift_stream(train[:, 0], WASSERSTEIN_WINDOW, WASSERSTEIN_OVERLAP)
    _, centroids = fit_wasserstein_kmeans(
        lifted.sorted_segments, n_clusters=N_CLUSTERS, random_state=SEED
    )
    return centroids[np.argsort([c.mean() for c in centroids])]


def assign_regime_features(centroids: FloatArray, prefix: FloatArray) -> FloatArray:
    """使用拟合出的质心为前缀中的每个交易日评分。

    每个输入行都对应一行输出，以便走步过程保留所需区块。每个交易日都根据严格早于它的 `WASSERSTEIN_WINDOW` 个交易日进行评分；因此，前 `WASSERSTEIN_WINDOW` 行没有取值，因为它们之前不存在完整窗口。
    """
    series = prefix[:, 0]
    out = np.full((len(series), 5), np.nan, dtype=float)
    if len(series) <= WASSERSTEIN_WINDOW:
        return out

# 对每个不早于窗口长度的 t，取截至 t-1、起于 t-WASSERSTEIN_WINDOW 的窗口。先排序，因为下方距离比较的是分布，而非日期：同一个月即使顺序不同，仍代表同一个市场。
    windows = np.sort(
        np.lib.stride_tricks.sliding_window_view(series[:-1], WASSERSTEIN_WINDOW), axis=1
    )
    distances = np.stack(
        [wasserstein_distance_1d(windows, centroids[k][None, :]) for k in range(len(centroids))],
        axis=1,
    )
    cluster = distances.argmin(axis=1)
    nearest = centroids[cluster]
    min_dist = distances.min(axis=1)
    max_dist = distances.max(axis=1)
    tail_div = np.abs(windows[:, -5:] - nearest[:, -5:]).mean(axis=1) - np.abs(
        windows[:, :5] - nearest[:, :5]
    ).mean(axis=1)

    out[WASSERSTEIN_WINDOW:] = np.column_stack(
        [cluster, min_dist, max_dist, min_dist / (max_dist + 1e-10), tail_div]
    )
    return out


# %% [markdown]
# 对整个市场序列只执行一次走步。`freeze_after` 是开发期交易日数量：超过该边界后，重复使用留出期前拟合出的最后一组质心，不再重新估计，因此聚类不会读取任何留出期交易日。预热期必须足够长，以便至少提供 k-means 所需数量的窗口；代码会对这一条件作断言，而非直接假定。若运行时间过短而不满足条件，算法仍会返回仅由两个窗口拟合出的质心，却不会报告这一问题。

# %%
REGIME_COLS = [
    "wass_cluster",
    "wass_dist_min",
    "wass_dist_max",
    "wass_dist_ratio",
    "wass_tail_div",
]

_step = WASSERSTEIN_WINDOW - WASSERSTEIN_OVERLAP
_min_windows = 2 * N_CLUSTERS - 1
assert WASSERSTEIN_WINDOW + _min_windows * _step <= REGIME_BURNIN, (
    f"a {REGIME_BURNIN}-session burn-in lifts into "
    f"{max(0, (REGIME_BURNIN - WASSERSTEIN_WINDOW) // _step + 1)} windows, fewer than the "
    f"{_min_windows + 1} k-means needs to separate {N_CLUSTERS} centroids"
)

regime_fits: list[dict] = []


def _fit_and_record(train: FloatArray) -> FloatArray:
    centroids = fit_regime_centroids(train)
    regime_fits.append(
        {
            "fit_end_session": dates[len(train) - 1],
            "n_fit": len(train),
            "stress_centroid_mean": float(centroids[0].mean()),
            "normal_centroid_mean": float(centroids[-1].mean()),
            "centroid_separation": float(np.abs(centroids[-1] - centroids[0]).mean()),
        }
    )
    return centroids


regime_freeze_after = int(sum(1 for d in dates if d < holdout_start))
regime_values = walk_forward_feature(
    market_ret.reshape(-1, 1),
    timestamps=dates,
    burnin=REGIME_BURNIN,
    refit_every=REGIME_REFIT_EVERY,
    fit=_fit_and_record,
    apply=assign_regime_features,
    n_features=len(REGIME_COLS),
    freeze_after=regime_freeze_after,
)

wass_df = (
    pl.DataFrame(
        {
            "timestamp": dates,
            **{col: regime_values[:, i] for i, col in enumerate(REGIME_COLS)},
        }
    )
# `walk_forward_feature` 会用 `np.nan` 标记预热行，而 Polars 会将它保留为浮点数，不会当作 null：若不转换，预热行就会通过下方的删除步骤，使一列长达三年都没有取值、但产物中空值计数仍显示为零。
    .with_columns(pl.col(col).fill_nan(None) for col in REGIME_COLS)
    .drop_nulls(subset=REGIME_COLS)
    .with_columns(pl.col("wass_cluster").cast(pl.Int64))
)
regime_fit_df = pl.DataFrame(regime_fits)

print(
    f"{len(regime_fits)} clusterings over {len(dates):,} sessions, the last fitted on "
    f"sessions through {regime_fit_df['fit_end_session'].max()}; "
    f"{wass_df.height:,} sessions carry a regime value, from {wass_df['timestamp'].min()}"
)
_cluster_counts = wass_df.group_by("wass_cluster").len().sort("wass_cluster")
for row in _cluster_counts.iter_rows(named=True):
    state = "lower-return" if row["wass_cluster"] == 0 else "higher-return"
    print(f"  state {row['wass_cluster']} ({state}): {row['len']:,}")

# 计划本身就是来源记录，因此要与实际计划核对，而不是只对照文字说明。每次拟合都只使用在输出区块之前结束的历史前缀，且没有一次拟合读取留出期交易日。
_scheduled = refit_boundaries(len(dates), REGIME_BURNIN, REGIME_REFIT_EVERY)
_estimated = [pair for pair in _scheduled if pair[0] <= regime_freeze_after]
assert len(regime_fits) == len(_estimated), (
    f"{len(regime_fits)} clusterings against a schedule of {len(_estimated)}"
)
assert regime_fit_df["fit_end_session"].max() < holdout_start, (
    f"a clustering read sessions through {regime_fit_df['fit_end_session'].max()}, inside "
    f"the holdout opening {holdout_start}"
)
print(
    f"  every fit ended before {holdout_start}; the {len(_scheduled) - len(_estimated)} "
    "blocks past it reuse the last development estimate"
)

# %% [markdown]
# <a id="what-the-clustering-inferred-on-the-sessions-a-model-is-scored-over"></a>
#
# ### 在模型评分日期上看到的聚类结果
#
# 图中展示特征实际输出的数值，且只覆盖各折的验证日期。每个值都由在其评分窗口开始前拟合的质心产生，因此图上呈现的是约一百次不同拟合所形成的样本外分配序列，而非一次拟合对全样本的回看。
#
# 折线是聚类所用的滚动窗口内的横截面收益中位数；下方面板显示被分配给低收益质心的交易日月度占比。拟合过程并没有要求这些日期必须对应市场承压状态。
#
# **下方面板的信息弱于上方输出，原因需要说明。** 状态 0 是在*该次拟合所读取的历史中*均值较低的那个质心。此规则解决了 k-means 在单次拟合中标签编号任意的问题，但不能让不同拟合中的同一编号含义保持不变：基于 2008 年下跌期间拟合的聚类，与十年后估计的聚类，其低收益质心位于不同位置。尽管如此，分配结果仍落在读者预期的位置：2008 年和 2002 年几乎所有交易日都被归入低状态，而 1995 年不到十分之一。`wass_dist_ratio` 没有可比性问题，因为其距离比值是相对于产生它的拟合计算的。不过它回答的是另一个问题：窗口与最近质心的匹配有多确定，却不指出最近的是哪个质心，因此，恰好处于平静状态和恰好处于压力状态的窗口都会令该比值趋近于零。若模型需要状态方向，仍必须读取聚类分配结果。
#
# 分配结果按月汇总为占比，而不是绘制每日色带。若把 16 年的每日标记画到图上，每个交易日只占一个像素的一小部分，孤立日期会消失，使读者误以为该状态不再出现。

# %%
_val_regime = wass_df.filter(in_validation_windows()).sort("timestamp")
_val_ret = xs_stats.join(_val_regime.select("timestamp", "wass_cluster"), on="timestamp").sort(
    "timestamp"
)
_smoothed = _val_ret.select(
    "timestamp",
    pl.col("xs_median_ret").rolling_mean(WASSERSTEIN_WINDOW).alias("trailing"),
    "wass_cluster",
).drop_nulls()

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["single"],
    sharex=True,
    height_ratios=[3, 1],
    gridspec_kw={"hspace": 0.22},
)
ax1.plot(_smoothed["timestamp"], _smoothed["trailing"], color=COLORS["blue"], lw=0.8)
ax1.axhline(0, color=COLORS["neutral"], lw=0.7)
ax1.set_ylabel("Trailing median return", fontsize=8)
ax1.locator_params(axis="y", nbins=4)
_monthly = (
    _smoothed.with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg((pl.col("wass_cluster") == 0).mean().alias("share"))
    .sort("month")
)
ax2.fill_between(_monthly["month"], 0, _monthly["share"], color=COLORS["copper"], lw=0, step="mid")
ax2.set_ylim(0, 1)
ax2.set_yticks([0, 1])
ax2.set_ylabel("Share in the\nlower state", fontsize=7)
ax2.set_xlabel("Date")
add_message_title(
    ax1,
    "The lower-return state fills the years the market was falling",
    subtitle="Scored sessions only. Below: monthly share assigned to that state",
)
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis over the scored sessions. The upper panel is a "
    "noisy trailing median return oscillating around zero, with its largest excursions in "
    "2008 and 2009. The lower panel is a filled area of the monthly share of sessions "
    "assigned to the lower-return state. It swings between the top and the bottom of the "
    "panel rather than trending: it is near the ceiling through 2000 to 2003 and again "
    "across 2008 and 2009, and close to the floor in the middle of the 1990s and again from "
    "2012 to 2014.",
)

_shaded = _smoothed.filter(pl.col("wass_cluster") == 0)
_runs = _smoothed.with_columns(
    (pl.col("wass_cluster").diff().fill_null(1) != 0).cum_sum().alias("run")
)
_run_lengths = _runs.filter(pl.col("wass_cluster") == 0).group_by("run").len()["len"]
print(
    f"scored sessions {_smoothed.height:,}, assigned to the lower-return state "
    f"{_shaded.height:,} ({_shaded.height / _smoothed.height:.0%}); mean trailing return "
    f"{_shaded['trailing'].mean():+.5f} in that state against "
    f"{_smoothed.filter(pl.col('wass_cluster') == 1)['trailing'].mean():+.5f} in the other"
)
print(
    f"  {_run_lengths.len():,} runs, median {_run_lengths.median():.0f} sessions and longest "
    f"{_run_lengths.max():,}; first assigned {_shaded['timestamp'].min()}, last "
    f"{_shaded['timestamp'].max()}, and the scored span runs to "
    f"{_smoothed['timestamp'].max()}"
)

# %% [markdown]
# `wass_dist_ratio` 是聚类输出的第二项指标：到较近质心的距离除以到较远质心的距离。窗口完全落在某个状态内部时，该值趋近于零；到两个质心距离相等时，该值趋近于一。因此，该特征表达的是匹配有多*确定*，而非选中了哪个状态。动量模型需要这一信息，因为动量崩盘发生在状态转换时，而非任一状态内部。
#
# 有必要明确说明只对中位数进行聚类的代价：该方法读取的是横截面中心的变化；若市场中心保持不变、只有尾部变宽，它就会认为市场没有变化。要识别这种情况，需要对分位数向量而非单个标量进行聚类；这是另一种变换，而不是对当前方法调参。

# %% [markdown]
# <a id="3-fractional-differencing"></a>
#
# ## 3. 分数阶差分
#
# 对数价格不平稳，对数收益则丢失价格水平包含的全部信息。分数阶差分（Hosking，1981；Lopez de Prado，2018）使用非整数阶 $d$ 作差，在二者之间调节：$d=0$ 对应价格水平，$d=1$ 对应一阶差分，中间取值则用部分记忆换取一定平稳性。`FFD_D` 是本笔记本采用的股票类别默认值。
#
# **此处实测默认值，而非直接引用。** 下方单元会对股票样本运行整个 `FFD_D_GRID` 网格，并逐阶报告两项指标：差分序列与原始对数价格之间的相关性（衡量保留了多少价格水平记忆），以及抽样股票中 ADF 检验拒绝单位根的比例。这两项正是该选择所权衡的量，必须实际运行才能知道。
#
# **这里不估计参数，因此无需设置重估计划。** FFD 权重由 $d$ 和截断阈值通过闭式公式确定，因此该变换没有估计窗口，而是在每只股票的完整序列上计算一次。它由此前后各节形成有用对照：本阶段关注的风险是*估计*，而非变换；不含待估参数的变换也就没有估计窗口泄漏。


# %%
def apply_ffd_per_symbol(
    data: pl.DataFrame, d: float = FFD_D, threshold: float = FFD_THRESHOLD
) -> pl.DataFrame:
    """按股票代码逐只对数价格进行分数阶差分。

    返回包含 (symbol, date, ffd_log_price, ffd_log_volume) 的 DataFrame。
    """
    results = []
    # 只对变换实际读取的两列进行分区。`partition_by` 会将传入的数据框复制成每只股票一个数据框；若对调用方的整个面板分区，就会把所有列再复制一份，而且此处传入的是完整面板，而非合格子集。
    by_symbol = (
        data.select(["symbol", "timestamp", "adj_close", "adj_volume"])
        .sort(["symbol", "timestamp"])
        .partition_by("symbol", as_dict=True)
    )

    n_success = 0
    n_fail = 0

    for (sym,) in sorted(by_symbol):
    # 这里弹出分区而不是仅读取它：结果追加后，该分区即可释放；若将所有分区保留到循环结束，构建结果的同时还会在内存中留着整份面板的副本。
        sym_data = by_symbol.pop((sym,))

        if len(sym_data) < 100:
            n_fail += 1
            continue

        log_price = sym_data["adj_close"].log()
    # 将成交量下限设为 1，避免 log(0) = -inf。
        log_vol = sym_data["adj_volume"].clip(lower_bound=1).log()

        try:
            ffd_price = ffdiff(log_price, d=d, threshold=threshold)
            ffd_vol = ffdiff(log_vol, d=d, threshold=threshold)

            sym_result = pl.DataFrame(
                {
                    "symbol": [sym] * len(sym_data),
                    "timestamp": sym_data["timestamp"],
                    "ffd_log_price": ffd_price,
                    "ffd_log_volume": ffd_vol,
                }
            ).drop_nulls()

            if len(sym_result) > 0:
                results.append(sym_result)
                n_success += 1
        except Exception:
            n_fail += 1

    print(f"  FFD: {n_success} symbols succeeded, {n_fail} failed/skipped")
    return pl.concat(results) if results else pl.DataFrame()


# %% [markdown]
# 参数网格在股票样本上运行：纳入所有合格历史足够长的代码，并按固定步长抽样，避免只选中按字母排序最靠前的几百只股票。增广 Dickey-Fuller 检验用于判断序列是否含单位根，这是对“无回归趋势、持续游走”的形式化检验。报告的是抽样股票中拒绝单位根假设的*比例*，因为单只股票的检验结果说明有限，关键是该阶数能否适用于整个面板。

# **该网格在留出期边界处停止，样本选择和日期范围都如此。** 这是为选择参数而进行的测量，因此属于开发期决策，不得读取留出期数据。这也限制了股票抽样范围：若按全样本的历史长度抽样，一只股票 2016 年后的记录就可能决定它是否进入样本。

# %%
_ffd_dev = raw_df.filter(pl.col("timestamp") < holdout_start)
_ffd_symbols = (
    df.filter(pl.col("timestamp") < holdout_start)
    .group_by("symbol")
    .len()
    .filter(pl.col("len") >= 2000)
    .sort("symbol")["symbol"]
    .to_list()
)
_ffd_sample = _ffd_symbols[:: max(1, len(_ffd_symbols) // 120)][:120]
_ffd_panel = _ffd_dev.filter(pl.col("symbol").is_in(_ffd_sample)).sort(["symbol", "timestamp"])
_ffd_by_symbol = _ffd_panel.partition_by("symbol", as_dict=True)

grid_rows = []
for d in FFD_D_GRID:
    corrs, rejects = [], []
    for key in sorted(_ffd_by_symbol):
        _lp = _ffd_by_symbol[key]["adj_close"].log().drop_nulls()
        if len(_lp) < 500:
            continue
        _fd = ffdiff(_lp, d=d, threshold=FFD_THRESHOLD)
        _pair = pl.DataFrame({"level": _lp, "ffd": _fd}).drop_nulls()
        if _pair.height < 500 or _pair["ffd"].std() == 0:
            continue
        corrs.append(abs(float(np.corrcoef(_pair["level"], _pair["ffd"])[0, 1])))
        rejects.append(adfuller(_pair["ffd"].to_numpy(), autolag="AIC")[1] < FDR_ALPHA)
    grid_rows.append(
        {
            "d": d,
            "memory": float(np.mean(corrs)),
            "stationary_share": float(np.mean(rejects)),
            "n_symbols": len(corrs),
        }
    )

ffd_grid = pl.DataFrame(grid_rows)
# 参数网格搜索已经完成；`_ffd_dev` 是留出期之前的面板，覆盖档案中大部分数据，也是本页中体积最大的、下方不再读取的对象。笔记本内核关闭之前，变量都会保持引用；若不在此释放，它会在波动率拟合创建子进程时仍驻留内存，并被每个工作进程继承：在完整面板上测于 2026-09-10，父进程在派生时占用的 3.56 GB 中有 0.95 GB 来自该对象。
del _ffd_dev, _ffd_panel, _ffd_by_symbol

print(
    f"{len(FFD_D_GRID)} differencing orders, each measured on the same "
    f"{ffd_grid['n_symbols'].max()} sampled stocks, on bars before {holdout_start}"
)
display(ffd_grid)

# %% [markdown]
# 两条曲线在某处相交，而交点所在位置就是选择分数阶数的核心依据。随着 $d$ 增大，保留的记忆减少，通过平稳性检验的股票比例增加；一阶差分位于最右端，序列平稳，却不再保留价格水平的任何记忆。

# %%
_chosen = ffd_grid.filter(pl.col("d") == FFD_D).row(0, named=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(ffd_grid["d"], ffd_grid["memory"], color=COLORS["blue"], marker="o", ms=4, label="memory")
ax.plot(
    ffd_grid["d"],
    ffd_grid["stationary_share"],
    color=COLORS["copper"],
    marker="s",
    ms=4,
    label="share passing ADF",
)
ax.axvline(FFD_D, color=COLORS["neutral"], ls="--", lw=1.2)
ax.set_xlabel("Differencing order $d$")
ax.set_ylabel("Correlation with the log level / share of stocks")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8, loc="center right")
add_message_title(
    ax,
    "A fractional order keeps memory the first difference throws away",
    subtitle="Correlation with the log level, and the share of stocks rejecting a unit root",
)
show_with_alt(
    fig,
    "Two curves against the differencing order on the horizontal axis. One falls "
    "monotonically from one at order zero to near zero at order one, the correlation the "
    "series keeps with its own log level. The other rises from near zero to one and then "
    "runs flat, the share of stocks whose unit root is rejected. A dashed vertical line "
    "marks the order chosen; it stands where the rising curve has just reached its ceiling "
    "and the falling curve still retains a substantial part of its height.",
)

print(
    f"at d={FFD_D}: memory {_chosen['memory']:.3f}, {_chosen['stationary_share']:.1%} of "
    f"{_chosen['n_symbols']} sampled stocks reject a unit root | "
    f"at d={ffd_grid['d'].max()}: memory "
    f"{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['memory'][0]:.3f}, "
    f"{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['stationary_share'][0]:.1%}"
)
print(
    f"  the weight vector at d={FFD_D} truncates at "
    f"{len(get_ffd_weights(FFD_D, threshold=FFD_THRESHOLD))} lags"
)

# %% [markdown]
# <a id="apply-the-transform-to-the-panel"></a>
#
# ### 将变换应用到面板
#
# 按第 1 节所述原因，在每只股票的完整价格序列上计算：权重向前延伸数百个交易日；若使用筛选后的数据框，这些位置会按合格行计数，而非按交易日计数。

# %%
print("Computing fractional differencing features...")
ffd_df = apply_ffd_per_symbol(raw_df)
print(f"FFD features: {len(ffd_df):,} rows, {ffd_df['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="4-garch-conditional-volatility"></a>
#
# ## 4. GARCH 条件波动率
#
# 本阶段的核心就是条件波动率。GARCH 条件波动率不只是股票过去收益的函数，它还取决于参数 $(\mu, \omega, \alpha,
# \beta)$；这些参数通过某个时间窗口上的最大似然拟合得到。若在全样本上拟合一次，所有行的波动率都会包含全样本信息。
#
# 因此，每只股票都沿自己的收益历史独立走步：
#
# 1. 先使用 `GARCH_BURNIN` 个收益作为预热期；这部分不产生特征值，只用于准备首次估计。
# 2. 用下一数据区块开始前的全部收益，通过最大似然拟合 GARCH(1,1)。
# 3. 固定系数向前递推方差，保留该区块本身的行；然后用截至下一区块开始前的全部数据重新估计。
# 4. 到达留出期边界后停止重估，并沿用开发期最后一组系数，确保没有任何系数使用留出期交易日估计。
#
# 历史超过预热期的股票都单独拟合。历史较短的股票则使用市场级拟合结果，即对横截面中位数收益采用相同走步方式拟合，因此每个输出行都有条件波动率。
#
# 所有拟合都使用**完整**的逐股票序列。方差递推会按顺序读取输入并将相邻元素视为连续交易日；若只输入符合条件的行，非合格期间两侧的数据就会被拼接起来，期间的价格跳变也会被当作单日变动。


# %%
# 模型设定取自 `setup.yaml::model_based.garch`，而非在此行重新定义，因此文档所述模型与实际拟合的模型保持一致。
# 下列参数名是 `arch_model` 自身使用的参数名，按原样传入。
GARCH_KW = {
    "mean": str(_GARCH["mean"]),
    "vol": str(_GARCH["vol"]),
    "p": int(_GARCH["p"]),
    "o": int(_GARCH["o"]),
    "q": int(_GARCH["q"]),
    "dist": str(_GARCH["dist"]),
}

# `garch11_conditional_volatility` 实现 GARCH(1,1) 方差递推，并可选包含一个非对称项。若声明了它无法表示的参数，必须在此拒绝，而不能在传给滤波器的过程中静默丢弃；配置声明正是为了防止拟合一种模型、输出列却代表另一种模型。
if GARCH_KW["vol"] != "GARCH" or GARCH_KW["p"] != 1 or GARCH_KW["q"] != 1:
    raise ValueError(
        f"model_based.garch declares vol={GARCH_KW['vol']} p={GARCH_KW['p']} q={GARCH_KW['q']}; "
        "the filter this notebook emits through is GARCH(1,1)"
    )
if GARCH_KW["o"] not in (0, 1):
    raise ValueError(f"model_based.garch declares o={GARCH_KW['o']}; the filter carries 0 or 1")
if GARCH_KW["mean"] not in ("Constant", "Zero"):
    raise ValueError(
        f"model_based.garch declares mean={GARCH_KW['mean']}; the filter subtracts a single "
        "constant, so only Constant and Zero are representable"
    )


def garch_walk(
    payload: tuple[str, FloatArray, int, list],
) -> tuple[str, FloatArray, list[dict]]:
    """每个序列独立执行一次走步式 GARCH：按计划重估、向前滤波，并在留出期冻结。

    输入和输出均为百分比收益对应的年化条件波动率（小数）；预热期和未收敛区块的结果为 ``nan``；每次估计还会生成一条记录，供第 4b 节衡量重新估计造成的变化。
    """
    symbol, returns_pct, freeze_after, sessions = payload
    fits: list[dict] = []

    def fit(X_train: FloatArray) -> dict[str, float]:
        result = arch_model(X_train[:, 0], **GARCH_KW).fit(disp="off", show_warning=False)
        # `arch` 无论优化器是否收敛都会返回结果，只是发出警告；而 `show_warning=False` 会将该警告隐藏。搜索未收敛的参数向量不能算估计结果，因此此处会拒绝它，并由 `on_fit_error="skip"` 将该区块留空；这项代价会反映在第 5 节的覆盖率表中。

        if result.convergence_flag != 0:
            raise RuntimeError(
                f"the variance model did not converge on {symbol}: scipy flag "
                f"{result.convergence_flag}"
            )
        coefficients = {
            # 零均值设定根本不会估计 `mu`，所以参数向量中没有该项可读；滤波器仍会减去均值，此时该值为零。

            "mu": float(result.params["mu"]) if GARCH_KW["mean"] == "Constant" else 0.0,
            "omega": float(result.params["omega"]),
            "alpha": float(result.params["alpha[1]"]),
            # 非对称模型在 `o=1` 时使用杠杆系数；对称模型中该系数为零。系数从实际拟合结果中读取，而不是直接假设，确保配置中声明的 `o` 能影响输出值。

            "gamma": float(result.params["gamma[1]"]) if GARCH_KW["o"] else 0.0,
            "beta": float(result.params["beta[1]"]),
            # 递推初始值由 `arch` 仅根据估计窗口中的残差计算。它必须在此处生成，因为这里只有训练收益可用：`apply` 接收的数组会延伸到当前输出区块的末尾，若从该数组计算初始值，就会读取输出区块自身的交易日。

            "backcast": float(result.model.volatility.backcast(np.asarray(result.resid))),
        }
        fits.append({"symbol": symbol, "fit_end": len(X_train), **coefficients})
        return coefficients

    def apply(coefficients: dict[str, float], X_prefix: FloatArray) -> FloatArray:
        # 使用 `garch11_conditional_volatility`，而不是读取拟合结果对象自身的 `conditional_volatility`；后者正是 `arch_model(...).fix(params)` 返回的内容。`arch` 会根据传入数组重新计算残差、递推初始回溯值和方差界限，而这里的数组延伸到输出区块末尾，因此区块之后的收益一旦到达，已输出的值也会改变。该辅助函数从 `fit` 获取这三项，这时只有更早的收益可用。
        #
        # 递推以百分比收益为输入；返回前换回小数并进行年化。

        sigma = garch11_conditional_volatility(X_prefix[:, 0], **coefficients)
        return sigma * np.sqrt(252) / 100

    values = walk_forward_feature(
        returns_pct.reshape(-1, 1),
        timestamps=sessions,
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        fit=fit,
        apply=apply,
        n_features=1,
        freeze_after=freeze_after,
        # 若某个收益窗口未能收敛，只将该区块设为空值，走步过程继续进行。若因此抛出异常，就会连带丢弃该股票的整条序列。
        on_fit_error="skip",
    )
    return symbol, values[:, 0], fits


# %% [markdown]
# 每只股票的走步彼此独立，因此分配到不同进程。单只股票内部的区块仍按顺序处理——每次重新拟合都要读取此前全部数据——而每次 `arch_model` 拟合都是单线程的，因此在其他位置并行不会加快计算。这里显式指定 fork 上下文，而不使用默认设置，因为 Python 3.14 默认采用 forkserver；它会重新导入父模块，无法访问在 笔记本内核中定义的函数。

# %%
returns_panel = (
    raw_df.select("symbol", "timestamp", "returns")
    .drop_nulls(subset=["returns"])
    .sort(["symbol", "timestamp"])
    .with_columns(ret=pl.col("returns") * 100)
)
symbol_sessions = {
    symbol: group["timestamp"].to_list()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}
symbol_returns = {
    symbol: group["ret"].to_numpy()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}

garch_symbols = sorted(symbol_returns)
if MAX_SYMBOLS > 0:
    # 使用 `top_entities`，而不是按字母顺序取前几只股票：所有加载器的 `apply_max_symbols` 和 05 自身的缩减逻辑都会使用这一规则，因此此处缩减后拟合波动率模型的股票，与缩减后的 05 实际评分股票相同。若改为按字母截取，所有被评分股票都会使用市场级广播值；程序虽能正常运行，衡量的却是另一件事。
    garch_symbols = sorted(top_entities(returns_panel, MAX_SYMBOLS, "symbol"))

payloads, n_too_short = [], 0
for symbol in garch_symbols:
    sessions = symbol_sessions[symbol]
    if len(sessions) <= GARCH_BURNIN:
        n_too_short += 1
        continue
    freeze_after = sum(1 for d in sessions if d < holdout_start)
    payloads.append((symbol, symbol_returns[symbol], freeze_after, sessions))

print(
    f"{len(payloads):,} of {len(garch_symbols):,} stocks carry more than the "
    f"{GARCH_BURNIN}-session burn-in and are fitted; the other {n_too_short:,} take the "
    "market-level volatility"
)
_scheduled_blocks = sum(
    len(refit_boundaries(len(returns), GARCH_BURNIN, GARCH_REFIT_EVERY))
    for _, returns, _, _ in payloads
)
print(f"  {_scheduled_blocks:,} blocks on the schedule", flush=True)

# 使用 `process_cpu_count` 而非 `cpu_count`：前者报告本进程实际获准使用的核心数，因此共享机器上的 CPU 亲和性掩码或 cgroup 配额会相应缩小进程池，而不会被忽略。`cpu_count` 报告的是硬件核心数，会无视当前运行分配到的资源而使用全部核心。

workers = max(1, min(len(payloads), (os.process_cpu_count() or 2) - 1))
print(f"  fitting across {workers} processes", flush=True)

# `payloads` 保存拟合所用的数组和交易日列表，因此其来源数据框到此处已不再需要。该数据框在 fork 之前删除，而非之后：子进程会继承 fork 发生时仍在内存中的对象，本例为 0.32 GB。
del returns_panel

    # fork 出来的子进程通过写时复制共享父进程堆内存，页面在被写入前保持共享。Python 循环垃圾回收器会写入所有受跟踪对象：回收时遍历每个对象并更新头部字段，导致对象所在页面被复制为私有页。因此，即使子进程从未读取父进程数据，也会为每个子进程无谓地复制其中一部分。`freeze` 将已分配的对象转入垃圾回收器不会遍历的永久代。
#
# 这一方法节省的是 *Python 对象堆*，而非数据框：Polars 数据框的值存放在垃圾回收器不跟踪的 Arrow 缓冲区中，因此无论行数多少，上述每个数据框只对应一个受跟踪对象。`symbol_sessions` 是例外，也是此处值得冻结内存的原因：每只股票的列表中有 1,450 万个 `date` 对象。2026-09-10 在包含 23 个子进程、具有这种堆结构的情况下测量：冻结后进程树 PSS 为 0.66 GB；三次未冻结运行则为 0.77–1.06 GB，数值差异也受垃圾回收器触发时机影响。
gc.collect()
gc.freeze()
try:
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        walked = list(pool.map(garch_walk, payloads, chunksize=8))
finally:
    gc.unfreeze()

garch_df = (
    pl.concat(
        [
            pl.DataFrame(
                {
                    "symbol": [symbol] * len(values),
                    "timestamp": symbol_sessions[symbol],
                    "garch_cond_vol": values,
                }
            )
            for symbol, values, _ in walked
        ]
    )
    # 与市场状态列采用相同原因和方式，将 `nan` 转为 null：预热期和未收敛区块标记为 `np.nan`，而 Polars 会将它保留为浮点值而非 null。
    .with_columns(pl.col("garch_cond_vol").fill_nan(None))
    .drop_nulls(subset=["garch_cond_vol"])
)
garch_fits = [record for _, _, fits in walked for record in fits]
garch_params = pl.DataFrame(garch_fits).with_columns(
    pl.Series(
        "fit_end_session",
        [symbol_sessions[record["symbol"]][record["fit_end"] - 1] for record in garch_fits],
    )
)

# 上方两个数据框都已构建完成，因此进程池返回的逐股票数组已不再使用。
del walked, garch_fits, payloads, symbol_returns, symbol_sessions

print(
    f"Per-stock conditional volatility: {garch_df.height:,} rows on "
    f"{garch_df['symbol'].n_unique():,} stocks, from {garch_params.height:,} estimations"
)
assert garch_params["fit_end_session"].max() < holdout_start, (
    f"a volatility model read sessions through {garch_params['fit_end_session'].max()}, "
    f"inside the holdout opening {holdout_start}"
)
print(f"  every fit ended before {holdout_start}")

# %% [markdown]
# 市场级序列采用相同的走步计划。历史太短、不足以完成预热期的股票会使用它；这项指标本身也有意义，因为面板中心的波动率是同一交易日所有股票共享的市场级变量。

# %%
_market_freeze_after = int(sum(1 for d in dates if d < holdout_start))
_, mkt_values, mkt_fits = garch_walk(("__market__", market_ret * 100, _market_freeze_after, dates))
mkt_garch_df = (
    pl.DataFrame({"timestamp": dates, "mkt_garch_vol": mkt_values})
    .with_columns(pl.col("mkt_garch_vol").fill_nan(None))
    .drop_nulls(subset=["mkt_garch_vol"])
)
print(
    f"Market-level conditional volatility: {mkt_garch_df.height:,} sessions from "
    f"{len(mkt_fits)} estimations, first value {mkt_garch_df['timestamp'].min()}"
)

# %% [markdown]
# <a id="4b-what-re-estimating-moves"></a>
#
# ## 4b. 重新估计会改变什么
#
# 该计划要求每个序列、每个区块都重新拟合一次；关键问题是参数是否变化得足以证明重新估计的成本合理。三个变换中有两个需要跟踪参数：GARCH 持续性 $\alpha + \beta$ 表示波动冲击需要多久衰减；Wasserstein 两个质心间的距离表示聚类识别出的两种市场状态相隔多远。FFD 按构造不含这类参数。
#
# 参数路径平坦，表示该频率除了保证特征具有因果性之外没有带来额外收益，一次拟合即可生成这些数值；路径波动则表明变换在追逐不断移动的目标，读者应据此衡量该特征的权重。这里两项结果不同，正说明有必要测量而非假定：波动率持续性在几乎所有估计中都回到相近水平，而两个市场状态质心间的距离最高可相差近四倍。
#
# **两条路径分别展示一个序列**——市场级波动率模型与市场级聚类——这样曲线变化反映的是参数变动，而不是面板构成变化。若将横截面上所有股票的单股路径混在一起，曲线会同时受两个因素影响：系数变化，以及每年有足够长历史可供拟合的股票变化。基于同一原因，股票间的离散程度在下方以数值汇报，而不画成时间路径。
#
# 图中也展示了估计计划。每个标记位于该次拟合读取的最后一个交易日；左侧阴影带为不产生输出的预热期；虚线标出停止重新估计的位置，此后沿用开发期最后一次估计结果。

# %%
_mkt_params = pl.DataFrame(mkt_fits).with_columns(
    pl.Series("fit_end_session", [dates[record["fit_end"] - 1] for record in mkt_fits]),
    # 持续性为 alpha + gamma/2 + beta。`gamma` 是杠杆系数；本案例研究声明的对称模型中该系数为零，而除以二表示非对称项在对称冲击下的贡献。因此此处计算为 alpha + beta；若以后将 `model_based.garch.o` 声明为 1，它仍会正确表示持续性。

    (pl.col("alpha") + pl.col("gamma") / 2 + pl.col("beta")).alias("persistence"),
)

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharex=True, gridspec_kw={"hspace": 0.18}
)
ax1.plot(
    _mkt_params["fit_end_session"],
    _mkt_params["persistence"],
    color=COLORS["blue"],
    marker="o",
    ms=2.5,
    lw=0.9,
)
ax1.set_ylabel(r"Market GARCH $\alpha+\beta$", fontsize=8)
ax2.plot(
    regime_fit_df["fit_end_session"],
    regime_fit_df["centroid_separation"],
    color=COLORS["copper"],
    marker="s",
    ms=2.5,
    lw=0.9,
)
ax2.set_ylabel("Distance between\nthe two centroids", fontsize=8)
ax2.set_xlabel("Last session the fit read")
for ax, burnin_end in (
    (ax1, dates[min(GARCH_BURNIN, len(dates) - 1)]),
    (ax2, dates[min(REGIME_BURNIN, len(dates) - 1)]),
):
    ax.axvspan(dates[0], burnin_end, color=COLORS["neutral"], alpha=0.12, lw=0)
    ax.axvline(holdout_start, color=COLORS["copper"], ls="--", lw=1.2)
add_message_title(
    ax1,
    "Refits reproduce the volatility persistence but not the regime separation",
    subtitle="One marker per re-estimation. Shaded: burn-in. Dashed: re-estimation stops",
)
show_with_alt(
    fig,
    "Two stacked panels against the date of each re-estimation, sharing a date axis. The "
    "upper panel plots the market volatility model's fitted persistence: a dense line of "
    "markers sitting close to the top of the axis for almost the whole sample, with a few "
    "sharp dips away from it. The lower panel plots the distance between the two regime "
    "centroids, which moves over a range of about four to one, rising into the early 2000s "
    "and again around 2009 and falling back between. A shaded band at the left of each panel "
    "marks the burn-in and a dashed vertical line marks where re-estimation stops.",
)

# %% [markdown] tags=["results"]
# **参数随估计计划推进而变化的幅度。** 前两个区间基于各自图中展示的市场级序列。第三个指标是汇总所有单股模型估计后得到的股票间差异：它描述两只股票的行为相差多大，而不是某只股票的系数如何变化；二者不是同一个量。

# %%
print(
    f"Market GARCH persistence over {_mkt_params.height} estimations: "
    f"{_mkt_params['persistence'].min():.4f} to {_mkt_params['persistence'].max():.4f}, "
    f"median {_mkt_params['persistence'].median():.4f}"
)
print(
    f"Distance between the two Wasserstein centroids over {regime_fit_df.height} "
    f"estimations: {regime_fit_df['centroid_separation'].min():.5f} to "
    f"{regime_fit_df['centroid_separation'].max():.5f}"
)
_stock_persistence = (
    garch_params["alpha"] + garch_params["gamma"] / 2 + garch_params["beta"]
).drop_nulls()
print(
    f"Per-stock persistence over {garch_params.height:,} estimations on "
    f"{garch_params['symbol'].n_unique():,} stocks: median {_stock_persistence.median():.4f}, "
    f"interquartile {_stock_persistence.quantile(0.25):.4f} to "
    f"{_stock_persistence.quantile(0.75):.4f}"
)

# %% [markdown]
# <a id="5-assemble-the-panel"></a>
#
# ## 5. 组装面板
#
# 以股票代码和交易日为键构建一个数据框。先从符合条件的股票-日期观测开始，再连接三种变换：聚类和市场级波动率每个交易日各有一个值，会广播到当日所有交易股票；分数阶差分和单股波动率则按两个键连接。
#
# 历史短到不足以完成波动率预热期的股票会使用市场级数值代替自身估计结果，因此输出行都带有条件波动率。

# %%
for _name, _frame in (("regime", wass_df), ("ffd", ffd_df), ("garch", garch_df)):
    assert _frame.height > 0, (
        f"the {_name} transform emitted nothing, so the column it contributes would be joined "
        "as an empty frame rather than raise"
    )

skeleton = df.select(["symbol", "timestamp"]).unique()

temporal = (
    skeleton.join(wass_df, on="timestamp", how="left")
    .join(ffd_df, on=["symbol", "timestamp"], how="left")
    .join(garch_df, on=["symbol", "timestamp"], how="left")
    .join(mkt_garch_df, on="timestamp", how="left")
    .with_columns(
        pl.coalesce(pl.col("garch_cond_vol"), pl.col("mkt_garch_vol")).alias("garch_cond_vol")
    )
    .sort(["symbol", "timestamp"])
)

temporal_feature_cols = [c for c in temporal.columns if c not in ("symbol", "timestamp")]
n_temporal_features = len(temporal_feature_cols)

# 所有变换都已连接到同一数据框，因此参与连接的三个中间数据框已不再使用，作为骨架的合格面板也一样。`garch_df` 是例外：第 6 节记录来源信息时还要统计它覆盖的股票数。

del skeleton, wass_df, ffd_df, mkt_garch_df, df

# %% [markdown]
# 缺失值必须是 null，而不是 NaN。`ffdiff` 遇到非有限对数价格时会返回浮点型 NaN；Polars 不把它视作缺失值：`drop_nulls` 会保留该行，所有后续汇总都会返回 NaN 而非跳过它，包括紧接着打印的汇总。因此，应在此处转换，而不是等到写文件时再处理。`03_financial_features` 出于相同原因也会转换振荡指标中的 NaN。

# %%
_nan_columns = {
    c: int(temporal[c].is_nan().sum())
    for c in temporal_feature_cols
    if temporal.schema[c] in (pl.Float32, pl.Float64) and temporal[c].is_nan().any()
}
if _nan_columns:
    temporal = temporal.with_columns(pl.col(c).fill_nan(None) for c in _nan_columns)
print(
    f"NaN converted to null in {len(_nan_columns)} of {n_temporal_features} features, "
    f"{sum(_nan_columns.values()):,} values: {sorted(_nan_columns)}"
)
print(
    f"\n{n_temporal_features} features on {temporal.height:,} rows, "
    f"{temporal['symbol'].n_unique():,} stocks, {temporal['timestamp'].n_unique():,} sessions"
)

# %% [markdown]
# <a id="what-the-assembled-panel-holds"></a>
#
# ### 组装后的面板内容
#
# 拟合得到的特征本来就会在估计窗口之后才开始有值，因此会报告开头的空缺，而不对它断言失败。报告这项信息很重要，否则下游看不到它：`sequence_dataset` 会将 null 特征转换为 `0.0`，归一化后这就等于该特征的均值；缺失特征的行便会作为平均观测参与拟合，且不会触发异常。相同的覆盖范围几何信息也会写入摘要旁置文件，供后续阶段比较，而无需手工重新测量。
#
# `first value`、`rows with a value` 和 `coverage` 都统计所有输出行，包括留出期交易日：模型阶段会读取这些行来评估留出期，因此留出期没有值的列，对它们要读取的数据而言也就没有值。
#
# `mean` 和 `std` 汇总特征取值；留出期上的这些数值是本阶段不能读取的内容，因此二者都只基于开发期历史计算。

# %%
_development = temporal.filter(pl.col("timestamp") < pl.lit(holdout_start).cast(pl.Date))
display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "first value": temporal.filter(pl.col(c).is_not_null())["timestamp"].min(),
                "rows with a value": temporal[c].drop_nulls().len(),
                "coverage": temporal[c].drop_nulls().len() / temporal.height,
                "mean (development)": _development[c].drop_nulls().mean(),
                "std (development)": _development[c].drop_nulls().std(),
            }
            for c in temporal_feature_cols
        ]
    )
)
_scored = temporal.filter(in_validation_windows())
print(
    "Coverage over the sessions the folds validate on, which is what a model actually reads: "
    + ", ".join(
        f"{c} {_scored[c].drop_nulls().len() / _scored.height:.1%}" for c in temporal_feature_cols
    )
)

# %% [markdown]
# <a id="6-write-the-artifact"></a>
#
# ## 6. 写出产物
#
# 面板键为 `(symbol, timestamp)`。每个股票-日期只有一个值，因为本页所有估计都受计划而非折约束；计划不依赖之后哪个折选取该行。下游使用这两列进行左连接，不会扩增行数。
#
# 写入前先进行检查；每一项都对应文件可能悄然作出的主张：实际列是否与三个变换声明输出的列完全一致；是否有缺失值以 NaN 形式漏过；双列键是否唯一；每个输出行是否对应资格筛选保留的股票-日期；以及是否没有数据超出最后一个留出期交易日。`write_model_based` 还会检查键无空值、无重复行，且每个声明的特征列都非空。
#
# 除 Parquet 文件外，还会写出一个小型配套文件，即**摘要旁置文件**。摘要是数据框值的哈希；两个文件摘要相同，表示其数值相同。旁置文件让后续读取者无需重新运行，就能确认产物基于什么数据构建。它记录此处写入值的摘要、行数、用于标识行的列、写出它的笔记本、各模型采用的估计计划，以及计算特征所用价格面板的摘要。最后一项正是第 1 节在笔记本开头比较的值，可供模型笔记本确认正在连接的特征和标签来自同一份下载数据。[`02_labels`](02_labels.ipynb) 和 [`03_financial_features`](03_financial_features.ipynb) 也会在各自产物旁留下同样的记录。

# %%
EMITTED_FEATURES = [
    "wass_cluster",
    "wass_dist_min",
    "wass_dist_max",
    "wass_dist_ratio",
    "wass_tail_div",
    "ffd_log_price",
    "ffd_log_volume",
    "garch_cond_vol",
    "mkt_garch_vol",
]
assert sorted(temporal_feature_cols) == sorted(EMITTED_FEATURES), (
    f"emitted {sorted(temporal_feature_cols)} against declared {sorted(EMITTED_FEATURES)}"
)

# 产物中没有 NaN：第 5 节已完成转换，此处再检查。
_still_nan = [
    c
    for c in temporal_feature_cols
    if temporal.schema[c] in (pl.Float32, pl.Float64) and temporal[c].is_nan().any()
]
assert not _still_nan, f"features reaching the artifact with NaN: {_still_nan}"

KEY_COLS = ["symbol", "timestamp"]
assert temporal.select(KEY_COLS).n_unique() == temporal.height, (
    f"{temporal.height - temporal.select(KEY_COLS).n_unique()} duplicate rows on {KEY_COLS}"
)
assert "fold" not in temporal.columns, (
    "a fold column reached the panel; the schedule is what bounds an estimate here"
)
assert temporal["timestamp"].max() <= holdout_end, (
    f"the panel reaches {temporal['timestamp'].max()}, past the holdout's last session "
    f"{holdout_end}, which no stage of this case study reads"
)
print(f"{temporal.height:,} rows, one per eligible stock-session, none past {holdout_end}")

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
output_path = FEATURES_DIR / "model_based.parquet"
record = write_model_based(
    temporal,
    output_path,
    keys=KEY_COLS,
    feature_columns=temporal_feature_cols,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={"market_data": MARKET_DATA_DIGEST},
    metadata={
        "regime": {
            "burnin": REGIME_BURNIN,
            "refit_every": REGIME_REFIT_EVERY,
            "n_clusters": N_CLUSTERS,
            "window": WASSERSTEIN_WINDOW,
            "overlap": WASSERSTEIN_OVERLAP,
            "n_estimations": regime_fit_df.height,
        },
        "garch": {
            "burnin": GARCH_BURNIN,
            "refit_every": GARCH_REFIT_EVERY,
            "n_estimations": garch_params.height,
            "n_symbols": int(garch_df["symbol"].n_unique()),
        },
        "freeze_after": HOLDOUT_START,
    },
)
print(f"Saved {n_temporal_features} features to {display_path(output_path)}")
print(f"model_based.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# <a id="7-what-each-column-ranks-on-its-own"></a>
#
# ## 7. 各列特征单独的排序能力
#
# 某列的**信息系数**是某个日期上、在被评分的股票之间，该列给出的取值与这些股票后续实际收益之间的秩相关。每个日期产生一个相关系数，所有日期上的系数组成待汇总的时间序列。
#
# 此处衡量的是每列特征**单独**的表现，并非它增加了多少信息。某列的横截面排序可能很强，却不比第三阶段矩阵中的已有特征多提供信息；也可能自身排序能力很弱，但模型以其他特征为条件时仍有帮助。回答第二个问题需要在相同折上分别拟合包含和不包含这些特征的模型，因此应由 [`05_evaluation`](05_evaluation.ipynb) 完成。本节既不回答增量贡献，也不筛选特征。
#
# **只在评分交易日上计算。** 下方数据框是交叉验证各折验证区间的并集，即后续模型验证时会使用的交易日集合。这里不再加一层防泄漏筛选，因为估计计划已经保证因果性，且产物每行所用参数都早于该行；但在模型不会见到的日期上计算边际 IC，也无法说明模型实际收到什么信息。
#
# **边界取标签终点，而非观测日期。** 某行若在最后一折的最后一个验证交易日观测，其结果要到之后的 `LABEL_HORIZON` 个交易日才确定；若结果在 `holdout_start` 当日或之后才结束，该行就泄漏了留出期。可用边界应是未来窗口在留出期开始前结束的最后一个交易日；下方会根据面板自身的日历推导该日期。
#
# **按时间顺序排列。** `cross_sectional_ic_series` 返回的日期会排序。若将分区扫描顺序组成的 IC 序列交给 Newey-West 校正，滞后结构就会根据任意时间排列计算，得到的标准误不仅错误，而且不同运行之间不稳定。
#
# **将两种校正分开。** Newey-West 将 IC 序列本身的持续性纳入每个特征的 t 统计量；Benjamini-Hochberg 则考虑一次检验多项特征。二者不可互相替代。
#
# **仅评估横截面统计量能够衡量的特征。** 本笔记本输出的大部分是市场级特征：Wasserstein 特征描述某日面板中心的位置，`mkt_garch_vol` 描述市场波动率，因此同一交易日所有股票取值相同。信息系数衡量的是*跨横截面*相关性；若某列在该横截面没有变化，它就无法与任何变量计算相关性——不是相关性较小，而是未定义。此时相关性函数仍会返回一个数，但该数只是并列值的打破方式所造成的产物，并不代表特征本身。下方单元会按日期统计各输出列的不同取值数量，只对存在横截面变化的列评分；排除列由数据判定，而非手工维护名单。
#
# 排除市场级列不代表它们没有价值。模型可以通过交互项使用它们，例如根据市场状态调整动量信号；也可以将其用于择时叠加策略。这两个问题都需要拟合模型，应在下游回答；本节计算的统计量无法回答。

# %% [markdown]
# 标签终点是在完整价格数据框中查找的、股票自身序列中向后第 `LABEL_HORIZON` 个交易日；这样得到的是下一交易日，而非股票仍符合条件的下一个交易日——后者更晚，也取决于决策之后发生的情况。
#
# 本节依赖两条断言。第一条确保验证窗口互不重叠，因为相关性辅助函数会按日期自连接；如果同一交易日出现两次，横截面就会悄然被复制扩充，而不会报错。第二条确保没有评分行的标签在留出期内才结束。

# %%
_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
label_col = PRIMARY_LABEL

_label_end = raw_df.select(
    "symbol",
    "timestamp",
    pl.col("timestamp").shift(-LABEL_HORIZON).over("symbol").alias("_label_end"),
)

_spans = sorted((f["test_start"], f["test_end"]) for f in folds)
for (_, earlier_end), (later_start, _) in zip(_spans, _spans[1:]):
    assert earlier_end < later_start, (
        f"validation windows overlap at {later_start}; a session would be scored twice"
    )

_val_rows = temporal.filter(in_validation_windows())

eval_df = (
    _val_rows.join(_label_df, on=["symbol", "timestamp"], how="inner")
    .join(_label_end, on=["symbol", "timestamp"], how="left")
    .filter(pl.col("_label_end") < holdout_start)
    .drop("_label_end")
)
assert eval_df["timestamp"].max() < holdout_start, "a scored row resolves inside the holdout"

print(f"Scoring {len(temporal_feature_cols)} columns against {label_col}")
print(
    f"  {eval_df.height:,} scored rows over {eval_df['timestamp'].n_unique():,} sessions, "
    f"the last resolving before {holdout_start}"
)

# %% [markdown]
# 相关性所用的最小横截面规模设为每日横截面中位数的一半，而不是固定股票数，原因与 `02_labels` 中相同：少数股票上的秩相关大多是噪声；同一个固定阈值用于百只股票的面板和千只股票的面板，含义并不相同。低于阈值的日期不会为序列贡献观测值。

# %%
_min_obs = int(eval_df.group_by("timestamp").len()["len"].median() // 2)
print(f"A date is scored when at least {_min_obs:,} stocks are ranked on it")

# %% [markdown]
# 通过数据衡量哪些列在横截面上有变化，而非预先声明。若某特征在中位数日期只有一个不同取值，它就是市场级特征，会被排除；每列的不同取值数都会打印，因此即使某列*近乎*常数——在数百只股票的横截面上只有少数不同值——也会作为部分横截面特征显现出来，而不会被当作充分横截面特征。

# %%
_variation = (
    eval_df.group_by("timestamp")
    .agg(pl.col(c).n_unique().alias(c) for c in temporal_feature_cols)
    .select(pl.col(c).median().alias(c) for c in temporal_feature_cols)
    .row(0, named=True)
)
CROSS_SECTIONAL = [c for c in temporal_feature_cols if _variation[c] > 1]
MARKET_LEVEL = [c for c in temporal_feature_cols if _variation[c] <= 1]

display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "distinct_values_on_median_date": int(_variation[c]),
                "scored_below": _variation[c] > 1,
            }
            for c in temporal_feature_cols
        ]
    )
)
assert CROSS_SECTIONAL, "no emitted feature varies across the cross-section"

# %%
ic_rows = []
for feat in CROSS_SECTIONAL:
    _ic = cross_sectional_ic_series(
        eval_df,
        eval_df,
        pred_col=feat,
        ret_col=label_col,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=_min_obs,
    ).drop_nulls("ic")
    if _ic.height < 20:
        continue
    stats = compute_ic_hac_stats(_ic, ic_col="ic", label_horizon=LABEL_HORIZON)
    ic_rows.append(
        {
            "feature": feat,
            "n_dates": _ic.height,
            "ic_mean": stats["mean_ic"],
            "hac_se": stats["hac_se"],
            "hac_tstat": stats["t_stat"],
            "p_value": stats["p_value"],
        }
    )

temporal_ic = pl.DataFrame(ic_rows)
assert temporal_ic.height > 0, "no temporal feature carried enough scored dates to compute an IC"

_fdr = benjamini_hochberg_fdr(
    temporal_ic["p_value"].to_list(), alpha=FDR_ALPHA, return_details=True
)
temporal_ic = temporal_ic.with_columns(
    pl.Series("adjusted_p", list(_fdr["adjusted_p_values"])),
    pl.Series("significant_fdr05", list(_fdr["rejected"])),
).sort(pl.col("ic_mean").abs(), descending=True)

# %% [markdown] tags=["results"]
# **各列特征在验证行上的单独排序表现。** 排除数量表示该统计量无法评估的市场级列；其余列中，第一个数值是仅按各自 t 统计量通过 5% 显著性水平的数量，第二个数值是通过多列同时检验所用 Benjamini-Hochberg 校正的数量。

# %%
print(
    f"{temporal_ic.height} of {len(temporal_feature_cols)} columns scored "
    f"({len(MARKET_LEVEL)} set aside as market-level); "
    f"{int((temporal_ic['p_value'] < FDR_ALPHA).sum())} significant on their own and "
    f"{int(_fdr['n_rejected'])} after Benjamini-Hochberg"
)
display(temporal_ic.select("feature", "n_dates", "ic_mean", "hac_tstat", "significant_fdr05"))

# %% [markdown]
# 条形保留正负号，因为面板将股票排向一个方向和排向相反方向的列代表不同信号；只按绝对值排序会掩盖方向。误差线表示 $\pm2$ 个 Newey-West 标准误，填充颜色表示 Benjamini-Hochberg 校正后是否仍拒绝该列的原假设。图中只展示横截面上有变化的列；上表列出了排除的特征。与第三阶段特征的比较留待 [`05_evaluation`](05_evaluation.ipynb)，它会在同一数据框上对两个矩阵评分。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
_order = temporal_ic.sort("ic_mean")
_ypos = np.arange(_order.height)
ax.barh(
    _ypos,
    _order["ic_mean"],
    xerr=2 * _order["hac_se"].to_numpy(),
    color=[
        COLORS["blue"] if s else COLORS["silver_muted"]
        for s in _order["significant_fdr05"].to_list()
    ],
    error_kw=dict(ecolor=COLORS["neutral"], lw=0.9),
    height=0.45,
)
ax.set_yticks(_ypos)
ax.set_yticklabels(_order["feature"].to_list(), fontsize=8)
ax.set_ylim(-0.6, _order.height - 0.4)
ax.axvline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel(f"Mean information coefficient against {label_col}, validation rows")
add_message_title(
    ax,
    "The columns that vary across stocks rank in both directions",
    subtitle="Mean signed IC with two Newey-West standard errors. Filled: survives BH",
)
show_with_alt(
    fig,
    "One horizontal bar per scored feature, giving its mean information coefficient against "
    "the one-day forward return over the scored sessions, with a whisker of two Newey-West "
    "standard errors and a vertical line at zero. Three bars appear: the fractionally "
    "differenced volume extends to the right of zero and the fractionally differenced price "
    "and the conditional volatility extend to the left by a similar distance. All three are "
    "filled solid, marking them as surviving the false-discovery correction, and no whisker "
    "crosses the zero line.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **拟合特征面向未来的两条信息路径必须分别封闭。** 一条是用于计算特征值的观测数据，另一条是用于估计参数的观测数据。向前运行递推可以封闭第一条；只有让参数始终基于当前输出区块之前的严格历史前缀估计，才能在每个交易日封闭第二条，而非等某个窗口结束后才封闭。
# 2. **估计计划约束参数估计；折只选择数据行。** 由于估计计划不取决于之后读取行的折，产物为每个股票-交易日保存一个值，并只按 `(symbol, timestamp)` 连接。折仍会在此处解析，并使用模型阶段所用的同一数据框，但仅用于确定第 7 节评分的日期。
# 3. **按交易日而非行数计算窗口，并使用交易所日历确定交易日。** 档案含有交易所未开市日期上的零散报价。滚动均值、分数阶差分卷积和方差递推都会按顺序读取输入，并将相邻元素视为连续交易日；零散行会让跨越它的每个窗口悄然变宽。先按交易日历筛选，才能让“21 个交易日”确实表示 21 个交易日。
# 4. **即使参数具有因果性，软件库返回的拟合结果也未必具有因果性。** `arch_model(...).fix(params)` 会使用给定系数运行递推，同时还会根据传入数组计算残差、初始化回溯值和方差界限。若传入的数据包含当前输出区块的收益，区块内收益就可能影响日期更早的特征值。初始化值和界限必须仅用更早收益估计，并与系数一同传递。
# 5. **在留出期开始前停止重估，并说明为何仍可输出留出期特征。** 这些变换读取价格而非标签，因此若参数完全根据开发期交易日拟合，就可以继续向前运行，生成*供留出期使用*的特征，供模型阶段进行一次留出评估。禁止的是读取留出期行情来估计参数；`freeze_after` 可保证这一点。
# 6. **衡量默认设置实际作出的取舍。** 差分阶数无须搜索，但它保留了多少记忆、换来了多少平稳性，几行计算就能量化；因此值得实测，而非照抄软件库默认值。
# 7. **只在模型验证所用的日期上按时间顺序评分，并准确说明结果含义。** 按分区顺序拼成的逐日 IC 序列会让 Newey-West 在乱序时间上计算标准误；多重检验校正与自相关校正是不同指标；逐特征 IC 衡量的是边际表现，不能回答增量贡献问题，无论进行了多少校正。
# 8. **先确认统计量能够衡量该列，再报告其结果。** 多数市场级变换在同一交易日的所有股票上取值相同；对横截面中完全相同的数值计算秩相关，结果是未定义而非零。相关性函数仍可能返回一个数，但该数由并列值处理方式决定，并不代表特征本身。因此，是否评估某列要依据数据测量，而非手工维护清单；无法评估的列应明确列出并排除，而不是参与排名。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 大多数输出是市场级特征，作为主效应不包含横截面信息；第 7 节的不同取值计数会指出哪些列如此。保留这些特征是因为模型可通过交互项或择时叠加使用它们，而本笔记本未测试这两种方式。
# - 基于横截面中位数的聚类只能读取面板中心的变化；若市场中心不变而尾部变宽，它会认为市场没有变化。
# - 估计频率是人为选择，而非推导结果。频率设得足够高以避免参数过时，同时又足够低以便一夜内完成面板拟合。第 4b 节衡量了参数在估计之间实际变化多少；波动率模型上的变化不大。
# - 聚类输出的状态编号只在产生它的那次拟合中可比较，不能跨拟合比较，原因见第 2 节。`wass_dist_ratio` 不存在此可比性问题，且携带相同信息，是可直接使用的特征列。
# - 在完整序列上运行逐股票变换，可以避免按合格行而非交易日计数；但完整序列本身仍有缺口：股票暂停交易后复牌时，相邻行可能跨越数月，而移位、分数阶差分卷积和方差递推都会把这些行当成相邻交易日。[`02_labels`](02_labels.ipynb) 的 D 节衡量了未来窗口中这种情况的频率；本笔记本没有按此类缺口分段，因此停牌后首行的特征可能部分基于停牌前的数据。
