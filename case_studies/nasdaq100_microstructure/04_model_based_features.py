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
# <a id="nasdaq-100-microstructure-features-a-model-has-to-be-fitted-to-produce"></a>
#
# # NASDAQ-100 微观结构：必须通过拟合模型生成的特征
#
# **第 9 章：基于模型的特征提取**
#
# 上一阶段从过去的 bar 中通过算术运算构造特征——如价差、已实现方差和成交量占比。本阶段构造的特征只有在模型完成估计后才存在：
# 读者得到的数值取决于由数据拟合出的参数，因此这些参数所用的数据窗口也属于该特征的信息集。本笔记本讨论的就是这一点，A 节会对此展开论证。
#
# 分钟面板上运行三种方法，它们与普通算术运算的距离依次增加：
#
# | 方法 | 生成内容 | 估计内容 |
# |---|---|---|
# | HAR 回归 | 未来几分钟方差的预测，以及上一期预测的误差 | 三个回归系数，每根 bar 都重新拟合 |
# | 滚动傅里叶变换 | 近期活动在各频率上的占比 | 无；对窗口进行固定变换 |
# | 深度为 2 的路径签名 | 价格、订单流和交易强度的变动先后顺序 | 无；对窗口进行固定变换 |
#
# **完成本节后，你将能够**
#
# - 将波动率预测拆成按不同历史长度计算的分量，并随时间推进重新拟合，确保系数只使用早于其预测目标 bar 的数据估计。
# - 将成交量的滚动窗口转换为一组简洁数值，描述近期活动的重复程度，并据此解读活动特征。
# - 根据价格和订单流在一段短窗口内的变动先后关系进行汇总，形成模型可用的特征列。
# - 写出按 bar 而非按折索引的特征表，并检查它覆盖所有已配置预测目标会用到的窗口。
# - 衡量这些特征能否对横截面排序，并使用考虑时间序列相邻观测依赖关系的标准误。
#
# **读取与写入内容**
#
# - 通过 `load_nasdaq100_bars` 读取 AlgoSeek 分钟数据归档；从 `labels/` 下的标签文件中只读取时间戳，用它们确定逐步向前验证窗口。
# - 写出 `features/model_based.parquet`，每个 (`timestamp`, `symbol`) 一行，不含 `fold` 列——E 节会说明原因；文件旁附有 `.digest.json` 侧车文件，
#   记录写出了什么以及数据来源。
#
# **前置要求**：必须先运行 [`02_labels`](02_labels.ipynb)，因为其输出定义了此处使用的窗口。无需运行
# [`03_financial_features`](03_financial_features.ipynb)；其输出仅用于关联并统计覆盖行数，不会读取其中的特征值。
#
# **相同方法的分步讲解**：
# [`09_har_rough_volatility`](../../09_model_based_features/09_har_rough_volatility.ipynb)、
# [`05_spectral_features`](../../09_model_based_features/05_spectral_features.ipynb)、
# [`06_path_signatures`](../../09_model_based_features/06_path_signatures.ipynb)。

# %%
"""NASDAQ-100 微观结构：基于模型的特征（第 9 章）。"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.temporal import walk_forward_feature, write_model_based
from data import load_nasdaq100_bars
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"
MAX_SYMBOLS = 0
# 产物写入位置。为空时使用生产路径，即与案例研究的其他特征并列。缩减运行会将其设为临时目录，避免五个标的的预览版覆盖每个已登记训练运行都通过文件哈希固定指向的
# 115 标的产物。读取路径不会重定向——预览版仍从已提交产物中解析标签和面板，因此运行的仍是本笔记本，而非一个缩小的案例研究。
WORKSPACE = ""

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 运行所需的所有设置都从 `config/setup.yaml` 绑定，而不是在此处手动填写，因此案例研究中声明的窗口或标签集合变化后，本笔记本无需修改即可使用新设置。
# 下方的估计窗口是本笔记本自身的模型规格，也来自同一文件中的 `model_based` 配置：若在调用位置直接填写窗口，读者就必须在代码中查找该数值才能知道拟合使用了什么。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"
OUTPUT_DIR = Path(WORKSPACE) / "features" if WORKSPACE else FEATURES_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
EVAL_CFG = load_evaluation_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
CONFIGURED_LABELS = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]
UNIVERSE = sorted(SETUP["universe"]["symbols"])
CALENDAR = EVAL_CFG["calendar"]
HOLDOUT_START = pd.Timestamp(EVAL_CFG["holdout_start"])
HOLDOUT_END = pd.Timestamp(EVAL_CFG["holdout_end"])
# 配置给出留出期的最后日期；将其解析为时间戳后，它是该日的午夜，早于所指交易时段内的所有日内 bar。凡是将 bar 与留出期结束时间比较的地方，
# 都改用不包含结束点的边界。
HOLDOUT_END_EXCLUSIVE = HOLDOUT_END + pd.Timedelta(days=1)

# bar 为一分钟，因此以时长表示的期限可以精确换算成 bar 数。
BAR = pd.Timedelta(minutes=1)
# 这是标签实际衡量的期限，而非用于清除重叠的缓冲长度。缓冲比期限多一根 bar，因为标签读取的报价比其自身期限多一根 bar；
# 若按缓冲长度对 IC 抽样，观测之间的间隔就会大于任何标签实际覆盖的区间。
LABEL_HORIZON = SETUP["labels"]["horizons"][PRIMARY_LABEL]
LABEL_HORIZON_BARS = int(pd.Timedelta(LABEL_HORIZON) // BAR)
IC_SAMPLE_STEP = LABEL_HORIZON_BARS

# 从 `setup.yaml::model_based` 读取的模型规格。包括 HAR 回归对收益平方取平均的三种历史长度、每次重拟合读取的历史长度、重拟合频率、
# 每次重拟合所需的最少可用观测数，以及频谱和每条签名路径所覆盖的窗口。
MODEL_BASED = SETUP["model_based"]
HAR_COMPONENTS = tuple(MODEL_BASED["har"]["components"])
HAR_FIT_WINDOW = MODEL_BASED["har"]["fit_window"]
HAR_REFIT_EVERY = MODEL_BASED["har"]["refit_every"]
HAR_MIN_TRAIN_OBS = MODEL_BASED["har"]["min_train_obs"]
# 重拟合窗口就是预热期：逐步运行中的第一次估计读取 `HAR_FIT_WINDOW` 根 bar，其后的第一根 bar 才是参数开始适用的对象。
HAR_BURNIN = HAR_FIT_WINDOW + 1
FFT_WINDOW = MODEL_BASED["spectrum"]["window"]
FFT_LOW_FREQ_PERIOD = MODEL_BASED["spectrum"]["low_frequency_period"]
SIG_WINDOW = MODEL_BASED["signature"]["window"]

# 交易所的常规交易时段。区间之外的 bar 不属于任何决策。
OPEN_HOUR, OPEN_MINUTE, CLOSE_HOUR = 9, 30, 16

# 下方每张表都足够短，可以完整阅读；若只展示十行并用省略号代替其余内容，就会变成要求读者盲目信任的数据表。
pl.Config.set_tbl_rows(40)

# %%
print(f"Sample: {START_DATE} to {END_DATE}, minute bars on the {CALENDAR} calendar.")
print(
    f"The holdout runs {HOLDOUT_START.date()} to {HOLDOUT_END.date()}. Nothing is fitted on it "
    "and no number printed below is measured over it; features are still written for it, from "
    "windows that end before it, so that a model scored there has inputs."
)
print(
    f"Predictions are made for {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} "
    f"({LABEL_HORIZON_BARS} bars). The case study also configures "
    f"{', '.join(CONFIGURED_LABELS[1:])}, whose horizons differ, and each of them asks for a "
    "different walk-forward split - which is why Section B resolves one per label."
)
print(
    f"The HAR regression reads {HAR_COMPONENTS[0]}, {HAR_COMPONENTS[1]} and "
    f"{HAR_COMPONENTS[2]} minutes of squared returns and is refitted on the trailing "
    f"{HAR_FIT_WINDOW} bars: long enough for the four coefficients to be identified, short "
    "enough that the fit follows the day rather than the quarter."
)
print(
    f"Each spectrum spans {FFT_WINDOW} bars, which resolves periods up to an hour, and each "
    f"signature path spans {SIG_WINDOW} bars, which is the horizon over which order flow and "
    "price are expected to lead one another."
)
if MAX_SYMBOLS:
    print(f"Universe limited to the {MAX_SYMBOLS} symbols with the most bars.")

# %% [markdown]
# <a id="the-panel-this-notebook-reads"></a>
#
# ## 本笔记本读取的面板
#
# 归档数据每行对应一个标的的一分钟记录，包含买卖两侧的收盘报价、按每笔成交相对于当时有效报价的位置拆分的成交量，以及在交易所之外报告的成交量。
# 本笔记本只保留三种方法实际使用的列；归档中其余六十多列会使本笔记本的内存占用增加到三倍，而此处并不读取它们。

# %%
READ = [
    "timestamp",
    "symbol",
    "close_bid_price",
    "close_ask_price",
    "volume",
    "finra_volume",
    "total_trades",
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
]

# 设置 `lazy=True` 后，上方的列投影才有意义。`include_microstructure` 返回的是未做列投影的原始归档 schema，因此若先收集、再筛选，
# 就会将全部六十列读入内存，最后只保留其中十一列。延后收集会将列投影、候选范围筛选和交易时段筛选下推到 Parquet 扫描中，
# 因此只会物化本笔记本读取的列和行。
_lf = load_nasdaq100_bars(
    start_date=START_DATE,
    end_date=str(END_DATE),
    include_microstructure=True,
    symbols=UNIVERSE,
    lazy=True,
).select(READ)

if MAX_SYMBOLS:
    # 使用 `top_entities`，而不是本地排序。面板中的每个标的都按相同的填充分钟网格提供报价，因此在整个窗口内都有交易的标的具有相同的行数；
    # 对相同行数排序时，降序结果会沿用 group-by 产生的任意顺序。Polars 不会固定这一顺序，因此本笔记本两次运行之间也可能变化。
    # 此处在 2026-09-05 对同一缩减配置的两次测量分别选出了 {AAPL, MSFT, TSLA} 和 {AMZN, FB, GOOG}。
    # 共享规则会按标的名称打破平局，从而让缩减版 04 读取与缩减版 02、03、05 写出的同一候选范围。
    top_syms = top_entities(_lf, MAX_SYMBOLS)
    _lf = _lf.filter(pl.col("symbol").is_in(pl.Series("symbol", top_syms).implode()))
    print(f"Restricted to {MAX_SYMBOLS} symbols: {top_syms}")

_hour, _minute = pl.col("timestamp").dt.hour(), pl.col("timestamp").dt.minute()
df = (
    _lf.filter(
        ((_hour > OPEN_HOUR) | ((_hour == OPEN_HOUR) & (_minute >= OPEN_MINUTE)))
        & (_hour < CLOSE_HOUR)
    )
    .with_columns(pl.col("timestamp").dt.date().alias("session_date"))
    .collect()
)
del _lf

# %% [markdown]
# 供应商每天都输出填充到 390 根 bar 的网格，包括交易所提前收盘的下午时段。收盘后的 bar 会沿用最后一笔报价，也不可能在其上开仓，
# 因此为该分钟计算的特征对应的是一个不存在决策的时点。交易时段的实际长度取自交易所日历；构造任何内容前先删除填充数据，因此下方不会描述交易所未开盘时的分钟。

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
_unscheduled = set(df["session_date"].unique()) - set(sessions["session_date"])
assert not _unscheduled, f"{len(_unscheduled)} session dates are not on the {CALENDAR} calendar"

_minute_of_day = (
    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute().cast(pl.Int32)
    - (OPEN_HOUR * 60 + OPEN_MINUTE)
)
_padded = df.height
df = (
    df.join(sessions, on="session_date", how="inner")
    .filter(_minute_of_day < pl.col("session_bars"))
    .drop("session_bars")
    .sort(["symbol", "timestamp"])
)
print(f"{sessions.height} scheduled sessions, {SHORT.height} of them early closes")
print(f"{_padded - df.height:,} padded bars dropped past the scheduled close")

# %% [markdown]
# 面板在进行任何计算前的概况：标的数量、历史跨度，以及一个普通标的实际参与交易的时段长度。

# %%
sessions_seen = df.group_by("session_date").agg(pl.col("symbol").n_unique().alias("symbols"))
symbol_sessions = df.group_by("session_date", "symbol").agg(pl.len().alias("bars"))
display(
    pl.DataFrame(
        {
            "quantity": [
                "symbols",
                "sessions",
                "minute bars",
                "first bar",
                "last bar",
                "median bars a name trades in a session",
                "median names quoting per session",
            ],
            "value": [
                f"{df['symbol'].n_unique():,}",
                f"{df['session_date'].n_unique():,}",
                f"{df.height:,}",
                str(df["timestamp"].min()),
                str(df["timestamp"].max()),
                f"{symbol_sessions['bars'].median():,.0f}",
                f"{sessions_seen['symbols'].median():,.0f}",
            ],
        }
    )
)

# %% [markdown]
# <a id="the-series-the-three-procedures-read"></a>
#
# ### 三种方法读取的序列
#
# **中间价**是买卖两侧报价的平均值，市场任一方都无需支付价差即可到达该价格。其一分钟对数变化是下方所有波动率指标所依据的收益序列；
# 每个交易时段开盘时都会重置，因此隔夜变动不会进入一分钟收益。
#
# **带符号成交量**是 ask 侧成交量减去 bid 侧成交量：买方主动跨越价差时为正。再除以其统计范围内的总成交量，就得到介于 -1 和 1 之间的占比，
# 可在成交活跃的标的和成交稀疏的标的之间比较。分母必须使用**两个市场**的成交量，因为计算分子的成交位置分桶涵盖 bar 内的所有交易，
# 包括报告给 FINRA 成交报告设施而非交易所的交易；单独使用 `volume` 只统计交易所成交，在场外交易活跃时会使该占比超过 1。
# 下方断言会确保这一性质成立，而不是仅作假设。
#
# **成交笔数**是 C.3 节路径签名的第三个维度，直接沿用归档中的原始值：构成该 bar 成交量的独立交易笔数，可区分一笔大额成交和一百笔小额成交。

# %%
TRADED_VOLUME = (pl.col("volume") + pl.col("finra_volume")).clip(lower_bound=1)
signed_vol = (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")) - (
    pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")
)
mid = (pl.col("close_bid_price") + pl.col("close_ask_price")) / 2

df = df.with_columns(mid_close=mid)
df = df.filter(pl.col("mid_close").is_not_null() & (pl.col("mid_close") > 0))

group_cols = ["symbol", "session_date"]
df = df.with_columns(
    r1m=(pl.col("mid_close").log() - pl.col("mid_close").log().shift(1).over(group_cols)),
    signed_vol=signed_vol,
    signed_vol_share=(signed_vol / TRADED_VOLUME),
    bar_of_day=pl.col("timestamp").rank("ordinal").over(group_cols).cast(pl.Int32) - 1,
)

_worst = df["signed_vol_share"].abs().max()
assert _worst <= 1.0 + 1e-9, (
    f"signed volume share reaches {_worst:.3f}: the denominator does not cover the numerator"
)
print(f"Signed volume share stays inside [-1, 1]; the largest magnitude is {_worst:.3f}.")

# 在此处计算已读取面板的摘要，确保它精确对应三种方法实际读取的行。摘要会在 E 节末写入产物侧车文件。
RAW_DIGEST = value_digest(df.select(READ))
print(f"Minute panel digest: {RAW_DIGEST}")

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合特征为何不同
#
# 金融特征是过去 bar 的函数。写出来就是算术运算：取最近 30 个中点价，计算其标准差，结果就是这个数。两个人使用相同的 30 根 bar 会得到相同答案；
# 10:45 的数值不会因 10:46 的数据到来而变化。
#
# 基于模型的特征是关于从 bar 数据中*估计出的参数*的函数。10:45 的 HAR 预测是三个已实现方差的加权和，这些权重来自对一段历史数据的回归。
# 若更换这段历史数据，即使三个方差本身不变，预测值也会变化。因此，特征的信息集不只是它读取的窗口，还包括参数估计所用的每根 bar。
#
# 这正是前视信息悄然进入特征块的方式，代码看起来却没有明显错误。若只在全样本上拟合一次回归，权重就会把样本末尾的信息带入样本开头作出的预测；
# 于是每个预测都部分总结了之后发生的事情。预测结果会显得很好，基于它的回测会显得更好，但在当时没人能够得到这两个结果。
#
# 消除这类问题的做法，是将估计窗口纳入特征定义，并确保窗口结束于所描述的 bar 之前。这里通过构造方式保证这一点：HAR 每根 bar 都使用紧邻其前的一段数据重新拟合，
# 因此 10:45 对应的权重由截至 10:44 的 bar 估计，不存在该拟合属于哪个折的问题。傅里叶变换和路径签名完全不估计参数——它们是对截至当前的过去窗口进行固定变换；
# 将它们列在此处，是为了让已经见识过 HAR 风险的读者看到，在没有参数需要限定时间范围时，遵守同一纪律要付出什么。
#
# 这会带来贯穿本笔记本的两个结果。第一，特征值完全不依赖逐步向前验证的划分，因此 E 节写出的产物不含折列：折标签没有需要区分的数值，
# 拟合中的标签会按自身边界选择所需行。若案例研究模型按折拟合，就不能这样处理；E 节会说明那时需要怎样改变。第二，同样的方式无法保护*诊断统计量*：
# 打印出来描述特征的数值，同样可能读取留出期信息。因此下文会先确定各折，再进行任何计算或打印。

# %% [markdown]
# <a id="b-the-fold-contract"></a>
#
# ## B. 折划分约定
#
# 逐步向前验证将历史数据切分为训练窗口和其后的验证窗口，并在两者之间留出足够长的间隔，确保最后一个训练决策的结果在验证窗口开始前已经实现。
# 该间隔宽度等于预测目标的期限，因此**每个预测目标都要有各自的切分**：五分钟收益需要封存五分钟，六十分钟收益需要封存一小时，
# 两种期限对应的训练窗口结束位置和验证窗口结束位置并不相同。
#
# 本案例研究配置了多个期限不同的预测目标，因此本笔记本按目标分别解析切分，而不是只解析一份供整个笔记本使用的切分。每份切分都依据对应目标自己的标签文件生成，
# 该文件与下游 `load_modeling_dataset` 使用的帧相同：折边界是时间戳索引中的位置，因此若改用其他数据帧——例如价格面板，或删除过预热行的特征帧——
# 每个边界都会根据两个索引之间的时间戳数量差异而移动，最终产物回答的便是下游使用方并未提出的折划分问题。

# %%
label_splits: dict[str, list[dict]] = {}
label_timeline_digest: dict[str, str] = {}
for label in CONFIGURED_LABELS:
    label_path = LABELS_DIR / f"{label}.parquet"
    if not label_path.exists():
        raise FileNotFoundError(f"{label} is configured but not built - run 02_labels.py first.")
    label_ts = pl.scan_parquet(label_path).select("timestamp").unique().collect()
    label_timeline_digest[label] = value_digest(label_ts)
    label_splits[label] = generate_cv_splits(
        label_ts,
        case_study_id=CASE_STUDY_ID,
        label_buffer=resolve_label_buffer(CASE_STUDY_ID, label, SETUP),
        outcome_horizon=resolve_label_horizon(CASE_STUDY_ID, label, SETUP),
        date_col="timestamp",
    )

splits = label_splits[PRIMARY_LABEL]
N_FOLDS = len(splits)
assert all(len(s) == N_FOLDS for s in label_splits.values()), (
    "the configured labels do not agree on how many folds there are"
)

display(
    pl.DataFrame(
        [
            {
                "label": label,
                "seals": resolve_label_buffer(CASE_STUDY_ID, label, SETUP),
                "fold": s["fold"],
                "train_start": s["train_start"],
                "train_end": s["train_end"],
                "val_start": s["val_start"],
                "val_end": s["val_end"],
            }
            for label, label_split in label_splits.items()
            for s in label_split
        ]
    ).sort(["fold", "label"])
)

# %% [markdown]
# 下一个代码单元会实际检查这项约定，而不只作说明。第一项检查确保训练窗口不会延伸到用于评估它的验证窗口。第二项约束监督目标：
# 验证 bar 在 $t$ 时对应的结果于 $t + h$ 实现，因此目标可使用的最后一根验证 bar 必须比留出期开始时点早 $h$，而不能只早一根 bar。
# 每个已配置目标都会接受这两项检查，因为适用于十五分钟收益的切分可能不适用于六十分钟收益。

# %%
for label, label_split in label_splits.items():
    seal = pd.Timedelta(resolve_label_buffer(CASE_STUDY_ID, label, SETUP))
    for s in label_split:
        assert pd.Timestamp(s["train_end"]) < pd.Timestamp(s["val_start"]), (
            f"{label} fold {s['fold']}: training window runs into its own validation window"
        )
        assert pd.Timestamp(s["val_end"]) + seal <= HOLDOUT_START, (
            f"{label} fold {s['fold']}: a validation outcome resolves inside the holdout"
        )
print(f"The contract holds for {N_FOLDS} folds on each of {len(label_splits)} targets.")

# %% [markdown]
# 四个目标的期限相差数分钟，因此各自的每个折在起止位置上也会相差数分钟。于是，每个折所需覆盖的区间从所有目标中最早的训练起点延伸到最晚的验证终点；
# 下游覆盖检查统计的也正是分钟数。
#
# 产物需要覆盖这些时间区间，而不是携带一个折标签。E 节按每根 bar 写一行且不带折列，因此此处的折并不决定模型读取哪些行——决定行范围的是正在拟合的标签边界。
# 这些区间用于 E 节的覆盖检查和下方的图。

# %%
fold_window = {
    s["fold"]: (
        min(
            pd.Timestamp(x["train_start"])
            for sp in label_splits.values()
            for x in sp
            if x["fold"] == s["fold"]
        ),
        max(
            pd.Timestamp(x["val_end"])
            for sp in label_splits.values()
            for x in sp
            if x["fold"] == s["fold"]
        ),
    )
    for s in splits
}
for fold, (start, end) in sorted(fold_window.items()):
    print(f"  Fold {fold} needs {start} .. {end}")
print(
    f"  Fold {N_FOLDS} needs every bar from {min(w[0] for w in fold_window.values())} to "
    f"{HOLDOUT_END.date()}, and is trained on everything before the holdout opens."
)


# %%
def validation_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """将数据帧限制在主目标各折的验证窗口内。

    本笔记本的每项诊断都会经过此函数。特征帧本身不带折列，因此直接从该帧生成的统计会覆盖它包含的全部范围，包括留出期。
    此处采用主目标的窗口，因为 C、D 和 F 节的统计都针对该目标。
    """
    return pl.concat(
        [
            frame.filter(
                (pl.col("timestamp") >= pd.Timestamp(s["val_start"]))
                & (pl.col("timestamp") <= pd.Timestamp(s["val_end"]))
            ).with_columns(pl.lit(s["fold"], dtype=pl.Int32).alias("fold"))
            for s in splits
        ]
    )


# %% [markdown]
# **图 F1** 展示产物必须覆盖的区间结构。每个折包含一段训练区间及其后的验证区间；最上方一行是留出期，它的训练 bar 全部位于留出期开始之前，
# 因此在留出期上评分的模型有对应特征，且这些特征都不是基于留出期数据构造的。图中需要确认的是，任何训练区间都没有 bar 落在竖线右侧。
#
# 产物按每根 bar 一行覆盖图中所有区间的并集。这张图展示的是产物需要满足的覆盖范围，而不是产物的存储布局。

# %%
# 按折编号排序，使行顺序由此代码单元决定，而不是取决于 `generate_cv_splits` 恰好返回的顺序。Plotly 按类别首次出现的顺序从下向上排列坐标轴；
# 若不排序，最下方一行就由 splits 列表中第一个折决定，而折重新编号恰好会改变这一顺序。今天渲染出的图不会变化；这样做是为了让下方说明在编号变化后仍然准确。
spans = [
    (f"Fold {s['fold']}", kind, pd.Timestamp(s[f"{key}_start"]), pd.Timestamp(s[f"{key}_end"]))
    for s in sorted(splits, key=lambda s: s["fold"])
    for kind, key in (("Training bars", "train"), ("Validation bars", "val"))
]
spans += [
    (
        f"Fold {N_FOLDS}",
        "Training bars",
        min(w[0] for w in fold_window.values()),
        HOLDOUT_START,
    ),
    (f"Fold {N_FOLDS}", "Holdout bars", HOLDOUT_START, HOLDOUT_END_EXCLUSIVE),
]
span_colors = {
    "Training bars": COLORS["blue"],
    "Validation bars": COLORS["amber"],
    "Holdout bars": COLORS["recede"],
}

fig = go.Figure()
seen = set()
for row, kind, start, end in spans:
    fig.add_trace(
        go.Scatter(
            x=[start.isoformat(), end.isoformat()],
            y=[row, row],
            mode="lines",
            line={"width": 16, "color": span_colors[kind]},
            name=kind,
            legendgroup=kind,
            showlegend=kind not in seen,
        )
    )
    seen.add(kind)

fig.add_vrect(
    x0=HOLDOUT_START.isoformat(),
    x1=HOLDOUT_END_EXCLUSIVE.isoformat(),
    fillcolor=COLORS["recede"],
    opacity=0.12,
    line_width=0,
    layer="below",
)
fig.add_vline(x=HOLDOUT_START.isoformat(), line_dash="dash", line_color=COLORS["negative"])
fig.update_layout(
    title=(
        "Every fold trains left of the validation span it is scored on"
        "<br><sup>The dashed rule is where the holdout opens and the shaded region is the"
        "<br>holdout itself. The last fold is the one written so that a model scored on the"
        "<br>holdout has features there; its training bars all predate the rule. Spans overlap"
        "<br>between folds because the fold tag selects rows rather than changing values.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=460,
    margin={"l": 90, "t": 140},
)
show_plotly_with_alt(
    fig,
    "Horizontal timeline with one row per fold on a session axis, lowest-numbered fold at the "
    "bottom. Every row below the top is a validation fold: a long dark navy training bar "
    "followed by the shorter amber validation bar it is scored on. The validation windows sit "
    "at different points along the axis and the training bars overlap between rows, because a "
    "fold tag selects rows rather than changing values. A dashed red rule marks where the "
    "holdout opens and a shaded band to its right is the holdout itself. The top row is the "
    "extra fold written for the holdout and has no validation bar: its training bar runs from "
    "the left edge up to the rule and its light grey holdout bar sits inside the band, later "
    "than every validation window. No training bar of any row crosses the rule.",
)

# %% [markdown]
# <a id="c-one-section-per-model-what-it-infers-and-why-it-cannot-see-ahead"></a>
#
# ## C. 每种模型方法各一节：它推断什么，以及为何无法看到未来
#
# 三种方法都读取截至当前的过去窗口，并为窗口末尾的 bar 写出一个数值。窗口按单个标的的 bar 数计量，而该标的的各交易时段首尾相接；
# 因此，如果窗口长度超过当前时段开盘至今的 bar 数，窗口就会跨越隔夜间隔。收益序列本身不会跨夜——`r1m` 在每次开盘时为 null，并在下方窗口中按零处理——
# 但聚合过程不会重启，因此时段早期的 bar 描述中会部分包含前一日下午的数据。
#
# 受影响行的占比为窗口长度除以交易时段长度，值得实际测量而不是直接断言：`bar_of_day` 是一行在其交易时段内的位置，因此 `bar_of_day` 小于窗口长度的行，
# 该行的窗口就跨越了隔夜间隔。生产系统应将每个窗口限制在单个交易时段内。此处保留这一近似，是为了显示采用捷径的代价；而代价会随窗口增长，
# 因此 HAR 拟合窗口选择的是足以识别回归的最短长度，而不是可用的最长长度。

# %%
_bod = validation_rows(df.select("timestamp", "bar_of_day"))
display(
    pl.DataFrame(
        {
            "window": ["signature path", "spectrum", "HAR components", "HAR fit window"],
            "bars": [SIG_WINDOW, FFT_WINDOW, HAR_COMPONENTS[-1], HAR_FIT_WINDOW],
            "share of rows reaching across a session gap": [
                f"{_bod.select((pl.col('bar_of_day') < w).mean()).item():.1%}"
                for w in (SIG_WINDOW, FFT_WINDOW, HAR_COMPONENTS[-1], HAR_FIT_WINDOW)
            ],
        }
    )
)
del _bod

# %% [markdown]
# <a id="c1-har-a-variance-forecast-built-from-three-lengths-of-history"></a>
#
# ### C.1 HAR：基于三种历史长度预测方差
#
# 已实现波动率具有持续性，而且会同时体现于不止一种时间尺度：最近五分钟、十五分钟和一小时内的情况都有信息，但各自表达的内容并不相同。
# 异质自回归模型（HAR，Corsi，2009）是同时利用这三种信息最简单的方法：将下一期已实现方差对按这三种长度计算的已实现方差进行线性回归：
#
# $$RV_{t+1}^{(5)} = c + \beta_5 \, RV_t^{(5)} + \beta_{15} \, RV_t^{(15)} + \beta_{60} \, RV_t^{(60)} + \varepsilon_{t+1}$$
#
# Corsi 原始模型的三个分量对应日、周和月，依据是不同参与者会关注不同长度的历史数据。在分钟网格上，同一依据对应分钟、刻钟和小时，也就是此处的三个分量。
#
# 由此得到两个特征。**预测值**是拟合后方程右侧的结果，代表模型对接下来几分钟方差的判断。**残差**表示上一项判断错了多少——实际已实现方差减去针对该时段作出的预测；
# 两者中残差更有意思，因为较大的正残差意味着近期历史并未预示的方差突然出现，例如新闻发布、流动性事件，或其他持续性信息没有包含的变化。
#
# 期限 $w$ 的已实现方差，是对 $w$ 根位于 $t$ **之前**的 bar 的一分钟收益平方取平均，因此 $t$ 时点的数值不包含 $t$ 这根 bar。


# %%
def build_har_features_intraday(
    r1m: np.ndarray, components: tuple[int, int, int] = HAR_COMPONENTS
) -> dict[str, np.ndarray]:
    """计算 HAR 三种期限各自的已实现方差。

    每个窗口都以 ``t`` 为不包含在内的结束端点，因此 ``t`` 时点的数值只依赖严格早于 ``t`` 的 bar。
    """
    n = len(r1m)
    r2 = r1m**2
    window_5, window_15, window_60 = components

    rv_5 = np.full(n, np.nan)
    rv_15 = np.full(n, np.nan)
    rv_60 = np.full(n, np.nan)

    for t in range(window_60, n):
        rv_5[t] = np.mean(r2[t - window_5 : t])
        rv_15[t] = np.mean(r2[t - window_15 : t])
        rv_60[t] = np.mean(r2[t - window_60 : t])

    return {"rv_5m": rv_5, "rv_15m": rv_15, "rv_60m": rv_60}


# %% [markdown]
# 每根 bar 都会用紧邻其前的一段历史数据重新拟合回归。这正是 A 节所述纪律在当前最细频率上的应用：用于描述 bar $t$ 的系数来自一项最后观测为 bar
# $t-1$ 的回归，因此参数与其所描述的 bar 不会共享信息。若一次重拟合可用观测少于 `HAR_MIN_TRAIN_OBS`，就跳过该次拟合，不会使用剩余数据勉强拟合，
# 对应 bar 保留为 null。
#
# 此处没有编写逐步向前移动拟合窗口的调度逻辑。所有需要拟合模型的案例研究都由 `walk_forward_feature`（位于 `case_studies/utils/temporal.py`）负责调度；
# 它确保拟合特征的两条信息路径——数值由哪些 bar 计算得到，以及参数由哪些 bar 估计得到——
# 都在所描述的 bar 当时或之前结束。本笔记本提供的是 HAR 专属的两部分：如何将一次拟合窗口转换为系数，以及如何用这些系数生成某根 bar 的预测值。
#
# `apply_scope="block"` 负责其中第二部分。GARCH 或 Kalman 滤波器必须从序列起点运行到所描述的 bar，因此执行框架会将从序列起点到当前区块的所有行交给它。
# HAR 预测则是该 bar 自身三个回归变量与系数的点积，不需要任何更早的数据，因此执行框架只会传入当前区块。
# 若在 174,000 根 bar 上每根都重拟合一次，两种范围的差异就不是风格问题：前缀方式每个标的需要处理 1.5e10 行，最后却只保留其中 174,000 行。


# %%
def fit_har_window(block: np.ndarray) -> np.ndarray:
    """用三个分量对下一根 bar 的短期方差进行最小二乘回归。

    ``block`` 是一次重拟合窗口，形状为 ``(fit_window, 4)``：前三列是每根 bar 的三个回归变量，第四列是回归目标，即下一根 bar 的短期方差。
    将目标作为同一数组中的一列传入，才能把拟合限制在调度交给它的窗口内；读取窗口之外的目标，就是使用调度从未授权的观测。
    """
    regressors = np.column_stack([np.ones(len(block)), block[:, :3]])
    target = block[:, 3]
    usable = np.isfinite(target) & np.all(np.isfinite(regressors), axis=1)
    if usable.sum() < HAR_MIN_TRAIN_OBS:
        raise ValueError(
            f"{usable.sum()} usable observations in the refit window, "
            f"below the declared {HAR_MIN_TRAIN_OBS}"
        )
    return np.linalg.lstsq(regressors[usable], target[usable], rcond=None)[0]


def apply_har(beta: np.ndarray, block: np.ndarray) -> np.ndarray:
    """返回区块中每根 bar 的预测值及生成该预测的系数。

    系数与预测值一并保留，因为 D 节会读取系数，以判断拟合倚重三个期限中的哪一个；每根 bar 都有对应系数，原因与每根 bar 都有预测值相同。
    """
    regressors = np.column_stack([np.ones(len(block)), block[:, :3]])
    forecast = np.where(np.all(np.isfinite(regressors), axis=1), regressors @ beta, np.nan)
    return np.column_stack([forecast, np.tile(beta[1:], (len(block), 1))])


# %% [markdown]
# 每次处理一个标的：构造三个回归变量，沿时间滚动拟合，并同时保留系数与特征。函数返回前，系数会压缩为每个标的-交易时段一条记录，
# 因为 D 节考察拟合在数月内如何变化；两千万行系数并不会比五万行提供更多信息。


# %%
def compute_har_per_symbol(
    symbol_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """计算单个标的各交易时段的 HAR 特征和滚动系数。"""
    r1m = symbol_df["r1m"].to_numpy().copy()
    r1m = np.nan_to_num(r1m, nan=0.0)

    har_regs = build_har_features_intraday(r1m)
    rv_5 = har_regs["rv_5m"]
    # 第四列是回归目标：当前 bar 之后那根 bar 的短期方差。它作为同一数组中的一列传入，而非单独作为第二个参数，
    # 因为逐步拟合只会将一个切片传给 `fit_har_window`，没有其他输入；这正是限制拟合范围的方式。
    series = np.column_stack(
        [rv_5, har_regs["rv_15m"], har_regs["rv_60m"], np.append(rv_5[1:], np.nan)]
    )

    emitted = walk_forward_feature(
        series,
        # 这是单个标的且已排序的 bar：下方调用方会按标的分区并按时间戳排序，这样执行框架才能自行检查并拒绝不符合要求的调用，而不必盲目信任调用方。
        timestamps=symbol_df["timestamp"],
        burnin=HAR_BURNIN,
        refit_every=HAR_REFIT_EVERY,
        window=HAR_FIT_WINDOW,
        fit=fit_har_window,
        apply=apply_har,
        apply_scope="block",
        n_features=4,
        # 窗口太短、无法识别回归，说明该标的这段历史数据不足，而非笔记本运行失败。对应 bar 保留 null，逐步拟合继续执行下一次重拟合。
        on_fit_error="skip",
    )
    har_forecast, har_betas = emitted[:, 0], emitted[:, 1:]

    # 残差表示前一根 bar 的预测错了多少，因此从输出列中读取，而不是在逐步拟合过程中计算：`har_residual[t] = rv_5[t] - forecast[t-1]`。
    # 只有当前和前一根 bar 都有预测值时，残差才存在——若当前 bar 跳过了自身拟合，就没有可用于评判的系数；被替换的循环也采用这条规则。
    previous_forecast = np.concatenate([[np.nan], har_forecast[:-1]])
    har_residual = np.where(
        np.isfinite(har_forecast) & np.isfinite(previous_forecast),
        rv_5 - previous_forecast,
        np.nan,
    )

    features = pl.DataFrame(
        {
            "timestamp": symbol_df["timestamp"],
            "symbol": symbol_df["symbol"],
            "har_rv5_pred": har_forecast,
            "har_residual": har_residual,
        }
    )

    betas = (
        pl.DataFrame(
            {
                "timestamp": symbol_df["timestamp"],
                "symbol": symbol_df["symbol"],
                "session_date": symbol_df["session_date"],
                "bar_of_day": symbol_df["bar_of_day"],
                "beta_5": har_betas[:, 0],
                "beta_15": har_betas[:, 1],
                "beta_60": har_betas[:, 2],
            }
        )
        .filter(pl.col("bar_of_day") == pl.col("bar_of_day").max().over("session_date"))
        .drop("bar_of_day")
        .with_columns(pl.col("^beta_.*$").fill_nan(None))
        .drop_nulls(["beta_5", "beta_15", "beta_60"])
    )

    return features, betas


# %%
symbols = df["symbol"].unique().sort().to_list()
har_results = []
beta_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    result, betas = compute_har_per_symbol(sym_df)
    har_results.append(result)
    beta_results.append(betas)
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        print(f"  HAR: {i + 1}/{len(symbols)} symbols processed")

har_df = pl.concat(har_results)
har_beta_df = pl.concat(beta_results)
del har_results, beta_results

for c in ["har_rv5_pred", "har_residual"]:
    har_df = har_df.with_columns(pl.col(c).fill_nan(None))

print(
    f"HAR: {har_df['har_rv5_pred'].drop_nulls().len():,} forecasts on {har_df.height:,} bars, "
    f"from {har_beta_df.height:,} retained fits."
)

# %% [markdown]
# 没有一组系数可以代表整个模型：模型每根 bar 都会重新拟合，因此应查看这些拟合结果的分布。下方的中位数显示拟合倚重三个期限中的哪一个，
# 系数之和表示模型预期下一期还能保留多少方差冲击。与此处其他统计结果一样，它们都在验证行上计算。

# %%
display(
    validation_rows(har_beta_df).select(
        pl.col("beta_5", "beta_15", "beta_60").median().round(4).name.suffix("_median"),
        (pl.col("beta_5") + pl.col("beta_15") + pl.col("beta_60"))
        .median()
        .round(4)
        .alias("persistence_median"),
        pl.len().alias("fits"),
    )
)

# %% [markdown]
# **该预测是无约束的线性外推，结果也体现了这一点。** HAR 对方差进行回归，模型中没有任何约束可确保预测非负。
# 当某个标的的已实现方差大幅超出拟合所用的过去窗口范围——例如个股事件、财报跳空或停牌——回归就会进行外推，预测值可能低于零。
# 下方以分位数而非均值和标准差汇报分布，因为少量这类观测会主导后两者，使其无法提供可用描述。对方差取对数建模是常见的解决办法；
# 此处保留无约束预测，是为了让这种失效方式显现出来，而不是被静默裁剪。

# %%
_fc = validation_rows(har_df.select("timestamp", "har_rv5_pred"))["har_rv5_pred"].drop_nulls()
display(
    pl.DataFrame(
        {
            "statistic": [
                "rows",
                "1st percentile",
                "median",
                "99th percentile",
                "minimum",
                "share below zero",
            ],
            "value": [
                f"{len(_fc):,}",
                f"{_fc.quantile(0.01):.3e}",
                f"{_fc.median():.3e}",
                f"{_fc.quantile(0.99):.3e}",
                f"{_fc.min():.3e}",
                f"{(_fc < 0).mean():.2%}",
            ],
        }
    )
)
del _fc

# %% [markdown]
# **图 F2** 展示拟合模型实际推断出的内容。图中仅使用验证行，将预测值与其预测的已实现方差对照，并标出相邻验证窗口之间的边界。
# 两条序列都是每个交易时段内跨标的计算的中位数，因为单个标的一分钟已实现方差噪声过大，无法直接观察长达一年的变化。
#
# 已实现序列不是从其他地方读取的，而是由本笔记本的输出重构得到，因为 `har_residual[t] = rv_5[t] - har_forecast[t-1]` 可改写为
# `rv_5[t] = har_forecast[t-1] + har_residual[t]`。按这种方式还原两列，也能检查它们是否符合 docstring 所述含义。

# %%
har_view = (
    validation_rows(har_df.select("timestamp", "symbol", "har_rv5_pred", "har_residual"))
    .sort(["symbol", "timestamp"])
    .with_columns(realized=pl.col("har_rv5_pred").shift(1).over("symbol") + pl.col("har_residual"))
    .with_columns(session=pl.col("timestamp").dt.date())
    .group_by("session")
    .agg(
        pl.col("har_rv5_pred").median().alias("forecast"),
        pl.col("realized").median().alias("realized"),
    )
    .sort("session")
)
print(f"Validation sessions drawn: {len(har_view):,}")

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=har_view["session"],
        y=har_view["realized"],
        mode="lines",
        name="Realized 5-bar variance",
        line={"color": COLORS["blue"], "width": 1.5},
    )
)
fig.add_trace(
    go.Scatter(
        x=har_view["session"],
        y=har_view["forecast"],
        mode="lines",
        name="HAR forecast",
        line={"color": COLORS["amber"], "width": 2},
    )
)
for s in sorted(splits, key=lambda s: pd.Timestamp(s["val_start"]))[1:]:
    fig.add_vline(
        x=pd.Timestamp(s["val_start"]).isoformat(),
        line_dash="dot",
        line_color=COLORS["neutral"],
    )
fig.update_layout(
    title=(
        "The HAR forecast tracks realized variance closely and overshoots its peaks"
        "<br><sup>Cross-sectional median across symbols per session, validation rows only."
        "<br>Each dotted rule is a boundary between consecutive validation windows. Both series"
        "<br>are means of squared one-minute log returns.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="Mean squared 1-minute log return",
    height=440,
    margin={"t": 120},
)
show_plotly_with_alt(
    fig,
    "Two lines over validation sessions on a shared axis of mean squared one-minute log return. "
    "A thin dark navy line is realized 5-bar variance, spiky, with occasional tall isolated "
    "peaks. A thicker amber line is the HAR forecast, tracking the same path closely and rising "
    "above the navy line at every peak. A single dotted vertical rule near the middle is the "
    "boundary between the two consecutive validation windows.",
)

# %% [markdown]
# <a id="c2-a-rolling-spectrum-of-volume-and-of-variance"></a>
#
# ### C.2 成交量与方差的滚动频谱
#
# 日内活动具有重复性：开盘时成交量较大，日间逐渐减少，临近收盘时又增加，这种形状在每个交易时段重复；波动率也会聚集在其自身的频率上。
# 对截至当前的过去窗口进行傅里叶变换，可以衡量近期活动在不同重复频率上的分布，由此得到条件特征——它们不是方向预测，而是描述当前属于哪种市场时段。
#
# 每个窗口会生成四个数值。**频谱能量**表示去掉水平值后整体变化的强度。**主导周期**是承载最多变化能量的重复长度，以 bar 数表示。
# **频谱熵**表示变化在不同频率间分布得有多均匀：某一种节奏占主导时熵较低，窗口接近噪声时熵较高。**低频占比**是周期长于
# `FFT_LOW_FREQ_PERIOD` 根 bar 的部分，用于区分活动缓慢漂移与分钟级的频繁波动。
#
# 每个窗口都以 $t$ 为不包含在内的结束端点，因此所描述的 bar 本身及其之后的数据都不会进入该 bar 的频谱。


# %%
def rolling_fft_features(
    signal: np.ndarray,
    window: int = FFT_WINDOW,
    low_frequency_period: int = FFT_LOW_FREQ_PERIOD,
) -> dict[str, np.ndarray]:
    """计算 *signal* 每个截至当前的过去窗口的功率谱，并提取四项描述量。"""
    n = len(signal)
    spectral_energy = np.full(n, np.nan)
    dominant_period = np.full(n, np.nan)
    spectral_entropy = np.full(n, np.nan)
    low_freq_ratio = np.full(n, np.nan)

    for t in range(window, n):
        segment = signal[t - window : t]

        if np.all(np.isnan(segment)) or np.nanstd(segment) < 1e-12:
            continue

        seg_clean = np.nan_to_num(segment, nan=0.0)
        seg_clean = seg_clean - seg_clean.mean()

        fft_vals = np.fft.rfft(seg_clean)
        power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(window)

        total_power = np.sum(power[1:])
        if total_power <= 0:
            continue

        spectral_energy[t] = total_power

        dom_idx = np.argmax(power[1:]) + 1
        if freqs[dom_idx] > 0:
            dominant_period[t] = 1.0 / freqs[dom_idx]

        p_norm = power[1:] / total_power
        p_norm = p_norm[p_norm > 0]
        spectral_entropy[t] = -np.sum(p_norm * np.log(p_norm))

        low_mask = freqs[1:] < (1.0 / low_frequency_period)
        if low_mask.any():
            low_freq_ratio[t] = np.sum(power[1:][low_mask]) / total_power

    return {
        "spectral_energy": spectral_energy,
        "dominant_period": dominant_period,
        "spectral_entropy": spectral_entropy,
        "low_freq_ratio": low_freq_ratio,
    }


# %% [markdown]
# 每个标的上会针对两种不同信号分别运行该变换。成交量回答近期活动模式有多规律；收益平方则以相同方式描述波动率。
# 原始股数在一个交易时段内可能相差数个数量级，因此先对成交量取对数，否则频谱会被少数成交量最大的 bar 主导。


# %%
def compute_fft_per_symbol(
    symbol_df: pl.DataFrame,
    window: int = FFT_WINDOW,
) -> pl.DataFrame:
    """计算单个标的成交量和收益平方的截至当前过去窗口的频谱特征。"""
    vol_raw = symbol_df["volume"].to_numpy().astype(float)
    vol_signal = np.log1p(np.clip(vol_raw, 0, None))

    r1m = symbol_df["r1m"].to_numpy().copy()
    r2_signal = np.nan_to_num(r1m, nan=0.0) ** 2

    vol_fft = rolling_fft_features(vol_signal, window=window)
    r2_fft = rolling_fft_features(r2_signal, window=window)

    return pl.DataFrame(
        {
            "timestamp": symbol_df["timestamp"],
            "symbol": symbol_df["symbol"],
            "vol_spectral_energy": vol_fft["spectral_energy"],
            "vol_dominant_period": vol_fft["dominant_period"],
            "vol_spectral_entropy": vol_fft["spectral_entropy"],
            "vol_low_freq_ratio": vol_fft["low_freq_ratio"],
            "rv_spectral_energy": r2_fft["spectral_energy"],
            "rv_dominant_period": r2_fft["dominant_period"],
            "rv_spectral_entropy": r2_fft["spectral_entropy"],
            "rv_low_freq_ratio": r2_fft["low_freq_ratio"],
        }
    )


# %%
fft_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    fft_results.append(compute_fft_per_symbol(sym_df, window=FFT_WINDOW))
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        print(f"  FFT: {i + 1}/{len(symbols)} symbols processed")

fft_df = pl.concat(fft_results)
del fft_results

fft_feature_cols = [c for c in fft_df.columns if c not in ["timestamp", "symbol"]]
for c in fft_feature_cols:
    fft_df = fft_df.with_columns(pl.col(c).fill_nan(None))

print(f"FFT: {fft_df['vol_spectral_energy'].drop_nulls().len():,} of {fft_df.height:,} bars.")

# %% [markdown]
# <a id="c3-path-signatures-which-moved-first-price-or-flow"></a>
#
# ### C.3 路径签名：价格和订单流谁先变动
#
# 本案例研究关注的微观结构问题是订单流领先价格，还是价格领先订单流。这个区别很重要：价格变动前先出现订单流，符合知情交易的表现；
# 价格变动先于订单流，则更像流动性在追逐价格；这两种情况对下一分钟是否延续有相反含义。
#
# **路径签名**用于概括多维路径，同时保留各维度的变动先后顺序。对截至当前的过去窗口，取价格、带符号成交量占比和成交笔数三个序列，
# 并将其视为在三个维度上运行的一条路径。签名由该路径的一系列迭代积分构成。深度 2 截断后的 $d + d^2$ 个数值对应一条 $d$ 维路径：
# $d$ 个净位移，每个维度一个，另有 $d^2$ 个交叉项。
#
# 关键在交叉项。$S^{i,j}$ 累积维度 $j$ 的变动，并按维度 $i$ 已经走过的距离加权，因此当 $i$ 先变动时该项会较大。
# `sig2_svs_ret` 较大表示订单流先于价格变动；`sig2_ret_svs` 较大则表示价格先动。二者之差表达了该问题所关注的不对称性；
# 相关系数或滞后回归都无法以这种方式将其汇总为一个数值。
#
# 深度为 2 时存在闭式形式，因此无需依赖库。


# %%
def compute_depth2_signature(path: np.ndarray) -> np.ndarray:
    """计算形状为 ``(T, d)`` 的路径的深度 2 截断签名。

    返回 ``d`` 个净位移，后接 ``d * d`` 个迭代积分
    ``S^{i,j} = int int_{s<t} dX^i_s dX^j_t``，并按行优先顺序展平。

    采样点之间的路径是分段线性的，因此一对增量会以两种方式贡献给 ``S^{i,j}``：此前完整区间上的 ``dX^i_s dX^j_t``（``s < t``），
    以及每个区间位于自身对角线下方的半段，即 ``0.5 dX^i_t dX^j_t``。若删除第二部分，得到的就是严格滞后双重求和，而非路径签名；
    这也能从对角项看出：没有第二部分时，下方恒等式不成立，且当增量部分抵消时 ``S^{i,i}`` 会变为负值。
    """
    T, d = path.shape
    increments = np.diff(path, axis=0)

    sig1 = path[-1] - path[0]

    sig2 = np.zeros((d, d))
    cumsum = np.zeros(d)
    for t in range(len(increments)):
        sig2 += np.outer(cumsum, increments[t]) + 0.5 * np.outer(increments[t], increments[t])
        cumsum += increments[t]

    return np.concatenate([sig1, sig2.ravel()])


# %% [markdown]
# 任意路径的深度 2 签名都满足两个恒等式；正是它们能够说明实现计算的是真正的路径签名，而非相似的其他量。对角项只由净位移决定：
# $S^{i,i} = \frac{1}{2}(\Delta X^i)^2$，因此非负；而 shuffle 关系
# $S^{i,j} + S^{j,i} = \Delta X^i \Delta X^j$ 表明对称部分不包含超出深度 1 的信息，因此值得读取的是*反对称*部分。

# %%
_rng = np.random.default_rng(0)
for _trial in range(20):
    _p = np.cumsum(_rng.standard_normal((30, 3)), axis=0)
    _sig = compute_depth2_signature(_p)
    _s1, _s2 = _sig[:3], _sig[3:].reshape(3, 3)
    assert np.allclose(np.diag(_s2), 0.5 * _s1**2), (
        "depth-2 diagonal is not half the squared net move"
    )
    assert np.allclose(_s2 + _s2.T, np.outer(_s1, _s1)), "depth-2 shuffle identity fails"
print("Depth-2 signature identities hold on 20 random 3-dimensional paths.")


# %%
def _window_normalize(x: np.ndarray) -> np.ndarray:
    """使用窗口自身的均值和标准差进行中心化与缩放。"""
    s = np.std(x)
    if s < 1e-12:
        return x - np.mean(x)
    return (x - np.mean(x)) / s


# %% [markdown]
# 三个维度的尺度相差很大：对数收益约为 $10^{-4}$，成交量占比介于 -1 和 1 之间，成交笔数则达到数百。直接对原始路径计算签名，
# 得到的会是这些尺度的描述，而非路径形状。因此，构造路径前先使用每个窗口**自身**的均值和标准差进行标准化。
# 这样签名就不会依赖任何全样本统计量：每个窗口的尺度来自它自身，而不是来自按标的历史数据估计出的常数；后者正是 A 节讨论的泄漏方式。


# %%
def compute_signatures_per_symbol(
    symbol_df: pl.DataFrame,
    window: int = SIG_WINDOW,
) -> pl.DataFrame:
    """计算（收益、带符号成交量占比、成交笔数）路径的滚动深度 2 签名。"""
    r1m = symbol_df["r1m"].to_numpy().copy()
    svs = symbol_df["signed_vol_share"].to_numpy().copy()
    trades = symbol_df["total_trades"].to_numpy().astype(float).copy()

    r1m = np.nan_to_num(r1m, nan=0.0)
    svs = np.nan_to_num(svs, nan=0.0)
    trades = np.nan_to_num(trades, nan=0.0)

    n = len(r1m)
    d = 3
    n_features = d + d * d

    sig_features = np.full((n, n_features), np.nan)

    for t in range(window, n):
        seg_r = np.cumsum(_window_normalize(r1m[t - window : t]))
        seg_svs = np.cumsum(_window_normalize(svs[t - window : t]))
        seg_trades = np.cumsum(_window_normalize(trades[t - window : t]))

        path = np.column_stack([seg_r, seg_svs, seg_trades])

        if np.all(np.abs(np.diff(path, axis=0)) < 1e-12):
            continue

        sig_features[t] = compute_depth2_signature(path)

    dims = ["ret", "svs", "trd"]
    col_names = [f"sig1_{name}" for name in dims]
    col_names += [f"sig2_{name_i}_{name_j}" for name_i in dims for name_j in dims]

    result = {
        "timestamp": symbol_df["timestamp"],
        "symbol": symbol_df["symbol"],
    }
    for k, col_name in enumerate(col_names):
        result[col_name] = sig_features[:, k]

    return pl.DataFrame(result)


# %%
sig_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    sig_results.append(compute_signatures_per_symbol(sym_df, window=SIG_WINDOW))
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        print(f"  Signatures: {i + 1}/{len(symbols)} symbols processed")

sig_df = pl.concat(sig_results)
del sig_results

sig_feature_cols = [c for c in sig_df.columns if c not in ["timestamp", "symbol"]]
for c in sig_feature_cols:
    sig_df = sig_df.with_columns(pl.col(c).fill_nan(None))

print(f"Signatures: {sig_df['sig1_ret'].drop_nulls().len():,} of {sig_df.height:,} bars.")

# %% [markdown]
# <a id="c4-withholding-the-future-changes-nothing"></a>
#
# ### C.4 截去未来数据后结果不变
#
# 到目前为止，关于这三种方法的所有论述都声称：$t$ 时点的数值仅是 $t$ 之前 bar 的函数。笔记本不能只靠与自身一致来证明这一点，
# 因此下方检查会使用不同输入重新计算特征：用同一段代码处理一个在留出边界处截止的面板。若任何窗口、拟合或标准化读取了未来数据，
# 截短面板就会改变两次运行共有行上的数值。
#
# 检查只使用三个标的，而非整个候选范围，因为该性质取决于代码，而非样本；三个标的足以暴露差异。此处要求精确相等，不设容差，
# 因为两次计算使用的是相同 bar 上的相同算术运算。

# %%
_check_symbols = symbols[:3]
_full = (
    har_df.join(fft_df, on=["timestamp", "symbol"], how="inner")
    .join(sig_df, on=["timestamp", "symbol"], how="inner")
    .filter(pl.col("symbol").is_in(_check_symbols) & (pl.col("timestamp") < HOLDOUT_START))
    .sort(["symbol", "timestamp"])
)
_truncated_parts = []
for sym in _check_symbols:
    _sym = df.filter((pl.col("symbol") == sym) & (pl.col("timestamp") < HOLDOUT_START)).sort(
        "timestamp"
    )
    _h, _ = compute_har_per_symbol(_sym)
    _truncated_parts.append(
        _h.join(compute_fft_per_symbol(_sym, window=FFT_WINDOW), on=["timestamp", "symbol"]).join(
            compute_signatures_per_symbol(_sym, window=SIG_WINDOW), on=["timestamp", "symbol"]
        )
    )
_truncated = (
    pl.concat(_truncated_parts)
    .with_columns(
        [pl.col(c).fill_nan(None) for c in _full.columns if c not in ("timestamp", "symbol")]
    )
    .sort(["symbol", "timestamp"])
    .select(_full.columns)
)
assert _truncated.equals(_full), (
    "a feature moved when the panel was truncated at the holdout boundary: something reads ahead"
)
print(
    f"{_full.height:,} rows on {len(_check_symbols)} symbols recomputed from a panel ending "
    f"{HOLDOUT_START.date()}; every value identical."
)
# 保留分钟面板自身的决策时点，因为 E 节的覆盖检查要比较面板提供了什么以及产物实际包含什么。此处从 `df` 提取，而不是从特征帧提取，
# 正是为了保留二者的区别：差异恰好是预热行；若检查两侧都读取特征帧，就是在拿同一帧和自身比较。
PANEL_TS = set(df["timestamp"].unique().to_list())
del _full, _truncated, _truncated_parts, df

# %% [markdown]
# <a id="d-fit-stability-across-folds"></a>
#
# ## D. 跨折拟合稳定性
#
# 三种方法中只有一种包含需要估计的参数，而且它每根 bar 都会重新拟合，因此“窗口滚动时参数如何变化”需要看参数分布，而非每折各三个数值。
# **图 F3** 在验证行上展示该分布，每个折的每个分量对应一个箱形图。
#
# 需要关注的是：若某个分量在每个折中的系数都明显偏离零，它就在承载预测；若某个分量以零为中心，说明它代表的期限在当前频率下没有增加信息——
# 这是关于*采样频率*的判断，而不是关于 HAR 模型本身的结论；若使用日线 bar，结果可能不同。若各折的箱形图变化剧烈，就说明需要比逐折拟合更频繁地重拟合；
# 但此处已经每根 bar 都重拟合，因此该图要回答的是：三个期限是否值得继续作为不同特征列保留。
#
# 滚动回归对方差没有约束，因此少数拟合系数会达到三位数，分布尾部远超可读范围。为此，须线画在第 5 和第 95 百分位处，副标题也会注明这一点。

# %%
beta_long = validation_rows(
    har_beta_df.select("timestamp", "symbol", "beta_5", "beta_15", "beta_60")
).unpivot(
    index=["fold"],
    on=["beta_5", "beta_15", "beta_60"],
    variable_name="component",
    value_name="coefficient",
)

beta_summary = (
    beta_long.group_by(["fold", "component"])
    .agg(
        pl.col("coefficient").quantile(0.05).alias("p05"),
        pl.col("coefficient").quantile(0.25).alias("q25"),
        pl.col("coefficient").median().alias("median"),
        pl.col("coefficient").quantile(0.75).alias("q75"),
        pl.col("coefficient").quantile(0.95).alias("p95"),
        pl.len().alias("fits"),
    )
    .sort(["component", "fold"])
)
print(
    f"{beta_summary['fits'].sum():,} retained fits across "
    f"{beta_summary['fold'].n_unique()} folds, summarised in the figure below."
)

# %%
fig = go.Figure()
_component_colors = {
    "beta_5": COLORS["amber"],
    "beta_15": COLORS["copper"],
    "beta_60": COLORS["slate"],
}
for component, color in _component_colors.items():
    part = beta_summary.filter(pl.col("component") == component).sort("fold")
    fig.add_trace(
        go.Box(
            x=part["fold"].cast(pl.Utf8),
            lowerfence=part["p05"],
            q1=part["q25"],
            median=part["median"],
            q3=part["q75"],
            upperfence=part["p95"],
            name=component,
            marker_color=color,
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    title=(
        "The short-horizon component carries the volatility fit in every fold"
        "<br><sup>Distribution of the rolling regression coefficients, one fit retained per"
        "<br>symbol-session, on validation rows. Boxes span the quartiles and whiskers the"
        "<br>5th to 95th percentiles; the unconstrained fit has tails well beyond them.</sup>"
    ),
    xaxis_title="Fold",
    yaxis_title="Rolling regression coefficient",
    boxmode="group",
    height=440,
    margin={"t": 120},
)
show_plotly_with_alt(
    fig,
    "Grouped box plots with one group of three boxes per fold along the horizontal axis, "
    "coloured amber, copper and slate for the 5-, 15- and 60-minute components. A dashed rule "
    "marks zero. In every fold the amber 5-minute box sits highest and above the rule, while the "
    "copper and slate boxes for the two longer horizons sit lower and straddle it. Boxes span "
    "the quartiles and the whiskers the 5th to 95th percentiles.",
)

# %% [markdown] tags=["results"]
# <a id="what-the-coefficient-distributions-say"></a>
#
# ### 系数分布说明了什么
#
# 上图按折展示了每个分量拟合结果中间一半的范围。应比较三个中位数，而不把它们视为孤立水平值：三期限分解是否值得保留为特征列，
# 取决于在回归已经包含最短期限后，两个较长期限是否仍能与零区分，以及两个折的结论是否一致。持续性指标——三个中位数之和——表示模型预期下一期还能保留多少方差冲击；
# 数值接近 1 表示方差近似随机游走，明显低于 1 则表示模型预期方差会在数分钟内衰减。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 汇总并输出
#
# 将三组特征按面板键关联，删除所有方法都无法生成数值的预热行，为结果标记 B 节解析出的折，并一次性写出。

# %%
temporal_df = har_df.join(fft_df, on=["timestamp", "symbol"], how="inner")
temporal_df = temporal_df.join(sig_df, on=["timestamp", "symbol"], how="inner")
del har_df, fft_df, sig_df

meta_cols = ["timestamp", "symbol"]
temporal_feature_cols = [c for c in temporal_df.columns if c not in meta_cols]

for col in temporal_feature_cols:
    temporal_df = temporal_df.with_columns(pl.col(col).fill_nan(None))

warmup_cols = ["har_rv5_pred", "vol_spectral_energy", "sig1_ret"]
temporal_clean = temporal_df.drop_nulls(subset=warmup_cols)
print(
    f"{len(temporal_feature_cols)} features on {temporal_clean.height:,} rows; "
    f"{temporal_df.height - temporal_clean.height:,} warm-up rows dropped."
)
del temporal_df

for col in temporal_feature_cols:
    temporal_clean = temporal_clean.with_columns(
        pl.when(pl.col(col).is_infinite()).then(None).otherwise(pl.col(col)).alias(col)
    )

# %% [markdown]
# 下方统计特征块的内容时只使用验证行，因此不会描述留出期。传给下游之前，值得先检查各列的取值范围：签名项按构造使用共同尺度，频谱能量则没有；
# 对尺度敏感的模型需要由建模阶段进行标准化，而不是在此处处理。

# %%
_n = len(temporal_feature_cols)
_stats = (
    validation_rows(temporal_clean)
    .select(
        [pl.col(c).count().alias(f"n_{c}") for c in temporal_feature_cols]
        + [pl.col(c).median().alias(f"med_{c}") for c in temporal_feature_cols]
        + [
            (pl.col(c).quantile(0.95) - pl.col(c).quantile(0.05)).alias(f"spr_{c}")
            for c in temporal_feature_cols
        ]
    )
    .row(0)
)
display(
    pl.DataFrame(
        {
            "feature": temporal_feature_cols,
            "rows with a value": [f"{v:,}" for v in _stats[:_n]],
            "median": [f"{v:.3g}" for v in _stats[_n : 2 * _n]],
            "width of the 5th to 95th percentile range": [f"{v:.3g}" for v in _stats[2 * _n :]],
        }
    )
)
del _stats

# %% [markdown]
# 这些特征与标签以及第 8 章特征块使用相同的键，因此三者无需重命名即可关联。下方的交集就是模型实际收到的行数，也是后续应采用的行数：
# 若该值低于本笔记本自身的行数，差额就是另外两者中至少有一者未包含的行。

# %%
labels_path = LABELS_DIR / f"{PRIMARY_LABEL}.parquet"
features_path = FEATURES_DIR / "financial.parquet"

labels_keys = pl.scan_parquet(labels_path).select("timestamp", "symbol").collect()
temporal_keys = temporal_clean.select("timestamp", "symbol")
join_rows = {"labels": labels_keys.height, "this notebook": temporal_keys.height}
joined = temporal_keys.join(labels_keys, on=["timestamp", "symbol"], how="inner")
if features_path.exists():
    features_keys = pl.scan_parquet(features_path).select("timestamp", "symbol").collect()
    join_rows["financial features"] = features_keys.height
    joined = joined.join(features_keys, on=["timestamp", "symbol"], how="inner")
    del features_keys
join_rows["all of them"] = joined.height
display(
    pl.DataFrame(
        {
            "frame": list(join_rows),
            "rows": [f"{v:,}" for v in join_rows.values()],
        }
    )
)
del labels_keys, temporal_keys, joined

# %% [markdown]
# <a id="the-artifact-carries-no-fold-column-and-why-that-is-the-correct-shape-here"></a>
#
# ### 产物不含折列，为何这种形状才正确
#
# 看起来最直接的写法，是每个（bar，fold）占一行：为每行标记包含它的所有逐步向前验证窗口，使下游读取方可以请求折 1 并得到折 1 的行。
# 对每折只拟合一次的模型而言，这确实是唯一正确的形状，因为同一根 bar 在不同折的参数下确实会有不同取值——在重拟合调度取代折划分成为估计边界之前，
# 所有案例研究都采用这种写法。
#
# 但这不适用于此处；在任何计算开始前，A 节已经说明原因：**这三种方法都不按折估计参数。** HAR 每根 bar 都使用紧邻其前的一段数据重新拟合，
# 傅里叶变换和路径签名则完全不估计参数。无论哪个折读取，同一根 bar 的 22 个特征值都相同。
#
# 因此，折列只会成为行筛选标记，而下游读取方已有更合适的筛选方式。`split_frames` 会先按**当前拟合标签**的 `train_start .. train_end` 和
# `val_start .. val_end` 筛选数据集，然后才读取时间特征；无论如何都是由日期边界筛选。再写入折标签，只会让每一行按折重复，以重复表达日期已经确定的内容。
#
# 由此得到两点；第二点更值得展开说明。
#
# 1. **产物行数减半。** 20,010,985 个键对应的 40,110,414 行变为 20,010,985 行；下方收窄列后，存储空间从 6.2 GB 降为 1.5 GB。
#    从此处开始的每个阶段都会加载该产物，`06_linear` 拟合时也会持有它。
# 2. **此阶段写入的折标签只能对应一个标签。** 一行所标记的折必须来自某个标签的切分；本案例研究配置了四个期限不同的标签，因此它们对训练窗口结束位置的定义并不一致。
#    输出四者的并集可以覆盖所有标签，但相应标签就不再符合任何单一标签的区间几何。完全不写折标签，才能让各标签自身的边界成为选择其所需行的唯一依据。
#
# 特征以 `Float32` 存储。它们是最终存储值，而非累加器：每个特征都以双精度计算后只写出一次，因此误差仅来自表示精度，格式的相对误差上限为 6e-08。
# 标签仍使用 `Float64`。此处测量的秩相关量级为 1e-03，6e-08 不会影响到该量级。

# %%
FEATURE_COLS = [c for c in temporal_clean.columns if c not in ("timestamp", "symbol")]
temporal_out = temporal_clean.with_columns(
    [pl.col(c).cast(pl.Float32) for c in FEATURE_COLS if temporal_clean.schema[c] == pl.Float64]
)
print(
    f"{temporal_out.height:,} rows, one per (timestamp, symbol), "
    f"{len(FEATURE_COLS)} features stored as Float32."
)

# %% [markdown]
# 下方检查这个产物是否能回答下游读取方会提出的问题。对每个已配置目标和每个折，取出目标在训练窗口和验证窗口中要求的决策时点，并分别询问两个问题。
# **它是否存在于面板中**——没有报价的 bar 不会产生特征，也永远无法产生；这里报告数量，而不将其作为断言。
# **它是否存在于产物中**——每一个存在于面板中的所需时点都必须出现在产物中，因为目标要求但产物未包含的决策时点，正是三阶段之后出现覆盖失败却找不到明显原因的缺陷。
#
# 删除折列后，第二个问题就完整表达了检查目标。若产物带有标签，此单元还必须检查折标签；一行虽然存在，但若标记为其他折，对所需折而言仍算缺失。
# 现在没有标签与日期边界发生冲突，因此此处只检查覆盖情况。
#
# 对照中的面板一侧使用分钟面板，而非特征帧。若两侧都读取特征帧，两个数量会按构造必然相同，下方断言也就不可能失败——这正是该单元过去的做法。
# 两者之间的差异来自预热：最早几个标的的前 `HAR_BURNIN` 根 bar 尚无拟合结果，因此会被删除；这些时点虽然被目标要求且存在于面板中，却不在产物里。
# 缺失行应当只构成一个前缀，因此此处断言：产物未携带的每个决策时点都早于产物中的第一根 bar。若之后任意位置出现缺口，就是此检查要捕获的失败。

# %%
written_ts = set(temporal_out["timestamp"].unique().to_list())
ARTIFACT_START = temporal_out["timestamp"].min()
uncarried: set = set()
coverage_rows = []
for label, label_split in label_splits.items():
    label_ts = (
        pl.scan_parquet(LABELS_DIR / f"{label}.parquet")
        .select("timestamp")
        .unique()
        .collect()["timestamp"]
        .sort()
    )
    for s in label_split:
        for window, start_key, end_key in (
            ("train", "train_start", "train_end"),
            ("validation", "val_start", "val_end"),
        ):
            start, end = pd.Timestamp(s[start_key]), pd.Timestamp(s[end_key])
            asked = label_ts.filter((label_ts >= start) & (label_ts <= end)).to_list()
            available = [t for t in asked if t in PANEL_TS]
            missing = [t for t in available if t not in written_ts]
            uncarried.update(missing)
            coverage_rows.append(
                {
                    "label": label,
                    "fold": s["fold"],
                    "window": window,
                    "decision times asked for": len(asked),
                    "in the panel": len(available),
                    "in the artifact": len(available) - len(missing),
                    "lost to warm-up": len(missing),
                }
            )
coverage = pl.DataFrame(coverage_rows)
display(coverage.sort(["label", "fold", "window"]))
_late = sorted(t for t in uncarried if t >= ARTIFACT_START)
assert not _late, (
    f"{len(_late):,} decision times between {_late[0]} and {_late[-1]} are in the panel and not "
    "in the artifact, after the artifact has started: this is a hole rather than a warm-up"
)
print(
    f"Every fold window of all {len(label_splits)} configured targets is carried by the artifact "
    f"from {ARTIFACT_START} on; {len(uncarried):,} earlier decision times are lost to the "
    f"{HAR_BURNIN}-bar warm-up."
)
del written_ts, PANEL_TS, uncarried

# %% [markdown]
# 写出操作通过 `write_model_based` 完成，所有第 04 阶段笔记本都需要的防护检查集中在这里：键列存在且非 null、没有重复键、每个声明的特征列至少有一个值，
# 以及将面板几何结构——各列从何处开始有值、到何处结束——记录在侧车文件中。本笔记本过去自行执行的重复键检查已包含在其中，因此下方不再重复。
#
# 侧车文件记录产物数值的摘要、行数、键列，以及其来源数据的摘要。摘要基于内容而非文件字节，因此行顺序和 Parquet 元数据不会改变摘要，
# 任何特征值变化都会改变摘要。此处有两类输入写入 `inputs`。第一类是分钟面板，这是显而易见的来源：每个特征值都由它计算得出。
# 第二类是每个已配置目标所对应的决策时点集合——不是标签值，标签值不会进入任何特征；写入的是时间线，因为它决定了折边界。
# 若某目标的决策时点发生变化，该产物随之写出的 `fold` 列也会变化。
#
# 尽管现在不再写入折列，时间线摘要仍保留在 `inputs` 中。它们仍决定哪些 bar 必须被覆盖——上方的覆盖检查正是依据它们运行——
# 因此若某目标的决策时点变化，该产物可能不再能满足该目标的需求，侧车文件必须记录这一点。

# %%
record = write_model_based(
    temporal_out,
    OUTPUT_DIR / "model_based.parquet",
    keys=["timestamp", "symbol"],
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    # 不写折列，原因见上文。`write_model_based` 会拒绝同时传入 `expected_folds`，而不是忽略该参数，确保这两项约定不会相互偏离。
    fold_column=None,
    written_by="case_studies/nasdaq100_microstructure/04_model_based_features.py",
    inputs={
        "load_nasdaq100_bars": RAW_DIGEST,
        **{f"timeline/{label}": digest for label, digest in label_timeline_digest.items()},
    },
)
print(f"Wrote features/model_based.parquet, digest {record['digest']}, {record['n_rows']:,} rows")

# %%
_written = pl.scan_parquet(OUTPUT_DIR / "model_based.parquet")
_written_schema = _written.collect_schema()
assert _written.select(pl.len()).collect().item() == temporal_out.height
assert "fold" not in _written_schema.names(), (
    "the artifact carries a fold column: a reader would select rows by a tag rather than by the "
    "boundaries of the label it is fitting"
)
assert {_written_schema[c] for c in FEATURE_COLS} == {pl.Float32}, (
    "a feature column was not written as Float32"
)
print(
    f"Artifact reconciled: {temporal_out.height:,} rows on (timestamp, symbol), "
    f"{len(FEATURE_COLS)} Float32 features, no fold column."
)

# %% [markdown]
# <a id="f-incremental-evaluation-does-a-temporal-feature-rank-the-cross-section-on-its-own"></a>
#
# ## F. 增量评估：时间特征本身能否对横截面排序？
#
# 本阶段的输出交付下游前，必须回答的问题是：这组特征是否带来了增量信息。完整回答需要在相同行上与第 8 章特征进行比较，这项比较由同时加载两组特征的
# [`05_evaluation`](05_evaluation.ipynb) 完成。此处只测量无需另一组特征即可回答的部分：每个时间特征是否能按结果对横截面排序。
#
# 衡量指标是信息系数——每个决策时点上，特征与已实现收益的横截面 Spearman 秩相关，再沿时间序列取平均。**它不用于筛选。**
# 不会据此删除任何特征，下游决策也不会读取它；这项筛查只指出哪些列值得再次检查。
#
# 有三项要求确保该数值具有其所声称的含义。
#
# 1. **只用验证行。** 特征自身不带折列，因此数据帧要经过 `validation_rows`，留出期不会参与评分。下方断言会强制执行这一点。
# 2. **序列按日期排序。** Newey-West 修正将行顺序视为时间顺序，但不会主动排序；而 Polars 数据帧分组后，各组顺序取决于操作结果。
#    若在时间置换后的序列上计算修正，就会在实际存在明显自相关时报告没有自相关。`cross_sectional_ic_series` 会按日期排序，因此这里使用该函数生成序列，而不是通过循环计算。
# 3. **观测窗口互不重叠。** 时间戳按每个标签期限抽稀，因此相邻观测对应收益的互不重叠区间。这移除了窗口重叠给带宽带来的机械下限。
#    互不重叠并不等于相互独立，因此带宽仍由 Newey-West 经验规则自动决定，而不是固定指定；所选滞后阶也会报告。

# %%
labels_primary = pl.read_parquet(labels_path)
eval_df = validation_rows(temporal_clean).join(
    labels_primary, on=["timestamp", "symbol"], how="inner"
)
del labels_primary
assert eval_df["timestamp"].max() < HOLDOUT_START, "the IC evaluation reached into the holdout"

sample_ts = eval_df["timestamp"].unique().sort().gather_every(IC_SAMPLE_STEP)
eval_sample = eval_df.join(sample_ts.to_frame("timestamp"), on="timestamp", how="semi")
print(
    f"{eval_df.height:,} labelled validation rows spanning {eval_df['timestamp'].min()} to "
    f"{eval_df['timestamp'].max()}, thinned to {len(sample_ts):,} decision times "
    f"({eval_sample.height:,} rows)."
)
del eval_df

# %% [markdown]
# 只有横截面中存在足够差异时，排序才有意义。因此，同时具有特征和结果的标的少于 10 个时，会跳过该决策时点；
# 若某特征的序列少于 20 个观测，则完全不进行检验。

# %%
n_symbols = eval_sample["symbol"].n_unique()
min_cs_size = min(10, n_symbols)

ic_data = {}
for feat in temporal_feature_cols:
    frame = eval_sample.select("timestamp", "symbol", feat, PRIMARY_LABEL).drop_nulls()
    if frame.is_empty():
        continue
    ic_by_ts = cross_sectional_ic_series(
        frame,
        frame,
        pred_col=feat,
        ret_col=PRIMARY_LABEL,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=min_cs_size,
    )
    if len(ic_by_ts) >= 20:
        ic_data[feat] = ic_by_ts

print(f"IC series computed for {len(ic_data)}/{len(temporal_feature_cols)} features")

# %% [markdown]
# <a id="a-standard-error-that-allows-for-dependence-and-a-correction-for-testing-many-columns"></a>
#
# ### 允许存在依赖关系的标准误，以及对多列检验的校正
#
# 从平均 IC 到对其作出判断，需要两项校正。Newey-West 会扩大标准误，以考虑序列相邻观测之间的相关性。
# 随后，Benjamini-Hochberg 方法控制被判为显著的特征中假发现所占比例；这很重要，因为对这么多列分别按 5% 显著性水平检验，
# 即使只有噪声，也预计会出现一两个显著结果。

# %%
IC_LABEL_HORIZON = max(1, -(-LABEL_HORIZON_BARS // IC_SAMPLE_STEP))

hac_rows = []
for feat, ic_df in ic_data.items():
    stats = compute_ic_hac_stats(ic_df, ic_col="ic", label_horizon=IC_LABEL_HORIZON)
    stats["feature"] = feat
    hac_rows.append(stats)

if hac_rows:
    hac_df = pl.DataFrame(hac_rows)
    fdr_result = benjamini_hochberg_fdr(
        hac_df["p_value"].to_list(), alpha=0.05, return_details=True
    )
    hac_df = hac_df.with_columns(fdr_significant=pl.Series(fdr_result["rejected"].tolist()))
    hac_df = hac_df.sort(pl.col("mean_ic").abs(), descending=True)
else:
    hac_df = pl.DataFrame(
        schema={
            "feature": pl.Utf8,
            "mean_ic": pl.Float64,
            "hac_se": pl.Float64,
            "t_stat": pl.Float64,
            "p_value": pl.Float64,
            "naive_t_stat": pl.Float64,
            "fdr_significant": pl.Boolean,
        }
    )

# %%
n_tested = len(hac_df)
n_naive_sig = (
    int(hac_df.filter(pl.col("naive_t_stat").abs() > 1.96).shape[0]) if n_tested > 0 else 0
)
n_fdr_sig = int(hac_df.filter(pl.col("fdr_significant")).shape[0]) if n_tested > 0 else 0
if n_tested > 0:
    _hac_mean = hac_df["t_stat"].abs().mean()
    inflation = (
        round(float(hac_df["naive_t_stat"].abs().mean() / _hac_mean), 2)
        if _hac_mean and _hac_mean > 0
        else 1.0
    )
    _lag_lo = int(hac_df["effective_lags"].min())
    _lag_hi = int(hac_df["effective_lags"].max())
    hac_lags = f"{_lag_lo}" if _lag_lo == _lag_hi else f"{_lag_lo}-{_lag_hi}"
else:
    inflation = 1.0
    hac_lags = "none"

print(f"Features tested: {n_tested}")
print(f"Significant before any correction (|t| > 1.96): {n_naive_sig}")
print(f"Retained by Benjamini-Hochberg at 5%: {n_fdr_sig}")
print(f"Newey-West lags chosen by the automatic rule: {hac_lags}")
print(f"Ratio of uncorrected to corrected |t|: {inflation:.1f}x")

# %% [markdown]
# **图 F4** 展示这项筛查。每根条形表示一个特征在验证行上的平均 IC 及其 Newey-West 区间；Benjamini-Hochberg 保留的特征会着色，
# 未保留的则显示为中性色。区间可以避免把排序直接解读成结果：特征按点估计排序，而其中大多数估计值都无法与零区分。

# %%
if n_tested > 0:
    plot_ic = hac_df.sort("mean_ic")
    bar_colors = [
        COLORS["positive"]
        if row["fdr_significant"] and row["mean_ic"] > 0
        else COLORS["negative"]
        if row["fdr_significant"]
        else COLORS["neutral"]
        for row in plot_ic.to_dicts()
    ]
    ic_title = (
        "A few features rank the cross-section; the rest cannot be told from zero"
        if n_fdr_sig
        else "No temporal feature ranks the cross-section on its own"
    ) + (
        "<br><sup>Mean cross-sectional Spearman IC against the primary label on validation"
        "<br>rows, with Newey-West 95% intervals. Coloured bars are the features retained by"
        "<br>Benjamini-Hochberg at 5% across those tested.</sup>"
    )
    fig = go.Figure(
        go.Bar(
            x=plot_ic["mean_ic"],
            y=plot_ic["feature"],
            orientation="h",
            marker_color=bar_colors,
            error_x={
                "type": "data",
                "array": (1.96 * plot_ic["hac_se"]).to_list(),
                "color": COLORS["slate"],
                "thickness": 1,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
    fig.update_layout(
        title=ic_title,
        xaxis_title="Mean cross-sectional Spearman IC (validation folds)",
        yaxis_title="Feature",
        margin={"l": 180, "t": 120},
        height=580,
    )
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart with one bar per temporal feature, feature names down the left and "
        "mean cross-sectional Spearman IC across the bottom, sorted from the most positive at "
        "the top to the most negative at the bottom. Every bar is short, within one hundredth of "
        "zero, and each carries a Newey-West 95% interval whisker. A dashed rule marks zero; most "
        "whiskers cross it and those bars are left dark slate, while the two features "
        "Benjamini-Hochberg retains are coloured, green for the positive IC at the top and red "
        "for the negative one at the bottom.",
    )
else:
    print("Validation IC chart omitted: too few symbols per timestamp to rank a cross-section.")

# %% [markdown] tags=["results"]
# <a id="what-the-validation-screen-found"></a>
#
# ### 验证集筛查结果
#
# Benjamini-Hochberg 保留的特征数会在上方打印并绘于 F4 中。解读时应将它与另外两个打印的数值对照，而不是单独看这一数字。
#
# 第一个是校正采用的滞后阶数。按每个标签期限保留一个决策时点，去除了原本会迫使带宽变宽的窗口重叠；但互不重叠的收益并不独立，
# 因此带宽仍由自动规则确定。未校正与校正后 $t$ 统计量之比若接近 1，就有其含义：校正在这些滞后阶上检查后，发现没有多少相关性需要额外扩大标准误。
# 将滞后阶固定为 1 也会得到相同比值，却无法证明任何事情。
#
# 第二个是校正前显著的特征数。该数量与 Benjamini-Hochberg 保留数量之间的差距，就是同时检验所有列所付出的代价；
# 因此这类筛查应报告附带校正结果的数量，而不是按排名列出特征。
#
# 需要谨慎解读的是：如果收益**确实**重叠，而上述比值仍接近 1。按日期分组后构造的序列可能会导致这种结果，因为序列顺序不确定，
# 送入校正时会处于任意顺序，从而在自相关实际很强时报告没有自相关。这是流程有缺陷的信号，而非流程正确的证据；
# 对观测抽稀并对序列排序，正是为了区分这两种情况。
#
# **这项筛查不进行任何选择。** 该特征块是否比第 8 章特征多提供信息，由 `05_evaluation` 在相同验证行上判断。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# **估计窗口是特征的一部分。** 由拟合参数计算的特征包含了这些参数的全部估计数据。将该窗口限制在特征所描述 bar 之前，
# 是本阶段遵守的核心纪律；成本最低的做法是按数据频率重新拟合，而不是每折拟合一次——这也消除了数值应归属于哪个折的问题。
#
# **用第二次计算验证因果性，而不是靠自身前后一致。** 向前读取数据的特征也可以让笔记本运行正常，并与自身结果一致。
# 在较早截止的面板上重新计算，并要求两次运行共有行完全相等，是一项不会意外通过的检查，成本相当于运行三个标的。
#
# **计算或打印任何内容前，先解析逐步向前验证窗口。** 这些特征本身不带折列，因此基于特征帧生成的任何统计都会覆盖该帧包含的全部数据，
# 留出期也可能在其中。先解析各折，再让所有统计都经过同一个仅含验证行的切片，就能消除整类意外；这类问题不会被测试捕获，
# 因为读取留出期的诊断统计仍会正常输出数值。
#
# **一个目标的逐步向前验证切分不等于另一个目标的切分。** 切分中的封存间隔取决于预测目标的期限，因此含有多个期限的案例研究需要多套切分。
# 若特征产物只按其中一套构建，就会静默地覆盖不足；问题最终可能在三阶段之后的笔记本中表现为覆盖失败，而非在此处报错。
# 应从使用方所用的同一个数据帧推导切分，并在写出产物时检查覆盖情况。
#
# **按日期计算的 IC 序列必须按日期排列。** Newey-West 将行顺序视为时间顺序，但不会排序；Polars 的 `group_by` 则会以任意顺序返回分组。
# 二者结合，会让标准误基于被置换的时间序列计算，结果看起来反而很好。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# 1. **方差预测没有约束。** 这是对方差进行的线性回归，没有任何机制确保预测值高于零；因此，若冲击超出截至当前的过去窗口范围，外推结果可能为负。
#    此类行占比较小，C.1 节会测量其占比；但它们会主导该列的均值和标准差，使这两项统计无法描述该特征本身。对数方差建模是常见的解决办法。
# 2. **聚合窗口会跨越交易时段边界。** 一分钟收益按交易时段截断，但三种方法读取的过去窗口没有截断，因此交易时段早期的 bar 会部分反映前一日下午的数据。
#    C 节开头会测量受影响比例；窗口越长，比例越高。
# 3. **路径签名截断在深度 2。** 深度 3 能额外携带三个维度的先后顺序，每条路径还要增加 $d^3$ 项；对三维路径而言是否值得增加 27 列，
#    本笔记本不作判断。
#
# **下一步：** [`05_evaluation`](05_evaluation.ipynb) 会在相同验证行上将此特征块与第 8 章特征并列，并对两组特征进行联合筛查。
