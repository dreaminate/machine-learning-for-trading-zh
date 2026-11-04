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
# <a id="fx-pairs-features-built-from-fitted-models"></a>
#
# # 外汇货币对：基于拟合模型构建的特征
#
# **第 9 章：时间序列分析**
#
# 第 8 章的特征是对历史价格进行的算术计算：移动平均、跨 20 个交易周期的收益，或二者的比值。本 notebook 构建的是另一类特征。这里的每项特征都来自一个模型，其参数本身也是根据历史价格估计的，因此参数所用的历史窗口也是特征信息的一部分。本 notebook 分别拟合三个模型，每节各一个：将即期汇率拆分为缓慢变化的水平和报价噪声的状态空间模型；判断美元何时平稳、何时动荡的双状态模型；以及用预测误差衡量意外程度的短记忆收益模型。
#
# **学习目标**：
# - 拟合一个将水平视为隐藏状态、将每个观测价格视为带噪读数的模型，用严格早于其所描述交易周期的数据，将货币对价格拆分为缓慢变化的水平和周围噪声。
# - 用一个只能读取截至当日交易周期的双状态模型，估计每个交易周期美元处于动荡状态的概率。
# - 保留一步期收益预测未能预测到的部分，将其转化为特征，使特征衡量意外程度而非方向。
# - 按声明的计划刷新各模型参数，而非每个交叉验证折只拟合一次，避免某个交易周期的数值带有利用其未来数据估计的参数。
# - 删除序列尾部后重新运行相同递推，并检查较早的数值是否保持不变，以此证明特征没有前视偏差。
#
# **书中参考**：第 9 章第 9.2 节（Kalman）、第 9.5 节（HMM）、第 9.3 节（ARIMA）
#
# **前置条件**：外汇 4 小时价格 bar，由第 1 节汇总为交易周期；以及 [`02_labels`](02_labels.ipynb)，该 notebook 写出第 3 节读取的标签 parquet，其日期索引用于生成各折。
#
# **产物约定**：
# - `features/model_based.parquet` —— 共 10 列：5 列来自状态空间拟合，2 列来自美元状态拟合，3 列来自收益模型
# - 键：`timestamp`、`symbol`。没有 `fold` 列。每个数值受 `setup.yaml` 声明的重新拟合计划约束，而非受交叉验证窗口约束，因此每个货币对和交易周期只需一行，即可供所有折和所有已配置标签使用。
# - 每个数值都读取截至其所属交易周期（含该周期）的观测，并携带严格早于该周期的数据估计出的参数。
# - 每个模型在首次估计前经历的预热区间都没有特征值。

# %% tags=[]
"""外汇货币对：基于拟合模型构建的特征。"""

import logging
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from hmmlearn.hmm import GaussianHMM
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from statsmodels.tsa.arima.model import ARIMA
from threadpoolctl import threadpool_limits

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.temporal import (
    arima_one_step_forecast,
    filtered_state_probs,
    refit_boundaries,
    sort_states_by_variance,
    walk_forward_feature,
    write_model_based,
)
from data import load_fx_pairs
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)

# %% [markdown] tags=[]
# 下一单元格包含运行者可覆盖的设置，便于先运行较小版本的 notebook：拟合多少个货币对，以及末尾验证筛查涵盖多少个向前滚动窗口。
#
# 这里*不会*调整估计计划。每个模型首次拟合前使用多少历史数据、之后多久重新估计一次，决定了特征的含义，不能作为权衡运行时间的设置；因此这些值会在下方单元格中与特征窗口一并从 `setup.yaml` 读取。三个 `*_OVERRIDE` 设置用于缩减运行规模：此处都为零，表示“使用 `setup.yaml` 中的声明值”；正数则会在单次运行中替代相应声明。命名方式可避免读者把缩减设置误当成定义。
#
# `START_DATE` 是要加载的最早交易周期。OANDA 四小时历史数据始于 2011 年，因此这里会加载整个文件，并非选择只使用其中一部分。

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
# 0 表示使用所有货币对和所有折；正数表示各保留这么多个。
MAX_SYMBOLS = 0
MAX_FOLDS = 0
START_DATE = "2011-01-01"
# 0 表示保留每个模型声明的重新拟合间隔。正数会将三个模型的间隔都替换为该值，以便冒烟运行缩短滚动计算，而不缩小投资范围：估计次数更少，但行和列保持不变。预热期不会被覆盖——若缩短预热期，哪些交易周期有值就会改变，而下方覆盖率断言检查的正是这一点。
REFIT_EVERY_OVERRIDE = 0
# 0 表示保留两个需要搜索的模型各自声明的搜索强度。它们只限制单次估计搜索最优值的力度，不改变模型读取的窗口。
KALMAN_MAXITER_OVERRIDE = 0
N_HMM_RESTARTS_OVERRIDE = 0

# %% [markdown] tags=[]
# 交易周期日历从 `setup.yaml` 读取，而不在此处另行指定。该日历实现下午 5 点换日规则，因此决定每根四小时 bar 属于哪个交易周期；`02_labels` 也读取同一个键。若在此重复填写，notebook 可能会按不同于标签的交易周期网格汇总数据，导致连接时直接丢行。

# %% tags=[]
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

# 若用于计算 Spearman IC 的货币对少于此值，秩相关就只基于寥寥几个点；低于该下限的日期会从序列中剔除，而不参与平均。
MIN_PAIRS_PER_DATE = 8

SETUP = load_setup_config(CASE_STUDY_ID)
SESSION_CALENDAR = SETUP["decision"]["session_calendar"]

# 本 notebook 需要的两个窗口已在 `setup.yaml` 中定义，并且都从中读取，而不在此处手动填写。这样配置发生变化时，模型也会使用新窗口，不会继续按特征阶段已弃用的窗口进行测量。
#
# `kalman_trend` 是拟合水平减去价格移动平均值；它使用特征配置声明的三个移动平均窗口中居中的一个：最短窗口落在滤波器自身的响应范围内，因此二者之差大多是滤波噪声；最长窗口则比一个折的验证年份还慢。`03_financial_features` 也使用相同窗口计算 `price_to_ma_63d`，因此两列都以同一个参照衡量价格。
KALMAN_TREND_WINDOW = int(sorted(SETUP["features"]["windows"]["moving_average"])[1])
# 美元状态模型使用配置中声明的最短收盘到收盘波动率窗口——约一个交易月，既足以得到稳定估计，也足够短，能随市场变化而变化。
USD_VOL_WINDOW = int(min(SETUP["features"]["windows"]["close_to_close_volatility"]))
USD_VOL_COL = f"usd_vol_{USD_VOL_WINDOW}d"

# %% [markdown] tags=[]
# <a id="the-estimation-schedule"></a>
#
# ### 估计计划
#
# 下方拟合三个模型，每个模型都由两个数值控制：**预热期**，即首次估计前需要经历的观测数；以及**重新拟合间隔**，即再次估计前需要经过的观测数。二者共同限定本 notebook 中所有参数的估计范围。`setup.yaml` 将它们与特征窗口一并声明，因为估计窗口和回看窗口一样，都是拟合类特征定义的一部分。
#
# 这些数值在此处读取而非手动填写，因此 `setup.yaml` 中解释各计数用途的注释会与 notebook 实际使用的数值放在一起。

# %% tags=[]
MODEL_BASED = SETUP["model_based"]

KALMAN_BURNIN = int(MODEL_BASED["kalman"]["burnin"])
KALMAN_REFIT_EVERY = int(MODEL_BASED["kalman"]["refit_every"])
KALMAN_MAXITER = int(MODEL_BASED["kalman"]["maxiter"])

HMM_BURNIN = int(MODEL_BASED["hmm"]["burnin"])
HMM_REFIT_EVERY = int(MODEL_BASED["hmm"]["refit_every"])
HMM_N_STATES = int(MODEL_BASED["hmm"]["n_states"])
N_HMM_RESTARTS = int(MODEL_BASED["hmm"]["n_restarts"])
HMM_STABILITY_REL_TOL = float(MODEL_BASED["hmm"]["stability_rel_tol"])

ARIMA_BURNIN = int(MODEL_BASED["arima"]["burnin"])
ARIMA_REFIT_EVERY = int(MODEL_BASED["arima"]["refit_every"])
ARIMA_ORDER = tuple(int(term) for term in MODEL_BASED["arima"]["order"])

if REFIT_EVERY_OVERRIDE:
    KALMAN_REFIT_EVERY = ARIMA_REFIT_EVERY = HMM_REFIT_EVERY = REFIT_EVERY_OVERRIDE
    print(f"Reduced run: every refit cadence replaced with {REFIT_EVERY_OVERRIDE}")
if KALMAN_MAXITER_OVERRIDE:
    KALMAN_MAXITER = KALMAN_MAXITER_OVERRIDE
if N_HMM_RESTARTS_OVERRIDE:
    N_HMM_RESTARTS = N_HMM_RESTARTS_OVERRIDE

print("Estimation schedule, in sessions of each model's own series:")
print(f"  state-space  burn-in {KALMAN_BURNIN:>4}, refit every {KALMAN_REFIT_EVERY:>3}")
print(f"  dollar regime burn-in {HMM_BURNIN:>3}, refit every {HMM_REFIT_EVERY:>3}")
print(f"  return model  burn-in {ARIMA_BURNIN:>3}, refit every {ARIMA_REFIT_EVERY:>3}")

# %% [markdown] tags=[]
# <a id="1-load-the-price-history-and-the-universe"></a>
#
# ## 1. 加载价格历史和投资范围


# %% [markdown] tags=[]
# 价格文件包含四小时 bar。本 notebook 中的所有模型都按交易周期处理数据，因此先根据 `setup.yaml` 中指定的周期日历汇总这些 bar。该日历实现下午 5 点换日规则，`02_labels` 也使用同一个日历，确保双方对每根 bar 所属周期的判断一致。

# %% tags=[]
fx_4h = load_fx_pairs(
    frequency="4h",
    start_date=START_DATE,
).select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])

cal = TradingCalendar(SESSION_CALENDAR)
sessions = cal.get_sessions(pd.DatetimeIndex(fx_4h["timestamp"].to_pandas()))
# 保留原始 4H 时间戳 `bar_ts`，以便聚合 `agg` 内的 OHLC `sort_by`
# 结果顺序可靠（Polars 的 `group_by` 并不保证保留行顺序）。
fx_4h = (
    fx_4h.rename({"timestamp": "bar_ts"})
    .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
    .drop_nulls("timestamp")
)
prices = (
    fx_4h.group_by(["symbol", "timestamp"])
    .agg(
        pl.col("open").sort_by("bar_ts").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").sort_by("bar_ts").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
    )
    .sort(["symbol", "timestamp"])
)

# %% [markdown] tags=[]
# <a id="select-the-universe"></a>
#
# ### 选择投资范围
#
# 投资范围由 `setup.yaml` 声明。标签也是按该列表构建的，因此若价格文件中的某个货币对不在声明的范围内，它仍会进入此处的美元因子和横截面 IC，却不会出现在任何下游连接中。

# %% tags=[]
SYMBOLS = sorted(SETUP["universe"]["symbols"])
assert len(SYMBOLS) == SETUP["universe"]["n_assets"], (
    f"setup.yaml declares {SETUP['universe']['n_assets']} assets, "
    f"universe.symbols lists {len(SYMBOLS)}"
)
_loaded = set(prices["symbol"].unique().to_list())
assert set(SYMBOLS) <= _loaded, f"price file is missing {sorted(set(SYMBOLS) - _loaded)}"
prices = prices.filter(pl.col("symbol").is_in(SYMBOLS))
if MAX_SYMBOLS:
    SYMBOLS = SYMBOLS[:MAX_SYMBOLS]
    prices = prices.filter(pl.col("symbol").is_in(SYMBOLS))
n_symbols = len(SYMBOLS)
dates = prices.filter(pl.col("symbol") == SYMBOLS[0])["timestamp"].sort().to_list()

print(f"Loaded: {n_symbols} pairs, {len(dates)} dates")
print(f"Period: {dates[0]} to {dates[-1]}")

# %% [markdown] tags=[]
# <a id="what-is-in-this-universe"></a>
#
# ### 投资范围包含哪些货币对
#
# 仅有货币对数量不足以理解 notebook 后续内容，因为三个模型对货币对的处理不同，而这些差异无法从数量中看出。
#
# 市场中的这些报价分为两类。**美元货币对**的一侧是美元，因此其变动很大程度上反映美元本身的变动；第 5 节的美元状态模型只使用这类货币对。**交叉盘**由另外两种货币构成；日元交叉盘会单独列出，因为日元报价精确到百分位，而其他货币对精确到万分位，因此它的价格数值尺度与文件中的其他货币对不同。
#
# 下表列出了后续章节需要的信息：每组包含多少个交易周期，以便核对第 4 节要求的 252 个周期最短训练长度；以及单个交易周期的收益通常变动多大，这是状态空间模型需要在移动水平和报价噪声之间进行归因的量。由于数值尺度不同，模型读取价格的对数而非价格本身：日元货币对和欧元货币对的对数收益可以比较，价格水平则不能。

# %% tags=[]
_group = (
    pl.when(pl.col("symbol").str.contains("USD"))
    .then(pl.lit("Dollar pair"))
    .when(pl.col("symbol").str.contains("JPY"))
    .then(pl.lit("Yen cross"))
    .otherwise(pl.lit("Other cross"))
)
universe_table = (
    prices.with_columns(
        _group.alias("group"),
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("_ret"),
    )
    .group_by("group")
    .agg(
        pl.col("symbol").n_unique().alias("pairs"),
        pl.col("symbol").unique().sort().str.join(", ").alias("which"),
        pl.col("timestamp").min().alias("first_session"),
        pl.col("timestamp").n_unique().alias("sessions"),
        (pl.col("_ret").std() * np.sqrt(252) * 100).round(1).alias("annualised_vol_pct"),
    )
# 三组中有两组的货币对数量相同，因此仅按数量排序时，顺序会取决于 `group_by`
# 碰巧返回的结果，而该顺序可能在不同运行间改变。用名称打破并列，
# 这样读者重新运行时，表格顺序与此处打印的一致。
    .sort(["pairs", "group"], descending=[True, False])
)
universe_table

# %% [markdown] tags=[]
# <a id="2-why-a-fitted-feature-is-different"></a>
#
# ## 2. 拟合类特征有何不同
#
# 第 8 章的特征是历史价格的函数。20 个交易周期收益读取 20 个收盘价，再通过算术运算得到一个数值。移动窗口不会改变计算方式；决定数值的只有窗口内包含哪些价格。
#
# 本章的特征则是*由价格估计出的参数*的函数。第 4 节的状态空间模型只有在得知报价噪声大小后，才能判断某日的价格变动中有多少是水平的持久变化；这些信息来自对一段历史数据拟合两个方差。完成拟合后，模型才能为单个交易周期生成数值。因此，任一日期的特征取决于两个窗口，而非一个：递推经过的交易周期，以及用于拟合参数的窗口。
#
# 第二个窗口让本阶段面临上一阶段没有的风险。如果参数在全样本上拟合，那么模型为 2016 年某个交易周期给出的数值就会受到 2022 年行情的影响，再仔细的递推也无法消除这种影响。该特征看起来会很普通，notebook 也能顺利运行，但基于它构建的策略在当时并不能实际运行。输出数值无法揭示这一点：泄漏拟合和合规拟合会产生形状、范围和可信度都相同的列。
#
# 消除这一风险的规则可以概括为一句话：**用于计算某交易周期数值的参数，不得使用该周期或之后的数据估计**。这条规则分为两部分，notebook 后续内容会将其分别应用于三个模型：
#
# 1. **按计划重新拟合，让每次估计只用于之后的数据**。模型先用前 `burn-in` 个观测拟合，该次拟合为接下来的 `refit_every` 个观测生成数值，然后再用截至当时的全部数据重新估计。任何观测都不会被用于拟合描述它自身的模型。
# 2. **只向前运行模型，绝不向后回看**。我们可以针对过去的交易周期向拟合模型提出两种问题：根据截至该周期的数据，模型如何判断；或者根据包括之后数据在内的全部信息，模型如何判断。第二种答案更准确，却不可使用，因为决策当时之后的数据尚不存在。第 4、5、6 节都采用第一种方法，并在结尾实际执行检查：删除序列尾部后，较早数值是否保持不变。这是从外部区分前向和后向计算的唯一方法。
#
# **交叉验证折本身不能完成第一项工作；本 notebook 过去采用的运行方式正说明了这一点**。每折只拟合一次，使用该折的整个训练窗口拟合，再从窗口*起点*开始向前过滤。这会消除验证期的数据泄漏，却让每个训练期仍然泄漏：五年窗口中最早的训练行携带了用其未来五年数据估计的参数，而验证行携带的参数只使用了其过去数据。于是下游模型在该列的一个版本上拟合，却在另一个版本上评分。这不会触发错误，因为每折内部的数据彼此一致，而且产物没有记录估计窗口。现在由计划而非折来限定参数估计范围，因此本 notebook 写出的文件也不包含 fold 列。
#
# 这三个模型只读取价格，从不读取标签，因此它们必须遵守的边界只有观测日期：拟合可以使用当时已经可见的交易周期，但不能使用留出集中的周期。另一项前视约束——标签的结果窗口不得延伸到留出集——适用于第 11 节，标签首次在该节中使用。

# %% [markdown] tags=[]
# <a id="3-resolve-the-boundaries-before-anything-is-fitted"></a>
#
# ## 3. 在拟合任何模型前确定边界
#
# 下方各节受两个边界约束，二者都不是交叉验证折。
#
# 第一个边界是**留出集的起点**。这里的任何参数都不得使用这段历史估计。由于下游留出集评估仍需要这些交易周期的特征，递推必须继续为其生成数值。因此，每条滚动路径会在边界前最后一个交易周期停止重新估计，并将该次估计冻结后用于整个留出窗口。无论递推过程看起来多么谨慎，只要在留出集上重新拟合系数，它就是使用留出集估计出的参数。
#
# 第二个边界是**向前滚动验证窗口**。这些窗口不限定拟合范围——估计计划才负责限定——但第 10 节会根据前向收益
# 筛查输出列。若在模型拟合所用的交易周期上进行筛查，得到的只是历史拟合程度，而非预测能力。因此，此处先确定
# 这些窗口，并将筛查范围限制在其中。
#
# 这些窗口由 `generate_cv_splits` 读取标签文件和 `setup.yaml` 中的窗口大小生成；`05_evaluation` 也调用同一函数。窗口从留出集起点向前倒推排列，因此**窗口 0 最近，编号最大的窗口最早**。

# %% tags=[]
all_dates = sorted(prices["timestamp"].unique().to_list())

# 标签是案例中配置的主标签，而非在此手动填写的名称：同一个键会选择标签文件、
# 用于错开窗口的缓冲长度，以及下方 HAC 滞后阶数。
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
# 相邻的日频决策共享 (h - 1) 天的结果窗口，因此 Newey–West 滞后阶数需要
# 覆盖这段重叠。该值从缓冲长度读取而非手动填写，避免案例改用较长标签后滞后阶数仍然过时。
LABEL_HORIZON_SESSIONS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))
# 留出集边界只确定一次。所有滚动过程都在此停止重新估计；它也是下方计划图中
# 绘制的边界，以及第 11 节断言检查的边界。
_EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = pd.Timestamp(_EVAL_CONFIG["holdout_start"]).date()
HOLDOUT_END = pd.Timestamp(_EVAL_CONFIG["holdout_end"]).date()
print(
    f"Primary label {PRIMARY_LABEL}, buffer {LABEL_BUFFER} -> HAC lag horizon "
    f"{LABEL_HORIZON_SESSIONS}; holdout runs {HOLDOUT_START} to {HOLDOUT_END}"
)

# %% [markdown] tags=[]
# 每个窗口包含四个日期。旁边的交易周期计数表示本 notebook 自身有多少个交易周期落在各窗口内。

# %% tags=[]
label_frame = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
raw_folds = generate_cv_splits(
    label_frame.select("timestamp").unique().sort("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)
folds = []
for split in raw_folds:
    fold = {
        "fold": int(split["fold"]),
        "train_start": pd.Timestamp(split["train_start"]).date(),
        "train_end": pd.Timestamp(split["train_end"]).date(),
        "val_start": pd.Timestamp(split["val_start"]).date(),
        "val_end": pd.Timestamp(split["val_end"]).date(),
    }
    fold["n_train"] = sum(fold["train_start"] <= d <= fold["train_end"] for d in all_dates)
    fold["n_val"] = sum(fold["val_start"] <= d <= fold["val_end"] for d in all_dates)
    folds.append(fold)

if MAX_FOLDS:
    folds = select_folds(folds, range(MAX_FOLDS))

print(f"Resolved {len(folds)} walk-forward windows for the screen in section 10:")
for f in folds:
    print(
        f"  Window {f['fold']}: train {f['train_start']}..{f['train_end']} "
        f"({f['n_train']} sessions), validation {f['val_start']}..{f['val_end']} "
        f"({f['n_val']} sessions)"
    )

# %% [markdown] tags=[]
# <a id="one-artifact-every-label"></a>
#
# ### 一个产物供所有标签使用
#
# 本案例在主要标签之外还配置了两个较长预测期的标签。按照本 notebook 过去的运行方式，这会带来需要单独检查的风险：产物带有按主要标签划分的一组折；使用较长预测期标签训练的模型会先确定*自己的*边界，再按 `fold` 编号读取产物；这样是否安全取决于两组窗口的几何关系是否恰好一致。
#
# 现在不再有这个问题。此处每个数值都由不读取任何标签的估计计划限定，因此每个货币对和交易周期只有一个值，各标签模型都按时间戳读取。不同折集合之间也就没有可能产生分歧。
#
# 真正起约束作用的是观测日期边界。第 11 节首次使用标签，并在那里检查结果窗口是否越过留出集。

# %% [markdown] tags=[]
# <a id="the-estimation-schedule-drawn"></a>
#
# ### 估计计划示意图
#
# 图中展示了三条滚动路径的运行方式。每行代表一个模型及其对应序列。左侧灰色区段是预热期：这些观测用于首次估计，不承载特征值。蓝色区段表示按声明的间隔重新拟合；每次估计都会读取截至自身起点的全部数据，并且只用于之后的数据。琥珀色区段是留出集，最后一次边界前估计会被冻结并延续至该区段。
#
# 最后一行是在同一坐标轴上绘制的 8 个验证窗口。将它们与灰色区段对照：每个窗口都在最后一段预热期结束数年后才开始，因此不会有窗口在计划未生成数值的交易周期上进行筛查。

# %% tags=[]
SCHEDULE_ROWS = [
    ("Return model", ARIMA_BURNIN, ARIMA_REFIT_EVERY, all_dates[1:]),
    ("Dollar regime", HMM_BURNIN, HMM_REFIT_EVERY, None),  # 序列在第 5 节构建
    ("State-space", KALMAN_BURNIN, KALMAN_REFIT_EVERY, all_dates),
]

# %% [markdown] tags=[]
# 第 5 节中的美元因子由滚动波动率窗口构建，因此其起点晚于价格面板；它的预热期结束时间也比仅看交易周期索引所得的结果更晚。图中该行取自美元因子序列而非价格面板，因此此处会重新推导它——使用与第 5 节相同的两行代码，并由该节中的断言确保二者完全一致。

# %% tags=[]
_usd_legs = [s for s in SYMBOLS if s.startswith("USD_") or s.endswith("_USD")]
_usd_window = int(min(SETUP["features"]["windows"]["close_to_close_volatility"]))
_usd_schedule_dates = (
    prices.filter(pl.col("symbol").is_in(_usd_legs))
    .with_columns((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("ret"))
    .drop_nulls("ret")
    .group_by("timestamp")
    .agg(pl.col("ret").mean().alias("usd_ret"))
    .sort("timestamp")
    .with_columns(pl.col("usd_ret").rolling_std(_usd_window).alias("_vol"))
    .drop_nulls()["timestamp"]
    .to_list()
)
SCHEDULE_ROWS[1] = ("Dollar regime", HMM_BURNIN, HMM_REFIT_EVERY, _usd_schedule_dates)

# %% tags=[]
fig = go.Figure()
_phase_style = {
    "Burn-in, no value emitted": COLORS["neutral"],
    "Refitted on the declared cadence": COLORS["blue"],
    "Last pre-holdout estimate, carried frozen": COLORS["amber"],
}
_seen: set[str] = set()
schedule_summary = []
for row, burnin, refit_every, series in SCHEDULE_ROWS:
    frozen_at = sum(d < HOLDOUT_START for d in series)
    blocks = refit_boundaries(len(series), burnin, refit_every)
    live = [b for b in blocks if b[0] <= frozen_at]
    schedule_summary.append(
        {
            "model": row,
            "observations": len(series),
            "burnin": burnin,
            "refit_every": refit_every,
            "estimates": len(live),
            "first_value": series[burnin],
            "frozen_from": series[min(frozen_at, len(series) - 1)],
        }
    )
    for phase, (start, end) in (
        ("Burn-in, no value emitted", (series[0], series[burnin])),
        (
            "Refitted on the declared cadence",
            (series[burnin], series[min(frozen_at, len(series) - 1)]),
        ),
        (
            "Last pre-holdout estimate, carried frozen",
            (series[min(frozen_at, len(series) - 1)], series[-1]),
        ),
    ):
        fig.add_trace(
            go.Scatter(
                x=[start.isoformat(), end.isoformat()],
                y=[row, row],
                mode="lines",
                line={"width": 16, "color": _phase_style[phase]},
                name=phase,
                legendgroup=phase,
                showlegend=phase not in _seen,
            )
        )
        _seen.add(phase)

for f in folds:
    fig.add_trace(
        go.Scatter(
            x=[f["val_start"].isoformat(), f["val_end"].isoformat()],
            y=["Validation windows", "Validation windows"],
            mode="lines",
            line={"width": 10, "color": COLORS["copper"]},
            name="Validation window",
            legendgroup="Validation window",
            showlegend="Validation window" not in _seen,
        )
    )
    _seen.add("Validation window")

# %% tags=[]
fig.add_vline(x=HOLDOUT_START.isoformat(), line_dash="dash", line_color=COLORS["negative"])
fig.update_layout(
    title=(
        "No estimate reads the sessions it speaks for, and none reads the holdout"
        "<br><sup>One row per fitted model, on that model's own series."
        "<br>Dashed rule is where the holdout opens; past it the last estimate is carried"
        " frozen.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=380,
    margin={"l": 140, "t": 120},
)
show_plotly_with_alt(
    fig,
    "Four horizontal bars against a session axis running from 2011 to the end of 2025. "
    "The top three are the return model, the dollar-regime model and the state-space "
    "model. Each begins with a short grey burn-in stretch at the left, then a long blue "
    "stretch over which it is refitted on its declared cadence, then a short amber "
    "stretch past the dashed vertical rule where the holdout opens and the last estimate "
    "is carried forward frozen. The grey stretches differ in length because the models "
    "spend different burn-ins on series that begin at different dates. The bottom row "
    "holds the eight validation windows as separate short segments stepping up to the "
    "right, all of them well to the right of every grey stretch and all of them ending "
    "before the rule.",
)

# %% [markdown] tags=[]
# 将同一计划以数值列出。`estimates` 表示留出集冻结拟合之前，每条滚动路径分别拟合了多少次；这个计数取代了“每折拟合一次”，也决定了运行成本。

# %% tags=[]
schedule_table = pl.DataFrame(schedule_summary)
schedule_table

# %% [markdown] tags=[]
# <a id="4-where-the-price-level-is-and-how-fast-it-is-moving"></a>
#
# ## 4. 价格水平及其变化速度
#
# 第一个模型将观察到的价格视为对某个不可直接观测对象的不完美读数。存在一个真实水平，它以某种速率漂移，而报价落在其附近。因此，每个交易周期的价格变动都有两种可能来源：水平确实发生了变化，或报价偏离了未发生变化的水平。**局部线性趋势**模型是一种标准分解方法；它属于状态空间模型，即由一个不断演化的隐藏状态及其带噪观测构成。
#
# 隐藏状态包含水平和斜率两个分量，观测值则是水平加上噪声：
#
# **状态**：$\mathbf{x}_t = [\text{level}_t, \text{slope}_t]^\top$
#
# **转移**：$\mathbf{x}_t = \mathbf{F}\mathbf{x}_{t-1} + \mathbf{w}_t$
#
# **观测**：$y_t = [1, 0]\mathbf{x}_t + v_t$
#
# 如何拆分完全由两个噪声项的相对大小决定：$R$ 表示报价偏离水平的程度，$Q$ 表示水平和斜率自身变化的程度。这些就是模型参数，每个训练窗口都会通过最大似然估计——也就是寻找使训练价格在模型下最可能出现的参数值。拟合后参数保持固定，递推会在验证期向前运行，不再重新估计。
#
# 模型读取价格的对数，而不是价格本身。日元货币对的报价接近 100，欧元货币对则接近 1，因此相同的 $R$ 对二者含义不同；取对数后，两者都处于收益尺度上，投资范围内各货币对的水平、斜率、预测误差和不确定性便可以相互比较。


# %% tags=[]
def kalman_local_linear(
    prices_arr: np.ndarray,
    observation_noise: float = 1.0,
    level_noise: float = 0.01,
    slope_noise: float = 0.001,
) -> dict[str, np.ndarray]:
    """局部线性趋势 Kalman 滤波器。

    返回包含水平、斜率、创新项和不确定性数组的字典。
    """
    n = len(prices_arr)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[level_noise, 0.0], [0.0, slope_noise]])
    R = np.array([[observation_noise]])

    x = np.array([prices_arr[0], 0.0])
    P = np.eye(2) * 10.0

    levels = np.zeros(n)
    slopes = np.zeros(n)
    innovations = np.zeros(n)
    uncertainties = np.zeros(n)
    log_lik = 0.0

    for t in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        y = prices_arr[t] - H @ x_pred
        S = H @ P_pred @ H.T + R

        log_lik += -0.5 * (np.log(2 * np.pi * S[0, 0]) + y[0] ** 2 / S[0, 0])

        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ y
        P = (np.eye(2) - K @ H) @ P_pred

        levels[t] = x[0]
        slopes[t] = x[1]
        innovations[t] = y[0]
        uncertainties[t] = P[0, 0]

    return {
        "level": levels,
        "slope": slopes,
        "innovation": innovations,
        "uncertainty": uncertainties,
        "log_likelihood": log_lik,
    }


# %% [markdown] tags=[]
# <a id="fit-the-two-noise-sizes-to-the-training-window"></a>
#
# ### 在训练窗口上拟合两种噪声方差
#
# 上述递推会根据给定噪声方差返回所给价格的对数似然，因此拟合过程就是搜索这三个数值，找到最能提高训练价格出现概率的组合。每个数值都是方差，必须为正；因此搜索在其对数空间进行，传入模型前再取指数。这样做是消除约束，而非直接施加约束。


# %% tags=[]
def neg_log_likelihood(params: np.ndarray, prices_arr: np.ndarray) -> float:
    """用于最大似然估计优化的负对数似然。"""
    obs_noise = np.exp(params[0])
    level_noise = np.exp(params[1])
    slope_noise = np.exp(params[2])
    result = kalman_local_linear(prices_arr, obs_noise, level_noise, slope_noise)
    return -result["log_likelihood"]


# %% [markdown] tags=[]
# 这类搜索必须指定起点，起点会影响搜索最终到达哪个局部最优值。训练收益的方差是自然选择：它与三个参数处于同一尺度，并且是在同一货币对上测得的，因此日元和欧元货币对都从各自的数量级出发，而不是共用只适合其中一方的常数。


# %% tags=[]
def fit_kalman_mle(train_prices: np.ndarray, maxiter: int = 300) -> tuple[float, float, float]:
    """在训练数据上通过最大似然估计 Kalman 噪声参数。"""
    return_variance = max(float(np.var(np.diff(train_prices))), 1e-10)
    x0 = np.log([return_variance * 0.5, return_variance * 0.1, return_variance * 0.01])
    opt = minimize(
        neg_log_likelihood,
        x0,
        args=(train_prices,),
        method="Nelder-Mead",
        options={"maxiter": maxiter},
    )
    return tuple(np.exp(opt.x))


# %% [markdown] tags=[]
# <a id="walk-it-forward-one-pair-at-a-time"></a>
#
# ### 按货币对逐一向前滚动
#
# 每个货币对都在其完整历史上进行一次滚动。最初的 `KALMAN_BURNIN` 个交易周期用于首次估计，本身没有特征值。之后，每经过 `KALMAN_REFIT_EVERY` 个交易周期，就用截至当时的全部数据重新估计三种噪声方差；每次估计为本次与下一次估计之间的交易周期生成数值。任何交易周期都不会被用于拟合描述它自身的模型。
#
# 每次递推都会覆盖完整历史前缀，而不是在区块边界重新启动。Kalman 滤波器会延续其状态，若重新启动，就会丢掉模型对水平位置的所有已有信息。从序列起点开始使用当前参数运行，并只保留当前区块的行，才能得到读者当时实际可见的数值，也就是按计划刷新后的模型结果。
#
# `walk_forward_feature` 位于 `case_studies/utils/temporal.py`，实现了这一循环，并由其他拟合特征的案例共用。`freeze_after` 是留出集开始前最后一个交易周期的索引：超过该索引后，滚动过程停止重新估计，并继续应用最近一次估计，使留出集可以获得特征值，却不会参与参数估计。
#
# 该模型生成 5 列。`kalman_trend` 表示拟合水平高于或低于价格 63 交易周期移动平均值的幅度；`kalman_slope` 是模型当前估计的漂移速率；`kalman_slope_zscore` 将该漂移率按*估计窗口*显示出的离散程度缩放；`kalman_innovation` 是观测价格与模型观测前预期值之间的差；`kalman_smoothness` 是模型为自身水平估计给出的不确定性的倒数。
#
# 斜率 z-score 的参照范围需要特别说明。旧方案使用该折训练窗口的均值和离散程度；现在它们来自当前区块自身的估计窗口，在拟合时计算并与参数一起传递，因此它们与参数的有效范围相同。


# %% tags=[]
KALMAN_FEATURES = ["level", "slope", "slope_zscore", "innovation", "smoothness"]


def kalman_fit(train: np.ndarray) -> dict:
    """在一个估计窗口上估计三个噪声规模和斜率尺度。"""
    train_prices = train[:, 0]
    params = fit_kalman_mle(train_prices, maxiter=KALMAN_MAXITER)
    filtered = kalman_local_linear(train_prices, *params)
    return {
        "params": params,
        "slope_mean": float(np.mean(filtered["slope"])),
        "slope_std": float(np.std(filtered["slope"])) + 1e-10,
        "n_train": len(train_prices),
    }


def kalman_apply(fitted: dict, prefix: np.ndarray) -> np.ndarray:
    """使用一组参数对前缀进行滤波，每行输入对应一行特征值。"""
    filtered = kalman_local_linear(prefix[:, 0], *fitted["params"])
    return np.column_stack(
        [
            filtered["level"],
            filtered["slope"],
            (filtered["slope"] - fitted["slope_mean"]) / fitted["slope_std"],
            filtered["innovation"],
            1.0 / (filtered["uncertainty"] + 1e-10),
        ]
    )


# %% [markdown] tags=[]
# 每个货币对使用一个进程。与原先每折搜索一次相比，滚动过程大约每季度进行一次 Nelder–Mead 搜索；每次搜索都会在不断扩大的完整前缀上运行滤波器，因此这是 notebook 的主要开销。20 个货币对之间相互独立。这里显式指定 fork 上下文，而不依赖默认值：Python 3.14 默认使用 `forkserver`，它会重新导入父模块，无法访问 notebook 内核中定义的函数。


# %% tags=[]
def _kalman_one_symbol(
    payload: tuple[str, np.ndarray, np.ndarray, int],
) -> tuple[str, np.ndarray, list[dict]]:
    """对一个货币对执行滚动，返回其特征区块和每次估计所用的参数。"""
    symbol, log_prices, sessions, frozen_at = payload
    estimates: list[dict] = []

    def fit(train: np.ndarray) -> dict:
        fitted = kalman_fit(train)
        estimates.append(
            {
                "symbol": symbol,
                "fit_end": int(len(train)),
                "observation_noise": float(fitted["params"][0]),
                "level_noise": float(fitted["params"][1]),
                "slope_noise": float(fitted["params"][2]),
            }
        )
        return fitted

    values = walk_forward_feature(
        log_prices.reshape(-1, 1),
        timestamps=sessions,
        burnin=KALMAN_BURNIN,
        refit_every=KALMAN_REFIT_EVERY,
        fit=fit,
        apply=kalman_apply,
        n_features=len(KALMAN_FEATURES),
        freeze_after=frozen_at,
    )
    return symbol, values, estimates


# %% tags=[]
kalman_payloads = []
kalman_dates: dict[str, list] = {}
for symbol in SYMBOLS:
    sym_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
    sym_dates = sym_data["timestamp"].to_list()
    kalman_dates[symbol] = sym_dates
    kalman_payloads.append(
        (
            symbol,
            np.log(sym_data["close"].to_numpy()),
            sym_data["timestamp"].to_numpy(),
            sum(d < HOLDOUT_START for d in sym_dates),
        )
    )

_kalman_workers = max(1, min(len(kalman_payloads), (os.cpu_count() or 2) - 1))
print(f"Filtering {len(kalman_payloads)} pairs across {_kalman_workers} processes", flush=True)
with ProcessPoolExecutor(
    max_workers=_kalman_workers, mp_context=multiprocessing.get_context("fork")
) as pool:
    kalman_walks = list(pool.map(_kalman_one_symbol, kalman_payloads))

# %% [markdown] tags=[]
# `kalman_trend` 用来比较拟合水平的移动平均是固定权重的滞后窗口，其中不包含任何估计参数，因此会在每个货币对的完整历史上计算一次，而不放入滚动过程。由于 `03_financial_features` 也使用相同窗口计算 `price_to_ma_63d`，两列都以同一个参照衡量价格。

# %% tags=[]
kalman_frames = []
kalman_params = []
for symbol, values, estimates in kalman_walks:
    sym_dates = kalman_dates[symbol]
    moving_average = (
        pl.Series(np.log(prices.filter(pl.col("symbol") == symbol).sort("timestamp")["close"]))
        .rolling_mean(KALMAN_TREND_WINDOW, min_samples=1)
        .to_numpy()
    )
    kalman_params.extend(estimates)
    kalman_frames.append(
        pl.DataFrame(
            {
                "timestamp": sym_dates,
                "symbol": symbol,
                "kalman_trend": values[:, 0] - moving_average,
                "kalman_slope": values[:, 1],
                "kalman_slope_zscore": values[:, 2],
                "kalman_innovation": values[:, 3],
                "kalman_smoothness": values[:, 4],
            }
        )
    )

kalman_df = (
    pl.concat(kalman_frames)
    .filter(pl.col("kalman_slope").is_not_nan())
    .sort(["symbol", "timestamp"])
)
print(
    f"\nState-space features: {len(kalman_df):,} rows, {n_symbols} pairs, "
    f"{len(kalman_params):,} estimates"
)

# %% [markdown] tags=[]
# **本节依赖的三项检查均已执行**。任一检查失败都会停止 notebook，而不会留下看似合理的数值。
#
# *每个数值所用参数的估计区间都在该数值之前结束*。这是本节要保证的性质，也是旧的按折冻结方案破坏的性质。`refit_boundaries` 返回滚动过程所用的相同 `(fit_end, emit_end)` 对；每个输出索引都必须大于或等于所属区块的 `fit_end`。检查计划而非数值本身，才能将此断言落实到估计流程，而非递推计算。
#
# *报告预热期覆盖情况，而非将其隐藏*。每个货币对最初的 `KALMAN_BURNIN` 个交易周期没有数值；本单元格会说明具体是哪些周期，以及它们占最早窗口训练行的比例。
#
# *只向前计算。*`kalman_local_linear` 是递推过程，因此删除交易周期 `i` 之后的观测后，它为 `i` 给出的数值必须保持不变。这正是第 2 节所说的、无法从输出数值中看出的区别：反向计算会生成形状和范围都相同的列。截断检查针对留出集之前的序列运行，与其他单元格读取数据时采用相同的边界。

# %% tags=[]
for symbol, values, _ in kalman_walks:
    n_obs = len(kalman_dates[symbol])
    covered = np.zeros(n_obs, dtype=bool)
    for fit_end, emit_end in refit_boundaries(n_obs, KALMAN_BURNIN, KALMAN_REFIT_EVERY):
        covered[fit_end:emit_end] = True
    emitted = ~np.isnan(values[:, 0])
    assert not (emitted & ~covered).any(), (
        f"{symbol}: a value was emitted at an index no estimation block speaks for"
    )
    assert not emitted[:KALMAN_BURNIN].any(), (
        f"{symbol}: a value was emitted inside the burn-in, before any estimate existed"
    )

_first_valued = kalman_df["timestamp"].min()
_oldest = min(folds, key=lambda f: f["train_start"])
_burnt = sum(_oldest["train_start"] <= d < _first_valued for d in all_dates)
print(
    f"Every state-space value sits at or after the end of the block that estimated it, "
    f"across {len(SYMBOLS)} pairs."
)
print(
    f"Burn-in: the first value is dated {_first_valued}, so the oldest window "
    f"{_oldest['fold']} loses {_burnt} of its {_oldest['n_train']} training sessions "
    f"({_burnt / _oldest['n_train']:.0%}) and none of its {_oldest['n_val']} validation "
    f"sessions."
)
assert _first_valued < min(f["val_start"] for f in folds), (
    "the burn-in reaches into a validation window, so the screen in section 10 would run "
    "on sessions this feature never valued"
)

# %% tags=[]
seal_prices = np.log(
    prices.filter((pl.col("symbol") == SYMBOLS[0]) & (pl.col("timestamp") < HOLDOUT_START))
    .sort("timestamp")["close"]
    .to_numpy()
)
cut = len(seal_prices) // 2
full_run = kalman_local_linear(seal_prices)
prefix_run = kalman_local_linear(seal_prices[:cut])
kalman_drift = max(
    float(np.abs(full_run[k][:cut] - prefix_run[k]).max()) for k in ("level", "slope", "innovation")
)
assert kalman_drift < 1e-10, f"Kalman state moved by {kalman_drift:.2e} - not a forward filter"
print(
    f"Deleting the last {len(seal_prices) - cut} observations of {SYMBOLS[0]} moves the "
    f"first {cut} filtered states by {kalman_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="5-when-the-dollar-is-calm-and-when-it-is-turbulent"></a>
#
# ## 5. 美元何时平稳，何时动荡
#
# 第二个模型回答的是有关整体市场的问题，而非单个货币对的问题。货币波动会持续一段时间：有些月份美元变动较小且有序，之后进入一段动荡期，然后又恢复平静。**隐马尔可夫模型**是描述这种情况的标准方法。它假设市场始终处于少数几个不可观测状态之一；每个状态都有自身的均值和方差来生成观测；状态以固定概率从一个交易周期延续到下一个交易周期。此处配置了两个状态，拟合后按方差排序，方差较大的状态被命名为动荡状态。拟合本身不会给状态命名，因为每次拟合返回的两个状态顺序都可能不同。
#
# 输出的不是市场处于哪个状态，而是根据截至当日的数据估计每个交易周期处于动荡状态的概率。概率保留了模型的不确定性；硬标签则会将其丢弃。
#
# 这里只将方差较大的状态称为动荡状态，不作更多解释。方差说明美元变动幅度有多大，而非方向，因此无法识别投资者避险的状态——那还需要变动方向，而本模型没有使用这一信息。

# %% [markdown] tags=[]
# 模型读取一个序列：美元位于货币对一侧的 7 个货币对的平均美元收益。这 7 个货币对就是投资范围表中的美元货币对；平均前必须先校正符号，因为 `USD_JPY` 上涨和 `EUR_USD` 上涨代表美元的相反走势。两侧都根据声明的投资范围推导，而非在此处列出，因此投资范围变化时不会意外漏掉其中一侧。

# %% tags=[]
USD_LONG = [s for s in SYMBOLS if s.startswith("USD_")]
USD_SHORT = [s for s in SYMBOLS if s.endswith("_USD")]
print(f"USD factor legs: long {USD_LONG}, short {USD_SHORT}")

daily_rets = prices.with_columns(
    (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("ret")
).drop_nulls(subset=["ret"])

usd_rets = daily_rets.filter(pl.col("symbol").is_in(USD_LONG + USD_SHORT)).with_columns(
    pl.when(pl.col("symbol").is_in(USD_LONG))
    .then(pl.col("ret"))
    .otherwise(-pl.col("ret"))
    .alias("usd_ret")
)

usd_daily = (
    usd_rets.group_by("timestamp").agg(pl.col("usd_ret").mean().alias("usd_ret")).sort("timestamp")
)

# %% [markdown] tags=[]
# 每个交易周期向模型提供两个数值，而非一个：美元平均收益，以及上方窗口内该收益的滚动标准差。仅凭收益，模型只能根据各交易周期的离散程度区分状态；滚动标准差直接表示近期波动尺度，而两个状态的差异正体现在这一数量上。

# %% tags=[]
usd_daily = usd_daily.with_columns(pl.col("usd_ret").rolling_std(USD_VOL_WINDOW).alias(USD_VOL_COL))

print(f"USD factor series: {len(usd_daily):,} dates")

# %% [markdown] tags=[]
# <a id="reading-the-model-forward"></a>
#
# ### 向前读取模型
#
# 库提供的 `predict_proba` 回答了第 2 节指出不可用的问题：它根据*整个序列*（包括之后的交易周期）返回各状态的概率。仅根据截至当前评分周期的数据计算概率，需要使用向前递推；`case_studies.utils.temporal.filtered_state_probs` 实现了该递推。这里直接导入而不重复编写，因为本书有 6 个 notebook 需要同一递推；此外，它会调用一个不属于库公共接口的方法，把这一细节集中在一处维护比散落在 6 处更合适。


# %% [markdown] tags=[]
# 期望最大化算法会收敛到离起点最近的最优值，因此拟合会从多个起点重复运行，并保留似然最高的结果。若最后一步使似然*下降*，说明拟合尚未收敛；这种结果会被丢弃，而不会悄悄使用。
#
# 仅固定起点还不足以保证拟合结果可复现；由于特征文件通过数值摘要标识，这一区别很重要。初始状态均值来自训练样本的 k-means 划分，而 k-means 会并行汇总样本。浮点加法不满足结合律，因此汇总结果取决于工作任务恰好如何分配到处理器线程；期望最大化算法会将这种差异带入转移矩阵及模型报告的每个概率。随机种子只固定抽取哪些起点，不固定算术运算的调度方式。将拟合限制为单线程也就固定了调度方式；这里的代价只有数秒，因为序列只是每日数值组成的一列。对本 notebook 的拟合分三次独立运行后测得：使用默认线程池时，转移矩阵每次都不同；限制为单线程后，每次都相同。另两个模型也按同样方式检查过，重复运行时结果均可复现。


# %% tags=[]
def fit_best_hmm(X_train: np.ndarray) -> tuple[GaussianHMM, float, int]:
    """返回似然最高且稳定的、仅基于训练数据拟合的 HMM 模型。"""
    best_ll = -np.inf
    best_model = None
    unstable = 0
    for seed in range(N_HMM_RESTARTS):
        try:
            with threadpool_limits(limits=1):
                model = GaussianHMM(
                    n_components=HMM_N_STATES,
                    covariance_type="full",
                    n_iter=100,
                    random_state=seed,
                    tol=1e-4,
                ).fit(X_train)
            history = list(model.monitor_.history)
            final_delta = history[-1] - history[-2] if len(history) >= 2 else 0.0
            # 相对于当前迭代的似然值：以 nat 为单位的绝对阈值会将最优点处普通的浮点波动
            # 判为不稳定；对这种量级的似然使用该阈值会丢弃所有重启结果。
            scale = max(abs(history[-2]) if len(history) >= 2 else 1.0, 1.0)
            if final_delta < -HMM_STABILITY_REL_TOL * scale:
                unstable += 1
                continue
            score = model.score(X_train)
            if np.isfinite(score) and score > best_ll:
                best_ll, best_model = score, model
        except Exception:
            continue
    if best_model is None:
        raise RuntimeError("No stable HMM fit")
    return best_model, best_ll, unstable


# %% [markdown] tags=[]
# 模型生成两列。`hmm_regime_prob_high_vol` 表示交易周期处于高方差状态的概率；`hmm_regime_transition_5d` 表示该概率在过去 5 个交易周期内的变化，将状态概率水平转化为状态变化的度量。
#
# 只有第一列来自拟合。五周期差值只是对输出概率进行算术运算，不涉及估计，因此在完整列上计算一次，而不是放进滚动过程。若此前没有相隔 5 个周期的观测，该值为空，而非零：面板中已有一些行的概率确实没有变化、因而差值为零；若写入零，就无法区分这两种情况。
#
# 跨越重新拟合边界的差值，比较的是两个不同参数版本下的概率。这不是缺陷——生产环境中模型刷新当天就会出现这种情况——但值得说明，因为该列发生跳变的原因可能是市场之外的参数更新。


# %% tags=[]
def hmm_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray, float, int]:
    """在一个窗口上估计状态转移链，并按拟合方差为状态排序。"""
    model, score, unstable = fit_best_hmm(train)
    return model, sort_states_by_variance(model), score, unstable


def hmm_apply(fitted: tuple, prefix: np.ndarray) -> np.ndarray:
    """通过向前递推，计算前缀中每行处于较高方差状态的概率。"""
    model, order, _, _ = fitted
    return filtered_state_probs(model, prefix)[:, order[1]].reshape(-1, 1)


# %% [markdown] tags=[]
# <a id="why-the-model-reads-percent-and-not-decimals"></a>
#
# ### 为什么模型读取百分数而非小数
#
# 传给模型的序列会乘以 100，因此美元变动几个十分百分点时，输入数值接近 1，而不是接近千分之一。这与市场无关，完全是由 `GaussianHMM` 内部两个固定数值常量所致：它们都会向状态方差加上固定数值，且不会根据输入数据尺度调整：
#
# - `min_covar` 会加到拟合初始协方差上，因此决定搜索从哪里*开始*，而非最终停在哪里。它不是拟合值的下限。
# - `covars_prior` 会在拟合的每一步加上，并按状态当前包含的观测数进行缩放。它会抬高各状态的方差估计，且状态包含的观测越多，这一影响越小。
#
# 这两个默认值都是按数量级为 1 的数据设定的。每日外汇收益比其小三个数量级，方差则小五个数量级，低于这两个常量。因此若输入小数收益，模型会从几乎由常量而非数据决定的协方差开始拟合，第二个常量还会使返回的方差明显偏高。乘以 100 后，方差增大 10,000 倍，就会进入这些默认值适用的范围。
#
# 下方单元格会根据两个常量所作用的序列测量其影响，而非只作断言。

# %% tags=[]
HMM_SCALE = 100.0  # 小数收益 -> 百分数，因此两个固定常数相对于输入更小
HMM_MIN_COVAR = GaussianHMM().min_covar  # 加到初始协方差上
HMM_COVARS_PRIOR = GaussianHMM().covars_prior  # 在每一步拟合时加上

# %% [markdown] tags=[]
# 滚动过程会遍历完整序列，包括留出集交易周期，因为留出集中的每个周期都需要特征值。不得使用留出集数据的是*参数估计*；这由 `freeze_after` 控制，而不是通过截断输入实现：越过留出集之前的最后一个交易周期后，滚动过程停止重新估计，并继续应用最近一次拟合结果。
#
# 下方打印的方差只在留出集之前的数据上测量。这是整个缩放理由所依赖的测量；无论周边代码如何处理，只要通过查看留出集确定常数，该参数就是用留出集估计出的。

# %% tags=[]
full_usd = usd_daily.drop_nulls(subset=["usd_ret", USD_VOL_COL])
usd_dates = full_usd["timestamp"].to_list()
usd_arr = full_usd.select(["usd_ret", USD_VOL_COL]).to_numpy() * HMM_SCALE
HMM_FROZEN_AFTER = sum(d < HOLDOUT_START for d in usd_dates)
_native = (
    full_usd.filter(pl.col("timestamp") < HOLDOUT_START).select(["usd_ret", USD_VOL_COL]).to_numpy()
)
assert len(_native) == HMM_FROZEN_AFTER, (
    "the pre-holdout prefix and the freeze index disagree, so the walk would re-estimate "
    "on a session the scaling measurement excludes"
)
print(
    f"USD series: {len(usd_dates):,} sessions, {usd_dates[0]} to {usd_dates[-1]}; "
    f"parameters frozen after {usd_dates[HMM_FROZEN_AFTER - 1]}, the last before the holdout"
)

# %% [markdown] tags=[]
# 这两项比较都针对模型实际读取的收益列方差。第二个常量会除以某状态包含的观测数，因此假定拟合样本平均分配到两个状态，可在不重新拟合的情况下估算其数量级。

# %% tags=[]
native_var = float(_native[:, 0].var())
scaled_var = float((_native[:, 0] * HMM_SCALE).var())
obs_per_state = len(_native) / HMM_N_STATES
prior_term = HMM_COVARS_PRIOR / obs_per_state

print(f"USD return variance          native {native_var:.3e}   scaled {scaled_var:.3e}")
print(f"Observations per state, approx.    {obs_per_state:,.0f}")
print("\nAt the start, min_covar added straight to the covariance:")
print(
    f"  min_covar {HMM_MIN_COVAR:.1e} / variance   native {HMM_MIN_COVAR / native_var:9.1f}x"
    f"   scaled {HMM_MIN_COVAR / scaled_var:.4f}x"
)
print("\nAt every step, covars_prior spread over a state's observations:")
print(
    f"  prior term {prior_term:.2e}          native inflates "
    f"{1 + prior_term / native_var:.3f}x   scaled inflates {1 + prior_term / scaled_var:.3f}x"
)

# %% [markdown] tags=[]
# 整个序列只滚动一次；循环还会保留每次估计中被丢弃的重启次数及对应的转移矩阵。这里只有一个市场级序列，因此只需滚动一次，而非每个货币对各滚动一次。

# %% tags=[]
hmm_estimates = []
unstable_hmm_fits = 0


def _hmm_recording_fit(train: np.ndarray) -> tuple:
    """估计一个区块，并记录拟合结果，供稳定性图使用。"""
    global unstable_hmm_fits
    fitted = hmm_fit(train)
    model, order, score, unstable = fitted
    unstable_hmm_fits += unstable
    transition = model.transmat_[np.ix_(order, order)]
    hmm_estimates.append(
        {
            "fit_end": int(len(train)),
            "fit_through": usd_dates[len(train) - 1],
            "persist_low_vol": float(transition[0, 0]),
            "persist_high_vol": float(transition[1, 1]),
            "log_likelihood": float(score),
            "model": model,
            "order": order,
        }
    )
    return fitted


hmm_values = walk_forward_feature(
    usd_arr,
    timestamps=full_usd["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=_hmm_recording_fit,
    apply=hmm_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
print(
    f"Regime chain estimated {len(hmm_estimates)} times; unstable restarts excluded: {unstable_hmm_fits}"
)

# %% [markdown] tags=[]
# 下方矩阵是滚动过程进行的**首次**估计——仅在预热数据上拟合，因此对应本次运行中最早的窗口。矩阵会明确取首次估计，而非循环停止处的结果，因为最后一次估计会被冻结并延续到留出集，描述的是近期历史而非正文讨论的时期。
#
# 每行代表交易周期开始时所处的状态，每列表示下一交易周期进入对应状态的概率，因此对角线表示状态延续的概率。若状态以概率 $p$ 延续，其平均持续时间为 $1/(1-p)$ 个交易周期，这也就是最后一列；相比概率本身，这个数值更容易解读。

# %% tags=[]
_first_estimate = hmm_estimates[0]
trans = _first_estimate["model"].transmat_[
    np.ix_(_first_estimate["order"], _first_estimate["order"])
]
transition_table = pl.DataFrame(
    {
        "from_state": ["low_vol", "high_vol"],
        "to_low_vol": [trans[0, 0], trans[1, 0]],
        "to_high_vol": [trans[0, 1], trans[1, 1]],
        "expected_sessions": [1.0 / (1.0 - trans[0, 0]), 1.0 / (1.0 - trans[1, 1])],
    }
)
print(
    f"Transition matrix of the first estimate, fitted through "
    f"{_first_estimate['fit_through']}, states ordered by variance:"
)
transition_table

# %% [markdown] tags=[]
# 如本节所述，五周期差值在此处根据输出列计算。`shift(5)` 会使最初 5 个有值的交易周期为空，因为没有更早 5 个周期的数值可用于求差；预热区间也始终为空。

# %% tags=[]
hmm_df = (
    pl.DataFrame(
        {
            "timestamp": usd_dates,
            "hmm_regime_prob_high_vol": hmm_values[:, 0],
        }
    )
    .filter(pl.col("hmm_regime_prob_high_vol").is_not_nan())
    .sort("timestamp")
    .with_columns(
        (pl.col("hmm_regime_prob_high_vol") - pl.col("hmm_regime_prob_high_vol").shift(5)).alias(
            "hmm_regime_transition_5d"
        )
    )
)
print(f"Regime features: {len(hmm_df):,} sessions, {hmm_df['timestamp'].min()} onward")

# %% [markdown] tags=[]
# **本节的三项检查均针对实际输出执行**。先检查计划，再报告预热期，最后执行截断测试。向前递推在此处直接编写，而非调用库方法，因此只有截断测试能检验它是否区别于基于完整序列的状态概率；后者会将所有后续交易周期都带入每个较早的数值。

# %% tags=[]
_covered = np.zeros(len(usd_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(usd_dates), HMM_BURNIN, HMM_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
_emitted = ~np.isnan(hmm_values[:, 0])
assert not (_emitted & ~_covered).any(), (
    "a regime probability was emitted at an index no estimation block speaks for"
)
assert not _emitted[:HMM_BURNIN].any(), (
    "a regime probability was emitted inside the burn-in, before any estimate existed"
)
assert all(e["fit_through"] < HOLDOUT_START for e in hmm_estimates), (
    "an estimate read a holdout session, so `freeze_after` did not bind"
)
assert hmm_df["timestamp"].max() >= HOLDOUT_START, (
    "the walk emitted nothing inside the holdout, which is the vintage a holdout evaluation reads"
)

_first_regime = hmm_df["timestamp"].min()
_burnt_regime = sum(_oldest["train_start"] <= d < _first_regime for d in usd_dates)
print(
    f"Every regime probability sits at or after the end of the block that estimated it, "
    f"and the last of the {len(hmm_estimates)} estimates reads through "
    f"{hmm_estimates[-1]['fit_through']}, before the holdout opens {HOLDOUT_START}."
)
print(
    f"Burn-in: the first value is dated {_first_regime}, so the oldest window "
    f"{_oldest['fold']} loses {_burnt_regime} of the {sum(_oldest['train_start'] <= d <= _oldest['train_end'] for d in usd_dates)} "
    f"dollar-factor sessions in its training window, and none in its validation window."
)
assert _first_regime < min(f["val_start"] for f in folds), (
    "the regime burn-in reaches into a validation window"
)

# %% tags=[]
seal_obs = usd_arr[:HMM_BURNIN]
seal_model, _, _ = fit_best_hmm(seal_obs)
cut = len(seal_obs) // 2
hmm_drift = float(
    np.abs(
        filtered_state_probs(seal_model, seal_obs)[:cut]
        - filtered_state_probs(seal_model, seal_obs[:cut])
    ).max()
)
assert hmm_drift < 1e-10, f"filtered probabilities moved by {hmm_drift:.2e} - not filtered"
print(
    f"Deleting the last {len(seal_obs) - cut} observations of the burn-in window moves the "
    f"first {cut} probabilities by {hmm_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="6-what-the-return-model-did-not-see-coming"></a>
#
# ## 6. 收益模型没有预料到的变化
#
# 第三个模型是三者中最简单的，输出也最直接。对每个货币对的日收益拟合 ARIMA(1,0,1)，表示今天的收益部分可由昨天的收益预测，部分可由昨天的预测误差预测——分别对应一个自回归项和一个移动平均项，也是该模型族能提供的最短记忆。每日货币收益接近不可预测，因此这类拟合能解释的内容很少，这正是重点：保留的特征不是预测值，而是**预测未能命中的部分**。较大的误差表示该交易周期的变动不同于近期历史，与较大的收益不是同一个量。
#
# 模型生成三列：预测值、误差，以及用*估计窗口*显示的误差离散程度对误差进行缩放后的值，因此平静和波动较大的货币对可以比较。该离散程度会随系数变化，并与系数一同传递，因此二者的有效范围相同。
#
# 递推超出估计窗口后，拟合系数仍必须保持不变。`arima_one_step_forecast` 保证这一点：状态递推随着每个新观测向前推进，而系数保持拟合时的值。此处与 cme_futures 案例共用该实现，而不重复编写，因为两处都需要这一保证；复制一份实现能否与原实现一致只能碰运气。
#
# 底层仍然是库函数，因此下方检查会绕过辅助函数，直接逐元素比较参数向量与 `statsmodels` 的结果。若通过被检查的辅助函数执行检查，它只会和自身结果一致；独立的对照结果才是这里需要的验证。这也解释了为何下方单元格保留了单独的 `ARIMA(` 调用，却不违反只使用一个滤波器的规则——该单元格不生成特征值。


# %% tags=[]
def arima_fit(train: np.ndarray) -> dict:
    """在一个窗口上估计模型系数及其误差的离散程度。"""
    fitted = ARIMA(train[:, 0], order=ARIMA_ORDER).fit()
    return {"fit": fitted, "resid_std": float(np.std(fitted.resid)) + 1e-10}


def arima_apply(fitted: dict, prefix: np.ndarray) -> np.ndarray:
    """对一个前缀计算一步期预测，并附上估计窗口中误差的离散程度。"""
    predicted = arima_one_step_forecast(fitted["fit"], prefix[:, 0])
    return np.column_stack([predicted, np.full(len(prefix), fitted["resid_std"])])


# %% [markdown] tags=[]
# 每个货币对的完整收益序列只滚动一次。与状态空间模型一样，每个区块都会从序列起点运行递推，并且只保留该区块自身的行，因为状态空间递推没有有意义的重启位置。相较于第 4 节的 Nelder–Mead 搜索，ARIMA 拟合开销很小，因此在当前进程中运行，而不使用进程池。


# %% tags=[]
arima_frames = []
for symbol in SYMBOLS:
    sym_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
    sym_dates = sym_data["timestamp"].to_list()
    sym_close = sym_data["close"].to_numpy()
        # 计算收益需要前一个交易周期，因此收益序列比价格序列短一行，
        # 起点也晚一个交易周期。
    sym_rets = np.diff(sym_close) / sym_close[:-1]
    ret_dates = sym_dates[1:]
    try:
        values = walk_forward_feature(
            sym_rets.reshape(-1, 1),
            timestamps=np.asarray(ret_dates),
            burnin=ARIMA_BURNIN,
            refit_every=ARIMA_REFIT_EVERY,
            fit=arima_fit,
            apply=arima_apply,
            n_features=2,
            freeze_after=sum(d < HOLDOUT_START for d in ret_dates),
        )
    except Exception as exc:
        raise RuntimeError(f"ARIMA walk failed for {symbol}") from exc
    residual = sym_rets - values[:, 0]
    arima_frames.append(
        pl.DataFrame(
            {
                "timestamp": ret_dates,
                "symbol": symbol,
                "arima_forecast": values[:, 0],
                "arima_residual": residual,
                "arima_residual_zscore": residual / values[:, 1],
            }
        )
    )

arima_df = (
    pl.concat(arima_frames)
    .filter(pl.col("arima_forecast").is_not_nan())
    .sort(["symbol", "timestamp"])
)
print(f"\nReturn-model features: {len(arima_df):,} rows across {n_symbols} pairs")

# %% [markdown] tags=[]
# **沿用前三项检查，并增加本节特有的一项**。仍检查估计计划、预热期和截断结果；三项之间还要核对本模型特有的性质：`apply(..., refit=False)` 能在不重新估计的情况下延续递推。单独进行截断检查无法发现重新拟合，因为在更长序列上重新估计的模型仍然是向前运行的；因此还要逐元素比较两组参数向量。

# %% tags=[]
_arima_ret_dates = (
    prices.filter(pl.col("symbol") == SYMBOLS[0]).sort("timestamp")["timestamp"].to_list()[1:]
)
_covered = np.zeros(len(_arima_ret_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(_arima_ret_dates), ARIMA_BURNIN, ARIMA_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
_valued_dates = set(arima_df.filter(pl.col("symbol") == SYMBOLS[0])["timestamp"].to_list())
assert not any(
    d in _valued_dates
    for d, is_covered in zip(_arima_ret_dates, _covered, strict=True)
    if not is_covered
), f"{SYMBOLS[0]}: a forecast was emitted at a session no estimation block speaks for"

_first_arima = arima_df["timestamp"].min()
_burnt_arima = sum(_oldest["train_start"] <= d < _first_arima for d in all_dates)
print(
    f"Every forecast sits at or after the end of the block that estimated it. Burn-in: the "
    f"first value is dated {_first_arima}, so the oldest window {_oldest['fold']} loses "
    f"{_burnt_arima} of its {_oldest['n_train']} training sessions and none of its "
    f"validation sessions."
)
assert _first_arima < min(f["val_start"] for f in folds), (
    "the return-model burn-in reaches into a validation window"
)

# %% tags=[]
seal_data = prices.filter(
    (pl.col("symbol") == SYMBOLS[0]) & (pl.col("timestamp") < HOLDOUT_START)
).sort("timestamp")
seal_close = seal_data["close"].to_numpy()
seal_rets = np.diff(seal_close) / seal_close[:-1]
seal_fit = ARIMA(seal_rets[:ARIMA_BURNIN], order=ARIMA_ORDER).fit()
seal_applied = seal_fit.apply(seal_rets, refit=False)
param_drift = float(np.abs(np.asarray(seal_fit.params) - np.asarray(seal_applied.params)).max())
assert param_drift == 0.0, f"apply() re-estimated: parameters moved by {param_drift:.2e}"

seal_cut = len(seal_rets) // 2
full_pred = np.asarray(seal_applied.predict(start=0, end=len(seal_rets) - 1))
prefix_pred = np.asarray(
    seal_fit.apply(seal_rets[:seal_cut], refit=False).predict(start=0, end=seal_cut - 1)
)
arima_drift = float(np.abs(full_pred[:seal_cut] - prefix_pred).max())
assert arima_drift < 1e-10, f"forecasts moved by {arima_drift:.2e} - not a forward pass"
print(
    f"Extending {SYMBOLS[0]} from {ARIMA_BURNIN} to {len(seal_rets)} observations moves the "
    f"fitted parameters by {param_drift:.2e}, and deleting the last "
    f"{len(seal_rets) - seal_cut} of them moves the first {seal_cut} forecasts by "
    f"{arima_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="7-do-the-fitted-parameters-move-as-the-schedule-rolls"></a>
#
# ## 7. 拟合参数会随着计划滚动而变化吗？
#
# 按固定间隔重新拟合是一个设计选择，本节会对此进行检查。状态空间模型和状态模型的估计窗口每次扩展一个季度，收益模型则每次扩展一个月，因此相邻估计窗口几乎完全重叠，参数理应缓慢变化。若每次估计返回的参数完全相同，说明重新拟合没有带来收益，一次拟合就足够；若参数大幅波动，则说明依赖这些参数的特征在不同区块中含义不同，使用时应将此视为警示。
#
# 左图是状态空间模型的三个噪声规模，按货币对取中位数，避免某个表现异常的货币对代表整个区块。由于这三个参数按构造就相差多个数量级，坐标轴采用对数尺度：报价噪声、水平变动和斜率变动并非可直接比较的量。
#
# **先看观测噪声曲线**。若它接近水平噪声，模型就按预期区分了两者。若它降到实际上等于零的数值，说明搜索把似然推到了参数空间边界之外：当 $R$ 为零时，模型会完全相信每个观测价格，因此报告的水平就是价格本身，对该水平的不确定性也会降为零。`kalman_smoothness` 是该不确定性的倒数，因此在这些区块中会饱和于分母设置下限后对应的常数。区块内该列仍可对货币对排序；跨区块时它不再处于同一尺度，汇总这些值之前需要了解这一点。
#
# 这是拟合本身的局限，而非估计流程失效。它没有引入前视偏差：发生问题的搜索只读取截至所描述交易周期之前的序列前缀。
#
# 右图显示美元两个状态各自持续多久。两个自转移概率都很接近 1，若直接绘制，会有两条曲线挤在坐标轴顶端，彼此差异难以看出。因此改为绘制相应的持续长度 $1/(1-p_{\text{stay}})$——这是读者本来就会关心的量，也是 `hmm_regime_transition_5d` 所响应的量。
#
# 收益模型按货币对分别重新拟合，两个系数没有可放在共同坐标轴上对照的市场级基准，因此这里不画其曲线。

# %% tags=[]
kalman_param_df = pl.DataFrame(kalman_params).with_columns(
    pl.col("fit_end").alias("estimate_through_index")
)
kalman_param_summary = (
    kalman_param_df.group_by("fit_end")
    .agg(
        pl.col("observation_noise").median().alias("observation_noise"),
        pl.col("level_noise").median().alias("level_noise"),
        pl.col("slope_noise").median().alias("slope_noise"),
        pl.len().alias("n_pairs"),
    )
    .sort("fit_end")
    .with_columns(
        pl.col("fit_end")
        .map_elements(lambda i: all_dates[min(int(i), len(all_dates)) - 1], return_dtype=pl.Date)
        .alias("fit_through")
    )
)
hmm_param_df = pl.DataFrame(
    [{k: v for k, v in e.items() if k not in ("model", "order")} for e in hmm_estimates]
).sort("fit_end")

# %% [markdown] tags=[]
# 观测噪声变化范围是一个标量，而横跨 20 个数量级的坐标轴不应让读者自行估算该范围。若某区块的中位数 $R$ 比最大区块低超过 6 个数量级，就将其视为塌缩；这一差距远大于区块间的常规波动，二者不会混淆。最后一行量化了这种塌缩对该方差所影响特征的作用。

# %% tags=[]
_r = kalman_param_summary["observation_noise"]
_zero_threshold = float(_r.max()) * 1e-6
_zeroed = kalman_param_summary.filter(pl.col("observation_noise") < _zero_threshold)
_intact = kalman_param_summary.filter(pl.col("observation_noise") >= _zero_threshold)
print(f"Observation noise R, median across pairs, over {len(kalman_param_summary)} estimates:")
print(
    f"  {len(_intact)} estimates fitting normally: "
    f"{_intact['observation_noise'].min():.2e} to {_intact['observation_noise'].max():.2e}"
)
if len(_zeroed):
    _drop = float(_intact["observation_noise"].min()) / float(_zeroed["observation_noise"].max())
    print(
        f"  {len(_zeroed)} estimates where it went to zero, first "
        f"{_zeroed['fit_through'].min()}: {_zeroed['observation_noise'].min():.2e} to "
        f"{_zeroed['observation_noise'].max():.2e}"
    )
    print(f"  the fall is a factor of {_drop:.1e}, {np.log10(_drop):.1f} orders of magnitude")
print(
    f"Level noise moves by a factor of "
    f"{float(kalman_param_summary['level_noise'].max() / kalman_param_summary['level_noise'].min()):.2f}"
    f" across estimates; slope noise by "
    f"{float(kalman_param_summary['slope_noise'].max() / kalman_param_summary['slope_noise'].min()):.1f}"
)

# %% tags=[]
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Fitted noise sizes", "Dollar-state run length"],
    horizontal_spacing=0.12,
)
for column, name, color in (
    ("observation_noise", "Observation noise R", COLORS["blue"]),
    ("level_noise", "Level noise", COLORS["amber"]),
    ("slope_noise", "Slope noise", COLORS["copper"]),
):
    fig.add_trace(
        go.Scatter(
            x=kalman_param_summary["fit_through"].to_list(),
            y=kalman_param_summary[column].to_list(),
            mode="lines",
            name=name,
            line={"color": color},
        ),
        row=1,
        col=1,
    )
# 两个面板共用一个图例，因此状态曲线使用噪声曲线未使用的颜色；
# 共用图例中重复的颜色会让人以为是同一条序列。
for column, name, color in (
    ("persist_high_vol", "Turbulent state, run length", COLORS["negative"]),
    ("persist_low_vol", "Calm state, run length", COLORS["positive"]),
):
    fig.add_trace(
        go.Scatter(
            x=hmm_param_df["fit_through"].to_list(),
            y=(1.0 / (1.0 - hmm_param_df[column])).to_list(),
            mode="lines",
            name=name,
            line={"color": color, "dash": "dot"},
        ),
        row=1,
        col=2,
    )

# %% [markdown] tags=[]
# 两个面板的单位不同，因此各自使用独立坐标轴。左图以 10 的幂标注，而不是使用 Plotly 默认采用的 SI 前缀；后者会将 $10^{-6}$ 显示为“1u”，但方差没有这种单位。

# %% tags=[]
fig.update_yaxes(
    title_text="Variance (log scale)",
    type="log",
    exponentformat="power",
    row=1,
    col=1,
)
fig.update_yaxes(title_text="Expected run length (sessions)", rangemode="tozero", row=1, col=2)
fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=1)
fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=2)
fig.update_layout(
    title=(
        "Every fitted parameter moves as the schedule rolls, one of them to zero"
        "<br><sup>Left: median across pairs of the three noise sizes, on a log axis."
        "<br>Right: one market-level estimate per refit, read as 1/(1 - p) sessions."
        "<br>Both panels are estimated parameters, not feature means.</sup>"
    ),
    height=460,
    margin={"t": 150},
)
show_plotly_with_alt(
    fig,
    "Two panels against the last session behind each estimate, running from 2012 to the "
    "start of the holdout. On the left, the three fitted state-space noise sizes on a "
    "logarithmic axis: the level noise is the largest and holds a nearly flat line, the "
    "slope noise sits many orders below it and also holds, while the observation noise "
    "tracks near the level noise for most estimates and drops away by more than ten orders "
    "of magnitude on the ones where the search puts it at zero. On the right, the expected "
    "run length of each dollar-regime state in sessions, one point per refit, the two "
    "traces moving gradually as their estimation windows expand.",
)

# %% [markdown] tags=[]
# <a id="8-bring-the-three-sets-together"></a>
#
# ## 8. 合并三组特征
#
# 三个模型生成的表形状各不相同。状态空间模型和收益模型按货币对拟合，因此其行以货币对和交易周期为键。美元状态模型读取一个市场级序列，所以它的行不包含货币对，且同一交易周期的两个数值会附加到每个货币对上。连接该模型时是多对一，而两个按货币对生成的表是一对一；每次连接都会声明预期关系，因此若上游形状发生变化，notebook 会在此停止，而不会静默扩增行数。
#
# 键是 `(timestamp, symbol)`，不包含其他字段。本 notebook 过去采用的方案还包括第三个键 `fold`，用于记录生成该行的拟合过程；同一交易周期在不同折中有不同数值。现在数值由估计计划而非交叉验证折限定，因此每个货币对和交易周期只有一个值，fold 列也就不再有记录意义。

# %% tags=[]
temporal_df = kalman_df.sort(["symbol", "timestamp"])

if len(hmm_df) > 0:
    temporal_df = temporal_df.join(hmm_df, on="timestamp", how="left", validate="m:1")

if len(arima_df) > 0:
    temporal_df = temporal_df.join(arima_df, on=["symbol", "timestamp"], how="left", validate="1:1")

temporal_df = temporal_df.sort(["symbol", "timestamp"])

temporal_feature_cols = [c for c in temporal_df.columns if c not in {"timestamp", "symbol"}]
duplicate_keys = temporal_df.select(pl.struct("timestamp", "symbol").is_duplicated().sum()).item()
assert duplicate_keys == 0, f"Duplicate temporal keys: {duplicate_keys}"

print(f"\nMerged features: {len(temporal_df):,} rows, {len(temporal_feature_cols)} columns")
print(f"Features: {temporal_feature_cols}")

# %% [markdown] tags=[]
# <a id="where-the-joins-left-a-gap"></a>
#
# ### 连接后留下的缺口
#
# 上方的重复键检查能够发现连接导致的行数扩增。另一种失败情况则无法由该检查发现：左连接未找到匹配项时会写入空值，且行数保持不变。此时键仍然唯一，但对应列已不再是测量值。无论匹配与否，行数都相同，因此需要单独检查。
#
# 此处有两个符合预期的缺口，且都来自预热期。三个模型中，美元状态模型的预热期最长：美元因子本身要等 21 个交易周期的波动率窗口填满后才开始，因此该模型还需要 504 个交易周期。面板最早的交易周期有状态空间和收益模型的数值，但没有美元状态值。收益模型的预热期比状态空间模型短一个交易周期，因为计算收益需要前一个交易周期。这些行会被计数和报告，而不会删除：这些行上已有的列仍可使用。
#
# 缺口是否重要取决于它出现的位置。这里所有缺口都位于面板开头，早于最早验证窗口数年，因此每个验证行都必须包含所有数值；下方检查会断言这一点。若验证行出现空值，说明连接键未匹配，却被误认为是预热期缺失；而这一行恰好属于第 11 节测量的范围。

# %% tags=[]
IN_ANY_VALIDATION = pl.any_horizontal(
    [pl.col("timestamp").is_between(f["val_start"], f["val_end"], closed="both") for f in folds]
)
validation_rows = temporal_df.filter(IN_ANY_VALIDATION)
null_census = temporal_df.select(
    [pl.col(c).null_count().alias(c) for c in temporal_feature_cols]
).to_dicts()[0]
val_nulls = validation_rows.select(
    [pl.col(c).null_count().alias(c) for c in temporal_feature_cols]
).to_dicts()[0]

for column, n_null in null_census.items():
    if not n_null:
        continue
    missing = temporal_df.filter(pl.col(column).is_null())
    print(
        f"  {column}: {n_null:,} null of {len(temporal_df):,} "
        f"({n_null / len(temporal_df):.3%}), {missing['timestamp'].n_unique()} sessions, "
        f"{missing['timestamp'].min()} to {missing['timestamp'].max()}"
    )
assert not any(val_nulls.values()), (
    f"a validation row is missing a feature value: { {c: n for c, n in val_nulls.items() if n} }"
)
print(
    f"Columns fully populated: {sum(1 for n in null_census.values() if not n)} "
    f"of {len(temporal_feature_cols)}; "
    f"nulls in the {len(validation_rows):,} validation rows: 0"
)

# %% [markdown] tags=[]
# <a id="9-write-the-artifact"></a>
#
# ## 9. 写出产物
#
# 写入文件前会检查两项属性，二者都与键有关。
#
# 键为 `(timestamp, symbol)`，且必须唯一，避免下游连接静默扩增行数。同时不得有 `fold` 列：若读者看到该列，就会按折标记筛选数据，而非按正在拟合的标签边界选择数据——本 notebook 已不再采用这种方案。此处直接用断言检查，而不是只在正文中说明；否则未来若有人重新引入该列，直到下游连接使面板行数翻倍才会发现问题。

# %% tags=[]
assert "fold" not in temporal_df.columns, (
    "the frame carries a fold column: a value here is bounded by the estimation schedule "
    "and not by a cross-validation window, so there is nothing for a fold id to record"
)
assert temporal_df.select(pl.struct("timestamp", "symbol").n_unique()).item() == len(temporal_df), (
    "the artifact is not one row per (timestamp, symbol)"
)
print(
    f"Artifact: {len(temporal_df):,} rows on (timestamp, symbol), "
    f"{temporal_df['symbol'].n_unique()} pairs, {temporal_df['timestamp'].n_unique():,} "
    f"sessions from {temporal_df['timestamp'].min()} to {temporal_df['timestamp'].max()}, "
    f"no fold column."
)

# %% [markdown] tags=[]
# parquet 会与一条简短记录一并写出，格式与 `03_financial_features` 在自己的特征矩阵旁写出的记录相同。记录中包含摘要值——根据文件内容计算出的短字符串，内容相同的两个文件会得到相同字符串，任一数值变化都会得到不同字符串。摘要根据特征值而非文件原始字节计算，因此重新运行 notebook 并得到相同数值时，摘要保持不变；拟合结果变化时，摘要也会改变。
#
# 记录还会说明这些数值是根据什么构建的，这里仅使用价格文件。若同时记录标签文件，就会错误地记下并不存在的数据依赖：标签文件只在确定折边界时发挥作用，由这些边界限定拟合，而本计划本身不读取标签。
#
# 记录还会保存估计计划，这是读者理解输出数值含义所需的信息。

# %% tags=[]
output_path = FEATURES_DIR / "model_based.parquet"
ARTIFACT_KEY = ["timestamp", "symbol"]
# 由特征列动态推导，而不是手动枚举，避免上面添加特征后遗漏对其
# 是否有值的检查。
FEATURE_COLUMNS = [c for c in temporal_df.columns if c not in ARTIFACT_KEY]

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_model_based(
    temporal_df,
    output_path,
    keys=ARTIFACT_KEY,
    feature_columns=FEATURE_COLUMNS,
    time_column="timestamp",
    fold_column=None,
    written_by="case_studies/fx_pairs/04_model_based_features.py",
    inputs={"load_fx_pairs:4h": value_digest(prices)},
    metadata={
        "estimation_schedule": [
            {
                "model": row["model"],
                "burnin": row["burnin"],
                "refit_every": row["refit_every"],
                "observations": row["observations"],
                "estimates": row["estimates"],
                "first_value": str(row["first_value"]),
                "frozen_from": str(row["frozen_from"]),
            }
            for row in schedule_summary
        ]
    },
)
print(f"Saved: {output_path.relative_to(CASE_DIR)}")
print(f"  Shape: {temporal_df.shape}")
print(f"  Digest: {record['digest']}")

# %% [markdown] tags=[]
# <a id="10-take-the-validation-rows-and-look-at-them"></a>
#
# ## 10. 取出验证行进行检查
#
# 从这里开始，所有分析都针对本 notebook 未拟合过的行。8 个验证窗口首尾相接——窗口 7 的结束日期是窗口 6 的开始日期之前一个交易周期——因此取这些窗口的并集后会得到连续且不会重复计数的交易周期序列，下方检查会直接断言这一点，而非依赖假设。
#
# 训练行可以作为下游拟合的输入，但不能作为判断特征表现的证据，因为后续估计会读取这些行。采用相同边界也会排除留出集，因为验证窗口都没有延伸到留出集。
#
# 此处没有折可供筛选。旧方案需要取出每折自身的行并将其堆叠，因为同一交易周期在不同折里会有不同值，而且只有其中一个值是样本外的。现在每个交易周期只有一个值；只要其参数估计早于对应验证窗口的起点，该值就是样本外值，而估计计划已经保证了这一点，因此这里只需按日期筛选。

# %% tags=[]
eval_features = validation_rows.sort(["timestamp", "symbol"])
eval_duplicates = eval_features.select(
    pl.struct("timestamp", "symbol").is_duplicated().sum()
).item()
assert eval_duplicates == 0, f"Overlapping validation features: {eval_duplicates}"
assert eval_features["timestamp"].max() < HOLDOUT_START, (
    "a validation row is dated inside the holdout"
)
print(
    f"Validation rows: {len(eval_features):,} across {eval_features['timestamp'].n_unique():,} "
    f"sessions, {eval_features['timestamp'].min()} to {eval_features['timestamp'].max()}"
)

# %% [markdown] tags=[]
# <a id="what-the-regime-model-inferred-and-what-it-read"></a>
#
# ### 状态模型推断了什么，又读取了什么
#
# 在进行评分前，值得先查看一个拟合量与其推断依据的序列之间的关系。图中绘出每个验证周期处于动荡状态的概率，下面的坐标轴显示模型读取的 21 周期美元波动率。两者形状应当一致，但不应是同一条线：模型不是按波动率阈值分类，而是结合模型对前一交易周期市场状态的判断，比较哪种状态最能解释它看到的一对数值。
#
# 虚线标出滚动过程重新拟合的位置。相邻虚线之间的每段结果都来自一次独立估计，该估计只读取自身起点之前的全部数据。因此，若曲线恰好在虚线处跳变，代表相邻两次估计结果不同，而非市场发生变化——这一点可从本图看出，第 7 节的稳定性图则无法体现。这里的虚线远多于过去每折之间的切换线，这正是方案的变化：过去每年切换一次，现在每季度切换一次。

# %% tags=[]
if "hmm_regime_prob_high_vol" in eval_features.columns:
    hmm_validation = (
        eval_features.select("timestamp", "hmm_regime_prob_high_vol")
        .unique("timestamp", keep="last")
        .sort("timestamp")
        .drop_nulls()
        .join(usd_daily.select("timestamp", USD_VOL_COL), on="timestamp", how="left")
    )
    high_vol_share = float((hmm_validation["hmm_regime_prob_high_vol"] >= 0.5).mean())
    print(
        f"Validation sessions the model puts in the turbulent state with probability 0.5 "
        f"or more: {high_vol_share:.1%} of {len(hmm_validation):,}"
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.62, 0.38],
        vertical_spacing=0.07,
    )
    fig.add_trace(
        go.Scatter(
            x=hmm_validation["timestamp"],
            y=hmm_validation["hmm_regime_prob_high_vol"],
            mode="lines",
            line={"color": COLORS["blue"], "width": 1.2},
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hmm_validation["timestamp"],
            y=(hmm_validation[USD_VOL_COL] * 100),
            mode="lines",
            line={"color": COLORS["copper"], "width": 1.2},
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)
    _shown = (hmm_validation["timestamp"].min(), hmm_validation["timestamp"].max())
    for estimate in hmm_estimates:
        if _shown[0] <= estimate["fit_through"] <= _shown[1]:
            fig.add_vline(
                x=estimate["fit_through"].isoformat(),
                line_dash="dot",
                line_color=COLORS["neutral"],
            )
    fig.update_yaxes(title_text="P(turbulent)", range=[0, 1], row=1, col=1)
    fig.update_yaxes(
        title_text=f"Dollar volatility, {USD_VOL_WINDOW}d (%)",
        rangemode="tozero",
        row=2,
        col=1,
    )
    fig.update_xaxes(title_text="Validation session", row=2, col=1)
    fig.update_layout(
        title=(
            "The turbulent state switches on and off, tracking the volatility below"
            "<br><sup>Validation sessions only, one continuous run."
            "<br>Dotted rules are refits: each stretch comes from a model fitted"
            "<br>on everything up to that point.</sup>"
        ),
        height=560,
        margin={"t": 130},
    )
    show_plotly_with_alt(
        fig,
        "Two stacked panels sharing a time axis of validation sessions. The upper panel "
        "is the probability the model assigns to the turbulent state, which spends most "
        "of its time pinned at zero or one and switches between them abruptly rather "
        "than drifting. The lower panel is the dollar volatility over the same "
        "sessions, and its sustained rises line up with the stretches the upper panel "
        "holds at one. Dotted vertical rules mark where the model was refitted, roughly "
        "one per quarter, and the series runs continuously across them.",
    )
else:
    high_vol_share = float("nan")
    print("Regime figure omitted: the reduced run produces no dollar series.")

# %% [markdown] tags=[]
# <a id="11-does-any-of-this-rank-the-cross-section"></a>
#
# ## 11. 这些特征能否对横截面排序？
#
# 该筛查针对每个输出列提出一个问题：在验证行中，按每个交易周期跨货币对计算、再取平均的秩相关性，与下一交易周期收益之间是否显著偏离零？这一统计量——信息系数——是判断某列能否对横截面排序的标准初步检验；在此它仅用于诊断，而非作出决策：不会据此选择或删除特征。
#
# `05_evaluation` 会将这些列与第 8 章的金融特征集合连接，并测量它们带来的增量。该比较需要两份特征文件，因此在那里进行。

# %% tags=[]
label_col = [c for c in label_frame.columns if c not in {"timestamp", "symbol"}][0]
label_endpoints = label_frame.sort(["symbol", "timestamp"]).with_columns(
    pl.col("timestamp").shift(-1).over("symbol").alias("_label_end")
)
eval_df = eval_features.join(label_endpoints, on=["timestamp", "symbol"], how="inner")
assert eval_df["_label_end"].max() < HOLDOUT_START, (
    "A validation decision resolves its label inside the holdout window"
)
print(
    f"Scored: {len(eval_df):,} rows over {eval_df['timestamp'].n_unique():,} sessions "
    f"against {label_col}; the last outcome resolves {eval_df['_label_end'].max()}"
)

# %% [markdown] tags=[]
# 上方的连接会将每个验证行与标签文件为其记录的收益配对，旁边的检查会落实监督式比较唯一需要遵守的边界：在最后一个验证周期作出的决策，其结果要到一个交易周期后才能确定；该结果必须发生在留出集开始之前。第 2 节暂时搁置的约束就在这里生效——三个拟合只读取价格，不读取标签，因此受观测日期约束；一旦使用标签，其结果确定日期也会形成约束。
#
# 相关性先在每个交易周期的货币对之间计算，每个交易周期得到一个数值，再对这些数值取平均。相邻交易周期的结果窗口有重叠，因此序列存在自相关，常规标准误会偏小；Newey–West 修正会根据重叠程度扩大标准误。该修正按行顺序将数据视为时间顺序，因此序列必须先排序；`cross_sectional_ic_series` 会按日期列排序，所以这里使用它，而不手写循环。
#
# 计算后会出现两类缺失值，二者都必须剔除。可用货币对数量低于最低要求的交易周期会返回**空值**：相关性尚未计算。若某交易周期中所有货币对的该列都相同，则返回**NaN**：没有可排序的差异，相关性未定义。两个美元状态列具有市场级别的数据，因此同一交易周期的所有货币对都取相同值；每个交易周期都属于第二种情况。
#
# 只剔除空值和两类都不剔除一样会造成错误。只要一个 NaN 进入下一单元格，平均值、p 值以及**所有**列的校正后 p 值都会变成 NaN，因为多重检验程序会将整个特征集合一起排序。筛查不会返回任何结果，看起来就像什么也没发现——与真正的负面结果完全相同。

# %% tags=[]
temporal_ic = {}
for feature in temporal_feature_cols:
    ic_series = (
        cross_sectional_ic_series(
            eval_df.select("timestamp", "symbol", feature),
            eval_df.select("timestamp", "symbol", label_col),
            pred_col=feature,
            ret_col=label_col,
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=MIN_PAIRS_PER_DATE,
        )
        .drop_nulls("ic")
        .drop_nans("ic")
    )
    if len(ic_series) >= 20:
        temporal_ic[feature] = compute_ic_hac_stats(
            ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_SESSIONS
        )

# %% [markdown] tags=[]
# 此处同时检验 10 列，因此只看单个 p 值会产生误导：对噪声检验足够多的列时，总会有某一列偶然低于任意固定阈值。Benjamini–Hochberg 方法会根据检验数量进行校正；它控制的是被拒绝假设中预计为假的比例，而非出现任何假阳性的概率。若目的是判断哪些内容值得保留，这正是合适的权衡。
#
# 若使用缩减后的货币对集合运行，所有交易周期的货币对数量都达不到最低要求，因此会得到空表；下方分支会处理这一情况，而不会报错。

# %% tags=[]
feature_names = list(temporal_ic)
if feature_names:
    p_values = [temporal_ic[feature]["p_value"] for feature in feature_names]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)
    eval_summary = pl.DataFrame(
        {
            "feature": feature_names,
            "ic_mean": [temporal_ic[f]["mean_ic"] for f in feature_names],
            "hac_se": [temporal_ic[f]["hac_se"] for f in feature_names],
            "naive_tstat": [temporal_ic[f]["naive_t_stat"] for f in feature_names],
            "hac_tstat": [temporal_ic[f]["t_stat"] for f in feature_names],
            "p_value": p_values,
            "adjusted_p": list(fdr_result["adjusted_p_values"]),
            "significant_fdr05": list(fdr_result["rejected"]),
        }
    ).sort(pl.col("ic_mean").abs(), descending=True)
    n_naive_sig = sum(abs(temporal_ic[f]["naive_t_stat"]) > 1.96 for f in feature_names)
    n_hac_sig = sum(p < 0.05 for p in p_values)
    n_fdr_sig = int(fdr_result["n_rejected"])
    print(
        f"Columns with a computable ranking: {len(feature_names)} of {len(temporal_feature_cols)}"
    )
    print(f"  clearing |t| > 1.96 with no overlap correction: {n_naive_sig}")
    print(f"  clearing p < 0.05 once the overlap is corrected for: {n_hac_sig}")
    print(f"  still clearing 0.05 after adjusting for ten tests: {n_fdr_sig}")
else:
    eval_summary = pl.DataFrame(
        schema={
            "feature": pl.String,
            "ic_mean": pl.Float64,
            "hac_se": pl.Float64,
            "naive_tstat": pl.Float64,
            "hac_tstat": pl.Float64,
            "p_value": pl.Float64,
            "adjusted_p": pl.Float64,
            "significant_fdr05": pl.Boolean,
        }
    )
    n_fdr_sig = 0
    print(f"Ranking omitted: no session reaches {MIN_PAIRS_PER_DATE} pairs in this run.")

# %% [markdown] tags=[]
# 完整筛查结果按列逐行列出，并按绝对值从大到小排序——因此较强的负相关会排在较弱的正相关之前。横向阅读一行，可依次查看平均相关性、对应的校正标准误、未经校正和校正后的 t 统计量，以及同时检验 10 列后仍低于阈值的结果。两个 t 统计量之间的差距表示相邻结果窗口的重叠夸大了多少证据。

# %% tags=[]
eval_summary

# %% [markdown] tags=[]
# <a id="what-this-screen-can-and-cannot-settle"></a>
#
# ### 这项筛查能说明什么，不能说明什么
#
# 图中不会显示 10 列中的两列。美元状态列在同一交易周期对所有货币对取值相同，因此横截面相关性没有可排序的差异；这是市场级变量本身的性质，并非关于它表现的结果。此类特征可用于条件化建模——让模型区别处理平静和动荡的交易周期；检验这一用途需要模型，而非相关性。
#
# 对其余 8 列而言，柱形代表估计值，误差线显示该估计的不确定程度。区间跨越零的列，尚未证明其在这一时期能按该标签对货币对排序。这是对当前测量结果的描述，不构成删除该列的理由：特征集合的联合贡献，以及它在第 8 章特征集合上的增量，会在 `05_evaluation` 中测量。

# %% [markdown] tags=[]
# 只有绝对值最大的估计未通过校正后阈值时，图中才会着金色；因此副标题中的说明与生成该颜色的分支一致，不会描述本次运行未绘制出的图表。

# %% tags=[]
if len(eval_summary):
    plot_summary = eval_summary.sort("ic_mean")
    leader = eval_summary["feature"][0]
    bar_colors = [
        COLORS["positive"]
        if row["significant_fdr05"] and row["ic_mean"] > 0
        else COLORS["negative"]
        if row["significant_fdr05"]
        else COLORS["amber"]
        if row["feature"] == leader
        else COLORS["neutral"]
        for row in plot_summary.to_dicts()
    ]
    leader_significant = bool(eval_summary["significant_fdr05"][0])
    leader_note = (
        f"{leader} is the largest in absolute size and clears the adjusted threshold."
        if leader_significant
        else f"Gold marks {leader}, largest in absolute size; it does not clear the threshold."
    )
    ic_title = (
        "Some columns clear the threshold once ten tests are adjusted for"
        if n_fdr_sig
        else "No column clears the threshold once ten tests are adjusted for"
    ) + (
        f"<br><sup>{len(feature_names)} of {len(temporal_feature_cols)} columns can be"
        " ranked across pairs; the two dollar-regime"
        "<br>columns take one value per session and are not rankable."
        "<br>Whiskers are +/-1.96 overlap-corrected standard errors."
        f"<br>{leader_note}</sup>"
    )

# %% [markdown] tags=[]
# 柱形上不标注数值：上方表格已将每项估计列到小数点后三位，若在图表中重复标注，会与误差线争夺空间。图表补充的是比较信息——哪些列倾向于同一方向，以及各自估计值的不确定区间有多宽。

# %% tags=[]
if len(eval_summary):
    fig = go.Figure(
        go.Bar(
            x=plot_summary["ic_mean"],
            y=plot_summary["feature"],
            orientation="h",
            marker_color=bar_colors,
# 不给出误差区间时，一个宽度是另一柱 3 倍的柱形也会看起来像
# 证据强度是其 3 倍。
            error_x={
                "type": "data",
                "array": (1.96 * plot_summary["hac_se"]).to_list(),
                "color": COLORS["neutral"],
                "thickness": 1.2,
                "width": 4,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
    fig.update_layout(
        title=ic_title,
        xaxis_title="Mean rank correlation with the next session's return",
        yaxis_title="",
        margin={"l": 180, "r": 60, "t": 140},
        height=520,
    )
    show_plotly_with_alt(
        fig,
        "Horizontal bars of the mean rank correlation between each model-derived column "
        "and the next session's return, ordered from the most negative at the bottom to "
        "the most positive at the top, each carrying a whisker of plus and minus 1.96 "
        f"overlap-corrected standard errors. {len(feature_names)} columns are shown. "
        "Every estimate is small against its own whisker, and the whiskers cross the "
        "zero rule the chart draws, so the bars are ordered by size without any of them "
        "standing clear of its own uncertainty.",
    )
else:
    print(f"Chart omitted: no session reaches {MIN_PAIRS_PER_DATE} pairs.")

# %% [markdown] tags=[]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 产物包含什么，以及它应当交付什么
#
# 对本阶段刚写出的文件有两个问题。第一个是各列包含什么：空值、零值、分布主体到尾部的距离，以及是否存在常量列。若某项指标越过阈值，需要给出解释，但仅凭这一点无法得出结论。
#
# 第二个问题无法通过空值计数回答，而且在本阶段比第 03 阶段更重要。**拟合类特征只有在明确模型估计窗口后才有定义**，因此该产物*预期*会比用于估计它的面板更短；而在预期有缺失的情况下，缺失数量反而更容易被忽略。因此，覆盖率以标签声明的键集为参照，这与第 03 阶段使用的标准相同。这样可以并排查看两个缺口，并区分本阶段新增的部分与继承的部分。
#
# 本阶段允许缺失的是每个货币对历史开头的预热区间。下方预算取此处所有模型声明的最长预热期，并从估计计划中读取，而不手动填写；因为若某个数值早于最慢模型所需窗口就已出现，那便不是任何模型计算出的数值。其他情况——货币对自身历史跨度内缺少键，或某个键晚于该货币对最后一个已拟合值——要么继承自第 03 阶段的载体窗口，要么属于本阶段的问题；下方检查会指出具体是哪一种。

# %% tags=[]
BURNIN_BUDGET = max(KALMAN_BURNIN, HMM_BURNIN, ARIMA_BURNIN)
print(
    f"burn-in budget {BURNIN_BUDGET} sessions = the longest of the state-space, regime and ARIMA burn-ins"
)

report = quality_report(
    temporal_df,
    name="model-based features",
    key_columns=ARTIFACT_KEY,
    expected=label_universe(CASE_DIR, keys=ARTIFACT_KEY),
    keys=ARTIFACT_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the longest of the state-space, regime and ARIMA burn-ins")
    },
)
render_quality_report(report)

# %% [markdown] tags=[]
# 预热期声明只覆盖每个货币对历史开头，除此之外的缺失都要与第 03 阶段实际提供的数据对照。拟合需要有足够的行用于估计；若某键对应的窗口行数少于预热期所需数量，无论本阶段如何处理都无法在此生成数值。若窗口行数充足却仍没有值，则问题属于本阶段。

# %% tags=[]
ENTITY_COLS = "symbol" if isinstance("symbol", list) else ["symbol"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=ARTIFACT_KEY)
sessions = (
    label_universe(CASE_DIR, keys=ARTIFACT_KEY)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# `quality_report` 只在确有缺失键需要分类时才添加 `missing_*` 键，
# 因此缺少这些键表示“没有缺失”，而不是出错。
classified = report.get("missing_classified")
outside = (
    classified.filter(pl.col("where") != "leading").join(sessions, on="timestamp")
    if classified is not None
    else pl.DataFrame()
)
if outside.height:
    depth = (
        outside.join(supply, on=ENTITY_COLS, suffix="_src")
        .filter(pl.col("i_src").is_between(pl.col("i") - BURNIN_BUDGET, pl.col("i") - 1))
        .group_by([*ENTITY_COLS, "i"])
        .len()
    )
    starved = outside.join(
        depth.filter(pl.col("len") >= BURNIN_BUDGET), on=[*ENTITY_COLS, "i"], how="anti"
    )
    print(
        f"outside the burn-in: {outside.height:,} missing keys, of which {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {BURNIN_BUDGET} rows a fit "
        "reads behind them"
    )
else:
    print("outside the burn-in: nothing missing")

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 读者将这些方法应用于自身数据时，可以按以下顺序进行：
#
# 1. **在拟合前声明估计计划**。模型首次估计前使用多少历史数据，以及多久刷新一次，都是特征含义的一部分。将这些设置放在特征窗口旁边声明，后续读者就不必从循环代码中重新推导。
# 2. **每次估计只用于之后的数据**。交叉验证折本身不会保证这一点：每折拟合一次，再从该折训练窗口起点向前过滤，会让每个训练行都带有使用其未来估计的参数；验证行则只带有使用其过去数据估计的参数。模型会在列的一个版本上拟合、在另一个版本上评分，而且不会触发错误。
# 3. **采用向前推断，而非更准确的答案**。每个序列模型库都可以根据完整序列给出对过去交易周期的判断。该答案更精确，但决策当时不可能获得。
# 4. **通过截断进行检查**。删除序列尾部，重新运行，并比较剩余数值。除此之外，没有方法能够区分前向计算和后向计算；二者产生的列形状相同。
# 5. **在信任摘要前确保拟合可复现**。若数值计算拆分到多个线程中，仅固定随机种子还不够。
#
# **已知局限**
#
# - 每次估计会固定到下一次重新拟合，因此区块内发生结构变化时，读取它的仍是变化前估计出的参数。此处状态空间和状态模型每季度重新拟合，收益模型每月重新拟合；变化最多要经过相应间隔，才会被后续估计纳入。
# - 预热区间没有任何数值。它位于最早验证窗口数年前，因此不会影响此处的筛查；但若下游模型从面板起点开始训练，就会在这些周期上使用填充值，而非实测值。第 4 节会打印具体周期数。
# - 留出集期间的参数被冻结在最后一次留出集前估计值上，因此留出集由一个可能已经滞后两年的模型读取。这是不在留出集上估计参数所付出的代价，也是有意的选择。
# - 美元状态模型只在一个市场级序列上拟合，因此每个交易周期的两个状态列对所有货币对取值相同，无法用于横截面排序。
# - `kalman_smoothness` 是状态空间模型为自身水平估计提供的不确定性的倒数。在线性高斯模型中，这个量仅由噪声参数和交易周期索引递推决定，不读取价格。因此在每个区块内，该列按各货币对自身拟合的噪声水平排序，而非按评分区间内发生的情况排序。
# - 所有货币对和每次估计都固定使用收益模型阶数 $(1,0,1)$，而不是为每个货币对单独选择，因此其误差衡量的是相对于这一假定动态的意外程度。
# - 第 11 节逐列测量特征表现。特征集合的联合贡献，以及它相对于第 8 章特征的增量，由 `05_evaluation` 测量。

# %% [markdown] tags=["results"]
# **产物包含的内容，以及验证筛查从中发现了什么。**

# %% tags=[]
print(f"Feature columns written:  {len(temporal_feature_cols)}")
print(f"Rows written:             {len(temporal_df):,} on (timestamp, symbol)")
for row in schedule_summary:
    print(
        f"  {row['model']:<14} {row['estimates']:>3} estimates, burn-in "
        f"{row['burnin']}, refit every {row['refit_every']}, first value {row['first_value']}"
    )
if len(eval_summary):
    top_result = eval_summary.row(0, named=True)
    print(f"Columns rankable across pairs:            {len(feature_names)}")
    print(f"Clearing the adjusted 5% threshold:       {n_fdr_sig}")
    print(
        f"Largest in absolute size:                 {top_result['feature']} "
        f"({top_result['ic_mean']:+.4f}, t {top_result['hac_tstat']:+.2f})"
    )
else:
    print(
        f"Ranking omitted: a per-session rank correlation needs {MIN_PAIRS_PER_DATE} "
        "pairs on a session and no session in this run reaches that."
    )

# %% [markdown] tags=[]
# **下一步**：[`05_evaluation.py`](05_evaluation.ipynb) 会将该产物与第 8 章的金融特征一并读取，并测量两组特征的联合贡献。
