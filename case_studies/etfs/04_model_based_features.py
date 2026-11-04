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
# <a id="etfs-model-based-features"></a>
#
# # ETF：基于模型的特征
#
# `03_financial_features` 构建的特征是对历史 K 线进行算术计算：无论由谁计算，21 日收益都是同一函数作用于相同的 22 个价格。此处构建的特征则不同。每一项都来自统计模型，而模型参数本身也由 K 线估计，因此模型拟合所用的历史区间也会成为特征“知道”的信息的一部分。本 Notebook 拟合三个此类模型，并写出其推断结果。
#
# - 在美国大盘股市场上拟合**隐马尔可夫模型**，推断每个交易时段属于平静状态还是压力状态。
# - 对十个参考 ETF 价格序列进行**分数差分**，在去除足够趋势、使统计特性稳定的同时，保留一部分长期记忆。
# - 为每只 ETF 拟合一个 **GARCH(1,1)** 波动率模型，根据资产此前的价格变动推断各交易时段的波动率。
#
# 每个模型都按**重新拟合计划**估计，而非每个交叉验证折只拟合一次：先经过预热期，再使用截至该时点的全部数据拟合，为后续交易时段生成特征，直到下一次重新拟合；如此持续到历史末尾。因此输出为每只 ETF、每个交易时段一个值，后续 Notebook 无论从哪个交叉验证折读取，该值都相同。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 解释为何基于拟合模型计算的特征，即便其公式只回看历史，仍可能读取未来信息，并指出这种情况发生的两个途径。
# - 按重新拟合计划估计模型，使每个输出值所使用的参数都仅根据该值之前的观测拟合。
# - 说明预热期的代价：历史开头尚未完成拟合、因而无法输出特征的交易时段；并学习如何报告而非隐藏这些时段。
# - 让隐马尔可夫模型沿序列向前运行，使其对某个交易时段所报告的状态只依赖该时段及此前数据，而非整段序列。
# - 对价格序列进行分数差分，并通过统计检验判断结果是否足够稳定、可用作模型输入。
# - 在留出边界冻结模型参数，使留出集内的特征值使用留出集数据计算，但系数完全由留出集之前的数据估计。
# - 检查删除较晚观测后，特征值是否保持不变；这是以上所有设计希望实现的性质。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 9 章，主题包括分数差分、波动率模型和市场状态特征。第 9 章提出了本阶段要满足的要求：估计只能使用决策时点可用的信息，必须在滚动前推协议内重新拟合，并与其生成的特征一同进行版本管理。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - [`02_labels`](02_labels.ipynb) 写出前向收益文件。本 Notebook 会在末尾读取主标签，以衡量构建的特征能否对任何内容进行排序。
# - [`03_financial_features`](03_financial_features.ipynb) 写出算术特征。第 11 章会将该表与本 Notebook 写出的表连接；二者互不读取对方的输出。

# %%
"""ETF：通过滚动前推 HMM、分数差分和 GARCH 构造基于模型的特征。"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from arch import arch_model
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr, robust_ic
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.engineer.features.fdiff import ffdiff
from statsmodels.tsa.stattools import adfuller

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    MissingExpectation,
    explain_column_gaps,
    label_universe,
    quality_report,
    render_column_gaps,
    render_quality_report,
)
from case_studies.utils.cv_window import (
    configured_labels,
    modeling_fold_boundaries,
)
from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_restarts,
    garch11_conditional_volatility,
    refit_boundaries,
    sort_states_by_variance,
    walk_forward_feature,
    write_model_based,
)
from data import load_etfs
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.modeling import resolve_label_buffer, resolve_label_horizon
from utils.paths import REPO_ROOT, display_path, get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 生产默认值。Papermill 会在缩减版持续集成运行中覆盖这些值。
CASE_STUDY_ID = "etfs"
SEED = 42
MAX_SYMBOLS = 0
# 估计计划保存在 `config/setup.yaml` 中，因为估计窗口是拟合特征定义的一部分。此处的 0 表示“使用配置中声明的值”，生产运行也会如此处理；缩减版运行会覆盖其中某个值，而不会修改案例研究配置。下方单元会打印最终采用的数值。
HMM_RESTARTS = 0
HMM_BURNIN = 0
HMM_REFIT_EVERY = 0
GARCH_BURNIN = 0
GARCH_REFIT_EVERY = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下方涉及估计窗口、边界或预测周期的设置都从案例研究的 `setup.yaml` 读取，而非在此手动填写，因此修改配置就会相应改变本 Notebook 的计算内容。

# %%
set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_HORIZON_DAYS = int(str(LABEL_HORIZON).rstrip("Dd"))

# HMM 除收益外还读取已实现波动率序列。它采用案例研究为波动率声明的最短窗口，因此市场状态模型与第 03 阶段的波动率特征描述相同长度的市场历史。
VOL_WINDOW = min(SETUP["features"]["windows"]["volatility"])

# 这是策略持有过的最大组合规模。若横截面标的数少于该值，秩相关就不能衡量策略实际能够执行的排序，因此这些交易时段会从末尾的评估中剔除。
MIN_CROSS_SECTION = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])

# 系数序列的序列相关校正会使用截至标签周期的滞后，因此序列长度必须达到该周期的数倍，校正结果才有意义。
MIN_IC_SESSIONS = 3 * LABEL_HORIZON_DAYS

_SCHEDULE = SETUP["model_based"]
STATE_COUNT = int(_SCHEDULE["hmm"]["n_states"])
N_RESTARTS = int(HMM_RESTARTS or _SCHEDULE["hmm"]["n_restarts"])
HMM_BURNIN_SESSIONS = int(HMM_BURNIN or _SCHEDULE["hmm"]["burnin"])
HMM_REFIT_SESSIONS = int(HMM_REFIT_EVERY or _SCHEDULE["hmm"]["refit_every"])
GARCH_BURNIN_SESSIONS = int(GARCH_BURNIN or _SCHEDULE["garch"]["burnin"])
GARCH_REFIT_SESSIONS = int(GARCH_REFIT_EVERY or _SCHEDULE["garch"]["refit_every"])

EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = str(EVAL_CONFIG["holdout_start"])
HOLDOUT_END = str(EVAL_CONFIG["holdout_end"])

print(
    f"Target: {PRIMARY_LABEL}, a return realized {LABEL_HORIZON_DAYS} trading sessions after the "
    "session it is attached to."
)
print(
    f"Regime model reads {VOL_WINDOW}-session realized volatility, the shortest volatility "
    "window this case study declares."
)
print(
    f"Sessions before {HOLDOUT_START} are available for development; {HOLDOUT_START} to "
    f"{HOLDOUT_END} is the holdout and is read once, in the final notebook of the case study."
)
print(
    f"A validation session needs at least {MIN_CROSS_SECTION} ETFs quoting to be scored - the "
    f"largest basket the strategy holds - and at least {MIN_IC_SESSIONS} such sessions before "
    "the coefficient across them is corrected for serial dependence."
)
print(
    f"Regime model: {HMM_BURNIN_SESSIONS} sessions of burn-in, then refitted every "
    f"{HMM_REFIT_SESSIONS} from {N_RESTARTS} starting points, on the market series."
)
print(
    f"Volatility model: {GARCH_BURNIN_SESSIONS} sessions of burn-in per ETF, then refitted "
    f"every {GARCH_REFIT_SESSIONS}."
)

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 基于拟合模型的特征为何不同
#
# 金融特征是历史 K 线的函数。周二计算 21 个交易时段收益，之后得到的数值也与周二相同，因为其计算只回看历史，不会前看未来。
#
# 基于模型的特征是由 K 线估计出的*参数*的函数，因此未来可能通过另一条途径进入表面上只回看历史的特征值。这里必须同时满足两项条件，而非仅满足一项：
#
# **参数必须仅根据其生成值之前的数据估计。** 若使用完整历史一次性拟合波动率模型，模型系数就已经读取了样本中的每次崩盘。再将其应用于 2008 年时，得到的 2008 年波动率就会部分包含对 2020 年的记忆。公式本身没有前看；前看的是系数。
#
# 在交叉验证折内拟合并不能解决问题；本 Notebook 过去就犯过这个错误。折模型会在该折的整个训练窗口上估计，然后**从同一个窗口的起点开始**向前运行。因此，靠近训练窗口开头的行会使用由其未来数年数据估计出的参数，而每个验证行使用的参数却只由其过去数据估计。于是模型在一种列取值上拟合，却在另一种列取值上评分。整个过程不会报错：同一折内的行彼此一致，而产物也没有记录任何估计窗口。
#
# 解决办法是制定**重新拟合计划**。先经历预热期，使用截至该时点的所有数据拟合模型；随后用这些参数为之后的交易时段生成特征，直到下一次重新拟合；再使用截至*该时点*的全部数据拟合，并继续前进。无论处于历史中的哪个位置，都不会使用某个观测来估计描述该观测的参数。这样会带来两项代价，下文都会说明：预热期没有任何特征值；随着序列推进，参数会发生变化，D 节将对其进行测量。
#
# **推断也必须来自过去。** 这一点更容易被忽略，因为即使拟合方式正确，仍可能发生前看。固定参数后，大多数这类模型可用两种方式遍历序列。*过滤*过程对每个交易时段只使用该时段及此前的数据作出推断；*平滑*过程则使用整个序列，因此模型看到 2020 年后会修订对 2008 年的判断。这两者都是合理统计量，而且平滑结果通常更准确地描述已发生的情况。但站在 2008 年的人只能得到过滤结果，因此只有过滤结果可以用作特征。
#
# 这两条前看途径都可归结为一个可检验的性质，E 节会直接检验而非仅作描述：**删除某个交易时段之后的观测，不得改变该时段的特征值。**

# %% [markdown]
# <a id="the-data-these-models-run-on"></a>
#
# ### 这些模型使用的数据
#
# 拟合任何模型前，先查看数据面板。该标的范围包含 100 只交易所交易基金，覆盖多元化投资者可通过 ETF 投资的资产类别；定义该范围的下载配置将它们分为九类。下表列出了这些类别及磁盘上实际拥有的历史数据。
#
# 其中两项特征会影响下文的处理。该面板是**非平衡面板**：其中数只基金在样本开始后才上市，因此随着历史推进，每个交易时段有报价的标的数量会增加。每只基金也必须用自身历史支付波动率模型的预热成本，因此较晚上市的基金在上市后的前两年没有条件波动率。此外，各类别的规模**并不相同**：由于超过一半的标的是各类股票基金，对这一标的范围进行横截面排序会被股票类基金主导。

# %%
prices = load_etfs()

_universe_cfg = yaml.safe_load(
    (REPO_ROOT / "data" / "etfs" / "market" / "config.yaml").read_text()
)["etfs"]["tickers"]
category_of = {sym: name for name, block in _universe_cfg.items() for sym in block["symbols"]}

universe = (
    prices.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_session"),
        pl.col("timestamp").max().alias("last_session"),
        pl.len().alias("sessions"),
    )
    .with_columns(category=pl.col("symbol").replace_strict(category_of, default="uncategorised"))
)
assert not universe.filter(pl.col("category") == "uncategorised").height, (
    "an ETF in the price panel is missing from the universe configuration"
)

display(
    universe.group_by("category")
    .agg(
        pl.len().alias("ETFs"),
        pl.col("first_session").min().alias("earliest start"),
        pl.col("first_session").max().alias("latest start"),
        pl.col("sessions").min().alias("shortest history"),
    )
    .sort("ETFs", descending=True)
)

sessions_per_date = prices.group_by("timestamp").agg(pl.len().alias("n_quoting")).sort("timestamp")
print(
    f"{universe.height} ETFs, {prices.height:,} rows, "
    f"{prices['timestamp'].n_unique():,} sessions from {prices['timestamp'].min()} to "
    f"{prices['timestamp'].max()}."
)
print(
    f"Quoting on the first session: {sessions_per_date['n_quoting'][0]}. "
    f"On the last: {sessions_per_date['n_quoting'][-1]}."
)
print(
    f"ETFs with fewer than {GARCH_BURNIN_SESSIONS} sessions in the whole panel, which can "
    "therefore carry no conditional volatility at all: "
    f"{universe.filter(pl.col('sessions') <= GARCH_BURNIN_SESSIONS).height}."
)

# %% [markdown]
# <a id="b-what-the-schedule-has-to-respect"></a>
#
# ## B. 计划必须遵守的边界
#
# 重新拟合计划取代交叉验证折，成为限定估计的机制；它只需遵守两个边界。
#
# 第一个边界是**留出集**。若使用留出时段重新估计系数，无论周围的递推看起来多有因果性，该参数仍然是根据留出集估计的。因此，越过留出边界后，每条序列都会停止重新拟合，并继续使用留出集开始前最后一次估计的参数。留出集仍会生成特征值——否则最终 Notebook 就没有特征可评分——这些特征由留出收益和留出前的参数计算。下方通过 `freeze_after` 参数实现这一点。
#
# 第二个边界是**预热期**。历史开头的一些交易时段用于获得首次估计，在此期间没有特征值。市场级状态模型只在面板开头支付一次预热期；按 ETF 拟合的波动率模型则由每只基金从自身历史中支付，因此 2018 年上市的基金直到 2020 年才会有条件波动率。折窗口之后的单元会测量前者的影响，输出表会测量后者的影响。
#
# 此处仍需解析交叉验证折，但不再用它们决定每行使用哪组参数。折用于限定 Notebook 末尾评估可读取的交易时段，也用于计算预热期影响。

# %%
labels = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")

cv_splits = generate_cv_splits(
    labels,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=LABEL_HORIZON,
    date_col="timestamp",
)

session_index = prices.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()


def sessions_between(start, end) -> int:
    """半开区间 [start, end) 内的交易时段数量。"""
    lo, hi = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    return sum(1 for d in session_index if lo <= d < hi)


for f in cv_splits:
    assert pd.Timestamp(f["train_start"]) < pd.Timestamp(f["train_end"]), f"fold {f['fold']}"
    assert pd.Timestamp(f["train_end"]) <= pd.Timestamp(f["val_start"]), f"fold {f['fold']}"
    assert pd.Timestamp(f["val_start"]) < pd.Timestamp(f["val_end"]), f"fold {f['fold']}"
    resolves = sessions_between(f["val_end"], HOLDOUT_START)
    assert resolves >= LABEL_HORIZON_DAYS, (
        f"fold {f['fold']} validation ends {resolves} sessions before the holdout, fewer than "
        f"the {LABEL_HORIZON_DAYS} the label needs to resolve"
    )

purges = {sessions_between(f["train_end"], f["val_start"]) for f in cv_splits}
print(f"{len(cv_splits)} folds. Purge gap between training and validation: {sorted(purges)}")
print(
    f"Earliest training session any configured label asks for: "
    f"{min(pd.Timestamp(f['train_start']).date() for f in cv_splits)}."
)
print(
    f"Last validation session {max(f['val_end'] for f in cv_splits)}, and its return resolves "
    f"{min(sessions_between(f['val_end'], HOLDOUT_START) for f in cv_splits)} sessions before "
    f"the holdout opens."
)

# %% [markdown]
# <a id="what-the-burn-in-costs-the-earliest-folds"></a>
#
# ### 预热期对最早几折的影响
#
# 市场状态特征和差分价格特征各自只有一个序列，因此只在价格历史开头支付一次预热期。预热期与交叉验证折的相对位置并非可自由选择：这些折以十年训练窗口逐年向前滚动，最早一折从面板第二个交易时段开始，因此其前面没有空间容纳任何预热期。
#
# 这会产生两种不同情况，但只有一种是缺陷。**验证**时段若没有特征值，评估流程会将特征均值静默填入该列，因此这种情况必须不可能发生——实际上也确实不可能，因为最早的验证窗口在样本开始约七年后才开启。**训练**时段缺少特征值，则是预热期本身的影响，表现为最早几折左端可用行较少；这是预热期的代价，应予报告而非用断言掩盖。下方按折打印相应数量。
#
# 波动率模型不适用上述任一结论，也不可能适用：其预热期按 ETF 分别计算，而在某折窗口内才上市的基金不可能更早完成预热。该预热成本会在 E 节与写出的表格进行核对。

# %%
market_sessions = (
    prices.filter(pl.col("symbol") == "SPY").select("timestamp").unique().sort("timestamp")
)
_burnin_ends = market_sessions["timestamp"][
    min(HMM_BURNIN_SESSIONS + VOL_WINDOW, market_sessions.height - 1)
]
_label_splits = [
    (label, split)
    for label in configured_labels(CASE_STUDY_ID)
    for split in (modeling_fold_boundaries(CASE_STUDY_ID, label) or [])
]
_earliest_val = min(pd.Timestamp(split["val_start"]).date() for _, split in _label_splits)
assert _burnin_ends < _earliest_val, (
    f"the regime model's burn-in runs to {_burnin_ends}, into the validation window opening "
    f"{_earliest_val}, where a missing feature would be scored as the feature's mean"
)
print(
    f"Regime burn-in ends {_burnin_ends}, "
    f"{sessions_between(_burnin_ends, _earliest_val):,} sessions before the earliest validation "
    f"session {_earliest_val} any configured label is scored on."
)
display(
    pl.DataFrame(
        [
            {
                "fold": f["fold"],
                "train_start": pd.Timestamp(f["train_start"]).date(),
                "training sessions": sessions_between(f["train_start"], f["train_end"]),
                "inside the burn-in": sessions_between(f["train_start"], _burnin_ends),
            }
            for f in cv_splits
        ]
    )
)

# %% [markdown]
# 这里展示各折，供参考：后续 Notebook 据此选择数据行，本 Notebook 末尾的评估也只允许读取这些窗口。

# %%
display(
    pl.DataFrame(
        [
            {
                "fold": str(f["fold"]),
                "train_start": str(pd.Timestamp(f["train_start"]).date()),
                "train_end": str(pd.Timestamp(f["train_end"]).date()),
                "val_start": str(pd.Timestamp(f["val_start"]).date()),
                "val_end": str(pd.Timestamp(f["val_end"]).date()),
            }
            for f in cv_splits
        ]
    )
)

# %% [markdown]
# <a id="c-one-section-per-model"></a>
#
# ## C. 每个模型各设一节
#
# 本例拟合三个模型，下方每一节都会按相同顺序回答三个问题：模型推断什么、参数按什么计划估计，以及如何避免推断读取未来信息。

# %% [markdown]
# <a id="c1-regime-states-from-a-hidden-markov-model"></a>
#
# ### C.1 使用隐马尔可夫模型推断市场状态
#
# **隐马尔可夫模型**假设序列由少数不可观测状态生成；某交易时段的状态只依赖前一时段的状态，并且每个状态会从自身分布产生观测值。拟合模型即估计各状态分布和状态之间转换的概率；使用模型时，则对每个交易时段计算其属于各状态的可能性。
#
# 此处使用两个状态，每个交易时段的观测由两项组成：该时段的对数收益，以及近期已实现波动率。使用两个状态是建模选择，而非拟合结果——模型不负责判断有多少种市场状态，只负责将市场划分为平静状态和压力状态，并给出每天更可能属于哪一种。
#
# 模型在大盘层面拟合，而非为每只 ETF 单独拟合。从此意义上说，市场状态是整个市场的属性，而非单只基金的属性；拟合一百个单独模型只会得到一百个带噪声、用于估计同一事物的结果。此外，只有当各 ETF 上“压力状态”的定义完全相同时，才能进行横截面比较。因此，每个交易时段的所有 ETF 都继承相同的市场状态概率；这也意味着，该特征只能与跨资产变化的其他特征交互后，才能帮助模型。

# %%
market = (
    prices.filter(pl.col("symbol") == "SPY")
    .sort("timestamp")
    .with_columns(
        log_ret=(pl.col("close").log().diff() * 100),
        realized_vol=(
            pl.col("close").log().diff().rolling_std(window_size=VOL_WINDOW) * 100 * np.sqrt(252)
        ),
    )
    .drop_nulls()
)
MARKET_COLS = ["log_ret", "realized_vol"]
MARKET_X = market.select(MARKET_COLS).to_numpy()

# 超过此索引后不得重新估计参数：它等于留出集之前的观测数量，因此最后一次拟合读取行 0 至 HMM_FREEZE_AFTER-1，且这些行都早于留出集。
HMM_FREEZE_AFTER = int(
    market.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date)).height
)

print(
    f"Market proxy: SPY, {market.height:,} sessions from {market['timestamp'].min()} to "
    f"{market['timestamp'].max()}."
)
print(
    f"{HMM_FREEZE_AFTER:,} of them precede the holdout, so the last re-estimation is on those "
    f"and the remaining {market.height - HMM_FREEZE_AFTER:,} are filtered through frozen "
    "parameters."
)

# %% [markdown]
# <a id="fitting-the-model-and-keeping-the-states-comparable"></a>
#
# ### 拟合模型，并确保状态之间可比较
#
# 该模型有四个实际问题。其中三个由案例研究共用的 `case_studies/utils/temporal.py` 辅助函数处理，第四个就是重新拟合计划本身。
#
# 第一个问题是，拟合属于局部搜索。算法会不断改进初始猜测，直到无法继续改进；最终停在哪里取决于起点，因此较差的初始值会产生较差的数据描述。`fit_hmm_kmeans_init` 根据观测值的 k-means 聚类初始化各状态分布，让数据本身提供初始猜测；`fit_hmm_restarts` 则从多个起点重复拟合，并保留似然最高的结果。以前这段循环写在本 Notebook 中；`crypto_perps_funding` 和 `fx_pairs` 也各自编写了一套，因此现在将其放入共享模块，本 Notebook 只声明起点数量。多次重启值得付出计算成本：在本面板上，第一次重新拟合区块的 10 次重启产生 10 个不同的对数似然，跨度为 2.31 nats，说明 k-means 初始值不会让每个随机种子都落在同一结果上。
#
# 第二个问题是，模型返回的状态顺序是任意的。算法没有规定两个状态中哪个是状态 0，因此同一个拟合状态可能在一次重新拟合中是状态 0，下一次却变成状态 1；以其中一个状态命名的特征就会在序列的不同区间表示不同内容。`sort_states_by_variance` 根据各状态观测的离散程度固定状态顺序，使状态 0 始终表示平静状态，状态 1 始终表示压力状态。排序必须在拟合该模型的区块内执行，只有在那里才能保证一致。
#
# 第三个问题是，设定随机种子并不等于拟合结果可复现。k-means 及其后续期望最大化步骤都会并行汇总观测值；浮点加法不满足结合律，因此总和会受到线程间任务分配方式影响。在本数据上，这会改变拟合参数的末尾几位，进而使输出概率变化约 $10^{-11}$——在任何打印表格中都不可见，却足以改变保存文件的内容摘要，使相同代码的两次运行无法证明产物相同。`fit_hmm_kmeans_init` 会在拟合期间将线程池固定为单线程，这样无论机器上其他任务如何运行，拟合结果都能精确复现。
#
# 第四个问题正是 A 节所述的时间约定。`walk_forward_feature` 按声明的计划重新拟合，并将截至负责生成的区块末尾的序列前缀传给每个拟合模型；随后 `filtered_state_probs` 沿该前缀向前运行，因此某交易时段的概率只以该时段及之前的数据为条件。库自带的便捷方法会返回平滑概率，条件是整个窗口，包括尚未发生的交易时段；其 `predict` 也一样，它会返回最可能的状态*序列*，因此每个交易时段的状态判断会部分依据其后的数据。这两种结果都不能用作特征。

# %%
STRESS_THRESHOLD = 0.5  # 只有两个状态时，后验概率最多只能让其中一个超过二分之一。
hmm_fits: list[dict] = []


def fit_regime_model(X_train: np.ndarray):
    """在一个区块的训练前缀上拟合状态模型，并保留 N 次重启中似然最佳的结果。"""
    best = fit_hmm_restarts(
        X_train,
        n_states=STATE_COUNT,
        random_state=0,
        n_restarts=N_RESTARTS,
    ).model
    order = sort_states_by_variance(best)
    calm, stress = int(order[0]), int(order[1])
    hmm_fits.append(
        {
            "fit_end": int(len(X_train)),
            "mean_ret_stress": float(best.means_[stress, 0]),
            "mean_vol_stress": float(best.means_[stress, 1]),
            "mean_vol_calm": float(best.means_[calm, 1]),
            "persist_stress": float(best.transmat_[stress, stress]),
            "persist_calm": float(best.transmat_[calm, calm]),
        }
    )
    return best


def apply_regime_model(model, X_prefix: np.ndarray) -> np.ndarray:
    """计算前缀内各行属于压力状态的过滤概率，每个输入行对应一个结果。"""
    order = sort_states_by_variance(model)
    return filtered_state_probs(model, X_prefix)[:, order[1]]


# %% [markdown]
# 遍历过程输出的是市场状态概率，另外两项状态特征则在输出的完整序列上计算，而非分区块计算，因为它们都是滚动统计量：状态转换幅度是与上一交易时段相比的变化，状态持续时间则统计当前状态已持续多久。若按区块分别计算，两项统计都会在每个重新拟合边界处重置；这正是按折设计在每个折边界处存在的缺陷。两项特征都只读取当前时段之前的数据。


# %%
def regime_derived(prob_stress: np.ndarray) -> dict[str, np.ndarray]:
    """计算单个序列中的状态转换幅度和当前状态持续时长的对数。"""
    valid = ~np.isnan(prob_stress)
    # 下方两项统计都读取前一个已输出的交易时段，因此序列中间若有缺口，就会直接跨过缺口，而非将其视为中断：状态持续长度会跨越模型未作判断的时段继续累积。除非拟合未收敛，否则遍历只会在预热前缀留下空值；因此此处是针对该异常情况的保护，而非预期路径。
    if valid.any() and not valid[np.argmax(valid) :].all():
        raise ValueError(
            "the regime probability has a gap after its burn-in, so a block did not converge; "
            "the running statistics below would read across it"
        )
    transition = np.full(len(prob_stress), np.nan)
    duration = np.full(len(prob_stress), np.nan)
    p = prob_stress[valid]
    if p.size:
        transition[valid] = np.abs(np.diff(p, prepend=p[0]))
        in_stress = (p >= STRESS_THRESHOLD).astype(int)
        run = np.empty(len(in_stress))
        counter = 0
        for i in range(len(in_stress)):
            counter = 1 if i == 0 or in_stress[i] != in_stress[i - 1] else counter + 1
            run[i] = counter
        duration[valid] = np.log1p(run)
    return {"regime_transition": transition, "regime_log_duration": duration}


# %%
regime_prob = walk_forward_feature(
    MARKET_X,
    timestamps=market["timestamp"],
    burnin=HMM_BURNIN_SESSIONS,
    refit_every=HMM_REFIT_SESSIONS,
    fit=fit_regime_model,
    apply=apply_regime_model,
    n_features=1,
    freeze_after=HMM_FREEZE_AFTER,
    on_fit_error="skip",
)[:, 0]

REGIME_COLS = ["regime_prob_stress", "regime_transition", "regime_log_duration"]
# `walk_forward_feature` 会用 `nan` 标记未输出特征值的交易时段；Polars 会将其保留为浮点值，而非空值。若不转换，整个预热期都会被视为有值：`is_not_null` 会通过，覆盖率表会报告整列完整，而且防止写出全空特征的检查也不会触发。空值才是产物表示“无值”的形式，因此在此处完成转换，而不推迟到下游。
hmm_features = pl.DataFrame(
    {
        "timestamp": market["timestamp"],
        "regime_prob_stress": regime_prob,
        **regime_derived(regime_prob),
    }
).with_columns([pl.col(c).fill_nan(None) for c in REGIME_COLS])
hmm_fit_df = (
    pl.DataFrame(hmm_fits)
    .with_columns(
        fit_end_session=pl.Series([market["timestamp"][r["fit_end"] - 1] for r in hmm_fits])
    )
    .sort("fit_end")
)
_n_blocks = len(refit_boundaries(len(MARKET_X), HMM_BURNIN_SESSIONS, HMM_REFIT_SESSIONS))
print(
    f"Regime model: {hmm_fit_df.height} estimations over {_n_blocks} blocks, "
    f"{int((~np.isnan(regime_prob)).sum()):,} of {len(regime_prob):,} sessions carrying a value."
)
print(
    f"First value {hmm_features.filter(pl.col('regime_prob_stress').is_not_null())['timestamp'][0]}"
    f", last re-estimation on {hmm_fit_df['fit_end_session'][-1]}."
)

# %% [markdown]
# 这里通过断言验证两项性质，而非只作描述。任何参数都不能使用留出集内的交易时段估计，这是冻结边界；每个输出值都必须来自一个拟合窗口在其首个覆盖交易时段之前结束的区块，这是重新拟合计划。

# %%
assert hmm_fit_df["fit_end"].max() <= HMM_FREEZE_AFTER, (
    f"a regime model was estimated from {hmm_fit_df['fit_end'].max()} sessions, past the "
    f"{HMM_FREEZE_AFTER} that precede the holdout"
)
for fit_end, emit_end in refit_boundaries(len(MARKET_X), HMM_BURNIN_SESSIONS, HMM_REFIT_SESSIONS):
    last_fitted = market["timestamp"][fit_end - 1]
    first_emitted = market["timestamp"][fit_end]
    assert last_fitted < first_emitted, (
        f"a block fitted through {last_fitted} emits from {first_emitted}"
    )
    assert emit_end <= len(MARKET_X)
assert np.isnan(regime_prob[:HMM_BURNIN_SESSIONS]).all(), (
    "the burn-in prefix carries a value, so something was emitted before anything was fitted"
)
print(
    f"Every regime estimate ended before the first session it speaks for, and the "
    f"{HMM_BURNIN_SESSIONS:,} burn-in sessions carry no value."
)

# %% [markdown]
# <a id="what-the-model-inferred-on-validation-sessions"></a>
#
# ### 模型在验证时段中的推断结果
#
# 阴影区域表示各折验证时段中压力状态的过滤概率——与保存的特征值相同，但仅限于 Notebook 末尾评估允许读取的交易时段。所有阴影区域都由此前估计的参数生成。
#
# 图中不绘制留出集。其特征与其他时段一样会被计算并保存，但现在查看这些特征正是留出集被保留不用的原因；末尾评估也出于相同理由将其排除。
#
# 色带标出压力状态概率超过二分之一的区间。该阈值仅用于辅助阅读图形；输出特征本身是概率值，下游不会将其与某个截断值比较。


# %%
def in_validation_windows(column: str = "timestamp") -> pl.Expr:
    """若交易时段位于任一交叉验证折的验证窗口内，则返回 True。"""
    predicate = pl.lit(False)
    for f in cv_splits:
        predicate = predicate | (
            (pl.col(column) >= pl.lit(f["val_start"]).cast(pl.Date))
            & (pl.col(column) <= pl.lit(f["val_end"]).cast(pl.Date))
        )
    return predicate


val_regimes = (
    hmm_features.filter(in_validation_windows())
    .drop_nulls(subset=["regime_prob_stress"])
    .sort("timestamp")
)

market_cum = market.with_columns(cum_ret=(pl.col("close") / pl.col("close").first() - 1) * 100)
market_val = market_cum.join(val_regimes.select("timestamp"), on="timestamp", how="semi").sort(
    "timestamp"
)
print(
    f"Validation sessions drawn: {len(val_regimes):,} "
    f"({val_regimes['timestamp'].min()} to {val_regimes['timestamp'].max()})"
)

fig_regime, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    market_val["timestamp"].to_numpy(),
    market_val["cum_ret"].to_numpy(),
    linewidth=0.9,
    color=COLORS["blue"],
)

_dates = val_regimes["timestamp"].to_numpy()
_stress = (val_regimes["regime_prob_stress"] > STRESS_THRESHOLD).to_numpy()
_in_run, _start = False, None
for _i in range(len(_stress)):
    if _stress[_i] and not _in_run:
        _start, _in_run = _dates[_i], True
    elif not _stress[_i] and _in_run:
        ax.axvspan(_start, _dates[_i], alpha=0.15, color=COLORS["negative"], linewidth=0)
        _in_run = False
if _in_run:
    ax.axvspan(_start, _dates[-1], alpha=0.15, color=COLORS["negative"], linewidth=0)

for f in cv_splits:
    ax.axvline(pd.Timestamp(f["val_start"]), color=COLORS["neutral"], linestyle=":", linewidth=0.7)

ax.set_xlabel("Date")
# 曲线表示完整历史累计收益在验证时段上的取值，因此其基准点是价格序列的起点，而非图表左边缘。
ax.set_ylabel(f"SPY cumulative return since {market_cum['timestamp'].min()} (%)")
ax.set_title(
    "Stressed sessions are inferred out of sample, and cluster in the selloffs",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
show_with_alt(
    fig_regime,
    "SPY cumulative return from 2016 to 2024 as a dark line rising steeply, with vertical pink "
    "bands marking the sessions the regime model calls stressed. The bands sit on the drawdowns "
    "- early 2016, early 2018, late 2018, the February 2020 crash and most of 2022 - and are "
    "absent from the steady climbs between.",
)

# %% [markdown]
# <a id="c2-fractional-differencing"></a>
#
# ### C.2 分数差分
#
# 价格序列并非平稳：其均值会漂移，因此在某段区间拟合的模型所描述的分布，与下一段数据生成的分布不同。通常的处理方式是计算收益——对数价格做一次差分——这样虽然得到平稳序列，却会完全丢失价格水平，也就是序列此前积累的全部记忆。
#
# **分数差分**在二者之间进行折中。差分阶数 $d$ 取 0 到 1 之间的值，对所有历史数值进行加权求和，越久远的观测权重越低；$d = 0$ 时不移除任何内容，序列就是对数价格；$d = 1$ 时序列为对数收益；介于二者之间时，可去除足够趋势以使序列稳定，同时保留部分记忆。
#
# 差分阶数预先固定，而非通过搜索选出。若对每个序列分别检验哪个 $d$ 能通过平稳性检验，就会让变换依赖其所处理的数据，这正是 A 节所述的一种参数估计式前瞻。固定阶数完全是机械运算，因此不会读取未来，也不需要重新拟合计划：每个序列的完整历史只需通过一次该滤波器。这是固定权重的因果滤波器，因此无论计算它的序列在该日结束，还是继续延伸十年，该交易时段的数值都相同。对利率敏感的债券和信用基金采用较高阶数，因为它们的对数价格趋势更强；下方检验会判断所选阶数是否足够。
#
# 转换的是十只参考 ETF，而非全部一百只。这些序列像市场状态特征一样在整个面板中共享——每只 ETF 都获得相同的十列——并且选择它们是为了覆盖标的范围内的资产类别，使模型能够读取大盘、小盘股、国际市场、利率、信用、商品和房地产序列。

# %%
REFERENCE_ETFS = {
    "SPY": (0.4, "US large-cap equities"),
    "QQQ": (0.4, "US technology equities"),
    "IWM": (0.4, "US small-cap equities"),
    "EFA": (0.4, "International developed equities"),
    "EEM": (0.4, "Emerging-market equities"),
    "TLT": (0.5, "Long-dated Treasuries"),
    "GLD": (0.4, "Gold"),
    "VNQ": (0.4, "US real estate"),
    "HYG": (0.5, "High-yield credit"),
    "LQD": (0.5, "Investment-grade credit"),
}

display(
    pl.DataFrame(
        [
            {"symbol": s, "differencing order d": d, "asset class": what}
            for s, (d, what) in REFERENCE_ETFS.items()
        ]
    )
)

# %%
ffd_features = None
for symbol, (d, _) in REFERENCE_ETFS.items():
    etf = prices.filter(pl.col("symbol") == symbol).sort("timestamp").select(["timestamp", "close"])
    if etf.height == 0:
        print(f"  {symbol}: not in the price panel, no differenced series emitted")
        continue
    series = pl.DataFrame(
        {"timestamp": etf["timestamp"], f"ffd_{symbol.lower()}": ffdiff(etf["close"].log(), d=d)}
    )
    ffd_features = (
        series
        if ffd_features is None
        else ffd_features.join(series, on="timestamp", how="full", coalesce=True)
    )

ffd_features = ffd_features.sort("timestamp")
ffd_cols = [c for c in ffd_features.columns if c.startswith("ffd_")]
print(
    f"Fractionally differenced series: {len(ffd_cols)} over {ffd_features.height:,} sessions, "
    "each computed once over its own whole history."
)
display(
    pl.DataFrame(
        [
            {
                "series": col,
                "first value": ffd_features.filter(pl.col(col).is_not_null())["timestamp"].min(),
                "sessions with a value": int(ffd_features[col].drop_nulls().len()),
            }
            for col in ffd_cols
        ]
    )
)

# %% [markdown]
# <a id="did-the-chosen-orders-reach-stationarity"></a>
#
# ### 所选差分阶数是否达到平稳性？
#
# 所选阶数能否得到可用序列是可以检验的，因此这里实际进行检验，而非直接断言。增广 Dickey-Fuller 检验用于判断序列是否包含单位根——即是否会持续漂移而不回归；较小的 p 值说明序列不含单位根。重要的对照是未变换的对数价格，它理应无法通过该检验。
#
# 检验只使用开发期历史。即便变换本身不拟合任何参数，也不得查看留出集来决定变换是否有效；这正是留出集被保留起来的原因。

# %%
adf_rows = []
for symbol, (d, _) in REFERENCE_ETFS.items():
    raw = (
        prices.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))
        )
        .sort("timestamp")["close"]
        .log()
        .to_numpy()
    )
    if not len(raw):
        continue
    differenced = (
        ffd_features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))[
            f"ffd_{symbol.lower()}"
        ]
        .drop_nulls()
        .to_numpy()
    )
    adf_rows.append(
        {
            "symbol": symbol,
            "d": d,
            "log price p-value": float(adfuller(raw, autolag="AIC")[1]),
            "differenced p-value": float(adfuller(differenced, autolag="AIC")[1]),
        }
    )

adf_table = pl.DataFrame(adf_rows)
display(adf_table)
print(
    f"Series whose log price is judged stationary at 5%: "
    f"{int((adf_table['log price p-value'] < 0.05).sum())} of {adf_table.height}. "
    f"After differencing: {int((adf_table['differenced p-value'] < 0.05).sum())}."
)

# %% [markdown]
# <a id="c3-conditional-volatility-from-a-garch11-model"></a>
#
# ### C.3 使用 GARCH(1,1) 模型估计条件波动率
#
# **GARCH(1,1)** 将收益序列的方差建模为随时间变化，而非常数：每个交易时段的方差由长期水平、上一时段的平方意外值，以及上一时段的方差加权组合而成。模型估计的是两个权重；两者之和表示波动率的持续性——越接近 1，冲击从预测中衰减所需的时间越长。
#
# 与市场状态模型不同，该模型按 ETF 分别拟合，因为在同一交易时段，不同资产的波动率正是彼此不同的属性。它使输出表中出现一个在横截面上变化的列，而按资产排序的模型正需要这样的特征。
#
# 先拟合再过滤的模式保证每个值都具有因果性；重新拟合计划则使这一性质在历史中的每个位置都成立，而非仅在某折训练窗口之后成立。系数根据截至某个区块起点的收益估计，然后冻结，并在该区块内向前递推方差；到下一个区块时，再使用截至*该区块*起点的所有数据重新估计。越过留出边界后不再重新估计，后续始终使用留出集之前最后一次估计得到的系数。
#
# 每只 ETF 都要用自身历史支付预热期，因此近期上市的基金在最初两年内没有条件波动率，历史不足预热长度的基金则完全没有该特征。此处列出这些基金的名称，而非只报告数量，因为缺少基金会改变该特征列的覆盖范围。

# %%
all_symbols = sorted(prices["symbol"].unique().to_list())
if MAX_SYMBOLS > 0:
    all_symbols = all_symbols[:MAX_SYMBOLS]

GARCH_KW = dict(mean="Constant", vol="GARCH", p=1, q=1, dist="Normal")


def garch_walk(
    payload: tuple[str, np.ndarray, np.ndarray, int],
) -> tuple[str, np.ndarray, list[dict]]:
    """每只 ETF 各自运行一个滚动前推 GARCH：按计划重新拟合、向前过滤，并在留出集处冻结。

    对 ETF 有报价的每个交易时段返回年化条件波动率；预热期内返回 ``nan``；并为每次参数估计返回一条记录，供 D 节测量重新拟合造成的变化。
    """
    symbol, returns, sessions, freeze_after = payload
    fits: list[dict] = []

    def fit(X_train: np.ndarray) -> dict[str, float]:
        result = arch_model(X_train[:, 0], **GARCH_KW).fit(disp="off", show_warning=False)
        coefficients = {
            "mu": float(result.params.get("mu", np.nan)),
            "omega": float(result.params.get("omega", np.nan)),
            "alpha": float(result.params.get("alpha[1]", np.nan)),
            "beta": float(result.params.get("beta[1]", np.nan)),
# 递推初始值由 `arch` 根据估计窗口残差计算，不能使用其他数据。必须在此处生成，因为这里仅包含训练行：`apply` 收到的数组会一直延伸到当前输出区块的末尾，因此若在那里计算初始值，就会读取该区块自身的数据。
            "backcast": float(result.model.volatility.backcast(np.asarray(result.resid))),
        }
        fits.append({"symbol": symbol, "fit_end": int(len(X_train)), **coefficients})
        return coefficients

    def apply(coefficients: dict[str, float], X_prefix: np.ndarray) -> np.ndarray:
# 使用 `garch11_conditional_volatility`，而非拟合结果对象自身的 `conditional_volatility`：`arch` 会根据传入样本推导残差、回溯初始值和方差界限，而此处样本延伸到当前输出区块末尾，因此区块后续收益到达后，已输出的值会发生变化。辅助函数则从 `fit` 结果中获取这些量；该处仅包含训练行。
        #
# 递推使用百分数表示的收益；此处还原为小数并进行年化。
        sigma = garch11_conditional_volatility(X_prefix[:, 0], **coefficients)
        return sigma * np.sqrt(252) / 100

    values = walk_forward_feature(
        returns.reshape(-1, 1),
        timestamps=sessions,
        burnin=GARCH_BURNIN_SESSIONS,
        refit_every=GARCH_REFIT_SESSIONS,
        fit=fit,
        apply=apply,
        n_features=1,
        freeze_after=freeze_after,
# 单个区块拟合未收敛时，该区块保持为空值，遍历继续运行。若直接抛错，就会因一个窗口的收益问题而丢弃该 ETF 的整个序列。
        on_fit_error="skip",
    )
    return symbol, values[:, 0], fits


# %% [markdown]
# 每只 ETF 的遍历相互独立，因此分配到多个进程中执行。单只 ETF 的各区块则按顺序处理——每次重新拟合都会读取此前所有数据——而每次 `arch_model` 拟合均为单线程，因此在其他位置并行处理没有收益。这里明确指定 fork 上下文而不采用默认值，因为 Python 3.14 默认使用 forkserver；该方式会重新导入父模块，无法访问在 Notebook 内核中定义的函数。

# %%
returns_panel = (
    prices.filter(pl.col("symbol").is_in(all_symbols))
    .sort(["symbol", "timestamp"])
    .with_columns(ret=(pl.col("close").pct_change() * 100).over("symbol"))
    .drop_nulls(subset=["ret"])
)

symbol_sessions = {
    symbol: group["timestamp"].to_list()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}

payloads, too_short = [], []
for symbol in all_symbols:
    series = returns_panel.filter(pl.col("symbol") == symbol)
    if series.height <= GARCH_BURNIN_SESSIONS:
        too_short.append((symbol, series.height))
        continue
    freeze_after = int(
        series.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date)).height
    )
    payloads.append(
        (symbol, series["ret"].to_numpy(), series["timestamp"].to_numpy(), freeze_after)
    )

if too_short:
    listed = ", ".join(f"{sym} ({n})" for sym, n in too_short)
    print(
        f"  no conditional volatility, under {GARCH_BURNIN_SESSIONS} sessions of returns: {listed}"
    )

workers = max(1, min(len(payloads), (os.cpu_count() or 2) - 1))
print(f"  fitting {len(payloads)} ETFs across {workers} processes", flush=True)
with ProcessPoolExecutor(
    max_workers=workers, mp_context=multiprocessing.get_context("fork")
) as pool:
    walked = list(pool.map(garch_walk, payloads))

garch_features = (
    pl.concat(
        [
            returns_panel.filter(pl.col("symbol") == symbol)
            .select(["timestamp", "symbol"])
            .with_columns(garch_cond_vol=pl.Series(values))
            for symbol, values, _ in walked
        ]
    )
# 与上方状态特征相同，基于同一原因将 `nan` 转换为空值。
    .with_columns(pl.col("garch_cond_vol").fill_nan(None))
    .drop_nulls(subset=["garch_cond_vol"])
)
garch_fit_df = pl.DataFrame([record for _, _, fits in walked for record in fits])
GARCH_COLS = ["garch_cond_vol"]

_blocks = sum(
    len(refit_boundaries(len(r), GARCH_BURNIN_SESSIONS, GARCH_REFIT_SESSIONS))
    for _, r, _, _ in payloads
)
print(
    f"Conditional volatility: {garch_features.height:,} values across "
    f"{garch_features['symbol'].n_unique()} ETFs, from {garch_fit_df.height:,} estimations over "
    f"{_blocks:,} blocks."
)

# %% [markdown]
# 对每只 ETF 都断言同样的两个性质：没有使用留出集内的交易时段估计参数；每只 ETF 的首个输出值都晚于其预热期。

# %%
_freeze_by_symbol = {symbol: freeze for symbol, _, _, freeze in payloads}
_first_value = garch_features.group_by("symbol").agg(pl.col("timestamp").min().alias("first_value"))
_burnin_session = pl.DataFrame(
    [
        {"symbol": symbol, "burnin_ends": symbol_sessions[symbol][GARCH_BURNIN_SESSIONS - 1]}
        for symbol, _, _, _ in payloads
    ]
)
for symbol, group in garch_fit_df.group_by("symbol"):
    assert int(group["fit_end"].max()) <= _freeze_by_symbol[symbol[0]], (
        f"{symbol[0]}: a volatility model was estimated from {group['fit_end'].max()} sessions, "
        f"past the {_freeze_by_symbol[symbol[0]]} that precede the holdout"
    )
_coverage = _first_value.join(_burnin_session, on="symbol", how="inner")
assert (_coverage["first_value"] > _coverage["burnin_ends"]).all(), (
    "an ETF emitted a conditional volatility on or before the last session of its own burn-in"
)
print(
    f"Every volatility estimate ended before the holdout, and every ETF's first value falls "
    f"after its own {GARCH_BURNIN_SESSIONS}-session burn-in."
)

# %% [markdown]
# <a id="the-property-tested-rather-than-described"></a>
#
# ### 实际检验该性质，而非只作描述
#
# A 节的内容可以归结为一个主张：删除某个交易时段之后的观测，不应改变该时段的特征值。此处选择一只 ETF 进行检验：截断其收益序列，并沿缩短后的序列重新运行；截断点特意落在一个区块**内部**，而非重新拟合边界上。这里需要特别谨慎：若在区块边界截断，所有保留区块的输入前缀都不变，无论区块内如何递推，两次结果都会一致；只有在区块内部截断，才能检查同一区块后续数据到达后，已输出的值是否发生变化。`arch` 的结果对象对此问题处理错误，因此递推过程由共享辅助函数实现。
#
# 共享驱动器还会通过一个合成序列的单元测试执行相同检查（`tests/test_temporal.py`）；此处再对真实收益运行一次，才能说明本 Notebook 的具体配置也满足该性质。

# %%
_check_symbol, _check_returns, _check_sessions, _check_freeze = payloads[0]
_boundaries = refit_boundaries(len(_check_returns), GARCH_BURNIN_SESSIONS, GARCH_REFIT_SESSIONS)
# 选取开发期历史中段，并相对于边界偏移，以确保截断点落在区块内部。
_midpoint = GARCH_BURNIN_SESSIONS + (_check_freeze - GARCH_BURNIN_SESSIONS) // 2
_cut = max(fit_end for fit_end, _ in _boundaries if fit_end <= _midpoint) + (
    GARCH_REFIT_SESSIONS // 2
)
assert _cut not in {fit_end for fit_end, _ in _boundaries}, "the cut landed on a refit boundary"
_full = next(values for symbol, values, _ in walked if symbol == _check_symbol)
_, _short, _ = garch_walk(
    (_check_symbol, _check_returns[:_cut], _check_sessions[:_cut], _check_freeze)
)
np.testing.assert_allclose(_short, _full[:_cut], rtol=1e-12, equal_nan=True)
print(
    f"{_check_symbol}: deleting the {len(_check_returns) - _cut:,} sessions after "
    f"{_cut:,} moved none of the {int((~np.isnan(_short)).sum()):,} values before it."
)

# %% [markdown]
# <a id="figure-f1-the-schedule-that-was-run"></a>
#
# ### 图 F1：实际运行的拟合计划
#
# 两个序列遍历均已完成，因此此图呈现的是实际运行结果，而非配置计划。每个模型的浅色条表示输出任何特征前经历的预热期，深色条表示所覆盖的所有实体都已开始输出特征；市场状态行上的刻度表示参数估计所用的交易时段，每次成功收敛的估计对应一个刻度。波动率模型按 ETF 拟合，每只 ETF 都要支付自身的预热期，因此该行在最早与最晚首次输出之间还有第三段：部分 ETF 已开始输出，其他 ETF 仍在预热。
#
# 虚线表示留出边界。其右侧没有任何估计刻度，这体现了参数冻结：留出集内的特征都由该边界之前最后一次估计生成。下方细琥珀色条表示后续 Notebook 用于选择数据行的各折验证窗口；它们不再决定某行使用哪组参数，这正是深色条横跨所有窗口所表示的含义。

# %%
fig_folds, ax = plt.subplots(figsize=(12, 0.42 * len(cv_splits) + 3.4))

_holdout = pd.Timestamp(HOLDOUT_START)
_panel_start = pd.Timestamp(prices["timestamp"].min())
_panel_end = pd.Timestamp(prices["timestamp"].max())
_regime_start = pd.Timestamp(
    hmm_features.filter(pl.col("regime_prob_stress").is_not_null())["timestamp"].min()
)
# 每行是按从左到右顺序排列的 (start, end, colour) 区段列表，因此逐 ETF 的行可以分别表示“尚未输出”“部分已输出”和“全部输出”，而不会把中间状态误并入预热期。
_vol_first = pd.Timestamp(_first_value["first_value"].min())
_vol_last = pd.Timestamp(_first_value["first_value"].max())
_rows = [
    (
        "Regime model",
        [
            (_panel_start, _regime_start, COLORS["silver_muted"]),
            (_regime_start, _panel_end, COLORS["blue"]),
        ],
        [pd.Timestamp(d) for d in hmm_fit_df["fit_end_session"].to_list()],
    ),
    (
        "Volatility model, per ETF",
        [
            (_panel_start, _vol_first, COLORS["silver_muted"]),
            (_vol_first, _vol_last, COLORS["recede"]),
            (_vol_last, _panel_end, COLORS["blue"]),
        ],
        [],
    ),
]
for i, (name, segments, ticks) in enumerate(_rows):
    y = -1.6 - 1.1 * i
    for seg_start, seg_end, color in segments:
        ax.barh(y, seg_end - seg_start, left=seg_start, height=0.6, color=color)
    for tick in ticks:
        ax.plot([tick, tick], [y - 0.3, y + 0.3], color=COLORS["amber"], linewidth=0.6)
    ax.text(_panel_start, y + 0.55, name, fontsize=8, color=COLORS["blue"], va="bottom")

for f in cv_splits:
    ax.barh(
        f["fold"],
        pd.Timestamp(f["val_end"]) - pd.Timestamp(f["val_start"]),
        left=pd.Timestamp(f["val_start"]),
        height=0.5,
        color=COLORS["amber"],
    )

ax.axvline(_holdout, color=COLORS["negative"], linestyle="--", linewidth=1.0)
ax.axvspan(_holdout, pd.Timestamp(HOLDOUT_END), color=COLORS["neutral"], alpha=0.10, linewidth=0)
ax.set_yticks([f["fold"] for f in cv_splits])
ax.set_yticklabels([f"Fold {f['fold']}" for f in cv_splits])
ax.invert_yaxis()
ax.set_xlabel("Date")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS["silver_muted"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["recede"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["blue"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["amber"]),
]
ax.legend(
    handles,
    [
        "Burn-in, no value emitted",
        "Some ETFs emitting, the rest still in burn-in",
        "Emitting, re-estimated at each tick",
        "Fold validation window",
    ],
    frameon=False,
    fontsize=8,
    loc="upper left",
    bbox_to_anchor=(0.0, -0.12),
    ncol=2,
)
assert max(pd.Timestamp(d) for d in hmm_fit_df["fit_end_session"].to_list()) < _holdout, (
    "a regime estimate is dated inside the holdout, so the figure would draw a tick there"
)
_span = _panel_end - _panel_start
ax.set_xlim(_panel_start - _span * 0.02, pd.Timestamp(HOLDOUT_END) + _span * 0.02)
ax.set_title(
    "One column of values, and no fold decides which version a model reads",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine(left=True)
show_with_alt(
    fig_folds,
    "A date axis from 2006 to 2026. Two bars at the top are the two fitted models: each begins "
    "with a pale burn-in segment carrying no values, then a long dark segment. The regime row is "
    "crossed by regularly spaced amber ticks marking the sessions it was re-estimated through, "
    "and none of them falls right of the holdout. Below, eight short amber bars step back one "
    "year at a time, marking the fold validation windows a later notebook selects rows by. A "
    "dashed line and a shaded column mark the holdout.",
)

# %% [markdown]
# <a id="d-what-refitting-moves"></a>
#
# ## D. 重新拟合会带来哪些变化
#
# 该计划会在历史区间内多次重新估计两个模型，且每次训练窗口逐渐扩展而非滚动前移，因此每次估计与上次之间的差异来自新加入的一段交易时段。变化幅度大小正是用于判断重新拟合频率是否合适的问题：参数几乎不变，说明采用更慢的计划也不会有损失；参数波动较大，则是对依赖这些参数的特征发出的警告。
#
# 图中绘制的是各模型参数所估计到的交易时段对应的持续性。两者的数值定义不同，不能直接比较，因此分别绘制在独立面板中。

# %%
display(
    hmm_fit_df.select(
        "fit_end_session",
        pl.col("fit_end").alias("sessions_fitted_on"),
        "mean_ret_stress",
        "mean_vol_stress",
        "mean_vol_calm",
        "persist_stress",
        "persist_calm",
    ).tail(10)
)

garch_param_summary = (
    garch_fit_df.with_columns(
        fit_end_session=pl.Series(
            [
                symbol_sessions[row["symbol"]][row["fit_end"] - 1]
                for row in garch_fit_df.iter_rows(named=True)
            ]
        ),
        persistence=pl.col("alpha") + pl.col("beta"),
    )
    .group_by("fit_end_session")
    .agg(
        pl.col("alpha").median().alias("alpha_median"),
        pl.col("beta").median().alias("beta_median"),
        pl.col("persistence").median().alias("persistence_median"),
        pl.len().alias("n_fits"),
    )
    .sort("fit_end_session")
)
display(garch_param_summary.tail(10))

# %%
fig_stab, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4))

ax_l.plot(
    hmm_fit_df["fit_end_session"].to_numpy(),
    hmm_fit_df["persist_stress"].to_numpy(),
    color=COLORS["copper"],
    label="P(stay | stressed)",
)
ax_l.plot(
    hmm_fit_df["fit_end_session"].to_numpy(),
    hmm_fit_df["persist_calm"].to_numpy(),
    color=COLORS["blue"],
    label="P(stay | calm)",
)
ax_l.set_xlabel("Session the parameters were estimated through")
ax_l.set_ylabel("Probability of staying in the state")
ax_l.legend(frameon=False, fontsize=8)
ax_l.set_title("Regime state persistence", loc="left", fontsize=10)

ax_r.plot(
    garch_param_summary["fit_end_session"].to_numpy(),
    garch_param_summary["persistence_median"].to_numpy(),
    color=COLORS["copper"],
)
ax_r.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax_r.annotate(
    "shocks never decay above this line",
    xy=(0.02, 1.0),
    xycoords=("axes fraction", "data"),
    va="bottom",
    fontsize=8,
    color=COLORS["neutral"],
)
ax_r.set_xlabel("Session the parameters were estimated through")
ax_r.set_ylabel("alpha + beta (median across ETFs)")
ax_r.set_title("GARCH volatility persistence", loc="left", fontsize=10)

# 两个面板都显示概率尺度的持续性，因此共用坐标范围。若各自自动缩放，平坦线和变化线看起来会同样剧烈。
_lo = min(
    float(hmm_fit_df["persist_stress"].min()),
    float(hmm_fit_df["persist_calm"].min()),
    float(garch_param_summary["persistence_median"].min()),
)
for _ax in (ax_l, ax_r):
    _ax.set_ylim(_lo - 0.01, 1.005)

fig_stab.suptitle(
    "Both persistences are re-estimated on a schedule, not at a fold edge",
    x=0.01,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
show_with_alt(
    fig_stab,
    "Two panels against the session each estimate was made through. On the left the probability "
    "of staying in each regime state, both close to one and drifting slowly over the sixty-odd "
    "re-estimations. On the right the median GARCH persistence across ETFs, also close to one, "
    "moving more sharply around the volatile stretches of the sample and staying below the "
    "dashed line at one, above which shocks would never decay.",
)

# %% [markdown]
# 两种持续性数值都接近 1，但含义不同。市场状态的自转换概率 $p$ 表示状态可持续多久：预期持续长度为 $1/(1-p)$ 个交易时段。GARCH 系数之和表示方差冲击如何衰减：经过 $k$ 个交易时段后剩余比例为 $(\alpha+\beta)^k$，因此半衰期（冲击剩余一半所需的交易时段数）为 $\ln(1/2)/\ln(\alpha+\beta)$。换算为交易时段数后，它们能以市场行为的形式而非抽象系数的形式解读；下方会连同范围一起打印。
#
# 决定重新拟合频率的是另一项量，值得将二者区分开。状态可持续多久、冲击需要多久衰减，是拟合模型对市场的描述；即使状态变化很快，模型参数也可能始终无需重新估计。重新拟合频率所关注的是参数自身在相邻估计之间变化多大，下方范围就是这一变化的测量结果。


# %%
def _range(series: pl.Series) -> float:
    return float(series.max() - series.min())


hmm_spread = max(_range(hmm_fit_df["persist_stress"]), _range(hmm_fit_df["persist_calm"]))
garch_spread = _range(garch_param_summary["persistence_median"])
print(f"Widest regime persistence range across estimates: {hmm_spread:.4f}")
print(f"GARCH median persistence range across estimates:  {garch_spread:.4f}")

_p_stress = hmm_fit_df["persist_stress"]
_p_calm = hmm_fit_df["persist_calm"]
_p_garch = garch_param_summary["persistence_median"]
print(
    f"Expected run in the stressed state: {1 / (1 - _p_stress.max()):.0f} sessions at the most "
    f"persistent estimate, {1 / (1 - _p_stress.min()):.0f} at the least."
)
print(
    f"Expected run in the calm state: {1 / (1 - _p_calm.max()):.0f} sessions at the most "
    f"persistent estimate, {1 / (1 - _p_calm.min()):.0f} at the least."
)
print(
    f"GARCH variance-shock half-life: {np.log(0.5) / np.log(_p_garch.max()):.0f} sessions at the "
    f"most persistent estimate, {np.log(0.5) / np.log(_p_garch.min()):.0f} at the least."
)

# %% [markdown] tags=["results"]
# 上方两张表测量了重新拟合频率要回答的问题。图下方打印的范围显示市场状态模型的自转换概率在重新估计之间如何变化；GARCH 持续性中位数也以其自身范围变化。两者都小于 1，因此本样本中的方差冲击始终会衰减。若将其解读为市场描述而非系数，同一批拟合结果给出的状态预期持续长度和方差冲击半衰期，就是上方打印的交易时段数。
#
# 这些范围无法回答的是采用更慢的重新拟合计划是否安全。那需要评估更慢计划所生成的估计，而本 Notebook 只计算当前配置计划下的结果。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出
#
# 市场状态和差分价格特征每个交易时段只有一个值，由所有 ETF 共享；条件波动率则每只 ETF、每个交易时段各有一个值。三者合并为以交易时段和标的为键的面板，键也仅限于这两列：因为每个估计都由计划边界限定，后续 Notebook 无论通过哪个折读取，同一交易时段的值都相同，因此无需用折标签区分。第 11 章只按这两个键连接该表。
#
# 面板在留出集最后一个交易时段处截断。每条模型遍历会读取各 ETF 的完整历史；本计划取代了过去按折索引的设计，后者无需声明输出停止位置，因为折窗口本身提供了边界：最后一折在留出边界结束，其后没有数据。重新拟合计划没有这样的天然边界，因此其产物会延伸至价格下载实际覆盖的日期；若之后下载了更长的历史，产物就会静默超出案例研究定义的窗口。现在在此明确截断。当前面板和留出集恰好在同一交易时段结束，所以筛选条件今天不会移除任何行；下方断言会将这一情况验证为事实，而非偶然。
#
# 写入前会检查三项内容：键必须唯一，以免下游连接产生重复行；窗口内价格面板提供的每个交易时段—标的组合都必须出现在输出中，以确认连接过程没有丢行；输出列集合必须与第 11 章的读取要求完全一致。

# %%
skeleton = (
    prices.filter(pl.col("timestamp") <= pl.lit(HOLDOUT_END).cast(pl.Date))
    .select(["timestamp", "symbol"])
    .unique()
)
date_level = hmm_features.join(ffd_features, on="timestamp", how="full", coalesce=True)
model_based = (
    skeleton.join(date_level, on="timestamp", how="left")
    .join(garch_features, on=["timestamp", "symbol"], how="left")
    .sort(["timestamp", "symbol"])
)
KEY_COLS = ["timestamp", "symbol"]
FEATURE_COLS = [c for c in model_based.columns if c not in KEY_COLS]

# %%
assert model_based.select(KEY_COLS).is_duplicated().sum() == 0, (
    "the panel key repeats; a downstream join would multiply rows"
)
assert model_based.height == skeleton.height, (
    f"emitted {model_based.height:,} rows against {skeleton.height:,} session-symbol pairs in "
    "the price panel"
)
assert "fold" not in model_based.columns, (
    "a fold column reached the panel; the schedule is what bounds an estimate here"
)
assert model_based["timestamp"].max() <= pd.Timestamp(HOLDOUT_END).date(), (
    f"the panel reaches {model_based['timestamp'].max()}, past the holdout's last session "
    f"{HOLDOUT_END}, which no stage of this case study reads"
)
EXPECTED_COLUMNS = [
    "timestamp",
    "symbol",
    "regime_prob_stress",
    "regime_transition",
    "regime_log_duration",
    *[f"ffd_{s.lower()}" for s in REFERENCE_ETFS],
    "garch_cond_vol",
]
assert sorted(model_based.columns) == sorted(EXPECTED_COLUMNS), (
    f"column set changed: {sorted(set(model_based.columns) ^ set(EXPECTED_COLUMNS))}"
)
print(
    f"{model_based.height:,} rows, {len(FEATURE_COLS)} features, "
    f"{model_based['symbol'].n_unique()} ETFs, one row per session-symbol."
)
print(
    f"Panel runs {model_based['timestamp'].min()} to {model_based['timestamp'].max()}; the price "
    f"history ends {prices['timestamp'].max()} and the holdout {HOLDOUT_END}, so "
    f"{prices.filter(pl.col('timestamp') > pl.lit(HOLDOUT_END).cast(pl.Date)).height:,} rows were "
    "cut for falling past it."
)

# %% [markdown]
# <a id="what-the-burn-in-costs"></a>
#
# ### 预热期造成的影响
#
# 基于模型的特征只有在用于生成它的估计窗口之后才有定义，因此开头的缺口应报告出来，而非通过断言将其消除。报告能使其显现：`sequence_dataset` 会将空特征转换为 `0.0`，归一化后这就等于特征均值；因此缺少特征的行会像平均观测一样参与拟合，而且不会报错。相同的窗口几何信息也会写入旁侧的摘要文件，使后续阶段能够直接比较，而无需手动重新测量。
#
# 覆盖率旁边的分布摘要仅使用开发期历史：均值和离散程度描述的是特征分布，而留出集仍被保留时，不应根据这类描述形成预期。

# %%
_dev = model_based.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))
display(
    pl.DataFrame(
        [
            {
                "feature": col,
                "first value": model_based.filter(pl.col(col).is_not_null())["timestamp"].min(),
                "rows with a value": model_based[col].drop_nulls().len(),
                "coverage": model_based[col].drop_nulls().len() / model_based.height,
                "mean (development)": _dev[col].drop_nulls().mean(),
                "std (development)": _dev[col].drop_nulls().std(),
            }
            for col in FEATURE_COLS
        ]
    )
)
_covered = model_based.filter(in_validation_windows())
print(
    "Coverage over the sessions the folds validate on, which is what a model actually reads: "
    + ", ".join(
        f"{col} {_covered[col].drop_nulls().len() / _covered.height:.1%}" for col in FEATURE_COLS
    )
)

# %% [markdown]
# 表格旁边会写入摘要文件，其中是根据数值计算出的短字符串：数值相同的两个文件得到相同字符串，任一数值变化都会得到不同字符串。摘要文件也记录输入数据的摘要，从而形成追溯链条——后续阶段不仅能看到特征值发生变化，也能判断变化是否由上游引起。价格面板是唯一输入：这里不读取标签，因为该阶段已不再受折边界约束。

# %%
record = write_model_based(
    model_based,
    FEATURES_DIR / "model_based.parquet",
    keys=KEY_COLS,
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={"load_etfs": value_digest(prices)},
    metadata={
        "hmm": {
            "burnin": HMM_BURNIN_SESSIONS,
            "refit_every": HMM_REFIT_SESSIONS,
            "n_states": STATE_COUNT,
            "n_restarts": N_RESTARTS,
            "n_estimations": hmm_fit_df.height,
        },
        "garch": {
            "burnin": GARCH_BURNIN_SESSIONS,
            "refit_every": GARCH_REFIT_SESSIONS,
            "n_estimations": garch_fit_df.height,
            "n_symbols": int(garch_features["symbol"].n_unique()),
        },
        "freeze_after": HOLDOUT_START,
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'model_based.parquet')}")
print(f"  digest {record['digest']}, {record['n_rows']:,} rows")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 最后要问的是，这些特征能否对前向收益横截面进行排序。**信息系数**是一个交易时段内特征值与后续收益之间的跨资产秩相关，再对各时段取平均。它用于筛查，而非作决策：此处不会删除任何特征；与第 03 阶段算术特征的比较在 [`05_evaluation`](05_evaluation.ipynb) 中进行。
#
# 只对各折的验证时段评分。若使用训练时段，测量的就是模型描述拟合数据的能力；留出集也会排除，因为这里读取它正是其被保留不用的原因。

# %%
val_features = model_based.filter(in_validation_windows())

scored = val_features.join(labels, on=["timestamp", "symbol"], how="inner").drop_nulls(
    subset=[PRIMARY_LABEL]
)
# inner join 可能因任一方向的数据缺失而丢行；应明确报告丢了多少行及其原因，而不是让问题静默通过。
print(
    f"{val_features.height:,} validation rows, of which {scored.height:,} carry a resolved "
    f"{PRIMARY_LABEL}; {val_features.height - scored.height:,} do not, being the sessions whose "
    "forward window runs past the end of the price history or whose ETF was not yet quoting."
)
print(
    f"{scored['symbol'].n_unique()} ETFs scored across {scored['timestamp'].n_unique():,} sessions."
)

# %% [markdown]
# 同一交易时段内，各 ETF 的条件波动率不同，因此其信息系数是真正的横截面秩相关。市场状态和差分价格特征则不同——同一时段中每只 ETF 都使用相同值——因此对它们计算横截面相关会按构造得到零。对此改为计算特征与面板平均前向收益之间的时间序列相关。这衡量的是择时，而非横截面内的排序，二者数值不可直接比较。
#
# 两种相关性都需要使用考虑观测重叠的标准误。相邻交易时段共享大部分前向窗口，因此若将其视为独立观测，会大幅高估证据强度。横截面序列采用异方差和自相关一致估计量进行校正，并将标签周期设为滞后阶数；时间序列相关则采用平稳 bootstrap，通过对区块而非单点重采样，保留区块内部的依赖关系。
#
# Bootstrap 区块从 NumPy 的全局随机数流中抽取，因此会在循环开始前立即设定随机种子。否则即使系数相同，每次执行的 p 值也会略有变化，经过多重检验校正后保留的特征数量也会随之变化。

# %%
DATE_LEVEL_COLS = [c for c in FEATURE_COLS if c not in GARCH_COLS]
feature_stats = {}

for feat in GARCH_COLS:
    rankable = scored.filter(pl.col(feat).is_not_null())
    ic_series = cross_sectional_ic_series(
        rankable,
        rankable,
        pred_col=feat,
        ret_col=PRIMARY_LABEL,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    )
# 低于横截面下限的交易时段仍会返回一行，只是系数为空，而非完全没有行。因此检查必须统计非空系数，而非行数；否则横截面过窄、无法排序的交易时段仍会进入下方校正，并形成全空序列。
    ic_series = ic_series.filter(pl.col("ic").is_not_null() & pl.col("ic").is_finite())
    print(f"{feat}: {ic_series.height:,} sessions carry a cross-sectional coefficient")
    if ic_series.height < MIN_IC_SESSIONS:
        print(f"  fewer than {MIN_IC_SESSIONS}; not enough to correct for serial dependence")
        continue
    stats = compute_ic_hac_stats(ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_DAYS)
    feature_stats[feat] = {
        "ic": stats["mean_ic"],
        "t_stat": stats["t_stat"],
        "p_value": stats["p_value"],
        "se": stats["hac_se"],
    }

# %%
panel_return = (
    scored.group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).mean().alias("panel_ret"))
    .sort("timestamp")
)
# 目前构造方式确保每个交易时段只有一行：面板每个时段只含一个值，而不是每个时段、每个折各有一个值。因此去重是保护措施，而非可选操作。
date_series = (
    val_features.select(["timestamp", *DATE_LEVEL_COLS])
    .unique(subset=["timestamp"], keep="first")
    .sort("timestamp")
    .join(panel_return, on="timestamp", how="inner")
    .drop_nulls()
)

np.random.seed(SEED)
for feat in DATE_LEVEL_COLS:
    x = date_series[feat].to_numpy()
    y = date_series["panel_ret"].to_numpy()
    keep = ~(np.isnan(x) | np.isnan(y))
    if keep.sum() < MIN_IC_SESSIONS:
        continue
    result = robust_ic(x[keep], y[keep], return_details=True)
    feature_stats[feat] = {
        "ic": result["ic"],
        "t_stat": result.get("t_stat", 0.0),
        "p_value": result.get("p_value"),
        "se": result.get("bootstrap_std", result.get("bootstrap_se", 0.0)),
    }

# %% [markdown]
# 上方所有特征都在相同交易时段、针对同一标签进行筛查，因此逐个查看 p 值，迟早会发现某项显著，不论特征实际价值如何。Benjamini-Hochberg 方法会一次性校正整组检验，控制保留特征中预期为假阳性的比例，而非控制出现任何单个假阳性的概率。

# %%
evaluation = pl.DataFrame(
    [
        {
            "feature": feat,
            "kind": "cross-sectional" if feat in GARCH_COLS else "time-series",
            "ic": s["ic"],
            "t_stat": s["t_stat"],
            "p_value": s["p_value"],
            "se": s["se"],
        }
        for feat, s in feature_stats.items()
    ]
).sort("ic", descending=True)

_p = evaluation["p_value"].to_list()
if evaluation.height and all(v is not None for v in _p):
    _fdr = benjamini_hochberg_fdr(_p, alpha=0.05, return_details=True)
    evaluation = evaluation.with_columns(retained=pl.Series(_fdr["rejected"].tolist()))
else:
    evaluation = evaluation.with_columns(retained=pl.lit(False, dtype=pl.Boolean))
n_retained = int(evaluation.filter(pl.col("retained")).height)

display(evaluation)
print(f"Retained by Benjamini-Hochberg at 5%: {n_retained} of {evaluation.height}")

# %% [markdown]
# 柱形不带置信区间，因为两类系数使用不同方法估计；共用误差条会引导读者进行数据本身不支持的比较。标准误已列在上表，`kind` 列标明每项结果的类别。

# %%
ordered = evaluation.sort("ic")
bar_fill = [
    (COLORS["blue"] if row["ic"] >= 0 else COLORS["copper"])
    if row["retained"]
    else COLORS["silver_muted"]
    for row in ordered.to_dicts()
]
bar_edge = [
    (COLORS["blue"] if row["ic"] >= 0 else COLORS["copper"])
    if row["retained"]
    else COLORS["neutral"]
    for row in ordered.to_dicts()
]

fig_ic, ax = plt.subplots(figsize=(9, max(3.0, 0.4 * ordered.height)))
ax.barh(
    ordered["feature"].to_list(),
    ordered["ic"].to_numpy(),
    color=bar_fill,
    edgecolor=bar_edge,
    linewidth=0.9,
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xlabel(
    "Information coefficient on validation sessions\n"
    "Filled = retained by Benjamini-Hochberg at 5%; hollow = not retained"
)
ax.set_title(
    "Retention follows the standard error, not the size of the coefficient",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
show_with_alt(
    fig_ic,
    "Fourteen horizontal bars of information coefficient on validation sessions, sorted from "
    "the largest positive at the top to the largest negative at the bottom. Filled bars are "
    "retained by Benjamini-Hochberg at 5 percent and hollow ones are not, and the two do not "
    "follow the ordering: hollow bars sit above filled ones of the same size.",
)

# %% [markdown] tags=["results"]
# 筛查仅使用上方统计的验证行；图旁的表格列出了筛查结果：系数、与其估计方法相匹配的标准误，以及 Benjamini-Hochberg 校正后是否在 5% 水平保留。保留与否并不由系数大小决定——横截面系数每个交易时段都基于 100 只 ETF 估计，其标准误远小于基于单条序列、按日期估计的时间序列系数——因此实心和空心柱形不会按系数大小排序。
#
# 这是单变量筛查，而且仅用于筛查；此处不会删除任何特征。这些特征相较第 03 阶段算术特征带来的增量价值将在 [`05_evaluation`](05_evaluation.ipynb) 中测量。

# %% [markdown]
# <a id="g-what-the-artifact-holds-and-what-it-owes"></a>
#
# ## G. 产物包含什么，以及它应覆盖什么
#
# 对本阶段刚写出的文件有三个问题。第一个是各列包含什么：空值、零值、尾部与分布主体的距离，以及是否存在常数列。若某项指标越过阈值，需要作出解释；阈值本身不会自动得出结论。
#
# 第二个问题是标签声明的每个键是否都有对应行。这与第 03 阶段回答的是同一个覆盖问题，因此可以并排比较两阶段的缺失情况。
#
# 第三个问题是前两者无法触及的，也是本节关注的重点。**在模型拥有估计窗口之前，基于该模型的特征没有定义。** 重新拟合计划仍会为 ETF 有交易的每个时段写入一行，但会在预热窗口内将拟合出的*数值*设为空。因此，键覆盖检查可能报告产物完整，但某一列在面板的八分之一范围内缺失，而下一阶段仍会读取该列。因此，每个特征族都必须声明自身应缺失的前缀，并从计划中推导而非手动填写；声明前缀之外的所有空值都由本阶段负责解释。

# %%
report = quality_report(
    model_based,
    name="model-based features",
    key_columns=KEY_COLS,
    expected=label_universe(CASE_DIR, keys=KEY_COLS),
    keys=KEY_COLS,
    entity="symbol",
    session="timestamp",
)
render_quality_report(report)

# %% [markdown]
# <a id="where-each-columns-missing-values-sit"></a>
#
# ### 各列缺失值所在位置
#
# 每个特征族分别声明其合理缺失范围：市场状态模型包括自身预热期以及它读取的波动率窗口；波动率模型按基金分别计算预热期；参考序列则从其追踪的基金上市前的所有交易时段开始缺失。

# %%
_sessions = label_universe(CASE_DIR, keys=KEY_COLS).select("timestamp").unique().sort("timestamp")


def _sessions_before(first_value: object) -> int:
    """返回全市场序列首次有值之前的面板交易时段。"""
    return int(_sessions.filter(pl.col("timestamp") < first_value).height)


COLUMN_EXPECTATIONS: dict[str, dict[str, MissingExpectation]] = {}
for _col in REGIME_COLS:
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            HMM_BURNIN_SESSIONS + VOL_WINDOW,
            f"{HMM_BURNIN_SESSIONS} sessions of regime burn-in on top of the "
            f"{VOL_WINDOW}-session realized volatility the model reads",
        )
    }
for _col in GARCH_COLS:
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            GARCH_BURNIN_SESSIONS + 1,
            f"{GARCH_BURNIN_SESSIONS} sessions of volatility burn-in per ETF, plus the session "
            "whose return opens the series",
        )
    }
for _col in ffd_cols:
    _first = ffd_features.filter(pl.col(_col).is_not_null())["timestamp"].min()
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            _sessions_before(_first),
            f"the reference series has no observation before {str(_first)[:10]}",
        )
    }

gaps = explain_column_gaps(
    model_based,
    columns=FEATURE_COLS,
    entity="symbol",
    session="timestamp",
    expected=COLUMN_EXPECTATIONS,
)
render_column_gaps(gaps)

# %%
_residual = gaps["residual"].height
print(
    f"{len(FEATURE_COLS)} columns over {model_based.height:,} keys; "
    f"{_residual:,} null value(s) sit where no declaration puts them"
)

# %% [markdown]
# **验收。** 该产物中的所有空值都位于某个模型声明的前缀内，剩余未解释缺失数为零。
#
# 三列市场状态特征来自一条全市场序列，并广播到所有 ETF，因此 85 只基金都缺失相同的 777 个交易时段：其中包括 756 个市场状态预热时段，以及该模型读取的 21 时段已实现波动率窗口。条件波动率按基金拟合，100 只基金各自恰好缺失 505 个交易时段：自身 504 时段预热期，加上收益序列开始所需的一个交易时段。晚上市基金只是在日历时间上更晚完成预热，预热时段数不会更多。分数差分参考序列也是全市场序列，从参考 ETF 上市时开始；HYG 缺失最多，为 318 个交易时段，原因是其上市晚于样本开头，而非拟合失败。没有任何列存在区间内部的空值；这类缺失无法由任何窗口长度解释，也是唯一需要修复、而非声明的情况。
#
# 输出中另外两个数值也需要解释。标签标的范围未声明的 500 个键，是 100 只基金各自最后 5 个交易时段的总数，日期为 2025-12-24 至 2025-12-31：前向收益需要未来 5 个交易时段才能结算，但样本已经结束，因此这些位置有特征而没有标签。特征阶段延伸到最后一个有标签时段之后是正确的，建模阶段会按标签连接。`regime_transition` 被标记的尾部比率也符合其设计：几乎每个交易时段离开当前状态的概率都接近零，只有在少数实际发生状态转换的时段激增，因此分布天然呈长右尾，并非尺度缺陷。与之共享该性质的另外两列 `regime_prob_stress` 和 `regime_log_duration` 均未超出阈值。
#
# 本阶段通过验收。
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **按计划重新拟合，而非在每折内拟合。** 折模型在该折完整训练窗口上估计，再从窗口起点向前运行，因此最早训练行会使用由其未来数年数据估计出的参数。采用“预热、拟合、输出至下次拟合、再用截至该时点的所有数据拟合”的计划后，历史中不会再出现这种情况。
# - **用重新拟合计划取代折来限定估计。** 一旦不再由折决定某行使用的参数，产物就不需要折列：每个资产每个交易时段只对应一个值，无论哪个折读取都相同；不同折结构的标签也不会对某时段的特征定义产生分歧。
# - **在留出边界冻结参数，而非停止输出。** 留出集仍需要特征值，否则最终 Notebook 无法评分。留出集中的特征由其自身收益计算，但使用留出集之前最后一次估计的系数，因此留出数据会影响特征值，却不会用于估计参数。
# - **使用过滤概率，不使用平滑概率。** 固定参数后，模型通常有多种遍历序列的方法，而较准确的方法往往会读取整个序列。应选择只依据过去数据的方法；如果库中方便的默认选项是另一种，它就会产生前瞻信息。
# - **能固定的选择就预先固定，而非从数据中估计。** 差分阶数预先选定，使变换的任何部分都不读取未来数据，从而去除一整类信息泄漏，而不是绕着它调整计划。若某项选择是固定而非拟合得到的，应检验其是否可用——此处通过展示平稳性检验结果来完成，而非直接作出断言。
# - **实际检验性质，而非只作描述。** 所有设计都归结为一个主张：删除某交易时段之后的观测，不会改变该时段的特征值。C.3 节截断序列并重新遍历，直接检查这一点；仅在文字中宣称因果、实际运行却泄漏信息的 Notebook 仍会通过。
# - **报告预热期。** 拟合特征会较晚才开始输出，而空特征在下游某阶段可能被静默填为该特征的均值。每列的首个有效时段会写入输出表和摘要旁文件。
#
# <a id="known-limitations"></a>
#
# ### 已知限制
#
# - **每个交易时段的市场状态特征对所有 ETF 都是同一数值。** 只有与其他跨资产变化的特征交互后，它才能帮助模型排序；单独使用时不包含任何横截面信息，其系数在此是针对面板平均收益测量，而非横截面收益。
# - **估计窗口逐步扩展，而非滚动前移。** 每次重新拟合都读取完整历史，因此结构性突变会永久留在估计结果中，而不会随着时间退出。滚动窗口是另一种选择，驱动器也支持；哪一种适合当前市场，需要通过实证判断，本 Notebook 未回答。
# - **较晚上市的 ETF 在上市前两年没有条件波动率。** 预热期由每只基金自身历史支付，无法提前完成，因此该特征的面板覆盖率会随样本推进而增长。E 节的表格会显示这一点。
# - **留出集使用的参数比其他时段的参数都更旧。** 留出集之前的每个时段，使用的系数至多比其晚一个重新拟合间隔；而留出集全程使用最后一组留出前估计的系数，因此参数会在窗口内逐渐变旧。这是不在封存数据上进行估计所付出的代价。
# - **十个参考序列代表面板中的各类资产。** 这些序列是为覆盖标的范围而选定的，并非由该范围推导；换成其他十个序列，模型读取的特征列也会不同。
# - **评估是单变量的。** 每项特征单独筛查，因此无法说明它们相互之间或相对于第 03 阶段算术特征的增量作用。该比较见 [`05_evaluation`](05_evaluation.ipynb)。
