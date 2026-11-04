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
# <a id="cme-futures-features-that-are-themselves-model-output"></a>
#
# # CME 期货：由模型直接生成的特征
#
# 到目前为止，每个特征都是应用于历史价格的公式。本笔记本构建第二类特征：根据历史价格估计统计模型，再将模型对每个时段的判断作为特征输出。三个模型都从同一指标开始，
# 即期货产品的 **carry**——最早到期合约与其后一个合约之间的价格差；持仓从一个合约展期到下一个时，交易者会因此获得收益或承担成本。
#
# 1. **ARIMA** 根据 carry 的近期变化路径预测下一时段的 carry；每种产品、每个时段各有一个预测值。
# 2. **滚动傅里叶变换** 衡量某种产品的 carry 在过去一年中以哪些周期长度振荡。
# 3. **两状态隐马尔可夫模型** 每个时段读取一个数值——全体持仓的平均 carry——并推断整个持仓组合处于两种市场状态中的哪一种。
#
# 本笔记本读取 CME 原始结算价和 [`02_labels`](02_labels.ipynb) 写入的前向收益标签，并输出一个产物 `features/model_based.parquet`。
#
# **阅读后你将能够**
#
# - 说明为何在全部数据上估计模型、再把输出当作特征，会得到一个当时无人能计算出的数值；并能识别自己代码中的这类错误。
# - 按已声明的计划刷新模型参数，使任一时段的特征值都来自只使用更早时段数据的估计；并理解单靠前向验证周期为何不能做到这一点。
# - 运行隐马尔可夫模型，使某一天的判断只使用当天及更早的数据，不使用之后的数据；并通过实验确认它确实如此。
# - 将生成的特征写入文件，并记录其所依据的价格数据，使后续基于这些特征训练的模型能够说明读取的是哪个版本。
#
# **教材对应内容**：第 9 章第 9.3—9.5 节
#
# **前置要求**：[`02_labels`](02_labels.ipynb)。该笔记本写入本笔记本读取的前向收益文件，下方训练期和评估期也据此文件中的日期划分。
# [`03_financial_features`](03_financial_features.ipynb) 使用相同的原始价格并行运行；第 11 章的模型笔记本会一并读取这两组特征。

# %%
"""CME 期货：时序特征工程。"""

import multiprocessing
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date

# 在导入任何使用进程池的模块之前，将启动方式固定为 fork：Python 3.14 默认使用 forkserver，它会在 ARIMA 遍历启动的每个工作进程中重新执行此脚本。
if multiprocessing.get_start_method(allow_none=True) is None:
    multiprocessing.set_start_method("fork")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from hmmlearn.hmm import GaussianHMM
from plotly.subplots import make_subplots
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
    fit_hmm_kmeans_init,
    refit_boundaries,
    sort_states_by_mean,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 五项设置分别明确了一项读者原本需要猜测的内容。`MAX_PRODUCTS` 和 `MAX_FOLDS` 用于快速冒烟检查，只运行部分工作；此处两者均为零，
# 表示使用完整资产池和全部评估期。
#
# 此处*没有*估计计划。每个拟合模型在首次估计前使用多少历史数据、之后多久刷新一次，属于特征定义的一部分，而不是用来权衡运行时间的设置；
# 因此它们会与特征窗口一起从下方的 `setup.yaml` 读取。`REFIT_EVERY_OVERRIDE` 用于缩减该计划：此处为零，表示“采用 `setup.yaml` 中的声明”；
# 正数则会在本次运行中替换两个已声明的刷新频率。这个名称可避免读者把运行缩减误当成特征定义。

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
SEED = 42
# 要建模的产品数量。零表示全部 30 种；正数表示按列表顺序取前若干种，仅用于快速确认代码可以运行。
MAX_PRODUCTS = 0
# 要解析的前向验证评估期数。零表示全部周期。模型不再按周期拟合，因此该设置只会缩小 F 节的筛查范围和覆盖率表报告的范围；无论如何设置，拟合成本都相同。
MAX_FOLDS = 0
# 每个傅里叶变换读取多少个历史时段：252 个，即一个交易年。只有窗口长到能够包含某个周期多次时，才能测量该周期；因此一年窗口是识别半年周期所需的最短窗口。
FFT_WINDOW = 252
# 作为特征报告强度的两个周期长度，以交易时段计：63 个时段为一个季度，126 个为半年。农业和能源合约的供需都具有这两个季节周期。
FFT_TARGET_PERIODS = [63, 126]
# 对一次检验多个特征进行校正后，F 节声明为显著的特征中所容许的误报比例。
FDR_ALPHA = 0.05
# 设为 0 时保留两个已声明的重新拟合频率。正数会替换它们，快速检查时可用更少的估计次数限制两次遍历，而不缩小资产池：行数和列数保持不变。
# 预热期不会被覆盖——若将其缩短，哪些时段有值就会改变，而下方覆盖率断言检查的正是这一点。
REFIT_EVERY_OVERRIDE = 0

# %% [markdown]
# 另外三项设置来自 `config/setup.yaml`，该文件也配置了 [`03_financial_features`](03_financial_features.ipynb)。资产池包括 30 种产品及其所属板块。
# 两个窗口用于平滑 carry，并将其转换为 z 分数——即 carry 与自身近期均值相差多少个标准差——因此 C 节构建的序列与该阶段以 `carry_zscore_63d` 名称写出的序列相同，
# 只是数据形状不同。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"
STRATEGY_ID = CASE_STUDY_ID
set_global_seeds(SEED)

SETUP = load_setup_config(CASE_STUDY_ID)
PRODUCT_GROUPS = SETUP["universe"]["product_groups"]
ALL_PRODUCTS = [p for products in PRODUCT_GROUPS.values() for p in products]
assert len(ALL_PRODUCTS) == SETUP["universe"]["n_products"], (
    f"setup.yaml declares {SETUP['universe']['n_products']} products, "
    f"product_groups lists {len(ALL_PRODUCTS)}"
)

CARRY_SMOOTHING = int(SETUP["features"]["windows"]["carry_smoothing"])
CARRY_ZSCORE_WINDOW = int(SETUP["features"]["windows"]["carry_zscore"][0])

# 估计计划从配置读取而非手工输入，这样 `setup.yaml` 中解释各计数用途的注释就能与笔记本实际使用的数值放在一起。
MODEL_BASED = SETUP["model_based"]
ARIMA_BURNIN = int(MODEL_BASED["arima"]["burnin"])
ARIMA_REFIT_FREQ = int(MODEL_BASED["arima"]["refit_every"])
ARIMA_ORDER = tuple(int(v) for v in MODEL_BASED["arima"]["order"])
HMM_BURNIN = int(MODEL_BASED["hmm"]["burnin"])
HMM_REFIT_EVERY = int(MODEL_BASED["hmm"]["refit_every"])
HMM_N_STATES = int(MODEL_BASED["hmm"]["n_states"])
if REFIT_EVERY_OVERRIDE:
    ARIMA_REFIT_FREQ = HMM_REFIT_EVERY = REFIT_EVERY_OVERRIDE
    print(f"Reduced run: both refit cadences replaced with {REFIT_EVERY_OVERRIDE}")

# 有两个时段只有一个清算场所提供结算文件，另一个没有；`setup.yaml` 会说明具体时段及原因。此处将它们剔除，避免任何序列跨越资产池中半数产品都没有结算价的日期作差。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in SETUP["universe"].get("excluded_sessions", [])
]

if MAX_PRODUCTS > 0:
    ARIMA_PRODUCTS = ALL_PRODUCTS[:MAX_PRODUCTS]
else:
    ARIMA_PRODUCTS = ALL_PRODUCTS

print(f"Carry is smoothed over {CARRY_SMOOTHING} sessions before anything reads it.")
print(
    f"Its z-score is taken against the previous {CARRY_ZSCORE_WINDOW} sessions of that "
    f"smoothed series."
)
print(f"Modelling {len(ARIMA_PRODUCTS)} of the {len(ALL_PRODUCTS)} products in the universe.")
print("Estimation schedule, in sessions of each model's own series:")
print(f"  ARIMA        burn-in {ARIMA_BURNIN:>4}, refit every {ARIMA_REFIT_FREQ:>3}")
print(f"  carry regime burn-in {HMM_BURNIN:>4}, refit every {HMM_REFIT_EVERY:>3}")

# %% [markdown]
# <a id="the-data-these-models-read"></a>
#
# ## 这些模型读取的数据
#
# 每行对应一种产品、一个到期合约和一个交易时段，并记录该合约的结算价。**产品**是期货合约的标的——例如玉米、黄金、标准普尔 500 指数——
# 每种产品会同时交易多个合约，彼此仅到期时间不同。它们按 `position` 编号：位置 0 是最早到期的合约，即**近月合约**；位置 1 是下一个合约；位置 2 再下一个。

# %%
df = load_cme_futures(products=sorted(ALL_PRODUCTS)).rename(
    {"session_date": "timestamp", "tenor": "position"}
)
df = df.filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))

if MAX_PRODUCTS > 0:
    df = df.filter(pl.col("product").is_in(ARIMA_PRODUCTS))

print(f"Loaded {len(df):,} rows, {df['product'].n_unique()} products")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# 这 30 种产品并非 30 条可以互换的序列，而是由七类各有自身驱动因素的产品组成；下方模型逐个产品拟合，因此读者应记住每种产品所属的类别。
#
# 表中每行对应一个板块：包含的产品、该板块最早开始报价的产品所对应时段、板块内所有产品均已开始报价的时段，以及该板块贡献的近月产品时段数。需要从表中读出两点。
#
# 面板中的产品几乎同时开始。除一个例外外，每个板块的两个日期列都相同；这一例外也解释了为何股指板块的时段数少于任何其他包含四种产品的板块。对照这两个日期列即可找到它。
#
# 时段数的其余差异来自假日日历。各板块并非在同一天休市，因此农业和畜牧业产品在整个面板中的报价时段数，比金融类产品每种少约 100 个。
# 对逐个产品拟合的模型而言，这一影响较小；对 C.3 而言则很大，因为它必须在每个时段对所有产品的 carry 求平均，因此需要决定如何处理未结算的产品。

# %%
_front = df.filter(pl.col("position") == 0)
_sector_of = {p: sector for sector, products in PRODUCT_GROUPS.items() for p in products}
universe_table = (
    _front.with_columns(
        pl.col("product").replace_strict(_sector_of, default="unclassified").alias("sector")
    )
    .group_by(["sector", "product"])
    .agg(pl.col("timestamp").min().alias("product_start"), pl.len().alias("sessions"))
    .group_by("sector")
    .agg(
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("product").n_unique().alias("n_products"),
        pl.col("product_start").min().alias("first_product_quoting"),
        pl.col("product_start").max().alias("all_products_quoting"),
        pl.col("sessions").sum().alias("front_month_sessions"),
    )
    .sort("front_month_sessions", descending=True)
)
universe_table

# %% [markdown]
# <a id="a-why-a-feature-built-from-a-fitted-model-is-a-different-hazard"></a>
#
# ## A. 为什么基于拟合模型构建的特征会带来另一类风险
#
# [`03_financial_features`](03_financial_features.ipynb) 中的特征是公式。3 月 3 日的 63 时段 carry 均值读取截至 3 月 3 日的 63 个时段的 carry，
# 不读取其他数据；因此只需查看公式，就能确定当时是否可以计算出该值。
#
# 本笔记本中的特征不是公式。每个特征都是某个模型的输出，而模型的**参数是根据数据估计的**；这些参数本身也是特征所包含信息的一部分。假设 C 节的隐马尔可夫模型
# 只在全部价格历史上估计一次，然后用来判断 2016 年 3 月 3 日市场处于哪种状态。判断结果取决于模型最终确定的两个状态均值和转移概率，而这些参数是用文件中的全部时段计算的——包括 2023 年。
# 3 月 3 日的公式里没有提到 2023 年；这种依赖是经由参数引入的，使用该数值时并不可见。
#
# 需要准确指出这种错误，正因为它不会自行显现。笔记本运行时没有报错，特征看起来合理，而且与未来收益的相关性高得不应如此——因为特征有一部分是由这些收益构造的。
# 使用这种特征训练的模型会报告策略实际上不可能取得的表现，只有真正尝试交易时才会暴露差距。
#
# 消除该错误的规则可以用一句话概括：**任何决定某时段特征值的参数，都不得使用该时段或更晚时段的数据。** 这条规则包含两个方面，下方会同时落实。
#
# **限定参数的来源。** 这里的两个拟合模型都采用同一方式：**沿时间步进并重新估计。** 先经过预热期，再拟合模型；接下来的 `refit_every` 个时段使用该次拟合结果，
# 随后再用截至当时的全部数据重新拟合。无论附近是否有评估期边界，都不会用某个时段来估计负责描述该时段的模型。
#
# **前向验证期不能代替这一工作；直到 2026-09-04，C.3 中的隐马尔可夫模型一直依赖它完成这项工作。** 若每个周期只在该周期的整个训练窗口上估计一次，再从窗口*起点*开始向前滤波，
# 对评估时段而言具有因果性，对训练时段则没有：八年窗口中最早的训练行，其参数来自自身未来八年的数据；而评估行的参数只来自过去。下游模型因此在一种版本的列上拟合，
# 又在另一种版本上评分。整个过程没有报错，因为同一周期内的行彼此一致，而产物也没有记录估计窗口。C.1 中的 ARIMA 已采用重新估计计划；C.3 现在也如此。限定估计结果的是计划而非周期，
# 因此本笔记本写出的文件完全不包含周期列。
#
# **向前运行拟合好的模型，绝不反向运行。** 即使模型是在训练数据上估计的，*应用*时仍可能偷看未来。针对 3 月 3 日，隐马尔可夫模型可以回答两个不同的问题：
# 根据截至 3 月 3 日的全部数据，最可能的状态是什么；或者根据整个序列，最可能的状态是什么。标准库调用默认回答第二个问题；4 月数据到达后，3 月 3 日的答案也会改变。
# 只有第一个答案是在 3 月 3 日当时就存在的量。C 节会运行第一种方式，并通过删除后续观测、检查结果不变来展示两者差异。
#
# <a id="b-the-periods-and-what-they-are-for"></a>
#
# ## B. 周期及其用途
#
# 此处解析前向验证边界，但它们限定的是 F 节的**筛查**，而不是拟合过程。若在估计时用过的时段上筛查，只能说明特征对历史的拟合程度，无法说明它是否有预测力；
# 因此 F 节只使用评估窗口。限定拟合范围的是上方的估计计划。
#
# 唯一会限定所有拟合过程的边界是留出集起点：越过该边界后，两个模型都不再重新估计；它们会冻结边界前最后一次估计结果，并在整个窗口中沿用。即使周围的预测看起来具有因果性，
# 在留出时段上重新拟合的系数仍然是由留出集估计出的参数。
#
# 这些边界从前向收益文件而非价格文件派生。两者的日期范围不同：前向收益需要后续窗口才能确定，所以标签文件会早于价格文件结束。下游模型笔记本也从标签文件划分周期；
# 因此此处从同一数据框划分，才能保证合并时产物里的周期编号在两侧含义一致。

# %% [markdown]
# 此处解析三项设置，供下方所有内容使用。
#
# **本案例所依据的前向收益。** 该值从配置中读取而非手工输入，因为同一选择要同时决定三项内容：[`02_labels`](02_labels.ipynb) 写出的文件、每对训练与评估窗口之间的间隔，
# 以及 F 节计算相关性时采用的滞后期。
#
# **训练期与评估期之间的间隔。** 在最后一个训练时段作出的决策，要到 `LABEL_HORIZON_SESSIONS` 个时段后才确定结果。若评估期从下一时段开始，
# 模型就会在结果与训练期重叠的日期上评分。因此要让两个窗口相隔这么远。这个做法称为**purging（清除）**，间隔长度由 `LABEL_BUFFER` 设定。
#
# **留出集从何处开始。** 历史末尾的一段数据会被保留起来，不供研究过程中的任何环节读取；这样最后就留有一个周期，可以像首次运行那样检验完成后的策略。
# 该周期的首个时段是 `HOLDOUT_START`。
#
# F 节需要比这更严格的边界。它会依据前向收益对特征评分；日期 `t` 的决策所对应的前向收益跨越 `LABEL_HORIZON_SESSIONS` 个时段，
# 因此要到 `t` 之后这么多个时段才确定。若要在留出集之外观察到该结果，`t` 本身必须比留出集起点提前这么多个时段；因此 F 节可以评分的最后日期是 `LAST_SCORABLE_DECISION_DATE`，
# 并按交易所实际开市的时段计数。

# %%
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
LABEL_HORIZON_SESSIONS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))

label_frame = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
splits = generate_cv_splits(
    label_frame.select("timestamp").unique().sort("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)
if MAX_FOLDS > 0:
    splits = select_folds(splits, range(MAX_FOLDS))


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


_evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = _as_date(_evaluation_config["holdout_start"])
HOLDOUT_END = _as_date(_evaluation_config["holdout_end"])
_sessions = df.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
_pre_holdout = [d for d in _sessions if d < HOLDOUT_START]
LAST_SCORABLE_DECISION_DATE = _pre_holdout[-(LABEL_HORIZON_SESSIONS + 1)]

print(
    f"Predicting {PRIMARY_LABEL}, so training and evaluation are held "
    f"{LABEL_HORIZON_SESSIONS} sessions apart."
)
print(f"{len(splits)} walk-forward periods, most recent first:")
for s in splits:
    print(
        f"  Period {s['fold']}: train {s['train_start']} → {s['train_end']}, "
        f"evaluate {s['val_start']} → {s['val_end']}"
    )
print(
    f"The holdout opens {HOLDOUT_START}. Section F scores no decision after "
    f"{LAST_SCORABLE_DECISION_DATE}, so every outcome it reads is settled before that."
)

# %% [markdown]
# 该图画出五个评估窗口及其前方的间隔。应将它理解为 F 节筛查范围的示意图，而非拟合边界——这里已没有任何内容依靠这些周期来限定拟合。
# 每对柱形之间的间隔就是清除区，长度按标签期限设置，以确保训练时段的结果不会延伸到模型评分窗口中，且任一柱形都不进入阴影标示的留出集。
#
# 各模型读取的序列构建完成后，会另行绘制估计计划：C.1 末尾绘制 ARIMA，C.3 末尾绘制状态链；二者分别依据各自的序列，因为它们的预热期从不同日期开始计算。
#
# **本笔记本写出的文件包含日期落在留出集内的行，这是有意为之。** 下游的留出集评估需要这些时段上的特征值。不得延伸到留出集内的是参数估计，
# 两个模型都不会在那里重新估计：它们都会在边界前最后一个时段停止重估，并在冻结状态下沿用该次估计。E 节会逐列打印各处的填充值情况。

# %%
fig = go.Figure()
_span_style = {
    "Training window": COLORS["blue"],
    "Evaluation window": COLORS["amber"],
}
_seen: set[str] = set()
for split in splits:
    row = f"Period {split['fold']}"
    for kind, (start, end) in (
        ("Training window", (split["train_start"], split["train_end"])),
        ("Evaluation window", (split["val_start"], split["val_end"])),
    ):
        fig.add_trace(
            go.Scatter(
                x=[pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat()],
                y=[row, row],
                mode="lines",
                line={"width": 18, "color": _span_style[kind]},
                name=kind,
                legendgroup=kind,
                showlegend=kind not in _seen,
            )
        )
        _seen.add(kind)

fig.add_vrect(
    x0=pd.Timestamp(HOLDOUT_START).isoformat(),
    x1=pd.Timestamp(df["timestamp"].max()).isoformat(),
    fillcolor=COLORS["neutral"],
    opacity=0.10,
    line_width=0,
    layer="below",
)
fig.add_vline(
    x=pd.Timestamp(HOLDOUT_START).isoformat(), line_dash="dash", line_color=COLORS["negative"]
)
fig.update_layout(
    title=(
        "Each period trains, waits out the label horizon, then evaluates"
        "<br><sup>The gap between the bars is the purge. The dashed rule is where the "
        "holdout opens; the shaded region is held out."
        "<br>These windows bound the screen in section F, not the fits.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=360,
    margin={"l": 90, "t": 110},
)
show_plotly_with_alt(
    fig,
    "Horizontal timeline with one row per period, periods 0 to 4, running from about 2012 to "
    "2025. Each row shows a long dark training window followed, after a visible gap, by a "
    "shorter amber evaluation window; the gap between them is the purge that waits out the label "
    "horizon. The windows step forward period by period. A dashed vertical rule marks where the "
    "holdout opens and a shaded band covers everything after it; no evaluation window reaches "
    "into that band.",
)

# %% [markdown]
# <a id="the-input-all-three-models-read-carry"></a>
#
# ## 三个模型共同读取的输入：carry
#
# Carry 表示近月合约结算价高于次近月合约的幅度，占近月价格的比例，再乘以 12：
#
# $$c_{p,t} = 12 \times \frac{F^{(0)}_{p,t} - F^{(1)}_{p,t}}{F^{(0)}_{p,t}}$$
#
# 其中上标表示合约位置。持有近月合约的交易者必须在它到期前换成下一个合约；这两个合约之间的价差就是换仓时获得的收益或承担的成本。
# 近月合约价格更高时，carry 在 **backwardation** 状态下为正；价格更低时，carry 在 **contango** 状态下为负。
#
# **这里乘以 12 是尺度因子，不是年化率。** 它可以将月度价差换算成年率，本资产池中的四种能源曲线确实每月挂牌合约。其余 26 种按季度或不规则周期挂牌，
# 因此对它们而言，乘以 12 并非正确的年化倍数，数值也不是年化率。所有产品、所有日期乘的都是同一常数，所以不会改变排序或 z 分数；
# 但它不能使国债曲线和原油曲线上的 carry 水平具有相同含义。
#
# 由此得到两个衍生序列。**平滑 carry** 是对 `CARRY_SMOOTHING` 个时段的 carry 取平均，去除模型原本会拟合的日结算噪声。**Carry z 分数**
# 表示平滑后的水平值偏离此前 `CARRY_ZSCORE_WINDOW` 个时段自身均值多少个标准差，因此可以在同一尺度上比较以美元计价的黄金和以美分计价的玉米。
#
# [`03_financial_features`](03_financial_features.ipynb) 以 `carry_zscore_63d` 为名写入相同的 z 分数，但每个合约一行，而非每种产品一行。这里的模型需要每种产品一条序列，
# 因此会从原始价格按相同定义重新计算——两个窗口都读取同一配置——而不是将该文件改形后使用。这就是本笔记本写出的文件将原始价格而非其他特征文件记录为输入的原因。


# %%
def compute_carry(data: pl.DataFrame) -> pl.DataFrame:
    """根据近月和远月合约价格计算 carry 百分比。"""
# 原始（未调整）收盘价：期限结构价差必须读取同一时点各期限的价格水平，而非水平值包含展期历史的比率调整序列。
    front = (
        data.filter(pl.col("position") == 0)
        .select(["product", "timestamp", "raw_close"])
        .rename({"raw_close": "c0_price"})
    )
    second = (
        data.filter(pl.col("position") == 1)
        .select(["product", "timestamp", "raw_close"])
        .rename({"raw_close": "c1_price"})
    )

    carry_df = front.join(second, on=["product", "timestamp"], how="inner")
    carry_df = carry_df.with_columns(
        ((pl.col("c0_price") - pl.col("c1_price")) / pl.col("c0_price") * 12).alias("carry_pct")
    )

# 使用 setup.yaml 声明的窗口计算平滑 carry 和 z 分数。
    carry_df = carry_df.sort(["product", "timestamp"])
    carry_df = carry_df.with_columns(
        pl.col("carry_pct")
        .rolling_mean(window_size=CARRY_SMOOTHING)
        .over("product")
        .alias("carry_smoothed"),
    )
    carry_df = carry_df.with_columns(
        (
            (
                pl.col("carry_smoothed")
                - pl.col("carry_smoothed").rolling_mean(CARRY_ZSCORE_WINDOW).over("product")
            )
            / pl.col("carry_smoothed")
            .rolling_std(CARRY_ZSCORE_WINDOW)
            .over("product")
            .clip(lower_bound=1e-6)
        )
        .clip(lower_bound=-5.0, upper_bound=5.0)
        .alias("carry_zscore")
    )

    return carry_df.select(
        ["product", "timestamp", "carry_pct", "carry_smoothed", "carry_zscore"]
    ).drop_nulls()


carry = compute_carry(df)
print(f"Carry data: {len(carry):,} product-dates")

# %% [markdown]
# ---
#
# <a id="c-the-three-models"></a>
#
# ## C. 三种模型
#
# 下方每个小节都会说明模型推断的内容、参数允许来自哪里，并以实际运行的断言结束——它不是声称窗口合规的注释，而是未通过时会令笔记本失败的检查。
#
# <a id="c1-arima-what-carry-does-next"></a>
#
# ### C.1 ARIMA：carry 接下来如何变化
#
# 期限结构变化缓慢，因此今天的 carry z 分数包含关于明天的信息。ARIMA 是这类序列的标准模型：它将下一时段的值表示为近期值和近期预测误差的加权和，
# 并估计这些权重。它的三个阶数说明分别使用多少项：`p` 个历史值、`q` 个历史误差，以及在序列呈漂移而非均值回复时先作 `d` 阶差分。
#
# 阶数在 `setup.yaml` 中声明，而非每次重新拟合时搜索；下方单元格给出了这样设定的测量依据。计划中只重新估计权重；`p`、`d` 和 `q` 保持不变，
# 所以每个区块中的预测含义一致。这里不包含季节项，因为本案例关注的季节性会在 C.2 中直接衡量。
#
# **为何输出的每个值都是预测值，而非拟合值。** 一次调用会逐时段遍历每种产品的全部历史：每一步中，模型读取截至该时段的历史并预测下一时段。
# 因此，某时段的输出是在该时段发生前作出的预测，其背后的权重每隔 `ARIMA_REFIT_FREQ` 个时段重新估计一次。输出中没有任何原位拟合值。
# 只有累积足够历史后才能开始遍历，因此每种产品历史开头的 `ARIMA_BURNIN` 个时段都没有值。
#
# 两个特征分别是预测值本身 `arima_carry_forecast`，以及预测误差 `arima_carry_residual`——实际 z 分数减去预测值。残差较大表示 carry 的变化并非其近期路径所暗示。

# %% [markdown]
# 每种历史数据足够长的产品都会纳入同一次调用，并以产品和日期为键构成长表。该库会将这些序列分配到多个核心上并行遍历。
# 它与 [`10_uncertainty_features`](../../09_model_based_features/10_uncertainty_features.ipynb) 使用同一前向遍历程序，控制程序的两个设置——预热期和重新拟合频率——
# 来自 `setup.yaml` 中 `model_based.arima` 的声明。

# %%
_carry_ts_dtype = carry.schema["timestamp"]


# %% [markdown]
# carry 数据框中的时间戳类型为 `pl.Date`，因此以 Python 日期对象书写的边界会被转换为列本身的数据类型；这使包含式上界能够覆盖最后一个时段。


# %%
def _date_lit(value) -> pl.Expr:
    """将 Python 日期或时间戳转换为 carry 数据框的时间戳类型。"""
    return pl.lit(pd.Timestamp(value).date()).cast(_carry_ts_dtype)


# %% [markdown]
# **每种产品在完整历史上只走一次，而非每个周期单独走一次。**
#
# 周期不限定该模型。它每隔 `ARIMA_REFIT_FREQ` 个时段便使用截至当时的全部数据重新估计，因此某个时段的预测只由更早时段拟合出的权重生成，无论附近是否有周期边界。
# 这就是 A 节所述的计划，C.3 中的隐马尔可夫模型也采用同样计划，所以不会重复复制预测值。文件中每种产品、每个时段只有一个值。
#
# 按周期切分遍历既无收益，又有两项代价。交叉验证调用对所有序列共用一个 `n_windows`，并以最短序列校验；因此每个周期单独调用一次，就会为每个周期单独确定遍历长度。
# RTY 于 2017-07-10 开始挂牌，是五个周期中最短的合格序列。其他产品都会被截断到 RTY 的长度，预测值落在各自窗口末端；无论周期原本起于何时，每个周期的 ARIMA 都会从 2018 年开始，
# 包括 2015 年开启的周期。最后一个周期的训练行中，模型拟合时声明要使用的特征有 99.87% 为空。第二项代价不那么明显：每个周期都要重新支付一年的预热期，而不是只支付一次。
#
# Carry 在早期并不稀疏。对全部 30 种产品而言，从 2011 年起其非 null 比例达到 99.3%；那样的缺口会由调用方式造成。
#
# 每种产品只遍历一次也**比每个周期各走一次更省计算**。五个周期彼此重叠——最近的覆盖 2015 至 2023 年，最早的覆盖 2011 至 2019 年——因此按周期预测会重复生成相同产品日期的结果，
# 最多重复五次，之后再只保留一次。在此面板上，单次遍历产生 86,204 个预测值，按周期遍历则产生 123,870 个。

# %% [markdown]
# <a id="the-order-is-declared-not-searched-for"></a>
#
# ### 阶数由配置声明，而非搜索确定
#
# 阶数从 `setup.yaml` 读取，而非每次重新拟合时，根据当时可用历史逐步搜索得分最高的 `(p, d, q)`。这是模型本身的选择，而非周边代码的选择，因此这里给出作出该决定的测量依据。
#
# 在 30 种符合条件的产品上各抽取 8 个重新拟合截点，共搜索 240 次阶数组合。自动选择得到 **34 种不同阶数组合**，而且**没有任何产品在整个遍历过程中保持同一阶数**。
# 最常见的是 `(2,0,1)`，占搜索次数的 11.7%；`(2,0,2)` 则占 10.4%。最稳定的产品也只在 8 个截点中的 6 个采用同一阶数，其余产品变化更多。
#
# 在同一序列不断扩大的窗口上，阶数几乎每个月都变化，说明信息准则追踪的是样本本身，而非识别出了稳定结构。这也会使每个区块中的 `arima_carry_forecast` 含义不同，
# 从而破坏跨章节比较：不同产品的预测，或同一产品在两个周期中的预测，将不再由同一个模型生成。
#
# `(2,0,1)` 是众数选择，也是两个无法区分的阶数中更简约的一个。差分阶数并非搜索结果：carry 已是截断在正负 5 之间的滚动 z 分数，输入模型前已经平稳，
# 因此根据输入的构造方式取 `d=0`。240 次搜索中有 199 次得到相同结果；另外 41 次对有界序列进行了过度差分。


# %%
def _arima_fit(train: np.ndarray):
    """按 `setup.yaml` 声明的阶数估计一个区块的系数。"""
    with warnings.catch_warnings():
        # 短区块上的收敛提示属于预期情况，由遍历自身的预热期处理；若拟合确实失败，则会抛出异常并停止遍历。
        warnings.simplefilter("ignore")
        return ARIMA(train[:, 0], order=ARIMA_ORDER).fit()


def _arima_apply(fitted, prefix: np.ndarray) -> np.ndarray:
    """使用该区块估计的系数，对前缀序列逐时段进行单步预测。"""
    return arima_one_step_forecast(fitted, prefix).reshape(-1, 1)


def _arima_one_product(payload: tuple[str, np.ndarray, np.ndarray, int]) -> pl.DataFrame:
    """遍历单个产品的序列。定义在模块顶层且可 pickle，以便在工作进程中运行。"""
    product, values, dates, frozen_after = payload
    forecast = walk_forward_feature(
        values.reshape(-1, 1),
        timestamps=dates,
        burnin=ARIMA_BURNIN,
        refit_every=ARIMA_REFIT_FREQ,
        fit=_arima_fit,
        apply=_arima_apply,
        n_features=1,
        freeze_after=frozen_after,
    )[:, 0]
    return pl.DataFrame(
        {
            "timestamp": dates,
            "product": [product] * len(dates),
            "arima_carry_forecast": forecast,
            "arima_carry_residual": values - forecast,
        }
    )


# %% [markdown]
# 只需一次遍历，而非两次。若在 `HOLDOUT_START` 处截断遍历，留出集内就没有任何输出；而下游的留出集评估需要每个留出时段都有值，
# 因此这种做法需要再遍历一次留出集，并关闭重新拟合。
#
# `freeze_after` 用一个参数表达了这一区别。遍历覆盖整个序列，包括留出时段；越过留出集之前的最后一个时段后，遍历停止重新估计，并继续应用上一次拟合的结果。
# 不得进入留出集的是*参数估计*——在留出时段重新拟合的系数就是在留出集上估计的参数，无论其周围的预测看起来多有因果性；防止这种情况靠的是冻结参数，而非截断输入。
# 每个预测仍只依据其自身日期之前的 carry；这是 `arima_one_step_forecast` 保证的性质，也是 A 节的要求。


# %%
def _arima_walk() -> pl.DataFrame:
    """为每种产品的完整历史逐时段生成 ARIMA 单步前向预测。"""
    full = (
        carry.filter(pl.col("product").is_in(ARIMA_PRODUCTS))
        .drop_nulls(subset=["carry_zscore"])
        .sort(["product", "timestamp"])
    )
    empty = pl.DataFrame(
        schema={
            "timestamp": pl.Date,
            "product": pl.String,
            "arima_carry_forecast": pl.Float64,
            "arima_carry_residual": pl.Float64,
        }
    )

    # 资格根据留出集之前的历史衡量，因为参数估计只允许使用这部分数据：若某产品的 carry 到留出集内才开始出现，那么无论其历史总长度如何，都没有可用于拟合的数据。
    development = full.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
    lengths = development.group_by("product").len().sort("len")
    required = ARIMA_BURNIN + 30
    eligible = lengths.filter(pl.col("len") >= required)
    excluded = lengths.filter(pl.col("len") < required)
    if excluded.height:
        # 按产品名称筛选，而非按数量截取。缺少某种产品会改变该特征的覆盖范围；直到 2026-08-23，这种排除都不会显式报告。
        listed = ", ".join(f"{row[0]} ({row[1]})" for row in excluded.iter_rows())
        print(f"  excluded, under {required} carry sessions before the holdout: {listed}")
    if not eligible.height:
        print("  no eligible products")
        return empty

    payloads = []
    for product in sorted(eligible["product"].to_list()):
        series = full.filter(pl.col("product") == product)
        dates = series["timestamp"].to_numpy()
        values = series["carry_zscore"].to_numpy()
        # `_date_lit` 会构造表达式，与 Series 运算后仍得到表达式，而非布尔掩码；遍历冻结的位置由计数结果本身决定。
        frozen_after = int(series.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START)).height)
        payloads.append((product, values, dates, frozen_after))

    # 每种产品调用一次，并分配到多个进程。各产品的拟合彼此独立；若顺序运行，49 分钟后仍未完成，而整个笔记本过去只需 19 分钟。
    # 此处明确指定 fork 上下文，而不依赖默认值，因为 Python 3.14 默认使用 forkserver；它会重新导入父模块，无法访问笔记本内核中定义的函数。
    workers = max(1, min(len(payloads), (os.cpu_count() or 2) - 1))
    print(f"  fitting {len(payloads)} products across {workers} processes", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        frames = list(pool.map(_arima_one_product, payloads))

    walked = pl.concat(frames).sort(["product", "timestamp"])
    emitted = walked.drop_nulls(subset=["arima_carry_forecast"])
    print(
        f"  {len(payloads)} products fitted, {len(emitted):,} forecasts across "
        f"{len(walked):,} product-sessions",
        flush=True,
    )
    return walked


arima_t0 = time.time()
arima_pl = _arima_walk()
if arima_pl.height and arima_pl["timestamp"].dtype != pl.Date:
    arima_pl = arima_pl.with_columns(pl.col("timestamp").cast(pl.Date))
arima_elapsed = time.time() - arima_t0

# %%
if arima_pl.height:
    print(
        f"\nARIMA total: {len(arima_pl):,} rows across "
        f"{arima_pl['product'].n_unique()} products in {arima_elapsed:.0f}s"
    )
else:
    print("No ARIMA results generated")

# %% [markdown]
# **核对输出行的日期，以及各周期实际收到的内容。**
#
# 日期检查针对的是边界，而非周期。留出集之前的行来自常规遍历；留出集内的行来自冻结尾段，而且必须存在，因为留出集评估要读取它们——本节改写正是为了修复留出集为空的问题；
# 如果检查只禁止出现留出日期的数值，那么完全不输出任何值也会轻易通过。
#
# 这些检查都无法证明权重来自哪里，任何针对输出数据框的断言也做不到，因为权重不在数据框中。限定权重来源的是调用结构——每次重新拟合只读取一个在后续预测时段之前结束的前缀——
# 以及 `_arima_walk` 对输入应用的留出边界。
#
# 接着检查覆盖率，**覆盖每个周期的两个窗口**。直到 2026-08-23，此处只报告评估窗口；而模型在另一个训练窗口上拟合——因此每次运行时此处的数字都很正常，
# 最早周期的训练行中同一特征却有 99.87% 为空。读取模型并未拟合的窗口来做覆盖率诊断，不能作为拟合情况的证据。`rules/notebook-standards.md` 的 C16 现已要求同时检查两个窗口，
# 本单元格正是促成该条款的原因。

# %%
if len(arima_pl) > 0:
    _key = arima_pl.select(pl.struct("product", "timestamp").is_duplicated().sum()).item()
    assert _key == 0, f"{_key} duplicate (product, timestamp) rows in the ARIMA frame"

    _holdout_window = arima_pl.filter(pl.col("timestamp") >= _date_lit(HOLDOUT_START))
    assert _holdout_window.height > 0, (
        "nothing was emitted inside the holdout window, so a holdout retrain would fit "
        "this column on nulls"
    )
    assert _holdout_window["arima_carry_forecast"].null_count() == 0, (
        "a holdout-dated row carries no forecast"
    )
    assert _holdout_window["timestamp"].max() <= HOLDOUT_END, (
        "a row was emitted past the end of the holdout window"
    )
    _pre = arima_pl.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
    print(
        f"One walk over {arima_pl['product'].n_unique()} products: "
        f"{_pre.drop_nulls('arima_carry_forecast').height:,} forecasts before the holdout "
        f"opens {HOLDOUT_START}, and {_holdout_window.height:,} inside it from "
        f"{_holdout_window['timestamp'].min()} to {_holdout_window['timestamp'].max()}, on "
        f"coefficients estimated before the boundary."
    )
    print("Product-sessions carrying an ARIMA value, per period, in each window:")
    for split in splits:
        for window, start_date, end_date in (
            ("train", split["train_start"], split["train_end"]),
            ("valid", split["val_start"], split["val_end"]),
        ):
            _in = (pl.col("timestamp") >= _as_date(start_date)) & (
                pl.col("timestamp") <= _as_date(end_date)
            )
            quoted = carry.filter(_in).height
            covered = arima_pl.filter(_in).drop_nulls("arima_carry_forecast").height
            print(
                f"  period {split['fold']} {window}: {covered:>7,} of {quoted:>7,} quoted "
                f"({100 * covered / max(quoted, 1):5.1f}%)"
            )

# %% [markdown]
# **图中按各序列展示了本次遍历实际采用的计划。** 灰色区间是每种产品在首次预测前经历的预热期；蓝色区间表示每隔 `ARIMA_REFIT_FREQ` 个时段重新选择阶数和权重；
# 分界线之后的琥珀色区间是留出集，在此区间内沿用边界前最后一次估计结果并保持冻结。产品挂牌日期不同，因此每种产品的预热期结束时段也不同，图中各行不会对齐；
# 对照 B 节评估窗口时，应查看最短序列所在行。

# %%
if arima_pl.height:
    _arima_schedule = (
        carry.filter(pl.col("product").is_in(arima_pl["product"].unique().to_list()))
        .filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
        .drop_nulls(subset=["carry_zscore"])
        .group_by("product")
        .agg(
            pl.len().alias("pre_holdout_sessions"),
            pl.col("timestamp").min().alias("first_session"),
        )
        .with_columns(
            (pl.col("pre_holdout_sessions") - ARIMA_BURNIN).alias("forecasts"),
            (
                (pl.col("pre_holdout_sessions") - ARIMA_BURNIN + ARIMA_REFIT_FREQ - 1)
                // ARIMA_REFIT_FREQ
            ).alias("estimates"),
        )
        .sort("pre_holdout_sessions")
    )
    print(
        f"ARIMA burn-in {ARIMA_BURNIN}, refit every {ARIMA_REFIT_FREQ}: "
        f"{_arima_schedule['estimates'].sum():,} estimates over "
        f"{_arima_schedule['forecasts'].sum():,} forecasts, "
        f"{_arima_schedule['estimates'].min()} to {_arima_schedule['estimates'].max()} "
        f"per product."
    )
    _arima_schedule.head(5)

# %% [markdown]
# ---
#
# <a id="c2-a-rolling-fourier-transform-which-cycles-carry-is-running-at"></a>
#
# ### C.2 滚动傅里叶变换：carry 正在哪些周期上变化
#
# 谷物每年在同一时节收获，取暖需求也在每个冬季达到峰值，因此持有玉米或天然气仓位的成本并非每个月都相同。Carry 会继承这种周期性。
# 傅里叶变换可以识别这些周期：它将一段序列改写为不同长度波形的总和，并报告每种波形解释了多少序列变动。通常将该数值称为相应周期长度上的**功率**。
#
# 对此前 `FFT_WINDOW` 个时段的变换，会为每种产品、每个时段生成五个数值：
#
# - `fft_dominant_period`——功率最大的波形长度，以时段数表示。接近 252 表示产品遵循年周期；接近 21 则表示其变化按月发生，很可能根本不是季节性变化。
# - `fft_energy_63d` 和 `fft_energy_126d`——总功率中落在 `FFT_TARGET_PERIODS` 所声明的两个周期长度上的占比，即季度和半年周期。
# - `fft_spectral_entropy`——功率在不同波长上的分散程度。熵低表示某个周期占主导，序列接近周期性；熵高表示功率分散、没有突出周期，这是噪声的典型表现。
# - `fft_spectral_energy`——总功率，衡量序列在整个窗口中的总体变化幅度，并为前三个占比提供背景。


# %% [markdown]
# 对一个窗口进行变换。首先减去窗口自身的均值，因为变换会把序列中的平坦部分——无限长的波形——报告为最大分量；这只能说明 carry 的平均值为负，并不代表存在周期。
# 因此所有汇总结果都同样排除这一分量。



# %%
def _fft_window_features(segment: np.ndarray, target_periods: list[int]) -> dict[str, float]:
    centered = segment - segment.mean()
    fft_vals = np.fft.rfft(centered)
    power = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(len(segment))
    total_power = np.sum(power[1:])

    output = {
        "total_power": float(total_power),
        "dominant_period": float("nan"),
        "spectral_entropy": float("nan"),
    }
    for period in target_periods:
        output[f"energy_{period}d"] = float("nan")

    if len(power) <= 1 or total_power <= 0:
        return output

    dom_idx = np.argmax(power[1:]) + 1
    if freqs[dom_idx] > 0:
        output["dominant_period"] = float(1.0 / freqs[dom_idx])

    p_norm = power[1:] / total_power
    p_norm = p_norm[p_norm > 0]
    output["spectral_entropy"] = float(-np.sum(p_norm * np.log(p_norm)))

    for period in target_periods:
        target_freq = 1.0 / period
        freq_idx = np.argmin(np.abs(freqs - target_freq))
        low_idx = max(1, freq_idx - 1)
        high_idx = min(len(power), freq_idx + 2)
        output[f"energy_{period}d"] = float(np.sum(power[low_idx:high_idx]) / total_power)
    return output


# %% [markdown]
# 窗口每次滑动一个时段，每个结果都写在窗口结束*之后*的那个索引位置，因此时点 `t` 的值绝不会读取时点 `t` 的观测。



# %%
def rolling_fft_features(
    signal: np.ndarray,
    window: int = 252,
    target_periods: list[int] | None = None,
) -> dict[str, np.ndarray]:
    if target_periods is None:
        target_periods = [63, 126]

    n = len(signal)
    spectral_energy = np.full(n, np.nan)
    dominant_period = np.full(n, np.nan)
    spectral_entropy = np.full(n, np.nan)
    freq_energies = {p: np.full(n, np.nan) for p in target_periods}

    for t in range(window, n):
        window_stats = _fft_window_features(signal[t - window : t], target_periods)
        spectral_energy[t] = window_stats["total_power"]
        dominant_period[t] = window_stats["dominant_period"]
        spectral_entropy[t] = window_stats["spectral_entropy"]
        for period in target_periods:
            freq_energies[period][t] = window_stats[f"energy_{period}d"]

    result = {
        "fft_spectral_energy": spectral_energy,
        "fft_dominant_period": dominant_period,
        "fft_spectral_entropy": spectral_entropy,
    }
    for period, energy in freq_energies.items():
        result[f"fft_energy_{period}d"] = energy
    return result


# %% [markdown]
# 每次处理一种产品的完整历史。这种变换是 C 节中的例外：它不估计任何参数。ARIMA 拟合权重，C.3 的模型拟合状态均值和转移概率，因此二者都受重新拟合计划约束；
# 对窗口作变换只是对其中数值进行固定计算，不涉及任何参数。因此可以像滚动均值一样在完整历史上运行一次；同时其窗口只回看过去，所以任一时段的值都不会读取未来数据。


# %%
fft_results = []

for product in ARIMA_PRODUCTS:
    prod_carry = (
        carry.filter(pl.col("product") == product)
        .sort("timestamp")
        .drop_nulls(subset=["carry_pct"])
    )
    if len(prod_carry) < FFT_WINDOW + 50:
        continue

    signal = prod_carry["carry_pct"].to_numpy()
    dates = prod_carry["timestamp"].to_list()

    fft_out = rolling_fft_features(signal, window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS)

    prod_df = pl.DataFrame({"timestamp": dates, "product": product, **fft_out})
    fft_results.append(prod_df)
    valid_count = prod_df.drop_nulls(subset=["fft_spectral_energy"]).height
    print(f"  {product}: {valid_count} valid FFT observations")

# %% [markdown]
# 每种产品、每个时段一个值，整个数据框也仅包含这些值。直到 2026-09-04，这些值还会按周期复制，因为周期编号属于下游模型执行连接时使用的键，
# 每个特征都必须带有该编号。由于这里没有参数估计，各份副本完全相同；复制它们只是为了满足一个如今已不再包含周期编号的键。


# %%
if fft_results:
    fft_pl = pl.concat(fft_results)
    fft_base = fft_pl
    print(f"\nSpectral features computed on {len(fft_pl):,} distinct product-sessions")
else:
    fft_pl = pl.DataFrame(
        schema={
            "timestamp": pl.Date,
            "product": pl.String,
            "fft_spectral_energy": pl.Float64,
            "fft_dominant_period": pl.Float64,
            "fft_spectral_entropy": pl.Float64,
            "fft_energy_63d": pl.Float64,
            "fft_energy_126d": pl.Float64,
        }
    )
    fft_base = fft_pl
    print("No FFT results generated")

# %% [markdown]
# **检查窗口是否只读取过去。** 由于这里没有模型参数，变换读取未来的唯一途径就是窗口本身；切片索引只要偏一位就足以造成问题。重新计算比重读代码更能确定这一点：
# 删除日期 `t` 之后的所有观测，变换剩余数据，然后检查 `t` 时点的值是否保持完全相同。

# %%
if fft_results:
    probe_product = fft_base["product"][0]
    probe_signal = (
        carry.filter(pl.col("product") == probe_product)
        .sort("timestamp")
        .drop_nulls(subset=["carry_pct"])["carry_pct"]
        .to_numpy()
    )
    probe_t = FFT_WINDOW + 100
    full_pass = rolling_fft_features(
        probe_signal, window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS
    )
    truncated = rolling_fft_features(
        probe_signal[: probe_t + 1], window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS
    )
    for key in full_pass:
        assert np.isclose(full_pass[key][probe_t], truncated[key][probe_t], equal_nan=True), key
    print(
        f"Recomputation agrees: for {probe_product} at session {probe_t}, deleting the "
        f"{len(probe_signal) - probe_t - 1} observations that come after it leaves every "
        f"one of its spectral values unchanged."
    )

# %% [markdown]
# ---
#
# <a id="c3-a-hidden-markov-model-which-of-two-states-the-book-is-in"></a>
#
# ### C.3 隐马尔可夫模型：整个持仓组合处于哪种状态
#
# 前两个模型逐个考察产品；这个模型考察整个持仓组合：每个时段的输入是一个数值，即 30 种产品的平均 carry。
#
# **隐马尔可夫模型**假设序列由一个系统生成，该系统在任一时刻都处于少数几种状态之一，每种状态产生的观测都有自身均值和离散度，并以固定概率在状态间切换。
# 这些状态是隐藏的，因为它们不会被直接观测到——只能观测到它们产生的数值；拟合模型就是仅依据这些观测，估计各状态的均值、离散度和切换概率。
#
# 此处使用两种状态，分别对应期限结构的两种形态。一种状态下，近月合约结算价高于次近月合约，因此多头持仓展期时会获得价差收益；这就是 **backwardation**，carry 为正。
# 另一种状态下，次近月合约价格更高，因此同样的展期操作需要支付价差；这就是 **contango**，carry 为负。
#
# 输出两个特征：`hmm_carry_regime_prob` 表示整个持仓组合处于高 carry 状态的概率；`hmm_regime_duration` 表示概率更高的状态已连续维持多少个时段。
#
# **两点都必须处理正确，而且它们是不同的问题。** 参数按计划重新估计，每次估计只读取它随后负责描述的时段之前的数据。状态概率则通过模型*前向*运行得到——
# 某个时段的答案使用该时段和此前的全部时段，不使用之后的数据。库自带的 `predict_proba` 回答的是另一个问题：以整个序列为条件；几个月之后的数据到达时，
# 它对某个时段的判断也会改变。这个量在当时并不存在，不能作为特征。下方会分别用断言检查这两点。
#
# 其他拟合隐马尔可夫模型的案例也共享三项实现，位于 `case_studies/utils/temporal.py`：从 k-means 划分开始 EM 拟合、下方的状态排序规则，以及前向递推。
# 尤其是前向递推会调用 `hmmlearn` 的私有部分；将其编写并说明一次，比复制到每个需要它的笔记本中更合适。

# %% [markdown]
# **两次拟合得到相同数值。** 参数估计仅使用一个线程。随机种子固定抽取哪个随机数，但不固定运算顺序：k-means 会并行累加距离，浮点加法不满足结合律，
# 因此多线程拟合得到的初始均值在末位不同，EM 又会把这一差异传递到转移概率中。固定为单线程后，两次运行本笔记本会产生相同的特征值——这正是 E 节内容指纹所要表达的性质。


# %% [markdown]
# **为两种状态赋予稳定标识。** EM 会按其收敛时的任意顺序返回状态；如果没有排序规则，同一个拟合状态在一次估计中可能是状态 0，在下一次估计中却成为状态 1，
# 以状态命名的特征在序列不同位置就会代表不同含义。排序规则必须与特征名称表达的含义一致：`hmm_carry_regime_prob` 是*高 carry* 状态的概率，
# 因此按估计出的平均 carry 排序，较低的状态在前。D 节会绘制各次估计中的两个均值，以便检查该排序。

# %% [markdown]
# <a id="building-the-one-number-per-session-the-model-reads"></a>
#
# #### 构建模型每个时段读取的唯一数值
#
# 对整个资产池的 carry 求平均听起来简单，实际并非如此。每个时段都必须由相同产品参与平均，否则数值会因参与产品集合变化而改变，而非因为 carry 本身变化。
# 这个交易所的不同板块采用不同假日日历：金属市场休市时，谷物仍照常结算；若仅对恰好有结算数据的产品求平均，结果就会跳动，而这与期限结构毫无关系。
#
# 因此，某产品当期未结算时，会在 `HOLD_LAST_SETTLE_SESSIONS` 个时段内沿用其最近一次结算时的 carry；只以前值填充后续时段，绝不用后值回填较早时段。
# 若缺席时间超过该长度，或产品尚未开始交易，则不将其纳入该时段的平均值，而不会用过时数值代替。
#
# 这种沿用方法只能覆盖部分缺失，下方单元格会衡量其覆盖范围：缺席次数、符合假日解释的单时段休市缺口数量、最长缺口持续时间，以及两时段沿用能够填补的产品缺席时段占比。
# 沿用规则无法覆盖的部分会使参与平均的产品数减少，下方也会打印每个时段的参与产品数。
#
# 这些测量结果用于设定 `HOLD_LAST_SETTLE_SESSIONS`，因此只在留出集之前的时段上计算。若根据留出集选择常数，那么无论后续代码如何使用它，
# 该参数都是在留出集上估计的。模型读取的观测序列也会出于同样原因在同一边界截止。

# %%
HOLD_LAST_SETTLE_SESSIONS = 2  # 最近一次结算值可沿用的时段数

pre_holdout_carry = carry.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
_carry_sessions = (
    pre_holdout_carry.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
)
_session_index = {d: i for i, d in enumerate(_carry_sessions)}
_absence_runs = []
for (_product,), _product_rows in pre_holdout_carry.group_by("product"):
    _seen = np.sort(np.array([_session_index[d] for d in _product_rows["timestamp"].to_list()]))
    _gaps = np.diff(_seen) - 1
    _absence_runs.extend(int(g) for g in _gaps[_gaps > 0])
_absence_runs = np.array(_absence_runs)
_missing_cells = int(_absence_runs.sum())
_held_cells = int(np.minimum(_absence_runs, HOLD_LAST_SETTLE_SESSIONS).sum())

print(
    f"A product goes missing mid-history {len(_absence_runs):,} times, over "
    f"{_missing_cells:,} product-sessions of "
    f"{len(_carry_sessions) * pre_holdout_carry['product'].n_unique():,}."
)
print(
    f"  gone for one session: {(_absence_runs == 1).sum():,}   "
    f"two: {(_absence_runs == 2).sum():,}   "
    f"longer: {(_absence_runs > 2).sum():,}   longest: {_absence_runs.max()} sessions"
)
print(
    f"Holding the last settlement for {HOLD_LAST_SETTLE_SESSIONS} sessions covers "
    f"{_held_cells:,} of the {_missing_cells:,} missing product-sessions "
    f"({100 * _held_cells / _missing_cells:.0f}%)."
)

# %% [markdown]
# 平均值本身：覆盖每种产品和每个时段，按规则将此前结算值沿用到后续时段，并对当时可用的数值求均值。


# %%
_basket_grid = (
    pre_holdout_carry.select("timestamp")
    .unique()
    .join(pre_holdout_carry.select("product").unique(), how="cross")
)
held_carry = (
    _basket_grid.join(pre_holdout_carry, on=["product", "timestamp"], how="left")
    .sort(["product", "timestamp"])
    .with_columns(pl.col("carry_pct").forward_fill(limit=HOLD_LAST_SETTLE_SESSIONS).over("product"))
)


def _portfolio_series(source: pl.DataFrame) -> pl.DataFrame:
    """对完整产品网格应用沿用规则后，每个时段生成一个 carry 观测值。"""
    grid = source.select("timestamp").unique().join(source.select("product").unique(), how="cross")
    held = (
        grid.join(source, on=["product", "timestamp"], how="left")
        .sort(["product", "timestamp"])
        .with_columns(
            pl.col("carry_pct").forward_fill(limit=HOLD_LAST_SETTLE_SESSIONS).over("product")
        )
    )
    return (
        held.group_by("timestamp")
        .agg(
            pl.col("carry_pct").mean().alias("portfolio_carry"),
            pl.col("carry_pct").is_not_null().sum().alias("products_in_basket"),
        )
        .sort("timestamp")
        .drop_nulls()
    )


portfolio_carry = _portfolio_series(pre_holdout_carry)

# 同一序列，不作截断。遍历读取的正是这条序列，因为留出集中的每个时段都需要一个值。不得进入留出集的是参数**估计**；这由 `freeze_after` 控制，而非截断输入：
# 经过留出集之前的最后一个时段后，遍历停止重新估计，并继续应用最近一次拟合结果。
# `HOLD_LAST_SETTLE_SESSIONS` 仍在上方截断后的序列上衡量，因为若通过查看留出集选择常数，该参数就是在留出集上估计的。
portfolio_carry_full = _portfolio_series(carry)
assert portfolio_carry_full.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START)).equals(
    portfolio_carry
), (
    "the uncut portfolio series disagrees with the cut one before the holdout opens, so the "
    "holdout period would be filtered over a different history than it was estimated on"
)

print(f"The model reads one observation on each of {len(portfolio_carry):,} sessions.")
print(
    f"Products behind each of those averages: "
    f"{portfolio_carry['products_in_basket'].min()} at the thinnest, "
    f"{portfolio_carry['products_in_basket'].max()} at the fullest, "
    f"median {portfolio_carry['products_in_basket'].median():.0f} of {len(ALL_PRODUCTS)}."
)

# %% [markdown]
# 当前状态已连续维持多少个时段，从窗口的首个时段开始按时间顺序向前计数：


# %%
def _regime_duration(test_states: np.ndarray) -> np.ndarray:
    duration = np.zeros(len(test_states))
    duration[0] = 1
    for t in range(1, len(test_states)):
        if test_states[t] == test_states[t - 1]:
            duration[t] = duration[t - 1] + 1
        else:
            duration[t] = 1
    return duration


# %% [markdown]
# **按照 `setup.yaml` 声明的计划，对整个序列只遍历一次。** 最初的 `HMM_BURNIN` 个时段用于首次估计，不输出特征值。之后，每隔 `HMM_REFIT_EVERY` 个时段，
# 都会使用截至当时的全部数据重新估计状态链；每次估计负责生成从该次估计到下次估计之间各时段的值。任何时段都不会被用于估计描述自身的状态链。
#
# 每次都会对整个历史前缀运行滤波器，而不是在区块边界重新启动。滤波概率是对截至当时所有观测的持续汇总，因此若在此处重启，区块首个时段的汇总将没有任何历史依据；
# 使用当前参数从序列起点运行，并只保留该区块的行，才会得到读者当时能够获得的值，也就是按计划刷新的状态链给出的结果。
#
# `freeze_after` 是留出集之前最后一个时段的索引。越过该位置后，遍历停止重新估计，并持续应用最近一次估计结果；因此留出集内有特征值，但不参与参数估计。
# C.1 的 ARIMA 遍历也遵循同一区分；共享驱动器将此规则同时用于二者，而不是由各小节分别进行第二次遍历。
#
# **此处取代了每个周期单独拟合一次的做法。** 旧做法会在每个周期的整个训练窗口上估计状态链，再从该窗口的*起点*开始向前滤波；因此，八年窗口中最早的训练行携带的参数，
# 是用它们自身未来八年的数据估计的，而评估行携带的参数则只用过去数据估计。A 节说明了为何这一问题不会触发任何报错。


# %%
def hmm_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
    """在一个窗口上估计状态链，并按拟合后的平均 carry 对状态排序。

    `order` 按升序排列，因此 `order[1]` 对应较高 carry 的状态，也就是 `hmm_carry_regime_prob` 所命名的状态。EM 会按其收敛时的任意顺序返回状态；
    如果没有这条规则，同一个拟合状态在一次估计中可能对应状态 0，在下一次估计中却对应状态 1，导致该列在序列不同位置含义不一。
    """
# 限制为一个线程，使两次运行得到相同参数；原因见上文。
    with threadpool_limits(limits=1):
        model = fit_hmm_kmeans_init(train, n_states=HMM_N_STATES, random_state=SEED)
    return model, sort_states_by_mean(model)


def hmm_apply(fitted: tuple[GaussianHMM, np.ndarray], prefix: np.ndarray) -> np.ndarray:
    """通过前向递推，计算前缀每一行的 P(higher-carry state)。"""
    model, order = fitted
    with threadpool_limits(limits=1):
        return filtered_state_probs(model, prefix)[:, order[1]].reshape(-1, 1)


# %% [markdown]
# 种子采用固定常数，而非每个区块单独抽取。每个周期一个种子的 `SEED + fold_idx` 会使各次拟合使用彼此独立的随机抽样；但此处没有周期可供索引，
# 如果种子随区块编号变化，就会使相邻估计因数据以外的原因而产生差异。


# %%
hmm_series = portfolio_carry_full.sort("timestamp")
hmm_dates = hmm_series["timestamp"].to_list()
hmm_obs = hmm_series["portfolio_carry"].to_numpy().reshape(-1, 1)
HMM_FROZEN_AFTER = sum(d < HOLDOUT_START for d in hmm_dates)
print(
    f"The chain reads one observation on each of {len(hmm_dates):,} sessions, "
    f"{hmm_dates[0]} to {hmm_dates[-1]}; parameters frozen after "
    f"{hmm_dates[HMM_FROZEN_AFTER - 1]}, the last before the holdout."
)

# %%
hmm_estimates = []


def _hmm_recording_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
    """估计一个区块并记录估计结果，供 D 节使用。"""
    model, order = hmm_fit(train)
    low, high = int(order[0]), int(order[1])
    transmat = model.transmat_[np.ix_(order, order)]
    hmm_estimates.append(
        {
            "fit_end": int(len(train)),
            "fit_through": hmm_dates[len(train) - 1],
            "mean_carry_low": float(model.means_[low][0]),
            "mean_carry_high": float(model.means_[high][0]),
            "persist_low": float(transmat[0, 0]),
            "persist_high": float(transmat[1, 1]),
            "n_train": int(len(train)),
        }
    )
    return model, order


hmm_probs = walk_forward_feature(
    hmm_obs,
    timestamps=hmm_series["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=_hmm_recording_fit,
    apply=hmm_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
print(f"Regime chain estimated {len(hmm_estimates)} times.")

# %% [markdown]
# `hmm_regime_duration` 表示概率更高的状态已连续维持多少个时段。此处在输出的概率列上计数，而非放在遍历过程中计算：这只是对该列进行算术处理，没有任何参数估计；
# 对整个输出序列连续计数，也能确保跨越重新拟合边界的同一段状态仍作为一次连续运行，而不是拆成两段。计数从第一个有值的时段开始，因为预热期内尚无可判定状态。

# %%
_valued = ~np.isnan(hmm_probs[:, 0])
hmm_pl = (
    pl.DataFrame(
        {
            "timestamp": [d for d, keep in zip(hmm_dates, _valued, strict=True) if keep],
            "hmm_carry_regime_prob": hmm_probs[_valued, 0],
        }
    )
    .with_columns(
        pl.Series(
            "hmm_regime_duration",
            _regime_duration((hmm_probs[_valued, 0] >= 0.5).astype(int)),
        )
    )
    .sort("timestamp")
)
print(
    f"\nRegime features on {len(hmm_pl):,} sessions, {hmm_pl['timestamp'].min()} to "
    f"{hmm_pl['timestamp'].max()}"
)

# %% [markdown]
# **核验上述三项主张。** C.3 提出了三项主张，下一个单元格会用代码逐项检查；检查失败时笔记本会报错，而非只显示一句说明。
#
# 第一项是每个输出值所用的参数都来自一个在该时段结束或更早便截止的数据区块。`refit_boundaries` 返回的 `(fit_end, emit_end)` 与遍历过程实际使用的区间相同，
# 因此检查针对的是估计计划而非输出值；这使它检验的是估计过程，而非递推过程。
#
# 第二项是任何估计都没有读取留出时段。每条已记录的估计都会带有其使用数据截至的日期，所有日期都必须早于边界。
#
# 第三项若不专门检查就无法从输出中看出，因为前向概率和全序列概率放在一列里看起来同样合理。`predict_proba` 以整个序列为条件，某时段之后的观测到达后，
# 它对该时段的判断会变化；前向递推的判断则不会。输出数值本身无法说明究竟是哪种方法生成了它。
#
# **这里常用的直观检查并不奏效，值得先说明原因，而不是直接照做。** 删除序列尾部后重新运行遍历，几乎不能检验任何内容。
# `walk_forward_feature` 会把前缀 `X[:emit_end]` 交给每个区块，并且只保留 `values[fit_end:emit_end]`；区块边界只由预热期和刷新频率决定，
# 因此，窗口在截断点之前结束的每个区块，在两次运行中收到的前缀逐字节相同，无论 `apply` 做什么，结果都必须一致。只有截断点所在的区块能提供任何证据；
# 如果该区段恰好是两种答案相同的地方，那么即使遍历读取了整个未来，这项测试也会通过。在本序列中用 `predict_proba` 代替前向递推进行测量：
# 区块中间截断时两者相差 4.3e-12，整段序列截断时相差 5.9e-13。这两种情况下测试都会通过。
#
# **因此这里反向设置检查。** 再运行一次遍历，用平滑结果代替前向结果，并要求两列输出之间的**差异足够大**。这样才能核实文件中的列究竟代表什么：
# 若这两个答案在当前序列中无法区分，就没有证据能确定文件中保存的是哪一个；下方断言会明确报错，而不会静默通过。若有人将 `filtered_state_probs` 替换成 `predict_proba`，
# 并在 `hmm_apply` 中使用，两者差异就会降为零，该单元格会停止笔记本——这正是会使截断测试失效的替换。
#
# 第二次遍历耗时约两秒；它验证的正是本节要保证的性质。
#
# 预热期会如实报告，而不会隐藏。最早的周期从面板首个时段开始训练，因此预热期会占用该周期的训练窗口；单元格会报告占用多少个时段，并确认这些时段没有进入任何评估窗口。

# %%
_covered = np.zeros(len(hmm_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(hmm_dates), HMM_BURNIN, HMM_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
assert not (_valued & ~_covered).any(), (
    "a regime probability was emitted at an index no estimation block speaks for"
)
assert not _valued[:HMM_BURNIN].any(), (
    "a regime probability was emitted inside the burn-in, before any estimate existed"
)
assert all(e["fit_through"] < HOLDOUT_START for e in hmm_estimates), (
    "an estimate read a holdout session, so `freeze_after` did not bind"
)
assert hmm_pl["timestamp"].max() >= HOLDOUT_START, (
    "the walk emitted nothing inside the holdout, which is the vintage a holdout evaluation reads"
)

_oldest_split = min(splits, key=lambda item: _as_date(item["train_start"]))
_first_regime = hmm_pl["timestamp"].min()
_train_sessions = sum(
    _as_date(_oldest_split["train_start"]) <= d <= _as_date(_oldest_split["train_end"])
    for d in hmm_dates
)
_burnt = sum(_as_date(_oldest_split["train_start"]) <= d < _first_regime for d in hmm_dates)
_earliest_eval = min(_as_date(item["val_start"]) for item in splits)
assert _first_regime < _earliest_eval, (
    "the burn-in reaches into an evaluation window, so section F would screen sessions "
    "this feature never valued"
)
print(
    f"Every regime probability sits at or after the end of the block that estimated it, "
    f"and the last of the {len(hmm_estimates)} estimates reads through "
    f"{hmm_estimates[-1]['fit_through']}, before the holdout opens {HOLDOUT_START}."
)
print(
    f"Burn-in: the first value is dated {_first_regime}, so the oldest period "
    f"{_oldest_split['fold']} loses {_burnt} of the {_train_sessions:,} sessions in its "
    f"training window ({_burnt / max(_train_sessions, 1):.0%}) and none in any evaluation "
    f"window, the earliest of which opens {_earliest_eval}."
)


# %%
def _smoothed_apply(fitted: tuple[GaussianHMM, np.ndarray], prefix: np.ndarray) -> np.ndarray:
    """库基于全序列给出的答案，仅用于比较，绝不写入文件。"""
    model, order = fitted
    with threadpool_limits(limits=1):
        return model.predict_proba(prefix)[:, order[1]].reshape(-1, 1)


hmm_smoothed = walk_forward_feature(
    hmm_obs,
    timestamps=hmm_series["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=hmm_fit,
    apply=_smoothed_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
_both = _valued & ~np.isnan(hmm_smoothed[:, 0])
_gap = np.abs(hmm_probs[_both, 0] - hmm_smoothed[_both, 0])
# 概率取值范围的十分之一。它远高于足以令两个答案被视为同一列的水平，又远低于该序列实际显示的 0.74，因此这是证据强度的下限，而非针对测量值拟合出的阈值。

MIN_FORWARD_SMOOTHED_SEPARATION = 0.1
assert _gap.max() > MIN_FORWARD_SMOOTHED_SEPARATION, (
    f"the forward and smoothed answers differ by at most {_gap.max():.2e} on this series, so "
    "nothing here can establish which of them the emitted column is - either the recursion "
    "was replaced by the library's whole-series call, or this series no longer separates the "
    "two and the column's causality needs evidence this notebook cannot supply"
)
print(
    f"The emitted column is the forward answer, and on this series that is a checkable "
    f"claim: the whole-series answer differs from it by up to {_gap.max():.4f} "
    f"(mean {_gap.mean():.5f}), on {int((_gap > 1e-3).sum()):,} of {int(_both.sum()):,} "
    f"emitted sessions."
)

# %% [markdown]
# **这两种状态分别是什么。** 它们对应整个持仓组合中期限结构的两种形态。高 carry 状态下，近月合约结算价高于次近月合约——即 backwardation——
# 多头持仓向后展期可获得价差收益；低 carry 状态下，次近月合约价格更高——即 contango——同样的展期则需要支付价差。`hmm_regime_duration` 表示当前状态已持续多久，
# 供下游仓位规模规则使用。

# %% [markdown]
# <a id="what-the-model-actually-inferred-on-evaluation-sessions"></a>
#
# #### 模型在评估时段中实际推断出的状态
#
# 只有当状态持续时间足够长，能够用于条件判断时，状态特征才对下游有用。每隔几个时段就翻转的状态，只是披着“状态”名称的噪声。
#
# 对每个周期的评估窗口，表格报告状态变化次数、最短连续区段、中位连续区段、最长连续区段，以及处于至少 `HELD_RUN_SESSIONS` 个时段——一个交易月——
# 的连续区段内的时段占比，对应列名为 `pct_in_long_runs`。最短和最长区段都要报告，因为平均值无法概括该分布：即使窗口内几乎所有时段都在两三个长区段中，
# 仍可能夹杂少数仅持续一两个时段的翻转，而对区段取平均会掩盖它们。

# %%
if len(hmm_pl) > 0:
    # 连续达到这么多个时段就视为足够长，可用于条件判断：一个交易月。

    HELD_RUN_SESSIONS = 21

    def _run_lengths(states: np.ndarray) -> list[int]:
        if len(states) == 0:
            return []
        edges = np.flatnonzero(np.diff(states) != 0) + 1
        return np.diff([0, *edges.tolist(), len(states)]).tolist()

    run_rows = []
    for sp in splits:
        window = hmm_pl.filter(
            (pl.col("timestamp") >= _as_date(sp["val_start"]))
            & (pl.col("timestamp") <= _as_date(sp["val_end"]))
        ).sort("timestamp")
        states = (window["hmm_carry_regime_prob"] > 0.5).cast(int).to_numpy()
        runs = _run_lengths(states)
        held = sum(r for r in runs if r >= HELD_RUN_SESSIONS)
        run_rows.append(
            {
                "period": sp["fold"],
                "sessions": len(states),
                "state_changes": max(len(runs) - 1, 0),
                "shortest_run": min(runs) if runs else 0,
                "median_run": float(np.median(runs)) if runs else 0.0,
                "longest_run": max(runs) if runs else 0,
                "pct_in_long_runs": round(100 * held / max(len(states), 1), 1),
            }
        )
    run_length_table = pl.DataFrame(run_rows)
else:
    run_length_table = pl.DataFrame()

# %%
run_length_table

# %% [markdown]
# 图中展示一个周期的评估窗口：上方是模型读取的观测值，下方是模型前向处理该观测后分配给高 carry 状态的概率。这里只画一个窗口，而非完整周期，
# 因为周期的训练期长出一个数量级；若在该图的密度下绘制上表所示的状态区段，会变成栅栏般密集的图形。

# %%
if len(hmm_pl) > 0:
    # 最近一个评估窗口，依据窗口自身边界命名，而非取自该数据框中已不存在的 fold 列。

    viz_split = max(splits, key=lambda item: _as_date(item["val_start"]))
    hmm_viz = hmm_pl.filter(
        (pl.col("timestamp") >= _as_date(viz_split["val_start"]))
        & (pl.col("timestamp") <= _as_date(viz_split["val_end"]))
    ).sort("timestamp")
    port_viz = portfolio_carry.join(
        hmm_viz.select(["timestamp", "hmm_carry_regime_prob"]), on="timestamp", how="inner"
    ).sort("timestamp")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Carry averaged across the book, the one number the model reads",
            "Probability of the higher-carry state, run forward",
        ],
        vertical_spacing=0.1,
    )

    fig.add_trace(
        go.Scatter(
            x=port_viz["timestamp"].to_list(),
            y=port_viz["portfolio_carry"].to_list(),
            name="Average carry",
            line=dict(width=1, color=COLORS["slate"]),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=port_viz["timestamp"].to_list(),
            y=port_viz["hmm_carry_regime_prob"].to_list(),
            name="P(higher-carry state)",
            line=dict(width=1, color=COLORS["copper"]),
            fill="tozeroy",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

    fig.update_annotations(font_size=13)
    fig.update_layout(
        height=520,
        margin={"t": 130},
        title_text=(
            "The carry state holds in blocks, rather than changing session by session"
            "<br><sup>The most recent period's evaluation window. The run lengths, "
            "the short ones included, are in the table above.</sup>"
        ),
    )
    fig.update_yaxes(title_text="Average carry (spread x12)", row=1, col=1)
    fig.update_yaxes(title_text="P(higher-carry state)", row=2, col=1)
    fig.update_xaxes(title_text="Session", row=2, col=1)
    show_plotly_with_alt(
        fig,
        "Two stacked panels over the most recent evaluation window, about one year of sessions. "
        "The upper panel is a line of carry averaged across the book, wandering either side of "
        "zero and spending most of the window below it. The lower panel is the filtered "
        "probability of the higher-carry state, shaded under the line, against a dashed rule at "
        "0.5. That probability does not drift across the middle: it sits pinned near 0 or near "
        "1 for stretches of weeks and switches between them quickly, so the state reads as "
        "blocks rather than as a session-by-session wobble.",
    )

# %% [markdown]
# <a id="d-do-the-estimates-move-as-the-schedule-rolls"></a>
#
# ## D. 随着计划推进，估计结果会变化吗？
#
# 估计窗口每次扩大一个季度，因此连续两次估计几乎完全重叠，参数理应缓慢变化。相反的两种情况都意味着存在问题：每次估计的参数完全相同，说明重新估计没有收益，
# 一次拟合就足够；参数大幅波动，则说明基于它们构建的特征在其序列不同位置含义不同，这警示的是特征本身，而非模型。
#
# **此处只有隐马尔可夫模型具有需要绘制的参数。** 傅里叶变换不进行任何估计，因此它的数值在各处都相同。ARIMA 确实会估计权重，
# 但它对每种产品每隔 `ARIMA_REFIT_FREQ` 个时段就重新选择阶数和权重，因此没有一个可在统一坐标轴上绘制的固定向量；C.1 末尾的遍历结果和计划表回答了 ARIMA 对应的问题。
#
# 左图展示两种状态的平均 carry，单位与用于命名状态的 carry 序列一致。右图展示每种状态下次时段仍保持该状态的概率——这也是 `hmm_regime_duration` 所依赖的量——
# 并将其换算为隐含的连续运行长度 $1/(1-p_{\text{stay}})$。若直接以概率绘图，所有点都会挤在坐标轴顶端，变化难以辨认；以时段数绘图则能显示实际幅度。
# 表格同时列出两者：`persist_low` 和 `persist_high` 是概率，`run_low` 和 `run_high` 是它们隐含的持续长度。
#
# 横轴是每次估计所依据的最后一个时段，而非周期编号。横轴上的点远多于周期数，点之间的间隔就是重新拟合的频率。

# %%
if hmm_estimates:
    hmm_param_df = pl.DataFrame(hmm_estimates).sort("fit_end")
    print(
        f"\nEstimated parameters over {len(hmm_param_df)} refits, states ordered by average carry:"
    )
    hmm_param_display = (
        hmm_param_df.with_columns(
            (1.0 / (1.0 - pl.col("persist_low"))).round(1).alias("run_low"),
            (1.0 / (1.0 - pl.col("persist_high"))).round(1).alias("run_high"),
        )
        .with_columns(
            pl.col("mean_carry_low", "mean_carry_high").round(4),
            pl.col("persist_low", "persist_high").round(4),
        )
        .rename({"fit_through": "last_session_estimated_on"})
        .select(
            "last_session_estimated_on",
            "mean_carry_low",
            "mean_carry_high",
            "persist_low",
            "persist_high",
            "run_low",
            "run_high",
            "n_train",
        )
    )
else:
    hmm_param_df = pl.DataFrame(
        schema={
            "fit_end": pl.Int64,
            "fit_through": pl.Date,
            "mean_carry_low": pl.Float64,
            "mean_carry_high": pl.Float64,
            "persist_low": pl.Float64,
            "persist_high": pl.Float64,
            "n_train": pl.Int64,
        }
    )
    hmm_param_display = hmm_param_df
    print("Nothing was estimated; the parameter panel below is omitted")

# %% [markdown]
# 表格较长，因此只展示最初和最后五次重新拟合：漂移会在两端显现，而下方图中包含全部数据点。


# %%
hmm_param_display.head(5)

# %%
hmm_param_display.tail(5)

# %%
if len(hmm_param_df) > 0:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Average carry in each state", "Sessions each state lasts"],
        horizontal_spacing=0.12,
    )
    for column, name, color in (
        ("mean_carry_high", "Higher-carry state", COLORS["copper"]),
        ("mean_carry_low", "Lower-carry state", COLORS["blue"]),
    ):
        fig.add_trace(
            go.Scatter(
                x=hmm_param_df["fit_through"].to_list(),
                y=hmm_param_df[column].to_list(),
                mode="lines",
                name=name,
                line={"color": color},
                legendgroup=name,
            ),
            row=1,
            col=1,
        )
    for column, name, color in (
        ("persist_high", "Higher-carry, expected run", COLORS["copper"]),
        ("persist_low", "Lower-carry, expected run", COLORS["blue"]),
    ):
        fig.add_trace(
            go.Scatter(
                x=hmm_param_df["fit_through"].to_list(),
                y=(1.0 / (1.0 - hmm_param_df[column])).to_list(),
                mode="lines",
                name=name,
                line={"color": color, "dash": "dot"},
                legendgroup=name,
            ),
            row=1,
            col=2,
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
    fig.update_annotations(font_size=13)
    fig.update_yaxes(title_text="Average carry (spread x12)", row=1, col=1)
    fig.update_yaxes(title_text="Expected run length (sessions)", rangemode="tozero", row=1, col=2)
    fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=1)
    fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=2)
    fig.update_layout(
        title=(
            "The two carry states stay apart as the schedule rolls"
            "<br><sup>One point per refit, states ordered by average carry."
            "<br>The right panel reads each staying probability as the run length it "
            "implies, 1/(1 - p).</sup>"
        ),
        height=440,
        margin={"t": 150},
    )
    show_plotly_with_alt(
        fig,
        "Two side-by-side line panels against the last session behind each estimate, running "
        "from the end of the burn-in to the start of the holdout, one point per quarterly "
        "refit. The left panel plots average carry in each state: the higher-carry state "
        "stays above zero and the lower-carry state well below it throughout, and the two "
        "lines never approach each other. The right panel plots one dotted line per state, "
        "each the run length that state's own staying probability implies as 1/(1 - p). Both "
        "stay close together, so the states differ in the carry they carry rather than in "
        "how long they last.",
    )

# %% [markdown] tags=["results"]
# **重新估计带来了什么。** 随着计划推进，两种状态的均值始终相距很远，因此特征在整个序列中的含义保持一致；状态保持概率也只在狭窄范围内波动，
# 表格将其换算为约一个交易月的预期持续时间。在长达 13 年的扩展窗口中，参数变化如此之小，说明重新估计是低成本的保险，而非特征变化的来源；
# 但这只适用于当前资产池和信号，不能成为在其他资产池上跳过重新估计的理由。具体数值已列在上方两处表格摘录中，此处不再重复，以免某次运行更新了数值后，
# 本段还描述着上一次运行的结果。

# %% [markdown]
# ---
#
# <a id="e-combining-the-three-and-writing-the-file"></a>
#
# ## E. 合并三个模型并写入文件
#
# 三个模型生成的数值具有不同的粒度。ARIMA 按每种产品、每个时段生成一个值。频谱特征也是每种产品、每个时段一个值。状态特征则每个时段生成一个值，
# 由所有产品共享，因为模型读取的是整个持仓组合。
#
# 将它们合并到同一网格上：网格包含价格文件中的每种时段、产品和合约位置组合，直到留出集所覆盖的最后一个时段。然后用左连接附加各特征族已有的值，
# 对没有特征值的位置保留空单元格，因此既不会虚构数值，也不会因缺少特征而删除行。
#
# 网格只写入一次，并以 `(timestamp, product, position)` 为键。若按每个周期重复写入，并把周期编号加入键中，就会把在某周期训练时段上估计出的特征交给该周期训练的模型。
# 此处每个拟合值都由其自身估计区块限定；之后无论哪个周期选中该行，取到的都是同一个值。
#
# **必须明确上界，而按周期构建的网格不需要这样做。** 周期会限定自身的行，因此这类产物最多延伸到最后一个周期的评估窗口，不受价格文件范围影响。
# 这里的遍历则覆盖每个实体的完整历史，所以若不加限制，网格会延伸到价格文件末尾；而 `holdout_end` 之后的时段不属于本案例任何阶段的评估范围，
# 这些时段携带的特征值来自留出集开始前冻结的估计。在当前面板中，两个日期恰好重合，过滤器不会移除任何行；这正是为什么要把过滤和断言写进代码，
# 而不能只用文字说明：价格文件若更新到留出集之后，产物范围就会在没有提示的情况下扩大。

# %%
base = (
    df.select(["timestamp", "product", "position"])
    .unique()
    .filter(pl.col("timestamp") <= _date_lit(HOLDOUT_END))
)

if len(arima_pl) > 0:
    base = base.join(arima_pl, on=["product", "timestamp"], how="left")
    print(
        f"ARIMA features joined: "
        f"{[c for c in arima_pl.columns if c not in ('product', 'timestamp')]}"
    )
else:
    base = base.with_columns(
        pl.lit(None).cast(pl.Float64).alias("arima_carry_forecast"),
        pl.lit(None).cast(pl.Float64).alias("arima_carry_residual"),
    )

# %%
if len(fft_pl) > 0:
    base = base.join(fft_pl, on=["product", "timestamp"], how="left")
    print(
        f"FFT features joined: {[c for c in fft_pl.columns if c not in ('product', 'timestamp')]}"
    )
else:
    for col in [
        "fft_spectral_energy",
        "fft_dominant_period",
        "fft_spectral_entropy",
        "fft_energy_63d",
        "fft_energy_126d",
    ]:
        base = base.with_columns(pl.lit(None).cast(pl.Float64).alias(col))

# %%
# 每个时段只有一个状态值，因此会在该时段的所有产品行中重复。

if len(hmm_pl) > 0:
    base = base.join(hmm_pl, on="timestamp", how="left")
    print(f"HMM features joined: {[c for c in hmm_pl.columns if c != 'timestamp']}")
else:
    base = base.with_columns(
        pl.lit(None).cast(pl.Float64).alias("hmm_carry_regime_prob"),
        pl.lit(None).cast(pl.Float64).alias("hmm_regime_duration"),
    )

temporal_features = base.sort(["product", "position", "timestamp"])

# %%
temporal_cols = [
    c for c in temporal_features.columns if c not in ("timestamp", "product", "position")
]
print(f"\n{len(temporal_features):,} rows, {len(temporal_cols)} features")
print(f"Features: {temporal_cols}")

# %% [markdown]
# 各特征实际填充了多少网格。占比以整个网格为分母；网格覆盖价格日历中的全部时段，远超任何单个模型的覆盖范围，因此这些数值不是质量得分，
# 而是检查每个特征族是否只在预期位置填入数据。
#
# ARIMA 的填充占比在三类模型中最低，原因有二，且都是按构造必然出现的：每种产品历史开头的预热期无法被任何预测覆盖；历史太短、无法在留出集前完成拟合的产品会被排除。
# **此表低估了下游模型实际收到的数据量**，因为统计网格中的大多数时段都不属于任何评估窗口。应查看 C.1 下方打印的计数：它以各窗口包含的产品时段为分母。
#
# 频谱特征几乎填满整个网格，因为它们使用完整历史。状态特征从预热期结束后填充每个时段，并将同一数值重复到该时段的所有产品行中。

# %%
print("\nShare of the grid each feature fills:")
for col in temporal_cols:
    non_null = temporal_features.select(pl.col(col).is_not_null().sum()).item()
    pct = non_null / len(temporal_features) * 100
    print(f"  {col}: {pct:.1f}%")

# %% [markdown]
# <a id="what-is-written-and-what-the-checks-before-the-write-are-for"></a>
#
# ### 写入什么，以及写入前检查的目的
#
# `features/financial.parquet` 和 `features/model_based.parquet` 是两个独立文件，互不读取。第 11 章及之后的模型笔记本会读取两者，并按 `(timestamp, product, position)` 合并。
#
# 写文件前会断言三项性质。键必须唯一，以防下游连接时悄然增加行数。文件不含周期列，因为每个值由自身的估计区块限定，周期编号无事可记。
# 此外，在留出日期行上有值的列，必须恰好是允许出现值的列。
#
# 最后一项检查尤其值得仔细阅读。ARIMA 和隐马尔可夫模型都要估计参数，因此留出日期对应的单元格必须**有值**：下游留出集评估会读取它们，
# 两个模型都通过在整个窗口冻结并沿用边界前最后一次估计来生成这些值。此检查要捕捉的正是留出集为空的问题；若断言“拟合特征列在留出日期没有值”，
# 那么完全不输出任何值也会通过。
#
# 另一方向无法通过数据框检查，也从来无法这样检查：权重并不在数据框中。限定权重来源的是调用结构，以及 `freeze_after` 和 `_arima_walk` 输入上的留出集截断；
# C.1 和 C.3 会在实际应用这些约束的位置分别断言。
#
# 频谱特征不估计任何参数，而且只读取回看窗口，因此它们在留出日期的单元格也会有值，且不可能包含来自未来的信息。

# %%
key = ["timestamp", "product", "position"]
# 该列表由列自动派生而非手工列出，因此上方新增特征时不会被遗漏在“逐列检查值是否存在”的保护逻辑之外。

FEATURE_COLUMNS = [c for c in temporal_features.columns if c not in key]
duplicate_keys = temporal_features.select(pl.struct(key).is_duplicated().sum()).item()
assert duplicate_keys == 0, f"{duplicate_keys} duplicate rows on {key}"
assert temporal_features["timestamp"].max() <= HOLDOUT_END, (
    f"the artifact reaches {temporal_features['timestamp'].max()}, past the holdout end "
    f"{HOLDOUT_END}: no stage evaluates a session beyond it, and the value there would come "
    "from an estimate frozen before the holdout opened"
)
assert "fold" not in temporal_features.columns, (
    "the frame carries a fold column: a value here is bounded by the estimation schedule "
    "and not by a walk-forward period, so there is nothing for a period id to record"
)

FITTED_COLUMNS = [
    "arima_carry_forecast",
    "arima_carry_residual",
    "hmm_carry_regime_prob",
    "hmm_regime_duration",
]
FFT_COLUMNS = [c for c in temporal_cols if c.startswith("fft_")]
assert sorted(FITTED_COLUMNS + FFT_COLUMNS) == sorted(temporal_cols), (
    "a feature column belongs to neither the estimated nor the spectral family; "
    "classify it before the check below can mean anything"
)

held_out = temporal_features.filter(pl.col("timestamp") >= HOLDOUT_START)
holdout_counts = pl.DataFrame(
    {
        "feature": temporal_cols,
        "family": ["estimated" if c in FITTED_COLUMNS else "spectral" for c in temporal_cols],
        "holdout_rows_with_a_value": [
            held_out.select(pl.col(c).is_not_null().sum()).item() for c in temporal_cols
        ],
    }
)
for col, n_holdout in zip(
    holdout_counts["feature"], holdout_counts["holdout_rows_with_a_value"], strict=True
):
    if col not in FITTED_COLUMNS:
        continue
    assert n_holdout > 0, (
        f"{col} comes from an estimate and has no value inside the holdout, so a holdout "
        "retrain would fit this column on nulls - which is the whole reason the frozen "
        "estimate is carried across"
    )

print(
    f"The key {key} is unique across all {len(temporal_features):,} rows, and there is no fold column"
)
print(f"Rows dated on or after the holdout opens: {len(held_out):,} of {len(temporal_features):,}")
holdout_counts

# %% [markdown]
# <a id="the-file-and-the-fingerprint-written-beside-it"></a>
#
# ### 文件及其伴随指纹
#
# 文件写入时会附带一个小文件，记录四项内容：特征值的**内容指纹**、行数、构成键的列，以及构建这些特征所用价格的指纹。
#
# 指纹让记录真正有用，而非只是装饰。若登记表只记录模型使用了哪些特征*名称*，当名称相同但数值不同——例如计算代码发生变化后——就无法区分两次训练。
# 即使两次运行的行数和列名完全相同，只要特征值不同，指纹就会不同；下游训练因此可以记录自己读取的是哪个版本的特征。
#
# 上游指纹根据原始结算价计算，因为 C 节会从这些价格重新计算 carry。本笔记本不会从其他案例文件读取特征值，记录中也会说明这一点。
#
# 伴随文件还会记录估计计划，使读者能够了解输出值的含义。若记录交叉验证折的几何配置，回答的将是“周期 3 是哪个窗口”，而本文件并不需要回答这个问题。

# %%
output_path = FEATURES_DIR / "model_based.parquet"
record = write_model_based(
    temporal_features,
    output_path,
    keys=key,
    feature_columns=FEATURE_COLUMNS,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{STRATEGY_ID}/04_model_based_features.py",
    inputs={
        "load_cme_futures": value_digest(
            df.select(["product", "position", "timestamp", "raw_close"])
        )
    },
    metadata={
        "estimation_schedule": [
            {
                "model": "arima",
                "burnin": ARIMA_BURNIN,
                "refit_every": ARIMA_REFIT_FREQ,
                "order": list(ARIMA_ORDER),
                "per_entity": True,
                "frozen_from": str(HOLDOUT_START),
            },
            {
                "model": "hmm",
                "burnin": HMM_BURNIN,
                "refit_every": HMM_REFIT_EVERY,
                "per_entity": False,
                "observations": len(hmm_dates),
                "estimates": len(hmm_estimates),
                "first_value": str(hmm_pl["timestamp"].min()) if hmm_pl.height else None,
                "frozen_from": str(hmm_dates[HMM_FROZEN_AFTER - 1]),
            },
        ]
    },
)
print(
    f"Written to case_studies/{STRATEGY_ID}/features/model_based.parquet, "
    f"fingerprint {record['digest']}"
)

# %% [markdown]
# <a id="f-do-these-features-rank-products-the-returns-agree-with"></a>
#
# ## F. 这些特征给产品排序的结果是否与收益一致？
#
# 在评估时段上回答一个问题：每个特征给产品排出的顺序，是否得到随后前向收益的支持？衡量指标是**信息系数**：每个时段内，按特征对产品排序，
# 再按随后收益排序，然后计算两种排序间的相关性。这样每个时段得到一个数值，对评估时段取平均便得到该特征的 IC。
#
# **这项筛查不作任何筛选。** 无论筛查结果如何，上方所有特征都已写入文件。[`05_evaluation`](05_evaluation.ipynb) 才会把特征证据与本案例掌握的其他信息一并权衡。
#
# 两项范围规则确保该数值确实代表其名称所指的含义。
#
# **只使用评估时段。** 每个周期仅贡献日期落在自身评估窗口内的行，不使用训练窗口中的行。若在模型拟合时用过的时段上评估特征，实际上就是用模型自己的答案给它评分。
#
# **边界以结果确定的日期为准，而非作出决策的日期。** 这是本笔记本唯一读取前向收益的地方，因此留出边界在此约束结果，而非参数估计。
# 日期 `t` 的决策对应一个跨越 `LABEL_HORIZON_SESSIONS` 个时段的前向收益，该收益要到 `t` 之后这么多个时段才确定；因此，最后可评分日期是 B 节打印的 `LAST_SCORABLE_DECISION_DATE`。


# %%
temporal_ic = {}
ic_table = pl.DataFrame()

# %% [markdown]
# 这里只保留筛查获准读取的行。下方打印的计数表示：在各周期窗口已排除的行之外，结果边界又移除了多少行；读者由此可以看出该边界是否实际生效。


# %%
def _build_temporal_eval_frame(features_df: pl.DataFrame):
    label_path = CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet"
    if not label_path.exists():
        return None, None
    label_df = pl.read_parquet(label_path)
    label_col = [c for c in label_df.columns if c not in ("timestamp", "product", "position")][0]

    # 仅保留评估行：即所有评估窗口的并集。窗口彼此不重叠，且每个时段如今只对应一个值，而非每周期一个值，因此只需按日期过滤；以前必须分别取出各周期的行，
    # 以免同一时段按覆盖到它的每次拟合重复计数。

    in_evaluation = pl.any_horizontal(
        [
            (pl.col("timestamp") >= _as_date(split["val_start"]))
            & (pl.col("timestamp") <= _as_date(split["val_end"]))
            for split in splits
        ]
    )
    validation = features_df.filter(in_evaluation)

    labelled = (
        validation.filter(pl.col("position") == 0)
        .join(
            label_df.filter(pl.col("position") == 0).select(["timestamp", "product", label_col]),
            on=["timestamp", "product"],
            how="inner",
        )
        .unique(subset=["timestamp", "product"], keep="first")
    )
    eval_df = labelled.filter(pl.col("timestamp") <= LAST_SCORABLE_DECISION_DATE).sort(
        ["timestamp", "product"]
    )
    print(
        f"The outcome boundary removes {len(labelled) - len(eval_df):,} of "
        f"{len(labelled):,} labelled evaluation rows."
    )
    return eval_df, label_col


# %% [markdown]
# 每时段序列来自 `cross_sectional_ic_series`，该函数按日期顺序返回行。下一次调用依赖的正是这一性质，因此有必要说明原因。
#
# 连续日度决策的前向收益窗口相互重叠：今天开始、跨越 `LABEL_HORIZON_SESSIONS` 个时段的收益，与明天开始的收益共享其中除一个时段以外的全部数据，
# 因此日度序列具有自相关；假设观测相互独立的常规标准误会偏小。Newey–West 校正会利用该序列截至一定滞后阶数的自相关来扩大标准误。
#
# **滞后阶数并不只由窗口重叠决定。** 重叠设定了下限：跨越 `LABEL_HORIZON_SESSIONS` 个时段的收益，至少会相关到短一个时段的滞后阶数；
# - 但由于预测期限无法解释的其他原因，序列相关性可能持续更久，因此当按时段数增长的标准经验规则要求更大值时，也会采用该规则。最终生效的滞后阶数取二者较大值，
# 并在下表中逐特征报告，而不让读者仅凭预测期限推断。
#
# 另一个注意点是，Newey–West 将行顺序视为时间顺序，但不会自行排序。按组装配的序列会以分组操作生成的顺序返回，这既非时间顺序，也不保证不同运行之间稳定；
# 若直接使用，就会在打乱的时间线上计算校正，并为数据实际不存在的相关性给出标准误。使用会先排序的函数取得序列，才能避免这一问题。


# %%
def _compute_temporal_ic_stats(eval_df, feature_cols, label_col):
    from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

    output = {}
    labels = eval_df.select(["timestamp", "product", label_col])
    for feat in feature_cols:
        ic_series = cross_sectional_ic_series(
            eval_df.select(["timestamp", "product", feat]),
            labels,
            pred_col=feat,
            ret_col=label_col,
            date_col="timestamp",
            entity_col="product",
            method="spearman",
            min_obs=10,
        )
        ic_vals = ic_series["ic"].drop_nulls().drop_nans().to_numpy()
        if len(ic_vals) >= 20:
            # 预测期限设定滞后阶数的下限；若调用自身的规则要求更大值，就会扩大滞后阶数，并通过 `effective_lags` 报告最终采用的值。
            output[feat] = compute_ic_hac_stats(ic_vals, label_horizon=LABEL_HORIZON_SESSIONS)
            # 特征面板在部分时段过稀时，这些时段会因 `min_obs` 被排除，因此平均值基于多少个时段应与 t 统计量一同报告。

            output[feat]["n_dates"] = len(ic_vals)
    return output


# %% [markdown]
# 所有可供筛查的特征，都是针对同一收益、在相同评估窗口中接受检验；因此，逐一按常用阈值检验并报告通过者，会让每个特征都增加一次误报机会。**Benjamini-Hochberg** 用于校正这一问题：
# 它根据同时检验的特征数量提高每个特征需要达到的门槛，使 `FDR_ALPHA` 表示被*判定*为显著的特征中误报所占比例，而非所有检验中的误报比例。


# %%
def _apply_fdr_significance(ic_stats: dict[str, dict]) -> list[bool]:
    from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

    features = list(ic_stats.keys())
    p_values = [ic_stats[f]["p_value"] for f in features]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)
    rejected = fdr_result["rejected"].tolist()
    for idx, feat in enumerate(features):
        ic_stats[feat]["fdr_significant"] = rejected[idx]
    return rejected


# %%
if len(temporal_features) > 0:
    eval_df, label_col = _build_temporal_eval_frame(temporal_features)
    if eval_df is None:
        print("Label file not found, skipping the screen")
    else:
        print(
            f"Screening on {len(eval_df):,} front-month rows dated before the outcome "
            f"boundary, against {label_col}"
        )
        temporal_ic = _compute_temporal_ic_stats(eval_df, temporal_cols, label_col)
        if temporal_ic:
            rejected = _apply_fdr_significance(temporal_ic)
            n_fdr_sig = sum(rejected)
            n_naive_sig = sum(1 for f in temporal_ic if abs(temporal_ic[f]["t_stat"]) > 1.96)
            ic_table = pl.DataFrame(
                [
                    {
                        "feature": feat,
                        "mean_ic": stats["mean_ic"],
                        "hac_se": stats["hac_se"],
                        "hac_t": stats["t_stat"],
                        "hac_lags": stats["effective_lags"],
                        "decision_dates": stats["n_dates"],
                        "fdr_significant": stats["fdr_significant"],
                    }
                    for feat, stats in temporal_ic.items()
                ]
            ).sort("mean_ic", descending=True)
            print(
                f"\nFeatures the screen could measure: {len(temporal_ic)} of {len(temporal_cols)}"
            )
            print(f"Clearing |t| > 1.96 taken one at a time: {n_naive_sig}")
            print(
                f"Clearing Benjamini-Hochberg across all of them at alpha={FDR_ALPHA}: {n_fdr_sig}"
            )
else:
    print("No features to screen")

# %% [markdown]
# 每行对应一个特征，列出其在评估时段上的平均 IC、Newey–West 校正后的标准误和 t 统计量、校正所用的滞后阶数、平均值基于多少个时段，
# 以及是否通过多重检验校正后的阈值。将 `hac_lags` 与 `LABEL_HORIZON_SESSIONS` 对照：若前者更大，说明经验规则要求的窗口比单由数据重叠决定的范围更宽。
# 下图绘制第一列，并将第二列表示为区间。

# %%
ic_table

# %% [markdown]
# <a id="what-the-screen-found"></a>
#
# ### 筛查结果
#
# 图中按特征平均 IC 排序；通过校正后阈值的条形填充，未通过的显示为空心。应关注实心与空心的区别，而非旁边的 t 统计量：所有特征都是在相同评估窗口上针对同一收益筛查的，
# 因此任一特征较大的 t 统计量，本身不能作为该特征有效的证据。
#
# 两个状态特征没有出现在图中。对某个时段的所有产品，它们取值相同；据此给产品排序不会产生任何排序，相关性也未定义。这是度量方法本身的性质，不能据此对这些特征作出判断：
# 状态变量的作用是为其他信号提供条件，而非单独参与排序；要检验它，需要加入交互项，或比较包含与不包含该变量的模型。本笔记本不会做这两种检验，
# [`05_evaluation`](05_evaluation.ipynb) 的逐特征筛查也不会。
#
# **这里不作任何筛选。** 无论条形图显示什么，上述特征都已写入 E 节生成的 `model_based.parquet`。

# %%
if temporal_ic:
    ic_rows = sorted(temporal_ic.items(), key=lambda item: item[1]["mean_ic"])
    names = [name for name, _ in ic_rows]
    values = [stats["mean_ic"] for _, stats in ic_rows]
    errors = [1.96 * stats["hac_se"] for _, stats in ic_rows]
    retained = [bool(stats["fdr_significant"]) for _, stats in ic_rows]
    # 通过校正的条形填充，未通过的条形留空：调色板的深色端包含四种彼此难以区分的海军蓝，因此以明度区分。

    fill = [
        (COLORS["blue"] if value >= 0 else COLORS["copper"]) if keep else COLORS["silver_muted"]
        for value, keep in zip(values, retained, strict=True)
    ]
    edge = [
        (COLORS["blue"] if value >= 0 else COLORS["copper"]) if keep else COLORS["neutral"]
        for value, keep in zip(values, retained, strict=True)
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker={"color": fill, "line": {"color": edge, "width": 1.2}},
            error_x={
                "type": "data",
                "array": errors,
                "color": COLORS["neutral"],
                "thickness": 1.2,
                "width": 4,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_color=COLORS["neutral"], line_width=1)
    fig.update_layout(
        title=(
            "No feature clears the multiplicity-corrected threshold"
            if n_fdr_sig == 0
            else "How the features rank products on evaluation sessions"
        )
        + (
            "<br><sup>Average rank correlation with the next return, on front-month "
            "evaluation rows before the outcome boundary.<br>Whiskers are Newey-West "
            "intervals; the lags each one used are in the table above.<br>"
            + (
                "No bar is filled, because nothing clears the corrected threshold.</sup>"
                if n_fdr_sig == 0
                else "Filled bars clear the corrected threshold; hollow bars do not.</sup>"
            )
        ),
        xaxis_title="Average rank correlation with the next return",
        yaxis_title="",
        height=460,
        margin={"l": 190, "t": 150},
    )
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart of the average rank correlation with the next return, one bar per "
        "temporal feature, sorted from the most positive at the top to the most negative at the "
        "bottom. Every bar is short, within a few hundredths of zero, and each carries a "
        "Newey-West whisker several times its own length that crosses zero. "
        + (
            "No bar is filled, because none clears the multiplicity-corrected threshold."
            if n_fdr_sig == 0
            else f"{n_fdr_sig} filled bars clear the multiplicity-corrected threshold; the "
            "hollow ones do not."
        ),
    )
else:
    print("Chart omitted: no feature produced enough sessions to measure.")

# %% [markdown] tags=["results"]
# **筛查结果。** 38,244 个近月合约行在 1,285 个评估时段上有收益；9 个特征中只有 7 个可以对产品进行排序。平均秩相关最低为 `fft_energy_63d` 的 -0.031161，
# 其校正后 t 统计量为 -2.102071；最高为 `fft_dominant_period` 的 0.016074，其 t 统计量为 1.468945。单独检验时有一个特征满足 |t| > 1.96；对 7 个特征进行 Benjamini-Hochberg 校正后，没有任何一个通过。
#
# 阅读图中条形之前，先看表里的两点。每个特征的校正都使用 7 阶滞后，而非标签期限的 5 个时段；这是因为经验规则要求的窗口比单靠重叠所需的更宽，
# 所以滞后阶数需要报告而不能假定。结果边界移除了 0 行，因为评估窗口本身已经提前结束；此处仍对此作断言，以便窗口变化后该边界仍能生效，而不是因为它今天确实会移除行。

# %% [markdown]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 产物包含什么，又需说明哪些缺失
#
# 对本阶段刚写出的文件有两个问题。第一个是各列包含什么：null 值、零值、分布主体到尾部的距离，以及是否存在常量列。跨过某个阈值后需要给出解释，
# 但阈值本身不能得出结论。
#
# 第二个问题无法通过 null 数量回答，而且在此阶段比阶段 03 更重要。**拟合特征在模型拥有估计窗口之前尚未定义**，因此该产物*理应*短于用于估计它的面板；
# 而预期某些数据会缺失，恰恰容易让人忽略缺失的具体范围。因此覆盖率以标签声明的键为基准，与阶段 03 使用同一参照；并列查看两个阶段的缺口，
# 就能区分本阶段新增的缺失与从上一阶段继承的缺失。
#
# 本阶段允许缺失的是预热期，并且缺失发生在每个合约历史的开头。下方预算取自此处各模型声明的最长预热期，并从计划中读取而非手工填写；
# 若在最慢的拟合窗口尚未形成前就输出数值，那便是任何模型都没有生成过的值。除此之外——合约自身历史范围内的键，或最后一个拟合值之后的键——
# 要么是阶段 03 所使用的缺失规则所致，要么由本阶段负责解释；下方检查会加以区分。

# %%
BURNIN_BUDGET = max(ARIMA_BURNIN, HMM_BURNIN)
print(f"burn-in budget {BURNIN_BUDGET} settlements = the longer of the ARIMA and regime burn-ins")

report = quality_report(
    temporal_features,
    name="model-based features",
    key_columns=key,
    expected=label_universe(CASE_DIR, keys=key),
    keys=key,
    entity=["product", "position"],
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the longer of the ARIMA and regime burn-ins")
    },
)
render_quality_report(report)

# %% [markdown]
# 预热期声明只覆盖各合约历史开头，不覆盖其他缺失，因此其余部分要与阶段 03 实际提供的键进行比较。拟合需要足够行；若某个键的窗口短于预热期要求，
# 无论本阶段如何处理都不可能生成该值；若窗口已经满足预热要求但仍无值，则由本阶段负责解释。

# %%
ENTITY_COLS = ["product", "position"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=key)
sessions = (
    label_universe(CASE_DIR, keys=key)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# `quality_report` 只会在存在待分类缺失键时添加 `missing_*` 键；因此没有这些键表示“没有缺失”，而非出错。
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

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **模型估计得到的特征值，其信息集包含了估计窗口。** 这是本阶段与上一阶段的区别，由此可知：任何决定某个时段特征值的参数，都不能使用该时段或之后的数据。
#    这种风险不会表现为错误或不合理的数值，而会表现为特征在研究中有效、实际运行后却失效。
# 2. **限定参数来源只完成了一半，模型还必须向前应用。** 默认情况下，回答“市场处于哪种状态”的库调用会以整个序列为条件；后来数据到达后，它对过去时段的判断会改变。
#    应请求前向计算结果，并通过删除后续观测、确认此前的值不变来检查；C.3 做的是这种实验，而非只作断言。
# 3. **交叉验证周期并不能限定参数估计；误以为它能做到，是代价高昂的错误。** 在某周期的训练窗口上只拟合一次，再从该窗口起点开始向前滤波，对评估行具有因果性，
#    对训练行则没有；训练行会携带从自身未来抽取的参数。过程不会报错，因为周期内各行彼此一致。修正办法是制定计划：经历预热期、拟合、将拟合结果用于下一区块、再重新拟合。
#    所有模型采用该计划后，周期就不再需要限定估计，产物也不再带周期列。
# 4. **检验计划需要另一类证据。** 没有单一日期可用来比较拟合结果，因此应检查计划而非输出值：`refit_boundaries` 返回遍历实际使用的区块，
#    每个输出值都必须落在估计它的区块结束时或更晚。预热期成本也会如实报告，因为这是该安排所需的代价。
# 5. **确保检查确实可能失败。** 前向递推最直观的检验是删除序列尾部，确认之前的值不变；但在重新拟合计划下，这项测试几乎没有检验力：窗口在截断点之前结束的每个区块，
#    在两次运行中都会收到相同前缀，因此无论模型如何应用，结果都必须一致；只有截断点所在区块能提供证据。
#    此处用全序列答案替换前向答案后，测试仍以 4e-12 的差异通过。替代测试会检查本序列上的两种答案是否相差足够大；若不够大，笔记本就会停止运行，
#    因为当两种候选含义在此处一致时，无法证明文件中保存的是哪一种。应实际执行所要防范的替换，并先确认保护性检查会失败，再相信它。
# 6. **区分参数估计模型与纯变换。** ARIMA 和隐马尔可夫模型会估计参数，因此需要计划约束。傅里叶变换不估计参数，所以像滚动均值一样可直接使用完整历史。
#    E 节按列打印填充情况，使两类特征的差异清晰可见，而非假定它们相同。
# 7. **读取 t 统计量前进行两类校正，并报告校正结果。** 连续决策共享大部分结果窗口，因此未经校正的标准误偏小；一次检验一组特征，则每个特征都会增加一次误报机会。
#    两种校正都不是固定数值：第一种校正采用的数据决定了滞后阶数，因此 F 节逐特征打印该值，避免读者假定它等于预测期限。
# 8. **记录特征的实际内容，而非只记名称。** 写在文件旁的指纹让下游训练能够说明读取的是这些值的哪个版本，避免此处修复错误后，训练记录看起来仍完全相同。
#
# **已知局限。** 状态模型对平均 carry 的计算只纳入当时有结算数据的产品，其余产品的值最多向后沿用两个时段，因此参与集合并非固定。C.3 衡量了这种沿用覆盖和未覆盖的缺口。
# F 节无法衡量两个状态特征，因为它们在同一时段内对所有产品都相同；因此此处尚未确定这些特征的价值。每次估计都会保持不变，直至下一次重新拟合；
# 所以区块内部发生的变化仍由变化前估计的参数处理，状态链最久一个季度，ARIMA 最久一个月。留出集全程使用边界前最后一次估计，代价是完全不在留出集上估计参数。
# 预热期前缀没有任何特征值：最早周期从面板首个时段开始训练，因此 C.3 会报告状态链 504 时段预热期占用该周期训练数据的长度。
#
# **写入**：`features/model_based.parquet`，键为 `(timestamp, product, position)`，并在旁边记录指纹。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 会将这些特征与 [`03_financial_features`](03_financial_features.ipynb) 中的特征一并评估；第 11 章及之后的模型笔记本会同时读取两个文件。
