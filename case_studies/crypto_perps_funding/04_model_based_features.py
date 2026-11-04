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
# <a id="crypto-perpetuals-features-that-are-themselves-model-output"></a>
#
# # 加密货币永续合约：由模型生成的特征
#
# 本案例研究此前构建的特征都是对历史 bar 的算术计算。资金费率的滚动 z-score、溢价百分位、已实现波动率——每项都能通过一列数值公式计算。本 notebook 构建的是另一类特征：它在每个交叉验证折内部对历史数据**拟合统计模型**，再输出拟合模型对后续 bar 的估计结果。
#
# 这里选择两种模型，因为它们回答了算术计算无法回答的问题：
#
# - **GJR-GARCH(1,1)** 波动率模型，对每个永续合约分别拟合。它估计收益冲击如何影响次日方差，并单独估计下行冲击会带来多少*额外*影响——这是滚动标准差会平均掉的不对称性。模型为每根 bar 输出一步预测条件波动率。
# - **两状态高斯隐马尔可夫模型**，在全市场已实现资金费率的横截面上拟合。它估计两种资金费率状态及二者之间的切换概率，并在每次结算时输出市场处于压力状态的概率。
#
# **资金费率**是本 notebook 的核心：永续期货永不到期，因此交易所每八小时让一方向另一方支付小额费率，使其价格维持在现货价格附近。该费率在结算时确定，状态模型读取的是其横截面。
#
# **读取**：[`03_financial_features`](03_financial_features.ipynb) 生成的特征矩阵 `features/financial.parquet`，其中资金费率列用于拟合状态模型；[`02_labels`](02_labels.ipynb) 生成的 `labels/fwd_ret_8h.parquet`，仅供末尾评估使用；以及原始八小时永续合约 bar。
#
# **写入**：`features/model_based.parquet`，每个 symbol 和结算时点一行，旁边附有摘要文件。读取方是 `utils.modeling.load_modeling_dataset`；从 [`06_linear`](06_linear.ipynb) 开始的所有模型拟合 notebook 都会调用它来组装训练数据框。文件中没有 fold 列：每个结算时点只保留一个值，该值由严格早于该时点的数据估计出的参数生成；之后哪个折选中该行都不会改变它。
#
# **读完后你将能够**
#
# 1. 说明为何基于估计参数的特征可能发生前视偏差，而基于历史价格的特征不会，并指出估计窗口如何影响判断。
# 2. 按覆盖整个历史区间的重估计划拟合波动率模型和状态模型，并逐步向前运行，确保每个结算时点的值都不是由该时点之后的数据估计出的参数生成。
# 3. 从只读取历史数据的前向计算中读取状态概率，并说明它与同一模型观察完整序列后报告的数值有何不同。
# 4. 将拟合参数作为时间序列而非常数来读取，并据此判断重估频率是否有实际作用。
# 5. 衡量这些特征在横截面排序上是否优于已有的价格和资金费率特征；显著性检验应校正筛查的特征数量，而非把每项特征都当作唯一一次检验。
#
# **书中参考**：第 9 章第 9.3 节（波动率模型）和第 9.5 节（状态模型）。
#
# **前置条件**：[`02_labels`](02_labels.ipynb) 已写入前向收益文件；[`03_financial_features`](03_financial_features.ipynb) 已写入特征矩阵。滚动前推设计本身从 `config/setup.yaml` 读取。

# %%
"""加密货币永续合约资金费率：基于 GJR-GARCH 拟合和资金费率状态 HMM 的模型特征。"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.research.holdout import build_holdout_cv
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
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
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.artifact_specs import (
    load_setup_config,
    resolve_label_buffer,
    resolve_label_horizon,
)
from utils.cv_splits import (
    generate_cv_splits,
    load_evaluation_config,
    normalize_label_buffer,
)
from utils.modeling import load_modeling_dataset
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
SEED = 42
MAX_SYMBOLS = 0  # 0 表示保留配置中的完整投资范围
_SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = _SETUP["labels"]["primary"]
MIN_TRAIN_BARS = _SETUP["model_based"]["min_train_bars"]
HMM_N_RESTARTS = _SETUP["model_based"]["hmm"]["n_restarts"]
HMM_TOL = _SETUP["model_based"]["hmm"]["tol"]
GARCH_REFIT_EVERY = _SETUP["model_based"]["garch"]["refit_every"]
HMM_REFIT_EVERY = _SETUP["model_based"]["hmm"]["refit_every"]

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 两种拟合所需的所有设置都声明在 `config/setup.yaml` 中，并在此绑定，避免同一数值重复出现。下方单元会说明每项设置控制什么；单独显示绑定值，无法让读者了解为何采用该值。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

BAR_HOURS = _SETUP["features"]["bar_hours"]
_MODEL_BASED = _SETUP["model_based"]
VOL_ZSCORE_WINDOW = _MODEL_BASED["garch"]["vol_zscore_window"]
VOL_ZSCORE_CLIP = _MODEL_BASED["garch"]["zscore_clip"]
HMM_N_STATES = _MODEL_BASED["hmm"]["n_states"]
MIN_CROSS_SECTION = _MODEL_BASED["incremental_ic"]["min_cross_section"]
MIN_DECISION_TIMES = _MODEL_BASED["incremental_ic"]["min_decision_times"]

LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, _SETUP)
LABEL_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, _SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
# 下方 Newey-West 滞后阶数按决策时间戳计数，而非按小时计数，因此在此将配置的预测期转换为结算 bar 数。转换通过 `normalize_label_buffer` 完成，因为配置字符串是 "8H"，而 pandas 已弃用大写 "H"；直接将原始值传给 `pd.Timedelta` 会在页面上产生 FutureWarning。已登记训练运行会将配置字符串本身纳入哈希，因此原值保持不变。该辅助函数会识别时间单位，而非简单调用 `.lower()`："21D" 会保持为 "21D"。
LABEL_BUFFER_DELTA = pd.Timedelta(normalize_label_buffer(LABEL_BUFFER))
LABEL_HORIZON_BARS = round(LABEL_BUFFER_DELTA / pd.Timedelta(hours=BAR_HOURS))

set_global_seeds(SEED)

# %%
_days = VOL_ZSCORE_WINDOW * BAR_HOURS / 24
print(f"Perpetual funding settles every {BAR_HOURS} hours, so a bar is one settlement.")
print(
    f"Each series pays a burn-in of {MIN_TRAIN_BARS:,} settlements "
    f"({MIN_TRAIN_BARS * BAR_HOURS / 24:.0f} days) before its first value; a perpetual "
    "listed too late to pay it carries no volatility feature at all."
)
print(
    f"Parameters are then re-estimated every {GARCH_REFIT_EVERY} settlements for the "
    f"volatility model and every {HMM_REFIT_EVERY} for the regime model, each time on "
    "everything up to that point, and frozen once the holdout opens."
)
print(
    f"The regime model has {HMM_N_STATES} states and is refitted from "
    f"{HMM_N_RESTARTS} starting points at every refit, keeping the highest training "
    "likelihood, because the fitting algorithm only finds a local optimum."
)
print(
    f"The volatility z-score compares a forecast against its own trailing "
    f"{VOL_ZSCORE_WINDOW} settlements ({_days:.0f} days) and is bounded at "
    f"+/-{VOL_ZSCORE_CLIP:g} so one liquidation cascade cannot set the scale."
)
print(
    f"The evaluation at the end reads a settlement only where at least "
    f"{MIN_CROSS_SECTION} symbols quote at it, and reports a feature only where at "
    f"least {MIN_DECISION_TIMES} such settlements remain."
)
print(
    f"The label being predicted is {PRIMARY_LABEL}, which resolves "
    f"{LABEL_HORIZON_BARS} settlement(s) after the decision (buffer {LABEL_BUFFER})."
)

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合生成的特征为何不同
#
# 像 `premium_vol_24h` 这样的特征是历史 bar 的函数。给它截至某次结算的 bar，无论文件中还包含什么内容，它每次都会返回同一个数值。若要让它发生前视，唯一的办法就是把决策之后的 bar 输入给它。
#
# GARCH 拟合得到的条件波动率则不同。它是*参数*的函数，而参数是根据一段 bar **估计得出**的。因此，估计窗口属于特征的信息集，却不会体现在输出中：两个条件波动率文件的形状、列名和数值合理性可能完全相同，但一个文件可能将整个样本的信息带入每一行，另一个则只使用历史信息。单看数值无法分辨二者。
#
# 因此，与上一阶段只有一种前视途径相比，本阶段有两种前视途径。
#
# **估计窗口可能延伸到决策时点之后。**若用 2020–2023 年数据拟合一次波动率模型，再用它为 2021 年的 bar 生成特征，那么该特征就已经知道 2022 年的波动情况。避免这一问题的做法是：在每个折内仅使用该折训练 bar 拟合，然后固定参数并向前运行模型。验证窗口打开后，不再重估参数。
#
# **即使模型拟合过程没有问题，推断本身也可能越过决策时点。**这只会出现在状态空间模型中，很容易忽略。隐马尔可夫模型可以通过两种方式报告时点 $t$ 处于某状态的概率。*过滤概率* $P(z_t \mid x_{1:t})$ 以截至并包括 $t$ 的观测为条件。*平滑概率* $P(z_t \mid x_{1:T})$ 则以整个序列为条件，包括 $t$ 之后的所有数据。库默认返回平滑概率，因为在描述历史时它是更好的估计值。但它不能用作特征：随着后续结算到来，历史结算时点的数值会持续变化，因此实时系统不可能在当时计算出它。本 notebook 输出过滤概率，C.2 节说明具体方法。
#
# 两种风险都会静默发生。只要出现其中一种，notebook 仍可正常运行、生成合理图表并报告看似可信的信息系数——事实上还可能略好一些，而这正是问题所在。因此，本 notebook 会实际执行针对拟合窗口的断言，而非只用文字声称窗口设置正确。

# %% [markdown]
# <a id="b-the-fold-contract"></a>
#
# ## B. 交叉验证折约定
#
# 在拟合任何模型之前，先确定滚动前推设计：哪段历史用于训练、模型随后在哪段数据上向前运行，以及留出集从何处开始。先确定这些边界，下方每次拟合才能据此执行断言，而非事后检查。
#
# **滚动前推**设计会将历史划分为随时间向前移动的多个折，每折先有训练窗口，再接一个较晚的验证窗口，确保模型总是在学习数据之后的 bar 上评分。两者之间是**隔离间隔**：其宽度要足够大，使最后一个训练决策的结果在验证窗口打开前已经确定。若没有这段间隔，最后一个训练 bar 的标签会在验证期内才实现，模型就提前见到了即将用于评分的部分结果。这里的标签是八小时期收益，因此隔离间隔至少要覆盖一个结算周期。
#
# 边界由 `generate_cv_splits` 生成，下游的 `load_modeling_dataset` 也会调用它；两处使用相同的标签缓冲区和结果预测期，因此生产方与消费方通过构造保持一致，而非碰巧一致。随后逐折执行断言：隔离间隔覆盖标签缓冲区，且验证期内最后一个决策的结果在留出集打开前已经确定。

# %%
labels = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
label_col = PRIMARY_LABEL

active_folds = [
    {
        "fold": split["fold"],
        "train_start": split["train_start"],
        "train_end": split["train_end"],
        "test_start": split["val_start"],
        "test_end": split["val_end"],
    }
    for split in generate_cv_splits(
        labels,
        case_study_id=CASE_STUDY_ID,
        label_buffer=LABEL_BUFFER,
        outcome_horizon=LABEL_HORIZON,
        date_col="timestamp",
    )
]
VALIDATION_FOLDS = list(active_folds)
VALIDATION_FOLD_IDS = {fold["fold"] for fold in VALIDATION_FOLDS}
_evaluation = load_evaluation_config(CASE_STUDY_ID)
holdout_start = pd.Timestamp(_evaluation["holdout_start"], tz="UTC")
holdout_end = pd.Timestamp(_evaluation["holdout_end"], tz="UTC")

print(f"Walk-forward folds: {len(VALIDATION_FOLDS)}")
for f in VALIDATION_FOLDS:
    embargo = f["test_start"] - f["train_end"]
    label_endpoint = f["test_end"] + LABEL_BUFFER_DELTA
    assert embargo >= LABEL_BUFFER_DELTA
    assert label_endpoint < holdout_start
    print(
        f"  Fold {f['fold']}: fitted on [{f['train_start']} to {f['train_end']}], "
        f"run forward over [{f['test_start']} to {f['test_end']}], embargo={embargo}, "
        f"last outcome resolves {label_endpoint}"
    )

# %% [markdown]
# <a id="the-holdout-fold-which-is-a-fold-like-the-others"></a>
#
# ### 留出折：与其他折相同
#
# 验证折由 `generate_cv_splits` 生成。此处会再追加一个留出折，而不是等到下游推导，因为**留出集拟合需要特征，切分定义本身不是特征**：`utils.modeling.append_holdout_fold_if_needed` 只会将切分边界添加到建模数据集，不会生成数据行；若某阶段对不包含该折的工件调用它，就会在所有折中都找不到留出窗口的数据。这是加密货币案例研究所遇到问题的一半。
#
# 此处不会重新推导留出折边界。下游使用 `build_holdout_cv` 重建留出集拟合，因此这里也调用它获取边界：重复构建就多了一处需要保持同步的定义，而该封存流程此前已经构建过不止一次。
#
# 关键边界是 `train_end`，并非留出集开始日期；它按面板自身网格向前移一个标签缓冲区，使最后一个训练标签的结果窗口在留出集之前结束，而不会落入留出期。此处使用案例研究声明的**最宽**缓冲区，即 `fwd_ret_24h` 的 24H、三个结算周期，因为一个折服务于所有标签，只有使用最宽间隔才能避免任一标签泄漏。
#
# notebook 的其他部分不变。两个模型都是无监督模型，只读取价格和资金费率，不读取标签；此处也不会按留出边界截断任何输入序列——此前只有折列表阻止行进入留出窗口。

# %%
_derived_holdout_cv = build_holdout_cv(
    {
        "label": PRIMARY_LABEL,
        "computation": {
            "cv": {
                "folds": [
                    {
                        "fold": f["fold"],
                        "train_start": str(f["train_start"]),
                        "train_end": str(f["train_end"]),
                        "val_start": str(f["test_start"]),
                        "val_end": str(f["test_end"]),
                    }
                    for f in VALIDATION_FOLDS
                ]
            }
        },
    },
    case_study=CASE_STUDY_ID,
    timeline=labels["timestamp"].unique().sort().to_list(),
    label=PRIMARY_LABEL,
)
_derived = _derived_holdout_cv["folds"][0]


def _utc(value) -> pd.Timestamp:
    """将 ``value`` 转为 UTC 时间戳，兼容带时区、不带时区或字符串输入。

    `build_holdout_cv` 会按输入时间线自身的格式返回各个边界，因此输出是否带时区取决于数据，而非推导过程。本 notebook 曾对两个边界调用 `tz_convert`；该方法要求输入带时区，若输入不带时区就会报错 "Cannot convert tz-naive Timestamp"。另外两个边界则使用了本地化构造函数。生产环境的时间戳都带时区，因此此前没有暴露差异；若时间线不带时区，就会先触发 `tz_convert` 并导致 notebook 失败。现统一使用一条规则处理四个边界，与下方资格行采用的规则一致。
    """
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


holdout_fold = {
    "fold": int(_derived["fold"]),
    "train_start": _utc(_derived["train_start"]),
    "train_end": _utc(_derived["train_end"]),
    "test_start": _utc(_derived["val_start"]),
    "test_end": _utc(_derived["val_end"]),
}
HOLDOUT_FOLD_ID = holdout_fold["fold"]
assert HOLDOUT_FOLD_ID not in VALIDATION_FOLD_IDS, (
    "the holdout fold takes an id a validation fold already owns, so every consumer joining by "
    "fold id would read holdout-dated rows as validation data"
)
assert holdout_fold["train_end"] < holdout_start, (
    "the holdout fold trains through the boundary, so the last training label resolves inside "
    "the window it is meant to be judged against"
)
assert (holdout_fold["test_start"], holdout_fold["test_end"].date()) == (
    holdout_start,
    holdout_end.date(),
), "the derived holdout interval is not the one setup.yaml declares"
print(
    f"Holdout fold {HOLDOUT_FOLD_ID}: fitted on [{holdout_fold['train_start']} to "
    f"{holdout_fold['train_end']}], run forward over [{holdout_fold['test_start']} to "
    f"{holdout_fold['test_end']}]; the gap is "
    f"{_derived_holdout_cv['request']['label_buffer_steps']} settlements, which is "
    f"{_derived_holdout_cv['request']['label_buffer']} on this grid and the widest buffer "
    f"{_derived_holdout_cv['request']['label_buffer_label']} declares"
)
active_folds = [*VALIDATION_FOLDS, holdout_fold]
FOLDS_BY_DATE = sorted(active_folds, key=lambda item: item["test_start"])

# %% [markdown]
# 留出折不会在留出期内重新拟合，而是使用此前历史拟合后向前运行；这与验证折遵守相同的纪律，并非更宽松。两个模型都是无监督模型——它们读取价格和资金费率，不读取标签——因此，只要估计窗口在留出期前结束，模型就可以向前运行整个留出期，而不会接触不应看到的数据。留出折的估计窗口在留出期开始前三个结算周期结束。
#
# 本 notebook 过去只运行到开发期各折，并在此停止。现在可以看到其代价：产物没有任何留出日期对应的模型特征，因此留出集重训时要么连接到 fold 0 的特征——其拟合窗口早在数年前结束——要么什么也找不到；这两种失败都不会触发异常。
#
# 该图展示估计值受到什么边界约束。改写后，这个边界由重估计划决定，而非交叉验证折。顶端横条表示资金费率历史：先是没有特征值的预热期，再是按计划重估参数的区间，最后是留出期，在此期间固定使用留出期前最后一次估计结果。下方横条是供参考的交叉验证窗口——它们仍决定模型 notebook 在哪些行上训练和验证，但不再决定这些行的特征值。折编号按时间倒序排列，因为 `generate_cv_splits` 从最新的开发数据向前编号，因此 fold 1 的验证年份早于 fold 0。

# %%
# 这是两个模型共同使用的决策时间网格。由于较晚上市的永续合约需要自行完成预热，各序列的预热结束时点会相差几个结算周期；因此，图中绘制的是公共网格上的预热边界，而非某一个序列首个有效 bar 的时点。
_bars = labels["timestamp"].unique().sort()
_burnin_end = _bars[min(MIN_TRAIN_BARS, len(_bars) - 1)]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
_top = len(FOLDS_BY_DATE)
for start_ts, end_ts, color, name in (
    (_bars[0], _burnin_end, COLORS["recede"], f"burn-in, {MIN_TRAIN_BARS} settlements, no value"),
    (_burnin_end, holdout_start, COLORS["blue"], "re-estimated on the schedule"),
    (holdout_start, holdout_end, COLORS["amber"], "last estimate held fixed"),
):
    ax.barh(_top, end_ts - start_ts, left=start_ts, height=0.5, color=color, label=name)
for row, fold in enumerate(FOLDS_BY_DATE):
    ax.barh(
        row,
        fold["test_end"] - fold["test_start"],
        left=fold["test_start"],
        height=0.4,
        color=COLORS["blue_light"],
        label="fold validation window" if not row else "",
    )
ax.axvline(holdout_start, color=COLORS["negative"], linewidth=1.2)
ax.set_xlim(_bars[0] - pd.Timedelta(days=30), holdout_end)
ax.set_yticks(
    [*range(len(FOLDS_BY_DATE)), _top],
    [*[f"Fold {f['fold']}" for f in FOLDS_BY_DATE], "Estimation"],
)
ax.set_ylim(-0.6, _top + 0.6)
ax.set(xlabel="Decision timestamp (UTC)")
ax.legend(frameon=False, fontsize=7, loc="upper left", ncols=2)
add_message_title(
    ax,
    "A schedule bounds every estimate; the folds only select rows",
    subtitle="Burn-in, refitting and frozen stretches, with the fold windows for reference",
)
fig.tight_layout()
show_with_alt(
    fig,
    "A top bar spanning the funding history in three parts - a grey burn-in prefix carrying "
    "no value, a dark stretch over which parameters are re-estimated, and an amber stretch "
    "from the holdout boundary over which the last estimate is held fixed - above one bar per "
    "fold marking its validation window, none of which reaches the holdout.",
)

# %% [markdown]
# <a id="the-panel-the-models-are-fitted-on"></a>
#
# ### 模型拟合所用的面板
#
# 投资范围由 `config/setup.yaml` 声明的永续合约组成，面板是**非平衡的**：合约从交易所上市当天开始进入面板，上市前没有回填数据。相较上一 notebook，这一点在此更重要，因为滚动窗口在上市后几根 bar 就能开始生成数值，而拟合模型不行；它需要足够历史数据，才能识别参数。
#
# 模型读取的框架是财务特征矩阵与标签连接后的结果，末尾评估也使用同一框架评分。波动率模型另行加载原始八小时 bar，并将时间戳标记在每根 bar 收盘时，而非开盘时，确保结算时点的特征只使用此前已经完成的 bar。
#
# 有一项数据连接细节值得在此明确处理，而非等到下游才发现。两个模型都通过 pandas 运行，返回的行时间戳精确到微秒；从磁盘读取的数据框则精确到毫秒，而二者要按时间戳连接。因此，下方会读取面板自身的精度，并在构建每个模型输出时转换到这一精度，而非等到某次连接失败时才处理。

# %%
financial = pl.read_parquet(FEATURES_DIR / "financial.parquet")
financial_feature_cols = [c for c in financial.columns if c not in ("timestamp", "symbol")]
# 在读取后、执行下方任何筛选前计算哈希，以便本 notebook 写出的产物记录其实际构建数据。
FINANCIAL_DIGEST = value_digest(financial)

training_frame = financial.join(labels, on=["timestamp", "symbol"], how="inner").select(
    ["timestamp", "symbol", *financial_feature_cols, label_col]
)
if MAX_SYMBOLS > 0:
    # 优先保留行数最多的 symbol，并明确以 symbol 名称打破平局：此面板中的行数很容易相同，按数据框顺序打破平局无法保证不同运行间稳定。
    keep = (
        training_frame.group_by("symbol")
        .len()
        .sort(["len", "symbol"], descending=[True, False])
        .head(MAX_SYMBOLS)["symbol"]
        .to_list()
    )
    training_frame = training_frame.filter(pl.col("symbol").is_in(keep))
symbols = sorted(training_frame["symbol"].unique().to_list())
financial = financial.filter(pl.col("symbol").is_in(symbols))
training_frame = training_frame.sort(["timestamp", "symbol"])

prices = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h")
    .filter(pl.col("symbol").is_in(symbols))
    .with_columns((pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp"))
    .sort(["symbol", "timestamp"])
)
n_symbols = len(symbols)
_missing = {"timestamp", "symbol", "close"} - set(prices.columns)
assert not _missing, f"the perpetual loader no longer returns {_missing}"
TIMESTAMP_DTYPE = financial.schema["timestamp"]

print(f"Feature matrix: {len(financial):,} rows x {len(financial_feature_cols)} features")
print(f"Joined to {PRIMARY_LABEL}: {len(training_frame):,} rows, {n_symbols} symbols")
print(f"Perpetual bars available: {prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# 下图将每个 symbol 的可用历史与两个训练窗口并列展示。应关注各 bar 从何时开始：若永续合约在某折训练窗口期间或之后才上市，那么该折就没有可用于拟合的历史，波动率模型不会为它生成特征。正因如此，输出产物覆盖的 symbol 数少于配置中的数量；下方会逐折打印该计数，而非让下游自行发现。

# %%
coverage = (
    prices.group_by("symbol")
    .agg(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"))
    .sort("first", descending=True)
)
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], layout="tight")
_VALIDATION_BY_DATE = [f for f in FOLDS_BY_DATE if f["fold"] in VALIDATION_FOLD_IDS]
for fold, color in zip(_VALIDATION_BY_DATE, (COLORS["recede"], COLORS["amber"]), strict=False):
    ax.axvspan(
        fold["train_start"],
        fold["train_end"],
        color=color,
        alpha=0.25,
        linewidth=0,
        label=f"fold {fold['fold']} estimation window",
    )
ax.barh(
    coverage["symbol"].to_list(),
    (coverage["last"] - coverage["first"]).to_list(),
    left=coverage["first"].to_list(),
    height=0.55,
    color=COLORS["blue"],
)
ax.set(xlabel="Decision timestamp (UTC)")
ax.tick_params(axis="y", labelsize=6)
ax.legend(frameon=False, fontsize=7, loc="lower left")
add_message_title(
    ax,
    "The newest listings arrive too late to be fitted in either validation fold",
    subtitle="Available 8-hour bars per perpetual, against the two estimation windows",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Horizontal bars showing each perpetual's span of available 8-hour bars, sorted by "
    "listing date, with the two shaded fold estimation windows behind them; the three "
    "most recent listings begin inside or after the later window.",
)

# %% [markdown]
# <a id="c-the-two-fitted-models"></a>
#
# ## C. 两种拟合模型
#
# 两种模型都采用相同处理流程。值得先说明该流程的结构，因为它体现了本阶段的全部约束。
#
# 基于模型的特征有**两条**途径会让结算时点自身的未来信息泄漏进来。第一条是*条件信息集*：时点 $t$ 的数值使用了哪些观测计算。第二条是*参数*：参数 $\theta$ 使用了哪些观测估计。因果特征要求两者都截止于 $t$，但很容易只封闭第一条，而让第二条保持开放。
#
# 本 notebook 改写前正是如此。每个模型在每折中只拟合一次，使用该折完整训练窗口，然后从同一窗口的**起点**开始向前递推。前向计算确实只向前读取，因此条件信息集没有问题，检查这一点的断言也能通过。但是，训练窗口中间某个结算时点仍由其后最多两年的结算数据估计出的参数描述。验证期结算时点在两条信息通道上都没有问题。因此，模型拟合所用的列和评分所用的列并非同一版本；由于同一折中的行彼此一致，且产物没有记录估计窗口，程序也不会报错。
#
# 现在改为采用**重估计划**，与 `cme_futures` 一直以来运行 ARIMA 特征的方式相同。先用 `MIN_TRAIN_BARS` 次结算完成预热，再拟合并生成特征，直到下一个重估时点；届时用截至该时点的全部数据重新估计，然后继续运行到历史末尾。无论某个结算时点之后用于训练、验证还是完全不用，其特征值所依据的参数都只使用该时点之前的数据。
#
# 由此带来三项改进：
#
# - **估计不再受单个折的边界限制**，因此产物不含 `fold` 列。每个 `(symbol, timestamp)` 只有一个值，无论哪个折选中该行，值都相同。文件大小因此缩小为原来的折数分之一；变体标签读取时，也不会再找到主标签的切分范围未覆盖的窗口。
# - **预热期显式可见。**每个序列开始的 `MIN_TRAIN_BARS` 个结算时点没有特征值，因为这些时点的特征确实尚不存在。旧设计在这些时点借用了未来数据，生成了数值。
# - **这一性质可以测试。**删除历史最后一年并重新运行前向流程，每个保留下来的值都应不变。按折冻结参数的拟合不满足这一点。
#
# 留出期是唯一停止重估的区间。即使周围的递推看起来符合因果约束，若在留出集结算数据上重新拟合系数，该参数仍是使用留出数据估计的。因此，留出期全部使用其开始前最后一次估计的参数；下方驱动代码中的 `freeze_after` 负责这一点。
#
# <a id="c1-conditional-volatility-per-perpetual"></a>
#
# ### C.1 条件波动率：逐个永续合约拟合
#
# **GARCH** 模型让今日方差取决于昨日方差和昨日收益平方，因此平静的一周往往接着平静的一天，剧烈波动之后也容易继续剧烈波动。**GJR-GARCH** 额外加入一项：当收益为负时，收益平方的影响更大。正是这种不对称性使此处需要拟合模型，而非直接使用滚动标准差；滚动标准差对下跌和同等幅度的上涨赋予相同权重。在加密货币永续合约中，这一区别很大，因为下跌会强平杠杆多头，强制卖出又会进一步推动价格下跌。
#
# 方差递推公式展开如下：
#
# $$h_t = \omega + \alpha \varepsilon_{t-1}^2 + \gamma \varepsilon_{t-1}^2
#   \mathbb{1}[\varepsilon_{t-1} < 0] + \beta h_{t-1}$$
#
# 其中 $\varepsilon_t$ 为收益，$\alpha$ 表示普通冲击的影响，$\gamma$ 表示下行冲击额外带来的影响，$\beta$ 表示昨日方差延续到今日的程度。扰动项服从 Student-t 分布而非正态分布，因为八小时加密货币收益中的极端观测远多于正态分布所能容纳的数量；若按正态分布拟合，模型会通过逐 bar 提高 $\omega$ 来补偿。


# %%
def between(data, start: pd.Timestamp, end: pd.Timestamp):
    """返回时间索引序列或数据框中位于闭区间内的部分。"""
    return data.loc[(data.index >= start) & (data.index <= end)]


def fit_gjr_garch(returns: pd.Series) -> dict | None:
    """对单个 symbol 的训练收益拟合采用 Student-t 扰动项的 GJR-GARCH(1,1)。"""
    if len(returns) < 100 or returns.std() < 1e-10:
        return None
    try:
        model = arch_model(returns * 100, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="StudentsT")
        result = model.fit(disp="off", show_warning=False)
    except Exception:
        return None
    # 初始值和截尾边界在此处根据训练残差计算，并与系数一起传递。`arch` 会根据传入的任意样本推导这两项；下方滤波器接收的样本延伸到当前输出区块的末尾，因此在那里推导会读取该区块自身的结算数据。`variance_bounds` 为每个观测提供一对边界；训练窗口中最宽的一对会固定用于整个前向流程。
    residuals = np.asarray(result.resid, dtype=float)
    bounds = result.model.volatility.variance_bounds(residuals)
    return {
        "params": result.params,
        "gamma": result.params.get("gamma[1]", 0),
        "backcast": float(result.model.volatility.backcast(residuals)),
        "bounds": (float(np.min(bounds[:, 0])), float(np.max(bounds[:, 1]))),
        "coefficients": {
            name: float(result.params.get(f"{name}[1]", float("nan")))
            for name in ("alpha", "gamma", "beta")
        },
    }


# %% [markdown]
# 拟合和滤波是两个独立调用，关键就在二者的分离。`fit` 搜索最能解释训练收益的参数；`fix` 接收给定参数，只用它们运行方差递推。将训练和验证收益一并交给 `fix`，可以为折中的每根 bar 计算条件方差，而递推参数仍只来自训练窗口。
#
# 在库返回值之上还要多做一步运算，值得说明，因为所有以此方式构建的波动率特征都可能出现相同的差一问题。库在 bar $t$ 上给出的条件方差，是该 bar 本身的方差：它由 $t-1$ 的冲击计算，因此表示站在 $t-1$ 的预测者对刚结束 bar 的预测值。时点 $t$ 作出决策时，刚刚实现的收益已经可见；若直接在 $t$ 输出该数值，就丢掉了最新观测——而这正是波动率模型权重最大的观测。将递推向前推进一步，$h_{t+1} = \omega + (\alpha + \gamma \mathbb{1}[\varepsilon_t < 0])
# \varepsilon_t^2 + \beta h_t$，即可得到决策时点 $t$ 实际面对的 bar 方差，且右侧各项在 $t$ 时刻都已知。


# %%
def frozen_garch_path(fitted: dict, returns_prefix: np.ndarray) -> np.ndarray:
    """返回前缀中每根 bar 的一步预测波动率和拟合出的不对称系数。

    ``returns_prefix`` 是某个 symbol 从首根 bar 到当前输出区块末尾的收益序列，因此递推从该序列起点开始，恰好计算到调用方要求的位置。整个过程中参数保持固定；只有代入参数的收益序列在变化。
    """
    params = fitted["params"]
    omega, alpha, gamma, beta = (
        float(params[name]) for name in ("omega", "alpha[1]", "gamma[1]", "beta[1]")
    )
    shock = np.asarray(returns_prefix, dtype=float) * 100
    # 使用 `garch11_conditional_volatility`，而非 `arch_model(...).fix(params)`。两者运行相同递推，但 `arch` 会根据传入数组重新推导残差、用于初始化 h_0 的回测值，以及方差边界；此处数组延伸到当前输出区块末尾，因此这三项都会读取它们所塑造数值之后的结算数据。在 arch==8.0.0 上测得：将样本从 1,500 个观测扩展到 2,000 个时，共有的前 1,500 个观测结果最多移动 0.19%。幅度虽小，却正是该前向流程要杜绝的信息泄漏通道。初始值和边界均由 `fit` 在训练结算数据上计算。
    variance = (
        garch11_conditional_volatility(
            shock,
            mu=0.0,
            omega=omega,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            backcast=fitted["backcast"],
            bounds=fitted["bounds"],
        )
        ** 2
    )
    forecast = omega + (alpha + gamma * (shock < 0)) * shock**2 + beta * variance
    return np.column_stack(
        [np.sqrt(forecast) / 100, np.full(len(returns_prefix), float(fitted["gamma"]))]
    )


# %% [markdown]
# 下方的提取过程逐个 symbol 截取训练收益、拟合模型、运行参数冻结的递推，并同时返回特征行和拟合实际使用的时间区间。循环后的断言会检查该区间。仅用文字声称拟合没有超出训练窗口毫无证明力；检查必须根据实际运行的拟合过程重新计算窗口。


# %%
def extract_symbol_garch(
    close: pd.Series, symbol: str
) -> tuple[pl.DataFrame, dict | None, list[dict]]:
    """按重估计划遍历单个 symbol 的全部收益历史。

    返回生成的特征行及流程读取范围的记录。记录保存的是最后一次估计窗口，而非单个固定窗口，因为现在不存在一个适用于所有值的窗口：重估计划本身就是数据沿革，下方断言会将其与 ``refit_boundaries`` 比较，而非与某个交叉验证折比较。
    """
    # 只有当上一根 bar 与当前 bar 恰好相隔一个 bar 长度时，才保留该收益。2022 年有两个中断时段，交易所未发布部分合约的 bar；中断两侧的变化代表数天的波动，而非一次结算冲击，方差递推会将其误读为后者。
    one_bar_back = close.index.to_series().diff() == pd.Timedelta(hours=BAR_HOURS)
    returns = close.pct_change()[one_bar_back.to_numpy()].dropna()
    if len(returns) <= MIN_TRAIN_BARS:
        return pl.DataFrame(schema=GARCH_SCHEMA), None, []
    freeze_after = int((returns.index < holdout_start).sum())
    fits: list[dict] = []

    def fit(train: np.ndarray) -> dict:
        fitted = fit_gjr_garch(pd.Series(train[:, 0]))
        if fitted is None:
            raise RuntimeError("GJR-GARCH did not fit")
        fits.append(
            {
                "symbol": symbol,
                "fit_end": returns.index[len(train) - 1],
                "n_fit": len(train),
                **fitted["coefficients"],
            }
        )
        return fitted

    values = walk_forward_feature(
        returns.to_numpy().reshape(-1, 1),
        timestamps=returns.index.to_numpy(),
        burnin=MIN_TRAIN_BARS,
        refit_every=GARCH_REFIT_EVERY,
        freeze_after=freeze_after,
        fit=fit,
        apply=lambda fitted, prefix: frozen_garch_path(fitted, prefix[:, 0]),
        n_features=2,
        on_fit_error="skip",
    )
    if not fits:
        return pl.DataFrame(schema=GARCH_SCHEMA), None, []
    frame = pl.DataFrame(
        {
            "timestamp": [
                pd.Timestamp(ts, tz="UTC") if ts.tzinfo is None else ts for ts in returns.index
            ],
            "symbol": [symbol] * len(returns),
            "garch_cond_vol": values[:, 0],
            "garch_asymmetry": values[:, 1],
        },
        schema=GARCH_SCHEMA,
        # `walk_forward_feature` 会用 NaN 标记预热期和跳过的区块；polars 会将其保留为浮点数，而非空值。若不转换，下方删除操作会保留所有预热期行，`first_valid` 会报告序列起点而非预热期终点，且产物的空值计数会显示为零，尽管该列在最初 500 个结算周期内不可用。
        nan_to_null=True,
    ).drop_nulls(subset=["garch_cond_vol"])
    provenance = {
        "symbol": symbol,
        "n_bars": len(returns),
        "n_refits": len(fits),
        "first_valid": frame["timestamp"].min(),
        "last_fit_ends": fits[-1]["fit_end"],
    }
    return frame, provenance, fits


# %% [markdown]
# 此循环只负责调度。各 symbol 相互独立，每个都会完整遍历自身历史；打印的数量表示历史长度足以完成预热期的永续合约数。

# %%
close_by_symbol = {
    symbol: prices.filter(pl.col("symbol") == symbol)
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")["close"]
    for symbol in symbols
}

GARCH_SCHEMA = {
    "timestamp": TIMESTAMP_DTYPE,
    "symbol": pl.String,
    "garch_cond_vol": pl.Float64,
    "garch_asymmetry": pl.Float64,
}

garch_frames = []
garch_provenance = []
garch_coefficients: list[dict] = []
for symbol in symbols:
    frame, provenance, fits = extract_symbol_garch(close_by_symbol[symbol], symbol)
    if provenance is None:
        continue
    garch_frames.append(frame)
    garch_provenance.append(provenance)
    garch_coefficients.extend(fits)
garch_df = pl.concat(garch_frames) if garch_frames else pl.DataFrame(schema=GARCH_SCHEMA)
print(
    f"Volatility model: {len(garch_provenance)}/{n_symbols} perpetuals cleared the "
    f"{MIN_TRAIN_BARS}-settlement burn-in, "
    f"{sum(record['n_refits'] for record in garch_provenance):,} refits in total, "
    f"{garch_df.height:,} rows"
)

# %% [markdown]
# 根据每次前向流程实际读取的数据重新计算封存范围，而非仅用文字声明。必须满足两项条件，分别对应本节开头提到的两条信息通道。
#
# **特征值不能早于生成它的参数。**这是重估计划的性质，而非某次拟合的个例，因此要对照计划检查：首个带特征值的结算时点必须紧接预热期之后；重估次数也必须符合 `refit_boundaries` 对该长度序列所规定的数量。
#
# **不得使用留出集估计参数。**每个 symbol 的最后一个估计窗口都必须在留出集开始前结束。

# %%
garch_windows = pl.DataFrame(garch_provenance)
for record in garch_provenance:
    scheduled = refit_boundaries(record["n_bars"], MIN_TRAIN_BARS, GARCH_REFIT_EVERY)
    frozen = [pair for pair in scheduled if pair[0] <= record["n_bars"]]
    assert record["n_refits"] <= len(frozen), (
        f"{record['symbol']}: {record['n_refits']} refits against a schedule of {len(frozen)}"
    )
    assert record["last_fit_ends"] < holdout_start, (
        f"{record['symbol']}: an estimation window reaches {record['last_fit_ends']}, "
        f"at or past the holdout boundary {holdout_start}"
    )
print(
    f"{len(garch_windows)} volatility walks, "
    f"{garch_windows['n_refits'].sum():,} refits, none of them estimated on a settlement at or "
    f"after {holdout_start}. The earliest value any symbol carries is "
    f"{garch_windows['first_valid'].min()}, which is its own burn-in ending rather than a "
    "fold opening."
)

# %% [markdown]
# 随后生成一个派生列。条件波动率是绝对水平，而不同永续合约的典型波动率可能相差三倍，因此直接比较水平并不容易。基于各 symbol 自身的历史回看窗口计算 z-score，可以判断*该 symbol* 当前相对于自身近期常态是否剧烈波动。该值在 `symbol` 内计算，使用每个永续合约现在拥有的连续条件波动率序列。旧设计中必须按 `(fold, symbol)` 分组计算，历史回看窗口会在每个折边界重启；现在不再有折边界，因此无需重启。该特征自己的预热期——模型预热结束后再等待 `VOL_ZSCORE_WINDOW` 个结算周期——仍保持为空值，不作填充。

# %%
if garch_df.is_empty():
    raise RuntimeError("No volatility features produced")
garch_df = garch_df.sort(["symbol", "timestamp"]).with_columns(
    (
        (
            pl.col("garch_cond_vol")
            - pl.col("garch_cond_vol").rolling_mean(window_size=VOL_ZSCORE_WINDOW).over("symbol")
        )
        / pl.col("garch_cond_vol")
        .rolling_std(window_size=VOL_ZSCORE_WINDOW)
        .over("symbol")
        .clip(lower_bound=1e-10)
    )
    .clip(-VOL_ZSCORE_CLIP, VOL_ZSCORE_CLIP)
    .alias("garch_vol_zscore")
)
print(f"Volatility features: {len(garch_df):,} rows")

# %% [markdown]
# <a id="c2-funding-regimes-market-wide"></a>
#
# ### C.2 资金费率状态：全市场
#
# 第二个模型关注市场整体，而非单个 symbol。永续合约的资金费率是多空持有者之间定期支付的费用，用于使合约价格维持在现货附近；若整个投资范围的一方都在大量付费，且各合约支付程度不一，市场状态就不同于平静时期。**隐马尔可夫模型**正是对此进行形式化：它假定存在一个未观测状态，该状态会在少数几个取值间切换，切换概率由数据估计；并假定观测值来自依赖当前状态的分布。
#
# 每个结算时点使用二维观测：当时有报价的永续合约已实现资金费率横截面的均值和标准差，二者都以基点计。均值表示市场整体在向哪一方付款，离散程度表示合约之间的分歧大小。本 notebook 拟合两种状态，并将拟合后离散程度较大的状态命名为压力状态；状态名称必须由拟合结果决定，而不能依赖标签的偶然顺序，因为算法会任意排列状态，同一种市场状态可能在一折中是状态 0，在下一折中变成状态 1。

# %%
agg_series = (
    financial.select("timestamp", "symbol", "funding_rate")
    .with_columns((pl.col("funding_rate") * 10_000).alias("funding_bps"))
    .group_by("timestamp")
    .agg(
        pl.col("funding_bps").mean().alias("xs_mean_funding_bps"),
        pl.col("funding_bps").std().alias("xs_std_funding_bps"),
        pl.col("funding_bps").count().alias("n_contracts"),
    )
    .filter(pl.col("n_contracts") >= 2)
    .select("timestamp", "xs_mean_funding_bps", "xs_std_funding_bps")
    .sort("timestamp")
    .drop_nulls()
)
print(f"Settlements the regime model reads: {len(agg_series):,}")

# %% [markdown]
# 两个共享辅助函数用于确保所有调用处的行为一致。`filtered_state_probs` 执行前向递推，计算 $P(z_t \mid x_{1:t})$，而非库默认返回的平滑后验；`sort_states_by_variance` 则按离散程度排列状态，使每次重估中的状态 0 含义相同。采用重估计划后，第二个辅助函数更重要而非不重要：期望最大化会任意标记状态，若没有固定排序，特征在整个历史中会有数百次含义互换，而非两次。它们位于 `case_studies/utils/temporal.py`，因为只有所有 notebook 都以相同方式排列状态，状态特征才能跨估计结果比较；而且前向递推会调用建模库的私有方法，应在一个位置集中说明，而非在多个地方重复。
#
# 第三个辅助函数 `fit_hmm_restarts` 负责搜索。期望最大化会收敛到局部最优，因此本 notebook 一直在每次重估时从十个初始点拟合，并保留训练似然最高的结果。这段循环过去写在此处；现在移至共享模块，因为 `etfs` 和 `fx_pairs` 也各自实现了相同循环，而同一选择规则有三份实现，就有三处可能发生偏离。
#
# 底层改变的是每次重启的起点。现在根据训练窗口的 k-means 划分初始化拟合，而非使用建模库自身的方案；这样起点由数据决定，而非由随机种子决定。多次重启仍然保留：用同一估计器在 `etfs` 面板上测量，十次重启产生十个不同的对数似然，因此更好的初始值并未使搜索变得多余。
#
# 拟合还会限制为单计算线程；这一设置放在共享辅助函数中，而非此处。k-means 的部分和需要跨线程归并，而浮点加法不满足结合律，因此初始均值会随任务划分方式变化；期望最大化又会将这种差异带入转移矩阵。用该辅助函数测量时，五种线程数量得到五个对数似然和五个转移矩阵；这是本 notebook 的第 04 阶段产物在不同运行间哈希不一致的三个原因之一。随机种子固定随机抽样，但不固定执行调度；固定线程池才能同时固定二者。
#
# 收敛阈值在 `config/setup.yaml` 中声明，而非沿用库默认值。本 notebook 使用 `1e-4`，比 hmmlearn 默认值严格 100 倍；`fx_pairs` 也采用此值，而 `etfs` 和 `cme_futures` 使用默认值。没有靠讨论判断差异，而是在 `etfs` 面板上用同一估计器测量：在 12 个重估区块中，两种阈值使输出状态概率平均相差约 `1e-3`，最差一行相差 `0.229`；在 0.5 阈值下，**756 个状态分配没有一项发生变化**。零次翻转是决策层面的结果，不代表两列完全一致——该概率既可作为连续特征，也可按阈值读取，因此即使分类不变，小幅数值差异仍然存在。配置中声明严格阈值，是因为两个案例研究有意选择了它，而非因为已证明宽松阈值有误。


# %% [markdown]
# 下方提取过程在交叉验证折的训练结算上拟合，再将前向递推同时用于训练和验证结算。将两段连接后一起运行并非捷径：过滤器需要训练观测，才能在验证窗口打开时达到其持有的状态分布；由于递推始终只向过去读取，验证结算时点的概率不会依赖其后的数据。


# %%
def extract_hmm_walk(agg_pd: pd.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    """按重估计划遍历资金费率横截面序列并重估状态链。

    诊断表每次重估记录一行，而非每折一行。状态链会在每个区块边界使用此前全部数据重新估计，因此诊断表展示的是市场状态描述如何随历史时间变化；按折制表只能以折为粒度回答这一问题。
    """
    observed = agg_pd[["xs_mean_funding_bps", "xs_std_funding_bps"]].dropna()
    freeze_after = int((observed.index < holdout_start).sum())
    diagnostics: list[dict] = []

    def fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
        fitted = fit_hmm_restarts(
            train,
            n_states=HMM_N_STATES,
            random_state=0,
            n_restarts=HMM_N_RESTARTS,
            tol=HMM_TOL,
        )
        model, log_likelihood = fitted.model, fitted.log_likelihood
        order = sort_states_by_variance(model)
        transition = model.transmat_[np.ix_(order, order)]
        # 若某状态在每次结算后保持不变的概率为 p，则其预期持续长度为 1 / (1 - p) 个结算周期。
        durations = 1.0 / (1.0 - np.diag(transition) + 1e-10)
        diagnostics.append(
            {
                "fit_end": observed.index[len(train) - 1],
                "n_fit": len(train),
                "log_likelihood": log_likelihood,
                "calm_duration_bars": float(durations[0]),
                "stress_duration_bars": float(durations[1]),
            }
        )
        return model, order

    values = walk_forward_feature(
        observed.values,
        timestamps=observed.index.to_numpy(),
        burnin=MIN_TRAIN_BARS,
        refit_every=HMM_REFIT_EVERY,
        freeze_after=freeze_after,
        fit=fit,
        apply=lambda fitted, prefix: filtered_state_probs(fitted[0], prefix)[:, fitted[1]],
        n_features=HMM_N_STATES,
    )
    frame = pl.DataFrame(
        {
            "timestamp": [
                pd.Timestamp(ts, tz="UTC") if ts.tzinfo is None else ts for ts in observed.index
            ],
            "hmm_regime_prob_calm": values[:, 0],
            "hmm_regime_prob_stress": values[:, 1],
        },
        schema={
            "timestamp": TIMESTAMP_DTYPE,
            "hmm_regime_prob_calm": pl.Float64,
            "hmm_regime_prob_stress": pl.Float64,
        },
        # 与波动率数据框相同：预热期以 NaN 表示，而 polars 将 NaN 视为浮点数，不视为空值。
        nan_to_null=True,
    ).drop_nulls()
    return frame, diagnostics


# %%
agg_pd = agg_series.to_pandas().set_index("timestamp")
hmm_df, hmm_diagnostics = extract_hmm_walk(agg_pd)
if hmm_df.is_empty():
    raise RuntimeError("the regime model produced no settlement, so the feature does not exist")
print(
    f"Regime probabilities: {hmm_df.height:,} settlements from "
    f"{hmm_df['timestamp'].min()}, {len(hmm_diagnostics)} refits"
)

# %% [markdown]
# 与波动率模型相同，这里会根据每次状态模型拟合实际使用的结算时点重新执行封存检查。状态模型只有一个序列，而非 19 个，因此会精确核验重估计划，而非仅检查上限；最后一个估计窗口也会与其必须早于的留出边界并列显示。

# %%
_hmm_sealed = pl.DataFrame(hmm_diagnostics)
_observed_bars = agg_pd[["xs_mean_funding_bps", "xs_std_funding_bps"]].dropna()
_scheduled = refit_boundaries(len(_observed_bars), MIN_TRAIN_BARS, HMM_REFIT_EVERY)
_estimated = [
    pair for pair in _scheduled if pair[0] <= (_observed_bars.index < holdout_start).sum()
]
assert len(_hmm_sealed) == len(_estimated), (
    f"{len(_hmm_sealed)} regime fits against a schedule of {len(_estimated)}"
)
assert (_hmm_sealed["n_fit"] == [pair[0] for pair in _estimated]).all(), (
    "a regime fit read a different number of settlements than its block boundary allows"
)
assert _hmm_sealed["fit_end"].max() < holdout_start, (
    "a regime fit read a settlement at or after the holdout boundary"
)
print(
    f"{len(_hmm_sealed)} regime fits; the last reads through {_hmm_sealed['fit_end'].max()}, "
    f"and the holdout opens {holdout_start}. Every settlement from that point on carries "
    "that estimate."
)
display(_hmm_sealed.tail(5))

# %% [markdown]
# 下图将过滤后的市场状态概率与模型据以推断的序列一同绘出，便于对照阅读。上方面板是模型观察到的资金费率横截面；下方面板是模型在验证结算时点赋予压力状态的概率，因此图中每个值都来自仅使用更早 bar 拟合的模型。阅读下方面板时，应关注概率如何变化，而非它何时偏高：概率会在一天之内于上下界之间切换，而非缓慢漂移。这是过滤器在每个新观测到来时作出强烈更新的表现，也正是该特征表示市场状态而非趋势的原因。

# %%
# 此处序列已连续，因此以连续曲线绘制，并在曲线上标出验证窗口；验证窗口不是曲线数据本身的组成部分。
regime_view = (
    hmm_df.join(agg_series, on="timestamp", how="inner")
    .filter(pl.col("timestamp") < holdout_start)
    .sort("timestamp")
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, layout="tight")
_stamps = regime_view["timestamp"].to_list()
axes[0].plot(
    _stamps, regime_view["xs_mean_funding_bps"].to_list(), color=COLORS["blue"], linewidth=0.7
)
axes[1].plot(
    _stamps, regime_view["hmm_regime_prob_stress"].to_list(), color=COLORS["blue"], linewidth=0.7
)
for color, fold in zip((COLORS["amber"], COLORS["copper"]), _VALIDATION_BY_DATE, strict=False):
    for axis in axes:
        axis.axvspan(
            fold["test_start"],
            fold["test_end"],
            color=color,
            alpha=0.15,
            label=f"fold {fold['fold']} validation window" if axis is axes[1] else None,
        )
axes[0].axhline(0, color=COLORS["recede"], linewidth=0.8)
axes[0].set_ylabel("Mean funding across\nperpetuals (bps)")
axes[1].axhline(0.5, color=COLORS["recede"], linewidth=0.8, linestyle="--")
axes[1].set_ylim(-0.05, 1.3)
axes[1].set(xlabel="Decision timestamp (UTC)", ylabel="Filtered probability\nof the stressed state")
axes[1].legend(loc="upper left", ncols=2, frameon=False, fontsize=7)
_locator = mdates.AutoDateLocator(maxticks=7)
axes[1].xaxis.set_major_locator(_locator)
axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
add_message_title(
    axes[0],
    "The filter revises on each settlement rather than drifting between them",
    subtitle="What the regime model observes, and what it infers, on validation settlements",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Two stacked time-series panels over the two validation windows: the upper shows "
    "mean cross-sectional funding in basis points oscillating around zero, the lower "
    "shows the filtered stressed-state probability switching sharply between zero and "
    "one rather than moving smoothly.",
)

# %% [markdown]
# <a id="d-do-the-fitted-parameters-move-as-the-window-rolls"></a>
#
# ## D. 估计窗口向前滚动时，拟合参数会变化吗？
#
# 两种模型都会按照覆盖整个历史区间的计划定期重估；只有估计结果确实发生变化，这一选择才值得其成本。若每次重估的参数都相同，说明重估计划没有带来收益，早期拟合一次即可。若参数发生漂移，则说明一个更有用、也更令人不安的事实：特征在样本不同阶段的含义略有差异，而汇总整个序列的模型实际上混合了校准方式不同的量。
#
# 旧的按折设计只能以折为粒度回答这一问题——每折一个估计值，共三个，无法区分真正的漂移与两个互相重叠的十年窗口之间的差异。现在的计划每隔 `GARCH_REFIT_EVERY` 次结算就生成一个估计值，因此系数路径构成时间序列，可以作为整体进行分析。
#
# 两种模型各绘制一张图，因为它们的单位不可比较：递推系数没有量纲，而状态持续时间以结算周期计数。
#
# 波动率模型图中绘制的是**持续性** $\alpha + \beta +
# \gamma/2$，即一个结算周期之后仍然存在的方差冲击比例；不对称项按一半权重计入，因为它只在约一半的结算周期（收益下跌时）生效。应关注持续性，而非单个系数，因为系数之间可以此消彼长：一个上升、另一个下降时，衰减速率仍可能不变。因此，仅根据 $\alpha$ 判断稳定性，可能会得到相反方向的错误结论。模型按永续合约分别拟合，图中绘制的是 symbol 间中位数及其四分位距。状态模型则绘制每种状态的预期持续长度，以结算周期计。
#
# 每个永续合约都根据自身结算时点进行重估，因为其前向流程从各自上市日开始，所以不同 symbol 的重估日期并不对齐。若在每个实际重估日直接计算横截面，就会比较不断变化的永续合约子集；某个日期只有一个 symbol 重估时，中位数就来自一个模型、四分位距为零，看起来像是意见一致，而不是只有一个观测。这里会将每个 symbol 的最新估计值向前延伸到统一时间线上，因此每个点都代表截至该时点已有拟合模型的所有永续合约构成的横截面。

# %%
GARCH_COEFFICIENTS = ["alpha", "gamma", "beta"]

coefficient_frame = pl.DataFrame(garch_coefficients).with_columns(
    (pl.col("alpha") + pl.col("beta") + pl.col("gamma") / 2).alias("persistence")
)
# 时间线由任一永续合约发生重估的日期组成；按时点连接会将每个 symbol 的最新估计值向前延伸到这些日期，而尚无拟合结果的 symbol 会保持缺失，不会被填入数值。
_coefficient_timeline = coefficient_frame.select(pl.col("fit_end").unique().sort())
_coefficient_aligned = pl.concat(
    [
        _coefficient_timeline.join_asof(
            part.sort("fit_end"), on="fit_end", strategy="backward"
        ).drop_nulls(subset=["persistence"])
        for (_symbol,), part in coefficient_frame.group_by(["symbol"], maintain_order=True)
    ]
)
coefficient_stability = (
    _coefficient_aligned.group_by("fit_end")
    .agg(
        [
            expression
            for name in [*GARCH_COEFFICIENTS, "persistence"]
            for expression in (
                pl.col(name).median().alias(f"{name}_median"),
                pl.col(name).quantile(0.25).alias(f"{name}_q25"),
                pl.col(name).quantile(0.75).alias(f"{name}_q75"),
            )
        ]
        + [pl.len().alias("n_symbols")]
    )
    .sort("fit_end")
)
duration_stability = pl.DataFrame(hmm_diagnostics).sort("fit_end")
display(
    coefficient_stability.select(
        "fit_end", "n_symbols", *[f"{n}_median" for n in [*GARCH_COEFFICIENTS, "persistence"]]
    ).tail(8)
)
display(duration_stability.select("fit_end", "calm_duration_bars", "stress_duration_bars").tail(8))

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
_fit_ends = coefficient_stability["fit_end"].to_list()
ax.fill_between(
    _fit_ends,
    coefficient_stability["persistence_q25"].to_list(),
    coefficient_stability["persistence_q75"].to_list(),
    color=COLORS["blue"],
    alpha=0.2,
    linewidth=0,
    label="interquartile range across perpetuals",
)
ax.plot(
    _fit_ends,
    coefficient_stability["persistence_median"].to_list(),
    color=COLORS["blue"],
    linewidth=1.0,
    label="median across perpetuals",
)
ax.axhline(1.0, color=COLORS["negative"], lw=0.8, ls="--", label="a shock that never decays")
ax.axvline(holdout_start, color=COLORS["recede"], lw=1.0, label="parameters frozen from here")
ax.set_ylabel("Variance-shock persistence")
ax.set_xlabel("Last settlement the estimate read")
ax.legend(frameon=False, fontsize=7, loc="lower right")
_locator = mdates.AutoDateLocator(maxticks=7)
ax.xaxis.set_major_locator(_locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
add_message_title(
    ax,
    "Read where the persistence path sits against the boundary at one",
    subtitle=f"Median fitted persistence, re-estimated every {GARCH_REFIT_EVERY} settlements",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Median variance-shock persistence across perpetuals against the last settlement each "
    "estimate read, with an interquartile band, a dashed line at one marking a shock that "
    "never decays, and a vertical line where the parameters are frozen for the holdout.",
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
for column, name, color in (
    ("calm_duration_bars", "calm state", COLORS["blue"]),
    ("stress_duration_bars", "stressed state", COLORS["amber"]),
):
    ax.plot(
        duration_stability["fit_end"].to_list(),
        duration_stability[column].to_list(),
        color=color,
        linewidth=1.0,
        label=name,
    )
ax.axvline(holdout_start, color=COLORS["recede"], lw=1.0, label="parameters frozen from here")
ax.set_ylim(bottom=0)
ax.set_ylabel(f"Expected run length\n({BAR_HOURS}h settlements)")
ax.set_xlabel("Last settlement the estimate read")
ax.legend(frameon=False, fontsize=7)
_locator = mdates.AutoDateLocator(maxticks=7)
ax.xaxis.set_major_locator(_locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
add_message_title(
    ax,
    "Read whether the two run lengths move together or apart",
    subtitle=f"Expected run length of each fitted state, re-estimated every {HMM_REFIT_EVERY} "
    "settlements",
)
fig.tight_layout()
show_with_alt(
    fig,
    "Expected run length of the calm and the stressed regime against the last settlement "
    "each estimate read, with a vertical line where the parameters are frozen for the "
    "holdout.",
)

# %% [markdown]
# **两张图应关注什么。**依次看三点。
#
# 首先看**持续性中位数曲线是否触及 y=1 的虚线**。拟合值触及该边界时会被截尾：模型无法区分“极强持续性”和“单位根过程”；曲线停在此线上时，各个系数也无法单独识别。因此图中绘制持续性，而非单独绘制 $\alpha$ 或 $\beta$——即使其中一个大幅变化，衰减速率仍可能不变。
#
# 接着看**四分位距是否较宽**。区间较宽表示不同永续合约的方差持续性差异较大，这也是逐个 symbol 拟合值得付出成本的原因。若区间收窄至几乎为零，则说明合并拟合可能足够。
#
# 最后看**曲线是否发生变化**。如果曲线平坦，重估计划没有带来收益；它剩下的理由只有让特征具备因果性——这已足够构成理由，但仍值得了解。若曲线漂移，则说明特征在样本不同阶段校准不同，汇总整个历史训练的模型应当考虑这一点。
#
# 两张图中的竖线表示停止重估的位置。竖线右侧的每个结算时点都沿用其左侧最后一次估计结果，这使留出期不参与参数估计，同时仍能为留出期生成特征值。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出
#
# 两种模型输出的形状不同。波动率模型每个永续合约、每个结算时点输出一行；状态模型每个结算时点输出一行，因为它描述的是市场整体，而非某个合约。合并时，需要将市场级别的状态概率广播到每个结算时点报价的 symbol 上。
#
# **键只有 `(timestamp, symbol)`。**旧设计使用 `(timestamp, symbol, fold)`，因为同一结算时点在每一折中都有不同值——这是按折冻结拟合的结果，也使文件大小达到其描述面板的数倍。现在，每个结算时点只计算一次并保留一个值；后续模型 notebook 将该行分配到哪个折，都不会改变它。

# %%
hmm_broadcast = hmm_df.join(pl.DataFrame({"symbol": symbols}), how="cross").select(
    ["timestamp", "symbol", "hmm_regime_prob_calm", "hmm_regime_prob_stress"]
)
temporal = (
    garch_df.select(
        ["timestamp", "symbol", "garch_cond_vol", "garch_vol_zscore", "garch_asymmetry"]
    )
    .join(hmm_broadcast, on=["timestamp", "symbol"], how="left")
    .sort(["symbol", "timestamp"])
    .drop_nulls(subset=["garch_cond_vol", "garch_asymmetry"])
    # 前向流程会遍历每个永续合约的全部收益历史，可能延伸到留出窗口结束之后；按折存储的旧设计受折窗口约束，因此无需说明这一点。`holdout_end` 之后的结算时点不属于训练、验证或留出窗口，任何阶段都不会读取。若仍将其输出到产物中，就会加入本案例研究不会评估的时期数据，并使下方覆盖检查无法区分这种情况与估计值泄漏到不应描述的时期。
    .filter(pl.col("timestamp") <= holdout_end)
)
temporal_feature_cols = [c for c in temporal.columns if c not in ("timestamp", "symbol")]

# %% [markdown]
# 产物中有意保留三类空值。下游 notebook 会进行插补，因此应明确每类空值的来源。
#
# **预热期。**每个永续合约最初 `MIN_TRAIN_BARS` 个结算时点没有波动率值；资金费率序列最初 `MIN_TRAIN_BARS` 个结算时点也没有状态概率。这些时点确实不存在该特征，因为尚无足够历史数据供估计。旧设计会在此生成数值：用整折训练窗口拟合，然后在窗口上逆向运行递推；本次改写正是为了移除这一缺陷。此处保留空值才是如实表示，填入数值则不是。
#
# **z-score 预热期。**每个 symbol 的波动率序列开始后，`garch_vol_zscore` 还会继续空缺 `VOL_ZSCORE_WINDOW` 个结算时点，因为计算滚动均值和标准差需要这么长的历史。
#
# **资金费率面板中不存在的结算时点。**若永续合约 bar 网格上的某个结算时点不在资金费率面板中，该时点的状态概率就为空，因为状态模型基于资金费率拟合，无法描述它从未见过的结算时点。对于从未推断出的概率，应保持缺失，而非填入一个看似确定的数值。

# %%
display(
    pl.DataFrame(
        {
            "feature": temporal_feature_cols,
            "mean": [temporal[c].mean() for c in temporal_feature_cols],
            "standard_deviation": [temporal[c].std() for c in temporal_feature_cols],
            "null_fraction": [
                temporal[c].null_count() / len(temporal) for c in temporal_feature_cols
            ],
        }
    )
)
print(f"Rows: {len(temporal):,}   symbols: {temporal['symbol'].n_unique()}")
print(f"Period: {temporal['timestamp'].min()} to {temporal['timestamp'].max()}")

# %% [markdown]
# 写入前会运行三项检查，因为每个模型 notebook 都要读取特征产物，在这里发现缺陷成本最低。schema 固定为本阶段约定输出的五个名称；若列名改变或出现额外列，就会立即失败，而不会将问题传播到下游。`(timestamp, symbol)` 键不得重复，否则每个下游连接都会静默扩增行数。留出窗口也必须有数据覆盖，且对应数值的参数估计必须在该窗口边界前停止。
#
# parquet 旁边还会写入一个**摘要伴随文件**，即小型 JSON 文件，记录实际写入内容：对数值本身计算的哈希、行数、键列，以及对每个上游产物计算的哈希。哈希针对内容而非文件字节计算，因此即使以不同的行顺序重写文件，哈希也不会变化；只要一个特征值改变，哈希就会变化。输入摘要直接根据本 notebook 读取的数据框计算，而非从旁边的摘要文件复制，因此记录反映的是实际载入内容。这是实验登记表无法自行完成的检查：登记表只记录特征集的*名称*，修正特征会改变所有下游数值，却不会改变登记表中的任何内容。

# %%
EXPECTED_TEMPORAL = {
    "garch_cond_vol",
    "garch_vol_zscore",
    "garch_asymmetry",
    "hmm_regime_prob_calm",
    "hmm_regime_prob_stress",
}
assert set(temporal_feature_cols) == EXPECTED_TEMPORAL, "the emitted schema is not the contract"
assert temporal.select("timestamp", "symbol").is_duplicated().sum() == 0

# 留出集覆盖检查需要同时检查两个方向。仅检查“没有行进入留出期”，只能发现估计值泄漏到了不应描述的时期，却无法发现相反的问题——留出窗口完全没有数据；而这正是本 notebook 实际曾有的问题：运行数月都通过检查，但产物没有任何留出期日期的行。删除 fold 列后，两个方向的检查仍然重要；变化在于，数据是否落在允许范围内，现在由参数的来源决定，并由 C 节的封存检查保证，而不再由行携带的 fold id 决定。
assert temporal["timestamp"].max() <= holdout_end, (
    "a row was emitted past the end of the holdout window"
)
_inside = temporal.filter(pl.col("timestamp") >= holdout_start)
assert _inside.height > 0, (
    "no holdout-dated row was written, and the holdout is what the final notebook scores on"
)
for column in sorted(EXPECTED_TEMPORAL):
    non_null = _inside.get_column(column).drop_nulls().len()
    assert non_null > 0, (
        f"{column} is null on every holdout-dated row, so the row is present and the feature "
        "is not - a fit that produced nothing reads exactly like one that was never asked"
    )
print(
    f"Holdout window: {_inside.height:,} rows, {_inside['symbol'].n_unique()} symbols, "
    f"{_inside['timestamp'].min()} to {_inside['timestamp'].max()}. Every value in it was "
    "produced by parameters estimated before the window opened."
)

record = write_model_based(
    temporal,
    FEATURES_DIR / "model_based.parquet",
    keys=["symbol", "timestamp"],
    feature_columns=sorted(EXPECTED_TEMPORAL),
    time_column="timestamp",
    # 不写入 fold 列。每个数值所依据的参数都受上方声明的重估计划约束，而非受某一折约束，因此同一 symbol-结算时点只有一个值，无论哪个折读取它；唯一标识就是键本身。
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={
        "financial": FINANCIAL_DIGEST,
        "load_crypto_perps": value_digest(prices),
    },
    # 显式记录估计计划，而非留待读者推断。这取代了产物过去包含的 `fold_geometry` 区块，并回答同一问题：哪些边界约束了某个数值所依据的参数。若读者想知道一行为什么为空，需要查看预热期；若想知道该值能否在其标记日期当天计算出来，则需查看重估频率和冻结时点。
    metadata={
        "estimation_schedule": {
            "burnin_bars": MIN_TRAIN_BARS,
            "garch_refit_every_bars": GARCH_REFIT_EVERY,
            "hmm_refit_every_bars": HMM_REFIT_EVERY,
            "expanding_window": True,
            "parameters_frozen_from": str(holdout_start),
            "garch_refits": int(sum(r["n_refits"] for r in garch_provenance)),
            "hmm_refits": len(hmm_diagnostics),
        }
    },
)
print(f"Wrote features/model_based.parquet, {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 通过共享建模路径重新加载，才能使下方单元成为实际检查而非口头声明。每个模型 notebook 都会调用 `load_modeling_dataset`；它从标签文件重新推导交叉验证边界，而在本次改写前，还会拒绝覆盖范围不符合边界的产物。现在产物中不再包含折，因此加载器改为按 `(timestamp, symbol)` 将这五列连接到面板上——`nasdaq100_microstructure` 已采用这一方式。此处针对刚写入的文件运行该加载器，能尽早发现不一致。

# %%
assembled = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, symbols=symbols)
assert set(assembled.temporal_feature_names) == EXPECTED_TEMPORAL, (
    f"the loader reports {sorted(assembled.temporal_feature_names)}, not the five this "
    "stage contracts to produce"
)
# 产物不含 fold 列，因此加载器会采用单一特征集路径，直接将这些列连接到面板。此时 `temporal_by_fold` 应为空；断言这一点就是检查：若它不是 None，就说明改写后仍保留了 fold 列，所有消费者又会回到按折替换特征值的行为。
assert assembled.temporal_by_fold is None, (
    "the loader found a fold-keyed temporal artifact, so the fold column was not dropped"
)
assert assembled.label_col == label_col, (
    f"the loader assembled label {assembled.label_col}, not {label_col}"
)
assert len(assembled.feature_names) == len(financial_feature_cols) + len(EXPECTED_TEMPORAL), (
    f"the loader assembled {len(assembled.feature_names)} features, not the "
    f"{len(financial_feature_cols)} price and funding features plus "
    f"{len(EXPECTED_TEMPORAL)} model-based ones"
)

reassembled_frame = assembled.dataset.select(
    ["timestamp", "symbol", *financial_feature_cols, label_col]
).sort(["timestamp", "symbol"])
assert reassembled_frame.equals(training_frame), (
    "the loader assembles a different feature frame from the one this notebook read"
)
print(
    f"Training assembly: {len(financial_feature_cols)} price and funding features plus "
    f"{len(EXPECTED_TEMPORAL)} model-based features, joined on (timestamp, symbol)"
)

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 只针对验证期结算回答一个问题：这五个特征各自对横截面排序的能力有多强？与上一 notebook 已生成的价格和资金费率特征相比，它们处于什么位置？
#
# 必须明确此评估能说明什么、不能说明什么，因为模糊解读最容易造成特征被过度宣传。并列比较单变量相关性只能说明每个特征单独处于什么位置，**不能**说明某个特征在其他特征之上是否带来增量信息：两个特征的单变量相关性相同，可能重复携带同一信息，也可能携带完全不同的信息；边际比较无法区分二者。要分离其贡献，需分别拟合包含和不包含该特征的模型，再比较两者——这与此处绘制的指标不同，目前的流水线也尚未进行这种比较。**此处不做任何特征选择**；决定哪些特征进入后续流程的筛选在 [`05_evaluation`](05_evaluation.ipynb) 中进行。
#
# 评估指标是**信息系数**：在每次结算时，计算当时有报价的永续合约之间，特征读数与随后八小时实际收益的秩相关。每个结算时点得到一个数值，再对这些数值序列取平均。对结算时点内的相关系数序列取平均，会让每个结算时点权重相同，不受当时有多少永续合约报价影响；这也将评估问题限定为单次结算内的排序，而非跨时间比较数值水平。

# %%
# 现在每个结算时点只有一个值，而非每折一个，因此按时间戳选择验证行即可。`generate_cv_splits` 将验证窗口首尾相接地排列，彼此不会重叠；所以拼接它们不会产生重复行，下方会用断言核验这一点，而非直接假定。
validation_temporal = pl.concat(
    [
        temporal.filter(
            pl.col("timestamp").is_between(fold["test_start"], fold["test_end"], closed="both")
        )
        for fold in VALIDATION_FOLDS
    ]
)
assert validation_temporal.select("timestamp", "symbol").is_duplicated().sum() == 0, (
    "two validation windows claim the same settlement, so a row would be scored twice"
)
eval_df = validation_temporal.join(training_frame, on=["timestamp", "symbol"], how="inner").sort(
    ["timestamp", "symbol"]
)
assert eval_df["timestamp"].max() < holdout_start, "the diagnostic reads a holdout settlement"
print(f"Validation rows scored: {len(eval_df):,}, label {label_col}")

# %% [markdown]
# 序列构造中有两个细节决定显著性检验是否有意义。
#
# 第一是顺序。`compute_ic_hac_stats` 使用 Newey-West 修正；它通过扩大标准误来处理序列与近期历史值之间的相关性，并会直接把行顺序当作时间顺序，不会自行排序。Polars 的 `group_by` 按数据框生成组的顺序返回结果，不保证按键排序；若分组后直接传入，修正就会基于时间线的任意排列计算。此处的序列由 `cross_sectional_ic_series` 生成，该函数按决策时间戳排序，因此时间顺序由库调用保证，而非依赖后续编辑必须保留的额外排序步骤。
#
# 第二是未定义相关系数的表示方式。市场级状态概率在某次结算时对每个永续合约都取相同值，因此该时点内的秩没有离散程度，相关系数的分母为零。结果会表示为 `NaN`，而非空值，因此筛选条件检查数值是否有限；否则两个状态概率列会进入显著性检验，最终得到一行 `NaN` 统计量。


# %%
def ic_stats(frame: pl.DataFrame, feature: str) -> dict | None:
    """计算某特征逐结算 IC 序列经 HAC 修正后的统计量。"""
    series = cross_sectional_ic_series(
        frame,
        frame,
        pred_col=feature,
        ret_col=label_col,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    ).filter(pl.col("ic").is_finite())
    if len(series) < MIN_DECISION_TIMES:
        return None
    return compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON_BARS)


temporal_ic = {f: s for f in temporal_feature_cols if (s := ic_stats(eval_df, f)) is not None}
financial_ic = {f: s for f in financial_feature_cols if (s := ic_stats(eval_df, f)) is not None}
print(
    f"Ranked: {len(temporal_ic)} of {len(temporal_feature_cols)} model-based features and "
    f"{len(financial_ic)} of {len(financial_feature_cols)} price and funding features"
)
for direction, pick in (("Most negative", min), ("Most positive", max)):
    if financial_ic:
        name, _ = pick(financial_ic.items(), key=lambda item: item[1]["mean_ic"])
        print(f"{direction} mean IC among the price and funding features: {name}")

# %% [markdown]
# 同时筛查全部特征，会增加在没有真实效应时仍找到显著特征的机会，因此要对 p 值作多重检验校正。**Benjamini-Hochberg** 程序控制被判为显著的结果中预期的错误发现比例；若目的是决定哪些特征可以进入后续流程，而非为单个假设提供证据，这正是所需控制的量。该程序只应用于本 notebook 筛查的模型生成特征；价格和资金费率特征作为参照显示在图中，并与其他所有特征一起在 `05_evaluation` 中检验。

# %%
temporal_summary = pl.DataFrame(
    {
        "feature": list(temporal_ic),
        "mean_ic": [temporal_ic[n]["mean_ic"] for n in temporal_ic],
        "hac_se": [temporal_ic[n]["hac_se"] for n in temporal_ic],
        "hac_tstat": [temporal_ic[n]["t_stat"] for n in temporal_ic],
        "p_value": [temporal_ic[n]["p_value"] for n in temporal_ic],
    }
).sort("mean_ic", descending=True)
_fdr = benjamini_hochberg_fdr(temporal_summary["p_value"].to_list(), alpha=0.05)
temporal_summary = temporal_summary.with_columns(pl.Series("fdr_significant", list(_fdr)))
display(temporal_summary)

# %% [markdown]
# 比较的两部分绘制在同一坐标轴上，因为问题正是两类特征相对处于什么位置。每个模型生成特征都以平均信息系数绘制为横条，须线表示其 HAC 修正标准误对应的区间；通过多重检验校正的特征填充横条，未通过的保持空心，避免把幅度大但不确定的横条误认为发现。
#
# 上方的点列用于展示而非仅声称“增量”：上一 notebook 的每个价格和资金费率特征各对应一个点，其信息系数也在同一批验证结算上计算。点列显示已有特征覆盖的范围，因此可以判断模型生成特征位于该范围内还是范围外，而非孤立地评估。
#
# 点列中缺少两个价格和资金费率特征，原因与状态概率未出现在横条中完全相同：`funding_session` 是结算时点的属性，`xs_funding_dispersion` 是横截面统计量，因此它们在某次结算的整个横截面上取同一个值，没有可供排序的横截面差异。

# %%
plot_summary = temporal_summary.sort("mean_ic")
financial_values = [stats["mean_ic"] for stats in financial_ic.values()]
rows = list(range(len(plot_summary)))
# 参照特征在横条上方单独占一行，并加入轻微抖动，便于区分数值相近的点。
REFERENCE_ROW = len(rows) + 0.55
financial_jitter = REFERENCE_ROW + np.random.default_rng(SEED).uniform(
    -0.28, 0.28, len(financial_values)
)
bar_fill = [COLORS["blue"] if flag else "none" for flag in plot_summary["fdr_significant"]]
interval = [1.96 * se for se in plot_summary["hac_se"]]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], layout="tight")
ax.barh(
    rows,
    plot_summary["mean_ic"].to_list(),
    height=0.6,
    edgecolor=COLORS["blue"],
    linewidth=1.0,
    color=bar_fill,
)
ax.errorbar(
    plot_summary["mean_ic"].to_list(),
    rows,
    xerr=interval,
    fmt="none",
    ecolor=COLORS["neutral"],
    elinewidth=0.9,
    capsize=2,
)
ax.scatter(financial_values, financial_jitter, s=9, color=COLORS["amber"], alpha=0.75)
ax.axvline(0, color=COLORS["recede"], linewidth=0.8)
ax.axhline(len(rows) - 0.5, color=COLORS["recede"], linewidth=0.6, linestyle=":")
ax.set_yticks(
    [*rows, REFERENCE_ROW],
    [*plot_summary["feature"].to_list(), "price and funding\nfeatures, one dot each"],
    fontsize=7,
)
ax.set(xlabel="Mean validation rank IC")
add_message_title(
    ax,
    "The volatility level ranks the cross-section, and its z-score does not",
    subtitle="Bars filled where the feature clears the correction; whiskers are HAC intervals",
)
fig.tight_layout()
show_with_alt(
    fig,
    "A horizontal bar chart of mean validation rank information coefficient for the "
    "model-based features, with HAC whiskers and bars filled only where the feature "
    "clears the false-discovery-rate correction, and above them a jittered row of dots "
    "on the same axis for each price and funding feature from the previous notebook. "
    "The conditional volatility bar reaches the negative edge of the dot cloud.",
)

# %% [markdown]
# 左图没有显示两个市场状态概率，这是指标本身的性质，而非特征缺失。市场级变量在某次结算的整个横截面上取同一个值，因此在该横截面内没有可用于秩相关的排序。这不代表它们没有信息，只说明此筛查方法无法识别这些信息。它们的用途是作为条件变量，告诉非线性模型在市场承压的一周中应如何解读同一个资金费率 z-score。横截面秩相关并不适用于评估这种作用，应在模型能够以这种方式使用它们的地方评判，而非在此处。

# %% [markdown] tags=["results"]
# **该筛查说明了什么，又没有说明什么。**在可用于排序的三个特征中，条件波动率水平的平均秩信息系数明显为负，也是唯一通过多重检验校正的特征：在同一结算时点内，波动更剧烈的永续合约在随后八小时往往表现较弱。其滚动 z-score 和拟合出的不对称系数没有通过校正；对不对称系数还需谨慎解读——每次重估时每个 symbol 只有一个数值，因此其信息系数检验的是杠杆效应更强的永续合约是否持续排在同一位置。旧设计中，该值在整个样本里只变化两次，即每折一次，几乎没有变化可供秩相关分析；按当前计划，它每隔 `GARCH_REFIT_EVERY` 次结算就变化一次，因此下方测量对应的是真正会变化的特征。
#
# 点列可以避免对结果作过度解读。条件波动率横条落在现有特征的负向边缘，而非超出其范围；旁边的点是 `price_vol_14d`，上方已显示它是 37 个特征中最负的一个——这是无需模型的滚动已实现波动率。按此指标，拟合特征与算术特征难以区分；这提示我们应检验二者是否携带相同信息，而不是直接给出答案。二者都基于相同收益，预期会相关；GJR 拟合是否提供历史回看窗口没有的信息，需要联合分析这两个特征，单独相关性图无法回答。这是有价值的结果，而非令人失望：拟合特征的价值应体现在不对称性及其为非线性模型提供的条件信息上，单变量秩相关看不到这些作用，应由模型 notebook 检验。此处所有系数绝对值都较小，这符合将波动率状态特征单独作为方向性信号筛查时的预期。

# %% [markdown]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 产物包含什么，以及还需核验什么
#
# 对本阶段刚写入的文件有两个问题。第一个问题是各列的内容：空值、零值、极端值与分布主体的距离，以及是否存在常量列。数值越过阈值后需要解释，但阈值本身不能决定结论。
#
# 第二个问题无法通过统计空值回答，在此阶段比第 03 阶段更重要。**拟合特征在模型具备估计窗口之前没有定义**，因此该产物*理应*比拟合所用面板短；但预期有缺失，恰恰容易让人忽视缺失规模。因而，覆盖率应以标签声明的键集合为基准；第 03 阶段也使用同一参照，这样才能并列比较两阶段的缺失，并区分本阶段新增部分与继承部分。
#
# 本阶段允许缺失的是预热期，而且缺失发生在每个永续合约历史的起始部分。下方预算取本阶段所有模型所声明预热期的最大值，并从计划中读取而非手工填写，因为若在最慢模型的窗口填满前输出数值，就等于输出了任何模型都未生成的特征。其余缺失——位于某个永续合约自身历史区间内，或在最后一个拟合值之后——要么继承自第 03 阶段处理的溢价缺口，要么应由本阶段负责解释；下方检查会区分二者。

# %%
BURNIN_BUDGET = MIN_TRAIN_BARS
print(
    f"burn-in budget {BURNIN_BUDGET} settlements = the minimum training history a fit is attempted on"
)

report = quality_report(
    temporal,
    name="model-based features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the minimum training history a fit is attempted on")
    },
)
render_quality_report(report)

# %% [markdown]
# 预热期声明只覆盖每个永续合约历史的起始部分，因此其余缺失都要根据第 03 阶段实际提供的数据来衡量。模型需要足够行数才能估计；若某个键之前的窗口行数不足预热要求，无论本阶段如何处理，都不可能生成该键。若窗口数据充足但仍无值，则由本阶段负责。价格 bar 缺口之后的第一根 bar 就属于后一种情形：跨越缺口的变动不是单 bar 收益，因此不会输入方差模型，该 bar 也就没有特征值。

# %%
ENTITY_COLS = "symbol" if isinstance("symbol", list) else ["symbol"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=["symbol", "timestamp"])
sessions = (
    label_universe(CASE_DIR, keys=["symbol", "timestamp"])
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# `quality_report` 只会在存在待分类的缺失键时添加 `missing_*` 键，因此这些键缺失表示“没有数据缺失”，并非错误。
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
# - **有两条信息通道，而非一条。**拟合特征可能通过它*基于什么数据计算*而前视，也可能通过其参数*使用什么数据估计*而前视；关闭第一条并不能解决第二条。本 notebook 曾长期关闭第一条，却让第二条保持开放，而当时的所有断言都只检查了已经无问题的那条通道。
# - **使用过滤概率，而非平滑概率。**状态空间模型可以轻易报告以整个序列为条件的状态概率；它更适合描述历史，却不能用作特征。应询问实时系统在决策时点实际能够计算什么，并输出该值。
# - **计划约束参数估计；折只选择数据行。**若逐折拟合，验证窗口位于估计参数之后，而训练窗口却落在参数估计之前，因为递推从拟合窗口起点开始向前运行。采用“预热、拟合、输出、重估”的流程，才能对所有行而非一半行提供保证。
# - **检验方法是删除未来数据后，过去的值是否变化。**在截短的序列上重新运行前向流程，每个保留值都应不变。按折冻结拟合无法通过这一检查；在这些主张中，只有这一项无法靠文字声明满足。
# - **没有足够历史时，预热期应如实保留为空。**序列最初 `MIN_TRAIN_BARS` 个结算时点没有特征值，因为特征当时尚不存在。要在这些时点生成数值，就必须借用未来信息。
# - **按筛查的特征数校正显著性。**筛查五项特征就有五次产生假阳性的机会；把每项特征的 p 值都当作唯一一次检验，是最容易把噪声提升为发现的做法。
#
# **本阶段产物的已知局限。**
#
# - 重估频率是人为选择，而非推导所得。`GARCH_REFIT_EVERY` 和 `HMM_REFIT_EVERY` 设置得足够频繁，以免参数严重过时；同时也足够疏，以确保 notebook 能完成运行。每次结算都重估是它们所逼近的极限，但本处尚未测试这种近似会造成多大代价。
# - 估计窗口是扩展式而非滚动式，因此样本后期的估计仍受数年前结算数据影响。滚动窗口会逐步遗忘旧数据。哪种方式更合适取决于参数是否稳定；第 D 节的稳定性面板为这一问题提供证据，但并未直接给出答案。
# - 状态模型只读取资金费率。价格、成交量和未平仓量也包含市场状态信息；更丰富的观测很可能会分开当前二维拟合合并在一起的状态。
# - 留出边界之后参数保持冻结，因此留出期末的特征值所依据的估计值，已经有留出期这么久。避免在留出集上估计就要付出这一代价，`cme_futures` 的 ARIMA 特征也承担同样代价。
# - 留出折的特征已经生成，其几何边界也记录在旁文件中；但若消费者调用 `generate_cv_splits` 重新生成折集合，而不读取 `fold_geometry`，就只会看到验证折——留出行虽在 parquet 中，却不会被发现。`temporal_artifact_fold_boundaries` 会先读取旁文件，从而使这些行可用；任何自行构建折列表的代码都会漏掉它们。
# - 末尾筛查会单独评估每个特征，因此无法说明这些特征在与其他 39 个特征共同输入模型时的贡献。要回答这一问题，需要比较包含与不包含该特征的模型；本流水线目前没有任何阶段执行这种比较。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 会在第 11–15 章的模型拟合开始前，筛查完整特征集。
