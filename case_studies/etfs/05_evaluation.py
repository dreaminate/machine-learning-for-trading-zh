# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="etfs-which-features-carry-information-about-the-forward-return"></a>
#
# # ETF：哪些特征包含前向收益信息
#
# 第 8 章和第 9 章为本案例研究构建了两个特征矩阵。`financial.parquet` 包含对历史 K 线进行计算的特征——滚动收益、波动率和振荡指标。此前两个 Notebook 都没有检验这些特征是否具有预测能力；`04_model_based_features` 还写出了 `model_based.parquet`，其中各列是在每个滚动前推窗口内拟合的模型输出。本 Notebook 将逐个特征检验其预测能力。
#
# 评价指标为**信息系数**，简称 IC：在每个日期，根据特征对 ETF 排序，再按其随后一个月获得的收益排序，并计算两组排名之间的相关性。这样每个日期得到一个数值，开发样本上则得到一个序列。之后所有分析都针对该序列进行推断：考虑相邻月收益重叠后，平均值还剩多少信息；再考虑同时检验所有特征后，又有多少信息保留；以及这种关联是否在各个滚动前推窗口中持续存在，还是只出现在某一段有利时期。
#
# **学习目标。** 完成本 Notebook 后，你将能够：
#
# - 逐日衡量特征对资产排序与其后续收益排序的吻合程度，并解读整个序列，而非只看平均值。
# - 对重叠前向收益造成的序列相关调整 t 统计量，并说明校正去除了多少表面显著性。
# - 根据同时检验的数量调整一组检验，并在结果旁报告搜索规模，使读者能够判断此处 p 值的含义。
# - 根据特征在各窗口中的正负号，区分在所有滚动前推窗口中均有效的特征与只在单一时期有效的特征。
# - 找出测量内容近似相同的特征对，避免将同一特征族的广度误读为独立佐证。
#
# **书中位置**：第 7 章第 7.3 节（单变量特征—标签评估）和第 7.4 节（搜索记账与多重检验）。第 8.6 节是搜索控制的补充参考。
#
# **前置条件**：`02_labels` 已写出前向收益标签；`03_financial_features` 和 `04_model_based_features` 已写出 `features/financial.parquet` 和 `features/model_based.parquet`。
#
# **写出内容。** `evaluation/triage_ledger.parquet` 每个候选特征占一行，记录其统计量及 PROCEED、REVISE 或 STOP 决策；`evaluation/ic_timeseries.parquet` 保存这些统计量所概括的逐日序列。`20_strategy_synthesis/02_feature_evaluation.py` 会读取该账本，并并列展示九个案例研究的决策。从 `06_linear` 开始的模型 Notebook 会使用整个特征矩阵训练：本筛查提供特征证据，但不会过滤特征。

# %%
"""ETF 案例研究——特征评估。"""

import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

import utils.style as style
from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir

COLORS = style.COLORS
GRAY_FILLS = style.GRAY_FILLS

# %% tags=["parameters"]
# 生产默认值
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ## 设置及其决策作用
#
# 筛查、分诊规则和图表所依赖的所有设置都在此绑定：案例研究声明的值来自 `config/setup.yaml`；由本 Notebook 决定的值则定义为具名常量。在下文重复填写阈值，会为已作出的决策引入第二个事实来源。
#
# 其中四项来自配置。**主标签**是下方所有统计量的对照收益；其**预测周期**还决定两件事：防止留出集进入本 Notebook 的封存区间宽度，以及标准误校正的带宽。因为按月计算、按日采样的收益，除最后一天外都会与相邻观测重叠。**留出边界**指定从哪个日期起，任何行都不能用于此处分析。**滚动前推折**也来自同一配置，并会重新推导，而不是从文件中读取。
#
# 其余设置由本 Notebook 自行决定；使用自有数据的读者可能会选择不同值：
#
# - 每个日期必须至少有一定数量的 ETF 报价，其间的秩相关才有意义；数量不足时，该日期不会计入序列。
# - 特征必须在大多数行上有值，才会进入筛查；而且它必须在不同日期之间实际变化——若半个面板都重复使用前一天的值，描述的就是数据源，而非市场。
# - 错误发现率水平表示允许晋级的结果中，假阳性的占比。
# - 探索分支的阈值是值得带入月度再平衡的最小平均秩相关；符号一致性门槛则规定滚动前推历史中需要有多大比例指向相同方向，才算稳定。
# - 若两个特征的排名一致性超过冗余阈值，就将其视为一份证据，而非两份。

# %%
CASE_STUDY_ID = "etfs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

SETUP = load_setup_config(CASE_STUDY_ID)
eval_config = SETUP["evaluation"]

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
HAC_MAXLAGS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))
LABEL_HORIZON = HAC_MAXLAGS
HOLDOUT_START = date.fromisoformat(eval_config["holdout_start"])

MIN_CROSS_SECTION_TARGET = 10  # 计算某日期秩相关所需的最少 ETF 数量
IC_THRESHOLD = 0.01  # 探索分支允许晋级的最小平均 IC
N_QUANTILES = 5  # 形态诊断将每个日期的横截面分成的分组数
MIN_COVERAGE = 0.70  # 正确性门槛要求的非空值比例下限
MAX_STALENESS = 0.50  # 正确性门槛允许的“与前一日期相同”比例上限
FDR_ALPHA = 0.05  # 晋级结果中允许的错误发现比例
NAIVE_T = 1.96  # 用于朴素标准误与 HAC 标准误比较的双侧正态临界值
MIN_SIGN_CONSISTENCY = 0.60  # 探索分支要求的折间符号一致性
REDUNDANCY_CUT = 0.7  # 两个特征被视为同一份证据所需的最小 |rho|

print(
    f"Label: {PRIMARY_LABEL}, a forward return over {LABEL_HORIZON} trading sessions.\n"
    f"Consecutive labels therefore share {LABEL_HORIZON - 1} of those sessions, so the\n"
    f"  standard-error correction is given {HAC_MAXLAGS} sessions of dependence to allow for,\n"
    f"  and the holdout seal is {LABEL_HORIZON} sessions wide.\n"
    f"Holdout: dates from {HOLDOUT_START} onward inform nothing in this notebook.\n"
    f"Walk-forward design: {eval_config['n_splits']} folds, "
    f"{eval_config['train_size']} of training and {eval_config['val_size']} of validation each."
)

# %% [markdown]
# <a id="a-the-panel-this-is-measured-on"></a>
#
# ## A. 评估所用的面板
#
# 输入包括三个文件：两个特征矩阵和前向收益标签。它们按日期和 ETF 连接，这一对键在整个案例研究中用于标识一行。
#
# 模型特征矩阵在筛查前需要先做限制。其中每列都由模型生成：包括描述大盘平静或承压状态的双状态模型、十个参考价格序列的过滤结果，以及逐 ETF 的波动率模型。`04_model_based_features` 按**重新拟合计划**估计所有特征：先经过预热期，使用截至该时点的所有数据拟合，再用该组参数为之后的交易时段生成特征，直到下次重新拟合，并持续至历史末尾。不会使用某个观测来估计描述该观测的参数，因此同一日期的特征值只有一个，无论模型从哪个窗口读取都相同；表中每个日期、每个 ETF 只有一行。
#
# **滚动前推窗口**，又称折，由两个相邻日期区间组成：模型拟合所用的历史区间，以及模型未见过的后续区间。此处筛查的是后者。若在训练日期上计算秩相关，测量的就是模型对拟合数据的描述能力；而模型 Notebook 在验证日期上评分，因此本筛查读取相同的验证行。**评估面板因此是所有验证区间的并集**，两个特征矩阵都在该面板上筛查。
#
# 下方单元也兼容旧版产物结构：当时 `04` 在每个折内拟合，并按每个折重复写入同一日期。处理这类结构时，必须仅保留每行所属折的验证区间，而非只按日期筛选；相关分支注释说明了何时移除这一兼容逻辑。

# %%
JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
model_based_artifact = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
label_col = [c for c in label_df.columns if c not in ("timestamp", "symbol")][0]

financial_cols = [c for c in features.columns if c not in JOIN_COLS]
model_based_cols = [c for c in model_based_artifact.columns if c not in (*JOIN_COLS, "fold")]

print(
    f"financial.parquet:   {features.height:,} rows, {len(financial_cols)} features, "
    f"{features[DATE_COL].min()} to {features[DATE_COL].max()}\n"
    f"model_based.parquet: {model_based_artifact.height:,} rows, {len(model_based_cols)} features, "
    f"{'one row per date, ETF and fold' if 'fold' in model_based_artifact.columns else 'one row per date and ETF'}\n"
    f"{PRIMARY_LABEL}.parquet:  {label_df.height:,} rows, label column {label_col!r}"
)

# %% [markdown]
# <a id="what-is-in-the-feature-set"></a>
#
# ### 特征集包含什么
#
# `config/setup.yaml` 声明了案例研究的特征注册表：每个特征族占一行，说明其读取内容、回看长度，以及它用于在 ETF 之间排序，还是用于描述形成排序时的市场环境。`03_financial_features` 根据该注册表构建矩阵；此处也读取同一注册表，确保两边的特征族名称一致。注册表不包含模型特征列——它只描述价格衍生矩阵——因此模型特征按生成它们的模型命名。

# %%
FAMILY_REGISTER = families_from_config(SETUP)
families = assign_families(financial_cols, FAMILY_REGISTER)


def model_based_family(column: str) -> str:
    """以生成该模型特征列的模型为其命名。"""
    if column.startswith("regime_"):
        return "market regime (HMM)"
    if column.startswith("ffd_"):
        return "fractional differencing"
    return "conditional volatility (GARCH)"


families |= {c: model_based_family(c) for c in model_based_cols}

all_feature_cols = financial_cols + model_based_cols
source_of = {c: ("financial" if c in financial_cols else "model-based") for c in all_feature_cols}

inventory = (
    pl.DataFrame(
        {
            "family": [families[c] for c in all_feature_cols],
            "source": [source_of[c] for c in all_feature_cols],
            "feature": all_feature_cols,
        }
    )
    .group_by(["source", "family"])
    .agg(pl.len().alias("features"), pl.col("feature").sort().str.join(", ").alias("columns"))
    .sort(["source", "features"], descending=[False, True])
)
display(inventory)

# %% [markdown]
# <a id="the-walk-forward-folds"></a>
#
# ### 滚动前推折
#
# `generate_cv_splits` 根据标签数据框包含的日期和 `config/setup.yaml` 中声明的设计推导各折。`04_model_based_features` 使用该函数确定每行属于哪个折；模型 Notebook 中的 `load_modeling_dataset` 也调用同一函数，因此相同折编号在各处都表示同一对日期区间。
#
# 各折按时间顺序编号，因此折 0 最早，编号最大的折在留出边界之前结束。每个验证区间都足够早地结束，以确保其最后日期的前向收益在留出集开始前已经结算。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL).unique().sort(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


for split in splits:
    print(
        f"  Fold {split['fold']}: train {_as_date(split['train_start'])} → "
        f"{_as_date(split['train_end'])}, validation {_as_date(split['val_start'])} → "
        f"{_as_date(split['val_end'])}"
    )

# %% [markdown]
# <a id="restricting-to-validation-and-sealing-the-holdout"></a>
#
# ### 限制到验证集并封存留出集
#
# 通过两项筛选构建面板。第一项仅保留日期落在任一折验证区间内的模型特征行，从而让每个日期、每个 ETF 只保留一个值；下方断言会验证这一点，因为两个验证区间重叠时，同一日期可能会静默产生两个特征值。
#
# 第二项是留出封存。留出集不能影响哪些特征看起来具有预测能力；在决策日切分也是错误的：边界前一周观测到的数据，其前向收益可能在留出集内结算。若将其保留，就会把留出集价格带入秩相关、多重检验校正和分诊结果。因此应按标签**结算日期**切分，沿标签自身的交易日历向前推进一个预测周期来确定边界。

# %%
val_windows = {int(s["fold"]): (_as_date(s["val_start"]), _as_date(s["val_end"])) for s in splits}
IN_VALIDATION = pl.any_horizontal(
    [(pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end) for start, end in val_windows.values()]
)
if "fold" in model_based_artifact.columns:
    # 按折索引的旧产物会为同一日期按每个折各写一行，每份副本由该折自身的参数生成，因此仅按日期筛选会在同一日期留下多个值。
    # 每行只在生成它的折所对应的验证范围内保留，这也会排除附加的留出折。`04` 现在采用重新拟合计划，每个日期和 ETF 只写一行；测试数据仓库中的中间产物由此重建后，即可删除此分支。
    model_based = (
        model_based_artifact.filter(pl.col("fold").is_in(list(val_windows)))
        .filter(
            pl.col("fold").replace_strict({f: s for f, (s, _) in val_windows.items()}, default=None)
            <= pl.col(DATE_COL)
        )
        .filter(
            pl.col(DATE_COL)
            <= pl.col("fold").replace_strict(
                {f: e for f, (_, e) in val_windows.items()}, default=None
            )
        )
        .drop("fold")
    )
else:
    model_based = model_based_artifact.filter(IN_VALIDATION)
assert model_based.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "validation windows overlap; a fitted feature would take two values on one date"
)

# %%
eval_panel = features.join(model_based, on=JOIN_COLS, how="left")
assert eval_panel.height == features.height, "the model-based join changed the panel's row count"
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")

last_signal_date = (
    label_df.select(DATE_COL)
    .unique()
    .sort(DATE_COL)
    .with_columns(pl.col(DATE_COL).shift(-LABEL_HORIZON).alias("_label_end"))
    .filter(pl.col("_label_end") < HOLDOUT_START)[DATE_COL]
    .max()
)
n_before_seal = eval_panel.height
eval_panel = eval_panel.filter(pl.col(DATE_COL) <= last_signal_date).filter(IN_VALIDATION)
assert eval_panel[DATE_COL].max() <= last_signal_date

    # `top_entities` 会在成交数据并列时按标的代码打破平局，而本地排序不会：在同一时段有报价的 ETF 行数相同，原先胜出者取决于数据框顺序。
    # 对同一面板缩减到相同规模的两个调用方必须选择相同标的范围，否则一方保留的标的可能在另一方连接到空特征。
if MAX_SYMBOLS > 0:
    kept = top_entities(eval_panel, MAX_SYMBOLS)
    eval_panel = eval_panel.filter(pl.col("symbol").is_in(kept))

n_rows = eval_panel.height
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()

    # 只有当某个日期有足够多 ETF 报价时，横截面秩相关才有意义。
    # 下限根据实际加载的标的范围调整，因此在缩减后的范围上运行时，门槛也会相应降低，而不会将所有特征都筛除。
MIN_CROSS_SECTION = min(MIN_CROSS_SECTION_TARGET, n_symbols)

print(
    f"Cut on the date the label finishes, then narrowed to the validation ranges: "
    f"{n_before_seal:,} -> {n_rows:,} rows.\n"
    f"The last date whose forward return finishes before {HOLDOUT_START} is "
    f"{last_signal_date}.\n"
    f"Evaluation panel: {n_symbols} ETFs over {n_dates:,} dates, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}, "
    f"{len(all_feature_cols)} candidate features.\n"
    f"A date enters the series once {MIN_CROSS_SECTION} ETFs carry both the feature and the label."
)

# %% [markdown]
# <a id="b-is-the-artifact-sound-and-is-each-column-usable"></a>
#
# ## B. 产物是否可靠，每一列是否可用？
#
# 这是两个不同的问题，需要读取不同的数据行。
#
# 第一个问题关乎 `03` 和 `04` 写出的产物：其中是否包含任何筛查都无法挽救的数值——例如无穷值、负价格，或大到只能由价格调整错误导致的月收益？模型 Notebook 会在每折的训练区间上训练，最早可追溯至面板开头。因此，即使某个损坏值位于验证区间外，只要此处不检查，它仍会进入模型训练。本检查会读取截至留出边界的完整区间，并使用模型特征矩阵的原始写入结果，而非使用上文筛选后保留的矩阵。与其他检查相同，它在留出边界处停止；由于损坏输入会使本 Notebook 后续内容失去意义，因此检查失败时会抛错，而非仅发出警告。

# %%
sealed_features = features.filter(pl.col(DATE_COL) <= last_signal_date)
sealed_model_based = model_based_artifact.filter(pl.col(DATE_COL) <= last_signal_date)
sealed_labels = label_df.filter(pl.col(DATE_COL) <= last_signal_date)

validate_modeling_inputs(
    features_df=sealed_features,
    label_df=sealed_labels,
    feature_cols=financial_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,  # ETF 的 21 日收益若超过此阈值，说明价格调整存在错误
    fail_on_critical=True,
)
validate_modeling_inputs(
    features_df=sealed_model_based,
    label_df=sealed_labels,
    feature_cols=model_based_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,
    fail_on_critical=True,
)

# %% [markdown]
# 第二个问题需要逐列检查。在此之前必须先分出一类特征：有些列描述整个市场，而非 ETF 之间的差异，例如收益率曲线水平、过滤后的参考序列和市场状态概率。它们在同一日期对所有 ETF 取相同值，因此按其进行横截面排序不会产生任何排序结果；其横截面秩相关是未定义，而非零。下方筛查无法对这些特征作出判断，因此此处单独列出，而不使用其无法定义的统计量进行评估。

# %%
cs_std_df = eval_panel.group_by(DATE_COL).agg([pl.col(f).std().alias(f) for f in all_feature_cols])
date_level_features = {
    feat
    for feat in all_feature_cols
    if (mean_std := cs_std_df[feat].drop_nulls().mean()) is not None and mean_std < 1e-10
}
cross_sectional_features = [f for f in all_feature_cols if f not in date_level_features]
print(
    f"{len(date_level_features)} columns take one value across the whole cross-section on "
    f"each date:\n  {', '.join(sorted(date_level_features))}\n"
    f"{len(cross_sectional_features)} columns vary across ETFs and go on to the screen."
)

# %% [markdown]
# 对其余特征，问题是它们能否在上方面板上进行筛查：
#
# - **覆盖率**是特征有值的行所占比例。若某列在面板中不足 `MIN_COVERAGE` 的行上有值，那么它所对应的横截面就比策略实际交易的范围更小、且不同。
# - **陈旧比例**是重复使用同一 ETF 前一个数值的行所占比例。若超过 `MAX_STALENESS`，该列变化过少，日频秩相关基本是在重复读取同一排序。
#
# 任一门槛未通过的列都会在账本中记为 STOP，并不再参与后续分析。市场级特征列也会计算这两项指标并写入账本，但它们不会据此作出判断：无法在 ETF 之间排序的列，不会因为变化更频繁就变得可用于排序。

# %%
coverage = {}
staleness = {}

for feat in all_feature_cols:
    col = eval_panel[feat]
    coverage[feat] = col.drop_nulls().len() / n_rows

    unchanged = (
        eval_panel.sort(JOIN_COLS)
        .select((pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("same"))["same"]
        .sum()
    )
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

correctness = {
    feat: coverage[feat] >= MIN_COVERAGE and staleness[feat] <= MAX_STALENESS
    for feat in all_feature_cols
}
failed = [f for f in cross_sectional_features if not correctness[f]]
n_gate_pass = len(cross_sectional_features) - len(failed)
print(
    f"Coverage and staleness: {n_gate_pass} of {len(cross_sectional_features)} "
    f"cross-sectional columns pass, {len(failed)} recorded STOP"
)

if failed:
    display(
        pl.DataFrame(
            {
                "feature": failed,
                "family": [families[f] for f in failed],
                "coverage": [round(coverage[f], 3) for f in failed],
                "staleness": [round(staleness[f], 3) for f in failed],
            }
        )
    )

# %% [markdown]
# <a id="how-much-independent-evidence-the-panel-really-holds"></a>
#
# ### 面板实际包含多少独立证据
#
# 面板每只 ETF、每个日期对应一行，但两个维度都不会让每一行各自成为一份独立证据。
#
# 在 ETF 维度上，检验的观测单位不是单行。C 节会将某日期的整个横截面评分为一个数值，即该日期的信息系数；其平均值和标准误都基于这条序列计算。ETF 之间也会共同变动，因此即便统计量尚未汇总，同一天的 40 行也完全不等同于 40 个独立读数。
#
# 在日期维度上，各次观测会重叠：跨 $h$ 个交易时段的收益若按日采样，则会与下一条收益共享其中 $h-1$ 个交易时段，所以相邻日期的评分使用的几乎是同一段价格。用日期数除以预测周期，就得到不重叠区块的数量：
#
# $$N_{\text{eff}} \approx \frac{N_{\text{dates}}}{h}$$
#
# 因此，独立证据以数十个区块计，而非数万行数据；在解读据此计算的 p 值前，了解这一点很重要。这不是本 Notebook 实际应用的校正——下一节中的标准误调整会正确处理重叠。这里的推导是为了说明上方打印的行数代表什么：它不是样本量。

# %%
n_eff_dates = n_dates // LABEL_HORIZON
print(
    f"Panel rows: {n_rows:,} ({n_dates:,} dates x {n_symbols} ETFs)\n"
    f"Information coefficients, one per date: {n_dates:,}\n"
    f"Roughly independent blocks among them: ~{n_eff_dates:,} "
    f"(the {n_dates:,} dates over a {LABEL_HORIZON}-session label), "
    f"a factor of {n_dates / n_eff_dates:.0f} fewer."
)

# %% [markdown]
# <a id="c-does-the-feature-rank-the-cross-section-the-way-the-return-does"></a>
#
# ## C. 特征对横截面的排序是否与收益排序一致？
#
# 每个日期都根据特征值和后续收益分别对当日报价的 ETF 排序，再计算两种排序的相关性。每个日期由此得到一个信息系数。使用排名而非数值水平，是因为排序策略依据的是先后次序，而且这样也能避免单个异常收益决定结果。
#
# 对该序列求平均即可得到特征与标签之间的关联。判断均值是否与零有显著差异，需要比教科书中的 t 检验更谨慎，因为序列存在固有的时间相关性：相邻日期的评分使用了相互重叠的收益窗口。Newey-West 估计量会根据带宽（视为存在相关性的相邻日期数量）扩大标准误。长度为 $h$ 个交易时段的窗口会与后续窗口重叠 $h-1$ 个时段，因此带宽设为标签周期本身即可覆盖重叠范围。从标签推导该数值而非手动填写，可避免校正和标签周期发生偏离。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

# %% [markdown]
# 通过一次遍历所有日期构建序列，计算每个日期横截面上每项特征的秩相关。只有当某日期有足够多 ETF 同时具有该特征和标签时，该特征才会进入该日期的序列；这样可以避免覆盖率稀疏的列仅根据少数样本对计算相关性，却获得与完整标的范围相同的权重。

# %%
cs_features = [f for f in evaluable_features if f not in date_level_features]
eval_sub = eval_panel.select([DATE_COL, *cs_features, label_col]).drop_nulls(subset=[label_col])

dates_list = eval_sub[DATE_COL].unique().sort().to_list()
n_total = len(dates_list)
ic_series_data = {feat: [] for feat in cs_features}

for i, dt in enumerate(dates_list):
    cross_section = eval_sub.filter(pl.col(DATE_COL) == dt)
    label_arr = cross_section[label_col].to_numpy()
    label_valid = ~np.isnan(label_arr)

    for feat in cs_features:
        feat_arr = cross_section[feat].to_numpy()
        valid_mask = label_valid & ~np.isnan(feat_arr)
        if int(valid_mask.sum()) >= MIN_CROSS_SECTION:
            ic_val, _ = spearmanr(feat_arr[valid_mask], label_arr[valid_mask])
            if not np.isnan(ic_val):
                ic_series_data[feat].append((dt, float(ic_val), int(valid_mask.sum())))

    if (i + 1) % 1000 == 0:
        print(f"  {i + 1}/{n_total} dates")

print(f"  {n_total}/{n_total} dates")

# %% [markdown]
# 计算标准误前会按日期对序列排序。估计量会按输入顺序读取数值，因此若序列未按日期排序，测量的就会是非相邻日期之间的依赖关系。

# %%
MIN_IC_DATES = 20  # 汇总特征序列前所需的最少日期数

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    data = ic_series_data[feat]
    if len(data) < MIN_IC_DATES:
        continue
    dates_f, ics_f, nobs_f = zip(*data, strict=False)
    ic_df = pl.DataFrame({DATE_COL: list(dates_f), "ic": list(ics_f), "n_obs": list(nobs_f)}).sort(
        DATE_COL
    )
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_timeseries[feat] = ic_df

print(
    f"An IC series was computed for {len(ic_results)} of the {len(all_feature_cols)} candidates. "
    f"Of the rest, {len(date_level_features)} carry no cross-sectional variation, "
    f"{len(failed)} failed the coverage or staleness gate, and "
    f"{len(cs_features) - len(ic_results)} had fewer than {MIN_IC_DATES} usable dates."
)

# %% [markdown]
# <a id="d-does-it-hold-across-the-walk-forward-windows-or-in-one-of-them"></a>
#
# ## D. 关联在各个滚动前推窗口中都成立，还是只出现在其中一个？
#
# 跨八年求出的平均值，可能来自八个普通年份，也可能由一个异常年份产生；两种情况对读者未来应如何预期，含义不同。因此将序列切分到各折自身的验证区间——本流水线其他部分也使用相同区间——并在每折内汇总：每折平均 IC、各折的中位数与离散程度、最差折，以及历史中方向一致的比例。
#
# 方向一致性相对于特征整体的**自身符号**衡量，而不是一律与正号比较。每个窗口均为负值的特征，与每个窗口均为正值的特征同样稳定、同样可用：排序策略将其反向读取即可，其他部分不受影响。若规则只统计正向窗口，面板中最可靠的反向预测特征反而会得到零分。

# %%
MIN_FOLD_DATES = 5  # 读取某折平均 IC 所需的最少日期数


def per_fold_mean_ics(feat: str) -> list[float]:
    """按照本筛查规则，计算每折验证窗口内的平均 IC。"""
    ts = ic_timeseries[feat]
    out = []
    for start, end in val_windows.values():
        window = ts.filter((pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end))
        if len(window) >= MIN_FOLD_DATES:
            out.append(float(window["ic"].mean()))
    return out


fold_stats = {}
for feat in ic_results:
    fold_ics = per_fold_mean_ics(feat)
    if fold_ics:
        pooled_sign = np.sign(ic_results[feat]["mean_ic"])
        agreeing = sum(1 for ic in fold_ics if np.sign(ic) == pooled_sign and pooled_sign != 0)
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": agreeing / len(fold_ics),
            "worst_fold_ic": min(fold_ics),
            "best_fold_ic": max(fold_ics),
            "median_fold_ic": float(np.median(fold_ics)),
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= MIN_SIGN_CONSISTENCY)
print(
    f"Fold statistics for {len(fold_stats)} features. {n_consistent} of them keep their own "
    f"overall sign in at least {MIN_SIGN_CONSISTENCY:.0%} of the folds."
)

# %% [markdown]
# <a id="e-what-the-search-costs"></a>
#
# ## E. 搜索需要付出什么代价
#
# 上方每个特征都针对同一标签、按相同标准检验，因此有些特征仅凭偶然性就会越过门槛：在 5% 显著性水平下，二十次检验中平均会有一次如此。出现多少次取决于检验总数，因此阅读此处的 p 值时不能忽略产生它的搜索规模。**搜索集合包含所有通过正确性门槛并生成 IC 序列的特征**，下方会在结果旁打印集合大小。
#
# Benjamini-Hochberg 方法用于校正这一影响。它不控制至少出现一次错误晋级的概率，而是*平均控制*错误结果所占比例：若对许多类似搜索重复应用该方法，晋级结果中的平均错误比例不会超过下方设置的水平。当目标是选择一组特征而非验证单个主张时，这才是需要回答的问题；但这一保证并没有初听起来那么强——它不能保证本次具体晋级集合中的错误比例不超过该水平，实际比例可能更高，也可能为零。
#
# 下方会报告三个计数，其间差值体现为获得统计证据所付出的两项代价。朴素显著性计数忽略标签重叠；考虑滞后的计数补偿重叠；错误发现计数则在此基础上进一步考虑检验数量。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": [source_of[f] for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": [float(p) for p in fdr_result["adjusted_p_values"]],
        "fdr_sig": [bool(r) for r in fdr_result["rejected"]],
        "naive_t": [ic_results[f]["naive_t_stat"] for f in feature_names],
    }
).sort(pl.col("ic_mean").cast(pl.Float64, strict=False).abs(), descending=True)

n_significant_naive = sum(1 for f in feature_names if abs(ic_results[f]["naive_t_stat"]) > NAIVE_T)
n_significant_hac = sum(1 for f in feature_names if abs(ic_results[f]["t_stat"]) > NAIVE_T)
n_significant_fdr = int(fdr_result["n_rejected"])


def survivor_share(remaining: int, started: int) -> str:
    """报告校正后保留了多少朴素计数；若没有保留项，则如实返回无结果。"""
    if remaining == 0:
        return "nothing left"
    return f"{remaining / started:.0%} of the naive count"


print(
    f"Searched set: {len(feature_names)} features, each tested once against {label_col}.\n"
    f"  |t| > {NAIVE_T} treating dates as independent: {n_significant_naive}\n"
    f"  |t| > {NAIVE_T} with the overlap-aware standard error: {n_significant_hac} "
    f"({survivor_share(n_significant_hac, n_significant_naive)})\n"
    f"  Benjamini-Hochberg at q < {FDR_ALPHA}: {n_significant_fdr} "
    f"({survivor_share(n_significant_fdr, n_significant_naive)})"
)

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的序列
#
# 到目前为止，每个统计量都用一个数代表一条序列；但取平均后，会隐藏两个决定特征是否有价值的情况：一种关联只来自单一事件、周围时期并不存在；另一种关联在中途改变方向。因此，对平均关联最大的三个特征绘制其完整序列，再进行进一步简化。粗线表示六个月滚动平均，两条点线表示考虑重叠后的全样本均值区间。该区间相对于坐标轴较窄，值得明确指出：日频序列的波动幅度比其平均值位置的不确定性大一个数量级。

# %%
LEADING_FOR_SERIES = 3
ROLLING_DAYS = 126
series_features = eval_summary.head(LEADING_FOR_SERIES)["feature"].to_list()

fig = make_subplots(
    rows=len(series_features), cols=1, shared_xaxes=True, subplot_titles=series_features
)
for row, feat in enumerate(series_features, start=1):
    series = ic_timeseries[feat]
    bands = compute_ic_uncertainty(series, horizon=LABEL_HORIZON, ic_col="ic")
    dates = series[DATE_COL].to_list()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].to_list(),
            mode="lines",
            line=dict(color=GRAY_FILLS["muted"], width=0.6),
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].rolling_mean(ROLLING_DAYS, min_samples=ROLLING_DAYS).to_list(),
            mode="lines",
            line=dict(color=COLORS["blue"], width=1.4),
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    for value, dash in (
        (bands["mean_ic"], "solid"),
        (bands["ci_hac_lower"], "dot"),
        (bands["ci_hac_upper"], "dot"),
    ):
        fig.add_hline(y=value, line=dict(color=COLORS["amber"], width=1, dash=dash), row=row, col=1)
    fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8), row=row, col=1)
fig.update_layout(
    template="ml4t",
    height=200 * len(series_features) + 80,
    width=900,
    title_text="The daily IC swings far wider than the mean it averages to",
)
fig.update_yaxes(title_text="Rank IC")
style.show_plotly_with_alt(
    fig,
    "One stacked panel per leading feature, each showing the daily rank IC as a pale noisy "
    "series swinging between about -0.75 and +0.75 and a dark rolling mean that stays within "
    "roughly -0.1 to +0.35. Dashed reference lines mark the full-sample mean, which every "
    "panel's rolling line crosses repeatedly.",
)

# %% [markdown]
# <a id="every-feature-ranked-by-how-strongly-it-ranks"></a>
#
# ### 按排序能力强弱排列所有特征
#
# 按平均关联从高到低排列特征，并在每根柱形旁打印考虑重叠后的 t 统计量，使关联幅度和可信度能够一起阅读。蓝色表示通过错误发现控制的特征；灰色表示其他特征。这是本节所有图表统一采用的颜色约定。

# %%
top_n = min(25, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

SURVIVES, DOES_NOT = COLORS["blue"], GRAY_FILLS["muted"]

fig = go.Figure(
    go.Bar(
        x=top["ic_mean"].to_list(),
        y=top["feature"].to_list(),
        orientation="h",
        marker_color=[SURVIVES if s else DOES_NOT for s in top["fdr_sig"].to_list()],
        text=[f"t={value:.1f}" for value in top["hac_t"].to_list()],
        textposition="outside",
        showlegend=False,
    )
)
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# 为超出最长柱形末端的 t 统计量标签留出空间。
ic_span = max(abs(value) for value in top["ic_mean"].to_list()) * 1.35
fig.update_layout(
    template="ml4t",
    height=620,
    width=900,
    title_text="Volatility ranks the cross-section upward and recent strength downward",
    xaxis_title="Mean cross-sectional rank IC, with the overlap-aware t-statistic",
    xaxis_range=[-ic_span, ic_span],
    yaxis_title="Feature",
    margin=dict(l=170),
)
style.show_plotly_with_alt(
    fig,
    "Horizontal bars of mean cross-sectional rank IC per feature, sorted, with each bar "
    "annotated by its overlap-aware t-statistic. The volatility and distance-from-low features "
    "run positive to about +0.08 with t near 2.4 to 3.3, and the momentum, oscillator and "
    "drawdown features run negative to about -0.09 with t between -1.1 and -2.8.",
)

# %% [markdown]
# <a id="the-same-association-fold-by-fold"></a>
#
# ### 按折查看相同关联
#
# 每行对应一个特征，每个点表示该特征在某折验证区间内的平均 IC。琥珀色菱形表示各折的中位数。若某特征的所有点都在零值同一侧，说明它在每个时期表现方向一致；若点跨越零值，则表现方向并不稳定，无论其总体平均值如何。

# %%
FOLDS_SHOWN = 12
fold_features = [f for f in eval_summary["feature"].to_list() if f in fold_stats][:FOLDS_SHOWN]
fig = go.Figure()
for feat in fold_features:
    per_fold = per_fold_mean_ics(feat)
    first = feat == fold_features[0]
    fig.add_trace(
        go.Scatter(
            x=per_fold,
            y=[feat] * len(per_fold),
            mode="markers",
            marker=dict(color=GRAY_FILLS["muted"], size=7),
            name="one fold",
            legendgroup="fold",
            showlegend=first,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[fold_stats[feat]["median_fold_ic"]],
            y=[feat],
            mode="markers",
            marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
            name="median fold",
            legendgroup="median",
            showlegend=first,
        )
    )
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    title_text="Every leading feature changes sign in at least one fold",
    xaxis_title="Mean rank IC within the fold's validation range",
    yaxis_title="Feature",
    legend=dict(orientation="h", y=-0.12),
    margin=dict(l=170),
)
style.show_plotly_with_alt(
    fig,
    "One row per leading feature, with a grey dot for each fold's mean rank IC and an amber "
    "diamond at the median fold. Every row has dots on both sides of the zero line, so each "
    "feature changes sign in at least one fold, and the spread within a feature is wider than "
    "the gap between features.",
)

# %% [markdown]
# <a id="what-the-overlap-correction-costs"></a>
#
# ### 重叠校正带来的影响
#
# 对同一 t 统计量计算两次：一次将每个日期视为独立证据，另一次考虑相邻标签之间的重叠。若点落在虚线对角线上，则表示重叠没有造成损失。

# %%
fig = go.Figure(
    go.Scatter(
        x=eval_summary["naive_t"].to_list(),
        y=eval_summary["hac_t"].to_list(),
        mode="markers",
        marker=dict(
            color=[SURVIVES if s else DOES_NOT for s in eval_summary["fdr_sig"].to_list()],
            size=7,
        ),
        text=eval_summary["feature"].to_list(),
        showlegend=False,
    )
)
max_t = (
    max(
        eval_summary["naive_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
        eval_summary["hac_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
    )
    * 1.1
)
fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line=dict(dash="dash", color=GRAY_FILLS["border"]),
        showlegend=False,
    )
)
fig.update_layout(
    template="ml4t",
    height=480,
    width=760,
    title_text="Overlapping labels pull every t-statistic toward zero",
    xaxis_title="Naive t",
    yaxis_title="HAC t",
)
style.show_plotly_with_alt(
    fig,
    "A scatter of each feature's HAC t-statistic against its naive one, with a dashed diagonal "
    "marking equality. Every point sits between the diagonal and the horizontal zero line - "
    "naive values spread from about -10 to +11 while the HAC values stay inside roughly -3 to "
    "+3.5 - so correcting for overlap shrinks every t-statistic toward zero.",
)

# %% [markdown]
# 所有点都落在对角线内，越靠右上方的点损失越大：若将每个日期都视为全新证据，t 统计量为 10；考虑重叠后，该值约为 3。之后还要对同时检验的数量进行校正，这就是错误发现计数保持在当前水平的原因。

# %% [markdown]
# <a id="f-is-the-relationship-shaped-like-something-a-model-can-use"></a>
#
# ## F. 这种关系是否具有模型可利用的形态？
#
# 秩相关说明排序中包含信息，但不说明这些信息是否均匀分布在整个排序范围内；这会影响模型能如何利用它。因此，每个日期都按特征对 ETF 排序并分成五个等量分组，然后先在日期内计算各组收益均值，再跨日期求平均，使每个日期权重相同，避免交易活跃年份压过平静年份。
#
# 分组在**每个日期内部**单独进行。若在合并面板上统一分组，就会把 2016 年的观测与 2023 年的观测排序；此时决定某行属于哪个分组的将是特征随时间的漂移，得到的分布形态便与旁边打印的秩相关回答不同的问题。
#
# 每组都绘制均值和中位数。均值表示持有该组所能获得的收益；中位数描述组内典型 ETF 的收益。若两者差距较大，说明该组收益由少数大幅变动支撑。

# %% [markdown]
# 各面板首先展示通过错误发现控制的特征，然后展示其余关联最大的特征，因此即使通过控制的特征很少，诊断图仍有内容可看。

# %%
fdr_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()
ranked_shape = eval_summary["feature"].to_list()
top_features_for_shape = (fdr_shape + [f for f in ranked_shape if f not in fdr_shape])[:6]

QUANTILE_LABELS = [f"Q{i + 1}" for i in range(N_QUANTILES)]
MIN_SHAPE_DATES = 20

monotonicity_scores = {}
quantile_spreads = {}

for feat in top_features_for_shape:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None or profile.periods_used < MIN_SHAPE_DATES:
        continue
    quantile_spreads[feat] = {
        "q_means": profile.means,
        "q_medians": profile.medians,
        "spread": profile.spread,
    }
    # 账本中的单调性列是分组序号与分组平均收益之间的秩相关：曲线从头到尾持续上升时为 +1，持续下降时为 -1，在中间转向时接近零。
    monotonicity_scores[feat] = profile.monotonicity

print(f"Bucket profiles built for {len(quantile_spreads)} features.")

# %%
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    n_rows_fig = (n_show + 2) // 3
    fig = make_subplots(rows=n_rows_fig, cols=3, subplot_titles=feats_to_show, shared_yaxes=True)
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, 3)
        fig.add_trace(
            go.Bar(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_means"],
                marker_color=COLORS["blue"],
                name="mean",
                legendgroup="mean",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
        fig.add_trace(
            go.Scatter(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_medians"],
                mode="markers",
                marker=dict(color=COLORS["amber"], size=9, symbol="diamond"),
                name="median",
                legendgroup="median",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
    # 所有面板共用一个 y 轴范围，使柱形高度可比较。范围包含零，其余部分根据数值确定。
    profile_values = [
        value
        for feat in feats_to_show
        for key in ("q_means", "q_medians")
        for value in quantile_spreads[feat][key]
    ]
    lo, hi = min(0.0, min(profile_values)), max(0.0, max(profile_values))
    pad = 0.15 * (hi - lo)
    fig.update_yaxes(range=[lo - pad, hi + pad])
    fig.update_layout(
        template="ml4t",
        height=260 * n_rows_fig + 60,
        width=900,
        title_text="The lowest-returning bucket is the bottom-ranked one in every panel",
        legend=dict(orientation="h", y=-0.08),
    )
    fig.update_yaxes(title_text="Mean forward return", col=1)
    style.show_plotly_with_alt(
        fig,
        "A grid of panels, one per leading feature, each with five bars for quintiles Q1 to Q5 of "
        "mean forward return and an amber diamond for the median. In every panel Q1 is the lowest "
        "bar at roughly a quarter of the others, while Q2 through Q5 sit close together, so the "
        "signal separates the bottom bucket rather than ordering the whole cross-section.",
    )

# %% [markdown]
# 若曲线从头到尾持续上升或下降，线性系数可以单独表达这种关系，这也是 `06_linear` 中 Ridge 和 ElasticNet 拟合的能力边界。若面板在一端转向，信息仍然存在，但单个系数只能将转折平均掉；`07_gbm` 中的树集成则可以据此分裂，而非用直线拟合。若中位数标记远低于柱顶，说明该组平均收益由少数大幅变动贡献，而非组内典型 ETF。

# %% [markdown]
# <a id="g-which-of-these-are-the-same-evidence-twice"></a>
#
# ## G. 哪些特征是对同一证据的重复计数？
#
# 上述步骤无法阻止两个特征测量同一内容。63 和 126 个交易时段的波动率，是同一测量在两个速度下的结果；振荡指标和价格与其自身移动平均的比率，则是对同一近期路径的两种表达。将它们分别计数，会让一个特征族看起来像有多份独立佐证，实际上并非如此。
#
# 因此，对每对通过筛查的特征，在面板日期样本上计算排名相关性，并统计和排序超过 `REDUNDANCY_CUT` 的特征对。抽样可以降低比较成本；如此强的相关性不依赖小数点后最后一位。

# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = []
cols = corr_matrix.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT:
            high_corr_pairs.append((cols[i], cols[j], float(corr_matrix.iloc[i, j])))

print(
    f"{len(high_corr_pairs)} of the "
    f"{len(evaluable_features) * (len(evaluable_features) - 1) // 2:,} feature pairs agree "
    f"above |rho| = {REDUNDANCY_CUT}, sampled every {sample_step} dates."
)

# %% [markdown]
# <a id="where-the-association-sits-by-family"></a>
#
# ### 按特征族查看关联
#
# 注册表中的特征族正是读者理解特征的分组方式，因此按特征族汇总关联：组内平均关联有多大，以及整个特征族是指向同一方向，还是内部相互抵消。如果一个特征族中的特征方向互相矛盾，它就不是在传递单一信号，而只是将几种不同信号归在同一个标签下。

# %%
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())

family_summary = (
    pl.DataFrame(
        {
            "family": [families[f] for f in ic_results],
            "ic": [ic_results[f]["mean_ic"] for f in ic_results],
            "fdr_sig": [f in fdr_sig_set for f in ic_results],
        }
    )
    .group_by("family")
    .agg(
        pl.len().alias("n_features"),
        pl.col("ic").abs().mean().alias("avg_abs_ic"),
        pl.col("ic").mean().alias("avg_ic"),
        pl.col("fdr_sig").sum().alias("n_fdr_sig"),
    )
    .sort("avg_abs_ic", descending=True)
)

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=family_summary["avg_abs_ic"].to_list()[::-1],
        y=family_summary["family"].to_list()[::-1],
        orientation="h",
        marker_color=GRAY_FILLS["muted"],
        name="average |IC| in the family",
    )
)
fig.add_trace(
    go.Scatter(
        x=family_summary["avg_ic"].to_list()[::-1],
        y=family_summary["family"].to_list()[::-1],
        mode="markers",
        marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
        name="average IC, signs kept",
    )
)
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
fig.update_layout(
    template="ml4t",
    height=460,
    width=900,
    title_text="Only some families point one way; the rest cancel out inside themselves",
    xaxis_title="Mean cross-sectional rank IC across the family's features",
    yaxis_title="Feature family",
    legend=dict(orientation="h", y=-0.18),
    margin=dict(l=200),
)
style.show_plotly_with_alt(
    fig,
    "Horizontal bars of the average absolute rank IC within each feature family, with an amber "
    "diamond for the average signed IC. Conditional volatility and volatility keep their "
    "sign, their diamonds sitting near the end of their bars, and the oscillator and "
    "risk-adjusted-momentum families point as consistently the other way, their diamonds "
    "as far to the left as their bars are long. Only range-and-drawdown and cross-sectional "
    "position have a diamond near zero against a much longer bar, which is what cancelling "
    "inside a family looks like.",
)

# %% [markdown]
# <a id="the-pairs-that-are-one-measurement"></a>
#
# ### 实际上属于同一测量的特征对
#
# 对如此多的特征绘制完整相关矩阵，坐标标签会难以阅读，图中也大多是空白；而读者的问题比矩阵所能回答的范围更窄：究竟哪些具体特征对是同一项测量被重复录入。因此这里只对相关性最高的特征对进行排序。

# %%
TOP_PAIRS = 15
ranked_pairs = sorted(high_corr_pairs, key=lambda item: -abs(item[2]))[:TOP_PAIRS]
if ranked_pairs:
    fig = go.Figure(
        go.Bar(
            x=[rho for _, _, rho in ranked_pairs][::-1],
            y=[f"{a} / {b}" for a, b, _ in ranked_pairs][::-1],
            orientation="h",
            marker_color=[
                COLORS["blue"] if rho > 0 else COLORS["copper"] for _, _, rho in ranked_pairs
            ][::-1],
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
    fig.update_layout(
        template="ml4t",
        height=520,
        width=900,
        title_text="The strongest pairs are near-duplicates, not merely related",
        xaxis_title="Pairwise Spearman correlation",
        xaxis_range=[-1, 1],
        yaxis_title="Feature pair",
        margin=dict(l=300),
    )
    style.show_plotly_with_alt(
        fig,
        "Horizontal bars of pairwise Spearman correlation for the most correlated feature pairs, on "
        "an axis spanning -1 to 1. Every bar is positive and close to the right edge, above about "
        "0.9, so the strongest pairs are near-duplicates rather than merely related.",
    )

# %% [markdown]
# 排名靠前的特征对可能是同一测量使用两个窗口长度、同一近期价格路径的两种表示，或跟踪重叠市场的两只 ETF 经过滤波后的序列。下游无需从每对中删除一个：`06_linear` 中的 Ridge 和 ElasticNet 惩罚会共同收缩相关特征的系数，而不会让其中一个吸收这对特征的信息；`07_gbm` 中的树集成也会在可用的成员特征上进行分裂。不过，特征对数量会改变本节结果的解读方式：若一个特征族有八个成员超过冗余阈值，并不代表八份独立证据。

# %% [markdown]
# <a id="h-the-decision-each-feature-gets"></a>
#
# ## H. 每个特征的决策
#
# | 决策 | 条件 | 分支 |
# |----------|------|-----|
# | **PROCEED** | 通过 `FDR_ALPHA` 对应的 Benjamini-Hochberg 校正 | 确认 |
# | **PROCEED** | 至少在 `MIN_SIGN_CONSISTENCY` 比例的折中保持自身符号，且平均 IC 的绝对值至少达到 `IC_THRESHOLD` | 探索 |
# | **STOP** | 未通过覆盖率或陈旧比例门槛 | - |
# | **REVISE** | 其他情况 | - |
#
# 两条晋级规则采用逻辑**或**而非逻辑**与**，因此晋级集合可能大于通过错误发现控制的集合；账本的 `note` 列会记录每个特征由哪一条规则晋级。若不查看该列就只看计数，会把探索分支的晋级错误归功于确认分支。
#
# 设置第二条分支，是因为在如此广泛的搜索中进行错误发现控制后，可能一个特征都不剩；若筛查结果为空，读者就无法知道应优先查看哪些特征。依照第 7.4 节的定义，这是一种探索性筛选，而非检验：`IC_THRESHOLD` 是对值得用于月度再平衡的最小关联程度作出的明确判断，并非由数据推导的数值；通过该分支晋级的特征也尚未经过任何确认。
#
# 在整个横截面上取相同值的列会记为 REVISE。它们无法计算横截面 IC，因此此处没有可用于决策的指标，但仍保留在模型 Notebook 所使用的特征矩阵中。

# %%
triage = {}
for feat in all_feature_cols:
    if feat in date_level_features:
        triage[feat] = ("REVISE", "date_level_feature")
        continue

    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_set
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= MIN_SIGN_CONSISTENCY and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %%
ledger_rows = []
for feat in all_feature_cols:
    decision, note = triage[feat]
    row = {
        "feature": feat,
        "family": families[feat],
        "source": source_of[feat],
        "ic_mean": ic_results.get(feat, {}).get("mean_ic"),
        "hac_t": ic_results.get(feat, {}).get("t_stat"),
        "hac_p": ic_results.get(feat, {}).get("p_value"),
        "fdr_p": None,
        "fdr_sig": False,
        "sign_consistency": fold_stats.get(feat, {}).get("sign_consistency"),
        "worst_fold_ic": fold_stats.get(feat, {}).get("worst_fold_ic"),
        "monotonicity": monotonicity_scores.get(feat),
        "coverage": coverage[feat],
        "staleness": staleness[feat],
        "decision": decision,
        "note": note,
    }
    match = eval_summary.filter(pl.col("feature") == feat)
    if len(match) > 0:
        row["fdr_p"] = float(match["fdr_p"][0])
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

print(
    f"evaluation/triage_ledger.parquet: {triage_ledger.height} features, one row each.\n"
    f"evaluation/ic_timeseries.parquet: {ic_ts_all.height:,} rows, the per-date series behind them."
)

# %% [markdown]
# <a id="the-funnel-end-to-end"></a>
#
# ### 完整筛查漏斗
#
# 每个候选特征最终都会得到三种决策之一；下图展示完整筛查流程：提交了多少特征、多少特征可以跨 ETF 排序、其中多少通过覆盖率和陈旧比例门槛、多少通过错误发现控制，以及多少最终晋级。最后两根柱形之间的差值表示探索分支晋级的特征数。

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

funnel_stages = [
    ("Candidate features", len(all_feature_cols)),
    ("Vary across the cross-section", len(cross_sectional_features)),
    ("Cleared coverage and staleness", n_gate_pass),
    ("Cleared false-discovery control", n_significant_fdr),
    ("Promoted (PROCEED)", len(proceed_features)),
]
fig = go.Figure(
    go.Bar(
        x=[n for _, n in funnel_stages][::-1],
        y=[stage for stage, _ in funnel_stages][::-1],
        orientation="h",
        marker_color=[COLORS["blue"] if i == 4 else GRAY_FILLS["muted"] for i in range(5)][::-1],
        text=[str(n) for _, n in funnel_stages][::-1],
        textposition="outside",
        showlegend=False,
    )
)
fig.update_layout(
    template="ml4t",
    height=380,
    width=900,
    title_text="The promoted set is wider than what clears false-discovery control",
    xaxis_title="Features",
    xaxis_range=[0, len(all_feature_cols) * 1.15],
    margin=dict(l=250),
)
style.show_plotly_with_alt(
    fig,
    "A funnel of five rows counting the features surviving each screen, each labelled with its "
    "count. The rows narrow from the candidate set down through the cross-sectional and "
    "coverage screens, and the false-discovery row counts zero, so it draws no bar at all - "
    "yet the promoted row beneath it is longer than the coverage row is short of, which is "
    "the gap the title names.",
)

# %% [markdown] tags=["results"]
# **分诊结论及其依据。** 每个候选特征都在 `evaluation/triage_ledger.parquet` 中记录一项决策，并通过 `note` 标明是哪条规则产生该决策。**本面板没有特征通过错误发现控制**，因此确认分支不会触发；上方所有晋级都来自探索分支，`note` 均为 `stable_and_above_threshold`。
#
# 这说明此规模的面板所含证据量如何，而非筛查本身有故障。日频采样的月度前向收益只留下 C 节打印的粗略独立观测数；在如此广泛的搜索中，此错误发现控制水平不会在当前证据量下拒绝任何特征。探索分支保留的是跨折方向稳定且关联幅度超过阈值的特征集。它们都尚未得到确认；若读者将晋级数量误当作已确认特征数量，就忽略了 `note` 列。
#
# 本 Notebook 不对整个案例研究作出结论。逐个特征筛查是必要条件，但并非充分条件；这些特征是否可交易，要由后续阶段的回测决定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在 p 值旁边报告搜索规模。** E 节的三个计数分别回答“这些特征中有多少包含信息”；它们之间的差异反映了标签重叠和同时检验所有特征所付出的代价。不知道产生显著性结论的搜索规模，就无法解读该结论。
#
# 2. **将标准误带宽绑定到标签，而非某个固定数值。** 前向收益重叠会使相邻日期相关，相关跨度取决于标签周期。传入标签周期而非手动填写滞后长度，可避免预测周期变化时校正参数与标签脱节。
#
# 3. **在所有特征都存在的行上筛查每个特征。** 在折内拟合的特征只能在该折验证区间内使用。若在完整历史上测量，其覆盖率等于折所覆盖的历史比例，覆盖门槛会把设计属性误判为列损坏；若在所有验证区间的并集上测量，则可与旁边的价格衍生特征进行比较。
#
# 4. **某列无法定义的统计量，不能说明该列的性质。** 描述整体市场的特征在横截面中取相同值，因此没有横截面秩相关。应将其记录为未决，而非记为零；它仍保留在模型 Notebook 使用的矩阵中。
#
# 5. **统计证据，而非列数。** 同一特征族中的特征可能高度相关；排序后的特征对会指出哪些是同一测量的重复录入。一个特征族有多个成员超过冗余阈值，并不代表存在多个独立发现。
#
# **已知限制。** 逐个特征分析无法说明多个特征组合后的表现，`06_linear` 及后续阶段会评估这一点。本筛查只针对主标签，因此无法展示只在其他预测周期有效的特征。此外，探索分支的阈值是针对月度再平衡所需效果作出的判断，而非由数据推导；使用不同预测周期或成本水平的读者应自行设定并明确说明。
#
# **下一步**：`06_linear` 会在整个特征矩阵上拟合正则化线性模型；`20_strategy_synthesis/02_feature_evaluation` 则会读取此账本，并与其他八个案例研究的账本并列比较。
