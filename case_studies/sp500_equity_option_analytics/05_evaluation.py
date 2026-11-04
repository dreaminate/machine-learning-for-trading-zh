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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="sp-500-equity-option-analytics-feature-evaluation"></a>
#
# # 标普 500 股票期权分析：特征评估
#
# 本案例研究现已构建两组特征：`03_financial_features` 从期权曲面和股价构建的八个特征族——横截面排序、隐含波动率水平与动态、偏度与期限结构、方差风险溢价、实现波动率、股票动量和曲面质量；以及 `04_model_based_features` 使用 GJR-GARCH 模型拟合的三个条件波动率估计量。本 notebook 逐一检验它们与配置中指定的主标签——股票前向收益——之间的关系。
#
# 本 notebook 使用的统计量是**信息系数**：每个交易时段计算一次特征值与随后收益在股票间的秩相关。每个时段得到一个数值，组成一条时间序列；该序列依次回答三个问题：特征是否按最终收益顺序为股票排序；它是在每个滚动前推验证窗口中都如此，还是只在某一个窗口中如此；一次性检验全部候选项会如何影响表现最佳者的可信度。最终输出为每个特征记录一项决策。
#
# 两个上游 notebook 都说明，特征是否具有预测能力应在此处判断，且二者都不做筛选。下游不会应用这里的结论：第 11 章起的模型都在整个特征矩阵上训练，并由正则化处理冗余。记录为 STOP 是对特征的判断，不会替读者过滤数据。
#
# 下方所有统计量都只用开发时段计算。此处不会读取 2021 年留出集；它只会在第 20 章中针对唯一选定的配置使用一次。
#
# **学习目标**
#
# - 每个交易时段计算一次股票间秩相关，并对所得时间序列求平均，以衡量候选特征是否按下一周收益的顺序为股票排序。
# - 扩大平均值的不确定性估计，以考虑相邻五日收益有四天重叠这一情况；相邻时段因此几乎携带相同的信息。
# - 对整组同时检验进行显著性校正，避免被判为有预测能力的特征数量仅仅等于按该检验数目预期会偶然出现的数量。
# - 区分在两个验证窗口中关系均成立的候选项与在窗口间反转的候选项，并为每个特征记录它属于哪一种。
#
# **书中参考**：§7.3（单变量特征—标签评估）和 §7.4（搜索核算与多重检验）。§8.6 是搜索控制的次要参考。
#
# **读取内容**：`features/financial.parquet`、`features/model_based.parquet`、`labels/fwd_ret_5d.parquet`，以及 `config/setup.yaml` 中的评估设置。
#
# **写出内容**：`evaluation/triage_ledger.parquet`，每个特征一行，由 `20_strategy_synthesis/02_feature_evaluation.py` 读取并并列展示九个案例研究的筛选结果；以及 `evaluation/ic_timeseries.parquet`，按下方图表汇总所用的粒度记录逐时段序列。
#
# **前置条件**：必须先运行 `03_financial_features.py` 和 `04_model_based_features.py`。

# %%
"""标普 500 股票期权分析：特征评估。"""

import warnings
from datetime import date

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr
from scipy.stats import t as student_t

import utils.style as style
from case_studies.utils.cv_window import fold_boundary_date, modeling_fold_boundaries
from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
    register_frame,
)
from utils.cv_splits import load_evaluation_config
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir

# 仅作窄范围过滤，不作全面屏蔽：估计器自身关于缺失带宽的警告仍会显示。
warnings.filterwarnings("ignore", category=FutureWarning)

# 将 ML4T Plotly 模板（配色、字体、网格线）设为默认值，并提供书中的调色板，使每幅图都从 utils.style 获取颜色。
style.apply_ml4t_style()
COLORS = style.COLORS
GRAY_FILLS = style.GRAY_FILLS
show_plotly_with_alt = style.show_plotly_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 此处有两类常数；读者将本案例研究用于自己的数据时，二者区别很重要。第一类描述案例研究，从 `config/setup.yaml` 读取，因此在该文件中修改会同步影响本 notebook：主标签是哪一个、标签向前观察多远、留出集何时开始，以及矩阵应包含哪些特征族。第二类是本筛选对覆盖率、稳定性或效应量达到多少才算足够的判断；没有配置文件能替我们决定这些阈值，因此在此明确声明，并在下方展示每项阈值所作出的决策。
#
# 横截面秩相关所需的最小股票数就是其中一项阈值。低于该数量，相关系数只是在太少的股票间排序，没有实际意义，因此该时段不纳入平均值。缩减运行加载的股票少于生产运行；面板构建后，下限会按实际加载的投资范围封顶，使筛选门槛随数据规模缩小，而不会静默排除所有时段。

# %%
CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
PRIMARY_LABEL = setup["labels"]["primary"]
PRIMARY_LABEL_FILE = f"{PRIMARY_LABEL}.parquet"
# `5D` -> 5 个交易时段。该预测期会用两次：既决定留出集边界处应删除多少开发时段，也决定第 2 节 Newey-West 校正的带宽。
LABEL_HORIZON_SESSIONS = int(str(setup["labels"]["horizons"][PRIMARY_LABEL]).rstrip("Dd"))
HAC_MAXLAGS = LABEL_HORIZON_SESSIONS
FEATURE_FAMILIES = families_from_config(setup)
GARCH_FAMILY = "conditional volatility"

# 本筛选自身的阈值。
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
REDUNDANCY_CUT = 0.70
IC_THRESHOLD = 0.005
N_QUANTILES = 5
MIN_CROSS_SECTION_DEFAULT = 20  # 下方会按实际加载的投资范围封顶
NON_FEATURE_COLS = {"fold", "is_holdout"}  # 键列和标志列，不是候选特征

# %%
print("Read from config/setup.yaml - what this case study is:")
print(
    f"  The primary label is {PRIMARY_LABEL}, the return over the next "
    f"{LABEL_HORIZON_SESSIONS} sessions. Every feature is screened against it, and "
    f"because two labels one session apart cover {LABEL_HORIZON_SESSIONS - 1} of the "
    f"same {LABEL_HORIZON_SESSIONS} sessions, the significance test has to price that "
    f"overlap in."
)
print(
    f"  The holdout begins {setup['evaluation']['holdout_start']}. No statistic here "
    f"may reach it, either directly or through a label that settles after it."
)
print(
    f"  The walk-forward scheme declares {setup['evaluation']['n_splits']} folds. That "
    f"is how many separate windows a feature has to agree with itself across, and this "
    f"is as few as such a test can have."
)
print("\nThis screen's own bounds - how much is enough:")
print(
    f"  A feature is dropped before its association is measured unless at least "
    f"{COVERAGE_MIN:.0%} of its rows carry a value, because the names a thin surface "
    f"is missing are not a random sample of the universe."
)
print(
    f"  It is also dropped if more than {STALENESS_MAX:.0%} of its rows repeat the "
    f"previous session's value, which is what a stopped feed looks like and would "
    f"show up as a correlation that is really the carry-forward."
)
print(
    f"  Of the features this notebook ends up calling predictive, it accepts that up "
    f"to {FDR_ALPHA:.0%} of them are false."
)
print(
    f"  Fold agreement is set at {SIGN_CONSISTENCY_MIN:.0%} of folds sharing the "
    f"feature's own sign; with two folds that is a yes or no, not a proportion."
)
print(
    f"  The effect-size floor for promotion without significance is a mean absolute "
    f"information coefficient of {IC_THRESHOLD}; section 3 says what sets the level."
)
print(
    f"  Two features are treated as one ordering under two names once their rank "
    f"correlation exceeds {REDUNDANCY_CUT} in absolute value, and only one of them "
    f"then stands for the pair."
)

# %% [markdown]
# <a id="0-load-the-artifacts-and-build-the-evaluation-panel"></a>
#
# ## 0. 加载产物并构建评估面板
#
# 此处使用三个产物：`03_financial_features` 的金融特征、`04_model_based_features` 的条件波动率估计量，以及主标签。金融特征列是可观测价格和期权曲面的确定性变换，每个 `(timestamp, symbol)` 一行，可直接按键连接。
#
# **基于模型的产物现在也以相同方式连接，过去则不是如此**。`04_model_based_features` 按时序在每只证券自身的历史上重新拟合 GJR-GARCH，而非在每折的训练窗口内各拟合一次，因此 `model_based.parquet` 每个 `(timestamp, symbol)` 只有一行，也没有 `fold` 列。每个值都来自严格早于其标记时段的最近一次参数估计；训练行和验证行相同，因此无需切除样本内部分，也不存在混淆折来源的问题。
#
# 因此，本 notebook 不再需要过去的整套处理：按折筛选、用于捕捉验证窗口重叠的唯一性检查，以及只保留验证行后所需的受限筛选窗口。现在，GARCH 列在重估时序实际输出值的位置都有定义，也就是每只证券自身预热期之后的所有时段。
#
# **相应新增的是短历史股票上的空值**。在证券完成预热期之前，重估时序不会为其输出任何值；若某股票在面板中上市较晚，可能永远无法完成预热期。旧方案不会产生这些空值，因为它在每折的整个训练窗口上拟合，并向后填充窗口内的值；因此列之所以完整，恰恰是因为拟合使用了未来数据。下方会删除并计数这些行，而非因此报错。若保留它们，就会在模型特征不存在的行上评估金融特征；本节的目的，是在相同行上比较两者。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")
label_df = pl.read_parquet(CASE_DIR / "labels" / PRIMARY_LABEL_FILE)

for name, frame in (("financial", features), ("model_based", temporal), (PRIMARY_LABEL, label_df)):
    missing = sorted(set(JOIN_COLS) - set(frame.columns))
    if missing:
        msg = f"{name} does not carry the canonical key columns {missing}: {frame.columns}"
        raise KeyError(msg)

label_col = next(c for c in label_df.columns if c not in JOIN_COLS)
cv_config = load_evaluation_config(CASE_STUDY_ID)

print(f"Financial features: {features.shape[0]:,} rows x {features.shape[1]} columns")
print(f"Model-based features: {temporal.shape[0]:,} rows x {temporal.shape[1]} columns")
print(f"Label {label_col}: {label_df.shape[0]:,} rows")

# %%
financial_cols = [c for c in features.columns if c not in JOIN_COLS and c not in NON_FEATURE_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS and c not in NON_FEATURE_COLS]

# 此处使用的折由第 04 阶段调用的同一生成器产生，因此两侧的折编号含义一致。第 04 阶段额外添加的整个开发窗口折不在此列表中，因此不会在此处选取。
producer_folds = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
if not producer_folds:
    msg = f"No canonical modeling folds for {CASE_STUDY_ID}/{PRIMARY_LABEL}"
    raise RuntimeError(msg)
# 该生成器使用 pandas `DatetimeIndex` 为标签时间线编索引，因此无论标签 parquet 中的日期类型为何，边界都会返回 `Timestamp`。第 3 节会将折结束日期与配置中以日历日期表示的 `holdout_start_date` 比较；`Timestamp` 与 `date` 比较会报错，而非返回结果。在此处统一转换一次，才能无需再次解析就比较和筛选下方所有区间。
_SPAN_FIELDS = ("train_start", "train_end", "val_start", "val_end")
producer_folds = [
    {**f, **{field: fold_boundary_date(f[field]) for field in _SPAN_FIELDS}} for f in producer_folds
]

# 该产物已做到每个键一行；更重要的是，每行都属于样本外，因为其参数严格在该行之前拟合。此处仍要裁剪的是时间范围，因此下方筛选会在与下游模型相同的验证窗口上测量，而非覆盖整个面板。
temporal_oos = temporal.filter(
    (pl.col(DATE_COL) >= min(f["val_start"] for f in producer_folds))
    & (pl.col(DATE_COL) <= max(f["val_end"] for f in producer_folds))
)
if temporal_oos.select(JOIN_COLS).n_unique() != len(temporal_oos):
    msg = "model_based.parquet is not one row per (timestamp, symbol)"
    raise ValueError(msg)

# GARCH 列可供筛选的时间窗口。窗口之外这些列按构造不存在，而非数据缺失；第 1 节的分母使用此窗口，而不是整个开发面板。
TEMPORAL_WINDOW = (
    min(f["val_start"] for f in producer_folds),
    max(f["val_end"] for f in producer_folds),
)

for f in producer_folds:
    print(
        f"fold {f['fold']}: fitted {f['train_start']} to {f['train_end']}, "
        f"kept {f['val_start']} to {f['val_end']}"
    )
print(
    f"Model-based rows: {len(temporal):,} in the artifact -> {len(temporal_oos):,} taken "
    f"from validation windows only ({TEMPORAL_WINDOW[0]} to {TEMPORAL_WINDOW[1]})"
)

# 使用左连接，以保留所有金融特征行；验证窗口之外的 GARCH 列为空值。这里会检查行数而非直接信任连接结果：右侧若有重复键，会悄悄扩增面板。
eval_panel = features.join(temporal_oos, on=JOIN_COLS, how="left")
if len(eval_panel) != len(features):
    msg = f"Model-based join changed the panel row count: {len(features):,} -> {len(eval_panel):,}"
    raise ValueError(msg)
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")

# 在筛选窗口内，GARCH 列为空表示该证券尚未完成预热期，而非重估时序拒绝输出该值。这些行要在此处删除，而不能从 `temporal_oos` 中删除：上方是左连接，从右侧移除后它们仍会以空值行的形式回来。连接后再删除，才能使第 1 节的两组特征使用同一个样本——这正是该节要作的比较。窗口外的列按构造不存在，因此保留这些行。
_in_window = (pl.col(DATE_COL) >= TEMPORAL_WINDOW[0]) & (pl.col(DATE_COL) <= TEMPORAL_WINDOW[1])
_window_rows = eval_panel.filter(_in_window).height
eval_panel = eval_panel.filter(~_in_window | pl.all_horizontal(pl.col(temporal_cols).is_not_null()))
_dropped = _window_rows - eval_panel.filter(_in_window).height
if _dropped:
    print(
        f"Dropped {_dropped:,} of {_window_rows:,} rows in the screening window "
        f"({_dropped / _window_rows:.2%}) whose security had not cleared its GARCH burn-in, so "
        "both feature families are now measured on the same rows."
    )

all_feature_cols = financial_cols + temporal_cols

if MAX_SYMBOLS > 0:
    # 使用 `top_entities`，而非本地缩减逻辑。规则相同，都是选择观测最多的股票代码；但平局处理不同：旧逻辑只按行数排序，计数相同时由数据框行顺序决定胜者，而行顺序在不同运行和调用方之间并不稳定。两个阶段将同一面板缩减到相同规模时必须选出同一投资范围；否则只被其中一方选中的股票会在另一方携带空值特征，运行看似正常，结论却错误。
    eval_panel = eval_panel.filter(
        pl.col("symbol").is_in(top_entities(eval_panel, MAX_SYMBOLS, entity_col="symbol"))
    )

# %% [markdown]
# <a id="hold-back-the-2021-window-and-the-sessions-whose-labels-reach-it"></a>
#
# ### 留出 2021 年窗口，以及标签结果延伸至其中的时段
#
# 两个上游 notebook 都将特征预测能力留待本 notebook 判断，因此下方每项统计——覆盖率、陈旧率、信息系数及其显著性、多重检验校正、折间稳定性和分流结果——都只在开发时段上计算。
#
# 仅删除日期在 2021 年的时段并不够。在最后一个开发时段作出的决策，其标签是随后五个时段的收益，而这五个时段属于 2021 年；因此该决策已经包含了留出期的信息。最后五个开发时段也必须删除。这称为**禁运期**：在边界两侧保留的观测，其结果都不会在另一侧才确定。禁运期宽度等于标签自身的预测期，并按该面板的交易日历以交易时段计数，而非按日历日计数。

# %%
holdout_start = str(cv_config["holdout_start"])[:10]
holdout_start_date = date.fromisoformat(holdout_start)

dev_sessions = eval_panel.filter(pl.col(DATE_COL) < holdout_start_date)[DATE_COL].unique().sort()
if dev_sessions.len() > LABEL_HORIZON_SESSIONS:
    embargo_cutoff = dev_sessions[-(LABEL_HORIZON_SESSIONS + 1)]
    eval_panel = eval_panel.filter(pl.col(DATE_COL) <= embargo_cutoff)
else:
    eval_panel = eval_panel.filter(pl.col(DATE_COL) < holdout_start_date)

print(
    f"Holdout begins {holdout_start}. Evaluating "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}: "
    f"{eval_panel[DATE_COL].n_unique():,} development sessions, after a "
    f"{LABEL_HORIZON_SESSIONS}-session embargo at the boundary."
)

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_CROSS_SECTION = min(MIN_CROSS_SECTION_DEFAULT, n_symbols)
print(
    f"Panel: {n_rows:,} rows, {n_symbols} symbols, {n_dates:,} sessions. "
    f"A session enters the average only with at least {MIN_CROSS_SECTION} names "
    f"carrying both the feature and the label."
)

# %% [markdown]
# <a id="what-is-being-screened"></a>
#
# ### 筛选对象
#
# 候选集由 `config/setup.yaml` 中声明的特征登记表确定，每个特征族一行，另加 `04_model_based_features` 的条件波动率列。登记表会在测试前固定搜索集：它说明有哪些特征族、各自依据什么构建以及意在捕捉什么；若某列没有登记行，就会报错，而不会在无人声明的名称下直接筛选。`lookback` 表示该特征族最长窗口回看的交易时段数；`lag` 表示输入信息变得可知前的延迟时长。所有读取期权曲面的特征均延迟一个交易时段，因为曲面汇总标记在其汇总时段的收盘时，而决策要到下一时段才会采取。

# %%
families = assign_families(financial_cols, FEATURE_FAMILIES) | dict.fromkeys(
    temporal_cols, GARCH_FAMILY
)
register = register_frame(FEATURE_FAMILIES, financial_cols).select(
    ["family", "columns", "role", "inputs", "lookback (bars)", "lag (bars)", "representation"]
)
print(
    f"{len(financial_cols)} financial features in {len(FEATURE_FAMILIES)} declared families, "
    f"plus {len(temporal_cols)} in {GARCH_FAMILY} from 04_model_based_features, "
    f"screened against {label_col}."
)
register

# %% [markdown]
# <a id="the-artifact-gate"></a>
#
# ## 产物质量门槛
#
# 测量任何特征前先回答一个问题：这些产物中是否有明显损坏的数据——非有限值、负价格，或股票不可能在一周内实现的收益？这是文件本身的属性，与第 1 节逐特征进行的覆盖率和陈旧率筛选不同；后者判断完整的列是否也可用。
#
# 标签边界是这道门槛中的唯一判断项。股票一周内涨至三倍或下跌三分之二虽罕见，但有可能发生；一周内变动数百个百分点，则说明价格序列未针对公司行动作调整，并被当作收益写入标签。因此，边界设在市场合理可能变动范围之上、未复权拆股幅度之下。若将其设为实际观察到的最大变动，下一次真实极端变动会触发门槛；若设高一个数量级，本应捕捉的异常产物就会漏过。

# %%
MAX_ABS_LABEL_RETURN = 3.0

quality = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=MAX_ABS_LABEL_RETURN,
    fail_on_critical=True,
)
print(
    f"Largest absolute {label_col} in the panel: "
    f"{eval_panel[label_col].abs().max():.3f}, against a bound of {MAX_ABS_LABEL_RETURN}."
)
print(f"Critical issues: {quality['n_critical']}, warnings: {quality['n_warning']}")

# %% [markdown]
# <a id="1-can-the-definition-be-trusted"></a>
#
# ## 1. 特征定义是否可靠？
#
# 无论特征是否具有预测能力，它都具有两项属性；在衡量预测能力前，两项都必须达标。**覆盖率**是存在有效值的行所占比例。**陈旧率**是数值与该股票上一时段相同的行所占比例；从数据内部看，停止更新的数据源正是这种表现。书中 §7.3 列出四项正确性问题；这里检查其中两项，另外两项——时序与滞后一致性、掩码对齐——在上方登记表声明各特征族滞后时一并确定。
#
# 对期权数据而言，这两项尤其重要。只有在相应到期期限和 delta 分组中有合约报价的股票才会有曲面汇总，因此指数中流动性较低的一半股票，其隐含波动率值少于流动性较高的一半；而缺失的股票并非随机样本，所以低覆盖率会构成问题，而非只是麻烦。此外，所有源自曲面的特征族都滞后一时段读取；若某股票的曲面未更新，就会沿用前一时段的数值。若一列大多重复自身，基于它计算的相关性衡量的就是前向填充值。
#
# 当覆盖率达到下限且陈旧率低于上限时，特征才通过；两个边界都在上方随配置一并打印。图中展示所有候选项相对于两条边界的位置，而不只展示未通过的特征，因为相对位置能让读者判断边界是否实际发挥作用。
#
# **每列都只在其实际覆盖的窗口内筛选**。金融特征列使用全部开发时段；三个 GARCH 列则使用各折验证窗口的并集，因为第 04 阶段在这些窗口之外没有产生样本外拟合值，因此该列是按构造不存在，而非数据缺失。若用整个开发面板计算这些列的覆盖率，就会把折时序造成的范围差异误报为数据质量问题，进而以不适用于这些列的理由将其剔除。

# %%
coverage = {}
staleness = {}

# 每列有资格参与筛选的行。GARCH 列只在各折验证窗口内有定义；其他列覆盖整个面板。
eligible_rows = {}
for feat in all_feature_cols:
    if feat in temporal_cols:
        eligible_rows[feat] = eval_panel.filter(
            (pl.col(DATE_COL) >= TEMPORAL_WINDOW[0]) & (pl.col(DATE_COL) <= TEMPORAL_WINDOW[1])
        )
    else:
        eligible_rows[feat] = eval_panel

for feat in all_feature_cols:
    frame = eligible_rows[feat]
    denom = len(frame)
    coverage[feat] = frame[feat].drop_nulls().len() / denom

    unchanged = (
        frame.sort(JOIN_COLS)
        .select((pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("same"))["same"]
        .sum()
    )
    staleness[feat] = float(unchanged) / max(denom - frame["symbol"].n_unique(), 1)

correctness = {
    feat: coverage[feat] >= COVERAGE_MIN and staleness[feat] <= STALENESS_MAX
    for feat in all_feature_cols
}
n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
print(f"Cleared both bounds: {n_pass}. Failed at least one: {n_fail}.")

screened_out = pl.DataFrame(
    {
        "feature": [f for f, ok in correctness.items() if not ok],
        "family": [families[f] for f, ok in correctness.items() if not ok],
        "coverage": [round(coverage[f], 3) for f, ok in correctness.items() if not ok],
        "staleness": [round(staleness[f], 3) for f, ok in correctness.items() if not ok],
    }
).sort("coverage")
screened_out

# %%
fig = go.Figure()
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared both bounds"),
    (False, COLORS["copper"], "Failed at least one"),
):
    members = [f for f in all_feature_cols if correctness[f] is cleared]
    if not members:
        continue
    _ = fig.add_trace(
        go.Scatter(
            x=[staleness[f] for f in members],
            y=[coverage[f] for f in members],
            mode="markers",
            marker={"color": color, "size": 9, "opacity": 0.85},
            text=members,
            name=name,
        )
    )
_ = fig.add_hline(
    y=COVERAGE_MIN,
    line={"color": COLORS["neutral"], "width": 1, "dash": "dash"},
    annotation_text="coverage bound",
)
_ = fig.add_vline(
    x=STALENESS_MAX,
    line={"color": COLORS["neutral"], "width": 1, "dash": "dash"},
    annotation_text="staleness bound",
)
fig.update_layout(
    title="Coverage and staleness each rule out candidates, and no feature fails both",
    xaxis_title="Fraction of rows unchanged from the prior session",
    yaxis_title="Fraction of rows non-null",
    height=520,
    width=1000,
    legend={"orientation": "h", "y": -0.18},
)
show_plotly_with_alt(
    fig,
    "Scatter of every candidate feature, coverage on the vertical axis against staleness on the "
    "horizontal, with a dashed rule at each bound. Most points sit in a dense cluster at the top "
    "left: staleness at or near zero and coverage between about 0.85 and one, all in the colour "
    "used for features that cleared. The features that failed form two separate groups. One is a "
    "band below the coverage rule, between about 0.03 and 0.60 covered, at staleness under 0.16. "
    "The other is a single point at the far right, fully covered but with about 0.99 of its rows "
    "repeating the previous session. No point sits in the lower-right quadrant, which is where a "
    "feature failing both bounds would fall.",
)
only_staleness = sum(
    1
    for f in all_feature_cols
    if not correctness[f] and coverage[f] >= COVERAGE_MIN and staleness[f] > STALENESS_MAX
)
only_coverage = sum(
    1
    for f in all_feature_cols
    if not correctness[f] and coverage[f] < COVERAGE_MIN and staleness[f] <= STALENESS_MAX
)
print(f"Failed on staleness alone: {only_staleness}")
print(f"Failed on coverage alone:  {only_coverage}")
print(f"Failed on both:            {n_fail - only_staleness - only_coverage}")

# %% [markdown]
# <a id="2-does-the-feature-carry-information-about-the-label"></a>
#
# ## 2. 特征是否包含与标签有关的信息？
#
# **信息系数**每个交易时段给出一个数值：在当日有报价的股票中，计算特征值与随后一周收益之间的 Spearman 秩相关。使用秩相关而非 Pearson 相关，因为多空组合依据股票排序行动，而非股票间差距大小；这样单个离群值也不会决定结果。对开发窗口中的这条序列求平均，得到特征的平均信息系数；后续各节将评估该平均值的可靠性。
#
# **显著性检验必须计入标签重叠**。相隔一个时段的两个标签有四个共同交易日，因此相邻的信息系数并非独立抽样；假设它们独立的常规均值标准误会过小。**Newey-West** 估计量允许相邻观测在指定滞后阶数内相关，从而替代该标准误。此处带宽等于标签自身的预测期，即五个交易时段；相隔五个时段后，两个标签才不再共享交易日。该估计量按输入顺序读取序列，因此传入前会先按日期排序。
#
# 少数列描述整体市场状态，而非单只股票，因此在同一时段对所有股票取值相同。常数列的横截面相关性没有定义，但这并非这些列的缺陷：它们仍是多变量模型的有效条件变量。因此这里将它们单独列出，不作相关性测量。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

# 若某列在典型交易时段没有横截面离散度，它就是市场状态变量，而非横截面排序候选项。
cs_std_df = eval_panel.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

if date_level_features:
    print(f"Constant across names on a session, so not rankable: {sorted(date_level_features)}")

# %%
# 按交易时段遍历一遍，并在每个时段评估所有特征。
cs_features = [f for f in evaluable_features if f not in date_level_features]
cols_needed = [DATE_COL] + cs_features + [label_col]
eval_sub = eval_panel.select(cols_needed).drop_nulls(subset=[label_col])

dates_list = eval_sub[DATE_COL].unique().sort().to_list()
n_total = len(dates_list)

ic_series_data = {feat: [] for feat in cs_features}

for i, dt in enumerate(dates_list):
    cross_section = eval_sub.filter(pl.col(DATE_COL) == dt)
    n_obs = len(cross_section)
    if n_obs < MIN_CROSS_SECTION:
        continue

    label_arr = cross_section[label_col].to_numpy()
    label_valid = ~np.isnan(label_arr)

    for feat in cs_features:
        feat_arr = cross_section[feat].to_numpy()
        valid_mask = label_valid & ~np.isnan(feat_arr)
        n_valid = int(valid_mask.sum())
        if n_valid >= MIN_CROSS_SECTION:
            ic_val, _ = spearmanr(feat_arr[valid_mask], label_arr[valid_mask])
            if not np.isnan(ic_val):
                ic_series_data[feat].append((dt, float(ic_val), n_valid))

    if (i + 1) % 200 == 0:
        print(f"  scored {i + 1} of {n_total} sessions")

print(f"  scored {n_total} of {n_total} sessions")

# %%
MIN_SESSIONS_FOR_INFERENCE = 20

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    data = ic_series_data[feat]
    if len(data) < MIN_SESSIONS_FOR_INFERENCE:
        continue
    dates_f, ics_f, nobs_f = zip(*data, strict=False)
    ic_df = pl.DataFrame({DATE_COL: list(dates_f), "ic": list(ics_f), "n_obs": list(nobs_f)}).sort(
        DATE_COL
    )
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_timeseries[feat] = ic_df

print(f"Mean information coefficient and its significance for {len(ic_results)} features.")

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的时间序列
#
# 均值是时间序列的摘要，而决定微弱关联是否可用的两种情况只能在序列本身中看到：关联完全由某一次行情推动，或关联在中途改变符号。左图绘制最强特征逐时段的信息系数及其滚动季度均值，因此这两种模式都会显现。
#
# 右图在同一坐标轴上展示最强特征平均值的三种区间估计。朴素区间假设每个时段独立抽样；Newey-West 区间允许相邻时段相关；区块自助法通过重采样连续时段区块而非单个时段，因此既不依赖方差公式，也不假定分布。五时段标签导致时段大量重叠；灰色带与海军蓝柱之间的距离，正是独立性假设带来的差异。计入这一代价后，区间是否仍排除零，就是本节要回答的问题。
#
# 此处绘制的序列会在最后写入 `evaluation/ic_timeseries.parquet`，下方所有汇总都由该粒度的序列计算。

# %%
IC_ROLLING_WINDOW = 63  # 一个季度的交易时段数
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[:8]
# 区间带使用与上表相同的带宽。此函数接收预测期，并将滞后阶数设为比预测期少一，因此传入的数值要比滞后阶数多一；这样图表和表格呈现的就是同一校正的两种读法。
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=HAC_MAXLAGS + 1, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
print(f"Largest absolute mean information coefficient: {leader}")


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    """根据一对区间边界绘制不对称的 Plotly 误差线。"""
    return {
        "type": "data",
        "symmetric": False,
        "array": [
            ic_uncertainty[name][upper] - ic_uncertainty[name]["mean_ic"] for name in features
        ],
        "arrayminus": [
            ic_uncertainty[name]["mean_ic"] - ic_uncertainty[name][lower] for name in features
        ],
    }


# %%
if leader:
    leader_series = (
        ic_timeseries[leader]
        .sort(DATE_COL)
        .with_columns(pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling"))
    )
    interval_features = list(reversed(leaders))
    interval_means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=(
            f"Session-by-session IC of {leader}, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.18,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["ic"],
            mode="lines",
            line={"color": COLORS["neutral"], "width": 0.6},
            opacity=0.45,
            name="Daily IC",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["rolling"],
            mode="lines",
            line={"color": COLORS["blue"], "width": 2},
            name="Rolling mean over one quarter",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_hline(
        y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 1, "opacity": 0.0},
            error_x=interval_arms(interval_features, "ci_naive_lower", "ci_naive_upper")
            | {"color": GRAY_FILLS["tertiary"], "thickness": 11, "width": 0},
            name="Naive interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 9},
            error_x=interval_arms(interval_features, "ci_hac_lower", "ci_hac_upper")
            | {"color": COLORS["blue"], "thickness": 1.5},
            name="Newey-West interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[ic_uncertainty[name][bound] for name in interval_features for bound in BOOT_BOUNDS],
            y=[name for name in interval_features for _ in BOOT_BOUNDS],
            mode="markers",
            marker={"color": COLORS["copper"], "size": 8, "symbol": "line-ns-open"},
            name="Block-bootstrap bounds",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_vline(
        x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=2
    )
    fig.update_layout(
        title="Pricing the overlap widens every interval, and nearly all then cross zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 210},
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_yaxes(title_text="Cross-sectional Spearman IC", row=1, col=1)
    fig.update_xaxes(title_text="Development session", row=1, col=1)
    fig.update_xaxes(title_text="Mean IC, 95% intervals", row=1, col=2)
    show_plotly_with_alt(
        fig,
        "Two panels. On the left, the session-by-session information coefficient of the strongest "
        "feature as a pale noisy series spanning roughly minus 0.8 to plus 0.65, with a darker "
        "rolling quarterly mean drawn through it that stays within about 0.1 of zero for most of "
        "the development window and dips to about minus 0.22 during the first half of 2020. On "
        "the right, eight features each drawn three ways: a short pale block for the naive "
        "interval, a longer thin whisker with a dot at the mean for the Newey-West interval, and "
        "a pair of tick marks for the block-bootstrap bounds. The Newey-West whisker is wider "
        "than the naive block for every one of the eight. Seven of the eight whiskers cross the "
        "rule at zero; the near-term term-structure slope is the one that does not, and its "
        "block-bootstrap ticks reach zero even though its whisker stops short of it.",
    )

# %% [markdown]
# <a id="is-it-the-same-association-in-every-window-or-one-episode"></a>
#
# ### 关联在每个窗口中都相同，还是只来自一次行情？
#
# 整个开发窗口上的平均值，既可能来自始终有效的特征，也可能来自只在一次行情中有效、随后反转的特征。滚动前推折可以将二者区分开：每折的验证窗口都是模型在该折拟合时未见过的一段时段；若特征确实包含信息，它在每个窗口中都应指向同一方向。
#
# **符号一致性**是各折平均信息系数与特征自身整体估计符号相同的折所占比例。应与特征自身方向比较，而非一律要求为正：每个窗口都为负的候选项，与每个窗口都为正的候选项同样稳定；若只统计*正*值折，所有反向预测特征都会得到零分，无论它们多可靠都无法晋级。`worst_fold_ic` 也遵循相同规则——它是最不符合特征自身方向的一折；对负向特征而言，该值是代数最大值而非最小值。
#
# **折边界只来自一个来源**，即第 04 阶段用于判断哪些行属于样本外的同一生成器。这样连接两侧的折编号含义一致，也确保此处只在验证窗口上测量稳定性。验证窗口覆盖开发期较晚部分，因为滚动前推方案会将较早时段用于训练；因此第 2 节的平均值覆盖时段比这些折更多，二者不应被期待完全一致。
#
# 本案例研究声明两个折，因此符号一致性只能取 0、1/2 或 1。两个数值之间的四分位数不值得报告，所以图中直接展示各折均值；配置打印的一致率下限实际上是通过/不通过：两个窗口方向一致，或该特征未达标。两个折对稳定性的检验较弱，下方不会对此作其他暗示。

# %%
fold_windows = [(f["val_start"], f["val_end"]) for f in producer_folds]
for f in producer_folds:
    print(
        f"fold {f['fold']}: fitted {f['train_start']} to {f['train_end']}, "
        f"validated {f['val_start']} to {f['val_end']}"
    )
if max(end for _, end in fold_windows) >= holdout_start_date:
    msg = "A validation fold ends at or after the holdout boundary"
    raise ValueError(msg)

fold_stats = {}
for feat in ic_results:
    fold_ics = []
    ts = ic_timeseries[feat]
    for fold_start, fold_end in fold_windows:
        fold_ic = ts.filter((pl.col(DATE_COL) >= fold_start) & (pl.col(DATE_COL) <= fold_end))
        if len(fold_ic) >= 5:
            fold_ics.append(float(fold_ic["ic"].mean()))

    if fold_ics:
        direction = 1.0 if (ic_results[feat]["mean_ic"] or 0.0) >= 0 else -1.0
        signed = [ic * direction for ic in fold_ics]
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": sum(1 for s in signed if s > 0) / len(fold_ics),
            "worst_fold_ic": fold_ics[int(np.argmin(signed))],
            "best_fold_ic": fold_ics[int(np.argmax(signed))],
            "median_fold_ic": float(np.median(fold_ics)),
            "fold_ics": fold_ics,
        }

n_consistent = sum(
    1 for stats in fold_stats.values() if stats["sign_consistency"] >= SIGN_CONSISTENCY_MIN
)
print(
    f"Both validation windows agree with the feature's own direction for "
    f"{n_consistent} of the {len(fold_stats)} features scored across folds."
)

# %%
stability_features = [name for name in reversed(leaders) if name in fold_stats]
if stability_features:
    fig = go.Figure()
    _ = fig.add_trace(
        go.Scatter(
            x=[value for name in stability_features for value in fold_stats[name]["fold_ics"]],
            y=[name for name in stability_features for _ in fold_stats[name]["fold_ics"]],
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 9, "opacity": 0.6},
            name="Fold mean IC",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["median_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 13, "symbol": "diamond"},
            name="Median fold",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["worst_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={
                "color": COLORS["negative"],
                "size": 12,
                "symbol": "x-thin",
                "line": {"width": 2, "color": COLORS["negative"]},
            },
            name="Least favorable fold",
        )
    )
    _ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
    fig.update_layout(
        title="Several of the leading features reverse their IC sign between the two folds",
        xaxis_title="Mean cross-sectional IC within the fold",
        height=500,
        width=1000,
        margin={"l": 220},
        legend={"orientation": "h", "y": -0.18},
    )
    show_plotly_with_alt(
        fig,
        "Eight features, one row each, on an axis of mean information coefficient within a fold "
        "running from about minus 0.04 to plus 0.03 with a rule at zero. Each row carries the two "
        "fold means as plain markers, a diamond at the median fold and a cross at the fold "
        "furthest against the feature's own direction. For five of the eight - the three momentum "
        "columns, the 7-day implied volatility and the near-term term slope - the two fold means "
        "sit on opposite sides of zero, so the cross and the diamond straddle the rule. For "
        "`rv_63` and `gk_vol_21` both folds are negative and the markers bunch together left of "
        "zero. `mom_skip_recent` has both folds positive.",
    )

# %% [markdown]
# <a id="3-what-did-the-search-cost"></a>
#
# ## 3. 搜索付出了什么代价？
#
# **先明确搜索集**。p 值回答“如果特征完全没有信息，这个结果有多意外”；只有结合接受检验的特征数量，这个问题才有意义：在固定显著性水平下测试足够多候选项，即使它们都毫无信息，也会纯粹因为数量而有一部分看似显著。因此，先声明搜索集，再作校正。搜索集包括上方登记表中的所有列——已声明的特征族和条件波动率估计量——但仅限于通过第 1 节筛选的列。特征生成时不使用标签；看到相关性后没有向登记表添加任何内容。这里只筛选主标签，其他已声明的标签变体不参与检验，因此不计入搜索数量。
#
# **多重检验校正**。Benjamini-Hochberg 程序对 p 值排序，并尽可能多地拒绝最小的 p 值，同时将拒绝项中错误发现的预期比例控制在声明的错误发现率以内。这比“完全没有假阳性”的保证弱，但实用得多：它会随搜索规模调整，而不像此规模下的 Bonferroni 类界限那样使结果全部归零。
#
# 此处打印三个数量，它们之间的差异正是本节要展示的内容：将每个时段视作独立观测时有多少特征显著；计入标签重叠后还有多少显著；以及在整组特征同时接受检验后还有多少通过。
#
# **通过项很少或没有，是本案例研究的结果，不是筛选失败**。隐含波动率预测一只股票未来的波动幅度，却不说明它将向哪个方向变动；没有充分理由认为隐含波动率水平本身能为下一周收益排序。这些特征组合起来是否有贡献是另一个问题，本 notebook 不检验这一点。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if f in temporal_cols else "financial" for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": [float(p) for p in fdr_result["adjusted_p_values"]],
        "fdr_sig": [bool(r) for r in fdr_result["rejected"]],
        "naive_t": [ic_results[f]["naive_t_stat"] for f in feature_names],
    },
    schema_overrides={
        "ic_mean": pl.Float64,
        "hac_se": pl.Float64,
        "hac_t": pl.Float64,
        "hac_p": pl.Float64,
        "fdr_p": pl.Float64,
        "fdr_sig": pl.Boolean,
        "naive_t": pl.Float64,
    },
).sort(pl.col("ic_mean").cast(pl.Float64, strict=False).abs(), descending=True)

# 未校正 p 值必须从未校正 t 统计量重新计算：估计器返回的是 Newey-West p 值和两个 t 统计量，因此下方比较中的朴素基线在此推导，而非直接读取。
naive_p_values = [
    float(2 * student_t.sf(abs(ic_results[f]["naive_t_stat"]), df=ic_results[f]["n_periods"] - 1))
    for f in feature_names
]
n_searched = len(feature_names)
expected_false_positives = FDR_ALPHA * n_searched

n_significant_naive = sum(1 for p in naive_p_values if p < FDR_ALPHA)
n_significant_hac = sum(1 for p in p_values if p < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])


def inflation(naive_count: int, adjusted_count: int) -> str:
    """未校正计数相对于校正后计数的高估程度。

    若校正后拒绝数为零，则该比率未定义：将零分母替换为 1 会报告一个并不存在的有限比率，读者也无法区分这是替换值还是实际测量值。
    """
    if adjusted_count == 0:
        return "undefined (the adjustment rejected nothing)"
    return f"{naive_count / adjusted_count:.2f}x"


median_hac_se = float(np.median([ic_results[f]["hac_se"] for f in feature_names] or [float("nan")]))
largest_abs_ic = max((abs(ic_results[f]["mean_ic"]) for f in feature_names), default=float("nan"))

print(f"Searched set: {n_searched} features with a computable IC on {label_col}.")
print(
    f"Testing that many at {FDR_ALPHA:.0%} would produce "
    f"{expected_false_positives:.1f} apparent discoveries with nothing behind them."
)
print(f"  Significant treating sessions as independent: {n_significant_naive}")
print(f"  Significant after Newey-West:                 {n_significant_hac}")
print(f"  Significant after Benjamini-Hochberg:         {n_significant_fdr}")
print(
    f"The independent count overstates the Newey-West one by "
    f"{inflation(n_significant_naive, n_significant_hac)}, and the "
    f"Benjamini-Hochberg one by {inflation(n_significant_naive, n_significant_fdr)}."
)
print(f"\nLargest absolute mean IC in the set: {largest_abs_ic:.4f}")
print(
    f"Median Newey-West standard error of a mean IC: {median_hac_se:.4f}. The "
    f"effect-size floor the second promotion arm uses, {IC_THRESHOLD}, is read against "
    f"that: it sits below the typical standard error, so clearing it is a weaker "
    f"requirement than being distinguishable from zero."
)

# %% [markdown] tags=["results"]
# **两项校正分别带来什么影响**。将每个交易时段视作独立观测时，有少数特征看起来显著。计入五时段标签的重叠后，只剩一个；若某特征的相关性仅由一段时段支撑，它背后的有效独立观测会远少于时段总数。再对整个搜索集进行错误发现校正后，最后一个也被剔除，因此没有特征通过校正。
#
# 上方区间图逐个特征展示同一结果，也说明为何画出三种界限而非一种。短期限结构斜率是唯一一个 Newey-West 区间仍排除零的候选项；但它的区块自助法界限既不依赖方差公式，也不假设分布，却仍覆盖零。两项校正对同一平均值得出不同结论，说明读者应将其视为未定，而非发现。
#
# 面板中绝对值最大的平均信息系数已在上方打印；即便它的 Newey-West 区间也包含零。这就是针对周度股票收益作单变量筛选时应如实得出的结论，也说明第 6 节探索组使用的效应量下限只是效应量门槛，不是效应存在的证据。

# %% [markdown]
# <a id="which-features-rank-highest-and-what-the-adjustment-does-to-them"></a>
#
# ### 哪些特征排名最高，以及校正如何影响它们
#
# 左图按平均信息系数绝对值对领先特征排序，并按是否通过错误发现校正着色。右图对搜索集中的每个特征绘制 Newey-West t 统计量与未校正 t 统计量。位于虚线对角线上的点表示该特征各时段提供了独立信息；偏离对角线并向零靠近的点，表示表面显著性来自相邻五时段收益的重叠，而非相关系数大小。特征名称较多，因此柱条横向绘制；若纵轴旋转标签将无法辨读。

# %%
RANKED_FEATURES = 25
top = eval_summary.head(min(RANKED_FEATURES, len(eval_summary))).reverse()

fig = make_subplots(
    rows=1,
    cols=2,
    column_widths=[0.52, 0.48],
    subplot_titles=[
        "Mean IC of the leading features",
        "Newey-West against unadjusted t-statistics",
    ],
    horizontal_spacing=0.2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = top.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Bar(
            x=arm["ic_mean"].to_list(),
            y=arm["feature"].to_list(),
            orientation="h",
            marker_color=color,
            name=name,
        ),
        row=1,
        col=1,
    )
_ = fig.add_vline(
    x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
)

max_t = (
    max(
        eval_summary["naive_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
        eval_summary["hac_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
    )
    * 1.1
)
_ = fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line={"dash": "dash", "color": COLORS["neutral"], "width": 1},
        showlegend=False,
    ),
    row=1,
    col=2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = eval_summary.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Scatter(
            x=arm["naive_t"].to_list(),
            y=arm["hac_t"].to_list(),
            mode="markers",
            marker={"color": color, "size": 8, "opacity": 0.85},
            text=arm["feature"].to_list(),
            name=name,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_layout(
    title="Overlapping five-session returns pull the t-statistics toward zero",
    height=620,
    width=1150,
    margin={"l": 210},
    legend={"orientation": "h", "y": -0.14},
)
# 图中两条迹线按结果拆分排序，因此必须重新指定 y 轴类别顺序；否则类别会按迹线顺序排列，面板本应展示的排名就会丢失。
fig.update_yaxes(categoryorder="array", categoryarray=top["feature"].to_list(), row=1, col=1)
fig.update_xaxes(title_text="Mean cross-sectional Spearman IC", row=1, col=1)
fig.update_xaxes(title_text="Unadjusted t", row=1, col=2)
fig.update_yaxes(title_text="Newey-West t", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels. On the left, horizontal bars of mean information coefficient for the leading "
    "features, ordered by absolute size, spanning about minus 0.014 to plus 0.011; the momentum "
    "horizons and the realized volatility columns run negative and the near-term term slope, "
    "skip-month momentum and the skew ratio run positive. Every bar is drawn in the colour the "
    "chart uses for a feature that did not clear the false-discovery adjustment. On the right, "
    "the Newey-West t-statistic against its unadjusted twin for every feature in the searched "
    "set, with a dashed diagonal for equality. The points follow the diagonal in direction and "
    "lie inside it almost everywhere, and the contraction is largest where the unadjusted "
    "statistic is largest: an unadjusted t of about minus 2.7 maps to about minus 1.6, and one "
    "of about plus 3.5 to about plus 2.2. Four of the thirty-six move the other way, every one "
    "of them with a small unadjusted t, and only one is far enough from the diagonal to see - a "
    "point near plus 0.8 that rises to about plus 1.1.",
)

# %% [markdown]
# <a id="4-is-the-relationship-the-shape-a-ranking-can-use"></a>
#
# ## 4. 这种关系是否呈现排序可用的形态？
#
# 相关性说明平均排序正确，但不说明关系平滑。本案例研究构建的策略通过排序并持有两端股票，因此需要平均收益从最低组到最高组稳步变化，而非由某个极端组贡献全部结果、中间组保持平坦。此处的**单调性**是分位组位置与平均收益之间的秩相关：组别完全按顺序排列时为 1，组序没有信息时为 0，顺序完全相反时为负值。
#
# **分组在每个交易时段内部进行，不对合并样本分组**。每个交易时段都将当时有报价的股票按特征排序，分成五个等大组。若采用另一种方式——在整个开发窗口内使用同一组切分点——当整个市场隐含波动率都偏高时，该时段的所有股票都会被分到最高组。这样，收益剖面就会混合“相对于今日同业较高”和“处于高波动时期”两种含义，而旁边的相关性纯粹是时段内横截面的。两个诊断便会回答不同问题，却看似相互印证。
#
# **平均计算两次，而且顺序很重要**。先在一个交易时段内对组中股票求平均，再跨时段平均，因此一个有 400 只股票报价的时段与只有 40 只报价的时段权重完全相同。若一次性对组内所有“股票—时段”求平均，剖面就会按横截面宽度加权；这既不符合每时段再平衡组合的收益，也不同于旁边相关性所衡量的内容。此处每个时段的权重与相关性计算中相同，因此两者描述的是同一组时段。

# %%
top_features_for_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))[
    "feature"
].to_list()[:15]
if not top_features_for_shape:
    top_features_for_shape = eval_summary.head(10)["feature"].to_list()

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
    if profile is None or profile.periods_used < MIN_SESSIONS_FOR_INFERENCE:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

print(f"Quantile profile built for {len(quantile_spreads)} features.")

# %%
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    n_rows_fig = (n_show + 2) // 3
    fig = make_subplots(
        rows=n_rows_fig,
        cols=3,
        subplot_titles=feats_to_show,
        vertical_spacing=0.22,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, 3)
        q_means = quantile_spreads[feat]["q_means"]
        _ = fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=COLORS["blue"],
                showlegend=False,
                text=[f"{m:.4f}" for m in q_means],
                textposition="outside",
            ),
            row=r + 1,
            col=c + 1,
        )
    fig.update_layout(
        title="Momentum descends, the term slope ascends, the rest are flat past Q1",
        height=270 * n_rows_fig + 90,
        width=980,
    )
    fig.update_yaxes(title_text="Mean forward return", col=1)
    show_plotly_with_alt(
        fig,
        "Six small bar charts, one per feature, each showing the mean forward return of five "
        "quantile groups formed within each session. The three momentum panels descend from Q1 "
        "to Q5, `mom_5d` most cleanly from about 0.0035 to 0.0010 and the two 21-day panels with "
        "a small rise at Q4 before dropping to about 0.0012 at Q5. `term_slope_near_atm` runs the "
        "other way, rising from about 0.0017 at Q1 to about 0.0031 at Q5. `rv_63` and `gk_vol_21` "
        "have their highest group at Q1, about 0.0026 and 0.0025, and the remaining four groups "
        "sit within about 0.0003 of each other with no order among them.",
    )
    print("Top group minus bottom group, and how ordered the five groups are:")
    for feat in feats_to_show:
        print(
            f"  {feat:28s} spread={quantile_spreads[feat]['spread']:+.5f}"
            f"  monotonicity={monotonicity_scores[feat]:+.2f}"
        )

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选项重复表达了相同证据？
#
# 从一条期权曲面和一条价格序列构建的数十个特征，并不代表数十份独立证据。若两列秩相关足够高，它们只是用不同名称承载同一排序：同时计入两者会夸大搜索范围；线性模型同时获得两者时也无法区分各自贡献。本节识别这些特征对、将它们分组，并从每组中选出一个代表。代表某组不等于晋级——它仍须在下方分流中独立获得决策；此处也不会从模型训练所用矩阵中删除任何列。
#
# **按构造，有一个特征族与其他特征族存在冗余；阅读图表前应先了解是哪一族**。登记表声明了八个排序列，每列都是某个水平列在决策日期内的百分位。百分位是其来源列在该日期内的单调变换，因此任一时段上两列对股票的排序完全相同，秩相关恰为 1。矩阵仍保留两列，因为输入水平值和输入百分位的模型行为不同；但只观察排序的筛选无法区分二者，也不应将其计作独立证据。
#
# **相关性先在每个交易时段内计算，再跨时段求平均**，与上方信息系数和分位组剖面的构造相同。若把每个“股票—时段”合并后计算一个总相关性，就会回答另一个问题：只要两个特征在高波动月份都上升，就会在合并样本中一起变动，无论它们在任一给定日期是否按相同顺序为股票排序；而本筛选依据的是当日的排序。
#
# 计算相关性前，每列都会在当日有报价的股票间排序，因此衡量的是两个排序有多一致，而非两个水平值如何共同变动。若一对特征的报价股票不完全相同——本筛选允许覆盖率低至下限——就分别在各自有数据的股票中排序，再在两列共有的股票上计算相关性。
#
# 计算只使用部分开发时段，而非全部开发时段；这足以为特征对排序，也便于读者重新运行。

# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]

session_matrices = []
for dt in sample_dates:
    cross_section = eval_panel.filter(pl.col(DATE_COL) == dt).select(cs_features)
    if cross_section.height < MIN_CROSS_SECTION:
        continue
    ranked = cross_section.with_columns(pl.col(c).rank().alias(c) for c in cs_features)
    masked = np.ma.masked_invalid(ranked.to_numpy().astype(float))
    session_matrices.append(np.ma.corrcoef(masked, rowvar=False).filled(np.nan))

corr_matrix = np.nanmean(np.stack(session_matrices), axis=0)

high_corr_pairs = []
for i in range(len(cs_features)):
    for j in range(i + 1, len(cs_features)):
        rho = corr_matrix[i, j]
        if np.isfinite(rho) and abs(rho) > REDUNDANCY_CUT:
            high_corr_pairs.append((cs_features[i], cs_features[j], float(rho)))

print(f"Averaged over {len(session_matrices)} sampled sessions of {len(sample_dates)}.")
print(
    f"Pairs whose mean within-session |rank correlation| exceeds {REDUNDANCY_CUT}: "
    f"{len(high_corr_pairs)}"
)

# %% [markdown]
# <a id="one-feature-stands-for-each-group"></a>
#
# ### 每组选择一个特征作为代表
#
# 冗余具有传递性：若 A 与 B 重复、B 与 C 重复，即使 A 与 C 没有直接超过截断线，三者仍属于同一组。因此先将特征对连接为连通组，再按第 8 章规定的去重标准为每组选出一个成员：先选择各折间位数信息系数最大的特征，再在这些特征中选择折间差异最小者。顺序很重要：先看效应量，因为稳定地不携带信息的特征，不值得替代不太稳定但确实携带信息的特征。
#
# 若某特征没有折统计量，就无法按此标准比较；它会在组内排最后，而不会被删除。

# %%
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())
group_of = {feature: feature for feature in evaluable_features}


def group_root(feature: str) -> str:
    """某特征当前所属连通组的标签。"""
    while group_of[feature] != feature:
        group_of[feature] = group_of[group_of[feature]]
        feature = group_of[feature]
    return feature


def selection_key(feature: str) -> tuple[float, float]:
    """组内排序：先取折间中位 IC 最大者，再取折间差异最小者。"""
    stats = fold_stats.get(feature)
    if not stats:
        return (-1.0, 0.0)
    return (abs(stats["median_fold_ic"]), -float(np.std(stats["fold_ics"], ddof=0)))


for left, right, _ in high_corr_pairs:
    left_root, right_root = group_root(left), group_root(right)
    if left_root != right_root:
        group_of[left_root] = right_root

groups = {}
for feature in evaluable_features:
    groups.setdefault(group_root(feature), []).append(feature)

represented_by = {}
for members in groups.values():
    chosen = max(members, key=selection_key)
    for member in members:
        represented_by[member] = chosen

redundant_groups = {name: members for name, members in groups.items() if len(members) > 1}
print(
    f"The {len(evaluable_features)} screened features reduce to {len(groups)} distinct "
    f"orderings, of which {len(redundant_groups)} hold more than one feature."
)

representative_rows = []
for members in redundant_groups.values():
    chosen = represented_by[members[0]]
    stats = fold_stats.get(chosen, {})
    representative_rows.append(
        {
            "stands for": chosen,
            "members": len(members),
            "median fold IC": round(stats.get("median_fold_ic", float("nan")), 4),
            "spread across folds": round(float(np.std(stats.get("fold_ics", [0.0]), ddof=0)), 4),
            "dropped for it": ", ".join(sorted(m for m in members if m != chosen)),
        }
    )

representatives = (
    pl.DataFrame(representative_rows).sort("members", descending=True)
    if representative_rows
    else pl.DataFrame(schema={"stands for": pl.String, "members": pl.Int64})
)
representatives

# %% [markdown]
# <a id="the-strongest-redundant-pairs"></a>
#
# ### 最强冗余特征对
#
# 图中列出排序后的特征对，而非完整矩阵：问题在于哪些候选项重复录入了同一证据；特征数量如此之多，若用热图，读者将无法辨认刻度标签。每根柱都标出成对成员及其所属特征族，并用星号标记代表该组的成员。这样可区分同一特征族内的特征对和跨特征族的特征对；逐族选择会漏掉后一类。

# %%
RANKED_PAIRS = 20
if high_corr_pairs:
    ranked = sorted(high_corr_pairs, key=lambda pair: abs(pair[2]), reverse=True)[:RANKED_PAIRS]

    def pair_member(name: str) -> str:
        """写出成员及其所属特征族；若它代表该组，则加星号标记。"""
        star = "*" if represented_by.get(name) == name else ""
        return f"{name}{star} ({families.get(name, 'unassigned')})"

    pair_labels = [f"{pair_member(left)}  <->  {pair_member(right)}" for left, right, _ in ranked]
    pair_values = [value for _, _, value in ranked]
    cross_family = sum(families.get(left) != families.get(right) for left, right, _ in ranked)
    fig = go.Figure(
        go.Bar(
            x=list(reversed(pair_values)),
            y=list(reversed(pair_labels)),
            orientation="h",
            marker_color=[
                COLORS["blue"] if value > 0 else COLORS["copper"] for value in reversed(pair_values)
            ],
            text=[f"{value:+.2f}" for value in reversed(pair_values)],
            textposition="inside",
        )
    )
    fig.update_layout(
        title="Within a session, each ranked column carries its source column's ordering",
        xaxis_title=(
            "Mean within-session Spearman rank correlation; "
            "* marks the feature standing for its group"
        ),
        height=640,
        width=1150,
        margin={"l": 480},
        showlegend=False,
    )
    show_plotly_with_alt(
        fig,
        "Twenty horizontal bars, one per redundant pair, on an axis of mean within-session rank "
        "correlation running from zero to one. Each is labelled with both members and the family "
        "each belongs to, and an asterisk marks the member standing for its group. The eight "
        "strongest all sit at exactly plus 1.00 and every one of them pairs a level column with "
        "the cross-sectional rank taken from it. Below them the correlations fall slowly through "
        "0.96, 0.95 and 0.94 - implied volatility maturities against each other, and the "
        "63-session return against its risk-adjusted twin - and the last four sit at 0.86 and "
        "0.84, all involving the 7-day implied volatility. Every bar is positive.",
    )
    print(f"Of the {len(ranked)} strongest pairs, {cross_family} span two families")

# %% [markdown]
# <a id="how-the-families-compare"></a>
#
# ### 各特征族之间的比较
#
# 登记表按候选项的构建来源和目标信息将其分组，因此接下来要问的是：哪些组表现优于其他组？柱表示各特征族内平均信息系数绝对值的平均数，并在柱上标出计算该平均值所用的特征数——仅一个特征的平均值不能作为整个特征族的证据。

# %%
family_rows = []
for fam in sorted(set(families.values())):
    ics = [
        ic_results[f]["mean_ic"]
        for f in ic_results
        if families.get(f) == fam and ic_results[f]["mean_ic"] is not None
    ]
    if not ics:
        continue
    family_rows.append(
        {
            "family": fam,
            "n": len(ics),
            "avg_abs_ic": float(np.mean([abs(ic) for ic in ics])),
            "n_fdr_sig": sum(1 for f in ic_results if families.get(f) == fam and f in fdr_sig_set),
        }
    )
if family_rows:
    fam_df = pl.DataFrame(family_rows).sort("avg_abs_ic")
    fig = go.Figure(
        go.Bar(
            x=fam_df["avg_abs_ic"].to_list(),
            y=fam_df["family"].to_list(),
            orientation="h",
            marker_color=COLORS["blue"],
            text=[f"{n} feature{'s' if n != 1 else ''}" for n in fam_df["n"].to_list()],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Three families tie at the top and the rest fall away by a factor of six",
        xaxis_title="Mean absolute information coefficient within the family",
        height=420,
        width=1050,
        margin={"l": 230, "r": 180},
        showlegend=False,
    )
    show_plotly_with_alt(
        fig,
        "Nine horizontal bars, one per feature family, of mean absolute information coefficient "
        "within the family, each labelled with how many features stand behind the average. "
        "Realized volatility, implied volatility level and equity momentum are the top three and "
        "are within about 0.0002 of each other near 0.0089, on five, four and seven features. "
        "Skew and term structure and the cross-sectional ranks follow at about 0.0060 and 0.0052. "
        "Implied volatility dynamics and conditional volatility sit near 0.0037 and 0.0034, both "
        "on three features. Surface quality and the variance risk premium are lowest at about "
        "0.0019 and 0.0014, and each rests on a single feature.",
    )

# %% [markdown]
# <a id="6-one-decision-per-feature"></a>
#
# ## 6. 每个特征作出一项决策
#
# 采用书中表 7.2 的规则。每个特征获得三个标签之一，并在旁边记录其证据，使读者可以复核决策，而非只能相信结论。
#
# | 决策 | 标准 | 路径 |
# |----------|----------|-----|
# | **PROCEED** | 通过错误发现校正 | confirmation |
# | **PROCEED** | 两折均与特征自身符号一致，且平均信息系数绝对值达到效应量下限 | exploration |
# | **STOP** | 第 1 节的覆盖率或陈旧率筛选未通过 | - |
# | **REVISE** | 其他所有情况，包括在股票间为常量的列 | - |
#
# **两条路径的区别是读者必须一并记住的内容**。第一条是确认性路径：特征通过了针对整个声明搜索集所作的校正。第二条按书中 §7.4 属于探索性路径——依据折间一致性和效应量晋级，而非依据显著性；这样短历史的筛选结果不至于为空，但经此晋级的特征并未得到确认。由于规则是逻辑“或”，晋级数量可能超过通过校正的数量。台账的 `note` 列记录触发了哪条路径；不看该列就会把两种不同主张当成一种。
#
# `monotonicity` 作为证据写入台账，不参与规则判断。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat in date_level_features:
        triage[feat] = ("REVISE", "date_level_feature")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_set
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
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
        "source": "temporal" if feat in temporal_cols else "financial",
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

triage_ledger = pl.DataFrame(ledger_rows).sort(["decision", "feature"])
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
print(f"Triage ledger written to {display_path(EVAL_DIR / 'triage_ledger.parquet')}")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
print(
    f"Per-session information coefficients written to "
    f"{display_path(EVAL_DIR / 'ic_timeseries.parquet')} ({len(ic_ts_all):,} rows)"
)

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

print(
    f"PROCEED {len(proceed_features)}, REVISE {len(revise_features)}, "
    f"STOP {len(stop_features)}, out of {len(all_feature_cols)} candidates."
)
triage_ledger.group_by(["decision", "note"]).len().sort("len", descending=True)

# %% [markdown]
# <a id="what-the-search-kept-stage-by-stage"></a>
#
# ### 搜索结果在各阶段的保留情况
#
# 图中展示搜索集、逐阶段通过的候选项，以及晋级规则两条路径各自的贡献。使用图表而非只打印数字，是因为读者要比较相邻柱之间的数量下降；将两条路径分开展示，才能看出逻辑“或”规则是否确实按预期发挥作用。

# %%
arm_counts = {
    note: len([f for f, (d, n) in triage.items() if d == "PROCEED" and n == note])
    for note in ("fdr_significant", "stable_and_above_threshold")
}
funnel_stages = [
    ("Candidates in the register", len(all_feature_cols), COLORS["blue"]),
    ("Cleared coverage and staleness", n_pass, COLORS["blue"]),
    ("Rankable, so scored across sessions", n_searched, COLORS["blue"]),
    ("Cleared the false-discovery adjustment", n_significant_fdr, COLORS["blue"]),
    ("Promoted on the confirmation arm", arm_counts["fdr_significant"], COLORS["copper"]),
    (
        "Promoted on the exploration arm",
        arm_counts["stable_and_above_threshold"],
        COLORS["copper"],
    ),
]
fig = go.Figure(
    go.Bar(
        x=[count for _, count, _ in funnel_stages],
        y=[stage for stage, _, _ in funnel_stages],
        orientation="h",
        marker_color=[color for _, _, color in funnel_stages],
        text=[str(count) for _, count, _ in funnel_stages],
        textposition="outside",
    )
)
fig.update_layout(
    title="Every promotion here comes from the exploration arm, not the adjustment",
    xaxis_title="Features",
    height=460,
    width=1000,
    margin={"l": 260, "r": 80},
    showlegend=False,
)
fig.update_yaxes(autorange="reversed")
show_plotly_with_alt(
    fig,
    "Six horizontal bars reading down as a funnel, each labelled with its count. The register "
    "carries 48 candidates; 36 clear coverage and staleness; the same 36 are rankable and are "
    "scored across sessions; none clears the false-discovery adjustment, so that bar and the "
    "confirmation-arm bar below it are both zero and have no visible length. The last bar, in "
    "the second colour, is the exploration arm at 13. Every promotion in the notebook is in that "
    "final bar.",
)
print("Promoted features, with the arm that promoted each:")
for f in proceed_features:
    print(
        f"  {f:28s} IC={ic_results[f]['mean_ic']:+.4f}"
        f"  Newey-West t={ic_results[f]['t_stat']:+.2f}"
        f"  [{families[f]}, {triage[f][1]}]"
    )

# %% [markdown] tags=["results"]
# **本次筛选作出了什么决策，以及依据是什么**。上方计数就是本 notebook 的全部输出：每个特征一项决策，`note` 列记录触发了哪条路径。本面板没有特征通过确认性路径；这反映的是所研究的问题，而非筛选缺陷——隐含波动率预测股票会有多大波动，却不预测涨跌方向，因此没有充分先验理由认为其水平本身能为下周收益排序。探索性路径则将符号在折间一致、且效应量不可忽略的特征留给第 11 章多变量模型；台账会标明哪些特征经此路径晋级。
#
# **PROCEED 意味着“尚未排除”**。此处所有晋级项都来自探索性路径；只有两个折时，该路径只要求两个窗口方向相同，而一次两面随机投掷就有一半概率满足。它筛除由单一行情产生的关联，仅此而已。若不看 `note` 列就阅读晋级名单，会把两种截然不同的主张混为一谈。
#
# 本 notebook 不对整个案例研究下结论。单变量筛选是必要条件，但并非充分条件；这些特征是否可交易，要由后续阶段的回测决定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="the-method"></a>
#
# ### 方法
#
# 1. **先留出测试期，并考虑标签结果延伸到哪里**。当标签向前观察时，仅删除日期落在留出集内的时段并不够：最后几个开发决策的结果会在边界另一侧才确定，因此这些决策也必须删除。间隔宽度等于标签预测期，并按数据所用的交易日历计数。
# 2. **先筛查特征定义，再检验关联**。无论特征是否有预测能力，覆盖率和陈旧率都是其固有属性；一列若大多重复自身，可能产生完全由前向填充造成的相关性。
# 3. **先声明搜索集，再看 p 值**。显著性主张只有结合检验数量才有解释意义；检验数量由上游生成规则固定，而非由哪些结果看起来有希望来决定。
# 4. **计入重叠**。对于前向收益标签，相邻观测共享大部分交易日；假设它们不重叠的标准误会过小。并列展示同一平均值的三种区间估计，可以让读者直接看到校正幅度，而不只是听到说明。
# 5. **如实报告较弱结果**。只会找到信号的筛选不是筛选。单变量结果无法解决的问题——这些特征组合后是否有贡献——应明确列为开放问题，而非假定答案为是或否。
#
# <a id="what-this-screen-does-not-establish"></a>
#
# ### 本次筛选无法证明什么
#
# - 折间稳定性只在验证窗口上测量；由于滚动前推方案会将较早时段用于训练，这些窗口覆盖开发期的较晚部分，而非全部开发期。第 2 节的平均值覆盖时段更多，二者不应被期待完全一致。
# - 三个条件波动率列只在这些验证窗口内有定义，因此只在该窗口上筛选，而非在整个面板上筛选。它们的覆盖率不能与金融特征列直接比较；多重检验校正所处理的候选集成员也并非都基于相同时间跨度。
# - 探索性路径仅有两个折。它要求两个验证窗口的特征符号一致，这是符号一致性指标所能提供的最弱证据。
# - 这里只筛选主标签。本案例研究还提供十时段前向收益、风险调整后的五时段收益和两个方向标签，但这些标签都未在此处评估，因此没有测量关联随预测期延长而如何衰减。
# - 单变量筛选是必要条件，但并非充分条件。这里不声称特征可交易。
#
# **下一步**：`06_linear.py` 将在整个特征矩阵上拟合正则化线性模型——Ridge、Lasso 和 Elastic Net——并生成第 16 章回测所用的滚动前推预测。这是首次检验单独较弱的候选特征能否组合成可用信号；该阶段不会重新应用此处记录的决策。
