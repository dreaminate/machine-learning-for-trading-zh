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
# <a id="sp-500-options-feature-evaluation"></a>
#
# # 标普 500 期权：特征评估
#
# 本案例研究构建的策略会在到期前约一个月卖出*跨式组合*——同一标的、相同到期日的一份平值看涨期权和一份平值看跌期权——并持有该头寸直至期权到期。`03_financial_features` 和 `04_model_based_features` 共同构建了一组候选特征：这些量描述了头寸开仓当日已知的标的信息。本 notebook 分别考察每个候选特征，只问一个问题：在策略会交易的日期，该特征对可用标的的排序，是否与这些标的的跨式组合后来实际取得的收益排序一致？
#
# 每次只考察一个候选特征，是筛选而非决策。它看不到只有与其他特征结合时才携带信息的量，也无法说明支付期权交易成本后策略是否还能获利。后续建模 notebook 会处理前一个问题，第 16 至 18 章会处理后一个问题。
#
# **读取内容**：`features/financial.parquet`、`features/model_based.parquet`，以及 `labels/` 下的标签文件。
#
# **写入内容**：`evaluation/triage_ledger.parquet`，每个候选特征一行，记录此处收集的证据及这些证据对应的处置决定，供第 20 章跨案例研究 notebook 读取；以及 `evaluation/ic_timeseries.parquet`，即第 2 节绘制的逐日一致性序列。建模 notebook 不读取这两个文件，而是使用完整特征面板。
#
# **学习目标**
#
# - 衡量某个量对当日可用资产的排序，与这些资产后来实际收益的排序有多一致，并计算一段时期内的一致性均值。
# - 扩大该均值的不确定性范围，以考虑连续多日开仓的头寸在时间上重叠、其结果并非相互独立的情况。
# - 提高单项结果必须达到的门槛，以考虑同时对所有候选特征提出同一问题。
# - 检查某种关联是否在进行测量的两个时期都成立，还是只来自其中一个时期。
# - 为每个候选特征记录其证据所支持的处置决定及背后证据，写入供后续章节读取的文件。
#
# **书中参考**：第 7 章第 7.3 节（单变量特征—标签评估）和第 7.4 节（搜索核算与多重检验）；搜索控制的补充参考为第 8 章第 8.6 节（组合特征与控制搜索）。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb)。

# %%
"""特征评估——标普 500 期权。

综合评估第 8 章的财务特征和第 9 章的时序特征与前瞻收益标签之间的关系。生成诊断性初筛台账。
"""

from datetime import date, datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots

from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from utils import style
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.style import (  # 导入时，COLORS 会在 ml4t 中注册 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 正式运行默认值（测试时由 Papermill 覆盖）
# 0 表示所有股票代码。
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="the-one-month-holding-period-read-from-the-configuration"></a>
#
# ### 从配置中读取的一个月持有期
#
# 跨式组合在到期前约一个月卖出并持有至到期，因此今天开仓和明天开仓的头寸，在其几乎整个生命周期内都会同时存在。本 notebook 中有三项都必须跨越恰好一个持有期：平滑逐日一致性序列所用的窗口、不确定性计算要考虑的滞后数，以及第二项度量使用的期限。三者都依据 `config/setup.yaml` 声明的同一个数值计数，因此改变策略持有期时，它们会一并变化。

# %%
CASE_STUDY_ID = "sp500_options"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

_setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
HOLD_SESSIONS = int(_setup["features"]["hold_sessions"])
IC_ROLLING_WINDOW = HOLD_SESSIONS

# %% [markdown]
# <a id="the-five-thresholds-this-notebook-screens-on"></a>
#
# ### 本 notebook 用于筛选的五项阈值
#
# 这些阈值都不是从数据中估计出来的。每一项都是关于本 notebook 愿意将什么结果交给建模章节的判断。它们在此明确列出，而不是写死在使用它们的比较代码中，读者可以修改阈值后重新运行。
#
# | 设置项 | 判定内容 |
# |---|---|
# | `COVERAGE_MIN` | 候选特征只有在面板至少这么大比例的行上有数值时才会保留。低于该比例时，筛选度量来自一部分本 notebook 尚未刻画的标的和日期。 |
# | `STALENESS_MAX` | 若候选特征在超过该比例的行上重复前一日的数值，就会被剔除。无论它与什么相关，很少变化的量都无法在相邻两次交易之间重新排列标的。 |
# | `FDR_ALPHA` | 一次性检验所有候选特征后，本 notebook 对被判定为显著的候选特征中可能误判比例的容忍度。 |
# | `SIGN_CONSISTENCY_MIN` | 采用第二条晋级路径时，候选特征必须在至少这么大比例的验证时期内指向同一方向。 |
# | `IC_THRESHOLD` | 采用该路径时，一致性方向相同的候选特征还必须达到的关联强度。阈值按筛选所能分辨的精度设置，而非按策略所需强度设置：在如此长度的两期面板上，小于该阈值的一致性无法与零区分。 |
#
# `REDUNDANCY_CUT` 不是筛选阈值——不会因此剔除任何特征。超过该水平时，第 5 节会将一对候选特征判为重复表达同一证据。

# %%
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
IC_THRESHOLD = 0.01
REDUNDANCY_CUT = 0.70

# financial.parquet 中用于头寸定价的列属于策略输入，而非候选特征。
META_COLS = {
    "timestamp",
    "symbol",
    "instrument_id",
    "underlying_price",
    "instr_mid",
    "instr_bid",
    "instr_ask",
}

# %% [markdown]
# <a id="0-the-panel-and-the-period-it-may-be-measured-over"></a>
#
# ## 0. 面板及其可用于度量的时期
#
# 其中两个候选特征是模型输出，而非对价格做算术变换的结果：`04_model_based_features` 为每个标的拟合 GARCH 和随机波动率模型，并写出各模型对该标的波动率的估计。若模型拟合所用的历史包含正在评分的日期，它就已经见过答案。因此，该 notebook 按**重拟合计划**估计参数：先经过预热期，再用截至该时点的全部数据拟合，供随后一个月使用、不用于更早日期，然后再次重拟合。因此，无论训练日还是验证日，每个数值都由在该日期之前停止取数的参数生成；文件按每个标的和日期保存一行，而不是每个标的、日期和折保存一行。
#
# 本节保留落在任一折**验证期**内的日期。验证期与该折训练窗口之间留有足够长的间隔，确保验证期开始时训练结果都已结算。此处选择的是日期，而非估计器：估计器只有一个。
#
# 样本最后一年是**留出期**：这段数据会被完整保留、不用于研究选择，使数章之后的评估基于研究过程中没有任何选择针对过的价格。`config/setup.yaml` 声明留出期的起始位置。此处任何计算都不得读取这段数据——无论是相关性、分位数分布还是筛选。由于在留出期开始前卖出的跨式组合，其结果直到到期才可知，因此边界必须应用于头寸平仓日，而非开仓日。


# %% [markdown]
# <a id="putting-fold-boundaries-and-panel-dates-on-the-same-schema"></a>
#
# ### 将折边界和面板日期统一为同一模式
#
# 切分库以时间戳报告边界，而面板使用日日期。此处统一转换一次，可使下方所有比较采用同一模式。


# %%
def _as_date(value: date | datetime) -> date:
    """将 pandas 和 Python 边界值标准化为日期。"""
    return value.date() if hasattr(value, "date") else value


# %% [markdown]
# 一行只由日期和股票代码标识。过去还包含折，因为 `04_model_based_features` 会为每折拟合一个估计器，折标明了数值由哪个估计器生成；现在它按重拟合计划拟合，因此无论哪个折读取，同一日期和股票代码都只有一个数值。键缺失或重复会使这一点变得不明确，因此在任何数值进入面板前就执行检查，而非事后检查。


# %%
def _validate_temporal_keys(temporal: pl.DataFrame) -> None:
    """拒绝不完整或有歧义的时序键，并拒绝重新出现的折列。"""
    required = {"timestamp", "symbol"}
    missing = required.difference(temporal.columns)
    if missing:
        raise ValueError(f"Temporal artifact is missing required columns: {sorted(missing)}")

    if "fold" in temporal.columns:
        raise ValueError(
            "Temporal artifact carries a `fold` column. It is written on a refit schedule, so "
            "a date and symbol have one value; a fold column means it was produced by the "
            "per-fold design, under which a training row's parameters had read its own future."
        )

    null_keys = temporal.select(
        pl.any_horizontal([pl.col(key).is_null() for key in sorted(required)]).sum()
    ).item()
    if null_keys:
        raise ValueError(f"Temporal artifact has {null_keys} rows with null alignment keys")

    duplicate_keys = (
        temporal.group_by(["timestamp", "symbol"]).len().filter(pl.col("len") > 1).height
    )
    if duplicate_keys:
        raise ValueError(f"Temporal artifact has {duplicate_keys} duplicate date-symbol keys")


# %% [markdown]
# 保留落在任一折验证期内的行。现在无需排除错误的估计器：`04_model_based_features` 为每个日期和股票代码生成一个数值，使用截至该日期之前的交易时段拟合参数，因此任何折对验证日期评分时，该数值都属于样本外。
#
# 旧版本在此必须排除、而现在不再需要排除的，是使用截至留出期之前的全部数据拟合的那轮估计——它见过每个验证日期，因此其数值属于样本内。重拟合计划不再包含那一轮。
#
# 仍需保留的检查不是结构性检查：某折在自身验证期内没有任何行，这意味着制品是基于不同的折配置构建的。


# %%
def build_validation_temporal_panel(
    temporal: pl.DataFrame,
    cv_folds: list[dict],
) -> pl.DataFrame:
    """为每条验证行准确选取其样本外时序估计。"""
    _validate_temporal_keys(temporal)

    windows = []
    for split in cv_folds:
        fold_id = int(split["fold"])
        train_end = _as_date(split["train_end"])
        val_start = _as_date(split["val_start"])
        val_end = _as_date(split["val_end"])
        if train_end >= val_start:
            raise ValueError(f"Fold {fold_id} training ends inside its validation window")

        if temporal.filter(
            pl.col("timestamp").is_between(val_start, val_end, closed="both")
        ).is_empty():
            raise ValueError(
                f"Temporal artifact has no validation rows for fold {fold_id} "
                f"({val_start} through {val_end})"
            )
        windows.append((val_start, val_end))

    # 这里取并集，而非拼接。两个折的验证窗口可能重叠；在逐折制品中，重叠部分会为同一日期和股票代码生成两行，每折一行，因此此函数过去会检查键是否被多次分配。现在每个键只有一个数值，所以重叠日期只评分一次。
    return temporal.filter(
        pl.any_horizontal(
            [pl.col("timestamp").is_between(start, end, closed="both") for start, end in windows]
        )
    )


# %% [markdown]
# 多数案例研究会在开仓后固定天数平仓，因此结果可知日等于交易日加上一个常数。本案例持有头寸至到期；某日选中的跨式组合，其到期日是在一个月左右的已挂牌期限中最接近的，因此间隔可能比一个月少几天或多几天。标签文件逐行以 `dte_calendar` 记录该间隔，将其加到交易日上即可得到每个单独结果的可知日。留出期边界就应用于该日期。


# %%
def keep_outcomes_resolved_before_holdout(
    labels: pl.DataFrame, holdout_start: date
) -> pl.DataFrame:
    """仅保留期权到期日严格早于留出期开始的标签。"""
    if "dte_calendar" not in labels.columns:
        raise ValueError("Primary label artifact is missing dte_calendar")
    if labels["dte_calendar"].null_count():
        raise ValueError("Primary label artifact has null expiry horizons")
    return labels.with_columns(
        (pl.col(DATE_COL) + pl.duration(days=pl.col("dte_calendar"))).alias("_label_end")
    ).filter(pl.col("_label_end") < holdout_start)


# %% [markdown]
# 本 notebook 读取的其他标签按固定交易时段数平仓，而非在到期日平仓，因此需要沿面板自身的交易时段网格计数，才能确定最后一天。这里数的是交易时段而非日历日：十个交易时段约为两周，因此按日历日计数会把平仓日提前，可能错误放过实际在留出期内结算的头寸。


# %%
def latest_exit_session(
    signal_dates: pl.Series, horizon_sessions: int, session_grid: pl.Series
) -> date:
    """返回在 *signal_dates* 中某日开仓的头寸最后一个平仓交易时段。"""
    exits = pl.DataFrame({DATE_COL: signal_dates.unique().sort()}).join(
        pl.DataFrame({DATE_COL: session_grid}).with_columns(
            session_grid.shift(-horizon_sessions - 1).alias("_exit")
        ),
        on=DATE_COL,
        how="left",
    )
    if exits["_exit"].null_count():
        raise ValueError(
            f"A signal date has no exit session {horizon_sessions} sessions ahead of it"
        )
    return exits["_exit"].max()


# %% [markdown]
# <a id="the-two-label-definitions-this-notebook-uses"></a>
#
# ### 本 notebook 使用的两种标签定义
#
# `setup.yaml` 将持有至到期的卖出跨式组合收益指定为案例研究的交易标签。第 6 节还会同时衡量第二种标签——对同一头寸每日对冲方向敞口，并在十个交易时段后平仓所得的收益——以判断一致性有多少来自波动率而非方向。使用哪一种第二标签由本 notebook 决定，而非配置文件声明；因此会将其名称与 `setup.yaml` 确实声明的标签集合核对，而不会仅因同名文件存在就予以信任。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")

_primary_name = _setup["labels"]["primary"]
_secondary_name = "fwd_ret_dh_10d"
_declared_variants = set(_setup["labels"]["variant_buffers"])
if _secondary_name not in _declared_variants:
    raise ValueError(
        f"Secondary label {_secondary_name!r} is not among the labels setup.yaml declares: "
        f"{sorted(_declared_variants)}"
    )
primary_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_primary_name}.parquet")
secondary_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_secondary_name}.parquet")

primary_label_col = [
    c for c in primary_label_df.columns if c not in META_COLS and c != "instrument_id"
][0]
secondary_label_col = [
    c for c in secondary_label_df.columns if c not in META_COLS and c != "instrument_id"
][0]

print(f"Primary label: {primary_label_col}")
print(f"Secondary label: {secondary_label_col}")

# %% [markdown]
# <a id="folds-and-the-boundary-the-outcomes-are-held-behind"></a>
#
# ### 折及结果必须留在其后的边界
#
# 折边界由共享切分生成器的一次调用产生，并传入 `04_model_based_features` 使用的相同标签间隔，因此此处评分的时期正是那些估计器进行样本外评估的时期。随后，将标签截取为留出期开始前已经结算的结果。下方计算的每项内容——一致性度量、显著性校正、分布形状和处置决定——都由此数据框推导，因此在此统一施加边界，就能对所有计算生效。

# %%
cv_folds = generate_cv_splits(
    features.select(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=str(_setup["labels"]["buffer"]),
    # `ret_to_expiry` 在到期日结算，因此其缓冲期单位是日历日，且 `setup.yaml` 对此有声明。切分器默认按交易时段计数；调用方若未传入该声明，生成的边界就会与模型拟合所用的边界不同，而本 notebook 评估的折必须与模型使用的折一致。
    buffer_unit=resolve_label_buffer_unit(CASE_STUDY_ID, str(_setup["labels"]["primary"]), _setup),
)
evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = pl.Series([str(evaluation_config["holdout_start"])]).str.to_date().item()
temporal = build_validation_temporal_panel(temporal, cv_folds)
primary_selection_df = keep_outcomes_resolved_before_holdout(primary_label_df, HOLDOUT_START)

# %% [markdown]
# <a id="joining-features-model-outputs-and-labels-into-one-frame"></a>
#
# ### 将特征、模型输出和标签合并为一个数据框
#
# 连接关系声明为双向一对一，因此键重复时会在此报错，而不会悄悄放大该标的对后续各项统计的贡献。由于采用内连接，没有模型输出的特征行也会被删除，从而将此数据框限制在验证期内。
#
# 验证期内的行现在可能带有空值的模型特征，原因需要说清楚。`04_model_based_features` 按重拟合计划拟合，因此某个标的在通过自身预热期前没有拟合波动率；而该面板只在目标期限附近存在跨式组合报价时才记录某个标的，因此许多标的历史较短，较晚才达到预热期，或始终达不到。逐折设计下该列从不为空，因为每折都使用完整训练窗口拟合，随后又向过去生成数值：当时的完整性是数据泄漏的迹象，并非不存在泄漏的证据。
#
# 这些行会被删除，并计数，而非悄悄丢弃。若保留它们，就会在模型特征无法评估的行上对第 03 阶段特征评分；本节的目的正是在相同行上比较二者。

# %%
financial_cols = [c for c in features.columns if c not in META_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS]

eval_panel = features.join(temporal, on=JOIN_COLS, how="inner", validate="1:1")
eval_panel = eval_panel.join(
    primary_selection_df.select(JOIN_COLS + [primary_label_col, "_label_end"]),
    on=JOIN_COLS,
    how="inner",
    validate="1:1",
)

_before_burnin_drop = eval_panel.height
eval_panel = eval_panel.filter(~pl.any_horizontal([pl.col(col).is_null() for col in temporal_cols]))
_dropped = _before_burnin_drop - eval_panel.height
print(
    f"Rows dropped for carrying no model-based value: {_dropped:,} of "
    f"{_before_burnin_drop:,} ({_dropped / _before_burnin_drop:.1%})"
)
if eval_panel.is_empty():
    raise ValueError(
        "No validation row carries a model-based value. Either the burn-in in "
        "`setup.yaml::model_based` exceeds every segment's history, or "
        "`04_model_based_features` did not write the columns this section screens."
    )

# 在数据框上断言留出期边界，而非信任生成它的筛选步骤：每个跨式组合的到期日都必须早于留出期开始。
if eval_panel.filter(pl.col("_label_end") >= HOLDOUT_START).height:
    raise ValueError("A straddle held past the holdout boundary reached the evaluation panel")
eval_panel = eval_panel.drop("_label_end")

all_feature_cols = financial_cols + temporal_cols

if MAX_SYMBOLS > 0:
    # 使用 `top_entities`，而非本地缩减逻辑。规则相同，都是选择观测数最多的股票代码；但并列时的决胜规则不同：此处只按行数排序，行数并列时由数据框顺序决定胜出者，而数据框顺序在不同运行或调用方之间并不稳定。两个阶段将同一面板缩减到相同规模时，必须得到相同股票池；否则，某个阶段独自选中的股票会在另一个阶段缺少特征，运行结果看起来正常、实际却错误。
    eval_panel = eval_panel.filter(
        pl.col("symbol").is_in(top_entities(eval_panel, MAX_SYMBOLS, entity_col="symbol"))
    )

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()

# %% [markdown]
# <a id="how-many-names-have-to-be-quoted-before-a-days-ranking-means-anything"></a>
#
# ### 单日排序要有意义，至少需要多少标的报价
#
# 下方度量是在某一日可用标的中对两个排序计算的相关性。若某日只有少数标的，该相关性可能取值很少，且没有信息量，因此低于下限的日期会被剔除，而非纳入平均。完整股票池的下限是 30。实际使用的下限取 30 与已加载标的数中的较小值，因此缩减运行——冒烟测试使用 5 个标的——会随股票池缩小而降低下限，而不会剔除所有日期、最终无从度量。

# %%
MIN_CROSS_SECTION = min(30, n_symbols)

print(
    f"Evaluation panel: {n_rows:,} rows, {n_symbols} names, {n_dates} trading days, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}"
)
print(f"Holdout begins {HOLDOUT_START} and is not read here")
print(f"A day enters the measurement with at least {MIN_CROSS_SECTION} names quoted")

# %% [markdown]
# <a id="what-is-in-the-candidate-set"></a>
#
# ### 候选集合包含什么
#
# `config/setup.yaml` 按特征家族对 `03_financial_features` 写入的特征分组，并记录每个特征归入该组的理由；此处直接读取分组，而不重新陈述，因为同一特征家族若被定义两次，就可能出现自相矛盾。`04_model_based_features` 拟合的两个波动率模型不在该登记表中——登记表覆盖的是算术特征矩阵——因此在它们进入筛选时于此处命名。
#
# 下表列出本 notebook 后续分析所用的内容：每个家族提供的候选特征数，以及这些特征有数值的面板行占比。各家族的占比因定义而异。直接从期权报价读取的量，在每条有报价的行上都有数值；按某标的自身一年历史标准化的量，则只有在这一年积累完成后才有数值。

# %%
TEMPORAL_FAMILIES = {"garch_": "garch_volatility", "sv_": "stochastic_volatility"}

families = assign_families(financial_cols, families_from_config(_setup))
for column in temporal_cols:
    families[column] = next(
        family for prefix, family in TEMPORAL_FAMILIES.items() if column.startswith(prefix)
    )

family_register = (
    pl.DataFrame(
        {
            "feature": all_feature_cols,
            "family": [families[f] for f in all_feature_cols],
            "observed": [eval_panel[f].drop_nulls().len() / n_rows for f in all_feature_cols],
        }
    )
    .group_by("family")
    .agg(
        pl.len().alias("candidates"),
        pl.col("observed").min().round(3).alias("least observed"),
        pl.col("observed").max().round(3).alias("most observed"),
        pl.col("feature").sort().str.join(", ").alias("columns"),
    )
    # 否则，候选特征数量相同的家族会按分组操作恰好输出的顺序排列；该顺序会因运行而异，读者重新运行 notebook 时看到的表格也就不同。
    .sort(["candidates", "family"], descending=[True, False])
)
with pl.Config(fmt_str_lengths=400, tbl_width_chars=220):
    display(family_register)

# %% [markdown]
# <a id="candidates-that-barely-move-within-a-folds-validation-period"></a>
#
# ### 在单折验证期内几乎不变的候选特征
#
# 即使估计器每月重拟合，它仍可能返回一种在单折验证期内几乎不变、但不同标的之间数值有差异的量——拟合得到的长期波动率水平就是如此。这与数据源陈旧不是一回事，也不妨碍该量对标的排序，因此此处会检测这种情况，并在下方陈旧度筛选中按不同方式解读。

# %%
fold_constant_features = set()
for feat in temporal_cols:
    unique_per_sym = eval_panel.group_by("symbol").agg(
        pl.col(feat).drop_nulls().n_unique().alias("n_unique")
    )["n_unique"]
    if unique_per_sym.mean() <= 3:
        fold_constant_features.add(feat)

print(f"Constant within a fold for most names: {sorted(fold_constant_features) or 'none'}")

# %% [markdown]
# <a id="1-can-the-candidate-be-read-at-all"></a>
#
# ## 1. 候选特征是否可用？
#
# 在讨论预测能力之前，有两项条件会使候选特征失去资格。
#
# 第一项是**覆盖率**：候选特征有数值的面板行占比。若候选特征在三分之一的面板行上缺失，仍可在其余行上测量，但测得的是恰好提供这些行的标的和日期上的关联；该子集并非策略交易的完整范围。
#
# 第二项是**陈旧度**：候选特征在多少行上重复了同一标的前一日的数值。几乎不变化的量无法在相邻交易之间重新排列标的，因此无法驱动每周重新排序标的的策略，无论其相关性多好。特征矩阵中的两个质量标记是最明显的例子——它们用于检查模型是否依赖这些标记，而且几乎每一行上的值都相同。

# %%
coverage = {}
staleness = {}

for feat in all_feature_cols:
    coverage[feat] = eval_panel[feat].drop_nulls().len() / n_rows

    df_sorted = eval_panel.select(JOIN_COLS + [feat]).sort(JOIN_COLS)
    unchanged = df_sorted.with_columns(
        (pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("_same")
    )["_same"].sum()
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

readable = {
    feat: coverage[feat] >= COVERAGE_MIN and staleness[feat] <= STALENESS_MAX
    for feat in all_feature_cols
}

n_pass = sum(readable.values())
print(f"{n_pass} of {len(readable)} candidates clear both screens")

# %% [markdown]
# 未通过这两项筛选的候选特征，以及据以判定的两项度量。对照 `COVERAGE_MIN` 和 `STALENESS_MAX` 查看这两列：只要其中一项未达标就会被剔除。

# %%
screen_failures = pl.DataFrame(
    {
        "feature": [f for f, ok in readable.items() if not ok],
        "family": [families[f] for f, ok in readable.items() if not ok],
        "coverage": [round(coverage[f], 3) for f, ok in readable.items() if not ok],
        "staleness": [round(staleness[f], 3) for f, ok in readable.items() if not ok],
    }
)
display(screen_failures)

# %% [markdown]
# <a id="2-does-the-candidate-rank-the-names-the-way-the-outcomes-did"></a>
#
# ## 2. 候选特征对标的的排序是否与结果一致？
#
# 每个交易日都按候选特征对可用标的排序，再按这些标的的跨式组合后来取得的收益对同一批标的排序，并计算两个排序的相关性。该相关性称为**信息系数**（IC）。这里使用排序而非原始数值，因为策略依据排序行动——卖出列表顶部的标的；而且单个跨式组合收益可能达到典型收益的许多倍，基于原始数值计算的相关性会被少数日期主导。
#
# 每一天产生一个数值。在所有验证期日期上重复计算，就得到一个序列；本 notebook 后续筛选依据的是该序列的平均值。
#
# 序列均值能提供多少信息，取决于序列中观测的独立程度，而此处的观测并不独立。周一卖出的跨式组合和周二卖出的跨式组合，生命周期几乎都为一个月，因此它们共享几乎全部决定收益的价格路径，相邻日期的相关性也会共同变化。若将它们当作独立抽样，均值看起来会比实际精确得多。对此采用**异方差和自相关一致**（HAC）标准误：它估计相邻观测的共同变动程度，并据此扩大误差范围。计算时需要指定这种依赖延续多远，此处取一个持有期。
#
# 两类候选特征无法计算 IC，因此会单独处理，而不是将其记为零。一类是在某个交易日对所有标的取值都相同的量——它无法对任何标的排序，但在模型中仍可能值得作为条件变量。另一类是观测过于稀疏，以至于在足够多的日期上都无法留下足够数量的标的。

# %%
evaluable_features = [f for f in all_feature_cols if readable[f]]

cs_std_df = eval_panel.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

cs_features = [f for f in evaluable_features if f not in date_level_features]
print(f"Same for every name on a date, so unrankable: {sorted(date_level_features) or 'none'}")
print(f"{len(cs_features)} candidates go to the daily measurement")


# %% [markdown]
# 横截面下限针对每个候选特征分别应用，并以该特征实际拥有的配对为准。某个日期即使有数百只股票报价，对于一个观测稀疏的候选特征，特征值和结果同时存在的标的仍可能只有少数几只；否则，用这少数标的计算的相关性会在平均值中与基于数百只标的的相关性权重相同。


# %%
def daily_rank_ic(panel: pl.DataFrame, label_col: str, feature_cols: list[str]) -> pl.DataFrame:
    """对每个特征，在其自身非空配对上按每个交易日计算一个秩相关。"""
    pairs = {
        f: (pl.col(f).is_not_null() & pl.col(label_col).is_not_null()).sum() for f in feature_cols
    }
    return (
        panel.group_by(DATE_COL)
        .agg(
            [
                pl.when(pairs[f] >= MIN_CROSS_SECTION)
                .then(pl.corr(f, label_col, method="spearman"))
                .alias(f)
                for f in feature_cols
            ]
            + [pl.len().alias("n_obs")]
        )
        .sort(DATE_COL)
    )


ic_wide = daily_rank_ic(eval_panel, primary_label_col, cs_features)
print(f"{len(cs_features)} candidates measured across {len(ic_wide):,} trading days")

# %% [markdown]
# 带宽以持有期传入，而不是以滞后数传入，因此调用本身说明了带宽设定的理由：库会取一个持有期与其自身样本量规则二者中的较大值。序列短于 20 天的候选特征不予评分——在这种重叠程度的面板上，对少于 20 天的均值无法给出有用的误差范围。

# %%
MIN_IC_DAYS = 20

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    ic_df = (
        ic_wide.select([DATE_COL, pl.col(feat).alias("ic"), "n_obs"])
        .drop_nulls(subset=["ic"])
        .filter(pl.col("ic").is_finite())
    )
    if len(ic_df) < MIN_IC_DAYS:
        continue
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", label_horizon=HOLD_SESSIONS)
    ic_timeseries[feat] = ic_df

print(f"{len(ic_results)} candidates have a measurable daily series")

# %% [markdown]
# <a id="the-series-the-averages-come-from"></a>
#
# ### 产生这些均值的序列
#
# 上述所有结果都是逐日序列的均值，而均值无法显示的两件事恰恰存在于序列本身：关联是否只来自某一段时期，而非整个时期；以及关联是否在时期内反转方向。这两者都会改变均值的含义，却无法从均值看出。序列本身才是分析对象；第 7 节会将其写入 `evaluation/ic_timeseries.parquet`。
#
# 左图展示平均值最大的候选特征的逐日序列，包含一个持有期的平滑线、零线，以及标记一个验证期结束、下一个验证期开始的点线。
#
# 右图为领先的候选特征各绘制三种误差范围。第一种假设逐日度量相互独立，但实际并非如此；它作为忽略重叠时读者会得到的基线。第二种是上文所述的 HAC 区间。第三种以连续区块重采样序列，每个区块至少有一个持有期长；这会在重采样序列中保留头寸重叠，而非对其建模，并用于检验第二种方法是否发挥作用。

# %%
leading_features = sorted(ic_results, key=lambda f: abs(ic_results[f]["mean_ic"]), reverse=True)[
    :10
]

uncertainty = {
    feat: compute_ic_uncertainty(ic_timeseries[feat], horizon=HOLD_SESSIONS, ic_col="ic")
    for feat in leading_features
}

# %% [markdown]
# 只有在相同滞后数上计算时，这些区间和报告的显著性才可比较。两个调用都根据持有期推导该数值，因此按构造就会一致——这种一致性值得明确断言，而不应假定它成立，因为任一调用改变时，一致性可能悄无声息地失效。

# %%
mismatched_lags = {
    feat: (u["hac_lag"], ic_results[feat]["effective_lags"])
    for feat, u in uncertainty.items()
    if u["hac_lag"] != ic_results[feat]["effective_lags"]
}
if mismatched_lags:
    raise ValueError(f"Interval and t-statistic bandwidths disagree: {mismatched_lags}")

# %%
series_feature = leading_features[0]
series = (
    ic_timeseries[series_feature]
    .sort(DATE_COL)
    .with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW, min_samples=IC_ROLLING_WINDOW).alias("ic_roll")
    )
)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        f"Daily rank IC of {series_feature}, and its {IC_ROLLING_WINDOW}-session mean",
        "Three ways of putting an error bar on one average",
    ],
    horizontal_spacing=0.14,
    column_widths=[0.55, 0.45],
)
fig.add_trace(
    go.Scatter(
        x=series[DATE_COL].to_list(),
        y=series["ic"].to_list(),
        mode="lines",
        line=dict(color=COLORS["silver_muted"], width=1),
        name="Daily IC",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=series[DATE_COL].to_list(),
        y=series["ic_roll"].to_list(),
        mode="lines",
        line=dict(color=COLORS["amber"], width=2.5),
        name="Rolling mean",
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=1)
series_start, series_end = series[DATE_COL].min(), series[DATE_COL].max()
for split in cv_folds:
    boundary = _as_date(split["val_start"])
    if series_start < boundary < series_end:
        fig.add_vline(
            x=str(boundary),
            line=dict(color=COLORS["neutral"], width=1, dash="dot"),
            row=1,
            col=1,
        )

# %% [markdown]
# 右图按照平均一致性排序，展示相同候选特征，并为每个候选绘制三种区间。若每个候选只占一行，三种区间会重叠，最宽的会遮住其余区间，因此在垂直方向错开绘制；该图正是用于呈现三者之间的差异。

# %%
interval_order = list(reversed(leading_features))
BAND_OFFSET = 0.24
for rank, (band, color, label) in enumerate(
    [
        ("naive", COLORS["silver_muted"], "Naive 95%"),
        ("hac", COLORS["copper"], "HAC 95%"),
        ("boot", COLORS["blue"], "Block bootstrap 95%"),
    ]
):
    lower = [uncertainty[f][f"ci_{band}_lower"] for f in interval_order]
    upper = [uncertainty[f][f"ci_{band}_upper"] for f in interval_order]
    means = [uncertainty[f]["mean_ic"] for f in interval_order]
    fig.add_trace(
        go.Scatter(
            x=means,
            y=[i + (rank - 1) * BAND_OFFSET for i in range(len(interval_order))],
            mode="markers",
            marker=dict(color=color, size=6),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[u - m for u, m in zip(upper, means, strict=True)],
                arrayminus=[m - lo for m, lo in zip(means, lower, strict=True)],
                color=color,
                thickness=1.4,
                width=3,
            ),
            text=interval_order,
            name=label,
        ),
        row=1,
        col=2,
    )
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=2)

fig.update_layout(
    template="ml4t",
    height=560,
    width=1150,
    title={
        "text": (
            "Daily rank agreement, and how precisely its average is known"
            "<br><sup>Rank IC against the hold-to-expiry short-straddle return, over the "
            "validation periods only; the dotted rule marks where one validation period "
            "ends and the next begins</sup>"
        )
    },
    margin=dict(l=60, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.16, x=0),
)
fig.update_xaxes(title_text="Validation date", row=1, col=1)
fig.update_xaxes(title_text="Average daily rank IC", row=1, col=2)
fig.update_yaxes(title_text="Daily rank IC", row=1, col=1)
fig.update_yaxes(
    title_text="Candidate",
    tickmode="array",
    tickvals=list(range(len(interval_order))),
    ticktext=interval_order,
    tickfont=dict(size=9),
    row=1,
    col=2,
)
show_plotly_with_alt(
    fig,
    "Two panels. On the left, the daily rank IC of ret_21d against the hold-to-expiry "
    "short-straddle return across the validation periods, drawn as a noisy grey daily series "
    "with a 21-session rolling mean over it; the rolling mean oscillates between about -0.15 "
    "and +0.18, crossing zero repeatedly, and a dotted vertical rule marks where one "
    "validation period ends and the next begins. On the right, the average daily rank IC for "
    "each of ten candidates, each with three error bars from a naive, a HAC and a block "
    "bootstrap interval. ret_21d and ret_10d have the largest positive averages at about 0.035 "
    "and 0.033, instr_delta the largest negative at about -0.018, and for every candidate the "
    "naive interval is the narrowest of the three.",
)

# %% [markdown]
# <a id="did-it-hold-over-both-periods-or-over-one"></a>
#
# ### 关联在两个时期都成立，还是只在其中一个成立？
#
# 整个时期的平均值可能由其中某一段主导。按验证期拆分同一逐日序列，并分别计算均值，是对此进行核查的最低成本方法，也是第 7 章要求的方法。本案例研究配置了两个验证期，因此每个候选特征有两个均值。这足以观察符号是否改变，却不足以支持跨时期的四分位视图，因此图中绘制各期数值，而不进行汇总。
#
# 方向一致性记录候选特征在各时期中，指向是否与全窗口相同的比例。候选特征也可能反向排序标的——数值低的标的跨式组合收益高——它和正向排序一样可用，因为排序可以按有效方向解读。因此，重要的是方向能否在各时期保持一致，而不是它具体指向哪个方向。这是第 7 节晋级的两条路径之一，下图展示了计算该比例所依据的各期均值。
#
# 写入台账的最弱和最强时期遵循同一规则：最弱时期是最不符合候选特征自身方向的时期；对于反向候选特征，它对应代数最大值，而非最小值。

# %%
fold_stats = {}
for feat in ic_results:
    fold_ics = {}
    ts = ic_timeseries[feat]
    for split in cv_folds:
        fold_start = _as_date(split["val_start"])
        fold_end = _as_date(split["val_end"])
        fold_ic = ts.filter(pl.col(DATE_COL).is_between(fold_start, fold_end, closed="both"))
        if len(fold_ic) >= 5:
            fold_ics[int(split["fold"])] = float(fold_ic["ic"].mean())

    if fold_ics:
        values = list(fold_ics.values())
        direction = 1.0 if (ic_results[feat]["mean_ic"] or 0.0) >= 0 else -1.0
        signed = [ic * direction for ic in values]
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "fold_ics": fold_ics,
            "sign_consistency": sum(1 for s in signed if s > 0) / len(values),
            "worst_fold_ic": values[int(np.argmin(signed))],
            "best_fold_ic": values[int(np.argmax(signed))],
            "median_fold_ic": float(np.median(values)),
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_MIN)
print(
    f"{n_consistent} of {len(fold_stats)} candidates hold one direction in at least "
    f"{SIGN_CONSISTENCY_MIN:.0%} of the validation periods"
)

# %% [markdown]
# 对平均一致性最大的候选特征，每个验证期绘制一根柱子。若某候选的两根柱子指向相同方向，说明它在两个时期都保持了同一方向。若两根柱子方向相反，则其均值跨越了符号变化；这正是均值掩盖、而该图旨在揭示的情况。
#
# 切分生成器从最近时期开始向过去编号，因此图例会标出每个时期的日期，而非只标序号。

# %%
fold_plot_features = [f for f in leading_features if f in fold_stats]

fold_windows = {
    int(split["fold"]): (_as_date(split["val_start"]), _as_date(split["val_end"]))
    for split in cv_folds
}

fig = go.Figure()
plot_fold_ids = sorted({fid for f in fold_plot_features for fid in fold_stats[f]["fold_ics"]})
for position, fold_id in enumerate(plot_fold_ids):
    val_start, val_end = fold_windows[fold_id]
    fig.add_trace(
        go.Bar(
            x=[fold_stats[f]["fold_ics"].get(fold_id) for f in fold_plot_features],
            y=fold_plot_features,
            orientation="h",
            marker_color=[COLORS["blue"], COLORS["amber"]][position % 2],
            name=f"Fold {fold_id}: {val_start:%b %Y} - {val_end:%b %Y}",
        )
    )
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1))
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    barmode="group",
    title={
        "text": (
            "Some of the leading candidates change direction between periods"
            "<br><sup>Average daily rank IC inside each validation period, for the candidates "
            "with the largest average over the two periods combined</sup>"
        )
    },
    margin=dict(l=140, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.12, x=0),
)
fig.update_xaxes(title_text="Average daily rank IC within the period")
fig.update_yaxes(title_text="Candidate", autorange="reversed")
show_plotly_with_alt(
    fig,
    "Grouped horizontal bar chart of the average daily rank IC inside each validation period, "
    "two bars per candidate, for the ten candidates with the largest average over the two "
    "periods combined. Seven keep their side in both periods: ret_21d, ret_10d, ret_5d, "
    "instr_ret_5d and the two iv_rv_ratio columns positive, instr_delta negative. Three do not - "
    "iv_mom_10d, vrp_mom_10d and vrp_mom_5d are each negative in fold 0 and positive in fold 1, "
    "iv_mom_10d swinging from about -0.032 to about +0.005. So the three that change direction "
    "between the periods are all momentum terms, and ret_5d, while it keeps its sign, falls from "
    "about 0.036 to about 0.011.",
)

# %% [markdown]
# <a id="3-what-the-search-cost"></a>
#
# ## 3. 搜索的代价
#
# p 值描述的是单项检验。若以二十分之一的阈值检验 50 项，即使没有任何真实发现，也会有两三项越过阈值；因此解读结果时必须知道提出了多少个问题。这就是为什么要在查看任何 p 值之前说明检验集合。
#
# **此处的检验集合**包括通过第 1 节两项筛选、且横截面数量足以度量的全部候选特征；它们都针对同一个标签进行检验，即本案例研究实际交易的持有至到期收益。第 4 节测量两个更短期限，第 6 节测量一种对冲变体，但这两者都不参与决策：候选特征是否晋级只依据主要标签，因此这些度量不会扩大检验集合。没有任何检验过的候选特征被从计数中删除；在进行测量前，`03_financial_features` 和 `04_model_based_features` 已确定候选集合。
#
# **Benjamini–Hochberg 方法**对此进行校正。它对 p 值排序，接受仍能通过按排名缩放后的阈值的最大 p 值，以及所有排在其下方的 p 值。它控制的是*错误发现率*：在被判定为显著的候选特征中，实际不显著的预期比例至多为 `FDR_ALPHA`。与完全不容许假阳性相比，这是较弱但更有用的保证；在如此大小的面板上，完全不容许假阳性会导致没有任何结果。
#
# 下方打印的三个计数——通过普通阈值、通过考虑重叠的阈值，以及通过全检验家族阈值的候选特征数——是逐层嵌套的。第一个计数与后两者之间的比例，反映表面发现中有多少是未进行校正造成的假象。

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

# %%
n_significant_naive = sum(
    1 for feature in feature_names if abs(ic_results[feature]["naive_t_stat"]) > 1.96
)
n_significant_hac = sum(1 for p_value in p_values if p_value < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])

inflation_hac = n_significant_naive / max(n_significant_hac, 1)
inflation_fdr = n_significant_naive / n_significant_fdr if n_significant_fdr else float("inf")

print(f"Candidates tested: {len(feature_names)}")
print(f"  clearing a plain two-sided threshold at |t| > 1.96: {n_significant_naive}")
print(f"  still clearing it once the overlap is allowed for:  {n_significant_hac}")
print(f"  clearing the family-wide adjustment at {FDR_ALPHA}:        {n_significant_fdr}")
print(f"Allowing for the overlap alone removes a factor of {inflation_hac:.2f}")
if np.isfinite(inflation_fdr):
    print(f"Allowing for both removes a factor of {inflation_fdr:.2f}")
else:
    print("The family-wide adjustment leaves nothing, so the second factor is undefined")

# %% [markdown] tags=["results"]
# **筛选结果。** 51 个候选特征中有 49 个进入逐日度量；被剔除的两个是求解器质量标记，它们在面板每一行上的数值都相同。49 个中有 13 个通过普通阈值；考虑连续持有至到期头寸之间的重叠后，仍有 3 个通过；没有候选特征通过全家族校正。仅考虑重叠就使通过数量缩小 4.33 倍，全家族校正又剔除了剩余项。筛选中最大的逐日平均秩一致性为 0.0349，来自标的的 21 交易时段收益，其调整后 p 值为 0.263。

# %% [markdown]
# 左图按平均一致性的大小对候选特征排序，并横向绘制，以便名称清晰可读。若某候选特征的平均值单独通过考虑重叠的阈值，其柱形就会着色；颜色不表示其是否通过全家族判定，后者由右图和第 7 节呈现。

# %%
top_n = min(15, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        "Largest average agreements, by candidate",
        "How far the overlap correction moves each one",
    ],
    horizontal_spacing=0.16,
)

for is_sig, label, color in [
    (False, "Not individually significant", COLORS["silver_muted"]),
    (True, "Individually significant, overlap allowed for", COLORS["blue"]),
]:
    subset = top.filter((pl.col("hac_p") < FDR_ALPHA) == is_sig)
    fig.add_trace(
        go.Bar(
            x=subset["ic_mean"].to_list(),
            y=subset["feature"].to_list(),
            orientation="h",
            marker_color=color,
            name=label,
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# 右图将每个候选特征的普通 t 统计量与考虑重叠后的 t 统计量进行比较。上半区中位于对角线下方、以及下半区中位于对角线上方的点，表示该候选特征经校正后向零靠近；与对角线的距离表示普通统计量中有多少来自将重叠头寸误当作独立样本。

# %%
for is_sig, label, color in [
    (False, "Not individually significant", COLORS["silver_muted"]),
    (True, "Individually significant, overlap allowed for", COLORS["blue"]),
]:
    subset = eval_summary.filter((pl.col("hac_p") < FDR_ALPHA) == is_sig)
    fig.add_trace(
        go.Scatter(
            x=subset["naive_t"].to_list(),
            y=subset["hac_t"].to_list(),
            mode="markers",
            marker=dict(color=color, size=8),
            text=subset["feature"].to_list(),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# %%
max_t = (
    max(
        float(eval_summary["naive_t"].abs().max() or 1.0),
        float(eval_summary["hac_t"].abs().max() or 1.0),
    )
    * 1.1
)
fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        showlegend=False,
    ),
    row=1,
    col=2,
)

fig.update_layout(
    template="ml4t",
    height=540,
    width=1100,
    title={
        "text": (
            "Allowing for the overlap pulls the strongest evidence towards zero"
            "<br><sup>Average daily rank IC against the hold-to-expiry short-straddle return, "
            "and the t-statistic on that average before and after the correction</sup>"
        )
    },
    margin=dict(l=110, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.16, x=0),
)
fig.update_xaxes(title_text="Average daily rank IC", zeroline=True, row=1, col=1)
fig.update_xaxes(title_text="t-statistic, overlap ignored", row=1, col=2)
fig.update_yaxes(title_text="Candidate", row=1, col=1)
fig.update_yaxes(title_text="t-statistic, overlap allowed for", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels. On the left, a horizontal bar chart of the average daily rank IC by "
    "candidate, ordered by size, with only ret_21d, ret_10d and instr_delta shaded as "
    "individually significant once the overlap is allowed for and the other twelve left pale. "
    "On the right, a scatter of the t-statistic with the overlap ignored against the "
    "t-statistic with it allowed for, one point per candidate, with a dashed diagonal marking "
    "where the two would agree. Every point sits inside the diagonal, so each t-statistic "
    "shrinks towards zero; the three largest move the most, ret_21d from 6.0 to 2.4 and ret_10d "
    "from 5.7 to 2.7 on the positive side, instr_delta from -4.6 to -2.4 on the negative.",
)

# %% [markdown]
# 两幅图所支持的结论之间的差距，正是本节要呈现的内容。考虑重叠后，一些候选特征单独来看仍较突出；但它们是否能通过同时检验所有候选特征所设定的门槛，是另一个问题，第 7 节的晋级规则依据的正是该问题的答案。

# %% [markdown]
# <a id="how-far-ahead-does-the-agreement-reach"></a>
#
# ### 一致性延伸到多远？
#
# 上述分析都是针对一种持有约一个月的结果进行衡量。若某个量只在几天内表现出一致性、到第十天时就消失，就无法按这一持有频率交易；若一致性在一个月后仍然存在，则可以降低交易频率、节省成本。单一期限无法看出这两种情况，因此对 `02_labels` 也写出的两个更短期、未对冲结果重复同一度量——未来五个和未来十个交易时段的收益。
#
# 这些结果仅用于诊断。第 7 节的任何决策都不会读取它们，因此测量它们不会扩大上述校正需要覆盖的检验集合。交易结果按 `setup.yaml` 声明的持有期绘制；一个月期权到期平均落在该期限，但不同标的的实际期限会相差几个交易时段。
#
# 右图将每个均值除以其逐日序列自身的标准差。该比率表示均值相对于其取自的变动幅度有多大，据此判断较长期限是否真的更可靠，还是只因为在更平滑的序列上测量。该比率通常跨验证期计算，但两个验证期不足以支持这种做法。

# %%
HORIZON_LABELS = {
    "fwd_ret_5d": int(_setup["labels"]["variant_buffers"]["fwd_ret_5d"].rstrip("D")),
    "fwd_ret_10d": int(_setup["labels"]["variant_buffers"]["fwd_ret_10d"].rstrip("D")),
    _primary_name: HOLD_SESSIONS,
}
session_grid = features[DATE_COL].unique().sort()

horizon_ic = {}
for label_name, horizon in sorted(HORIZON_LABELS.items(), key=lambda item: item[1]):
    if label_name == _primary_name:
        horizon_panel, horizon_col = eval_panel, primary_label_col
    else:
        horizon_labels = pl.read_parquet(CASE_DIR / "labels" / f"{label_name}.parquet")
        horizon_col = [
            c for c in horizon_labels.columns if c not in META_COLS and c != "instrument_id"
        ][0]
        horizon_panel = eval_panel.join(
            horizon_labels.select(JOIN_COLS + [horizon_col]), on=JOIN_COLS, how="inner"
        )
        exit_max = latest_exit_session(horizon_panel[DATE_COL], horizon, session_grid)
        if exit_max >= HOLDOUT_START:
            raise ValueError(f"A {label_name} position closing {exit_max} reaches the holdout")

    wide = daily_rank_ic(horizon_panel, horizon_col, leading_features)
    horizon_ic[horizon] = {
        feat: (
            float(wide[feat].mean()),
            float(wide[feat].mean() / wide[feat].std()) if wide[feat].std() else float("nan"),
        )
        for feat in leading_features
    }

# %%
horizons = sorted(horizon_ic)
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        "Average agreement by horizon",
        "The same, against its own daily variation",
    ],
    horizontal_spacing=0.12,
)
# 最大的三项会单独标注并使用各自的颜色；其余项统一绘为灰色，因为十种可区分的颜色并不能组成读者看得懂的图例。
EMPHASIS_COLORS = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for panel, index in [(1, 0), (2, 1)]:
    for rank, feat in enumerate(leading_features):
        emphasised = rank < len(EMPHASIS_COLORS)
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=[horizon_ic[h][feat][index] for h in horizons],
                mode="lines+markers" if emphasised else "lines",
                line=dict(
                    color=EMPHASIS_COLORS[rank] if emphasised else COLORS["recede"],
                    width=2.5 if emphasised else 1.0,
                ),
                marker=dict(size=6),
                opacity=1.0 if emphasised else 0.45,
                name=feat if emphasised else "Other leading candidates",
                legendgroup=feat if emphasised else "other",
                showlegend=panel == 1 and (emphasised or rank == len(EMPHASIS_COLORS)),
                hovertext=feat,
            ),
            row=1,
            col=panel,
        )
    fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=panel)

fig.update_layout(
    template="ml4t",
    height=520,
    width=1120,
    title={
        "text": (
            "Agreement holds out to the horizon the strategy actually trades"
            "<br><sup>Leading candidates measured against the five- and ten-session unhedged "
            "returns and against the hold-to-expiry return, which averages one month; the "
            "three largest are named</sup>"
        )
    },
    margin=dict(l=70, r=30, t=120, b=60),
    legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=9)),
)
fig.update_xaxes(title_text="Sessions held", tickvals=horizons)
fig.update_yaxes(title_text="Average daily rank IC", row=1, col=1)
fig.update_yaxes(title_text="Average divided by daily standard deviation", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels sharing a horizontal axis of sessions held, at 5, 10 and 21. On the left the "
    "average daily rank IC and on the right the same average divided by its daily standard "
    "deviation. ret_21d, ret_10d and ret_5d are drawn as named coloured lines and the other "
    "leading candidates as pale grey lines. All three named lines dip at 10 sessions and rise "
    "to their highest value at 21, ret_21d reaching about 0.035 on the left and about 0.28 on "
    "the right. The grey lines mostly sit below zero and do not share that shape, so agreement "
    "holds out to the horizon the strategy actually trades for the named three.",
)

# %% [markdown]
# <a id="4-is-the-relationship-one-a-ranking-strategy-can-use"></a>
#
# ## 4. 这种关系是否适用于排序策略？
#
# 少数极端值可能产生相关性，而分布中部却没有任何信息。这里这一点很重要，因为策略不会依据相关系数行动，而是依据排序行动：它卖出排序一端的跨式组合。因此，要检验的是候选特征升高时结果是否*持续*改善；只有这样，排序才值得用于行动，也才可由线性模型表示。
#
# 每个交易日内按候选特征对标的排序，并分成五个等量组。必须在单日内分组，因为策略是在同一天可用的标的之间进行选择；若将合并样本分组，就会由某一天的分布决定另一天的分界，并把时间变化混入一项本应只比较标的的诊断中。
#
# 随后，先计算某日每组内结果的均值，再跨日平均这些逐日数值，并评估所得五个均值接近直线上升或下降的程度。在第二次平均中，每天权重相同，因为策略每天交易固定数量的标的，而非按横截面占比交易。若一次性对每组内所有标的—日期观测求平均，横截面最宽的日期就会主导曲线形状。此处某一天进入分析的条件与其进入相关性计算的条件相同。

# %%
N_QUANTILES = 5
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
        primary_label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

MONOTONE_MIN = 0.8  # 五个均值需要多接近直线上升或下降

n_monotone = sum(1 for s in monotonicity_scores.values() if abs(s) >= MONOTONE_MIN)
print(f"{n_monotone} of {len(monotonicity_scores)} scored candidates reach {MONOTONE_MIN}")

# %% [markdown]
# 每个候选特征占一个面板，且共用同一纵轴尺度，避免将平缓曲线重缩放成陡峭的样子。诊断评估的每个候选特征都会绘出，而非只选取其中一部分，因此可以将图中数量与上方的计数核对。柱形颜色从最低组到最高组逐渐加深，用于标示各组顺序，不表示哪一端更好。
#
# 全文都从卖方视角书写标签——`02_labels` 将其定义为已收取权利金减去平仓成本，再除以已收取权利金——因此正值表示卖出跨式组合有盈利，均值越高结果越好。此处几乎所有组的均值都为负，这是样本特征而非定义约定：这两个验证期包含了 2020 年初的高波动。

# %%
if quantile_spreads:
    feats_to_show = list(quantile_spreads.keys())
    n_show = len(feats_to_show)
    n_cols = min(5, n_show)
    n_rows_fig = (n_show + n_cols - 1) // n_cols
    quintile_shades = [
        COLORS["silver_muted"],
        COLORS["recede"],
        COLORS["neutral"],
        COLORS["slate"],
        COLORS["blue"],
    ]
    # 所有面板共用一个纵轴尺度，避免将平缓曲线重缩放成看似陡峭的曲线；纵轴始终包含零，因为柱形若以其他基线为参照，其长度就没有意义。
    q_low = min(0.0, min(min(q["q_means"]) for q in quantile_spreads.values()))
    q_high = max(0.0, max(max(q["q_means"]) for q in quantile_spreads.values()))
    q_pad = 0.08 * (q_high - q_low or 1.0)

    fig = make_subplots(
        rows=n_rows_fig,
        cols=n_cols,
        subplot_titles=feats_to_show,
        shared_yaxes=True,
        vertical_spacing=0.16,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, n_cols)
        q_means = quantile_spreads[feat]["q_means"]
        fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=quintile_shades[: len(q_means)],
                showlegend=False,
            ),
            row=r + 1,
            col=c + 1,
        )
    fig.update_layout(
        template="ml4t",
        height=300 * n_rows_fig,
        width=1150,
        title={
            "text": (
                "Few of the leading candidates order the outcome steadily"
                "<br><sup>Average hold-to-expiry short-straddle return by within-day candidate "
                "quintile, lowest fifth on the left; shared vertical scale</sup>"
            )
        },
        margin=dict(t=130, b=70),
    )
    fig.update_yaxes(range=[q_low - q_pad, q_high + q_pad])
    fig.update_xaxes(title_text="Quintile within the trading day", row=n_rows_fig, col=1)
    for row in range(1, n_rows_fig + 1):
        fig.update_yaxes(title_text="Average return to the seller", row=row, col=1)
    show_plotly_with_alt(
        fig,
        "Grid of small bar charts, one per leading candidate, each showing the average "
        "hold-to-expiry short-straddle return by within-day candidate quintile from Q1 on the "
        "left to Q5 on the right, on a shared vertical scale where every bar is negative. Only "
        "ret_10d orders the outcome without a reversal, rising from about -0.098 at Q1 to about "
        "-0.016 at Q5; ret_21d has the same shape but its first two bars are level, at about "
        "-0.095. instr_delta runs the other way, least negative at Q1 and most negative at Q5, "
        "but not steadily. The other seven reverse somewhere in the interior: ret_5d, "
        "instr_ret_5d, iv_rv_ratio and iv_rv_ratio_pctl are most negative at Q2, iv_mom_10d at "
        "Q3, and vrp_mom_10d and vrp_mom_5d at Q4, so their quintile ordering does not carry "
        "through.",
    )

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选特征重复表达了同一证据？
#
# 到目前为止，每项度量都把候选特征当作唯一候选来处理，但许多特征之间并非相互独立。有些特征以不同回看期读取相同的隐含波动率；一个量的百分位数是对该量的重新表达，秩相关完全无法区分两者。若两个候选特征几乎是副本，两次晋级只代表一份证据；把晋级数当作发现数，会夸大筛选结果。
#
# 本节衡量这种重复的程度，但不会剔除任何内容：冗余组中应保留哪一个成员，需要在完整特征集合上作出决定；建模章节会通过正则化处理此问题，单变量筛选没有资格作出该决定。

# %% [markdown]
# 相关性基于从交易日中抽取的样本计算，而非使用所有交易日；这些日期在整个时期内均匀分布，因为该相关性用于描述特征集合，而非任何分析所依赖的估计值。

# %%
corr_features = [f for f in evaluable_features if f in ic_results]
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_data = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates)).select(corr_features).to_pandas()
)
corr_matrix = corr_data.corr(method="spearman")

high_corr_pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], round(corr_matrix.iloc[i, j], 3))
    for i in range(len(corr_matrix.columns))
    for j in range(i + 1, len(corr_matrix.columns))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]

print(f"{len(high_corr_pairs)} candidate pairs correlate above {REDUNDANCY_CUT} in absolute value")
display(
    pl.DataFrame(
        sorted(high_corr_pairs, key=lambda x: -abs(x[2]))[:10],
        schema=["candidate", "paired with", "rank correlation"],
        orient="row",
    )
)

# %% [markdown]
# 下图只展示领先的候选特征，因为展示 50 项的完整矩阵会导致标签无法阅读，而且大部分区域都为空；同时只展示矩阵的一半，因为相关矩阵对称，画出两半会重复表达信息。行顺序沿用本 notebook 其他位置的排序——平均一致性最大者在前——因此一块颜色集中的区域表示一组几乎相同、且排序结果也相近的特征。

# %%
_div = style.ml4t_diverging()
ml4t_corr_scale = [[0.0, _div[0]], [0.5, _div[1]], [1.0, _div[2]]]
corr_plot_features = eval_summary.head(min(25, len(eval_summary)))["feature"].to_list()
corr_plot = corr_matrix.loc[corr_plot_features, corr_plot_features]
corr_display = corr_plot.mask(np.triu(np.ones(corr_plot.shape, dtype=bool)))
fig = go.Figure(
    data=go.Heatmap(
        z=corr_display.values,
        x=corr_plot.columns.tolist(),
        y=corr_plot.columns.tolist(),
        colorscale=ml4t_corr_scale,
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Spearman correlation"),
    )
)
fig.update_layout(
    title={
        "text": (
            "Several pairs here are one quantity written two ways"
            "<br><sup>Rank correlation between the leading candidates, on a sample of trading "
            "days; ordered by average agreement, strongest first</sup>"
        )
    },
    template="ml4t",
    height=800,
    width=950,
    margin=dict(l=150, r=50, t=110, b=150),
)
fig.update_xaxes(tickfont=dict(size=9))
fig.update_yaxes(tickfont=dict(size=9))
show_plotly_with_alt(
    fig,
    "Lower-triangular heatmap of the Spearman rank correlation between 25 candidates on a "
    "sample of trading days, ordered by average agreement with the strongest first, on a "
    "red-to-green scale from -1 to +1. Three quarters of the 300 off-diagonal cells are paler "
    "than 0.3 either way. The green ones mark pairs that are close to one quantity written "
    "twice: instr_dte with dte_normalized at exactly 1.00, rv_10d and rv_21d with sv_vol at "
    "0.94 and 0.92, instr_rel_spread with spread_pctl and sv_vrp with vrp_10d both at 0.86, and "
    "iv_rv_ratio with iv_rv_ratio_pctl at 0.78. The strongest red cells set realized volatility "
    "against the variance-risk-premium terms - rv_5d with vrp_5d and rv_21d with iv_rv_ratio "
    "both at -0.63, sv_vrp with sv_vol at -0.58 - so those pairs move opposite each other "
    "rather than independently.",
)

# %% [markdown]
# <a id="the-same-evidence-grouped-by-family"></a>
#
# ### 按特征家族归并相同证据
#
# 按 `config/setup.yaml` 声明的特征家族汇总候选特征，展示筛选在哪些研究思路中发现了信息，而非指出具体哪些列。每个家族的平均绝对一致性是粗略汇总，不是决策——一个包含一个强特征和五个弱特征的家族，其均值可能与六个平庸特征的家族相同——但读者可以据此决定后续应扩展哪些研究思路。

# %%
family_ic = {}
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())

for feat in ic_results:
    fam = families.get(feat, "other")
    family_ic.setdefault(fam, []).append(
        {"feature": feat, "ic": ic_results[feat]["mean_ic"], "fdr_sig": feat in fdr_sig_set}
    )

family_summary = {}
for fam, feats in sorted(family_ic.items()):
    ics = [f["ic"] for f in feats if f["ic"] is not None]
    family_summary[fam] = {
        "measured": len(feats),
        "mean |agreement|": round(float(np.mean([abs(ic) for ic in ics])), 4) if ics else 0.0,
        "mean agreement": round(float(np.mean(ics)), 4) if ics else 0.0,
        "family-wide discoveries": sum(1 for f in feats if f["fdr_sig"]),
    }

fam_df = pl.DataFrame(
    [{"family": fam, **stats} for fam, stats in family_summary.items()],
    schema={
        "family": pl.String,
        "measured": pl.Int64,
        "mean |agreement|": pl.Float64,
        "mean agreement": pl.Float64,
        "family-wide discoveries": pl.Int64,
    },
).sort("mean |agreement|", descending=True)
display(fam_df)

# %% [markdown]
# <a id="6-how-much-of-it-is-about-volatility-rather-than-direction"></a>
#
# ## 6. 其中多少来自波动率而非方向？
#
# 标的大幅向任一方向变动时，卖出的跨式组合都会亏损，因此其收益既取决于标的最终波动有多大，也取决于价格实际走向何处。若候选特征按标的未来方向排序，它在第 2 节呈现的结果会与按未来波动率排序的特征完全一样。
#
# 第二种标签将二者分开。它是同一个头寸，但每日对冲方向敞口——通过调整股票头寸抵消期权对标的价格的敏感度——因此剩下的结果接近纯粹的波动率结果。它还在十个交易时段后平仓，而非持有至到期，因为对冲变体就是按该期限构建的。这两项同时发生变化，因此这里是敏感性检查，而非归因：候选特征在两个面板之间发生变化，可能是因为对冲方法*和*期限都变了，这种比较无法判断究竟是哪一项导致变化。

# %% [markdown]
# 评估数据框通过连接第二种标签得到，而非围绕该标签重新构建，因此比较使用的行与第 2 节度量的行相同。

# %%
dh_eval = eval_panel.join(
    secondary_label_df.select(JOIN_COLS + [secondary_label_col]),
    on=JOIN_COLS,
    how="inner",
)

# %% [markdown]
# 留出期边界应用于跨式组合到期日，而第二种头寸在另一天平仓。由于面板中所有期权到期日都晚于十个交易时段，该头寸恰好在每种情况下都会更早平仓；但这是数据的属性，而非代码保证的结果，因此此处会进行检查。否则，较短的到期期限会使本节出现缺口，而上文各节不会受到影响。

# %%
SECONDARY_HORIZON_SESSIONS = int(_setup["labels"]["variant_buffers"][_secondary_name].rstrip("D"))
dh_endpoint_max = latest_exit_session(dh_eval[DATE_COL], SECONDARY_HORIZON_SESSIONS, session_grid)
if dh_endpoint_max >= HOLDOUT_START:
    raise ValueError(f"A delta-hedged position closing {dh_endpoint_max} reaches the holdout")

# %% [markdown]
# 逐日度量与第 2 节相同，但针对另一种标签，并对每个候选特征采用相同的横截面下限。

# %%
dh_ic_wide = daily_rank_ic(dh_eval, secondary_label_col, cs_features)

dh_ic_results = {}
for feat in cs_features:
    ic_df = (
        dh_ic_wide.select([DATE_COL, pl.col(feat).alias("ic")])
        .drop_nulls(subset=["ic"])
        .filter(pl.col("ic").is_finite())
    )
    if len(ic_df) < MIN_IC_DAYS:
        continue
    dh_ic_results[feat] = float(ic_df["ic"].mean())

# %% [markdown]
# 绘出同时具有两种度量值的每个候选特征。对角线上的点表示它与两种结果定义的一致程度相同；纵轴上的点表示它只包含对冲结果的信息，而不包含交易结果的信息。标出标的收益的三个期限和期权自身的方向敏感度，因为这些候选特征正是此处需要区分的对象。

# %%
dh_rows = []
for feat in cs_features:
    if feat in ic_results and feat in dh_ic_results:
        dh_rows.append(
            {
                "feature": feat,
                "ic_unhedged": round(ic_results[feat]["mean_ic"], 4),
                "ic_hedged": round(dh_ic_results[feat], 4),
            }
        )

if dh_rows:
    dh_df = pl.DataFrame(dh_rows).sort(pl.col("ic_unhedged").abs(), descending=True)
    highlighted = ["ret_5d", "ret_10d", "ret_21d", "instr_delta"]
    background = dh_df.filter(~pl.col("feature").is_in(highlighted))
    foreground = dh_df.filter(pl.col("feature").is_in(highlighted))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=background["ic_unhedged"].to_list(),
            y=background["ic_hedged"].to_list(),
            mode="markers",
            marker=dict(color=COLORS["silver_muted"], size=7),
            text=background["feature"].to_list(),
            name="Other candidates",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=foreground["ic_unhedged"].to_list(),
            y=foreground["ic_hedged"].to_list(),
            mode="markers+text",
            marker=dict(color=COLORS["blue"], size=9),
            text=foreground["feature"].to_list(),
            textposition="top center",
            name="Underlying return and option delta",
        )
    )

# %% [markdown]
# 两个坐标轴使用相同的对称尺度，因此点到对角线的距离表示实际差异，而不是两个坐标范围不同造成的假象。

# %%
if dh_rows:
    label_limit = float(max(dh_df["ic_unhedged"].abs().max(), dh_df["ic_hedged"].abs().max()) * 1.1)
    fig.add_trace(
        go.Scatter(
            x=[-label_limit, label_limit],
            y=[-label_limit, label_limit],
            mode="lines",
            line=dict(color=COLORS["neutral"], dash="dash"),
            showlegend=False,
        )
    )
    fig.update_layout(
        title={
            "text": (
                "The underlying's own return keeps its direction; the option's does not"
                "<br><sup>Average daily rank IC against each outcome definition; hedge "
                "treatment and horizon both differ, so the gap is not a hedge effect</sup>"
            )
        },
        template="ml4t",
        width=850,
        height=600,
        xaxis_title="Average rank IC: hold-to-expiry, unhedged",
        yaxis_title="Average rank IC: ten sessions, delta-hedged",
        xaxis_range=[-label_limit, label_limit],
        yaxis_range=[-label_limit, label_limit],
        margin=dict(l=90, r=30, t=110, b=80),
    )
    show_plotly_with_alt(
        fig,
        "Scatter of the average rank IC against the ten-session delta-hedged outcome on the "
        "vertical axis versus the hold-to-expiry unhedged outcome on the horizontal, one point "
        "per candidate, with a dashed diagonal marking where the two would agree. The three "
        "underlying-return candidates are labelled and sit close to the diagonal on the "
        "positive side, ret_21d the highest of them at 0.035 unhedged and 0.038 hedged, so "
        "their direction survives both outcome definitions. instr_delta is labelled in the "
        "upper-left quadrant at about -0.018 unhedged and +0.017 hedged, changing sign between "
        "them. Several unlabelled points sit far above the diagonal - the variance-risk-premium "
        "and iv_rv_ratio columns reach 0.04 to 0.05 hedged on an unhedged reading near 0.01. "
        "Hedge treatment and horizon both differ between the axes, so the gap is not a hedge "
        "effect on its own.",
    )

# %% [markdown]
# <a id="7-the-decision-each-candidate-earned"></a>
#
# ## 7. 每个候选特征获得的处置决定
#
# 每个候选特征都会归入第 7 章定义的三种处置决定之一。下方所列阈值是 notebook 开头配置的常量。
#
# | 处置 | 判定条件 |
# |---|---|
# | **PROCEED** | 通过全家族校正并在 `FDR_ALPHA` 水平下保留；或在至少 `SIGN_CONSISTENCY_MIN` 比例的验证时期内保持正值，且绝对平均一致性达到 `IC_THRESHOLD`。 |
# | **STOP** | 未通过第 1 节筛选——在少于 `COVERAGE_MIN` 比例的行上有观测，或在超过 `STALENESS_MAX` 比例的行上重复前一日的数值。 |
# | **REVISE** | 其他所有情况：将其带入建模章节，但没有独立筛选结果作为依据。 |
#
# PROCEED 的两条路径并非同一类结论，台账的 `note` 列会记录候选特征经由哪条路径晋级。第一条路径通过了多重检验校正。第二条是**探索性**路径：对 50 个候选特征在两个时期上进行全家族校正，往往会一个也不保留；若筛选交给建模章节的是空列表，就没有帮助。通过这条路径晋级的候选特征是值得关注的发现，而非已确认的结果。
#
# 第二条路径中的*正值*应按字面理解。它要求各时期彼此一致，**并且**都指向正值；因此，即使反向排序稳定——数值低的标的跨式组合收益高——候选特征也无法通过此路径。此类候选特征会以 REVISE 状态进入建模章节；读者可在第 2 节的分期图中看到规则未采用的证据。

# %%
triage = {}
for feat in all_feature_cols:
    if not readable[feat]:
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

    if feat in fold_constant_features:
        if is_fdr_sig:
            triage[feat] = ("PROCEED", "fdr_significant_fold_constant")
        else:
            triage[feat] = ("REVISE", "fold_constant")
    elif is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-ledger"></a>
#
# ### 处置台账
#
# 每个候选特征一行，记录处置决定及所有依据度量，使读者可以从文件重新推导决定，而非只能相信现成结论。第 20 章 notebook 会读取九个案例研究的这些文件，并据此构建一张汇总表。

# %%
ledger_rows = []
for feat in all_feature_cols:
    decision, note = triage[feat]
    row = {
        "feature": feat,
        "family": families.get(feat, "other"),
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

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
print("Wrote evaluation/triage_ledger.parquet")
display(triage_ledger.group_by("decision").len().sort("decision"))

# %% [markdown]
# 每个均值背后的逐日序列也会一并写出，保存为按候选特征和日期标识的长表。该序列是台账汇总统计所压缩的证据，也是第 2 节第一张图的绘图数据。

# %%
ic_ts_frames = [
    ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()
]

if ic_ts_frames:
    ic_ts_all = pl.concat(ic_ts_frames)
    ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
    print(f"Wrote evaluation/ic_timeseries.parquet ({len(ic_ts_all):,} rows)")

# %% [markdown]
# 达到 PROCEED 的候选特征、其证据及各自通过的路径。

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

display(
    triage_ledger.filter(pl.col("decision") == "PROCEED")
    .select(
        "feature",
        "family",
        pl.col("ic_mean").round(4),
        pl.col("hac_t").round(2),
        pl.col("fdr_p").round(3),
        "sign_consistency",
        "note",
    )
    .sort(pl.col("ic_mean").abs(), descending=True)
)

# %% [markdown] tags=["results"]
# **初筛处置。** 台账为 51 个候选特征记录了 7 个 PROCEED、42 个 REVISE 和 2 个 STOP。两个 STOP 都是质量标记，未通过的是陈旧度而非覆盖率：它们在每一行上都有值且彼此相同，因此无法据其对标的排序。7 个晋级项都通过探索性路径，因为没有候选特征通过全家族校正——它们分别是标的收益的三个期限、跨式组合自身的 5 交易时段收益，以及三个方差风险溢价量；每一项都在两个验证期内为正，并达到 `IC_THRESHOLD`。
#
# 七项中的两个——`iv_rv_ratio` 及其日内百分位数——平均一致性在四位小数上相同，因为按某个量的百分位排序，等于按该量排序：七列晋级项所代表的证据少于七份。`instr_delta` 是晋级规则无法涵盖的情形。它的平均一致性排名第四，是三个单独通过考虑重叠阈值的候选特征之一，并且两个时期内都为负，因此以 REVISE 状态进入建模章节。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **对单日可用资产排序，而不是一次性对整个样本排序。** 周五在有报价的标的之间作选择的策略，会受益于能正确排列这些标的的量；而将所有标的和日期一并计算的相关性测量的是其他内容，部分反映了市场随时间的变化。此处每项度量都在单个交易日内计算，再跨日平均。
#
# 2. **报告显著性前，先说明头寸持有多久。** 连续多日开仓的头寸会彼此重叠，因此连续的逐日度量不是独立抽样，普通误差范围会过窄。根据配置的持有期推导校正范围，而非手动输入滞后数，才能在持有期变化时继续保持这种联系。
#
# 3. **查看 p 值前，先说明检验了什么。** 候选特征数量及其所针对的标签，决定显著性结论是否可解释。若某项度量仅用于诊断而非决策，就应明确说明，否则检验集合会悄悄扩大。
#
# 4. **晋级数量不等于发现数量。** 筛选是单变量的，因此某个量及其单调变换可能因同一份证据而晋级两次；秩相关完全无法区分二者。第 5 节会展示这种情况；要决定冗余组中保留哪一个，需要同时考察整个特征集合，这由建模章节完成。
#
# 5. **筛选没有晋级任何特征不一定意味着失败；依据稳定性晋级也不代表已确认。** 记录候选特征通过哪条路径，可以避免读者将两种结果混为一谈。
#
# **已知限制。** 整个筛选过程都是单变量的：只在与另一个量结合时才携带信息的特征无法被发现，此处的结果也不能解读为对多个特征共同构建的模型的结论。这里测量的是与结果的关联，并未说明支付期权交易成本后还剩下多少关联；第 16 至 18 章才会衡量这一点。两个验证期足以发现方向变化，却不足以描述关系有多稳定。第二条晋级路径的阈值，是关于哪些结果值得继续研究的判断，而非从数据中推断得到。
#
# **下一步**：[`06_linear`](06_linear.ipynb) 会对完整特征面板拟合惩罚线性模型，不读取此台账；此处的晋级结果用于安排阅读顺序，而非作为模型输入。第 20 章 notebook
# ([`02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb))
# 会同时读取九个案例研究的台账，并据此构建跨案例汇总表。
