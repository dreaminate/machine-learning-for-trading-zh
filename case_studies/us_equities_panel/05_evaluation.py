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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="us-equities-panel-feature-evaluation"></a>
#
# # 美国股票面板：特征评估
#
# [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 构造的每项特征都是候选信号：它或许能帮助预测股票下一交易日收益的排序。本笔记本逐项衡量它们的排序能力，根据尝试数量判断结果有多少可能来自偶然，并为每项特征记录处理决定。
#
# 本笔记本读取两个特征文件、主标签文件，以及 `config/setup.yaml` 中的走步式评估设计。它在 `evaluation/` 中写出两个文件：一份逐特征记录证据和决定的台账，由 [`20_strategy_synthesis/02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb) 读取，用于构建跨案例比较；另一份是生成该台账所用的每日相关性序列。
#
# 逐项评估只是筛选，不是模型。两项单独排序能力较弱的特征可能组合后很强；单独排序良好的特征在已有其他特征进入模型后，也可能没有增量贡献。因此，本阶段生成的是每个候选特征的可审计证据记录，由 [`06_linear`](06_linear.ipynb) 和后续模型笔记本综合权衡。
#
# **学习目标**
#
# - 计算特征对股票下一交易日收益的排序能力：逐日计算所报价股票中的相关性，再对每日相关性求平均。
# - 为平均值建立区间，并考虑相邻交易日的相关性并非独立样本。
# - 根据同时检验的特征数，估算偶然发现的关联数量，并明确这里的尝试数量指什么。
# - 在每个走步式评估期内分别评价特征，以区分只在某一段时期出现的关联和反复出现的关联。
# - 计算各特征分位组的平均收益，判断这种关系是否能被基于排序的策略利用。
# - 找出重复表达同一证据的特征，并为每组保留一项。
#
# **教材对应内容**：第 7 章第 7.3 节（单变量特征-标签评估）和第 7.4 节（搜索记账与多重检验）。
#
# **先修要求**：[`02_labels`](02_labels.ipynb)、
# [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已运行。

# %%
"""美国股票面板：特征评估。

对第 8 章金融特征和第 9 章基于模型的特征，依据主未来收益标签进行单变量筛选；同时控制多重检验、衡量逐折稳定性与冗余，最后为每项特征作出分流决定。"""

import gc
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import load_setup_config, resolve_label_buffer, resolve_label_horizon
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
MAX_SYMBOLS = 0
SEED = 42

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 本笔记本的行为由六项设置决定，且都从 `config/setup.yaml` 读取，而不在此处手工填写，以免评估与后续训练配置不一致。
#
# **主标签**是所有特征要据以评分的未来收益；其**预测周期**是该收益向前覆盖多少个交易日。预测周期还决定另外两项内容。首先，评估必须在**留出期**之前结束；留出期是留作最终一次评估的后续历史区间。评估窗口最后一个交易日作出的决策，必须在留出期开始前就能确定结果，否则筛选就会读取不允许使用的交易日。其次，预测周期决定 C 节标准误的带宽，因为跨多个交易日计算的收益会与下一期重叠，使相邻日度相关性彼此依赖。
#
# **走步式设计**——折数、每折的训练长度和评分长度——决定此处特征评估使用哪些交易日，也决定之后模型验证使用哪些交易日。A 节从标签文件解析该设计；[`04_model_based_features`](04_model_based_features.ipynb) 和模型阶段也从同一来源解析，因此它们所指的第 *k* 折是同一个时间窗口。
#
# **值得计算相关性的最小横截面规模**由本案例研究策略必须填满的仓位决定。`setup.yaml` 的扫描范围包括多空两侧各最多 50 只股票，因此报价股票少于 100 只的交易日上，排序结果无法实际交易，其相关性也不能作为该策略的证据。

# %%
CASE_STUDY_ID = "us_equities_panel"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

DATE_COL = "timestamp"
ENTITY_COL = "symbol"
JOIN_COLS = [DATE_COL, ENTITY_COL]

SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"no label buffer configured for {PRIMARY_LABEL}"
LABEL_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(str(SETUP["evaluation"]["holdout_start"]))
N_SPLITS = SETUP["evaluation"]["n_splits"]
TOP_K_PER_SIDE = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
MIN_CROSS_SECTION = 2 * TOP_K_PER_SIDE

set_global_seeds(SEED)

print(f"Label            {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} session")
print(f"Holdout          opens {HOLDOUT_START}; everything below stops before it")
print(f"Walk-forward     {N_SPLITS} folds of {SETUP['evaluation']['train_size']} training")
print(f"                 scored over {SETUP['evaluation']['val_size']} each")
print(f"Cross-section    at least {MIN_CROSS_SECTION} names quoted, which is both sides of a")
print(f"                 book holding {TOP_K_PER_SIDE} long and {TOP_K_PER_SIDE} short")

# %% [markdown]
# <a id="a-panel-and-the-holdout-seal"></a>
#
# ## A. 面板与留出期封口
#
# <a id="the-sessions-the-folds-are-cut-from"></a>
#
# ### 折划分所依据的交易日
#
# 走步式折包含一个训练窗口和其后用于评分的窗口；各折沿样本向前推进，因此最后一折会在标签允许的范围内尽可能接近留出期。折边界按交易日清单中的位置划定，使用哪份交易日清单就决定了每条边界的位置。
#
# 折划分取自标签文件，并通过 `modeling_fold_boundaries` 生成。[`04_model_based_features`](04_model_based_features.ipynb) 用该函数解析折，连接后另一侧的 `load_modeling_dataset` 也通过该函数解析折。因此，三个阶段按构造就会将折 *k* 对应到同一窗口，而不是依赖彼此约定。

# %%
temporal_scan = pl.scan_parquet(CASE_DIR / "features" / "model_based.parquet")
temporal_names = temporal_scan.collect_schema().names()
temporal_cols = [c for c in temporal_names if c not in JOIN_COLS]
assert "fold" not in temporal_names, (
    "model_based.parquet carries a fold column, which this stage has no key to read it by: "
    "a stock-session is expected to carry one value"
)
sessions = temporal_scan.select(DATE_COL).unique().sort(DATE_COL).collect()[DATE_COL].to_list()
print(f"{len(sessions):,} trading sessions, {sessions[0]} to {sessions[-1]}")

splits = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
for split in splits:
    print(f"  Fold {split['fold']:>2}: scored over {split['val_start']} to {split['val_end']}")

# %% [markdown]
# <a id="one-value-per-session-and-symbol"></a>
#
# ### 每个股票-交易日对应一个值
#
# 基于模型的特征每个股票-交易日只有一个值，因为约束其估计的是重拟合计划，而非交叉验证折：无论之后哪个折选中该行，生成其值的参数都只用更早的交易日拟合。因此无需按折筛选，也无需替换数值——直接读取文件，并断言双列键唯一；若有重复，下面每项统计都会悄然把行数加倍。
#
# 限制到评分窗口并集，仍然会确定后续所有计算覆盖的时间范围。第 8 章的特征在每个交易日都有值；让两组特征使用相同日期，才能比较它们的相关性。没有任何折会评分的交易日会在此处剔除，并打印剔除数量，而不是让连接操作决定。

# %%
val_windows = {int(s["fold"]): (s["val_start"], s["val_end"]) for s in splits}
in_a_scoring_window = pl.any_horizontal(
    [pl.col(DATE_COL).is_between(start, end) for start, end in val_windows.values()]
)
temporal = temporal_scan.filter(in_a_scoring_window).collect()
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "the model-based artifact repeats a session and symbol; a downstream join would multiply rows"
)

covered = temporal[DATE_COL].unique().sort().to_list()
EVAL_START, EVAL_END = covered[0], covered[-1]
uncovered = sum(1 for d in sessions if EVAL_START <= d <= EVAL_END and d not in set(covered))
print(f"Evaluation window {EVAL_START} to {EVAL_END}, {len(temporal):,} rows")
print(f"{len(covered):,} sessions scored, {uncovered} inside the window scored by no fold")

# %% [markdown]
# <a id="where-each-model-based-column-starts"></a>
#
# ### 各个基于模型的特征列从何时开始有值
#
# 拟合特征要等估计窗口结束后才开始有值，因此面板前几年缺失属于正常情况，而评分窗口内缺失则是缺陷。下游无法区分两者——序列加载器会将 null 特征转为零，归一化后即为该特征的均值——所以这里打印评分窗口覆盖率，避免问题留到后续才发现。

# %%
display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "first value": temporal.filter(pl.col(c).is_not_null())[DATE_COL].min(),
                "coverage over the scored window": temporal[c].drop_nulls().len() / temporal.height,
            }
            for c in temporal_cols
        ]
    )
)

# %% [markdown]
# <a id="the-panel"></a>
#
# ### 面板数据
#
# 第 8 章特征和标签都按交易日及股票代码连接到该数据框。两次连接均为内连接，因此只有特征、基于模型的特征和已实现的标签同时存在时，才会评估该行。

# %%
financial_scan = pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
financial_cols = [c for c in financial_scan.collect_schema().names() if c not in JOIN_COLS]
label_scan = pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
label_col = next(c for c in label_scan.collect_schema().names() if c not in JOIN_COLS)

in_window = pl.col(DATE_COL).is_between(EVAL_START, EVAL_END)
eval_panel = (
    financial_scan.filter(in_window)
    .join(temporal.lazy(), on=JOIN_COLS, how="inner")
    .join(label_scan.filter(in_window), on=JOIN_COLS, how="inner")
    .sort(JOIN_COLS)
    .collect()
)
del temporal
gc.collect()

if MAX_SYMBOLS > 0:
    # 使用 `top_entities`，而不是在此按行数本地排序：
    # 行数并列时，此处会任意打破平局，因此缩短运行中评分的五只股票可能不同于
    # 各加载器通过 `apply_max_symbols` 选出的股票；若某只股票仅被一侧选中，
    # 另一侧对应的特征就会为空值。
    keep = top_entities(eval_panel, MAX_SYMBOLS, ENTITY_COL)
    eval_panel = eval_panel.filter(pl.col(ENTITY_COL).is_in(pl.Series(ENTITY_COL, keep).implode()))
    MIN_CROSS_SECTION = min(MIN_CROSS_SECTION, MAX_SYMBOLS)
    print(f"Reduced run: {MAX_SYMBOLS} symbols, cross-section floor {MIN_CROSS_SECTION}")

all_feature_cols = financial_cols + temporal_cols
n_sessions = eval_panel[DATE_COL].n_unique()
print(f"Panel: {len(eval_panel):,} rows, {eval_panel[ENTITY_COL].n_unique():,} symbols")
print(f"       {n_sessions:,} sessions, {len(all_feature_cols)} candidate features")

# %% [markdown]
# <a id="the-seal"></a>
#
# ### 留出期封口
#
# 留出期是后续的一段历史；在选定一个配置之前，研究流程中的任何环节都不得读取它。若特征筛选使用的数据延伸到了留出期，就等于在原本计划之前提前消耗了留出期。
#
# 检查条件针对标签的终点，而非作出决策的日期。若决策在面板最后一个交易日作出，评分所用收益要在向前经过标签预测周期后才确定，因此必须确保作为标签终点的那个更晚交易日仍早于边界。按面板自己的交易日清单计数，而非按日历日，才能在周末和市场假日下正确执行检查。

# %%
last_decision = eval_panel[DATE_COL].max()
label_endpoint = sessions[sessions.index(last_decision) + LABEL_HORIZON]
assert label_endpoint < HOLDOUT_START, (
    f"the last decision session {last_decision} is scored by a return resolving "
    f"{label_endpoint}, on or after the holdout opening {HOLDOUT_START}"
)
print(f"Last decision {last_decision}, its return resolves {label_endpoint}")
print(f"Holdout opens {HOLDOUT_START}; nothing below reads a session on or after it")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板中的横截面规模
#
# 下文的统计量都是在单个交易日上、跨当日有报价的股票计算的，因此这些统计量的可靠程度取决于当日报价的股票数。该数量并不固定：本股票池由价格和成交额条件筛选而来，上市股票数和通过筛选的股票数都会随市场变化。一千只股票上的相关性与两千五百只股票上的相关性精度不同，这一点会从图中体现出来。

# %%
per_session = eval_panel.group_by(DATE_COL).len().sort(DATE_COL)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.fill_between(
    per_session[DATE_COL].to_list(),
    per_session["len"].to_list(),
    color=COLORS["blue"],
    alpha=0.85,
    linewidth=0,
)
ax.axhline(MIN_CROSS_SECTION, color=COLORS["copper"], linewidth=1.0, linestyle="--")
ax.set_ylabel("Names quoted")
ax.set_ylim(0, None)
add_message_title(
    ax,
    "The cross-section more than doubles over the evaluation window",
    subtitle=(
        "Eligible names per session; dashed line is the floor below which a session's "
        "correlation is not used"
    ),
)
show_with_alt(
    fig,
    "Filled area chart of the number of eligible stocks per trading session across the "
    "evaluation window. The count starts near one thousand, dips and recovers over the "
    "period, and ends more than twice as high. A dashed horizontal line near the bottom "
    "marks the minimum cross-section, which no session falls below.",
)

# %% [markdown]
# <a id="the-candidates-by-construction"></a>
#
# ### 候选特征的构成
#
# 在开始衡量之前，另一个值得先看的问题是候选特征都是什么。按特征的计算依据分组，沿用的是 `03_financial_features` 的分类；此处将该分类扩展到基于模型的特征，这些特征按变换命名，而非按输入命名。这些分组有两层用途：第 G 节用它们分析冗余；它们也说明候选特征数会高估被检验的独立想法数。对同一种收益使用多个预测周期，会得到多列特征，但仍只代表一个想法。


# %%
def assign_feature_family(feature_name: str) -> str:
    """从构造方式识别特征所属类别。

    前三条规则用于基于模型的特征；否则仅按输入名称的子字符串分类时，`ffd_log_volume` 会被归入流动性指标，但它其实是分数阶差分序列。其余规则沿用 `03_financial_features` 的分类，使同一特征在两份笔记本中归入相同特征族。先匹配混合特征和交互特征，再匹配它们的组成项，因此由动量排名构成的复合特征仍被归为复合特征。
    """
    family_map = [
        (["wass_"], "regime"),
        (["ffd_"], "fractional_difference"),
        (["garch"], "conditional_volatility"),
        (["composite", "quality_", "spread", "_x_liq", "_x_size"], "composite"),
        (["mom_", "ret_", "skip_recent", "cumret"], "momentum"),
        (["rev_", "reversal", "str_"], "reversal"),
        (["vol_", "rv_", "realized", "natr", "range_", "mdd_"], "volatility"),
        (["sharpe_", "risk_adj"], "sharpe"),
        (["rsi", "macd", "adx", "cci", "stoch", "bb_", "aroon"], "technical"),
        (["sma_", "ema_", "kama_", "dist_from_52w", "trend"], "trend"),
        (["liq", "turnover", "volume", "amihud"], "liquidity"),
        (["size", "mktcap"], "size"),
    ]
    for prefixes, family in family_map:
        if any(p in feature_name.lower() for p in prefixes):
            return family
    return "other"


families = {f: assign_feature_family(f) for f in all_feature_cols}
unfamilied = sorted(f for f, fam in families.items() if fam == "other")
assert not unfamilied, f"features matching no family rule: {unfamilied}"

inventory = (
    pl.DataFrame({"feature": all_feature_cols})
    .with_columns(
        pl.col("feature").replace_strict(families).alias("family"),
        pl.col("feature")
        .replace_strict(
            {f: ("model_based" if f in temporal_cols else "financial") for f in families}
        )
        .alias("built_by"),
    )
    .group_by("family", "built_by")
    .len()
    # 用特征族名称打破平局，否则大小相同的特征族会在不同运行中互换位置，
    # 已提交的表格也就无法复现。
    .sort(["len", "family"], descending=[True, False])
)
display(inventory)

# %% [markdown]
# <a id="b-correctness-screens"></a>
#
# ## B. 正确性检查
#
# 衡量任何关联之前，需要先回答两个不同的问题，并把它们区分开。
#
# 第一，产物是否完整：是否有无穷值、是否存在大到不可能由真实价格变动产生的收益、特征列是否为空。这取决于上游笔记本写出的内容；若此处失败，应回到上游处理。
#
# 第二，在作出决策的时点，各项特征是否可信。两类问题会破坏可信度。**覆盖率**是面板行中该特征有值的比例；若特征只在三分之一的面板行出现，评分使用的就是与其他特征不同、由其自身出现情况筛选出的样本。**陈旧率**是该特征值与同一股票上一交易日相同的行所占比例；很少变化的特征无法重新排列横截面；若数据来自定期发布的来源，它也可能只是在重复上次发布的值，而没有提供新信息。
#
# 同类的另外两项检查——特征时间戳是否对应信息可用时点，以及其掩码是否与标签掩码对齐——会在特征构造阶段处理，见 `03_financial_features` 和 `04_model_based_features`。

# %%
MAX_ABS_RETURN = 1.0
COVERAGE_FLOOR = 0.70
STALENESS_CEILING = 0.50

gate = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col=ENTITY_COL,
    max_abs_return=MAX_ABS_RETURN,
    fail_on_critical=True,
)

# %% [markdown]
# 检查针对 A 节构建的面板运行，因此统计范围内的所有交易日都早于留出期。单日总收益超过 100% 虽然罕见，却是现实中会发生的价格变动——例如小市值股票收到收购要约或出现临床试验结果时——因此检查只报告超过该阈值的行数，不把它们当成脏数据。

# %%
n_rows = len(eval_panel)
n_symbols = eval_panel[ENTITY_COL].n_unique()
coverage = {f: eval_panel[f].drop_nulls().len() / n_rows for f in all_feature_cols}

repeats = eval_panel.select(
    [(pl.col(f) == pl.col(f).shift(1).over(ENTITY_COL)).sum().alias(f) for f in all_feature_cols]
)
staleness = {f: float(repeats[f][0]) / max(n_rows - n_symbols, 1) for f in all_feature_cols}

correctness = {
    f: coverage[f] >= COVERAGE_FLOOR and staleness[f] <= STALENESS_CEILING for f in all_feature_cols
}
evaluable_features = [f for f in all_feature_cols if correctness[f]]
print(f"{len(evaluable_features)} of {len(all_feature_cols)} features clear both screens")

# %%
stopped = [f for f in all_feature_cols if not correctness[f]]
display(
    pl.DataFrame(
        {
            "feature": stopped,
            "coverage": [coverage[f] for f in stopped],
            "staleness": [staleness[f] for f in stopped],
        },
        schema={"feature": pl.String, "coverage": pl.Float64, "staleness": pl.Float64},
    )
)

# %% [markdown]
# <a id="features-with-no-cross-sectional-variation"></a>
#
# ### 横截面内没有变化的特征
#
# 对单个交易日有报价的股票计算秩相关，要求特征在这些股票之间有所不同。部分基于模型的特征描述的是市场而非个股——例如根据整个横截面计算的状态距离、市场级条件波动率——因此某一交易日的所有股票代码都取相同值，相关性也就未定义。
#
# 这些特征并没有损坏。它们是条件变量，模型可以用来判断另一项特征在*何时*有效；但它们无法计算横截面相关性。因此，这里将它们单独列出，并把排除原因写入台账。

# %%
cs_std = eval_panel.group_by(DATE_COL).agg([pl.col(f).std().alias(f) for f in evaluable_features])
date_level_features = {
    f for f in evaluable_features if (cs_std[f].drop_nulls().mean() or 0.0) < 1e-10
}
cs_features = [f for f in evaluable_features if f not in date_level_features]
print(f"Market-level (no cross-sectional variation): {sorted(date_level_features)}")
print(f"{len(cs_features)} features go forward to the correlation")

# %% [markdown]
# <a id="c-univariate-association"></a>
#
# ## C. 单变量关联
#
# **信息系数**是单个交易日上、在有报价的股票之间，特征值与随后收益的秩相关。每个交易日计算一个系数，得到一条时间序列，再对该序列取平均。固定交易日进行横截面比较，才能回答“今天哪只股票更好”这个问题；而每日对横截面排序的策略每天问的正是这个问题。
#
# 这里使用秩相关而非线性相关，因为策略只对股票排序：买入排名靠前的股票、卖空排名靠后的股票。因此，重要的是特征给出的股票顺序，而不是数值本身的形状。
#
# 按构造，这个平均值很小。它是在股票和交易日上取平均，而任何单个交易日上的关系大多是噪声；广度使这类小关系仍可能值得交易，因为可以同时在许多股票上进行彼此独立的下注。评估这个平均值时必须考虑这一点；下一节的区间会量化其不确定性。

# %%
label_frame = eval_panel.select([*JOIN_COLS, label_col])
ic_series = {}
for i, feat in enumerate(cs_features, start=1):
    series = (
        cross_sectional_ic_series(
            eval_panel.select([*JOIN_COLS, feat]),
            label_frame,
            pred_col=feat,
            ret_col=label_col,
            date_col=DATE_COL,
            entity_col=ENTITY_COL,
            min_obs=MIN_CROSS_SECTION,
        )
        .drop_nulls("ic")
        .sort(DATE_COL)
    )
    if len(series) >= N_SPLITS:
        ic_series[feat] = series
    if i % 20 == 0:
        print(f"  {i}/{len(cs_features)} features")
print(f"IC series for {len(ic_series)} features over up to {n_sessions:,} sessions")

# %% [markdown]
# <a id="the-interval-around-the-average"></a>
#
# ### 平均值的区间
#
# 相邻交易日的相关性并非独立样本。基于重叠窗口构造的特征会缓慢变化，因此某交易日特征排序较好之后，更可能接着出现另一个排序较好的交易日；假定独立性的标准误会过窄。Newey-West 估计量根据序列实际表现出的序列相关性扩大区间，其带宽根据标签预测周期确定：以 `h` 个交易日衡量的收益会与之后 `h - 1` 个交易日的收益重叠，因此带宽至少应达到该长度。
#
# 将序列按时间排序后再交给估计量。估计量按输入顺序读取数值；顺序错误时，带宽就失去含义。

# %%
ic_stats = {
    feat: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON)
    for feat, series in ic_series.items()
}
by_abs_ic = sorted(ic_stats, key=lambda f: abs(ic_stats[f]["mean_ic"]), reverse=True)
print(f"Newey-West bandwidth: {ic_stats[by_abs_ic[0]]['effective_lags']} sessions")

# %% [markdown]
# <a id="the-daily-series-kept"></a>
#
# ### 保留逐日序列
#
# 上文的平均值会进入台账，但逐日序列本身更能显示该平均值代表的是持续的小幅优势，还是仅由某个表现好的年份带来。该序列会写出并重新读入，供下图使用；这也是检查文件是否包含笔记本所认为内容的最简便方式。

# %%
pl.concat(
    [series.with_columns(pl.lit(feat).alias("feature")) for feat, series in ic_series.items()]
).write_parquet(EVAL_DIR / "ic_timeseries.parquet")
ic_ts = pl.read_parquet(EVAL_DIR / "ic_timeseries.parquet")
print(f"Wrote evaluation/ic_timeseries.parquet: {len(ic_ts):,} rows read back")

# %% [markdown]
# 下图按四种主要构造各选出关联最强的一项特征，而不是选择平均值最大的四项特征；在这个面板上，后者是对同一种波动率排序的四种写法，画出来会是重复的四条线。
#
# 上方面板按一年交易日平滑每条序列，与一折的长度相同。原始日相关性在一周内就可能覆盖其大部分取值范围，直接画成折线难以阅读。应观察曲线是否始终位于零的一侧，还是会穿过零：关系只在某一阶段出现的特征会先有尖峰、之后趋于平缓；反复出现的关系则会在整个窗口内保持相近水平。
#
# 下方面板在同一个平均值上展示三个区间。朴素区间假定交易日彼此独立；Newey-West 区间考虑序列相关；区块自助法则重抽连续交易日组成的区段，而不假定序列相关具有某一种特定形式。三个区间不一致时，朴素区间最不可信。

# %%
ROLLING_SESSIONS = 252
leaders: list[str] = []
for feat in by_abs_ic:
    if families[feat] not in {families[f] for f in leaders}:
        leaders.append(feat)
    if len(leaders) == 4:
        break
leader_series = {f: ic_ts.filter(pl.col("feature") == f).sort(DATE_COL) for f in leaders}
uncertainty = {
    f: compute_ic_uncertainty(s, horizon=LABEL_HORIZON, ic_col="ic", seed=SEED)
    for f, s in leader_series.items()
}
print("Leading feature of each construction: " + ", ".join(leaders))

# %%
fig, (ax_series, ax_ci) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], layout="constrained")
for feat, color in zip(leaders, ("blue", "copper", "amber", "neutral"), strict=False):
    s = leader_series[feat]
    ax_series.plot(
        s[DATE_COL].to_list(),
        s["ic"].rolling_mean(ROLLING_SESSIONS).to_list(),
        color=COLORS[color],
        linewidth=1.3,
        label=feat,
    )
zero_line(ax_series)
ax_series.set_ylabel("Rank correlation")
ax_series.margins(y=0.30)
ax_series.legend(fontsize=8, frameon=False, ncol=len(leaders), loc="lower center")

for row, feat in enumerate(leaders):
    u = uncertainty[feat]
    for offset, lo, hi, color in (
        (0.24, u["ci_naive_lower"], u["ci_naive_upper"], "recede"),
        (0.0, u["ci_hac_lower"], u["ci_hac_upper"], "blue"),
        (-0.24, u["ci_boot_lower"], u["ci_boot_upper"], "copper"),
    ):
        ax_ci.plot([lo, hi], [row + offset] * 2, color=COLORS[color], linewidth=3)
    ax_ci.plot(u["mean_ic"], row, marker="o", markersize=5, color=COLORS["blue"], zorder=3)
zero_line(ax_ci, axis="x")
ax_ci.set_yticks(range(len(leaders)), leaders, fontsize=8)
ax_ci.invert_yaxis()
ax_ci.set_xlabel("Mean rank correlation, with naive, Newey-West and bootstrap intervals")

add_message_title(
    ax_series,
    "A one-session edge is a slow drift, not an episode",
    subtitle=f"Rank correlation with the next session's return, {ROLLING_SESSIONS}-session mean",
)
add_message_title(
    ax_ci,
    "All three intervals stay clear of zero, and agree on where it is",
    subtitle="Naive, Newey-West and block-bootstrap intervals on the same average",
)
show_with_alt(
    fig,
    "Two stacked panels. The upper panel plots year-smoothed daily rank correlations for "
    "the leading feature of each of four constructions, with a zero reference line; the "
    "curves drift within a narrow band and cross zero only occasionally. The lower panel "
    "shows, for the same four features, the average correlation as a point with three "
    "horizontal intervals around it - naive, Newey-West and block bootstrap - all of "
    "similar width and all on the same side of zero.",
)

# %% [markdown]
# <a id="d-fold-stability"></a>
#
# ## D. 逐折稳定性
#
# 跨 16 年计算出的一个平均值，可能来自始终存在的关系，也可能只在三年内成立、其余时间没有；这两种情况需要不同的决策。逐个走步式折评分可以将它们区分开。
#
# 汇总指标包括跨折中位数、四分位距、最高和最低折，以及各折与特征自身方向一致的频率。最后一项必须以特征本身的符号方向为准：若某特征给股票的排序方向相反，它和方向正确的特征一样有用，因为策略可以按任一方向排序；因此，若只统计正相关的折，一个始终稳定的反向预测特征就会得零分。基于同一原因，值得关注的是最不利于该方向的折；对负向预测特征而言，这是相关性最高的折。
#
# 某一折只有在特征实际覆盖了足够多的该折交易日时，才计入上述统计；覆盖率门槛与 B 节对整个面板使用的门槛相同。某特征若只在一折的十分之一交易日上有值，仍可计算该折的均值；若让它与覆盖完整的折同等投票，稳定性得分就会部分反映覆盖率。
#
# 第 H 节之后应用于该得分的门槛是五折中至少三折方向一致，与第 7 章分流表设定的水平相同：门槛足够高，使在一半折中反转方向的特征无法通过；也足够低，不会因为一个不利状态就淘汰其他时期重复出现的关系。

# %%
SIGN_CONSISTENCY_FLOOR = 0.60
sessions_per_fold = {
    fold: eval_panel.filter(pl.col(DATE_COL).is_between(start, end))[DATE_COL].n_unique()
    for fold, (start, end) in val_windows.items()
}

fold_stats = {}
for feat, series in ic_series.items():
    fold_ics = []
    for fold, (start, end) in val_windows.items():
        window = series.filter(pl.col(DATE_COL).is_between(start, end))
        if window.height >= max(1, COVERAGE_FLOOR * sessions_per_fold[fold]):
            fold_ics.append(float(window["ic"].mean()))
    if not fold_ics:
        continue
    median_ic = float(np.median(fold_ics))
    direction = 1.0 if median_ic >= 0 else -1.0
    # 最差折、最佳折和符号一致性都以特征自身的方向为准。
    fold_stats[feat] = {
        "n_folds": len(fold_ics),
        "fold_ics": fold_ics,
        "median_fold_ic": median_ic,
        "fold_iqr": float(np.subtract(*np.percentile(fold_ics, [75, 25]))),
        "worst_fold_ic": min(fold_ics, key=lambda ic: ic * direction),
        "best_fold_ic": max(fold_ics, key=lambda ic: ic * direction),
        "sign_consistency": sum(1 for ic in fold_ics if ic * direction > 0) / len(fold_ics),
    }
n_stable = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_FLOOR)
print(f"{len(fold_stats)} features scored fold by fold; {n_stable} hold their own direction")
print(f"in at least {SIGN_CONSISTENCY_FLOOR:.0%} of the folds they were scored on")

# %% [markdown]
# 图中每行是一项特征，每个点代表一个折；展示的是中位数最大的特征。观察横向分布：一行分布紧密，说明特征在各时期表现相近；若其中一个点远离其他点，则该特征的平均表现可能由单个折带动。短横线表示中位数，空心圆表示最不利于特征自身方向的折；对负向预测特征而言，该折是相关性最高的折，而不是最低的折。

# %%
ranked = sorted(fold_stats, key=lambda f: abs(fold_stats[f]["median_fold_ic"]), reverse=True)[:18]
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row, feat in enumerate(ranked):
    s = fold_stats[feat]
    ax.scatter(
        s["fold_ics"], [row] * s["n_folds"], s=14, color=COLORS["recede"], zorder=2, linewidths=0
    )
    ax.plot([s["median_fold_ic"]] * 2, [row - 0.3, row + 0.3], color=COLORS["blue"], linewidth=2)
    ax.scatter(
        s["worst_fold_ic"],
        row,
        s=34,
        facecolors="none",
        edgecolors=COLORS["copper"],
        linewidths=1.1,
        zorder=3,
    )
zero_line(ax, axis="x")
ax.set_yticks(range(len(ranked)), ranked, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Fold mean rank correlation")
add_message_title(
    ax,
    "Most features change size across folds, and several change direction",
    subtitle="One dot per walk-forward fold; bar is the median, circle the fold most against it",
)
show_with_alt(
    fig,
    "Strip plot with one row per feature and one dot per walk-forward fold, showing each "
    "fold's mean rank correlation. Rows are ordered by the absolute median. A vertical bar "
    "marks each feature's median and an open circle marks the fold running furthest against "
    "its direction. Most rows spread "
    "across a range several times the width of their median, and many straddle the zero "
    "reference line.",
)

# %% [markdown]
# <a id="e-shape"></a>
#
# ## E. 收益形态
#
# 秩相关说明排序包含信息，却没有说明收益沿排序如何分布。若策略做多排名前五分位、做空后五分位，那么两端必须确实是收益最高和最低的组：若中间五分位收益最高，该特征虽然包含真实信息，这种特定策略却无法获取它。
#
# 每个交易日都在当日有报价的股票中划分五分位组，原因与采用横截面相关相同：决定股票所属分位组的边界由它当天参与竞争的股票决定，因此最高分位只表示“今天排名靠前”，不表示其他含义。
#
# 每个分位组中取平均的是相对于当日市场平均收益的收益，而非原始收益。所有特征的所有分位组都包含市场漂移；原始水平会在图上形成五根高度几乎相同的柱，掩盖多空组合实际获取的唯一部分：分位组之间的收益差。
#
# 每项均值计算两次：先计算某个交易日内一个分位组中股票的平均收益，再对各交易日取平均，这样无论当日报价多少股票，每个交易日都只计一次。这既符合策略的收益计算方式——它每个交易日调仓，并对每个分位组等权持仓——也让收益形态与上文逐日计算、再跨日平均的相关性保持可比。
#
# 单调性得分是分位组编号与其平均收益之间的秩相关：收益随分位组逐级上升时为 1，逐级下降时为 -1，在中间反转时接近 0。
#
# 同一特征的该得分可能与信息系数符号相反，这正是本节存在的原因。相关性基于收益的秩计算，因此衡量股票超过相邻股票的频率；收益形态基于收益水平计算，因此受幅度影响。某特征挑出的股票可能更常小幅亏损，却在获胜时赢得更多，于是相关性为负、收益形态向上；按该特征排序的多空组合赚取的是收益形态所示结果，而不是相关性所示结果。

# %%
N_QUANTILES = 5
profiles = {}
for feat in by_abs_ic:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
        demean_within_date=True,
    )
    if profile is None:
        continue
    profiles[feat] = {
        "means": profile.means,
        "spread": profile.spread,
        "monotonicity": profile.monotonicity,
    }
monotonicity_scores = {f: p["monotonicity"] for f, p in profiles.items()}
disagree = [
    f
    for f in profiles
    if np.sign(profiles[f]["monotonicity"]) != np.sign(ic_stats[f]["mean_ic"])
    and profiles[f]["monotonicity"] != 0
]
print(f"Quintile profile for {len(profiles)} features, assigned within each session")
print(f"{len(disagree)} of them slope against the sign of their own correlation, led by")
print(", ".join(disagree[:4]))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"], sharex=True, sharey=True)
for ax, feat in zip(axes.ravel(), leaders, strict=False):
    means = profiles[feat]["means"]
    ax.bar(
        range(1, len(means) + 1),
        [m * 1e4 for m in means],
        color=[COLORS["copper"] if m < 0 else COLORS["blue"] for m in means],
        width=0.7,
    )
    zero_line(ax)
    ax.annotate(
        feat,
        xy=(0.03, 0.88),
        xycoords="axes fraction",
        fontsize=8,
        color=COLORS["neutral"],
    )
    ax.set_xticks(range(1, len(means) + 1))
for ax in axes[-1]:
    ax.set_xlabel("Feature quintile, lowest to highest")
for ax in axes[:, 0]:
    ax.set_ylabel("Excess return (bp)")
add_message_title(
    axes[0, 0],
    "The strongest ranking feature moves the mean return the other way",
    subtitle="Next-session return against the session average, by within-session quintile",
)
show_with_alt(
    fig,
    "Four small bar charts, one per feature, each showing the average next-session return "
    "relative to the session's own average, in basis points, for stocks in each of five "
    "quintiles of that feature. Quintiles are assigned within each session and bars are "
    "coloured by sign against a zero reference line. Three panels slope steadily across a "
    "few basis points; the panel for the feature with the largest rank correlation is much "
    "flatter and rises where that correlation is negative.",
)

# %% [markdown]
# <a id="f-search-accounting-and-multiple-testing"></a>
#
# ## F. 搜索记账与多重检验
#
# 上文的每项关联都是通过检视数据发现的。候选特征足够多时，有些特征会偶然与标签相关；逐项查看某个特征的 p 值，并未考虑同时尝试的其他特征。因此，在判定显著之前必须先声明尝试数量；这里的数量是达到可计算相关性这一步的特征数，而非通过筛选的特征数。
#
# 这里的搜索范围较窄，也应明确说明：一个标签、一个预测周期、一种相关性计算方法，没有扫描阈值或窗口。多重检验仅来自同时评估多项特征。
#
# Benjamini-Hochberg 程序控制**错误发现率**：在其判定为显著的特征中，预期有多少比例其实并不显著。这与控制至少出现一个假阳性的概率不同，且保证刻意较弱——在此阶段，漏掉真实特征的代价高于多带入一项特征；后续模型还会再次筛选。

# %%
FDR_ALPHA = 0.05
searched = list(ic_stats)
p_values = [ic_stats[f]["p_value"] for f in searched]
fdr = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)
fdr_significant = {f for f, r in zip(searched, fdr["rejected"], strict=True) if r}
fdr_by_feature = dict(zip(searched, (float(p) for p in fdr["adjusted_p_values"]), strict=True))

eval_summary = pl.DataFrame(
    {
        "feature": searched,
        "source": ["model_based" if f in temporal_cols else "financial" for f in searched],
        "ic_mean": [ic_stats[f]["mean_ic"] for f in searched],
        "hac_se": [ic_stats[f]["hac_se"] for f in searched],
        "hac_t": [ic_stats[f]["t_stat"] for f in searched],
        "hac_p": p_values,
        "fdr_p": list(fdr["adjusted_p_values"]),
        "fdr_sig": list(fdr["rejected"]),
        "naive_t": [ic_stats[f]["naive_t_stat"] for f in searched],
    }
).sort(pl.col("ic_mean").abs(), descending=True)

n_naive = sum(1 for p in p_values if p < FDR_ALPHA)
print(f"Searched set: {len(searched)} features, one label, one horizon")
print(f"  significant one at a time: {n_naive}")
print(f"  significant after the false-discovery correction: {int(fdr['n_rejected'])}")

# %% [markdown]
# 上方面板按关联强度排列特征，并用阴影标出多重检验校正后仍被判为发现的特征。特征名称较长，因此使用横向条形图；按绝对值排序，是因为负相关和正相关都可利用：策略可以按任一方向排序。
#
# 下方面板对应 C 节的诊断：展示每项特征在考虑序列相关性前后的 t 统计量。落在对角线上的点表示该特征的日相关性近似独立，因此扩大带宽没有降低其 t 统计量。若点被拉向横轴，则说明表面上的显著性可能来自持续性，而非更多证据。

# %%
SHOWN_FEATURES = 20
top = eval_summary.head(SHOWN_FEATURES)
fig, (ax_bar, ax_t) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [2, 1]},
    layout="constrained",
)
ax_bar.barh(
    range(len(top)),
    top["ic_mean"].to_list(),
    color=[COLORS["blue"] if s else COLORS["recede"] for s in top["fdr_sig"].to_list()],
    height=0.75,
)
ax_bar.set_yticks(range(len(top)), top["feature"].to_list(), fontsize=7)
ax_bar.invert_yaxis()
zero_line(ax_bar, axis="x")
ax_bar.set_xlabel("Mean rank correlation")

ax_t.scatter(
    eval_summary["naive_t"].to_list(),
    eval_summary["hac_t"].to_list(),
    s=18,
    color=[COLORS["blue"] if s else COLORS["recede"] for s in eval_summary["fdr_sig"].to_list()],
    linewidths=0,
)
limit = 1.1 * max(
    eval_summary["naive_t"].abs().max() or 1.0, eval_summary["hac_t"].abs().max() or 1.0
)
ax_t.plot([-limit, limit], [-limit, limit], color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax_t.set_xlabel("t-statistic assuming independent sessions")
ax_t.set_ylabel("Allowing for\nserial correlation")

add_message_title(
    ax_bar,
    "The largest associations all survive the correction",
    subtitle="Mean rank correlation with the next session's return, largest first",
)
add_message_title(
    ax_t,
    "A one-session label leaves almost nothing for the wider bandwidth to remove",
    subtitle="Each point one feature; the dashed line is where the two agree",
)
show_with_alt(
    fig,
    "Two stacked panels. The upper panel is a horizontal bar chart of the twenty "
    "features with the largest average rank correlation, positive and negative, shaded "
    "where the feature survives the false-discovery correction; every bar shown is shaded. "
    "The lower panel is a scatter of each feature's t-statistic computed assuming "
    "independent sessions against the same statistic allowing for serial correlation, with "
    "a dashed diagonal; the points sit on the diagonal.",
)

# %%
print(f"Candidates                        {len(all_feature_cols)}")
print(f"Clear coverage and staleness      {len(evaluable_features)}")
print(f"  of those, market-level only     {len(date_level_features)}")
print(f"Have a cross-sectional IC         {len(ic_stats)}")
print(f"Significant one at a time         {n_naive}")
print(f"Significant after the correction  {int(fdr['n_rejected'])}")
print(
    f"Largest association               {eval_summary['feature'][0]} "
    f"at {eval_summary['ic_mean'][0]:+.4f}"
)
print(
    f"Cross-section                     {per_session['len'].min():,} to "
    f"{per_session['len'].max():,} names"
)

# %% [markdown] tags=["results"]
# 71 项候选特征中，70 项通过覆盖率和陈旧率检查。其中 5 项只随时间变化，无法计算横截面相关性，因此实际检验 65 项。逐项检验时有 48 项显著；对同样的 65 项控制错误发现率后，仍有 46 项显著。面板中关联最大的是 vol_zscore，值为 -0.0173；对应横截面的股票数从 1,024 到 2,692 不等。

# %% [markdown]
# <a id="g-redundancy-and-families"></a>
#
# ## G. 冗余与特征族
#
# 候选清单很长，不代表有很多彼此独立的证据。基于相同价格计算的 21 交易日收益和 42 交易日收益会一同变化；一项特征与其横截面排名也会完全同步。把每项特征都当成独立发现，会高估面板包含的信息量；这也夸大了 F 节的校正，因为校正被告知要控制这么多项相互独立的检验。
#
# 先衡量最明显的一类冗余，因为秩相关无法识别它。若两项特征在某交易日给股票的排序完全相同——例如收益及其排名、波动率及其 z 分数——它们的信息系数不只是接近，而是精确到最后一位都相同。

# %%
identical = (
    pl.DataFrame({"feature": list(ic_stats), "ic_mean": [s["mean_ic"] for s in ic_stats.values()]})
    .group_by("ic_mean")
    .agg(pl.col("feature").sort())
    .filter(pl.col("feature").list.len() > 1)
    .sort("ic_mean")
)
print(f"{len(identical)} groups of features share a mean correlation exactly:")
for row in identical.iter_rows(named=True):
    print(f"  {row['ic_mean']:+.6f}  {' = '.join(row['feature'])}")

# %% [markdown]
# 一般情形需要实际衡量。下方的**相关性聚类**按特征间的共同变化程度分组，并在每组中选一项代表其余特征：先选跨折相关性中位数最高者，若相同，则选各折相关性分歧较小者。这两个指标都来自 D 节；选择结果会写入台账，以便读者查看哪项特征作为代表保留、哪些特征因此被移除。成为代表本身并不意味着通过筛选；它仍须在 H 节获得自己的处理决定。
#
# 相关性在抽样交易日而非整个面板上计算。在七百万行和几十万行样本上计算两项特征的秩相关，结果会在小数点后第四位出现差异；真正值得采取行动的是接近 1 的特征对。

# %%
REDUNDANCY_CUT = 0.70
SAMPLE_TARGET = 200
step = max(1, n_sessions // SAMPLE_TARGET)
sampled = eval_panel[DATE_COL].unique().sort()[::step]
corr = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sampled.implode()))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)
pairs = [
    (a, b, float(corr.loc[a, b]))
    for i, a in enumerate(corr.columns)
    for b in corr.columns[i + 1 :]
    if abs(corr.loc[a, b]) > REDUNDANCY_CUT
]
pairs.sort(key=lambda p: -abs(p[2]))
print(f"{len(pairs)} feature pairs correlate above {REDUNDANCY_CUT:.2f}")
print(f"measured on {len(sampled)} sampled sessions")

# %% [markdown]
# 聚类会将这些特征对归为各组。两项特征的相关系数绝对值接近 1 时，它们彼此接近，因此以 `1 - |correlation|` 作为距离；在与特征对计数相同的阈值处截断层次树，就能让分组与特征对计数回答同一个问题。

# %%
distance = 1.0 - corr.abs().to_numpy()
np.fill_diagonal(distance, 0.0)
labels = hierarchy.fcluster(
    hierarchy.linkage(squareform(distance, checks=False), method="average"),
    t=1.0 - REDUNDANCY_CUT,
    criterion="distance",
)
clusters: dict[int, list[str]] = {}
for feat, cluster_id in zip(corr.columns, labels, strict=True):
    clusters.setdefault(int(cluster_id), []).append(feat)


def fold_standing(feature: str) -> tuple[float, float]:
    """按簇内成员排序：先看跨折相关性中位数，优先较高者；再看稳定性，优先较稳定者。"""
    stats = fold_stats.get(feature)
    if stats is None:
        return (0.0, 0.0)
    return (abs(stats["median_fold_ic"]), -stats["fold_iqr"])


representative_of = {
    member: max(members, key=fold_standing) for members in clusters.values() for member in members
}
redundant = {f for members in clusters.values() for f in members if len(members) > 1}
n_multi = sum(1 for members in clusters.values() if len(members) > 1)
print(f"{len(clusters)} clusters, {n_multi} of them holding more than one feature")
print(f"{len(redundant)} features share a cluster; one of each is kept to stand for it")

# %% [markdown]
# 图中展示相关性最强的特征对，而非完整矩阵。六十多行、六十多列的矩阵大部分为空，刻度标签也会小到无法阅读；本节要回答的是哪些具体特征对彼此重复。图中列出每对的两个特征，并在它们之后标明所属聚类保留的代表特征。该代表往往不是这两个成员中的任一个，因为一个聚类通常包含的不止一对特征。

# %%
SHOWN_PAIRS = 20
shown_pairs = pairs[:SHOWN_PAIRS]
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    range(len(shown_pairs)),
    [r for _, _, r in shown_pairs],
    color=[COLORS["blue"] if r > 0 else COLORS["copper"] for _, _, r in shown_pairs],
    height=0.75,
)
ax.set_yticks(
    range(len(shown_pairs)),
    [f"{a} + {b}" for a, b, _ in shown_pairs],
    fontsize=7,
)
# 保留的特征写在每一行右侧的空白区域，不放入刻度标签。
# 若同时显示 20 个标签，y 轴会超出图幅；
# 随后 constrained layout 会报告渲染页面中的坐标轴收缩至零。
for i, (a, _, r) in enumerate(shown_pairs):
    ax.annotate(
        f"keeps {representative_of[a]}",
        xy=(-0.03 if r > 0 else 0.03, i),
        ha="right" if r > 0 else "left",
        va="center",
        fontsize=6.5,
        color=COLORS["neutral"],
    )
ax.invert_yaxis()
zero_line(ax, axis="x")
ax.set_xlabel("Rank correlation between the two features")
add_message_title(
    ax,
    "Redundancy is one signal rewritten, not two signals agreeing",
    subtitle="Strongest correlated feature pairs, with the feature their cluster keeps",
)
show_with_alt(
    fig,
    "Horizontal bar chart of the twenty most strongly correlated feature pairs, coloured "
    "by the sign of the correlation. Each row names both members of the pair and the "
    "feature kept to represent their cluster. Almost every bar reaches beyond plus or "
    "minus nine tenths, and the pairs are returns against their own ranks or risk-adjusted "
    "forms, and moving averages against each other.",
)

# %% [markdown]
# <a id="h-triage-and-handoff"></a>
#
# ## H. 分流与交接
#
# 每项特征会得到三种处理决定之一，并且先说明规则再应用。
#
# 有两种方式可以纳入后续阶段。第一种是 F 节的多重检验校正：校正后仍将关联判定为发现，说明关联强度足够。第二种是**探索通道**；明确称其为探索很重要。它会纳入关联强度一般、但在各折中方向稳定的特征，理由是折间稳定性提供了单个 t 统计量无法包含的证据，而且此阶段的筛选应当给建模笔记本提供候选菜单。通过该通道纳入的特征尚未得到确认；台账会记录触发的是哪条通道，使读者能够区分二者。
#
# 探索通道主要是为本案例研究之外的情形设置的：在横截面较窄时，多重检验校正可能严格到让候选菜单为空。该通道的门槛直接取自面板而非人为设定——即获得关联估计值的候选特征的关联强度中位数——因此，通过它纳入的特征至少与典型候选特征同样相关，并且在多数折中保持方向一致。该通道是否触发是数据本身的结果，可从下方的漏斗图读取。

# %%
evaluated_ics = [abs(s["mean_ic"]) for s in ic_stats.values()]
IC_EXPLORATION_FLOOR = float(np.median(evaluated_ics)) if evaluated_ics else 0.0
print(f"Exploration route: |correlation| at least {IC_EXPLORATION_FLOOR:.4f}")
print(f"and direction held in {SIGN_CONSISTENCY_FLOOR:.0%} of folds")

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
    elif feat in date_level_features:
        triage[feat] = ("REVISE", "no_cross_sectional_variation")
    elif feat not in ic_stats:
        triage[feat] = ("REVISE", "insufficient_sessions")
    elif feat in fdr_significant:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif (
        fold_stats.get(feat, {}).get("sign_consistency", 0.0) >= SIGN_CONSISTENCY_FLOOR
        and abs(ic_stats[feat]["mean_ic"]) >= IC_EXPLORATION_FLOOR
    ):
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-ledger"></a>
#
# ### 台账
#
# 每项候选特征占一行，记录处理决定及其证据：关联及校正后的 p 值、逐折汇总、计算过的收益形态得分、两项筛选指标、特征族和聚类代表。策略综合笔记本会读取全部九个案例研究写出的文件，并据此构建跨案例比较；此处少一列，汇总中就会缺少一列。

# %%
ledger = pl.DataFrame(
    [
        {
            "feature": feat,
            "family": families[feat],
            "source": "model_based" if feat in temporal_cols else "financial",
            "ic_mean": ic_stats.get(feat, {}).get("mean_ic"),
            "hac_t": ic_stats.get(feat, {}).get("t_stat"),
            "hac_p": ic_stats.get(feat, {}).get("p_value"),
            "fdr_p": fdr_by_feature.get(feat),
            "fdr_sig": feat in fdr_significant,
            "sign_consistency": fold_stats.get(feat, {}).get("sign_consistency"),
            "median_fold_ic": fold_stats.get(feat, {}).get("median_fold_ic"),
            "worst_fold_ic": fold_stats.get(feat, {}).get("worst_fold_ic"),
            "best_fold_ic": fold_stats.get(feat, {}).get("best_fold_ic"),
            "monotonicity": monotonicity_scores.get(feat),
            "coverage": coverage[feat],
            "staleness": staleness[feat],
            "cluster_representative": representative_of.get(feat),
            "decision": triage[feat][0],
            "note": triage[feat][1],
        }
        for feat in all_feature_cols
    ]
)
ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
print(f"Wrote evaluation/triage_ledger.parquet: {len(ledger)} rows")
display(ledger.head(6))

# %% [markdown]
# 各项计数应放在漏斗图中：构造了多少项候选特征、多少项能够评分、多少项通过校正确认，以及加入探索通道后共有多少项被纳入后续阶段。第四根柱与第五根柱之间的差值，恰好就是探索通道在校正之外增加的特征数。

# %%
stage_counts = [
    ("Candidates built", len(all_feature_cols)),
    ("Clear the screens", len(evaluable_features)),
    ("Have a correlation", len(ic_stats)),
    ("Confirmed by the correction", len(fdr_significant)),
    ("Carried forward", sum(1 for d, _ in triage.values() if d == "PROCEED")),
]
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.barh(
    range(len(stage_counts)),
    [n for _, n in stage_counts],
    color=[COLORS["recede"]] * (len(stage_counts) - 1) + [COLORS["blue"]],
    height=0.7,
)
for row, (_, n) in enumerate(stage_counts):
    ax.annotate(
        f"{n}", (n, row), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9
    )
ax.set_yticks(range(len(stage_counts)), [name for name, _ in stage_counts], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Features")
add_message_title(
    ax,
    "The multiplicity correction is where candidates fall, not the screens",
    subtitle="Candidates surviving each step of the screen",
)
show_with_alt(
    fig,
    "Horizontal bar chart of five steps of the screen, from candidates built down to "
    "features carried forward, with the count annotated at the end of each bar. The first "
    "three bars are nearly the same length; the drop happens at the multiplicity "
    "correction, and the last bar matches it exactly because the exploration route "
    "promotes nothing here.",
)

# %%
promoted = ledger.filter(pl.col("decision") == "PROCEED")
print(ledger.group_by("decision").len().sort("decision"))
print(promoted.group_by("note").len().sort("note"))
print(f"Promoted features span {promoted['family'].n_unique()} of {len(set(families.values()))}")
print(f"families; {len(pairs)} screened pairs correlate above {REDUNDANCY_CUT:.2f}")

# %% [markdown] tags=["results"]
# 筛选结果是：46 项特征纳入后续阶段，24 项标记为需要修订，1 项因覆盖率和陈旧率被剔除。纳入的 46 项全部通过错误发现率校正，没有一项通过探索通道；该通道的门槛——获得关联估计值的候选特征的关联强度中位数——在此面板上为 0.0066。纳入的特征涵盖 11 个特征族中的 9 个；通过筛选的候选特征之间有 248 对相关系数高于 0.70。因此，纳入特征的数量明显大于其背后独立想法的数量。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **逐项筛选特征，然后停止。** 此阶段说明哪些候选特征包含有关标签的信息，以及这些信息有多可靠；它不决定用哪组特征训练。彼此重复的两项特征在此都可能通过，之后应由模型在二者间作出选择。
#
# 2. **留出期封口依据标签终点，而非决策日期。** 若在留出期边界处截断面板，最后几项决策仍可能由结果在留出期内才确定的收益评分。按面板实际使用的交易日历计算预测周期，才能确保边界在市场假日期间仍正确。
#
# 3. **横截面广度提高精度，不会增大关联。** 在宽横截面和长历史上平均相关性，可以让小数值周围的区间变窄；这不会让数值本身变大。只报告显著性而不报告关联强度，容易让读者混淆二者。
#
# 4. **用序列相关性校正区间，用搜索范围校正 p 值。** 两种校正针对不同问题：前者因为相邻交易日的相关性不是独立样本，后者因为同时尝试了许多特征。应用其中一种不等于应用另一种；对单交易日标签，前一种校正可能几乎没有影响，后一种仍会起作用。
#
# 5. **根据特征自身的方向衡量逐折稳定性。** 若统计正相关的折数，稳定的反向预测特征会得零分；基于该计数的规则无论其可靠程度多高，都无法将它纳入后续阶段。
#
# 6. **在决策时点内划分分位组，并扣除当日市场均值。** 合并所有日期划分区间，会让其他时期的分布决定本期边界；使用原始收益水平，则会把市场漂移算进每个分位组，掩盖多空组合真正获得的差异。
#
# 7. **候选特征数不等于检验数。** 一项特征与其当日横截面排名会产生精确到最后一位都相同的信息系数，但多重检验校正会把它们当作两项独立检验。阅读校正后的 p 值时，还要对照冗余部分衡量出的重复情况，不能孤立看待。
#
# **已知局限。** 16 个每年一折的窗口适合细致衡量稳定性，却不足以细分市场状态：若某特征在扩张期有效、收缩期无效，图上会表现为逐折零散变化，而非两个清晰状态。冗余聚类依据抽样交易日和特征原始取值之间的相关性，因此识别的是重复构造，而非重复信息。探索通道的门槛随面板变化，因此相同笔记本用于不同股票池时，会通过该通道纳入不同的特征。本筛选还只检查一个标签预测周期，若某特征仅在更长持有期下有关联，此处完全看不到。
#
# **后续**：[`06_linear`](06_linear.ipynb) 将基于这组特征拟合首批模型；[`20_strategy_synthesis/02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb) 会读取此处写出的台账，汇总全部九个案例研究。
