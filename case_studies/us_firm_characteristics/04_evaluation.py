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
# <a id="us-firm-characteristics-feature-evaluation"></a>
#
# # 美国公司特征：特征评估
#
# 上一笔记本构建的面板包含五十多项会计和价格类特征，可作为预测下月收益的候选变量。大多数特征不会产生预测能力，少数可能会；一次性检验所有特征，必然会让一些看似有说服力的结果只是偶然。本笔记本逐项将候选特征与标签比较，记录关联强度及稳定性，根据考察的候选数量对搜索作校正，并为每项候选特征写出一项决策。
#
# 本笔记本不决定策略取舍。一项特征即使能很好地排列公司，与其他特征合用并计入交易成本后仍可能无利可图。策略是否可行由后续模型和回测笔记本评估。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 衡量一项特征按下月收益排序公司的能力：在每个月的交易公司中分别对特征和收益排名，计算两个排名的相关性，再对样本期内各月相关性取平均。
# - 调整该均值的误差区间，以考虑月份之间的相关性；再针对同时检验的特征数量作调整，并说明每项调整所防范的问题。
# - 分别在每个训练和验证期间查看相同关联，以区分贯穿整个样本有效的特征和只在某一小段时期有效的特征。
# - 当两项特征承载相同证据时，根据各自关联的强度和稳定性决定保留哪一项。
# - 将每项特征的决策写入后续笔记本可读取的文件，但不据此决定策略取舍。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件和产物
#
# 第 7 章第 7.3 节介绍如何将单项特征与标签比较；第 7.4 节介绍对大量特征进行搜索会如何影响所得 p 值。第 8 章第 8.6 节补充说明如何从一组近乎相同的特征中保留一个代表。
#
# 读取 [`03_financial_features`](03_financial_features.ipynb) 写出的 57 项特征文件 `features/financial.parquet`；[`02_labels`](02_labels.ipynb) 写出的月度收益文件 `labels/fwd_ret_1m.parquet`；以及声明标签、训练和验证期间、留出期起始日期的 `config/setup.yaml`。
#
# 写出 `evaluation/triage_ledger.parquet`，每项特征一行，包含该特征的决策及其依据。第 20 章的 `20_strategy_synthesis/02_feature_evaluation` 会读取全部九个案例研究的该文件，并将结果汇总为跨案例比较。另写出 `evaluation/ic_timeseries.parquet`，保存逐月相关性序列，供下方汇总使用；保留此文件可在不重新计算的情况下再次读取。两个文件旁边都会生成小型 JSON 记录，包含文件内容摘要、行数以及构建它们所用两个文件的摘要。

# %%
"""美国公司特征：特征评估。"""

import textwrap
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from case_studies.utils.artifact_digest import read_digest, value_digest, write_artifact
from case_studies.utils.feature_engineering import assign_families, families_from_config
from utils.artifact_specs import load_setup_config, resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 表示使用完整股票池；正数表示保留相应数量的公司

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下方所有步骤由九项设置决定；对每项设置，使用者都需要结合自己的数据作出判断。它们在此处统一绑定并以说明文字打印出来，因为若在下方再次填写阈值，同一决策就会有两个来源。
#
# 标签、滚动前推期间以及留出期起始日期都不是由本笔记本决定的：它们从 `config/setup.yaml` 读取，与模型笔记本使用同一文件，因此此处评分所用期间与模型的训练和验证期间一致。

# %%
CASE_STUDY_ID = "us_firm_characteristics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

DATE_COL = "timestamp"
ENTITY_COL = "symbol"
JOIN_COLS = [DATE_COL, ENTITY_COL]
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"

SETUP = load_setup_config(CASE_STUDY_ID)
EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = date.fromisoformat(str(EVAL_CONFIG["holdout_start"])[:10])
N_SPLITS = int(EVAL_CONFIG["n_splits"])

MIN_COVERAGE = 0.70  # 公司月份缺失率超过 30% 的特征不评分
MIN_CROSS_SECTION = 30  # 月内同时有两项数值的公司少于此数时，跳过该月
MIN_IC_MONTHS = 20  # 特征至少需要有 20 个评分月份，才报告其平均值
MIN_FOLD_MONTHS = 5  # 某期间少于 5 个月时，不报告该期间的平均值
FDR_ALPHA = 0.05  # 基于显著性晋级的特征中，允许为假结果的比例
IC_THRESHOLD = 0.01  # 第二条晋级路径要求的最低关联强度
MIN_SIGN_CONSISTENCY = 0.60  # 第二条路径还要求至少 60% 的期间方向一致
REDUNDANCY_CUT = 0.70  # 相关性高于此值时，两项特征视为同一份证据
N_QUANTILES = 5  # 形状诊断中每月划分公司的组数

# %% [markdown]
# 已声明标签是单月收益，因此连续观测之间没有任何窗口重叠。下方 Newey-West 校正接收的是跨度，而非滞后阶数；允许的带宽从 `setup.yaml` 中读取，不在此处手工填写。`labels.horizons` 是另一项量，并非该校正所需的参数：它表示结果在自身时间戳之后还要多久才确定；此面板上的结果期限为零。

# %%
LABEL_NAME = SETUP["labels"]["primary"]
LABEL_PATH = CASE_DIR / "labels" / f"{LABEL_NAME}.parquet"
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, LABEL_NAME, SETUP)
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, LABEL_NAME, SETUP)
LABEL_SPAN_MONTHS = int(str(LABEL_BUFFER).rstrip("Mm"))

# %%
print(
    "Settings\n"
    f"  label                 {LABEL_NAME}, the return over one month\n"
    f"  development period    every month-end before {HOLDOUT_START}\n"
    f"  held-back period      {HOLDOUT_START} to {EVAL_CONFIG['holdout_end']}, unread here\n"
    f"  periods scored        {N_SPLITS} walk-forward training-and-validation splits\n"
    f"  coverage floor        {MIN_COVERAGE:.0%} of firm-months carrying a value\n"
    f"  cross-section floor   {MIN_CROSS_SECTION} firms in a month, or the month is skipped\n"
    f"  months floor          {MIN_IC_MONTHS} scored months, or the characteristic is not\n"
    f"  false-discovery rate  {FDR_ALPHA:.0%} of the promotions made on significance\n"
    f"  association floor     {IC_THRESHOLD} for the second promotion route\n"
    f"  agreement floor       {MIN_SIGN_CONSISTENCY:.0%} of periods, for that same route\n"
    f"  redundancy cut        correlation of {REDUNDANCY_CUT} between two characteristics\n"
    f"  quantile groups       {N_QUANTILES} per month"
)

# %% [markdown]
# <a id="a-panel-and-the-holdout-seal-which-rows-may-be-looked-at"></a>
#
# ## A. 面板与留出期封存：哪些行可以查看
#
# 特征和标签分别保存在两个文件中，每个文件都是每家公司月份一行。二者按公司和月末连接，并要求两侧每行都恰好匹配一次：任一侧若重复出现某个公司月份，就会扩增面板，并抬高此后计算的所有计数和相关系数。
#
# 每个文件旁边都保存其内容摘要。重新计算刚读取文件的摘要，可以确认本笔记本读取的是前序阶段写出的面板版本，而不是留在原处的旧副本。

# %%
features = pl.read_parquet(FEATURES_PATH)
label_df = pl.read_parquet(LABEL_PATH)

features_record = read_digest(FEATURES_PATH)
label_record = read_digest(LABEL_PATH)
assert value_digest(features) == features_record["digest"], "financial.parquet moved"
assert value_digest(label_df) == label_record["digest"], f"{LABEL_NAME}.parquet moved"

CANDIDATES = [c for c in features.columns if c not in JOIN_COLS]
full_panel = features.join(label_df, on=JOIN_COLS, how="inner", validate="1:1")
assert len(full_panel) == len(features) == len(label_df)

# %% [markdown]
# <a id="the-held-back-period"></a>
#
# ### 留出期
#
# 留出期是样本末尾的一段时间，研究中的任何环节都不得查看，以便在从未用于选择的数据上作一次最终测量。下方的所有计数、相关系数和决策都只根据留出期之前的月份计算，并通过断言验证，而不只是在文字中说明。
#
# 必须跨过边界的是标签*已知*的日期，而不是作出决策的日期。通常这两个日期不同；但在此处它们相同：该数据发布将一个月末观测到的特征与随后一个月取得的收益配对，并按收益实际发生的月份标记该行日期。[`02_labels`](02_labels.ipynb) 从数据中确认了这一配对方式，而非直接假定。因此，标记为 2015 年 12 月的行报告的是已在 2015 年 12 月实现的收益；删除日期在留出边界当天或之后的行，就是全部封存操作。

# %%
eval_panel = full_panel.filter(pl.col(DATE_COL) < HOLDOUT_START)
assert eval_panel[DATE_COL].max() < HOLDOUT_START

if MAX_SYMBOLS > 0:
    # `top_entities` 是缩减面板实体轴时使用的统一规则；调用它而非在此重写筛选逻辑，是因为它使用第二排序键。月度公司面板的行数经常相同，若按框架顺序打破平局，当前笔记本与之后缩减同一面板的模型笔记本就可能得到不同结果。
    kept = top_entities(eval_panel, MAX_SYMBOLS, ENTITY_COL)
    eval_panel = eval_panel.filter(pl.col(ENTITY_COL).is_in(pl.Series(ENTITY_COL, kept).implode()))
    MIN_CROSS_SECTION = min(MIN_CROSS_SECTION, MAX_SYMBOLS)

n_rows = len(eval_panel)
n_months = eval_panel[DATE_COL].n_unique()
n_firms = eval_panel[ENTITY_COL].n_unique()

# %% [markdown]
# <a id="the-periods-each-characteristic-is-scored-over"></a>
#
# ### 各特征的评分期间
#
# 第 D 节会分别报告每个滚动前推验证窗口内的关联，因此必须使用与模型笔记本相同的窗口。这里调用 `utils/modeling.py` 使用的同一方法，根据 `config/setup.yaml` 和标签文件自身的日期范围生成窗口，而不是读取其他笔记本碰巧先写出的文件；后者会使本笔记本的期间依赖流程运行顺序。
#
# 滚动前推方案会将历史划分为多个相互重叠的训练窗口，每个训练窗口之后接一个用于评分的验证窗口；窗口从留出期边界向前滚动。每个训练窗口和验证窗口之间相隔一个月，该长度由 `labels.buffer` 声明。这里并非必须保留这段间隔——上节已确认，每行收益在其自身时间戳上就已实现，因此训练行的收益没有尚未确定的部分——但仍将其保留为保守做法。生成器接收的第二项设置 `labels.horizons`，若结果确实延伸到行的时间戳之后，它会缩短最后一个验证窗口；这里同样为零，因此最后一个窗口一直到达留出边界。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
    date_col=DATE_COL,
)
FOLDS = [
    {"fold": int(s["fold"]), "val_start": s["val_start"].date(), "val_end": s["val_end"].date()}
    for s in splits
]
assert len(FOLDS) == N_SPLITS
assert max(f["val_end"] for f in FOLDS) < HOLDOUT_START

print(
    f"Development panel: {n_rows:,} rows, {n_firms:,} firms, {n_months} month-ends "
    f"from {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}\n"
    f"Held back: {len(full_panel) - n_rows:,} rows dated {HOLDOUT_START} or later\n"
    f"Validation windows: {min(f['val_start'] for f in FOLDS)} to "
    f"{max(f['val_end'] for f in FOLDS)}, "
    f"{len(FOLDS)} of them, buffered from training by {LABEL_BUFFER}"
)

# %% [markdown]
# <a id="b-correctness-screens-what-is-in-the-panel-and-what-can-be-trusted"></a>
#
# ## B. 正确性筛查：面板包含什么、哪些内容可信
#
# 在测量任何内容之前，先回答两个问题：候选集合实际包含什么，以及其中哪些成员定义充分、值得测量。
#
# 各家族在 `config/setup.yaml::features.families` 中声明，`03_financial_features` 也依据同一登记表构建矩阵；此处直接读取该声明，而不再抄写一份清单，以免两份清单彼此偏离、最终都无法作为准据。六个家族包含已发布特征：价值、质量、投资、动量、风险，以及一个汇集前五类未覆盖的杠杆、换手率和成本结构指标的剩余家族。其余家族则包含上一笔记本构造的列，并按使用年度会计数据、月度价格数据或二者分类。下方两处分析都要考虑这种分组：同组成员彼此相关，成员较多的组也有更多机会产生显著结果。

# %%
REGISTER = families_from_config(SETUP)
FAMILIES = assign_families(CANDIDATES, REGISTER, strict=True)
pl.Config.set_tbl_rows(len(REGISTER))  # 下表每个家族占一行；全部显示

# %% [markdown]
# 覆盖率表示某项特征至少有一个值的公司月份占比。低于下限的特征会登记决策，但不作测量：在稀疏且分布不均的子样本上计算平均相关性，反映的更多是哪些公司报告了该字段，而非该特征本身。
#
# 此处有意不筛查陈旧值——即同一个值逐月重复。这些特征按底层报表的发布频率更新，因此年度会计比率连续 11 个月重复，正是数据的正常表现。第 7.3 节所列的其余筛查项是时点问题，该问题由 [`02_labels`](02_labels.ipynb) 解决；它确定了每行所带的是哪个月份的收益。

# %%
coverage = {feature: eval_panel[feature].drop_nulls().len() / n_rows for feature in CANDIDATES}
screened = [feature for feature in CANDIDATES if coverage[feature] >= MIN_COVERAGE]

panel_profile = (
    pl.DataFrame(
        {
            "family": [FAMILIES[f] for f in CANDIDATES],
            "feature": CANDIDATES,
            "coverage": [coverage[f] for f in CANDIDATES],
            "released": [not f.startswith(("composite_", "interaction_")) for f in CANDIDATES],
        }
    )
    .group_by("family")
    .agg(
        pl.len().alias("characteristics"),
        pl.col("released").sum().alias("released"),
        pl.col("coverage").min().alias("min_coverage"),
        pl.col("coverage").median().alias("median_coverage"),
    )
    # `group_by` 不保证输出顺序，因此只按一个键排序时，同键值的家族仍会按分组操作碰巧输出的顺序排列，表格便会在不同运行间变序。家族名称用于打破剩余的平局。
    .sort(["characteristics", "family"], descending=[True, False])
)
panel_profile

# %% [markdown]
# 阅读该表时关注两点。先将最低覆盖率与下限比较：若某家族达标，该家族在测量前不会丢弃任何成员，因此下方 p 值所承担的搜索范围就是整个候选集，而非筛选后剩下的子集。再比较已发布列数和总列数：差值就是上一笔记本构造的列数，而非数据发布自带的列数；这也正是第 G 节要考察综合特征是否带来了成员尚未提供的信息。
#
# 面板的股票池并不固定：公司会进入或退出，各月有数据报价的公司数也会随样本期间变化，下方范围会显示这一点。因此，下方统计量都是先按月计算一个相关系数，再跨月取平均；如果将所有行合并计算一个相关系数，横截面较宽的月份就会比稀疏月份更有影响力。

# %%
month_sizes = eval_panel.group_by(DATE_COL).len().sort(DATE_COL)
print(
    f"Firms quoting each month: {month_sizes['len'].min():,} at the thinnest, "
    f"{month_sizes['len'].max():,} at the widest, {month_sizes['len'].median():,.0f} typical\n"
    f"  first month {month_sizes[DATE_COL][0]}: {month_sizes['len'][0]:,} firms\n"
    f"  last month  {month_sizes[DATE_COL][-1]}: {month_sizes['len'][-1]:,} firms\n"
    f"Coverage floor cleared by {len(screened)} of {len(CANDIDATES)} characteristics"
)

# %% [markdown]
# 最后一项检查针对连接后的面板整体进行，而非逐项特征检查：它会查找模型无法使用的数值——无穷值，以及大到不可能是真实月度变动的收益。上限设在数据发布所含最大月度收益之上，因为小公司确实可能在一个月内数倍增长；该检查要捕获的是单位错误或除以接近零的分母，而非厚尾本身。

# %%
MAX_ABS_RETURN = 20.0  # 月度收益上限 2,000%；超出此值属于异常，而非小市值公司的正常波动

quality_report = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=CANDIDATES,
    label_col=LABEL_NAME,
    join_cols=JOIN_COLS,
    asset_col=ENTITY_COL,
    max_abs_return=MAX_ABS_RETURN,
    fail_on_critical=True,
)
assert quality_report["n_critical"] == 0

# %% [markdown]
# <a id="c-univariate-association-does-a-characteristic-carry-information"></a>
#
# ## C. 单变量关联：特征是否承载信息
#
# 每个月计算一个数值：按特征为公司排名，再按它们随后取得的收益排名，并计算当月交易公司中两种排名的秩相关。该数值称为**信息系数**，回答排序策略唯一关心的问题——特征排在前面的公司是否随后表现更好——而不关心收益差距有多大。排名也使其不受宽广股票横截面中少数极端月度收益的影响。
#
# 每月一个相关系数构成一条序列；报告的是样本期内该序列的平均值。若某月同时具有特征值和收益值的公司数低于下限，该月不计入，因为少量配对所得的相关性大多是噪声。有些特征在某些月份没有横截面变化——所有公司的数值都相同——这类月份无法计算相关性，因此会被跳过。

# %%
label_frame = eval_panel.select([DATE_COL, ENTITY_COL, LABEL_NAME])

ic_series: dict[str, pl.DataFrame] = {}
for feature in screened:
    series = (
        cross_sectional_ic_series(
            eval_panel.select([DATE_COL, ENTITY_COL, feature]),
            label_frame,
            pred_col=feature,
            ret_col=LABEL_NAME,
            date_col=DATE_COL,
            entity_col=ENTITY_COL,
            min_obs=MIN_CROSS_SECTION,
        )
        .filter(pl.col("ic").is_not_null() & pl.col("ic").is_finite())
        .sort(DATE_COL)
    )
    if series.height >= MIN_IC_MONTHS:
        ic_series[feature] = series

print(
    f"Scored {len(ic_series)} of {len(CANDIDATES)} characteristics over "
    f"{max(s.height for s in ic_series.values())} months at most"
)

# %% [markdown]
# 不使用普通标准误检验该序列平均值是否为零，因为普通公式假设每个月都是独立抽样；实际月份并不独立：使某项特征本月有效的因素往往下月仍然有效。**Newey-West** 标准误会依据相邻月份共同变动的程度扩大误差区间，以处理这一问题。该方法唯一需要选择的是纳入多少个相邻月份；这里传入的是标签期限，而非手工填写的滞后阶数。标签期限构成下限：若标签跨 h 个期间，连续观测会在其中 h-1 个期间重叠，因此至少要覆盖这么多期。本标签跨一个月且没有重叠，因此下限为零，带宽改由库依据序列长度的经验规则设定。

# %%
ic_stats = {
    feature: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_SPAN_MONTHS)
    for feature, series in ic_series.items()
}
HAC_LAGS = next(iter(ic_stats.values()))["effective_lags"]

summary = pl.DataFrame(
    {
        "feature": list(ic_stats),
        "family": [FAMILIES[f] for f in ic_stats],
        "ic_mean": [ic_stats[f]["mean_ic"] for f in ic_stats],
        "hac_se": [ic_stats[f]["hac_se"] for f in ic_stats],
        "hac_t": [ic_stats[f]["t_stat"] for f in ic_stats],
        "hac_p": [ic_stats[f]["p_value"] for f in ic_stats],
        "naive_t": [ic_stats[f]["naive_t_stat"] for f in ic_stats],
        "n_months": [ic_stats[f]["n_periods"] for f in ic_stats],
    }
).sort(pl.col("ic_mean").abs(), descending=True)

print(
    f"Newey-West bandwidth: {HAC_LAGS} lags, set by the length of the series; "
    "a non-overlapping one-month label requires none\n"
    f"Largest average correlation in absolute value: {summary['ic_mean'][0]:+.4f} "
    f"({summary['feature'][0]})"
)


# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的序列
#
# 从这里开始，后续步骤都会把月度序列汇总成某个数值。汇总结果无法显示两种情况，只有直接查看序列才能发现：平均值可能来自一个短暂阶段，而其余时期几乎持平；关联也可能在样本中途改变方向。因此先绘制序列，再作汇总。
#
# 图中展示三个特征，分别取自关联最强的三个家族，而非总体排名最强的三个特征；否则可能重复绘制同一风险特征。每个均值都配有两类区间。下方检验使用 Newey-West 区间。Bootstrap 区间通过对连续月份的完整区段进行重抽样并重新取平均得到，不对月份间依赖关系作特定公式假设；两种区间若一致，说明公式假设在此处影响不大。


# %%
def leading_per_family(ranked: pl.DataFrame, n: int) -> list[str]:
    """从排名最强的 n 个家族中，各取其关联最强的特征。"""
    leaders = ranked.group_by("family", maintain_order=True).first().head(n)
    return leaders["feature"].to_list()


# %%
SERIES_FEATURES = leading_per_family(summary, 3)
ROLLING_MONTHS = 12

fig, axes = plt.subplots(len(SERIES_FEATURES), 1, figsize=FIGSIZE["grid_3x2"], sharex=True)
for ax, feature in zip(axes, SERIES_FEATURES, strict=True):
    series = ic_series[feature]
    stats = ic_stats[feature]
    bootstrap = compute_ic_uncertainty(series, horizon=LABEL_SPAN_MONTHS, ic_col="ic")
    half_width = 1.96 * stats["hac_se"]
    months = series[DATE_COL].to_list()
    ax.plot(months, series["ic"].to_list(), color=COLORS["recede"], linewidth=0.5)
    ax.plot(
        months,
        series["ic"].rolling_mean(ROLLING_MONTHS, min_samples=ROLLING_MONTHS).to_list(),
        color=COLORS["blue"],
        linewidth=1.2,
        label=f"{ROLLING_MONTHS}-month average",
    )
    ax.axhline(stats["mean_ic"], color=COLORS["amber"], linewidth=1.0, label="average")
    ax.axhspan(
        stats["mean_ic"] - half_width,
        stats["mean_ic"] + half_width,
        color=COLORS["amber"],
        alpha=0.3,
        lw=0,
        label="Newey-West interval",
    )
    ax.axhspan(
        bootstrap["ci_boot_lower"],
        bootstrap["ci_boot_upper"],
        facecolor="none",
        edgecolor=COLORS["copper"],
        hatch="///",
        lw=0.6,
        label="bootstrap interval",
    )
    zero_line(ax)
    ax.set_ylabel(feature, fontsize=8)
axes[0].legend(frameon=False, fontsize=6, ncols=2, loc="upper left")
axes[-1].set_xlabel("Month the ranking is taken on")
add_message_title(
    axes[0],
    "Rolling averages cross zero; the full-sample one does not",
    subtitle="Monthly rank correlation with next month's return",
)
show_with_alt(
    fig,
    "Three stacked time-series panels, one per characteristic. Each shows a noisy monthly "
    "rank correlation, a smoother twelve-month average that crosses zero repeatedly, and a "
    "flat full-sample average with two narrow intervals around it that do not reach zero.",
)

# %% [markdown]
# 每个均值周围的区间相比月度波动很窄，图要说明的正是这种差距。单个月份的相关性几乎不能作为证据；三百个月的相关性取平均后，结果就能与零明显区分。滚动平均值反复穿过零线，既可能代表特征有微弱但持续的优势，也可能代表特征不可靠；第 D 节会区分这两种情形。

# %% [markdown]
# <a id="how-the-characteristics-compare"></a>
#
# ### 特征关联强弱比较
#
# 这些平均值的绝对值较小，这对月度横截面排名而言很正常，本身并非淘汰理由：若每月都在数千家公司中持续取得几个百分点的秩相关，排序能力已相当可观。应将柱形与各自区间比较，而非彼此比较；区间可以说明相邻柱形是否能够区分。

# %%
TOP_RANKED = 20
ranked = summary.head(TOP_RANKED).sort("ic_mean")

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    ranked["feature"].to_list(),
    ranked["ic_mean"].to_list(),
    xerr=[1.96 * se for se in ranked["hac_se"].to_list()],
    color=COLORS["blue"],
    error_kw={"ecolor": COLORS["amber"], "elinewidth": 1.2, "capsize": 2},
)
zero_line(ax, at=0, axis="x")
ax.set_xlabel("Average monthly rank correlation with next month's return")
ax.set_ylabel("Characteristic")
add_message_title(
    ax,
    "The largest associations are negative risk measures",
    subtitle=f"Leading {TOP_RANKED} by size; bars are 95% Newey-West intervals",
)
show_with_alt(
    fig,
    "Horizontal bars of average monthly rank correlation for twenty characteristics, with "
    "error bars. Four risk characteristics extend left of zero to about -0.06 and the rest "
    "extend right to about +0.05; no error bar reaches zero.",
)

# %% [markdown]
# <a id="d-fold-stability-the-same-association-throughout-or-one-episode"></a>
#
# ## D. 折间稳定性：关联贯穿整个时期还是只出现一段时间
#
# 整个开发期的平均值会掩盖关联发生的时间。同一个平均值可能来自每年都略有作用的特征，也可能来自某项特征在二十年间毫无表现、随后十八个月突然表现突出；只有前一种情况值得用于交易。
#
# 因此，将月度序列按滚动前推方案切分为验证窗口，并在每个窗口内分别取平均。结果报告三项汇总：中位窗口、窗口中间一半范围内的差异，以及关联最负的窗口。方向一致性则表示各窗口中方向与该特征总体方向相同的比例，因此持续为负的特征和持续为正的特征可以得到同样高的评分。

# %%
fold_stats: dict[str, dict] = {}
for feature, series in ic_series.items():
    fold_ics = []
    for fold in FOLDS:
        window = series.filter(pl.col(DATE_COL).is_between(fold["val_start"], fold["val_end"]))
        if window.height >= MIN_FOLD_MONTHS:
            fold_ics.append(float(window["ic"].mean()))
    if not fold_ics:
        continue
    overall_positive = ic_stats[feature]["mean_ic"] > 0
    fold_stats[feature] = {
        "fold_ics": fold_ics,
        "n_folds": len(fold_ics),
        "sign_consistency": sum((ic > 0) == overall_positive for ic in fold_ics) / len(fold_ics),
        "median_fold_ic": float(np.median(fold_ics)),
        "fold_iqr": float(np.percentile(fold_ics, 75) - np.percentile(fold_ics, 25)),
        "worst_fold_ic": min(fold_ics),
        "best_fold_ic": max(fold_ics),
    }

print(
    f"Per-window averages for {len(fold_stats)} characteristics over {len(FOLDS)} windows; "
    f"{sum(1 for s in fold_stats.values() if s['sign_consistency'] == 1.0)} point the same "
    "way in every window"
)

# %%
STABILITY_FEATURES = summary.head(15)["feature"].to_list()

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row, feature in enumerate(reversed(STABILITY_FEATURES)):
    stats = fold_stats[feature]
    ax.scatter(
        stats["fold_ics"],
        [row] * stats["n_folds"],
        s=14,
        color=COLORS["recede"],
        zorder=2,
    )
    ax.scatter([stats["median_fold_ic"]], [row], marker="|", s=260, color=COLORS["blue"], zorder=3)
    ax.scatter(
        [stats["worst_fold_ic"]],
        [row],
        marker="o",
        s=26,
        facecolor="none",
        edgecolor=COLORS["copper"],
        zorder=4,
    )
ax.set_yticks(range(len(STABILITY_FEATURES)))
ax.set_yticklabels(list(reversed(STABILITY_FEATURES)))
zero_line(ax, at=0, axis="x")
ax.set_xlabel("Average rank correlation inside one validation window")
ax.set_ylabel("Characteristic")
add_message_title(
    ax,
    "The largest averages are also the steadiest across windows",
    subtitle="One dot per window; bar is the middle, ring the most negative",
)
show_with_alt(
    fig,
    "A strip plot with one row per characteristic. The four rows with the largest averages "
    "keep every dot on one side of zero; most of the remaining rows have dots on both sides. "
    "A vertical bar marks the middle window and an open ring the most negative.",
)

# %% [markdown]
# <a id="e-shape-is-the-relationship-one-a-ranking-can-use"></a>
#
# ## E. 关系形状：排序模型能否利用这种关系
#
# 相关系数说明平均来看排名方向正确，但不能说明这种关系在整个取值范围内是否稳定。一项特征可能让中间组表现最好、两端组表现都差，因此几乎没有秩相关，却仍包含重要信息；要利用这种关系，需要能够表达该形状的模型。
#
# 因此，每个月都**在当月横截面内**按特征将公司分为五个等规模组，并计算各组平均收益。按月划组使诊断回答与相关系数相同的问题：公司所在组表示它相对于当月其他交易公司的位置，而非相对于另一个年代的分布位置。
#
# 每组绘制两项汇总。平均值表示持有该组所有公司的组合收益；中位公司表示该组典型成员的表现。在宽广的股票横截面中，二者可能方向相反，因为少数极高的正收益会拉动均值，却无法改变中位数。

# %%
GROUP_INDEX = (
    ((pl.col("_x").rank("average").over(DATE_COL) - 1) * N_QUANTILES / pl.len().over(DATE_COL))
    .floor()
    .clip(0, N_QUANTILES - 1)
)

quantile_profiles: dict[str, dict] = {}
monotonicity: dict[str, float] = {}
for feature in ic_stats:
    valid = eval_panel.select([DATE_COL, pl.col(feature).alias("_x"), LABEL_NAME]).drop_nulls()
    profile = (
        valid.with_columns(GROUP_INDEX.cast(pl.Int8).alias("group"))
        .group_by(DATE_COL, "group")
        .agg(
            pl.col(LABEL_NAME).mean().alias("mean"),
            pl.col(LABEL_NAME).median().alias("middle"),
        )
        .group_by("group")
        .agg(pl.col("mean").mean(), pl.col("middle").mean())
        .sort("group")
    )
    if profile.height != N_QUANTILES:
        continue
    means = profile["mean"].to_list()
    quantile_profiles[feature] = {"means": means, "middles": profile["middle"].to_list()}
    monotonicity[feature] = float(spearmanr(range(N_QUANTILES), means)[0])

print(f"Group profile built for {len(quantile_profiles)} characteristics")


# %%
def wrap_name(name: str, width: int = 17) -> str:
    """在特征名称的下划线处换行，使其适合面板标签显示。"""
    parts = textwrap.wrap(name.replace("_", "_ "), width, break_long_words=False)
    return "\n".join(parts).replace("_ ", "_")


# %%
shown = [f for f in leading_per_family(summary, 6) if f in quantile_profiles]
extremes = [v for f in shown for k in ("means", "middles") for v in quantile_profiles[f][k]]
y_limit = max(abs(min(extremes)), abs(max(extremes))) * 1.2
groups = [f"Q{i + 1}" for i in range(N_QUANTILES)]

fig, axes = plt.subplots(2, 3, figsize=FIGSIZE["grid_2x3"], sharey=True, sharex=True)
for ax in axes.flat[len(shown) :]:
    ax.set_visible(False)
for ax, feature in zip(axes.flat, shown, strict=False):
    ax.bar(groups, quantile_profiles[feature]["means"], color=COLORS["blue"], label="average")
    ax.plot(
        groups,
        quantile_profiles[feature]["middles"],
        color=COLORS["amber"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="middle firm",
    )
    zero_line(ax)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_title(wrap_name(feature), fontsize=7)
axes.flat[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.supylabel("Return over the following month", fontsize=9)
fig.supxlabel("Group the firm falls in that month, lowest to highest", fontsize=9)
fig.suptitle(
    "Where the two disagree, the ranking follows the middle firm",
    color=COLORS["blue"],
    fontweight="semibold",
    x=0.01,
    ha="left",
)
show_with_alt(
    fig,
    "Six panels, one per characteristic, each with five bars for the average return of each "
    "group and a line for the middle firm. The two rise together in four panels; in the other "
    "two the bars and the line slope in opposite directions.",
)

# %% [markdown]
# 两条序列斜率方向相反时，二者的分歧比单独看任何一条都更有信息量。这表示极端组中少数公司的大幅收益足以决定该组均值，却不改变组内典型公司的表现。若某项特征的组均值上升而中位公司收益下降，则其回报集中在顶层组的少数公司中；与提升整个组的收益相比，这是不同的持有和配置命题。
#
# 在两条序列方向不一致的两个面板中，第 C 节报告的秩相关方向都跟随中位公司，而非均值。秩统计量计数的是公司排序正确的数量，不会因离群值的幅度而改变，因此在这些面板中反映的是这一关系。
#
# 登记表中的形状评分是组号与组平均收益之间的秩相关：曲线一路上升时为 +1，一路下降时为 -1。它只描述关系形状，不参与第 H 节的决策规则。

# %% [markdown]
# <a id="f-search-accounting-what-was-searched-and-what-that-costs"></a>
#
# ## F. 搜索核算：检验了什么，以及搜索代价
#
# p 值回答“仅由噪声产生如此强关联的频率有多高”；只有同时说明检验了多少项关联，p 值才可解释。若按传统显著性水平检验整个候选集，并报告所有过线的特征，那么每次都会从纯噪声中得到一批显著结果。
#
# 这里的搜索集合是所有候选特征与一个标签的组合。标签本身不构成搜索：案例声明的另外两个标签，是同一月度收益的缩尾版本和二分类版本，并非不同期限或不同定义。候选集合也不是本笔记本运行网格搜索后产生的——已发布特征随数据提供，另外十一项构造特征则由上一笔记本在评分前按固定规则确定。
#
# **Benjamini-Hochberg** 方法控制被判为显著的结果中假结果所占比例，而非控制出现任一假结果的概率。这里应控制前者：筛查的输出是一份供进一步查看的名单，因此保留少量假阳性的代价，小于丢弃真实信号的代价。

# %%
fdr = benjamini_hochberg_fdr(summary["hac_p"].to_list(), alpha=FDR_ALPHA, return_details=True)
summary = summary.with_columns(
    fdr_p=pl.Series(list(fdr["adjusted_p_values"])),
    fdr_sig=pl.Series(list(fdr["rejected"])),
)

n_naive = int((summary["naive_t"].abs() > 1.96).sum())
n_hac = int((summary["hac_p"] < FDR_ALPHA).sum())
n_fdr = int(fdr["n_rejected"])

print(
    f"Searched set: {len(CANDIDATES)} characteristics against 1 label, "
    f"{len(summary)} of them scored\n"
    f"  significant, independent months assumed  {n_naive}\n"
    f"  significant, Newey-West                  {n_hac}\n"
    f"  significant after Benjamini-Hochberg     {n_fdr}"
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [
    COLORS["blue"] if significant else COLORS["recede"]
    for significant in summary["fdr_sig"].to_list()
]
ax.scatter(summary["naive_t"].to_list(), summary["hac_t"].to_list(), c=colors, s=24, alpha=0.85)
limit = max(summary["naive_t"].abs().max(), summary["hac_t"].abs().max()) * 1.1
ax.plot([-limit, limit], [-limit, limit], linestyle="--", color=COLORS["neutral"], linewidth=1)
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_xlabel("t-statistic assuming the months are independent")
ax.set_ylabel("t-statistic allowing for dependence between months")
add_message_title(
    ax,
    "A one-month label leaves the correction almost nothing to do",
    subtitle=f"Dark points clear Benjamini-Hochberg at {FDR_ALPHA:.0%}",
)
show_with_alt(
    fig,
    "A scatter of Newey-West against naive t-statistics for every scored characteristic. "
    "Points sit on the diagonal from about -9 to +12, and the light points that fail "
    "false-discovery control are the ones nearest the origin.",
)

# %% [markdown] tags=["results"]
# 在开发期的 312 个月末上，针对一个标签筛查了 57 项特征；横截面规模介于 2,032 至 2,826 家公司。绝对值最大的关联是 Resid_Var 的 −0.0613；这项残差方差指标给公司反向排序：公司的特质风险越高，次月表现越差。考虑月份间依赖后，结果几乎不变：假设各月独立时有 41 项特征达到通常阈值；采用序列长度所要求的 5 阶 Newey-West 带宽时，有 39 项达到阈值。标签观测之间没有重叠，因此标签自身无需设置滞后。再对 57 项检验的搜索成本作校正，结果少一项，剩下 38 项。

# %% [markdown]
# <a id="g-redundancy-and-families-the-same-evidence-twice"></a>
#
# ## G. 冗余与家族：同一证据重复出现
#
# 两项特征若几乎按同样方式排列公司，即使分别显著，也只算一份证据，而非两份。候选特征的两两秩相关只在一部分月份上计算：这足以估计相关性，成本却远低于使用全部月份；超过冗余阈值的特征对值得列出。

# %%
sample_step = max(1, n_months // 200)
sample_months = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_months))
    .select(screened)
    .to_pandas()
    .corr(method="spearman")
)

pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], float(corr_matrix.iloc[i, j]))
    for i in range(len(corr_matrix))
    for j in range(i + 1, len(corr_matrix))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]

# %% [markdown]
# 列出特征对还不等于作出选择。冗余可能形成组，而非仅成对出现——例如三项风险指标可能彼此近乎重复——因此先按特征间距离聚类，距离定义为 1 减去相关系数绝对值，再按同一阈值切分。第 8.6 节会从每个簇中保留一个成员：优先选择中位验证窗口关联最强的特征；若仍有并列，则选择关联在各窗口间变化最小的特征。这两个数值都来自第 D 节，因此选择只需对已有列排序。
#
# 代表特征是给希望手工构建较小特征集的读者的建议。它不会从模型训练面板中删除任何内容，也不意味着该代表特征可以免于下方独立决策。

# %%
distance = np.nan_to_num(1.0 - corr_matrix.abs().to_numpy(), nan=1.0)
distance = (distance + distance.T) / 2.0
np.fill_diagonal(distance, 0.0)
cluster_ids = fcluster(
    linkage(squareform(distance, checks=False), method="single"),
    t=1.0 - REDUNDANCY_CUT,
    criterion="distance",
)
clusters: dict[int, list[str]] = {}
for feature, cluster_id in zip(screened, cluster_ids, strict=True):
    clusters.setdefault(int(cluster_id), []).append(feature)


def cluster_representative(members: list[str]) -> str:
    """中位窗口关联最强且跨窗口变化最小的成员。"""
    scored = [m for m in members if m in fold_stats]
    if not scored:
        return members[0]
    return max(
        scored,
        key=lambda m: (abs(fold_stats[m]["median_fold_ic"]), -fold_stats[m]["fold_iqr"]),
    )


REPRESENTATIVES = {
    cluster_representative(members): members for members in clusters.values() if len(members) > 1
}
grouped_features = sum(len(m) for m in REPRESENTATIVES.values())
print(
    f"Pairs correlated above {REDUNDANCY_CUT}: {len(pairs)}\n"
    f"Clusters of two or more: {len(REPRESENTATIVES)}, covering {grouped_features} "
    f"characteristics; {len(screened) - grouped_features} stand alone"
)

# %%
TOP_PAIRS = 15
strongest = sorted(pairs, key=lambda pair: abs(pair[2]), reverse=True)[:TOP_PAIRS]


def kept(feature: str) -> str:
    return f"{feature}*" if feature in REPRESENTATIVES else feature


pair_labels = [f"{kept(left)} / {kept(right)}" for left, right, _ in strongest]
pair_values = [value for _, _, value in strongest]
order = np.argsort(pair_values)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    [pair_labels[i] for i in order],
    [pair_values[i] for i in order],
    color=[COLORS["blue"] if pair_values[i] >= 0 else COLORS["copper"] for i in order],
)
zero_line(ax, at=0, axis="x")
ax.set_xlim(-1, 1)
ax.set_xlabel("Rank correlation between the two characteristics")
ax.set_ylabel("Pair")
add_message_title(
    ax,
    "The strongest pairs are near-duplicates, not merely related",
    subtitle=f"Leading {TOP_PAIRS} pairs by size; * marks the member kept",
)
show_with_alt(
    fig,
    "Horizontal bars for the fifteen most correlated pairs of characteristics, all between "
    "0.8 and 1.0, with an asterisk on the member kept as its cluster's representative.",
)

# %% [markdown]
# 图中每一对成员按构造都属于同一簇，因此最多只有一个成员会标星。若一对成员都没有星号，说明其所在簇中还有第三个成员胜过二者：代表特征是按簇选择，而非按特征对选择。
#
# 同样的分组也支持更粗粒度的解读。对各声明家族内的关联强度取平均，可以说明排序能力集中在哪些家族。这只是描述，不是检验：家族成员按构造彼此相关，因此该平均值不是独立测量；若某家族只含一两项构造列，其均值也只是这些列的平均。

# %%
family_strength = (
    summary.group_by("family")
    .agg(
        pl.col("ic_mean").abs().mean().alias("mean_abs_ic"),
        pl.len().alias("characteristics"),
    )
    .sort("mean_abs_ic")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    family_strength["family"].to_list(),
    family_strength["mean_abs_ic"].to_list(),
    color=COLORS["blue"],
)
ax.set_xlabel("Average size of the monthly rank correlation")
ax.set_ylabel("Group")
add_message_title(
    ax,
    "The strongest and the weakest group are both constructions",
    subtitle="Average across the group's members; not a test of the group",
)
show_with_alt(
    fig,
    "Horizontal bars of the average absolute rank correlation for each declared group. The "
    "top and bottom bars are both groups of constructed columns, with the released groups "
    "spread between them.",
)

# %% [markdown]
# <a id="h-triage-and-handoff-what-decision-each-characteristic-gets"></a>
#
# ## H. 分流与交接：每项特征的决策
#
# 每项候选特征都会得到三种决策之一，并记录作出该决策的理由。
#
# | 决策 | 条件 | 路径 |
# |---|---|---|
# | PROCEED | 通过 `FDR_ALPHA` 对应的 Benjamini-Hochberg 校正 | confirmation |
# | PROCEED | 至少 `MIN_SIGN_CONSISTENCY` 比例的窗口方向一致，且关联强度至少为 `IC_THRESHOLD` | exploration |
# | STOP | 覆盖率低于 `MIN_COVERAGE` | - |
# | REVISE | 其他情况 | - |
#
# 两项 PROCEED 条件是替代关系，因此晋级数量可能多于显著结果数量；登记表会记录每项特征是通过哪一条路径晋级的。
#
# 第二条路径不是显著性检验，也不是对显著性检验的校正，而是效应量与稳定性筛选。其作用是避免控制错误发现后，供后续查看的候选名单变空。第 7.4 节将其称为探索性筛选；通过该路径晋级的特征尚未得到任何确认。阈值是人为判断，而非推导出的量：上方“配置”中打印的 `IC_THRESHOLD` 大致代表此股票池上的月度多空组合在再平衡往返成本侵蚀上下组收益差之前所需的关联强度。下方会报告该阈值在实际观测分布中的位置，使读者判断它是否真正起筛选作用，还是仅作装饰。
#
# REVISE 并不代表拒绝。单独看没有信息的特征，仍可能在与其他特征结合的模型中发挥作用；这是第 11 章要回答的问题，而非本笔记本的任务。

# %%
significant = set(summary.filter(pl.col("fdr_sig"))["feature"].to_list())

decisions: dict[str, tuple[str, str]] = {}
for feature in CANDIDATES:
    if coverage[feature] < MIN_COVERAGE:
        decisions[feature] = ("STOP", "coverage_below_floor")
    elif feature not in ic_stats:
        decisions[feature] = ("REVISE", "too_few_scored_months")
    elif feature in significant:
        decisions[feature] = ("PROCEED", "false_discovery_controlled")
    elif (
        fold_stats.get(feature, {}).get("sign_consistency", 0.0) >= MIN_SIGN_CONSISTENCY
        and abs(ic_stats[feature]["mean_ic"]) >= IC_THRESHOLD
    ):
        decisions[feature] = ("PROCEED", "steady_and_above_threshold")
    else:
        decisions[feature] = ("REVISE", "not_significant_alone")

ledger = pl.DataFrame(
    [
        {
            "feature": feature,
            "family": FAMILIES[feature],
            "source": "financial",
            "coverage": coverage[feature],
            "ic_mean": ic_stats.get(feature, {}).get("mean_ic"),
            "hac_t": ic_stats.get(feature, {}).get("t_stat"),
            "hac_p": ic_stats.get(feature, {}).get("p_value"),
            "sign_consistency": fold_stats.get(feature, {}).get("sign_consistency"),
            "median_fold_ic": fold_stats.get(feature, {}).get("median_fold_ic"),
            "fold_iqr": fold_stats.get(feature, {}).get("fold_iqr"),
            "worst_fold_ic": fold_stats.get(feature, {}).get("worst_fold_ic"),
            "best_fold_ic": fold_stats.get(feature, {}).get("best_fold_ic"),
            "monotonicity": monotonicity.get(feature),
            "cluster_representative": feature in REPRESENTATIVES,
            "decision": decisions[feature][0],
            "note": decisions[feature][1],
        }
        for feature in CANDIDATES
    ]
).join(summary.select("feature", "fdr_p", "fdr_sig"), on="feature", how="left")

ledger_record = write_artifact(
    ledger,
    EVAL_DIR / "triage_ledger.parquet",
    keys=["feature"],
    written_by="04_evaluation",
    inputs={"financial": features_record["digest"], LABEL_NAME: label_record["digest"]},
)
print(
    f"{display_path(EVAL_DIR / 'triage_ledger.parquet')}: "
    f"{ledger_record['n_rows']} rows, digest {ledger_record['digest']}"
)

# %%
ic_frame = pl.concat(
    series.with_columns(pl.lit(feature).alias("feature")) for feature, series in ic_series.items()
)
ic_record = write_artifact(
    ic_frame,
    EVAL_DIR / "ic_timeseries.parquet",
    keys=["feature", DATE_COL],
    written_by="04_evaluation",
    inputs={"financial": features_record["digest"], LABEL_NAME: label_record["digest"]},
)
print(
    f"{display_path(EVAL_DIR / 'ic_timeseries.parquet')}: "
    f"{ic_record['n_rows']:,} rows, digest {ic_record['digest']}"
)

# %% [markdown]
# 该漏斗展示了搜索代价。每项覆盖率达标的候选特征都会评分；确认路径保留了经过 57 项同时检验校正后仍然显著的特征；探索路径则补入那些方向在各窗口间保持一致、关联强度足以支持月度调仓的特征。图中将两条路径分开，以便读者区分名单中有多少项已得到确认，多少项仅凭稳定性纳入。

# %%
promoted = [f for f, (decision, _) in decisions.items() if decision == "PROCEED"]
confirmed = [f for f, (_, note) in decisions.items() if note == "false_discovery_controlled"]
explored = [f for f, (_, note) in decisions.items() if note == "steady_and_above_threshold"]

funnel = [
    ("candidates", len(CANDIDATES), COLORS["recede"]),
    ("cleared coverage", len(screened), COLORS["recede"]),
    ("scored", len(ic_stats), COLORS["recede"]),
    ("confirmation route", len(confirmed), COLORS["blue"]),
    ("both routes", len(promoted), COLORS["amber"]),
]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh([step for step, _, _ in funnel], [n for _, n, _ in funnel], color=[c for _, _, c in funnel])
for row, (_, count, _) in enumerate(funnel):
    ax.annotate(
        str(count),
        xy=(count, row),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
    )
ax.invert_yaxis()
ax.set_xlabel("Characteristics")
add_message_title(
    ax,
    "Coverage removes nothing; the search correction does the work",
    subtitle="Candidates left after each step; the last bar adds exploration",
)
show_with_alt(
    fig,
    "A horizontal funnel of five bars falling from 57 candidates through 57 scored to 38 "
    "promoted on the confirmation route and 40 on both routes together.",
)

# %%
observed = summary["ic_mean"].abs().to_list()
print(
    f"PROCEED {len(promoted)}, "
    f"REVISE {sum(1 for d, _ in decisions.values() if d == 'REVISE')}, "
    f"STOP {sum(1 for d, _ in decisions.values() if d == 'STOP')}\n"
    f"  confirmation route {len(confirmed)}, exploration route {len(explored)}\n"
    f"  the {IC_THRESHOLD} threshold sits at the "
    f"{sum(v < IC_THRESHOLD for v in observed) / len(observed):.0%} point of the "
    f"{len(observed)} associations actually observed"
)

# %% [markdown] tags=["results"]
# 57 项特征中有 40 项晋级：38 项通过确认路径，2 项通过探索路径；其余 17 项标记为需在多特征模型中重新考虑。没有特征被停止，因为覆盖率均未低于下限。探索阈值 0.01 位于此处实际观测关联强度的第 35 百分位，因此它确实筛除了名单中最弱的三分之一，并非装饰；但探索路径单独晋级的仅有两项市场贝塔指标，这就是它在此处的全部作用。冗余对名单的影响超过任一路径：7 个簇包含 57 项特征中的 32 项，因此读者若手动构建更小特征集，可从 25 项独立特征和每簇一个代表开始。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **如此宽的横截面使显著性检验变得容易。** 数千家公司每月排名，持续三百个月，平均相关系数的估计足够精确，以致微弱关联也能超过传统阈值。因此，区分候选特征的关键不再是关联能否与零区分，而是它是否大到足以交易、稳到足以依赖；这就是决策规则同时考虑效应量和窗口间方向一致性的原因。
#
# 2. **每个 p 值旁都应报告搜索规模。** 此处的校正取决于被检验的特征数量；不报告该数量，读者就无法核查校正。看到结果后再添加候选特征，会改变表中每个 p 值，因此候选集由上一笔记本预先固定。
#
# 3. **每期先计算一个相关系数再跨期平均，不要合并所有行。** 合并行会按每期恰好包含的实体数加权，因此结果既随信号变化，也随面板形状变化。同理，分组边界应在每个月内确定，而不是在合并后的样本上确定。
#
# 4. **近乎重复的特征会夸大晋级名单所含证据的数量。** 多重检验校正将每次检验都视为独立项，这是控制错误发现的保守做法，但不会告诉读者有多少条不同发现仍然成立：三项按相同方式排列公司的方差指标，可能分别通过校正。按相关性聚类并为每簇指定一项代表，才能看出名单中有多少是重复信息。上方统计均未按代表特征重算，因此聚类结果用于告知读者，而非改变决策规则。
#
# **本次评估无法解决的问题。** 它逐项测量特征，因此无法说明哪些特征只在其他特征的条件下才有效，也无法说明组合模型能从中提取什么信息。它衡量的是排序，而非交易：任何数值都未计入成本、头寸规模或容量约束。所有测量也都来自开发期，因此描述的是过去成立的关系，并不能证明该关系在本次未读取的留出期仍然成立。
#
# **下一步**：[`05_linear`](05_linear.ipynb) 会在整个特征面板上拟合正则化线性模型，这将是首次联合使用这些特征，而非逐项使用。
