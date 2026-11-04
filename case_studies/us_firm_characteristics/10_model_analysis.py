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
# <a id="model-analysis-us-firm-characteristics"></a>
#
# # 模型分析：美国公司特征
#
# 在本笔记本之前，已有九个笔记本在同一组美国公司特征面板上拟合模型，并将预测写入运行日志。本笔记本会读回这些预测，只提出一个问题：哪些学得的信号足够强，并且在不同验证窗口中足够稳定，值得进行回测？
#
# 该面板属于横截面资产定价设定，Gu、Kelly 和 Xiu（2020）以及更广泛的收益横截面机器学习文献都研究过这一问题：月频美国股票由会计类和市场类公司特征描述，标签为一个月前瞻收益。本案例在该面板上拟合了五类模型：岭回归与 Lasso 回归（[`05_linear`](05_linear.ipynb)）、梯度提升树（[`06_gbm`](06_gbm.ipynb)）、表格数据深度学习架构（[`07_tabular_dl`](07_tabular_dl.ipynb)）、四种潜在因子估计器（[`08_latent_factors`](08_latent_factors.ipynb) 及其后四个笔记本），以及一个双重机器学习处理效应估计（[`09_causal_dml`](09_causal_dml.ipynb)）。
#
# **读完后你将能够**
#
# - 根据置信区间而非点估计比较模型家族，并判断两个家族之间的排序何时不能作为有关家族本身的证据。
# - 区分三种都报告类似信息系数数值的证据：预测性预报、潜在结构拟合，以及条件因果效应。
# - 根据一个信号在不同验证窗口中的表现来判断它，而不只看其均值。
# - 决定哪些预测进入回测，并明确记录该决策不依据什么。
#
# **必须先运行的内容**：上方九个建模笔记本。它们的预测和指标会从本案例的注册表读取，因此未拟合的模型家族只会从此处所有表格中缺席，不会引发错误。
#
# 本笔记本和 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 是本案例中解读结果的两个位置。建模笔记本只陈述各自运行产生的结果，到此为止。

# %%
"""模型分析：美国公司特征，不同模型家族的比较评估。"""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from scipy.stats import spearmanr

from case_studies.research import CausalResult, open_study
from case_studies.utils.latent_factors import load_fold_extras
from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_gbm_feature_importance,
    load_predictions,
    prediction_bucket_monotonicity,
    prediction_correlation_matrix,
    regime_conditional_ic,
)
from case_studies.utils.model_viz import (
    plot_bucket_monotonicity,
    plot_correlation_matrix,
    plot_cv_timeline,
    plot_feature_importance_heatmap,
    plot_fold_boxplot,
    plot_fold_heatmap,
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_render import (
    conformal_coverage_diagnostic,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import COLORS

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY = "us_firm_characteristics"
# 留空或设为零表示“采用声明值”。运行若传入其中某项，就会覆盖声明值；若均不传入，则复现已发布的分析。
LABEL = ""
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
# 尽管下文不会读取，这两个名称仍保留在此：测试框架会据此强制使用预览模式并提供工作区。`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会精确查找这一对名称。缺少它们时，标准分支会原地重新生成；这需要 CI 检出中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前，先打开研究。在预览等级下，打开研究会激活工作区，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；之后每次调用 `get_case_study_dir` 都会据此解析路径。若先构建 `CASE_DIR`，它会指向已发布的注册表，而后续操作读取的却是预览注册表。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

PRIMARY_LABEL = LABEL or setup["labels"]["primary"]
n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
holdout_end = setup["evaluation"].get("holdout_end")
cost_range = setup["costs"]["per_leg_cost_bps_range"]

with open(CASE_DIR / "config" / "training" / f"{PRIMARY_LABEL}.yaml") as f:
    declared_configs = yaml.safe_load(f)
declared_lf = list(declared_configs.get("latent_factors", []))

print(f"Case study: {CASE_STUDY}")
print(f"  label: {PRIMARY_LABEL} (variants {', '.join(setup['labels']['variants'])})")
print(f"  cross-validation: {n_splits} folds, train={train_size}, validate={val_size}")
print(f"  holdout: {holdout_start} to {holdout_end}")
print(f"  declared latent-factor estimators: {', '.join(declared_lf)}")
print(f"  per-leg cost range: {cost_range[0]} to {cost_range[1]} bps")

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 预测问题是什么？
#
# 每个月末，股票池中的每只股票都由一组公司特征描述；标签是该股票下个月的收益。模型要做的是对横截面排序：不是猜测下个月收益的具体水平，而是判断哪些股票表现会好于其他股票。因此，全文的主要统计量是**信息系数**，即预测排序与实际排序之间的秩相关；先在单个月份内计算，再汇总跨月结果。
#
# 这些特征覆盖资产定价异常文献研究的类别：估值比率、盈利能力、投资和资产增长、动量与反转、规模，以及 beta 和特质波动率等风险度量。特征均经过滞后处理，因此只有公司在决策日期前实际披露的信息才会进入特征向量。下方会打印准确的列清单和数量，而不在此处引用，因为这些内容由特征文件决定。
#
# 排序只有能够交易才有用，成本假设使这一点成为实际约束。配置声明的单边成本范围足以覆盖大盘流动性股票与小盘低流动性股票之间的差异；多空十分位组合每月调仓时，两条腿都要承担该成本。第 5 节将十分位价差图与该范围对照，正是出于这个原因。

# %%
features_path = CASE_DIR / "features" / "financial.parquet"
feature_cols = [
    c
    for c in pl.scan_parquet(features_path).collect_schema().names()
    if c not in {DATE_COL, ENTITY_COL} and not c.startswith("fwd_")
]
print(f"feature file: {features_path.name}")
print(f"characteristics available to every family: {len(feature_cols)}")
print(f"first ten: {', '.join(feature_cols[:10])}")

# %%
all_labels_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
print(
    f"{all_metrics.height} metric rows on {PRIMARY_LABEL} across {len(families_present)} families"
)

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    print(f"  {fam:16s} {configs:3d} configurations {checkpoints:3d} checkpoints")

# %%
best_per_family = best_model_per_family_fast(all_metrics)
print("Highest-IC configuration per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 每个家族只加载 IC 最高配置的原始预测。此处排除因果家族，因为它发布的是处理效应，而非逐股票评分；因果结果会在第 7 节从独立表格读取。
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    preds = load_predictions(
        CASE_STUDY,
        family=family,
        label=PRIMARY_LABEL,
        config_name=config,
        checkpoint_value=checkpoint,
    )
    if preds.height > 0:
        representative_preds.append(preds)
        print(f"  {family}/{config}: {preds.height:,} predictions")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    # parquet 写入器使用的时间戳类型并不一致，因此连接前先统一类型。
    if best_preds[DATE_COL].dtype == pl.String:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).str.to_datetime())
    elif best_preds[DATE_COL].dtype == pl.Date:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).cast(pl.Datetime("ms")))
    print(f"\n{best_preds.height:,} predictions loaded across {len(representative_preds)} families")
    print(f"names scored: {best_preds[ENTITY_COL].n_unique():,}")
else:
    best_preds = pl.DataFrame()
    raise RuntimeError(f"No predictions could be loaded for {CASE_STUDY} / {PRIMARY_LABEL}")

# %%
fold_ranges = (
    best_preds.filter(pl.col("fold_id").is_not_null())
    .group_by("fold_id")
    .agg(
        pl.col(DATE_COL).min().cast(pl.Date).alias("val_start"),
        pl.col(DATE_COL).max().cast(pl.Date).alias("val_end"),
    )
    .sort("fold_id")
)
print(fold_ranges)

# %% [markdown]
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间线

# %%
plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 每折都在固定长度的窗口上训练，并在随后的年份验证；各窗口向后移动，因此折索引最早的窗口对应最近年份。上表给出了每折准确的验证跨度。配置中声明的留出年份不在任何一折中：本案例的任何模型选择过程，包括本笔记本中的所有内容，都没有使用过该年份。
#
# 时间线可以避免把某个偶然表现良好的窗口误读为普遍结果。如果模型只在信贷市场冻结的年份能很好地排列横截面，那只能说明它在那一年表现良好。十个独立验证窗口覆盖扩张、危机和复苏时期，才能将家族间差异归因于家族本身。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了什么？
#
# 在进行比较前，先明确哪些结果可以比较。并非所有家族都在所有标签上训练；更重要的是，它们产生的数值类型也不相同。本案例中有三类结果：
#
# - **预测性结果。** 线性模型、GBM 和表格深度学习模型都将特征映射为预期收益，并依据该映射的秩相关评分。
# - **结构性结果。** 潜在因子估计器通过拟合面板的协方差和定价结构来解释数据。它们也会产生逐股票评分，并据此计算信息系数；但它们拟合的目标并非排序。
# - **因果结果。** 双重机器学习会在对一组已声明混杂因素进行正交化之后，估计某个已声明处理变量对结果的影响。它输出的是带标准误的效应量，属于完全不同的分析轴。
#
# 将这三类结果强行放进同一排序，会把预测、拟合的因子结构和处理效应相互比较。下方覆盖映射将它们分开，第 7 节则按各自含义报告结构性与因果证据。

# %%
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
SOURCE_NOTEBOOK = {
    "linear": "05_linear",
    "gbm": "06_gbm",
    "tabular_dl": "07_tabular_dl",
    "deep_learning": "07_tabular_dl",
    "latent_factors": "08_latent_factors",
    "causal_dml": "09_causal_dml",
}

coverage = (
    all_labels_metrics.group_by(["family", "label"])
    .agg(
        pl.col("config_name").n_unique().alias("n_configs"),
        pl.col("ic_mean").max().alias("best_ic"),
    )
    .with_columns(
        notebook=pl.col("family").replace(SOURCE_NOTEBOOK),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

print("Which family was fitted on which label:")
print(coverage.select(["notebook", "family", "label", "evidence", "n_configs"]))

# %%
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
labels_by_family = (
    coverage.group_by("family").agg(pl.col("label").n_unique().alias("n_labels")).sort("family")
)
all_labels = sorted(coverage["label"].unique().to_list())

print(f"labels trained anywhere in this case study: {', '.join(all_labels)}")
print(f"families carrying metrics on {PRIMARY_LABEL}: {primary_coverage.height}")
print(labels_by_family)

# %% [markdown]
# 表中的两项内容决定了后续分析。
#
# 第一项是实际出现了哪些模型家族。若某个家族在表中没有行，说明它未在该面板上拟合；这种缺席说明的是实际运行了什么，而非该方法的结果。若要确认某个估计器是否原本应在此出现，可查看笔记本顶部打印的潜在因子声明列表。
#
# 第二项是标签列。若某个家族拟合了多个标签，意味着相同特征和相同折回答了略有不同的问题：原始前瞻收益、去除极端波动影响后的缩尾版本，以及二元涨跌分类。第 6 节会据此区分有关模型的结论和有关标签的结论。
#
# 因果家族不会出现在这张映射表中。它会写入独立表格，而非预测指标；这正是将它单独放在另一条分析轴上的原因。

# %% [markdown]
# <a id="3-headline-comparative-view"></a>
#
# ## 3. 主要比较结果
#
# 下方比较选取每个家族在主标签上的最高 IC 配置，并为其构造 HAC 置信区间。区间比点估计更重要。月度横截面 IC 存在自相关，因此朴素标准误会低估不确定性；HAC 校正会将区间扩大到样本证据所支持的范围。
#
# 先看 `covers_zero` 列。若某个家族的区间覆盖零，无论其点估计是多少，都尚未证明它在该标签上存在信号；这类家族之间的排序只是对一个样本中噪声的排序。只有当区间彼此分离时，排序才有意义。

# %% tags=["results"]
family_leaders = (
    all_metrics.filter(pl.col("ic_mean_daily").is_not_null() & (pl.col("ic_se_hac") > 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family", maintain_order=True)
    .first()
    .select(
        "family",
        "config_name",
        "checkpoint_value",
        "ic_mean_daily",
        "ic_se_hac",
        "ic_t_hac",
        ci_lo=pl.col("ic_mean_daily") - 1.96 * pl.col("ic_se_hac"),
        ci_hi=pl.col("ic_mean_daily") + 1.96 * pl.col("ic_se_hac"),
    )
    .with_columns(covers_zero=(pl.col("ci_lo") <= 0) & (pl.col("ci_hi") >= 0))
    .sort("ic_mean_daily", descending=True)
)
print(f"families compared: {family_leaders.height}")
print(f"intervals covering zero: {family_leaders.get_column('covers_zero').sum()}")
family_leaders

# %% [markdown]
# 上表是本笔记本的核心结果，其余内容讨论这一结果能够支持多强的结论。
#
# 若某个家族的区间不包含零，表示该家族在面板中发现了横截面信号，而区间宽度反映估计精度。若区间覆盖零，恰当的解读是：该家族最高 IC 配置在此标签上与完全没有信号无法区分，其排序位置也不能作为证据。结构类结果也应如此解读，另需注意潜在因子估计器本就不是为最大化该指标而拟合的。
#
# 还有一点不对称性值得指出。每个家族的领先配置都是按照构造其置信区间的同一统计量选出的，搜索范围涵盖该家族声明的全部配置。家族搜索的配置越多，所选点估计就越容易因搜索而显得偏高，而置信区间不会对此作校正。因此，阅读较宽参数网格的家族结果时，应比阅读较窄网格的结果更加审慎；第 2 节打印的配置数量反映了这种影响的规模。

# %% [markdown]
# <a id="which-model-families-extract-the-most-signal"></a>
#
# ### 哪些模型家族提取到的信号最多？
#
# 跨折均值会掩盖结果是如何取得的。接下来的两张图按验证窗口拆解同一比较：先用热图展示每个家族在每一折上的表现，再展示其分布。

# %%
fold_ic = fold_performance_matrix(best_preds, date_col=DATE_COL)

# %% [markdown]
# <a id="figure-2-fold-by-model-performance-heatmap"></a>
#
# ### 图 2：逐折模型表现热图

# %%
model_labels, fold_cols, matrix = plot_fold_heatmap(fold_ic)

# %%
family_stats = (
    fold_ic.group_by("model_label")
    .agg(
        pl.col("ic_mean").mean().alias("mean_ic"),
        pl.col("ic_mean").median().alias("median_ic"),
        pl.col("ic_mean").std().alias("std_ic"),
        pl.col("ic_mean").min().alias("worst_fold"),
        pl.col("ic_mean").max().alias("best_fold"),
        (pl.col("ic_mean") > 0).mean().alias("pct_positive"),
        pl.col("ic_mean").count().alias("n_folds"),
    )
    .sort("mean_ic", descending=True)
)
print(family_stats)

# %% [markdown]
# 按列而非按行阅读热图。一列代表一个验证窗口；如果整列的颜色都偏暗或偏亮，说明该窗口对所有家族而言都较难或较容易，这反映的是当年市场特征，而非某个模型的属性。区分家族的是各行：它们在不同窗口中是否保持相同的正负号，以及最差窗口下跌了多少。
#
# 表中的 `pct_positive` 列以更直接的方式回答同一问题。若某家族在多数窗口中为正，说明它有某种能够跨越市场状态变化的信号；若只在一半窗口中为正，无论均值多大，都像是在描述掷硬币的结果，因为在十折中正负各半正是没有信号时的表现。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 随时间变化的稳定性
#
# IC 均值与逐折记录可能彼此矛盾；若出现这种情况，逐折记录更能反映策略部署后的实际体验。若某个家族的平均值由两个特别好的窗口支撑，那么在其余八个窗口中，交易它的人都会失望。

# %% [markdown]
# <a id="figure-3-fold-performance-distribution-by-model-family"></a>
#
# ### 图 3：各模型家族逐折表现分布

# %%
plot_fold_boxplot(fold_ic)

# %% tags=["results"]
stability = (
    fold_ic.group_by("model_label")
    .agg(
        pl.col("ic_mean").median().alias("median_fold_ic"),
        (pl.col("ic_mean") > 0).sum().alias("folds_positive"),
        pl.col("ic_mean").count().alias("folds"),
        pl.col("ic_mean").min().alias("worst_fold_ic"),
    )
    .with_columns(majority_positive=pl.col("folds_positive") * 2 > pl.col("folds"))
    .sort("median_fold_ic", descending=True)
)
print(f"families with a positive median fold IC: {(stability['median_fold_ic'] > 0).sum()}")
print(f"families positive in a majority of folds: {stability['majority_positive'].sum()}")
stability

# %% [markdown]
# 箱线图和表格回答稳定性问题的不同方面。箱线图显示结果跨度，这是仓位规模规则必须承受的波动；表格显示方向正确的频率，而是否交易该信号取决于这一点。
#
# 中位数为正但箱体很宽的信号，可能需要降低仓位，但仍可考虑交易。箱体窄且以零为中心的结果，无论看起来多么整齐，都不构成信号。若某家族的最差折远低于其他所有家族的最差折，则它存在尾部风险；在另一个年代的回测中也可能会遇到这种风险。因此，阅读中位数时应同时查看 `worst_fold_ic`，而不是事后再看。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 汇总 IC 表明排序优于随机结果，但不能说明该排序是否可用。还需要两项诊断来判断：
#
# 1. **单调性。** 按预测分数将股票分为十组后，实际收益是否随分组上升？只有当收益如此变化时，多空十分位组合才可能有效；最高组与最低组之间的价差需要覆盖交易成本。
# 2. **多样性。** 各家族对横截面的排序是否不同，还是彼此一致？对于模型组合而言，若两个模型给出的排序几乎相同，就相当于只有一个模型。

# %%
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask)
    if model_preds.height == 0:
        continue

    buckets = prediction_bucket_monotonicity(model_preds, N_BUCKETS, DATE_COL)
    if buckets.height > 0:
        bucket_results[family] = buckets

# %% [markdown]
# <a id="figure-4-prediction-bucket-monotonicity"></a>
#
# ### 图 4：预测分桶单调性

# %%
unconditional_mean = float(best_preds["y_true"].mean())
plot_bucket_monotonicity(
    bucket_results, N_BUCKETS, unconditional_mean=unconditional_mean, cost_range=cost_range
)

# %% tags=["results"]
round_trip_lo, round_trip_hi = 2 * cost_range[0], 2 * cost_range[1]
spread_rows = []
for family, buckets in bucket_results.items():
    top = buckets.filter(pl.col("bucket") == N_BUCKETS)["mean_return"]
    bottom = buckets.filter(pl.col("bucket") == 1)["mean_return"]
    if top.len() == 0 or bottom.len() == 0:
        continue
    spread_bps = (top[0] - bottom[0]) * 10_000
    spread_rows.append(
        {
            "family": family,
            "top_decile_bps": top[0] * 10_000,
            "bottom_decile_bps": bottom[0] * 10_000,
            "spread_bps": spread_bps,
            "clears_low_cost": spread_bps > round_trip_lo,
            "clears_high_cost": spread_bps > round_trip_hi,
        }
    )

# 这里显式指定了 schema，因为 `pl.DataFrame([])` 会生成完全没有列的数据框，对其排序会报错，而不是返回空结果。上方可能跳过所有家族——全新注册表中没有任何家族的分桶预测是正常状态——因此无法构造此表是应报告的事实，而非错误。
decile_spreads = pl.DataFrame(
    spread_rows,
    schema={
        "family": pl.Utf8,
        "top_decile_bps": pl.Float64,
        "bottom_decile_bps": pl.Float64,
        "spread_bps": pl.Float64,
        "clears_low_cost": pl.Boolean,
        "clears_high_cost": pl.Boolean,
    },
).sort("spread_bps", descending=True)
print(f"round-trip cost assumption: {round_trip_lo} to {round_trip_hi} bps per rebalance")
if decile_spreads.is_empty():
    print("families with a bucketed decile spread: 0")
else:
    print(
        f"families whose spread clears the low-cost end: {decile_spreads['clears_low_cost'].sum()}"
    )
    print(
        f"families whose spread clears the high-cost end: {decile_spreads['clears_high_cost'].sum()}"
    )
decile_spreads

# %% [markdown]
# 价差是毛收益；成本列才将其转化为关于可交易策略的结论。若某家族的价差超过低成本端、却未超过高成本端，说明信号能否盈利取决于交易哪些股票：是使用声明成本范围低端的大盘流动性股票，还是使用单边成本假设翻倍的小盘低流动性股票。
#
# 中间十分位是否单调，与价差大小是两个不同问题，应从图中判断。若模型能够区分两端，却将中间组排序打乱，说明它学会识别横截面两端，而不是进行完整排序；这种能力更有限，也更脆弱。图中还与无条件均值对照，可看出价差来自多头腿、空头腿，还是两者共同贡献。

# %%
corr_matrix, corr_labels = prediction_correlation_matrix(
    best_preds, date_col=DATE_COL, entity_col=ENTITY_COL
)

# %% [markdown]
# <a id="figure-5-prediction-correlation-across-models"></a>
#
# ### 图 5：不同模型预测的相关性

# %%
plot_correlation_matrix(corr_matrix, corr_labels)

# %% [markdown]
# 相关矩阵是决定是否组合模型家族的依据。若一对模型的预测相关性较弱，说明它们对同一个月提供了不同看法，因此取平均可以抵消部分误差，同时不会损失太多均值。若相关性很高，则相当于重复提供同一种看法；组合中更昂贵的模型只是在为较便宜模型已经具备的内容付费。
#
# 此处预期会出现多样性，是因为不同家族对特征到收益之间映射的形态有不同假设。带惩罚的线性模型采用一个全局线性组合；提升树集成则通过单个特征及其交互作用的阈值构建阶梯函数；表格神经网络先学习每个特征的平滑变换，再将其组合。潜在因子估计器完全不直接建模收益，而是为面板拟合一个小型因子结构，再按个股对因子的暴露评分。这些归纳偏置各不相同，但输入相同；因此，只要它们的预测一致，就是数据迫使它们一致。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度能带来多大帮助？
#
# 发布中间检查点的模型家族让我们可以观察验证 IC 随训练进展如何变化，由此能看到模型容量与过拟合之间的权衡，而不是预先假定它存在。

# %%
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
cp_families = (
    cp_data.group_by("family")
    .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
    .filter(pl.col("n_cp") > 1)["family"]
    .to_list()
    if cp_data.height > 0
    else []
)
print(f"families publishing more than one checkpoint: {cp_families}")

# %% [markdown]
# <a id="figure-6-learning-curves"></a>
#
# ### 图 6：学习曲线

# %%
plot_learning_curves(cp_data, cp_families)

# %% [markdown]
# 需要关注三种曲线形态，并据此采取不同措施。
#
# 曲线上升后趋于平缓，说明额外容量没有带来收益：应保留平台区间中成本最低的检查点，继续训练只会增加计算成本。曲线上升后下降，说明模型开始拟合折特有的噪声；曲线转折处就是应提前停止的位置。若曲线从第一个检查点起就保持平缓，说明该家族本来能够找到的内容已立即找到；对于优化目标是结构拟合、而非验证 IC 的估计器，通常会出现这种形态。
#
# 不同家族的检查点轴不能直接比较。一次提升迭代、一个训练 epoch 和一次交替最小二乘迭代代表不同的工作量，因此应逐个家族阅读这些曲线。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 单次拟合得到的重要性只能说明个例。若某个特征在十个滚动前推折中反复重要，且每折都在不同年代的数据上拟合，这才说明该特征承载着持久信息，而非仅对某个市场状态有效。
#
# 若有提升模型文件，就直接从树中读取重要性；若没有，下方的后备方法会逐折计算每项特征与领先家族自身评分之间的秩相关。这种测量较弱，原因需要说清楚：它说明模型的排序与什么共同变化，而非模型实际使用了什么。若某项特征与模型真正依赖的特征高度相关，它得到的重要性分数也会同样高。

# %%
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
importance_source = "gbm booster gain"

if gbm_importance is None:
    leader = family_leaders.row(0, named=True)
    leader_family, leader_config = leader["family"], leader["config_name"]
    importance_source = f"rank correlation with {leader_family}/{leader_config} scores"
    print(f"No booster files published. Falling back to {importance_source}.")

    features_df = pl.read_parquet(features_path)
    if features_df[DATE_COL].dtype == pl.String:
        features_df = features_df.with_columns(pl.col(DATE_COL).str.to_datetime())
    # 特征 parquet 和预测 parquet 的时间戳类型与时间单位都不一致；跨两种 datetime 单位连接会报错，而不会自动转换，因此将特征侧统一为预测所用的类型。
    features_df = features_df.with_columns(pl.col(DATE_COL).cast(best_preds[DATE_COL].dtype))

    leader_preds = best_preds.filter(
        (pl.col("family") == leader_family) & (pl.col("config_name") == leader_config)
    )
    merged = leader_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

    importance_rows = []
    for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
        fold_data = merged.filter(pl.col("fold_id") == fold)
        for feat in feature_cols:
            vals = fold_data[[feat, "y_score"]].drop_nulls()
            if vals.height > 50:
                corr, _ = spearmanr(vals[feat].to_numpy(), vals["y_score"].to_numpy())
                importance_rows.append(
                    {
                        "config_name": leader_config,
                        "fold_id": int(fold),
                        "feature": feat,
                        "importance": abs(float(corr)),
                    }
                )

    if importance_rows:
        gbm_importance = pl.DataFrame(importance_rows).with_columns(
            (
                pl.col("importance") / pl.col("importance").max().over(["config_name", "fold_id"])
            ).alias("importance_norm")
        )
        top_features = (
            gbm_importance.group_by("feature")
            .agg(pl.col("importance_norm").mean().alias("mean_imp"))
            .sort("mean_imp", descending=True)
            .head(TOP_N_FEATURES)["feature"]
            .to_list()
        )
        gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))

if gbm_importance is not None and gbm_importance.height > 0:
    print(f"importance source: {importance_source}")
    print(
        f"{gbm_importance['feature'].n_unique()} characteristics across "
        f"{gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    print("No feature importance could be computed for this case study.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热图

# %%
plot_feature_importance_heatmap(gbm_importance, TOP_N_FEATURES)

# %% tags=["results"]
if gbm_importance is not None and gbm_importance.height > 0:
    n_folds_imp = gbm_importance["fold_id"].n_unique()
    top5_per_fold = (
        gbm_importance.sort(["fold_id", "importance_norm"], descending=[False, True])
        .group_by("fold_id", maintain_order=True)
        .head(5)
    )
    persistence = (
        top5_per_fold.group_by("feature")
        .agg(pl.len().alias("folds_in_top5"))
        .with_columns(share_of_folds=pl.col("folds_in_top5") / n_folds_imp)
        .sort("folds_in_top5", descending=True)
    )
    print(
        f"characteristics reaching the top five in at least one of {n_folds_imp} folds: "
        f"{persistence.height}"
    )
    print(
        f"characteristics in the top five in every fold: "
        f"{(persistence['folds_in_top5'] == n_folds_imp).sum()}"
    )
    persistence.head(10)

# %% [markdown]
# 若某个特征几乎在每折都进入前五，说明它在十个不同年代的训练数据中都发挥了相同作用；这是该诊断能够作出的最强结论。若它只在单折中出现，则反映的是该折的情况。
#
# 曾进入过前五的特征数量本身也有信息。如果数量接近五，说明同一小组特征在各处驱动排序，其余特征作用不大；若数量大得多，说明重要性会随市场状态轮换，没有哪个小子集能在整个样本期间都适用。

# %% [markdown]
# <a id="6-heterogeneity-labels-and-regimes"></a>
#
# ## 6. 异质性：标签与市场状态
#
# 相同特征和相同折用于回答多个问题。下方森林图只展示回归标签，因为分类标签使用不同的评分轴；若将 AUC 放进 IC 面板，就是把不同指标画在同一条线上比较。

# %%
regression_labels = [
    lbl
    for lbl in [setup["labels"]["primary"], *setup["labels"]["variants"]]
    if not lbl.startswith("fwd_class")
]
multi_rows = []
for lbl in regression_labels:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    for fam in lbl_metrics["family"].unique().to_list():
        fam_data = lbl_metrics.filter(pl.col("family") == fam)
        rank1 = fam_data.sort("ic_mean_daily", descending=True, nulls_last=True).head(1)
        if rank1.height == 0:
            continue
        r = rank1.row(0, named=True)
        if r.get("ic_mean_daily") is None:
            continue
        multi_rows.append(
            {
                "label": lbl,
                "family": fam,
                "config_name": r["config_name"],
                "ic_mean_daily": r["ic_mean_daily"],
                "ic_ci_lo": r.get("ic_ci_lo"),
                "ic_ci_hi": r.get("ic_ci_hi"),
                "ic_t_hac": r.get("ic_t_hac"),
            }
        )

multi_label_df = pl.DataFrame(multi_rows)
multi_label_df

# %%
plot_label_horizon_forest(
    multi_label_df,
    families=sorted(all_labels_metrics["family"].unique().to_list()),
    labels=regression_labels,
    label_display={lbl: lbl for lbl in regression_labels},
    title="Winsorizing the label moves some families across zero",
)

# %% tags=["results"]
label_evidence = (
    multi_label_df.filter(pl.col("ic_ci_lo").is_not_null() & pl.col("ic_ci_hi").is_not_null())
    .with_columns(excludes_zero=(pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)
by_label = (
    label_evidence.group_by("label")
    .agg(
        pl.len().alias("families"),
        pl.col("excludes_zero").sum().alias("intervals_excluding_zero"),
    )
    .sort("label")
)
print(f"{label_evidence.height} label-and-family pairs carry an interval")
print(f"{label_evidence['excludes_zero'].sum()} of them exclude zero")
print(by_label)
label_evidence.select(
    "label", "family", "config_name", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "excludes_zero"
)

# %% [markdown]
# 此处应在同一家族内跨标签比较。如果一个标签上的区间不包含零，而另一个标签上的区间包含零，说明标签做了模型本身无法做到的事：缩尾处理压低了主导平方误差目标的极端月度收益的影响，使受这些观测牵引的家族得到更规整的拟合目标。
#
# 这会直接影响交易什么信号。若某信号只在缩尾标签上超过零，它说明的是横截面主体部分的信号；使用该信号的策略也应交易主体部分。将此视为原始收益标签的证据，就是借用了另一个问题的可信度。
#
# 若某家族在两个标签上的区间表现一致，则结论相反：缩尾处理带来的稳健性，该家族原本就已具备，通常是因为其损失函数本就对尾部不敏感。
#
# <a id="regime-conditional-performance"></a>
#
# ### 按市场状态划分的表现
#
# 横截面可预测性并非恒定不变。股票齐涨齐跌时，可供排序的差异很少；股票走势分化时，同一模型就有更多信息可用。下方按照每月实际收益的离散程度划分，并将高于样本中位数的月份称为高离散度月份。这只是对当前样本的划分，并非交易者当时可以应用的市场状态标签；因此，它用于诊断某家族的信号出现在哪些时期，而不用于定义在家族间切换的规则。

# %%
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask)
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_results.append(regime_ic.with_columns(pl.lit(family).alias("family")))

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="figure-8-conditional-performance-by-volatility-regime"></a>
#
# ### 图 8：不同波动状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# 若某家族在不同状态下的柱形相近，说明其信号不依赖市场是否剧烈波动，部署起来更令人放心。若其信号完全出现在高离散度柱形中，则说明平均 IC 是在少数月份取得的；基于该信号构建的策略大部分时间会表现平淡，偶尔才集中贡献全部收益。
#
# 市场状态划分也用于核对第 4 节的逐折记录。若某家族表现较弱的折恰好都是低离散度年份，则两项诊断描述的是同一现象，而非两种现象；按照实际离散度调整仓位规模便是自然的应对方式。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构性与因果证据
#
# 潜在因子和因果家族会产生一些可与 IC 并列展示、但含义不同的数值。本节会分别按照各自的含义报告它们。

# %% [markdown]
# <a id="latent-factors"></a>
#
# ### 潜在因子
#
# 本面板声明的估计器列在笔记本顶部。每个估计器都会为横截面拟合一个小型因子结构，再根据个股对这些因子的暴露评分。其中两个是神经网络：条件自编码器和监督自编码器；IPCA 以线性方式将特征映射为因子载荷；随机贴现因子估计器拟合定价核，并将自身 Sharpe 比率作为内部诊断。
#
# 它们的分数出现在上方的 IC 比较中，是因为可以按这种方式评分，而非因为它们是按照这个目标拟合的。若某估计器在该处的区间覆盖零，它仍然拟合了要求它拟合的因子结构；但它没有产生面板所支持的横截面排序。
#
# 逐折诊断以训练哈希为键，因此必须将指标表中的配置名称解析为生成该结果的运行哈希。

# %%
lf_runs = (
    all_metrics.filter(pl.col("family") == "latent_factors")
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .select("config_name", "training_hash", "ic_mean_daily")
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)

lf_extras = {}
for row in lf_runs.iter_rows(named=True):
    extras = load_fold_extras(CASE_STUDY, row["training_hash"])
    if extras:
        lf_extras[row["config_name"]] = extras

print("Latent-factor estimators fitted on this label:")
print(lf_runs)
print(f"\nper-fold diagnostics recovered for: {sorted(lf_extras)}")
missing_extras = sorted(set(lf_runs["config_name"]) - set(lf_extras))
if missing_extras:
    print(f"no fold_extras.json written by: {missing_extras}")

# %% [markdown]
# <a id="ipca-characteristic-loadings"></a>
#
# #### IPCA 特征载荷
#
# IPCA 会估计一个矩阵，将每项特征映射为其在各潜在因子上的载荷。沿某个因子所在列向下读取，就能看出该因子由哪些特征构成；这是潜在因子家族最接近第 5 节特征重要性问题的分析。

# %%
if "ipca" in lf_extras:
    last_fold = lf_extras["ipca"][-1]
    gamma = np.array(last_fold["gamma"])
    n_chars, n_factors = gamma.shape
    print(f"gamma: {n_chars} characteristics x {n_factors} factors, fold {last_fold['fold_id']}")
    print(f"converged: {last_fold['converged']} after {last_fold['iterations']} iterations")

    # 该估计器在拟合前会于特征前添加截距列（ml4t.models.latent_factors.ipca._augment_chars），因此 gamma 的行数比特征文件的列数多一，且每项特征在 gamma 中的位置都比特征列表中的位置往下一行。
    instrument_names = ["intercept", *feature_cols]
    if len(instrument_names) != n_chars:
        raise ValueError(
            f"gamma carries {n_chars} instruments but the feature file plus an intercept "
            f"gives {len(instrument_names)}; the loadings cannot be labelled"
        )

    n_top = min(10, n_chars)
    n_panels = min(3, n_factors)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), layout="tight")
    axes = np.atleast_1d(axes)
    for k, ax in enumerate(axes):
        col = gamma[:, k]
        top_idx = np.argsort(np.abs(col))[-n_top:][::-1]
        names = [instrument_names[i][:25] for i in top_idx]
        vals = col[top_idx]
        ax.barh(
            range(n_top),
            vals,
            color=[COLORS["blue"] if v > 0 else COLORS["negative"] for v in vals],
        )
        ax.set_yticks(range(n_top))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(f"Factor {k + 1}")
        ax.invert_yaxis()
    fig.suptitle("No IPCA factor is dominated by a handful of characteristics")
    fig.tight_layout()
else:
    print("IPCA published no fold diagnostics for this label.")

# %% [markdown]
# 这些载荷描述了 IPCA 找到的因子结构；它们本身并不能说明该结构可以预测收益。这个问题由第 3 节 IPCA 的置信区间回答，两者是独立的：因子模型可以很好地描述面板协方差，却仍无法比随机结果更好地排列下月收益。

# %% [markdown]
# <a id="autoencoder-training-convergence"></a>
#
# #### 自编码器训练收敛情况
#
# 两种自编码器估计器都会记录每折每个 epoch 的训练损失。若十条曲线都下降并稳定在同一水平，说明优化过程在样本覆盖的各个年代都表现一致；只有满足这一点，才能将逐折 IC 的差异归因于数据，而不是拟合过程。

# %%
for model_name in ["cae", "sae"]:
    if model_name not in lf_extras:
        continue
    fig, ax = plt.subplots(figsize=(8, 4), layout="tight")
    plotted = 0
    for fold in lf_extras[model_name]:
        # CAE 会在同一历史记录中写入两种记录：逐 epoch 的训练点，以及包含验证损失但不含训练损失的检查点记录。
        history = [point for point in (fold.get("train_history") or []) if "train_loss" in point]
        if not history:
            continue
        epochs = [point["epoch"] for point in history]
        losses = [point["train_loss"] for point in history]
        ax.plot(epochs, losses, alpha=0.4, color=COLORS["blue"])
        plotted += 1
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title(f"{model_name.upper()} training loss falls in every fold and none diverges")
    ax.legend([f"{plotted} folds"], loc="upper right")
    fig.tight_layout()

# %% [markdown]
# <a id="stochastic-discount-factor-sharpe-ratios"></a>
#
# #### 随机贴现因子 Sharpe 比率

# %%
if "sdf" in lf_extras:
    sharpes = [e["sdf_sharpe"] for e in lf_extras["sdf"] if e.get("sdf_sharpe") is not None]
    if sharpes:
        print(f"SDF in-sample Sharpe across {len(sharpes)} folds:")
        print(f"  mean {np.mean(sharpes):.3f}, std {np.std(sharpes):.3f}")
        print(f"  range {min(sharpes):.3f} to {max(sharpes):.3f}")
else:
    print("SDF published no fold diagnostics for this label.")

# %% [markdown]
# 上方的 Sharpe 比率是估计器在训练数据上评估自身目标所得，而非可交易结果。它在此处作为收敛检查：若估计器在十折中报告稳定的核 Sharpe，说明每次都解决了相同问题。该定价核能否排列下月横截面，则由第 3 节的 SDF 行回答；两者可以不一致，但并不意味着任何一方有误。

# %% [markdown]
# <a id="causal-dml"></a>
#
# ### 因果 DML
#
# [`09_causal_dml`](09_causal_dml.ipynb) 提出的问题与本案例其他笔记本都不同。它不对股票排序，而是在使用机器学习从处理变量和结果中剔除一组已声明混杂因素后，估计一个已声明处理特征对前瞻收益的影响。输出是带标准误的效应量，以及基于置换的反驳检验；因此它被存储在独立的注册表中。
#
# 因果身份涵盖行数上限、开发窗口、折结构和安慰剂检验几何设计，因此使用不同上限重新运行时会写入第二行，而不会替换第一行。每一行都代表一次真实运行，且多行可能具有相同配置名称——名称并非身份。下表用于呈现本案例的因果证据，因此每个标签只显示当前生效的身份，并统计被取代的行数，而不将它们混在一起。

# %% tags=["results"]
declared_causal = load_configs(CASE_STUDY, PRIMARY_LABEL, "causal_dml")[0]
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"].get("variants", [])]

# `causal_runs` 以因果哈希为键；该身份涵盖行数上限、开发截止时间、随机种子、折结构和安慰剂检验设计，而不只是配置名称。此注册表中，一个标签在两个配置名称下有六行记录，其中四行共用已声明名称，却报告了正负不同的效应。若按配置名称筛选，就会把已被取代的运行和当前运行并列，仿佛读者应将它们放在一起权衡。`CausalResult.one` 会解析某个标签和执行等级下当前生效的唯一身份；本表展示的就是该运行。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    recorded = conn.execute("SELECT count(*) FROM causal_runs").fetchone()[0]
    attempted = {r[0] for r in conn.execute("SELECT DISTINCT label FROM causal_runs")}


# 在结构化 schema 引入之前编写的规格，会将 estimand 字段平铺在 `params` 下；之后编写的规格则将相同的三个字段嵌套在 `computation` 下。此表中仍有这两种形式，因此应根据每行采用的结构读取相应字段。
def _spec_field(spec, section, name):
    computation = spec.get("computation")
    if computation is not None:
        return computation.get(section, {}).get(name)
    return spec.get("params", {}).get(name, spec.get(name))


causal_rows = []
unresolved = {}
for label in [lbl for lbl in DECLARED_LABELS if lbl in attempted]:
    try:
        result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
    except ValueError as exc:
        unresolved[label] = str(exc)
        continue
    causal_rows.append(
        {
            "label": label,
            "causal_hash": result.hash[:12],
            "treatment": _spec_field(result.spec, "estimand", "treatment"),
            "n_folds": _spec_field(result.spec, "cv", "n_folds"),
            "max_samples": _spec_field(result.spec, "analysis_population", "max_samples"),
            "n_obs": result.metrics["n_obs"],
            "dml_effect": result.metrics["dml_effect"],
            "dml_se_hac": result.metrics["dml_se_hac"],
            "p_value_hac": result.metrics["p_value_hac"],
            "naive_effect": result.metrics["naive_effect"],
            "confounding_bias_pct": result.metrics["confounding_bias_pct"],
            "refutation_p": result.metrics["refutation_p"],
            "refutation_class": result.metrics["refutation_class"],
        }
    )

if causal_rows:
    causal_df = pl.DataFrame(causal_rows).sort("label")
    causal_df = causal_df.with_columns(significant_hac=pl.col("p_value_hac") < 0.05)
    print(f"declared causal configuration: {declared_causal['config_name']}")
    print(f"labels carrying a current causal identity: {causal_df.height} of {len(attempted)} run")
    print(f"superseded rows also in the table: {recorded - causal_df.height}")
    print(f"clearing the HAC inference gate: {causal_df['significant_hac'].sum()}")
    # 反驳检验结论来自共享的推导逻辑：若抽样次数未知或少到无法拒绝原假设，就不提供结论。在此处仅对 p 值应用一个阈值，会让统计功效不足的运行也被报告为通过。
    for verdict, n in sorted(causal_df["refutation_class"].value_counts().rows()):
        print(f"clearing the placebo refutation gate - {verdict}: {n}")
    causal_df
else:
    print("No current causal identity for any label the causal stage ran.")
for label, why in unresolved.items():
    print(f"unresolved: {label}: {why}")

# %% [markdown]
# 作出因果结论前必须通过两道门槛，它们以不同方式失败。
#
# 第一关是对估计值本身进行推断，使用能考虑同月公司间相关性的标准误。上方以混杂偏差百分比报告朴素估计与正交化估计之间的差距，这是 DML 程序带来的改进：它表示原始关联中有多少可归因于已声明的混杂因素，而非处理变量。该百分比以调整后估计值为分母，因此当调整后估计趋近于零时，百分比会无限增大；它本身不能说明任一效应的大小。应同时查看上表中的两个效应量，它们使用相同单位。
#
# 第二关是安慰剂检验：对置换后的处理历史重新估计效应，再查看真实运行的 HAC t 统计量在安慰剂分布中的位置。它比较的是 t 统计量，而非效应值：置换处理变量会使其脱离控制变量，因此残差几乎保留全部方差；这一方差是第二阶段效应的分母。若比较效应值，安慰剂估计会除以比真实运行更大的分母，因此其效应会被压小，使原假设分布变窄并更容易通过。安慰剂 p 值接近 1 并不表示效应不存在；它表示该估计值位于安慰剂分布中不适合被视为证据的一端，生成它的笔记本对此有直接说明。两道门槛互不替代；只通过其中一道的估计仍不算结果。
#
# 这也不是回测的输入。预测类家族提供要交易的评分；因果估计说明的是在给定一组混杂因素的条件下，某项特征对收益的影响。它既不对横截面排序，也不参与上方的排序比较。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间是否可靠？
#
# 信息系数说明排序是否正确，但没有说明模型是否知道自己的预测可能错得多严重。此处测量的区间宽度正是 `conformal_weighted` 配置器用于确定仓位规模的宽度：对每家公司，使用截至 `t - h` 已知的所有绝对残差进行校准；若该公司自身残差过少，则回退到跨公司合并残差计算的分位数。若某次决策的绝对残差落在该半宽范围内，就视为覆盖；`n_uncalibrated` 统计尚未完成预热的决策数。
#
# `h` 是确定仓位规模的滞后步数；本案例中它为 1，而标签的预测期为 0。只有此处两者不同：数据行按收益实现月份标记，因此结果不会延伸到本行之后；但产生该收益的仓位是在前一个月末选择的，所以该行的残差当时尚不可用于确定仓位规模。
#
# 下方给出两个数值。实际覆盖率低于名义水平，表示区间太窄，模型过度自信；实际覆盖率高于名义水平则相反，虽然更安全，却也会造成浪费。区间宽度以对应结果标准差的倍数报告，使不同尺度的模型族可以比较；当两个模型的覆盖率都符合要求时，区间更窄的模型提供了更多信息。
#
# 应将其视为残差离散程度的诊断，而非保证。分割共形方法的有限样本覆盖率性质（Vovk 等，2005；Lei 等，2018）要求校准残差与评估残差可交换，但收益残差并不可交换；配置器流程也不会读取区间或覆盖水平。此处每一行都是该模型族在主标签上的最高 IC 配置，属于模型层面的排序，并非筛选流程中的排序；每个筛选阶段都依据验证集回测 Sharpe 排序。之所以在此展示，是因为本笔记本运行时尚无回测结果。

# %%
conformal_df = conformal_coverage_diagnostic(CASE_STUDY, label=PRIMARY_LABEL)
conformal_df

# %% tags=["results"]
if conformal_df.height > 0:
    calibration = (
        conformal_df.with_columns(
            coverage_gap_pp=(pl.col("empirical_coverage") - pl.col("nominal_level")) * 100
        )
        .select(
            "family",
            "config_name",
            "nominal_level",
            "empirical_coverage",
            "coverage_gap_pp",
            "mean_interval_width_frac_std",
        )
        .sort(["nominal_level", "coverage_gap_pp"])
    )
    under = calibration.filter(pl.col("coverage_gap_pp") < 0).height
    print(f"{calibration.height} family-and-level combinations measured")
    print(f"{under} of them cover less often than nominal")
    print(
        "largest shortfall: "
        f"{calibration['coverage_gap_pp'].min():.1f} pp, "
        f"largest excess: {calibration['coverage_gap_pp'].max():.1f} pp"
    )
    calibration

# %% [markdown]
# 先按家族、再按名义水平查看覆盖率差值的方向。若某家族在所有水平下都覆盖不足，说明其残差分布的尾部比校准分位数所假设的更重；未经校正，不应使用其区间来确定仓位规模。若某家族过度覆盖，则区间付出了不必要的宽度来换取安全性。
#
# 名义水平的变化模式则是另一项信息，它反映残差的形状，而非离散程度。若某家族的覆盖率差值随名义水平升高而缩小，说明其残差在分布中心附近的表现比远端尾部更差；这是具有尖峰的收益分布的常见特征。若差值随名义水平升高而扩大，则问题相反，而且更严重，因为风险限额正是针对远端尾部设定的。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前判断与交接
#
# 下表将各家族的证据汇总为一行。这里有意不加入推荐列：是否进入回测不仅取决于统计证据，也取决于成本、容量和投资授权。将证据汇总于一处，是为了让读者能够作出决策，而不是照搬一个预设结论。

# %% tags=["results"]
synthesis_rows = []

for row in family_leaders.iter_rows(named=True):
    family, config = row["family"], row["config_name"]
    label_key = f"{family}/{config}"
    fam_folds = fold_ic.filter(pl.col("model_label") == label_key)

    spread = decile_spreads.filter(pl.col("family") == family)["spread_bps"]
    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic": row["ic_mean_daily"],
            "ci_lo": row["ci_lo"],
            "ci_hi": row["ci_hi"],
            "interval_excludes_zero": not row["covers_zero"],
            "folds_positive": int((fam_folds["ic_mean"] > 0).sum()) if fam_folds.height else None,
            "folds": fam_folds.height or None,
            "worst_fold_ic": float(fam_folds["ic_mean"].min()) if fam_folds.height else None,
            "spread_bps": float(spread[0]) if spread.len() else None,
        }
    )

# 原因与上方的 `decile_spreads` 相同：`family_leaders` 为空时会得到空行列表；据此构建的数据框没有可供排序或筛选的列。
synthesis = pl.DataFrame(
    synthesis_rows,
    schema={
        "family": pl.Utf8,
        "config": pl.Utf8,
        "ic": pl.Float64,
        "ci_lo": pl.Float64,
        "ci_hi": pl.Float64,
        "interval_excludes_zero": pl.Boolean,
        "folds_positive": pl.Int64,
        "folds": pl.Int64,
        "worst_fold_ic": pl.Float64,
        "spread_bps": pl.Float64,
    },
).sort("ic", descending=True)
if synthesis.is_empty():
    print("families with a leader row: 0")
else:
    print(f"families with an interval excluding zero: {synthesis['interval_excludes_zero'].sum()}")
    print(
        "families with an interval excluding zero and a spread above the low-cost round trip: "
        f"{synthesis.filter(pl.col('interval_excludes_zero') & (pl.col('spread_bps') > round_trip_lo)).height}"
    )
synthesis

# %% [markdown]
# <a id="how-to-read-the-synthesis"></a>
#
# ### 如何解读汇总表
#
# 各列按证据应被权衡的顺序排列。
#
# **`interval_excludes_zero` 是第一道筛选门槛，不可放宽。** 未通过的家族尚未证明其在该标签上具有横截面信号。它仍可能值得在其他标签上拟合，第 6 节可查看相关结果；但不能仅凭点估计将其送入回测。
#
# **`folds_positive` 和 `worst_fold_ic` 决定应在多大程度上相信该信号。** 它们说明区间表现是持续稳定取得，还是由少数窗口推动，以及糟糕年份有多差。某家族若靠两个特别好的折通过第一道筛选，与在九折中均为正的家族，代表不同情况。
#
# **`spread_bps` 决定其是否可交易。** 若统计上可信的排序所产生的十分位价差仍低于往返成本，这既是关于面板的真实发现，也意味着相应策略会亏钱。从这一列开始，问题就不再只是统计问题。
#
# **因果结果不在此表中，也不应放在这里。** 它回答不同的问题、产生不同类型的结果，因此第 7 节会单独报告。
#
# <a id="how-the-forecasts-are-used-downstream"></a>
#
# ### 下游如何使用预测
#
# - **按十分位排序。** 每月按 `y_score` 排序，做多最高十分位、做空最低十分位。单调性图正是按这种组合方式绘制的。
# - **按分数加权。** 在十分位内部，根据分数大小而非等权确定仓位规模；当分数能反映程度时，这样做有帮助；若它只反映排序，则可能有害。
# - **组合。** 应依据图 5 的证据，对预测相关性较弱的家族取平均；不要只因为它们的架构听起来不同就进行组合。
#
# <a id="what-this-notebook-does-not-establish"></a>
#
# ### 本笔记本未能证明的事项
#
# - **价差能否在真实成本模型下维持。** 此处成本列对十分位价差采用固定的单边成本范围。[`14_costs`](14_costs.ipynb) 使用随股票名称和交易而变化的成本模型。
# - **组合是否受到容量约束。** 十分位分组没有考虑小盘股在不推动价格的情况下能交易多少。
# - **空头腿是否能够借券。** 多空价差假设最低十分位中的每只股票都能以合理利率做空，而这一假设恰好在这些股票上最不可靠。
# - **股票池是否不存在生存者偏差。** 筛选遵循学术惯例，并未重建每个时点的指数成分。
#
# **接下来**：[`11_backtest`](11_backtest.ipynb) 会模拟交易这些预测，[`12_portfolio_management`](12_portfolio_management.ipynb) 会确定仓位规模，[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会端到端报告策略表现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **家族比较实质上是在比较区间。** 第 3 节的 `covers_zero` 列区分了已证明存在信号的家族，以及其排序只是当前样本特征的家族。若只看点估计，会支持一个置信区间并不支持的排序。
# 2. **搜索配置网格并非没有代价。** 每个家族的领先配置都是依据构造其置信区间的统计量选出的；搜索配置更多的家族，其领先点估计受到的抬高也更明显。第 2 节的配置数量体现了这种影响的规模。
# 3. **IC 均值与逐折记录回答不同问题。** 第 4 节报告每个家族在多少折中方向正确，以及最差窗口表现如何；这些正是策略部署后会经历的情况。
# 4. **标签是模型的一部分。** 对目标进行缩尾处理会改变哪些家族的区间不再覆盖零，因此只在转换后标签上出现的信号，说明的是横截面主体部分，而非原始收益目标。
# 5. **结构拟合与排序不是同一项成就。** 潜在因子估计器是在其未用于拟合的评分轴上接受评分；第 7 节的收敛诊断可能看起来正常，但其 IC 区间仍覆盖零。
# 6. **因果估计有自己的分析轴和两道门槛。** HAC 推断与安慰剂反驳彼此独立，必须同时通过；无论估计通过还是失败，都不会改变哪些预测进入回测。
# 7. **统计可信不等于可交易。** 在可信的排序成为值得模拟的策略之前，十分位价差必须超过声明成本范围下的往返成本。
#
# **接下来**：[`11_backtest`](11_backtest.ipynb) 会将这些预测转化为模拟交易。
