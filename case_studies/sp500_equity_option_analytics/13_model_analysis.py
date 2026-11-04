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
# <a id="model-analysis-sp-500-equity--option-analytics"></a>
#
# # 模型分析：标普 500 股票与期权分析
#
# 本 notebook 汇总评估标普 500 股票与期权案例研究中的模型，涵盖预测方法（第 11–13 章）、结构模型（第 14 章）和因果方法（第 15 章）。目标是在下文所述的不确定性和双折限制下，判断哪些信号值得进入模拟。
#
# 本案例研究采用本书中规模最大的已配置股票名单（633 只当前标普 500 成分股，日频），也是唯一同时使用传统股票特征和期权衍生特征的案例，包括隐含波动率曲面、看跌看涨比、IV 偏度、期限结构以及隐含与已实现波动率差。核心问题不只是“能否预测”，而是**“期权衍生特征是否增加了预测能力？如果增加，是通过什么机制——直接预测还是提取潜在因子？”**
#
# 标普 500 是全球研究最多的股票池。直接监督预测每周远期收益（$fwd\_ret\_5d$）并不容易。校正后的注册表显示出针对特定目标的结构性证据：PCA 在 10 日和风险调整期限上的置信区间排除零，而在主要的周频目标上，没有任何模型族的置信区间排除零。
#
# 只有 2 个扩展窗口折，稳定性分析本身就受到限制。所有逐折结论都必须附带重要限定：两个观测不足以证明结果稳健。统计功效来自广阔的横截面，每个分组都有数百只股票；但这仍无法证明结果随时间保持稳定。
#
# **样本范围**：来源股票池是当前成分股名单，而非按时点记录的标普 500 成分。历史表现描述的是这份回溯性名单，不能推广到指数成分调整过程或未来的标普 500 股票总体。
#
# **学习目标**：
# - 将结构化的模型评估流程用于真实数据集
# - 比较预测、结构和因果模型证据
# - 评估期权衍生特征是否通过因子提取带来价值
# - 即使监督模型的 IC 接近零，也能通过十分位分析识别排序能力
# - 明确并依据证据决定哪些模型进入回测
#
# **前置条件**：本案例研究的第 11–15 章模型训练 notebook 必须已经运行。线性模型和 GBM 结果来自注册表；TabM、深度学习、潜在因子和因果 DML 结果来自训练流程。
#
# **书中参考**：本 notebook 衔接第三部分（模型，第 11–15 章）与第四部分（策略实现，第 16–20 章）。第 11–15 章的章节洞察 notebook 会*跨*案例研究比较各模型族；此处则*在单个数据集内*比较所有模型族，重点关注期权特征问题，以及使本案例研究独具特色的结构模型与预测模型之分。

# %%
"""比较标普 500 股票与期权案例研究中的模型族。"""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch  # 需在导入 ml4t.diagnostic 前预加载 cudart # noqa: F401
import yaml

from case_studies.research import CausalResult, Study, open_study
from case_studies.utils.latent_factors import load_fold_extras
from case_studies.utils.model_analysis import (
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_fold_metrics_from_registry,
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
from case_studies.utils.notebook_contracts import (
    declared_population_members,
    degenerate_prediction_hashes,
    incompletely_registered_predictions,
)
from case_studies.utils.notebook_render import conformal_coverage_diagnostic
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
CASE_STUDY = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PRIMARY_LABEL = "fwd_ret_5d"
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 63
# 编号 06 至 11e 的 notebook 会发布各自的模型群组，字典键采用各 notebook 自行构造的名称。使用名称而非哈希，是因为名称会解析到当前生效代；重新拟合取代前代后，这里无需修改便会读取新代，而所有被取代的快照仍可按哈希读取。五个指标族分布在九个模型群组中：`deep_learning` 跨两个序列 notebook，`latent_factors` 涵盖五个 `11*` 模型。因此，下方计数会同时保留每个模型所属的模型族。
POPULATION_FAMILY = {
    "linear": "linear",
    "gbm": "gbm",
    "tabular_dl": "tabular_dl",
    "sequence": "deep_learning",
    "patchtst": "deep_learning",
    "pca": "latent_factors",
    "ipca": "latent_factors",
    "cae": "latent_factors",
    "sdf": "latent_factors",
    "sae": "latent_factors",
}
POPULATIONS = {model: f"{CASE_STUDY}-{model}-validation-v1" for model in POPULATION_FAMILY}

# %% [markdown]
# 本 notebook 只读，不登记任何内容；这一点决定了它如何打开注册表。所有 `open_study` 路径最终都会调用 `Study.activate()`，后者会在当前进程剩余期间改写 `ML4T_OUTPUT_DIR`，并清除以该路径为键的缓存。因此，之后每次调用 `get_case_study_dir` 得到的目录，都与此前解析的目录不同。在没有 workspace 的 canonical 层级上，该路径会进入 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则它会直接拒绝执行——维护者工作树中符合这一条件，但所有干净克隆和 CI 运行都不符合。因此，canonical 模式会打开 `Study.at`：只读形式、单一根目录、不执行激活。
#
# 指定 workspace 运行时，这种路径改写才是目的。运行会读取并报告该 workspace 中登记的行，不会读取其他位置；因此分析必须跟随写入该目录的 `ML4T_OUTPUT_DIR`，而不能从已发布目录读取。`activate()` 会将 `config`、`labels` 和 `features` 链接到该目录；下方的 `CASE_DIR` 则是由层级和 workspace 共同解析出的根目录。
#
# 两种层级都会读取 `WORKSPACE`。此前仅在 preview 分支读取它时，曾导致一个 canonical 运行读取并报告已发布注册表中的内容，而调用者以为读到的是所指定的 workspace——这是 #1100 问题在读取侧的表现。preview 仍必须指定 workspace，因为 preview 没有其他可用的独立位置。
#
# preview 不能拥有已发布模型群组：按设计，`_refuse_preview_activation` 会阻止缩减运行创建模型群组。下方的解析逻辑已能区分这种情况和谱系损坏，并继续比较所有已登记的预测集，因此这里不需要为 preview 设置单独分支——它与 fixture 或干净克隆走相同路径。

# %%
if EXECUTION_TIER == "preview" and not WORKSPACE:
    raise ValueError("preview execution requires WORKSPACE")
if WORKSPACE or EXECUTION_TIER == "preview":
    study = open_study(
        CASE_STUDY,
        execution_tier=EXECUTION_TIER,
        workspace=WORKSPACE or None,
        entry_point="13_model_analysis",
    )
    CASE_DIR = get_case_study_dir(CASE_STUDY)
else:
    CASE_DIR = get_case_study_dir(CASE_STUDY)
    study = Study.at(CASE_DIR, case_study=CASE_STUDY, entry_point="13_model_analysis")

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]
cost_range = setup["costs"]["per_leg_cost_bps_range"]  # [3, 10]

print(f"Case Study: {CASE_STUDY}")
print(f"  Universe: {n_assets} S&P 500 stocks (with listed options)")
print(f"  Label: {PRIMARY_LABEL} (weekly forward return)")
print(f"  CV: {n_splits} expanding-window folds, train={train_size}, val={val_size}")
print(f"  Holdout: {holdout_start} onwards")
print(f"  Trading costs: {cost_range[0]}–{cost_range[1]} bps per leg")

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 预测问题是什么？
#
# **主要目标元组**：`fwd_ret_5d` | 回归 | IC | 每周调仓
#
# 我们预测符合条件的标普 500 成分股未来 5 个交易日的收益，每周在横截面上排序，找出预期短期收益最高的股票。策略买入排名靠前的股票，并每周调仓。
#
# 48 个特征分为三大类：
#
# 1. **股票特征**：多个期限的动量（5 日至 252 日）、风险调整动量、已实现波动率（20 日、63 日）、Garman-Klass 波动率、波动率的波动率，以及横截面排序。
# 2. **期权衍生特征**：30 日平值隐含波动率、7 日和 90 日平值 IV、25-delta 看跌与看涨 IV、风险逆转偏度、IV 期限结构斜率与凸性、IV 动量（5 日、21 日）、IV z 分数，以及隐含与已实现波动率差。
# 3. **基于模型的波动率特征**：GARCH 条件波动率、波动率意外值，以及基于 GARCH 的 IV-RV 差。
#
# 已配置名单包含 633 只当前标普 500 成分股，且这些股票均有上市期权。考虑特征与标签的可用性后，当前验证集各领先模型覆盖 543 至 550 只不同股票。这仍是本书中规模最大的股票横截面，但每个分组中有大量观测并不能替代时间序列证据。每条交易腿的成本为 3–10 bps，体现了标普 500 大盘股的高流动性。
#
# 评估采用 2 个扩展窗口折，每折使用 2 年训练期和 1 年验证期，留出期从 2021 年开始。折数有限是重要约束：所有逐折结论都必须考虑小样本稳定性不足这一点。

# %% [markdown]
# **模型群组不可变，注册表又会保留每一代，因此直接从注册表构造候选集合会把已退役成员与当前成员一并计入。**使用修正后的估计器重新拟合配置时，会发布取代旧快照的新快照；二者仍都可读取，而且注册表读取路径不会据此筛选——`case_studies/utils/registry/queries.py` 中没有出现 `supersed`。若不筛选，重新拟合配置的两代结果就会作为分数近乎相同的独立候选进入排名，最终的领先者数量也会少于表面看起来的策略数。
#
# `POPULATIONS` 中的九个名称会解析到经过筛选的结果。`OfficialPopulation.one` 会返回名称链条中未被后续版本取代的那一代；若链条分叉则拒绝继续，而不是猜测，因此已退役代际不会通过取代它的名称返回。
#
# 注册表完全没有发布任何模型群组，是另一种状态，并不表示链条损坏：例如测试夹具，或尚未运行各批次的干净克隆。`declared_population_members` 会将这种状态与“已声明名称无法解析”区分开；后者属于谱系损坏，且当该模型族已有登记行时会拒绝继续。若没有任何名称声明，下方比较会使用所有已登记的预测集，并明确说明这一点——其结论弱于基于已声明模型群组的结论，但仍可陈述，也不同于把所有内容都筛除。

# %%
# 阶段 1：加载预计算指标（快速路径，不加载原始预测）
raw_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())

# %%
# `produced` 按模型族而非按模型群组记录，因为每条注册记录属于哪个模型群组由该群组自身声明。只要模型族有注册行，其任一声明名称无法解析都会导致拒绝。
_family_produced = dict(
    raw_metrics.group_by("family").len().iter_rows()  # （模型族，数量）
)
_declared, _population_notes = declared_population_members(
    study,
    CASE_DIR,
    POPULATIONS,
    produced={
        model: _family_produced.get(family, 0) for model, family in POPULATION_FAMILY.items()
    },
)
for _note in _population_notes:
    print(_note)

if _declared:
    CURRENT_MEMBERS = frozenset().union(*_declared.values())
    # 仅筛选模型群组成员，并不等于检查成员是否都已到齐。模型群组会在其成员完成拟合前发布，
    # 因此运行中断会使某成员缺失于注册表，而非在注册表中处于未完成状态——随后筛选便会悄然
    # 返回较短的排行榜，下方所有建议都只根据实际到达的结果作出。
    # `load_all_metrics` 会丢弃包含常数预测折的预测集，因为其合并 IC 只按剩余折计算，
    # 因此并非有效模型结果；这些模型群组成员已声明但理应不进入排行榜，
    # 所以应将其计数，而不是报告为缺失。
    _degenerate = degenerate_prediction_hashes(CASE_DIR)
    _arrived = set(raw_metrics.get_column("prediction_hash").unique().to_list())
    _dropped = CURRENT_MEMBERS & _degenerate
    _missing = sorted(CURRENT_MEMBERS - _degenerate - _arrived)
    if _missing:
        raise RuntimeError(
            f"{len(_missing)} declared member(s) never reached the registry: "
            f"{', '.join(_missing[:5])}. The populations were published before their members "
            "finished fitting, so the comparison below would be short without saying so."
        )
    # 已登记也不代表已完成。覆盖记录、汇总指标、逐折指标和预测 parquet 是分别写入的，
    # 因此运行在这些写入之间中断时，排行榜会依据实际写入的内容对成员排名——可能只按其完成的
    # 折计算分数；窗口越短，任务越容易；也可能按一组下游无法读取预测结果的数据排名。
    # 报告每个成员时会说明上述项目中哪些已到位。
    _short = incompletely_registered_predictions(CASE_DIR, CURRENT_MEMBERS)
    if _short:
        _named = ", ".join(f"{h}: {why}" for h, why in sorted(_short.items())[:5])
        raise RuntimeError(
            f"{len(_short)} declared member(s) are registered but unfinished: {_named}. "
            "Ranking them would compare a partial run against complete ones."
        )
    print(
        f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force"
        + (f"; {len(_dropped):,} excluded as degenerate" if _dropped else "")
    )
    raw_metrics = raw_metrics.filter(pl.col("prediction_hash").is_in(CURRENT_MEMBERS))
else:
    CURRENT_MEMBERS = frozenset(raw_metrics.get_column("prediction_hash").unique().to_list())
    print(
        f"no populations declared here; comparing all {len(CURRENT_MEMBERS):,} registered "
        "prediction sets"
    )
all_labels_metrics = (
    raw_metrics.with_columns(
        pl.col("ic_n_days").max().over(["family", "label"]).alias("_family_label_days")
    )
    .filter(
        pl.col("ic_n_days").is_not_null(),
        pl.col("ic_n_days") == pl.col("_family_label_days"),
    )
    .drop("_family_label_days")
)
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
excluded_partial = raw_metrics.height - all_labels_metrics.height
print(f"Pre-computed metrics: {all_metrics.height} entries across {len(families_present)} families")
print(f"  Excluded partial-coverage variants: {excluded_partial}")

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    best_ic = sub["ic_mean_daily"].max()
    best_ic_text = f"{best_ic:+.4f}" if best_ic is not None else "n/a"
    print(
        f"  {fam:20s}  {configs:3d} configs  {checkpoints:3d} checkpoints  best IC={best_ic_text}"
    )

# %% [markdown]
# 模型族盘点可避免不完整的注册表悄然变成模型排行榜。

# %%
EXPECTED_METRIC_FAMILIES = {"linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"}
missing = EXPECTED_METRIC_FAMILIES - set(families_present)
if missing:
    n_present = len(families_present)
    print(
        f"\nWARNING: {n_present}/{len(EXPECTED_METRIC_FAMILIES)} predictive/structural "
        f"families present. Missing: {', '.join(sorted(missing))}"
    )
    print("  Recommendations below may change when missing families are added.")
else:
    print("\nFull predictive/structural coverage: all 5 metric families present.")

# %%
# 每个模型族的最佳模型
best_per_family = best_model_per_family_fast(all_metrics)

print("\nBest model per family:")
print(
    best_per_family.select(
        ["family", "config_name", "checkpoint_value", "ic_mean_daily", "ic_se_hac"]
    )
)

# %%
# 阶段 2a：从注册表加载逐折指标（快速路径，无需读取原始预测）
fold_metrics = load_fold_metrics_from_registry(CASE_STUDY, label=PRIMARY_LABEL)
if fold_metrics.height > 0:
    print(f"Fold metrics from registry: {fold_metrics.height} entries")
else:
    print("No fold_metrics table - will compute from raw predictions")

# %%
# 阶段 2：仅为约 5 个最佳模型加载原始预测（不加载全部 4700 万以上记录）
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    preds = load_predictions(
        CASE_STUDY,
        prediction_hash=row["prediction_hash"],
        family=family,
        label=PRIMARY_LABEL,
        config_name=config,
        checkpoint_value=checkpoint,
    )
    if preds.height > 0:
        representative_preds.append(preds)
        print(f"  Loaded {family}/{config}: {preds.height:,} predictions")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    print("WARNING: No raw predictions could be loaded")

# %%
# 用于时间线的折日期范围
if best_preds.height > 0:
    _date_dtype = best_preds[DATE_COL].dtype
    if _date_dtype == pl.String:
        _date_expr = pl.col(DATE_COL).str.to_datetime(strict=False).cast(pl.Date)
    else:
        _date_expr = pl.col(DATE_COL).cast(pl.Date)
    fold_ranges = (
        best_preds.filter(pl.col("fold_id").is_not_null())
        .with_columns(_date_expr)
        .group_by("fold_id")
        .agg(
            pl.col(DATE_COL).min().alias("val_start"),
            pl.col(DATE_COL).max().alias("val_end"),
        )
        .sort("fold_id")
    )

# %% [markdown]
# <a id="validation-outcomes-stop-before-the-holdout"></a>
#
# ### 验证结果止于留出集之前

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(
        fold_ranges,
        n_splits,
        holdout_start,
        title="Every validation outcome ends before the 2021 holdout",
    )

# %% [markdown]
# 只有 2 折，交叉验证设计十分有限。第 0 折以前 2 年训练、第 3 年验证；第 1 折扩展训练窗口，并在之后的年份验证。留出期（2021 年起）绝不用于模型选择。
#
# 只有 2 折，意味着无法区分系统性表现与特定时期的运气。扩展窗口使第 1 折获得更多训练数据，但若第 1 折恰好处于有利于动量（或均值回归）的市场环境，就无法将数据增加的影响与有利市场环境的影响分开。本 notebook 的所有逐折结论都受这一限制。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了什么？
#
# 在比较结果前，先梳理哪些内容可以相互比较。并非所有模型族都针对所有标签训练；建模章节 11–15 贡献的证据类型也不同：第 11–13 章产生预测结果；第 14 章提取潜在结构；第 15 章估计因果效应。将它们全部放进一个排名，会把不同问题的答案混在一起。

# %%
# 覆盖图：模型族 × 标签 × 证据类型
EVIDENCE_TYPE = {
    "linear": "predictive",
    "gbm": "predictive",
    "tabular_dl": "predictive",
    "deep_learning": "predictive",
    "latent_factors": "structural",
    "causal_dml": "causal",
}
FAMILY_CHAPTER = {
    "linear": "Ch11",
    "gbm": "Ch12",
    "tabular_dl": "Ch12",
    "deep_learning": "Ch13",
    "latent_factors": "Ch14",
    "causal_dml": "Ch15",
}

coverage = (
    raw_metrics.group_by(["family", "label"])
    .agg(pl.col("config_name").n_unique().alias("n_configs"))
    .join(
        all_labels_metrics.group_by(["family", "label"]).agg(
            pl.col("ic_mean_daily").max().alias("best_ic")
        ),
        on=["family", "label"],
        how="left",
    )
    .with_columns(
        chapter=pl.col("family").replace(FAMILY_CHAPTER),
        evidence=pl.col("family").replace(EVIDENCE_TYPE),
    )
    .sort(["family", "label"])
)

print("Coverage Map: Families × Labels")
print(coverage.select(["chapter", "family", "label", "evidence", "n_configs", "best_ic"]))

# %%
# 主要标签覆盖汇总
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
predictive_families = primary_coverage.filter(pl.col("evidence") == "predictive")[
    "family"
].to_list()
structural_families = primary_coverage.filter(pl.col("evidence") == "structural")[
    "family"
].to_list()
    # 计数基于可解析的行，而非表格中的每一行。读者无法解析的注册记录不构成覆盖；
    # 若仅凭这样一条记录就将 `causal_dml` 列为模型族，覆盖图便会包含一个模型族，
    # 而第 7 节不会展示它的证据。
_causal_db = CASE_DIR / "run_log" / "registry.db"
if _causal_db.exists():
    import sqlite3

    from case_studies.utils.registry.store import current_causal_identities

    # 在此处通过读取器自身的路径解析一次，并在下方第 7 节复用。
    # 否则两项检查会逐渐不一致：此处按身份计数，而证据区块只检验单项指标，
    # 因此某行可能在此构成覆盖，却在证据区块被扣留不予展示。`CausalResult.one`
    # 遇到有歧义的标签时会拒绝，而非在两个当前身份中选择其一；`.complete` 契约规定该行
    # 是否包含运行要求产出的内容，其中也包括在要求时提供的反证。
    try:
        CAUSAL_RESULT = CausalResult.one(study, label=PRIMARY_LABEL)
        CAUSAL_REFUSAL = "" if CAUSAL_RESULT.complete else f"{CAUSAL_RESULT.hash} is incomplete"
    except ValueError as _causal_err:
        CAUSAL_RESULT, CAUSAL_REFUSAL = None, str(_causal_err)
    _causal_primary_count = 0 if CAUSAL_REFUSAL else 1
else:
    CAUSAL_RESULT, CAUSAL_REFUSAL = None, "no registry"
    _causal_primary_count = 0
causal_families = ["causal_dml"] if _causal_primary_count else []
all_labels = sorted(coverage["label"].unique().to_list())

print(f"\nPrimary label ({PRIMARY_LABEL}):")
print(f"  Predictive families: {predictive_families}")
print(f"  Structural families: {structural_families or 'none'}")
print(f"  Causal families: {causal_families or 'none'}")
print(f"\nAll labels trained: {all_labels}")

# %% [markdown]
# 覆盖图显示训练分布并不均衡。只有 **GBM 和线性模型**在全部五个标签上都进行了训练。TabM 和第 13 章的时序模型只覆盖主要标签。潜在因子模型覆盖主要标签、10 日收益标签和风险调整收益标签。因果 DML 存储在独立的注册表中，并在第 7 节单独评估。
#
# 证据类型各不相同：4 个预测模型族（linear、GBM、tabular_dl、deep_learning）、1 个结构模型族（latent_factors）和 1 个因果模型族（causal_dml）。下一节的主要排名只比较主要标签上的预测模型族；结构与因果证据会在后续章节分别讨论。

# %% [markdown]
# <a id="3-primary-comparative-view"></a>
#
# ## 3. 主要比较视图
#
# 本节将信号基线检验与模型族排名合并为一个比较视图。首先检查是否有模型能超过线性基线，然后再对模型族进行排序。

# %% [markdown]
# <a id="is-there-forecastable-signal"></a>
#
# ### 是否存在可预测的信号？
#
# 比较模型族之前，先建立基线。如果最简单的模型——在 48 项股票、期权及期权特征上进行 OLS 线性回归——得到的 IC 为零或负值，那么这个横截面的预测问题可能过于困难。鉴于标普 500 是效率最高、研究最充分的股票市场，预期信号会很弱。

# %%
# 线性基线
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean_daily"][0]
            se = baseline["ic_se_hac"][0]
            print(f"Linear baseline ({name}):")
            print(f"  Daily IC mean: {ic:+.4f}" if ic is not None else "  Daily IC mean: n/a")
            if se is not None and se > 0:
                print(f"  HAC SE:        {se:.4f}")
                print(f"  HAC t-stat:    {ic / se:.1f}")
            break

# %%
# 完整排名（前 15）
print(f"\nFull ranking ({all_metrics.height} model × checkpoint variants):")
print(
    all_metrics.head(15).select(
        ["family", "config_name", "checkpoint_value", "ic_mean_daily", "ic_se_hac"]
    )
)

# %% [markdown]
# <a id="one-row-per-family-with-the-interval-beside-the-point-estimate"></a>
#
# ### 每个模型族一行，点估计旁列出区间
#
# 上方按配置和检查点排名，因此检查点较多的模型族会占据更多行。此处将每个模型族缩减为 IC 最高的一行，并在点估计旁列出两倍标准误的 HAC 区间；本节其余内容都以此为比较依据。
#
# 应先看 `covers_zero` 列。如果所有模型族的值都为 true，点估计的排序就不是推断结果所支持的排名；模型族之间的差距也小于各自估计的误差范围。此表正是为了避免仍按点估计排序这一错误。

# %% tags=["results"]
family_leaders = (
    all_metrics.filter(pl.col("ic_mean_daily").is_not_null() & pl.col("ic_se_hac").is_not_null())
    .filter(pl.col("ic_se_hac") > 0)
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family", maintain_order=True)
    .first()
    .select(
        "family",
        "config_name",
        "checkpoint_value",
        "ic_mean_daily",
        "ic_se_hac",
        t_hac=pl.col("ic_mean_daily") / pl.col("ic_se_hac"),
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
# **模型族之间的差距相对于各自估计的不确定性很小。**这是本书中信息效率最高的股票市场；回归目标 `fwd_ret_5d` 最能体现这一点：各点估计彼此接近，也接近零，置信区间则大量重叠。
#
# 因此，阅读本 notebook 其余内容时必须遵守这一限制：若模型族的点估计置信区间彼此重叠，按点估计排序并不能说明模型族本身的差异，只说明这次样本恰好抽到了什么结果。第 6 节中的方向标签以及更长、经过风险调整的期限，都是用同一组特征回答不同问题；股票与期权特征组合的价值应在这些问题上评估。

# %% [markdown]
# <a id="which-model-families-extract-the-most-signal"></a>
#
# ### 哪些模型族提取到的信号最多？
#
# 主要比较为每个模型族选取 IC 最高的配置，并同时考察平均 IC 及其在 2 个折间的一致性。每个模型族只有 2 个数据点，因此统计结论天然较弱：广阔的横截面提高了每折 IC 估计的精度，却无法提高该估计跨时间的稳定性。

# %%
# 阶段 2c：构建折 × 模型族 IC 矩阵，优先使用注册表中的逐折指标。
if fold_metrics.height > 0:
    # 快速路径：使用注册表中预先计算的逐折 IC。
    _best_keys = best_per_family.select("prediction_hash")
    _fm = fold_metrics.join(
        _best_keys,
        on="prediction_hash",
        how="semi",
    )
    if "ic" in _fm.columns and _fm.height > 0:
        fold_ic = _fm.with_columns(
            (pl.col("family") + "/" + pl.col("config_name")).alias("model_label"),
            pl.col("ic").alias("ic_mean"),
        ).select(["model_label", "fold_id", "ic_mean"])
        print(f"Using registry fold_metrics: {fold_ic.height} fold entries")
    else:
        fold_ic = (
            fold_performance_matrix(best_preds, date_col=DATE_COL)
            if best_preds.height > 0
            else pl.DataFrame()
        )
else:
    fold_ic = (
        fold_performance_matrix(best_preds, date_col=DATE_COL)
        if best_preds.height > 0
        else pl.DataFrame()
    )

# %% [markdown]
# <a id="fold-signs-vary-across-family-leaders"></a>
#
# ### 各模型族领先配置的折间符号不同

# %%
if fold_ic.height > 0:
    positive_all_folds = (
        fold_ic.group_by("model_label")
        .agg((pl.col("ic_mean") > 0).all().alias("positive_all"))
        .filter(pl.col("positive_all"))["model_label"]
        .sort()
        .to_list()
    )
    fold_title = (
        f"{', '.join(label.split('/')[0] for label in positive_all_folds)} "
        "stay positive in both folds"
        if positive_all_folds
        else "No family leader stays positive in both validation folds"
    )
    model_labels, fold_cols, matrix = plot_fold_heatmap(
        fold_ic,
        title=fold_title,
    )
else:
    model_labels, fold_cols, matrix = [], [], np.array([])

# %%
# 各模型族的汇总统计
if fold_ic.height > 0:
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
    print("Family performance summary:")
    print(family_stats)

# %% [markdown]
# 这张热图应结合第 3 节的置信区间分层阅读。现在五个模型族的领先配置都已显示，包括检查点为空的 GBM 和线性模型行。各折结果的分散反映了数值集中在零附近。广阔的横截面提高了每折内部估计的精度；但两个折的设计无法证明结果跨时间稳定。整体图像与第 3 节的解读一致：经过 HAC 推断后，`fwd_ret_5d` 上 IC 最高配置的置信区间均包含零；这张热图也不应被视为模型族具有稳定优势的证据。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 跨时间的稳定性
#
# 只有 2 个折，传统稳定性分析（IQR 宽度、双峰检测）没有实际意义。只有 2 个数据点的箱线图也会退化。因此我们关注两个问题：(1) 每个模型族在两个折中是否都为正？(2) 模型族在折间的排名是否变化？

# %% [markdown]
# <a id="two-folds-leave-family-rankings-fragile"></a>
#
# ### 两个折使模型族排名不稳固

# %%
if fold_ic.height > 0:
    plot_fold_boxplot(
        fold_ic,
        title="Two folds leave model-family rankings fragile",
    )

# %% [markdown]
# 只有两个折，而且最高 IC 的点估计都挤在零附近（第 3 节），因此箱线图提供的信息很有限——每个“分布”只有两个点，各模型族之间几乎完全重叠。五个模型族的领先配置中有四个为正且聚集在一起（`tabm_m` 为 0.0155，`pca` 为 0.0099，`lstm_h64` 为 0.0066，`leaves_7_mse` 为 0.0050）；线性模型的领先配置 `enet_f0.08` 较低，为 -0.0022。没有任何模型族在该标签上建立起严格意义上的时间序列稳健性；每日合并计算的 HAC 置信区间（第 3 节）使用的是完整面板，而非两个折汇总值，因此才是约束性推断依据，而不是逐折 IC 的离散程度。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 本节将信号结构、模型复杂度和特征重要性汇总到一个诊断视图中。重点关注三个问题：
#
# 1. **单调性**：较高的预测分数是否对应较高的已实现收益？单调关系可以确认模型具有排序能力。
# 2. **多样性**：不同模型族产生的排序是相似还是不同？模型族之间相关性低，说明集成可能有价值；相关性高，则表示增加复杂度的边际收益递减。
# 3. **特征**：哪些输入驱动预测？期权衍生特征是否值得其数据成本？

# %%
# 计算各模型族最佳模型的预测分组单调性
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    mask = pl.col("prediction_hash") == row["prediction_hash"]

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    buckets = prediction_bucket_monotonicity(model_preds, N_BUCKETS, DATE_COL)
    if buckets.height > 0:
        bucket_results[family] = buckets

# %% [markdown]
# <a id="tabm-has-the-largest-positive-bucket-spread"></a>
#
# ### TabM 的正向分组收益差最大

# %%
if bucket_results:
    unconditional_mean = best_preds["y_true"].mean() if best_preds.height > 0 else None
    plot_bucket_monotonicity(
        bucket_results,
        N_BUCKETS,
        unconditional_mean=unconditional_mean,
        cost_range=cost_range,
        title="TabM has the largest positive bucket spread",
    )

# %% [markdown]
# 解读十分位图时，应同时考虑 6–20 bps 的往返交易成本。TabM 的最高与最低十分位收益差为 27 bps；LSTM 和 PCA 分别为 21 和 14 bps，线性模型为 8 bps，而 GBM 尽管平均 IC 为正，收益差仍约为 -2 bps。按收益差排序与按 IC 排序并不相同：LSTM 的 IC 排名第三，在这里排第二。这正是十分位收益差能够衡量、而秩相关无法体现的内容。只有两个验证折，因此这些毛收益差是诊断指标，而非交易结论。它们也印证了第 3 节的结果：主要标签上的证据较弱，且对模型表示方式敏感。

# %%
# 预测结果的成对相关性
corr_matrix, corr_labels = (
    prediction_correlation_matrix(best_preds, date_col=DATE_COL, entity_col=ENTITY_COL)
    if best_preds.height > 0
    else (np.array([]), [])
)
if corr_matrix.size > 0 and len(corr_labels) >= 2:
    off_diagonal = corr_matrix[np.triu_indices(len(corr_labels), k=1)]
    print(
        f"Daily cross-sectional pairwise rank correlation: mean={off_diagonal.mean():.2f}, "
        f"range=[{off_diagonal.min():.2f}, {off_diagonal.max():.2f}]"
    )

# %% [markdown]
# <a id="model-rankings-share-limited-common-signal"></a>
#
# ### 模型排名之间的共同信号有限

# %%
if corr_matrix.size > 0 and len(corr_labels) >= 2:
    plot_correlation_matrix(
        corr_matrix,
        corr_labels,
        title="Model rankings share limited common signal",
    )

# %% [markdown]
# 成对秩相关先在每个决策时点内计算，再按时间取平均，与横截面排序任务一致。各模型族并非完全冗余，但 GBM 与线性模型的排序有中等程度的相似。由于没有模型族在 `fwd_ret_5d` 上达到可信标准，实际含义不是“集成多个强而多样的信号”，而是“集成多个正交的弱信号”——这更适合第 6 节所述的按标签分配策略（不同模型族在不同标签上的点估计置信区间会排除零），而非第 3 节中的统一平均。此特征集包含股票波动率、期权隐含曲面、动量和期限结构输入；结构模型与监督模型的区分，也与不同提取机制（自编码器因子旋转与特征直接映射到收益）产生实质不同的排序相一致。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度有多大帮助？
#
# 对于有检查点数据的模型，我们观察验证 IC 随训练推进的变化。这能显示边际收益何时开始递减，以及模型是否因增加训练轮次而过拟合。

# %%
# 从预计算指标生成学习曲线（快速路径）
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
if cp_data.height > 0:
    _curve_configs = (
        cp_data.group_by(["family", "config_name"])
        .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
        .filter(pl.col("n_cp") > 1)
        .select("family", "config_name")
    )
    cp_data = cp_data.join(_curve_configs, on=["family", "config_name"], how="semi")
    cp_families = sorted(cp_data["family"].unique().to_list())
else:
    cp_families = []

print(f"Families with checkpoint data: {cp_families}")

# %% [markdown]
# <a id="checkpoint-sensitivity-differs-across-families"></a>
#
# ### 各模型族对检查点的敏感性不同

# %%
if cp_families:
    plot_learning_curves(
        cp_data,
        cp_families,
        titles={family: f"{family} IC across the published checkpoints" for family in cp_families},
    )

# %% [markdown]
# 学习曲线展示了会输出逐检查点指标的模型族的优化动态。最高的日合并 IC 集中在很窄的范围内（第 3 节），因此曲线在绝对数值上都不高；有信息量的是曲线*形态*，而非其*幅度*：
#
# - **潜在因子模型**：在这个宽广面板上，IC 随检查点振荡；检查点选择不稳定，晚期轮次的最高水平也接近早期的最佳值。
# - **表格深度学习（TabM）**：此处不写死具体轮次，而是从曲线读取。每个配置达到最高 IC 的检查点会随声明的训练安排变化——`08_tabular_dl` 会按声明间隔发布预设中的完整轮次预算——因此正文若写出某个轮次，就可能描述 notebook 已不再运行的网格。
#
# 当前 GBM 和第 13 章模型行每个配置只保留一个已选检查点，因此本 notebook 不会将不同配置或不同执行的检查点拼在一起，伪造学习曲线。其训练 notebook 保留了对应具体运行的检查点证据。
#
# 结论是，在 `fwd_ret_5d` 上，没有任何模型族能把晚期检查点增加的容量转化为具有置信区间支持的点估计；在本案例研究中，深度模型适合采用早停。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 特征重要性是本案例研究最重要的小节。核心问题是，期权衍生特征——隐含波动率、偏度、期限结构、看跌看涨比——是否进入最重要的预测变量之列，还是传统股票动量和波动率特征占主导。如果期权特征排名不高，那么昂贵的期权数据就没有增加额外价值。

# %%
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
importance_rows = []
merged = pl.DataFrame()

if gbm_importance is None:
    print("No GBM booster files available. Computing feature-prediction correlation as fallback...")
    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            left_dtype = linear_preds[DATE_COL].dtype
            right_dtype = features_df[DATE_COL].dtype
            if left_dtype != right_dtype:
                target = pl.Datetime("ms")
                linear_preds = linear_preds.with_columns(pl.col(DATE_COL).cast(target))
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(target))
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

# %% [markdown]
# 若无法取得提升树模型的增益数据，则按各折内特征与选定线性模型得分之间的 Spearman 相关性对特征排序。

# %%
if gbm_importance is None and merged.height > 0:
    from scipy.stats import spearmanr

    for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
        fold_data = merged.filter(pl.col("fold_id") == fold)
        for feature in feat_cols:
            values = fold_data[[feature, "y_score"]].drop_nulls()
            if values.height <= 50:
                continue
            correlation, _ = spearmanr(values[feature].to_numpy(), values["y_score"].to_numpy())
            importance_rows.append(
                {
                    "config_name": "linear",
                    "fold_id": int(fold),
                    "feature": feature,
                    "importance": abs(float(correlation)),
                }
            )

# %% [markdown]
# 在每折内先对备用指标进行归一化，再保留出现频率最高的特征，以便原始尺度不同的折之间仍可比较。

# %%
if importance_rows:
    gbm_importance = pl.DataFrame(importance_rows).with_columns(
        (pl.col("importance") / pl.col("importance").max().over(["config_name", "fold_id"])).alias(
            "importance_norm"
        )
    )
    top_features = (
        gbm_importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_imp"))
        .sort("mean_imp", descending=True)
        .head(TOP_N_FEATURES)["feature"]
        .to_list()
    )
    gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))
    print(
        f"Computed feature-score correlation for {len(top_features)} features "
        f"across {merged['fold_id'].n_unique()} folds"
    )

if gbm_importance is not None and gbm_importance.height > 0:
    _n_importance_features = gbm_importance["feature"].n_unique()
    _n_importance_folds = gbm_importance["fold_id"].n_unique()
    print(f"Feature importance: {_n_importance_features} features × {_n_importance_folds} folds")
else:
    print("Feature importance data not available.")

# %% [markdown]
# <a id="term-structure-slope-is-the-most-stable-feature"></a>
#
# ### 期限结构斜率是最稳定的特征

# %%
if gbm_importance is not None and gbm_importance.height > 0:
    plot_feature_importance_heatmap(
        gbm_importance,
        TOP_N_FEATURES,
        title="Term-structure slope is the most stable feature",
    )

# 期权与股票特征对比
    option_keywords = [
        "put_call",
        "skew_rr",
        "vega",
        "theta",
        "delta",
        "gamma",
        "term_struct",
        "term_slope",
        "term_ratio",
        "ivrv",
        "implied",
        "oi_",
        "open_interest",
        "option",
    ]
    all_top_features = (
        gbm_importance.group_by("feature")
        .agg(pl.col("importance_norm").mean().alias("mean_imp"))
        .sort("mean_imp", descending=True)
        .head(TOP_N_FEATURES)["feature"]
        .to_list()
    )
    opt_in_top = [
        f
        for f in all_top_features
        if f.lower().startswith(("iv_", "ivrv_")) or any(kw in f.lower() for kw in option_keywords)
    ]
    eq_in_top = [f for f in all_top_features if f not in opt_in_top]
    print(f"\nOption-derived features in top {TOP_N_FEATURES}: {len(opt_in_top)} - {opt_in_top}")
    print(f"Equity features in top {TOP_N_FEATURES}: {len(eq_in_top)} - {eq_in_top}")

# %% [markdown]
# **排名前列的特征中，股票特征略占多数。**前 15 项中有 8 项来自股票侧，7 项来自期权。期权特征中的五个 IV 水平包括 7 日、30 日和 90 日期限的平值 IV，以及 25-delta 看跌和看涨期权翼；此外还有 30 日平值 IV 的 252 日 z 分数和平值期限比率。8 项股票特征包括 20 日和 63 日已实现波动率、Garman-Klass 波动率，以及 63 日、126 日和 252 日动量及其风险调整和跳过近期值的变体。
#
# 只有两个特征在至少四分之三的折中进入前五：`iv_30_put_25d` 和 `rv_63`。仅有两个折时，这对稳定性的说明力较弱；因此下方的排名应视为覆盖面，而非稳定顺序。
#
# 特征重要性呈现出较细致的结果：
#
# 1. **波动率特征在两类特征中都占主导**：股票侧已实现波动率和期权侧隐含波动率都是最强的单项预测变量。信号本质上与波动率状态定位有关。
# 2. **期权特征增加了覆盖面**：前 15 项中有 7 项显示期权曲面参与了预测，但重要性排名并非消融实验，无法单独识别增量价值。
# 3. **IV-RV 差未入选**：尽管理论上它是最有意思的期权特征，ivrv_spread 并未进入前 15。这可能反映了个股层面的高噪声。
# 4. **动量特征居于次要位置**：63 日、126 日和 252 日动量以及 `mom_skip_recent` 均有出现，但没有一个进入排名前列；这说明在标普 500 周频选股中，纯价格动量可能不如波动率状态重要。
#
# 特征层面的视图说明股票与期权的联合结构仍值得检验。但它不能解释主要标签上哪个模型族更优：该标签上的潜在因子领先模型是 PCA，而且所有模型族领先配置的置信区间仍包含零。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、期限与市场状态
#
# 信号强度可能随预测目标、预测期限和市场状态而变化。本节会分别考察这三个维度。

# %% [markdown]
# <a id="multi-label-comparison"></a>
#
# ### 多标签比较
#
# 本案例研究共训练了五个标签：主要标签 `fwd_ret_5d`（周频回归）、较长期的回归标签（`fwd_ret_10d`）、风险调整变体（`fwd_ret_risk_adj_5d`），以及两个方向标签（`fwd_dir_5d`、`fwd_dir_10d`）。下方森林图针对每个标签展示各模型族 IC 最高配置的点估计及其 HAC 区间；标记为“no run”的图块表示该模型族没有针对该标签训练，这本身也是诊断的一部分。

# %%
multi_rows = []
for lbl in [PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL]:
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
    families=["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors", "causal_dml"],
    labels=[PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL],
    label_display={
        "fwd_ret_5d": "fwd_ret_5d (weekly, primary)",
        "fwd_ret_10d": "fwd_ret_10d (biweekly)",
        "fwd_ret_risk_adj_5d": "fwd_ret_risk_adj_5d (vol-scaled)",
        "fwd_dir_5d": "fwd_dir_5d (binary direction, weekly)",
        "fwd_dir_10d": "fwd_dir_10d (binary direction, biweekly)",
    },
    title="Where each family lands, one panel per label",
)

# %% [markdown]
# 各标签的覆盖并不均衡。主要标签 `fwd_ret_5d` 上，五个预测与结构模型族都有注册结果；因果 DML 的主要标签估计值则在第 7 节单独展示。`fwd_ret_10d` 和 `fwd_ret_risk_adj_5d` 上只有线性、GBM 和潜在因子模型有运行结果；TabM、第 13 章的深度模型以及 causal_dml 均缺席。两个方向标签上只有线性和 GBM 有运行结果——深度模型族和潜在因子模型都没有针对二元目标重新训练。Causal_dml 缺失图块的原因相同：该模型族只在主要标签上运行了一次 ATE。
#
# **应看哪些面板的区间排除了零，而非哪个点估计最高。**第 3 节中的主要标签上，各模型族的区间都覆盖零；其他回归标签未必如此，若某标签的区间不含零，这就是本 notebook 对该目标所能作出的最强结论。下表会统计这类情况，而不是留给读者目测。
#
# 此外，还值得从面板中读出两点。**领先的模型族会随目标变化**——在一个标签上领先的模型族未必在另一个标签上领先；若出现这种情况，证据支持按标签路由模型，而非某一个模型族全面占优。**方向标签提出的是另一个问题**：将目标改为涨跌方向属于不同的问题，在一些案例研究中，它能让回归估计无法与零区分的模型族显出效果。此处是否如此，可从面板中判断。

# %% [markdown]
# <a id="regime-sensitivity"></a>
#
# ### 市场状态敏感性
#
# 标普 500 股票与期权数据有一个自然的市场状态变量：VIX（或其代理指标——横截面收益离散度）。在高波动时期，隐含波动率曲面包含更多关于未来收益的信息，因此期权特征应更有信息量。在低波动环境中，期权价格较低、IV 曲面较平，期权数据带来的增量信号会减弱。

# %%
# 计算条件于市场状态的 IC
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    mask = pl.col("prediction_hash") == row["prediction_hash"]

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_ic = regime_ic.with_columns(pl.lit(family).alias("family"))
        regime_results.append(regime_ic)

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="model-performance-changes-sign-across-volatility-regimes"></a>
#
# ### 模型表现会随波动率状态改变符号

# %%
if regime_df.height > 0:
    plot_regime_bars(
        regime_df,
        title="Model performance changes sign across volatility regimes",
    )

# %% [markdown]
# **应观察各模型族的表现是同向变化还是反向变化。**本节的前提是：当隐含波动率曲面信息量更高时，期权特征也应包含更多信息；这会体现为大多数模型族在高波动率分组中表现改善。另一种可能是模型族的表现改变符号且方向相反，这说明固定的模型族排名不可靠，而非证明可以按市场状态择时。
#
# 两种解读都受到同一限制：只有两个验证折，再按波动率分组后，每组剩余的日期很少，因此此处的符号变化不足以作为按市场状态调整策略权重的证据。这项测量有价值，但不应据此交易。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构性与因果证据
#
# 并非所有模型章节都会产生可比较的预测分数。第 14 章（潜在因子）提取结构；第 15 章（因果 DML）估计处理效应。这两类方法需要分别提供证据。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# 五种潜在因子模型都在已配置的标普 500 股票与期权名单上进行了训练。验证集横截面广阔，期权隐含特征也很丰富，因此这是本书中信息量最大的潜在因子案例研究。即使监督模型在主要标签上的 IC 区间跨越零，结构模型仍能提取稳定的因子结构，并在 10 日和波动率标准化期限上达到置信区间排除零的标准（第 6 节中的 PCA 在两个标签上均如此）。

# %%
# `load_fold_extras` 读取 `run_log/training/<training_hash>/fold_extras.json`，因此接收的是训练哈希，
# 而非估计器名称。传入名称会解析到不存在的目录，所有查找都返回 None，筛选后字典变空；
# 于是下方每个 `if "<model>" in lf_extras` 区块都悄然不输出任何内容，尽管旁边的说明仍在描述图中结果。
# 不会抛出异常，因为模型未保存 extras 文件时，文件缺失本身是合法结果。
#
# 训练哈希必须来自已发布成员，而非该估计器的任意运行：此处登记了 44 次潜在因子训练运行，
# 且每次都写入了 fold extras；因此若只按估计器选择，就会把已被取代拟合的诊断显示在当前拟合得分旁。
# `_declared` 是各模型当前生效的模型群组，与上方排行榜用于排名的集合相同；
# 所选成员正是摘要中打印 IC 的那个成员。
lf_models = ["pca", "ipca", "cae", "sdf", "sae"]


def _published_training_hash(model: str) -> str | None:
    """model 对应得分最高的已发布成员所使用的训练运行。"""
    members = _declared.get(model) if _declared else None
    if not members:
        return None
    scored = raw_metrics.filter(
        pl.col("prediction_hash").is_in(list(members)), pl.col("label") == PRIMARY_LABEL
    ).sort("ic_mean_daily", descending=True, nulls_last=True)
    if scored.height == 0:
        return None
    best = scored.row(0, named=True)["prediction_hash"]
    with sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as _db:
        found = _db.execute(
            "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?", (best,)
        ).fetchone()
    return found[0] if found else None


lf_training = {m: _published_training_hash(m) for m in lf_models}
lf_extras = {m: load_fold_extras(CASE_STUDY, h) for m, h in lf_training.items() if h}
lf_extras = {m: e for m, e in lf_extras.items() if e is not None}
_lf_silent = sorted(m for m in lf_models if m not in lf_extras)
if _lf_silent:
    # 应明确命名，而不是留下一张空图。若某模型的 extras 无法读取，便不显示其诊断；
    # 应告知读者是哪个模型以及原因，而非留空。
    print(
        "No fold extras for: "
        + ", ".join(f"{m} (training {lf_training[m] or 'unresolved'})" for m in _lf_silent)
    )

# 从注册表打印 IC 汇总
lf_metrics = all_labels_metrics.filter(
    pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
)
if lf_metrics.height > 0:
    lf_best = (
        lf_metrics.group_by("config_name")
        .agg(ic=pl.col("ic_mean_daily").max())
        .sort("ic", descending=True)
    )
    print(f"Latent factor IC on {PRIMARY_LABEL}:")
    for row in lf_best.iter_rows(named=True):
        print(f"  {row['config_name']:6s}: {row['ic']:+.4f}")

    # 展示最佳监督模型作为对照
    sup_metrics = all_labels_metrics.filter(
        pl.col("family").is_in(["linear", "gbm", "tabular_dl", "deep_learning"]),
        pl.col("label") == PRIMARY_LABEL,
    )
    if sup_metrics.height > 0:
        sup_best = sup_metrics.sort("ic_mean_daily", descending=True).head(1)
        print(f"\nBest supervised: {sup_best['family'][0]} IC={sup_best['ic_mean_daily'][0]:+.4f}")

print(f"\nFold extras available: {list(lf_extras.keys())}")

# %% [markdown]
# <a id="pca-variance-decomposition"></a>
#
# #### PCA 方差分解

# %%
if "pca" in lf_extras:
    var_ratios = [e["explained_variance_ratio"] for e in lf_extras["pca"]]
    mean_var = np.mean(var_ratios, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], layout="tight")
    axes[0].bar(range(1, len(mean_var) + 1), mean_var, color=COLORS["blue"])
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Variance Explained")
    axes[0].set_title("Component variance", loc="left")

    axes[1].plot(range(1, len(mean_var) + 1), np.cumsum(mean_var), marker="o", color=COLORS["blue"])
    axes[1].set_xlabel("Components")
    axes[1].set_ylabel("Cumulative Variance")
    axes[1].set_title("Cumulative variance", loc="left")
    axes[1].axhline(0.5, ls="--", color=COLORS["neutral"], alpha=0.5)
    fig.suptitle(
        "How much of the validation variance the retained factors account for",
        x=0.02,
        ha="left",
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    show_with_alt(
        fig,
        "Two panels. Left: a bar per retained principal component, height the share of "
        "validation variance that component explains, averaged over folds. Right: the same "
        "shares accumulated left to right as a line with a marker per component, against a "
        "dashed reference line at one half.",
    )

# %% [markdown]
# **解读**：碎石图展示了方差如何集中在规模广阔的股票与期权验证横截面上。曲线起始处陡降，说明少数主导因子解释了大部分变异，这与标普 500 收益中广为人知的因子结构一致。累计曲线显示，在股票与期权的联合特征空间中，需要多少个主成分才能覆盖大多数横截面变动。

# %% [markdown]
# <a id="ipca-characteristic-loadings-gamma-matrix"></a>
#
# #### IPCA 特征载荷（$\Gamma$ 矩阵）
#
# $\Gamma$ 矩阵将 48 个股票与期权特征映射为潜在因子载荷。若期权隐含特征（IV、偏度、期限结构）具有较大载荷，说明模型捕捉到了基于波动率状态的因子结构。

# %%
if "ipca" in lf_extras:
    last_fold = lf_extras["ipca"][-1]
    if "Gamma" in last_fold:
        Gamma = np.array(last_fold["Gamma"])
        n_chars, n_factors = Gamma.shape

# 加载特征名称
        feat_names = []
        for fname in ["financial.parquet", "model_based.parquet"]:
            fpath = CASE_DIR / "features" / fname
            if fpath.exists():
                cols = pl.scan_parquet(fpath).collect_schema().names()
                feat_names.extend(
                    c
                    for c in cols
                    if c not in {"symbol", "timestamp", "date", "asset"}
                    and not c.startswith("fwd_")
                )

    # 每个因子的前 10 个特征
        n_top = min(10, n_chars)
        panel_count = min(3, n_factors)
        size_key = {1: "single_tall", 2: "dual_h_tall", 3: "triple_h_tall"}[panel_count]
        fig, axes = plt.subplots(1, panel_count, figsize=FIGSIZE[size_key], layout="tight")
        if panel_count == 1:
            axes = [axes]
        for k, ax in enumerate(axes):
            col = Gamma[:, k]
            top_idx = np.argsort(np.abs(col))[-n_top:][::-1]
            labels = [feat_names[i][:25] if i < len(feat_names) else f"feat_{i}" for i in top_idx]
            vals = col[top_idx]
            colors = [COLORS["blue"] if v > 0 else COLORS["negative"] for v in vals]
            ax.barh(range(n_top), vals, color=colors)
            ax.set_yticks(range(n_top))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_title(f"Factor {k + 1}")
            ax.invert_yaxis()
        fig.suptitle("IPCA: Top Characteristics per Factor")
        fig.tight_layout()
        show_with_alt(
            fig,
            "One horizontal bar panel per IPCA factor. Each panel lists the characteristics "
            "with the largest absolute loading on that factor, longest at the top, drawn blue "
            "where the loading is positive and red where it is negative.",
        )

# %% [markdown]
# **解读**：$\Gamma$ 矩阵揭示了 48 个特征中哪些特征驱动时变因子载荷。显著出现的期权隐含特征（IV 水平、偏度、期限结构）表明 IPCA 捕捉到了由波动率状态驱动的因子旋转——随着 IV 曲面变化，载荷也会变化，从而形成不同于静态 PCA 成分的因子。

# %% [markdown]
# <a id="cae--sae-training-convergence"></a>
#
# #### CAE / SAE 训练收敛情况
#
# CAE 和 SAE 在标普 500 股票与期权面板上的训练都在配置的轮次预算内收敛，但本案例研究中逐折 IC 的轨迹（第 5 节学习曲线）并非单调变化。下方损失曲线展示了优化过程本身在各折间是否稳定，从而区分“优化器未收敛”和“优化器已收敛，但折间 IC 波动较大”。

# %%
for model_name in ["cae", "sae"]:
    if model_name not in lf_extras:
        continue
    loss_curves = []
    for fold in lf_extras[model_name]:
        losses = fold.get("epoch_losses", {})
        if losses:
            epochs = sorted(int(k) for k in losses)
            loss_curves.append((fold["fold_id"], epochs, [losses[str(e)] for e in epochs]))
    if not loss_curves:
        continue
    fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
    for fold_id, epochs, values in loss_curves:
        ax.plot(epochs, values, alpha=0.6, label=f"Fold {fold_id}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{model_name.upper()} loss converges across available folds", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    show_with_alt(
        fig,
        "One line per walk-forward fold, training loss on the vertical axis against epoch on "
        "the horizontal, with a legend naming the folds.",
    )

# %% [markdown]
# **解读**：如果有损失历史，损失曲线可展示自编码器架构的收敛行为。平滑、单调下降表示对横截面因子结构的学习较稳定。若损失波动或非单调，则说明模型对这一广阔股票池中的小批次组成较敏感，与上方 IC 学习曲线中观察到的检查点不稳定性相符。

# %% [markdown]
# <a id="sdf-sharpe-ratios"></a>
#
# #### SDF 夏普率

# %%
if "sdf" in lf_extras:
    sharpes = [e.get("sdf_sharpe", None) for e in lf_extras["sdf"]]
    sharpes = [s for s in sharpes if s is not None]
    if sharpes:
        print(f"SDF Sharpe across folds: mean={np.mean(sharpes):.3f}, std={np.std(sharpes):.3f}")
        print(f"  Range: [{min(sharpes):.3f}, {max(sharpes):.3f}]")

# %% [markdown]
# **解读**：SDF 夏普率衡量定价核为横截面定价的能力。SDF 的目标是最小化定价误差，与 IC 所衡量的横截面排序目标并不一致，因此 SDF 在 `fwd_ret_5d` 上的预测 IC（见上方潜在因子 IC 汇总）弱于其样本内因子夏普率，是预期内的结果，而非缺陷。即使排序 IC 较小，定价核框架仍可用于第 14 章的无套利分解练习。

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果 DML（第 15 章）

# %%
# 从专用注册表表中加载主要标签的因果 DML 证据。
#
# `causal_runs` 以 `causal_hash` 为键，该身份信息涵盖折与安慰剂设计
# 结构、随机种子、预测期限、行数上限和开发截止日期。若使用任何不同设计重新运行
# 因果 notebook，同一标签下会写入第二条记录，而非替换第一条；因此只按 `label`
# 选择可能会列出两项无法区分的估计值，并将已被取代的运行计入一道门槛，即使
# 声明运行本身未能通过。`current_causal_identities` 是读取器自身的解析规则：身份
# 版本为当前版本、层级匹配且尚未被取代；本区块按该规则筛选。
#
# 无法解析到任何记录的行会被报告，而非静默丢弃。通过 `register_causal_run` 写入的
# 注册记录没有 `identity_version`，因此会进入表格，却无法被任何读取器解析；若在此将其
# 作为案例研究的因果证据展示，就会把实际不可检索的内容呈现为可检索。
import json as _json
import sqlite3

from case_studies.utils.registry.store import IDENTITY_VERSION as CAUSAL_IDENTITY_VERSION
from case_studies.utils.registry.store import current_causal_identities
from case_studies.utils.warning_policy import apply_notebook_warning_policy

apply_notebook_warning_policy()

_db_path = CASE_DIR / "run_log" / "registry.db"
causal_rows = []
causal_unresolvable = []
if _db_path.exists():
    with sqlite3.connect(_db_path) as _con:
        _resolvable = set(current_causal_identities(_con, label=PRIMARY_LABEL))
        _cur = _con.execute(
            "SELECT causal_hash, label, treatment, dml_effect, dml_se_hac, p_value_hac, "
            "naive_effect, confounding_bias_pct, refutation_p, n_obs, embargo, "
            "confounders_json, spec_json, supersedes_hash "
            "FROM causal_runs WHERE label = ? ORDER BY causal_hash",
            (PRIMARY_LABEL,),
        )
        _fetched = _cur.fetchall()
        _cols = [c[0] for c in _cur.description]
        # 记录每条取代记录退役的哈希，以便将退役记录称为已退役，
        # 而非没有标记。
        _retired_by = {
            dict(zip(_cols, row))["supersedes_hash"]: dict(zip(_cols, row))["causal_hash"]
            for row in _fetched
            if dict(zip(_cols, row))["supersedes_hash"]
        }
        for row in _fetched:
            d = dict(zip(_cols, row))
            _spec_json, _supersedes = d.pop("spec_json"), d.pop("supersedes_hash")
            d["confounders"] = _json.loads(d.pop("confounders_json"))
            if d["causal_hash"] in _resolvable:
                causal_rows.append(d)
            else:
                causal_unresolvable.append((d["causal_hash"], _spec_json, _supersedes))

# 属于 `current_causal_identities` 是必要条件，但并非充分条件。读取器实际调用的是
# `CausalResult.one`；只有该标签恰有一个当前身份时，它才会解析成功。注册表有歧义时，
# 它会拒绝而非自行选择；返回结果还带有自己的 `complete` 契约。若有两个当前身份，
# 下表就会列出两项无法区分的估计值，门槛计数也会按两项计算；若其中一项不完整，
# 也会被计为因果覆盖。成员检查无法发现这两种情况，因此此处还会运行读取器自身的解析。
# 覆盖图上方也使用同一解析结果，因此两处不会出现分歧。
if CAUSAL_REFUSAL or CAUSAL_RESULT is None:
    causal_rows = []
else:
    causal_rows = [row for row in causal_rows if row["causal_hash"] == CAUSAL_RESULT.hash]
if CAUSAL_REFUSAL:
    print(f"No causal evidence is reported: {CAUSAL_REFUSAL}")

if causal_unresolvable:
    # 逐条说明每个记录被排除的原因，而非对所有记录套用同一种解释。
    # `current_causal_identities` 会因三种原因排除记录，每种情况都需要
    # 不同处理：身份版本过时，需要将 notebook 改为使用解析器；
    # preview 记录对 canonical 读取不可见，这是正确行为，无需处理；
    # 被取代的记录则是已退役证据，后续运行有意替代了它。用同一条消息解释这三种情况，
    # 会让读者去修复实际上没有坏的问题。
    _why = []
    for _hash, _spec_json, _supersedes in causal_unresolvable:
        _spec = _json.loads(_spec_json or "{}")
        if _hash in _retired_by:
            _why.append(f"{_hash}: superseded by {_retired_by[_hash]}")
        elif _spec.get("identity_version") != CAUSAL_IDENTITY_VERSION:
            _why.append(
                f"{_hash}: identity version {_spec.get('identity_version') or 'absent'}, "
                f"not {CAUSAL_IDENTITY_VERSION} - registered through `register_causal_run`, "
                "which cannot stamp one"
            )
        elif str(_spec.get("execution_tier", "canonical")) != "canonical":
            _why.append(f"{_hash}: {_spec.get('execution_tier')} tier, not canonical")
        else:
            _why.append(f"{_hash}: excluded by the resolver for a reason not classified here")
    print(
        f"{len(causal_unresolvable)} causal row(s) for {PRIMARY_LABEL} do not resolve and are "
        "not reported below. " + "; ".join(_why) + "."
    )


def _fmt(val, spec):
    return format(val, spec) if val is not None else "n/a"


if causal_rows:
    print(f"Causal DML - {len(causal_rows)} run(s):")
    for r in causal_rows:
        ate = r["dml_effect"]
        se = r["dml_se_hac"]
        t = ate / se if (ate is not None and se) else None
        print(
            f"  {r['label']:14s} treatment={r['treatment']:24s} "
            f"ATE={_fmt(ate, '+.6f')}  SE_HAC={_fmt(se, '.6f')}  "
            f"t={_fmt(t, '+.2f')}  p={_fmt(r['p_value_hac'], '.3g')}  "
            f"bias%={_fmt(r['confounding_bias_pct'], '+.1f')}  "
            f"refutation_p={_fmt(r['refutation_p'], '.2f')}"
        )
else:
    print("No causal DML results available for this case study")

# %% [markdown]
# 因果 DML 在调整已声明的混杂因素后，估计 `ivrv_spread` 对周频远期收益的条件效应。上方输出行展示调整后效应、Driscoll–Kraay 标准误、同样本上的朴素系数、二者之间带符号的调整量，以及分块置换 p 值。
#
# **两项诊断可能得出不同结论，避免把它们合并成一个数字解读。**面板稳健推断检验该系数能否与零区分。分块置换检验则在打乱处理与结果的时间关系后，判断其 HAC t 统计量是否异常——比较的是 t 统计量而非效应大小，因为置换后的处理变量仍保留了构成效应分母的残差方差；若比较效应大小，零分布会变窄，从而更容易通过。某个系数可能在第一项检验中无法与零区分，却在第二项检验中显得异常，因为二者检验的是不同问题；两项检验都不检验未观测混杂。
#
# `bias%` 是最需要谨慎解读的量。它表示同一批行上朴素系数与调整系数之差占调整系数的比例；数值小意味着已声明的混杂因素几乎没有改变估计值，而不表示没有需要调整的因素。
#
# DML 系数是条件处理效应估计，而非横截面 IC，因此不纳入上方的模型族比较。其因果解释仍依赖条件可忽略性、重叠性和 SUTVA；此处任何输出都无法检验这些假设。

# %% [markdown]
# <a id="calibration-do-prediction-intervals-reach-their-nominal-coverage"></a>
#
# ### 校准：预测区间能否达到名义覆盖率？
#
# 点 IC 告诉我们平均而言排序是否正确，却不能说明模型的*不确定性*是否校准良好。此处测量的区间宽度正是 `conformal_weighted` 分配器用于确定仓位的宽度：对每个标的，基于决策时点 `t - h` 已知的所有绝对残差进行校准，其中 `h` 是该标签以数据步数计的预测期限；若某标的残差太少，则回退到合并所有标的后得到的分位数。当决策对应的绝对残差落在半宽度以内时，视为覆盖；`n_uncalibrated` 统计未通过预热期、因而不计入任何覆盖率的决策数。
#
# 实际覆盖率明显低于名义水平，说明残差尺度估计过于乐观——模型出错的频率和幅度都超过训练期分布所暗示的程度。区间宽度以其所针对结果的标准差为单位报告，因此收益尺度不同的模型族仍可比较；在覆盖率相当时，区间越窄越有用。
#
# 应将其视为残差离散程度的诊断，而非保证。Split conformal 的有限样本覆盖率性质（Vovk 等，2005；Lei 等，2018）要求校准分数与评估分数可交换，但收益残差并不可交换；而且仓位分配流程不会读取区间或覆盖率水平——区间宽度只是波动率估计的替代量。完整的 conformal 工具（CQR、ACI）见第 12 章 §12.6 和 `11_conformal_gbm`。
#
# 每行对应主要标签上该模型族 IC 最高的配置。这是模型层面的排名，并非筛选流程的排名——每个选择阶段都依据验证回测夏普率排序。此处使用它，是因为这项诊断发生在任何回测排序之前。

# %%
conformal_df = conformal_coverage_diagnostic(CASE_STUDY, label=PRIMARY_LABEL)
conformal_df

# %%
if conformal_df.height > 0:
    pivot = conformal_df.pivot(
        on="nominal_level",
        index=["family", "config_name"],
        values=["empirical_coverage", "mean_interval_width_frac_std"],
    )
    print("Empirical coverage and width (× std of returns) at 80/90/95% nominal:")
    print(pivot)

# %% [markdown]
# **应在同一列中将各模型族的实际覆盖率与名义水平对照，并一并查看区间宽度。**覆盖率低于名义水平，表示区间在样本外过窄：决策时遇到的残差比此前已知信息所暗示的更大。宽度以对应结果的标准差为单位，因此只有在覆盖率相近时宽度更小，模型族才能称区间更紧。
#
# 需要关注的是系统性短缺——每个模型族在每个名义水平上都低于目标——而非某一个模型族不达标。系统性短缺说明的是样本问题，而非模型问题：用于校准宽度的残差与据以评估的残差不可交换，而 conformal 分位数依赖可交换性，市场状态变化会破坏这一条件。
#
# **系统性短缺能够和不能够说明什么。**`conformal_weighted` 会在每个时点、每一侧内部按 `1/width` 归一化，因此若宽度尺度整体偏小，这一比例会抵消，所有权重保持不变。真正进入投资组合的是标的之间宽度的*差异*，而本表并不衡量这些差异：它衡量的是跨决策时点汇总后，残差相对于区间宽度的尺度。因此，覆盖短缺说明不确定性估计偏乐观；在依据宽度调整仓位前，应先查看其横截面差异——但仅凭短缺不能认定任何仓位过大。若短缺具有系统性，可考虑第 12 章第 12.6 节的在线更新扩展。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前判断与交接
#
# 我们将证据汇总为明确建议。并非每个训练过的模型都值得进入回测；推进脆弱模型会浪费计算资源，也会带来对过拟合回测配置的虚假信心。

# %% [markdown]
# 折级摘要可补充按日合并的选择统计量，但不应将两个折视为精确的抽样分布。


# %%
def fold_stability(
    family: str, config: str, ic_mean: float, ic_std: float
) -> tuple[float, float, float, float]:
    label_key = f"{family}/{config}"
    fam_folds = (
        fold_ic.filter(pl.col("model_label") == label_key) if fold_ic.height > 0 else pl.DataFrame()
    )
    if fam_folds.height > 0:
        fold_ics = fam_folds["ic_mean"].to_numpy()
        return (
            float(np.median(fold_ics)),
            float(np.std(fold_ics)),
            float((fold_ics > 0).mean()),
            float(np.min(fold_ics)),
        )
    return ic_mean, ic_std, float(ic_mean > 0), ic_mean


# %% [markdown]
# 建议综合考虑每日 IC 的符号、两个折间的稳定性和已实现分组收益差。它们仍是验证诊断，而非留出集结论。

# %%
synthesis_rows = []
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    ic_mean = row["ic_mean_daily"]
    median_ic, std_ic, pct_pos, worst = fold_stability(
        family, config, ic_mean, row.get("ic_std") or 0
    )
    spread = 0.0
    if family in bucket_results:
        b = bucket_results[family]
        if b.height >= 2:
            spread = (
                b.filter(pl.col("bucket") == N_BUCKETS)["mean_return"][0]
                - b.filter(pl.col("bucket") == 1)["mean_return"][0]
            )
    if median_ic > 0 and pct_pos > 0.6 and spread > 0:
        recommendation = "Backtest"
    elif ic_mean > 0:
        recommendation = "Backtest (marginal)"
    else:
        recommendation = "Exclude"
    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic_mean": round(ic_mean, 4),
            "ic_median": round(median_ic, 4),
            "ic_std": round(std_ic, 4),
            "pct_positive": round(pct_pos, 2),
            "worst_fold": round(worst, 4),
            "spread_bps": round(spread * 10000, 0),
            "recommendation": recommendation,
        }
    )

synthesis = pl.DataFrame(synthesis_rows).sort("ic_mean", descending=True)
print("Synthesis Table:")
print(synthesis)

# %% [markdown]
# <a id="which-label-and-family-pairs-have-an-interval-that-excludes-zero"></a>
#
# ### 哪些标签—模型族配对的区间不包含零
#
# 本 notebook 全文都在为这个问题铺垫，因此这里直接计数，而不只作描述。HAC 区间不含零的配对，是此处能够作出的最强结论；其他结果都是点估计，其排序差距小于自身的不确定性。

# %% tags=["results"]
credible = (
    multi_label_df.filter(pl.col("ic_ci_lo").is_not_null() & pl.col("ic_ci_hi").is_not_null())
    .with_columns(excludes_zero=(pl.col("ic_ci_lo") > 0) | (pl.col("ic_ci_hi") < 0))
    .sort("ic_mean_daily", descending=True, nulls_last=True)
)
print(f"{credible.height} label-family pairs carry an interval")
print(f"{credible.get_column('excludes_zero').sum()} of them exclude zero")
credible.select(
    "label", "family", "config_name", "ic_mean_daily", "ic_ci_lo", "ic_ci_hi", "excludes_zero"
)

# %% [markdown]
# <a id="recommendations"></a>
#
# ### 建议
#
# **先看上表，再读下文。**哪些配对进入回测，取决于其区间是否排除零，而非点估计是否最高；这些建议也取决于符合条件的配对构成。
#
# 解读分为三个层级。
#
# **区间不包含零的配对**是有证据支持的候选项。如果主要标签没有这样的配对，而其他标签上有，则应按**标签路由**配置策略袖套：在有证据支持的标签上运行，而不是只因案例研究以主要标签命名就用主要标签。之所以能这样做，是因为每个模型族都针对所有已声明标签拟合，而非只针对交易标签拟合。
#
# **点估计为正但区间覆盖零的配对**既不构成证据，也不会因此被淘汰。若要继续推进，应依据回测所衡量的内容——计入成本和换手后的收益——而非秩相关。只在主要标签上训练的模型族也应如此解读：它没有出现在其他标签上是覆盖缺口，并非有关该模型族的结果；要弥补缺口，就需要在这些标签上训练。
#
# **因果估计采用不同的分析框架，不参与此处排名。**它是针对一个已声明处理变量的条件处理效应，而非横截面排序信号。
#
# **第 7 节的校准结果会影响对每个层级的判断。**第 7 节测量的是 `conformal_weighted` 分配器会使用的区间宽度，因此结果针对的是该分配器，而非一般意义上的区间；不过它测量的是宽度尺度，而非横截面差异，分配器只使用后者。如果样本外覆盖不足，按这些宽度确定仓位前应检查在线更新校正，但这本身并不构成淘汰任何候选项的理由。
#
# <a id="forecast-representation"></a>
#
# ### 预测值的使用方式
#
# 回测中应按以下方式使用预测值：
#
# - **按排名选取**：按 `y_score` 排序并取横截面最高十分位，与第 5 节十分位收益差诊断采用的切分相同。
# - **按标签路由**：根据上表所示证据，将每个策略袖套配置到相应标签，而不是让所有模型族都使用主要标签。
# - **集成**：第 5 节的成对秩相关用于判断平均是否有帮助。若区间都覆盖零的模型族之间相关性低，这只是弱信号之间的多样性；将弱信号平均并不会产生强信号。应根据 conformal 区间宽度是否较窄来加权，而非依据点估计大小。

# %% [markdown]
# <a id="the-option-feature-question"></a>
#
# ### 期权特征的价值
#
# 期权衍生特征是否值得其数据成本？本 notebook 可以限定答案的范围，但无法定论；应明确说明这一边界。
#
# **本 notebook 展示的内容**：第 5 节排名的重要特征中有多少个来自期权，以及哪些标签—模型族配对的区间不包含零。两项结果均已在上文列出。
#
# **本 notebook 未展示的内容**：这些特征是否带来了增量价值。本案例研究没有进行只用股票特征的消融实验，因此无法将同一模型在有无期权曲面特征时的结果进行比较。某特征重要性排名靠前，只说明模型使用了它，并不表示没有它模型表现就会更差——一个相关的股票特征可能以零额外数据成本提供相同信息。
#
# **对考虑是否购买数据的读者而言**：这个问题仍未解决，消融实验可以给出答案。仅用股票特征拟合已声明菜单中的模型，并比较两种模型群组，就能把本段的讨论替换为测量结果。
#
# <a id="what-this-analysis-does-not-tell-us"></a>
#
# ### 本分析没有说明什么
#
# - **经过 conformal 校正的仓位规模**：第 7 节显示，五个模型族的区间覆盖率都不足，区间宽度低估了样本外残差尺度。这些宽度已会随时间扩大，而非固定不变——每次确定仓位时，都会依据截至该决策时点已知的残差重新校准——因此尚待回答的不是是否应解除宽度冻结，而是直接针对覆盖率的自适应规则（ACI，第 12 章 §12.6）是否表现更好。第 7 节测量的是尺度，而 `conformal_weighted` 只使用横截面上的宽度差异；因此，在据此确定仓位前应先测量这些横截面差异，而不是据此认定某个候选模型有问题。
# - **每周调仓的交易成本**：十分位收益差绝对值较小，必须覆盖流动性较高的标普 500 股票每次往返交易 6–20 bps 的成本；每周调仓还会因换手而累积成本拖累。
# - **期权数据成本**：OptionMetrics 或 CBOE 等供应商的标普 500 期权数据每年费用为 \$5,000–\$50,000；期权衍生特征的依据来自 PCA 在其他回归标签上的结果，应通过明确的消融实验检验，而非根据周频监督预测推断。
# - **幸存者偏差**：配置的 633 只股票名单来自当前仍在标普 500 且有上市期权的成分股；前瞻性股票池还会包含后来被移除的股票。
# - **容量**：标普 500 股票日交易额超过 \$100M；按第 3 节较小 IC 对应的仓位规模，在当前验证面板约 55 只股票的十分位组合不会受到容量限制。
#
# **下一步**：用 [`14_backtest`](14_backtest.ipynb) 进行策略模拟，用 [`15_portfolio_management`](15_portfolio_management.ipynb) 确定仓位规模，并用 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 查看端到端结果。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **看区间，不看排序。**在主要回归标签上，各模型族的点估计相对于各自标准误都很接近，因此它们之间的排序并非结果。第 8 节的表格统计了哪些标签—模型族配对的区间不含零；这个计数才是发现。
#
# 2. **证据可能出现在交易标签之外的其他标签上。**由于每个模型族都针对所有已声明标签进行了拟合，可以将策略袖套路由到其证据所支持的目标上。只有上游未选定单一标签时，才有这种选择。
#
# 3. **因果估计回答的是不同问题，不是排序信号。**它衡量一个已声明处理变量的条件效应；面板稳健推断与置换诊断可能得出不同结果，而且二者都不能检验识别假设。
#
# 4. **只有信号本身值得平均时，预测多样性才有价值。**各模型族区间均覆盖零时，成对秩相关较低代表的是弱信号之间存在多样性；与将它们集成为一组相比，按标签路由的分配方式更适合作为第 20 章的输入。
#
# 5. **此处不进行任何选择。**IC 衡量排序是否正确，而非据此交易的策略在计入成本和换手后是否盈利。[`14_backtest`](14_backtest.ipynb) 会在本 notebook 比较的所有模型的所有检查点中，依据验证回测夏普率作出选择。
#
# **下一步**：[`14_backtest`](14_backtest.ipynb) 将这些预测用于模拟交易。
