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
# <a id="etf-models-compared-which-of-these-signals-is-real"></a>
#
# # ETF 模型对比：哪些信号真实有效
#
# 七个 notebook 已在这一面板上拟合模型，覆盖五个模型系列和两个标签期限。每个 notebook 都根据自己的声明菜单报告了自身结果。**它们都无法说明自己与其他模型
# 的比较结果**，因为当时没有其他模型结果可供对照。
#
# 本 notebook 就是为此而设。它读取本案例研究中登记的所有预测集，将各模型系列及其不确定性放在同一坐标轴上，并提出三个问题：信号有多强、在滚动前推各折中
# 是否一致，以及不同模型系列找到的是同一种信号还是不同信号。
#
# **这是一个跨资产面板，信号在此处的含义也随之不同。**投资范围混合了行业股票基金、国家基金、债券基金、商品基金和货币基金，因此模型需要排序的不是哪家公司被错价，
# 而是哪种宏观暴露当前得到回报。这些工具本身已经分散化，因此该面板上的横截面信息系数按单只股票横截面的标准来看较小——剩余可供模型发现的特质变动更少。
#
# **本 notebook 不进行选择。**选择依据是最佳验证集回测 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中针对本 notebook 所描述的模型群体进行。
# 本 notebook 中的每个数值都来自验证折，而案例研究进行到这里时这些验证折已被反复查看；留出集只会在
# [`20_strategy_analysis`](20_strategy_analysis.ipynb) 中打开一次。
#
# **学习目标**
#
# - 根据置信区间而非排名来阅读模型系列比较结果。
# - 区分信息系数均值与其背后的逐折一致性。
# - 判断两个模型系列发现的是相同信号还是不同信号，以及由此能得出什么结论。
# - 说明结构性证据和因果证据为何应与预测排名分开阅读。
#
# **书中参考**：本 notebook 连接第三部分（模型，第 11 至 15 章）和第四部分（策略实施，第 16 至 20 章）。各章洞察 notebook 会跨案例研究比较一个模型系列；
# 本 notebook 则在单个案例研究中比较所有模型系列。
#
# **前置条件**：[`06_linear`](06_linear.ipynb) 至 [`12_causal_dml`](12_causal_dml.ipynb) 已登记的结果是本 notebook 的读取对象；
# [`05_evaluation`](05_evaluation.ipynb) 提供每个数值所依据的滚动前推各折。
#
# **写入内容**：无。本 notebook 不拟合模型、不登记运行，也不打开留出集。

# %%
"""在同一面板上比较所有已登记的 ETF 模型系列，但不从中选择。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import CausalResult, open_study, split_unpublished_members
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
    plot_label_horizon_forest,
    plot_learning_curves,
    plot_regime_bars,
)
from case_studies.utils.notebook_render import (
    conformal_coverage_diagnostic,
    fold_heatmap_with_ci,
    headline_forest_plot,
    holdout_decay_table,
    selection_adjusted_leader_table,
)
from case_studies.utils.registry import load_prediction_index
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 63
# 尽管下方不会读取这两个名称，此处仍保留绑定，以便测试框架强制使用预览层级并提供工作区——`tests/pm_helpers.py` 中的
# `_declares_tier_and_workspace` 会专门查找这一对变量。若没有它们，规范分支会在原地重新生成内容，而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取登记表之前，先打开研究。在预览层级下，打开研究会激活工作区并在进程范围内重设 `ML4T_OUTPUT_DIR`；之后所有
# `get_case_study_dir` 调用都会基于该目录解析。如果提前构造 `CASE_DIR` 或指标表，它们会指向已发布登记表，而之后读取的内容则来自预览登记表。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]
costs = setup["costs"]
per_share_usd = costs["per_share"]
default_half_spread_usd = costs["default_half_spread_usd"]
# 分桶单调性图层需要以基点表示的区间，而本案例研究按每股美分计价；下方两个数值分别代表投资范围中流动性较高端和行业基金端。
COST_RANGE_BPS = [5, 15]

print(f"Case Study: {CASE_STUDY}")
print(f"  Universe: {n_assets} ETFs (equities, bonds, commodities, FX, sectors)")
print(f"  Label: {PRIMARY_LABEL} (monthly rebalancing)")
print(f"  CV: {n_splits} rolling-window folds, train={train_size}, val={val_size}")
print(f"  Holdout: {holdout_start} onwards")
print(
    f"  Trading costs: ${per_share_usd:.4f}/share + tiered half-spread "
    f"(mega 0.5¢, sector 1¢, default {default_half_spread_usd * 100:.0f}¢)"
)

# %% [markdown]
# <a id="1-the-prediction-problem-and-the-shape-of-the-evidence"></a>
#
# ## 1. 预测问题与证据形式
#
# **目标变量为 `fwd_ret_21d`**：预测每只基金在决策日之后 21 个交易日内的总收益，然后在每次调仓时进行横截面排序。回测构建的策略会持有排序靠前的基金，
# 并按月再平衡，因此模型需要正确把握的是同一日期内的相对顺序，而非任何一个预测值的绝对水平。相应指标是信息系数——预测横截面与实际横截面的排序相关性，
# 并对各日期取平均。
#
# 与本书其他案例相比，该面板的比例关系较为特殊。日期数远多于基金数，这与单只股票横截面正好相反，也使潜在因子方法在此处适用：少数共同变动可能解释
# 一百只基金的收益，而这些基金类别——股票行业、债券、商品、货币——本身构成具有经济意义的低秩结构。
#
# 这些特征完全来自价格数据：跨度从一周到一年的动量、经自身波动率调整的动量、波动率本身、技术指标，以及收益率曲线斜率。这里没有基本面数据或另类数据，
# 因此模型在这里发现的任何规律都只与价格历史有关。
#
# 上方打印的数量来自 `config/setup.yaml` 和实际产物，因此描述的是本次运行，而非重复陈述编写本文时曾成立的数值。

# %% [markdown]
# **这里描述的是各模型系列的哪一代。**`prediction_metrics` 是一份目录，不记录沿革：模型 notebook 重新拟合后，会在同一模型群体名称下发布新一代，
# 被替换的旧一代仍会保留为完整记录，且其模式版本未变。因此，单独读取目录会使同一模型系列出现两次——一次是当前发布版本，一次是此前版本——而下方各项比较
# 所选的代表配置可能是已经退役的旧版本。
#
# `split_unpublished_members` 会查询模型群体沿革；被排除的行会打印出来，而非静默丢弃，因此可对照登记表审计计数。
#
# 它检查的是成员**是否归属某个群体**，而非是否退役；前者的问题更强，也是 [`14_backtest`](14_backtest.ipynb) 已采用的搜索范围规则。两者的差别在于从未
# 被任何群体列出的身份：若一行是在 notebook 声明模型群体之前写入的，就没有任何模型发布者将其退役。因此，按退役情况拆分时它仍会通过，并可能在下方每项比较中
# 代表其模型系列，却不在模型选择规则的范围内。该登记表中共有 60 行此类记录，全部由后来已迁移到研究边界并以真实身份重新发布的 notebook 写入。

# %% [markdown]
# **指标目录中存在记录，不等于该记录符合选择资格。**本节读取 `prediction_metrics`，其中列出了每个已评分的预测集。
# [`14_backtest`](14_backtest.ipynb) 搜索的是 `load_prediction_index`，它会因指标表无法展示的原因丢弃某些行：身份代次已被替代、某折预测坍缩为常数、
# 或产物缺失。只出现在前一份目录、而未出现在后一份目录中的模型系列会在此列出，并且从不参与交易——因此，读者从本 notebook 得到的比较可能覆盖比选择规则实际运行
# 更多的模型系列。下方会打印这两组结果，并明确列出差异，而非让读者从两个清单中自行推断。

# %%
# 阶段 1：加载所有标签的预计算指标（覆盖情况和多标签分析）
all_labels_metrics = load_all_metrics(CASE_STUDY, label=None).filter(pl.col("label").is_not_null())

_generations = split_unpublished_members(study, all_labels_metrics)
all_labels_metrics = _generations.live
print(f"Registered metric rows: {_generations.live.height + _generations.retired.height:,}")
if _generations.retired.is_empty():
    print("Not published by any current population: none")
else:
    print(f"Not published by any current population: {_generations.retired.height:,}")
    print(
        _generations.retired.group_by("family", "config_name")
        .agg(n=pl.len())
        .sort("n", descending=True)
    )

all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

if all_metrics.height == 0:
    raise RuntimeError(f"No metrics found for {CASE_STUDY} / {PRIMARY_LABEL}")

families_present = sorted(all_metrics["family"].unique().to_list())
print(f"Pre-computed metrics: {all_metrics.height} entries across {len(families_present)} families")

for fam in families_present:
    sub = all_metrics.filter(pl.col("family") == fam)
    configs = sub["config_name"].n_unique()
    checkpoints = sub["checkpoint_value"].drop_nulls().n_unique()
    best_ic = sub["ic_mean"].max()
    best_ic_text = f"{best_ic:+.4f}" if best_ic is not None else "n/a"
    print(
        f"  {fam:20s}  {configs:3d} configs  {checkpoints:3d} checkpoints  best IC={best_ic_text}"
    )

# 覆盖完整性检查。`causal_dml` 不在此集合中：如下面的因果 DML 小节所述，它写入 `causal_runs`，而非 `prediction_metrics`；将它列在这里会导致每次运行都
# 报告一个无论如何拟合都无法补齐的缺项。
EXPECTED_FAMILIES = {"linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"}
missing = EXPECTED_FAMILIES - set(families_present)
# 已评分不等于符合选择资格。候选索引无法访问的模型系列会在此列出，并且不会参与交易。
SELECTABLE_FAMILIES = set(
    load_prediction_index(CASE_STUDY, label=PRIMARY_LABEL, split="validation")["family"]
    .unique()
    .to_list()
)
reported_only = sorted(set(families_present) - SELECTABLE_FAMILIES)

if missing:
    print(
        f"\nSCORED: {len(families_present)}/{len(EXPECTED_FAMILIES)} forecasting families. "
        f"Missing: {', '.join(sorted(missing))}"
    )
    print("  Recommendations below may change when missing families are added.")
else:
    print(f"\nAll {len(EXPECTED_FAMILIES)} forecasting families are scored below.")
print(f"Selectable by the backtest stages: {', '.join(sorted(SELECTABLE_FAMILIES))}")
if reported_only:
    print(
        f"SCORED BUT NOT SELECTABLE: {', '.join(reported_only)}. Registered, scored, and "
        "unreachable from every backtest stage, so the traded comparison is over "
        f"{len(SELECTABLE_FAMILIES)} families rather than {len(families_present)}."
    )

# %%
# 每个模型系列的最佳模型
best_per_family = best_model_per_family_fast(all_metrics)

print("\nBest model per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 阶段 2：仅为约 5 个最佳模型加载原始预测（而非全部 4,700 万条以上记录）
representative_preds = []

for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    # 按哈希而非属性加载：模型系列、配置和检查点无法识别具体代次，因此重新拟合后，已退役行与当前行会共享这三项属性，并在此处被拼接到一起。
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
    # 将 DATE_COL 统一为 Datetime 类型（parquet 中可能存储为 Date 或 String）
    if best_preds.height > 0 and best_preds[DATE_COL].dtype == pl.String:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).str.to_datetime())
    elif best_preds.height > 0 and best_preds[DATE_COL].dtype == pl.Date:
        best_preds = best_preds.with_columns(pl.col(DATE_COL).cast(pl.Datetime("ms")))
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    print("WARNING: No raw predictions could be loaded")

# %%
# 获取时间轴所需的各折日期范围
if best_preds.height > 0:
    fold_ranges = (
        best_preds.filter(pl.col("fold_id").is_not_null())
        .group_by("fold_id")
        .agg(
            pl.col(DATE_COL).min().cast(pl.Date).alias("val_start"),
            pl.col(DATE_COL).max().cast(pl.Date).alias("val_end"),
        )
        .sort("fold_id")
    )

# %% [markdown]
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间轴

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 每折都在固定的 10 年滚动窗口上训练，并在随后的年份验证。各折按时间顺序编号：第 0 折验证最早的年份（2016），第 7 折验证留出期之前最近的年份（2023），
# 相应的 10 年训练窗口逐步向前滚动。留出期（2024 年起）从不用于模型选择。
#
# 由于窗口固定为 10 年而非扩展窗口，因此每折看到的训练数据量相同；各折之间不同的是每个验证年份所处的市场状态（2020 年新冠冲击、2022 年利率冲击）。
# 只在少数几折上有效的模型可能学到的是特定市场状态的模式，而非持续存在的结构。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了什么？
#
# 在比较结果之前，先列出哪些内容可以比较。并非所有模型系列都针对全部标签进行训练；而且，五个建模章节提供的证据类型不同：第 11 至 13 章生成预测，
# 第 14 章提取潜在结构，第 15 章估计因果效应。将这三类内容放在同一排名中，就相当于对三个不同问题进行排名。

# %%
# 覆盖映射：模型系列 × 标签 × 证据类型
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
    all_labels_metrics.group_by(["family", "label"])
    .agg(
        pl.col("config_name").n_unique().alias("n_configs"),
        pl.col("ic_mean").max().alias("best_ic"),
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
# 主标签覆盖情况汇总
primary_coverage = coverage.filter(pl.col("label") == PRIMARY_LABEL)
predictive_families = primary_coverage.filter(pl.col("evidence") == "predictive")[
    "family"
].to_list()
structural_families = primary_coverage.filter(pl.col("evidence") == "structural")[
    "family"
].to_list()
causal_families = primary_coverage.filter(pl.col("evidence") == "causal")["family"].to_list()
all_labels = sorted(coverage["label"].unique().to_list())

print(f"\nPrimary label ({PRIMARY_LABEL}):")
print(f"  Predictive families: {predictive_families}")
print(f"  Structural families: {structural_families or 'none'}")
print(f"  Causal families: {causal_families or 'none'}")
print(f"\nAll labels trained: {all_labels}")

# %% [markdown]
# 在任何比较之前，首先查看覆盖映射。它说明每个模型系列针对哪些标签进行了拟合；此处读取实际情况而非直接声明，因为从未拟合的模型系列和拟合后没有效果的模型系列，
# 在结果表中看起来完全相同。
#
# 这三类证据并非同一概念下的三个等级。**预测型**模型系列根据特征行预测收益，并依据它们对横截面的排序能力进行比较。**结构型**模型估计低维因子结构，
# 并由此得到预测；由于策略会使用 IC，因此它们也会与预测型模型系列按 IC 比较，但它们估计的对象并不相同。**因果型**证据回答的是关于现实世界的问题，而非排序
# 问题，因此会在第 7 节单独报告，不纳入此处比较。将三者放在同一排名中，就相当于对三个不同问题进行排名。
#
# 这里声明了两个标签——对应月度调仓期限的 `fwd_ret_21d` 和对应周度调仓期限的 `fwd_ret_5d`——上方覆盖情况显示它们并非覆盖程度相同。除非另有说明，
# 本 notebook 中所有跨模型系列比较都使用主标签；第 6 节会对照阅读这两个期限。

# %% [markdown]
# <a id="3-what-each-familys-leading-configuration-achieved"></a>
#
# ## 3. 各模型系列的领先配置表现
#
# 比较从基线开始，而非从领先配置开始。如果对特征矩阵进行普通最小二乘——最简单的尝试，不加正则化，也不引入非线性——完全得不到信息系数，那么复杂模型
# 实际上是在一个没有可预测内容的问题上进行比较；正确结论应当指向面板，而非这些模型。

# %%
# 线性基线
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean"][0]
            std = baseline["ic_std"][0] if baseline["ic_std"][0] is not None else 0
            print(f"Linear baseline ({name}):")
            print(f"  IC mean:  {ic:+.4f}" if ic is not None else "  IC mean:  n/a")
            if std > 0:
                print(f"  IC std:   {std:.4f}")
                t_stat = (ic if ic is not None else 0) / (std / np.sqrt(n_splits))
                print(f"  t-stat:   {t_stat:.1f} (across {n_splits} folds)")
            break

# %% [markdown]
# 此处只显示全覆盖配置。如果某个配置在部分折上的预测退化为常数，该折的每日 IC 就未定义，且 `ic_n_days` 较小；因此它的平均值是在比其他配置更少的折上
# 计算的，所代表的量也不同。

# %%
_full_days = all_metrics["ic_n_days"].max()
forest_df = (
    all_metrics.filter(
        pl.col("ic_mean_daily").is_not_null(),
        pl.col("ic_n_days") == _full_days,
    )
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("family")
    .first()
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .select(
        "family",
        "config_name",
        "ic_mean_daily",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_n_days",
    )
)
print("Validation IC with HAC 95% CI (highest-IC config per family):")
print(
    forest_df.select(
        "family",
        "config_name",
        pl.col("ic_mean_daily").round(4).alias("ic"),
        pl.col("ic_ci_lo").round(4).alias("ci_lo"),
        pl.col("ic_ci_hi").round(4).alias("ci_hi"),
        pl.col("ic_t_hac").round(2).alias("t_hac"),
        pl.col("ic_n_days").cast(pl.Int64).alias("n_days"),
    )
)

# %%
forest_fig = headline_forest_plot(
    forest_df,
    ic_col="ic_mean_daily",
    ci_lo_col="ic_ci_lo",
    ci_hi_col="ic_ci_hi",
    label_col="config_name",
    family_col="family",
    title=f"ETFs / {PRIMARY_LABEL}: daily-pooled IC with HAC 95% intervals",
)
_ic = forest_df["ic_mean_daily"]
show_with_alt(
    forest_fig,
    "Forest plot of each model family's highest daily-pooled information coefficient with its "
    "HAC 95% confidence interval, one row per family. Counted from the frame: "
    f"{forest_df.height} families, IC from {_ic.min():+.4f} to {_ic.max():+.4f}, "
    f"{int((forest_df['ic_ci_lo'] > 0).sum())} with an interval entirely above zero.",
)

# %% [markdown]
# **区间才是结果；点估计只是对它的概括。**上方每一行都是一个模型系列中 IC 最高的配置，并附有 Driscoll-Kraay 95% 区间。之所以采用这种区间，是因为这些 IC
# 是针对重叠标签计算的每日相关性，所以相邻日期之间存在依赖，普通标准误会小得多。
#
# 依次查看三个方面：
#
# - **哪些区间不包含零。**这些是该面板能够支持其存在信号的模型系列。若某个模型系列的区间跨过零，则尽管它在表中有排名，其效应方向为正这一点仍无法与没有信号区分。
# - **哪些区间彼此重叠。**如果两个区间高度重叠，数据就没有确定它们之间的排序；阅读按点估计排序的表格并据此声称它们有高低之分，是在提出区间并不支持的结论。
# - **是否有模型系列明显优于其他系列。**如果存在这样的系列，它就是该面板上最强的单项证据，值得进一步询问它有何不同。第 7 节会依据这个问题拆分潜在因子模型成员。
#
# **此处只显示全覆盖配置。**某个配置若在部分折上的预测退化为常数——常见情形是 L1 惩罚过强、所有系数都变成零——那么这些折上的每日 IC 就未定义，
# 其平均值也只基于较少的折计算。将它与在全部折上测量的配置排名比较，等于比较两个不同的量，因此应将其排除，而非加脚注后展示。

# %% [markdown]
# <a id="fold-by-fold-not-on-average"></a>
#
# ### 逐折查看，而非只看平均值
#
# 下方比较会查看每个模型系列领先配置在各折中的表现，而非只看折间平均值。如果某个配置的平均 IC 最高是由一两个表现突出的窗口带来的，它并不是更可信的选择；
# 单靠平均值无法说明属于哪种情况。

# %%
# 根据原始预测构建“折 × 模型系列”的 IC 矩阵
fold_ic = (
    fold_performance_matrix(best_preds, date_col=DATE_COL)
    if best_preds.height > 0
    else pl.DataFrame()
)

# %% [markdown]
# <a id="fold-by-family-with-the-uncertain-cells-muted"></a>
#
# ### 各模型系列的逐折表现，并弱化不确定的单元格
#
# 如果某折内信息系数在统计上不能可信地与零区分，该单元格就会弱化显示：
# - 使用双侧正态近似，在 5% 水平上，将该折 IC 与其折内分散程度进行比较。保留颜色的单元格表示 IC 相对于该折内的变化程度较大；这与平均 IC 最高的单元格并不相同。

# %%
fold_heatmap_fig = fold_heatmap_with_ci(
    CASE_STUDY,
    label=PRIMARY_LABEL,
    title=f"ETFs / {PRIMARY_LABEL}: fold IC by family, muted where not credibly nonzero",
)
show_with_alt(
    fold_heatmap_fig,
    "Heatmap of the within-fold information coefficient, one row per model family and one column "
    "per walk-forward fold, with cells muted to grey where the within-fold IC is not credibly "
    "different from zero at the five percent level.",
)

# %%
# 各模型系列的汇总统计量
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
# **热图回答了平均值无法回答的问题。**模型系列的平均 IC 可能对应两种非常不同的情况：每一折都重复出现的温和正向结果，或只有两折较高、其他折毫无效果。
# 前者反映面板整体性质，后者则只反映两个年份。横向阅读一行即可看出是哪一种。
#
# 弱化显示能让这种解读保持诚实：如果考虑该折内部的分散程度后，折内 IC 不能可信地与零区分，该单元格就会变灰。因此，一行虽然平均值看起来不错、但大部分单元格
# 为灰色，说明其平均值是由少数非灰色单元格支撑的。
#
# 下方各模型系列的数据表以数值呈现相同信息：`pct_positive` 表示该模型系列表现为正的频率，`worst_fold` 表示其最差年份的表现，`mean_ic` 与 `median_ic`
# 之间的差距则显示平均值是否被某一折拉动。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 时间稳定性
#
# 由两个突出窗口支撑的平均 IC，与在每个窗口都重复出现的平均 IC，数值可能相同，但描述的是不同情况。对运行多年、无法选择遇到哪种市场状态的策略而言，
# 后者可以作为仓位配置的依据，前者则是在押注日历时期。本节会将它们区分开。

# %% [markdown]
# <a id="the-spread-of-each-familys-fold-results"></a>
#
# ### 各模型系列逐折结果的分布

# %%
plot_fold_boxplot(fold_ic)

# %% [markdown]
# 箱线图将每个模型系列的八个逐折 IC 放在同一坐标轴上。箱体表示四分位距，因此箱体较窄意味着该模型系列在每个窗口上的结果大致相同；下须对应最难坚持持有的年份。
#
# **对必须在市场状态尚未知晓时部署的策略而言，下须代表的数值具有决定意义。**平均值较高但最差折表现不佳的模型系列，等于押注会遇到哪些年份；平均值温和、
# 箱体紧凑的模型系列，则每年提供相近的结果，因而更适合据此配置仓位。抽象地说，二者没有绝对优劣；同时查看这两项，是因为只看平均 IC 会完全掩盖这种差别。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 除汇总 IC 外，我们还会考察预测的*结构*。需要回答两个诊断问题：
#
# 1. **单调性**：预测分数越高，实际收益是否也越高？单调关系可以确认模型的排序能力。
# 2. **多样性**：不同模型系列产生的排序相似还是不同？模型系列之间相关性低，说明集成可能有价值；相关性高，则说明增加复杂度的边际收益递减。

# %%
# 计算各模型系列最佳模型的预测分桶单调性
bucket_results = {}
for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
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
plot_bucket_monotonicity(
    bucket_results,
    N_BUCKETS,
    unconditional_mean=best_preds["y_true"].mean() if best_preds.height > 0 else None,
    label_name="21-Day Return",
    cost_range=COST_RANGE_BPS,
)

# %% [markdown]
# 单调性图验证了各模型系列确实具有排序能力。上方已计算每个模型系列的最高分桶与最低分桶之间的收益差，以及收益优势与成本之比。实际含义是：使用该信号进行 Top-N
# 选择时，需要偏向 ETF 投资范围中流动性较高的部分：最大型基金每边交易成本为 2–5 个基点，而主题 ETF 和国家 ETF 的成本为 10–20 个基点。除非组合偏向流动性较高的
# 工具，否则交易成本会吞噬这部分收益优势。

# %%
# 成对预测相关性
corr_matrix, corr_labels = (
    prediction_correlation_matrix(best_preds, date_col=DATE_COL, entity_col=ENTITY_COL)
    if best_preds.height > 0
    else (np.array([]), [])
)

# %% [markdown]
# <a id="figure-5-prediction-correlation-across-models"></a>
#
# ### 图 5：模型间预测相关性

# %%
plot_correlation_matrix(corr_matrix, corr_labels)

# %% [markdown]
# **预测相关矩阵能回答各模型系列是否在做不同的事。**无论架构如何，如果两个模型给出的排序几乎相同，它们就只是同一模型的两种实现：将二者组合不会增加价值，
# 应保留较简单的那个。若两个模型给出的排序相关性较弱，则说明它们对某些内容存在分歧，组合后可能优于任一单独模型。
#
# 相关矩阵是作出该决策的输入，而非决策本身。集成会在综合章节中执行，并且只考虑也通过信号阶段回测的模型系列；在此处存在有价值分歧的一对模型，仍可能有一个成员本身毫无价值。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度有多少帮助？
#
# 对于包含检查点数据的模型，我们会观察验证 IC 随训练过程如何变化。这可以显示边际收益从何处开始递减，以及模型是否会因增加训练轮次而过拟合。

# %%
# 从预计算指标绘制学习曲线（快速路径）
cp_data = all_metrics.filter(pl.col("checkpoint_value").is_not_null())
cp_families = (
    cp_data.group_by("family")
    .agg(pl.col("checkpoint_value").n_unique().alias("n_cp"))
    .filter(pl.col("n_cp") > 1)["family"]
    .to_list()
    if cp_data.height > 0
    else []
)

print(f"Families with checkpoint data: {cp_families}")

# %% [markdown]
# <a id="figure-6-learning-curves"></a>
#
# ### 图 6：学习曲线

# %%
plot_learning_curves(cp_data, cp_families)

# %% [markdown]
# **检查点是配置身份的一部分，而非训练方式的细节。**曲线上的每个点都是单独登记、拥有自身哈希的预测集，因此选择检查点就等于选择模型；这与在不同架构之间选择，
# 依据的是同样的证据并遵循同一套规则。
#
# 曲线主要用于观察形状。曲线上升后趋于平缓，说明继续训练的收益递减，平台区间内如何选择影响不大。曲线上升后又下降，说明模型开始拟合训练窗口，而非真实结构；
# 其转折位置值得关注。曲线始终未离开零值，则说明无论训练多久，该配置都没有学到有效内容。
#
# 置信带说明了为何不能把峰值直接视为选择依据：如果置信带相对于曲线上的差异较宽，最高检查点与相邻检查点就无法区分；选取最大值实际上是在选择噪声。

# %% [markdown]
# <a id="which-features-the-forecasts-rest-on"></a>
#
# ### 预测依赖哪些特征
#
# 单次拟合的特征重要性只能说明这一次拟合。某项重要性若在每个滚动前推折中都重复出现，才是关于整个面板的证据；若只在某一折中出现，则说明模型发现了该窗口的
# 局部特征。下方热图旨在展示这种差异：只有某特征所在行持续呈深色时，它才较可信；不是只要某处颜色很深就可信。

# %%
# 优先尝试 GBM 基于提升器的特征重要性；若不可用，则回退到特征与预测相关性
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)

if gbm_importance is None:
    # 回退方案：计算特征-预测 IC（每个特征与 y_score 之间的相关性）
    print("No GBM booster files available. Computing feature-prediction correlation as fallback...")

    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]

        # 将最佳线性模型预测与特征拼接
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            # 转换为预测数据框自身的时间戳类型，而非指定某个单位：Polars 不会自动拓宽不同 datetime 单位后再连接。
            timestamp_dtype = linear_preds.schema[DATE_COL]
            if features_df.schema[DATE_COL] == pl.String:
                features_df = features_df.with_columns(pl.col(DATE_COL).str.to_datetime())
            if features_df.schema[DATE_COL] != timestamp_dtype:
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(timestamp_dtype))
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

            # 分别按每折计算各特征与 y_score 的相关性
            importance_rows = []
            for fold in sorted(merged["fold_id"].unique().drop_nulls().to_list()):
                fold_data = merged.filter(pl.col("fold_id") == fold)
                for feat in feat_cols:
                    vals = fold_data[[feat, "y_score"]].drop_nulls()
                    if vals.height > 50:
                        from scipy.stats import spearmanr

                        corr, _ = spearmanr(vals[feat].to_numpy(), vals["y_score"].to_numpy())
                        importance_rows.append(
                            {
                                "config_name": "linear",
                                "fold_id": int(fold),
                                "feature": feat,
                                "importance": abs(float(corr)),
                            }
                        )

            if importance_rows:
                gbm_importance = pl.DataFrame(importance_rows)
                # 按折归一化
                gbm_importance = gbm_importance.with_columns(
                    (
                        pl.col("importance")
                        / pl.col("importance").max().over(["config_name", "fold_id"])
                    ).alias("importance_norm")
                )
                # 筛选排名靠前的特征
                top_features = (
                    gbm_importance.group_by("feature")
                    .agg(pl.col("importance_norm").mean().alias("mean_imp"))
                    .sort("mean_imp", descending=True)
                    .head(TOP_N_FEATURES)["feature"]
                    .to_list()
                )
                gbm_importance = gbm_importance.filter(pl.col("feature").is_in(top_features))
                print(
                    f"Computed feature-prediction correlation for {len(top_features)} features across {merged['fold_id'].n_unique()} folds"
                )

if gbm_importance is not None and gbm_importance.height > 0:
    print(
        f"Feature importance: {gbm_importance['feature'].n_unique()} features × {gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    print("Feature importance data not available.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热图

# %%
plot_feature_importance_heatmap(gbm_importance, TOP_N_FEATURES)

# %% [markdown]
# 由于已保存的 GBM 提升器没有具名特征，特征重要性热图使用了回退方法（特征与预测之间的 Spearman 相关性）。数值按每折归一化到 [0, 1]。
# 在 8 折中至少 6 折进入前 5 名的特征，是较可信的信号来源；只出现一两次的特征可能捕捉的是特定市场状态下的噪声。
#
# 这些特征涵盖从一周到一年的动量、经自身波动率调整的动量、波动率本身、技术指标和收益率曲线斜率。使用回退方法时，测量的是每个特征在该折中与线性模型预测
# 的一致程度，而非模型对该特征的依赖程度——与模型使用的某个特征相关的特征，即使模型完全没有使用它，也会得到较高分数。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、期限和市场状态
#
# 本节回答两个问题：期限较短时信号会增强还是减弱？模型排名是否取决于市场状态？这两者对策略设计都很重要。

# %% [markdown]
# <a id="the-same-families-at-a-shorter-horizon"></a>
#
# ### 相同模型系列在更短期限上的表现
#
# 此处声明了两个标签期限：对应月度调仓频率的 `fwd_ret_21d`，以及对应周度调仓频率的 `fwd_ret_5d`。下方各面板并列展示每个模型系列在每个期限上的
# IC 最高配置及其 HAC 区间；标注“未运行”的格子表示该模型系列从未针对该期限进行拟合，而非拟合后没有结果。
#
# 这项比较可以回答两个问题：横截面信号在一个期限上是否强于另一个期限，以及各模型系列之间的排序在两个期限上是否相同。如果一个模型系列在某一期限领先、
# 而在另一期限没有领先，那么它的优势更多与期限有关，而非模型本身。

# %%
multi_rows = []
for lbl in [PRIMARY_LABEL] + [l for l in all_labels if l != PRIMARY_LABEL]:
    lbl_metrics = all_labels_metrics.filter(pl.col("label") == lbl)
    # 完整覆盖检查（见上方 forest_df）：排除每日 IC 只在部分折上有定义的配置，确保每个模型系列在各期限上的领先配置均有完整覆盖，而非部分覆盖的离群值。
    _lbl_full = lbl_metrics["ic_n_days"].max()
    lbl_metrics = lbl_metrics.filter(pl.col("ic_n_days") == _lbl_full)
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
        "fwd_ret_21d": "fwd_ret_21d (monthly)",
        "fwd_ret_5d": "fwd_ret_5d (weekly)",
    },
    title="ETFs: highest IC per family and horizon, with HAC intervals",
)

# %% [markdown]
# **上方面板首先展示的是覆盖情况，然后才是比较结果。**某个模型系列在某一期限没有对应格子，表示它从未针对该期限拟合；这是关于实际运行内容的事实，而非该期限
# 的模型结果。将缺席误读为表现较弱，正是该布局要避免的错误。
#
# 如果一个模型系列覆盖两个期限，比较时应当谨慎，因为两个面板背后的证据量不同。在同一窗口内，五日标签可评分的验证日期多于 21 日标签，因此它的区间会更窄，
# 但这与信号无关。一个模型系列在较短期限上看起来更可信，可能只是因为在那里测量次数更多；比较信号强度应看点估计，比较置信程度则应看区间。

# %% [markdown]
# <a id="regime-conditioning"></a>
#
# ### 按市场状态分组
#
# 模型的表现并非在所有情形下都相同。ETF 横截面受宏观市场状态影响：风险偏好与避险状态轮换、波动率激增和趋势反转，都可能改变哪个模型系列更能提取信号。
# 本节根据横截面收益离散度推导波动率状态，并据此对模型表现分组；它可用作宏观不确定性的代理指标。

# %%
# 计算各市场状态下的 IC
regime_results = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    checkpoint = row.get("checkpoint_value")

    mask = (pl.col("family") == family) & (pl.col("config_name") == config)
    if checkpoint is not None:
        mask = mask & (pl.col("checkpoint_value") == checkpoint)

    model_preds = best_preds.filter(mask) if best_preds.height > 0 else pl.DataFrame()
    if model_preds.height == 0:
        continue

    regime_ic = regime_conditional_ic(model_preds, date_col=DATE_COL)
    if regime_ic.height > 0:
        regime_ic = regime_ic.with_columns(pl.lit(family).alias("family"))
        regime_results.append(regime_ic)

regime_df = pl.concat(regime_results) if regime_results else pl.DataFrame()

# %% [markdown]
# <a id="figure-8-conditional-performance-by-volatility-regime"></a>
#
# ### 图 8：不同波动率状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# 市场状态敏感性对 ETF 轮动策略至关重要，因为投资范围本身就是宏观工具。在高波动时期（避险状态），债券上涨，而商品和新兴市场下跌，横截面分化更明显，
# 为模型创造了更大的横截面收益差异。在低波动时期（风险偏好状态），ETF 收益趋同，横截面离散度缩小，排序也更困难。
#
# 如果某个模型系列在高波动状态下 IC 最高、但在低波动状态下表现不佳，那么根据实现波动率切换模型（或调整仓位规模）的状态条件策略，净 IC 可能高于静态选择。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构性与因果证据
#
# 并非所有模型章节都会产生可比较的预测分数。第 14 章（潜在因子）提取结构；第 15 章（因果 DML）估计处理效应。这两类内容需要分别列出证据。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# ETF 是潜在因子流程覆盖的五个案例研究之一。在此横截面上拟合了五种估计器：主成分、工具变量 PCA、条件自编码器、随机贴现因子和监督式自编码器。
# [`11_latent_factors`](11_latent_factors.ipynb) 说明了它们之间的区别。下方诊断读取各估计器持久化保存的逐折附加信息，从拟合过程内部进行检查，而非只看得分。

# %% [markdown]
# 逐折诊断信息存储在生成它的运行的**训练哈希**之下——路径为 `run_log/training/<training_hash>/fold_extras.json`——因此必须先将指标表中的配置名称解析为该哈希。
# 若直接传入配置名称，所有估计器都会返回 `None`；由于加载器遇到“文件不存在”会返回 `None` 而非报错，下方图表会静默地什么也不显示，但旁边的说明文字仍会描述图表内容。
# 没有写入附加信息的估计器会明确列出，而不被直接省略，这样可以区分空面板和从未请求生成数据的面板。

# %%
lf_runs = (
    all_labels_metrics.filter(
        pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
    )
    .sort("ic_mean_daily", descending=True, nulls_last=True)
    .group_by("config_name", maintain_order=True)
    .first()
    .select("config_name", "training_hash", "ic_mean_daily")
)
lf_extras = {}
for _row in lf_runs.iter_rows(named=True):
    _extras = load_fold_extras(CASE_STUDY, _row["training_hash"])
    if _extras:
        lf_extras[_row["config_name"]] = _extras
_missing_extras = sorted(set(lf_runs["config_name"]) - set(lf_extras))
if _missing_extras:
    print(f"no fold_extras.json written by: {', '.join(_missing_extras)}")

# 从登记表打印 IC 汇总
lf_metrics = all_labels_metrics.filter(
    pl.col("family") == "latent_factors", pl.col("label") == PRIMARY_LABEL
)
if lf_metrics.height > 0:
    lf_best = (
        lf_metrics.group_by("config_name")
        .agg(ic=pl.col("ic_mean").max())
        .sort("ic", descending=True)
    )
    print(f"Latent factor IC on {PRIMARY_LABEL}:")
    for row in lf_best.iter_rows(named=True):
        ic_text = f"{row['ic']:+.4f}" if row["ic"] is not None else "n/a"
        print(f"  {row['config_name']:6s}: {ic_text}")

print(f"\nFold extras available: {list(lf_extras.keys())}")

# %% [markdown]
# <a id="how-concentrated-is-the-return-panels-variance"></a>
#
# #### 收益面板的方差有多集中？
#
# PCA 载荷来自训练收益的协方差，因此领先成分承载了多少协方差，决定了有多少结构可以用于加载。若一两个成分之后数值急剧下降，说明面板由少数共同变动主导；
# 若分布较平，则说明方差分散，低秩模型可利用的内容不多。
#
# 两个面板都对各折取平均，因为每折都会在自己的训练窗口上重新拟合分解，而单折的分布只是其中一次结果。

# %%
if "pca" not in lf_extras:
    print("PCA fold extras are not available, so the decomposition cannot be read back")
else:
    var_ratios = [e["explained_variance_ratio"] for e in lf_extras["pca"]]
    mean_var = np.asarray(np.mean(var_ratios, axis=0))
    components = list(range(1, len(mean_var) + 1))
    cumulative = np.cumsum(mean_var)

    scree = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Variance per component", "Cumulative variance"),
    )
    scree.add_trace(
        go.Bar(x=components, y=mean_var.tolist(), marker_color=COLORS["blue"], showlegend=False),
        row=1,
        col=1,
    )
    scree.add_trace(
        go.Scatter(
            x=components,
            y=cumulative.tolist(),
            mode="lines+markers",
            line=dict(color=COLORS["blue"]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    scree.add_hline(
        y=0.5, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2
    )
    scree.update_xaxes(title_text="Component", row=1, col=1)
    scree.update_xaxes(title_text="Components retained", row=1, col=2)
    scree.update_yaxes(title_text="Share of training variance", row=1, col=1)
    scree.update_yaxes(title_text="Cumulative share", row=1, col=2)
    scree.update_layout(
        title="Where the ETF return panel's variance sits",
        height=400,
        width=920,
        margin=dict(t=110),
    )
    show_plotly_with_alt(
        scree,
        "Two side-by-side charts of the ETF return panel's principal-component variance, averaged "
        "across walk-forward folds: a bar chart of the share each component carries, and a line "
        "chart of the cumulative share with a dashed line at half. Counted from the array: "
        f"{len(mean_var)} components, the leading one carrying {mean_var[0]:.1%}, "
        f"the whole set {cumulative[-1]:.1%}.",
    )

# %% [markdown]
# **分解结果能确定什么、不能确定什么。**方差分布集中说明这些基金共同变动，因此因子模型适合该面板。但它并不能说明这些因子是否带有**溢价**——即持有这些因子
# 暴露是否会得到回报。这是另一个问题，上方潜在因子 IC 表回答的正是这一问题。
#
# 表中的估计器恰好只在一点上不同：拟合时能从收益中获得多少信息。PCA 只读取收益面板；IPCA 让特征决定暴露；条件自编码器也如此，但用神经网络替代线性映射；
# 随机贴现因子和监督式自编码器则分别通过直接为横截面定价和直接预测收益，放弃两阶段拆分。如果表中的排序反映的是这一维度，而非模型复杂度，面板所表达的就是：
# 带来改善的是监督信息，而非模型容量。[`11_latent_factors`](11_latent_factors.ipynb) 介绍了这一模型系列，各成员的拟合情况则在各自 notebook 中报告。

# %% [markdown]
# <a id="did-the-autoencoders-converge-and-did-they-converge-to-the-same-place"></a>
#
# #### 自编码器是否收敛，以及是否收敛到相同位置？
#
# 每个模型的每折对应一条曲线。重要的不是损失值大小——它会随该折自身的训练窗口缩放——而是曲线形状：曲线下降后趋于平坦表示已收敛；多条曲线以相似速度趋于平坦，
# 则说明模型找到了可复现的结构。若曲线彼此分离，说明该表示是折本身的性质，而非面板的性质；无论 IC 多高，下游都应谨慎对待。

# %%
for model_name in ("cae", "sae"):
    if model_name not in lf_extras:
        print(f"{model_name.upper()} fold extras are not available")
        continue
    curves = []
    for fold_index, fold in enumerate(lf_extras[model_name]):
        history = [h for h in fold.get("train_history", []) if "train_loss" in h]
        if history:
            curves.append(
                (fold_index, [h["epoch"] for h in history], [h["train_loss"] for h in history])
            )
    if not curves:
        print(f"{model_name.upper()} fold extras carry no training history")
        continue

    loss_fig = go.Figure()
    for fold_index, epochs, losses in curves:
        loss_fig.add_trace(
            go.Scatter(
                x=epochs,
                y=losses,
                mode="lines",
                name=f"fold {fold_index}",
                line=dict(color=COLORS["blue"], width=1.5),
                opacity=0.5,
            )
        )
    loss_fig.update_xaxes(title_text="Epoch")
    loss_fig.update_yaxes(title_text="Training loss")
    loss_fig.update_layout(
        title=f"{model_name.upper()} training loss, one line per fold",
        height=380,
        width=800,
        margin=dict(t=90),
    )
    _finals = [losses[-1] for _, _, losses in curves]
    show_plotly_with_alt(
        loss_fig,
        f"Line chart of the {model_name.upper()} autoencoder's training loss against epoch, one "
        "line per walk-forward fold. Counted from the histories: "
        f"{len(curves)} folds over up to {max(len(e) for _, e, _ in curves)} epochs, "
        f"final loss from {min(_finals):.4g} to {max(_finals):.4g}.",
    )

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果 DML（第 15 章）
#
# [`12_causal_dml`](12_causal_dml.ipynb) 写入 `causal_runs` 而非 `prediction_metrics`，因为它登记的不是预测结果。它回答的是在声明的混杂因素固定时，
# 如果一只基金的动量不同，其下一期收益会发生什么变化——这是关于现实世界的问题，而非排序问题。它没有预测集，不会进入任何模型群体，也不是
# [`14_backtest`](14_backtest.ipynb) 的候选模型。
#
# 结果行根据标签解析，而非按表格位置读取。每个标签只对应一个**当前**因果身份；如果登记表中有两个未声明的身份，会直接报错，而非随意取第一条——这正是读取
# 一个正式结果与读取一条碰巧存在的行之间的区别。
#
# 根据约定，反驳检验 p 值可以为空：成功的安慰剂抽样少于 10 次时，该值为 NULL，其对应的分类为 None，因为这么少的抽样无法在任何显著性阈值下拒绝原假设。
# 该单元会打印 "not run"，而不尝试格式化缺失数值，否则代码会在部分内容已经打印后失败。

# %% tags=["results"]
causal_study = study
try:
    causal = CausalResult.one(causal_study, label=PRIMARY_LABEL)
except ValueError as error:
    causal = None
    print(f"No resolvable causal result for {PRIMARY_LABEL}: {error}")

if causal is not None:
    estimand = causal.spec["computation"]["estimand"]
    metrics = causal.metrics
    interval = 1.96 * metrics["dml_se_hac"]
    print(f"Causal DML on {PRIMARY_LABEL}, identity {causal.hash}")
    print(f"  Treatment:        {estimand['treatment']}")
    print(f"  Confounders:      {', '.join(estimand['confounders'])}")
    print(f"  Observations:     {metrics['n_obs']:,}")
    print(
        f"  Adjusted effect:  {metrics['dml_effect']:+.4f} "
        f"(Driscoll-Kraay SE {metrics['dml_se_hac']:.4f}, "
        f"95% interval {metrics['dml_effect'] - interval:+.4f} to "
        f"{metrics['dml_effect'] + interval:+.4f}, p {metrics['p_value_hac']:.4f})"
    )
    print(f"  Unadjusted (OLS): {metrics['naive_effect']:+.4f}")
    # 成功安慰剂抽样少于 10 次时为 NULL；参见上方说明。
    refutation_p = metrics["refutation_p"]
    print(
        f"  Refutation:       {metrics['refutation_class'] or 'not run'}"
        + ("" if refutation_p is None else f" (p {refutation_p:.4f})")
    )

# %% [markdown]
# **因果估计与预测 IC 回答的是不同问题，彼此不能相互确定。**信息系数为正，说明模型对横截面的排序有用；因果估计则说明在控制波动率、市场状态和收益率曲线斜率后，
# 动量与收益之间还剩多少关联。做多排序顶部、做空底部的策略需要前者，不需要后者，因此本节结果不进入模型选择。
#
# 因果结果行提供的是关于**如何解读**的警示。如果上方调整后的效应相对于标准误很小，或与未调整效应位于零的两侧，那么数据并不支持将动量特征视为有方向性的押注——
# 无论预测模型系列从中提取了什么，“高动量导致高收益”都不是已证实的机制；如此描述策略会超出该估计所显示的内容。[`12_causal_dml`](12_causal_dml.ipynb) 说明了
# Driscoll-Kraay 区间和分块置换 p 值为何可能不一致，以及出现分歧时应如何解读。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间是否可信？
#
# 点 IC 告诉我们平均而言排序是否正确，但并不说明模型的*不确定性*是否经过良好校准。此处测量的区间宽度正是 `conformal_weighted` 分配器用于确定仓位规模的宽度：
# 对每个标的，使用截至 `t - h` 时已知的所有绝对残差进行校准，其中 `h` 是该标签以数据步数表示的期限；如果某标的自身残差不足，则回退到汇总所有标的得到的分位数。
# 当某个决策的绝对残差落在半区间宽度之内时，视为该决策得到覆盖；`n_uncalibrated` 统计的是通过预热阶段、但未被任何覆盖率图表描述的决策数。
#
# 实际覆盖率明显低于名义水平，说明残差尺度估计过于自信——模型出错的频率和程度都高于训练期残差分布所暗示的水平。区间宽度报告为其所测结果标准差的比例，
# 因此不同收益尺度的模型系列仍可比较；在覆盖率相同时，区间越窄表示区间越紧、越有用。
#
# 应将其视为残差离散程度的诊断，而非保证。拆分共形预测的有限样本覆盖性质（Vovk et al., 2005; Lei et al.,
# 2018) 要求校准分数和评估分数可交换，而收益残差并不可交换；并且分配流程不会读取区间或覆盖水平——区间宽度只是波动率估计的替代量。完整共形工具集（CQR、ACI）见第 12 章第 12.6 节 / `11_conformal_gbm`。
#
# 每一行都是该模型系列在主标签上 IC 最高的配置。这是模型层面的排名，而非筛选流程的排名——每个选择阶段都依据验证集回测 Sharpe 排序；这里使用该排名，是因为运行
# 本诊断时尚无可供排序的回测结果。

# %%
conformal_etfs = conformal_coverage_diagnostic(
    CASE_STUDY,
    label=PRIMARY_LABEL,
)
conformal_etfs

# %%
if conformal_etfs.height > 0:
    pivot = conformal_etfs.pivot(
        on="nominal_level",
        index=["family", "config_name"],
        values=["empirical_coverage", "mean_interval_width_frac_std"],
    )
    print("Empirical coverage and width (× std of returns) at 80/90/95% nominal:")
    print(pivot)

# %% [markdown]
# 各模型系列在三个名义水平上的覆盖率总体较为接近目标；多数 IC 最高配置与名义值相差只有几个百分点。偏离情况也有信息量：覆盖不足（实际 < 名义）说明残差尾部比
# 校准窗口所示更厚，这对于存在间歇性波动冲击的 ETF 日收益是已知问题；覆盖过度则表示区间过宽。更适合区分模型的是“宽度/标准差”：在覆盖率相同时，标准差单位下
# 区间更窄的模型系列，对残差分布给出了更紧的预测。该校准诊断会用于第 19 章风险管理，其中更宽的区间会缩小仓位；ACI 扩展（第 12 章第 12.6 节）则会在线更新区间
# 宽度，以跟踪残差方差的市场状态变化。

# %% [markdown]
# <a id="8-what-this-analysis-can-and-cannot-settle"></a>
#
# ## 8. 本分析能确定什么、不能确定什么
#
# 最后用两张表收束本 notebook。第一张表将上方验证结果集中列出；第二张表则是在考虑尝试过的配置数量后，对这些结果进行调整——它依赖信号阶段的回测结果，
# 该阶段在 [`14_backtest`](14_backtest.ipynb) 中运行，因此此时可能尚不存在。
#
# **本 notebook 不进行任何选择。**选择依据是最佳验证集回测 Sharpe，但本 notebook 中没有任何单元计算这个量。本 notebook 提供的是待选择模型群体的说明。

# %% tags=["results"]
print("Validation IC per family, daily-pooled with HAC 95% intervals:")
print(
    forest_df.select(
        "family",
        "config_name",
        pl.col("ic_mean_daily").round(4).alias("ic"),
        pl.col("ic_ci_lo").round(4).alias("ci_lo"),
        pl.col("ic_ci_hi").round(4).alias("ci_hi"),
        pl.col("ic_t_hac").round(2).alias("t_hac"),
    )
)

# %% [markdown]
# <a id="the-cost-of-having-searched"></a>
#
# ### 搜索的代价
#
# 从许多配置中选出的领先者，之所以领先，部分原因是尝试过许多配置。下方的选择调整表包含 Deflated Sharpe、`k_variants` 个零技能配置中领先者预计能达到的
# Sharpe、Reality Check p 值，以及回测过拟合概率；它们都在信号阶段根据实际搜索过的配置计算。
#
# 它读取 `cohort_metrics`；该表要等整条流程运行完成后才会计算，并由 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 写入——那个 notebook 能看到所有阶段的结果。
# 因此，首次运行时此表为空，而且这个原因值得说明：搜索尚未完成时，无法评估搜索代价。本 notebook 会直接说明这一点，而非报错；第二次运行时填充此表是正常流程，
# 并非修复操作。

# %% tags=["results"]
sel_adj = selection_adjusted_leader_table(CASE_STUDY, stage="signal")
if sel_adj.is_empty():
    print(
        "No signal-stage cohort metrics are registered, so the selection-adjusted view is empty. "
        "Run 14_backtest and re-run this notebook to fill it."
    )
else:
    print("Selection-adjusted signal-stage leader per family:")
    print(
        sel_adj.select(
            "family",
            "config_name",
            pl.col("sharpe").round(3),
            pl.col("sharpe_ci95_lo").round(3).alias("sh_lo"),
            pl.col("sharpe_ci95_hi").round(3).alias("sh_hi"),
            pl.col("dsr").round(3),
            pl.col("expected_max_sharpe").round(3).alias("exp_max"),
            pl.col("reality_check_pvalue").round(3).alias("rc_p"),
            pl.col("pbo").round(2),
            pl.col("k_variants").cast(pl.Int64).alias("k"),
        )
    )

# %% [markdown]
# <a id="validation-against-holdout-for-whatever-has-been-retrained"></a>
#
# ### 对已重新训练的模型进行留出集验证
#
# 留出集只会针对选择流程指定的候选项打开一次，操作发生在 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 中。在此之前，此表中的留出集列按设计留空，
# 并非遗漏：一个模型系列没有留出集结果，表示它从未在留出集上重新训练，这与已重新训练但表现不佳并不相同。
#
# 如果两边都有结果，值得关注的是二者之间的差距：案例研究进行到本 notebook 时，验证折已被反复查看；而留出集结果只查看过一次。

# %% tags=["results"]
decay = holdout_decay_table(CASE_STUDY, label=PRIMARY_LABEL)
if decay.is_empty():
    print("No holdout evaluations are registered for this label.")
else:
    print(
        decay.select(
            "family",
            "config_name",
            pl.col("val_ic").round(4),
            pl.col("val_ci_lo").round(4).alias("val_lo"),
            pl.col("val_ci_hi").round(4).alias("val_hi"),
            pl.col("ho_ic").round(4),
            pl.col("ho_ci_lo").round(4).alias("ho_lo"),
            pl.col("ho_ci_hi").round(4).alias("ho_hi"),
            pl.col("decay_pp").round(4).alias("decay"),
        )
    )
    retrained = decay.drop_nulls("ho_ic").height
    print(f"{retrained} of {decay.height} families carry a holdout figure")

# %% [markdown]
# <a id="what-the-empirical-record-says"></a>
#
# ### 实证记录说明了什么
#
# **阅读区间，而非排名。**第 3 节的森林图将每个模型系列的领先配置及其 HAC 区间放在同一坐标轴上。如果区间重叠，数据就无法区分这些模型系列；即使按点估计
# 排序的表格仍会将某个系列排在另一个之上，那也是排名的误导，而非数据给出的结论。区间不包含零的模型系列，才是该面板支持作出结论的对象；其余系列虽然方向为正，
# 但在统计上无法与零区分。
#
# **如果排序差异确实存在，就要问领先模型系列与次一位模型共享什么。**五个模型系列在多个方面不同——可拟合函数的形式、是否读取特征、拟合时是否使用标签。
# 如果领先模型与次一位模型在同一维度上保持一致，说明这一维度可能是关键；如果它在该维度上独树一帜，说明其优势来自模型本身。第 7 节的潜在因子比较正是为这种解读安排的。
#
# **IC 排名和 Sharpe 排名不必一致；二者不一致时，也不代表谁错了。**信息系数是整个横截面上的排序相关性；Sharpe 比率则衡量 Top-K 规则在计入成本和换手后
# 获得的收益。模型可能很好地排序横截面中间部分，却无法排好顶部部分，而交易时只有顶部会被持有。[`14_backtest`](14_backtest.ipynb) 会计算第二种排名，模型选择规则
# 采用的也是第二种排名。
#
# **从众多配置中找出的领先者，部分优势来自“找过它”。**上方的选择调整表会评估这一点。Deflated Sharpe、`k_variants` 个零技能配置的预期最大 Sharpe，
# 以及回测过拟合概率，是从三个角度提出同一个问题；如果一个领先配置经不起这些检验，它领先的是搜索结果，而非投资范围本身。
#
# **留出集只被查看过一次，或完全没有查看。**案例研究进行到这里时，本 notebook 中的所有图表都来自已被反复查看的验证折。上方留出集表是唯一的样本外证据，
# 仅覆盖重新训练过的模型，而且样本量较小。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会打开留出集并进行关键比较。
#
# <a id="how-the-predictions-are-used-downstream"></a>
#
# ### 预测结果如何用于下游
#
# - **基于排名选择**：按 `y_score` 排序，持有排名靠前的 k 只基金。
# - **按分数加权**：使用 `y_score` 的大小确定仓位。
# - **模型集成**：预测相关性较低的模型系列可考虑组合，因为它们对某些内容存在分歧。第 5 节的相关矩阵会显示这些组合；相关性高的模型彼此增加的价值很小。
#
# <a id="what-this-analysis-does-not-tell-you"></a>
#
# ### 本分析不能说明什么
#
# - **扣除成本后是否还剩下优势。**这里所有 IC 都是毛值。分桶收益差必须超过一次完整交易成本；[`14_backtest`](14_backtest.ipynb) 会计入这些成本。
# - **投资范围是否能在事前确定。**ETF 清单是回顾性选择的（见 `setup.yaml` 中的资格说明），因此真正前瞻使用的投资范围会包含一些后来失败的基金，也不会包含当前清单中的某些基金。
# - **不同折边界下排序是否仍然成立。**比较基于一种滚动前推协议，本 notebook 不会改变该协议。在区间无法区分的模型簇内，哪个模型系列领先并非该协议能够确定的性质。
# - **因果问题。**第 7 节的因果结果行回答动量特征是否会改变收益，而预测型模型系列的评估目标并非这一问题。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先看置信区间，再看排名。**第 3 节的森林图和第 4 节的折热图是本 notebook 的核心证据。若某模型系列的区间跨过零，诚实的总结是该面板未能证实它存在信号，
#    而非它排名第五。
# 2. **逐折一致性是不同于 IC 均值的问题。**对必须在未知市场状态下持有多年的策略而言，较差折比表现较好的折更重要。第 4 节会区分这两方面。
# 3. **潜在因子模型系列按监督程度而非模型容量区分。**五个成员在拟合时可使用多少收益信息方面不同，第 7 节会按这一维度排序，而非按模型复杂程度排序。
# 4. **因果证据与排序能力是不同的主张。**因此第 7 节会将因果结果行排除在预测比较之外；如果策略描述把因果方向当成排序结论，就是在描述两个数值都未显示的内容。
# 5. **这里不进行选择。**本 notebook 描述模型群体；[`14_backtest`](14_backtest.ipynb) 会对全部成员进行回测，并根据验证集回测 Sharpe 选择。
#
# **下一步**：[`14_backtest`](14_backtest.ipynb) 会将每个已登记预测转化为策略，并判断哪些排序值得交易。
