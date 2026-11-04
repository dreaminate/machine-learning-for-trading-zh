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
# <a id="model-analysis-nasdaq-100-microstructure"></a>
#
# # 模型分析：NASDAQ-100 微观结构
#
# 本笔记本评估在 NASDAQ-100 微观结构案例研究中训练的所有预测模型，回答一个问题：**哪些学到的信号真实、稳定，值得带入回测？**
#
# 这是本书中频率最高的案例研究。声明的股票池包含 115 只 NASDAQ-100 成分股，其中 113 只有价格和预测值，
# 决策频率为 15 分钟，预测目标（`fwd_ret_15m`）是未来 15 分钟收益。这里要回答的根本问题不同于日频案例研究：
# 在日内期限下，微观结构信息——订单流失衡、价差变化、成交量模式——是否包含预测内容，还是只有噪声？
#
# 有两点使这里的证据比行数看上去更薄弱。2020—2021 年只有两个逐步向前验证折，因此每项稳定性结论都只基于两个独立窗口。
# 下文报告的秩相关很小——这是测量结果，不是期限本身的属性。Spearman 相关不受尺度影响，因此十五分钟收益即使只有一个基点的一小部分，也不会限制相关系数；
# 若排序能完美排出这些收益，相关系数仍会是 1.0。每 bar 收益小所限制的是相关系数的价值，因为它捕捉到的每笔交易优势与交易需要跨越的买卖价差处于同一量级。
# 这是一个关于成本和调仓频率的问题，应由回测和成本笔记本解决，而非在此处回答。
#
# **学习目标**：
# - 为每个模型族选择一套代表性预测集，并确保这些代表项彼此可比
# - 将秩相关与其区间一同解读，并判断证据何时无法区分两个模型族
# - 检查模型的预测区间在后续时期是否达到所声明的覆盖率；这与模型排序能力是两个不同问题
# - 将处理效应估计排除在预测得分排名之外
#
# **前置要求**：本案例研究的第 11—15 章模型训练笔记本必须已运行。线性模型和 GBM 结果来自注册表；DL 结果来自训练流水线。
#
# **书籍对应内容**：本笔记本连接第三部分（模型，第 11—15 章）与第四部分（策略实现，第 16—20 章）。
# 第 11—15 章的模型洞察笔记本会在不同案例研究*之间*比较各个模型族；这里则在*单一数据集内*比较所有模型族。

# %%
"""在一个已注册且完整的模型总体上比较所有已声明的模型族。"""

import numpy as np
import polars as pl
import yaml

from case_studies.research import (
    CausalResult,
    Result,
    read_only_study,
    superseded_members,
)
from case_studies.utils.model_analysis import (
    align_join_clock,
    best_model_per_family_fast,
    fold_performance_matrix,
    load_all_metrics,
    load_fold_metrics_from_registry,
    load_gbm_feature_importance,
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
    excluded_families,
    filter_active_model_rows,
)
from case_studies.utils.notebook_render import conformal_coverage_diagnostic

# %% tags=["parameters"]
CASE_STUDY = "nasdaq100_microstructure"
PRIMARY_LABEL = "fwd_ret_15m"
REGRESSION_LABELS = ["fwd_ret_15m", "fwd_ret_5m", "fwd_ret_60m"]
DATE_COL = "timestamp"
ENTITY_COL = "symbol"
N_BUCKETS = 10
TOP_N_FEATURES = 15
REGIME_WINDOW = 252
# 执行笔记本发布的模型总体。采用名称而非哈希：名称解析到当前生效的代次，因此重拟合并取代前代后，本笔记本无需修改即可读取新代；
# 被取代的每个快照仍可按哈希读取。
#
# 四种序列架构分别发布四个模型总体，因为它们各有一个笔记本，而一个模型总体就是单次运行在拟合前声明的成员集合。
# 因此，模型总体键不总是模型族：`linear` 和 `gbm` 指代整个模型族，四个序列模型名称分别指代 `deep_learning` 的一个切片。
# `POPULATION_SLICES` 会保留这一区别，因为下方成员检查必须将每个已声明总体与属于它的行比较，而不是与该模型族注册的所有行比较。
LINEAR_POPULATION = "nasdaq100_microstructure-linear-validation-v1"
GBM_POPULATION = "nasdaq100_microstructure-gbm-validation-v1"
NLINEAR_POPULATION = "nasdaq100_microstructure-nlinear-validation-v1"
LSTM_POPULATION = "nasdaq100_microstructure-lstm_h64-validation-v1"
TCN_POPULATION = "nasdaq100_microstructure-tcn-validation-v1"
PATCHTST_POPULATION = "nasdaq100_microstructure-patchtst-validation-v1"
# 本笔记本的读取位置。留空表示使用规范注册表；冒烟运行会传入它写入的工作区及上方模型总体名称，
# 因为缩减运行会以自己的名称发布，在该工作区中规范名称不会解析到任何结果。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 本笔记本只读取，不注册任何内容。这决定了它打开注册表的方式，而这种区别并非表面形式。所有经过 `open_study` 的路径最终都会调用 `Study.activate()`，
# 它会为进程余下部分重写 `ML4T_OUTPUT_DIR`，并清除以该变量为键的缓存；因此，之后每次调用 `get_case_study_dir` 返回的目录都不同于此处解析的目录。
# 在规范层级且未指定工作区时，该路径会调用 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则它会直接拒绝。
# 维护者工作树中这些链接存在，而每个干净克隆中都不存在。在预览层级中，它会将笔记本重定向到 `.preview/<case>`；
# 该路径上的注册表经 `activate()` 创建后是*空的*：本处实测目录中的注册预测集从 30 套变成 0 套，下方比较也会在报告成功的同时对空集进行比较。
#
# `read_only_study` 不会激活目录：它根据给定层级和工作区解析根目录，并返回基于该目录的 `Study.at`。
# `CASE_DIR` 就是这个根目录，本笔记本提出的每个问题——目录内容、沿袭关系、模型总体和产物——都从该目录中读取。

# %%
study = read_only_study(
    CASE_STUDY,
    workspace=WORKSPACE or None,
    execution_tier=EXECUTION_TIER,
    entry_point="13_model_analysis",
)
CASE_DIR = study.root

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

n_splits = setup["evaluation"]["n_splits"]
train_size = setup["evaluation"]["train_size"]
val_size = setup["evaluation"]["val_size"]
holdout_start = setup["evaluation"].get("holdout_start")
n_assets = setup["universe"]["n_assets"]

# 成本结构：nasdaq100 使用 friction_floor_bps + spread_assumptions
cost_range = setup["costs"].get(
    "per_leg_cost_bps_range",
    [
        setup["costs"].get("spread_assumptions", {}).get("large_cap_bps", [1, 3])[0],
        setup["costs"].get("friction_floor_bps", 5),
    ],
)

print(f"Case Study: {CASE_STUDY}")
# 面板数据频率为一分钟（`config/backtest/base.yaml::calendar.data_frequency`），决策网格为十五分钟
# （`decision.cadence_by_label`）。将 bar 称作十五分钟会混淆二者；本案例研究讨论的正是它们之间的差异：
# 模型在每个可评分的分钟上评分，而策略每十五根 bar 才行动一次。
print(f"  Universe: {n_assets} NASDAQ-100 stocks, decisions every 15 minutes")
print(f"  Label: {PRIMARY_LABEL} (next 15-min return)")
print(f"  CV: {n_splits} walk-forward folds, train={train_size}, val={val_size}")
print(f"  Holdout: {holdout_start} onwards")
print(f"  Trading costs: {cost_range[0]}–{cost_range[1]} bps per leg")
if excluded_families(CASE_STUDY):
    print(
        "  Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-what-is-the-prediction-problem"></a>
#
# ## 1. 预测问题是什么？
#
# **主要目标组合**：`fwd_ret_15m` | 回归 | IC | 15 分钟调仓
#
# 我们预测每只 NASDAQ-100 成分股未来 15 分钟的收益，并在每个决策时点对它们进行横截面排序。
# 模型需要生成的是某一时点的横截面排序，并在整个交易日不断重复这一过程。
#
# 特征集完全基于微观结构：
# 相对价差、深度失衡、报价到达率、微价偏离、带符号成交量占比、tick 失衡、交易价与中间价的距离、
# 多个期限（5m、15m、30m）的实现波动率、Kyle lambda（价格冲击）、FINRA 场外交易占比，以及时段指标。
# 每项原始特征还有一个横截面 z 分数版本，以 `xs` 为后缀，用于表示某只股票在该时点的微观结构状态相对于股票池其他股票有多极端。
#
# 这与日频动量型案例研究有本质区别。此处若存在信号，它来自订单流压力、流动性失衡和短暂错价，
# 而不是数周的价格趋势或持有收益。股票池较为同质（美国大型科技股），因此其横截面离散程度低于多资产或规模差异较大的股票池。
#
# 2020—2021 年只有两个逐步向前验证折（每折 6 个月训练、6 个月验证），因此统计证据先天有限。任何发现都必须极为谨慎地解读。

# %% [markdown]
# 下方每一行都是一套已注册的预测集，只有一个条件决定它是否可纳入比较：`complete`。
# 此处统一应用该条件，而不是在绘制每张图时分别应用，因此不会有图表使用比较本身不接受的记录。
#
# `complete` 不只是“运行已经结束”。运行中途失败仍会在注册表留下记录，其得分是已完成验证折的平均值，与其他行报告的量并不相同。
# 目录将 `complete` 定义为多个条件的合取，其中一项是当前身份：在身份方案建立前注册的记录不含拟合所用标签和特征的摘要，
# 因此无法确认其训练数据。此类记录仍可检查，但不能进入比较。
#
# 此处有意不检查执行层级。预览是在临时工作区进行的缩减计算，因此本笔记本能否看到预览记录，取决于 `study` 打开了哪个注册表，而非某一列的取值。
# 若再次将执行层级作为筛选条件，就会无条件拒绝预览运行自身的记录；这也是注册表路径不检查该条件的原因。
#
# 这一修正让本笔记本重新可用。此前选择会对注册表中的所有内容运行，只排除案例研究明确排除的模型族；
# 因此某个模型族的代表项可能是旧身份或未完成记录，而表格对此毫无提示。

# %%
# 通过 `prediction_hash` 将目录中的可纳入状态连接到指标框架。目录决定某一行能否参与比较；指标加载器则包含下方图表读取的更丰富逐行细节，
# 例如 `ic_mean_daily`、HAC 区间和 t 统计量，这些信息不会由目录的指标投影提供。分别从目录读取纳入状态、从指标表读取细节，才能同时保留二者；
# 若全部改为读取目录，列会减少，每个森林图分块中的区间也会被悄然清空。
# `complete` 描述的是行是否完整；代际替换描述的是发布该行的名称。重拟合不会使退役代次变成不完整或过时——它写入时使用的 schema 版本并未改变——
# 因此若只根据目录选择进行比较，同一名称的两个代次会同时出现在一张表中，下方的模型族代表项也可能来自任意一代。
# 表格看起来并没有错误，但实际上同时回答了两个不同问题。
#
# 两个调用都接收 study；对于 `Study.at` 句柄，这等同于指定目录：`root` 和 `release_case_root` 都是 `CASE_DIR`，
# 而 `PredictionCatalog.table` 会在只读 study 上直接读取该注册表。`14_backtest` 中对应的调用是 `prediction_rows_at` 和
# `superseded_members_at`，它们直接接收目录，因为该笔记本会注册回测结果，因此完全不持有 study。
_catalog = study.predictions.table()
_retired = superseded_members(study)
_admissible = pl.col("complete") & ~pl.col("prediction_hash").is_in(list(_retired))
_ok = _catalog.filter(_admissible).select("prediction_hash")
_rejected = _catalog.filter(~_admissible)

# 若注册表中没有已评分记录，`load_all_metrics` 会返回不含列的空框架；因此下方表达式会因缺少列而报错，而不是因原始空状态报错。
# 值得用一个分支区分二者：“该注册表中尚未拟合任何模型”是读者可以采取行动的状态；`unable to find column "label"; valid columns: []` 则不是。
_raw_metrics = load_all_metrics(CASE_STUDY, label=None)
if _raw_metrics.is_empty():
    msg = (
        f"{CASE_DIR} holds no scored prediction sets, so there is nothing to compare. Its "
        f"catalog lists {_catalog.height} registered prediction sets. Run the model notebooks "
        "against this registry first."
    )
    raise RuntimeError(msg)

all_labels_metrics = filter_active_model_rows(
    _raw_metrics.filter(pl.col("label").is_not_null()).join(_ok, on="prediction_hash", how="inner"),
    CASE_STUDY,
)
all_metrics = all_labels_metrics.filter(pl.col("label") == PRIMARY_LABEL)

# 说明哪些记录被搁置以及原因，而不是只让行数说明情况。
if _rejected.height:
    # 检查了两个条件，因此报告两个计数。被后续代次取代的行仍然完整，且写入时是正确的；若将它报告为不完整，会让读者误以为某次拟合失败。
    # 首先报告代次替换，因为它本身就决定该行是否可用：完成拟合也不会让退役代次重新生效。
    # 旧身份则单独报告，原因相反——这是唯一无法通过重跑相同代码消除的不完整状态，因为该行必须按照当前身份方案重新拟合。
    _superseded = _rejected.filter(pl.col("prediction_hash").is_in(list(_retired)))
    _incomplete = _rejected.filter(~pl.col("prediction_hash").is_in(list(_retired)))
    _legacy = _incomplete.filter(pl.col("identity_status") == "legacy").height
    print(
        f"{_rejected.height} of {_catalog.height} registered prediction sets are inadmissible: "
        f"{_incomplete.height} not complete ({_legacy} of those carry a legacy identity), "
        f"{_superseded.height} superseded by a later generation of their own population"
    )
else:
    print(f"all {_catalog.height} registered prediction sets are admissible")

# `06_linear` 和 `07_gbm` 发布了两个模型总体。这不是第四项筛选——上方已经执行可纳入性检查——
# 而是确认此处比较的行与这两个笔记本在拟合前声明的成员一致。若某模型族对应的批次尚未运行，就不会解析出模型总体；
# 此处会报告这一情况，而不是静默省略。
# 需要区分哪些注册表状态，以及为何这项判断属于契约而非异常处理，见 `declared_population_members`。
# 简言之：注册表没有发布任何模型总体并不代表它已损坏；`OfficialPopulation.one` 会用同样的措辞报告这一状态和沿袭关系损坏。
# 模型总体键 ->（模型族、覆盖的配置名称；若为整个模型族，则为 None）。
POPULATION_SLICES = {
    "linear": ("linear", None),
    "gbm": ("gbm", None),
    "nlinear": ("deep_learning", ("nlinear",)),
    "lstm_h64": ("deep_learning", ("lstm_h64",)),
    "tcn": ("deep_learning", ("tcn",)),
    "patchtst": ("deep_learning", ("patchtst",)),
}
POPULATIONS = {
    "linear": LINEAR_POPULATION,
    "gbm": GBM_POPULATION,
    "nlinear": NLINEAR_POPULATION,
    "lstm_h64": LSTM_POPULATION,
    "tcn": TCN_POPULATION,
    "patchtst": PATCHTST_POPULATION,
}


def _slice_rows(frame: pl.DataFrame, key: str) -> pl.DataFrame:
    """属于一个已声明模型总体的行。"""
    family, config_names = POPULATION_SLICES[key]
    rows = frame.filter(pl.col("family") == family)
    if config_names is not None:
        rows = rows.filter(pl.col("config_name").is_in(list(config_names)))
    return rows


# `produced` 按模型族统计，而非按模型总体统计，因为某个已注册行属于该模型族的哪个总体，由总体声明本身决定。
# 若模型族已有记录但某个已声明名称无法解析，无论失败的是该族哪个名称，都应拒绝继续。
_family_produced = {
    _family: _catalog.filter(pl.col("family") == _family).height
    for _family in {_family for _family, _ in POPULATION_SLICES.values()}
}
_population_members, _population_notes = declared_population_members(
    study,
    CASE_DIR,
    POPULATIONS,
    produced={
        _key: _family_produced.get(_family, 0) for _key, (_family, _) in POPULATION_SLICES.items()
    },
)
for _note in _population_notes:
    print(_note)

# 模型总体在拟合任何内容之前声明；退化情况只能在拟合后发现。`load_all_metrics` 会丢弃存在预测值恒定验证折的预测集，
# 因为其汇总 IC 只在剩余验证折上计算，不代表完整模型结果。这些记录仍是已声明成员，正确做法是不将其纳入排行榜；
# 因此比较会明确处理并报告其数量，而不会把合理排除误报为成员缺失。
_degenerate = degenerate_prediction_hashes(study.root)
_registered = set(_catalog.get_column("prediction_hash"))

for _family, _members in _population_members.items():
    # 范围限定在该模型总体自己的切片，而非整个模型族。四个序列模型总体共用 `deep_learning` 模型族；
    # 若只按模型族筛选，就会对每个已声明成员都误报另外三个未声明成员。
    _have = set(_slice_rows(all_labels_metrics, _family).get_column("prediction_hash"))
    _dropped = _members & _degenerate
    _missing, _extra = _members - _degenerate - _have, _have - _members
    # 只有打印的两部分都成立时，才能打印这句话。“尚未生成任何已声明成员”要查注册表，而不是查 `_have`：
    # 该集合只包含*可纳入比较*的行，因此即使某批次已经运行、但所有成员都不完整、身份过旧或已被取代，`_have` 也会为空；
    # 若将此误读为“尚未运行”，就会在本检查正要覆盖的情形下跳过下方检查。
    # 另一部分是“该模型族不出现在任何比较中”，这要看 `_have`：某模型族可能尚未注册任何已声明成员，但仍贡献了其他行；
    # 这些行按定义均未声明，下方的 `_extra` 正是用于拒绝它们。
    if not (_members & _registered) and not _have:
        print(
            f"{_family}: none of the {len(_members)} declared members has been produced yet - "
            "the cohort has not run, so this family is absent from every comparison below"
        )
        continue
    if _missing or _extra:
        raise RuntimeError(
            f"{_family}: admissible rows do not match the declared population - "
            f"{len(_missing)} declared members absent, {len(_extra)} admissible rows undeclared"
        )
    _note = f" ({len(_dropped)} declared members degenerate and excluded)" if _dropped else ""
    print(
        f"{_family}: all {len(_members) - len(_dropped)} comparable declared members present{_note}"
    )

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

# 覆盖完整性检查
EXPECTED_FAMILIES = {
    "linear",
    "gbm",
    "tabular_dl",
    "deep_learning",
    "latent_factors",
    "causal_dml",
} - excluded_families(CASE_STUDY)
missing = EXPECTED_FAMILIES - set(families_present)
if missing:
    print(
        f"\n[WARNING] COVERAGE: {len(families_present)} of {len(EXPECTED_FAMILIES)} model "
        f"families present. Missing: {', '.join(sorted(missing))}"
    )
    print("  Comparisons below describe only the families that are present.")
else:
    print(f"\n[OK] All {len(EXPECTED_FAMILIES)} expected model families present.")

# %% [markdown]
# <a id="how-much-of-the-period-each-prediction-set-was-scored-on"></a>
#
# ### 每套预测集覆盖了多少评分时段
#
# 每个模型族的代表项会用于下方所有比较，因此它必须与比较对象覆盖相同的评分时段。
# 中途失败的运行仍会在注册表留下记录，其得分是已完成日期的平均值，而不是原本要求评分日期的平均值；
# 这个得分往往更高，因为较短的窗口更容易得到好结果。
#
# `ic_n_days` 统计一套预测集得分所依据的决策日数。覆盖限制在每个模型族和标签内分别应用，因为不同模型族确实会有差异：
# 序列模型无法为验证折最初的一些观测评分，因为此时尚无窗口在该处结束，因此其覆盖天数会少于逐行评分的模型。
# 各模型族只与自身同类比较，才能将序列模型族保留在比较中。
#
# 下表展示的是应用该限制之前各模型族的情况。

# %%
coverage_by_family = (
    all_metrics.group_by("family")
    .agg(
        pl.len().alias("sets"),
        pl.col("ic_n_days").min().alias("min_days"),
        pl.col("ic_n_days").max().alias("max_days"),
    )
    .sort("family")
)
print(f"Scored-day coverage per family for {PRIMARY_LABEL}:")
print(coverage_by_family)

# %% [markdown]
# `best_model_per_family_fast` 会在每个模型族和标签内自行应用完整覆盖限制；若某组覆盖情况无法确定，它会报错，而不是丢弃该组。

# %%
best_per_family = best_model_per_family_fast(all_metrics)

print("\nRepresentative model per family:")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"]))

# %%
# 阶段 2a：从注册表加载逐折 IC（快速路径，无需预测文件）
fold_metrics = load_fold_metrics_from_registry(CASE_STUDY, label=PRIMARY_LABEL)
fold_metrics = filter_active_model_rows(fold_metrics, CASE_STUDY)
if fold_metrics.height > 0:
    print(f"Fold metrics from registry: {fold_metrics.height} entries")
else:
    print("No fold_metrics in registry - will compute from raw predictions")

# %% [markdown]
# <a id="load-the-representative-predictions-on-a-thinned-timestamp-grid"></a>
#
# ### 在稀疏时间戳网格上加载代表性预测
#
# 下方诊断直接读取预测行，而不是已存储的汇总值；在分钟面板上，每个模型族就有数百万行。
# 这些诊断都是横截面的：每次对一个决策时点的所有报价标的评分，再观察这些得分如何随时间变化。
# 因此，每隔 `SAMPLE_EVERY_N` 个决策时点保留一个，仍能按顺序保留完整横截面，从而保持每项统计量所衡量的内容，同时减少内存占用。
#
# 这种做法会改变精度。下方每张图和每项统计量都基于稀疏网格，而非所有决策时点，因此其标准误会宽于使用完整面板时的结果。
# 上方已注册的得分是在完整网格上计算的，不受影响。

# %%
SAMPLE_EVERY_N = 4  # 每隔 4 个决策时点保留一个
# 已注册产物的字段名称，以及分析辅助函数读取的字段名称。
_RAW_TO_ANALYSIS = {"fold": "fold_id", "prediction": "y_score", "actual": "y_true"}
representative_preds = []

# 代表行来自目录，因此每行都已带有其指代预测集的身份。此前使用手写的 registry.db 联接重新推导身份，这超出了接口边界，
# 重复查询了行本身已回答的问题，而且没有附带任何可纳入条件。`Result.open` 会通过 study 解析同一身份；
# 若哈希无法解析，就会在此处报错，而不会静默地贡献零行。
for row in best_per_family.filter(pl.col("family") != "causal_dml").iter_rows(named=True):
    family, config = row["family"], row["config_name"]
    prediction = Result.open(study, row["prediction_hash"])
    df = prediction.load()
    # `Result.load` 返回已注册产物，其列名为 `fold`、`prediction` 和 `actual`。
    # 本笔记本将该框架传给的每个辅助函数——`fold_performance_matrix`、`select_best_checkpoint`、`cross_sectional_ic`——
    # 都读取 `fold_id`、`y_score` 和 `y_true`；`case_studies/utils/backtest_loaders.py` 会将原始预测产物转换为这套字段名（:278）。
    # 本笔记本此前通过一个已完成重命名的加载器读取同一批行；现在经由 study 正确解析身份，但返回的是原始字段名。
    # 因此在此处重命名，而不是让每个调用点都额外支持一套字段名。此操作仅在字段尚未标准化时执行，避免重复重命名。
    df = df.rename({old: new for old, new in _RAW_TO_ANALYSIS.items() if old in df.columns})
    # 每隔 N 个决策时点保留一个，并保留所选时点的完整横截面。这只会缩减下方相关性和分桶图表读取的数据；
    # 所有已注册得分仍基于完整网格计算，不受影响。
    if SAMPLE_EVERY_N > 1 and "timestamp" in df.columns:
        keep_ts = df["timestamp"].unique().sort().gather_every(SAMPLE_EVERY_N)
        df = df.filter(pl.col("timestamp").is_in(keep_ts))
    df = df.with_columns(
        pl.lit(family).alias("family"),
        pl.lit(config).alias("config_name"),
        pl.lit(PRIMARY_LABEL).alias("label"),
        pl.lit(row.get("checkpoint_value")).alias("checkpoint_value"),
    )
    representative_preds.append(df)
    print(f"  {family}/{config}: {df.height:,} predictions (sampled 1/{SAMPLE_EVERY_N})")

if representative_preds:
    best_preds = pl.concat(representative_preds, how="diagonal_relaxed")
    print(f"\nTotal representative predictions: {best_preds.height:,}")
else:
    best_preds = pl.DataFrame()
    print("WARNING: No raw predictions could be loaded")

# %%
# 时间线上的验证折日期范围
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
# <a id="figure-1-cross-validation-timeline"></a>
#
# ### 图 1：交叉验证时间线

# %%
if best_preds.height > 0 and fold_ranges.height > 0:
    plot_cv_timeline(fold_ranges, n_splits, holdout_start)

# %% [markdown]
# 这里有两个逐步向前验证折——`evaluation.n_splits` 在 `config/setup.yaml` 中设置，每折的 `val_size: 6M`——
# 它们在一个维度上的证据很薄弱，在另一个维度上却并非如此。本单元就是为了防止把这两个数字混为一谈。
#
# **评分行数很多。** 预测集在分钟面板上评分，因此每折包含约一百个交易日，每天有数百个评分分钟，覆盖 113 只股票：总计数百万行。
# 上方按模型族列出的评分日覆盖表显示各模型族覆盖了多少天；决定两个模型族是否可比的是这个天数，
# 而非行数——模型族可能只覆盖较少天数，却因横截面更宽而增加行数。
#
# **决策数远少于评分行数，也少于行数给人的印象。** `resolve_decision_schedule` 会按
# `decision.cadence_by_label` 为此标签声明的频率对面板抽稀——即每十五分钟一次，并根据时钟而非行数确定——
# 因此每天约有 20 个决策，而不是几百个。模型会在每个可评分的分钟上评分；策略则每十五个 bar 才行动一次。
#
# **两个验证折无法提供不同市场状态的证据，增加样本量也不能替代。** 两个验证折都位于 2020—2021 年，并在
# `evaluation.holdout_start` 所设的 2021-07-01 留出起点处结束：这段时期经历了 COVID 后复苏、迷因股波动和前所未有的散户交易浪潮。
# 一个验证折中的行并非来自策略未来会遇到的不同市场状态的独立抽样，因此数百万行只能提高对这一时期的估计精度，对下一个时期却没有说明力。

# %% [markdown]
# <a id="2-what-was-actually-run"></a>
#
# ## 2. 实际运行了什么？
#
# 比较结果之前，先梳理哪些内容可以比较。并非每个模型族都在每个标签上训练过，模型章节产生的证据类型也不同：
# 预测、潜在结构和因果效应估计。每种证据只与同类比较，下方的覆盖图记录了各自类型。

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
# 三个预测模型族在主标签上完成了训练——`linear`、`gbm` 和 `deep_learning`——此外还有由它们构成的合成
# `ensemble`。因果估计 `12_causal_dml` 单独注册，因为它表示效应而非排序。上方覆盖图是某次运行实际包含哪些模型族和标签的权威记录；
# 本段说明设计原本的预期，值得将两者对照，而不是假定它们相同。
#
# 预期中的两个模型族按设计未出现。潜在因子模型（第 14 章）没有训练：十五分钟频率的微观结构特征不包含因子模型要分解的基本面横截面变化。
# `tabular_dl` 也没有训练，覆盖警告会同时标明这两者。
#
# 本研究考察了四个标签：主标签 `fwd_ret_15m`、方向变体（`fwd_dir_15m`）、较短期限（`fwd_ret_5m`）和较长期限
# （`fwd_ret_60m`）。两个收益变体包含与主标签相同的模型族；`fwd_dir_15m` 只包含 `linear` 和 `gbm`，
# 这足以回答主标签分类变体所提出的问题。所有跨模型族比较都使用主标签。

# %% [markdown]
# <a id="3-headline-comparative-view"></a>
#
# ## 3. 主要比较结果
#
# 比较模型族之前，先建立基线。如果最简单的模型——对 66 个微观结构特征进行线性回归——得到的 IC 为零或负值，
# 就说明在这一频率下，预测问题本身噪声过大。

# %%
# 线性基线
linear_metrics = all_metrics.filter(pl.col("family") == "linear")
if linear_metrics.height > 0:
    for name in ["ols", "ridge_a0.001", "ridge_a0.01", "ridge", "linear"]:
        baseline = linear_metrics.filter(pl.col("config_name") == name)
        if baseline.height > 0:
            ic = baseline["ic_mean"][0]
            std = baseline["ic_std"][0] if baseline["ic_std"][0] is not None else 0
            print(f"Linear baseline ({name}):")
            print(f"  IC mean:  {ic:+.4f}" if ic is not None else "  IC mean:  n/a")
            if std > 0:
                print(f"  IC std:   {std:.4f}")
                if ic is not None:
                    t_stat = ic / (std / np.sqrt(n_splits))
                    print(f"  t-stat:   {t_stat:.1f} (across {n_splits} folds)")
                else:
                    print("  t-stat:   n/a")
            break

# %%
# 完整排名（前 15 名）
print(f"\nFull ranking ({all_metrics.height} model × checkpoint variants):")
print(
    all_metrics.head(15).select(["family", "config_name", "checkpoint_value", "ic_mean", "ic_std"])
)

# %% [markdown]
# **如何解读这么小的秩相关。** 横截面秩相关是某一决策时点股票预测排序与实际排序之间的相关性。
# 接近零表示模型正确排序的股票对只比随机猜测略多。
#
# 之所以报告这种数值，而不是直接忽略它，是因为排序会被反复用于交易。根据主动管理基本定律，信息比率与相关性乘以独立下注次数的平方根成比例，
# 因此某一个 bar 上可忽略的相关性，可能在一年交易过程中累积起来。困难就在这个公式的前提上：同一标的连续的 15 分钟决策并非独立下注，
# 所以平方根项会高估可获得的收益；而这一乘积也无法说明交易扣除成本后是否仍有收益。
#
# 阅读各模型族的点估计时，也要一并阅读其区间。两个区间重叠时，无论点估计排序如何，证据都无法区分这两个模型族。
#
# 只有两个验证折时，基于折级得分计算的统计量几乎没有自由度。因此这里以每日得分作为分析单位来计算区间，应以这些区间作为主要依据。
#
# 因果 DML 不在此排名中。它记录在 `causal_runs` 表里，报告的是平均处理效应，而非相关系数。

# %% [markdown]
# <a id="how-much-signal-does-each-family-extract"></a>
#
# ### 各模型族提取了多少信号？
#
# 比较使用各模型族的代表项，同时考察跨验证折的一致性和平均表现。只有两个验证折时，这项检查较弱，
# 但它能发现最重要的问题：代表项的得分在两个验证折之间变号，说明它根本没有建立稳定关系。

# %%
# 构建验证折 × 模型族 IC 矩阵——优先使用注册表快速路径
if fold_metrics.height > 0:
    # 快速路径：使用注册表中的逐折 IC（无需原始预测）
    best_keys = best_per_family.select(["family", "config_name", "checkpoint_value"])
    fold_ic_parts = []
    for row in best_keys.iter_rows(named=True):
        mask = (pl.col("family") == row["family"]) & (pl.col("config_name") == row["config_name"])
        cp = row.get("checkpoint_value")
        if cp is not None:
            mask = mask & (pl.col("checkpoint_value") == cp)
        else:
            mask = mask & pl.col("checkpoint_value").is_null()
        part = fold_metrics.filter(mask)
        if part.height > 0:
            model_label = f"{row['family']}/{row['config_name']}"
            ic_col = "ic" if "ic" in part.columns else "ic_mean"
            fold_ic_parts.append(
                part.select(
                    pl.lit(model_label).alias("model_label"),
                    pl.col("fold_id"),
                    pl.col(ic_col).alias("ic_mean"),
                )
            )
    fold_ic = pl.concat(fold_ic_parts) if fold_ic_parts else pl.DataFrame()
else:
    # 慢速路径：从原始预测计算
    fold_ic = (
        fold_performance_matrix(best_preds, date_col=DATE_COL)
        if best_preds.height > 0
        else pl.DataFrame()
    )

# %% [markdown]
# <a id="figure-2-fold-by-model-performance-heatmap"></a>
#
# ### 图 2：按验证折和模型排列的表现热图

# %%
model_labels, fold_cols, matrix = plot_fold_heatmap(fold_ic)

# %%
# 各模型族的汇总统计量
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
# **如何阅读热图。** 每行代表一个模型族，每列代表一个验证折，颜色深浅表示该模型族代表项在该折上的得分。按以下顺序检查三点。
#
# 第一，检查各验证折间的符号是否一致。代表项在一个验证折上为正、另一个上为负，就没有显示出稳定关系，无论其平均值如何。
#
# 第二，比较同一行内的变化幅度与不同行间的变化幅度。如果跨验证折的变化与跨模型族的变化一样大，模型族排名就可能是从噪声中读出来的。
#
# 第三，查看哪些模型族缺失。没有色块表示该模型族未在本案例研究中训练，而不是训练后表现不佳；这两者不是同一结论。上方覆盖图会标明具体情况。
#
# 只有两个验证折，这些信息不足以支持折级稳定性结论。它们只能检查明显失败的情况——代表项未能保持符号——而非衡量一致性。

# %% [markdown]
# <a id="4-stability-over-time"></a>
#
# ## 4. 时间稳定性
#
# 只有两个逐步向前验证折，因此稳定性分析先天受限。我们无法计算有意义的四分位距，也无法识别双峰分布。
# 因此，我们关注两个验证折的模型族排名是否一致，以及其中是否有任何一个验证折得分为负。

# %% [markdown]
# <a id="figure-3-fold-performance-distribution-by-model-family"></a>
#
# ### 图 3：各模型族的验证折表现分布

# %%
plot_fold_boxplot(fold_ic)

# %% [markdown]
# 每个模型族只有两个数据点，因此箱线图退化为连接两个验证折 IC 的线段。第 1 节的代表项表已经列出各模型族对应的配置，此处不再重复：
# 它是该模型族在此标签上 IC 最高的配置，因此模型重新拟合后代表项也会变化。
#
# 线段应主要看符号，而非幅度。模型族在两个验证折上都为正，至少没有自相矛盾；若线段跨过零，则存在符号变化，但两个验证折无法判断哪一侧是偶然结果。
# **第 3 节和第 6 节基于 HAC 的逐日置信区间**提供了更强证据，因为它们汇总了许多天，而非两个区块；
# 若不同模型族的区间重叠，线段排序不能作为某个模型族胜过另一个的证据。
#
# **两个验证折带来的限制很严重。** 如果有 8 个验证折（如 ETF 案例研究），我们或许能区分“稳定但幅度一般”与“噪声很大但偶尔表现突出”。
# 只有两个验证折时，折级稳定性结论只能用于描述。后续判断均依据逐日 HAC 置信区间（第 3、6 节）、保形校准（第 7 节）和因果稳健性检查（第 7 节）。

# %% [markdown]
# <a id="5-what-are-the-models-learning"></a>
#
# ## 5. 模型学到了什么？
#
# 除了汇总 IC，我们还会检查预测的*结构*。有两个诊断问题值得关注：
#
# 1. **单调性**：更高的预测得分是否对应更高的实际 15 分钟收益？单调关系说明模型具备排序能力。
# 2. **多样性**：不同模型族产生的排名是相似还是不同？在信号较弱的 15 分钟频率下，集成模型的多样性尤其有价值。

# %%
# 计算各模型族最佳模型的预测分桶单调性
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
unconditional_mean = float(best_preds["y_true"].mean()) if best_preds.height > 0 else None
plot_bucket_monotonicity(
    bucket_results, N_BUCKETS, unconditional_mean=unconditional_mean, cost_range=cost_range
)

# %% [markdown]
# 通过单调性图检查各分桶是否按序排列，通过下方的价差检查这种排序是否值得交易。这是两个不同问题：
# 信号可以正确排序，但每个 bar 带来的价格变动仍小于一次往返交易的成本；在本案例中，这属于常见情况，而非例外。
#
# 柱形图展示各模型族在主标签上的代表项，即第 1 节列出的同一配置；其幅度来自辅助函数，而非此单元中的计算，因此文字不会与图表脱节。
#
# **优势与成本之比均低于 1。** 在任何合理的成本假设下，每 bar 的十分位组价差都无法覆盖一次往返交易成本：2 至 10 个基点的往返成本会将其淹没。
#
# 年化后的视角使这个问题仍有讨论空间，因为价差会在决策网格上累积，而成本按每笔交易收取。一个完整交易时段有 20 个决策槽位，而非按 9:30 至 16:00 网格计算出的 26 个——
# `resolve_decision_schedule` 会按时钟应用标签的十五分钟频率，评分窗口为 10:31 至 15:43——每年约有 253 个交易时段。
# 只交易最极端信号、且只在有利状态下交易的选择性策略，可以累积价差，同时只需在其中一部分槽位上支付成本。
#
# 因此，策略需要一套跳过槽位的规则。每个槽位的优势已由信号决定；策略设计能改变的是需要为多少个槽位支付成本。
# 第 16 章的槽位机制会具体展示本案例如何实现这一点。

# %%
# 两两预测相关性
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
# **如何阅读相关性矩阵。** 每个单元格表示两个模型族的代表预测在相同行上的相关性。它回答了得分无法回答的问题：
# 两个排序表现相近的模型是否给出了相同排序。
#
# 模型族之间高度相关，表示它们发现了相同结构，组合后增益有限。低相关表示它们从相同特征中读出了不同信息；
# 即便任何一个模型都不更强，组合也可能比单独使用其中一个更稳定。
#
# 低相关本身不代表好消息。两个模型可能因为各自拟合了不同噪声而产生分歧；在矩阵中，这与它们捕捉到真正不同的结构看起来一样。
# 区分二者要看它们是否都能在样本外保持排序，这正是验证折视图和置信区间所要回答的问题。
#
# 因果 DML 按设计不出现在此处：它产生的是效应估计，而非可计算相关性的逐行预测。

# %% [markdown]
# <a id="how-much-does-additional-model-complexity-help"></a>
#
# ### 增加模型复杂度能带来多少帮助？
#
# 对记录了检查点的模型，曲线展示验证得分如何随训练推进而变化。曲线先升后降，标示出额外容量开始拟合噪声的阶段。
# 行数在此并不能提供保护：即使信号很弱且高度重叠，大量行仍会让灵活模型记住噪声。

# %%
# 使用预计算指标绘制学习曲线（快速路径）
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

# %%
# 用数据计算模型容量与精度的关系，而非凭推断。GBM 网格将 `num_leaves` 设为 7、15、31、63，并与三种损失函数交叉组合，
# 因此“更大容量是否有助于此面板”可在注册表中得到答案，无需根据胜出配置的名称争论。均值和最大值都要报告，因为二者可能不一致：
# 最大值是从样本中抽到的最好结果，叶子数对应的可评分候选项越多，最大值通常越大；均值则描述该设置的整体表现。`all_metrics` 每行代表一个配置—检查点组合，
# 因此决定最大值抽样范围的是 `n_scored`，而非 `n_configs`。
_gbm = all_metrics.filter(pl.col("family") == "gbm")
_leaf_summary = (
    _gbm.with_columns(
        pl.col("config_name").str.extract(r"leaves_(\d+)", 1).cast(pl.Int64).alias("num_leaves")
    )
    .drop_nulls("num_leaves")
    .group_by("num_leaves")
    .agg(
        n_configs=pl.col("config_name").n_unique(),
        n_checkpoints=pl.col("checkpoint_value").n_unique(),
        n_scored=pl.len(),
        best_ic=pl.col("ic_mean").max(),
        mean_ic=pl.col("ic_mean").mean(),
    )
    .sort("num_leaves")
)
if _leaf_summary.height:
    print("GBM leaf count against IC on the primary label:")
    print(_leaf_summary)
else:
    print("No GBM configs carrying a leaf count in their name; capacity read skipped.")

# %% [markdown]
# 学习曲线展示会输出检查点的模型族，其 IC 如何跨训练检查点变化；上表则回答曲线无法回答的问题：在此面板上，模型容量是否有帮助。
#
# **应将均值列和最优值列对照阅读。** 它们回答不同问题。如果平均 IC 随叶子数增加而上升，说明该设置受益于更大容量；
# 如果只有最大值上升，叶子数更多的配置可能只是因为可评分候选项更多，更容易抽到较大的最大值。
# 两者不一致时，应相信均值，因为更大的样本通常会有更大的最大值，无论模型族是否具有优势——第 3 节讨论模型族最大值时也是同一逻辑。
# `n_scored` 是影响该比较的计数；若不同叶子数对应的计数相同，最大值来自同样大小的样本，这一列才可在该维度上直接比较。
#
# 不应将任一列视为普遍适用的提升模型原则。这只涉及一个标签、两个验证折和一个面板；而且每行都经过两层汇总：
# 网格将叶子数与损失函数交叉组合，每个配置又在每个训练检查点贡献一行。因此，同一个叶子数单元格会混合对容量反应不同的损失函数，
# 以及同一拟合过程不同阶段的检查点。`n_scored` 等于 `n_configs` 乘以每个配置输出的检查点数；因此，产生最大值的搜索范围远大于配置数量本身所显示的范围。
#
# **本案例重点展示的集成模型并未采用上表的赢家。** `ensemble.max_num_leaves` 在 `config/setup.yaml` 中为 31，
# 因此展示的均值预测会对叶子数为 7、15 和 31 的成员取平均，并完全排除 63 叶子的成员。
# 这并非与上表竞争时的疏漏：上表是在一个验证样本上给单个配置排名，而对正则化成员取平均，是押注模型族能在样本外推广，而单个最大值不能。
# 第 16 章会在相同条件下、使用样本外数据比较二者。
#
# `deep_learning/nlinear` 是架构上近似线性的序列模型，而非深层循环模型；它最高的 IC 来自单个配置，没有有意义的“轮次—IC”变化过程可用于跨架构比较。
#
# 曲线本身显示的形态——单调上升后趋于平台，或达到峰值后回落——回答了是否过拟合的问题；答案取决于曲线形状，而非得分水平。

# %% [markdown]
# <a id="which-features-drive-the-forecasts"></a>
#
# ### 哪些特征驱动预测？
#
# 单次拟合得到的特征重要性只是个例。只有两个逐步向前验证折时，即便某特征“反复出现”，证据门槛仍很低。
# 我们检查 66 个微观结构特征中哪些会持续驱动预测，重点寻找在两个验证折中都进入前 5 名的特征。

# %%
# 优先使用基于提升树的增益；只有提升器无法读取时，才使用特征与预测的相关性。二者是不同指标，后备方案并非前者的弱化版本：
# 增益表示特征在已拟合 GBM 树中减少了多少损失，后备指标则是特征与 LINEAR 模型得分之间的秩相关。两者可能完全不同；
# 将二者都放入同一变量，就会让标题写着“特征重要性”的图实际展示另一种指标。`IMPORTANCE_SOURCE` 会写入图标题，说明最终绘制的是哪一种。
gbm_importance = load_gbm_feature_importance(CASE_STUDY, label=PRIMARY_LABEL, top_n=TOP_N_FEATURES)
IMPORTANCE_SOURCE = "gbm_gain" if gbm_importance is not None else None

if gbm_importance is None:
    # 后备方案：计算特征—预测 IC（每个特征与 y_score 之间的相关性）
    print(
        "No readable GBM boosters. Falling back to feature-prediction correlation, which is a "
        "different quantity - see the note above and read the figure title."
    )

    features_path = CASE_DIR / "features" / "financial.parquet"
    if features_path.exists() and best_preds.height > 0:
        features_df = pl.read_parquet(features_path)
        feat_cols = [c for c in features_df.columns if c not in [DATE_COL, ENTITY_COL]]

        # 将最佳线性模型预测与特征合并
        linear_preds = best_preds.filter(pl.col("family") == "linear")
        if linear_preds.height > 0:
            # 将联接双方对齐到预测所用的时钟。此前的对齐逻辑只处理了 Date 类型的特征列，因此漏掉了这两种实际差异：
            # 序列路径返回的时间单位为 us，而面板以另一单位存储；此外，经过 pandas 往返转换可能会丢失时区。
            # 2026-09-09 在冒烟链路中测得：预测为 `datetime[us, UTC]`，特征为无时区的 `datetime[us]`；
            # 联接因此报错，而不是匹配为空——报错反而是较好的情况。
            if features_df[DATE_COL].dtype == pl.Date:
                features_df = features_df.with_columns(pl.col(DATE_COL).cast(pl.Datetime("us")))
            features_df = align_join_clock(features_df, linear_preds.schema[DATE_COL], DATE_COL)
            merged = linear_preds.join(features_df, on=[DATE_COL, ENTITY_COL], how="inner")

            # 逐折计算每个特征与 y_score 的相关性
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
                # 在每个验证折内归一化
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
                IMPORTANCE_SOURCE = "linear_correlation"
                print(
                    f"Computed feature-prediction correlation for {len(top_features)} features across {merged['fold_id'].n_unique()} folds"
                )

_IMPORTANCE_TITLES = {
    "gbm_gain": "GBM gain: a small feature set stays important across folds",
    "linear_correlation": (
        "FALLBACK - linear model feature correlation, NOT GBM gain: "
        "which features move with the linear score"
    ),
}
if gbm_importance is not None and gbm_importance.height > 0:
    print(
        f"Feature importance ({IMPORTANCE_SOURCE}): {gbm_importance['feature'].n_unique()} "
        f"features × {gbm_importance['fold_id'].n_unique()} folds"
    )
else:
    print("Feature importance data not available.")

# %% [markdown]
# <a id="figure-7-feature-importance-stability-heatmap"></a>
#
# ### 图 7：特征重要性稳定性热图

# %%
plot_feature_importance_heatmap(
    gbm_importance,
    TOP_N_FEATURES,
    title=_IMPORTANCE_TITLES.get(IMPORTANCE_SOURCE, "Feature importance across folds"),
)

# %% [markdown]
# **热图展示什么、不展示什么。** 基于增益的重要性表示某个特征在已拟合树中减少了多少损失。它既不是因果结论，也不是预测能力排名：
# 两个相关特征会分摊增益，因此某特征可能确实重要，却因近似副本吸收了贡献而得分偏低。应据此查看模型依赖哪些特征，并关注它们是否跨验证折持续出现，而非某一折中的数值高低。
#
# **时段信息占主导，且其表达形式本身就是发现。** 面板同时提供连续时段位置（`time_since_open`、`time_to_close`）和二元分桶指标
# （`is_first_30m`、`is_last_30m`）。模型大量使用连续变量，几乎不使用指示变量。分桶只能说明 bar 是否位于某个命名时段内；
# 连续位置则允许树在时段内任意位置分裂并继续细分，这正是提升集成模型擅长利用的形式。
#
# 开盘和收盘时段具有各自的微观结构，这一点已有充分证据——隔夜信息会在开盘时反映为更宽价差和集中的成交量；收盘时则有再平衡和 MOC 交易流。
# 这张图补充说明，模型无需依赖分桶指标也能利用这些信息。
#
# 订单流和流动性特征会出现在热图中，但未能跨两个验证折持续出现；这说明信号较为分散：没有单一微观结构特征贡献大部分增益，
# 而具体浮现哪些特征会随窗口变化。这意味着信号是分散的：没有单一微观结构特征承载大部分信号，但时段背景会改变哪些特征重要。
# 模型可能隐式学到了“开盘时订单流失衡更重要；收盘时价差变化更重要”，但只有两个验证折，无法确认这一点。

# %% [markdown]
# <a id="6-heterogeneity-labels-horizons-and-regimes"></a>
#
# ## 6. 异质性：标签、期限和市场状态
#
# 本节回答两个问题：信号是否随预测期限变化？模型排名是否取决于日内波动状态？这两点对 15 分钟频率下的策略设计都很重要。

# %% [markdown]
# <a id="multi-label-comparison"></a>
#
# ### 多标签比较
#
# 三个回归标签覆盖不同期限：较短期限（`fwd_ret_5m`）、主标签 `fwd_ret_15m` 和较长期限（`fwd_ret_60m`）。
# 分类变体 `fwd_dir_15m` 使用不同指标评分，因此不纳入下方森林图；图中按标签展示各模型族代表项及其区间。
# 对未运行的情况，图中会明确标记，而非留为空白，从而显示覆盖缺口。

# %%
multi_rows = []
for lbl in REGRESSION_LABELS:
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
    labels=REGRESSION_LABELS,
    label_display={
        "fwd_ret_5m": "fwd_ret_5m (intra-bar)",
        "fwd_ret_15m": "fwd_ret_15m (one-bar, primary)",
        "fwd_ret_60m": "fwd_ret_60m (four-bar)",
    },
    title="NASDAQ-100 microstructure - highest IC per family × horizon (HAC 95% CI)",
)

# %% [markdown]
# **如何阅读期限森林图。** 每行代表一个模型族在一个标签期限上的表现；标记表示代表项得分，横线表示该得分的置信区间。
# 按证据支持力度从强到弱，可作以下三种解读。
#
# 区间跨过零，意味着该期限下关系的符号尚未确定。这比点估计较小更有解释力，应先检查每一行是否如此。
#
# 沿同一模型族*向下*比较，可以看到期限如何改变可检测到的内容。较短期限缩短了预测与结果之间的间隔，
# 因而期间累积的无关波动较少，通常更容易检测到这种关系。但这并不意味着更容易*交易*：
# 期限越短，调仓越频繁，跨越价差的次数越多；成本笔记本正是要解决这一矛盾。
#
# 在同一期限上*跨模型族*比较，是三种解读中证据最弱的一种。区间重叠时，证据无法区分这些模型族，不应将标记的先后顺序报告为排名。
#
# 缺失色块表示该模型族没有在该期限上训练，这与训练后得分较低不同。覆盖图记录了哪些模型族运行过；
# `causal_dml` 按设计不在图中，因为它估计的是效应，而非排序。

# %% [markdown]
# <a id="regime-conditioning"></a>
#
# ### 市场状态条件分析
#
# 条件变量是横截面离散程度：横截面差异越大，可供排序的空间越大，微观结构信号出错或正确的余地也越大。
# `regime_conditional_ic` 会在每个决策时点计算当时有报价的标的之间实际收益的标准差，
# 再按中位数将决策时点分为 `high_vol` 和 `low_vol`，并分别计算两组中的秩 IC。
#
# 每个时间戳的离散程度按中位数切分，会带来两点限制，决定下图能说明什么。两组按构造大小相等，
# 因此“半数决策时点属于高波动状态”只是算术结果，不是发现。分类单位是单个决策时点，而非日期或市场状态区间，
# 所以相邻 bar 可能被分入不同组——这种划分区分的是离散和紧密的横截面，不能识别策略身处其中时可判断的波动时期。
#
# 切分基于上方加载的抽样网格，因此中位数是保留时间戳的中位数，而非所有已评分时间戳的中位数。

# %%
# 计算不同市场状态下的 IC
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
# ### 图 8：不同波动状态下的条件表现

# %%
plot_regime_bars(regime_df)

# %% [markdown]
# 市场状态敏感性对日内微观结构策略至关重要。在高波动时期（横截面离散程度较大），微观结构信号通常更强：
# 价差变宽、订单流失衡的信息量增加，横截面也会更明显地分化。在低波动时期，所有股票走势趋于一致，微观结构特征提供的区分度更低。
#
# 如果所有模型族的高波动 IC 都显著高于低波动 IC，策略就有了天然的“何时交易”筛选条件：在信噪比最低的平静市场中减少仓位。
# 通过避开每 bar 预期收益不足以覆盖价差的交易，这种状态条件分析可能显著改善扣除成本后的净优势。

# %% [markdown]
# <a id="7-structural-and-causal-evidence"></a>
#
# ## 7. 结构与因果证据
#
# 并非所有模型章节都会产生可比较的预测得分。第 14 章（潜在因子）提取结构；第 15 章（因果 DML）估计处理效应。
# 这两类结果需要单独呈现证据。

# %% [markdown]
# <a id="latent-factors-ch14"></a>
#
# ### 潜在因子（第 14 章）
#
# NASDAQ-100 微观结构案例研究**没有训练**潜在因子模型。在 15 分钟频率下，113 只股票的横截面缺少因子模型所需的基本面异质性——
# 它们都是美国大型科技股，微观结构变化高度相关。对日内微观结构特征应用 PCA 或 CAE，提取到的会是全市场波动模式，而非可交易的横截面因子。
#
# 这与本书中其他更广泛的面板形成对比。US Firm Characteristics 声明 `universe.n_assets: 2500`，
# SP500 Equity+Options 声明 633，而本案例声明 115 只股票，其中 113 只有价格和预测值。
# 这些数字来自各案例研究的 `config/setup.yaml` 声明，并非某次运行实际实现的数量，因此应将其视为数量级比较：
# 横截面扩大约 20 倍，才足以让潜在因子具有可变化的空间。

# %% [markdown]
# <a id="causal-dml-ch15"></a>
#
# ### 因果 DML（第 15 章）
#
# 因果结果存放在专用的 `causal_runs` 表中，与 `prediction_metrics` 分开。因果 DML 估计微观结构处理变量对下一根 bar 收益的
# **平均处理效应**，并提供 HAC 稳健标准误和反证检验。它不产生逐资产的横截面得分，因此报告 ATE/SE/p_HAC，而非 IC。
#
# 处理变量：`signed_vol_share`（bar 上的带符号成交量占比）；混杂因素：`rel_spread_close`、`rv_5m`、`r1m`。
# embargo 为 **16 个 period**，在这个一分钟面板上即十六分钟：它依据 `labels.buffer`（`16min`），而非处理变量自身一个 bar 长的构造窗口。
# `causal_runs.embargo` 记录运行实际使用的值，`12_causal_dml` 解释了这一选择。

# %%
# `causal_runs` 以 `causal_hash` 为键；该身份覆盖验证折与安慰剂的时间结构、随机种子、预测期限、行数上限和开发期截止时间，而不覆盖标签。
# 因此，在任何不同设计下重跑因果笔记本，都会为同一标签写入第二行，而不是替换第一行；对整张表执行 `ORDER BY label` 会列出两项无法区分的估计。
# `CausalResult.one` 会解析某标签当前生效的唯一身份；若注册表存在歧义，它会拒绝选择，而不是任意挑一项。
# 本节读取的就是这个当前身份；被取代的行只计数，不展示。
import sqlite3 as _sqlite3

DECLARED_LABELS = [PRIMARY_LABEL, *[lbl for lbl in REGRESSION_LABELS if lbl != PRIMARY_LABEL]]

with _sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as _con:
    _recorded = _con.execute("SELECT count(*) FROM causal_runs").fetchone()[0]
    _attempted = {r[0] for r in _con.execute("SELECT DISTINCT label FROM causal_runs")}

_causal_rows = []
_unresolved = {}
for _label in [lbl for lbl in DECLARED_LABELS if lbl in _attempted]:
    try:
        _result = CausalResult.one(study, label=_label, execution_tier="canonical")
    except ValueError as _exc:
        _unresolved[_label] = str(_exc)
        continue
    _causal_rows.append(
        {
            "label": _label,
            "causal_hash": _result.hash[:12],
            "dml_effect": _result.metrics["dml_effect"],
            "dml_se_hac": _result.metrics["dml_se_hac"],
            "p_value_hac": _result.metrics["p_value_hac"],
            "naive_effect": _result.metrics["naive_effect"],
            "confounding_bias_pct": _result.metrics["confounding_bias_pct"],
            "refutation_p": _result.metrics["refutation_p"],
            "n_obs": _result.metrics["n_obs"],
        }
    )

causal_df = pl.DataFrame(_causal_rows).sort("label") if _causal_rows else pl.DataFrame()
print("Causal DML on signed_vol_share:")
print(f"labels carrying a current causal identity: {causal_df.height} of {len(_attempted)} run")
print(f"superseded rows also in the table: {_recorded - causal_df.height}")
print(causal_df)
for _label, _why in _unresolved.items():
    print(f"unresolved: {_label}: {_why}")

# %% [markdown]
# **如何阅读因果结果行。** 每行都是平均处理效应估计：控制混杂因素后，`signed_vol_share` 每变化一个单位，结果会变化多少。
# 有四列决定了该行能够支持什么结论。
#
# 朴素效应和调整后效应共同说明调整产生了什么影响。调整后效应更小时，混杂因素解释了部分原始关联；
# 调整后效应更大时，混杂因素掩盖了部分关联。两个方向都有信息；差距较大时，应先检查干扰项模型，再决定是否相信结果。
#
# Newey-West p 值和置换 p 值回答不同问题，而且经常不一致，`12_causal_dml` 对此有完整说明。若二者不一致，应对参数检验的结果保持怀疑。
#
# **`refutation_p` 目前还不是一个能否定此估计的检验，不应被读作检验通过。** 置换反证会在区块内打乱处理变量；
# 区块至少要覆盖估计所依赖的自相关长度，否则置换会破坏安慰剂本应保留的结构。目前区块长度取自标签缓冲区，而非处理变量自身的窗口；
# `signed_vol_share` 没有声明窗口，因此区块长度并非由它需要界定的量推导而来。按此方式构造的反证会必然通过。
# `us_firm_characteristics` 曾在其处理变量上测得这种情况：安慰剂分布完全位于观测效应之上，相差多个标准差，因此反证检验返回 p 值 1。
# 无法包含真实值的安慰剂分布并不能提供有关真实值的证据。
# 在处理变量声明自身窗口之前，应将该列视为尚无定论。
#
# 效应按处理变量单位测量，而不同标签或案例研究中的处理变量单位不可直接比较。绝对值看起来极小的效应，
# 乘以股票间实际观测到的 `signed_vol_share` 离散程度后，可能重要，也可能不重要。策略笔记本会完成这一乘法，并计入据此交易的成本。
#
# 这些结果行不能与上方的相关系数比较。它们估计的是干预某一特征的效应；秩相关衡量的是所有特征构成的排序对收益排序的预测能力。

# %% [markdown]
# <a id="calibration-are-prediction-intervals-honest"></a>
#
# ### 校准：预测区间是否可信？
#
# 点 IC 说明平均而言排序是否正确，却无法说明模型的*不确定性*是否校准良好。此处测量的宽度，是八个声明使用
# `conformal_weighted` 分配器的案例研究用于确定仓位的区间宽度。本案例并未使用该分配器：
# 此处 `backtest.sweep.allocators` 配置为 `equal_weight`、`score_weighted` 和 `inverse_vol`，
# 因此下方诊断只描述模型，下游没有组件会使用它。校准按标的进行，使用在 `t - h` 时已知的每个绝对残差；
# 其中 `h` 是该标签以数据步数计的预测期限。如果某标的自身的残差太少，则回退到合并所有标的计算的分位数。
# 当某次决策的绝对残差落在该半宽以内时，该决策即被覆盖；`n_uncalibrated` 统计未经过预热、且不由任何覆盖率图表描述的决策。
#
# 实际覆盖率明显低于名义水平，说明残差尺度估计过度自信——模型出错的频率高于训练期区间所暗示的频率。
# 区间宽度以其所评估结果标准差的比例报告，因此收益尺度不同的模型族仍可比较；在覆盖率相同的情况下，宽度更小意味着区间更紧、更有用。
#
# 应将其视为残差离散程度的诊断，而非保证。Split conformal 的有限样本覆盖保证（Vovk 等，2005；Lei 等，2018）要求校准分数与评估分数可交换，
# 而收益残差并不可交换：它们存在序列相关，离散程度也会随市场状态变化。因此，此处名义水平只是方法试图达到的目标，并非实际保证。
# 在使用该分配器的案例中，分配器将区间宽度作为波动率估计值，而不会使用覆盖率水平；因此，校准不佳的区间会作为尺度而非概率进入仓位计算。
# 完整的保形预测工具集（CQR、ACI）见第 12 章第 12.6 节 / `12_gradient_boosting/11_conformal_gbm`。
#
# 每行是该模型族在主标签上 IC 最高的配置。这是模型层面的排名，而非筛选流程的排名——每个选择阶段都按验证集回测 Sharpe 排名——
# 此处使用它，是因为该诊断运行时还没有任何回测结果可供排序。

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
# **如何阅读覆盖率表。** 有两列值得关注，而且它们可能分别不达标。
#
# 实际覆盖率与名义覆盖率的对照是校准检查。声明为某一置信水平的区间宽度，理应在仓位所对应的决策中以相应频率包含实际残差。
# 实际覆盖率明显低于名义值，表示模型过度自信、出错频率偏高；高于名义值则表示区间比所需范围更宽。
#
# **这些结果对仓位大小说明了什么，又没有说明什么。** `conformal_weighted` 会在每个时间戳、每一侧内部将 `1/width` 归一化，
# 因此若所有区间宽度都等比例过小，每个权重仍保持不变——误差会在归一化中抵消。覆盖率说明残差尺度，只有标的区间宽度之间的*差异*会进入投资组合。
# 因此，系统性覆盖不足表示不确定性估计偏乐观，而非某个具体仓位过大；此表也没有检验区间宽度能否正确排列不同标的的风险。
# 应将其视为残差尺度诊断。
#
# 每标准差区间宽度说明达到该覆盖率付出了什么代价。若区间只有跨越收益分布的数个标准差才能达到名义覆盖率，
# 它虽然诚实，但信息有限。应将两列结合起来，描述残差尺度：用多宽的区间实现了多少覆盖率。
# 两列都不衡量不同标的之间区间宽度的差异，而这正是分配器所读取的唯一内容，因此它们都不能判断某模型族是否适合据此确定仓位。
#
# 一个模型族可以排序良好，却在覆盖率上严重不达标。排序只取决于预测次序；覆盖率取决于标的过去残差的尺度能否延续到当前仓位所对应的决策。
# 覆盖不足可能是因为残差尺度无法在样本外保持，也可能来自有限样本波动、残差不独立，或某些标的使用合并回退值而非自身历史记录来确定仓位——此表无法区分这些原因。
# 在信任区间宽度用于仓位管理之前，应先检查其横截面差异；这与预测排序无关，排序不受影响。

# %% [markdown]
# <a id="8-pre-backtest-judgment-and-handoff"></a>
#
# ## 8. 回测前判断与交接
#
# 下方汇总了回测所依赖的各模型族证据：代表项得分及其区间、跨验证折表现，以及预测区间是否校准。
# 两个验证折提供的时间证据有限，因此汇总描述的是测量结果，而非建议。

# %%
synthesis_rows = []

for row in best_per_family.iter_rows(named=True):
    family = row["family"]
    config = row["config_name"]
    ic_mean = row["ic_mean"]
    ic_std_val = row.get("ic_std") or 0

    label_key = f"{family}/{config}"
    fam_folds = (
        fold_ic.filter(pl.col("model_label") == label_key) if fold_ic.height > 0 else pl.DataFrame()
    )

    if fam_folds.height > 0:
        fold_ics = fam_folds["ic_mean"].to_numpy()
        median_ic = float(np.median(fold_ics))
        std_ic = float(np.std(fold_ics))
        pct_pos = float((fold_ics > 0).mean())
        worst = float(np.min(fold_ics))
    else:
        median_ic, std_ic, pct_pos, worst = (
            ic_mean,
            ic_std_val,
            (1.0 if ic_mean > 0 else 0.0),
            ic_mean,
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
        ci_tier = "excludes_zero_or_positive_pct>0.6"
    elif ic_mean > 0:
        ci_tier = "positive_mean_only"
    else:
        ci_tier = "below_credibility"

    synthesis_rows.append(
        {
            "family": family,
            "config": config,
            "ic_mean": round(ic_mean, 4),
            "ic_median": round(median_ic, 4),
            "ic_std": round(std_ic, 4),
            "pct_positive": round(pct_pos, 2),
            "worst_fold": round(worst, 4),
            "spread_bps": round(spread * 10000, 1),
            "ci_tier": ci_tier,
        }
    )

synthesis = pl.DataFrame(synthesis_rows).sort("ic_mean", descending=True)
print("Synthesis Table:")
print(synthesis)

# %% [markdown]
# <a id="how-to-read-the-synthesis-table"></a>
#
# ### 如何阅读综合表
#
# 每个模型族占一行，汇总上文分别测量的内容：代表项得分及其区间、逐折表现、十分位分桶价差和预测区间校准情况。
# 应横向阅读每一行，而非纵向阅读某一列，因为模型族只有在多项条件同时满足时才可用，而且这些条件可能分别失败。
#
# 不同行的区间重叠时，这些证据无法区分相应模型族，不应将点估计次序报告为排名。只有两个验证折时，
# 逐折列只能作为稳定性的弱证据，其作用是暴露符号变化，而非衡量一致性。
#
# 校准列用于补充说明仅看得分表现良好的模型族，而非将其排除。即使模型的区间没有达到名义覆盖率，仍可以依据其排序进行交易；
# 但能否按这些区间宽度确定仓位，不是覆盖率列所能回答的问题，因为 `conformal_weighted` 使用的是宽度横截面，而覆盖率衡量的是其尺度。
# 应先测量横截面差异，再据此确定仓位。
#
# 因果结果行单独报告，不会插入此表。它们估计的是某个特征的效应，而不是预测收益。
#
# <a id="the-decay-question-this-table-cannot-answer"></a>
#
# ### 此表无法回答的衰减问题
#
# 此处每项得分都假设在一个决策时点生成的预测会在下一个时点执行。信号计算、组合构建和订单路由都发生在这两个时点之间。
# 若关系在这段时间内减弱，实际可实现的表现就会低于测量值；在此期限下，优势几乎没有空间继续衰减，否则交易成本就会超过它。
# 验证得分无法衡量这一差距；按预定时点成交的回测与延迟一分钟成交的回测会给出不同结果。
#
# <a id="forecast-representation"></a>
#
# ### 预测的使用方式
#
# 回测中，预测值会用于：
#
# - **按排名选择**：按得分排序，在每个决策时点以相同规模选取排名最高和最低的标的，使仓位取决于排序而非市场方向。
# - **市场状态过滤**：仅在横截面足够分散、值得依据排序交易时入场。如果标的间的预测差异小于切换标的的成本，
#   那么无论排序多正确，按此交易都会亏损。
# - **集成**：对排序不同的模型族取平均，可以降低组合排序的方差。它不会增强排序本身；其主要价值是防止某个模型族校准不佳，而非创造优势。
#
# <a id="what-this-analysis-does-not-tell-us"></a>
#
# ### 本分析未能说明什么
#
# - **执行可行性**：在 113 只股票上每 15 分钟调仓，需要机构级执行基础设施。同时交易排名最高和最低十分位股票的市场冲击可能超过预测优势。
# - **信号衰减**：我们假设在下一根 bar 执行。任何延迟都会使表现按几何级数下降。
# - **容量**：即使 NASDAQ-100 股票，在 bar 级别的日内流动性也有限。\$10M 策略可能面临显著市场冲击；\$100M 策略几乎肯定会。
# - **幸存者偏差**：115 只股票的股票池依据 NASDAQ-100 成分资格选取，而该资格是回看式确定的。
# - **两个验证折的限制**：这是最重要的保留意见。2020—2021 年是异常时期（COVID、散户交易热潮、迷因股）。这些模式能否在正常市场中持续，尚不清楚。
#
# **下一步**：使用 `14_backtest.py` 进行策略模拟，使用 `15_portfolio_management.py` 确定仓位规模，使用 `20_strategy_analysis.py` 查看端到端结果。

# %% [markdown] tags=["results"]
# <a id="what-the-comparison-found-on-this-run"></a>
#
# ### 本次运行的比较结果
#
# 每个模型族在完整覆盖下、主标签上的代表项及其 HAC 区间；相同指标在不同标签期限上的表现；以及因果结果行。
# 因果结果表示效应而非相关性，不能与上方各行比较。

# %%
_ci_cols = [c for c in ("ic_ci_lo", "ic_ci_hi") if c in best_per_family.columns]
print(f"Representative per family on {PRIMARY_LABEL} (full coverage only):")
print(best_per_family.select(["family", "config_name", "checkpoint_value", "ic_mean", *_ci_cols]))

# %%
if "ic_n_days" in all_labels_metrics.columns:
    _horizon = (
        all_labels_metrics.filter(pl.col("family").is_in(["linear", "gbm", "deep_learning"]))
        .group_by(["label", "family"])
        .agg(pl.col("ic_mean").max().alias("highest_ic"), pl.len().alias("sets"))
        .sort(["family", "label"])
    )
    print("\nHighest registered score by label and family:")
    print(_horizon)

# %%
if causal_df.height > 0:
    print("\nCausal rows (average treatment effects, not correlations):")
    print(causal_df)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **只比较在相同时段内测量的结果。** 一套预测集的评分决策日数若少于相邻项，它并非同一数值的较弱版本，而是不同的数值。
#    在任何比较前，将代表项限制为完整覆盖，排名才有意义；这项检查也最可能改变排在首位的配置。
#
# 2. **模型族的代表项包含其检查点信息。** 同一配置的两个检查点就是两个模型。若按配置名称将它们合并成一行，
#    某项统计量背后的验证折数量会翻倍，并报告两个不同拟合结果的平均值。
#
# 3. **相关性强度和区间宽度回答不同问题。** 点估计说明在此样本上哪种排序更好；区间说明样本实际支持这一排序的程度。
#    只有两个逐步向前验证折时，区间足够宽；区间重叠应解读为证据无法区分，而非排名接近。
#
# 4. **保形覆盖率反映的是跨期迁移能力，而非排序准确度。** 模型可以排序良好，但样本外预测区间仍可能无法达到名义覆盖率，
#    因为训练期间学到的残差尺度未必能延续到后续窗口。两项诊断彼此独立，模型必须通过你打算依赖的那项。
#
# 5. **因果效应不是预测得分。** `causal_runs` 中的结果行估计单个特征变化对结果的影响。它们与秩相关没有共同尺度，
#    回答的问题也不同，因此不会进入预测排名，也不会计入模型族覆盖率。
#
# **已知局限**：2020—2021 年只有两个逐步向前验证折，即两个独立窗口；而该时期的市场状况异常，因此此处折级稳定性结论仍属初步判断。
# 行级诊断使用抽稀的决策时点网格，其标准误会宽于已注册得分对应的标准误。股票池使用时点上的 NASDAQ-100 成分股，
# 这是一个大型科技股横截面，而非广泛分散的股票池。
#
# **下一步**：使用 `14_backtest.py` 将这些预测用于模拟日内交易。
