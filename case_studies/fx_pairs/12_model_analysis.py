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
# <a id="model-analysis---fx-pairs"></a>
#
# # 模型分析：外汇货币对
#
# 本 notebook 读取完整登记的验证预测总体。它比较模型族、检查点、跨折稳定性、预测一致性和不确定性，但不为部署
# 选择模型。每个具体模型配置都会进入等权回测；之后依据验证期回测 Sharpe 进行选择。
#
# **学习目标**
#
# - 按标签、模型族、配置和检查点审计完整预测总体。
# - 比较预测诊断，但不将其作为选择标准。
# - 根据规范预测产物评估稳定性和按时间排列的保形覆盖率。
# - 将因果估计与预测模型族证据分开。
#
# **书中参考**：第 11–15 章
#
# **前置条件**：`06_linear`、`07_gbm`、`08_tabular_dl`、`09_dl_tcn`、
# `10_dl_nlinear` 和 `11_causal_dml`。

# %%
"""分析完整的外汇验证预测总体。"""

import plotly.express as px
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.metrics import cross_sectional_ic

import utils.style  # noqa: F401
from case_studies.research import CausalResult, Result, open_study, superseded_members
from case_studies.research.results import PredictionResult
from case_studies.utils.conformal import (
    sizing_conformal_lag,
    walk_forward_conformal_coverage,
)
from utils.modeling import load_configs
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY = "fx_pairs"
N_BUCKETS = 5
# 本 notebook 只读取，不拟合也不登记，因此没有预览模式——它检查的是总体组装结果，而预览总体并非该对象。
# 它仍接收 preview 参数，因为 WORKSPACE 可让运行读取隔离的注册表，而非已发布的注册表。
# Study.open(CASE_STUDY) 会通过仓库中的案例目录解析；只有维护者在工作树中链接了注册表时，该目录才包含注册表，
# 其他位置都读不到任何内容。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="load-the-canonical-population"></a>
#
# ## 加载规范总体
#
# 可供下游选择的行必须使用当前身份模式，包含准确的覆盖率和折指标，并且预测产物可用。因果 DML 则有意排除在外，
# 因为它估计的是处理效应，而非横截面得分。

# %%
case_dir = get_case_study_dir(CASE_STUDY)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
primary_label = setup["labels"]["primary"]
configured_labels = [primary_label, *setup["labels"].get("variants", [])]
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
catalog = study.predictions.table().filter(
    (pl.col("identity_status") == "current")
    & (pl.col("execution_tier") == "canonical")
    & (pl.col("split") == "validation")
)
# `identity_status` 标明某行写入时采用的模式版本。它不能说明该行的生产者目前发布哪一代：模型 notebook 重新拟合后，
# 被取代的那一代仍留在注册表中，且该列仍显示为完整和当前；因此上方筛选会将已退役预测集带入分析。血缘关系
# 才能回答这一问题，`superseded_members` 会读取该关系——`13_backtest` 在冻结基准总体前也会作相同排除，
# 因此这里分析的目录和回测所用目录描述的是同一组模型，而非两组模型。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))

if catalog.is_empty():
    raise RuntimeError("no current canonical validation predictions are registered")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("model analysis requires complete prediction sets")
if catalog.filter(~pl.col("artifact_available")).height:
    raise RuntimeError("model analysis requires every prediction artifact")
if "causal_dml" in set(catalog.get_column("family")):
    raise RuntimeError("causal DML must not enter the predictive catalog")

identity_columns = [
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
]
if catalog.select(identity_columns).n_unique() != catalog.height:
    raise RuntimeError("prediction rows do not retain one complete model identity")

# %% [markdown]
# <a id="compare-the-assembled-population-against-the-configured-menu"></a>
#
# ## 将组装后的总体与已配置菜单比较
#
# 每个 notebook 都会检查它是否生成了所请求的内容。但没有检查请求是否覆盖案例配置的全部内容；一个内部一致、
# 却缺少已配置模型的总体，看起来与完整总体完全相同。此处会直接将组装后的总体与菜单比较。
#
# `deep_learning` 是唯一拆分在多个 notebook 中的模型族——`09_dl_tcn`、`10_dl_nlinear` 和
# `10a_dl_lstm`——因此，若菜单配置了这些 notebook 之外的架构，就没有 notebook 会生成它。此类成员会按名称和原因
# 明确排除，而非悄悄漏过；排除项按每个标签的菜单推导，而非手动列出，因此从未声明该成员的标签不会因此多出虚假的
# 排除记录。目前集合为空：此前唯一未被任何 notebook 拟合的已配置架构是 `lstm_h64`，现由 `10a_dl_lstm`
# 补上。保留推导逻辑，是为了菜单日后再次扩展时能在此指出缺口，而不静默发布不完整总体。

# %% tags=["results"]
SEQUENCE_NOTEBOOK_ARCHITECTURES = {"tcn", "nlinear", "lstm_h64"}
EXCLUSION_REASON = "configured but no scoped fx_pairs notebook runs it; coverage decision open"

configured_members = {
    (label, family, config["config_name"])
    for label in configured_labels
    for family in ("linear", "gbm", "tabular_dl", "deep_learning")
    for config in load_configs(CASE_STUDY, label, family=family)
}
excluded_members = {
    (label, family, config_name)
    for label, family, config_name in configured_members
    if family == "deep_learning" and config_name not in SEQUENCE_NOTEBOOK_ARCHITECTURES
}
expected_members = configured_members - excluded_members
present_members = set(catalog.select("label", "family", "config_name").unique().iter_rows())

if excluded_members:
    print(f"Declared exclusions ({EXCLUSION_REASON}):")
    for member in sorted(excluded_members):
        print(f"  {member[0]} / {member[1]} / {member[2]}")

missing_members = sorted(expected_members - present_members)
unexpected_members = sorted(present_members - expected_members)
if missing_members or unexpected_members:
    raise RuntimeError(
        "the assembled population does not match the configured menu; "
        f"missing {missing_members}, unexpected {unexpected_members}"
    )
if set(catalog.get_column("label")) != set(configured_labels):
    raise RuntimeError("the canonical prediction population does not cover every configured label")

# %% tags=["results"]
population_summary = (
    catalog.group_by("label", "family")
    .agg(
        pl.col("config_name").n_unique().alias("configurations"),
        pl.len().alias("checkpoints"),
        pl.col("complete").all().alias("complete"),
        pl.col("ic_mean").is_not_null().sum().alias("diagnosed_checkpoints"),
    )
    .sort("label", "family")
)
population_summary

# %% [markdown]
# <a id="compare-predictive-diagnostics"></a>
#
# ## 比较预测诊断
#
# 秩相关在每个决策日期跨货币对计算，再沿时间取平均。下方展示的是用于绘图的描述性代表项，不会筛选正式预测总体，
# 也不会为回测选择检查点。

# %% tags=["results"]
diagnosed = catalog.filter(pl.col("ic_mean").is_not_null())
representatives = (
    diagnosed.sort(
        ["label", "family", "ic_mean", "config_name", "checkpoint_value", "prediction_hash"],
        descending=[False, False, True, False, False, False],
        nulls_last=True,
    )
    .group_by("label", "family", maintain_order=True)
    .first()
    .sort("label", "family")
)
representatives.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_t",
    "prediction_hash",
)

# %% tags=["results"]
# 检查点为 `final` 的模型族没有数值型检查点位置，因此在此坐标轴上没有 x 坐标；Plotly 会静默丢弃它们。
# 这里按名称明确排除，并在标题中报告数量。
numbered = diagnosed.filter(pl.col("checkpoint_value").is_not_null())
unnumbered = diagnosed.filter(pl.col("checkpoint_value").is_null())
excluded_families = sorted(set(unnumbered.get_column("family"))) if unnumbered.height else []
figure = px.scatter(
    numbered,
    x="checkpoint_value",
    y="ic_mean",
    color="family",
    facet_row="label",
    hover_data=["config_name", "prediction_hash"],
    title=(
        "Validation rank correlation across numbered model checkpoints"
        + (
            f" (excludes {unnumbered.height} rows from {', '.join(excluded_families)},"
            " whose checkpoint is `final` and has no numeric position)"
            if excluded_families
            else ""
        )
    ),
    labels={"checkpoint_value": "Checkpoint", "ic_mean": "Mean daily rank correlation"},
)
figure.show()

# %% [markdown]
# <a id="load-canonical-prediction-columns"></a>
#
# ## 加载规范预测列
#
# 预测生产者使用 `symbol`、`timestamp`、`fold`、`prediction` 和 `actual`。在每个数据框中加入完整目录身份，
# 可防止两个检查点合并为同一个绘图标签或折计数。

# %%
prediction_frames = []
for row in representatives.iter_rows(named=True):
    result = Result.open(study, row["prediction_hash"])
    if not isinstance(result, PredictionResult):
        raise TypeError(f"{row['prediction_hash']} is not a prediction result")
    frame = result.load()
    required = {"symbol", "timestamp", "fold", "prediction", "actual"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"prediction {result.hash} lacks canonical columns: {sorted(missing)}")
    if frame.select("symbol", "timestamp", "fold").n_unique() != frame.height:
        raise ValueError(f"prediction {result.hash} has duplicate eligible keys")
    prediction_frames.append(
        frame.with_columns(
            pl.lit(row["label"]).alias("label"),
            pl.lit(row["family"]).alias("family"),
            pl.lit(row["config_name"]).alias("config_name"),
            pl.lit(row["checkpoint_value"]).alias("checkpoint_value"),
            pl.lit(row["prediction_hash"]).alias("prediction_hash"),
        )
    )

representative_predictions = pl.concat(prediction_frames, how="diagonal_relaxed")

# %% [markdown]
# <a id="fold-stability"></a>
#
# ## 跨折稳定性
#
# 折标识符是标签，不是日期。表格按验证窗口最早的时间戳排序，并在每一行保留检查点身份。
#
# **跨折差异说明什么**。在五个验证窗口上计算出的平均 IC，可能由两种含义相反的情况产生。若某配置在每个窗口的
# 得分都相似且略为正值，说明它发现了能跨越五种不同市场状态持续存在的关系。若某配置只在一个窗口得分很高，
# 其余窗口得分接近零或为负，也可能获得相同均值；它发现的只是某一个时期的关系。
#
# 第二种情况更常见，也更容易被误认为第一种，因为汇总行完全相同。滚动前推协议正是为了揭示这种情况：每个窗口
# 都依据自身的历史拟合，因此某配置若只在训练数据包含某种特定市场状态时有效，那么当该状态不在训练数据中时，
# 它就会显露出来。
#
# 对货币而言，这一点比其他市场更重要，因为市场状态持续时间较长。外汇套息和动量都可能经历数年有效、再经历
# 数年失效的阶段；从单个十年区间划出的五个验证窗口之间，可能只发生一次状态转换。某配置若在这五折间稳定，
# 它通过的门槛比“稳定”一词听起来要低；若不稳定，则连很低的门槛都没有达到。

# %% tags=["results"]
fold_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash", "fold"
):
    stats = cross_sectional_ic(
        frame.select("symbol", "timestamp", "prediction"),
        frame.select("symbol", "timestamp", "actual"),
        pred_col="prediction",
        ret_col="actual",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    )
    fold_rows.append(
        {
            "label": keys[0],
            "family": keys[1],
            "config_name": keys[2],
            "checkpoint_value": keys[3],
            "prediction_hash": keys[4],
            "fold": keys[5],
            "validation_start": frame.get_column("timestamp").min(),
            "ic_mean": stats["ic_mean"],
            "n_decision_times": stats["n_periods"],
        }
    )
fold_metrics = pl.DataFrame(fold_rows).sort("label", "validation_start", "family")
fold_metrics

# %% tags=["results"]
fold_figure = px.box(
    fold_metrics,
    x="family",
    y="ic_mean",
    color="family",
    facet_row="label",
    points="all",
    title="Validation rank correlation varies across chronological folds",
    labels={"family": "Model family", "ic_mean": "Fold mean rank correlation"},
)
fold_figure.show()

# %% [markdown]
# <a id="prediction-agreement-and-ranking-shape"></a>
#
# ## 预测一致性与排序形状
#
# 模型得分之间的相关性显示不同模型族对货币对的排序是否相似。每个相关矩阵只对应一个标签：针对不同目标拟合的
# 得分并非对同一数量的可比排序，因此 pivot 使用菜单声明的主要标签，而非全部三个标签。收益分组和保形覆盖率不受
# 这一限制，会覆盖所有标签。
#
# **为何要检查不同模型族是否一致**。搜索拟合了线性模型、梯度提升模型和三种序列架构；这样做隐含的前提是它们会
# 从不同角度利用相同数据。本节会检验这一点，而非直接假设成立。
#
# 若得分相关性接近 1，不同模型族就在重复彼此的排序，搜索的广度只是名义上的：独立尝试的有效数量远小于行数。
# 无论哪个模型赢得回测，其领先幅度大多是噪声，也没有可供集成平均掉的差异。若相关性较低或不一致，不同模型族
# 对应持有哪些货币对存在分歧；在它们之间作出选择才是真正的选择，并会对回测产生实际影响。
#
# 这也影响对最终胜者的解读。若从五个几乎相同的配置中选择最佳者，结果近似于随机选择其中一个。下游的 Deflated
# Sharpe 方法正是为了解决尝试数量会抬高最佳结果的问题。该校正会依据试验次数调整；本节让读者看到该计数代表的是
# 多次独立尝试，还是同一次尝试被重复计算五遍。

# %% tags=["results"]
primary = representative_predictions.filter(pl.col("label") == primary_label)
print(f"Score agreement is computed on {primary_label}, the primary label in the menu")
# pivot 索引仅使用规范可用性键。在给定键上，`actual` 对所有模型都是同一个已实现收益，但不同模型族对它的浮点
# 表示并不一致；将其纳入索引会把行拆成互不重叠的组——每个得分列只填充其中一半——于是包括对角线在内的所有相关
# 系数都变成 NaN。
wide = primary.pivot(
    on="prediction_hash",
    index=["symbol", "timestamp", "fold"],
    values="prediction",
)
prediction_columns = [
    column for column in wide.columns if column not in {"symbol", "timestamp", "fold"}
]
if wide.height != primary.height // primary.get_column("prediction_hash").n_unique():
    raise RuntimeError("the agreement pivot did not align every representative on the same keys")
if any(wide.get_column(column).null_count() for column in prediction_columns):
    raise RuntimeError("a representative is missing scores at keys the others cover")
agreement = wide.select(prediction_columns).corr()
agreement

# %% tags=["results"]
bucket_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash", "timestamp"
):
    if frame.height < N_BUCKETS:
        continue
    ranked = frame.sort("prediction").with_columns(
        ((pl.int_range(pl.len()) * N_BUCKETS) // pl.len())
        .clip(upper_bound=N_BUCKETS - 1)
        .alias("bucket")
    )
    for bucket, values in ranked.group_by("bucket"):
        bucket_rows.append(
            {
                "label": keys[0],
                "family": keys[1],
                "config_name": keys[2],
                "checkpoint_value": keys[3],
                "prediction_hash": keys[4],
                "timestamp": keys[5],
                "bucket": bucket[0],
                "actual": values.get_column("actual").mean(),
            }
        )
bucket_summary = (
    pl.DataFrame(bucket_rows)
    .group_by("label", "family", "config_name", "checkpoint_value", "prediction_hash", "bucket")
    .agg(pl.col("actual").mean().alias("mean_realized_return"))
    .sort("label", "family", "bucket")
)
# 三个标签的排序为 1d、21d、5d，因此默认行窗口会完全隐藏中间一个；读者会看到本节正要消除的那种三分之二覆盖。
with pl.Config(tbl_rows=bucket_summary.height):
    display(bucket_summary)

# %% [markdown]
# <a id="coverage-of-the-widths-that-size-positions"></a>
#
# ## 用于仓位配置的区间覆盖率
#
# **保形区间宽度是什么，组合为何需要它**。点预测说明收益可能落在哪里，却不说明对此有多大把握。两个货币对
# 可能具有相同的预测收益，但其周围离散程度完全不同；若组合对二者配置相同仓位，就会在没有作出这一选择的情况
# 下承担不同风险。
#
# Split conformal 不作分布假设即可给出缺失的量。它收集模型未曾拟合的数据残差，并将绝对残差的分位数作为区间
# 宽度：区间宽度反映模型近期预测错误的幅度。这里不假设残差服从高斯分布，也不使用评估窗口估计任何参数。
#
# 下游配置器完全不将其用作区间，而是把区间宽度视为每个货币对的波动率估计，并按其倒数配置仓位。因此，模型
# 近期预测错误较多的货币对会得到更小的仓位。虽然没有决策直接使用覆盖率水平，此处仍要检查覆盖率：只有区间宽度
# 能反映其声称测量的离散程度时，它才是合理的风险代理变量；若区间系统性地覆盖不足，仓位规模就会系统性地过大。
#
# 此处报告的区间宽度就是 `conformal_weighted` 用于配置仓位的宽度：对每个货币对，使用在 `t - h` 时已知的所有
# 残差进行校准，其中 `h` 是以数据步长计的标签预测期；若某货币对自身残差数量不足，则使用合并分位数。若某次
# 决策的绝对残差落在该半宽度内，就视为被覆盖。
#
# 将它视为残差离散程度的诊断，而非保证。Split conformal 的有限样本覆盖率要求校准残差与评估残差可交换，而货币
# 收益具有异方差并依赖市场状态。仓位配置路径不会读取区间或覆盖率水平——区间宽度只是波动率估计的代理变量；
# `n_test` 统计的是区间宽度可用于校准的决策数。

# %% tags=["results"]
conformal_rows = []
for keys, frame in representative_predictions.group_by(
    "label", "family", "config_name", "checkpoint_value", "prediction_hash"
):
    embargo_steps = sizing_conformal_lag("fx_pairs", keys[0])
    for row in walk_forward_conformal_coverage(frame, embargo_steps=embargo_steps):
        conformal_rows.append(
            {
                "label": keys[0],
                "family": keys[1],
                "config_name": keys[2],
                "checkpoint_value": keys[3],
                "prediction_hash": keys[4],
                **row,
            }
        )
conformal = pl.DataFrame(conformal_rows).sort("label", "nominal_level", "family")
with pl.Config(tbl_rows=conformal.height, tbl_cols=conformal.width, tbl_width_chars=200):
    display(conformal)

# %% [markdown]
# <a id="causal-evidence-remains-separate"></a>
#
# ## 因果证据仍单独保留
#
# 因果结果回答：在调整已声明的混杂变量后，已配置的动量处理变量是否具有估计效应。它不计入预测模型族覆盖率，也
# 不进入模型或回测总体。`11_causal_dml` 会为菜单声明的每个标签登记一项估计，因此此处若只列出一个标签，就会
# 漏报其余结果。

# %% tags=["results"]
causal_rows = []
for label in configured_labels:
    causal = CausalResult.one(study, label=label)
    causal_rows.append({"label": label, "causal_hash": causal.hash, **causal.metrics})
causal_summary = (
    pl.DataFrame(causal_rows)
    .select(
        "label",
        "causal_hash",
        "n_obs",
        "dml_effect",
        "dml_se_hac",
        "p_value_hac",
        "naive_effect",
        "confounding_bias_pct",
        "refutation_p",
    )
    .sort("label")
)
causal_summary

# %% [markdown]
# <a id="handoff-to-the-equal-weight-backtest"></a>
#
# ## 交由等权回测
#
# 每个完整目录行（包括每个检查点）都会交给 `13_backtest`。回测直接接收这些行，并为每行记录一个结果。本 notebook
# 的描述性代表项、任何 IC 或因果统计量都不会改变该总体。

# %%
handoff = catalog.select([*identity_columns, "cv_identity", "complete"]).sort(
    "label", "family", "config_name", "checkpoint_value"
)
handoff

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 模型身份包含标签、模型族、配置、检查点和验证方案。
# - 日度秩相关、跨折稳定性、分组形状和保形覆盖率都是诊断指标。
# - 等权验证回测会接收完整预测总体。
# - 因果估计保留为单独一种证据。
