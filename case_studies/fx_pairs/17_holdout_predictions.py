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
# <a id="holdout-predictions---fx-pairs"></a>
#
# # 留出集预测：外汇货币对
#
# 本 notebook 会在留出区间内重新拟合验证集选出的配置，并登记其预测结果。它只写入预测，其他内容均不写入：
# 回测由 `18_holdout_backtest` 执行，结果价值则由 `19_strategy_analysis` 评估。
#
# 选择既不是参数，也不会在此处作出。`resolve_solvent_carrier` 会从基线、配置和风险覆盖阶段已登记的验证回测中，
# 选出未破产运行中 Sharpe 最高者；因此本 notebook 不可能选择验证阶段未排在首位的配置。
#
# 留出集不是一次性事务，此处也不会预先登记它。这里没有锁、封存或门禁：唯一规则是用留出窗口之前的全部数据重新
# 拟合选中的配置，生成预测，再对同一配置的预测进行回测。因此重跑是正常操作。读者若运行 500 次并引用最高数值，
# 就会得到无法解读的结果；这是运行者行为造成的问题，而非软件能够阻止的事情。早期设计曾试图阻止这种情况，却
# 带来了无法修正的问题：若在修复 bug 后发现留出结果错误，也无法重新计算，因为锁定机制会将唯一不能修订的产物
# 固定下来。
#
# **学习目标**
#
# - 根据面板观测网格而非日历推导留出区间。
# - 根据不可变的验证规格重建一个训练身份。
# - 登记留出预测，同时不让它们影响选择。
#
# **书中参考**：第 16–20 章
#
# **前置条件**：`16_costs`。选中配置从已登记的验证回测中解析，因此所有负责登记回测的阶段都必须先运行。

# %%
"""在留出区间内重新拟合验证集选出的外汇配置。"""

import polars as pl

from case_studies.research import open_study
from case_studies.research.comparison import CandidateSet
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import (
    reconstruct_locked_model_request,
    validate_locked_model_run,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-selection-and-the-holdout-interval-it-determines"></a>
#
# ## 解析所选配置及其对应的留出区间
#
# 作出选择时所用的标签决定留出区间沿哪个观测网格倒推，因此需从所选血缘中读取，而不能自行假定。外汇案例的三个
# 标签恰好共用一个日频网格，这正是容易让错误假设未经检查就通过的情况。
#
# 训练窗口会在留出集开始前整整一个标签缓冲区处结束，缓冲区按观测数量计算，因此最后一个训练标签的结果不会在留出
# 集内才确定。这里使用本案例配置的最大缓冲区，而非主要标签的缓冲区：21 日前向收益会在标签所标记的交易周期之后
# 三周才确定；若仅使用 1 日缓冲区，训练窗口就仍能触及留出集内三周的结果。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# 所选配置是基线、仓位配置和风险覆盖阶段中 Sharpe 最高的已登记验证回测，并且仅考虑保持偿付能力的运行。配置会从
# 注册表解析，而非在此指定，因此本 notebook 不能选择验证阶段未排在首位的配置。`15_risk_management` 已冻结
# 留出集可从中选择的集合，并将该集合传入解析过程，而不是事后检查解析结果。二者是不同的检查：若候选集中有保形
# 方法，resolver 会在所有候选共有的时间戳上重新排名；因此，即使某行从未获准进入，仍可能决定该交集有多大，进而
# 改变获准候选中的胜者。FX 有 194 个保形回测，因此这里确实会经过这一分支，并非假设情形。事后检查成员资格时，
# 非法行可能已经改变了答案，但检查仍会通过。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(holdout_candidates.members))
print(
    f"Frozen candidate set {holdout_candidates.hash}: "
    f"{len(holdout_candidates.members)} members, "
    f"raw-Sharpe pick {holdout_candidates.best_validation_sharpe().hash}"
)

validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]

# 所选配置拟合所用的标签决定留出区间应沿哪个观测网格倒推，因此要从所选配置读取，而非自行假定。
# FX 的三个标签共用同一个日频网格；恰恰是这种巧合可能让此处的假设未经检查就通过。
observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{carrier['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
validation_spec = study.results.open(carrier["training_hash"]).spec()
holdout_spec = build_holdout_training_spec(
    study,
    validation_spec,
    timeline=observation_timeline,
    case_study=CASE_STUDY_ID,
)
holdout_fold = holdout_spec["computation"]["cv"]["folds"][0]

pl.DataFrame(
    {
        "field": [
            "selected backtest",
            "selected stage",
            "validation Sharpe",
            "family",
            "configuration",
            "label",
            "checkpoint",
            "validation training",
            "validation prediction",
            "holdout train window",
            "holdout evaluation window",
        ],
        "value": [
            carrier["val_backtest_hash"],
            str(carrier["val_stage"]),
            f"{carrier['val_sharpe']:.4f}",
            str(carrier["family"]),
            str(carrier["config_name"]),
            str(carrier["label"]),
            f"{CHECKPOINT_KIND}={CHECKPOINT_VALUE}",
            str(carrier["training_hash"]),
            validation_prediction.hash,
            f"{holdout_fold['train_start']} to {holdout_fold['train_end']}",
            f"{holdout_fold['val_start']} to {holdout_fold['val_end']}",
        ],
    }
)

# %% [markdown]
# <a id="refit-the-selected-configuration-on-the-holdout-fold"></a>
#
# ## 在留出折上重新拟合所选配置
#
# 请求根据不可变的验证规格重建，只重新设定折结构，因此留出模型与验证模型唯一的区别是拟合数据不同。它只发布所选
# 检查点：若留出重拟合发布整个检查点计划，就会让下一个 notebook 拥有选择空间；在留出检查点之间选择只是换一种
# 说法在留出集上进行选择。
#
# 后续有一项内容无法从规格本身得知，因此需要单独检查：这是否确实是一次重新拟合。若留出训练身份与验证身份相同，
# 就表示折结构的重新设定没有改变任何内容；模型实际上仍是在验证集上拟合，然后向前预测较晚窗口，而非训练到该
# 留出区间之前。

# %% tags=["results"]
request = reconstruct_locked_model_request(
    study,
    holdout_spec,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
if model_run.training.hash == carrier["training_hash"]:
    raise RuntimeError(
        f"the holdout refit produced the validation training identity "
        f"{carrier['training_hash']}, so it did not refit"
    )
if len(model_run.predictions) != 1:
    raise RuntimeError(
        f"the holdout refit published {len(model_run.predictions)} prediction sets; "
        "only the selected checkpoint may be published"
    )
prediction = model_run.predictions[0]

record = prediction.registry_record()
if record["split"] != "holdout":
    raise RuntimeError(f"the holdout refit published a {record['split']!r} prediction")
if record["checkpoint_kind"] != CHECKPOINT_KIND or record["checkpoint_value"] != CHECKPOINT_VALUE:
    raise RuntimeError(
        f"the holdout prediction is at checkpoint {record['checkpoint_kind']}="
        f"{record['checkpoint_value']}, not the carrier's {CHECKPOINT_KIND}={CHECKPOINT_VALUE}"
    )
if not prediction.complete:
    raise RuntimeError("the holdout prediction is incomplete")

# 完整性检查验证已发布的预测产物，不验证持久化的拟合状态是否能复现它。若缓存运行缺少模型状态或状态不一致，上方
# 检查仍会通过，只有后续有人再次使用该模型时才会失败。该模型族自身的验证器会读取拟合状态并返回摘要；这是规格
# 本身无法说明、但本次运行需要验证的一项内容。
fitted_state_digest = validate_locked_model_run(request, model_run)

print(f"Holdout training run:   {model_run.training.hash}")
print(f"Fitted-state digest:    {fitted_state_digest}")
print(f"Holdout prediction set: {prediction.hash}")

# %% [markdown]
# <a id="what-the-holdout-refit-covers"></a>
#
# ## 留出重拟合覆盖范围
#
# 覆盖范围会直接打印，而非假定：若留出预测集静默覆盖了比折声明更短的窗口，下游所有数值衡量的区间就会与本
# notebook 声称的区间不同。

# %% tags=["results"]
frame = prediction.load()
coverage = pl.DataFrame(
    {
        "field": ["prediction", "rows", "symbols", "sessions", "first session", "last session"],
        "value": [
            prediction.hash,
            str(frame.height),
            str(frame.get_column("symbol").n_unique()),
            str(frame.get_column("timestamp").n_unique()),
            str(frame.get_column("timestamp").min()),
            str(frame.get_column("timestamp").max()),
        ],
    }
)
coverage

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 此处重新拟合的配置是在上游依据验证数据、从不可变集合中选出的。
# - 留出训练窗口会在留出集之前留出完整的标签缓冲区，按观测而非日历日计数。
# - 只发布选中的检查点，因此下游无需再从留出结果中作选择。
