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
# <a id="etfs-holdout-predictions"></a>
#
# # ETF：留出集预测
#
# **第 20 章——样本外评估**
#
# 到目前为止，本案例研究中的每个数值都在验证折上测量，且每项选择都是查看验证折后作出的：选择哪个模型系列、哪个配置、持有多少只基金、如何分配仓位、叠加哪种风险控制、
# 计入多少成本。以这种方式选出的结果，不能同时作为该选择合理的证据——排名依据和证据本身会是同一次测量。
#
# 留出集是从未用于选择的窗口。本 notebook 会使用该窗口开始前可用的历史数据重新拟合所选配置，并生成该窗口上的预测。
# [`19_holdout_backtest`](19_holdout_backtest.ipynb) 会采用本案例研究最终确定的仓位规模和风险覆盖规则，将这些预测转化为收益序列；
# [`20_strategy_analysis`](20_strategy_analysis.ipynb) 会读回两者。
#
# **本 notebook 特别谨慎处理的内容**
#
# 留出集预测不是将验证集模型拿到更晚的窗口上评分。第 2 节会在留出窗口开始前结束的训练区间上重新拟合；新的训练身份能让重新拟合变得可验证，而非仅凭声明：
# 身份包含交叉验证区间，因此如果运行返回了验证集训练哈希，就意味着并未重新拟合。第 3 节包含这一检查，若不符合就会报错。
#
# **前置条件：**[`17_costs`](17_costs.ipynb)，这是最后一个执行选择的阶段。
#
# **范围：**一次训练运行和一个预测集。不回测、不选择、不比较——这些工作属于第 19 和 20 章。

# %%
"""ETF：留出集预测。"""

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集使用哪个配置
#
# 留出集会使用本案例研究报告的配置，并通过与 [`17_costs`](17_costs.ipynb) 定价阶段相同的 `resolve_solvent_carrier` 进行解析。这里重新解析而非沿用传入值，
# 是有意安排的：两个 notebook 必须通过相同流程得出一致结果；若在一个 notebook 中写入哈希、再在另一个 notebook 中读取，只有在搜索未重新生成前才能保证一致。
#
# 留出集的任何信息都不参与这一选择。所选配置是跨阶段验证集排名第一的结果——本案例研究中这是风险覆盖运行，而非资产配置阶段的领先项——并且在本 notebook 运行前已经确定。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
print(
    f"Selected configuration: {carrier['val_backtest_hash']}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"label={carrier['label']}"
)
print(
    f"  validation Sharpe {carrier['val_sharpe']:.3f}, max drawdown {carrier['max_drawdown']:.3f}"
)
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点是配置的一部分。如果某个模型系列按声明的训练安排为每个检查点发布预测集，那么所选配置的预测集会标明其中哪一个检查点；重新拟合时若不保留它，
# 就会得到训练结束时的模型，而非当初排名的那个模型。若某个模型系列没有检查点这一维度，两列都会保存 NULL，并原样沿用。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及允许读取该窗口的模型
#
# 留出窗口不是在此处选择的。它来自本案例研究自身 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`，并通过与各折推导和回测切片相同的
# `canonical_window` 读取，因此三者不会发生分歧。
#
# 训练区间包括该窗口之前的所有可用数据，并在末尾留出一段标签缓冲期。**在本案例研究中，缓冲期确实发挥作用。**标签是 21 日远期收益，因此日期为 `t` 的行，其结果要到
# `t + 21` 个交易日后才可知；若训练集截止到留出窗口开始日，就会使用收益在留出窗口内才结束的标签进行拟合。因此，这里需要留出完整一个标签期限，而非形式上的间隔；
# 推导过程不会为其提供默认值，因为间隔为零会造成数据泄漏。
#
# 配置的其他内容都会原样沿用；无法沿用的字段——资格清单，以及该模型系列需要根据各折训练行解析的参数——会针对留出折重新计算。若继续沿用旧值，得到的模型仍会以验证折为身份依据，
# 却被称为重新训练。

# %%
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

fold = holdout_spec["computation"]["cv"]["folds"][0]
print(f"Holdout fold {fold['fold']}")
print(f"  trains  {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲期以验证折为参照，而最后一折在留出集开始之前结束。将两者都打印出来，读者便可自行检查间隔，而不必只听从推导过程的说明。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上方规格构造请求。它的名称源于一种本案例研究未使用的锁定式留出流程；此处传入的是训练规格和检查点，而非锁。使用该函数是因为它会拒绝
# 与输入规格不完全一致的请求——在拟合前会检查训练身份、检查点安排、特征沿革和运行时参数。
#
# 下方的训练身份是新的，而且必须如此：它覆盖交叉验证区间，而留出折并非验证折之一。如果运行返回了验证集训练哈希，就意味着并未重新拟合；因此这里会检查这一点，
# 而非仅凭假设。
#
# **一个留出窗口只承载一个配置，本 notebook 无法绕过这一点。**下方检查针对的是所选配置，而非 notebook 本身，并且只有两种结果。如果所选配置未改变，则这次运行是幂等重放：
# 推导结果确定，训练身份也覆盖该推导，因此会返回相同身份，并从登记表读取已拟合结果；这就是重跑 notebook 不产生额外成本且安全的原因。如果所选配置发生变化，则会拒绝运行，
# 并列出两个配置名称后停止。
#
# 这里会直接拒绝，而不提供替换开关，原因是所谓替换并不是真正替换。删除早期代次的行，并不能撤销已经看过其结果这一事实：生成新配置的选择可能受到旧留出值的影响，
# 而删除操作无法消除这种影响。如果提供开关，本案例研究就能再次查看该窗口，同时登记表却只显示一次查看；这会直接使样本外声明失实，而不仅仅是证据较弱。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 如果某行对应的训练运行没有记录 CV 拆分，就无法判断它属于哪种情况；据此删除会丢弃一项尚无证据表明错误的结果。因此这里会中止运行。
if retire.unattributable:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs record no CV split, "
        "so whether they were refitted for the holdout cannot be established: "
        + ", ".join(
            f"{row['prediction_hash']} (training {row['training_hash']})"
            for row in retire.unattributable
        )
        + ". Establish what produced them before registering another evaluation on the same "
        "window; this notebook will not delete a row it cannot show is not a holdout result."
    )
# 如果训练运行声明了非留出集 CV 拆分，该行就不能作为留出集结果报告；但也不能在无人检查时直接删除：`generate_holdout` 会在留出折上重新拟合，然后以 VALIDATION 训练身份登记预测，
# 因此这条记录既可能是验证集拟合的模型被发布到留出窗口上，也可能是真正重新拟合后却登记在错误身份下的结果。此前没有任何流程负责处理这种情况——此处曾使用
# `row["refitted"]` 进行筛选，恰好让这些行不进入拒绝检查，也不进入之后的任何流程。
if retire.not_out_of_sample:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs declare a CV split "
        "other than the holdout: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in retire.not_out_of_sample
        )
        + ". Each is either a validation-fitted model published over the window, which is "
        "not an out-of-sample result, or a refit registered under its validation training "
        "identity, which the retired `20_strategy_synthesis/holdout.py::generate_holdout` "
        "wrote until it was deleted on 2026-09-12 - and "
        "the registry cannot tell those apart. This notebook has no way past that: "
        "establish which it is and resolve it through the registry's own lifecycle, which "
        "records that the row was retired."
    )
superseded = list(retire.superseded)
if superseded:
    raise RuntimeError(
        "the holdout window already carries a refit of a different configuration: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in superseded
        )
        + f". This run would evaluate {carrier['config_name']} (training "
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the "
        "same window, which would be a second configuration measured on a period this case "
        "study reports as unseen. This notebook has no way past that: deleting the earlier "
        "generation would not undo having observed it, and the selection bias it introduces "
        "is not removed by removing the rows. Either leave the selection where it was, or "
        "retire the earlier evaluation through the registry's own lifecycle, which records "
        "that a second look was taken."
    )

# %% tags=["results"]
request = reconstruct_locked_model_request(
    study,
    holdout_spec,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
holdout_prediction = model_run.predictions[0]

if model_run.training.hash == carrier["training_hash"]:
    raise RuntimeError(
        "the holdout refit produced the validation training identity "
        f"{carrier['training_hash']}, which means it did not refit"
    )
print(f"Holdout training run:  {model_run.training.hash}")
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从登记表而非请求中读回预测集的覆盖范围。拟合按声明发布时二者才会一致；读者会用这些计数核验窗口：这是一个日频面板，因此日期数是窗口中的交易时段数，行数是各时段
# 符合资格的基金数量之和。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  sessions={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} funds"
)

# %% [markdown]
# 列出登记表中的每个留出集预测集，以及其背后的模型是否针对该窗口重新拟合。由于登记表不可变，后续读者会看到其中实际存在的所有记录，因此这里逐一列出，而非静默地只偏好某一项。
# 无论数值如何，标记为 VALIDATION-FITTED 的行都不是样本外结果。

# %% tags=["results"]
for row in registered_holdout_generations(CASE_DIR):
    note = (
        "refitted for the holdout" if row["refitted"] else "VALIDATION-FITTED - not out of sample"
    )
    print(
        f"  {row['prediction_hash']}  training={row['training_hash']}  {row['config_name']}  {note}"
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本 notebook 能确立什么、不能确立什么
#
# 它只确立一件事：使用本案例研究选出的配置，在留出窗口开始前一个完整标签期限结束的数据上拟合，并生成覆盖该窗口的预测集。这是样本外声明的前提，而非声明本身。
# 本 notebook 不说明预测是否有效——这些预测尚未评分、配置仓位或交易。
#
# 严格来说，这并未让留出集成为全新测试。配置是在验证折上完成选择后才进入本 notebook，而且对进入此处的每个配置都会使用这一窗口一次。它所消除的是一种具体的循环性：
# 用验证集拟合的模型去评估本应检验该模型的时间段。
#
# 重跑本 notebook 不产生额外成本：相同配置会重新推导出相同训练身份，并从登记表读取已有拟合。评估**不同配置**则不同，本 notebook 会拒绝这种操作。如果之后发现选择有误，
# 应通过登记表的生命周期机制处理，以记录曾进行第二次查看，而不是删除行，直到登记表看起来一致为止。
#
# **下一步：**[`19_holdout_backtest`](19_holdout_backtest.ipynb)。
