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
# <a id="sp-500-options-holdout-predictions"></a>
#
# # 标普 500 期权：留出期预测
#
# **第 20 章——样本外评估**
#
# 到目前为止，本案例研究中的所有数值都在验证折上度量，所有选择也都是根据这些结果作出的：选哪个模型家族、哪个配置、每周卖出多少跨式组合、如何设定头寸规模，以及期权价差和对冲成本如何计价。通过这种方式选出的结果，不能再作为选择合理的证据——排序和证据来自同一项度量。
#
# 留出期是唯一未用于任何选择的窗口。本 notebook 使用该窗口开始前可用的历史数据，重新拟合所选配置，并生成该窗口上的预测。[`17_holdout_backtest`](17_holdout_backtest.ipynb) 会使用本案例研究最终确定的集中度、配置器和成本假设，将预测转为卖出跨式组合头寸及收益序列；[`18_strategy_analysis`](18_strategy_analysis.ipynb) 会读取这两项结果。
#
# **本 notebook 特别谨慎处理的事项**
#
# 留出期预测并非将验证模型用于更晚的窗口评分。第 2 节会再次拟合，训练区间在留出期开始前结束；新的训练身份可明确证明确实进行了重拟合，而非仅作口头声明：身份涵盖 CV 区间，因此如果运行返回验证阶段的训练哈希，就意味着没有发生重拟合。第 3 节会执行检查，不满足时就报错。
#
# 此处标签导致训练区间与留出期之间的间隔异常长。`ret_to_expiry` 在合约到期时结算，而非决策日后固定交易时段数，因此 `setup.yaml` 中以 `labels.buffer` 声明的缓冲期是完整期权周期，而非形式要求。
#
# **前置条件：** [`15_costs`](15_costs.ipynb)，这是最后一个执行选择的阶段。
#
# **范围：** 一次训练运行和一组预测。不做回测、不生成跨式组合头寸、不作选择、不作比较——这些工作分别由第 17 和第 18 节完成。

# %%
"""标普 500 期权：留出期预测。"""

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.registry.maintenance import delete_prediction_generation
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 替换该窗口中已存在的留出期评估，而非再添加一条。默认关闭，因为方法原则应是：每个配置只在留出期上评估一次；只有坚持这一点，数值才具有其声称的含义。它被设为可配置参数而非绝对禁止，是因为留出期评估有时需要重新推导——上游输入一旦修正，所有训练身份都会改变，基于旧数据结构得到的评估就属于本案例研究已不再选择的配置。若完全禁止替换，上游修正就无法传递到流程终点。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    """删除一组留出期预测及所有关联登记内容。

    只有在 ``REPLACE_HOLDOUT`` 表示某一代结果将被替换时才会调用。相关行会被删除，而非仅作标记，因为仍可读取的已被替代留出期评估仍是可供引用的数值；替换它就是为了不让它继续作为结果存在。

    级联删除逻辑位于 `case_studies/utils/registry/maintenance.py`，并根据 schema 推导子表。过去手动列出子表的版本漏掉了 `cohort_metrics.leader_hash`；启用外键后，这会中止删除，而非留下孤立行。
    """
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出期运行哪个配置
#
# 留出期运行的是本案例研究报告的配置，并通过 `resolve_solvent_carrier` 解析，与 [`15_costs`](15_costs.ipynb) 定价时使用的方法相同。此处刻意重新解析，而非从前一 notebook 传入结果：两个 notebook 必须通过各自构造保证一致；一个 notebook 写入、另一个读取的哈希，只有在扫描尚未重建时才会一致。
#
# 留出期的任何信息都不参与此项选择。所选配置是跨阶段验证排名第一的配置，并在本 notebook 运行前已经确定。
#
# **该配置的验证 Sharpe 为负。** 这是本案例研究的结果，不是更换配置的理由：基于如此弱的信号卖出跨式组合，收益不足以支付期权价差和对冲成本；此处使用留出期，是为了检验这一判断在一个未用于任何选择的窗口中是否仍成立。根据正负号挑选配置，正是留出期旨在约束的选择行为。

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
# 检查点属于配置身份的一部分。若模型家族按声明的计划为每个检查点发布预测集，所选配置的预测集会指明其中一个检查点；重拟合时若不包含该检查点，得到的会是训练结束时的模型，而非排名所依据的模型。若模型家族没有检查点维度——本案例研究所选配置正是如此——则两个列都存储 NULL，并原样保留该 NULL。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及获准使用它的模型
#
# 留出窗口不是在此处选择的，而是由本案例研究的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 两项定义，在 `setup.yaml` 中设置，并通过折边界推导和回测切片共同使用的 `canonical_window` 解析，因此三者不会出现分歧。
#
# 训练区间包括该窗口之前的所有可用数据，并由标签缓冲期限定上界。**对于本案例研究，缓冲期发挥着实质作用。** `ret_to_expiry` 在到期日实现，而非决策日后的固定期限，因此日期为 `t` 的行记录的是直到合约到期后才可知的结果；若训练集延伸至留出窗口开始日，拟合时就会使用在留出期内才结算的标签。因此缓冲期必须覆盖一个完整期权周期，边界推导不允许使用默认值：此处零间隔会造成数据泄漏。
#
# 配置中的其他内容都会原样保留；无法直接沿用的字段——资格清单，以及该模型家族根据某折自身训练行解析的参数——会针对留出折重新计算。若将它们沿用下来，拟合的仍是与验证折关联的模型，却被称作重新训练。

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

# 缓冲期以验证折为参照，且最后一个验证折在留出期开始前结束。将二者都打印出来，读者就能自行核对间隔，而非只依赖推导过程的说明。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上述规格构造请求。它的名称来自本案例研究未采用的锁定式留出流程；该函数接收的是训练规格和检查点，而非锁。此处使用它，是因为它会拒绝任何与传入规格不完全一致的请求——在拟合前检查训练身份、检查点计划、特征沿袭和运行时参数。
#
# 下方训练身份是新的，而且必须是新的：它覆盖 CV 区间，而留出折并非验证折之一。若运行返回验证阶段的训练哈希，就表示没有重新拟合，因此必须检查，而不能仅作假设。 **这并非假设情况。** 曾有驱动程序重新拟合模型后，却仍以最初的身份登记结果，导致两个留出期预测集以验证训练身份登记到本案例研究下；它们的划分标记为 `holdout`，模型却是在窗口内部结束的折上拟合的。这些条目已被移除；下方检查可防止再次引入这种情况。
#
# **每次留出窗口运行只针对一个配置。** 下方检查针对所选配置，而非 notebook 本身，并有三种结果。若所选配置未改变，这是一次幂等重放：推导过程确定性执行，训练身份覆盖该过程，因此会得到相同身份，直接从注册表读取拟合结果；这就是原样重跑 notebook 不需再次拟合且安全的原因。若所选配置改变，运行会停止并列出两个配置。若设置了 `REPLACE_HOLDOUT`，则会替换早先一代，而不是与之并列，从而确保注册表不会为同一窗口保留两次重拟合。
#
# 替换操作无法撤销已经看过早前结果这一事实；这一点值得理解，而非靠规则强制处理。留出期数值之所以是样本外结果，是因为没有人在看到它之后再选择模型。若在同一窗口评估第二个配置，那么第二个数值就不再是样本外结果，无论注册表如何组织：第一次结果可能已影响后续选择。删除行只能删除证据，不能消除认知。
#
# 因此，该开关的正当用途很有限：上游输入发生修正，所有训练身份随之改变，而要替换的评估属于本案例研究已不再选择的配置。这属于维护，必须允许进行，否则修正无法传递到流程末端。若仅因第一次留出结果不理想就使用该开关，就会使样本外声明失实；没有任何参数默认值能区分这两种情况，这需要研究者自行判断并承担责任。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 若某行对应的训练运行没有记录 CV 切分，就无法判断其是否合规；据此删除会丢弃一个尚无证据表明错误的结果。因此，此处会停止运行。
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
# 训练行声明非留出 CV 时，不能报告为留出重拟合，也不能自动删除。`generate_holdout` 可能以验证训练身份登记真实留出重拟合，因此记录有两种解释。此前 `row["refitted"]` 过滤会让这些行绕过拒绝及后续检查。
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
if retire.not_out_of_sample and not REPLACE_HOLDOUT:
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
        "the registry cannot tell those apart. Establish which, then set REPLACE_HOLDOUT="
        "True to remove it, or leave it and resolve the identity instead."
    )
for row in retire.not_out_of_sample:
    print(
        f"REMOVING {row['prediction_hash']} ({row['config_name']}, training "
        f"{row['training_hash']}): its training run declares a non-holdout CV, so it is not "
        "reportable as a holdout evaluation under the identity it carries"
    )
    _delete_holdout_generation(CASE_DIR, row["prediction_hash"])
superseded = list(retire.superseded)
if superseded and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a refit of a different configuration: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in superseded
        )
        + f". This run would evaluate {carrier['config_name']} (training "
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the "
        "same window, which is a second configuration measured on a period this case study "
        "reports as unseen. Set REPLACE_HOLDOUT=True to replace the earlier generation - "
        "correct when an upstream fix moved every training identity and the evaluation being "
        "replaced belongs to a configuration no longer selected - or leave the selection "
        "where it was."
    )
for row in superseded:
    print(f"REPLACING holdout generation {row['prediction_hash']} ({row['config_name']})")
    _delete_holdout_generation(CASE_DIR, row["prediction_hash"])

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
# 预测集的覆盖范围从注册表中回读，而非从请求中读取。二者只有在拟合结果按声明完整发布时才一致。此处的统计单位是某日期上的合约，而非某日期上的标的：同一标的可同时对应许多行权价和到期日，因此行数远大于交易时段数，股票代码数则表示标的数量，而非可交易工具数量。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  sessions={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} underlyings"
)

# %% [markdown]
# 注册表中每组留出期预测，以及其背后模型是否针对留出窗口重新拟合。所有结果都会列出，不会悄悄偏好其中一个，因为注册表不可变，读者之后查看时会看到其中全部内容。无论数值如何，标记为 VALIDATION-FITTED 的行都不是样本外结果。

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
# ## 本 notebook 建立了什么，又没有建立什么
#
# 本 notebook 只建立了一件事：所选配置基于在留出窗口开始前至少一个完整期权周期截止的数据重新拟合，并生成覆盖留出窗口的预测集。这是样本外声明的前提，而非声明本身。此处没有判断预测是否有效——它们尚未评分、转换为跨式组合，也未实际交易。
#
# 严格来说，它并没有让留出期变成全新的检验。配置是经过验证折上的选择才进入本 notebook 的，而且每个进入本阶段的配置都会各自在此窗口上评估一次。它所消除的是一种具体的循环：用验证期拟合的模型在本应用于评判它的时期上评分——对于本案例研究，这并非抽象风险，而是已经发生过一次。
#
# 原样重跑本 notebook 不需重新拟合：相同配置会推导出相同训练身份，并从注册表读取拟合结果。评估不同配置则不然，因此会在此被拒绝。若后续发现所选配置有误，应通过注册表生命周期记录再次评估；不能靠删除行直到注册表认可为止。
#
# **下一步：** [`17_holdout_backtest`](17_holdout_backtest.ipynb)。
