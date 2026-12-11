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
# <a id="us-firm-characteristics-holdout-predictions"></a>
#
# # 美国公司特征：留出集预测
#
# **第 20 章——样本外评估**
#
# 到目前为止，本案例中的所有数值都基于验证折计算，所有选择也都依据这些结果作出：选择哪个模型家族、哪个配置、持有多少只股票、如何确定仓位规模。通过这种方式选出的结果，不能同时作为选择合理的证据——排序与证据来自同一次测量。
#
# 留出窗口是未参与任何选择的时间段。本笔记本使用该窗口开始前可用的历史数据拟合已选配置，并生成窗口内的预测。[`16_holdout_backtest`](16_holdout_backtest.ipynb) 会按照本案例确定的仓位规模，将预测转化为收益序列；[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会读回这两项结果。
#
# **本笔记本特别注意的事项**
#
# 留出集预测不能是将验证集模型放到更晚的窗口上评分。这正是本案例此前犯过的错误：注册表中的留出集预测与验证运行具有相同的训练身份，因此评分对象的参数是在查看其评估所依据的验证折后选出的。第 2 节会重新拟合模型；新的训练身份能证明发生了重新拟合，而非仅仅声称如此。
#
# **前置条件：**[`14_costs`](14_costs.ipynb) 已确定留出集运行所用的配置。
#
# **范围：**一次训练运行和一组预测。不进行回测、筛选或比较——这些内容分别在第 16 和第 17 章完成。

# %%
"""美国公司特征：留出集预测。"""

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
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行取代为不同配置生成的留出集结果。默认关闭；见第 3 节。
#
# 该标志之所以存在，是因为留出集并非只能使用一次；这是明确的规则，而非疏忽。禁止查看留出集的规则，禁止的是根据留出集进行**筛选**：此处评估的配置依据验证集回测 Sharpe 选出，留出集数值不会反馈到该选择中。该规则并未限制可以计算评估多少次；若结果有误，应删除并重跑，而不是因为已看过就保留。将这条规则误读为物理限制，导致此前在该窗口周围设置了一层锁；现在正在移除它。此处的保护针对更具体且真实的问题：避免同时存在两个可读取的版本，这样下游无需在二者之间选择，也不能挑选自己偏好的数值引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    """删除一组留出集预测及所有关联登记记录。

    直接删除记录，而非只做标记，因为仍可读取的留出评估仍是可被引用的数值；删除的目的正是使其不再可供引用。

    级联删除逻辑位于 `case_studies/utils/registry/maintenance.py`，并根据 schema 推导子表。此处替换的旧版本曾手工列出子表，而且遗漏了 `cohort_metrics.leader_hash`；启用外键后，删除会中止而非留下孤立行。因此，只要注册表中有 cohort，该函数就会报错而没有删除，所针对的版本也会继续保留。
    """
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集运行使用哪个配置
#
# 留出集使用本案例最终报告的配置，并通过 `resolve_solvent_carrier` 解析；[`14_costs`](14_costs.ipynb) 使用的也是这一解析器。此处重新解析，而不将配置从前一个笔记本传过来，是有意为之：两个笔记本必须通过设计保证选择一致；一个笔记本记下、另一个笔记本读取的哈希，只有在扫描未重新构建时才会一致。
#
# 留出集中的任何信息都不会参与此项选择。选中的配置是在验证集上排名第 1 的配置，并且在本笔记本运行前就已确定。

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
# 检查点是配置的一部分。该家族会按声明的计划为每次提升迭代发布一个预测集，而选中配置的预测集明确指定了其中一个检查点；若重新拟合时不带入该检查点，得到的就会是训练结束时的模型，而非排名时用的模型。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 窗口，以及允许查看该窗口的模型
#
# 留出窗口不是在此处选择的。它由本案例自己的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 定义，声明位于 `setup.yaml`；窗口使用与折推导、回测切片相同的 `canonical_window` 读取，因此三者不会不一致。
#
# 训练区间包含该窗口开始前可用的全部数据，并以标签缓冲期作为上界。缓冲期用于确保最后一个训练标签的结果不会落入留出窗口：本案例按收益实现月份给数据行标记时间，因此在 12 月末观测到的月度标签已经实现；缓冲期只需一个观测，而不是覆盖整个预测期。若时间间隔为零，就会发生泄漏，并非保守选择，因此推导逻辑拒绝默认采用零间隔。
#
# 配置中的其他内容均保持不变；不能沿用的字段——资格清单，以及该家族根据每折训练行解析的参数——会针对留出折重新计算。若沿用这些字段，就会拟合一个仍以验证折为依据的模型，却称其为重新训练。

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

# 缓冲期依据验证折确定，而且最后一折必须在留出窗口开始前结束。将二者都打印出来，读者就可以自行核对时间间隔，而不必只相信推导结果。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 会根据上方规格构建请求。它的名称来自本案例已不再使用的锁定留出路径；该函数接收训练规格和检查点，而非锁。此处使用它，是因为它会拒绝与传入规格不完全相同的请求——拟合开始前会检查训练身份、检查点计划、特征沿袭和运行参数。
#
# 下方的训练身份是新的，也必须是新的：身份包含交叉验证区间，而留出折不属于验证折。若运行返回验证集训练哈希，就说明并未重新拟合。
#
# **每次只允许一个配置使用该窗口。** 留出集可以重新运行，但每个在其上评估的配置，都是对本案例声称未见过的时间段多看一次；若悄悄评估两个配置，该声明就会失实。
#
# 因此，下方检查针对的是选中配置，而非笔记本；结果只有两种。若选中配置未变，此次运行是幂等重放：推导过程确定，训练身份涵盖全部内容，因此会返回相同身份并从注册表读取拟合结果。若选中配置发生变化，则会拒绝运行、列出两个配置名称并停止。
#
# `REPLACE_HOLDOUT` 是唯一允许继续运行的方式，而且它执行的是替换，而非新增：已被取代的版本记录会被删除，因此注册表中不会同时保存针对该留出窗口的两次重新拟合，也无需下游解析器在二者间选择。删除会使先前的评估结果付出被舍弃的代价，这也是唯一诚实的处理方式——若保留已查看过的运行并与替代版本并列，读者就可以挑选自己偏好的数值。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 若某行对应的训练运行未记录 CV 拆分，就无法判定其是否适用于留出集；据此删除会丢弃一个尚未被证明有错的结果。因此这里会停止运行。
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
        "identity, which `20_strategy_synthesis/holdout.py::generate_holdout` produces - and "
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
        "same window. Set REPLACE_HOLDOUT=True to discard the earlier generation, or leave "
        "the selection where it was."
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
# 这里从注册表读回预测集实际覆盖的内容，而非依据请求推断。只有当拟合按声明发布时，两者才会一致；预测行数则是读者可用来核对窗口的数值：一年的月度面板包含 12 个决策日期，行数等于这些日期上符合资格的股票数量之和。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  dates={predictions['timestamp'].n_unique()}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 注册表中现在有多组本案例的留出集预测，但只有一组是在窗口开始前的数据上拟合的。另一组是本笔记本要替换的缺陷版本：它携带验证集训练身份，这正是发现问题的依据。由于注册表不可变，两组都会列出，而不会静默地优先显示其中一组；之后查看注册表的读者会看到它们全部。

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
# ## 本笔记本能够证明什么，不能证明什么
#
# 本笔记本只证明一件事：本案例选中的配置在留出窗口开始前的数据上重新拟合，并生成了覆盖该窗口的一组预测。这是作出样本外结论的前提，而非结论本身。此处没有评价预测质量——它们尚未评分、确定仓位规模或交易。
#
# 严格来说，这并未使留出集成为全新的检验集。进入本笔记本的配置是在验证折上筛选出来的，而且每个进入此处的配置都会使用该窗口评估一次。它消除的是一种特定的循环：用在验证折上拟合的模型，去评估本应用来检验模型的时间段。
#
# 留出集可以重新运行。若之后发现选择有误，正确做法是删除当前版本并重新生成，而不是因为已查看过就将其视为不可再用。
#
# **接下来：**[`16_holdout_backtest`](16_holdout_backtest.ipynb)。
