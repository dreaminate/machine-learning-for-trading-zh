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
# <a id="cme-futures-holdout-predictions"></a>
#
# # CME 期货：留出集预测
#
# **第 20 章——样本外评估**
#
# 到目前为止，本案例研究中的每个数值都在验证期上测量，每项选择也都依据这些验证期作出：选择哪个模型族、哪个配置、如何确定持仓规模，以及是否采用风险覆盖。按这种方式选出的结果，不能同时作为选择合理的证据——排序依据和证据本身来自同一次测量。
#
# 留出窗口为 2024-01-01 至 2025-12-31，此前没有任何选择基于该窗口作出。本笔记本使用窗口开始前可用的历史数据拟合所选配置，并生成该窗口内的预测。
# [`18_holdout_backtest`](18_holdout_backtest.ipynb) 会根据本案例研究确定的持仓规模，将这些预测转换为收益序列；[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会读取两者。
#
# **本笔记本特别注意什么**
#
# 留出集预测不是把验证模型放到较晚窗口上评分。两者的差别在于拟合时模型见过的数据，只有前者才是样本外结果。第 3 节会重新拟合；新的训练身份可以证明确实发生了重拟合，而不是仅作声称——如果运行结果仍带有验证训练哈希，就说明没有重拟合。
#
# 在重拟合具有意义之前，本案例研究还必须修复另一处问题。`04_model_based_features` 会按期段拟合 ARIMA 和隐马尔可夫模型，因此若该文件没有为某个期段写入数据，该期段就没有预测值和市场状态概率。此前，留出期被追加到折规格中，却没有为它生成这些特征，导致模型在被评估的整个窗口中只能读取九项特征中的两项。现在，特征工件携带了留出期版本：系数在窗口开始前的最后一个交易时段估计，并在整个窗口内保持固定后向前应用。
#
# **前置条件：** [`16_costs`](16_costs.ipynb)，该笔记本确定留出集所运行的配置。
#
# **范围：** 一次训练运行和一个预测集。不做回测、筛选或比较；这些工作分别在第 18 和第 19 节完成。

# %%
"""CME 期货：留出集预测。"""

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
CASE_STUDY_ID = "cme_futures"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行替代另一配置的留出期预测代，默认关闭，见第 3 节。
#
# 留出集规则禁止根据留出结果选择配置。此处配置按验证回测 Sharpe 选择，留出数字不反馈到选择。该规则不限制评估计算次数，错误结果应删除后重跑。此前把规则当作物理次数限制而增加的锁层正在移除。这里防止同时保留两代可读取结果，使下游无须二选一，也不能挑喜欢的数字引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    """删除一个留出预测集及其所有已登记依赖。

    删除实际记录，防止旧评估仍可被引用。级联逻辑在 `case_studies/utils/registry/maintenance.py`，根据数据库模式发现子表，删除该代所有回测及引用它们的记录。"""
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集运行哪个配置
#
# 留出集运行的是本案例研究报告的配置，解析时会调用同一个 `resolve_solvent_carrier`，该函数也用于 [`16_costs`](16_costs.ipynb)。这里重新解析，而不是把结果传过来，是有意为之：两个笔记本必须通过构造保证选择一致；一个笔记本写下哈希、另一个再读取，只有在扫描重建之前才会保持一致。
#
# 留出集的任何信息都不会参与这一选择。所选配置是验证集排名第 1 的配置，并且在本笔记本运行前就已固定。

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
# 检查点属于配置的一部分；这里会从所选配置自己的预测集中读取，而不是自行假定。本案例研究拟合的每个模型族目前都会在训练结束时发布，因此此处的值为 `final`，不带迭代编号。但通过读取它才能确认这一点，而不是只作声称：如果以后某个模型族按计划发布检查点，这里就会记录其中一个检查点；若重拟合时不指定它，就会得到训练结束时的模型，而不是参与排名的那个模型。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及允许读取它的模型
#
# 留出窗口不是在此处选择的。它从案例研究自身配置的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 字段读取；两者位于 `setup.yaml` 中，并通过折推导与回测切片共用的 `canonical_window` 读取，因此三者不会出现不一致。
#
# 训练区间包含该窗口之前的所有可用数据，并在末端留出标签缓冲区。缓冲区用于防止最后一个训练标签的结果在留出期内才实现：本案例研究按决策发生的交易时段为每行标日期，而标签从该日期向前看，因此，日期落在 2024-01-01 前一个标签期限内的行，其结果会在留出期内实现。缓冲区长度因此等于最长标签的交易时段数：`fwd_ret_5d` 为 5，`fwd_ret_21d` 为 21。推导会按所有已声明标签中最宽的期限确定边界，而不只按当前拟合标签确定，以免任何标签越过自己的边界。间隔为零会造成泄漏，而不是更保守的选择，因此推导不会默认使用零间隔。
#
# 配置的其他内容都会原样沿用；无法沿用的字段——适用性清单，以及该模型族根据折内训练行解析的任何参数——会针对留出折重新计算。若直接沿用这些字段，拟合出的模型仍对应验证折，却被称作重训练。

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

# 缓冲区以验证折为参照；最后一个验证折在留出窗口开启前结束。把两者都打印出来，读者就能自行检查间隔，而不必只相信推导结果。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上述规格构造请求。它的名称来自本案例研究已不再使用的留出锁定流程；该函数接收的是训练规格和检查点，而不是锁。此处使用它，是因为只有这个调用会拒绝与传入规格不完全相同的请求——在开始拟合前，它会检查训练身份、检查点计划、特征系谱和运行时参数。
#
# 下方的训练身份是新的，也必须如此：它覆盖的是不同的交叉验证区间，留出折并不属于验证折。若运行结果带回验证训练哈希，就说明没有发生重拟合。
#
# **该窗口每次只承载一个配置。** 留出集可以重跑，但这并非不受限制：每评估一个配置，都是对本案例研究声称尚未查看过的时段多看一次；若悄悄评估两个配置，这一声称就不成立。
#
# 因此，下方检查针对的是所选配置，而不是笔记本本身，并且只有两种结果。若所选配置未变，这就是幂等重放：推导具有确定性，训练身份也覆盖了它，因此会得到相同身份，并从注册表读取已有拟合。若所选配置发生变化，检查就会拒绝请求、列出两个配置并停止。
#
# `REPLACE_HOLDOUT` 显式允许替换：删除被替代代的记录，使注册表只保留一份留出重拟合，下游无需在两代中选择。旧结果与新结果并存会允许择优引用。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 没有 CV 切分记录的训练行无法判断是否真正重拟合，因此中止运行，避免自动删除尚未证实错误的结果。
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
# 训练行声明非留出 CV 时，不能报告为留出重拟合，也不能无人核查就删除。`generate_holdout` 可能在留出折重拟合后仍以验证训练身份登记，因此既可能是验证模型直接预测，也可能是真实重拟合记错身份。此前 `row["refitted"]` 筛选会让这些行完全绕过检查。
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
# 以下从注册表读取预测集的覆盖范围，而不是从请求推断。两者只有在拟合实际发布了声明的内容时才会一致。预测行数是读者可以用来核对窗口的数值：留出期跨越两年的交易时段，策略每周作出一次决策，行数等于这些决策日期上符合条件的品种数之和。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# `13_backtest` 记录面向读者的数据行使用 `product`，共享边界会将其转换为引擎的 `symbol` 键，因此预测集可能使用其中任一键。此处直接从数据框读取列名，而不预先假定，避免这一行代码悄然不输出任何内容。
_ENTITY_COL = next(c for c in ("product", "symbol") if c in predictions.columns)
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  dates={predictions['timestamp'].n_unique()}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions[_ENTITY_COL].n_unique():,} {_ENTITY_COL}s"
)

# %% [markdown]
# 列出案例注册表中的全部留出预测集，以及模型是否用留出窗口之前的数据重新拟合。上面的检查确保只剩本次重拟合：其他行要么中止运行，要么在 `REPLACE_HOLDOUT` 下于拟合前删除。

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
# ## 本笔记本能够证明什么，以及不能证明什么
#
# 它只能证明一件事：本案例研究所选配置使用留出窗口开始前的数据完成拟合，并在留出窗口内生成了一个预测集。这是提出样本外声明的前提，而不是声明本身。此处没有说明预测表现好坏——预测尚未评分、确定仓位规模或用于交易。
#
# 严格来说，这并没有使留出集成为全新的测试。配置是经由验证折上的选择进入本笔记本的，而且每个进入此处的配置都会使用该窗口一次。此处消除的是一种具体的循环：用验证集拟合的模型，在原本用于评判它的时段上评分。
#
# 留出集可以重跑。若后续检查发现所选配置有误，应删除此版本并重新生成，而不是把第一次评估视为已经消耗。
#
# **下一步：** [`18_holdout_backtest`](18_holdout_backtest.ipynb)。
