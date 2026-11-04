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
# <a id="us-equities-panel-refitting-the-selected-configuration-for-the-holdout"></a>
#
# # 美股面板：为留出期重新拟合选定配置
#
# 到目前为止，这个案例研究产生的每个数值都在验证折上测得，所有选择也都是依据这些结果作出的：选择哪类模型、哪种配置、多空组合两侧各持有多少只股票、如何确定仓位、叠加哪种风险控制，以及每笔交易收取多少成本。以这种方式选出的结果，不能同时作为证明筛选合理的证据，因为排名依据和验证证据来自同一次测量。
#
# 留出期是此前从未用于筛选的窗口：从`evaluation.holdout_start`至`evaluation.holdout_end`，这两个边界在`config/setup.yaml`中定义。从[`16_backtest`](16_backtest.ipynb)到[`19_costs`](19_costs.ipynb)的笔记本都不会读取这一窗口。本笔记本使用窗口开始前可用的历史数据重新拟合选定配置，并为该窗口生成预测。它只发布预测：
# [`21_holdout_backtest`](21_holdout_backtest.ipynb)将预测转换为收益序列；[`22_strategy_analysis`](22_strategy_analysis.ipynb)则读取这两项结果及其区间。
#
# **留出期预测不是把验证集模型放到更晚的窗口上评分。**第2节会重新拟合模型，训练区间在留出窗口开始前结束；新训练身份能让重新拟合可见，而不是只靠声明：该身份覆盖CV区间，因此如果运行结果仍返回验证集训练哈希，就说明没有重新拟合。第3节会专门检查这一点，并在不符合时抛出异常。
#
# **学习目标**
#
# - 根据声明推导留出期重新训练区间，而不是自行选择区间，并指出每个边界由哪项声明提供。
# - 解释为什么区间上界要比窗口起点早一个标签期限，以及间隔为零会造成什么泄漏。
# - 将留出期预测集解读为对一个配置的测量，而不是多个配置之间的比较。
# - 说明为什么笔记本会拒绝在该窗口评估第二个配置，而不是用它替换第一个配置。
#
# **本书参考**：第20章第20.2节。
#
# **前置内容**：[`19_costs`](19_costs.ipynb)是最后一个执行筛选的阶段；它重新计价的配置会在这里重新拟合。
#
# **写入内容**：一个训练运行和一个预测集，两者的`split='holdout'`。不运行回测、不做筛选、不进行比较。

# %%
"""美股面板：重新拟合选定配置，并预测留出期窗口。"""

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
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)

# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出期使用哪个配置
#
# 留出期使用本案例研究报告的配置，并通过`resolve_solvent_carrier`进行解析；[`19_costs`](19_costs.ipynb)也使用该函数对该配置重新计价。这里再次解析配置，而不直接传递哈希，是有意为之：这样两个笔记本必然得到一致结果；如果一个笔记本写出哈希、另一个读取哈希，这种一致只会维持到扫描被重新构建为止。
#
# 留出期的任何信息都不参与这项选择。选定配置是在基线、资产配置和风险覆盖阶段之间按验证集排名第1的配置，并且在运行本笔记本前就已固定。代码会打印该配置来自哪个阶段，而不作默认假定，因为在这个面板上，排名第一的配置并不总来自风险覆盖阶段。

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
# 检查点属于配置的一部分。如果某个模型系列按声明的计划为每个检查点发布预测集，那么选定配置的预测集会指明其中一个检查点；若重新拟合时不使用该检查点，得到的就会是训练结束时的模型，而不是曾被排名的那个模型。没有检查点维度的模型系列会在两列中都存储NULL，并且会原样保留该NULL。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及允许使用它的模型
#
# 留出窗口不是在这里选择的。它来自本案例研究自己的`evaluation.holdout_start`和`evaluation.holdout_end`，定义在`setup.yaml`中；读取时使用与折推导和回测切片相同的`canonical_window`，因此三者不会互相矛盾。
#
# 训练区间包含该窗口开始前所有可用数据，其上界由标签缓冲期限制。**缓冲期长度取决于筛选最终选中的标签。**本面板声明了三个标签：`fwd_ret_1d`、`fwd_ret_5d`和`fwd_ret_21d`，缓冲期分别为1、5和21个交易日；推导会读取选定标签对应的缓冲期，而不是一概使用默认值。日期为`t`的行记录的结果，要到`t`加上标签期限后才可得知，因此，如果训练集一直延伸到窗口开始当天，就会使用那些收益要在窗口内才确定的标签进行拟合。下方会打印两个边界，以便直接核对间隔，而不是只依赖推导逻辑的说明。
#
# 配置的其他部分都会原样沿用；不能沿用的字段——资格清单，以及该模型系列根据折内训练行解析的任何参数——会针对留出折重新计算。如果把这些字段直接沿用，就会得到一个以验证折为依据的模型，却把它称作重新训练。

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
print(f"  trains   {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲期是相对于验证折来确定的，而最后一个验证折在留出期开始前结束。把两者都打印出来，读者就能核对这段间隔。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合模型并登记预测
#
# `reconstruct_locked_model_request`根据上面的规格构造请求。它的名称来自本案例研究并未采用的锁定式留出路径；该函数接收训练规格和检查点，而不是锁定项。这里使用它，是因为只有这一调用会拒绝与传入规格不完全一致的请求——开始拟合前，它会检查训练身份、检查点计划、特征血缘和运行时参数。
#
# 下方的训练身份是新的，也必须是新的：它覆盖CV区间，而留出折不属于16个验证折中的任何一个。如果运行返回验证集训练哈希，就说明没有重新拟合，因此这里会检查这一点，而不是想当然地认定已经重新拟合。
#
# **该窗口只承载一个配置，本笔记本没有绕过这一限制的途径。**下方检查的是选定配置，而不是笔记本本身；结果恰好有两种。选定配置未变时，这是一次幂等重放：推导过程是确定性的，训练身份也覆盖该推导，因此会得到相同身份，并从注册表读取已拟合模型，所以重跑不产生额外开销。若选定配置发生变化，程序就会拒绝、列出两个配置并停止。
#
# 程序会直接拒绝，不提供替换开关，因为替换并不能消除问题。删除上一代的行记录，并不能抹去已经看过其结果这一事实：新配置的筛选可能参考了旧留出期数值，而删除记录无法改变这一点。在这里提供开关，会让案例研究第二次查看这个窗口，却只在注册表中留下一个结果；这会直接使样本外声明失实，而不只是削弱它。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 训练运行没有记录CV拆分的行，无法据此证明是哪种情况；若因此删除，就会丢弃一项尚未被证明有问题的结果。因此程序会停止运行。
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
# 训练运行声明了非留出期CV的行不能作为留出期结果报告，也不能无人审查就删除：`generate_holdout`会在留出折上重新拟合，然后以VALIDATION训练身份登记预测，因此这条记录既可能对应一个在留出窗口上发布的验证集拟合模型，也可能对应一次真实的重新拟合、只是登记时用了错误身份。
if retire.not_out_of_sample:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs declare a CV split "
        "other than the holdout: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in retire.not_out_of_sample
        )
        + ". Each is either a validation-fitted model published over the window, which is not "
        "an out-of-sample result, or a refit registered under its validation training identity, "
        "which the retired `20_strategy_synthesis/holdout.py::generate_holdout` wrote until it "
        "was deleted on 2026-09-12 - and the registry cannot tell those apart. This notebook has no way past that: establish which it is and "
        "resolve it through the registry's own lifecycle, which records that the row was retired."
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
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the same "
        "window, which would be a second configuration measured on a period this case study "
        "reports as unseen. This notebook has no way past that: deleting the earlier generation "
        "would not undo having observed it, and the selection bias it introduces is not removed "
        "by removing the rows. Either leave the selection where it was, or retire the earlier "
        "evaluation through the registry's own lifecycle, which records that a second look was "
        "taken."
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
print(f"Holdout training run:   {model_run.training.hash}")
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从注册表而不是请求中读回预测集的覆盖范围。只有拟合过程发布了声明的内容，两者才会一致；读者可以用这些计数核对窗口：这是一个日频面板，因此时段数就是窗口内的交易日数，行数则是这些交易日分别乘以当天符合条件的股票数后所得。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(f"rows={predictions.height:,}  sessions={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 列出注册表中每个留出期预测集，并说明其背后的模型是否针对该窗口重新拟合。由于注册表不可变，读者之后看到的就是其中现有的全部内容，因此这里会全部列出，而不是静默地偏选一项。无论数值如何，标记为VALIDATION-FITTED的行都不是样本外结果。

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
# ## 本笔记本能够和不能够证明什么
#
# 它只建立了一项事实：本案例研究选定的配置在留出窗口上生成了一组预测，模型所用数据在窗口开始前一个完整标签期限就已结束。这是提出样本外声明的前提，并非声明本身。这里没有说明预测质量如何——这些预测尚未评分、确定仓位或用于交易。
#
# 严格来说，这并没有让留出期成为全新的测试。该配置是通过验证折上的筛选进入本笔记本的，而且每个进入这里的配置都会使用这个窗口一次。它消除的是一种特定的循环论证：用在验证集上拟合的模型，在本应评判它的时段上评分。
#
# 重跑本笔记本不产生额外开销：相同配置会推导出相同训练身份，并从注册表读取已拟合模型。评估不同配置则并非如此，上文也会拒绝这种操作。
#
# **下一步：**[`21_holdout_backtest`](21_holdout_backtest.ipynb)。
