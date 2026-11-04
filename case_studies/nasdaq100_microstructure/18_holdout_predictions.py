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
# <a id="nasdaq-100-microstructure-holdout-predictions"></a>
#
# # NASDAQ-100 微观结构：留出集预测
#
# **第 20 章——样本外评估**
#
# 迄今为止，本案例研究中的所有数值都在验证折上测得，每项选择也都是查看验证折后作出的：采用哪个模型族、使用哪种配置、
# 每个决策时点持有多少标的、如何确定头寸规模、叠加哪种风险控制，以及跨越价差收取多少成本。按这种方式选出的结果，
# 不能同时用来证明选择本身正确——排名和证据来自同一次测量。
#
# 留出集是尚未用于任何选择的时间窗口。本笔记本使用该窗口开始前可用的历史数据拟合已选配置，并生成覆盖该窗口的预测。
# [`19_holdout_backtest`](19_holdout_backtest.ipynb) 会将这些预测与案例研究最终确定的头寸规模和风险覆盖规则结合，生成收益序列；
# [`20_strategy_analysis`](20_strategy_analysis.ipynb) 则会读取二者。
#
# **本笔记本特别把关之处**
#
# 留出集预测并不是把验证模型放到更晚的窗口上评分。第 2 节会在窗口开始前结束的训练区间上重新拟合；
# 新的训练身份可以让重新拟合的事实可见，而非仅靠声明：该身份涵盖交叉验证区间，因此若运行返回验证训练哈希，
# 就说明并未发生重新拟合。第 3 节会执行这项检查，发现问题时抛出错误。
#
# **前置要求：** [`17_costs`](17_costs.ipynb)，这是最后一个会进行筛选的阶段。
#
# **范围：**一次训练运行和一组预测。不包括回测、选择或比较——这些由后续 19、20 号笔记本处理。

# %%
"""NASDAQ-100 微观结构：留出集预测。"""

import pandas as pd
import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import _family_module, reconstruct_locked_model_request
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集使用哪种配置
#
# 留出集运行案例研究报告的配置，并通过 `resolve_solvent_carrier` 解析；该解析方式与 [`17_costs`](17_costs.ipynb) 笔记本定价时使用的相同。
# 此处重新解析，而非直接传递配置，是有意为之：两本笔记本必须通过构造保持一致；若在一本笔记本中记录哈希、再由另一本读取，
# 这种一致性只会维持到网格重建为止。
#
# 留出集的任何信息都不参与这项选择。所选配置是跨阶段验证集排名第一的配置，按所有已声明标签共同解析，而非逐标签解析；
# 并且在本笔记本运行前就已确定。下方会打印它来自哪个阶段，而不在此处作断言。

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

# 在读取任何窗口信息之前，先确认该模型族是否可以重新拟合。
#
# 下方每个阶段——留出集交叉验证折的派生、重新键控、请求构建和退役检查——都假设所选配置可以在后续折上重复拟合。
# 第 14 章第 4 节引入的集成模型不满足这一条件：它是十二个 gbm 预测的均值，因此留出集对应的结果应为这十二个模型各自的*留出集预测*
# 的均值。这需要重新拟合十二个模型再取平均，而非本笔记本执行的一次重新拟合。`case_studies/utils/ensemble.py` 因此会拒绝重新键控；
# 否则，该拒绝会在若干步骤之后才发生，届时窗口派生已经执行。
#
# 这里检查适配器是否支持，而非检查模型族名称；因此，若某个模型族后来获得相关钩子，就无需修改此处即可解除拒绝。
_carrier_module = _family_module(carrier["family"])
_missing_hooks = [
    hook
    for hook in ("rekey_holdout_spec", "reconstruct_locked_request", "validate_locked_run")
    if not callable(getattr(_carrier_module, hook, None))
]
if _missing_hooks:
    msg = (
        f"the selected configuration is {carrier['family']}/{carrier['config_name']}, and that "
        f"family cannot be refitted on the holdout fold: {_carrier_module.__name__} implements "
        f"none of {_missing_hooks}. For the mean-forecast ensemble this is not an oversight in "
        "the adapter - an ensemble has no fit of its own, so its holdout forecast is the mean of "
        "its members' holdout forecasts and producing it means refitting every member and "
        "averaging the results under a new ensemble identity. That is a stage this case study "
        "does not have. Nothing has been written and the window has not been read."
    )
    raise NotImplementedError(msg)

# %% [markdown]
# 检查点是配置的一部分。若某个模型族按预先声明的计划为每个检查点发布一组预测，所选配置的预测集会指明其中一个检查点；
# 重新拟合时若未使用它，得到的就是训练结束时的模型，而非当初参与排名的模型。若模型族没有检查点这一维度，
# 两列都会存储 NULL，并且该 NULL 会原样传递。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及获准使用该窗口的模型
#
# 留出窗口不是在此处选择的。它由本案例自身的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 指定，相关配置见 `setup.yaml`；
# 窗口通过折划分和回测切片共用的 `canonical_window` 读取，因此三者不会不一致。
#
# 训练区间包含该窗口之前的所有可用数据，并由标签缓冲区限定上界——而且**缓冲长度不是按所选标签确定的。**
# `build_holdout_cv` 会采用本案例任一标签声明的最大缓冲长度；这里的最大值是 `61min`，来自 `fwd_ret_60m`，
# 而非主要标签 `fwd_ret_15m` 的 `16min`。原因在于留出集只有一个折：按折划分的时序产物只有一套边界，
# 每个标签的留出模型都基于带有这套边界的特征拟合，因此时间几何必须与标签无关；采用最大缓冲长度，才能保证所有标签都不发生泄漏。
# 若使用十六分钟缓冲构建折、再交给六十分钟模型，就会让该模型使用这样的训练行：其中的特征时间晚于模型自身 `train_end` 四十五分钟。
# 这正是缓冲区要阻止的泄漏，只不过它经由特征而非标签进入模型。
#
# **缓冲宽度以分钟计，作用与更长的缓冲相同。** 留出窗口从 2021-07-01 开始，六十一分钟与 ETF 案例研究的二十一个交易时段相比似乎微不足道；
# 但若将它移除，泄漏仍然存在：训练集若延伸至窗口的第一根 bar，就会使用结果在留出窗口内才结算的标签进行拟合。
# 每个标签都声明自己的缓冲长度（`fwd_ret_5m: 6min`、`fwd_ret_15m` 和 `fwd_dir_15m: 16min`、`fwd_ret_60m: 61min`），
# 而不是继承主要标签的设置；每个缓冲长度都等于预测期限加一根 bar，因为预测期限本身不能描述结果结算窗口的宽度。
# 派生逻辑不会为任何标签设置默认值。
#
# 配置中的其他内容都会原样保留；无法原样沿用的字段——资格清单，以及该模型族从折自身训练行中解析的任何参数——
# 则会根据留出折重新计算。若沿用旧值，拟合出的模型仍会以验证折为身份，却被称作重新训练。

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

# 缓冲区以验证折为参照，最后一个验证折在留出窗口开始前结束。两者都会打印，便于读者查看间隔；程序也会校验该间隔，因为运行逻辑不能依赖读者检查。
#
# 这项检查并非同义反复；这正是它必须写在此处，而不能只依赖两个声明彼此一致的原因。`fold["val_start"]` 来自当前
# `setup.yaml` 中的 `evaluation.holdout_start`；`latest_validation_end` 则来自所选配置自身的训练规格，该规格在配置拟合时注册，之后不会重新派生。
# 本案例的候选池不会退役任何记录——`published_members_at(member_kind="backtest")` 对本案例返回 None，因此所有曾注册的回测都仍可入选——
# 所以解析器可能会把基于更早窗口构建的折所对应的配置交给本笔记本。若该窗口延伸到了当前 `holdout_start` 之后，
# 那么该配置已经在本笔记本即将称为样本外的部分时期上评估过，而其他检查都不会发现：下方的封存边界是从留出窗口自身的起点测量的，
# 因此无论如何都能通过。
#
# 在当前注册表中于 2026-09-13 测得：最新验证评估于 2021-06-30 15:43:00 结束，留出窗口于 2021-07-01 开始；
# 因此当前版本能通过检查，拒绝逻辑针对的是不满足条件的那一代配置。
#
# 这里比较的是时间戳，而非字符串。两者由不同代码格式化：`_boundary_iso` 会将午夜边界写成纯日期，而折的 `val_end` 带有时间；
# 因此，`"2021-06-30 15:43:00" < "2021-07-01"` 之所以为真，只是因为空格排序在数字之前；只要任一格式化方式改变，结果就可能不再成立。
# 首先将二者都转换到面板的无时区时钟上再比较，因为窗口派生会将声明的时间区间转换到面板自身时区，而折边界也来自该面板。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")


def _on_naive_panel_clock(moment: str) -> "pd.Timestamp":
    """返回面板记录的时间点；移除时区信息，而非转换时间点。"""
    stamp = pd.Timestamp(moment)
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


_validation_closed = _on_naive_panel_clock(latest_validation_end)
_holdout_opened = _on_naive_panel_clock(str(fold["val_start"]))
if _validation_closed >= _holdout_opened:
    msg = (
        f"the selected configuration {carrier['family']}/{carrier['config_name']} on "
        f"{carrier['label']} was evaluated to {latest_validation_end}, and the holdout opens "
        f"{fold['val_start']}. Its validation window reaches into the period this notebook "
        "would report as out-of-sample, so the holdout number it produced would not be one. "
        "That configuration's folds predate the current evaluation.holdout_start rather than "
        "disagreeing with it: a backtest row is never retired, so the resolver can still "
        "select a generation built under an earlier window. Re-fit it under the current "
        "window, or restrict selection so it cannot carry. Nothing has been written."
    )
    raise RuntimeError(msg)

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并注册预测
#
# `reconstruct_locked_model_request` 根据上面的规格构建请求。它的名称来自本案例未使用的锁定式留出流程；
# 该函数接收训练规格和检查点，而非锁定标记。此处使用它，是因为只有这一个调用会拒绝与传入规格不完全相符的请求——
# 在开始拟合前，它会检查训练身份、检查点计划、特征血缘和运行时参数。
#
# 下方的训练身份是新的，而且必须如此：它覆盖交叉验证区间，留出折也不是任何验证折。若运行返回验证训练哈希，
# 就意味着没有重新拟合，因此这里会进行检查，而非直接假定已经重训。
#
# **留出窗口只对应一个配置，本笔记本不能绕过这一限制。** 下方检查针对的是所选配置，而非笔记本本身，结果只有两种。
# 若所选配置未变，这就是幂等重放：派生过程确定，训练身份覆盖全部输入，因此会得到同一身份，并从注册表读取已有拟合结果；
# 所以重新运行笔记本既免费也安全。若所选配置发生变化，笔记本就会拒绝运行，列出新旧两个配置并停止。
#
# 笔记本会直接拒绝，而不提供切换配置的选项，因为切换并不能消除问题。删除早期批次的记录，也无法撤销已经看到其结果这一事实：
# 产生新配置的选择过程可能受到了旧留出结果的影响，而删除记录无法消除此影响。若在此提供切换开关，案例研究就能再次查看该窗口，
# 注册表中却只留下一次记录；这会直接使样本外声明失实，而不只是证据较弱。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 若训练运行没有记录交叉验证切分，就无法判断该行是否符合条件；据此删除记录，会丢弃一项尚未被证实有误的结果。因此这里会停止运行。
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
# 若训练运行声明了非留出集的交叉验证切分，就不能将该行报告为留出集结果；也不能在无人检查时删除：`generate_holdout` 会在留出折上重新拟合，
# 随后却将预测按 VALIDATION 训练身份注册，因此这条记录既可能是用验证集模型生成并覆盖留出窗口的预测，也可能是真实重新拟合、
# 但身份登记错误的结果。此前没有任何逻辑处理这种情况——这里原先的筛选条件是 `row["refitted"]`，导致这些行既没有触发拒绝，
# 也没有被后续逻辑处理。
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
# 预测集覆盖的范围从注册表中回读，而非从请求中读取。只有拟合结果按声明发布时，两者才会一致；这些计数可供读者与窗口范围核对。
# 这是一个分钟级面板，按每个标签各自的决策频率评估，因此行数等于决策时间戳数量乘以每个时点符合资格的标的数，
# 而不是交易时段数乘以标的数。交易时段数量会单独打印，因为它与 `evaluation.holdout_start` 和 `holdout_end` 对应；
# 在日内面板上，这两个计数容易混淆。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
print(
    f"rows={predictions.height:,}  "
    f"decision timestamps={predictions['timestamp'].n_unique():,}  "
    f"sessions={predictions['timestamp'].dt.date().n_unique():,}"
)
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} symbols"
)

# %% [markdown]
# 列出注册表中的每一组留出预测，并标明其模型是否针对该窗口重新拟合。由于注册表不可变，之后查看的读者会看到其中所有记录，
# 因此这里会全部列出，而不会静默地只偏好其中一组。无论数值如何，标记为 VALIDATION-FITTED 的行都不是样本外结果。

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
# ## 本笔记本能够说明什么，以及不能说明什么
#
# 它只能确立一件事：案例研究所选配置生成了一组覆盖留出窗口的预测，且拟合数据在留出窗口开始前一个完整标签期限处结束。
# 这是提出样本外声明的前提，而不是声明本身。这里没有说明这些预测是否有效——它们尚未评分、配置头寸或用于交易。
#
# 严格来说，这并没有让留出集成为全新的测试集。该配置是通过验证折上的选择进入本笔记本的，而且每个进入此处的配置都会使用该窗口一次。
# 本笔记本消除的是一种特定的循环论证：用验证集拟合的模型在本应评判它的时期上评分。
#
# 重新运行本笔记本不产生额外成本：相同配置会重新派生出相同训练身份，并从注册表读取已有拟合结果。评估不同配置则不免费，
# 且会在此处被拒绝。若后续检查发现所选配置有误，应通过注册表生命周期来处理，并记录曾进行第二次查看；
# 不能靠删除记录直到注册表看起来一致来解决。
#
# **下一步：** [`19_holdout_backtest`](19_holdout_backtest.ipynb)。
