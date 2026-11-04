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
# <a id="tabular-deep-learning---fx-pairs"></a>
#
# # 外汇货币对：表格深度学习
#
# TabM 在每个决策行上应用一个小型神经网络，而不将历史数据转换为序列。本 notebook 将已发布的容量设置提交给共享的 TabM 运行器。运行器在每个训练折内拟合预处理步骤，保存每个已声明的权重检查点，并为每个检查点分别发布一套完整的验证预测。
#
# **学习目标**
#
# - 将神经网络容量和检查点计划表示为清晰可见的请求。
# - 验证每个折和每个训练轮次检查点都保存了可重新加载的拟合状态。
# - 从完整的预测行继续后续流程，而不按秩相关选择检查点。
#
# **书中参考**：第 12 章第 12.3 节
#
# **前置条件**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
"""拟合并登记已发布的 TabM 外汇配置。"""

import polars as pl
import torch

from case_studies.research import (
    SUPERSEDES_LIVE,
    ExecutionTier,
    declared_labels,
    narrows_declared_catalog,
    open_study,
    plan_models,
    population_supersedes,
    sweep_labels,
)
from utils.modeling import load_configs
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
PRIMARY_LABEL = ""
MAX_SYMBOLS = 0
MAX_FOLDS = 0
FORCE_RETRAIN = False
PREDICTION_SPLIT = "validation"
N_EPOCHS = 0
BATCH_SIZE = 0
DEVICE = ""
SEED = 42
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 执行层级是显式参数，不根据是否设置了某项缩减来推断。
# 推断层级会使缩减运行仍可能就地打开案例自身的产物目录——这正是正式运行路径；测试中的读者
# 因而可能把结果写到已发布运行所用的位置。WORKSPACE 是另一项必要设置：预览运行需要独立的结果目录。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="select-the-task-and-execution-tier"></a>
#
# ## 选择任务和执行层级
#
# 规范执行使用所有已配置的折、货币对、训练轮次和批次设置。预览运行会声明缩减项，使用隔离的工作区，
# 并在其中创建预览身份。预览可以验证运行路径，但不能加入正式模型总体。
#
# 在打开研究对象之前读取缩减设置，因为执行层级决定要打开哪项研究，二者必须一致：没有任何缩减项的预览
# 实际上是标错层级的规范运行；带有缩减项的规范运行则会以规范名称发布一个缩减后的总体。

# %%
set_global_seeds(SEED)
REDUCTION_PARAMETERS = {
    "folds": list(range(MAX_FOLDS)) if MAX_FOLDS else None,
    "max_symbols": MAX_SYMBOLS or None,
    "n_epochs": N_EPOCHS or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)

# 本 notebook 拟合哪些标签应由训练菜单决定，而非由 sweep 列表决定：
# `setup.yaml` 声明案例包含哪些标签，菜单则说明要为某个标签拟合什么；若 sweep 中某个标签的菜单没有
# `tabular_dl:` 段，本 notebook 就无需为它拟合任何内容。当前案例中两者恰好一致，因此重复声明 sweep
# 列表只是碰巧得到正确答案；菜单改变后，它仍会悄悄沿用旧答案。标签顺序保持为 `setup.yaml` 中的顺序，
# 而非采用 `declared_labels` 返回的菜单文件顺序，因为总体按标签命名，且成员按有序列表计算哈希。
# 重新排序会给已发布总体分配新身份，并要求同一批模型的运行声明 supersedes。
fits_tabm = set(declared_labels(study, "tabular_dl"))
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in fits_tabm]
)

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")


print(f"Labels: {', '.join(labels)}")
print(f"Execution tier: {tier.value}")
# 空的 DEVICE 会解析为机器实际可用的设备。主机不支持 "cuda" 时，运行器会直接拒绝，而不会静默回退；
# 对于结果会登记的运行，这才是正确约定。因此，将 "cuda" 硬编码为默认值会使没有 NVIDIA 显卡的读者及
# CPU CI 运行器都无法运行 notebook。此处解析设备后，显式请求 "cuda" 仍会被拒绝；同时会打印选择结果，
# 使运行设备不再处于隐含状态。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# %% [markdown]
# <a id="build-the-published-requests"></a>
#
# ## 构建已发布的请求
#
# YAML 菜单提供架构设置和正式检查点计划。参数单元格可以为预览运行减少训练轮次或更改批次大小，
# 而不改动菜单。

# %%
overrides = {
    "device": device,
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
}
menu = [
    (label, config)
    for label in labels
    for config in load_configs(CASE_STUDY_ID, label, family="tabular_dl")
]

# `PRIMARY_LABEL` 会缩小拟合范围，缩小后的运行所声明的总体成员与规范总体不同。总体一经写入便不可变，
# 因此此类运行必须使用自己的名称发布。这里按 `(label, config_name)` 配置对比较，而非只比较行数；
# 原因也在此说明，而不是等到后续单元格出现哈希错误信息时再解释。
if (
    narrows_declared_catalog(
        study,
        "tabular_dl",
        pl.DataFrame(
            {
                "label": [label for label, _ in menu],
                "config_name": [config["config_name"] for _, config in menu],
            }
        ),
    )
    and not POPULATION_NAME
):
    raise ValueError(
        f"this run declares {len(menu)} label-configuration pairs, which is not the complete "
        "declared catalog, so it cannot publish the canonical population; pass POPULATION_NAME "
        "to give it its own"
    )
requests = [
    study.model(
        family="tabular_dl",
        label=label,
        config_name=config["config_name"],
        execution_tier=tier,
        preview_reductions=reductions,
        overrides=overrides,
    )
    for label, config in menu
]

pl.DataFrame(
    {
        "config_name": [request.config_name for request in requests],
        "label": [request.label for request in requests],
        "device": [device] * len(requests),
        "execution_tier": [request.execution_tier.value for request in requests],
    }
)

# %% [markdown]
# <a id="declare-every-epoch-checkpoint-before-training"></a>
#
# ## 训练前声明每个轮次检查点
#
# 下游配置数量由已声明的训练轮次计划决定，而非由随后运行的结果决定。规划阶段会在不训练的情况下解析每个
# 成员，因此成员失败会表现为总体中的缺口，而不是目录变短。

# %% tags=["results"]
plan = plan_models(study, requests=requests)
if len(plan.expected_training_hashes) != len(requests):
    raise RuntimeError("each TabM configuration must plan exactly one training identity")

configured = {(label, config["config_name"]) for label, config in menu}
planned = {(member.label, member.config_name) for member in plan.members}
if planned != configured:
    raise RuntimeError(
        "the plan does not match the configured TabM menu; "
        f"missing {sorted(configured - planned)}, unexpected {sorted(planned - configured)}"
    )

pl.DataFrame(
    {
        "label": [member.label for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)

# %% [markdown]
# <a id="record-the-official-population-then-fit-or-reload-every-capacity-choice"></a>
#
# ## 记录正式总体，然后拟合或重新加载每种容量设置
#
# 兼容的 TabM 请求会共享基础折数据的物化结果。候选项各自的缩放、随机状态、权重和预测身份仍然分开。
# 任一成员失败都会停止该单元格。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续以该名称发布的血缘。总体由其发布的预测身份构成，因此任何改变
# 训练身份的因素都会使同名总体发生变化；若未说明要取代哪个快照，注册表就会拒绝写入。该血缘是区分各代
# 总体的唯一记录；此处身份发生变化，是因为该特征族自身的源文件发生了变化，而非 notebook 声明内容改变。
#
# `SUPERSEDES_LIVE` 声明这一意图，但不引用哈希。若直接引用哈希，该值必须与注册表每次发布时替换的值相同，
# 因此多数已提交的哈希都指向注册表已经替换掉的版本。`population_supersedes` 会结合名称解析该声明：
# 重跑会解析为本 notebook 已发布的总体，重新拟合则会在当前生效版本上发布下一代。其他情形均不会提供该值：
# 读者在干净克隆中运行时，`run_log/` 被 Git 忽略，注册表尚无任何代次；调用者使用自己的 `POPULATION_NAME`；
# 或者在预览运行中，其隔离注册表不会在此名称下保存任何内容。

# %% tags=["results"]
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:tabular_dl"
population = (
    plan.create_population(
        name=population_name,
        supersedes=population_supersedes(
            study, name=population_name, declared=SUPERSEDES_POPULATION
        ),
    )
    if tier is ExecutionTier.CANONICAL
    else None
)

execution = plan.run()
if len(execution.runs) != len(requests):
    raise RuntimeError("the TabM runner did not return every requested configuration")

catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("partial TabM checkpoints cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each configuration and epoch checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every TabM prediction must name its epoch checkpoint")

catalog.select(
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "complete",
    "ic_mean",
    "ic_t",
    "training_hash",
    "prediction_hash",
)

# %% [markdown]
# <a id="reload-the-checkpoint-population"></a>
#
# ## 重新加载检查点总体
#
# 重复相同请求会验证已保存的检查点清单，并返回相同的目录身份。不会以空缓存摘要或按 IC 选出的单一检查点替代。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("TabM checkpoint reload changed the prediction population")

if population is not None:
    population.require_complete()
    print(f"Official prediction population: {population.hash}")
else:
    print("Preview checkpoints remain outside official comparison and holdout selection.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 仅在训练数据上拟合的预处理和检查点持久化属于共享的 TabM 计算流程。
# - 每个已声明的训练轮次都保留给回测阶段使用。
# - 秩相关是目录中的诊断字段，不是选择检查点的规则。
