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
# <a id="temporal-convolutional-network---fx-pairs"></a>
#
# # 时序卷积网络：外汇货币对
#
# 时序卷积网络为每个货币对读取固定数量的连续日频观测。若缺失某个日频观测，所有跨过该缺口的回看窗口都无效。
# 共享序列运行器会推导可用的预测终点网格，仅用当时可观测的较早行初始化各验证折，保存各训练轮次检查点，
# 并在同一网格上发布预测。
#
# **学习目标**
#
# - 定义一个序列模型请求，而不在 notebook 中重新构造窗口。
# - 检查运行器记录的、考虑采样频率的可用性及检查点身份。
# - 重新加载拟合权重，并通过共享目录传递完整预测。
#
# **书中参考**：第 13 章第 13.2 和 13.4 节
#
# **前置条件**：`02_labels`、`03_financial_features` 和 `04_model_based_features`。

# %%
"""拟合并登记已发布的 TCN 外汇配置。"""

import json

import polars as pl
import torch

from case_studies.research import (
    ExecutionTier,
    declared_labels,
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
LOOKBACK = 0
BATCH_SIZE = 0
DEVICE = ""
SEED = 42
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "3cf95f3b150d"
# 执行层级是显式参数，不根据是否设置了某项缩减来推断。
# 推断层级会使缩减运行仍可能就地打开案例自身的产物目录——这正是正式运行路径；测试中的读者
# 因而可能把结果写到已发布运行所用的位置。WORKSPACE 是另一项必要设置：预览运行需要独立的结果目录。
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None

# %% [markdown]
# <a id="plan-the-sequence-request"></a>
#
# ## 规划序列请求
#
# 缩减折数或货币对数量会创建预览运行。训练轮次、回看长度和批次大小都是明确可见的模型覆盖项；
# 改动其中任何一项都会产生不同的训练身份。规划阶段会在开始训练前解析该身份、可用的验证键，
# 以及每个已声明的训练轮次检查点。

# %%
set_global_seeds(SEED)
# 在打开研究对象前读取缩减设置，因为执行层级决定要打开哪项研究，二者必须一致：没有缩减项的预览
# 实际上是标错层级的规范运行；带有缩减项的规范运行则会以规范名称发布一个缩减后的总体。
REDUCTION_PARAMETERS = {
    "folds": list(range(MAX_FOLDS)) if MAX_FOLDS else None,
    "max_symbols": MAX_SYMBOLS or None,
}
reductions = {key: value for key, value in REDUCTION_PARAMETERS.items() if value is not None}
tier = ExecutionTier(EXECUTION_TIER)
if tier is ExecutionTier.PREVIEW and not reductions:
    raise ValueError("preview execution must declare at least one reduction")
if tier is ExecutionTier.CANONICAL and reductions:
    raise ValueError(f"canonical execution cannot carry reductions: {sorted(reductions)}")
study = open_study(CASE_STUDY_ID, execution_tier=tier, workspace=WORKSPACE or None)

# 本 notebook 拟合哪些标签应由训练菜单决定，而非由 sweep 列表决定：
# `setup.yaml` 声明案例包含哪些标签，菜单说明要为其中某个标签拟合什么；若 sweep 中某个标签的菜单没有
# `deep_learning:` 段，本 notebook 就无需为它拟合任何内容。当前案例中两者恰好一致，因此重复声明 sweep
# 列表只是碰巧得到正确答案；菜单改变后，它仍会悄悄沿用旧答案。标签顺序保持为 `setup.yaml` 中的顺序，
# 而非采用 `declared_labels` 返回的菜单文件顺序，因为总体按标签命名，且成员按有序列表计算哈希。
# 重新排序会给已发布总体分配新身份，并要求同一批模型的运行声明 supersedes。
declared = declared_labels(study, "deep_learning")
labels = (
    [PRIMARY_LABEL]
    if PRIMARY_LABEL
    else [label for label in sweep_labels(study) if label in set(declared)]
)

# 若运行拟合的标签少于菜单所声明的标签，它就不是规范总体；下方架构固定，因此只有标签集合会缩小总体。
# 此类运行必须以自己的名称发布，而不能以规范名称登记一个不完整快照。
if set(labels) != set(declared) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {len(labels)} of the {len(declared)} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

if PREDICTION_SPLIT != "validation":
    raise ValueError("model selection uses validation predictions; holdout runs start from a lock")
if FORCE_RETRAIN:
    raise ValueError("valid checkpoints are reloaded by identity; change the request to refit")

# 空的 DEVICE 会解析为机器实际可用的设备。主机不支持 "cuda" 时，运行器会直接拒绝，而不会静默回退；
# 对于结果会登记的运行，这才是正确约定。因此，将 "cuda" 硬编码为默认值会使没有 NVIDIA 显卡的读者及
# CPU CI 运行器都无法运行 notebook。此处解析设备后，显式请求 "cuda" 仍会被拒绝；解析出的值会与下方
# 其他数值一并打印，使运行设备不再处于隐含状态。
device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
overrides = {
    "device": device,
    **({"n_epochs": N_EPOCHS} if N_EPOCHS else {}),
    **({"batch_size": BATCH_SIZE} if BATCH_SIZE else {}),
    **({"lookback": LOOKBACK} if LOOKBACK else {}),
}
ARCHITECTURE = "tcn"
menu = {
    label: [
        config["config_name"]
        for config in load_configs(CASE_STUDY_ID, label, family="deep_learning")
    ]
    for label in labels
}
uncovered = {label: sorted(set(names) - {ARCHITECTURE}) for label, names in menu.items()}
for label, names in menu.items():
    if ARCHITECTURE not in names:
        raise RuntimeError(
            f"{ARCHITECTURE} is not in the configured deep_learning menu for {label}: {names}"
        )

requests = [
    study.model(
        family="deep_learning",
        label=label,
        config_name=ARCHITECTURE,
        execution_tier=tier,
        preview_reductions=reductions,
        overrides=overrides,
    )
    for label in labels
]
plan = plan_models(study, requests=requests)

# 每个已配置标签都必须有一个架构。此处明确列出该特征族菜单中的其他配置，而不将其留作隐含设置，
# 因为缺少一个已配置模型的总体看起来会与完整总体无异。
configured = {(label, ARCHITECTURE) for label in labels}
planned = {(member.label, member.config_name) for member in plan.members}
if planned != configured:
    raise RuntimeError(
        f"the plan does not match this notebook's declared coverage; "
        f"missing {sorted(configured - planned)}, unexpected {sorted(planned - configured)}"
    )
specs = {member.label: json.loads(member.spec_json) for member in plan.members}
computations = {label: spec.get("computation", spec) for label, spec in specs.items()}
computation = computations[labels[0]]

print(f"Labels: {', '.join(labels)}")
print(f"Execution tier: {tier.value}")
print(f"Device: {computation['numerics']['device']}")
print(f"Lookback: {computation['preprocessing']['lookback']} consecutive daily observations")
for horizon, values in computations.items():
    print(f"Eligible validation rows, {horizon}: {values['expected_prediction_keys']['n_rows']:,}")
for horizon, names in uncovered.items():
    print(
        f"Configured deep_learning models this notebook does not run, {horizon}: {names or 'none'}"
    )

# %% [markdown]
# <a id="inspect-the-declared-checkpoints-and-gap-policy"></a>
#
# ## 检查已声明的检查点和缺口策略
#
# 已解析的请求会记录确切的验证键，以及排除跨越预期缺失日窗口的规则。下方的检查点值是训练轮次，
# 而非按 IC 选出的摘要结果。

# %%
checkpoint_schedule = pl.DataFrame(computation["checkpoint_schedule"])
input_summary = pl.DataFrame(
    {
        "label": list(computations),
        "gap_policy": [c["preprocessing"]["gap_policy"] for c in computations.values()],
        "validation_folds": [
            c["expected_prediction_keys"]["n_folds"] for c in computations.values()
        ],
        "validation_rows": [c["expected_prediction_keys"]["n_rows"] for c in computations.values()],
        "key_digest": [c["expected_prediction_keys"]["digest"] for c in computations.values()],
    }
)
input_summary
checkpoint_schedule

# %% [markdown]
# <a id="record-the-official-population-then-fit-or-reload-the-tcn"></a>
#
# ## 记录正式总体，然后拟合或重新加载 TCN
#
# notebook 和直接调用 Python 的用户都会使用同一个已解析请求。若缺少任一折、预测中出现非有限值，
# 或预测键与可用键不一致，发布就会失败。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替换的总体哈希。总体由其发布的预测身份构成，因此任何改变训练身份的因素
# 都会使同名总体发生变化；若未说明要取代哪个快照，注册表就会拒绝写入。该血缘是区分各代总体的唯一记录；
# 此处身份发生变化，是因为该特征族自身的源文件发生了变化，而非 notebook 声明内容改变。
#
# `population_supersedes` 决定是否可以提供已声明的哈希。若名称下已有本声明所对应的代次，则允许提供，
# 这样重跑会解析到已发布的总体；若声明指向当前生效的代次，也允许提供，以便重新拟合时发布下一代。
# 其他情形均不提供：读者在干净克隆中运行时，`run_log/` 被 Git 忽略，注册表还没有任何代次；
# 调用者使用自己的 `POPULATION_NAME`；或者在预览运行中，其隔离注册表不会在此名称下保存任何内容。

# %% tags=["results"]
if len(plan.expected_prediction_hashes) != checkpoint_schedule.height * len(labels):
    raise RuntimeError("the plan does not cover every declared epoch checkpoint on every label")
population_name = POPULATION_NAME or f"{CASE_STUDY_ID}:{'+'.join(labels)}:tcn"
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
catalog = execution.catalog_rows.sort("label", "checkpoint_value")
if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("partial TCN checkpoints cannot pass to backtesting")
for label in labels:
    published = catalog.filter(pl.col("label") == label).get_column("checkpoint_value").to_list()
    if published != checkpoint_schedule["value"].to_list():
        raise RuntimeError(f"catalog checkpoints for {label} differ from the resolved request")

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
# <a id="reload-the-fitted-state"></a>
#
# ## 重新加载拟合状态
#
# 相同调用会验证已保存的权重，并返回相同的预测身份。待所有特征族完成后，再由 `12_model_analysis`
# 比较不同模型族。

# %% tags=["results"]
replayed = plan.run()
if set(replayed.catalog_rows.get_column("prediction_hash")) != set(
    catalog.get_column("prediction_hash")
):
    raise RuntimeError("TCN checkpoint reload changed the prediction population")

if population is not None:
    population.require_complete()
    print(f"Official prediction population: {population.hash}")
else:
    print("Preview sequence checkpoints remain outside official comparisons.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 可用性由已声明日频下的连续观测定义。
# - 验证折的初始化只使用此前可观测的行，不会纳入训练目标。
# - 每个已保存的训练轮次检查点都可供回测阶段使用。
