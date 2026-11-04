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
# <a id="tabm-on-the-funding-panel-and-what-a-network-adds-that-a-tree-does-not"></a>
#
# # 在资金费率面板上使用 TabM：神经网络能补充树模型无法表示的内容
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 与本 notebook 读取的是同一设计矩阵：每个永续合约在每个结算时点一行，每个特征一列，表格本身没有说明行在时间上有序。不同模型能表示的关系不同。带惩罚的线性模型为每个特征分配一个系数，可以在近似重复的列之间分摊权重。树集成模型可以表示交互——在其他特征所定义的区域内评估某个特征的条件效果——但每次分裂只能选择一列；而此处多列包含的信息几乎相同，因此具体选中哪一列近似于任意选择。
#
# 在同一张表上，神经网络以第三种方式回答相同问题。第一层对所有特征加权求和，因此与线性模型一样，无需在相关列中择一；后续非线性层则允许这些加权和组合成线性模型无法表示的交互。这是此处拟合神经网络的理由，而非对神经网络的一般偏好：前两个 notebook 中彼此冲突的两项特性，在这种架构中并不明显矛盾。
#
# **TabM 是集成模型，而集成正是其设计重点。**将多个独立初始化的网络预测取平均，是减少表格神经网络拟合波动的常见方法，但通常需要训练多个网络。TabM 大部分计算只训练一次。所有成员共享一个两层主干；每个成员只拥有一个向量，向量中每个隐藏单元对应一个数值，用于逐元素缩放主干输出，此外还有各自的最终线性层。成员预测值再取平均。因此，`n_members: 4`、`hidden_dim: 64` 的配置是在一个主干上增加四个小向量和四个输出层，而非训练四个完整网络；这也是成员数可以比网络宽度提高得更多的原因。
#
# **本 notebook 会拟合四个已声明标签中的三个，其中两个不是收益标签。**`fwd_ret_8h` 是回归目标；`fwd_dir_8h` 是其符号，用于二分类；`fwd_dir_8h_3c` 还增加了一个表示变动小到不足以交易的平盘类别，因此是三分类，并且有意不均衡，因为大多数结算时点的变动都很小。分类请求需要解析的内容多于回归请求：需按折拟合类别权重以修正不平衡，因为类别比例取决于各折自身训练窗口，而非整个面板。它还需解析一个*连续*评估目标，使分类器排序能与其试图预测符号的收益本身比较，而非与离散标签比较。
#
# **神经网络在每个 epoch 都有可评估状态**，类似提升模型每次迭代后的状态，而线性模型没有。一个 epoch 表示完整遍历一次训练行。这些配置训练 200 个 epoch，并每 25 个 epoch 保存一次权重，因此每个配置会产生 8 个可评分模型，而非 1 个，且每个模型都会单独登记。下游应统计配置数乘以检查点数，而不只是配置数。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明权重共享集成模型的成员共享什么、各自保留什么，以及为何 *k* 个成员的成本远低于 *k* 个独立网络。
# - 区分回归、二分类和多分类请求，并说明拟合前各自还需解析什么。
# - 解释类别权重为何按折拟合而非基于整个面板拟合一次，以及在各折间沿用同一组权重会产生什么问题。
# - 从已声明配置中读取 epoch 计划，并计算一次运行会为该配置发布多少个可评分模型。
# - 说明模型目录标识为何除了绑定模型和随机种子外，还必须绑定设备策略。
#
# **书中参考：**第 18 章，表格数据深度学习。
#
# **前置条件：**[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折。规范运行使用 CUDA；持续集成中的缩减运行不使用 CUDA。
#
# **写入内容：**每个配置写入一次训练运行，每个检查点写入一套完整验证预测，并归入命名模型集合。该集合由 [`13_backtest`](13_backtest.ipynb) 读取，并依据验证回测 Sharpe 进行选择。**此处不进行任何排序或选择**；下方打印的数值不会决定本案例研究最终使用哪个模型。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    OFFICIAL_POPULATION,
    declared_contracts,
    freeze_official_model_population,
    model_request_catalog,
    open_study,
    plan_model_catalog,
    plan_specs,
    run_model_plan,
)
from case_studies.research import SUPERSEDES_LIVE, supersedes_for_run

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
# 此运行意图延续以案例级官方模型集合名称发布的沿革。`SUPERSEDES_LIVE` 可表达这一意图，而无需硬编码哈希；该哈希会在每次发布时由登记表更新。`supersedes_for_run` 会根据登记表解析沿革，并在干净克隆或预览运行中不提供该值。
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 这里对本 notebook 自己的检查点模型集合作同样声明；它属于独立沿革，重新拟合时可以更新其中一个集合，而不改变另一个。
SUPERSEDES_MODEL_POPULATION: str = SUPERSEDES_LIVE
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABELS = ALL_LABELS
PREVIEW_REDUCTIONS = {}
OVERRIDES = {"class_weight": "balanced", "device": "cuda"}

# %% [markdown]
# <a id="1-resolve-targets-imbalance-policy-and-checkpoints"></a>
#
# ## 1. 解析目标、类别不平衡策略与检查点
#
# 下方不会拟合任何模型。目录会将每个已声明配置与各标签组合，解析为带有标识的请求；随后表格会列出各请求实际执行的内容。其中有三个字段尤其值得注意。
#
# `task` 说明这三个标签为何不能互换。回归请求针对 `fwd_ret_8h` 最小化平方误差；二分类请求拟合收益符号；三分类请求则在中间加入平盘区间。它们是在相同特征上执行的不同目标，因此跨目标比较的是各模型被要求完成的任务，而非简单比较优劣。
#
# 回归请求的 `class_weights` 为空，另外两个分类请求则有值，并且按**每折**解析。平盘结算的比例取决于具体训练窗口，而非整个面板：加密货币资金费率状态会持续较长时间，覆盖平静时期的折与覆盖波动时期的折，类别比例不同。若在整个面板上只计算一次权重，每一折的校正就会部分使用其他折的数据。
#
# `checkpoint_schedule` 决定每个配置会生成多个可评分模型。应从此表读取 epoch 数量和间隔，而非直接查看配置文件，因为运行遵循的是冻结后的规格。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
official_population = (
    freeze_official_model_population(
        study,
        supersedes=supersedes_for_run(
            study,
            population_name=OFFICIAL_POPULATION,
            declared=SUPERSEDES_POPULATION or None,
            execution_tier=EXECUTION_TIER,
        ),
    )
    if EXECUTION_TIER == "canonical"
    else None
)
requests = model_request_catalog("tabular_dl", labels=LABELS, config_prefix="tabm")
requests

# %% tags=["results"]
plan = plan_model_catalog(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides=OVERRIDES,
    preview_reductions=PREVIEW_REDUCTIONS,
)
# 任务语义和类别不平衡处理都是已解析的输入，因此应从冻结规格读取，而非在此重复声明配置文件中的内容。
resolved_tasks = [spec["computation"]["task"] for spec in plan_specs(plan)]
resolved_contracts = declared_contracts(plan).with_columns(
    pl.Series("metrics", [task.get("metrics", []) for task in resolved_tasks]),
    pl.Series("imbalance", [task.get("imbalance") for task in resolved_tasks]),
)
resolved_contracts.select(
    "label",
    "config_name",
    "task",
    "continuous_eval_label",
    "imbalance",
    "metrics",
    "checkpoint_value",
    "eligible_rows",
    "training_hash",
)

# %% [markdown]
# 在首次拟合前就会记录案例级完整模型集合，因此某个成员之后即使训练失败，也不会从已声明集合中悄然消失。本 notebook 生成其中一个切片，而该切片必须属于完整声明范围。

# %% tags=["results"]
if official_population is not None:
    outside = set(plan.expected_prediction_hashes) - set(official_population.members)
    if outside:
        raise RuntimeError(
            f"{len(outside)} declared checkpoints lie outside the official model population"
        )

# %% [markdown]
# <a id="2-execute-and-validate-the-fitted-state-population"></a>
#
# ## 2. 执行并验证拟合状态模型集合
#
# 每个配置都会在每一折上拟合；每个检查点 epoch 的权重都会连同摘要一并保存，每个检查点也会登记一套完整验证预测。只有摘要匹配时才会复用缓存的拟合状态，因此恢复运行时不会悄然接着使用已因代码变更而失效的权重。
#
# 完整性检查是实质性检查。预测集只有覆盖其交叉验证折声明的每个验证键时才算完整。覆盖了大部分键的预测集并非只是表现稍差，而是基于不同样本；若将其与完整预测集一同送入回测，就会比较两个在不同数据上评估的模型。运行会报错而不会发布不完整集合，这才是正确行为：此处明确失败只需重跑，若静默通过则会造成下游无法发现的错误比较。

# %% tags=["results"]
execution = run_model_plan(
    plan,
    supersedes=supersedes_for_run(
        study,
        population_name="crypto-tabm-validation-predictions-v1",
        declared=SUPERSEDES_MODEL_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
    population_name="crypto-tabm-validation-predictions-v1"
    if EXECUTION_TIER == "canonical"
    else None,
)
catalog = execution.catalog_rows.sort("label", "config_name", "checkpoint_value")
if (
    catalog.height != len(plan.expected_prediction_hashes)
    or catalog.filter(~pl.col("complete")).height
):
    raise RuntimeError("TabM fitted-state or prediction population is incomplete")
catalog.select(
    "label",
    "config_name",
    "task",
    "checkpoint_kind",
    "checkpoint_value",
    "training_hash",
    "prediction_hash",
    "complete",
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **集成几乎不增加成本，这正是其设计目的。**四个成员共享一个两层主干，每个成员仅有一个逐单元缩放向量和一个最终线性层。通常需要训练四个网络才能得到更稳定的表格神经网络结果；此处只需增加四个小张量，因此成员数是较廉价的调节项，而隐藏层宽度不是。
# - **任务语义和类别不平衡处理属于已解析输入，而非 notebook 约定。**最小化什么目标、如何校正某折的类别不平衡，都从冻结规格中读取。若在 notebook 代码中自行决定，两个声明相同配置的运行可能产生不同结果，却具有相同标识。
# - **类别权重应按折确定，而非按整个面板确定。**若基于完整历史拟合一次权重，每个折都会带入部分来自其他折、而本不应看到的数据所估计的校正项。
# - **候选模型数量按“配置数 × 检查点数”计算。**每个配置有八个可评分模型，并分别登记。若将其中最佳者报告为单个模型的分数，就等于报告八次取样中的最大值；正确处理选择偏差的步骤在 [`13_backtest`](13_backtest.ipynb)，而非此处。
# - **模型身份必须绑定设备策略，而不只是模型和随机种子。**GPU 内核会改变浮点归约顺序，因此同一权重和同一数据在不同设备上也可能产生略有差异的数值。将设备策略纳入标识，可避免将不同算术路径产生的结果直接比较。
# - **限制因素是只有两个折，而非模型架构。**与本案例研究的其他模型系列一样，可用的永续合约资金费率历史较短；再大的模型容量也无法弥补这一点。
