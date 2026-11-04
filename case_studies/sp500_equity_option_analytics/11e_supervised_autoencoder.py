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
# <a id="option-analytics-the-factor-model-that-is-allowed-to-see-the-target"></a>
#
# # 期权分析：允许模型看到目标的因子模型
#
# 到目前为止，该模型族中的每个模型都没有使用一项信息：远期收益。PCA、IPCA 和条件自编码器都通过重构面板中已经实现的收益来拟合；[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 则依据无套利矩条件拟合。这些目标函数都没有提及 notebook 用于评分的远期收益，因此 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 可以不断改善横截面重构效果，而 IC 却未必随之提高。
#
# **监督式自编码器将远期收益加入自编码器的损失函数。**瓶颈层仍需描述横截面，现在还必须进行预测。本 notebook 关注的就是这一思路。
#
# 但这并不是与 [`11c`](11c_conditional_autoencoder.ipynb) 的受控比较；阅读结果前应先看清预设。两者使用相同的特征、折、标签和轮次安排，除损失函数外还有三项差异：此处瓶颈有 96 个因子，而另一模型的规模与 IPCA 的 5 个因子相当；编码器分别为 `(896, 448, 448, 256)` 和 `(32,)`；学习率分别为 1e-4 和 1e-3。因此，[`13_model_analysis`](13_model_analysis.ipynb) 中两行的差距不能只归因于监督信号。训练日志中的 `sae (K=5)` 同样容易造成误解：`run_sae_fold` 会直接丢弃 `n_factors`，真正决定宽度的是 `bottleneck_dim`。
#
# **它是该模型族中最容易过拟合的模型，原因也正是它最有能力拟合。**重构目标是一种约束——它要求瓶颈层解释共同变动，无论这是否有助于预测。加入目标会沿着评分指标的方向放松约束；而这只发生在一个已经被反复查看的横截面、两个折上。这种放松能否在验证集上带来收益，正是下方表格要衡量的问题。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明该模型与条件自编码器之间的四项差异，并解释为何比较只关注其中一项。
# - 解释为何监督因子模型意味着约束更弱，而非获得了更多信息。
# - 将一对 notebook 作为受控比较来阅读，并说明控制了哪些变量。
# - 说明为何此处验证 IC 更高并不能确定监督是否带来了帮助。
#
# **书中参考**：第 14 章第 14.4 节（自编码器因子模型）和第 14.5 节（监督信号改变了瓶颈的什么性质）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍了该模型族；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 是本 notebook 的无监督对照模型。
#
# **写出内容**：每个标签对应一次训练运行和十套完整验证预测（每个检查点一套），记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入以该模型命名的模型群组。模型族拆分到五个 notebook 中，因此每个 notebook 发布自己的模型群组，而不是共享同一个群组。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 则依据验证回测夏普率进行选择。**选择在该 notebook 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析监督式自编码器模型群组。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
    population_supersedes,
    primary_label,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "9d91aafd2b10"
DEVICE: str = ""

MODEL_NAME = "sae"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11e_supervised_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 选择哪些标签，以及配置说明了什么
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会被拟合；下方单元格会读取实际有哪些标签，而不在此写死一个标签数，因为模型族一旦声明第六个标签，这个数字就会过时。名称的含义需要由文字说明：`fwd_ret_5d` 是决策日期之后五个交易日的股票总收益；`fwd_ret_10d` 是相同定义下十个交易日的收益；`fwd_ret_risk_adj_5d` 则是五日收益除以其自身离散程度的度量。只声明在线性和梯度提升菜单中的 `fwd_dir_*` 分类标签在此缺席，而非被筛除。
#
# 标签在此处比该模型族中的任何其他模型都更重要。对其余四个模型而言，标签只决定预测依据什么评分；三个标签对应的拟合本身完全相同。此处标签*进入了目标函数*，因此这是三个不同的模型，而非同一个模型按三种方式读取。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 声明了 `n_factors: 5`、`n_epochs: 50` 和 `checkpoint_interval: 5`；条件自编码器的 `case_studies/config/cae/cae.yaml` 也声明了同样三个键，轮次安排确实相同。`n_factors` 则不同：`run_sae_fold` 会删除该参数，并从 `bottleneck_dim` 获取宽度；此处为 96，而条件自编码器为 5。因此，训练日志中的 `sae (K=5)` 不应被理解为因子数量。
#
# 案例研究可以在 `modeling.latent_factors.model_kwargs` 下、通过 `config/setup.yaml` 覆盖这些值，若有声明则以该值为准；此处声明了 `sae` 条目，其 `batch_size` 为 10,000 行。运行器本来就会使用该值——`run_sae_fold` 的默认值也是 10,000，这是 `run_cae_fold` 一直以来使用的值。声明这一参数的作用，是将其纳入训练身份的哈希，而不是从当前安装的运行器版本继承。这个值本身并不是对梯度估计方式的选择；真正作出的选择是启用分批，因为若没有传入批量大小，`SAEConfig.batch_size` 为 `None`，库会将其解释为在整个训练窗口上使用单个批次——此处约有 250,000 行，24 GB 显卡无法容纳。缩减运行还可通过 `PREVIEW_REDUCTIONS` 再次覆盖这些值；缩减会成为预览身份的一部分。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 会缩小拟合范围，因此缩减运行声明的成员集与规范模型群组不同。模型群组一经写出便不可变，所以此类运行必须使用自己的名称发布：否则在全新工作区中会将不完整快照登记为规范群组；若完整群组已存在，注册表则会拒绝写入。
#
# 此处的比较对象是该模型自身声明的行，而不是整个 `latent_factors` 目录。该模型族拆分到五个 notebook 中，每个 notebook 发布一个模型，因此完整目录的规模是本 notebook 所发布内容的五倍；若与完整目录比较，每次规范运行都会被报告为缩减运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs"></a>
#
# ### 本模型运行在哪个设备上
#
# `config/setup.yaml` 为潜在因子模型族声明了 CUDA。作出这一声明是因为设备属于哈希计算的一部分，而非附在计算旁的来源信息：若未声明设备值，库会回退到机器恰好可用的设备，训练身份就会变成主机的属性。[`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 会将设备覆盖为 `cpu`，因为它们的运行器使用 numpy 和 scipy，完全不接收设备参数。此处是实际在所声明设备上训练的 torch 模型，因此沿用模型族的设备值，不传入覆盖项。
#
# 没有 GPU 的机器根本无法运行声明的设备，且库会拒绝替换设备：声明了 CUDA 但 CUDA 不可用时，潜在因子运行环境会抛出异常，而不是回退到 CPU，因为静默回退会改变拟合内容。`DEVICE` 指定此类运行所用的设备。它必须与 `POPULATION_NAME` 一同设置，因为它指定的设备属于训练身份：该运行生成不同的成员集，必须使用自己的名称发布，而不能写入声明所对应的模型群组。

# %%
overrides: dict = {"device": DEVICE} if DEVICE else {}
print(f"training device: {DEVICE or 'the family declaration in config/setup.yaml (cuda)'}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单条目会命名估计器、因子数量和轮次安排，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时具有收益和标签。**计划**会查明所有这些信息，以及每个训练和预测身份，而不进行拟合。需要核对四项：
#
# - **各行的 `feature_count` 和 `eligible_rows` 相同。**若某行不同，就表示该标签在与相邻行不同的样本上评估。*不同标签之间*这些值会不同，因为十日远期窗口比五日窗口更早结束。
# - **所有行的 `folds` 相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**，且不包含 2021 年留出期末端。
# - **`checkpoints` 为 10**，与 [`11c`](11c_conditional_autoencoder.ipynb) 完全一致，因此两个模型会在相同轮次检查。这样只统一了一个维度，并非受控比较：第 5 节列出了预设中未统一的三个方面。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
)
plan = plan_models(study, requests=requests)

planned_model_plan(plan).select(
    "label",
    "config_name",
    "task",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# 计划也会显示模型群组是否缺少成员。即使只拟合了少于菜单声明数量的标签，运行仍会打印 IC 表并登记已有行；它不会做的是报告这一缺口。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded supervised-autoencoder menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")
print(f"{len(plan.expected_training_hashes)} training identities")
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型群组
#
# `run_model_population` 会运行每个已计划的请求。对每项请求，它遍历各折，并在每折中：
#
# 1. 将每只股票的特征输入网络，为每只股票生成 `n_factors` 个暴露；
# 2. 求解因子收益，使其作用于这些暴露后，能够最好地重构训练窗口中已实现的收益；
# 3. 分别计算重构误差，*以及*相对于该折远期收益标签的误差，并将两者都反向传播至网络；
# 4. 对每个验证日期，将该日的特征输入拟合后的网络，进行预测。
#
# 第 3 步构成了它与 [`11c`](11c_conditional_autoencoder.ipynb) 的全部差异：后者第 3 步只包含前一种误差，不包含后一种。
#
# **本 notebook 传入的是 plan，而非已解析的请求；对这个模型族而言，这会改变计划表能显示什么，而不会改变拟合顺序。**线性模型、梯度提升和 TabM 适配器都提供批量运行器，可为多个配置准备一组折；潜在因子适配器没有这样的运行器，因此无论采用哪条路径，每个请求都会单独拟合。无论如何都没有可共享之处：本 notebook 针对三个标签发布同一个模型，而每个标签对应不同的行集合；在此处，目标函数也各不相同。传入 plan 会牺牲 `eligible_entities` 这一列的可见性，因为计算它需要资格键本身；上方的 `eligible_rows` 会随股票池变化，因此仍会执行该列原本支持的检查。
#
# **该调用发布的是一个模型群组**：具名且不可变的预测集列表，会在首次拟合前写定。此后其中每个成员都必须存在且完整，这样下游比较才有明确的对象。
#
# <a id="why-this-run-supersedes-a-population-rather-than-resolving-to-one"></a>
#
# ### 为何本次运行会取代一个模型群组，而非解析到现有群组
#
# 训练身份记录的是生成该结果的运行器所声明的*行为版本*，而非运行器源码的摘要。`case_studies/utils/latent_factors/versions.py` 保存这些版本字面值；其中 `sae` 的版本为 2，是因为 `run_sae_fold_with_library` 曾遗漏 `batch_size`，库便将缺失值解释为在整个训练窗口上使用单个批次——这是另一种计算，其结果不能复用。
#
# 本次声明要取代的那一代运行，处于该修复之后、版本文件建立之前：它在 2026-08-29 拟合时已经传入 `batch_size`，但那是在 `versions.py` 出现并记录此事实的数小时前，因此记录为 `sae/v1`。所以，这次重新拟合并非在修正一个结果，而是以代码库当前为该计算声明的版本重新登记同一计算；这使留出集重建流程能够运行到该配置。该流程会比较记录版本与当前版本，若不一致就拒绝继续。
#
# `population_supersedes` 决定是否提供声明的哈希。重新运行时会提供，因为该名称已经对应本次声明产生的代际；重新拟合时也会提供，因为该哈希指向当前生效的代际。读者在干净克隆上运行时不会提供：`run_log/` 被 git 忽略，不存在可取代的代际；调用者使用自己的 `POPULATION_NAME` 时也不会提供。


# %%
def catalog_labels(execution) -> int:
    """本次执行发布的不同标签数量，根据其目录行读取。"""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

# 不报告逐折计数：该模型族的运行器不提供此类计数；若显示两个零，会被误读为拟合失败。
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个身份都根据输入重新推导，注册表已经保存匹配的行，运行器因此返回存储结果而不重新拟合；所以在不作修改的情况下重跑本笔记本，只需付出读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。若要增加运行，应针对工作区打开研究对象；工作区持有自己的注册表与制品，并读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sae"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sae-v1")
# ```
#
# 若要更改自定义运行的瓶颈宽度或轮次安排，可编辑
# `case_studies/config/sae/sae.yaml`，或在 `modeling.latent_factors.model_kwargs.sae` 下的
# `config/setup.yaml` 中声明相应值，仅为本案例研究覆盖该预设；还需相应修改 `cae`，
# 否则两者就不再是受控比较。请注意选择哪种方式：所有声明了 `sae` 的案例研究共用该预设，
# 因此编辑它会改变它们各自的训练身份。无论采用哪种方式，结果都会作为新行登记在旧行旁边，
# 而非替换旧行。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每行对应一个标签和一个检查点。**信息系数**是在单个验证日期上，按模型预测排列的股票与按这些股票随后实现的收益排列的股票之间的秩相关。
#
# `ic_mean` **按折而非按日汇总**：先分别计算每折的平均 IC，再对各折等权平均（`latent_factors/cv.py` 中的实现以及 `registry/metrics.py` 都说明了这一口径）。若各折长度不同，按折平均与合并每日数据后计算的平均值会不同；此列采用前者。
#
# `ic_n_days` 表示产生有效相关系数的验证日期数，并决定哪些行可以相互比较。`auc_scored_against` 说明 AUC 列依据什么评分：回归行本身没有类别，因此会将其作为排序信号，针对已声明的对应方向标签评分；`fwd_ret_5d` 针对 `fwd_dir_5d` 评分，`fwd_ret_10d` 针对 `fwd_dir_10d` 评分。`fwd_ret_risk_adj_5d` 没有声明对应标签，因此没有 AUC；其中的 null 表示未计算，而非零。
#
# 已发布目录会与拟合前计划的模型群组进行核对，而不是与其自身行数核对；否则，成员缺失的运行只会报告一张较短的表，不会提供其他提示。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial supervised-autoencoder prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主要标签，则该标签排在最前。若子集运行不含该标签，则按实际拟合的
# 标签排序，而不会把缺席标签排在前面。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="where-each-labels-schedule-reached-its-highest-ic"></a>
#
# ### 各标签的训练安排在哪一轮达到最高 IC
#
# 每个标签有十个检查点，全部列成表格会有过多行，因此这里将每个标签缩减为验证 IC 最高的轮次。`epochs_above_zero` 统计十个检查点中 IC 为正的数量，可区分持续表现较弱的模型与只曾一次越过零点的模型。`ic_t` 是这些折均值之间的 t 统计量，而非按日序列计算的 Newey–West 统计量；注册表另行保存 `ic_t_hac`，后者才用于推断。无论如何，`ic_t` 都是诊断指标，而非选择规则：序列较短，多日收益重叠会使相邻日期之间存在依赖，而且案例研究运行到本 notebook 时，这些折已经被反复查看多次。
#
# **从十个检查点中读取最高值本身就是一种选择**，而且这在此处比 [`11c`](11c_conditional_autoencoder.ipynb) 更值得警惕。在 11c 中，目标函数从未看到目标标签，因此高检查点至少衡量的是拟合目标之外的内容。此处拟合的就是目标标签，且训练数据紧邻计算 IC 的验证拆分，所以十个检查点中的最高值最可能夸大模型表现。下游不会继承这一选择。

# %% tags=["results"]
by_label = (
    catalog.sort("ic_mean", descending=True)
    .group_by("label", maintain_order=True)
    .agg(
        peak_epoch=pl.col("checkpoint_value").first(),
        peak_ic=pl.col("ic_mean").first(),
        ic_t=pl.col("ic_t").first(),
        epochs_above_zero=(pl.col("ic_mean") > 0).sum(),
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").first(),
    )
    .sort("peak_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-supervision-does-to-the-schedule"></a>
#
# ### 监督信号如何影响训练安排
#
# 每个标签一条线，沿已发布的训练安排绘制，并共用一个坐标轴；图形形式与 [`11c`](11c_conditional_autoencoder.ipynb) 完全相同，因此可以并排比较两张图。坐标轴、训练安排和标签都相同：两张图之间的差异来自两个目标函数的差异，这是该模型族中唯一只控制到损失函数单一项的比较。

# %%
fig = go.Figure()
for label in ordered_labels:
    rows = catalog.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=rows.get_column("checkpoint_value").to_list(),
            y=rows.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS["blue"] if label == primary else COLORS["recede"]),
            marker=dict(color=COLORS["blue"] if label == primary else COLORS["recede"]),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_xaxes(title_text="Training epoch at which the checkpoint was published")
fig.update_layout(
    title="The same schedule, fitted against a loss that includes the target",
    height=460,
    width=860,
    margin=dict(t=90),
)
# 每条线的方向是当前数据帧中的事实，因此替代文本会统计这一点，
# 而不预先断言下一次运行未必重现的形态。
spans = "; ".join(
    f"{row['label']} spans {row['lo']:+.4f} to {row['hi']:+.4f}"
    for row in catalog.group_by("label")
    .agg(lo=pl.col("ic_mean").min(), hi=pl.col("ic_mean").max())
    .sort("label")
    .iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against the training epoch at which "
    "each checkpoint was published, one line per label on one axis, the primary target in dark "
    f"navy and the two variants in light slate, with a dashed zero line. Counted from the frame: "
    f"{spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **本 notebook 与 [`11c`](11c_conditional_autoencoder.ipynb) 并非受控配对，预设本身也表明了这一点。**两者使用相同的特征、折、标签、轮次安排和设备，拟合的面板连不平衡程度都相同——二者都报告 `ragged train=493/475, max_N=503`。它们有四项差异，而非一项：
#
# | | `11c` cae | `11e` sae |
# |---|---|---|
# | 瓶颈层 / 因子数 | 5 | 96 |
# | 隐藏单元 | `(32,)` | `(896, 448, 448, 256)` |
# | 学习率 | 1e-3 | 1e-4 |
# | 损失函数 | 重构 | 重构 + 远期收益 |
#
# 因此，[`13_model_analysis`](13_model_analysis.ipynb) 中两行的差距不能归因于监督信号。若那样解读，就会把 19 倍宽的瓶颈层和四层编码器本身可能带来的效果归功于一个损失项。要使这组比较受控，就必须匹配这三个架构参数；这需要修改预设和两个模型群组的身份，而非改写本段文字——因此此处明确指出这一点，不将其当作已解决的问题。
#
# **监督因子模型会减弱约束，而非增加信息。**两个模型看到相同的特征；任何一方都没有看到另一方看不到的信息。改变的是瓶颈层必须擅长什么。重构要求瓶颈层解释共同变动，不管这是否有助于预测；正是这一要求阻止它追逐目标。因此，只有共同变动约束构成障碍时，移除它才可能有所帮助。
#
# **此处 IC 更高，并不能确定监督是否带来了帮助。**只有两个折、一个目标、一个因子数、一种架构，且没有跨随机种子的重复试验。两个区间重叠的数值之间存在差异，并不能证明目标函数有效；该模型族各 notebook 都说明了区间较宽的原因：验证窗口较短，多日收益彼此重叠。此比较的设计使问题可以回答，但不意味着本次运行已经回答了它。
#
# **十个检查点是对一次拟合的十次观察，而非十个候选模型。**发布它们是为了让 [`14_backtest`](14_backtest.ipynb) 能将完整训练安排纳入自己的搜索，并依据验证回测夏普率选择。若只从本 notebook 中读取最高 IC 并据此停止，就等于在成本和换手尚未纳入之前，根据衡量排序而非收益的指标作出选择。
#
# **已知局限。**只有两个折，其中一个在 2020 年验证；该年横截面的共同变动方式与样本中其他年份都不同，这对因子模型的影响比对监督模型更直接，而此模型两者兼具。重构项与预测项之间的权重采用库的默认值，此处既未声明、搜索，也未报告，因此“监督式”在此命名的是一个模型族，而实际只拟合了其中一个模型。因子数量和网络结构是预先声明而非选择得到的。IC 未针对重叠多日收益造成的序列相关性作调整，因此它是排序诊断指标，而非检验。训练具有随机性，因此重跑会复现相同身份，但结果小数点后三位未必相同。
#
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 会将该模型族发布的五个模型群组汇总到一张表中；[`12_causal_dml`](12_causal_dml.ipynb) 则离开预测，转而研究另一个问题：一个特征发生变化会怎样影响收益，而不是多个特征共同预测什么。
