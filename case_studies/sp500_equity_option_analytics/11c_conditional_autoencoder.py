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
# <a id="option-analytics-letting-a-network-decide-what-the-exposures-depend-on"></a>
#
# # 期权分析：让网络决定暴露取决于什么
#
# [`11a_pca`](11a_pca.ipynb) 仅根据收益面板估计暴露。
# [`11b_ipca`](11b_ipca.ipynb) 将每只股票的暴露设为其自身特征的线性函数，因此期权曲面首次进入模型。条件自编码器完整保留了后一种结构——暴露乘以因子收益，暴露是特征的函数——并将线性映射替换为神经网络。
#
# **因此，本 notebook 与 `11b_ipca` 之间的全部差异都在于一个映射的函数形式。**IPCA 将股票在因子 *k* 上的载荷视为其特征的固定加权和。条件自编码器则让网络根据这些特征生成载荷，因而载荷曲线可以弯曲：例如，载荷随隐含波动率上升到某一点后再下降，这在此处可以实现，而 IPCA 无法做到。其他部分——因子、折、标签以及预测的形成方式——都不变。
#
# **该模型通过重构而非预测来拟合，但二者的差异比这句话通常暗示的要小。**模型重构的面板就是标签面板：运行器会根据该成员配置的标签列填充收益矩阵，因此目标函数重构的正是该成员自身的标签——主要标签为 `fwd_ret_5d`，第 4 节表格中的另外两行则为 `fwd_ret_10d` 或 `fwd_ret_risk_adj_5d`。无论是哪一列，后续计算该成员 IC 时使用的都是同一列。因此，目标函数并未忽略目标标签；与完全不接触目标标签的情形相比，出现正 IC 并不那么令人意外。
#
# 重构与预测仍有区别，关键在于使用*哪些*收益，以及*如何*使用。拟合时，模型会同时看到训练窗口内的远期收益和相同日期的特征，并将二者压缩为少数因子；模型从未看到随后需要排序的验证日期。下方第 4 步的预测会将固定的因子均值应用于验证日期自身的暴露，这是目标函数从未优化、也无法优化的一种外推。因此，下方 IC 要回答的是：一个窗口横截面的紧凑描述能否迁移到下一个窗口？这是一个实质性问题，但先验判断并不乐观。*第 14 章*第 14.5 节说明了原因：横截面共同变动的方向，也是其承担*风险*的方向；风险因子并不必然是收益因子。
#
# **这是该模型族中第一个具有真实停止点的成员。**PCA 和 IPCA 是求解得到的：每折产生一个结果。本模型通过训练拟合，因此 `config/cae/cae.yaml` 声明 `n_epochs: 50` 和 `checkpoint_interval: 5`，拟合后每个标签会发布十套预测，而非一套。此处的检查点代表读者本可以作出不同选择的真实停止点，因此下方表格的轮次列包含十个不同取值。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明相较于 IPCA，条件自编码器改变了什么，又保留了什么。
# - 解释为何重构一个窗口并不等于预测下一个窗口，即使二者都按同一标签列衡量；并说明这对 IC 有何影响。
# - 将检查点安排理解为估计器的属性，而非调参旋钮。
# - 说明为何验证 IC 最高的轮次并不会因此自动入选。
#
# **书中参考**：第 14 章第 14.4 节（条件自编码器）和第 14.5 节（重构目标函数能够和不能保证什么）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍了该模型族；[`11b_ipca`](11b_ipca.ipynb) 是本 notebook 所推广映射的线性版本。
#
# **写出内容**：每个标签对应一次训练运行和十套完整验证预测（每个检查点一套），记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入以该模型命名的模型群组。模型族拆分到五个 notebook 中，因此每个 notebook 发布自己的模型群组，而不是共享同一个群组。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 则依据验证回测夏普率进行选择。**选择在该 notebook 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析条件自编码器模型群组。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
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
SUPERSEDES_POPULATION: str = ""
DEVICE: str = ""

MODEL_NAME = "cae"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11c_conditional_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 选择哪些标签，以及配置说明了什么
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会被拟合；下方单元格会读取实际有哪些标签，而不在此写死一个标签数，因为模型族一旦声明第六个标签，这个数字就会过时。名称的含义需要由文字说明：`fwd_ret_5d` 是决策日期之后五个交易日的股票总收益；`fwd_ret_10d` 是相同定义下十个交易日的收益；`fwd_ret_risk_adj_5d` 则是五日收益除以其自身离散程度的度量。只声明在线性和梯度提升菜单中的 `fwd_dir_*` 分类标签在此缺席，而非被筛除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/cae/cae.yaml` 声明了三个值。`n_factors` 是瓶颈层的宽度，也就是网络最多能用多少个共同变动来描述横截面。`n_epochs` 表示训练轮数，`checkpoint_interval` 表示每隔多少轮停止并发布检查点；因此二者共同规定模型在第 5、10、……、50 轮发布结果。
#
# 检查点间隔使本 notebook 的表格比 [`11a_pca`](11a_pca.ipynb) 更长。每个标签对应十个检查点，并不意味着此处有十个模型供选择；它表示一次训练运行在十个时点上的状态，全部都会发布，以便 [`14_backtest`](14_backtest.ipynb) 将整套轮次安排纳入自己的搜索，而不是继承按 IC 作出的选择。
#
# 案例研究也可覆盖这些值：在 `modeling.latent_factors.model_kwargs` 下、于 `config/setup.yaml` 中声明；若有声明，则以该值为准。此处的设置只为 `ipca` 和 `sdf` 声明了条目，因此条件自编码器使用预设值。缩减运行还可通过 `PREVIEW_REDUCTIONS` 再次覆盖；缩减值会成为预览身份的一部分。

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
# <a id="where-this-one-runs-and-why-the-familys-declaration-is-the-right-one-here"></a>
#
# ### 本模型运行在哪个设备上，以及为何模型族的设备声明适用于此处
#
# `config/setup.yaml` 为潜在因子模型族声明了 CUDA。作出这一声明是因为设备属于哈希计算的一部分，而非附在计算旁的来源信息：若未声明设备值，库会回退到机器恰好可用的设备，训练身份就会变成主机的属性。
#
# [`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 会将设备覆盖为 `cpu`，因为它们的运行器使用 numpy 和 scipy，完全不接收设备参数。此处是实际在所声明设备上训练的 torch 模型，因此沿用模型族的设备值，不传入覆盖项。因此，在没有 CUDA 的机器上运行会计算出不同结果，必须使用自己的名称发布——这说明设备声明按预期发挥作用，而非构成障碍。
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
# - **`checkpoints` 为 10**，这是从计划中读取的配置轮次安排，而非预先假定的值。
#
# `feature_count` 在此处的含义与 [`11a_pca`](11a_pca.ipynb) 中不同。在 PCA 中，它统计的是分解过程完全未使用的列；在此处，每列都是生成暴露的网络输入，因此它表示本 notebook 要推广的映射宽度。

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
        "the plan does not match the loaded conditional-autoencoder menu; "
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
# 1. 取出该折训练窗口内每只股票的特征，并输入网络，生成每只股票的 `n_factors` 个暴露；
# 2. 求解因子收益，使其作用于这些暴露后，能够最好地重构该窗口中本成员自身标签列的取值——第 4 节也会用同一列对其评分；
# 3. 将重构误差反向传播至网络，按声明的轮数重复训练，并依照检查点安排发布结果；
# 4. 对每个验证日期，将该日的特征输入拟合后的网络，得到暴露；再将这些暴露与训练窗口的平均因子收益相乘，进行预测。
#
# 第 4 步体现了条件化是否带来收益。训练结束后网络固定，但输入的是验证日期自身的特征——因此，如果某只股票的期权曲面在拟合与预测之间发生变化，它就会得到不同的暴露，而不需要重新拟合。这是 [`11a_pca`](11a_pca.ipynb) 所不具备、也无法获得的性质。
#
# **本 notebook 传入的是 plan，而非已解析的请求；对这个模型族而言，这会改变计划表能显示什么，而不会改变拟合顺序。**线性模型、梯度提升和 TabM 适配器都提供批量运行器，可为多个配置准备一组折；潜在因子适配器没有这样的运行器，因此无论采用哪条路径，每个请求都会单独拟合。无论如何都没有可共享之处：本 notebook 针对三个标签发布同一个模型，而每个标签对应不同的行集合。传入 plan 会牺牲 `eligible_entities` 这一列的可见性，因为计算它需要资格键本身；上方的 `eligible_rows` 会随股票池变化，因此仍会执行该列原本支持的检查。
#
# **该调用发布的是一个模型群组**：具名且不可变的预测集列表，会在首次拟合前写定。此后其中每个成员都必须存在且完整，这样下游比较才有明确的对象。


# %%
def catalog_labels(execution) -> int:
    """本次执行发布的不同标签数量，根据其目录行读取。"""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 不报告逐折计数：该模型族的运行器不提供此类计数；若显示两个零，会被误读为拟合失败。
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 并非零。每个身份都会根据输入重新推导；注册表中已有匹配的行，因此运行器会返回已存储的结果，而不会重新拟合——所以不作修改地重跑本 notebook，成本只有读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行，请在工作区中打开该研究；工作区会有自己的注册表和产物，并读取相同的标签与特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["cae"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-cae-v1")
# ```
#
# 若要更改自定义运行的瓶颈宽度或轮次安排，可编辑 `case_studies/config/cae/cae.yaml`，或在 `modeling.latent_factors.model_kwargs.cae` 下的 `config/setup.yaml` 中声明相应值，仅为本案例研究覆盖预设。请注意选择哪种方式：所有声明了 `cae` 的案例研究共用该预设，因此编辑它会改变它们各自的训练身份。无论采用哪种方式，结果都会作为新行登记在旧行旁边，而非替换旧行。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余内容。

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
    raise RuntimeError(
        "a partial conditional-autoencoder prediction set cannot pass to backtesting"
    )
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
# 每个标签有十个检查点，全部列成表格会有过多行，因此这里将每个标签缩减为验证 IC 最高的轮次。另有两列用于防止过度解读该数值。`epochs_above_zero` 统计十个检查点中 IC 为正的数量，可区分持续表现较弱的模型与只曾一次越过零点的模型。`ic_t` 是这些折均值之间的 t 统计量，而非按日序列计算的 Newey–West 统计量；注册表另行保存 `ic_t_hac`，后者才用于推断。无论如何，`ic_t` 都是诊断指标，而非选择规则：序列较短，多日收益彼此重叠会使相邻日期存在依赖，而且案例研究运行到本 notebook 时，这些折已经被反复查看多次。
#
# **从十个检查点中读取最高值本身就是一种选择**；若不说明这一点就直接报告，会夸大模型的表现。这里展示最高值，是因为训练安排的整体形态才值得观察；下游不会继承这一选择。

# %% tags=["results"]
by_label = (
    catalog.sort("ic_mean", descending=True)
    .group_by("label", maintain_order=True)
    .agg(
        best_epoch=pl.col("checkpoint_value").first(),
        best_ic=pl.col("ic_mean").first(),
        ic_t=pl.col("ic_t").first(),
        epochs_above_zero=(pl.col("ic_mean") > 0).sum(),
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-training-longer-does-to-the-ranking"></a>
#
# ### 延长训练会如何影响排序
#
# 每个标签用一条线表示已发布的训练安排，并共用一个坐标轴。重构目标改善时，并没有理由认为 IC 也会提升；这张图正好可以检验这一预期是否成立：若曲线无趋势地波动，就说明模型的拟合效果与实用性彼此无关，这是一个发现，而非失败。共用坐标轴使标签间差距清晰可读，而不是让各个面板分别填满坐标范围。

# %%
fig = go.Figure()
for index, label in enumerate(ordered_labels):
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
    title="Reconstructing the panel better does not order the forward return better",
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
# **唯一变化的是映射，因此与 `11b_ipca` 的比较是干净的。**因子、折、标签和预测构造都相同。[`13_model_analysis`](13_model_analysis.ipynb) 中两行之间的差异只归因于线性映射与网络映射之别，不涉及其他因素；这种情况比听起来少见，也正是该模型族如此拆分的原因。
#
# **重构一个窗口并不等于预测下一个窗口；轮次图会将这一注意事项转化为可测量的问题。**训练过程按设计会降低训练窗口上的重构误差，而且重构的正是计算 IC 所用的那一列——因此，这并不是两个互不相关的数值碰巧一致。降低一个窗口上的误差是否会提高下一个窗口的 IC，是需要实证回答的问题；训练安排会直接给出答案。*第 14 章*第 14.5 节说明了为何答案通常是否定的。
#
# **比 IPCA 容量更大，不代表信息比 IPCA 更多。**网络看到的特征与线性映射完全相同。它能表示更多由这些特征构成的函数，但只有在真实关系属于 IPCA 无法表示的函数时，这才有帮助。否则，额外容量会在训练窗口中找到无法延续到验证窗口的结构——这是常见的取舍；由于两个窗口共享同一目标，这种情况更容易发生而非更难，因为额外容量被用来更精确地拟合训练窗口自身的远期收益。
#
# **十个检查点是对一次拟合的十次观察，而非十个候选模型。**发布它们是为了让 [`14_backtest`](14_backtest.ipynb) 能将完整训练安排纳入自己的搜索，并依据验证回测夏普率选择。若只从本 notebook 中读取最高 IC 并据此停止，就等于在成本和换手尚未纳入之前，根据衡量排序而非收益的指标作出选择。
#
# **已知局限。**只有两个折，其中一个在 2020 年验证；该年横截面的共同变动方式与样本中其他年份都不同。由于因子模型估计的正是共同变动，这对因子模型的影响比对监督模型更直接。因子数量和网络结构都是预先声明而非选择得到的，此处也未测试其他设置能否更好地排列横截面；这需要进行搜索，而本 notebook 的设计目的正是避免依据验证 IC 搜索。IC 未针对重叠多日收益造成的序列相关性作调整，因此它是排序诊断指标，而非检验。与前两个求解得到的模型不同，训练具有随机性；因此，在不同硬件上重跑会复现相同身份，但结果的小数点后三位未必相同。
#
# **下一步**：[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 将舍弃本 notebook 与 IPCA 共有的两阶段结构。它不再先估计暴露、再将因子收益应用于暴露，而是直接根据无套利矩条件估计定价核；这提出了关于横截面本质的另一种解释，而非仅改变同一模型的函数形式。
