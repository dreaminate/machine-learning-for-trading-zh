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
# <a id="option-analytics-pricing-the-cross-section-instead-of-describing-it"></a>
#
# # 期权分析：为横截面定价，而非描述横截面
#
# 前面三个 notebook 采用相同结构：先估计暴露，再估计因子收益，然后相乘。[`11a_pca`](11a_pca.ipynb) 从收益面板中取得暴露；[`11b_ipca`](11b_ipca.ipynb) 将暴露设为特征的线性函数；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则用网络表示该函数。三者回答的都是*这个横截面如何共同变动*。
#
# **随机贴现因子提出了不同的问题，答案也不是因子结构。**它要找出一个乘到每项资产收益上的随机变量，使所有资产都能得到正确估值——无套利理论指出这样的变量必须存在。直接估计这个对象，意味着之后没有因子收益历史可交给预测器；因此，此处不是简化了两阶段结构，而是完全没有采用该结构。
#
# **该模型通过对抗式训练拟合，因此轮次安排与同组模型不同。**一个网络提出贴现因子；第二个网络构造投资组合，使第一个网络对其定价误差最大。训练交替进行：贴现因子网络针对当前对手改进，对手网络则针对当前贴现因子改进。因此，配置声明了三个不同预算，而非单一的 `n_epochs`；发布的检查点编号将两个不同阶段的训练轮次合并到一个坐标轴上，第 1 节会说明具体方式。
#
# **它也是该模型族中唯一读取横截面之外信息的成员。**适配器只会为 `sdf` 解析宏观面板，不会为其他模型解析；因此，贴现因子所依赖的状态变量既包括宏观环境，也包括每只股票自身的期权曲面。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明随机贴现因子要估计什么，以及为何它不是因子模型。
# - 解释训练中的对抗机制，以及声明的三个预算分别控制什么。
# - 阅读将两个训练阶段合并到一个坐标轴上的检查点列：无条件阶段的轮次按原值发布，条件阶段的轮次则发布为无条件预算加该轮次。
# - 说明为何库根据验证集选出的状态会被计算后丢弃，而不会发布；并说明若其中某个状态进入模型群组，会产生什么问题。
#
# **书中参考**：第 14 章第 14.6 节（随机贴现因子，以及 Chen、Pelger 和 Zhu 于 2021 年提出的对抗式估计器）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍了该模型族，并说明每个 notebook 发布其中哪一个成员。
#
# **写出内容**：每个标签和每个检查点对应一套完整验证预测，并有每标签一次训练运行；记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入以该模型命名的模型群组。模型族拆分到五个 notebook 中，因此每个 notebook 发布自己的模型群组，而不是共享同一个群组。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 则依据验证回测夏普率进行选择。**选择在该 notebook 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析 SDF 模型群组。"""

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

MODEL_NAME = "sdf"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11d_stochastic_discount_factor",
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
# <a id="three-budgets-and-one-checkpoint-axis-across-two-phases"></a>
#
# ### 三种预算，两个阶段共用一个检查点坐标轴
#
# `case_studies/config/sdf/sdf.yaml` 声明 `n_epochs_unc: 256`、`n_epochs_moment: 64` 和 `n_epochs_cond: 1024`。训练分阶段进行：无条件阶段针对整个横截面拟合贴现因子；矩条件阶段拟合对抗网络；条件阶段则使用可用的状态变量重新拟合贴现因子。`checkpoint_epochs: [256, 512, 768, 1024]` **在每个阶段内**应用。
#
# 发布的检查点编号在两个阶段间使用同一个整数坐标轴，因此库会在标注条件阶段的检查点时加上无条件阶段的预算：条件阶段第 *e* 轮会以 `256 + e` 发布。无条件阶段只有 256 轮，所以其中恰好包含一个计划检查点。
#
# **库还会为每次拟合保留四个并非训练轮次的状态，但它们都不会发布。**它会在每个阶段捕获验证损失最低的状态和验证夏普率最高的状态。统一标记方式将它们映射到零和负整数，以便在一个坐标轴上表示两个训练阶段；但决定登记内容的安排只根据实际训练轮次构建，因此这四个状态会被计算后丢弃。第 5 节会说明为何这样处理是合适的，也会说明它们映射到的坐标轴仍有陷阱。
#
# `config/setup.yaml` 会重新声明 `checkpoint_epochs`，并将其放在 `modeling.latent_factors.model_kwargs.sdf` 下，同时列出 `beta_checkpoint_epochs` 和 `beta_default_checkpoint`；后两者控制另一个将拟合出的贴现因子转换为个股信号的输出头。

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
# <a id="the-device-and-the-one-input-that-comes-from-outside-the-cross-section"></a>
#
# ### 设备，以及来自横截面之外的唯一输入
#
# `config/setup.yaml` 为潜在因子模型族声明了 CUDA。作出这一声明是因为设备属于哈希计算的一部分，而非附在计算旁的来源信息：若未声明设备值，库会回退到机器恰好可用的设备，训练身份就会变成主机的属性。[`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 会将设备覆盖为 `cpu`，因为它们的运行器完全不接收设备参数；此处则是实际在所声明设备上训练的 torch 模型，因此不传入覆盖项。
#
# 适配器会为 `sdf` 解析宏观面板，并在解析请求时拒绝其他所有潜在因子模型使用该面板。宏观数据会与特征一起纳入请求哈希，因此宏观面板不同的运行具有不同的训练身份，而不是同一模型使用了略有差别的输入。
#
# 没有 GPU 的机器根本无法运行声明的设备，且库会拒绝替换设备：声明了 CUDA 但 CUDA 不可用时，潜在因子运行环境会抛出异常，而不是回退到 CPU，因为静默回退会改变拟合内容。`DEVICE` 指定此类运行所用的设备。它必须与 `POPULATION_NAME` 一同设置，因为它指定的设备属于训练身份：该运行生成不同的成员集，必须使用自己的名称发布，而不能写入声明所对应的模型群组。

# %%
overrides: dict = {"device": DEVICE} if DEVICE else {}
print(f"training device: {DEVICE or 'the family declaration in config/setup.yaml (cuda)'}")
print("macro context: resolved by the adapter for sdf, and hashed into the request")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单条目会命名估计器、因子数量和三个轮次预算，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时具有收益和标签。**计划**会查明所有这些信息，以及每个训练和预测身份，而不进行拟合。需要核对四项：
#
# - **各行的 `feature_count` 和 `eligible_rows` 相同。**若某行不同，就表示该标签在与相邻行不同的样本上评估。*不同标签之间*这些值会不同，因为十日远期窗口比五日窗口更早结束。
# - **所有行的 `folds` 相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**，且不包含 2021 年留出期末端。
# - **`checkpoints` 大于** `checkpoint_epochs` 声明的四个条目数，因为两个训练阶段都使用该列表；条件阶段的轮次还会加上无条件阶段的预算后发布。此处直接读取该值，而不是从配置中推断。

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
        "the plan does not match the loaded SDF menu; "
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
# 1. 使用固定的一组工具变量，在训练窗口上拟合贴现因子网络——无条件阶段；
# 2. 拟合对抗网络，找出当前贴现因子定价误差最大的投资组合——矩条件阶段；
# 3. 使用状态变量和宏观面板作为输入，针对该对抗网络重新拟合贴现因子——条件阶段，并按检查点安排捕获状态；
# 4. 拟合一个单独的输出头，将贴现因子转换为个股信号，再将其应用于验证窗口的特征。
#
# 第 4 步使输出能够与其他四个 notebook 比较。贴现因子本身是投资组合权重，而非收益预测；输出头将其转换为可与远期收益排序比较的数值。这一转换是在估计器之上增加的建模选择，也正是 SDF 行能够与 PCA 行出现在同一张表中的原因。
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
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sdf"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sdf-v1")
# ```
#
# 若要更改自定义运行的预算或检查点安排，可编辑 `case_studies/config/sdf/sdf.yaml`，或在 `modeling.latent_factors.model_kwargs.sdf` 下的 `config/setup.yaml` 中声明相应值，仅为本案例研究覆盖预设——本案例已通过这一方式设置 `checkpoint_epochs`。请注意选择哪种方式：所有声明了 `sdf` 的案例研究共用该预设，因此编辑它会改变它们各自的训练身份。无论采用哪种方式，结果都会作为新行登记在旧行旁边，而非替换旧行。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余内容。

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
# 每个已发布的 `checkpoint_value` 都必须是正轮次；若不是，下方单元格就会拒绝该目录。四个由验证集选出的状态被映射到零和负整数，因此若此处出现非正值，就表示其中一个状态进入了注册表；它随后会与并非通过查看该验证集选出的训练轮次，竞争验证 IC 和后续的验证夏普率。
#
# **该检查是针对本模型群组的不变量核对，而非对检查点定义的检验。**只有
# 当该目录仅含一个模型族、且其训练安排按定义都是正轮次时，这项检查才安全。第 5 节禁止在跨模型族的模型群组中使用同一表达式，原因也正是使它在此处安全的事实：零对不同估计器有不同含义。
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

if catalog.filter(pl.col("checkpoint_value") <= 0).height:
    raise RuntimeError("a validation-chosen SDF state reached the published population")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial SDF prediction set cannot pass to backtesting")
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
# <a id="where-the-schedule-went"></a>
#
# ### 训练安排映射到的轮次
#
# 每个标签一条线，横轴为已发布的轮次编号。上表中的 `ic_t` 是基于每日 IC 序列计算的 Newey–West HAC 统计量；它是诊断指标，而非选择规则，因为序列较短，多日收益重叠会使相邻日期之间存在依赖，而且案例研究运行到本 notebook 时，这些折已被反复查看多次。共用坐标轴让标签间差距清晰可读，而不是让每个面板各自铺满坐标范围。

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
fig.update_xaxes(title_text="Published checkpoint (unconditional epochs, then 256 + conditional)")
fig.update_layout(
    title="An adversarial fit does not settle onto one stopping point",
    height=460,
    width=880,
    margin=dict(t=90),
)
# 每条线的取值范围是当前数据帧中的事实，因此替代文本会统计这一点，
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
    "Line chart of mean validation information coefficient against the published checkpoint number, "
    "one line per label on one axis, the primary target in dark navy "
    f"and the two variants in light slate, with a dashed zero line. Counted from the frame: {spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **这是该模型族中唯一不估计因子结构的 notebook**，因此它在 [`13_model_analysis`](13_model_analysis.ipynb) 中的行，不能像其余模型彼此比较那样与同组模型比较。PCA、IPCA 和条件自编码器只在一个映射上不同。SDF 则估计不同的对象；将贴现因子转换为个股信号的输出头，是估计器与 IC 之间额外增加的一项建模选择。
#
# **库根据验证集挑选的四个状态不会进入模型群组，这正是要点所在。**若某个条目的定义就是“验证夏普率最高的轮次”，再将它放入按验证夏普率评判的竞赛中，它必然会获胜；获胜数值是从多次尝试中取最大值，却被当成单一结果报告。若它获胜，该配置就会在只读取一次的留出集上重放。决定登记内容的安排只根据实际训练轮次构建，因此不会发生这种情况；第 3 节的检查也会拒绝不符合要求的目录，而非假定它始终正确。
#
# **这些状态映射到的坐标轴仍然有陷阱，`checkpoint_value` 的正负也不是可靠的判断方式。**将两个训练阶段压到一个整数轴上，会使一个由验证集选出的状态落在 `0` 上——这也是 IPCA 合法发布其唯一拟合结果时使用的值。使用 `< 0` 筛选会留下四个状态中最危险的一个；使用 `<= 0` 则会丢掉同组模型唯一的检查点。若要辨别检查点类型，必须读取库中命名的常量，不能根据算术关系推断。
#
# **对抗式目标没有一个唯一的停止点可供寻找。**两个网络相互博弈、彼此改进，因此一个网络进入平台期并不代表整个系统也进入平台期；轮次图会体现这一点：曲线安排出现波动是这类估计器的表现，并不表示拟合失败。这也是库提供验证集最优状态的原因；使用这些状态时必须带上前述限定，不能一笔带过。
#
# **宏观面板是该模型族唯一来自横截面之外的信息，并且会参与哈希。**除此之外，此处不会读取横截面自身以外的任何序列。若宏观面板重新生成，SDF 的训练身份会改变，而其余四个同组模型不会；在断定 SDF 相较于它们发生漂移前，应了解这一点。
#
# **已知局限。**只有两个折，其中一个在 2020 年验证；该年横截面的共同变动方式与样本中其他年份都不同，这至少与因子模型同样直接地关系到定价核估计器。因子数量、三个预算和网络结构都是预先声明而非选择得到的，此处未测试其他设置能否更好地排列横截面；这需要进行搜索，而本 notebook 的设计目的正是避免依据验证 IC 搜索。IC 未针对重叠多日收益造成的序列相关性作调整，因此它是排序诊断指标，而非检验。对抗式训练具有随机性，两个网络在不同运行中的表现可能互换；因此，重现相同身份并不保证小数点后三位也相同。此外，这套流程不会判断是否已收敛：拟合会运行完声明的预算后停止，因此尚未稳定的运行看起来也会与已稳定的运行完全相同。
#
# **下一步**：[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 回到 [`11c`](11c_conditional_autoencoder.ipynb) 的自编码器，并将该模型族此前一直未使用的内容——远期收益本身——加入目标函数。
