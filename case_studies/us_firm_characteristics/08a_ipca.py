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
# <a id="firm-characteristics-letting-the-characteristics-choose-the-factors"></a>
#
# # 公司特征：让特征决定因子
#
# 到目前为止，所有方法都是直接从特征预测收益：包括 [`05_linear`](05_linear.ipynb) 中的线性模型、[`06_gbm`](06_gbm.ipynb) 中的提升树，以及 [`07_tabular_dl`](07_tabular_dl.ipynb) 中的神经网络。57 列特征各自对应一个权重，模型需要逐月在单个横截面中估计这些权重。
#
# 潜在因子模型家族会先提出另一个问题。假设收益横截面由少数共同因子驱动，那么特征告诉你的不是收益，而是**公司对这些因子的暴露程度**。此时需要估计的是从特征到暴露的映射；所有公司、所有月份共用该映射，因此要在整个面板上估计，而非逐月估计。
#
# **工具变量主成分分析（IPCA）** 是该家族中的线性模型。普通 PCA 根据收益寻找最能解释方差的方向，完全不涉及特征；它还要求同一家公司在整个样本中保持同一身份，而此面板匿名且仅在拆分范围内有效的标识无法保证这一点。IPCA 则要求每家公司的暴露是其当月特征的线性函数，并同时拟合因子收益和这一线性映射。此处将它指定为按特征排序的线性基准，因此 `config/training/{label}.yaml` 不声明 `pca`。
#
# **学习目标**
#
# - 区分直接估计收益和估计暴露：后者再乘以因子收益。
# - 理解为何没有训练轮次的模型仍有检查点，以及检查点代表什么。
# - 阅读覆盖每个已声明标签的预测总体，而非只阅读实际交易的标签。
#
# **书中对应内容**：第 14 章第 14.5 节（用高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索核算和运行日志）介绍了本笔记本写入的运行日志。
#
# **前置内容**：[`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb) 和 [`08_latent_factors`](08_latent_factors.ipynb)。后者介绍这一模型家族，并说明四个成员分别由哪个笔记本发布。
#
# **写入内容**：每个标签各运行一次训练，并生成一个完整的验证集预测集；记录写入 `run_log/registry.db`，文件保存在 `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的总体。该家族分散在四个笔记本中，因此每个笔记本各自发布一个总体，而不是共用一个总体。
# [`11_backtest`](11_backtest.ipynb) 会读取这些结果，并按验证集回测夏普比率进行筛选。
# **筛选在该笔记本中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的公司特征 IPCA 总体。"""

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
    supersedes_for_run,
)
from case_studies.us_firm_characteristics.research_workflow import MODEL_RUNTIME_OVERRIDES
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

MODEL_NAME = "ipca"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签范围与配置声明
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会拟合；这里三个标签都作了该声明：`fwd_ret_1m` 是决策日期之后一个月的总收益；`fwd_ret_1m_win` 是对同一收益按各月横截面自身的尾部作裁剪；`fwd_class_1m` 则把该收益转换为类别。分类标签对本模型并非特殊情况——无论标签类型如何，因子结构都从特征中估计；变化的是暴露所拟合的目标。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/ipca/ipca.yaml` 只声明两项内容。`n_factors` 指要提取的共同因子数量，也是决定模型可寻找多少结构的唯一参数。`checkpoint_interval: 0` 表示不发布中间训练状态：IPCA 通过交替最小二乘拟合至收敛，而不是按指定轮数训练，因此每折只产生一个拟合映射和一组预测。所以下方计划只显示一个检查点，而 [`07_tabular_dl`](07_tabular_dl.ipynb) 显示八个；这是估计器本身的属性，不是降低了设置。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 会缩小拟合范围，而范围缩小的运行所声明的成员集合就不同于标准总体。总体一经写入便不可更改，因此这类运行必须使用自己的名称发布：否则，在新工作区中它会以标准总体名称登记不完整的快照；若完整总体已经存在，注册表则会拒绝该运行。
#
# 此处将拟合范围与本模型自身声明的行比较，而不是与完整的 `latent_factors` 目录比较。该家族分散在四个笔记本中，每个笔记本发布一个模型，因此完整目录的规模是本笔记本发布内容的四倍；若与完整目录比较，每次标准运行都会被误报为范围缩小。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs-and-why-it-is-the-exception"></a>
#
# ### 本模型的运行位置及其特殊原因
#
# `config/setup.yaml` 将潜在因子家族声明为使用 CUDA，这适用于三个神经网络成员。IPCA 没有 GPU 实现——它是在面板上运行的交替最小二乘——因此改为声明使用 CPU 和数量受限的折级工作进程。两项设置都在参与哈希的计算内容中，而非记录在旁的来源信息；它们是结果本身的一部分，不只是关于结果如何生成的说明。
#
# 这项声明保存在 `research_workflow.py` 中，因为面向读者的工作流也需要与本笔记本相同的答案；若维护两份，就必须确保两处始终一致。

# %%
overrides = MODEL_RUNTIME_OVERRIDES[("latent_factors", MODEL_NAME)]
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 规划阶段读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合必须预测的准确行集，并推导全部训练和预测身份；整个过程不会拟合模型。需检查四项内容：
#
# - **各行的 `feature_count` 和 `eligible_rows` 一致。** 若某行不同，就表示该标签是在与其他标签不同的样本上测量的。
# - **各行的 `folds` 相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 建立的滚动前推拆分数量。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不应包含 2016 年留出期末尾的数据。
# - **`checkpoints` 为 1**，原因如上方配置所述。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08a_ipca",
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
# 规划结果也会显示总体是否不完整。若运行实际拟合的标签少于菜单声明的数量，它仍会打印 IC 表并登记已有行，但不会提示缺少了标签。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded IPCA menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")
print(f"{len(plan.expected_training_hashes)} training identities")
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 会运行所有已规划请求。对于每个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出属于该折训练窗口的公司月份；
# 2. 在两个最小二乘问题之间交替求解，直到结果不再变化：给定当前从特征到暴露的映射，求出每个月的因子收益；给定因子收益，再求出该映射。两个步骤都使用岭惩罚，其强度由 `config/setup.yaml` 中的 `model_kwargs.ipca` 声明；
# 3. 将拟合出的映射应用到验证月份的特征，得到每家公司的暴露，再乘以因子收益，得到预测收益。
#
# 第 3 步使这成为预测而非分解：映射和因子收益都只来自训练窗口，验证月份不会参与其中任何一项的估计。
#
# **本笔记本传入的是计划，而非已解析请求；对于此模型家族，这会影响计划表能展示什么，不会改变拟合顺序。** 线性、提升树和 TabM 适配器都提供批量运行器，可为多个配置准备同一组折；潜在因子适配器没有批量运行器，因此无论走哪条路径，每个请求都会单独拟合。此处也没有可供批量运行器共享的内容：本笔记本针对三个标签发布一个模型，而每个标签对应不同的行集。传入计划需要付出的代价是 `eligible_entities`，因为该列需要资格判定键本身；上方的 `eligible_rows` 会随股票池变化，因此仍保留对该列的检查。
#
# **该调用发布的是一个总体**：在首次拟合前就写下一个有名称且不可变的预测集列表。此后每个成员都必须存在且完整，下游比较才能有明确的定义。

# %%
population_name = POPULATION_NAME or f"us_firm_characteristics-{MODEL_NAME}-validation-v1"
# 声明的替代哈希只有在此名称已有一个版本时才有意义。预览运行、读者首次在空的 `run_log/` 上执行标准运行，以及使用调用方指定的 `POPULATION_NAME` 运行，都不应传入该哈希；若仍传入，`OfficialPopulation.create` 会拒绝写入。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=supersedes
)

print(f"{len(execution.runs)} configurations, fitted or served from the registry")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不作更改地重新运行此笔记本，只需花费读取数据的时间。所有身份都会从输入重新推导；注册表中已有匹配行，运行器会返回已存储的结果，而不重新拟合。
#
# **上方没有折数统计；如实反映现状就是不显示折数，而不是遗漏。** [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 会分别打印拟合的折数和从注册表读取的折数，因为线性与 GBM 运行器无论走哪条路径，都会记录 `fitted_folds` 和 `reused_folds`。潜在因子运行器两者都不记录——其结果完全不含诊断信息，因此每次运行只有状态和训练哈希这两个键。若在此处打印两个零，就等于声称所有折都来自缓存，这与“没有记录”恰好相反。
#
# [`07_tabular_dl`](07_tabular_dl.ipynb) 介于两者之间，并会在运行时说明这一点。它的运行器在拟合时记录折数；若从注册表读取整个配置，则不记录折数。因此重新运行时，它会报告有多少次运行记录了折数，而不会打印它从未获得的拆分信息。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行记录，可在工作区中打开研究；该工作区使用自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["ipca"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "fold_workers": 4})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-ipca-v1")
# ```
#
# 如需更改因子数量，请编辑 `case_studies/config/ipca/ipca.yaml`；如需更改岭惩罚强度，请编辑 `config/setup.yaml` 中的 `model_kwargs.ipca`。任一修改都会改变此配置的身份，因此结果会登记为旧记录旁边的新行，而非替换旧记录。其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签对应一行。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名之间的相关性，再对验证期内的月度相关系数取平均。
#
# `auc_scored_against` 说明 AUC 列使用哪个目标评分：`fwd_class_1m` 对应自身标签时该列为空；`fwd_ret_1m` 自身没有类别，因此将它作为排序信号，与同一前瞻月份中声明的方向兄弟标签 `fwd_class_1m` 比较。
# `fwd_ret_1m_win` 没有声明兄弟标签，也不计算 AUC；此处为空值表示未计算，而非零。
#
# 发布的目录会与拟合前规划的总体核对，而不是与目录自身的行数核对；否则，丢失成员的运行只会报告一张更短的表，不会指出其他问题。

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
    "ic_t_hac",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，它会排在首位。若子集运行排除了主标签，就按实际拟合的标签排序，而不会依据一个并不存在的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "task",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_t_hac",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="one-model-three-targets"></a>
#
# ### 一个模型，三个目标
#
# 这些行使用相同特征、相同折和相同的评分月份，因此它们之间唯一变化的是暴露拟合所针对的目标。`ic_n_days` 表示产生了有效横截面 IC 的验证月数；若某行纳入的月份较少，就不能与覆盖全部月份的行直接比较，因此这里将该数值与均值并列展示。
#
# 表中有两个 t 统计量，回答的问题不同。`ic_t` 是对每折一个的折级平均 IC 计算的；`registry/metrics.py` 将其称为诊断性指标。`ic_t_hac` 是对月度 IC 序列计算的 Newey-West 统计量，用于推断，也是应当引用的结果；它在两个统计量中使用了较大的分母。两者都不是筛选规则：月度序列很短，同一批公司会反复出现而产生重叠，并且在案例研究运行到本笔记本时已经被多次查看。

# %% tags=["results"]
by_label = catalog.select(
    "label",
    "task",
    ic_mean=pl.col("ic_mean"),
    ic_t_fold=pl.col("ic_t"),
    ic_t_hac=pl.col("ic_t_hac"),
    scored_months=pl.col("ic_n_days"),
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max(),
).sort("ic_mean", descending=True)
by_label

# %% [markdown]
# <a id="the-same-estimator-against-each-target"></a>
#
# ### 同一估计器分别拟合各个目标
#
# 每个标签对应一个柱形，共用一个坐标轴，主目标排在首位。下游比较使用的就是这些柱形所表示的数值；共用坐标轴可以直接读出它们之间的差距，而不是让每个面板各自填满空间。

# %%
panel = catalog.with_columns(
    rank=pl.col("label").replace_strict(
        {label: index for index, label in enumerate(ordered_labels)}, return_dtype=pl.Int32
    )
).sort("rank")
fig = go.Figure(
    go.Bar(
        x=panel.get_column("label").to_list(),
        y=panel.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["blue"] if label == primary else COLORS["slate"]
            for label in panel.get_column("label")
        ],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_xaxes(title_text="Label, primary target first")
fig.update_layout(
    title="What the exposures are fitted against changes what they rank",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 每根柱形位于零线上方还是下方，是当前数据框中的事实；因此替代文本会读取实际位置，而不预言下一次运行可能无法复现的分布形状。
sides = "; ".join(
    f"{row['label']} {'above' if row['ic_mean'] > 0 else 'below'} zero"
    for row in panel.select("label", "ic_mean").iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Bar chart of mean validation information coefficient, one bar per label on one axis, with the "
    "primary target in dark navy first and the two variants in slate, and a dashed zero line. "
    f"Counted from the frame: {sides}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读要点
#
# **三个模型使用同一估计器，只有目标不同，因此这三行结果可以比较。** 它们共用相同的特征、折、评分月份和因子数。`fwd_ret_1m_win` 是按各月横截面自身的尾部裁剪后的 `fwd_ret_1m`，因此这两行的差异只涉及尾部，没有其他变化——这与 [`06_gbm`](06_gbm.ipynb) 通过改变损失函数而非目标所作的受控比较相同。`fwd_class_1m` 则提供第三种观察：暴露拟合的是类别而非收益幅度，但 IC 仍针对该类别所划分自的连续收益进行衡量。
#
# **没有训练轮次的模型仍有检查点，而且检查点并非形式上的记录。** 注册表以 `(training identity, checkpoint)` 共同标识预测集，因此一个模型家族若有成员分别发布 1、5、10 个检查点，就需要统一的标记口径。IPCA 在 0 处发布检查点，因为交替最小二乘会运行到收敛：不存在读者可能提前停止的中间状态，假装存在这种状态就等于虚构估计器并不提供的选择。[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 与之相反，它确实有可选择并会发布的停止点。
#
# **IPCA 相比直接预测收益增加的是约束，而非模型容量。** [`05_linear`](05_linear.ipynb) 中的线性模型有 57 个自由权重，并且只能在一个月的横截面中估计这些权重。IPCA 则将 57 项特征映射为 `n_factors` 个暴露，所有公司和月份共用这一映射；之后，因子收益会在给定暴露的条件下尽可能解释当月收益。相比之下，它用更少的自由参数拟合更多数据，这正是该模型家族的全部依据。这也是它的局限：如果特征与暴露之间的关系不是线性的，那么这个约束就是错误的，而不只是过紧；[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 会放宽这一约束。
#
# **上述内容都没有进行模型筛选。** IC 衡量的是预测能否正确排列公司，而不是基于预测交易的策略扣除成本和换手影响后能否盈利；因此，每个标签的预测集都保留在已发布总体中。模型按 [`11_backtest`](11_backtest.ipynb) 中的验证集回测夏普比率进行筛选。
#
# **已知局限。** 因子数是声明的，而不是通过选择得到的；本笔记本也不会检验其他因子数能否更好地排列横截面——那属于搜索，而本笔记本正是为避免在验证集 IC 上搜索而设计。两个最小二乘步骤的岭惩罚也采用相同方式声明。IPCA 假设暴露对特征呈线性关系，并且在月内保持不变；由于面板中的公司身份经过匿名化且只在拆分范围内有效，无法重建股票池来检查同一公司跨区块的暴露历史。等到案例研究运行至本笔记本时，所有指标都已基于验证折被多次查看。

# %% [markdown]
# **下一步**：[`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 保持完全相同的结构——特征映射为暴露，再由暴露乘以因子收益——并将线性映射替换为神经网络。因此，两者之间唯一的差异就是一个函数的形式。
