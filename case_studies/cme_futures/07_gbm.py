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
# <a id="cme-futures-capacity-loss-function-and-when-to-stop-adding-trees"></a>
#
# # CME 期货：模型容量、损失函数，以及何时停止增加树
#
# [`06_linear`](06_linear.ipynb) 用这 69 个特征拟合了一个惩罚参数网格，在策略章节交易的五日期限上，几乎没有配置的结果高于零。线性模型只能表示形态已明确给出的关系：
# 它能看到 carry 与动量的交互，只是因为有人将两列相乘并命名了乘积。梯度提升没有这种限制。它会依次构建浅层树，每棵树都拟合先前树未能拟合好的部分；
# 树可以在其他特征界定的区域内按某个特征切分，因此能自行发现交互，而不必由人预先提供。
#
# 这种自由度正是本笔记本要研究的问题。能够表示任意关系的模型也可能拟合噪声；30 种产品和 69 个特征提供了大量可供拟合的内容。三个调节量控制模型拟合的程度，
# 本笔记本会改变这三个量：
#
# - **模型容量**，由 `num_leaves` 控制：一棵树可以将特征空间划分成多少区域。7 个叶节点只能表示少数条件；63 个叶节点则可以生成精细分区，可能只描述训练窗口，无法推广到其外。
# - **损失函数**，决定如何定义“拟合错了”。这在此处比股票资产池更重要。商品收益具有厚尾，而平方误差按误差的平方为观测加权，因此一次极端变动的权重可能是典型变动的数百倍。
#   绝对误差和 Huber 损失不会如此加权；比较三种目标函数，实际是在比较允许尾部对拟合施加多大影响。
# - **何时停止**，由树的数量决定。与线性模型拟合不同，提升模型在每次迭代后都处于有意义的状态，因此本笔记本会在每个配置自身训练过程的 10 个节点上评分，而不只看最终结果。
#
# 第三个调节量会改变结果的解读方式。**检查点是配置的一部分，而非拟合过程的细节。** 每个标签有 15 个已声明配置，每个配置在 10 个检查点评分，因此每个标签产生 150 个候选模型，
# 两个标签合计 300 个。若仍将其视为 15 个候选，暗中为每个配置保留最佳迭代，就等于把 10 个数值中的最大值当作唯一值报告。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读取已声明的梯度提升网格，并说明每个配置改变了什么。
# - 解释为什么提升模型在每个检查点都会产生一个结果，而线性模型总共只产生一个结果，以及这对候选数量的统计意味着什么。
# - 阅读样本外信息系数随树数量变化的学习曲线，并区分模型仍在学习与已开始拟合训练窗口的情况。
# - 说明损失函数的选择如何体现对标签尾部的处理，并将其与基于排序的指标所奖励的内容联系起来。
# - 认识到看到结果后再挑选每个配置的最佳检查点本身就是一次选择，并明确真正执行选择的环节。
# - 在两个预测期限上比较同一网格，并说明两者之间的反转能够排除什么解释。
#
# **教材对应内容**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索核算与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定前向验证折，且 [`06_linear`](06_linear.ipynb) 已拟合本笔记本要与之比较的线性模型集合。
#
# **写入内容**：每个配置一条训练运行记录，每个配置、每个检查点对应一套完整的验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和
# `run_log/predictions/` 中，并归入一个命名的模型集合。 [`13_backtest`](13_backtest.ipynb) 会读取该集合，并依据验证回测夏普比率作出选择。**选择在该阶段进行，而非本笔记本。**

# %%
"""在前向验证折上拟合已声明的 CME 期货梯度提升模型集合。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.cme_futures.research_workflow import supersedes_declaration
from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "9f26b89f9310"

# %%
study = open_study("cme_futures", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 采用哪些标签和模型
#
# 标签与线性模型笔记本拟合的两个标签相同：`fwd_ret_5d` 表示决策日之后五个交易日的总收益，`fwd_ret_21d` 表示之后 21 天的总收益。
# 固定标签集合才能比较两个模型集合——特征族不同，但目标不变。这里也延续了预测期限问题：`06_linear` 发现 21 日标签的结果达到实际交易的五日标签的 15 倍；
# 若只在一个标签上拟合网格，就无法判断这是期限的属性还是线性模型家族的属性。若要只运行部分标签，可使用 `LABELS` 限定；默认拟合菜单中声明的全部标签。


# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个标签的 `config/training/{label}.yaml` 菜单都在 `gbm:` 下列出 15 个命名配置，每个配置对应 `case_studies/config/lgb/` 中的一个预设。
# 两个菜单声明相同的 15 个配置，因此每个期限都会拟合一遍网格。网格由两个维度组合而成：
#
# - **五种容量配置。** `default` 使用库自身的叶节点数量；其余配置固定为 7、15、31 和 63。叶节点数量直接控制一棵树能将特征空间划分得多细，
#   也决定了模型能否表示板块特有的行为。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 对较小残差采用平方误差，对超过阈值的残差采用绝对误差。该阈值根据各折自身的标签离散度计算。
#
# 每个配置都运行相同数量的提升迭代，并使用相同学习率，因此网格单独比较容量和损失函数，而不会将二者与训练长度混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩减后的运行所声明的成员集合不同于标准模型集合。模型集合一旦写入便不可更改，所以这类运行必须使用自己的名称发布。
# 将已加载的行与完整声明目录比较，可以发现任一设置造成的缩减，并在此处直接报告，而非到后续单元格才以哈希消息提示。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明与数据绑定
#
# 解析阶段会读取标签和特征文件、计算折边界、确定每次拟合必须预测的确切行，并将依赖数据的参数转换为实际使用的数值。
# Huber 阈值就是这类参数之一：它是训练标签标准差的一部分，因此每一折的值都不同，并根据该折自身数据解析。
#
# 此处不进行拟合，因此可以先检查计划。需要核对四点：
#
# **在同一个标签内核对，而非跨整个数据框比较。** 每个标签在 `config/setup.yaml` 中都有自己的 purge 缓冲区：主标签为 `5D`，变体为 `21D`，
# 所以两个期限会解析出不同的折边界和不同的合格样本；因此将 `label` 列放在首位。
#
# - **同一标签的每一行中，`feature_count`、`eligible_entities` 和 `eligible_rows` 都相同。** 它们分别表示设计矩阵宽度、产品数和待预测的产品日期对数。
#   同一标签中的某行若与其他行不同，就表示该配置使用了不同样本。
# - **所有行的 `folds` 都相同**，并等于前向验证划分的数量。这一项在不同标签之间也一致。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不能包含留出集尾部。21 日标签的 `validation_end` 更早，因为较长的前向窗口必须更早结束，
#   才能使其结果落在开发期内。
# - **`checkpoints` 是其与线性计划不同之处。** 它表示每个配置会发布多少个训练状态的预测。配置数乘以检查点数，就是本笔记本即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "label",
    "config_name",
    "feature_count",
    "eligible_entities",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合所有已解析的请求。对每个请求，它会遍历各折，并在每一折中执行：
#
# 1. 取出该折训练窗口内的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会将缺失值路由到自己的分支；若在此用中位数插补，就会给模型一条无人实际观测到的记录；
# 3. 按声明的提升迭代次数拟合；
# 4. 在每个检查点预测该折的验证行，且只使用截至该次迭代构建的树。
#
# 第 4 步使一次拟合能够产生多个结果。各折预测会按检查点拼接成覆盖整个验证期的序列，每个检查点的结果都会作为独立预测集登记，并拥有自己的身份。
#
# 此处每个配置都会各自准备验证折，这是先解析上方所有请求再运行的结果。已解析的请求会直接进入自身拟合；只有未解析请求才会交给该模型族的批处理运行器，
# 由它在外层遍历折、内层遍历配置，使每个预备好的折集合供所有配置共用。
#
# 本笔记本选择先解析请求，并承担重复准备折集合的成本，因为上方计划表很重要：已解析请求知道真实特征数、合格行数和折边界，可以在拟合前展示这些信息。
# 基于未解析请求生成计划时，会根据占位折计算相同身份；表格虽能列出配置，却无法说明每个配置实际会读取哪些数据。在当前面板中，重复准备的成本可以接受，
# 而可见的计划更有价值。对于不适合重复准备的面板——`us_equities_panel` 正是该运行器支持的对象——应传入未解析请求，让批处理运行器每次只保留一组折集合。
#
# **该调用发布的是一个模型集合**：一份带名称且不可变的预测集列表，并在首次拟合前写入记录。之后每个成员都必须存在且完整，下游比较才有明确含义。
#
# **一个模型集合覆盖两个标签**，因为一次运行会拟合两者，集合记录的就是该次运行所声明的内容。集合写入后不可变，因此若本笔记本每次只拟合一个标签，却共用同一名称，
# 第一个标签会发布成功，第二个则会被拒绝；本笔记本改为一起拟合两者前，曾发生过这种情况。
#
# `SUPERSEDES_POPULATION` 指明本次运行要取代的模型集合哈希。模型集合由预测身份构成，因此任何会改变训练身份的因素——无论是估计器参数变化还是配置菜单变化——
# 都会导致同名集合发生变化；登记表会拒绝写入，除非已说明要取代哪个快照。该谱系是唯一能追溯各代版本的记录。它已推进两次：第一次是重新拟合时采用 LightGBM CPU 的 `max_bin` 默认值，
# 现在则是使用修正后的 ARIMA 特征重新拟合，因为 `04` 改为遍历每种产品自身的完整历史后，`model_based.parquet` 的摘要发生变化，基于该文件拟合的所有训练身份也随之改变。
# 此处填写的是本次运行要取代的当前代版本，而不是最初版本。
#
# 其默认值是已发布集合当时实际取代的哈希，而非空值。该哈希也参与快照自身的哈希计算，因此若本次运行将它留空，生成的模型集合就会不同于登记版本，并被拒绝。
# 保留已发布运行所用的值，才能使本笔记本再次运行时仍解析到原来发布的集合，而不是生成一个新集合。
#
# **非空的真实哈希不能无条件传入**；`population_supersedes` 会处理必须丢弃它的三种情况。预览模型集合会随工作区一起丢弃，因此没有谱系可延续；`run_model_population` 会拒绝带哈希的预览，
# 若传入该值，本笔记本的每次预览都会在拟合前失败，导致用于生产运行门禁的缩小规模预览因模型以外的原因变红。另外两种情况是集合尚不存在：`run_log/` 不在仓库中，
# 因此从全新检出目录运行的读者正在写首个版本；调用方使用自定义 `POPULATION_NAME` 缩小运行时，也在写该名称的首个版本。`OfficialPopulation.create` 会拒绝声明要取代其他版本的首个版本，
# 因此若不丢弃该哈希，上述两种情况都会失败。
#
# 若某一代已存在，但声明的哈希既不对应当前版本，也不对应它所取代的版本，则该哈希不会传入；`OfficialPopulation.create` 会拒绝变更后的集合，并指出所需快照。
# 是否拒绝由登记表决定；不传入哈希，就是将决定留给登记表。
#
# **是否为预览运行在此处决定，而非在辅助函数内部。** `population_supersedes` 读取 `study.root`；维护者工作树中的预览不会拥有独立根目录——`open_study` 会原位读取符号链接指向的生成目录，
# 只重定向写入。因此查询会找到标准版本并返回真实哈希，而 `run_model_population` 会拒绝带哈希的预览运行，使它在首次拟合前终止。
# 只有能使用该声明的运行层级才会收到它，这样预览路径才能正常运行。

# %%
population_name = POPULATION_NAME or "cme_futures-gbm-validation-v1"
supersedes = population_supersedes(
    study,
    name=population_name,
    declared=supersedes_declaration(EXECUTION_TIER, SUPERSEDES_POPULATION),
)
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不变地重新运行本笔记本，成本只是读取数据所需的时间。每个身份都会从输入重新派生，登记表中已有匹配行，因此运行器会返回已存结果而不再拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要添加运行记录，请在某个工作区中打开研究项目；该工作区拥有自己的登记表和产物，并读取相同的标签与特征：
#
# ```python
# study = open_study("cme_futures", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_5d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 可选择拟合菜单中已声明配置的一个子集。若要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，
# 并在标签菜单中列出 `leaves_127_huber`，放在 `gbm:` 项下。编辑已有预设会改变该配置的身份，因此其结果会作为新行登记在旧结果旁边，而不会取代旧结果。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置、每个检查点一行。`ic_mean` 是**信息系数**：每个验证日期按模型预测给产品排序，再按其随后取得的收益排序，计算两种排序的相关性，并对验证期内的日度相关性取平均。
#
# 表格按标签和 IC 排序，每个标签分组最前面的行正是本笔记本要揭示的陷阱。一个标签的首行是 150 个数值中的最大值——15 个配置、每个有 10 个检查点。
# 若将它解读为单次实验结果，就会把停止点带来的影响归功于模型；下节会衡量该影响的大小，然后再从排序中得出结论。
#
# 覆盖率以每个标签自身可评分的验证日期最大数为基准。不同期限可供评分的日期数本来就不同，因为较长的前向窗口会更早结束；若采用一个全局最大值，
# 就会把一个标签的所有配置标为不完整，而原因与模型无关。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若本次运行拟合了主标签，它会排在最前。子集运行若排除主标签，则面板按实际拟合的标签排序，而非按一个未拟合的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条曲线描绘一个配置随着树数增加而变化的样本外 IC。这正是设置检查点维度要生成的图，它能区分仅看训练结束时一个数值无法分辨的两种情况。
#
# 曲线先升后降，说明最佳点位于中间：模型起初仍在学习，之后开始牺牲验证折表现来拟合训练窗口。曲线在零附近无趋势地摆动，说明模型本来就没有可学习的内容；
# 最高点只是噪声恰好达到峰值的位置。区分二者很重要，因为它们都可能出现看似不错的最大值。


# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取损失函数。"""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for index, config_name in enumerate(members):
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数只显示一个图例项，而非每个配置各显示一个：颜色表示的是损失函数，若列出 30 个名称就会掩盖这一点。
                    showlegend=row == 1 and index == 0,
                    line=dict(color=color, width=1.5),
                    opacity=0.75,
                ),
                row=row,
                col=1,
            )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 某些检查点是否有曲线低于零，是数据框中可核实的事实，因此替代文本会读取该结果而非主观断言：两个五日配置在最早检查点略低于零，幅度不足千分之一；
# 若将面板描述为全部为正，就会与数据矛盾。
dip_text = " and ".join(
    f"{row['below']} of {row['total']} in the {row['label']} panel"
    for row in curves.group_by("label")
    .agg(
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .sort("label")
    .iter_rows(named=True)
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber. Each panel carries a dashed zero line. The five-day panel sits "
    "almost entirely above that line, with the copper Huber lines running highest and the navy "
    "squared-error lines lowest; the 21-day panel sits below it, and its two lowest navy lines "
    "run near -0.04 throughout. Counted from the underlying frame, the lines that dip below zero "
    f"at some checkpoint are {dip_text}. The lines wander "
    "up and down rather than rising to a common peak and falling away, so no single stopping "
    "point stands out in either panel.",
)

# %% [markdown]
# 不能只靠观察一页相互重叠的曲线来判断其趋势及方向。下方数据框会进行量化：计算每个配置最后一个检查点的 IC 减去第一个检查点的 IC，
# 并记录最佳检查点是否位于中间而非任一端。仍在学习的模型会表现为 IC 上升且峰值位于中间；过拟合模型会表现为 IC 下降；没有可学内容的模型则变化围绕零值，峰值分散在各处。


# %% tags=["results"]
drift = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        change=pl.col("last_ic") - pl.col("first_ic"),
        interior_peak=pl.col("peak_checkpoint").is_between(
            pl.col("first_checkpoint"), pl.col("last_checkpoint"), closed="none"
        ),
    )
)
trees_effect = (
    drift.group_by("label")
    .agg(
        configurations=pl.len(),
        median_change=pl.col("change").median(),
        ended_lower=(pl.col("change") < 0).sum(),
        interior_peaks=pl.col("interior_peak").sum(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="comparing-every-configuration-at-the-same-training-length"></a>
#
# ### 在相同训练长度下比较所有配置
#
# 曲线按目标函数着色，因为这是具有明确作用机制的比较维度。如果厚尾正在主导平方误差拟合，三种颜色应当分开；随着树数增加，差异还应扩大，因为每棵新增树都在拟合前面各树留下的残差。
#
# 下图取每个配置训练结束时的状态，去掉检查点维度，使所有配置在相同训练量下比较。这种比较不需要事后挑选任何内容。两个面板中的配置顺序相同——按主要标签上的排名排列——
# 因此，若某个面板未从左到右下降，就表示该期限对网格的排序不同。


# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_obj = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.09,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[objectives[value] for value in panel.get_column("objective")],
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_obj.update_layout(
    title="Validation IC at the final iteration, by loss function and label",
    height=320 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, coloured by loss function: dark navy for squared error, gold for absolute error, "
    "copper for Huber. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}, and each panel carries a dashed zero line. Every bar in the "
    "five-day panel rises above the line, from 0.026 down to 0.006, led by four copper Huber bars "
    "and a gold one. Every bar in the 21-day panel hangs below it, and the two longest there are "
    "navy squared-error bars near -0.042 that sit seventh and thirteenth in the panel above.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 不同期限是否呈现与线性网格相同的结果
#
# 本笔记本延续 `06_linear` 提出的问题，并在每个配置相同训练长度下作答。在线性网格中，完整覆盖的最佳 IC 和超过零的配置数都随期限明显上升，而且所有超过零的配置都是 L1 模型；
# 下方数据框会显示树集成模型是否也呈现这一结果。


# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="whether-the-loss-function-separates-them"></a>
#
# ### 损失函数是否能区分它们
#
# 上图用颜色表达了相关判断，这里以数值呈现：每个标签下各损失函数在最后一次迭代时的平均 IC，以及超过零的配置数量。具有厚尾的案例通常呈现以下顺序：Huber 最高，绝对误差次之，平方误差最低。

# %% tags=["results"]
objective_summary = (
    final.group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        mean_ic=pl.col("ic_mean").mean(),
        best_ic=pl.col("ic_mean").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort(["label", "mean_ic"], descending=[False, True])
)
objective_summary

# %% [markdown]
# <a id="what-the-tails-of-each-label-look-like"></a>
#
# ### 两个标签的尾部分布
#
# 损失函数影响排序指标的常见解释在于标签尾部。平方误差拟合会按残差平方加权，因此一个极端观测对拟合的影响可能超过许多普通观测；绝对误差和 Huber 不会如此，
# 而基于排序的指标也不会因为追逐极端值而给予奖励。若该机制确实存在，Huber、绝对误差、平方误差的排序差异应在厚尾更明显的标签上最突出。
#
# 超额峰度可以直接衡量尾部，因此应在套用这一解释之前计算，而非之后。正态分布的超额峰度为零；数值越大，越多方差来自少见的大幅变动。
#
# 磁盘上的标签产物覆盖到数据末尾，包括留出集。若对全部数据计算，就会把部分依据封存结果得到的统计量放入验证阶段笔记本；因此每个标签都在自己的 `validation_end` 截止，
# 这个开发边界与拟合请求解析时采用的边界相同，并直接从计划读取而非重新推导。
#
# 标签产物会按本笔记本当前运行的层级请求，而非使用默认层级。`LabelCatalog.get` 会在解析标签前激活传入层级；预览运行会激活一个含有 `labels` 链接的工作区，但其标准根目录为空。
# 因此，若诊断单元格使用默认值，就会读取只有标准运行才有的路径；即使它要分析的模型已经成功拟合，预览运行仍会在此处失败。

# %% tags=["results"]
# 每个标签都有自己的开发期边界，因为较长的前向窗口必须更早结束，才能让结果在开发期内确定。若采用一个全局最大值，就会在五日标签的截止日期截断 21 日标签，
# 从而留下其前向窗口在留出期内才结束的决策日期。
development_end = dict(plan.group_by("label").agg(pl.col("validation_end").max()).iter_rows())
tails = pl.DataFrame(
    [
        {
            "label": label,
            "development_end": development_end[label],
            "rows": measured.height,
            "excess_kurtosis": measured.get_column(label).kurtosis(),
        }
        for label in panel_labels
        for measured in [
            pl.read_parquet(study.labels.get(label, execution_tier=EXECUTION_TIER).path)
            .filter(pl.col("timestamp") <= development_end[label])
            .drop_nulls(label)
        ]
    ]
)
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会让配置结果变化多少
#
# 每个配置、每个标签一个数值：该配置在自身 10 个检查点上的 IC 变化范围。这个量用于判断选择停止点是否是值得认真对待的决策，还是只是在追逐噪声。
# 若某配置自身训练过程中的 IC 变化，大于不同配置之间的 IC 差异，那么决定排序结果的是检查点，而非模型。
#
# 下方数据框将其压缩为每个标签一项比较：训练长度固定时 15 个配置的 IC 分布范围，与中位配置跨自身检查点的 IC 变化范围相比较。比值接近 1 表示两项决策影响相当，
# 选择检查点与选择模型同样重要。表中还列出每个标签下变化范围最大的五个配置。

# %%
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
comparison = (
    final.group_by("label")
    .agg(across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min())
    .join(
        spread.group_by("label").agg(within_one_configuration=pl.col("checkpoint_range").median()),
        on="label",
    )
    .with_columns(ratio=pl.col("across_configurations") / pl.col("within_one_configuration"))
    .sort("label")
)
comparison

# %% tags=["results"]
spread.group_by("label", maintain_order=True).head(5)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注的结果
#
# **在实际交易期限上，所有配置都能正确排列截面，而线性网格做不到。** 每个五日配置在训练结束时的结果都为正——在期限数据框中对照 `above_zero` 和 `configurations`——
# 其中最弱者仍是该期限下最佳完整覆盖线性结果的数倍。数据中存在这样的信息：模型可以在由另一特征定义的区域内按某个特征切分，从而捕捉线性加权和无法表示的关系。
# 特征集中的两个手工交互项 `carry_mom_composite` 和 `carry_mom_interaction`，正是因为线性模型需要人为命名这种结构才加入的；树模型发现的交互关系比预先命名的更多。
#
# **两类模型在两个期限上的结果反转，这正是本笔记本同时拟合两个标签的原因。** 线性网格在 21 日上的表现优于五日——具体差距取决于如何处理覆盖率筛选，`06_linear` 已详细分析——
# 而此处的梯度提升结果则完全相反：所有五日配置都高于零，21 日配置则*没有一个*高于零；期限数据框中的 `best_ic` 和 `worst_ic` 都为负。
# 这一方向反转不依赖线性模型比较时所需的任何限定，因此是这里更可靠的发现。不同模型家族能表示的关系决定了它更适合哪个期限。
# 因此，两个笔记本中的期限排序不能互相推广；线性笔记本中 L1 在 21 日上的优势，是该模型家族在该标签上的结果，而非 21 日标签本身的属性。
#
# 这并不能推出五日是更好的期限。两个标签使用不同 purge 缓冲区，因此对应不同折和样本；跨标签比较的是两套针对标签分别制定的协议。可以在同一标签内清楚比较的是两个*模型家族*，
# 而且这两种情况下结论都明确。
#
# **两个期限下平方误差都排在最后，其余顺序则不稳定。** 五日标签的目标函数结果呈现教科书式排序：Huber、绝对误差、平方误差；21 日标签下绝对误差与 Huber 互换，
# 平方误差仍明显垫底。常见解释是标签尾部：平方误差按残差平方加权，因此最大的商品价格变动会主导后续每棵树拟合的目标；秩相关关注顺序而非幅度，
# 因而将拟合精力花在极端值上并不会改善该指标。尾部数据与这一解释相符：五日标签的超额峰度高于 21 日标签，清晰的目标函数排序也出现在厚尾更明显的五日标签上；
# 但两个峰度相近，因此这只是一个观察结果，而非证明。两个标签共同支持且保持不变的结论是：**目标函数体现了哪些误差更重要；若结果按排序评价，平方误差并非合适的选择。**
#
# **检查点会让结果产生与模型配置本身相近量级的变化。** `comparison` 数据框将每个期限下配置之间的 IC 离散程度，与中位配置自身跨检查点的变化范围比较；
# 两个期限下的比率都达到数倍。因此停止点并非细节，而是与模型配置同等重要的第二个调节量。增加树数也没有解决问题：中位配置在两个期限下结束时都接近起点，
# 相当一部分配置的结果还会下降；21 日期限下，多数配置的最佳检查点位于训练过程内部。没有共同的转折点可供读取，因此可靠的比较应使用固定迭代次数下的图表，
# 而非每个配置的最佳时刻。若只报告表格首行，就是把每个候选中的最大值都当成同一个结果报告。
#
# **容量维度没有呈现教科书式形态。** 扫描叶节点数量通常是为了找到样本外表现开始反转的位置，但此处没有清晰的反转：无论在哪个期限下，最深和最浅的树都可能靠前或靠后，
# 具体取决于搭配的目标函数。容量与损失函数存在交互；若单独从任一维度进行一维解读，发现的模式可能只是由另一维解释。
#
# **这些结果均不作选择。** IC 衡量预测是否正确排列产品，而非扣除成本和换手后交易策略是否盈利。几个百分之一的秩相关本身并非可交易优势；五日期限下的换手恰恰会吞噬微小的排序优势。
# 最终选择依据刚发布的模型集合在验证回测中的夏普比率，并在 [`13_backtest`](13_backtest.ipynb) 中进行；检查点也属于选择内容的一部分。
#
# **已知局限。** IC 是日度秩相关的平均值，没有校正收益窗口重叠造成的序列相关，因此它是诊断指标而非检验，也没有区间可以判断这些配置之间是否存在差异。
# 30 种产品构成的日度截面较窄。网格在学习率和树数固定时改变容量与损失函数，因此无法说明如何将二者相互权衡。此外，案例到达本笔记本时，验证折上的每个数值都已被多次查看。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 会用面向表格数据的神经网络回答同一问题，它又以第三种方式表示交互。值得关注的是它能否恢复树模型发现的相同结构，
# 以及它更适用于哪个期限——若第三类模型给出第三种答案，就说明期限排序取决于模型表达方式，而非数据本身。
