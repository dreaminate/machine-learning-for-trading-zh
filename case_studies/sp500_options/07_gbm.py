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
# <a id="short-straddles-three-loss-functions-against-one-rank-metric"></a>
#
# # 卖出跨式组合：三种损失函数对应一种排序指标
#
# [`06_linear`](06_linear.ipynb) 提出了本案例研究要讲解的问题。卖出平值跨式组合的最大收益是收取的权利金，亏损则没有上限，因此其回报分布一侧封顶、另一侧开放。线性回归通过最小化平方误差拟合，观测值的权重是其预测偏差的平方；信息系数是秩相关，会把亏损 20% 和亏损 9,000% 视为相邻结果。对于这一目标变量，两者评价不一致；而线性 notebook 只能提出这个问题，因为普通最小二乘只有一种损失函数，没有其他函数可供比较。
#
# **本 notebook 会给出答案。** 声明的网格会在每种容量设置下分别拟合三种目标函数——平方误差、绝对误差和 Huber 损失；Huber 在分布中部的表现类似平方误差，在尾部则类似绝对误差。除此之外没有任何变化：特征相同、折相同、行相同、指标相同。如果拟合损失与报告指标之间的不匹配限制了这一模型家族，那么不同目标函数应会产生差异，且差异顺序应反映它们对极端值赋予的权重大小。
#
# 该模型类别还有两个可调参数：
#
# - **容量**，由 `num_leaves` 设置：单棵树划分特征空间的精细程度，也决定了它能否清晰区分头寸保住权利金和未能保住权利金的条件。
# - **何时停止**，由树的数量设置。提升模型在每轮迭代后都有意义，因此每个配置会在自身训练过程中的十个节点评分。15 个配置各有 10 个检查点，共计 150 个候选模型；**检查点属于配置本身，而非拟合过程的细节。**
#
# 两个折分别在 2019 年和 2020 年验证；后一年度中，做空波动率头寸经历了它本来就是为承受而获取补偿的事件。下方每个数值都是这两个时期的平均值，而第二个时期主导了各目标函数所比较的尾部行为。
#
# **学习目标。** 完成本 notebook 后，你将能够：
#
# - 说明损失函数如何主张哪些误差更重要，并用评判结果的指标检查这一主张。
# - 阅读具有硬上限、下行无界的目标变量上平方误差、绝对误差和 Huber 损失的比较，并说明排序结果意味着什么。
# - 解释提升模型为何每个检查点产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型计数有何影响。
# - 阅读样本外信息系数随树数量变化的学习曲线，并判断表面峰值是转折点还是十个噪声读数中的最高点。
# - 根据结果背后的候选模型数量及其验证数据量评价结果，而非仅看表格排名。
#
# **书中参考**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调整提升模型）。第 6 章第 6.7 节（搜索核算与运行日志）介绍本 notebook 所写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定 walk-forward 折，
# [`06_linear`](06_linear.ipynb) 已拟合本 notebook 与之比较的线性模型总体。
#
# **写入内容**：每个配置对应一次训练运行，以及每个配置—检查点对应一套完整的验证预测，写入 `run_log/registry.db` 和 `run_log/training/`、`run_log/predictions/`，并归入命名总体。
# [`12_backtest`](12_backtest.ipynb) 会读取该总体，并依据验证回测 Sharpe 进行选择。**选择在该处进行，而非此处。**

# %%
"""在 walk-forward 折上拟合已声明的卖出跨式组合梯度提升模型总体。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    resolved_model_plan,
    run_model_population,
    supersedes_for_run,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study("sp500_options", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签集合与线性 notebook 拟合的相同——即 `config/setup.yaml` 放入扫描的标签；此处只有 `ret_to_expiry`，也就是卖出跨式组合从决策日到期权到期日的收益。固定标签集合才能使两个总体可比较：模型家族不同，但目标变量相同。`06_linear` 解释了为何扫描只声明一个标签，而 `config/training/` 中仍有五份菜单。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个已声明标签在 `config/training/{label}.yaml` 中的菜单会在 `gbm:` 下列出 15 个命名配置，每个配置都对应 `case_studies/config/lgb/` 中的一个预设文件。网格是两个维度的笛卡尔积：
#
# - **五种容量设置。** `default` 使用库自身的叶子节点数量；其余设置固定为 7、15、31 和 63。叶子数直接控制单棵树划分特征空间的精细程度，也决定模型区分卖出跨式组合保住权利金和未能保住权利金条件的精细程度。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 对较小残差采用类似平方误差的处理，残差超过根据每折自身标签离散程度计算的阈值后，则采用类似绝对误差的处理。
#
# 每个配置都以相同学习率运行相同数量的提升迭代，因此该网格单独考察容量和损失函数，不会将它们与训练长度混为一谈。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
# 每行的 `model_class` 均为空：`case_studies/config/lgb/` 下的 LightGBM 预设在 `params` 中声明目标函数，且不包含 `model_class` 键；线性模型预设则使用该键标明估计器。显示此列会在表格中给读者呈现一个空字段。
configs.drop("model_class")

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，而缩小后的运行声明的成员集合与标准总体不同。总体一经写入就不可变，因此这类运行必须使用自己的名称发布；此处会直接说明这一点，而非等到数个单元格之后才在哈希信息中提及。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        f"complete declared catalog, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 解析过程会读取标签和特征文件、计算折边界、确定每次拟合必须预测的确切行，并将依赖数据的参数转换为实际使用的数值。Huber 阈值就是其中之一：它是训练标签标准差的一定比例，因此每折数值都不同，并根据该折自身数据解析。
#
# 此处不会进行拟合，因此可以先检查计划。需要核对四项内容：
#
# - **所有行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致。** 若某行不同，说明该配置与邻近配置使用不同样本进行度量。
# - **所有位置的 `folds` 相同**，且等于 walk-forward 切分数量。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**，且不包含任何留出期尾部。
# - **`checkpoints` 是此处与线性模型计划不同的地方。** 它表示每个配置将在哪些训练状态发布预测。将该数值乘以行数，即可得到本 notebook 即将创建的候选模型数量。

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
# ## 3. 拟合总体
#
# `run_model_population` 会拟合每个已解析请求。对于一个请求，它会遍历各折，并在每折中：
#
# 1. 选取该折训练窗口内的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会将缺失值导入自身的某条分支，因此在此用中位数填补，相当于向模型提供一条从未观测到的数据；
# 3. 拟合声明数量的提升迭代；
# 4. 在每个检查点预测该折的验证行，仅使用截至该轮迭代所构建的树。
#
# 第 4 步使一次拟合产生多个结果。各折预测会按检查点拼接成覆盖整个验证期的序列，每个检查点都作为一个独立身份的预测集登记。
#
# 提交这些拟合有两种方式，本 notebook 采用第一种。先解析每个请求再提交，才能让上方计划表显示实际特征数、折结构和合格行数；代价是每个配置都要准备一次折，因为每个已解析请求都保存自己准备好的折，并独立运行。若提交未解析的请求，则会进入批量模型家族运行器，由外层遍历折、内层遍历配置，因此所有配置共享同一组已准备折；代价是计划使用占位折，而非真实折。两种方式是在查看实际拟合内容与同时持有更少状态之间取舍；对于此规模的网格，第一种方式负担得起。
#
# **本调用发布的是一个总体**：一个命名且不可变的预测集列表，在首次拟合前写明本次将生成的预测集。之后每个成员都必须存在且完整，才能使下游比较定义明确。
#
# 默认名称是与 `11_model_analysis` 和 `12_backtest` 的约定；它们按名称解析总体，因此该名称并非随意标签。缩小成员集合的运行必须使用自己的名称。
#
# `SUPERSEDES_POPULATION` 指明本总体要替代的早期快照。总体哈希根据成员*以及*被替代的总体计算，因此默认值应包含实际被替代的已发布快照之哈希：若留空，就会计算出不同的总体，注册表会因其与已有记录冲突而拒绝写入。
#
# 默认哈希记录了已发布快照替代的对象，因此只有在该总体名称下、且注册表中确实存在那一代结果时才有效。`supersedes_for_run` 会作出这一判断：对于预览运行，不提供哈希，因为预览总体只在其 workspace 中存续，并无前代可扩展；对于使用自有名称的运行，不提供哈希，因为其首次版本若声明存在前代会被拒绝；对于读者的干净克隆也不提供哈希，因为其中没有任何一代结果。此前的比较会将声明与第二个硬编码哈希核对，而非检查注册表，因此自定义名称会错误地继承其从未拥有过的前代。

# %%
DEFAULT_POPULATION_NAME = "sp500-options-gbm-validation-v1"

population_name = POPULATION_NAME or DEFAULT_POPULATION_NAME
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION or None,
    execution_tier=EXECUTION_TIER,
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
# 原样重新运行本 notebook 所花的时间仅用于读取数据。所有身份都会从输入重新推导，注册表中已有匹配行，因此运行器会返回已存储结果，而不再进行拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在 workspace 中打开此研究；workspace 使用自己的注册表和制品，并读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["ret_to_expiry"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 会拟合菜单声明内容的一个子集。若要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 中添加预设，并将 `leaves_127_huber` 列入该标签菜单的 `gbm:` 下。编辑已有预设会改变该配置的身份，因此其结果会作为新行与旧行并列登记，而不会替换旧结果。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置和检查点一行。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对头寸排序，再按其后来取得的收益排序，计算两个排序的相关性，并对验证期内的逐日相关性取平均。
#
# 表格按 IC 排序，表格顶部正是本 notebook 要揭示的陷阱。领先的一行是 150 个数值中的最大值。若将其视为一次实验的结果，就会把停止位置带来的影响归因于模型；下方会先衡量这种影响有多大，再解读排序结果。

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
).sort("ic_mean", descending=True)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

# %% [markdown]
# 配置会在其各折覆盖的每个日期上评分；若某配置覆盖的日期少于其他配置，其度量窗口就较短，因此 IC 不可与其他配置比较。覆盖率按每个标签自身的最大日期数判断，而非使用全局最大值：目前扫描只有一个标签，因此两者数值相同；但只要在 `setup.yaml` 中增加一个变体，全局最大值就可能在与模型无关的情况下将整个网格标记为不完整。
#
# 下方图表针对单个面板，因此只有扫描仅含一个标签时才适用；若出现第二个标签，notebook 会停止，而非将两个期限合并成一个排序。

# %% tags=["results"]
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figures before adding a sweep variant"
    )

print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select(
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
# ### 增加树的数量会带来什么变化
#
# 每条线追踪一个配置随着树的增加而变化的样本外 IC。检查点维度正是为了生成这张图；它能区分仅凭训练结束时的单个数值无法分辨的两种情况。
#
# 若曲线先上升后下降，就存在一个内部最优点：模型先持续学习，随后开始拟合训练窗口，代价是验证折上的表现下降。若曲线在零附近无趋势地游移，说明模型原本就没有可学的内容，而其最高点只是噪声偶然达到峰值的位置。区分二者很重要，因为两种情况都会产生看似不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    """从声明的配置名称中读取损失函数。"""
    return next((key for key in objectives if name.endswith(key)), "mse")


# %% [markdown]
# 每个配置绘制一条轨迹，并按其名称声明的目标函数着色，因此是否由损失函数造成配置间差异，可以直接从图中读取，而不必只靠论述。

# %%
fig_curves = go.Figure()
for config_name in curves.get_column("config_name").unique(maintain_order=True):
    series = curves.filter(pl.col("config_name") == config_name)
    fig_curves.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines",
            name=config_name,
            line=dict(color=objectives[objective_of(config_name)], width=1.5),
            opacity=0.75,
        )
    )
fig_curves.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function",
    height=550,
    width=1000,
    margin=dict(t=70),
    legend=dict(font=dict(size=9)),
)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)")
fig_curves.update_yaxes(title_text="Mean cross-sectional IC (validation)")
show_plotly_with_alt(
    fig_curves,
    "Line chart of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: blue for squared error, amber for absolute "
    "error, copper for Huber. A dashed line marks zero. The blue squared-error lines run below "
    "it across the whole range without exception. The copper Huber and amber absolute-error "
    "lines run above it for most of the range and are interleaved with one another rather than "
    "separated; two Huber lines and one absolute-error line dip below zero as trees are added. "
    "Ten of the fifteen reach their highest point at the first or second checkpoint and drift "
    "afterwards.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 配置间差异是否由损失函数造成
#
# 曲线按目标函数着色，因为这个维度背后有明确的作用机制。若重尾在主导平方误差拟合，三种颜色就应彼此分开；随着树的增加，差异还应扩大，因为每棵新增的树都是在拟合前序树留下的残差。
#
# 下图取每个配置的最终状态，去掉检查点维度，使所有配置都在相同训练量下比较。这种比较不需要事后选择。

# %%
final_iteration = int(catalog.get_column("checkpoint_value").max())
final = (
    catalog.filter(pl.col("checkpoint_value") == final_iteration)
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort("ic_mean", descending=True)
)

fig_obj = go.Figure(
    go.Bar(
        x=final.get_column("config_name").to_list(),
        y=final.get_column("ic_mean").to_list(),
        marker_color=[objectives[value] for value in final.get_column("objective")],
        text=[f"{value:+.3f}" for value in final.get_column("ic_mean")],
        textposition="outside",
        cliponaxis=False,
    )
)
fig_obj.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_obj.update_layout(
    title="Validation IC at the final iteration, coloured by loss function",
    height=500,
    width=1000,
    showlegend=False,
    margin=dict(t=70),
)
fig_obj.update_xaxes(title_text="Configuration (sorted by validation IC)", tickangle=-45)
fig_obj.update_yaxes(title_text="Mean cross-sectional IC (validation)")
show_plotly_with_alt(
    fig_obj,
    "Bar chart of mean validation information coefficient for every full-coverage configuration "
    "at its final boosting iteration, sorted descending and coloured by loss function, against a "
    "dashed zero line. The bars divide by colour rather than by leaf count: every blue "
    "squared-error bar hangs below the line, and together they take the five rightmost places "
    "with nothing else among them. The copper Huber and amber absolute-error bars are "
    "interleaved to the left of that block, mostly above the line, with two copper and one "
    "amber bar just below it. Leaf count varies within each colour group without ordering it.",
)

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点对配置结果的影响有多大
#
# 每个配置一个数值：其 IC 在自身十个检查点上的变化范围。该数值可用于判断，选择停止点是值得认真作出的决定，还是由噪声决定的选择。若一个配置在自身训练过程中 IC 的变化，比不同配置之间的变化还大，那么决定排序的是检查点，而非模型。

# %%
spread = (
    curves.group_by("config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
across_configs = float(final.get_column("ic_mean").max() - final.get_column("ic_mean").min())
print(f"IC range across configurations at the final iteration: {across_configs:.4f}")
print(
    f"median IC range within one configuration: {spread.get_column('checkpoint_range').median():.4f}"
)
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注的现象
#
# **平方误差与两种稳健目标函数不同，而这就是全部差异。** 所有平方误差配置在训练结束时都低于零，且每个配置都低于所有 Huber 和绝对误差配置：五个平方误差设置占据排名末五位，之间没有其他设置。排在它们之上的另外两种目标函数则交错出现，而非形成先后顺序。排名第一的 Huber 和绝对误差配置并列；两个 Huber 设置结束时略低于零；五个绝对误差设置中有四个高于零。因此，网格支持的是平方误差与其余方法之间的差异，而非机制可能让人预期的三者顺序。容量也未形成任何排序：最浅的设置既出现在前三名，也出现在最后一名。
#
# **机制来自收益结构，线性模型的结果与之相符。** 卖出跨式组合的收益最多为所收权利金，亏损则可达到权利金的许多倍，因此标签值集中在狭窄范围内，一侧拖着长尾。平方误差按误差平方为观测加权，因此少数头寸遭受严重亏损的到期案例，会主导后续每棵树的拟合；即使这些少数案例预测正确，也无助于秩相关，因为秩相关只考察头寸排序是否正确。Huber 限制单个观测值的影响，将模型容量用于分布主体——大多数排序由此决定——并且在此网格的所有位置都高于平方误差。`06_linear` 中的线性模型最小化平方误差，其结果接近此处的平方误差配置；这正是上述解释所预测的结果。
#
# **这一教训可推广到本案例研究之外。** 上述内容并非期权独有。只要目标变量具有长尾且评价指标基于排序，这一教训就适用；本书中的大多数标签都符合这种情况。 **选择损失函数，就是选择模型要优先减少哪些误差；若该选择与结果评判指标不匹配，模型就会把容量用于指标无法回报的地方。** 常见补救方法——对标签缩尾、将标签转换为排序，或改变目标函数——是从三个角度采取同一类干预。
#
# **结合样本来理解这些数值。** 正值幅度很小，且来自覆盖 2019 和 2020 年的两个验证折；第二折中发生的事件正是做空波动率头寸赖以获取补偿的风险事件。单一市场状态就可能显著改变两个折的平均值。结果支持的是平方误差与另外两种方法之间的差异——这一现象在整个网格中一致且有机制解释；结果并不支持 Huber 和绝对误差之间的排序，也不支持任何特定配置的价值判断。
#
# **多数配置较早达到峰值。** 15 个配置中有 10 个在第一个或第二个检查点达到最高 IC——位于声明迭代次数的前五分之一以内——随后逐渐漂移。结合目标函数的结果来看，模型会迅速提取可用信息，再将剩余迭代用于拟合训练窗口的尾部；这正是平方误差所奖励的行为，也是该目标函数最终远低于零的部分原因。
#
# **在此处，检查点的影响小于目标函数的影响。** 在训练长度固定时，15 个配置之间的 IC 变化范围约为单个配置自身十个检查点变化范围的三倍。这是一个不寻常的情况：在本案例研究中，决定结果的是明确声明的建模选择，而非训练恰好在哪里停止。这并不意味着可以放心引用排名第一的行——它仍是 150 个数值中的最大值——但第二张图中的模式确实是结果，而非停止点造成的假象。
#
# **以上结果都不用于选择。** IC 衡量预测是否正确排列头寸，而非按这些预测交易的策略扣除成本后是否盈利。对于做空波动率，这种差距尤其大：策略可能排序正确，却仍被其所排序的尾部风险击垮，因为该指标把大小亏损视为相邻结果，而损益并非如此。选择依据是对刚发布的总体进行验证回测所得的 Sharpe，在 [`12_backtest`](12_backtest.ipynb) 中完成；检查点也是选择内容的一部分。
#
# **已知限制。** 只有两个折，其中一个包含主导所比较尾部行为的波动率事件。IC 是对每个日期仍在持有的头寸计算逐日秩相关后再取平均，没有调整同时持有的跨式组合之间的重叠，因此它是诊断指标，而非检验。参数网格在学习率固定时改变容量和损失函数。成交价采用下一交易日收盘价，因为期权链仅提供交易时段结束时的报价；这是 [`02_labels`](02_labels.ipynb) 中所述的数据限制。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 会在相同行上拟合神经网络。该模型通过梯度下降优化 notebook 选择的损失函数，因此可以在另一种模型类别中重复上述比较；若此处目标函数之间的差异来自尾部，那里也应出现相同的排序。
