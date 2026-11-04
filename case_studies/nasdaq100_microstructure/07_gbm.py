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
# <a id="nasdaq-100-microstructure-what-trees-find-in-order-flow-that-a-linear-map-cannot"></a>
#
# # NASDAQ-100 微观结构：树能从订单流中发现而线性映射无法表示的关系
#
# [`06_linear`](06_linear.ipynb) 对微观结构特征进行了惩罚参数网格搜索，在十五分钟期限下得到数千分之一的秩相关。
# 线性模型只能表示以合适形式提供给它的关系：它能看到价差与失衡之间的交互，前提是有人先将两列相乘并命名为一个乘积。
# 梯度提升没有这一限制。它会依次构造浅层树，每棵树都拟合前面模型尚未解释的部分；树会在由其他特征定义的区域内继续按某个特征切分，
# 因此交互关系可以由模型发现，而不必预先提供。
#
# 此处有一个值得检验、而不应预先假定成立的具体交互。订单流失衡在不同价差下的信息量并不相同：盘口较紧时，失衡的订单流会推动价格；
# 价差较宽时，相同失衡可能代表随后会回归的流动性供给。线性模型必须为两个状态共用一个订单流失衡系数；树可以先按价差切分，再在两侧分别解读失衡。
#
# 与此同时，使 `06_linear` 中密集惩罚成为合适选择的共线性，会妨碍贪心分裂器。面对多列几乎相同的特征时，树在每次分裂中选取其中一列，选择近乎任意；
# Ridge 的优势恰恰在于*不必*作出这种选择。下方网格检验交互带来的收益是否超过不稳定性的代价。
#
# 三个参数控制梯度提升拟合的复杂程度，本笔记本会同时调整它们：
#
# - **模型容量**由 `num_leaves` 控制：单棵树能将特征空间划分为多少个区域。7 个叶子表达少数条件；63 个叶子则可以表达一种足够精细的划分，
#   只描述训练窗口，而不描述窗口之外的情况。
# - **损失函数**决定如何定义“预测错误”。`mse` 最小化平方误差，`mae` 最小化绝对误差，`huber` 在残差较小时类似平方误差，超过每折根据其标签离散程度推导的阈值后则类似绝对误差。
#   在十五分钟期限下，收益大多是噪声，偶尔出现大幅跳变，因此尾部对拟合的影响程度是需要检验的问题，而非实现细节。
# - **停止时机**由树的数量设定。不同于线性拟合，梯度提升模型在每轮迭代后都有有意义的状态，因此每个配置会在自身训练过程的十个检查点上评分，而不只在末尾评分。
#
# 第三个参数改变了结果的解读方式。**检查点属于配置本身，而不是拟合过程的细节。** 每个配置在十个检查点上评分，会使候选数增加到十倍；
# 若仍将每个配置视为一个候选，同时暗中保留其最佳迭代结果，就等于将十个数值中的最大值伪装成一个数值报告。
#
# **本笔记本一次运行拟合所有已声明标签**，包括三个收益期限和主标签的分类形式。可推广的部分是期限比较：若网格在五分钟和六十分钟期限下的排序不同，
# 它说明的是预测期限，而非模型本身。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读取声明的梯度提升网格，并说明每个配置改变了什么
# - 解释为什么提升模型在每个检查点都会生成一项结果，而线性模型每个配置只有一项结果，以及这对候选数计数有何影响
# - 阅读样本外 IC 随树数量变化的学习曲线，区分模型仍在学习与已经开始拟合训练窗口的状态
# - 说明损失函数选择如何体现对标签尾部的处理，并将其与秩指标奖励的内容联系起来
# - 比较同一网格在三个预测期限上的表现，并说明期限间排序反转排除了什么
# - 认识到看到结果后选择每个配置的最佳检查点本身就是一次选择，并找到实际进行模型选择的阶段
#
# **Docker 镜像**：`ml4t`
#
# **书籍对应内容**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（提升模型调优）。第 6 章第 6.7 节（搜索统计与运行日志）介绍本笔记本写入的运行日志。
#
# **前置要求**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定逐步向前验证折，且 [`06_linear`](06_linear.ipynb) 已拟合本笔记本要与之比较的线性模型总体。
#
# **写入内容**：每个配置记录一条训练运行，并为每个配置和检查点生成一套完整的验证预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/`，并按命名的模型总体归组。
# [`14_backtest`](14_backtest.ipynb) 读取该总体，并按验证回测 Sharpe 进行选择。**选择在彼处进行，而非此处。**

# %%
"""在各验证折上拟合已声明的 NASDAQ-100 微观结构梯度提升模型总体。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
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
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="07_gbm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 标签与模型
#
# 标签就是模型要预测的目标。本案例研究在 `config/setup.yaml` 中声明了四个。`fwd_ret_15m` 是决策分钟后十五分钟的收益，也是主标签，
# 对应策略章节交易的期限。`fwd_ret_5m` 和 `fwd_ret_60m` 使用相同构造但期限更短或更长；`fwd_dir_15m` 则是主标签的分类形式。
#
# **`LABELS = []` 表示一次运行拟合所有这些标签**：空列表的含义不是“没有标签”，而是“拟合训练菜单中声明了此模型族的每个标签”。
# 每个标签都在 `config/training/{label}.yaml` 中拥有自己的菜单，因此不同标签的网格不一定相同——分类标签只声明多分类目标，因为对类别型目标拟合平方误差并不成立。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/lgb/` 中的一个预设文件，其中包含该配置完整的 LightGBM 参数集。回归网格由两个维度组合而成：
#
# - **五种配置。** 其中四种将 `num_leaves` 分别设为 7、15、31 和 63，其余正则化设置相同：学习率 0.05、每棵树抽样 80% 行和 70% 列、L1 为 0.5、L2 为 5.0，
#   且每个叶子至少包含 50 个观测。第五种 `default` 使用 LightGBM 开箱即用的默认值：31 个叶子、学习率 0.1、不抽样且不施加惩罚。
# - **三种目标函数**，如上所述。
#
# 只有四个 `leaves_*` 配置每次只改变一项。`default` 的叶子数与 `leaves_31` 相同，但学习率和所有正则化设置都不同，因此二者无法用来测量模型容量；
# 应将 `default` 视为未配置基线，将 `leaves_*` 系列视为容量维度。十五个配置都会运行 500 轮提升，并每隔 50 轮发布一个检查点。
# 若要更改运行内容，应修改菜单或预设，而不是本笔记本。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行声明的成员集合与规范模型总体不同。
# 若仍使用规范名称发布，该名称在不同时间就会指代两组不同成员，因此下方防护要求任何缩小运行都为自身模型总体指定名称。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单条目说明要拟合哪个估计器，但不说明当前有哪些特征列、逐步向前验证折位于何处，也不说明哪些（标的、时间戳）组合同时具有特征行和标签。
# **规划**会推导上述全部信息——从声明和 `config/setup.yaml` 中的折边界得到每项训练及预测身份——而无需持有据此推导的数据。
#
# 这一区分在此处比本书其他任何地方都重要。*已解析*请求会携带准备好的折，而本案例研究使用分钟面板：每个配置持有一个已解析请求，就会让同一设计矩阵在内存中重复一份。
# 规划会在第一次拟合前预估整套配置的执行开销，完成后只保留计划。执行时折在外层、配置在内层循环，因此无论声明了多少配置，内存中一次只保留一组准备好的折。
#
# 计划就是模型总体，在拟合任何内容之前写定。下表需要检查四点：
#
# - **同一标签内的 `feature_count` 和 `eligible_rows` 应相同。** 若某行不同，说明相邻配置是在不同样本上测量的。
# - **`folds` 在所有行中相同**，并且等于逐步向前验证切分的数量。
# - **`validation_start` 和 `validation_end` 覆盖开发样本范围**，不应包含留出期尾部。
# - **`checkpoints` 是本规划与线性模型规划不同之处。** 它表示每个配置会在哪些训练状态发布预测。将其乘以行数，就得到本笔记本即将创建的候选模型数量。
#
# 不同标签之间的 `eligible_rows` *应该*不同：六十分钟前向窗口比五分钟窗口更早耗尽，因此较长期限一开始就有更少可评分的决策时点。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="07_gbm",
)
plan = plan_models(study, requests=requests)

planned = planned_model_plan(plan)
planned.select(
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
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型总体
#
# `run_model_population` 会拟合计划中的每个请求。对一个请求，它逐折执行以下步骤：
#
# 1. 取出该折训练窗口内的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会将缺失值路由到专门的分支，因此此处用中位数填补会向模型提供一个从未观测到的值；
# 3. 按声明的提升迭代次数拟合模型；
# 4. 在每个检查点上预测该折验证行，只使用截至该轮已构建的树。
#
# 第 4 步使一次拟合产生多个结果。各折预测按检查点拼接为覆盖整个验证期的一条序列，每个检查点都作为拥有独立身份的预测集注册。
#
# **特征量化到多少个分箱属于模型设置，而不是机器属性。** LightGBM 在尝试分裂前会先将每个特征的数值分箱；同一数据使用 63 个分箱和 255 个分箱会生成不同的树。
# 因此，`config/setup.yaml` 会显式声明 `max_bin`。若直接采用当前设备默认值——GPU 默认 63、CPU 默认 255——同名配置的两次运行就可能拟合不同模型，
# 却仍注册在同一名称下。
#
# **调用发布的是一个模型总体**：一个命名且不可变的预测集清单，在第一次拟合前写定。之后每个成员都必须存在且完整，下游比较才有明确对象——
# `14_backtest` 回测的是该模型总体，而非注册表中碰巧存在的预测。
#
# **一个模型总体覆盖所有四个标签**，因为一次运行拟合所有标签，模型总体正是该次运行声明的成员集合。总体一经写入便不可变；
# 因此，若笔记本每次运行只拟合一个标签，却使用同一名称，第一次运行发布后，第二个标签的运行就会被拒绝。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的模型总体哈希。估计器参数变化与菜单变化一样，都会改变每个训练身份；
# 因此重拟合后虽然使用同一名称，却是另一个模型总体。若未明确告知要替代哪个快照，注册表会拒绝写入。该继承关系是区分各代模型总体的唯一记录。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-gbm-validation-v1"
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时 `reused` 不会为零。每个身份都会从输入重新推导，注册表中已有相匹配的记录，运行器会返回已存储结果而不再拟合——因此不变地重跑本笔记本，成本仅为读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要增加运行，请在工作区中打开该研究；工作区有自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("nasdaq100_microstructure", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_15m"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 会从菜单已声明的配置中选择子集。若要新增配置，在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并将 `leaves_127_huber` 加入标签菜单的 `gbm:` 项下。
# 编辑已有预设会改变该配置的身份，因此结果会在旧记录旁注册为新行，而不会替换旧记录。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余事项。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置、每个检查点一行。`ic_mean` 是**信息系数**：在每个决策时点按模型预测对成分股排序，再按它们随后获得的收益排序，
# 计算两种排序的相关性，并在验证期内取平均。它衡量模型能否正确排列标的；零表示没有关系。
# 日内数值小于本书其他部分的日线期限 IC：分钟级收益大多是噪声，因此在这些期限上，几千分之一的稳定秩相关已是实际效应。
# 五分钟标签和六十分钟标签所含噪声不同，跨标签并排比较正是多标签运行的用途。
#
# **此处的 `ic_n_days` 不统计天数。** 该列名来自日线案例研究：其中每个决策日期产生一个横截面。本案例研究每分钟作出一次决策，
# 因此存储的计数是*决策时点*数量——验证期内有数万个。它仍可用于比较配置，因为每个配置都按相同方式计数；但不要将它解读为交易日数。
#
# 覆盖率按**每个标签自身的最大值**判断。各期限可评分的决策时点数量原本就不同；若使用全局最大值，会因与模型无关的原因将某个标签的所有配置标为不完整。
# 在同一标签内，若某配置只测量了较少的决策时点，其 `ic_mean` 就是在由自身选择的样本上取平均，因此无法与相邻配置直接比较。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    # 回归预测用于与该同源方向标签进行方向性评分；本案例研究的方向标签有三种状态，而评分器只接受二元同源标签，因此此处为空。
    # 将它与 AUC 并列保留，便于将两个 null 视为同一个事实，而非两项缺失测量。
    "direction_label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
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
# 若拟合了主标签，主标签会排在前面。若子集运行未包含主标签，则按实际拟合的标签排列面板，而不使用缺失的标签。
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
# `ic_mean` 使四个标签可以放在同一坐标轴上。对回归标签，它按预测收益对成分股排序；对 `fwd_dir_15m`，它按预测概率排序，
# 再与该分类标签离散化而来的连续收益计算相关性。两种情况使用相同的衡量方式，因此分类器和三个回归模型可以并列阅读。
#
# **本案例研究的所有行中，`auc_mean_daily` 都是 null**；这值得说明，因为这是建模决定，而非数据缺口。AUC 需要二元结果。
# 本案例研究的方向标签有三种状态——下跌、平坦、上涨——因此不满足二元条件，分类行不计算 AUC。
#
# 回归标签仍可用这种方式评分，将其与自身收益离散化得到的方向标签对照：按预测收益排序，再判断该成分股是否上涨。`config/setup.yaml` 只声明了一种这样的切分，
# 即 `fwd_dir_15m` 是从 `fwd_ret_15m` 切分得到的。但注册表也有意拒绝这样做。将三状态标签折叠为“涨或不涨”，会把平坦类并入下跌类，
# 因此其中的“上涨”指的是*超过中性区间的上涨*，而排序评分却把它当作普通上涨——同一列中包含两个不同事件。评分器不会静默记录这种结果，而是跳过任何非严格二元的关联标签。
#
# 因此此处该列保持 null，`auc_scored_against` 也不指向任何标签。保留这两列，是因为同一笔记本也会用于方向标签为二元的案例研究，届时它们会有值。
# 对本案例研究，**IC 是唯一可用于跨标签比较的指标**；这就是上文所述要点：分类器和三个回归模型只能按 `ic_mean` 比较，不能按其他指标比较。

# %% tags=["results"]
by_label = (
    catalog.group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_times=pl.col("ic_n_days").max(),
        full_coverage=pl.col("full_coverage").sum(),
        best_ic=pl.col("ic_mean").max(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("label")
)
by_label

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条线跟踪一个配置随树数量增加而变化的样本外 IC。这正是检查点维度要生成的图，它能区分单个训练结束数值无法说明的两种情况。
#
# 一条曲线先升后降，说明最佳点在内部：模型起初仍在学习，随后开始拟合训练窗口，损害了验证折表现。若曲线无明显趋势地在零附近波动，
# 则模型原本就没有可学习的信息，其最高点只是噪声碰巧达到峰值的位置。两种情况都可能产生看起来不错的最大值，因此区分它们很重要。
#
# 图中只绘制覆盖完整的配置，且各面板共用 x 轴，因此比较的是相同训练长度下的不同期限，而非每个期限各自的最佳点。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    # 不使用 `slate`：#1a2d4a 与平方误差使用的 `blue` 色调接近，在读者同时查看四个面板的图例中会难以区分。
    "multiclass": COLORS["recede"],
}


def objective_of(name: str) -> str:
    """从声明的配置名称中读取损失函数。"""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
drawn_objectives: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for config_name in members:
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数只显示一个图例项，而不是每个配置都显示：颜色表示损失函数；五十条带名称的线会淹没这一信息。
                    showlegend=objective not in drawn_objectives,
                    line=dict(color=color, width=1.5),
                    opacity=0.75,
                ),
                row=row,
                col=1,
            )
            drawn_objectives.add(objective)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 零以下曲线的数量由数据帧决定，因此 alt text 应读取实际情况，而不是预先断言：若某面板并非全部为正却被描述为全部为正，就是被数据反驳的说法。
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
    "error, copper for Huber, muted grey-blue for multiclass. One panel per declared label, "
    "sharing the iteration axis, each carrying a dashed zero line. Counted from the underlying frame, the "
    f"lines that dip below zero at some checkpoint are {dip_text}. The vertical scale is "
    "thousandths throughout, which is what a fifteen-minute horizon supports.",
)

# %% [markdown]
# 曲线是否有趋势、趋势方向为何，不能仅从一页重叠曲线中判断。下方数据帧会量化这一点：对每个配置计算最后一个检查点 IC 减去第一个检查点 IC，
# 并判断最佳检查点是否位于内部而非两端。仍在学习的模型会呈现正向变化和内部峰值；过拟合的模型会呈现负向变化；没有可学习内容的模型则会使变化围绕零分布，峰值位置也较分散。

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
# 下图取每个配置的最终状态，去掉检查点维度，因此所有配置都在相同训练量下比较。这种比较不需要事后作出选择。
#
# 各面板中的配置顺序保持一致，按主标签上的排名排列；若某个面板没有按顺序下降，就说明该期限对网格给出了不同排序。
# 三个期限的网格搜索正是要得到这一结果：在更换期限后仍保持的排序属于模型本身，不保持的排序则属于期限差异。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_final = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    # 菜单声明了不同配置的标签——分类标签就是如此——保留自身成员，并将其追加到共享排序之后，而不删除这些成员。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_final.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                objectives[objective_of(name)] for name in panel.get_column("config_name")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_final.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_final.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_final.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_final.update_layout(
    title="The grid does not keep one order across the three horizons",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_final,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per declared label, bars coloured by loss function and held in the primary label's "
    "ranking order across every panel. The primary panel descends by construction; whether the "
    "others do is the comparison the figure exists for. Every panel carries a dashed zero line "
    "and the vertical scale is thousandths of rank correlation.",
)

# %% [markdown]
# 下方数据帧将图中的现象量化：对每个标签，计算它对配置网格的排序与主标签排序之间的秩相关。数值接近 1 表示期限变化几乎不改变排序；
# 数值接近 0 表示一个期限下的胜出网格无法提供另一个期限下谁会胜出的信息。

# %% tags=["results"]
shared = final.filter(pl.col("config_name").is_in(config_order))
order_ic = shared.filter(pl.col("label") == order_label).select("config_name", "ic_mean")
agreement = (
    shared.join(order_ic, on="config_name", suffix="_primary")
    .group_by("label")
    .agg(
        shared_configurations=pl.len(),
        rank_agreement=pl.corr(
            pl.col("ic_mean").rank(), pl.col("ic_mean_primary").rank(), method="pearson"
        ),
        best_ic=pl.col("ic_mean").max(),
    )
    .sort("label")
)
print(f"compared at {final_iteration} boosting iterations")
agreement

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注什么
#
# **学习曲线说明检查点维度是否带来了价值。** 若每个配置的最高 IC 检查点都是最后一个，十个检查点只增加了存储成本而没有带来收益，网格直接在末尾评分即可。
# 若峰值位于内部且曲线随后回落，提前停止就确实是一个需要调节的参数；`trees_effect` 数据帧会显示哪些标签存在这种情况。
# 阅读配置排序之前，应先看该数据帧：它能区分网格中模型容量是否产生了约束作用。
#
# **期限比较是能够推广的发现。** 对十五分钟收益和六十分钟收益进行提升训练时，代码和特征都相同，唯一变化的是标签的预测距离。
# 排序一致的部分反映模型特性；排序不一致的部分反映期限差异，因此不能只因配置在一个期限上胜出，就将其选择推广到另一个期限。
#
# **结合覆盖率列阅读排序，否则会被误导。** 某配置在部分决策时点上的预测若退化为近似常数，就无法在这些时点贡献秩相关；
# 因此其 `ic_mean` 是在配置自身选择出的样本上取平均。`full_coverage` 标记了在所有时点上均完成测量的配置，图表只绘制这些配置。
#
# **此处各期限的绝对 IC 都很小，这符合日内预测的实际情况。** 日线期限的股票信号 IC 通常以百分位计；分钟级信号达到千分之几就可能有效，
# 因为五分钟或十五分钟收益几乎全是噪声。可以通过 `by_label` 数据帧检查 IC 是否随期限上升，这也是噪声论证所预期的方向。
# IC 本身无法回答这些模型是否可交易——这些期限下头寸会频繁换手，最终由成本决定，而本笔记本未计入成本。
#
# **这些结果都不用于模型选择。** 目录中的首行是在十个检查点和整个网格中取到的最大值；若把它当成一次实验的结果，就会把停止位置带来的影响误归因于模型。
# 选择依据是本笔记本刚发布的模型总体在验证集上的回测 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中进行。
#
# **已知局限。** 此处的 IC 是逐时间戳秩相关的平均值，没有校正前向收益窗口重叠带来的序列相关，因此它是排序诊断而非检验。
# 网格在学习率和特征固定时改变模型容量与损失函数，无法说明二者与学习率或特征之间的交互作用。
# 案例研究运行到本笔记本时，验证折已经被反复查看；此处所有数值都在这些验证折上测量。
#
# **下一步：** [`08_dl_nlinear`](08_dl_nlinear.ipynb) 是四个序列模型中的第一个；它改变的是输入给模型的数据形状，而非模型的表达能力。
# 到目前为止，所有模型每个决策分钟只读取一行汇总特征；NLinear 会读取每项特征最近几分钟的序列，并将该窗口映射为预测。
# 近期路径是否包含汇总行没有的信息，是本笔记本之外的另一个问题。
