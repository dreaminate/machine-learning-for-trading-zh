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
# <a id="etfs-a-neural-network-on-the-same-flat-table-and-what-an-ensemble-of-them-costs"></a>
#
# # ETF：在同一张扁平表上训练神经网络，以及集成模型需要付出的代价
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 读取同一个设计矩阵：每个基金在每个决策日占一行，
# 每个特征占一列，不把这些行视为按时间排序。两者能表达的内容不同。带惩罚项的线性模型为每个特征分配一个
# 系数，并能在一组近乎重复的列之间分散权重。树集成能够表达交互——在由其他特征划定的区域内评估某个特征的
# 条件——但它通过每次分裂选择一列来形成交互，而这里的特征集存在**共线性**：多个列携带的信息几乎相同，
# 因而究竟选中哪一列近乎任意。
#
# 在同一张表上训练神经网络，是对同一问题的第三种回答。它的第一层会对所有特征加权求和，因此和线性模型一样，
# 无须在相关列之间做选择；其后的非线性使这些加权和可以组合成线性模型无法写出的交互。这正是这里尝试神经网络
# 的理由，而不是因为普遍偏好神经网络：在前两个 notebook 中彼此牵制的两种性质，在这种架构里并不明显冲突。
#
# **TabM 是一种集成模型，集成本身就是重点。** 对若干个独立初始化的网络取平均，是让小表格上的神经网络拟合
# 不那么不稳定的常见方法，代价是要训练多个网络。TabM 大部分只训练一个网络。所有成员共享一个两层网络，
# 即骨干网络。随后，每个成员各自拥有两个小部件：一个为每个隐藏单元保存一个数值的向量，它逐元素乘到骨干网络
# 的输出上；以及一个将缩放后的输出转换为预测值的专属末端线性层。最后对各成员的预测取平均。因此，成员之间
# 的差别是各自的一个向量和一个输出层，而共享骨干网络的两层宽度都等于隐藏层维度；这就是增加成员时，模型规模
# 增长远慢于分别训练同样数量网络的原因。这里的参数网格同时改变两个维度：共享骨干网络的宽度和成员数量。
#
# **神经网络在每个训练轮次都有一个有意义的状态**，类似于提升模型在每次迭代后都有一个状态，而线性拟合没有。
# 一个**训练轮次**是对训练行的一次完整遍历。这里的配置训练 200 轮，每 25 轮保存一次权重，因此每个配置会
# 产生 8 个可评分模型，而不是一个，并且每个模型都单独登记。下游真正需要计数的是配置数乘以检查点数，而不是
# 配置数本身。
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明权重共享集成的成员共享哪些部分、各自保留哪些部分，以及为什么 *k* 个成员的成本远低于 *k* 个网络。
# - 从已声明的配置中读出训练轮次安排，并说明该次运行会为它发布多少个可评分模型。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分仍在学习的模型和已经开始拟合训练窗口的模型。
# - 说明为什么在看到结果后再比较各配置各自表现最好的训练轮次属于事后选择，以及本案例研究在哪个环节
#   合理地进行这种选择。
# - 识别模型何时对某个日期的所有基金都预测了几乎相同的数值，说明为何该日期对排序指标没有贡献，并了解
#   如何将这样的配置排除在比较之外。
#
# **书中参考**：第 12 章第 12.3 节（深度学习替代方案）。第 6 章第 6.7 节（搜索核算和运行记录）介绍了
# 本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折，且 [`06_linear`](06_linear.ipynb) 和
# [`07_gbm`](07_gbm.ipynb) 已拟合与本 notebook 并列的两个模型群体。
#
# **写入内容**：每个配置对应一次训练运行，每个配置的每个训练轮次检查点对应一组完整的验证集预测，写入
# `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名的模型群体。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将该群体与其他模型系列进行比较，
# [`14_backtest`](14_backtest.ipynb) 会对每个成员进行回测，并依据验证集回测 Sharpe 进行选择。**选择在那个
# notebook 中进行，而不在这里进行。** 下方的排序结果展示模型容量和训练时长对排序指标的影响；它不做选择。

# %%
"""在滚动前推各折上拟合已声明的 ETF 表格神经网络群体。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    primary_label,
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
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
DEVICE: str = ""

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 标签和模型
#
# 标签是前面 notebook 拟合的两个标签：`fwd_ret_21d` 表示决策日之后 21 个交易日的总收益，另一个是五日版本
# `fwd_ret_5d`。每个标签都在 `config/training/{label}.yaml` 中有自己的训练菜单；本 notebook 拟合两者的并集，
# 因此这个模型系列覆盖与线性模型和提升模型相同的预测期限，下游也无需处理一个从未拟合过的期限。需要只运行
# 其中一部分时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 菜单列出了三个配置，每个配置都对应 `case_studies/config/tabm/` 中的一个预设。`hidden_dim` 是共享网络的宽度，
# 即每一层包含多少个单元；`n_members` 是参与平均的、经缩放的该网络视图数量。三个配置同时调整这两个维度，
# 从 64 个单元和 4 个成员增加到 256 个单元和 16 个成员，因此这个网格考察的是：在基金数量少于 100 的横截面上，
# 更大且平均成员更多的模型是否表现更好；它无法区分宽度和集成规模的影响。`dropout` 是每次训练时随机关闭
# 单元的比例，用来防止网络过度依赖其中任何一个单元。
#
# `n_epochs` 和 `checkpoint_interval` 与架构一起声明，而不是在这里传入，因为它们决定每个配置需要生成多少组
# 预测：训练 200 轮、每 25 轮保存一次，共有 8 组。如果运行时悄悄少训练了几轮，就会在同一名称下发布不同的模型群体。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
# 这个模型系列的每一行都使用同一种网络，因此这里省略了线性和提升模型菜单中会变化的估计器列，所有差异都由
# 已声明的参数体现。
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行所声明的成员集合与规范模型群体不同。模型群体
# 写入后不可变，所以这类运行必须使用自己的名称发布。将已加载的行与完整声明目录进行比较，可以发现这两项设置
# 中的任意一项是否缩小了范围，并在这里直接指出，而不是等到后面某个单元因哈希问题报错。
#
# 同一个单元还会检查计算设备。在 GPU 上训练的网络与在 CPU 上训练的同一网络会以不同顺序累加数值，最终得到
# 不同权重，因此设备是拟合模型的一部分，会记录在计算身份中，而非作为附注记录。`PUBLISHED_DEVICE` 是该模型群体
# 实际拟合所用的设备。运行器不会用 CPU 替代请求的 GPU 后仍以已发布名称写入另一个模型，因此在没有 NVIDIA 显卡的
# 机器上，本 notebook 会在下一个单元停止；可设置 `DEVICE="cpu"`，并传入 `POPULATION_NAME`，在该设备上拟合同一网格。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
print(f"training device: {device}")

if (
    narrows_declared_catalog(study, "tabular_dl", configs) or device != PUBLISHED_DEVICE
) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not the complete declared catalog on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单项说明要拟合哪种网络，但不说明当前有哪些特征列、滚动前推各折的边界在哪里，也不说明哪些基金日期组合
# 同时具有特征行和标签。**解析**请求时会查明这些内容：读取标签和特征文件，根据 `config/setup.yaml` 中的滚动
# 前推参数计算各折边界，并确定每次拟合应当预测的确切行集合。
#
# 解析过程只读取输入，不进行拟合，因此可以在训练开始前检查计划。需要核对四项：
#
# - **同一标签的所有行中，`feature_count`、`eligible_entities` 和 `eligible_rows` 应一致。**它们分别表示设计矩阵
#   的宽度、ETF 数量，以及待预测的基金日期组合数量。如果某一行不同，就说明该配置使用了不同于其他配置的样本，
#   其结果无法与其他配置比较。
# - **`folds` 应处处相同**，并且等于 `05_evaluation` 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段不得出现在这里：它会在案例研究结束时评分
#   一次；若它在此窗口中可见，就意味着它曾被用于选择。
# - **`checkpoints` 应为 8**，与上文声明的训练轮次安排一致。用它乘以行数，就能得到本 notebook 即将创建的候选模型数。
#
# 每一行还带有一个 `training_hash`，它是该计算的身份标识，由所有可能改变结果的因素共同决定。
# [`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了哈希的组成以及由此产生的含义。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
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
# ## 3. 拟合模型群体
#
# `run_model_population` 会拟合每个已解析的请求。对于一个请求，它会遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的行；
# 2. 用训练窗口中该列的中位数填补缺失特征值，然后将每列标准化为均值为 0、方差为 1——这两步都只在训练行上
#    拟合，再应用于验证行，因此验证窗口的信息不会进入拟合。神经网络需要这样处理，树模型则不需要：对尺度相差
#    数个数量级的输入进行梯度下降时，某个方向的步长会过大，另一个方向的步长又会过小；
# 3. 按声明的轮数训练，每 25 轮将权重写入磁盘；
# 4. 使用每组已保存的权重预测该折的验证行。
#
# 第 4 步使一次训练运行能够产生 8 组结果。各折预测会按检查点拼接成一个覆盖整个验证期的序列，每个序列都会作为
# 具有独立身份的预测集单独登记。准备某一折——截取窗口、填补缺失值、标准化——取决于数据而非网络，因此多个配置
# 可以共享这部分工作。若将未解析的请求交给运行器，它会在外层遍历各折、内层遍历各配置，从而共享这些准备工作。
# 这里先解析请求，才能基于真实数据展示上面的计划；代价是每个配置都要单独准备自己的各折。在这样的横截面规模上，
# 这只需几秒钟，却能换来训练开始前即可检查的计划。
#
# **该调用发布的是一个模型群体**：一个有名称、不可变的预测集列表，列出将要生成的预测集。列表在首次拟合前根据已
# 解析的规格计算并写入，之后每个成员都必须存在且完整。这样下游比较才有明确定义——`14_backtest` 回测的是这个
# 模型群体，而不是登记表中碰巧存在的任意预测；因此，若某个配置引发异常，整个调用都会失败，而不会发布缺少一个
# 成员的模型群体。已完成的内容仍会保留登记，重新运行时只训练缺少的部分。
#
# `SUPERSEDES_POPULATION` 声明本次运行打算延续以该名称发布的沿革，`SUPERSEDES_LIVE` 则无需引用哈希即可表达这一点。
# 模型群体是预测身份的集合，因此任何会改变训练身份的因素——包括改变训练轮次安排或配置菜单——都会在同一名称下
# 产生不同的模型群体；若不说明它取代了哪个快照，登记表就会拒绝写入。该沿革是区分各代模型的唯一记录，并写入
# `official_populations.supersedes_hash`，无法从本源码中还原。显式填写的哈希必须等于登记表每次发布时更新的值；
# `supersedes_for_run` 则根据登记表解析声明，并在提交后会遭拒的情形下不提供该值——例如读者的干净克隆中，
# `run_log/` 被 git 忽略且不存在任何代次；或者调用者使用自己的 `POPULATION_NAME`。
# 无论默认设置为何，缩小规模的运行都会解析为空：缩减后生成的模型群体会随写入它的工作区一起丢弃，因此没有可延续的沿革。
#
# 默认名称是与下游 notebook 之间的约定——`13_model_analysis` 和 `14_backtest` 会按名称解析该模型群体——而非方便
# 阅读的标签。因此，缩小成员集合的运行必须传入自己的名称。

# %%
population_name = POPULATION_NAME or "etfs-tabular_dl-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个身份都会根据输入重新推导，登记表中已有匹配的行和保存的权重，运行器会返回
# 已存储的结果而不重新训练。因此，不作改动地重跑本 notebook，耗时相当于读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在工作区中打开该研究；工作区有自己的登记表和产物，同时读取相同的标签
# 和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "tabular_dl", labels=["fwd_ret_21d"], config_names=["tabm_s", "tabm_xl"]
# )
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单已声明配置的一个子集；如果名称未在菜单中声明，会直接报错，而不会悄悄少拟合一些模型。
# 若要拟合新配置，请在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，并在相应标签的菜单 `tabular_dl:` 下列出
# `tabm_xl`。编辑现有预设会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不是替换旧结果；这也包括决定
# 模型群体包含多少成员的 `n_epochs` 和 `checkpoint_interval`。
#
# 为本次运行设置专属的 `population_name`：一个名称永久对应一组成员，拿它指代另一组成员会报错。所有下游流程都从
# 登记表而非 notebook 读取数据，因此以这种方式生成的预测会在你的工作区中，与本仓库附带的预测一样参与选择和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明了其余内容，包括如何先在缩减后的标的范围内演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置和训练轮次检查点对应一行，数据从登记表中读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测
# 对基金排序，再按基金之后实现的收益排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。它衡量模型
# 对横截面排序是否正确，取值为 0 表示两者没有关系。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数，并决定下方哪些行可以相互比较。如果网络在某个日期对每只基金都
# 预测出几乎相同的数值，该日期就没有可供排序的差异；常数预测与任何对象都没有排序相关性，因此这个日期会从均值
# 计算中剔除。这样一来，该配置的 `ic_mean` 就是对它恰好保持非退化的日期取平均，与相邻配置所用的样本不同。
# `full_coverage` 标记在该标签所有可用日期上都完成测量的行，下方所有图表都只使用这些行。
#
# **覆盖率在每个标签内部判断，而不是跨标签判断。**21 天标签比 5 天标签更早耗尽前瞻窗口，所以在任何模型拟合前，
# 它可评分的日期就更少；若使用一个全局最大值，就会因为与模型毫无关系的原因，将整个 21 天网格标为不完整。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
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
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular_dl execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在前面。如果某次子集运行未包含主标签，则按实际拟合的标签排列各面板，而非按一个
# 不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(12)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮次的影响
#
# 每条线跟踪一个配置的样本外 IC 随训练轮次增加而发生的变化。检查点这一维度就是为了生成这张图，它能区分单个
# 训练结束时的数值无法区分的两种情况。
#
# 一条先升后降的曲线有一个内部最优点：网络起初仍在学习，随后开始拟合训练窗口，代价是验证折上的表现下降。
# 一条没有趋势、只在 0 附近游走的曲线则从一开始就没有可学到的规律，其最高点只是噪声恰好达到峰值的位置。这两种
# 曲线都可能产生看起来不错的最大值，因此配置不能按这个最大值来评判。
#
# 每个标签单独占一个面板，并使用各自的纵轴尺度；若共用坐标轴，一个确有可学习内容的期限和一个没有可学习内容的
# 期限会被平均到一条难以区分的带状区域中。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 菜单顺序与第 1 节数据框显示的顺序相同，也是预设逐步提高容量的顺序。若按格式化后的参数字符串排序，128 会排在 64 前面。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
# 每个配置使用一种颜色，因此同一配置在两张图中的颜色保持一致。三个配置对应三种不同的线条颜色；如果增加第四个配置，
# 就需要第四种颜色，而不能循环使用色板，让两个配置显示为同一种颜色。
line_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["positive"]]
if len(config_order) > len(line_colors):
    raise ValueError(
        f"{len(config_order)} configurations against {len(line_colors)} distinct line colours; "
        "add colours rather than letting two configurations share one"
    )
color_of = dict(zip(config_order, line_colors, strict=False))

fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in config_order:
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        if not series.height:
            continue
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=row == 1,
                line=dict(color=color_of[config_name], width=2),
                marker=dict(size=6, color=color_of[config_name]),
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against training epoch, by configuration and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 每个面板的取值范围及其中有多少条线穿过零点，都是数据框中的实际信息，因此图表描述会读取这些值，而不是直接断言。
panel_facts = {
    row["label"]: row
    for row in curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against the number of training epochs "
    "completed, one line per configuration in dark navy, copper and gold, with a marker at each "
    "saved checkpoint. One panel per label, each with its own vertical scale and a dashed zero "
    f"line. {panel_text}.",
)

# %% [markdown]
# <a id="comparing-the-three-at-the-same-training-length"></a>
#
# ### 在相同训练时长下比较三个配置
#
# 下图取每个配置的最终状态，去掉检查点这一维度，因此三个配置的训练量相同。这种比较不需要事后再作选择。两个面板
# 中配置的顺序相同，均遵循菜单中的声明顺序；菜单同时逐级提高网络宽度和成员数。因此，面板若朝某个方向呈现趋势，
# 就表示模型容量改变了该期限的排序指标；若没有趋势，则表示模型容量没有改变该指标。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort("label", "config_name")
)

fig_capacity = make_subplots(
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
    fig_capacity.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[color_of[name] for name in panel.get_column("config_name")],
        ),
        row=row,
        col=1,
    )
    fig_capacity.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_capacity.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_capacity.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    title_text="Configuration (in the order the training menu declares them)",
    row=len(panel_labels),
    col=1,
)
fig_capacity.update_layout(
    title="Validation IC at the final epoch, by capacity and label",
    height=300 * len(panel_labels),
    width=900,
    showlegend=False,
    margin=dict(t=90),
)
capacity_text = ". ".join(
    "The {} panel runs from {:+.3f} to {:+.3f} with {} of {} bars above zero".format(
        label,
        final.filter(pl.col("label") == label).get_column("ic_mean").min(),
        final.filter(pl.col("label") == label).get_column("ic_mean").max(),
        final.filter((pl.col("label") == label) & (pl.col("ic_mean") > 0)).height,
        final.filter(pl.col("label") == label).height,
    )
    for label in panel_labels
)
show_plotly_with_alt(
    fig_capacity,
    "Bar charts of mean validation information coefficient at the final training epoch, one bar "
    "per configuration in menu order and coloured as in the previous figure. One panel per "
    f"label, each with its own vertical scale and a dashed zero line. {capacity_text}.",
)

# %% [markdown]
# <a id="how-far-the-epoch-count-moves-a-configuration"></a>
#
# ### 训练轮数对配置的影响有多大
#
# 上面两张图衡量的是不同内容，这个数据框将它们放在同一尺度上。`across_configs` 是三个配置在最终训练轮次时的
# IC 范围，对应模型容量图所示的内容。`median_within_config` 是单个配置在自身 8 个检查点上的 IC 范围中位数，
# 对应曲线图所示的内容。如果后者更大，停止训练的位置对排序指标的影响就大于架构；报告每个配置自身表现最好的
# 检查点，就相当于把 8 次抽取中的最大值当作一次结果来报告。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "config_name"])
)
epoch_against_capacity = (
    spread.group_by("label")
    .agg(
        configurations=pl.len(),
        across_configs=pl.col("ic_final").max() - pl.col("ic_final").min(),
        median_within_config=pl.col("checkpoint_range").median(),
    )
    .with_columns(checkpoint_dominates=pl.col("median_within_config") > pl.col("across_configs"))
    .sort("label")
)
epoch_against_capacity

# %% [markdown]
# 此比较背后的数据按每个配置一行列出：该配置在自身各检查点中达到的最低和最高 IC、最高点所在位置，以及最终结果。
# 若峰值出现在第一个或最后一个检查点，就处于训练安排的边界；这与中间位置出现峰值不同，它意味着有效的训练时长
# 可能在已搜索范围之外。

# %% tags=["results"]
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **训练轮次检查点是配置的一部分，而非拟合方式的细节。**三个已声明配置各有 8 个检查点，因此每个标签对应 24 个
# 候选模型。`epoch_against_capacity` 数据框可以用来判断这一区分是否有实际作用：比较单个配置在自身训练过程中
# 覆盖的变化范围，与固定训练时长下各配置之间的变化范围。如果前者与后者相当，那么看过曲线后再选择停止点，对排序
# 的影响就与选择架构差不多大。这就是为何每个检查点都单独登记为一个预测集，而不是让每个配置只报告自身表现最好的检查点。
#
# **阅读排序结果时要结合覆盖率列，否则会被误导。**如果网络趋于对每只基金预测几乎相同的数值，那么这些日期上就
# 不会产生排序相关性，其 IC 实际上是对仍保持非退化的日期取平均。`ic_n_days` 会让这一点显现出来；[`06_linear`](06_linear.ipynb)
# 中最强的 L1 设置通过另一种机制产生了相同的失效模式。对模型自身选出的样本集合取平均，得到的就不是有效指标。
#
# **模型容量不是可以一味调大的旋钮。**在不足 100 只基金、数百个特征的横截面上，这个网格将网络宽度和集成规模
# 同时提高了 4 倍。较大的网络有更多方式精确描述训练窗口，而在这么小的面板中，它能发现的额外结构并不多；因此，
# 从容量图中应关注排序指标是否发生变化，而不是哪一端胜出。在更宽的面板上——标的数量达到数千而非几十——同一网格
# 通常会有不同表现；在为最大配置投入一轮搜索之前，应先在自己的数据上作这样的比较。
#
# **集成结构使得这次搜索的成本足够低。**对 *k* 个独立训练的网络取平均，需要 *k* 次训练运行。共享骨干网络、
# 让每个成员只拥有自己的缩放向量和输出层，成本接近一次训练；并且参数数量随 `n_members` 增加的速度远低于每个
# 成员都使用独立网络的情况。这是其他架构也值得认识的一种设计取舍：如果集成的作用来自平均掉初始化噪声，而不是
# 成员确实是不同模型，那么即使共享大部分参数，仍能保留大部分收益。
#
# **以上内容都不负责选择模型。**IC 衡量预测对横截面的排序是否正确，而不是交易这些预测的策略在计入成本和换手后
# 是否赚钱。这是不同的问题，一个配置可能在前者胜出、在后者落败。选择依据是本 notebook 刚发布的模型群体在验证集
# 上的回测 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中进行；检查点本身也是被选择的对象之一。
#
# **已知局限。**IC 是每日排序相关性的平均值，没有校正重叠的 21 日收益所产生的序列相关性，因此它是排序诊断指标，
# 而非统计检验；它也没有给出区间来判断这些配置彼此之间，或与线性和提升模型之间是否存在差异。这个网格在 dropout、
# 学习率和批量大小固定时同时改变网络宽度和集成规模，因此无法将差异归因于其中某一个维度。检查点安排以 25 轮为步长，
# 搜索至多 200 轮的训练时长，因此无法说明该范围之外的情况。而且，本 notebook 中的所有数值都来自验证折；案例研究进行
# 到这里时，这些验证折已经被反复查看过许多次。
#
# **下一步**：[`09_dl_lstm`](09_dl_lstm.ipynb) 不再将每个决策日视为独立行，而是把每只基金的近期历史作为一个序列
# 输入网络。这是目前这三个模型系列都无法利用的信息。
