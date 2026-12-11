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
# <a id="cme-futures-regularizing-a-design-matrix-built-in-blocks"></a>
#
# # CME 期货：对按区块构建的设计矩阵进行正则化
#
# 资产池中的 30 种产品由 69 个特征描述，但这些特征并非一个无法区分的集合，而是按特征族组织。其中 11 列衡量**carry**——持有期货仓位并等待价格向现货收敛时取得的收益——
# 形式包括水平值、百分位数、板块内排序、两个窗口的 z 分数，以及 carry 与动量的交互项。另有 8 个滚动夏普比率特征、7 个动量特征和 7 个波动率特征。
# 同一特征族中的列按构造方式彼此近似；不同特征族之间则不是如此。
#
# 这种区块结构改变了惩罚项需要实现的作用。若设计矩阵的列全是同一信号的不同变体，值得保留的方向只有一个，收缩方法可以找到它。
# 此处则有多个方向，问题在于足以压缩每个特征族的惩罚强度，能否同时保留不同特征族之间的差异。**正则化**——在拟合目标中加入对系数大小的惩罚——
# 是这里采用的工具，本笔记本将比较惩罚强度。
#
# 该截面也不同于股票资产池。对这些产品排序，意味着将玉米、十年期国债和原油放在一起比较；它们的收益波动率相差一个数量级，驱动因素也几乎没有共同之处。
# 在这样的资产池上计算截面信息系数，可靠性不如在一组可比资产上计算；解读下方结果时应牢记这一点。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读取某案例针对某个标签声明的模型集合，并说明每个声明名称对应的估计器和超参数。
# - 将这些声明与磁盘上的数据绑定，并在拟合前检查所有配置是否会在相同产品、日期和验证折上评估。
# - 在前向验证折上拟合一组模型，并为每个配置发布完整的验证预测结果。
# - 区分惩罚项对区块化特征集的两种作用——将同一特征族中的成员相互收缩，或选中其中一个并把其余系数置零——并从结果判断当前数据更支持哪一种。
# - 识别信息系数偏高是否由于某模型评分日期少于其他模型，并用预测覆盖率排除这种情况。
# - 在两个预测期限上运行同一网格，并解读二者的差异。
# - 将自定义配置运行结果写入私有运行日志副本，并与本项目提供的配置在同一口径下比较。
#
# **教材对应内容**：第 11 章（机器学习流水线）。第 6 章第 6.7 节（搜索核算与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定前向验证折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整验证预测，记录在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，
# 并归入一个命名的模型集合。 [`13_backtest`](13_backtest.ipynb) 会读取该集合，将每个成员与等权基准比较，并依据验证回测夏普比率作出选择。
# **选择在该阶段进行，而非本笔记本。** 本笔记本按信息系数对配置排序，用来展示正则化对区块化特征集的影响；该排序不作任何选择。

# %%
"""在前向验证折上拟合已声明的 CME 期货线性模型集合。"""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.cme_futures.research_workflow import supersedes_declaration
from case_studies.research import (
    SUPERSEDES_LIVE,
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
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""

# %%
study = open_study("cme_futures", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 选择哪个标签，以及哪些模型
#
# 标签是要预测的目标。本案例在 `config/setup.yaml` 中定义了两个标签：`fwd_ret_5d`，即决策日之后五个交易日的总收益；以及 `fwd_ret_21d`，即之后 21 个交易日的总收益。
# 五日标签是主要标签——策略章节实际交易的期限；21 日标签是变体，用于单独考察预测期限的影响。
#
# **本笔记本会拟合所有已声明的标签。** 每个标签都在 `config/training/{label}.yaml` 中有自己的训练菜单，按特征族列出要为该标签拟合的命名配置；
# 本笔记本会拟合这些菜单的并集。没有菜单文件的标签就没有已声明配置，也没有模型可拟合；下方列出的是声明了线性模型的标签。
#
# 在一次运行中同时拟合两个标签，才能并列比较不同期限。但这并不意味着它们构成一个受控实验：`config/setup.yaml` 为每个标签单独配置 purge 缓冲区，分别是 `5D` 和 `21D`，
# 因此折边界和合格样本也不同；下方比较的是两套针对特定标签的协议，而非同一协议下的两个期限。若一次只运行一个标签，仍需手工合并两次运行的结果；
# 在合并完成前，变体虽然已声明，却从未拟合。若只想运行部分标签，可用 `LABELS` 限定；默认运行菜单中声明的全部标签。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 下的一个预设文件，其中保存该配置的超参数。下方数据框展示了上述每个标签对应的菜单，
# 并将每个名称解析为其指定的估计器类及构造该类所需的参数。若要更改运行内容，应编辑菜单或预设，而不是本笔记本。
#
# 本网格覆盖惩罚项可能采用的两种形式：
#
# - **Ridge** 对系数平方和施加惩罚。它会使相关系数向彼此收缩，并保留所有特征；收缩强度由 `alpha` 控制。网格按数量级改变 `alpha`，覆盖十个数量级，
#   因为有效取值取决于设计矩阵的尺度和共线性，而这两者事先都未知。
# - **Lasso** 对系数绝对值之和施加惩罚，从而将其中一些系数精确压至零：它会筛选特征，而非仅收缩系数。**ElasticNet** 混合两种惩罚。
#
# 此处 Lasso 和 ElasticNet 使用 `alpha_frac` 参数，而非原始惩罚值。每折都有一个阈值惩罚 $\alpha_{\max}$——即能将所有系数压至零的最小值——并由该折自身的数据计算。
# `alpha_frac` 表示应用该阈值的比例，因此同一个声明的 `alpha_frac` 值在每一折含义相同；固定原始惩罚值则会因折而异。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩减后的运行所声明的成员集合不同于标准模型集合。模型集合写入后不可变，这类运行必须使用自己的名称发布：
# 在全新工作区中，否则会将不完整快照登记为标准集合；若完整集合已存在，登记表则会拒绝它。将已加载的行与完整声明目录比较，可以发现这两项设置中的任意一种，
# 并在此处直接报告，而非到后续单元格才以哈希不匹配的形式提示。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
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
# 菜单项声明了要拟合哪种估计器，但没有说明当前有哪些特征列、前向验证折位于何处，或哪些产品日期对同时具有特征行和标签。**解析**模型请求时会查明所有这些内容：
# 读取标签和特征文件，根据 `config/setup.yaml` 中的前向验证参数计算折边界，确定每次拟合预期预测的确切行集合，并将依赖数据的超参数转换为实际使用值——
# 对 Lasso 而言，即每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不执行拟合，因此可在开始计算前检查下方计划。需检查三点：
#
# **在同一标签内核对，而非跨整个数据框比较。** 每个标签在 `config/setup.yaml` 中都有自己的清除缓冲区：主标签为 `5D`，变体为 `21D`，
# 因而两个期限会对应不同的折边界和不同的合格样本。`label` 列放在首位正是因为这一点：不同标签的行本来就会不同，只有同一标签*内部*的差异才有意义。
#
# - 同一标签的所有行中，**`feature_count`、`eligible_entities` 和 `eligible_rows` 必须一致。** 它们分别表示设计矩阵的列数、产品数，以及需要预测的产品日期对数。
#   同一标签下所有配置读取相同特征矩阵，因此某行若不同于该标签的其他行，就说明该配置使用了不同样本，结果不能与其他配置比较。不同标签之间的数值按构造会不同，
#   因为较长的缓冲区会移除更多行。
# - **所有行的 `folds` 都相同**，并等于 `05_evaluation` 确定的前向验证划分数量。这一点在不同标签之间也成立。
# - **`validation_start` 和 `validation_end` 界定开发样本。** 此处不得出现留出集尾部：它只会在案例末尾评估一次；若该窗口中出现留出数据，就说明这些数据已被用于选择。
#   21 日标签的 `validation_end` 早于五日标签，因为更长的前向窗口必须更早截止，才能让结果在开发期内确定。
#
# 每行还包含一个 `training_hash`：它根据所有可能改变计算结果的内容生成，用于标识该次计算。哪些内容参与生成以及如何使用该哈希，详见 [`RUN_LOG.md`](../RUN_LOG.md#identity)。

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
    "validation_start",
    "validation_end",
)

# %% [markdown]
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合所有已解析的请求。对每个请求，它会遍历各折，并在每一折中执行：
#
# 1. 取出该折训练窗口内的行；
# 2. 用训练窗口中该列的中位数填补缺失特征值，然后将每列标准化为均值为零、方差为一；插补值和缩放参数都只在训练行上拟合，再应用于验证行，因此验证窗口数据不会进入拟合过程；
# 3. 使用该折解析出的参数拟合估计器；
# 4. 预测该折验证窗口中的行。
#
# 各折的预测会拼接成一个覆盖整个验证期的序列，这就是前向验证预测集的含义：每个日期都由仅看过此前数据的模型预测。随后，本次运行会写入一条 `training_runs` 记录及拟合系数、
# 一条 `prediction_sets` 记录及预测值本身，以及根据预测值计算的指标。写入按配置逐项进行，而非最后统一写入，因此中断时只会影响正在处理的配置。
#
# 所有拟合线性模型的案例都调用同一个运行器，因此结果可相互比较。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只拟合一次，
# 因而只有一个检查点，也没有学习曲线可绘制。
#
# **该调用发布的是一个模型集合**：一个带名称且不可变的预测集列表。列表会在首次拟合前根据已解析规格计算并记录，之后每个成员都必须存在且完整。
# 因此，若某个配置抛出异常，整个调用都会失败，而不会发布一个缺少成员的集合。
#
# **一个模型集合涵盖所有标签**，因为一次运行拟合所有标签，集合记录的也是该次运行所声明的全部内容。集合写入后不可更改：若要在一个已有名称下登记不同成员，
# 调用方必须说明要取代哪个快照。以前本笔记本逐次运行、每次只拟合一个标签却使用同一名称时，第一个标签会发布成功，第二个则被拒绝；现在本笔记本会一起拟合它们。
# 已完成的内容会保留在登记表中，重新运行时只拟合缺失部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行替代的总体哈希。总体由预测身份组成，训练身份改变就会让同名总体拥有不同成员，注册表要求明确声明替代哪个快照。
#
# 默认 `"live"` 在启动时解析当前代，避免每次发布后固定哈希过期。`population_supersedes` 查询注册表；全新检出没有 `run_log/`，或使用自定 `POPULATION_NAME` 缩小运行范围时，没有旧总体就不提交替代声明。`OfficialPopulation.create` 拒绝声称替代旧代的首代。预览总体随工作区丢弃，也不延伸正式谱系。
#
# 也可以声明固定哈希。若它既非当前代，也非当前代替代的上一代，解析器就不提交声明，由 `OfficialPopulation.create` 拒绝变更并指出所需快照。
#
# **运行层级在此处决定，而非交由辅助函数判断。** `population_supersedes` 读取 `study.root`；维护者工作树中的预览运行不会拥有独立根目录：`open_study` 会将生成目录链接到原位，
# 仅重定向写入，因此查询会找到标准版本并返回真实哈希。`run_model_population` 随后会拒绝携带该哈希的预览运行，使其在拟合前终止。
# 只有能够使用该声明的层级才会收到它，这样预览路径才能正常运行。

# %%
population_name = POPULATION_NAME or "cme_futures-linear-validation-v1"
supersedes = population_supersedes(
    study,
    name=population_name,
    declared=supersedes_declaration(EXECUTION_TIER, SUPERSEDES_POPULATION),
)
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=supersedes
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个身份都会从输入重新计算，登记表中已有匹配行，因此运行器会返回已存结果而非重新拟合——不改变本笔记本再次运行时，
# 成本仅为读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要添加运行记录，请在某个工作区中打开研究项目；该工作区使用自己的登记表和产物，同时读取相同的标签与特征：
#
# ```python
# study = open_study("cme_futures", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_5d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 可选择拟合菜单已声明配置中的一个子集；若名称未在菜单中声明，就会抛出异常，而不是静默地比请求少拟合几个模型。若要拟合新配置，
# 请在 `case_studies/config/ridge/ridge_a3.0.yaml` 中添加预设，并在标签菜单中列出 `ridge_a3.0`，将其放在 `linear:` 项下。编辑已有预设会改变该配置的身份，
# 因此其结果会作为新行登记在旧结果旁边，而不会取代旧结果。
#
# 为本次运行设置独立的 `population_name`：一个名称永久对应一组成员，若用同一名称指代另一组成员就会报错。所有下游步骤都读取登记表而非笔记本，
# 因此通过这种方式生成的预测，会在你的工作区内与项目自带预测采用相同流程进行筛选和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明其余内容，包括如何先在缩小的资产池上演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置一行，直接从登记表读取。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测给产品排序，再按它们随后取得的收益排序，计算两种排序的相关性，
# 并对整个验证期的日度相关性取平均。它衡量模型对产品排序是否正确：零表示无关联，正值表示方向正确，负值表示方向相反。
#
# `ic_n_days` 表示有多少个验证日期产生了有效相关性，这并非无关紧要的脚注。若模型的系数收缩到只依赖一两个特征，在某些日期可能会给所有产品预测几乎相同的值；
# 常量与任何对象都没有秩相关，因此这些日期不会贡献结果。于是，该配置的 `ic_mean` 只在部分未退化的日期上取平均，日期数少于其他配置；若与它们直接比较，
# 实际上是在比较两个不同样本。`full_coverage` 标记在所有验证日期上均完成测量的配置。
#
# **覆盖率在同一标签内部判断，不跨标签比较。** 两个期限原本可评分的验证日期数就不同：21 日标签的前向窗口比五日标签更早用尽，因此在任何模型拟合之前，它就已经少了一些日期。
# 若所有配置都与同一个全局最大值比较，就会把整个 21 日网格标为不完整，尽管原因与模型无关。应以每个标签自身的最大值为参照，这样 `full_coverage` 才表示在该标签提供的每个日期上都完成了测量。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "model_class", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# 下方图表未展示的配置，以及各自在其标签可提供的最大日期数中实际完成评分的日期数。若该数据框为空，表示每个配置都对其标签提供的所有日期完成了评分。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各个期限达到的结果
#
# 每个标签一行，统计该期限图表实际展示的配置。这也是下方期限比较所读取的数据框，因此其中引用的数值都来自此处，而非其他子集：`best_ic` 是该期限下完整覆盖的最佳结果，
# 不一定等于该期限下的最佳结果，因为覆盖不完整的配置可能在较少日期上得到更高分数。

# %% tags=["results"]
horizons = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_dates=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格的排序结果
#
# 每个标签单独一个面板，因此可在每个期限下查看同一网格。图中只展示在各自标签的全部验证日期上完成测量的配置；覆盖不完整的配置列在上表，`full_coverage` 为 false，
# 此处不展示，因为其 IC 平均于另一组日期。零线是重要参照：低于零的条形表示模型在样本外的排序方向错误。
#
# **每个面板使用独立的纵轴尺度**，因为不同期限的 IC 数值量级不同；若共用尺度，较小的面板就会被压成一条线。阅读单个面板时关注排序曲线的形态，
# 比较面板之间的结果时则看数值，不要比较条形的高度。
#
# **两个面板中的配置顺序相同**，均按它们在主要标签上的排名排列。若各面板独立排序，最左侧会是不同配置，无论数值如何都会让面板看起来相似。
# 固定排序后，若面板从左到右向下倾斜，表示该期限下网格的排序与主要标签一致；若未呈现这种形态，则说明在一个期限有效的惩罚强度在另一个期限可能无效。


# %%
def compact(params: str) -> str:
    """精简展示某标签的已声明参数：`alpha=1000000.0` 显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 若拟合了主标签，它会排在最前。若子集运行排除了主标签，则图面会按实际拟合的标签排序，而不会按缺失的主标签排序。
panel_labels = [label for label in [primary] if label in charted] + [
    label for label in charted if label != primary
]
order_label = panel_labels[0]
config_order = (
    full.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)
leader = full.sort("ic_mean", descending=True).row(0, named=True)

fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"]
                if (name, label) == (leader["config_name"], leader["label"])
                else COLORS["blue"]
                for name in panel.get_column("config_name")
            ],
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line. The highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 排序是否能在不同期限间迁移
#
# 为了回答这个问题，两个面板固定为同一顺序，并用数值而非观感衡量：计算两个标签对共同展示的配置所得排序之间的秩相关。相关系数为 1 表示两个期限对整个网格排序完全一致；
# 为 0 则表示一个期限的排序对另一个期限毫无说明力。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    """在两个标签共同展示的配置上，计算其排序之间的秩相关。"""
    pair = (
        full.filter(pl.col("label").is_in([label_a, label_b]))
        .select("label", "config_name", "ic_mean")
        .pivot(on="label", index="config_name", values="ic_mean")
        .drop_nulls()
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "configurations": pair.height,
        "rank_correlation": pair.select(
            pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
        ).item(),
    }


transfer = pl.DataFrame(
    [rank_transfer(a, b) for index, a in enumerate(panel_labels) for b in panel_labels[index + 1 :]]
)
transfer

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩的作用
#
# 条形图混合了三种估计器。单独追踪 Ridge 惩罚强度对应的 IC，可以隔离收缩的作用：估计器、特征和验证折都固定，只改变 `alpha`。
# alpha 从每个配置声明的参数中读取，而非从配置名称解析，因此曲线展示的就是实际拟合所用的值。
#
# 每个标签一条曲线，将两个期限画在同一坐标轴上进行比较；同时拟合二者正是为了判断最有效的惩罚强度是否相同，以及曲线形态是否一致。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    ridge_labels = [label for label in panel_labels if label in set(ridge.get_column("label"))]
    curve_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"]]
    fig_alpha = go.Figure()
    peaks = {}
    for index, label in enumerate(ridge_labels):
        series = ridge.filter(pl.col("label") == label)
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        ridge_ic = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(ridge_ic))
        peaks[label] = (float(log_alpha[peak]), float(ridge_ic[peak]))
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=ridge_ic,
                mode="lines+markers",
                name=label,
                line=dict(color=curve_colors[index % len(curve_colors)], width=2),
                marker=dict(size=7, color=curve_colors[index % len(curve_colors)]),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[ridge_ic[peak]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=curve_colors[index % len(curve_colors)],
                    line=dict(width=2, color=COLORS["neutral"]),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. Both lines are flat "
        "and below zero at weak penalties, rise above zero at strong ones and turn down again "
        f"towards the strongest. The peak on each line is ringed: {peak_text}.",
    )
else:
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# ## 5. 需要关注的结果
#
# **两个期限各约三分之一配置的 IC 为正，但配置不同。** `above_zero` 与 `charted` 显示五日为 9/24，二十一日为 10/26。五日领先的是 `alpha_frac=0.2` 两项和 Ridge 的 `alpha=1e5`、`1e6`，彼此接近；二十一日领先的是 `alpha_frac=0.7` 两项，其次 `alpha_frac=0.5`。OLS、Ridge 至 `alpha=1e3` 及最弱两档 L1 在两个期限均为负，可按 `model_class` 查看。多数配置尚未越过零。
#
# **收缩只在一段较强惩罚范围内有效，而且两期限的范围不同。** Ridge 从 `alpha=1e-3` 到 `1e2` 均为负且接近 OLS。二十一日曲线在 `alpha=1e4` 达峰，至 `1e6` 转负；五日在 `1e6` 达峰，到网格边缘 `1e7` 仍为正。每个峰只对应一个点，最佳强度只能定位到数量级。弱惩罚让 69 列追逐训练期中样本外反转的关系。强惩罚也不保证秩相关趋零：预测逐渐收缩到由特征与训练标签协方差决定的固定方向，排名有自己的极限，二十一日到 `1e7` 又接近弱惩罚水平。五日最优 L1 与 Ridge 接近，二十一日最优 L1 约为 Ridge 的十四倍。
#
# **图中的期限差距有很大一部分来自覆盖筛选。** `best_ic` 显示二十一日约为五日的五倍。但五日中本可接近前列的 `alpha_frac=0.7` 和 `alpha_frac=0.85` 被覆盖筛选排除，原始 IC 见部分覆盖表；其中 `alpha_frac=0.7` 在二十一日覆盖完整且领先。按可比配置比较，差距约三倍，且两者测量日期仍不相同。
#
# **这不足以把差距归因于期限本身。** 两标签的 purge 缓冲为 `5D` 和 `21D`，对应不同的合格行和 `validation_end`，比较未固定特征、折和样本。可以确认的是线性家族在二十一日找到更强的关系，超出部分全部来自 L1。二十一日 Ridge 峰值反而更低。`07_gbm` 对两标签继续拟合，检验这一观察是否适用于其他模型。
#
# **弱惩罚端符号一致，强惩罚的排序则难以迁移。** `transfer` 中同时入图的 24 个配置的 `rank_correlation` 弱正。`alpha_frac=0.2` 两项在五日领先、二十一日为负，Ridge `1e6` 也如此；`alpha_frac=0.5` 两项在五日列第七、第八，二十一日列第三、第四。这项比较使用完全相同的入图配置，未受覆盖筛选差异扭曲。
#
# **按标签同时看排名和覆盖率。** `alpha_frac=0.85` 在两个面板均缺席，部分折只保留极少特征，预测几乎恒定，因而这些日期没有相关系数，`ic_n_days` 远小于完整计数。它的二十一日原始 IC 本会排在前列，但评估样本被退化预测自行筛选。五日的 `alpha_frac=0.7` 也有同样问题；同一对配置在二十一日覆盖完整并领先。因此筛选在两期限不对称，可比比较后差距缩小。
#
# **横截面排名本身也可能不适合这个品种范围。** 特征描述各品种相对于自身历史的 carry、动量，标签也是各自的未来收益。跨玉米、国债和原油排名，要求模型把不同收益分布压到同一可比尺度，期货研究因此常采用时间序列方法。三分之一配置为正表明此问题仍有信号，但不足以确认问题设定最合适。
#
# **以上结果均不用于筛选。** IC 衡量预测能否正确排列产品，而非交易这些预测后能否在扣除成本和换手影响后盈利。这是不同的问题；一个配置可能前者表现好、后者表现差：
# 若信号基于两项保留下来的特征，并在每次再平衡时都重排组合，交易成本可能吞噬其优势。最终筛选依据是本笔记本刚发布的模型集合在验证回测中的夏普比率，并在
# [`13_backtest`](13_backtest.ipynb) 中进行。
#
# **已知限制。** 此处 IC 是日度秩相关的平均，未校正序列依赖。两个标签都重叠，同样日期数下二十一日估计更不精确。三十个品种的横截面也很窄，表中 `ic_std` 至少为各 `ic_mean` 的两倍。单特征推断见 `05_evaluation`。网格固定特征和折，只沿惩罚强度扫描，无法检验它们之间的交互。所有结果都来自本案例已反复读取的验证折。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 检查梯度提升能否找到线性模型无法表达的结构。`carry_mom_composite` 和 `carry_mom_interaction` 是人工相乘的交互项，树模型可自行发现交互。它也拟合两标签，继续回答五日 IC 能高于零多少，以及二十一日优势来自期限还是 L1 选中的特征。
