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
SUPERSEDES_POPULATION: str = "8337482ecb59"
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
# <a id="3-fitting-the-population"></a>
#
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
# `SUPERSEDES_POPULATION` 指明本次运行要取代的模型集合哈希。模型集合由预测身份构成，因此只要训练身份发生变化，同名集合就会不同；登记表会拒绝写入，
# 除非调用方说明它取代哪个快照。此处记录的是改用修正后 ARIMA 特征的重新拟合：`04` 现在遍历每种产品自身的历史，而不再将 30 种产品都截断到最短序列；
# 这改变了 `model_based.parquet` 的摘要，也改变了基于它拟合的所有训练身份。
#
# 该设置默认值是已发布集合被取代时的哈希，而非空值。该哈希也参与快照哈希计算，因此若本次运行将其留空，生成的集合就会不同于登记表中的版本，并被拒绝。
#
# **只有当同名集合已经存在时，真实哈希作为默认值才有意义**；有两种常见情况会来到此单元格，但同名集合尚不存在。`run_log/` 不在仓库中，因此读者在全新检出目录运行本笔记本时，
# 正在写入该集合的首个版本；此外，调用方自选 `POPULATION_NAME` 并缩小运行范围时（下方示例即如此），无论内置默认名称是什么，这也是该名称的首个版本。
# 在这两种情况下，如果将哈希传入，`OfficialPopulation.create` 会在拟合之前拒绝，因为首个版本没有任何可取代的快照。`population_supersedes` 会在这两种情形下丢弃该哈希，
# 预览运行时也会如此处理；预览集合会随工作区一起丢弃，没有需要延续的历史关系。
#
# 它不会自行猜测存在分歧时应采用哪个哈希。若哈希既不对应当前生效版本，也不对应该版本取代的版本，就不代表登记表中的任何状态；此时不会传入哈希，
# `OfficialPopulation.create` 会拒绝变更后的集合，并说明所需快照。是否拒绝由登记表决定；不传入哈希就是将该决定留给登记表。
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
        "the Ridge penalty, one line per label, against a dashed zero line. Both lines sit below "
        "zero across the grid, flat at weak penalties and rising towards zero as the penalty "
        f"strengthens. The peak on each line is ringed: {peak_text}.",
    )
else:
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注的结果
#
# **网格中几乎没有配置超过零；超过零的都是 L1 模型。** 在期限数据框中对照 `above_zero` 和 `charted`：每个期限下都只有少数配置超过零，
# 而展示的配置有二十多个。它们全部是 `alpha_frac=0.5` 或 `alpha_frac=0.7` 的 Lasso 或 ElasticNet，惩罚强到足以将大多数系数直接压为零。
# 两个期限下都没有 Ridge 配置超过零；按 `model_class` 筛选目录即可确认。真正重要的是与零比较，而非与网格中其他配置比较；按这一标准，网格中的大多数配置都未通过。
#
# **收缩和筛选在这里发挥不同作用，且只有其中一种有帮助。** 两个期限下的 Ridge 曲线形状相同：惩罚较弱时结果平坦且为负，惩罚增强后逐渐趋近零。
# 五日曲线在 `alpha=1e6` 处达到峰值，距离网格边界还差一级；21 日曲线在 `1e7` 处达到峰值，*正是*网格边界，因此不能据此排除最优值位于当前最大惩罚强度之外。
# 这种形态很清晰。69 个特征列使弱惩罚模型能够追逐训练窗口中的关系，而这些关系在样本外发生反转；样本外 IC 为负正是关系反转的表现。每提高一个数量级的惩罚强度，
# 就会消除更多这类关系；最终结果趋近于零，因为惩罚足够强的线性模型会预测常数，而常数与任何变量都没有秩相关。因此，将每个特征族都向其他族收缩只是限制损害。
# 只有直接丢弃大多数特征的设置最终超过零，这说明区块化设计矩阵中可用方向少于特征族数量。
#
# **图表中两个期限的差距很大，但其中大部分来自覆盖率筛选。** 查看期限数据框中的 `best_ic`，21 日结果比五日结果高出一个数量级；仔细检查后，这一解读并不成立。
# 五日中原本最接近榜首的配置——`alpha_frac=0.7` 的两个模型以及 `alpha_frac=0.85`——都被覆盖率筛选剔除，其原始 IC 列在上方覆盖不完整的数据框中。
# `alpha_frac=0.7` 的两个模型在 21 日期限下覆盖完整，且正是该期限的领先配置。按相同口径比较，二者差距只有数倍；而且它们是在不同日期集合上测得的。
#
# **这个差距并非预测期限本身的纯粹属性。** 两个标签使用的协议不同：purge 缓冲区分别为 `5D` 和 `21D`，因此计划数据框中合格行数和 `validation_end` 都不同；
# 比较时特征、验证折和样本并未保持不变。可以无保留地得出一个范围更窄、但仍有用的结论：**在此处，线性模型在 21 日期限找到的有效信息多于五日期限，且只出现在 L1 模型中。**
# 21 日 Ridge 曲线反而更差，所以收缩并没有带来这项优势。`07_gbm` 会拟合相同的两个标签，并检验这一结论能否推广。
#
# **两个期限的排序一致，但水平不同。** `rank_correlation`（`transfer` 数据框中的该指标）表明两个面板共同展示的配置排序高度相关，而 `best_config` 在每个期限下指向不同配置。
# 因此总体顺序可以迁移：两个期限下都是强 L1、弱 L1、Ridge、无惩罚，依次排列。不能迁移的是该排序达到的指标水平。该期限比较没有受到覆盖率筛选扭曲，
# 因为它只基于两个面板共同展示的配置计算。
#
# **解读排序时必须同时查看覆盖率列，并按标签分别看。** `alpha_frac=0.85` 配置未出现在两个面板中：在某些折里它会将除少数特征之外的系数都压为零，
# 使这些日期上的预测接近常数，因此无法计算相关性；覆盖不完整的数据框显示，其 `ic_n_days` 远低于标签可提供的完整日期数。若绘出，它在 21 日期限上的原始 IC 会接近榜首，
# 但其样本是模型在其他日期全部退化后自行选出的；对模型自己选出的样本求平均，不是有效指标。**五日期限下的 `alpha_frac=0.7` 也会出现相同情况**，
# 因此它在相同日期被剔除。相同的两个配置在 21 日期限下覆盖完整并位居该面板前列。因此两个期限的剔除并不对称，下一段会说明这一点的重要性。
#
# **对这个资产池进行截面排序，仍可能不是正确的问题。** 此处的特征分别相对于每种产品自身的历史构建——carry 使用自身 z 分数，动量使用自身回看窗口——标签也是该产品自身的前向收益。
# 跨玉米、国债和原油对这些预测排序，等于要求模型将收益分布并不相同的资产映射到可比较的同一数值上。期货收益文献因此主要采用时间序列分析。少数配置超过零，
# 说明当前问题并非毫无希望；但这并不能证明问题本身设定正确。
#
# **以上结果均不用于筛选。** IC 衡量预测能否正确排列产品，而非交易这些预测后能否在扣除成本和换手影响后盈利。这是不同的问题；一个配置可能前者表现好、后者表现差：
# 若信号基于两项保留下来的特征，并在每次再平衡时都重排组合，交易成本可能吞噬其优势。最终筛选依据是本笔记本刚发布的模型集合在验证回测中的夏普比率，并在
# [`13_backtest`](13_backtest.ipynb) 中进行。
#
# **已知局限。** 此处的 IC 是日度秩相关的平均值，未校正序列相关；两个标签都存在窗口重叠：连续决策日期共享大部分前向窗口，因此日度相关性并非独立抽样，
# 在名义日期数相同时，21 日结果比五日结果更不精确。另一方面，30 种产品构成的日度截面偏窄，因此表中 `ic_std` 比任一 `ic_mean` 大一个数量级。`05_evaluation` 已对单个特征进行统计推断。
# 本网格在固定特征和固定验证折上只扫描一个维度，即惩罚强度，因此无法说明惩罚与任一维度之间的交互作用。此外，案例到达本笔记本前，验证折上的每个数字都已被多次查看。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将检验梯度提升能否发现线性模型完全无法表示的结构。当前特征集已包含两个手工构造的交互项，
# `carry_mom_composite` 和 `carry_mom_interaction`，因为线性模型必须先有人将列相乘才能识别交互；树集成模型则不需要预先命名交互项。它也会拟合两个标签，
# 因此本笔记本留下的两个问题仍然适用：交易期限上是否有任何配置超过零，以及 21 日优势究竟来自预测期限本身，还是来自 L1 恰好保留下来的特征。
