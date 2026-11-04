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
# <a id="option-analytics-an-ensemble-that-fits-in-one-network"></a>
#
# # 期权分析：将集成装进一个网络
#
# [`06_linear`](06_linear.ipynb) 将期权衍生特征拟合为加权和；[`07_gbm`](07_gbm.ipynb) 则在相同列上拟合树集成。本 notebook 用相同数据行拟合第三类模型；此处选择它有具体理由，而非笼统偏好神经网络。这些特征反映期权市场愿为未来事件支付多少，其中若干项几乎衡量相同内容：平值水平、它的一阶差分、相对自身一年历史的 z 分数和百分位都共同变化。树模型通过每次分裂选择一列来刻画交互；若多列携带的信息近乎相同，选哪一列就接近任意。网络的第一层则对所有特征作加权求和，不必进行这种选择；其后的非线性层仍能组合这些加权和，形成线性模型无法表达的曲面条件判断。
#
# **TabM 是集成模型，集成机制正是其要点**。对多个独立初始化的网络取平均，是减少小型表格数据上神经网络拟合波动的常见方法，但需要训练多个网络。TabM 训练的模型数量接近一个。所有 *k* 个成员共享同一个两层主干网络，其中几乎包含全部参数。每个成员拥有一个与隐藏层等宽的缩放向量，逐元素作用于主干网络的输出激活值，并拥有自己的线性输出头；随后对 *k* 个成员的预测取平均。因此，每个成员是对同一共享表示进行缩放后的读数，而非一个独立网络。每个成员只增加一个向量和一个输出层，而主干网络包含两个完整权重矩阵；因此参数量会随 `n_members` 缓慢增长，而不是按成员数成倍增加。
#
# **神经网络拟合在每个训练轮次后都有一个有意义的状态**，类似于提升模型在每次迭代后都会产生状态，而线性拟合没有。一个**训练轮次**是对训练行的一次完整遍历。已声明配置训练 200 轮，每 25 轮保存一次权重，因此每个配置产生八个可评分模型，而非一个，并分别登记。下游关心的数量是配置数乘以检查点数。
#
# 训练菜单为三个回归标签声明了 `tabular_dl`，但没有为两个 `fwd_dir_*` 分类标签声明；本 notebook 会在一次运行中拟合所有声明了该模型的标签。共两个折，其中一个在 2020 年验证：此数据集的可用历史较短，因此 `05_evaluation` 设置的滚动前推时序折数少、窗口跨度大。
#
# **学习目标**。完成本 notebook 后，你将能够：
#
# - 说明共享权重集成的成员共享什么、各自保留什么，并解释为何 *k* 个成员的成本接近一个网络。
# - 从已声明配置中读取训练轮次安排，并计算该运行会为该配置发布多少个可评分模型。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分模型仍在学习与已经开始拟合训练窗口的情况。
# - 解释为何按每个配置各自的最佳训练轮次比较，是一种看到结果后才作出的选择，以及本案例研究中应在哪一步合法地作出该选择。
# - 说明训练网络所用的计算设备为何属于已拟合模型的一部分。
#
# **书中参考**：第 12 章第 12.3 节（表格数据的深度学习替代方案），该节将 TabM 列为现代神经网络基线之一；第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合与本模型群组并列比较的两个模型群组。
#
# **写出内容**：每个配置对应一次训练运行，并为每个配置、标签和轮次检查点写出一套完整验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入具名模型群组。[`13_model_analysis`](13_model_analysis.ipynb) 会将此模型族与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 会对本 notebook 发布的主标签成员进行搜索，并依据验证回测 Sharpe 作出选择——该搜索只读取 `config/setup.yaml` 指定的主标签。其只读评估部分随后会跨全部五个标签为注册表排序，因此其他两个标签的成员也会在该处读取，而不会被遗漏。**选择在回测阶段进行，不在此处进行**。下方排名展示模型容量和训练长度如何影响排序指标；此处的排名不作决策。

# %%
"""按滚动前推折拟合已声明的期权分析 TabM 模型群组。"""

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
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="08_tabular_dl",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 选择哪些标签，以及哪些模型
#
# 此处拟合训练菜单为该模型族声明的标签；一次运行拟合全部标签，才能与线性模型和梯度提升模型群组比较：模型族不同，预测目标相同。`fwd_ret_5d` 是决策日期之后五个交易日的股票总收益；`fwd_ret_10d` 是十个交易日的同类收益；`fwd_ret_risk_adj_5d` 则用该五日收益除以自身离散程度的度量。两个 `fwd_dir_*` 分类标签只为线性和梯度提升模型声明，因此在此缺席，而非被筛除。若需要子集，可用 `LABELS` 限定运行范围。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 菜单中的每个名称都会解析到 `case_studies/config/tabm/` 中的预设文件。`hidden_dim` 是共享网络的宽度，即每层的单元数；`n_members` 是经过缩放后共同取平均的网络读数个数。已声明配置会同时调整这两个参数，因此网格检验的是更大且集成更强的模型能否更好地读取曲面；它不能区分网络宽度与集成规模的影响，两行之间的差异也无法归因于其中任一项。`dropout` 是每次训练时随机关闭的单元比例，可防止网络过度依赖任意一个单元。
#
# `n_epochs` 和 `checkpoint_interval` 与网络结构一同声明，而非在此传入，因为它们决定每个配置必须生成多少套预测：训练 200 轮、每 25 轮保存一次，就是八套；若某次运行静默地少训练几轮，就会在同一名称下发布不同的模型群组。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩减运行声明的成员集与规范模型群组不同。模型群组一经写出便不可变，所以此类运行必须使用自己的名称发布：否则在全新工作区中会将不完整快照登记为规范群组；若完整群组已经存在，注册表则会拒绝写入。这里比较标签—配置对，而非行数，因为不同子集可能具有相同的行数。
#
# 本单元格也会检查计算设备。同一网络在 GPU 和 CPU 上训练时，求和顺序不同，最终权重也会不同；因此设备属于拟合模型的一部分，并记录在计算身份中，而非仅作为附注。`PUBLISHED_DEVICE` 是该模型群组实际使用的设备。若请求 GPU，运行器不会用 CPU 替代，以免在已发布名称下发布不同模型。因此，在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元格停止；若要在该机器上拟合相同网格，应设置 `DEVICE="cpu"` 并指定 `POPULATION_NAME`。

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
# 菜单条目说明要拟合哪种网络，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时有特征行和标签。**解析**请求会查明所有这些内容：读取标签和特征文件；根据 `config/setup.yaml` 中的滚动前推参数计算折边界；并确定每次拟合预计要预测的精确行集。
#
# 解析会读取输入，但不会进行拟合，因此可在任何训练开始前检查下方计划。需要核对四项：
#
# - **同一标签下每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都相同**。它们分别表示设计矩阵宽度、股票数量，以及待预测的“股票—日期”对数量。若某行不同，就说明该配置与相邻配置在不同样本上评估，结果不可比较。*不同标签之间*的这些值可以不同，因为十日收益窗口会比五日窗口更早结束。
# - **各行的 `folds` 相同**，并等于 `05_evaluation` 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**。不得包含留出期末端：留出集只在案例研究末尾评分一次；若它出现在该窗口内，就表示它已被用于选择。
# - **`checkpoints` 为 8**，即上方声明的训练轮次安排。将它乘以行数，就能得到本 notebook 即将创建的候选模型数量。
#
# 每行还带有 `training_hash`，即该次计算的身份标识，由所有可能改变结果的内容（包括设备）推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其组成及其含义。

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
# ## 3. 拟合模型群组
#
# `run_model_population` 会拟合每个已解析请求。对每项请求，它遍历各折，并在每折中：
#
# 1. 取出该折训练窗口内的行；
# 2. 用训练窗口中该列的中位数填补特征缺失值，再将每列标准化为零均值、单位方差。中位数和标准化参数都只在训练行上拟合，再应用到验证行，因此验证窗口的信息不会进入拟合。与树模型不同，网络需要这一步，而且有两方面原因：树会将缺失值路由到自己的一个分支；网络则会将每个输入乘以权重。若输入尺度相差多个数量级，梯度下降在某些方向的步长就会过大，在另一些方向又会过小；
# 3. 按声明的轮数训练，并每隔 25 轮将权重写入磁盘；
# 4. 使用每一组已保存的权重预测该折的验证行。
#
# 第 4 步使一次训练运行产生八个结果。各折预测会按检查点拼接成覆盖整个验证期的一条序列，每条序列都会作为具有独立身份的预测集单独登记。
#
# 同一标签内不同配置的第 2 步相同，因为它取决于数据，而非网络；但这并不意味着它只执行一次。解析请求时保存的是面板和折边界，而非预处理后的折；缺失值填补和标准化会在拟合时执行。因此，本 notebook 采用的路径会先解析所有请求以展示上方计划，然后运行器逐项遍历已解析请求，每个配置都从自己的面板副本准备折。另一种批处理路径会准备一组折，再对该标签的所有配置重复使用；它位于 `case_studies/utils/tabular_dl.py` 中，向 `run_model_population` 传入未解析请求即可触发。当面板大到足以让重复预处理产生明显成本时，应该使用这条路径；本数据集还没有大到这种程度。
#
# **该调用发布的是一个模型群组**：一份具名且不可变的预测集清单。清单在首次拟合前根据已解析规格计算并写下；随后每个成员都必须存在且完整。这样成员集合才有明确定义：它由此处声明的 72 个身份组成，而不是注册表中碰巧存在的任意 tabular_dl 行。因此，若某个配置报错，整个调用都会失败，而不会发布少一个成员的模型群组。已完成的内容仍保留在注册表中，重新运行时只训练缺失项。
#
# 还应明确该保证目前覆盖和未覆盖的范围。模型群组记录本次运行应生成哪些预测集，并检查它们是否都已生成；但它目前尚未成为下游 notebook 读取数据的筛选条件：`13_model_analysis` 会读取该案例研究的全部注册指标行，`14_backtest` 会读取所有匹配其标签和划分的预测，因此二者都不局限于这 72 个身份。两个下游阶段正在迁移为按名称解析模型群组；迁移完成前，此调用保证的是完整性，而非排他性。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续以此名称发布的沿革；`SUPERSEDES_LIVE` 则在不引用哈希时表达同一意图。模型群组由预测身份构成，因此任何会改变训练身份的事项——如训练轮次安排、设备或配置菜单变化——都会在同一名称下产生不同模型群组。注册表会拒绝写入，除非明确指出要替代哪个快照。该沿革是区分各代结果的唯一记录，写入 `official_populations.supersedes_hash`，无法从本源代码中恢复。引用的哈希必须等于注册表每次发布时更新的值；`supersedes_for_run` 会改为根据注册表解析声明，并在读者的干净克隆、调用方使用自己的 `POPULATION_NAME` 或预览运行时不提供该值，因为这些情况没有可延续的沿革。
#
# 默认名称是下游 notebook 将解析的名称，而非随意标签。因此，缩减成员集或更换设备的运行必须传入自己的名称，不能覆盖默认群组。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-tabular_dl-validation-v1"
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
# 第二次运行时 `reused` 不会是零。每项身份都会从输入重新推导；注册表中已有匹配记录和保存权重时，运行器会返回已存结果，而不会重新训练。因此，不改动地再次运行本 notebook，只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。若要添加运行记录，请在某个工作区中打开该研究；该工作区拥有独立的注册表和产物，同时读取相同的标签与特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "tabular_dl", labels=["fwd_ret_5d"], config_names=["tabm_s", "tabm_xl"]
# )
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# `CONFIG_NAMES` 只拟合菜单已声明配置的一个子集；若名称未在菜单中声明，就会报错，而不会静默地少拟合几个模型。若要拟合新配置，应在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，并将 `tabm_xl` 列在相应标签菜单的 `tabular_dl:` 下。编辑已有预设会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不会替换旧结果；`n_epochs` 和 `checkpoint_interval` 也属于身份的一部分，因为它们决定模型群组包含多少成员。
#
# 为本次运行使用自己的 `population_name`：一个名称永久对应一组成员，若将它用于另一组成员就会报错。所有下游阶段读取注册表而非 notebook，因此在你的工作区中生成的预测会与此处提供的预测一样参与选择和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 还介绍其他事项，包括如何先在缩减投资范围上演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 从注册表读取，每个标签、配置和轮次检查点一行，并连接已声明的参数，使模型架构与结果并列可见。`ic_mean` 是**信息系数**：在每个验证日期，分别按模型预测和股票随后实现的收益排序，计算两个排序之间的相关性，再对验证期内的日度相关性求平均。它衡量模型的横截面排序是否正确；零表示没有关系。
#
# `ic_n_days` 表示产生有效相关性的验证日期数，并决定下方哪些行可以相互比较。若网络在某日对所有股票都给出近乎相同的预测值，该日就没有可供排序的差异；常数也不与任何变量具有秩相关，因此该日会从平均值中剔除。此时配置的 `ic_mean` 仅在预测保持非退化的日期上求平均，与其他配置所用样本不同。`full_coverage` 标记在该标签提供的每个日期上都完成测量的行，下方图表仅展示这些行。
#
# **覆盖率按标签内计算，而不跨标签计算**，此处所有汇总值也如此。十日预测窗口比五日窗口更早结束，因此使用统一最大值会因与模型无关的原因将整个标签误判为不完整。配置名只在单个标签菜单内唯一，不在不同菜单间全局唯一——三个标签都声明了 `tabm_s`——因此若仅按名称分组，就会把同一架构在多个标签中的结果求平均，并将它们的学习曲线首尾拼接。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular_dl execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，就会将其排在最前。子集运行若将其排除，面板会按实际拟合的标签排序，而非按不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
pairs = catalog.select("label", "config_name").unique().height
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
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
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 网格在每个标签上的表现
#
# 下方表格展示本 notebook 能进行的比较，这只有在一次运行中拟合所有声明了该模型族的标签时才成立。所有标签使用相同特征和相同折。三个标签共享一个菜单，因此表格这几行之间只改变了预测对象。
#
# 每行都有定义的 `ic_mean`，因此所有标签可以放在同一坐标轴上。`auc_mean_daily` 也可能有值，`direction_label` 则说明它与哪个标签比较：回归行本身没有类别，因此将预测值作为排序信号，与声明的方向标签兄弟项比较——`fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。AUC 使用兄弟标签的实际取值计算，而非使用兄弟模型的预测；这些方向标签由 [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 拟合，本 notebook 不拟合它们。`fwd_ret_risk_adj_5d` 没有声明兄弟标签，因此没有 AUC；此处空值表示未计算，而非零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_dates=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮数会怎样
#
# 每条线都在对应标签面板中追踪一个配置随训练轮数增加而变化的样本外 IC。这正是设置检查点维度要绘制的图，它能区分单个训练结束时的数值无法区分的两种情况。
#
# 曲线先升后降表示存在内部最优点：网络先持续学习，随后开始拟合训练窗口，代价是验证折表现下降。曲线若在零附近无趋势地波动，则说明模型本来就没有可学习的信号；其最高点只是噪声恰巧达到峰值的位置。两种情况都能产生看似不错的最大值，因此不能仅凭最大值评判配置。
#
# 各面板共用同一纵轴尺度。上下排列使不同标签可比较；若将每个面板分别缩放至填满自身一行，三种不同的离散幅度就会看起来相同。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 使用菜单顺序，也就是第 1 节表格所示顺序及预设中容量递增的顺序。若按格式化后的参数字符串排序，字典序会把 128 排在 64 之前。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
# 每个配置使用一种颜色，使同一配置在两幅图中保持相同颜色。若有第四个配置，就需要第四种颜色；不能循环复用调色板，否则两个配置会使用相同色块，看起来像同一个配置。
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
    # `shared_yaxes` 会跨列共享坐标轴；只有一列时它不起作用。将每行坐标轴与第一行对齐，才能让各标签共用一个纵轴尺度。
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against training epoch, by configuration and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 每个面板的跨度以及其中有多少条线穿过零点，都是数据框中的事实，因此描述会读取这些结果，而非预先断言下次运行可能不再出现的形态。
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
    "saved checkpoint. One panel per label, sharing one vertical scale, each with a dashed zero "
    f"line. {panel_text}.",
)

# %% [markdown]
# <a id="comparing-the-configurations-at-the-same-training-length"></a>
#
# ### 在相同训练长度下比较配置
#
# 下图通过取每个配置的最终状态，去掉检查点这一维度，使所有配置都在相同训练量下比较。这种比较不需要事后挑选，也正是网格要回答的问题：网络更宽、集成成员更多时，是否能更好地读取期权曲面。各面板中的配置顺序都与菜单相同，按网络宽度和成员数同步递增；因此，若某个面板的曲线朝一个方向倾斜，就表示模型容量改变了排序指标；若曲线没有倾斜，则表示容量没有改变该指标。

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
    if row > 1:
        fig_capacity.update_yaxes(matches="y", row=row, col=1)
fig_capacity.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    title_text="Configuration (in the order the training menu declares them)",
    row=len(panel_labels),
    col=1,
)
fig_capacity.update_layout(
    title="Validation IC at the final epoch, by capacity and label",
    height=280 * len(panel_labels),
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
    "Bar charts of mean validation information coefficient at the final training epoch, one bar per "
    "configuration in menu order and coloured as in the previous figure. One panel per label on one "
    f"shared vertical scale, each with a dashed zero line. {capacity_text}.",
)

# %% [markdown]
# <a id="how-far-the-epoch-count-moves-a-configuration"></a>
#
# ### 训练轮数会使配置变化多大
#
# 上方两张图衡量不同内容，此处将它们放在同一尺度上。`across_configs` 是最终轮次上各配置之间的 IC 范围，对应容量图；`median_within_config` 是单个配置在自身八个检查点上的 IC 范围中位数，对应学习曲线。若后者更大，检查点对排序指标的影响就大于网络架构；此时报告每个配置自己的最佳检查点，相当于把八次读数中的最大值当作一次结果。两个量都在单个标签内计算，因为将单次运行内的范围与跨标签的离散度比较，是在比较不同的量。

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
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得关注的现象
#
# **轮次检查点是配置的一部分，而非拟合方式的细节**。每个标签有 3 个声明配置，每个配置 8 个检查点，共 24 个候选模型。`epoch_against_capacity` 用于判断该区别是否实际影响结果：比较单个配置在自身训练过程中的变化范围，与相同训练长度下不同配置之间的范围。若前者与后者相当，那么看过曲线后选择停止点，对排名的影响就与选择网络架构相当。因此，每个检查点都作为独立预测集登记，而不是每个配置只报告自己的最佳检查点。与 [`07_gbm`](07_gbm.ipynb) 的提升树网格相比，网络更容易受到这一点影响：增加树总会增加容量，而增加一个训练轮次却可能使权重朝任一方向变化。
#
# **阅读排名时要同时看覆盖率，否则会被误导**。若网络在某日对所有股票都给出近乎相同的预测值，该日就没有秩相关；此时 IC 只在预测未退化的日期上求平均。`ic_n_days` 会揭示这一点，这与 [`06_linear`](06_linear.ipynb) 中最强 L1 设置通过另一种机制造成的问题相同。对模型自身选出的样本求平均，不能称为有效指标。
#
# **模型容量不是越大越好**。网格在两个折的短历史上，将网络宽度和集成规模一并扩大四倍。更大的网络有更多方式精确描述训练窗口，而此处可供它发现的额外结构并不多。因此，容量图应关注排序指标是否发生变化，而非网格哪一端领先。若要区分网络宽度和集成规模的影响，需要交叉改变二者的网格；那是另一个实验，并非此处声明的实验。
#
# **这些特征预测的是离散程度，而非方向；标签集合会检验这一点**。隐含波动率表示市场预期收益分布有多宽，偏度表示分布有多不对称，期限结构表示这种宽度如何随预测期变化，方差风险溢价表示市场为承担该风险要求多少补偿。它们都不判断分布的*均值*，而前向收益衡量的正是均值。风险调整收益将该均值除以宽度度量，因此若特征集能很好地预测宽度，它对风险调整收益标签的排序就应优于原始收益标签。`by_label` 展示这一预测是否得到证据支持；[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 进行相同比较，因此三类模型都得到一致结论时，结果就指向预测目标，而非某一个模型。
#
# **计算设备是模型的一部分**。相同配置分别在 GPU 和 CPU 上运行时，梯度求和顺序不同，最终权重也不同；因此设备属于训练身份的一部分，换用其他设备的运行必须以独立模型群组名称发布。这并非形式要求：模型群组是回测要选择的预测身份集合，而两种设备会产生两套不同身份。
#
# **以上结果不作任何选择**。IC 衡量预测能否正确排列横截面股票，而不衡量策略扣除成本和换手后是否盈利。这是两个不同的问题；某个配置可能在前者领先、却在后者落败。模型选择依据刚发布的模型群组在验证期回测的 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中完成；检查点也是选择的一部分。
#
# **已知局限**。本案例只有两个折，其中一个是 2020 年；该年期权曲面的表现与样本中其他年份不同。IC 是日度秩相关的平均值，没有校正多日收益重叠所产生的序列依赖，因此它是排序诊断，而非检验；它也没有区间估计，无法判断这些配置彼此之间或与线性、提升模型之间是否不同。网格在 dropout、学习率和 batch size 固定时同时改变网络宽度与集成规模。检查点时序以 25 轮为步长搜索至 200 轮，并未说明该范围之外会怎样。此外，案例研究运行到本 notebook 时，验证折中的每个数值都已被多次查看。
#
# **下一步**：[`09_dl_lstm`](09_dl_lstm.ipynb) 不再将每个决策日期视为独立行，而是将每只股票近期历史作为序列输入网络；这是此前三个模型族都无法利用的信息。[`10_dl_patchtst`](10_dl_patchtst.ipynb) 会用 Transformer 检验同一问题；[`11_latent_factors`](11_latent_factors.ipynb) 则考察期权曲面是否具有监督模型不适合处理的结构。
