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
# <a id="us-equities-panel-capacity-loss-function-and-when-to-stop-adding-trees"></a>
#
# # 美国股票面板：模型容量、损失函数与何时停止增加树
#
# 在[`06_linear`](06_linear.ipynb)中，我们用这些特征拟合了惩罚项网格，并衡量了线性映射的效果。线性模型只能表示输入形式已经具备的关系：它只有在有人先将动量列与波动率列相乘并命名该乘积后，才能看到二者的交互。梯度提升没有这种限制。它逐步构建浅层树，每棵树都拟合之前的树未能解释的部分；树可以在由其他特征划定的区域内按某个特征分裂，因此它能够自行发现交互，而不必由人预先提供。
#
# 这种自由度正是本节要考察的问题。模型可以表示任意关系，也可能拟合噪声；每折背后约有三千只股票和十年的训练窗口，两者都有充足空间。三个参数决定模型能走多远，本笔记本会逐一调整：
#
# - **模型容量**由 `num_leaves` 控制：一棵树最多能将特征空间划分成多少个区域。七个叶节点只能表达少数条件；六十三个叶节点则可以把训练窗口划分得很细，甚至无法泛化到训练窗口之外。
# - **损失函数**决定了什么算作预测错误。`mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 对小残差按平方误差处理，超过阈值后按绝对误差处理，阈值由各折自身的标签分布范围确定。股票横截面收益具有厚尾，平方误差按误差的平方给观测加权，因此少数极端变动的权重可能是典型观测的数百倍。比较三种目标函数，就是比较允许尾部在多大程度上左右拟合；而下文的秩 IC 对误差幅度并不敏感，平方误差追逐的恰恰是幅度。
# - **停止时点**由树的数量控制。与线性拟合不同，提升模型在每次迭代都有有意义的状态，因此每个配置都会在自己的训练过程中选取十个检查点评分，而不只评估最后状态。
#
# 第三个参数会改变结果的读法。**检查点属于配置本身，而非拟合过程中的实现细节。** 每个配置在十个检查点上评分，会使声明的候选数量扩大十倍；若只按一个配置计数，却悄悄为每个配置保留表现最佳的迭代轮次，就等于把十个数中的最大值当作一个数来报告。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读取已声明的梯度提升网格，并说明每个配置调整了什么。
# - 解释为何提升模型每个检查点都会产生一个结果，而线性模型总共只产生一个结果，并说明这对候选计数有何影响。
# - 读取树数量与样本外信息系数之间的学习曲线，并区分模型仍在学习与开始拟合训练窗口的情形。
# - 说明损失函数的选择如何体现对标签尾部的处理，并将其与基于排名的指标所奖励的表现联系起来。
# - 比较相同网格在三个预测周期上的结果，并说明周期间排序反转能排除什么结论。
# - 认识到观察结果后再为每个配置挑选最佳检查点本身就是一次选择，并指出实际在哪个阶段完成选择。
#
# **Docker 镜像**：`ml4t`
#
# **教材对应内容**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索记账与运行日志）介绍本笔记本写出的运行日志。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定走步式折，且 [`06_linear`](06_linear.ipynb) 已拟合此处用于比较的线性模型总体。
#
# **写出内容**：每个配置写出一条训练运行，并为每个配置、标签和检查点写出一套完整的验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名总体。
# [`16_backtest`](16_backtest.ipynb) 读取该总体，并根据验证集回测夏普比率进行选择。**选择在该笔记本中进行，而非本笔记本。**

# %%
"""在走步式折上拟合已声明的美国股票面板梯度提升模型总体。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots

from case_studies.research import (
    candidate_set_supersedes,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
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
DIAGNOSTIC_CONFIG_NAMES = ["default_mse"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "1ce92c9f8dc0"

# 候选集一经写入即封存，因此若某次运行的成员与已记录版本不同
# 就必须声明要替换哪个集合，并以完整集合名作为键，因为拒绝信息会打印该名称。
# 这两个集合在 `04_model_based_features` 按生产规模重建后都发生了变化。
# 2026-09-10 时，已登记的 15 个 GBM 运行都固定引用 `model_based`，其摘要为 sha256 86ece972；磁盘上的
# 文件摘要为 0e74d15f，因此这 15 个运行都无法访问，整个目录必须从头重新拟合。`fwd_ret_5d`
# 和 `fwd_ret_21d` 尚无已记录的版本，无需声明替代关系；`create` 会拒绝首次创建时声称要替代旧版本的情形。
# 通过 `candidate_set_supersedes` 解析替代关系，而不是将其直接传给 `freeze`，
# 因此读者的干净克隆可以发布第 1 代版本。
SUPERSEDES_SETS: dict = {
    "us-equities-fwd-ret-1d-gbm-v1": "464646b3bd65",
    "us-equities-fwd-ret-1d-gbm-diagnostics-v1": "30766ca63471",
}

# %%
study = open_study("us_equities_panel", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 选择哪些标签和模型
#
# 标签集合与[`06_linear`](06_linear.ipynb)所拟合的相同：主标签 `fwd_ret_1d`，以及预测周期更长的 `fwd_ret_5d` 和 `fwd_ret_21d`。两个笔记本使用相同的标签集，总体才可比较——模型族不同，预测目标相同。
#
# **`LABELS = []` 会在一次运行中拟合全部标签**，空列表含义如此：不是不拟合标签，而是拟合训练菜单中为该模型族声明的每个标签。每个标签都在 `config/training/{label}.yaml` 中定义自己的菜单。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/lgb/` 里的预设，其中保存完整的 LightGBM 参数集。网格由两个维度组合而成：
#
# - **容量梯度**：叶节点数为 7、15、31 和 63，另加一个 `default` 配置。
# - **三个目标函数**，如上所述。
#
# **`default` 不是第五个梯度档位，且网格并未单独考察容量。** `params` 区块在每个 `default_*` 预设中只包含 `objective` 和 `seed`；上表将两个参数区块并列展示。`default_huber` 还声明了顶层参数 `huber_alpha_scale`，但每个 `leaves_*_huber` 也都声明了相同值，因此它区分了不同目标函数，却没有让 `default` 与容量梯度区分开来。
#
# `default_*` 预设未写出的参数都会采用 LightGBM 自身的默认值，这正是两类配置分道扬镳之处。它的默认叶节点上限与 `leaves_31` 这一档相同，因此二者在网格调整的这一维上相同。它的学习率是十二个 `leaves_*` 预设所声明值的两倍；同时缺少这些预设中的 `bagging_fraction`、`bagging_freq`、`feature_fraction`、`lambda_l1`、`lambda_l2` 和 `min_child_samples`。相应默认值意味着完全没有 L1 或 L2 惩罚、关闭而非仅减弱子采样，并且最小叶节点样本数远低于容量梯度中间一档的一半。因此，`default` 和 `leaves_31` 叶节点上限相同，但模型容量并不相同：它们有七个声明参数不同，而不是一个都没有。
#
# 把二者的差异解读为容量差异，就会看错网格调整的维度。第 4 节的最终迭代图会把它们并列展示，叶节点数完全相同；两者之间的差别来自那七个参数，而非树能够划分出的区域数。库默认值取决于已安装版本，因此拟合实际使用的解析值应以运行注册的训练规格为准，而不是以此处的说明为准。
#
# 网格固定了训练长度——每个配置都声明 `max_iterations: 500` 和 `checkpoint_interval: 50`——因此下方的检查点比较是公平的，即使容量比较并非如此。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行所声明的总体也不同于规范总体。若仍以规范总体名称发布，就会导致同一名称在不同时点指代不同的成员集合。因此，下方守卫要求任何缩小范围的运行明确指定总体名称。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# 只有未缩小范围的规范运行会发布诊断集，因此只有这种运行需要携带
# 每个诊断配置。缩小范围或预览运行不会发布任何名称，因此可以
# 省略任意诊断配置。
is_published_population = (
    EXECUTION_TIER == "canonical" and not POPULATION_NAME and not PREVIEW_REDUCTIONS
)
if is_published_population:
    unknown_diagnostics = sorted(
        set(DIAGNOSTIC_CONFIG_NAMES) - set(configs.get_column("config_name").unique().to_list())
    )
    if not DIAGNOSTIC_CONFIG_NAMES or unknown_diagnostics:
        raise ValueError(
            "an unnarrowed canonical run publishes the diagnostic set, so its configurations "
            f"have to be among the ones fitted: {unknown_diagnostics}"
        )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# **规划**会根据模型声明和 `config/setup.yaml` 中的折边界，推导出每项训练和预测请求的身份标识；它不会持有推导这些标识所依据的数据。对如此规模的面板，这不是优化手段，而是唯一可行的执行顺序：*解析完成*的请求会携带已准备好的折，因此若在拟合前解析整个网格，就会为每个配置各保留一份包含约三千只股票、十六个十年训练窗口的面板副本。执行阶段以折为外层、配置为内层遍历，因此无论声明多少个配置，同时只有一个已准备好的折驻留。
#
# 下表有四项需要核对：
#
# - **同一标签内的 `feature_count` 和 `eligible_rows` 必须一致。** 若某行不同，该配置就是在与其他配置不同的样本上测量的。
# - **所有行的 `folds` 都应相同**，且等于走步式划分的数量。
# - **`validation_start` 和 `validation_end` 应覆盖开发期样本，**且不包含留出期尾部。
# - **`checkpoints` 体现了这里与线性模型计划的差异。** 它表示每个配置会发布预测的训练状态数。将它乘以配置行数，即得到本笔记本即将创建的候选模型总数。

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
# `run_model_population` 会拟合每个已规划请求。对一个请求，它按折遍历，每折执行：
#
# 1. 取出该折训练窗口内的行，
# 2. 将设计矩阵转换为 LightGBM 所用的精度，并保留缺失值——树会将缺失值沿其自身分支路由，因此在此用中位数填补会把实际未观察到的值交给模型，
# 3. 拟合所声明数量的提升迭代，
# 4. 在每个检查点使用截至该迭代构建的树，预测该折的验证行。
#
# 第 4 步使一次拟合能够产生多个结果。各折预测按检查点分别拼接为覆盖整个验证期的序列；每个序列都会作为独立的预测集登记，并拥有自己的身份标识。
#
# **特征分箱数是模型的一部分，不是机器的属性。** LightGBM 在考虑任何分裂之前，会先将每个特征的取值分桶；相同数据使用 63 个或 255 个分箱，会得到不同的树。正因如此，`config/setup.yaml` 显式声明了 `max_bin`。若根据当时可用的设备读取默认值——GPU 默认 63，CPU 默认 255——同名配置的两次运行就可能拟合出不同模型，却在注册表中登记为同一个名称。
#
# **调用发布的是一个模型总体**：一份命名且不可变的预测集清单，在首次拟合前写下。之后每个成员都必须存在且完整，这样下游比较才有明确依据。每个配置完成后就会单独登记，而不是等到全部结束，因此中断只会损失正在运行的配置，不影响其他配置。
#
# **一个总体涵盖三个标签**，因为一次运行会拟合全部标签，而总体记录的正是该运行。如果每次只拟合一个标签、却使用同一个总体名称，第一份运行会先发布该名称，第二份运行则会因名称已被占用而被拒绝；总体写入后不可变。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替代的总体哈希。估计器参数变化与菜单变化一样，都会改变训练身份，因此重新拟合会在同一名称下产生不同总体；若未说明要替代哪个快照，注册表就会拒绝写入。这条血缘关系是区分各代总体的唯一记录。
#
# 只有该名称已经存在某一代总体时，声明 `SUPERSEDES_POPULATION` 哈希才有意义。预览运行、面对空 `run_log/` 的首次规范运行，以及使用调用者自选 `POPULATION_NAME` 的运行，若向 `OfficialPopulation.create` 传入该值，都会被拒绝。因此，`supersedes_for_run` 会先判断本次属于哪种情况，再据此解析该哈希。

# %%
population_name = POPULATION_NAME or "us-equities-gbm-checkpoints-v1"
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。若要添加运行，应在某个工作区中打开研究对象；该工作区拥有自己的注册表和产物，并读取同一套标签和特征：
#
# ```python
# study = open_study("us_equities_panel", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_1d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-gbm-v1")
# ```
#
# 在此按大规模范围运行前，先选一个标签和少数几个配置：面板规模下完整网格需要数小时；首次运行的目的是确认流程能够正常工作。若要新增配置，应在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在标签对应菜单中将 `leaves_127_huber` 列在 `gbm:` 下。修改现有预设会改变其配置身份，因此结果会在旧记录旁登记为新记录，而不会替换旧记录。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余操作。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置、标签和检查点各占一行。`ic_mean` 是**信息系数**：在每个验证日，先按模型预测值为股票排名，再按实际取得的收益排名，计算两组排名的相关性，最后对验证期内的逐日相关性取平均。
#
# 表格先按标签、再按 IC 排序；每个标签区块顶部的结果正是本笔记本要揭示的陷阱。某标签的首位结果是对整个网格、每个配置的十个检查点取最大值。若把它读作一次实验的结果，就会把停止时点的贡献归给模型；下节会先衡量这一贡献有多大，再据此解读排序。
#
# 覆盖率以每个标签自身可评分的验证日期上限为基准，因为较长的未来窗口会更早耗尽数据；若使用一个全局上限，某个标签会因与模型无关的原因被标记为不完整。

# %% [markdown]
# <a id="what-the-run-produced-and-the-sets-it-publishes"></a>
#
# ### 本次运行的产物与其发布的集合
#
# 下方单元同时报告两者，因为它们合在一起才构成完整说明：总体是一份不可变清单，涵盖本次运行拟合的全部标签；候选集则是后续笔记本读取这些结果时使用的名称。
#
# `16_backtest` 不读取总体：它读取按 `(label, family)` 命名的*候选集*，因为只有在同一标签的方案内比较才有意义。`15_model_analysis` 会同时读取两者——用总体确认运行填满了承诺的所有成员，再用候选集进行比较。固化结果集时会创建这些名称。
#
# 若不这样做，下游两个笔记本会引用六个从未生成的集合，并以不同方式失败：`15` 在 `CandidateSet.one` 找不到名称时会报错；`16` 则会悄然回测所有能够解析出来的子集。缺少名称会使策略链变窄而不报错；命名集合正是为了避免这种问题。
#
# 诊断子集必须严格限制成员数，原因在于内存开销。`15` 会载入每个诊断成员的原始预测数据框，并在两两连接时将它们全部保留；该面板上的单个数据框就有七百多万行、约 225 MB 内存。因此，每个标签和特征族只保留一个成员：即最后一个检查点上的诊断配置。此处该配置是 `default_mse`，也就是叶节点数和目标函数网格所围绕的未调优起点；其最后一个检查点，是与其他特征族的最终拟合结果进行比较的状态。将检查点维度限制为一个成员并不意味着丢弃检查点信息：上方学习曲线会展示该信息，而且使用的是注册表指标，而非原始预测数据框。
#
# 只有未缩小范围的规范运行才会发布结果。上方对 `narrows_declared_catalog` 的守卫已经禁止缩小范围的运行发布规范*总体*；同一条件也适用于规范候选集名称，原因相同——一个名称不能先后指代两组不同的成员。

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
# 已拟合主标签时，图表按它排序。若某次缩小范围的运行没有拟合主标签，则按
# 实际拟合的标签排序，而不会按缺失的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
# 使用 `display`，而不是仅保留一个裸表达式：单元格只会渲染最后一个值，而本单元格
# 以已冻结集合表收尾。若没有显式调用 `display`，模型结果表虽然会计算，却
# 不会显示出来。
display(
    catalog.select(
        "label",
        "config_name",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "full_coverage",
    )
    # 每个标签显示前五项，而不是总体前十五项。表格按标签和 IC 排序，
    # 因此若直接看表头就只会看到一个标签的数据块；上方段落已指引读者查看全部三个标签。
    .group_by("label", maintain_order=True)
    .head(5)
)

set_rows = []
if is_published_population:
    for label_value in panel_labels:
        label_name = label_value.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == label_value)
        full_set_name = f"us-equities-{label_name}-gbm-v1"
        full_set = study.predictions.freeze(
            label_rows,
            name=full_set_name,
            supersedes=candidate_set_supersedes(
                study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
            ),
        )
        diagnostic_rows = label_rows.filter(
            pl.col("config_name").is_in(DIAGNOSTIC_CONFIG_NAMES)
            # `.fill_null(True)` 也覆盖整个特征族都没有检查点值的情况；此时
            # 比较结果是 null 而非 false，否则该数据框会被筛空。
            & (
                pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
            ).fill_null(True)
        )
        if diagnostic_rows.height == 0:
            raise ValueError(
                f"no {label_value} rows for diagnostic configurations {DIAGNOSTIC_CONFIG_NAMES}"
            )
        diagnostic_set_name = f"us-equities-{label_name}-gbm-diagnostics-v1"
        diagnostic_set = study.predictions.freeze(
            diagnostic_rows,
            name=diagnostic_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=diagnostic_set_name,
                declared=SUPERSEDES_SETS.get(diagnostic_set_name, ""),
            ),
        )
        set_rows.extend(
            [
                {
                    "role": "backtest population",
                    "set_name": full_set.name,
                    "members": len(full_set.members),
                },
                {
                    "role": "bounded diagnostics",
                    "set_name": diagnostic_set.name,
                    "members": len(diagnostic_set.members),
                },
            ]
        )
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的作用
#
# 每条曲线都追踪一个配置的树数量增加时，其样本外 IC 如何变化。这张图正是设置检查点维度的目的所在，它能区分单一训练结束值无法区分的两种情况。
#
# 曲线先升后降，说明存在一个内部最优点：模型起初仍在学习，之后开始以牺牲验证折表现为代价拟合训练窗口。曲线若只在零附近无趋势地波动，说明模型从一开始就没有可学到的规律，其最高点只是噪声偶然达到峰值的位置。这两种情形都会产生看起来不错的最大值，因此必须区分。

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
                    # 每种损失函数对应一项图例，而非每种配置一项：颜色代表的是
                    # 损失函数；若为四十五条线分别标注名称，就会掩盖颜色所表达的含义。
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
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 跌至零以下的曲线数量是图表中的事实，因此替代文本应根据图表读取并描述，而不是
# 直接断言其值：若面板被描述为全部为正而实际并非如此，数据就会推翻这项表述。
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
    "error, copper for Huber. One panel per declared label, sharing the iteration axis, each "
    "carrying a dashed zero line. Counted from the underlying frame, the lines that dip below "
    f"zero at some checkpoint are {dip_text}.",
)

# %% [markdown]
# 曲线是否有趋势、趋势方向如何，无法从彼此重叠的线条图中读出。下方表格会衡量每个配置最后一个检查点的 IC 与第一个检查点的差值，并标明其最佳检查点是否位于中间而非两端。若某特征族仍在学习，差值应为正，且出现内部峰值；若已过拟合，差值应为负；若没有可学习的规律，差值应围绕零分布，峰值位置也会四处散落。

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
# 曲线按目标函数着色，因为目标函数背后有明确的作用机制。若厚尾收益正在左右平方误差拟合，三种颜色就应彼此分开；树越多，分离应越明显，因为每增加一棵树，模型都会拟合前面树留下的残差。
#
# 下图通过取每个配置自身的最终状态，去掉检查点这一维；这种比较无需事后挑选任何结果。这里所有预设声明的 `max_iterations` 相同，因此训练长度也相同；图下方的文字会明确报告这一点，而非默认如此。各面板中的配置顺序固定为主标签上的排序，因此某个面板若不按排序递减，说明该预测周期给出了不同的网格排序。
#
# 下方的最终状态是每个配置自己的最后一个检查点，所以如果某配置声明的训练计划比其他配置短，比较的仍是它实际达到的状态。此网格中的所有预设都声明相同的 `max_iterations`，因此目前这些最终检查点恰好重合；结果一致性表下方的文字会报告它们共同达到的迭代次数。

# %%
final = (
    catalog.filter(
        pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label", "config_name")
    )
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iterations = sorted(set(final.get_column("checkpoint_value").to_list()))
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于跨列对齐坐标轴；只有一列时它不起作用，每个
# 面板会各自缩放以填满空间。将所有行都与第一行对齐，才能使
# 不同预测周期共用同一纵轴，这正是把它们叠放的目的。
fig_final = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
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
    if row > 1:
        fig_final.update_yaxes(matches="y", row=row, col=1)
fig_final.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_final.update_layout(
    title="Validation IC at the final iteration, in the primary label's order",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_final,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per declared label sharing a vertical scale, bars coloured by loss function - dark "
    "navy for squared error, gold for absolute error, copper for Huber - and held in the primary "
    "label's ranking order across every panel. The primary panel descends by construction; "
    "whether the others do is the comparison the figure exists for. Each panel carries a dashed "
    "zero line.",
)

# %% [markdown]
# 下方表格将图中的现象量化：对每个标签，计算该标签的网格排序与主标签排序之间的秩相关，并衡量该周期下网格结果的分散程度。相关系数接近 1 表示不同周期的排序几乎不变；接近 0 则表示一个周期上的最佳配置，无法提供另一个周期上哪项配置最佳的信息。

# %% tags=["results"]
order_ic = final.filter(pl.col("label") == order_label).select("config_name", "ic_mean")
agreement = (
    final.join(order_ic, on="config_name", suffix="_primary")
    .group_by("label")
    .agg(
        configurations=pl.len(),
        rank_agreement=pl.corr(
            pl.col("ic_mean").rank(), pl.col("ic_mean_primary").rank(), method="pearson"
        ),
        best_ic=pl.col("ic_mean").max(),
        spread=pl.col("ic_mean").max() - pl.col("ic_mean").min(),
    )
    .sort("label")
)
if len(final_iterations) == 1:
    print(f"compared at {final_iterations[0]} boosting iterations")
else:
    # 若最终状态不相同，应明确说明，而不是只打印其中一个：此时面板比较的是
    # 训练长度不同的最终状态，结论会弱于上方文字所作的比较。
    print(f"compared at each configuration's own final iteration, which differ: {final_iterations}")
agreement

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **学习曲线显示检查点维度是否有用。** 若每个配置的最高 IC 都出现在最后一个检查点，那么这十个检查点只增加了存储成本、没有带来收益，网格只需在最终状态评分。若峰值位于中间且曲线转而下降，提前停止就是一个真正起作用的参数；`trees_effect` 表格会指出它对哪些标签起作用。解读配置排序前应先看该表：它能区分容量是否真正起约束作用的网格。
#
# **损失函数体现了对尾部的处理方式，而秩 IC 并不适合用来奖励这种差异。** 平方误差会集中容量，尽量拟合幅度最大的变动；秩 IC 不关心变动幅度，只关心其排名是否高于下一个对象。如果绝对误差和 Huber 配置领先，并不能证明平方误差拟合得差，只能说明不同目标函数体现了模型用途上的分歧。哪种用途更合适，应由回测决定，而非本节决定。
#
# **预测周期之间的比较才是可泛化的发现。** 三个标签使用相同的特征和折，只改变预测窗口的长度。若各周期的排序一致，网格衡量的是模型本身的差异；若不一致，反映的则是预测周期。因此，不应仅凭一个周期的选择就把配置沿用到另一个周期。
#
# **阅读排序时要同时查看覆盖率列，否则结果会误导。** 若某配置的预测在部分日期收缩为近乎常数，就不会在这些日期产生秩相关；它的 `ic_mean` 便只在模型自身选出的日期子集上取平均。`full_coverage` 标出覆盖全部日期的配置，图表也只绘制这些配置。
#
# **这些结果都不作模型选择。** IC 衡量预测能否正确排列股票，而不衡量扣除成本和换手后策略是否赚钱；在三千只股票的面板上，换手率是实际约束，而非次要考量。配置应根据本笔记本刚发布总体的验证集回测夏普比率来选，选择发生在 [`16_backtest`](16_backtest.ipynb)。
#
# **已知局限。** 此处的 IC 是逐日秩相关的平均值，没有校正重叠未来收益造成的序列相关性，因此它只是排序诊断指标，不是统计检验。网格在特征和训练长度固定时调整容量和损失函数，但没有固定学习率：`default` 配置的学习率是容量梯度的两倍。因此，不能单凭容量解释 `default` 行与其他配置的差异，也无法从这里分离学习率和正则化的影响。到案例研究运行至本笔记本时，这里的每个数值都已经基于验证折被反复查看过。
#
# **后续**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将检验能自行学习特征交互的网络，能否从该面板中发现树集成模型未能找到的关系。
