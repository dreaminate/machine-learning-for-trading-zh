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
# <a id="us-equities-panel-what-a-penalized-linear-map-of-the-cross-section-is-worth"></a>
#
# # 美国股票面板：惩罚线性映射对横截面排序的价值
#
# 这是本案例研究拟合的第一个模型，也是能够使用全部特征集的最简单模型：将某一收盘时点观测到的特征线性映射为之后若干交易日的收益。
#
# 先拟合它并非走形式。线性模型无法表示两个特征之间的交互，因此它的表现反映的是各项特征自身所提供的信息。这里之后的模型表达能力更强、计算成本也高得多；只有与这个基准对照，才能看清各模型增加了什么。
#
# 该面板的两个特性决定了参数网格的读法，而且这两点都不同于书中规模更小的案例研究。
#
# **横截面宽、历史跨度长。** 约三千只股票、十六个走步式折，每折背后都有十年的训练窗口。正因如此，这里的单个配置需要数分钟而非数秒，参数估计也相对稳定：在十六个验证年份、每天数千只股票上平均得到的 IC，抽样噪声远小于百只股票、仅两个折的股票池中同一指标的噪声。
#
# **特征基于同一段价格和成交量历史的重叠视角构造**——多个动量窗口、多个波动率窗口，以及同一指标的多个回看周期——因此许多列携带几乎相同的信息。这样的设计矩阵是**共线的**，许多不同的系数向量对训练窗口的拟合效果都差不多。普通最小二乘无法在它们之间作出选择，会给一项特征很大的正系数，同时给它的近似副本很大的负系数。**正则化**通过惩罚系数大小来解决这一问题，使分散权重到相关特征上的解，优于让它们相互抵消的解。惩罚强度应由数据决定；下方网格就是回答这一问题的实验。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读取本案例研究为每个标签声明的模型，并说明各个声明名称对应的估计器及超参数。
# - 将这些声明与磁盘上的数据对应起来，并在拟合前检查每个配置是否会使用相同的股票、日期和折进行评估。
# - 解释为何如此规模的面板采用*仅规划*而非预先解析出训练数据，以及这样做的成本与节省。
# - 在走步式折上拟合一组模型，并为每个配置和标签发布一套完整的验证预测。
# - 区分惩罚对共线特征集的两种作用——让相关特征对应的系数彼此靠拢，或选出少数特征并将其余系数置零——并从结果中判断此处哪一种更有效。
# - 识别信息系数是否因某模型评分日期少于其他模型而产生假象，并用覆盖率检查将其排除。
#
# **Docker 镜像**：`ml4t`
#
# **教材对应内容**：第 11 章第 11.2 节（正则化线性模型）。第 6 章第 6.7 节（搜索记账与运行日志）介绍本笔记本写出的运行日志。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，且
# [`05_evaluation`](05_evaluation.ipynb) 已确定走步式折。
#
# **写出内容**：每个配置和标签写出一次训练运行以及一套完整验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名总体。
# [`16_backtest`](16_backtest.ipynb) 读取该总体，将每个成员与等权基准进行回测，并根据验证集回测夏普比率进行选择。**选择在该笔记本中进行，而非本笔记本。** 本笔记本按信息系数为配置排序，以展示正则化对共线特征集的影响；该排序不决定任何选择。

# %%
"""在走步式折上拟合所声明的美国股票面板线性模型总体。"""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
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
DIAGNOSTIC_CONFIG_NAMES = ["ols"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

# 候选集一经写入就会封存，因此若某次运行的成员与记录版本不同
# 就必须声明要替换哪个集合；此处以完整集合名作为键，因为拒绝信息会打印该名称。
# 这两个集合在 `04_model_based_features` 按生产规模重建后发生了变动：
# 2026-09-10 之前登记的每一项第 06 阶段训练运行都固定引用了已被替代的
# `model_based` 产物，因此整个目录都重新拟合，2026-08-18 创建的两代集合都
# 已经过期。
# 通过 `candidate_set_supersedes` 解析替代关系，而不是直接传给 `freeze`，因为
# 读者的干净克隆中没有可替代的版本，且 `create` 会拒绝首次创建时就声称
# 替代某个既有版本。
#
# 四个 `fwd_ret_5d` 和 `fwd_ret_21d` 条目于 2026-09-11 添加；此前替换掉的评论——
# “尚无已记录的版本，无需填写条目”——在写下时是对的，直到本笔记本运行后才不再正确。
# 2026-09-10 的运行创建了全部六个集合；其中两个
# `fwd_ret_1d` 集合当时已有可替代版本，只有这两个需要声明替代关系才能
# 发布该次运行。其余四个如今已是第 1 代且处于有效状态，因此下次
# 成员发生变化的运行会在拟合完成后的冻结步骤处被拒绝。那次拒绝已经造成
# 一次 78 分钟的冷启动拟合损失。
#
# 此处的字面值指定当前生效的那一代；每次该代变化时都要重新输入。
# `candidate_set_supersedes` 的两个分支并不是同等合适的声明：
# `create` 会先按成员清单匹配，之后才读取替代声明；因此，成员未变的重跑若
# 声明替代当前版本，不会写入任何内容；若声明它所替代的前一版本，成员
# 一旦变化，就会在拟合后的冻结步骤抛出原始错误 “must explicitly supersedes <tip>”。
# 因此，当前版本在重跑和重新拟合两种情况下都正确，而前一版本仅在其中
# 一种情况下正确；不存在前一版本更合适的运行情形。
# 2026-09-11 已通过 `CandidateSet.create` 和 `OfficialPopulation.create` 重现；
# 守卫分别位于 `research/population.py` 中的 `same_list`，以及
# `research/comparison.py` 中的 `bound is not None` 分支。
SUPERSEDES_SETS: dict = {
    "us-equities-fwd-ret-1d-linear-v1": "55d64275dfd6",
    "us-equities-fwd-ret-1d-linear-diagnostics-v1": "ed1840bfaeb8",
    "us-equities-fwd-ret-5d-linear-v1": "e7b744f380d5",
    "us-equities-fwd-ret-5d-linear-diagnostics-v1": "5514968cd0bb",
    "us-equities-fwd-ret-21d-linear-v1": "6e8179623f0a",
    "us-equities-fwd-ret-21d-linear-diagnostics-v1": "636c1c2425aa",
}

# %%
study = open_study("us_equities_panel", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 选择哪些标签和模型
#
# 标签是要预测的目标。本案例在 `config/setup.yaml` 中声明三个标签：`fwd_ret_1d` 是主标签，也是策略章节交易的预测周期；`fwd_ret_5d` 和 `fwd_ret_21d` 则是在相同构造下使用更长的未来窗口。
#
# **`LABELS = []` 会在一次运行中拟合全部标签**，空列表含义如此：不是“不拟合标签”，而是拟合训练菜单中为该模型族声明的每个标签。每个标签都在 `config/training/{label}.yaml` 中定义自己的菜单，因此网格从这些菜单读取，而不在本笔记本设置一个需要与菜单保持同步的常量。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/{model_type}/` 里的预设，其中保存该配置的超参数。下方表格列出菜单，并把每个名称解析为它所指的估计器类别及其构造参数。若要调整运行内容，应修改菜单或预设，而不是本笔记本。
#
# 惩罚有两种形式：
#
# - **Ridge** 惩罚系数平方和。它会让相关特征对应的系数彼此靠拢，并保留所有特征；惩罚强度由 `alpha` 控制。网格按十的幂在十个数量级上调整 `alpha`，因为有效值取决于设计矩阵的尺度和共线程度，而这两点都无法预先确定。
# - **Lasso** 惩罚系数绝对值之和，会将其中一些系数精确压到零：它会筛选特征，而非缩小所有特征的系数。**ElasticNet** 将两种惩罚结合起来。
#
# Lasso 和 ElasticNet 都声明原始 `alpha`，每种给出两个相差一个数量级的值；ElasticNet 还带有 `l1_ratio`，表示惩罚中 L1 项而非 L2 项所占的比例。L1 惩罚有一点不同，读网格结果时需要注意：对任一折，都存在一个阈值惩罚 $\alpha_{\max}$，即令所有系数归零的最小值；该阈值取决于该折自己的设计矩阵。因此，在每一折中，同一个声明的 `alpha` 距离该阈值的相对位置都不同；某个配置可能在部分折中将所有系数归零、在其他折中则不会。第 4 节的覆盖率列会显示这一点。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行所声明的总体也不同于完整目录。若仍以规范总体名称发布，就会导致同一名称在不同时点指代不同的成员集合。因此，下方守卫要求任何缩小范围的运行明确指定总体名称。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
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
# 菜单条目说明要拟合哪种估计器，却没有说明当前有哪些特征列、走步式折会落在哪些日期，也没有说明哪些股票-日期同时具有特征行和标签。**规划**会根据模型声明和 `config/setup.yaml` 中的折边界，推导出每项训练和预测请求的身份标识；它不会持有推导这些标识所依据的数据。
#
# 在本案例中，这一区别决定了笔记本能否运行。*解析完成*的请求会携带已准备好的折：针对一个配置，为每个训练窗口准备一份标准化设计矩阵。若在拟合前解析完整网格，就会为每个配置各保留一份面板副本；面板约有三千只股票和十六个十年训练窗口。规划根据声明估算网格成本，只保留计划；执行阶段再以折为外层、配置为内层遍历，因此无论声明多少个配置，同时只有一个已准备好的折驻留。
#
# 计划就是拟合前写下的模型总体。下表有三项需要核对：
#
# - **同一标签内的 `feature_count` 和 `eligible_rows` 必须一致。** 若某行不同，该配置就是在与其他配置不同的样本上测量的。
# - **所有行的 `folds` 都应相同**，且等于 `config/setup.yaml` 声明的走步式划分数。
# - **`validation_start` 和 `validation_end` 应覆盖开发期样本，**且不包含留出期尾部。
#
# 不同标签之间的 `eligible_rows` 有差异是正常的：21 日未来窗口比 1 日窗口更早耗尽可用数据，因此较长周期一开始就有更少的可评分日期。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_linear",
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
# `checkpoints` 在每行都是 1，这是本笔记本与 [`07_gbm`](07_gbm.ipynb) 的结构性差异。线性模型没有值得评分的中间状态：每个配置、每折只拟合一次，因此每个配置只有一个候选结果。提升树模型在每次迭代都有有意义的状态，这就是下一本笔记本必须采用不同候选计数方式的原因。

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型总体
#
# `run_model_population` 会拟合每个已规划请求。对一个请求，它按折遍历，每折执行：
#
# 1. 取出该折训练窗口内的行，
# 2. 用该列在训练窗口内的中位数填补缺失特征值，然后将每列标准化为均值 0、单位方差。中位数和标准化参数都只根据训练行拟合，再应用到验证行，因此验证窗口的信息不会进入拟合，
# 3. 使用该折解析出的参数拟合估计器，
# 4. 预测该折的验证行。
#
# 各折预测会拼接成一条覆盖整个验证期的序列。这就是走步式预测集：每个日期都由只看过该日期之前数据的模型预测。本次运行随后会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，并写入由这些预测计算出的指标。运行按配置逐个写入，而不是等全部完成后一次写入，因此中断只会损失正在运行的配置，不影响其他配置。在这个面板上，单个配置需运行数分钟；这种写法决定了中断时损失的是一个配置还是整整一天的工作量。
#
# **调用发布的是一个模型总体**：一份命名且不可变的预测集清单，列出本次将生成的预测集。清单在首次拟合前计算并写下；完成后，每个成员都必须存在且完整。这样下游比较才有明确依据——`16_backtest` 回测的是该总体，而不是注册表中碰巧存在的预测；若某个配置报错，本次调用就会失败，不会发布缺少成员的总体。已经完成的内容仍保留在注册表中，重跑时只会拟合缺失的部分。
#
# **一个总体涵盖三个标签**，因为一次运行会拟合全部标签，而总体记录的正是该运行。如果每次只拟合一个标签、却使用同一个总体名称，第一份运行会先发布该名称，第二份运行则会因名称已被占用而被拒绝；总体写入后不可变。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替代的总体哈希。总体是一组预测身份；凡是训练身份发生变化——无论是估计器参数变化还是菜单变化——都会在同一名称下产生不同的总体，注册表会要求说明它替代的是哪个快照，否则拒绝写入。这条血缘关系是区分各代总体的唯一记录。
#
# 只有该名称已经存在某一代总体时，声明 `SUPERSEDES_POPULATION` 哈希才有意义。预览运行、面对空 `run_log/` 的首次规范运行，以及使用调用者自选 `POPULATION_NAME` 的运行，若传入该值，都会被 `OfficialPopulation.create` 拒绝。因此，`supersedes_for_run` 会先判断本次属于哪种情况，再据此解析该哈希。

# %%
population_name = POPULATION_NAME or "us-equities-linear-checkpoints-v1"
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
# `reused` 在第二次运行中并非零。每项身份标识都会根据输入重新推导；注册表已经包含匹配记录，运行器便直接返回已存储结果而不再拟合。因此，保持本笔记本不变后重新运行，成本只相当于读取数据。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。若要添加运行，应在某个工作区中打开研究对象；该工作区拥有自己的注册表和产物，并读取同一套标签和特征：
#
# ```python
# study = open_study("us_equities_panel", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1d"], config_names=["ridge_a100.0", "ridge_a1000.0"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-linear-v1")
# ```
#
# 在此按大规模范围运行前，先选一个标签和少数几个配置：面板规模下完整网格需要数小时；首次运行的目的是确认流程能够正常工作。
#
# `CONFIG_NAMES` 只拟合菜单已声明配置中的子集；菜单未声明的名称会报错，不会悄然比请求少拟合几个模型。若要新增配置，应先在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，再将 `ridge_a3.0` 列入标签对应菜单的 `linear:` 下。修改现有预设会改变其配置身份，因此结果会在旧结果旁登记为新记录，而不会替换旧记录。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余操作，包括如何先在缩小后的股票池上演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置和标签各一行，数据从注册表读回。 `ic_mean` 是**信息系数**：在每个验证日，先按模型预测值为股票排名，再按实际取得的收益排名，计算两组排名的相关性，最后对验证期内的逐日相关性取平均。它衡量模型给股票排序是否正确；零表示没有关系。
#
# 覆盖率以**每个标签自身**可评分的验证日期上限为基准，因为较长的未来窗口会更早耗尽数据；若使用一个全局上限，某个标签会因与模型无关的原因被标记为不完整。同一标签内，`full_coverage` 标明哪些配置覆盖了全部可评分日期。
#
# 为什么要看日期数量：某模型的系数可能收缩到只剩一两个特征，使其在某些日期对所有股票给出几乎相同的预测值；常数预测与任何变量都没有秩相关，因此这些日期不贡献相关性。此时它的 `ic_mean` 就只在比其他配置更少的日期上取平均，而哪些日期被纳入取决于模型何时没有退化。拿这样的结果与其他模型相比，实际比较的是不同样本。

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
        configs.select("label", "config_name", "model_class", "params"),
        on=["label", "config_name"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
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
# <a id="freeze-the-compatible-result-sets"></a>
#
# ## 固化兼容的结果集
#
# 上方总体是覆盖本次运行所拟合全部标签的一份不可变清单。`16_backtest` 不读取它：该笔记本读取的是按 `(label, family)` 命名的*候选集*，因为只有在同一标签的方案内比较才有意义。`15_model_analysis` 会同时读取两者——用总体确认运行填满了承诺的所有成员，再用候选集进行比较。固化结果集时会创建这些名称。
#
# 若不这样做，下游两个笔记本会引用六个从未生成的集合，并以不同方式失败：`15` 在 `CandidateSet.one` 找不到名称时会报错；`16` 则会悄然回测所有能够解析出来的子集。缺少名称会使策略链变窄而不报错；命名集合正是为了避免这种问题。
#
# 诊断子集必须严格限制成员数，原因在于内存开销。`15` 会载入每个诊断成员的原始预测数据框，并在两两连接时将它们全部保留；该面板上的单个数据框就有七百多万行、约 225 MB 内存。因此，每个标签和特征族只保留一个成员：即最后一个检查点上的诊断配置。此处该配置是 `ols`，即所有惩罚配置所收缩自的无惩罚基线；线性模型只有一个拟合状态，所以其最后检查点也是唯一检查点。
#
# 只有未缩小范围的规范运行才会发布结果。上方对 `narrows_declared_catalog` 的守卫已经禁止缩小范围的运行发布规范*总体*；同一条件也适用于规范候选集名称，原因相同——一个名称不能先后指代两组不同的成员。

# %% tags=["results"]
set_rows = []
if is_published_population:
    for label_value in panel_labels:
        label_name = label_value.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == label_value)
        full_set_name = f"us-equities-{label_name}-linear-v1"
        full_set = study.predictions.freeze(
            label_rows,
            name=full_set_name,
            supersedes=candidate_set_supersedes(
                study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
            ),
        )
        diagnostic_rows = label_rows.filter(
            pl.col("config_name").is_in(DIAGNOSTIC_CONFIG_NAMES)
            # `.fill_null(True)` 也处理整个特征族都没有检查点值的情况；此时
            # 比较结果是 null 而非 false，否则该数据框会被筛空。
            & (
                pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
            ).fill_null(True)
        )
        if diagnostic_rows.height == 0:
            raise ValueError(
                f"no {label_value} rows for diagnostic configurations {DIAGNOSTIC_CONFIG_NAMES}"
            )
        diagnostic_set_name = f"us-equities-{label_name}-linear-diagnostics-v1"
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
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚网格如何排序
#
# 图表只展示在各自标签全部可评分日期上完成测量的配置。覆盖不完整的配置列在上表中，`full_coverage` 为 false；这里不绘制它们，因为其 IC 是在另一组日期上取的平均值。
#
# 各面板共用纵轴范围，以便比较不同预测周期，而不是让每个面板单独缩放来填满图幅。


# %%
def compact(params: str) -> str:
    """为标题格式化已声明的参数：`alpha=1000000.0` 会显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于跨列对齐坐标轴；只有一列时它不起作用，每个
# 面板会各自缩放以填满空间。将所有行都与第一行对齐，才能使
# 不同预测周期共用同一纵轴，这正是把它们叠放的目的。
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
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    best = panel.get_column("ic_mean").max()
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"] if value == best else COLORS["blue"]
                for value in panel.get_column("ic_mean")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_ic.update_yaxes(matches="y", row=row, col=1)
fig_ic.update_xaxes(
    title_text=f"Configuration, ordered by rank on {panel_labels[0]}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_ic.update_layout(
    title="Validation IC across the penalty grid, at three prediction horizons",
    height=300 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label, sharing a vertical scale. Each panel's leading "
    "configuration is highlighted in amber and the rest are dark navy; the bars are held in the "
    "primary label's ranking order across every panel, so a panel that does not descend is a "
    "horizon that orders the grid differently. A dashed zero line runs across each panel.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩效果
#
# 条形图混合了三种估计器。单独追踪 Ridge 惩罚强度下的 IC，可以隔离收缩的影响：估计器、特征和折都固定不变，只有 `alpha` 变化。曲线使用每个配置所声明参数中的 alpha 值，而不是从配置名称中解析，因此展示的正是实际拟合所用参数。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    line_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
        COLORS["recede"],
    ]
    if len(panel_labels) > len(line_colors):
        raise ValueError(
            f"{len(panel_labels)} labels declared but only {len(line_colors)} distinct line "
            "colours; add colours rather than letting two labels share one"
        )
    fig_alpha = go.Figure()
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        # 每个标签使用一种颜色，并避开琥珀色：峰值标记使用琥珀色，若折线也用
        # 这种颜色，就会遮住对应的圆环。循环使用短调色板还会使两个标签颜色相同，
        # 图例中也出现两个完全相同的色块。
        color = line_colors[index]
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=values,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[values[peak]],
                mode="markers",
                marker=dict(size=14, color=COLORS["amber"]),
                showlegend=False,
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per declared label over ten orders of magnitude, with each "
        "line's highest point marked in amber and a dashed zero line across the chart. A line "
        "that is flat at the left is a penalty too weak to bind; where it turns over is where "
        "shrinkage stops recovering signal and starts eroding it.",
    )
else:
    print(
        "No Ridge configurations were fitted, so there is no penalty sweep to trace. Which "
        "estimators this section can show is decided by the menus under config/training/."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **Ridge 曲线的转折位置反映设计矩阵的共线程度。** 惩罚尚未起作用时，曲线保持平坦；开始收缩后，近似重复的特征会被压向共同方向，曲线随之上升；惩罚强到连信号也被削弱时，曲线便会下降。曲线高于左端平坦区多少，反映共线性掩盖了多少信号，因为左端的惩罚太弱，尚未改变拟合结果。若特征集接近正交，曲线从头到尾都会近乎平坦；在为网格搜索投入计算资源之前，值得先用自己的数据作这样的比较。
#
# **第二个观察点是三个预测周期是否给出一致结果。** 它们使用相同的特征和相同的折，只改变标签向前看的期限。若排序一致，网格测量的是估计器本身的差异；若排序不一致，差异反映的则是预测周期。因此，不应仅凭一个周期的结果就把惩罚强度选择沿用到另一个周期。
#
# **阅读排序时要同时查看覆盖率列，否则结果会误导。** 最强的 L1 设置可能得到较高的原始 IC，却无法与其他配置比较：它们在若干折中将除少数特征外的所有系数都压到零，在这些日期给出近乎常数的预测，因此不产生相关性。若不查看 `ic_n_days`，表格会让人以为强特征筛选胜出；查看后会发现，这些配置在部分样本上没有有效结果。一般而言，若一个指标只在模型自己选出的日期子集上取平均，那就不能算作有效的评价指标。
#
# **这些结果都不作模型选择。** IC 衡量预测能否正确排列股票，而不衡量扣除成本和换手后策略是否赚钱。这是两个不同问题；某个配置可以在前一项胜出，却在后一项落败。配置应根据本笔记本刚发布总体的验证集回测夏普比率来选，选择发生在 [`16_backtest`](16_backtest.ipynb)。
#
# **已知局限。** 此处的 IC 是逐日秩相关的平均值，没有校正重叠未来收益造成的序列相关性，因此它只是排序诊断指标，不是统计检验。该网格只在特征和折固定的条件下单维扫描惩罚强度，因此无法说明惩罚与特征或折的交互作用。此外，到案例研究运行至本笔记本时，这里的每个数值都已经基于验证折被反复查看过。
#
# **后续**：[`07_gbm`](07_gbm.ipynb) 将检验梯度提升能否发现线性映射无法表示的特征交互。
