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
# <a id="firm-characteristics-strong-features-and-a-target-that-decides-the-fit"></a>
#
# # 公司特征：强信号特征，以及决定拟合结果的目标
#
# 本案例的特征并非为本书另行创造，而是资产定价文献三十年来整理出的公司特征横截面：多种形式的价值指标（`BEME`、`E2P`、`S2P`、`CF2P`）、盈利能力（`ROA`、`ROE`、`OP`、`PROF`）、投资与应计项目（`Investment`、`NOA`、`OA`）、规模（`LME`）、多个形成窗口的动量指标（`r2_1`、`r12_2`、`r12_7`、`r36_13`）、反转，以及一组风险和流动性指标（`IdioVol`、`Resid_Var`、`Variance`、`Spread`、`Beta`）。已有研究证据表明，每项特征都能对月度股票收益横截面排序。
#
# 因此，这是唯一一个特征本身没有争议的案例，笔记本可以提出比“这些特征能否预测”更明确的问题。`04_evaluation` 已逐项筛查这些特征，并得到文献所预期的结果。**这里要问的是，将它们同时放入线性模型拟合会发生什么；答案最终取决于目标，而不是特征。**
#
# 美国个股的月度横截面并不适合作为常规回归目标。多数公司只变动几个百分点，少数公司的价格却会成倍变化。`02_labels` 直接衡量了由此形成的峰度，也是本案例设置缩尾变体的依据。本笔记本在展示结果前需要明确的一点是：线性模型通过**最小化平方误差**进行拟合，因此收益达到数倍的公司对目标函数的贡献与收益平方成正比；而本笔记本报告的**信息系数**是秩相关，它将该公司视为数千个观测中的一个。这两者对应不同目标，第 6 节据此解读结果。
#
# 该设计矩阵还存在本案例各处都有的冗余：四个动量窗口、三个方差指标、六个综合特征，以及四个由已有列构造的显式交互项。因此，惩罚项扫描仍有其常规作用。**正则化**会在拟合目标中加入系数大小惩罚；应使用多大惩罚是一个经验问题，本笔记本通过尝试跨越十个数量级的取值来回答。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读案例为某个标签声明的模型集合，并说明各已声明名称对应哪种估计器及哪些超参数。
# - 将这些声明绑定到磁盘数据，并在拟合前检查所有配置是否使用相同公司、月份和折进行测量。
# - 在滚动前推折上拟合一组模型，并为每个配置发布完整的验证集预测。
# - 解释为何同一模型的平方误差拟合与秩相关可能得出不同结论，并识别造成这种分歧的分布形状。
# - 区分由特征导致的结果和由目标导致的结果。
# - 将自定义配置运行到运行日志的私有副本中，并与此处发布的配置在同等条件下比较。
#
# **书中对应内容**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索核算和运行日志）介绍了本笔记本写入的运行日志。
#
# **前置内容**：[`02_labels`](02_labels.ipynb) 已构造月度收益及缩尾变体；[`03_financial_features`](03_financial_features.ipynb) 已写出特征；[`04_evaluation`](04_evaluation.ipynb) 已建立滚动前推折，并逐项筛查这些特征。
#
# **写入内容**：每个配置各有一次训练运行和一个完整验证集预测集，记录写入 `run_log/registry.db`，文件保存在 `run_log/training/` 和 `run_log/predictions/` 下，并归入一个具名总体。[`11_backtest`](11_backtest.ipynb) 会读取该总体，将每个成员与等权重基准比较，并按验证集回测夏普比率筛选。**筛选在该笔记本中进行，不在此处进行。** 本笔记本按信息系数为配置排序，以展示正则化如何影响该特征集；该排名不作任何决策。

# %%
"""在滚动前推折上拟合已声明的公司特征线性模型总体。"""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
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
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 标签与模型
#
# 标签就是被预测的目标。本案例在 `config/setup.yaml` 中定义了三个标签。`fwd_ret_1m` 是决策日期之后一个月的公司总收益，是策略章节实际交易所用的期限；`fwd_ret_1m_win` 是按各月横截面自身尾部裁剪后的同一收益；`fwd_class_1m` 则是分类变体，判断收益落在哪个类别，而非收益幅度有多大。`02_labels` 会构造这三个标签，并展示原始与裁剪后分布的尾部差异。
#
# **本笔记本在一次运行中拟合全部三个标签。** 每个标签都有自己的训练菜单 `config/training/{label}.yaml`，按模型家族列出要拟合的配置名称；三个配置网格共同进入一个总体。代码不会偏袒任何标签：下方比较将主标签排在首位，是因为策略章节交易的就是这一期限，而不是因为其他两个标签被单独拟合。

# %%
declared_labels(study, "linear")

# %%
primary = primary_label(study)
primary

# %% [markdown]
# 菜单中的每个名称都会解析到共享目录 `case_studies/config/{model_type}/` 下的一个预设文件，其中保存该配置的超参数。下方框架列出每个已声明标签的菜单，并将每个名称解析为对应的估计器类及其构造参数。若要更改运行内容，应编辑菜单或预设，而不是修改本笔记本。
#
# 参数网格涵盖惩罚项的两种形式：
#
# - **Ridge** 惩罚系数平方和。它会将相关系数彼此收缩，同时保留所有特征，惩罚强度由 `alpha` 设置。网格中的 `alpha` 按十的幂跨越十个数量级，因为有效取值取决于设计矩阵的尺度和共线性，而这两者无法预先得知。
# - **Lasso** 惩罚系数绝对值之和，会将部分系数压到零：它通过选择特征而非仅收缩特征。**ElasticNet** 则结合这两种形式。
#
# 此处 Lasso 和 ElasticNet 使用 `alpha_frac` 参数，而非原始惩罚值。对每一折，都存在一个惩罚阈值 $\alpha_{\max}$——它是能将所有系数压为零的最小值——并且该阈值根据该折自己的数据计算。`alpha_frac` 表示所用惩罚占该阈值的比例，因此同一声明的 `alpha_frac` 值在各折含义一致；若使用固定的原始惩罚值，它在各折中的含义则不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行声明的是不同于标准总体的成员集合。总体一经写入便不可更改，这类运行必须使用自己的名称发布：否则，在新工作区中会以标准名称登记不完整快照；若完整总体已存在，注册表则会拒绝该运行。这里按 `(label, config_name)` 键对比较，而不比较行数，因为子集的行数可能与标准总体相同，成员却不同；本笔记本会在此处明确指出差异，而不是等到后续单元格才通过哈希信息提示。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单项说明要拟合哪种估计器，但不会说明当前有哪些特征列、滚动前推折位于何处，或哪些公司月份同时具有特征行和标签行。**解析请求**会读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合预期预测的准确行集，并将依赖数据的超参数解析为实际使用的数值；对 Lasso 而言，就是该折自己的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析过程只读取输入，不拟合模型，因此可以在计算开始前检查下方的计划。需核对三项内容：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致。** 它们分别表示设计矩阵的宽度、样本期内出现过的公司数，以及待预测的公司月份数。这里每个配置都读取同一特征矩阵；若某行不同，就意味着该配置使用了与其他配置不同的样本，结果无法直接比较。`eligible_entities` 统计整个期间的公司数，而非某个月的公司数：股票池会随公司上市和退市而变化，典型月份只包含总数的一部分。
# - **各行的 `folds` 相同**，并等于 `04_evaluation` 建立的滚动前推拆分数量。
# - **`validation_start` 和 `validation_end` 界定开发样本。** 此处不能出现留出期末尾数据：它只会在案例研究末尾评分；若该窗口包含任何留出数据，就意味着这些数据曾被用于选择。
#
# 每行还包含 `training_hash`，即由所有可能改变结果的因素派生出的计算身份。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了该身份包含哪些内容，以及它带来的后续含义。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="05_linear",
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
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
# ## 3. 拟合总体
#
# `run_model_population` 会拟合每个已解析请求。对于每个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出属于该折训练窗口的行；
# 2. 对缺失特征值使用该列在训练窗口内的中位数填补，再将每列标准化为零均值、单位方差；填补值和标准化参数都只根据训练行拟合，再应用于验证行，因此验证窗口的信息不会进入拟合；
# 3. 使用该折解析出的参数拟合估计器；
# 4. 预测该折的验证行。
#
# 各折预测会拼接成一个覆盖整个验证期的序列，这就是滚动前推预测集的含义：每个月的预测都来自只看过该月之前数据的模型。随后，本次运行会写入一行 `training_runs` 和拟合系数、一行 `prediction_sets` 和预测值，以及根据预测计算的指标。上述内容按配置逐一写入，而非全部完成后一次写入，因此若运行中断，只会损失当时正在处理的配置。
#
# 每个拟合线性模型的案例研究都调用同一个运行器，这使得它们的结果可以比较。线性模型不同于梯度提升或神经网络，没有值得评分的中间状态：每个配置只拟合一次，因此也只有一个检查点，没有学习曲线可绘。
#
# **本笔记本会在运行前解析请求，而解析方式决定了拟合顺序。** `run_model_population` 有两条执行路径。若传入未解析请求或据此生成的计划，就会进入该模型家族的批量运行器：外层遍历折、内层遍历配置，因此任一时刻只准备一折数据。若传入已解析请求——下方单元格采用的方式——则逐个拟合配置，每个配置自行准备所需的各折。正是先解析请求，才使上方计划能够显示 `eligible_entities` 和实际折边界，因为只有读取数据后才能得到这些数值；[`07_tabular_dl`](07_tabular_dl.ipynb) 采用相反的取舍，并会在该笔记本中说明。
#
# **该调用发布的是一个总体**：一个有名称且不可变的预测集列表，表示它将要生成哪些结果。首次拟合前就会根据已解析规格计算并写下该列表；此后每个成员都必须存在且完整。这样下游比较才有明确定义——`11_backtest` 回测的是该总体，而非注册表中碰巧存在的预测；因此，某个配置若抛出异常，整个调用都会失败，而不会发布缺少一个成员的总体。已完成的结果仍会保留在注册表中；重新运行时只会拟合缺失部分。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-linear-validation-v1"
# 声明的替代哈希只有在此名称已有一个版本时才有意义。预览运行、读者首次在空的 `run_log/` 上执行标准运行，以及使用调用方指定的 `POPULATION_NAME` 运行，都不应传入该哈希；若仍传入，`OfficialPopulation.create` 会拒绝写入。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=supersedes
)

# 运行器由多个模型家族共用，但不同路径记录的诊断信息并不完全相同，因此只有所有运行都记录了折数时，才打印下方的拆分结果。线性模型的所有路径——批量拟合、单个请求、从注册表读取整个配置——都会携带 `fitted_folds` 和 `reused_folds`，因此本总体会显示拆分统计。这个保护逻辑针对的是运行器，而不是本笔记本。TabM 配置若整体从注册表读取，只记录 `reused`，不记录折列表；潜在因子运行器则完全不记录。对此类运行索引相应键会引发 `KeyError`；将其默认设为零则更糟，因为这会报告所有折均来自注册表，与“没有记录”相反，而且读者无法区分这个数值和实际测量结果。
with_folds = [item for item in execution.diagnostics if "fitted_folds" in item]
print(f"{len(execution.runs)} configurations, fitted or served from the registry")
if with_folds and len(with_folds) == len(execution.diagnostics):
    fitted = sum(len(item["fitted_folds"]) for item in with_folds)
    served = sum(len(item["reused_folds"]) for item in with_folds)
    print(f"folds fitted: {fitted}, folds served from the registry: {served}")
else:
    print(
        f"{len(with_folds)} of {len(execution.diagnostics)} runs recorded fold counts, "
        "so the fitted-against-served split is not reported"
    )
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，所有配置都会从注册表读取。每个身份都会从输入重新推导；注册表中已有匹配行，运行器会返回已存储的结果，而不重新拟合。因此，不更改内容重新运行本笔记本，耗时取决于读取数据，而非先前拟合所用的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行记录，可在工作区中打开研究；该工作区使用自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1m"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单已声明模型的子集；若名称未在菜单中声明，就会报错，而不会静默地少拟合几个模型。要添加新模型，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 中添加预设，并将 `ridge_a3.0` 列入标签菜单的 `linear:` 项下。编辑已有预设会改变配置身份，因此结果会登记为旧记录旁边的新行，而非替换旧记录。
#
# 为该运行指定独立的 `population_name`：一个名称永久对应一组成员，若用同一名称指代另一组成员就会报错。所有下游阶段都读取注册表，而非笔记本，因此这类预测也会在你的工作区内，与此处发布的结果按相同规则进行筛选和回测。
# 其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)，包括如何先在缩小的股票池上演练。

# %% [markdown]
# <a id="4-what-the-targets-look-like"></a>
#
# ## 4. 目标分布
#
# 先看目标本身的分布，再看模型结果，因为下方结果取决于目标的分布形状。每个观测是一家公司一个月的总收益。计数轴采用对数刻度，因为若用线性坐标完整显示右尾，其他所有数据都会被压缩进同一个柱形。
#
# 原始收益分布不对称，且并非薄尾。公司最多损失全部价值，因此收益下限为 −1；上限则不受相应约束，本样本中的最大观测值达到起始价格的数倍。`02_labels` 会量化其峰度，并据此构造 `fwd_ret_1m_win`，按每个月横截面自身的尾部进行裁剪。
#
# 此处的关键在于平方误差拟合的计算方式：某观测与预测的差距若是另一观测的十倍，它对拟合目标的贡献就是一百倍。**本次运行会同时拟合这两个目标**，并使用相同的折和参数网格，因此下方会实际衡量裁剪带来的影响，而非只作断言。

# %% tags=["results"]
regression_labels = [
    label
    for label in declared_labels(study, "linear")
    if not label.startswith("fwd_class") and (LABELS == [] or label in LABELS)
]
label_series = {
    label: study.labels.get(label, execution_tier=EXECUTION_TIER)
    .load()
    .get_column(label)
    .drop_nulls()
    .to_numpy()
    for label in regression_labels
}

summary = pl.DataFrame(
    [
        {
            "label": label,
            "observations": int(values.size),
            "minimum": float(values.min()),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "maximum": float(values.max()),
            "standard_deviation": float(values.std()),
            "share_above_1": float((values > 1).mean()),
        }
        for label, values in label_series.items()
    ]
)
summary

# %%
fig_label = go.Figure()
series_colors = [COLORS["blue"], COLORS["copper"], COLORS["slate"]]
for index, (label, values) in enumerate(label_series.items()):
    fig_label.add_trace(
        go.Histogram(
            x=values,
            nbinsx=140,
            name=label,
            marker_color=series_colors[index % len(series_colors)],
            opacity=0.6,
        )
    )
fig_label.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_label.update_layout(
    title="Clipping each month's tails is what separates the two return targets",
    height=460,
    width=950,
    barmode="overlay",
    margin=dict(t=70),
    bargap=0.02,
    legend=dict(title_text="Label"),
)
fig_label.update_xaxes(title_text="Monthly total return")
fig_label.update_yaxes(title_text="Firm-months", type="log")
show_plotly_with_alt(
    fig_label,
    "Overlaid histograms of the regression targets on a logarithmic count axis, with a dashed "
    "line at zero. The raw monthly return has a hard edge at minus one and a long thin tail of "
    "large positive returns extending far to the right; the winsorized variant is the same "
    "distribution with that tail cut back to the clipping point, so the two are indistinguishable "
    "through the bulk and differ only at the extremes.",
)

# %% [markdown]
# <a id="5-what-the-models-produced"></a>
#
# ## 5. 模型结果
#
# 每个配置和标签各对应一行，结果从注册表读取。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名之间的相关性，再对验证期内的月度相关系数取平均。它衡量模型能否正确排列公司：零表示没有关联，正值表示排序方向正确，负值表示方向相反。
#
# 目录根据 `label` 和 `config_name` **两个字段**与菜单连接。配置名称在单个标签菜单内唯一，但跨标签并不唯一——此处每个标签都声明了 `ridge_a1.0`
# - 因此，若仅按名称连接，每条结果都会按声明该名称的标签数重复多次，表中会出现携带相同 IC 的副本。
#
# `ic_n_days` 表示产生有效相关系数的验证月数；覆盖率会与**每个标签自身的**最大值比较，因此某标签可评分月份较少时，不会因此被误判为不完整。对单个标签而言，该检查能够识别其针对的问题：若模型系数集中到一两项特征，模型在某些月份对所有公司可能给出几乎相同的预测值；常量与任何值都没有秩相关，因而其 IC 只是在经过自身筛选的样本上求平均。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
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

present = sorted(set(catalog.get_column("label")))
# 主标签若参与拟合，就排在首位。若子集运行将其排除，面板会按实际拟合的标签排序，而不会按一个不存在的标签排序。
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
# <a id="the-same-grid-on-each-target"></a>
#
# ### 同一网格分别用于各目标
#
# 该框架就是实验本身。各行使用相同特征和相同折；两个回归目标共用含 28 个配置的菜单，因此这两行之间唯一变化的是预测目标。`fwd_class_1m` 自行声明 13 个分类器，因为 Ridge 回归无法处理二元结果；应将其与另外两行对照阅读，而非视为同一扫描中的第三个成员，并通过 `configurations` 查看具体配置。`n_positive` 相对于 `configurations` 的数量是关键发现：若某个目标下整个网格的 IC 都位于零线同一侧，说明结果与目标有关，而非惩罚强度。
#
# 三个标签都定义了 `ic_mean`，因此可放在同一坐标轴比较。也可以计算 `auc_monthly`；`auc_scored_against` 说明 AUC 使用哪个目标评分：`fwd_class_1m` 以自身标签为评分目标，但 AUC 为空；`fwd_ret_1m` 没有自己的类别，因此将其作为排序信号，与同一前瞻月份中声明的方向兄弟标签 `fwd_class_1m` 比较。这两个标签在该指标上可比较——月份相同、结果相同，只是回归器和分类器以两种方式拟合同一结果。`fwd_ret_1m_win` 没有声明兄弟标签，也没有 AUC；此处空值表示未计算，而非零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
        scored_months=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_monthly=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格的排序结果
#
# 每个标签各占一个面板，但共用纵轴尺度，因此比较的是目标之间的差异，而非各自缩放后填满面板的结果。图中只显示覆盖该标签全部月份的配置。零线是关键参照：柱形若低于零，表示模型在样本外的排序方向错误。
#
# 各面板中的配置顺序保持一致，按主标签上的排名排列
# - 因此，某个面板若不按此顺序递减，就表示该目标对参数网格的排序与主标签不同。


# %%
def compact(params: str) -> str:
    """渲染标签对应的声明参数：`alpha=1000000.0` 会显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于对齐多列子图的坐标轴；这里只有一列，因此它不起作用，各面板仍会各自缩放以填满空间。将每行坐标轴与第一行对齐，才能让所有目标使用统一纵轴，这也是将面板纵向排列的目的。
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
    # 某个标签的菜单若声明了不同配置（分类标签就是如此），就保留它自己的成员，并接在共享顺序之后，而不是将其丢弃。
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
    title="The target decides which side of zero the grid sits on, not the penalty",
    height=280 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 每个面板位于零线哪一侧，是数据框中的事实，因此替代文本会据此说明。
# 过去本笔记本只拟合一个标签，把所有柱形都描述为负值当时是正确的。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 面板之间是否重叠也是数据框中的事实。每个标签对应一个 [worst_ic, best_ic] 区间，下面会检查是否有任意两个区间相交。
ranges = by_label.sort("best_ic").select("label", "worst_ic", "best_ic").rows(named=True)
touching = [
    (lower, upper)
    for lower, upper in zip(ranges, ranges[1:], strict=False)
    if upper["worst_ic"] <= lower["best_ic"]
]
separation_text = (
    "no two labels' grids overlap: each label's weakest configuration still beats the best of "
    "every label below it"
    if not touching
    else "; ".join(
        # 重叠区间的下界取两个下限中较高者，而不是上方标签的下限。
        # 按 `best_ic` 排序确定了哪个上界更低，却没有确定区间下限；因此，取 `upper["worst_ic"]` 会夸大两个网格实际重叠的范围，尤其当上方标签的区间延伸得更低时。
        f"{upper['label']} and {lower['label']} overlap between "
        f"{max(upper['worst_ic'], lower['worst_ic']):.4f} and {lower['best_ic']:.4f}"
        for lower, upper in touching
    )
)
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label on one shared vertical scale, each panel's "
    "highest "
    "bar in amber and the rest in dark navy, with a dashed zero line across each. The bars are "
    "held in the primary label's ranking order in every panel. Counted from the frame: "
    f"{side_text}. Read off the same frame, {separation_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 收缩本身的影响
#
# 柱状图混合了三种估计器。只沿 Ridge 惩罚强度追踪 IC，可单独观察收缩的影响，同时固定估计器、特征和折，仅让 `alpha` 变化。alpha 从每个配置声明的参数中读取，而非从名称解析，因此曲线反映实际拟合值。每个标签对应一条曲线，以检验无论预测目标是什么，惩罚的作用方式是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    fig_alpha = go.Figure()
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        color = series_colors[index % len(series_colors)]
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
                marker=dict(size=13, color=COLORS["amber"], symbol="circle-open", line_width=3),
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
        "the Ridge penalty, one line per label over ten orders of magnitude, each line's highest "
        "point ringed in amber, against a dashed zero line. The lines are separated from each "
        "other by more than any of them moves across the penalty range, and each falls away at "
        "the strongest penalties.",
    )
else:
    print(
        "No declared label carries a Ridge configuration, so there is no penalty sweep to "
        "trace. Which estimators this section can show is decided by the per-label menus at "
        "config/training/{label}.yaml."
    )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 阅读要点
#
# **决定正负方向的是目标，而非惩罚强度。** 先看 `by_label`。同一组 28 个配置、使用相同折和相同特征，仅因拟合的前瞻收益列不同，IC 就会落在零线的不同侧。Ridge 惩罚强度即使跨越十个数量级，指标的变化仍小于目标选择带来的变化。
#
# **两项比较针对的并不是同一件事，而这正是差异的来源。** 模型在收益空间内最小化平方误差；某家公司若收益达到原来的三倍，其误差可能是典型公司的数百倍，因此会主导系数的拟合方向。评价指标则是每月横截面的秩相关：同一家公司只是数千名公司排名中的一个靠前成员。几乎完全由极端右尾调节的过程，却要按几乎不受这些极端值影响的排序来评分。两种选择都没有缺陷；它们回答的是不同问题。
#
# **`fwd_ret_1m_win` 是检验这一机制的对照目标，本次运行会实际衡量其影响，而非只作断言。** `02_labels` 按月裁剪横截面尾部，正是因为平方误差方法不适合直接处理个股月度横截面。使用同一参数网格拟合裁剪列，只改变了一个变量；`by_label` 中这两个目标对应行的差异，就是上述机制的影响大小。第 4 节的直方图显示被裁剪的数据比例很小，而表格展示了这种裁剪对结果的影响。
#
# **与 `04_evaluation` 对照阅读。** 那本笔记本在相同折上逐项检验了这些特征，发现了文献所描述的横截面排序。信号存在于这些列中。若线性拟合针对一个目标无法恢复该排序，却能针对同一目标的裁剪版本恢复，那么这反映的是两者之间拟合过程的情况，而不是特征本身。
#
# **在每个目标上，最强的收缩都有害无益。** Ridge 曲线在大部分范围内较平缓，在惩罚强度最大时下降。这与其他案例中的共线性解释相反；在那里，收缩有助于改善结果。此处拟合并非败于相关列，因此缩小系数幅度只会削弱拟合本已不多的能力，却无法解决错位的原因。
#
# **这些结果本身不能用于策略筛选。** IC 衡量预测能否正确排列公司，而不衡量按该排序交易的策略扣除成本和换手影响后是否赚钱。每月在数千只股票间调仓时，换手成本的影响最显著；在这组特征中，规模最小、`Spread` 最大的公司最可能使纸面排序无法交易。策略筛选依据本笔记本刚发布的总体上计算的验证集回测 Sharpe，并在 [`11_backtest`](11_backtest.ipynb) 中进行。
#
# **已知局限。** IC 是月度秩相关的平均值，没有调整持续性特征导致的跨月依赖，因此它是排序诊断指标，而非检验；`04_evaluation` 会对单个特征进行该项统计推断。参数网格只在特征和折固定时沿惩罚强度作一维扫描。此外，这里的所有数值都来自验证折；案例研究进行到本笔记本时，这些折已经被多次查看。
#
# **接下来**：[`06_gbm`](06_gbm.ipynb) 会对相同目标拟合梯度提升模型。其默认也最小化相同的平方误差，因此值得关注的是，在采用分裂而非直接求解的模型中，原始与裁剪目标之间的差距是否仍然存在；[`10_model_analysis`](10_model_analysis.ipynb) 会对此作出明确判断，而非猜测。
