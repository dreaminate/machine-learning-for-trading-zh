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
# <a id="short-straddles-when-the-loss-you-minimize-is-not-the-metric-you-are-judged-on"></a>
#
# # 卖出跨式组合：最小化的损失函数并非评判指标
#
# 本案例研究中的头寸是卖出平值跨式组合，距离到期约一个月：卖出看涨期权和看跌期权，收取两份权利金，并在期权到期时保留剩余收益。这是典型的做空波动率交易，其收益具有不对称性，且会影响下文的所有内容。 **其最大收益是收取的权利金，因此回报有明确上限。潜在亏损则没有上限，因为标的价格可以向任一方向无限变动。** 在此样本中，该头寸多数时候盈利；典型盈利仅为权利金的一小部分，而最差结果会亏损数倍于权利金。
#
# 这种收益形状引出了本 notebook 要回答的教学问题。线性回归通过**最小化平方误差**来拟合：它选择一组系数，使预测回报尽可能接近实际回报；偏差为两倍的观测对目标函数的贡献是四倍。本 notebook 报告的指标是秩相关，即**信息系数**：它只考察头寸排序是否正确，把亏损 20% 和亏损 9,000% 视为相邻结果。对于对称且表现良好的目标变量，这两种指标足够一致，区别无关紧要；但对于此处的目标变量，它们并不一致，因此第 5 节会据此解读结果。
#
# 特征描述头寸及其对应的波动率面：希腊值、隐含波动率及其动量、五种期限的已实现波动率、另外五种期限的方差风险溢价、买卖价差，以及行权价与现货价格的距离。许多特征彼此近似重复，因此此处的惩罚项扫描与其他案例研究承担相同作用。**正则化**在拟合目标函数中增加系数大小惩罚；惩罚强度应取多少是经验问题，本 notebook 会扫描跨越十个数量级的取值来回答。
#
# 两个折分别在 2019 年和 2020 年验证。后一年度中，做空波动率头寸经历了它本来就是为承受而获取补偿的事件。
#
# **学习目标。** 完成本 notebook 后，你将能够：
#
# - 读取案例研究为某个标签声明的模型集合，并说明每个声明名称对应哪个估计器及其超参数。
# - 将这些声明与磁盘上的数据绑定，并在拟合前检查所有配置是否基于相同头寸、日期和折进行度量。
# - 在 walk-forward 折上拟合一组模型，并为每个配置发布一套完整的验证预测。
# - 描述卖出期权头寸的收益结构，并说明平方误差损失和秩相关为何会对同一个模型得出不同评价。
# - 识别建模结果反映的是目标变量本身，而非特征的情况。
# - 将自定义配置运行到私有运行日志副本中，并与此处提供的配置在相同条件下进行比较。
#
# **书中参考**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索核算与运行日志）介绍本 notebook 所写入的运行日志。
#
# **前置条件**：[`02_labels`](02_labels.ipynb) 已构建跨式组合收益，
# [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定 walk-forward 折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整的验证预测，分别写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名总体。
# [`12_backtest`](12_backtest.ipynb) 会读取该总体，将每个成员与等权基线比较，并按验证回测 Sharpe 选择。 **选择在该处进行，而非此处。** 本 notebook 按信息系数对配置排序，以展示正则化对这组特征的影响；此处排序不决定任何事项。

# %%
"""在 walk-forward 折上拟合已声明的卖出跨式组合线性模型总体。"""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl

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
from utils.cv_splits import load_evaluation_config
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
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪个标签、哪些模型
#
# 标签是模型要预测的对象。本案例研究的扫描中只有一个标签：`ret_to_expiry`，即卖出跨式组合从决策日到期权到期日的收益。与股票案例研究不同，此处没有期限可选，因为期限由金融工具决定，而非实验设计——头寸持有至合约到期，在这个股票池中到期时间为三至五周。
#
# **本 notebook 会拟合扫描所声明的每个标签**；此处声明的只有一个。标签集合来自 `labels.primary` 和 `labels.variants`，二者位于 `config/setup.yaml` 中；其中 `variants` 为空。若要仅运行一个子集，可使用上方的 `LABELS` 限制。
#
# **`config/training/` 中有五份菜单，其中四份不属于此次扫描。** `fwd_ret_5d`、
# `fwd_ret_10d`、`fwd_ret_dh_5d` 和 `fwd_ret_dh_10d` 是固定期限标签，
# [`02_labels`](02_labels.ipynb) 仍会写出这些标签，因为
# [`03_financial_features`](03_financial_features.ipynb)、
# [`05_evaluation`](05_evaluation.ipynb) 和 [`90_ic_diagnostic`](90_ic_diagnostic.ipynb) 会读取它们；这些标签从扫描中移除后，相应菜单仍保留。菜单声明的是要*针对*某个标签拟合什么；`setup.yaml` 声明的是扫描会拟合哪些标签。下方单元格展示后者，并打印一个单元素元组。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 中的一个预设文件，该文件保存该配置的超参数。下方数据框列出上述每个标签的菜单，并将每个名称解析为其指定的估计器类及构造该类时使用的参数。若要更改运行内容，应编辑菜单或预设文件，而非本 notebook。
#
# 此网格涵盖惩罚项的两种形式：
#
# - **Ridge** 惩罚系数平方和，使相关特征对应的系数彼此收缩，并保留每个特征；惩罚强度由 `alpha` 决定。网格中的 `alpha` 以 10 的幂递增，跨越十个数量级，因为合适的值取决于设计矩阵的尺度和共线性，而这两者都无法预先确定。
# - **Lasso** 惩罚系数绝对值之和，使其中一些系数恰好变为零：它会筛选特征，而非仅收缩系数。**ElasticNet** 混合这两种方法。
#
# 此处用 `alpha_frac` 而非原始惩罚强度参数化 Lasso 和 ElasticNet。每折都有一个阈值惩罚值 $\alpha_{\max}$——使所有系数归零的最小惩罚值——并根据该折自身数据计算。`alpha_frac` 表示所采用的惩罚值占该阈值的比例，因此同一个声明的 `alpha_frac` 在每折含义相同，而固定的原始惩罚值在各折含义会不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，而缩小后的运行所声明的成员集合与标准总体不同。总体一经写入便不可变，因此这类运行必须使用自己的名称发布。将载入的行与完整声明目录进行比较，就能发现任一参数造成的缩减，并在此处明确指出，而不是等到后续单元格在哈希消息中才发现。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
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
# 菜单条目会说明拟合哪个估计器，但不会说明当前有哪些特征列、walk-forward 折的边界在哪里，或哪些头寸—日期配对同时有特征行和标签。**解析**请求的步骤会读取标签和特征文件，根据 `config/setup.yaml` 中的 walk-forward 参数计算折边界，确定每次拟合预期要预测的确切行集合，并将依赖数据的超参数转换成实际使用的数值——对于 Lasso，即每折自己的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析过程只读取输入，不进行拟合，因此在任何计算开始前都可以检查下方计划。需要检查三项内容：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致。** 它们分别表示设计矩阵的宽度、有可交易跨式组合的标的数量，以及待预测的头寸—日期配对数量。此处所有配置读取相同的特征矩阵；若某行不同，就意味着该配置使用了不同样本进行度量，结果无法与其他配置比较。
# - **所有位置的 `folds` 相同**，且等于 `05_evaluation` 确定的 walk-forward 切分数量。
# - **`validation_start` 和 `validation_end` 覆盖开发样本。** 留出期尾部不得出现在此处：它会在案例研究末尾单独评分，若它出现在此窗口中，就意味着它曾被用于选择。
#
# 每行还带有 `training_hash`：它是该项计算的身份标识，由所有可能改变其结果的内容推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了该哈希包含哪些内容，以及它所带来的后续属性。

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
# 2. 用该列在训练窗口内的中位数填补缺失特征值，然后将每列标准化为均值为零、方差为一。中位数和标准化参数都只在训练行上拟合，再应用到验证行，因此验证窗口中的数据不会进入拟合；
# 3. 使用该折已解析的参数拟合估计器；
# 4. 对该折的验证行作出预测。
#
# 各折预测会拼接成一个覆盖完整验证期的序列，这就是 walk-forward 预测集：每个日期的预测都来自只看过该日期之前数据的模型。随后，本次运行会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，并写入根据预测计算的指标。它按配置逐一写入，而非在最后一次性写入，因此中断只会影响正在处理的配置，不会影响其他配置。
#
# 每个拟合线性模型的案例研究都调用同一个运行器，因此结果可以比较。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只拟合一次，因此只有一个检查点，也没有学习曲线可绘制。
#
# **本调用发布的是一个总体**：一个命名且不可变的预测集列表，列出本次将生成的预测集。列表会在首次拟合前根据已解析的规格计算并写入；此后其中每个成员都必须存在且完整。这使下游比较定义明确——`12_backtest` 回测的是这个总体，而非注册表中碰巧存在的预测——也因此某个配置引发异常时，整个调用会失败，而不会发布缺少成员的总体。已完成的内容仍保留在注册表中，再次运行时只拟合缺失项。
#
# **一个名称一次只对应一代结果。** 任何改变训练身份的变更都会改变相关预测哈希，因此本次运行计算的成员不再是同名较早快照所声明的成员。`SUPERSEDES_POPULATION` 指明此类运行要取代的快照。此处该值为空，因为本总体没有前代；该值也参与总体哈希计算。
#
# 若已有名称下的成员列表发生变化，`create` 会拒绝创建，除非此处指明当前快照；因此该参数是执行重拟合所必需的，而非防止数据损坏的预防措施。重新发布完全相同的列表则不会产生任何操作。

# %%
# `11_model_analysis` 和 `12_backtest` 按名称解析此总体，因此默认名称是与它们衔接的约定，而非随意选择的标签。缩小成员集合的运行必须使用自己的名称。
population_name = POPULATION_NAME or "sp500-options-linear-validation-v1"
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

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不会是零。每个身份都会从输入重新推导，注册表中已经有相匹配的行，因此运行器会返回已存储的结果，而不会再次拟合——所以原样重新运行本 notebook 所花的时间仅用于读取数据。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在一个 workspace 中打开此研究；workspace 有自己的注册表和制品，但读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["ret_to_expiry"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单已声明配置的一个子集；若名称未在菜单中声明，就会报错，而不会悄悄少拟合几个模型。若要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并将 `ridge_a3.0` 列入该标签菜单的 `linear:` 下。修改现有预设会改变该配置的身份，因此结果会作为新行与旧行并列登记，而不会覆盖旧结果。
#
# 为本次运行指定独立的 `population_name`：一个名称永久对应一组成员，若将其用于另一组成员就会报错。所有下游阶段都读取注册表，而非 notebook，因此以此方式生成的预测会在你的 workspace 中与此处提供的预测一样，进入同一流程进行筛选和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明其余内容，包括如何先在缩减后的股票池中演练。

# %% [markdown]
# <a id="4-what-the-target-looks-like"></a>
#
# ## 4. 目标变量的分布形状
#
# 在查看模型结果前，先看目标变量本身，因为下方结果取决于该分布的形状。每个观测值对应一个持有至到期的跨式组合。计数采用对数坐标轴，因为左尾出现频率比众数低数千倍；若使用线性计数轴，左尾会被压得几乎不可见。
#
# **仅在开发样本上度量。** 磁盘上的标签制品覆盖到数据末尾，包括留出期；`02_labels` 已说明这一点：文件包含封存期的交易时段，但没有任何诊断会读取它们。若描述整个样本的目标分布，就会把部分基于封存结果计算的统计量带入验证阶段的 notebook。
#
# 截断依据是每个跨式组合结算的日期，而非观察到信号的日期。2020 年 12 月开仓的跨式组合会在 1 月到期；无论信号多早出现，其收益都由留出期内的价格决定，若按信号日截断就会将它保留下来。`02_labels` 和 `05_evaluation` 都应用结算日期规则，且制品包含 `dte_calendar`，因此此处也能使用同一规则。
#
# 该分布有两个重要特点。第一，收益有明确上限：卖出跨式组合的最大收益是收取的权利金，因此回报不会超过 1。第二，收益没有下限：标的大幅变动会导致亏损达到权利金的数倍，本样本中最差的观测值亏损更是权利金的许多倍。因此，该分布的典型结果是小幅盈利，但少数极大亏损会将均值拉到零以下。

# %% tags=["results"]
# 策略实际交易的标签从 `setup.yaml` 读取，而非在此使用常量，因此本节描述的目标与扫描发布结果所针对的目标相同。
primary = primary_label(study)
holdout_start = (
    pl.Series([str(load_evaluation_config("sp500_options")["holdout_start"])]).str.to_date().item()
)
labels = study.labels.get(primary, execution_tier=EXECUTION_TIER).load()
if "dte_calendar" not in labels.columns or labels.get_column("dte_calendar").null_count():
    raise ValueError("the primary label artifact carries no expiry horizon to settle on")
settlement = pl.col("timestamp") + pl.duration(days=pl.col("dte_calendar"))
development = labels.with_columns(settlement.alias("settles")).filter(
    pl.col("settles") < holdout_start
)
label_values = development.get_column(primary).drop_nulls().to_numpy()
last_settlement = development.get_column("settles").max()
print(
    f"{len(label_values):,} straddles settling before the {holdout_start} holdout, "
    f"the last of them on {last_settlement:%Y-%m-%d}"
)

summary = pl.DataFrame(
    {
        "statistic": ["minimum", "median", "mean", "maximum", "share positive", "share below -1"],
        "value": [
            float(label_values.min()),
            float(np.median(label_values)),
            float(label_values.mean()),
            float(label_values.max()),
            float((label_values > 0).mean()),
            float((label_values < -1).mean()),
        ],
    }
)
summary

# %%
fig_label = go.Figure(
    go.Histogram(
        x=label_values,
        nbinsx=120,
        marker_color=COLORS["blue"],
    )
)
fig_label.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_label.update_layout(
    title="A short straddle is capped above and unbounded below",
    height=460,
    width=900,
    showlegend=False,
    margin=dict(t=70),
    bargap=0.02,
)
fig_label.update_xaxes(title_text="Return to expiry", type="linear")
fig_label.update_yaxes(title_text="Positions", type="log")
show_plotly_with_alt(
    fig_label,
    "Histogram of the short straddle's return to expiry on a logarithmic count axis. The mass "
    "sits between a small loss and a return of one, with a hard edge at one and a long thin tail "
    "of losses extending far to the left of a dashed line at zero.",
)

# %% [markdown]
# <a id="5-what-the-models-produced"></a>
#
# ## 5. 模型结果
#
# 每个配置一行，从注册表中读取。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对头寸排序，再按这些头寸后来取得的收益排序，计算两个排序的相关性，并对整个验证期的相关性取平均。它衡量模型对头寸排序是否正确；零表示不存在关系，正值表示排序方向正确，负值表示方向错误。
#
# `ic_n_days` 表示有明确定义相关性的验证日期数量。若模型系数集中在一两个特征上，某些日期对每个头寸的预测值几乎相同；常数与任何对象都没有秩相关，因此这些日期不会贡献任何相关性。`full_coverage` 标记在所有这些日期上都完成度量的配置。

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

# %% [markdown]
# 目录现在每个配置一行，并将扫描自身的声明与运行所得度量合并。接下来标记哪些行覆盖了所有验证日期，拒绝无法绘图的数据形状，并展示配置排序。

# %% tags=["results"]
# 覆盖率按每个标签自身的最大值判断。当前扫描只声明一个标签，因此无论按标签还是全局计算，结果都相同；但这里按标签计算，因为只要在 `setup.yaml` 增加一个变体，全局最大值就可能在与模型毫无关系的情况下将整个网格标记为不完整。
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
# 下方图表展示单个面板，仅当扫描只含一个标签时才合适。若在 `setup.yaml` 中增加变体，必须像 `fx_pairs` 和 `cme_futures` 那样按标签分面，而不能悄悄汇总成一个排序。
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figures before adding a sweep variant"
    )
catalog.select(
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格的排序结果
#
# 图中只展示在全部 `full_days` 个验证日期上完成度量的配置。关键参照是零线：低于零线的柱形表示模型在样本外的排序方向错误。


# %%
def compact(params: str) -> str:
    """压缩显示某个标签声明的参数：`alpha=1000000.0` 会显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
leader = full.row(0, named=True)

fig_ic = go.Figure(
    go.Bar(
        x=full.get_column("config_name").to_list(),
        y=full.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["amber"] if name == leader["config_name"] else COLORS["blue"]
            for name in full.get_column("config_name")
        ],
        text=[f"{value:+.3f}" for value in full.get_column("ic_mean")],
        textposition="outside",
        cliponaxis=False,
    )
)
fig_ic.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid",
    height=500,
    width=1100,
    showlegend=False,
    margin=dict(t=70),
)
fig_ic.update_xaxes(title_text="Configuration (sorted by validation IC)", tickangle=-45)
fig_ic.update_yaxes(title_text="Mean cross-sectional IC (validation)")
show_plotly_with_alt(
    fig_ic,
    "Bar chart of mean validation information coefficient for every full-coverage linear "
    f"configuration, sorted descending, against a dashed zero line. {leader['config_name']} "
    f"({compact(leader['params'])}) is highlighted in amber at the top of the ranking at IC "
    f"{leader['ic_mean']:+.3f}. Every bar falls below the zero line.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独考察收缩效应
#
# 柱状图混合展示了三种估计器。只沿 Ridge 惩罚强度观察 IC，可以分离出收缩效应，同时固定估计器、特征和折，仅改变 `alpha`。alpha 从每个配置声明的参数中读取，而非从名称中解析，因此曲线展示的就是实际拟合值。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("alpha")
)
if ridge.height:
    log_alpha = np.log10(ridge.get_column("alpha").to_numpy())
    ridge_ic = ridge.get_column("ic_mean").to_numpy()
    peak = int(np.argmax(ridge_ic))
else:
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# 惩罚参数网格跨越十个数量级，因此使用对数坐标轴展示。

# %%
if ridge.height:
    fig_alpha = go.Figure(
        go.Scatter(
            x=log_alpha,
            y=ridge_ic,
            mode="lines+markers",
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=8, color=COLORS["blue"]),
        )
    )
    fig_alpha.add_trace(
        go.Scatter(
            x=[log_alpha[peak]],
            y=[ridge_ic[peak]],
            mode="markers",
            marker=dict(size=15, color=COLORS["amber"]),
            showlegend=False,
        )
    )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=500,
        width=900,
        showlegend=False,
        margin=dict(t=70),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of the "
        "Ridge penalty, against a dashed zero line. The curve sits below zero across the grid and "
        f"rises towards zero as the penalty strengthens, reaching its maximum at "
        f"1e{int(round(log_alpha[peak]))} marked in amber.",
    )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 需要关注的现象
#
# **没有任何配置的 IC 高于零，收缩最强的配置最接近零。** 随 Ridge 惩罚增强，曲线逐渐趋向零；这种形状表明惩罚项剩下的作用只是抵消未惩罚拟合学到的内容。惩罚足够强的线性模型会给出常数预测，而常数与任何对象都没有秩相关；因此该曲线正趋向零。若模型改进的方向是趋近于零，那么它就没有可保留的排序能力。
#
# **目标变量的影响大于特征的影响。** 请看第 4 节的收益直方图。最小二乘法选择系数，使预测收益与实际收益之间的平均平方距离最小；因此，亏损 9,000% 的头寸对目标函数的贡献约为亏损 20% 头寸的 200,000 倍。拟合结果几乎完全是在描述左尾：试图判断哪些跨式组合会发生极端亏损。信息系数提出的是另一个问题——头寸排序是否正确——在这个问题上，灾难性亏损和轻微亏损是相邻结果。平方误差损失和秩相关这两个看似合理的选择，在此衡量的几乎是互不相干的内容；参数网格展示了它们可能相差多远。
#
# **这是金融工具的属性，而非建模错误。** 卖出期权头寸的收益上限有限、下限无界，因为卖出保险就是如此。可以变换目标变量——进行缩尾、转换为排序，或改用不对残差平方的损失函数——但每种做法都是含义不同的另一项实验，而非可悄悄应用的修复。线性阶段得出的结论是：未经变换的目标变量与平方误差拟合不能结合成排序模型。在对同一头寸—标签组合使用更灵活的模型家族之前，了解这一点很有价值。
#
# **两个折，其中一个是 2020 年。** 做空波动率头寸在那一年经历的，恰恰是它本应因承担而获得补偿的事件。因此，一半验证证据来自主导拟合目标函数的分布区域；只有两个折，无法区分特征集合本身较弱，还是验证窗口缺乏代表性。
#
# **以上结果都不用于选择。** IC 衡量预测对头寸排序是否正确，而不是交易这些头寸的策略在扣除成本后是否盈利。本案例中这两者比本书其他任何地方都更不一致：无论排序是否正确，卖出跨式组合都能收取权利金；而一个月期期权的买卖价差本身就足以决定交易结果。选择依据是对本 notebook 刚发布的总体进行验证回测所得的 Sharpe，该步骤在 [`12_backtest`](12_backtest.ipynb) 中完成。
#
# **已知限制。** IC 是逐日秩相关的平均值，没有校正一个月持有期造成的头寸重叠。参数网格是在特征和折固定时对惩罚强度进行的一维扫描。此处的每个数值都在验证折上度量；案例研究推进到本 notebook 时，这些验证折已经被反复查看多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 会针对相同的目标变量拟合梯度提升模型。它沿用平方误差目标函数，因此同样受左尾影响；要关注的比较不是它的排序是否更好，而是它的额外灵活性是否用于更细致地描述左尾——这会改善损失，却未必改善排序。
