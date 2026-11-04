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
# <a id="option-analytics-can-what-the-options-market-prices-rank-the-stock"></a>
#
# # 期权分析：期权市场定价能否为股票排序？
#
# 本书其他案例研究都根据预测对象的历史数据构建特征——过去的收益、波动率和成交量。本案例并非如此：特征来自以各只股票为标的的期权，而期权价格不是对已发生事情的记录，而是市场参与者今天愿为未来的权利支付多少。隐含波动率、看跌与看涨期权之间的偏度、期限结构斜率，以及隐含方差与实现方差之差，都是市场对未来作出的判断。
#
# 因此，此处的问题比“这些特征是否有效”更具体：这些特征本身已经是预测，来自承担资金风险的市场参与者。若如此有信息的预测仍无法为横截面股票排序，关键就在于理解它究竟在预测*什么*。
#
# 设计矩阵与本书其他案例研究一样存在冗余——隐含波动率在三个期限上出现，还以排序、百分位和两个 z 分数形式出现；方差风险溢价也以水平值、排序和 z 分数形式出现——因此，此处的惩罚项网格搜索与其他案例研究承担相同任务。**正则化**会在拟合目标中加入系数大小惩罚，惩罚强度应取多大是一个经验问题；本 notebook 会跨越十个数量级进行尝试。
#
# 共两个折，其中一个在 2020 年进行验证。本期权分析数据集可用历史较短，因此 `05_evaluation` 设置的滚动前推验证窗口为 2019 年和 2020 年。无论模型发现了什么或一无所获，它们面对的都是包含样本中最快速波动率冲击的一段时期。
#
# **学习目标**。完成本 notebook 后，你将能够：
#
# - 阅读案例研究为某个标签声明的模型集合，并说明每个配置名对应哪种估计器及哪些超参数。
# - 将这些声明与磁盘上的数据绑定，并在拟合开始前检查每个配置是否都基于相同股票、相同日期和相同折进行评估。
# - 在滚动前推折上拟合一组模型，并为每个配置发布完整的验证预测集。
# - 说明由期权隐含量构成的特征集预测的是什么，以及该预测对象为何不同于本 notebook 要求其排序的量。
# - 阅读某个标签的网格结果全部位于零的一侧、而另一个标签全部位于另一侧的情况，并说明这能证明什么、不能证明什么。
# - 将自己的配置运行到私有副本运行日志中，并与此处提供的配置在同一条件下比较。
#
# **书中参考**：第 11 章（机器学习流水线）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折，并筛选了单个特征。
#
# **写出内容**：每个配置对应一次训练运行和一套完整的验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入具名模型群组。 [`14_backtest`](14_backtest.ipynb) 会读取该模型群组，将每个成员与等权基准比较，并依据验证回测 Sharpe 选择配置。**选择在回测阶段进行，不在此处进行**。本 notebook 按信息系数为配置排序，以展示正则化对该特征集的影响；此处的排序不作任何决策。

# %%
"""在滚动前推折上拟合已声明的期权分析线性模型群组。"""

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
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="06_linear",
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 选择哪个标签，以及哪些模型
#
# 标签是模型要预测的对象。本案例在 `config/setup.yaml` 中声明五个标签。主标签 `fwd_ret_5d` 是决策日期之后五个交易日的股票总收益，也是策略章节实际交易的预测期。`fwd_ret_10d` 是同一概念在更长预测期上的版本；`fwd_ret_risk_adj_5d` 用波动率估计值缩放收益；`fwd_dir_5d` 和 `fwd_dir_10d` 则是分类版本，预测方向而非幅度。
#
# **本 notebook 在一次运行中拟合所有已声明标签**。每个标签在 `config/training/{label}.yaml` 中都有自己的训练菜单，按特征族列出该标签要拟合的配置名。没有菜单文件的标签就没有声明模型，也没有模型可拟合；下方列出的是声明了线性模型的标签。`LABELS` 可将运行范围缩小到子集，但这只是诊断运行，并非规范模型群组。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都会解析到共享目录 `case_studies/config/{model_type}/` 下的预设文件，其中保存该配置的超参数。下方表格列出每个已声明标签的菜单，并将每个名称解析为它所指定的估计器类及其构造参数。若要更改运行内容，应编辑菜单或预设，而非本 notebook。
#
# 网格覆盖惩罚项的两种形式：
#
# - **Ridge** 对系数平方和施加惩罚，使相关特征的系数彼此收缩，同时保留所有特征；惩罚强度由 `alpha` 控制。网格让 `alpha` 按十的幂变化，覆盖十个数量级，因为有效取值取决于设计矩阵的尺度和共线性，而这两者都无法事先确定。
# - **Lasso** 对系数绝对值之和施加惩罚，使部分系数精确变为零：它会选择特征，而非收缩所有特征。**ElasticNet** 混合这两种惩罚。
#
# 此处用 `alpha_frac` 而非原始惩罚强度为 Lasso 和 ElasticNet 参数化。每个折都有一个阈值惩罚 $\alpha_{\max}$，即能将所有系数压为零的最小值；该值根据该折自身数据计算。`alpha_frac` 表示实际应用的惩罚占该阈值的比例，因此一个已声明的 `alpha_frac` 在每折含义相同，而固定的原始惩罚强度在不同折上含义会变。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩减运行声明的成员集与规范模型群组不同。模型群组一经写出便不可变，因此此类运行必须使用自己的名称发布：否则在全新工作区中，它会将不完整快照登记为规范群组；若完整群组已存在，注册表则会拒绝写入。将已加载行与完整声明目录比较，可以捕捉任一参数造成的缩减，并在此处明确报告，而非等到几个单元格之后才在哈希信息中提示。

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
# ## 2. 将模型声明绑定到数据
#
# 菜单条目说明要拟合哪种估计器，但不说明当前有哪些特征列、滚动前推折的边界在哪里，或哪些“股票—日期”对同时具有特征行和标签。**解析**请求时会查明所有这些内容：读取标签和特征文件；根据 `config/setup.yaml` 中的滚动前推参数计算折边界；确定每次拟合预计要预测的精确行集；并将依赖数据的超参数转换为实际使用的数值——对于 Lasso，即每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析会读取输入，但不会进行拟合，因此可在任何计算开始前检查下方计划。需要核对三项：
#
# - **每一行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都相同**。它们分别表示设计矩阵宽度、拥有可用期权曲面的股票数量，以及待预测的“股票—日期”对数量。此处每个配置读取相同的特征矩阵；若某行不同，就说明该配置在不同样本上评估，结果不能与其他配置比较。
# - **各行的 `folds` 相同**，并且等于 `05_evaluation` 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**。不得包含留出期末端：留出集只在案例研究末尾评分一次，若它出现在该窗口内，就表示它已被用于选择。
#
# 每行还带有 `training_hash`，即该次计算的身份标识，由所有可能改变结果的输入推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其组成内容及其含义。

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
# ## 3. 拟合模型群组
#
# `run_model_population` 会拟合每个已解析请求。对每项请求，它遍历各折，并在每折中：
#
# 1. 取出该折训练窗口中的行；
# 2. 用训练窗口中该列的中位数填补特征缺失值，再将每列标准化为零均值、单位方差。中位数和标准化参数都只在训练行上拟合，再应用到验证行，因此验证窗口的信息不会进入拟合；
# 3. 使用该折解析后的参数拟合估计器；
# 4. 预测该折的验证行。
#
# 将各折预测拼接成覆盖整个验证期的一条序列，这就是滚动前推预测集：每个日期都由只见过此前数据的模型预测。随后每次运行都会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测结果，以及基于预测计算的指标。这些内容按配置逐项写入，而非最后一次性写入，因此中断时只会影响正在处理的配置。
#
# 所有拟合线性模型的案例研究都调用同一个运行器，因此结果可比较。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只拟合一次，也就只有一个检查点，没有学习曲线可画。
#
# **该调用发布的是一个模型群组**：一份具名且不可变的预测集清单。清单由已解析规格在首次拟合前计算并写下；之后每个成员都必须存在且完整。这样下游比较才有明确对象——`14_backtest` 回测的是该模型群组，而非注册表中碰巧存在的预测——因此任何配置报错都会使整个调用失败，而不会发布少一个成员的群组。已完成的内容仍保留在注册表中，重新运行时只拟合缺失项。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-linear-validation-v1"
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时 `reused` 不会是零。每项身份都会从输入重新推导；注册表中已有匹配行时，运行器会返回已存结果，而不会重新拟合。因此，不改动地再次运行本 notebook，只需花费读取数据的时间。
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
#     study, "linear", labels=["fwd_ret_5d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 只拟合菜单已声明配置的一个子集；若名称未在菜单中声明，就会报错，而不会静默地少拟合几个模型。若要拟合新配置，应在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并将 `ridge_a3.0` 列在相应标签菜单的 `linear:` 下。编辑已有预设会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不会替换旧结果。
#
# 为本次运行使用自己的 `population_name`：一个名称永久对应一组成员，若将它用于另一组成员就会报错。所有下游阶段读取注册表而非 notebook，因此在你的工作区中生成的预测会与此处提供的预测一样参与选择和回测。 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 还介绍其他事项，包括如何先在缩减投资范围上演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 从注册表读取，每个配置和标签一行。`ic_mean` 是**信息系数**：在每个验证日期，分别按模型预测值和股票随后实现的收益排序，计算两个排序之间的相关性，再对验证期内的日度相关性求平均。它衡量模型为股票排序是否正确；零表示没有关系，正值表示方向正确，负值表示方向相反。
#
# 目录与菜单连接时，必须**同时**使用 `label` 和 `config_name` 两列。配置名只在单个标签的菜单内唯一，不在各菜单间全局唯一：此处每个回归标签都声明了 `ridge_a1.0`，所以仅按配置名连接会让每条结果行按声明该配置的标签数倍增，表中充满 IC 完全相同的副本。
#
# `ic_n_days` 表示产生有效相关性的验证日期数；覆盖率则相对于**各标签自身**的最大日期数计算。不同标签原本可用日期数就不同——十日收益窗口比五日窗口更早结束——因此使用统一最大值会因与模型无关的原因，将某个标签误判为不完整。在单个标签内，这项检查发挥了应有作用：若模型系数收缩到一两个特征，某些日期它对所有股票的预测值就会近乎相同；常数列也与任何变量都没有秩相关；此时 IC 就是对模型自行筛出的样本求平均。`full_coverage` 标记在该标签所有日期上都完成评估的配置。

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

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 拟合时主标签排在最前。若子集运行排除了主标签，图表就会按实际拟合的某个标签排序，而非按不存在的标签排序。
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
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 网格在每个标签上的表现
#
# 下方表格展示本 notebook 要进行的比较；只有在一次运行中拟合所有已声明标签，才能形成这张表。所有标签使用相同特征和相同折。三个回归标签共享一个含 28 个配置的菜单，因此表格前三行之间只改变了预测对象。两个 `fwd_dir_*` 标签各自声明了 10 个分类器，因为 Ridge 回归不能处理二元结果；应将这两行彼此比较，并与各自的回归兄弟标签比较，而非视作同一网格中的另外两个成员。`configurations` 列用于区分配置。
#
# 对照 `n_positive` 与 `configurations`。若某标签的整个网格都位于零的一侧，说明结果主要与标签有关；若网格跨越零，则说明配置之间的差异大于特征带来的差异。
#
# 每行还可有 `auc_mean_daily`，它按日期衡量评分将上涨股票与未上涨股票区分得有多好；`direction_label` 则说明 AUC 对照的是哪个标签。分类行针对自身标签评分，因此该列为空。回归行没有自身类别，所以将预测收益作为排序信号，与声明的方向标签兄弟项对照：`fwd_ret_5d` 对应 `fwd_dir_5d`，`fwd_ret_10d` 对应 `fwd_dir_10d`。这样回归行与其分类兄弟行可用一个数值比较：日期相同、结果相同，只是获取方式不同。`fwd_ret_risk_adj_5d` 没有声明方向兄弟项，因此完全不计算 AUC；此处空值表示未计算，而非零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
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
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚强度网格的排序
#
# 每个标签一个面板，并共用纵轴尺度，因此比较的是不同标签，而非各面板分别缩放后的结果。图中只绘制在该标签全部日期上都完成测量的配置。关键参照是零线：柱位于零以下表示模型在样本外的排序方向错误。
#
# 所有面板的配置顺序保持一致，依据是它们在主标签上的排名；因此，某个面板中的柱条若不递减，就说明该标签对配置网格的排序不同。


# %%
def compact(params: str) -> str:
    """将已声明参数格式化用于标签：`alpha=1000000.0` 显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 会在列间共享坐标轴；只有一列时它不起作用，每个面板都会各自缩放以填满空间。将每行坐标轴与第一行对齐，才能让所有标签共用一个纵轴尺度，这正是将面板纵向堆叠的目的。
fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
# 若某标签的菜单声明了不同配置（分类标签就是如此），就保留其自身成员，并将其追加在共享排序之后，而非将其丢弃。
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
    title="Which side of zero the grid sits on depends on the label, not the penalty",
    height=260 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 哪些标签的结果超过零是数据框中的事实，因此替代文本会读取并描述该事实，而非预先断言。将所有柱都描述为负值，曾适用于本 notebook 过去拟合的单个标签，但不适用于现在拟合的标签集合。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
# 面板是否重叠同样是数据框中的事实。若写死某个幅度（例如“面板内部的跨度相对于面板之间的差距很小”），下一次运行就会过时；因此这里直接读取并比较这两个量。
leader = by_label.sort("best_ic", descending=True).row(0, named=True)
rest_best = by_label.filter(pl.col("label") != leader["label"]).get_column("best_ic").max()
if rest_best is None:
# `LABELS` 只含一个标签的运行没有第二个面板；对空选择调用 `max()` 会得到 null，而非数值：比较时会报错，若将其格式化，就会针对从未执行的比较发布替代文本示例“the closest two lines come within nan of each other”。
    separation_text = (
        f"there is one panel: this run fitted {leader['label']} alone, whose configurations "
        f"span {leader['worst_ic']:.4f} to {leader['best_ic']:.4f}, so no comparison across "
        "labels is drawn"
    )
elif leader["worst_ic"] > rest_best:
    separation_text = (
        f"the panels do not overlap: {leader['label']}'s weakest configuration scores "
        f"{leader['worst_ic']:.4f}, above the {rest_best:.4f} that is the best any other label "
        "reaches"
    )
else:
    separation_text = (
        f"the panels overlap: {leader['label']} leads on its best configuration "
        f"({leader['best_ic']:.4f}) but its weakest ({leader['worst_ic']:.4f}) falls inside "
        f"the range other labels reach, whose best is {rest_best:.4f}"
    )
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label sharing a vertical scale, each panel's highest "
    "bar in amber and the rest in dark navy, with a dashed zero line across each. The bars are "
    "held in the primary label's ranking order in every panel, so a panel that does not descend "
    f"is a label that orders the grid differently. Counted from the frame: {side_text}. Read "
    f"off the same frame, {separation_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩效应
#
# 柱状图混合了三种估计器。只追踪 Ridge 惩罚强度变化时的 IC，即可单独观察收缩效应：估计器、特征和折都保持不变，只有 `alpha` 变化。每个 alpha 都从配置声明的参数中读取，而非从配置名解析，因此曲线展示的是实际拟合所用的数值。每个标签绘制一条线，因为要回答的是无论预测对象是什么，惩罚强度的作用是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
# 每个标签使用一种颜色，且不使用琥珀色：峰值标记为琥珀色，若线条也使用该色，就会遮住自身圆环。循环使用较短的调色板会使两个标签颜色相同，图例也出现相同色块，因此这里选择报错。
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
# 本图用于判断标签差异还是惩罚强度起主导作用，因此直接测量而非只作描述：比较任一条线覆盖的最大纵向跨度，与两条线在共同惩罚值处的最小垂直间距。
    sweep_span = float(
        ridge.group_by("label")
        .agg(span=pl.col("ic_mean").max() - pl.col("ic_mean").min())
        .get_column("span")
        .max()
    )
    shared_alpha = (
        ridge.group_by("alpha")
        .agg(
            n_labels=pl.col("label").n_unique(),
            spread=pl.col("ic_mean").sort().diff().abs().min(),
        )
        .filter(pl.col("n_labels") > 1)
    )
    if not shared_alpha.height:
# 有一个 Ridge 标签只有一条线，因此没有线间距可测。计算间距得到 nan 后，代码落入 else 分支，并在只显示一条线的图上发布了示例文本“the closest two lines come within nan of each other”。
        dominance = (
            f"the one line drawn covers {sweep_span:.4f} across the sweep; a second label "
            "carrying Ridge at the same penalties is what this chart would compare it against"
        )
    else:
        gap = float(shared_alpha.get_column("spread").min())
        dominance = (
            f"the closest two lines come within {gap:.4f} of each other at any shared penalty, "
            f"wider than the {sweep_span:.4f} the most penalty-sensitive line covers over the "
            "whole sweep, so the label a line belongs to matters more than where on the line "
            "it sits"
            if gap > sweep_span
            else (
                f"the most penalty-sensitive line covers {sweep_span:.4f} across the sweep "
                f"while the closest two lines come within {gap:.4f} of each other, so the "
                "penalty moves a line by as much as the label separates them"
            )
        )
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label over ten orders of magnitude, each line's highest "
        "point ringed in amber, against a dashed zero line, and no two lines sharing a colour. "
        f"Measured from the frame: {dominance}.",
    )
else:
    print(
        "No declared label carries a Ridge configuration, so there is no penalty sweep to "
        "trace. Which estimators this section can show is decided by the per-label menus at "
        "config/training/{label}.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注什么
#
# **预测对象决定网格位于零线哪一侧，惩罚强度则不会**。`fwd_ret_risk_adj_5d` 的所有配置都在零以上，而 `fwd_ret_5d` 的配置没有一个在零以上；二者使用同一菜单、特征集和折时序。网格内没有任何因素造成这种分离：惩罚网格下方的替代文本比较最敏感线条移动的幅度与两条线曾达到的最近距离；惩罚强度跨越十个数量级，也无法反转某个标签整个网格的符号。这并不表示标签之间的差距大于每个标签内部的所有跨度：对照 `best_ic` 与 `worst_ic`，并在 `by_label` 中查看，领先标签自身网格的跨度比它与下一标签之间的距离更大。这里的主张只涉及零线哪一侧，不涉及幅度。跨标签排序的网格首行会把最容易预测的标签伪装成模型比较；因此下表按标签分组，而不跨标签排序。
#
# **这些特征预测的是离散程度，而非方向；标签直接检验了这一点**。这是期权价格本身的性质。隐含波动率表示市场预期收益分布有多宽；偏度表示分布有多不对称；期限结构表示这种状况如何随预测期变化；方差风险溢价表示市场要求为承担这种风险支付多少。它们都不是对分布*均值*的判断，而前向收益衡量的正是均值。风险调整收益会用宽度度量除以该均值，因此若特征集能很好地预测宽度，却不善于预测方向，它对风险调整标签的排序就应优于原始收益标签。带着这一预期阅读 `by_label` 表：它展示这种机制对哪个标签会领先所作的预测，也是拟合多个标签而非仅作装饰的理由。`05_evaluation` 在拟合任何模型前逐一筛选这些特征，也得到了相同结果。
#
# **本案例只有两个折，其中一个是 2020 年**。一半验证证据来自这样一年：所有股票的隐含波动率同步变动，且变动幅度超过样本其余年份的总和。横截面排序要判断哪只股票会跑赢哪只；当单一因子推动所有股票时，这个问题会更难。上方结果无法区分特征集较弱与验证窗口不具代表性；两个折也不足以作出这种区分。这一限制适用于每个面板，包括表现领先的面板。
#
# **这些结果不能排除什么**。它们没有说明这些特征能否预测股票的*波动率*；这才是这些特征实际描述的量，也是风险管理章节使用它们的目的。它们也没有说明交易期权而非标的股票的策略是否有效；这是 `sp500_options` 案例研究要回答的问题。线性模型只能表示这些列的加权和，因此无法表达“期限结构倒挂时偏度才重要”之类的关系，除非先构造相应特征列。
#
# **以上结果都不负责选择模型**。IC 衡量预测是否正确地为股票排序，而不衡量策略扣除成本和换手后能否赚钱。模型选择依据本 notebook 刚发布的模型群组在验证期回测的 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中完成。
#
# **已知局限**。这里的 IC 是日度秩相关的平均值，没有校正多日收益重叠产生的序列依赖，因此它是排序诊断，而非统计检验。网格只在特征和折固定时对惩罚强度作一维搜索。此外，到案例研究运行本 notebook 时，验证折中的每个数值都已被多次查看。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将检验梯度提升能否发现线性模型无法表示的结构。上文提到的交互效应正是这一问题的具体形式；应预先明确如何解释更好的结果：在特征数量如此多、且只有两个折的情况下，若树集成在零线上方而线性网格没有，可能是发现了真实交互，也可能是拟合了 2020 年窗口；区分二者是 [`13_model_analysis`](13_model_analysis.ipynb) 的任务。
