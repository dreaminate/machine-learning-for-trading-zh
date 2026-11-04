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
# <a id="option-analytics-conditioning-one-forecast-on-another"></a>
#
# # 期权分析：在一项预测的条件下解读另一项预测
#
# [`06_linear`](06_linear.ipynb) 已指出本案例与书中其他所有案例的区别。它的特征不是对每只股票过去表现的记录，而是期权市场愿意为未来结果的索取权支付的价格。隐含波动率、看跌与看涨期权之间的偏斜、期限结构的斜率、隐含方差与已实现方差的差距：每一项本身已经是一种由真金白银参与者作出的预测。
#
# 带惩罚的线性模型问的是，这些预测的加权和能否排列横截面。梯度提升问的是另一个问题；对于波动率曲面，这个问题更自然。树会在由另一个特征定义的区域内，按某个特征继续切分，因此可以表达“期限结构向上倾斜时这样解读偏斜，倒挂时则换一种解读”这样的条件语句；从业者实际解读曲面时正是如此。线性模型只有在事先将相关列相乘、构造交互项后，才能看到这种关系。
#
# 三个旋钮控制模型能走多远，本笔记本会同时改变三者：
#
# - **容量**由 `num_leaves` 设置：单棵树能多细地划分特征空间，也就决定它能同时表达多少此类条件。
# - **损失函数**决定什么算“预测错误”。平方误差让每项观测按其误差平方贡献损失；绝对误差与 Huber 则不是这种统一的平方惩罚。五日股票收益具有尾部，而这里的指标是秩相关，两者对拟合的要求并不相同。
# - **何时停止**由树的数量决定。提升模型在每次迭代都有一个有意义的状态，因此每项配置会沿自身训练过程在十个时点评分；**检查点属于配置的一部分，而非拟合细节。**三个回归标签各声明十五项配置，即每个标签 150 个候选；两个分类标签各声明五项配置，即每个标签 50 个候选。
#
# 这里只有两个折，其中一个在 2020 年验证。该期权分析数据集的可用历史较短，因此 `05_evaluation` 设置的滚动前推日程包含少量较宽的窗口。阅读表格时，应始终记住：数百个候选只在这样的两个窗口上接受评判。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 结合波动率曲面，具体说明树集成能够表达、而带惩罚的线性模型无法表达的关系。
# - 解释提升模型为何每个检查点产生一项结果，而线性模型总共只产生一项结果，以及这对候选计数意味着什么。
# - 阅读样本外信息系数随树数变化的学习曲线，判断表面上的峰值是真正转折，还是十次含噪读数中的最高值。
# - 说明损失函数的选择如何表达对标签尾部的看法，并联系基于排名的指标会奖励什么。
# - 判断在本身已是预测的特征上构建的模型，是否增加了额外信息。
#
# **书中参考**：第 12 章第 12.2 节（GBM 库）与第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索计数与运行记录）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 与 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折，且 [`06_linear`](06_linear.ipynb) 已拟合用于比较的线性模型总体。
#
# **写入内容**：在 `run_log/registry.db` 中以及 `run_log/training/` 和 `run_log/predictions/` 下，为每项配置写入一次训练运行，为每项配置的每个检查点写入一个完整的验证预测集，并归入命名总体。[`14_backtest`](14_backtest.ipynb) 读取该总体，再按验证回测 Sharpe 选择。**选择在那一步完成，不在此处完成。**

# %%
"""按滚动前推折拟合已声明的期权分析梯度提升模型群组。"""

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
    entry_point="07_gbm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签与模型
#
# 标签与线性模型笔记本相同；拟合相同的标签集合，才能比较两个模型总体：模型家族不同，预测目标不变。`fwd_ret_5d` 是股票在决策日后五个交易日的总收益；`fwd_ret_10d` 则覆盖十个交易日；`fwd_ret_risk_adj_5d` 用五日收益除以衡量其自身离散程度的量；两个 `fwd_dir_*` 标签分别是五日与十日收益的符号。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# `config/training/{label}.yaml` 的模型选项在 `gbm:` 下列出 15 项命名配置，每项都解析到 `case_studies/config/lgb/` 中的预设。该网格是两个轴的乘积：
#
# - **五种容量设置。** `default` 使用该库自身的叶子数量，其余固定为 7、15、31 和 63。叶子数量直接控制单棵树划分特征空间的精细程度。在这里，它决定模型能否表达曲面上的条件关系——期限结构向上倾斜时这样解读偏斜，否则换一种解读。这是期权衍生信号的自然形式，线性模型则必须先有交互列才能表达。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 在残差较小时表现为平方误差，超过根据每个折自身标签离散程度推导的阈值后，表现为绝对误差。
#
# 所有配置使用相同的提升迭代次数和学习率，因此该网格隔离的是容量与损失函数，而不会将它们与训练长度混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 与 `CONFIG_NAMES` 都会缩小拟合范围，而缩小范围的运行声明的成员集合与规范总体不同。总体一经写入便不可变，因此这种运行必须以自己的名称发布；否则，在新工作区中会把不完整快照登记在规范名称下，而完整总体已经存在时，注册表会拒绝写入。将加载的行与完整声明目录比较，可以发现这两类范围缩减，并在此处说明，而非等到几个单元格后才报出关于哈希的消息。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 解析过程会读取标签与特征文件、计算折边界、确定每次拟合必须预测的确切数据行，并将所有依赖数据的参数转换为实际使用的数值。Huber 阈值就是其中之一：它是训练标签标准差的某个比例，因此每折的数值都不同，并根据该折自身数据解析。
#
# 这里没有拟合任何模型，因此可以先检查计划。需要检查四点：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致。** 不一致的行对应在不同样本上测量的配置。
# - **各处 `folds` 相同**，且等于滚动前推拆分次数。
# - **`validation_start` 与 `validation_end` 覆盖开发样本**，看不到任何留出的尾部。
# - **`checkpoints` 是本计划与线性模型计划的区别。** 它表示每项配置会发布多少个训练状态的预测。将它乘以计划表的行数，就得到本笔记本将创建的候选模型数量。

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
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型总体
#
# `run_model_population` 拟合每个已解析请求。对于一个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出该折训练窗口内的数据行；
# 2. 将设计矩阵转换为 LightGBM 所使用的精度，并保留缺失值——树会把缺失值送入专门分支，因此若在此插补中位数，就会给模型一个无人观测到的数值；
# 3. 拟合声明的提升迭代次数；
# 4. 在每个检查点预测该折验证行，只使用截至该次迭代已经构建的树。
#
# 第 4 步使一次拟合产生多项结果。各折预测按检查点拼接，形成覆盖整个验证期的序列；每条序列都成为独立登记、拥有自身身份的预测集。
#
# 折准备工作——切分窗口、清理数据行——取决于数据，而非模型，因此同一标签的不同配置不需要不同的准备结果。准备发生在何时取决于运行路径；对于梯度提升，**解析时就会准备各折**：`resolve_model_request` 调用 `prepare_gbm_folds_from_mds`，将准备好的集合交给拟合步骤，后者只读取它。因此，上方单元格为展示计划而在调用前解析所有请求，会为每项配置分别准备折集合，并同时保留全部集合。另一条路径只准备一套折，让整个网格使用它，并一次只保留一个折；它位于 `case_studies/utils/gbm.py` 的批量路径中，改为向 `run_model_population` 传入未解析请求即可进入。选择哪条路径取决于面板大小；在这个面板上，检查计划的价值超过其内存开销。
#
# **该调用发布的是一个总体**：在首次拟合之前写下的、命名且不可变的预期预测集列表。之后每个成员都必须存在且完整，下游比较才有明确依据。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-gbm-validation-v1"
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

print(f"{len(execution.runs)} configurations fitted")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不作改动地再次运行本 notebook，只需花费读取数据的时间。每项身份都会从输入重新推导；注册表中已有匹配行时，运行器会返回已存结果，而不会重新拟合。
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
#     study, "gbm", labels=["fwd_ret_5d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 只拟合菜单已声明配置的一个子集。若要拟合新配置，应在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并将 `leaves_127_huber` 列在相应标签菜单的 `gbm:` 下。编辑已有预设会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不会替换旧结果。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余事项。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每个配置、标签和检查点对应一行。`ic_mean` 是**信息系数**：在每个验证日期，分别按模型预测值和股票随后实现的收益排序，计算两个排序之间的相关性，再对验证期内的日度相关性求平均。
#
# 表格先按标签、再按 IC 排序；每个标签组的首行正是本 notebook 要说明的陷阱。一个标签的领先行，是该标签整个网格中各配置在十个检查点上的最大值。若将它视为一次实验的结果，就会把停止点的贡献归因于模型；下方会先衡量该贡献有多大，再对排名作出结论。
#
# **下方每个计数和汇总值都以 `(label, config_name)` 为键，而非只用配置名**。名称只在单个标签的菜单内唯一，在不同菜单间并不唯一：此处三个回归标签都声明了 `leaves_15_mae`。若仅按名称分组，就会将同一配置在多个标签中的结果求平均，并把它们的学习曲线拼接成一条线，从一个标签的最后检查点连到下一个标签的第一个检查点。
#
# 覆盖率以各标签自身可评分验证日期的最大数为基准。不同标签可用日期数原本就不相同——十日预测窗口比五日窗口更早结束——因此采用统一最大值会因与模型无关的原因，将整个标签误判为不完整。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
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
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 拟合主标签时会将其排在最前。子集运行若不包含它，则按实际拟合的某个标签排列面板，而非按不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
pairs = catalog.select("label", "config_name").unique().height
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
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
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 网格在每个标签上的表现
#
# 下方表格展示本 notebook 要进行的比较；只有在一次运行中拟合所有已声明标签，才能形成该表。所有标签使用相同特征和相同折。三个回归标签共享一个含 15 个配置的菜单，因此前三行之间只改变了预测对象。两个 `fwd_dir_*` 标签各自声明了五个配置，因为平方误差目标无法处理二元结果；应将这两行彼此比较，并与各自的回归兄弟标签比较，而非视作同一网格中的另外两个成员。`configurations` 和 `candidates` 列用于区分它们。
#
# 每行都有定义的 `ic_mean`，因此所有标签可以置于同一坐标轴。`auc_mean_daily` 也可能有值，`direction_label` 则说明它针对哪个标签评分：分类行针对自身标签评分，该列为空；回归行没有自身类别，因此以预测收益为排序信号，对照已声明的方向兄弟标签——`fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。这样回归行与其兄弟分类行就能通过同一个数值比较。`fwd_ret_risk_adj_5d` 没有声明兄弟标签，因此不计算 AUC；此处空值表示未计算，而非零。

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
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条线都在对应标签面板中追踪一个配置随树数量增加而变化的样本外 IC。这正是设置检查点维度要绘制的图，它能区分单个训练结束时的数值无法区分的两种情况。
#
# 曲线先升后降表示存在内部最优点：模型先持续学习，随后开始拟合训练窗口，代价是验证折表现下降。曲线若在零附近无趋势地波动，则说明模型本来就没有可学习的信号；其最高点只是噪声恰巧达到峰值的位置。两种情况都能产生看似不错的最大值，因此必须加以区分。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取损失函数。

    遇到无法识别的名称就报错，而不套用默认值，正是此处要保证的行为。分类标签声明的是 `*_binary` 配置；若默认使用 `mse`，它们就会以平方误差的颜色绘制，而图例又声称颜色代表损失函数。
    """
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
                    # 每种损失函数只保留一个图例项，而非每个配置一个：颜色代表要表达的含义，55 条带名称的曲线会让它淹没。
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
    height=260 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 哪些面板位于零线上方是数据框中的事实，因此替代文本会读取该信息。把整张图描述为都在零线下，曾适用于本 notebook 过去拟合的单个标签。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['candidates']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber, slate for the binary objective the classification labels declare. "
    "One panel per label, sharing the iteration axis, each with a dashed zero line. Counted from "
    f"the frame: {side_text}. Within any one panel the lines wander up and down rather than "
    "rising to a common peak and falling away.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 损失函数是否造成了这些差异
#
# 曲线按目标函数着色，因为这一维有相应的作用机制。若重尾确实影响平方误差拟合，三个回归标签的颜色就应彼此分开；随着树数量增加，分离也应更明显，因为每棵新树都拟合此前树留下的残差。
#
# 下图通过取每个配置的最终状态，去掉检查点这一维度，使所有配置都在相同训练量下比较。这种比较不需要事后选择。各面板中的配置顺序保持一致，依据是它们在主标签上的排名；因此，某个面板若不呈递减顺序，就说明该标签对网格的排序不同。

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

# `shared_yaxes` 会在列间共享坐标轴；只有一列时它不起作用，每个面板都会各自缩放以填满空间。将每行坐标轴与第一行对齐，才能让所有标签共用一个纵轴尺度，这正是纵向堆叠的目的。
fig_obj = make_subplots(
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
    # 分类标签声明了自己的配置；保留这些配置并将其追加在共享排序之后，而不是从图中丢弃。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_obj.add_trace(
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
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_obj.update_yaxes(matches="y", row=row, col=1)
fig_obj.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_obj.update_layout(
    title="The label sets which side of zero the grid sits on, not the loss function",
    height=260 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
# `side_text` 统计所有检查点；此图只展示一个检查点，因此应使用该检查点自身的数量，而非借用更大集合的统计数。
final_side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in (
        final.group_by("label")
        .agg(
            configurations=pl.len(),
            n_positive=(pl.col("ic_mean") > 0).sum(),
        )
        .sort("label")
        .iter_rows(named=True)
    )
)
show_plotly_with_alt(
    fig_obj,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per label on one shared vertical scale, bars coloured by loss function and held in "
    "the primary label's ranking order in every panel. Within a panel the colours are "
    "interleaved across the ranking rather than grouped, so the loss function does not order the "
    f"grid. Counted at this checkpoint: {final_side_text}. Each panel carries a dashed zero "
    "line.",
)

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会使一个配置变化多大
#
# 每个标签和配置对应一个数值：该配置在自身十个检查点上的 IC 变化范围。这个量决定选择停止点是否值得谨慎决策，还是只是在依据噪声选择。若一个配置在自身训练过程中 IC 的变化幅度，大于不同配置之间的差异，那么决定排名的是检查点而非模型。两个量都在单个标签内计算，因为拿单次运行内的变化范围与跨标签的离散度比较，是在比较不同的量。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
checkpoint_vs_grid = (
    spread.group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        final.group_by("label").agg(
            across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min()
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range") > pl.col("across_configurations")
    )
    .sort("label")
)
print(f"compared at {final_iteration} boosting iterations")
checkpoint_vs_grid

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注什么
#
# **阅读排名前先查看 `checkpoint_dominates`**。若单次运行内 IC 变化范围的中位数大于整个网格中配置之间的离散度，那么该标签下排名领先的配置之所以领先，是因为恰好在训练过程的某一时点测量，而非模型本身更好。该排名仍是注册候选项的真实顺序——`14_backtest` 会对所有候选项进行选择——但它不能证明某个配置优于另一个。
#
# **标签决定网格中有多少候选结果超过零；网格自身并不决定这一点**。对照 `n_positive` 与 `candidates`，并查看 `by_label` 表：三个回归标签共享菜单、特征集和折时序，但候选项中超过零的比例不同。变化的是要求排序的目标。这并不表示标签之间的差距大于整个网格内部跨度：对照 `best_ic` 与 `worst_ic`，可见某一回归标签自身候选集的跨度，大于五个标签中领先候选项之间的跨度。两种读法来自同一表，却说明不同内容——网格体现幅度，标签体现符号。线性模型 notebook 也得出相同结论，这一点很重要：表示能力差异很大的两个模型家族都认同这些特征能够排序哪个目标，这说明结果指向目标，而非任一模型。
#
# **这些特征预测的是离散程度，而非方向；标签集合会直接检验这一点**。这是期权价格本身的属性。隐含波动率表示市场预期收益分布有多宽；偏度表示分布有多不对称；期限结构表示这种宽度如何随预测期变化；方差风险溢价表示市场为承担该风险要求多少补偿。它们都不判断分布的*均值*，而前向收益衡量的正是均值。风险调整收益将该均值除以宽度度量，因此若特征集能很好地预测宽度、却不擅长预测方向，它对风险调整标签的排序就应优于原始收益标签。`by_label` 数据框展示这一预测是否得到证据支持。
#
# **损失函数并未区分这些结果，这一点值得明确说明**。在标签重尾的案例研究中，三个回归目标会稳定地依次排序——Huber、绝对误差、平方误差——因为平方误差会将拟合能力用于秩指标并不奖励的极端值。此处颜色交错，这正体现了对照检验的意义：这些标签是日频股票收益，与卖出跨式组合或永续合约相比，尾部较轻；尾部较轻时，目标函数的选择就不再重要。若读者从本书其他 notebook 得出“始终优先选择 Huber”，应将本例视为该规则的适用边界。
#
# **本样本只有两个折，其中一个是 2020 年**。上方每个数值都取自短历史数据集的两个验证窗口的平均值，其中一个窗口覆盖的一年里，期权曲面的表现不同于样本中的其他年份。这样的结果足以说明效应不大，却不足以刻画其具体形态；无论哪个标签领先，这一点都适用。
#
# **以上结果都不负责选择模型**。IC 衡量预测是否正确地为股票排序，而不衡量策略扣除成本和换手后能否赚钱。模型选择依据刚发布的模型群组在验证期回测的 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中完成；检查点也是选择内容的一部分。
#
# **已知局限**。本案例只有两个折。IC 是日度秩相关的平均值，没有校正多日收益重叠所产生的序列依赖，因此它是排序诊断，而非统计检验。网格在学习率固定时改变模型容量和损失函数。此外，案例研究运行到本 notebook 时，验证折中的每个数值都已被多次查看。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将在相同行上拟合神经网络；[`11_latent_factors`](11_latent_factors.ipynb) 则考察期权曲面是否具有监督模型无法恰当处理的结构。既然两个监督学习模型家族已经对哪些标签可被排序达成一致，潜因子路线就更值得关注。
