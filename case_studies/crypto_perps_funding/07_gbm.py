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
# <a id="crypto-perpetuals-400-candidate-models-from-two-validation-years"></a>
#
# # 加密货币永续合约：两个验证年份、400 个候选模型
#
# [`06_linear`](06_linear.ipynb) 展示了惩罚项如何作用于一组特征：这些特征用多种方式测量同一个经济量——永续合约相对现货的溢价。L1 路径最终只剩一列，排序也不再变化。梯度提升模型面对同一组特征时约束不同：树不会给列分配权重，而是基于列进行分裂；对近似重复的特征块，它可以依次选择不同的溢价度量继续分裂。这样会非常详细地拟合训练窗口，却不会增加任何信息。
#
# 三个参数决定模型可以走多远，本 notebook 会同时改变它们：
#
# - **模型容量**，由 `num_leaves` 设置：单棵树可以将特征空间划分为多少区域。
# - **损失函数**，决定如何衡量“预测错误”。平方误差按误差的平方加权；绝对误差和 Huber 不这样做。八小时加密货币收益的厚尾特征，使这成为真正需要选择的问题，而非形式上的差异。
# - **何时停止训练**，由树的数量决定。提升模型在每次迭代后都有可评估状态，因此本 notebook 会在每个配置的训练过程中选取十个检查点进行评分。
#
# **理解这些数量关系，是仔细阅读本 notebook 的原因。**四个已声明标签中，两个收益标签各有 15 个配置，两个方向标签各有 5 个，共 40 个配置；每个配置有 10 个检查点，因此产生 400 个候选模型。本案例研究在九个案例中可用历史最短：`05_evaluation` 根据现有流动性较高的资金费率数据，确定了两个滚动前推折，因此这 400 个结果都基于市场结构在期间发生变化的两个验证年份。搜索候选越多，最佳成员越可能因为与数据本身无关的原因显得更好；而本例的候选数量很多，每个候选能依据的证据却很少。
#
# 所有比较都在同一标签内部进行。一个候选模型由（标签、配置、检查点）三元组确定；下文不会把收益模型和方向模型当成争夺同一位置的候选进行排名，而是比较各自网格中的配置表现。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 阅读已声明的梯度提升网格，并说明每个配置改变了什么。
# - 解释为什么提升模型每个检查点都会产生一个结果，而线性模型通常每个配置只产生一个结果，以及这对候选数量的统计意味着什么。
# - 阅读样本外信息系数随树数量变化的学习曲线，并判断表面上的峰值是真正的转折点，还是十个噪声读数中的最高值。
# - 说明损失函数的选择如何体现对标签尾部的假设，并将其与秩类指标奖励的行为联系起来。
# - 根据结果背后的候选数量和验证数据量评估结果，而非只看它在表格中的排名。
#
# **书中参考**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索计数与运行日志）介绍本 notebook 写入的运行日志；第 6.8 节讨论该网格涉及的多重检验问题。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`06_linear`](06_linear.ipynb) 已拟合本 notebook 要与之比较的线性模型集合。
#
# **写入内容**：每个配置写入一次训练运行；每个配置和检查点各写入一套完整验证预测，保存到 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并归入命名模型集合。
# [`13_backtest`](13_backtest.ipynb) 会读取该模型集合，并依据验证回测 Sharpe 进行选择。**选择在该步骤进行，而非此处。**

# %%
"""在滚动前推折上拟合已声明的加密永续合约梯度提升模型总体。"""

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
# 该参数曾指定要替代的已发布 `crypto_perps_funding-gbm-validation-v1` 模型集合代次。`OfficialPopulation.create` 会将 `supersedes` 纳入快照哈希，因此传入 None 会计算出不同于登记记录的哈希并被拒绝——这使本 notebook 无法对着自己的登记表重跑。该值在 2026-08-22 运行时传入，却没有写入源文件，因此提交后的代码无法复现已发布的模型集合。经核对 `official_populations`：当前代次为 `178c8b6cef03`，它替代 `32770bf22544`。重跑时会重新计算得到 `178c8b6cef03`，与现有记录匹配，并返回已存在的模型集合，而不重新拟合。
# 此处留空，并保持为空。登记表已为 stage-04 留出集重建而重置，因此下方每个名称都从第一代开始发布，没有需要替代的对象。只有当重跑改变了某个现有名称对应的成员集合时，才需要声明替代关系：拒绝信息会打印名称和哈希，并通过共享解析器处理，而不是直接将其作为输入，因为读者的干净克隆中没有可替代的既有代次。
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 标签与模型
#
# 标签与线性模型 notebook 相同，目的也相同：在相同目标、相同交叉验证折和相同特征上比较两个模型系列，使结果差异只来自模型系列本身。此处一次拟合全部四个标签，而非每次拟合一个，也会延续并检验线性模型 notebook 的发现：使用相同输入时，八小时收益的方向比其幅度更容易排序。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每种标签的菜单 `config/training/{label}.yaml` 都会在 `gbm:` 下列出配置名称，并由此解析到 `case_studies/config/lgb/` 中的预设文件。两个收益标签各声明 15 个配置，由两个维度组合而成；方向标签菜单较短，因为收益网格中的部分配置没有对应的分类器。
#
# - **五种模型容量配置。**`default` 使用库默认叶节点数；其他配置固定为 7、15、31 和 63。叶节点数直接控制单棵树可将特征空间划分得多细。在这组高度冗余的特征上，该参数有特殊影响：由于存在许多近似重复的溢价特征，更深的树可以不断针对不同溢价度量继续分裂，更细致地描述训练窗口，却不增加任何信息。
# - **三种优化目标。**`mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 在残差较小时类似平方误差，超过根据各折标签离散程度计算的阈值后则类似绝对误差。
#
# 所有配置都使用相同学习率和相同提升迭代次数，因此该网格只考察模型容量和损失函数，不会与训练长度混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行所声明成员与规范模型集合不同。模型集合一经写入就不可变，所以此类运行必须使用自己的名称发布：否则在新工作区中会以规范名称登记不完整快照；若完整模型集合已经存在，登记表则会拒绝写入。将已加载的行与完整声明目录比较，可以发现任一参数造成的缩减，并在此处直接报告，而非等到数个单元之后才通过哈希错误发现。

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
# ## 2. 将模型声明绑定到数据
#
# 解析过程会读取标签和特征文件、计算交叉验证折边界、确定每次拟合必须预测的精确行集合，并将依赖数据的参数转换为实际数值。Huber 阈值就是这类参数：它是训练标签标准差的一定比例，因此每折的数值不同，须根据该折自身数据解析。
#
# 此处不会拟合模型，因此可以先检查计划。需要检查四项内容：
#
# - **所有行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 必须一致。**若某行不同，就说明该配置使用的样本不同于其他配置。
# - **所有行的 `folds` 必须一致**，且等于滚动前推切分数量。
# - **`validation_start` 和 `validation_end` 必须界定开发样本**，不能包含留出期尾部。
# - **`checkpoints` 是此计划与线性模型计划的不同之处。**它表示每个配置会在哪些训练状态发布预测。将其乘以配置数，可得本 notebook 即将创建的候选模型总数。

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
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合所有已解析的请求。对每个请求，它会遍历各折并依次执行：
#
# 1. 取出该折训练窗口内的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会通过专门分支处理缺失值；若在此用中位数插补，就会向模型提供没人观测到的数值；
# 3. 按声明的提升迭代次数拟合模型；
# 4. 在每个检查点使用截至该次迭代生成的树预测该折验证行。
#
# 第 4 步使一次拟合能够产生多个结果。各折预测按检查点拼接成覆盖整个验证期的序列，每条序列都会以独立标识登记为一个预测集。
#
# 向运行器提交配置网格有两种方式，本 notebook 使用第一种。**先解析每个请求再提交**会固定该配置的交叉验证折，因此运行器逐个执行请求，每个请求各自准备其折。另一种方式是**提交尚未解析的请求**，由该模型系列的批量运行器将折放在外层、配置放在内层，整个网格只准备一次每折数据。
#
# 先解析请求，才能确保上方计划表描述的是实际运行，而非计划意图：其中打印的 `feature_count`、`eligible_rows` 和折边界，就是拟合将使用的值，可以在任何拟合开始前检查。批处理路径依据占位折制定计划，无法显示这些信息；它的优势是每折只准备一次，而非每个配置都准备一次。当单份已准备的折数据很大、重复持有成为资源限制时，这很有价值；但在只有 19 个永续合约的面板上并非如此。
#
# **该调用发布的是一个模型集合**：一份带名称、不可变的预测集清单，在首次拟合前就写入。之后清单中的每个成员都必须存在且完整，这样下游比较才有明确定义。
#
# **一个模型集合覆盖所有标签**，因为一次运行会拟合全部标签。模型集合一经写入就不可变；若 notebook 每次只拟合一个标签却共用一个名称，首次运行会发布第一个标签，第二次就会被拒绝。将所有标签一起拟合，才能让一个名称代表完整的声明集合。

# %%
population_name = POPULATION_NAME or "crypto_perps_funding-gbm-validation-v1"
# 此处解析该声明，而非直接提交。该值属于已提交源码，必须同时适用于 notebook 无法区分的三种情况：读者的干净克隆中，`run_log/` 被 Git 忽略，`create` 会拒绝第一代模型集合声称要替代已有快照；本作者重跑时，当前代次由该声明产生，若提供其哈希便会重新计算并匹配；重新拟合时，声明则指定当前最新代次。`supersedes_for_run` 会处理这三种情况，并同时判断执行档位——预览运行会随工作区一起丢弃，没有可延续的沿革。
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

print(f"{len(execution.runs)} configurations fitted")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不修改内容重跑本 notebook，只需花费读取数据的时间。每个运行标识都会根据输入重新推导；若登记表已有匹配行，运行器就会返回已存结果，而不会再次拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。若要添加运行，请在某个工作区中打开研究；工作区有自己的登记表和产物，但会读取同样的标签和特征：
#
# ```python
# study = open_study("crypto_perps_funding", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_8h"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 会从菜单声明的配置中选择子集进行拟合。若要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在相应标签菜单的 `gbm:` 下列出 `leaves_127_huber`。修改已有预设会改变该配置的标识，因此新结果会作为新行登记在旧结果旁边，而非替换旧结果。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余细节。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置和检查点各占一行。`ic_mean` 是**信息系数**：在每个验证时间戳上，先按模型预测为合约排序，再按其随后实现的收益排序，计算两组排序的相关性，并对验证期内的相关性取平均。
#
# `auc_mean_daily` 像分类器一样读取相同预测值。在每个验证时间戳上，枚举收益为正和为负的合约对，统计模型正确排序的比例，再对整个验证期取平均；随机猜测的结果为 0.5。该值先在每个时间戳内计算再取平均，与 `ic_mean` 的结构一致，因此二者回答相同问题。
#
# `auc_n_days` 小于 `ic_n_days`，差异来自指标定义而非数据问题。AUC 配对需要一个收益为正、另一个为负的合约；若整个横截面同步变动，该时间戳就无法计算 AUC，但仍可计算秩相关。本例中，这会排除 2,189 个时间戳中的 540 个。`full_coverage` 仅根据 `ic_n_days` 判断。
#
# 两种指标结合起来可以回答单独一种无法回答的问题。有些模型拟合下一个收益的幅度，有些拟合其符号：`fwd_dir_8h` 是与 `fwd_ret_8h` 相同预测期收益的方向标签，`fwd_dir_8h_3c` 则将其分为三类。本次运行拟合了全部四种标签，因此两种目标形式可在相同交叉验证折和特征下比较。哪种形式适合数据，不能靠争论决定——平方误差拟合会将容量用于预测最大收益，而加密货币资金费率收益具有厚尾——因此每个模型都同时记录两种评分，便于直接比较。`06_linear` 已进行该比较，发现方向标签更容易排序；下方将针对本模型系列再次比较。
#
# 表格先按标签、再按 IC 排序，每个标签区块的首行就是本 notebook 要说明的陷阱：该标签的领先行是“配置数 × 10 个检查点”次比较中的最大值。若把它当作一次实验的结果，就会把停止时点的影响归功于模型；下方会先衡量这种影响，再解读排名。
#
# 覆盖率应与每个标签自身可评分时间戳的最大数量比较，因为各标签提供的数量不同：24 小时标签的前向窗口会比八小时标签更早耗尽。若使用一个全局最大值，会因与模型无关的原因将整个标签标记为不完整。方向标签不受影响——其 IC 对连续收益计算，而非对二值编码计算，因此 `ic_n_days` 与 `fwd_ret_8h` 相同。方向恒定的时间戳影响的是 AUC 覆盖率，上文已说明。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "auc_n_days",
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
# 若主标签参与拟合，它就排在前面。若子集运行未包含主标签，则按实际拟合的标签排列面板，而非按不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 统计（label, config_name）组合，而非只统计 config_name：两个收益标签各自都声明了 15 个回归配置名称，若只计名称，打印出的数量关系就不成立。
print(
    f"{catalog.height} candidate models: "
    f"{catalog.select('label', 'config_name').n_unique()} label-configuration pairs"
)
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "auc_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条线跟踪一个配置随着树数量增加而变化的样本外 IC。这正是设置检查点维度要生成的图，它能区分仅凭训练结束时一个数值无法区分的两种情况。
#
# 曲线先升后降，说明内部存在最优点：模型先持续学习，随后开始过度拟合训练窗口，损害验证折表现。曲线若在零附近无趋势地波动，说明模型从一开始就没有学到关系，其最高点只是噪声峰值。两种情况需要区分，因为它们都可能产生看起来不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
    "multiclass": COLORS["recede"],
}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取优化目标。

    收益标签菜单包含三种回归损失，方向标签菜单包含两种分类目标。遇到无法识别的后缀时有意报错而非采用默认值：默认值可能将分类器误标为平方误差，使图表错误地声称拟合了实际上从未使用的损失函数。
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
legend_shown: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name)
        objective = objective_of(config_name)
        # 每种目标函数在图例中只显示一次，而非每个配置各显示一次：若在四个面板中重复列出配置名称，图例会比图表还高；图例只需说明颜色代表什么。
        first_of_objective = objective not in legend_shown
        legend_shown.add(objective)
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines",
                name=objective,
                legendgroup=objective,
                showlegend=first_of_objective,
                line=dict(color=objectives[objective], width=1.5),
                opacity=0.75,
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by objective and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Objective", font=dict(size=10)),
)
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts of mean validation information coefficient against boosting iteration, "
    "one panel per label, with one line per configuration coloured by objective: blue for squared "
    "error, amber for absolute error, copper for Huber on the return labels, and a single colour "
    "for each direction label, whose menu declares one objective. Each panel carries a dashed zero "
    "line and almost every line in every panel stays above it, one squared-error line dipping "
    "just below at the later checkpoints. In the two return panels the copper Huber lines sit at "
    "the top of the band and the blue squared-error lines at the bottom, separated from the first "
    "checkpoints onwards. Across all four panels most lines reach their highest point early and "
    "drift sideways or down after it.",
)

# %% [markdown]
# 曲线是否存在趋势、趋势朝哪个方向，不应靠观察一页重叠曲线来判断。下方数据框会直接测量：每个配置最后一个检查点与第一个检查点的 IC 差值，以及最佳检查点是否位于路径内部而非两端。内部峰值数量会直接报告，而非从曲线形状推断——同一配置的十个读数来自树数量逐步增加的同一个模型，即使完全没有趋势，路径最大值也常堆积在两端。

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
        median_peak_checkpoint=pl.col("peak_checkpoint").median(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 区分效果是否来自损失函数
#
# 曲线按优化目标着色，因为这是背后有明确机制的比较维度。若厚尾影响了平方误差拟合结果，三种颜色的曲线就应分开；随着树数量增加，差距还应扩大，因为每棵新树都拟合前面模型留下的残差。
#
# 下图对每个配置只取最终状态，移除检查点维度，因此所有配置都在相同训练量下比较。这种比较无需事后选择检查点。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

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
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[objectives[value] for value in panel.get_column("objective")],
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_obj.update_layout(
    title="Validation IC at the final iteration, by objective and label",
    height=300 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, one panel per label, coloured by objective. Every bar in every panel is above the "
    f"dashed zero line. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}; the return labels and the direction labels declare disjoint "
    "menus, so each panel fills its own part of the axis and leaves the rest empty. In the two "
    "return panels the colours group rather than interleave, with copper Huber bars at the left "
    "of the ranking, amber absolute-error bars in the middle and blue squared-error bars at the "
    "right. The two direction panels declare one objective each, so they are single-coloured and "
    "their bar order is the capacity ordering.",
)

# %% [markdown]
# 图中的颜色表达了结论，下面用数值明确说明：对每个标签，列出最终迭代时各目标函数的平均和最佳 IC，以及其配置中有多少个最终高于零。厚尾标签下的排序是 Huber 最高、绝对误差其次、平方误差最低。

# %% tags=["results"]
objective_summary = (
    final.group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        mean_ic=pl.col("ic_mean").mean(),
        best_ic=pl.col("ic_mean").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort(["label", "mean_ic"], descending=[False, True])
)
objective_summary

# %% [markdown]
# <a id="what-each-label-reached-and-what-its-tails-look-like"></a>
#
# ### 各标签的结果及其尾部特征
#
# 下方各节会读取两个数据框。第一个汇总每个标签在最终迭代时达到的最高和最低结果，用于检验线性模型 notebook 关于收益幅度与方向差异的发现是否也适用于另一类模型。
#
# 第二个数据框描述每个标签的尾部权重，因为损失函数影响秩指标的常见解释与尾部有关：平方误差按残差平方加权，因此一个极端观测对拟合的影响可能超过许多普通观测，而秩指标不会奖励模型追逐极端值。超额峰度可直接测量这一点：正态分布的超额峰度为零，数值越大表示越多方差来自少数大幅变动。应先查看该数据，再使用这一解释，而非先入为主。
#
# 每个标签的数据行都按其自身的 `validation_end` 截断，即拟合时所依据的开发期边界。磁盘上的产物延伸到数据末尾；若使用全部数据进行测量，就会把部分基于留出集结果计算的统计量带入验证阶段的 notebook。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% tags=["results"]
development_end = dict(plan.group_by("label").agg(pl.col("validation_end").max()).iter_rows())
    # 仅处理连续标签。`fwd_dir_8h` 有两个取值，`fwd_dir_8h_3c` 有三个；无论数据如何变化，二点分布的峰度都为 -2。若为这两个标签报告峰度，数据框中的数值描述的会是编码方式，而非市场。
continuous_labels = [
    label for label in panel_labels if study.labels.get(label).definition.task_type == "regression"
]
tails = pl.DataFrame(
    [
        {
            "label": label,
            "development_end": development_end[label],
            "rows": measured.height,
            "excess_kurtosis": measured.get_column(label).kurtosis(),
        }
        for label in continuous_labels
        for measured in [
            pl.read_parquet(study.labels.get(label).path)
            .filter(pl.col("timestamp") <= development_end[label])
            .drop_nulls(label)
        ]
    ]
)
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会让配置结果变化多少
#
# 每个配置和标签各计算一个数值：其 IC 在自身 10 个检查点间的变化范围。这一数值可判断停止时点是否值得谨慎选择，还是主要由噪声决定。如果某个配置在自身训练过程中 IC 的变化幅度大于不同配置之间的差异，那么起决定作用的就是检查点，而非模型配置。
#
# 下方数据框将其归纳为每个标签的一项比较：固定训练长度下不同配置之间的差异，与中位配置在自身检查点间的变化相比有多大。比值接近 1 表示两种选择的影响相当。之后列出每个标签变化范围最大的五个配置。

# %%
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
comparison = (
    final.group_by("label")
    .agg(across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min())
    .join(
        spread.group_by("label").agg(within_one_configuration=pl.col("checkpoint_range").median()),
        on="label",
    )
    .with_columns(ratio=pl.col("across_configurations") / pl.col("within_one_configuration"))
    .sort("label")
)
comparison

# %% tags=["results"]
spread.group_by("label", maintain_order=True).head(5)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **线性模型 notebook 发现的收益幅度与方向之间的差距，是模型系列的特性，而非标签本身的属性。**`06_linear` 在 `fwd_ret_8h` 的方向标签上取得的 IC 比直接预测收益高一个数量级，并据此认为方向更易排序。查看此处 `horizons` 数据框中的 `best_ic`：收益标签和方向标签处于相同范围，且每个标签下所有配置的评分都高于零。一旦模型可以利用一个特征对另一个特征作条件判断，两种目标形式就会得到相近结果。线性网格测量的是线性模型在这组特征上排序收益幅度的能力不足，而非该预测期是否可预测。只有两个 notebook 都一次拟合全部四个标签，才能作此修正；若每次运行只处理一个标签，比较的两部分就会分散在不同运行中，无法直接对照。
#
# **收益标签的表现主要由损失函数决定，而且各损失函数的结果几乎完全分开。**在两个收益标签上，`objective_summary` 都显示 Huber 最高、绝对误差其次、平方误差最低；曲线也按目标函数分组，而非交错。与部分其他案例研究不同，此处的尾部数据支持这一常见解释：`fwd_ret_8h` 的超额峰度约为 25，`fwd_ret_24h` 更高。因此，平方误差——按观测误差平方加权——主要由最大幅度的变动决定拟合结果。信息系数是秩相关，只关心顺序而非幅度，因此把极端值预测准确不会改善它。**目标函数体现了哪些误差更重要，而平方误差强调的误差并非该指标所奖励的。**方向标签菜单各自只声明一种目标函数，只改变模型容量，因此其面板用于单独比较叶节点数，不能说明损失函数的影响。
#
# **大多数配置很早就达到峰值，随后逐渐下降。**`trees_effect` 显示，中位峰值检查点位于 500 次迭代中的第 100 或第 150 次；所有标签下，中位配置在训练结束时都低于起点。面对一组以多种方式测量同一数量的特征，这并不意外：可挖掘的独立结构不多，后续树会继续在已使用列的近似副本上分裂。实践上，这说明当前预设的迭代次数对这些数据偏多，缩短训练计划损失可能很小。数据框会报告内部峰值数量，但不将其作为证据解读——同一配置的十个检查点来自逐步增加树数量的同一个模型；若没有本 notebook 未计算的基准，路径最大值的位置本身说明不了多少。
#
# **检查点对结果的影响约为模型配置选择影响的三分之一至三分之二。**比较数据框将固定训练长度下配置间的差异，与中位配置自身十个检查点间的变化范围进行对照；各标签的比值都在个位数范围内。因此，停止时点的影响小于模型选择，但并非可以忽略；表格首行仍是“配置数 × 10 个检查点”中的最大值。固定迭代次数的图不需要事后选择任何结果，是更公平的比较方式。
#
# **请记住，验证折只有两个。**上述结论都基于市场结构在期间发生变化的两个验证年份，而产生这些结果的搜索包含 400 个候选模型。这种“候选多、数据少”的组合，正是最佳候选容易因为数据无关的原因显得可信的情况。此处并非在短样本上精确测得微小效应，而是在短样本上观察到中等效应；诚实的总结应着重方向，而非幅度。跨模型系列的搜索计数由 [`12_model_analysis`](12_model_analysis.ipynb) 处理。
#
# **在每个标签上，梯度提升都比惩罚项网格发现了更多结构。**线性模型 notebook 的收益网格评分接近零，其 L1 路径最终只剩一个波动率列。此处所有配置在训练结束时均为正；在收益标签上，最弱配置也高于线性模型系列达到的任何结果。树可以根据一个特征对另一个特征作条件判断；对这组特征而言，这似乎带来了线性加权和无法实现的收益。
#
# **以上结果都不进行选择。**IC 衡量预测能否正确排列合约，而非基于这些预测交易后扣除成本和资金费率是否盈利；本案例中二者尤其不同，因为无论价格如何变动，持仓者都可能收到或支付资金费率，因此价格预测错误的仓位也可能带来资金费率收益。最终选择依据是本 notebook 刚发布的模型集合在验证回测上的 Sharpe，并在 [`13_backtest`](13_backtest.ipynb) 中进行；检查点也是选择的一部分。
#
# **已知局限。**只有两个折，且验证期较短。IC 是逐时间戳秩相关的平均值，没有校正重叠八小时收益造成的序列依赖，因此它是诊断指标而非检验统计量，也没有区间可用于判断不同配置之间是否存在差异。网格在固定学习率下改变模型容量和损失函数。此外，案例研究运行到本 notebook 时，验证折已被反复读取多次，因此此处所有数值都来自多次查看过的验证数据。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 会对面向表格数据的神经网络提出同一问题。值得关注的是它是否偏好相同的损失函数：若此处是尾部特征区分了不同目标函数，那么使用相同目标函数拟合不同模型系列时，也应呈现类似差异。
