# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     notebook_metadata_filter: -papermill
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
# <a id="etfs-the-same-factor-structure-with-a-network-in-place-of-the-linear-map"></a>
#
# # 保留相同因子结构，用神经网络替代线性映射
#
# [`11b_ipca`](11b_ipca.ipynb) 将基金暴露设为其特征行的**线性**函数。这是一个很强的假设：基金的动量翻倍，其对类似动量
# 因子的暴露也翻倍；而两个特征只能通过相加来组合。条件自编码器保留该结构中的其他所有部分——特征映射为暴露，暴露乘以因子
# 收益，且二者都只在训练窗口上拟合——并将线性映射替换为一个小型神经网络。
#
# **因此，这两个 notebook 之间的差异仅在于一个函数的形式。**这正是值得将它们相互比较的原因。如果神经网络对横截面的
# 排序更好，说明特征与其所隐含暴露之间的关系并非线性；如果不是，额外的模型容量就没有带来收益，而线性约束也并非限制 IPCA
# 的因素。此处不对两种结果作出判断——[`13_model_analysis`](13_model_analysis.ipynb) 会在所有模型系列都齐备后比较各模型群体。
#
# **该网络通过训练而非直接求解，因此本 notebook 发布的内容也随之改变。**IPCA 会通过交替最小二乘法运行至收敛，每折只有
# 一个拟合状态。网络则会按声明的次数遍历训练行——即**训练轮次**——且每一轮都对应一个有意义的状态。`case_studies/config/cae/cae.yaml`
# 声明训练 50 轮、每 5 轮保存一次，因此每个标签会产生 10 个可评分模型，而非一个，并且每个模型都单独登记。
#
# **十个检查点都会发布，这是有意安排的。**预先固定一个报告检查点，是对陷阱的正确警觉——挑选验证 IC 最好的训练轮次属于看过
# 结果后的选择——但却是错误的解决方法，因为这会丢弃案例研究花费成本训练的另外九个模型，并将选择留给下游再次进行，而且不作记录。
# 发布完整训练安排后，[`14_backtest`](14_backtest.ipynb) 就可以在所有候选项都可见、选择规则明确的情况下，依据验证集回测 Sharpe
# 进行选择。**选择在那个 notebook 中进行，而不在这里进行。**
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明相对于工具变量 PCA，条件自编码器放宽了什么、又保留了什么。
# - 从已声明的配置中读出训练轮次安排，并说明每个标签需要生成多少个预测集。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分仍在学习的模型和已开始拟合训练窗口的模型。
# - 说明为何训练设备是模型身份的一部分，而非关于其运行方式的附注。
#
# **书中参考**：第 14 章第 14.6 节（条件自编码器）。第 6 章第 6.7 节（搜索核算和运行记录）介绍了本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折；[`11b_ipca`](11b_ipca.ipynb) 使用相同估计器，但将神经网络替换为线性映射。
#
# **写入内容**：每个标签的每个训练轮次检查点对应一次训练运行和一组完整的验证集预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的模型群体。该模型系列分散在五个 notebook 中，
# 因此每个 notebook 都发布自己的模型群体，而非共用一个群体。

# %%
"""在滚动前推各折上拟合已声明的 ETF 条件自编码器模型群体。"""

# 在其他 ML4T 库之前加载 PyTorch 自带的 CUDA 运行时。
import torch  # noqa: F401

# isort: split
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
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
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
DEVICE: str = ""

MODEL_NAME = "cae"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签及配置说明
#
# 每个训练菜单声明了 `latent_factors:` 的标签都会被拟合，这里两个标签都符合：`fwd_ret_21d` 表示决策日之后 21 个交易日的
# 总收益，`fwd_ret_5d` 表示决策日之后 5 个交易日的总收益。神经网络的暴露是针对标签拟合的，因此这是两次独立拟合，而非一次拟合
# 后评分两次。需要只运行部分标签时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/cae/cae.yaml` 声明了估计器及其训练安排。`n_factors` 是瓶颈层的宽度，即网络将特征行映射到的暴露数量。
# `n_epochs` 和 `checkpoint_interval` 决定每个标签需要生成多少组预测：训练 50 轮、每 5 轮保存一次，共 10 组。它们与架构一同声明，
# 而非在这里传入，因为运行时悄悄少训练几轮，就会在同一名称下发布不同的模型群体。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 会缩小拟合范围，因此缩小后的运行声明的成员集合与规范模型群体不同。模型群体写入后不可变，所以这类运行必须以自己的
# 名称发布：否则，在新工作区中会以规范名称登记一个不完整快照；若完整模型群体已存在，登记表则会拒绝写入。
#
# 这里与本模型自身声明的行进行比较，而非与整个 `latent_factors` 目录比较。该模型系列分散在五个 notebook 中，每个发布一个模型，
# 因此完整目录的规模是本 notebook 发布内容的五倍；若与完整目录比较，每次规范运行都会被误报为缩小运行。
#
# 同一单元还会检查计算设备。在 GPU 上训练的网络与在 CPU 上训练的同一网络累加数值的顺序不同，最终会得到不同权重，因此设备是已拟合
# 模型本身的一部分，并会记录在计算身份中，而非作为附注记录。`PUBLISHED_DEVICE` 是该模型群体实际拟合所用的设备；若请求使用 GPU，
# 运行器不会用 CPU 替代后仍以已发布名称写入另一个模型，因此在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元停止。可设置
# `DEVICE="cpu"`，并传入 `POPULATION_NAME`，在该设备上按同一安排拟合。
#
# 该模型系列从这里开始不再统一。 [`11a_pca`](11a_pca.ipynb) 和 [`11b_ipca`](11b_ipca.ipynb) 声明使用 CPU，因为它们完全没有 GPU
# 实现；另外三个神经网络成员声明使用 CUDA。一个模型系列，两种运行设备，二者都纳入模型身份。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
print(f"training device: {device}")

declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
narrowed = set(configs.get_column("label")) != set(declared.get_column("label"))
if (narrowed or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels on device "
        f"{device!r}, which is not the complete declared catalog on {PUBLISHED_DEVICE!r}, so it "
        "cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单项说明要拟合哪种估计器，但不说明哪些基金日期组合同时具有特征行和标签，也不说明滚动前推各折的边界在哪里。**解析**请求时会
# 查明这些内容：读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算各折边界，并确定每次拟合应当预测的确切行集合。
# 解析过程不进行拟合，因此可以在训练开始前检查计划。
#
# 需要核对四项：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 应一致。**它们分别表示网络输入的宽度、横截面中的基金数量，
#   以及待预测的基金日期组合数。如果某行不同，就说明该标签是在不同样本上测量的。
# - **两行中的 `folds` 应相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段会在案例研究结束时评分一次；如果它在这里可见，就意味着
#   它曾被用于选择。
# - **`checkpoints` 应为 10**，与上文声明的训练轮次安排一致。将其乘以行数，就能得到本 notebook 即将创建的候选模型数。
#
# 每一行还带有一个 `training_hash`，它是该计算的身份标识，由所有可能改变结果的因素共同决定。
# [`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了哈希的组成以及由此产生的含义。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="11c_conditional_autoencoder",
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
# 计划还会显示模型群体成员是否不足。即使某次运行拟合的标签数少于菜单声明的数量，它仍会打印 IC 表并登记相应行；但它不会主动
# 提示这一缺口。

# %%
planned_pairs = set(zip(plan["label"], plan["config_name"], strict=True))
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded CAE menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型群体
#
# `run_model_population` 会运行每个已解析的请求。对于一个请求，它会遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口中的基金日期组合；
# 2. 通过梯度下降最小化重建收益与实际收益之间的误差，同时训练两个网络——一个将基金特征行映射为暴露，另一个根据各日期的横截面
#    生成该日期的因子收益——并每 5 轮将权重写入磁盘；
# 3. 将每组已保存的权重应用于验证日期的特征行，得到这些日期上的暴露；再将暴露乘以训练窗口内的平均因子收益，得到预测收益。
#
# 第 3 步使一次训练运行能够产生 10 组结果。各折预测会按检查点拼接成一个覆盖整个验证期的序列，每个序列都会作为具有独立身份的
# 预测集单独登记。
#
# **该调用发布的是一个模型群体**：根据已解析的规格计算出的、具有名称且不可变的预测集列表，会在首次拟合前写下。之后，每个成员
# 都必须存在且完整，下游比较才有明确定义——[`14_backtest`](14_backtest.ipynb) 回测的是该模型群体，而非登记表中碰巧存在的任意预测；
# 因此，如果某个配置引发异常，整个调用都会失败，而不会发布缺少一个成员的模型群体。
#
# `SUPERSEDES_POPULATION` 用于指定本次运行要取代的模型群体哈希。模型群体由预测身份组成，因此任何会改变训练身份的因素——改变训练
# 轮次安排和改变标签菜单都算——都会在同一名称下产生不同的成员集合；若不说明它取代了哪个快照，登记表就会拒绝写入。此处为空，
# 是因为按当前状态运行本 notebook，会复现该名称下已发布的成员，而非更改它们；重现已发布清单不构成替代。如果更改了会改变身份的
# 设置，并希望新集合沿用该名称，就填写此值；尝试写入时产生的错误会告知应填写哪个哈希。缩减规模的运行无论默认值如何都会将其置空：
# 缩减后生成的模型群体会随写入它的工作区一起丢弃，因此没有可延续的沿革。

# %%
population_name = POPULATION_NAME or f"etfs-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

published_sets = sum(len(run.predictions) for run in execution.runs)
print(f"{len(execution.runs)} configurations, {published_sets} prediction sets")
print(f"population {population.name}: {len(population.members)} members")

# %% [markdown]
# 第二次运行本 notebook 不会进行训练。每个身份都会根据输入重新推导，登记表中已有匹配的行和保存的权重，运行器会返回已存储的结果，
# 而不再训练；因此不作改动地重跑本 notebook，耗时相当于读取数据所需的时间。与线性和提升模型系列不同，潜在因子运行器不报告逐折的
# 拟合或复用情况，因此上方计数表示模型群体包含的内容，而非本次运行实际计算的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在工作区中打开该研究；工作区有自己的登记表和产物，同时读取相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["cae"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-cae-v1")
# ```
#
# 若要更改架构或训练安排，请编辑 `case_studies/config/cae/cae.yaml`。这会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不是
# 替换旧结果；`n_epochs` 和 `checkpoint_interval` 也会影响身份，它们决定模型群体包含多少成员。为本次运行设置专属的
# `population_name`：一个名称永久对应一组成员，拿它指代另一组成员会报错。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)
# 说明了其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签和训练轮次检查点对应一行，数据从登记表中读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测对基金排序，
# 再按基金随后实现的收益排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数，并决定哪些行可以相互比较。如果网络趋于在某个日期对每只基金都预测几乎相同的数值，
# 该日期就没有可供排序的差异，会从平均值中剔除；因此，该检查点的 `ic_mean` 是在与相邻行不同的样本上取平均。
# `full_coverage` 标记在该标签所有可用日期上都完成测量的行，下方曲线图只使用这些行。**覆盖率在每个标签内部判断**，因为 21 日远期收益
# 比 5 日远期收益更早耗尽前瞻窗口；若使用一个全局最大值，就会因为与模型毫无关系的原因，将整个 21 日网格标为不完整。
#
# 已发布目录会与拟合前规划的模型群体核对，而非与其自身行数核对；否则，某次运行即使丢失了一个成员，也只会报告表格变短，而不会给出其他提示。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "label",
    "config_name",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")

if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial CAE prediction set cannot pass to backtesting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在前面。如果某次子集运行未包含主标签，则按实际拟合的标签排列各面板，而非按一个不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage").head(
    12
)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮次的影响
#
# 每条线跟踪一个标签的样本外 IC 随训练轮次增加而发生的变化。检查点这一维度就是为了生成这张图，它能区分单个训练结束时的数值
# 无法区分的两种情况。
#
# 一条先升后降的曲线有一个内部最优点：网络起初仍在学习，随后开始拟合训练窗口，代价是验证折上的表现下降。一条没有趋势、只在 0 附近
# 游走的曲线则从一开始就没有可学到的规律，其最高点只是噪声恰好达到峰值的位置。这两种曲线都可能产生看起来不错的最大值，因此不能按
# 这个最大值评判检查点；这也是发布全部 10 个检查点，而非只发布其中最佳者的原因。
#
# 每个标签单独占一个面板，并使用各自的纵轴尺度；若共用坐标轴，一个确有可学习内容的期限和一个没有可学习内容的期限会被平均到一条
# 难以区分的带状区域中。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
fig = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    series = curves.filter(pl.col("label") == label)
    fig.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            showlegend=False,
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=6, color=COLORS["blue"]),
        ),
        row=row,
        col=1,
    )
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1)
    fig.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig.update_xaxes(title_text="Training epoch", row=len(panel_labels), col=1)
fig.update_layout(
    title="Out-of-sample ranking accuracy against training epoch",
    height=320 * len(panel_labels),
    width=800,
    margin=dict(t=90),
)
# 从数据框读取，而非直接断言，因此替代文本对下一次运行仍然准确。
_spans = "; ".join(
    f"{label} from {curves.filter(pl.col('label') == label).get_column('ic_mean').min():.3f} "
    f"to {curves.filter(pl.col('label') == label).get_column('ic_mean').max():.3f}"
    for label in panel_labels
)
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epoch, one panel per "
    "label, each with its own vertical scale and a dashed zero line. Counted from the frame: "
    f"{_spans}.",
)

# %% [markdown]
# <a id="what-one-checkpoints-number-averages"></a>
#
# ### 一个检查点的数值是对什么取平均
#
# 目录中的每一行都是整个验证期的一个数值，其背后的八折分别在不同训练窗口上训练，并在不同年份评分。下方表格根据一个检查点的已发布
# 预测重新计算各折的平均 IC，从而可以将各折对同一模型的分歧与上方曲线中不同检查点之间的差异进行比较。
#
# 此处展示训练安排中的最后一个检查点。它只是训练停止的位置，不是经过选择的结果：如果在 `ic_mean` 最高的检查点读取这八个数值，
# 并将它们作为模型结果报告，就会造成事后选择；本 notebook 发布全部 10 个检查点正是为了避免这种做法。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
last_checkpoint = catalog.get_column("checkpoint_value").max()


def _fold_ic(prediction_hash: str) -> pl.DataFrame:
    """计算每折内预测与实际收益之间每日排序相关性的均值。"""
    return (
        published[prediction_hash]
        .load()
        .group_by("fold", "timestamp")
        .agg(pl.corr("prediction", "actual", method="spearman").alias("ic"))
        .group_by("fold")
        .agg(
            pl.col("ic").mean().alias("fold_ic"),
            pl.len().alias("validation_dates"),
        )
        .sort("fold")
    )


by_fold = {
    row["label"]: _fold_ic(row["prediction_hash"])
    for row in catalog.filter(pl.col("checkpoint_value") == last_checkpoint).iter_rows(named=True)
}
for label in panel_labels:
    ic = by_fold[label].get_column("fold_ic")
    # 参见 11b：polars 对空列求均值、对单行计算标准差都会返回 None；缩小后的模型群体会同时产生这两种情况。
    if ic.len() == 0:
        print(f"{label} at epoch {last_checkpoint}: no fold scored, so there is no IC")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if ic.len() > 1
        else "one fold only, so no spread across folds"
    )
    print(
        f"{label} at epoch {last_checkpoint}: mean {ic.mean():+.4f}, {spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **在两个标签上，神经网络的横截面排序都优于线性映射，并且在发布的每个检查点上都是如此。**在声明训练安排的末尾，也就是第 50 轮，
# 主标签的验证 IC 均值为 **+0.072**，五日变体为 **+0.046**；[`11b_ipca`](11b_ipca.ipynb) 对应为 **+0.041** 和 **+0.035**，
# [`11a_pca`](11a_pca.ipynb) 对应为 **-0.033** 和 **+0.010**。这种比较在整个检查点范围内都成立，而非只在某个点成立：主标签的十个
# 检查点从 +0.058 到 +0.080，全部高于 IPCA 的 +0.041。五日标签上的优势并不一致——最早的检查点在第 5 轮时为 +0.035，与 IPCA 的 +0.035
# 无法区分；后续九个检查点则介于 +0.040 和 +0.052 之间。
#
# **检查点曲线不能证明哪个训练轮次最佳。**主标签的十个检查点首尾 IC 相差 0.022。最后一个检查点背后的八个逐折 IC——+0.018、-0.023、
# +0.073、+0.169、+0.160、-0.079、+0.149、+0.110——折间标准差为 0.092，是该跨度的 4 倍。最高检查点是第 45 轮的 +0.080，比前一检查点
# 高 0.019；这个差值只是同一检查点上各折分歧的五分之一。此表无法区分值得停止训练的轮次和恰好在八折上得分不错的轮次，因此发布全部 10 个
# 检查点，而非只发布一个；下游也不得依据验证 IC 从中选择。
#
# **没有检查点发生坍缩，但必须检查这一点，不能想当然。**主标签的每一行 `ic_n_days` 都是 1,995，五日标签的每一行都是 2,011，即各自标签
# 提供的完整日期数；因此，所有 20 个已发布模型的 `full_coverage` 都为 true。如果网络趋于对每只基金都预测几乎相同的数值，就会从平均值中剔除
# 日期，导致其中一行与相邻行使用不同样本进行比较。这里的训练安排在两个标签、全部十个检查点上都没有出现这种情况。
#
# **这为该模型系列其余成员确立了什么。**现在有三个成员各自在一处有所不同，但都在相同的面板和折上拟合。PCA 不读取特征；IPCA 通过线性映射
# 读取 71 个特征列；本 notebook 则通过神经网络读取这些特征。主标签上，是否加入条件信息约带来 +0.074 的 IC；将线性映射替换为神经网络则
# 又带来约 +0.031。第二个差距确实存在，但小于第一个；要获得它，需要付出网络架构、训练安排、十个检查点和 GPU 的成本，而 IPCA 求解器只需要
# 设置迭代上限和容差。[`13_model_analysis`](13_model_analysis.ipynb) 会将这一取舍与其他所有模型系列进行比较。
#
# **已知局限。**架构、瓶颈层宽度和训练安排都在 `case_studies/config/cae/cae.yaml` 中声明，而非通过搜索得到；因此这里说明的只是该网络实际表现，
# 并未证明它就是正确选择。训练在第 50 轮停止，但这不代表任何分析证明应当在此停止。主标签的八折中有两折为负，五日标签中有一折为负；
# 折间分散程度与 IPCA 基本相同（0.092 对 0.099），因此改善体现在平均值上，而非任何单折的可信度上。面板从第一折的 96 只基金缩小到最后一折的
# 90 只。这里发布的结果是在 CUDA 上得到的；读者若在 CPU 上重新拟合，会得到另一个身份并列登记，而非相同数值。此外，案例研究进行到这里时，
# 本 notebook 中的每个数值都来自已经被反复查看过许多次的验证折。

# %% [markdown]
# **下一步**：[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 完全放弃两阶段结构——它直接为横截面定价，
# 而不将问题拆为暴露和因子收益；[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 则完全放弃因子解释，直接从瓶颈层
# 预测收益，因此它是唯一不采用该模型系列核心假设拟合的成员。它的网络与本模型不同——更深、更宽，学习率只有本模型的十分之一——因此这两者
# 不是受控比较，该 notebook 也不会将其作为受控比较来解读。
