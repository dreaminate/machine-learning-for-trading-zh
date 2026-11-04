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
# <a id="etfs-a-model-that-prices-the-cross-section-instead-of-predicting-it"></a>
#
# # 为横截面定价而非直接预测的 ETF 模型
#
# 前面的三个成员采用相同的结构。[`11a_pca`](11a_pca.ipynb)、[`11b_ipca`](11b_ipca.ipynb) 和
# [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 都将问题拆成两部分：估计每只基金暴露于什么，估计这些暴露
# 获得了什么收益，再将二者相乘。它们只在第一部分的表达形式上有所不同——无映射、线性映射或神经网络——除此之外没有差别。
#
# **随机贴现因子不拆分这个问题。**它要寻找一个能同时为每只基金定价的序列：对横截面加权，使其与每只基金收益的协方差能够解释该基金
# 的平均收益。这是一个关于*无套利*的陈述，而非关于预测的陈述；拟合时要将定价误差降至零，而不是最小化预测误差。它训练两个神经网络——
# 一个根据横截面生成贴现因子权重，另一个生成每只基金对贴现因子的暴露——二者都以定价目标进行训练。
#
# 最终仍会得到预测收益，这就是本 notebook 与其他模型并列、并用相同方式评分的原因。但被优化的数值并非最终报告的数值；阅读结果时要记住
# 这一差别。
#
# **这也是唯一读取宏观数据的成员。**其他四个模型只读取基金面板和特征矩阵；本模型还将 11 条宏观序列作为贴现因子的上下文，因此会提出
# 其他模型无需回答的问题：决策日当时哪些信息实际上已可获知。第 2 节会从已解析规格中读取这一约定，而不是在此处直接声明。
#
# **检查点安排分阶段设置，并且全部发布。**训练先执行无条件阶段，再执行条件阶段，`case_studies/config/sdf/sdf.yaml` 会在两个阶段内都声明
# 保存点。预先固定最后一个检查点，是对陷阱的正确警觉——挑选验证 IC 最好的检查点属于看过结果后的选择——但却是错误的解决方法，因为这会
# 丢弃案例研究花费成本训练的模型，并将选择留给下游再次进行，而且不作记录。发布完整训练安排后，[`14_backtest`](14_backtest.ipynb) 就能在
# 所有候选项都可见、选择规则明确的情况下，依据验证集回测 Sharpe 进行选择。**选择在那个 notebook 中进行，而不在这里进行。**
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明定价目标要求什么，而预测目标不要求什么。
# - 阅读分阶段的训练安排，并计算每个标签需要生成多少组预测。
# - 从已解析规格中读取时点数据约定，并说明该约定排除了什么。
# - 说明为何宏观上下文属于模型身份的一部分，而非身份之外的附注。
#
# **书中参考**：第 14 章第 14.7 节（随机贴现因子和监督式自编码器模型）。第 6 章第 6.7 节（搜索核算和运行记录）介绍了本 notebook
# 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb)
# 则是本模型所放弃的两阶段模型。
#
# **写入内容**：每个标签的每个检查点对应一次训练运行和一组完整的验证集预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的模型群体。该模型系列分散在五个 notebook 中，因此每个 notebook
# 都发布自己的模型群体，而非共用一个群体。

# %%
"""在滚动前推各折上拟合已声明的 ETF 随机贴现因子模型群体。"""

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

MODEL_NAME = "sdf"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签及配置说明
#
# 每个训练菜单声明了 `latent_factors:` 的标签都会被拟合，这里两个标签都符合：`fwd_ret_21d` 表示决策日之后 21 个交易日的总收益，
# `fwd_ret_5d` 表示决策日之后 5 个交易日的总收益。定价目标以标签收益为基准，因此这是两次独立拟合，而非一次拟合后评分两次。需要只运行
# 部分标签时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sdf/sdf.yaml` 声明了估计器及其训练安排；这里的训练安排比两个自编码器更复杂。`n_epochs_unc` 表示无条件阶段的训练轮数，
# `n_epochs_cond` 表示后续条件阶段的训练轮数，`checkpoint_epochs` 列出每个阶段中的保存点。第 2 节的已解析计划会将它们转换为实际检查点清单，
# 并据此确定每个标签需要生成多少组预测——该数量并不等于声明清单的长度，因为无条件阶段内的某个保存点和条件阶段内相同偏移位置的保存点，
# 是模型的两个不同状态。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 会缩小拟合范围，因此缩小后的运行声明的成员集合与规范模型群体不同。模型群体写入后不可变，所以这类运行必须以自己的名称发布：
# 否则，在新工作区中会以规范名称登记一个不完整快照；若完整模型群体已存在，登记表则会拒绝写入。
#
# 这里与本模型自身声明的行进行比较，而非与整个 `latent_factors` 目录比较。该模型系列分散在五个 notebook 中，每个发布一个模型，
# 因此完整目录的规模是本 notebook 发布内容的五倍；若与完整目录比较，每次规范运行都会被误报为缩小运行。
#
# 同一单元还会检查计算设备。在 GPU 上训练的两个网络与在 CPU 上训练的相同两个网络累加数值的顺序不同，最终会得到不同权重，因此设备是已拟合
# 模型本身的一部分，并会记录在计算身份中，而非作为附注记录。`PUBLISHED_DEVICE` 是该模型群体实际拟合所用的设备；若请求使用 GPU，运行器不会
# 用 CPU 替代后仍以已发布名称写入另一个模型，因此在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元停止。可设置 `DEVICE="cpu"`，并传入
# `POPULATION_NAME`，在该设备上按同一安排拟合。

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
# 菜单项说明要拟合哪种估计器，但不说明哪些基金日期组合同时具有特征行和标签，也不说明滚动前推各折的边界在哪里。**解析**请求时会查明这些
# 内容：读取标签、特征和宏观数据文件，根据 `config/setup.yaml` 中的滚动前推参数计算各折边界，并确定每次拟合应当预测的确切行集合。解析过程
# 不进行拟合，因此可以在训练开始前检查计划。
#
# 需要核对四项：
#
# - **各行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 应一致。**它们分别表示网络输入的宽度、横截面中的基金数量，以及待预测的
#   基金日期组合数。如果某行不同，就说明该标签是在不同样本上测量的。
# - **两行中的 `folds` 应相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段会在案例研究结束时评分一次；如果它在这里可见，就意味着它曾被用于选择。
# - **`checkpoints`** 表示已解析的训练安排长度；将它乘以行数，就能得到本 notebook 即将创建的候选模型数。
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
# 计划还会显示模型群体成员是否不足。即使某次运行拟合的标签数少于菜单声明的数量，它仍会打印 IC 表并登记相应行；但它不会主动提示这一缺口。

# %%
planned_pairs = set(zip(plan["label"], plan["config_name"], strict=True))
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded SDF menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")

# %% [markdown]
# <a id="the-macro-contract-read-back-from-what-was-resolved"></a>
#
# ### 从解析结果中读取宏观数据约定
#
# 贴现因子会使用宏观上下文，因此由此引出的时点问题并非修辞：由于发布机构会修订数据，今天看到的宏观序列并非数年前某个决策日当时可见的
# 数值。若用修订后的序列训练，模型就会使用当时无人掌握的信息作为条件。
#
# 下方约定从已解析规格中读取，而非在此处重新陈述，因此这些内容确实纳入了模型身份：
#
# - **`source`** 表示这些数值来自 ALFRED 的*首次发布版本*——即各序列最初发布时的数值，而非当前修订后的数值。
# - **`availability_lag_days`** 和 **`alignment`** 表示日期为 *t* 的数值到 *t+1* 才可用，并在此后向前填充，因此同日收盘数据无法用于同日决策。
# - **`coverage_start`** 表示面板起始日期，由开始最晚的序列决定，而不是由最早的序列决定。
# - **`resolved_fold_digest`** 表示各折实际看到的宏观数值内容。它纳入训练身份，因此若宏观面板在底层发生变化，结果会登记为不同模型，而非覆盖此模型。
#
# **此约定并未解决的问题。**金融特征矩阵仍包含由最终版 FRED 序列构造的收益率曲线变量，因此整个运行并非使用完整实时版本数据进行估计。宏观
# 数据约定只覆盖宏观上下文，不覆盖其他内容；特征矩阵的精确内容由建模输入摘要固定，而非由数据发布策略固定。

# %%
macro = resolved[0].spec["computation"]["macro_context"]
if macro is None:
    raise RuntimeError("the SDF request resolved without a macro context")

pl.DataFrame(
    {
        "field": ["source", "policy", "version", "availability_lag_days", "alignment"]
        + ["coverage_start", "series", "resolved_fold_digest"],
        "value": [
            str(macro["source"]),
            str(macro["policy"]),
            str(macro["version"]),
            str(macro["availability_lag_days"]),
            str(macro["alignment"]),
            str(macro["coverage_start"]),
            str(len(macro["series"])),
            str(macro["resolved_fold_digest"]),
        ],
    }
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型群体
#
# `run_model_population` 会运行每个已解析的请求。对于一个请求，它会遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的基金日期组合，以及这些日期当时可用的宏观数值；
# 2. 先训练无条件阶段，再训练加入宏观上下文的条件阶段，通过梯度下降最小化定价误差，并在每个声明的保存点将权重写入磁盘；
# 3. 将每组已保存的权重应用于验证日期，得到各基金在这些日期对贴现因子的暴露，并据此计算预测收益。
#
# 第 3 步使一次训练运行能够产生多组结果。各折预测会按检查点拼接成一个覆盖整个验证期的序列，每个序列都会作为具有独立身份的预测集单独登记。
#
# **该调用发布的是一个模型群体**：根据已解析的规格计算出的、具有名称且不可变的预测集列表，会在首次拟合前写下。之后，每个成员都必须存在且完整，
# 下游比较才有明确定义——[`14_backtest`](14_backtest.ipynb) 回测的是该模型群体，而非登记表中碰巧存在的任意预测；因此，如果某个配置引发异常，
# 整个调用都会失败，而不会发布缺少一个成员的模型群体。
#
# `SUPERSEDES_POPULATION` 用于指定本次运行要取代的模型群体哈希。模型群体由预测身份组成，因此任何会改变训练身份的因素——改变宏观面板和改变训练
# 轮次安排都算——都会在同一名称下产生不同的成员集合；若不说明它取代了哪个快照，登记表就会拒绝写入。此处为空，因为 `etfs-sdf-validation-v1`
# 目前只有一个代次，而本次运行就是这个代次：不存在更早的快照需要替代。重跑时也保持为空，因为重新生成已发布的成员清单不构成替代。如果更改了会
# 改变身份的设置，并希望新集合沿用该名称，就填写此值；尝试写入时产生的错误会告知应填写哪个哈希。缩减规模的运行无论默认值如何都会将其置空：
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
# 而不再训练；因此不作改动地重跑本 notebook，耗时相当于读取数据所需的时间。与线性和提升模型系列不同，潜在因子运行器不报告逐折的拟合或
# 复用情况，因此上方计数表示模型群体包含的内容，而非本次运行实际计算的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在工作区中打开该研究；工作区有自己的登记表和产物，同时读取相同的标签、特征和宏观面板：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sdf"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-sdf-v1")
# ```
#
# 若要更改架构或训练安排，请编辑 `case_studies/config/sdf/sdf.yaml`。这会改变该配置的身份，因此结果会作为新行登记在旧行旁，而不是替换旧结果；
# 阶段训练轮数和 `checkpoint_epochs` 也会影响身份，它们决定模型群体包含多少成员。为本次运行设置专属的 `population_name`：一个名称永久对应一组
# 成员，拿它指代另一组成员会报错。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明了其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签和检查点对应一行，数据从登记表中读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测对基金排序，再按基金随后实现的收益
# 排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数，并决定哪些行可以相互比较。如果模型趋于在某个日期为每只基金都分配几乎相同的暴露，该日期就
# 没有可供排序的差异，会从平均值中剔除；因此，该检查点的 `ic_mean` 是在与相邻行不同的样本上取平均。`full_coverage` 标记在该标签所有可用日期
# 上都完成测量的行，下方曲线图只使用这些行。**覆盖率在每个标签内部判断**，因为 21 日远期收益比 5 日远期收益更早耗尽前瞻窗口；若使用一个
# 全局最大值，就会因为与模型毫无关系的原因，将整个 21 日网格标为不完整。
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
    raise RuntimeError("a partial SDF prediction set cannot pass to backtesting")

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
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage")

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮次的影响
#
# 每条线跟踪一个标签的样本外 IC 在分阶段训练安排中的变化。横轴表示累计训练轮数，因此第一个点是无条件阶段的结束，之后的点是条件阶段中的
# 保存点——从第一点到第二点的变化对应宏观上下文的加入，也是横轴上唯一改变模型可读取信息、而非仅改变训练时长的步骤。
#
# 一条先升后降的曲线有一个内部最优点：模型起初仍在学习，随后开始拟合训练窗口，代价是验证折上的表现下降。一条没有趋势、只在 0 附近游走的曲线
# 则从一开始就没有可学到的规律，其最高点只是噪声恰好达到峰值的位置。这两种曲线都可能产生看起来不错的最大值，因此不能按这个最大值评判检查点；
# 这也是发布完整训练安排，而非只发布其中最佳者的原因。
#
# 每个标签单独占一个面板，并使用各自的纵轴尺度；若共用坐标轴，一个确有可学习内容的期限和一个没有可学习内容的期限会被平均到一条难以区分的
# 带状区域中。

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
fig.update_xaxes(title_text="Cumulative training epoch", row=len(panel_labels), col=1)
fig.update_layout(
    title="Out-of-sample ranking accuracy across the phased schedule",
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
    "Line chart of mean validation information coefficient against cumulative training epoch, one "
    "panel per label, each with its own vertical scale and a dashed zero line. Counted from the "
    f"frame: {_spans}.",
)

# %% [markdown]
# <a id="what-one-checkpoints-number-averages"></a>
#
# ### 一个检查点的数值是对什么取平均
#
# 目录中的每一行都是整个验证期的一个数值，其背后的八折分别在不同训练窗口上训练，并在不同年份评分。下方表格根据一个检查点的已发布预测
# 重新计算各折的平均 IC，从而可以将各折对同一模型的分歧与上方曲线中不同检查点之间的差异进行比较。
#
# 此处展示训练安排中的最后一个检查点。它只是训练停止的位置，不是经过选择的结果：如果在 `ic_mean` 最高的检查点读取这八个数值，
# 并将它们作为模型结果报告，就会造成事后选择；本 notebook 发布完整训练安排正是为了避免这种做法。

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
        print(f"{label} at cumulative epoch {last_checkpoint}: no fold scored, so there is no IC")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if ic.len() > 1
        else "one fold only, so no spread across folds"
    )
    print(
        f"{label} at cumulative epoch {last_checkpoint}: mean {ic.mean():+.4f}, "
        f"{spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **宏观上下文这一步决定了主标签上的全部结果，而在五日标签上则产生相反影响。**检查点 256 是无条件阶段的结束点，在 `fwd_ret_21d` 上的
# 评分为 **-0.0070**——模型对横截面的排序略差于抛硬币。之后四个条件阶段保存点的评分分别为 **+0.0132、+0.0223、+0.0379、+0.0370**。
# 本 notebook 在主标签上发布的所有排序准确度都出现在加入宏观上下文之后；这是横轴上唯一改变模型可读取信息、而非仅改变训练时长的步骤。
# 在 `fwd_ret_5d` 上，同一步骤则带来损失：检查点 256 的评分为 **+0.0394**，是五个检查点中的最高值；四个条件阶段检查点都**低于**它，分别为
# +0.0091、+0.0152、+0.0233 和 +0.0238。以 11 条宏观序列为条件，有助于 21 日期限，却损害 5 日期限；将两个标签的结果平均成一个模型指标，就会
# 掩盖这一结论。
#
# **直接为横截面定价，并没有胜过将问题拆成两阶段。**与使用相同面板、相同折拟合的成员相比，本模型在主标签上的最佳检查点（**+0.0379**）低于
# [`11b_ipca`](11b_ipca.ipynb) 的单一结果 **+0.0413**，也远低于 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb)
# 训练安排末尾的 **+0.0722**。在五日标签上，本模型的最佳结果（+0.0394，来自无条件阶段）接近 IPCA 的 +0.0349，但低于自编码器的 +0.0457。
# 主标签上它超过了 [`11a_pca`](11a_pca.ipynb) 的 -0.0326，因此与完全不加入条件信息相比，条件信息仍有收益——但不到任一两阶段模型收益的程度，
# 训练成本却是四倍。本成员的目的就是评估这一取舍，而这里得到的答案是否定的。
#
# **检查点曲线不能证明哪个训练轮次最佳，数据清楚地说明了这一点。**主标签的五个检查点首尾 IC 相差 0.0449。最后一个检查点背后的八个逐折 IC——
# +0.005、+0.027、+0.165、+0.159、+0.077、+0.021、-0.140、-0.017——折间标准差为 **0.0989**，是该跨度的两倍以上。表面上最佳的检查点
# 1024 仅比 1280 高 0.0009，只相当于同一模型不同折间分歧的五十分之一。此处无法区分值得停止训练的轮次与恰好在八折上得分较好的轮次；因此
# 发布全部五个检查点，下游不得依据验证 IC 从中选择。其分散程度也没有优于相邻模型：本模型为 0.0989，条件自编码器为 0.092，IPCA 为 0.099。
#
# **没有检查点发生坍缩，但必须检查这一点，不能想当然。**主标签的每一行 `ic_n_days` 都是 1,995，五日标签的每一行都是 2,011，即各自标签提供的
# 完整日期数；因此，所有 10 个已发布模型的 `full_coverage` 都为 true。如果模型在某个日期趋于为每只基金定出相同价格，该日期就会从平均值中剔除，
# 导致其中一行与相邻行使用不同样本进行测量。
#
# **已知局限。**架构、因子数和两阶段训练安排都在 `case_studies/config/sdf/sdf.yaml` 中声明，而非通过搜索得到；因此这里说明的只是此 SDF 的实际表现，
# 并未证明它是正确选择。宏观数据约定从构造上保证时点一致，其覆盖期从 **2010-11-23** 开始，而面板从 2006 年开始；因此最早的训练窗口包含的宏观
# 历史少于后续窗口，各折条件阶段使用的上下文数据量并不相同。主标签八折中有两折为负，五日标签中有三折为负。面板从第一折的 96 只基金缩小到最后一折
# 的 90 只。这里发布的结果是在 CUDA 上得到的；读者若在 CPU 上重新拟合，会得到另一个身份并列登记，而非这些数值。此外，案例研究进行到这里时，本 notebook
# 中的每个数值都来自已经被反复查看过许多次的验证折。

# %% [markdown]
# **下一步**：[`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 是该模型系列自身的对照模型——保留 [`11c`](11c_conditional_autoencoder.ipynb)
# 的网络和瓶颈层，但去掉因子解释，因此它未能达到的部分就体现了该结构本身的价值。[`13_model_analysis`](13_model_analysis.ipynb) 会将五个模型都与其他
# 模型系列进行比较。
