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
# <a id="etfs-a-conditioned-network-with-no-factor-structure"></a>
#
# # 没有因子结构的条件网络
#
# [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 将基金特征行映射为一小组暴露，根据横截面估计每个日期的因子收益，
# 再将二者相乘得到预测。监督式自编码器保留前半部分、去掉后半部分：神经网络将特征行压缩为低维表示，再由一个输出头直接根据该表示预测
# 远期收益，而非通过因子收益来预测。
#
# **因此，这是该模型系列中唯一不假设因子结构的成员。**其他每个成员都认为横截面由少数几个共同变动驱动，基金收益由其对这些变动的暴露决定。
# 这个模型保留了低维表示，但不对它代表什么作出解释。
#
# **这与 `11c` 并非受控比较，而且本 notebook 不会将其视为受控比较。**两者的因子结构和网络都不同。
# `case_studies/utils/latent_factors/cae.py` 将特征行依次通过 `hidden_units=(32,)`，映射为 5 个因子，学习率为 1e-3；
# [`sae.py`](../utils/latent_factors/sae.py) 则依次通过 `(896, 448, 448, 256)`，映射为 96 单元的瓶颈层，学习率为 1e-4，
# 输入还加入标准差为 0.035 的高斯噪声，并包含第二个损失项。模型容量、深度、宽度、学习率和目标函数都同时变化，因此两者结果的差异无法归因于
# 其中任何单一因素。这组模型提供了一个不采用因子假设拟合的模型系列成员；纳入它是有价值的，但这与测量因子假设本身的价值并非一回事。
#
# **标签会直接进入此处的拟合，但并非该模型系列中每个模型都是如此。**重建项训练编码器压缩特征行；监督项则用该折的远期收益训练输出头。
# 两者共同反向传播。因此，本 notebook 拟合的两行是两个不同模型，而非一个模型对两种收益评分。`11c` 也会产生两次不同拟合，但原因不同：在那里，
# 标签通过因子阶段重建的收益矩阵进入拟合；而这里，标签直接进入优化目标。
#
# **该网络通过训练而非直接求解，因此决定了本 notebook 发布什么。**`case_studies/config/sae/sae.yaml` 声明训练 50 轮、每 5 轮保存一次，
# 与 `cae.yaml` 的安排相同，因此每个标签会产生 10 个可评分模型，而非一个，并且每个都单独登记。十个检查点全部发布。预先固定一个报告检查点，是
# 对陷阱的正确警觉——挑选验证 IC 最好的训练轮次属于看过结果后的选择——但却是错误的解决方法，因为这会丢弃案例研究花费成本训练的另外九个模型，并将
# 选择留给下游再次进行，而且不作记录。发布完整训练安排后，[`14_backtest`](14_backtest.ipynb) 就能在所有候选项都可见、选择规则明确的情况下，
# 依据验证集回测 Sharpe 进行选择。**选择在那个 notebook 中进行，而不在这里进行。**
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明监督式自编码器保留了条件自编码器的什么，又去掉了什么。
# - 说明一个不施加因子结构的成员仍与该模型系列其他成员共享什么。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分仍在学习的模型和已开始拟合训练窗口的模型。
# - 说明为何训练设备是模型身份的一部分，而非关于其运行方式的附注。
#
# **书中参考**：第 14 章第 14.7 节（随机贴现因子和监督式自编码器模型）。第 6 章第 6.7 节（搜索核算和运行记录）介绍了本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 提供特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍该模型系列；
# [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 是该系列另一个神经网络成员，它施加了本模型所去掉的因子结构。
#
# **写入内容**：每个标签的每个训练轮次检查点对应一次训练运行和一组完整的验证集预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的模型群体。该模型系列分散在五个 notebook 中，因此每个 notebook
# 都发布自己的模型群体，而非共用一个群体。[`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型系列比较，
# [`14_backtest`](14_backtest.ipynb) 会对每个成员进行回测，并依据验证集回测 Sharpe 进行选择。**选择在那个 notebook 中进行，而不在这里进行。**

# %%
"""在滚动前推各折上拟合已声明的 ETF 监督式自编码器模型群体。"""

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

MODEL_NAME = "sae"

# %%
study = open_study(
    "etfs",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11e_supervised_autoencoder",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签及配置说明
#
# 每个训练菜单声明了 `latent_factors:` 的标签都会被拟合，这里两个标签都符合：`fwd_ret_21d` 表示决策日之后 21 个交易日的总收益，
# `fwd_ret_5d` 表示决策日之后 5 个交易日的总收益。标签在此处进入优化目标，而非仅用于评分，因此下方两行是两次不同拟合，各自有不同的权重。
# 需要只运行部分标签时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 声明了 `n_epochs: 50`、`checkpoint_interval: 5` 和 `n_factors: 5`；它与 `cae.yaml` 声明相同的训练安排，
# 因此两个模型在相同位置读取结果。`n_factors` 是唯一不适用于此模型的字段：`run_sae_fold` 会删除该参数，并从 `bottleneck_dim` 读取表示宽度，
# 此处为 96。训练日志中的 `sae (K=5)` 不应解读为因子数；该字段与 `cae.yaml` 保持一致，是因为运行器签名共用，而非设置相同。
#
# 配置中没有命名的一项数值仍会进入拟合。`run_sae_fold` 会传入 `batch_size=10_000`，与其同伴 `run_cae_fold` 使用的默认值相同；因为未传入值时，
# `SAEConfig.batch_size` 为 `None`，底层库会将其解释为在整个训练窗口上使用一个批次。运行器在 `case_studies/utils/latent_factors/versions.py` 中
# 声明的版本 2 正是为了记录这一点：在该版本之前拟合的结果属于不同计算，不得复用。如果某个案例研究需要其他值，应在 `config/setup.yaml` 的
# `modeling.latent_factors.model_kwargs.sae` 下声明；该值会与其他模型参数一起纳入训练身份的哈希。本案例未声明该值，因此使用默认值。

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
# 同一单元还会检查计算设备。在 GPU 上训练的网络与在 CPU 上训练的同一网络累加数值的顺序不同，最终会得到不同权重，因此设备是已拟合模型本身的
# 一部分，并会记录在计算身份中，而非作为附注记录。`PUBLISHED_DEVICE` 是该模型群体实际拟合所用的设备；若请求使用 GPU，运行器不会用 CPU 替代后仍以
# 已发布名称写入另一个模型，因此在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元停止。可设置 `DEVICE="cpu"`，并传入 `POPULATION_NAME`，
# 在该设备上按同一安排拟合。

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
# 内容：读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算各折边界，并确定每次拟合应当预测的确切行集合。解析过程不进行拟合，
# 因此可以在训练开始前检查计划。
#
# 需要核对四项：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 应与 `11c` 的计划一致。**它们分别表示网络输入的宽度、横截面中的基金数量，
#   以及待预测的基金日期组合数。两个 notebook 读取同一面板，因此这几项确实保持一致，尽管架构不同。
# - **两行中的 `folds` 应相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段会在案例研究结束时评分一次；如果它在这里可见，就意味着它曾被用于选择。
# - **`checkpoints` 应为 10**，与上文声明的训练轮次安排一致，也与 `11c` 发布的数量相同。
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
        "the plan does not match the loaded SAE menu; "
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
# 2. 同时针对两个目标训练一个网络——从 96 单元的瓶颈层重建特征行，并从同一瓶颈层预测该行的远期收益——通过梯度下降最小化两个误差之和，
#    每 5 轮将权重写入磁盘；
# 3. 将每组已保存的权重应用于验证日期的特征行，并读取预测头的输出作为预测值。
#
# 第 3 步体现了它与 [`11c`](11c_conditional_autoencoder.ipynb) 的结构差别：在 11c 中，已保存的权重会生成暴露，再与训练窗口的因子收益相乘，
# 得到预测；在这里，预测直接来自输出头，瓶颈层与预测值之间的任何内容都不解释为因子。正如引言所述，这并非两者之间唯一的差别。
#
# 第 3 步也使一次训练运行能够产生 10 组结果。各折预测会按检查点拼接成一个覆盖整个验证期的序列，每个序列都会作为具有独立身份的预测集单独登记。
#
# **该调用发布的是一个模型群体**：根据已解析的规格计算出的、具有名称且不可变的预测集列表，会在首次拟合前写下。之后，每个成员都必须存在且完整，
# 下游比较才有明确定义——[`14_backtest`](14_backtest.ipynb) 回测的是该模型群体，而非登记表中碰巧存在的任意预测；因此，如果某个配置引发异常，
# 整个调用都会失败，而不会发布缺少一个成员的模型群体。
#
# `SUPERSEDES_POPULATION` 用于指定本次运行要取代的模型群体哈希。模型群体由预测身份组成，因此任何会改变训练身份的因素——改变训练轮次安排和改变标签菜单
# 都算——都会在同一名称下产生不同的成员集合；若不说明它取代了哪个快照，登记表就会拒绝写入。此处为空，因为本 notebook 首次发布
# `etfs-sae-validation-v1`：该成员在迁移到研究边界之前登记的运行没有任何计算身份，也没有列入任何模型群体，因此不存在要替代的快照。如果更改了会改变身份的
# 设置，并希望新集合沿用该名称，就填写此值；尝试写入时产生的错误会告知应填写哪个哈希。缩减规模的运行无论默认值如何都会将其置空：缩减后生成的模型群体
# 会随写入它的工作区一起丢弃，因此没有可延续的沿革。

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
# 而不再训练；因此不作改动地重跑本 notebook，耗时相当于读取数据所需的时间。与线性和提升模型系列不同，潜在因子运行器不报告逐折的拟合或复用
# 情况，因此上方计数表示模型群体包含的内容，而非本次运行实际计算的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在工作区中打开该研究；工作区有自己的登记表和产物，同时读取相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["sae"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-sae-v1")
# ```
#
# 若要更改架构或训练安排，请编辑 `case_studies/config/sae/sae.yaml`。修改 `cae.yaml` 使其保持一致，可以让两者在训练轮次安排的相同位置读取结果；
# 这是这组模型唯一保持一致的维度，但如引言所述，这并不会使它们成为受控比较。请注意所选的修改方式：预设由所有声明了 `sae` 的案例研究共用，
# 因此编辑它会改变所有这些案例研究的训练身份；而在 `config/setup.yaml` 的 `modeling.latent_factors.model_kwargs.sae` 下设置数值，只会改变本案例研究。
# 无论哪种方式，结果都会作为新行登记在旧行旁，而非替换旧结果。为本次运行设置专属的 `population_name`：一个名称永久对应一组成员，拿它指代另一组成员会报错。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明了其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签和训练轮次检查点对应一行，数据从登记表中读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测对基金排序，
# 再按基金随后实现的收益排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数，并决定哪些行可以相互比较。如果网络趋于在某个日期对每只基金都预测几乎相同的数值，该日期就没有
# 可供排序的差异，会从平均值中剔除；因此，该检查点的 `ic_mean` 是在与相邻行不同的样本上取平均。`full_coverage` 标记在该标签所有可用日期上都完成
# 测量的行，下方曲线图只使用这些行。**覆盖率在每个标签内部判断**，因为 21 日远期收益比 5 日远期收益更早耗尽前瞻窗口；若使用一个全局最大值，
# 就会因为与模型毫无关系的原因，将整个 21 日网格标为不完整。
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
    raise RuntimeError("a partial SAE prediction set cannot pass to backtesting")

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
# 每条线跟踪一个标签的样本外 IC 随训练轮次增加而变化，并使用与 [`11c`](11c_conditional_autoencoder.ipynb) 相同的训练安排坐标轴。
#
# 一条先升后降的曲线有一个内部最优点：网络起初仍在学习，随后开始拟合训练窗口，代价是验证折上的表现下降。一条没有趋势、只在 0 附近游走的曲线
# 则从一开始就没有可学到的规律，其最高点只是噪声恰好达到峰值的位置。这两种曲线都可能产生看起来不错的最大值，因此不能按这个最大值评判检查点；
# 这也是发布全部 10 个检查点，而非只发布其中最佳者的原因。
#
# 每个标签单独占一个面板，并使用各自的纵轴尺度；若共用坐标轴，一个确有可学习内容的期限和一个没有可学习内容的期限会被平均到一条难以区分的带状区域中。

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
# 目录中的每一行都是整个验证期的一个数值，其背后的八折分别在不同训练窗口上训练，并在不同年份评分。下方表格根据一个检查点的已发布预测重新计算
# 各折的平均 IC，从而可以将各折对同一模型的分歧与上方曲线中不同检查点之间的差异进行比较。
#
# 此处展示训练安排中的最后一个检查点。它只是训练停止的位置，不是经过选择的结果：如果在 `ic_mean` 最高的检查点读取这八个数值，并将它们作为模型结果
# 报告，就会造成事后选择；本 notebook 发布全部 10 个检查点正是为了避免这种做法。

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
        f"{label} at epoch {last_checkpoint}: mean {ic.mean():+.4f}, "
        f"{spread}, "
        f"{(ic < 0).sum()} of {ic.len()} folds negative"
    )

by_fold[panel_labels[0]]

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **该成员的排名。**在声明的训练安排结束时，该模型系列的验证 IC 均值如下：
#
# | | `fwd_ret_21d` | `fwd_ret_5d` |
# |---|---|---|
# | [`11c`](11c_conditional_autoencoder.ipynb) cae | +0.072 | +0.046 |
# | [`11b_ipca`](11b_ipca.ipynb) ipca | +0.041 | +0.035 |
# | [`11d`](11d_stochastic_discount_factor.ipynb) sdf | +0.037 | +0.024 |
# | [`11a_pca`](11a_pca.ipynb) pca | -0.033 | +0.010 |
# | 本 notebook，sae | +0.029 | -0.002 |
#
# 因此，该成员在主标签上五个模型中排第四，在五日标签上排第五。三个**有条件**的因子模型在两个标签上都排在它之前。在主标签上低于它的唯一成员
# `11a_pca`，是不读取 71 个特征列中任何一列的无条件基线；而在五日标签上，该基线也排在它之前。一个具有 96 单元表示层和四个隐藏层的神经网络，
# 在两个期限上都没有胜过对收益面板进行奇异值分解；而这正是该模型系列纳入基线后应当能够发现的结果。
#
# **这些结果能说明什么、不能说明什么。**两个标签上排在它之前的三个成员都假设存在因子结构，而本模型没有；这是值得指出的区别，但并非唯一的区别：
# 正如引言所述，这个网络更深、更宽、正则化方式不同，学习率只有 `11c` 的十分之一。因此，这个排序是这五个模型在此面板上的实际结果，与因子结构具有
# 价值的说法一致；但它不是对这种结构价值大小的测量，也无法通过计算分数差值来得到该测量。若要隔离这一点，需要固定架构、只切换优化目标进行一次运行，
# 而 `case_studies/config/` 当前没有声明这样的配置。
#
# **两个标签的表现不同，这一点在曲线上很明显。**主标签的十个检查点从第 5 轮的 -0.000 变化到第 50 轮的 +0.029，最高值出现在最后一个检查点。
# 这是观察到的最大值，却不能证明模型仍在持续学习：曲线从第 10 轮到第 15 轮有所下降，从第 40 轮到第 45 轮也有所下降；第 50 轮只比第 40 轮高
# 0.0003，而折间标准差为 0.089。这里没有任何内容能确定最佳停止点，也不能证明再训练 50 轮会有额外收益。五日标签的最高检查点为第 10 轮的 +0.007，
# 从第 15 轮开始的每个检查点都是负值，最终为 -0.002。在一套声明的训练安排下，一个标签的平均值为正，另一个不是；因此，训练安排按估计器声明，而非按标签
# 声明，并且两个标签都分别发布结果，而非合并成一个总结值。
#
# **检查点曲线不能证明哪个训练轮次最佳。**主标签的十个检查点首尾 IC 相差 0.029。最后一个检查点背后的八个逐折 IC——-0.045、-0.060、+0.128、
# +0.053、+0.101、-0.037、+0.149、-0.059——折间标准差为 0.089，是该跨度的 3 倍；八折中有四折为负。此表无法区分值得停止训练的轮次和恰好在八折上
# 得分较好的轮次，因此发布全部十个检查点，而非只发布一个；下游也不得依据验证 IC 从中选择。
#
# **没有检查点的覆盖率落后于其他检查点。**主标签的每一行 `ic_n_days` 都是 1,995，五日标签的每一行都是 2,011，因此所有 20 个已发布模型的
# `full_coverage` 都为 true。这只能说明没有检查点漏掉同伴保留的日期，而这正是该标记要捕捉的失效情况：如果网络趋于在某个日期对每只基金都预测几乎相同的
# 数值，该日期就没有可供排序的差异，并会从该行的平均值中剔除。这并不能证明该计数等于标签提供的全部日期，因为这里比较的是本次运行中的检查点彼此之间，
# 而非与已解析的验证样本比较。
#
# **已知局限。**架构、瓶颈层宽度和训练安排都在 `case_studies/config/sae/sae.yaml` 及运行器默认值中声明，而非通过搜索得到；因此这里说明的只是该网络的
# 实际表现，并未证明它就是正确选择。训练在第 50 轮停止，但这不代表任何分析证明应当在此停止；主标签的检查点曲线是非单调的，而非因为训练安排提前截断。
# 折间分散程度为 0.089，均值为 0.029，因此主标签的结果体现在平均值上，而非任何单折的可信度上。面板从第一折的 96 只基金缩小到最后一折的 90 只。
# 这里发布的结果是在 CUDA 上得到的；读者若在 CPU 上重新拟合，会得到另一个身份并列登记，而非相同数值。此外，案例研究进行到这里时，本 notebook 中的每个
# 数值都来自已经被反复查看过许多次的验证折。

# %% [markdown]
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 会检查五个成员对已声明菜单的覆盖情况；[`12_causal_dml`](12_causal_dml.ipynb) 会检验动量信号
# 是否具有稳定的因果解释；[`13_model_analysis`](13_model_analysis.ipynb) 则会在完整模型群体齐备后，将该模型系列与其他所有系列进行比较。
