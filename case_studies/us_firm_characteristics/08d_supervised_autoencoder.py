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
# <a id="firm-characteristics-dropping-the-factor-structure-and-keeping-the-bottleneck"></a>
#
# # 公司特征：去掉因子结构，保留瓶颈
#
# 前三个笔记本都对预测的形成方式施加了结构约束。[`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 都要求预测值等于暴露乘以因子收益；[`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 则要求预测由无套利条件推导出来。**监督自编码器**不施加这两类结构。它端到端地将特征映射为前瞻收益，该家族中仅保留**瓶颈**：网络必须先将 57 项特征压缩到少数单元，再进行预测；瓶颈宽度与另外三个模型声明的 `n_factors` 相同。
#
# 因此，本笔记本要回答的问题是：发挥作用的是压缩，还是因子解释？如果仅靠瓶颈就能取得条件因子结构带来的效果，那么该结构施加的是数据并不需要的约束；如果不能，则说明该结构确实带来了收益。
#
# **它也是该家族中最接近前面章节模型的成员。** [`07_tabular_dl`](07_tabular_dl.ipynb) 同样使用网络将特征映射为收益，但没有瓶颈且架构不同，因此也值得与本笔记本对照阅读。
#
# **学习目标**
#
# - 区分潜在因子模型提出的两个主张：低维表示确实存在，以及该表示应解释为因子暴露。
# - 阅读目标函数与评价指标同属一类量的检查点路径；前一个定价模型则不同。
# - 理解为何值得发布模型家族中结构最少的成员，而不是假定结构更强的模型必然占优。
#
# **书中对应内容**：第 14 章第 14.7 节（随机贴现因子和监督自编码器模型）。第 6 章第 6.7 节（搜索核算和运行日志）介绍了本笔记本写入的运行日志。
#
# **前置内容**：[`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb)，以及本模型保留其瓶颈、但舍弃其因子结构的 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)。
#
# **写入内容**：每个标签运行一次训练；每个标签的每个轮数检查点都会生成一个完整验证集预测集。记录写入 `run_log/registry.db`，文件保存在 `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的总体。该家族分散在四个笔记本中，因此每个笔记本各自发布一个总体，而不是共用一个总体。
# [`11_backtest`](11_backtest.ipynb) 会读取这些结果，并按验证集回测夏普比率进行筛选。
# **筛选在该笔记本中进行，不在此处进行**；检查点也是筛选内容的一部分。

# %%
"""拟合已声明的公司特征监督自编码器总体。"""

import plotly.graph_objects as go
import polars as pl
import yaml

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
    run_model_population,
    supersedes_for_run,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
# 拟合所用设备。留空表示使用 config/setup.yaml 中声明的设备。
DEVICE: str = ""

MODEL_NAME = "sae"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签范围与配置声明
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会拟合；这里三个标签都作了该声明：`fwd_ret_1m` 和 `fwd_ret_1m_win`，后者是按各月横截面自身的尾部裁剪后的同一收益；以及将该收益转换为类别的 `fwd_class_1m`。在本模型中，目标比该家族的其他模型更为关键：这是唯一一个直接对目标进行拟合的成员，因此标签变化会改变整个网络的优化目标，而不只是最后阶段的评分目标。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sae/sae.yaml` 将瓶颈宽度声明为 `n_factors`，并声明训练预算和检查点间隔。预算和间隔共同决定检查点布局：每经过 `checkpoint_interval` 轮保存一次状态，直到 `n_epochs`；每个已保存状态都会成为覆盖整个验证期的已登记预测集。运行设备来自 `config/setup.yaml` 中的 `modeling.latent_factors`。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 会缩小拟合范围，而范围缩小的运行所声明的成员集合就不同于标准总体。总体一经写入便不可更改，因此这类运行必须使用自己的名称发布：否则，在新工作区中它会以标准总体名称登记不完整的快照；若完整总体已经存在，注册表则会拒绝该运行。
#
# 此处将拟合范围与本模型自身声明的行比较，而不是与完整的 `latent_factors` 目录比较。该家族分散在四个笔记本中，每个笔记本发布一个模型，因此完整目录的规模是本笔记本发布内容的四倍；若与完整目录比较，每次标准运行都会被误报为范围缩小。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 设备是第二个会使运行偏离已声明总体的因素，而且它不是结果旁的附注：同一网络在 GPU 和 CPU 上训练时，累加顺序不同，最终得到的权重也不同，因此二者属于不同计算并有不同身份。`config/setup.yaml` 在 `modeling.latent_factors` 下声明该家族发布时使用的设备；若机器没有该设备，运行器会拒绝运行，而不会退回到另一设备。没有 NVIDIA 显卡的读者可传入 `DEVICE="cpu"`，并使用自己的 `POPULATION_NAME`。

# %%
setup = yaml.safe_load(
    (get_case_study_dir("us_firm_characteristics") / "config" / "setup.yaml").read_text()
)
PUBLISHED_DEVICE = str(setup["modeling"]["latent_factors"]["device"])
device = DEVICE or PUBLISHED_DEVICE

if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r} rather than the declared {PUBLISHED_DEVICE!r}, so "
        "it cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 规划阶段读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合必须预测的准确行集，并推导全部训练和预测身份；整个过程不会拟合模型。需检查四项内容：
#
# - **各行的 `feature_count` 和 `eligible_rows` 一致。** 若某行不同，就表示该标签是在与其他标签不同的样本上测量的。
# - **各行的 `folds` 相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 建立的滚动前推拆分数量。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不应包含 2016 年留出期末尾的数据。
# - **`checkpoints` 表示每个标签会在哪些训练状态发布预测。** 将其乘以行数，即可得到本笔记本生成的候选模型数量。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08d_supervised_autoencoder",
)
plan = plan_models(study, requests=requests)

planned_model_plan(plan).select(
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
# 规划结果也会显示总体是否不完整。若运行拟合的标签少于菜单声明的数量，或发布的检查点少于配置声明的数量，它仍会打印 IC 表并登记已有行，但不会提示缺少了标签或检查点。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded supervised-autoencoder menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")
print(f"{len(plan.expected_training_hashes)} training identities")
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 会运行所有已规划请求。对于每个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出属于该折训练窗口的公司月份；
# 2. 按声明的轮数训练网络，使特征经过瓶颈后输出前瞻收益；训练期间会在每个检查点保存拟合状态；
# 3. 将每个已保存状态应用到验证月份的特征上，生成预测收益。
#
# 第 3 步使一次拟合可以产生多个结果。每折预测会按检查点拼接成一个覆盖整个验证期的序列；每个序列都会作为独立登记的预测集，并具有自己的身份。此处不会从中进行选择。
#
# **本笔记本传入的是计划，而非已解析请求；对于此模型家族，这会影响计划表能展示什么，不会改变拟合顺序。** 线性、提升树和 TabM 适配器都提供批量运行器，可为多个配置准备同一组折；潜在因子适配器没有批量运行器，因此无论走哪条路径，每个请求都会单独拟合。此处也没有可供批量运行器共享的内容：本笔记本针对三个标签发布一个模型，而每个标签对应不同的行集。传入计划需要付出的代价是 `eligible_entities`，因为该列需要资格判定键本身；上方的 `eligible_rows` 会随股票池变化，因此仍保留对该列的检查。
#
# **该调用发布的是一个总体**：在首次拟合前就写下一个有名称且不可变的预测集列表。此后每个成员都必须存在且完整，下游比较才能有明确的定义。

# %%
population_name = POPULATION_NAME or f"us_firm_characteristics-{MODEL_NAME}-validation-v1"
# 声明的替代哈希只有在此名称已有一个版本时才有意义。预览运行、读者首次在空的 `run_log/` 上执行标准运行，以及使用调用方指定的 `POPULATION_NAME` 运行，都不应传入该哈希；若仍传入，`OfficialPopulation.create` 会拒绝写入。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=supersedes
)

print(f"{len(execution.runs)} configurations, fitted or served from the registry")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 不作更改地重新运行此笔记本，只需花费读取数据的时间。所有身份都会从输入重新推导；注册表中已有匹配行，运行器会返回已存储的结果，而不重新拟合。
#
# **上方没有折数统计；如实反映现状就是不显示折数，而不是遗漏。** [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 会分别打印拟合的折数和从注册表读取的折数，因为线性与 GBM 运行器无论走哪条路径，都会记录 `fitted_folds` 和 `reused_folds`。潜在因子运行器两者都不记录——其结果完全不含诊断信息，因此每次运行只有状态和训练哈希这两个键。若在此处打印两个零，就等于声称所有折都来自缓存，这与“没有记录”恰好相反。
#
# [`07_tabular_dl`](07_tabular_dl.ipynb) 介于两者之间，并会在运行时说明这一点。它的运行器在拟合时记录折数；若从注册表读取整个配置，则不记录折数。因此重新运行时，它会报告有多少次运行记录了折数，而不会打印它从未获得的拆分信息。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行记录，可在工作区中打开研究；该工作区使用自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["sae"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sae-v1")
# ```
#
# 瓶颈宽度、训练预算和检查点间隔都在 `case_studies/config/sae/sae.yaml` 中声明。每项修改都会改变此配置的身份——间隔与预算同样会改变身份，因为它决定了哪些状态存在——因此结果会登记为旧记录旁边的新行，而非替换旧记录。
# 其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签和每个轮数检查点各对应一行。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名之间的相关性，再对验证期内的月度相关系数取平均。
#
# **下方每项计数和汇总都以 `(label, checkpoint_value)` 为键。** 只按检查点分组会跨目标取平均；只按标签分组则会合并本笔记本要展示的训练过程。
#
# 发布的目录会与拟合前规划的总体核对，而不是与目录自身的行数核对；否则，丢失成员的运行只会报告一张更短的表，不会指出其他问题。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    pl.col("direction_label").alias("auc_scored_against"),
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "checkpoint_value"])

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial supervised-autoencoder checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every checkpoint must name the epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，它会排在首位。若子集运行排除了主标签，就按实际拟合的标签排序，而不会依据一个并不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select(
    "label",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练量会带来什么
#
# 每条曲线展示某个标签的样本外 IC 如何随训练轮数增加而变化；需要观察的是曲线在哪一点达到最高值。
#
# 这是该家族中唯一一个目标函数和此处纵轴衡量同类量的成员——网络直接以收益为拟合目标，并按收益排序能力评分。因此，若曲线转而下降，通常意味着模型开始拟合训练窗口；而 [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) 因其结构而存在目标与指标不一致的问题。正因如此，这是该家族中最容易解读的检查点路径，也适合作为比较其他模型的基准。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
fig = go.Figure()
for label in panel_labels:
    series = curves.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=f"{label} ({'primary' if label == primary else 'variant'})",
            line=dict(
                color=COLORS["blue"] if label == primary else COLORS["slate"],
                width=2 if label == primary else 1.5,
            ),
            marker=dict(size=6),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_xaxes(title_text="Training epochs completed")
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_layout(
    title="Fitting the return directly makes the training path readable",
    height=460,
    width=900,
    margin=dict(t=90),
    legend=dict(title_text="Label"),
)
# 每条曲线的峰值位置是当前数据框中的事实，因此替代文本会统计该位置，而不预言下一次运行可能无法复现的曲线形状。
peaks = (
    curves.group_by("label")
    .agg(
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .sort("label")
)
peak_text = "; ".join(
    f"{row['label']} peaks at epoch {row['peak_checkpoint']} of "
    f"{row['first_checkpoint']} to {row['last_checkpoint']}"
    for row in peaks.iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epochs completed, one "
    "line per label with a marker at each declared checkpoint: the primary target in dark navy and "
    f"the two variants in slate, over a dashed zero line. Counted from the frame: {peak_text}.",
)

# %% [markdown]
# <a id="how-much-the-stopping-point-is-worth"></a>
#
# ### 停止点有多大影响
#
# 下方数据框将每个标签在自身各检查点上的 IC 范围，与固定训练量下不同标签之间的差异作比较。这个比较用于判断停止点是否值得谨慎选择，还是差异可能来自噪声；两侧都在同一模型内计算，因此比较没有混入模型之间的差异。

# %% tags=["results"]
final_epoch = int(curves.get_column("checkpoint_value").max())
checkpoint_vs_label = (
    curves.group_by("label")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_epoch).first(),
        scored_months=pl.col("ic_n_days").max(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("label")
)
across_labels = float(
    checkpoint_vs_label.get_column("ic_final").max()
    - checkpoint_vs_label.get_column("ic_final").min()
)
print(f"compared at {final_epoch} epochs; spread across labels there: {across_labels:.4f}")
checkpoint_vs_label

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读要点
#
# **该模型是这个家族的对照模型，因此要发布它，而不是预先假定它会表现较差。** 它保留瓶颈，并去掉其他结构：没有条件因子结构，也没有定价条件。因此，将它与使用相同类型神经网络、瓶颈宽度也相同的 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 对照，可以分离出因子结构在这组数据上的价值。结构化模型若未能胜过自身的非结构化对照，就没有证明该结构的价值。
#
# **四个成员分为两组，而非一条轴上的四个点。**
# [`08a_ipca`](08a_ipca.ipynb) 和 `08b` 是两阶段模型，区别在于载荷映射是否线性。`08c` 和本模型则从相反方向打破两阶段结构：一个直接定价，一个直接预测。若用一个数值给四个模型统一排名，就会掩盖这些区别；这也是为何排名应在 [`10_model_analysis`](10_model_analysis.ipynb) 中结合完整总体进行，而不是在此处进行。
#
# **瓶颈是此处保留的唯一潜在因子假设，而且这是一个实质性假设。** 强制将 57 项特征压缩到少量单元，等于主张其中有用信息是低维的。这一点可以检验——加宽瓶颈再观察即可——但此处不作检验，因为瓶颈宽度是声明项，而本流程正是为了避免搜索验证集 IC。
#
# **上述内容都没有进行模型筛选。** IC 衡量的是预测能否正确排列公司，而不是基于预测交易的策略扣除成本和换手影响后能否盈利。模型按 [`11_backtest`](11_backtest.ipynb) 中的验证集回测夏普比率进行筛选，检查点也是筛选内容的一部分。
#
# **已知局限。** 瓶颈宽度、训练预算、检查点间隔和网络结构都是声明的，而非通过选择确定。直接拟合收益意味着此模型继承了 [`06_gbm`](06_gbm.ipynb) 所指出的标签分布问题：个股月度横截面具有厚尾，而平方误差目标会被秩相关并不在意的那些观测牵引；这也是需要对照 `fwd_ret_1m` 和 `fwd_ret_1m_win` 两行结果的原因之一。IC 是月度秩相关的平均值，没有针对序列相关性作调整，因此 `ic_t` 是诊断指标，而非检验统计量。等到案例研究运行至本笔记本时，所有指标都已基于验证折被多次查看。

# %% [markdown]
# **下一步**：[`09_causal_dml`](09_causal_dml.ipynb) 完全停止预测，并对同一面板提出另一个问题：控制其他特征后，单个特征对前瞻收益的影响是什么？这不是该模型家族中任何模型所估计的内容。
