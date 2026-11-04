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
# <a id="firm-characteristics-pricing-the-cross-section-instead-of-forecasting-it"></a>
#
# # 公司特征：为横截面定价，而非预测横截面
#
# [`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 共用两阶段结构：先估计因子表示，再应用该表示。**随机贴现因子（SDF）**模型没有这样的拆分。它不以预测目标为依据，而是从无套利条件直接学习一个对象——为每个公司月份赋予权重，使横截面组合能够正确地为其他所有资产定价——因此完全不存在交给第二阶段使用的因子收益历史。
#
# 它要最小化的条件是：每种资产的收益经 SDF 贴现后，期望值应为零。展开来看，这是一组矩条件。模型有三个动态部分，分阶段拟合：无条件阶段确定 SDF 权重；条件阶段允许权重取决于各公司的特征和市场状态；矩网络则寻找当前 SDF 定价误差最大的测试资产，使拟合过程具有对抗性，而非普通最小二乘问题。
#
# **预测是附带产物，这正是将本笔记本与前两个笔记本对照阅读的意义。** 此处某公司的预测收益，是拟合出的定价对象所推导出的应得收益，而不是拟合过程被要求准确预测的目标。因此，模型定价准确但排序较差并不矛盾；下方 IC 衡量的是排序，而优化目标针对的是定价。
#
# **宏观背景只在此处进入该模型家族。** `config/setup.yaml` 在 `modeling.latent_factors.macro_series` 下声明了 11 条未经修订的日度利率和波动率序列，并设置一天的可用性滞后。只有未经修订的序列才符合要求：已定稿的季度数据并非决策时点任何人能够读到的数据；这一天的滞后则可阻止同一收盘时点的观测进入基于该收盘时点作出的预测。
#
# **学习目标**
#
# - 区分定价目标和预测目标，并说明各自优化的内容。
# - 阅读跨训练阶段累计轮数的检查点布局，而非将轮数视为单一阶段内的编号。
# - 理解为何宏观输入的时点约束属于数据决策，而非建模偏好。
#
# **书中对应内容**：第 14 章第 14.7 节（随机贴现因子和监督自编码器模型）。第 6 章第 6.7 节（搜索核算和运行日志）介绍了本笔记本写入的运行日志。
#
# **前置内容**：[`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`08_latent_factors`](08_latent_factors.ipynb)，以及本模型所舍弃的两阶段模型 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb)。
#
# **写入内容**：每个标签运行一次训练；每个标签的每个轮数检查点都会生成一个完整验证集预测集。记录写入 `run_log/registry.db`，文件保存在 `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的总体。该家族分散在四个笔记本中，因此每个笔记本各自发布一个总体，而不是共用一个总体。
# [`11_backtest`](11_backtest.ipynb) 会读取这些结果，并按验证集回测夏普比率进行筛选。
# **筛选在该笔记本中进行，不在此处进行**；检查点也是筛选内容的一部分。

# %%
"""拟合已声明的公司特征随机贴现因子总体。"""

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

MODEL_NAME = "sdf"

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签范围与配置声明
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会拟合；这里三个标签都作了该声明：`fwd_ret_1m` 和 `fwd_ret_1m_win`，后者是按各月横截面自身的尾部裁剪后的同一收益；以及将该收益转换为类别的 `fwd_class_1m`。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/sdf/sdf.yaml` 为每个阶段分别声明训练轮数预算，而不是为整个模型声明一个预算；检查点布局由这些预算共同确定。无条件阶段运行 `n_epochs_unc` 轮，随后条件阶段再运行 `n_epochs_cond` 轮，因此检查点编号是**跨阶段累计的**：第一个检查点位于无条件阶段结束处，之后每个检查点都在此基础上对应条件阶段中的某个位置。若把检查点值理解为单次训练中的轮数，就会误判它们彼此之间的位置。
#
# `checkpoint_epochs` 列出要保存状态的具体轮数，而非保存间隔，因为各阶段长度不同，按间隔保存会使各阶段的检查点位置不同。此案例通过 `config/setup.yaml` 中的 `model_kwargs.sdf` 缩小该列表。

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
# 规划阶段读取标签和特征文件，加载已声明的宏观序列并应用滞后，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合必须预测的准确行集，并推导全部训练和预测身份；整个过程不会拟合模型。需检查四项内容：
#
# - **各行的 `feature_count` 和 `eligible_rows` 一致。** 若某行不同，就表示该标签是在与其他标签不同的样本上测量的。
# - **各行的 `folds` 相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 建立的滚动前推拆分数量。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不应包含 2016 年留出期末尾的数据。
# - **`checkpoints` 表示每个标签会在哪些训练状态发布预测**，对应上方所述的累计轮数。
#
# 宏观面板不会计入 `feature_count`。它不是逐公司的特征，而是作为 SDF 权重可依赖的市场状态进入条件阶段；其摘要会写入训练身份，因此不同数据版本对应不同计算。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="08c_stochastic_discount_factor",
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
        "the plan does not match the loaded stochastic discount-factor menu; "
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
# 1. 取出属于该折训练窗口的公司月份，以及日期落在每个月当日或之前的宏观观测；
# 2. 拟合无条件阶段：SDF 权重不随市场状态变化，训练目标是使贴现后的收益定价为零；
# 3. 在此基础上拟合条件阶段：允许权重依赖各公司的特征和宏观状态，并与矩网络交替训练；矩网络会寻找当前 SDF 定价误差最大的投资组合；
# 4. 在每个已声明检查点保存拟合状态，并基于每个状态生成验证集中各公司月份的隐含收益。
#
# 第 4 步使一次拟合可以产生多个结果。每折预测会按检查点拼接成一个覆盖整个验证期的序列；每个序列都会作为独立登记的预测集，并具有自己的身份。此处不会从中进行选择。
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
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_1m"], config_names=["sdf"])
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-sdf-v1")
# ```
#
# 各阶段预算和检查点列表在 `case_studies/config/sdf/sdf.yaml` 中声明，并由 `config/setup.yaml` 中的 `model_kwargs.sdf` 针对此案例缩小范围；宏观序列及其可用性滞后也在该文件中声明。任一项修改都会改变此配置的身份，因此结果会登记为旧记录旁边的新行，而非替换旧记录。
# 其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签和每个轮数检查点各对应一行。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名之间的相关性，再对验证期内的月度相关系数取平均。它衡量的是排序，而非此模型拟合时的定价目标。
#
# **下方每项计数和汇总都以 `(label, checkpoint_value)` 为键。** 只按检查点分组会跨目标取平均；只按标签分组则会合并检查点编号所承载的阶段结构。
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
    raise RuntimeError("a partial stochastic discount-factor checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every checkpoint must name the cumulative epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主标签，它会排在首位。若子集运行排除了主标签，就按实际拟合的标签排列面板，而不会依据一个并不存在的标签排序。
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
# <a id="the-ranking-across-the-two-training-phases"></a>
#
# ### 两个训练阶段中的排序表现
#
# 每条曲线展示一个标签的样本外 IC 随累计训练轮数的变化；最左侧点是无条件阶段的结束，其右侧部分则是条件阶段对其进行细化。图中的这条边界是模型改变形式而非单纯延长训练的唯一位置，并已作出标记。
#
# 图表无法说明拟合的定价是否改善，因为纵轴衡量排序，而优化目标是定价。若曲线在阶段边界后下降，表示模型被要求改善定价时，其排序反而变差；对该模型家族而言，这是可能发生的结果，并不代表未能收敛。

# %%
curves = catalog.filter("full_coverage").sort("label", "checkpoint_value")
phase_boundary = int(curves.get_column("checkpoint_value").min())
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
fig.add_vline(
    x=phase_boundary,
    line_width=1,
    line_dash="dot",
    line_color=COLORS["copper"],
    annotation_text="conditional stage begins",
    annotation_position="top right",
)
fig.update_xaxes(title_text="Cumulative training epochs across both phases")
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_layout(
    title="A pricing objective is not asked to rank, and the path shows it",
    height=460,
    width=900,
    margin=dict(t=90),
    legend=dict(title_text="Label"),
)
# 各曲线在阶段边界之后朝哪个方向变化，是当前数据框中的事实；因此替代文本会读取实际变化，而不预言下一次运行可能无法复现的曲线形状。
moves = (
    curves.group_by("label")
    .agg(
        at_boundary=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        at_end=pl.col("ic_mean").sort_by("checkpoint_value").last(),
    )
    .sort("label")
)
move_text = "; ".join(
    f"{row['label']} {'rises' if row['at_end'] > row['at_boundary'] else 'falls'} across the "
    "conditional stage"
    for row in moves.iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against cumulative training epochs, one "
    "line per label with a marker at each declared checkpoint: the primary target in dark navy and "
    "the two variants in slate, over a dashed zero line, with a dotted copper vertical line where "
    f"the conditional stage begins. Counted from the frame: {move_text}.",
)

# %% [markdown]
# <a id="how-much-the-stopping-point-is-worth"></a>
#
# ### 停止点有多大影响
#
# 下方数据框将每个标签在自身各检查点上的 IC 范围，与最终检查点时不同标签之间的差异作比较。这个比较用于判断停止点是否值得谨慎选择，还是差异可能来自噪声；两侧都在同一模型内计算，因此比较没有混入模型之间的差异。

# %% tags=["results"]
final_epoch = int(curves.get_column("checkpoint_value").max())
checkpoint_vs_label = (
    curves.group_by("label")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_at_boundary=pl.col("ic_mean")
        .filter(pl.col("checkpoint_value") == phase_boundary)
        .first(),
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
print(f"unconditional stage ends at epoch {phase_boundary}; last checkpoint is {final_epoch}")
print(f"spread across labels at the last checkpoint: {across_labels:.4f}")
checkpoint_vs_label

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读要点
#
# **此处优化的目标与此处报告的指标不同；二者的差距正是要说明的问题，而非缺陷。** 模型在无套利条件下最小化定价误差；`ic_mean` 衡量隐含收益能否正确排列横截面。两者可能同向变化，但并非必然如此。若将较低的 IC 解读为模型失败，就是用模型从未接收过的目标来评判它；若将较高的 IC 解读为定价正确的证据，也是在犯相反方向的同一错误。
#
# **与前两个笔记本的关系。**
# [`08a_ipca`](08a_ipca.ipynb) 和 [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) 都会先估计因子表示再应用它，二者唯一的差别是从特征到暴露的映射是否为线性。本模型没有两阶段拆分：它直接学习定价对象，并由此导出预测。因此，这三个模型并非同一条轴上的三个点，该家族的四个成员更适合视为两组配对模型。
#
# **宏观约束是数据决策，也会降低覆盖率。** 只有未经修订的日度序列符合要求，因此大多数已发布的宏观汇总数据都被排除；一天的可用性滞后也排除了同一收盘时点读取数据。这两项约束使条件阶段使用的状态变量确实是读者在决策日期能够观测到的信息。若使用修订后的季度数据作为条件变量，模型结果可能更好看，但那就不是预测。
#
# **上述内容都没有进行模型筛选。** IC 衡量的是预测能否正确排列公司，而不是基于预测交易的策略扣除成本和换手影响后能否盈利。模型按 [`11_backtest`](11_backtest.ipynb) 中的验证集回测夏普比率进行筛选，检查点也是筛选内容的一部分。
#
# **已知局限。** 各阶段预算、检查点列表、因子数和网络宽度都是声明的，而不是通过选择确定的；本笔记本不会在这些参数上搜索。与最小二乘问题不同，对抗式矩网络会使拟合结果对自身的优化路径敏感；因此，即使随机种子相同，线程数不同的两次运行也不保证达到完全一致的精度。运行时配置因此被纳入训练身份。IC 是月度秩相关的平均值，没有针对序列相关性作调整，所以 `ic_t` 是诊断指标，而非检验统计量。等到案例研究运行至本笔记本时，所有指标都已基于验证折被多次查看。

# %% [markdown]
# **下一步**：[`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) 是另一个打破两阶段结构的成员，而且它从相反方向打破该结构：不使用定价条件或中间因子，而是直接将特征映射为前瞻收益。
