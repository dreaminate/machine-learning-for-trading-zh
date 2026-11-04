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
# <a id="option-analytics-letting-the-option-surface-choose-the-exposures"></a>
#
# # 期权分析：让期权曲面决定暴露
#
# [`11a_pca`](11a_pca.ipynb) 对已实现收益面板进行分解，除此之外不使用任何信息。它是对照组，而本 notebook 是第一个与之比较的模型。
#
# **Instrumented PCA 保留因子结构，并以特征为条件估计暴露。**PCA 根据每只股票自身的收益历史估计其载荷；IPCA 则要求每只股票的暴露是*该股票当日期权曲面特征*的线性函数——包括隐含波动率、看跌与看涨期权之间的偏度、期限结构斜率、隐含方差与已实现方差之间的差距——并将该映射与因子收益一同拟合。所有股票、所有日期共用同一组映射系数，因此它是在整个面板上估计，而非每次只用一个横截面。
#
# 由此带来两点，也是应将本 notebook 与 [`11a_pca`](11a_pca.ipynb) 对照阅读、而非单独阅读的原因。
#
# - **特征终于进入了因子结构。**在 PCA 中，特征完全没有发挥作用。两本 notebook 之间的差距衡量了以期权曲面为条件带来的效果，而不是预先假定这一效果；两边使用相同的折、因子数量和评分方式——但样本并不相同，原因见下一点。因此，第 5 节将这一差距视为边界，而非估计值。
# - **面板不再必须保持平衡。**PCA 要求某只股票在整个训练窗口中保持同一身份，并具有可用的收益历史。IPCA 只要求股票在某个日期有特征，因为暴露是根据这些特征计算出来的，而不是从它过去的收益中估计。在成员不断变化的股票池中，这意味着可以定价某个标的，而不是将它剔除。
#
# **没有训练轮次的模型仍然有检查点。**`config/ipca/ipca.yaml` 声明 `checkpoint_interval: 0`，因为 IPCA 通过交替最小二乘拟合至收敛，而不是按训练轮数训练：每折生成一个拟合后的映射和一组预测。因此，下方计划只显示一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb) 显示八个；这是估计器的属性，并非缩减了设置。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明以特征为条件估计暴露，与从收益历史估计暴露相比，有何不同。
# - 解释为何 IPCA 能处理不平衡面板，而 PCA 不能。
# - 说明交替最小二乘在此处收敛意味着什么，以及它未收敛时共享运行器会如何处理。
# - 阅读针对每个已声明标签发布的模型群组，而不是只针对交易标签发布的群组。
#
# **书中参考**：第 14 章第 14.5 节（用高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍了该模型族；[`11a_pca`](11a_pca.ipynb) 是本 notebook 的未条件化对照基线。
#
# **写出内容**：每个标签对应一次训练运行和一套完整验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入以该模型命名的模型群组。模型族拆分到五个 notebook 中，因此每个 notebook 发布自己的模型群组，而不是共享同一个群组。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 则依据验证回测夏普率进行选择。**选择在该 notebook 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析 IPCA 模型群组。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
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

MODEL_NAME = "ipca"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11b_ipca",
)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 选择哪些标签，以及配置说明了什么
#
# 训练菜单中声明了 `latent_factors:` 的每个标签都会被拟合；下方单元格会读取实际有哪些标签，而不在此写死一个标签数，因为模型族一旦声明第六个标签，这个数字就会过时。名称的含义需要由文字说明：`fwd_ret_5d` 是决策日期之后五个交易日的股票总收益；`fwd_ret_10d` 是相同定义下十个交易日的收益；`fwd_ret_risk_adj_5d` 则是五日收益除以其自身离散程度的度量。只声明在线性和梯度提升菜单中的 `fwd_dir_*` 分类标签在此缺席，而非被筛除。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/ipca/ipca.yaml` 声明了 `n_factors`（要提取的共同因子数量），并按上文所述设置 `checkpoint_interval: 0`。`config/setup.yaml` 还在 `modeling.latent_factors.model_kwargs.ipca` 下增加三项：`max_iter`（交替最小二乘的迭代预算），以及分别施加于两个最小二乘步骤的惩罚系数 `factor_ridge` 和 `gamma_ridge`。
#
# 读取顺序很重要，因为同一个值可能被声明两次。`config/setup.yaml` 对已声明的键优先，预设文件提供其余值；只有两者都未声明时才会使用内置默认值。这里，setup 声明迭代与 ridge 设置，预设文件声明 `n_factors`，因此不存在冲突。缩减运行可通过 `PREVIEW_REDUCTIONS` 覆盖其中任一项；缩减值会成为预览身份的一部分，而非静默更改——这对本模型尤其重要，第 3 节会说明原因。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs

# %% [markdown]
# `LABELS` 会缩小拟合范围，因此缩减运行声明的成员集与规范模型群组不同。模型群组一经写出便不可变，所以此类运行必须使用自己的名称发布：否则在全新工作区中会将不完整快照登记为规范群组；若完整群组已存在，注册表则会拒绝写入。
#
# 此处的比较对象是该模型自身声明的行，而不是整个 `latent_factors` 目录。该模型族拆分到五个 notebook 中，每个 notebook 发布一个模型，因此完整目录的规模是本 notebook 所发布内容的五倍；若与完整目录比较，每次规范运行都会被报告为缩减运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs-and-why-it-is-not-the-familys-device"></a>
#
# ### 本模型运行在哪个设备上，以及为何不用模型族的设备
#
# `config/setup.yaml` 为潜在因子模型族声明了 CUDA，这适用于其中三个神经网络模型。IPCA 不属于这三种模型：`run_ipca_fold` 在面板上执行交替最小二乘，使用 numpy 和 scipy，完全不接收设备参数。不过，设备属于哈希计算身份的一部分，而非附在计算旁的来源信息；若沿用模型族的设备设置，就会记录一项实际没有发生的计算，并使该模型群组的身份取决于机器是否有 GPU。因此此处单独声明设备；若改用其他设备运行，必须使用自己的名称发布。

# %%
PUBLISHED_DEVICE = "cpu"
overrides = {"device": PUBLISHED_DEVICE}
print(f"training device: {PUBLISHED_DEVICE}")

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单条目会命名估计器并给出因子数量，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时具有收益和标签。**计划**会查明所有这些信息，以及每个训练和预测身份，而不进行拟合。需要核对四项：
#
# - **各行的 `feature_count` 和 `eligible_rows` 相同。**若某行不同，就表示该标签在与相邻行不同的样本上评估。*不同标签之间*这些值会不同，因为十日远期窗口比五日窗口更早结束。
# - **所有行的 `folds` 相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**，且不包含 2021 年留出期末端。
# - **`checkpoints` 为 1**，原因如上方配置所述。
#
# `feature_count` 在此处的含义与 [`11a_pca`](11a_pca.ipynb) 中不同。在 PCA 中，它只是请求的一个属性，拟合过程会忽略它，因为收益面板分解不使用任何特征列。这里每一列特征都是工具变量：从特征到暴露的映射中，每个因子对每列特征都有一个系数，因此 `feature_count` 乘以 `n_factors` 就是待估参数的规模；判断面板能否识别这些参数时，应将该数值与 `eligible_rows` 对照。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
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
# 计划也会显示模型群组是否缺少成员。即使只拟合了少于菜单声明数量的标签，运行仍会打印 IC 表并登记已有行；它不会做的是报告这一缺口。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded IPCA menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")
print(f"{len(plan.expected_training_hashes)} training identities")
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型群组
#
# `run_model_population` 会运行每个已计划的请求。对每项请求，它遍历各折，并在每折中：
#
# 1. 取出该折训练窗口内的“股票—日期”记录，包括对应的特征和收益；
# 2. 在两个最小二乘问题之间交替迭代，直到结果不再变化：给定当前从特征到暴露的映射，求出每个日期的因子收益；给定这些因子收益，再求出映射。两个步骤都按照 `config/setup.yaml` 声明的强度加入 ridge 惩罚；
# 3. 将拟合后的映射应用于验证日期的特征，得到每只股票在该日的暴露，再乘以训练窗口的因子收益，得到预测收益。
#
# 第 3 步使其成为预测，而非分解：映射和因子收益只来自训练窗口，验证日期对二者都没有贡献。
#
# **交替最小二乘可能无法收敛；若未收敛，共享运行器会拒绝该结果。**`case_studies/utils/latent_factors/cv.py` 会收集每折的收敛标记，并在登记任何内容前报错，而不是发布来自不完整拟合的预测。作为读者，了解这一点很重要，因为失败源于数据，而非代码：该映射需要识别 `feature_count` 乘以 `n_factors` 个系数；如果某日横截面的股票数量少于这些系数，无论迭代预算多大都无法识别它们。这也是本 notebook 的 CI fixture 将 `n_factors` 调低的原因——每天只有二十来个标的，无法识别五个因子——并且该缩减会在 `PREVIEW_REDUCTIONS` 中声明，成为预览身份的一部分，而不是静默放宽检查条件。
#
# **本 notebook 传入的是 plan，而非已解析的请求；对这个模型族而言，这会改变计划表能显示什么，而不会改变拟合顺序。**线性模型、梯度提升和 TabM 适配器都提供批量运行器，可为多个配置准备一组折；潜在因子适配器没有这样的运行器，因此无论采用哪条路径，每个请求都会单独拟合。无论如何都没有可共享之处：本 notebook 针对三个标签发布同一个模型，而每个标签对应不同的行集合。传入 plan 会牺牲 `eligible_entities` 这一列的可见性，因为计算它需要资格键本身；上方的 `eligible_rows` 会随股票池变化，因此仍会执行该列原本支持的检查。
#
# **该调用发布的是一个模型群组**：具名且不可变的预测集列表，会在首次拟合前写定。此后其中每个成员都必须存在且完整，这样下游比较才有明确的对象。


# %%
def catalog_labels(execution) -> int:
    """本次执行发布的不同标签数量，根据其目录行读取。"""
    return execution.catalog_rows.get_column("label").n_unique()


population_name = POPULATION_NAME or f"sp500_equity_option_analytics-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

# 不报告逐折计数：该模型族的运行器不提供此类计数；若显示两个零，会被误读为拟合失败。
print(f"{len(execution.runs)} training runs across {catalog_labels(execution)} labels")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 并非零。每个身份都会根据输入重新推导；注册表中已有匹配的行，因此运行器会返回已存储的结果，而不会重新拟合——所以不作修改地重跑本 notebook，成本只有读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行，请在工作区中打开该研究；工作区会有自己的注册表和产物，并读取相同的标签与特征：
#
# ```python
# study = open_study("sp500_equity_option_analytics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "latent_factors", labels=["fwd_ret_5d"], config_names=["pca"]
# )
# requests = model_requests(study, configs, overrides={"device": "cpu"})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-pca-v1")
# ```
#
# 若要更改自定义运行的因子数量，可编辑 `case_studies/config/pca/pca.yaml`；或者，`n_factors` 可仅针对本案例研究在 `modeling.latent_factors.model_kwargs.pca` 项下声明，具体写入 `config/setup.yaml`。请注意选择哪种方式：所有声明了 `pca` 的案例研究共用这一预设，因此编辑它会改变它们的训练身份。无论采用哪种方式，结果都会作为新行登记在旧行旁边，而非替换旧行。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每行对应一个标签。**信息系数**是在单个验证日期上，按模型预测排列的股票与按这些股票随后实现的收益排列的股票之间的秩相关。
#
# `ic_mean` **按折而非按日汇总**：先分别计算每折的平均 IC，再对各折等权平均（`latent_factors/cv.py` 中的实现以及 `registry/metrics.py` 都说明了这一口径）。若各折长度不同，按折平均与合并每日数据后计算的平均值会不同；此列采用前者。
#
# `ic_n_days` 表示产生有效相关系数的验证日期数，并决定哪些行可以相互比较。`auc_scored_against` 说明 AUC 列依据什么评分：回归行本身没有类别，因此会将其作为排序信号，针对已声明的对应方向标签评分；`fwd_ret_5d` 针对 `fwd_dir_5d` 评分，`fwd_ret_10d` 针对 `fwd_dir_10d` 评分。`fwd_ret_risk_adj_5d` 没有声明对应标签，因此没有 AUC；其中的 null 表示未计算，而非零。
#
# 已发布目录会与拟合前计划的模型群组进行核对，而不是与其自身行数核对；否则，成员缺失的运行只会报告一张较短的表，不会提供其他提示。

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
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label and checkpoint must identify one prediction set")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主要标签，则该标签排在最前。若子集运行不含该标签，则按实际拟合的
# 标签排序，而不会把缺席标签排在前面。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select(
    "label",
    "task",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_t",
    "ic_n_days",
    "auc_mean_daily",
    "auc_scored_against",
)

# %% [markdown]
# <a id="one-map-three-targets"></a>
#
# ### 一个映射，三个目标
#
# 各行使用相同的特征、折、因子数量和 ridge 强度。变化的是拟合暴露时所针对的远期收益；与 [`11a_pca`](11a_pca.ipynb) 不同，PCA 的分解完全没有看到目标，而这里的目标会进入拟合。因此，这些行之间的差距说明映射本身有所不同，而不只是同一预测被按三种方式评分。
#
# `ic_t` 是这些折均值之间的 t 统计量，并非对每日序列计算的 Newey–West 统计量；注册表另行保存经过 HAC 校正的版本 `ic_t_hac`，后者才用于推断。无论采用哪种读法，它都只是诊断指标，而非选择规则：序列较短，多日收益彼此重叠会使相邻日期存在依赖，而且案例研究运行到本 notebook 时，这些折已经被反复查看多次。

# %% tags=["results"]
by_label = catalog.select(
    "label",
    "task",
    ic_mean=pl.col("ic_mean"),
    ic_t=pl.col("ic_t"),
    scored_dates=pl.col("ic_n_days"),
    # `ic_n_days` 统计 `ic_mean_daily`（按日汇总统计量）对应的天数，而不是
    # `ic_mean` 所依据的折数；下方各行按后者排序。因此，此列是
    # 附着在另一统计量排序结果上的可比性保证。保留它是因为
    # 天数不等仍会导致两行无法比较；之所以标注，是因为两者并非同一测量：
    # 注册表对 `ic_mean` 按折取均值，并单独计算每日指标，因此
    # `ic_n_days` 描述的是其中一种指标，而排序使用另一种。若要按
    # `ic_mean_daily` 排序，就需要
    # `PredictionCatalog` 携带该字段。
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max(),
).sort("ic_mean", descending=True)
by_label

# %% [markdown]
# <a id="the-same-map-against-each-target"></a>
#
# ### 用同一映射比较各个目标
#
# 每个标签对应一根柱，全部放在同一坐标轴上，主要目标排在最前。下游比较使用的就是这些柱所表示的数值；共用坐标轴是为了让柱间差距清晰可读，而不是让每个面板各自铺满坐标范围。

# %%
panel = catalog.with_columns(
    rank=pl.col("label").replace_strict(
        {label: index for index, label in enumerate(ordered_labels)}, return_dtype=pl.Int32
    )
).sort("rank")
fig = go.Figure(
    go.Bar(
        x=panel.get_column("label").to_list(),
        y=panel.get_column("ic_mean").to_list(),
        marker_color=[
            COLORS["blue"] if label == primary else COLORS["slate"]
            for label in panel.get_column("label")
        ],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_xaxes(title_text="Label, primary target first")
fig.update_layout(
    title="What the exposures are fitted against changes what they rank",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 每根柱位于零点哪一侧，是当前数据帧中的事实，因此替代文本直接读取这一点，
# 而不预先断言下一次运行未必重现的形态。
sides = "; ".join(
    f"{row['label']} {'above' if row['ic_mean'] > 0 else 'below'} zero"
    for row in panel.select("label", "ic_mean").iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Bar chart of mean validation information coefficient, one bar per label on one axis, with the "
    "primary target in dark navy first and the two variants in slate, and a dashed zero line. "
    f"Counted from the frame: {sides}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **估计器相同，只有目标不同。**这些行使用相同的特征、折、评分日期、因子数量和 ridge 强度。`fwd_ret_10d` 的构造相同，只是预测期为两倍；`fwd_ret_risk_adj_5d` 则是 `fwd_ret_5d` 除以其自身离散程度的度量——因此这两行之间的差距只说明按离散程度缩放的影响，除此之外没有别的含义。
#
# **本 notebook 与 [`11a_pca`](11a_pca.ipynb) 有两处差异，而非一处；第二处限制了比较能够说明什么。**两者使用相同的折、因子数量、评分方式和三个标签。PCA 根据每只股票自身的收益历史估计载荷，不会读取任何期权曲面特征列；IPCA 则要求载荷是这些特征列的线性函数。比较的目的就在于衡量这一区别。
#
# 第二处差异在样本。上文已明确说明 IPCA 不需要平衡面板，而 PCA 需要；因此两个模型群组并非在相同行上评分：每个标签上，IPCA 覆盖的面板行数都约多十分之一——`fwd_ret_10d` 为 192,139 对 175,360，`fwd_ret_5d` 为 194,813 对 177,682，`fwd_ret_risk_adj_5d` 为 194,748 对 177,769。额外行来自 PCA 因缺少完整收益历史而不得不剔除的股票；这些股票的存续时间系统性地更短、流动性也更低。
#
# 因此，两个 IC 之间的差距既包含条件化带来的效果，**也**包含这些额外行的影响；本 notebook 无法将二者分开。应将其视为边界而非估计值，并且从两个方向解读，因为错误约束的代价高于完全没有约束。若要得到估计值，就需要在 PCA 的平衡子集上为 IPCA 评分；那将是另一个 notebook，也会舍弃 IPCA 最主要的实际优势——能够容忍不平衡面板。
#
# **没有训练轮次的模型仍有检查点，而检查点并非形式上的标记。**注册表使用 `(training identity, checkpoint)` 作为预测集的键；因此，当同一模型族中的成员分别发布 1、5 和 10 个检查点时，仍需要统一的检查点约定，而不是三套约定。IPCA 在零轮次发布，因为交替最小二乘会运行至收敛：读者没有可提前停止的中间状态，若人为添加中间状态，就等于提供了估计器本身并不存在的选择。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 正好相反，它有真实的停止点并会将其发布。
#
# **IPCA 相较于直接预测收益，带来的是约束，而非更大的容量。**监督模型为每个特征设置一个权重，并且每次只能在一个横截面中估计这些权重。IPCA 使用一个从特征到 `n_factors` 个暴露的映射，所有股票和日期共用该映射；随后根据这些暴露，拟合能够最好解释各日期收益的因子收益。这样便是用更多数据估计少得多的自由参数，这也是该模型族的全部依据。但这同时构成局限：若特征与暴露之间的关系不是线性的，该约束就是错误的，而不只是过紧；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 会放宽这一约束。
#
# **上述内容都不用于选择。**IC 衡量预测能否正确排列股票，而不是交易这些股票的策略在计入成本和换手后是否盈利；因此每个标签的预测集都会保留在已发布模型群组中。模型选择依据 [`14_backtest`](14_backtest.ipynb) 中的验证回测夏普率进行。
#
# **已知局限。**只有两个折，其中一个在 2020 年验证；该年横截面的共同变动方式与样本中其他年份都不同。由于因子模型估计的正是共同变动，这对因子模型的影响比对监督模型更直接。因子数量和两个 ridge 强度都是预先声明而非选择得到的，此处也未测试其他取值能否更好地排列横截面；这需要进行搜索，而本 notebook 的设计目的正是避免依据验证 IC 搜索。暴露被假设为特征的线性函数，并且在每个日期内保持不变。IC 未针对重叠多日收益造成的序列相关性作调整，因此它是排序诊断指标，而非检验。
#
# **下一步**：[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 保留这一精确结构——特征映射为暴露，暴露乘以因子收益——并将线性映射替换为神经网络，因此两本 notebook 之间只有一个函数的形式不同。
