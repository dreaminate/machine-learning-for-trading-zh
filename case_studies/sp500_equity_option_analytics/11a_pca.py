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
# <a id="option-analytics-the-factors-the-returns-have-before-anything-is-conditioned-on"></a>
#
# # 期权分析：收益中包含的因子，在应用任何条件之前
#
# 到目前为止，所有模型都直接根据特征预测收益：[`06_linear`](06_linear.ipynb) 使用加权和，[`07_gbm`](07_gbm.ipynb) 使用树集成，[`08_tabular_dl`](08_tabular_dl.ipynb) 使用神经网络集成，[`09_dl_lstm`](09_dl_lstm.ipynb) 使用序列模型。它们都在问：一只股票自身的期权曲面对其未来五天的收益说明了什么？
#
# 潜在因子模型族首先会提出另一个问题。假设横截面共同变动：一周内任何一只股票的大部分变化，都来自它所暴露的少数共同变动，而非该股票特有的变化。那么需要估计的对象就是这些变动及每只股票对它们的暴露，再据此推出预测。
#
# **PCA 是该模型族中未经条件化的成员，而且有意只使用最少信息。**它只读取已实现收益面板，不读取其他内容：没有期权曲面、没有特征，也没有目标。它找出横截面历史上变动最大的方向，将每只股票投影到这些方向上，并根据训练窗口的因子均值进行预测。本案例研究所依据的特征——隐含波动率、偏度、期限结构、方差风险溢价——它全都用不到。
#
# 拟合 PCA 的目的就在于此：它是比较其余四个条件化模型的对照组。[`11b_ipca`](11b_ipca.ipynb) 将暴露设为特征的线性函数；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 则用网络表示该函数；[`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) 和 [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) 完全舍弃两阶段结构。它们无论取得什么结果，价值都只体现在相对于 PCA 的差距上。
#
# **没有训练轮次的模型仍然有检查点。**`config/pca/pca.yaml` 声明 `checkpoint_interval: 0`，因为主成分分解是求解得到的，而不是通过训练得到的：每折产生一次因子分解和一组预测。因此，下方计划只显示一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb) 显示八个；这是估计器的属性，并非缩减了设置。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 区分直接预测收益，与估计因子收益所作用于的暴露。
# - 说明 PCA 无法使用哪些信息，以及为何这使它成为对照组，而非较弱的竞争者。
# - 说明为何求解而非训练得到的模型仍会发布检查点。
# - 阅读针对每个已声明标签发布的模型群组，而不是只针对交易标签发布的群组。
#
# **书中参考**：第 14 章第 14.2 节（从收益面板中提取因子）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`11_latent_factors`](11_latent_factors.ipynb) 介绍了该模型族，并说明每个 notebook 发布其中哪一个成员。
#
# **写出内容**：每个标签对应一次训练运行和一套完整验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入以该模型命名的模型群组。模型族拆分到五个 notebook 中，因此每个 notebook 发布自己的模型群组，而不是共享同一个群组。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型族比较；[`14_backtest`](14_backtest.ipynb) 则依据验证回测夏普率进行选择。**选择在该 notebook 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析 PCA 模型群组。"""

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

MODEL_NAME = "pca"

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11a_pca",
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
# `case_studies/config/pca/pca.yaml` 只声明两项内容。`n_factors` 表示保留多少个主导方向，也是决定模型可使用多少面板共同变动信息的唯一数值。`checkpoint_interval: 0` 表示没有中间状态需要发布，原因如上所述。
#
# 这两项都由该预设提供，也都可被另外两项设置覆盖。案例研究可以在 `modeling.latent_factors.model_kwargs` 下声明各模型的取值，该设置位于 `config/setup.yaml` 中；若有声明，就以该值为准。此处的设置文件只为 `ipca` 和 `sdf` 声明了条目，因此 PCA 使用预设值。缩减运行还可通过 `PREVIEW_REDUCTIONS` 覆盖其中任一项，此类缩减会成为预览身份的一部分。优先顺序是：setup 设置、预设文件，最后才是内置默认值；只有前两者均未声明时才会使用默认值。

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
# `config/setup.yaml` 为潜在因子模型族声明了 CUDA，这适用于其中三个神经网络模型。PCA 不属于这三种模型：`run_pca_fold` 执行的是 numpy 和 scipy 分解，完全不接收设备参数。不过，设备属于哈希计算身份的一部分，而非附在计算旁的来源信息；若沿用模型族的设备设置，就会记录一项实际没有发生的计算，并使该模型群组的身份取决于机器是否有 GPU。因此此处单独声明设备；若改用其他设备运行，必须使用自己的名称发布。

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
# 此处的 `feature_count` 值得仔细查看。它统计请求携带的列数，但 PCA 一列也不使用：分解对象是收益面板。对本模型真正重要的是收益本身；上方的列数属于与同组模型共享的请求属性，而非拟合属性。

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
        "the plan does not match the loaded PCA menu; "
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
# 1. 取出该折训练窗口内各股票的收益，并按日期和股票排列成面板；
# 2. 找出该面板变化最大的 `n_factors` 个方向，即按特征值降序排列的协方差矩阵特征向量，并计算每只股票在这些方向上的载荷；
# 3. 根据这些载荷和训练窗口内因子收益的均值，预测每个验证日期。
#
# 第 3 步使其成为预测，而非描述。载荷和因子均值只来自训练窗口，验证日期对二者都没有贡献。这一点在此处比监督模型中更重要，因为若在整个样本上拟合分解，就会使用股票尚未实现的收益来确定其位置。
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
    raise RuntimeError("a partial PCA prediction set cannot pass to backtesting")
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
# <a id="three-decompositions-three-targets"></a>
#
# ### 三种分解，三个目标
#
# **这些行并非同一次分解以三种方式评分；本节标题过去曾这样表述。**`prepare_panel_data` 根据 `label_col` 填充收益矩阵（`latent_factors/cv.py`），因此 PCA 分解的面板*就是*该成员自己的标签：第一行是五日远期收益，第二行是十日收益，第三行是风险调整后的五日收益。三个不同的矩阵，对应三种不同的分解。
#
# 它们使用的样本也不相同：下方各行的 `scored_dates` 不同，因为十日远期窗口比五日窗口更早结束，因此会少掉末尾的决策日期。第 1 节已经说明各标签对应不同的行集合；原来的标题与此相矛盾。
#
# 因此，它们只共享折和因子数量。应将这些行理解为针对不同标签分别进行的三种分解；行间差异反映的是标签不同，而非同一个模型面对三个目标的表现。若要实现旧标题所声称的受控比较，就需要在共同的已实现收益面板上只拟合一次，再用这一次预测对三个目标评分；那将是另一个 notebook。
#
# `ic_t` 是这些折均值之间的 t 统计量，而不是对每日序列计算的 Newey–West 统计量；
# 注册表另行保存经过 HAC 校正的版本 `ic_t_hac`，后者才是用于推断的统计量。无论采用哪种读法，
# 该统计量都只是诊断指标，而非选择规则：序列较短，
# 多日收益彼此重叠会使相邻日期之间存在依赖；而案例研究运行到本 notebook 时，这些折已被
# 反复查看多次。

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
# <a id="three-decompositions-one-axis"></a>
#
# ### 三种分解，共用一个坐标轴
#
# 每个标签对应一根柱，全部放在同一坐标轴上，主要目标排在最前。下游比较使用的就是这些柱所表示的数值；共用坐标轴是为了让柱间差距清晰可读，而不是让每个面板各自铺满坐标范围。共用坐标轴的*目的*在于比较，而非表示等同——上一节已说明这三者并非同一次分解以三种方式评分。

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
    title="What the return factors rank depends on which forward return is asked for",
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
# **估计器相同，只有目标不同，因此这些行可以比较——但它们并非在共同样本上测量。**各行共享折和因子数量；收益面板却不相同，因为 `prepare_panel_data` 会根据每个成员自己的标签填充面板；评分日期也不相同，因为十日远期窗口比五日窗口更早结束。`fwd_ret_10d` 的构造相同，只是预测期为两倍；`fwd_ret_risk_adj_5d` 则是 `fwd_ret_5d` 除以其自身离散程度的度量。因此，两行之间的差距同时包含目标变化和样本变化，此处无法将二者分开：若在相同的行上按两个目标分别评分，就能做到，但本 notebook 并未这样做。应将这些差距理解为已拟合结果的排序，而非对按离散程度缩放所付代价的度量。
#
# **PCA 看不到本案例研究关注的特征，而这正是它的用途。**隐含波动率、偏度、期限结构和方差风险溢价都不会进入分解。应以它为基准阅读该模型族中每个经过条件化的成员：[`11b_ipca`](11b_ipca.ipynb) 只增加了一个从特征到暴露的线性映射，因此二者之间的差距就是以期权曲面为条件带来的效果，是测量所得，而非预先假定。
#
# **没有训练轮次的模型仍有检查点，而检查点并非形式上的标记。**注册表使用 `(training identity, checkpoint)` 作为预测集的键；因此，当同一模型族中的成员分别发布 1、5 和 10 个检查点时，仍需要统一的检查点约定，而不是三套约定。PCA 在零轮次发布，因为分解是求解得到的：读者没有可提前停止的中间状态，若人为添加中间状态，就等于提供了估计器本身并不存在的选择。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 正好相反，它有真实的停止点并会将其发布。
#
# **因子模型相较于直接预测收益，带来的是约束，而非更大的容量。**监督模型为每个特征设置一个权重，并且每次只能在一个横截面中估计这些权重。因子模型假设横截面由少数共同变动加噪声构成，并用更多数据估计少得多的参数。这就是该模型族的全部依据，也是其局限：如果约束设错，错误会同时影响所有对象，而不只是约束过紧。
#
# **上述内容都不用于选择。**IC 衡量预测能否正确排列股票，而不是交易这些股票的策略在计入成本和换手后是否盈利；因此每个标签的预测集都会保留在已发布模型群组中。模型选择依据 [`14_backtest`](14_backtest.ipynb) 中的验证回测夏普率进行。
#
# **已知局限。**只有两个折，其中一个在 2020 年验证；该年横截面的共同变动方式与样本中其他年份都不同。由于因子模型估计的正是共同变动，这对因子模型的影响比对监督模型更直接。因子数量是预先声明而非选择得到的，此处也未测试其他数量能否更好地排列横截面；这需要进行搜索，而本 notebook 的设计目的正是避免依据验证 IC 搜索。IC 未针对重叠多日收益造成的序列相关性作调整，因此它是排序诊断指标，而非检验。PCA 还要求训练窗口中的股票身份保持不变；本案例研究的 `persistent_entities` 声明作出了这一保证，而股票池若频繁更替则无法满足该假设。
#
# **下一步**：[`11b_ipca`](11b_ipca.ipynb) 保留这一结构——暴露乘以因子收益——并将每只股票自身的期权曲面特征线性映射为暴露，因此两本 notebook 之间的差别只有一个映射。
