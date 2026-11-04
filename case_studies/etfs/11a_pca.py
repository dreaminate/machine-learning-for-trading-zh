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
# <a id="etfs-factors-taken-from-the-return-panel-alone"></a>
#
# # ETF：仅从收益面板中提取因子
#
# 目前为止的每个模型都读取了特征矩阵。[`06_linear`](06_linear.ipynb) 为每列分配系数，
# [`07_gbm`](07_gbm.ipynb) 根据这些列进行分裂，[`08_tabular_dl`](08_tabular_dl.ipynb) 在隐藏层中混合这些列。
# 这三者都在回答同一个问题——这只基金的特征行对其下一期收益说明了什么——它们仅在可拟合函数的形式上有所不同。
#
# 潜在因子模型系列首先提出了不同的问题。假设这 100 只基金的收益由少数几个共同变动驱动，而基金之间的差别在于
# **各自承载了多少每一种变动**。那么需要估计的就是这些变动以及每只基金对它们的暴露，之后的预测由暴露推得，而非
# 根据特征行直接得出。
#
# **PCA 是该模型系列中完全不使用特征的成员。**它取训练窗口内待预测的远期收益矩阵，每只基金占一列，并寻找该矩阵
# 变化最大的方向。[`case_studies/utils/latent_factors/pca.py`](../utils/latent_factors/pca.py) 中的 `run_pca_fold`
# 会在第一行删除特征数组：无论 `03_financial_features` 和 `04_model_based_features` 构造了什么，这个估计器都看不到。
# 这正是将它纳入此处的原因。它是该模型系列中另外四个有条件模型必须超过的基准；如果收益面板自身的协方差结构与特征
# 矩阵一样能对这些基金排序，那么在阅读更复杂的模型前就值得了解这一事实。
#
# **这里可以使用 PCA，是因为一只 ETF 在整个样本期内始终代表同一只基金。**PCA 为收益矩阵的每一列分配一个载荷向量，
# 并要求从训练窗口第一天到最后一天，该列都表示同一对象。`config/setup.yaml` 为本案例研究声明了
# `modeling.latent_factors.persistent_entities: true`；如果该项为 false，运行器会直接拒绝执行 PCA。不断进出指数的公司
# 面板无法保证这一点，而固定的代码列表可以。
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明收益面板因子模型估计什么，以及它不读取什么。
# - 根据预测的构造方式判断同一折内的预测是否会逐日变化，并根据已发布的预测进行核对，而不是仅凭推断。
# - 阅读一个没有训练轮次的模型，并说明它为何仍会发布检查点。
# - 阅读针对每个已声明标签都发布的模型群体，而不只是实际交易所用的标签。
#
# **书中参考**：第 14 章第 14.2 节（用 PCA 提取潜在因子）和第 14.5 节（用高级模型连接经济学与统计学）。第 6 章
# 第 6.7 节（搜索核算和运行记录）介绍了本 notebook 写入的运行日志。
#
# **前置条件**：[`02_labels`](02_labels.ipynb) 提供两个远期收益，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折；[`11_latent_factors`](11_latent_factors.ipynb)
# 介绍该模型系列，并说明各 notebook 分别发布其五个成员中的哪一个。
#
# **写入内容**：每个标签对应一次训练运行和一组完整的验证集预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的模型群体。该模型系列分散在五个 notebook 中，
# 因此每个 notebook 都发布自己的模型群体，而非共用一个群体。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型系列比较，
# [`14_backtest`](14_backtest.ipynb) 会对每个成员进行回测，并依据验证集回测 Sharpe 进行选择。**选择在那个
# notebook 中进行，而不在这里进行。**

# %%
"""在滚动前推各折上拟合已声明的 ETF 收益面板 PCA 模型群体。"""

import plotly.graph_objects as go
import polars as pl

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

MODEL_NAME = "pca"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签及配置说明
#
# 每个训练菜单声明了 `latent_factors:` 的标签都会被拟合，这里两个标签都符合：`fwd_ret_21d` 表示决策日之后 21 个
# 交易日的總收益，`fwd_ret_5d` 表示決策日之後 5 個交易日的總收益。估計器不讀取 71 個特徵列中的任何一列，但它並非
# 不看标签：`prepare_panel_data` ([`panel.py`](../utils/latent_factors/panel.py)) 会从请求自身的标签列填充 `returns`
# 矩阵，而 `run_pca_fold` 接收的 `returns_train` 正是这个矩阵。因此，下方两行表示两次独立拟合，每次都有自己的载荷
# 和因子溢价，而非一次拟合后对两种收益评分。两者之间发生变化的不只是评分，还有面板和验证日期数量。需要只运行部分
# 标签时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# `case_studies/config/pca/pca.yaml` 只声明两项内容。`n_factors` 指保留多少个领先方向，也是决定模型可发现多少结构的
# 唯一数值。`checkpoint_interval: 0` 表示不发布中间训练状态：PCA 是对训练窗口进行奇异值分解，而非按训练轮次循环，
# 因此每折只产生一组拟合载荷和一组预测。这就是为何下方计划只显示一个检查点，而 [`08_tabular_dl`](08_tabular_dl.ipynb)
# 显示八个；这是估计器本身的性质，而非缩减后的设置。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 会缩小拟合范围，因此缩小后的运行声明的成员集合与规范模型群体不同。模型群体写入后不可变，所以这类运行
# 必须以自己的名称发布：否则，在新工作区中会以规范名称登记一个不完整快照；若完整模型群体已存在，登记表则会拒绝写入。
#
# 这里与本模型自身声明的行进行比较，而非与整个 `latent_factors` 目录比较。该模型系列分散在五个 notebook 中，每个
# 发布一个模型，因此完整目录的规模是本 notebook 发布内容的五倍；若与完整目录比较，每次规范运行都会被误报为缩小运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs"></a>
#
# ### 本模型的运行设备
#
# `config/setup.yaml` 没有为潜在因子模型系列指定设备，因此默认使用机器提供的设备；但同一模型在一台机器上运行于 GPU、
# 在另一台机器上运行于 CPU，并不是同一项计算，因为设备会纳入哈希身份，而非记录在身份之外。PCA 调用 `numpy.linalg.svd`，
# 完全没有 GPU 实现，因此本 notebook 明确声明使用 CPU。该声明随后会纳入训练身份；如果改变设备，运行结果会登记在此项旁边，
# 而不是覆盖它。

# %%
overrides = {"device": "cpu"}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单项说明要拟合哪种估计器，但不说明哪些基金日期组合同时具有收益和标签，也不说明滚动前推各折的边界在哪里。**解析**
# 请求时会查明这些内容：读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算各折边界，并确定每次拟合应当
# 预测的确切行集合。解析过程不进行拟合，因此可以在训练开始前检查计划。
#
# 需要核对四项：
#
# - **`eligible_entities` 和 `eligible_rows` 定义了该估计器分解的面板。**实体是收益矩阵的列，行是待预测的基金日期组合。
#   该模型系列会携带 `feature_count`，但此成员不读取它：特征决定哪些行符合条件，之后拟合过程只看收益。
# - **两行中的 `folds` 应相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段会在案例研究结束时评分一次；如果它在这里可见，
#   就意味着它曾被用于选择。
# - **`checkpoints` 应为 1**，原因如上面的配置说明所述。
#
# 每一行还带有一个 `training_hash`，它是该计算的身份标识，由所有可能改变结果的因素共同决定。
# [`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了哈希的组成以及由此产生的含义。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="11a_pca",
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
# 计划还会显示模型群体成员是否不足。即使某次运行拟合的标签数少于菜单声明的数量，它仍会打印 IC 表并登记相应行；
# 但它不会主动提示这一缺口。

# %%
planned_pairs = set(zip(plan["label"], plan["config_name"], strict=True))
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded PCA menu; "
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
# 1. 取出该标签下、处于该折训练窗口中的基金远期收益，并将其排列成矩阵，每只基金占一列；
# 2. 减去每只基金在自身训练窗口内的均值，然后分解剩余部分，保留领先的 `n_factors` 个方向。每只基金在每个方向上
#    都有一个**载荷**——表示其承载该共同变动程度的固定数值——而每个训练日都有一个**因子收益**，表示该日该变动的幅度；
# 3. 对各因子收益在训练窗口内取平均，得到其溢价；再将基金载荷乘以这些溢价，作为该基金的验证收益预测。
#
# 第 3 步使这成为预测，而不只是分解：载荷和溢价都只来自训练窗口，验证日对二者没有任何贡献。还值得仔细查看的是，
# 预测中*没有*包含什么——它不包含随验证日期变化的项。第 4 节会据此核验已发布的预测。
#
# **该调用发布的是一个模型群体**：根据已解析的规格计算出的、具有名称且不可变的预测集列表，会在首次拟合前写下。
# 之后，每个成员都必须存在且完整，下游比较才有明确定义——[`14_backtest`](14_backtest.ipynb) 回测的是该模型群体，
# 而非登记表中碰巧存在的任意预测。
#
# `SUPERSEDES_POPULATION` 用于指定本次运行要取代的模型群体哈希。模型群体由预测身份组成，因此任何会改变训练身份的因素——
# 改变因子数和改变标签菜单都算——都会在同一名称下产生不同的成员集合；若不说明它取代了哪个快照，登记表就会拒绝写入。
# 此处为空，是因为按当前状态运行本 notebook，会复现该名称下已发布的成员，而非更改它们；重现已发布清单不构成替代。
# 如果更改了会改变身份的设置，并希望新集合沿用该名称，就填写此值；尝试写入时产生的错误会告知应填写哪个哈希。缩减规模
# 的运行无论默认值如何都会将其置空：缩减后生成的模型群体会随写入它的工作区一起丢弃，因此没有可延续的沿革。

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
# 第二次运行本 notebook 不会进行拟合。每个身份都会根据输入重新推导，登记表中已有匹配的行，运行器会返回已存储的结果，
# 而不再拟合；因此不作改动地重跑本 notebook，耗时相当于读取数据所需的时间。与线性和提升模型系列不同，潜在因子运行器
# 不报告逐折的拟合或复用情况，因此上方计数表示模型群体包含的内容，而非本次运行实际计算的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在工作区中打开该研究；工作区有自己的登记表和产物，同时读取相同的标签
# 和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["pca"])
# requests = model_requests(study, configs, overrides={"device": "cpu"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-pca-v1")
# ```
#
# 若要更改因子数，请编辑 `case_studies/config/pca/pca.yaml`。这会改变该配置的身份，因此结果会作为新行登记在旧行旁，
# 而不是替换旧结果。为本次运行设置专属的 `population_name`：一个名称永久对应一组成员，拿它指代另一组成员会报错。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 说明了其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个标签对应一行，数据从登记表中读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测对基金排序，再按基金
# 随后实现的收益排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。它衡量模型对横截面的排序是否正确，
# 取值为 0 表示两者没有关系。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数；在较少日期上测量的行无法与在全部日期上测量的行比较，因此这里将其
# 与均值并列展示，而不隐含省略。即使模型尚未拟合，两个标签可评分的日期数量也不同，因为 21 日远期收益比 5 日远期收益
# 更早耗尽其前瞻窗口。
#
# 已发布目录会与拟合前规划的模型群体核对，而非与其自身行数核对；否则，某次运行即使丢失了一个成员，也只会报告表格
# 变短，而不会给出其他提示。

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
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial PCA prediction set cannot pass to backtesting")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在前面。如果某次子集运行未包含主标签，则按实际拟合的标签排序，而非按一个不存在的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "n_folds")

# %% [markdown]
# <a id="the-prediction-does-not-move-within-a-fold"></a>
#
# ### 同一折内的预测不会变化
#
# 再读一遍第 3 节第 3 步：基金预测收益等于其载荷乘以训练窗口的因子溢价。两者都在每折中拟合一次，且都不取决于验证日期，
# 因此每只基金在整段折内验证窗口中都只有一个预测值，横截面排序会保持不变，直到下一折重新拟合。
#
# 这是根据预测的构造方式得出的判断，值得对照实际发布的结果检查，而不是停留在推断上。下方单元会统计每只基金在每折中的
# 不同预测值数量；如果任何一只超过 1，就会报错。如果后续版本的估计器加入了随时间变化的项，这项检查会提醒你；本节其余
# 关于静态排序的说明也会同时失效。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
# 本节后续读取的是该标签的排序结果。这里根据标签名称选择，而不是按位置选取：`execution.runs` 按请求提交顺序排列，
# 并非按标签优先级排列。
charted_label = ordered_labels[0]
charted_hash = catalog.filter(pl.col("label") == charted_label).get_column("prediction_hash")[0]
charted = published[charted_hash]
predictions = pl.read_parquet(
    charted.root / "run_log" / "predictions" / charted.hash / "predictions.parquet"
)
per_fund_values = predictions.group_by("fold", "symbol").agg(
    pl.col("prediction").n_unique().alias("distinct_predictions")
)
moving = per_fund_values.filter(pl.col("distinct_predictions") > 1)
if moving.height:
    raise RuntimeError(
        f"{moving.height} fund-fold pairs carry more than one predicted value; the forecast is no "
        "longer constant within a fold and the reading below no longer describes it"
    )
print(
    f"{per_fund_values.height} fund-fold pairs, "
    f"{predictions.n_unique('timestamp')} validation dates, one predicted value each"
)

# %% [markdown]
# <a id="how-much-the-ranking-changes-between-folds"></a>
#
# ### 排序在折与折之间变化多大
#
# 每折内的排序固定，因此还需要关注一件事：下一折用多一个历史区块扩展后的训练窗口重新拟合时，排序变化了多少。如果
# 相邻两折产生的排序几乎相同，模型在整个验证期内对这些基金表达的观点就相同，其 IC 相当于长期押注一个固定排序。如果
# 排序发生轮换，新增历史就改变了收益面板中占主导的方向。
#
# 该指标是在两折都预测过的基金上，计算相邻两折预测横截面的排序相关性。它是拟合模型的性质，而非准确度的性质：高值
# 不代表好消息，低值也不代表坏消息；二者都不能证明预测正确与否。

# %%
fold_view = (
    predictions.group_by("fold", "symbol")
    .agg(pl.col("prediction").first())
    .with_columns(rank=pl.col("prediction").rank().over("fold"))
)
folds = sorted(fold_view.get_column("fold").unique().to_list())
turnover = []
for earlier, later in zip(folds, folds[1:], strict=False):
    pair = (
        fold_view.filter(pl.col("fold") == earlier)
        .select("symbol", earlier_rank="rank")
        .join(
            fold_view.filter(pl.col("fold") == later).select("symbol", later_rank="rank"),
            on="symbol",
            how="inner",
        )
    )
    turnover.append(
        {
            "fold_pair": f"{earlier}→{later}",
            "funds": pair.height,
            "rank_correlation": pair.select(pl.corr("earlier_rank", "later_rank")).item(),
        }
    )
# 这里显式声明模式，而不从数据推断。少于两折的运行——例如缩小后的模型群体——会使该列表为空；而 `pl.DataFrame([])`
# 完全没有列，因此下方图表会因缺少 `fold_pair` 而失败，而不是因为没有内容可绘制。计算相邻折之间的轮换需要两折，这是该
# 指标本身的要求，而非运行失败。
turnover = pl.DataFrame(
    turnover,
    schema={"fold_pair": pl.String, "funds": pl.Int64, "rank_correlation": pl.Float64},
)
turnover

# %%
if turnover.height == 0:
    print(
        f"{len(folds)} fold(s) in this population, so there is no consecutive pair to compare "
        "and no turnover to chart."
    )
fig = go.Figure(
    go.Bar(
        x=turnover.get_column("fold_pair").to_list(),
        y=turnover.get_column("rank_correlation").to_list(),
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Rank correlation of consecutive folds' predicted cross-sections")
fig.update_xaxes(title_text="Fold pair")
fig.update_layout(
    title=f"How much refitting changes the ordering ({charted_label})",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 数值范围从数据框读取，而非直接断言，因此替代文本对下一次运行仍然准确。
_values = turnover.get_column("rank_correlation")
_range = (
    f"values from {_values.min():.2f} to {_values.max():.2f}"
    if turnover.height
    else "no fold pairs, so the chart is empty"
)
show_plotly_with_alt(
    fig,
    "Bar chart of the rank correlation between the predicted cross-sections of consecutive "
    "walk-forward folds, one bar per fold pair, with a dashed zero line. Counted from the frame: "
    f"{turnover.height} fold pairs, {_range}.",
)

# %% [markdown]
# <a id="the-eight-folds-behind-each-average"></a>
#
# ### 每个均值背后的八折
#
# 上面的 `ic_mean` 是八个逐折相关系数的等权平均值；第 5 节依据的是这八个数的分布，而非平均值的位置。复用已发布拟合结果
# 的运行在拟合时不会打印任何内容，因此这里从登记表中读回各折的行——也就是计算均值时使用的同一批行——第 5 节引用的每个
# 逐折数值都来自此表。
#
# `n_entities` 表示该折**评分**的基金数，并非拟合时的基金数：训练窗口比验证区块更早开始，包含了一些后来已离开面板的基金。

# %% tags=["results"]
folds_charted = charted.folds()
print(
    f"{charted_label}: {folds_charted.height} folds, "
    f"{folds_charted.filter(pl.col('ic') < 0).height} negative, "
    f"mean {folds_charted.get_column('ic').mean():+.4f}"
)
folds_charted

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **远期收益面板自身的协方差结构无法对这些基金排序。**主标签的验证 IC 均值为 **-0.033**，五日变体为 **+0.010**。
# 两者都不能证明模型有预测能力，负值也不表示信号反向：其背后的八个逐折 IC 为 -0.076、-0.025、-0.003、+0.116、
# -0.104、+0.065、-0.182、-0.051，因此符号变化了四次，逐折跨度是平均值的数倍。这是一个以零为中心的量的典型形态。
#
# **模型重新拟合后，排序本身会反转。**七组相邻折预测横截面的排序相关性中，有两组为负（-0.45 和 -0.60），另有两组
# 高于 +0.5。一只基金在某折排名靠前，到了下一折既可能接近末尾，也可能仍在原位。主成分的符号不确定性无法解释这一点——
# 因子溢价是对载荷所依据的同一组已拟合因子收益取平均，因此某个主成分翻转时，载荷和溢价都会同时翻转，二者相乘后相互抵消；
# 由此可见，随着训练窗口滚动向前，排序确实发生了轮换。
#
# **每日 IC 的独立观测数远少于 `ic_n_days` 暗示的数量。**上面的检查表明，每只基金在每折中只有一个预测值，因此在 1,995 个
# 验证日期中，该模型表达的是**八个**排序，而不是 1,995 个。每折内的每个日期都是用不同日期的收益对同一排序评分。因此，
# `ic_std / sqrt(ic_n_days)` 会严重低估 `ic_mean` 的不确定性，这就是此处不计算该区间的原因。任何折内预测保持不变的模型都具有
# 这一性质；后续 notebook 中预测会变化，计数所代表的信息更多，阅读时也应考虑这一点。
#
# **这为该模型系列其余成员确立了什么。**PCA 不读取 71 个特征列中的任何一列，并为另外四个条件模型设定比较基准。这个
# 基准为零。如果某个条件模型对这些基金的排序明显更好，改善就来自加入的条件信息，而非因子结构；这正是
# [`13_model_analysis`](13_model_analysis.ipynb) 会在所有模型系列都齐备后进行的比较。
#
# **已知局限。**被分解的矩阵是标签的远期收益，而这些收益彼此重叠：21 日列中的相邻两行有 21 天中的 20 天相同。因此，PCA
# 找到的许多协方差结构来自这种重叠，而非同日共同变动；这也不是每日收益协方差矩阵所描述的对象。该模型系列中其他条件模型
# 分解的也是同一个目标，这使 [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 中的比较聚焦于条件信息，而非
# 目标本身。`n_factors` 是预先声明而非经过选择的，此处没有检验其他数量能否更好地对横截面排序——那将构成一次搜索，而本
# notebook 的设计就是避免针对验证 IC 进行搜索。随着窗口滚动向前，横截面逐渐缩小——上方 `n_entities` 列从第一折的 92 只基金
# 降到最后一折的 77 只——因此八个逐折 IC 并非对同一实验的八次测量。此外，案例研究进行到这里时，本 notebook 中的每个数值
# 都来自已经被反复查看过许多次的验证折。

# %% [markdown]
# **下一步**：[`11b_ipca`](11b_ipca.ipynb) 保留因子结构，并放弃将基金暴露视为固定数值的假设，改由本 notebook 忽略的特征
# 来决定暴露。
