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
# <a id="etfs-how-much-regularization-does-a-collinear-feature-set-need"></a>
#
# # ETF：共线特征集需要多强的正则化
#
# 该多资产标的范围中有 99 只合格基金，其特征由同一价格序列上彼此重叠的窗口计算而来：21 日、63 日和 126 日收益都读取相同收盘价；动量、波动率和振荡指标族内部也各自包含多个近似重复项。这样的设计矩阵存在**共线性**——多个列携带几乎相同的信息，因此许多不同的系数向量都能以近似相同的效果拟合训练数据。
#
# 普通最小二乘无法在这些特征间作出选择。它可能给一个特征很大的正系数，同时给其近似副本很大的负系数；这样虽然拟合了训练窗口，却无法预测窗口之外的数据。解决方法是**正则化**：在拟合目标中增加系数大小惩罚，使权重分散到相关特征上的解优于让它们相互抵消的解。惩罚力度需要用实证确定，本 Notebook 就是回答这一问题的实验。
#
# **学习目标。** 完成本 Notebook 后，你将能够：
#
# - 读取案例研究为某个标签声明的模型集合，并指出每个配置名称对应的估计器和超参数。
# - 将这些声明绑定到磁盘数据，并在拟合前检查每个配置是否使用相同标的、相同日期和相同交叉验证折进行测量。
# - 在滚动前推折上拟合一组模型，并为每个配置发布完整的验证预测集。
# - 区分惩罚对共线特征集的两种作用——使相关特征的系数向彼此靠拢，或选择少数特征并将其余系数置零——并根据结果判断这批数据更适合哪种方式。
# - 识别高信息系数是否来自模型评分日期少于其他模型的假象，并利用预测覆盖率排除这一问题。
# - 将自定义配置运行到独立的运行日志副本中，并与本仓库提供的配置按同一标准比较。
#
# **书中位置**：第 11 章（ML 流水线）。第 6 章第 6.7 节（搜索记账和运行日志）介绍本 Notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折。
#
# **写入内容**：每个配置写入一条训练运行和一份完整验证预测集，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 下，并按命名的模型集合归组。
# [`14_backtest`](14_backtest.ipynb) 会读取该集合，将其中每个成员与等权基准比较，并根据验证回测 Sharpe 进行选择。**选择在该 Notebook 中进行，而非此处。** 本 Notebook 按信息系数对配置排序，用于展示正则化对共线特征集的影响；该排序不作任何决策。

# %%
"""在滚动前推验证折上拟合已声明的 ETF 线性模型总体。"""

import re

import numpy as np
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
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪个标签、哪些模型
#
# 标签是模型要预测的目标。本案例研究在 `config/setup.yaml` 中定义两个标签：`fwd_ret_21d` 表示决策日期后 21 个交易日的总收益，`fwd_ret_5d` 表示未来 5 个交易日的总收益。21 日标签是主标签，即策略章节实际交易的预测周期；5 日标签是一个变体，用于单独分析预测周期的影响。
#
# **本 Notebook 会拟合所有已声明标签。** 每个标签都在 `config/training/{label}.yaml` 中有自己的训练菜单，按模型族列出要为该标签拟合的配置名称，Notebook 会拟合这些配置的并集。没有菜单文件的标签就没有声明模型，也没有要拟合的内容；下方所列标签声明了线性模型。
#
# 在一次运行中同时拟合两个标签，才有可能将其预测周期并列比较。但这并不会使二者成为受控实验：`config/setup.yaml` 为每个标签设置各自的清洗缓冲区，`21D` 与 `5D` 不同，因此折边界和合格行也会不同。下方比较的是两个标签各自的协议，而非同一协议下的两个周期。若每次只运行一个标签，就必须手动拼接两次运行的结果才能进行这一比较；若未拼接，则变体虽已声明却从未拟合。`LABELS` 可将运行限制为所需子集；默认使用菜单声明的全部标签。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都会解析到共享目录 `case_studies/config/{model_type}/` 下的预设文件，其中保存该配置的超参数。下方数据框展示上述各标签的菜单，并将每个名称解析为对应的估计器类及其构造参数。若要更改运行内容，应修改菜单或预设文件，而非本 Notebook。
#
# 该网格涵盖惩罚的两种形式：
#
# - **Ridge** 惩罚系数平方和，使相关特征的系数向彼此靠拢，并保留所有特征；收缩强度由 `alpha` 控制。网格中的 `alpha` 按 10 的幂次递增，跨越十个数量级，因为合适取值取决于设计矩阵的尺度和共线程度，而这两者事先都未知。
# - **Lasso** 惩罚系数绝对值之和，使部分系数精确变为零：它会选择特征，而非仅收缩系数。**ElasticNet** 将两种方式结合起来。
#
# 此处的 Lasso 和 ElasticNet 使用 `alpha_frac` 参数，而非直接指定惩罚值。每一折都有一个阈值惩罚值 $\alpha_{\max}$，即能将所有系数置零的最小值；该值根据该折自身数据计算。`alpha_frac` 表示应用该阈值的比例，因此声明的同一 `alpha_frac` 在所有折中含义一致，而固定惩罚值在不同折中可能代表不同强度。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小范围的运行所声明的成员集合与标准模型集合不同。模型集合写入后不可变，因此此类运行必须使用自己的名称发布：否则在全新工作区中，它会以标准名称注册一个不完整快照；若完整模型集合已经存在，注册表则会拒绝该写入。将加载的行与完整声明目录比较，可以发现任一参数导致的缩减，并在此处直接报告，而不是等到数个单元之后才以哈希错误的形式出现。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        f"complete declared catalog, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单项说明要拟合哪种估计器，但不说明当前有哪些特征列、滚动前推折位于何处，或哪些 symbol-date 对同时具有特征行和标签。**解析请求**的步骤会读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合预计要预测的确切数据行集合，并将依赖数据的超参数转换为实际使用的数值——对于 Lasso，即每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不执行拟合，因此可以在任何计算开始前检查下方计划。需要检查三项内容：
#
# - **所有行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 必须一致。** 它们分别表示设计矩阵的宽度、ETF 数量，以及待预测的 symbol-date 对数量。此处所有配置读取相同特征矩阵，因此某行若不同，就说明该配置使用了不同样本，不能与其他配置结果比较。
# - **所有行的 `folds` 必须一致**，且等于 `05_evaluation` 确定的滚动前推切分数量。
# - **`validation_start` 和 `validation_end` 必须界定开发样本。** 留出集尾部不能出现在这里：它只会在案例研究末尾评估一次；若在此窗口中出现任何留出数据，就意味着它已被用于选择模型或配置。
#
# 每行还包含一个 `training_hash`，用于标识该次计算，并由所有可能改变结果的因素推导而来。详见 [`RUN_LOG.md`](../RUN_LOG.md#identity) 中对其组成及含义的说明。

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
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合每项已解析请求。对于单项请求，它会遍历各折，并在每一折中：
#
# 1. 提取该折训练窗口内的数据行；
# 2. 使用训练窗口中该列的中位数填补缺失特征值，然后将每列标准化为均值为零、方差为一；填补和标准化参数都只在训练行上拟合，再应用于验证行，因此验证窗口的数据不会进入拟合过程；
# 3. 使用该折解析后的参数拟合估计器；
# 4. 对该折的验证行生成预测。
#
# 各折预测会拼接为覆盖整个验证期的单一序列，这就是滚动前推预测集：每个日期的预测都由只看过该日期之前数据的模型生成。随后，本次运行会写入一行 `training_runs` 和拟合系数、一行 `prediction_sets` 和预测值，以及根据预测计算的指标。记录按配置逐项写入，而非等所有配置完成后再统一写入，因此运行中断时只会影响正在处理的配置。
#
# 每个拟合线性模型的案例研究都调用同一运行器，因此结果可比较。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每个配置只拟合一次、只生成一个检查点，也没有学习曲线可绘制。
#
# **该调用发布的是一个模型集合**：由一组命名且不可变的预测集构成。列表会在首次拟合前根据已解析的配置计算并写出，之后其中每个成员都必须存在且完整。这使下游比较定义明确：`14_backtest` 回测的是该集合，而非注册表中碰巧存在的任意预测；因此，若某个配置抛错，整个调用都会失败，而不会发布一个缺少成员的模型集合。已完成的运行仍保留在注册表中，重新运行时只会拟合缺失项。
#
# `SUPERSEDES_POPULATION` 指定本次运行所替换的模型集合哈希。模型集合由预测标识组成，因此任何改变训练标识的因素——无论是估计器参数变化还是配置菜单变化——都会在相同名称下生成不同模型集合；若未说明它替换了哪个快照，注册表就会拒绝写入。该血缘信息是区分不同代际的唯一记录。
#
# 该参数默认为空；发布此模型集合的运行则将前序哈希作为参数传入。哈希是快照哈希计算内容的一部分（模型集合注册表会拒绝不匹配的值），因此不存在同时适用于两种情况的默认值：若要重新解析已发布的模型集合，必须传入发布运行时使用的相同哈希；若要在全新注册表中首次运行，则必须留空。仓库中不包含 `run_log/`，因此读者首次运行时注册表为空，传入非空替换值会立即被拒绝；这就是默认值为空、且只在需要的运行中显式传入哈希的原因。
#
# 缩减规模运行同样应留空。在缩减条件下生成的模型集合会随其工作区一起丢弃，因此没有需要延续的血缘。
#
# 默认名称是与下游 Notebook 的接口契约——`13_model_analysis` 和 `14_backtest` 会按名称解析该模型集合——而非方便使用的标签。因此，成员范围较窄的运行必须指定自己的名称。

# %%
population_name = POPULATION_NAME or "etfs-linear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不会为零。每项身份都从输入重新推导；注册表已保存匹配行，因此运行器会返回已存结果，而不会再次拟合。也就是说，原样重跑本 Notebook 的成本仅为读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布运行日志为只读。若要添加运行记录，应在工作区中打开该研究；工作区拥有自己的注册表和产物，同时读取相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_21d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 会拟合菜单已声明配置的子集；若名称未在菜单中声明，会直接报错，而不会静默地少拟合几个模型。若要新增配置，应在 `case_studies/config/ridge/ridge_a3.0.yaml` 中添加预设，并在标签菜单的 `linear:` 项下列出 `ridge_a3.0`。修改现有预设会改变该配置的身份，因此结果会作为新行注册在旧行旁边，而非替换旧行。
#
# 为本次运行指定独立的 `population_name`：一个名称永久对应一组成员，若将同名用于另一组成员会报错。所有下游阶段读取的是注册表而非 Notebook，因此在此工作区生成的预测会与本仓库提供的预测按相同标准选择并回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余内容，包括如何先在缩减后的标的范围中演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置一行，从注册表中读取。`ic_mean` 是**信息系数**：在每个验证日期，先按模型预测对 ETF 排序，再按其后续收益排序，计算两组排名的相关性，并对验证期内的日相关性取平均。它衡量模型对资产排序是否正确；零表示没有关联，数百分之一是有效股票信号的常见量级。
#
# `ic_n_days` 表示能计算出相关性的验证日期数量，这不是次要信息。若模型系数集中在一两个特征上，某些日期可能会对所有 ETF 预测出几乎相同的值；常数与任何变量都没有秩相关，因此这些日期不会贡献结果。这样，其 `ic_mean` 就是在比其他配置更少的日期上求得的平均值，且日期由模型恰好未退化的情况决定；与其他配置比较时，用的是不同样本。`full_coverage` 标记在全部可用日期上完成测量的配置。
#
# **覆盖率在同一标签内评判，而非跨标签比较。** 两种预测周期一开始就对应不同数量的可评分验证日期：21 日标签比 5 日标签更早耗尽前向窗口，因此在任何模型拟合之前，它可用的日期就更少。若所有配置都与同一个全局最大值比较，整个 21 日网格都会因与模型无关的原因被标记为不完整。每个标签使用自身可用日期的最大值作为基准，此时 `full_coverage` 才确实表示“覆盖该标签提供的每个日期”。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "model_class", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# 下方图表未纳入的配置，以及每个配置相对于其标签可用日期最大值所覆盖的日期数量。若数据框为空，表示所有配置都对各自标签提供的每个日期完成了评分。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各预测周期的最佳结果
#
# 每个标签一行，仅汇总该预测周期实际绘图的配置。下方比较预测周期时读取的就是该数据框，因此引用的数值来自这里，而非另一个子集：`best_ic` 是该预测周期中覆盖完整的最高结果；若某个覆盖不完整的配置在较少日期上取得更高分，它就会与全体配置中的最高分不同。

# %% tags=["results"]
horizons = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_dates=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚强度网格的排名
#
# 每个标签各一个面板，因此可以在每个预测周期下查看同一网格。图中只展示在各自标签所有验证日期上都完成评分的配置；覆盖不完整的配置列在上表中，`full_coverage` 为 false。它们不在图中展示，因为其 IC 是在不同日期子集上的平均值。关键参考线是零线：低于零的柱形表示该模型在样本外的排序方向错误。
#
# **每个面板使用独立的纵轴范围**，因为不同预测周期的 IC 量级不同；若使用共享范围，数值较小的面板会被压成近似一条线。阅读单个面板时看排名形状，比较不同面板时看数值，而不是柱形高度。
#
# **两个面板中的配置顺序相同**，按主标签上的排名排列。若各面板单独排序，最左侧配置会不同，面板无论数值如何都可能看起来相似。保持顺序不变后，若某个面板从左向右递减，说明该预测周期下各配置的排名与主标签相同；若不递减，则说明在一个预测周期下有效的惩罚强度未必适用于另一个周期。


# %%
def compact(params: str) -> str:
    """将已声明参数格式化用于标题：`alpha=1000000.0` 显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 若主标签参与拟合，它就排在前面。若子集运行未包含主标签，则按实际拟合的标签排列面板，而非按不存在的标签排序。
panel_labels = [label for label in [primary] if label in charted] + [
    label for label in charted if label != primary
]
order_label = panel_labels[0]
config_order = (
    full.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)
leader = full.sort("ic_mean", descending=True).row(0, named=True)

fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"]
                if (name, label) == (leader["config_name"], leader["label"])
                else COLORS["blue"]
                for name in panel.get_column("config_name")
            ],
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
# 区间范围由数据计算而来，而非预先写定，因此替代文本不会与图形内容发生偏离。
panel_ic = {
    label: full.filter(pl.col("label") == label).get_column("ic_mean") for label in panel_labels
}
panel_spans = ", ".join(
    f"{label} from {panel_ic[label].min():+.3f} to {panel_ic[label].max():+.3f}"
    for label in panel_labels
)
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line and its own "
    f"vertical scale, spanning {panel_spans}. The highest bar anywhere is "
    f"{leader['config_name']} ({compact(leader['params'])}) on {leader['label']} at IC "
    f"{leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 配置排名能否迁移到其他预测周期
#
# 两个面板采用相同顺序，以便回答这一问题；此处用数值而非主观印象来判断：计算两个标签对共同绘图配置的排序之间的秩相关。相关为 1 表示两个预测周期对整个网格的排名完全一致；为零则表示一个预测周期的排序无法说明另一个周期的排序。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    """在两个标签均有观测的范围内，计算二者排序的秩相关。"""
    pair = (
        full.filter(pl.col("label").is_in([label_a, label_b]))
        .select("label", "config_name", "ic_mean")
        .pivot(on="label", index="config_name", values="ic_mean")
        .drop_nulls()
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "configurations": pair.height,
        "rank_correlation": pair.select(
            pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
        ).item(),
    }


transfer = pl.DataFrame(
    [rank_transfer(a, b) for index, a in enumerate(panel_labels) for b in panel_labels[index + 1 :]]
)
transfer

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩的作用
#
# 柱状图混合了三种估计器。单独追踪 Ridge 在不同惩罚强度下的 IC，就能在固定估计器、特征和折的同时，只改变 `alpha`，从而隔离观察收缩的影响。alpha 从各配置声明的参数中读取，而不是从名称中解析，因此曲线展示的就是实际拟合值。
#
# 每个标签各一条曲线，两个预测周期绘制在同一组坐标轴上；这正是同时拟合两个周期的目的：比较最有效的惩罚强度是否相同，以及两条曲线的形状是否一致。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    ridge_labels = [label for label in panel_labels if label in set(ridge.get_column("label"))]
    # 每个标签使用一种颜色。若循环使用较短的调色板，两个标签会获得相同颜色，图例中也会出现两个相同的色块，因此此处会抛出异常。
    curve_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["amber"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
    ]
    if len(ridge_labels) > len(curve_colors):
        raise ValueError(
            f"{len(ridge_labels)} labels carry a Ridge sweep but only {len(curve_colors)} "
            "distinct line colours; add colours rather than letting two labels share one"
        )
    fig_alpha = go.Figure()
    peaks = {}
    for index, label in enumerate(ridge_labels):
        series = ridge.filter(pl.col("label") == label)
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        ridge_ic = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(ridge_ic))
        peaks[label] = (float(log_alpha[peak]), float(ridge_ic[peak]))
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=ridge_ic,
                mode="lines+markers",
                name=label,
                line=dict(color=curve_colors[index], width=2),
                marker=dict(size=7, color=curve_colors[index]),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[ridge_ic[peak]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=curve_colors[index],
                    line=dict(width=2, color=COLORS["neutral"]),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    # 曲线相对于零的位置根据拟合值读取，而非预先断言，因此图形说明不会偏离生成该图的实际运行结果。
    sides = {
        label: ridge.filter(pl.col("label") == label).get_column("ic_mean")
        for label in ridge_labels
    }
    if all((values > 0).all() for values in sides.values()):
        placement = "Every line sits above zero across the grid"
    elif all((values < 0).all() for values in sides.values()):
        placement = "Every line sits below zero across the grid"
    else:
        placement = "The lines cross zero within the grid"
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. "
        f"{placement}. The peak on each line is ringed: {peak_text}.",
    )
else:
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 结果解读
#
# **Ridge 曲线呈单峰形状，是设计矩阵存在共线性的标志。** 惩罚太弱、无法发挥作用时，曲线较平；收缩开始将近似重复的特征组压向共同方向时，曲线上升；惩罚足够强、开始连同噪声一起削弱信号时，曲线下降。在峰值附近，密集收缩的作用接近软主成分投影；从该处到未正则化 OLS 的差距，体现了多重共线性掩盖的那部分信号。若特征集近似正交，同一曲线会接近平坦；在花费计算资源搜索网格前，值得先用自己的数据做这一比较。
#
# **解读排名时必须查看覆盖率列，否则会被误导。** 表中原始 IC 最高的是最强的 L1 设置，但它们不能与其余配置直接比较：在若干折中，它们将除少数特征外的系数全部置零，并在这些日期预测近似常数的值，因此无法计算相关性。其 IC 只是在模型未退化的日期上求平均。不看 `ic_n_days`，表格会让人以为强特征选择胜出；结合该列看，同一张表则显示这些配置在部分样本上失效。一般原则是：若平均指标所用的样本集合由模型自身决定，该指标就不具备可比性。
#
# **在使用相同日期测量的配置中，密集收缩在此优于稀疏选择。** 当特征彼此相关、而非大多无关时，通常会出现这种结果：信息并非集中在少数特征中，因此丢弃特征也会丢失信号。若设计矩阵很宽且确实稀疏——少数有用列混在大量无用列中——比较结果通常相反，这也是网格中同时包含两类惩罚，而非只含一种的原因。
#
# **以上结果都不作出选择。** IC 衡量预测是否正确排序资产，不衡量按其交易的策略扣除成本和换手后是否盈利。这是不同的问题，一个配置可能在前者胜出、在后者失利：若信号排序良好，却在每次再平衡时都重新排列投资组合，交易成本可能会吞噬其优势。模型选择依据本 Notebook 刚发布的模型集合进行验证回测 Sharpe 比较，并在 [`14_backtest`](14_backtest.ipynb) 中完成。
#
# **已知限制。** 此处 IC 是日频秩相关的平均值，没有针对 21 日收益重叠造成的序列相关进行调整，因此它是排序诊断，而非统计检验；`05_evaluation` 会对单个特征进行该项推断。该网格仅在特征和折固定的情况下单维搜索惩罚强度，因此无法说明惩罚与特征或折之间的交互。此处所有数值都基于验证折计算；案例研究运行到本 Notebook 时，这些验证折已经被多次读取。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将检验梯度提升能否发现线性模型完全无法表达的交互，特别是 `04_model_based_features` 中的市场压力状态概率是否会改变动量的价值。
