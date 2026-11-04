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
# <a id="sp-500-equityoptions-sequence-models"></a>
#
# # 标普 500 股票与期权：序列模型
#
# 到目前为止，每个模型族都是逐行读取数据。**序列模型**则读取一个行窗口：对某只股票和某个决策日期，取该日期之前结束的 60 个交易日中该股票自身的期权曲面与价格历史。本 notebook 要回答的是，这个窗口是否包含单行不具备的信息。
#
# **两种架构共同回答这一问题，而并列比较正是重点**。`nlinear` 会从窗口中减去最后一个观测，并用剩余部分拟合一个线性映射来预测目标。它没有记忆，对顺序的感知也仅限于映射中的位置；它之所以出现在序列模型文献中，是因为同时具备记忆和顺序建模能力的架构经常无法胜过它。`lstm_h64` 同时具有两者：门控记忆沿窗口传递状态，并在每一步决定保留什么。若门控模型未能与线性模型拉开差距，就说明窗口中的信息无需记忆也能获取，而额外机制在本面板上没有带来收益。
#
# **窗口不是免费的，其代价体现在行数上**。股票至少需要此前 60 个观测，才能生成第一个预测。在某折的训练窗口内，最早的一些行要用于积累到这一历史长度，而不参与预测。验证行仍保留其历史：每只股票的验证历史会用验证窗口开启前紧邻的观测预热，因此第一个验证日期也能像其他日期一样预测。股票也可能失去全部行——若其进入名单太晚，或历史窗口内存在缺口，就无法积累出可用窗口。第 2 节的计划会报告这些处理后保留下来的行数，也就是本模型实际评估所用的样本。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明序列模型读取了哪些表格模型不读取的信息，以及回看窗口会在拟合前损失多少行。
# - 解释为何没有记忆的线性架构是循环模型必须胜过的基线，而非一个较弱的替代方案。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分模型仍在学习与已经开始拟合训练窗口的情况。
# - 说明为何按每个配置各自的最佳训练轮次比较，是一种看到结果后才作出的选择，以及本案例研究中应在哪一步合法地作出该选择。
#
# **书中参考**：第 13 章第 13.3–13.5 节（时间序列循环网络）；第 6 章第 6.7 节（搜索核算与运行记录），介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`08_tabular_dl`](08_tabular_dl.ipynb) 已拟合基于时点可得信息的神经网络模型群组，本 notebook 是其序列模型对应版本。
#
# **写出内容**：每个“标签—配置”对对应一次训练运行，并为每对及每个轮次检查点写出一套完整验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入具名模型群组。`deep_learning` 菜单还为一个标签声明了第三个配置 `patchtst`；[`10_dl_patchtst`](10_dl_patchtst.ipynb) 会发布该子集，两本 notebook 合在一起覆盖完整的已声明模型族。**模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析序列模型群组。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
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
SUPERSEDES_POPULATION: str = "ffa4bdcec1b4"
DEVICE: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="09_dl_lstm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 选择哪些标签，以及哪些模型
#
# 此处拟合训练菜单为 `deep_learning` 声明的标签；一次运行拟合全部标签，才能与线性、梯度提升和 TabM 模型群组比较：模型族不同，预测目标相同。`fwd_ret_5d` 是决策日期之后五个交易日的股票总收益；`fwd_ret_10d` 是十个交易日的同类收益；`fwd_ret_risk_adj_5d` 则用该五日收益除以自身离散程度的度量。两个 `fwd_dir_*` 分类标签只为线性和梯度提升模型声明，因此在此缺席，而非被筛除。

# %%
declared_labels(study, "deep_learning")

# %% [markdown]
# `SEQUENCE_CONFIGS` 是本 notebook 从已声明模型族中选取的子集。菜单声明了三种架构；第三种 `patchtst` 只在一个标签上声明，并由 [`10_dl_patchtst`](10_dl_patchtst.ipynb) 发布。将其拆分是章节组织决定，而非建模决定——两本 notebook 使用同一菜单和同一组折，它们的模型群组合起来才是完整的已声明模型族。
#
# 每个名称都会解析到 `case_studies/config/` 下的预设文件。`lookback` 是每个输入窗口使用的历史观测数，三个架构都相同，因此评估样本相同，结果差异来自架构。`hidden_size` 是 LSTM 状态的宽度，`n_layers` 是数据经过的循环层数。`dropout` 是每次训练时随机关闭的单元比例。
#
# `n_epochs` 和 `checkpoint_interval` 与架构一同声明，而非在此传入，因为它们决定每个配置必须生成多少套预测：训练 100 轮、每隔 5 轮保存一次，共 20 套；若运行静默地少训练几轮，就会在同一名称下发布不同的模型群组。

# %%
SEQUENCE_CONFIGS = ("nlinear", "lstm_h64")
declared = load_model_configs(study, "deep_learning", config_names=list(SEQUENCE_CONFIGS))
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or list(SEQUENCE_CONFIGS),
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 会进一步缩小本 notebook 的运行范围，因此缩减运行声明的成员集与已发布模型群组不同。模型群组一经写出便不可变，所以此类运行必须使用自己的名称发布：否则在全新工作区中会将不完整快照登记为已发布群组；若该群组已存在，注册表则会拒绝写入。比较时应使用标签—配置对，而非行数，因为不同子集的行数可能相同。
#
# 同一单元格还会检查计算设备。同一网络在 GPU 和 CPU 上训练时，求和顺序不同，最终权重也不同；因此设备是拟合模型的一部分，并记录在计算身份中，而非作为附注。若请求 GPU，运行器会拒绝改用 CPU，以免在已发布名称下发布不同模型。因此，在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元格停止；若要在该机器上拟合相同网格，应设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
print(f"training device: {device}")

narrows = set(zip(configs["label"], configs["config_name"], strict=True)) != set(
    zip(declared["label"], declared["config_name"], strict=True)
)
if (narrows or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not this notebook's declared slice on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the sequence population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单条目说明要拟合哪种网络，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时有特征行和标签；对于序列模型，也不说明哪些配对此前有 60 个观测。**解析**请求时会查明所有这些内容。
#
# 解析会读取输入，但不会进行拟合，因此可在任何训练开始前检查下方计划。需要核对四项：
#
# - **同一标签下每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都相同**。它们分别表示设计矩阵宽度、股票数量，以及待预测的“股票—日期”对数量。若某行不同，就说明该配置与相邻配置在不同样本上评估，结果不可比较。*不同标签之间*这些值会不同，因为十日收益窗口比五日窗口更早结束。
# - **同一标签下的 `eligible_rows` 少于表格特征族的相应数值**。序列预测需要此前有完整且无缺口的观测窗口，因此被排除的是历史太短、尚未积累足够观测的股票，或窗口内日历存在缺口的时段。序列模型与表格模型结果因此基于不同样本；第 4 节的 `full_coverage` 会在本模型族内部标记覆盖完整的行，而 [`13_model_analysis`](13_model_analysis.ipynb) 则需在跨模型族比较时考虑这种差异。
# - **所有行的 `folds` 相同**，并等于 `05_evaluation` 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**。不得包含留出期末端：留出集只在案例研究末尾评分一次；若它出现在该窗口内，就表示它已被用于选择。
#
# 每行还带有 `training_hash`，即该次计算的身份标识，由所有可能改变结果的内容（包括设备和回看长度）推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其组成及其含义。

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
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型群组
#
# `run_model_population` 会拟合每个已解析请求。对每项请求，它遍历各折，并在每折中：
#
# 1. 取出该折训练窗口内的行，并将其切分为彼此重叠、每个含 60 个观测的窗口；每个窗口只属于一只股票，且在其预测时间戳之前结束；
# 2. 将特征缺失值替换为零，再将每列标准化为零均值、单位方差。均值和尺度都在替换后的训练行上计算，并原样应用于验证行，因此验证窗口中测得的任何信息都不会进入拟合；
# 3. 按声明的轮数训练，并每隔 5 轮将权重写入磁盘；
# 4. 使用每一组已保存的权重预测该折的验证行。
#
# **序列窗口不会跨股票，且只读取当时可观测的信息**。不同股票和不同折之间都会重置隐藏状态，因此预测所用的 60 个观测始终来自同一只股票。窗口也不局限于训练区间：每只股票的验证历史会用验证窗口开始前紧邻的行预热，后续验证日期还能读取更早的验证行。窗口中只包含预测时间戳时已经存在于数据表中的特征值，不会读取该预测区间的标签，因此不会越过各折针对标签设置的清除间隔。
#
# 第 4 步使一次训练运行产生 20 个结果。各折预测会按检查点拼接成覆盖整个验证期的一条序列，每条序列都会作为具有独立身份的预测集单独登记。
#
# **该调用发布的是一个模型群组**：一个具名且不可变的预测集列表，列出它将生成的所有预测集。列表在首次拟合前根据已解析的规格计算并写定，此后其中每个成员都必须存在且完整。这样成员集合才有明确边界：它由此处列出的身份组成，而不是由注册表中碰巧存在的 `deep_learning` 行决定。因此，若某个配置抛出异常，整个调用都会失败，而不会发布一个缺少成员的模型群组。已完成的内容仍保留在注册表中，再次运行时只会训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行取代的模型群组哈希；由于这是以该名称发布的第一代版本，因此该值为空。模型群组是预测身份的集合；凡是会改变训练身份的内容（例如轮次安排、回看长度、设备或配置菜单发生变化），都会使同一名称对应不同的模型群组。若未说明它取代哪个快照，注册表就会拒绝写入。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-sequence-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 并非零。每个身份都会根据输入重新推导；注册表中已有匹配的行和保存的权重，因此运行器会返回已存储的结果，而不会再次训练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每行对应一个标签、配置和训练轮次检查点；结果从注册表中读回，并与已声明的参数合并，以便在结果旁显示架构。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对股票排序，再按这些股票随后实现的收益排序，计算两组排序的相关性，并对验证期内的日相关系数取平均。它衡量模型能否正确排列横截面股票，0 表示不存在这种关系。
#
# `ic_n_days` 是产生有效相关系数的验证日期数，它决定下方哪些行可以相互比较。如果网络已稳定为对某个日期的所有股票给出几乎相同的预测值，该日期就没有可排序的差异，因此不会计入平均值。`full_coverage` 标记在该标签提供的每个日期上都完成测量的行，下方所有图表都只使用这些行。
#
# **覆盖率按标签内部判断，而非跨标签判断**；此处每项汇总也采用这一口径。十日远期窗口比五日窗口更早结束，因此使用一个全局最大值会把整个标签标记为不完整，而原因与任何模型都无关。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("sequence execution returned a partial prediction set")
if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population declared before fitting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若拟合了主要标签，则该标签排在最前。若子集运行未包含主要标签，面板就按实际拟合的标签排序，而不会把缺席的标签排在前面。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
pairs = catalog.select("label", "config_name").unique().height
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(12)

# %% [markdown]
# <a id="memory-against-no-memory-on-each-label"></a>
#
# ### 逐个标签比较有记忆与无记忆架构
#
# 每行对应一个标签和一种架构。该表适合在同一标签的两行之间比较：两种架构读取相同窗口、使用相同折，唯一差异是是否沿窗口传递状态。按标签和配置名称分组后，每行自然只对应一个配置，因此行中报告的变化范围来自不同训练轮次，而非配置网格。
#
# 标签声明了对应方向标签时，才会出现 `auc_mean_daily`。回归行本身没有类别，因此会将其作为排序信号，针对对应方向标签的取值评分：`fwd_ret_5d` 对应 `fwd_dir_5d`，`fwd_ret_10d` 对应 `fwd_dir_10d`。这些方向标签是在 [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 中拟合的，而非在此处拟合。`fwd_ret_risk_adj_5d` 未声明对应标签，因此没有 AUC；其中的 null 表示未计算。

# %% tags=["results"]
by_architecture = (
    catalog.filter("full_coverage")
    .group_by("label", "config_name")
    .agg(
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").max(),
        ic_high=pl.col("ic_mean").max(),
        ic_low=pl.col("ic_mean").min(),
        epoch_at_high=pl.col("checkpoint_value").sort_by("ic_mean").last(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
    )
    .sort("label", "config_name")
)
by_architecture

# %% [markdown]
# **`epoch_at_high` 是诊断信息，不是结果。**它指出每个配置在自己的曲线上何时达到峰值；若把两个 `ic_high` 值当作架构间的竞赛，就等于比较它们各自看过结果后挑出的最佳轮次。只有在 [`14_backtest`](14_backtest.ipynb) 中才会合法地进行这种选择：所有模型族的每个检查点都按同一验证标准竞争，胜出的结果会被带入后续流程。此处该列另有用途：若某架构的最高点在最后一个检查点，它可能尚未完成学习；若最高点很早出现，则此后一直在拟合训练窗口。

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮次会怎样
#
# 每条线在对应标签的面板中追踪一个配置随训练轮次增加而变化的样本外 IC。这正是设置检查点维度要生成的图：它能区分两种单个训练结束数值无法区分的情况。
#
# 曲线先升后降，说明存在一个内部最优点：网络起初仍在学习，随后开始以损害验证折表现为代价拟合训练窗口。若曲线在零附近无趋势地徘徊，说明一开始就没有可学的信号，其最高点只是噪声碰巧达到峰值的位置。这两种情况都会产生看似不错的最大值，因此配置并不按最大值评判。
#
# 各面板共用一个纵轴尺度。将面板上下排列，才能比较不同标签；若分别缩放以填满各自的行，三个不同的变化范围看起来就会一样。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 使用菜单顺序，也就是第 1 节展示的顺序，并将无记忆基线排在最前。若按格式化后的参数字符串排序，则会改按架构名称排列。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
line_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["positive"]]
if len(config_order) > len(line_colors):
    raise ValueError(
        f"{len(config_order)} configurations against {len(line_colors)} distinct line colours; "
        "add colours rather than letting two configurations share one"
    )
color_of = dict(zip(config_order, line_colors, strict=False))

fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in config_order:
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        if not series.height:
            continue
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=row == 1,
                line=dict(color=color_of[config_name], width=2),
                marker=dict(size=5, color=color_of[config_name]),
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    # `shared_yaxes` 用于匹配不同列的坐标轴，因此只有一列时不会起作用。将每一行的纵轴与第一行匹配，才能让所有标签共用同一纵轴尺度。
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against training epoch, by architecture and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 每个面板的取值范围及其有多少条线穿过零点，都是当前数据帧中的事实；因此描述直接读取这些数值，而不预先断言下一次运行未必出现的曲线形态。
panel_facts = {
    row["label"]: row
    for row in curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts, one panel per label sharing a vertical scale, of mean validation "
    "information coefficient against training epochs completed, one line per architecture with a "
    f"dashed zero line in each panel. Counted from the frame: {panel_text}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **基线承担着实际作用，并非只是占一个位置。**`nlinear` 去掉每个窗口的水平值，并对剩余部分拟合一个线性映射。循环模型相较于它增加的所有机制——沿窗口传递的状态、决定保留哪些信息的门控——都必须体现在同一标签下两条曲线的差距中，否则在本面板上就不值得付出额外代价。
#
# **回看长度既是建模决策，也是样本决策。**每个窗口需要 60 个观测，因此每折最早的一些行不会得到预测，存续时间短的股票甚至可能完全不符合条件，所以该模型族的评估行数少于表格模型族。计划中的 `eligible_rows` 会显示这一点；这也是跨模型族比较 IC 时需要查看覆盖率列，而不能只看行数的原因。
#
# **此处不进行选择。**两种架构在每个已声明标签上的所有检查点都会登记；哪些结果进入下一阶段，由 [`14_backtest`](14_backtest.ipynb) 根据扣除成本后的验证回测夏普率决定。上方曲线展示训练长度对排序指标的影响，但不作任何选择。
#
# **下一步**：[`10_dl_patchtst`](10_dl_patchtst.ipynb) 发布已声明模型族的剩余部分；[`13_model_analysis`](13_model_analysis.ipynb) 将其与其他模型族进行比较。
