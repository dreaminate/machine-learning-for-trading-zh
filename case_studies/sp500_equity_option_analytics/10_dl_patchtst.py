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
# <a id="sp-500-equityoptions-patched-attention"></a>
#
# # 标普 500 股票与期权：分块注意力
#
# [`09_dl_lstm`](09_dl_lstm.ipynb) 拟合了两种逐个观测读取窗口的序列架构：一种是没有记忆的线性映射，另一种是在窗口中传递状态的门控记忆。本 notebook 拟合菜单声明的第三种架构，它以不同方式读取同一个窗口。
#
# **分块 Transformer 将窗口切成连续区段，并把每个区段视为一个 token。**60 个观测会变成少数几个 patch，注意力机制处理的是这些 patch，而不是 60 个时间步。由此带来两点：注意力机制会直接比较每个 patch 与其他所有 patch，因此窗口开头与结尾之间的关系不必像循环模型那样逐步传递才能保留下来；注意力层看到的序列也更短，这使得在如此长度的窗口上使用注意力机制的计算成本可以承受。
#
# **patch 大小是建模选择，也就是对粒度的选择。**同一 patch 内的观测会先汇总，之后才交给注意力机制，因此细于一个 patch 的结构必须在汇总后仍能保留下来。较大的 patch 能缩短序列，但会降低分辨率；较小的 patch 保留分辨率，同时也让注意力机制有更多内容可比较。
#
# **这种架构只在一个标签上声明，这限制了本 notebook 能得出的结论。**菜单只为主要标签声明了 `patchtst`，因此与同族架构不同，这个模型群组在另外两个目标上没有对应行；此处也无法区分结果来自架构本身，还是来自该特定目标的偏好。第 1 节会报告菜单实际声明的内容，而不作假设。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 说明注意力机制看到窗口前，分块操作对窗口做了什么，以及较大的 patch 会牺牲什么。
# - 解释为何对 patch 计算注意力的成本可以接受，而对原始时间步计算注意力则不行。
# - 阅读样本外排序准确度随训练轮次变化的曲线，并区分模型仍在学习与已经开始拟合训练窗口的情况。
# - 说明单标签模型群组无法确立什么结论，以及需要多个标签的比较会在哪里进行。
#
# **书中参考**：第 13 章第 13.6 节（时间序列中的注意力与 Transformer 架构）；第 6 章第 6.7 节（搜索核算与运行记录），介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`09_dl_lstm`](09_dl_lstm.ipynb) 已拟合已声明的 `deep_learning` 模型族中的其余架构，本配置与其共享回看长度和轮次安排。
#
# **写出内容**：写出一次训练运行，并为每个训练轮次检查点写出一套完整验证预测，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 目录下，并归入具名模型群组。与 `09_dl_lstm` 的模型群组合并后，即覆盖已声明的完整模型族。**模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，不在此处进行。**

# %%
"""在滚动前推折上拟合已声明的期权分析分块 Transformer 模型群组。"""

import plotly.graph_objects as go
import polars as pl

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
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "af58ce93d6d2"
DEVICE: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="10_dl_patchtst",
)

# %% [markdown]
# <a id="1-which-labels-and-which-model"></a>
#
# ## 1. 选择哪些标签，以及哪种模型
#
# `declared_labels` 会报告训练菜单中声明了 `deep_learning` 的所有标签。下方配置表是该菜单中名为 `patchtst` 的子集；两者之间的差异是本 notebook 必须面对的事实：该模型族中的其他架构在三个回归标签上都有声明，而此架构没有。
#
# `patch_size` 表示多少个连续观测合并为一个 token；`d_model` 表示每个 token 嵌入的表示维度；`n_heads` 表示并行进行的注意力比较数；`n_layers` 表示序列经过该区块的次数。`lookback` 与该模型族的其他架构相同，因此输入窗口与 `09_dl_lstm` 读取的窗口一致，模型群组之间的差异来自架构，而非样本。
#
# `n_epochs` 和 `checkpoint_interval` 来自预设文件，而非在此设置，因为它们决定该配置应生成多少套预测：训练 100 轮、每隔 5 轮保存一次，即需生成 20 套；若运行静默地少训练几轮，就会在同一名称下发布不同的模型群组。

# %%
declared_labels(study, "deep_learning")

# %%
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=["patchtst"],
)
declared = load_model_configs(study, "deep_learning", config_names=["patchtst"])
if not configs.height:
    raise RuntimeError("no declared label names patchtst under deep_learning")
configs

# %% [markdown]
# `LABELS` 会将运行范围缩小到菜单声明内容以下，因此缩减运行声明的成员集与已发布模型群组不同。模型群组一经写出便不可变，所以此类运行必须使用自己的名称发布，而不能以已发布名称登记不完整快照。
#
# 同一单元格还会检查计算设备。同一网络在 GPU 和 CPU 上训练时，求和顺序不同，最终权重也不同；因此设备是拟合模型的一部分，并记录在计算身份中，而非作为附注。若请求 GPU，运行器会拒绝改用 CPU，以免在已发布名称下发布不同模型。因此，在没有 NVIDIA 显卡的机器上，本 notebook 会在下一个单元格停止；若要在那里拟合同一配置，应设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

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
        f"which is not the declared patchtst catalog on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the patched-attention population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declaration-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单条目说明要拟合哪种网络，但不说明当前有哪些特征列、滚动前推折边界在哪里，或哪些“股票—日期”对同时有特征行和标签；对于序列模型，也不说明哪些配对此前有完整的回看窗口。**解析**请求时会查明这些内容，但不会进行拟合，因此可在任何训练开始前检查计划。
#
# - **`eligible_rows` 少于表格模型族在同一标签上的报告值**。预测需要此前有完整且无缺口的观测窗口，因此被排除的是历史太短、尚未积累足够观测的股票，或窗口内日历存在缺口的时段。此值应与 `09_dl_lstm` 对该标签的报告一致，因为两者共享回看长度；若数值不同，就说明两个模型群组基于不同样本评估，结果无法直接比较。
# - **`folds` 等于** `05_evaluation` 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**。不得包含留出期末端：它只在案例研究末尾评分一次。
# - **`checkpoints` 是轮次安排**，将其乘以行数即可得到本 notebook 即将创建的候选模型数量。
#
# 每行的 `training_hash` 是该次计算的身份标识，由所有可能改变结果的内容推导而来，其中包括设备、回看长度和 patch 大小。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其组成。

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
# `run_model_population` 会遍历各折。每折中，它会将训练行切分为彼此重叠的窗口，每个窗口只属于一只股票且在预测时间戳之前结束；将特征缺失值替换为零，再对每列进行标准化，均值和尺度在训练行上测量并原样应用于验证行；随后按声明的轮数训练，每隔 5 轮写出权重，并使用每组已保存的权重预测该折的验证行。
#
# **窗口不会跨越股票，且只读取当时可观测的信息。**预测所用的观测始终属于对应股票。它们不局限于训练窗口：每只股票的验证历史会用验证窗口开始前紧邻的行预热，后续验证日期会读取更早的验证行——即预测时间戳时已经存在于数据表中的特征值，不会读取该预测区间的标签。各折针对标签设置的清除间隔不会被跨越。
#
# 该调用发布的是一个**模型群组**：一个具名且不可变的预测集列表，在首次拟合前根据已解析的规格计算得出。此后每个成员都必须存在且完整，因此任何失败都会使整个调用失败，而不会发布一个缺少成员的模型群组。已完成的内容仍保留在注册表中，再次运行时只会训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行取代的模型群组哈希；由于这是以该名称发布的第一代版本，因此该值为空。凡是会改变训练身份的内容（如轮次安排、回看长度、patch 大小或设备发生变化），都会使同一名称对应不同的模型群组；若未说明它取代哪个快照，注册表就会拒绝写入。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-patchtst-validation-v1"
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
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每行对应一个训练轮次检查点。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对股票排序，再按这些股票随后实现的收益排序，计算两组排序的相关性，并对验证期内的日相关系数取平均。0 表示不存在这种关系。
#
# `ic_n_days` 是产生有效相关系数的验证日期数。如果网络已稳定为对某个日期的所有股票给出几乎相同的预测值，该日期就没有可排序的差异，因此不会计入平均值；所以评分日期较少的检查点，其 `ic_mean` 是在与相邻检查点不同的样本上计算的。`full_coverage` 标记在该标签提供的每个日期上都完成测量的行。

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
    .sort("label", "checkpoint_value")
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("patched-attention execution returned a partial prediction set")
if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population declared before fitting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
print(f"{catalog.height} candidate models across {len(present)} label(s)")
print(f"primary label fitted here: {primary in present}")
catalog.select(
    "label",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "full_coverage",
)

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮次会怎样
#
# 这条线追踪样本外 IC 随训练轮次增加的变化，能区分两种单个训练结束数值无法区分的情况。
#
# 曲线先升后降，说明存在一个内部最优点：网络起初仍在学习，随后开始以损害验证折表现为代价拟合训练窗口。若曲线在零附近无趋势地徘徊，说明一开始就没有可学的信号，其最高点只是噪声碰巧达到峰值的位置。这两种情况都会产生看似不错的最大值，因此配置并不按最大值评判，也因此会登记每个检查点，而非只登记表现最好的一个。

# %%
curve = catalog.filter("full_coverage").sort("label", "checkpoint_value")
fig = go.Figure()
for label in sorted(set(curve.get_column("label"))):
    rows = curve.filter(pl.col("label") == label).sort("checkpoint_value")
    fig.add_trace(
        go.Scatter(
            x=rows.get_column("checkpoint_value").to_list(),
            y=rows.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS["blue"] if label == primary else COLORS["recede"], width=2),
            marker=dict(size=5),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Mean IC (validation)")
fig.update_xaxes(title_text="Training epochs completed")
fig.update_layout(
    title="Validation IC against training epoch",
    height=460,
    width=880,
    margin=dict(t=90),
)
# 这条线的取值范围及其相对零点的位置，都是当前数据帧中的事实；因此描述会统计这些数值，而不预先断言下一次运行未必出现的曲线形态。
spans = "; ".join(
    "{} spans {:+.4f} to {:+.4f} with {} of {} checkpoints above zero".format(
        row["label"], row["lo"], row["hi"], row["above"], row["total"]
    )
    for row in curve.group_by("label")
    .agg(
        lo=pl.col("ic_mean").min(),
        hi=pl.col("ic_mean").max(),
        above=(pl.col("ic_mean") > 0).sum(),
        total=pl.len(),
    )
    .sort("label")
    .iter_rows(named=True)
)
show_plotly_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epochs completed, one "
    f"line per fitted label with a dashed zero line. Counted from the frame: {spans}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **单标签模型群组无法区分架构与目标的影响。**该模型族的其余架构是在三个标签上拟合的，因此若某种模式在三个标签上都成立，就能作为关于架构的证据。此处只有一个标签，这条曲线无论呈现什么，都只能共同反映该架构在这个目标上的表现。若将其解读为关于分块注意力的一般性结论，就等于试图从一个标签的证据中得到超出该单一标签证据范围的结论。
#
# **patch 大小没有经过搜索。**目前只声明并拟合了一个取值，因此此处无法说明较粗或较细的 patch 是否更适合读取这一曲面。只有再增加一个预设并将其列入该标签的 `deep_learning` 菜单，本 notebook 才能回答这个问题；目前 patch 大小只是固定假设，并未经过检验。
#
# **此处不进行选择。**所有检查点都会登记；哪些结果进入下一阶段，由 [`14_backtest`](14_backtest.ipynb) 根据扣除成本后的验证回测夏普率决定。
#
# **下一步**：[`11_latent_factors`](11_latent_factors.ipynb) 将转向潜在因子模型族；[`13_model_analysis`](13_model_analysis.ipynb) 会比较迄今拟合的所有模型族。
