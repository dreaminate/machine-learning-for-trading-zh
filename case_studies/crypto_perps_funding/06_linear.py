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
# <a id="crypto-perpetuals-a-design-matrix-that-is-mostly-one-number"></a>
#
# # 加密货币永续合约：特征矩阵中的多数列都在测量同一量
#
# 永续期货没有到期日，因此没有机制会迫使其价格向现货收敛。交易所改用**资金费率**：当永续合约价格高于现货时，多头向空头付费，支付金额随价差变化。该价差——即**溢价**——是本案例研究的核心量，特征集也主要由它构成。半数以上的列名中包含 `premium`：溢价水平、六个预测期上的变化、四个窗口上的波动率、两个窗口上的 z-score、三个窗口上的分位位置、秩及横截面 z-score。另有六列描述溢价所产生的资金费率，其余则是少数波动率估计值和两个市场状态概率。
#
# 因此，这个设计矩阵不只是存在共线性：它用多种方式测量同一个经济量，只有少数列描述其他信息。这使它成为九个案例研究中最适合观察惩罚项实际作用的例子。**正则化**会在拟合目标中加入系数规模惩罚，而两种惩罚形式在此产生相反效果。**Ridge** 将权重分散到整个溢价特征块，近似于对同一事物的多种测量取平均。**Lasso** 保留少数列并将其余列的系数置零；面对一组近似重复的列，它等于在携带相同信息的测量中作选择；随着惩罚增强，最终会把整个特征块都丢弃。
#
# 此处有两折，而非八折：流动性较高的永续合约资金费率历史较短，`05_evaluation` 根据实际数据确定滚动前推计划，而非选取一个方便的折数。下方所有结果都基于两个验证年份。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 查看案例研究针对某个标签声明的模型集合，并说明每个声明名称对应哪种估计器及其超参数。
# - 将这些声明绑定到磁盘上的数据，并在拟合前检查所有配置是否都基于相同 symbol、相同日期和相同交叉验证折进行评估。
# - 在滚动前推折上拟合一组模型，并为每个配置发布一套完整的验证预测。
# - 读取运行所保存的系数，统计 L1 惩罚路径上非零系数的数量，并识别路径最终缩减为单列的位置。
# - 正确解读稳定的负信息系数：它表示训练窗口拟合出的关系方向与验证期实现的方向相反，而非关系不存在。
# - 将自己的配置运行结果写入独立副本的运行日志，并与此处发布的配置在同等条件下比较。
#
# **书中参考**：第 11 章（机器学习流水线）。第 6 章第 6.7 节（搜索计数与运行日志）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折。
#
# **写入内容**：每个配置对应一次训练运行和一套完整的验证预测，存入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，并按命名模型集合分组。
# [`13_backtest`](13_backtest.ipynb) 会读取该模型集合，将每个成员与等权基准比较，并根据验证回测 Sharpe 进行选择。**选择在该步骤进行，而非此处。**本 notebook 按信息系数为配置排序，用来展示正则化对冗余特征集的影响；该排序不作任何选择。

# %%
"""在滚动前推折上拟合已声明的加密货币永续合约线性模型集合。"""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    Result,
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
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 标签与模型选择
#
# 标签是模型要预测的目标。本案例研究在 `config/setup.yaml` 中定义了四种标签。主标签 `fwd_ret_8h` 是决策后的一个资金费率周期收益；策略章节也在这一预测期交易，与资金费率实际支付时点一致。`fwd_ret_24h` 将同一思路扩展到三个周期；`fwd_dir_8h` 和 `fwd_dir_8h_3c` 则是分类变体，预测变动方向而非幅度。
#
# **本 notebook 会拟合所有已声明标签。**每种标签都有自己的训练菜单 `config/training/{label}.yaml`，按模型系列列出要拟合的配置名称；notebook 会拟合这些菜单的并集。若某个标签没有菜单文件，就没有声明任何配置，也没有模型可拟合；下方标签是声明了线性模型的标签。
#
# 将四种标签一起拟合，才能比较不同建模形式。`fwd_ret_8h` 和 `fwd_dir_8h` 描述相同预测期内的同一变动，一个预测幅度，一个预测方向。要判断方向是否更容易预测，就应比较基于相同特征和相同交叉验证折拟合的两个模型集合。若每次只运行一个标签，就只能从不同运行中手动拼接比较结果；在此之前，四个已声明标签中有三个不会被拟合。若只想运行部分标签，可设置 `LABELS`；默认运行菜单中声明的所有标签。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都会解析到共享目录 `case_studies/config/{model_type}/` 下的预设文件，其中保存该配置的超参数。下方数据框展示上述所有标签的菜单，并将每个名称解析为相应估计器类及其构造参数。方向标签的菜单比收益标签短，因为收益网格中的部分估计器没有对应的分类器。若要更改运行内容，应修改菜单或预设文件，而非本 notebook。
#
# 该网格涵盖惩罚项的两种形式：
#
# - **Ridge** 对系数平方和施加惩罚，使相关特征的系数向彼此靠拢，同时保留所有特征；惩罚强度由 `alpha` 控制。网格中的 `alpha` 按 10 的幂递增，跨越十个数量级，因为合适取值取决于设计矩阵的尺度和共线性，而二者事先都未知。
# - **Lasso** 对系数绝对值之和施加惩罚，会使其中一些系数精确变为零，因此它会筛选特征，而不只是收缩系数。**ElasticNet** 将两种方式结合起来。
#
# 此处的 Lasso 和 ElasticNet 使用 `alpha_frac`，而非直接指定惩罚值。每一折都有一个阈值惩罚 $\alpha_{\max}$，即使所有系数归零的最小惩罚值，并根据该折数据单独计算。`alpha_frac` 表示应用该阈值的比例，因此同一个 `alpha_frac` 在所有折中含义一致，而固定惩罚值在不同折中会代表不同强度。它也使 L1 网格可按路径解读：配置按其向完全压零推进的程度排序。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行所声明成员与规范模型集合不同。模型集合一经写入就不可变，所以此类运行必须使用自己的名称发布：否则在新工作区中会以规范名称登记不完整快照；若完整模型集合已经存在，登记表则会拒绝写入。将已加载的行与完整声明目录比较，可以发现任一参数造成的缩减，并在此处直接报告，而非等到数个单元之后才通过哈希错误发现。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将模型声明绑定到数据
#
# 菜单项说明要拟合哪种估计器，但不会说明当前有哪些特征列、滚动前推折的边界在哪里，或哪些 symbol-时间戳组合同时具有特征行和标签。**解析请求**会读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合预计要预测的精确行集合，并将依赖数据的超参数转换为实际使用的数值——对于 Lasso，即每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析过程只读取输入，不执行拟合，因此可以在任何计算开始前检查下方计划。需要检查三项内容：
#
# - **所有行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 必须一致。**它们分别表示设计矩阵的列数、永续合约数量，以及待预测的 symbol-时间戳对数量。此处所有配置读取相同的特征矩阵，因此若某行不同，就说明该配置使用的样本不同于其他配置，结果也无法与之比较。
# - **所有行的 `folds` 必须一致**，并等于 `05_evaluation` 确定的滚动前推切分数量。
# - **`validation_start` 和 `validation_end` 必须界定开发样本。**留出集尾部不能出现在其中：它会在案例研究末尾评估一次；若此窗口包含任何留出数据，就意味着留出集已被用于作出选择。
#
# 每行还包含一个 `training_hash`，用于标识本次计算，由所有可能改变结果的因素共同生成。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了其组成和用途。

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
# `run_model_population` 会拟合所有已解析的请求。对每个请求，它会遍历各折并依次执行：
#
# 1. 取出该折训练窗口内的行；
# 2. 用该列在训练窗口内的中位数填补缺失特征值，再将每列标准化为均值 0、方差 1。填补值和标准化参数都只使用训练行拟合，再应用于验证行，因此验证窗口的信息不会进入拟合；
# 3. 使用该折已解析的参数拟合估计器；
# 4. 预测该折验证行。
#
# 各折预测会拼接成覆盖整个验证期的序列，这就是滚动前推预测集的定义：每个日期的预测都来自只看过此前数据的模型。随后，此次运行会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，并保存基于预测计算的指标。写入按配置逐个进行，而非全部完成后一次性写入，因此若中断，只会影响正在处理的配置。
#
# 所有拟合线性模型的案例研究都调用同一运行器，这使它们的结果具有可比性。与梯度提升或神经网络不同，线性模型没有值得单独评分的中间状态：每个配置只拟合一次，因此只有一个检查点，也没有学习曲线可绘制。
#
# **该调用发布的是一个模型集合**：一份带名称、不可变的预测集清单。清单会在首次拟合前根据已解析的模型规格计算并写入；之后清单中的每个成员都必须存在且完整。正因如此，若某个配置运行时报错，整个调用都会失败，而不会发布少一个成员的不完整集合。
#
# **一个模型集合覆盖所有标签**，因为一次运行会拟合全部标签，而模型集合即为该运行声明的内容。模型集合一经写入即不可变：若要在已存在的名称下登记一组不同成员，调用方必须指定它要替代的快照，否则登记会被拒绝。因此，如果 notebook 仍按每次运行一个标签、但都使用同一名称，第一次运行会发布首个标签，第二次就会被拒绝；在本 notebook 将所有标签合并拟合之前，曾发生过这种情况。已完成的运行会保留，重跑时只拟合缺失项。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替代的模型集合哈希。更改估计器参数会像更改菜单一样改变每项训练标识，因此即使名称相同，重拟合也会产生不同模型集合；若未说明要替代哪个快照，`OfficialPopulation.create` 就会拒绝写入。拒绝发生在首次拟合前，而非整个搜索结束后：`run_official_models` 先创建集合快照，再执行拟合，因此无法指出前序快照的运行会立即失败，而非完成整轮搜索后才失败。无论调用方如何指定，完全相同的成员列表都会视为无操作；因此仅在成员列表确实变化时才需要设置该参数。

# %%
population_name = POPULATION_NAME or "crypto_perps_funding-linear-validation-v1"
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
# 第二次运行时，`reused` 不会是零。每项运行标识都会根据输入重新推导；若登记表已有匹配行，运行器会直接返回已存结果，而非再次拟合。因此，不修改内容重跑本 notebook，只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。若要添加运行，请在某个工作区中打开研究；工作区有独立的登记表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("crypto_perps_funding", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_8h"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 会拟合菜单中已声明配置的子集；若输入菜单未声明的名称，会直接报错，而不会静默地少拟合几个模型。若要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并在相应标签菜单的 `linear:` 下列出 `ridge_a3.0`。修改现有预设会改变配置标识，因此新结果会作为新行登记在旧结果旁边，而非覆盖旧结果。
#
# 为该运行指定独立的 `population_name`：一个名称永久对应一组模型成员，若将它用于另一组成员则会报错。所有下游环节都读取登记表，而非 notebook，因此在此生成的预测会与随项目提供的预测一样，在工作区内接受选择和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余细节，包括如何先在缩小后的投资范围上试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置和标签各有一行，从登记表读取。`ic_mean` 是**信息系数**：在每个验证时间戳上，先按模型预测为合约排序，再按其随后实现的收益排序，计算两组排序的相关性，并对验证期内的相关性取平均。它衡量模型是否能正确排列合约；零表示没有关系，正值表示方向正确，负值表示方向相反。
#
# `ic_n_days` 表示能够计算出有效相关性的验证时间戳数量。若模型系数都收缩为零，它就会为每个合约预测相同值；常量与任何变量都无法计算秩相关。因此，这些时间戳不会提供信息，而该配置的 IC 就会基于比其他配置更小的样本计算。`full_coverage` 标记使用了全部可评分时间戳的配置。
#
# **覆盖率应在每个标签内部判断，而非跨标签比较。**各标签可评分的时间戳数量原本就不同：`fwd_ret_24h` 的每个观测跨三个资金费率区间，因此会比 `fwd_ret_8h` 更早耗尽前向窗口。若用一个全局最大值作为所有配置的参照，就会把该标签的全部配置错误地标记为不完整，原因与模型无关。应以每个标签自身的最大值为参照。方向标签不受影响——其 IC 对连续收益计算，而非对二值编码计算，因此可提供与 `fwd_ret_8h` 相同的时间戳。恒定方向的时间戳影响的是 AUC 覆盖率，下一段会说明。
#
# `auc_mean_daily` 使用分类器同样的预测值。在每个时间戳上，枚举一对收益为正和负的合约，统计模型正确排列它们的比例，再对整个验证期取平均。随机猜测的 AUC 为 0.5。该指标也先在各时间戳内计算，再取平均，与 `ic_mean` 的结构相同；因此二者回答同一个问题：模型在单个时点对合约排序的能力如何；若全市场整体朝模型押注的方向移动，两者都不会因此额外加分。
#
# **两者的计算时间戳并不相同，区别体现在 `auc_n_days` 中。**AUC 配对要求一个合约收益为正、另一个为负，因此在整个横截面同步涨跌的时点无法计算 AUC，但仍可计算秩相关。验证期的 2,189 个时间戳中有 540 个因此被排除，约占四分之一；这并非随机抽掉的四分之一，而恰好是整个横截面同步变动的时点。应结合两列一起读取。`full_coverage` 只根据 `ic_n_days` 判断，不代表 AUC 覆盖率。
#
# 展示两种指标，是因为有些模型拟合收益幅度，有些则不拟合。`fwd_dir_8h` 将与 `fwd_ret_8h` 同一预测期的收益转换为方向标签；`fwd_dir_8h_3c` 则将方向分成三类而非两类。此次运行拟合了全部标签，因此两种建模方式位于同一目录，使用相同交叉验证折和特征；方向是否比幅度更容易预测，将由下方数据框回答，而非预先断言。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "auc_n_days",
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
    "auc_mean_daily",
    "auc_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="what-each-label-reached"></a>
#
# ### 各标签的结果
#
# 每个标签一行，包含该标签实际绘制的配置。这是下方比较所用的数据框，因此文字中引用的数值都来自这里，而非其他子集：`best_ic` 是该标签覆盖完整的最佳结果；若某个覆盖不完整的配置仅在较少时间戳上得分更高，它就不等同于全体配置中的最佳结果。

# %% tags=["results"]
labels_reached = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_timestamps=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        best_auc=pl.col("auc_mean_daily").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
labels_reached

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚强度网格中的配置排序
#
# 每个标签使用一个面板，以便查看同一网格在不同标签下的表现。图中只展示在各自标签的全部验证时间戳上都完成测量的配置。关键参考是零线：低于零的横条表示模型在样本外排序方向错误。
#
# **每个面板中的配置顺序相同**，都按主标签上的排名排列。若分别对每个面板排序，最左侧配置就会不同，无论数值如何，面板看起来都可能相似。
#
# 坐标轴也反映了菜单而非模型决定的一点：两个收益标签声明的是带惩罚的最小二乘配置，两个方向标签声明的是带惩罚的逻辑回归配置，两组配置名称互不相同。因此，每个面板只会填满自身菜单覆盖的半边坐标轴，另一半为空；这是菜单的差异，不是结果缺失。
#
# **每个面板使用独立的纵轴范围。**不同标签产生的 IC 幅度不同，使用共享范围会把数值较小的面板压成一条线。单个面板看排序形状；比较面板时应参考上方数据框，而非横条长度。


# %%
def compact(params: str) -> str:
    """将声明的参数格式化为适合标签显示的形式：`alpha=1000000.0` 会显示为 `alpha=1e+06`。"""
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
    vertical_spacing=0.04,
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
    height=300 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line. The highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="how-much-of-the-design-matrix-the-penalty-leaves-standing"></a>
#
# ### 惩罚后设计矩阵中还剩多少特征
#
# L1 网格是一条路径：每个 `alpha_frac` 都比前一个配置压低更多系数。统计非零系数，就能看出惩罚对设计矩阵做了什么，也使上方排序更易解读。计数来自每次运行保存的系数，并通过 `fitted_states()` 读取，因此反映的是实际拟合结果，而非配置请求值。每个计数旁打印的是第一折中绝对系数最大的特征。

# %% tags=["results"]
l1 = (
    # 分类菜单使用惩罚强度的倒数 `C` 表示参数，而非使用能将系数完全压零的惩罚值比例；因此分类模型没有可追踪的 alpha_frac 路径，本节只分析收益标签。
    catalog.filter(pl.col("model_class").is_in(["Lasso", "ElasticNet"]))
    .with_columns(alpha_frac=pl.col("config_name").str.extract(r"_f([0-9.]+)$").cast(pl.Float64))
    .drop_nulls("alpha_frac")
    .sort("label", "alpha_frac")
)


def per_feature_magnitude(model) -> np.ndarray:
    """对分类器的所有类别，返回每个特征的最大绝对系数。

    回归拟合会为每个特征保存一个系数，多分类拟合则会按类别各保存一行，因此在三分类标签上使用 `coef_.ravel()` 会使索引超出特征名称范围。先沿类别维度汇总，就能对任何任务都为每个特征得到一个数值，供统计非零系数和识别主导特征使用。
    """
    return np.abs(np.atleast_2d(np.asarray(model.coef_))).max(axis=0)


surviving, dominant = [], []
for row in l1.iter_rows(named=True):
    # 预览运行的拟合状态位于预览命名空间中，而 `Result.open` 默认只查找规范命名空间，除非显式要求搜索预览结果。本 notebook 只拟合一个标签时，这个遗漏被掩盖了：主标签的规范结果随发布版本提供，因此预览查询会在那里找到结果；变体标签没有已发布结果，所以预览运行会在遇到第一个变体时抛错。
    states = Result.open(
        study, row["training_hash"], include_preview=EXECUTION_TIER == "preview"
    ).fitted_states()
    magnitudes = [per_feature_magnitude(state["model"]) for state in states]
    counts = [int(np.count_nonzero(values)) for values in magnitudes]
    surviving.append(sum(counts) / len(counts))
    first = states[0]
    dominant.append(first["feature_names"][int(np.argmax(magnitudes[0]))] if counts[0] else "none")

l1 = l1.with_columns(surviving_features=pl.Series(surviving), dominant_feature=pl.Series(dominant))
# 列出整个网格中每个曾被赋予最大系数的不同特征。下方数据框有 32 行，但只显示其中 10 行；因此若要说明各种惩罚最终保留了哪些特征，应直接展示特征集合，而非让读者自行检查被省略的行。
print(f"dominant features across the L1 grid: {sorted(set(l1.get_column('dominant_feature')))}")
l1.select(
    "label",
    "config_name",
    "model_class",
    "alpha_frac",
    "surviving_features",
    "dominant_feature",
    "ic_mean",
)

# %%
path_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["recede"]]
# 每个（标签、估计器）组合单独绘制一条曲线。Lasso 和 ElasticNet 在每个 alpha_frac 上都各有一行；若每个标签只画一条曲线，就会在每个横坐标处折返，把两条不同的惩罚路径混成一条锯齿线。
path_traces = [
    (label, model_class)
    for label in panel_labels
    for model_class in ("Lasso", "ElasticNet")
    if l1.filter((pl.col("label") == label) & (pl.col("model_class") == model_class)).height
]
fig_path = go.Figure()
for label, model_class in path_traces:
    series = l1.filter((pl.col("label") == label) & (pl.col("model_class") == model_class)).sort(
        "alpha_frac"
    )
    fig_path.add_trace(
        go.Scatter(
            x=series.get_column("alpha_frac").to_list(),
            y=series.get_column("surviving_features").to_list(),
            mode="lines+markers",
            name=f"{label} · {model_class}",
            line=dict(
                color=path_colors[panel_labels.index(label) % len(path_colors)],
                width=2,
                dash="solid" if model_class == "Lasso" else "dot",
            ),
            marker=dict(size=8, color=path_colors[panel_labels.index(label) % len(path_colors)]),
        )
    )
fig_path.update_layout(
    title="How far along the L1 path each label's grid goes",
    height=520,
    width=900,
    margin=dict(t=70),
    legend=dict(title_text="Label and estimator"),
)
fig_path.update_xaxes(title_text="alpha_frac  (fraction of the fold's fully suppressing penalty)")
fig_path.update_yaxes(title_text="Non-zero coefficients, averaged over folds")
show_plotly_with_alt(
    fig_path,
    "Line chart of the average number of non-zero coefficients against alpha_frac, one line per "
    "label and estimator, solid for Lasso and dotted for ElasticNet. Every line falls steeply "
    "from the weakest penalty. The eight-hour lines reach one coefficient at alpha_frac 0.7 and "
    "stay there; the 24-hour lines flatten at about three and reach one and a half only at the "
    "strongest penalty in the grid. None of them reaches the value that would zero every "
    "coefficient.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **对于带惩罚项的线性模型，预测方向远比预测幅度容易，而且差距不小。**查看 `labels_reached` 数据框中的 `best_ic` 和 `above_zero`。在 `fwd_ret_8h` 上，领先配置的评分只有千分之一的一小部分，大多数网格项低于零；在 `fwd_dir_8h` 上——即同一预测期收益的符号——评分高出一个数量级，且整个网格都高于零。三分类标签也呈现相同情况。两种目标使用相同特征、相同折、相同合约和相同时间戳，唯一变化是预测收益幅度还是收益方向。
#
# 一种可能解释是，收益中可预测的部分与变动幅度有关。要按幅度排序，就必须大致预测每次变动的大小；若横截面收益主要由少数大幅变动主导，那么排序很大程度上是在排序哪个合约恰好发生了跳涨或跳跌。取符号会舍弃幅度，只留下较小的量；这些特征可能携带的正是这部分信息。这是关于标签分布的假设，本网格并未检验；网格证明了差距存在，却没有确定其原因。
#
# 这一差距并非由尺度变化造成。两种情况下的 IC 都是秩相关，均使用相同方法、在相同时间戳上、对照同一连续收益计算，因此两列结果可直接比较。AUC 也给出一致结论：方向标签的领先配置略高于随机猜测的 0.5，这从成对比较角度反映了同一微弱优势。
#
# 这一比较正是本案例研究的设计目标；只有让 notebook 在一次运行中拟合所有标签，才能完成比较。但这并不意味着方向模型值得交易：在不足 20 个合约、两个交叉验证折上，几个百分点的秩相关仍然很小；它还要在 `13_backtest` 中经受交易成本和资金费率的检验。
#
# 这一结论也不能推广到本模型系列之外。[`07_gbm`](07_gbm.ipynb) 使用树集成模型拟合同样四种标签后，差距就消失了：两种目标形式得到相近结果。因此，上方测量的是这些特征的加权和在哪些情况下能够或不能排序，而非哪种目标在该预测期更容易预测。
#
# **在 `fwd_ret_8h` 上，L1 路径最终只剩一列，而排名恰好从此处停止变化。**超过网格中声明的 `alpha_frac = 0.7` 后，该标签的非零系数数量降至 1，之后各配置的信息系数完全相同。这是惩罚路径已到尽头的机械表现：只剩一个系数时，继续增大惩罚只会缩放该系数，不会改变它诱导的排序；而秩相关只取决于排序。平坦尾部不是多个配置意见一致，而是同一个模型被重复报告；显示系数数量正是为了避免将其误读为一致性。
#
# 二十四小时标签的路径没有走到这一步。其非零系数数量约在 3 个时趋于平坦，只有在网格声明的最强惩罚下才降到 1.5，因此惩罚最强的一端仍在比较不同模型。相同的 `alpha_frac` 网格在两个标签上的路径位置不同，因为每折的 $\alpha_{\max}$ 根据各自数据计算，而两个标签的这一数值并不相同。
#
# **它保留的列并非溢价特征。**L1 数据框上方打印的是所有惩罚强度和两个收益标签中，曾取得最大系数的特征集合；集合只有一个成员，即波动率估计，而非众多溢价度量中的任何一个。在 `fwd_ret_8h` 上，它是惩罚较强时唯一保留的系数。结合开篇的矩阵结构，这一结果尤其值得关注：溢价特征块很宽但内部冗余，因此没有单个成员特别突出；必须恰好选一列的惩罚会转而选择其他特征。Ridge 会把权重分散到整个特征块，不必从中择一，因此不会出现同样的系数缩减路径。
#
# **稳定的负信息系数表示存在关系，而非没有关系。**在整个网格中，单列配置的 IC 绝对值最大，但方向为负，并且在所有验证时间戳上均如此。剩余特征确实能够排列横截面，只是训练窗口拟合的方向与验证期实际收益的方向相反。这是真实反转，还是两个折造成的假象，本 notebook 无法判断；这正是 [`11_causal_dml`](11_causal_dml.ipynb) 要研究的问题。可以确定的是，将结果总结为“模型什么也没找到”并不正确。
#
# **这里的任何结果都没有达到值得据此行动的幅度，包括方向预测。**在两个验证折上，最佳收益配置仅比零高出不到百分之几，且该网格中的大多数配置低于零；方向标签的网格虽然全为正，但幅度只有几个百分点，说明排序确实存在，却很微弱。关键比较对象是零和等权基准，而非网格中的其他配置。
#
# **以上结果都不进行选择。**IC 衡量预测是否正确排列合约，而不是使用这些预测交易后扣除成本和资金费率是否盈利。本案例研究中二者差别尤其大：无论价格如何变动，持仓者都可能收到或支付资金费率，因此价格预测错误的仓位也可能收到资金费率收益。最终选择依据是本 notebook 刚发布的模型集合在验证回测上的 Sharpe，并在 [`13_backtest`](13_backtest.ipynb) 中进行。
#
# **已知局限。**两个交叉验证折数量有限，上述结论都基于市场结构在期间发生明显变化的两个验证年份。IC 是横截面中少于 20 个合约的逐时间戳秩相关平均值，因此每个相关系数都只基于少量合约估计。此外，案例研究运行到本 notebook 时，验证折已被反复查看多次，因此此处所有数值都来自多次查看过的验证数据。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 会检验梯度提升能否发现线性模型完全无法表示的结构。这尤其适合作为此处的后续问题：面对一组近似重复的列，树集成模型可以在每个节点选择当前有用的列进行分裂，而不必为整个模型只选一列，或将权重分散到所有列上。
