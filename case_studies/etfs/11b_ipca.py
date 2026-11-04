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
# <a id="etfs-letting-the-features-set-the-exposures"></a>
#
# # 让特征决定暴露的 ETF 模型
#
# [`11a_pca`](11a_pca.ipynb) 为每只基金的每个因子分配一个载荷，在训练窗口的收益矩阵上拟合一次，完全不读取特征。这对
# 这 100 只基金作出了一个很强的假设：无论基金的动量、波动率或收益率曲线暴露如何变化，它在训练窗口内对每种共同变动
# 的参与程度始终是常数。
#
# **工具变量 PCA 保留因子结构，但去掉固定暴露这一假设。**某只基金在某日的暴露是它当日特征行的线性函数——即一个由
# 所有基金和所有日期共享的、从特征映射到暴露的函数——之后根据这些暴露，求出最能解释该日期横截面的因子收益。二者
# 通过交替拟合共同估计，直到都不再变化。
#
# 这种做法带来的是约束，而非更大的模型容量。[`06_linear`](06_linear.ipynb) 为每个特征分配一个自由系数，并一次使用一个
# 横截面来估计这些系数。IPCA 则将特征映射到 `n_factors` 个暴露，并一次利用训练窗口中的所有基金日期进行估计。它用更少
# 的自由参数面对更多数据，这就是该模型系列的全部论据。它也有局限：如果特征与其所表示暴露之间并非线性关系，那么这个
# 约束就是错误的，而不仅仅是过于严格；[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 会放宽这一约束。
#
# **估计器可能拟合失败，本 notebook 遇到这种情况时会拒绝发布。**交替最小二乘法不保证收敛；当横截面过窄、无法识别所需
# 因子数时，它就不会收敛——100 只基金对应 5 个因子比较宽裕，少数几只基金对应 5 个则不行。
# [`case_studies/utils/latent_factors/cv.py`](../utils/latent_factors/cv.py) 中的 `_require_ipca_convergence` 会直接报错，
# 而不会登记尚未收敛的拟合结果，因此未收敛运行在这里会被视为失败，而不是模型群体中一条悄无声息的记录。
#
# **学习目标。** 学完本 notebook 后，你将能够：
#
# - 说明固定暴露因子模型与暴露由可观测特征决定的模型有何不同，以及二者分别带来什么。
# - 阅读交替最小二乘配置——迭代上限、容差和两个岭惩罚项——并说明每项控制什么。
# - 解释尚未收敛的拟合为何不能发布，以及在哪里强制执行这一要求。
# - 阅读针对每个已声明标签都发布的模型群体，而不只是实际交易所用的标签。
#
# **书中参考**：第 14 章第 14.5 节（用高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索核算和运行记录）介绍了
# 本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 提供本 notebook 读取的特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 提供滚动前推各折；[`11a_pca`](11a_pca.ipynb) 则使用相同因子结构，但去掉条件信息。
#
# **写入内容**：每个标签对应一次训练运行和一组完整的验证集预测，写入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下，并归入以本模型命名的模型群体。该模型系列分散在五个 notebook 中，
# 因此每个 notebook 都发布自己的模型群体，而非共用一个群体。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将它们与其他模型系列比较，
# [`14_backtest`](14_backtest.ipynb) 会对每个成员进行回测，并依据验证集回测 Sharpe 进行选择。**选择在那个
# notebook 中进行，而不在这里进行。**

# %%
"""在滚动前推各折上拟合已声明的 ETF 工具变量 PCA 模型群体。"""

import json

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

MODEL_NAME = "ipca"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 标签及配置说明
#
# 每个训练菜单声明了 `latent_factors:` 的标签都会被拟合，这里两个标签都符合：`fwd_ret_21d` 表示决策日之后 21 个
# 交易日的总收益，`fwd_ret_5d` 表示决策日之后 5 个交易日的总收益。与 [`11a_pca`](11a_pca.ipynb) 不同，这里的标签
# 本身也是估计目标的一部分——因子收益需要解释的是*该标签*对应的远期收益横截面——因此下方两行表示两次独立拟合，而非
# 一次拟合后对两个标签评分。需要只运行部分标签时，可用 `LABELS` 限定范围。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# 配置来自两个文件，各自声明不同类型的内容。`case_studies/config/ipca/ipca.yaml` 声明 `n_factors`，即提取的共同因子数；
# 还声明 `checkpoint_interval: 0`，表示没有中间训练状态需要发布：交替最小二乘法会一直运行到收敛，而非运行固定轮数，
# 因此每折会产生一个拟合映射和一组预测。读者没有可提前停止的位置；发布检查点安排会凭空引入估计器并未提供的选择。
#
# `config/setup.yaml` 在 `modeling.latent_factors.model_kwargs.ipca` 下声明求解器本身的参数：`max_iter` 是交替次数上限；
# `tol` 是判定步长已收敛的阈值；`factor_ridge` 和 `gamma_ridge` 是两个最小二乘步骤各自的惩罚项。以上四项会纳入训练身份，
# 而非另行记录，因为在不同容差下停止的拟合属于不同的已拟合模型。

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
# 在另一台机器上运行于 CPU，并不是同一项计算，因为设备会纳入哈希身份，而非记录在身份之外。IPCA 是在面板上执行的交替
# 最小二乘法，没有 GPU 实现，因此本 notebook 明确声明使用 CPU，并将折工作进程数设为有限值：各折是彼此独立的拟合，这是该
# 模型系列中唯一允许由运行器并行运行各折的成员。

# %%
overrides = {"device": "cpu", "fold_workers": 4}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单项说明要拟合哪种估计器，但不说明哪些基金日期组合同时具有特征行和标签，也不说明滚动前推各折的边界在哪里。**解析**
# 请求时会查明这些内容：读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算各折边界，并确定每次拟合应当
# 预测的确切行集合。解析过程不进行拟合，因此可以在训练开始前检查计划。
#
# 需要核对四项：
#
# - **`feature_count` 是待估映射的宽度。**它表示会被映射为暴露的特征列数；与 [`11a_pca`](11a_pca.ipynb) 不同，此模型
#   会读取全部特征列。`eligible_entities` 是用于拟合因子的横截面基金数；要使拟合可识别，这个数量必须明显大于 `n_factors`。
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
    notebook="11b_ipca",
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
        "the plan does not match the loaded IPCA menu; "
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
# 2. 在两个最小二乘问题之间交替迭代，直到结果不再变化：给定当前从特征到暴露的映射，求出每个日期的因子收益；给定这些
#    因子收益，再求出该映射。两个步骤都会按 `config/setup.yaml` 中声明的强度施加岭惩罚；当步长低于 `tol` 或达到迭代上限时，
#    交替迭代停止；
# 3. 将拟合出的映射应用于验证日期的特征行，得到每只基金在这些日期的暴露；再将暴露乘以训练窗口内的平均因子收益，得到
#    预测收益。
#
# 第 3 步使这成为预测，而不只是分解：映射和因子溢价都只来自训练窗口，验证日期对二者没有任何贡献。它也使与
# [`11a_pca`](11a_pca.ipynb) 的差别体现在输出中，而非仅在说明文字中——暴露是从逐日变化的特征行中读取的，因此预测也会
# 随之变化。第 4 节会对照已发布的预测检查这一点。
#
# **任何一折未收敛都会中止本次运行。**运行器会记录各折的交替迭代是否收敛；如果有任何一折未收敛，
# `_require_ipca_convergence` 就会在登记任何结果之前报错。这项检查会将过窄的横截面判定为失败，而不会将迭代恰好停止时得到的
# 拟合结果作为模型群体成员发布。
#
# **“过窄”究竟窄到什么程度，可以通过实测回答；这也是本 notebook 的缩减运行必须同时降低因子数和标的范围的原因。**某日的
# 因子收益是根据当日横截面求解的，因此当日定价基金数是因子数量的硬上限：无论容差如何设置，5 只基金都无法支持 5 个因子。
# 实际上限低于算术上限。在 CI 条目使用的 5 只基金测试夹具上，按上方声明的 `max_iter` 运行：5 个和 3 个因子都用尽每次迭代
# 仍未收敛；2 个因子在一折收敛、另一折未收敛；1 个因子不到一秒就收敛。`tests/overrides.yaml` 记录逐折耗时，能够区分这两种
# 解释——失败的折会跑满迭代上限，收敛的折则会提前停止，因此耗时反映出实际迭代次数。这说明系统要么可识别、要么不可识别，
# 而不是需要更大的计算预算。
#
# **该调用发布的是一个模型群体**：根据已解析的规格计算出的、具有名称且不可变的预测集列表，会在首次拟合前写下。
# 之后，每个成员都必须存在且完整，下游比较才有明确定义——[`14_backtest`](14_backtest.ipynb) 回测的是该模型群体，
# 而非登记表中碰巧存在的任意预测。
#
# `SUPERSEDES_POPULATION` 用于指定本次运行要取代的模型群体哈希。模型群体由预测身份组成，因此任何会改变训练身份的因素——
# 改变容差和改变标签菜单都算——都会在同一名称下产生不同的成员集合；若不说明它取代了哪个快照，登记表就会拒绝写入。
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
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["ipca"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "fold_workers": 4})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-ipca-v1")
# ```
#
# 若要更改因子数，请编辑 `case_studies/config/ipca/ipca.yaml`；若要更改求解器，请编辑 `config/setup.yaml` 中的
# `model_kwargs.ipca`。任一更改都会改变此配置的身份，因此结果会作为新行登记在旧行旁，而不是替换旧结果。为本次运行设置专属的
# `population_name`：一个名称永久对应一组成员，拿它指代另一组成员会报错。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)
# 说明了其余内容，包括如何先在缩减后的标的范围内演练——请注意，恰恰是在缩减标的范围时，该估计器会变得不可识别，因此演练时
# 也必须相应减少因子数。
#
# **缩减时选择因子数有一个显而易见的错误答案，值得点明，因为支持它的理由听起来很合理。**诱人的选择是取能完成运行的最大因子数——
# 尽量接近生产用的 5 个，并不断提高 `max_iter`，直到各折不再失败——因为靠近真实配置似乎更能忠实地模拟它。实际上，这会使演练
# 落在可识别边界上；某折是否收敛取决于浮点运算恰好采用的顺序，于是相同的测试夹具和参数可能在一台机器上收敛，而在另一台机器上
# 不收敛。`sp500_equity_option_analytics` 的缩减版 IPCA 使用 2 个因子，并设置了 `reruns: 2`；这意味着不稳定性通过重试被吸收，
# 而非得到诊断。应选择低于边界的因子数，并根据逐折迭代次数判断边界位置，而不是看运行是否变绿。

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
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在前面。如果某次子集运行未包含主标签，则按实际拟合的标签排序，而非按一个不存在的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "n_folds")

# %% [markdown]
# <a id="what-the-headline-number-averages-and-what-the-fit-had-to-do-to-produce-it"></a>
#
# ### 主要数值的平均对象，以及拟合为得到它所做的计算
#
# `ic_mean` 是整个验证期的一个数值，其背后的八折分别在不同的训练窗口上拟合，并在不同年份评分。下方表格会根据已发布的预测
# 重新计算每折的平均 IC，从而显示单个总值背后的分散情况。
#
# 旁边的迭代次数从训练运行写入的 `fold_extras.json` 中读回，表示每折的步长降至 `tol` 以下前进行了多少次交替迭代。该计数是唯一
# 证据，可判断 `config/setup.yaml` 中的迭代上限是否从未触及，而非被实际用尽；它来自已存储的产物，而非运行器日志，因此无论本次
# 执行拟合了各折，还是复用了已登记拟合，都会在这里显示。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
training_by_label = {
    run.training.registry_record()["label"]: run.training for run in execution.runs
}


def _fold_ic(prediction_hash: str) -> pl.DataFrame:
    """计算每折内预测与实际收益之间每日排序相关性的均值。"""
    return (
        published[prediction_hash]
        .load()
        .group_by("fold", "timestamp")
        .agg(pl.corr("prediction", "actual", method="spearman").alias("ic"))
        .group_by("fold")
        .agg(pl.col("ic").mean().alias("fold_ic"))
        .sort("fold")
    )


def _fold_solver(label: str) -> pl.DataFrame:
    training = training_by_label[label]
    extras_path = training.root / "run_log" / "training" / training.hash / "fold_extras.json"
    return pl.DataFrame(
        [
            {
                "fold": int(extra["fold_id"]),
                "iterations": int(extra["iterations"]),
                "iteration_cap": int(extra["max_iter"]),
                "converged": bool(extra["converged"]),
            }
            for extra in json.loads(extras_path.read_text())
        ]
    ).sort("fold")


by_fold = {
    row["label"]: _fold_ic(row["prediction_hash"]).join(_fold_solver(row["label"]), on="fold")
    for row in catalog.iter_rows(named=True)
}
for label in ordered_labels:
    folds = by_fold[label]
    ic = folds.get_column("fold_ic")
    iterations = folds.get_column("iterations")
    # 缩小后的模型群体可能使某个标签没有任何已评分的折；此外，polars 对空列的均值和单行的标准差都会返回 None。两种情况都会在
#    下方格式化时引发错误，让一个只负责描述结果的单元因为缺少测量值而崩溃。这里改为直接说明缺少了什么。
    if folds.height == 0:
        print(f"{label}: no fold scored, so there is no fold IC to summarise")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if folds.height > 1
        else "one fold only, so no spread across folds"
    )
    print(
        f"{label}: mean {ic.mean():+.4f}, {spread}, "
        f"{(ic < 0).sum()} of {folds.height} folds negative; "
        f"{iterations.min()}-{iterations.max()} alternations against a cap of "
        f"{folds.get_column('iteration_cap').max()}"
    )

by_fold[ordered_labels[0]]

# %% [markdown]
# <a id="the-prediction-moves-within-a-fold-and-that-is-the-whole-difference"></a>
#
# ### 同一折内的预测会变化，这就是全部差别
#
# [`11a_pca`](11a_pca.ipynb) 已检查每只基金在整段折内验证窗口中是否恰好只有一个预测值，因为它的载荷和因子溢价都在每折拟合一次，
# 且都不随日期变化。这里的溢价仍然在每折拟合一次，但暴露来自逐日变化的特征行，因此同一检查应得到相反结果。下方单元会统计每只
# 基金在每折中的不同预测值数量；如果任何基金只有一个，就会报错：常数预测意味着特征行没有传递到暴露中，而这正是加入条件信息要
# 避免的失效情况，任何 IC 数值都无法揭示它。

# %%
# 本节后续读取的是该标签的预测结果。这里根据标签名称选择，而不是按位置选取：`execution.runs` 按请求提交顺序排列，并非按标签优先级排列。
charted_label = ordered_labels[0]
charted_hash = catalog.filter(pl.col("label") == charted_label).get_column("prediction_hash")[0]
charted = published[charted_hash]
predictions = pl.read_parquet(
    charted.root / "run_log" / "predictions" / charted.hash / "predictions.parquet"
)
per_fund_values = predictions.group_by("fold", "symbol").agg(
    pl.col("prediction").n_unique().alias("distinct_predictions"),
    pl.len().alias("dates"),
)
frozen = per_fund_values.filter((pl.col("distinct_predictions") == 1) & (pl.col("dates") > 1))
if frozen.height:
    raise RuntimeError(
        f"{frozen.height} fund-fold pairs carry a single predicted value across several dates; "
        "the exposures are not moving with the features"
    )
print(
    f"{per_fund_values.height} fund-fold pairs over "
    f"{predictions.n_unique('timestamp')} validation dates"
)

# %% [markdown]
# <a id="how-fast-the-ranking-turns-over"></a>
#
# ### 排序轮换得有多快
#
# 暴露会发生变化，因此基金排序也随之变化；变化速度是值得单独观察的拟合模型性质。该指标是每个验证日期的预测横截面与前一日横截面
# 之间的排序相关性，并在每折内取平均：接近 1 表示条件信息几乎没有改变每日排序，模型接近 [`11a_pca`](11a_pca.ipynb) 发布的
# 静态排序；明显低于 1 则表示特征正在改变基金的相对位置，交易该信号的策略会因此产生换手成本。
#
# 该指标与准确度无关。快速轮换的排序并不比不轮换的排序更好或更差；它只是不同的持仓对象，而
# [`17_costs`](17_costs.ipynb) 会评估持有它的成本。

# %%
ranked = predictions.with_columns(rank=pl.col("prediction").rank().over("timestamp"))
dates = ranked.select("fold", "timestamp").unique().sort("timestamp")
pairs = dates.with_columns(previous=pl.col("timestamp").shift(1).over("fold")).drop_nulls(
    "previous"
)
today = ranked.select("timestamp", "symbol", today_rank="rank")
yesterday = ranked.select(previous="timestamp", symbol="symbol", previous_rank="rank")
daily = (
    pairs.join(today, on="timestamp", how="inner")
    .join(yesterday, on=["previous", "symbol"], how="inner")
    .group_by("fold", "timestamp")
    .agg(pl.corr("today_rank", "previous_rank").alias("rank_correlation"))
)
persistence = (
    daily.group_by("fold")
    .agg(
        pl.col("rank_correlation").mean().alias("mean_day_over_day_rank_correlation"),
        pl.len().alias("date_pairs"),
    )
    .sort("fold")
)
persistence

# %%
fig = go.Figure(
    go.Bar(
        x=[str(fold) for fold in persistence.get_column("fold").to_list()],
        y=persistence.get_column("mean_day_over_day_rank_correlation").to_list(),
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_yaxes(title_text="Mean day-over-day rank correlation")
fig.update_xaxes(title_text="Fold")
fig.update_layout(
    title=f"How much the ordering carries from one day to the next ({charted_label})",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 数值范围从数据框读取，而非直接断言，因此替代文本对下一次运行仍然准确。
_values = persistence.get_column("mean_day_over_day_rank_correlation")
show_plotly_with_alt(
    fig,
    "Bar chart of the mean day-over-day rank correlation of the predicted cross-section, one bar "
    "per walk-forward fold, with a dashed zero line. Counted from the frame: "
    f"{persistence.height} folds, values from {_values.min():.2f} to {_values.max():.2f}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **让特征决定暴露，使平均值偏离零，但幅度还不足以超过必须跨越的折间分散程度。**主标签的验证 IC 均值为 **+0.041**，
# 五日变体为 **+0.035**；[`11a_pca`](11a_pca.ipynb) 中无条件分解对应的数值分别为 **-0.033** 和 **+0.010**。主标签背后的八个
# 逐折 IC 为 -0.008、-0.018、+0.118、+0.052、+0.150、+0.013、+0.157 和 -0.133：其中三折为负，折间标准差为 0.099，约为
# 其平均值的 2.5 倍。两个标签上，加入条件信息都带来了一些收益，但还不足以让任何一折的排序值得信赖。
#
# **排序每天都在变化，但变化很小。**上方的检查发现，没有基金在一整折中始终只有一个预测值，因此暴露确实按预期跟随特征行变化。
# 日间排序相关性显示这种变化有多小：八折中的每一折都在 **0.92 至 0.98** 之间。这会给考虑如何使用该模型的读者带来两个方向相反
# 的结论。使用它交易的策略换手较慢，[`17_costs`](17_costs.ipynb) 会将此视为优势并为其定价。但 `ic_mean` 背后的 1,995 个每日相关性
# 远非 1,995 个独立观测，因为相邻日期是在用不同日期的收益评估几乎相同的排序；因此，`ic_std / sqrt(ic_n_days)` 会像对折内预测
# 固定的模型那样，低估此处 `ic_mean` 的不确定性。低估程度较小，但仍然是低估。
#
# **迭代次数也是结果之一，而本案例研究以前从未查看过它们。**主标签的八折在 `tol = 1e-05` 下分别经过 85、97、110、107、
# 69、59、53 和 77 次交替后收敛；五日标签则在 28 至 61 次之间收敛。`config/setup.yaml` 声明的上限为 100 次，落在主标签自身
# 的迭代次数分布内，却高于五日标签的全部次数——一个标签有两折超过了预算，另一个标签则从未接近上限。现在上限已根据这些计数调整
# 为 1000。没有任何预测是从截断拟合中发布的：只要任一折在达到上限时停止，`_require_ipca_convergence` 就会拒绝整个运行；因此，
# 错误的上限以失败的形式暴露出来，而非产生八个看似合理的 IC。它之所以一直错着，是因为此前本案例研究从未在生产规模的横截面上
# 拟合这个估计器，因此声明的上限从未被实际检验。
#
# **这为该模型系列其余成员确立了什么。**PCA 和 IPCA 只在一件事上不同：基金暴露是固定数值，还是该基金当日 71 个特征值的函数。
# 两者在相同的折上拟合同一面板，在相同训练窗口内对因子收益取平均，并且都只发布一个检查点。主标签从 -0.033 到 +0.041 的差异，
# 就是在特征到暴露采用**线性**映射时，这一处区别所带来的影响。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb)
# 保留两阶段结构，并将该映射替换为神经网络，因此后续比较可以隔离映射形式的差异，而非条件建模这一概念本身。
#
# **已知局限。**`n_factors` 被预先设为 5，而非经选择得出；这里没有检验其他数量能否更好地对横截面排序——那将构成对验证 IC 的搜索，
# 而本 notebook 的设计就是避免这种搜索。5 个因子对应约 96 只基金，比例比较宽裕，但也不算很大；随着各折滚动向前，面板会缩小：
# 最后一折定价 90 只基金，第一折则为 96 只，因此八个逐折 IC 并非对同一实验的八次测量。岭惩罚强度也是预先声明的；若岭惩罚起到
# 约束作用，就会改变收敛结果。此外，案例研究进行到这里时，本 notebook 中的每个数值都来自已经被反复查看过许多次的验证折。

# %% [markdown]
# **下一步**：[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 保留完全相同的结构——特征映射为暴露，再由暴露乘以因子收益——
# 并将线性映射替换为神经网络，因此两者之间只在一个函数的形式上有所不同。
