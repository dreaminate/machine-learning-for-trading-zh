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
# <a id="cme-futures-principal-component-factors"></a>
#
# # CME 期货：主成分因子
#
# PCA 在训练**收益**面板上拟合，生成各折专属的成分。拟合只使用训练行，保存的拟合状态会重复用于转换该折的验证行。两个收益预测期限都明确声明。
#
# 此笔记本会发布预测和拟合状态的溯源信息。`13_backtest` 使用统一的验证集 Sharpe 选择规则。
#
# 前置要求：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-is-factored-and-what-is-not"></a>
#
# ## PCA 对哪些数据提取因子，哪些没有
#
# 特征面板会传入这一阶段，随后被有意丢弃：`case_studies/utils/latent_factors/pca.py::run_pca_fold` 接收 `chars_train` 和 `chars_val`，并在拟合前用 `del` 将它们丢弃。PCA 实际看到的是品种收益矩阵，每份合约占一列，除此之外没有其他数据。其模块文档字符串写明了这一点——"Return-panel PCA baseline"——而在本笔记本经过审查之前，本笔记本自己的标题却写着相反的内容。
#
# 这一差别正是本阶段与此前所有阶段的根本区别，也很容易被读者略过。这**不是**对工程化特征进行降维——不是把 carry、动量和波动率压缩到更少的列中。这是一个针对收益的因子模型，它提出了不同的问题：只知道这 30 种品种如何共同变动时，哪一小组方向能够解释其中的大部分变动？
#
# 如果读者把它理解为“对特征面板执行 PCA”，就会期待成分能用 carry 或动量来解释，并寻找这个方法实际上从未给出的解释。
#
# <a id="what-the-components-are-and-what-they-are-not"></a>
#
# ## 这些成分是什么，又不是什么
#
# 期货收益面板上的第一个成分通常接近“所有品种共同变动”——一个水平因子。接下来的几个成分通常会区分不同板块，因为能源合约彼此之间的共同变动强于它们与金属合约之间的共同变动。这些结构都不是预先施加的：PCA 没有收到板块标签或经济结构，而是找出方差最大的方向，不论这些方向最终是什么。
#
# 这也是为什么“因子数量”是唯一真正需要设定的量。面板和因子数量一旦确定，其他一切也就确定了——没有需要选择的损失函数、没有优化器、没有停止规则，也没有会改变答案的随机种子。这在本案例研究中并不常见，也是该方法兼具稳健性和能力上限的来源。
#
# 这些成分是**收益空间中没有名称的方向**，按照各自解释的方差大小排序。这个排序不是预测用途的排名，而是面板沿每个方向变动幅度的排名。即使一个成分解释了很大一部分方差，却完全没有获得收益补偿，它仍然会排在第一位。
#
# 此处发布的预测来自向这些成分投影，并用扩展均值向前推算因子收益。因此，对某种品种的预测依据是整个面板沿少数几个方向的历史表现，而不是该品种自身的 carry；这使它成为与基于特征的模型族进行比较的一种不同类型的候选项，供 `13_backtest` 使用。
#
# <a id="why-the-fit-is-per-fold-and-what-is-reused"></a>
#
# ## 为什么逐折拟合，以及哪些内容会重复使用
#
# 成分在每一折的训练行上估计，并不作更改地应用于该折的验证行；拟合状态会保存下来供重复使用，而不是重新拟合。如果在验证行上重新拟合，成分就会受到即将用来评分的收益影响，而且这种错误不会显露出来：预测看起来很普通，回测也能运行，并会报告一种根据这些合约之后会如何继续共同变动这一信息构建的策略。任何输出数据框都无法检测到这一点，因此要通过构造方式加以防止，而不是事后检查。
#
# 因子数量是预先声明的，而不是逐折选择的。如果根据验证集表现逐折选择，就会挑出最适合各窗口结果的数量；而且无论如何，较早的训练窗口能支持的可靠估计成分数量比之后的窗口更少。因此，固定数量是有意作出的折中并被记录下来，而不是搜索得到的最优值。

# %%
"""拟合已声明的 CME 期货 PCA 因子种群。"""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    model_request_catalog,
    open_study,
    product_universe_table,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_catalog,
    run_resolved_model_requests,
)
from case_studies.research import SUPERSEDES_LIVE, population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次替代的总体。`"live"` 在启动时读取当前代；全新检出没有同名总体时不提交替代声明，写入首代。
SUPERSEDES_POPULATION: str | None = SUPERSEDES_LIVE

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的请求
#
# 两个收益预测期限都使用指定的 PCA 配置。解析后的计划会在拟合开始前显示符合条件的行、折、特征数量、检查点计划和身份。
#
# **先在拟合前解析身份，才能在事后核查运行。** 身份会对完整规格计算哈希——包括配置、折的划分方式、输入工件摘要以及代码声明的行为版本——而且它根据声明计算，不是根据结果计算。注册表中已有该身份对应的行时，系统会直接返回这行，而不重新拟合；因此，同一规格的两次运行不会记录两个不同的答案。在此处查看该身份且尚未开始拟合，也能让读者分辨一次什么都没有重新计算的重跑，与一次悄悄重新拟合了某些内容的运行。
#
# 计划中的检查点安排应作为对照来读，而不是将其视为一个普通设置。`10b` 会发布多个检查点，因为神经网络拟合会经历一系列状态，选择保留哪一个是一个会进入筛选流程的真实选择。PCA 没有这样的状态序列：其解可由闭式求得，因此每折只有一个拟合状态，也没有需要检查点保存的内容。
#
# **两个预测期限都分别明确声明，而不是派生出来。** 潜在因子阶段没有需要按标签变化的参数：成分来自收益面板，无论预测期限如何，该面板都是相同的，因此两个请求的区别仅在于因子预测所映射到的结果变量。将它们分开声明，可以使每个期限的预测成为拥有独立身份的不同种群，而不是把一次拟合复用于两个标签；后者会导致下游配置数量错误。
#
# **PCA 使用 CPU 发布，并明确声明这一点，而不是继承设备设置。** `setup.yaml` 为潜在因子模型族声明了 `cuda`，因为随机贴现因子位于[`10b`](10b_stochastic_discount_factor.ipynb)，它是神经网络模型。PCA 不是：`PCAModel` 使用 numpy 和 scipy 线性代数，其 `fit` 不接收设备参数，因此记录为 `cuda` 的运行会声明一种计算从未使用过的硬件。设备属于带哈希的计算规格——它会进入 `runtime` 和 `numerical_runtime`——因此这是笔记本选择的计算身份，而不是关于它的一条备注。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog(
    "latent_factors",
    labels=ALL_LABELS,
    config_names=("pca",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": "cpu"},
    preview_reductions=PREVIEW_REDUCTIONS,
)
universe = product_universe_table()
universe

# %%
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行与验证
#
# 共享的潜在因子运行器会在每个训练折内拟合 PCA、持久化转换器，并在发布前要求验证集键集合完整。
#
# 要求键集合完整，对因子模型比对逐品种模型更重要。逐品种模型若在一个合约上失败，只会使该合约缺少预测，缺口局限于该合约。因子模型对每个品种的输出都取决于其拟合所覆盖的面板，因此缺少一列不会只导致一个预测缺失——它会改变成分本身，进而改变该折发布的每一个预测。
#
# <a id="why-this-is-the-baseline-the-other-configuration-has-to-beat"></a>
#
# ### 为什么其他配置必须胜过这一基线
#
# PCA 只需估计很少的内容：一个协方差矩阵及其主特征向量，求解形式为闭式，除了因子数量之外无需调参。它之所以被纳入，正是因为这种简约性。`10b` 中的神经网络随机贴现因子自由度大得多；对于这样大小的面板，这种自由度拟合噪声与拟合结构的可能性一样大——因此，只有因为比较的一方如此简单，这项比较才有信息价值。如果复杂方法没有胜过协方差矩阵的特征向量，这本身就是研究发现。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name="cme_futures-pca-validation-v1",
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study, name="cme_futures-pca-validation-v1", declared=SUPERSEDES_POPULATION
        ),
    )
else:
    if WORKSPACE is None or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("label", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("PCA execution returned a partial prediction")
catalog
