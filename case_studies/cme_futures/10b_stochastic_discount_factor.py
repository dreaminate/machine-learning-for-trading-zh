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
# <a id="cme-futures-stochastic-discount-factor-features"></a>
#
# # CME 期货：随机贴现因子特征
#
# 随机贴现因子模型从品种面板中学习各折专属的潜在因子，并将其映射到每个已声明的未来收益期限。表示由训练行确定；验证行只进行转换，不重新拟合。拟合模型、折身份、预测分片和符合条件的验证键会一并持久化。
#
# 此笔记本会执行已声明的 SDF 配置并发布相应的目录行。IC 仍仅用于诊断。`13_backtest` 中的等权验证回测负责选择配置。
#
# 阅读后文时请记住这一点：这是本案例研究中理论动机最充分的模型，但不会因此获得特殊地位。它的各行与线性模型的结果进入同一筛选流程，依据相同的统计量进行选择，而且可能输给一个完全不依赖资产定价论证的梯度提升配置。关于模型为何应当有效的理论故事更动听，并不构成它确实有效的证据。
#
# 前置要求：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-a-stochastic-discount-factor-is"></a>
#
# ## 什么是随机贴现因子
#
# 资产定价理论有一条核心结论值得直白地说明，因为本笔记本所做的一切都以此为基础。如果价格满足无套利条件，那么就存在一个随机变量——称为 `m`——使得对每项资产，`m` 与该资产收益乘积的期望都是同一个常数。一个对象为所有资产定价：股票、债券、玉米期货，无一例外。这个对象就是**随机贴现因子**。
#
# 它的用途在于将“哪些资产的收益更高，原因是什么”转化为一个关于单一量的问题。资产的收益与 `m` 呈负协方差时，就会获得风险溢价——也就是说，它在 `m` 所指示的昂贵状态中支付较差，而投资者最在意在这些状态下得到保护。按照这种观点，风险溢价不是对方差的补偿，而是对资产在支付最重要的状态下未能兑现回报的补偿。
#
# `m` 无法直接观测，但它是一个定义明确、可以估计的对象。使用神经网络估计它，就不必预先假定它采用哪一种函数形式——这一点很重要，因为那些预先作出函数形式假设的经典模型（例如市场因子，或以线性方式纳入的一小组特征）长期以来一再被数据拒绝。
#
# <a id="how-this-differs-from-10a-on-two-axes-rather-than-one"></a>
#
# ## 它与 `10a` 的区别体现在两个维度，而非一个
#
# 本阶段的索引页将两个配置的区别概括为目标不同。这一点没错，但并非全部区别——两者看到的数据也不同。对此作出准确说明很有必要，因为数据差异会改变各自能够发现什么。
#
# **PCA 只看收益。** `run_pca_fold` 接收特征面板，并在拟合前用 `del` 将其丢弃；它拿到的只有品种收益矩阵，没有其他数据。
#
# **SDF 既看收益，也看特征。** `run_sdf_fold` 会将 `chars_train` 传递给
# `_cross_section_batch(chars_train, returns=returns_train)`，其构造的工具变量数量根据特征宽度确定。因此，carry、动量和波动率在这里会作为输入，而在 `10a` 中不会。
#
# 这两项差异会叠加。PCA 只使用收益，询问哪些方向最能解释收益的变动。SDF 则询问由可观测特征加权的哪种资产组合最能解释收益的横截面——因此它能够表达“carry 较高、波动率较低的品种在这一因子上具有载荷”这样的关系；PCA 在结构上做不到，因为它根本看不到 carry。
#
# 这就是为什么两者之间的比较有信息价值，而不是装饰性的比较。SDF 获胜，说明特征携带了收益协方差尚未编码的定价信息。PCA 获胜，则说明这些特征没有带来这种额外信息，而且额外自由度换来的只是过拟合。

# %%
"""拟合已声明的 CME 期货随机贴现因子种群。"""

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
# 两个收益预测期限都使用指定的随机贴现因子配置。解析后的计划会在拟合前显示符合条件的行、折、特征数量、检查点计划和身份。
#
# **该模型使用 `cuda` 发布，并在 `setup.yaml` 中声明，而不是通过检测确定。** 设备会纳入经哈希的计算规格，同时进入 `runtime` 和 `numerical_runtime`；如果交由 `preferred_latent_device()` 处理，那么在 GPU 主机上会解析出一种训练身份，在 CPU 主机上则会解析出另一种训练身份，但两者都以此种群的名称发布。`10a_pca` 将同一项声明覆盖为 `cpu`，因为 PCA 没有可记录的 GPU 实现。
#
# **这里不会因为拟合未收敛而报错。** 共享运行器只对 IPCA 强制要求收敛，而本案例研究没有声明 IPCA；对于随机贴现因子，它会将训练历史和终止 Sharpe 记录为折级附加信息，但不会检查二者。这是共享代码中的缺口，而非本笔记本的问题，因此下文声称的只是每个已声明检查点都已生成并注册，而不是声称目标函数在训练当时已经收敛。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog(
    "latent_factors",
    labels=ALL_LABELS,
    config_names=("sdf",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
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
# 共享的潜在因子运行器会在每个训练折内拟合表示、持久化拟合状态，并在发布前要求验证集键集合完整。
#
# <a id="why-checkpoints-are-part-of-what-gets-selected"></a>
#
# ### 为什么检查点也是筛选内容的一部分
#
# 神经网络拟合不是一个模型，而是一条轨迹。随着训练推进，它会经过一系列状态；选择保留哪个状态，与选择架构同样重要。`checkpoint_epochs` 声明该配置发布哪些训练轮次，因此每个已声明轮次对应的检查点都会成为独立的候选行，`13_backtest` 再像选择其他配置一样，根据验证回测 Sharpe 在其中进行选择。
#
# 发布这些检查点，而不是挑选其中一个，是诚实的做法。根据验证集表现挑出最佳训练轮次，再报告该模型的验证集表现，就是在被报告的数值内部进行筛选；即使这个选择是人工作出的，也仍然如此。预先声明检查点，就把这项选择放进与其他所有选择相同的筛选流程和试验次数中；下游的 deflated Sharpe 会以该试验次数为除数。
#
# 这构成了与 `10a` 的具体对照：它每折只有一个拟合状态，没有需要保存的检查点；它的解是闭式的，因此不存在一条可以从中挑选某个状态的训练轨迹。
#
# <a id="what-the-fold-discipline-protects"></a>
#
# ### 折内训练规范保护什么
#
# 表示由训练行确定，验证行只进行转换，不重新拟合。对于同时读取特征和收益的模型，这项规范要保护两个信息通道，而不是一个：因子不能受到验证集收益的影响，工具变量权重也不能受到验证集特征的影响。违反任一项都会产生看起来很普通的预测，也会让回测正常运行。
#
# <a id="why-the-complete-key-set-is-required"></a>
#
# ### 为什么要求键集合完整
#
# 这与 `10a` 要求键集合完整的原因相同，结构上的原因也相同：这是一个横截面模型，因此缺少一个品种并非只会缺少一个预测——它会改变估计出的因子，进而改变该折发布的每一个预测。键集合不完整时会遭到拒绝，不会以缺项的状态发布。
#
# <a id="where-the-freedom-cuts-against-it"></a>
#
# ### 模型自由度过高会带来什么问题
#
# SDF 的容量远大于协方差矩阵的特征向量所能表达的容量，而这个面板只有 30 种品种。对于这样大小的面板，这种容量既可能拟合噪声，也可能拟合结构，训练损失无法区分二者。这就是 `10a` 作为值得战胜的基线而非形式性流程的原因；也因此，即便 SDF 以微弱优势取胜，其证据强度仍会弱于优势幅度表面上暗示的程度。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name="cme_futures-sdf-validation-v1",
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study, name="cme_futures-sdf-validation-v1", declared=SUPERSEDES_POPULATION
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
    raise RuntimeError("stochastic discount-factor execution returned a partial prediction")
catalog
