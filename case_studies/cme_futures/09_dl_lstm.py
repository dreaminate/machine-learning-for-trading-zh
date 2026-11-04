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
# <a id="cme-futures-sequence-models"></a>
#
# # CME 期货：序列模型
#
# 本笔记本评估已声明的 NLinear 和 LSTM 序列配置。每个输入窗口包含同一种产品的观测，并在其预测时间戳之前结束。清除间隔和折边界可防止序列跨入其他验证区间，
# 隐藏状态也不会在不同产品或不同折之间传递。
#
# 每个已声明的训练轮次检查点都会发布，并附带拟合权重及准确的时序资格信息。MC dropout 不是未声明的附加实验。配置选择仍由 `13_backtest` 中的验证回测决定。
#
# 前置要求：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="what-a-sequence-model-reads-that-the-other-families-do-not"></a>
#
# ## 序列模型读取了其他模型族无法读取的信息
#
# 截至目前，所有模型族在每个决策时点看到的，都是每种品种一行：一组描述该品种当时状态的特征向量。关于它如何走到当前状态的信息，必须经过特征工程写入某一列，例如 21 个交易时段的波动率、动量综合指标，或相对于滚动窗口计算的 carry z-score。模型看到的是汇总结果，而不是变化路径。
#
# 序列模型读取的是变化路径。它的输入是同一种品种的一段连续观测窗口，模型架构也专门设计为利用这些观测的先后顺序。这里要检验的主张是：近期历史路径的形态携带着任何一组固定汇总统计都没有捕捉到的信息——即使两个品种最终数值相同、21 个交易时段的波动率也相同，一个品种的 carry 稳步上升至当前水平，仍不同于另一个品种先急剧上升又回落的情形。
#
# 对于 30 种期货品种，这些窗口也是本案例研究中最稀缺的数据。基于特征行的模型每种品种、每个交易时段可获得一个训练样本；序列模型则需要用完整窗口作为一个样本，因此同一段历史产生的独立样本更少，而且样本之间大量重叠。这就是从数据结构上预期这些模型在这里会比拥有数百万条序列的基准任务更难奏效的原因；解读回测报告时，也应把这一点一并考虑。
#
# <a id="two-architectures-and-why-both"></a>
#
# ### 两种架构，以及为何都要使用
#
# **LSTM** 每次处理窗口中的一个时点，将隐藏状态向前传递，并学习保留什么、遗忘什么。它是一种通用方案，而这种通用性也有代价：参数很多，训练速度慢；面对短而嘈杂的序列时，它有足够的容量记住训练数据。
#
# **NLinear** 几乎与之相反。它将窗口线性映射为预测值，并在映射前进行归一化：先减去窗口中的最后一个数值，再在映射后加回去。减去该数值正是它的核心思想：这样模型预测的是序列从当前所在位置开始的*变化量*，而不是数值水平；这会去除原本会主导朴素拟合的漂移。
#
# 之所以纳入 NLinear，是因为近期一系列研究发现，在许多预测基准上经过审慎评估后，简单线性基线能够达到或超过复杂的序列架构；这一发现经受住了足够的审视，值得据此设计模型。同时运行两种模型，才能把“复杂模型理应胜出”变成由本案例研究实际测量的结果，而不是未经检验的假设。
#
# <a id="where-a-sequence-model-can-leak-and-what-stops-it"></a>
#
# ## 序列模型可能发生泄漏的环节及其阻断方式
#
# 窗口覆盖一段时间，而不是一个时间点，因此序列模型比其他模型族多出一些可能发生泄漏的环节。
#
# - **每个窗口都在其预测时间戳之前结束。** 窗口包含的最后一个观测严格早于所预测的时点，因此预测过程不会读到它正在预测的那根 bar。
# - **清除间隔和折边界阻止窗口跨入其他区间。** 如果没有它们，一个恰好在折边界之后结束的窗口会向前跨过边界，验证行便会根据与训练期重叠的窗口进行预测。这种错误在输出中无法看出来：预测日期正确，收益也是真实的。
# - **隐藏状态不会在不同品种或不同折之间传递。** LSTM 的状态会累积它看到的所有信息，因此把状态带过边界，也会把信息带过边界；而且与特征列不同，状态不会出现在任何数据框中，下游没有任何环节能够检测到它。
#
# 这三项是彼此独立的机制，并非同一项保证重复表述三次；因此它们分别强制执行，而不是只对输出进行一次检查。

# %%
"""拟合已声明的 CME 期货序列模型种群。"""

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
from case_studies.research import population_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次运行要替代的种群哈希值，从注册表读取并由人工设置。首次创建种群时设为 None；
# 如果重跑后的成员发生变化，而未提供它所替代种群的哈希值，这次重跑就会被拒绝；
# 拒绝信息会指出所需的值。
SUPERSEDES_POPULATION: str | None = "8c2c87299a47"
# 拟合所用的设备。为空时，表示该种群发布时使用的设备。
DEVICE: str = ""
# 本次运行要发布到的种群。为空时发布到 canonical 种群；在另一台设备上运行时不能这样做。
POPULATION_NAME: str = ""

# %% [markdown]
# <a id="declared-requests"></a>
#
# ## 已声明的请求
#
# 请求各行标明架构、标签和已发布的配置。序列长度、检查点计划、随机种子、间隔策略和设备都会纳入解析后的计算身份。
#
# **设备在此处显式声明，而不是继承而来。** 未提供覆盖值时，共享序列适配器会回退到
# 字面量 `"cuda"`，该字面量写在 `case_studies/utils/deep_learning.py` 中；解析请求时会抛出
# `CUDA was requested for sequence training, but CUDA is unavailable`，而不会悄悄把拟合
# 切换到 CPU。这个拒绝发生在请求解析阶段，因此任何拟合开始前就会出现。在请求中说明
# 这一点，读者就能在遇到该要求时看到它，而不必等到低两层代码中才发现。无论是否提供
# 覆盖值，解析后的规格哈希都相同，因此这里写明的是已发布运行实际使用的设备。
#
# 设备决定了拟合模型本身，而不是模型旁的一条备注：同一架构在 GPU 和 CPU 上训练时，求和
# 顺序不同，最终得到的权重也不同。`PUBLISHED_DEVICE` 是该种群拟合时使用的设备，
# canonical 种群不接受其他设备。没有 NVIDIA 显卡的读者可以设置 `DEVICE="cpu"`，并传入
# `POPULATION_NAME`，把同一网格拟合到自己的种群中；回测不会读取这个种群。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r}, which is not the {PUBLISHED_DEVICE!r} this "
        f"population was published on, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

population_name = POPULATION_NAME or "cme_futures-deep_learning-validation-v1"

study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
requests = model_request_catalog("deep_learning", labels=ALL_LABELS)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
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
# 共享序列适配器负责构建窗口、重新加载检查点、覆盖全部预测，以及运行重启。失败的配置
# 无法从种群快照中自行移除。
#
# **“无法自行移除”是这句话的关键限定。** 编写参数扫描时，一种自然做法是捕获失败、记录
# 日志，然后继续使用成功的配置；这样得到的种群由实际成功训练的内容决定，而不是由预先
# 声明的内容决定。排行榜看起来依然合理，而且失败的配置与从未请求过的配置无法区分。
# 序列模型比其他模型族更容易出现这种问题，因为它们会耗尽内存，
# 或在数据稀少的品种上无法收敛。
#
# <a id="what-mc-dropout-is-and-why-it-is-declared-rather-than-switched-on"></a>
#
# ### MC dropout 是什么，以及为什么要声明它，而不是临时启用
#
# 训练期间的 dropout 会随机停用一些单元，使网络无法依赖某一条固定路径。**MC dropout**
# 会在预测时继续启用 dropout，并多次执行前向传播，因此每次传播都会得到略有不同的答案，
# 这些答案的离散程度可估计模型对该预测的不确定性。
#
# 这是一个有用的量——让仓位规模与不确定性成反比的资产配置器会需要它——但它会改变模型的输出。
# 对随机前向传播结果取平均，得到的预测值不同于确定性预测值；如果某次运行悄悄启用了它，
# 同一个配置名称下就会发布不同的数值。因此，它属于已声明配置的一部分，并纳入计算身份；
# 这正是开头所说“不是未声明的附加实验”的含义：种群要么明确说明这些预测采用了 MC
# dropout，要么说明没有采用，任何一次运行都不能自行决定。
#
# <a id="why-checkpoints-are-published-rather-than-chosen"></a>
#
# ### 为什么发布检查点，而不是从中择优
#
# 与 `08_tabular_dl` 一样，神经网络拟合是一条轨迹。如果先根据验证集表现挑出最佳训练轮次，
# 再报告该模型在验证集上的表现，那么被报告的数值本身就包含了这次筛选。每个已声明的检查点
# 都会成为一个候选行，由 `13_backtest` 根据 Sharpe 在这些候选中进行选择；因此，这项选择
# 与其他所有选择处在同一筛选流程中，也计入相同的试验次数。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_catalog(
        study,
        requests,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=population_supersedes(
            study,
            name=population_name,
            declared=SUPERSEDES_POPULATION,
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
).sort("label", "config_name", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("sequence execution returned a partial prediction")
catalog
