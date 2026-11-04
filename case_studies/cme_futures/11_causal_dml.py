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
# <a id="cme-futures-double-machine-learning"></a>
#
# # CME 期货：双重机器学习
#
# 此笔记本估计每个收益期限对应的已配置处理效应。拟合前，请求会解析结果变量、处理变量、混杂因素、时间安排、禁运间隔、干扰项模型和安慰剂设计。缺少混杂因素会报错，不能借此改变估计目标。
#
# 干扰项模型在留出期之前的完整时间戳面板上训练。HAC 不确定性估计使用已声明的时间顺序，安慰剂反证则按品种内的连续区块进行。`12_model_analysis` 报告因果诊断。交易配置依据验证回测 Sharpe 进行选择。
#
# 这里估计的结果不参与那项选择。因果结果不是候选配置：它不会生成预测集合，不符合回测条件，也不会进入筛选流程。读者在排行榜上找不到它；这是设计如此，而非有所遗漏——这两个阶段回答的是无法相互比较的问题。
#
# 阅读结果时应注意：这里得到的效应较小或不显著，并不意味着交易策略无效；效应较大也不意味着策略得到支持。无论哪种情况，策略成败都由样本外 Sharpe 决定。估计结果改变的是本章可以如何声称策略*为何*有效。
#
# 前置要求：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %% [markdown]
# <a id="the-question-and-why-this-case-study-in-particular-has-to-ask-it"></a>
#
# ## 要回答的问题，以及为何本案例研究尤其需要回答它
#
# 这里的处理变量是 `carry_pct`——近月合约与下一近月合约之间的期限结构价差。这不是为了检验而随意挑出的变量。**Carry 是整个案例研究用来交易的信号。** 从 06 到 10 阶段，每个模型都在以某种形式学习如何依据 carry 及其衍生特征预测收益。
#
# 因此，本笔记本要问的是支撑这一切的前提是否成立：carry 本身是否会推动后续收益，还是仅仅伴随着另一个真正推动收益的因素变动？只要这种关联持续存在，预测模型并不在意是哪一种情况——无论如何都能获利。本章对策略*为何*有效的解释则非常在意，因为即使策略能够获利，建立在错误机制上的解释仍然是错误的。
#
# 这也是为什么不能从回测中得到答案。回测中依据 carry 获得正 Sharpe，只能证明在那段历史中 carry 预测了收益；它无法说明 carry 是否为原因，再多的样本外表现也不能把预测变成因果关系。
#
# <a id="what-is-being-adjusted-for-and-why-each-one-is-a-candidate-explanation"></a>
#
# ### 调整了哪些因素，以及为何每个因素都是一个候选解释
#
# 双重机器学习会先灵活地剔除混杂因素对处理变量和结果变量的解释部分，再估计处理效应。它分别只根据混杂因素预测处理变量和结果变量；所用模型不必假设任何线性关系，然后根据两者各自剩余的部分估计效应。预测采用交叉拟合，因此用于对某个观测取残差的模型从未在该观测上拟合过。
#
# 这里有三个值得认真考虑的竞争性解释，对应三个混杂因素：
#
# - **`vol_21d`。** 处于反向市场的合约往往也面临供应压力，而压力会推高波动率。如果高波动合约仅仅因为波动较大就获得更高收益，那么 carry 看起来会像是得到了回报，尽管它并非原因。
# - **`momentum_composite`。** 在期货市场中，carry 与动量相关——长期处于反向市场的合约往往一直在上涨。未调整的 carry 效应可能其实是一个披着 carry 标签的动量效应。
# - **`carry_rank`。** 这是较为微妙的一项，也解释了为什么混杂因素列表不只是“其他特征”。`carry_rank` 是某个品种在横截面中的相对位置，而 `carry_pct` 是其水平值。两者可能背离：在所有合约的 carry 水平都较高的时期，某合约的 carry 水平可能较高，但其排名仍处于同类中游。按排名调整，就是要检验 carry 的*水平值*是否还携带了超出品种相对位置的信息——而这恰恰是横截面策略已经在利用的内容。
#
# <a id="why-the-standard-error-is-hac"></a>
#
# ### 为什么使用 HAC 标准误
#
# 效应的不确定性使用异方差与自相关稳健估计量计算，因为普通标准误假设残差彼此独立且离散程度相同，而期货面板不满足这两个条件。波动率会聚集，因此有些时期的离散程度比其他时期更大；结果重叠也会使相邻残差联系起来，因此它们彼此携带信息。与普通标准误所假定的情况相比，这两种情况都会夸大样本中的有效信息量，导致置信区间过窄、t 统计量过大。HAC 估计量不会改变效应估计值，而是修正可以据此作出的主张。
#
# <a id="why-the-label-buffer-sizes-the-placebo-block-here-and-not-the-treatment"></a>
#
# ### 为什么这里的安慰剂区块长度由标签缓冲区决定，而不是由处理变量决定
#
# 这项反证会按连续区块置换处理变量，并重新运行整个估计过程，从而构造处理变量不起作用这一假设下的效应分布。区块必须足够长，才能保留数据中的序列依赖；否则，安慰剂就是一个比真实情况更弱的对手，所有 p 值看起来都会显著。
#
# 两种不同的尺度会产生这种依赖，区块长度取其中较长者：
# `block_size = max(label_buffer, treatment_window)`。重叠标签覆盖标签期限，处理变量自身的构造窗口则覆盖其构造所用的时段。
#
# 本案例研究的 `causal.treatment_window` 为 1，原因在于构造方式本身，而不是主观判断。`carry_pct` 的计算公式是
# `(c0_price - c1_price) / c0_price * 12`，使用同一时间戳的两个价格计算。没有滚动运算，没有求平均，也没有跨越时间窗口。因此，这里的约束尺度是标签缓冲区：注册区块对 `fwd_ret_5d` 为 5 个周期，对 `fwd_ret_21d` 为 21 个周期；每一行都会在自己的 `block_size` 旁记录 `block_size_basis` 的值为 `label_buffer`，以说明两个尺度中哪一个决定了区块长度。
#
# **一个 bar 的构造窗口不代表该列在序列上相互独立**，这两件事应当区分。声明的窗口表示公式读取多少根 bar；该列在数据中的实际持续性是另一项量，而且在这里大得多。
# `12_model_analysis` 会从特征面板中测量这种持续性，而不是直接断言；它按每个品种—交易时段一行的粒度计算，因为区块长度正是按这个单位计数，并在对每个品种分别去均值后汇总品种内部的自相关。将每个区块长度与对应滞后阶的自相关进行比较：用于 `fwd_ret_5d` 的 5 个交易时段滞后阶上为 0.52，用于 `fwd_ret_21d` 的 21 个交易时段滞后阶上为 0.14，到滞后阶 63 时则已无法与零区分。5 个交易时段的区块没有保留真实的序列依赖，并使该标签的安慰剂分布收窄了某个幅度，但两个笔记本都没有量化这个幅度；21 个交易时段的区块则覆盖了其中的大部分。分布收窄主要影响这里两项反证中的一项，对两项的影响并不相同。
#
# 与滚动处理变量相比，这里的差别值得记住，因为人们通常会在这一点上弄错。由 252 个交易时段窗口构造的处理变量，其相邻窗口有 251 个时段重叠；如果区块长度依据 21 天的标签缓冲区确定，就会破坏这种重叠，安慰剂分布随之收窄，p 值也会向零塌缩，无论效应是真是假。这正是设置 `max` 的原因。该数值在 `setup.yaml` 中声明，并根据列的构造方式推导；若从窗口列表中推断，就会得到一个表面看似正确、实际却错误的数值。

# %%
"""拟合已声明的 CME 期货双重机器学习请求。"""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    open_study,
    product_universe_table,
)
from case_studies.research import causal_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_REDUCTIONS: dict = {}
# 本次运行将其退役：区块置换反证现在比较 HAC t 统计量，而不是原始效应，因此 CAUSAL_RUNNER_VERSION 已更新，所有因果身份也随之变化。此处列出的行保存了根据收窄后的安慰剂效应计算的 p 值；本次运行将它们替代，而不是修正它们，因为变化的是统计量，而不是算术计算。上述值于 2026-09-10 按标签从每个注册表当前的 canonical 身份中读取。
SUPERSEDES_CAUSAL: str = '{"fwd_ret_5d": "4abb82b8141c", "fwd_ret_21d": "ac5c1a480d24"}'

# %% [markdown]
# <a id="resolve-the-estimands"></a>
#
# ## 解析估计目标
#
# 预览运行的行数和折数限制必须在 `PREVIEW_REDUCTIONS` 中明确指定。它们会纳入计算身份，因此不会被误认为正式因果估计。
#
# **缺少混杂因素应当报错，而不是借机改变估计目标**；有必要将此作为规则写明，因为另一种做法很容易让人心动。若某个混杂因素未能解析却将其删除，请求仍能运行并返回一个数值——但这个数值回答的是另一个问题，没有对缺失因素作出调整，结果中也没有任何标记说明这一点。估计目标是完整的规格：结果变量、处理变量、混杂因素集合、时间安排和禁运间隔共同构成。改变其中任何一部分都会产生不同的量，而不是同一估计目标的一个较差版本。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "preview" and (WORKSPACE is None or not PREVIEW_REDUCTIONS):
    raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
universe = product_universe_table()
universe

# %%
requests = tuple(
    study.causal(
        method="dml",
        label=label,
        execution_tier=EXECUTION_TIER,
        preview_reductions=PREVIEW_REDUCTIONS,
        supersedes=causal_supersedes(
            study,
            SUPERSEDES_CAUSAL,
            label,
            labels=list(ALL_LABELS),
            execution_tier=EXECUTION_TIER,
        ),
    ).resolve()
    for label in ALL_LABELS
)
request_rows = []
for request in requests:
    computation = request.spec["computation"]
    estimand = computation["estimand"]
    population = computation["analysis_population"]
    request_rows.append(
        {
            "label": request.spec["label"],
            "treatment": estimand["treatment"],
            "outcome": estimand["outcome"],
            "outcome_horizon": estimand["outcome_horizon"],
            "confounders": ", ".join(estimand["confounders"]),
            "analysis_rows": population["n_rows"],
            "analysis_timestamps": population["n_timestamps"],
            "request_hash": request.identity,
        }
    )
request_table = pl.DataFrame(request_rows)
request_table

# %% [markdown]
# <a id="execute-and-verify-restart"></a>
#
# ## 执行并验证重启
#
# 共享因果运行器使用确定性随机种子，并为每个已解析请求持久化一份不可变结果。重新打开同一请求时，必须返回相同身份和完整结果。
#
# 重启检查会运行两次请求，并要求哈希相同。这里执行该检查的成本很低，因为第二次调用会由注册表直接返回；而这项检查值得执行，因为因果估计没有外部参照可供核验。预测模型可以通过样本外表现检验；效应估计不能，因此可用的核验方式主要就是可复现性。如果同一规格的两次运行得到的估计不同，就说明随机种子没有控制拟合所依赖的一切，而该数值只会是来自某个无人刻画过的分布的一次抽样。
#
# 上方的 `SUPERSEDES_CAUSAL` 用于让重跑按标签指定要退役的身份。规格发生变化后重新拟合，会为同一标签产生第二个当前身份，而 `CausalResult.one` 会将一个标签解析为唯一结果——因此运行必须说明它要替代哪个身份；被退役的估计仍保留在注册表中，不会删除。

# %%
results = []
for request in requests:
    label = request.spec["label"]
    result = request.run()
    restarted = request.run()
    if not result.complete or restarted.hash != result.hash:
        raise RuntimeError(f"causal request for {label} did not persist completely")
    results.append(
        {
            "label": label,
            "execution_tier": result.execution_tier,
            "complete": result.complete,
            "causal_hash": result.hash,
        }
    )

# %% tags=["results"]
pl.DataFrame(results).sort("label")
