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
# <a id="a-different-question-from-the-one-every-other-model-here-asks"></a>
#
# # 与此处其他模型不同的问题
#
# 从 [`06_linear`](06_linear.ipynb) 到 [`10_dl_tcn`](10_dl_tcn.ipynb)，每个 notebook 都以不同方式询问同一个问题：**根据当前可见的信息，接下来 8 小时收益的最佳预测是什么？**只要模型在样本外也保持良好预测能力，无论其特征是否具有因果作用，它都可能有用。特征共线、使用代理变量或仅仅是巧合都不妨碍预测，只要这种关联能在样本外成立。
#
# 本 notebook 询问的是另一个问题：**在其他已声明驱动因素保持不变时，如果溢价 z-score 更高，后续收益是否会不同？**这是关于干预的问题，再高的预测准确率也无法回答它。这两类结果虽属于同一个案例研究，却不能被当作同一发现报告；因此因果结果使用独立标识登记，绝不会进入 [`13_backtest`](13_backtest.ipynb) 的模型选择集合。
#
# <a id="the-estimand-stated-before-anything-is-fitted"></a>
#
# ## 拟估计量：在拟合前先明确
#
# - **处理变量：**`premium_zscore_14d`，表示溢价相对于自身近期区间的位置。它是连续变量而非二元变量，因此估计结果是斜率，即处理变量每增加一个单位，期望收益变化多少，而非两个群体之间的差异。
# - **结果变量：**`fwd_ret_8h`，决策时点之后一个结算区间的收益。
# - **混杂变量：**`price_vol_14d`、`funding_rate`、`premium_dev_mean_14d`。这些变量被声明为同时影响处理变量和结果变量的驱动因素；对它们进行调整构成了全部识别主张。
#
# 这份清单很短，而如实承认其短小正是本练习的一部分。**双重机器学习只能消除已明确列出的变量造成的混杂。**它无法处理未列出的混杂因素，也无法处理关系方向相反的可能性。列出三个混杂变量，就是主张这三个变量足以解释相关混杂；估计结果的可靠性取决于这一主张。
#
# <a id="what-double-machine-learning-actually-does"></a>
#
# ## 双重机器学习的实际做法
#
# 朴素做法是将结果变量同时对处理变量和混杂变量回归；若混杂变量以非线性方式影响结果，处理变量系数就会有偏，因为线性项未能吸收的部分会泄漏进处理变量。DML 将问题拆为两步，以避免这一问题：
#
# 1. 仅用混杂变量预测**结果变量**，并计算残差。
# 2. 仅用混杂变量预测**处理变量**，并计算残差。
# 3. 用结果残差对处理残差回归。留下的是混杂变量无法解释的处理变量部分，与混杂变量无法解释的结果变量部分之间的关系。
#
# 两个干扰项预测器可以使用任何灵活的学习器，因为因果解释来自残差对残差的回归。**交叉拟合**确保这一步可信：每个观测的残差都由未见过该观测的模型计算，因此过拟合的干扰模型不能凭空制造残差相关性。此处各折按时间排列并带有隔离间隔，因此干扰模型不会使用预测时点之后的数据进行拟合。
#
# <a id="why-the-placebo-is-the-part-to-read-carefully"></a>
#
# ## 为什么要仔细解读安慰剂检验
#
# 无论金融数据中是否存在真实效应，因果估计都会产生一个数值，因此反证结果比点估计更重要。安慰剂检验会置换处理变量并重新估计，估计结果应随之趋近于零。它能否成为真正的检验而非形式步骤，关键在于下表讨论的**区块长度**：若每次只置换一个 bar，就会破坏原始估计之所以难以正确识别的序列依赖；一个消除了难度的安慰剂检验会让估计轻易通过。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 明确陈述拟估计量——处理变量、结果变量、混杂变量、预测期——使他人能够准确理解并提出质疑。
# - 解释交叉拟合防止了什么问题，以及对于存在重叠的金融标签，带隔离间隔的时间顺序交叉验证折为何合适。
# - 说明区块置换安慰剂为何需要足够长的区块来保留序列依赖，以及此处区块长度如何推导而非任意选择。
# - 将因果估计与预测结果分别报告，并用一句话说明把两者合并为何会造成误述。
#
# **书中参考：**第 15 章，交易研究中的因果推断。
#
# **前置条件：**[`03_financial_features`](03_financial_features.ipynb)、[`02_labels`](02_labels.ipynb) 和 [`05_evaluation`](05_evaluation.ipynb)，分别提供特征、收益标签和经清除处理的滚动前推折。
#
# **写入内容：**在 `run_log/registry.db` 中以独立标识登记一项因果结果。该结果由 [`12_model_analysis`](12_model_analysis.ipynb) 与预测结果**并列**报告，而非混在预测结果中。

# %%
import os

import polars as pl

from case_studies.crypto_perps_funding.research_workflow import open_study
from case_studies.research import causal_supersedes

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE = os.environ.get("ML4T_OUTPUT_DIR", "")
LABEL = "fwd_ret_8h"
CONFIG_NAME = "dml"
PREVIEW_REDUCTIONS = {}
OVERRIDES = {}
# 本次运行要替代的因果结果标识。读者的克隆中没有可替代对象——`run_log/` 不会随项目发布，因此首次运行面对的是空登记表；`causal_supersedes` 会在登记表中不存在该声明时将其忽略，所以一个提交到源码中的值可以同时适配这两种情况。若登记表已有结果，但所声明的前序标识不在其中，则会在结果登记时被拒绝；届时 DML 拟合和所有安慰剂重估的成本都已经付出。
#
# 因果结果标识中的源代码版本由 `CAUSAL_RUNNER_VERSION` 决定；它是在 `case_studies/utils/causal.py` 中声明的整数，不会对文件本身计算哈希。因此，除非手动提升该常量，否则修改估计器不会改变标识；若代码修改改变了已登记数值但未提升版本，下一次运行就会命中缓存，并在新代码下返回旧数值。提升版本后，`CausalResult.one` 会将标签解析到唯一的规范标识；若重跑时未声明要替代的结果，登记表中就会有两个有效标识，下一 notebook 会报错“resolved to 2 identities”。
# 本次运行替代的旧结果：区块置换反证现在比较 HAC t 统计量，而非原始效应，因此 `CAUSAL_RUNNER_VERSION` 更新，所有因果标识也随之更新。此处列出的旧结果存有基于收缩后安慰剂效应计算的 p 值；本次运行选择替代它们，而非修正它们，因为改变的是统计量，不是算术。以下哈希根据各登记表中每个标签当前的规范标识读取，日期为 2026-09-10。
SUPERSEDES_CAUSAL: str = "025f6c2f4e3b"

# %% [markdown]
# <a id="1-resolve-the-estimand-and-the-refutation-contract"></a>
#
# ## 1. 解析拟估计量与反证约定
#
# 下方不进行拟合。请求会解析为规格和标识；表格列出决定估计含义的字段：干预对象、测量对象、预测期、干扰项模型的切分方式，以及安慰剂检验的构建方法。拟合前检查这些字段，是提出不同拟估计量的最低成本时机。
#
# `eligible_rows` 表示分析总体，即同时具有处理变量、结果变量和全部混杂变量的行。描述估计依据的数据量时，应报告该数，而非面板总行数。

# %% tags=["results"]
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
request = study.causal(
    method="dml",
    label=LABEL,
    config_name=CONFIG_NAME,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    overrides=OVERRIDES,
    supersedes=causal_supersedes(
        study, SUPERSEDES_CAUSAL, LABEL, labels=[LABEL], execution_tier=EXECUTION_TIER
    ),
)
resolved = request.resolve()
computation = resolved.spec["computation"]
pl.DataFrame(
    {
        "causal_hash": [resolved.identity],
        "outcome": [computation["estimand"]["outcome"]],
        "treatment": [computation["estimand"]["treatment"]],
        "outcome_horizon": [computation["estimand"]["outcome_horizon"]],
        "n_folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "block_size": [computation["refutation"]["block_size"]],
        "block_size_basis": [computation["refutation"]["block_size_basis"]],
        "gap_policy": [computation["refutation"]["temporal_gap_policy"]],
        "eligible_rows": [computation["analysis_population"]["n_rows"]],
    }
)

# %% [markdown]
# `block_size` 决定反证检验是否有效，因此直接列在表中，而非藏在规格里。安慰剂检验会在每个 symbol 内置换连续区块；区块若只有一根 bar，就相当于独立同分布洗牌，会破坏检验本应保留的序列依赖，使检验轻易通过。两项因素造成这种依赖，区块长度取其中较长者：重叠标签覆盖结果预测期，处理变量则覆盖其自身构造窗口。本例结果预测期只有一根 8 小时 bar，而 `premium_zscore_14d` 是基于 42 根 bar 的滚动统计，因此区块长度由处理变量窗口决定，`block_size_basis` 会标明这一点。

# %% [markdown]
# <a id="2-execute-and-register-the-result-separately"></a>
#
# ## 2. 执行并单独登记结果
#
# 拟合会在时间顺序排列的各折中运行干扰项模型，计算残差对残差估计，然后执行安慰剂重估；大部分计算成本来自这一步，因为每次安慰剂抽样都会重复整个流程。
#
# 下方检查会拒绝其*计算定义*与已解析内容不一致的结果。这不是防御性编程：计算定义包含拟估计量、交叉验证折结构和反证约定；若结果携带不同定义，就代表一个已不存在的约定。否则下游 notebook 会将标签解析到两个有效标识并停止运行。
#
# 此处比较 `spec["computation"]`，而非完整规格，因为规格还包含 `provenance`——拟合运行时的 Git 提交、平台和软件包版本。这些信息记录的是当次运行环境，之后从缓存读取该行的运行理应不同。比较完整规格，就相当于要求此后没有任何代码提交；这不是估计量本身的性质，还会导致 notebook 每次在不同提交上重跑都报错，恰与本检查的目的相反。第二次运行不会进行拟合，应如实报告这一点，而非报错。
#
# 比较 `result.hash` 和 `resolved.identity` 也不能完成检查：二者都由同一已解析规格计算出的 `training_hash_from_spec` 生成，因此该比较永远不会失败，也无法验证任何内容。此检查及其理由与 `etfs/12_causal_dml` 相同。

# %% tags=["results"]
result = resolved.run()
if not result.complete:
    raise RuntimeError("causal execution is incomplete")
if result.spec["computation"] != resolved.spec["computation"]:
    raise RuntimeError("the registered causal computation differs from the resolved one")
pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "n_obs": [result.metrics["n_obs"]],
        "complete": [result.complete],
        "execution_tier": [result.execution_tier],
    }
)

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 要点与局限
#
# - **这不是交易信号，不应作为交易信号报告。**该估计回答的是对溢价 z-score 进行干预时会发生什么；[`13_backtest`](13_backtest.ipynb) 的回测回答的才是策略实际能赚多少。将此处结果作为策略证据属于概念错误；单独登记因果结果，就是为了让这种误用必须经过有意操作。
# - **调整仅覆盖声明的三个混杂变量。**DML 只能消除所提供变量造成的偏差。遗漏的共同原因、从收益到溢价的反向因果关系，或测量有误的混杂变量，都不会被处理；本 notebook 中也没有诊断能揭示它们。识别假设需要论证，而非由模型输出证明。
# - **反证检验是结论成立的关键。**无论是否存在真实效应，点估计都会产生数值。真正区分二者的是安慰剂估计是否趋近于零，以及安慰剂是否足够难以通过——这由区块长度决定。
# - **结果标识包含估计器源代码版本。**修改 `case_studies/utils/causal.py` 中的任何内容都会生成不同的因果标识，无论它是否改变数值。这是有意设计的：因果结论依赖估计过程，估计过程一旦改变，在证明估计值未变之前就应视为新的结论。
# - **预览运行不是规范结果。**预览所采用的缩减样本和折数会记录在其标识中，并且不会进入规范模型集合，因此低成本试运行不会被误认为已发布的估计结果。
