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
# <a id="sp-500-options-causal-dml-execution"></a>
#
# # 标普 500 期权：因果 DML 执行
#
# 本 notebook 估计方差风险溢价处理变量对到期收益结果的影响。它通过共享因果边界声明请求，并在执行前展示已解析的估计目标、时间安排、混杂因素、辅助模型、协方差设定和反驳检验方案。
#
# `11_model_analysis` 负责解释因果估计结果。本 notebook 只验证计算并发布制品。
#
# 前置条件：`03_financial_features`、`04_model_based_features` 和 `05_evaluation`。

# %%
"""执行已声明的标普 500 期权因果 DML 请求。"""

import polars as pl

from case_studies.research import causal_supersedes
from case_studies.sp500_options.research_workflow import open_study

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
# 本次运行将替代的结果：区块置换反驳检验现在比较 HAC t 统计量，而非原始效应，因此 `CAUSAL_RUNNER_VERSION` 已变更，所有因果身份也随之变化。此处列出的行保存了基于收缩后安慰剂效应计算的 p 值；本次运行会替代这些行，而非修正它们，因为改变的是统计量，而非算术运算。该值于 2026-09-10 从各注册表中每个标签当前的标准身份读取。
SUPERSEDES_CAUSAL: str = "d034b82943c5"

# %% [markdown]
# <a id="declared-and-resolved-request"></a>
#
# ## 已声明并解析的请求
#
# 预览运行必须声明对样本、标的、折或安慰剂检验所作的所有缩减。标准执行使用完整的留出期前分析总体。
#
# <a id="what-supersedes_causal-retires-here"></a>
#
# ### `SUPERSEDES_CAUSAL` 在此替代的对象
#
# `CausalResult.one` 会将一个标签解析为且仅解析为一个标准身份，因此重拟合必须指明要替代的身份；否则注册表中会存在两个身份并拒绝写入。被替代的身份是 `d034b82943c5`。
#
# 改变的是反驳检验统计量，而非拟合过程。安慰剂循环过去会将每次置换运行的*效应估计值*与观测效应比较。对处理变量进行分块置换会使它脱离控制变量，因此第一阶段无法再预测它，其残差会保留几乎全部方差。该残差方差正是第二阶段效应的整个分母，因此每个安慰剂效应都除以一个比观测效应更大的数，安慰剂分布就会比其所代表的零假设分布更窄。这种偏差方向单一，会使反驳检验看起来通过了。现在改为比较 HAC t 统计量；它包含分母，因此可以抵消这种膨胀。
#
# 被替代的身份拟合了相同的 166,105 个观测，报告的效应也相同，为 0.4098；HAC 标准误为 0.3509，因此无论使用哪种统计量，p 值都是 0.243。其反驳检验 p 值为 0.0099，是 100 次抽样所能报告的最小值，而该效应自身的 t 统计量为 1.17。p 值落在这一下限就是偏差的特征。本 notebook 负责登记和交接；新行将在 `11_model_analysis` 中读取并解释。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
request_table = pl.DataFrame(
    {
        "method": ["dml"],
        "label": ["ret_to_expiry"],
        "config_name": ["dml"],
        "execution_tier": [EXECUTION_TIER],
    }
)
request_table

# %%
request = study.causal(
    **request_table.row(0, named=True),
    preview_reductions=PREVIEW_REDUCTIONS,
    supersedes=causal_supersedes(
        study,
        SUPERSEDES_CAUSAL,
        "ret_to_expiry",
        labels=["ret_to_expiry"],
        execution_tier=EXECUTION_TIER,
    ),
)
resolved = request.resolve()
computation = resolved.spec["computation"]
estimand = computation["estimand"]
causal_plan = pl.DataFrame(
    {
        "treatment": [estimand["treatment"]],
        "outcome": [estimand["outcome"]],
        "confounders": [", ".join(estimand["confounders"])],
        "treatment_observed_at": [estimand["treatment_observed_at"]],
        "outcome_horizon": [estimand["outcome_horizon"]],
        "folds": [computation["cv"]["n_folds"]],
        "embargo_periods": [computation["cv"]["embargo_periods"]],
        "nuisance_model": [computation["model"]["class"]],
        "covariance": ["HAC with the outcome horizon"],
        "placebo_method": [computation["refutation"]["method"]],
        "placebo_block": [computation["refutation"]["block_size"]],
        "placebo_block_basis": [computation["refutation"]["block_size_basis"]],
        "analysis_rows": [computation["analysis_population"]["n_rows"]],
        "training_hash": [resolved.identity],
    }
)
causal_plan

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行并验证
#
# 若缺少混杂因素、时间折无效、辅助模型拟合不完整，或 HAC 标准误不是有限值，共享 DML 运行器就会失败。缓存结果只有在与完整已解析身份一致时才能复用。

# %%
if EXECUTION_TIER == "preview" and (not WORKSPACE or not PREVIEW_REDUCTIONS):
    raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
result = resolved.run()
if not result.complete or result.hash != resolved.identity:
    raise RuntimeError("causal execution did not publish the complete resolved request")

# %% tags=["results"]
artifact = pl.DataFrame(
    {
        "causal_hash": [result.hash],
        "label": [resolved.spec["label"]],
        "execution_tier": [result.execution_tier],
        "complete": [result.complete],
    }
)
artifact

# %% [markdown]
# 已登记的因果制品会交接给 `11_model_analysis`。此处不解释任何估计结果或经验结论。
