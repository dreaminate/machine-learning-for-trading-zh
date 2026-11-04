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
# <a id="sp-500-options-the-risk-overlay-boundary"></a>
#
# # 标普 500 期权：风险覆盖层的适用边界
#
# 在其他案例研究中，本阶段会增加风险覆盖层：该规则作用于配置器给出的权重，可限制单个头寸、在回撤后缩小组合规模，或设定目标波动率。覆盖层以目标权重变换的形式表达；这在那些案例研究中可行，因为每个头寸是单一工具的数量，其风险会随数量变化。
#
# 此处的卖出跨式组合并非如此。增加或减少合约数量，确实会同时改变期权两条腿、对冲、成本和以美元计的希腊值，因此问题不在于期权风险不随数量变化，而在于期权引擎根本看不到可供调整的数量。引擎同时持有五个每周批次，每个批次固定占用五分之一资金，并将批次内权重归一化为总和 1；因此，覆盖层即使将这些权重缩小，也会被重新归一化回原值——组合中没有可转入的现金头寸。于是，执行路径会拒绝风险配置块，而不是接受后再悄悄丢弃。真正控制该策略的设置——delta 对冲阈值、结算约定、入场成本模型，以及同时运行的每周批次数——都属于策略规格本身，并固定在 `12_backtest` 中；之后 `15_costs` 会改变其中一项，以衡量结果对它的依赖程度。
#
# 因此，本案例研究没有声明任何风险覆盖层变体；本 notebook 会对此进行检查，而不是假定其成立。它会解析 `13_portfolio_management` 输出的候选集合，显示配置中的风险请求集合为空，并演示若配置了风险请求会被拒绝，最后确认没有写入任何内容。
#
# 这是四个回测阶段中的第三个，也是最后一个可能向候选池添加运行结果的阶段。它不登记任何结果，因此 `15_costs` 定价并由 `18_strategy_analysis` 报告的候选池，仍是 `13_portfolio_management` 留下的集合。成本分析在本 notebook 之后运行，而非与之并行，从而使最后进行选择的阶段也是最后运行的阶段。
#
# **学习目标**
#
# - 识别通用投资组合控制何时无法应用于某种金融工具，并说明该工具的什么特性导致其不适用。
# - 阅读一个有意不产生结果的阶段，并从注册表而非 notebook 自述中核查这一点。
#
# **书中参考**：第 19 章
#
# **前置条件**：[`13_portfolio_management`](13_portfolio_management.ipynb) 发布的最终候选集合，以及该集合所依据的 [`12_backtest`](12_backtest.ipynb)。

# %%
"""验证标普 500 期权风险覆盖请求为空这一边界。"""

import polars as pl

from case_studies.research import CandidateSet, Result
from case_studies.sp500_options.research_workflow import (
    open_study,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
)

CASE_STUDY = "sp500_options"
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="the-candidate-set-that-passes-through"></a>
#
# ## 继续传递的候选集合
#
# 集合中的每个成员都必须是完整回测结果，之后集合才会进入下一阶段；这样，部分结果就不会因被一个不产生任何内容的阶段传递过去而进入选择环节。

# %%
if EXECUTION_TIER != "canonical":
    raise ValueError("risk-boundary validation requires the canonical candidate set")
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
candidates = CandidateSet.one(study, name=STRATEGY_CANDIDATES)
if candidates.member_kind != "backtest":
    raise TypeError("the finalized strategy candidate set must contain backtests")
backtests_before = study.backtests.table()
members = backtests_before.filter(pl.col("backtest_hash").is_in(candidates.members))
if members.height != len(candidates.members) or members.filter(~pl.col("complete")).height:
    raise RuntimeError("the finalized strategy candidate set is incomplete")

# %% tags=["results"]
pl.DataFrame(
    {
        "candidate_set": [candidates.name],
        "candidate_set_hash": [candidates.hash],
        "member_count": [len(candidates.members)],
        "stages": [", ".join(sorted(members.get_column("stage").unique().to_list()))],
    }
)

# %% [markdown]
# <a id="the-configured-risk-requests"></a>
#
# ## 配置的风险请求
#
# 头寸级控制作用于单个持仓，组合级控制则作用于整个组合。两类列表都来自 `config/setup.yaml`，且在本案例研究中均为空。通过读取列表而非在 notebook 中写死为空，可以完成实际检查：若在配置中添加控制，下方单元格就会报错，而不会悄悄运行期权执行路径无法表示的覆盖层。

# %%
risk_rows = [
    {"scope": "position", **request} for request in get_position_risk_controls(CASE_STUDY)
] + [{"scope": "portfolio", **request} for request in get_portfolio_risk_controls(CASE_STUDY)]
risk_requests = (
    pl.DataFrame(risk_rows)
    if risk_rows
    else pl.DataFrame(schema={"scope": pl.String, "name": pl.String, "method": pl.String})
)
if not risk_requests.is_empty():
    raise RuntimeError("risk variants require an implemented typed options path before execution")
risk_requests

# %% [markdown]
# <a id="what-happens-to-a-risk-request-that-is-submitted-anyway"></a>
#
# ## 提交了风险请求后会发生什么
#
# 拒绝逻辑位于执行路径中，而非本 notebook 内，因此读者自行编写请求时也会受到同样的限制。下方单元格会针对 Sharpe 最高的候选构建一个风险请求，并确认其在任何拟合或写入发生前就被拒绝。
#
# 探针会打开该候选并原样复制其策略，因此风险配置块是请求中唯一新增的内容。若替换为本 notebook 自行构造的信号，那么拒绝结果说明的将是替代信号，而非流程实际产生的候选。

# %%
probe_member = members.sort("sharpe", "backtest_hash", descending=[True, False]).row(0, named=True)
probe_strategy = Result.open(study, probe_member["backtest_hash"]).spec()["strategy"]
probe = strategy_request_frame(
    [
        {
            "request_name": "risk-overlay-probe",
            "prediction_hash": probe_member["prediction_hash"],
            "label": probe_member["label"],
            "signal": probe_strategy["signal"],
            "allocation": probe_strategy.get("allocation"),
            "risk": {"name": "position_cap", "method": "max_weight", "max_weight": 0.1},
            "costs": probe_strategy.get("costs"),
            "chapter": "ch19",
        }
    ]
)
try:
    run_official_backtest_requests(study, probe, population_name=None)
except ValueError as refusal:
    # 拒绝原因必须明确指向风险覆盖层。该请求还包含候选的成本配置块，而此执行路径会单独拒绝该配置；因此，若接受任何 ValueError，就可能把因成本配置导致的拒绝误报为风险边界生效。
    if "risk overlay" not in str(refusal):
        raise RuntimeError(
            f"the request was refused for something other than risk: {refusal}"
        ) from refusal
    print(f"risk request refused: {refusal}")
else:
    raise RuntimeError("the option execution path accepted a risk overlay it cannot represent")

# %% [markdown]
# <a id="nothing-was-written"></a>
#
# ## 未写入任何内容
#
# 读取注册表并与探针运行前的快照比较。该阶段声称没有写入任何内容，因此需要对照实际存储进行检查，而非依赖 notebook 自己维护的计数器。

# %% tags=["results"]
backtests_after = study.backtests.table()
if backtests_after.height != backtests_before.height:
    raise RuntimeError("the empty risk boundary wrote a backtest result")
if set(backtests_after.get_column("backtest_hash")) != set(
    backtests_before.get_column("backtest_hash")
):
    raise RuntimeError("the empty risk boundary changed the published backtest set")
pl.DataFrame(
    {
        "check": ["configured risk requests", "backtests before", "backtests after"],
        "value": [
            str(risk_requests.height),
            str(backtests_before.height),
            str(backtests_after.height),
        ],
    }
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 投资组合控制是针对某种头寸表示定义的。若引擎持有完全投资、且批次权重已归一化的组合，就没有可供目标权重覆盖层作用的数量，与具体金融工具无关。
# - 一个不产生任何内容的阶段仍然需要证明这一点；证明应来自存储在运行前后的实际内容，而非 notebook 中的陈述。
# - 在共享执行路径中拒绝不受支持的请求，而非仅在 notebook 中拒绝，才能让该边界同样适用于读者自己的请求。
#
# **已知限制**：本节并未讨论对做空波动率组合实施风险控制是否合理，只说明通用目标权重形式在此无法表达这些控制。要实现它们，需要针对期权特征设计覆盖层，并作用于批次成员、合约选择或对冲规则；这属于策略规格的变更，而非叠加在其上的独立阶段。
