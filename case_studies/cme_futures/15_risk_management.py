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
# <a id="cme-futures-risk-overlays"></a>
#
# # CME 期货：风险覆盖
#
# 对每个收益期限，本笔记本从不可变的信号结果与配置结果并集中选择验证 Sharpe 最高的配置，然后应用案例研究配置中声明的所有持仓级风险规则。止损、跟踪止损和时间退出参数会在验证回测前固定，不会根据用于评估它们的同一条验证价格路径进行校准。
#
# 风险规则会在按品种键索引的目标决策通过类型边界后，于现有期货引擎内执行。每项已声明规则都必须完成，所得逐标签候选集仍有资格参与最终验证选择。

# %% [markdown]
# <a id="what-a-risk-overlay-is-and-why-it-is-a-separate-stage"></a>
#
# ## 什么是风险覆盖，以及为何将其作为独立阶段
#
# 此前的阶段决定*持有哪些资产*：信号为品种排序，配置规则决定每个品种持有多少。风险覆盖则决定*何时停止持有*——它叠加在已有持仓之上，并在信号从未考虑过的条件下平仓。
#
# 此处使用三种常见规则。**止损**会在持仓亏损超过入场后设定的金额时退出。**跟踪止损**会在持仓从最佳价位回撤达到设定金额时退出，因此它保护的是尚未实现的收益，而不只是入场价。**时间退出**会在固定持有期后平仓，不论持仓表现如何；其依据是，具有特定期限的信号对该期限之后的走势没有判断。
#
# <a id="the-asymmetry-these-introduce-which-is-the-point-and-the-danger"></a>
#
# ### 这些规则引入的不对称性：既是目的，也是风险
#
# 信号围绕自身预测具有对称性：它同样可能在任一方向上判断错误。止损则不对称。它截断收益分布中的亏损一侧，却保留盈利一侧，这正是它有吸引力的原因。
#
# 止损还会在可能最不利的时点把未实现亏损变成已实现亏损，并放弃之后可能出现的反弹。对于均值回归信号——本案例研究交易的 carry 正是这类信号——这会产生直接冲突：恰恰在信号所押注的机会变得最有吸引力时，持仓被平掉。均值回归策略中的止损并非免费的风险缩减，而是对策略本身的改变，而且这种改变很容易使策略变差。
#
# 这正是要通过测量而不是假设来评估风险规则的原因。风险管理是策略中最不应依赖直觉的环节，也是最常有人把“显然谨慎”当成结论、却不进行检验的环节。
#
# <a id="why-the-parameters-are-fixed-before-the-backtest-and-not-after"></a>
#
# ### 为什么在回测前固定参数，而不是之后
#
# 止损距离和持有期来自 `config/setup.yaml`，并在验证回测开始前固定。它们刻意**不**根据随后用于评估它们的价格路径进行校准。
#
# 原因在于，本阶段很容易在不知不觉中作弊。若尝试多个止损水平并保留验证 Sharpe 最高的一个，就会挑出最能避开这段历史中恰好出现的回撤的水平，并把结果报告为风险改善。这样的改善无法泛化，输出数据框也不会显示发生了什么——收益只会看起来更好。将参数固定在配置中，才能让有无风险覆盖之间的比较成立。
#
# <a id="why-every-declared-rule-must-finish"></a>
#
# ### 为什么每项已声明规则都必须完成
#
# 若某项规则失败后被跳过，候选集就会悄然变成“碰巧运行成功的规则”，而下游仍会把它当作已声明的完整集合来选择。只有让笔记本失败，才能保证实际种群与配置声明相同。
#
# <a id="these-candidates-stay-eligible"></a>
#
# ### 这些候选项仍有资格入选
#
# 与成本扫描不同，风险覆盖结果属于最终候选池。`19_strategy_analysis` 会在信号、配置和风险覆盖回测的并集中进行选择，因此，若某个风险覆盖确实提高了验证 Sharpe，它可以成为本案例研究最终采用的方案；若没有改善，也会与应用它的配置并列显示。

# %%
"""运行已声明的 CME 期货风险覆盖种群。"""

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    create_label_candidate_sets,
    open_study,
    pre_overlay_results,
    product_universe_table,
    rank_by_validation_sharpe,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import supersedes_for_run
from case_studies.utils.sweep_config import get_position_risk_controls, get_top_n_predictions

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 风险种群以其名称为键保持不可变，因此若本次运行的成员发生变化，就必须说明它将退役哪一代。任何上游变更都会改变回测身份和成员——例如修正标签、变更核算字段，或在注册表重置后重跑；若未说明替代对象，`OfficialPopulation.create` 会拒绝在已有名称下写入不同的成员列表。此处以字面量声明该参数，使按当前提交版本运行笔记本时会重新计算已有记录中的种群。首次创建快照时留空。
RISK_POPULATION = "cme_futures-risk-validation-v1"
SUPERSEDES_RISK_POPULATION: str = ""

# 风险覆盖网格对每个标签采用多少个父配置。`None` 表示读取
# `backtest.sweep.top_n_predictions.risk_overlay`，每个案例研究都将其声明为 1；这个窄范围是有意设定的：风险覆盖是在同一组验证折上进行的第二次搜索，因此本阶段要回答的是某项控制是否能改善筛选流程已经选出的配置。截至 2026-09-20，此处的 1 还是字面量 `[0]`，而不是从声明中读取的数字，因此本案例研究无法像其他四个案例研究那样评估其他宽度。若运行时使用更宽的范围，本笔记本发布的每个名称都会对应不同成员列表，因此与缩窄范围的运行一样，也需要新的 `RISK_POPULATION` 和 `SUPERSEDES_CANDIDATE_SETS`。
TOP_N_COMBOS = None

# 本笔记本冻结的逐标签候选集也以名称为键保持不可变，理由与上述种群相同：若名称已存在而成员列表发生变化，`CandidateSet.create` 会拒绝写入。此前没有参数传入该函数，因此任何成员变动的运行——扩大扫描范围必然会造成这种变化——都会在拟合完成后的冻结步骤停止，且没有参数可以处理这种情况。
#
# 每个名称都映射到本次运行要退役的版本。`"live"` 会沿用系谱并查询当前版本，因此不会过期；若直接指定最新版本，只有在下次发布之前才有效，因为 `create` 只接受当前版本。该声明会经由 `candidate_set_supersedes` 解析，而不是直接传入；因此，读者从无版本可替代、通常甚至没有 `candidate_sets` 表的干净副本运行时，会发布第一代，而不会遭到拒绝。成员未变的重跑不会读取该参数：候选集哈希由成员及其约定计算，现有名称绑定会返回已有结果。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-risk-fwd_ret_5d-v1": "live",
    "cme_futures-risk-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="fixed-per-label-inputs-and-risk-rules"></a>
#
# ## 固定的逐标签输入和风险规则
#
# 不得限制候选数，也不得依据运行时间跳过规则。配置中的列表就是完整种群。
#
# **风险覆盖应用于什么。** 风险覆盖必须作用于一项已有策略，每个标签各有一个父策略：从不可变的信号和配置阶段并集中选择验证 Sharpe 最高者。选择两个阶段中最好的策略，而不是只选信号阶段的策略，这一点很重要，因为若在较弱的父策略上测试风险覆盖，评估的就是本案例研究本来不会采用的策略。
#
# **为什么逐标签选择，而不是全局只选一个。** 每个收益期限都是不同的预测问题，其最佳配置应在该期限内选择。若跨所有标签只选一个父策略，最强期限的配置就会替代它从未拟合过的其他期限配置，风险覆盖比较也会因此受到父策略标签来源的混杂。每项已配置规则都会应用于每个标签自己的父策略，因此同一标签内的比较是同类对同类。
#
# **为什么完整配置列表就是种群，且不设置上限。** 运行时间上限会让候选集合取决于任务耗时，这意味着重跑时可能从另一组候选中选择，却没有记录这种变化。规则正是因为写在配置中，才使种群由配置决定，而不是由执行过程决定。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions("cme_futures", "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
universe = product_universe_table()
universe

# %%
risk_controls = get_position_risk_controls("cme_futures")
if not risk_controls:
    raise ValueError("the configured position-risk population is empty")

request_rows = []
for label in labels:
    ranked = rank_by_validation_sharpe(
        study,
        pre_overlay_results(
            study,
            label=label,
            execution_tier=EXECUTION_TIER,
            supersedes_by_set=SUPERSEDES_CANDIDATE_SETS,
        ),
    )
    for selected in ranked[:TOP_N_COMBOS]:
        strategy = selected.spec()["strategy"]
        prediction_hash = selected.registry_record()["prediction_hash"]
        for control in risk_controls:
            rule = {key: value for key, value in control.items() if key != "name"}
            request_rows.append(
                {
                    "request_name": f"{selected.hash}-risk-{control['name']}",
                    "prediction_hash": prediction_hash,
                    "label": label,
                    "signal": strategy["signal"],
                    "allocation": strategy.get("allocation"),
                    "risk": {"position_rules": [rule]},
                    "costs": None,
                    "chapter": "ch19",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "risk")

# %% [markdown]
# <a id="execute-and-freeze-risk-candidates"></a>
#
# ## 执行并冻结风险候选项
#
# 每个请求都携带拟合预测的检查点、按品种作出的决策、折间状态转换策略、合约与展期输入，以及一项风险规则。若成员缺失，会在候选集创建前失败。
#
# 一个请求代表将一项规则应用于一个父策略，因此应相对于该父策略评估规则效果，而不是相对于整体领域。两项规则即使都提高了 Sharpe，也不意味着它们可以组合：它们可能会因相同的行情而退出，其联合效果也不等于各自效果之和。此处没有估计联合效果；若读者仅依据此表叠加规则，就等于假定了此处并未测量的可加性。
#
# 结果会作为命名种群冻结；参数单元格中的 `SUPERSEDES_RISK_POPULATION` 用于指定重跑要退役的版本。已退役快照仍保留在注册表中，不会删除，因此引用早期版本的 Sharpe 时仍可追溯到实际用于计算的种群。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=RISK_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=RISK_POPULATION,
        declared=SUPERSEDES_RISK_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="risk", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 表示每个成员是由本次运行计算，还是因为相同身份已被记录而直接从注册表读取。若扫描已登记，重跑的所有成员都会标为 `reused`，并在几秒内完成；没有这一列，就无法分辨它是重用了记录，还是重新计算了每一行。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `19_strategy_analysis` 会从信号、配置和风险覆盖结果的并集中进行最终选择。成本敏感性记录不参与选择。
#
# 有一点需要在阅读 `16_costs` 时一并考虑：风险覆盖只会增加交易。每次止损触发，都是信号未要求的退出，而且之后往往还会重新入场。因此，即便风险覆盖在此提高了 Sharpe，计入摩擦成本后仍可能是更差的策略；这两个笔记本应结合阅读，而不是依次割裂地看。这也是为何对选中配置进行成本评估时，会保留风险覆盖，而不是移除它。
