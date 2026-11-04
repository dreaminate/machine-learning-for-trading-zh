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
# <a id="cme-futures-portfolio-allocation"></a>
#
# # CME 期货：投资组合配置
#
# 基线阶段按等权验证回测 Sharpe 对完整配置排序。对于每个标签，本笔记本会为指定数量的不同模型配置，保留表现最好的检查点和信号集中度，然后评估已声明的其他持仓规模方法。等权不在这些方法之列：它本身就是基线；而且由于 `stage` 不属于 `backtest_hash`，在此重跑会生成与基线父项哈希相同的行，导致两者之一被静默丢弃。根据本案例研究重建前的存储记录：有 48 行的 `stage='signal'`，同时带有 `allocation.method='equal_weight'`，而配置阶段的等权行一条也没有。
#
# 所有配置器的回看窗口均来自案例研究配置。正式种群在执行前就已固定；机器速度和被捕获的失败都不能改变实际运行哪些配置器。

# %% [markdown]
# <a id="what-allocation-decides-and-why-it-is-not-a-detail"></a>
#
# ## 配置决定什么，以及这为何不是细节
#
# 基线对每个入选品种都持有相同规模。这是真正的选择，而不是没有选择；它表达了一个具体判断：信号排序只包含*持有哪些*品种的信息，不包含每个品种应持有*多少*的信息。
#
# 配置器会质疑这一点。它根据排序无法捕捉的某种属性来决定持仓规模——例如品种的历史波动率、它与其他品种的共同变动情况，或模型对预测的信心。其主张是：信号排名相同的两个品种，不应承担相同金额的风险。
#
# 在期货中，这种影响比股票更大，原因在于合约本身。黄金合约与天然气合约即使名义敞口相同，承担的风险也截然不同，因为两者波动率相差很大，且走势并不同步。因此，期货等权组合并非中性组合：它的实际风险会被恰好波动率最高的合约主导；无论信号如何，整体表现都可能由 30 个持仓中的两三个决定。
#
# <a id="what-the-alternatives-are-actually-doing"></a>
#
# ### 其他方法实际在做什么
#
# 已声明的方法在估计量多少方面有所不同，这正是比较它们时应关注的维度。按品种自身波动率的倒数调整规模，每个品种只需估计一个数值，不涉及品种之间的关系；它假设品种彼此独立，据此使风险贡献相等，但品种实际上并不独立。尽管如此，这种方法仍较稳健，因为只需少量数据就能较准确地估计单个波动率。利用品种间协方差的方法原则上可以做得更好，因为分散化取决于各序列之间的关系，而不是某一条序列本身。实际使用时，这些方法必须从同一段历史中估计更多参数；短窗口估计的协方差矩阵会被噪声主导，优化器却会把噪声当作信号。因此，复杂方法并不总是更好，这也是要在此处进行比较、而不是预先假定其更优的原因。
#
# <a id="why-the-lookbacks-are-declared-in-configuration"></a>
#
# ### 为什么在配置中声明回看窗口
#
# 每个配置器都要读取一段历史数据并据此估计，而历史长度是一个会实质改变结果的自由参数：短窗口能快速跟踪状态变化，但噪声较大；长窗口较稳定，却可能过时。若按验证 Sharpe 选择窗口长度，就等于用同一条路径拟合配置器并评估它，无法区分性能提升是真是假。回看窗口与风险覆盖参数一样，都来自 `config/setup.yaml`。
#
# <a id="why-equal-weight-is-excluded-here-rather-than-re-run"></a>
#
# ### 为什么此处排除等权，而不是重跑
#
# 等权是基线。参数单元格上方的段落记录了在此阶段重跑等权会发生什么：由于 `stage` 不属于 `backtest_hash`，该行与基线父项哈希相同，导致两者之一被静默丢弃。根据本案例研究重建前的存储记录，有 48 行带有 `stage='signal'`，同时声明 `allocation.method='equal_weight'`，而配置阶段完全没有等权行。读者需要的“配置器与等权”比较应基于基线种群完成，而不是在此重新计算等权。
#
# <a id="these-candidates-stay-eligible"></a>
#
# ### 这些候选项仍有资格入选
#
# 配置结果属于最终候选池，因此若某个配置器确实提高了验证 Sharpe，它可以成为本案例研究最终采用的方案。还需注意一点：除等权外，所有配置器都会随着估计值变化而调整持仓规模，由此产生基线没有的换手。该成本会在 `16_costs` 中核算，因此此处看到的是配置器的毛收益优势。

# %%
"""运行已声明的 CME 期货配置种群。"""

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    create_label_candidate_sets,
    open_study,
    product_universe_table,
    run_official_backtest_requests,
    shortlist_signal_configurations,
    strategy_request_frame,
)
from case_studies.research.population import supersedes_for_run
from case_studies.utils.sweep_config import get_allocators, get_top_n_predictions

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_ROWS = 0
# None 表示使用 `setup.yaml` 中声明的宽度；整数会覆盖该值。此处必须先声明，因为
# papermill 只会绑定参数单元格中已有的名称——若向没有此名称的笔记本传入
# TOP_N_PREDICTIONS，它仍会按已声明宽度扫描并以 0 退出。
TOP_N_PREDICTIONS = None

# 配置种群以其名称为键保持不可变，因此若本次运行的成员发生变化，就必须说明它将退役哪一代。任何上游变更都会改变回测身份和成员：修正标签、变更核算字段，或在注册表重置后重跑；若未说明替代对象，`OfficialPopulation.create` 会拒绝在已有名称下写入不同的成员列表。此处以字面量声明该参数，使按当前提交版本运行笔记本时会重新计算已有记录中的种群。首次创建快照时留空。
ALLOCATION_POPULATION = "cme_futures-allocation-validation-v1"
SUPERSEDES_ALLOCATION_POPULATION: str = ""

# 本笔记本冻结的逐标签候选集也以名称为键保持不可变，理由与上述种群相同：若名称已存在而成员列表发生变化，`CandidateSet.create` 会拒绝写入。此前没有参数传入该函数，因此任何成员变动的运行——扩大扫描范围必然会造成这种变化——都会在拟合完成后的冻结步骤停止，且没有参数可以处理这种情况。
#
# 每个名称都映射到本次运行要退役的版本。`"live"` 会沿用系谱并查询当前版本，因此不会过期；若直接指定最新版本，只有在下次发布之前才有效，因为 `create` 只接受当前版本。该声明会经由 `candidate_set_supersedes` 解析，而不是直接传入；因此，读者从无版本可替代、通常甚至没有 `candidate_sets` 表的干净副本运行时，会发布第一代，而不会遭到拒绝。成员未变的重跑不会读取该参数：候选集哈希由成员及其约定计算，现有名称绑定会返回已有结果。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-allocation-fwd_ret_5d-v1": "live",
    "cme_futures-allocation-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="select-signal-configurations-by-validation-sharpe"></a>
#
# ## 按验证 Sharpe 选择信号配置
#
# 候选短名单采用确定性规则生成：扫描不可变的信号候选集，按 Sharpe 降序排列，并以回测身份作为并列时的决胜项；对每个不同的 `(family, config_name)` 组合，保留一个确切的检查点和策略。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_ROWS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %% [markdown]
# <a id="how-many-baseline-configurations-the-position-sizing-methods-run-on"></a>
#
# ## 持仓规模方法会应用于多少个基线配置
#
# **为什么使用候选短名单，而不是处理每条基线记录。** 配置器只应用于表现最好的配置，而不是全部配置，因为要考察的是配置器，而不是它所作用的底层配置。若把每种配置器应用到每条基线记录上，种群规模会乘以方法数量，回答一个无人提出的问题，同时大幅增加试验次数；下游的 deflated Sharpe 随后就必须除以这些试验。对每个配置保留最强的检查点和信号集中度，就能在原本可能最终采用的策略上评估配置器。
#
# 正式运行从 `setup.yaml` 读取候选短名单大小，这是配置阶段声明的宽度。预览运行不能这样做：它只回测基线阶段的有限切片，因此正式宽度要求的不同配置数可能超过其候选池所含数量，`shortlist_signal_configurations` 会拒绝执行。这是正确行为，因为静默返回更少配置，正是严格检查要防止的悄然缩减。因此，预览运行必须声明自己的宽度，并接受同样严格的检查。
#
# `TOP_N_PREDICTIONS` 可以覆盖两种宽度，以便扫描范围大于已发布的声明。覆盖值也受相同宽度检查：候选池无法填满指定数量时会在此处报错，而不会静默缩减。若要扫描所有配置，应传入 `0`，因为这正是上一行所示 `top_n_predictions.signal` 声明使用的写法。这与传入一个“足够大”的数字不同：当种群实际有 50 个配置时，999 无法区分“本来就只有 50 个”和“种群已缩减至 50 个”，因此仍会被拒绝。

# %%
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = (
        get_top_n_predictions("cme_futures", "allocation")
        if EXECUTION_TIER == "canonical"
        else PREVIEW_MAX_BASELINE_ROWS
    )
shortlist_size = TOP_N_PREDICTIONS
allocators = get_allocators("cme_futures")
if not allocators:
    raise ValueError("the configured allocator population is empty")
if any(allocation.get("method") == "equal_weight" for allocation in allocators):
    raise ValueError(
        "equal_weight is the baseline stage, not an allocator: `stage` is not part of "
        "`backtest_hash`, so an equal-weight reweight hashes identically to its baseline "
        "parent and one of the two rows is lost. Remove it from the configured menu."
    )

request_rows = []
for label in labels:
    for baseline in shortlist_signal_configurations(
        study,
        label=label,
        limit=shortlist_size,
        execution_tier=EXECUTION_TIER,
    ):
        prediction_hash = baseline.registry_record()["prediction_hash"]
        signal = baseline.spec()["strategy"]["signal"]
        for allocation in allocators:
            method = allocation["method"]
            request_rows.append(
                {
                    "request_name": f"{baseline.hash}-{method}",
                    "prediction_hash": prediction_hash,
                    "label": label,
                    "signal": signal,
                    "allocation": allocation,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch17",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "signal", "allocation")

# %% [markdown]
# <a id="execute-and-freeze-allocation-candidates"></a>
#
# ## 执行并冻结配置候选项
#
# 基于矩的配置器在每次决策时只接收此前的价格历史。按品种键索引的类型化决策会保留所选预测、展期审计、到期参考和配置设置。
#
# “每次决策只使用此前的价格历史”是本阶段的因果条件，也正是配置器容易违反的条件：若使用全样本计算协方差或波动率，就会依据市场当时尚未显现的离散程度调整每个持仓规模，使组合看起来均衡，理由却是当时不可得的信息。每次决策都会严格使用此前的历史重新估计。
#
# 结果会作为命名种群冻结；参数单元格中的 `SUPERSEDES_ALLOCATION_POPULATION` 指定重跑要退役的版本。已退役快照仍保留在注册表中，因此引用其 Sharpe 时，仍可追溯到实际用于计算的候选集。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=ALLOCATION_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=ALLOCATION_POPULATION,
        declared=SUPERSEDES_ALLOCATION_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="allocation", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 表示每个成员是由本次运行计算，还是因为相同身份已被记录而直接从注册表读取。若扫描已登记，重跑的所有成员都会标为 `reused`，并在几秒内完成；没有这一列，就无法分辨它是重用了记录，还是重新计算了每一行。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# 接下来的两个执行笔记本会对每个标签，从信号结果与配置结果的并集中选择验证 Sharpe 最高的项目。成本敏感性分析仅供诊断；风险覆盖结果仍有资格参与最终选择。
