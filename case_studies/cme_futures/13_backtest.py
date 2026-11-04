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
# <a id="cme-futures-equal-weight-signal-backtests"></a>
#
# # CME 期货：等权信号回测
#
# 本笔记本会将每个完整的模型配置和检查点都通过同一信号基线回测。在每个每周决策时点，信号按所选预测行对品种排序，并针对各个配置集中度分别持有等权的多头组和空头组。这是 `stage='signal'`；下一阶段的等权不是一种资产配置方法。
#
# 面向读者展示的价格和决策均使用 `product`。共享边界在将 `product` 转换为现有引擎的内部键 `symbol` 之前，会记录近月合约持仓、原始价格到调整后价格的展期映射、累积比率变化、到期参考信息、合约规格、预测溯源以及状态转换策略。

# %% [markdown]
# <a id="what-this-stage-is-for-and-what-it-deliberately-does-not-do"></a>
#
# ## 本阶段的用途，以及它明确不做什么
#
# 模型能准确预测收益，还不等于形成了策略；量化投资中的许多失望都来自两者之间的差距。预测是附在某个品种和日期上的数值。要把它转化为持仓，必须决定持有多少个品种、每个品种持有多少、何时调整，以及调整会产生什么成本；其中每项决定都可能抹去真实优势，或制造虚假的优势。
#
# 本阶段只回答其中第一个问题，并采用最直接的方式作答。每周决策时，按预测收益对品种排序，做多排名前 `k` 的品种、做空排名后 `k` 的品种，而且每条腿上的持仓规模都相同。这里不做优化：没有协方差矩阵、风险目标、持仓限制或成本模型。
#
# 直接简单正是本阶段的目的。这是后续各阶段都要与之比较的**基线**，所以它的表现必须只由预测决定，不受其他因素影响。当投资组合构建阶段报告更高的 Sharpe 时，读者应当能够追问“比什么更高？”而作为对照的数值，不能暗藏任何我们的建模选择。
#
# 由此带来两点后续容易误读的结论：
#
# - **此处的等权不是一种配置方法。** 它意味着没有采用配置方法。下一阶段的配置方法会与此处比较；若其中一种表现得近似等权，那是该阶段的结果，不是重复本阶段。
# - **这些 Sharpe 比率不是本案例研究的结果。** 它们是报告结果时所用的参照值。把其中某个比率报告为策略表现，就等于把对照组当作研究发现。

# %%
"""运行完整的 CME 期货等权验证基线。"""

import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    MODEL_POPULATION_NAMES,
    create_label_candidate_sets,
    load_futures_price_path,
    official_prediction_catalog,
    open_study,
    preview_prediction_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.research.population import supersedes_for_run
from case_studies.utils.sweep_config import get_top_k_values_for

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_PREDICTIONS = 0

# 基线种群以其名称为键保持不可变，因此若本次运行的成员发生变化，就必须说明它将退役哪一代。任何上游变更都可能改变回测身份：修正标签、修改核算字段，或在重置注册表后重跑，都会使同一名称对应不同的成员列表；若未说明替代对象，`OfficialPopulation.create` 会拒绝写入。此处以字面量声明该参数，使按当前提交版本运行笔记本时会重新计算已有记录中的种群。首次创建快照时留空。
BASELINE_POPULATION = "cme_futures-signal-validation-v1"
SUPERSEDES_BASELINE_POPULATION: str = ""

# 本笔记本冻结的逐标签候选集也以名称为键保持不可变，理由与上述种群相同：若名称已存在而成员列表发生变化，`CandidateSet.create` 会拒绝写入。此前没有参数传入该函数，因此任何成员变动的运行——扩大扫描范围必然会造成这种变化——都会在拟合完成后的冻结步骤停止，且没有参数可以处理这种情况。
#
# 每个名称都映射到本次运行要退役的版本。`"live"` 会沿用系谱并查询当前版本，因此不会过期；若直接指定最新版本，只有在下次发布之前才有效，因为 `create` 只接受当前版本。该声明会经由 `candidate_set_supersedes` 解析，而不是直接传入；因此，读者从无版本可替代、通常甚至没有 `candidate_sets` 表的干净副本运行时，会发布第一代，而不会遭到拒绝。成员未变的重跑不会读取该参数：候选集哈希由成员及其约定计算，现有名称绑定会返回已有结果。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-signal-fwd_ret_5d-v1": "live",
    "cme_futures-signal-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="futures-data-used-by-the-strategy"></a>
#
# ## 策略使用的期货数据
#
# 模型预测连续近月合约收益。`raw_close` 是实际交易合约的价格；`adj_close` 是按乘数进行回溯调整、用于计算连续收益的价格。`cum_ratio` 的变化标识展期转换。回测使用调整后的 OHLC 数据，同时将这份审计表和品种到期规则保留在其身份中。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_PREDICTIONS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
price_paths = {label: load_futures_price_path(label) for label in labels}
market_rows = []
for label, path in price_paths.items():
    roll_counts = path.roll_transitions.group_by("product").len().rename({"len": "rolls"})
    market_rows.append(
        path.audit.group_by("product")
        .agg(
            pl.col("timestamp").min().alias("first_session"),
            pl.col("timestamp").max().alias("last_session"),
        )
        .join(roll_counts, on="product", how="left")
        .join(path.expiry_rules, on="product", how="left")
        .with_columns(pl.lit(label).alias("label"), pl.col("rolls").fill_null(0))
    )
market_contract = pl.concat(market_rows).sort("label", "product")

# %% tags=["results"]
market_contract

# %% [markdown]
# <a id="complete-baseline-requests"></a>
#
# ## 完整的基线请求
#
# 源数据行来自六个正式模型种群。每个种群都必须完整，此单元格才能构造请求。注册表排序、行数上限、缓存指标或被捕获的失败都不能移除候选项。
#
# **为什么要强制检查完整性，而不是默认它完整。** 回测扫描即使悄悄跳过某个配置，仍会生成排行榜，而且排行榜看起来依然合理；但它不再能支撑原本要做的比较：如果参与比较的只是碰巧完成的那部分配置，那么从种群中选择验证 Sharpe 最高者便失去了意义。此处的失败方式不是算错一个数，而是基于一个无人能够重建的集合算出看似正确的数。因此，完整性检查在构造请求之前执行，而不是事后执行。
#
# **请求的含义。** 此处每一行代表一个待运行的回测：由哈希标识的预测集、该预测集拟合所对应的标签，以及一份信号规格。`allocation`、`risk` 和 `costs` 字段均为 None，因此这些请求构成基线；后续章节会填写这些字段，并重新运行同一套流程。
#
# **为什么要扫描多个 `top_k` 值，而不是只用一个。** `top_k` 表示每条腿持有多少个品种，这是本阶段唯一会调整的参数。它决定持仓集中度，而集中度会在两方面权衡：较小的 `k` 会把更多权重放在模型最有信心的预测上；较大的 `k` 则会分散到更多品种，降低单个品种特异性波动的影响。哪种取舍更好，取决于信号强度及其排序衰减速度，运行前无法得知。扫描 `get_top_k_values_for` 根据可交易品种范围推导出的取值，可以用数据回答这个问题，而不是随手选一个整数；也能让只在某一种集中度下有效的配置如实显现，而不只呈现它的最佳情况。

# %%
if EXECUTION_TIER == "canonical":
    predictions = official_prediction_catalog(study, MODEL_POPULATION_NAMES)
else:
    predictions = preview_prediction_candidates(study, labels=labels, limit=PREVIEW_MAX_PREDICTIONS)
request_rows = []
for label in labels:
    label_catalog = predictions.filter(pl.col("label") == label)
    n_products = price_paths[label].prices.get_column("product").n_unique()
    for row in label_catalog.iter_rows(named=True):
        for top_k in get_top_k_values_for("cme_futures", label, n_products):
            request_rows.append(
                {
                    "request_name": f"{row['prediction_hash']}-equal-weight-k{top_k}",
                    "prediction_hash": row["prediction_hash"],
                    "label": label,
                    "signal": {"method": "equal_weight_top_k", "top_k": top_k},
                    "allocation": None,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch16",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "signal")

# %% [markdown]
# <a id="execute-and-freeze-the-comparable-sets"></a>
#
# ## 执行并冻结可比集合
#
# 目标权重是规范类型的决策，具有唯一的 `product,timestamp` 键，并严格匹配预测的适用范围。回测引擎运行前会先保存预期回测身份的快照。逐标签验证候选集必须等所有成员完成后才能创建。
#
# <a id="a-population-is-named-and-a-name-means-one-thing"></a>
#
# ### 一个种群有一个名称，而一个名称只代表一组内容
#
# 此次扫描的结果会作为**正式种群**写入注册表：这是一个命名并冻结的列表，精确记录哪些回测属于该项比较。下游笔记本按名称从种群中选择，因此同一名称必须始终代表同一组内容；否则，上个月和今天作出的选择看起来在回答同一个问题，实际回答的却不同。
#
# 因此，若名称已存在，注册表会拒绝在该名称下写入不同的成员列表。重跑时也必须说明它会退役哪个版本。任何改变回测身份的事项都会改变成员：修正标签、变更核算字段，或在注册表重置后重跑。参数单元格中的 `SUPERSEDES_BASELINE_POPULATION` 用于声明这一点；它标明本次运行要替代的版本，而不会删除该版本。已退役的快照仍保留在注册表中，因此引用其计算结果时，仍可追溯到实际使用的种群。
#
# 预览运行完全不会发布种群。它会随工作区一起丢弃，没有可延续的系谱；若拿预览结果声明替代关系，就会让某个正式版本被无人保留的内容取代。
#
# <a id="what-happens-at-a-fold-boundary-and-what-it-costs-to-read"></a>
#
# ### 折边界处会发生什么，以及解读时需要注意什么
#
# 五个验证折是日历时间上连续的区间，本回测将它们作为一系列每周决策连续运行，而不是分成五次独立模拟。跨越折边界时，持仓会**延续**，不会清仓。声明的策略是 `StateTransitionPolicy(fold_boundary="continue")`。
#
# 原因有两个，第二个更难处理。分隔各折的四个日期并没有发生市场事件——它们只是本案例研究为评估而划分样本的索引——因此在那里清仓会造成样本切分方式带来的假象。而且这里也无法执行清算：交易计划在周五收盘时作出决策、在周一开盘时成交，因此没有对应的权重行可供引擎将重置操作对齐；引擎也不会把重置向后挪，而是选择让旧状态跨越边界延续，以免在敞口没有变化时仍收取一轮往返交易成本。
#
# **因此，本流程中的逐折指标并不是从空仓开始计算的。** 每一折最多会从前一折继承一周的敞口。这是约 260 个每周决策中的 4 个，约占 1.5%；因此，不应将此处或下游的逐折 Sharpe 当作一段独立业绩记录来解读。另一种做法是同一根 bar 上执行，以获得空仓起步的结果；这会让期货回测失去可信度，而且不值得为了 4 个决策采用。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=BASELINE_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=BASELINE_POPULATION,
        declared=SUPERSEDES_BASELINE_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
# 候选集同样只能用于正式运行——`CandidateSet.create` 会拒绝预览成员（research/comparison.py:50-51）——因此预览运行不会修改筛选流程中的命名集合，下游笔记本会直接读取其回测目录。
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="signal", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 表示每个成员是由本次运行计算，还是因为相同身份已被记录而直接从注册表读取。若扫描已登记，重跑的所有成员都会标为 `reused`，并在几秒内完成；没有这一列，就无法分辨它是重用了记录，还是重新计算了每一行。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# `14_portfolio_management` 按验证回测 Sharpe 对每个不可变的逐标签集合排序。
# `19_strategy_analysis` 解读经过验证的策略结果。
