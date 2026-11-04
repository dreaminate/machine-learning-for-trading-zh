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
# <a id="sp-500-options-portfolio-construction"></a>
#
# # 标普 500 期权：投资组合构建
#
# `12_backtest` 对卖出的跨式组合采用等权配置：每个决策日持有的每只股票占用相同资金。这是刻意设置的基准——模型只决定交易*哪些*股票，不决定每只股票投入*多少*资金。本 notebook 保持股票集合不变，仅改变加权规则，因此结果差异只来自配置器，不受其他因素影响。
#
# 加权规则分为两类。一类读取预测值，给得分较高的股票投入更多资金；其他规则忽略预测值，读取标的收益的协方差，据此调整头寸，使每项对组合贡献相当的风险，而非相当的资金。两类方法在实践中都很常见，且失效方式各不相同，因此值得并列运行比较。
#
# 这些结果会扩展 `18_strategy_analysis` 用于选择的不可变候选集合。
#
# **学习目标**
#
# - 将已完成的回测冻结为一个命名候选集合，此后成员不得改变；选择规则依据该集合读取，而非直接读取注册表。
# - 向下一阶段推进固定数量的不同模型配置，按配置计数而非按回测行计数，以免同一模型占满候选名单。
# - 在整个候选名单中只改变一个策略字段、保持其他字段不变，从而形成配对比较。
#
# **书中参考**：第 17 章
#
# **前置条件**：`12_backtest` 发布的完整基线总体。

# %%
"""执行已声明的标普 500 期权配置总体。"""

import plotly.express as px
import polars as pl

from case_studies.research import (
    CandidateSet,
    OfficialPopulation,
    Result,
    candidate_set_supersedes,
    supersedes_for_run,
)
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    open_study,
    paired_sharpe_on_common_support,
    preview_baseline_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_n_predictions,
    top_n_cap,
)
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
BASELINE_CANDIDATES = "sp500-options-baseline-candidates-v1"
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"
ALLOCATION_POPULATION = "sp500-options-allocation-validation-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_CONFIGS = 0
PREVIEW_ALLOCATORS: tuple[str, ...] = ("score_weighted",)
# 每个命名集合将取代的那一代。集合和总体在其名称下均不可变，因此成员发生变化的重跑必须说明要替代哪个版本；拒绝写入时会指出当前哈希，且只有注册表从未使用过的名称才应留空。每个此类值在其授权的运行成功后都会过时，因为该运行会成为下一次必须指明的新一代。
SUPERSEDES_BASELINE_CANDIDATES: str = ""
SUPERSEDES_ALLOCATION_POPULATION: str = ""
SUPERSEDES_STRATEGY_CANDIDATES: str = ""
# None 表示使用 `setup.yaml` 声明的数量；整数会覆盖该数量。此处先声明该参数，因为 papermill 只会绑定参数单元格中已有的名称；若向不含该变量的 notebook 传入 TOP_N_PREDICTIONS，它会扫描声明的完整数量并以状态码 0 退出。
TOP_N_PREDICTIONS = None

# %% [markdown]
# <a id="freeze-what-is-being-selected-from"></a>
#
# ## 冻结选择所依据的集合
#
# 候选集合是选择操作获准考察的结果列表，会在选择前写明并计算哈希。只有固定规则所作用的集合后，选择规则才有确定答案：若注册表后来新增一行，再应用同一规则会得到不同结果，而结果本身不会记录它由哪个集合产生。
#
# 预览运行按标签选取基线，但不会冻结候选集合，因为基于缩减结果构建的候选集合会授权一项缩减运行无法支持的选择。它按标签而非哈希选择，以便能预先写下声明：回测哈希属于生成它的运行，因此通过哈希指定的预览只能从刚刚生成该哈希的机器上启动。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
baseline_candidates: CandidateSet | None
if EXECUTION_TIER == "canonical" and (PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS):
    raise ValueError("canonical execution cannot declare preview reductions")
if EXECUTION_TIER == "canonical":
    baseline_population = OfficialPopulation.one(study, name=BASELINE_POPULATION)
    baseline_hashes = baseline_population.require_complete()
    baseline_table = study.backtests.table().filter(pl.col("backtest_hash").is_in(baseline_hashes))
    if baseline_table.height != len(baseline_hashes):
        raise RuntimeError("the baseline backtest catalog is incomplete")
    baseline_candidates = study.backtests.freeze(
        baseline_table,
        name=BASELINE_CANDIDATES,
        supersedes=candidate_set_supersedes(
            study,
            name=BASELINE_CANDIDATES,
            declared=SUPERSEDES_BASELINE_CANDIDATES or None,
        ),
    )
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_CONFIGS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    baseline_table = preview_baseline_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_BASELINE_CONFIGS
    )
    baseline_candidates = None
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if baseline_table.get_column("sharpe").null_count():
    raise RuntimeError("a baseline candidate carries no Sharpe ratio")

# %% [markdown]
# <a id="which-baselines-advance"></a>
#
# ## 哪些基线进入下一阶段
#
# 候选名单按验证回测 Sharpe 排序；若完全并列，则按回测身份打破平局，避免排序依赖注册表中的行顺序。该规则有两项值得明确说明的属性，因为二者都容易处理错误：
#
# **计数单位是模型配置，而非回测行。** 每个配置在此会产生多次回测——每个已保存检查点和每种集中度各一次——这些行彼此近似重复。因此，每个配置只贡献一行，即 Sharpe 最高的一行；数量上限按不同配置计数，从而让候选名单中能保留多个模型家族。
#
# **Sharpe 是唯一筛选标准。** 上游计算的信息系数度量预测与结果之间的秩相关，仅用于诊断，在此不参与选择；策略是依据扣除成本后的实际收益选择的。

# %%
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY, "allocation")
top_n_configs = TOP_N_PREDICTIONS
# 数量为 0 表示选择所有配置，这是本 setup.yaml 中 `top_n_predictions.signal` 的写法。若将其理解为行数并传给 `.head(0)`，就会选中零行，下方计数检查也会将 0 与 `min(0, available)` 比较——扫描结果不会登记任何配置，却仍以状态码 0 退出。
config_cap = top_n_cap(top_n_configs)
checkpoints_per_config = get_checkpoints_per_config(CASE_STUDY)
ranked = baseline_table.sort("sharpe", "backtest_hash", descending=[True, False])
shortlist = ranked.group_by("family", "config_name", maintain_order=True).head(
    checkpoints_per_config
)
if config_cap is not None:
    shortlist = shortlist.head(config_cap * checkpoints_per_config)
if baseline_candidates is not None:
    best = baseline_candidates.best_validation_sharpe()
    if shortlist.item(0, "backtest_hash") != best.hash:
        raise RuntimeError("the displayed shortlist disagrees with the candidate-set ranking rule")
available_configs = ranked.select("family", "config_name").n_unique()
expected_configs = available_configs if config_cap is None else min(config_cap, available_configs)
if shortlist.select("family", "config_name").n_unique() != expected_configs:
    raise RuntimeError("the allocation shortlist does not hold the declared configuration count")

# %% tags=["results"]
shortlist.select(
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "signal_method",
    "sharpe",
    "backtest_hash",
)

# %% [markdown]
# <a id="the-weighting-rules"></a>
#
# ## 加权规则
#
# 每个配置器都将选中的股票转换为权重；参数取自 `config/setup.yaml`，因此本 notebook 展示比较过程，而非自行选择参数：
#
# - **score_weighted** 按预测收益的比例分配资金，因此模型排序既决定成员，也决定头寸规模。它会将风险集中在模型最有把握的标的上：若预测分数有信息量，这是所希望的；若没有，损害也会最大。
# - **inverse_vol** 按标的近期收益波动率的倒数设定各头寸规模，因此平稳标的配置的资金多于波动较大的标的。
# - **risk_parity** 更进一步，使用标的之间的协方差（而非仅使用各自波动率）求解风险贡献相等的权重。
# - **hrp** 根据标的收益的共同变动进行聚类，并沿生成的树分配权重，从而避免对短样本估计出的协方差矩阵求逆。
# - **mvo_ledoit_wolf** 是均值—方差优化方法，将协方差矩阵向结构化目标收缩；这种收缩使短窗口估计仍可使用。
# - **conformal_weighted** 根据共形预测区间的宽度设定各头寸规模，使资金配置取决于模型预测的精确度，而非过去收益的任何矩。它是此处唯一读取模型自身不确定性的规则，也是唯一使用比基线更短历史区间进行交易的规则：若入场日期早于第一个校准窗口，就没有仅基于先验的区间可用于设定头寸规模，因此会剔除这些批次，而非悄悄改为等权配置。
#
# 波动率和协方差窗口长度完全相同，并在案例研究层面统一设置，因此没有配置器会因使用更多历史数据而占优。菜单中不含等权方案，因为它是这些配置器所比较的基线。

# %%
allocators = get_allocators(CASE_STUDY)
if any(allocation["method"] == "equal_weight" for allocation in allocators):
    raise ValueError(
        "the allocator menu lists equal_weight, which is the signal stage's own weighting; "
        "the comparison would enter the baseline against itself"
    )
if EXECUTION_TIER == "preview":
    allocators = [row for row in allocators if row["method"] in PREVIEW_ALLOCATORS]
if not allocators:
    raise ValueError("allocation request set is empty")
print(f"{len(allocators)} allocators: {sorted(row['method'] for row in allocators)}")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 回测请求
#
# 每个入围基线与配置器的组合对应一个请求。每个请求都原样复制其基线信号——包括相同的预测集、相同的集中度和相同的流动性股票池——并添加配置模块。请求与其基线之间唯一不同的字段是加权规则，因此后续比较构成配对比较。

# %%
request_rows = []
for row in shortlist.iter_rows(named=True):
    baseline = Result.open(
        study,
        row["backtest_hash"],
        include_preview=EXECUTION_TIER == "preview",
    )
    signal = baseline.spec()["strategy"]["signal"]
    for allocation in allocators:
        request_rows.append(
            {
                "request_name": f"{baseline.hash}-{allocation['method']}",
                "prediction_hash": row["prediction_hash"],
                "label": row["label"],
                "baseline_hash": baseline.hash,
                "allocation_method": allocation["method"],
                "signal": signal,
                "allocation": allocation,
                "risk": None,
                "costs": None,
                "chapter": "ch17",
            }
        )
requests = strategy_request_frame(request_rows)
print(f"{requests.height} requests: {shortlist.height} baselines x {len(allocators)} allocators")

# %% [markdown]
# <a id="execute-and-extend-the-candidate-set"></a>
#
# ## 执行并扩展候选集合
#
# 每个请求都会重新发布自己的决策制品，因为配置器改变了合约的持仓权重，也就改变了实际交易内容。引擎会在发布结果前验证配对期权的完整生命周期——每份选中合约最终要么现金结算，要么被平仓买回——并验证保留的对冲头寸和成本核算。
#
# 已完成的结果会追加到冻结的基线集合，生成第二个命名集合，其中包含选择时可考察的全部结果。扩展会创建新集合，而非修改旧集合，因此早先的集合保持写入时的原样。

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
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("allocation execution did not publish every declared request")
strategy_candidates = (
    baseline_candidates.extend(
        STRATEGY_CANDIDATES,
        execution.results,
        supersedes=candidate_set_supersedes(
            study,
            name=STRATEGY_CANDIDATES,
            declared=SUPERSEDES_STRATEGY_CANDIDATES or None,
        ),
    )
    if baseline_candidates is not None
    else None
)

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 本次运行的结果
#
# 图中将每项资金配置结果与其所依据的等权基线配对。点位于对角线上方，表示配置器在此数据上优于对应基线；同一种颜色内的垂直离散程度表示结果在多大程度上取决于交给配置器的模型。二者都不构成选择依据——选择还需要查看各估计值周围的区间，由 `18_strategy_analysis` 报告。
#
# 一对结果的两个 Sharpe 比率都会基于两者共同覆盖的日期重新计算，而非直接读取注册表中各自按完整序列计算的数值。`conformal_weighted` 使用的历史较短，因此其注册数值与基线基于不同的市场时期；两者差异会同时反映时期和配置器的影响。汇总表会报告每行最短的共同支持日期数，并与同一配对中基线的覆盖长度对照，从而显示该行中样本最少的比较基于多少历史记录。

# %%
pairs = (
    catalog.select("request_name", "backtest_hash")
    .join(
        requests.select("request_name", "baseline_hash", "allocation_method"),
        on="request_name",
        how="inner",
    )
    .join(
        baseline_table.select(pl.col("backtest_hash").alias("baseline_hash"), "family"),
        on="baseline_hash",
        how="inner",
    )
)
if pairs.height != catalog.height:
    raise RuntimeError("an allocation result did not pair with its baseline")
# 配对双方都会在共同日期上重新计算。若入场日期没有可用的先验校准窗口，`conformal_weighted` 就没有对应权重，因此会比其基线开始交易得更晚，登记的 Sharpe 也覆盖不同的市场时期。
allocation_sharpe = pairs.join(
    paired_sharpe_on_common_support(study, pairs, include_preview=EXECUTION_TIER == "preview"),
    on=["backtest_hash", "baseline_hash"],
    how="inner",
)
if allocation_sharpe.height != pairs.height:
    raise RuntimeError("a pair did not resolve a Sharpe on common support")

# %% tags=["results"]
allocation_summary = (
    allocation_sharpe.group_by("allocation_method")
    .agg(
        backtests=pl.len(),
        sharpe_median=pl.col("allocation_sharpe").median(),
        improved_on_baseline=(pl.col("allocation_sharpe") > pl.col("baseline_sharpe")).sum(),
        # 两个数值都来自同一配对：同一组内的基线长度可能不同，因此若将某配对的最小重叠期与另一配对的最长基线组合起来，就不再描述表中的任何一组比较。
        shortest_common_support=pl.col("n_periods").min(),
        its_baseline_sessions=pl.col("baseline_periods").sort_by("n_periods").first(),
    )
    .sort("allocation_method")
)
allocation_summary

# %%
pairing = px.scatter(
    allocation_sharpe,
    x="baseline_sharpe",
    y="allocation_sharpe",
    color="allocation_method",
    symbol="family",
    hover_data=["baseline_hash", "backtest_hash"],
)
_axis_lo = min(
    allocation_sharpe.get_column("baseline_sharpe").min(),
    allocation_sharpe.get_column("allocation_sharpe").min(),
)
_axis_hi = max(
    allocation_sharpe.get_column("baseline_sharpe").max(),
    allocation_sharpe.get_column("allocation_sharpe").max(),
)
pairing.add_shape(
    type="line",
    x0=_axis_lo,
    y0=_axis_lo,
    x1=_axis_hi,
    y1=_axis_hi,
    line=dict(color=COLORS["neutral"], width=1, dash="dash"),
)
pairing.update_layout(
    title="Allocated Sharpe against the equal-weight baseline it replaces",
    height=560,
    width=1000,
    margin=dict(t=70),
    legend_title_text="allocator",
)
pairing.update_xaxes(title_text="Equal-weight baseline Sharpe")
pairing.update_yaxes(title_text="Allocated Sharpe")
show_plotly_with_alt(
    pairing,
    "Scatter plot of each allocation backtest's validation Sharpe against the equal-weight "
    "baseline it was built from, coloured by allocator, with the diagonal marking no change.",
)

# %% tags=["results"]
pl.DataFrame(
    {
        "candidate_set": [BASELINE_CANDIDATES, STRATEGY_CANDIDATES],
        "member_count": [
            len(baseline_candidates.members) if baseline_candidates else 0,
            len(strategy_candidates.members) if strategy_candidates else 0,
        ],
        "set_hash": [
            baseline_candidates.hash if baseline_candidates else "",
            strategy_candidates.hash if strategy_candidates else "",
        ],
    }
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 只有针对已记录的候选集合进行选择，结果才可复现。排序前先冻结集合，才能让“Sharpe 最高”成为其他人可核验的结论。
# - 按配置计数而非按行计数，才能使候选名单保持多样；否则同一个模型的检查点扫描可能会挤掉其他所有模型家族，却并未违反任何规则。
# - 固定信号、只改变加权规则，才能将差异归因于配置器。若比较时同时改变集中度或股票池，就会将三种影响混在一起。
#
# **已知限制**：基于协方差的配置器读取的是标的股票收益历史，而非跨式组合收益，因此能较好地调整对冲敞口，却只能间接调整期权敞口。此处每个数值都是验证期的点估计，没有附带区间；候选名单也继承了基线阶段带来的任何选择噪声。
