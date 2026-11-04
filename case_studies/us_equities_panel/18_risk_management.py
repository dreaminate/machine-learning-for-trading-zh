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
# <a id="us-equities-panel-rules-that-close-a-position-early"></a>
#
# # 美股面板：提前平仓的规则
#
# 前两个笔记本决定持有哪些股票，以及各自配置多少。无论期间表现如何，两者都会让每个持仓从一次再平衡日持有到下一次再平衡日。**风险覆盖规则**可以提前平仓。
#
# 这里声明了三类规则，它们关注的对象不同：
#
# - **止损**会平掉从开仓价起亏损超过固定比例的持仓。它关注的是相对入场价的亏损。
# - **跟踪止损**会平掉从自身最高水平回落超过固定比例的持仓。它关注的是回吐幅度，因此，持仓即使先上涨再反转、仍高于入场价，也会被平掉。
# - **时间退出**会在固定数量的 bar 之后平仓，无论持仓表现如何。它完全不看价格，因此可作为对照：它单独检验持有期本身是否是问题，而不涉及任何阈值。
#
# **覆盖规则只会移除持仓。**它不能建立策略原本没有持有的仓位，因此只能提前截断亏损或提前截断盈利；扫描衡量的正是这两种情况哪一种更多。三类规则共声明了14项控制，每一类都从声明的最严格阈值扫描到最宽松阈值，因此扫描说明效果如何随阈值变化，而不是某个选定阈值是否有帮助。
#
# **首先要检查覆盖规则是否实际改变了任何结果。**从未触发的控制会逐位返回与未加保护的组合完全相同的结果；声明时采用一种形式、引擎读取时却采用另一种形式的控制也会如此。单个结果无法区分这两种情况：两者都会产生一行与其所作用的组合完全相同的数据。若14条不同规则，从声明中最严格的止损到最长的时间退出，都没有对同一个组合采取行动，并且结果精确到最后一位仍完全一致，那么这属于第二种情况，而不是第一种；页面上却会把它呈现成一项关于风险控制的发现。
#
# 因此，结果部分会将每条覆盖规则与其所作用的策略进行比较，而不是只报告其表现。**结果有差异，说明控制规则发挥了作用；统计指标相同，则完全不能说明它是否触发**——止损可能平掉一个本来会在下一次再平衡时平掉的持仓，从而让两个数值保持不变。如果*所有*声明的设置结果都相同，就应确认控制规则是否传到了引擎，而不能直接下结论。
#
# **学习目标。**完成本笔记本后，你将能够：
#
# - 说明三类覆盖规则分别关注什么，并指出哪一类是对照及其原因。
# - 说明覆盖规则为何只能移除持仓，以及这会如何影响其改变收益分布的方式。
# - 说明结果在两项汇总统计上与未加保护的基线相同，能够和不能说明控制规则是否触发，以及什么证据可以判定这一点。
# - 说明阈值扫描为何比只选一个阈值提供更多信息。
#
# **本书参考**：第19章第19.3至19.6节。
#
# **前置内容**：[`16_backtest`](16_backtest.ipynb)和
# [`17_portfolio_management`](17_portfolio_management.ipynb)已冻结本笔记本所使用的基线集和资产配置集。
#
# **写入内容**：在`run_log/registry.db`中，为每个固定配置和已声明的控制规则各运行一次验证集回测；按标签冻结为一个命名的风险覆盖集合，并将三个阶段的并集作为总体验证选择所依据的集合。
# [`19_costs`](19_costs.ipynb)随后会计算所选策略的交易成本。

# %%
"""生成风险覆盖规则，并冻结美股官方验证集。"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.research import (
    CandidateSet,
    OfficialPopulation,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    run_backtests,
)
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
ALLOCATION_SET_NAMES = [
    "us-equities-fwd-ret-1d-allocation-v1",
]
VALIDATION_SET_NAME_TEMPLATE = "us-equities-{label}-validation-strategies-v1"
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 空值表示本次运行写入案例研究自己的存储，这是规范生产执行所需的行为。其他任何值都会将本次运行的写入重定向到指定位置，无论执行层级如何；这样可以在完整规模下进行预演并与已发布结果比较，同时不会损坏后者。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_SOURCE_ROWS = 0
PREVIEW_MAX_RISK_CONTROLS = 0
# 每个标签的覆盖规则网格所基于的上游策略数量。`None`会读取
# `backtest.sweep.top_n_predictions.risk_overlay`，本案例研究将其设为1。直到2026-09-20，该声明始终被无条件读取，却没有绑定任何参数，因此启动器无法调整该数量，只有修改私有配置副本才能生效；另外四个确实绑定该参数的笔记本正是为避免这种情况而设计的。
TOP_N_COMBOS = None
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="2-the-strategies-an-overlay-may-be-laid-on"></a>
#
# ## 2. 覆盖规则可以施加在哪些策略上
#
# 已打开基线集和资产配置集，并检查其完整性。两个阶段都符合条件：覆盖规则规定何时平仓，无论持仓是等权配置还是由分配器确定权重，都可以应用该规则。

# %%
declared_set_names = [*BASELINE_SET_NAMES, *ALLOCATION_SET_NAMES]
# 两种执行层级都通过`open_study`解析研究对象。它原位读取标签和特征，只重定向写入，因此预览运行与规范运行会对相同输入评分，同时不会覆盖规范运行的数据。
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_SOURCE_ROWS or PREVIEW_MAX_RISK_CONTROLS or MAX_SYMBOLS:
        raise ValueError("Canonical execution cannot declare preview reductions")
    if not declared_set_names or len(declared_set_names) != len(set(declared_set_names)):
        raise ValueError("Canonical execution requires unique named strategy sets")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override) if workspace_override else None,
    )
elif EXECUTION_TIER == "preview":
    if (
        not PREVIEW_LABELS
        or PREVIEW_MAX_SOURCE_ROWS < 1
        or PREVIEW_MAX_RISK_CONTROLS < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, risk, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="3-which-rows-can-carry-an-overlay"></a>
#
# ## 3. 哪些行可以应用覆盖规则
#
# 行必须已完成、属于验证集划分、由本次运行的执行层级生成，并且Sharpe值有限。任何一项不满足的行都会被拒绝，而不是丢弃。

# %%
backtest_catalog = study.backtests.table(include_preview=True)
if EXECUTION_TIER == "canonical":
    declared_sets = tuple(CandidateSet.one(study, name=name) for name in declared_set_names)
    if any(result_set.member_kind != "backtest" for result_set in declared_sets):
        raise ValueError("Every declared input set must contain backtests")
    source_members = tuple(member for result_set in declared_sets for member in result_set.members)
    if len(source_members) != len(set(source_members)):
        raise ValueError("Declared baseline and allocation sets overlap")
    eligible = backtest_catalog.filter(pl.col("backtest_hash").is_in(source_members))
    if eligible.height != len(source_members):
        raise ValueError("The backtest catalog does not contain every declared strategy member")
else:
    eligible = (
        backtest_catalog.filter(
            (pl.col("execution_tier") == "preview")
            & pl.col("stage").is_in(["signal", "allocation"])
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_SOURCE_ROWS)
    )

ineligible = eligible.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("stage").is_in(["signal", "allocation"])
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if eligible.is_empty() or not ineligible.is_empty():
    raise ValueError("Risk overlays require complete finite selection-eligible validation rows")

# %% [markdown]
# <a id="4-fixing-the-strategy-the-overlays-are-applied-to"></a>
#
# ## 4. 固定应用覆盖规则的策略
#
# 每个标签选择一个配置，依据是前两个阶段的验证集Sharpe。随后固定所有用于识别策略的因素——模型、检查点、信号和仓位配置——因此下方各行之间的唯一区别就是所施加的覆盖规则。
#
# **同时在多个策略上扫描覆盖规则会混淆两者的影响。**如果表格中的策略和控制规则都在变化，就无法判断差异来自规则，还是来自规则所作用的组合。
#
#
# **价格按标签和预热期缓存，而不是每个标签只缓存一次。**策略标识会把传入的价格数据框纳入摘要；每条覆盖规则下的配置器在作出判断前所需的历史数据长度也不同——只读取预测结果的配置器不需要额外历史，逐股票配置器需要一个波动率窗口，估计协方差矩阵的配置器则需要更长的回看期。因此，每个成员都必须接收其预热期所要求的数据框；缓存键确保这一点，同时让每个不同的数据框只加载一次。

# %% tags=["results"]
_price_cache: dict[tuple[str, int], object] = {}


def prices_for(label, warmup_periods):
    key = (str(label), int(warmup_periods))
    if key not in _price_cache:
        _price_cache[key] = load_backtest_prices_for(
            CASE_STUDY_ID,
            label,
            split="validation",
            max_symbols=MAX_SYMBOLS,
            warmup_periods=int(warmup_periods),
        )
    return _price_cache[key]


top_n = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
)
if top_n < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
selected_parts = []
for label in eligible.get_column("label").unique().sort().to_list():
    selected_parts.append(
        eligible.filter(pl.col("label") == label)
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(top_n)
    )
selected_sources = pl.concat(selected_parts).sort("label", "backtest_hash")
if selected_sources.is_empty():
    raise RuntimeError("No risk-overlay source configuration was selected")

selected_sources.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "stage",
    "prediction_hash",
    "backtest_hash",
    "sharpe",
)

# %% [markdown]
# <a id="5-the-controls-and-the-check-that-they-bound"></a>
#
# ## 5. 控制规则及其边界检查
#
# 三类规则共声明了14项控制，每项都计划针对固定策略运行一次回测。
#
# **覆盖规则是否改变了结果，会在执行后、报告结果的部分进行检查**：每条规则都与其所作用的策略比较交易次数和Sharpe。出现差异说明控制规则发挥了作用。数值相同只能说明这两项统计没有变化，其他结果仍无法确定。
#
# `SUPERSEDES_POPULATION`和`SUPERSEDES_SETS`标明本次运行要替代的版本。总体和候选集都是不可变的，因此重跑时如果纳入了不同成员，就必须说明要替代哪个快照，否则注册表会拒绝写入。两者默认都为空，适用于首次运行和读者的干净克隆；`population_supersedes`和`candidate_set_supersedes`会在注册表拒绝已声明的哈希时将其留空。

# %%
risk_requests = []
for control in get_position_risk_controls(CASE_STUDY_ID):
    if control["type"] == "time_exit":
        rule = {"type": control["type"], "bars": control["bars"]}
    else:
        rule = {"type": control["type"], "threshold": control["threshold"]}
    risk_requests.append(
        {
            "name": control["name"],
            "spec": {"name": control["name"], "position_rules": [rule]},
        }
    )
for control in get_portfolio_risk_controls(CASE_STUDY_ID):
    risk_requests.append(
        {
            "name": control["name"],
            "spec": {
                "name": control["name"],
                "portfolio_limits": [{"type": control["type"], "threshold": control["threshold"]}],
            },
        }
    )
if EXECUTION_TIER == "preview":
    risk_requests = risk_requests[:PREVIEW_MAX_RISK_CONTROLS]
if not risk_requests or len({request["name"] for request in risk_requests}) != len(risk_requests):
    raise ValueError("Risk controls must be non-empty and uniquely named")

prediction_catalog = study.predictions.table(include_preview=True)
planned_requests = []
plan_rows = []


# %%
def risk_member_records(
    label, source_row, selection, signal, allocation, risk_request, expected_hash
):
    request = {
        "label": label,
        "selection": selection,
        "signal": signal,
        "allocation": allocation,
        "risk": risk_request["spec"],
        "risk_name": risk_request["name"],
        "prediction_hash": source_row["prediction_hash"],
        "source_backtest_hash": source_row["backtest_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "source_stage": source_row["stage"],
        "source_backtest_hash": source_row["backtest_hash"],
        "risk": risk_request["name"],
        "prediction_hash": source_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
def plan_risk_member(label, prices, risk_request, source_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == source_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A risk source must resolve one prediction catalog row")
    source_spec = json.loads(source_row["spec_json"])
    signal = dict(source_spec["strategy"]["signal"])
    allocation = source_spec["strategy"].get("allocation")
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        risk=risk_request["spec"],
        prices=prices,
        chapter="ch19",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One risk request must plan one backtest")
    return risk_member_records(
        label,
        source_row,
        selected_prediction,
        signal,
        allocation,
        risk_request,
        plan.expected_hashes[0],
    )


# %%
for label in selected_sources.get_column("label").unique().sort().to_list():
    for source_row in selected_sources.filter(pl.col("label") == label).iter_rows(named=True):
        for risk_request in risk_requests:
            prices = prices_for(
                label,
                # 来源策略的资产配置项保存在其spec_json中，而不是目录列中，因此`source_row.get("allocation")`始终为None；这会让每个资产配置阶段的来源都被静默地按0根bar进行预热。
                strategy_warmup_periods(json.loads(source_row["spec_json"])),
            )
            request, row = plan_risk_member(label, prices, risk_request, source_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "risk", "source_backtest_hash", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The risk plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-risk-overlay-v1"
    official_population = OfficialPopulation.create(
        study,
        name=population_name,
        supersedes=population_supersedes(
            study, name=population_name, declared=SUPERSEDES_POPULATION
        ),
        member_kind="backtest",
        members=tuple(planned_population.get_column("backtest_hash")),
    )

planned_population

# %% [markdown]
# <a id="6-running-them"></a>
#
# ## 6. 运行控制规则
#
# 每项控制独立运行，因此某项失败只会影响该项，其余项仍可使用。

# %%
execution_rows = []
failure_rows = []


def execute_risk_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        risk=request["risk"],
        prices=prices,
        chapter="ch19",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Risk execution changed its planned identity")
    return {
        "label": request["label"],
        "source_backtest_hash": request["source_backtest_hash"],
        "risk": request["risk_name"],
        "backtest_hash": execution.results[0].hash,
        "status": execution.diagnostics[0]["status"],
    }


# %% tags=["results"]
for label in selected_sources.get_column("label").unique().sort().to_list():
    for request in (item for item in planned_requests if item["label"] == label):
        try:
            prices = prices_for(
                label,
                strategy_warmup_periods({"strategy": {"allocation": request["allocation"]}}),
            )
            execution_rows.append(execute_risk_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "source_backtest_hash": request["source_backtest_hash"],
                    "risk": request["risk_name"],
                    "backtest_hash": request["expected_hash"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

# %% tags=["results"]
execution_diagnostics = pl.DataFrame(
    execution_rows,
    schema={
        "label": pl.String,
        "source_backtest_hash": pl.String,
        "risk": pl.String,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "source_backtest_hash": pl.String,
        "risk": pl.String,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Risk population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="7-naming-the-overlay-sets-and-the-population-selection-is-made-over"></a>
#
# ## 7. 为覆盖集合命名，并确定总体选择范围
#
# 每个标签冻结一个风险覆盖集合，并将基准、资产配置和风险覆盖三个阶段合并，作为总体验证选择的候选范围。
#
# **关键在于取并集。**策略可能来自这三个阶段中的任何一个，因此只对最后一个阶段排序，会排除表现优于所有已覆盖策略的未覆盖组合。[`19_costs`](19_costs.ipynb)基于相同的阶段序列构建候选池，原因也相同。
#
# **冻结操作也会检查可比性。**没有声明任何可比项，因此`CandidateSet.create`要求成员之间的每个协议字段都完全相同：如果两行是在不同折上计算Sharpe，它们就不是对同一对象的两种排名，因此不能一起冻结。

# %%
post_sweep_catalog = study.backtests.table(include_preview=True)
completed_risk = post_sweep_catalog.filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed_risk.height != planned_population.height
    or completed_risk.filter(~pl.col("complete")).height
    or completed_risk.filter(pl.col("stage") != "risk_overlay").height
    or completed_risk.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed_risk.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The risk catalog is incomplete or mis-staged")

# 本次扫描刚发布的行带有两个信号行或配置行没有的规格字段：`strategy.risk.name`和`strategy.risk.position_rules`；`study.backtests.table()`会根据注册表中存在的规格推导列。因此，扫描前读取的`backtest_catalog`比上面的读取结果少两列；只要风险阶段开始时为空——也就是每次首次运行时——将两种数据框拼接就会触发ShapeError。从本次读取结果重新筛出符合选择条件的行，可以从结构上保证拼接两侧的模式一致。使用`how="diagonal"`拼接也能通过，因为它会用空值填充这两列；但以后模式因重要原因再次分化时，这种写法仍会悄无声息地通过。
eligible_post_sweep = post_sweep_catalog.filter(
    pl.col("backtest_hash").is_in(eligible.get_column("backtest_hash"))
)
if eligible_post_sweep.height != eligible.height:
    raise RuntimeError("The post-sweep catalog lost a declared strategy member")

# %% [markdown]
# **控制规则是否触发，结果是否发生变化？**这是两个问题，目录数据都能回答。
#
# `risk_triggers`统计已安装的控制规则在回测中执行了多少次，由引擎在安装每条规则时记录。它的三种状态能区分本页其他内容无法区分的情况：
#
# - **正数**表示控制规则已触发。它是否改变了可测量的结果，是下文的第二个问题。
# - **零**表示规则已安装，但从未达到其阈值。这本身就是结果：如果组合从未跌到那么多，宽松的止损就无事可做。
# - **Null**表示根本没有安装控制规则——引擎会为构建的每条规则记录计数，因此已声明控制规则对应的计数为Null，意味着声明没有传到引擎。
#
# 本阶段必须读取这个计数：如果14种设置都报告相同数值，那么在规则已安装时，这是关于风险控制的一项发现；若规则未安装，则说明接线存在缺陷。
#
# 第二个问题是数值是否变化。每项结果都会与其所作用的策略比较目录提供的两个指标：交易次数和Sharpe。任一指标有差异，都说明规则发挥了作用；两项都相同，则只说明这两个统计量没有变化，不能据此断定“什么都没变”，因为不同的收益路径可能有相同的Sharpe和交易次数，却有不同的总收益或回撤。这个证据比“从未触发”更弱：止损可能平掉一个本来会在下一次再平衡时平掉的持仓，只是把平仓时间提前，而交易次数不变；触发计数恰好弥补了这个证据缺口。
#
# **因此，变化检查有三种结果，而不是两种。**任一比较为真时，该行记为“已变化”，因为只要有一项差异，就足以说明控制规则发挥了作用。只有两项比较均为假且两项都可比较时，才记为“未变化”。其余情况都记为“未知”：无法进行比较不等于结果相同；若将未知并入未变化，就会凭空制造本检查要识别的特征。

# %% tags=["results"]
overlay_effect = (
    completed_risk.select("label", "backtest_hash", "sharpe", "num_trades", "risk_triggers")
    .join(
        planned_population.select("backtest_hash", "risk", "source_backtest_hash"),
        on="backtest_hash",
        how="inner",
    )
    .join(
        backtest_catalog.select(
            pl.col("backtest_hash").alias("source_backtest_hash"),
            pl.col("num_trades").alias("source_num_trades"),
            pl.col("sharpe").alias("source_sharpe"),
        ),
        on="source_backtest_hash",
        how="left",
    )
    .with_columns(
        # 任一侧为Null都表示未知，而不是未变化：来源行从未登记交易次数，就无法回答这个问题；把它读作“没有变化”，会凭空制造本检查要识别的特征。
        trades_moved=pl.when(pl.col("num_trades").is_null() | pl.col("source_num_trades").is_null())
        .then(None)
        .otherwise(pl.col("num_trades") != pl.col("source_num_trades")),
        sharpe_moved=pl.when(pl.col("sharpe").is_null() | pl.col("source_sharpe").is_null())
        .then(None)
        .otherwise(pl.col("sharpe") != pl.col("source_sharpe")),
    )
    .select(
        "label",
        "risk",
        "risk_triggers",
        "num_trades",
        "source_num_trades",
        "trades_moved",
        "sharpe_moved",
    )
    .sort("label", "risk")
)
_changed = overlay_effect.get_column("trades_moved").fill_null(False) | overlay_effect.get_column(
    "sharpe_moved"
).fill_null(False)
_comparable_both = (
    overlay_effect.get_column("trades_moved").is_not_null()
    & overlay_effect.get_column("sharpe_moved").is_not_null()
)
_unchanged = _comparable_both & ~_changed
n_changed, n_unchanged = int(_changed.sum()), int(_unchanged.sum())
n_unknown = overlay_effect.height - n_changed - n_unchanged
print(
    f"{n_changed} of {overlay_effect.height} overlay results differ from the strategy they were "
    f"laid on; {n_unchanged} match it on both compared statistics; {n_unknown} could not be "
    "fully compared"
)
_triggers = overlay_effect.get_column("risk_triggers")
n_fired = int((_triggers.fill_null(0) > 0).sum())
n_silent = int((_triggers == 0).sum())
n_uninstalled = int(_triggers.is_null().sum())
print(
    f"{n_fired} of {overlay_effect.height} controls fired at least once; {n_silent} were installed "
    f"and never reached their threshold; {n_uninstalled} installed no rule at all"
)
# 引擎会为构建的每条规则记录计数，因此，已声明控制规则却没有登记计数的行，说明声明从未传到引擎。这就是C17所指的故障，也是三种状态中唯一不属于结果的一种。
if n_uninstalled:
    raise RuntimeError(
        f"{n_uninstalled} of {overlay_effect.height} overlay results registered no trigger count, "
        "so their declared control was never installed and the row is named for behaviour that "
        "did not run"
    )
if n_unchanged and not n_changed and not n_unknown:
    print(
        "  No declared control moved either the trade count or the Sharpe. Neither statistic "
        "moving is possible on a calm book, and is also what a control the engine never installed "
        "looks like, so confirm the controls reach the engine before reading it either way."
    )
print(overlay_effect)

set_rows = []
if EXECUTION_TIER == "canonical":
    for label in completed_risk.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-risk-overlay-v1"
        result_set = study.backtests.freeze(
            completed_risk.filter(pl.col("label") == label),
            name=result_set_name,
            supersedes=candidate_set_supersedes(
                study, name=result_set_name, declared=SUPERSEDES_SETS.get(result_set_name, "")
            ),
        )
        set_rows.append(
            {"label": label, "set_name": result_set.name, "members": len(result_set.members)}
        )

        # 本标签的 holdout 从这个候选池中选择：其基线成员、配置成员，以及刚发布的风险覆盖成员。这里未设置契约——一个标签对应一个 label_artifact，其余协议字段都必须保持恒定，这就是约束。
        validation_candidates = pl.concat(
            [
                eligible_post_sweep.filter(pl.col("label") == label),
                completed_risk.filter(pl.col("label") == label),
            ]
        ).sort("backtest_hash")
        if (
            validation_candidates.get_column("backtest_hash").n_unique()
            != validation_candidates.height
        ):
            raise ValueError(f"Selection-eligible strategy sets overlap for {label}")
        validation_set_name = VALIDATION_SET_NAME_TEMPLATE.format(label=label_name)
        validation_set = study.backtests.freeze(
            validation_candidates,
            name=validation_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=validation_set_name,
                declared=SUPERSEDES_SETS.get(validation_set_name, ""),
            ),
        )
        set_rows.append(
            {
                "label": label,
                "set_name": validation_set.name,
                "members": len(validation_set.members),
            }
        )


compatible_sets = pl.DataFrame(
    set_rows,
    schema={"label": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="what-the-threshold-does"></a>
#
# ### 阈值的作用
#
# 扫描要说明的是，只选一个阈值几乎不能说明问题，而且上方的数据框没有展示曲线形状。下方每条线描绘了某一类控制放宽时，一个标签的Sharpe如何变化：止损沿相对入场价的亏损阈值变化，跟踪止损沿回吐阈值变化，时间退出则沿持有期上限变化。
#
# 每个面板中的虚线基准都是覆盖规则所作用的未加保护策略，任何一条曲线都必须超过它。声明中最宽松的设置并不等于这个基准：20%的跟踪止损仍是一项宽松的控制规则，而不是没有控制规则。
#
# 曲线形状各有含义。如果一条线一直上升到最宽松设置，却始终低于基准，说明这本组合承担了控制规则的代价，却没有从中获益。曲线在中间出现峰值，说明这个样本偏好某个阈值；但这一结论远没有看起来那么有力，因为这里只有一个样本、每个标签只有一个策略，而且没有针对查看14种设置进行校正。曲线平坦表示各声明设置下测得的Sharpe没有变化，但这并不能说明太多：不同阈值可能产生相同的平仓结果，不同收益路径也可能有相同的Sharpe。它不能证明控制规则从未触发；上面的`risk_triggers`列才可以判定这一点，应读取该列，而不是从这里的曲线形状推断。

# %%
control_axes = {
    control["name"]: (control["type"], float(control.get("threshold", control.get("bars"))))
    for control in get_position_risk_controls(CASE_STUDY_ID)
}
# 每个标签的唯一来源经过断言验证，并非默认假定：`top_n`来自扫描配置；如果某个标签有两个来源，就需要两条参考线。
_sources_per_label = selected_sources.group_by("label").len()
if (_sources_per_label.get_column("len") != 1).any():
    raise ValueError(
        "the overlay sweep is drawn against one source strategy per label; this run selected "
        f"{_sources_per_label.to_dicts()}"
    )
unprotected = dict(selected_sources.select("label", "sharpe").iter_rows())
sweep = (
    completed_risk.select("label", "backtest_hash", "sharpe")
    .join(planned_population.select("backtest_hash", "risk"), on="backtest_hash", how="inner")
    .with_columns(
        kind=pl.col("risk").replace_strict(
            {name: kind for name, (kind, _) in control_axes.items()}, default=None
        ),
        setting=pl.col("risk").replace_strict(
            {name: value for name, (_, value) in control_axes.items()},
            default=None,
            return_dtype=pl.Float64,
        ),
    )
    .drop_nulls(["kind", "setting"])
    .sort("kind", "setting")
)
kinds = sweep.get_column("kind").unique().sort().to_list()
sweep_labels = sweep.get_column("label").unique().sort().to_list()
axis_names = {
    "stop_loss": "Loss from entry",
    "trailing_stop": "Give-back from peak",
    "time_exit": "Bars held",
}
# `ml4t_palette`会返回指定数量的颜色，因此只调用一次，再按索引取用。
palette = ml4t_palette(len(sweep_labels), categorical=True)

fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 4), sharey=True)
axes = np.atleast_1d(axes)
for ax, kind in zip(axes, kinds, strict=True):
    for index, label in enumerate(sweep_labels):
        curve = sweep.filter((pl.col("kind") == kind) & (pl.col("label") == label)).sort("setting")
        ax.plot(
            curve.get_column("setting"),
            curve.get_column("sharpe"),
            marker="o",
            markersize=4,
            lw=1.4,
            color=palette[index],
            label=label,
        )
    for index, label in enumerate(sweep_labels):
        if label in unprotected:
            ax.axhline(
                unprotected[label],
                color=palette[index],
                lw=1.0,
                ls="--",
                alpha=0.7,
            )
    zero_line(ax)
    ax.set_xlabel(axis_names.get(kind, kind))
axes[0].set_ylabel("Validation Sharpe")
axes[-1].legend(fontsize=8, frameon=False)
add_message_title(
    axes[0],
    "Validation Sharpe against each risk control's threshold",
    subtitle=(
        "Validation Sharpe against each control's own threshold, one line per label, with the "
        "unprotected strategy dashed"
    ),
)
# 替代文本报告计数而不作断言：扫描正是要回答曲线是否出现转折；如果某个面板被描述为有峰值，而数据并不支持这一点，就与数据相矛盾。
_peaks = (
    sweep.group_by("kind", "label")
    .agg(
        peak=pl.col("setting").sort_by("sharpe", descending=True).first(),
        low=pl.col("setting").min(),
        high=pl.col("setting").max(),
    )
    .with_columns(interior=pl.col("peak").is_between(pl.col("low"), pl.col("high"), closed="none"))
)
_n_interior = int(_peaks.get_column("interior").sum())
_above = sum(
    1
    for row in sweep.group_by("kind", "label")
    .agg(best=pl.col("sharpe").max())
    .iter_rows(named=True)
    if row["label"] in unprotected and row["best"] > unprotected[row["label"]]
)
_pairs = sweep.select("kind", "label").unique().height
show_with_alt(
    fig,
    "Line charts side by side, one panel per kind of control, sharing a vertical Sharpe axis. "
    "Every panel plots that control's own threshold on the horizontal axis with one line per "
    "label, a dashed horizontal line per label marking the unprotected strategy it was laid on, "
    "and a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} label-and-kind curves reach their highest Sharpe at a "
    "setting that is neither the tightest nor the loosest declared, and "
    f"{_above} of {_pairs} beat their unprotected reference at any setting.",
)

# %% [markdown]
# `22_strategy_analysis.py`会重新打开其中一个按标签划分的集合——
# `us-equities-<label>-validation-strategies-v1`——并应用唯一的官方规则：在该标签内，选择验证集回测Sharpe最高者；若并列，则以回测哈希作确定性决胜。选定后直接进入留出期流程，中间不再插入其他步骤：用截至留出期开始前的全部数据重新训练所选配置，预测留出期窗口，再用相同的回测配置运行这些预测。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 需要注意的现象
#
# **先确认覆盖规则是否改变了结果，再判断改变了什么。**如果结果在两项比较指标上都与未加保护的组合相同，就不能说它改变了结果；如果所有声明设置都相同，应检查控制规则是否传到了引擎，而不是把它当作风险控制的发现。仅凭这两列无法判定；`risk_triggers`计数可以回答这个问题。若某行声明了控制规则但没有安装，笔记本会停止运行，而不会将其报告为结果。规则已安装但从未触发，则属于结果：它说明该组合从未达到阈值。
#
# **覆盖规则只能移除持仓，因此会重塑收益分布，而不是平移分布。**它通过提前平掉亏损持仓截断左尾，也会通过提前平掉盈利持仓截断右尾；哪种影响占主导，取决于策略收益实际出现的方式。如果组合收益来自少数持仓的大幅上涨，提前退出就会伤害这类组合。
#
# **阈值扫描比单个选定阈值提供更多信息，而且需要同时展示未加保护的组合。**某项控制在一个设置下有帮助、在其两侧都造成损害，反映的是这个样本的特征，而不是策略本身的性质。某项控制随着放宽而改善，说明结果正趋近未加保护的组合，但尚未达到它——声明中最宽松的设置仍然是控制规则。因此，判断覆盖规则是否不值得采用，要看基准线，而不是改善趋势。
#
# **时间退出是最值得先看的控制规则。**它不观察价格；如果它对结果的影响与止损一样大，就说明止损所做的是缩短持有期，而不是响应亏损。
#
# **已知局限。**每个标签只用一个固定配置评估覆盖规则，因此这里无法说明同一控制规则是否对其他策略有帮助。控制规则在bar收盘时生效，因此看不到bar内的越界。本分析仍未计交易成本，而频繁触发的覆盖规则会增加交易次数；这些成本由[`19_costs`](19_costs.ipynb)计算。
#
# **下一节**：[`19_costs`](19_costs.ipynb)将分析所选策略承受了多少交易摩擦。
