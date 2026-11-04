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
# <a id="us-equities-panel-how-much-friction-the-strategy-can-absorb"></a>
#
# # 美股面板：策略能够承受多少交易摩擦
#
# 前三个笔记本已经在这个面板上构建并评估策略，但没有计入交易成本：[`16_backtest`](16_backtest.ipynb)使用各模型的预测，以等权方式做多排名靠前的股票、做空排名靠后的股票；[`17_portfolio_management`](17_portfolio_management.ipynb)改变这些股票之间的资金分配方式；[`18_risk_management`](18_risk_management.ipynb)则在结果上叠加止损和退出规则。本笔记本基于这些结果，提出它们都无法回答的问题：交易成本达到什么水平时，这项策略就不值得继续实施？
#
# **这里做的是敏感性分析，而不是新一轮筛选。**先为每个标签固定一个配置——从前三个阶段产出的策略中选择验证集Sharpe最高者——然后对同一个固定策略应用每个声明的成本值。这里的分析不能替换已选配置；如果成本扫描改变了策略排名，筛选的依据就会变成成本假设，而不是在该假设下衡量既定策略。
#
# **交易费用有两种计价方式，因为它们表达的假设不同。**按**基点**计价时，成本是交易金额的一定比例，因此买卖100美元的5美元股票和100美元的500美元股票，成本相同。按**每股**计价时，每股收取固定金额，因此交易低价股的成本会高出100倍。这个面板同时包含两类股票，而策略持仓最集中的地方恰好也是两种假设差异最大的地方，因此要并列扫描并报告两套网格，而不是只选其中一种。
#
# **在这个面板上，每股计价仅作探索，基点计价才是主要结果。**原因在于价格范围：股票池的最低价为5美元，最高达到数百美元；历史bar中的价格经过拆股和股息调整，因此对调整后价格套用固定的每股费用，并不等于当时实际支付的费用。`config/setup.yaml`记录了这一区分。
#
# **学习目标。**完成本笔记本后，你将能够：
#
# - 说明为什么成本扫描必须先固定策略再改变其他因素，以及改变策略排名的扫描实际会以什么为筛选依据。
# - 推导重新计价的策略可以来自哪些阶段，而不是直接列出阶段；并说明静态列出的阶段集合会悄然漏掉什么。
# - 说明按比例计价和按每股计价的成本有何区别，并指出哪类股票池中两者差异最大。
# - 阅读净表现随成本水平变化的曲线，并说明曲线穿过零的成本水平能说明、不能说明策略是否可交易。
#
# **本书参考**：第18章第18.2至18.5节。
#
# **前置内容**：[`16_backtest`](16_backtest.ipynb)、
# [`17_portfolio_management`](17_portfolio_management.ipynb)和
# [`18_risk_management`](18_risk_management.ipynb)发布了本笔记本重新计价的三个策略阶段。

# %%
"""生成美股成本敏感性验证总体。"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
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
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.style import add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
BASELINE_SET_NAMES = [
    "us-equities-fwd-ret-1d-baseline-v1",
]
ALLOCATION_SET_NAMES = [
    "us-equities-fwd-ret-1d-allocation-v1",
]
RISK_SET_NAMES = [
    "us-equities-fwd-ret-1d-risk-overlay-v1",
]
EXECUTION_TIER = "canonical"
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
# 空值表示本次运行写入案例研究自己的存储，这是规范生产执行所需的行为。其他任何值都会将本次运行的写入重定向到指定位置，无论执行层级如何；这样可以在完整规模下进行预演并与已发布结果比较，同时不会损坏后者。
WORKSPACE = ""
PREVIEW_LABELS = []
PREVIEW_MAX_SOURCE_ROWS = 0
PREVIEW_MAX_COST_VALUES = 0
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="1-which-strategies-get-re-priced"></a>
#
# ## 1. 哪些策略会重新计价
#
# 成本扫描针对已经选定的策略，考察它在不同交易成本下的价值。因此，候选池应包含所有可能产出读者会继续采用的策略配置的阶段。这里通过推导来构造候选池，而不直接列出阶段，因为一旦新增阶段，静态列表就会过时。
#
# `STAGE_SEQUENCE`规定回测阶段的运行顺序：信号、资产配置、风险覆盖，最后是成本敏感性。最后一个阶段之前的所有阶段都可能产出策略，因此候选池就是该序列去掉末尾阶段后的部分。
#
# **漏掉某个阶段不会触发报错。**风险覆盖策略与其资产配置父策略共享预测哈希，因此候选池即使漏掉`risk_overlay`，仍能为每个标签找到来源——只是找到未叠加风险规则的策略——于是绘出的成本曲线对应另一种策略，与其名称所指的策略不同。通过推导构造候选池，之后新增的阶段也会自动纳入，无需有人记得回来修改这里。
#
# 两种执行层级都通过`open_study`解析研究对象。它原位读取标签、特征和此前结果，只重定向写入，因此预览运行与规范运行使用相同输入进行扫描，同时不会覆盖规范运行的数据。

# %%
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")

declared_set_names = [*BASELINE_SET_NAMES, *ALLOCATION_SET_NAMES, *RISK_SET_NAMES]
workspace_override = os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_SOURCE_ROWS or PREVIEW_MAX_COST_VALUES or MAX_SYMBOLS:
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
        or PREVIEW_MAX_COST_VALUES < 1
        or MAX_SYMBOLS < 1
    ):
        raise ValueError(
            "Preview execution requires labels and explicit row, cost, and symbol limits"
        )
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(workspace_override or "experiments"),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

# %% [markdown]
# <a id="2-the-rows-this-run-will-sweep"></a>
#
# ## 2. 本次运行将扫描哪些行
#
# 规范运行按名称读取已冻结的集合。预览运行则在声明的标签中，选取截至所声明上限的最高Sharpe行；这样缩小验证规模的成本较低，同时不会发布任何结果。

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
            & pl.col("stage").is_in(PRE_COST_STAGES)
            & pl.col("label").is_in(PREVIEW_LABELS)
        )
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(PREVIEW_MAX_SOURCE_ROWS)
    )

ineligible = eligible.filter(
    (pl.col("split") != "validation")
    | (pl.col("execution_tier") != EXECUTION_TIER)
    | ~pl.col("stage").is_in(PRE_COST_STAGES)
    | ~pl.col("complete")
    | pl.col("sharpe").is_null()
    | ~pl.col("sharpe").is_finite()
)
if eligible.is_empty() or not ineligible.is_empty():
    raise ValueError("Cost analysis requires complete finite selection-eligible validation rows")

# %% [markdown]
# <a id="3-fixing-the-strategy-that-will-be-re-priced"></a>
#
# ## 3. 固定重新计价的策略
#
# 每个标签保留一个配置，依据上方候选池中的验证Sharpe确定。`setup.yaml`声明保留数量——`cost_sensitivity: 1`——这个数量就是本节设计的核心：如果对多个策略分别扫描多种成本，生成的表格就会让读者无法区分成本效应和策略差异。
#
# 现在固定所有用于识别策略的因素：生成预测的模型及其检查点、信号如何将预测转化为持仓、资金如何分配，以及叠加的任何覆盖规则。从这里开始，只有成本发生变化。
#
# **“叠加的任何覆盖规则”必须有意识地保留下来。**从信号阶段或资产配置阶段取出的策略没有覆盖规则，回测运行器会将缺失的覆盖规则视为无；因此，风险覆盖策略如果在重新计价时丢失风险配置块，就会正常运行，但会把未覆盖策略的成本曲线挂在有覆盖策略的名称下。这与候选池漏掉`risk_overlay`是同一个故障，只是从另一侧造成的。第4节会传递该配置块，并拒绝规格中没有风险配置块的风险覆盖策略来源。
#
# **每个标签只保留一个配置，因此某些汇总统计没有宽度。**配置间的中位数、范围或置信带都只基于一行计算，所以三者会重合。这反映的是候选名单的规模，而不是稳定性方面的发现。
#
#
# **价格按标签和预热期分别缓存，而不是每个标签只缓存一次。**策略会记录传给它的确切价格数据框的摘要；不同配置器在首次决策前需要的历史长度不同：简单加权方法不需要额外历史，逆波动率和风险平价方法需要一个波动率窗口，均值—方差方法则需要更长的回看期。如果只准备一个足够满足历史需求最多的配置器的数据框，它记录的摘要就无法由使用各自预热期重新计算的成员复现；后续笔记本和留出期评估都会检查这一点。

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


top_n = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
selected_parts = []
for label in eligible.get_column("label").unique().sort().to_list():
    selected_parts.append(
        eligible.filter(pl.col("label") == label)
        .sort("sharpe", "backtest_hash", descending=[True, False])
        .head(top_n)
    )
selected_sources = pl.concat(selected_parts).sort("label", "backtest_hash")
if selected_sources.is_empty():
    raise RuntimeError("No cost-sensitivity source configuration was selected")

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
# <a id="4-the-two-cost-grids"></a>
#
# ## 4. 两种成本网格
#
# **基点网格**按交易金额的一定比例收费，并将其平均分为交易要支付的两部分：佣金，以及跨越价差产生的滑点。平均拆分是预先设定的假设，而非测量结果；扫描改变的是总成本。
#
# **每股成本网格**按配置的每股佣金收费，并加上统一的半价差（以美分计）。**半价差**是往返交易中单边跨越报价买卖价差所支付的成本，因此往返交易要支付两次。
#
# 首次回测运行前就会记录每个回测身份，原因与记录模型总体相同：否则扫描如果少跑了若干项，看起来就像规模较小的扫描，而不是一次失败的扫描。
#
# `SUPERSEDES_POPULATION`和`SUPERSEDES_SETS`标明本次运行要替代的版本。总体和候选集都是不可变的，因此重跑时如果纳入了不同成员，就必须说明要替代哪个快照，否则注册表会拒绝写入。两者默认都为空，适用于首次运行和读者的干净克隆；`population_supersedes`和
# `candidate_set_supersedes`会在注册表拒绝已声明的哈希时将其留空。

# %%
bps_values = get_cost_grid_bps(CASE_STUDY_ID)
half_spread_values = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
if EXECUTION_TIER == "preview":
    bps_values = bps_values[:PREVIEW_MAX_COST_VALUES]
    half_spread_values = half_spread_values[:PREVIEW_MAX_COST_VALUES]
if not bps_values or not half_spread_values:
    raise ValueError("Both configured cost regimes require at least one value")

per_share_commission = get_per_share_commission(CASE_STUDY_ID)

# %%
cost_requests = [
    {
        "regime": "bps",
        "cost_value": total_bps,
        "costs": {
            "model": "percentage",
            "commission_bps": total_bps / 2,
            "slippage_bps": total_bps / 2,
        },
    }
    for total_bps in bps_values
]
cost_requests.extend(
    {
        "regime": "per_share",
        "cost_value": half_spread,
        "costs": {
            "model": "per_share_plus_spread",
            "per_share": per_share_commission,
            "minimum": 0.0,
            "default_half_spread_usd": half_spread,
            "spread_convention": "half_spread",
        },
    }
    for half_spread in half_spread_values
)

prediction_catalog = study.predictions.table(include_preview=True)
planned_requests = []
plan_rows = []


# %%
def cost_member_records(
    label, source_row, selection, signal, allocation, risk, cost_request, expected_hash
):
    request = {
        "label": label,
        "selection": selection,
        "signal": signal,
        "allocation": allocation,
        "risk": risk,
        "costs": cost_request["costs"],
        "regime": cost_request["regime"],
        "cost_value": cost_request["cost_value"],
        "prediction_hash": source_row["prediction_hash"],
        "source_backtest_hash": source_row["backtest_hash"],
        "expected_hash": expected_hash,
    }
    row = {
        "label": label,
        "source_stage": source_row["stage"],
        "source_backtest_hash": source_row["backtest_hash"],
        "regime": cost_request["regime"],
        "cost_value": cost_request["cost_value"],
        "prediction_hash": source_row["prediction_hash"],
        "backtest_hash": expected_hash,
    }
    return request, row


# %%
def plan_cost_member(label, prices, cost_request, source_row):
    selected_prediction = prediction_catalog.filter(
        pl.col("prediction_hash") == source_row["prediction_hash"]
    )
    if selected_prediction.height != 1:
        raise ValueError("A cost source must resolve one prediction catalog row")
    source_spec = json.loads(source_row["spec_json"])
    signal = dict(source_spec["strategy"]["signal"])
    allocation = source_spec["strategy"].get("allocation")
    # 信号阶段或资产配置阶段的来源没有风险配置块，两个规划器也都会将其默认设为None，因此重新计价时风险覆盖策略可能会静默丢失该配置块。下方会对此作断言。
    risk = source_spec["strategy"].get("risk")
    if source_row["stage"] == "risk_overlay" and not risk:
        raise ValueError(
            f"backtest {source_row['backtest_hash']} is staged risk_overlay and its spec carries "
            "no risk block, so re-pricing it would drop the overlay it is named for"
        )
    plan = plan_backtests(
        study,
        predictions=selected_prediction,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=cost_request["costs"],
        prices=prices,
        chapter="ch18",
    )
    if len(plan.members) != 1:
        raise RuntimeError("One cost request must plan one backtest")
    return cost_member_records(
        label,
        source_row,
        selected_prediction,
        signal,
        allocation,
        risk,
        cost_request,
        plan.expected_hashes[0],
    )


# %%
for label in selected_sources.get_column("label").unique().sort().to_list():
    for source_row in selected_sources.filter(pl.col("label") == label).iter_rows(named=True):
        for cost_request in cost_requests:
            prices = prices_for(
                label,
                # 来源策略的资产配置项保存在其spec_json中，而不是目录列中，因此source_row.get("allocation")始终为None；这会让每个资产配置阶段的来源都被静默地按0根bar进行预热。
                strategy_warmup_periods(json.loads(source_row["spec_json"])),
            )
            request, row = plan_cost_member(label, prices, cost_request, source_row)
            planned_requests.append(request)
            plan_rows.append(row)

# %%
planned_population = pl.DataFrame(plan_rows).sort(
    "label", "regime", "cost_value", "source_backtest_hash", "backtest_hash"
)
if planned_population.get_column("backtest_hash").n_unique() != planned_population.height:
    raise ValueError("The cost plan contains duplicate backtest identities")

official_population = None
if EXECUTION_TIER == "canonical":
    population_name = POPULATION_NAME or "us-equities-cost-sensitivity-v1"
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
# <a id="5-running-the-sweep"></a>
#
# ## 5. 运行扫描
#
# 每个成本值都会对同一个固定策略单独运行一次回测。各项彼此独立，因此一次失败只会影响曲线上的那个点，其余结果仍可复用；声明的成员列表也会保持不变，供重跑补齐失败项。

# %%
execution_rows = []
failure_rows = []


def execute_cost_member(prices, request):
    execution = run_backtests(
        study,
        predictions=request["selection"],
        signal=request["signal"],
        allocation=request["allocation"],
        risk=request["risk"],
        costs=request["costs"],
        prices=prices,
        chapter="ch18",
    )
    if len(execution.results) != 1 or execution.results[0].hash != request["expected_hash"]:
        raise RuntimeError("Cost execution changed its planned identity")
    return {
        "label": request["label"],
        "source_backtest_hash": request["source_backtest_hash"],
        "regime": request["regime"],
        "cost_value": request["cost_value"],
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
            execution_rows.append(execute_cost_member(prices, request))
        except Exception as error:
            failure_rows.append(
                {
                    "label": label,
                    "source_backtest_hash": request["source_backtest_hash"],
                    "regime": request["regime"],
                    "cost_value": request["cost_value"],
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
        "regime": pl.String,
        "cost_value": pl.Float64,
        "backtest_hash": pl.String,
        "status": pl.String,
    },
)
failures = pl.DataFrame(
    failure_rows,
    schema={
        "label": pl.String,
        "source_backtest_hash": pl.String,
        "regime": pl.String,
        "cost_value": pl.Float64,
        "backtest_hash": pl.String,
        "error_type": pl.String,
        "error": pl.String,
    },
)
if not failures.is_empty():
    raise RuntimeError(f"Cost population has {failures.height} unsuccessful members")

if official_population is not None:
    official_population.require_complete()

execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-curves"></a>
#
# ## 6. 为曲线集合命名
#
# 每个标签生成一个包含两种成本机制的集合，名称由
# [`22_strategy_analysis`](22_strategy_analysis.ipynb)读取。这些行描述的是已经选定的策略，因此不进入任何筛选所使用的候选池——如果成本行赢得筛选，就意味着策略是由成本假设选出来的。
#
# **冻结操作也会检查可比性。**没有声明比较契约，因此协议中的每个字段都必须保持恒定：如果两个成员的交叉验证设计不同，它们就是在不同折上测量Sharpe，对它们排序就不构成比较；这是唯一检查该问题的步骤。

# %% tags=["results"]
set_rows = []
completed = study.backtests.table(include_preview=True).filter(
    pl.col("backtest_hash").is_in(planned_population.get_column("backtest_hash"))
)
if (
    completed.height != planned_population.height
    or completed.filter(~pl.col("complete")).height
    or completed.filter(pl.col("stage") != "cost_sensitivity").height
    or completed.filter(pl.col("execution_tier") != EXECUTION_TIER).height
    or completed.filter(pl.col("sharpe").is_null() | ~pl.col("sharpe").is_finite()).height
):
    raise RuntimeError("The cost catalog is incomplete or mis-staged")
if EXECUTION_TIER == "canonical":
    for label in completed.get_column("label").unique().sort().to_list():
        label_name = label.replace("_", "-")
        result_set_name = f"us-equities-{label_name}-cost-sensitivity-v1"
        result_set = study.backtests.freeze(
            completed.filter(pl.col("label") == label),
            name=result_set_name,
            supersedes=candidate_set_supersedes(
                study, name=result_set_name, declared=SUPERSEDES_SETS.get(result_set_name, "")
            ),
        )
        set_rows.append(
            {"label": label, "set_name": result_set.name, "members": len(result_set.members)}
        )

compatible_sets = pl.DataFrame(
    set_rows,
    schema={"label": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="7-reading-the-curves"></a>
#
# ## 7. 解读曲线
#
# 每种成本机制下每个标签各有一条线。沿着一条线，所有用于识别策略的因素都固定不变，只有成本变化，因此斜率反映交易摩擦对该策略的影响，交点则是策略不再产生回报的成本水平。
#
# 应把两种成本机制视为两种假设，而不是对同一事物的两次测量。它们对股票池的排序不同，差异最大的是面板中的低价股部分；广泛分散的多空组合有很大一部分持仓来自这里。

# %% tags=["results"]
cost_results = planned_population.select("label", "regime", "cost_value", "backtest_hash").join(
    completed.select("backtest_hash", "sharpe"),
    on="backtest_hash",
    how="inner",
    validate="1:1",
)
if cost_results.height != planned_population.height:
    raise RuntimeError("The plotted cost population differs from the planned population")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
regime_labels = {
    "bps": "Proportional cost (basis points per leg)",
    "per_share": "Per-share half-spread (USD)",
}
curve_labels = cost_results.get_column("label").unique().sort().to_list()
# `ml4t_palette`会返回指定数量的颜色，因此只调用一次，再按索引取用。
palette = ml4t_palette(len(curve_labels), categorical=True)
for ax, regime in zip(axes, ("bps", "per_share"), strict=True):
    regime_rows = cost_results.filter(pl.col("regime") == regime)
    for index, label in enumerate(curve_labels):
        curve = regime_rows.filter(pl.col("label") == label).sort("cost_value")
        ax.plot(
            curve["cost_value"],
            curve["sharpe"],
            marker="o",
            markersize=4,
            lw=1.4,
            color=palette[index],
            label=label,
        )
    zero_line(ax)
    ax.set_xlabel(regime_labels[regime])
axes[0].set_ylabel("Validation Sharpe")
axes[1].legend(fontsize=8, frameon=False)
add_message_title(
    axes[0],
    "Validation Sharpe against trading cost, by cost regime",
    subtitle="Validation Sharpe against cost, under a proportional and a per-share schedule",
)
# 替代文本从数据框读取曲线的零点交叉，而不是直接断言：如果曲线实际没有穿过零，却被描述为穿过零，就与数据相矛盾；而交叉位置正是本笔记本要回答的问题。
_crossings = []
for regime in ("bps", "per_share"):
    for label in curve_labels:
        curve = (
            cost_results.filter((pl.col("regime") == regime) & (pl.col("label") == label))
            .sort("cost_value")
            .filter(pl.col("sharpe") <= 0)
        )
        if curve.height:
            _crossings.append((regime, label, curve.get_column("cost_value")[0]))
if _crossings:
    _crossing_text = "; ".join(
        f"{label} first reaches zero or below at {value:g} on the {regime} axis"
        for regime, label, value in _crossings
    )
else:
    _crossing_text = (
        "no curve reaches zero at any declared cost, so the sweep does not bracket a break-even"
    )
show_with_alt(
    fig,
    "Two line charts side by side sharing a vertical axis, one line per label with a dashed line "
    "at zero. The left panel plots validation Sharpe against a proportional cost in basis points "
    "per leg, the right against a per-share half-spread in dollars; both start at zero cost on "
    f"the left of their axis. Read from the underlying frame: {_crossing_text}.",
)

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 需要注意的现象
#
# **扫描必须先固定策略，再改变其他因素。**上方每一行都是同一个模型、同一个检查点、相同日期上的同一批股票，只是重新计价。如果扫描可以改变策略排名，最终延续使用的策略就会是恰好适合该成本假设的那一个；这等于按假设来选择策略，而不是用假设检验策略。因此，这些行会登记在总体筛选所用候选池之外。
#
# **两种成本机制代表两种假设，而不是对同一事物的两次测量。**按比例计价时，无论股价多少，成本比例都相同；按每股计价时，5美元股票和500美元股票每股承担相同的美分成本。两者在面板低价股一端差异最大，而广泛分散的多空组合有很大一部分持仓来自这里，因此某种成本假设下成立的排序，不能据此认为在另一种假设下也成立。
#
# **曲线穿过零的位置是盈亏平衡点，但它不能说明策略可交易。**它说明在验证集Sharpe变为负值之前，该策略能够承受多少统一交易摩擦。实际交易摩擦并不统一：它会随股票、交易规模和时段变化，并随持仓规模相对于该股票成交量的比例增大。若策略的盈亏平衡成本远高于任何合理的费用安排，它只是越过了一道最低门槛，并未证明可以实际交易。
#
# **已知局限。**每个标签只重新计价一个配置，因此这里无法说明交易方式不同的策略会呈现怎样的成本曲线。费用安排是固定的，并且对所有股票一视同仁；如前言所述，这个面板上的每股计价仅作探索，因为价格经过拆股和股息调整，固定的每股收费并非实际会支付的费用。此外，这里计入成本的Sharpe是验证集Sharpe；一个案例研究走到本笔记本时，相关折的数据已经被反复查看多次。
