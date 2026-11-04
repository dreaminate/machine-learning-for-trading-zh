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
# <a id="sp-500-equityoptions-transaction-costs"></a>
#
# # 标普 500 股票与期权：交易成本
#
# 本 notebook 使用两种执行成本口径，对领先且符合资格的配置谱系进行压力测试。主曲线按成交名义金额的百分比收费；配套曲线则采用每股佣金加固定美元金额的半价差。两者都是基于验证集计算的诊断。
#
# **学习目标**
#
# 1. 将一个覆盖度完整的配置谱系带入受控成本扫描。
# 2. 区分按成交名义金额计的一次单边成本与往返成本。
# 3. 比较百分比成本和每股成本口径，但不把两者的横轴视为可互换。
# 4. 结合区块 bootstrap 不确定性解读点估计。
#
# **书中参考：**第 18 章，第 18.2–18.5 节。
#
# **前置条件：**`15_portfolio_management` 及其由注册表支持的配置结果。信号在周五收盘后形成，并在下一个可用开盘时执行，通常是周一。已配置的股票池使用当前标普 500 成分股，因此仍有幸存者偏差。

# %%
"""标普 500 股票与期权：交易成本敏感性分析。"""

import json
import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    Study,
    open_selection_field,
    open_study,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_COMBOS = 1

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求的参数及其解析结果
#
# 上方参数表示请求值；本 notebook 实际使用的值在此解析，并采用不同名称，因此解析值不会覆盖产生它的请求值。注入的参数优先；否则使用案例研究自身的声明。

# %%
# 指定 workspace 的运行会从该位置读取并登记结果，而非写入已发布案例目录；
# `open_study` 用于激活该根目录。激活会在当前进程剩余期间重写
# `ML4T_OUTPUT_DIR`，所以必须在第一次调用 `get_case_study_dir` 时就完成，
# 而不能等到下方读取注册表时再激活：`CASE_DIR` 必须
# 已经解析为 workspace 对应的目录。
#
# 两种层级都会读取 `WORKSPACE`。若只在 preview 分支读取，就会让一个传入 workspace 的
# canonical 运行走 `Study.regenerate`，并把回测登记到已发布存储中；调用者却以为
# 读取的是它指定的 workspace——不会抛出异常或发出警告，但退出状态却显示运行已拒绝。
# 指定 workspace 的 canonical 运行与全量扫描相同，只是写入该根目录；这正是
# 对私有注册表进行演练所需的行为。preview 仍需 workspace，因为没有 workspace 时，
# preview 没有自己的写入位置。
_workspace_study = None
if EXECUTION_TIER == "preview" and not WORKSPACE:
    raise ValueError("preview execution requires WORKSPACE")
if WORKSPACE or EXECUTION_TIER == "preview":
    _workspace_study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=WORKSPACE or None,
        entry_point="17_costs",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
)
# 本阶段使用的标签取决于选择结果，因此会在下方解析，而不是在此处解析。`labels.primary` 只是碰巧等于胜出配置的标签：候选集合涵盖所有已声明标签，而选择后的阶段——价格窗口、交易频率稀疏化和收益约定——都必须使用胜出标签作为键。
REQUESTED_LABEL = LABEL

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)
COST_GRID_HALF_SPREAD_USD = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
PER_SHARE_COMMISSION = get_per_share_commission(CASE_STUDY_ID)
DEFAULT_ONE_WAY_BPS = bt_config.commission_bps + bt_config.slippage_bps

print(
    f"Case study: {CASE_STUDY_ID}; selected lineages: {TOP_N}; "
    f"configured one-way cost: {DEFAULT_ONE_WAY_BPS:.1f} bps"
)

# `Study.at` 是只读形式：单一根目录，不执行激活。这些 notebook 只读取
# 模型群组——它们的回测通过各自路径访问注册表——而其他入口都会调用
# `activate()`，在整个进程范围内重写 `ML4T_OUTPUT_DIR`。在没有 workspace 的
# canonical 层级上，`open_study` 会路由到 `Study.regenerate`；除非
# `features`、`labels` 和 `run_log` 都是符号链接，否则它会拒绝执行：维护者工作树中
# 符合这一条件，而所有干净克隆和 CI 运行都不符合。指定 workspace 后，它会路由到
# `Study.open`；因此上方分支会在任何层级设置了 `WORKSPACE` 时打开 workspace，而非只在 preview 时打开。
# `CASE_DIR` 已经是本 notebook 解析出的目录，在 workspace 下也一样；直接访问它即可得到
# 其他单元格读取的同一注册表。
_study = (
    _workspace_study
    if _workspace_study is not None
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="17_costs")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members

# %% [markdown]
# <a id="1-advance-the-single-configuration-the-pipeline-selected"></a>
#
# ## 1. 推进流程选出的单一配置
#
# 成本敏感性是留出集之前的最后一个阶段，只对一个配置进行压力测试。此处不决定选中哪个配置：[`16_risk_management`](16_risk_management.ipynb) 会将其排名所依据的候选集合冻结为不可变集合；本 notebook 则从中读取验证 Sharpe 最高的配置，方式与 [`18_holdout_predictions`](18_holdout_predictions.ipynb)、[`19_holdout_backtest`](19_holdout_backtest.ipynb) 和 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 相同。
#
# 在此处重新对当前注册表排名，今天也能得到正确答案；即使上游发生变化，它仍会给出一个答案——但这样会为一个配置做成本压力测试，而留出集却在另一个配置上运行。读取冻结集合可通过构造保证两者是同一策略，而非依赖四个 notebook 始终一致地应用同一规则。
#
# 冻结集合包含经过排名的全部三个阶段，因此“配置没有带来改善”和“风险叠加没有带来改善”都可以作为结果出现，并会按实际情况报告。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
    # 有冻结集合时读取冻结集合；没有时则实时应用相同的构造方式。
    # 第 16 章会通过打开 study 写入冻结集合；若生成目录不是符号链接，canonical 再生成就会拒绝——
    # 因此读者的干净克隆和测试夹具都无法通过该方式生成——所以冻结集合只存在于已发布的 run log 中，其他地方都没有。
    # 读取冻结集合是更可靠的路径：它不可变，因此不会随上游变化。重新推导则是在实时应用相同规则，
    # 无法察觉已有变化。程序会打印本次运行采用的是哪条路径。
#
    # 两条路径都会调用 `open_selection_field`，第 16 章冻结集合时也使用它。过去它们是两份独立实现，结果并不一致：
    # 冻结集合涵盖所有已声明标签，而此处备用逻辑只涵盖一个标签，因此读者选中的配置取决于其注册表中是否有
    # `candidate_sets` 表。
FIELD = open_selection_field(
    _study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=_members,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
SELECTED = FIELD.selected
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source

# 选择后的阶段使用胜出配置所属的标签，而非案例研究的主要标签。注入 LABEL 表示请求运行另一个标签；它必须与已选标签一致，否则扫描会按照另一个标签的约定为该配置计价。
COST_LABEL = FIELD.label
if REQUESTED_LABEL and REQUESTED_LABEL != COST_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {COST_LABEL!r}. Costs price the configuration the selection "
        "names; running it under another label's contract would report a different strategy."
    )
print(f"Label carried by the selection: {COST_LABEL}")
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
SELECTED_SPEC = SELECTED.spec()
_view = strategy_view(SELECTED_SPEC)
SELECTED_PREDICTION_HASH = SELECTED.registry_record()["prediction_hash"]

with sqlite3.connect(REGISTRY_DB) as db:
    _source = db.execute(
        "SELECT t.family, t.config_name FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) WHERE p.prediction_hash = ?",
        (SELECTED_PREDICTION_HASH,),
    ).fetchone()
    _selected_sharpe = db.execute(
        "SELECT sharpe FROM backtest_metrics WHERE backtest_hash = ?", (SELECTED.hash,)
    ).fetchone()
if _source is None or _selected_sharpe is None:
    raise RuntimeError(f"the selected backtest {SELECTED.hash} has no lineage or no metrics")

RISK_NAME = (_view.get("risk") or {}).get("name")
RISK_HELPED = RISK_NAME is not None
top_combos = pl.DataFrame(
    [
        {
            "backtest_hash": SELECTED.hash,
            "prediction_hash": SELECTED_PREDICTION_HASH,
            "spec_json": json.dumps(SELECTED_SPEC),
            "sharpe": _selected_sharpe[0],
            "source": model_source(*_source),
            "allocator": (_view.get("allocation") or {}).get("method", "equal_weight"),
            "top_k": (_view.get("signal") or {}).get("top_k"),
            "risk": RISK_NAME,
        }
    ]
)
winner = top_combos.row(0, named=True)
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{winner['source']} with {winner['allocator']} allocation, top-{winner['top_k']}, "
    + (f"risk overlay {RISK_NAME}" if RISK_HELPED else "no risk overlay")
    + f", validation Sharpe {winner['sharpe']:.3f}"
)

# %% [markdown]
# 上方一行列出了本次扫描要施压测试的策略：其来源、配置器、集中度，以及在案例研究所设单边成本下的配置阶段 Sharpe。该成本按单边计，因此买入再卖出的往返交易要支付两次；下方网格将显示结果是否取决于这一成本。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    COST_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} historical symbols"
)

# %% [markdown]
# <a id="2-build-the-two-cost-surfaces"></a>
#
# ## 2. 构建两种成本曲面
#
# 百分比网格将每项单边费用平均分配给佣金和滑点。每股成本网格将佣金固定为已声明的 `PER_SHARE_COMMISSION`，并改变统一的半价差。该网格没有计入逐笔订单佣金下限，也不估计个股价差，因此它是一种探索性口径，而非第二套生产成本估计。
#
# **网格覆盖范围，以及声明的估计值在其中的位置。**百分比横轴范围为往返 0–50 个基点。`config/setup.yaml` 为该策略声明的自身成本为往返 13 个基点，基于每条交易腿 3–10 个基点的范围；因此，扫描上限约为该估计值的四倍，而非仅在估计值附近狭窄取值。这是有意这样设计的：成本扫描要回答的不是“结果能否承受我们认为的成本”，而是“成本超过该数值多少后结果才无法维持”；若网格止于估计值附近，就回答不了后一个问题。
#
# **佣金与滑点平均分配只是一个假设，而非测量结果。**这些数据无法区分二者，而回测收取的是二者之和，因此如何拆分不会改变此处的结果。之所以说明这一假设，是因为读者若将这些数值用于佣金可协商、价差却不可协商的交易场所，拆分就会产生影响。
#
# **为何还要构建第二种成本曲面。**百分比费用随名义金额变化，因此它对低价股的大仓位和高价股的小仓位收取相同费用。每股费用则不同，因此两种口径最容易在本策略的交易范围内出现分歧：标普 500 成分股的股价范围足够宽，同样固定若干美分的半价差，在 20 美元股价与 500 美元股价下代表的成本差异很大。第二种曲面能把这种差异呈现出来，而不是将其忽略。

# %%
base_specs = []
for combo in top_combos.iter_rows(named=True):
    prediction_hash = combo["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo["spec_json"]),
        prices=prices,
        prediction_hash=prediction_hash,
        initial_cash=bt_config.initial_cash,
    )
    base_specs.append((combo, prediction_hash, base_spec))

# %% [markdown]
# 下方 11 个点各对应一次回测，规格和预测集相同，唯一变化是收取的成本。其他条件都保持不变，因此曲线只反映成本的影响。

# %%
plans = []
for combo, prediction_hash, base_spec in base_specs:
    for cost_bps in COST_GRID_BPS:
        spec = set_backtest_costs_bps(
            clone_backtest_spec(base_spec),
            commission_bps=cost_bps / 2,
            slippage_bps=cost_bps / 2,
        )
        spec["chapter"] = "ch18"
        plans.append(
            {
                "regime": "bps",
                "cost_value": float(cost_bps),
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %% [markdown]
# 配套曲线固定每股佣金，只改变固定美元金额的半价差。

# %%
for combo, prediction_hash, base_spec in base_specs:
    for half_spread_usd in COST_GRID_HALF_SPREAD_USD:
        spec = set_backtest_costs_per_share(
            clone_backtest_spec(base_spec),
            per_share=PER_SHARE_COMMISSION,
            default_half_spread_usd=half_spread_usd,
        )
        spec["chapter"] = "ch18"
        plans.append(
            {
                "regime": "per_share",
                "cost_value": float(half_spread_usd),
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %% [markdown]
# 计划哈希使结果发布可幂等重放：已完成的点从注册表读取，只有缺失的点会重新计算。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}

cached = sum(plan["backtest_hash"] in existing_hashes for plan in plans)
print(f"Planned {len(plans)} cost backtests; {cached} already complete")

# %% [markdown]
# 任何计划点失败都会使生产运行失败。缓存哈希会复用；最后一次结果发布重放不应修改注册表。

# %%
prediction_cache = {}
failures = []
started = time.monotonic()

# %%
for index, plan in enumerate(plans, start=1):
    if plan["backtest_hash"] in existing_hashes:
        continue
    prediction_hash = plan["prediction_hash"]
    if prediction_hash not in prediction_cache:
        prediction_cache[prediction_hash] = read_predictions(CASE_STUDY_ID, prediction_hash)
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            prediction_hash,
            plan["spec"],
            prices=prices,
            predictions=prediction_cache[prediction_hash],
            label=COST_LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        existing_hashes.add(plan["backtest_hash"])
        print(
            f"[{index}/{len(plans)}] {plan['regime']} cost={plan['cost_value']:.4g}: "
            f"Sharpe={result.metrics['sharpe']:.3f}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{plan['backtest_hash']} {plan['regime']}: {exc}")

# %%
if failures:
    raise RuntimeError("Cost-sweep failures:\n" + "\n".join(failures))
print(f"Cost surfaces complete in {(time.monotonic() - started):.1f}s")

# %% [markdown]
# <a id="3-compare-the-selected-lineage"></a>
#
# ## 3. 比较选中的谱系
#
# 查询使用上方计划中的哈希作为键。其他标签、预测谱系、已移除的配置器和早期扫描中的行都不能进入图表或要点汇总。

# %%
plan_meta = pl.DataFrame(
    [
        {
            "backtest_hash": plan["backtest_hash"],
            "regime": plan["regime"],
            "cost_value": plan["cost_value"],
            "source": plan["source"],
            "allocator": plan["allocator"],
        }
        for plan in plans
    ]
)
placeholders = ",".join("?" for _ in plans)
with sqlite3.connect(REGISTRY_DB) as db:
    metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.stage, bm.sharpe, bm.sharpe_ci95_lo,
               bm.sharpe_ci95_hi, bm.max_drawdown, bm.num_trades
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({placeholders})
        """,
        connection=db,
        execute_options={"parameters": [plan["backtest_hash"] for plan in plans]},
    )

# %%
cost_results = plan_meta.join(metrics, on="backtest_hash", how="inner")
if len(cost_results) != len(plans):
    raise RuntimeError(f"Expected {len(plans)} cost rows, found {len(cost_results)}")
if cost_results.filter(pl.col("stage") != "cost_sensitivity").height:
    raise RuntimeError("A planned cost hash was registered under the wrong stage")
print(f"Loaded all {len(cost_results)} planned cost results")

# %% [markdown]
# **衰减形状才是发现，曲线上的任何单点都不是。**曲线若随网格平滑下降，说明结果会随成本上升而变差，并非依赖某个特定成本假设才成立；若曲线出现断崖式下跌，则说明情况相反。
#
# 下方置信带是针对所选谱系收益路径的条件诊断，不包含此前信号和配置扫描中选择该谱系所引入的不确定性。因此，无论区间界限还是零交叉，都不能支持有关选择流程的结论。打印结果报告零交叉，仅用于描述这条路径的敏感性。

# %%
bps_results = cost_results.filter(pl.col("regime") == "bps").sort("cost_value")
per_share_results = cost_results.filter(pl.col("regime") == "per_share").sort("cost_value")


def first_zero_cost(column: str) -> float | None:
    """网格中使 `column` 达到零的最低成本；若始终未达到，则返回 None。"""
    reached = bps_results.filter(pl.col(column) <= 0)
    return reached["cost_value"].min() if reached.height else None


def _crossing(column: str) -> str:
    cost = first_zero_cost(column)
    return f"{cost:.0f} bps" if cost is not None else "not within the grid"


print(
    f"Conditional lower bound first reaches zero: {_crossing('sharpe_ci95_lo')}; "
    f"point Sharpe first reaches zero: {_crossing('sharpe')}; "
    f"grid runs to {bps_results['cost_value'].max():.0f} bps one-way"
)

fig, (ax_bps, ax_ps) = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharey=True, constrained_layout=True
)

ax_bps.plot(
    bps_results["cost_value"],
    bps_results["sharpe"],
    marker="o",
    color=COLORS["blue"],
    linewidth=2,
)
ax_bps.fill_between(
    bps_results["cost_value"],
    bps_results["sharpe_ci95_lo"],
    bps_results["sharpe_ci95_hi"],
    color=COLORS["blue"],
    alpha=0.14,
)
ax_bps.axhline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
ax_bps.axvline(DEFAULT_ONE_WAY_BPS, color=COLORS["amber"], linewidth=1.2, linestyle=":")
ax_bps.set_xlabel("One-way cost per traded notional (bps)")
ax_bps.set_ylabel("Annualized validation Sharpe")
add_message_title(
    ax_bps,
    "Cost sensitivity for the selected validation lineage",
    f"Amber line: configured {DEFAULT_ONE_WAY_BPS:.1f} bps; band: conditional bootstrap",
)

ax_ps.plot(
    per_share_results["cost_value"] * 100,
    per_share_results["sharpe"],
    marker="s",
    color=COLORS["copper"],
    linewidth=2,
)
ax_ps.fill_between(
    per_share_results["cost_value"] * 100,
    per_share_results["sharpe_ci95_lo"],
    per_share_results["sharpe_ci95_hi"],
    color=COLORS["copper"],
    alpha=0.14,
)
ax_ps.axhline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
ax_ps.set_xlabel(
    f"Uniform half-spread (cents/share) + ${PER_SHARE_COMMISSION:.4f}/share commission"
)
add_message_title(
    ax_ps,
    "The same lineage under a flat per-share convention",
    "Exploratory flat-dollar convention; band: conditional bootstrap",
)

show_with_alt(
    fig,
    "Two panels of annualized validation Sharpe against a cost axis, each a line with a shaded "
    "95% bootstrap band and a dashed line at zero: one-way cost in basis points on the left with "
    "the configured level marked, a uniform per-share half-spread on the right.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **成本选择只使用验证集。**依据验证集证据推进符合资格的谱系；本 notebook 不会查看留出集。
#
# 2. **已配置的费用只是曲线上的一个点，并非答案。**垂直标记表示案例研究声明的单边成本；单边费用会在买卖两条交易腿上各支付一次，因此往返成本是它的两倍。重要的不是该点上的 Sharpe，而是曲线在其两侧下降得有多快，因为声明值本身也是一个假设。
#
# 3. **bootstrap 置信带以选中的谱系为条件。**它描述每种成本下该收益路径的不确定性，但不会重新执行模型和配置选择。因此，这条曲线是敏感性诊断，而非经选择调整的证据。
#
# 4. **此处的每股成本口径只用于探索，并非第二套独立成本估计。**将固定美元金额的半价差应用于经拆股调整的历史价格，会把拆股调整与实际交易摩擦混为一谈；因此，它反映的是对另一种成本形态的敏感性，而非测量该股票池的实际执行成本。名称级执行数据才能做到后者。
#
# 5. **曲线在整个网格上均为正，并不能证明样本外有效。**它说明该验证结果并非某一个成本假设造成的假象；这是一个范围更窄、也更稳妥的结论。
#
# **下一步：**[`18_holdout_predictions`](18_holdout_predictions.ipynb) 会在同一条符合资格的验证谱系上测试风险叠加规则。风险控制框架见第 19 章。
