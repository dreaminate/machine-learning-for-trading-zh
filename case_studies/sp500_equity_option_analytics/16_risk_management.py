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
# <a id="sp-500-equityoptions-risk-controls"></a>
#
# # 标普 500 股票与期权：风险控制
#
# 本 notebook 将预先声明的仓位级风险规则应用于覆盖度完整的候选项中验证 Sharpe 排名第一的配置谱系。它考察相对于相同的无叠加基准，止损、跟踪止损或时间退出能否改善验证 Sharpe 和回撤。此处所有测量均来自验证集；直到[`18_holdout_predictions`](18_holdout_predictions.ipynb)才会读取 2021 年留出集。
#
# **学习目标**
#
# 1. 将排名最高且覆盖度完整的配置谱系带入受控风险扫描。
# 2. 比较固定止损、跟踪止损和时间退出规则。
# 3. 使用成对区块 bootstrap Sharpe 差值区间，将每种叠加规则与其准确的无叠加基准进行比较。
# 4. 区分验证集调优与样本外有效性的证据。
#
# **书中参考：**第 19 章，第 19.3–19.6 节。
#
# **前置条件：**`15_portfolio_management` 和 `17_costs` 中的成本诊断。信号在周五收盘后形成，并在下一个可用开盘时执行，通常是周一。当前成分股股票池存在幸存者偏差。结果描述的是开发窗口内的回溯性名单，而非历史指数成分调整过程或未来的标普 500 股票总体。

# %%
"""标普 500 股票与期权：仓位级风险控制扫描。"""

import json
import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

# %% [markdown]
# 共用辅助函数使策略构建、执行、注册表访问和成对不确定性分析与前序流程阶段保持一致。
# %%
from case_studies.research import (
    PLAN_STAGE_KEYS,
    SUPERSEDES_LIVE,
    CandidateSet,
    OfficialPopulation,
    Study,
    attest_sweep,
    candidate_set_supersedes,
    open_study,
    open_sweep_attempt,
    planned_backtests,
    population_supersedes,
    predictions_identity,
    resolve_field_members,
    sweep_labels,
    sweep_plan_name,
    unfinished_sweep_plans,
    upstream_plan_hashes,
)
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_position_risk_controls,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import (
    compute_paired_uncertainty,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None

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
        entry_point="16_risk_management",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_COMBOS
    if TOP_N_COMBOS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
)
RISK_LABEL = LABEL or bt_config.primary_label
if CASE_STUDY_ID in VECTORIZED_CASE_STUDIES:
    raise RuntimeError("This notebook requires engine-level position rules")

print(f"Case study: {CASE_STUDY_ID}; label: {RISK_LABEL}; selected lineages: {TOP_N}; mode: engine")

# %% [markdown]
# <a id="1-advance-the-highest-ranked-eligible-strategy"></a>
#
# ## 1. 推进排名最高的合格策略
#
# 选择时依据验证集 Sharpe 和最大预测覆盖度，将等权基准与当前有效的其他配置器进行比较。已移除配置器的历史行不能进入修正后的风险阶段。

# %% [markdown]
# **最终选中的配置，就是策略行中排名最高的那一个；因此，抽取这些行的候选池决定了要叠加风险规则的是哪个策略。**模型群组不可变，注册表会保留其每一代，因此若直接从 `backtest_runs` 构造候选池，就会把已退役成员与当前成员一起计入——读取路径不会按代际取代关系筛选（`case_studies/utils/registry/queries.py` 中没有出现 `supersed`）。如果某个已退役代际的排名高于它的替代代际，风险比较就会基于它进行，notebook 也会报告对一个案例研究已不再发布的策略叠加风险规则。传入 `prediction_hashes` 而非事后再筛选，是因为它还会限定查询排名时使用的最大覆盖度门槛：否则，已退役行较长的窗口内计数会抬高门槛，使仍生效的替代代际无法达到。

# %%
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
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="16_risk_management")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
if CURRENT_MEMBERS is not None:
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
active_allocators = {item["method"] for item in get_allocators(CASE_STUDY_ID)}
    # 最终配置从基准网格和配置网格中选择，因此排名前两者都必须完成：其计划列出当前网格所含的回测，
    # attestation 确认填充这些网格的运行已完成。若不加限制地对注册表排名，
    # 就会从残留历史行中选取配置，回答的则是另一个问题。
UPSTREAM_PLANS = upstream_plan_hashes(
    _study,
    case_study=CASE_STUDY_ID,
    label=RISK_LABEL,
    stage="risk_overlay",
    prediction_hashes=CURRENT_MEMBERS,
)
_stage_grids = {
    stage: planned_backtests(
        _study,
        case_study=CASE_STUDY_ID,
        label=RISK_LABEL,
        stage=stage,
        prediction_hashes=CURRENT_MEMBERS,
    )
    for stage in ("signal", "allocation")
}


def _within_plan(rows: pl.DataFrame, stage: str) -> pl.DataFrame:
    """返回当前阶段计划纳入的行；若没有记录计划，则返回全部行。"""
    grid = _stage_grids[stage]
    if grid is None:
        return rows
    return rows.filter(pl.col("backtest_hash").is_in(list(grid)))


baseline_pool = _within_plan(
    resolve_best_backtest_runs(
        CASE_STUDY_ID,
        RISK_LABEL,
        split="validation",
        stage="signal",
        top_n=9999,
        prediction_hashes=CURRENT_MEMBERS,
    ),
    "signal",
)
allocation_pool = _within_plan(
    resolve_best_backtest_runs(
        CASE_STUDY_ID,
        RISK_LABEL,
        split="validation",
        stage="allocation",
        top_n=9999,
        prediction_hashes=CURRENT_MEMBERS,
    ),
    "allocation",
)
candidate_pool = pl.concat([baseline_pool, allocation_pool], how="diagonal_relaxed").unique(
    "backtest_hash"
)
candidate_hashes = candidate_pool["prediction_hash"].unique().to_list()
if not candidate_hashes:
    raise RuntimeError("No full-coverage baseline or allocation candidates found")

# %% [markdown]
# 根据预测来源解析模型标签，然后依据当前有效的配置器配置筛选策略行。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    source_rows = db.execute(
        f"""
        SELECT p.prediction_hash, t.family, t.config_name
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.prediction_hash IN ({",".join("?" for _ in candidate_hashes)})
        """,
        candidate_hashes,
    ).fetchall()
source_by_hash = {
    prediction_hash: model_source(family, config_name)
    for prediction_hash, family, config_name in source_rows
}

eligible_rows = []
for row in candidate_pool.iter_rows(named=True):
    strategy = strategy_view(json.loads(row["spec_json"]))
    allocator = strategy.get("allocation", {}).get("method", "equal_weight")
    if allocator == "equal_weight" or allocator in active_allocators:
        eligible_rows.append(
            {
                **row,
                "source": source_by_hash[row["prediction_hash"]],
                "allocator": allocator,
                "top_k": strategy.get("signal", {}).get("top_k"),
            }
        )

if len(eligible_rows) < TOP_N:
    raise RuntimeError(f"Expected {TOP_N} eligible strategy lineages, found {len(eligible_rows)}")
top_combos = pl.DataFrame(eligible_rows).sort("sharpe", descending=True).head(TOP_N)
carrier = top_combos.row(0, named=True)
print(
    f"Selected {carrier['source']} with {carrier['allocator']} allocation, "
    f"top-{carrier['top_k']}, validation Sharpe {carrier['sharpe']:.3f}"
)

# %% [markdown]
# 上方单元格列出了本次运行解析出的谱系。风险规则变化时，基准保持不变，因此每次比较都是成对的策略扰动，而不是一场新的模型选择竞赛。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    RISK_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} historical symbols"
)

# %% [markdown]
# <a id="2-build-the-risk-control-surface"></a>
#
# ## 2. 构建风险控制范围
#
# 扫描只使用 `setup.yaml` 中声明的规则。此前版本曾根据完整验证价格面板推导额外的 MAE 阈值，并在同一面板上评估这些阈值。由于这些规则是在验证集上调优的，因此不符合修正后 v3.1 筛选的资格。

# %%
position_controls = get_position_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
if not position_controls:
    raise RuntimeError("No position-level risk controls configured")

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
# 每项已声明规则只会改变叠加配置中策略规格的仓位风险区块。

# %%
plans = []
for combo, prediction_hash, base_spec in base_specs:
    for control in position_controls:
        spec = clone_backtest_spec(base_spec)
        spec["chapter"] = "ch19"
        rule = {"type": control["type"]}
        if control["type"] == "time_exit":
            rule["bars"] = control["bars"]
        else:
            rule["threshold"] = control["threshold"]
        spec["strategy"]["risk"] = {
            "name": control["name"],
            "position_rules": [rule],
        }
        plans.append(
            {
                "risk_name": control["name"],
                "risk_type": control["type"],
                "source": combo["source"],
                "allocator": combo["allocator"],
                "prediction_hash": prediction_hash,
                "baseline_hash": combo["backtest_hash"],
                "spec": spec,
                "backtest_hash": backtest_hash_from_parts(prediction_hash, spec),
            }
        )

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}
cached = sum(plan["backtest_hash"] in existing_hashes for plan in plans)
print(f"Planned {len(plans)} risk backtests; {cached} already complete")

# %% [markdown]
# 规则会在事件驱动引擎中沿一条预计算的配置路径执行。若行缺失，生产运行会失败；已有哈希会复用。
#
# 所有风险变体共用一条权重路径，从而确保仓位规则是同一配置各风险变体之间唯一的差异。


# %%
def execute_risk_plans(combo: dict, combo_plans: list[dict]) -> list[str]:
    combo_failures = []
    predictions = read_predictions(CASE_STUDY_ID, combo["prediction_hash"])
    weights = precompute_weights(
        predictions,
        combo_plans[0]["spec"],
        prices,
        label=RISK_LABEL,
        case_study=CASE_STUDY_ID,
        prediction_hash=combo["prediction_hash"],
    )
    for index, plan in enumerate(combo_plans, start=1):
        try:
            result = run_backtest(
                CASE_STUDY_ID,
                combo["prediction_hash"],
                plan["spec"],
                prices=prices,
                predictions=predictions,
                label=RISK_LABEL,
                register=True,
                initial_cash=bt_config.initial_cash,
                calendar=bt_config.calendar,
                precomputed_weights=weights,
            )
            existing_hashes.add(plan["backtest_hash"])
            print(
                f"[{index}/{len(combo_plans)}] {plan['risk_name']}: "
                f"Sharpe={result.metrics['sharpe']:.3f}; "
                f"max drawdown={result.metrics['max_drawdown']:.1%}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            combo_failures.append(f"{plan['backtest_hash']} {plan['risk_name']}: {exc}")
    return combo_failures


# %% [markdown]
# <a id="record-the-grid-before-running-it"></a>
#
# ### 运行前记录网格
#
# `plans` 列出本次扫描计划登记的所有叠加回测，并在其中任何一项执行前确定；下方循环遇到失败会抛出异常，而不会丢弃该项。将其作为正式模型群组发布，才能让下方 freeze 区分扫描中断与完成；查看已登记行无法做到这一点，因为中断留下的记录与更小但已完成的网格完全相同，无论按行数、模型配置数还是已出现的阶段计数都如此。
#
# 该计划会在扫描前发布，并在扫描后通过 `require_complete` 检查，原因与 `15_portfolio_management` 所述相同：若在最后才写入，发生变化的扫描仍会由上一代代表；上一代是完整的，因此扩大网格后重新运行即使中断，也会依据已被取代的计划报告为完成。

# %%
# 名称包含扫描计划所针对的预测集；原因见 `15_portfolio_management` 自身的计划说明。
RISK_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, RISK_LABEL, "risk_overlay", predictions_identity(CURRENT_MEMBERS)
)
# 分别记录每个模型群组名称下，本次运行要退役的代际。计划扩大——有新的配置推进，
# 或声明了另一个风险控制——会改变仍在生效名称下的模型群组，因此必须说明取代哪一个；
# 拒绝信息会打印当前哈希。
# 这五个模型群组都随其上游配置计划一并发生变化：风险网格建立在
# `15_portfolio_management` 选出的策略之上；对于基准扫描完成前就排出前十的标签，
# 该策略选择也发生了变化。
# 留空，原因与 `SUPERSEDES_ALLOCATION_POPULATIONS` 相同：声明当前生效的代际，
# 会预先授权在该名称下更改成员，而不是记录已发生的退役。若运行遭到拒绝，应添加一项，
# 并填写拒绝信息打印的哈希。
SUPERSEDES_RISK_POPULATIONS: dict[str, str] = {
    # 在双行删除操作移除了 2026-09-18 扫描的计划后，于 2026-09-19 重新发布。
    # 被这些计划取代的代际早于该扫描，并在删除操作后保留下来，因此成员是在已有最新代的名称下变更的。
    # 使用 `live`，而非拒绝信息打印的哈希：该哈希指向最新代，而每当这三个标签重新运行时，
    # 最新代都会变化；从下一次运行开始，引用旧哈希就会出错。
    "sp500_equity_option_analytics-risk-fwd_ret_5d-fe0f6ceeb71c": SUPERSEDES_LIVE,
    "sp500_equity_option_analytics-risk-fwd_ret_10d-fe0f6ceeb71c": SUPERSEDES_LIVE,
    "sp500_equity_option_analytics-risk-fwd_ret_risk_adj_5d-fe0f6ceeb71c": SUPERSEDES_LIVE,
}

_risk_plan = None
try:
    _risk_writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="16_risk_management")
    )
except PermissionError as exc:
    print(f"Not recording the risk plan here: {exc}")
else:
    # `storage_root` 是本次运行写入的注册表，并不总等于 `root`：preview 的
    # `root` 仍是案例目录，而写入位置为 `<workspace>/.preview/<case>`。
    # canonical 运行无论是否指定 workspace，都会写入自身根目录。无论哪种情况，保护逻辑
    # 都会将其与上方扫描读取的目录比较；若运行从一个注册表读取，却把计划
    # 记录到另一个注册表，就会拒绝而非登记。
    if _risk_writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"16 ran its sweep against {CASE_DIR} but opened a study rooted at "
            f"{_risk_writable.root}. Recording the plan there would describe a registry this "
            "run did not write."
        )
    if EXECUTION_TIER != "canonical":
    # `OfficialPopulation.create` 会拒绝 preview，这是合理的：已发布的模型群组
    # 是对案例研究所发布内容的持久声明，而 preview 会随 workspace 一并丢弃。
    # 风险扫描仍会执行并登记回测。`_risk_plan` 保持为 None，下方 attestation 会检查这一点。
        print(
            f"{EXECUTION_TIER} tier: the risk sweep executes and registers, and publishes no "
            f"official population under {RISK_POPULATION}."
        )
    else:
        _risk_plan = OfficialPopulation.create(
            _risk_writable,
            name=RISK_POPULATION,
            member_kind="backtest",
            members=[plan["backtest_hash"] for plan in plans],
            supersedes=population_supersedes(
                _risk_writable,
                name=RISK_POPULATION,
                declared=SUPERSEDES_RISK_POPULATIONS.get(RISK_POPULATION),
            ),
        )
    # 在任何成员执行前打开；原因见 `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_risk_writable, _risk_plan, UPSTREAM_PLANS)
        print(
            f"Risk plan {RISK_POPULATION}: {_risk_plan.hash}, {len(plans)} planned, attempt {_attempt}"
        )

# %%
failures = []
started = time.monotonic()
for combo in top_combos.iter_rows(named=True):
    combo_plans = [
        plan
        for plan in plans
        if plan["prediction_hash"] == combo["prediction_hash"]
        and plan["backtest_hash"] not in existing_hashes
    ]
    if combo_plans:
        failures.extend(execute_risk_plans(combo, combo_plans))

# %%
if failures:
    raise RuntimeError("Risk-sweep failures:\n" + "\n".join(failures))
print(f"Risk surface complete in {(time.monotonic() - started):.1f}s")
if _risk_plan is not None:
    _risk_plan.require_complete()
    # 只有上方没有抛出任何异常的运行才能到达此处。原因见 `sweep_attestation_name`。
    _attestation = attest_sweep(_risk_writable, _risk_plan, _attempt, UPSTREAM_PLANS)
    print(f"Risk plan {RISK_POPULATION} complete: {len(plans)} backtests")
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-measure-paired-overlay-effects"></a>
#
# ## 3. 衡量成对叠加效应
#
# 注册表查询使用上方计划中的哈希作为键。每个叠加方案的收益序列都按时间戳与其准确的配置基准对齐，然后将相同的 stationary bootstrap 索引应用于两条路径。

# %%
plan_meta = pl.DataFrame(
    [
        {
            "backtest_hash": plan["backtest_hash"],
            "baseline_hash": plan["baseline_hash"],
            "risk_name": plan["risk_name"],
            "risk_type": plan["risk_type"],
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
        SELECT b.backtest_hash, b.stage, bm.sharpe, bm.max_drawdown, bm.num_trades
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({placeholders})
        """,
        connection=db,
        execute_options={"parameters": [plan["backtest_hash"] for plan in plans]},
    )

risk_results = plan_meta.join(metrics, on="backtest_hash", how="inner")
if len(risk_results) != len(plans):
    raise RuntimeError(f"Expected {len(plans)} risk rows, found {len(risk_results)}")
if risk_results.filter(pl.col("stage") != "risk_overlay").height:
    raise RuntimeError("A planned risk hash was registered under the wrong stage")

# %% [markdown]
# 成对比较会将每个叠加方案与其准确的无叠加父策略对齐，剔除二者共同的不活跃前缀，并对两条路径一起重采样。


# %%
def paired_overlay_metrics(row: dict) -> dict:
    baseline = load_daily_returns_with_timestamp(CASE_STUDY_ID, row["baseline_hash"])
    challenger = load_daily_returns_with_timestamp(CASE_STUDY_ID, row["backtest_hash"])
    if baseline is None or challenger is None:
        raise RuntimeError(f"Missing daily returns for {row['risk_name']}")
    aligned = (
        baseline.rename({"ret": "baseline_ret"})
        .join(challenger.rename({"ret": "challenger_ret"}), on="timestamp", how="inner")
        .sort("timestamp")
    )
    if aligned.is_empty():
        raise RuntimeError(f"Degenerate return pair for {row['risk_name']}")
    # 共同的开头不活跃交易时段由 `compute_paired_uncertainty` 在两条序列上一次性剔除。
    # 若逐条序列分别裁剪，就会破坏配对：叠加规则会在被叠加配置开始交易的某些时段不执行，
    # 两侧长度因而不一致，成对 bootstrap 会拒绝每一项比较。
    #
    # `challenger_overlays_baseline` 标识正在比较的配对；这里是叠加规则作用于被叠加配置之上：
    # 两条路径都从该配置首次交易的时段开始生效，因此规则没有覆盖的时段，
    # 是它自行选择继续持有仓位的时期。被测量的正是这种影响。默认行为会剔除这些行；
    # 对第一个信号出现前有预热期的策略，这样做是正确的，但对下方每条规则都不正确。
    paired = compute_paired_uncertainty(
        aligned["challenger_ret"],
        aligned["baseline_ret"],
        periods_per_year=periods_per_year_from_setup(CASE_STUDY_ID),
        case_study=CASE_STUDY_ID,
        label=RISK_LABEL,
        n_boot=2000,
        seed=42,
        challenger_overlays_baseline=True,
    )
    if not paired:
        raise RuntimeError(
            f"Paired uncertainty failed for {row['risk_name']}: the overlay and its carrier "
            f"share {aligned.height} sessions, and too few of them fall after the first one "
            "either side traded. A bootstrap needs at least four."
        )
    return {
        "backtest_hash": row["backtest_hash"],
        "sharpe_diff": paired["sharpe_diff"],
        "sharpe_diff_ci_lo": paired["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci_hi": paired["sharpe_diff_ci95_hi"],
        "prob_overlay_wins": paired["prob_challenger_wins"],
    }


# %%
paired_rows = [paired_overlay_metrics(row) for row in risk_results.iter_rows(named=True)]

risk_results = risk_results.join(pl.DataFrame(paired_rows), on="backtest_hash").sort(
    "sharpe", descending=True
)

# %% [markdown]
# 下图按每个叠加方案相对于自身无叠加父策略的成对 Sharpe 差值进行排名。叠加方案是否值得推进，取决于 bootstrap 区间是否排除零，而非点差值有多大。所有已声明规则都在同一条验证路径上评分；若点差值很大但区间跨越零，这就是选择噪声的表现。

# %%
plot_risk = risk_results.sort("sharpe_diff")
fig_delta, ax_delta = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)

points = plot_risk["sharpe_diff"].to_list()
lo = plot_risk["sharpe_diff_ci_lo"].to_list()
hi = plot_risk["sharpe_diff_ci_hi"].to_list()
colors = [COLORS["positive"] if point > 0 else COLORS["neutral"] for point in points]
y = list(range(len(plot_risk)))
ax_delta.barh(y, points, color=colors, alpha=0.82)
ax_delta.errorbar(
    points,
    y,
    xerr=[
        [point - lower for point, lower in zip(points, lo, strict=True)],
        [upper - point for point, upper in zip(points, hi, strict=True)],
    ],
    fmt="none",
    ecolor=COLORS["slate"],
    capsize=2,
    linewidth=1,
)
ax_delta.axvline(0, color=COLORS["neutral"], linewidth=1, linestyle="--")
ax_delta.set_yticks(y, plot_risk["risk_name"].to_list(), fontsize=8)
ax_delta.set_xlabel("Paired annualized Sharpe difference vs no overlay")
add_message_title(
    ax_delta,
    "Which overlays move Sharpe, and which intervals clear zero",
    "Bars: point difference; whiskers: 95% stationary-block bootstrap",
)
show_with_alt(
    fig_delta,
    "Horizontal bars of the paired annualized Sharpe difference between each overlay and no "
    "overlay, with 95% stationary-block bootstrap whiskers and a dashed line at zero.",
)

# %%
fig_tradeoff, ax_tradeoff = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
type_colors = {
    "stop_loss": COLORS["amber"],
    "trailing_stop": COLORS["blue"],
    "time_exit": COLORS["copper"],
}
for risk_type, color in type_colors.items():
    subset = risk_results.filter(pl.col("risk_type") == risk_type)
    ax_tradeoff.scatter(
        -subset["max_drawdown"],
        subset["sharpe"],
        s=52,
        color=color,
        label=risk_type.replace("_", " ").title(),
    )
top_overlay = risk_results.row(0, named=True)
ax_tradeoff.annotate(
    top_overlay["risk_name"],
    (-top_overlay["max_drawdown"], top_overlay["sharpe"]),
    xytext=(7, -12),
    textcoords="offset points",
    fontsize=8,
    va="top",
)
ax_tradeoff.set_xlabel("Maximum drawdown magnitude")
ax_tradeoff.set_ylabel("Annualized validation Sharpe")
ax_tradeoff.legend(frameon=False)
add_message_title(
    ax_tradeoff,
    "Where each rule lands on Sharpe against drawdown depth",
    "Higher is better; farther left means a shallower drawdown",
)

show_with_alt(
    fig_tradeoff,
    "Scatter of annualized validation Sharpe against maximum drawdown magnitude, with a separate "
    "colour for each overlay rule.",
)

# %% [markdown]
# <a id="4-freeze-the-field-the-holdout-will-choose-from"></a>
#
# ## 4. 冻结留出集将从中选择的候选集合
#
# 这是最后一个进行排名的阶段。此后的成本曲面、留出集重拟合和留出集回测都作用于单个配置；必须在此确定具体配置，而不是从不断变化的注册表中反复推导四次。因此，这里将候选集合写成不可变集合，后续 `18_holdout_predictions`、`19_holdout_backtest` 和 `20_strategy_analysis` 都从中读取选择结果，而不各自重新应用排名规则并寄望于四者一致。
#
# 集合成员涵盖相互竞争的三个阶段：等权基准、配置变体，以及叠加在其上的风险控制；范围限于当前生效的预测集。这三个阶段都不可缺少。如果集合只有风险叠加项，那么即使所有控制都使选中配置变差，也会强行选择一项叠加规则，因为本阶段为每个命名控制登记一行，却不为被叠加的父策略登记一行。如果集合不含基准，那么纯等权 top-k 策略便无法入选；当配置或风险控制都不值得增加其复杂度时，这也是一个合理答案。
#
# 比较契约明确规定每个成员必须在哪些方面一致，因此使用不同标签、特征或折拟合的回测不能悄然加入留出集将要选择的集合。
#
# **该集合涵盖每个已声明标签，而不只是本次运行叠加风险规则的标签。**上方风险扫描按标签分别进行——它扰动的是从某一个标签的策略中抽取的一个配置——但本集合要支持的选择并非如此：留出集会选择本案例研究产生的验证回测 Sharpe 最高的单个配置；如果某个标签从未进入集合，无论其得分如何都无法入选。若依据 `RISK_LABEL` 解析集合，成员就会取决于最后运行的是哪个标签；这既使用了错误的集合范围，也会使同一固定名称下的集合随每个标签运行而变化，因此第二个标签的运行根本无法发布。

# %%
# 候选集合在其名称下不可变，因此成员发生变更的字段必须注明取代的是哪一代。使用完整集合名称作为键，因为拒绝信息会打印该名称。
# 通过 `candidate_set_supersedes` 解析，而非直接传给 `create`：读者的干净克隆没有可取代的代际，而 `create` 会拒绝声称要取代某一代的首个版本。
#
# `"live"` 指代整个谱系，而非其中某一代。`create` 只接受当前 head；
# 每次发布后 head 都会变化，因此粘贴的哈希只在冻结该集合的下一次运行前有效——
# 此处被取代的值 `57cb9eb3133c`，等到本 notebook 下次运行时已不属于注册表中的任何谱系。
# 每个早期代际仍可通过自己的哈希读取，因此，针对其中任一代登记的留出集都能追溯到它所看到的字段。
# 见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "sp500_equity_option_analytics:holdout-candidates": "live",
}

# %% [markdown]
# 冻结操作会写入注册表，因此需要以可写方式打开 study，而非只读打开。这是维护者路径：读者的干净克隆没有可供冻结的 `run_log/`，所以该单元格会说明为何未执行，而不是直接失败。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
candidate_stages = ("signal", "allocation", "risk_overlay")
CANDIDATE_LABELS = sweep_labels(_study)
    # 先读取各阶段计划，再构建候选集合，而不是反过来。
    # `resolve_field_members` 会根据当前生效预测集对应的已记录计划构建每个下游阶段；若缺少计划便会抛出异常，因为尚未针对这些预测运行扫描的阶段仍保留其他代际的行，无法返回正确的集合。这正是读者实时重建该集合时所需的行为。但在这里会让常规的顺序运行失败：第 15 和第 16 章会逐标签运行，除最后一次外，每次都会发现其他某个标签的计划缺失。先查询计划状态，才能让缺项时按拒绝冻结处理。
#
    # 查询范围是每个已声明标签，而不是从行中推断哪些标签已经推进。尚未开始的标签与有意停在基准阶段的标签，会让注册表呈现相同状态；若从现有行推断等待集合，就会让最先运行的标签封存候选集合并把其余标签排除在外。这里无需适配筛选流程：第 15 章会在推进配置数少于声明数时抛出异常，因此没有标签会停在基准阶段。
unfinished = unfinished_sweep_plans(
    _study,
    case_study=CASE_STUDY_ID,
    labels=CANDIDATE_LABELS,
    prediction_hashes=CURRENT_MEMBERS,
)
if unfinished:
    # 分母是推导得出的，而非手工写定。每个（标签，计划阶段）对应一份计划；本注释首次编写后，基准阶段也加入了计划列表——
    # 因此若硬编码为每个标签两个阶段，分子可能超过分母，提示应运行的 notebook 名称也会错误。
    print(
        f"Not freezing a candidate set here: {len(unfinished)} of "
        f"{len(PLAN_STAGE_KEYS) * len(CANDIDATE_LABELS)} recorded sweep plans are absent or "
        "incomplete, so the field is still being produced. Run 14, 15 and 16 for each declared "
        "label; the last of those runs freezes the set. Declining is not a failure - this "
        "notebook has done its own label's work either way, and the set is written exactly "
        "once.\n  " + "\n  ".join(unfinished)
    )

    # 该构造过程由读取此候选集合的四个后续阶段共享。它要求每个已声明标签都有可排名的基准行，因为每个标签都会进行等权回测，缺少基准行就表示基准扫描尚未完成。
frozen_pool = (
    None
    if unfinished
    else resolve_field_members(
        _study,
        case_study=CASE_STUDY_ID,
        prediction_hashes=CURRENT_MEMBERS,
        resolve_best_backtest_runs=resolve_best_backtest_runs,
        stages=candidate_stages,
    )
)
if frozen_pool is not None:
    print(
        f"Field to freeze: {frozen_pool.height} eligible validation backtests "
        f"across {candidate_stages} and {len(CANDIDATE_LABELS)} labels"
    )

try:
    if unfinished:
        raise PermissionError(
            "the sweep plans reported above are not all complete for the predictions in force"
        )
    writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="16_risk_management")
    )
except PermissionError as exc:
    holdout_candidates = None
    print(
        f"Not freezing a candidate set here: {exc}. The set is a maintainer artifact written "
        "alongside the registry this notebook reads; a clean clone has neither, and the "
        "holdout notebooks name it when they cannot find it."
    )
else:
        # `open_study` 会激活 study，而激活过程决定本进程读取和写入哪个案例目录。若该目录与上方解析策略池时使用的目录不同，候选集合
        # 就会写入第 17–20 章不会查找的位置，成员也会从不同于后续读取位置的根目录打开——
        # 这会导致成员在冻结时完整、读取时却不完整。拒绝执行比写出无人读取的集合更好。
        # `storage_root` 是本次运行写入的注册表，并不总等于 `root`：preview 的
        # `root` 仍是案例目录，而写入位置为 `<workspace>/.preview/<case>`。
        # canonical 运行无论是否指定 workspace，都会写入自身根目录。无论哪种情况，保护逻辑
        # 都会将其与上方扫描读取的目录比较；若运行从一个注册表读取，却把计划
        # 记录到另一个注册表，就会拒绝而非登记。
    if writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"16 resolved its candidate field from {CASE_DIR} but opened a study rooted at "
            f"{writable.root}. Freezing here would write the set where the holdout notebooks "
            "will not find it, and check its members against different artifacts than they "
            "will read."
        )
    members = [
        writable.results.open(backtest_hash)
        for backtest_hash in frozen_pool["backtest_hash"].to_list()
    ]
        # 在此处明确命名，而不是留给 `create` 处理；否则它遇到第一个不完整成员就会停止。
        # 无法冻结的候选集合意味着留出阶段无法从中选择，因此读者需要知道有多少成员不可用及其原因，而非按字母顺序排列的首个问题。
    incomplete = [
        (member.hash, reason) for member in members if (reason := member.completeness()) is not None
    ]
    if incomplete:
        raise RuntimeError(
            f"{len(incomplete)} of {len(members)} eligible backtests are incomplete, so the "
            "field cannot be frozen: "
            + "; ".join(f"{hash_} ({reason})" for hash_, reason in incomplete[:5])
            + ("" if len(incomplete) <= 5 else f"; and {len(incomplete) - 5} more")
        )
    holdout_candidates = CandidateSet.create(
        writable,
        name=CANDIDATE_SET_NAME,
        members=members,
        comparison_contract={"comparable_fields": ["label_artifact", "feature_artifacts", "cv"]},
        supersedes=candidate_set_supersedes(
            writable,
            name=CANDIDATE_SET_NAME,
            declared=SUPERSEDES_CANDIDATE_SETS.get(CANDIDATE_SET_NAME),
        ),
    )
    frozen_selection = holdout_candidates.best_validation_sharpe()
    print(
        f"Frozen candidate set {holdout_candidates.hash}: {len(holdout_candidates.members)} members"
    )
    print(f"Validation-selected backtest: {frozen_selection.hash}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 风险选择只使用验证集。它会推进验证 Sharpe 排名第一的合格谱系，而不查看留出集。
# 2. 每个叠加方案都与其自身的无叠加父路径比较，因此一对结果之间只有仓位规则不同。
# 3. 只有当成对 bootstrap 区间排除零时，叠加方案的效果才有依据。单看点差值排序不能说明任何问题。
# 4. 基于完整验证集 MAE 校准的阈值不纳入修正后的 v3.1，因为其阈值是从同一批用于评分的验证路径中学习得到的。
# 5. 预先声明的叠加方案构成一个候选组，其中胜出的方案只是验证集结果。留出集用于判断它是否经受住检验；留出集只在最终配置上读取，不用于从这些方案中作选择。
# 6. 此处将候选集合冻结为不可变集合。这会阻止其后的四个阶段各自重新推导选择结果，并使留出集实际运行所用的配置成为可追溯记录，而非依赖四个 notebook 各自应用同一规则，直到某个阶段得出不一致的结果。
# 7. 叠加扫描按标签分别进行；它所提供的候选集合则不是。每个标签都有自己的配置和风险控制，但所有标签的策略会在一个集合中竞争，因为留出集为整个案例研究选择一个配置，而不是每个标签各选一个。
#
# **下一步：**[`17_costs`](17_costs.ipynb) 会在成本范围内检验本阶段推进的配置——最佳叠加方案，或在没有叠加方案带来改善时的未叠加父策略。策略综合框架见第 20 章。
