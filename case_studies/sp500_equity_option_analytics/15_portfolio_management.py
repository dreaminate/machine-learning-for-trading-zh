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
# <a id="sp-500-equityoptions-portfolio-allocation"></a>
#
# # 标普 500 股票与期权：组合配置
#
# 本 notebook 从等权基准中推进主要标签排名最高的模型配置，并测试 `setup.yaml` 声明的基于当时可得信息的配置方法。它考察在不改变预测模型、也不查看留出集的前提下，组合仓位配置是否能改善验证表现。
#
# **学习目标**
#
# 1. 应用前十名、每个配置只取一个检查点的筛选流程。
# 2. 在相同验证集预测上比较分数加权、conformal 加权、逆波动率、风险平价、MVO 和 HRP。
# 3. 衡量入选股票数量如何影响配置表现。
# 4. 区分验证集表现改善与样本外有效性的证据。
#
# **书中参考：**第 17 章，第 17.2–17.8 节。
#
# **前置条件：**`14_backtest` 及其由注册表支持的等权基准。信号在周五收盘后形成，并在下一个可用开盘时执行，通常是周一。此处所有结果都来自验证集。当前成分股股票池存在幸存者偏差，因此结果描述的是这份回溯性名单，而非历史标普 500 成分或未来的指数成分股总体。

# %%
"""标普 500 股票与期权：组合配置扫描。"""

import sqlite3
import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    OfficialPopulation,
    Study,
    attest_sweep,
    open_study,
    open_sweep_attempt,
    planned_backtests,
    population_supersedes,
    predictions_identity,
    sweep_plan_name,
    upstream_plan_hashes,
)
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.conformal import ensure_conformal_calibration_identity
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
    top_n_cap,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
MAX_SYMBOLS = 0
SKIP_EXPENSIVE_ALLOC = False
TOP_N_PREDICTIONS = None
SUPERSEDES_ALLOCATION_POPULATIONS: dict[str, str] | None = None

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
        entry_point="15_portfolio_management",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_PREDICTIONS
    if TOP_N_PREDICTIONS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "allocation")
)
TOP_N_CAP = top_n_cap(TOP_N)
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
ALLOCATION_LABEL = LABEL or bt_config.primary_label

print(
    f"Case study: {CASE_STUDY_ID}; label: {ALLOCATION_LABEL}; "
    f"top configs: {TOP_N}; checkpoints/config: {CHECKPOINTS_PER_CONFIG}"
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
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="15_portfolio_management")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members

# %% [markdown]
# <a id="1-advance-the-leading-baselines"></a>
#
# ## 1. 推进领先基准
#
# 选择依据是验证集 Sharpe，并按不同的 `(family, config_name)` 配对计数。每个配置通过其覆盖度完整的最佳检查点进入，因此检查点网格较长的配置不会挤占其他模型族参与配置比较的机会。

# %% [markdown]
# 本节排名所依据的基准扫描必须先完成。扫描计划说明当前网格包含哪些回测，attestation 则说明填充这些结果的运行已经完成；缺少其中任一项，此处的领先配置就只能取决于注册表当时恰好保存了什么。此前就曾发生过基准扫描未完成却有十个配置中的三个被推进的情况。

# %%
UPSTREAM_PLANS = upstream_plan_hashes(
    _study,
    case_study=CASE_STUDY_ID,
    label=ALLOCATION_LABEL,
    stage="allocation",
    prediction_hashes=CURRENT_MEMBERS,
)
BASELINE_GRID = planned_backtests(
    _study,
    case_study=CASE_STUDY_ID,
    label=ALLOCATION_LABEL,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)

# %%
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    ALLOCATION_LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
    prediction_hashes=CURRENT_MEMBERS,
    backtest_hashes=BASELINE_GRID,
)
# 此处按配置计数，而不是按行计数：`resolve_best_predictions` 对每个推进的配置返回
# `checkpoints_per_config` 行，因此只有当该值为 1 时，`len(top_preds)` 才等于配置数。
# 宽度为 0 表示请求所有配置；此 `setup.yaml` 中的 `top_n_predictions.signal` 就是如此，
# 因而无法承诺具体计数，只能说明至少有一项配置得以推进。
advancing_configs = top_preds.select("family", "config_name").n_unique()
if TOP_N_CAP is None:
    if not advancing_configs:
        raise RuntimeError("No configuration advanced to the allocation stage")
elif advancing_configs != TOP_N_CAP:
    raise RuntimeError(f"Expected {TOP_N} advancing configurations, found {advancing_configs}")

selected_hashes = top_preds["prediction_hash"].to_list()
top_preds.select("source", "prediction_hash", "sharpe")

# %% [markdown]
# 上表是权威依据：每行对应当前一个配置的覆盖度完整的最佳检查点。这些是配置方法比较的输入，而非比较所得的结论。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    ALLOCATION_LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
n_assets = prices["symbol"].n_unique()
print(f"Price support: {len(prices):,} rows across {n_assets} historical symbols")

# `MAX_SYMBOLS` 会缩小价格面板；在运行规格声明这一点之前，
# 该缩减不会纳入 `backtest_hash`：对同一预测集进行缩减运行和全量运行时，
# 两者会得到相同哈希，因此第二次会复用第一次的结果，缩减也就没有生效（ml4t/agent-workspace#911）。
# 在进行任何哈希计算前于此声明缩减，可为缩减运行生成独立身份；`run_backtest` 会根据
# 声明检查面板并据此缩小预测集，因此扫描排名所用的横截面与声明一致，
# 上方的 `n_assets` 描述的也是同一集合。全量运行不声明缩减，
# 因此与此前字节完全一致。
# 缩减运行属于 preview 运行。canonical 层级会拒绝它，以免缩减结果
# 写入本书数据所依据的注册表，也避免全量与缩减结果进入同一注册表互相排名：
# `resolve_best_predictions` 会对一个预测集的所有回测取 MAX(sharpe)，
# 因此基于少数标的计算的 Sharpe 可能会使配置胜过全股票池上的结果。
# `us_equities_panel` 第 16 至 19 章已采用相同方式拒绝此参数，
# `canonically_refused_parameters` 会从源文件读取拒绝声明，因此 canonical 测试夹具路径
# 会移除该名称，而不会把它交给会在首个单元格报错的 notebook。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None


# %% [markdown]
# <a id="2-sweep-alternative-allocators"></a>
#
# ## 2. 扫描其他配置器
#
# 等权是 `14_backtest` 建立的基准，因此不属于配置阶段的方法。扫描会将每个已声明的集中度水平与每个已声明的其他配置器组合；两者都从 `setup.yaml` 读取，而非在此计数，因此网格与声明保持一致。已有哈希会复用；只运行缺失的组合。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, ALLOCATION_LABEL, n_assets)
ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
if SKIP_EXPENSIVE_ALLOC:
    ALLOC_CONFIGS = [
        alloc for alloc in ALLOC_CONFIGS if alloc["method"] not in {"mvo_ledoit_wolf", "hrp"}
    ]

allocation_methods = [alloc["method"] for alloc in ALLOC_CONFIGS]
if "equal_weight" in allocation_methods:
    raise RuntimeError("Equal weight is the baseline and cannot enter the allocation sweep")

print(f"TOP_K grid: {TOP_K_VALUES}; alternative allocators: {allocation_methods}")

# %% [markdown]
# 每个计划行都沿用其父基准相同的预测集和执行约定。只有配置方法与集中度发生变化。

# %%
planned = []
for pred_row in top_preds.iter_rows(named=True):
    for top_k in TOP_K_VALUES:
        for alloc in ALLOC_CONFIGS:
            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_row["prediction_hash"],
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
                label=ALLOCATION_LABEL,
            )
            # run_backtest 会在登记前将 conformal 校准身份解析进规格，
            # 因此必须对解析后的规格计算哈希，否则缓存永远不会命中。
            spec = ensure_conformal_calibration_identity(spec)
            planned.append(
                {
                    "prediction_hash": pred_row["prediction_hash"],
                    "source": pred_row["source"],
                    "top_k": top_k,
                    "allocator": alloc["method"],
                    "spec": spec,
                    "backtest_hash": backtest_hash_from_parts(pred_row["prediction_hash"], spec),
                }
            )

# %% [markdown]
# <a id="record-the-grid-before-running-it"></a>
#
# ### 运行前记录网格
#
# `planned` 列出本次扫描计划登记的所有回测，并在其中任何一项执行前确定；下方循环遇到失败会抛出异常，而不会丢弃该项。将这份清单作为正式模型群组发布，才能让 `16_risk_management` 中的 freeze 区分扫描中断与扫描完成；仅查看已登记的行无法做到这一点，因为无论按行数、模型配置数还是已出现的阶段计数，中断留下的记录都与一个更小但已完成的网格完全相同。
#
# 清单会在扫描*之前*发布，并在扫描后通过 `require_complete` 检查，而非只在最后写入。若在最后才写入，发生变化的扫描仍会由上一代代表：上一代是完整的，因此在扩大网格后重新运行时，即使中断，也会依据已被取代的计划报告为完成。先发布意味着该名称始终描述正在进行的扫描；若发生中断，留下的模型群组便会有成员尚未登记，这会由 `require_complete` 报告并由 freeze 读取。
#
# 写入清单会激活 study，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`，因此如果 study 的根目录与扫描所解析的目录不一致，下方保护逻辑就会拒绝执行。在此处检查意味着发现不一致时还没有成本；若到最后才检查，则会损失整个扫描。读者的干净克隆没有可写注册表，会报告这一点而不是失败；也没有需要 freeze 的字段。

# %%
# 名称包含扫描计划所依据的预测集，因此“本次扫描是否已针对当前生效的预测集运行”
# 可以直接查询，而无需从成员推断。成员推断只能提供单向结果：将成员与当前预测集比较，
# 可以发现重拟合后被移除的成员，却看不到新增的成员，因为基于新
# 预测集的回测只有在本 notebook 再次运行后才会生成。
ALLOCATION_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, ALLOCATION_LABEL, "allocation", predictions_identity(CURRENT_MEMBERS)
)
    # 分别记录每个模型群组名称下，本次运行要退役的代际。计划扩大——有新的配置推进，
    # 或 top-k 网格变宽——会改变仍在生效名称下的模型群组，因此必须说明取代哪一个；
    # 拒绝信息会打印当前哈希。若注册表从未包含过该名称，该值便不存在；
    # 所有干净克隆和每个标签的首次运行都属于这种情况。
#
    # 这五个模型群组都在 2026-09-01 发生了变化。它们各自取代的代际于 21:40 UTC 计划，
    # 早于 14_backtest 在 22:34-22:46 发布基准扫描，也早于 tabm_m、tabm_s 和 sae
    # 基准于 22:42 登记。因此，这些运行排名所用的前十项来自仍在生成中的基准集合；
    # 它们列出的十项中有三项，并非完整集合最终给出的那十项。这正是
    # 16_risk_management 拒绝冻结的状态。
    # 留空：本次运行重现每个名称当前已有的网格；成员列表相同时，`create` 会原样返回
    # 已登记的模型群组。声明当前生效的代际不是退役记录，而是允许在不作说明的情况下
    # 更改该名称成员的长期授权；而它所预先阻止的拒绝，正是让网格变更可见的唯一机制。
    # 若运行实际被拒绝，就添加一项，并填写拒绝信息打印的哈希。
_DECLARED_SUPERSEDES_ALLOCATION_POPULATIONS: dict[str, str] = {}

    # 按参数单元格中说明的约定，在另一个名称下解析：注入参数优先，
    # 否则使用案例研究自身的声明。直到 2026-09-18，
    # 上方已提交的映射*本身就是*参数名称；但它在此处赋值，
    # 而非在参数单元格赋值，因此覆盖了 papermill 注入的值，早于下方
    # `population_supersedes` 调用读取该值。即使运行声明了要求其取代的模型群组，
    # 也会被拒绝，仿佛它什么都没有声明。由同一个 freeze 保护的两个相邻 notebook 已将此项作为参数：
    # cme_futures 使用 SUPERSEDES_ALLOCATION_POPULATION，crypto_perps_funding 使用
    # SUPERSEDES_ALLOCATION。
_supersedes_allocation_populations = (
    _DECLARED_SUPERSEDES_ALLOCATION_POPULATIONS
    if SUPERSEDES_ALLOCATION_POPULATIONS is None
    else SUPERSEDES_ALLOCATION_POPULATIONS
)

_plan = None
try:
    _writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="15_portfolio_management")
    )
except PermissionError as exc:
    print(f"Not recording the allocation plan here: {exc}")
else:
        # `storage_root` 是本次运行写入的注册表，并不总等于 `root`：preview 的
        # `root` 仍是案例目录，而写入位置为 `<workspace>/.preview/<case>`。
        # canonical 运行无论是否指定 workspace，都会写入自身根目录。无论哪种情况，保护逻辑
        # 都会将其与上方扫描读取的目录比较；若运行从一个注册表读取，却把计划
        # 记录到另一个注册表，就会拒绝而非登记。
    if _writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"15 ran its sweep against {CASE_DIR} but opened a study writing to {_writable.storage_root(EXECUTION_TIER)}. "
            "Recording the plan there would describe a registry this run did not write."
        )
    if EXECUTION_TIER != "canonical":
        # `OfficialPopulation.create` 会拒绝 preview，这是合理的：已发布的模型群组
        # 是对案例研究所发布内容的持久声明，而 preview 会随 workspace 一并丢弃。
        # 扫描仍会执行并登记回测。`_plan` 保持为 None，下方 attestation 会检查这一点——
        # study 不可写时也会出现相同状态。
        print(
            f"{EXECUTION_TIER} tier: the sweep executes and registers, and publishes no "
            f"official population under {ALLOCATION_POPULATION}."
        )
    else:
        _plan = OfficialPopulation.create(
            _writable,
            name=ALLOCATION_POPULATION,
            member_kind="backtest",
            members=[row["backtest_hash"] for row in planned],
            supersedes=population_supersedes(
                _writable,
                name=ALLOCATION_POPULATION,
                declared=_supersedes_allocation_populations.get(ALLOCATION_POPULATION),
            ),
        )
        # 在任何成员执行前打开；原因见 `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_writable, _plan, UPSTREAM_PLANS)
        print(
            f"Allocation plan {ALLOCATION_POPULATION}: {_plan.hash}, {len(planned)} planned, "
            f"attempt {_attempt}"
        )

# %% [markdown]
# 任何计划回测失败都会使生产运行失败。本 notebook 不会根据耗时悄然丢弃计算成本高的配置器。

# %%
with sqlite3.connect(CASE_DIR / "run_log" / "registry.db") as db:
    existing_hashes = {row[0] for row in db.execute("SELECT backtest_hash FROM backtest_runs")}

n_cached = sum(row["backtest_hash"] in existing_hashes for row in planned)
failures = []
started = time.monotonic()
print(f"Planned {len(planned)} allocation backtests; {n_cached} already complete")

for index, row in enumerate(planned, start=1):
    if row["backtest_hash"] in existing_hashes:
        continue
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            row["prediction_hash"],
            row["spec"],
            prices=prices,
            predictions=read_predictions(CASE_STUDY_ID, row["prediction_hash"]),
            label=ALLOCATION_LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        existing_hashes.add(row["backtest_hash"])
        print(
            f"[{index}/{len(planned)}] {row['source']} k={row['top_k']} "
            f"{row['allocator']}: Sharpe={result.metrics['sharpe']:.3f}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{row['backtest_hash']} {row['source']} {row['allocator']}: {exc}")

if failures:
    raise RuntimeError("Allocation sweep failures:\n" + "\n".join(failures))
print(f"Allocation surface complete in {(time.monotonic() - started):.1f}s")
if _plan is not None:
    _plan.require_complete()
    # 只有上方没有抛出任何异常的运行才能到达此处。原因见 `sweep_attestation_name`。
    _attestation = attest_sweep(_writable, _plan, _attempt, UPSTREAM_PLANS)
    print(f"Allocation plan {ALLOCATION_POPULATION} complete: {len(planned)} backtests")
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-compare-the-active-allocation-surface"></a>
#
# ## 3. 比较当前生效的配置范围
#
# 分析仅限于主要标签、覆盖度最大的预测集，以及上方推进的十个配置。其他标签或此前筛选流程累积的行不会进入这些汇总。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
alloc_comparison = explorer.compare_allocators(
    label=ALLOCATION_LABEL,
    prediction_hashes=selected_hashes,
).filter(pl.col("allocator").is_in(allocation_methods))
alloc_comparison

# %% [markdown]
# 表格将各配置器在所有预测与集中度组合上的平均 Sharpe，与其单个最高值并列。应结合两者阅读，而非单独看某一列：一个配置器可能平均值领先，而另一个拥有峰值；若组合数量很少，平均值也会因其中一个组合而变动。

# %%
plot_alloc = alloc_comparison.sort("avg_sharpe")
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
y = range(len(plot_alloc))
_ALLOCATOR_NAMES = {
    "inverse_vol": "Inverse volatility",
    "mvo_ledoit_wolf": "MVO (Ledoit-Wolf)",
    "hrp": "HRP",
}


def allocator_label(method: str) -> str:
    """`setup.yaml` 中已声明配置器的图表标签。"""
    return _ALLOCATOR_NAMES.get(method, method.replace("_", " ").capitalize())


labels = [allocator_label(name) for name in plot_alloc["allocator"].to_list()]
ax.barh(y, plot_alloc["avg_sharpe"], color=COLORS["blue"], alpha=0.82, label="Mean")
ax.scatter(plot_alloc["best_sharpe"], y, color=COLORS["amber"], s=48, zorder=3, label="Best")
ax.set_yticks(list(y), labels)
ax.set_xlabel("Annualized validation Sharpe")
ax.legend(frameon=False, loc="lower right")
add_message_title(
    ax,
    "Mean and peak Sharpe for each declared allocator",
    "Bars: mean across primary-label combinations; points: strongest single one",
)
show_with_alt(
    fig,
    "Horizontal bars of mean validation Sharpe for each allocator, ordered by that mean, with a "
    "separate marker for the allocator's best single configuration.",
)

# %% [markdown]
# <a id="4-inspect-the-leading-allocation"></a>
#
# ## 4. 检查领先的配置方案
#
# 表格保留 Sharpe 最高的行，后面的图则显示该结果是否依赖某一个集中度选择。**应将两者结合阅读。**若某行在一个 `top_k` 下领先、在下一个水平便消失，这说明结果是集中度造成的假象，而非该配置器适合此信号；扫描覆盖每个水平，正是为了让这一点可见，而非依赖假设。

# %%
top_rows = explorer.best(
    stage="allocation",
    top_n=10,
    label=ALLOCATION_LABEL,
    prediction_hashes=selected_hashes,
)
winner = explorer.inspect(top_rows["backtest_hash"][0])
winner_strategy = winner.spec["strategy"]
winner_allocator = winner_strategy["allocation"]["method"]
winner_top_k = winner_strategy["signal"]["top_k"]
baseline_sharpe = top_preds.filter(pl.col("prediction_hash") == winner.prediction_hash)["sharpe"][0]
allocation_delta = winner.metrics["sharpe"] - baseline_sharpe

print(
    f"Selected allocation: {winner.source}; allocator={winner_allocator}; "
    f"top_k={winner_top_k}; validation Sharpe={winner.metrics['sharpe']:.3f}"
)
print(f"Equal-weight baseline={baseline_sharpe:.3f}; allocation delta={allocation_delta:+.3f}")
top_rows.select("source", "prediction_hash", "sharpe", "cagr", "max_drawdown")

# %% [markdown]
# 此点估计以从完整配置扫描中选中该行为条件。若只对这条收益路径计算普通区间，就会忽略这一搜索过程；因此这里不将其报告为所选配置方案的不确定性。

# %% [markdown]
# 下方曲线考察配置结果是否取决于持有的标的数量。随着组合扩大而下降的 Sharpe，体现了横截面排名信号被稀释；若曲线平坦，则说明发挥作用的是配置器，而非集中度。

# %%
winner_curve = explorer.concentration_curve(winner.prediction_hash).filter(
    pl.col("allocator").is_in(allocation_methods)
)
palette = [
    COLORS["blue"],
    COLORS["amber"],
    COLORS["positive"],
    COLORS["copper"],
    COLORS["slate"],
    COLORS["neutral"],
][: len(allocation_methods)]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
for color, method in zip(palette, allocation_methods, strict=True):
    curve = winner_curve.filter(pl.col("allocator") == method).sort("top_k")
    ax.plot(
        curve["top_k"],
        curve["sharpe"],
        marker="o",
        linewidth=1.8,
        color=color,
        label=allocator_label(method),
    )
ax.axhline(baseline_sharpe, color=COLORS["neutral"], linestyle="--", linewidth=1.2)
ax.set_xticks(TOP_K_VALUES)
ax.set_xlabel("Selected stocks per rebalance")
ax.set_ylabel("Annualized validation Sharpe")
ax.legend(
    frameon=False,
    ncol=3,
    fontsize=8,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
)
add_message_title(
    ax,
    "How each allocator's Sharpe moves as the basket widens",
    f"Dashed line: equal-weight baseline Sharpe {baseline_sharpe:.3f}",
)
show_with_alt(
    fig,
    "One line per allocator of annualized validation Sharpe against the number of stocks selected "
    "per rebalance, with a dashed horizontal line at the equal-weight baseline.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **等权是基准，不是竞争者。**它是信号阶段自身的加权方式，因此不纳入配置器菜单；若它再次出现在菜单中，notebook 会抛出异常。此处每个 Sharpe 都与等权基准比较，而不是与其并列排名。
#
# 2. **配置器应跨集中度水平评估，而非只看一个水平。**按均值汇总的结果与逐 `top_k` 图回答不同问题：哪个配置器平均而言适合此信号，以及持有标的数量变化时领先项是否仍然成立。
#
# 3. **配置带来的增益应与该谱系自身的基准比较。**同一谱系的等权 Sharpe 与其最高配置 Sharpe 之间的差值，就是配置带来的贡献。比较时预测保持不变，从而将配置器的影响与信号本身区分开。
#
# 4. **已声明的配置器读取三种不同的信息。**分数加权读取点预测，`conformal_weighted` 读取预测区间宽度；逆波动率、风险平价、MVO 和 HRP 则按收益的某个矩进行加权。若 conformal 区间样本外覆盖不足——`13_model_analysis` 会测量这一点——只有按区间宽度配置的方式会继承这种校准偏差；因此应结合覆盖率阅读其结果，而非孤立看待。
#
# 5. **这些是当前成分股股票池上的筛选阶段结果**，因此带有幸存者偏差，不能证明存在样本外优势。此处没有触及留出集。
#
# **下一步：**[`16_risk_management`](16_risk_management.ipynb) 会在验证集领先谱系上计入交易摩擦。交易成本框架见第 18 章。
