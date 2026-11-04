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
# <a id="sp-500-equityoptions-backtest-and-signal-evaluation"></a>
#
# # 标普 500 股票与期权：回测与信号评估
#
# **第 16 章——策略模拟**
#
# 本 notebook 将验证集预测转化为仅做多的股票组合，并在每个标签自身的决策网格上运行——`decision.cadence_by_label` 将两个 10 日标签安排为双周调仓，而 5 日标签仍按周调仓——同时评估等权 top-$K$ 基准。解析后的调仓频率会在下方参数表中打印。期权衍生特征只作为预测输入；策略交易的是股票。
#
# **学习目标**
#
# - 通过随机信号冒烟测试，验证收盘时决策、下一开盘执行的流程；
# - 对主要标签扫描等权 top-5、top-10 和 top-20 组合；
# - 只对验证日期覆盖度可比的预测集进行排名；
# - 不打开留出集，解读 bootstrap 和选择调整后的不确定性。
#
# 第 1–2 节只登记尚缺失的主要标签基准。第 3 节为只读部分，评估注册表中已有的全部五个标签。
#
# **书中参考：**第 16 章，第 16.4–16.8 节
#
# **前置条件：**第 11–15 章已完成的验证集预测，以及案例研究协议 `config/setup.yaml`。

# %%
"""第 16 章：标普 500 股票与期权特征的回测和信号评估。"""

import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    OfficialPopulation,
    Study,
    attest_sweep,
    open_study,
    open_sweep_attempt,
    population_supersedes,
    predictions_identity,
    published_population_names_at,
    reuse_disclosure,
    sweep_plan_name,
)
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import (
    normalize_prediction_columns,
    run_backtest,
    run_plumbing_test,
)
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.notebook_render import selection_adjusted_leader_table
from case_studies.utils.registry import (
    backtest_dir,
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
# 0 表示使用 setup.yaml 中 backtest.sweep.top_k_grid 的最小 top_k 值。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 设为 True 后，即使已有完整的 backtest_hash，也会重新回测。
TOP_N_PREDICTIONS = None
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 设置与流程连通性测试
#
# 协议在周五收盘时生成信号，并在下一个可用开盘时提交订单，通常是周一。这样的事件顺序可避免周五收盘特征在同一根 bar 上成交。使用固定随机种子的随机信号运行，是一项流程连通性冒烟测试：它能发现引擎的重大偏差，但不能证明每项研究选择都没有偏差。

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求的参数及其解析结果
#
# 上方参数表示请求值；回测实际使用的解析值在此生成，并使用不同名称。将二者分开后，运行时可以同时打印两者，解析值也不会悄然覆盖产生它的请求值。优先级始终相同：注入的参数优先，否则使用案例研究自身的声明。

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
        entry_point="14_backtest",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_PREDICTIONS
    if TOP_N_PREDICTIONS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "signal")
)
BACKTEST_LABEL = LABEL or bt_config.primary_label

print(f"""Protocol term sheet
  Case study:    {CASE_STUDY_ID}
  Label:         {BACKTEST_LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence_for(BACKTEST_LABEL)}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID, BACKTEST_LABEL, split="validation", max_symbols=MAX_SYMBOLS
)
n_assets = prices["symbol"].n_unique()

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

# 此调用必须无条件执行，因为它本身就是可行性检查：若没有任何已声明的 k
# 符合 `n_assets`，就会抛出异常。此前该检查放在 `if TOP_K:` 的 `else` 分支中，
# 因此 papermill 传入 TOP_K 时，也跳过了检查和原本要提供的默认值。若 MAX_SYMBOLS: 3
# 且 TOP_K: 1，这会让 notebook 执行出 `6 predictions x 0 schemes` 的扫描，
# 不登记任何内容，却分析 fixture 已有的行（ml4t/agent-workspace#1084）。
_feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, BACKTEST_LABEL, n_assets)
PLUMBING_TOP_K = TOP_K if TOP_K else _feasible_top_k[0]
print(
    f"Price support: {len(prices):,} rows across {n_assets} historical symbols; "
    f"plumbing-test top-K={PLUMBING_TOP_K}"
)

# %%
strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    signal={
        "method": "score_weighted_top_k",
        "top_k": PLUMBING_TOP_K,
        "long_short": bt_config.long_short,
    },
    label=BACKTEST_LABEL,
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=PLUMBING_TOP_K,
        seed=SEED,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "PASS" if abs(random_sharpe) < 1.5 else "FAIL"
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]")

    if abs(random_sharpe) >= 1.5:
        print("WARNING: random signal produces non-trivial Sharpe; inspect the pipeline")
except ValueError as e:
    if "zero variance" in str(e).lower():
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)")
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-parametric-sweep"></a>
#
# ## 2. 参数扫描
#
# 通过与单一策略相同的 `run_backtest()` 函数，扫描主要标签下所有预测与集中度组合。扫描会保存每个非退化的预测结果；下方分析在候选项排名前，应用更严格的最大覆盖度资格规则。
#
# top-$K$ 网格在保持等权配置不变的同时隔离集中度影响。每周调仓的 top-5、top-10 和 top-20 组合可揭示，随着选中尾部范围扩大，排序信号是否仍然成立。

# %% [markdown]
# **模型群组不可变，注册表又会保留每一代，因此直接据此构造候选集会把退役成员和当前成员一起计入。**使用修正后的估计器重新拟合配置时，会发布取代旧快照的新快照；两者仍可读取，而注册表读取路径不会据此筛选——`case_studies/utils/registry/queries.py` 中没有出现 `supersed`。若不筛选，重新拟合配置的两代结果会作为分数近乎相同的独立候选进入排名，最终已发布的领先项所代表的不同策略数量会少于表面看起来的数量。
#
# `prediction_members_in_force` 就是这一筛选器，它分两步执行，因为单独任何一步都不够。它先合并每个名称当前发布的成员——`OfficialPopulation.one` 会解析名称链中未被后续代际取代的那一代；若链条分叉则拒绝继续，而不是猜测——然后再扣除这些名称已退役的成员。之所以需要扣除，是因为缩减运行或 preview 运行会冻结当日目录内容的独立快照，并永久以自己的名称维持生效；因此，仅做合并会通过仍列有旧成员的冻结名称，把已退役代际重新带回来。
#
# 注册表完全没有发布任何模型群组——例如测试夹具或读者的干净克隆——这与已发布的模型群组为空并非一回事；此时会跳过筛选器，而不是对空集合执行筛选。代码会在跳过时明确说明这一点；下方扫描因此以目录中的可采纳项为基础。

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
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="14_backtest")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
    # 保留这些信息供下方拒绝逻辑使用，因为拒绝时必须说明读取范围由什么限定。`_population_notes`
    # 报告覆盖缺口，而非哪些模型群组当前生效；等基准读取为空时，能解释这一情况的只有这些名称。
CURRENT_POPULATIONS = sorted(published_population_names_at(_study.root))
if CURRENT_MEMBERS is not None:
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=BACKTEST_LABEL,
    split=SPLIT,
# 若缺少这一处理，索引会解析到案例目录本身；即使本 notebook 其他部分都在读取 preview workspace，
# 它仍会指向 canonical 目录，因为该查询并未参与 `open_study` 执行的激活。
# 随后 preview 会报告 "No predictions found"，尽管其自己的注册表中保存着 247 条记录（截至 2026-09-06）。
    case_dir=CASE_DIR,
)
if CURRENT_MEMBERS is not None:
    pred_index = pred_index.filter(pl.col("prediction_hash").is_in(CURRENT_MEMBERS))

if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{BACKTEST_LABEL}/{SPLIT}"
    raise RuntimeError(msg)

if TOP_N > 0:
    pred_index = pred_index.head(TOP_N)

n_predictions = len(pred_index)
print(f"Predictions to sweep: {n_predictions}")
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
if ic_min is not None:
    print(f"  Fold-aggregate IC range: {ic_min:.4f} to {ic_max:.4f}")
else:
    print("  IC range: not yet computed")

# %%
entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, BACKTEST_LABEL, n_assets, long_short=bt_config.long_short
)
n_schemes = len(entry_schemes)

print(f"\nEntry schemes ({n_schemes}):")
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})")

total_backtests = n_predictions * n_schemes
print(
    f"\nTotal grid: {n_predictions} predictions × {n_schemes} schemes = {total_backtests} backtests"
)

# %% [markdown]
# 对每个预测集，内容寻址哈希用于识别注册表中已有的集中度变体。只需执行缺失的规格。


# %%
def _artifact_matches_prediction_window(backtest_hash, predictions):
    artifact = backtest_dir(CASE_STUDY_ID, backtest_hash) / "daily_returns.parquet"
    if not artifact.exists():
        return False
    expected = predictions.select(pl.col("timestamp").cast(pl.Date).unique().sort())
    observed = pl.read_parquet(artifact).select(pl.col("timestamp").cast(pl.Date).unique().sort())
    return observed.equals(expected)


def _planned_backtests(pred_row):
    """在执行前，为一个预测集确定本次扫描计划运行的所有回测。

    其身份由预测哈希和规格共同决定，因此无需读取任何预测 parquet，就能为整个网格命名。
    这使得计划可以在执行前发布，而不是执行后发布。
    """
    planned = []
    pred_hash = pred_row["prediction_hash"]
    for scheme in entry_schemes:
        signal = {
            "method": scheme["method"],
            "top_k": scheme.get("top_k", 20),
            "long_short": bt_config.long_short,
        }
        signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
        spec = build_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            prices=prices,
            traded_universe=TRADED_UNIVERSE,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
            chapter="ch16",
            signal=signal,
            label=BACKTEST_LABEL,
        )
        backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        planned.append(
            {
                "prediction_hash": pred_hash,
                "source": pred_row["source"],
                "scheme": scheme,
                "spec": spec,
                "backtest_hash": backtest_hash,
            }
        )
    return planned


# %% [markdown]
# 单一执行辅助函数让扫描单元格只关注编排。成功时返回内容哈希，失败时返回错误消息。


# %%
def _execute_one(pred_hash, spec, predictions, force_rebacktest):
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            pred_hash,
            spec,
            prices=prices,
            predictions=predictions,
            label=BACKTEST_LABEL,
            register=True,
            force_rebacktest=FORCE_REBACKTEST or force_rebacktest,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
    except Exception as exc:
        return None, str(exc)
    return result.backtest_hash, None


# %% [markdown]
# 进度计数包括缓存命中和新执行的组合。因此，注册表完整时，无需读取每个预测 parquet 就能快速完成。

# %% [markdown]
# 网格会在执行*之前*作为正式模型群组发布，并在执行后通过 `require_complete` 检查。若之后才记录计划，就没有意义：扫描中途停止时不会登记计划，之前较小且完整的计划仍继续生效，下游冻结步骤便会把中断误读为已完成运行。先发布计划后，中断扫描会留下一个当前计划，而其成员尚未全部登记；`require_complete` 会报告这一情况。
#
# 名称包含网格所针对的预测集，因此“这项基准是否已针对当前生效的预测运行”可以直接查询，而无需根据成员推断。覆盖度——每个已声明标签至少有一个可排名的基准——是最低要求，回答的是另一个问题：它能发现某个标签根本尚未开始，却无法发现网格只完成了一半。

# %%
planned_by_prediction = [
    (pred_row["prediction_hash"], _planned_backtests(pred_row))
    for pred_row in pred_index.iter_rows(named=True)
]
planned = [row for _, rows in planned_by_prediction for row in rows]
if len(planned) != total_backtests:
    raise RuntimeError(f"planned {len(planned)} backtests, expected {total_backtests}")

BASELINE_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, BACKTEST_LABEL, "signal", predictions_identity(CURRENT_MEMBERS)
)
        # 分别记录每个模型群组名称下，本次运行要退役的代际。网格扩大——增加条目方案
        # 或增大 `TOP_N`——会改变仍在生效名称下的模型群组，因此必须说明取代哪一个；
        # 拒绝信息会打印当前哈希。若注册表从未包含过该名称，该值便不存在；
        # 所有干净克隆和每个标签的首次运行都属于这种情况。
SUPERSEDES_BASELINE_POPULATIONS: dict[str, str] = {}

_plan = None
try:
    _writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="14_backtest")
    )
except PermissionError as exc:
    print(f"Not recording the baseline plan here: {exc}")
else:
        # `storage_root` 是本次运行写入的注册表，并不总等于 `root`：preview 的
        # `root` 仍是案例目录，而写入位置为 `<workspace>/.preview/<case>`。
        # canonical 运行无论是否指定 workspace，都会写入自身根目录。无论哪种情况，保护逻辑
        # 都会将其与上方扫描读取的目录比较；若运行从一个注册表读取，却把计划
        # 记录到另一个注册表，就会拒绝而非登记。
    if _writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"14 ran its sweep against {CASE_DIR} but opened a study writing to {_writable.storage_root(EXECUTION_TIER)}. "
            "Recording the plan there would describe a registry this run did not write."
        )
    if EXECUTION_TIER != "canonical":
        # `OfficialPopulation.create` 会调用 `_refuse_preview_activation`，这是正确的：
        # 模型群组是对案例研究所发布内容的持久声明，而 preview 会随 workspace 一并丢弃。
        # 下方扫描仍会执行并登记回测；跳过的是将这些回测登记为一个已发布名称。
        # `_plan` 保持为 None，下方 attestation 会检查这一点，因为研究根本不可写时
        # 也会出现相同状态。
        print(
            f"{EXECUTION_TIER} tier: the sweep executes and registers, and publishes no "
            f"official population under {BASELINE_POPULATION}."
        )
    else:
        _plan = OfficialPopulation.create(
            _writable,
            name=BASELINE_POPULATION,
            member_kind="backtest",
            members=[row["backtest_hash"] for row in planned],
            supersedes=population_supersedes(
                _writable,
                name=BASELINE_POPULATION,
                declared=SUPERSEDES_BASELINE_POPULATIONS.get(BASELINE_POPULATION),
            ),
        )
        # 在这里、任何成员执行之前打开，因此若运行中途失败，便会留下一个
        # 尚无 attestation 的尝试，freeze 会拒绝。为何记录按尝试而非按计划生成，见
        # `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_writable, _plan)
        print(
            f"Baseline plan {BASELINE_POPULATION}: {_plan.hash}, {len(planned)} planned, "
            f"attempt {_attempt}"
        )

# %%
t0 = time.time()
completed = failed = skipped = 0
failures: list[str] = []
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
print(f"Existing equal-weight baseline hashes in registry: {len(existing_hashes):,}")

for pred_hash, group in planned_by_prediction:
    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))
    for row in group:
        backtest_hash = row["backtest_hash"]
        is_registered = backtest_hash in existing_hashes
        if is_registered and _artifact_matches_prediction_window(backtest_hash, predictions):
            skipped += 1
            continue
        _, error = _execute_one(pred_hash, row["spec"], predictions, is_registered)
        if error:
            failed += 1
            failures.append(f"{backtest_hash} ({row['source']} / {row['scheme']['name']}): {error}")
            print(f"  FAILED {row['source']} / {row['scheme']['name']}: {error}")
        else:
            completed += 1
            existing_hashes.add(backtest_hash)

        processed = completed + failed + skipped
        if processed % 20 == 0 or processed == total_backtests:
            elapsed = time.time() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            print(f"  [{processed}/{total_backtests}] {rate:.1f} bt/s | failed: {failed}")

elapsed = time.time() - t0
print(f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(completed, skipped, failed)}")

# 若此处有成员失败，notebook 会停止，而不会只计数并打印。不能依赖下方的
# `require_complete` 捕获这类失败：某成员即使因其已登记制品与当前预测窗口不一致而失败，
# 仍是*已登记且内部完整的*回测，因此计划仍会通过，但纳入的行是在不同窗口上生成的。
# 这种状态会到达 freeze，并被封入不可变集合。上方会打印每项失败及其原因；
# 这些行确保运行不会在失败后继续。
if failures:
    raise RuntimeError(
        f"{len(failures)} of the {total_backtests} planned baseline backtests failed and the "
        "plan is not accepted. The causes are printed above. A failure whose backtest is "
        "already registered does not show up as an incomplete plan - the registered row is "
        "complete on its own terms - so it has to stop the run here or it reaches the freeze "
        "as a current result. `immutable backtest artifact conflict` means an artifact "
        "directory exists for an identity the registry does not hold: check for a "
        "`backtest_runs` row, and where there is none the directory is debris from an "
        "interrupted sweep and belongs in a quarantine directory, not in the way of the "
        f"re-run. First five: {failures[:5]}"
    )

if _plan is not None:
    _plan.require_complete()
# 到达此行本身就是要记录的声明：上方扫描只要有任何失败就会抛出异常，因此只有完整执行整个计划的运行才会有 attestation。
# 仅凭计划本身无法说明执行成功——某成员因过期的已登记制品而失败时，计划仍会标记为完成；
# 而 freeze 会在之后的另一个 notebook 中运行，无法看到上方抛出的异常。见
# `sweep_attestation_name`。
    _attestation = attest_sweep(_writable, _plan, _attempt)
    print(f"\nBaseline plan {BASELINE_POPULATION} complete: {len(planned)} backtests")
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-signal-evaluation"></a>
#
# ## 3. 信号评估
#
# 本节为**只读**。它评估注册表中全部五个标签，而上方的默认扫描只涵盖 `fwd_ret_5d`。只有当每个预测集在所属模型族和标签内达到最大验证日期覆盖度时，才具备资格。这样可以避免仅在较少日期上评分的检查点，在不同评估样本上胜出。
#
# 本 notebook 中的所有排名、区间和选择调整统计量都基于验证集计算；策略确定后，留出集仍可用于一次评估。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="eligible-leaders"></a>
#
# ### 符合资格的领先项
#
# 要求每个模型族和标签内具有最大的决策日期覆盖度，可在排名前剔除不完整的预测历史。排名第一的配置应从下表读取，而不在此预先点名：它取决于具体运行，并会随模型群组重新拟合而变化。本节关注的是整体形态——模型族之间是否存在差异，以及差异有多大——而非榜首行的身份。

# %%
all_baselines = explorer.best(
    stage="signal",
    top_n=9999,
    prediction_hashes=sorted(CURRENT_MEMBERS) if CURRENT_MEMBERS is not None else None,
)

    # 此处读取为空表示注册表状态，而不是可供汇总的结果。下方的除法是第一次使用该结果；
    # 若没有这项检查，错误会以 `ZeroDivisionError: division by zero` 的形式出现，
    # 看起来像分析代码缺陷——ml4t/agent-workspace#1086 所记录的正是这种情况。
    # 模型群组当前生效，成员已登记；其中没有任何成员有回测结果，只有计数能够说明这一点。
if CURRENT_MEMBERS is not None and all_baselines.is_empty():
    _signal_rows = explorer.specs("signal").height
    raise RuntimeError(
        f"The populations in force publish {len(CURRENT_MEMBERS):,} prediction sets and not "
        f"one of them carries a signal backtest, so there is no baseline to rank. "
        f"Populations: {', '.join(CURRENT_POPULATIONS) or '(none named)'}. "
        f"The registry holds {_signal_rows:,} signal backtest(s), all against prediction "
        f"sets outside the populations, so this is a population and a set of backtests "
        f"describing different generations rather than an empty registry. A fixture "
        f"generated through a stage earlier than the backtest stage produces exactly this: "
        f"the model notebooks declare the population and nothing goes on to backtest its "
        f"members (ml4t/agent-workspace#1086)."
    )

search_context = {
    "total": len(all_baselines),
    "median_sharpe": all_baselines["sharpe"].median(),
    "pct_positive": 100 * all_baselines.filter(pl.col("sharpe") > 0).height / len(all_baselines),
}
top = all_baselines.head(10)

top_k = [
    explorer.inspect(backtest_hash).spec["strategy"]["signal"]["top_k"]
    for backtest_hash in top["backtest_hash"]
]
top = top.with_columns(pl.Series("top_k", top_k, dtype=pl.Int64))

leader_predictions = normalize_prediction_columns(
    read_predictions(CASE_STUDY_ID, top["prediction_hash"][0])
)
print(
    f"Eligible baselines: {search_context['total']:,}; "
    f"median Sharpe: {search_context['median_sharpe']:.3f}; "
    f"positive: {search_context['pct_positive']:.1f}%"
)
print(
    f"Leader coverage: {leader_predictions['symbol'].n_unique()} symbols across "
    f"{leader_predictions['timestamp'].n_unique()} validation dates"
)

top.select(
    "source",
    "label",
    "top_k",
    pl.col("sharpe").round(3),
    pl.col("ic_mean_daily").round(4).alias("daily_ic"),
    pl.col("cagr").round(3),
    pl.col("max_drawdown").round(3),
)

# %% [markdown]
# 下游选择按标签分别进行，每个不同的模型配置只纳入一个检查点。主要标签保留自己的谱系：即使某配置在其他标签上的排名更高，也不会取代主要标签当前的领先配置，因为策略针对的是一个特定目标，而非扫描中最强的数字。

# %%
primary_advancing = resolve_best_predictions(
    CASE_STUDY_ID,
    BACKTEST_LABEL,
    split=SPLIT,
    top_n=10,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)
primary_advancing.select(
    "family",
    "config_name",
    "checkpoint_value",
    pl.col("sharpe").round(3),
)

# %% [markdown]
# <a id="family-dispersion-and-ic-translation"></a>
#
# ### 模型族离散度与 IC 对应关系
#
# 各模型族的 Sharpe 中位数集中在较窄区间内，而最大值分布更宽。因此，哪个模型族拥有单个配置中的最高值，并不像柱形看起来那样有力——发布 10 个检查点的模型族有 10 次机会取得最高值，而只发布 1 个检查点的模型族只有 1 次。在所有符合资格的基准中，按日合并的 IC 与组合 Sharpe 仅呈中等程度的秩相关。因此，即使已知模型的排序质量，集中度、换手和收益路径差异仍然重要。图中给出注册表当前记录的系数。

# %%
families = (
    all_baselines.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_q75=pl.col("sharpe").quantile(0.75),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
    )
    .sort("sharpe_median", descending=True)
)
ic_sharpe_rho = all_baselines.select(
    pl.corr("ic_mean_daily", "sharpe", method="spearman").alias("rho")
).item()

family_plot = families.sort("sharpe_median")
y_pos = list(range(family_plot.height))
family_labels = [name.replace("_", " ").title() for name in family_plot["family"]]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.barh(y_pos, family_plot["sharpe_median"], color=COLORS["blue"], label="Median")
ax.scatter(
    family_plot["sharpe_max"],
    y_pos,
    color=COLORS["amber"],
    marker="D",
    s=24,
    label="Maximum",
    zorder=3,
)
ax.set_yticks(y_pos, family_labels)
ax.set_xlabel("Validation Sharpe")
ax.set_ylabel("Model family")
zero_line(ax, axis="x")
ax.legend(frameon=False, loc="lower right")
add_message_title(
    ax,
    "Family medians sit close together; the maxima do not",
    "Median bars and maximum diamonds; eligible equal-weight baselines",
)
show_with_alt(
    fig,
    "Horizontal bars of each model family's median validation Sharpe, with a marker for that "
    "family's best single run.",
)

# %% [markdown]
# 同一评估视图也说明，预测诊断和组合诊断不能相互替代：在经过尾部筛选和交易机制作用后，相近的 IC 值会对应很宽的 Sharpe 区间。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.scatter(
    all_baselines["ic_mean_daily"],
    all_baselines["sharpe"],
    color=COLORS["blue"],
    alpha=0.35,
    s=12,
)
ax.scatter(
    top["ic_mean_daily"][0],
    top["sharpe"][0],
    color=COLORS["amber"],
    edgecolor=COLORS["blue"],
    s=45,
    zorder=3,
    label=f"leader: {top['family'][0]}/{top['config_name'][0]}",
)
zero_line(ax, axis="x")
zero_line(ax, axis="y")
ax.set_xlabel("Daily-pooled Spearman IC")
ax.set_ylabel("Validation Sharpe")
ax.legend(frameon=False, loc="lower right")
add_message_title(
    ax,
    "IC explains only part of Sharpe dispersion",
    f"Spearman rho = {ic_sharpe_rho:.3f}; {len(all_baselines):,} eligible baselines",
)
show_with_alt(
    fig,
    "Scatter of validation Sharpe against daily-pooled Spearman IC, one faint point per eligible "
    "baseline, with the leading configuration drawn larger and labelled.",
)

# %% [markdown]
# <a id="selection-adjusted-uncertainty"></a>
#
# ### 经选择调整的不确定性
#
# 单策略 bootstrap 检验每条收益路径的区间是否排除零。有效秩去偏 Sharpe 比率（DSR）还会考虑每个模型族和标签内测试过的相关变体：
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right].$$
#
# 应结合阅读这三列，因为它们回答不同问题。**区块 bootstrap Sharpe 区间**检验单条收益路径自身的区间是否排除零。**有效秩 DSR**检验将所属模型族和标签内尝试过的相关变体计入后，区间是否仍排除零；这一指标考虑了搜索过程。**PBO**衡量样本内领先项在样本外表现较差的频率；在只有两个验证折时，它的分辨率很低。这些诊断只能支持一个验证集候选项，不能构成样本外结论。
#
# **这三项中的两项来自 `cohort_metrics`，而本阶段不会填充这张表。**
# `selection_adjusted_leader_table` 会对该表执行 LEFT JOIN，因此在计算模型群组指标的阶段运行之前，`dsr_pvalue`、`k_variants` 和
# `pbo` 都会是 null。对于本案例研究，这一阶段由 `20_strategy_analysis` 通过 `compute_cohort_metrics` 执行。下方的保护逻辑会明确说明这一点，避免把三个空列打印得像是已经完成调整一样。

# %%
family_leaders = selection_adjusted_leader_table(
    CASE_STUDY_ID,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)
_adjustment_cols = ["dsr_pvalue", "k_variants", "pbo"]
_absent = [c for c in _adjustment_cols if family_leaders[c].null_count() == family_leaders.height]
if _absent:
    print(
        f"selection adjustment not available at this stage: {', '.join(_absent)} are entirely "
        f"null because cohort_metrics holds no rows for {CASE_STUDY_ID} yet. The bootstrap "
        "interval below stands on its own; the search-adjusted reading arrives with "
        "20_strategy_analysis."
    )
family_leaders.select(
    "family",
    "config_name",
    "label",
    pl.col("sharpe").round(3),
    pl.col("sharpe_ci95_lo").round(3).alias("ci_lo"),
    pl.col("sharpe_ci95_hi").round(3).alias("ci_hi"),
    *[pl.col(c).round(4) if c == "dsr_pvalue" else pl.col(c) for c in _adjustment_cols],
)

# %% [markdown]
# 区间图显示各模型族领先项在自身收益路径上是否排除零。这只是 bootstrap 结果；能收窄该区间的搜索调整，在此阶段不可用，正如下方保护逻辑所报告的那样。

# %%
leader_plot = family_leaders.sort("sharpe")
leader_labels = [family.replace("_", " ") for family in leader_plot["family"]]

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
for i, row in enumerate(leader_plot.iter_rows(named=True)):
    focal = row["family"] == "latent_factors"
    color = COLORS["amber"] if focal else COLORS["blue"]
    ax.errorbar(
        row["sharpe"],
        i,
        xerr=[
            [row["sharpe"] - row["sharpe_ci95_lo"]],
            [row["sharpe_ci95_hi"] - row["sharpe"]],
        ],
        fmt="o",
        color=color,
        capsize=3,
        markersize=5,
    )
ax.set_yticks(range(leader_plot.height), leader_labels)
ax.set_xlabel("Annualized validation Sharpe (95% block-bootstrap CI)")
ax.set_ylabel("Family leader")
zero_line(ax, axis="x")
add_message_title(
    ax,
    "Which family leaders clear zero on their own return path",
    "Best eligible equal-weight baseline per model family across five labels",
)
show_with_alt(
    fig,
    "One row per family leader, each an annualized validation Sharpe point with its 95% "
    "block-bootstrap interval drawn as a horizontal whisker.",
)

# %% [markdown]
# <a id="downstream-preview"></a>
#
# ### 下游预览
#
# 每一行都是同一预测集在该流程层中已登记的最强变体。**因此，这张表预览的是各层能够达到的结果，而非将收益归因于该层**：每一行都经过选择，所以从一层到下一层的提升混合了该层的贡献与从其变体中进行选择的贡献。只有将固定规格贯穿所有层，才能区分这两者；本表并未这样做。

# %%
stage_labels = {
    "signal": "equal-weight baseline",
    "allocation": "allocation",
    "cost_sensitivity": "cost sensitivity",
    "risk_overlay": "risk overlay",
}
best_pred = top["prediction_hash"][0]
progression = explorer.progression(best_pred)
progression.with_columns(
    pl.col("stage").replace_strict(stage_labels, default=pl.col("stage")).alias("pipeline_layer")
).select(
    "pipeline_layer",
    pl.col("sharpe").round(3),
    pl.col("cagr").round(3),
    pl.col("max_drawdown").round(3),
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先考虑覆盖度，再进行比较。**如果某预测集的验证日期少于其他预测集，就无法与它们直接比较；因此应在对 Sharpe 排名之前剔除不完整历史，而不是之后再处理。
#
# 2. **这里按验证集回测 Sharpe 进行选择。**上游没有按 IC 排名；每个模型的每个检查点都会进入本 notebook，能否推进取决于计入成本后的收益，而非秩相关。
#
# 3. **单独排除零的 Sharpe 尚未通过搜索调整。**有效秩 DSR 这一列会统计每个模型族和标签内尝试过的相关变体；旁边还会报告两折 PBO，但对这个样本而言过于粗略，无法支持任何方向的稳定性结论。
#
# 4. **每个标签保留自己的谱系。**主要标签的领先项从主要标签候选中选择；其他标签上的更高数值不会取代它。若把它们混在一起，就会在同一验证数据上同时选择标签和模型。
#
# 5. **IC 和 Sharpe 有关，但不能互换。**组合构建会重新排列 IC 排出的候选项，这正是将选择留到此处的原因。测得的系数见图，不在正文中写死。
#
# 6. **这里全部是当前成分股名单上的验证数据。**这些验证结果来自带有幸存者偏差的股票池，因此属于研究证据，而非前瞻性业绩估计。
#
# **下一步：**[`15_portfolio_management`](15_portfolio_management.ipynb) 会在每个标签自己的谱系内比较已声明的配置器。
