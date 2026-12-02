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
# <a id="nasdaq-100-microstructure-backtest--signal-evaluation"></a>
#
# # NASDAQ-100 微观结构：回测与信号评估
#
# **第 16 章——策略模拟**
#
# 本笔记本将第 11—15 章的模型输出转换为 NASDAQ-100 微观结构案例研究中的回测策略：在声明的 115 只股票中，有价格数据的 113 只每 15 分钟作出一次决策。
# 回测通过 **ml4t-backtest 引擎**运行，使用由 AlgoSeek TAQ 成交价格构造的 15 分钟 OHLCV bar；后续章节（第 17—19 章）也会使用相同数据来实施头寸级风险控制、
# 模拟真实执行并正确核算成本。
#
# 1. **管线检查**——验证引擎流水线不会产生虚假 alpha
# 2. **参数网格搜索**——测试所有（预测 × 信号方法）组合
# 3. **统计分析**——DSR、模型族比较、IC 与 Sharpe 的关系
#
# 第 1—2 节会生成新的回测结果并写入注册表。第 3 节只读——它通过 `BacktestExplorer` 查询注册表，
# 可以单独重跑，无需重新运行网格搜索。
#
# **书籍对应内容：**第 16 章第 16.4—16.8 节
#
# **前置要求：**本案例研究的模型训练（第 11—15 章）已完成。

# %%
"""第 16 章回测与信号评估——NASDAQ-100 微观结构案例研究。"""

import json
import sqlite3
import time

import polars as pl

from case_studies.research import (
    SUPERSEDES_LIVE,
    OfficialPopulation,
    open_study,
    population_supersedes,
    prediction_rows_at,
    published_population_names_at,
    reuse_disclosure,
    superseded_members_at,
)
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
from case_studies.utils.ensemble import (
    ensemble_training_spec,
    load_ensemble_declaration,
    mean_forecast,
    resolve_members,
)
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_hashes,
    excluded_families,
    prediction_members_in_force,
)
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
)
from case_studies.utils.registry.registration import (
    register_prediction_set,
    register_training_run,
)
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_signal_passes_for,
    get_top_k_values_for,
    get_top_n_predictions,
    get_universe_filters_for,
)
from utils.paths import get_case_study_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
SPLIT = "validation"
# 0 表示采用 setup.yaml 中 backtest.sweep.top_k_grid 的最小 top_k。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 即使已有完整的 backtest_hash，也可设为 True 强制重新回测
TOP_N_PREDICTIONS = None
# 0 表示使用所有可行入场方案；正数 N 表示仅保留前 N 个方案，从而让本笔记本的缩减运行可在几分钟内完成：
# `backtest.sweep.signal_nasdaq100` 会交叉组合两种选择方法、三个分位数、两个方向、三个槽位数量、两个持有窗口和两个信号退出阈值，
# 其中 42 个组合适用于此面板。2026-09-11 测得此面板单次回测需要 31.8 秒，因此单个预测集的完整 45 个方案约需 34 分钟。
# 这与第 16 章中的 `MAX_RISK_VARIANTS` 以及成本笔记本中的 `MAX_COST_POINTS` 是同一类调节项。
# 截断列表仍会保留规范等权方案（即 `signal_passes.baseline_schemes` 指定的方案），因此缩减运行仍能完成第一轮。
MAX_ENTRY_SCHEMES = 0
# 虽然下方代码不会读取这两个名称，它们仍须在此绑定：测试框架据此强制使用预览层级并提供工作区——
# `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会检查这一对参数。
# 若未声明，规范分支会在原位置重新生成产物，而 CI 检出目录没有生成产物所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 设置与管线检查
#
# 网格搜索前，先用不包含任何信息的信号检查运行机制。将预测替换为随机得分并运行同一引擎，不应产生盈利策略。
# 若产生盈利，收益就来自流水线而非信号——例如成交时点存在前视、联接未对齐，或成本模型没有实际收取成本。
#
# 这项检查是单侧的。随机交易每次调仓都要支付价差，却没有任何优势补偿，因此结果明显为负是预期情况，不是失败。
# 真正需要判为失败的是扣除成本后仍然盈利。

# %% [markdown]
# 在解析路径或读取注册表之前先打开 study。打开操作会激活一个根目录，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；
# 此后所有 `get_case_study_dir`、预测索引和注册表写入都根据该变量解析。若在此行之前绑定 `CASE_DIR`，
# 它会指向已发布的注册表，而网格搜索会写入工作区，二者互不相通：网格搜索找不到任何已注册结果，所有使用另一根目录下哈希的读取也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")

if not LABEL:
    LABEL = bt_config.primary_label

print(
    f"""=== Protocol Term Sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""",
    flush=True,
)
if excluded_families(CASE_STUDY_ID):
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns",
        flush=True,
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩小价格面板；在本次运行的规格中声明之前，这项缩减不会进入 `backtest_hash`：
# 同一预测集的缩减运行与完整运行会得到相同哈希，因此第二次运行会复用第一次的结果，缩减也就没有任何作用（ml4t/agent-workspace#911）。
# 在任何内容参与哈希前于此声明该参数，缩减运行便会获得独立身份；`run_backtest` 会检查价格面板是否符合声明，并据此缩减预测，
# 因此网格搜索会按声明的横截面排序，上方的 `n_assets` 也描述同一股票集合。完整运行不声明该参数，结果与此前逐字节相同。
# 缩减运行属于预览运行。规范层级会拒绝它，以免缩减结果进入书中数值所用的注册表，也避免两类结果在同一注册表中相互排名：
# `resolve_best_predictions` 会对某预测的所有回测取 MAX(sharpe)，在少数标的上得到的 Sharpe 可能会让一个配置排在全股票池结果之前。
# `us_equities_panel` 第 16—19 章已用同样方式拒绝此参数；`canonically_refused_parameters` 会从源码中读取这一拒绝规则，
# 因此规范测试夹具会移除该参数，而不是将笔记本传给一个会在首个单元报错的值。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
if TOP_K == 0:
    _feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
    if not _feasible_top_k:
        raise ValueError(
            f"top_k_grid for {LABEL!r} in {CASE_STUDY_ID} has no value < "
            f"n_assets={n_assets}; declare a feasible k in setup.yaml"
        )
    TOP_K = _feasible_top_k[0]
print(f"Prices: {len(prices):,} rows, {n_assets} assets; plumbing-test TOP_K={TOP_K}", flush=True)

# %%
strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    # 此处频率按标签设定（setup.yaml::decision.cadence_by_label）；若不指定，规格就会使用没有任何运行采用的默认值。
    label=LABEL,
    signal={
        "method": "score_weighted_top_k",
        "top_k": TOP_K,
        "long_short": bt_config.long_short,
    },
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "FAIL" if random_sharpe > 1.5 else "PASS"
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]", flush=True)

    if random_sharpe > 1.5:
        print("WARNING: Random signal produces positive Sharpe — investigate pipeline", flush=True)
    elif random_sharpe < -1.5:
        print(
            "NOTE: Strongly negative random Sharpe reflects turnover drag under quote-aware costs",
            flush=True,
        )
except ValueError as e:
    if "zero variance" in str(e).lower():
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)", flush=True)
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-the-signal-sweep"></a>
#
# ## 2. 信号网格搜索
#
# 下方每个预测与入场方案的组合都通过与单次回测相同的 `run_backtest()` 调用执行，因此网格搜索与单次回测不会产生不同实现。
#
# 网格搜索分两轮。第一轮在成本可行股票池上，以三种方式交易每个预测——对排名前 5、10、20 的标的等权配置；
# 本章最后采用的策略实际交易的正是这一股票池。第二轮选取第一轮得分最高的预测，在
# `backtest.sweep.signal_nasdaq100` 声明的槽位网格上测试不同入场机制的作用。
# 同一批预测还会在未经过成本筛选的股票池上运行相同的三种等权方案；第 3 节会读取这组未筛选结果。
#
# 对整个股票池排名是可行性分析所警示的朴素方法，此处保留它作为对照，而非主要网格。
# 这种排序往往会把最强观点放在面板中流动性最低的标的上；在当前调仓频率下，每个头寸都会反复买入并卖出。
#
# 网格搜索还区分了两个容易混淆的量：预测对横截面的排序能力，以及该排序引发了多少交易。
# 在排序质量相同的情况下，若预测得分在相邻 bar 间剧烈变化，产生的头寸变化就会多于得分平滑变化的预测。
# 这些变化的成本在此处计入，而不包含在任何得分中。

# %% [markdown]
# 若网格单元的身份已注册或已由本轮网格搜索排入队列，就会跳过该单元。两个方案可能解析到同一身份——回测由其计算内容定义，
# 而非方案所带的标签——若不检查已排队的身份，第一个方案会计算结果，第二个会复用缓存却仍被计作已完成工作，
# 最终网格搜索报告的回测数量就会多于注册表中的记录数。

# %%
pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=LABEL,
    split=SPLIT,
)
if not pred_index.is_empty():
    # 排除 causal_dml（不是交易信号）和合成集成预测——集成是第 4 节（第二阶段）引入的成本可行股票池构造，
    # 不属于全股票池基线搜索。
    pred_index = pred_index.filter(~pl.col("family").is_in(["causal_dml", "ensemble"]))

if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{LABEL}/{SPLIT}"
    raise RuntimeError(msg)

# `load_prediction_index` 回答“此注册表中有哪些预测”，并将是否可纳入的判断留给调用方。
# 回测要回答另一个问题——“应该交易什么”——这正是目录计算的那些纳入条件。
# 若缺少此筛选，网格搜索会使用官方模型总体不可能包含的行：运行会报告所有回测都完成且没有失败，但所解析的模型总体其实为空。
# 这不是迟来的失败，而是在错误的行上高调地宣告成功；要发现这一点，必须等整轮网格搜索结束。
# `complete` 是完整的纳入检验：目录要求记录具有当前身份才能被标记为完整；执行层级则由读取行时打开的注册表决定，而非通过比较某一列来判断。
# 在此处重复检查任一条件，都会拒绝预览运行自己的记录。
# 目录从 `CASE_DIR` 读取，即 `load_prediction_index` 刚读取的目录；此处不会打开 `Study`。
# 所有 `Study.open` 路径最终都会调用 `activate()`，这既会切换到与当前筛选不同的注册表，也会将笔记本后续操作——包括
# `run_backtest(register=True)` 的写入位置——重定向到激活后的根目录。
_catalog = prediction_rows_at(CASE_DIR)
# `complete` 并不判断某代是否已被取代，二者看起来相似，实则不同。产物和验证折指标齐全时，该行就是完整的；
# `identity_status == "current"` 只表示注册表仍理解它写入时使用的 schema。
# 模型笔记本重拟合后，这两个状态都不会变化：退役代次的行仍显示为完整且当前；若网格只按目录筛选，就会同时运行两个代次。
# 它不会报错，而会在两倍大小的模型总体上成功运行，并将混合结果写入所有下游回测。
#
# 2026-09-11 对此注册表的测量结果：存在一条代次取代关系，涉及名称
# `nasdaq100_microstructure-linear-validation-v1`。该名称的退役代次列出 61 个预测身份，而当前生效代次与之没有任何重叠，
# 因为重新拟合会改变所有哈希。这 61 个身份目前都不在目录中，因此此联接当前不会删除任何行；目录中的每一行都属于某个已声明模型总体。
#
# 如果重拟合同时将退役行从目录中移除，此筛选就会像线性模型重拟合那样不产生任何变化。
# 若某次重拟合将某代标为退役、却保留其行，这个筛选就会开始生效；此处并不保证每次重拟合属于哪种情况，
# 因此应保留这项联接，而非针对每次重拟合分别判断。
_retired = superseded_members_at(CASE_DIR)
_admissible = _catalog.filter(
    pl.col("complete") & ~pl.col("prediction_hash").is_in(list(_retired))
).select("prediction_hash")
_offered = len(pred_index)
_offered_hashes = set(pred_index["prediction_hash"])
pred_index = pred_index.join(_admissible, on="prediction_hash", how="inner")
if pred_index.is_empty():
    msg = (
        f"{_offered} prediction sets exist for {CASE_STUDY_ID}/{LABEL}/{SPLIT} but none is "
        "admissible. Either every row is missing an artifact or a fold metric, or carries an "
        "identity this schema version no longer recognises; or every row belongs to a "
        f"generation its own name has moved past ({len(_retired)} identities in this registry "
        "are retired that way). Backtesting them would produce a full sweep over a population "
        "that cannot be official. Re-run the model notebooks on the research interface first."
    )
    raise RuntimeError(msg)
if len(pred_index) < _offered:
    # 检查了两个条件，且它们需要不同处理，因此分开计数：不完整的行需要完成其拟合，被取代的行则无需处理——
    # 它属于退役代次，网格搜索应将其排除。优先报告代次取代，因为它本身就决定该行的状态；补齐退役行也不会让它重新纳入。
    _dropped = _offered_hashes - set(pred_index["prediction_hash"])
    _dropped_superseded = len(_dropped & _retired)
    print(
        f"  Excluded {len(_dropped)} of {_offered} prediction sets: "
        f"{len(_dropped) - _dropped_superseded} not complete, "
        f"{_dropped_superseded} superseded by a later generation of their own population",
        flush=True,
    )

# 成员资格检查放在此处，而非与上方排除检查并列，原因有二，且很容易弄错。
# 可纳入性拒绝必须仍然可触发：若目录筛选后股票池为空，应报出不完整和已被取代的错误，而非报告为空池未发布。
# 此外，上方的 `_dropped` 会通过减去保留行来分拆两类排除计数；若先做成员筛选，被成员筛选删除的记录就会被误计为不完整。
#
# 成员资格与上方的排除条件检查的是不同集合；此前这段网格搜索使用的是较宽松的检查（ml4t/agent-workspace#1088）。
# “未退役”会纳入从未被任何模型总体列出的预测——案例研究从未发布的实验结果不会被任何总体取代——而“已发布”则不会。
# `published_members_at` 会直接减去退役集合，因此这绝不是更宽松的检查；
# 它与 `sp500_equity_option_analytics/14_backtest:292` 已采用的方式相同，九个案例使用不同规则正是需要消除的问题，即便结果恰好相同也如此。
#
# 在发布资格这一问题上，两种规则在此处得出的结果相同——注册表发布并保存了 784 套预测——但不要因此认为筛选没有作用。
# 在 2026-09-13 的规范运行中，筛选分两步缩小了股票池，且两步都排除了记录：
#
#     784 个成员中有 220 个被排除，因为其横截面覆盖率低于对应特征面板所提供的覆盖率
#     当前生效模型总体中有 564 套预测
#     另有 80 套预测在此标签上完整且未退役，但未由任何当前生效模型总体发布，因此被排除
#     最终搜索了 162 个预测
#
# 首个被点名排除的是一套 `deep_learning/lstm_h64` 预测，其覆盖的（实体、交易时段）组合仅占输入面板可提供组合的 81.2%。
# 若没有此筛选，上一轮网格搜索进入第二轮的八项会包括四个覆盖率为 67.4% 的 `nlinear` 检查点，
# 以及四套 L1 线性常数预测——在 8,006,995 行中仅有两个不同的预测值。
# 因此，其 360 个机制回测中有 180 个会对完全无法排序的预测执行 45 种入场方案的网格。
#
# `None` 表示注册表没有声明任何模型总体——例如测试夹具或干净克隆——因此没有可供筛选的对象。
# 这种情况下会保持未限定状态，而不是缩减为空；这正是 `prediction_members_in_force` 返回 `None` 所表示的含义。
#
# 该检查很慢，而且过程不会打印进度：它会打开每个已发布成员的产物以检查标的覆盖率；在此注册表中，这意味着读取 784 个 parquet 文件，共 94.3 GB。
# 2026-09-13 的规范运行测得，网格搜索首次回测前耗时 **8,608 秒——2 小时 23 分钟，每个成员 11.0 秒**；
# 由于此单元中的打印操作都要等调用返回后才执行，等待期间不会显示任何内容。这是检查本身的耗时，并非程序卡住；在这里说明，是为了让下次看到日志静默的读者知道原因。
# 该检查也不区分标签：无论调用者正在搜索什么标签，它都会检查所有已发布成员的覆盖率，因此其中三分之二的读取对应本次运行不会触及的标签。
# 若要将范围限制为调用者可处理的候选项，需要修改共享辅助函数，而非本笔记本，因此这里只说明这一点，不在此处实现。
_members, _population_notes = prediction_members_in_force(study, CASE_DIR)
for _note in _population_notes:
    print(f"  {_note}", flush=True)
if _members is not None:
    print(f"  {len(_members):,} prediction sets in the populations in force", flush=True)
    _before_membership = set(pred_index["prediction_hash"])
    pred_index = pred_index.filter(pl.col("prediction_hash").is_in(list(_members)))
    _unpublished = _before_membership - set(pred_index["prediction_hash"])
    if _unpublished:
        print(
            f"  Excluded {len(_unpublished)} further prediction sets that are complete and "
            "not retired but that no population in force publishes",
            flush=True,
        )
    if pred_index.is_empty():
        msg = (
            f"{len(_before_membership)} prediction sets for {CASE_STUDY_ID}/{LABEL}/{SPLIT} "
            "are complete and not retired, and no population in force publishes any of "
            f"them. The registry publishes {len(_members):,} prediction identities under "
            f"{len(published_population_names_at(CASE_DIR))} population names; this label's "
            "rows are in none of them, so the model notebook that wrote them registered "
            "them outside the population mechanism. Re-run it before sweeping."
        )
        raise RuntimeError(msg)

# 此处保存网格搜索有权使用的预测池：应用上方的成员资格和覆盖率筛选之后、下方预览截断之前。
# 集成模型读取此集合，而不是目录级的 `_admissible`；后者只表示“完整且未退役”，早于上方两项筛选。
# 必须在截断前保存，因为 `TOP_N_PREDICTIONS` 缩小的是预览运行*搜索*的范围，而非案例研究获准纳入平均的成员范围。
SWEPT_POOL = set(pred_index["prediction_hash"])

if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

n_predictions = len(pred_index)
print(f"Predictions to sweep: {n_predictions}", flush=True)
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
print(
    f"  IC range: {ic_min:.4f} — {ic_max:.4f}"
    if ic_min is not None
    else "  IC range: not yet computed",
    flush=True,
)

# %%
# 当问题是 setup.yaml 声明了什么、而不是本面板能交易什么时，将此值作为横截面宽度传入：
# 它高于本处网格声明的所有集中度，因此 `get_entry_schemes_for` 不会因可行性而删除方案，并会返回所有声明名称。
NO_FEASIBILITY_LIMIT = 1_000_000

entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
if MAX_ENTRY_SCHEMES:
    entry_schemes = entry_schemes[:MAX_ENTRY_SCHEMES]

# 股票池这一维，以及各方案如何与其不同取值交叉组合。
#
# 此处 `backtest.sweep.universe_filter` 声明使用 `cost_feasible`，`universe.cost_feasible` 指定了
# `apply_universe_filter` 要限制到的 50 只验证标的和 50 只留出标的。本笔记本此前没有读取这两项：
# 所有已注册规格都省略了 `signal.universe_filter`，因此 `BacktestExplorer` 将它们全部默认为“full”。
# 第一阶段靠这个偶然情况正常运行，而两个按声明值读取股票池的读者却什么也没有得到——下方第 4 节输出空表并以 0 退出，
# `17_costs` 没有定价结果也以 0 退出，只有 `20_strategy_analysis` 报错。2026-09-09 测得：注册了 202 条信号回测，0 条带有该键。
_declared_universes = [u for u in get_universe_filters_for(CASE_STUDY_ID) if u]
universe_filters: list[str | None] = [None, *_declared_universes]

# 网格按两轮遍历，由 `backtest.sweep.signal_passes` 声明。
#
# 此单元过去会将每个预测、每个方案和每个股票池全部交叉组合；在本案例中，就是 741 套预测 × 117 个方案 × 2 个股票池，
# 共 173,394 次回测。2026-09-11 测得该面板单次回测需要 31.8 秒，因此完整交叉组合约需 1,500 小时。
# 本书其他案例研究中，声明的入场方案都不超过四种，且每个案例只声明一个股票池。
#
# 第一轮在载体交易的股票池上使用三种等权集中度，筛选值得研究的预测。第二轮考察入场机制对这些预测的影响，
# 但只纳入第一轮排名最高的预测。两个问题的搜索规模不同；此前一次完整交叉组合却按规模较大者的宽度回答了二者。
_passes = get_signal_passes_for(CASE_STUDY_ID)
_by_name = {s["name"]: s for s in entry_schemes}

if _passes is None:
    # 未声明计划时，运行完整交叉组合；本书其他案例研究都采用此方式。
    baseline_arms = [(s, u) for u in universe_filters for s in entry_schemes]
    mechanism_arms: list[tuple[dict, str | None]] = []
    mechanism_top_n = 0
else:
# `baseline_schemes` 中的名称可能因两种原因缺失，其中只有一种是错误。`get_entry_schemes_for` 会删除横截面无法实现的集中度，
# 因此任何比声明网格更窄的运行都会按构造丢失部分名称。CI 夹具对 12 只股票进行多空交易，而多空选择需要 2k 个不同标的，
# 因此 `ew_top5` 在此可行，`ew_top10` 和 `ew_top20` 均不可行——在 n_assets=12 时调用此函数，
# 可以精确复现该运行的方案列表。若某个名称在任意横截面宽度下都不会由已声明网格生成，则是 setup.yaml 中的拼写错误。
    #
# 移除可行性限制后再次调用同一函数，就能区分这两种情况，而无需在其他位置重复说明方案的命名规则。
# 此前使用 `MAX_ENTRY_SCHEMES` 进行检查，但它回答的是另一个问题——它只是若干缩减参数之一，而夹具运行到此处时该参数未设置——
# 因此，在面板缩小时，即使配置正确，也会误报拼写错误。
    _declared_names = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY_ID,
            LABEL,
            NO_FEASIBILITY_LIMIT,
            long_short=bt_config.long_short,
            ranked_width=NO_FEASIBILITY_LIMIT,
        )
    }
    _undeclared = [n for n in _passes["baseline_schemes"] if n not in _declared_names]
    if _undeclared:
        msg = (
            f"backtest.sweep.signal_passes.baseline_schemes names {_undeclared}, which "
            f"get_entry_schemes_for does not produce for {LABEL} at any cross-section width. "
            f"Names the declared grids do produce: {sorted(_declared_names)[:8]}"
        )
        raise KeyError(msg)
    _baseline_names = [n for n in _passes["baseline_schemes"] if n in _by_name]
    if not _baseline_names:
# 所有声明的基线集中度都超过了本次运行可以排序的范围。第一轮会因此不搜索任何内容、不产生排名，却报告运行完成；
# 上方检查过去只是偶然捕获了这一失败情形。
        msg = (
            f"none of backtest.sweep.signal_passes.baseline_schemes "
            f"{_passes['baseline_schemes']} is feasible for {LABEL} on this run: "
            f"{n_assets} assets in the price panel, long_short={bt_config.long_short}, and "
            f"every declared concentration needs more names than that leaves. Declare a "
            f"smaller concentration, or widen the panel and the fitting stages together."
        )
        raise RuntimeError(msg)
    baseline_arms = [(_by_name[n], _passes["baseline_universe"]) for n in _baseline_names]
    mechanism_arms = [
        (s, _passes["baseline_universe"]) for s in entry_schemes if s["name"] not in _baseline_names
    ]
# 参考股票池只包含规范集中度。第 17 章的成本笔记本用它与筛选股票池进行全量—筛选后对照；
# 下方第一阶段也用它生成未筛选基线。它不是第二份网格搜索。
    mechanism_arms += [
        (_by_name[n], _passes["reference_universe"])
        for n in _passes["reference_schemes"]
        if n in _by_name
    ]
    mechanism_top_n = _passes["mechanism_top_n"]

print(f"\nEntry schemes ({len(entry_schemes)}):", flush=True)
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})", flush=True)
print(
    "Universes: " + ", ".join("full" if u is None else str(u) for u in universe_filters),
    flush=True,
)

n_pass2_predictions = min(mechanism_top_n, n_predictions) if mechanism_arms else 0
n_pass1 = n_predictions * len(baseline_arms)
n_pass2 = n_pass2_predictions * len(mechanism_arms)
total_backtests = n_pass1 + n_pass2
print(
    f"\nPass 1 (baseline): {n_predictions} predictions × {len(baseline_arms)} arms "
    f"= {n_pass1} backtests",
    flush=True,
)
print(
    f"Pass 2 (mechanism): top {n_pass2_predictions} by pass-1 Sharpe × "
    f"{len(mechanism_arms)} arms = {n_pass2} backtests",
    flush=True,
)
print(f"Total grid: {total_backtests} backtests", flush=True)

# %%
t0 = time.time()
tally = {"completed": 0, "skipped": 0, "failed": 0}
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
# 已注册的身份，以及本轮网格搜索已排入队列的身份。二者都意味着“运行此网格单元不会新增结果”，跳过检查需要的正是这一点。
planned = set(existing_hashes)
print(f"Existing signal-stage hashes in registry: {len(existing_hashes):,}", flush=True)


def run_arms(rows, arms, pass_name):
    """运行一轮：将 `arms` 中的每个方案应用于 `rows` 中的每项预测。

    两轮使用同一循环逻辑，区别只在于传入的预测和方案。若某轮没有方案，则返回空结果而不报错：
    预览运行可能会截断方案列表，因此第二轮合法地可能为空。
    """
    out = []
    n_cells = len(rows) * len(arms)
    if not n_cells:
        print(f"\n{pass_name}: no grid cells", flush=True)
        return out
    print(
        f"\n{pass_name}: {len(rows)} predictions × {len(arms)} arms = {n_cells} cells", flush=True
    )

    for i, pred_row in enumerate(rows.iter_rows(named=True)):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        ic_mean = pred_row["ic_mean"]

        pending_schemes = []

        for j, (scheme, universe) in enumerate(arms):
            idx = i * len(arms) + j + 1

            signal = {
                "method": scheme["method"],
                "top_k": scheme.get("top_k", 20),
                "long_short": bt_config.long_short,
            }
            signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
            # 仅当声明了筛选器时才写入。规格中的 `None` 与缺少该键不同：它会改变此维度出现之前注册的所有记录的
            # `backtest_hash`；因此 `get_universe_filters_for` 会将 "full" 和 "none" 统一规范化为 None。
            if universe is not None:
                signal["universe_filter"] = universe
            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch16",
                label=LABEL,
                signal=signal,
            )
            backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))

            if backtest_hash in planned:
                # 记录跳过项，而不只是计数。被跳过的网格单元属于本轮，其结果已在注册表中；
                # 第二轮要根据第一轮的单元排名，而不是根据本次调用碰巧计算的子集排名。
                tally["skipped"] += 1
                out.append(
                    {
                        "prediction_hash": pred_hash,
                        "source": source,
                        "family": pred_row["family"],
                        "config_name": pred_row["config_name"],
                        "ic_mean": ic_mean,
                        "signal_method": scheme["name"],
                        "universe": "full" if universe is None else universe,
                        "pass": pass_name,
                        "backtest_hash": backtest_hash,
                        "ran": False,
                        # 被跳过单元的指标在注册表中，而非此处；`out` 中两类记录必须共用同一 schema，polars 才能将它们构成一个框架。
                        "sharpe": None,
                        "total_return": None,
                        "max_drawdown": None,
                        "cagr": None,
                        "volatility": None,
                        "num_trades": None,
                        "failure": None,
                    }
                )
                continue
            planned.add(backtest_hash)
            pending_schemes.append((idx, scheme, universe, spec))

        if not pending_schemes:
            continue

        predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))

        for idx, scheme, universe, spec in pending_schemes:
            record = {
                "prediction_hash": pred_hash,
                "source": source,
                "ic_mean": ic_mean,
                "family": pred_row["family"],
                "config_name": pred_row["config_name"],
                "signal_method": scheme["name"],
                "universe": "full" if universe is None else universe,
                "pass": pass_name,
                "ran": True,
            }
            try:
                result = run_backtest(
                    CASE_STUDY_ID,
                    pred_hash,
                    spec,
                    prices=prices,
                    predictions=predictions,
                    label=LABEL,
                    register=True,
                    force_rebacktest=FORCE_REBACKTEST,
                    initial_cash=bt_config.initial_cash,
                    calendar=bt_config.calendar,
                )
                record.update(
                    backtest_hash=result.backtest_hash,
                    sharpe=result.metrics["sharpe"],
                    total_return=result.metrics["total_return"],
                    max_drawdown=result.metrics["max_drawdown"],
                    cagr=result.metrics.get("cagr", 0.0),
                    volatility=result.metrics.get("volatility", 0.0),
                    num_trades=result.metrics["num_trades"],
                    failure=None,
                )
                tally["completed"] += 1
                if result.backtest_hash:
                    existing_hashes.add(result.backtest_hash)
                    planned.add(result.backtest_hash)
            except Exception as exc:  # noqa: BLE001 - 单个网格单元的异常不能终止整个搜索
                # 说明异常类型和发生的单元。只计数而不展开日志，会掩盖 360 个第二轮单元中有 144 个在 `fwd_ret_5m` 上失败的情况：
                # 整个运行仍以 0 退出，标签覆盖报告也显示正常。失败单元都是恒定预测遇到无法对其排序的槽位方案，结束时却没有任何说明。
                # `record` 已包含模型族、配置和方案，因此消息可以指出具体单元，而不只是异常类型。
                tally["failed"] += 1
                print(
                    f"  FAILED [{idx}/{n_cells}] {record['family']}/{record['config_name']} "
                    f"{record['signal_method']} on {record['universe']} "
                    f"(pred {pred_hash[:12]}): {type(exc).__name__}: {exc}",
                    flush=True,
                )
                record.update(
                    backtest_hash=None,
                    sharpe=None,
                    total_return=None,
                    max_drawdown=None,
                    cagr=None,
                    volatility=None,
                    num_trades=None,
                    failure=f"{type(exc).__name__}: {exc}",
                )
            out.append(record)

            if idx % 20 == 0 or idx == n_cells:
                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed > 0 else 0
                print(
                    f"  [{idx}/{n_cells}] {elapsed:.0f}s ({rate:.1f} bt/s) | "
                    f"completed: {tally['completed']} skipped: {tally['skipped']} "
                    f"failed: {tally['failed']}",
                    flush=True,
                )
    return out


baseline_results = run_arms(pred_index, baseline_arms, "Pass 1 (baseline)")

# %% [markdown]
# <a id="which-predictions-pass-2-studies"></a>
#
# ### 哪些预测进入第二轮
#
# 机制网格只对第一轮得分最高的预测运行，不包含其他预测。排序依据是第一轮验证集 Sharpe。
#
# 排序依据不是信息系数。`load_prediction_index` 返回的行按 `ic_mean` 降序排列，因此直接取表头——这正是
# `top_n_predictions.signal` 会做的事——会让秩相关决定哪些模型能进入回测。
# 若两个预测排序质量相同，但换手率不同，秩相关与实际交易结果就会不同；本章讨论的正是这个问题。
# 因此，书中每个案例研究都声明 `signal: 0`。
#
# 这种设计仍会继承第一轮自身的任意性：三个等权集中度只是交易预测的一种方式，因此适合槽位机制、却不适合等权方案的预测无法进入第二轮。
# 这是两轮设计本身的特点，而非此特定网格的问题，也是未运行所有组合交叉项所付出的代价。

# %%
# Sharpe 从注册表读取，而非从 `baseline_results` 读取，尽管第一轮刚刚生成了两者。
# 若某单元的身份已注册，就会跳过而不重跑——这是网格搜索可以恢复执行的原因——而被跳过的单元不会为本次调用生成指标。
# 因此，如果按本次调用实际计算的结果排名，排名对象会取决于第一轮还剩下什么工作：首次运行时是完整第一轮，中断后是部分结果，
# 已完成搜索的再次运行则为空；这会悄然改变选择结果，或使结果为空。无论哪种情况，注册表中都保留了所有第一轮单元的结果。
#
# 此处显式规定 schema，并仅使用两个哈希字段，而不直接用完整记录构造框架。`pl.DataFrame` 会根据前 100 行推断 schema；
# 被跳过记录的指标列全为 null。若运行跳过前 100 个单元后才计算一个单元，就会把浮点值写入推断为 Null 的列，并在构造阶段失败——
# 甚至还没执行用于丢弃这些列的 `.select`。恢复长时间网格搜索时正会出现这种记录顺序。
_cells = pl.DataFrame(
    [
        {"prediction_hash": r["prediction_hash"], "backtest_hash": r["backtest_hash"]}
        for r in baseline_results
    ],
    schema={"prediction_hash": pl.String, "backtest_hash": pl.String},
    orient="row",
).drop_nulls()
pass2_index = pred_index.head(0)
if mechanism_arms and not _cells.is_empty():
    _conn = sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db"))
    _metrics = pl.read_database(
        "SELECT backtest_hash, sharpe FROM backtest_metrics",
        connection=_conn,
        schema_overrides={"sharpe": pl.Float64},
    )
    _conn.close()
    # 此处仅检查 `drop_nulls` 就足够，前提是 Sharpe 经过 SQLite。破产路径会为每项排名指标写入 `float("nan")`
    # （`backtest_runner.RUIN_UNRANKABLE_METRICS`）；若将 NaN 读回 polars，它会通过 `drop_nulls`，
    # 并在 `descending=True` 排序时排在所有有限 Sharpe 之前，导致破产策略占据第二轮名额。
    # SQLite 不保存 NaN，而是将其存为 NULL，因此空值检查足够。若得分不是从注册表读取，此处还需要检查 `is_finite`。
    _scored = _cells.join(_metrics, on="backtest_hash", how="inner").drop_nulls("sharpe")
    if not _scored.is_empty():
        _ranked = (
            _scored.group_by("prediction_hash")
            .agg(best_sharpe=pl.col("sharpe").max())
            .sort("best_sharpe", descending=True)
            .head(mechanism_top_n)
        )
        pass2_index = pred_index.join(
            _ranked.select("prediction_hash"), on="prediction_hash", how="inner"
        )
        print(
            _ranked.join(
                pred_index.select("prediction_hash", "source", "family"),
                on="prediction_hash",
                how="left",
            ).select("source", "family", "best_sharpe")
        )

if mechanism_arms and pass2_index.is_empty():
    # 第一轮没有为任何单元注册指标，因此第二轮无内容可选；若不检查，网格搜索就会在空框架上运行并报告成功。
    msg = (
        f"pass 1 ran {len(_cells)} grid cells for {LABEL} and the registry holds a Sharpe "
        "for none of them, so the mechanism grid has nothing to select. Either every "
        "pass-1 backtest failed, or the metrics were written to a different registry than "
        f"{CASE_DIR / 'run_log' / 'registry.db'}."
    )
    raise RuntimeError(msg)

# %%
mechanism_results = run_arms(pass2_index, mechanism_arms, "Pass 2 (mechanism)")
results = baseline_results + mechanism_results

elapsed = time.time() - t0
completed, skipped, failed = tally["completed"], tally["skipped"], tally["failed"]
print(
    f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(completed, skipped, failed)}",
    flush=True,
)

# %% [markdown]
# <a id="3-full-universe-signal-evaluation-act-1"></a>
#
# ## 3. 全股票池信号评估（第一阶段）
#
# 本节**只读**——它通过 `BacktestExplorer` 查询注册表，并读取未经过成本可行性筛选的记录。成本可行股票池的结果载体见第 4 节。
#
# 本节读取第二轮中未筛选的部分：对第一轮排名最高的预测等权交易前 5、10、20 个标的，并允许面板中的所有标的入选。
# 这些记录不含槽位机制——该机制只在筛选后的股票池上运行——因此本节比较的是不同集中度和不同模型族在同一入场规则下的表现，
# 而非不同入场规则。入场规则的比较见第 4 节。
#
# 将未筛选方案与筛选方案对照，才能把成本筛选变成经测量的决策，而非预先声明的选择：两边使用相同预测和相同的三种交易方式，唯一差别是是否施加约束。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# 第一阶段限定在全股票池。成本可行载体的行（universe_filter == "cost_feasible"）在第 4 节分析。
all_signal = explorer.best(stage="signal", top_n=99999)
full_signal = all_signal.filter(pl.col("universe_filter") == "full")
print(
    f"Full-universe signal backtests: {full_signal.height:,} "
    f"(of {all_signal.height:,} total signal-stage rows)"
)

# %% [markdown]
# <a id="what-turnover-does-to-the-same-ordering"></a>
#
# ### 相同排序在不同换手率下的结果
#
# 两种入场方案对同一排序引发的交易量不同。等权 top-k 会在每个决策时点重新排序并调仓，因此任何越过截点的标的都会被卖出，另一个标的则买入。
# 槽位机制持有固定数量的头寸，只有候选标的得分高于它将替代的现有头寸时才进行替换；只要现有头寸仍有竞争力，就继续持有。
#
# 在相同预测上比较二者，可以将换手成本与排序质量区分开来，因为唯一变化的是交易规则。
# 下方按方法汇总结果分布，而不是只给每种方法一个数字：在如此大的网格中，极端配置最可能反映噪声，中位数更能代表该方法本身。

# %%
method_split = (
    full_signal.group_by("signal_method")
    .agg(
        n=pl.len(),
        pos_frac=(pl.col("sharpe") > 0).mean().round(3),
        sharpe_max=pl.col("sharpe").max().round(2),
        sharpe_median=pl.col("sharpe").median().round(2),
    )
    .sort("n", descending=True)
)
print(method_split)

# %% [markdown]
# <a id="the-strongest-validation-configurations"></a>
#
# ### 验证集表现最强的配置
#
# 表中列出网格搜索中得分最高的配置，供流水线后续的样本外测试使用。解读这张表时有两点需要注意。
#
# 这是大网格中的排名前列，因此这些配置最适合当前验证窗口，其中一部分表现来自偶然。网格越大，排名靠前的结果中偶然因素就越多。
#
# 此处不会进行模型选择。后续配置会按照策略分析笔记本中的规则选出一次，并且只在留出集上测试一次。

# %%
top = full_signal.sort("sharpe", descending=True).head(10)
print(top.select("source", "signal_method", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="model-family-comparison-across-the-universe"></a>
#
# ### 全股票池上的模型族比较
#
# 按生成每个预测的模型族对网格结果分组，可以考察该模型族的排序质量能否转化为交易结果。
#
# 二者不一定一致，原因在于换手率。如果模型得分在决策时点之间跳变，即使横截面排序良好，策略表现仍可能很差，
# 因为每次跳变都意味着交易，而每笔交易都要支付价差。在排序质量相同的情况下，离散得分（如根据预测类别成员关系得到的得分）
# 会阶跃式变化，比连续得分引发更多交易。

# %%
families = (
    full_signal.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_median=pl.col("sharpe").median(),
    )
    .sort("sharpe_max", descending=True)
)
print(families)

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sharpe 分布直方图（全股票池）
if not full_signal.is_empty():
    axes[0].hist(full_signal["sharpe"].to_numpy(), bins=30, edgecolor="white")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Sharpe Ratio")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Full-Universe Sweep: Turnover Drives the Sharpe Distribution")

    # IC 与 Sharpe 的关系
    axes[1].scatter(
        full_signal["ic_mean"].fill_null(0).to_numpy(),
        full_signal["sharpe"].to_numpy(),
        alpha=0.4,
        s=20,
    )
    axes[1].set_xlabel("Prediction IC (mean)")
    axes[1].set_ylabel("Backtest Sharpe")
    axes[1].set_title("IC → Sharpe: Better Prediction = Better Trading?")

    # 不要调用 `tight_layout()`：`matplotlibrc` 为所有图设置了布局引擎，再次布局只会在渲染结果中写入警告，不会改善图形。
show_with_alt(
    fig,
    "Two panels side by side from the full-universe baseline sweep. Left: a 30-bin "
    "histogram of backtest Sharpe ratios, counts on the vertical axis and Sharpe on the "
    "horizontal, with a dashed red vertical line at zero. Right: a scatter of backtest "
    "Sharpe on the vertical axis against mean prediction IC on the horizontal, one "
    "translucent point per backtested configuration. The two panels answer the same "
    "question from opposite directions: how much of the Sharpe spread the histogram shows "
    "is accounted for by prediction quality.",
)

# %% [markdown]
# <a id="sharpe-vs-trade-count-diagnostic"></a>
#
# ### Sharpe 与交易次数诊断
#
# 在 15 分钟频率下，Sharpe 与交易次数之间的关系揭示了成本占主导的问题。
# 交易次数多（积极调仓）的策略 Sharpe 显著为负，因为成本拖累随交易次数线性增长。
# 只有交易次数很少的配置才有正 Sharpe——要么是退化策略（DL 模型的预测几乎恒定），要么是极度集中
# （top_k=5，且头寸很少变化）。
#
# 这一诊断引出第 18 章的频率 × 成本分析：降低调仓频率是应对成本占主导的结构性解决方案。

# %% [markdown]
# 下方查询只读取全股票池运行结果。筛选股票池下产生的行会被排除，以便在未筛选的基线上分析交易次数与结果的关系，而不是混合两种股票池。

# %%
db_path = CASE_DIR / "run_log" / "registry.db"
conn = sqlite3.connect(str(db_path))

trade_df = pl.read_database(
    """
    SELECT
        br.backtest_hash,
        bm.sharpe,
        bm.num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    WHERE br.stage = 'signal'
      AND json_extract(br.spec_json, '$.strategy.signal.universe_filter') IS NULL
    """,
    connection=conn,
    schema_overrides={"num_trades": pl.Float64, "sharpe": pl.Float64},
)
conn.close()

trade_df = trade_df.drop_nulls("num_trades")
print(f"Signal-stage backtests with trade data: {len(trade_df)}")
print(f"Trade count range: {trade_df['num_trades'].min():.0f} — {trade_df['num_trades'].max():.0f}")
print(f"Median trades: {trade_df['num_trades'].median():.0f}")

# %%
if not trade_df.is_empty():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 散点图：Sharpe 与交易次数
    axes[0].scatter(
        trade_df["num_trades"].to_numpy(),
        trade_df["sharpe"].to_numpy(),
        alpha=0.15,
        s=10,
    )
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Number of Trades")
    axes[0].set_ylabel("Sharpe Ratio")
    axes[0].set_title("Sharpe vs Trade Count (baseline stage)")

    # 仅突出显示 Sharpe 为正的结果
    positive = trade_df.filter(pl.col("sharpe") > 0)
    if not positive.is_empty():
        axes[0].scatter(
            positive["num_trades"].to_numpy(),
            positive["sharpe"].to_numpy(),
            color="green",
            alpha=0.6,
            s=20,
            label=f"Sharpe > 0 ({len(positive)})",
        )
        axes[0].legend()

    # 交易次数分布直方图
    axes[1].hist(trade_df["num_trades"].to_numpy(), bins=50, edgecolor="white")
    axes[1].set_xlabel("Number of Trades")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution of Trade Counts")

    # 参见上图说明：布局引擎由仓库级设置指定。
    show_with_alt(
        fig,
        "Two panels side by side. Left: a scatter of backtest Sharpe on the vertical axis "
        "against number of trades on the horizontal, one translucent grey point per "
        "backtested configuration, with a dashed red horizontal line at zero Sharpe and "
        "the configurations above zero redrawn in green and counted in the legend. Right: "
        "a 50-bin histogram of the same trade counts, counts on the vertical axis. Read "
        "the horizontal position of the green points against the bulk of the histogram.",
    )

    # 汇总：Sharpe 为正的策略交易次数较少
    if not positive.is_empty():
        print(
            f"\nPositive-Sharpe backtests: {len(positive)} / {len(trade_df)} "
            f"({len(positive) / len(trade_df):.1%})"
        )
        print(f"  Median trades (positive Sharpe): {positive['num_trades'].median():.0f}")
        print(f"  Median trades (all): {trade_df['num_trades'].median():.0f}")
        print(
            f"  → Positive Sharpe strategies trade "
            f"{trade_df['num_trades'].median() / max(positive['num_trades'].median(), 1):.1f}x less"
        )

# %% [markdown]
# 预测值在相邻 bar 间变化不大时，触发的头寸变化较少，因此支付的价差成本也少，与其排序质量无关。
# 这相当于让模型平滑度替代了交易频率选择，而实际上并没有人作出这一决策。`17_costs` 会通过直接搜索调仓频率来明确作出这一选择。

# %% [markdown]
# <a id="4-the-cost-feasible-carrier-act-2"></a>
#
# ## 4. 成本可行方案载体（第二阶段）
#
# 第一阶段表明，在全部 113 只股票上排序并每根 bar 调仓会被成本击败。第二阶段应用可行性分析中的**成本可行筛选**（仅保留可行股票池，即交易成本最低的标的，并在每个数据切分中固定），
# 并用控制换手率的**槽位机制**取代逐 bar 调仓：持有固定数量的并行头寸（槽位），每个槽位在信号超过按标的滚动计算的百分位门槛时入场，
# 最多持有一个规定期限，且只有更新的信号才能将其替换。这样，组合依据成分变化进行交易，而不是每根 bar 都重新排序。机制见 `case_studies/utils/slot_strategy.py`。
#
# 此处展示的设计固定了并行槽位数量、头寸最长持有时间、信号入场必须超过的百分位门槛，以及退出规则。
# 这四项参数来自仅在筛选股票池上运行的网格；所选设计也只在该股票池上评估。
# 机制的目的是降低交易高成本尾部标的的成本，因此若面板仍包含这些标的，就没有可供选择的参数。
# 这些回测以 `universe_filter='cost_feasible'` 注册，并直接查询。

# %% [markdown]
# <a id="the-forecast-the-chapter-carries"></a>
#
# ### 本章采用的预测
#
# 本章最终策略并不交易单个模型，而是将研究中所有经过正则化的 LightGBM 预测取均值——四种叶子数各有三种损失函数，共十二个配置——形成一个整体排序。
#
# 该预测对象必须先构建才能用于交易，本节会完成这一步。成员由已注册记录解析得到，而非手动列出；每个成员取其最后一个检查点；
# 最终平均值以独立预测集注册在 `family='ensemble'` 下。此后所有环节都会像读取模型一样读取它：包括下方回测、留出集笔记本，以及
# `20_strategy_analysis` 中的跨案例研究比较。
#
# 取平均并不是获得更好预测的方法，通常也不会产生更好的预测。它生成的是一个无人选择过的预测。
# 组合规则在读取验证窗口之前就已固定，因此验证结果衡量的是该规则，而不是十二项结果中可能被报告的最高值。
#
# 同理，集成采用最后一个检查点，而不是最佳检查点：若根据验证集选择检查点，就等于在用于报告结果的同一窗口上进行了选择。

# %%
_ens = load_ensemble_declaration(CASE_STUDY_ID)
ensemble_prediction_hash = None
# 均值预测由多少个配置构成。`_members` 不能一直用于下方的成员计数：在本分支将其重新绑定为 `resolve_members` 返回的框架之前，
# 该名称保存的是成员筛选后的当前生效预测身份。因此，跳过集成构造的运行会留下一个 frozenset，而下方稍后却会读取其 `.height` 属性。
ENSEMBLE_MEMBER_COUNT = None
if _ens is None:
    print("No ensemble declared for this case study.", flush=True)
elif EXECUTION_TIER != "canonical":
    # 预览训练规格必须将其缩减项纳入身份，而此处的集成本身没有需要纳入身份的缩减项——它只是对成员求平均。
    # 集成是规范层级对象；预览运行会读取规范注册表中已有的行，否则第 4 节的集成结果行会为空。
    print(f"Ensemble skipped: it is a canonical-tier object and this run is {EXECUTION_TIER}.")
else:
# 使用网格搜索实际运行的预测池，保证两阶段结果在构造上保持一致，而非只靠注释说明。此前这里使用 `_admissible`，
# 即在 `prediction_members_in_force` 按发布关系和横截面覆盖率缩小成员池之前计算的目录筛选结果（完整且未退役）。
# 2026-09-13 的运行中，两者相差 784 条目录记录和 162 个已搜索预测；因此，未发布或覆盖不足的成员可能进入集成，
# 即使网格搜索拒绝对其回测，集成发布仍会将其传递到下游。
    #
# 此外还会排除退化预测集，因为网格搜索本身没有退化筛选；将常数预测纳入均值，不是添加较弱成员，而是添加一个固定偏移量。
# 此注册表中有四套 L1 线性预测集：各自在 8,006,995 行数据中都只有两个不同预测值。
    _eligible = SWEPT_POOL - degenerate_prediction_hashes(CASE_DIR)
    _members = resolve_members(
        CASE_DIR,
        label=LABEL,
        family=str(_ens["member_family"]),
        split=SPLIT,
        max_num_leaves=int(_ens["max_num_leaves"]),
        admissible=_eligible,
    )
    _member_spec_json = sqlite3.connect(
        f"file:{CASE_DIR / 'run_log' / 'registry.db'}?mode=ro", uri=True
    )
    try:
        _row = _member_spec_json.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (_members["training_hash"][0],),
        ).fetchone()
    finally:
        _member_spec_json.close()
    _member_spec = json.loads(_row[0])
    _task = (_member_spec.get("computation", {}).get("task") or {}).get("type")

    if _task != "regression":
# 对类别得分求平均与对连续预测求平均是两种不同构造——前者需要类别值以及类别划分所依据的连续列，而注册表也要求这两者。
# 本章采用的载体标签是连续值，因此此处不构建类别集成，也不凭猜测补做转换。
        print(
            f"Ensemble skipped for {LABEL}: its {_ens['member_family']} members are "
            f"{_task} models, and a mean forecast is defined here for regression only.",
            flush=True,
        )
    else:
        ENSEMBLE_MEMBER_COUNT = _members.height
        print(
            f"Ensemble members ({_members.height}, {_ens['member_family']} at "
            f"<= {_ens['max_num_leaves']} leaves, last checkpoint):",
            flush=True,
        )
        for _m in _members.iter_rows(named=True):
            print(
                f"  {_m['config_name']:22} leaves {_m['num_leaves']:>3}  "
                f"checkpoint {_m['checkpoint_value']}",
                flush=True,
            )

        _spec = ensemble_training_spec(
            _row[0],
            members=_members,
            method=str(_ens["method"]),
            config_name=str(_ens["config_name"]),
            provenance={
                "entry_point": "case_studies.utils.ensemble",
                "notebook_path": "14_backtest",
                "member_family": str(_ens["member_family"]),
            },
        )
        _ens_training_hash = register_training_run(
            CASE_STUDY_ID, _spec, case_dir=CASE_DIR, entry_point="14_backtest.py"
        )
        _averaged = mean_forecast(CASE_STUDY_ID, _members["prediction_hash"].to_list())
        ensemble_prediction_hash = register_prediction_set(
            CASE_STUDY_ID,
            _ens_training_hash,
            checkpoint_kind="final",
            checkpoint_value=None,
            split=SPLIT,
            predictions=_averaged,
            expected_keys=_averaged.select("fold_id", "symbol", "timestamp"),
            label=LABEL,
            case_dir=CASE_DIR,
        )
# 注册不等于发布，而候选选择还要进一步检查发布情况。只有生成者所发布的模型总体仍列出该身份时，它才可被选择——
# `selectable_validation_candidates` 检查的是成员资格，而非排除状态——因此，即使预测集完整，若从未被任何模型总体命名，也不会进入排名。
# 每个模型笔记本都会发布一个模型总体；此处发布的是集成总体。
        #
# 每个标签各自命名，因为本笔记本按标签运行，而模型总体写入后不可变。总体身份由自身哈希保证幂等；
# 未更改集成的重跑会重新打开已发布总体，而不会写入第二代。
        #
# `supersedes` 是另一半；在此处它不是可选项，不同于只有有人编辑时总体才变化的笔记本。
# 此总体只有一个成员，其哈希由所有成员的预测共同决定，因此任何上游重拟合——重新拟合某个 GBM 配置、修改检查点安排或重建特征产物——
# 都会生成新的集成预测身份。若未说明新身份要替换什么，`create` 会拒绝在现有名称下发布变更后的成员集合；
# 因此，上游首次重拟合后，下方回测之前的发布步骤就会报错，上一代仍继续生效。`SUPERSEDES_LIVE` 会解析当前生效代次，
# 适用于解析器说明的三种情况：干净克隆中没有前代、未更改的重跑解析到同一总体，以及重拟合后解析到最新代次。
        _population_name = f"{CASE_STUDY_ID}-ensemble-{LABEL}-{SPLIT}-v1"
        _population = OfficialPopulation.create(
            study,
            name=_population_name,
            member_kind="prediction",
            members=(ensemble_prediction_hash,),
            supersedes=population_supersedes(
                study, name=_population_name, declared=SUPERSEDES_LIVE
            ),
        )
        print(
            f"\nEnsemble registered: {ensemble_prediction_hash} "
            f"({_averaged.height:,} rows over {_averaged['fold_id'].n_unique()} folds), "
            f"published as {_population.name}",
            flush=True,
        )

# %% [markdown]
# 集成模型只在一种入场方案下回测，不参与网格搜索。它是本章要采用的对象，而非另一个待选候选；
# 应用到它的设计就是上方网格已经确定的设计。

# %%
if ensemble_prediction_hash is not None:
    _featured = _by_name.get(str(_ens["featured_scheme"]))
    if _featured is None:
        msg = (
            f"ensemble.featured_scheme names {_ens['featured_scheme']!r}, which "
            f"get_entry_schemes_for does not produce for {LABEL}. The declared slot grid "
            "and this name have to agree."
        )
        raise KeyError(msg)
    _signal = {
        "method": _featured["method"],
        "top_k": _featured.get("top_k", 20),
        "long_short": bt_config.long_short,
        "universe_filter": str(_ens["universe_filter"]),
    }
    _signal.update({k: v for k, v in _featured.items() if k not in ("name", "method")})
    _spec_bt = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=prices,
        traded_universe=TRADED_UNIVERSE,
        prediction_hash=ensemble_prediction_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch16",
        label=LABEL,
        signal=_signal,
    )
    _result = run_backtest(
        CASE_STUDY_ID,
        ensemble_prediction_hash,
        _spec_bt,
        prices=prices,
        predictions=normalize_prediction_columns(
            read_predictions(CASE_STUDY_ID, ensemble_prediction_hash)
        ),
        label=LABEL,
        register=True,
        force_rebacktest=FORCE_REBACKTEST,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
    print(
        f"Ensemble on {_featured['name']} / {_ens['universe_filter']}: "
        f"Sharpe {_result.metrics['sharpe']:+.3f}, "
        f"{_result.metrics.get('num_trades', 0):.0f} trades",
        flush=True,
    )

# %%
conn = sqlite3.connect(str(db_path))
carrier = pl.read_database(
    """
    SELECT
        tr.family,
        tr.config_name,
        -- Carried so a reader of this frame can ask what produced a row, and so the
        -- degeneracy filter below has something to filter on: a constant forecast is a
        -- property of the prediction set, not of the arm it was backtested under.
        br.prediction_hash,
        json_extract(br.spec_json, '$.strategy.signal.method')    AS method,
        json_extract(br.spec_json, '$.strategy.signal.max_slots')  AS slots,
        json_extract(br.spec_json, '$.strategy.signal.long_q')     AS entry_q,
        json_extract(br.spec_json, '$.strategy.signal.top_k')      AS top_k,
        bm.sharpe,
        bm.num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON tr.training_hash = ps.training_hash
    WHERE br.stage = 'signal' AND ps.split = 'validation'
      AND json_extract(br.spec_json, '$.strategy.signal.universe_filter') = 'cost_feasible'
    ORDER BY bm.sharpe DESC
    """,
    connection=conn,
    schema_overrides={"sharpe": pl.Float64, "num_trades": pl.Float64},
)
conn.close()
print(carrier)

# %% [markdown]
# <a id="the-slot-mechanism-clears-the-cost-barrier"></a>
#
# ### 槽位机制跨越成本门槛
#
# 下表将本章采用的槽位设计与等权 top-k 基线放在*相同的筛选股票池*上比较，因此二者只在交易时机上不同。
# 应先看交易次数，再看 Sharpe：槽位组合持有固定数量的头寸，只有更新的信号取代现有头寸时才进行替换，
# 因此交易次数仅为逐 bar 重新排序方案的一部分。它是否足以跨越成本门槛，由测量结果判断，并在此处直接打印。

# %%
slot_design = carrier.filter(
    (pl.col("method") == "slot_persistent_signal_exit")
    & (pl.col("slots") == 10)
    & (pl.col("entry_q") == 0.9)
)
gbm_slots = slot_design.filter(pl.col("family") == "gbm")
ensemble_slot = slot_design.filter(pl.col("family") == "ensemble")
eqw = carrier.filter(pl.col("method") == "equal_weight_top_k").sort("top_k")

print("Featured slot design (10 / 8h / 0.90 / hold-only), single gbm models:")
if not gbm_slots.is_empty():
    print(
        f"  models: {gbm_slots.height}  "
        f"Sharpe range {gbm_slots['sharpe'].min():+.2f} .. {gbm_slots['sharpe'].max():+.2f}  "
        f"mean {gbm_slots['sharpe'].mean():+.2f}"
    )
else:
    print("  models: 0 (carrier not present in this registry)")
if not ensemble_slot.is_empty():
    # 这里有两个不同的计数；本行过去曾将第二个误当成第一个打印，12 个成员的集成显示为“72 个 GBM 的均值预测”。
    # `gbm_slots.height` 统计的是该方案下单模型 GBM 的回测数；一个配置会向网格搜索贡献多套预测集，但只向集成贡献一个成员。
    # 若运行只读取注册表而没有构建集成，就知道 Sharpe，却不知道成员数，因此会明确说明。
    _averaged = (
        f"{ENSEMBLE_MEMBER_COUNT} gbm configurations"
        if ENSEMBLE_MEMBER_COUNT is not None
        else "the registered members (not resolved by this run)"
    )
    print(
        f"  ENSEMBLE (mean forecast of {_averaged}, against {gbm_slots.height} "
        f"single-model backtests above): "
        f"Sharpe {ensemble_slot['sharpe'][0]:+.3f}  "
        f"trades {ensemble_slot['num_trades'][0]:.0f}"
    )
# 每个 top_k 输出一行，而不是每次回测输出一行。`eqw` 包含筛选股票池上的所有等权网格单元，每个单元对应一组（预测集 × top_k）；
# 2026-09-13 时，每个 top_k 值有 781 个模型，逐项输出会在本应只有三行的标题下打印全部 2,343 行。
# 标题要比较的是槽位设计与各 top_k，因此 top_k 对应的行应展示该方案在所有运行模型中的结果分布。
print("\nEqual-weight top-k on the same screened universe (Act-1 echo):")
_eqw_by_k = (
    eqw.group_by("top_k")
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_median=pl.col("sharpe").median(),
        trades_median=pl.col("num_trades").median(),
    )
    .sort("top_k")
)
for r in _eqw_by_k.iter_rows(named=True):
    print(
        f"  top_{int(r['top_k']):<2}: {r['n']:>5} models  "
        f"Sharpe median {r['sharpe_median']:+.3f}  best {r['sharpe_max']:+.3f}  "
        f"trades (median) {r['trades_median']:.0f}"
    )

# %% [markdown]
# <a id="what-an-ensemble-of-forecasts-is-for"></a>
#
# ### 预测集成的用途
#
# 对同一模型族的多个模型预测取平均，会生成一个没有任何单个模型能独自决定的排序。
# 在如此大的网格中，结果分布范围很广，相邻配置间的差异又可能由噪声造成，因此该区间内的排名不足以作为下注依据：
# 验证窗口中排名第一的配置，未必能在后续窗口中继续领先。
#
# 集成的目标不是高于这一区间，通常也不会如此。它消除的是从区间内挑选某个成员的需要。
# 当区间内排名不稳定时，这一点有价值；若验证窗口有足够依据证明某个配置确实更优，集成则没有额外价值。
#
# 下方将集成与筛选集合中的最佳单个配置比较，但首先必须排除一种情况：如果预测集在每个验证折中都只有一个恒定值，就无法排序。
# 此时槽位组合只会填充一次，之后从不替换头寸：它仅交易少数几次、几乎不产生成本，却能在成本主导的排名中居首。
# 在此注册表中，这一情况对应此方案下的所有线性模型行，因此下方单元格不会报告线性模型比较，而不是给出一个数值。
#
# 这一排除并非对配置的评价。此处测量的是预测：主标签上的 `lasso_a0.1` 在 8,006,995 行数据中每折都只有一个值，
# 第 0 折为 -0.000003，第 1 折为 +0.000009。预测完全不随特征变化，说明惩罚项没有选中任何特征。
# 随后回测就变成买入并持有首根 bar 排名所选出的标的；将其 Sharpe 读作线性模型的验证结果正是本排除要避免的错误。

# %%
# 常数预测不能用来比较。上文提供了用于与集成对照的最佳单个配置；但在此注册表中，该方案下每一条线性模型记录都来自常数预测集：
# 8,006,995 行中只有两个不同预测值。这些预测无法排序，因此槽位组合只会填充一次且从不重新排序：
# 排名前 24 的结果交易次数为 0 至 2 次，而仅交易一次的买入持有策略 Sharpe 为 +1.062，集成则为 +0.566。
# 若将这称为“筛选后的线性配置中验证表现最高的结果”，读者会误以为集成输给了线性模型。
#
# 这些配置之所以主导排名，正是因为它们没有价值：本网格由成本主导，因此不交易就是排名靠前的最省成本办法。
# `degenerate_prediction_hashes` 已能识别这些预测；网格搜索本身没有退化筛选，这正是它们会出现在此处的原因。
# 因此将它们排除，并报告剩余内容；即使没有剩余内容，也照实报告。
_degenerate = degenerate_prediction_hashes(CASE_DIR)
schematic_all = carrier.filter(
    (pl.col("family") == "linear") & (pl.col("method") == "slot_persistent_signal_exit")
)
schematic = schematic_all.filter(~pl.col("prediction_hash").is_in(list(_degenerate))).sort(
    "sharpe", descending=True
)
_dropped = schematic_all.height - schematic.height
if schematic.is_empty():
    print(
        f"No non-degenerate linear configuration reached this arm: all {schematic_all.height} "
        "of its rows come from prediction sets that hold a constant forecast, so there is no "
        "single-model linear result to compare the ensemble against. The single-model "
        "comparison this case study does have is the gbm block printed above, where the "
        "ensemble sits against the range and mean of the individual gbm models."
    )
else:
    # 标题指明一个配置，因此只打印一项。此前该标题下遍历了整个框架，导致无法辨认最大值来自哪一项，也没有说明抽取最大值的样本量。
    # 比较需要知道这个数量：从 288 个结果中取最大值，与从 3 个结果中取最大值，不是同一结论。
    _top = schematic.row(0, named=True)
    print(
        f"Highest validation outcome among the {schematic.height} screened linear "
        f"configurations: linear {int(_top['slots'])}-slot, validation Sharpe "
        f"{_top['sharpe']:+.3f} on {_top['num_trades']:.0f} trades"
    )
    if _dropped:
        print(f"  {_dropped} further rows excluded: their prediction sets are constant")
    if schematic.height > 1:
        _rest = schematic["sharpe"].slice(1)
        print(
            f"  the other {_rest.len()} run from {_rest.min():+.3f} to {_rest.max():+.3f}, "
            f"median {_rest.median():+.3f}"
        )

# %% [markdown]
# <a id="deflated-sharpe-on-the-cost-feasible-carrier"></a>
#
# ### 成本可行载体上的 Deflated Sharpe
#
# 选择偏差问题——尝试 K 个配置后，领先配置是否确有能力？——在成本可行载体批次中回答
# （由不确定性回填写入的 `cohort_metrics`）。此处有效试验次数较少，因为配置搜索（槽位数、持有时间、入场、退出）
# 已在上游的全股票池中完成；筛选后的注册表只记录各模型及其对照所采用的设计，而非完整网格。
# 因此 DSR 反映的是固定设计下在模型族间选择所带来的偏差，而非完整配置搜索；综合分析章节会明确说明这一保留意见。
#
# 此表直接显示注册表中的存储值，有两种单位：`leader_sharpe` 已年化，`dsr_er` 按日计算。将 `dsr_er` 乘以 252 的平方根，即可与领先配置的 Sharpe 比较。换算不影响符号或 p 值。

# %%
conn = sqlite3.connect(str(db_path))
dsr_cohorts = pl.read_database(
    """
    SELECT cohort_type, family, k_variants,
           n_trials_effective_er, dsr_er, dsr_er_pvalue, leader_sharpe
    FROM cohort_metrics
    ORDER BY cohort_type, family
    """,
    connection=conn,
)
conn.close()
print(dsr_cohorts)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **阅读结果前先检查运行机制。** 随机信号通过同一引擎运行，不应产生盈利策略。这项测试可以发现成交时点的前视、
#    联接错位和未实际收取成本的成本模型；这些问题都无法从网格搜索结果中看出。
#
# 2. **换手率是策略决策，而非实现细节。** 同一排序按两种方式交易会得到不同结果，因为一种规则响应排名的每次变化，
#    另一种规则只响应足以替换现有头寸的变化。在较短调仓间隔下，二者的差异可能超过模型之间的差异。
#
# 3. **排序质量不等于交易结果。** 预测可以对横截面排序良好，仍然可能亏损，因为得分没有说明排序变化频率、
#    被偏好的标的流动性如何，也没有说明依据其交易的成本。
#
# 4. **限制股票池和控制换手率是两个独立手段。** 在筛选股票池上使用两种交易规则运行相同比较，能够看出哪一项发挥作用；
#    若单次结果同时改变二者，就无法将效果归因于其中任一项。
#
# 5. **集成买到的是稳定性，而非强度。** 对模型族预测取平均，就无需押注哪个成员能够推广到样本外。
#    它不是超越结果区间的方法；将其解读为超越区间，恰好颠倒了集成的用途。
#
# 6. **大网格中的领先者部分来自偶然。** 本笔记本不选择配置。配置只会按照明确规则选择一次，之后只读取一次留出集。
#
# **下一步：**资产配置笔记本（第 17 章）会将成本可行载体用于组合仓位配置；成本笔记本（第 18 章）会直接量化全股票池与筛选股票池的差异。
