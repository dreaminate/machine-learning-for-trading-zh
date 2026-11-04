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
# <a id="nasdaq-100-microstructure-portfolio-allocator-sweep"></a>
#
# # NASDAQ-100 微观结构：组合管理：配置器网格搜索
#
# **第 17 章——组合构建**
#
# 本笔记本在**全股票池**上搜索**排名靠前的预测 × TOP_K 集中度 × 配置器**，聚焦回答一个问题：组合构建能否挽救第 16 章（第一阶段）已证明会被成本击败的逐 bar 策略？
# 每种组合都使用 `equal_weight`、`score_weighted` 或 `inverse_vol` 对基线阶段排名靠前的预测重新配置权重，并在 113 只标的上每隔 15 分钟调仓。
#
# 下文得出的结论是不能：所有配置器的结果都远低于零。相对于换手率问题，配置器选择和集中度是**次要因素**——真正的约束是策略交易频率，
# 而非持仓权重的分配方式。成本可行载体（第 16 章第 4 节）通过*信号*阶段的槽位机制处理换手问题；槽位机制本身就是仓位规模规则，
# 因此不会进入本笔记本的配置器搜索。本笔记本旨在说明标准配置并非这里应调节的杠杆，并引出第 18 章的成本可行筛选与频率分析。
#
# 第 1—2 节生成全股票池配置器回测结果并写入注册表。第 3 节通过 `BacktestExplorer` 查询注册表，可以单独重跑。
#
# **学习目标：**
# 1. 对基线阶段排名靠前的预测 × 集中度 × 配置方法进行搜索
# 2. 比较日内成本下的等权、得分加权和逆波动率仓位配置
# 3. 说明在 15 分钟频率下，配置器选择相对于交易频率是次要因素
#
# **书籍对应内容：**第 17 章第 17.2—17.8 节
#
# **前置要求：**第 16 章回测已完成，结果位于 `registry.db`。

# %%
"""NASDAQ-100 微观结构：组合管理：配置器网格搜索。"""

import time

from case_studies.research import open_study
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
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_predictions
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_expensive_allocators_skip,
    get_top_k_values_for,
    get_top_n_predictions,
    get_universe_filters_for,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
# 设置 CASE_STUDY_ID 后，默认值会从 setup.yaml::backtest.sweep.expensive_allocators_skip 读取；papermill 仍可在注入参数时覆盖。
SKIP_EXPENSIVE_ALLOC = None
TOP_N_PREDICTIONS = None
# 虽然下方代码不会读取这两个名称，仍须在此绑定：测试框架会据此强制使用预览层级并提供工作区——
# `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会检查这一对参数。
# 若未声明，规范分支会在原位置重新生成产物，而 CI 检出目录没有生成产物所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前先打开 study。打开操作会激活一个根目录，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；
# 此后所有 `get_case_study_dir`、预测读取和注册表写入都根据该变量解析。若在此行之前绑定 `CASE_DIR`，
# 它会指向已发布的注册表，而本笔记本会写入工作区，二者互不相通：网格搜索找不到任何已注册结果，
# 所有使用另一根目录下哈希的读取也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
if SKIP_EXPENSIVE_ALLOC is None:
    SKIP_EXPENSIVE_ALLOC = get_expensive_allocators_skip(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
if excluded_families(CASE_STUDY_ID):
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-top-predictions-from-the-baseline-stage"></a>
#
# ## 1. 从基线阶段加载排名靠前的预测
#
# 排名必须明确指定一个股票池，因为基线阶段涉及两个股票池。`backtest.sweep.signal_passes` 会在第一轮中对成本可行股票池上的每个可纳入预测评分，
# 然后在第二轮中将其中得分最高的 `mechanism_top_n` 个预测放到全股票池重新运行。若不指定股票池，就会对每个预测的所有回测结果取
# `MAX(sharpe)`，多数预测按其成本可行结果排名，少数则按全股票池与成本可行结果中较高的那个排名——排名中的不同行未必是相同测量。
#
# 此处指定成本可行股票池，这是 `backtest.sweep.
# universe_filter` 声明的规范股票池，也是 `17_costs` 和 `20_strategy_analysis` 固定使用的股票池。
# 另一个选择是第二轮结果，但它回答的问题范围更窄，并不更安全：第二轮只覆盖 `mechanism_top_n` 个预测，
# 因此即使先按成本可行股票池筛选，最终也只会给其中八个预测排名。使用成本可行股票池排名，则沿用同一预筛选结果，并覆盖整个模型总体。
#
# **因此，此处有意让预测选择与配置器搜索使用不同股票池。** 预测是在本案例实际交易的股票池上排名最高的那些；
# 配置器搜索随后会在全股票池上运行这些预测，这才是本章要回答的问题。这样避免的不是不同股票池交叉，而是在同一个排名中将一项预测的全股票池结果与另一项预测的成本可行结果相比。
#
# 配置器搜索会用 `equal_weight_top_k` 选择方式重新运行这些预测，每根 bar 都调仓，刻意移除槽位机制对换手率的控制，
# 使配置器比较建立在朴素的逐 bar 基线上。
#
# 移除槽位机制的控制，才能让本笔记本回答一个不同的问题，而非重复已有结论。槽位机制为每个槽位分配固定权重，并持有搜索得到的
# `hold_bars` 时长；按网格配置自身的定义，槽位本身就是配置方案：一条规则同时决定持有什么、持有多少以及持有多久。
# 若在槽位机制上再搜索配置器，就会在已有换手控制之上继续调整权重；配置器之间的差异也会与一个已经解决了换手问题的基线比较。
# 因此改在朴素的逐 bar 基线上搜索，才能单独衡量权重分配——这是配置器唯一负责的决策。

# %%
# 排名使用的股票池从与 `17_costs` 和 `20_strategy_analysis` 相同的声明中读取，而非在此手动填写，以免三处设置发生漂移。
# 它并非本笔记本自身回测所交易的股票池：下方的 `build_backtest_spec` 没有传入 `universe_filter`，因此注册的每一行都是全股票池结果。
# 上方 Markdown 已说明二者为何不同。
SELECTION_UNIVERSE = get_universe_filters_for(CASE_STUDY_ID)[0]

top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    universe_filter=SELECTION_UNIVERSE,
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
)
if top_preds.is_empty():
    msg = (
        f"No baseline-stage backtests on the {SELECTION_UNIVERSE or 'full'} universe for "
        f"{CASE_STUDY_ID}/{LABEL}/validation, so there is nothing to allocate over. "
        "Every cell below is a no-op on an empty selection, which would register nothing "
        "and report a clean run. `backtest.sweep.signal_passes.baseline_universe` is what "
        "registers these rows; re-run 14_backtest."
    )
    raise RuntimeError(msg)
print(
    f"Top {len(top_preds)} prediction sources by equal-weight baseline Sharpe on the "
    f"{SELECTION_UNIVERSE or 'full'} universe:"
)
print(top_preds.select(["source", "sharpe"]))

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
n_assets = prices["symbol"].n_unique()
print(f"Prices: {len(prices):,} rows, {n_assets} assets")

# `MAX_SYMBOLS` 会缩小价格面板；在本次运行规格中声明之前，这项缩减并未纳入 `backtest_hash`：
# 同一预测集的缩减运行与完整运行哈希相同，因此第二次运行会复用第一次的结果，缩减也就没有任何作用（ml4t/agent-workspace#911）。
# 在任何内容参与哈希前于此声明该参数，缩减运行便会获得独立身份；`run_backtest` 会检查价格面板是否符合声明，并据此缩减预测，
# 因此网格会按声明的横截面进行排名，上方的 `n_assets` 也描述同一标的集合。完整运行不作此声明，保持与此前逐字节相同。
# 缩减运行属于预览运行，规范层级会拒绝它，以免缩减结果进入书中数据所用的注册表，也避免两类结果在同一注册表中相互排名：
# `resolve_best_predictions` 会对某预测的所有回测取 MAX(sharpe)，在少数标的上得到的 Sharpe 会让一个配置排在全股票池结果之前。
# `us_equities_panel` 的第 16—19 号笔记本已用同样方式拒绝此参数；`canonically_refused_parameters` 会从源码读取拒绝规则，
# 因此规范测试夹具会移除该参数，而不是将会在首个单元报错的值传给笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None


# %% [markdown]
# <a id="2-allocation-sweep"></a>
#
# ## 2. 配置器网格搜索
#
# 对每种（预测 × TOP_K × 配置器）组合，将配置器配置加入策略规格后调用 `run_backtest()`。
# 规格哈希会自动将这些结果与基线阶段的回测区分开来。
#
# **本案例为多空策略，这会影响下方所有配置器。** `get_backtest_config("nasdaq100_microstructure").long_short` 为 `True`；
# 本笔记本会将该设置同时传入信号和配置器规格。因此，每个决策时点会选出**两组**各含 `TOP_K` 只标的：
# 排名靠前的一组做多，靠后的一组做空；此处每种配置器都会**分别**归一化多空两条腿的权重，使多头权重总和为 +1，空头为 -1。
# 下文提到“选取”时，指的是其中一条腿。
#
# **此处搜索的三种配置器，以及各自决定的内容。** 三种配置器接收相同的多空两端排名，只在各标的的权重分配上有所不同：
#
# - **`equal_weight`** 是直通方案：配置器分支原样返回传入的权重，不作修改。它所说的等权配置已在前一阶段完成：
#   本次搜索基于 `equal_weight_top_k` 重新运行预测，该选择方式会让每条腿上的标的平分该腿的权重。
#   因此，这个方案在字面意义上就是零假设——不应用任何配置器；排名第一和排名第 `TOP_K` 的标的持有相同权重。
# - **`score_weighted`** 按预测得分的绝对值为标的配置权重，因此排序不仅代表先后顺序，也代表幅度。
#   这比 `equal_weight` 对模型提出了更强的要求：它假设预测值已校准到足以认为得分两倍就应配置两倍资金，而不只是排序正确。
#   权重是各腿内归一化后的得分绝对值；若某一决策时点该腿得分之和为零，则该腿回退为等权。
# - **`inverse_vol`** 按各标的近期实现波动率的倒数配置权重，因此波动较低的标的持有更多资金。
#   除是否入选外，它不读取预测的任何属性；它读取的量来自价格序列。`allocator_lookback` 在 `config/setup.yaml` 中设置波动率估计窗口，
#   该窗口按价格框架的行数计，而非按决策 bar 计：价格框架为一分钟数据，配置器逐行滚动且不重新抽样，
#   所以 520 表示**520 分钟，约 1.3 个交易时段**，而非按 15 分钟理解时所得到的一个月。
#   这是决定标的权重对自身波动变化反应速度的设置；在 1.3 个交易时段的窗口下，它反应较快。
#
# 因此，三种配置器覆盖了一个实际维度：一种完全不使用信号幅度，一种完全使用信号幅度，另一种则用价格属性替代信号幅度。
#
# 另外两种配置器需要上述三种不需要的输入：持仓标的之间的完整协方差或相关矩阵，而非单个标的的数值。
# `mvo_ledoit_wolf` 通过 Ledoit-Wolf 收缩估计该矩阵，`hrp` 则基于滚动相关窗口进行聚类。
# 若用正在交易的相同短期收益来估计，矩阵待估条目远多于收益序列可提供的独立观测数，
# 因此该矩阵的估计噪声会大于逐标的波动率估计，而且在完整历史数据上重算的成本很高。
#
# `risk_parity` 只是按名称被归到它们一组，实际上不属于此类：`compute_risk_parity_weights` 使用波动率倒数的 1.5 次幂来配置权重，
# 完全不读取协方差，而是用该指数近似波动率与相关性之间的经验关系。与 `inverse_vol` 一样，它是逐标的计算，因此成本较低。
# 基于这两点，本案例研究根本没有声明这些配置器——`backtest.sweep.allocators` 在 `config/setup.yaml` 中只声明了上面三种。
# 因此，下方的 `SKIP_EXPENSIVE_ALLOC` 筛选的是本来就不存在这些配置器的列表；该参数供声明了它们的案例研究使用，在此处不起作用。
#
# **`TOP_K` 是另一个维度，它决定集中度，而非权重。** 该值是每条腿的标的数量，因此组合最多持有 `2 * TOP_K` 只股票。
# 较小的 `TOP_K` 会让每条腿集中在排名极端、模型最有信心但分散度最低的标的；较大的值则会让多空两腿向横截面中部扩展，
# 而此处排序对标的的区分度已很弱。
#
# 集中度参数也与配置器一同搜索，因为二者存在交互，但无法预先断言交互方向。`score_weighted` 与 `equal_weight` 的差别取决于选中得分
# 在**每条腿内部**的离散程度，而非该腿持有多少标的：若 5 只标的的得分几乎相同，它们的权重也几乎相同；若扩大到 20 只并纳入得分更低的标的，这些得分的离散程度就会增大。
# `TOP_K` 会将差距推向哪个方向，要由下方结果回答。
#
# 此网格应比较同一交易规则下的不同配置器，而非将配置器与其他因素比较。此处所有配置都在全股票池的每个决策时点调仓，
# 因此换手率相同；权重方案只重新分配头寸间的资金，不会改变头寸的换手频率。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
print(f"TOP_K grid: {TOP_K_VALUES} (universe: {n_assets} assets)")

_ALL_ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)

_EXPENSIVE = {"mvo_ledoit_wolf", "hrp"}
if SKIP_EXPENSIVE_ALLOC:
    ALLOC_CONFIGS = [a for a in _ALL_ALLOC_CONFIGS if a["method"] not in _EXPENSIVE]
    print(
        f"Skipping expensive allocators ({', '.join(_EXPENSIVE)}): covariance "
        f"estimation over {len(prices):,} price rows ({n_assets} symbols) is prohibitive"
    )
else:
    ALLOC_CONFIGS = _ALL_ALLOC_CONFIGS

n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)
print(
    f"Total backtests: {len(top_preds)} preds × {len(TOP_K_VALUES)} top_k × "
    f"{len(ALLOC_CONFIGS)} allocs = {n_total}"
)

# %% [markdown]
# <a id="run-allocation-backtest-for-a-single-configuration"></a>
#
# ### 运行单个配置的组合回测
#
# 辅助函数会构建回测规格并运行回测。成功时返回（Sharpe、耗时），失败时返回 None。它会跟踪 MVO 耗时预算，以便跳过运行缓慢的配置器。


# %%
def run_alloc_backtest(pred_hash, source, top_k, alloc, predictions, state):
    """运行一次组合回测并更新网格搜索的状态计数。"""
    alloc_name = alloc["method"]
    if state["skip_mvo"] and alloc_name in ("mvo", "mvo_ledoit_wolf"):
        return

    state["n_done"] += 1
    n_done = state["n_done"]

    spec = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=prices,
        traded_universe=TRADED_UNIVERSE,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch17",
        label=LABEL,
        signal={"method": "equal_weight_top_k", "top_k": top_k, "long_short": bt_config.long_short},
        allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
    )

    is_mvo = alloc_name in ("mvo", "mvo_ledoit_wolf")
    t0 = time.monotonic()
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            pred_hash,
            spec,
            prices=prices,
            predictions=predictions,
            label=LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        elapsed = time.monotonic() - t0

        if is_mvo and not state["skip_mvo"]:
            projected = (time.monotonic() - state["sweep_start"]) + elapsed * (
                len(top_preds) * len(TOP_K_VALUES) - 1
            )
            if projected > BUDGET_SECONDS:
                print(f"    >> Dropping MVO — projected {projected / 60:.0f}m exceeds budget")
                state["skip_mvo"] = True

        sharpe = result.metrics.get("sharpe", 0)
        print(f"  [{n_done}/{n_total}] k={top_k} {source} × {alloc_name}: Sharpe={sharpe:.3f}")
    except Exception as e:
        state["n_failed"] += 1
        print(f"  [{n_done}/{n_total}] k={top_k} {source} × {alloc_name}: FAILED — {e}")


# %%
BUDGET_SECONDS = 3600
state = {"n_done": 0, "n_failed": 0, "skip_mvo": False, "sweep_start": time.monotonic()}

for top_k in TOP_K_VALUES:
    print(f"\n--- TOP_K = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        predictions = read_predictions(CASE_STUDY_ID, pred_hash)
        for alloc in ALLOC_CONFIGS:
            run_alloc_backtest(pred_hash, source, top_k, alloc, predictions, state)

elapsed_min = (time.monotonic() - state["sweep_start"]) / 60
print(
    f"\nSweep completed in {elapsed_min:.1f} minutes ({state['n_done']} done, {state['n_failed']} failed)"
)

# %% [markdown]
# <a id="3-allocation-analysis"></a>
#
# ## 3. 配置分析
#
# 本节**只读**——通过 `BacktestExplorer` 查询注册表，可单独重跑而无需重新运行网格搜索。
#
# 核心问题是：在全股票池上，配置器选择会不会改变结果，还是所有配置器最终都会落在负值区间？
# 对高换手的日内策略而言，持有期限的影响超过权重方案，因此配置器之间的差距较小，
# 与逐 bar 调仓和槽位机制之间的差距相比更是如此；成本笔记本会对此进行量化。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# <a id="allocator-comparison"></a>
#
# ### 配置器比较
#
# 按配置器汇总所有 TOP_K 值和预测的平均 Sharpe。所有柱形都远低于零，差异只在负值幅度，而非正负号。
# 其排序（得分加权最不差、逆波动率最差）相对于共同原因——全股票池逐 bar 换手——只是次要因素，
# 这证实配置器无法挽救一个因交易频率过高而被成本击败的策略。

# %%
alloc_comparison = explorer.compare_allocators()
print(alloc_comparison)

# %%
import matplotlib.pyplot as plt

from utils.style import show_with_alt

if not alloc_comparison.is_empty():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(alloc_comparison["allocator"].to_list(), alloc_comparison["avg_sharpe"].to_list())
    ax.set_xlabel("Average Sharpe")
    ax.set_title(f"{CASE_STUDY_ID}: Mean Sharpe by Allocator")
    # 不调用 `tight_layout()`：`utils/style` 和 `matplotlibrc` 都设置了 `figure.constrained_layout.use`，
    # 因此调用它会发出警告，并与已运行的布局引擎冲突。使用 `show_with_alt` 而非 `fig.show()`，
    # 后者在非交互式后端会警告画布无法显示，并发布缺少替代文本的图。该案例研究中另外六个笔记本在 `done` 状态时也都如此处理。
    #
    # 替代文本描述图表结构，而非排名。哪个配置器领先取决于注册表结果，重建后可能反转；
    # 替代文本是不会随重建重新生成的文字，因此若在此描述排序，它会悄然过时，而看不见图表的读者正依赖这段文字。
    show_with_alt(
        fig,
        "Horizontal bar chart of mean Sharpe by allocator. One bar per allocator named on "
        "the vertical axis; bar length is that allocator's average Sharpe across the "
        "configurations it was run on, read on the horizontal axis. Bars left of zero are "
        "allocators whose average is negative.",
    )

# %% [markdown]
# <a id="the-strongest-allocation-combinations"></a>
#
# ### 表现最强的配置组合
#
# 得分最高的预测、持仓数量和配置器组合会传给成本笔记本，作为调仓频率搜索的输入；
# 成本笔记本会改变同一排序的交易频率。此处不进行选择。

# %%
top10 = explorer.best(stage="allocation", top_n=10)
print(top10.select("source", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **配置器决定仓位大小，不决定换手率。** 此网格中的所有配置在相同时间调仓，因此它们的差异只在资金如何分布到各头寸上。
#    当头寸换手成本占主导时，重新分配权重无法弥补这一成本；配置器比较衡量的只是次要影响。
#
# 2. **基于协方差的配置需要数据未必支持的估计。** 均值—方差和层次风险平价都需要资产间的相关矩阵。
#    从短期收益中估计该矩阵会产生较大的噪声；基于噪声相关性构建的权重并不比等权更合理，只是错得不同，成本也更高。
#
# 3. **持仓数量是一项集中度决策。** 持有更多标的会将相同资金分摊到更多头寸上，降低单个头寸（无论正确与否）的贡献，
#    同时增加需要支付成本的头寸数量。它会改变结果，却不处理结果背后的驱动因素。
#
# 4. **组合配置位于成本问题的下游。** 仓位管理只能在信号和交易规则留下的头寸之间分配资金。直接影响成本的杠杆是策略交易频率，
#    这正是成本笔记本要搜索的内容。
#
# **已知局限**：此处所有结果都在全股票池和单一调仓频率下计算，因此只描述这些条件下的组合配置。
# 默认排除基于协方差的配置器；若要加入，需要修改配置，但比较口径不变。
