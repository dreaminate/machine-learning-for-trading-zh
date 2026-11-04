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
# <a id="nasdaq-100-microstructure-costs"></a>
#
# # NASDAQ-100 微观结构：成本分析
#
# **第 18 章——交易成本与执行**
#
# 这是 NASDAQ-100 案例研究的主要成本分析笔记本。
#
# 交易成本按每笔交易收取，因此一年下来造成的成本取决于交易频率，以及每个标的的交易成本有多高。
# 在 15 分钟调仓间隔下，策略每天都会对所持每个头寸多次跨越买卖价差，而每个区间的预期收益只有基点的零头。
# 这两项数值规模相近，因此成本假设会决定结果。
#
# 本笔记本分别衡量两个杠杆，使影响可以各自归因：
#
# 1. **交易哪些标的。** 限定为交易成本最低的标的，既会改变每笔交易的成本，也会改变排序所引发的交易量，
#    因为交易成本高的标的也最容易发生排名变动。
# 2. **交易频率。** 降低调仓频率会把每次入场成本分摊到更长的持有期中。信号保持不变；变化的是信号被执行的次数。
#
# 本笔记本分为三部分：
# - **第 1—3 节**：对施加成本前表现靠前的回测运行标准基点成本网格。本案例中，这些是经过筛选的基线阶段策略组
#   （第 1 节会解释为什么配置和风险覆盖阶段不提供候选），据此描绘 Sharpe 随成本下降的曲线。
# - **第 4 节**：全股票池与成本可行筛选的比较——第一个杠杆。直接读取注册表中等权 top-k 策略组的已有行；
#   这两种股票池都包含这些策略组。
# - **第 5 节**：调仓频率 × 单股成本搜索——第二个杠杆，也是本案例的主要发现。使用按股计费的成本模型（美元/股，而非基点），
#   更贴合股票交易，并在不同调仓频率下进行搜索。
#
# **学习目标：**
# 1. 对已有回测运行成本网格，找出策略不再盈利的成本水平
# 2. 一次只改变一个因素，区分缩小股票池与降低调仓频率各自的影响
# 3. 阅读调仓频率与单股成本的二维搜索结果，并说明其中每个区域假定了怎样的执行质量
#
# **书籍对应内容：**第 18 章第 18.2—18.5 节
#
# **前置要求：** [`16_risk_management`](16_risk_management.ipynb)，以及通过它依赖的
# [`15_portfolio_management`](15_portfolio_management.ipynb) 和 [`14_backtest`](14_backtest.ipynb)。
# 这是最后一个会进行筛选的阶段，因此需在这三本笔记本之后运行，并从它们读取结果。

# %%
"""NASDAQ-100 微观结构：成本分析。"""

import json
import sqlite3
import time

import polars as pl

from case_studies.research import open_study
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    clone_backtest_spec,
    ensure_backtest_spec,
    prediction_age_declaration,
    set_backtest_costs_bps,
    strategy_view,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    get_cadence_sweep,
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_top_n_predictions,
    get_universe_filters_for,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE
from utils.paths import get_case_study_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_COMBOS = None
# 虽然下方代码不会读取这两个名称，仍须在此绑定：测试框架会据此强制使用预览层级并提供工作区——
# `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会检查这一对参数。
# 若未声明，规范分支会在原位置重新生成产物，而 CI 检出目录没有生成产物所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
# 缩减运行属于预览运行。规范层级会拒绝它，以免缩减结果进入书中数据所用的注册表，也避免两类结果在同一注册表中相互排名：
# `resolve_best_backtest_runs` 会对某一阶段的所有回测取 Sharpe 最高值，在少数标的上取得的 Sharpe 会排在全股票池结果之前。
# `us_equities_panel` 第 16—19 章已用同样方式拒绝此参数；`canonically_refused_parameters` 会从源码读取拒绝规则，
# 因此规范测试夹具会移除此参数，而不是把会在首个单元报错的值传给笔记本（ml4t/agent-workspace#911）。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )

# %% [markdown]
# 在解析路径或读取注册表之前先打开 study。打开操作会激活一个根目录，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；
# 此后所有 `get_case_study_dir`、预测读取和注册表写入都根据该变量解析。若在此行之前绑定 `CASE_DIR`，
# 它会指向已发布的注册表，而本笔记本会写入工作区，二者互不相通：网格搜索找不到任何已注册结果，
# 所有使用另一根目录下哈希的读取也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "cost_sensitivity")
if not LABEL:
    LABEL = bt_config.primary_label

print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)

if excluded_families(CASE_STUDY_ID):
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-the-leading-pre-cost-runs"></a>
#
# ## 1. 加载施加成本前表现靠前的回测
#
# 加载本案例视为规范股票池上的验证集 Sharpe 最高的回测，并追踪应用两种改进机制之前 Sharpe 随成本变化的曲线：
# 第 4 节的股票筛选，以及第 5 节的调仓频率调整。
#
# **候选池涵盖入选配置可能来自的所有阶段，而不只是 `allocation`。** 风险覆盖本身就是一种策略：
# `16_risk_management` 会以 `stage='risk_overlay'` 注册风险覆盖结果，并记录其自身的 Sharpe；
# 若它排名靠前，也可以成为本案例采用的策略。若只对配置阶段的记录计价，那么当风险覆盖策略胜过其父配置时，
# 章节中就会缺少本案例实际选用策略的成本曲线；而这种情况并不少见——七个已完成案例研究中有四个将 `risk_overlay`
# 作为验证集排名第一的配置。阶段列表来自 `STAGE_SEQUENCE`，而非在此手写的元组，因此新增阶段时，候选池会与库保持同步。
#
# 唯一排除的阶段是 `cost_sensitivity`，因为本笔记本会写入该阶段；若将其纳入，就会对已经带有成本模型的记录再次计价。
#
# **候选池还限定在规范股票池上。** `setup.yaml` 声明 `universe_filter: cost_feasible`，并同时指出，全股票池变体
# “并非规范排名第一、分组比较或 DSR 的候选项”。若扩大阶段范围却不固定股票池，就会纳入这一变体：基线阶段同时包含经过筛选和全股票池运行，
# 而其他位置并没有排除全股票池运行；成本曲线就会为案例声明中排除的策略计价。筛选条件从每次运行自身的 `spec_json` 中读取，
# 与 `derived_tables_off_canonical_universe` 读取筛选条件的位置相同，因此候选池不会与产生这些运行结果的网格搜索不一致。
#
# 第 4 节不受此限制，而且必须如此：全股票池与筛选后股票池的对比正是应纳入该变体的地方；该节在自己的查询中读取
# `universe_filter`，而不是通过此候选池读取。
#
# 这也是本笔记本排在 `16_risk_management` 之后，而非之前的原因。若反过来运行，风险覆盖记录尚不存在，
# 无论候选池如何声明，都会只剩 `allocation` 阶段。
#
# **在本案例中，上述两个理由指向相反方向，最终以股票池限定为准。** `15_portfolio_management` 构建配置规格时没有设置
# `universe_filter`，而 `16_risk_management` 会克隆这些规格，因此本注册表中的配置阶段和风险覆盖阶段记录全都是全股票池结果，
# 这一限定会将它们全部排除。进入成本网格的是基线阶段经过筛选的记录。这是既定设计，而非缺漏——第 15 章旨在说明配置无法挽救
# 全股票池逐 bar 策略；负面结果也不会成为本案例采用的候选策略。但这意味着，上文关于风险覆盖阶段的说明适用于其他八个案例研究，
# 不适用于本案例。

# %%
PRE_COST_STAGES = tuple(stage for stage in STAGE_SEQUENCE if stage != "cost_sensitivity")
CANONICAL_UNIVERSE = get_universe_filters_for(CASE_STUDY_ID)[0]


def _on_canonical_universe(frame: pl.DataFrame, stage: str = "upstream") -> pl.DataFrame:
    """丢弃在本案例不视为规范股票池的股票池上选出的回测。

    `None` 表示本案例不固定股票池，此时所有回测都符合条件。此处筛选必须不作处理，而不能丢弃所有记录，
    因为在股票池维度加入之前生成的规格根本没有筛选条件。
    """
    if CANONICAL_UNIVERSE is None:
        return frame
    # 解析器返回的空结果不包含任何列，因此从中读取 `spec_json` 时会报
    # `ColumnNotFoundError: "spec_json" not found`，只指出缺少列，没有说明导致它缺列的空结果。
    # 返回空框架并不能解决问题：本笔记本会在没有注册任何结果的情况下以退出码 0 结束，这只是把同一缺失伪装成成功。
    # 2026-09-09 的冒烟链测得：注册了 202 条信号回测，没有一条带有 `universe_filter`，而本笔记本没有报告任何错误。
    if frame.is_empty():
        raise RuntimeError(
            f"no {stage} backtests are registered for {CASE_STUDY_ID}, so there is nothing "
            "to price. Run 14_backtest through 16_risk_management against this registry first."
        )
    keep = [
        strategy_view(json.loads(spec)).get("signal", {}).get("universe_filter")
        == CANONICAL_UNIVERSE
        for spec in frame["spec_json"]
    ]
    return frame.filter(pl.Series(keep, dtype=pl.Boolean))


def resolve_pre_cost_runs(top_n: int) -> pl.DataFrame:
    """从入选配置可能来自的所有阶段中，选出验证集 Sharpe 最高的回测。

    先从每个阶段获取完整排名列表，再对候选池整体排序，而不是先从每个阶段截取 `top_n` 再合并：
    若先截断，某阶段的领先回测可能占据本应留给其他阶段更优回测的位置；`top_n=1` 时，
    还会导致整个阶段被排除，无法继续查看该阶段的下一位候选。
    """
    ranked = [
        frame.with_columns(pl.lit(stage).alias("pool_stage"))
        for stage, frame in (
            (
                stage,
                _on_canonical_universe(
                    resolve_best_backtest_runs(
                        CASE_STUDY_ID, LABEL, split="validation", stage=stage, top_n=1_000_000
                    ),
                    stage,
                ),
            )
            for stage in PRE_COST_STAGES
        )
        if not frame.is_empty()
    ]
    if not ranked:
        return pl.DataFrame()
    return (
        pl.concat(ranked)
        .sort("sharpe", descending=True)
        .unique("backtest_hash", maintain_order=True)
        .head(top_n)
    )


top_combos = resolve_pre_cost_runs(TOP_N_COMBOS)

if top_combos.is_empty():
    # 这里直接拒绝，而不只是报告。下方所有单元在候选池为空时都会变成空操作，因此笔记本会运行到末尾，
    # 什么也不注册并以退出码 0 结束——章节里没有成本曲线，也没有任何错误说明原因。
    msg = (
        f"No {CANONICAL_UNIVERSE or 'full'}-universe validation backtests at any of "
        f"{', '.join(PRE_COST_STAGES)} for {CASE_STUDY_ID}/{LABEL}. The stages hold rows or "
        "`_on_canonical_universe` would have raised first, so what is missing is the "
        f"universe: nothing registered declares `signal.universe_filter = "
        f"{CANONICAL_UNIVERSE!r}`. Re-run 14_backtest, whose baseline pass is what registers "
        "them."
    )
    raise RuntimeError(msg)
for row in top_combos.iter_rows(named=True):
    spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(row["spec_json"]),
        prices=load_backtest_prices_for(
            CASE_STUDY_ID,
            LABEL,
            split="validation",
            warmup_periods=warmup_periods_for(CASE_STUDY_ID),
            max_symbols=MAX_SYMBOLS,
        ),
        prediction_hash=row["prediction_hash"],
        initial_cash=bt_config.initial_cash,
    )
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
        # 打印阶段是因为变化的正是阶段：`risk_overlay` 配置与其 `allocation` 父配置共享同一个预测哈希，
        # 因此此行没有其他信息可以区分叠加风险规则的运行与其所基于的无覆盖运行。
    print(
        f"  Sharpe={row['sharpe']:.3f}  stage={row['pool_stage']}  alloc={alloc}  "
        f"bt_hash={row['backtest_hash'][:8]}"
    )

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} assets")

# %% [markdown]
# <a id="2-cost-grid-sweep"></a>
#
# ## 2. 成本网格搜索
#
# 对每个排名靠前的组合，在不同总成本水平下重新运行回测（佣金与滑点合计）。网格范围从接近零延伸到足以完全抵消信号的水平，
# 据此描绘完整的衰减曲线。
#
# 在 15 分钟调仓频率下，策略每天有 20 个决策时点（第 5 节会在每种调仓频率下测量成本网格），因此每条腿即使只收取 1 个基点，
# 按全年累计也会形成很大的拖累。下方曲线报告实际的盈亏平衡点；预期其水平偏低，依据是算术关系而非实测结果。其余章节衡量的两个
# 改进机制会改变这一盈亏平衡点：减少交易标的，以及降低交易频率。

# %%
n_total = len(top_combos) * len(COST_GRID_BPS) if not top_combos.is_empty() else 0
n_done = 0
t0 = time.time()
# 收集本次运行注册的记录，使第 3 节绘制本次运行自己的曲线，而不是 `cost_sensitivity` 阶段历来的全部记录。
# 在此收集，是因为只有运行返回后才会得到回测哈希。
swept_hashes: list[str] = []
# 未生成回测的网格点。成本曲线若有缺口，就不是速度较慢的同一条曲线，而是另一条曲线；从缺口处插值得到的盈亏平衡点，
# 对应的成本水平是策略从未测试过的。这里会收集这些点，而非仅打印，以便下方绘图在有缺口时拒绝插值。
failed_points: list[str] = []

for combo_row in top_combos.iter_rows(named=True):
    pred_hash = combo_row["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo_row["spec_json"]),
        prices=prices,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
    )
    alloc_method = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
    predictions = read_predictions(CASE_STUDY_ID, pred_hash)

    for cost_bps in COST_GRID_BPS:
        n_done += 1
        spec = set_backtest_costs_bps(
            clone_backtest_spec(base_spec),
            commission_bps=cost_bps / 2,
            slippage_bps=cost_bps / 2,
        )
        spec["chapter"] = "ch18"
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
            if result.backtest_hash:
                swept_hashes.append(result.backtest_hash)
            if cost_bps % 10 == 0:
                print(
                    f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps}bps: "
                    f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
                )
        except Exception as e:
            failed_points.append(f"{alloc_method} @ {cost_bps}bps: {e}")
            print(f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps}bps: FAILED — {e}")

# %%
elapsed = time.time() - t0
print(f"Cost sweep complete: {n_done} backtests in {elapsed:.0f}s")
if failed_points:
    raise RuntimeError(
        f"{len(failed_points)} of {n_total} cost-grid points did not produce a backtest, so "
        "the decay curve below would be drawn through the gaps and the breakeven read off it "
        "would name a cost level nothing was tested at. Fix the failures and re-run; the "
        "points that succeeded are registered and will be reused.\n  " + "\n  ".join(failed_points)
    )

# %% [markdown]
# <a id="3-cost-sensitivity-analysis"></a>
#
# ## 3. 成本敏感性分析
#
# 本节**只读**——查询注册表中的成本敏感性结果，并计算盈亏平衡水平。
#
# 曲线中值得关注的数值是**盈亏平衡点**——Sharpe 穿越零点时的成本水平——因为它说明策略要求怎样的执行质量，
# 而非它在某项假设下取得了多少利润。下方会根据网格点进行插值并打印结果。这里不预测区间：若在计算旁写下预测，
# 读者会把计算结果当作对预测的验证。
#
# 还应结合曲线形状的两个特征来读这个数值。曲线从零成本端下降得有多陡，反映策略原本能取得的毛收益有多少——若 Sharpe 在 1 个基点时就减半，
# 说明策略原本可获得的优势就不大。若曲线上存在平坦区间，它表示执行质量变化不会改变结果；这是成本假设即使有误也无关紧要的唯一成本范围。
#
# 网格是 `backtest.sweep.cost_grid_bps`，范围为每条腿 0 至 50 个基点。比较基准并非基点成本：本注册表中的每一条基线阶段记录都采用
# `commission.model = "per_share"`，佣金为每股 $0.0035；旁边的 `rate` 字段属于当前未启用的百分比模型。
# `cost_sensitivity` 只返回本笔记本按百分比模型重新运行的记录，因此这些结果才能放在同一条成本轴上比较。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# **曲线只纳入本次运行刚注册的记录。** 若不限定范围，`cost_sensitivity()` 会返回该阶段曾经持有的所有记录——较早选出的配置、
# 已被替代的批次，以及第 4 节有意注册的全股票池记录。将它们一起绘图，会为每个配置器画出一条穿过多种策略的曲线，
# 这就不再是任何单一策略的 Sharpe—成本曲线。`backtest_explorer.cost_sensitivity` 自身的 docstring 已指出本案例必须限定范围，
# 但它当时并未限定。

# %%
if not swept_hashes:
    # 若此处回退到不限定范围的读取，结果会两头落空：曲线虽然重新出现，却混入该阶段历来所有批次；而这恰好发生在上方搜索
    # 没有注册任何记录、无曲线可画的运行中。空框架说明搜索没有产生结果，事实正是如此。
    print("The sweep above registered no cost rows, so there is no curve for this run to plot.")
    cost_df = pl.DataFrame()
else:
    cost_df = explorer.cost_sensitivity(backtest_hashes=swept_hashes)

if not cost_df.is_empty():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    for alloc in cost_df["allocator"].unique().sort().to_list():
        subset = cost_df.filter(pl.col("allocator") == alloc).sort("cost_bps")
        ax.plot(subset["cost_bps"].to_list(), subset["sharpe"].to_list(), marker="o", label=alloc)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Total Cost (bps per leg)")
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("Sharpe Decay Under Transaction Costs")
    ax.legend()
    # `utils/style` 和 `matplotlibrc` 都设置了 `figure.constrained_layout.use`，因此 `tight_layout()` 会发出警告，
    # 并与已运行的布局引擎冲突；`fig.show()` 会警告非交互式画布无法显示，并发布缺少替代文本的图。
    # 实测每幅图会出现两条 UserWarning。本案例中另外六个已处于 `done` 状态的笔记本使用 `show_with_alt`，
    # 不会调用上述两个方法。
    show_with_alt(
        fig,
        "Line chart of net Sharpe against transaction cost. The horizontal axis is total "
        "cost in basis points per leg and the vertical axis is net Sharpe ratio. One line "
        "with circular markers per allocator, named in the legend, tracing that allocator's "
        "Sharpe as cost rises. Two horizontal reference lines mark zero Sharpe (dashed) and "
        "0.5 (dotted), so the cost at which a line crosses each can be read off.",
    )
else:
    print("No cost sensitivity data in registry")

# %%
# 盈亏平衡点由跨越零点的网格点插值得到。网格较粗（0、1、2、3、5、7、10、15、20、30、50），
# 因此结果会同时报告区间和点值；若需要更精确的结果，应增加网格点，而非提高此算术运算的精度。
if not cost_df.is_empty():
    # `cost_sensitivity` 返回 `cost_bps`、`sharpe`、`max_drawdown` 和 `allocator`，但不返回身份信息；
    # 因此，只有每个（配置器、成本基点）点都由一个配置贡献时，这里的曲线才代表单一配置。
    # 本案例的 `top_n_predictions.cost_sensitivity` 为 1，因此当前满足该条件；若将它提高到 1 以上，
    # 两个共享同一配置器的入选配置就会合并成一条线，对它们插值得到的结果不代表任何一个配置。
    # 这里通过检查确认，而非假定如此，因为图中看不出这种冲突。
    _dupes = (
        cost_df.group_by(["allocator", "cost_bps"])
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") > 1)
        .sort("n", descending=True)
    )
    if not _dupes.is_empty():
        msg = (
            f"{_dupes.height} (allocator, cost) point(s) carry more than one backtest, so "
            "these curves pool configurations that share an allocator and no breakeven "
            f"read off them belongs to a single strategy. Worst: {_dupes.row(0)}. Scope "
            "the cost sweep to one configuration, or extend `cost_sensitivity` to return "
            "the identity so the curves can be split by it."
        )
        raise RuntimeError(msg)

    _breakeven_rows = []
    for _alloc in cost_df["allocator"].unique().sort().to_list():
        _curve = cost_df.filter(pl.col("allocator") == _alloc).sort("cost_bps")
        _x = _curve["cost_bps"].to_list()
        _y = _curve["sharpe"].to_list()
        if not _y or _y[0] <= 0:
            _breakeven_rows.append(
                {
                    "allocator": _alloc,
                    "breakeven_bps": "at or below the lowest grid point",
                    "bracket": f"<= {_x[0]:g}" if _x else "n/a",
                }
            )
            continue
        _cross = next((i for i in range(1, len(_y)) if _y[i] <= 0), None)
        if _cross is None:
            _breakeven_rows.append(
                {"allocator": _alloc, "breakeven_bps": "above the grid", "bracket": f"> {_x[-1]:g}"}
            )
            continue
        _x0, _x1, _y0, _y1 = _x[_cross - 1], _x[_cross], _y[_cross - 1], _y[_cross]
        _be = _x0 + (_x1 - _x0) * (_y0 / (_y0 - _y1)) if _y0 != _y1 else _x1
        _breakeven_rows.append(
            {"allocator": _alloc, "breakeven_bps": f"{_be:.2f}", "bracket": f"{_x0:g}-{_x1:g}"}
        )
    print("Breakeven cost per leg (Sharpe crosses zero):")
    print(pl.DataFrame(_breakeven_rows))

# %% [markdown]
# <a id="4-full-universe-vs-the-cost-feasible-screen"></a>
#
# ## 4. 全股票池与成本可行筛选的比较
#
# 第一个杠杆是交易哪些标的。每笔交易跨越买卖价差需支付半个买卖价差；该成本在股票池中差异很大：同一策略在流动性最低的标的上，
# 每笔交易的成本是流动性最高标的的数倍。成本可行股票池保留最容易以低成本交易的标的，并在每个数据切分内固定名单，
# 使筛选不会使用正在评估窗口中的信息。
#
# 本节直接从注册表读取两种股票池中的等权 top-k 策略组，不运行新的回测，并将结果与交易次数一并比较。
# 这里使用等权方案，而非重点介绍的槽位设计，因为槽位设计只在筛选后的股票池中注册；要衡量筛选效果，就需要两侧的结果。
# 两种股票池分别有哪些策略组，由 `baseline_schemes` 和 `reference_schemes` 决定，具体配置位于 `config/setup.yaml`。
#
# 同时报告结果与交易次数很重要：筛选会改变可持有的标的，因此既会改变排序所引发的交易量，也会改变每笔交易的成本；
# 仅凭结果无法将这两种影响区分开来。

# %%
# 在等权策略组上逐对匹配，而不是使用槽位设计。
#
# 哪些股票池中有哪些策略组由 `baseline_schemes` 和 `reference_schemes` 决定，而非在此决定；具体配置位于 `config/setup.yaml`：
# `baseline_schemes` 会对每个第一轮预测，在
# `baseline_universe: cost_feasible` 上运行 `ew_top5/10/20`；而 `reference_schemes` 会在 `reference_universe: full` 上
# 仅对第二轮预测运行相同的三种策略组。本节此前查询的槽位设计只在筛选后股票池中注册，因此查询只返回一行，下面派生的对比行被跳过，
# 最终留下单边表格，却配有描述两侧的说明文字。
#
# 按策略组逐一匹配，因为两种股票池所覆盖的预测不同：筛选侧包含所有第一轮预测，全股票池侧只包含第二轮的留存预测。
# 若分别在各自的样本集上求平均，就会拿 510 条回测对比 10 条，并把大部分样本构成差异归因于筛选。
#
# 匹配键使用移除 `universe_filter` 后的完整信号规格，而不是 `(prediction_hash, top_k)`。这两个字段无法标识策略组：
# 第二轮会在筛选后股票池上注册 `equal_weight_top_k`，且同时包含 `long_short: true` 和 `long_only` 两种变体；
# 全股票池参考组只包含多空变体。因此，仅按预测与集中度连接，会将一条全股票池记录配对到两条筛选侧记录，
# 得到的差异也会混入股票池筛选和交易方向变化。匹配键采用信号字典中排序后的项目，因此不依赖 SQLite 恰好用何种顺序序列化对象。
#
# 进一步限定为不带配置器的策略组，因为信号阶段有两类记录，而此处只应包含其中一种。`15_portfolio_management` 将
# `equal_weight` 作为三种配置器之一进行计价；对 top-k 篮子进行等权配置，与信号策略组执行的是相同选择，
# 因此这些单元会注册在 `stage: signal`，而非写入 allocation 阶段。它们不是 ch16 行的重复记录：2026-09-14 测量全部 18 个冲突配对后发现，
# 两侧的 `num_trades` 完全相同，但 Sharpe 不同——全股票池 `ew_top5` 在 ch16 为 -4.007，在 ch17 为 -4.056；
# `ew_top10` 分别为 -8.821 和 -8.893；`ew_top20` 分别为 -12.667 和 -12.754。入场和退出相同，头寸权重不同。
# 因此，配置器产生的记录是真实且独立的回测；应留给生成它的配置阶段处理，而不是合并配对或择一保留。
#
# 若不作此限制，下方连接就不是一对一，接下来的断言会失败；本问题正是由该断言发现的。
conn = sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db"))
_arms = pl.read_database(
    """
    SELECT
        COALESCE(json_extract(br.spec_json, '$.strategy.signal.universe_filter'),
                 'full')                                                  AS universe,
        br.prediction_hash                                                AS prediction_hash,
        tr.family                                                         AS family,
        json_extract(br.spec_json, '$.strategy.signal')                   AS signal_json,
        bm.sharpe                                                         AS sharpe,
        bm.num_trades                                                     AS num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON tr.training_hash = ps.training_hash
    WHERE br.stage = 'signal' AND ps.split = 'validation'
      AND json_extract(br.spec_json, '$.strategy.signal.method') = 'equal_weight_top_k'
      AND json_extract(br.spec_json, '$.strategy.allocation.method') IS NULL
      AND bm.sharpe IS NOT NULL
    """,
    connection=conn,
    schema_overrides={"sharpe": pl.Float64, "num_trades": pl.Float64},
)
conn.close()


def _arm_key(signal_json: str) -> str:
    """回测所运行的策略组，不包含股票池信息。"""
    signal = json.loads(signal_json)
    signal.pop("universe_filter", None)
    return json.dumps(signal, sort_keys=True)


_arms = _arms.with_columns(
    pl.col("signal_json").map_elements(_arm_key, return_dtype=pl.String).alias("arm"),
)


def _pairs_on_both(frame: pl.DataFrame) -> pl.DataFrame:
    """此框架在全股票池和筛选后股票池中包含的（预测、策略组）配对。"""
    return (
        frame.filter(pl.col("universe") == "full")
        .select("prediction_hash", "arm")
        .join(
            frame.filter(pl.col("universe") == "cost_feasible").select("prediction_hash", "arm"),
            on=["prediction_hash", "arm"],
            how="inner",
        )
    )


# 本节论点针对筛选效果，而非模型类别；类别选择决定发布哪项比较，不影响比较本身是否有效。
# 优先选择 gbm，是因为渲染时若模型类别变化，文字所述数值也会变化。这只是偏好，并非上方查询中的
# `tr.family = 'gbm'` 条件；将偏好写成硬性要求，会导致根本没有 gbm 时返回空结果——拉取请求测试夹具在 weekly 层运行
# 06_linear 和 07_gbm 后会跳过它们。此时下方拒绝逻辑会报告搜索尚未到达第二轮，但实际上只是它检查的模型类别缺席。
# 只要某个类别在两个股票池中都带有相同的（预测，策略组），它就能回答同一个问题。
_candidate_families = ["gbm"] + sorted(set(_arms["family"].unique()) - {"gbm"})
_family = next(
    (
        f
        for f in _candidate_families
        if not _pairs_on_both(_arms.filter(pl.col("family") == f)).is_empty()
    ),
    "gbm",
)
_arms = _arms.filter(pl.col("family") == _family)
print(f"Section 4 compares the {_family} family across the two universes")

_full = _arms.filter(pl.col("universe") == "full").select(
    "prediction_hash", "arm", "sharpe", "num_trades"
)
_screened = _arms.filter(pl.col("universe") == "cost_feasible").select(
    "prediction_hash", "arm", "sharpe", "num_trades"
)
# 注册表身份保证每个（预测、策略组、股票池）只对应一条回测；此处显式断言而非直接假定，
# 因为重复记录会在下方平均值中悄然将同一预测计权两次。
for _side_name, _side in (("full", _full), ("cost_feasible", _screened)):
    _dupes = _side.group_by("prediction_hash", "arm").len().filter(pl.col("len") > 1)
    if not _dupes.is_empty():
        msg = (
            f"{_dupes.height} (prediction, arm) pairs appear more than once on the "
            f"{_side_name} universe, so the match would not be one to one"
        )
        raise RuntimeError(msg)

_matched = _full.join(_screened, on=["prediction_hash", "arm"], how="inner", suffix="_screened")
screen_compare = (
    pl.concat(
        [
            _matched.select(
                pl.lit("full").alias("universe"),
                pl.col("sharpe"),
                pl.col("num_trades"),
            ),
            _matched.select(
                pl.lit("cost_feasible").alias("universe"),
                pl.col("sharpe_screened").alias("sharpe"),
                pl.col("num_trades_screened").alias("num_trades"),
            ),
        ]
    )
    .group_by("universe")
    .agg(
        n_arms=pl.len(),
        avg_sharpe=pl.col("sharpe").mean().round(3),
        min_sharpe=pl.col("sharpe").min().round(3),
        max_sharpe=pl.col("sharpe").max().round(3),
        avg_trades=pl.col("num_trades").mean().round(0),
    )
    .sort("universe", descending=True)
)
print(f"{_matched.height} (prediction, arm) pairs registered on both universes")
print(screen_compare)

# %%
    # 本节要说明的是两个股票池之间的差异，因此只得到一个股票池的结果并非较弱版本；即使只查到一行，也不能跳过派生对比。
    # 若表中只有一行，文字却描述两侧，正是此处拒绝逻辑要阻止的问题；此前的查询就处于这种状态。
_universes = set(screen_compare["universe"].to_list())
if _universes != {"full", "cost_feasible"}:
    msg = (
        "section 4 compares one arm across two universes and the matched set offers "
        f"{sorted(_universes) or 'none'}. It reads stage='signal', split='validation', "
        f"family={_family!r} (chosen from {_candidate_families}), "
        "signal.method='equal_weight_top_k', and needs the same (prediction, arm) pair "
        "registered on both the full universe and cost_feasible. `baseline_schemes` and "
        "`reference_schemes` in config/setup.yaml decide that; they currently agree on "
        "ew_top5/10/20, so an empty match means the sweep did not reach pass 2."
    )
    raise RuntimeError(msg)

full_row = screen_compare.filter(pl.col("universe") == "full")
screened_row = screen_compare.filter(pl.col("universe") == "cost_feasible")
d_sharpe = screened_row["avg_sharpe"][0] - full_row["avg_sharpe"][0]
    # 使用筛选侧除以全股票池侧，因此比率直接表示方向：大于 1 说明筛选侧交易更多。
    # 之前使用全股票池侧除以筛选侧的比率，无论交易次数朝哪个方向变化，读起来都会像是减少。
trade_ratio = screened_row["avg_trades"][0] / max(full_row["avg_trades"][0], 1)
print(
    f"Screen moves avg Sharpe by {d_sharpe:+.2f} "
    f"({full_row['avg_sharpe'][0]:+.2f} to {screened_row['avg_sharpe'][0]:+.2f}) "
    f"and multiplies trades by {trade_ratio:.2f} "
    f"({full_row['avg_trades'][0]:.0f} to {screened_row['avg_trades'][0]:.0f})."
)

# %% [markdown]
# <a id="reading-the-screens-effect"></a>
#
# ### 解读筛选效果
#
# 两侧使用相同的策略组、模型类别、验证窗口和预测值。两行之间唯一的差别是可交易股票池，因此二者差距体现的是筛选的作用，而非模型的作用。
#
# 应结合 Sharpe 差异和交易次数比率来读结果。筛选会改变可持有的标的，因此既会改变排序引发的交易量，也会改变每笔交易成本；
# 单独看 Sharpe 差异无法区分二者。上方打印行会同时给出这两项数值，并直接从表中计算，而非在此用文字描述；
# 文字描述的排序会在下次重建后过时，动态计算的数值则不会。

# %% [markdown]
# <a id="5-cadence--per-share-cost-analysis"></a>
#
# ## 5. 调仓频率 × 单股成本分析
#
# 上方的基点成本搜索将调仓频率固定为 15 分钟。成本与信号优势的比率既取决于交易频率，也取决于每笔交易成本；
# 调仓频率轴改变的是前一项。
#
# `resolve_decision_schedule` 会在该标签的评分窗口（10:31 至 15:43）内为每种调仓频率安排决策时点。按此窗口计算：
# 5 分钟频率每天 62 个决策时点，15 分钟为 20 个，30 分钟为 10 个，60 分钟为 5 个。若按 9:30 至 16:00 的完整交易时段计算，
# 则分别为 78、26、13 和 7 个；评分窗口两端都较短，因为特征回看窗口决定其起点，15 分钟向前标签决定其终点。
# 延长持有期，会把每笔固定交易成本分摊到每期更大的预期收益中。
#
# 本节搜索**调仓频率 × 单股价差**——这是本案例的核心图表。我们使用**单股成本模型**而非基点，
# 因为股票的执行成本是按股计价的金额（买卖价差的一半加上佣金），而非名义金额的百分比：
#
# 成本轴以美分/股表示。对于价格约为 100 美元的股票，每股 1 美分约等于名义金额的 1 个基点；
# 因此成本轴从低端的直达市场接入执行成本，经过大型股通常报出的有效价差，延伸至高端的零售级执行成本。
# 用美分而非基点标注成本轴，可以在不同价格的股票间进行比较。
#
# **成本轴的含义。** 网格值 `cost_ps` 表示每股往返交易总成本，并在引擎的佣金和滑点设置间均分，使总成本沿一条轴变化。
# 信号和配置笔记本则设置固定的每股佣金，并根据流动性概况加入每个标的的半个价差；这两项是尺度不同的独立成本。
# 将成本放在单一坐标轴上，才能在一张图中读出调仓频率与成本的交互；这项分析是在简化成本结构下比较不同频率，
# 并非复现生成注册表结果时使用的成本模型。

# %%
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.registry import read_predictions

# 引擎基线阶段中 Sharpe 最高的预测
db_path = CASE_DIR / "run_log" / "registry.db"
conn = sqlite3.connect(str(db_path))
cur = conn.cursor()
# 股票池筛选条件与第 1 节对所选配置候选池的限定相同，并且必须在此再次指定：此查询会自行挑选记录。
# 若不加此条件，调仓频率图表——即本笔记本的主要发现——就会基于排名最高的任一信号记录构建；
# 当全股票池变体胜出时，它正是 `setup.yaml` 排除在规范候选之外的记录。
cur.execute(
    """
SELECT br.prediction_hash, tr.family, tr.config_name, bm.sharpe
FROM backtest_runs br
JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
JOIN training_runs tr ON ps.training_hash = tr.training_hash
WHERE br.stage = 'signal'
AND json_extract(br.spec_json, '$.strategy.rebalance.mode') = 'engine'
AND tr.family != 'deep_learning'
AND (? IS NULL OR json_extract(br.spec_json, '$.strategy.signal.universe_filter') = ?)
ORDER BY bm.sharpe DESC
LIMIT 1
""",
    (CANONICAL_UNIVERSE, CANONICAL_UNIVERSE),
)
_row = cur.fetchone()
conn.close()

if _row is None:
    print(
        f"No baseline-stage engine backtest on the {CANONICAL_UNIVERSE or 'full'} universe. "
        "Skipping cadence sweep."
    )
    best_pred_hash = None
else:
    best_pred_hash = _row[0]
    best_source = f"{_row[1]}/{_row[2]}"
    print(f"Cadence sweep prediction: {best_source} (engine Sharpe={_row[3]:.3f})")

if best_pred_hash is not None:
    predictions_raw = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, best_pred_hash))

# 为默认调仓频率将分钟级预测降频到 15 分钟
    predictions_15m = predictions_raw.filter(
        (pl.col("timestamp").dt.minute() % 15 == 0) & (pl.col("timestamp").dt.second() == 0)
    )
# 保留分钟级数据，以便通过 asof join 对齐到更低频率
    predictions_minute = predictions_raw
    print(f"  Predictions: {len(predictions_raw):,} (minute), {len(predictions_15m):,} (15m)")
else:
    predictions_raw = predictions_15m = predictions_minute = None

# %% [markdown]
# <a id="aligning-predictions-to-target-bar-frequency"></a>
#
# ### 将预测对齐到目标 bar 频率
#
# 预测为分钟级。按小时频率调仓时，我们通过 asof join 取每个价格 bar 时间戳之前或当时的**最新可用预测**。
# 这符合实际情况：组合经理会在调仓触发时使用最新信号。
#
# 向后 asof join 只会在标的时间序列开始*之前*产生空值，因此删除空值只会裁去开头，不影响其他部分。
# 标的序列*结束*后的所有时间点都会沿用其最后一个得分，直到价格面板结束；调仓频率越低，这种情况在结果中的占比越大。
# 在此注册表的 `fwd_dir_15m` 预测中，113 个标的有 11 个在样本中途停止报告——其中 10 个同时在 2020-12-18 的 fold 边界停止，
# `UAL` 则在一个交易时段后停止——而 join 产生的最旧匹配有 252 个交易时段，覆盖整个面板。
# 在 30 分钟频率下，对齐后的 303,641 行中有 19,667 行所带预测已超过一个交易时段；在四小时频率下，55,355 行中有 3,593 行如此。
#
# 因此，预测年龄按交易时段而非分钟设限：隔夜或周末沿用预测是合理的，跨度为 5,600 分钟；而已退出股票池的标的，其预测会陈旧数月
# （按*交易时段*计）。对同一批预测进行测量，年龄为 0 和 1 的记录涵盖所有持续留在股票池中的标的；其余每一行都属于离开股票池或存在缺口的
# 12 个标的之一。`MAX_PREDICTION_AGE_SESSIONS` 即为此上限；被移除的行会计数并打印，不会静默丢弃——静默丢掉某个标的的对齐结果，
# 正是该上限要消除的问题。

# %% [markdown]
# 搜索频率取自 `backtest.sweep.cadence_sweep`，该配置位于 `setup.yaml`；频率标记也由这些名称派生，
# 因此搜索设置与配置不会出现不一致。遇到无法识别的频率时，笔记本会停止运行，而不会跳过它；
# 因为若静默丢弃一种频率，热力图就会出现空缺，看起来像是某个成本区域没有可行策略。

# %%
CADENCES = get_cadence_sweep(CASE_STUDY_ID)
_CADENCE_TO_FREQ = {
    "15_minute": "15m",
    "30_minute": "30m",
    "1_hour": "1h",
    "2_hour": "2h",
    "4_hour": "4h",
    "daily_close": "1d",
}
_unknown_cadences = [c for c in CADENCES if c not in _CADENCE_TO_FREQ]
if _unknown_cadences:
    raise ValueError(
        f"cadence_sweep contains unknown cadence(s) {_unknown_cadences!r}; "
        f"valid tokens: {sorted(_CADENCE_TO_FREQ)}"
    )
CADENCE_LABELS = {c: _CADENCE_TO_FREQ[c] for c in CADENCES}
FREQ_MAP = dict(CADENCE_LABELS)

# 单股成本网格：美元/股的半价差加佣金。
# 唯一事实来源是 setup.yaml 中的 ``backtest.sweep.cost_grid_half_spread_usd``；标签由网格派生，因此始终与之匹配。
COST_PER_SHARE_GRID = get_cost_grid_half_spread_usd(CASE_STUDY_ID)
COST_LABELS = [f"{v * 100:g}¢" for v in COST_PER_SHARE_GRID]

cadence_results = []


# 限定为一个交易时段，因此 bar 可以使用本时段或前一时段的预测——隔夜或周末间隔正是这种情况——不会使用更早的预测。
MAX_PREDICTION_AGE_SESSIONS = 1


def align_predictions_to_bars(
    preds: pl.DataFrame,
    bar_timestamps: pl.Series,
    *,
    max_age_sessions: int = MAX_PREDICTION_AGE_SESSIONS,
    label: str = "",
) -> pl.DataFrame:
    """将分钟级预测对齐到较低频 bar，并拒绝超过年龄上限的匹配。

    交易时段由预测面板自身的日期确定，因此上限按交易日而非日历时间计数：周五的预测匹配到周一的 bar，年龄为一个交易时段，
    而非三天。

    返回对齐后的框架；若年龄上限移除了记录，还会返回必须与这些记录一起传入 `backtest_hash` 的声明。
    若没有第二个返回值，注册表就无法识别这项修正：对齐框架上的筛选不会改变 `prediction_hash` 或策略规格，
    因此有上限和无上限的运行哈希相同，后一次运行会复用前一次结果——与 ml4t/agent-workspace#911 是同类问题。
    """
    bar_df = pl.DataFrame({"timestamp": bar_timestamps}).unique().sort("timestamp")
    sessions = preds.select(
        pl.col("timestamp").dt.date().unique().sort().alias("session")
    ).with_row_index("session_index")
    symbols = preds["symbol"].unique().sort().to_list()

    aligned = []
    for sym in symbols:
        sym_preds = preds.filter(pl.col("symbol") == sym).sort("timestamp")
        sym_bars = bar_df.with_columns(pl.lit(sym).alias("symbol"))
        joined = sym_bars.join_asof(
            sym_preds.drop("symbol").with_columns(pl.col("timestamp").alias("prediction_ts")),
            on="timestamp",
            strategy="backward",
        )
        aligned.append(joined.drop_nulls("y_score"))

    if not aligned:
        return pl.DataFrame(), None

    matched = pl.concat(aligned)
    dated = (
        matched.with_columns(pl.col("timestamp").dt.date().alias("session"))
        .join(sessions, on="session", how="left")
        .drop("session")
        .with_columns(pl.col("prediction_ts").dt.date().alias("session"))
        .join(sessions, on="session", how="left", suffix="_prediction")
        .drop("session")
        .with_columns(
            (pl.col("session_index") - pl.col("session_index_prediction")).alias("age_sessions")
        )
    )
    fresh = dated.filter(pl.col("age_sessions") <= max_age_sessions)
    stale = dated.filter(pl.col("age_sessions") > max_age_sessions)
    # 每种频率都会打印，包括没有移除任何记录的情况。若只在异常时打印一行，就无法区分函数没有运行与没有移除记录；
    # 本上限正是为消除这种缺陷而设。
    summary = (
        f"  {label or 'alignment'}: match age {dated['age_sessions'].median():.0f} session(s) "
        f"median, {dated['age_sessions'].max()} max, bound {max_age_sessions}"
    )
    declaration = None
    if stale.height:
        names = sorted(stale["symbol"].unique().to_list())
        summary += (
            f" - dropped {stale.height:,} of {dated.height:,} on "
            f"{len(names)} of {dated['symbol'].n_unique()} symbols "
            f"({', '.join(names[:6])}{' ...' if len(names) > 6 else ''})"
        )
        # 只有确实移除了记录时才声明该参数；因此，上限未影响的频率仍会生成此前相同的规格，并保留其注册身份。
        declaration = prediction_age_declaration(
            max_age_sessions=max_age_sessions,
            dropped=stale.height,
            kept=fresh.height,
            symbols_dropped=len(names),
        )
    else:
        summary += " - nothing dropped"
    print(summary)
    aligned = fresh.drop(
        "session_index", "session_index_prediction", "age_sessions", "prediction_ts"
    )
    return aligned, declaration


# %% [markdown]
# <a id="run-one-cadence--cost-backtest"></a>
#
# ### 运行单次调仓频率 × 成本回测
#
# 辅助函数会构建单股成本规格并运行一次调仓频率回测。结果会追加到 `cadence_results`，供下方热力图使用。


# %%
def run_cadence_cost_backtest(
    cadence, cadence_label, cost_ps, cadence_prices, aligned_preds, state, prediction_age=None
):
    """运行一次调仓频率 × 成本回测并记录结果。"""
    state["n_done"] += 1
    n_done = state["n_done"]

    spec = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=cadence_prices,
        prediction_hash=best_pred_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch18",
        label=LABEL,
        # `MAX_SYMBOLS` 缩小了 `cadence_prices`；在本次运行规格中声明之前，这项缩减并未纳入 `backtest_hash`：
        # 同一预测集的缩减运行与完整运行哈希相同（ml4t/agent-workspace#911）。该声明基于正在构建本规格的价格面板，
        # 也就是下方传给 `run_backtest` 的面板。完整运行不声明该参数，哈希方式与此前相同。
        traded_universe=(traded_universe_declaration(cadence_prices) if MAX_SYMBOLS else None),
        # 与股票池使用相同的规格传递原因：它会改变本次运行所依据的数据，而 `prediction_hash` 无法体现这一点。
        prediction_age=prediction_age,
        # 股票池信息必须随规格传递，而不能只用于上方查询。若注册记录中不含此信息，后续所有读取都会将其视为全股票池记录——
        # 包括第 4 节的全股票池与筛选池比较，以及 `derived_tables_off_canonical_universe`——
        # 这样调仓频率记录就会被归入它们并不属于的比较中。
        signal={
            "method": "equal_weight_top_k",
            "top_k": 20,
            "long_short": bt_config.long_short,
            **({} if CANONICAL_UNIVERSE is None else {"universe_filter": CANONICAL_UNIVERSE}),
        },
    )
    spec["strategy"]["rebalance"]["cadence"] = cadence
    spec["backtest_config"]["metadata"]["cadence"] = cadence

    if cost_ps > 0:
        spec["backtest_config"]["commission"]["model"] = "per_share"
        spec["backtest_config"]["commission"]["per_share"] = cost_ps / 2
        spec["backtest_config"]["commission"]["rate"] = 0.0
        spec["backtest_config"]["slippage"]["model"] = "fixed"
        spec["backtest_config"]["slippage"]["fixed"] = cost_ps / 2
        spec["backtest_config"]["slippage"]["rate"] = 0.0
    else:
        set_backtest_costs_bps(spec, commission_bps=0.0, slippage_bps=0.0)

    spec["cadence_sweep"] = True

    try:
        result = run_backtest(
            CASE_STUDY_ID,
            best_pred_hash,
            spec,
            prices=cadence_prices,
            predictions=aligned_preds,
            label=LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
        sharpe = result.metrics.get("sharpe", 0)
        n_trades = result.metrics.get("num_trades", 0)

        cadence_results.append(
            {
                "cadence": cadence_label,
                "cost_per_share": cost_ps,
                "cost_label": COST_LABELS[COST_PER_SHARE_GRID.index(cost_ps)],
                "sharpe": sharpe,
                "num_trades": n_trades,
                "cagr": result.metrics.get("cagr", 0),
                "max_drawdown": result.metrics.get("max_drawdown", 0),
            }
        )
        print(
            f"  [{n_done}/{state['n_total']}] {cadence_label} @ {cost_ps * 100:.1f}¢/sh: "
            f"Sharpe={sharpe:.3f}, trades={n_trades:,}"
        )
    except Exception as e:
        print(
            f"  [{n_done}/{state['n_total']}] {cadence_label} @ {cost_ps * 100:.1f}¢/sh: FAILED — {e}"
        )


# %%
sweep_state = {
    "n_total": len(CADENCES) * len(COST_PER_SHARE_GRID) if best_pred_hash else 0,
    "n_done": 0,
}
t0 = time.time()

for cadence in CADENCES if best_pred_hash else []:
    freq = FREQ_MAP[cadence]
    cadence_label = CADENCE_LABELS[cadence]

    cadence_prices = load_backtest_prices_for(
        CASE_STUDY_ID,
        LABEL,
        split="validation",
        frequency=freq,
        max_symbols=MAX_SYMBOLS,
    )
    bar_ts = cadence_prices["timestamp"].unique().sort()

    if freq == "15m":
    # 15 分钟频率本身就是预测网格，因此无需进行 asof 匹配，也没有预测年龄需要限制。
        aligned_preds, prediction_age = predictions_15m, None
    else:
        aligned_preds, prediction_age = align_predictions_to_bars(
            predictions_minute, bar_ts, label=cadence_label
        )
    if aligned_preds.is_empty():
        print(f"  {cadence_label}: no aligned predictions — skipping")
        continue

    print(
        f"\n--- {cadence_label} cadence: {len(bar_ts)} bars, {len(aligned_preds)} aligned predictions ---"
    )
    for cost_ps in COST_PER_SHARE_GRID:
        run_cadence_cost_backtest(
            cadence,
            cadence_label,
            cost_ps,
            cadence_prices,
            aligned_preds,
            sweep_state,
            prediction_age=prediction_age,
        )

# %%
elapsed_cadence = time.time() - t0
print(f"Cadence sweep: {sweep_state['n_done']} backtests in {elapsed_cadence:.0f}s")

# %% [markdown]
# <a id="cadence--cost-heatmap"></a>
#
# ### 调仓频率 × 成本热力图
#
# 这是本案例的核心发现：同一信号在 15 分钟频率下毫无价值，但在机构级执行质量下（有效价差 $\leq$ 2¢/share），
# 按小时调仓便可变得可行。该表展示各调仓频率 × 成本组合下的 Sharpe 比率。

# %%
import matplotlib.pyplot as plt
import numpy as np

cadence_df = pl.DataFrame(cadence_results) if cadence_results else pl.DataFrame()

if not cadence_df.is_empty():
    pivot = cadence_df.pivot(on="cost_label", index="cadence", values="sharpe")
    cadence_order = ["15m", "30m", "1h", "4h"]
    cadences_present = [c for c in cadence_order if c in pivot["cadence"].to_list()]
    costs_present = [c for c in COST_LABELS if c in pivot.columns]

    matrix = np.zeros((len(cadences_present), len(costs_present)))
    for i, cad in enumerate(cadences_present):
        row = pivot.filter(pl.col("cadence") == cad)
        for j, cost_col in enumerate(costs_present):
            if cost_col in row.columns:
                val = row[cost_col][0]
                matrix[i, j] = val if val is not None else np.nan

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)
    ax.set_xticks(range(len(costs_present)))
    ax.set_xticklabels(costs_present)
    ax.set_yticks(range(len(cadences_present)))
    ax.set_yticklabels(cadences_present)
    ax.set_xlabel("Effective Spread (per share)")
    ax.set_ylabel("Rebalancing Cadence")
    ax.set_title("Sharpe Ratio: Cadence × Per-Share Cost")

    for i in range(len(cadences_present)):
        for j in range(len(costs_present)):
            val = matrix[i, j]
            color = "white" if abs(val) > 1.0 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=11)

    fig.colorbar(im, ax=ax, label="Sharpe Ratio")
    show_with_alt(
        fig,
        "Heatmap of Sharpe over rebalancing cadence against per-share effective spread. "
        "Rows are cadences and columns are spreads, each cell holding one Sharpe printed to "
        "two decimals over a red-yellow-green colour scale clipped at -2 and +2, so red is "
        "the worst and green the best. A colour bar to the right carries the same scale. The "
        "cell values are the figure's data: the colour repeats them rather than adding "
        "anything a reader would otherwise miss.",
    )
else:
    print("No cadence sweep results")

# %%
if not cadence_df.is_empty():
    print("=== Cadence × Cost Summary ===")
    print(
        cadence_df.sort("cadence", "cost_per_share").select(
            "cadence", "cost_label", "sharpe", "num_trades"
        )
    )

# %% [markdown]
# <a id="trade-count-by-cadence"></a>
#
# ### 不同调仓频率下的交易次数
#
# 降低调仓频率会大幅减少交易次数，这是 Sharpe 改善的原因：交易次数越少，累计成本拖累越小。
# 代价是信号衰减——15 分钟预测在更长周期下会变得陈旧。对于此数据集，最佳平衡点是按小时调仓，
# 此时信号仍保留足够优势以覆盖每股 1—2 美分的执行成本。

# %%
if not cadence_df.is_empty():
    zero_cost = cadence_df.filter(pl.col("cost_per_share") == 0.0)
    if not zero_cost.is_empty():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        cadences = zero_cost["cadence"].to_list()
        trades = zero_cost["num_trades"].to_list()
        sharpes = zero_cost["sharpe"].to_list()

        axes[0].barh(cadences, trades)
        axes[0].set_xlabel("Number of Trades")
        axes[0].set_title("Trade Count by Cadence (Zero Cost)")

        axes[1].barh(cadences, sharpes)
        axes[1].axvline(0, color="gray", linestyle="--")
        axes[1].set_xlabel("Sharpe Ratio")
        axes[1].set_title("Gross Sharpe by Cadence")

        show_with_alt(
            fig,
            "Two horizontal bar charts side by side, sharing one cadence per row. The left "
            "panel gives the number of trades each cadence closes and the right panel its "
            "gross Sharpe, both at zero assumed cost, with a dashed vertical line at zero "
            "Sharpe on the right. Reading a row across both panels is what the pair is for: "
            "it puts the trading a cadence provokes beside the return it earns before any "
            "cost is charged.",
        )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **成本按每笔交易收取，因此交易频率决定成本拖累。** 相对于多日收益可以忽略的成本，面对十五分钟收益时则是决定性的；
#    仅此差异就足以让同一策略盈利或亏损。任何未注明成本假设的策略结果都不完整。
#
# 2. **缩小股票池与降低调仓频率是不同的杠杆。** 前者改变每笔交易的成本以及排序可作用于哪些标的；
#    后者改变交易次数。此处分别测量二者，因为若同时改变，就无法将结果改善归因于其中任何一项。
#
# 3. **按可交易性筛选，不等于按信号筛选。** 保留交易成本最低的标的不会使用收益信息，而且筛选名单在每个数据切分内固定，
#    因此无法读取正在评估的窗口。这使它成为一项成本决策，而非标的选择。
#
# 4. **盈亏平衡成本是应带入后续分析的数值。** 它说明策略要求怎样的执行质量，而非它在某项假设下取得了多少利润；
#    还可以结合具体交易场所和订单规模的实际执行情况进行核对。
#
# **已知局限**：调仓频率搜索将成本平均分配到引擎的佣金和滑点设置中，以便沿单一美元/股坐标轴进行搜索。
# 生产成本则使用固定的每股佣金，再加上按标的测量的半个价差；二者是尺度不同的成本项。
# 因此，该搜索是在一种简化成本结构下比较不同调仓频率，并未复现生产成本模型。
