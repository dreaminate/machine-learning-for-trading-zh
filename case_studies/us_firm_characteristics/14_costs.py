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
# <a id="us-firm-characteristics-cost-sensitivity"></a>
#
# # 美国公司特征：成本敏感性
#
# **第 18 章——交易成本与执行**
#
# 迄今报告的所有 Sharpe 都基于同一成本假设：`setup.yaml` 声明的佣金和滑点，并在每次调仓时按换手扣除。这个单一数值代表了全部执行成本，而且是在这些策略出现之前选定的。本笔记本要检验的是：如果这个数值设错了，结果会怎样？
#
# 问题不在于成本是否重要，而在于成本上升时结果会*多快*衰减。若策略的 Sharpe 随网格成本缓慢下降，说明其优势相对于交易成本较大，即使执行成本估错也能维持表现。若 Sharpe 急剧下跌，说明结果依赖成本假设而非信号；此时成本假设本身就是发现。
#
# 声明的成本水平位于扫描范围内部，而非端点，因此曲线会同时展示高于和低于其他笔记本所采用成本时的结果。
#
# 第 1–2 节会将成本敏感性回测写入注册表。第 3 节为只读，并从注册表读回结果。
#
# **教材对应：**第 18 章第 18.2–18.5 节
#
# **前置条件：**第 16 章回测、第 17 章资产配置笔记本，以及 [`13_risk_management`](13_risk_management.ipynb)。成本敏感性是最后一个筛选阶段：它扫描本案例最终报告的配置；该配置是综合基准、资产配置和风险叠加阶段后选出的，因此风险管理先于成本敏感性运行。

# %%
"""美国公司特征：成本。"""

import json
import time
from collections import Counter

import polars as pl

from case_studies.research import open_study, reuse_disclosure
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    set_backtest_costs_bps,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    backtest_dir,
    load_existing_backtest_hashes,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import get_cost_grid_bps
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
# 尽管下文不会读取，这两个名称仍保留在此：测试框架会据此强制使用预览模式并提供工作区。`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会精确查找这一对名称。缺少它们时，标准分支会原地重新生成；这需要 CI 检出中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取注册表之前，先打开研究。在预览等级下，打开研究会激活工作区，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；之后每次调用 `get_case_study_dir` 都会据此解析路径。若先构建 `CASE_DIR`、候选索引或 `BacktestExplorer`，它们会指向已发布的注册表，而本笔记本却会写入预览注册表，两者将无法对接。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

COST_GRID_BPS = get_cost_grid_bps(CASE_STUDY_ID)

# %% [markdown]
# <a id="1-which-run-is-swept"></a>
#
# ## 1. 扫描哪次运行
#
# 扫描只运行一个配置：本案例最终报告的配置。它是 `resolve_canonical_rank1_lineage` 在验证集上选出的第 1 名；此处通过 `resolve_solvent_carrier` 读取该配置，而不会重新排序。
#
# 本笔记本过去会重新排序，但即使涉及相同阶段，第二次排序也不等于同一次选择。标准解析器会在精确共有的时间戳范围内重新排序 `walk_forward_v2` 共形候选项，并应用 `LABEL_RESTRICTIONS`、`UNIVERSE_RESTRICTIONS` 和 `CARRIER_PINS`；旁边的 Sharpe 排序不包含这些操作。若两种排序不一致，本笔记本就会扫描一个本案例不报告的策略，而 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 则找不到本案例所报告策略的成本记录。
#
# `resolve_solvent_carrier` 也会拒绝净值已归零的所选配置。本案例采用无保证金追缴的多空策略，因此运行净值可能穿过零点，并在已不存在的余额上计算出 Sharpe；这样的 Sharpe 甚至可能排名第一。它会直接报错，而不会静默改为扫描第二名，因为共享解析器正是用来消除此类配置偏差的。
#
# 选中配置来自哪个阶段会明确打印，而不会预先假定。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)

    # 标签来自选中的配置，而非本案例声明的主标签。此处两者相同；从选中配置读取标签，可确保下方加载的价格与预测使用的正是该配置拟合和排序所用的标签。
if carrier["label"] != LABEL:
    print(f"Carrier is on {carrier['label']}, not the declared primary label {LABEL}.")
    LABEL = carrier["label"]

print(
    f"  Sharpe={carrier['val_sharpe']:.3f}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"max_drawdown={carrier['max_drawdown']:.3f}  bt_hash={carrier['val_backtest_hash'][:8]}"
)

# 风险叠加规则是否值得保留，应通过结果报告，而非预先假定。风险阶段会为每项命名控制规则登记一行，而未叠加策略不会登记，因此必须分别读取两组结果并求差值。差值为负表示该阶段的控制规则没有带来帮助，这是结果而非运行失败。
_best = {}
for _stage in ("risk_overlay", "allocation"):
    _frame = resolve_best_backtest_runs(
        CASE_STUDY_ID, LABEL, split="validation", stage=_stage, top_n=1
    )
    _best[_stage] = None if _frame.is_empty() else _frame["sharpe"][0]
if _best["risk_overlay"] is None:
    print(
        "  Risk overlay: no run registered, so the carrier above is un-overlaid. This "
        "case study declares position-level controls only and runs the vectorized "
        "path, where none of them can act."
    )
else:
    _delta = _best["risk_overlay"] - _best["allocation"]
    print(
        f"  Best overlaid {_best['risk_overlay']:.3f} vs best un-overlaid "
        f"{_best['allocation']:.3f}, difference {_delta:+.3f}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} assets")

# %% [markdown]
# <a id="2-cost-grid-sweep"></a>
#
# ## 2. 成本网格扫描
#
# 对每个入选运行，都在声明的成本网格中按每个水平重新回测，并将总成本平均分为佣金和滑点。策略的其他部分保持不变，因此各行之间唯一变化的是交易成本。
#
# 网格成本通过换手与策略发生作用；本面板每月调仓，因此换手较低：此处每月支付一次成本，而非每天支付，所以相同的基点成本对月度策略的影响远小于日频策略。这是调仓频率的属性，而非信号的优点；也正因为如此，下方曲线能在一个足以摧毁更高频策略的成本范围内保持平缓。
#
# 回测哈希涵盖完整策略规格，因此若相同规格的成本水平已登记，就会从注册表读取而不重新计算。下方摘要分别报告两件事：阶段包含多少结果——冷启动或复用运行都相同，这是读者需要的信息；本次执行实际做了什么，这是维护者需要的信息。若合并为一个数字，就无法区分；一次复用运行可能会在页面上声称执行了十一次实际上并未运行的回测。
#
# 三类执行计数相加后应等于尝试的成本水平数。`n_done` 统计尝试次数，因此失败项必须从已计算数中扣除，否则会被重复报告。
#
# 复用计数通过 `backtest_run_status` 查询；这是 `run_backtest` 作出读取决定时使用的同一调用，而不是用循环开始前的注册表快照检查哈希。二者的区别在于某行虽已登记，却没有 `daily_returns.parquet` 时：运行器会重新计算，而快照法会将其误计为复用，从而掩盖实际工作量。
#
# `run_backtest` 会在调用内部补齐配置器默认值，因此根据本笔记本持有的规格构造的哈希不一定是实际登记的哈希。该集合以运行器返回的哈希为键。

# %% tags=["results"]
n_total = len(COST_GRID_BPS)
n_done = 0
n_failed = 0
n_reused = 0
failures: Counter[str] = Counter()
swept_hashes: list[str] = []
reusable_before = {
    _hash
    for _hash in load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity")
    if (backtest_dir(CASE_STUDY_ID, _hash) / "daily_returns.parquet").exists()
}
t0 = time.time()

pred_hash = carrier["val_prediction_hash"]
base_spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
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

        swept_hashes.append(result.backtest_hash)
        if result.backtest_hash in reusable_before:
            n_reused += 1
        print(
            f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps:g} bps: "
            f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
        )
    except Exception as error:
        # 记录该失败而不将其吞掉：下方摘要会报告失败数，循环后的检查会在没有任何运行登记时拒绝继续。
        n_failed += 1
        failures[f"{type(error).__name__}: {error}"] += 1
        print(
            f"  [{n_done}/{n_total}] {alloc_method} @ {cost_bps:g} bps: "
            f"FAILED - {type(error).__name__}: {error}"
        )

elapsed = time.time() - t0
stage_total = len(load_existing_backtest_hashes(CASE_STUDY_ID, stage="cost_sensitivity"))
print(f"\nCost-sensitivity stage: {stage_total} backtests registered.")
print(
    f"This execution: {reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}, "
    f"over {n_done} of {n_total} declared levels "
    f"attempted in {elapsed:.0f}s."
)
for reason, count in failures.most_common():
    print(f"  {count:>3} x {reason[:150]}")

# %% [markdown]
# 第 3 节会读取注册表，而非上方循环的即时结果；因此，如果扫描一次都没有写入，和扫描全部写入，在该节看来会完全相同：曲线会根据之前运行留下的记录绘制。仅统计失败数还不够，因此只要有失败就会停止笔记本。
#
# 任何失败都会使其停止，而非只有全部失败才停止。第 3 节会告诉读者每个成本水平都已打印，而且网格上端决定曲线是否会在网格内降至零；因此，单个缺失水平就可能是本节所关注的那个水平。有缺口的网格并不只是更小的网格。

# %%
if n_failed:
    raise RuntimeError(
        f"{n_failed} of {n_total} cost levels failed, so the grid section 3 renders is "
        "incomplete. Its prose tells the reader every level is shown and that the top of "
        "the grid decides whether the curve reaches zero inside it, and a missing level "
        "may be exactly that one - so a partial sweep is not a partial result here."
    )

# %% [markdown]
# <a id="3-cost-sensitivity-analysis"></a>
#
# ## 3. 成本敏感性分析
#
# 本节为**只读**：从注册表读回成本敏感性记录。
#
# 曲线要关注的是斜率，而非高度。高度是前面笔记本已报告的 Sharpe，继承了那些阶段的选择结果。斜率提供了新信息，说明该 Sharpe 在多大程度上源于执行假设，而非信号本身。若曲线在网格范围内降至零，就能指出策略不再值得交易的成本水平；若未降至零，只能说明盈亏平衡点在测试范围之外，这一结论比看起来更弱。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %% [markdown]
# 查询范围限制为上方扫描登记的回测，而非这些回测所用的预测。成本敏感性表会累积不同运行和标签的记录；每当上游阶段重新运行，传入本笔记本的选择也会变化。若不限制查询范围，就会将当前曲线与此前所有曲线合并，并按配置器绘制为同一条序列。
#
# 预测不等于策略，因此仅按预测限制范围还不够。已停用的 `walk_forward_v2` 共形扫描及取代它的 `walk_forward_v3` 扫描，使用的是同一预测集；二者都在注册表中，配置器名称也都是 `conformal_weighted`。因此，若只按预测查询，就会在同一个配置器名称下返回 22 行记录，并将两代结果画成一条线。

# %%
cost_df = explorer.cost_sensitivity(backtest_hashes=swept_hashes)

# %% [markdown]
# 下图展示成本曲线的斜率，曲线依据下方这些记录绘制。若读者要将衰减速度与自己的成本估计比较，就需要每个成本水平的具体值；从曲线上读取并不等同于拥有这些数值。此处会打印所有水平，而非使用 Polars 默认的十行，因此决定曲线是否在网格内降至零的最高成本水平不会被省略。

# %% tags=["results"]
if cost_df.is_empty():
    print("No cost sensitivity data in registry")
else:
    with pl.Config(tbl_rows=cost_df.height):
        print(cost_df.sort("allocator", "cost_bps"))

# %%
import matplotlib.pyplot as plt

if not cost_df.is_empty():
    fig, ax = plt.subplots(figsize=(10, 4))

    for alloc in cost_df["allocator"].unique().sort().to_list():
        subset = cost_df.filter(pl.col("allocator") == alloc).sort("cost_bps")
        ax.plot(subset["cost_bps"].to_list(), subset["sharpe"].to_list(), marker="o", label=alloc)

    ax.axhline(0, color=COLORS["recede"], linestyle="--", alpha=0.7)
    # 标出声明的成本水平，让读者看清本案例其余部分采用曲线中的哪一段，以及哪些部分属于反事实。
    declared_bps = bt_config.commission_bps + bt_config.slippage_bps
    ax.axvline(declared_bps, color=COLORS["amber"], linestyle=":", alpha=0.8)
    ax.annotate(
        "declared",
        xy=(declared_bps, ax.get_ylim()[0]),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=8,
        color=COLORS["amber"],
    )
    ax.set_xlabel("Commission plus slippage charged per leg (bps)")
    ax.set_ylabel("Sharpe, net of the charge")
    add_message_title(
        ax,
        "No level in the 50 bps grid turns the edge negative",
        subtitle="Validation months; the strategy is unchanged, only what it pays to trade",
    )
    ax.legend(frameon=False)
    # 不调用 tight_layout()：仓库范围内的 matplotlibrc 将 `figure.constrained_layout.use: True` 设为默认值；在此基础上调用 tight_layout() 会使 matplotlib 切换布局引擎，并在图下方的 stderr 区块中输出提示。
    show_with_alt(
        fig,
        "Line chart of validation Sharpe against the total commission and slippage "
        "charged per leg, from zero to fifty basis points. The line starts just under "
        "3.66 and falls almost straight to about 3.36 at the right edge, staying far "
        "above the dashed zero reference across the whole grid. A dotted vertical "
        "marker near the left shows the cost level the rest of the case study was "
        "charged at, with most of the swept range lying to its right.",
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够证明什么，不能证明什么
#
# 这条曲线说明的是一个策略的表现，而非整个结果面。它在每个成本水平下重新运行验证集 Sharpe 最高的单个策略，因此回答的是：若执行成本不同，*该策略*的结果会如何变化。它并未说明不同成本假设会不会选出另一种策略——这是更大的问题，因为产生当前运行的筛选本身，就是依据声明成本水平下的结果进行的。
#
# 曲线高度继承了之前每个阶段的选择结果，不应将其解读为策略未来收益的估计。斜率才是本笔记本独有的信息，也是策略分析笔记本所使用的信息。
#
# 所有结果均来自验证月份。此处不会读取留出期，也不会据其进行选择；留出期会一直保持未触碰状态，直到策略分析笔记本使用。
#
# **接下来：**[`15_holdout_predictions`](15_holdout_predictions.ipynb) 会使用留出窗口之前的历史数据重新拟合上方扫描的配置；[`16_holdout_backtest`](16_holdout_backtest.ipynb) 会对其进行交易回测；[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会将本次扫描与留出期结果一起读取。风险管理不再是下一步：它已在本笔记本之前运行，其结果也是上方筛选所依据的阶段之一。
