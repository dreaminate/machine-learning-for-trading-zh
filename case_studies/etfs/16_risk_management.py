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
# <a id="etf-risk-overlays-what-a-stop-costs-when-the-holding-period-is-a-month"></a>
#
# # ETF 风险覆盖：持仓期限为一个月时，止损要付出什么代价
#
# 风险覆盖是指在策略原本会平仓之前提前关闭持仓的一条规则。固定止损在亏损达到固定幅度时平仓，移动止损在回吐固定幅度的收益时平仓，时间退出则在持仓达到足够时长后平仓。
# 这些规则作为概念都没有争议，但它们对收益分布做的是同一件事：削去左尾；由于无法区分左右尾，也会削去一部分右尾。
#
# **再平衡频率使这成为一个真实问题，而非形式上的检查。**该策略持有基金一个月，随后重新排名。若止损在第 9 天触发，它并没有避免整月亏损；它只是提前 9 天结束持仓，
# 并让资金闲置，直到原本也会关闭持仓的再平衡时点。这是否有帮助，完全取决于基金在剩余日期中的表现，而这些在当时无人知晓。
#
# 因此，覆盖规则网格的阈值从非常严格到非常宽松都有；预计严格端会被普通的月内波动触发，而非策略真正需要响应的情况。本 notebook 要考察的是网格中的规则在何处从有害变为无害。
#
# **学习目标**
#
# - 说明仓位级风险规则会如何影响收益分布的两端，而不仅是左尾。
# - 说明为何需要结合策略持仓期限来解读规则触发频率。
# - 根据观测到的不利偏离分布，而非整数量级，校准移动止损阈值，并说明这会带来什么变化。
# - 将风险覆盖与其自身基线比较，而非与零比较。
#
# **书中参考**：第 19 章第 19.3 至 19.6 节。
#
# **前置条件**：[`15_portfolio_management`](15_portfolio_management.ipynb) 的资产配置阶段提供风险覆盖所应用的组合。
#
# **写入内容**：在 `stage='risk_overlay'` 下，为每个组合和风险控制项向 `backtest_runs` 写入一行；不会为未加覆盖的策略写入行，因此
# [`17_costs`](17_costs.ipynb) 会将本阶段与 `allocation` 和 `signal` 一起汇总，而非单独读取。
# [`20_strategy_analysis`](20_strategy_analysis.ipynb) 会读取整个流程，包括本阶段。

# %%
"""对领先的 ETF 配置组合应用仓位和组合风险覆盖。"""

import json
import time
import warnings

import plotly.graph_objects as go
import polars as pl

from case_studies.research import open_study, reuse_disclosure, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.registry import (
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABEL = ""
MAX_SYMBOLS = 0
# 0 表示使用所有已声明控制项；正数值分别限制仓位控制和组合控制的数量。
MAX_RISK_VARIANTS = 0
# None 表示使用案例研究配置的数量；整数值用于限制数量。
TOP_N_COMBOS = None
# 尽管下方不会读取这两个名称，此处仍保留绑定，以便测试框架强制使用预览层级并提供工作区——`tests/pm_helpers.py` 中的
# `_declares_tier_and_workspace` 会专门查找这一对变量。若没有它们，规范分支会在原地重新生成内容，而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-what-the-overlays-are-applied-to"></a>
#
# ## 1. 风险覆盖应用于哪些对象
#
# 这些组合是资产配置阶段的领先配置。此处不会重新选择：预测、集中度和配置器都严格沿用登记内容，唯一新增的是风险规则。这使每个风险覆盖的 Sharpe 可以与自身基线比较；
# [`17_costs`](17_costs.ipynb) 在本阶段之后运行，也会依据测量结果，而非流程顺序，决定采用覆盖后的组合还是未覆盖组合。
#
# **仓位规则需要逐 bar 引擎。**止损必须在持有期的每个 bar 上检查，才能确定是否触发；因此，若某案例研究通过权重与收益的向量化乘积计算回测，就无法表示止损规则。
# 本案例研究使用引擎运行，因此两类规则都可用；下方检查会报告具体模式，而非直接假定。

# %%
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label
IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")
print(f"Backtest mode: {'vectorized' if IS_VECTORIZED else 'engine'}")

# %% [markdown]
# **基线所来自的模型群体。**重新拟合会在同一模型群体名称下发布新一代，同时将被替代的版本及其回测结果留在登记表中。若对已退役基线应用覆盖，衡量的就是一条发布者已不再认可
# 的策略，而结果看起来却完全有效。对于从未被任何模型群体列出的基线也是如此：没有人将其退役，只有成员归属检查才能将其排除。

# %%
LIVE_PREDICTIONS = (
    split_unpublished_members(
        open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None),
        load_prediction_index(CASE_STUDY_ID, label=LABEL, split="validation"),
    )
    .live["prediction_hash"]
    .to_list()
)
if not LIVE_PREDICTIONS:
    raise RuntimeError(
        f"no live prediction sets for {CASE_STUDY_ID}/{LABEL}/validation; run 14_backtest first"
    )
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")

# %% tags=["results"]
top_combos = resolve_best_backtest_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="allocation",
    top_n=TOP_N_COMBOS,
    prediction_hashes=set(LIVE_PREDICTIONS),
)
if top_combos.is_empty():
    raise RuntimeError(
        "no allocation-stage backtests are registered, so there is nothing to overlay; "
        "run 15_portfolio_management first"
    )
# `resolve_best_backtest_runs` 会返回已保存的规格和 Sharpe，但不会返回其对应模型信息——模型系列和配置已被投影去除。模型信息从 explorer 中读取，并通过双方都包含的
# `backtest_hash` 字段连接。
explorer = BacktestExplorer(CASE_STUDY_ID)
sources = dict(
    explorer.best(stage="allocation", top_n=100000, label=LABEL, prediction_hashes=LIVE_PREDICTIONS)
    .select("backtest_hash", "source")
    .iter_rows()
)
for row in top_combos.iter_rows(named=True):
    allocator = strategy_view(json.loads(row["spec_json"])).get("allocation", {}).get("method")
    print(
        f"  baseline Sharpe={row['sharpe']:+.3f}  "
        f"{sources.get(row['backtest_hash'], 'unknown source')}  "
        f"alloc={allocator}  backtest={row['backtest_hash'][:8]}"
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} tradeable funds")

# %% [markdown]
# <a id="2-the-grid-and-where-the-thresholds-come-from"></a>
#
# ## 2. 网格与阈值来源
#
# 声明的网格使用了一组整数量级——止损阈值为 3%、5%、10% 和 15%，移动止损阈值从 1% 到 20%，时间退出点为 10、20 和 40 个 bar。读者自然会想到这些整数量级，
# 这正是值得对其进行测试的原因：对于日常波动约为 1% 的基金，1% 的移动止损可能会被普通波动触发，并不对应任何特殊事件。
#
# 校准阈值是另一种选择。**最大不利偏离**表示策略实际持有的仓位在平仓前最多向不利方向变动了多少。取该分布的一个百分位数，可依据本投资范围的实际波动单位设置阈值，
# 而非使用整数值；因此，位于第 25 百分位的规则会对偏离信号最不利的四分之一仓位触发，而其余仓位则等到再平衡时再处理。二者位于同一网格中，因此可直接比较。

# %%
declared_position = get_position_risk_controls(CASE_STUDY_ID)
position_controls = list(declared_position)
if not IS_VECTORIZED and "close" in prices.columns:
    calibrated = calibrate_trailing_stops(prices)
    declared_thresholds = {rc.get("threshold") for rc in declared_position}
    added = [rc for rc in (calibrated or []) if rc["threshold"] not in declared_thresholds]
    position_controls = declared_position + added
    print(
        f"MAE calibration added {len(added)} thresholds to the {len(declared_position)} declared"
        if added
        else "MAE calibration produced no threshold the declared grid does not already carry"
    )
else:
    print("MAE calibration skipped: no bar-level close prices to measure excursions on")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    print(f"Reduced run: at most {MAX_RISK_VARIANTS} controls of each kind")

print(f"Position controls:  {len(position_controls)}")
print(f"Portfolio controls: {len(portfolio_controls)}")
if not portfolio_controls:
    # 直接说明这一点，避免读者从下方只生成仓位规则的章节中自行推断。读者应当知道，这是 setup.yaml 中的声明，而非运行失败。
    print("  none declared for this case study, so only position rules are swept")
print(
    f"Grid: {len(top_combos)} combinations x "
    f"{len(position_controls) + len(portfolio_controls)} controls"
)

# %% [markdown]
# <a id="3-the-sweep"></a>
#
# ## 3. 搜索
#
# 配置权重针对每个组合只计算**一次**，然后在其所有风险变体中复用。权重取决于预测、集中度和配置器，而风险规则不会改变这些内容；否则，代价高昂的配置器会针对每条规则重复求解。

# %%
n_done = 0
served = 0
failures = []
sweep_start = time.monotonic()
# 读者需要同时了解两项事实：本次运行前该阶段已有哪些结果，以及本次执行实际完成了什么。热启动重跑时不会进行计算；若不区分二者，就会在瞬间报告搜索完成。
# 如果只报告本次运行计算的内容，则同一次重跑又会看起来像一个空阶段。
registered_before = load_existing_backtest_hashes(CASE_STUDY_ID, stage="risk_overlay")
print(f"Risk-overlay backtests already registered: {len(registered_before):,}")


def run_overlay(pred_hash, base_spec, predictions, weights, risk_block, name):
    """为一个组合登记一条风险覆盖规则，并记录任何失败原因。"""
    global n_done, served
    spec = clone_backtest_spec(base_spec)
    spec["chapter"] = "ch19"
    spec["strategy"]["risk"] = risk_block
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
            precomputed_weights=weights,
        )
    except Exception as error:
        failures.append({"control": name, "error": f"{type(error).__name__}: {error}"})
        return
    if result.backtest_hash in registered_before:
        served += 1
    n_done += 1
    print(
        f"    {name}: Sharpe={result.metrics.get('sharpe', 0):+.3f}, "
        f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
    )


for index, combo_row in enumerate(top_combos.iter_rows(named=True)):
    pred_hash = combo_row["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo_row["spec_json"]),
        prices=prices,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
    )
    allocator = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
    predictions = read_predictions(CASE_STUDY_ID, pred_hash)

    weights_started = time.monotonic()
    combo_weights = precompute_weights(
        predictions,
        base_spec,
        prices,
        label=LABEL,
        case_study=CASE_STUDY_ID,
        prediction_hash=pred_hash,
    )
    print(
        f"  combination {index + 1}/{len(top_combos)} ({allocator}): weights computed in "
        f"{time.monotonic() - weights_started:.0f}s"
    )

    if not IS_VECTORIZED:
        for rc in position_controls:
            rule = (
                {"type": rc["type"], "bars": rc["bars"]}
                if rc["type"] == "time_exit"
                else {"type": rc["type"], "threshold": rc["threshold"]}
            )
            run_overlay(
                pred_hash,
                base_spec,
                predictions,
                combo_weights,
                {"name": rc["name"], "position_rules": [rule]},
                rc["name"],
            )

    for rc in portfolio_controls:
        run_overlay(
            pred_hash,
            base_spec,
            predictions,
            combo_weights,
            {
                "name": rc["name"],
                "portfolio_limits": [{"type": rc["type"], "threshold": rc["threshold"]}],
            },
            rc["name"],
        )

print(
    f"\nRisk sweep in {(time.monotonic() - sweep_start) / 60:.1f} minutes: "
    f"{reuse_disclosure(n_done - served, served, len(failures))}"
)
if failures:
    failure_frame = pl.DataFrame(failures)
    print(f"{failure_frame.height} overlays failed. Distinct causes:")
    print(failure_frame.group_by("error").len().sort("len", descending=True))
else:
    print("no overlay failed")

# %% [markdown]
# <a id="4-what-each-rule-cost-and-what-it-bought"></a>
#
# ## 4. 各条规则的代价和收益
#
# `sharpe_delta` 表示相对于该覆盖所应用的资产配置阶段基线的变化，这是唯一能隔离出规则影响的比较。若与零比较，每一行看起来都会不错，因为策略在添加规则前已经为正。
#
# 只有在覆盖规则降低回撤**且**没有以牺牲 Sharpe 为代价时，才值得采用。单纯降低回撤可以通过减少持仓免费实现；需要判断的是，该规则是否找到了值得避免的亏损，
# 还是仅仅提前平仓。

# %% tags=["results"]
# 查询范围限定为本次运行推进的资产配置父项，而非其预测。一个预测可能对应多个资产配置组合——由配置器和 `top_k` 区分——因此若只按预测限定范围，`top_combos` 之外的组合
# 也会被纳入，其结果可能出现在报告的领先配置中。
_parents = []
for _row in top_combos.iter_rows(named=True):
    _view = strategy_view(json.loads(_row["spec_json"]))
    _parents.append(
        (
            _row["prediction_hash"],
            _view.get("allocation", {}).get("method", "equal_weight"),
            _view.get("signal", {}).get("top_k"),
        )
    )
risk_df = explorer.risk_impact(parents=_parents)
if risk_df.is_empty():
    raise RuntimeError("the risk-overlay stage registered no readable rows")
# 如果父资产配置不在登记表中，该覆盖就没有可供比较的基线，因此会列出它的名称，而不与并非其自身基线的结果进行排名。
_orphans = risk_df.filter(pl.col("baseline_sharpe").is_null())
if not _orphans.is_empty():
    print(
        f"Excluded, no matching parent allocation: "
        f"{', '.join(sorted(set(_orphans['risk_name'].to_list())))}"
    )
    risk_df = risk_df.filter(pl.col("baseline_sharpe").is_not_null())
if risk_df.is_empty():
    raise RuntimeError("no risk overlay could be matched to the allocation it modified")
risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta").sort(
    "sharpe_delta", descending=True
)

# %% tags=["results"]
for risk_type in risk_df["risk_type"].unique().sort().to_list():
    subset = risk_df.filter(pl.col("risk_type") == risk_type).sort("sharpe_delta", descending=True)
    leader = subset.row(0, named=True)
    print(
        f"{risk_type:15s} best of {subset.height}: {leader['risk_name']} "
        f"(Sharpe {leader['sharpe']:+.3f}, change {leader['sharpe_delta']:+.3f})"
    )
improving = risk_df.filter(pl.col("sharpe_delta") > 0)
print(f"\n{improving.height} of {risk_df.height} overlays raised the Sharpe of their baseline")

# %% [markdown]
# <a id="sharpe-against-drawdown-one-point-per-overlay"></a>
#
# ### Sharpe 与回撤的关系，每个覆盖规则对应一个点
#
# 纵轴表示相对于基线的 Sharpe 变化，横轴表示覆盖规则造成的回撤。左上方的规则降低了回撤而没有损失 Sharpe；左下方的规则通过牺牲收益换取了回撤降低；
# 右侧的规则两者都没做到。水平虚线表示基线：虚线下方的规则都使策略在关键指标上变差。

# %%
fig = go.Figure()
for risk_type in risk_df["risk_type"].unique().sort().to_list():
    subset = risk_df.filter(pl.col("risk_type") == risk_type)
    fig.add_trace(
        go.Scatter(
            x=subset["max_drawdown"].to_list(),
            y=subset["sharpe_delta"].to_list(),
            mode="markers",
            name=risk_type,
            text=subset["risk_name"].to_list(),
            hovertemplate="%{text}<br>drawdown %{x:.1%}<br>Sharpe change %{y:+.3f}<extra></extra>",
            marker=dict(size=9, opacity=0.8),
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_xaxes(title_text="Maximum drawdown under the overlay")
fig.update_yaxes(title_text="Change in Sharpe against the un-overlaid baseline")
fig.update_layout(
    title="Sharpe change against drawdown, one point per overlay",
    height=460,
    width=880,
    margin=dict(t=90),
)
_delta = risk_df["sharpe_delta"]
_dd = risk_df["max_drawdown"]
show_plotly_with_alt(
    fig,
    "Scatter of each risk overlay's change in Sharpe against the maximum drawdown it produced, one "
    "series per rule family, with a dashed line at no change. Counted from the frame: "
    f"{risk_df.height} overlays, Sharpe change from {_delta.min():+.3f} to {_delta.max():+.3f}, "
    f"drawdown from {_dd.min():.1%} to {_dd.max():.1%}, and "
    f"{int((_delta > 0).sum())} overlays above the baseline.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **止损押注的是下一步走势会延续，而策略的整体逻辑却是按月运作。**信号认为这些基金值得在接下来的一个月内持有。若某条规则在第 9 天平仓，就相当于用另一个信号——入场以来的价格走势——
# 覆盖原信号；
# - 上方网格会测量在各阈值下是否值得听从这个不同的信号。
#
# **阈值低于这些基金常见月内波动幅度时，止损就会造成损害。**它几乎会在每个仓位上触发，将月度策略变成一系列缩短持仓，并且每次都支付完整往返成本。对照表中最严格和最宽松
# 的几行：如果表现随阈值呈单向变化，那么网格测量的就是规则触发频率，而非它选择平仓对象的能力。
#
# **规则很少触发，并不意味着它没有作用。**这是需要对照表格核验的假设，而非预先接受的结论：即使阈值只被少数仓位触发，这些仓位仍会被移除；如果被移除的仓位后来都亏损了，
# 那么触发次数很少的规则也可能比频繁触发的规则更能改变 Sharpe。二者的区别不在触发次数，而在规则捕捉到了哪些仓位；Sharpe 旁边的回撤列会显示这一点。
#
# **根据不利偏离分布进行校准，阈值才真正对应这个投资范围。**对债券基金而言，3% 的含义与对杠杆商品基金不同；对二者采用同一个整数值，实际上是两条不同规则。
# 依据观测偏离的百分位数设定，才是统一的一条规则。
#
# **看变化，而非绝对水平。**此处所有覆盖规则都继承了原本为正的基线，因此某行 Sharpe 看起来不错，仍可能是让策略付出代价的规则。判断该规则是否值得保留，应看 `sharpe_delta` 列。
#
# **已知局限。**阈值是在用于策略选择的同一验证折上评估的，因此此处看起来最好的风险覆盖规则相当于在同一数据上被选了两次，而本阶段不会对此进行折减。MAE 校准读取的是
# 整段价格历史中的偏离，而非每折之前的训练窗口。该案例研究未声明组合层面的限制，因此这里没有关于这类限制的结论。此外，不会查看留出集。

# %% [markdown]
# **下一步**：[`17_costs`](17_costs.ipynb) 会对基线、资产配置搜索和本风险覆盖阶段中的胜出组合进行成本评估；随后 [`20_strategy_analysis`](20_strategy_analysis.ipynb)
# 会读取整个流程并打开留出集。
