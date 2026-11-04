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
# <a id="anatomy-of-engine-divergence"></a>
#
# # 引擎差异剖析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 将相同信号交给两个回测引擎，得到的业绩记录不会相同，而差异往往不在信号本身。它们来自执行方面的决策——再平衡时先处理哪一边、是否允许持有小数股、是否预留现金支付佣金——多数库会替你作出这些决策，却很少明确说明。
#
# `BacktestConfig` 将每项决策都作为具名字段公开，因此本 notebook 可以固定一个策略，每次只改变其中一项。这样，“两个引擎结果不一致”就变成了可衡量的差异：多少来自股数取整、多少来自现金缓冲、多少来自两者的交互，又有多少无法由这些因素解释。
#
# 四项结果中有一项是零效应，它与其他三项同样重要：配置中允许修改的设置可能根本无法生效，因为 Broker 上游的组件已经替它决定了相关行为。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 构建一套受控的参考配置，明确指定每项执行字段，避免库的默认设置以后变化、实验却在不知情的情况下跟着改变。
# - 每次只改变一项执行字段，并以期末价值金额和实际成交笔数衡量其影响。
# - 在将结果归因于某项设置之前，先检查它是否到达了预期的代码路径。
# - 解读无法直接相加的分解结果：既单独衡量各项影响，也衡量其联合影响，并将残差视为一个数值，而非错误。
#
# <a id="book-reference"></a>
#
# ## 教材参考
# 第 16 章第 16.3 节（回测引擎比较）。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - [`06_linear`](../case_studies/etfs/06_linear.ipynb)：生成供本 notebook 读取的 ETF 预测产物。这里不会重新拟合模型；信号预先计算好，并在整个过程中保持不变。
# - `06_framework_parity`：展示同一实现差异，但不进行分解。

# %%
"""引擎差异剖析：执行机制如何改变回测结果。"""

import copy
from datetime import datetime

import matplotlib.pyplot as plt
import polars as pl
from ml4t.backtest import BacktestConfig, DataFeed, Engine
from ml4t.backtest.config import (
    CommissionType,
    ExecutionMode,
    ExecutionPrice,
    FillOrdering,
    RebalanceMode,
    ShareType,
    SlippageType,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from validation.adapters.ml4t_adapter import (
    PrecomputedWeightStrategy,
    _align_prices_to_weight_window,
    _convert_result,
    _filter_late_assets,
)
from validation.adapters.vectorbt_adapter import run_vectorbt
from validation.weights import load_case_study_data

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"
INITIAL_CASH = 1_000_000

# %% [markdown]
# <a id="1-load-the-shared-signal"></a>
#
# ## 1. 加载共用信号
#
# 预测来自 ETF 线性模型流程的验证窗口；这里读取预测，不重新计算。构建投资组合之前，先将可交易资产集合固定为首个信号日已有价格历史的资产，确保下方任何配置都不会在中途增加或减少资产，也就不会让运行差异来自资产集合。
#
# 本 notebook 固定以下设置：
#
# **案例研究和标签。**决定读取哪个预测产物。该选择会影响下方所有数值的水平，但不会影响各配置间的比较，因为它们读取的是同一份产物。
#
# **初始资金。**这是会改变比较结论的一项设置。整数股取整对每笔交易造成固定金额的误差，但该误差占不断增长账户的比例会逐渐缩小，因此账户规模决定了整数股限制究竟只是取整细节，还是实际约束。

# %%
prices, signals, initial_weights, meta = load_case_study_data(CASE_STUDY, LABEL)
cost_rate = meta["cost_bps"] / 10_000

if initial_weights.empty:
    raise RuntimeError(
        "No validation weights were produced for this case study. "
        "Run the prerequisite prediction pipeline before executing this notebook."
    )

print(f"Case Study: {meta['case_study']}")
print(f"Label: {meta['label']} (pre-computed linear validation predictions)")
print(f"Signal universe: {meta['n_assets']} assets, {meta['n_signal_dates']} signal dates")
print(f"Cost: {meta['cost_bps']} bps ({cost_rate:.4f})")
print(f"Period: {initial_weights.index[0].date()} to {initial_weights.index[-1].date()}")

# %% [markdown]
# <a id="turn-predictions-into-target-weights"></a>
#
# ### 将预测转换为目标权重
#
# 横截面排名需要规定当排名无法区分资产时该如何处理。若不明确规定，即使运行同一代码，也可能得到不同持仓组合。这里需要处理两种情况。
#
# 如果一个横截面中的所有预测值都相同，就不存在任何排名信息。排序结果只会取决于数据行的原始顺序，因此从中取前几名只是文件顺序造成的假象。本 notebook 在这些日期改为对整个可交易资产集合等权持有，并统计这类日期，方便读者了解它们占样本的比例。
#
# 若并列值跨越五分位截点，则排名信息本身有效，但边界不明确。将 `symbol` 升序作为第二排序键，就能确保每次运行都以相同方式处理边界。


# %%
def select_cross_section(cross_section, tradable_assets):
    """使用已说明的确定性并列处理规则筛选一个横截面。"""
    ranked = cross_section.sort(["prediction", "symbol"], descending=[True, False])
    top_n = max(1, ranked.height // 5)
    if ranked["prediction"].n_unique() == 1:
        return tradable_assets, True, False

    cutoff = ranked["prediction"][top_n - 1]
    above = ranked.filter(pl.col("prediction") > cutoff).height
    at_or_above = ranked.filter(pl.col("prediction") >= cutoff).height
    cutoff_tie = above < top_n < at_or_above
    return ranked["symbol"].head(top_n).to_list(), False, cutoff_tie


# %%
def form_tie_aware_weights(signals, tradable_assets, min_assets):
    """应用不受排列顺序影响的横截面筛选规则。"""
    selections = []
    all_equal_dates = 0
    cutoff_tie_dates = 0
    for timestamp in signals["timestamp"].unique().sort():
        cross_section = signals.filter(pl.col("timestamp") == timestamp)
        if cross_section.height < min_assets:
            continue
        selected, all_equal, cutoff_tie = select_cross_section(cross_section, tradable_assets)
        all_equal_dates += int(all_equal)
        cutoff_tie_dates += int(cutoff_tie)
        weight = 1.0 / len(selected)
        selections.append(
            pl.DataFrame(
                {"timestamp": [timestamp] * len(selected), "symbol": selected}
            ).with_columns(pl.lit(weight).alias("weight"))
        )
    selected_long = pl.concat(selections)
    weights = selected_long.pivot(on="symbol", index="timestamp", values="weight").sort("timestamp")
    missing = [symbol for symbol in tradable_assets if symbol not in weights.columns]
    weights = weights.with_columns(*(pl.lit(0.0).alias(symbol) for symbol in missing))
    weights_pd = weights.select("timestamp", *tradable_assets).to_pandas().set_index("timestamp")
    return weights_pd.fillna(0.0), all_equal_dates, cutoff_tie_dates


# %% [markdown]
# `build_tradable_weights` 会在应用策略前固定资产集合，然后消除将 1 除以资产数量后产生的浮点余数。该余数只有几个 10^-16，在其他情形中可以忽略；但若某行权重之和略低于 1，引擎持有的总权重也会略低于目标。比较引擎时，差异可能只有几个基点，因此必须去掉该余数。余数会加到一只已持有资产上，并按 symbol 排序后确定该资产，确保每次运行选择一致。


# %%
def build_tradable_weights(prices, signals, seed_weights, min_assets):
    """在构建投资组合前固定可交易资产集合，并对每行权重进行归一化。"""
    prices_f, seed_weights_f = _filter_late_assets(prices, seed_weights)
    tradable_assets = sorted(prices_f["symbol"].unique().to_list())
    signals_f = signals.filter(pl.col("symbol").is_in(tradable_assets))
    weights_f, all_equal_dates, cutoff_tie_dates = form_tie_aware_weights(
        signals_f, tradable_assets, min_assets
    )
    weights_f = weights_f.div(weights_f.sum(axis=1), axis=0)

    residual = 1.0 - weights_f.sum(axis=1)
    for timestamp, adjustment in residual.items():
        anchor = weights_f.loc[timestamp][weights_f.loc[timestamp] > 0].index[0]
        weights_f.at[timestamp, anchor] += adjustment

    removed_assets = sorted(set(seed_weights.columns) - set(seed_weights_f.columns))
    prices_f, weights_f = _align_prices_to_weight_window(prices_f, weights_f)
    tie_policy = {"all_equal": all_equal_dates, "cutoff_ties": cutoff_tie_dates}
    return prices_f, weights_f, removed_assets, tie_policy


# %% [markdown]
# 下方检查通过可执行断言实现，而非只在文字中说明：每个基准权重行都必须恰好加总为 1，否则运行就会停止。还要查看打印的“全体预测相同”日期数——这些日期上模型无法区分资产，投资组合会持有整个资产集合；如果这类日期占比很高，下方的比较就有一部分是在比较等权再平衡。

# %%
prices_f, weights_f, removed_assets, tie_policy = build_tradable_weights(
    prices, signals, initial_weights, meta["min_assets"]
)
baseline_weight_sums = weights_f.sum(axis=1)
if not baseline_weight_sums.eq(1.0).all():
    raise RuntimeError("Tradable-universe target weights are not fully invested")

print(f"Comparison universe: {weights_f.shape[1]} assets")
print(f"Excluded late starters: {', '.join(removed_assets) if removed_assets else 'none'}")
print(f"Executable window: {weights_f.index[0].date()} to {weights_f.index[-1].date()}")
print(f"All-equal dates using the full universe: {tie_policy['all_equal']}")
print(f"Cutoff ties resolved by symbol: {tie_policy['cutoff_ties']}")
print(
    f"Baseline allocation range: {baseline_weight_sums.min():.6f} "
    f"to {baseline_weight_sums.max():.6f}"
)


# %% [markdown]
# `run_with_config` 会将 `BacktestConfig` 传给使用预先计算权重的策略，并返回标准化结果；下游单元通过传入不同配置，每次隔离一种执行机制。


# %%
def run_with_config(config, target_weights=weights_f):
    """使用明确指定的 BacktestConfig 运行 ml4t-backtest，并返回 BacktestResult。"""
    allow_frac = config.share_type == ShareType.FRACTIONAL
    rebalance_cfg = RebalanceConfig(
        allow_fractional=allow_frac,
        min_trade_value=0.0,
        min_weight_change=0.0,
        rebalance_mode=config.rebalance_mode,
    )

    weight_dict: dict[datetime, dict[str, float]] = {}
    for ts in target_weights.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = target_weights.loc[ts]
        w = {c: float(row[c]) for c in target_weights.columns if row[c] > 0}
        if w:
            weight_dict[ts_dt] = w

    executor = TargetWeightExecutor(config=rebalance_cfg)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices_f)
    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()
    return _convert_result(result, config.preset_name or "custom", config.initial_cash)


# %% [markdown]
# `metrics_row` 会从 `BacktestResult` 中提取可比较字段，供每次比较后显示的 DataFrame 摘要使用。


# %%
def metrics_row(r):
    """从 BacktestResult 中提取关键指标。"""
    return {
        "final_value": round(r.final_value),
        "return_pct": round(r.total_return * 100, 2),
        "sharpe": round(r.metrics.get("sharpe", 0), 3),
        "max_dd_pct": round(abs(r.metrics.get("max_drawdown", 0)) * 100, 2),
        "trades": r.n_trades,
        "commission": round(r.metrics.get("total_commission", 0)),
    }


# %% [markdown]
# <a id="2-the-controlled-reference"></a>
#
# ## 2. 受控参考配置
#
# 下方所有结果都与同一配置比较；即便某个字段取值恰好等于库的默认值，也会显式设置。这样做是因为预设会变化，而继承默认值的实验会在库默认值改变时悄然变化。
#
# 参考配置在下一根 K 线开盘成交，允许分数股，先处理出场再处理入场，根据同一份交易前快照计算再平衡目标，并按百分比收取佣金。滑点关闭，因此每项比较中的成本只有佣金，不会让某个变体同时受到两个因素影响。


# %%
def make_reference():
    """创建明确指定参数的受控参考配置。"""
    config = BacktestConfig.from_preset("default")
    config.initial_cash = INITIAL_CASH
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = cost_rate
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0
    config.execution_mode = ExecutionMode.NEXT_BAR
    config.execution_price = ExecutionPrice.OPEN
    config.share_type = ShareType.FRACTIONAL
    config.fill_ordering = FillOrdering.EXIT_FIRST
    config.rebalance_mode = RebalanceMode.SNAPSHOT
    return config


baseline_config = make_reference()
r_baseline = run_with_config(baseline_config)
eq_base = r_baseline.equity_curve

print("Controlled reference:")
print(f"  Final Value:  ${r_baseline.final_value:,.0f}")
print(f"  Total Return: {r_baseline.total_return:.2%}")
print(f"  Sharpe:       {r_baseline.metrics.get('sharpe', 0):.3f}")
print(f"  Max Drawdown: {r_baseline.metrics.get('max_drawdown', 0):.2%}")
print(f"  Trades:       {r_baseline.n_trades:,}")

# %% [markdown]
# <a id="3-share-type-fractional-or-whole-shares"></a>
#
# ## 3. 股份类型：分数股还是整数股
#
# 分数股账户可以精确达到目标权重，因为任意金额都能换算为对应持仓。整数股账户则不能，产生的偏差也不是对称噪声，而是由两种不同效应造成。
#
# 第一种效应是取整。每笔订单都会取整为整数股，因此持仓会略高于或低于目标。偏差最多为一股，是固定的美元金额；随着账户增长，它所占比例会逐渐缩小。
#
# 第二种效应是订单消失，而且不会随着账户增长而缩小。当目标变化对应的数量小于半股时，取整后订单数量为零，不会提交订单。持仓不会逐步靠近目标，而会维持原状，直到目标变化足够大、值得交易一整股。应同时查看交易笔数和投资组合价值，因为这两种效应会体现在不同列中。

# %%
integer_config = make_reference()
integer_config.share_type = ShareType.INTEGER

r_integer = run_with_config(integer_config)

table = pl.DataFrame(
    [
        {"config": "Fractional (reference)", **metrics_row(r_baseline)},
        {"config": "Whole shares", **metrics_row(r_integer)},
    ]
)
table

# %%
eq_int = r_integer.equity_curve
common_int = eq_base.index.intersection(eq_int.index)

diff_int = (eq_base.loc[common_int] - eq_int.loc[common_int]) / eq_base.loc[common_int] * 100
val_diff_int = r_baseline.final_value - r_integer.final_value
integer_gap_bps = val_diff_int / r_baseline.final_value * 10_000

# %% [markdown]
# 两条价值路径绘制在同一坐标轴上，下方面板放大显示两者之间的差距；在投资组合价值的尺度上，该差距太小，难以直接观察。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], height_ratios=[2, 1], sharex=True)

axes[0].plot(
    eq_base.loc[common_int].index,
    eq_base.loc[common_int].values,
    color=COLORS["blue"],
    label="Fractional",
)
axes[0].plot(
    eq_int.loc[common_int].index,
    eq_int.loc[common_int].values,
    label="Whole shares",
    color=COLORS["neutral"],
    linewidth=1,
    linestyle="--",
)
axes[0].set_ylabel("Portfolio value (USD)")
axes[0].legend()
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
add_message_title(
    axes[0],
    "Equity under fractional and whole-share sizing",
    subtitle="ETF linear-model signals, one configuration field changed from the reference",
)

axes[1].fill_between(common_int, diff_int.values, alpha=0.5, color=COLORS["amber"])
zero_line(axes[1])
axes[1].set_ylabel("Fractional minus whole (%)")
axes[1].set_xlabel("Date")

show_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel plots portfolio value under "
        "fractional sizing in navy and under whole-share sizing as a dashed grey line. The "
        "lower panel is fractional minus whole as a percentage of the fractional run, with a "
        "line at zero. The two runs differ in one configuration field and nothing else, so "
        "the lower panel isolates what rounding an order to whole shares costs."
    ),
)

print(
    f"\nFinal value difference: ${val_diff_int:,.0f} ({val_diff_int / r_baseline.final_value:.3%})"
)
print(
    f"Trade count: {r_baseline.n_trades:,} vs {r_integer.n_trades:,} "
    f"(delta: {r_baseline.n_trades - r_integer.n_trades:,})"
)

# %% [markdown]
# <a id="4-fill-ordering-and-a-setting-that-never-takes-effect"></a>
#
# ## 4. 成交顺序，以及一个从未生效的设置
#
# 同一次再平衡既包含卖出也包含买入，因此必须先处理其中一方；对没有保证金的仅做多账户而言，先后顺序很重要。`FillOrdering.EXIT_FIRST` 要求 Broker 先成交卖单，使所得资金可用于买入。`FillOrdering.FIFO` 则按提交顺序成交，因此较早提交的买单可能耗尽后续买单所需的现金，导致后续订单因资金不足被拒绝。
#
# 这就是该设置的含义。但它是否真正产生影响是另一个问题；将结果归因于该设置之前，必须先验证这一点。这里同时测试两种股份类型：分数股运行不会受影响的显而易见原因是它从未耗尽现金；这一原因可以用于预测整数股运行，并通过实验检验。

# %%
fifo_config = make_reference()
fifo_config.fill_ordering = FillOrdering.FIFO
r_fifo = run_with_config(fifo_config)

integer_fifo_config = make_reference()
integer_fifo_config.share_type = ShareType.INTEGER
integer_fifo_config.fill_ordering = FillOrdering.FIFO
r_integer_fifo = run_with_config(integer_fifo_config)

table = pl.DataFrame(
    [
        {"config": "Fractional, EXIT_FIRST (reference)", **metrics_row(r_baseline)},
        {"config": "Fractional, FIFO", **metrics_row(r_fifo)},
        {"config": "Whole shares, EXIT_FIRST", **metrics_row(r_integer)},
        {"config": "Whole shares, FIFO", **metrics_row(r_integer_fifo)},
    ]
)
table

# %%
val_diff = r_baseline.final_value - r_fifo.final_value
integer_val_diff = r_integer.final_value - r_integer_fifo.final_value
ordering_gap_bps = val_diff / r_baseline.final_value * 10_000
integer_ordering_gap_bps = integer_val_diff / r_integer.final_value * 10_000

print(f"Fractional:   EXIT_FIRST minus FIFO = ${val_diff:,.0f} ({ordering_gap_bps:.2f} bps)")
print(
    f"Whole shares: EXIT_FIRST minus FIFO = ${integer_val_diff:,.0f} "
    f"({integer_ordering_gap_bps:.2f} bps)"
)
print(f"Trades, fractional:   {r_baseline.n_trades:,} vs {r_fifo.n_trades:,}")
print(f"Trades, whole shares: {r_integer.n_trades:,} vs {r_integer_fifo.n_trades:,}")

# %% [markdown]
# 两项差异都为零。第二项结果正是值得单独讨论、而非仅放在脚注中的原因：如果分数股运行不受影响只是因为它从不耗尽现金，那么必须在有限余额内完成买入的整数股运行理应出现差异；但实际上并没有。
#
# 原因位于 Broker 上游。`TargetWeightExecutor` 会在提交订单前先对再平衡本身排序：它收集敞口将减少的资产，先提交这些订单，再提交敞口增加的订单。`ml4t/backtest/execution/rebalancer.py` 中的注释将此称为构建确定性的执行顺序。等 Broker 开始应用队列策略时，卖单已经先行到达，因此两个设置描述的是同一顺序，并产生相同成交。
#
# `FillOrdering` 并非无效代码。对于按自身顺序提交订单的策略（多数并非由目标权重执行器驱动的策略都如此），它会决定成交顺序。此设置在当前策略中无法生效，这才是可迁移的经验：配置字段表达的是一个请求，而该请求是否到达预期代码路径，是可以验证的问题。改变字段后先检查是否有行为变化，再将结果归因于该字段。第 7 节会展示分解中某个因素不起作用时会出现什么情况。

# %% [markdown]
# <a id="5-the-cash-a-fully-invested-portfolio-does-not-have"></a>
#
# ## 5. 满仓投资组合缺少的现金
#
# 权重和为 1 的目标行要求账户花掉所有现有现金，但之后还要支付佣金，而账户已无余额。包括 Backtrader 在内的一些引擎会拒绝订单，而不是允许余额为负；订单被拒比仓位较小更糟，因为持仓根本不会变化。
#
# 常见的解决办法是将每行目标权重乘以一个略小于 1 的因子，从而始终留下一小部分现金。这确实能解决问题，但也有实际代价，因为这部分现金没有投入。缩放因子作用于整行，因此各持仓仍保持在投资组合中的相对比例不变，只有总敞口发生变化；下方的检查会逐项确认所有有效权重的比例完全一致，而非仅以文字声称如此。

# %%
HEADROOM = 0.998
weights_headroom = weights_f * HEADROOM
active_headroom_ratio = weights_headroom.where(weights_f > 0).div(weights_f).stack()
headroom_ratio_error = (active_headroom_ratio - HEADROOM).abs().max()
if headroom_ratio_error > 1e-15:
    raise RuntimeError("Commission headroom is not an exact target-weight multiplier")
headroom_weight_sums = weights_headroom.sum(axis=1)

print(
    f"Target allocation: baseline={baseline_weight_sums.min():.3f}-"
    f"{baseline_weight_sums.max():.3f}, headroom={headroom_weight_sums.min():.3f}-"
    f"{headroom_weight_sums.max():.3f}, active-weight ratio={active_headroom_ratio.min():.3f}"
)

r_headroom = run_with_config(make_reference(), target_weights=weights_headroom)

table = pl.DataFrame(
    [
        {"config": "Full allocation (baseline)", **metrics_row(r_baseline)},
        {"config": f"Headroom multiplier ({HEADROOM})", **metrics_row(r_headroom)},
    ]
)
table

# %%
eq_hd = r_headroom.equity_curve
common_hd = eq_base.index.intersection(eq_hd.index)

diff_hd_bps = (eq_base.loc[common_hd] - eq_hd.loc[common_hd]) / eq_base.loc[common_hd] * 10_000
val_diff_hd = r_baseline.final_value - r_headroom.final_value
headroom_gap_bps = val_diff_hd / r_baseline.final_value * 10_000

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.fill_between(common_hd, diff_hd_bps.values, alpha=0.5, color=COLORS["copper"])
zero_line(ax)
ax.set_ylabel("Equity-curve gap (bps)")
ax.set_xlabel("Date")
add_message_title(
    ax,
    "Equity gap from holding cash back for fees",
    subtitle="Reference equity minus headroom equity, in basis points of reference equity",
)
# 删除零值有助于统计反转次数，却不适合定位反转：无零子集中的位置并不等于绘图序列中的位置。需要通过索引映射回原序列。
show_with_alt(
    fig,
    (
        "Filled area chart of the reference equity minus the headroom equity, in basis points "
        "of reference equity, against date, with a dashed line at zero. The headroom run "
        "holds a fraction of capital back to cover fees and is otherwise identical, so the "
        "area is the cost of that buffer expressed against the run that does not hold it."
    ),
)

print(f"\nFinal value difference: ${val_diff_hd:,.0f} ({val_diff_hd / r_baseline.final_value:.3%})")

# %% [markdown]
# 拖累并不等于缓冲现金的比例。若投资组合永久少持有一部分敞口，就会放弃之后每期相应比例的收益；这些损失还会复利累积，因此八年间的成本会大于缓冲比例本身，并取决于期间市场表现。将差距理解为“缓冲资金的成本就是缓冲资金本身”会低估其影响。
#
# 对需要现金缓冲的引擎而言，缓冲也不是可选项。它是一项应归于引擎侧、而非策略侧的比较成本。

# %% [markdown]
# <a id="6-the-same-choices-bundled-the-way-real-engines-bundle-them"></a>
#
# ## 6. 将相同选项按真实引擎的方式打包
#
# 上述各节每次只改变一个字段，这样能了解字段的作用，但不是人们实际运行回测的方式。库通常提供一组打包设置：Backtrader 使用整数股、按提交顺序成交，并通过现金约束强制预留缓冲；向量化库允许分数股，而且除非另行指定，否则会按读取信号的同一收盘价成交。
#
# `BacktestConfig` 为这两组设置提供预设，因此可以要求同一个引擎模仿任意一种协议。第四行是在完全相同的筛选后价格和权重上运行真正的 VectorBT，用以检查这种模仿是否有效。
#
# | 配置 | 成交时点 | 股数类型 | 成交顺序 | 现金缓冲 |
# |------|----------|----------|----------|----------|
# | 受控参考配置 | 下一根 K 线开盘 | 分数股 | 先出场 | 无 |
# | `backtrader` 预设 | 下一根 K 线开盘 | 整数股 | 按提交顺序 | 有 |
# | `vectorbt` 预设 | 同一根 K 线收盘 | 分数股 | 先出场 | 无 |
# | VectorBT 本身 | 同一根 K 线收盘 | 分数股 | 由其自身决定 | 无 |
#
# %%
# Backtrader 预设。
bt_config = BacktestConfig.from_preset("backtrader")
bt_config.initial_cash = INITIAL_CASH
bt_config.commission_rate = cost_rate
bt_config.slippage_type = SlippageType.NONE
bt_config.slippage_rate = 0.0

r_bt = run_with_config(bt_config, target_weights=weights_headroom)

# VectorBT 预设（由 ml4t 引擎匹配 VBT 行为）。
vbt_config = BacktestConfig.from_preset("vectorbt")
vbt_config.initial_cash = INITIAL_CASH
vbt_config.commission_type = CommissionType.PERCENTAGE
vbt_config.commission_rate = cost_rate
vbt_config.slippage_type = SlippageType.NONE
vbt_config.slippage_rate = 0.0

r_vbt_preset = run_with_config(vbt_config)

# %%
# 实际的 VectorBT 引擎。
r_vbt = run_vectorbt(prices_f, weights_f, initial_cash=INITIAL_CASH, commission_rate=cost_rate)
all_results = [r_baseline, r_bt, r_vbt_preset, r_vbt]
all_labels = ["controlled reference", "backtrader profile", "vectorbt profile", "VectorBT"]
styles = [
    {"color": COLORS["blue"], "linewidth": 1.8},
    {"color": COLORS["neutral"], "linestyle": "--"},
    {"color": COLORS["amber"], "linestyle": "-."},
    {"color": COLORS["copper"], "linestyle": ":"},
]

# %%
table = pl.DataFrame(
    [{"config": label, **metrics_row(r)} for r, label in zip(all_results, all_labels, strict=True)]
)
table

# %%
profile_values = [r.final_value for r in all_results]
profile_spread_pct = (max(profile_values) - min(profile_values)) / max(profile_values) * 100
print(f"Spread between the highest and lowest profile: {profile_spread_pct:.2f}% of final value")

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for r, label, style in zip(all_results, all_labels, styles, strict=True):
    ax.plot(r.equity_curve.index, r.equity_curve.values, label=label, **style)

ax.set_ylabel("Portfolio value (USD)")
ax.set_xlabel("Date")
add_message_title(
    ax,
    "Portfolio value under four execution profiles",
    subtitle="Same signals and same commission rate throughout; only execution assumptions differ",
)
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
show_with_alt(
    fig,
    (
        f"Line chart of portfolio value under {len(all_results)} execution profiles - "
        f"{', '.join(all_labels)} - drawn in navy and amber with different dash patterns on "
        "one axis. Each profile is a different set of fill and cost conventions applied to "
        "the same signals and the same prices. Drawn together so the profiles can be compared "
        "against each other and against the level they are all a fraction of."
    ),
)

# %% [markdown]
# 这四种配置中有两种在读取信号的同一收盘价成交，这不是任何账户能够执行的时间顺序：订单必须先于收盘价确定而存在。这两种配置的曲线因此更高，不能与下一根 K 线开盘成交的另外两种比较。应将其视为同一根 K 线成交所带来影响的衡量值；读者需要该数值，才能拒绝采用这种做法的回测。
#
# `vectorbt` 预设与 VectorBT 本身之间的差距，是本练习中真实存在的残差：两个引擎已按相同设置配置，结果仍不一致，因为预设只能指定开发者选择公开的假设。

# %% [markdown]
# <a id="7-a-decomposition-that-does-not-add-up"></a>
#
# ## 7. 无法直接相加的效应分解
#
# Backtrader 配置与参考配置同时存在三个明确差异。上方已分别测量每项影响，因此直观做法是将三项相加，再与两种配置之间的总差距比较。
#
# 两者不会相等，而这个差额正是有用的信息。三项差异中的两项会改变账户持仓，从而改变下一次再平衡需要交易的内容，进而影响第三项。相互改变输入的效应不能直接相加。残差不是需要解释的误差项，而是交互作用的大小；报告它可以避免读者将任一单因素柱值误认为它对组合配置的实际贡献。

# %%
# 将各个单因素效应计算为基准期末价值的百分比。
baseline_val = r_baseline.final_value
effects = {
    "Fill ordering\n(EXIT_FIRST → FIFO)": (r_baseline.final_value - r_fifo.final_value)
    / baseline_val
    * 100,
    "Share rounding\n(fractional → whole)": (r_baseline.final_value - r_integer.final_value)
    / baseline_val
    * 100,
    "Commission headroom\n(100% → 99.8%)": (r_baseline.final_value - r_headroom.final_value)
    / baseline_val
    * 100,
}

# 联合比较：受控参考配置与 Backtrader 配置。
combined = (r_baseline.final_value - r_bt.final_value) / baseline_val * 100

labels = list(effects.keys()) + ["Combined\n(reference to Backtrader)"]
values = list(effects.values()) + [combined]
colors = [COLORS["blue"]] * 3 + [COLORS["slate"]]

# %% [markdown]
# 水平柱状图将三个单因素效应与组合配置的总效应分开显示；随后立即计算交互项。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
bars = ax.barh(labels, values, color=colors, edgecolor=COLORS["silver_muted"], linewidth=0.5)

# 在柱形上标注数值。
for bar, val in zip(bars, values, strict=True):
    x = bar.get_width()
    ax.text(
        x + 0.05 * max(abs(v) for v in values),
        bar.get_y() + bar.get_height() / 2,
        f"{val:+.2f}%",
        va="center",
        fontweight="bold",
    )

ax.set_xlabel("Impact on final value (% of reference)")
add_message_title(
    ax,
    "Impact on final value, one configuration field at a time",
    subtitle="Each bar is the reference minus one variant, as a percentage of reference final value",
)
zero_line(ax, axis="x")
show_with_alt(
    fig,
    (
        "Horizontal bar chart of the impact on final portfolio value as a percentage of the "
        "reference run, one bar per configuration field changed on its own plus one for all "
        "of them changed together, each bar labelled with its own value. The single-field "
        "bars and the combined bar are computed the same way, which is what allows the "
        "combined effect to be read against the sum of the parts."
    ),
)

# %%
sum_individual = sum(effects.values())
interaction = combined - sum_individual

print(f"Individual effects sum: {sum_individual:+.2f}%")
print(f"Combined effect:        {combined:+.2f}%")
print(f"Interaction term:       {interaction:+.2f}%")

# %% [markdown]
# 三个柱中有一个恰好为零，第 4 节已经说明原因：执行器在 Broker 队列策略处理之前就将再平衡排序，因此改变该策略不会有任何影响。包含无效因素的分解依然可以正确相加——零加任何数都不改变结果——但读者可能会误以为成交顺序已被检验且影响很小。实际上它没有被检验，而是根本无法触达。对于将该策略移植到不进行排序、因此该字段会实际生效的引擎的人来说，这一区别很重要。

# %% [markdown]
# <a id="8-rebalance-mode-what-a-multi-asset-rebalance-knows-while-it-runs"></a>
#
# ## 8. 再平衡模式：多资产再平衡执行时能获取什么信息
#
# 对一百个仓位进行再平衡并非一项决策，而是要提交一百笔订单；引擎需要明确每笔订单能读取哪些信息。第五十笔订单应根据全部操作开始前的投资组合价值来计算仓位，还是根据前四十九笔成交并改变现金余额后的价值来计算？
#
# 这两种答案对应现实中的 Broker 行为，而不是实现者的个人偏好；第三种模式则介于两者之间：
#
# | 模式 | 目标价值 | 成交方式 | 类似于 |
# |------|----------|----------|--------|
# | Snapshot | 在任何成交之前计算一次 | 全部提交后再统一处理 | Backtrader、Zipline |
# | Incremental | 每次成交后重新计算 | 逐笔成交 | 每次都会重新检查账户的 Broker |
# | Hybrid | 计算一次 | 逐笔成交，并实时检查现金 | VectorBT |
#
# `BacktestConfig.rebalance_mode` 将该选择显式命名，而不是隐藏在实现中。

# %% [markdown]
# 下方三次运行共用一套特意设置为不同于参考配置的参数：整数股、按提交顺序成交、同一根 K 线收盘成交以及现金缓冲。只有在这种组合下，再平衡模式才会产生影响；因为分数股账户采用下一根 K 线开盘成交时，在一次再平衡过程中现金永远不会耗尽。三次运行之间只改变再平衡模式。


# %%
def run_rebalance_mode(mode: RebalanceMode):
    """在固定的整数股、同一根 K 线收盘成交和现金缓冲配置下运行一种再平衡模式。"""
    config = make_reference()
    config.share_type = ShareType.INTEGER
    config.fill_ordering = FillOrdering.FIFO
    config.execution_mode = ExecutionMode.SAME_BAR
    config.execution_price = ExecutionPrice.CLOSE
    config.rebalance_mode = mode

    rebal_cfg = RebalanceConfig(
        allow_fractional=False,
        min_trade_value=0.0,
        min_weight_change=0.0,
        rebalance_mode=mode,
    )

    weight_dict: dict = {}
    for ts in weights_f.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = weights_headroom.loc[ts]
        w = {c: float(row[c]) for c in sorted(weights_headroom.columns) if row[c] > 0}
        if w:
            weight_dict[ts_dt] = w

    executor = TargetWeightExecutor(config=rebal_cfg)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices_f)
    engine = Engine.from_config(feed, strategy, copy.deepcopy(config))
    result = engine.run()
    return _convert_result(result, mode.value, config.initial_cash)


r_snapshot = run_rebalance_mode(RebalanceMode.SNAPSHOT)
r_incremental = run_rebalance_mode(RebalanceMode.INCREMENTAL)
r_hybrid = run_rebalance_mode(RebalanceMode.HYBRID)

# %%
table = pl.DataFrame(
    [
        {"mode": "Snapshot (Backtrader-style)", **metrics_row(r_snapshot)},
        {"mode": "Incremental (live value)", **metrics_row(r_incremental)},
        {"mode": "Hybrid (VectorBT-style)", **metrics_row(r_hybrid)},
    ]
)
table

# %%
eq_snap = r_snapshot.equity_curve
eq_incr = r_incremental.equity_curve
eq_hybr = r_hybrid.equity_curve
common_rb = eq_snap.index.intersection(eq_incr.index).intersection(eq_hybr.index)
rebalance_values = [r_snapshot.final_value, r_incremental.final_value, r_hybrid.final_value]
rebalance_spread_bps = (
    (max(rebalance_values) - min(rebalance_values)) / max(rebalance_values) * 10_000
)
print(f"Spread across the three rebalance modes: {rebalance_spread_bps:.1f} bps of final value")

# %% [markdown]
# 上方面板比较三条价值曲线；下方面板放大显示相同日期上的 Incremental 与 Snapshot 之差。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], height_ratios=[2, 1], sharex=True)

axes[0].plot(common_rb, eq_snap.loc[common_rb].values, color=COLORS["blue"], label="Snapshot")
axes[0].plot(
    common_rb,
    eq_incr.loc[common_rb].values,
    color=COLORS["neutral"],
    label="Incremental",
    linestyle="--",
)
axes[0].plot(
    common_rb,
    eq_hybr.loc[common_rb].values,
    color=COLORS["amber"],
    label="Hybrid",
    linestyle=":",
)
axes[0].set_ylabel("Portfolio value (USD)")
axes[0].legend()
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
add_message_title(
    axes[0],
    "Portfolio value under three rebalance modes",
    subtitle="Same-bar close fills throughout, which is not a tradable chronology",
)

# 展示 Incremental 与 Snapshot 模式的差异。
diff_is = (eq_incr.loc[common_rb] - eq_snap.loc[common_rb]) / eq_snap.loc[common_rb] * 100
axes[1].fill_between(
    common_rb, diff_is.values, alpha=0.5, color=COLORS["copper"], label="Incremental − Snapshot"
)
zero_line(axes[1])
axes[1].set_ylabel("Equity gap (%)")
axes[1].set_xlabel("Date")
axes[1].legend(fontsize=9)

show_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel plots portfolio value under "
        "the snapshot, incremental and hybrid rebalance modes in navy, dashed navy and dotted "
        "amber. The lower panel is the incremental-minus-snapshot gap as a percentage of the "
        "snapshot run. The three modes differ in when the target weights are recomputed "
        "against the book, and the lower panel is drawn on its own scale because the gap is "
        "orders of magnitude smaller than the level above it."
    ),
)


# %% [markdown]
# 三条曲线十分接近，但它们都犯了同一种错误：权重根据第 $t$ 日的收盘价计算，并在第 $t$ 日收盘成交，这种时序任何账户都无法实现，因为下单时还不知道收盘价格。本节的结果都不是策略表现，三条曲线中最高的一条也不代表再平衡模式更好。
#
# 固定这种不可交易的时间顺序，确实可以清晰比较模式本身，因为同一根 K 线成交带来的影响对三种模式相同。结果表明，这项选择的影响远小于第 3、5 节中的选择；这本身就是一个发现，也说明应优先关注成交时点和仓位规模。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **先保证有效性，再讨论规模。**收盘时读取的信号不能按同一收盘价成交；任何再平衡模式、成本模型或仓位规则都无法修复这一点。先确定决策、下单和成交的顺序，之后再讨论策略的价值才有意义。
# 2. **将结果归因于某项设置之前，先确认该设置确实能够生效。**这里两种股数模式下的成交顺序效应都恰好为零，因为目标权重执行器会在 Broker 队列策略生效前先排序再平衡订单。可设置的字段不一定会产生作用。改变设置后先确认行为发生变化，再进行归因。
# 3. **整数股取整首先体现在交易笔数上。**订单若被取整为零股，就不会提交，持仓也会停止跟踪目标。账户越大，金额取整误差占比会缩小；但这种订单消失效应不会随之减小。
# 4. **为支付费用预留现金，意味着之后每一天都会放弃一部分敞口。**这种拖累会复利累积，最终超过缓冲现金本身。应将这项成本归于要求保留缓冲的引擎，而非策略。
# 5. **单因素效应不能直接相加。**当两个因素都会改变账户持仓时，每个因素都会改变另一个因素需要交易的内容。既要衡量整体配置，也要衡量各个组成因素，并将残差报告为一个量。
# 6. **明确设置每个执行字段，包括与默认值相同的字段。**预设可能变化；若实验继承预设，库默认值变化时实验也会悄然改变，而 notebook 不会记录这种变化。
# 7. **发布结果时一并说明假设。**包括成交时点、股份类型、成交顺序、再平衡模式和成本模型。缺少这些信息，任何人都无法复现回测，包括作者本人在六个月后也无法复现。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 信号来自一个案例研究线性模型的单个验证窗口。这里每项效应的大小都取决于该策略的换手率；交易更慢的策略会减少交易次数，也会相应减少这些影响。
# - 各项效应都是相对于单一参考配置逐一测量的。这回答的是“该字段对这套配置有什么影响”，而不是“该字段通常有多大价值”；第 7 节的交互项则衡量了因素之间的差异在此处有多重要。
# - 全程关闭滑点，因此下方内容没有衡量执行选择与不利价格变动之间的交互。第 18 章会为成交加入成本模型。
# - 第 8 节刻意采用不可交易的时间顺序，其数值不是收益率。
#
# **下一步**：外部引擎对等 notebook 会在规范基准上使用相同字段与真实引擎进行比较：[`15_lean_engine_parity`](15_lean_engine_parity.ipynb)、[`17_backtrader_zipline_engine_parity`](17_backtrader_zipline_engine_parity.ipynb) 和 [`18_vectorbt_engine_parity`](18_vectorbt_engine_parity.ipynb)。可配置对等比较和框架验证见第 16.3 节。
