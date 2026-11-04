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
# <a id="us-equities-panel-trading-the-holdout-predictions"></a>
#
# # 美国股票面板：依据留出集预测交易
#
# [`20_holdout_predictions`](20_holdout_predictions.ipynb)使用留出窗口开始前的历史数据重新拟合选定配置，并为该窗口生成预测。本笔记本按照案例研究其余部分采用的持仓集中度、配置器、风险覆盖规则和成本假设交易这些预测，并登记结果。
#
# **这里不作任何选择。**预测、配置器、持仓集中度、再平衡频率、覆盖规则和成本都由前面的笔记本固定；本笔记本只决定照原样应用它们。这就是全部设计：留出期结果的价值，取决于看到结果之后没有再作任何决定；这里每多开放一个参数，就多一项决定。
#
# 这里会打印与验证集的比较，但不作解释。验证集数值是整个扫描排名中的最大值；留出期数值则是约两年三个月窗口上的一次测量。两者差距能说明什么，属于[`22_strategy_analysis`](22_strategy_analysis.ipynb)的讨论范围，该笔记本会用区间来表达。
#
# **学习目标**
#
# - 推导哪个留出期预测集属于某个配置，而不是搜索预测集；并说明搜索时必须猜测什么。
# - 解释在这个面板上，按保形区间宽度确定仓位的配置器为什么需要校准隔离期，以及隔离期长度由哪项声明设定。
# - 说明允许某次运行进入留出期的防护为何依据回测哈希，而不是依据字段列表。
# - 并列阅读验证集和留出期数值，但不把两者的差异当作衰减估计。
#
# **本书参考**：第20章第20.2节。
#
# **前置内容**：[`20_holdout_predictions`](20_holdout_predictions.ipynb)已登记重新拟合结果及其预测集。
#
# **写入内容**：一个回测，登记为`stage='holdout'`。不进行筛选，也不作超出打印两项数值之外的比较。

# %%
"""美股面板：按照选定配置交易留出期预测。"""

import json
import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import ensure_backtest_spec, strategy_view
from case_studies.utils.backtest_runner import resolved_allow_short_selling, run_backtest
from case_studies.utils.conformal import (
    compute_holdout_conformal_widths,
    ensure_conformal_calibration_identity,
    holdout_conformal_embargo_steps,
)
from case_studies.utils.registry import (
    backtest_run_status,
    read_predictions,
    training_hash_from_spec,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    """已经登记在一个留出期预测集上的回测哈希。"""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [backtest_hash for (backtest_hash,) in rows]


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 配置，以及它在留出期生成的预测
#
# 选定配置的解析方式与[`19_costs`](19_costs.ipynb)和
# [`20_holdout_predictions`](20_holdout_predictions.ipynb)相同，因此三个笔记本在结构上就会使用同一配置，而不是靠彼此复制哈希来保持一致。
#
# 哪个留出期预测集属于该配置，是推导出来的，不是搜索出来的。重新推导留出训练规格会复现笔记本20登记的训练身份——推导是确定性的，而且该身份覆盖整个推导过程——因此会按这个身份和选定配置的检查点查找预测集。如果搜索留出期预测集，就不得不猜哪一个属于该配置。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
LABEL = carrier["label"]
validation_prediction_record = study.results.open(carrier["val_prediction_hash"]).registry_record()

holdout_spec = build_holdout_training_spec(
    study,
    study.results.open(carrier["training_hash"]).spec(),
    timeline=(
        pl.read_parquet(study.root / "labels" / f"{LABEL}.parquet")
        .get_column("timestamp")
        .unique()
        .sort()
        .to_list()
    ),
    case_study=CASE_STUDY_ID,
)
holdout_training_hash = training_hash_from_spec(holdout_spec)

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    match = conn.execute(
        """
        SELECT prediction_hash FROM prediction_sets
        WHERE split = 'holdout' AND training_hash = ?
          AND checkpoint_kind IS ? AND checkpoint_value IS ?
        """,
        (
            holdout_training_hash,
            validation_prediction_record["checkpoint_kind"],
            validation_prediction_record["checkpoint_value"],
        ),
    ).fetchone()
if match is None:
    raise RuntimeError(
        f"No holdout prediction set for training {holdout_training_hash}. Run "
        "20_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibration-where-the-allocator-needs-it"></a>
#
# ## 2. 配置器需要校准的部分
#
# 按保形区间宽度确定仓位的配置器，需要根据模型已经产生的误差进行校准；但留出期没有可用误差：只有对应收益实现后，误差才可使用，而所有留出期收益都在正在评估的窗口内实现。这样的配置会从验证预测集的验证残差中取得区间宽度，这正是配置器在窗口开始时能够获得的信息。
#
# 这个面板需要校准隔离期，而且不同标签的隔离期长度不同。在`t`时观测到的残差衡量的是跨越标签期限后才实现的收益；因此对于`fwd_ret_5d`或`fwd_ret_21d`，验证区间最后几个残差覆盖到留出窗口内，使用它们进行校准就会让留出期持仓利用留出期价格信息。隔离步数取自经过审阅的`conformal.py`表格，该表按每个标签分别记录一个期限，而不是整个案例研究共用一个期限。
#
# 这里保留了这个分支，而不是假定它不会发生，因为选定配置可能变化：`conformal_weighted`是本案例研究扫描的七种配置器之一，因此可能被选中。如果它没有被选中，下方也会明确说明，而不是保持沉默；这能让读者知道该分支已经过检查。
#
# 区间宽度本身不会在这里写入。写入会替换已有登记运行用于确定仓位的工件，而第3节中的替换防护之后仍可能拒绝本次运行；这样一来，已登记的留出结果就会指向一个已不存在的校准工件。相关写入在防护检查之后执行。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    print(f"Conformal configuration: embargo {embargo_steps} observation(s), widths written below.")
else:
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 策略规格来自选定配置本身，只将其指向留出期预测集和留出期价格窗口。其他内容都不变：持仓集中度、配置器、风险覆盖规则、佣金和滑点水平，均采用`setup.yaml`中声明的设置；本案例研究所有验证集数值也都已扣除这些成本。
#
# 该运行登记在`stage='holdout'`下。注册表根据预测集的划分推导阶段，而不依赖这里的声明；这个推导优先于风险阶段配置携带的风险配置块，否则该运行会被登记成另一个风险覆盖结果。
#
# **该窗口只承载一个回测**，原因与笔记本20规定它只承载一代预测相同。笔记本20防护的是模型——训练身份和检查点——看不到这里的回测变化：更换配置器、覆盖规则、成本水平或校准方式，都会对相同的留出期预测产生不同回测结果。与笔记本20一样，这里也会拒绝替换，因为删除已经看过的结果，并不能抹去已经看过它这一事实。
#
# 检查依据是回测哈希，而不是逐字段比较。所有会改变结果的输入都通过构造过程纳入该哈希；若防护改为枚举字段，就必须确保一个不漏。哈希会在运行任何内容前解析，因此问题得到回答前不会在留出期上评估任何内容。哈希取自`backtest_run_status`——也就是运行器本身调用的接口——因为只有询问该接口，才能确定防护与运行器对身份的判断一致。运行完成后还会断言两者仍一致，因为如果防护悄然停止预测哈希，就会在表面正常的情况下放行所有内容。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} names")
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique():,} sessions")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 校准隔离期会在任何内容计算哈希之前写入规格。区间宽度是本回测的输入，而隔离期决定这些宽度，因此不同的隔离期会产生不同结果，不能共用同一身份。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
superseded_backtests = sorted(
    set(_registered_holdout_backtests(CASE_DIR, HOLDOUT_PREDICTION_HASH)) - {prospective_hash}
)
if superseded_backtests:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(superseded_backtests)
        + f". This run would register {prospective_hash} and has not run. Same rule as "
        "20_holdout_predictions: discarding the earlier result would not undo having observed "
        "it, so there is no switch here. Leave the selection where it was, or retire the earlier "
        "evaluation through the registry's lifecycle."
    )

# 防护检查已通过，因此本次运行会登记；用于确定其仓位的区间宽度会与这个预测集一同记录。
if NEEDS_CALIBRATION:
    widths = compute_holdout_conformal_widths(
        CASE_STUDY_ID,
        carrier["val_prediction_hash"],
        HOLDOUT_PREDICTION_HASH,
        alpha=float(allocation.get("alpha", 0.2)),
        min_calibration_n=int(allocation["min_calibration_n"]),
        embargo_steps=embargo_steps,
        write=True,
    )
    print(
        f"Conformal widths: {widths.height:,} rows over "
        f"{widths['symbol'].n_unique():,} names, embargo {embargo_steps} observation(s)"
    )

result = run_backtest(
    CASE_STUDY_ID,
    HOLDOUT_PREDICTION_HASH,
    spec,
    prices=prices,
    predictions=predictions,
    label=LABEL,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard that "
        "no longer reproduces the runner's identity is not a smaller problem than the one it was "
        "written for."
    )
print(f"Holdout backtest: {result.backtest_hash}")

# 阶段会经过检查，而不是直接信任。来自风险阶段的配置会在规格中携带风险配置块；阶段推断先读取预测集的划分，再读取该配置块，因此留出期运行会登记为`holdout`。如果顺序发生变化，整个样本外结果就会被登记为`risk_overlay`，而`22_strategy_analysis`会完全找不到留出期结果；这是一个离原因隔着两个笔记本的故障。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    registered_stage = conn.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (result.backtest_hash,)
    ).fetchone()[0]
if registered_stage != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage={registered_stage!r} rather than "
        "'holdout'; the split-based inference in registry.store._infer_stage did not take "
        "precedence over this configuration's risk block"
    )

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 结果如何
#
# 下方两个数值是同一策略在两个不重叠时期的测量结果，两者之间的差距并不代表衰减幅度。验证集数值是整个扫描排名中的最大值，因此包含了筛选效应；留出期数值是在短得多的窗口上的一次测量，因此带有该窗口的抽样误差。这两个因素本身就会拉大两者差距，即使策略优势实际上没有变化。
# [`22_strategy_analysis`](22_strategy_analysis.ipynb)会为它们计算区间并进行配对比较。

# %% tags=["results"]
metrics = result.metrics
# 这里使用的是选定配置自身已登记的Sharpe，而不是解析器返回的数值。`resolve_solvent_carrier`
# 报告的是共同支持区间指标，会基于所有候选都覆盖的时间戳重新排序；该数值适合在候选之间作选择，却不适合与覆盖自身完整窗口的留出结果并列比较。两项数值都会打印，因此无需从一项推断另一项。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods, carrier_trades = conn.execute(
        "SELECT sharpe, n_periods, num_trades FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

print(f"Validation Sharpe over {int(carrier_periods):,} sessions: {carrier_sharpe:.3f}")
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
print(
    f"Holdout Sharpe over {int(metrics['n_periods']):,} sessions:    "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 只有逐bar引擎会记录交易次数；向量化的权重乘收益路径会存储NULL，而[`18_risk_management`](18_risk_management.ipynb)也会从同一列读取相同的三种状态。因此，只有两边都有交易次数时才打印这对数值；若缺少一侧，就明确标出缺失，而不会把空值格式化为零。若两边都有数值，留出期在相同再平衡频率下的交易次数远低于验证集运行，说明投资篮子停止变化；这与Sharpe较低是不同的问题。
holdout_trades = metrics.get("num_trades")
if holdout_trades is None or carrier_trades is None:
    print(
        "Trades: not recorded on "
        + " and ".join(
            name
            for name, value in (("the holdout", holdout_trades), ("validation", carrier_trades))
            if value is None
        )
        + " - this run went through the vectorized path, which stores no trade count"
    )
else:
    print(f"Trades: {int(holdout_trades):,} on the holdout, {int(carrier_trades):,} on validation")

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够和不能够证明什么
#
# 它建立了选定配置在一个未用于本案例研究任何选择的时期内的收益序列。这是留出期唯一能提供的证据，但其价值不如表面看起来那么高：与之比较的验证区间更长，而留出窗口的观测太少，无法区分策略优势已经衰减，还是只经历了普通的两年左右。
#
# 这并不能证明该配置就是应当延续到这里的正确选择。把它选出来的是验证集；候选池足够大，因此最大值按构造就带有乐观偏差，而本笔记本沿用了这个候选池，没有对此校正。去膨胀处理属于[`22_strategy_analysis`](22_strategy_analysis.ipynb)。
#
# 对同一配置重跑本笔记本不产生额外开销，并且具有幂等性：回测哈希不变，注册表会返回已登记的运行结果。不同配置会被拒绝，原因见笔记本20。
#
# **下一步：**[`22_strategy_analysis`](22_strategy_analysis.ipynb)。
