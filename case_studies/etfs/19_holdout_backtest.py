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
# <a id="etfs-holdout-backtest"></a>
#
# # ETF：留出集回测
#
# **第 20 章——样本外评估**
#
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 使用留出窗口开始前的历史数据重新拟合所选配置，并生成该窗口上的预测。本 notebook 会沿用本案例研究其他阶段
# 使用的集中度、配置器、风险覆盖和成本假设进行交易，并登记结果。
#
# 此处不作任何选择。预测、配置器、集中度、再平衡频率、风险覆盖和费用都由前面的 notebook 固定；本 notebook 唯一要决定的就是原样应用它们。这就是整个设计思路：
# 留出集结果的价值，取决于在查看它之后是否没有再作任何决策；这里每留下一个可调参数，就多出一个决策。
#
# 本 notebook 会打印验证集对照值，但不作解释。验证集数值是从一千多个回测的排名中选出的最大值，留出集数值则是在短得多的窗口上的单次测量；
# [`20_strategy_analysis`](20_strategy_analysis.ipynb) 会提供区间，并讨论二者差距所能说明的内容。
#
# **前置条件：**[`18_holdout_predictions`](18_holdout_predictions.ipynb)。
#
# **范围：**一次回测。不进行选择，除了打印一组数值外也不作比较。

# %%
"""ETF：留出集回测。"""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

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
CASE_STUDY_ID = "etfs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    """读取针对某个留出集预测已登记的回测哈希。"""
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
# ## 1. 配置及其在留出集上的预测
#
# 所选配置通过与 [`17_costs`](17_costs.ipynb) 和 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 相同的方式解析，因此三个 notebook 会通过相同流程得出同一配置，
# 而非相互复制哈希。
#
# 对应的留出集预测集是推导得出的，而非通过搜索选择。重新推导留出训练规格会得到第 18 章登记的训练身份——推导过程具有确定性，且该身份包含了这些信息——因此可以根据该身份
# 和所选配置的检查点查找预测集。若要在所有留出集预测集中搜索，就不得不猜测哪一个对应此配置。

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
        "18_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibration-where-the-allocator-needs-it"></a>
#
# ## 2. 配置器需要的校准
#
# 使用共形区间宽度确定仓位的配置器，需要根据模型已经产生的误差进行校准；但留出集上没有可用于校准的误差：只有等误差对应的收益实际实现后，该误差才可使用；而所有留出集
# 收益都在评估窗口内实现。因此，所选配置会使用验证集预测集的验证残差来确定区间宽度，这就是配置器在窗口开始时实际能够获得的内容。
#
# 禁运期对本案例研究的标签很重要，但并非对所有标签都如此。日期 `t` 上观测到的残差度量的是 `(t, t+21]` 个交易日内实现的收益；因此验证期末尾的残差会延伸进入
# 留出窗口，使用这些残差校准就会让留出集价格信息影响留出仓位规模。步数来自 `conformal.py` 中经审查的表格，该表记录了标签期限。
#
# 保留这条分支，而非假定它不会触发，因为所选配置可能变化。本案例研究当前报告的配置不会进入该分支：它根据声明窗口内的逆波动率确定仓位，无需校准。因此下方会打印
# 这一情况，而非保持沉默，让读者知道该分支已经过判断。
#
# 区间宽度本身不会在此处写入。写入会替换已登记运行用于确定仓位的产物；而第 3 节的替代保护仍可能在那之后拒绝本次运行，导致已登记的留出结果指向一个已不存在的校准产物。
# 因此写入操作放在保护检查之后。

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
# 策略规格沿用所选配置本身，并将其指向留出集预测和留出期价格窗口。其余内容都不变——集中度、配置器、风险覆盖、佣金和滑点水平，均为 `setup.yaml` 中的声明值；
# 本案例研究此前所有验证数值也都已扣除这些费用。
#
# 运行会登记在 `stage='holdout'` 下；登记表会根据预测集的拆分推断阶段，而非读取此处的声明——该推断优先于所选配置中包含的风险区块，否则本运行会被登记为另一条风险覆盖结果。
#
# **一个留出窗口只对应一次回测**，原因与第 18 章规定一个预测代次相同。第 18 章的保护检查针对模型——训练身份和检查点——无法检查本次回测：即使配置器、风险覆盖、
# 成本水平或校准方式发生变化，留出预测仍相同，但由其得到的回测结果会改变。与第 18 章一样，此处会直接拒绝，而不提供替换选项，因为删除已看过的结果并不能撤销已经看过它的事实。
#
# 检查依据是回测哈希，而非逐字段比较。所有会改变结果的输入都会按设计纳入哈希；若保护逻辑改为逐字段指定，就必须正确覆盖所有这些输入。哈希会在运行任何内容之前解析，
# 因此在回答能否运行之前，不会对留出集进行评估。哈希来自 `backtest_run_status`——也就是运行器自身调用的函数——因为只有调用它，才能确认保护逻辑和运行器对身份的判定一致。
# 运行结束后还会再次断言两者一致；否则，即使保护逻辑已悄悄无法预测哈希，表面上看起来正确的检查也会放行所有内容。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} funds")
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
# 禁运期会在任何哈希生成前写入规格。区间宽度是本回测的一项输入，而禁运期决定该输入；因此两个不同的禁运期对应两个不同结果，不能共用一个身份。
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
        "18_holdout_predictions: discarding the earlier result would not undo having observed "
        "it, so there is no switch here. Leave the selection where it was, or retire the "
        "earlier evaluation through the registry's lifecycle."
    )

# 保护检查已通过，因此本次运行会登记；用于确定仓位的区间宽度会与该预测集一同保存。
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
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard "
        "that no longer reproduces the runner's identity is not a smaller problem than the one "
        "it was written for."
    )
print(f"Holdout backtest: {result.backtest_hash}")

# 阶段会被检查，而非直接信任。该配置来自风险阶段，其规格包含风险区块；阶段推断会先读取预测拆分，再读取该区块，因此留出回测会登记为 `holdout`。如果顺序发生变化，
# 整个样本外结果就会被登记到 `risk_overlay`，而 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 将完全找不到留出结果；错误会在距离原因四个 notebook 的地方才暴露。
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
# ## 4. 结果数值
#
# 下方两个数值是同一策略在两个不重叠时期的测量结果，但二者差距并非衰减估计。验证集数值是从一千多个回测的排名中选出的最大值，因此包含选择效应；留出集数值则来自短得多的窗口中的单次测量，
# 因而包含该窗口的抽样误差。即使策略的真实优势没有变化，这两项因素也会让两个数值自行产生差异。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会为它们计算区间并进行配对比较。

# %% tags=["results"]
metrics = result.metrics
# 这里读取的是所选配置自身登记的 Sharpe，而非解析器返回的数值。`resolve_solvent_carrier` 报告的是共同样本数值，它会根据每个候选项都覆盖的时间戳重新排名；
# 这个数值适合在候选项之间选择，却不适合与在自身完整窗口上测量的留出结果并列比较。两个数值都会打印，因此无需根据其中一个推断另一个。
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
# 本案例研究运行逐 bar 引擎——其覆盖配置声明了移动止损，向量化的“权重乘以收益”路径无法表达这一规则——因此会记录交易次数以供比较。如果相同频率下的留出运行比验证运行
# 少很多次再平衡，说明篮子停止变化；这与 Sharpe 降低是不同的情况。
print(
    f"Trades: {int(metrics.get('num_trades', 0)):,} on the holdout, "
    f"{int(carrier_trades):,} on validation"
)

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本 notebook 能确立什么、不能确立什么
#
# 它确立了一件事：所选配置在本案例研究从未用于选择的时期内产生了一条收益序列。这是留出集能够提供的唯一内容，但其价值低于表面所示：相较用于比较的验证期，该窗口较短，
# 观测数量不足以区分策略优势衰减和普通年份波动。
#
# 它不能证明带入留出集的配置就是正确选择。该配置是在验证集上从一个足够大的候选池中选出的，其最大值从构造上就偏乐观；本 notebook 沿用了这个候选池，且未对这一点作修正。
# 选择偏差折减由 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 负责。
#
# 针对同一配置重跑本 notebook 不产生额外成本且结果幂等——回测哈希不变，登记表会返回已有运行。不同配置会被拒绝，原因见第 18 章。
#
# **下一步：**[`20_strategy_analysis`](20_strategy_analysis.ipynb)。
