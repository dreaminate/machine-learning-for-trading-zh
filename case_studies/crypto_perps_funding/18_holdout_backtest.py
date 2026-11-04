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
# <a id="crypto-perpetuals-funding-holdout-backtest"></a>
#
# # 加密货币永续合约资金费率：留出集回测
#
# **第 20 章 - 样本外评估**
#
# [`17_holdout_predictions`](17_holdout_predictions.ipynb) 使用 2024 年开始前结束的历史数据重新拟合了选定配置，并在 2024–25 年生成预测。本 notebook 使用该配置包含的仓位配置和风险覆盖规则交易这些预测，并将结果登记为 `stage='holdout'`。
#
# **前置条件：**[`17_holdout_predictions`](17_holdout_predictions.ipynb)。本 notebook 不负责拟合；若所需预测集不存在，它会抛出异常，而不会自行生成预测集。
#
# **范围：**一次回测。与验证集的比较及该比较所需的校正由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 完成。

# %%
"""加密货币永续合约资金费率：留出集回测。"""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.crypto_perps_funding.funding_data import funding_rates_for_prices
from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    ensure_backtest_spec,
    strategy_view,
)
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
CASE_STUDY_ID = "crypto_perps_funding"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许本次运行替代属于不同策略的留出集回测。默认关闭；`17_holdout_predictions` 中控制模型侧使用的是同一个开关。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    """返回已登记在某个留出集预测集下的回测哈希。"""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [{"backtest_hash": backtest_hash} for (backtest_hash,) in rows]


def _delete_holdout_backtest(case_dir, backtest_hash):
    """删除一条已登记的留出集回测及其派生行。

    规则与 `17_holdout_predictions` 替代旧代次时相同：留出集结果即使已被观察，若仍可与替代结果同时读取，就仍是别人可以引用的数值。
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        conn.execute(
            "DELETE FROM backtest_paired_metrics WHERE challenger_hash = ? OR benchmark_hash = ?",
            (backtest_hash, backtest_hash),
        )
        conn.execute("DELETE FROM backtest_metrics WHERE backtest_hash = ?", (backtest_hash,))
        conn.execute("DELETE FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,))


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 配置及其在留出集上的预测
#
# 选定配置的解析方式与 [`16_costs`](16_costs.ipynb) 和 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 相同，因此三个 notebook 会依据同一规则得到相同配置，而非通过互相复制哈希来保持一致。
#
# 与该配置对应的留出集预测集由推导得到，而非搜索得到。重新推导留出集训练规格，会得到第 17 个 notebook 登记的训练标识——推导过程是确定性的，且标识覆盖该过程——因此会依据该标识和选定配置的检查点查找预测集。若搜索留出集预测集，就必须猜测哪一个属于此配置。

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
        "17_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-what-the-allocator-needs-before-the-window-opens"></a>
#
# ## 2. 窗口开始前配置器需要什么
#
# 此配置使用 `mvo_ledoit_wolf` 进行仓位配置，这是一种矩估计方法：它读取标的价格的滚动窗口，并根据协方差生成权重。评估期开始时，该窗口不会重新起算。若只加载留出集切片，第一次再平衡时就没有历史数据可供估计，加载器只能退回到用中位数填补的预热期；这样，留出集开始几周的交易会使用毫无依据的权重，最终 Sharpe 衡量的就是这种回退结果。
#
# 因此，加载价格时会使用仓位配置器在验证阶段采用的相同回看窗口。`setup.yaml` 声明 `allocator_lookback: 240`，即 240 根每八小时一根的 bar，约八十天。加载器会将窗口起点向前扩展这么长的时间，同时仍将终点限制在规范窗口终点；额外前缀只用于滚动窗口，不会纳入收益汇总，因为引擎只汇总预测集中包含的再平衡时间戳。
#
# 下方的保形分支对当前配置不起作用，但仍予以保留，因为选定配置是动态解析的，而非固定不变。`conformal_weighted` 根据模型已经产生的残差进行仓位配置；但留出集中没有可用残差——每个留出集收益都在正在评估的窗口内实现——因此保形配置会使用验证集残差进行校准，并设置覆盖标签预测期的禁运间隔。当前配置根据价格矩估计分配仓位，完全无需校准。

# %% tags=["results"]
strategy = strategy_view(json.loads(carrier["spec_json"]))
allocation = strategy.get("allocation") or {}
warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
print(f"Allocator {allocation.get('method', 'equal_weight')!r}, warmup {warmup} bars")
if NEEDS_CALIBRATION:
    print(
        f"  conformal configuration: embargo {embargo_steps} observation(s), widths written below."
    )
else:
    print("  needs no calibration; sized from price moments over the warmup window.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 策略规格取自选定配置自身，只将其指向留出集预测集和留出集价格窗口。其他内容均保持不变——信号、仓位配置器和 `time_exit_20` 覆盖规则都会沿用；佣金和滑点则采用 `setup.yaml` 声明的水平，与本案例研究所有验证集数值扣除的费率相同，也与 [`16_costs`](16_costs.ipynb) 扫描网格中的费率相同。
#
# 该运行会登记为 `stage='holdout'`；登记表根据预测集的 split 推导该阶段，而非依据此处的任何断言。
#
# 出于与第 17 个 notebook 限制每次只保留一个预测代次相同的原因，该窗口一次只保留一个回测。第 17 个 notebook 的防护针对模型——训练标识和检查点——无法检测这里的变化：改变配置器、覆盖规则或成本水平，会产生相同的留出集预测，但会得到不同的回测结果。
#
# 有两个字段会重新构建，而不沿用原值。`input_identity` 记录运行实际读取数据的摘要——此处是价格面板和官方资金费率结算——而选定配置中对应字段描述的是验证窗口。复制该字段会生成一条记录，声称使用了运行实际未读取的数据；任何将价格摘要与规范摘要核对的使用方都会拒绝这类记录。因此，这些字段会从留出集数据框重新推导。
#
# 资金费率结算也会传给运行器，而不仅仅计算摘要。本案例研究关注的是持仓而非交易时累积的现金流；其中每个验证集数值都已扣除仓位实际支付或收到的资金费率。若留出集运行省略资金费率，就会拿缺少核心经济机制的策略与包含该机制的策略进行比较。
#
# 检查依据是回测哈希，而不是逐字段比较。按构造，所有会改变结果的输入都会进入该哈希；若防护措施逐字段列举，就必须确保一个不漏。该哈希会在运行任何内容前解析，因此问题得到判定前不会在留出集上进行评估；哈希来自运行器自身也会调用的 `backtest_run_status`，所以防护措施与运行器不可能对标识产生分歧。运行结束后还会断言二者仍然一致，因为若防护措施悄悄停止预测哈希，即使表面上看似正确，也会放行所有运行。

# %% tags=["results"]
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="holdout",
    warmup_periods=warmup,
    max_symbols=MAX_SYMBOLS,
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
funding_rates = funding_rates_for_prices(prices)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} assets")
print(
    f"Funding: {funding_rates.height:,} settlements over "
    f"{funding_rates['symbol'].n_unique():,} names"
)
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique():,} stamps")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
spec["input_identity"] = {
    **spec.get("input_identity", {}),
    "prices": value_digest(prices),
    "funding_rates": value_digest(funding_rates),
}
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
superseded_backtests = sorted(
    {
        row["backtest_hash"]
        for row in _registered_holdout_backtests(CASE_DIR, HOLDOUT_PREDICTION_HASH)
    }
    - {prospective_hash}
)
if superseded_backtests and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(superseded_backtests)
        + f". This run would register {prospective_hash} and has not run. Set "
        "REPLACE_HOLDOUT=True to discard the earlier one, or leave the selection where it was."
    )
for backtest_hash in superseded_backtests:
    print(f"REPLACING holdout backtest {backtest_hash}")
    _delete_holdout_backtest(CASE_DIR, backtest_hash)

# 防护检查已通过，因此本次运行会登记结果；仓位配置所依赖的任何产物也应与该预测集并列保存。若在检查前写入，就会替换已登记运行用于计算仓位的校准数据，而之后的防护检查仍可能拒绝本次运行。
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
    funding_rates=funding_rates,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard "
        "that no longer reproduces the runner's identity is not a smaller problem than the "
        "one it was written for."
    )
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 结果数值
#
# 下方两个数值来自同一策略在两个互不重叠期间的测量，二者差距并不是衰减估计。验证集数值是数千次回测排名中的最高值，因此包含选择偏差；留出集数值来自一次测量，因此带有自身的抽样误差。在策略优势真正变化之前，这两种因素就会把两者拉开。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会为它们计算区间并进行选择校正。

# %% tags=["results"]
metrics = result.metrics
# 读取选定配置自身登记的 Sharpe，而非解析器返回的数值。`resolve_solvent_carrier` 报告的是共同样本上的数值：它会在所有候选结果都覆盖的时间戳上重新排名；这个数值适合用于候选项之间的选择，却不适合与基于整个留出窗口测量的 Sharpe 并列。两者都会打印，因此无需从其中一个推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

print(f"Validation Sharpe over its {int(carrier_periods):,} periods: {carrier_sharpe:.3f}")
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
print(
    f"Holdout Sharpe over {int(metrics['n_periods']):,} periods:      "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本 notebook 能证明什么、不能证明什么
#
# 它为选定配置生成了一条覆盖该期间的收益序列；本案例研究的任何选择都没有参考这个期间。这是留出集唯一能够提供的证据。
#
# 它不能证明此处沿用的配置就是正确配置。该配置是根据验证集、在一个足够大的候选池中选出的；按构造，候选池中的最大值偏乐观，而本 notebook 沿用了这个候选池且未对其校正。偏差收缩由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 完成。
#
# 留出集仍可重新运行。若选择结果发生变化，就删除当前代次并生成另一代；留出集不是用过一次就耗尽的资源。
#
# **下一步：**[`19_strategy_analysis`](19_strategy_analysis.ipynb)。
