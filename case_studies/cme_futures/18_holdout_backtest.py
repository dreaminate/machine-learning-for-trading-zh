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
# <a id="cme-futures-holdout-backtest"></a>
#
# # CME 期货：留出集回测
#
# **第 20 章——样本外评估**
#
# [`17_holdout_predictions`](17_holdout_predictions.ipynb) 已使用留出窗口开始前的历史数据重拟合所选配置，并生成窗口内的预测。本笔记本使用本案例研究其余部分采用的持仓规模和成本假设对这些预测进行交易，并登记结果。
#
# 此处不作任何选择。预测、配置器、集中度、调仓频率和交易成本都已由前面的笔记本固定；本笔记本唯一决定的是原样应用这些设置。这正是整个设计的要点：留出结果的价值，取决于查看结果后是否没有再作决定；此处任何未固定的参数都构成一项决定。
#
# 此处会打印留出结果与验证结果的比较，但不作解释。两年每周决策大约只有一百个观测，比月度面板多，但仍少到不足以精确估计 Sharpe，其置信区间会较宽。关于这些结果能得出什么结论，应由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 结合相应区间说明。
#
# **前置条件：** [`17_holdout_predictions`](17_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。不做筛选，也不作打印出的一对数值以外的比较。

# %%
"""CME 期货：留出集回测。"""

import dataclasses
import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    load_contract_specs_from_yaml,
    load_futures_market_contract,
)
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
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import (
    backtest_run_status,
    canonical_json,
    compute_hash,
    read_predictions,
)
from case_studies.utils.registry.maintenance import delete_backtest
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许替代其他策略的留出回测，默认关闭，与 `17_holdout_predictions` 在模型侧使用同一个开关。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    """返回已针对一个留出预测集登记的回测哈希。"""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [{"backtest_hash": backtest_hash} for (backtest_hash,) in rows]


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 配置及其在留出集上的预测
#
# 所选配置通过与 [`16_costs`](16_costs.ipynb) 和 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 相同的方式解析，因此三个笔记本通过构造保证运行的是同一配置，而不是依赖彼此复制哈希。
#
# 与它对应的留出预测集通过推导确定，而不是搜索得到。重新推导留出训练规格会复现由 15 登记的训练身份——推导具有确定性，且训练身份覆盖该规格——因此会依据此身份及所选配置的检查点查找预测集。若搜索留出预测集，就不得不猜测哪个属于该配置；而本案例研究的注册表中有一个更早的预测集，并不属于该配置。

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

# %%
from case_studies.utils.registry import training_hash_from_spec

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
# <a id="2-calibrating-the-allocator-on-validation-residuals-only"></a>
#
# ## 2. 仅使用验证残差校准配置器
#
# 该配置根据保形区间宽度调整持仓规模，而区间宽度由模型已经产生的误差校准。留出期内没有可用误差：只有当误差所衡量的收益实现后，它才可用于校准；而每个留出收益都在被评估的窗口内实现。因此，区间宽度来自验证预测集的验证残差，这也是配置器在窗口开始时实际能够使用的信息。
#
# 此处会在边界处丢弃部分验证观测，丢弃数量取决于配置所针对的期限。设置禁运间隔，是因为在 `t` 观测到的残差衡量的是 `(t, t+h]` 区间内实现的收益；因此，验证期末端的残差可能延伸到留出窗口，并让配置器利用留出价格信息调整持仓规模。这是日频面板，两个标签都声明 `h > 0`：`fwd_ret_5d` 禁运 5 个交易时段，`fwd_ret_21d` 禁运 21 个交易时段；具体数值来自 `conformal.py` 中经审阅的表格，此处不再重复。这样会丢弃验证期最后一周或最后一个月的残差，以防标签结构确实可能造成的泄漏，而非排除一个不可能发生的泄漏。
#
# 上述内容均不适用于实际选中的配置。该配置使用 `hrp` 配置持仓规模，依据的是协方差而不是区间宽度，因此下方的 `NEEDS_CALIBRATION` 为 false，不会计算或写入区间宽度。保留本节，是因为所选配置从注册表解析；若重建扫描后选中保形配置，留出集持仓规模届时就要按上述禁运规则确定。
#
# 此处推导禁运间隔，因为下方回测身份会根据该间隔构造。但这里**不会**写入区间宽度：若先写入，就会替换已登记运行用于持仓配置的工件，而且第 3 节的替代防护之后仍可能拒绝本次运行。先写后检查的顺序曾导致已登记留出运行指向一个已不存在的校准工件，因此写入操作被移至防护检查之后；只有本次运行获准登记后才会覆盖工件。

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
# 策略规格来自所选配置本身，只将其预测集和价格窗口改为留出集。除此之外不作任何更改：佣金和滑点仍采用 `setup.yaml` 声明的水平，与本案例研究所有验证数值扣除的成本相同，也与 [`16_costs`](16_costs.ipynb) 扫描网格中的成本相同。
#
# 本次运行以 `stage='holdout'` 登记；注册表根据预测集的 split 推导该阶段，而不是依赖此处的声明。
#
# 哈希有一项未覆盖的输入：保形配置会从预测集旁的工件读取区间宽度，而回测身份覆盖配置器声明的参数，却不覆盖这些宽度所依据的校准。改变禁运间隔不会改变哈希，因此注册表会用已不存在的输入返回原有运行；同时注册表会拒绝覆盖，而不是接受任一结果，这就是该状态的表现。因此，若要重新校准本案例研究的留出集，必须先删除已登记的运行；这与 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 第 3 节对待被替代版本的规则相同。

# %% tags=["results"]
# 对此配置而言，预热前缀不可省略。`hrp` 根据滚动窗口估计的协方差调整规模，而仅从留出窗口边界加载价格时没有足够历史可供估计。随后，`compute_hrp_weights` 会在协方差历史积累充足之前退回等权，因此留出期开始几周使用的会是不同规则——不是该配置的弱化版本，而是另一个配置器；验证期的每个权重却都来自所选配置。这一差异不会记录在策略规格中，而第 4 节的比较就会把它误当作策略衰减。
#
# `strategy_warmup_periods` 会读取已解析的配置，并对不估计矩的配置器返回 0。因此，该函数无条件调用，而不是根据配置分支：重建扫描若选中等权配置，同一调用也会返回 0。
#
# 该前缀不会计入收益。数据加载器不限制窗口起点，但仍将终点限定在正式窗口内；引擎只在预测所带的调仓时间戳上汇总收益。因此，额外历史只供配置器的滚动窗口使用，留出期开始前的数据不会被评分。
warmup_periods = strategy_warmup_periods({"allocation": allocation})
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="holdout",
    warmup_periods=warmup_periods,
    max_symbols=MAX_SYMBOLS,
)
print(f"Allocator warmup: {warmup_periods} period(s) of pre-window history")
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# `13_backtest` 记录面向读者的数据行使用 `product`，共享边界会将其转换为引擎的 `symbol` 键，因此价格数据框可能使用其中任一键。此处直接从数据框读取列名，而不预先假定，避免这一行代码悄然不输出任何内容。
_ENTITY_COL = next(c for c in ("product", "symbol") if c in prices.columns)
print(f"Prices: {len(prices):,} rows, {prices[_ENTITY_COL].n_unique():,} {_ENTITY_COL}s")
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique()} dates")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 期货回测需要合约规格，这是整个后续流程中唯一必须手动恢复这些规格的位置。对于已经规范化的规格，`ensure_backtest_spec` 具有幂等性：它会深拷贝规格并刷新预测哈希，不作其他修改。其他案例研究都适用这一行为，因此 `etfs/19_holdout_backtest` 不需要做更多处理。CME 是例外——`research/strategy.py` 只为 `cme_futures` 加载合约规格，而且只在从头构造规格的路径中加载，克隆规格时不会进入该路径。
#
# 四项输入中有两项由价格数据框决定，因此应对应留出集，而不是规格克隆来源的运行。`futures_market` 会针对实际定价的品种加载；若留出窗口涉及的品种集合与验证期不同，克隆值就会描述本次运行并未交易的合约。合约规格来自静态 YAML，实体键约定也是固定映射，因此另外两项可以沿用；但这里仍会重新写入，而不依赖克隆值，因为由克隆和留出数据各拼一半的规格更难核查。
#
# 若不执行此步骤，引擎就收不到乘数、最小变动价位和保证金安排，但规格哈希仍会声称这些内容已传入。结果不会报错，而是产生单位错误的留出盈亏，并将其与包含这些合约参数的验证数值比较。
contract_specs = load_contract_specs_from_yaml()
serialized_contract_specs = {
    symbol: dataclasses.asdict(contract_spec) for symbol, contract_spec in contract_specs.items()
}
futures_market = load_futures_market_contract(
    prices.get_column("symbol").unique().sort().to_list()
    if "symbol" in prices.columns
    else prices.get_column("product").unique().sort().to_list()
)
identity = spec.setdefault("input_identity", {})
identity["contract_specs"] = compute_hash(canonical_json(serialized_contract_specs))
identity["futures_market"] = compute_hash(canonical_json(futures_market))
# `prices` 是第三项输入，克隆它也会犯同类错误：从验证运行克隆而来的摘要描述的是验证价格数据框，但本回测使用的是留出价格数据框。记录会因此声称运行读取了实际上并未读取的价格；`us_equities_panel/22_strategy_analysis.py` 展示了会检查这一点的下游消费者。
#
# 摘要取自使用引擎键的数据框；对 CME 而言，就是将读者侧数据框的 `product` 重命名为 `symbol` 后的结果。`research/strategy.py::_engine_prices` 会在 `_build_spec` 计算摘要前完成该重命名，因此不能直接对加载后的数据框计算摘要。
engine_prices = prices.rename({"product": "symbol"}) if "product" in prices.columns else prices
identity["prices"] = value_digest(engine_prices)
spec["futures_market"] = futures_market
spec["entity_contract"] = {
    "reader_key": "product",
    "engine_key": "symbol",
    "mapping": "one_to_one_at_backtest_boundary",
}
# 此处会在规格被哈希前将禁运间隔写入规格。区间宽度是本回测的输入，由禁运间隔决定，因此不同禁运间隔对应不同结果，不应共用身份；此前却没有做到：修改禁运间隔后哈希未变，注册表便拒绝覆盖已登记运行，而不是接受任一结果。该信息由笔记本记录，而不在 `run_backtest` 内记录，因为其他调用方会自行构造并哈希已解析规格，再将其与运行器的结果比较；若运行器事后新增键，这些比较就会失败。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 窗口同一时刻只保存一个回测，与 `17` 只保存一个预测代的原则相同。模型侧检查只看训练身份和检查点，无法识别分配器、叠加、成本或校准改变后，同一预测产生的不同回测结果。
#
# 防护检查的是回测哈希，而不是逐字段比较。所有会改变结果的输入都通过构造纳入该哈希；若防护改为逐字段列举，就必须覆盖全部输入——它最初曾只比较 `strategy`，漏掉了位于该块之外的成本配置和校准身份。
#
# 哈希会在任何内容运行前解析，因此防护作出判断前不会有任何内容在留出集上被评估。该哈希来自 `backtest_run_status`，运行器本身也会调用它判断规格是否已登记；只有直接调用它，才能确认防护与运行器对身份的判断一致。此前从组成部分自行重建哈希并不一致：自行预测为 f23ff90cf518，而运行器得到 b2acfd5420c8。运行后还会断言两者一致，因为若防护悄悄停止正确预测哈希，就会在看似正常的情况下放行所有内容。
spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
superseded_backtests = sorted(
    {
        row["backtest_hash"]
        for row in _registered_holdout_backtests(CASE_DIR, HOLDOUT_PREDICTION_HASH)
    }
    - {prospective_hash}
)
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
if superseded_backtests and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(superseded_backtests)
        + f". This run would register {prospective_hash} and has not run. Set "
        "REPLACE_HOLDOUT=True to discard the earlier one, or leave the selection where it was."
    )
for backtest_hash in superseded_backtests:
    print(f"REPLACING holdout backtest {backtest_hash}")
    deleted = delete_backtest(CASE_DIR / "run_log" / "registry.db", backtest_hash)
    for table, n in sorted(deleted.items()):
        print(f"  deleted {n:>3} from {table}")

# 保护检查已通过，因此本次运行将被登记；用于确定仓位规模的区间宽度必须与该预测集对应。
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
        f"{widths[next(c for c in ('product', 'symbol') if c in widths.columns)].n_unique():,} "
        f"assets, embargo {embargo_steps} observation(s)"
    )
    print(f"  calibration_n: median {widths['calibration_n'].median():.0f}")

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
    contract_specs=contract_specs,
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
# ## 4. 最终结果
#
# 下方两个数值是同一策略在两个互不重叠时期的表现，它们之间的差距并不是衰减幅度的估计。验证数值是超过一千次回测排序中的最大值，因此包含筛选效应；留出数值是在 2024 和 2025 年每日交易时段上的一次测量，因此包含该窗口的抽样误差。在策略优势发生任何实际变化之前，这两点本身就会让两数拉开差距。应在 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 中结合区间和配对比较解读它们。

# %% tags=["results"]
metrics = result.metrics
# 下方显示的是所选配置自身已登记的 Sharpe，而不是解析器报告的数值。`resolve_solvent_carrier`
# 报告的是共同支持集上的数值，它会根据每个候选项共同覆盖的时间戳重新排序保形字段；这个数值适合用于候选项之间的选择，却不适合与在完整留出窗口上测得的 Sharpe 并列比较。两者都会打印出来，因此无需从一个推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

print(f"Validation Sharpe over its {int(carrier_periods)} sessions:  {carrier_sharpe:.3f}")
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
print(
    f"Holdout Sharpe over {int(metrics['n_periods'])} sessions:        "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 此处不报告交易次数或换手数值。本案例研究使用的向量化调仓流程不会记录这些指标——该注册表中的每个回测（包括留出和验证）都将 `num_trades` 记为 NULL。若用零代替未记录的数量，就会让策略看起来从未交易。

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够证明什么，以及不能证明什么
#
# 它为所选配置提供了一个收益序列，覆盖本案例研究中没有任何选择基于其作出的时期。这是留出集唯一能够提供的东西，而且其价值没有表面看起来那么大。窗口从 2024-01-01 起，涵盖两年的日频交易时段，观测数有几百个而非十几个；但这些是每日收益，而非每日调仓，因此观测数夸大了其中独立证据的数量。证据仍然不足以区分策略已经衰减，还是恰好经历了两个普通年份。
#
# 它不能证明带到留出期的配置是正确的。该配置是在验证集上从足够大的候选池中选出的；按构造，池中的最大值会偏乐观，而本笔记本沿用这个候选池，却没有对此作出修正。去偏工作由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 完成。
#
# 留出集仍可重跑。若选择发生变化，就删除此版本并生成另一个；留出集并非已消耗的资源。
#
# **下一步：** [`19_strategy_analysis`](19_strategy_analysis.ipynb)。
