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
# <a id="nasdaq-100-microstructure-holdout-backtest"></a>
#
# # NASDAQ-100 微观结构：留出集回测
#
# **第 20 章——样本外评估**
#
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 已使用留出窗口之前的历史数据重新拟合所选配置，并生成了覆盖该窗口的预测。
# 本笔记本按照案例研究其他部分使用的集中度、配置器、风险覆盖和成本假设对这些预测进行交易，并注册回测结果。
#
# 此处不作任何选择。预测、配置器、集中度、调仓频率、风险覆盖和成本都由此前笔记本确定；本笔记本唯一的决定是原样应用这些设定。
# 这就是整个设计：留出结果的价值，恰恰取决于观察留出结果后没有再作任何决定；此处每一个尚未固定的参数都会构成一项决定。
#
# 验证集对比数值会打印出来，但不在此解读。验证数值是对一千多个回测排序后的最大值，而留出数值是在短得多的窗口上进行的一次测量；
# 二者差距能说明什么，由 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 结合区间估计和配对比较来分析。
#
# **前置要求：** [`18_holdout_predictions`](18_holdout_predictions.ipynb)。
#
# **范围：**一次回测。不进行选择，也不作打印这对数值以外的比较。

# %%
"""NASDAQ-100 微观结构：留出集回测。"""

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
CASE_STUDY_ID = "nasdaq100_microstructure"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)

# `MAX_SYMBOLS` 会缩小本次运行使用的价格面板，但该参数没有传入 `backtest_hash`：同一留出预测上的缩减运行与完整运行哈希相同，
# 第二次运行会复用第一次运行的结果（ml4t/agent-workspace#911）。`14_backtest` 和 `15_portfolio_management` 会将交易股票池写入所构建的规格，
# 从而为缩减运行建立独立身份；本笔记本则通过 `ensure_backtest_spec` 继续使用所选配置的规格，而该函数没有股票池参数，
# 因此无法在此为缩减运行建立独立身份。在规范层级，正确做法只有拒绝；这在此处尤其重要，因为这是本案例声明为未见过的唯一窗口，
# 且只允许一条回测。若将缩减结果注册到该窗口，之后就无法再将它与声明组合的结果区分开来。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        "(ml4t/agent-workspace#911). A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )


def _registered_holdout_backtests(case_dir, prediction_hash):
    """已针对同一留出预测集注册的回测哈希。"""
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
# ## 1. 配置，以及它在留出集上生成的预测
#
# 所选配置通过与 [`17_costs`](17_costs.ipynb) 和 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 相同的方式解析，
# 因此三本笔记本通过相同的解析逻辑使用同一配置，而不是依靠在它们之间复制哈希来保证一致。
#
# 与该配置对应的留出预测集通过派生得到，而非搜索选择。重新派生留出训练规格会重现由 18 登记的训练身份——派生过程是确定的，
# 且该身份涵盖整个派生输入——因此预测集会按此身份和所选配置的检查点查找。若在留出预测集中搜索，就只能猜测哪一组属于此配置。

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
    # 有两种原因，需要在提示中区分，因为它们对应的处理方式相反。
    # 第一种显而易见：第 18 章还没有运行。第二种是：第 18 章和本笔记本之间，所选承载配置发生了变化。
    # 两本笔记本会按设计各自独立解析配置；而本案例没有声明回测总体，因此 `published_members_at(member_kind="backtest")` 返回 None，
    # 候选池中的回测记录不会被退役。若两次运行之间的网格搜索注册了 Sharpe 更高的配置，`resolve_solvent_carrier` 就会返回另一配置，
    # 本笔记本也会重新派生出不同的训练身份，最终无法查到对应预测集。
    #
    # 若将这种情况提示为“先运行第 18 章”，就指错了原因。第 18 章会拒绝这种情况——它的 `holdout_generations_to_retire` 检查正是为此设置——
    # 但读者得先花一次运行周期，才会收到一条让其执行无效操作的提示。
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
        registered = conn.execute(
            """
            SELECT t.config_name, t.label, p.training_hash,
                   p.checkpoint_kind, p.checkpoint_value
            FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.created_at
            """
        ).fetchall()
    # 检查点属于预测生成版本的一部分，而不是次要细节：第 18 章用 `(training_hash, (checkpoint_kind, checkpoint_value))` 作为退役检查的键，
    # 上方查找也会匹配这三项。因此，同一配置在不同检查点上的预测集属于不同配置，应进入“配置发生变化”分支，而非重放分支。
    _ckpt = (
        validation_prediction_record["checkpoint_kind"],
        validation_prediction_record["checkpoint_value"],
    )
    same_config = [
        (cfg, lab, th)
        for cfg, lab, th, ck_kind, ck_value in registered
        if cfg == carrier["config_name"] and lab == LABEL and (ck_kind, ck_value) == _ckpt
    ]
    named = ", ".join(
        f"{cfg} on {lab} at {ck_kind}={ck_value} ({th})"
        for cfg, lab, th, ck_kind, ck_value in registered[:4]
    )
    if not registered:
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, and this registry "
            "holds none at all. Run 18_holdout_predictions first; this notebook does not fit."
        )
    elif same_config:
    # 配置本身仍是已经拟合过的那个，变化的是训练身份——它与本笔记本刚派生出的身份不同。
    # 选择没有变化；变化的是派生结果：留出规格、据以构建规格的标签时间线，或身份哈希所覆盖的其他内容。
    # 这与下方分支的诊断不同，因此要分开处理；但采取的动作相同：第 18 章在两种情况下都会拒绝。
    # `holdout_generations_to_retire` 只跳过（training_hash, checkpoint）与即将注册的生成版本相同的记录，因此不会跳过采用旧身份的记录。
    # 该记录会依据其训练规格进入三个退役类别之一——若确实重新拟合则为 `superseded`，否则为 `not_out_of_sample` 或 `unattributable`——
    # 第 18 章会在开始拟合前对这三类情况分别抛错。`superseded` 提示中的“a refit of a different configuration”，
    # 指的是第 18 章用于标识生成版本的身份，而非配置名称。
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, but "
            f"{carrier['family']}/{carrier['config_name']} on {LABEL} at "
            f"{_ckpt[0]}={_ckpt[1]} - the configuration that resolves now - already has one under "
            f"{', '.join(th for _, _, th in same_config)}. So the selection did not move and "
            "its derived training identity did: the holdout spec, the label timeline it reads, "
            "or an input the identity covers has changed since 18 ran. Re-running 18 on its "
            "own will NOT recover this: it matches a registered generation on the exact "
            "training hash and checkpoint, so the row under the earlier identity reads as a "
            "superseded refit and 18 refuses before fitting. Either restore the derivation "
            "the registered row was fitted under, or retire that generation through the "
            "registry's own lifecycle - which records that the window was looked at twice - "
            "and then re-run 18."
        )
    else:
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, but this registry "
            f"holds {len(registered)} for other configurations: {named}. So "
            "18_holdout_predictions has run and the selected configuration has MOVED since - it "
            f"now resolves to {carrier['family']}/{carrier['config_name']} on {LABEL}. A "
            "backtest row is never retired from the carrier pool, so a sweep registering a "
            "higher-Sharpe cell between the two notebooks is enough to do it. Do NOT re-run 18 "
            "to fit the new one: that spends a second holdout observation on a second "
            "configuration, which is what its retirement check refuses. Decide which "
            "configuration this case study carries."
        )
    raise RuntimeError(msg)
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibration-where-the-allocator-needs-it"></a>
#
# ## 2. 配置器所需的校准
#
# 按共形区间宽度确定头寸规模的配置器，需要使用模型已经产生的误差进行校准；留出集上没有可用误差：只有误差所度量的收益实现后，
# 该误差才可使用，而留出收益都是在正在评估的窗口内实现的。因此，这种所选配置会使用验证预测集的验证残差来确定区间宽度，
# 这正是配置器在窗口开始时能够获得的信息。
#
# 这项隔离缓冲对本案例的标签至关重要，对其他案例未必如此。在时点 `t` 观察到的残差，要到 `t + h + 1min` 才能确定，
# 比标签预测期限多一根 bar：入场腿使用决策后下一根 bar 的 VWAP，因此时点 `t` 的标签会读取 `t + h + 1` 时的报价。
# 所以验证区间末尾的残差会延伸到留出窗口；若用这些残差校准，就会利用留出价格信息来确定留出头寸规模。
#
# 缓冲长度取自 `conformal.py` 中经过审查的表；正因为上述原因，该表记录的是标签缓冲区，而非预测期限：`fwd_ret_5m` 为 6，
# `fwd_ret_15m`/`fwd_dir_15m` 为 16，`fwd_ret_60m` 为 61。读取时依据所选配置的标签，而非假定使用主要标签，
# 因为所选配置是跨所有已声明标签解析的。单位是预测数据步数；在此面板中，一步为一分钟，而非一个决策时点：四种标签的相邻预测时间戳
# 最常见间隔都是 0:01:00。该表的早期版本曾按决策时点计数，因此标签期限为 16 分钟时只隔离了一分钟。
#
# 此处缓冲长度按分钟计，而 ETF 案例研究按三周计；但无论宽度如何，错误机制都相同：跨过边界的残差恰好离边界最近，
# 而校准赋予它们的权重也最高。
#
# 保留这一分支，而不假定它永远不会执行，是因为所选配置可能变化。对于本案例当前报告的配置，该分支不会执行：该配置按声明的窗口计算逆波动率，
# 无需校准。因此下方会打印这一点，而不是保持沉默，以便读者知道该分支确实经过检查。
#
# 区间宽度本身不会在此处写入。写入会替换已注册运行所用的产物；而第 3 节的替换保护仍可能随后拒绝本次运行，
# 导致已注册的留出结果指向一个已经不存在的校准值。写入操作放在保护检查之后。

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
# 策略规格来自所选配置本身，只将其重新指向留出预测集和留出价格窗口。除此之外不作任何更改——集中度、配置器、风险覆盖、佣金和滑点水平
# 都使用 `setup.yaml` 中声明的设置；本案例的每个验证数值也都扣除了这些成本。
#
# 运行结果会注册在 `stage='holdout'` 下。注册表会从预测集的分割类型推导该阶段，而非依赖此处的断言；
# 这一推导优先于所选配置携带的风险规则块，否则结果会被登记为另一条风险覆盖记录。
#
# **留出窗口只对应一条回测**，原因与第 18 章将其限定为一代预测相同。第 18 章保护的是模型——训练身份和检查点——看不到这里的变化：
# 配置器、风险覆盖、成本水平或校准值发生改变，都会使用同一组留出预测，却产生不同回测结果。与第 18 章一样，此处保护逻辑会拒绝，
# 而不提供替换选项，因为删除已经看过的结果，并不能让人忘记它。
#
# 检查依据是回测哈希，而非逐字段比较。所有会改变结果的输入都会按构造纳入该哈希；若保护逻辑改为逐项列出字段，就必须确保没有遗漏。
# 哈希会在任何运行开始前解析，因此在作出判断前不会对留出集进行评估。它取自 `backtest_run_status`——也就是运行器自身调用的接口——
# 因为只有这样才能确保保护逻辑与运行器对身份的判断一致。运行后还会断言二者仍然一致；否则，若保护逻辑悄悄停止预测哈希，
# 它表面上仍然正确，实际上却会放行所有运行。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} symbols")
print(
    f"Predictions: {predictions.height:,} rows, "
    f"{predictions['timestamp'].n_unique():,} decision timestamps, "
    f"{predictions['timestamp'].dt.date().n_unique():,} sessions"
)

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 在任何哈希计算前，先将隔离缓冲写入规格。缓冲宽度是本次回测的输入，且由隔离缓冲决定；
# 因此，不同缓冲对应不同结果，不能共用同一身份。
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

# 保护检查已通过，因此本次运行会注册；用于确定头寸规模的缓冲宽度也会与此预测集一同记录。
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

# 此处会检查阶段推导结果，而不直接相信它。该配置来自风险阶段，规格中也包含风险规则块；但阶段推导会先读取预测集的分割类型，再处理该规则块，
# 因此留出集运行会登记为 `holdout`。若顺序改变，整个样本外结果就会被登记为 `risk_overlay`，导致 `20_strategy_analysis` 完全找不到留出结果；
# 这是与原因相隔四本笔记本才会显现的故障。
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
# ## 4. 回测结果
#
# 下方两个数值是同一策略在两个互不重叠时期上的测量，它们之间的差距并非衰减估计值。验证集数值是一千多项回测排序中的最大值，
# 因此包含了选择偏差；留出数值则是在短得多的窗口上进行的一次测量，因此包含该窗口的抽样误差。即使策略优势没有任何真实变化，
# 这两项影响本身也会拉大两个数值之间的差距。如何为它们提供区间估计并进行配对比较，属于 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 的范围。

# %% tags=["results"]
metrics = result.metrics
# 这里打印所选配置自身已注册的 Sharpe，而非解析器返回的数值。`resolve_solvent_carrier` 报告的是共同支持区间上的数值，
# 即在所有候选都覆盖的时间戳上重新排序；这适合用于候选之间的选择，却不适合与在完整留出窗口上测得的数值并列。
# 两项数值都会打印，因此读者无需从一项推断另一项。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods, carrier_trades = conn.execute(
        "SELECT sharpe, n_periods, num_trades FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# `n_periods` 使用的是日频网格，而非决策网格。回测器会先聚合为日收益，再计算任何指标；`evaluation.periods_per_year`（252）
# 也按该网格年化。因此，六个月的日内留出集会报告几百个区间，而非数万个区间。将它误读为决策时点，曾导致已提交的 NASDAQ-100 基准值
# 低估约五倍，直到 #362 重新生成结果后才修正。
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
# 本案例运行逐 bar 引擎——其叠加的配置声明了追踪止损，而向量化的权重乘收益路径无法表达该规则——因此会记录交易次数以供比较。
# 若留出集的调仓次数远少于同一频率下的验证运行，就说明投资篮子不再变化；这与 Sharpe 降低是不同的情况。
print(
    f"Trades: {int(metrics.get('num_trades', 0)):,} on the holdout, "
    f"{int(carrier_trades):,} on validation"
)

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够说明什么，以及不能说明什么
#
# 它确立了所选配置在一个未用于本案例任何选择的时期内的收益序列。这是留出集唯一能够提供的证据，其价值也低于表面看起来的程度：
# 与作为比较对象的验证期相比，留出窗口很短，观测数量不足以区分策略优势衰减与策略经历了普通的一年。
#
# 它不能证明此处采用的配置是正确的。该配置是通过验证集上的选择确定的，候选池足够大，因此其中的最大值按构造就偏乐观；
# 本笔记本沿用该候选池，却不对此作修正。校正选择偏差由 [`20_strategy_analysis`](20_strategy_analysis.ipynb) 负责。
#
# 对同一配置重新运行本笔记本不产生额外成本，且具有幂等性——回测哈希不变，系统会返回已注册的运行结果。
# 若配置不同，则会因第 18 章所述原因而被拒绝。
#
# **下一步：** [`20_strategy_analysis`](20_strategy_analysis.ipynb)。
