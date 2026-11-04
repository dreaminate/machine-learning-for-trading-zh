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
# <a id="us-firm-characteristics-holdout-backtest"></a>
#
# # 美国公司特征：留出集回测
#
# **第 20 章——样本外评估**
#
# [`15_holdout_predictions`](15_holdout_predictions.ipynb) 使用留出窗口开始前的历史数据重新拟合了选中配置，并生成了窗口内的预测。本笔记本会按照本案例其余阶段采用的仓位规模和成本假设交易这些预测，并登记结果。
#
# 此处不会进行任何选择。预测、配置器、集中度、调仓频率和交易成本都由前序笔记本确定；本笔记本唯一要做的就是原样应用这些设定。整个设计原则就在于：留出集结果的价值，取决于看过结果后没有再作任何决策；此处每多开放一个参数，就多一项决策。
#
# 验证集对照结果会打印，但不会在此处解读。一年期的月度决策只有 12 个观测；如何解读基于 12 个观测估计出的 Sharpe，属于 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 的内容，并会结合置信区间说明。
#
# **留出窗口为 2016 年，由 `config/setup.yaml` 中的 `holdout_start`（2016-01-01）和 `holdout_end`（2016-12-31）声明。** 面板为月频，且 `labels.rebalance_step` 为 1，因此策略在每个月末作出一次决策，该窗口共包含 12 次决策。这个 12 并非无关紧要；它是第 4 节所有数值背后的样本量，也解释了为何该节讨论的是这些数值无法区分什么，而非它们显示了什么。
#
# 留出期设为一年而非五年，是滚动前推方案的结果，而非偏好所致。`evaluation` 声明了十个拆分，每个拆分使用十年训练窗口和一年验证窗口，在始于 1996 年的面板上向前滚动。扩大留出窗口会占用这十折用于模型选择的年份；而在月度面板中，也不能大幅缩短每折，否则验证年中的横截面数量就不足以进行排序。该选择的代价正是本笔记本反复提及的抽样误差。
#
# **前置条件：**[`15_holdout_predictions`](15_holdout_predictions.ipynb) 已运行。
#
# **范围：**一次回测。不作筛选，仅打印一组对照数值。

# %%
"""美国公司特征：留出集回测。"""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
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
from case_studies.utils.registry import backtest_run_status, read_predictions
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许本次运行取代针对不同策略的留出集回测。默认关闭；模型侧的 `15_holdout_predictions` 使用相同开关。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    """查询已登记在一组留出集预测下的回测哈希。"""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [{"backtest_hash": backtest_hash} for (backtest_hash,) in rows]


def _delete_holdout_backtest(case_dir, backtest_hash):
    """删除一项已登记的留出集回测及其派生记录。

    规则与 `15_holdout_predictions` 替换旧版本相同：若某个已查看过的留出集结果仍可与替代版本同时读取，它依然是可被引用的数值。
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
# 选中配置的解析方式与 [`14_costs`](14_costs.ipynb) 和 [`15_holdout_predictions`](15_holdout_predictions.ipynb) 相同，因此三个笔记本通过设计保证运行的是同一配置，而不是相互复制哈希来保持一致。
#
# 与该配置相对应的留出集预测通过推导确定，而非搜索得到。重新推导留出训练规格会重现第 15 本笔记本登记的训练身份——因为推导过程是确定的，且身份涵盖全部相关内容——因此可根据该身份和选中配置的检查点查找预测集。若直接搜索留出集预测，就只能猜测哪一组属于该配置；而本案例注册表中还留有一组旧预测，并不属于它。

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
        "15_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Carrier:            {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
print(f"Holdout training:   {holdout_training_hash}")
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibrating-the-allocator-on-validation-residuals-only"></a>
#
# ## 2. 仅使用验证残差校准配置器
#
# 此配置根据共形区间宽度确定仓位规模，而区间宽度要根据模型已经产生的误差进行校准。留出集上没有可用误差：只有对应收益实际实现后，误差才可使用，而所有留出集收益都在评估窗口内实现。因此，区间宽度来自验证集预测的残差，这也是配置器在窗口开始时实际能够获得的信息。
#
# 共形宽度是围绕预测值构造的区间，其大小使得指定比例的历史误差落在同样方式构造的区间内。配置器参数中的 `alpha` 是允许落在区间外的比例，因此 alpha 越小，区间越宽。区间宽度说明模型此前对该股票预测得有多不准，而不是预期收益有多大。
#
# 这种区别使 `conformal_weighted` 成为不同于 `score_weighted` 的策略，而不是对后者重新缩放。`score_weighted` 会将更多资金配置给预测收益较大的股票；`conformal_weighted` 则将更多资金配置给预测更可靠的股票。只有当模型置信度恰好随其预测值同步变化时，两种方法才会一致；在此面板中没有理由认为二者应当一致：公司的特征可能意味着预期收益较大，但该公司的残差历史可能很短或离散度很高。
#
# 区间宽度并非完全针对单个公司；在公司维度如此宽的面板上，这一例外很重要。`min_calibration_n` 是某只股票获得自身区间宽度所需的验证残差数；`compute_holdout_conformal_widths` 确实会将不满足条件的股票从逐股票表中移除。但它们**不会因此失去区间宽度**：系统会用反连接找出这些股票，再为它们分配基于所有留出隔离后的验证残差共同计算的分位数；产物中会将其记录为 `calibration_scope = "pooled"`，而非 `"symbol"`。因此，覆盖不足的公司会依据该家族的典型可靠性确定仓位规模，而不会被排除；所有入选股票都有区间宽度。`compute_conformal_weights` 依赖这一点：若任一入选资产没有区间宽度，它会报错而不会继续执行。
#
# 真正进入组合的影响范围还要窄一些。`compute_conformal_weights` 会在每个时间点分别对多头腿和空头腿内部的 `1 / width` 归一化，因此只有该月多空两侧区间宽度的横截面离散程度会改变权重。若所有入选股票的区间宽度都相近——包括大多数都使用合并回退值的月份——仓位就接近等权；区间宽度的绝对水平并不会影响权重。
#
# 验证期边界处没有丢弃任何观测，原因来自标签定义，而非人为选择。设置隔离期是因为时点 `t` 的残差衡量的是在 `(t, t+h]` 内实现的收益；若 `h > 0`，验证期最后一些残差就会延伸到留出窗口，从而使用留出集价格信息来确定留出集仓位。本面板声明 `h = 0D`——每行按收益实现月份标记——因此观测时收益已经实现，不会向未来延伸。隔离步数来自 `conformal.py` 中经审查的表，该表记录标签预测期；此处这些标签的值为 1，结果丢弃了最后一个校准月份，以防止标签本身不可能发生的泄漏。
#
# 此处推导隔离步数，因为下方回测身份会依据它构造。**区间宽度本身不会在此处写入**：写入会替换已登记运行用于确定仓位规模的校准产物，而第 3 节的替换保护仍可能随后拒绝本次运行。若先写入，已登记留出集就会指向一个不复存在的校准版本；因此将写入操作移到保护检查之后，只有本次运行获准登记时才会写入或替换。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    print(f"Conformal carrier: embargo {embargo_steps} observation(s), widths written below.")
else:
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 策略规格来自选中配置本身，只将其指向留出集预测和留出期价格窗口；其他设置均不变——佣金和滑点仍采用 `setup.yaml` 声明的水平，与本案例所有验证集数值扣除的成本相同，也与 [`14_costs`](14_costs.ipynb) 扫描网格中的成本水平相同。
#
# 按执行顺序说明该规格如何处理预测，因为读者来到本笔记本时，想要在一处了解完整策略，而非从前面四本笔记中拼装。每个月末，模型都会为横截面中的每家公司评分。`setup.yaml` 声明 `entry_logic: rank_top_k_long_bottom_k_short`，因此策略**做多排名前 `k` 的股票，并做空排名后 `k` 的股票**；`backtest.sweep.top_k_grid` 中的取值为 5、10、20 和 50。组合因此最多持有 `2k` 只股票，而非 `k` 只；多空两侧互不重叠：`build_target_weights` 会将有效的 `k` 限制为横截面股票数的一半，因此股票数为奇数时，中位数股票不会入选。配置器依据分数或共形区间宽度设置各腿内的权重，并分别归一化。每个月因此得到一个权重向量，回测据此计算各股票该月已实现的前瞻收益。
#
# **`min_weight_change` 和 `min_trade_value` 在此处不起作用**，这一点值得说明，因为 `setup.yaml` 在 `backtest.rebalance.default` 下声明了二者。它们是引擎路径的设置：当目标权重变化低于阈值时，不会生成订单。本案例运行 `_run_vectorized`，该路径直接接收目标权重并据此计算收益和换手，不会接收这两个阈值。因此，此处不会因为交易规模太小而抑制交易；成本扫描 [`14_costs`](14_costs.ipynb) 扣除的换手是逐月完整权重变化。保留这些声明，是因为同一文件还供确实使用它们的引擎路径案例共用；`MAX_SYMBOLS` 在 [`13_risk_management`](13_risk_management.ipynb) 中保留也是同样原因。
#
# 该运行会登记在 `stage='holdout'` 下；注册表会根据预测集的拆分推导这一阶段，而非依据此处的声明。
#
# 哈希未涵盖的一项内容是：共形配置从预测集旁边的产物中读取区间宽度，而回测身份涵盖配置器声明的参数，却不涵盖生成这些宽度的校准。改变隔离步数不会改变哈希，因此查回已登记运行时，会得到一个依赖于已不存在输入的结果；注册表会拒绝覆盖而非接受任一版本，这就是问题显现的方式。因此，重新校准本案例的留出集前，必须先删除已登记运行；[`15_holdout_predictions`](15_holdout_predictions.ipynb) 第 3 节替换旧版本时也遵循相同规则。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} assets")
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
# 隔离步数会在计算哈希前写入规格。区间宽度是此次回测的输入，由隔离步数决定；不同隔离步数对应不同结果，因此不能共用身份。但此前二者共用了同一身份：更改隔离步数后哈希未变，注册表因已有同哈希运行而拒绝覆盖，也没有接受新结果。
# 该字段由笔记本记录，而非放在 `run_backtest` 内部添加，因为其他调用方会自行构建并哈希已解析规格，再将其与运行器返回值比较；若运行器在事后追加该键，这些比较就会失败。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 每次只允许该窗口对应一项回测，原因与 `15` 每次只允许一个预测版本相同。`15` 的保护检查针对模型，即训练身份和检查点；它无法识别此处的变化：更改配置器、风险叠加规则、成本水平或校准，会使用相同的留出预测产生不同回测结果。
#
# 检查依据是回测哈希，而非逐字段比较。所有会改变结果的输入都按设计纳入该哈希；若保护逻辑逐项列出字段，就必须完整覆盖所有输入。此前保护逻辑先按 `strategy` 区块比较，遗漏了位于该区块之外的成本配置和校准身份。
#
# 哈希会在运行任何回测前解析，因此先作出保护判断，再评估留出集。哈希来自 `backtest_run_status`，这也是运行器判断规格是否已登记时调用的函数；直接询问它，才能确保保护逻辑和运行器对身份的判断一致。此处曾尝试根据字段自行重建哈希，但结果不一致：本地预测值为 f23ff90cf518，运行器返回值为 b2acfd5420c8。运行后会断言二者仍一致，因为若保护逻辑静默地不再准确预测哈希，就会表面正常地放行所有运行。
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

# 保护检查已通过，因此本次运行会登记；用于确定仓位规模的区间宽度也会与这组预测对应。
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
# ## 4. 留出集结果
#
# 下方两个数值来自同一策略在两个不相交时段的表现；二者差距并非策略衰减的估计值。验证集数值是超过一千次回测排序中的最大值，因而带有筛选偏差；留出集数值则是对十二个月收益的一次测量，带有十二个观测对应的抽样误差。在策略优势真正变化之前，这两个因素本身就会使数值拉开。[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会为它们计算区间并进行配对比较。
#
# 此处打印四项统计量，但它们的含义并不相同。CAGR 是能产生该窗口总收益的恒定年化增长率；而在恰好一年的窗口上，它就等于总收益，因此没有提供额外信息，仅为与其他案例保持可比而报告。Sharpe 是月均收益除以标准差，并按 `periods_per_year` 进行年化；`setup.yaml` 将其声明为每年 12 个。基于十二个观测估计时，其标准误足以使置信区间覆盖较宽范围，这正是此处不解读它的原因。
#
# 最大回撤和胜率的行为则不同，且方向相反。最大回撤是权益曲线上从峰值到谷值的最大跌幅，是一次实际发生的极端事件，而非均值；因此，短窗口并不会削弱此处这一数值的含义：策略要么回吐了这么多，要么没有。胜率是十二个月中收益为正的比例，因此只会以十二分之一为步长变化，无法区分小幅盈利和大幅盈利。应将其视为计数，而非概率。

# %% tags=["results"]
metrics = result.metrics
# 此处读取的是选中配置自身登记的 Sharpe，而非解析器返回的数值。`resolve_solvent_carrier` 报告的是共有支持区间上的结果：它会在所有候选配置共同覆盖的时间戳上重新排列共形字段；这个数值适用于候选配置间的选择，却不适合与覆盖完整留出窗口的结果并列比较。这里会同时打印两者，因此无需根据一个数值推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

print(f"Validation Sharpe over its {int(carrier_periods)} months:  {carrier_sharpe:.3f}")
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
print(
    f"Holdout Sharpe over {int(metrics['n_periods'])} months:        "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 此处不报告交易笔数或换手指标。本案例使用的向量化调仓路径并不记录交易笔数——此注册表中的每次回测，无论留出集还是验证集，`num_trades` 都是 NULL；若将未记录的计数填为零，就会被误读为策略从未交易。

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能够证明什么，不能证明什么
#
# 它给出了选定配置在一个未用于本案例任何选择的期间内的收益序列。这是留出集唯一能提供的结果，其价值低于表面所见：一年月度调仓只有 12 个观测，数量太少，无法区分策略表现衰减与普通年份的表现。
#
# 它不能证明在此继续采用这个配置是正确的。这个配置是在验证集上从候选池中选出的；候选池足够大，因此其中的最大值在构造上就会偏乐观，而本笔记本沿用了这个候选池，并未对此作校正。相应的去膨胀修正见 [`17_strategy_analysis`](17_strategy_analysis.ipynb)。
#
# 留出集仍可重复运行。如果入选结果发生变化，就删除本次生成结果并重新生成；留出集不是只能消耗一次的资源。
#
# **下一步：**[`17_strategy_analysis`](17_strategy_analysis.ipynb)。
