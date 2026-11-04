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
# <a id="sp-500-equityoptions-holdout-backtest"></a>
#
# # 标普 500 股票与期权：留出集回测
#
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 重拟合了选中的配置，并预测了 2021 年。本 notebook 在这些预测上运行选中的*策略*——使用相同的配置器、相同的集中度、相同的风险叠加规则和相同的成本——并报告组合本可获得的收益。这是本案例研究中第一个基于选择阶段看不到的数据产生的数值。
#
# **学习目标**
#
# 1. 在两个窗口中保持策略规格不变，只替换其使用的预测。
# 2. 将留出集结果与用于选出该策略的验证集图表对照，并理解二者差距能说明什么、不能说明什么。
# 3. 识别表现下降中哪些部分可归因于选择，哪些部分来自所处时期。
#
# **书中参考：**第 20 章，第 20.3 节。
#
# **前置条件：**[`18_holdout_predictions`](18_holdout_predictions.ipynb)。信号在周五收盘后形成，并在下一个可用开盘时执行。当前成分股股票池存在幸存者偏差；与案例研究的其他阶段相比，这里的影响更大：以今天的成分股名单评估 2021 年窗口，会排除所有已离开指数的公司，因此该数值存在乐观偏差，但本案例研究无法测量其大小。

# %%
"""标普 500 股票与期权：在留出集预测上运行选中的策略。"""

import json
import sqlite3

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import Study, open_selection_field
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.uncertainty import load_daily_returns_with_timestamp
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
LABEL = ""
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求的参数及其解析结果
#
# 上方参数表示请求值；本 notebook 实际使用的值在此解析，并采用不同名称，因此解析值不会覆盖产生它的请求值。注入的参数优先；否则使用案例研究自身的声明。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
# 本阶段使用的标签取决于选择结果，因此会在下方解析，而不是在此处解析。`labels.primary` 只是碰巧等于胜出配置的标签：候选集合涵盖所有已声明标签，而选择后的阶段——价格窗口、交易频率稀疏化和收益约定——都必须使用胜出标签作为键。
REQUESTED_LABEL = LABEL
print(f"Case study: {CASE_STUDY_ID}")

# %%
_study = Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="19_holdout_backtest")
CURRENT_MEMBERS, _population_notes = prediction_members_in_force(_study)
for _note in _population_notes:
    print(_note)

# %% [markdown]
# <a id="1-the-strategy-read-out-of-the-frozen-candidate-set"></a>
#
# ## 1. 从冻结的候选集合中读取策略
#
# [`16_risk_management`](16_risk_management.ipynb) 会冻结其排名所依据的候选集合；本 notebook 和
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 都从该集合中读取选择结果，而不重新推导。集合不可变，因此两个 notebook 无需互相告知，也会解析到同一配置；若通过参数或文件传递配置，反而会增加二者不一致的可能。
#
# 如果留出集运行可以由读者自行指定策略，就等于可以在留出集上搜索。本 notebook 不允许这样做。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
# 有冻结集合时读取冻结集合；没有时则实时应用相同的构造方式。
# 第 16 章会通过打开 study 写入冻结集合；若生成目录不是符号链接，canonical regeneration 会拒绝——
# 读者的干净克隆和测试夹具都属于这种情况——因此冻结集合只存在于已发布的 run log 中，其他地方都没有。
# 读取冻结集合是更可靠的路径：它不可变，因此不会随上游变化。重新推导则是在实时应用相同规则，
# 无法察觉已有变化。程序会打印本次运行采用的是哪条路径。
#
# 两条路径都会调用 `open_selection_field`，第 16 章冻结集合时也使用它。过去它们是两份独立实现，结果并不一致：
# 冻结集合涵盖所有已声明标签，而此处备用逻辑只涵盖一个标签，因此读者选中的配置取决于其注册表中是否有
# `candidate_sets` 表。
FIELD = open_selection_field(
    _study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=CURRENT_MEMBERS,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source
# 候选集合规定可从哪些回测中选择；resolver 负责决定选哪一个，传入的是该集合而非整个注册表。`SelectionField.selected` 即
# `CandidateSet.best_validation_sharpe`：它依据存储的 Sharpe 列排名，并以哈希打破平局；除此之外不作处理——不重新按每个候选定价所用的时间戳排名，不限制标签或股票池，也不拒绝净值降至零的运行。
# 本案例的候选集合中有一个 conformal 配置器，它在预热期不交易并将收益精确记为零，因此两种排名使用的样本不同：在此注册表中，它们选中同一回测，但存储值为 2.6087，按共同交易时段计算则为 2.6329。
# `20_strategy_analysis` 使用相同解析方式，因此三个 notebook 描述的是同一配置。
CARRIER = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(FIELD_HASHES))
SELECTED = _study.results.open(CARRIER["val_backtest_hash"])
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members, resolver picks {SELECTED.hash}, "
    f"stored-Sharpe pick {FIELD.selected.hash}"
)

# 选择后的阶段使用胜出配置所属的标签，而非案例研究的主要标签。注入 LABEL 表示请求运行另一个标签；它必须与已选标签一致，否则留出集回测会使用选择结果未指定的约定。
HOLDOUT_LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != HOLDOUT_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {HOLDOUT_LABEL!r}. Running the holdout backtest under another "
        "label's contract would report a different strategy from the one selected."
    )
print(f"Label carried by the selection: {HOLDOUT_LABEL}")
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
CARRIER_SPEC = SELECTED.spec()
CARRIER_STRATEGY = strategy_view(CARRIER_SPEC)
carrier_record = SELECTED.registry_record()
CARRIER_PREDICTION_HASH = carrier_record["prediction_hash"]

with sqlite3.connect(REGISTRY_DB) as db:
    _carrier_source = db.execute(
        "SELECT t.family, t.config_name FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) WHERE p.prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{model_source(*_carrier_source)} with "
    f"{(CARRIER_STRATEGY.get('allocation') or {}).get('method', 'equal_weight')} allocation, "
    f"top-{(CARRIER_STRATEGY.get('signal') or {}).get('top_k')}, "
    + (
        f"risk overlay {(CARRIER_STRATEGY.get('risk') or {}).get('name')}"
        if (CARRIER_STRATEGY.get("risk") or {}).get("name")
        else "no risk overlay"
    )
)

# %% [markdown]
# <a id="2-which-holdout-prediction-set-belongs-to-this-configuration"></a>
#
# ## 2. 哪个留出集预测集属于此配置
#
# 留出集拟合在构造上就是与验证集拟合不同的训练运行——区间不同，计算就不同——因此二者不能按训练哈希匹配；若按模型族和配置名称匹配，就可能接受同一模型在错误窗口上的拟合。
#
# 与其逐项比较字段并寄希望于列表完整，不如使用 `build_holdout_training_spec`——[`18_holdout_predictions`](18_holdout_predictions.ipynb) 所采用的同一规格——推导所选配置在留出集上*应有*的身份，并要求注册表中存在恰好对应这一哈希的预测。推导过程是确定性的，成本只是读取数据集而非重新拟合，因此两个 notebook 的结果由构造保证一致：所有区间边界、标签缓冲期、特征数据下界、折标识和请求元数据都包含在哈希中，其中任何一项不同，身份就不同，本 notebook 也不会接受它。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_training_hash = db.execute(
        "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()[0]
    VALIDATION_SPEC = json.loads(
        db.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (carrier_training_hash,),
        ).fetchone()[0]
    )
    carrier_checkpoint = db.execute(
        "SELECT checkpoint_kind, checkpoint_value FROM prediction_sets WHERE prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()
    holdout_rows = db.execute(
        "SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value "
        "FROM prediction_sets p WHERE p.split = 'holdout'"
    ).fetchall()

# %%
OBSERVATIONS = (
    pl.read_parquet(_study.root / "labels" / f"{VALIDATION_SPEC['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
EXPECTED_HOLDOUT_SPEC = build_holdout_training_spec(
    _study, VALIDATION_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY_ID
)
EXPECTED_HOLDOUT_TRAINING = training_hash_from_spec(EXPECTED_HOLDOUT_SPEC)
_expected_fold = EXPECTED_HOLDOUT_SPEC["computation"]["cv"]["folds"][0]
print(
    f"The selected configuration's holdout fit is {EXPECTED_HOLDOUT_TRAINING}: "
    f"train {str(_expected_fold['train_start'])[:10]} to {str(_expected_fold['train_end'])[:10]}, "
    f"evaluate {str(_expected_fold['val_start'])[:10]} to {str(_expected_fold['val_end'])[:10]}"
)

matches = [row for row in holdout_rows if row[1] == EXPECTED_HOLDOUT_TRAINING]
if not matches:
    raise RuntimeError(
        f"no holdout prediction is registered under {EXPECTED_HOLDOUT_TRAINING}, the identity "
        f"this configuration's configuration derives. Run 18_holdout_predictions. The registry holds "
        + (
            ", ".join(f"{row[0]} (training {row[1]})" for row in holdout_rows)
            if holdout_rows
            else "no holdout predictions at all"
        )
    )
if len(matches) > 1:
    raise RuntimeError(
        f"{len(matches)} holdout predictions share training {EXPECTED_HOLDOUT_TRAINING}: "
        + ", ".join(row[0] for row in matches)
        + ". A holdout fit publishes exactly the selected checkpoint, so this registry carries "
        "rows from an older rule."
    )

HOLDOUT_PREDICTION_HASH, HOLDOUT_TRAINING_HASH, holdout_kind, holdout_value = matches[0]
if (holdout_kind, holdout_value) != carrier_checkpoint:
    raise RuntimeError(
        f"the holdout prediction is at {holdout_kind}={holdout_value} but the selection was made "
        f"on {carrier_checkpoint[0]}={carrier_checkpoint[1]}"
    )
print(
    f"Holdout prediction {HOLDOUT_PREDICTION_HASH} from training {HOLDOUT_TRAINING_HASH}, "
    f"the validation configuration {carrier_training_hash} refitted over the holdout interval "
    f"at {holdout_kind}={holdout_value}"
)

# %% [markdown]
# 将两次拟合所用的窗口并列展示。训练结束点与留出窗口开始之间隔着一个标签缓冲期；这可以避免最后一个训练标签的五日结果在被评估的窗口内兑现。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    holdout_spec = json.loads(
        db.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (HOLDOUT_TRAINING_HASH,),
        ).fetchone()[0]
    )
holdout_fold = holdout_spec["computation"]["cv"]["folds"][0]
validation_folds = VALIDATION_SPEC["computation"]["cv"]["folds"]

pl.DataFrame(
    [
        {
            "fit": "validation",
            "folds": len(validation_folds),
            "train from": min(str(f["train_start"])[:10] for f in validation_folds),
            "train to": max(str(f["train_end"])[:10] for f in validation_folds),
            "evaluated": f"{min(str(f['val_start'])[:10] for f in validation_folds)}"
            f" to {max(str(f['val_end'])[:10] for f in validation_folds)}",
        },
        {
            "fit": "holdout",
            "folds": 1,
            "train from": str(holdout_fold["train_start"])[:10],
            "train to": str(holdout_fold["train_end"])[:10],
            "evaluated": f"{str(holdout_fold['val_start'])[:10]}"
            f" to {str(holdout_fold['val_end'])[:10]}",
        },
    ]
)

# %% [markdown]
# <a id="3-run-the-selected-strategy-on-the-holdout-window"></a>
#
# ## 3. 在留出窗口上运行选中的策略
#
# 规格取自选中配置自身，并克隆后改为指向留出集预测。这里不会重新推导策略：否则上游任何变化都可能改变留出集评估的内容，却不显现为选择结果发生了变化。
#
# 加载留出窗口价格时会带上配置器的预热前缀。该配置使用的协方差估计器需要首次调仓前的历史数据；若没有此前缀，它就会在结果实际读取的那些日期上退回到插补的预热数据。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    HOLDOUT_LABEL,
    split="holdout",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} symbols, "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(
    f"Predictions: {predictions.height:,} rows over {predictions['timestamp'].n_unique()} sessions"
)

# %%
holdout_strategy_spec = clone_backtest_spec(
    ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        CARRIER_SPEC,
        prices=prices,
        prediction_hash=HOLDOUT_PREDICTION_HASH,
        initial_cash=bt_config.initial_cash,
    )
)
HOLDOUT_BACKTEST_HASH = backtest_hash_from_parts(HOLDOUT_PREDICTION_HASH, holdout_strategy_spec)

# 比较整个回测规格，而非只比较策略区块。`strategy_view` 只返回信号、配置和风险区块，然后就结束；若基于它检查规格，就可能放过佣金、滑点、成交时点或止损行为不同的留出回测——而固定这些条件，正是留出结果能够与验证结果比较的主要前提。两次运行之间合理的差异是所用预测和切片后的价格面板，因此只从比较对象中剔除这两项。
BACKTEST_VARYING_PATHS = (
    ("_runtime_backtest_config",),
    ("input_identity",),
    ("backtest_config", "metadata", "prediction_hash"),
    ("backtest_config", "metadata", "preset_path"),
)


def _without(value, path: tuple[str, ...]):
    """将 ``value`` 移除 ``path`` 后返回，并保留所有同级项。"""
    if not isinstance(value, dict) or path[0] not in value:
        return value
    pruned = dict(value)
    if len(path) == 1:
        pruned.pop(path[0])
    else:
        pruned[path[0]] = _without(pruned[path[0]], path[1:])
    return pruned


def _comparable_backtest(spec: dict) -> dict:
    projected = spec
    for path in BACKTEST_VARYING_PATHS:
        projected = _without(projected, path)
    return projected


carried = _comparable_backtest(holdout_strategy_spec)
validation_carried = _comparable_backtest(CARRIER_SPEC)
if carried != validation_carried:
    moved = sorted(
        key
        for key in set(carried) | set(validation_carried)
        if carried.get(key) != validation_carried.get(key)
    )
    raise RuntimeError(f"the holdout strategy differs from the selected one in {moved}")
print(f"Holdout backtest identity {HOLDOUT_BACKTEST_HASH}")

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    already = db.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (HOLDOUT_BACKTEST_HASH,)
    ).fetchone()
if already is None:
    result = run_backtest(
        CASE_STUDY_ID,
        HOLDOUT_PREDICTION_HASH,
        holdout_strategy_spec,
        prices=prices,
        predictions=predictions,
        label=HOLDOUT_LABEL,
        register=True,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
    print(
        f"Ran: Sharpe={result.metrics['sharpe']:.3f}, "
        f"max drawdown={result.metrics['max_drawdown']:.1%}"
    )
else:
    print(f"Already registered under stage {already[0]!r}; read, not re-run")

with sqlite3.connect(REGISTRY_DB) as db:
    registered_stage = db.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (HOLDOUT_BACKTEST_HASH,)
    ).fetchone()
if registered_stage is None:
    raise RuntimeError("the holdout backtest did not register")
if registered_stage[0] != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage {registered_stage[0]!r}; the stage is "
        "inferred from the prediction's split, so this row is not reachable as holdout evidence"
    )

# %% [markdown]
# <a id="4-what-the-holdout-says"></a>
#
# ## 4. 留出集结果说明了什么
#
# 下方两行展示同一策略在两个窗口上的结果。两者都来自 `backtest_metrics`，因此各自在对应运行实际定价的时段内测量。验证集行是已登记运行自身的数值，而不是当初用于选择的数值：此处的候选集合中有一个 conformal 配置器，它在预热期不交易并将收益精确记为零，因此排名会在所有候选共同定价的时段内重新测量每个候选。该数值已在表格上方打印；在此注册表中，两者不同——共同交易时段上的数值为 2.6329，存储值为 2.6087。
#
# 无论如何，验证集数值在构造上都偏乐观：它是一次搜索的最大值，而搜索最大值是被搜索对象的有偏估计。留出集数值不受*本*案例研究这一轮选择的此类偏差影响。
#
# 但留出集结果存在另一类偏差：窗口只有一年，而 2021 年是一个特殊年份——美国股票普遍上涨——因此，在这样的年份取得好结果，证据弱于在十年间取得同样的结果。一个窗口无法区分策略本身有效，还是策略恰好适合被测试的窗口；此后的 notebook 也无法做到这一点。

# %%
# 在表格前说明配置实际依据的选择指标，以便将下方验证集行理解为它真实的含义——该注册运行自身时间范围内的结果。
print(
    f"selected on Sharpe={CARRIER['val_sharpe']:.4f} over the "
    f"{CARRIER['comparison_n_periods'] or 'full'} sessions every candidate prices"
)

with sqlite3.connect(REGISTRY_DB) as db:
    comparison = pl.read_database(
        """
        SELECT b.backtest_hash, b.stage, m.sharpe, m.total_return, m.max_drawdown,
               m.volatility, m.num_trades, m.n_periods,
               m.sharpe_ci95_lo, m.sharpe_ci95_hi
        FROM backtest_runs b JOIN backtest_metrics m USING(backtest_hash)
        WHERE b.backtest_hash IN (?, ?)
        """,
        connection=db,
        execute_options={"parameters": [HOLDOUT_BACKTEST_HASH, SELECTED.hash]},
    )
if comparison.height != 2:
    raise RuntimeError("one of the two backtests has no registered metrics")

comparison = comparison.with_columns(
    pl.when(pl.col("backtest_hash") == HOLDOUT_BACKTEST_HASH)
    .then(pl.lit("holdout (2021)"))
    .otherwise(pl.lit("validation (registered span)"))
    .alias("window")
).sort("window")
comparison.select(
    "window",
    "sharpe",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "total_return",
    "max_drawdown",
    "volatility",
    "num_trades",
    "n_periods",
)

# %% [markdown]
# 应先读 Sharpe 区间；它们所能支持的结论比表面看起来更有限。
#
# 每个区间描述的都是*各自*估计值的不确定性。留出集区间说明该策略仅一年的每周调仓能够将 Sharpe 确定到什么程度；若区间跨越零，这一年并不能证明策略获得了任何收益。验证集区间对开发窗口也有相同含义，此外还有一个问题：其点估计是搜索中的最大值，因此存在两种区间都未衡量的乐观偏差。
#
# 两个区间都没有检验两个窗口之间的*差异*。要检验差距本身，需要为差值计算区间；而两个窗口时期不重叠、观测数量也不同，不能通过查看一个点估计是否落入另一个区间来推断差距。所以下方单元格只报告两个区间和算术差值，到此为止。仅凭一年的留出数据，无法把差异归因于选择偏差、市场不同或两者兼有；此后的 notebook 也无法做到这一点。

# %%
_holdout = comparison.filter(pl.col("window") == "holdout (2021)").row(0, named=True)
_validation = comparison.filter(pl.col("window") == "validation (registered span)").row(
    0, named=True
)
_spans_zero = _holdout["sharpe_ci95_lo"] <= 0.0 <= _holdout["sharpe_ci95_hi"]
print(
    f"Validation Sharpe {_validation['sharpe']:.3f} over the registered span "
    f"[{_validation['sharpe_ci95_lo']:.3f}, {_validation['sharpe_ci95_hi']:.3f}] "
    f"over {int(_validation['n_periods'])} sessions"
)
print(
    f"Holdout Sharpe {_holdout['sharpe']:.3f} "
    f"[{_holdout['sharpe_ci95_lo']:.3f}, {_holdout['sharpe_ci95_hi']:.3f}] "
    f"over {int(_holdout['n_periods'])} sessions"
)
print(f"Arithmetic difference {_holdout['sharpe'] - _validation['sharpe']:+.3f}, untested")
print(
    "The holdout interval "
    + (
        "spans zero, so this year does not establish that the strategy earns anything"
        if _spans_zero
        else "excludes zero, so this year places its Sharpe away from zero"
    )
)

# %% [markdown]
# 留出集净值路径单独使用一个坐标轴绘制。它只涵盖一年的每周调仓，曲线形状所包含的信息远少于验证窗口中的同类图；绘制它是为了清楚展示回撤，而非支持某种结论。

# %%
holdout_returns = load_daily_returns_with_timestamp(CASE_STUDY_ID, HOLDOUT_BACKTEST_HASH)
if holdout_returns is None or holdout_returns.is_empty():
    raise RuntimeError("the holdout backtest registered no daily return series")

curve = holdout_returns.sort("timestamp").with_columns(
    ((1.0 + pl.col("ret")).cum_prod()).alias("equity")
)
curve = curve.with_columns((pl.col("equity") / pl.col("equity").cum_max() - 1.0).alias("drawdown"))

fig, (ax_equity, ax_dd) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    sharex=True,
    height_ratios=[2, 1],
    constrained_layout=True,
)
ax_equity.plot(curve["timestamp"], curve["equity"], color=COLORS["blue"], linewidth=1.6)
ax_equity.set_ylabel("Growth of 1")
ax_dd.fill_between(curve["timestamp"], curve["drawdown"], 0.0, color=COLORS["negative"], alpha=0.5)
ax_dd.set_ylabel("Drawdown")
add_message_title(
    ax_equity,
    "Selected strategy on the 2021 holdout: equity curve and drawdown",
    "Growth of 1 above, peak-to-trough drawdown below, daily",
)
show_with_alt(
    fig,
    "Two panels sharing a date axis over the holdout year: growth of one unit of capital above, "
    "and peak-to-trough drawdown filled below.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 此处运行的策略使用选中配置自身的规格，克隆后改为指向留出集预测。策略本身没有重新推导，因此上游发生变化时会体现为选择结果不同，而不是悄然运行另一个留出策略。
# 2. 通过逐字段比较训练规格，将留出集预测集与选中配置匹配；因为留出集重拟合对应不同的训练身份，不能仅靠哈希匹配。
# 3. 验证集数值是搜索最大值，因此偏乐观。单个留出年份相对于该搜索是无偏的，但结果噪声较大；注册的 Sharpe 区间说明噪声有多大。两个区间都不是对二者差异的检验，因此此处没有报告这类检验。
# 4. 从验证集到留出集的表现下降，至少有两种充分解释——选择偏差和市场不同——单个窗口无法将二者分开。此后的 notebook 也无法做到这一点。
# 5. 幸存者偏差在此影响最大。股票池使用今天的标普 500 成分，因此 2021 年窗口只在已知仍留在指数中的公司上评估。
#
# **下一步：**[`20_strategy_analysis`](20_strategy_analysis.ipynb) 汇总本案例研究各阶段所得，并说明留出窗口能够支持哪些结论。
