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
# <a id="sp-500-equityoptions-strategy-assessment"></a>
#
# # 标普 500 股票与期权：策略评估
#
# 本 notebook 是此系列的最后一站，不创建任何内容。它按各阶段实际运行顺序，跟踪一个主要标签配置从等权基准、仓位规模、固定风险控制到成本敏感性，再读取筛选流程为该配置生成的留出集结果：`18_holdout_predictions` 和 `19_holdout_backtest` 的产物。
#
# **学习目标**
#
# 1. 根据已配置且覆盖度完整的注册表行重建当前配置，而非根据全局最高 Sharpe。
# 2. 将阶段推进、成本承受能力、成对风险不确定性和选择调整视为不同的诊断指标。
# 3. 若留出集已被观察后，方法修复改变了验证配置，则确保留出集只使用一次。
# 4. 形成出版评估，区分验证集证据与尚未确定的样本外有效性。
#
# **书中参考：**第 20 章，第 20.1、20.6 和 20.7 节。
#
# **前置条件：**`14_backtest` 至 `17_costs` notebook 及其修正后的 v3.1 注册表行。本 notebook 只读：不训练模型、不运行回测，也不写入注册表结果。
#
# **样本范围：**本案例研究使用当前成分股名单，而非按时点记录的标普 500 成分。历史结果描述的是这份回溯性名单，不能证明指数成分调整过程或未来标普 500 股票总体的表现。

# %%
"""标普 500 股票与期权：修正后的策略评估。"""

import json
import sqlite3

import matplotlib.pyplot as plt
import polars as pl

# %% [markdown]
# 共用辅助函数依据注册表制品重建已配置的筛选流程及其不确定性，不会另行启动训练或评估运行。
# %%
from case_studies.research import Study, open_selection_field
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.cv_window import canonical_window
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_backtest_fold_metrics,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_position_risk_controls,
)
from case_studies.utils.uncertainty import (
    compute_cohort_metrics,
    compute_paired_uncertainty,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY = "sp500_equity_option_analytics"
SEED = 42

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY)
# 本阶段使用的标签取决于选择结果，因此会在下方解析，而不是在此处解析。`labels.primary` 只是碰巧等于胜出配置的标签：候选集合涵盖所有已声明标签，而选择后的阶段——价格窗口、交易频率稀疏化和收益约定——都必须使用胜出标签作为键。
REQUESTED_LABEL = ""
PERIODS_PER_YEAR = periods_per_year_from_setup(CASE_STUDY)
CONFIGURED_COST_BPS = bt_config.commission_bps + bt_config.slippage_bps
set_global_seeds(SEED)

print(f"Case study: {CASE_STUDY}; mode: registry read-only")

# %% [markdown]
# <a id="1-reconstruct-the-corrected-configuration"></a>
#
# ## 1. 重构修正后的配置
#
# 筛选流程会推进 `setup.yaml` 为主要标签的配置阶段声明的、覆盖度完整的基准配置；再将配置行筛选到已声明的配置器，并将风险行限制为预先声明的控制规则。历史 conformal 行、其他标签以及全验证集 MAE 校准规则均不能进入。
#
# 覆盖度按规范验证窗口计算（``coverage_window="canonical"``），而非原始存储日期数：该注册表扫描早于结果期限边界；部分检查点包含边界之前的几个决策日期，原始计数因此虚高，却没有覆盖更多建模窗口。

# %% [markdown]
# **推进的配置来自当前生效的模型群组，而非注册表保留的每一代。**模型群组不可变；重新拟合会发布取代旧代的新快照，而旧代仍可读取；读取路径不会自动按此筛选（`case_studies/utils/registry/queries.py` 中没有出现 `supersed`）。若不筛选，退役代际就会与自己的替代代际争夺名额，下方筛选流程报告的不同策略数也会少于表面数量。将集合传入查询，而不是事后筛选查询结果，是因为它还限定了排名所依据的覆盖度门槛。

# %%
# `Study.at` 是只读形式：单一根目录，不执行激活。这些 notebook 只读取
# 模型群组——它们的回测通过各自路径访问注册表——而其他入口都会调用 `activate()`，
# 在整个进程范围内重写 `ML4T_OUTPUT_DIR`。canonical 层级上，
# `open_study` 会路由到 `Study.regenerate`；除非 `features`、`labels` 和 `run_log`
# 都是符号链接，否则它会拒绝执行：维护者工作树中符合这一条件，而所有干净克隆和 CI 运行都不符合。
# `CASE_DIR` 已经是本 notebook 解析出的目录，在 preview 下也一样；直接访问它即可得到
# 其他单元格读取的同一注册表。
_study = Study.at(CASE_DIR, case_study=CASE_STUDY, entry_point="20_strategy_analysis")
_members, _population_notes = prediction_members_in_force(_study)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
if CURRENT_MEMBERS is not None:
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY}:holdout-candidates"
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
    case_study=CASE_STUDY,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=CURRENT_MEMBERS,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
# 候选集合指定可选的回测范围；resolver 指出最终选中哪一项。
# `SelectionField` 通过 `best_validation_sharpe` 同时完成这两项工作：按已存储 Sharpe 列排名，并以哈希打破平局；不再做其他处理——不按候选共同定价的时间戳重新排名，不拒绝净值归零的运行，也不限制标签或股票池。在本注册表中，两种排名选中同一个回测，却给出不同数值：存储值为 2.6087，而按所有候选共同定价的时段计算为 2.6329。这是因为候选集合里有一个 conformal 配置器会跳过预热期，并将这段收益记为精确的零。解析器也是 `18_holdout_predictions` 和 `19_holdout_backtest` 所用的解析器，因此本页也必须报告其结果。
CARRIER = resolve_solvent_carrier(CASE_STUDY, admitted=frozenset(FIELD_HASHES))
SELECTED = _study.results.open(CARRIER["val_backtest_hash"])
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source

# 选择后的阶段使用胜出配置所属的标签，而非案例研究的主要标签。注入 LABEL 表示请求运行另一个标签；它必须与已选标签一致，否则分析会使用选择结果未指定的约定。
LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {LABEL!r}. Running the analysis under another "
        "label's contract would report a different strategy from the one selected."
    )
print(f"Label carried by the selection: {LABEL}")
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
if SELECTED.execution_tier != "canonical":
    raise RuntimeError(f"the selected validation backtest {SELECTED.hash} is not canonical")

# 本 notebook 后续比较所用的行都取自冻结集合，而不重新查询，
# 因而评判时使用的集合就是选中时使用的集合。Sharpe 保存在
# `backtest_metrics`，而非回测行本身，因此在此连接一次。
# `members` 是哈希元组，而非结果对象，因此每个成员只打开一次。
_member_hashes = list(FIELD_HASHES)
with sqlite3.connect(REGISTRY_DB) as db:
    _member_metrics = dict(
        db.execute(
            "SELECT backtest_hash, sharpe FROM backtest_metrics WHERE backtest_hash IN "
            f"({','.join('?' for _ in _member_hashes)})",
            _member_hashes,
        ).fetchall()
    )
_candidate_rows = []
for _member_hash in _member_hashes:
    _member = _study.results.open(_member_hash)
    _spec = _member.spec()
    _view = strategy_view(_spec)
    _candidate_rows.append(
        {
            "backtest_hash": _member.hash,
            "prediction_hash": _member.registry_record()["prediction_hash"],
            "spec_json": json.dumps(_spec),
            "sharpe": _member_metrics.get(_member.hash),
            "allocator": (_view.get("allocation") or {}).get("method", "equal_weight"),
            "top_k": (_view.get("signal") or {}).get("top_k"),
            "risk": (_view.get("risk") or {}).get("name"),
        }
    )
candidate_frame = pl.DataFrame(_candidate_rows)
if candidate_frame.filter(pl.col("sharpe").is_null()).height:
    raise RuntimeError("a frozen candidate carries no registered Sharpe")

strategy_carrier = candidate_frame.filter(pl.col("backtest_hash") == SELECTED.hash).row(
    0, named=True
)
# 冻结集合中的等权行构成所选配置的起点。直接从集合取值而非重新查询，能让基准与谱系遵循同一资格规则——即冻结集合采用的规则。
baseline_pool = candidate_frame.filter(
    (pl.col("allocator") == "equal_weight") & pl.col("risk").is_null()
)
# 一次运行有两个数值，不能互换。`val_sharpe` 是选择所依据的指标：候选集合中有一个 conformal 配置器会跳过预热期，并将收益记为精确的零，因此排名会在所有候选共同定价的时段内重新计算。`sharpe` 是 `backtest_metrics` 存储的数值，按该次运行自身的时间跨度计算。
# 下方同一数据框内的比较使用存储列：同列两行之间的差值有意义，但它与选择指标之间的差值并不可比；因此两者都会打印，避免一个数值悄然代替另一个。
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members "
    f"({baseline_pool.height} equal-weight baselines), selected {SELECTED.hash} "
    f"at validation Sharpe {CARRIER['val_sharpe']:.3f} over the sessions every candidate "
    f"prices ({strategy_carrier['sharpe']:.3f} as registered over its own span)"
)

# %% [markdown]
# 规范折边界纳入五个交易时段的结果期限：在最后一个验证日作出的决策，其未来五个交易时段收益会在留出窗口开启前变得可观测。该注册表的扫描早于这一边界规则，因此最后一个验证折延伸至留出期起点，并带有一个完整期限内的决策，这些决策的结果只能在留出期内观测。下方会打印涉及的决策数和收益日期数。此后所有内容都读取规范区间，以避免选择过程中使用留出集。

# %%
validation_window = canonical_window(CASE_STUDY, LABEL, split="validation")
if validation_window is None:
    raise RuntimeError(f"No canonical validation window derivable for {LABEL}")


def to_canonical_window(frame: pl.DataFrame | None) -> pl.DataFrame | None:
    """将带时间戳的制品裁剪到规范验证窗口。"""
    if frame is None:
        return None
    return frame.filter(
        pl.col("timestamp").cast(pl.Date).is_between(validation_window[0], validation_window[1])
    )


def canonical_daily_returns(backtest_hash: str) -> pl.DataFrame | None:
    """单次回测的已登记日收益，并裁剪到规范窗口。"""
    return to_canonical_window(load_daily_returns_with_timestamp(CASE_STUDY, backtest_hash))


registered_predictions = read_predictions(CASE_STUDY, strategy_carrier["prediction_hash"])
carrier_predictions = to_canonical_window(registered_predictions)
if carrier_predictions.is_empty():
    raise RuntimeError("The selected strategy has no decisions in the canonical validation window")
latest_decision = carrier_predictions["timestamp"].max()
latest_decision_date = (
    latest_decision.date() if hasattr(latest_decision, "date") else latest_decision
)
registered_returns = load_daily_returns_with_timestamp(
    CASE_STUDY, strategy_carrier["backtest_hash"]
)
if registered_returns is None:
    raise RuntimeError("The selected strategy has no registered daily-return artifact")
carrier_returns = to_canonical_window(registered_returns)
# 在未封存的数据框上测量。若先封存，比较就会变成单向：已裁剪数据框的最早/最晚日期只可能短于窗口，不可能超过窗口；
# 因此，超出封存范围的已登记制品会被误判为匹配。
registered_dates = registered_returns["timestamp"].cast(pl.Date)
if registered_dates.is_empty():
    raise RuntimeError("The selected strategy's registered daily-return artifact is empty")
registered_window = (registered_dates.min(), registered_dates.max())
if registered_window[0] > validation_window[0] or registered_window[1] < validation_window[1]:
    raise RuntimeError(
        "The registered selected strategy does not cover the canonical validation window: "
        f"registered={registered_window}, canonical={validation_window}"
    )
dropped = len(registered_predictions) - len(carrier_predictions)
dropped_returns = len(registered_returns) - len(carrier_returns)
print(
    f"Canonical validation window: {validation_window[0]} to {validation_window[1]}; "
    f"configuration latest decision: {latest_decision_date}; "
    f"decisions dropped past the window: {dropped}; "
    f"return days dropped past the window: {dropped_returns}"
)

# %%
fixed_controls = get_position_risk_controls(CASE_STUDY)
risk_plans = []
# 选中配置来自现在包含风险叠加方案的候选池，因此它本身可能已经带有叠加规则。下方所有比较都以该叠加规则所作用的父策略为基准，而非以叠加策略自身为基准：若使用已叠加配置作为自己的基线，成对改进值就会恰好为零，并悄然丢掉读者应看到的纯配置结果。
#
# 父策略从冻结集合中查找，而不是通过删除风险区块来重建。删除区块无法复原父策略——两行的 `chapter` 标记也不同，该标记记录登记它们的阶段，并且是回测身份的一部分——因此重建出的哈希会指向不存在的行。父策略的定义很明确：它是同一冻结集合中的成员，使用同一组预测、同一配置器、同一集中度，但不含风险叠加。
CARRIER_SPEC = json.loads(strategy_carrier["spec_json"])


def _un_overlaid_parents(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` 中本配置未叠加风险规则的策略行。"""
    return frame.filter(
        (pl.col("prediction_hash") == strategy_carrier["prediction_hash"])
        & (pl.col("allocator") == strategy_carrier["allocator"])
        & (pl.col("top_k") == strategy_carrier["top_k"])
        & pl.col("risk").is_null()
    )


# 优先查询候选集合，因为参与竞争的父策略才是正确的比较对象。但父策略是关于所选配置的事实，而非候选集合本身的事实——第 16 章曾在其上叠加风险规则——因此若集合中没有父策略，就会直接查询注册表。候选集合比注册表窄时二者会有差异：缩减扫描可能登记了风险叠加项，却将其未叠加的同级基准排除在合格集合外；若强制要求基准属于候选集合，就会拒绝评估一个基准存在且完整的风险叠加项。
no_overlay_rows = _un_overlaid_parents(candidate_frame)
PARENT_SOURCE = "the frozen field"
if no_overlay_rows.height != 1:
    with sqlite3.connect(REGISTRY_DB) as db:
        _sibling_rows = db.execute(
            """
            SELECT b.backtest_hash, b.prediction_hash, b.spec_json, m.sharpe
            FROM backtest_runs b JOIN backtest_metrics m USING(backtest_hash)
            WHERE b.prediction_hash = ? AND m.sharpe IS NOT NULL
            """,
            (strategy_carrier["prediction_hash"],),
        ).fetchall()
    _siblings = pl.DataFrame(
        [
            {
                "backtest_hash": h,
                "prediction_hash": ph,
                "spec_json": sj,
                "sharpe": sharpe,
                "allocator": (strategy_view(json.loads(sj)).get("allocation") or {}).get(
                    "method", "equal_weight"
                ),
                "top_k": (strategy_view(json.loads(sj)).get("signal") or {}).get("top_k"),
                "risk": (strategy_view(json.loads(sj)).get("risk") or {}).get("name"),
            }
            for h, ph, sj, sharpe in _sibling_rows
        ]
    )
    no_overlay_rows = _un_overlaid_parents(_siblings) if _siblings.height else _siblings
    PARENT_SOURCE = "the registry, outside the eligible field"
if no_overlay_rows.height != 1:
    raise RuntimeError(
        f"the selected configuration {strategy_carrier['backtest_hash']} has {no_overlay_rows.height} "
        "un-overlaid parents, not one, in the frozen field or in the registry, so its overlay "
        "cannot be scored against the strategy it was laid over"
    )
NO_OVERLAY = no_overlay_rows.row(0, named=True)
NO_OVERLAY_HASH = NO_OVERLAY["backtest_hash"]
if strategy_carrier["risk"] is None and strategy_carrier["backtest_hash"] != NO_OVERLAY_HASH:
    raise RuntimeError(
        "the selected configuration declares no overlay, so it must be its own un-overlaid parent; got "
        f"{NO_OVERLAY_HASH} against {strategy_carrier['backtest_hash']}"
    )
print(
    f"Un-overlaid parent {NO_OVERLAY_HASH} from {PARENT_SOURCE} "
    f"at validation Sharpe {NO_OVERLAY['sharpe']:.3f}"
    + (
        f"; the selected configuration adds {strategy_carrier['risk']} for "
        f"{strategy_carrier['sharpe'] - NO_OVERLAY['sharpe']:+.3f}"
        if strategy_carrier["risk"]
        else " (the selected configuration itself - no overlay was chosen)"
    )
)

# 需要两个基准，因为两种曲面是针对不同策略登记的；本 notebook 复现其身份，而不是重新计算。
#
# `risk_base` 是未叠加风险规则的父策略：`16_risk_management` 在该策略上应用各项控制，因此变体与它只有仓位规则不同。`cost_base` 则是所选配置本身：`17_costs` 对风险阶段后保留下来的策略进行压力测试，其中包括叠加了风险规则的策略。
# 用同一个规格规划两者，无法复现任何一组哈希。
risk_base = json.loads(NO_OVERLAY["spec_json"])
cost_base = CARRIER_SPEC
base_spec = risk_base
execution = base_spec["backtest_config"]["execution"]
metadata = base_spec["backtest_config"]["metadata"]
stops = base_spec["backtest_config"]["stops"]
# 调仓频率取自所选标签，而非写死在这里。此检查关注是否在同一根 bar 上使用了未来信息，这由执行模式、成交时点和止损延迟决定；策略多久做一次决策是另一项独立声明。所有标签使用相同网格时，将频率写死为每周是正确的；现在标签各自声明调仓频率，正确选出的 10 日配置会使用双周频率，因此这里不能因此终止。
EXPECTED_CADENCE = bt_config.cadence_for(LABEL)
if (
    execution["execution_mode"] != "next_bar"
    or execution["execution_price"] != "open"
    or metadata["cadence"] != EXPECTED_CADENCE
    or metadata["fill_timing"] != "MONDAY_OPEN"
    or stops["trail_stop_timing"] != "lagged"
):
    raise RuntimeError(
        "Selected-configuration execution or stop timing permits same-bar information use, or its cadence "
        f"{metadata['cadence']!r} is not the {EXPECTED_CADENCE!r} that {LABEL} declares"
    )
for control in fixed_controls:
    spec = clone_backtest_spec(base_spec)
    spec["chapter"] = "ch19"
    rule = {"type": control["type"]}
    if control["type"] == "time_exit":
        rule["bars"] = control["bars"]
    else:
        rule["threshold"] = control["threshold"]
    spec["strategy"]["risk"] = {
        "name": control["name"],
        "position_rules": [rule],
    }
    risk_plans.append(
        {
            "risk_name": control["name"],
            "risk_type": control["type"],
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %% [markdown]
# 精确的计划哈希会阻止已退役规则或在验证集上调优的规则进入固定风险控制范围。

# %%
risk_hashes = [plan["backtest_hash"] for plan in risk_plans]
with sqlite3.connect(REGISTRY_DB) as db:
    risk_metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.prediction_hash, b.stage,
               bm.sharpe, bm.sharpe_ci95_lo, bm.sharpe_ci95_hi,
               bm.max_drawdown, bm.cagr, bm.total_return
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({",".join("?" for _ in risk_hashes)})
        """,
        connection=db,
        execute_options={"parameters": risk_hashes},
    )
# 空读取会产生空类型的连接键，导致 join 在下方行数契约报告实际缺项之前抛出 SchemaError。
risk_metrics = risk_metrics.with_columns(pl.col("backtest_hash").cast(pl.String))
risk_surface = pl.DataFrame(risk_plans).join(risk_metrics, on="backtest_hash", how="inner")
# 该保护逻辑按预定方向工作：不允许任何 UNPLANNED 项进入风险曲面。
# 反向要求每个已声明控制项都有登记行，相当于要求必须完成全量扫描才能满足；而 `16_risk_management` 只登记实际运行过的控制项。
# 缩减运行会截短该列表，因此声明数量属于配置，登记数量属于运行；本 notebook 按本次运行情况报告。
_planned = {plan["backtest_hash"] for plan in risk_plans}
with sqlite3.connect(REGISTRY_DB) as db:
    _registered = {
        row[0]
        for row in db.execute(
            "SELECT backtest_hash FROM backtest_runs "
            "WHERE prediction_hash = ? AND stage = 'risk_overlay'",
            (strategy_carrier["prediction_hash"],),
        )
    }
_unplanned = _registered - _planned
if _unplanned:
    raise RuntimeError(
        f"{len(_unplanned)} risk-overlay row(s) on configuration "
        f"{strategy_carrier['prediction_hash']} are not among the declared controls: "
        + ", ".join(sorted(_unplanned)[:5])
        + ". A rule that is not declared in config/setup.yaml cannot enter this surface."
    )
if risk_surface.is_empty():
    raise RuntimeError(
        f"no declared risk control is registered for configuration "
        f"{strategy_carrier['prediction_hash']}, so there is no risk surface to report"
    )
if len(risk_surface) != len(risk_plans):
    print(
        f"{len(risk_surface)} of {len(risk_plans)} declared risk controls are registered for "
        "this configuration; the surface below covers those and says nothing about the rest"
    )
if risk_surface.filter(pl.col("stage") != "risk_overlay").height:
    raise RuntimeError("A corrected risk hash has the wrong registry stage")
no_overlay = {
    "risk_name": "No overlay",
    "risk_type": "none",
    "backtest_hash": NO_OVERLAY_HASH,
    "prediction_hash": strategy_carrier["prediction_hash"],
    "sharpe": NO_OVERLAY["sharpe"],
}
risk_candidates = pl.concat([risk_surface, pl.DataFrame([no_overlay])], how="diagonal_relaxed")
risk_leader = risk_candidates.sort("sharpe", descending=True).row(0, named=True)

# %% [markdown]
# 等权起点来自与配置谱系相同的候选池，因此基准与谱系遵循同一资格规则。若另行查询，就会重新按原始存储日期数筛选，并剔除该谱系的预测；它只有在规范窗口下才能达到覆盖要求。

# %%
carrier_baselines = baseline_pool.filter(
    pl.col("prediction_hash") == strategy_carrier["prediction_hash"]
)
    # 等权起点是筛选流程的第一步，它属于运行事实，而非配置事实：14_backtest 会为实际扫描的每个预测和条目方案登记一项基准，缩减扫描登记的数量会更少。若此配置的预测没有等权基准，流程就从配置阶段开始——这如实反映实际测量内容，也比因某一步从未运行就拒绝报告本页其余内容更好。
baseline_row = (
    carrier_baselines.sort("sharpe", descending=True).row(0, named=True)
    if not carrier_baselines.is_empty()
    else None
)
if baseline_row is None:
    print(
        f"No equal-weight baseline was registered for selected prediction "
        f"{strategy_carrier['prediction_hash']}, so the funnel below starts at the allocation "
        "step and no equal-weight comparison is shown"
    )

# %% [markdown]
# 展示的配置路径保留等权起点、风险控制前 Sharpe 最高的策略，以及仅在验证集上有所改善时才保留的风险决策。

# %%
carrier_rows = (
    [
        {
            "stage": "Equal weight",
            "backtest_hash": baseline_row["backtest_hash"],
            "sharpe": baseline_row["sharpe"],
        }
    ]
    if baseline_row is not None
    else []
)
# 配置阶段对应未叠加风险规则的父策略。若选中配置本身已是叠加方案，两者就不同；在此处将叠加方案列为配置阶段，会使风险影响提前计入配置结果，然后风险阶段看起来就没有新增作用。
if baseline_row is None or baseline_row["backtest_hash"] != NO_OVERLAY_HASH:
    carrier_rows.append(
        {
            "stage": strategy_carrier["allocator"],
            "backtest_hash": NO_OVERLAY_HASH,
            "sharpe": NO_OVERLAY["sharpe"],
        }
    )
if risk_leader["backtest_hash"] != NO_OVERLAY_HASH:
    carrier_rows.append(
        {
            "stage": risk_leader["risk_name"],
            "backtest_hash": risk_leader["backtest_hash"],
            "sharpe": risk_leader["sharpe"],
        }
    )
carrier = pl.DataFrame(carrier_rows)

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_metrics = pl.read_database(
        f"""
        SELECT backtest_hash, sharpe_ci95_lo, sharpe_ci95_hi, max_drawdown
        FROM backtest_metrics
        WHERE backtest_hash IN ({",".join("?" for _ in carrier["backtest_hash"])})
        """,
        connection=db,
        execute_options={"parameters": carrier["backtest_hash"].to_list()},
    )
carrier = carrier.join(carrier_metrics, on="backtest_hash", how="left")

with sqlite3.connect(REGISTRY_DB) as db:
    carrier_identity = db.execute(
        """
        SELECT t.family, t.config_name
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.prediction_hash = ? AND p.split = 'validation'
        """,
        (strategy_carrier["prediction_hash"],),
    ).fetchone()
if carrier_identity is None:
    msg = (
        f"No validation training_runs row for selected prediction "
        f"{strategy_carrier['prediction_hash']}. The registry is missing the "
        f"training run this prediction was registered under."
    )
    raise RuntimeError(msg)
carrier_family, carrier_config = carrier_identity

print(
    f"Selected configuration: prediction={strategy_carrier['prediction_hash']}; "
    f"model={carrier_family}/{carrier_config}; "
    f"allocator={strategy_carrier['allocator']}; top_k={strategy_carrier['top_k']}; "
    f"risk={risk_leader['risk_name']}"
)
print(
    "Validation Sharpe by stage: "
    + " -> ".join(
        f"{stage} {sharpe:.3f}"
        for stage, sharpe in zip(
            carrier["stage"].to_list(), carrier["sharpe"].to_list(), strict=True
        )
    )
)
carrier

# %% [markdown]
# 上方输出列出了修正后的主要标签配置及其在筛选流程每个阶段的 Sharpe。应从该行读取模型、配置器和风险规则，而非依赖此处固定描述：资格以规范窗口衡量，因此推进的是修正筛选器实际选出的配置，而不是正文中预先写定的名称。

# %%
fig_stage, ax_stage = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
x = list(range(len(carrier)))
points = carrier["sharpe"].to_list()
lower = carrier["sharpe_ci95_lo"].to_list()
upper = carrier["sharpe_ci95_hi"].to_list()
ax_stage.errorbar(
    x,
    points,
    yerr=[
        [point - lo for point, lo in zip(points, lower, strict=True)],
        [hi - point for point, hi in zip(points, upper, strict=True)],
    ],
    marker="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=4,
    linewidth=2,
)
ax_stage.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)


_ACRONYMS = {"mvo", "hrp", "gbm", "sdf", "sae", "ipca", "lstm"}


def as_label(name: str) -> str:
    """用于图表坐标轴或标题显示的注册表标识。"""
    words = []
    for word in name.replace("_", " ").split():
        if word.lower() in _ACRONYMS:
            words.append(word.upper())
        elif word.endswith("pct") and word[:-3].isdigit():
            words.append(f"{word[:-3]}%")
        else:
            words.append(word.capitalize())
    return " ".join(words)


ax_stage.set_xticks(x, [as_label(stage) for stage in carrier["stage"].to_list()])
ax_stage.set_ylabel("Annualized validation Sharpe")
add_message_title(
    ax_stage,
    "Validation Sharpe at each stage of the funnel",
    f"Validation 2019-2020; {CONFIGURED_COST_BPS:.1f} bps/side; 95% block-bootstrap intervals",
)
show_with_alt(
    fig_stage,
    "Annualized validation Sharpe at each stage of the selection funnel, one marker per stage "
    "joined in order, each with its 95% block-bootstrap interval, against a dashed line at zero.",
)

# %% [markdown]
# <a id="2-cost-survival-on-the-strategy-the-case-study-selected"></a>
#
# ## 2. 所选策略在成本下的承受能力
#
# 成本曲面直接测量所选配置本身——若选中了风险叠加规则，也包括该规则——因为这正是 `17_costs` 施压测试的策略，也是本案例研究准备发布的策略。若改测未叠加风险规则的父策略，报告的就会是没人打算交易的策略所承受的摩擦成本。
#
# 精确计划哈希可将其他谱系和已移除的配置器排除在曲线之外。

# %%
cost_plans = []
for cost_bps in get_cost_grid_bps(CASE_STUDY):
    spec = set_backtest_costs_bps(
        clone_backtest_spec(cost_base),
        commission_bps=cost_bps / 2,
        slippage_bps=cost_bps / 2,
    )
    spec["chapter"] = "ch18"
    cost_plans.append(
        {
            "regime": "bps",
            "cost_value": float(cost_bps),
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %% [markdown]
# 每股成本配套曲线使用相同配置，只改变成本口径。

# %%
for half_spread in get_cost_grid_half_spread_usd(CASE_STUDY):
    spec = set_backtest_costs_per_share(
        clone_backtest_spec(cost_base),
        per_share=get_per_share_commission(CASE_STUDY),
        default_half_spread_usd=half_spread,
    )
    spec["chapter"] = "ch18"
    cost_plans.append(
        {
            "regime": "per_share",
            "cost_value": float(half_spread),
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %%
cost_hashes = [plan["backtest_hash"] for plan in cost_plans]
with sqlite3.connect(REGISTRY_DB) as db:
    cost_metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.stage, bm.sharpe,
               bm.sharpe_ci95_lo, bm.sharpe_ci95_hi
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({",".join("?" for _ in cost_hashes)})
        """,
        connection=db,
        execute_options={"parameters": cost_hashes},
    )
cost_metrics = cost_metrics.with_columns(pl.col("backtest_hash").cast(pl.String))
cost_surface = pl.DataFrame(cost_plans).join(cost_metrics, on="backtest_hash", how="inner")
# 与上方风险曲面采用相同的校验方向：不允许任何 UNPLANNED 项进入；已声明网格属于配置，而实际登记内容属于运行。
_planned_costs = {plan["backtest_hash"] for plan in cost_plans}
with sqlite3.connect(REGISTRY_DB) as db:
    _registered_costs = {
        row[0]
        for row in db.execute(
            "SELECT backtest_hash FROM backtest_runs "
            "WHERE prediction_hash = ? AND stage = 'cost_sensitivity'",
            (strategy_carrier["prediction_hash"],),
        )
    }
_unplanned_costs = _registered_costs - _planned_costs
if _unplanned_costs:
    raise RuntimeError(
        f"{len(_unplanned_costs)} cost row(s) on configuration "
        f"{strategy_carrier['prediction_hash']} are not on the declared cost grid: "
        + ", ".join(sorted(_unplanned_costs)[:5])
    )
if cost_surface.is_empty():
    raise RuntimeError(
        f"no declared cost level is registered for configuration "
        f"{strategy_carrier['prediction_hash']}, so there is no cost surface to report"
    )
if len(cost_surface) != len(cost_plans):
    print(
        f"{len(cost_surface)} of {len(cost_plans)} declared cost levels are registered for this "
        "configuration; the surface below covers those and says nothing about the rest"
    )
if cost_surface.filter(pl.col("stage") != "cost_sensitivity").height:
    raise RuntimeError("A corrected cost hash has the wrong registry stage")

# %%
bps = cost_surface.filter(pl.col("regime") == "bps").sort("cost_value")


def first_zero_cost(column: str) -> float | None:
    """使 `column` 首次达到零的网格最低成本；若始终未达到，则返回 None。"""
    reached = bps.filter(pl.col(column) <= 0)
    return reached["cost_value"].min() if reached.height else None


first_crossing = first_zero_cost("sharpe_ci95_lo")
point_crossing = first_zero_cost("sharpe")
max_bps = bps["cost_value"].max()

fig_cost, ax_cost = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax_cost.plot(
    bps["cost_value"],
    bps["sharpe"],
    marker="o",
    color=COLORS["blue"],
    linewidth=2,
)
ax_cost.fill_between(
    bps["cost_value"],
    bps["sharpe_ci95_lo"],
    bps["sharpe_ci95_hi"],
    color=COLORS["blue"],
    alpha=0.14,
)
ax_cost.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax_cost.set_xlabel("One-way cost per traded notional (bps)")
ax_cost.set_ylabel("Annualized validation Sharpe")
if first_crossing is not None:
    ax_cost.axvline(first_crossing, color=COLORS["neutral"], linestyle=":", linewidth=1)
    ax_cost.annotate(
        "lower bound reaches zero",
        (first_crossing, ax_cost.get_ylim()[1]),
        xytext=(4, -8),
        textcoords="offset points",
        fontsize=8,
        color=COLORS["slate"],
        va="top",
    )
add_message_title(
    ax_cost,
    "Where the point path and its lower bound stand across the cost grid",
    "Validation 2019-2020; one-way costs; 95% block-bootstrap band",
)
show_with_alt(
    fig_cost,
    "Annualized validation Sharpe against one-way cost per traded notional, drawn as a marked "
    "line with its 95% block-bootstrap band shaded, a dashed line at zero, and a dotted vertical "
    "line where the lower bound first reaches zero if it does so inside the grid.",
)


# %%
def _crossing(cost: float | None) -> str:
    return f"{cost:.0f} bps" if cost is not None else "not within the grid"


print(
    f"Lower bound first reaches zero: {_crossing(first_crossing)}; "
    f"point Sharpe first reaches zero: {_crossing(point_crossing)}; "
    f"grid runs to {max_bps:.0f} bps one-way, where point Sharpe is {bps['sharpe'][-1]:.3f}"
)

# %% [markdown]
# 上方输出给出两条曲线各自首次达到零时的成本，若在网格范围内没有达到，也会明确说明。限制成本结论的是区间下界的零交叉，而非点估计曲线的零交叉：若点 Sharpe 仍高于零但置信带跨越零，这说明结果对成本具有一定稳健性，并非净表现估计。

# %% [markdown]
# <a id="3-paired-risk-effect-and-risk-cohort-selection-adjustment"></a>
#
# ## 3. 成对风险效应与风险候选组选择调整
#
# 领先的风险叠加方案会与其准确的配置基准按时间戳对齐比较。只针对风险控制的候选组用于衡量表面领先有多少可能来自在已声明控制项之间进行选择。它不消除更早的模型和配置搜索，因此只是总搜索成本的下界。

# %%
    # 这里使用未叠加风险规则的父策略，而非选中配置本身。对已叠加配置而言，二者是不同的行；若此处使用选中配置作基准，就会让胜出的风险叠加方案与自身比较，成对差值必为零。
baseline_returns = canonical_daily_returns(NO_OVERLAY_HASH)
leader_returns = canonical_daily_returns(risk_leader["backtest_hash"])
if baseline_returns is None or leader_returns is None:
    raise RuntimeError("Missing daily returns for the corrected configuration")
aligned = (
    baseline_returns.rename({"ret": "baseline_ret"})
    .join(leader_returns.rename({"ret": "challenger_ret"}), on="timestamp", how="inner")
    .sort("timestamp")
)
if aligned.is_empty():
    raise RuntimeError("The overlay and its baseline are flat across the canonical window")
    # `challenger_overlays_baseline` 规定挑战者存在平坦时段的含义；此处挑战者是叠加在这一准确配置之上的风险规则。两条序列都从选中配置首次交易的时段开始，因此叠加规则未交易的时段，代表它选择继续持有的仓位，也属于被测量的影响。默认处理适用于两条独立序列：挑战者开头的零值是首个信号前的预热期；若在此处使用默认处理，就会删除叠加规则最大的效应，并把 `sharpe_diff` 向零方向拉动，而这正是本测试要检验的方向。
paired_risk = compute_paired_uncertainty(
    aligned["challenger_ret"],
    aligned["baseline_ret"],
    periods_per_year=PERIODS_PER_YEAR,
    case_study=CASE_STUDY,
    label=LABEL,
    n_boot=2000,
    seed=SEED,
    challenger_overlays_baseline=True,
)

# %% [markdown]
# 选择调整只使用预先声明的风险叠加方案，并以无叠加配置作为经济基准。

# %%
returns_by_hash = {
    backtest_hash: canonical_daily_returns(backtest_hash)
    for backtest_hash in risk_surface["backtest_hash"]
}
fold_returns_by_hash = {
    backtest_hash: load_backtest_fold_metrics(CASE_STUDY, backtest_hash=backtest_hash)[
        "sharpe"
    ].to_numpy()
    for backtest_hash in risk_surface["backtest_hash"]
}
risk_cohort = compute_cohort_metrics(
    returns_by_hash,
    periods_per_year=PERIODS_PER_YEAR,
    baseline_returns=baseline_returns,
    fold_returns_by_hash=fold_returns_by_hash,
    rademacher_n_simulations=2000,
    rademacher_seed=SEED,
)
if (
    risk_leader["risk_type"] != "none"
    and risk_cohort.get("leader_hash") != risk_leader["backtest_hash"]
):
    raise RuntimeError("Risk cohort leader does not match the corrected configuration")

# %%
risk_diagnostics = pl.DataFrame(
    [
        {"diagnostic": "Paired Sharpe difference", "value": paired_risk["sharpe_diff"]},
        {"diagnostic": "Paired 95% lower bound", "value": paired_risk["sharpe_diff_ci95_lo"]},
        {"diagnostic": "Paired 95% upper bound", "value": paired_risk["sharpe_diff_ci95_hi"]},
        {"diagnostic": "Bootstrap win probability", "value": paired_risk["prob_challenger_wins"]},
        {"diagnostic": "Risk-cohort DSR ER p-value", "value": risk_cohort["dsr_er_pvalue"]},
        {"diagnostic": "Risk-cohort PBO", "value": risk_cohort["pbo"]},
        {"diagnostic": "Risk-cohort folds", "value": risk_cohort["pbo_n_folds"]},
    ]
)
print(
    f"Paired improvement of {risk_leader['risk_name']} over its allocation baseline: "
    f"{paired_risk['sharpe_diff']:+.3f} "
    f"[{paired_risk['sharpe_diff_ci95_lo']:.3f}, {paired_risk['sharpe_diff_ci95_hi']:.3f}]"
)
risk_diagnostics

# %% [markdown]
# 上方成对区间衡量风险规则自身的效应，并在对齐时间戳后与准确的配置基准比较。同一表中的选择调整诊断考虑了在固定控制项之间进行选择，但可用于时间稳定性分析的验证折仅剩两个，因此候选组统计基于稀疏样本。

# %% [markdown]
# <a id="4-holdout-result"></a>
#
# ## 4. 留出集结果
#
# 留出集预测由 `18_holdout_predictions` 生成，`19_holdout_backtest` 按本筛选流程选出的配置进行评分。本节只读取该结果，不创建结果，也不对其设置门槛。
#
# 这里有意不设置封存机制。封存机制——研究锁、核对拟合运行时间与锁定时间先后顺序的检查、对封存拟合和已发布拟合逐字段比对身份，以及读取 `holdout_evaluations` 谱系——旨在让留出集不可重复使用，并在所选配置变化时裁决应如何处理。留出集可以重复运行：若用错配置，就在正确配置上重跑；用于阻止重跑的机制会保留过时答案。这里以计数取代封存：每次拟合都会留有记录，同一窗口若对应多个留出拟合，就会报告该窗口曾被重复读取。
#
# 仍值得检查的不是留出集是否获准运行，而是磁盘上的行是否描述了此筛选流程实际选出的配置。只需做一次连接检查，下方就是。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_training_hash = db.execute(
        "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
        (strategy_carrier["prediction_hash"],),
    ).fetchone()[0]
    holdout_rows = db.execute(
        """
        SELECT b.backtest_hash, p.prediction_hash, p.training_hash, t.family, t.config_name,
               b.spec_json, bm.sharpe, bm.sharpe_ci95_lo, bm.sharpe_ci95_hi, bm.max_drawdown,
               t.label, p.checkpoint_kind, p.checkpoint_value, t.spec_json AS training_spec_json
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE b.stage = 'holdout'
        ORDER BY b.created_at
        """
    ).fetchall()

# %% [markdown]
# 所选配置在留出集上的拟合，按构造始终是与验证集拟合不同的训练运行：交叉验证几何属于训练身份的一部分，且留出折并非验证折。因此，不能按训练哈希将留出回测行与所选配置匹配。
#
# 另有五项必须一致，模型名称只是其中一项。
#
# - **模型族、配置和标签**用于确认拟合针对的是同一目标、使用的是同一估计器；[`18_holdout_predictions`](18_holdout_predictions.ipynb) 会执行该拟合。
# - **重新设键的字段以外的训练规格**用于确认计算过程相同、所固定的制品也相同。仅凭名称会误接受基于已退役特征制品的拟合——它会披着相同标签，却是不同的估计器。
# - **检查点**用于确认选择时采用的是训练安排中的同一个点。否则，发布十个检查点的模型就会提供十个留出集结果。
# - **策略投影**——配置器、集中度、风险叠加、执行和成本——用于确认这些预测构建的是同一个组合；[`19_holdout_backtest`](19_holdout_backtest.ipynb) 会运行该组合。
#
# 仅按模型匹配，会接受该模型在其他配置器下的留出行，或基于过期制品的行，并将其中任一种错误地报告为所选配置自身的样本外结果。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_source = db.execute(
        "SELECT family, config_name, label, spec_json FROM training_runs WHERE training_hash = ?",
        (carrier_training_hash,),
    ).fetchone()
    carrier_checkpoint = db.execute(
        "SELECT checkpoint_kind, checkpoint_value FROM prediction_sets WHERE prediction_hash = ?",
        (strategy_carrier["prediction_hash"],),
    ).fetchone()
if carrier_source is None or carrier_checkpoint is None:
    raise RuntimeError(
        f"the selected configuration lineage {carrier_training_hash} is not in this registry"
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


        # 比较整个回测规格，而非只比较策略区块。`strategy_view` 只返回信号、配置和风险区块，然后就结束；若基于它进行比较，就可能把佣金、滑点、成交时点或止损行为不同的留出回测误当成所选配置自身的结果——而固定这些设置，正是留出结果可与验证结果比较的关键。两次运行之间合理的差异是所用预测和价格面板切片，因此只从比较规格中排除这两项。
BACKTEST_VARYING_PATHS = (
    ("_runtime_backtest_config",),
    ("input_identity",),
    ("backtest_config", "metadata", "prediction_hash"),
    ("backtest_config", "metadata", "preset_path"),
)


def _comparable_backtest(spec: dict) -> dict:
    projected = spec
    for path in BACKTEST_VARYING_PATHS:
        projected = _without(projected, path)
    return projected


CARRIER_BACKTEST = _comparable_backtest(json.loads(strategy_carrier["spec_json"]))
CARRIER_TRAINING_SPEC = json.loads(carrier_source[3])


        # 推导所选配置在留出集上*应有*的身份，而不是通过比较字段近似判断。`build_holdout_training_spec` 与
        # 18_holdout_predictions 所拟合、19_holdout_backtest 所检查的推导方式相同，因此每个边界都在哈希中——标签缓冲期、限定训练起点的特征下界、折标识和请求元数据——其中任何一项不同，拟合身份就不同。
        # 这只需读取数据集，不需重新拟合。
OBSERVATIONS = (
    pl.read_parquet(_study.root / "labels" / f"{carrier_source[2]}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
# 要求具有当前解析后的训练规格才能推导身份——它会将解析器的逐折字段重新映射到留出折——因此按该旧架构拟合的配置无法用这种方式匹配。能推导时，这是最强的可用检查，会优先使用；无法推导时则执行较弱的结构检查，并说明采用了哪一种结果，因为“这是所选配置的留出集”和“这是同一配置的留出集”是两种不同说法，读者有权知道此处作出了哪种判断。
try:
    EXPECTED_HOLDOUT_TRAINING = training_hash_from_spec(
        build_holdout_training_spec(
            _study, CARRIER_TRAINING_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY
        )
    )
    HOLDOUT_MATCH_BASIS = f"derived training identity {EXPECTED_HOLDOUT_TRAINING}"
except (ValueError, KeyError, NotImplementedError) as exc:
    EXPECTED_HOLDOUT_TRAINING = None
    HOLDOUT_MATCH_BASIS = (
        f"family, configuration, label, checkpoint and strategy - the holdout identity could "
        f"not be derived from this configuration's training specification ({exc})"
    )
print(f"Holdout rows are matched to the selected configuration by {HOLDOUT_MATCH_BASIS}")


def is_this_carriers_holdout(row) -> bool:
    """所选配置本身在留出集上的重拟合结果，且使用选中的检查点。

    若能推导训练身份，它会承担大部分匹配工作：日期、随机种子或执行层级不同，或使用已退役特征制品的拟合，都会得到不同哈希，无法匹配。若无法推导身份，则直接检查相同的三个属性——同一估计器、针对同一目标、在留出集切分上拟合——但这种检查较弱，因为它不能固定训练区间。

    无论哪种情况，检查点都必须是当初选择时所用的那个；回测规格也必须描述同一组合，包括成本、成交时点和止损行为。这些正是只比较策略区块时会被允许改变的因素。
    """
    if (row[11], row[12]) != carrier_checkpoint:
        return False
    if _comparable_backtest(json.loads(row[5])) != CARRIER_BACKTEST:
        return False
    if EXPECTED_HOLDOUT_TRAINING is not None:
        return row[2] == EXPECTED_HOLDOUT_TRAINING
    if (row[3], row[4], row[10]) != (carrier_source[0], carrier_source[1], carrier_source[2]):
        return False
    _cv = (json.loads(row[13])["computation"].get("cv") or {}) if row[13] else {}
    return _cv.get("split") == "holdout"


matching = [r for r in holdout_rows if is_this_carriers_holdout(r)]
if len(matching) > 1:
    raise RuntimeError(
        f"{len(matching)} holdout rows match this configuration: "
        + ", ".join(r[0] for r in matching)
        + ". Two holdout results for one configuration cannot both be the out-of-sample "
        "evidence for it, and this notebook will not pick between them. Both rows stay in the "
        "registry - they are the record that the window was read twice - and the case study "
        "has to say which read it is publishing and why."
    )
holdout_result = matching[-1] if matching else None

# 按标签统计所有留出谱系，从 `prediction_sets` 读取，而非从上方回测行读取。原因有二，第二个尤其关键。属于其他配置的谱系仍意味着 2021 年窗口已被读取；若只统计匹配项，第二次或之后的读取就会被报告为干净证据。还有一种情况：18 已登记但 19 从未回测的拟合根本没有 `backtest_runs` 行——它同样为了生成预测而读取过窗口，若按回测计数就会完全漏掉。
with sqlite3.connect(REGISTRY_DB) as db:
    WINDOW_READS = {
        row[0]
        for row in db.execute(
            "SELECT DISTINCT p.training_hash FROM prediction_sets p "
            "JOIN training_runs t USING(training_hash) "
            "WHERE p.split = 'holdout' AND t.label = ?",
            (carrier_source[2],),
        )
    }
print(f"Selected configuration: {carrier_source[0]}/{carrier_source[1]} on {carrier_source[2]}")
if len(WINDOW_READS) > 1:
    print(
        f"The 2021 window carries {len(WINDOW_READS)} holdout training identities "
        f"({', '.join(sorted(WINDOW_READS))}), so it has been read on more than one "
        "configuration. Whichever of them this page reports, it is not a first read of an "
        "unseen window, and the out-of-sample claim below has to be discounted accordingly."
    )
print(
    f"Holdout rows in the registry: {len(holdout_rows)}; matching this configuration: {len(matching)}"
)
if holdout_result is None:
    print(
        "No holdout backtest for this configuration. Run 18_holdout_predictions and "
        "19_holdout_backtest. Any holdout rows already present describe a configuration the "
        "funnel no longer selects; leave them where they are, because they are the record "
        "that the window was read on that configuration."
    )
else:
    print(
        f"Holdout Sharpe {holdout_result[6]:.3f} "
        f"[{holdout_result[7]:.3f}, {holdout_result[8]:.3f}], "
        f"max drawdown {holdout_result[9]:.3f}"
    )

# %%
pl.DataFrame(
    [
        {
            "backtest_hash": r[0],
            "prediction_hash": r[1],
            "family": r[3],
            "config": r[4],
            "allocator": (strategy_view(json.loads(r[5])).get("allocation") or {}).get("method"),
            "risk": (strategy_view(json.loads(r[5])).get("risk") or {}).get("name"),
            "sharpe": r[6],
            "sharpe_ci_lo": r[7],
            "sharpe_ci_hi": r[8],
            "max_drawdown": r[9],
            "matches_carrier": is_this_carriers_holdout(r),
        }
        for r in holdout_rows
    ]
    if holdout_rows
    else []
)

# %% [markdown]
# 留出集数值是在一个窗口上的一次抽样，其区间说明了这次抽样能确定多少。该数值与验证结果并列报告，而非取代验证结果：验证 Sharpe 是多个折的平均值，留出 Sharpe 则来自单个时期，两者不是同一种测量；仅凭留出结果高于或低于验证结果，不能证明验证结果过于乐观。它能证明的是，筛选流程选出的配置曾在任何选择阶段都未查看的数据上运行一次。

# %% [markdown]
# <a id="5-publication-assessment"></a>
#
# ## 5. 发布评估
#
# 修正后的验证记录在内部是完整闭合的：每个计划中的配置、成本和风险哈希都存在，选中的风险结果也能精确复现。但闭合不等于有利。下方门槛表按各项检查自身的标准报告结果，其中成对风险区间需要仔细阅读。剩余问题既不是计算失败，也不是缺少留出集，而是留出集曾用于一个训练身份后来被本案例研究取代的拟合。


# %%
final_row = carrier.row(len(carrier) - 1, named=True)
stress = bps.sort("cost_value").row(len(bps) - 1, named=True)
assessment = pl.DataFrame(
    [
        {
            "gate": "Corrected validation configuration",
            "status": "PASS",
            "evidence": (
                f"{carrier_family}/{carrier_config} / {strategy_carrier['allocator']} / "
                f"top {strategy_carrier['top_k']} / {risk_leader['risk_name']}"
            ),
        },
        {
            "gate": "Validation Sharpe uncertainty",
            "status": "PASS" if final_row["sharpe_ci95_lo"] > 0 else "INCONCLUSIVE",
            "evidence": (
                f"{final_row['sharpe']:.3f} "
                f"[{final_row['sharpe_ci95_lo']:.3f}, {final_row['sharpe_ci95_hi']:.3f}]"
            ),
        },
        {
            "gate": "Paired risk improvement",
            "status": "PASS" if paired_risk["sharpe_diff_ci95_lo"] > 0 else "INCONCLUSIVE",
            "evidence": (
                f"{paired_risk['sharpe_diff']:+.3f} "
                f"[{paired_risk['sharpe_diff_ci95_lo']:.3f}, "
                f"{paired_risk['sharpe_diff_ci95_hi']:.3f}]"
            ),
        },
        {
            "gate": f"{stress['cost_value']:.0f} bps point stress",
            "status": "PASS" if stress["sharpe"] > 0 else "FAIL",
            "evidence": (
                f"Sharpe {stress['sharpe']:.3f} "
                f"[{stress['sharpe_ci95_lo']:.3f}, {stress['sharpe_ci95_hi']:.3f}]"
            ),
        },
        {
    # 这不是判断是否允许运行留出集的门槛——留出集可重复运行，本 notebook 不会对此设限。这里要回答两个问题：是否存在本筛选流程所选配置的留出结果？该窗口此前是否已经读取过？
    # 即使结果的下界排除零，若窗口之前已被读取，也不能判为 PASS；对已见窗口的第二次读取，无论结果数值如何，都不属于样本外。
            "gate": "Holdout on the selected configuration",
            "status": (
                "NOT RUN"
                if holdout_result is None
                else "INCONCLUSIVE"
                if len(WINDOW_READS) > 1 or holdout_result[7] <= 0
                else "PASS"
            ),
            "evidence": (
                "no holdout backtest for this configuration"
                if holdout_result is None
                else (
                    f"{holdout_result[6]:.3f} [{holdout_result[7]:.3f}, {holdout_result[8]:.3f}]"
                    + (
                        f"; window read on {len(WINDOW_READS)} configurations, so not a first read"
                        if len(WINDOW_READS) > 1
                        else ""
                    )
                )
            ),
        },
        {
            "gate": "Deployment claim",
            "status": "FAIL",
            "evidence": "validation-positive is not out-of-sample efficacy",
        },
    ]
)
assessment

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 修正后的 v3.1 验证配置，就是上方评估表中列出的模型、配置器、top-k 和风险规则。资格依据规范验证窗口的覆盖度确定，因此检查点在该窗口之外多出的决策日期不会带来优势。
# 2. 阶段图显示筛选流程实际产生的各阶段 Sharpe；若配置和风险规则分别有所改善，阶段点数就在 1 到 3 之间。每个阶段的区间都很宽：点估计路径的变化幅度远大于不确定性区间的收窄幅度。
# 3. 风险规则带来的成对改进，以其相对于准确配置基准的区间报告。选择调整涵盖固定控制项，但可用于稳定性分析的验证折只剩两个。
# 4. 应根据成本曲线的下界解读结果，而非根据点估计路径。成本图下方的单元格报告每条曲线首次达到零时的成本；成本结论必须遵循下界的零交叉。
# 5. 留出集结果会被读取，但不设门槛。第 4 节将此筛选流程选出的配置在 2021 年的结果及其区间，与验证集记录并列，而非取代验证集记录：验证 Sharpe 是多个折的平均值，留出 Sharpe 则是单个时期的结果，二者是不同测量；差距本身不能证明验证结果过于乐观。若留出行描述的配置已不再是筛选流程所选配置，就应在当前选中的配置上重跑两个留出 notebook——本页不阻止这样做，也不应阻止。被取代的行会保留：它们是窗口曾被读取的唯一记录，本页会统计并说明这一点。
# 6. 记录所支持的是特定配置的验证结果，以及在该配置上的一次样本外抽样。一次区间很宽的抽样不构成部署结论；本 notebook 不作此类结论。
