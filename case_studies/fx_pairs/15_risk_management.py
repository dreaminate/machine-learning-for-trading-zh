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
# <a id="position-risk-controls---fx-pairs"></a>
#
# # 仓位风险控制：外汇货币对
#
# 前两个阶段已决定持有什么、持有多少；仓位风险规则决定何时停止持有。因此，这是首个效果取决于持有期间价格路径
# 而非首尾点的阶段：对前面各阶段而言，持有期末下跌 4% 的仓位与途中曾下跌 9% 但最终仍下跌 4% 的仓位无法区分；
# 止损规则则会区分它们。
#
# 此处比较的规则已在 `config/setup.yaml` 中声明，而非在 notebook 中临时设计：包括 4 个固定止损水平和 5 个
# 移动止损。本案例没有组合层面控制，例如应用于整个组合的回撤上限或日亏损上限，因此本阶段不会约束总体风险，
# 而是分别管理每个仓位。
#
# 本 notebook 从等权和投资组合配置总体中为每个标签选出一个验证策略，然后只改变其预先声明的仓位风险规则。成本敏感性
# 结果不参与选择；原因是避免选择偏差，而非为了整洁：成本搜索会在多种成本假设下重新定价同一个策略，若将这些行
# 纳入排名，晋级的就会是在最宽松成本模型下测量的策略。比较表面上是在比较策略，实际比较的却是成本假设。
#
# **学习目标**
#
# - 从不可变的验证候选组中选择一个父策略。
# - 在保留上游身份的同时比较已声明的仓位控制规则。
# - 最终策略选择前冻结完整的风险总体。
# - 理解为何尝试过的变体数量应与其带来的任何改善一并报告。
#
# **书中参考**：第 19 章
#
# **前置条件**：`14_portfolio_management`。

# %%
"""为每个标签运行已声明的外汇仓位风险控制规则。"""

from copy import deepcopy
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    OfficialPopulation,
    Result,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    research_name,
    reuse_disclosure,
    run_backtests,
    superseded_members,
)
from case_studies.utils.backtest_presets import EngineBacktestConfig
from case_studies.utils.strategy_analysis import selectable_validation_candidates
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_K = 0
TOP_N_PREDICTIONS = None
MAX_RISK_VARIANTS = 0
# 风险覆盖网格作用于每个标签的多少个父策略。`None` 表示读取
# `backtest.sweep.top_n_predictions.risk_overlay`，每个案例都将它声明为 1，而且有意保持较窄：
# 这是有意保持的窄范围：风险覆盖是在相同验证折上进行的第二次搜索，因此书中要回答的问题是控制规则能否改善选择
# 流程已选出的配置。直到 2026-09-20，下方的 1 都是字面量 `min(eligible, ...)`，而非从声明读取的数值；因此
# 其他四个案例可以调整宽度，当前案例却不行。扩大运行范围会改变此处所有已发布名称下的成员列表，因此无论缩小
# 还是扩大范围，都必须使用下方断言的 `POPULATION_NAME`。
TOP_N_COMBOS = None
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
# `POPULATION_NAME` 限定本 notebook *写入*的范围。它读取的等权基线由 `13_backtest` 写入，并使用规范名称；因此，
# 若缩减运行在该查询中沿用自己的 scope，就会请求一个从未写入过的总体，并以 "resolved to 0 current identities
# among 0 snapshots" 停止。空字符串表示读取规范基线，同时将输出限定在自己的 scope 中，这是部分重跑所需的形式；
# `None` 表示"输出使用什么 scope，输入也使用同一 scope"。`14_portfolio_management` 在 #1109 中加入了相同参数，
# 它与本 notebook 是同级任务。
BASELINE_POPULATION_NAME: str | None = None
# 写入时，`df20d72ab319` 是 `fx_pairs:risk-overlay-backtests` 的 tip；`create` 只接受当前 tip，因此这个字面值
# 只在本 notebook 下次发布前有效。`"live"` 指向血缘，并在运行时依据血缘解析。
SUPERSEDES_RISK_BACKTESTS: str = "live"
# 候选集与总体一样，按名称不可变；因此上游重新构建出新一代时，必须指出要替换哪个集合。这里以完整集合名称为键，
# 因为拒绝写入时会打印该名称：直接粘贴错误信息中提到的名称是最自然的处理方式，而且必须能够成功。
# 通过 `candidate_set_supersedes` 解析，而不直接传给 `create`，因为读者的干净克隆中没有可供取代的代次，
# 而 `create` 会拒绝声称要替换某个已有代次的首个版本。
#
# `"live"` 指向血缘而非其中某一代，因此这些值不会再次过期。它要替换的四个哈希中有三个已失效：三个
# `pre-risk-strategies` 集合在 2026-09-09 已推进到新代（`d966caa61faf` -> `669d50f0f525`，
# `fde7af05fff6` -> `93b56a9dfb42`，`ff269dc95622` -> `f70630285818`），因此每个哈希都指向已被自身后继
# 取代的代次；若此处再次移动成员列表，拟合完成后冻结时就会被拒绝。`bf21ae4c9070` 当时仍是
# `fx_pairs:holdout-candidates` 的 head，下一次发布时也会遇到同样情况。
# 参见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:pre-risk-strategies": "live",
    "fx_pairs:fwd_ret_5d:pre-risk-strategies": "live",
    "fx_pairs:fwd_ret_21d:pre-risk-strategies": "live",
    "fx_pairs:holdout-candidates": "live",
}

# %% [markdown]
# <a id="select-the-parent-strategy"></a>
#
# ## 选择父策略
#
# 正式运行使用与成本 notebook 相同的“信号加配置”候选组。预览模式会从缩减后的预测目录中解析一个确定性的配置结果。
#
# 每个标签选一个父策略，即从已封存的风险前候选组中选择验证期回测 Sharpe 最高者。与成本 notebook 共用候选组
# 是有意设计：两个阶段从同一策略分支，因此结果是同一父策略的同级变体，可以相互对照。若各阶段分别选择自己的
# 父策略，同一标签的成本结果和风险结果就会描述不同策略，二者之间的比较也就没有意义。
#
# 候选组先封存，再进行排名；因此“最佳”是针对固定集合而言。若选出后还能增加成员，后续运行就可以追溯地改变
# 本 notebook 所选择的策略，却不会留下任何变化记录。
#
# 下方的 `identity_status == "current"` 筛选存在与 `13_backtest` 所述相同的陷阱：它标明某行写入时使用的模式
# 版本，并不说明其生产者当前是否仍在发布该行。重新拟合后，被取代的代次仍会完整留在注册表中并标记为当前，因此
# 只靠该筛选会将已退役的预测集纳入候选组——而且不会报错，因为退役预测仍能产生正确回测。`superseded_members`
# 会读取记录退役信息的血缘关系。

# %% tags=["results"]
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
if SPLIT != "validation":
    raise ValueError("risk comparison uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible risk request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写哪个注册表命名空间；
# 缩减设置只决定覆盖其中多少内容。根据缩减设置推断执行层级
# 会混淆两个概念，导致任何缩减运行都去查找预览预测；
# 而当上游是规范运行（测试套件会覆盖这种情况）时，缩减运行
# 就会解析不到任何行。
include_preview = EXECUTION_TIER == "preview"


def _resolve_baseline_scope(output_scope: str, input_scope: str | None) -> str:
    return output_scope if input_scope is None else input_scope


baseline_population_name = _resolve_baseline_scope(POPULATION_NAME, BASELINE_POPULATION_NAME)

# 执行层级决定命名空间，因此规范运行可以合理缩小范围——
# 但缩小后的运行声明的成员集合与规范总体不同，而总体一经写入即不可变。此类运行必须以自己的名称发布，
# 而不能以规范名称登记风险覆盖搜索的不完整快照。
if (
    (
        TOP_K
        or TOP_N_PREDICTIONS is not None
        or MAX_RISK_VARIANTS
        or LABEL
        or TOP_N_COMBOS is not None
    )
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run does not sweep the declared risk overlay population, so it cannot publish "
        "the canonical one; pass POPULATION_NAME to give it its own"
    )
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current")
    & (pl.col("split") == SPLIT)
    & pl.col("complete")
    & (pl.col("execution_tier") == ("preview" if include_preview else "canonical"))
)
# `identity_status` 是某行写入时采用的模式版本，而非其生产者当前发布哪一代。模型 notebook 重新拟合后，被取代的
# 代次仍会完整留在注册表中，并标记为当前；仅靠此筛选会将已退役预测集带入搜索。`superseded_members` 会读取
# 血缘——参见 `13_backtest`，它会在冻结基线总体前排除同一批成员。
# `SUPERSEDES_RISK_BACKTESTS` 使用哨兵值 `"live"`，指向本次运行发布所用的血缘；`population_supersedes` 会在写入
# 时解析当前生效的代次。该名称尚未发布第一代时，它会解析为空，这也是读者在干净克隆中看到的情况；首次发布后，
# 上游重新拟合会改变此总体的成员列表，若未提供 tip，注册表就会拒绝写入。`13_backtest` 已集中说明其原因。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if TOP_N_PREDICTIONS is not None:
    catalog = catalog.sort("label", "family", "config_name", "checkpoint_value").head(
        TOP_N_PREDICTIONS
    )
if catalog.is_empty():
    raise RuntimeError("risk comparison resolved no complete prediction rows")


def _open_backtests(population: OfficialPopulation) -> list[BacktestResult]:
    population.require_complete()
    opened = [Result.open(study, value) for value in population.members]
    if any(not isinstance(result, BacktestResult) for result in opened):
        raise TypeError(f"population {population.name!r} contains a non-backtest result")
    return [result for result in opened if isinstance(result, BacktestResult)]


def _label(result: BacktestResult) -> str:
    return str(result.lineage()["training_spec"]["label"])


def _registered_preview_allocations() -> pl.DataFrame:
    """读取上游为预览运行登记的配置回测结果。

    只读取一次谓词。若分别用它判断哪些标签有覆盖、以及选择某标签的领先结果，就会要求两处谓词永远一致：
    若收紧一处，另一处仍会纳入某个标签，随后又拒绝该标签的回测；这正是本函数要避免的
    "no preview allocation backtests are registered" 错误。
    """
    return study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "allocation")
        & (pl.col("execution_tier") == "preview")
        & (pl.col("identity_status") == "current")
        & pl.col("complete")
    )


def _preview_leader(rows: pl.DataFrame, registered_allocations: pl.DataFrame) -> BacktestResult:
    """读取 14 为该标签登记的一次仓位配置回测。

    重新构造身份会根据本 notebook 自身默认值重新声明两个上游运行的选择：其 `top_k` 和领先配置器。预览会由各
    notebook 独立缩减范围，因此这些只是对另一运行参数的猜测；猜错后会查找一个从未写入的哈希，而不是报告参数
    不一致。
    """
    registered = registered_allocations.filter(
        pl.col("prediction_hash").is_in(rows.get_column("prediction_hash").implode())
    )
    if registered.is_empty():
        raise RuntimeError(
            "no preview allocation backtests are registered for this prediction "
            "catalog; run 14_portfolio_management at the same reduction first"
        )
    row = registered.sort("family", "config_name", "checkpoint_value", "backtest_hash").row(
        0, named=True
    )
    result = Result.open(study, row["backtest_hash"], include_preview=True)
    if not isinstance(result, BacktestResult) or not result.complete:
        raise RuntimeError("the deterministic preview allocation result is not complete")
    return result


selected_by_label: dict[str, list[BacktestResult]] = {}
candidate_sets: dict[str, CandidateSet] = {}
if include_preview:
# 标签来自上游预览实际登记的内容，与下方规范分支遵循相同规则。若枚举本 notebook 自身的目录，就会让
# _preview_leader 查询 `14_portfolio_management` 未配置投资组合配置的标签，并为每个标签抛出
# "no preview allocation backtests are registered"；这会将运行本应执行的缩减误报为上游缺失。
    registered_allocations = _registered_preview_allocations()
    covered = catalog.filter(
        pl.col("prediction_hash").is_in(
            registered_allocations.get_column("prediction_hash").implode()
        )
    )
    if covered.is_empty():
        raise RuntimeError(
            "no preview allocation backtests cover this prediction catalog; "
            "run 14_portfolio_management at the same reduction first"
        )
    for label in sorted(covered.get_column("label").unique()):
        selected_by_label[label] = [
            _preview_leader(covered.filter(pl.col("label") == label), registered_allocations)
        ]
else:
    baselines = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(
                CASE_STUDY_ID, "equal-weight-baselines", scope=baseline_population_name
            ),
        )
    )
    allocations = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME),
        )
    )
# 标签来自本次运行解析出的上游总体，而非本 notebook 自身的目录。上游缩减运行覆盖的标签少于目录本身；在本地
# 重建列表就意味着依照约定复现上游缩减。未缩小范围时，运行会发布规范名称，此时两组标签必须完全一致。
    upstream = [*baselines, *allocations]
    upstream_labels = sorted({_label(result) for result in upstream})
    if not upstream_labels:
        raise RuntimeError("the upstream populations carry no labels")
    if not POPULATION_NAME and upstream_labels != sorted(catalog.get_column("label").unique()):
        raise RuntimeError(
            "the canonical upstream populations do not cover every label in the catalog: "
            f"upstream {upstream_labels}, "
            f"catalog {sorted(catalog.get_column('label').unique())}"
        )
# 可用性和顺序都来自 `selectable_validation_candidates`，即 `resolve_solvent_carrier` 排名的函数。在此重新推导
# 会让风险变体覆盖案例从未发布过的策略：上方总体按完整内容读取，而且没有任何步骤对其应用已退役预测检验，因此
# 后续重新拟合已取代的预测仍可能凭原始 Sharpe 胜出。`16_costs` 也有同样的问题。
    _eligible_order = {
        row["backtest_hash"]: position
        for position, row in enumerate(
            selectable_validation_candidates(CASE_STUDY_ID, labels=[LABEL] if LABEL else None)
        )
    }
    for label in upstream_labels:
        members = [result for result in upstream if _label(result) == label]
        eligible = [result for result in members if result.hash in _eligible_order]
        if not eligible:
            raise RuntimeError(
                f"none of the {len(members)} upstream backtests for {label} is selectable: "
                "every one is retired on the backtest or the prediction side, or belongs to no "
                "population its producer publishes. Re-run the validation stages rather than "
                "sweeping risk controls over a strategy nothing reports."
            )
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:pre-risk-strategies", scope=POPULATION_NAME
        )
        # 冻结集合会记录选择实际看到的内容，因此只包含可选择成员，而非三个总体列出的每一行。
        candidates = CandidateSet.create(
            study,
            name=_set_name,
            members=eligible,
            supersedes=candidate_set_supersedes(
                study, name=_set_name, declared=SUPERSEDES_CANDIDATE_SETS.get(_set_name)
            ),
        )
        candidate_sets[label] = candidates
        leaders = sorted(eligible, key=lambda result: _eligible_order[result.hash])[:TOP_N_COMBOS]
        if not all(isinstance(leader, BacktestResult) for leader in leaders):
            raise TypeError("strategy selection did not return a backtest")
        selected_by_label[label] = leaders

pl.DataFrame(
    [
        {
            "label": label,
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
        }
        for label, results in selected_by_label.items()
        for result in results
    ]
)

# %% [markdown]
# <a id="plan-and-freeze-exact-risk-siblings"></a>
#
# ## 规划并冻结确切的风险同级变体
#
# 每项仓位规则都在 `config/setup.yaml` 中声明。本案例没有组合层面控制。身份审计只删除风险配置块和章节标签；
# 预测、信号、仓位配置、已配置成本和执行约定都必须保持不变。正式运行会在首个回测写入前冻结所有预期风险身份。
#
# 审计确认每个结果是同一策略的变体，而非另一种策略。若两次回测只在止损规则上不同，就可以相减；若止损和成本
# 模型都不同，则不能如此比较，而且输出也不会说明你看到的是哪种情况。精确移除风险配置块和章节标签，并要求其余
# 内容匹配，才能验证这一点，而非仅作假设。
#
# 解读止损结果前，应先了解止损如何触发。`ml4t.backtest.risk` 中的 `StopLoss` 和 `TrailingStop`，在价格框架
# 提供高低价范围时依据 bar 的最低价或最高价触发；若没有范围，则退回使用收盘价。因此，同一个阈值会根据 bar
# 包含的信息成为不同规则。成交价格是另一项单独配置：按止损价、bar 极值或收盘价成交，会为同一次止损触发产生
# 实质不同的结果；而在止损最需要处理的高波动时期，这些成交方式之间的差异会更大。因此，止损测得的收益部分
# 取决于成交模型；这是一个已声明的假设，而非市场本身的性质。

# %% tags=["results"]
position_controls = get_position_risk_controls(CASE_STUDY_ID)
if get_portfolio_risk_controls(CASE_STUDY_ID):
    raise RuntimeError("FX declares position controls only")
if MAX_RISK_VARIANTS:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
if not position_controls:
    raise RuntimeError("the position-risk grid is empty")


def _risk_payload(control: dict[str, Any]) -> dict[str, Any]:
    if control["type"] == "time_exit":
        rule = {"type": control["type"], "bars": int(control["bars"])}
    else:
        rule = {"type": control["type"], "threshold": float(control["threshold"])}
    return {"name": control["name"], "position_rules": [rule]}


def _catalog_row(result: BacktestResult) -> pl.DataFrame:
    prediction_hash = result.registry_record()["prediction_hash"]
    row = catalog.filter(pl.col("prediction_hash") == prediction_hash)
    if row.height != 1:
        raise RuntimeError(f"prediction {prediction_hash} resolved to {row.height} catalog rows")
    return row


def _strategy_arguments(result: BacktestResult) -> dict[str, Any]:
    strategy = result.spec()["strategy"]
    return {
        "signal": deepcopy(strategy["signal"]),
        "allocation": deepcopy(strategy.get("allocation")),
        "execution_mode": strategy.get("rebalance", {}).get("mode"),
    }


def _non_risk_projection(spec: dict[str, Any]) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    projected.get("strategy", {}).pop("risk", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是一个绝对文件系统路径，因此已被 `_HASH_EXCLUDED_METADATA` 从身份哈希中排除。在此比较它会使 notebook
        # 拒绝来自其他检出环境的同级结果，只接受登记其父结果的那个检出环境中的结果。
        metadata.pop("preset_path", None)
    # 父配置结果由登记它时所用的引擎版本序列化，而风险结果使用当前安装的版本；因此 `BacktestConfig` 后续新增的字段，
    # 可能只出现在一侧，尽管两者描述的是同一策略。`ml4t-backtest` 从 0.1.3 升至 0.1.6 时新增了
    # `account.lock_notional_update_mode` 和 `position_sizing.share_rounding` 两个字段；此前它们是隐式默认值，
    # 此后模式将其显式列出：`NEAREST` 是引擎原本使用的舍入方式；只有在多头现金政策为 `lock_notional` 时，
    # `POSITION_LEGS` 才会产生作用。所有 fx_pairs 父策略都早于这些字段，因此这项比较在两个名称上都报告了
    # 同一行为对应的策略字段发生变化。
    #
    # 将双方都通过当前安装的模式进行往返序列化，可用同一套字段表达比较，因此比较的是本 notebook 构建的策略，
    # 而不是生成被比较行的引擎版本；今后新增字段也会自动覆盖，无需逐项列出。
    # `14_portfolio_management.py`、`16_costs.py` 和 `19_strategy_analysis.py` 已采用该方法；此前遗漏的是此处的投影。
    # `ensure_backtest_spec` 则有意不进行往返序列化，因为在那里结果会被哈希，丢弃未知键会改变身份；而此处只做比较，
    # 不生成哈希。由于 dataclass 固定了模式并丢弃未知键，因此会将元数据合并回序列化结果。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


risk_jobs = []
for label, selected_results in selected_by_label.items():
    for selected in selected_results:
        arguments = _strategy_arguments(selected)
        for control in position_controls:
            risk = _risk_payload(control)
            plan = plan_backtests(
                study,
                predictions=_catalog_row(selected),
                signal=arguments["signal"],
                allocation=arguments["allocation"],
                risk=risk,
                chapter="19",
                execution_mode=arguments["execution_mode"],
            )
            if len(plan.members) != 1:
                raise RuntimeError("a risk plan must contain exactly one backtest")
            risk_jobs.append(
                {
                    "label": label,
                    "selected": selected,
                    "arguments": arguments,
                    "risk": risk,
                    "risk_name": control["name"],
                    "backtest_hash": plan.expected_hashes[0],
                }
            )

planned_hashes = [job["backtest_hash"] for job in risk_jobs]
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned risk requests collapse to the same identity")

risk_population = None
if not include_preview:
    risks_name = research_name(CASE_STUDY_ID, "risk-overlay-backtests", scope=POPULATION_NAME)
    risk_population = OfficialPopulation.create(
        study,
        name=risks_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=risks_name, declared=SUPERSEDES_RISK_BACKTESTS
        ),
    )
    print(f"Frozen expected risk population: {risk_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-risk-grid-and-validate-what-was-frozen"></a>
#
# ## 执行已冻结的风险网格，并验证冻结结果
#
# 总体会在填充它的单元格中完成验证：预期集合在首个成员运行前就已写下，只有 `require_complete` 能将该声明转为
# 已发布结果。

# %% tags=["results"]
# 若不分别计数，全部重新计算的搜索与一次也未重算的搜索会打印相同摘要。`run_backtests` 会直接返回已登记且完整的
# 身份，而不重新运行；这既使重跑成本可控，也意味着单看成员数量无法判断本次运行是否实际完成了工作。
#
# 运行器已记录每个成员的处理方式，并在 `execution.diagnostics` 中以 `status` 标记为 "reused" 或 "completed"。
# 若改为与已登记哈希比较，两个方向都会出错：已登记但不完整的回测也在该集合中，会被重新计算，却被报告为复用；
# 预览重跑读取的表默认排除预览行，于是所有被复用的成员都会被报告为新计算。
run_status: list[str] = []
risk_results: list[BacktestResult] = []
risk_rows = []
for job in risk_jobs:
    selected = job["selected"]
    arguments = job["arguments"]
    execution = run_backtests(
        study,
        predictions=_catalog_row(selected),
        signal=arguments["signal"],
        allocation=arguments["allocation"],
        risk=job["risk"],
        chapter="19",
        execution_mode=arguments["execution_mode"],
    )
    if len(execution.results) != 1:
        raise RuntimeError("a risk request must produce exactly one backtest")
    result = execution.results[0]
    if result.hash != job["backtest_hash"]:
        raise RuntimeError("a completed risk identity differs from the frozen plan")
    if _non_risk_projection(result.spec()) != _non_risk_projection(selected.spec()):
        raise RuntimeError("a risk sibling changed a non-risk strategy field")
    if result.registry_record()["stage"] != "risk_overlay" or not result.complete:
        raise RuntimeError("a risk result is incomplete or misclassified")
    risk_results.append(result)
    run_status.extend(entry["status"] for entry in execution.diagnostics)
    risk_rows.append(
        {
            "label": job["label"],
            "risk_name": job["risk_name"],
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
        }
    )

served = run_status.count("reused")
print(
    f"Risk overlays: {reuse_disclosure(len(risk_results) - served, served)}, "
    f"{len(risk_results)} in the population"
)

if not include_preview:
    if risk_population is None:
        raise RuntimeError("the canonical risk population was not frozen before execution")
    risk_population.require_complete()
    print(f"Official risk population: {risk_population.hash}")

pl.DataFrame(risk_rows).sort("label", "risk_name")

# %% [markdown]
# <a id="freeze-the-set-the-holdout-will-choose-from"></a>
#
# ## 冻结留出集将要选择的集合
#
# 本案例在验证集上回测过的所有成员都会纳入：等权基线、仓位配置变体和风险覆盖。比较约定明确每个成员必须一致的
# 字段，因此基于不同标签、特征或折拟合的候选项不会悄悄进入留出集将要选择的集合。此处只打印身份；选择的价值
# 如何由 `19_strategy_analysis` 回答。
#
# 上方没有任何表格报告该集合的大小，但下方每个数值都依赖于它。每个父策略尝试 9 项仓位规则；此前还尝试了多个
# 配置器和模型配置。最佳成员会领先其他成员一定幅度，而其中一部分只是同一验证期内多次尝试后选出的最大值。
# 结果本身不会标出这一点：胜出止损规则的 Sharpe、回撤和命中率都是正确计算的；若读者只看到胜者，就会以为策略
# 更优，而看不到它是从一个未在页面注明大小的集合中取最大值。因此，成员数量与领先者同样重要；集合要冻结而非
# 剪枝到胜者；留出集也应针对整个集合使用一次，而非只针对领先者。
#
# 冻结而非剪枝也会保留负面结果。某个止损水平使策略变差，也是关于该策略的一项发现；只有当失败成员仍与胜出成员
# 一起保留在集合中时，这一结果才可见。

# %%
if not include_preview:
    _holdout_set_name = research_name(CASE_STUDY_ID, "holdout-candidates", scope=POPULATION_NAME)
    holdout_candidates = CandidateSet.create(
        study,
        name=_holdout_set_name,
        members=[*baselines, *allocations, *risk_results],
        comparison_contract={"comparable_fields": ["label_artifact", "feature_artifacts", "cv"]},
        supersedes=candidate_set_supersedes(
            study,
            name=_holdout_set_name,
            declared=SUPERSEDES_CANDIDATE_SETS.get(_holdout_set_name),
        ),
    )
    selected = holdout_candidates.best_validation_sharpe()
    print(f"Frozen holdout candidate set: {holdout_candidates.hash}")
    print(f"Validation-selected backtest: {selected.hash}")
else:
    print("Preview risk results remain outside official populations and candidate sets.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 风险变体与成本变体来自同一“信号加配置”候选组，因此同一标签的成本结果和风险结果描述同一个父策略。
# - 每项比较只改变一条已声明的仓位风险规则。身份审计会强制执行这一点，因为两个结果若既在止损规则上不同，
#   又在其他方面不同，就不能相减，而输出也不会指出这一点。
# - 成本敏感性结果不参与选择：若纳入，晋级的会是在最宽松成本假设下测量的策略，而非表现最佳的策略。
# - 止损读取持有期内的价格路径，这是之前阶段都没有做的。其测得的收益取决于 bar 包含什么信息，以及配置的成交模型。
# - 最终候选集包含各标签的信号、配置和风险结果；其大小就是最终胜者所来自的试验次数。
#
# 此处止损显示的改善是在验证集上测得的，止损水平也是根据同一验证期选出的。能否保留该改善要由留出集回答；
# 这个问题只问一次，而且答案可以是否定的。
