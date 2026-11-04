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
# <a id="transaction-cost-sensitivity---fx-pairs"></a>
#
# # 交易成本敏感性：外汇货币对
#
# 本 notebook 从等权、仓位配置和风险覆盖总体中为每个标签选出一个验证策略，然后只改变其百分比交易成本。
# 敏感性网格不会参与后续模型或策略选择。
#
# 成本搜索最后进行，因为成本曲线只有针对实际将被交易的策略时才有意义；而在测量风险控制前，该策略尚未确定。
# 若在风险覆盖前进行搜索，网格衡量的将是下一个 notebook 可能会丢弃的配置。
#
# 这是扰动分析，而非选择过程。它检验成本模型有误时，已确定的策略会怎样；这与选择交易哪种策略是不同问题。
# 二者必须分开，原因是机械性的：若策略可以依据自身成本假设参与竞争，它就可能因为假设成本较低而获胜，
# 排名选出的将是最乐观的成本假设，而非最佳策略。
#
# **此处为何使用基点**。外汇点差以 pip 报价，是汇率本身的一部分，因此摩擦成本按比例收取；不存在按单位计费的
# 股票或合约。名义价格稳定，或能从报价数据测得点差的案例会按每股收费；对汇率使用固定的单位费用，就相当于假设
# 点差随价格水平变化，但事实并非如此。配置网格范围为每个交易腿 0 至 50 个基点；实际报价区间主要货币对约为
# 1 至 3 个基点，交叉盘约为 3 至 8 个基点，因此网格中大部分范围有意超出合理水平。
#
# `config/setup.yaml` 将成本组成部分列为点差和掉期点。该列表是一种分类，用于第 18 章教学 notebook 描述摩擦成本
# 包含哪些内容；回测则对每个交易腿收取一个汇总费率。因此这条曲线扰动的是汇总费用，隔夜持仓融资成本只作说明，
# 不单独定价。
#
# **学习目标**
#
# - 按回测 Sharpe 从不可变的验证候选集中选择策略。
# - 沿成本曲线保留模型、检查点、信号、配置和执行身份。
# - 将成本敏感性分析排除在正式选择候选组之外。
# - 将成本曲线解读为关于换手率的结果。
#
# **书中参考**：第 18 章
#
# **前置条件**：`15_risk_management`。

# %%
"""为每个外汇预测标签运行一条成本敏感性曲线。"""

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
    get_cost_grid_bps,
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
MAX_COST_POINTS = 0
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
SUPERSEDES_COST_BACKTESTS: str = "live"
# 与各总体遵循同一规则：候选集在名称下不可变，因此上游重新构建出新一代时，必须指出要替换哪个集合。此处以完整
# 集合名称为键，因为拒绝写入时会打印该名称。`15_risk_management` 已集中说明其原因。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:pre-cost-strategies": "live",
    "fx_pairs:fwd_ret_5d:pre-cost-strategies": "live",
    "fx_pairs:fwd_ret_21d:pre-cost-strategies": "live",
}

# %% [markdown]
# <a id="select-one-strategy-for-each-label"></a>
#
# ## 为每个标签选择一个策略
#
# 正式选择会同时考虑信号、仓位配置和风险覆盖总体——规范验证 rank-1 也正是从这三个阶段中选择，见
# `case_studies/utils/strategy_analysis.py:resolve_canonical_rank1_lineage`。三者都是候选项，因为每个阶段都是前一
# 阶段的替代方案，而非按构造必然优于前者。若只列风险覆盖，就可能让成本网格评估某项风险控制，即使所有控制都
# 不如保持原仓位规则；若只列信号和配置，则会对风险 notebook 已改善过的策略进行成本搜索。下方会打印父策略
# 来自哪个阶段，而非预先假定；并同时打印最佳风险覆盖与最佳未覆盖配置之间的差值：负差值说明该标签下的控制
# 没有帮助。
#
# 成本变体是该选择的后代，不能借此提高自己被选中的机会。预览模式会从缩减目录中使用确定性配置请求，并且始终
# 不进入候选集。
#
# 选错父策略会产生静默失效。成本曲线仍会正确计算，总体也会冻结并通过验证，所有数值都正确——但描述的是本章
# 不会报告的策略。系统不会报错，因为对错误父策略做成本搜索本身仍是有效搜索。因此要打印父策略来自哪个阶段，
# 而非预先假定；此处的选择也会以与 `resolve_canonical_rank1_lineage` 相同的方式，从相同三个阶段中选择本章
# 后续描述的策略。

# %% tags=["results"]
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
if SPLIT != "validation":
    raise ValueError("cost sensitivity uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible cost request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写哪个注册表命名空间；
# 缩减设置只决定覆盖其中多少内容。根据缩减设置推断执行层级
# 会混淆两个概念，导致任何缩减运行都去查找预览预测；
# 而当上游是规范运行（测试套件会覆盖这种情况）时，缩减运行
# 就会解析不到任何行。
include_preview = EXECUTION_TIER == "preview"

# 执行层级决定命名空间，因此规范运行可以合理缩小范围——
# 但缩小后的运行声明的成员集合与规范总体不同，而总体一经写入即不可变。此类运行必须以自己的名称发布，
# 而不能以规范名称登记成本敏感性搜索的不完整快照。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or MAX_COST_POINTS or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the cost sweep, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current")
    & (pl.col("split") == SPLIT)
    & pl.col("complete")
    & (pl.col("execution_tier") == ("preview" if include_preview else "canonical"))
)
# `identity_status` 是某行写入时采用的模式版本，而非其生产者当前发布哪一代。模型 notebook 重新拟合后，被取代的
# 代次仍会完整留在注册表中，并标记为当前；仅靠此筛选会将已退役预测集带入搜索。`superseded_members` 会读取
# 血缘——参见 `13_backtest`，它会在冻结基线总体前排除同一批成员。
# `SUPERSEDES_COST_BACKTESTS` 指定本次运行在其发布名称下要取代的快照，并按相同规则通过
# `population_supersedes` 提供。该值在名称首次发布前为空；首次发布后，上游重新拟合会改变此总体的成员列表，
# 若未提供该值，注册表就会拒绝写入。`13_backtest` 已集中说明其原因。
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
    raise RuntimeError("cost sensitivity resolved no complete prediction rows")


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


selected_by_label: dict[str, BacktestResult] = {}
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
        selected_by_label[label] = _preview_leader(
            covered.filter(pl.col("label") == label), registered_allocations
        )
else:
    baselines = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "equal-weight-baselines", scope=POPULATION_NAME),
        )
    )
    allocations = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME),
        )
    )
    risk_overlays = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "risk-overlay-backtests", scope=POPULATION_NAME),
        )
    )
# 标签来自本次运行解析出的上游总体，而非本 notebook 自身的目录。上游缩减运行覆盖的标签少于目录本身；在本地
# 重建列表就意味着依照约定复现上游缩减。未缩小范围时，运行会发布规范名称，此时两组标签必须完全一致。
    upstream = [*baselines, *allocations, *risk_overlays]
    upstream_labels = sorted({_label(result) for result in upstream})
    if not upstream_labels:
        raise RuntimeError("the upstream populations carry no labels")
    if not POPULATION_NAME and upstream_labels != sorted(catalog.get_column("label").unique()):
        raise RuntimeError(
            "the canonical upstream populations do not cover every label in the catalog: "
            f"upstream {upstream_labels}, "
            f"catalog {sorted(catalog.get_column('label').unique())}"
        )
# 可用性和顺序都来自 `selectable_validation_candidates`，即 `resolve_solvent_carrier` 用来排序的函数。在此重新推导
# 使成本曲线针对了错误策略：上方三个总体按完整内容读取，而前面单元格的已退役预测筛选只应用于*目录*，没有应用
# 于*这些总体*。`56070f34dff1` 是已发布的风险覆盖回测，其预测 `9eb5f506a0ee` 已被重新拟合所取代，却因此留在此处，
# 按原始 Sharpe 获胜，并让 11 个成本点都针对案例不会报告的策略运行；而使用 resolver 的 `19_strategy_analysis`
# 报告的是 `747e7e47abaa`。系统没有报错，因为对错误父策略进行成本搜索本身仍是有效搜索。
    #
# 排序顺序也很重要，不仅是可用性。如果候选集中包含保形方法，resolver 会在所有成员都有定价的时间戳上重新排序：
# 否则，一个在预热期放弃预测的校准方法会将这些决策记为零，并与覆盖更长时间段的配置器比较。`best_validation_sharpe()`
# 只按已存储的数值排序，不会执行上述任一处理。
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
                "sweeping costs over a strategy nothing reports."
            )
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:pre-cost-strategies", scope=POPULATION_NAME
        )
        # 冻结集合记录选择实际查看的字段，因此其中只包含可选择成员，而非三个总体列出的所有行。
        candidates = CandidateSet.create(
            study,
            name=_set_name,
            members=eligible,
            supersedes=candidate_set_supersedes(
                study, name=_set_name, declared=SUPERSEDES_CANDIDATE_SETS.get(_set_name)
            ),
        )
        candidate_sets[label] = candidates
        leader = min(eligible, key=lambda result: _eligible_order[result.hash])
        if not isinstance(leader, BacktestResult):
            raise TypeError("strategy selection did not return a backtest")
        selected_by_label[label] = leader


def _overlay_gap(label: str) -> dict[str, object]:
    """该标签下风险控制带来的验证期 Sharpe 变化。

    父策略从上游三个阶段中选择，因此只有未应用风险覆盖的配置也参与竞争时，“风险覆盖获胜”和“风险覆盖带来改善”
    才是同一主张。此处会报告比较双方：最佳风险覆盖、与之比较的最佳信号或配置策略，以及两者的差值。若差值为负，
    就说明该标签下风险控制带来的成本高于节省，所选父策略也就不会使用风险覆盖。
    """
    members = candidate_sets[label].members
    rows = study.backtests.table().filter(
        pl.col("backtest_hash").is_in(list(members))
        & (pl.col("split") == "validation")
        & pl.col("sharpe").is_not_null()
    )
    overlaid = rows.filter(pl.col("stage") == "risk_overlay")
    un_overlaid = rows.filter(pl.col("stage").is_in(["signal", "allocation"]))
    best_overlaid = overlaid.get_column("sharpe").max() if overlaid.height else None
    best_un_overlaid = un_overlaid.get_column("sharpe").max() if un_overlaid.height else None
    gap = (
        best_overlaid - best_un_overlaid
        if best_overlaid is not None and best_un_overlaid is not None
        else None
    )
    return {
        "best_overlaid_sharpe": best_overlaid,
        "best_un_overlaid_sharpe": best_un_overlaid,
        "overlay_gap": gap,
    }


pl.DataFrame(
    [
        {
            "label": label,
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
            **(_overlay_gap(label) if label in candidate_sets else {}),
        }
        for label, result in selected_by_label.items()
    ]
)

# %% [markdown]
# <a id="plan-and-freeze-exact-cost-siblings"></a>
#
# ## 规划并冻结确切的成本同级变体
#
# 已配置的成本网格以每个交易腿的总基点数表示，佣金和滑点各承担一半。身份审计只移除成本字段和章节标签；
# 其余每个字段都必须与选中的验证策略一致。正式运行会在写入首个回测前冻结完整敏感性集合。
#
# 将成本平均分给佣金和滑点是建模约定，而非测量结果。数据并未说明两种摩擦成本相等；采用这一拆分，是为了让
# 单个配置费率可以填入回测引擎分别收取的两个字段。应看总成本，而非各半部分。
#
# 曲线生成后衡量的是换手率。成本通过每次再平衡时的 `|delta w|` 进入收益序列，因此策略对假设费率的敏感性取决于
# 组合变动幅度和发生频率，而非预测准确度。两种策略即使毛 Sharpe 相同，其盈亏平衡点也可能相差一个数量级；
# 绘制曲线而非只报告一个数值，正是因为单一费率下看不出这种差异。应读取曲线与零线的交点，并将其与上方的报价
# 区间比较：在交易成本为 3 个基点的货币对上，策略若能承受 40 个基点仍有余地；若在 4 个基点时就失效，所谓
# 优势实际上只是点差。

# %% tags=["results"]
cost_grid = get_cost_grid_bps(CASE_STUDY_ID)
if MAX_COST_POINTS:
    cost_grid = cost_grid[:MAX_COST_POINTS]
if not cost_grid:
    raise RuntimeError("the cost grid is empty")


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
        "risk": deepcopy(strategy.get("risk")),
        "execution_mode": strategy.get("rebalance", {}).get("mode"),
    }


def _non_cost_projection(spec: dict[str, Any]) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    config = projected.get("backtest_config", {})
    config.pop("commission", None)
    config.pop("slippage", None)
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是一个绝对文件系统路径，`case_studies/utils/registry/specs.py` 已因该原因将其从身份哈希中排除。在此比较它会
        # 使检查针对 notebook 从哪里运行而非其生成什么结果：一个工作树中写入的同级结果永远无法与另一个工作树登记的
        # 父结果匹配，错误信息还会误称策略字段发生变化。
        metadata.pop("preset_path", None)
    # 父结果由登记它时的引擎版本序列化，而同级结果使用当前安装版本，因此 `BacktestConfig` 后续新增的字段可能只
    # 出现在一侧，尽管二者描述的是同一策略。`ml4t-backtest` 从 0.1.3 升至 0.1.6 时新增了
    # `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`，导致所有在 2026-09-12 之前登记的
    # fx_pairs 和 crypto_perps_funding 父策略都因“策略字段发生变化”而未通过检查。将双方都通过当前安装模式进行往返
    # 序列化，可用同一套字段表达比较，因此检查针对的是本 notebook 构建的内容，而非生成被比较行的引擎版本；今后
    # 新增字段也会自动覆盖，无需逐项列出。`ensure_backtest_spec` 则有意不进行往返序列化，因为在那里结果会被哈希，
    # 丢弃未知键会改变身份；而此处只做比较，不生成哈希。由于 dataclass 固定了模式并丢弃未知键，因此会将元数据
    # 合并回序列化结果。
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt.pop("commission", None)
        rebuilt.pop("slippage", None)
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


cost_jobs = []
for label, selected in selected_by_label.items():
    arguments = _strategy_arguments(selected)
    for total_bps in cost_grid:
        costs = {
            "commission_bps": total_bps / 2.0,
            "slippage_bps": total_bps / 2.0,
        }
        plan = plan_backtests(
            study,
            predictions=_catalog_row(selected),
            signal=arguments["signal"],
            allocation=arguments["allocation"],
            risk=arguments["risk"],
            costs=costs,
            chapter="ch18",
            execution_mode=arguments["execution_mode"],
        )
        if len(plan.members) != 1:
            raise RuntimeError("a cost plan must contain exactly one backtest")
        cost_jobs.append(
            {
                "label": label,
                "selected": selected,
                "arguments": arguments,
                "total_bps": total_bps,
                "costs": costs,
                "backtest_hash": plan.expected_hashes[0],
            }
        )

planned_hashes = [job["backtest_hash"] for job in cost_jobs]
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned cost requests collapse to the same identity")

cost_population = None
if not include_preview:
    costs_name = research_name(CASE_STUDY_ID, "cost-sensitivity-backtests", scope=POPULATION_NAME)
    cost_population = OfficialPopulation.create(
        study,
        name=costs_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=costs_name, declared=SUPERSEDES_COST_BACKTESTS
        ),
    )
    print(f"Frozen expected cost population: {cost_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-cost-grid-and-validate-its-membership-without-making-it-selectable"></a>
#
# ## 执行已冻结的成本网格，并验证其成员关系但不将其纳入选择
#
# 总体会在填充它的单元格中完成验证：预期集合在首个成员运行前就已写下，只有 `require_complete` 能将该声明转为
# 已发布结果。发布并不意味着它可供选择——成本敏感性曲线围绕的是策略并未选择的参数，而后续选择读取的是配置总体。
#
# “已登记但不可选择”这一差别值得具体说明，因为两部分都是有意设计的。这些行会像其他回测一样写入注册表，且标记
# 为完整和当前：读者可以查找该曲线结果并重新推导。它们不可选择，是因为下游阶段读取的是具名总体，而非查询注册表
# 中所有完整记录，因此成本变体不会成为任何排名集合的成员。区分依据是阶段读取哪个总体，而非行上的标志——所以，
# 若某个阶段直接查询注册表，就会静默纳入同一策略在 11 个不同假设费率下的副本并对其排名。

# %% tags=["results"]
# 若不分别计数，全部重新计算的搜索与一次也未重算的搜索会打印相同摘要。`run_backtests` 会直接返回已登记且完整的
# 身份，而不重新运行；这既使重跑成本可控，也意味着单看成员数量无法判断本次运行是否实际完成了工作。
#
# 运行器已记录每个成员的处理方式，并在 `execution.diagnostics` 中以 `status` 标记为 "reused" 或 "completed"。
# 若改为与已登记哈希比较，两个方向都会出错：已登记但不完整的回测也在该集合中，会被重新计算，却被报告为复用；
# 预览重跑读取的表默认排除预览行，于是所有被复用的成员都会被报告为新计算。
run_status: list[str] = []
cost_results: list[BacktestResult] = []
cost_rows = []
for job in cost_jobs:
    selected = job["selected"]
    arguments = job["arguments"]
    execution = run_backtests(
        study,
        predictions=_catalog_row(selected),
        signal=arguments["signal"],
        allocation=arguments["allocation"],
        risk=arguments["risk"],
        costs=job["costs"],
        chapter="ch18",
        execution_mode=arguments["execution_mode"],
    )
    if len(execution.results) != 1:
        raise RuntimeError("a cost request must produce exactly one backtest")
    result = execution.results[0]
    if result.hash != job["backtest_hash"]:
        raise RuntimeError("a completed cost identity differs from the frozen plan")
    if _non_cost_projection(result.spec()) != _non_cost_projection(selected.spec()):
        raise RuntimeError("a cost sibling changed a non-cost strategy field")
    if result.registry_record()["stage"] != "cost_sensitivity" or not result.complete:
        raise RuntimeError("a cost result is incomplete or misclassified")
    cost_results.append(result)
    run_status.extend(entry["status"] for entry in execution.diagnostics)
    cost_rows.append(
        {
            "label": job["label"],
            "total_cost_bps": job["total_bps"],
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
        }
    )

served = run_status.count("reused")
print(
    f"Cost siblings: {reuse_disclosure(len(cost_results) - served, served)}, "
    f"{len(cost_results)} in the population"
)

if not include_preview:
    if cost_population is None:
        raise RuntimeError("the canonical cost population was not frozen before execution")
    cost_population.require_complete()
    print(f"Official cost-sensitivity population: {cost_population.hash}")
else:
    print("Preview cost curves remain outside official populations and candidate sets.")

pl.DataFrame(cost_rows).sort("label", "total_cost_bps")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 每个标签都从上游三个阶段中选出一个验证策略作为父策略，因此曲线定价的是本章实际报告的策略，而非其同级变体。
# - 成本变体保留所有非成本身份字段。
# - 为保证完整性会冻结成本敏感性结果，但它们不参与后续选择。若策略可凭自身成本假设参与竞争，它就会因假设成本
#   消失而胜出。
# - 外汇成本以基点表示，因为点差按汇率比例报价。已声明的成本组成只作分类；回测对每个交易腿收取一个汇总费率。
# - 曲线衡量换手情况。应读取它与零线的交点，并与报价区间比较，而非只看任一费率下的 Sharpe。
#
# 此处得到的盈亏平衡点仍是验证期数值，且换手率会随市场状态变化：策略在波动期交易越多，恰好在点差最宽时支付的
# 成本也越多，固定费率下计算出的曲线无法反映这一点。曲线界定了问题范围，但并未解决问题。
