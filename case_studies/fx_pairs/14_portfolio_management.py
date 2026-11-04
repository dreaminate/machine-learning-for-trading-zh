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
# <a id="portfolio-allocation---fx-pairs"></a>
#
# # 投资组合配置：外汇货币对
#
# 基线回测通过等规模持有每个选中货币对，回答模型排序是否值得交易。但这有意将两个决定混在一起：持有
# 哪些货币对由模型决定；每个货币对持有多少则没有依据，因为等权就是不作仓位选择。本 notebook 将二者分开：
# 继承基线已选出的仓位，只改变仓位规模规则。
#
# 这种分离让比较结果可解读。若一次运行同时改变配置器和信号，而 Sharpe 随之改善，就无法判断是哪项变化带来改善。
# 因此，预测、`top_k` 映射、成本模型和执行假设都原样沿用胜出的基线；notebook 会强制检查这一点，而非仅作假设：
# 每次配置结果计算后，都逐字段对照其基线同伴的策略规格；任何非配置字段出现差异都会报错。若没有这项检查，
# “配置方法改善了 Sharpe”就可能实际描述了其他同时发生的变化。
#
# 正式运行会为每个标签推进验证期回测 Sharpe 最高的 10 个模型配置；每个配置保留各自最佳检查点和信号映射。
# 预览模式采用确定性的缩减目录选择，且不会写入正式总体或候选集，因此缩减运行不能以规范名称发布不完整网格。
#
# **学习目标**
#
# - 从不可变的等权候选集中选择配置。
# - 配置进入投资组合阶段时，保留选中的检查点和信号映射。
# - 固定预测、信号、成本和执行设置，只改变仓位配置方法。
# - 理解为何搜索要在计算前声明预期结果集合。
#
# **书中参考**：第 17 章
#
# **前置条件**：`13_backtest`。

# %%
"""基于已冻结的等权总体运行外汇仓位配置搜索。"""

from collections.abc import Iterable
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
    strategy_warmup_periods,
    superseded_members,
)
from case_studies.utils.backtest_presets import EngineBacktestConfig
from case_studies.utils.sweep_config import (
    get_allocators,
    get_top_n_predictions,
    top_n_cap,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_N_CONFIGS = 0
TOP_K = 0
TOP_N_PREDICTIONS = None
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
BASELINE_POPULATION_NAME = None
# `e487eb0d75db` 不属于注册表中的任何血缘；本 notebook 使用 `research_name` 构造发布名称。
# 因此无法通过该哈希判断它是否已失效，或仍在等待首次发布。`"live"` 指向血缘本身，并在运行时根据该名称解析。
SUPERSEDES_ALLOCATION_BACKTESTS: str = "live"

# 候选集写入后即被冻结，因此成员与记录代次不同时，运行必须指出要替换哪一集合——`15_risk_management` 和
# `16_costs` 已采用相同方式。这里以完整集合名称为键，因为拒绝写入时会打印该名称。
# 通过 `candidate_set_supersedes` 解析，而不直接传给 `create`，因为读者的干净克隆中没有可供取代的代次，
# 而 `create` 会拒绝声称要替换某个已有代次的首个版本。
#
# `"live"` 指向血缘而非某一代，因此这些值不会再次过期。它要替换的哈希——`77b9631c7f13`、`1c6a3826af9f`、
# `db7b24f2a58b`——不属于注册表中的任何血缘。三个血缘都被重置并重新启动，而非通过 supersede 取代：每个当前
# head 的 `supersedes_hash` 都是 NULL，因此在各自名称下属于第一代。若发生成员变化（早前注释提到的情况：
# `10a_dl_lstm` 登记 `lstm_h64` 检查点后，等权基线从 1,452 增至 1,572），旧哈希就应保留为 head 的
# `supersedes_hash`。现在没有，因此实际发生的事件不同于这些哈希所经历的事件，旧值也无法恢复。
#
# 若改为直接指定当前 head，则只会在冻结这些集合的 notebook 下次运行前有效，因为 `create` 只接受当前 head，
# 而 head 每次发布都会变化。参见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:equal-weight-candidates": "live",
    "fx_pairs:fwd_ret_5d:equal-weight-candidates": "live",
    "fx_pairs:fwd_ret_21d:equal-weight-candidates": "live",
}

# %% [markdown]
# <a id="resolve-the-equal-weight-inputs"></a>
#
# ## 解析等权输入
#
# 规范执行会读取基线 notebook 冻结的确切总体。按标签划分的候选集是此处唯一使用的绩效排名。选取单位是模型配置；
# 配置晋级时，其最佳检查点和信号映射也一并晋级。
#
# 本单元格的关键是读取已冻结的总体，而非重新构造目录；这点值得说明，因为走捷径看似无害。本 notebook 可以自行
# 查询注册表中的完整验证预测，并得到一个看起来正确的列表。但它不会与计算基线时使用的列表相同：上游缩减运行
# 覆盖的标签少于目录本身，因此在此重建输入就意味着依照约定复现另一个 notebook 的缩减；约定一旦漂移，比较双方
# 就从未在同一集合上测量。
#
# 下方的一个筛选存在一种无法从任何输出数据框看出的失效。`identity_status == "current"` 记录某行写入时采用的
# 模式版本；它不能说明生产该行的 notebook 是否仍在发布它。模型 notebook 重新拟合后，被取代的代次仍会完整留在
# 注册表中，并标记为当前；仅依据这三列筛选就会将它带入搜索。整个过程不会报错：每次回测都会运行，每个 Sharpe
# 都会正确计算，最终表格看起来也完全正常——但网格的一部分使用的是基线总体已不再包含的预测。
# `superseded_members` 会读取血缘而非状态列；这是唯一能识别已退役代次的方式。

# %%
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
max_sleeve = n_assets // 2
if SPLIT != "validation":
    raise ValueError("allocation selection uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible allocation request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写哪个注册表命名空间；
# 缩减设置只决定覆盖其中多少内容。根据缩减设置推断执行层级
# 会混淆两个概念，导致任何缩减运行都去查找预览预测；
# 而当上游是规范运行（测试套件会覆盖这种情况）时，缩减运行
# 就会解析不到任何行。
include_preview = EXECUTION_TIER == "preview"


def _resolve_baseline_scope(output_scope: str, input_scope: str | None) -> str:
    return output_scope if input_scope is None else input_scope


def _scope_baseline_labels(
    baseline_labels: list[str], catalog_labels: list[str], population_name: str
) -> list[str]:
    """将基线标签限制为本次运行的目录实际包含的标签。

    缩减运行可以将目录缩小到一个标签——这是单标签部分重跑的常见形式——同时仍读取包含全部标签的规范基线总体。
    规范路径的相等性保护有意不应用于缩减运行；若不进行此筛选，调用方就会遍历目录中不存在的标签，为每个标签
    写入候选集，随后目录查询会失败并报出基线，而非导致失败的标签不匹配。

    未缩减的运行会原样返回，因为相等性保护已确认两组标签一致；在此缩小范围会掩盖不一致，而非报告它。
    """
    if not population_name:
        return baseline_labels
    held = set(catalog_labels)
    scoped = [label for label in baseline_labels if label in held]
    if not scoped:
        raise RuntimeError(
            "the equal-weight baselines carry none of the catalog's labels: "
            f"baselines {baseline_labels}, catalog {sorted(held)}"
        )
    return scoped


baseline_population_name = _resolve_baseline_scope(POPULATION_NAME, BASELINE_POPULATION_NAME)

# 执行层级决定命名空间，因此规范运行可以合理缩小范围——
# 但缩小后的运行声明的成员集合与规范总体不同，而总体一经写入即不可变。此类运行必须以自己的名称发布，
# 而不能以规范名称登记投资组合配置搜索的不完整快照。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or TOP_N_CONFIGS or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the allocation sweep, so it cannot publish the canonical "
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
# `SUPERSEDES_ALLOCATION_BACKTESTS` 指定本次运行在其发布名称下要取代的快照，并按相同规则通过
# `population_supersedes` 提供。该值在名称首次发布前为空；首次发布后，上游重新拟合会改变此总体的成员列表，
# 若未提供该值，注册表就会拒绝写入。`13_backtest` 已集中说明此处逻辑。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if catalog.is_empty():
    raise RuntimeError("allocation resolved no complete prediction rows")


def _result_config(result: BacktestResult) -> tuple[str, str, str]:
    training = result.lineage()["training_spec"]
    return str(training["label"]), str(training["family"]), str(training["config_name"])


def _select_configuration_survivors(
    ranked_results: Iterable[BacktestResult], limit: int | None
) -> list[BacktestResult]:
    """为每个不同的模型配置保留最佳基线结果。

    ``limit`` 是 ``sweep_config.top_n_cap`` 返回的上限，因此 ``None`` 表示保留所有不同配置。
    """
    survivors = []
    seen: set[tuple[str, str]] = set()
    for result in ranked_results:
        config = _result_config(result)[1:]
        if config in seen:
            continue
        survivors.append(result)
        seen.add(config)
        if len(survivors) == limit:
            break
    return survivors


def _baseline_top_k(result: BacktestResult) -> int:
    signal = result.spec()["strategy"]["signal"]
    if signal.get("method") != "equal_weight_top_k" or not isinstance(signal.get("top_k"), int):
        raise RuntimeError(f"baseline {result.hash} does not carry a valid top-k signal mapping")
    return int(signal["top_k"])


def _open_backtests(hashes: Iterable[str]) -> list[BacktestResult]:
    results = [Result.open(study, value, include_preview=include_preview) for value in hashes]
    if any(not isinstance(result, BacktestResult) for result in results):
        raise TypeError("the equal-weight population contains a non-backtest result")
    return [result for result in results if isinstance(result, BacktestResult)]


def _preview_baselines(rows: pl.DataFrame) -> list[BacktestResult]:
    """读取 `13_backtest` 登记的基线，而非重新构造。

    在此重建身份就意味着要重新声明上游运行的 `top_k`，而两个 notebook 会各自缩减范围：预览运行可以给
    `13_backtest` 设置独立的 `TOP_K`，却不会传给本 notebook，因此重建是在猜测另一个调用方的参数。猜错后不会
    报告参数不一致，而是计算一个从未写入的哈希并因找不到它而失败；更糟时还可能找到无关运行。下方规范分支
    已从已发布总体读取成员；这里则是从预览注册表进行同样的读取。
    """
    registered = study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "signal")
        & (pl.col("execution_tier") == "preview")
        & pl.col("prediction_hash").is_in(rows.get_column("prediction_hash").implode())
        & (pl.col("identity_status") == "current")
        & pl.col("complete")
    )
    if registered.is_empty():
        raise RuntimeError(
            "no preview equal-weight baselines are registered for this prediction "
            "catalog; run 13_backtest at the same reduction before this notebook"
        )
    return _open_backtests(registered.get_column("backtest_hash").unique().sort())


if include_preview:
    baseline_results = _preview_baselines(catalog)
else:
    baseline_population = OfficialPopulation.one(
        study,
        name=research_name(
            CASE_STUDY_ID,
            "equal-weight-baselines",
            scope=baseline_population_name,
        ),
    )
    baseline_population.require_complete()
    baseline_results = _open_backtests(baseline_population.members)

if any(result.registry_record()["stage"] != "signal" for result in baseline_results):
    raise RuntimeError("the allocation input contains a non-baseline backtest")

# %% [markdown]
# <a id="advance-one-checkpoint-and-mapping-per-configuration"></a>
#
# ## 每个配置晋级一个检查点和映射
#
# 正式运行会为每个标签对完整基线结果排序。每个模型配置的首个结果是它在验证期 Sharpe 上表现最佳的检查点和信号
# 映射。该结果占用一个已声明名额，也是该配置唯一晋级的成员。
#
# 去重使不同模型族的 10 个名额可以比较。每个配置会针对每个检查点和每个 `top_k` 映射各运行一次回测，因此保存
# 10 个检查点的模型族会以 10 个结果进入排名，而保存 2 个检查点的模型族则以 2 个结果进入。若直接取最好的 10 个
# 结果，网格中的大部分名额会被检查点较多的模型族占据；投资组合配置比较就会反映训练记录方式的差异。
# `_select_configuration_survivors` 会为每个不同的 `(family, config_name)` 保留最佳结果并删除其余结果，因此每个
# 配置恰好占据一个名额，并携带赢得该名额的检查点。
#
# 配置所携带的 `top_k` 会从胜出结果自身的规格中读取，不会在此重新声明。因此，`TOP_K` 是检查项而非设置项：
# 缩减运行若传入不同值，不会静默重映射仓位，而会直接报错。静默重映射会改变持有的货币对；这正是本 notebook
# 要固定不变的变量，而重映射后的结果仍会是某个策略的有效回测。
#
# 候选集写入后即被冻结。因此成员变化的运行必须指定要取代的代次，而不能覆盖它：选择这 10 个配置所依据的排名
# 本身也是一个已发布对象；后续读者必须能查看作出选择时使用的集合，而非当前集合。

# %% tags=["results"]
# 两个参数都可以设置此上限。`TOP_N_CONFIGS` 是本 notebook 自身的参数，早于其他投资组合 notebook 使用的覆盖项；
# `TOP_N_PREDICTIONS` 是共享参数，此前只用于上方的范围缩小检查——因此启动器传入该参数后，运行仍会按声明宽度
# 搜索并以自己的总体名称发布，却不会出现 `Passed unknown parameter` 提示。现在任一参数都会设置宽度；若二者
# 取值不同则会报错，而非擅自选择其中一个。
if TOP_N_CONFIGS and TOP_N_PREDICTIONS is not None and TOP_N_CONFIGS != TOP_N_PREDICTIONS:
    raise ValueError(
        f"TOP_N_CONFIGS={TOP_N_CONFIGS} and TOP_N_PREDICTIONS={TOP_N_PREDICTIONS} both set the "
        "allocation width and disagree; pass one"
    )
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = TOP_N_CONFIGS or get_top_n_predictions(CASE_STUDY_ID, "allocation")
top_n = TOP_N_PREDICTIONS
# 0 表示选择所有配置，与 setup.yaml 中 `top_n_predictions.signal` 的写法相同。`_select_configuration_survivors` 在
# 上限为 0 时已经会保留所有配置，因为追加结果后 `len(survivors) == limit` 不可能成立；下方计数检查却将其与
# `min(0, ...)` 比较，因而报告选择不完整。
config_cap = top_n_cap(top_n)
selected_baselines: dict[str, list[BacktestResult]] = {}
candidate_sets: dict[str, CandidateSet] = {}

# 标签来自本次运行解析出的基线，而非本 notebook 自身的目录。上游缩减运行覆盖的标签少于目录本身；在本地重建标签
# 列表，就意味着依照约定复现 `13_backtest` 的缩减，正是读取已登记总体要避免的猜测。若运行未缩小范围，它就会
# 发布规范名称，因此两组标签必须完全一致。
baseline_labels = sorted({_result_config(result)[0] for result in baseline_results})
if not baseline_labels:
    raise RuntimeError("the equal-weight baselines carry no labels")
if not POPULATION_NAME and baseline_labels != sorted(catalog.get_column("label").unique()):
    raise RuntimeError(
        "the canonical baseline population does not cover every label in the catalog: "
        f"baselines {baseline_labels}, catalog {sorted(catalog.get_column('label').unique())}"
    )
baseline_labels = _scope_baseline_labels(
    baseline_labels, sorted(catalog.get_column("label").unique()), POPULATION_NAME
)

for label in baseline_labels:
    label_results = [result for result in baseline_results if _result_config(result)[0] == label]
    if include_preview:
        ranked_results = sorted(
            label_results,
            key=lambda result: (*_result_config(result)[1:], result.hash),
        )
    else:
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:equal-weight-candidates", scope=POPULATION_NAME
        )
        candidates = CandidateSet.create(
            study,
            name=_set_name,
            members=label_results,
            supersedes=candidate_set_supersedes(
                study, name=_set_name, declared=SUPERSEDES_CANDIDATE_SETS.get(_set_name)
            ),
        )
        candidate_sets[label] = candidates
        ranked_results = list(candidates.ranked_validation_sharpe())
        if any(not isinstance(result, BacktestResult) for result in ranked_results):
            raise TypeError("validation-Sharpe ranking returned a non-backtest result")
    selected_baselines[label] = _select_configuration_survivors(ranked_results, config_cap)
    available_configs = {_result_config(result)[1:] for result in label_results}
    expected_configs = (
        len(available_configs) if config_cap is None else min(config_cap, len(available_configs))
    )
    if len(selected_baselines[label]) != expected_configs:
        raise RuntimeError(f"configuration selection for {label} is incomplete")

baseline_predictions = {result.registry_record()["prediction_hash"] for result in baseline_results}
if not POPULATION_NAME:
    missing = set(catalog.get_column("prediction_hash")) - baseline_predictions
    if missing:
        raise RuntimeError(
            "the canonical baseline population does not cover every prediction in the "
            f"catalog: {len(missing)} uncovered"
        )
selected_rows = []
for label, survivors in selected_baselines.items():
    for baseline in survivors:
        prediction_hash = baseline.registry_record()["prediction_hash"]
        member = catalog.filter(pl.col("prediction_hash") == prediction_hash)
        if member.height != 1:
            raise RuntimeError(
                f"selected baseline {baseline.hash} resolved to {member.height} prediction rows"
            )
        selected_rows.append(member.with_columns(pl.lit(_baseline_top_k(baseline)).alias("top_k")))

selected = pl.concat(selected_rows).unique(subset=["prediction_hash"], maintain_order=True)
if selected.get_column("prediction_hash").n_unique() != selected.height:
    raise RuntimeError("allocation input contains duplicate prediction identities")
selected.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "top_k",
    "prediction_hash",
).sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="plan-and-freeze-the-allocation-grid"></a>
#
# ## 规划并冻结配置网格
#
# 每个请求只改变配置器。选中的预测和 `top_k` 映射会从胜出的基线结果直接传入共享回测接口。正式运行会在写入首个
# 配置结果前冻结所有预期身份。
#
# 先冻结总体，才能让发布的总体成为一项承诺，而非事后报告。任何回测开始前都会计算并记录每个预期身份，因此集合由
# 请求决定，而非由结果决定。配置执行失败会留下未填充的名额，`require_complete` 会拒绝该总体；它不能静默退出并
# 留下一个看似完整的缩小网格。顺序很重要，因为另一种做法——收集并发布所有已完成任务——会令总体成员取决于哪些
# 运行恰好成功；这是一种无人有意作出的选择，事后也无法查明。
#
# 对 `planned_hashes` 的重复检查防范同一问题的一种更隐蔽形式。两个配置请求若只在身份之外的字段不同，就会合并为
# 一个哈希，导致网格中的不同回测少于上方计划表显示的数量。系统不会报错：第二个请求会找到第一个请求已登记且完整
# 的结果并直接返回，摘要也会将它计入。将计划哈希与其自身集合比较，才能把这种情况转成错误，而非让一行与自身
# 比较后通过。
#
# 组合分层上限是多空账户特有的。若 `top_k` 为 *k*，策略会做多 *k* 个、做空 *k* 个，因此需要 `2k` 个不同货币对，
# 并且不能超过投资范围的一半。超过该上限的请求不是账户可以持有的组合，但回测仍会生成收益序列——它对应的仓位
# 集合是策略实际不可能建立的。

# %%
allocators = get_allocators(CASE_STUDY_ID)
if not allocators or any(config.get("method") == "equal_weight" for config in allocators):
    raise RuntimeError("allocation methods must be non-empty and exclude the equal-weight baseline")

jobs: list[dict[str, Any]] = []
if TOP_K and selected.filter(pl.col("top_k") != TOP_K).height:
    raise RuntimeError("TOP_K differs from the mapping selected by the upstream baseline")
for label, top_k in selected.select("label", "top_k").unique().sort("label", "top_k").iter_rows():
    rows = selected.filter((pl.col("label") == label) & (pl.col("top_k") == top_k)).drop("top_k")
    if top_k > max_sleeve:
        raise RuntimeError(
            f"selected top_k {top_k} exceeds the {max_sleeve}-pair sleeve ceiling for a "
            f"long-short account on {n_assets} pairs"
        )
    for allocation in allocators:
        jobs.append(
            {
                "label": label,
                "top_k": top_k,
                "allocation": allocation,
                "predictions": rows,
                "expected": rows.height,
            }
        )

pl.DataFrame(
    [
        {
            "label": job["label"],
            "top_k": job["top_k"],
            "allocator": job["allocation"]["method"],
            "prediction_sets": job["expected"],
        }
        for job in jobs
    ]
)

# %% tags=["results"]
planned_hashes = []
for job in jobs:
    plan = plan_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        allocation=job["allocation"],
        chapter="17",
    )
    if len(plan.members) != job["expected"]:
        raise RuntimeError("an allocation plan omitted a selected prediction")
    planned_hashes.extend(plan.expected_hashes)
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned allocation requests collapse to the same identity")

allocation_population = None
if not include_preview:
    allocations_name = research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME)
    allocation_population = OfficialPopulation.create(
        study,
        name=allocations_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=allocations_name, declared=SUPERSEDES_ALLOCATION_BACKTESTS
        ),
    )
    print(f"Frozen expected allocation population: {allocation_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-allocation-grid-then-validate-what-was-frozen"></a>
#
# ## 执行已冻结的配置网格，再验证冻结结果
#
# 总体会在填充它的单元格中完成验证，因为两者是一体的：预期集合在首个成员运行前就已写下，只有
# `require_complete` 能将该声明转为已发布结果。
#
# 若某身份已登记且完整，执行会直接返回它而不重新计算；这使重跑 notebook 的成本可控，但也会令摘要产生歧义，除非
# 分别统计这两种情况。全部重算的搜索和完全不重算的搜索会以相同总体结束，并打印相同总数，因此下方计数会将实际
# 运行的任务与直接返回的任务分开。
#
# 逐结果与基线同伴比较，是确认受控变量确实保持不变的检查。系统会分别投影配置结果和基线的策略规格，并逐叶比较；
# 若任何非配置字段路径不同，就说明除配置器外还有其他内容发生变化。错误信息会同时报告不一致路径和值，而不是只
# 抛出笼统错误，让人知道比较已失效却不知道原因。收益、Sharpe 和换手率都无法发现这一点：同时改变信号与配置器的
# 结果仍然是另一策略的有效回测，表格看起来也会是正常的一行。

# %% tags=["results"]
# 若不分别计数，全部重新计算的搜索与一次也未重算的搜索会打印相同摘要。`run_backtests` 会直接返回已登记且完整的
# 身份，而不重新运行；这既使重跑成本可控，也意味着单看成员数量无法判断本次运行是否实际完成了工作。
#
# 运行器已记录每个成员的处理方式，并在 `execution.diagnostics` 中以 `status` 标记为 "reused" 或 "completed"。
# 若改为与已登记哈希比较，两个方向都会出错：已登记但不完整的回测也在该集合中，会被重新计算，却被报告为复用；
# 预览重跑读取的表默认排除预览行，于是所有被复用的成员都会被报告为新计算。
run_status: list[str] = []
allocation_results = []
for job in jobs:
    execution = run_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        allocation=job["allocation"],
        chapter="17",
    )
    if len(execution.results) != job["expected"]:
        raise RuntimeError("an allocation member disappeared during execution")
    allocation_results.extend(execution.results)
    run_status.extend(entry["status"] for entry in execution.diagnostics)

expected_count = sum(job["expected"] for job in jobs)
if len(allocation_results) != expected_count:
    raise RuntimeError(
        f"expected {expected_count} allocation runs, found {len(allocation_results)}"
    )
if {result.hash for result in allocation_results} != set(planned_hashes):
    raise RuntimeError("completed allocation identities differ from the frozen plan")
if any(
    not result.complete or result.registry_record()["stage"] != "allocation"
    for result in allocation_results
):
    raise RuntimeError("the allocation population is incomplete or misclassified")

served = run_status.count("reused")
print(
    f"Allocation backtests: {reuse_disclosure(len(allocation_results) - served, served)}, "
    f"{len(allocation_results)} in the population"
)


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """将嵌套规格展开为点分隔路径，以便指出不一致发生在哪里。"""
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def _non_allocation_projection(spec: dict[str, Any], *, drop_prices: bool) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    projected.get("strategy", {}).pop("allocation", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是一个绝对文件系统路径，因此已被 `_HASH_EXCLUDED_METADATA` 从身份哈希中排除。在此比较它会使 notebook
        # 拒绝来自其他检出环境的同级结果，只接受登记其父结果的那个检出环境中的结果。
        metadata.pop("preset_path", None)
    if drop_prices:
        projected.get("input_identity", {}).pop("prices", None)
    # 基线由登记它时所用的引擎版本序列化，而配置结果使用当前安装的版本，因此 `BacktestConfig` 后续新增的字段，
    # 可能只出现在一侧；尽管二者描述的是同一策略。`ml4t-backtest` 从 0.1.3 升至 0.1.6 时，新增了
    # `account.lock_notional_update_mode` 和 `position_sizing.share_rounding` 两个字段；此前它们是隐式默认值，
    # 此后模式将其显式列出。2026-09-14 对九个注册表的检查发现，排行榜中唯一一对不一致的结果恰好只差这两项，
    # 而 Sharpe 相同。所有 fx_pairs 信号行都早于这些字段，因此 2026-09-12 之后计算的每个配置结果都会因
    # “策略字段发生变化”的错误信息而未通过该检查。
    #
    # 将双方都通过当前安装的模式进行往返序列化，可用同一套字段表达比较，因此比较的是本 notebook 构建的策略，
    # 而不是生成被比较行的引擎版本；今后新增字段也会自动覆盖，无需逐项列出。
    # `16_costs.py` 和 `19_strategy_analysis.py` 已对相同两个字段采用该方法；此前遗漏的是此处的投影。
    # `ensure_backtest_spec` 则有意不进行往返序列化，因为在那里结果会被哈希，丢弃未知键会改变身份；而此处只做
    # 比较，不生成哈希。由于 dataclass 固定了模式并丢弃未知键，因此会将元数据合并回序列化结果。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


for result in allocation_results:
    prediction_hash = result.registry_record()["prediction_hash"]
    signal = result.spec()["strategy"]["signal"]
    siblings = [
        baseline
        for baseline in baseline_results
        if baseline.registry_record()["prediction_hash"] == prediction_hash
        and baseline.spec()["strategy"]["signal"] == signal
    ]
    if len(siblings) != 1:
        raise RuntimeError(
            f"allocation {result.hash} resolved to {len(siblings)} equal-weight siblings"
        )
    # input_identity.prices 是配置方法的函数，并非需要在配置方法之间保持不变的内容。矩量配置器会声明预热期，
    # load_backtest_prices_for 会将价格加载窗口起点放宽这段周期数，返回的数据框摘要因此会与等权基线不同——
    # 这是有意为之：额外前缀被滚动窗口消耗，并从收益汇总中排除。
    #
    # 该判断根据配置结果作出一次，并应用于比较双方。若分别根据各自规格中的配置方法作判断，配置结果投影会删除该键，
    # 而基线投影仍保留它；这样双方差异在于键是否存在，而非键值本身，反而使本要保证公平的比较变得不相等。
    #
    # 配置器未声明预热期时，双方加载的窗口相同；此时摘要能实际检查配置方法是否改变了价格输入。
    drop_prices = bool(
        strategy_warmup_periods({"allocation": result.spec()["strategy"].get("allocation")})
        if result.spec()["strategy"].get("allocation")
        else 0
    )
    allocation_projection = _non_allocation_projection(result.spec(), drop_prices=drop_prices)
    baseline_projection = _non_allocation_projection(siblings[0].spec(), drop_prices=drop_prices)
    if allocation_projection != baseline_projection:
        # 列出字段名，才能从检查结果进一步诊断原因。投影是嵌套结构，因此要先展开叶节点，再仅报告实际不一致的路径。
        divergent = sorted(
            path
            for path in set(_leaves(allocation_projection)) | set(_leaves(baseline_projection))
            if _leaves(allocation_projection).get(path) != _leaves(baseline_projection).get(path)
        )
        raise RuntimeError(
            f"allocation {result.hash} changed a non-allocation strategy field against "
            f"baseline {siblings[0].hash}: "
            + "; ".join(
                f"{path}: baseline={_leaves(baseline_projection).get(path)!r} "
                f"allocation={_leaves(allocation_projection).get(path)!r}"
                for path in divergent
            )
        )

if not include_preview:
    if allocation_population is None:
        raise RuntimeError("the canonical allocation population was not frozen before execution")
    allocation_population.require_complete()
    print(f"Official allocation population: {allocation_population.hash}")
else:
    print("Preview allocation results remain outside official populations and candidate sets.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 每个标签的验证期 Sharpe 都会对不可变的等权候选集排序。
# - 每个晋级配置都会保留其最佳基线检查点和信号映射。
# - 预览缩减会调用同一回测引擎，但不会加入正式总体。
# - 每个配置占一个名额，而非每个结果占一个名额，因此检查点更多的模型族不会挤掉检查点较少的模型族；否则比较的
#   就是检查点记录习惯。
# - 预期总体会在任何成员运行前写入，因此失败配置会留下缺口，而非缩小网格。
# - 每个配置结果都会逐字段与其基线同伴比较。若同时改变配置器和其他内容，生成的仍是另一策略的有效回测，本
#   notebook 的输出也不会显示异常。
#
# 本阶段无法判断表现较好的配置器在样本外是否也更好。此处所有结果都基于验证数据计算，也就是上方排名使用的同一
# 数据；因此，小幅领先的配置器部分可能只是更贴合该时期的协方差结构。稍后链路中的留出集会对此作出一次性判断。
