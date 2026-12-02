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
# <a id="sp-500-options---strategy-analysis"></a>
#
# # 标普 500 期权——策略分析
#
# 本 notebook 将标普 500 期权 HTM 跨式组合策略的案例研究回测注册表，转换为逐案例策略评估。采用哪个配置会在 §1 中从注册表解析并打印，而非在此处写死：它是运行的属性，每次重建扫描都会变化；正文中的配置名称只有在下次重建前才会与注册表一致。固定不变的是选择约定——先应用流动性股票池限制，再按验证期排序，且不查看留出期。
# 所有 `ret_to_expiry` 回测都通过 HTM daily-MTM 批次引擎（`_run_htm_daily_mtm`）执行：每个周五周的最后一个可用交易时段入场；标的 delta 超过阈值时进行对冲；到期时按内在价值结算；计入每条腿的全部成本（入场侧期权价差、对冲实际发生的每个交易时段的标的对冲价差，以及仅在合约报价链早于到期日结束时发生的期权平仓交易）。每项指标都报告区块自助法 95% 置信区间；报告配对留出期比较前必须使用 `backtest_paired_metrics`。
# 跨案例研究比较留在第 20 章进行。
#
# **学习目标**
#
# - 在 HTM 成本核算中计入每条腿的完整摩擦成本，并解读信号在统计上无法与零区分（Sharpe 和 IC 的置信区间均跨过零）的期权策略的含不确定性回测指标。
# - 呈现留出期衰减的解读时避免使用冠军、胜者或定论等措辞，并比较同一窗口中的留出期表现与等权基线。
#
# **书中参考**：第 20 章 §20.1——sp500_options 案例为跨案例研究综合中的“成本模型有效性”主题提供锚点。
#
# **前置条件**：案例研究流程已运行至 [`17_holdout_backtest`](17_holdout_backtest.ipynb)，该 notebook 会登记本 notebook 最终分析的留出期结果。
#
# **范围**：不训练模型，也不重新回测。本 notebook 会写入并读取两张派生表——`backtest_paired_metrics` 和 `cohort_metrics`——因为案例研究必须能够生成其自身 notebook 所报告的全部内容，而此前只有第 20 章综合分析会写入它们。两张表都根据本 notebook 指定总体中的已登记回测计算，并以替换方式更新，而非追加；这样选中的配置变化后，不会留下看似仍为当前结果的前代行。

# %%
"""标普 500 期权——策略分析。"""

# ruff: noqa: E402, I001

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，使其捆绑的运行时优先解析符号。此处仅为触发该副作用而导入，ruff 无法识别这一点——若无 noqa，清理未使用导入时就会将其删除，导致 notebook 加载 cudart 时失败。
import torch  # noqa: F401
import yaml


from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)

# %% [markdown]
# 加载本 notebook 使用的注册表读取器和报告辅助工具。

# %%
from case_studies.research import CandidateSet, OfficialPopulation, Study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.cohort_reporting import cohort_metric_attribution, reportable_pbo
from case_studies.utils.paired_metrics import populate_paired_metrics, rung_for
from case_studies.utils.uncertainty import (
    ENTIRE_REGISTRY,
    annualize_per_period_sharpe_fields,
    cohort_member_digest,
)
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    load_factor_data,
    plot_attribution_waterfall,
    run_factor_regression,
)
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    compute_operating_profile,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    gate_passes,
    plot_equity_drawdown,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
CASE_STUDY = "sp500_options"
# `12_backtest` 发布的不可变搜索网格；下方 DSR 会对其中的成员数进行偏差校正。
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
# `13_portfolio_management` 发布的候选项；所选配置必须属于其中之一。
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"
PRIMARY_LABEL = "ret_to_expiry"  # 已登记的 HTM 策略标签（附录 A）
PERIODS_PER_YEAR = 252
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
_selection_study = Study.open(CASE_STUDY)
print(explorer)

# %% [markdown]
# 在整个 notebook 中统一格式化点估计和置信区间。


# %%
def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


# %% [markdown]
# 在保留缺失值的同时格式化标量指标。


# %%
def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## §1 从模型分析阶段交接
#
# 策略阶段沿用 HTM 卖出跨式组合流程：每周在 `ret_to_expiry` 的 top-k 横截面上入场，通过标的逐日 delta 对冲，持有至到期，并计入每条期权腿的完整成本（入场侧期权价差、每日标的对冲价差；只有合约报价链早于到期日结束时才交易期权平仓腿）。承载该策略的模型家族、配置和配置器会从注册表中解析并与其身份标识一同打印，而非在此处写死。液态股票池固定项（`UNIVERSE_RESTRICTIONS`）会将 Sharpe 更高的全股票池行排除在排名第一的选择之外，因此实际部署的配置仍使用流动性子集，并可与其留出期重放结果归入同一候选池。所选配置在唯一一次留出期评估前确定。上游预测 IC 和下游策略 Sharpe 在统计上都与零相容——该策略不存在 IC 与 Sharpe 的背离；两个指标都表明，在验证窗口的 `ret_to_expiry` 上尚未解析出任何优势。`LABEL_RESTRICTIONS` 会将四个诊断性 `fwd_ret_*` 变体排除在排名第一的选择之外（并且在 2026-05-17 的扫描清理中，这些行已从注册表中完全删除）；此处已登记的排名第一结果唯一锚定在 HTM 成本核算下的 `ret_to_expiry` 标签。

# %%
# 排名第一项是已登记的 ret_to_expiry HTM 策略。通过注册表动态解析，并应用 LABEL_RESTRICTIONS，从跨阶段排名第一项查找中排除残留的诊断变体行（fwd_ret_5d/_10d/_dh_*）；这些行在按名义本金基点计费时会夸大 Sharpe，且不能作为已登记 HTM 策略的依据。验证与留出配对共享 training_hash；本 notebook 从这些行读取结果，而不重新计算。
# 候选集合在排名前就会解析并传入排名过程，而不是事后检查获胜者。对于 conformal 分支，两种检查并不等价：共同支持集的重排会将每个序列限制到所有序列共同覆盖的时间戳，因此即使某行不可能获胜，也能决定交集范围，并进而影响哪个入围候选获胜。对获胜者进行成员检查可能会通过，但答案早已被一条原本不符合资格的行改变。
_candidate_hashes = frozenset(CandidateSet.one(_selection_study, name=STRATEGY_CANDIDATES).members)
# 使用 `resolve_solvent_carrier`，而非普通的沿袭解析器：它执行相同的选择，并额外拒绝权益已归零的所选配置，因为其 Sharpe 是基于已不存在的余额进行算术计算所得。
_lineage = resolve_solvent_carrier(CASE_STUDY, admitted=_candidate_hashes)
TOP_HASH = _lineage["val_backtest_hash"]
TOP_PHASH = _lineage["val_prediction_hash"]
HO_HASH = _lineage["holdout_backtest_hash"]
HO_PHASH = _lineage["holdout_prediction_hash"]
RANK1_FAMILY = _lineage["family"]
RANK1_CONFIG = _lineage["config_name"]
assert _lineage["label"] == PRIMARY_LABEL, (
    f"Canonical rank-1 label {_lineage['label']!r} != PRIMARY_LABEL "
    f"{PRIMARY_LABEL!r} - LABEL_RESTRICTIONS misconfigured?"
)
assert HO_HASH is not None, (
    "No holdout backtest for the canonical val rank-1. Run "
    "16_holdout_predictions and 17_holdout_backtest, which refit the selected configuration over the "
    "holdout interval and register the result under a training identity of its own. Do not "
    "reach for 20_strategy_synthesis/holdout.py::generate_holdout: it registers its "
    "predictions under the VALIDATION training identity, so what it produces is a "
    "validation-fitted model scored on the holdout window, which is the one thing the "
    "holdout exists to rule out."
)
# 该字段在排名前就已应用，因此此检查不会因范围之外的行而失败。保留它的原因是成本低，而且这是读者需要的断言：下方发布的所选配置是 `13_portfolio_management` 冻结的候选之一，而不是注册表中碰巧排名第一的配置。
if TOP_HASH not in _candidate_hashes:
    raise RuntimeError(
        f"Canonical rank-1 {TOP_HASH} is not a member of {STRATEGY_CANDIDATES} "
        f"({len(_candidate_hashes)} nominees), so the selected configuration was ranked from outside the "
        "set this case study nominated"
    )

# 候选回测背后的预测集会在此解析一次，并供下方所有队列或领先者查询使用。这两个查询都针对本案例声明的搜索，但注册表中的内容多于该搜索：还包括已退役代际、第 18 章成本级联保留的全股票池行，以及本 notebook 不报告的其他标签。只按股票池限制仍会纳入这三类记录，导致队列中的领先者和偏差校正结果不同于此处要报告的搜索。
_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _CANDIDATE_PREDICTIONS = tuple(
        sorted(
            row[0]
            for row in _con.execute(
                "SELECT DISTINCT prediction_hash FROM backtest_runs WHERE backtest_hash IN "
                f"({','.join('?' * len(_candidate_hashes))})",
                sorted(_candidate_hashes),
            )
        )
    )
if not _CANDIDATE_PREDICTIONS:
    raise RuntimeError(
        f"{STRATEGY_CANDIDATES} names {len(_candidate_hashes)} backtests and none of them is "
        "in backtest_runs, so the nominated search cannot be resolved to a prediction "
        "population"
    )
print(
    f"Nominated search: {len(_candidate_hashes)} backtests over {len(_CANDIDATE_PREDICTIONS)} prediction sets"
)

# %% [markdown]
# <a id="the-paired-rows-this-notebook-reads-built-here-rather-than-assumed"></a>
#
# ### 本 notebook 读取的配对行：在此构建，而非假定已存在
#
# §6 会读取两类以留出回测为键的 `backtest_paired_metrics`。只加载 `20_strategy_synthesis/01_aggregate_synthesis.py` 写出的行是不够的：若注册表已重置，或配置发生变化，这些行就会缺失，或对应于已不存在的留出哈希；此时 notebook 会停止，并提示读者到其他位置为案例补充数据。案例研究自身的流程必须能够生成其各个 notebook 所报告的全部内容。
#
# `populate_paired_metrics` 与第 20 章调用的是同一生产函数，并传入本 notebook 作出的同一选择：沿袭解析器给出的配置，以及本案例研究固定采用的层级。此处固定层级很重要——第 1 层（mid-to-mid 基点）和第 2 层（全股票池 HTM）都带有 `universe_filter="full"`；若仅按股票池排序，二者都可能替代本案例实际部署的流动性配置。
#
# `replace_all` 会使本次调用生成快照。登记操作以 `(challenger_hash,
# benchmark_hash)` 为键执行 upsert，因此它可以添加本配置的行，却无法删除被替换配置的行；那些行指向的已不是当前留出哈希，却会留在表中，看起来仍然有效。本案例研究仅使用一个标签和一个层级，因此本次调用写出的就是此处应有的全部内容；只有满足这一条件，才能安全地清理旧行并替换。

# %%
# `cohort_metrics` 是另一张表中的同类信息：本 notebook 会读取跨家族基线队列及其经偏差校正的 Sharpe，而此前只有第 20 章写入这两项。`compute_and_register` 是对应的生成函数，会刷新整张表而非只更新一行，因此也会移除由注册表已不再持有的回测所领衔的队列。股票池限制也会随之应用——全股票池行保留给第 18 章成本级联使用，不得纳入用于校正所选配置的队列。
_cohort_counts = compute_and_register(
    CASE_STUDY,
    universe_filter=rung_for(CASE_STUDY)["universe_filter"],
    prediction_hashes=_CANDIDATE_PREDICTIONS,
    verbose=False,
)
print(
    f"cohort_metrics: {sum(v for k, v in _cohort_counts.items() if k not in ('errors', 'dangling_pruned'))} "
    f"rows across {sorted(k for k in _cohort_counts if k not in ('errors', 'dangling_pruned'))}"
    f", {_cohort_counts['dangling_pruned']} dangling pruned, {_cohort_counts['errors']} errors"
)

# %%
_paired_rows = populate_paired_metrics(
    CASE_STUDY,
    explorer,
    label_restriction=frozenset({PRIMARY_LABEL}),
    rung=rung_for(CASE_STUDY),
    carrier=_lineage,
# 上方队列调用限定在 `_CANDIDATE_PREDICTIONS` 内，而此处的范围并非如此：配对项从所有已登记预测集中选取。这种范围差异在需要明确范围前就已存在；缩小它会改变已发布数值，因此这是独立于此处内容的另一项决策。
    prediction_hashes=ENTIRE_REGISTRY,
    periods_per_year=PERIODS_PER_YEAR,
    replace_all=True,
    verbose=False,
)
_written = [row for row in _paired_rows if "skip" not in row]
print(f"backtest_paired_metrics: {len(_written)} pairs written, {len(_paired_rows)} attempted")
for _row in _paired_rows:
    if "skip" in _row:
        print(f"  skipped {_row.get('benchmark_kind', '?')}: {_row['skip']}")

# %% [markdown]
# 直接从注册表解析所选配置的预测指标和已登记策略规格。

# %%
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()
# 从排名第一的回测规格中解析 `universe_filter` 和配置器。
# `universe_filter` 编码了 O'Donovan & Yu 2024 提出的成本缓解级联层级："full" = 第 2 层（完整期权面板），"liquid" = 第 3 层（流动性子集）。
# 若筛选字段缺失或为空，表示排名第一项在完整期权面板上运行、没有应用流动性子集筛选，即第 2 层；因此此处将其规范为 "full"。第 20 章的消费者只接受 {"full","liquid"}，切勿输出它们会悄悄跳过的空值或哨兵值。
    _spec_row = _con.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (TOP_HASH,),
    ).fetchone()
    if _spec_row is None or _spec_row[0] is None:
        raise RuntimeError(
            f"spec_json missing in backtest_runs for rank-1 {TOP_HASH}; "
            "cannot resolve allocator / universe_filter."
        )
    _spec = json.loads(_spec_row[0])
    UNIVERSE_FILTER = _spec.get("strategy", {}).get("signal", {}).get("universe_filter") or "full"
    CASCADE_RUNG = {"full": 2, "liquid": 3}[UNIVERSE_FILTER]
    ALLOCATOR_METHOD = _spec.get("strategy", {}).get("allocation", {}).get("method")
# 与相邻配置器遵循同一原则：直接读取，而非重复声明。入场方案是所选配置本身的一部分，而下方曾有三个调用点将其写成字面量，并且仅与当时选中的配置核对过。
    SIGNAL_METHOD = _spec.get("strategy", {}).get("signal", {}).get("method")
    TOP_K = _spec.get("strategy", {}).get("signal", {}).get("top_k")
    if not SIGNAL_METHOD or TOP_K is None:
        raise RuntimeError(
            "rank-1 spec declares no strategy.signal method or top_k; "
            "the selected configuration's entry scheme cannot be reported"
        )

# %% [markdown]
# 分别查询跨家族选择队列和范围更窄的家族队列，确保 DSR 和 PBO 的归属正确。

# %%
_cohort_select = (
    "SELECT k_variants, dsr_raw, dsr_raw_pvalue, dsr_mp, dsr_mp_pvalue, "
    "dsr_er, dsr_er_pvalue, expected_max_sharpe_raw, "
    "expected_max_sharpe_mp, expected_max_sharpe_er, min_trl_periods_raw, "
    "min_trl_periods_mp, min_trl_periods_er, cm.pbo, cm.leader_hash, "
    "cm.pbo_n_combinations, cm.pbo_n_folds, t.config_name, cm.member_digest "
    "FROM cohort_metrics cm "
    "JOIN backtest_runs b ON b.backtest_hash = cm.leader_hash "
    "JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash "
    "JOIN training_runs t ON t.training_hash = p.training_hash "
)
with sqlite3.connect(str(_db)) as _con:
    _search_row = _con.execute(
        _cohort_select + "WHERE cm.cohort_type='stagelabel' AND cm.stage=? AND cm.label=? "
        "AND cm.family IS NULL",
        (_lineage["val_stage"], PRIMARY_LABEL),
    ).fetchone()
    _family_row = _con.execute(
        _cohort_select
        + "WHERE cm.cohort_type='family' AND cm.stage=? AND cm.label=? AND cm.family=?",
        (_lineage["val_stage"], PRIMARY_LABEL, RANK1_FAMILY),
    ).fetchone()

# %% [markdown]
# 将队列的一行标准化为下方报告单元格使用的命名字段。


# %%
def _cohort_payload(row: tuple | None) -> dict | None:
    return (
        {
            "k_variants": row[0],
            "dsr_raw": row[1],
            "dsr_raw_pvalue": row[2],
            "dsr_mp": row[3],
            "dsr_mp_pvalue": row[4],
            "dsr_er": row[5],
            "dsr_er_pvalue": row[6],
            "expected_max_sharpe_raw": row[7],
            "expected_max_sharpe_mp": row[8],
            "expected_max_sharpe_er": row[9],
            "min_trl_periods_raw": row[10],
            "min_trl_periods_mp": row[11],
            "min_trl_periods_er": row[12],
            "pbo": row[13],
            "leader_hash": row[14],
            "pbo_n_combinations": row[15],
            "pbo_n_folds": row[16],
            "leader_config_name": row[17],
            "member_digest": row[18],
        }
        if row is not None
        else None
    )


# %% [markdown]
# 展示全搜索范围的不确定性前，先强制核对队列归属是否完全匹配。

# %%
SEARCH_COHORT = _cohort_payload(_search_row)
FAMILY_COHORT = _cohort_payload(_family_row)
if SEARCH_COHORT is None:
    raise RuntimeError("Missing cross-family baseline cohort metrics")
SEARCH_ATTRIBUTION = cohort_metric_attribution(SEARCH_COHORT, TOP_HASH)
    # 队列按所选配置自身的阶段读取，因此要命名的领先者也必须是该阶段的领先者。此处曾在按 `_lineage["val_stage"]` 读取队列时使用 `stage="signal"`，这只有在所选配置恰好是基线行时才一致。当前配置属于 allocation 阶段，因此比较双方来自不同阶段；检查报告的不匹配其实由其自身造成。队列范围必须与上方保持相同，理由也相同：若 `best` 只按阶段筛选，它会遍历注册表中的所有标签和股票池，返回的领先者可能不在队列内；此时检查失败反映的是两个总体不同，而非真正的不一致。
_stage_leader = explorer.best(
    stage=_lineage["val_stage"],
    top_n=1,
    label=PRIMARY_LABEL,
    prediction_hashes=_CANDIDATE_PREDICTIONS,
).row(0, named=True)
if SEARCH_COHORT["leader_hash"] != _stage_leader["backtest_hash"]:
    raise RuntimeError(
        f"Cross-family DSR leader does not match the {_lineage['val_stage']} leader: "
        f"{SEARCH_COHORT['leader_hash']} != {_stage_leader['backtest_hash']}"
    )
# K 是 DSR 进行偏差校正时采用的搜索规模，因此必须等于实际选择时遍历的网格规模。此检查之前两个版本的 K 都取值错误：最初硬编码为 342——即重建前注册表的计数，当时 `12_backtest` 将完整股票池和流动性股票池合并扫描——描述的是已经不存在的搜索。随后改为用注册表中的 `explorer.best` 进行度量，这比过时常量更糟：若网格缺少一部分配置，登记的 K 和实际测得的计数会同时缩小，检查便会通过，而 DSR 会校正不足；这正是该检查要防止的情况。
#
# 网格依据声明计算，而非测量；使用的是所选配置所属阶段的网格。`13_portfolio_management` 发布的候选项涵盖选择所涉及的两个阶段——`12_backtest` 声明的基线网格，以及在其上构建的配置网格——而校正所选配置的 DSR，必须采用其所属阶段的结果。将声明集合限制到该阶段，才能使三项检查都描述同一个搜索：队列、其领先者，以及计算时所用的成员集合。
#
# 此处曾无条件读取 `sp500-options-baseline-validation-v1`：当所选配置是基线行时集合相同，否则就代表不同搜索。两个总体都不可变，且 `require_complete` 会拒绝成员缺失或不完整的情况，因此计数不会自行缩小，以迁就已有的 K 值。
with sqlite3.connect(str(_db)) as _con:
    _stage_of = dict(
        _con.execute(
            "SELECT backtest_hash, stage FROM backtest_runs WHERE backtest_hash IN "
            f"({','.join('?' * len(_candidate_hashes))})",
            sorted(_candidate_hashes),
        ).fetchall()
    )
_baseline_members = tuple(
    sorted(h for h in _candidate_hashes if _stage_of.get(h) == _lineage["val_stage"])
)
if not _baseline_members:
    raise RuntimeError(
        f"{STRATEGY_CANDIDATES} declares no member at the selected configuration's stage "
        f"{_lineage['val_stage']!r}, so there is no declared grid to deflate against"
    )
OfficialPopulation.one(_selection_study, name=BASELINE_POPULATION).require_complete()
# 仅有计数还不够。`cohort_metrics` 会记录 `member_digest`，即对实际参与校正的哈希计算、且不依赖顺序的摘要；读者可据此确认已存储 DSR 确实属于即将报告所用的队列。若队列用已退役或无关回测替换了声明成员，K 值仍相同，但摘要会不同；只有摘要能发现这一点。
_declared_digest = cohort_member_digest(_baseline_members)
if SEARCH_COHORT["member_digest"] is None:
    raise RuntimeError(
        "Cross-family DSR row predates member_digest, so the cohort it was computed over "
        f"cannot be established; recompute the cohort metrics for {STRATEGY_CANDIDATES}"
    )
if SEARCH_COHORT["member_digest"] != _declared_digest:
    raise RuntimeError(
        f"Cross-family DSR was computed over a cohort of {SEARCH_COHORT['k_variants']} "
        f"whose members are not the {len(_baseline_members)} that {STRATEGY_CANDIDATES} "
        f"declares at the {_lineage['val_stage']!r} stage "
        f"(digest {SEARCH_COHORT['member_digest']} != {_declared_digest}); the DSR must "
        "deflate for the complete grid the selection ranged over"
    )
PBO_REPORT = (
    reportable_pbo(FAMILY_COHORT["pbo"], FAMILY_COHORT["pbo_n_combinations"])
    if FAMILY_COHORT
    else {"value": None, "status": "unavailable", "n_combinations": None}
)
if FAMILY_COHORT and FAMILY_COHORT["leader_hash"] != SEARCH_COHORT["leader_hash"]:
    raise RuntimeError("Linear-family PBO and cross-family DSR name different leaders")

ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={PRIMARY_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, val_backtest_hash={TOP_HASH}")
print(f"        holdout_backtest_hash={HO_HASH} (pred {HO_PHASH})")
print(
    f"        {_lineage['val_stage']} DSR leader={SEARCH_COHORT['leader_hash']} "
    f"(applies_to_carrier={SEARCH_ATTRIBUTION['applies_to_carrier']})"
)
print()
print("Daily-pooled IC (validation, prediction-side):")
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# 排名第一预测集的按日汇总 IC 基本为零，HAC 区间跨过零。p 值和正值日期占比同样没有提供秩相关证据。第 3 节报告的策略 Sharpe 在同一预测集上置信区间也跨过零，因此 IC 和 Sharpe 的图景一致。可以直接总结为：在完整 HTM 成本核算下，流程尚未在 `ret_to_expiry` 上识别出优势。
#
# **停止条件**编码在 `setup.yaml` 中：
#
# 1. `vrp_compression`——VRP 年化后低于 2% 且持续超过 6 个月。本 notebook 不评估此项（需要参数化 VRP 序列，不能只读取回测注册表）。
# 2. `gamma_loss_dominance`——滚动两年的 gamma 损益低于滚动两年的 VRP 收取额。由于同样的原因，本 notebook 不评估此项。
# 3. `cost_erosion`——期权往返价差消耗超过 50% 的总 VRP 优势。HTM 构造已消除了退出腿价差（按内在价值结算），因此相较于基点成本变体，该停止条件的约束作用明显减弱；但入场腿价差仍是主要摩擦。策略规格区块会报告当前入场和对冲成本总额；`15_costs` 扫描会量化结果随入场所付报价价差比例变化的斜率。
#
# 此外，策略分析 notebook 会在 §9 评估两个通用门槛：
# (i) 验证 Sharpe 置信区间下界 ≥ 0；
# (ii) 留出期策略与等权基线的配对置信区间，在负向一侧不排除零。
# 两项均报告为通过／部分通过／未通过，不使用裁决性标签。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage"></a>
#
# ## §2 搜索背景、家族比较与沿袭
#
# `ret_to_expiry` 的等权基线扫描在 HTM 核算下覆盖四个模型家族。排名第一的沿袭在训练哈希层面锚定了一条多阶段路径（信号 → 配置 → 可选风险覆盖）。§5 说明了标准基点成本网格为何不适用于期权权利金收益，并指向 `15_costs` 总体；该总体改为按报价半价差的比例执行成本扫描。

# %%
ctx = explorer.search_context("signal")
search_table = pl.DataFrame(
    [
        {"metric": "Total signal backtests (all labels)", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe (all labels)", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe across all labels", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe label", "value": ctx["champion_source"]},
    ]
)
print("Equal-weight baseline search context:")
print(search_table)

# %% [markdown]
# 上述基线搜索背景汇总了 `ret_to_expiry` 的跨家族分布；已登记策略采用 HTM 专用成本处理（按名义本金基点计费的框架不适用于期权权利金收益）。四个旧诊断标签（`fwd_ret_5d`、`fwd_ret_10d`、`fwd_ret_dh_5d`、`fwd_ret_dh_10d`）于 2026-05-17 从扫描中移除——它们经过向量化回测路径，该路径将 5d/10d 前瞻收益当作每日收益处理，从而将 Sharpe 夸大到不可信的水平。

# %%
# 按模型家族汇总基线 Sharpe，仅限 ret_to_expiry——已登记排名第一 HTM 策略对应的唯一标签。
with sqlite3.connect(str(_db)) as _con:
    _famdf = pl.DataFrame(
        _con.execute(
            """
            SELECT
                t.family,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND t.label = 'ret_to_expiry'
              AND bm.sharpe IS NOT NULL
            """
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

# %% [markdown]
# 按模型家族汇总完整基线分布。

# %%
family_summary = (
    _famdf.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_q25=pl.col("sharpe").quantile(0.25),
        sharpe_q75=pl.col("sharpe").quantile(0.75),
        sharpe_max=pl.col("sharpe").max(),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
    )
    .sort("sharpe_median", descending=True)
)
print("Family-level baseline Sharpe summary (ret_to_expiry only):")
print(family_summary)

# %%
fig, ax = plt.subplots(figsize=(9, 4), layout="tight")
fams = family_summary["family"].to_list()
y = np.arange(len(fams))
medians = family_summary["sharpe_median"].to_numpy()
q25 = family_summary["sharpe_q25"].to_numpy()
q75 = family_summary["sharpe_q75"].to_numpy()
maxima = family_summary["sharpe_max"].to_numpy()

ax.errorbar(
    medians,
    y,
    xerr=[medians - q25, q75 - medians],
    fmt="o",
    color="#1565C0",
    ecolor="#5B9BD5",
    elinewidth=2.0,
    capsize=4,
    label="median ±IQR",
)
ax.scatter(maxima, y, marker="x", color="#C62828", s=60, label="max", zorder=5)
ax.axvline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(fams)
ax.set_xlabel("Validation Sharpe")
ax.set_title("Family-level Baseline (equal-weight) Sharpe (ret_to_expiry) - IQR + max")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
show_with_alt(
    fig,
    "Horizontal forest plot with one row per model family. Each row draws the family's median "
    "validation backtest Sharpe as a filled circle, a horizontal bar spanning its interquartile "
    "range, and a red cross at its single best configuration. A dashed vertical line marks zero. "
    "The plot is built to show two things at once: how wide each family's spread of "
    "configurations is, and how far its best run sits above its own median.",
)

# %% [markdown]
# 在 `ret_to_expiry` 上，三个模型家族的基线结果中 Sharpe 为正的行数为零。在线性模型完整基线结果中，有两行接近零但非负。全股票池的领先者仅作为比较证据；已登记配置是流动性股票池的排名第一项。二者都未能识别出统计上可靠的优势。

# %%
# 已登记 HTM 排名第一配置的沿袭阶段。
print(f"Lineage stages registered against prediction {TOP_PHASH} (HTM rank-1):")
with sqlite3.connect(str(_db)) as _con:
    rows = _con.execute(
        """
        SELECT b.stage, COUNT(*) AS n
        FROM backtest_runs b
        WHERE b.prediction_hash = ?
        GROUP BY b.stage
        """,
        (TOP_PHASH,),
    ).fetchall()
    for stage, n in rows:
        print(f"  {stage}: {n} runs")

print()
print(
    "All ret_to_expiry backtests route through the HTM daily-MTM cohort "
    "engine (`_run_htm_daily_mtm`). The equal-weight baseline selects the top-K "
    "cross-section (eq_w_topk); the allocation stage overlays a within-"
    "cross-section weighting on the HTM cohort accounting; the risk_overlay "
    "stage layers position-level controls on top of the allocator weights. "
    "The cost sweep lives in `15_costs`, in fractions of the quoted "
    "half-spread (the standard bps cost-grid is the wrong unit for option "
    "premium returns)."
)

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## §3 含不确定性的主要表现
#
# 固定配置的表现指标使用区块自助法 95% 置信区间。选择偏差校正项（DSR raw／MP／ER、k_variants、expected_max_sharpe、min_trl_periods）存放在 `cohort_metrics` 中，其定义遵循 `memory/UNCERTAINTY_ARCHITECTURE.md`；`backtest_metrics` 不再包含这些列。DSR 使用完整的跨家族基线队列，并标明全股票池的领先者。该领先者不同于固定的流动性配置，因此这些统计量不会作为配置级指标呈现。线性家族 PBO 单独展示并标记为不可用，因为只有两个 CSCV 组合。ER 是维护者推荐的默认值；记录 raw 和 MP 仅供参考。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": PRIMARY_LABEL,
    "stage": _lineage["val_stage"],
    "signal_method": SIGNAL_METHOD,
    "allocator": ALLOCATOR_METHOD,
    "top_k": TOP_K,
    "universe_filter": UNIVERSE_FILTER,
    "cascade_rung": CASCADE_RUNG,
    "rebalance_cadence": setup["decision"]["entry_cadence"],
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    "hedge_cadence": setup["decision"]["hedge_cadence"],
    "exit_rule": setup["decision"]["exit_time"],
    "cost_model": "HTM daily-MTM cohort: option entry spread + daily underlying hedge spread + commissions",
    "cumulative_entry_cost_premium_units": full["cumulative_entry_cost"],
    "cumulative_hedge_cost_premium_units": full["cumulative_hedge_cost"],
    "n_rebalance_dates": int(full["n_rebalance_dates"])
    if full["n_rebalance_dates"] is not None
    else None,
    "avg_cohorts_open": full["avg_cohorts_open"],
    "validation_window_periods": int(full["n_periods"]),
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
    # 阶段取自所选配置自身的沿袭。只有当跨阶段排名第一项恰好是信号阶段行时，称其为“等权基线”才正确；当前所选配置属于配置阶段。若读者被告知它是基线行，就会误解该区块中所有数值的来源。
print(
    f"Pinned-configuration specification ({_lineage['val_stage']} stage, "
    f"{ALLOCATOR_METHOD or 'equal-weight'} allocation, validation window):"
)
for k, v in spec_block.items():
    print(f"  {k}: {v}")


# %% [markdown]
# 以统一格式展示主要指标表中的一行不确定性度量。


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# %% [markdown]
# 先汇总所选配置的自助法区间，再加入选择偏差校正诊断。

# %%
sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])
metric_specs = [
    ("Sharpe", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi", sharpe_status),
    ("Sortino", "sortino", "sortino_ci95_lo", "sortino_ci95_hi", sortino_status),
    ("Annualized return", "cagr", "ann_return_ci95_lo", "ann_return_ci95_hi", ann_status),
    ("Max drawdown", "max_drawdown", "max_dd_ci95_lo", "max_dd_ci95_hi", mdd_status),
    ("Calmar", "calmar", "calmar_ci95_lo", "calmar_ci95_hi", calmar_status),
]
performance_rows = [
    _row(label, _fmt(full[point]), _fmt(full[lo]), _fmt(full[hi]), status)
    for label, point, lo, hi, status in metric_specs
]
performance_rows.append(_row("PSR p-value (H0: SR≤0)", _fmt(full["psr_pvalue"]), "-", "-", "n/a"))

# %% [markdown]
# 每个 DSR 变体都要对应到实际使用的跨家族候选组，并将样本不足的家族 PBO 单独列出。注册表按日存储折减 Sharpe，表中将其年化，以便与上方的 Sharpe 行直接比较。

# %%
deflation = annualize_per_period_sharpe_fields(SEARCH_COHORT, PERIODS_PER_YEAR)
dsr_rows = []
for suffix, label in [("raw", "DSR_raw"), ("er", "DSR_ER"), ("mp", "DSR_MP")]:
    pvalue = SEARCH_COHORT[f"dsr_{suffix}_pvalue"]
    status = f"{suffix}_p={pvalue:.3f}" if pvalue is not None else "cohort_unavailable"
    dsr_rows.append(
        _row(
            f"{label} ({_lineage['val_stage']} leader {SEARCH_COHORT['leader_hash']})",
            _fmt(deflation[f"dsr_{suffix}"]),
            "-",
            "-",
            status,
        )
    )

diagnostic_rows = [
    _row(
        "PBO (linear-family cohort)",
        _fmt(PBO_REPORT["value"]) if PBO_REPORT["value"] is not None else "insufficient",
        "-",
        "-",
        PBO_REPORT["status"],
    ),
    _row(
        "k_variants (cross-family search cohort)",
        str(int(SEARCH_COHORT["k_variants"])),
        "-",
        "-",
        "n/a",
    ),
]

# %% [markdown]
# 在一张紧凑表格中展示表现指标和选择诊断。

# %%
headline = pl.DataFrame(performance_rows + dsr_rows + diagnostic_rows)
print("Selected-configuration performance and exactly attributed search diagnostics:")
print(headline)

# %% [markdown]
# 跨家族 DSR 行中的 K 等于已登记基线数量，并标明完整网格基线中的领先者，而非固定的流动性配置。PBO 是单独报告的线性家族诊断。由于只有两个 CSCV 组合，notebook 会报告“组合数不足”，而不会将 0.50 作进一步解读。

# %%
# 准备排名第一项的指标集合和森林图参考基准。
ew_val = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="validation")
ew_ho = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="holdout")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
    ("Ann. return", full["cagr"], full["ann_return_ci95_lo"], full["ann_return_ci95_hi"]),
]

# %% [markdown]
# 将所选配置的区间与零线及验证期等权基线进行比较绘图。

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="tight")
y = np.arange(len(forest_metrics))
points = np.array([m[1] for m in forest_metrics])
los = np.array([m[2] for m in forest_metrics])
his = np.array([m[3] for m in forest_metrics])
ax.errorbar(
    points,
    y,
    xerr=[points - los, his - points],
    fmt="o",
    color="#1565C0",
    ecolor="#5B9BD5",
    elinewidth=2.0,
    capsize=4,
    markersize=7,
)
ax.axvline(0, color="#9E9E9E", linestyle="--", linewidth=0.8)
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
ax.set_xlabel("Value")
ax.set_title("Rank-1 (ret_to_expiry, HTM dispatch) Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
show_with_alt(
    fig,
    "Horizontal forest plot of four headline metrics for the rank-1 configuration, one row each: "
    "Sharpe, Sortino, Calmar and annualized return. Each row draws the point estimate as a circle "
    "with a bar spanning its 95 percent confidence interval. A dashed vertical line marks zero "
    "and a dotted green line marks the equal-weight benchmark's validation Sharpe. All four rows "
    "share one numeric axis labelled Value, so the benchmark line is comparable only to the "
    "Sharpe row.",
)

# %%
# 对比权益曲线与验证期等权基准。
strat_returns_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "daily_returns.parquet"
strat_df = (
    pl.read_parquet(strat_returns_path)
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("daily_return").alias("strategy"))
)

bench_val = (
    load_benchmark_returns(CASE_STUDY, PRIMARY_LABEL, period="validation")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("ew_return").alias("benchmark"))
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

cum_strat = np.cumprod(1 + aligned["strategy"].to_numpy()) - 1
cum_bench = np.cumprod(1 + aligned["benchmark"].to_numpy()) - 1
fig, ax = plt.subplots(figsize=(10, 4.2), layout="tight")
ax.plot(aligned["ts"], cum_strat, color="#1565C0", linewidth=1.2, label="Rank-1 strategy (HTM)")
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
ax.set_ylabel("Cumulative return")
ax.set_title("Validation-window cumulative return: rank-1 HTM vs EW universe")
ax.legend(loc="best", frameon=False)
show_with_alt(
    fig,
    "Line chart of cumulative return across the validation overlay window, with two series: the "
    "rank-1 hold-to-maturity strategy and the equal-weight universe. Both are compounded from "
    "per-period returns and start at zero, and a dashed horizontal line marks zero, so the "
    "vertical gap between the lines at any date is the strategy's cumulative excess over the "
    "benchmark.",
)

# %% [markdown]
# 验证 Sharpe 的置信区间跨过零，且两侧大约各延伸 1 个 Sharpe；验证窗口无法确定该策略是否具有方向性优势。Sortino、Calmar 和年化收益也都处于相同的 straddles_zero 状态；PSR 的结论一致。
# 无论点估计落在零的哪一侧，验证证据都与零效应相容。§6 的留出期与等权基线配对检验用于判断验证期／等权基线差距能否延续到样本外。选择核算基于上方准确的跨家族基线队列（DSR raw／MP／ER 和来自 `cohort_metrics` 的 K）；该队列的命名领先者不同于所选配置。线性家族 PBO 因无法充分识别而单独标记为不可用。两条接近零的非负基线结果不会改变尚未解析的选择偏差校正 DSR_ER 结论。

# %% [markdown]
# <a id="3a-label-scope-and-prior-diagnostic-exhibit"></a>
#
# ## §3a 标签范围及先前诊断展示
#
# 本案例的等权基线扫描目前仅使用一个标签——`ret_to_expiry`——并采用 HTM 成本核算（入场侧期权价差、每日标的对冲价差，以及仅在合约报价链早于到期日结束时发生的期权平仓交易）。
# 四个旧诊断标签（`fwd_ret_5d`、`fwd_ret_10d`、`fwd_ret_dh_5d`、`fwd_ret_dh_10d`）于 2026-05-17 从扫描中移除：它们经过向量化回测路径，该路径将 5d／10d 前瞻收益当作每日收益处理，从而将 Sharpe 夸大到不可信的水平。
# 结构性诊断仍可作为文字说明：与实际权利金比例相比，股票风格的“名义本金基点”成本核算会低估期权价差 1–2 个数量级，因此任何对期权权利金收益使用股票风格回测器的做法，都会产生异常的 CAGR／回撤数值。已登记策略因此对 `ret_to_expiry` 采用 HTM 成本核算；在该核算下，验证期横截面尚未解析出统计显著的优势。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 将验证期策略收益与验证期等权基线配对比较。尾部风险指标直接从注册表读取；折级拆分展示跨折离散程度，而这正是自助法置信区间宽度的来源。

# %%
strat_arr = aligned["strategy"].to_numpy()
bench_arr = aligned["benchmark"].to_numpy()
ts_arr = aligned["ts"].to_list()

pa = PortfolioAnalysis(
    returns=strat_arr,
    benchmark=bench_arr,
    dates=ts_arr,
    periods_per_year=PERIODS_PER_YEAR,
)

dd = pa.compute_drawdown_analysis()
print("Drawdown analysis (validation window):")
print(dd)

# %%
fig = plot_equity_drawdown(strat_returns_path)
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis. The upper, taller panel plots the strategy's "
    "cumulative return over the backtest window. The lower panel plots drawdown, the fractional "
    "decline from the running peak of that same curve, as a red line over a shaded area, with the "
    "deepest point annotated. The pairing lets the length and depth of each decline be read "
    "against the part of the equity curve that produced it.",
)

# %%
roll = pa.compute_rolling_metrics(windows=[126], metrics=["sharpe", "beta"])
if isinstance(roll, dict):
    print("Rolling-window keys:")
    print({k: type(v).__name__ for k, v in roll.items()})

tail_table = pl.DataFrame(
    [
        {"metric": "Volatility (ann.)", "value": f"{full['volatility']:.4f}"},
        {"metric": "VaR 95% (daily)", "value": f"{full['var_95']:.4f}"},
        {"metric": "CVaR 95% (daily)", "value": f"{full['cvar_95']:.4f}"},
        {"metric": "Tail ratio", "value": f"{full['tail_ratio']:.3f}"},
        {"metric": "Skewness", "value": f"{full['skewness']:.3f}"},
        {"metric": "Kurtosis", "value": f"{full['kurtosis']:.3f}"},
    ]
)
print()
print("Tail risk profile:")
print(tail_table)

# %%
fold_df = load_backtest_fold_metrics(CASE_STUDY, backtest_hash=TOP_HASH)
print(f"Per-fold breakdown ({fold_df.height} folds):")
print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))
print()
if fold_df.height > 1:
    print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
    print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")

# %% [markdown]
# 两折 Sharpe 均跨过零，且都落在第 3 节较宽的 Sharpe 自助法置信区间内。尾部风险较重：负偏度和高峰度反映了卖出跨式组合的不对称损益特征——长时间小幅赚取权利金，偶尔在已实现波动率超过隐含波动率时遭受巨额亏损。CVaR 和最大回撤都很严重，这是该策略的典型特征：即使进行对冲并采用 HTM 结算，单一不利的波动率状态也可能抹去累积权利金。

# %% [markdown]
# <a id="5-friction-budget"></a>
#
# ## §5 摩擦成本预算
#
# 标准的 `BacktestExplorer.cost_sensitivity()` 曲线按每条腿的基点计费，这适用于股票和期货，却不适用于期权：权利金为 4% 时，10% 的价差相当于名义本金的 40 个基点，在任一股票扫描的“正 Sharpe”区域内看似很低，却会严重损害实际损益。`15_costs` 改为按报价半价差的比例扫描成本，通过与其他回测相同的引擎执行，并以命名总体 `sp500-options-cost-sensitivity-validation-v1` 发布。该 notebook 在不同模型家族、股票池和价差比例上报告 Sharpe 曲面，每个点都带区块自助法 Sharpe 区间，因此此处不再重复绘制。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 用配对自助法完成留出期检验
#
# 留出期解读由两项配对检验支撑：(i) 留出期排名第一项与验证期排名第一项比较（“Sharpe 是否保持？”）；(ii) 留出期排名第一项与留出窗口等权基线比较（“策略是否在留出期胜过随机选择？”）。数值来自为此固定案例沿袭填充的 `backtest_paired_metrics` 行；绝不能通过 val_sharpe 减 holdout_sharpe 计算。

# %%
ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
val_full = full

print(f"Validation rank-1 hash: {TOP_HASH} (Sharpe {val_full['sharpe']:+.4f})")
print(f"Holdout rank-1 hash:    {HO_HASH} (Sharpe {ho_full['sharpe']:+.4f})")
print()
print(
    f"Holdout window: {setup['evaluation']['holdout_start']} → {setup['evaluation']['holdout_end']}"
)
print(f"Holdout n_periods: {int(ho_full['n_periods'])}")

# %%
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    raise RuntimeError(
        "Missing required val_rank1_self paired metrics for current holdout "
        f"{HO_HASH}; populate this case before executing notebook 16"
    )
vh = val_ho_pair.row(0, named=True)

# %% [markdown]
# 格式化一项验证期到留出期的配对指标；若有自助法区间和 p 值，也一并保留。


# %%
def _diff_row(
    label: str,
    v: float,
    h: float,
    diff: float | None,
    lo: float | None,
    hi: float | None,
    p: float | None,
) -> dict:
    return {
        "metric": label,
        "validation": _fmt(v, ".4f"),
        "holdout": _fmt(h, ".4f"),
        "diff (h−v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-",
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


# %% [markdown]
# 使用已存储的配对自助法结果行构造不重叠窗口比较，而非直接相减主要指标。

# %%
pair_specs = [
    ("Sharpe", "sharpe", "sharpe_diff", "sharpe_diff_ci95", "p_value"),
    ("Annualized return", "cagr", "ret_diff", "ret_diff_ci95", None),
    ("Max drawdown", "max_drawdown", "max_dd_diff", "max_dd_diff_ci95", None),
]
pair_rows = [
    _diff_row(
        label,
        val_full[metric],
        ho_full[metric],
        vh[diff],
        vh[f"{ci_prefix}_lo"],
        vh[f"{ci_prefix}_hi"],
        vh[pvalue] if pvalue else None,
    )
    for label, metric, diff, ci_prefix, pvalue in pair_specs
]
pair_rows.append(
    _diff_row(
        "Information ratio",
        None,
        None,
        vh["info_ratio"],
        vh["info_ratio_ci95_lo"],
        vh["info_ratio_ci95_hi"],
        None,
    )
)
val_ho_table = pl.DataFrame(pair_rows)

# %% [markdown]
# 展示配对衰减统计量，并说明不重叠窗口的自助法构造。

# %%
print("val → holdout paired-bootstrap decay (rank-1 self):")
print(val_ho_table)
print(
    "prob_challenger_wins: "
    + (f"{vh['prob_challenger_wins']:.3f}" if vh["prob_challenger_wins"] is not None else "-")
)
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
print(
    "Note: validation and holdout windows are disjoint. The paired-metrics "
    "producer therefore uses independent stationary block-bootstrap draws "
    "for the two windows rather than calendar alignment."
)

# %%
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    raise RuntimeError(
        "Missing required equal_weight_holdout_side_artifact paired metrics for "
        f"current holdout {HO_HASH}; populate this case before executing notebook 16"
    )
he = ho_vs_ew.row(0, named=True)

print("Holdout strategy vs holdout-window EW universe:")
print(f"  strategy Sharpe:  {ho_full['sharpe']:+.4f}")
print(f"  EW Sharpe:        {ew_ho['sharpe']:+.4f}")
print(
    "  diff Sharpe: "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'], '.4f')}"
)
print("  p_value:                " + (f"{he['p_value']:.4f}" if he["p_value"] is not None else "-"))
print(
    "  prob_challenger_wins:   "
    + (f"{he['prob_challenger_wins']:.3f}" if he["prob_challenger_wins"] is not None else "-")
)
print(
    f"  info_ratio (strategy vs EW): "
    f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
)
print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **解读。** 上方两张配对表是当前固定配置的权威留出期证据。仅凭点估计排序无法证明优势持续存在或优于基准；应由配对置信区间和 p 值判断任一差异是否得到确认。2021 年窗口只报告一次，不会再次用于模型或策略选择。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 结合基准的诊断
#
# 第 1 层通过 `PortfolioAnalysis`，以标普 500 期权等权总体为基准，报告通用的 alpha／beta／IR 概况。根据案例研究范围偏差表，股票类案例需包含第 2 层股票因子归因（FF5+MOM）；但将该模型用于期权时存在结构性问题：FF5+MOM 捕捉的是线性股票因子暴露，而期权权利金收益由 vega、gamma 和 theta 驱动，这些非线性收益形状与线性因子载荷正交。为保持完整性仍包含该回归，但解读时会指出模型不匹配。

# %%
metrics = pa.compute_summary_stats()
attr_df = pl.DataFrame(
    [
        {"metric": "alpha (annualized)", "value": _fmt(getattr(metrics, "alpha", None))},
        {"metric": "beta", "value": _fmt(getattr(metrics, "beta", None), ".3f")},
        {"metric": "information ratio", "value": _fmt(getattr(metrics, "information_ratio", None))},
        {"metric": "tracking error", "value": _fmt(getattr(metrics, "tracking_error", None))},
        {"metric": "up capture", "value": _fmt(getattr(metrics, "up_capture", None))},
        {"metric": "down capture", "value": _fmt(getattr(metrics, "down_capture", None))},
    ]
)
print("Layer 1: rank-1 vs validation EW universe (PortfolioAnalysis):")
print(attr_df)

# %%
# 安慰剂回归：仅相对于等权基准计算残差 α 和 HAC t 统计量。
import statsmodels.api as sm
from case_studies.utils.warning_policy import apply_notebook_warning_policy

apply_notebook_warning_policy()

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta_ew = ols.params[1]
beta_t = ols.tvalues[1]
print()
print("Placebo regression vs EW universe (HAC, maxlags=5):")
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta_ew:.3f}, β t-stat = {beta_t:.3f}")
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %%
# 第 2 层：使用 HAC 标准误进行 FF5+MOM 因子回归。
strategy_rets_pd = pd.Series(
    strat_arr,
    index=pd.to_datetime(aligned["ts"].to_list()),
    name="strategy",
)
_period_start = str(strategy_rets_pd.index.min().date())
_period_end = str(strategy_rets_pd.index.max().date())

_factors = load_factor_data(start=_period_start, end=_period_end)
_reg = run_factor_regression(
    strategy_rets_pd,
    _factors,
    model="ff5_mom",
    hac_lags=5,
    dollar_neutral=False,
)

print()
print("Layer 2: FF5+MOM factor attribution (HAC, daily):")
print(f"  n_obs:           {_reg['n_obs']}")
print(f"  R²:              {_reg['r_squared']:.3f}")
print(
    f"  α (annualized):  {_reg['alpha_annualized']:+.4f}  "
    f"(t={_reg['alpha_t_stat']:.2f}, p={_reg['alpha_p_value']:.3f})"
)
print(f"  Strategy Sharpe: {_reg['strategy_sharpe']:+.3f}")
print(f"  Residual Sharpe: {_reg['residual_sharpe']:+.3f}")
print()
print("Factor betas (HAC):")
for factor, beta in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={t:+.2f}){sig}")

# %%
# 对 alpha 和因子贝塔计算区块自助法置信区间。
_boot = compute_bootstrap_ci(
    strategy_rets_pd,
    _factors,
    model="ff5_mom",
    n_boot=500,
    block_size=20,
    dollar_neutral=False,
    seed=42,
)

if _boot.get("n_boot", 0) > 0:
    print(f"\nBootstrap CIs (n={_boot['n_boot']}, block=20 days):")
    print(
        f"  α (annualized): [{_boot['alpha_ann_lo']:+.4f}, {_boot['alpha_ann_hi']:+.4f}] (95% CI)"
    )
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %%
fig_attr = plot_attribution_waterfall(
    _reg, title="S&P 500 Options HTM: FF5+MOM Attribution (diagnostic)"
)
show_with_alt(
    fig_attr,
    "Bar chart with one bar per FF5 factor plus momentum and a final gray Residual bar, against a "
    "y axis labelled Sharpe Contribution, each bar annotated with its value and a dashed "
    "horizontal line marking the strategy's total Sharpe. The factor bars are each coefficient's "
    "absolute value as a share of the total, rescaled to the factor-explained part of Sharpe, so "
    "they show relative exposure and not an exact return decomposition.",
)

# %% [markdown]
# 第 1 层相对于等权基线的安慰剂回归：年化 α 和 HAC t 统计量可直接从上方打印结果读取。第 2 层 FF5+MOM 的 R² 按设计会较低——线性因子模型只能捕捉每日 delta 对冲后残留的股票 delta 暴露，而主要收益驱动因素（gamma、vega、theta）不在线性 FF5+MOM 的张成空间内。因此，α 点估计不能像股票组合那样解释为期权策略的“因子调整后优势”；它只是结构不完整的因子模型留下的残差。诊断信息主要体现在*贝塔*上：若 Mkt-RF 载荷显著，表示 delta 对冲不完整（每日再对冲时 0.10 的净 delta 区间仍会泄漏部分方向暴露）；若 MOM 载荷显著，则可能说明模型选中了期权市场表现滞后于股票动量的标的跨式组合（微观结构伪象）。
#
# 对此策略而言，合适的归因模型应采用波动率本身相关的因子（VIX、VVIX、期限结构斜率和方差风险溢价因子）。这种构造属于第 20 章的扩展（分散交易研究提供了相关方法）；按照策略分析惯例，本 notebook 只报告现有结果，不在文中临时合成新的因子模型。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略概览表
#
# 诊断库会直接根据磁盘上的制品生成排名第一沿袭的策略概览表。HTM 执行会写出 `daily_returns.parquet` 和 `weights.parquet`，但不会写出 `trades.parquet`；数据桥接层会尽可能重建交易级曲线，否则概览表中的“是否可重建”标记会体现在文字说明中。根据案例研究的范围偏差设置，sp500_options 使用 `template="full"`。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
trades_present = (backtest_dir / "trades.parquet").exists()
print(f"Validation backtest_dir: {backtest_dir}")
print(f"  trades.parquet present:   {trades_present}")
print(f"  daily_returns.parquet:    {(backtest_dir / 'daily_returns.parquet').exists()}")
print(f"  weights.parquet:          {(backtest_dir / 'weights.parquet').exists()}")
print()
print(
    "HTM daily-MTM dispatch does not emit per-trade fills; tear sheet trade "
    "surfaces are reconstructed by the bridge layer where it can do so. "
    "Reconstructed-availability flags propagate to the rendered tear sheet."
)

# %%
# 仅当 HTM 制品包含成交记录时，才生成完整策略概览表。
if trades_present:
    bench_series = bench_val.rename({"benchmark": "ew_return"})["ew_return"].to_numpy()
    meta = BacktestReportMetadata(
        title="S&P 500 Options - Rank-1 Lineage (HTM dispatch)",
        strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {PRIMARY_LABEL} (HTM, allocator={ALLOCATOR_METHOD})",
        universe="S&P 500 constituents - ATM straddles, final session of each Friday week",
        benchmark_name="EW universe (validation)",
        evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
        calendar=setup["evaluation"]["calendar"],
    )
    tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
    html = generate_tearsheet_from_run_artifacts(
        backtest_dir,
        template="full",
        benchmark=bench_series,
        benchmark_name="EW universe (validation)",
        calendar=setup["evaluation"]["calendar"],
        report_metadata=meta,
        output_path=str(tear_path),
    )
    print(f"Tear sheet written to: {tear_path}")
    print(f"HTML size: {len(html):,} bytes")
    tear_status = "rendered"
else:
    print(
        "Tear sheet skipped - HTM dispatch does not emit per-trade fills, and "
        "the bridge layer requires trades.parquet to reconstruct the tear "
        "sheet's trade surfaces. No trades are synthesized. Equivalent surfaces are covered by "
        "the rendered §3 forest plot, §4 drawdown panel, §6 paired holdout "
        "test, and §7 factor attribution."
    )
    tear_status = "skipped_no_trades"

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 第 20 章前的判断与交接
#
# 本节是明确交接给第 20 章的位置。下方数值仅针对 sp500_options；跨案例研究比较属于第 20 章的范围。

# %%
# 根据（仅信号阶段的）沿袭生成运营概况。
lineage = {
    "signal": {
        "sharpe": full["sharpe"],
        "cagr": full["cagr"],
        "max_drawdown": full["max_drawdown"],
        "volatility": full["volatility"],
        "total_return": full["total_return"],
        "backtest_hash": TOP_HASH,
        "signal_method": SIGNAL_METHOD,
        "top_k": TOP_K,
    }
}
op_profile = compute_operating_profile(lineage, setup)
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(setup["decision"]["entry_cadence"]))
    .otherwise(pl.col("value"))
    .alias("value")
)
print("Operating profile (sp500_options HTM, validation window):")
print(op_profile)
print()
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
print(f"Info ratio (vs EW val): {_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}")
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
# 停止条件门槛（通用定义见 §1）。
gate1_lo = val_full["sharpe_ci95_lo"]
gate1_status = gate1_validation_sharpe_geq_zero(gate1_lo)
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = f"Sharpe CI lower bound = {_fmt(gate1_lo, '.3f')} ({_gate1_phrase})"
gate2_ci_status = ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"])
gate2_status = gate2_holdout_diff_not_excludes_zero_negatively(gate2_ci_status, he["sharpe_diff"])
gate2_evidence = (
    f"Holdout strategy vs EW diff-Sharpe = "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])} "
    f"({gate2_ci_status})"
)

print("Kill-condition gates:")
print(f"  [{fmt_gate(gate1_status)}] Validation Sharpe CI lower bound ≥ 0:")
print(f"      {gate1_evidence}")
print(f"  [{fmt_gate(gate2_status)}] Holdout strategy CI does not exclude zero negatively:")
print(f"      {gate2_evidence}")

# %% [markdown]
# **本分析没有说明什么。** sp500_options 的留出窗口覆盖 2021 日历年，等权跨式组合股票池在该单一时期可能遇到了异常有利的市场状态。留出期太短且受单一市场状态影响过大，无法支持长期行为结论；验证期到留出期的差异置信区间较宽，更多反映小样本市场状态，而非长期不确定性。选择核算保存在 `cohort_metrics` 中，具体遵循 `memory/UNCERTAINTY_ARCHITECTURE.md`：从准确的跨家族队列（等权基线、ret_to_expiry）查询 DSR raw／MP／ER、PBO、k_variants、expected_max_sharpe 和 min_trl_periods，并在第 3 节以该队列自身领先者的身份报告。线性家族 PBO 单独抑制，因为只有两个 CSCV 组合。两条接近零的非负行仍与尚未解析的队列级 DSR_ER 结论相容。
# 第 2 层因子归因使用 FF5+MOM；对于做空波动率策略，该模型在结构上并不完整——gamma、vega 和 theta 敞口不在这些因子的线性张成空间内。此类策略更适合采用波动率本身相关的归因模型（VIX／VVIX／期限结构／VRP），该模型属于第 20 章扩展。仅读取注册表无法评估 `setup.yaml` 中定义的停止条件（vrp_compression / gamma_loss_dominance / cost_erosion）；本 notebook 以通用置信区间门槛替代这些条件。

# %% [markdown]
# **指向第 20 章的后续内容。** 本案例研究会向第 20 章 nb04 的成本存活比较提供股票期权 HTM 数据点；案例记录冻结后，§6 的留出期策略与等权基线比较将进入第 20 章 nb05 的衰减分类表。

# %% [markdown]
# 编码已接受的配置身份和运行规格。

# %%
rank1_assessment = {
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": PRIMARY_LABEL,
    "stage": _lineage["val_stage"],
    "prediction_hash": TOP_PHASH,
    "validation_backtest_hash": TOP_HASH,
    "holdout_backtest_hash": HO_HASH,
    "signal_method": SIGNAL_METHOD,
    "allocator": ALLOCATOR_METHOD,
    "top_k": TOP_K,
    "universe_filter": UNIVERSE_FILTER,
    "cascade_rung": CASCADE_RUNG,
    "rebalance_cadence": setup["decision"]["entry_cadence"],
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    "hedge_cadence": setup["decision"]["hedge_cadence"],
    "exit_rule": setup["decision"]["exit_time"],
}

# %% [markdown]
# 保留所选配置带不确定性度量的主要指标。

# %%
headline_assessment = {
    "sharpe": {
        "point": val_full["sharpe"],
        "ci95_lo": val_full["sharpe_ci95_lo"],
        "ci95_hi": val_full["sharpe_ci95_hi"],
        "ci_status": sharpe_status,
    },
    "sortino": {
        "point": val_full["sortino"],
        "ci95_lo": val_full["sortino_ci95_lo"],
        "ci95_hi": val_full["sortino_ci95_hi"],
        "ci_status": sortino_status,
    },
    "ann_return": {
        "point": val_full["cagr"],
        "ci95_lo": val_full["ann_return_ci95_lo"],
        "ci95_hi": val_full["ann_return_ci95_hi"],
        "ci_status": ann_status,
    },
    "max_drawdown": {
        "point": val_full["max_drawdown"],
        "ci95_lo": val_full["max_dd_ci95_lo"],
        "ci95_hi": val_full["max_dd_ci95_hi"],
        "ci_status": mdd_status,
    },
    "psr_pvalue": val_full["psr_pvalue"],
    "bootstrap_block_length": int(val_full["bootstrap_block_length"]),
    "bootstrap_n": int(val_full["bootstrap_n"]),
    "validation_window_periods": int(val_full["n_periods"]),
    "cumulative_entry_cost_premium_units": val_full["cumulative_entry_cost"],
    "cumulative_hedge_cost_premium_units": val_full["cumulative_hedge_cost"],
    "n_rebalance_dates": int(val_full["n_rebalance_dates"]),
}

# %% [markdown]
# 记录准确的搜索队列及其归属正确的 DSR 和 PBO 诊断。

# %%
selection_assessment = {
    "architecture": "cohort_metrics",
# 两者均从上方实际读取的行推导，而非重新声明。此处的字面量原本指定信号阶段和主要标签，但读取队列时却使用所选配置所属阶段，因此序列化评估会把配置阶段队列错误归属为基线。
    "cohort_layer": f"stagelabel/({_lineage['val_stage']}, {PRIMARY_LABEL})",
    "metric_subject": (
        f"cross-family {_lineage['val_stage']} leader "
        f"{SEARCH_COHORT['leader_config_name']} ({SEARCH_COHORT['leader_hash']})"
    ),
    "carrier_hash": TOP_HASH,
    "applies_to_current_carrier": SEARCH_ATTRIBUTION["applies_to_carrier"],
    "k_variants": int(SEARCH_COHORT["k_variants"]),
    "dsr_raw": SEARCH_COHORT["dsr_raw"],
    "dsr_raw_pvalue": SEARCH_COHORT["dsr_raw_pvalue"],
    "dsr_mp": SEARCH_COHORT["dsr_mp"],
    "dsr_mp_pvalue": SEARCH_COHORT["dsr_mp_pvalue"],
    "dsr_er": SEARCH_COHORT["dsr_er"],
    "dsr_er_pvalue": SEARCH_COHORT["dsr_er_pvalue"],
    "expected_max_sharpe_raw": SEARCH_COHORT["expected_max_sharpe_raw"],
    "expected_max_sharpe_mp": SEARCH_COHORT["expected_max_sharpe_mp"],
    "expected_max_sharpe_er": SEARCH_COHORT["expected_max_sharpe_er"],
    "min_trl_periods_raw": SEARCH_COHORT["min_trl_periods_raw"],
    "min_trl_periods_mp": SEARCH_COHORT["min_trl_periods_mp"],
    "min_trl_periods_er": SEARCH_COHORT["min_trl_periods_er"],
    "family_pbo": PBO_REPORT["value"],
    "family_pbo_status": PBO_REPORT["status"],
    "family_pbo_n_combinations": PBO_REPORT["n_combinations"],
    "family_pbo_n_folds": FAMILY_COHORT["pbo_n_folds"] if FAMILY_COHORT else None,
    "leader_hash": SEARCH_COHORT["leader_hash"],
    "leader_config_name": SEARCH_COHORT["leader_config_name"],
    "reading": (
        f"The exact cross-family search has K={int(SEARCH_COHORT['k_variants'])} and "
        f"DSR_ER={SEARCH_COHORT['dsr_er']:+.3f} "
        f"(p={SEARCH_COHORT['dsr_er_pvalue']:.3f}); its leader is "
        f"{SEARCH_COHORT['leader_hash']}, not the selected configuration {TOP_HASH}. "
        f"Linear-family PBO is not interpreted because its CSCV count is "
        f"{PBO_REPORT['n_combinations']}, below the reporting minimum."
    ),
}

# %% [markdown]
# 将 FF5+MOM 归因标记为诊断，因为它未包含期权特有的波动率敞口。

# %%
factor_assessment = {
    "status": "diagnostic_only",
    "model": "ff5_mom_hac",
    "n_obs": int(_reg["n_obs"]),
    "r_squared": float(_reg["r_squared"]),
    "alpha_annualized": float(_reg["alpha_annualized"]),
    "alpha_t_stat": float(_reg["alpha_t_stat"]),
    "alpha_p_value": float(_reg["alpha_p_value"]),
    "betas": {k: float(v) for k, v in _reg["betas"].items()},
    "reason": (
        "FF5+MOM is structurally incomplete for a short-vol options strategy: "
        "gamma, vega, theta drive option premium returns and are orthogonal to "
        "linear equity factor loadings. The alpha point estimate is not "
        "interpretable as factor-adjusted edge. A volatility-native attribution "
        "(VIX, VVIX, term-structure, VRP) is the appropriate model and lives in Ch20."
    ),
}

# %% [markdown]
# 将等权比较结果与诊断性因子归因合并。

# %%
benchmark_assessment = {
    "benchmark_name": "equal_weight_universe",
    "benchmark_validation_sharpe": ew_val["sharpe"],
    "benchmark_validation_cagr": ew_val["cagr"],
    "benchmark_validation_n_periods": int(ew_val["n_periods"]),
    "benchmark_holdout_sharpe": ew_ho["sharpe"],
    "benchmark_holdout_cagr": ew_ho["cagr"],
    "benchmark_holdout_n_periods": int(ew_ho["n_periods"]),
    "placebo_alpha_annualized": float(alpha_daily * PERIODS_PER_YEAR),
    "placebo_alpha_t_hac": float(alpha_t),
    "placebo_alpha_p_hac": float(alpha_p),
    "placebo_beta_ew": float(beta_ew),
    "factor_attribution": factor_assessment,
}

# %% [markdown]
# 记录已接受的唯一一次留出期评估及已存储的两项配对比较。

# %%
holdout_assessment = {
    "val_hash": TOP_HASH,
    "holdout_hash": HO_HASH,
    "pair_kind": "val_rank1_self",
    "sharpe_diff": vh["sharpe_diff"],
    "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
    "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
    "sharpe_diff_p_value": vh["p_value"],
    "info_ratio": vh["info_ratio"],
    "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
    "paired_metrics_status": (
        "populated" if vh["sharpe_diff"] is not None else "empty_post_purge_2026_05_17"
    ),
    "vs_ew_holdout": {
        "sharpe_diff": he["sharpe_diff"],
        "sharpe_diff_ci95_lo": he["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": he["sharpe_diff_ci95_hi"],
        "p_value": he["p_value"],
        "info_ratio": he["info_ratio"],
        "ci_status": ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"]),
        "paired_metrics_status": (
            "populated" if he["sharpe_diff_ci95_lo"] is not None else "empty_post_purge_2026_05_17"
        ),
    },
}

# %% [markdown]
# 保留案例评估所依据的准确搜索空间背景。

# %%
search_ctx = ctx
search_assessment = {
    "total_signal_backtests_all_labels": int(search_ctx["total"]),
    "median_sharpe_all_labels": search_ctx["median_sharpe"],
    "p90_sharpe_all_labels": search_ctx["p90_sharpe"],
    "pct_positive_all_labels": search_ctx["pct_positive"],
    "ret_to_expiry_only": {
        "n_backtests": int(family_summary["n"].sum()),
        "n_families_with_any_positive_sharpe": int((family_summary["sharpe_max"] > 0).sum()),
    },
}

# %% [markdown]
# 序列化通用门槛的结果，但不将其提升为跨案例研究结论。

# %%
gate_assessment = {
    "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
    "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
}

# %% [markdown]
# 为下游使用方提供其可读取的已冻结案例级数据面入口。

# %%
ch20_handoff = {
    "contributes_to": [
        "Ch20 nb04 - cost-survival comparison (equity-options HTM datapoint)",
        "Ch20 nb05 - decay-classification table ('strategy below universe' entry)",
    ],
    "asset_class_label": "equity_options",
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
}

# %% [markdown]
# 汇总并写出最终的案例级策略评估。

# %%
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": rank1_assessment,
    "headline_performance": headline_assessment,
    "selection_bias": selection_assessment,
    "benchmark_relative": benchmark_assessment,
    "holdout_decay": holdout_assessment,
    "search_context": search_assessment,
    "kill_gates": gate_assessment,
    "ch20_handoff": ch20_handoff,
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
print(f"strategy_assessment.json written to: {assessment_path}")
