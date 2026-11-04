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
# <a id="etfs---strategy-analysis"></a>
#
# # ETF——策略分析
#
# 本 notebook 读取 ETF 案例研究中已登记的完整流程——从信号搜索到风险覆盖的所有回测——并据此形成策略评估。每个指标都附有区块自助法置信区间；两个策略之间的每项比较都使用
# 配对自助法，而非直接比较点估计差值；留出集闭环也采用同样方法。跨案例研究的比较属于第 20 章的主题。
#
# **学习目标**
#
# - 从登记表读取带有不确定性评估的回测指标——带区间的 Sharpe、PSR、DSR——而非抄录点估计。
# - 通过配对自助法阶段过渡，跟踪一个策略配置经过四个流程阶段（信号 → 资产配置 → 成本 → 风险）。
# - 将 ETF 投资范围的等权基准切分为验证期和留出期，用于权益曲线叠加图以及留出集策略与基准的配对检验。
# - 分层计算基准感知诊断：使用 PortfolioAnalysis 计算相对于等权投资范围的 alpha/beta/IR，并通过安慰剂投资组合控制进行 FF5+MOM 因子归因。跨资产 ETF 投资范围
#   （股票 / 债券 / 商品 / 货币）意味着因子 R² 从结构上受到限制；安慰剂基准可以区分因子暴露是由投资范围驱动还是由选择驱动。
#
# **书中参考**：第 20 章，§20.1（§9 的交接结果会用于第 20 章跨案例研究汇总）。
#
# **前置条件**：案例研究流程已运行至 `19_holdout_backtest`；登记表已锁定（`case_studies/etfs/run_log/registry.db`）。
#
# **范围**：不训练模型、不重新回测。但会有意写入两个派生表 `cohort_metrics` 和 `backtest_paired_metrics`，所以这并非只读操作。
#
# 两张表都从已有回测中推导：分组层面的选择偏差统计，以及登记收益序列之间的配对自助法比较。不重新拟合，也不增加回测。如果在第 20 章遍历每个案例研究的 notebook 中生成这两张表，
# 那么案例研究自身的策略分析要等后续章节运行后才能读取；按顺序学习案例研究的读者也会发现这两张表都是空的。
# 如果一个阶段必须等到运行后续章节才能读取，它就不算一个阶段。因此，由已经汇总所有阶段的 notebook 生成两张表；重跑时只重算缺失部分。

# %%
"""ETF——策略分析。"""

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，使其捆绑的运行时优先参与符号解析。此导入仅用于这一副作用，ruff 无法识别；若没有 noqa，清理未使用导入时会删除它，
# 随后 notebook 就会在加载 cudart 时失败。
import torch  # noqa: F401
import yaml
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)

from case_studies.research import open_study, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    compute_rolling_exposures,
    format_attribution_summary,
    load_factor_data,
    plot_attribution_waterfall,
    plot_rolling_exposures,
    run_factor_regression,
    run_placebo_benchmark,
)
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    compute_operating_profile,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    gate_passes,
    plot_concentration_curve,
    plot_equity_drawdown,
    plot_sharpe_waterfall,
    resolve_holdout_self_backtest,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE, descends_from
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
# MAX_SYMBOLS 已移除。下方没有读取它，而且声明却未实际应用的上限比没有上限更糟：读者设置该值后仍会执行完整运行，且不会收到警告。保留的两个名称会被读取——
# `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会专门查找这一对变量——因此即使下方没有引用它们，也必须保持绑定。若没有它们，规范分支会在原地重新生成内容，
# 而这需要 CI 检出目录中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在读取任何路径或登记表之前，先打开研究。在预览层级下打开研究会激活工作区，并在整个进程范围内重设 `ML4T_OUTPUT_DIR`；如果提前创建 `CASE_DIR` 或
# `BacktestExplorer`，它们就会指向已发布登记表，而之后的操作会读取预览登记表。

# %%
CASE_STUDY = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
PERIODS_PER_YEAR = 252  # NYSE 交易日历，日线 bar
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)

# %% [markdown]
# **哪些预测集仍受到其发布者认可。**重新拟合会在同一模型群体名称下发布新一代，被替代版本仍会留在登记表中：保持完整、模式版本未变，并包含之前搜索为其登记的所有回测。
# 本 notebook 描述的配置，是在这一候选池中按回测 Sharpe 选出的；如果不检查沿革，分析对象就可能是案例研究已不再发布的策略。

# %%
LIVE_PREDICTIONS = (
    split_unpublished_members(
        study,
        load_prediction_index(CASE_STUDY, split="validation"),
    )
    .live["prediction_hash"]
    .to_list()
)
if not LIVE_PREDICTIONS:
    raise RuntimeError(
        f"no live prediction sets for {CASE_STUDY}/validation; run the model stage and "
        "14_backtest first"
    )
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")

# 两张派生表会分两批填充——资产配置、成本和风险阶段运行后才会生成阶段转换指标；留出集评估完成后才会生成留出类指标——因此，检查条件应当是本 notebook 会读取的每种类型是否
# 均已存在，而非是否至少存在任意结果。
PAIRED_KINDS = (
    "signal_leader",
    "allocation_leader",
    "cost_sensitivity_leader",
    "val_rank1_self",
    "equal_weight_holdout_side_artifact",
)
COHORT_TYPES = ("family", "stagelabel", "label")


def _derived_table_state() -> tuple[set[str], set[str]]:
    """读取登记表中已存在的配对指标类型和分组粒度。"""
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kinds = (
            {
                r[0]
                for r in db.execute("SELECT DISTINCT benchmark_kind FROM backtest_paired_metrics")
            }
            if "backtest_paired_metrics" in tables
            else set()
        )
        cohorts = (
            {r[0] for r in db.execute("SELECT DISTINCT cohort_type FROM cohort_metrics")}
            if "cohort_metrics" in tables
            else set()
        )
    return kinds, cohorts


def _stale_derived_rows(live: list[str]) -> tuple[int, int]:
    """统计使用本 notebook 不报告为当前有效的数据构建的派生行。

    每个枚举值均存在，只能说明这些表已构建，不能说明它们使用的是本 notebook 当前报告的模型群体。重新拟合会使上一轮运行选出的模型代次退役，但其分组和配对结果行会在相同枚举值下完整保留。

    领先项和挑战项是可见的两部分。若某个退役预测属于校正过程使用的变体，分组结果也会过期——领先项可能有效，但试验次数和 Deflated Sharpe 已基于过期数据；
    如果配对结果的基准侧已退役，该配对结果也会过期，因为差值是相对于基准侧测量的。`member_digest` 记录分组成员，因此若摘要缺失，也无法证明该分组仍然有效，
    会重新计算而非直接信任。

    此处无法查询分组成员——`backtest_runs` 不包含标签或模型系列——因此成员有效性通过检查该分组所属阶段是否仍存在退役回测来判断。
    `compute_and_register` 会刷新整张表，而非单行，因此不应过于频繁地触发重算；否则只会增加重算成本，但不会报告过期数值。
    """
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        payload = json.dumps(live)
        stale_cohort = (
            db.execute(
                """
                SELECT COUNT(*) FROM cohort_metrics cm
                WHERE cm.member_digest IS NULL
                   OR cm.leader_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                   OR EXISTS (
                          SELECT 1 FROM backtest_runs r
                          WHERE r.stage IS cm.stage
                            AND r.prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                """,
                (payload,),
            ).fetchone()[0]
            if "cohort_metrics" in tables
            else 0
        )
        stale_paired = (
            db.execute(
                """
                SELECT COUNT(*) FROM backtest_paired_metrics pm
                WHERE pm.challenger_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                   OR pm.benchmark_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                """,
                (payload,),
            ).fetchone()[0]
            if "backtest_paired_metrics" in tables
            else 0
        )
    return stale_cohort, stale_paired


# §1 会报告验证阶段排名第一的配置，下方的配对指标生成器也必须接收这个配置。若不指定，生成器会按原始 Sharpe 对登记表排序，这就会在此处之外再增加一条选择规则——
# 它既不会执行 conformal 候选项要求的共同样本重排，也不会采用解析器的筛选限制。目前在此登记表上，两种排序结果一致，因此已发布行正确；但 etfs 现在有第二个全覆盖回测标签，
# 所以这种一致性只是该登记表的事实，而非任一排名方法的固有性质。因此，此处会在任何写入发生前解析所选配置，并要求两种排名一致，而非默认它们一致。

# %%
_HOLDOUT_STAGES = ("signal", "allocation", "risk_overlay")
_FIELD = (
    pl.concat(
        [
            explorer.best(stage=s, top_n=2000, prediction_hashes=LIVE_PREDICTIONS)
            for s in _HOLDOUT_STAGES
        ],
        how="diagonal_relaxed",
    )
    .filter(pl.col("family") != "benchmark")
    .sort("sharpe", descending=True)
    .unique(subset=["prediction_hash"], keep="first", maintain_order=True)
)
ADMITTED = frozenset(_FIELD["backtest_hash"].to_list())
top_signal = _FIELD.head(1)
TOP_HASH = top_signal.row(0, named=True)["backtest_hash"]
TOP_PHASH = top_signal.row(0, named=True)["prediction_hash"]
RANK1_FAMILY = top_signal.row(0, named=True)["family"]
RANK1_CONFIG = top_signal.row(0, named=True)["config_name"]
# 案例研究声明的每个标签都会以等权方式回测并参与此处竞争；胜出的标签决定下方所有内容所使用的标签。若读取 `labels.primary`，过去只是偶然得到正确结果；etfs 现在有
# 第二个已完整回测的标签，因此不能依赖这种巧合。保留声明的主标签，是为了指出它与实际获胜标签何时不同。
SELECTED_LABEL = top_signal.row(0, named=True)["label"]

# 向解析器传入的是同一字段，而非整个登记表：只要存在 conformal 候选项，它就会依据共同时间戳样本重新排名；否则，此 notebook 未准入的行会决定共同样本能延伸到哪里，
# 进而影响已准入行中的赢家。
#
# 使用 `resolve_solvent_carrier`，而非普通沿革解析器，这样权益已降至零的所选配置会被拒绝，而非报告。没有追加保证金要求的多空组合可以在权益穿过零后继续复利；
# 因此，此后报告的每项指标——包括高到足以登顶的 Sharpe——都是基于已不存在余额的算术结果。
CARRIER = resolve_solvent_carrier(CASE_STUDY, admitted=ADMITTED)
if CARRIER["val_backtest_hash"] != TOP_HASH:
    raise RuntimeError(
        "this notebook's ranking and the canonical resolver disagree on the selected configuration: "
        f"{TOP_HASH} against {CARRIER['val_backtest_hash']}. Everything below reports the "
        "first and the paired rows would be written against the second, so the decay would "
        "compare the right holdout against a different strategy."
    )

# %%
have_kinds, have_cohorts = _derived_table_state()
stale_cohort, stale_paired = _stale_derived_rows(LIVE_PREDICTIONS)
missing_kinds = sorted(set(PAIRED_KINDS) - have_kinds)
missing_cohorts = sorted(set(COHORT_TYPES) - have_cohorts)
if missing_cohorts or stale_cohort:
    reason = (
        f"{len(missing_cohorts)} granularity(ies) missing"
        if missing_cohorts
        else f"{stale_cohort} row(s) led by a retired prediction"
    )
    counts = compute_and_register(CASE_STUDY, prediction_hashes=LIVE_PREDICTIONS)
    print(
        f"cohort_metrics: recomputed {sum(counts.values())} rows across {sorted(counts)} ({reason})"
    )
else:
    print(
        f"cohort_metrics: {len(have_cohorts)} granularities present and every leader is live, "
        "nothing recomputed"
    )
if missing_kinds or stale_paired:
    reason = (
        f"missing {', '.join(missing_kinds)}"
        if missing_kinds
        else f"{stale_paired} pair(s) challenged by a retired prediction"
    )
    # `replace_all=False` 表示采用追加方式：本次调用未生成的配对记录会保留。这是本 notebook 一贯的行为；此处特意说明，因为该参数决定读者下方加载的表格内容。
    rows = populate_paired_metrics(
        CASE_STUDY,
        prediction_hashes=LIVE_PREDICTIONS,
        carrier=CARRIER,
        replace_all=False,
    )
    written = sum(1 for r in rows if "skip" not in r)
    print(f"backtest_paired_metrics: wrote {written} pairs ({reason})")
else:
    print(
        "backtest_paired_metrics: every kind this notebook reads is present and every "
        "challenger is live, nothing recomputed"
    )

# 两个生成器都采用追加方式：只写入本次运行模型群体产生的行，其余行保持不变。因此，上方重建不会删除基于现已退役代次构造的分组或配对结果；若只重新检查存在的*类型*，
# 仍含有这些过期数据的表会被误报为干净。这里会再次执行过期检查，并报告剩余过期行。
#
# 这两个生成器都不会执行清理。`_prune_paired_metrics` 会删除本次运行未写入的行；而限定为单个标签当前有效预测的运行，并未写入第 20 章为其他标签登记的配对数据——
# 若按这个部分集合清理，就会误删它们。无论如何，这些行不会影响本 notebook：下方每个读取器都会根据当前沿革中明确的挑战者哈希来解析配对记录，而非扫描整张表；
# 因此这里没有读取任何过期行的操作。特此说明而不忽略，是因为这是本 notebook 读取器的性质，并非表本身的性质。
residual_cohort, residual_paired = _stale_derived_rows(LIVE_PREDICTIONS)
if residual_cohort or residual_paired:
    print(
        f"derived tables still hold {residual_cohort} cohort row(s) and {residual_paired} "
        "pair(s) from retired generations; no reader below resolves either"
    )
else:
    print("derived tables hold no rows from retired generations")

have_kinds, have_cohorts = _derived_table_state()
STILL_MISSING_KINDS = sorted(set(PAIRED_KINDS) - have_kinds)
if STILL_MISSING_KINDS:
    # 直接列出缺失类型，而不是等到八个单元之后因空数据框而报错。留出类数据在留出集评估前不存在；这是尚未运行该阶段，而非本阶段失败。
    print(f"  still unavailable: {', '.join(STILL_MISSING_KINDS)}")


def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    """简洁格式化 `point [lo, hi]`，并安全处理 NULL。"""
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# 下方阶段转换从 `champion_lineage` 读取，该函数会在每个阶段分别选取 Sharpe 最高的回测。因此，连续两个条目共享的是预测，而非其他内容：
# `populate_paired_metrics` 在生成配对时也指出，“配对表示阶段比较，而非已证实的父子关系”。`backtest_paired_metrics` 不记录哪些维度发生了变化，因此由三个维度同时变化造成的差异，
# 与仅一个维度变化造成的差异会以相同方式保存和呈现。
#
# 成本阶段将这一点从理论问题变成了实际问题。`cost_sensitivity` 是单调网格——对同一策略按 17 个成本水平定价——因此在本案例研究及其他案例中，Sharpe 最大值必然对应零成本。
# 若把它当作“成本阶段领先者”，就会让资产配置到成本阶段的转换变成对同一收益序列在关闭摩擦成本前后的比较，并把节省的成本误报成成本模型带来的收益。该比较的区间很窄、
# p 值为零，是因为两个序列几乎相同；这反映的是比较方法本身，而非证据。
#
# 因此，每个阶段转换都会打印实际发生变化的维度；若多个维度同时变化，解读时就会作相应限定。
_COST_KEYS = ("commission", "slippage")


def _axes(backtest_hash: str) -> dict:
    """从已保存规格中读取某个已登记回测的可比较维度。"""
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        row = db.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    if row is None or not row[0]:
        return {}
    spec = json.loads(row[0])
    config = spec.get("backtest_config", {})
    strategy = spec.get("strategy", {})
    axes = {
        "allocator": strategy.get("allocation", {}).get("method"),
        "concentration": strategy.get("signal", {}).get("top_k"),
        "risk overlay": (strategy.get("risk") or {}).get("name"),
    }
    for key in _COST_KEYS:
        axes[key] = json.dumps(config.get(key, {}), sort_keys=True)
    return axes


def _priced(axes: dict) -> bool:
    """判断该回测是否计入任何交易成本。"""
    for key in _COST_KEYS:
        model = json.loads(axes.get(key) or "{}")
        if any(type(v) in (int, float) and v > 0 for v in model.values()):
            return True
    return False


def _changed(challenger_hash: str, benchmark_hash: str) -> list[str]:
    """按阅读顺序返回一次阶段转换两侧的不同维度。"""
    chal, bench = _axes(challenger_hash), _axes(benchmark_hash)
    if not chal or not bench:
        return []
    moved = [name for name in chal if chal[name] != bench[name]]
    # 这里的两个成本字段总是一起变化，且表示同一个决策，因此合并为一个维度。
    if set(_COST_KEYS) <= set(moved):
        moved = [m for m in moved if m not in _COST_KEYS] + ["cost model"]
    return moved


# %% [markdown]
# <a id="1-what-the-strategy-phase-inherits"></a>
#
# ## §1 策略阶段继承了什么
#
# 策略阶段不会选择模型，而是接收一个已经选出的配置：**在所有符合留出资格的阶段中验证集回测 Sharpe 最高的配置**。配置是一个完整组合——模型、标签、特征集、回测设置及任何风险覆盖——
# 检查点也是其中一部分。下方内容都描述这一个配置，而非比较候选项。请注意选择依据：不是在此处无法进行排序的信息系数，也不是某一章的标题数值。模型群体的说明见
# [`13_model_analysis`](13_model_analysis.ipynb)；实际选择发生在回测阶段。
#
# 下方打印的预测 IC 是所有后续分析的上游先验信息。如果策略交易所依据的排序无法可信地与零区分，那么看起来不错的策略 Sharpe 反映的就是组合构建和窗口特性，而非信号本身；
# IC 区间会说明属于哪种情况。

# %%
_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()
ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={SELECTED_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
print()
print("Daily-pooled IC (validation):")
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# **阅读区间，而非点估计。**按日汇总的 IC 是许多每日排序相关性的平均值，且标签彼此重叠，因此相邻日期之间存在依赖；HAC 修正使其区间具有意义。关键问题是区间是否越过零；
# 无论如何，该面板上的数值都较小，因为这些工具本身已分散化，剩余可用于排序的特质变动很少。
#
# **两种答案分别意味着什么。**如果区间不包含零，就预期 §3 中的策略 Sharpe 也应可信；若并非如此，就值得追问原因。若区间跨过零，则意味着相反：§3 中报告的结果没有上游
# 支持，即使 Sharpe 看起来不错，也应先解释原因，而非庆祝结果。
#
# **`setup.yaml` 中没有声明淘汰条件。**§9 会评估两项通用门槛：验证 Sharpe 区间下界是否高于零，以及留出集策略与等权基准的配对区间是否在负方向越过零。两项都报告为通过、
# 部分通过或失败，且均不构成对策略的主观评判。

# %% [markdown]
# <a id="2-where-the-leader-sits-in-the-search-that-produced-it"></a>
#
# ## §2 领先配置在其搜索中的位置
#
# 领先配置是搜索结果的最大值，而搜索最大值与预先选定策略的表现并非同一个量。下表将其放回搜索背景中：信号阶段进行了多少次回测，Sharpe 分布如何，以及领先配置高于分布
# 中间位置多少。
#
# 分布越宽、配置越多，领先配置的优势中由搜索过程本身带来的部分就越大。§9 的选择调整统计会直接对其定价；本节则展示这些统计所评估的分布形态。

# %%
ctx = explorer.search_context("signal", prediction_hashes=LIVE_PREDICTIONS)
search_table = pl.DataFrame(
    [
        {"metric": "Total signal backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe in this sweep", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
    ]
)
print("Signal-stage search context:")
print(search_table)

# %%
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
            JOIN training_runs t  ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND b.prediction_hash IN (SELECT value FROM json_each(?))
            """,
            (json.dumps(LIVE_PREDICTIONS),),
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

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
print("Family-level signal-stage Sharpe summary:")
print(family_summary)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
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
ax.set_title("Baseline Sharpe by family: interquartile range and maximum")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
show_with_alt(
    fig,
    "Validation Sharpe by model family, one row per family: a marker at the median with a bar "
    "spanning the interquartile range, a cross at the family maximum, and a dashed line at zero.",
)

# %% [markdown]
# **中位数和最大值回答的是不同问题，因此图中同时画出了二者。**某个模型系列的中位数表示从中抽取一个配置通常会取得怎样的表现；最大值表示其中最强配置的表现，而搜索返回的正是最强配置。若某个系列的最大值远高于其中位数，说明该系列的领先配置很可能是从较宽的分布中抽中的。
#
# **各模型系列彼此所处的位置，不如它们重叠的程度重要。**观察四分位区间条：当它们相互覆盖时，这些系列之间的排序并非由信号阶段决定；所选配置所属系列取得该位置，可能是后续阶段的结果，而非信号本身造成的。
#
# **下方的沿革瀑布图会进一步说明这一点。**它跟踪一个预测依次经过信号、资产配置、成本和风险阶段的表现，因此，如果某个领先配置是在后续阶段才因组合构建而上升，而不是凭借信号排序从高位起步，图中就会表现为一条上升线。两种形态没有优劣之分；它们表达的是业绩来源不同。

# %%
lineage = explorer.champion_lineage(TOP_PHASH)
ci_lo: dict[str, float] = {}
ci_hi: dict[str, float] = {}
for stage_name, info in lineage.items():
    bm = load_backtest_metrics(CASE_STUDY, backtest_hash=info["backtest_hash"])
    if not bm.is_empty():
        row = bm.row(0, named=True)
        ci_lo[stage_name] = row.get("sharpe_ci95_lo")
        ci_hi[stage_name] = row.get("sharpe_ci95_hi")

print("Lineage stages present for rank-1 prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

# %%
fig = plot_sharpe_waterfall(lineage, ci_lo=ci_lo, ci_hi=ci_hi)
show_with_alt(
    fig,
    "One bar per stage of the locked lineage, from the baseline backtest through allocation, cost "
    "and risk overlay, each carrying its block-bootstrap interval as an error bar.",
)

# %%
# 阶段转换差值通过 load_paired_metrics 读取——绝不在此处内联重算配对指标。ETFs 是少数几个为排名第一的预测登记了完整四阶段结果的案例之一，因此每个转换都有对应的配对行。
# 配对按该预测实际经历的连续阶段构造，并遵循 `STAGE_SEQUENCE` 顺序，也就是回测运行顺序：确定仓位、应用风险控制，然后衡量实际成本从领先策略中削去了多少收益。
present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
for stage_name in STAGE_SEQUENCE:
    if lineage.get(stage_name) is None:
        print(f"Stage {stage_name}: not run for this prediction")
for prev_stage, stage_name in zip(present, present[1:]):
    kind = f"{prev_stage}_leader"
    stage_info = lineage[stage_name]
    # champion_lineage 会独立选择各阶段的配置，因此两个条目可能是同级项，而非父项与子项。只有当后续阶段保留前一阶段的完整策略前缀时，生成器才会写入配对行；它未写入配对行是正常的，
#    值得说明原因，而非报告成记录缺失。
    if not descends_from(
        stage_info.get("_strategy", {}),
        lineage[prev_stage].get("_strategy", {}),
        prev_stage,
    ):
        print(
            f"Stage {stage_name}: not paired against {kind} - this run does not "
            f"descend from the {prev_stage} leader, so the two are siblings and "
            f"the difference between them is not a stage effect."
        )
        continue
    pair = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=stage_info["backtest_hash"],
        benchmark_kind=kind,
    )
    if pair.is_empty():
        print(f"Stage {stage_name}: paired row missing for kind={kind}")
        continue
    r = pair.row(0, named=True)
    print(f"{stage_name} challenger vs {kind}:")
    print(
        f"  sharpe_diff = "
        f"{_fmt_ci(r['sharpe_diff'], r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}"
    )
    print(f"  p_value = {r['p_value']:.3f}")
    print(f"  prob_challenger_wins = {r['prob_challenger_wins']:.3f}")
    print(f"  CI status: {ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}")
    moved = _changed(stage_info["backtest_hash"], r["benchmark_hash"])
    print(f"  axes that differ: {', '.join(moved) if moved else 'none'}")
    chal_axes, bench_axes = _axes(stage_info["backtest_hash"]), _axes(r["benchmark_hash"])
    if "cost model" in moved and _priced(bench_axes) and not _priced(chal_axes):
        # 反向解读，这才是该比较所支持的方向。
        print(
            f"  the challenger is the frictionless member of the cost grid and the benchmark is "
            f"priced, so what this measures is the price of friction: {r['sharpe_diff']:.3f} "
            f"Sharpe, not a gain the cost stage produced"
        )
    if len(moved) > 1:
        print(
            f"  {len(moved)} axes moved at once, so none of the difference is attributable to "
            f"{stage_name} specifically"
        )
    print()

# %% [markdown]
# 结合回测执行顺序阅读上方打印的阶段转换：先确定仓位规模，再对该策略应用风险控制，最后对通过前两项的策略计入成本。每一行都是某阶段与前一阶段领先项的比较，因此正的
# `sharpe_diff` 只表示这一步本身增加的部分。
#
# 两项解读需要谨慎。置信区间跨过零，说明当前样本无法确定该阶段的贡献——点估计仍表示倾向方向，`prob_challenger_wins` 表示自助抽样中挑战者获胜的频率，但二者都不能构成拒绝结论。
# 若转换被报告为同级项而非配对项，也不表示证据缺失：这两个阶段分别独立选择，后续阶段并未承接前一阶段的配置，因此二者差值混合了阶段变化及其余所有差异，
# 所以不会为其写入配对行。

# %%
# 阶段会显式指定，而非使用默认值。本 notebook 为每个配置器绘制一条曲线，因此需要资产配置阶段；旧默认值恰好返回这一阶段——但登记表中大多数预测只有信号阶段行，没有资产配置行，
# 因此，如果所选配置尚未通过配置器菜单，旧代码会在调用中没有写明阶段时导致本单元报错。
conc_df = explorer.concentration_curve(TOP_PHASH, stage="allocation")
if not conc_df.is_empty():
    fig = plot_concentration_curve(conc_df)
    show_with_alt(
        fig,
        "Validation Sharpe against the number of positions held, one marker per top-k with the "
        "best allocator at that k annotated beside it and the best k highlighted.",
    )
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")
    print("Allocation: best Sharpe by top_k:")
    print(best_per_k.select("top_k", "allocator", "sharpe", "max_drawdown"))
else:
    print("No concentration data - allocation stage absent for this prediction.")

# %% [markdown]
# **集中度是排序本身没有作出的组合决策。**持有更少基金会更多依赖信号置信度、更少利用投资范围的分散化；持有更多则相反。对跨资产投资范围而言，这一取舍还有另一个特点：
# 基金来自股票、债券、商品和货币；若选择过于集中，最终持仓可能落在其中单一类别，而非横跨各类资产。
#
# 阅读曲线时应关注其趋平的位置，而非最大值。从该扫描中选最大值，就相当于在其他所有选择所用的同一验证窗口上再次选择；实际沿革采用的集中度，则是资产配置阶段登记的集中度。

# %% [markdown]
# <a id="3-what-the-strategy-earned-with-its-uncertainty"></a>
#
# ## §3 策略收益及其不确定性
#
# 一个策略、一个验证窗口，每个数值都附有区块自助法计算的区间。这里使用区块自助法而非独立抽样，因为策略每日收益存在序列相关性；若独立重采样，会得到远超数据支持范围的窄区间。
#
# 权益曲线叠加图会在相同日期上比较策略与 ETF 投资范围等权基准。该基准是本案例研究合适的对照：它持有相同工具，但不使用任何模型，因此两条曲线之间的差距就是排序带来的收益。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": SELECTED_LABEL,
    "signal_method": lineage["signal"].get("signal_method"),
    "top_k": lineage["signal"].get("top_k"),
    "allocation": lineage.get("allocation", {}).get("allocator"),
    "cost_assumption": "no costs at signal stage; sensitivity in §5",
    "risk_overlay": lineage.get("risk_overlay", {}).get("risk_name"),
    "validation_window_periods": int(full["n_periods"]),
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full.get("avg_turnover"),
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
print("The selected configuration specification (signal stage, validation window):")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

# 审计：bootstrap_block_length 根据标签期限解析（`fwd_ret_21d` 为 21 个交易日）。`setup.yaml` 中的再平衡频率为月末（月度，约 21 个 bar），二者表示相同的自相关尺度。
_block = int(full["bootstrap_block_length"])
print(
    f"  audit: bootstrap_block_length={_block} days "
    f"(rebalance cadence={setup['decision']['cadence']} ≈ 21 bars)"
)

# %%
sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])


def _hrow(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# 经选择调整的列从 cohort_metrics 表连接而来，没有逐行区间，因此相应置信区间单元应显示为不可用，而非已计算的界限。
headline = pl.DataFrame(
    [
        _hrow(
            "Sharpe",
            _fmt(full["sharpe"]),
            _fmt(full["sharpe_ci95_lo"]),
            _fmt(full["sharpe_ci95_hi"]),
            sharpe_status,
        ),
        _hrow(
            "Sortino",
            _fmt(full["sortino"]),
            _fmt(full["sortino_ci95_lo"]),
            _fmt(full["sortino_ci95_hi"]),
            sortino_status,
        ),
        _hrow(
            "Annualized return",
            _fmt(full["cagr"]),
            _fmt(full["ann_return_ci95_lo"]),
            _fmt(full["ann_return_ci95_hi"]),
            ann_status,
        ),
        _hrow(
            "Max drawdown",
            _fmt(full["max_drawdown"]),
            _fmt(full["max_dd_ci95_lo"]),
            _fmt(full["max_dd_ci95_hi"]),
            mdd_status,
        ),
        _hrow(
            "Calmar",
            _fmt(full["calmar"]),
            _fmt(full["calmar_ci95_lo"]),
            _fmt(full["calmar_ci95_hi"]),
            calmar_status,
        ),
        {
            "metric": "PSR p-value (H0: SR≤0)",
            "point": _fmt(full["psr_pvalue"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "DSR (selection-adjusted)",
            "point": _fmt(full["dsr"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "Expected max Sharpe",
            "point": _fmt(full["expected_max_sharpe"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "PBO",
            "point": _fmt(full["pbo"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
    ]
)
print("The selected configuration headline metrics with 95% CIs:")
print(headline)

# %%
# 森林图：排名第一配置的指标、置信区间条和参考线
ew_val = load_benchmark_metrics(CASE_STUDY, SELECTED_LABEL, period="validation")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
    ("Ann. return", full["cagr"], full["ann_return_ci95_lo"], full["ann_return_ci95_hi"]),
]

fig, ax = plt.subplots(figsize=(8, 4))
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
# 如果缺少基准 JSON，`load_benchmark_metrics` 会返回 None，其 docstring 已说明这一点；对于只包含本次运行写入内容的工作区，这也是常见情况。参考线用于与等权基线比较，
# 因此缺少基准时无参考线可画——但其他森林图内容仍值得绘制。下方风险覆盖线也采用相同处理方式，始终是按条件绘制。
if ew_val is not None:
    ax.axvline(
        ew_val["sharpe"],
        color="#43A047",
        linestyle=":",
        linewidth=1.0,
        label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
    )
risk_sharpe = lineage.get("risk_overlay", {}).get("sharpe")
if risk_sharpe is not None:
    ax.axvline(
        risk_sharpe,
        color="#E53935",
        linestyle=":",
        linewidth=1.0,
        label=f"Risk-overlay leading Sharpe ({risk_sharpe:.2f})",
    )
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
ax.set_xlabel("Value")
ax.set_title("The selected configuration Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
show_with_alt(
    fig,
    "One row per headline metric, each a point estimate with a bar spanning its 95% interval, "
    "against a dashed line at zero and dotted reference lines for the equal-weight and risk- "
    "overlay comparisons where those are available.",
)

# %%
# 权益曲线叠加图：与验证期等权基准比较
strat_returns_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "daily_returns.parquet"
strat_df = (
    pl.read_parquet(strat_returns_path)
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("daily_return").alias("strategy"))
)

bench_val = (
    load_benchmark_returns(CASE_STUDY, SELECTED_LABEL, period="validation")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("ew_return").alias("benchmark"))
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

cum_strat = np.cumprod(1 + aligned["strategy"].to_numpy()) - 1
cum_bench = np.cumprod(1 + aligned["benchmark"].to_numpy()) - 1
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(
    aligned["ts"],
    cum_strat,
    color="#1565C0",
    linewidth=1.2,
    label="The selected configuration strategy",
)
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
ax.set_ylabel("Cumulative return")
ax.set_title("Validation-window cumulative return: rank-1 strategy vs EW universe")
ax.legend(loc="best", frameon=False)
fig.tight_layout()
show_with_alt(
    fig,
    "Cumulative return over the validation window, one line for the selected strategy and one for "
    "the equal-weight universe, against a dashed line at zero.",
)

# %% [markdown]
# **第一道门槛读取 Sharpe 区间的下界**，它回答的问题比点估计更窄：不是策略表现有多好，而是该窗口是否与策略完全没有优势相一致。点估计无法回答这一点，区间可以。
#
# **概率 Sharpe 比率以参数方法从另一个角度回答同一问题。**它会校正 Sharpe 比率忽略的偏度和峰度。如果两者结果不一致，应优先参考假设较少的自助法区间。
#
# **回撤区间不是检验。**回撤的定义决定了它必为负数，因此区间不包含零并不能说明任何问题。区间限制的是回撤幅度，仓位配置应当参考区间宽度，而非点估计。
#
# **选择调整统计用于评估搜索代价**；如果 `cohort_metrics` 中没有该沿革对应的行，就应显示为不可用，而非有利结果。表中没有 Deflated Sharpe 并不等于经过折减后为零。
# 这些统计缺失时，样本内保护仅依赖概率 Sharpe，关键证据则转到 §6——这是较弱的证据状态，值得明确说明。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 风险指标基于验证窗口的策略收益，并与验证期等权基准配对。回撤面板展示最严重的回撤及其恢复情况；滚动 Sharpe 和滚动 beta 则定位策略何时偏离整个投资范围。
# ETF 是本书中流动性最高的工具之一，因此回撤更多反映信号衰减或跨资产轮动反转，而非执行滑点。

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
    "Two panels sharing a date axis: cumulative return of the strategy above, and its peak-to- "
    "trough drawdown below.",
)

# %%
# 滚动 Sharpe + 滚动 beta（窗口 126，约 6 个月）
roll = pa.compute_rolling_metrics(windows=[126], metrics=["sharpe", "beta"])
print("Rolling-window keys:")
print({k: type(v).__name__ for k, v in roll.items()} if isinstance(roll, dict) else roll)

# 直接从登记表读取尾部风险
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
if fold_df.height > 0:
    print(f"Per-fold breakdown ({fold_df.height} folds):")
    print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))
    print()
    print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
    print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")
else:
    print(
        "Per-fold metrics not populated for this backtest_hash. "
        "ETFs rank-1 was bootstrapped against the consolidated validation "
        "window rather than expanding-window folds; the strategy headline "
        "uses the consolidated CI, and §6's val→ho paired test substitutes "
        "for an explicit per-fold stability check."
    )

# %% [markdown]
# **回撤深度和持续时间是不同风险，只有一个会体现在 Sharpe 中。**策略可能从深度下跌中快速恢复，也可能在浅跌后长期处于亏损状态；后者更可能导致投资委托终止。
# 面板会同时报告这两项。
#
# **峰度影响上方区间的可信程度。**厚尾意味着 Sharpe 所依据的有效观测数少于样本量所暗示的数量；如果风险覆盖削减左尾的幅度大于右尾，该影响会体现为偏度随风险覆盖改变，
# 而非随信号改变。
#
# **滚动 Sharpe 和滚动 beta 会定位策略何时不再跟随投资范围。**如果跨资产策略大多数时间都持有股票，其 beta 会接近 1，也无法体现分散化效果。beta 下降的时期表示模型
# 转向了债券或商品；这是否有帮助，可通过同一日期范围内的滚动 Sharpe 判断。

# %% [markdown]
# <a id="5-how-much-friction-the-strategy-tolerates"></a>
#
# ## §5 策略能承受多少成本摩擦
#
# ETF 是本书中流动性最高的工具之一：最大型基金的价差不到一个基点，而行业、国际和商品基金的价差则达到数个基点。成本阶段对所选配置逐边搜索成本网格；下方曲线展示其
# Sharpe 如何变化，并标出投资范围中流动性最高的一端和一般水平。
#
# 应关注声明成本与曲线穿过零值位置之间的距离，而非某个单独成本水平下的 Sharpe。 [`17_costs`](17_costs.ipynb) 会直接计算交叉点；如果网格没有覆盖该位置，则报告一个界限。

# %%
with sqlite3.connect(str(_db)) as _con:
    cost_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            WHERE b.stage = 'cost_sensitivity'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
        ],
        orient="row",
    )


def _cost_bps(spec_str: str) -> float:
    """从锁定规格中提取的每条交易腿成本，单位为 bps。

    费率以小数形式保存在 backtest_config.commission.rate + backtest_config.slippage.rate 中；二者之和乘以 10_000，得到以基点计的每条交易腿总成本。
    """
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)
cost_curve = (
    cost_df.group_by("cost_bps")
    .agg(
        sharpe_max=pl.col("sharpe").max(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_ci_lo=pl.col("sharpe_ci95_lo").min(),
        sharpe_ci_hi=pl.col("sharpe_ci95_hi").max(),
        n=pl.len(),
    )
    .sort("cost_bps")
)
print("Cost sensitivity curve (validation, all configs):")
print(cost_curve)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
xs = cost_curve["cost_bps"].to_numpy()
ax.fill_between(
    xs,
    cost_curve["sharpe_ci_lo"].to_numpy(),
    cost_curve["sharpe_ci_hi"].to_numpy(),
    alpha=0.18,
    color="#5B9BD5",
    label="best–worst CI envelope across configs",
)
ax.plot(
    xs,
    cost_curve["sharpe_median"].to_numpy(),
    color="#1565C0",
    linewidth=1.4,
    label="median Sharpe",
)
ax.plot(
    xs,
    cost_curve["sharpe_max"].to_numpy(),
    color="#43A047",
    linewidth=1.0,
    linestyle="--",
    label="best-config Sharpe",
)
ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
# ETF 的现实摩擦成本：
# - 流动性最高的 ETF 价差（SPY/QQQ/IWM）：往返 0.2-1 bps
# - ETF 的典型价差：往返 2-5 bps
ax.axvspan(0.2, 1.0, color="#43A047", alpha=0.10, label="most-liquid ETF (0.2–1 bps)")
ax.axvspan(2.0, 5.0, color="#FB8C00", alpha=0.10, label="typical ETF (2 to 5 bps)")
ax.set_xlabel("Per-leg cost (bps)")
ax.set_ylabel("Sharpe (validation)")
ax.set_title("Cost sensitivity - etfs (validation, baseline+allocation+cost stages)")
ax.legend(loc="best", fontsize=8, frameon=False)
fig.tight_layout()
show_with_alt(
    fig,
    "Sharpe against per-leg cost in basis points: the median across configurations as a line, the "
    "best configuration dashed, the best-to-worst envelope shaded, a dashed line at zero, and "
    "shaded bands for the most-liquid and typical ETF spread ranges.",
)

# %%
# 盈亏平衡成本：最佳配置 Sharpe 的下界穿过零值时对应的成本。
crossing_rows = cost_curve.filter(pl.col("sharpe_ci_lo") > 0)
if not crossing_rows.is_empty():
    breakeven = crossing_rows["cost_bps"].max()
    print(f"Sharpe CI lower bound stays > 0 up to: {breakeven:.0f} bps")
else:
    print("Sharpe CI lower bound never exceeds 0 across the cost grid.")

# setup.yaml 中配置的成本参数
cost_config = setup.get("costs", {})
print()
print("Realistic ETF friction (per setup.yaml):")
for k, v in cost_config.items():
    print(f"  {k}: {v}")
print("See Chapter 18 for the transaction-cost framework.")

# %% [markdown]
# **将配置间差异与成本曲线斜率进行对照。**如果同一成本水平下配置间的差异，大于跨越数个成本水平所产生的影响，那么决定策略表现的主要因素就不是成本摩擦，而是配置选择。
# 这对月度策略而言很常见，反映的是调仓频率，而非模型本身。[`17_costs`](17_costs.ipynb) 会直接计算交叉点。

# %% [markdown]
# <a id="6-the-holdout-opened-once"></a>
#
# ## §6 仅打开一次的留出集
#
# 上方所有结果都在策略用于选择的窗口上测量。本节是本案例研究唯一的样本外证据，而留出集只能使用一次：在此读取之后，不能再依据它进行任何选择。
#
# 这里进行两项配对检验。第一项询问策略优势在用于选择的窗口与未用于选择的窗口之间是否保持。第二项询问策略在留出窗口*内部*是否跑赢等权投资范围——相同工具、相同日期、
# 不使用模型。两项结果都来自 `backtest_paired_metrics`，而非直接将两个 Sharpe 相减。

# %% [markdown]
# 基准是重放所选配置**策略**的留出回测，而非与之共享训练哈希的留出回测中 Sharpe 最高者。按策略匹配会让基准沿用实际入选的沿革，即使存在实验性旁路配置器共享留出预测集、
# 并取得更高留出 Sharpe 也不改变这一点。`val_rank1_self` 配对结果针对规范沿革的留出哈希写入，因此只有按该策略匹配才能找到。
#
# 如果不存在这类回测，本节会报告登记表当前状态，不再继续计算。通常这是因为留出集尚未评估；按顺序学习案例研究的读者会先遇到这种情况，这表示该阶段尚未运行，而非本阶段失败。

# %%
holdout_replay = resolve_holdout_self_backtest(CASE_STUDY, TOP_HASH)
HOLDOUT_AVAILABLE = holdout_replay.found
HO_HASH = holdout_replay.backtest_hash

print(f"Validation rank-1 hash: {TOP_HASH}")
if HOLDOUT_AVAILABLE:
    print(f"Holdout rank-1 hash:    {HO_HASH}")
else:
    print(f"Holdout closure unavailable: {holdout_replay.reason}")

val_full = full
ho_full = (
    load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
    if HOLDOUT_AVAILABLE
    else None
)

# %% [markdown]
# 缺失配对行会明确报告为缺失，而非填入 NaN。NaN 衰减值会继续传播到下方表格、第 9 节门槛和评估产物，最终显示为短横线，读者无法区分它与实际计算出的零；
# 这样门槛就会在从未进行的比较上得到评估。这里不会用替代值进行计算。

# %%
vh = None
if HOLDOUT_AVAILABLE:
    val_ho_pair = load_paired_metrics(
        CASE_STUDY, challenger_hash=HO_HASH, benchmark_kind="val_rank1_self"
    )
    if val_ho_pair.is_empty():
        print(
            "The holdout replay is registered but carries no val_rank1_self pair, so the "
            "validation-to-holdout decay cannot be computed. The populator writes that pair "
            "only when both series overlap enough to bootstrap."
        )
    else:
        vh = val_ho_pair.row(0, named=True)
VAL_HO_DECAY_AVAILABLE = vh is not None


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
        "validation": _fmt(v, ".4f") if v is not None else "-",
        "holdout": _fmt(h, ".4f") if h is not None else "-",
        "diff (h-v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": (f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-"),
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


if not VAL_HO_DECAY_AVAILABLE:
    print("No validation-to-holdout decay to report.")
else:
    val_ho_table = pl.DataFrame(
        [
            _diff_row(
                "Sharpe",
                val_full["sharpe"],
                ho_full["sharpe"],
                vh["sharpe_diff"],
                vh["sharpe_diff_ci95_lo"],
                vh["sharpe_diff_ci95_hi"],
                vh["p_value"],
            ),
            _diff_row(
                "Annualized return",
                val_full["cagr"],
                ho_full["cagr"],
                vh["ret_diff"],
                vh["ret_diff_ci95_lo"],
                vh["ret_diff_ci95_hi"],
                None,
            ),
            _diff_row(
                "Max drawdown",
                val_full["max_drawdown"],
                ho_full["max_drawdown"],
                vh["max_dd_diff"],
                vh["max_dd_diff_ci95_lo"],
                vh["max_dd_diff_ci95_hi"],
                None,
            ),
            _diff_row(
                "Information ratio",
                None,
                None,
                vh["info_ratio"],
                vh["info_ratio_ci95_lo"],
                vh["info_ratio_ci95_hi"],
                None,
            ),
        ]
    )
    print("validation to holdout paired-bootstrap decay (rank-1 self):")
    print(val_ho_table)
    print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
    print(
        "CI status (Sharpe diff): "
        f"{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}"
    )
    print()
    print(
        "The validation and holdout windows share no observations, so there is no difference "
        "series to pair on and the populator bootstraps each window separately over its whole "
        "length. Nothing is truncated and no two draws are paired. That is the absence of a "
        "pairing, not independence - the two Sharpes are the same strategy in adjacent periods "
        "and stay dependent. Read the interval as the gap between these two windows, not as a "
        "comparison over overlapping calendar time and not as a test of whether one edge "
        "carried across both."
    )

# %%
he = None
if HOLDOUT_AVAILABLE:
    ho_vs_ew = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=HO_HASH,
        benchmark_kind="equal_weight_holdout_side_artifact",
    )
    if ho_vs_ew.is_empty():
        print(
            "The holdout replay is registered but carries no pair against the holdout-window "
            "equal-weight universe. The populator writes that pair only when the holdout "
            "backtest traded; a holdout with no trades has no return series to bootstrap."
        )
    else:
        he = ho_vs_ew.row(0, named=True)
HO_VS_EW_AVAILABLE = he is not None

if not HO_VS_EW_AVAILABLE:
    print("No holdout strategy-versus-benchmark comparison to report.")
else:
    ew_ho = load_benchmark_metrics(CASE_STUDY, SELECTED_LABEL, period="holdout")
    print("Holdout strategy against the holdout-window equal-weight universe:")
    print(f"  strategy Sharpe:  {ho_full['sharpe']:.3f}")
    print(f"  EW Sharpe:        {ew_ho['sharpe']:.3f}")
    print(
        "  diff Sharpe: "
        f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}"
    )
    print(f"  p_value:                {he['p_value']:.4f}")
    print(f"  prob_challenger_wins:   {he['prob_challenger_wins']:.3f}")
    print(
        "  info_ratio (strategy vs EW): "
        f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
    )
    print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **两项配对检验回答不同问题。**第一项询问策略优势在用于选择的窗口与未用于选择的窗口之间是否保持：差值明显为负，说明所选策略未能泛化。第二项询问它在留出窗口*内部*是否
# 跑赢朴素替代方案：相同日期上的等权投资范围，不使用模型。策略可能第一项落败、第二项胜出，反之亦然；两项结果分别都值得了解。
#
# **两项都来自 `backtest_paired_metrics`，而非将一个 Sharpe 从另一个中相减。**点估计差值没有区间，因此无法说明差距是否大于噪声。配对自助法会共同重采样两个收益序列，
# 并为差值计算独立置信区间；第 9 节的门槛会读取该差值区间。
#
# **两个窗口在日历时间上不重叠**，因此没有可配对的观测。两个窗口会各自针对完整窗口长度执行自助抽样，再根据独立抽样形成差值；因此这里的信息比率为空：信息比率需要一条差值
# *序列*，互不重叠的窗口无法产生该序列。如果将区间解读为两个窗口同时发生，或将抽样误认为彼此匹配，就会过度夸大其含义。
#
# **抽样相互独立，不代表 Sharpe 相互独立。**在一个窗口内重采样，会以该窗口的收益为条件，因此区间衡量的是两个窗口之间的差距。它无法捕捉的是两个窗口所处的市场状态不同；
# 而这一点决定了策略优势是否在两个窗口间延续。因此，从这一角度解读时区间偏窄而非偏宽——此处衰减结果未确定，对稳定性的支持弱于在单个窗口内计算的同一宽度区间。
#
# **留出窗口较短。**无论点估计是多少，在这么短的窗口上计算的区间都会较宽，因此衰减在统计上无法确定是预期结果，而非意外。点估计表达的内容与区间排除的内容属于两种不同解读；
# 诚实的报告应当同时给出。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 基准感知诊断
#
# 规范基准是 ETF 投资范围的等权组合。第 1 层通过 `PortfolioAnalysis` 报告通用的 alpha/beta/IR 特征；第 2 层增加 FF5+MOM 因子归因，并以安慰剂投资组合作控制。ETF 涵盖股票、债券、商品和货币，因此，FF5+MOM（为美国个股设计）只捕捉其中的股票成分；预期 R² 不高，不应将其视为能够界定策略表现的完整分解。安慰剂基准用于区分由投资范围驱动和由选择驱动的因子暴露。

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
# 安慰剂回归：仅以 EW 为自变量进行回归所得的残差 α 和 HAC t 统计量。
import statsmodels.api as sm

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta = ols.params[1]
beta_t = ols.tvalues[1]
print()
print("Placebo regression vs EW universe (HAC, maxlags=5):")
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta:.3f}, β t-stat = {beta_t:.3f}")
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %% [markdown]
# **第 2 层——FF5+MOM 因子归因（HAC，5 阶滞后）：**

# %%
strat_returns_pd = pd.Series(
    strat_arr,
    index=pd.to_datetime([str(t) for t in ts_arr]),
    name="strategy",
)
_start = str(strat_returns_pd.index.min().date())
_end = str(strat_returns_pd.index.max().date())
print(f"Factor attribution period: {_start} → {_end}, n={len(strat_returns_pd)}")

_factors = load_factor_data(start=_start, end=_end)
_reg = run_factor_regression(
    strat_returns_pd, _factors, model="ff5_mom", hac_lags=5, dollar_neutral=False
)

print(f"""
=== FF5+MOM Factor Attribution (HAC) ===
Observations:     {_reg["n_obs"]}
Strategy Sharpe:  {_reg["strategy_sharpe"]:+.2f}
Residual Sharpe:  {_reg["residual_sharpe"]:+.2f}
R^2:              {_reg["r_squared"]:.3f}
Alpha (ann.):     {_reg["alpha_annualized"]:+.1%} (t={_reg["alpha_t_stat"]:.2f}, p={_reg["alpha_p_value"]:.3f})
""")

print("Factor Betas:")
for factor, beta_f in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta_f:+.4f}  (t={t:+.2f}){sig}")

# %%
# 滚动因子暴露（63 日窗口，约 3 个月）
_rolling = compute_rolling_exposures(
    strat_returns_pd, _factors, model="ff5_mom", window=63, dollar_neutral=False
)
fig_roll = plot_rolling_exposures(
    _rolling, title="ETFs Strategy: Rolling Factor Exposures (63-day)"
)
show_with_alt(
    fig_roll,
    "One panel per common factor plus annualized alpha, each tracing its 63-day rolling estimate "
    "over time against a dashed line at zero.",
)

# %% [markdown]
# **安慰剂基准（随机 ETF 投资组合）：**

# %%
from data import load_etfs as _load_etfs

_etf_data = _load_etfs()
_etf_daily = (
    _etf_data.sort("symbol", "timestamp")
    .with_columns(ret=pl.col("close").pct_change().over("symbol"))
    .drop_nulls("ret")
    .with_columns(date=pl.col("timestamp").dt.date())
    .group_by("symbol", "date")
    .agg(daily_ret=pl.col("ret").last())
    .sort("symbol", "date")
)
_etf_wide = (
    _etf_daily.pivot(on="symbol", index="date", values="daily_ret").to_pandas().set_index("date")
)
_etf_wide.index = pd.to_datetime(_etf_wide.index)

_placebo = run_placebo_benchmark(
    _etf_wide,
    _factors,
    n_sims=500,
    top_k=10,
    model="ff5_mom",
    dollar_neutral=False,
    seed=42,
)

if _placebo["n_sims"] > 0:
    print(f"""
=== Placebo Benchmark ({_placebo["n_sims"]} random long-only top-10 portfolios) ===
Random Mkt-RF beta: {_placebo["Mkt-RF_mean"]:+.3f} ± {_placebo["Mkt-RF_std"]:.3f}  [90% CI: {_placebo["Mkt-RF_p5"]:+.3f}, {_placebo["Mkt-RF_p95"]:+.3f}]
Random SMB beta:    {_placebo["SMB_mean"]:+.3f} ± {_placebo["SMB_std"]:.3f}
Random HML beta:    {_placebo["HML_mean"]:+.3f} ± {_placebo["HML_std"]:.3f}
Random alpha (ann): {_placebo["alpha_ann_mean"]:+.1%} ± {_placebo["alpha_ann_std"]:.1%}
Random R-squared:   {_placebo["r_squared_mean"]:.3f}
""")
    for factor in ("Mkt-RF", "SMB", "HML"):
        strat_beta = _reg["betas"].get(factor, 0)
        p5 = _placebo[f"{factor}_p5"]
        p95 = _placebo[f"{factor}_p95"]
        inside = "within" if p5 <= strat_beta <= p95 else "OUTSIDE"
        print(
            f"  Strategy {factor}: {strat_beta:+.3f} -- "
            f"{inside} random 90% CI [{p5:+.3f}, {p95:+.3f}]"
        )

# %%
# 对 alpha 和因子载荷计算区块自助法置信区间
_boot = compute_bootstrap_ci(
    strat_returns_pd,
    _factors,
    model="ff5_mom",
    n_boot=1000,
    block_size=20,
    dollar_neutral=False,
    seed=42,
)
if _boot.get("n_boot", 0) > 0:
    print(
        f"=== Bootstrap CIs (n={_boot['n_boot']}, block=20 days) ===\n"
        f"Alpha (ann.) 95% CI: [{_boot['alpha_ann_lo']:+.1%}, {_boot['alpha_ann_hi']:+.1%}]"
    )
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %%
fig_attr = plot_attribution_waterfall(_reg, title="ETFs Strategy: Factor Attribution")
show_with_alt(
    fig_attr,
    "One bar per common factor plus a residual bar, each sized by that term's contribution to "
    "Sharpe, with a dashed line at the strategy's total Sharpe.",
)

# %% [markdown]
# 第 1 层安慰剂回归的 alpha 与第 2 层 FF5+MOM 归因得出了相互一致的结果。跨资产投资范围限制了 R²：债券、商品和货币 ETF 的收益大多与股票因子正交。因此，残差 Sharpe 占整体 Sharpe 的比例不小，但 alpha 的绝对值置信区间足够宽，仅凭验证窗口无法有力判断“相对于因子复制，选择是否带来增值”。安慰剂基准也表明，随机 ETF 投资组合的因子 R² 同样不高；该策略的因子特征部分由投资范围驱动，而非完全由选择驱动。AQR 跨资产因子（TSMOM、value-everywhere、term-structure carry）可提供更完整的归因；这是第 20 章跨资产扩展的内容，而非逐个案例研究深入展开的内容。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略概览报告
#
# 诊断库会直接根据磁盘上的产物生成所选配置的完整 tear sheet，并将验证窗口内的 ETF 投资范围等权序列接入为基准序列。tear sheet 的 HTML 写入 `OUTPUT_DIR`，且已加入 Git 忽略规则；读者需在本地重新生成。
#
# 这些产物由上方各阶段写入，而非由本 notebook 写入，因此下面的存在性检查关注的是运行顺序，而不是仓库是否健康。如果在尚未运行 [`14_backtest`](14_backtest.ipynb) 至
# [`16_risk_management`](16_risk_management.ipynb) 的登记表上运行 18，`TOP_HASH` 指向的目录中就没有 `trades.parquet`，tear sheet 会因缺少文件而失败。这不表示出错，也无需修复；先运行回测阶段即可。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = (CASE_DIR / "run_log" / "backtest" / HO_HASH) if HOLDOUT_AVAILABLE else None
print(f"Validation backtest_dir: {backtest_dir}")
print(f"  trades.parquet present: {(backtest_dir / 'trades.parquet').exists()}")
if ho_dir is None:
    print("Holdout backtest_dir:    none, the holdout replay is not registered")
else:
    print(f"Holdout backtest_dir:    {ho_dir}")
    print(f"  trades.parquet present: {(ho_dir / 'trades.parquet').exists()}")

# generate_tearsheet_from_run_artifacts 需要一维基准序列，而非多列 DataFrame。
bench_series = aligned["benchmark"].to_numpy()

meta = BacktestReportMetadata(
    title="ETFs - The selected configuration Lineage",
    strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {SELECTED_LABEL}",
    universe=f"{setup['universe'].get('size', 100)} ETFs across categories",
    benchmark_name="ETF equal-weight universe (validation window)",
    evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
    calendar=setup.get("evaluation", {}).get("calendar", "NYSE"),
)

tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
html = generate_tearsheet_from_run_artifacts(
    backtest_dir,
    template="risk_manager",
    benchmark=bench_series,
    benchmark_name="EW universe (validation)",
    calendar=setup.get("evaluation", {}).get("calendar", "NYSE"),
    report_metadata=meta,
    output_path=str(tear_path),
)
print(f"Tear sheet written to: {tear_path}")
print(f"HTML size: {len(html):,} bytes")

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 第 20 章之前的判断与交接
#
# 本节是明确交接至第 20 章的位置。下方数字严格限定在 ETF 案例研究内；跨案例研究比较属于第 20 章的范围。

# %%
op_profile = compute_operating_profile(lineage, setup)
# ETF 配置使用 `decision.cadence`，而非 evaluation_protocol。
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(setup["decision"]["cadence"]))
    .otherwise(pl.col("value"))
    .alias("value")
)
print("Operating profile (etfs, validation window):")
print(op_profile)
print()
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
print(f"Info ratio (vs EW val): {_fmt(getattr(metrics, 'information_ratio', None))}")
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
gate1_status = gate1_validation_sharpe_geq_zero(val_full["sharpe_ci95_lo"])
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = (
    f"Sharpe CI lower bound = {_fmt(val_full['sharpe_ci95_lo'], '.3f')} ({_gate1_phrase})"
)
# 该门槛读取留出集比较结果；没有比较结果，就无从评估门槛。报告为“尚未评估”就是答案；若依据不存在的差值计算并发布通过或失败，都没有依据，比两者都不报告更糟。
if HO_VS_EW_AVAILABLE:
    gate2_ci_status = ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"])
    gate2_status = gate2_holdout_diff_not_excludes_zero_negatively(
        gate2_ci_status, he["sharpe_diff"]
    )
else:
    # `no_data` 是现有的“没有可读数据”门槛状态，`gate_passes` 已会在评估工件中将其映射为 null。若新增第四种状态，就会向 `fmt_gate` 传入一个没有对应标签的字符串。
    gate2_ci_status = None
    gate2_status = "no_data"
gate2_evidence = (
    "Holdout strategy vs EW diff-Sharpe = "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])} "
    f"({gate2_ci_status})"
    if HO_VS_EW_AVAILABLE
    else "the holdout has not been evaluated, so this gate has no comparison to read"
)

print("Kill-condition gates:")
print(f"  [{fmt_gate(gate1_status)}] Validation Sharpe CI lower bound ≥ 0:")
print(f"      {gate1_evidence}")
print(f"  [{fmt_gate(gate2_status)}] Holdout strategy CI does not exclude zero negatively:")
print(f"      {gate2_evidence}")

# %% [markdown]
# **这项分析不能说明什么。**
#
# **验证窗口和留出窗口属于不同的市场状态。**美国股票在利率下行期间持续十年的强势并不是一组市场环境样本，而是对一种环境的长期观察。在不同市场状态下只有一两年的留出窗口，无法区分策略已经失效，还是策略适用于留出窗口未包含的环境；衰减区间的宽度正是这种不确定性的体现，并非检验缺陷。
#
# **点估计和区间可能指向不同方向，但两者都成立。**若衰减区间跨过零，结论尚未确定；若衰减的点估计较大，它仍是最可能的取值。只报告区间看起来像是在宽慰读者，只报告点估计则像是在下结论。因此，§6 会同时给出二者。
#
# **缺少选择调整统计时，样本内保护比表面上更弱。**概率 Sharpe 会校正单个收益分布的形态，但不会校正选出当前配置前尝试过多少个配置。只有 Deflated Sharpe 和回测过拟合概率能处理这一点；如果 `cohort_metrics` 中没有该沿革对应的行，两项指标都不可用。
#
# **本案例研究没有对容量建模。**在声明的初始资金下，该策略按月持有投资范围的五分之一，本案例研究也没有计入市场冲击成本。生产环境中，若要对流动性较差的债券和商品基金确定仓位规模，会面临 §5 曲线未涵盖的成本。

# %% [markdown]
# **本案例研究对跨案例研究视角的贡献。**它提供了一个只做多、跨资产、按月调仓的数据点：投资范围中的成员本身就是分散化投资组合，每年再平衡十二次，而非每日调仓。第 20 章会从下方写入的评估工件中读取两项内容：所选配置的 Sharpe 及其区间，以及留出集闭环。如果留出集尚未评估，第二项会记为缺失，而不是一组 null 字段；这样跨案例研究面板就不会把尚未运行的阶段与已运行阶段一起求平均。

# %%
search_ctx = ctx
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": {
        "family": RANK1_FAMILY,
        "config_name": RANK1_CONFIG,
        "label": SELECTED_LABEL,
        "prediction_hash": TOP_PHASH,
        "validation_backtest_hash": TOP_HASH,
        "holdout_backtest_hash": HO_HASH,  # 留出集评估完成前为 None
    },
    "headline_performance": {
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
        },
        "ann_return": {
            "point": val_full["cagr"],
            "ci95_lo": val_full["ann_return_ci95_lo"],
            "ci95_hi": val_full["ann_return_ci95_hi"],
        },
        "max_drawdown": {
            "point": val_full["max_drawdown"],
            "ci95_lo": val_full["max_dd_ci95_lo"],
            "ci95_hi": val_full["max_dd_ci95_hi"],
        },
        "psr_pvalue": val_full["psr_pvalue"],
        "bootstrap_block_length": int(val_full["bootstrap_block_length"]),
        "bootstrap_n": int(val_full["bootstrap_n"]),
    },
    "selection_bias": {
        "k_variants": (
            int(val_full["k_variants"]) if val_full.get("k_variants") is not None else None
        ),
        "dsr": val_full.get("dsr"),
        "dsr_pvalue": val_full.get("dsr_pvalue"),
        "expected_max_sharpe": val_full.get("expected_max_sharpe"),
        "min_trl_periods": val_full.get("min_trl_periods"),
        "pbo": val_full.get("pbo"),
        "pbo_n_folds": (
            int(val_full["pbo_n_folds"]) if val_full.get("pbo_n_folds") is not None else None
        ),
        "pbo_n_combinations": (
            int(val_full["pbo_n_combinations"])
            if val_full.get("pbo_n_combinations") is not None
            else None
        ),
        "selection_adjustment_unavailable": val_full.get("dsr") is None,
    },
    "benchmark_relative": {
        "benchmark_name": "equal_weight_universe",
        "benchmark_validation_sharpe": ew_val["sharpe"] if ew_val is not None else None,
        "benchmark_holdout_sharpe": ew_ho["sharpe"] if HO_VS_EW_AVAILABLE else None,
        "alpha_annualized_placebo": float(alpha_daily * PERIODS_PER_YEAR),
        "alpha_t_hac": float(alpha_t),
        "beta_to_ew": float(beta),
        "factor_attribution": format_attribution_summary(_reg, _boot),
    },
    # 只有在存在留出集闭环结果时，工件才会记录该项。若此键下是一组 null，下游会将其理解为已测得“没有衰减”，而非该阶段尚未运行；第 20 章正是根据这些字段汇总各案例研究。
    "holdout_decay": None
    if not VAL_HO_DECAY_AVAILABLE
    else {
        "val_hash": TOP_HASH,
        "holdout_hash": HO_HASH,
        "sharpe_diff": vh["sharpe_diff"],
        "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
        "sharpe_diff_p_value": vh["p_value"],
        "info_ratio": vh["info_ratio"],
        "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
        "vs_ew_holdout": None
        if not HO_VS_EW_AVAILABLE
        else {
            "sharpe_diff": he["sharpe_diff"],
            "sharpe_diff_ci95_lo": he["sharpe_diff_ci95_lo"],
            "sharpe_diff_ci95_hi": he["sharpe_diff_ci95_hi"],
            "p_value": he["p_value"],
            "ci_status": ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"]),
        },
    },
    "search_context": {
        "total_signal_backtests": int(search_ctx["total"]),
        "median_sharpe": search_ctx["median_sharpe"],
        "p90_sharpe": search_ctx["p90_sharpe"],
        "pct_positive": search_ctx["pct_positive"],
    },
    "kill_gates": {
        "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
        "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
    },
    "ch20_handoff": {
        "contributes_to": [
            "Ch20 nb01 - cross-CS leading Sharpe and holdout-decay aggregation",
            "Ch20 nb05 - strategy-vs-universe holdout panel (long-only multi-asset datapoint)",
        ],
        "asset_class_label": "etfs_cross_asset",
        "rebalance_cadence": setup["decision"]["cadence"],
    },
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
print(f"strategy_assessment.json written to: {assessment_path}")
